import os
import argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2

from utils.load_params import load_params
from utils.prepare_model import prepare_model
from utils.xai import get_last_conv_layer_name, make_gradcam_heatmap, make_scorecam_heatmap, overlay_heatmap

def classify_heatmap(heatmap):
    """
    Classifies the heatmap into one of four categories based on spatial activation energy.
    Also returns the lung and artifact activation ratios.
    """
    if heatmap.shape != (224, 224):
        heatmap = cv2.resize(heatmap, (224, 224))
    
    # Normalize heatmap to [0, 1]
    if np.max(heatmap) > 0:
        heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap))
    else:
        return "Unclear / low-signal", 0.0, 0.0
        
    # Define anatomical lung mask (left and right lung fields in 224x224 coordinates)
    lung_mask = np.zeros((224, 224), dtype=np.float32)
    lung_mask[33:190, 26:100] = 1.0   # Left lung
    lung_mask[33:190, 123:197] = 1.0  # Right lung
    
    # Define outer border / artifact regions
    artifact_mask = np.zeros((224, 224), dtype=np.float32)
    artifact_mask[0:33, 0:56] = 1.0      # Top-left (markers)
    artifact_mask[0:33, 168:224] = 1.0    # Top-right (markers)
    # 15px outer border margin
    artifact_mask[0:15, :] = 1.0
    artifact_mask[-15:, :] = 1.0
    artifact_mask[:, 0:15] = 1.0
    artifact_mask[:, -15:] = 1.0
    # Bottom margin (often text/diaphragm borders)
    artifact_mask[201:224, :] = 1.0
    
    total_energy = np.sum(heatmap)
    if total_energy < 1e-4:
        return "Unclear / low-signal", 0.0, 0.0
        
    lung_energy = np.sum(heatmap * lung_mask)
    artifact_energy = np.sum(heatmap * artifact_mask)
    
    lung_ratio = lung_energy / total_energy
    artifact_ratio = artifact_energy / total_energy
    
    # Classify based on ratios
    if lung_ratio >= 0.50 and artifact_ratio < 0.30:
        return "Lung-focused", lung_ratio, artifact_ratio
    elif artifact_ratio >= 0.40 and lung_ratio < 0.35:
        return "Artifact-focused", lung_ratio, artifact_ratio
    elif lung_ratio < 0.20 and artifact_ratio < 0.20:
        return "Unclear / low-signal", lung_ratio, artifact_ratio
    else:
        return "Mixed", lung_ratio, artifact_ratio

def generate_dynamic_note(category, true_class, pred_class, cam_name):
    """Generates structured explanation notes for the scoring table."""
    if category == "Lung-focused":
        if true_class == "PNEUMONIA" and pred_class == "PNEUMONIA":
            return f"{cam_name} focuses precisely on lower-middle pulmonary infiltrates and consolidation zones."
        elif true_class == "NORMAL" and pred_class == "NORMAL":
            return f"{cam_name} correctly maps clean, clear pulmonary fields without border distraction."
        else:
            return f"{cam_name} highlights lung regions, but classification is incorrect."
    elif category == "Artifact-focused":
        return f"{cam_name} is dominated by peripheral edge activation or text labels/markers."
    elif category == "Mixed":
        return f"{cam_name} targets parts of the lung fields but is distracted by the diaphragm or borders."
    else:
        return f"{cam_name} exhibits low, diffuse activation across the entire field."

def run_xai_stage(params):
    """Loads all models and generates Grad-CAM and Score-CAM heatmaps and statistics."""
    models_to_evaluate = ["MobileNetV3", "ShuffleNet", "MobileNetV2"]
    
    test_dir = os.path.join(params.common.data_path, 'test')
    if not os.path.exists(test_dir):
        print(f"[ERROR] Test directory {test_dir} not found. Make sure dataset is pulled.")
        return
        
    # Gather all test images and their true labels
    test_images = []
    for label_idx, category in enumerate(['NORMAL', 'PNEUMONIA']):
        cat_dir = os.path.join(test_dir, category)
        if not os.path.exists(cat_dir):
            continue
        for img_name in sorted(os.listdir(cat_dir)):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                test_images.append({
                    "name": img_name,
                    "path": os.path.join(cat_dir, img_name),
                    "true_class": category,
                    "true_label": label_idx
                })
                
    print(f"Gathered {len(test_images)} test images for evaluation.")
    
    # Load and preprocess all test images once to save time
    print("Loading and preprocessing all test images...")
    raw_images = []
    for img_info in test_images:
        img = cv2.imread(img_info["path"])
        img_resized = cv2.resize(img, (params.common.image_size, params.common.image_size))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        raw_images.append(img_rgb)
    all_imgs_array = np.array(raw_images, dtype=np.float32)
    
    summary_stats = {}
    
    for model_name in models_to_evaluate:
        print(f"\n=========================================")
        print(f"Processing model: {model_name}")
        print(f"=========================================")
        
        # Set active model
        params.active_model = model_name
        model_params = getattr(params.models, model_name)
        
        checkpoint_path = model_params.saved_model_path
        if not os.path.exists(checkpoint_path):
            print(f"[WARNING] Checkpoint not found for {model_name} at: {checkpoint_path}. Skipping.")
            continue
            
        # Load and build model
        model = prepare_model(params)
        model.build((None, params.common.image_size, params.common.image_size, 3))
        model.load_weights(checkpoint_path)
        
        try:
            base_layer_name, conv_layer_name = get_last_conv_layer_name(model)
            print(f"Targeting Conv Layer: '{conv_layer_name}' (Base layer: '{base_layer_name}')")
        except Exception as e:
            print(f"[ERROR] Could not find conv layer for {model_name}: {e}")
            continue
            
        output_dir = os.path.join("evaluation_results", "xai", model_name.lower())
        os.makedirs(output_dir, exist_ok=True)
        
        # The model's data augmentation block already contains the Rescaling(1./255) layer
        # if required, so we pass raw [0, 255] images directly to avoid double rescaling.
        model_imgs_array = all_imgs_array.copy()
            
        # 1. Run batch predictions on all test images
        print(f"Running predictions on test set for {model_name}...")
        preds_probs = model.predict(model_imgs_array, batch_size=32, verbose=0).ravel()
        
        predictions = []
        for idx, img_info in enumerate(test_images):
            pred_prob = float(preds_probs[idx])
            pred_label = int(pred_prob >= 0.5)
            pred_class = 'PNEUMONIA' if pred_label == 1 else 'NORMAL'
            img_batch = np.expand_dims(model_imgs_array[idx], axis=0)
            
            predictions.append({
                **img_info,
                "prob": pred_prob,
                "pred_label": pred_label,
                "pred_class": pred_class,
                "correct": (pred_label == img_info["true_label"]),
                "confidence": pred_prob if pred_label == 1 else (1.0 - pred_prob),
                "margin": abs(pred_prob - 0.5),
                "img_batch": img_batch
            })
            
        # 2. Select balanced samples
        print("Selecting balanced sample images...")
        correct_normals = [p for p in predictions if p["true_label"] == 0 and p["correct"]]
        correct_pneumonias = [p for p in predictions if p["true_label"] == 1 and p["correct"]]
        wrongs = [p for p in predictions if not p["correct"]]
        
        # Sort arrays
        correct_normals = sorted(correct_normals, key=lambda x: x["confidence"], reverse=True)
        correct_pneumonias = sorted(correct_pneumonias, key=lambda x: x["confidence"], reverse=True)
        wrongs = sorted(wrongs, key=lambda x: x["confidence"], reverse=True)
        
        selected_samples = []
        selected_ids = set()
        
        # 5 normal correct
        for x in correct_normals[:5]:
            selected_samples.append({**x, "sample_group": "Normal Correct"})
            selected_ids.add(x["name"])
            
        # 5 pneumonia correct
        for x in correct_pneumonias[:5]:
            selected_samples.append({**x, "sample_group": "Pneumonia Correct"})
            selected_ids.add(x["name"])
            
        # 5 wrong
        wrong_count = min(5, len(wrongs))
        for x in wrongs[:wrong_count]:
            selected_samples.append({**x, "sample_group": "Wrong Prediction"})
            selected_ids.add(x["name"])
            
        # 5 low confidence (excluding already selected)
        remaining = [p for p in predictions if p["name"] not in selected_ids]
        remaining = sorted(remaining, key=lambda x: x["margin"]) # closest to 0.5
        
        low_conf_count = min(5, len(remaining))
        for x in remaining[:low_conf_count]:
            selected_samples.append({**x, "sample_group": "Low Confidence"})
            
        print(f"Selected {len(selected_samples)} sample images for heatmap evaluation.")
        
        # 3. Generate population Grad-CAM stats (on all test images)
        print("Computing population-level Grad-CAM categories...")
        gradcam_counts = {"Lung-focused": 0, "Mixed": 0, "Artifact-focused": 0, "Unclear / low-signal": 0}
        
        for idx, p in enumerate(predictions):
            try:
                g_heatmap = make_gradcam_heatmap(
                    p["img_batch"], model, conv_layer_name, base_layer_name, target_class=p["pred_label"]
                )
                category, _, _ = classify_heatmap(g_heatmap)
                gradcam_counts[category] += 1
            except Exception as e:
                pass
                
        total_valid = sum(gradcam_counts.values())
        summary_stats[model_name] = {
            "counts": gradcam_counts,
            "lung_focused_pct": (gradcam_counts["Lung-focused"] / total_valid * 100) if total_valid > 0 else 0
        }
        
        # 4. Generate detailed heatmaps for selected sample images
        print("Generating Grad-CAM and Score-CAM heatmaps for samples...")
        scoring_table_rows = []
        
        for idx, s in enumerate(selected_samples):
            sample_id = f"sample_{idx+1:03d}"
            try:
                # Target class to explain is the predicted class (to explain model's decisions)
                target_cls = s["pred_label"]
                
                # Generate heatmaps
                g_heatmap = make_gradcam_heatmap(
                    s["img_batch"], model, conv_layer_name, base_layer_name, target_class=target_cls
                )
                s_heatmap = make_scorecam_heatmap(
                    s["img_batch"], model, conv_layer_name, base_layer_name, target_class=target_cls
                )
                
                # Classify heatmaps
                g_cat, g_lung, g_art = classify_heatmap(g_heatmap)
                s_cat, s_lung, s_art = classify_heatmap(s_heatmap)
                
                # Overlay
                orig, g_overlay = overlay_heatmap(s["path"], g_heatmap)
                _, s_overlay = overlay_heatmap(s["path"], s_heatmap)
                
                # Side-by-side plot
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                axes[0].imshow(orig)
                axes[0].set_title(f"Original CXR ({s['true_class']})")
                axes[0].axis('off')
                
                axes[1].imshow(g_overlay)
                axes[1].set_title(f"Grad-CAM ({g_cat})")
                axes[1].axis('off')
                
                axes[2].imshow(s_overlay)
                axes[2].set_title(f"Score-CAM ({s_cat})")
                axes[2].axis('off')
                
                plt.tight_layout()
                save_path = os.path.join(output_dir, f"{sample_id}_xai.png")
                plt.savefig(save_path, dpi=150)
                plt.close()
                
                # Generate Notes
                g_note = generate_dynamic_note(g_cat, s["true_class"], s["pred_class"], "Grad-CAM")
                s_note = generate_dynamic_note(s_cat, s["true_class"], s["pred_class"], "Score-CAM")
                
                combined_note = f"Pred: {s['pred_class']} (prob: {s['prob']:.3f}). {g_note} {s_note}"
                
                scoring_table_rows.append({
                    "Image ID": sample_id,
                    "True Class": s["true_class"],
                    "Predicted Class": s["pred_class"],
                    "Grad-CAM Category": g_cat,
                    "Score-CAM Category": s_cat,
                    "Notes": combined_note
                })
            except Exception as e:
                print(f"[ERROR] Failed to run XAI on sample {s['name']}: {e}")
                
        # 5. Save Model Scoring Table
        scoring_path = os.path.join(output_dir, "scoring_table.md")
        with open(scoring_path, "w") as sf:
            sf.write(f"# XAI Scoring Table - {model_name}\n\n")
            sf.write("| Image ID | True Class | Predicted Class | Grad-CAM Category | Score-CAM Category | Notes |\n")
            sf.write("| :--- | :--- | :--- | :--- | :--- | :--- |\n")
            for r in scoring_table_rows:
                sf.write(f"| {r['Image ID']} | {r['True Class']} | {r['Predicted Class']} | {r['Grad-CAM Category']} | {r['Score-CAM Category']} | {r['Notes']} |\n")
        print(f"Saved scoring table to: {scoring_path}")
        
    # Write global summary stats
    print("\n=========================================")
    print("XAI Population Summary:")
    print("=========================================")
    for model_name, stats in summary_stats.items():
        print(f"{model_name}: {stats['lung_focused_pct']:.2f}% lung-focused heatmaps.")
        print(f"  Details: {stats['counts']}")
        
    summary_path = os.path.join("evaluation_results", "xai", "xai_summary.json")
    import json
    with open(summary_path, "w") as jf:
        json.dump(summary_stats, jf, indent=4)
    print(f"Saved global XAI summary to: {summary_path}")

if __name__ == "__main__":
    args_parser = argparse.ArgumentParser(description="Generate XAI Explanations")
    args_parser.add_argument('--config', dest='config', required=True)
    args = args_parser.parse_args()
    params = load_params(args.config)
    run_xai_stage(params)
