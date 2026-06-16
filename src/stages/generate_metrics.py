import os
import argparse
import time
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve
)

from utils.data_load import load_data
from utils.load_params import load_params
from utils.prepare_model import prepare_model

def run_evaluation(params_path):
    params = load_params(params_path)
    
    # 1. Load test dataset
    print("Loading datasets...")
    data_list = load_data(
        file_path=params.common.data_path,
        image_size=params.common.image_size,
        batch_size=params.common.batch_size,
        seed=params.common.seed
    )
    test_data = data_list[2]
    
    # Convert test dataset to numpy arrays for reliable benchmarking
    all_images = []
    all_labels = []
    for imgs, lbls in test_data:
        all_images.append(imgs.numpy())
        all_labels.append(lbls.numpy())
    all_images = np.concatenate(all_images, axis=0)
    all_labels = np.concatenate(all_labels, axis=0).ravel().astype(int)
    
    print(f"Loaded {len(all_images)} test images.")
    
    models_to_evaluate = ["MobileNetV3", "EfficientNet", "ShuffleNet", "MobileNetV2"]
    
    # Data structures to store results
    metrics_results = []
    efficiency_results = []
    predictions_dict = {}
    
    # Ensure outputs directory exists
    os.makedirs("evaluation_results", exist_ok=True)
    os.makedirs("evaluation_results/figures", exist_ok=True)
    os.makedirs("models/output", exist_ok=True)
    
    for model_name in models_to_evaluate:
        print(f"\n=========================================")
        print(f"Evaluating model: {model_name}")
        print(f"=========================================")
        
        # Temporarily set active model to load it
        params.active_model = model_name
        model_params = getattr(params.models, model_name)
        
        # Load and build model
        model = prepare_model(params)
        model.build((None, params.common.image_size, params.common.image_size, 3))
        
        # Load saved weights
        checkpoint_path = model_params.saved_model_path
        if not os.path.exists(checkpoint_path):
            print(f"Weights file not found for {model_name} at: {checkpoint_path}. Skipping.")
            continue
            
        model.load_weights(checkpoint_path)
        print("Loaded weights successfully.")
        
        # 2. Compute architecture metrics
        params_count = model.count_params()
        checkpoint_size = os.path.getsize(checkpoint_path) / (1024 * 1024)
        print(f"Parameters: {params_count:,}")
        print(f"Checkpoint Size: {checkpoint_size:.2f} MB")
        
        # 3. TFLite Conversion and Quantization
        print("Converting model to TFLite...")
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            tflite_model = converter.convert()
            tflite_path = f"models/output/{model_name.lower()}.tflite"
            with open(tflite_path, "wb") as f:
                f.write(tflite_model)
            tflite_size = os.path.getsize(tflite_path) / (1024 * 1024)
            print(f"Standard TFLite Size: {tflite_size:.2f} MB")
        except Exception as e:
            print(f"Failed standard TFLite conversion: {e}")
            tflite_size = 0.0
            
        print("Converting model to Quantized TFLite...")
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            quant_tflite_model = converter.convert()
            quant_tflite_path = f"models/output/{model_name.lower()}_quantized.tflite"
            with open(quant_tflite_path, "wb") as f:
                f.write(quant_tflite_model)
            quant_tflite_size = os.path.getsize(quant_tflite_path) / (1024 * 1024)
            print(f"Quantized TFLite Size: {quant_tflite_size:.2f} MB")
        except Exception as e:
            print(f"Failed quantized TFLite conversion: {e}")
            quant_tflite_size = 0.0
            
        # 4. Latency Benchmarking (on CPU)
        print("Benchmarking CPU latency...")
        # Warmup
        with tf.device('/CPU:0'):
            _ = model.predict(all_images[:10], verbose=0)
            
        # Time the inference
        t0 = time.perf_counter()
        with tf.device('/CPU:0'):
            preds_prob = model.predict(all_images, verbose=0).ravel()
        t1 = time.perf_counter()
        
        avg_latency = ((t1 - t0) / len(all_images)) * 1000  # in ms/image
        print(f"Avg CPU Latency: {avg_latency:.2f} ms/image")
        
        # Save predictions for plotting curves later
        predictions_dict[model_name] = preds_prob
        
        # 5. Compute classification performance metrics
        preds_bin = (preds_prob >= 0.5).astype(int)
        
        accuracy = accuracy_score(all_labels, preds_bin)
        precision = precision_score(all_labels, preds_bin)
        recall = recall_score(all_labels, preds_bin)
        f1 = f1_score(all_labels, preds_bin)
        roc_auc = roc_auc_score(all_labels, preds_prob)
        
        tn, fp, fn, tp = confusion_matrix(all_labels, preds_bin).ravel()
        
        # Append classification results
        metrics_results.append({
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "ROC-AUC": roc_auc,
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn
        })
        
        # Append efficiency results
        efficiency_results.append({
            "Model": model_name,
            "Parameters": params_count,
            "Model Size MB": checkpoint_size,
            "CPU Latency ms/image": avg_latency,
            "TFLite Size MB": tflite_size,
            "Quantized Size MB": quant_tflite_size
        })
        
        # Plot Confusion Matrix for this model
        plot_confusion_matrix(all_labels, preds_bin, model_name)
        
        # Plot Training History from train_history.json
        plot_training_history(model_params.training_results, model_name)

    # 6. Save Tables to CSV
    save_tables(metrics_results, efficiency_results)
    
    # 7. Generate curves and bar charts
    plot_roc_curves(all_labels, predictions_dict)
    plot_pr_curves(all_labels, predictions_dict)
    plot_performance_comparison_bar(metrics_results)
    plot_efficiency_comparison_bar(efficiency_results)
    
    print("\nQuantitative Evaluation Phase 2 Completed Successfully!")

def plot_confusion_matrix(true_labels, pred_labels, model_name):
    cm = confusion_matrix(true_labels, pred_labels)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f"Confusion Matrix: {model_name}")
    plt.colorbar()
    
    classes = ['Normal', 'Pneumonia']
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)
    
    # Label inside blocks
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black",
                 fontsize=14)
                 
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(f"evaluation_results/figures/confusion_matrix_{model_name.lower()}.png", dpi=150)
    plt.close()

def plot_training_history(training_results_path, model_name):
    history_file = f"{training_results_path}/train_history.json"
    if not os.path.exists(history_file):
        return
        
    with open(history_file, 'r') as f:
        history = json.load(f)
        
    epochs = range(1, len(history['loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss curves
    ax1.plot(epochs, history['loss'], 'bo-', label='Training Loss')
    if 'val_loss' in history:
        ax1.plot(epochs, history['val_loss'], 'ro-', label='Validation Loss')
    ax1.set_title(f'{model_name} Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy curves
    acc_key = 'accuracy' if 'accuracy' in history else 'binary_accuracy'
    val_acc_key = 'val_accuracy' if 'val_accuracy' in history else 'val_binary_accuracy'
    
    if acc_key in history:
        ax2.plot(epochs, history[acc_key], 'bo-', label='Training Acc')
    if val_acc_key in history:
        ax2.plot(epochs, history[val_acc_key], 'ro-', label='Validation Acc')
    ax2.set_title(f'{model_name} Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(f"evaluation_results/figures/training_history_{model_name.lower()}.png", dpi=150)
    plt.close()

def save_tables(metrics_results, efficiency_results):
    # Save Metrics CSV
    metrics_keys = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "TP", "FP", "TN", "FN"]
    with open("evaluation_results/final_metrics_table.csv", "w") as f:
        f.write(",".join(metrics_keys) + "\n")
        for r in metrics_results:
            row = [
                r["Model"],
                f"{r['Accuracy']:.4f}",
                f"{r['Precision']:.4f}",
                f"{r['Recall']:.4f}",
                f"{r['F1']:.4f}",
                f"{r['ROC-AUC']:.4f}",
                str(r["TP"]),
                str(r["FP"]),
                str(r["TN"]),
                str(r["FN"])
            ]
            f.write(",".join(row) + "\n")
            
    # Save Efficiency CSV
    efficiency_keys = ["Model", "Parameters", "Model Size MB", "CPU Latency ms/image", "TFLite Size MB", "Quantized Size MB"]
    with open("evaluation_results/efficiency_table.csv", "w") as f:
        f.write(",".join(efficiency_keys) + "\n")
        for r in efficiency_results:
            row = [
                r["Model"],
                str(r["Parameters"]),
                f"{r['Model Size MB']:.4f}",
                f"{r['CPU Latency ms/image']:.4f}",
                f"{r['TFLite Size MB']:.4f}",
                f"{r['Quantized Size MB']:.4f}"
            ]
            f.write(",".join(row) + "\n")
            
    print("Metrics CSV and Efficiency CSV saved successfully.")

def plot_roc_curves(true_labels, predictions_dict):
    plt.figure(figsize=(7, 6))
    for model_name, preds_prob in predictions_dict.items():
        fpr, tpr, _ = roc_curve(true_labels, preds_prob)
        auc = roc_auc_score(true_labels, preds_prob)
        plt.plot(fpr, tpr, label=f"{model_name} (AUC = {auc:.4f})")
        
    plt.plot([0, 1], [0, 1], 'k--', label="Random (AUC = 0.5000)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig("evaluation_results/figures/roc_curve.png", dpi=150)
    plt.close()

def plot_pr_curves(true_labels, predictions_dict):
    plt.figure(figsize=(7, 6))
    for model_name, preds_prob in predictions_dict.items():
        precision, recall, _ = precision_recall_curve(true_labels, preds_prob)
        # Average Precision is equivalent to Area under PR Curve
        ap = f1_score(true_labels, (preds_prob >= 0.5).astype(int)) # Or use sklearn average_precision_score
        plt.plot(recall, precision, label=f"{model_name}")
        
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(True)
    plt.savefig("evaluation_results/figures/precision_recall_curve.png", dpi=150)
    plt.close()

def plot_performance_comparison_bar(metrics_results):
    models = [r["Model"] for r in metrics_results]
    accuracy = [r["Accuracy"] for r in metrics_results]
    f1 = [r["F1"] for r in metrics_results]
    auc = [r["ROC-AUC"] for r in metrics_results]
    
    x = np.arange(len(models))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, accuracy, width, label='Accuracy', color='#1f77b4')
    ax.bar(x, f1, width, label='F1-Score', color='#ff7f0e')
    ax.bar(x + width, auc, width, label='ROC-AUC', color='#2ca02c')
    
    ax.set_ylabel('Scores')
    ax.set_title('Performance Metrics Comparison by Model')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim([0.6, 1.02])
    ax.legend()
    ax.grid(True, axis='y')
    
    plt.tight_layout()
    plt.savefig("evaluation_results/figures/metrics_comparison_bar.png", dpi=150)
    plt.close()

def plot_efficiency_comparison_bar(efficiency_results):
    models = [r["Model"] for r in efficiency_results]
    model_size = [r["Model Size MB"] for r in efficiency_results]
    quant_size = [r["Quantized Size MB"] for r in efficiency_results]
    latency = [r["CPU Latency ms/image"] for r in efficiency_results]
    
    x = np.arange(len(models))
    width = 0.25
    
    fig, ax1 = plt.subplots(figsize=(9, 5))
    
    # Left axis for sizes
    rects1 = ax1.bar(x - width/2, model_size, width, label='FP32 Size (MB)', color='#e377c2')
    rects2 = ax1.bar(x + width/2, quant_size, width, label='Quantized Size (MB)', color='#bcbd22')
    ax1.set_ylabel('Model Size (MB)', color='black')
    ax1.tick_params(axis='y', labelcolor='black')
    
    # Right axis for latency
    ax2 = ax1.twinx()
    rects3 = ax2.plot(x, latency, 'ro-', linewidth=2, label='CPU Latency (ms)', color='#d62728')
    ax2.set_ylabel('CPU Latency (ms/image)', color='#d62728')
    ax2.tick_params(axis='y', labelcolor='#d62728')
    
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_title('Efficiency & Size vs CPU Inference Latency')
    
    # Gather legends
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper right")
    
    plt.tight_layout()
    plt.savefig("evaluation_results/figures/efficiency_comparison_bar.png", dpi=150)
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Quantitative Metrics")
    parser.add_argument('--config', dest='config', required=True)
    args = parser.parse_args()
    
    run_evaluation(args.config)
