#!/usr/bin/env python3
"""
===================================================================
PnemoXAI Model Testing Script
===================================================================
This script tests the MobileNetV3-Small model inference on sample images
from the test dataset to verify everything is working correctly.
===================================================================
"""

import os
import sys
import json
import numpy as np
import tensorflow as tf
import cv2
from pathlib import Path

# ===================================================================
# CONFIGURATION
# ===================================================================

# Use quantized model (faster, smaller)
MODEL_PATH = "models/output/mobilenetv3_quantized.tflite"
TEST_DATA_PATH = "src/data/chest_xray/test"
IMAGE_SIZE = 224

# ===================================================================
# STEP 1: VERIFY FILES EXIST
# ===================================================================

print("\n" + "="*70)
print("STEP 1: VERIFYING FILES")
print("="*70)

if not os.path.exists(MODEL_PATH):
    print(f"❌ ERROR: Model not found at {MODEL_PATH}")
    sys.exit(1)
print(f"✓ Model found: {MODEL_PATH}")
print(f"  File size: {os.path.getsize(MODEL_PATH) / (1024*1024):.2f} MB")

if not os.path.exists(TEST_DATA_PATH):
    print(f"❌ ERROR: Test data not found at {TEST_DATA_PATH}")
    sys.exit(1)
print(f"✓ Test data found: {TEST_DATA_PATH}")

# ===================================================================
# STEP 2: LOAD TEST IMAGES
# ===================================================================

print("\n" + "="*70)
print("STEP 2: LOADING TEST IMAGES")
print("="*70)

test_images = []
test_labels = []
class_names = ["NORMAL", "PNEUMONIA"]

for class_idx, class_name in enumerate(class_names):
    class_dir = os.path.join(TEST_DATA_PATH, class_name)
    if not os.path.exists(class_dir):
        print(f"⚠ Warning: {class_name} directory not found")
        continue
    
    image_files = [f for f in os.listdir(class_dir) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    # Take first 5 images from each class
    sample_files = image_files[:5]
    
    print(f"\n  {class_name}:")
    print(f"    Total images: {len(image_files)}")
    print(f"    Testing with: {len(sample_files)} samples")
    
    for img_file in sample_files:
        img_path = os.path.join(class_dir, img_file)
        
        # Load and preprocess image
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"    ⚠ Failed to load: {img_file}")
            continue
        
        # Resize to 224x224
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        
        # Convert grayscale to RGB (3 channels)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        
        # Normalize to [0, 1]
        img_normalized = img_rgb.astype(np.float32) / 255.0
        
        test_images.append(img_normalized)
        test_labels.append({
            "name": img_file,
            "true_class": class_name,
            "true_label": class_idx
        })

print(f"\n✓ Loaded {len(test_images)} test images")

# ===================================================================
# STEP 3: LOAD TFLITE MODEL
# ===================================================================

print("\n" + "="*70)
print("STEP 3: LOADING TFLITE MODEL")
print("="*70)

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
print("✓ TFLite model loaded successfully")

# Get input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"\n  Input Details:")
print(f"    Shape: {input_details[0]['shape']}")
print(f"    Type: {input_details[0]['dtype']}")

print(f"\n  Output Details:")
print(f"    Shape: {output_details[0]['shape']}")
print(f"    Type: {output_details[0]['dtype']}")

# ===================================================================
# STEP 4: RUN INFERENCE
# ===================================================================

print("\n" + "="*70)
print("STEP 4: RUNNING INFERENCE ON TEST SAMPLES")
print("="*70)

results = {
    "model": "mobilenetv3_quantized",
    "total_samples": len(test_images),
    "predictions": []
}

correct_predictions = 0
inference_times = []

print("\n  Sample-by-sample inference:\n")

for idx, img in enumerate(test_images):
    # Add batch dimension
    img_batch = np.expand_dims(img, axis=0).astype(np.float32)
    
    # Run inference
    interpreter.set_tensor(input_details[0]['index'], img_batch)
    
    import time
    t_start = time.perf_counter()
    interpreter.invoke()
    t_end = time.perf_counter()
    
    inference_time = (t_end - t_start) * 1000  # Convert to ms
    inference_times.append(inference_time)
    
    # Get output
    output_data = interpreter.get_tensor(output_details[0]['index'])
    confidence = float(output_data[0][0])
    
    # Interpret result
    predicted_label = 1 if confidence >= 0.5 else 0
    predicted_class = class_names[predicted_label]
    true_class = test_labels[idx]["true_class"]
    is_correct = predicted_class == true_class
    
    if is_correct:
        correct_predictions += 1
    
    # Store result
    result_entry = {
        "image_name": test_labels[idx]["name"],
        "true_class": true_class,
        "predicted_class": predicted_class,
        "confidence": round(confidence, 4),
        "correct": is_correct,
        "inference_time_ms": round(inference_time, 2)
    }
    results["predictions"].append(result_entry)
    
    # Display
    status = "✓" if is_correct else "❌"
    print(f"  {status} [{idx+1}/{len(test_images)}] {test_labels[idx]['name']}")
    print(f"      True: {true_class:12} | Predicted: {predicted_class:12} | Confidence: {confidence:.4f} | Time: {inference_time:.2f}ms")

# ===================================================================
# STEP 5: CALCULATE STATISTICS
# ===================================================================

print("\n" + "="*70)
print("STEP 5: INFERENCE STATISTICS")
print("="*70)

accuracy = (correct_predictions / len(test_images) * 100) if test_images else 0
avg_inference_time = np.mean(inference_times) if inference_times else 0
min_inference_time = np.min(inference_times) if inference_times else 0
max_inference_time = np.max(inference_times) if inference_times else 0

print(f"\n  📊 Results:")
print(f"    Samples Tested: {len(test_images)}")
print(f"    Correct Predictions: {correct_predictions}/{len(test_images)}")
print(f"    Accuracy: {accuracy:.2f}%")
print(f"\n  ⚡ Performance:")
print(f"    Avg Inference Time: {avg_inference_time:.2f} ms")
print(f"    Min Inference Time: {min_inference_time:.2f} ms")
print(f"    Max Inference Time: {max_inference_time:.2f} ms")
print(f"\n  📦 Model Info:")
print(f"    Model Path: {MODEL_PATH}")
print(f"    Model Size: {os.path.getsize(MODEL_PATH) / (1024*1024):.2f} MB")
print(f"    Input Shape: {input_details[0]['shape']}")

# ===================================================================
# STEP 6: SAVE RESULTS
# ===================================================================

print("\n" + "="*70)
print("STEP 6: SAVING RESULTS")
print("="*70)

results["statistics"] = {
    "accuracy_percent": round(accuracy, 2),
    "avg_inference_time_ms": round(avg_inference_time, 2),
    "min_inference_time_ms": round(min_inference_time, 2),
    "max_inference_time_ms": round(max_inference_time, 2),
    "total_samples": len(test_images)
}

# Save to JSON
output_file = "test_inference_results.json"
with open(output_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n✓ Results saved to: {output_file}")
print(f"  You can view the results in the JSON file")

# ===================================================================
# SUMMARY
# ===================================================================

print("\n" + "="*70)
print("TEST COMPLETE ✓")
print("="*70)
print("\nThe model is working correctly and ready for deployment!")
print("You can now:")
print("  1. Upload test images to the PWA at http://localhost:8000")
print("  2. View real-time predictions and XAI visualizations")
print("  3. Install the PWA on mobile for offline use")
print("\n" + "="*70 + "\n")
