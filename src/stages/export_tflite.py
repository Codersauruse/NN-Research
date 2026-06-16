import os
import argparse
import time
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score

from utils.load_params import load_params
from utils.prepare_model import prepare_model
from utils.data_load import load_data

def evaluate_tflite(tflite_path, test_images, test_labels):
    """Evaluates a TFLite model on the test dataset sample-by-sample for latency and accuracy."""
    print(f"Loading TFLite model for evaluation: {tflite_path}")
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    predictions = []
    latencies = []
    
    # Warmup
    interpreter.set_tensor(input_details[0]['index'], test_images[0:1].astype(np.float32))
    interpreter.invoke()
    
    for i in range(len(test_images)):
        img = test_images[i:i+1].astype(np.float32)
        interpreter.set_tensor(input_details[0]['index'], img)
        
        t_start = time.perf_counter()
        interpreter.invoke()
        t_end = time.perf_counter()
        
        latencies.append((t_end - t_start) * 1000) # ms
        
        output_data = interpreter.get_tensor(output_details[0]['index'])
        predictions.append(output_data[0][0])
        
    predictions = np.array(predictions)
    preds_bin = (predictions >= 0.5).astype(int)
    
    accuracy = accuracy_score(test_labels, preds_bin)
    avg_latency = np.mean(latencies)
    
    return accuracy, avg_latency

def evaluate_keras(model, test_images, test_labels):
    """Evaluates the Keras model on the test dataset sample-by-sample for latency and accuracy."""
    print("Evaluating Keras model sample-by-sample...")
    predictions = []
    latencies = []
    
    # Warmup
    _ = model(test_images[0:1], training=False)
    
    for i in range(len(test_images)):
        img = test_images[i:i+1].astype(np.float32)
        
        t_start = time.perf_counter()
        pred = model(img, training=False)
        t_end = time.perf_counter()
        
        latencies.append((t_end - t_start) * 1000) # ms
        predictions.append(pred.numpy()[0][0])
        
    predictions = np.array(predictions)
    preds_bin = (predictions >= 0.5).astype(int)
    
    accuracy = accuracy_score(test_labels, preds_bin)
    avg_latency = np.mean(latencies)
    
    return accuracy, avg_latency

def export_tflite_model(params):
    """Loads a trained Keras model, converts it to standard and quantized TFLite formats, and evaluates them."""
    active_model = params.active_model
    model_params = getattr(params.models, active_model)
    
    print(f"\n=========================================")
    print(f"Active Model: {active_model}")
    print(f"=========================================")
    
    # 1. Load trained Keras model
    print(f"Loading trained weights from: {model_params.saved_model_path}")
    model = prepare_model(params)
    model.build((None, params.common.image_size, params.common.image_size, 3))
    model.load_weights(model_params.saved_model_path)
    
    # Compute Keras weights size
    keras_size_mb = os.path.getsize(model_params.saved_model_path) / (1024 * 1024)
    print(f"Original Keras Model Size: {keras_size_mb:.2f} MB")
    
    # Prepare directories
    output_dir = os.path.dirname(model_params.saved_model_path)
    tflite_dir = os.path.join(output_dir, "tflite")
    os.makedirs(tflite_dir, exist_ok=True)
    
    tflite_path = os.path.join(tflite_dir, f"{active_model.lower()}.tflite")
    quant_tflite_path = os.path.join(tflite_dir, f"{active_model.lower()}_quantized.tflite")
    
    # 2. Convert to standard TFLite
    print(f"Converting {active_model} to standard TFLite format...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    tflite_size_mb = os.path.getsize(tflite_path) / (1024 * 1024)
    print(f"Standard TFLite Model Size: {tflite_size_mb:.2f} MB")
    
    # 3. Convert to dynamic-range quantized TFLite
    print(f"Converting {active_model} to quantized TFLite format (Dynamic Range)...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    quant_tflite_model = converter.convert()
    with open(quant_tflite_path, "wb") as f:
        f.write(quant_tflite_model)
    quant_tflite_size_mb = os.path.getsize(quant_tflite_path) / (1024 * 1024)
    print(f"Quantized TFLite Model Size: {quant_tflite_size_mb:.2f} MB")
    
    # 4. Load test dataset for benchmarking
    print("Loading test dataset for benchmarking...")
    data_list = load_data(
        file_path=params.common.data_path,
        image_size=params.common.image_size,
        batch_size=params.common.batch_size,
        seed=params.common.seed
    )
    test_data = data_list[2]
    
    # Convert test dataset to numpy arrays for sample-by-sample evaluation
    test_images = []
    test_labels = []
    for imgs, lbls in test_data:
        test_images.append(imgs.numpy())
        test_labels.append(lbls.numpy())
    test_images = np.concatenate(test_images, axis=0)
    test_labels = np.concatenate(test_labels, axis=0).ravel().astype(int)
    
    # 5. Evaluate Keras Model
    keras_acc, keras_lat = evaluate_keras(model, test_images, test_labels)
    
    # 6. Evaluate Standard TFLite Model
    tflite_acc, tflite_lat = evaluate_tflite(tflite_path, test_images, test_labels)
    
    # 7. Evaluate Quantized TFLite Model
    quant_acc, quant_lat = evaluate_tflite(quant_tflite_path, test_images, test_labels)
    
    print("\n=========================================")
    print("DEPLOYMENT DEPLOYMENT COMPARISON SUMMARY")
    print("=========================================")
    print(f"Keras Model: Size = {keras_size_mb:.2f} MB, Acc = {keras_acc*100:.2f}%, Latency = {keras_lat:.2f} ms/image")
    print(f"Standard TFLite: Size = {tflite_size_mb:.2f} MB, Acc = {tflite_acc*100:.2f}%, Latency = {tflite_lat:.2f} ms/image")
    print(f"Quantized TFLite: Size = {quant_tflite_size_mb:.2f} MB, Acc = {quant_acc*100:.2f}%, Latency = {quant_lat:.2f} ms/image")
    print("=========================================\n")
    
    # Save a JSON containing benchmarks
    benchmark_data = {
        "model": active_model,
        "keras": {"size_mb": float(keras_size_mb), "accuracy": float(keras_acc), "latency_ms": float(keras_lat)},
        "tflite": {"size_mb": float(tflite_size_mb), "accuracy": float(tflite_acc), "latency_ms": float(tflite_lat)},
        "quantized_tflite": {"size_mb": float(quant_tflite_size_mb), "accuracy": float(quant_acc), "latency_ms": float(quant_lat)}
    }
    with open(os.path.join(tflite_dir, "benchmark.json"), "w") as f:
        json.dump(benchmark_data, f, indent=4)
        
    # Write a markdown comparison table file
    md_table = f"""# Deployment and Conversion Benchmarks for {active_model}

This benchmark was generated by `export_tflite.py` using sample-by-sample CPU inference on the 624 test images.

| Format | File Size (MB) | Accuracy | Avg CPU Latency (ms/img) | Size Reduction vs Keras | Accuracy Change |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Keras (.weights.h5)** | {keras_size_mb:.2f} MB | {keras_acc*100:.2f}% | {keras_lat:.2f} ms | Baseline | Baseline |
| **Standard TFLite (.tflite)** | {tflite_size_mb:.2f} MB | {tflite_acc*100:.2f}% | {tflite_lat:.2f} ms | {(1 - (tflite_size_mb / keras_size_mb))*100:.1f}% | {(tflite_acc - keras_acc)*100:+.2f}% |
| **Quantized TFLite (.tflite)** | {quant_tflite_size_mb:.2f} MB | {quant_acc*100:.2f}% | {quant_lat:.2f} ms | {(1 - (quant_tflite_size_mb / keras_size_mb))*100:.1f}% | {(quant_acc - keras_acc)*100:+.2f}% |
"""
    with open(os.path.join(tflite_dir, "benchmark_summary.md"), "w") as f:
        f.write(md_table)
        
    print(f"[SUCCESS] Exported benchmark and summary to {tflite_dir}")

if __name__ == "__main__":
    args_parser = argparse.ArgumentParser(description="Export Model to TFLite")
    args_parser.add_argument('--config', dest='config', required=True)
    args = args_parser.parse_args()
    params = load_params(args.config)
    export_tflite_model(params)
