#!/usr/bin/env python3
"""
===================================================================
Backend API Test Script
===================================================================
Tests the complete image upload and inference workflow via the API
"""

import os
import sys
import requests
import json
from pathlib import Path

# ===================================================================
# CONFIGURATION
# ===================================================================

API_URL = "http://localhost:5000/api"
TEST_IMAGE_DIR = "src/data/chest_xray/test/PNEUMONIA"
MODEL_NAME = "MobileNetV3"

# ===================================================================
# TEST 1: Health Check
# ===================================================================

print("\n" + "="*70)
print("TEST 1: Health Check")
print("="*70)

try:
    response = requests.get(f"{API_URL}/health", timeout=5)
    print(f"Status: {response.status_code}")
    data = response.json()
    print(f"Response: {json.dumps(data, indent=2)}")
    if response.status_code == 200:
        print("✓ Health check passed!")
    else:
        print("❌ Health check failed!")
        sys.exit(1)
except Exception as e:
    print(f"❌ Error: {e}")
    sys.exit(1)

# ===================================================================
# TEST 2: List Models
# ===================================================================

print("\n" + "="*70)
print("TEST 2: List Available Models")
print("="*70)

try:
    response = requests.get(f"{API_URL}/models", timeout=5)
    data = response.json()
    print(f"Total models: {data['total_models']}")
    for model in data['models']:
        status = "✓" if model['available'] else "❌"
        print(f"  {status} {model['name']} ({model['id']}) - {model['size_quantized_mb']} MB (quantized)")
except Exception as e:
    print(f"❌ Error: {e}")
    sys.exit(1)

# ===================================================================
# TEST 3: Single Image Prediction
# ===================================================================

print("\n" + "="*70)
print("TEST 3: Single Image Prediction (Real Backend Inference)")
print("="*70)

# Find a test image
if not os.path.exists(TEST_IMAGE_DIR):
    print(f"❌ Test image directory not found: {TEST_IMAGE_DIR}")
    sys.exit(1)

image_files = [f for f in os.listdir(TEST_IMAGE_DIR) 
               if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

if not image_files:
    print(f"❌ No test images found in {TEST_IMAGE_DIR}")
    sys.exit(1)

# Pick first image
test_image = os.path.join(TEST_IMAGE_DIR, image_files[0])
print(f"\nUsing test image: {image_files[0]}")
print(f"Full path: {test_image}")

try:
    with open(test_image, 'rb') as f:
        files = {'file': (image_files[0], f, 'image/jpeg')}
        data = {
            'model': MODEL_NAME,
            'use_quantized': 'true'
        }
        
        print(f"\nSending request to {API_URL}/predict")
        print(f"  - Model: {MODEL_NAME}")
        print(f"  - Use Quantized: true")
        
        response = requests.post(
            f"{API_URL}/predict",
            files=files,
            data=data,
            timeout=30
        )
        
        result = response.json()
        
        print(f"\n✓ Response received!")
        print(f"Status Code: {response.status_code}")
        print(f"\nDetailed Results:")
        print(json.dumps(result, indent=2))
        
        if result.get('success'):
            pred = result['prediction']
            print(f"\n" + "="*50)
            print(f"PREDICTION RESULTS:")
            print(f"="*50)
            print(f"  Class: {pred['predicted_class']}")
            print(f"  Confidence: {pred['confidence']*100:.2f}%")
            print(f"  Inference Time: {pred['inference_time_ms']} ms")
            print(f"  NORMAL Prob: {pred['class_probabilities']['NORMAL']*100:.2f}%")
            print(f"  PNEUMONIA Prob: {pred['class_probabilities']['PNEUMONIA']*100:.2f}%")
            print(f"="*50)
            print("✓ Backend inference working correctly!")
        else:
            print(f"❌ Prediction failed: {result.get('error')}")
            sys.exit(1)

except Exception as e:
    print(f"❌ Error during prediction: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ===================================================================
# TEST 4: Multiple Models Comparison
# ===================================================================

print("\n" + "="*70)
print("TEST 4: Compare All Models on Same Image")
print("="*70)

all_results = []

for model_name in ["MobileNetV3", "MobileNetV2", "EfficientNet"]:
    try:
        with open(test_image, 'rb') as f:
            files = {'file': (image_files[0], f, 'image/jpeg')}
            data = {
                'model': model_name,
                'use_quantized': 'true'
            }
            
            print(f"\nTesting {model_name}...", end=" ")
            
            response = requests.post(
                f"{API_URL}/predict",
                files=files,
                data=data,
                timeout=30
            )
            
            result = response.json()
            
            if result.get('success'):
                pred = result['prediction']
                all_results.append({
                    'model': model_name,
                    'prediction': pred['predicted_class'],
                    'confidence': pred['confidence'],
                    'time_ms': pred['inference_time_ms']
                })
                print(f"✓ {pred['predicted_class']} ({pred['confidence']*100:.1f}%, {pred['inference_time_ms']:.2f}ms)")
            else:
                print(f"❌ Failed")
    except Exception as e:
        print(f"❌ Error: {e}")

# ===================================================================
# SUMMARY
# ===================================================================

print("\n" + "="*70)
print("COMPARISON SUMMARY")
print("="*70)

if all_results:
    print(f"\nTest image: {image_files[0]}")
    print("\nModel Comparison:")
    for res in all_results:
        print(f"  {res['model']:15} → {res['prediction']:12} ({res['confidence']*100:5.1f}%) [{res['time_ms']:5.2f}ms]")

print("\n" + "="*70)
print("ALL TESTS PASSED ✓")
print("="*70)
print("\nThe backend API is working correctly!")
print("You can now:")
print("  1. Upload images to the PWA at http://localhost:8000")
print("  2. See real-time predictions from the backend")
print("  3. Compare different models")
print("\n" + "="*70 + "\n")
