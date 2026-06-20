#!/usr/bin/env python3
"""
===================================================================
PnemoXAI Backend API Server
===================================================================
Flask API server that handles image uploads and model inference
using TensorFlow Lite models.

Endpoints:
  GET  /api/health          - Server health check
  GET  /api/models          - List available models
  POST /api/predict         - Upload image and get prediction
===================================================================
"""

import os
import json
import numpy as np
import tensorflow as tf
import cv2
from io import BytesIO
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
import time
import uuid

# ===================================================================
# CONFIGURATION
# ===================================================================

ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'gif', 'bmp'}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
IMAGE_SIZE = 224
UPLOAD_FOLDER = 'uploads'
TEMP_FOLDER = 'temp'

# Create upload folders
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(TEMP_FOLDER, exist_ok=True)

# ===================================================================
# MODEL REGISTRY
# ===================================================================

MODELS_CONFIG = {
    "MobileNetV3": {
        "standard": "models/output/mobilenetv3.tflite",
        "quantized": "models/output/mobilenetv3_quantized.tflite",
        "name": "MobileNetV3-Small",
        "size_mb": 3.9,
        "size_mb_quantized": 1.13,
        "description": "Lightweight CNN optimized for mobile deployment"
    },
    "MobileNetV2": {
        "standard": "models/output/mobilenetv2.tflite",
        "quantized": "models/output/mobilenetv2_quantized.tflite",
        "name": "MobileNetV2",
        "size_mb": 9.1,
        "size_mb_quantized": 2.6,
        "description": "MobileNet baseline model"
    },
    "EfficientNet": {
        "standard": "models/output/efficientnet.tflite",
        "quantized": "models/output/efficientnet_quantized.tflite",
        "name": "EfficientNet-Lite0",
        "size_mb": 14.0,
        "size_mb_quantized": 3.7,
        "description": "EfficientNet lightweight architecture"
    }
}

# ===================================================================
# FLASK APP SETUP
# ===================================================================

app = Flask(__name__)
CORS(app)  # Enable Cross-Origin Requests for PWA
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# ===================================================================
# GLOBAL MODEL CACHE
# ===================================================================

model_cache = {}

def get_interpreter(model_name: str, use_quantized: bool = True):
    """Load or retrieve cached TFLite interpreter."""
    
    cache_key = f"{model_name}_{'quantized' if use_quantized else 'standard'}"
    
    if cache_key in model_cache:
        return model_cache[cache_key]
    
    if model_name not in MODELS_CONFIG:
        raise ValueError(f"Model {model_name} not found")
    
    model_config = MODELS_CONFIG[model_name]
    model_path = model_config['quantized' if use_quantized else 'standard']
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    print(f"[INFO] Loading {model_name} model: {model_path}")
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    model_cache[cache_key] = interpreter
    return interpreter

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path: str):
    """Load and preprocess image for model inference."""
    
    # Read image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not read image file")
    
    # Resize to 224x224
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    
    # Convert grayscale to RGB (3 channels)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    
    # Normalize to [0, 1]
    img_normalized = img_rgb.astype(np.float32) / 255.0
    
    # Add batch dimension
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    return img_batch

def run_inference(interpreter, image_array: np.ndarray):
    """Run inference on preprocessed image."""
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Measure inference time
    t_start = time.perf_counter()
    
    interpreter.set_tensor(input_details[0]['index'], image_array.astype(np.float32))
    interpreter.invoke()
    
    t_end = time.perf_counter()
    inference_time = (t_end - t_start) * 1000  # Convert to ms
    
    # Get output
    output_data = interpreter.get_tensor(output_details[0]['index'])
    confidence = float(output_data[0][0])
    
    # Interpret result
    predicted_label = 1 if confidence >= 0.5 else 0
    predicted_class = "PNEUMONIA" if predicted_label == 1 else "NORMAL"
    
    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence, 4),
        "inference_time_ms": round(inference_time, 2),
        "model_output": float(output_data[0][0])
    }

# ===================================================================
# API ENDPOINTS
# ===================================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """Server health check endpoint."""
    return jsonify({
        "status": "online",
        "timestamp": time.time(),
        "message": "PnemoXAI Backend API is running",
        "version": "1.0.0"
    }), 200

@app.route('/api/models', methods=['GET'])
def list_models():
    """List all available models."""
    
    models_list = []
    for model_name, config in MODELS_CONFIG.items():
        models_list.append({
            "id": model_name,
            "name": config['name'],
            "description": config['description'],
            "size_standard_mb": config['size_mb'],
            "size_quantized_mb": config['size_mb_quantized'],
            "available": os.path.exists(config['quantized'])
        })
    
    return jsonify({
        "total_models": len(models_list),
        "models": models_list
    }), 200

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Upload image and get prediction.
    
    Request:
        - multipart/form-data
        - file: Image file (JPEG, PNG)
        - model: Model name (MobileNetV3, MobileNetV2, EfficientNet)
        - use_quantized: Boolean (default: true)
    
    Response:
        {
            "success": true,
            "prediction": {
                "predicted_class": "PNEUMONIA",
                "confidence": 0.9557,
                "inference_time_ms": 2.45
            },
            "image_info": {
                "filename": "test.jpg",
                "size_bytes": 12345
            },
            "model_info": {
                "name": "MobileNetV3-Small",
                "type": "quantized"
            }
        }
    """
    
    try:
        # ===== STEP 1: Validate request =====
        if 'file' not in request.files:
            return jsonify({
                "success": False,
                "error": "No file provided",
                "message": "Please upload an image file"
            }), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({
                "success": False,
                "error": "Empty filename",
                "message": "Please select a file"
            }), 400
        
        if not allowed_file(file.filename):
            return jsonify({
                "success": False,
                "error": "Invalid file type",
                "message": f"Allowed formats: {', '.join(ALLOWED_EXTENSIONS)}"
            }), 400
        
        # ===== STEP 2: Get model parameters =====
        model_name = request.form.get('model', 'MobileNetV3')
        use_quantized = request.form.get('use_quantized', 'true').lower() == 'true'
        
        if model_name not in MODELS_CONFIG:
            return jsonify({
                "success": False,
                "error": "Invalid model",
                "message": f"Available models: {list(MODELS_CONFIG.keys())}"
            }), 400
        
        print(f"\n[API] Prediction request:")
        print(f"      Model: {model_name}")
        print(f"      Type: {'quantized' if use_quantized else 'standard'}")
        print(f"      File: {file.filename}")
        
        # ===== STEP 3: Save uploaded file =====
        filename = secure_filename(file.filename)
        file_id = str(uuid.uuid4())
        file_path = os.path.join(TEMP_FOLDER, f"{file_id}_{filename}")
        
        file.save(file_path)
        file_size = os.path.getsize(file_path)
        
        print(f"      Saved to: {file_path}")
        
        # ===== STEP 4: Load model =====
        interpreter = get_interpreter(model_name, use_quantized)
        
        # ===== STEP 5: Preprocess image =====
        img_array = preprocess_image(file_path)
        print(f"      Image shape: {img_array.shape}")
        
        # ===== STEP 6: Run inference =====
        prediction_result = run_inference(interpreter, img_array)
        
        print(f"      Prediction: {prediction_result['predicted_class']}")
        print(f"      Confidence: {prediction_result['confidence']}")
        print(f"      Time: {prediction_result['inference_time_ms']} ms")
        
        # ===== STEP 7: Prepare response =====
        response_data = {
            "success": True,
            "prediction": {
                "predicted_class": prediction_result['predicted_class'],
                "confidence": prediction_result['confidence'],
                "inference_time_ms": prediction_result['inference_time_ms'],
                "class_probabilities": {
                    "NORMAL": round(1.0 - prediction_result['model_output'], 4),
                    "PNEUMONIA": prediction_result['model_output']
                }
            },
            "image_info": {
                "filename": filename,
                "size_bytes": file_size,
                "saved_as": file_id
            },
            "model_info": {
                "name": MODELS_CONFIG[model_name]['name'],
                "model_id": model_name,
                "type": "quantized" if use_quantized else "standard",
                "size_mb": MODELS_CONFIG[model_name]['size_mb_quantized' if use_quantized else 'size_mb']
            },
            "timestamp": time.time()
        }
        
        # ===== STEP 8: Cleanup =====
        try:
            os.remove(file_path)
        except:
            pass
        
        return jsonify(response_data), 200
        
    except Exception as e:
        print(f"[ERROR] {str(e)}")
        return jsonify({
            "success": False,
            "error": "Internal server error",
            "message": str(e)
        }), 500

@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    """
    Predict multiple images at once.
    
    Request:
        - multipart/form-data with multiple files
        - files: Multiple image files
        - model: Model name
    """
    
    try:
        if 'files' not in request.files:
            return jsonify({
                "success": False,
                "error": "No files provided"
            }), 400
        
        files = request.files.getlist('files')
        model_name = request.form.get('model', 'MobileNetV3')
        use_quantized = request.form.get('use_quantized', 'true').lower() == 'true'
        
        if model_name not in MODELS_CONFIG:
            return jsonify({
                "success": False,
                "error": "Invalid model"
            }), 400
        
        interpreter = get_interpreter(model_name, use_quantized)
        results = []
        
        for file in files:
            if not allowed_file(file.filename):
                continue
            
            filename = secure_filename(file.filename)
            file_id = str(uuid.uuid4())
            file_path = os.path.join(TEMP_FOLDER, f"{file_id}_{filename}")
            
            file.save(file_path)
            
            try:
                img_array = preprocess_image(file_path)
                prediction = run_inference(interpreter, img_array)
                
                results.append({
                    "filename": filename,
                    "prediction": prediction['predicted_class'],
                    "confidence": prediction['confidence'],
                    "inference_time_ms": prediction['inference_time_ms'],
                    "success": True
                })
            except Exception as e:
                results.append({
                    "filename": filename,
                    "error": str(e),
                    "success": False
                })
            finally:
                try:
                    os.remove(file_path)
                except:
                    pass
        
        return jsonify({
            "success": True,
            "total_processed": len(results),
            "results": results,
            "model_info": {
                "name": MODELS_CONFIG[model_name]['name'],
                "type": "quantized" if use_quantized else "standard"
            }
        }), 200
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get API usage statistics."""
    return jsonify({
        "cached_models": len(model_cache),
        "temp_folder_size_mb": sum(os.path.getsize(os.path.join(TEMP_FOLDER, f)) 
                                    for f in os.listdir(TEMP_FOLDER) 
                                    if os.path.isfile(os.path.join(TEMP_FOLDER, f))) / (1024*1024),
        "available_models": list(MODELS_CONFIG.keys())
    }), 200

# ===================================================================
# ERROR HANDLERS
# ===================================================================

@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large."""
    return jsonify({
        "success": False,
        "error": "File too large",
        "message": f"Maximum file size: {MAX_FILE_SIZE / (1024*1024):.0f} MB"
    }), 413

@app.errorhandler(404)
def not_found(error):
    """Handle 404."""
    return jsonify({
        "success": False,
        "error": "Not found",
        "message": "Endpoint not found. Try /api/health or /api/models"
    }), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500."""
    return jsonify({
        "success": False,
        "error": "Internal server error",
        "message": str(error)
    }), 500

# ===================================================================
# MAIN
# ===================================================================

if __name__ == '__main__':
    print("\n" + "="*70)
    print("PnemoXAI Backend API Server")
    print("="*70)
    print("\n[INFO] Starting Flask API server...")
    print("[INFO] API will be available at http://localhost:5000")
    print("\n[ENDPOINTS]")
    print("  GET  http://localhost:5000/api/health       - Health check")
    print("  GET  http://localhost:5000/api/models       - List models")
    print("  POST http://localhost:5000/api/predict      - Predict single image")
    print("  POST http://localhost:5000/api/batch-predict - Predict multiple images")
    print("  GET  http://localhost:5000/api/stats        - API statistics")
    print("\n[CORS ENABLED] - PWA can communicate from any origin")
    print("="*70 + "\n")
    
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        use_reloader=False  # Disable auto-reload to avoid duplicate model loading
    )
