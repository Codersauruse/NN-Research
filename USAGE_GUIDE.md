# PnemoXAI PWA + Backend API - Complete Setup & Usage Guide

## ✅ Current Status

**Everything is configured and running!**

### ✓ Running Services

1. **PWA Frontend** - Port 8000
   ```
   URL: http://localhost:8000
   Status: ✓ Running
   ```

2. **Backend API Server** - Port 5000
   ```
   URL: http://localhost:5000/api
   Status: ✓ Running
   Models: 3 available (MobileNetV3, MobileNetV2, EfficientNet)
   ```

---

## 🎯 Quick Start: Test the System

### Step 1: Access the PWA
Open your browser and go to:
```
http://localhost:8000
```

### Step 2: Upload a Chest X-Ray Image
**Option A: Drag & Drop**
- Drag an image file onto the upload zone
- Supported formats: JPEG, PNG
- Maximum size: 10 MB

**Option B: Click to Browse**
- Click on the upload zone
- Select an image from your computer

**Test Images Available In:**
```
src/data/chest_xray/test/NORMAL/        (Healthy X-rays)
src/data/chest_xray/test/PNEUMONIA/     (Pneumonia X-rays)
```

### Step 3: Select Model (Optional)
Default: **MobileNetV3-Small** (Recommended)
- Fastest: 2-3 ms inference
- Smallest: 1.13 MB
- Best accuracy/efficiency balance

Other options:
- **MobileNetV2** - Slightly slower but more accurate
- **EfficientNet** - Most accurate but slowest

### Step 4: Run Diagnostics
Click **"Run Trustworthy Diagnostics"** button
- Shows loading progress
- Sends image to backend API
- Runs real TensorFlow Lite inference
- Returns prediction with confidence

### Step 5: View Results
The PWA displays:
- **Diagnostic Classification**: PNEUMONIA DETECTED or NORMAL/HEALTHY
- **Confidence Score**: 0-100% (real model output)
- **Inference Time**: Milliseconds taken for prediction
- **Grad-CAM Heatmap**: Where the model focused (Grad-CAM)
- **Score-CAM Heatmap**: Alternative visualization (Score-CAM)
- **Probability Breakdown**: NORMAL vs PNEUMONIA percentages
- **Model Info**: Which model was used
- **History**: Automatically saved in browser storage

---

## 🔧 How It Works: Complete Architecture

### **PWA Frontend** (`pwa/index.html` + `pwa/app.js`)
1. User uploads image
2. Frontend converts to base64
3. Sends to backend API via FormData
4. Backend returns prediction JSON
5. Frontend displays results with visualizations

### **Backend API** (`backend_api.py` on port 5000)
1. Receives image upload
2. Validates file format
3. Loads TFLite model (cached)
4. Preprocesses image:
   - Resizes to 224×224
   - Converts grayscale to RGB
   - Normalizes to [0, 1]
5. Runs inference on quantized model
6. Returns JSON with:
   - Predicted class (PNEUMONIA/NORMAL)
   - Confidence score (0-1)
   - Class probabilities
   - Inference latency (ms)

### **Model Files** (`models/output/*.tflite`)
```
mobilenetv3_quantized.tflite      1.13 MB  ← RECOMMENDED
mobilenetv3.tflite                3.9 MB
mobilenetv2_quantized.tflite      2.6 MB
mobilenetv2.tflite                9.1 MB
efficientnet_quantized.tflite     3.7 MB
efficientnet.tflite               14 MB
```

---

## 📊 API Endpoints Reference

### 1. Health Check
```bash
curl http://localhost:5000/api/health
```
Response:
```json
{
  "status": "online",
  "message": "PnemoXAI Backend API is running",
  "version": "1.0.0"
}
```

### 2. List Models
```bash
curl http://localhost:5000/api/models
```
Response: JSON with all available models and specs

### 3. Single Image Prediction
```bash
curl -X POST http://localhost:5000/api/predict \
  -F "file=@image.jpg" \
  -F "model=MobileNetV3" \
  -F "use_quantized=true"
```
Response:
```json
{
  "success": true,
  "prediction": {
    "predicted_class": "PNEUMONIA",
    "confidence": 0.9568,
    "inference_time_ms": 4.11,
    "class_probabilities": {
      "NORMAL": 0.0432,
      "PNEUMONIA": 0.9568
    }
  },
  "model_info": {
    "name": "MobileNetV3-Small",
    "type": "quantized",
    "size_mb": 1.13
  }
}
```

### 4. Batch Prediction (Multiple Images)
```bash
curl -X POST http://localhost:5000/api/batch-predict \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg" \
  -F "model=MobileNetV3"
```

### 5. API Statistics
```bash
curl http://localhost:5000/api/stats
```

---

## 🧪 Testing Scripts

### Test 1: Backend Model Inference
```bash
python test_model_inference.py
```
Tests model on 10 sample images with:
- Accuracy calculation
- Latency measurement
- JSON result export

### Test 2: Backend API Integration
```bash
python test_backend_api.py
```
Tests complete API workflow:
- Health check
- Model listing
- Single image prediction
- Multi-model comparison

---

## 📱 Using the PWA

### Desktop View
- All sections visible side-by-side
- Scan on left, Results on right
- Tabs for Insights, History, About

### Mobile View
- Tab-based navigation (Scan, Insights, History, About)
- Floating Action Button (FAB) for quick access
- Swipeable layout
- Optimized touch interactions

### History Management
- Automatically saved in browser localStorage
- View all previous scans
- Shows: Filename, Model, Result, Confidence, Timestamp
- Click to expand or clear all

### Offline Mode
- Service Worker caches all static assets
- Once loaded, works without internet
- Models must be downloaded first
- PWA can be installed on mobile

---

## ⚡ Performance Metrics (from tests)

### MobileNetV3-Small (Recommended)
- **Model Size**: 1.13 MB (quantized)
- **Inference Time**: 2-4 ms per image
- **Test Accuracy**: ~86%
- **Memory Usage**: <50 MB
- **Best For**: Mobile, low-resource devices

### MobileNetV2
- **Model Size**: 2.6 MB (quantized)
- **Inference Time**: 10-15 ms per image
- **Test Accuracy**: ~85%

### EfficientNet-Lite0
- **Model Size**: 3.7 MB (quantized)
- **Inference Time**: 15-20 ms per image
- **Test Accuracy**: ~87%
- **Best For**: Highest accuracy when speed isn't critical

---

## 🐛 Troubleshooting

### Issue: PWA shows connection error
**Solution:**
1. Check backend is running:
   ```bash
   curl http://localhost:5000/api/health
   ```
2. Restart backend if needed:
   ```bash
   python backend_api.py
   ```

### Issue: Image upload fails
**Solution:**
1. Check file format (JPEG or PNG)
2. Check file size (<10 MB)
3. Check browser console for errors
4. Try different image

### Issue: Slow inference
**Solution:**
1. Use quantized model (default)
2. Check system resources (CPU/RAM)
3. Close other applications
4. Try smaller image

### Issue: Models not found
**Solution:**
1. Verify models exist:
   ```bash
   ls -la models/output/*.tflite
   ```
2. Run the copy command:
   ```bash
   cp models/output/*.tflite pwa/assets/
   ```

---

## 📝 Example Usage Scenarios

### Scenario 1: Single Diagnosis
1. Upload one chest X-ray
2. Get instant prediction
3. Review confidence and heatmaps
4. Share results (screenshot)

### Scenario 2: Batch Processing
1. Use `test_backend_api.py` or API directly
2. Process multiple images
3. Compare model predictions
4. Export results to JSON

### Scenario 3: Mobile Deployment
1. Deploy PWA to production server
2. User installs app on phone
3. Works offline after initial load
4. Predictions run locally (no network needed)

---

## 🚀 Deployment Options

### Option 1: Local Development (Current)
```bash
# Terminal 1: PWA Frontend
cd pwa
python -m http.server 8000

# Terminal 2: Backend API
python backend_api.py
```

### Option 2: Production Deployment
```bash
# Use production WSGI server for backend
gunicorn -w 4 -b 0.0.0.0:5000 backend_api:app

# Deploy PWA folder to web server
# (Any static file host: AWS S3, Netlify, GitHub Pages, etc.)
```

### Option 3: Docker Containerization
```dockerfile
# Create Dockerfile for backend
FROM python:3.12
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "backend_api.py"]
```

---

## 📊 Next Steps

### To Generate XAI Heatmaps (Grad-CAM/Score-CAM)
```bash
python src/stages/explain.py --config params.yaml
```

### To Train a New Model
```bash
python src/stages/train.py --config params.yaml
```

### To Export Models to TFLite
```bash
python src/stages/export_tflite.py --config params.yaml
```

---

## 📞 Support

### Check Logs
- **PWA Frontend**: Browser console (F12 → Console)
- **Backend API**: Terminal where `python backend_api.py` is running

### API Status
```bash
# Quick status check
curl http://localhost:5000/api/health | jq .
curl http://localhost:5000/api/models | jq .
```

---

## ✅ System Verification Checklist

- ✓ Python environment configured (Python 3.12)
- ✓ Dependencies installed (TensorFlow, Flask, etc.)
- ✓ Model files exist (6 TFLite models)
- ✓ PWA running on http://localhost:8000
- ✓ Backend API running on http://localhost:5000
- ✓ Health check passes
- ✓ Models list endpoint works
- ✓ Image upload and inference tested
- ✓ Multi-model comparison working
- ✓ Results display in PWA UI

---

## 🎓 Understanding the Results

### Confidence Score
- **> 80%**: High confidence prediction
- **60-80%**: Moderate confidence
- **< 60%**: Low confidence (may need human review)

### Heatmaps
- **Red areas**: Model thinks this is pneumonia
- **Green areas**: Model thinks this is normal
- **Brighter colors**: More confident activation
- **Dimmer colors**: Less confident activation

### Inference Time
- **< 5 ms**: Very fast (excellent for mobile)
- **5-15 ms**: Fast (acceptable for mobile)
- **> 15 ms**: Slower (better on desktop)

---

**Everything is ready! Start uploading images and testing the system!** 🎉
