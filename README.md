# Efficient and Trustworthy Pneumonia Detection Using Lightweight CNNs with Explainable AI

This repository contains the code, data structures, evaluation pipelines, and research summaries for our semester mini-project focused on detecting pneumonia from Chest X-Ray (CXR) scans. 

Our main objective is to design and recommend a lightweight convolutional neural network (CNN) optimized for low-resource environments (offline PWA and mobile deployment) that maintains high clinical safety (recall) and transparency (Explainable AI via Grad-CAM and Score-CAM).

---

## 📌 Project Road Map & Phase Summaries

The project has been completed across six sequential development and evaluation phases:

1. **[Phase 1 Summary — Model Training & Evaluation](file:///Users/nimnada_nk/University/Hons%20Degree%20Program/Semester%201/CSC_4133%20-%20Neural%20Networks/Research_Project_Mini/NN-Research/Phase_1_Summary.md)**
   * Set up model pipelines for **MobileNetV3-Small**, **EfficientNet-Lite0**, **ShuffleNetV2 1.0x**, and **MobileNetV2** (baseline).
   * Handled severe dataset class imbalance using inverse frequency class weighting.
   * Documented GPU-accelerated training checkpoints and testing metrics.

2. **[Phase 2 Summary — Quantitative Evaluation](file:///Users/nimnada_nk/University/Hons%20Degree%20Program/Semester%201/CSC_4133%20-%20Neural%20Networks/Research_Project_Mini/NN-Research/Phase_2_Summary.md)**
   * Generated resource efficiency metrics: parameter count, FP32 checkpoint size, and CPU inference latency.
   * Converted checkpoints to standard and post-training dynamic-range quantized TensorFlow Lite (`.tflite`) formats.
   * Plotted ROC curves, Precision-Recall curves, and training history curves.

3. **[Phase 3 Summary — Explainable AI (XAI) Evidence](file:///Users/nimnada_nk/University/Hons%20Degree%20Program/Semester%201/CSC_4133%20-%20Neural%20Networks/Research_Project_Mini/NN-Research/Phase_3_Summary.md)**
   * Implemented Grad-CAM and Score-CAM heatmaps for model layers.
   * Developed a spatial-activation heuristic to classify focus into *Lung-focused*, *Mixed*, *Artifact-focused*, and *Unclear/low-signal*.
   * Audited model decision-making pathways to identify label or marker shortcut learning.

4. **[Phase 4 Summary — Final Model Selection](file:///Users/nimnada_nk/University/Hons%20Degree%20Program/Semester%201/CSC_4133%20-%20Neural%20Networks/Research_Project_Mini/NN-Research/Phase_4_Summary.md)**
   * Collated results into a final multi-criteria decision table.
   * Highlighted clinical trade-offs between accuracy, sensitivity (recall), footprint size, latency, and focus alignment.
   * Formulated the final selection recommendation.

5. **[Phase 5 Summary — Model Conversion and Benchmarking](file:///Users/nimnada_nk/University/Hons%20Degree%20Program/Semester%201/CSC_4133%20-%20Neural%20Networks/Research_Project_Mini/NN-Research/Phase_5_Summary.md)**
   * Converted Keras checkpoint weights to Standard and Dynamic Range Quantized TensorFlow Lite (`.tflite`) formats.
   * Benchmarked exact model file sizes, CPU latencies, and validation accuracy drops on the test set.

6. **[Phase 6 Summary — PWA Prototype Finalization](file:///Users/nimnada_nk/University/Hons%20Degree%20Program/Semester%201/CSC_4133%20-%20Neural%20Networks/Research_Project_Mini/NN-Research/Phase_6_Summary.md)**
   * Completed frontend integration for model and xAI visualization.
   * Added PWA manifest and service worker caching logic.
   * Documented user-facing clinical compliance warnings and offline/installable layouts.

---

## 📊 Deployment Comparison (MobileNetV3-Small)

Below are the deployment and conversion metrics generated during Phase 5 for our final selected model:

| Format | File Size (MB) | Test Accuracy | Avg CPU Latency (ms/img) | Size Reduction vs Keras | Accuracy Change vs Keras |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Keras (.weights.h5)** | 4.84 MB | 86.38% | 80.06 ms | Baseline | Baseline |
| **Standard TFLite (.tflite)** | 3.84 MB | 86.38% | 1.69 ms | 20.7% | +0.00% |
| **Quantized TFLite (.tflite)** | 1.13 MB | 84.62% | 1.16 ms | **76.6%** | -1.76% |

---

## 🏆 Recommendation Statement

> [!IMPORTANT]
> **“Based on the combined performance, efficiency, and explainability results, MobileNetV3-Small is selected as the most suitable lightweight CNN for low-resource pneumonia detection.”**

For an in-depth breakdown of the project directories, setup steps, and bug resolution details, check the comprehensive architecture guide: **[Project Architecture & Guide](file:///Users/nimnada_nk/University/Hons%20Degree%20Program/Semester%201/CSC_4133%20-%20Neural%20Networks/Research_Project_Mini/NN-Research/supporting_docs/research_project_analysis.md)**.
