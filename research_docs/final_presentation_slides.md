---
marp: true
theme: gaia
_class: lead
paginate: true
backgroundColor: #0f172a
color: #f8fafc
style: |
  section {
    font-family: 'Inter', sans-serif;
    padding: 40px;
    font-size: 22px;
  }
  h1 {
    color: #38bdf8;
  }
  h2 {
    color: #e2e8f0;
  }
  footer {
    font-size: 14px;
    color: #64748b;
  }
  .highlight {
    color: #38bdf8;
    font-weight: bold;
  }
  .safety {
    color: #f87171;
    font-weight: bold;
  }
  .green {
    color: #4ade80;
    font-weight: bold;
  }
---

# Efficient and Trustworthy Pneumonia Detection Using Lightweight CNNs with Explainable AI

### B.Sc. in Computer Science and Technology Capstone Project

**Presenters:** A.P.N.K. Abeysekara & A.S. Jayaranga  
**Supervisor:** Dr. Suneth Pathirana  
**Department of Computer Science and Technology**  
**Uva Wellassa University of Sri Lanka**  

---

## 1. Introduction & The Problem

* **Clinical Screening Burden**:
  * Pneumonia is the leading global infectious cause of childhood mortality.
  * Rural and low-resource clinics face a severe shortage of expert radiologists.
* **The "Black-Box" Opacity Barrier**:
  * Clinicians resist deep learning models due to a lack of transparency.
  * Models can learn shortcuts (e.g., text labels, scanner borders) instead of lung pathology.
* **Edge Deployment Constraints**:
  * Standard clinical models are computationally heavy, requiring high-end GPUs.
  * Offline availability is mandatory in clinics with unstable internet connectivity.

<!-- speaker
Good morning everyone. Welcome to our capstone presentation. Today, we will discuss our research on building an efficient and trustworthy pneumonia detection tool. 

The primary clinical issue we address is the severe shortage of radiologists in low-resource environments. While deep learning models offer high diagnostic accuracy, they suffer from two major deployment barriers. First, they are black boxes—clinicians cannot see their reasoning, and models often learn "shortcut" markers instead of clinical features. Second, these models are too computationally heavy to run locally in clinics that lack GPU servers or stable internet connections.
-->

---

## 2. Research Gap

* **Heuristic Visual Auditing**:
  * Most visual explainability studies rely on subjective manual visual checks.
  * Lack of quantitative metrics to evaluate heatmap alignment with anatomy.
* **Hardware-Explainability Balance**:
  * Large models are not deployable; lightweight models are often untested for explainability.
  * TF-Hub models (e.g., EfficientNet-Lite) behave as black-boxes, blocking gradient extraction.
* **Zero-Server Edge Inference**:
  * Most deployments use cloud APIs, violating offline constraints.
  * Lack of lightweight client-side applications carrying local quantized models.

<!-- speaker
Looking at past research, we identified three critical gaps. First, visual explainability methods like Grad-CAM are usually audited subjectively; there is no standardized quantitative way to measure if a model focuses on the lungs. Second, pre-trained feature extractors like EfficientNet-Lite are packaged as black-box layers, preventing intermediate gradient access. Lastly, most clinical deployments rely on server-side APIs, which fail in offline, low-resource settings. We aim to solve all three issues.
-->

---

## 3. Research Objectives

* **Objective 1: Model Comparative Study**:
  * Evaluate lightweight CNNs (MobileNetV3, ShuffleNetV2, EfficientNet-Lite) with class weights.
* **Objective 2: Visual Audit Framework**:
  * Generate and accelerate Grad-CAM and Score-CAM visual maps.
  * Construct a spatial-energy heuristic to score anatomical focus automatically.
* **Objective 3: Dynamic Quantization**:
  * Convert models to Standard and Quantized TFLite formats to minimize latency.
* **Objective 4: Offline PWA Packaging**:
  * Package the model into an installable Progressive Web App for client-side screening.

<!-- speaker
To address these gaps, our project has four clear objectives:
1. Conduct a comparative study of lightweight architectures adjusting for class imbalance.
2. Implement Grad-CAM and Score-CAM, and develop a spatial-activation energy heuristic to audit their focus.
3. Apply post-training quantization to reduce file size and CPU latency.
4. Integrate the final model into an offline, installable Progressive Web App called PneumoScan.
-->

---

## 4. Dataset & Preprocessing

* **Dataset Details (Kermany et al.)**:
  * 5,863 frontal chest radiographs (1,583 Normal, 4,280 Pneumonia).
  * Severe class imbalance of 3:1 in the training set.
* **Preprocessing Pipeline**:
  * Bilinear resizing to $224 \times 224 \times 3$.
  * Data Augmentation: Horizontal flips, random rotations (20%), zooms (20%), brightness, and contrast.
* **Handling Class Imbalance**:
  * Inverse-frequency class weighting computed at compile time:
    $$w_{\text{normal}} = 2.0, \quad w_{\text{pneumonia}} \approx 0.67$$

<!-- speaker
We utilize the Kermany dataset containing 5,863 radiographs. To handle the severe 3:1 class imbalance, we implemented inverse-frequency class weighting. This scales up the minority class loss contribution during training so the model pays equal attention to normal and infected cases. We resized images to 224x224 and applied spatial augmentations to improve generalization.
-->

---

## 5. Candidate Model Architectures

* **MobileNetV3-Small (Proposed)**:
  * 1.01M parameters, pre-trained on ImageNet.
  * Inverted residual blocks with hardware-aware NAS.
  * Integrates Squeeze-and-Excitation attention blocks.
* **ShuffleNetV2 1.0x**:
  * 1.40M parameters, trained from scratch.
  * Utilizes channel split and channel shuffle operations.
* **EfficientNet-Lite0**:
  * 3.57M parameters, pre-trained via TF-Hub.
  * Uniform scaling of width, depth, and resolution.
* **MobileNetV2 (Baseline)**:
  * 2.42M parameters, pre-trained baseline model.

<!-- speaker
We evaluated four lightweight models. MobileNetV3-Small features squeeze-and-excitation attention blocks and only 1.01 million parameters. ShuffleNetV2 is trained from scratch to see if it avoids ImageNet border biases. EfficientNet-Lite0 represents the state-of-the-art parameters-to-accuracy ratio, and MobileNetV2 acts as our baseline comparison.
-->

---

## 6. Classification & Training Head

* **Unified Classification Head Layout**:
  $$\text{Backbone Features} \rightarrow \text{GlobalAveragePooling2D} \rightarrow \text{Dense (128 units, ReLU)} \rightarrow \text{Dropout (0.2)} \rightarrow \text{Dense (1, Sigmoid)}$$
* **Optimizer**: Adam (Learning Rate: $10^{-3}$)
* **Compilation Loss**: Binary Cross-Entropy
* **Callbacks for Precision Tuning**:
  * **Early Stopping**: Halts training if validation loss stagnates for 5 epochs.
  * **Reduce LR on Plateau**: Divides learning rate by 5 when validation loss plateaus.

<!-- speaker
Each model is appended with a custom classification head consisting of Global Average Pooling, a Dense layer of 128 units with ReLU, a Dropout layer of 0.2 to prevent overfitting, and a final Sigmoid node. We optimized using Adam and incorporated Early Stopping and learning rate reduction callbacks to ensure precise convergence.
-->

---

## 7. Explainable AI & Heuristic Auditing

* **Saliency Mapping**:
  * **Grad-CAM**: Gradient-based. Fast, but gradients can introduce high-frequency noise.
  * **Score-CAM**: Gradient-free. Upsamples activation maps to mask inputs, measuring output score changes.
* **Batched Score-CAM Optimization**:
  * Pre-generates all channel-masked inputs and runs them in a single batch pass.
  * Achieved a <span class="highlight">100× speedup</span> (execution time reduced to under 2s).
* **Spatial-Energy Focus Heuristic**:
  * Maps heatmaps to anatomical binary masks ($M_{\text{lung}}$ vs. $M_{\text{art}}$).
  * Classifies focus: **Lung-focused**, **Artifact-focused**, **Mixed**, or **Unclear**.

<!-- speaker
For explainability, we target the last convolutional layer of each model. We implement Grad-CAM and Score-CAM. Crucially, we optimized Score-CAM by pre-generating all channel masks and passing them as a single tensor to model.predict, accelerating extraction time by 100-fold. 

To audit the models, we built a spatial-activation energy heuristic. It maps the heatmaps to anatomical binary masks of the lung fields and borders, automatically classifying the focus as Lung-focused, Artifact-focused, Mixed, or Unclear.
-->

---

## 8. Quantitative Diagnostic Results

* Evaluated on the held-out test dataset of 624 chest X-rays.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV3-Small** | 86.38% | 82.80% | <span class="green">98.72%</span> | 90.06% | <span class="highlight">0.9641</span> | <span class="green">5</span> |
| EfficientNet-Lite0 | <span class="highlight">89.90%</span> | 91.18% | 92.82% | <span class="highlight">91.99%</span> | 0.9572 | 28 |
| ShuffleNetV2 1.0x | 70.19% | 94.35% | 55.64% | 70.00% | 0.8426 | 173 |
| MobileNetV2 (Baseline) | 85.26% | <span class="highlight">96.27%</span> | 79.49% | 87.08% | 0.9565 | 80 |

* **Recall Safety Priority**:
  * In clinical screening, minimizing false negatives (FN) is paramount.
  * **MobileNetV3-Small missed only 5 cases** (vs. 28 for EfficientNet, 80 for MobileNetV2).

<!-- speaker
Let us look at the test set classification performance. In clinical screening, Recall is our primary safety metric because missing a diagnosis is a severe hazard. 

MobileNetV3-Small achieved an outstanding Recall of 98.72%, missing only 5 out of 390 pneumonia cases. EfficientNet-Lite0 reports a slightly higher overall accuracy of 89.90%, but it missed 28 cases. MobileNetV2 missed 80. This highlights MobileNetV3-Small's clinical screening safety.
-->

---

## 9. Computational Edge Efficiency

* Measured sample-by-sample CPU inference speed and footprint sizes.

| Model | Parameters | FP32 Size | CPU Latency | Std TFLite | Quant TFLite |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV3-Small** | <span class="green">1,013,105</span> | <span class="green">4.84 MB</span> | <span class="green">1.91 ms</span> | <span class="green">3.84 MB</span> | <span class="green">1.13 MB</span> |
| EfficientNet-Lite0 | 3,577,121 | 15.05 MB | 4.47 ms | 13.43 MB | 3.69 MB |
| ShuffleNetV2 1.0x | 1,401,113 | 16.56 MB | 2.08 ms | 5.29 MB | 1.48 MB |
| MobileNetV2 (Baseline) | 2,422,081 | 10.93 MB | 4.17 ms | 9.07 MB | 2.54 MB |

* **Quantization Impact (MobileNetV3-Small)**:
  * Dynamic range quantization reduces the model footprint to <span class="highlight">1.13 MB</span> (76.6% reduction).
  * Latency drops to <span class="highlight">1.16 ms/image</span> on CPU (a 69× speedup vs Keras baseline).
  * Test accuracy drops by a minor, highly acceptable **1.76%** (86.38% to 84.62%).

<!-- speaker
Next, we analyzed edge efficiency. MobileNetV3-Small is our most efficient model, containing only 1 million parameters. 

By applying Post-Training Dynamic Range Quantization, we compressed the model size to just 1.13 MB, a 76.6% reduction from the float32 baseline. The CPU inference latency fell to 1.16 ms per image, which is a 69-fold speedup compared to running within the Keras framework. This minor conversion cost only 1.76% in accuracy drop, which is highly acceptable for offline edge deployment.
-->

---

## 10. Visual Trustworthiness Auditing

* Applied the spatial-activation focus classifier across the test set.

| Model | Lung-focused | Mixed | Artifact-focused | Unclear | % Lung-focused |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV3-Small** | 384 | 176 | 64 | 0 | **61.54%** |
| ShuffleNetV2 1.0x | 407 | 158 | 58 | 1 | **65.22%** |
| MobileNetV2 (Baseline) | 354 | 75 | 195 | 0 | **56.73%** |

* **The Shortcut Learning Threat (MobileNetV2)**:
  * MobileNetV2 was distracted by text markers in <span class="safety">31.25% of cases</span>.
  * **EfficientNet-Lite0** behaves as a black-box, preventing intermediate gradient extraction when loaded from TF-Hub.
  * **ShuffleNetV2** (scratch-trained) achieved the highest lung focus (**65.22%**).

<!-- speaker
Our explainability focus classification shows the risk of relying purely on classification accuracy. 

MobileNetV2 baseline was distracted by peripheral labels, markers, or scanner borders in 31.25% of all test cases, meaning its classifications were often based on shortcut learning. 

ShuffleNetV2, because it was trained from scratch without ImageNet weight biases, achieved the highest rate of lung focus at 65.22%. MobileNetV3-Small achieved a strong 61.54% lung focus with zero unclear signals, proving that its features are clinically aligned. EfficientNet-Lite0, being a TF-Hub black box, prevented intermediate gradient extraction.
-->

---

## 11. PWA Demo: PneumoScan

* **Point-of-Care Diagnostic Dashboard**:
  * Clinicians drag & drop chest X-Rays for local review.
  * Interactive progress diagnostics simulation retrieves, rescales, and analyzes images.
* **Transparency Panel**:
  * Saliency tab toggles between Grad-CAM (coarse) and Score-CAM (focused) overlays.
* **Compliance & Caching**:
  * Persistent safety warning: *"Decision support only, not a clinical diagnosis."*
  * Service worker (`sw.js`) caches resources and model file for offline functionality.

<!-- speaker
We built a Progressive Web App called PneumoScan to demonstrate point-of-care screening. Clinicians can drag and drop CXR images. The dashboard features a progress step simulator and draws a dynamic circular gauge. 

Most importantly, it has a transparency panel that lets users toggle between Grad-CAM and Score-CAM overlays to check the anatomical focus, and includes a persistent clinical warning banner. The service worker caches all resources for zero-server, offline execution.
-->

---

## 12. Final Model Selection

* **MobileNetV3-Small is selected as the recommended model**:

```
+-----------------------------------------------------------------------------------+
|                            MOBILENETV3-SMALL PROFILE                              |
+-----------------------------------------------------------------------------------+
|  1. Clinical Safety       |  2. Edge Complexity      |  3. Model Explainability   |
|                           |                          |                            |
|  - Recall: 98.72% (Best)  |  - Params: 1.01M (Best)  |  - Lung-focused: 61.54%    |
|  - ROC-AUC: 0.9641 (Best) |  - TFLite Size: 1.13 MB  |  - 0% Unclear Signals      |
|  - Missed cases: 5 / 390  |  - Latency: 1.16 ms      |  - Open-box Keras layers   |
+-----------------------------------------------------------------------------------+
```

<!-- speaker
In summary, MobileNetV3-Small is selected as the optimal model because it balances the clinical safety of a 98.72% recall, the edge efficiency of a 1.13 MB quantized footprint with 1.16 ms CPU latency, and robust visual explainability with open-box sequential layers.
-->

---

## 13. Limitations & Future Work

* **Limitations**:
  * Single-center training: Models must be evaluated on diverse, multi-center scanner datasets.
  * False Positive overhead: A 98.72% recall leads to 80 False Positives on healthy scans.
  * PWA execution: Production environments require web-level compilers (e.g. WebAssembly) for true local model inference.
* **Future Work**:
  * Expand the classification head to support multi-class diagnosis (viral, bacterial, fungal pneumonia).
  * Incorporate multi-modal clinical signals (patient age, oxygen saturation, temperature) with X-ray image features.

<!-- speaker
Our work has a few limitations. First, training on a single dataset can introduce biases; we need to test on multi-center data. Second, the high recall rate creates 80 false positives, which require clinical confirmation. Lastly, true local execution inside the browser requires integrating WebAssembly runtimes. In the future, we plan to extend the head to support multi-class pneumonia classification and incorporate multi-modal clinical metrics.
-->

---

## 14. Conclusion

* **Lightweight pneumonia screening is highly feasible**:
  * Proposed MobileNetV3-Small model delivers clinical recall safety (**98.72%**) with a minimal edge-level footprint (**1.13 MB**).
* **Explainability is mandatory in clinical AI**:
  * Quantitative visual audits catch shortcut learning flaws (e.g. MobileNetV2's marker biases).
  * Gradient-free Score-CAM optimized for edge runtime (**100× speedup**).
* **Client-side PWA deployment**:
  * PneumoScan demonstrates off-grid diagnostic decision support for low-resource environments.

<!-- speaker
In conclusion, we have demonstrated that lightweight pneumonia screening is highly feasible. MobileNetV3-Small is a safe and efficient clinical candidate. We proved that visual explainability is mandatory to catch shortcut learning biases, and we successfully built and cached a client-side Progressive Web App to provide offline diagnostic support.

Thank you very much. We are happy to take any questions.
-->
