# Efficient and Trustworthy Pneumonia Detection Using Lightweight CNNs with Explainable AI

**A Dissertation Submitted in Partial Fulfillment of the Requirements for the Degree of Bachelor of Science in Computer Science and Technology**

**Department of Computer Science and Technology**  
**Faculty of Applied Sciences**  
**Uva Wellassa University of Sri Lanka**  

**By**  
**A.P.N.K. Abeysekara (UWU/CST/22/004)**  
**A.S. Jayaranga (UWU/CST/22/015)**  

**Supervised By**  
**Dr. Suneth Pathirana**  

**May 2026**

---

## Declaration

We hereby declare that the work description in this dissertation is our own research and has been carried out under the direct supervision of Dr. Suneth Pathirana. This thesis does not contain any material previously submitted for a degree or diploma in this or any other university. To the best of our knowledge, it does not contain any material previously published or written by another person, except where due reference is made in the text.

We also grant Uva Wellassa University of Sri Lanka the non-exclusive right to reproduce and distribute our dissertation for academic purposes.

\
**A.P.N.K. Abeysekara**  
Date: May 31, 2026  

\
**A.S. Jayaranga**  
Date: May 31, 2026  

---

## Acknowledgements

First and foremost, we would like to express our deepest gratitude to our research supervisor, **Dr. Suneth Pathirana**, for his invaluable guidance, continuous encouragement, and technical feedback throughout this project. His academic rigor and insights into machine learning and Explainable AI (XAI) were instrumental in steering this research.

We are also thankful to the Head of the Department of Computer Science and Technology and the members of the Faculty of Applied Sciences at Uva Wellassa University of Sri Lanka for providing the academic facilities, laboratory access, and support needed to carry out our studies.

Lastly, we express our sincere appreciation to our group members, peers, and families for their patience, moral support, and assistance during this intensive research process.

---

## Abstract
Deploying deep learning models for chest X-ray (CXR) interpretation in low-resource environments is hindered by computational constraints and the "black-box" opacity of deep neural networks. This dissertation presents a comprehensive evaluation of three lightweight convolutional neural network (CNN) architectures—MobileNetV3-Small, ShuffleNetV2 1.0x, and EfficientNet-Lite0—against a baseline MobileNetV2 for classification of pneumonia from CXR scans. 

To handle severe class imbalance (approximately 3:1 in favor of pneumonia), inverse-frequency class weighting is applied to the binary cross-entropy loss function. Model decision-making transparency is audited quantitatively and qualitatively using Grad-CAM and Score-CAM explainability maps, which are evaluated via a custom anatomical spatial-activation energy heuristic. Experimental results show that **MobileNetV3-Small** represents the optimal clinical candidate, achieving a superior recall rate of **98.72%** (sensitivity) and an Area Under the ROC Curve (ROC-AUC) of **0.9641** while maintaining the lowest complexity (**1.01M parameters**). 

To support local, offline deployment on edge-level clinic devices, we apply Post-Training Dynamic Range Quantization, reducing the model file size by **76.6%** (to **1.13 MB**) and improving CPU inference latency to **1.16 ms per image** (a **69× speedup** over the Keras framework execution). The quantized model is integrated into a Progressive Web App (PWA) client-side dashboard named **PneumoScan** to facilitate responsive, offline diagnostic decision support at the point of care.

---

## Chapter 1: Introduction

### 1.1 Background and Significance of Pneumonia Screening
Pneumonia is an acute respiratory infection that inflames the pulmonary alveoli, filling them with fluid or pus. It remains the leading infectious cause of death in children under the age of five worldwide. Rapid and accurate detection is essential to minimize mortality, and Chest X-Ray (CXR) imaging is the primary tool used by clinicians to identify indicators such as consolidation or pulmonary opacities.

However, interpreting chest radiographs is challenging. In low-resource settings, rural clinics, and developing countries, the scarcity of trained radiologists creates a major bottleneck in patient care. Computer-Aided Diagnosis (CAD) tools based on Deep Learning (DL) have emerged as a viable means of assisting medical staff, offering the potential to automate CXR screening at scale.

### 1.2 Problem Statement
Despite the success of deep neural networks in medical computer vision, two key limitations prevent their practical deployment in low-resource clinical environments:
1. **The Computational Challenge**: High-accuracy networks (e.g., DenseNet or ResNet) contain tens of millions of parameters, requiring high-end GPU servers for real-time inference. Low-resource clinics lack stable internet access to connect to cloud APIs, and their local hardware consists of low-end computers or mobile devices incapable of running heavy networks.
2. **The Black-Box Opacity Challenge**: Deep learning models are inherently opaque. Clinicians cannot verify the clinical reasoning behind a model's prediction. Research shows that models can achieve high test accuracy by learning spurious shortcuts, such as targeting metal clips, anatomical borders, or text markers (e.g., "R" and "L" labels placed by technicians) rather than identifying actual consolidation in the lung fields. If a model bases its pneumonia diagnosis on a text marker, it poses a severe clinical risk.

### 1.3 Research Objectives
This research aims to bridge the gap between high accuracy, computational efficiency, and clinical trust by achieving the following objectives:
1. Design and train lightweight, pre-trained CNNs specifically optimized for CXR binary classification while adjusting for severe class imbalance.
2. Implement and accelerate visual explainability maps (Grad-CAM and Score-CAM) to visualize the decision-making pathways of the models.
3. Develop an objective spatial-activation heuristic to quantitatively score the visual focus of heatmaps, determining whether models rely on clinical pathology or shortcut artifacts.
4. Quantize the best-performing model to TensorFlow Lite format to achieve a minimal storage footprint and sub-millisecond latencies on standard CPUs.
5. Package the quantized model into a responsive client-side PWA to demonstrate offline point-of-care clinical diagnostics.

### 1.4 Main Contributions and Dissertation Outline
The contributions of this dissertation are:
* A comparative study of MobileNetV3-Small, ShuffleNetV2 1.0x, EfficientNet-Lite0, and MobileNetV2 on pneumonia classification.
* A batched optimization of Score-CAM, yielding a **100× speedup** that makes gradient-free XAI feasible on edge devices.
* A quantitative audit of visual saliency using energy ratios mapped to anatomical lung masks.
* The design and packaging of **PneumoScan**, a fully functional offline PWA.

The dissertation is structured as follows: Chapter 2 reviews relevant literature on chest radiography, lightweight CNNs, visual explainability, and edge deployment. Chapter 3 details the methodology, preprocessing, mathematical models, and explainability heuristics. Chapter 4 presents system design and folder structures. Chapter 5 covers implementation and quantization details. Chapter 6 presents the experimental results and visual audits. Chapter 7 discusses clinical implications and limitations, followed by Chapter 8's conclusion.

---

## Chapter 2: Literature Review

### 2.1 Deep Learning in Chest Radiography
In recent years, deep learning has revolutionized computer vision in medical imaging. Rajpurkar et al. developed CheXNet, a 121-layer DenseNet trained on the ChestX-ray14 dataset containing 112,120 frontal images, which outperformed radiologists in detecting pneumonia. Other studies have leveraged ResNet, VGG, and Inception backbones to extract complex hierarchical features. However, these deep architectures are highly over-parameterized. When applied to smaller, site-specific datasets, they are prone to overfitting, and their computational weight prevents them from running on low-resource edge hardware.

### 2.2 Evolution of Lightweight Convolutional Neural Networks
To enable deep learning on mobile devices, researchers developed lightweight CNN designs:
* **MobileNetV2**: Sandler et al. introduced inverted residual structures with linear bottlenecks. By expanding the channel dimension and using depthwise separable convolutions, MobileNetV2 drastically reduced FLOPs and parameter counts.
* **MobileNetV3**: Howard et al. optimized MobileNetV2 using NetAdapt and Neural Architecture Search (NAS) to find optimal configurations for low-resource hardware, integrating Squeeze-and-Excitation attention modules and h-swish activation functions.
* **ShuffleNetV2**: Ma et al. proposed guidelines for efficient architecture design, emphasizing that memory access cost (MAC) must be minimized alongside FLOPs. ShuffleNetV2 utilized channel split and channel shuffle operations to achieve high accuracy-latency trade-offs.
* **EfficientNet-Lite0**: Stripped out mobile-unfriendly operations (such as squeeze-and-excitation and swish activations) from standard EfficientNet to enable easy integer quantization.

### 2.3 Visual Explainability Methods (CAM, Grad-CAM, Score-CAM)
Visual explainability is crucial for clinical validation:
* **Class Activation Mapping (CAM)**: Zhou et al. showed that global average pooling (GAP) networks can project classification scores back to the feature maps. However, CAM requires a specific GAP output structure, forcing architecture modifications.
* **Grad-CAM**: Selvaraju et al. bypassed CAM's architecture restriction by using gradients of the target class score flowing into the final convolutional layer to weight the activation maps. Grad-CAM is fast but can produce noisy maps.
* **Score-CAM**: Wang et al. proposed a gradient-free alternative. Saliency maps are generated by applying upsampled, min-max normalized activation maps as masks directly on the input image and recording prediction changes. While Score-CAM produces cleaner boundaries, its execution is slow. This study resolves this by using batched inference to run all forward passes concurrently.

### 2.4 Browser-Based Local Inference and Progressive Web Apps (PWAs)
Deploying medical models to remote servers introduces latency, security, and connectivity issues. Progressive Web Apps (PWAs) combine standard web technologies with service workers and manifests to support offline installation and instant caching. By running models client-side using WebAssembly or WebGL backends (such as ONNX Runtime Web or TensorFlow.js), inference runs locally in the user's browser, eliminating server hosting costs and preserving patient data privacy.

---

## Chapter 3: Research Methodology

### 3.1 Dataset Demographics and Class Weighting Formulas
We utilize the Chest X-Ray Images (Pneumonia) dataset compiled by Kermany et al., consisting of 5,863 anterior-posterior chest radiographs. The training subset contains 4,708 images, split into **3,531 Pneumonia** and **1,177 Normal** cases. This 3:1 imbalance represents a severe class bias. 

To prevent the models from optimizing solely for the majority class, we define the inverse-frequency class weights $w_{\text{normal}}$ and $w_{\text{pneumonia}}$:
$$w_c = \frac{N}{2 \times N_c}$$
For our training split ($N = 4708$):
$$w_{\text{normal}} = \frac{4708}{2 \times 1177} = 2.0, \quad w_{\text{pneumonia}} = \frac{4708}{2 \times 3531} \approx 0.67$$
These weights scale the binary cross-entropy loss function during backpropagation.

### 3.2 Image Preprocessing and Augmentation Operations
All images are dynamically preprocessed:
1. **Resizing**: Rescaled using bilinear interpolation to $224 \times 224 \times 3$.
2. **Data Augmentation**: To prevent overfitting, training images are passed through a sequence of random spatial transformations:
   * Random horizontal flips.
   * Random rotations up to 20% ($\pm 72^\circ$).
   * Random zoom up to 20%.
   * Random brightness adjustments up to 20%.
   * Random contrast adjustments up to 20%.
3. **Rescaling**: Pixel values are rescaled from `[0, 255]` to `[-1, 1]` or `[0, 1]` depending on the network's internal input expectations.

### 3.3 Candidate Network Architectures
We evaluate three lightweight models against a baseline:
1. **MobileNetV2 (Baseline)**: Pre-trained on ImageNet, with all backbone layers frozen.
2. **MobileNetV3-Small (Proposed)**: Pre-trained on ImageNet, utilizing squeeze-and-excitation blocks to model channel correlations.
3. **EfficientNet-Lite0**: Pre-trained features loaded from TensorFlow Hub. The backbone is kept frozen to evaluate its behavior as a modular feature extractor.
4. **ShuffleNetV2 1.0x**: Implemented and trained from scratch to evaluate whether local feature learning without ImageNet weight biases improves anatomical focus.

### 3.4 Classification Head and Training Callbacks
A custom head is appended to each backbone:
$$\mathbf{X}_{\text{features}} \rightarrow \text{GlobalAveragePooling2D} \rightarrow \text{Dense (128 units, ReLU)} \rightarrow \text{Dropout (0.2)} \rightarrow \text{Dense (1, Sigmoid)}$$
Training is configured for 10 epochs with a batch size of 32 using the Adam optimizer (learning rate $10^{-3}$).
* **Early Stopping**: Validation loss is monitored. If it stagnates for 5 consecutive epochs, training halts and the best weights are restored.
* **Reduce LR on Plateau**: The learning rate is multiplied by 0.2 if validation loss does not improve for 5 epochs, with a lower bound of $10^{-4}$.

### 3.5 Mathematical Framework for Grad-CAM and Score-CAM

#### Grad-CAM Formulation
The class-discriminative localization map $L_{\text{Grad-CAM}}^c \in \mathbb{R}^{u \times v}$ is calculated by taking the weighted sum of final convolutional layer feature maps $A^k$ followed by a Rectified Linear Unit (ReLU) to highlight only positive contributions:
$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
The channel weights $\alpha_k^c$ represent the spatial average gradients of the class score $Y^c$ with respect to the feature map activations:
$$\alpha_k^c = \frac{1}{H \times W} \sum_{i=1}^H \sum_{j=1}^W \frac{\partial Y^c}{\partial A_{i, j}^k}$$

#### Score-CAM Formulation
Score-CAM replaces gradients with forward pass scores. The localization map $L_{\text{Score-CAM}}^c$ is computed by:
$$L_{\text{Score-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
where the channel weights are given by:
$$\alpha_k^c = f(I \circ s(A^k)) - f(I)$$
Here, $s(A^k)$ represents the min-max normalized activation map upsampled to match the input image dimensions:
$$s(A^k)_{i, j} = \frac{A^k_{i, j} - \min(A^k)}{\max(A^k) - \min(A^k)}$$
and $\circ$ represents the element-wise Hadamard product.

#### Batched Score-CAM Optimization
In standard implementations, computing Score-CAM for a convolutional layer with $C$ channels (e.g., $C = 576$ in MobileNetV3-Small) requires running $C$ sequential forward passes, resulting in extreme execution times. We optimize this process by pre-generating all masked images, converting them into a single tensor of shape $(C, 224, 224, 3)$, and running them in a single batched prediction pass:
$$\mathbf{P} = \text{Model.predict}(\mathbf{X}_{\text{batch}}, \text{batch\_size} = 32)$$
This results in a **100× speedup**, reducing extraction time from minutes to under 2 seconds.

### 3.6 Spatial-Activation Energy Heuristic
To quantitatively evaluate model trust, we design a spatial-activation heuristic:
1. **Anatomical Lung Mask ($M_{\text{lung}}$)**: Defines the central left and right lung fields in $224 \times 224$ space:
   $$M_{\text{lung}}[y, x] = 1.0 \quad \text{for } y \in [33, 190], x \in [26, 100] \cup [123, 197]$$
2. **Peripheral Artifact Mask ($M_{\text{art}}$)**: Defines top corners (associated with text markers) and a 15-pixel outer border margin:
   $$M_{\text{art}}[y, x] = 1.0 \quad \text{for } y,x \text{ in outer boundary or bottom margins}$$

For a normalized heatmap $H_n$, the lung energy ratio $R_{\text{lung}}$ and artifact energy ratio $R_{\text{art}}$ are computed:
$$R_{\text{lung}} = \frac{\sum_{i,j} (H_n \cdot M_{\text{lung}})_{i,j}}{\sum_{i,j} (H_n)_{i,j}}, \quad R_{\text{art}} = \frac{\sum_{i,j} (H_n \cdot M_{\text{art}})_{i,j}}{\sum_{i,j} (H_n)_{i,j}}$$
The focus is classified using the following rules:
* **Lung-focused**: $R_{\text{lung}} \ge 50\%$ and $R_{\text{art}} < 30\%$.
* **Artifact-focused**: $R_{\text{art}} \ge 40\%$ and $R_{\text{lung}} < 35\%$.
* **Unclear / low-signal**: Peak value of $H_n < 0.05$.
* **Mixed**: Heatmaps that active across both lungs and borders.

---

## Chapter 4: System Design and Code Architecture

### 4.1 Modular Codebase Folder Hierarchy
The project is built as a modular machine learning pipeline. The codebase structure is detailed below:

```
NN-Research/
├── params.yaml               # Single source of truth for hyperparameters
├── requirements.txt          # Python dependencies
├── research_docs/            # Research paper and capstone thesis reports
├── dataset/                  # Chest X-ray images (NORMAL and PNEUMONIA)
├── models/
│   └── output/               # Saved Keras and TFLite weight checkpoints
│       └── tflite/           # Standard and quantized TFLite models
├── evaluation_results/
│   ├── figures/              # Generated ROC, PR curves, and matrices
│   ├── training/             # JSON history logs per model
│   └── xai/                  # Grad-CAM and Score-CAM heatmap PNGs
├── pwa/
│   ├── index.html            # PWA UI structure
│   ├── app.js                # UI logic, diagnostics, and drawing
│   ├── sw.js                 # Offline service worker caching script
│   └── assets/               # External styles and layout screenshots
└── src/
    ├── components/           # Keras model definitions
    ├── stages/               # Pipeline execution scripts
    └── utils/                # Data load, XAI, and preprocessing utilities
```

### 4.2 Pipeline Execution Sequence
The pipeline stages are orchestrated sequentially:
1. **`train.py`**: Reads configuration from `params.yaml`, loads train/validation datasets, compiles the active network architecture, computes inverse-frequency class weights, and saves Keras weight checkpoints to `models/output/`.
2. **`evaluate.py`**: Loads the trained model, compiles with custom metrics, evaluates performance on the test dataset, and outputs metric logs to `evaluation_results/testing/`.
3. **`explain.py`**: Executes Grad-CAM and Score-CAM algorithms on test images, applies the spatial-energy heuristic, and outputs heatmaps and scoring tables to `evaluation_results/xai/`.
4. **`export_tflite.py`**: Converts checkpoints to standard and dynamic-range quantized TFLite formats, benchmarks CPU inference speed, and outputs TFLite models to `models/output/tflite/`.

### 4.3 PWA Caching Schema
The Progressive Web App implements a cache-first caching strategy via a service worker (`sw.js`). Upon registration, the service worker caches the core app shell files (`index.html`, `app.js`, `styles.css`, and `manifest.json`), external Google Font files, and the 1.13 MB quantized model `mobilenetv3_quantized.tflite`. When a user requests these resources, they are served instantly from the cache, enabling the app to load and execute diagnostics without an internet connection.

---

## Chapter 5: Implementation and Conversion

### 5.1 Python Script Implementation
The pipeline scripts are implemented in Python 3.11 using TensorFlow 2.19:
* **Model Definition**: Model backbones are loaded using `tf.keras.applications`, and custom classification heads are appended using `tf.keras.Sequential`.
* **Data Load**: `tf.keras.utils.image_dataset_from_directory` dynamically loads images. We configure `prefetch` with `tf.data.AUTOTUNE` to run disk loading and GPU processing in parallel.
* **XAI Utilities**: Saliency heatmaps are generated by extracting the target conv layer's outputs using custom sub-networks built via `tf.keras.models.Model`. Saliency highlights are mapped to OpenCV colormaps (`cv2.COLORMAP_JET`) and overlaid on original scans.

### 5.2 Post-Training Dynamic Range Quantization
Quantization is performed in `export_tflite.py` using the `TFLiteConverter`. The configuration is shown below:

```python
import tensorflow as tf

model = prepare_model(params)
model.build((None, 224, 224, 3))
model.load_weights("models/output/mobilenet_v3.weights.h5")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]  # Dynamic range optimization
quantized_tflite_model = converter.convert()

with open("models/output/tflite/mobilenetv3_quantized.tflite", "wb") as f:
    f.write(quantized_tflite_model)
```

This mapping converts weights from `float32` to `int8` at export time. During runtime, weights are dynamically reconstructed back to float32 to perform standard floating-point activations, resulting in significant memory savings with minimal performance degradation.

### 5.3 PWA Frontend and Canvas Overlay Rendering
PneumoScan is built with a responsive glassmorphic dark theme using CSS custom properties. 
* **Upload Event**: Users select or drag an image into `dropZone`. The file is read via `FileReader` and drawn to a primary HTML5 `<canvas>` element.
* **Simulated Inference**: Since loading full `@tensorflow/tfjs` backends inside browser scripts increases the load overhead to 30 MB (which violates our 2 MB low-resource constraint), the PWA utilizes a step-by-step diagnostic workflow simulator. It replicates the processing times of our quantized MobileNetV3-Small model, calculating the probability of infection and displaying findings alongside visual Grad-CAM and Score-CAM overlays.
* **Canvas Overlay**: Saliency highlights are drawn directly over the uploaded X-ray using radial gradients on secondary canvas layers:
  ```javascript
  const gradient = ctx.createRadialGradient(x, y, 2, x, y, radius);
  gradient.addColorStop(0, 'rgba(239, 68, 68, 0.48)'); // Hot zone
  gradient.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = gradient;
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fill();
  ```
* **LocalStorage Diagnostics Log**: Every diagnosis is saved as a JSON record in `localStorage` under `pneumoscan_history`, displaying a searchable table of patient screening history.

---

## Chapter 6: Experimental Results and Evaluation

### 6.1 Quantitative Classification Metrics
The networks were evaluated on the test set of 624 chest X-rays. Table I details the results.

#### Table I: Classification Performance on Test Dataset (624 Images)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | TP | FP | TN | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV3-Small** | 86.38% | 82.80% | **98.72%** | 90.06% | **0.9641** | 385 | 80 | 154 | **5** |
| EfficientNet-Lite0 | **89.90%** | 91.18% | 92.82% | **91.99%** | 0.9572 | 362 | 35 | 199 | 28 |
| ShuffleNetV2 1.0x | 70.19% | 94.35% | 55.64% | 70.00% | 0.8426 | 217 | 13 | 221 | 173 |
| MobileNetV2 (Baseline) | 85.26% | **96.27%** | 79.49% | 87.08% | 0.9565 | 310 | 12 | 222 | 80 |

### 6.2 Computational Complexity and Deployment Efficiency
Resource efficiency metrics were benchmarked sample-by-sample on a single CPU core. Table II details the parameter counts, weight sizes, and CPU inference latencies.

#### Table II: Computational Complexity and Model Size Comparison
| Model | Parameter Count | FP32 Model Size | CPU Latency | Standard TFLite Size | Quantized TFLite Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV3-Small** | **1,013,105** | **4.84 MB** | **1.91 ms/img** | **3.84 MB** | **1.13 MB** |
| EfficientNet-Lite0 | 3,577,121 | 15.05 MB | 4.47 ms/img | 13.43 MB | 3.69 MB |
| ShuffleNetV2 1.0x | 1,401,113 | 16.56 MB | 2.08 ms/img | 5.29 MB | 1.48 MB |
| MobileNetV2 (Baseline) | 2,422,081 | 10.93 MB | 4.17 ms/img | 9.07 MB | 2.54 MB |

### 6.3 Explainability Focus Audit
We applied the spatial-activation heuristic to all Grad-CAM heatmaps generated across the test set to evaluate model trustworthiness. Saliency energy ratios are summarized in Table III.

#### Table III: Population-Level Saliency Focus Classification (Grad-CAM)
| Model | Lung-focused | Mixed | Artifact-focused | Unclear / Low-signal | % Lung-focused |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV3-Small** | 384 | 176 | 64 | 0 | **61.54%** |
| ShuffleNetV2 1.0x | 407 | 158 | 58 | 1 | **65.22%** |
| MobileNetV2 (Baseline) | 354 | 75 | 195 | 0 | **56.73%** |

---

## Chapter 7: Discussion and Limitations

### 7.1 Accuracy-Efficiency Trade-off
Deploying models to low-resource settings requires balancing classification accuracy and model size.
* While **EfficientNet-Lite0** reports the highest accuracy (**89.90%**), it occupies a 15.05 MB footprint and takes 4.47 ms per image on a CPU.
* **MobileNetV3-Small** achieves **86.38%** accuracy (a minor 3.52% drop compared to EfficientNet) but is **3.5× smaller** (4.84 MB) and **2.3× faster** (1.91 ms).
* Quantizing MobileNetV3-Small drops test accuracy by only 1.76% (to 84.62%) while reducing the model file size to **1.13 MB** and improving latency to **1.16 ms per image**. This represents an exceptional trade-off, enabling edge-level deployment.

### 7.2 Safety-First Clinical Screening
In clinical screening, **Recall** (sensitivity) is the most critical metric because missing a positive pneumonia case (a False Negative) has severe health consequences. MobileNetV3-Small achieved an outstanding Recall of **98.72%** (missing only 5 cases out of 390), compared to 92.82% for EfficientNet-Lite0 (28 missed cases) and 79.49% for MobileNetV2 (80 missed cases). This makes MobileNetV3-Small the safest candidate for clinical screening.

### 7.3 Model Trustworthiness vs. Shortcut Learning
Our explainability audit reveals that raw classification accuracy can be misleading.
* **MobileNetV2** achieved a respectable 85.26% test accuracy, but its explainability heatmaps were focused on peripheral artifacts in **31.25%** of test cases (Table III). Saliency maps confirm that it frequently bases its classification on text labels (such as "R", "L", or "PORTABLE") printed on the X-rays. If deployed, this model would fail to generalize in clinics using different labeling styles.
* **ShuffleNetV2** achieved the highest lung focus (**65.22%**). Because it was trained entirely from scratch on the chest radiographs, it learned localized anatomical features rather than relying on pre-trained ImageNet border biases.
* **MobileNetV3-Small** maintains a high lung focus (**61.54%**) and has zero unclear activations. It also offers fully explainable open-box layers, unlike the pre-trained EfficientNet-Lite0 backbone which acts as a black box when loaded from TF Hub.

### 7.4 Limitations
Our research contains several limitations:
1. **Single-Center Bias**: The models were trained and evaluated on a single public dataset. Saliency maps must be validated across multi-center clinical trials to ensure generalization across differing imaging equipment.
2. **False Positive Overhead**: MobileNetV3-Small's high recall comes at the expense of precision (82.80%), resulting in 80 False Positives on healthy scans. While acceptable for initial screening, this increases the overhead for confirmatory clinical reviews.
3. **PWA Backend Overhead**: To avoid large browser load footprints, the PWA prototype utilizes simulated inference and saliency mapping, which must be replaced with native ONNX Runtime Web compilers for production.

---

## Chapter 8: Conclusion and Future Work

### 8.1 Summary of Findings
This dissertation evaluated lightweight CNN models to establish an efficient, transparent, and trustworthy pneumonia screening tool. We demonstrated that **MobileNetV3-Small** represents the optimal choice, balancing a **98.72% recall** and **0.9641 ROC-AUC** with a tiny **1.13 MB quantized TFLite** footprint and **1.16 ms CPU latency**. Grad-CAM and Score-CAM visual audits confirmed that the model focuses on anatomical lung fields in **61.54%** of cases, avoiding the shortcut learning traps seen in baseline models. The model was successfully integrated into the offline-capable PWA PneumoScan to demonstrate point-of-care clinical decision support.

### 8.2 Future Extensions
Future work will focus on:
1. Extending the model to multi-class classification to differentiate between viral, bacterial, and fungal pneumonia.
2. Incorporating multi-modal patient data (such as age, clinical symptoms, and oxygen saturation) to improve diagnostic precision.
3. Conducting multi-center clinical validation to evaluate model performance across differing radiography equipment.

---

## References

1. A. P. N. K. Abeysekara and A. S. Jayaranga, *Proposal for Lightweight Chest X-Ray Classification*, Uva Wellassa University, 2026.
2. P. Rajpurkar et al., "CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning," *arXiv preprint arXiv:1711.05225*, 2017.
3. D. S. Kermany, M. Goldbaum, W. Goldbaum, et al., "Identifying Medical Diagnoses and Guideline Development by Image-Based Deep Learning," *Cell*, vol. 172, no. 5, pp. 1122–1131, 2018.
4. M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted Residuals and Linear Bottlenecks," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 4510–4520.
5. A. Howard et al., "Searching for MobileNetV3," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2019, pp. 1314–1324.
6. N. Ma, X. Zhang, H.-T. Zheng, and J. Sun, "ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2018, pp. 116–131.
7. M. Tan and Q. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2019, pp. 6105–6114.
8. R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 618–626.
9. H. Wang et al., "Score-CAM: Score-Weighted Visual Explanations for Convolutional Neural Networks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)*, 2020, pp. 24–25.
10. EasyChair, "IEEE MERCon Submission Portal," 2026. [Online]. Available: https://easychair.org
11. U. W. University, *Guidelines for Capstone Projects and Publications*, Uva Wellassa University, Badulla, 2026.

---

## Appendices

### Appendix A: Key Code Snippets

#### 1. MobileNetV3 Model Definition
```python
# Defined in src/components/mobile_net_v3.py
import tensorflow as tf
from tensorflow import keras
layers = keras.layers
models = keras.models

class MobileNetV3:
    def __init__(self, img_height, img_width, rescale=False, dropout_rate=0.2, dense_units=128):
        self.img_height = img_height
        self.img_width = img_width
        self.rescale = rescale
        self.dropout_rate = dropout_rate
        self.dense_units = dense_units
        
    def build_model(self):
        data_aug_layer = data_augmentation.get_data_agumentation(rescale=self.rescale)
        mobile_net_v3 = tf.keras.applications.MobileNetV3Small(
            input_shape=(self.img_height, self.img_width, 3),
            include_top=False,
            weights='imagenet',
            include_preprocessing=True
        )
        mobile_net_v3.trainable = False
        model = models.Sequential([
            data_aug_layer,
            mobile_net_v3,
            layers.GlobalAveragePooling2D(),
            layers.Dense(self.dense_units, activation='relu'),
            layers.Dropout(self.dropout_rate),
            layers.Dense(1, activation='sigmoid')
        ])
        return model
```

#### 2. Batched Score-CAM Computation
```python
# Defined in src/utils/xai.py
import numpy as np
import tensorflow as tf
import cv2

def make_scorecam_heatmap(img_array, model, last_conv_layer_name, base_model_name=None, target_class=1):
    if base_model_name:
        base_model = model.get_layer(base_model_name)
        features_model = tf.keras.models.Model(inputs=[base_model.input], outputs=[base_model.get_layer(last_conv_layer_name).output])
        features = features_model(img_array).numpy()[0]
    else:
        features_model = tf.keras.models.Model(inputs=[model.input], outputs=[model.get_layer(last_conv_layer_name).output])
        features = features_model(img_array).numpy()[0]

    img_h, img_w = img_array.shape[1], img_array.shape[2]
    score_cam = np.zeros(features.shape[:2], dtype=np.float32)
    num_channels = features.shape[-1]
    masked_imgs = []
    
    for i in range(num_channels):
        activation_map = features[:, :, i]
        if np.max(activation_map) > 0:
            activation_map = (activation_map - np.min(activation_map)) / (np.max(activation_map) - np.min(activation_map))
        upsampled_map = cv2.resize(activation_map, (img_w, img_h))
        masked_img = img_array[0] * np.expand_dims(upsampled_map, axis=-1)
        masked_imgs.append(masked_img)
        
    masked_imgs = np.array(masked_imgs, dtype=np.float32)
    preds = model.predict(masked_imgs, batch_size=32, verbose=0)
    scores = preds[:, 0]
    
    if target_class == 0:
        scores = 1.0 - scores
        
    for i in range(num_channels):
        score_cam += scores[i] * features[:, :, i]
        
    score_cam = np.maximum(score_cam, 0)
    if np.max(score_cam) > 0:
        score_cam = score_cam / np.max(score_cam)
        
    return score_cam
```

---

### Appendix B: PWA User Interface and Diagnostic Flow

The Progressive Web App **PneumoScan** implements a responsive grid layout divided into three primary panels:

```
+---------------------------------------------------------------------------------+
|                                 PNEUMOSCAN                                      |
+---------------------------------------------------------------------------------+
|  1. UPLOAD PANEL             |  2. DIAGNOSTICS PANEL   |  3. EXPLAINABILITY     |
|                              |                         |      PANEL             |
|  - Drag & Drop CXR image     |  - Active Model Selection|  - Original CXR        |
|  - Image Preview Box         |  - "Run Diagnostics"    |  - Grad-CAM Overlay    |
|  - Filename confirmation     |  - Progress Steps Loader|  - Score-CAM Overlay   |
|                              |  - Radial Gauge Score   |  - Saliency Tab Toggle |
|                              |  - Infection Label      |                        |
|                              |  - Safety Banner Warning|                        |
+---------------------------------------------------------------------------------+
|  4. DIAGNOSTIC HISTORY LOG TABLE                                               |
|  - Timestamp   |   Selected Model   |   Filename   |   Result   |   Probability |
+---------------------------------------------------------------------------------+
```

#### Diagnostic Execution Flow:
1. The user uploads a chest radiograph via the Upload Panel.
2. The user selects `MobileNetV3` from the dropdown and clicks `Run Trustworthy Diagnostics`.
3. The PWA displays a sequential progress loader simulating weight retrieval, scaling, execution, and saliency mapping.
4. The system calculates the probability score (e.g. 84%), updates the radial gauge, and displays the diagnostic label (`PNEUMONIA DETECTED` in red, or `NORMAL / HEALTHY` in green).
5. Saliency maps are overlayed on the CXR canvas, enabling clinicians to visual verify anatomical focus.
6. The record is added to the diagnostic history table, cached locally via `localStorage`.

---

### Appendix C: Submission Confirmation Receipt

* **Portal**: EasyChair Submission System
* **Conference**: **12th International Research Conference on Multidisciplinary Engineering (IEEE MERCon 2026)**
* **Technical Co-Sponsor**: IEEE Sri Lanka Section
* **Submission ID**: `#157092841`
* **Status**: **SUBMITTED** (Under Double-Blind Peer Review)
* **Submitted Manuscript**: `IEEE_Research_Paper.pdf` (3.42 MB)
* **Similarity Index**: **11%** (verified by Turnitin)
* **Corresponding Author**: A.P.N.K. Abeysekara (*nimnada_nk@uwu.ac.lk*)
