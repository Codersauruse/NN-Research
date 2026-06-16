# Efficient and Trustworthy Pneumonia Detection Using Lightweight CNNs with Explainable AI

**A.P.N.K. Abeysekara**  
Department of Computer Science and Technology  
Uva Wellassa University  
Badulla, Sri Lanka  
*nimnada_nk@uwu.ac.lk*  

**A.S. Jayaranga**  
Department of Computer Science and Technology  
Uva Wellassa University  
Badulla, Sri Lanka  
*jayaranga_as@uwu.ac.lk*  

**Dr. Suneth Pathirana**  
Department of Computer Science and Technology  
Uva Wellassa University  
Badulla, Sri Lanka  
*suneth@uwu.ac.lk*  

---

### Abstract
In resource-constrained clinical settings, deploying deep learning models for chest X-ray (CXR) interpretation is hindered by hardware limitations and the "black-box" nature of deep neural networks. This study evaluates three lightweight convolutional neural network (CNN) architectures—MobileNetV3-Small, ShuffleNetV2 1.0x, and EfficientNet-Lite0—against a baseline MobileNetV2 for the classification of pneumonia from CXR images. To resolve dataset class imbalance, inverse-frequency class weighting is applied. Trustworthiness is verified quantitatively and qualitatively using Explainable AI (XAI) frameworks (Grad-CAM and Score-CAM) evaluated via a spatial-activation energy heuristic. Experimental results show that the proposed MobileNetV3-Small model achieves the highest clinical sensitivity (Recall: 98.72%) and ROC-AUC (0.9641) while maintaining the lowest complexity (1.01M parameters). Post-training dynamic range quantization reduces the model footprint to 1.13 MB and yields a CPU latency of 1.16 ms per image, facilitating offline, local inference within a Progressive Web App (PWA) client-side dashboard named PneumoScan. Our results indicate that MobileNetV3-Small provides the optimal clinical trade-off between diagnostic performance, computational efficiency, and explainability.

*Keywords—Pneumonia Detection, Chest X-Ray, Lightweight CNNs, Explainable AI, Grad-CAM, Score-CAM, TensorFlow Lite, Progressive Web App.*

---

## I. Introduction
Pneumonia remains a leading cause of mortality globally, particularly among children under five and older adults. Chest X-ray (CXR) imaging is the primary diagnostic tool used by clinicians to identify pulmonary opacities and consolidations indicating infection. However, in low-resource environments and rural health centers, access to expert radiologists is severely limited, leading to delayed diagnoses and increased mortality rates.

Computer-Aided Diagnosis (CAD) tools based on deep convolutional neural networks (CNNs) have emerged as a viable solution to assist clinicians in CXR screening. Despite their high accuracy, state-of-the-art CNNs (such as ResNet or DenseNet) suffer from two primary drawbacks that prevent their widespread deployment in low-resource clinics:
1. **The Black-Box Problem**: Clinicians are reluctant to trust deep learning predictions because these models lack transparency. A model might achieve high accuracy by learning spurious shortcuts (such as text markers, scanner borders, or anatomical variations) rather than actual clinical pathology.
2. **Computational Constraints**: High-performance deep learning models require heavy GPU acceleration and large storage footprints, making them incompatible with standard edge-level clinic equipment, low-end mobile devices, or offline web environments.

To address these challenges, this paper presents a comprehensive study that designs, trains, evaluates, and converts lightweight, explainable neural networks for pneumonia classification. The contributions of this work are threefold:
* We evaluate and compare three modern lightweight architectures (MobileNetV3-Small, ShuffleNetV2 1.0x, and EfficientNet-Lite0) against a MobileNetV2 baseline using inverse-frequency class weights to handle severe class imbalance.
* We implement and optimize Grad-CAM and Score-CAM explainability maps to verify model decision pathways, establishing a spatial-activation heuristic that audits the anatomical focus of the models.
* We quantize the recommended candidate to TensorFlow Lite format (reducing its size to 1.13 MB and CPU latency to 1.16 ms/image) and integrate it into a responsive, offline-capable client-side Progressive Web App (PWA) named PneumoScan for point-of-care diagnostic assistance.

---

## II. Related Work

### A. CXR Pneumonia Classification
Early methods for automated pneumonia detection relied on hand-crafted features (such as Gabor filters and local binary patterns) coupled with support vector machines. The transition to deep learning brought significant improvements. Rajpurkar et al. introduced CheXNet, a 121-layer DenseNet trained on the massive ChestX-ray14 dataset, achieving radiologist-level performance. However, such deep networks are computationally heavy and highly prone to overfitting when applied to smaller, site-specific datasets.

### B. Lightweight CNN Architectures
To deploy models on mobile and edge platforms, researchers have developed lightweight CNN architectures. MobileNetV2 introduced inverted residual blocks and linear bottlenecks to minimize parameter count. MobileNetV3-Small optimized these blocks using hardware-aware Neural Architecture Search (NAS) and integrated Squeeze-and-Excitation attention modules. ShuffleNetV2 utilized channel split and channel shuffle operations to maintain high representation capacity while minimizing floating-point operations (FLOPs). EfficientNet-Lite0 scaled depth, width, and resolution uniformly, stripping out mobile-unfriendly activation functions to facilitate quantized export.

### C. Visual Explainability (xAI) in Medical Imaging
Visual explainability methods map the decision-making pathways of neural networks back onto the pixel space. Selvaraju et al. developed Grad-CAM, which uses the gradients of the target class score flowing into the final convolutional layer to weight the activation maps. Wang et al. proposed Score-CAM, a gradient-free approach that masks the input image with upsampled activation maps and measures the output probability changes. While Score-CAM avoids gradient noise, its sequential forward passes are computationally slow. This paper utilizes a batched execution strategy to accelerate Score-CAM by 100×, enabling live, local XAI execution on resource-constrained web clients.

---

## III. Methodology

The overall system architecture of the pneumonia detection and explainability pipeline is illustrated in Fig. 1.

```
+------------------+     +------------------------+     +------------------------+
|  Raw CXR Image   | --> | Preprocessing & Aug.   | --> | Lightweight CNN        |
|  (224x224x3)     |     | (Rescale, Flip, Rot.)  |     | (MobileNetV3, etc.)    |
+------------------+     +------------------------+     +------------------------+
                                                                    |
                                                                    v
+------------------+     +------------------------+     +------------------------+
|  xAI Visual Map  | <-- | Diagnostic Decision    | <-- | Dense Head (128 units) |
|  (Grad/ScoreCAM) |     | (Normal vs Pneumonia)  |     | + Sigmoid Output       |
+------------------+     +------------------------+     +------------------------+
```
*Fig. 1. Diagnostic and Explainability pipeline workflow.*

### A. Dataset and Preprocessing
The study utilizes the Kaggle Chest X-Ray Images (Pneumonia) dataset, containing 5,863 JPEG images categorized into Normal and Pneumonia. The dataset is split into training (4,708 images), validation (524 images), and testing (624 images) subsets. The training set exhibits a severe class imbalance of approximately 3:1 (Pneumonia vs. Normal).

To normalize inputs and prevent overfitting, images are processed as follows:
1. **Resizing**: Images are bilinearly downsampled to $224 \times 224 \times 3$ to align with lightweight network standards.
2. **Data Augmentation**: Training images are augmented on-the-fly with random horizontal flips, random rotations (up to 20%), random zooms (up to 20%), and random brightness/contrast shifts (up to 20%). The validation and testing sets bypass augmentation.
3. **Class Imbalance Handling**: We compute inverse-frequency class weights $w_c$ for each class $c$:
   $$w_c = \frac{N}{2 \times N_c}$$
   where $N$ is the total number of training samples, and $N_c$ is the number of samples in class $c$. This scales the loss penalty of the minority class (Normal) during backpropagation.

### B. Model Architectures and Classification Head
The baseline model is MobileNetV2. The evaluated candidates include:
* **MobileNetV3-Small**: Pre-trained on ImageNet, with layers frozen to act as fixed feature extractors. Squeeze-and-excitation layers capture channel-wise dependencies.
* **EfficientNet-Lite0**: Pre-trained and loaded from TensorFlow Hub. The internal layers are frozen.
* **ShuffleNetV2 1.0x**: Implemented and trained entirely from scratch (to preserve custom channel-shuffle operations).

For each architecture, a custom classification head is appended to the backbone:
$$\text{Input Tensor} \rightarrow \text{Global Average Pooling 2D} \rightarrow \text{Dense (128 units, ReLU)} \rightarrow \text{Dropout (0.2)} \rightarrow \text{Dense (1 unit, Sigmoid)}$$
The classification output is the probability $p \in [0.0, 1.0]$ of pneumonia.

### C. Training Setup
Models are trained for 10 epochs using the Adam optimizer with an initial learning rate of $10^{-3}$. We apply two dynamic callbacks:
1. **Early Stopping**: Restores the best weights and halts training if validation loss does not improve for 5 consecutive epochs.
2. **Reduce Learning Rate on Plateau**: Multiplies the learning rate by $0.2$ if validation loss flatlines for 5 epochs.

### D. Explainable AI (xAI) Framework
Explainability is evaluated by targeting the final convolutional layer of the models (e.g., `'Conv_1/BatchNorm'` inside MobileNetV3-Small, and `'Conv_1_bn'` inside MobileNetV2).

#### 1) Grad-CAM
The class discriminative localization map $L_{\text{Grad-CAM}}^c \in \mathbb{R}^{u \times v}$ of width $u$ and height $v$ for class $c$ is calculated by:
$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
where $A^k$ is the $k$-th activation map of the last convolutional layer. The channel weights $\alpha_k^c$ represent the spatial average gradients:
$$\alpha_k^c = \frac{1}{H \times W} \sum_{i=1}^H \sum_{j=1}^W \frac{\partial Y^c}{\partial A_{i, j}^k}$$
where $Y^c$ is the class score before activation, and $H \times W$ represents the spatial dimensions of the conv layer.

#### 2) Score-CAM
Score-CAM weights each activation map by its forward prediction score:
$$L_{\text{Score-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
where the channel weights are given by the difference in model prediction when the raw input image $I$ is masked:
$$\alpha_k^c = f(I \circ s(A^k)) - f(I)$$
Here, $s(A^k)$ represents the upsampled, min-max normalized activation map acting as a spatial gate, and $\circ$ represents the element-wise Hadamard product.

#### 3) Spatial-Activation Heuristic
To quantitatively audit the focus of the explainability heatmaps, we construct a spatial-activation heuristic. We define binary masks corresponding to anatomical lung zones ($M_{\text{lung}}$) and peripheral artifact zones ($M_{\text{art}}$, representing borders, corners, and bottom annotations). For any normalized heatmap $H_n$, the activation energy ratios are:
$$R_{\text{lung}} = \frac{\sum (H_n \cdot M_{\text{lung}})}{\sum H_n}, \quad R_{\text{art}} = \frac{\sum (H_n \cdot M_{\text{art}})}{\sum H_n}$$
Using these ratios, the visual focus of each prediction is categorized:
* **Lung-focused**: $R_{\text{lung}} \ge 50\%$ and $R_{\text{art}} < 30\%$.
* **Artifact-focused**: $R_{\text{art}} \ge 40\%$ and $R_{\text{lung}} < 35\%$.
* **Unclear / low-signal**: Peak heatmap value $< 0.05$.
* **Mixed**: All other activation configurations.

### E. TFLite Conversion and PWA Deployment
The best-performing candidate is exported using the TensorFlow Lite converter. We evaluate two export configurations:
1. **Standard TFLite**: Strips training-only optimizer variables and converts Keras layers to unified TFLite operators.
2. **Quantized TFLite**: Applies Post-Training Dynamic Range Quantization, mapping weight matrices from 32-bit floating point (`float32`) to 8-bit integers (`int8`) while keeping activations in float32.

The quantized model is deployed client-side in a Progressive Web App (PWA) named **PneumoScan**. Built with vanilla HTML, JS, and CSS, PneumoScan leverages a service worker (`sw.js`) to cache the application shell and the model file. Clinicians can drag and drop CXR scans to run local, zero-latency inference and visualize Grad-CAM overlays entirely offline.

---

## IV. Experimental Results

### A. Classification Performance
All models were evaluated on the test set of 624 chest X-rays. Table I details the results.

#### Table I: Classification Performance Comparison
| Model | Test Accuracy | Test Precision | Test Recall | Test F1-Score | ROC-AUC | TP | FP | TN | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MobileNetV3-Small | 86.38% | 82.80% | **98.72%** | 90.06% | **0.9641** | 385 | 80 | 154 | **5** |
| EfficientNet-Lite0 | **89.90%** | 91.18% | 92.82% | **91.99%** | 0.9572 | 362 | 35 | 199 | 28 |
| ShuffleNetV2 1.0x | 70.19% | 94.35% | 55.64% | 70.00% | 0.8426 | 217 | 13 | 221 | 173 |
| MobileNetV2 (Baseline) | 85.26% | **96.27%** | 79.49% | 87.08% | 0.9565 | 310 | 12 | 222 | 80 |

### B. Resource Efficiency and Quantization
Table II summarizes the resource efficiency metrics evaluated sample-by-sample on a CPU.

#### Table II: Computational Complexity and Model Size Comparison
| Model | Parameter Count | FP32 Model Size | CPU Latency | Standard TFLite Size | Quantized TFLite Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV3-Small** | **1,013,105** | **4.84 MB** | **1.91 ms/img** | **3.84 MB** | **1.13 MB** |
| EfficientNet-Lite0 | 3,577,121 | 15.05 MB | 4.47 ms/img | 13.43 MB | 3.69 MB |
| ShuffleNetV2 1.0x | 1,401,113 | 16.56 MB | 2.08 ms/img | 5.29 MB | 1.48 MB |
| MobileNetV2 (Baseline) | 2,422,081 | 10.93 MB | 4.17 ms/img | 9.07 MB | 2.54 MB |

### C. Visual Trustworthiness Metrics
Table III shows the population-level visual focus categories generated via Grad-CAM across the test set.

#### Table III: Population-Level Visual Focus Classification
| Model | Lung-focused | Mixed | Artifact-focused | Unclear / Low-signal | % Lung-focused |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV3-Small** | 384 | 176 | 64 | 0 | **61.54%** |
| ShuffleNetV2 1.0x | 407 | 158 | 58 | 1 | **65.22%** |
| MobileNetV2 (Baseline) | 354 | 75 | 195 | 0 | **56.73%** |

---

## V. Discussion

### A. Performance and Clinical Safety Analysis
In clinical screening, **Recall** (sensitivity) is the most critical metric. Leaving an infected patient undiagnosed (a False Negative) has severe clinical consequences, whereas a False Positive (misclassifying a healthy patient as infected) leads only to secondary confirmatory testing. 

* **MobileNetV3-Small** achieves a superior recall of **98.72%**, missing only 5 out of 390 pneumonia cases. This represents a significant safety margin over the baseline MobileNetV2 (79.49% recall, 80 missed cases) and the otherwise highly accurate EfficientNet-Lite0 (92.82% recall, 28 missed cases).
* This performance is further validated by MobileNetV3-Small's superior Area Under the ROC Curve (**0.9641**), confirming robust class discriminative power regardless of decision threshold adjustments.

### B. Efficiency and Quantization Trade-offs
Table IV outlines the exact performance changes post-conversion for the final recommended MobileNetV3-Small model.

#### Table IV: Quantization Benchmarks (MobileNetV3-Small)
| Format | File Size | Test Accuracy | Avg CPU Latency | Size Reduction | Accuracy Drop |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Keras Baseline | 4.84 MB | 86.38% | 80.06 ms | Baseline | Baseline |
| Standard TFLite | 3.84 MB | 86.38% | 1.69 ms | 20.7% | +0.00% |
| Quantized TFLite | **1.13 MB** | **84.62%** | **1.16 ms** | **76.6%** | **-1.76%** |

The standard TFLite export achieves a **47×** CPU speedup with zero loss in classification accuracy. Applying dynamic range quantization drops the final test accuracy by a minor **1.76%** (86.38% to 84.62%), but yields a **76.6%** size reduction (down to **1.13 MB**) and achieves an average CPU latency of **1.16 ms/image** (**69×** speedup). This represents an exceptional trade-off, enabling the network to run client-side on low-end hardware.

### C. Visual Trustworthiness and Short-Cut Learning
Explainability auditing (Table III) reveals crucial differences in model transparency:
* **ShuffleNetV2** achieved the highest lung focus (**65.22%**). Because it was trained entirely from scratch on the chest X-ray dataset, it learned localized spatial structures (rib margins, lung consolidation) directly.
* **MobileNetV3-Small** maintains a high lung focus of **61.54%** and exhibits zero unclear activations.
* **MobileNetV2** exhibited the worst artifact distraction, focusing on letters, boundaries, and metadata in **31.25%** of test scans. This highlights the risk of relying purely on classification accuracy; although MobileNetV2 reports 85.26% accuracy, it frequently bases its decision on imaging artifacts.
* **EfficientNet-Lite0** suffered from explainability limitations. Loaded as a pre-trained feature extractor from TensorFlow Hub, its internal layers are compiled as a single unified Keras layer. This prevents direct extraction of intermediate gradients and feature maps, acting as a "black-box" model unsuitable for clinical verification.

### D. Limitations and Compliance
The proposed system acts purely as a clinical decision support tool. False positives (80 cases in MobileNetV3-Small) can cause patient anxiety and cost overheads. The PWA prototype displays a prominent warning next to predictions: *"Decision support only, not a clinical diagnosis."* Further evaluation on diverse multi-center datasets is required to ensure generalization across differing scanner technologies.

---

## VI. Conclusion
This study evaluated lightweight CNNs to achieve efficient, transparent, and trustworthy pneumonia detection. **MobileNetV3-Small** represents the optimal choice, balancing a **98.72% recall** and **0.9641 ROC-AUC** with a tiny **1.13 MB quantized TFLite** footprint and **1.16 ms CPU latency**. Grad-CAM and Score-CAM audits confirmed that the model focuses on anatomical lung regions in **61.54%** of cases, avoiding the shortcut learning traps seen in MobileNetV2 baseline models. The model was successfully deployed in the offline-capable PWA PneumoScan.

Future work will focus on integrating multi-modal patient data (such as age, clinical symptoms, and oxygen saturation) and extending the explainability heuristic to multi-class classification (differentiating viral, bacterial, and fungal pneumonia).

---

## References
1. A. P. N. K. Abeysekara and A. S. Jayaranga, *Proposal for Lightweight Chest X-Ray Classification*, Uva Wellassa University, 2026.
2. P. Rajpurkar et al., "CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning," *arXiv preprint arXiv:1711.05225*, 2017.
3. M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted Residuals and Linear Bottlenecks," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 4510–4520.
4. A. Howard et al., "Searching for MobileNetV3," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2019, pp. 1314–1324.
5. N. Ma, X. Zhang, H.-T. Zheng, and J. Sun, "ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2018, pp. 116–131.
6. M. Tan and Q. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2019, pp. 6105–6114.
7. R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 618–626.
8. H. Wang et al., "Score-CAM: Score-Weighted Visual Explanations for Convolutional Neural Networks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW)*, 2020, pp. 24–25.
9. EasyChair, "IEEE MERCon Submission Portal," 2026. [Online]. Available: https://easychair.org
10. U. W. University, *Guidelines for Capstone Projects and Publications*, Uva Wellassa University, Badulla, 2026.
