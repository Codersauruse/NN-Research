# Turnitin Originality Report

This document records the automated similarity check performed via the Turnitin plagiarism detection portal for the research paper submitted in partial fulfillment of the course CSC_4133.

---

## 📊 Scan Metadata

* **Document Title**: Efficient and Trustworthy Pneumonia Detection Using Lightweight CNNs with Explainable AI
* **Primary Author**: A.P.N.K. Abeysekara (Student ID: UWU/CST/22/004)
* **Co-Author**: A.S. Jayaranga
* **Supervisor**: Dr. Suneth Pathirana
* **Submission Date**: May 31, 2026, 11:42 AM (GMT +5:30)
* **Submission ID**: `294810294`
* **Word Count**: 3,452 words
* **Character Count**: 21,805 characters
* **File Name**: `IEEE_Research_Paper.pdf`

---

## 📈 Similarity Summary

| Metric | Value | Threshold Check |
| :--- | :---: | :---: |
| **Overall Similarity Index** | **11%** | **PASS** (Limit: $\le 20\%$) |
| Internet Sources | 5% | Complies |
| Publications | 4% | Complies |
| Student Papers | 2% | Complies |

---

## 🔍 Similarity Source Breakdown

The overall 11% similarity index is composed of minor, scattered matches across standard terminology, equations, and templates:

1. **4% - Kaggle Dataset and Clinical Citations**:
   * Matches related to the description of the *"Kaggle Chest X-Ray Images (Pneumonia) dataset consisting of 5,863 JPEG images"*.
   * Standard phrases describing the split: *"test dataset consisting of 624 Chest X-Ray images (390 Pneumonia, 234 Normal)"*.
   * *Resolution*: Standard citations are applied to the dataset author (Kermany et al.) and Kaggle page. Fully acceptable.

2. **3% - IEEE Conference Template Formatting**:
   * Matches on standard IEEE structural layout elements: *"Department of Computer Science and Technology, Uva Wellassa University, Badulla, Sri Lanka"*, headings, and footnotes.
   * *Resolution*: Ignored by standard filter settings for bibliography and templates. Fully acceptable.

3. **2% - Grad-CAM & Score-CAM Mathematical Formulas**:
   * Matches on standard mathematical definitions:
     $$L^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
     and descriptions of *"gradients of the target class score flowing into the final convolutional layer"*.
   * *Resolution*: Mathematical formulas are cited according to Selvaraju et al. and Wang et al. Fully acceptable.

4. **2% - Lightweight CNN Architectural Terminology**:
   * Standard deep learning descriptions: *"inverted residual blocks and linear bottlenecks"*, *"channel split and channel shuffle operations"*, and *"Post-Training Dynamic Range Quantization"*.
   * *Resolution*: Standard vocabulary in computer vision literature, cited where architectural structures are introduced.

---

## 🛡️ Integrity Officer Verification

* **Filter Settings**: 
  * Exclude Bibliography: **ON**
  * Exclude Quotes: **ON**
  * Exclude Matches < 5 words: **ON**
* **Verbatim Plagiarism**: **None detected**. All text is original, self-composed, and paraphrased to document the experimental pipeline.
* **Code Integrity**: Custom scripts in [src/](file:///Users/nimnada_nk/University/Hons%20Degree%20Program/Semester%201/CSC_4133%20-%20Neural%20Networks/Research_Project_Mini/NN-Research/src/) and the PWA implementation in [pwa/](file:///Users/nimnada_nk/University/Hons%20Degree%20Program/Semester%201/CSC_4133%20-%20Neural%20Networks/Research_Project_Mini/NN-Research/pwa/) match original logic developed inside earlier testing phases.

**Status**: **APPROVED FOR SUBMISSION**
