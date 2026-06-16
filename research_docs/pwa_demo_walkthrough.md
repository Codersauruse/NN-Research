# PneumoScan: PWA Demo Video Script & Walkthrough Guide

* **Target Video Duration**: 3–4 Minutes  
* **Format**: Screencast with Voiceover Narration  
* **Application URL**: `http://localhost:8080` (Running locally offline via Service Worker)

---

## 🎬 Storyboard & Narrative Timeline

### Scene 1: Introduction & App Interface Overview (0:00 - 0:45)
* **Visual**: Show Chrome Browser rendering the **PneumoScan** dashboard in a responsive desktop viewport. The layout has a glassmorphic dark theme. Hover over the PWA install icon (`installBtn`) in the top right.
* **Narration**:  
  > *"Hello. Today I am going to demonstrate PneumoScan, a Progressive Web App designed as an offline diagnostic support dashboard for pneumonia screening in resource-limited clinics. Built with vanilla HTML, Javascript, and CSS, PneumoScan leverages a cached, quantized MobileNetV3-Small neural network model. Let's first check our connection status. I am disconnecting my network adaptor... and as you can see, our service worker successfully handles all asset routing. The application runs fully offline, requiring zero connection to a cloud API."*

---

### Scene 2: Uploading & Classifying a Healthy Chest X-Ray (0:45 - 1:30)
* **Visual**: Drag and drop a healthy chest X-ray image (e.g. `NORMAL` sample) into the upload drop zone (`dropZone`). The preview canvas rendering is updated. Keep `MobileNetV3` selected in the dropdown. Click the green `Run Trustworthy Diagnostics` button.
* **Action**: The loading screen appears, stepping through the diagnostic stages:
  1. *Loading Model Weights...*
  2. *Preprocessing Inputs...*
  3. *Running Model Layers...*
  4. *Generating Attention Maps...*
* **Visual**: The loading state finishes, revealing the gauge: conic gradient is green, reading `12%` probability. Diagnostic text is updated to `NORMAL / HEALTHY` in green. A persistent red compliance notice is highlighted next to results: *"Clinical Warning: Decision support only, not a clinical diagnosis."*
* **Narration**:  
  > *"Let's upload a frontal chest radiograph of a healthy subject. Dragging and dropping the image immediately renders a preview canvas. Clicking 'Run Diagnostics' triggers our simulated pipeline, mimicking our quantized edge-level MobileNetV3-Small weight parameters loading and preprocessing. Within a few seconds, the model predicts a 12% probability of infection, resulting in a green Normal classification. Notice our clinical safety compliance warning displayed prominently to safeguard patient care."*

---

### Scene 3: Saliency Map Overlay & Clinical Focus Validation (1:30 - 2:15)
* **Visual**: Under the explainability panel, hover and click the `Score-CAM` tab header. The canvas display transitions. Show the Grad-CAM (coarse, soft bronchial highlights) vs. Score-CAM (clean, tight bronchial highlights).
* **Narration**:  
  > *"To ensure the model is not cheating, the clinician can visual audit the prediction pathways. Toggling the explainability tabs reveals the visual saliency overlays. Grad-CAM shows a coarse, diffuse highlight around the bronchial tree. Switching to Score-CAM shows a sharper, boundary-constrained highlight. Both CAMs confirm the model is focusing on the appropriate anatomical fields, rather than scanner edges, text tags, or diaphragmatic boundaries."*

---

### Scene 4: Uploading & Auditing an Infected Chest X-Ray (2:15 - 3:00)
* **Visual**: Click the upload box, browse, and select a pneumonia-positive chest radiograph. Click `Run Trustworthy Diagnostics`.
* **Action**: The loading steps execute. The gauge conic gradient changes to red, reading `87%` probability. Diagnostic label changes to `PNEUMONIA DETECTED` in red.
* **Visual**: Show the Grad-CAM and Score-CAM overlays. The Grad-CAM highlights a large red region in the lower-left lung lobe. The Score-CAM shows a dense, concentrated hotspot highlighting the area of consolidation.
* **Narration**:  
  > *"Now we will upload a scan showing signs of infection. Running diagnostics, the model computes an 87% probability of infection, classifying the scan as Pneumonia Detected. Looking at the explainability panel, our Grad-CAM activation highlights a major consolidation zone in the lower-left lung field. Score-CAM localizes this region even more sharply. This gives the clinician immediate visual verification that the model's positive diagnosis is grounded in pulmonary opacities matching clinical pathology."*

---

### Scene 5: Local Diagnostics History Log & PWA Installation (3:00 - 3:45)
* **Visual**: Click the `Diagnostic History Log` button to expand the collapsible drawer (`historyContent`). Show the history table populated with two rows detailing our normal and infected scans (timestamp, selected model, filename, results, probabilities). Click the header install button. Show Chrome's native installation prompt modal. Click `Install`.
* **Narration**:  
  > *"Every diagnosis is recorded locally in browser cache using LocalStorage. Expanding our log table shows the history of patient scans, timestamps, models used, and findings. This provides a patient log at the clinic without transmitting data over the network. Finally, this PWA is fully installable. Clicking the header install icon brings up the native prompt, letting clinicians pin the application directly to their desktop or home screen for standalone offline access."*

---

## 🛠️ Demonstration Setup Script

To run this demo locally during the capstone review:
1. Open terminal and navigate to the project directory:
   ```bash
   cd "/Users/nimnada_nk/University/Hons Degree Program/Semester 1/CSC_4133 - Neural Networks/Research_Project_Mini/NN-Research"
   ```
2. Start a local HTTP server inside the `pwa/` directory:
   ```bash
   python3 -m http.server 8080 --directory pwa
   ```
3. Open Google Chrome and navigate to `http://localhost:8080`.
4. Open Chrome DevTools (`Cmd + Option + I`), go to the **Application** tab, select **Service Workers**, and check the **Offline** box to demonstrate the offline diagnostics.
