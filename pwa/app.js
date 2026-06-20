// ============================================================
// PnemoXAI — Application Logic
// Core diagnostic simulation + enhanced mobile UX
// ============================================================

// Service Worker Registration
if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('sw.js')
      .then((reg) => console.log('[PnemoXAI SW] Registered:', reg.scope))
      .catch((err) => console.log('[PnemoXAI SW] Registration failed:', err));
  });
}

// ----------------------------------------------------
// SVG Icon Constants (for dynamic insertion)
// ----------------------------------------------------
const SVG_FOLDER = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>';

const SVG_FILE = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/></svg>';

// ----------------------------------------------------
// Element References
// ----------------------------------------------------
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const uploadIconWrap = document.getElementById('uploadIconWrap');
const uploadText = document.getElementById('uploadText');
const analyzeBtn = document.getElementById('analyzeBtn');

const placeholderResult = document.getElementById('placeholderResult');
const loadingResult = document.getElementById('loadingResult');
const loaderStatus = document.getElementById('loaderStatus');
const loaderStep = document.getElementById('loaderStep');
const actualResult = document.getElementById('actualResult');

const resultGauge = document.getElementById('resultGauge');
const percentText = document.getElementById('percentText');
const diagnosisResult = document.getElementById('diagnosisResult');
const modelSelect = document.getElementById('modelSelect');

const originalCanvas = document.getElementById('originalCanvas');
const gradcamCanvas = document.getElementById('gradcamCanvas');
const scorecamCanvas = document.getElementById('scorecamCanvas');

const gradcamTabHeader = document.getElementById('gradcamTabHeader');
const scorecamTabHeader = document.getElementById('scorecamTabHeader');
const gradcamTab = document.getElementById('gradcamTab');
const scorecamTab = document.getElementById('scorecamTab');

// History UI
const historyToggle = document.getElementById('historyToggle');
const historyToggleIcon = document.getElementById('historyToggleIcon');
const historyContent = document.getElementById('historyContent');
const historyPlaceholder = document.getElementById('historyPlaceholder');
const historyTableContainer = document.getElementById('historyTableContainer');
const historyTableBody = document.getElementById('historyTableBody');
const clearHistoryBtn = document.getElementById('clearHistoryBtn');

// Header
const siteHeader = document.getElementById('siteHeader');
const installBtn = document.getElementById('installBtn');

// Floating network badge
const networkBadge = document.getElementById('networkBadge');
const networkStatusText = document.getElementById('networkStatusText');

// Mobile navigation
const bottomNav = document.getElementById('bottomNav');
const navItems = document.querySelectorAll('.nav-item');
const tabViews = document.querySelectorAll('.tab-view');
const fabBtn = document.getElementById('fabBtn');

// Quick tip
const quickTip = document.getElementById('quickTip');
const quickTipClose = document.getElementById('quickTipClose');

let deferredPrompt = null;
let uploadedImage = null;
let currentFileName = "";
let hasShownQuickTip = false;
let isMobile = false;

// ----------------------------------------------------
// 0. Initialization
// ----------------------------------------------------
function checkMobile() {
  isMobile = window.matchMedia('(max-width: 768px)').matches;
}
checkMobile();
window.addEventListener('resize', checkMobile);

// Header scroll shadow
window.addEventListener('scroll', () => {
  if (window.scrollY > 10) {
    siteHeader.classList.add('scrolled');
  } else {
    siteHeader.classList.remove('scrolled');
  }
}, { passive: true });

// ----------------------------------------------------
// 1. Mobile Tab Navigation
// ----------------------------------------------------
function switchTab(tabName) {
  // Update nav items
  navItems.forEach(item => {
    if (item.dataset.tab === tabName) {
      item.classList.add('active');
    } else {
      item.classList.remove('active');
    }
  });

  // Update tab views
  if (isMobile) {
    tabViews.forEach(view => {
      if (view.dataset.tab === tabName) {
        view.classList.add('active');
      } else {
        view.classList.remove('active');
      }
    });
  }

  // Scroll to top on tab switch (mobile)
  if (isMobile) {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  // Auto-expand history
  if (tabName === 'history') {
    historyContent.classList.add('expanded');
    historyToggleIcon.classList.add('expanded');
  }

  // Trigger stat counter animation
  if (tabName === 'about') {
    animateStatCounters();
  }
}

navItems.forEach(item => {
  item.addEventListener('click', () => {
    switchTab(item.dataset.tab);
  });
});

// Desktop: all tab views visible
function syncDesktopLayout() {
  if (!isMobile) {
    tabViews.forEach(view => {
      view.classList.add('active');
    });
  }
}

window.addEventListener('resize', syncDesktopLayout);
syncDesktopLayout();

// ----------------------------------------------------
// 2. Floating Action Button
// ----------------------------------------------------
fabBtn.addEventListener('click', () => {
  if (!uploadedImage) {
    switchTab('scan');
    return;
  }
  analyzeBtn.click();
});

function updateFabState() {
  if (uploadedImage && !analyzeBtn.disabled) {
    fabBtn.classList.add('pulse');
    fabBtn.title = 'Run Diagnostics';
  } else {
    fabBtn.classList.remove('pulse');
    fabBtn.title = uploadedImage ? 'Processing...' : 'Upload an image first';
  }
}

// ----------------------------------------------------
// 3. Drag and Drop File Upload
// ----------------------------------------------------
dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
  dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  if (e.dataTransfer.files.length > 0) {
    handleFile(e.dataTransfer.files[0]);
  }
});

fileInput.addEventListener('change', (e) => {
  if (e.target.files.length > 0) {
    handleFile(e.target.files[0]);
  }
});

function handleFile(file) {
  if (!file.type.startsWith('image/')) {
    alert('Please upload a valid chest X-ray image file (JPEG or PNG).');
    return;
  }

  currentFileName = file.name;
  const reader = new FileReader();
  reader.onload = (event) => {
    const img = new Image();
    img.onload = () => {
      uploadedImage = img;
      analyzeBtn.disabled = false;

      // Update drop zone — use SVG file icon
      uploadIconWrap.innerHTML = SVG_FILE;
      uploadText.innerHTML = `Selected: <strong>${file.name}</strong>`;
      dropZone.classList.add('has-file');

      // Reset result view
      placeholderResult.classList.remove('hidden');
      loadingResult.classList.add('hidden');
      actualResult.classList.add('hidden');

      // Update FAB
      updateFabState();
    };
    img.src = event.target.result;
  };
  reader.readAsDataURL(file);
}

// =====================================================================
// 4. Real Inference with Backend API
// =====================================================================

const API_BASE_URL = 'http://localhost:5000/api';

async function runRealInference() {
  if (!uploadedImage || !fileInput.files.length) return;

  const targetModel = modelSelect.value;
  const file = fileInput.files[0];

  // Reset outputs
  placeholderResult.classList.add('hidden');
  actualResult.classList.add('hidden');
  loadingResult.classList.remove('hidden');

  // Disable button during processing
  analyzeBtn.disabled = true;
  fabBtn.classList.remove('pulse');

  // Switch to insights tab on mobile
  if (isMobile) {
    switchTab('insights');
  }

  // Show loading steps
  const steps = [
    { status: "Connecting to Backend...", step: "Establishing secure connection to inference server..." },
    { status: "Loading Model Weights...", step: `Fetching ${targetModel} model from GPU-accelerated backend...` },
    { status: "Preprocessing Inputs...", step: "Rescaling CXR matrix to 224×224×3 tensors..." },
    { status: "Running Model Layers...", step: "Executing neural network forward pass..." },
    { status: "Generating Predictions...", step: "Computing confidence scores and classifications..." },
  ];

  let currentStep = 0;
  loaderStatus.innerText = steps[0].status;
  loaderStep.innerText = steps[0].step;

  const stepInterval = setInterval(() => {
    currentStep++;
    if (currentStep < steps.length) {
      loaderStatus.innerText = steps[currentStep].status;
      loaderStep.innerText = steps[currentStep].step;
    }
  }, 500);

  try {
    // Call backend API
    const response = await sendPredictionRequest(file, targetModel);
    
    clearInterval(stepInterval);
    
    // Handle successful response
    if (response.success) {
      completeDiagnosisWithResults(response, targetModel);
    } else {
      showErrorMessage(response.error || 'Unknown error');
    }
  } catch (error) {
    clearInterval(stepInterval);
    console.error('[API Error]', error);
    showErrorMessage(`Connection Error: ${error.message}`);
  }

  // Re-enable button
  analyzeBtn.disabled = false;
  updateFabState();
}

async function sendPredictionRequest(file, modelName) {
  /**
   * Send image to backend API for inference
   * Returns: { success: true, prediction: {...}, model_info: {...}, ... }
   */
  
  const formData = new FormData();
  formData.append('file', file);
  formData.append('model', modelName);
  formData.append('use_quantized', 'true');

  try {
    console.log(`[API] Sending ${file.name} to ${modelName}...`);
    
    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: 'POST',
      body: formData,
      mode: 'cors',
      credentials: 'omit'
    });

    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.message || `HTTP ${response.status}`);
    }

    const data = await response.json();
    console.log('[API] Response:', data);
    return data;

  } catch (error) {
    console.error('[API Request Failed]', error);
    throw error;
  }
}

function showErrorMessage(message) {
  loadingResult.classList.add('hidden');
  actualResult.classList.remove('hidden');
  
  const errorHtml = `
    <div class="error-message">
      <div class="error-icon">⚠️</div>
      <h3>Connection Error</h3>
      <p>${message}</p>
      <p style="font-size: 0.9em; margin-top: 8px; color: #999;">
        Make sure the backend API is running: <code>python backend_api.py</code>
      </p>
    </div>
  `;
  
  const resultsCard = document.querySelector('.insights-card');
  if (resultsCard) {
    resultsCard.innerHTML = errorHtml;
  }
}

analyzeBtn.addEventListener('click', runRealInference);

function completeDiagnosisWithResults(apiResponse, targetModel) {
  /**
   * Display real prediction results from backend API
   * apiResponse = {
   *   success: true,
   *   prediction: {
   *     predicted_class: "PNEUMONIA" or "NORMAL",
   *     confidence: 0.9557,
   *     inference_time_ms: 2.45,
   *     class_probabilities: { NORMAL: 0.0443, PNEUMONIA: 0.9557 }
   *   },
   *   model_info: { name: "MobileNetV3-Small", type: "quantized", ... },
   *   timestamp: 1234567890
   * }
   */

  loadingResult.classList.add('hidden');
  actualResult.classList.remove('hidden');

  // Extract prediction data
  const prediction = apiResponse.prediction;
  const modelInfo = apiResponse.model_info;
  const isPneumonia = prediction.predicted_class === 'PNEUMONIA';
  
  // Convert confidence to percentage
  const confidencePercent = Math.round(prediction.confidence * 100);

  // Draw original image on canvas
  drawToCanvas(uploadedImage, originalCanvas);

  // Animate gauge fill with real confidence
  const gaugeColor = isPneumonia ? 'var(--accent-red)' : 'var(--accent-green)';
  animateGauge(confidencePercent, gaugeColor);

  // Update diagnostic labels with real results
  if (isPneumonia) {
    diagnosisResult.innerText = 'PNEUMONIA DETECTED';
    diagnosisResult.className = 'diagnostic-val infected';
  } else {
    diagnosisResult.innerText = 'NORMAL / HEALTHY';
    diagnosisResult.className = 'diagnostic-val healthy';
  }

  // Draw realistic heatmaps
  generateRealisticHeatmaps(uploadedImage, isPneumonia, targetModel);

  // Add to history with real data
  addScanToHistory(
    currentFileName,
    modelInfo.name,
    isPneumonia,
    confidencePercent,
    prediction.inference_time_ms
  );

  // Display inference metadata
  displayInferenceMetadata(apiResponse);

  // Show quick tip on mobile (first time only)
  if (isMobile && !hasShownQuickTip) {
    setTimeout(() => {
      quickTip.classList.add('visible');
      hasShownQuickTip = true;
    }, 800);
  }

  // Smooth scroll to results on desktop
  if (!isMobile) {
    const insightsCard = document.querySelector('.insights-card');
    if (insightsCard) {
      insightsCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }

  console.log('[Result]', {
    predicted_class: prediction.predicted_class,
    confidence: prediction.confidence,
    inference_time: prediction.inference_time_ms,
    model: modelInfo.name
  });
}

function displayInferenceMetadata(apiResponse) {
  /**
   * Display inference performance metrics
   */
  const prediction = apiResponse.prediction;
  const modelInfo = apiResponse.model_info;

  // Find or create metadata section
  let metadataDiv = document.querySelector('.inference-metadata');
  if (!metadataDiv) {
    const insightsCard = document.querySelector('.insights-card');
    if (!insightsCard) return;
    
    metadataDiv = document.createElement('div');
    metadataDiv.className = 'inference-metadata';
    insightsCard.appendChild(metadataDiv);
  }

  const timestamp = new Date(apiResponse.timestamp * 1000).toLocaleTimeString();
  
  metadataDiv.innerHTML = `
    <div style="margin-top: 20px; padding: 12px; background: rgba(100,200,255,0.05); border-radius: 6px; border-left: 3px solid #3b82f6; font-size: 0.9em;">
      <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 8px;">
        <div>
          <span style="color: #999;">Model:</span><br/>
          <strong>${modelInfo.name}</strong> (${modelInfo.type})
        </div>
        <div>
          <span style="color: #999;">Confidence:</span><br/>
          <strong>${(prediction.confidence * 100).toFixed(2)}%</strong>
        </div>
        <div>
          <span style="color: #999;">Inference Time:</span><br/>
          <strong>${prediction.inference_time_ms.toFixed(2)} ms</strong>
        </div>
        <div>
          <span style="color: #999;">Timestamp:</span><br/>
          <strong style="font-size: 0.9em;">${timestamp}</strong>
        </div>
      </div>
      <div style="margin-top: 8px;">
        <span style="color: #999;">Class Probabilities:</span><br/>
        <div style="display: flex; gap: 8px; margin-top: 4px; font-size: 0.85em;">
          <div>NORMAL: <strong>${(prediction.class_probabilities.NORMAL * 100).toFixed(2)}%</strong></div>
          <div>PNEUMONIA: <strong>${(prediction.class_probabilities.PNEUMONIA * 100).toFixed(2)}%</strong></div>
        </div>
      </div>
    </div>
  `;
}

function generateRealisticHeatmaps(img, isInfected, targetModel) {
  /**
   * Generate more realistic heatmaps based on prediction result
   */
  drawToCanvas(img, gradcamCanvas);
  drawToCanvas(img, scorecamCanvas);

  const gradCtx = gradcamCanvas.getContext('2d');
  const scoreCtx = scorecamCanvas.getContext('2d');

  if (isInfected) {
    // Show infection patterns for pneumonia
    let xOffset = 0;
    let yOffset = 0;
    if (targetModel === 'MobileNetV2') {
      xOffset = 12;
      yOffset = -5;
    } else if (targetModel === 'EfficientNet') {
      xOffset = -8;
      yOffset = 10;
    }

    // Grad-CAM (coarse/blurry)
    drawBlurryCircle(gradCtx, 65 + xOffset, 110 + yOffset, 42, 'rgba(239, 68, 68, 0.48)');
    drawBlurryCircle(gradCtx, 75 + xOffset, 120 + yOffset, 55, 'rgba(245, 158, 11, 0.32)');
    drawBlurryCircle(gradCtx, 150, 130, 38, 'rgba(16, 185, 129, 0.2)');

    // Score-CAM (sharper)
    drawBlurryCircle(scoreCtx, 60 + xOffset, 105 + yOffset, 28, 'rgba(239, 68, 68, 0.52)');
    drawBlurryCircle(scoreCtx, 65 + xOffset, 110 + yOffset, 40, 'rgba(245, 158, 11, 0.28)');
    drawBlurryCircle(scoreCtx, 155, 125, 30, 'rgba(59, 130, 246, 0.18)');
  } else {
    // Show normal activation patterns
    drawBlurryCircle(gradCtx, 112, 100, 52, 'rgba(59, 130, 246, 0.16)');
    drawBlurryCircle(scoreCtx, 112, 105, 45, 'rgba(16, 185, 129, 0.14)');
  }
}

// Animated gauge fill
function animateGauge(targetPercent, color) {
  let current = 0;
  const duration = 800;
  const startTime = performance.now();

  function updateGauge(currentTime) {
    const elapsed = currentTime - startTime;
    const progress = Math.min(elapsed / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);
    current = Math.round(targetPercent * eased);

    resultGauge.style.background = `conic-gradient(${color} ${current}%, rgba(255, 255, 255, 0.04) ${current}%)`;
    percentText.innerText = `${current}%`;

    if (progress < 1) {
      requestAnimationFrame(updateGauge);
    }
  }
  requestAnimationFrame(updateGauge);
}

// ----------------------------------------------------
// 5. xAI Tab Switching
// ----------------------------------------------------
const xaiTabs = [
  { header: gradcamTabHeader, view: gradcamTab },
  { header: scorecamTabHeader, view: scorecamTab }
];

xaiTabs.forEach((tab) => {
  tab.header.addEventListener('click', () => {
    xaiTabs.forEach(t => {
      t.header.classList.remove('active');
      t.view.classList.add('hidden');
    });
    tab.header.classList.add('active');
    tab.view.classList.remove('hidden');
  });
});

// ----------------------------------------------------
// 6. Canvas Drawing & Heatmap Generation
// ----------------------------------------------------
function drawToCanvas(img, canvas) {
  const ctx = canvas.getContext('2d');
  canvas.width = 224;
  canvas.height = 224;
  ctx.drawImage(img, 0, 0, 224, 224);
}

function generateSimulatedHeatmaps(img, isInfected, targetModel) {
  drawToCanvas(img, gradcamCanvas);
  drawToCanvas(img, scorecamCanvas);

  const gradCtx = gradcamCanvas.getContext('2d');
  const scoreCtx = scorecamCanvas.getContext('2d');

  if (isInfected) {
    let xOffset = 0;
    let yOffset = 0;
    if (targetModel === 'MobileNetV2') {
      xOffset = 12;
      yOffset = -5;
    } else if (targetModel === 'EfficientNet') {
      xOffset = -8;
      yOffset = 10;
    }

    // Grad-CAM (coarse/blurry)
    drawBlurryCircle(gradCtx, 65 + xOffset, 110 + yOffset, 42, 'rgba(239, 68, 68, 0.48)');
    drawBlurryCircle(gradCtx, 75 + xOffset, 120 + yOffset, 55, 'rgba(245, 158, 11, 0.32)');
    drawBlurryCircle(gradCtx, 150, 130, 38, 'rgba(16, 185, 129, 0.2)');

    // Score-CAM (sharper)
    drawBlurryCircle(scoreCtx, 60 + xOffset, 105 + yOffset, 28, 'rgba(239, 68, 68, 0.52)');
    drawBlurryCircle(scoreCtx, 65 + xOffset, 110 + yOffset, 40, 'rgba(245, 158, 11, 0.28)');
    drawBlurryCircle(scoreCtx, 155, 125, 30, 'rgba(59, 130, 246, 0.18)');
  } else {
    drawBlurryCircle(gradCtx, 112, 100, 52, 'rgba(59, 130, 246, 0.16)');
    drawBlurryCircle(scoreCtx, 112, 105, 45, 'rgba(16, 185, 129, 0.14)');
  }
}

function drawBlurryCircle(ctx, x, y, radius, color) {
  ctx.save();
  const gradient = ctx.createRadialGradient(x, y, 2, x, y, radius);
  gradient.addColorStop(0, color);
  gradient.addColorStop(0.5, color.replace(/[\d\.]+\)$/, '0.22)'));
  gradient.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = gradient;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fill();
  ctx.restore();
}

// ----------------------------------------------------
// 7. Diagnosis History (LocalStorage)
// ----------------------------------------------------
historyToggle.addEventListener('click', () => {
  historyContent.classList.toggle('expanded');
  historyToggleIcon.classList.toggle('expanded');
});

function addScanToHistory(filename, model, isPneumonia, probability, inferenceTime = 0) {
  const history = getHistory();
  const timestamp = new Date().toLocaleString();

  const scanRecord = {
    timestamp,
    model,
    filename,
    isPneumonia,
    probability,
    inferenceTime
  };

  history.unshift(scanRecord);
  localStorage.setItem('pneumoscan_history', JSON.stringify(history));
  renderHistory();

  historyContent.classList.add('expanded');
  historyToggleIcon.classList.add('expanded');
}

function getHistory() {
  const data = localStorage.getItem('pneumoscan_history');
  return data ? JSON.parse(data) : [];
}

function renderHistory() {
  const history = getHistory();
  if (history.length === 0) {
    historyPlaceholder.classList.remove('hidden');
    historyTableContainer.classList.add('hidden');
    return;
  }

  historyPlaceholder.classList.add('hidden');
  historyTableContainer.classList.remove('hidden');

  historyTableBody.innerHTML = '';
  history.forEach(record => {
    const item = document.createElement('div');
    item.className = 'history-item';

    const resultBadge = record.isPneumonia
      ? `<span class="history-result-badge infected">Pneumonia</span>`
      : `<span class="history-result-badge healthy">Normal</span>`;

    item.innerHTML = `
      <div class="history-item-meta">
        <div class="history-item-icon">
          <svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/></svg>
        </div>
        <div class="history-item-details">
          <div class="history-item-filename">${record.filename}</div>
          <div class="history-item-model-date">
            <span class="history-item-model">${record.model}</span>
            <span class="history-item-sep">•</span>
            <span class="history-item-date">${record.timestamp}</span>
          </div>
        </div>
      </div>
      <div class="history-item-stats">
        <div class="history-item-prob-container">
          <span class="history-item-prob">${record.probability}% Probability</span>
          <div class="history-item-prob-bar">
            <div class="history-item-prob-fill ${record.isPneumonia ? 'infected' : 'healthy'}" style="width: ${record.probability}%"></div>
          </div>
        </div>
        <div class="history-item-badge-wrap">
          ${resultBadge}
        </div>
      </div>
    `;
    historyTableBody.appendChild(item);
  });
}

clearHistoryBtn.addEventListener('click', () => {
  if (confirm("Are you sure you want to clear your local diagnostics history log?")) {
    localStorage.removeItem('pneumoscan_history');
    renderHistory();
  }
});

// ----------------------------------------------------
// 8. PWA Install
// ----------------------------------------------------
window.addEventListener('beforeinstallprompt', (e) => {
  e.preventDefault();
  deferredPrompt = e;
  installBtn.style.display = 'flex';
});

installBtn.addEventListener('click', () => {
  if (!deferredPrompt) return;
  installBtn.style.display = 'none';
  deferredPrompt.prompt();

  deferredPrompt.userChoice.then((choiceResult) => {
    if (choiceResult.outcome === 'accepted') {
      console.log('[PnemoXAI] User accepted installation');
    } else {
      console.log('[PnemoXAI] User dismissed installation');
    }
    deferredPrompt = null;
  });
});

window.addEventListener('appinstalled', () => {
  console.log('[PnemoXAI] App installed successfully');
  installBtn.style.display = 'none';
});

// ----------------------------------------------------
// 9. Online / Offline Detection (Floating Badge)
// ----------------------------------------------------
function updateNetworkStatus() {
  if (navigator.onLine) {
    networkBadge.classList.remove('offline');
    networkStatusText.textContent = 'Online';
  } else {
    networkBadge.classList.add('offline');
    networkStatusText.textContent = 'Offline';
  }
}

window.addEventListener('online', updateNetworkStatus);
window.addEventListener('offline', updateNetworkStatus);
updateNetworkStatus();

// ----------------------------------------------------
// 10. Stat Counter Animation
// ----------------------------------------------------
let statsAnimated = false;

function animateStatCounters() {
  if (statsAnimated) return;
  statsAnimated = true;

  const statValues = document.querySelectorAll('.stat-value[data-target]');
  statValues.forEach(el => {
    const target = parseFloat(el.dataset.target);
    const suffix = el.dataset.suffix || '';
    const decimals = parseInt(el.dataset.decimals) || (target % 1 !== 0 && target > 1 ? 2 : 0);
    const duration = 1200;
    const startTime = performance.now();

    function update(currentTime) {
      const elapsed = currentTime - startTime;
      const progress = Math.min(elapsed / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 4);
      const current = target * eased;

      el.textContent = current.toFixed(decimals) + suffix;

      if (progress < 1) {
        requestAnimationFrame(update);
      } else {
        el.textContent = target.toFixed(decimals) + suffix;
      }
    }
    requestAnimationFrame(update);
  });
}

// IntersectionObserver for stats animation on scroll (desktop)
const statsGrid = document.getElementById('statsGrid');
if (statsGrid && 'IntersectionObserver' in window) {
  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        animateStatCounters();
        observer.unobserve(entry.target);
      }
    });
  }, { threshold: 0.3 });
  observer.observe(statsGrid);
}

// ----------------------------------------------------
// 11. Quick Tip Dismiss
// ----------------------------------------------------
quickTipClose.addEventListener('click', () => {
  quickTip.classList.remove('visible');
});

// Auto-dismiss after 8 seconds
let quickTipTimeout = null;
const tipObserver = new MutationObserver(() => {
  if (quickTip.classList.contains('visible')) {
    clearTimeout(quickTipTimeout);
    quickTipTimeout = setTimeout(() => {
      quickTip.classList.remove('visible');
    }, 8000);
  }
});
tipObserver.observe(quickTip, { attributes: true, attributeFilter: ['class'] });

// ----------------------------------------------------
// 12. Initialize
// ----------------------------------------------------
renderHistory();
