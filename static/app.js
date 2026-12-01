(() => {
  "use strict";

  const PALETTE = [
    "#38bdf8", "#f97316", "#22c55e", "#e879f9", "#facc15",
    "#fb7185", "#2dd4bf", "#a78bfa", "#60a5fa", "#f472b6",
    "#34d399", "#fbbf24", "#818cf8"
  ];

  const DEFAULT_CONF = 0.45;
  const DEFAULT_IOU = 0.55;

  const state = {
    mode: "image",
    info: null,
    currentImageBlob: null,
    currentImageEl: null,
    currentSourceName: "",
    currentVideoUrl: null,
    lastResult: null,
    selectedClassFilter: null,
    hoveredDetectionId: null,
    webcamStream: null,
    webcamRunning: false,
    webcamBusy: false,
    recentFaces: { boxes: [], ts: 0 },
    videoBusy: false,
    videoAnimId: null,
    debounceTimer: null,
    detectController: null,
  };

  // DOM Elements
  const tabBtns = document.querySelectorAll(".tab-btn");
  const modeControls = {
    image: document.getElementById("controls-image"),
    webcam: document.getElementById("controls-webcam"),
    video: document.getElementById("controls-video"),
  };

  const dropZone = document.getElementById("drop-zone");
  const imageInput = document.getElementById("image-input");
  const browseImageBtn = document.getElementById("browse-image-btn");
  const randomSampleBtn = document.getElementById("random-sample-btn");

  const webcamToggleBtn = document.getElementById("webcam-toggle-btn");
  const webcamStatus = document.getElementById("webcam-status");
  const webcamFps = document.getElementById("webcam-fps");
  const webcamVideo = document.getElementById("webcam-video");

  const videoInput = document.getElementById("video-input");
  const browseVideoBtn = document.getElementById("browse-video-btn");
  const videoPlayBtn = document.getElementById("video-play-btn");
  const videoDetectToggle = document.getElementById("video-detect-toggle");
  const videoStatus = document.getElementById("video-status");
  const fileVideo = document.getElementById("file-video");

  const statusDot = document.getElementById("status-dot");
  const loadingBadge = document.getElementById("loading-badge");
  const viewportTitle = document.getElementById("viewport-title");
  const emptyPlaceholder = document.getElementById("empty-placeholder");
  const outputCanvas = document.getElementById("output-canvas");
  const ctx = outputCanvas.getContext("2d");

  const showBoxesToggle = document.getElementById("show-boxes-toggle");
  const downloadPngBtn = document.getElementById("download-png-btn");
  const exportJsonBtn = document.getElementById("export-json-btn");

  const confSlider = document.getElementById("conf-slider");
  const confValue = document.getElementById("conf-value");
  const iouSlider = document.getElementById("iou-slider");
  const iouValue = document.getElementById("iou-value");
  const agnosticNmsToggle = document.getElementById("agnostic-nms-toggle");
  const faceGuardToggle = document.getElementById("face-guard-toggle");
  const showLabelsToggle = document.getElementById("show-labels-toggle");
  const showConfToggle = document.getElementById("show-conf-toggle");
  const resetParamsBtn = document.getElementById("reset-params-btn");

  const statTotal = document.getElementById("stat-total");
  const statLatency = document.getElementById("stat-latency");
  const statClasses = document.getElementById("stat-classes");
  const classCountsEl = document.getElementById("class-counts");
  const clearFilterBtn = document.getElementById("clear-filter-btn");
  const detectionsListEl = document.getElementById("detections-list");

  const offscreenCanvas = document.createElement("canvas");
  const offscreenCtx = offscreenCanvas.getContext("2d");

  function classColor(classId) {
    return PALETTE[Math.abs(classId) % PALETTE.length];
  }

  function setStatusIndicator(status) {
    statusDot.classList.remove("ready", "busy");
    if (status === "ready") statusDot.classList.add("ready");
    if (status === "busy") statusDot.classList.add("busy");
  }

  function resetDetectionSidebar() {
    state.lastResult = null;
    state.selectedClassFilter = null;
    state.hoveredDetectionId = null;
    statTotal.textContent = "0";
    statLatency.textContent = "—";
    statClasses.textContent = "0";
    clearFilterBtn.classList.add("hidden");
    classCountsEl.textContent = "No detections yet.";
    detectionsListEl.textContent = "Run inference to inspect objects.";
  }

  // Initialization
  async function init() {
    try {
      const res = await fetch("/api/info");
      state.info = await res.json();

      if (state.info.samples && state.info.samples.length > 0) {
        loadSampleImage(state.info.samples[0]);
      }
    } catch (err) {
      viewportTitle.textContent = `Failed to load model info: ${err.message}`;
    }
  }

  // Mode Switching
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => switchMode(btn.dataset.mode));
  });

  function switchMode(newMode) {
    if (state.mode === newMode) return;

    if (state.detectController) {
      state.detectController.abort();
      state.detectController = null;
    }
    loadingBadge.classList.add("hidden");

    stopWebcam();
    stopVideoLoop();
    if (!fileVideo.paused) fileVideo.pause();
    videoPlayBtn.textContent = "Play";

    state.mode = newMode;
    tabBtns.forEach((b) => {
      const active = b.dataset.mode === newMode;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });

    Object.entries(modeControls).forEach(([k, el]) => {
      el.classList.toggle("hidden", k !== newMode);
    });

    if (newMode === "image" && state.currentImageEl) {
      renderCanvas(state.currentImageEl, state.lastResult?.detections || []);
      viewportTitle.textContent = state.currentSourceName || "Image";
      setStatusIndicator("ready");
      downloadPngBtn.disabled = false;
      exportJsonBtn.disabled = !state.lastResult;
    } else if (newMode === "webcam") {
      resetDetectionSidebar();
      viewportTitle.textContent = "Live Webcam Feed";
      setStatusIndicator("idle");
      outputCanvas.classList.add("hidden");
      emptyPlaceholder.classList.remove("hidden");
      emptyPlaceholder.textContent = 'Click "Start Webcam" to run live fastener detection.';
      downloadPngBtn.disabled = true;
      exportJsonBtn.disabled = true;
    } else if (newMode === "video") {
      resetDetectionSidebar();
      setStatusIndicator(fileVideo.src ? "ready" : "idle");
      if (fileVideo.src) {
        viewportTitle.textContent = `${videoStatus.textContent} (${fileVideo.videoWidth}×${fileVideo.videoHeight})`;
        renderCanvas(fileVideo, []);
        downloadPngBtn.disabled = false;
        exportJsonBtn.disabled = true;
      } else {
        viewportTitle.textContent = "Video Analysis";
        outputCanvas.classList.add("hidden");
        emptyPlaceholder.classList.remove("hidden");
        emptyPlaceholder.textContent = 'Click "Load Video File" to open a local video.';
        downloadPngBtn.disabled = true;
        exportJsonBtn.disabled = true;
      }
    }
  }

  // API Detection
  async function detectBlob(blob, filename = "frame.jpg", signal = undefined) {
    const form = new FormData();
    form.append("file", blob, filename);
    form.append("conf", confSlider.value);
    form.append("iou", iouSlider.value);
    form.append("agnostic_nms", String(agnosticNmsToggle.checked));
    form.append("filter_faces", String(faceGuardToggle.checked));

    const res = await fetch("/api/detect", { method: "POST", body: form, signal });
    if (!res.ok) {
      const msg = await res.text();
      throw new Error(msg || `HTTP ${res.status}`);
    }
    return await res.json();
  }

  // Image Mode
  browseImageBtn.addEventListener("click", () => imageInput.click());
  imageInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleImageFile(file);
    imageInput.value = "";
  });

  const canvasStage = document.getElementById("canvas-stage");
  [dropZone, canvasStage].forEach((target) => {
    target.addEventListener("dragover", (e) => {
      if (state.mode !== "image") return;
      e.preventDefault();
      target.classList.add("drag-over");
    });
    target.addEventListener("dragleave", () => target.classList.remove("drag-over"));
    target.addEventListener("drop", (e) => {
      if (state.mode !== "image") return;
      e.preventDefault();
      target.classList.remove("drag-over");
      const file = e.dataTransfer.files?.[0];
      if (file) handleImageFile(file);
    });
  });

  randomSampleBtn.addEventListener("click", () => {
    const samples = state.info?.samples || [];
    if (!samples.length) return;
    const pick = samples[Math.floor(Math.random() * samples.length)];
    loadSampleImage(pick);
  });

  async function handleImageFile(file) {
    state.currentImageBlob = file;
    state.currentSourceName = file.name;
    state.selectedClassFilter = null;
    state.hoveredDetectionId = null;
    await runCurrentImageDetection();
  }

  async function loadSampleImage(filename) {
    try {
      const url = `/api/samples/${encodeURIComponent(filename)}`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      state.currentImageBlob = blob;
      state.currentSourceName = filename;
      state.selectedClassFilter = null;
      state.hoveredDetectionId = null;
      await runCurrentImageDetection();
    } catch (err) {
      viewportTitle.textContent = `Error loading sample: ${err.message}`;
    }
  }

  async function runCurrentImageDetection() {
    if (!state.currentImageBlob) return;

    if (state.detectController) state.detectController.abort();
    const controller = new AbortController();
    state.detectController = controller;

    setStatusIndicator("busy");
    loadingBadge.classList.remove("hidden");
    viewportTitle.textContent = `Analyzing ${state.currentSourceName}...`;

    try {
      const [imgEl, result] = await Promise.all([
        blobToImage(state.currentImageBlob),
        detectBlob(state.currentImageBlob, state.currentSourceName, controller.signal),
      ]);
      if (state.mode !== "image" || controller.signal.aborted) return;

      state.currentImageEl = imgEl;
      state.lastResult = result;
      viewportTitle.textContent = `${state.currentSourceName} (${result.width}×${result.height})`;
      setStatusIndicator("ready");
      renderCanvas(imgEl, result.detections);
      updateSidebar(result);
      downloadPngBtn.disabled = false;
      exportJsonBtn.disabled = false;
    } catch (err) {
      if (err.name === "AbortError") return;
      setStatusIndicator("idle");
      viewportTitle.textContent = `Detection failed: ${err.message}`;
    } finally {
      if (state.detectController === controller) {
        loadingBadge.classList.add("hidden");
        state.detectController = null;
      }
    }
  }

  function blobToImage(blob) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        resolve(img);
      };
      img.onerror = (e) => {
        URL.revokeObjectURL(url);
        reject(e);
      };
      img.src = url;
    });
  }

  // Canvas Rendering
  function renderCanvas(sourceEl, detections) {
    const width = sourceEl.videoWidth || sourceEl.naturalWidth || sourceEl.width;
    const height = sourceEl.videoHeight || sourceEl.naturalHeight || sourceEl.height;
    if (!width || !height) return;

    if (outputCanvas.width !== width || outputCanvas.height !== height) {
      outputCanvas.width = width;
      outputCanvas.height = height;
    }

    emptyPlaceholder.classList.add("hidden");
    outputCanvas.classList.remove("hidden");
    ctx.drawImage(sourceEl, 0, 0, width, height);

    if (!showBoxesToggle.checked) return;

    const showLabels = showLabelsToggle.checked;
    const showConf = showConfToggle.checked;
    const scale = Math.max(1, width / 800);
    const lineWidth = Math.max(2, Math.round(2.5 * scale));
    const fontSize = Math.max(13, Math.round(15 * scale));

    ctx.font = `600 ${fontSize}px Inter, system-ui, sans-serif`;
    ctx.textBaseline = "top";

    for (const det of detections) {
      if (state.selectedClassFilter && det.class_name !== state.selectedClassFilter) {
        continue;
      }

      const [x1, y1, x2, y2] = det.bbox;
      const bw = x2 - x1;
      const bh = y2 - y1;
      const color = classColor(det.class_id);
      const isHovered = state.hoveredDetectionId === det.id;

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = isHovered ? lineWidth * 2 : lineWidth;
      if (state.hoveredDetectionId !== null && !isHovered) {
        ctx.globalAlpha = 0.4;
      }
      ctx.strokeRect(x1, y1, bw, bh);

      if (isHovered) {
        ctx.fillStyle = color;
        ctx.globalAlpha = 0.16;
        ctx.fillRect(x1, y1, bw, bh);
        ctx.globalAlpha = 1;
      }

      if (showLabels) {
        const pct = Math.round(det.confidence * 100);
        const text = showConf ? `${det.class_name} ${pct}%` : det.class_name;
        const padX = Math.round(6 * scale);
        const padY = Math.round(3 * scale);
        const textWidth = ctx.measureText(text).width;
        const labelH = fontSize + padY * 2;
        const labelY = y1 - labelH >= 0 ? y1 - labelH : y1;

        ctx.fillStyle = color;
        ctx.fillRect(x1, labelY, textWidth + padX * 2, labelH);
        ctx.fillStyle = "#08101a";
        ctx.fillText(text, x1 + padX, labelY + padY);
      }
      ctx.restore();
    }
  }

  // Sidebar Updates
  function updateSidebar(result) {
    statTotal.textContent = String(result.total_objects);
    statLatency.textContent = `${result.inference_ms} ms`;
    statClasses.textContent = String(Object.keys(result.counts).length);

    clearFilterBtn.classList.toggle("hidden", state.selectedClassFilter === null);

    classCountsEl.innerHTML = "";
    const countEntries = Object.entries(result.counts);
    if (countEntries.length === 0) {
      classCountsEl.textContent = "No objects above confidence threshold.";
    } else {
      for (const [clsName, count] of countEntries) {
        const detMatch = result.detections.find((d) => d.class_name === clsName);
        const pill = document.createElement("button");
        pill.type = "button";
        pill.className = "class-pill";
        if (state.selectedClassFilter === clsName) pill.classList.add("selected");

        const swatch = document.createElement("span");
        swatch.className = "swatch";
        swatch.style.background = classColor(detMatch ? detMatch.class_id : 0);

        const label = document.createElement("span");
        label.textContent = `${clsName}: ${count}`;

        pill.append(swatch, label);
        pill.addEventListener("click", () => {
          state.selectedClassFilter = state.selectedClassFilter === clsName ? null : clsName;
          redrawActiveFrame();
          updateSidebar(result);
        });
        classCountsEl.appendChild(pill);
      }
    }

    detectionsListEl.innerHTML = "";
    const filtered = state.selectedClassFilter
      ? result.detections.filter((d) => d.class_name === state.selectedClassFilter)
      : result.detections;

    if (filtered.length === 0) {
      detectionsListEl.textContent = "No detections matching filter.";
      return;
    }

    for (const det of filtered) {
      const row = document.createElement("div");
      row.className = "det-row";

      const left = document.createElement("div");
      left.className = "det-left";

      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.background = classColor(det.class_id);

      const nameEl = document.createElement("strong");
      nameEl.textContent = det.class_name;

      const bboxEl = document.createElement("span");
      bboxEl.className = "det-bbox mono";
      bboxEl.textContent = `[${det.bbox.map((n) => Math.round(n)).join(", ")}]`;

      left.append(swatch, nameEl);

      const right = document.createElement("div");
      right.style.textAlign = "right";
      const confEl = document.createElement("div");
      confEl.className = "mono";
      confEl.textContent = `${(det.confidence * 100).toFixed(1)}%`;
      right.append(confEl, bboxEl);

      row.append(left, right);
      row.addEventListener("mouseenter", () => {
        state.hoveredDetectionId = det.id;
        redrawActiveFrame();
      });
      row.addEventListener("mouseleave", () => {
        state.hoveredDetectionId = null;
        redrawActiveFrame();
      });
      detectionsListEl.appendChild(row);
    }
  }

  clearFilterBtn.addEventListener("click", () => {
    state.selectedClassFilter = null;
    if (state.lastResult) {
      redrawActiveFrame();
      updateSidebar(state.lastResult);
    }
  });

  function redrawActiveFrame() {
    const dets = state.lastResult?.detections || [];
    if (state.mode === "image" && state.currentImageEl) {
      renderCanvas(state.currentImageEl, dets);
    } else if (state.mode === "webcam" && state.webcamRunning && webcamVideo.readyState >= 2) {
      renderCanvas(webcamVideo, dets);
    } else if (state.mode === "video" && fileVideo.src) {
      renderCanvas(fileVideo, dets);
    }
  }

  // Settings & Threshold Sliders
  function onParamChange() {
    confValue.textContent = Number(confSlider.value).toFixed(2);
    iouValue.textContent = Number(iouSlider.value).toFixed(2);
    if (state.mode === "image" && state.currentImageBlob) {
      clearTimeout(state.debounceTimer);
      state.debounceTimer = setTimeout(runCurrentImageDetection, 150);
    }
  }

  confSlider.addEventListener("input", onParamChange);
  iouSlider.addEventListener("input", onParamChange);
  agnosticNmsToggle.addEventListener("change", onParamChange);
  faceGuardToggle.addEventListener("change", onParamChange);
  showBoxesToggle.addEventListener("change", redrawActiveFrame);
  showLabelsToggle.addEventListener("change", redrawActiveFrame);
  showConfToggle.addEventListener("change", redrawActiveFrame);

  resetParamsBtn.addEventListener("click", () => {
    confSlider.value = String(DEFAULT_CONF);
    iouSlider.value = String(DEFAULT_IOU);
    agnosticNmsToggle.checked = true;
    faceGuardToggle.checked = true;
    showBoxesToggle.checked = true;
    showLabelsToggle.checked = true;
    showConfToggle.checked = true;
    onParamChange();
    redrawActiveFrame();
  });

  // Webcam Mode
  webcamToggleBtn.addEventListener("click", () => {
    if (state.webcamRunning) stopWebcam();
    else startWebcam();
  });

  async function startWebcam() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      state.webcamStream = stream;
      webcamVideo.srcObject = stream;
      await webcamVideo.play();
      state.webcamRunning = true;
      resetDetectionSidebar();
      setStatusIndicator("ready");
      webcamToggleBtn.textContent = "Stop Camera";
      webcamStatus.textContent = "Live";
      webcamStatus.classList.add("live");
      webcamFps.classList.remove("hidden");
      downloadPngBtn.disabled = false;
      requestAnimationFrame(webcamLoop);
    } catch (err) {
      webcamStatus.textContent = `Camera error: ${err.message}`;
    }
  }

  function stopWebcam() {
    state.webcamRunning = false;
    state.webcamBusy = false;
    state.recentFaces = { boxes: [], ts: 0 };
    if (state.webcamStream) {
      state.webcamStream.getTracks().forEach((t) => t.stop());
      state.webcamStream = null;
    }
    webcamVideo.srcObject = null;
    webcamToggleBtn.textContent = "Start Camera";
    webcamStatus.textContent = "Idle";
    webcamStatus.classList.remove("live");
    webcamFps.classList.add("hidden");
  }

  function filterRecentWebcamFaces(result) {
    if (!faceGuardToggle.checked) return result;
    const now = performance.now();
    if (result.faces && result.faces.length > 0) {
      state.recentFaces = { boxes: result.faces, ts: now };
      return result;
    }
    if (now - state.recentFaces.ts > 1500 || state.recentFaces.boxes.length === 0) {
      return result;
    }
    const kept = [];
    const counts = {};
    for (const det of result.detections) {
      const [x1, y1, x2, y2] = det.bbox;
      const cx = (x1 + x2) * 0.5;
      const cy = (y1 + y2) * 0.5;
      const inRecentFace = state.recentFaces.boxes.some(
        ([fx1, fy1, fx2, fy2]) => cx >= fx1 && cx <= fx2 && cy >= fy1 && cy <= fy2
      );
      if (!inRecentFace) {
        kept.push(det);
        counts[det.class_name] = (counts[det.class_name] || 0) + 1;
      }
    }
    return {
      ...result,
      detections: kept,
      counts,
      total_objects: kept.length,
    };
  }

  function webcamLoop() {
    if (!state.webcamRunning || state.mode !== "webcam") return;
    if (webcamVideo.readyState >= 2) {
      renderCanvas(webcamVideo, state.lastResult?.detections || []);
      if (!state.webcamBusy) {
        state.webcamBusy = true;
        const t0 = performance.now();
        captureVideoFrameBlob(webcamVideo)
          .then((blob) => detectBlob(blob, "webcam.jpg"))
          .then((result) => {
            if (!state.webcamRunning || state.mode !== "webcam") return;
            const filtered = filterRecentWebcamFaces(result);
            state.lastResult = filtered;
            updateSidebar(filtered);
            exportJsonBtn.disabled = false;
            const dt = (performance.now() - t0) / 1000;
            if (dt > 0) webcamFps.textContent = `${(1 / dt).toFixed(1)} FPS`;
          })
          .catch(() => {})
          .finally(() => {
            state.webcamBusy = false;
          });
      }
    }
    requestAnimationFrame(webcamLoop);
  }

  // Video Mode
  browseVideoBtn.addEventListener("click", () => videoInput.click());
  videoInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    stopVideoLoop();
    if (state.currentVideoUrl) {
      URL.revokeObjectURL(state.currentVideoUrl);
    }
    state.currentVideoUrl = URL.createObjectURL(file);
    fileVideo.src = state.currentVideoUrl;
    resetDetectionSidebar();

    fileVideo.onloadedmetadata = () => {
      videoPlayBtn.disabled = false;
      videoPlayBtn.textContent = "Play";
      downloadPngBtn.disabled = false;
      exportJsonBtn.disabled = true;
      videoStatus.textContent = file.name;
      viewportTitle.textContent = `${file.name} (${fileVideo.videoWidth}×${fileVideo.videoHeight})`;
      setStatusIndicator("ready");
      fileVideo.currentTime = 0;
    };
    fileVideo.onseeked = () => {
      if (state.mode === "video" && fileVideo.paused) {
        renderCanvas(fileVideo, state.lastResult?.detections || []);
      }
    };
    videoInput.value = "";
  });

  videoPlayBtn.addEventListener("click", () => {
    if (!fileVideo.src) return;
    if (fileVideo.paused) {
      fileVideo.play();
      videoPlayBtn.textContent = "Pause";
      videoStatus.classList.add("live");
      state.videoAnimId = requestAnimationFrame(videoLoop);
    } else {
      fileVideo.pause();
      videoPlayBtn.textContent = "Play";
      videoStatus.classList.remove("live");
      stopVideoLoop();
    }
  });

  fileVideo.addEventListener("ended", () => {
    videoPlayBtn.textContent = "Play";
    videoStatus.classList.remove("live");
    stopVideoLoop();
  });

  function stopVideoLoop() {
    if (state.videoAnimId !== null) {
      cancelAnimationFrame(state.videoAnimId);
      state.videoAnimId = null;
    }
    state.videoBusy = false;
  }

  function videoLoop() {
    if (fileVideo.paused || fileVideo.ended || state.mode !== "video") return;
    renderCanvas(fileVideo, state.lastResult?.detections || []);

    if (videoDetectToggle.checked && !state.videoBusy) {
      state.videoBusy = true;
      captureVideoFrameBlob(fileVideo)
        .then((blob) => detectBlob(blob, "video_frame.jpg"))
        .then((result) => {
          if (state.mode !== "video") return;
          state.lastResult = result;
          updateSidebar(result);
          exportJsonBtn.disabled = false;
        })
        .catch(() => {})
        .finally(() => {
          state.videoBusy = false;
        });
    }
    state.videoAnimId = requestAnimationFrame(videoLoop);
  }

  function captureVideoFrameBlob(videoEl) {
    const w = videoEl.videoWidth;
    const h = videoEl.videoHeight;
    if (offscreenCanvas.width !== w || offscreenCanvas.height !== h) {
      offscreenCanvas.width = w;
      offscreenCanvas.height = h;
    }
    offscreenCtx.drawImage(videoEl, 0, 0, w, h);
    return new Promise((resolve) => offscreenCanvas.toBlob(resolve, "image/jpeg", 0.85));
  }

  // Export Actions
  downloadPngBtn.addEventListener("click", () => {
    const link = document.createElement("a");
    link.download = `annotated_${state.currentSourceName || "detection"}.png`;
    link.href = outputCanvas.toDataURL("image/png");
    link.click();
  });

  exportJsonBtn.addEventListener("click", () => {
    if (!state.lastResult) return;
    const blob = new Blob([JSON.stringify(state.lastResult, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.download = `detections_${state.currentSourceName || "frame"}.json`;
    link.href = url;
    link.click();
    URL.revokeObjectURL(url);
  });

  init();
})();
