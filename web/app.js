(() => {
  "use strict";

  const state = {
    mode: "video", // "video" | "image"
    settings: {
      device: "cpu",
      device_label: "CPU",
      available_devices: [],
      stroke_width: 30,
      crop_enabled: true,
      crop_size: 250,
      default_workers: 2,
    },
    video: null, // { video_path, name, width, height, fps, frame_count, duration_sec, size_bytes }
    frameIdx: 0,
    image: null, // { name, dataUrl, width, height }
    masks: [],
    activeMaskId: null,
    strokes: [], // array of { size, points: [{x, y}] } in natural media coordinates
    currentStroke: null,
    isDrawing: false,
    pollTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function toast(msg, isError = false) {
    const el = document.createElement("div");
    el.className = `toast${isError ? " error" : ""}`;
    el.textContent = msg;
    $("toastContainer").appendChild(el);
    setTimeout(() => el.remove(), 3500);
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const text = await res.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { detail: text };
    }
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }
    return data;
  }

  function currentCropSize() {
    return state.settings.crop_enabled ? Number(state.settings.crop_size) || 250 : 0;
  }

  function currentMediaSize() {
    if (state.mode === "video" && state.video) {
      return { width: state.video.width, height: state.video.height };
    }
    if (state.mode === "image" && state.image) {
      return { width: state.image.width, height: state.image.height };
    }
    return null;
  }

  function updateTopbarPills() {
    $("pillMode").textContent = state.mode === "video" ? "Video" : "Ảnh";
    $("pillDevice").textContent = state.settings.device_label || state.settings.device;
    const cs = currentCropSize();
    $("pillCrop").textContent = cs > 0 ? `Crop ${cs}×${cs}px` : "Full frame";
    const port = location.port || (location.protocol === "https:" ? "443" : "80");
    $("pillApi").textContent = `API :${port}`;
  }

  // ── Settings (auto-save to settings.json) ──────────────────────────────────
  async function loadSettings() {
    const data = await apiJson("/api/settings");
    state.settings = data;

    const sel = $("deviceSelect");
    sel.innerHTML = "";
    for (const dev of data.available_devices || []) {
      const opt = document.createElement("option");
      opt.value = dev.id;
      opt.textContent = dev.label;
      if (dev.id === data.device) opt.selected = true;
      sel.appendChild(opt);
    }
    $("deviceHint").textContent = `Đang dùng: ${data.device_label}`;
    $("strokeSlider").value = data.stroke_width;
    $("strokeVal").textContent = data.stroke_width;
    $("cropEnabledToggle").checked = Boolean(data.crop_enabled);
    $("cropSizeInput").value = data.crop_size;
    $("workersSlider").value = Math.min(80, Math.max(1, data.default_workers || 2));
    $("workersVal").textContent = $("workersSlider").value;

    syncCropVisibility();
    updateTopbarPills();
  }

  function syncCropVisibility() {
    const enabled = $("cropEnabledToggle").checked;
    $("cropSizeGroup").classList.toggle("hidden", !enabled);
    $("fullFrameHint").classList.toggle("hidden", enabled);
  }

  async function saveSettings(patch) {
    try {
      const data = await apiJson("/api/settings", {
        method: "POST",
        body: JSON.stringify(patch),
      });
      state.settings = data;
      $("deviceHint").textContent = `Đang dùng: ${data.device_label}`;
      updateTopbarPills();
    } catch (err) {
      toast(err.message, true);
    }
  }

  // ── Mode & Workspace Visibility ────────────────────────────────────────────
  function setMode(mode) {
    state.mode = mode;
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mode === mode);
    });
    $("videoSidebarSection").classList.toggle("hidden", mode !== "video");
    $("imageSidebarSection").classList.toggle("hidden", mode !== "image");
    $("videoResultCard").classList.add("hidden");
    $("imageResultCard").classList.add("hidden");
    $("progressCard").classList.add("hidden");
    state.activeMaskId = null;
    clearCanvasStrokes();
    renderWorkspace();
    updateTopbarPills();
  }

  function renderWorkspace() {
    const size = currentMediaSize();
    if (!size) {
      $("emptyState").classList.remove("hidden");
      $("workspace").classList.add("hidden");
      if (state.mode === "video") {
        $("emptyIcon").textContent = "🎬";
        $("emptyTitle").textContent = "Chưa chọn video";
        $("emptySub").innerHTML = "Bấm <b>Chọn file video…</b> hoặc dán đường dẫn ở thanh bên trái để bắt đầu.";
      } else {
        $("emptyIcon").textContent = "🖼️";
        $("emptyTitle").textContent = "Chưa có ảnh";
        $("emptySub").textContent = "Tải ảnh (PNG, JPG) từ thanh bên trái để bắt đầu tô vùng cần xóa.";
      }
      return;
    }

    $("emptyState").classList.add("hidden");
    $("workspace").classList.remove("hidden");
    $("videoToolbar").classList.toggle("hidden", state.mode !== "video");
    loadMasks(size.width, size.height);
  }

  // ── Video Loading & Frame Scrubber ─────────────────────────────────────────
  async function loadVideoFromPath(videoPath) {
    try {
      const info = await apiJson("/api/video/probe", {
        method: "POST",
        body: JSON.stringify({ video_path: videoPath }),
      });
      state.video = info;
      state.frameIdx = 0;
      state.activeMaskId = null;
      clearCanvasStrokes();

      $("pickedVideoName").textContent = info.name;
      $("pickedVideoPath").textContent = info.video_path;
      $("pickedVideoBadge").classList.remove("hidden");

      const maxFrame = Math.max(0, info.frame_count - 1);
      $("frameSlider").max = maxFrame;
      $("frameSlider").value = 0;
      $("frameNumberInput").max = maxFrame;
      $("frameNumberInput").value = 0;

      const sizeMb = (info.size_bytes / (1024 * 1024)).toFixed(1);
      $("videoStatStrip").innerHTML = [
        `📐 ${info.width}×${info.height}`,
        `🎞️ ${info.fps.toFixed(2)} fps`,
        `🖼️ ${info.frame_count} frame`,
        `⏱️ ~${info.duration_sec.toFixed(1)}s`,
        `💾 ${sizeMb} MB`,
      ]
        .map((t) => `<span class="media-stat-chip">${t}</span>`)
        .join("");

      $("videoResultCard").classList.add("hidden");
      renderWorkspace();
      await loadVideoFrame(0);
    } catch (err) {
      toast(`Không đọc được video: ${err.message}`, true);
    }
  }

  async function loadVideoFrame(idx) {
    if (!state.video) return;
    const maxFrame = Math.max(0, state.video.frame_count - 1);
    const clamped = Math.max(0, Math.min(maxFrame, Number(idx) || 0));
    state.frameIdx = clamped;
    $("frameSlider").value = clamped;
    $("frameNumberInput").value = clamped;

    const tSec = state.video.fps > 0 ? clamped / state.video.fps : 0;
    $("frameTimeLabel").textContent = `${tSec.toFixed(2)}s / ${state.video.duration_sec.toFixed(2)}s`;
    $("canvasCaption").textContent = `Tô vùng logo trên frame ${clamped} (${state.video.width}×${state.video.height})`;

    const url = `/api/video/frame?video_path=${encodeURIComponent(state.video.video_path)}&frame_idx=${clamped}&_=${Date.now()}`;
    setStageImage(url, state.video.width, state.video.height);
  }

  // ── Image Loading ──────────────────────────────────────────────────────────
  function handleImageFile(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        state.image = {
          name: file.name,
          dataUrl: reader.result,
          width: img.naturalWidth,
          height: img.naturalHeight,
        };
        state.activeMaskId = null;
        clearCanvasStrokes();
        $("pickedImageName").textContent = `${file.name} (${img.naturalWidth}×${img.naturalHeight})`;
        $("pickedImageBadge").classList.remove("hidden");
        $("imageResultCard").classList.add("hidden");
        $("canvasCaption").textContent = `Tô vùng cần xóa (${img.naturalWidth}×${img.naturalHeight})`;
        renderWorkspace();
        setStageImage(reader.result, img.naturalWidth, img.naturalHeight);
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  }

  // ── HTML5 Canvas Drawing ───────────────────────────────────────────────────
  function setStageImage(src, width, height) {
    const imgEl = $("stageImage");
    const canvas = $("drawCanvas");
    canvas.width = width;
    canvas.height = height;
    imgEl.src = src;
    redrawCanvas();
  }

  function redrawCanvas() {
    const canvas = $("drawCanvas");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#ff00ff";

    for (const stroke of state.strokes) {
      if (!stroke.points.length) continue;
      ctx.lineWidth = stroke.size;
      ctx.beginPath();
      ctx.moveTo(stroke.points[0].x, stroke.points[0].y);
      if (stroke.points.length === 1) {
        ctx.lineTo(stroke.points[0].x + 0.01, stroke.points[0].y);
      } else {
        for (let i = 1; i < stroke.points.length; i++) {
          ctx.lineTo(stroke.points[i].x, stroke.points[i].y);
        }
      }
      ctx.stroke();
    }
  }

  function clearCanvasStrokes() {
    state.strokes = [];
    state.currentStroke = null;
    const canvas = $("drawCanvas");
    if (canvas.width && canvas.height) {
      canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
    }
  }

  function canvasPointFromEvent(e) {
    const canvas = $("drawCanvas");
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  }

  function exportMaskDataUrl() {
    if (!state.strokes.length) return null;
    return $("drawCanvas").toDataURL("image/png");
  }

  // ── Masks ──────────────────────────────────────────────────────────────────
  async function loadMasks(width = null, height = null) {
    try {
      const qs = width && height ? `?width=${width}&height=${height}` : "";
      const items = await apiJson(`/api/masks${qs}`);
      state.masks = items;
      renderMaskGrid();
      return items;
    } catch (err) {
      toast(`Lỗi tải danh sách mask: ${err.message}`, true);
      return [];
    }
  }

  function renderMaskGrid() {
    const grid = $("maskGrid");
    grid.innerHTML = "";
    $("btnClearActiveMask").classList.toggle("hidden", !state.activeMaskId);

    if (!state.masks.length) {
      grid.innerHTML = `<div class="field-hint">Chưa có mask nào. Hãy tô lên ảnh rồi bấm "Lưu mask từ nét vẽ…".</div>`;
      return;
    }

    for (const m of state.masks) {
      const card = document.createElement("div");
      card.className = "mask-item";
      if (state.activeMaskId === m.id) card.classList.add("active");
      if (!m.compatible) card.classList.add("incompatible");

      card.innerHTML = `
        <div class="mask-thumb-box">
          <img src="${m.thumbnail}" alt="${m.name}" />
          <span class="mask-badge ${m.compatible ? "" : "bad"}">${m.compatible ? "Khớp" : "Khác cỡ"}</span>
          <button type="button" class="mask-trash-btn" title="Xóa mask" aria-label="Xóa mask">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <polyline points="3 6 5 6 21 6"></polyline>
              <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"></path>
              <path d="M10 11v6"></path>
              <path d="M14 11v6"></path>
              <path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"></path>
            </svg>
          </button>
        </div>
        <div class="mask-item-name" title="${m.name}">${m.name}</div>
        <div class="mask-item-size">${m.width}×${m.height}</div>
      `;

      card.querySelector(".mask-trash-btn").addEventListener("click", async (e) => {
        e.stopPropagation();
        try {
          await apiJson(`/api/masks/${encodeURIComponent(m.id)}`, { method: "DELETE" });
          if (state.activeMaskId === m.id) state.activeMaskId = null;
          const size = currentMediaSize();
          await loadMasks(size?.width, size?.height);
          toast(`Đã xóa mask "${m.name}"`);
        } catch (err) {
          toast(err.message, true);
        }
      });

      card.addEventListener("click", () => {
        if (!m.compatible) {
          toast(`Mask này (${m.width}×${m.height}) không khớp kích thước media hiện tại`, true);
          return;
        }
        state.activeMaskId = state.activeMaskId === m.id ? null : m.id;
        renderMaskGrid();
      });
      grid.appendChild(card);
    }
  }

  async function openManageMasksModal() {
    const size = currentMediaSize();
    const items = await loadMasks(size?.width, size?.height);
    const list = $("manageMasksList");
    list.innerHTML = "";

    if (!items.length) {
      list.innerHTML = `<div class="field-hint">Chưa có mask nào được lưu.</div>`;
    } else {
      for (const m of items) {
        const row = document.createElement("div");
        row.className = "manage-row";
        row.innerHTML = `
          <div class="manage-thumb"><img src="${m.thumbnail}" alt="${m.name}" /></div>
          <input type="text" value="${m.name}" class="rename-input" />
          <div class="field-hint">${m.width}×${m.height}</div>
          <div style="display:flex;gap:0.35rem;">
            <button type="button" class="btn btn-secondary btn-sm btn-rename">Lưu tên</button>
            <button type="button" class="btn btn-danger-outline btn-sm btn-del">Xóa</button>
          </div>
        `;
        const input = row.querySelector(".rename-input");
        row.querySelector(".btn-rename").addEventListener("click", async () => {
          try {
            await apiJson(`/api/masks/${encodeURIComponent(m.id)}`, {
              method: "PATCH",
              body: JSON.stringify({ name: input.value.trim() }),
            });
            toast("Đã đổi tên mask");
            openManageMasksModal();
          } catch (err) {
            toast(err.message, true);
          }
        });
        row.querySelector(".btn-del").addEventListener("click", async () => {
          try {
            await apiJson(`/api/masks/${encodeURIComponent(m.id)}`, { method: "DELETE" });
            if (state.activeMaskId === m.id) state.activeMaskId = null;
            toast("Đã xóa mask");
            openManageMasksModal();
          } catch (err) {
            toast(err.message, true);
          }
        });
        list.appendChild(row);
      }
    }
    $("manageMasksModal").classList.remove("hidden");
  }

  // ── Run Inpaint ────────────────────────────────────────────────────────────
  function setProgress(pct, text) {
    $("progressCard").classList.remove("hidden");
    const p = Math.max(0, Math.min(100, Math.round(pct * 100)));
    $("progressFill").style.width = `${p}%`;
    $("progressPct").textContent = `${p}%`;
    $("progressText").textContent = text;
  }

  async function runVideoInpaint() {
    if (!state.video) return toast("Hãy chọn video trước", true);
    const maskBase64 = state.activeMaskId ? null : exportMaskDataUrl();
    if (!state.activeMaskId && !maskBase64) {
      return toast("Hãy tô vùng logo hoặc chọn 1 mask template", true);
    }

    $("btnRunVideo").disabled = true;
    $("videoResultCard").classList.add("hidden");
    setProgress(0.02, "Đang gửi job xử lý video...");

    try {
      const resp = await apiJson("/api/video/inpaint", {
        method: "POST",
        body: JSON.stringify({
          video_path: state.video.video_path,
          mask_id: state.activeMaskId,
          mask_base64: maskBase64,
          max_workers: Number($("workersSlider").value) || 2,
          crop_size: currentCropSize(),
        }),
      });
      pollVideoTask(resp.task_id);
    } catch (err) {
      $("btnRunVideo").disabled = false;
      $("progressCard").classList.add("hidden");
      toast(err.message, true);
    }
  }

  function pollVideoTask(taskId) {
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      try {
        const task = await apiJson(`/v1/tasks/${taskId}`);
        setProgress(task.progress || 0, task.message || task.status);
        if (task.status === "success") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          $("btnRunVideo").disabled = false;
          const res = task.result;
          const fileUrl = `/api/files?path=${encodeURIComponent(res.output_path)}`;
          $("resultVideoPlayer").src = `${fileUrl}&_=${Date.now()}`;
          $("btnDownloadVideo").href = `${fileUrl}&download=true`;
          $("videoResultTitle").textContent = `Hoàn tất trong ${(task.elapsed_ms / 1000).toFixed(1)}s`;
          $("videoResultMeta").textContent = `Đã lưu: ${res.output_path} · ${res.audio_preserved ? "Giữ nguyên âm thanh" : "Không có âm thanh"}`;
          $("videoResultCard").classList.remove("hidden");
          toast("Xử lý video xong!");
        } else if (task.status === "failed") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          $("btnRunVideo").disabled = false;
          toast(`Lỗi xử lý video: ${task.error || "Unknown"}`, true);
        }
      } catch (err) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        $("btnRunVideo").disabled = false;
        toast(err.message, true);
      }
    }, 600);
  }

  async function runImageInpaint() {
    if (!state.image) return toast("Hãy tải ảnh lên trước", true);
    const maskBase64 = state.activeMaskId ? null : exportMaskDataUrl();
    if (!state.activeMaskId && !maskBase64) {
      return toast("Hãy tô vùng cần xóa hoặc chọn 1 mask template", true);
    }

    $("btnRunImage").disabled = true;
    $("imageResultCard").classList.add("hidden");
    setProgress(0.3, "AI đang xử lý ảnh...");

    try {
      const fmt = $("downloadFmt").value;
      const res = await apiJson("/api/image/inpaint", {
        method: "POST",
        body: JSON.stringify({
          image_base64: state.image.dataUrl,
          mask_id: state.activeMaskId,
          mask_base64: maskBase64,
          output_format: fmt,
          crop_size: currentCropSize(),
        }),
      });
      setProgress(1.0, `Hoàn tất (${(res.elapsed_ms / 1000).toFixed(1)}s)`);
      const outUrl = `data:${res.mime};base64,${res.image_base64}`;
      $("resultOriginalImg").src = state.image.dataUrl;
      $("resultOutputImg").src = outUrl;
      const baseName = state.image.name.replace(/\.[^.]+$/, "");
      $("btnDownloadImage").href = outUrl;
      $("btnDownloadImage").download = `${baseName}_clean.${fmt}`;
      $("imageResultTitle").textContent = `Kết quả (${res.width}×${res.height}) — ${(res.elapsed_ms / 1000).toFixed(1)}s`;
      $("imageResultCard").classList.remove("hidden");
      toast("Ảnh đã được xử lý xong!");
    } catch (err) {
      toast(err.message, true);
    } finally {
      $("btnRunImage").disabled = false;
    }
  }

  // ── API Modal ──────────────────────────────────────────────────────────────
  function openApiModal() {
    const base = location.origin;
    $("apiBaseUrlText").textContent = base;
    $("curlHealth").textContent =
      `curl ${base}/health\n` +
      `curl ${base}/v1/masks\n` +
      `curl ${base}/v1/masks/1920x1080/veo_hd`;
    $("curlVideo").textContent =
      `# 1) Gửi job xử lý video\n` +
      `curl -X POST ${base}/v1/inpaint/video \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"video_path":"/path/to/video.mp4","mask_id":"1920x1080/veo_hd","max_workers":2,"crop_size":${currentCropSize()}}'\n\n` +
      `# 2) Kiểm tra tiến trình\n` +
      `curl ${base}/v1/tasks/<TASK_ID>`;
    $("curlImage").textContent =
      `curl -X POST ${base}/v1/inpaint \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"image_base64":"<BASE64>","mask_id":"1920x1080/veo_hd","output_format":"png","crop_size":${currentCropSize()}}'`;
    $("apiModal").classList.remove("hidden");
  }

  // ── Event Wiring ───────────────────────────────────────────────────────────
  function bindEvents() {
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => setMode(btn.dataset.mode));
    });

    $("btnPickVideo").addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/pick-video", { method: "POST" });
        if (res.path) {
          await loadVideoFromPath(res.path);
        } else {
          toast("Đã hủy chọn file (hoặc hãy dán đường dẫn bên dưới)");
        }
      } catch (err) {
        toast(err.message, true);
      }
    });

    $("btnClearVideo").addEventListener("click", () => {
      state.video = null;
      $("pickedVideoBadge").classList.add("hidden");
      renderWorkspace();
    });

    $("btnLoadTypedVideo").addEventListener("click", () => {
      const val = $("typedVideoPath").value.trim();
      if (val) loadVideoFromPath(val);
    });

    $("workersSlider").addEventListener("input", (e) => {
      $("workersVal").textContent = e.target.value;
    });

    $("imageFileInput").addEventListener("change", (e) => {
      handleImageFile(e.target.files?.[0]);
    });

    // Auto-save settings
    $("deviceSelect").addEventListener("change", (e) => {
      saveSettings({ device: e.target.value });
    });
    $("strokeSlider").addEventListener("input", (e) => {
      $("strokeVal").textContent = e.target.value;
    });
    $("strokeSlider").addEventListener("change", (e) => {
      saveSettings({ stroke_width: Number(e.target.value) });
    });
    $("cropEnabledToggle").addEventListener("change", (e) => {
      syncCropVisibility();
      saveSettings({ crop_enabled: e.target.checked });
    });
    $("cropSizeInput").addEventListener("change", (e) => {
      const val = Math.max(64, Math.min(2048, Number(e.target.value) || 250));
      e.target.value = val;
      saveSettings({ crop_size: val });
    });

    // Frame scrubber
    $("btnPrevFrame").addEventListener("click", () => loadVideoFrame(state.frameIdx - 1));
    $("btnNextFrame").addEventListener("click", () => loadVideoFrame(state.frameIdx + 1));
    $("frameSlider").addEventListener("change", (e) => loadVideoFrame(e.target.value));
    $("frameNumberInput").addEventListener("change", (e) => loadVideoFrame(e.target.value));

    // Canvas drawing
    const canvas = $("drawCanvas");
    canvas.addEventListener("pointerdown", (e) => {
      if (!currentMediaSize()) return;
      canvas.setPointerCapture(e.pointerId);
      state.isDrawing = true;
      const pt = canvasPointFromEvent(e);
      state.currentStroke = {
        size: Number($("strokeSlider").value) || 30,
        points: [pt],
      };
      state.strokes.push(state.currentStroke);
      redrawCanvas();
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!state.isDrawing || !state.currentStroke) return;
      state.currentStroke.points.push(canvasPointFromEvent(e));
      redrawCanvas();
    });
    const endDraw = () => {
      state.isDrawing = false;
      state.currentStroke = null;
    };
    canvas.addEventListener("pointerup", endDraw);
    canvas.addEventListener("pointercancel", endDraw);

    $("btnUndoStroke").addEventListener("click", () => {
      state.strokes.pop();
      redrawCanvas();
    });
    $("btnClearCanvas").addEventListener("click", clearCanvasStrokes);
    $("btnClearActiveMask").addEventListener("click", () => {
      state.activeMaskId = null;
      renderMaskGrid();
    });

    // Save mask modal
    $("btnSaveMask").addEventListener("click", () => {
      if (!state.strokes.length) {
        return toast("Hãy tô vùng cần xóa trên ảnh/frame trước khi lưu mask", true);
      }
      $("newMaskNameInput").value = "";
      $("saveMaskModal").classList.remove("hidden");
      $("newMaskNameInput").focus();
    });
    $("btnConfirmSaveMask").addEventListener("click", async () => {
      const name = $("newMaskNameInput").value.trim();
      const size = currentMediaSize();
      const maskData = exportMaskDataUrl();
      if (!name) return toast("Hãy nhập tên mask", true);
      if (!size || !maskData) return;
      try {
        const created = await apiJson("/api/masks", {
          method: "POST",
          body: JSON.stringify({
            name,
            width: size.width,
            height: size.height,
            mask_base64: maskData,
          }),
        });
        $("saveMaskModal").classList.add("hidden");
        state.activeMaskId = created.id;
        await loadMasks(size.width, size.height);
        toast(`Đã lưu mask "${created.name}"`);
      } catch (err) {
        toast(err.message, true);
      }
    });

    // Run buttons
    $("btnRunVideo").addEventListener("click", runVideoInpaint);
    $("btnRunImage").addEventListener("click", runImageInpaint);

    // Modals
    $("btnOpenApiModal").addEventListener("click", openApiModal);
    $("btnManageMasks").addEventListener("click", openManageMasksModal);
    document.querySelectorAll("[data-close]").forEach((btn) => {
      btn.addEventListener("click", () => $(btn.dataset.close).classList.add("hidden"));
    });
    document.querySelectorAll(".modal-backdrop").forEach((backdrop) => {
      backdrop.addEventListener("click", (e) => {
        if (e.target === backdrop) backdrop.classList.add("hidden");
      });
    });
    document.querySelectorAll(".tab-btn").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((t) => t.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));
        tab.classList.add("active");
        $(tab.dataset.tab).classList.remove("hidden");
      });
    });

    // Shutdown
    $("btnShutdown").addEventListener("click", async () => {
      try {
        await apiJson("/api/shutdown", { method: "POST" });
        toast("Đang tắt chương trình...");
      } catch {
        toast("Đã gửi lệnh tắt");
      }
    });
  }

  // Boot
  bindEvents();
  loadSettings().catch((err) => toast(`Lỗi khởi tạo: ${err.message}`, true));
})();
