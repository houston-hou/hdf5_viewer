const $ = (selector) => document.querySelector(selector);

const datasetSelect = $("#datasetSelect");
const episodeSelect = $("#episodeSelect");
const episodeInput = $("#episodeInput");
const loadButton = $("#loadButton");
const prevEpisodeButton = $("#prevEpisodeButton");
const nextEpisodeButton = $("#nextEpisodeButton");
const datasetName = $("#datasetName");
const episodeCount = $("#episodeCount");
const fpsValue = $("#fpsValue");
const currentEpisodeLabel = $("#currentEpisodeLabel");
const statusMessage = $("#statusMessage");
const taskIndexLabel = $("#taskIndexLabel");
const taskText = $("#taskText");
const taskTags = $("#taskTags");
const episodeLengthLabel = $("#episodeLengthLabel");
const episodeMeta = $("#episodeMeta");
const togglePlaybackButton = $("#togglePlaybackButton");
const prevFrameButton = $("#prevFrameButton");
const nextFrameButton = $("#nextFrameButton");
const timelineRange = $("#timelineRange");
const currentTimeLabel = $("#currentTimeLabel");
const durationLabel = $("#durationLabel");
const displayFpsInput = $("#displayFpsInput");
const frameLabel = $("#frameLabel");
const rowLabel = $("#rowLabel");
const imageGrid = $("#imageGrid");
const cameraSummary = $("#cameraSummary");
const featureSelect = $("#featureSelect");
const featureMeta = $("#featureMeta");
const featureChart = $("#featureChart");
const valueList = $("#valueList");
const frameTaskLabel = $("#frameTaskLabel");
const rowSummary = $("#rowSummary");
const rowJson = $("#rowJson");
const segmentSummary = $("#segmentSummary");
const selectedSegmentBadge = $("#selectedSegmentBadge");
const selectionStartInput = $("#selectionStartInput");
const selectionEndInput = $("#selectionEndInput");
const useCurrentAsStartButton = $("#useCurrentAsStartButton");
const useCurrentAsEndButton = $("#useCurrentAsEndButton");
const selectCurrentSliceButton = $("#selectCurrentSliceButton");
const selectionHint = $("#selectionHint");
const segmentTaskIndexInput = $("#segmentTaskIndexInput");
const segmentPromptInput = $("#segmentPromptInput");
const applySegmentButton = $("#applySegmentButton");
const deleteSegmentButton = $("#deleteSegmentButton");
const undoButton = $("#undoButton");
const saveButton = $("#saveButton");
const deleteEpisodeButton = $("#deleteEpisodeButton");
const segmentCountLabel = $("#segmentCountLabel");
const segmentList = $("#segmentList");
const selectionTimeline = $("#selectionTimeline");
const selectionTimelineRange = $("#selectionTimelineRange");
const selectionBarLabel = $("#selectionBarLabel");

const palette = ["#0f766e", "#dc2626", "#2563eb", "#c2410c", "#7c3aed", "#65a30d", "#db2777", "#0891b2"];
const FRAME_BATCH_SIZE = 24;
const FRAME_BATCH_WIDTH = 256;
const FRAME_BATCH_QUALITY = 45;
const PRELOAD_AHEAD_ROWS = 48;
const STREAM_WIDTH = 384;
const STREAM_QUALITY = 42;
const SCRUB_FETCH_DELAY_MS = 80;

let catalog = [];
let currentDataset = null;
let currentInfo = null;
let currentEpisodes = [];
let currentTasks = new Map();
let currentSeries = null;
let currentEpisodeName = null;
let currentEpisodeEntry = null;
let currentFeatureKey = null;
let currentRowIndex = 0;
let displayFps = 30;
let playbackTimer = null;

let draftRows = [];
let draftFeatureData = {};
let draftHistory = [];
let hasUnsavedChanges = false;
let deleteWholeEpisodePending = false;

let selectionStartRow = null;
let selectionEndRow = null;
let timelineDragStart = null;
let frameBuffer = new Map();
let requestedFrameWindows = new Set();
let renderedImageKeys = [];
let prefetchInFlight = false;
let playbackStepBusy = false;
let streamingPlayback = false;
let seekRequestToken = 0;
let chartScrubbing = false;
let isSaving = false;
let pendingSeekTimer = null;

function setStatus(message, isError = false) {
  statusMessage.textContent = message;
  statusMessage.classList.toggle("error", Boolean(isError));
}

function syncBusyState() {
  const busy = isSaving;
  datasetSelect.disabled = busy;
  episodeSelect.disabled = busy;
  episodeInput.disabled = busy;
  loadButton.disabled = busy;
  prevEpisodeButton.disabled = busy;
  nextEpisodeButton.disabled = busy;
  timelineRange.disabled = busy;
  togglePlaybackButton.disabled = busy;
  prevFrameButton.disabled = busy;
  nextFrameButton.disabled = busy;
  displayFpsInput.disabled = busy;
}

function makeEpisodeFileName(index) {
  return `episode_${index}.hdf5`;
}

function getEpisodeIndex(fileName) {
  const match = fileName.match(/episode_(\d+)\.hdf5$/);
  return match ? Number(match[1]) : null;
}

function formatTime(seconds) {
  if (!Number.isFinite(seconds)) return "00:00.0";
  const minutes = Math.floor(seconds / 60);
  const remain = seconds - minutes * 60;
  return `${String(minutes).padStart(2, "0")}:${remain.toFixed(1).padStart(4, "0")}`;
}

function getDisplayFps() {
  return Math.max(Number(displayFps) || 30, 1);
}

function getRowFrameNumber(row, fallbackIndex = 0) {
  return Number.isFinite(Number(row?.frame_index)) ? Number(row.frame_index) : fallbackIndex;
}

function getLastFrameNumber() {
  if (!draftRows.length) return 0;
  return getRowFrameNumber(draftRows[draftRows.length - 1], draftRows.length - 1);
}

function getRowFrameExtent(rowIndex) {
  const safeIndex = Math.min(Math.max(rowIndex, 0), Math.max(draftRows.length - 1, 0));
  const start = getRowFrameNumber(draftRows[safeIndex], safeIndex);
  const nextRow = draftRows[safeIndex + 1];
  const nextStart = nextRow ? getRowFrameNumber(nextRow, safeIndex + 1) : start + 1;
  return { start, end: Math.max(nextStart, start + 1) };
}

function findNearestRowIndexByFrame(frameValue) {
  if (!draftRows.length) return 0;
  let low = 0;
  let high = draftRows.length - 1;
  while (low < high) {
    const mid = Math.floor((low + high + 1) / 2);
    const midFrame = getRowFrameNumber(draftRows[mid], mid);
    if (midFrame <= frameValue) low = mid;
    else high = mid - 1;
  }
  const nextIndex = Math.min(low + 1, draftRows.length - 1);
  const lowFrame = getRowFrameNumber(draftRows[low], low);
  const nextFrame = getRowFrameNumber(draftRows[nextIndex], nextIndex);
  return Math.abs(nextFrame - frameValue) < Math.abs(frameValue - lowFrame) ? nextIndex : low;
}

function frameToSeconds(frameNumber) {
  return frameNumber / getDisplayFps();
}

function formatValue(value) {
  return Number.isFinite(value) ? value.toFixed(4) : "-";
}

function sanitizeRowForJson(value) {
  if (value === null || value === undefined) return value;
  if (typeof value === "number" || typeof value === "string" || typeof value === "boolean") return value;
  if (ArrayBuffer.isView(value)) return Array.from(value);
  if (Array.isArray(value)) return value.map((item) => sanitizeRowForJson(item));
  if (typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, sanitizeRowForJson(item)]));
  }
  return String(value);
}

function toDisplayValue(value) {
  if (value === null || value === undefined) return "-";
  if (typeof value === "number") return Number.isFinite(value) ? value.toFixed(4) : String(value);
  if (typeof value === "string") return value;
  if (Array.isArray(value)) return `[${value.slice(0, 4).map((item) => toDisplayValue(item)).join(", ")}${value.length > 4 ? ", ..." : ""}]`;
  if (typeof value === "object") return JSON.stringify(sanitizeRowForJson(value));
  return String(value);
}

function fetchJson(url, options) {
  return fetch(url, options).then(async (response) => {
    const rawText = await response.text();
    if (!response.ok) {
      throw new Error(extractErrorMessage(rawText, `请求失败: ${response.status} ${response.statusText}`));
    }
    return rawText ? JSON.parse(rawText) : null;
  });
}

function extractErrorMessage(rawText, fallback) {
  if (!rawText) return fallback;
  try {
    const payload = JSON.parse(rawText);
    return payload.error || fallback;
  } catch {
    return rawText || fallback;
  }
}

function cloneRows(rows) {
  return rows.map((row) => ({ ...row }));
}

function cloneFeatureData(featureData) {
  return Object.fromEntries(
    Object.entries(featureData || {}).map(([key, values]) => [
      key,
      Array.isArray(values) ? values.map((item) => Array.isArray(item) ? [...item] : item) : [],
    ]),
  );
}

function pushHistory() {
  draftHistory.push({
    rows: cloneRows(draftRows),
    featureData: cloneFeatureData(draftFeatureData),
    selectionStartRow,
    selectionEndRow,
    deleteWholeEpisodePending,
  });
}

function getSelectionRange() {
  if (deleteWholeEpisodePending || !draftRows.length || selectionStartRow === null || selectionEndRow === null) return null;
  return {
    startRow: Math.max(0, Math.min(selectionStartRow, selectionEndRow)),
    endRow: Math.min(draftRows.length - 1, Math.max(selectionStartRow, selectionEndRow)),
  };
}

function getTaskPrompt(taskIndex) {
  return currentTasks.get(Number(taskIndex)) || `task_index: ${taskIndex}`;
}

function buildSegments() {
  if (!draftRows.length) return [];
  const segments = [];
  let startRow = 0;
  let currentTaskIndex = Number(draftRows[0].task_index);
  for (let index = 1; index <= draftRows.length; index += 1) {
    const changed = !draftRows[index] || Number(draftRows[index].task_index) !== currentTaskIndex;
    if (!changed) continue;
    segments.push({
      startRow,
      endRow: index - 1,
      task_index: currentTaskIndex,
      prompt: getTaskPrompt(currentTaskIndex),
    });
    startRow = index;
    currentTaskIndex = Number(draftRows[index]?.task_index);
  }
  return segments;
}

function getCurrentRow() {
  return draftRows[currentRowIndex] || null;
}

function getCurrentFeatureSeries() {
  return currentFeatureKey ? draftFeatureData[currentFeatureKey] || null : null;
}

function getCurrentSegment() {
  return buildSegments().find((segment) => currentRowIndex >= segment.startRow && currentRowIndex <= segment.endRow) || null;
}

function getImageFeatureKeys() {
  return currentInfo?.imageKeys || [];
}

function getPrimaryImageKeys() {
  return getImageFeatureKeys();
}

function getNumericFeatures() {
  if (!currentInfo?.features) return [];
  return Object.entries(currentInfo.features)
    .filter(([, feature]) => String(feature?.dtype || "").toLowerCase() !== "image")
    .map(([key]) => ({ key, label: key }));
}

function renderDatasetOptions() {
  datasetSelect.innerHTML = "";
  catalog.forEach((dataset) => {
    const option = document.createElement("option");
    option.value = dataset.id;
    option.textContent = dataset.label;
    datasetSelect.appendChild(option);
  });
}

function renderEpisodeOptions() {
  episodeSelect.innerHTML = "";
  currentEpisodes.forEach((episode) => {
    const option = document.createElement("option");
    option.value = episode;
    option.textContent = episode.replace(".hdf5", "");
    episodeSelect.appendChild(option);
  });
}

function renderMetaGrid(element, items) {
  element.innerHTML = "";
  items.forEach((item) => {
    const div = document.createElement("div");
    div.className = "meta-item";
    div.innerHTML = `<span>${item.label}</span><strong>${item.value}</strong>`;
    element.appendChild(div);
  });
}

function renderTaskOptions() {
  segmentTaskIndexInput.innerHTML = "";
  [...currentTasks.entries()].sort((a, b) => a[0] - b[0]).forEach(([taskIndex, task]) => {
    const option = document.createElement("option");
    option.value = String(taskIndex);
    option.textContent = `${taskIndex} | ${task}`;
    segmentTaskIndexInput.appendChild(option);
  });
}

function updateTaskPreview() {
  segmentPromptInput.textContent = getTaskPrompt(Number(segmentTaskIndexInput.value));
}

function renderFeatureOptions() {
  const features = getNumericFeatures();
  featureSelect.innerHTML = "";
  if (features.length === 0) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "无数值字段";
    featureSelect.appendChild(option);
    currentFeatureKey = null;
    featureSelect.disabled = true;
    return;
  }
  featureSelect.disabled = false;
  features.forEach((feature) => {
    const option = document.createElement("option");
    option.value = feature.key;
    option.textContent = feature.label;
    featureSelect.appendChild(option);
  });
  currentFeatureKey = features.find((item) => item.key === currentFeatureKey)?.key || features[0].key;
  featureSelect.value = currentFeatureKey;
}

function renderTaskMeta() {
  const currentSegment = getCurrentSegment();
  const segments = buildSegments();
  taskText.textContent = deleteWholeEpisodePending
    ? "该 episode 已标记为删除，保存后会从数据集中移除。"
    : currentSegment?.prompt || currentEpisodeEntry?.tasks?.[0] || "未提供任务描述";
  taskIndexLabel.textContent = currentSegment ? `task_index ${currentSegment.task_index}` : `episode ${currentEpisodeEntry?.episode_index ?? "-"}`;
  taskTags.innerHTML = "";
  [...new Set(segments.map((segment) => segment.prompt))].forEach((task) => {
    const item = document.createElement("span");
    item.className = "tag";
    item.textContent = task;
    taskTags.appendChild(item);
  });
  episodeLengthLabel.textContent = `${draftRows.length} 帧`;
  renderMetaGrid(episodeMeta, [
    { label: "源文件", value: currentEpisodeName || "-" },
    { label: "任务切片数", value: String(segments.length) },
    { label: "图像路数", value: String(getImageFeatureKeys().length) },
    { label: "数值字段", value: String(getNumericFeatures().length) },
    { label: "原始长度", value: String(currentSeries?.rowCount ?? "-") },
    { label: "当前草稿长度", value: String(draftRows.length) },
  ]);
}

function stopPlayback() {
  if (playbackTimer) {
    window.clearInterval(playbackTimer);
    playbackTimer = null;
  }
  streamingPlayback = false;
  togglePlaybackButton.textContent = "播放";
  stopStreamingImages();
}

function updateTimeLabels() {
  if (!draftRows.length) {
    currentTimeLabel.textContent = "00:00.0";
    durationLabel.textContent = "00:00.0";
    return;
  }
  const currentFrame = getRowFrameNumber(draftRows[currentRowIndex], currentRowIndex);
  const lastFrame = getRowFrameNumber(draftRows[draftRows.length - 1], draftRows.length - 1);
  currentTimeLabel.textContent = formatTime(frameToSeconds(currentFrame));
  durationLabel.textContent = formatTime(frameToSeconds(lastFrame));
}

function getSeriesStats(series) {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  series.forEach((row) => row.forEach((value) => {
    if (Number.isFinite(value)) {
      min = Math.min(min, value);
      max = Math.max(max, value);
    }
  }));
  if (!Number.isFinite(min) || !Number.isFinite(max)) return { min: -1, max: 1 };
  if (min === max) {
    const padding = Math.abs(min || 1) * 0.1;
    return { min: min - padding, max: max + padding };
  }
  const padding = (max - min) * 0.08;
  return { min: min - padding, max: max + padding };
}

function clearChart(message) {
  const ctx = featureChart.getContext("2d");
  const ratio = window.devicePixelRatio || 1;
  const width = Math.max(featureChart.clientWidth || 300, 300);
  const height = Math.max(featureChart.clientHeight || 260, 260);
  featureChart.width = Math.round(width * ratio);
  featureChart.height = Math.round(height * ratio);
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#64748b";
  ctx.font = "14px Segoe UI";
  ctx.fillText(message, 18, height / 2);
}

function renderValueList(series) {
  valueList.innerHTML = "";
  if (!series?.length) return;
  (series[currentRowIndex] || []).forEach((value, index) => {
    const chip = document.createElement("div");
    chip.className = "value-chip";
    chip.innerHTML = `<span class="value-dot" style="background:${palette[index % palette.length]}"></span><strong>dim_${index}</strong><span>${formatValue(Number(value))}</span>`;
    valueList.appendChild(chip);
  });
}

function drawChart() {
  const series = getCurrentFeatureSeries();
  if (!draftRows.length || !series?.length) {
    featureMeta.textContent = "等待 HDF5 数据";
    valueList.innerHTML = "";
    clearChart("等待数据");
    return;
  }
  const ctx = featureChart.getContext("2d");
  const ratio = window.devicePixelRatio || 1;
  const width = Math.max(featureChart.clientWidth || 300, 300);
  const height = Math.max(featureChart.clientHeight || 260, 260);
  const padding = { top: 16, right: 18, bottom: 28, left: 54 };
  const plotWidth = Math.max(width - padding.left - padding.right, 1);
  const plotHeight = Math.max(height - padding.top - padding.bottom, 1);
  const { min, max } = getSeriesStats(series);
  const maxFrame = Math.max(getLastFrameNumber(), 1);
  const xToCanvas = (frameNumber) => padding.left + (Math.min(Math.max(frameNumber, 0), maxFrame) / maxFrame) * plotWidth;
  const yToCanvas = (value) => padding.top + ((max - value) / (max - min || 1)) * plotHeight;

  featureChart.width = Math.round(width * ratio);
  featureChart.height = Math.round(height * ratio);
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#fffaf2";
  ctx.fillRect(0, 0, width, height);

  const selection = getSelectionRange();
  if (selection) {
    const startFrame = getRowFrameExtent(selection.startRow).start;
    const endFrame = getRowFrameExtent(selection.endRow).end;
    ctx.fillStyle = "rgba(15, 118, 110, 0.12)";
    ctx.fillRect(xToCanvas(startFrame), padding.top, Math.max(xToCanvas(endFrame) - xToCanvas(startFrame), 2), plotHeight);
  }

  const currentSegment = getCurrentSegment();
  if (currentSegment) {
    const startFrame = getRowFrameExtent(currentSegment.startRow).start;
    const endFrame = getRowFrameExtent(currentSegment.endRow).end;
    ctx.fillStyle = "rgba(180, 83, 9, 0.10)";
    ctx.fillRect(xToCanvas(startFrame), padding.top, Math.max(xToCanvas(endFrame) - xToCanvas(startFrame), 2), plotHeight);
  }

  const dims = series[0]?.length || 0;
  for (let dim = 0; dim < dims; dim += 1) {
    ctx.beginPath();
    ctx.strokeStyle = palette[dim % palette.length];
    ctx.lineWidth = 1.7;
    series.forEach((row, rowIndex) => {
      const x = xToCanvas(getRowFrameNumber(draftRows[rowIndex], rowIndex));
      const y = yToCanvas(Number(row[dim]));
      if (rowIndex === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  const currentX = xToCanvas(getRowFrameNumber(draftRows[currentRowIndex], currentRowIndex));
  ctx.beginPath();
  ctx.strokeStyle = "#111827";
  ctx.lineWidth = 1.1;
  ctx.moveTo(currentX, padding.top);
  ctx.lineTo(currentX, height - padding.bottom);
  ctx.stroke();

  featureMeta.textContent = currentFeatureKey;
  renderValueList(series);
}

function renderRowDetails() {
  const row = getCurrentRow();
  const segment = getCurrentSegment();
  if (!row) {
    rowSummary.innerHTML = "";
    rowJson.textContent = "等待加载";
    return;
  }
  frameTaskLabel.textContent = segment?.prompt || `task_index: ${row.task_index ?? "-"}`;
  frameLabel.textContent = `frame ${getRowFrameNumber(row, currentRowIndex)}`;
  rowLabel.textContent = `row ${currentRowIndex + 1} / ${draftRows.length}`;
  renderMetaGrid(rowSummary, [
    { label: "timestamp", value: toDisplayValue(row.timestamp) },
    { label: "frame_index", value: toDisplayValue(row.frame_index) },
    { label: "episode_index", value: toDisplayValue(row.episode_index) },
    { label: "task_index", value: toDisplayValue(row.task_index) },
    { label: "原始 row", value: toDisplayValue(row.originalRow) },
    { label: "当前切片", value: segment ? `${segment.startRow}-${segment.endRow}` : "-" },
  ]);
  rowJson.textContent = JSON.stringify(sanitizeRowForJson(row), null, 2);
}

function renderImagePlaceholders(imageKeys) {
  const sameKeys = renderedImageKeys.length === imageKeys.length && renderedImageKeys.every((key, index) => key === imageKeys[index]);
  if (sameKeys && imageGrid.children.length === imageKeys.length) return;
  imageGrid.innerHTML = "";
  renderedImageKeys = [...imageKeys];
  if (imageKeys.length === 0) {
    cameraSummary.textContent = "当前数据集没有 image 字段";
    const placeholder = document.createElement("div");
    placeholder.className = "image-card";
    placeholder.innerHTML = `<div class="image-placeholder">没有可显示的图像列</div>`;
    imageGrid.appendChild(placeholder);
    return;
  }
  cameraSummary.textContent = `${imageKeys.length}/${getImageFeatureKeys().length} 路相机`;
  imageKeys.forEach((key) => {
    const card = document.createElement("div");
    card.className = "image-card";
    card.dataset.key = key;
    card.innerHTML = `<div class="image-head"><strong>${key.split(".").pop()}</strong><code>${key}</code></div><div class="image-placeholder">加载中</div>`;
    imageGrid.appendChild(card);
  });
}

function bufferKey(rowIndex, imageKey) {
  return `${rowIndex}:${imageKey}`;
}

async function fetchFrameWindow(start) {
  if (!currentDataset || !currentEpisodeName || !draftRows.length) return;
  const safeStart = Math.max(0, Math.min(start, Math.max(draftRows.length - 1, 0)));
  const cacheKey = `${currentEpisodeName}:${safeStart}`;
  if (requestedFrameWindows.has(cacheKey)) return;
  requestedFrameWindows.add(cacheKey);
  try {
    prefetchInFlight = true;
    const payload = await fetchJson(`/api/datasets/${encodeURIComponent(currentDataset.id)}/episode/${encodeURIComponent(currentEpisodeName)}/frames?start=${safeStart}&count=${FRAME_BATCH_SIZE}&width=${FRAME_BATCH_WIDTH}&quality=${FRAME_BATCH_QUALITY}`);
    (payload.frames || []).forEach((frame) => {
      Object.entries(frame.images || {}).forEach(([imageKey, image]) => {
        frameBuffer.set(bufferKey(frame.rowIndex, imageKey), image.src);
      });
    });
    if (safeStart <= currentRowIndex && currentRowIndex < safeStart + FRAME_BATCH_SIZE) {
      renderCurrentImages();
    }
  } catch (error) {
    cameraSummary.textContent = error.message;
  } finally {
    prefetchInFlight = false;
  }
}

function primeFrameBuffer(centerIndex) {
  fetchFrameWindow(Math.max(centerIndex - 2, 0));
  fetchFrameWindow(centerIndex + Math.floor(FRAME_BATCH_SIZE / 2));
  fetchFrameWindow(centerIndex + PRELOAD_AHEAD_ROWS);
}

function isFrameReady(rowIndex) {
  const imageKeys = getPrimaryImageKeys();
  if (!imageKeys.length) return true;
  return imageKeys.every((key) => frameBuffer.has(bufferKey(rowIndex, key)));
}

async function ensureFrameReady(rowIndex) {
  if (isFrameReady(rowIndex)) return true;
  await Promise.all([
    fetchFrameWindow(Math.max(rowIndex - 2, 0)),
    fetchFrameWindow(rowIndex),
    fetchFrameWindow(rowIndex + Math.floor(FRAME_BATCH_SIZE / 2)),
  ]);
  return isFrameReady(rowIndex);
}

function renderCurrentImages() {
  if (streamingPlayback) return;
  const imageKeys = getPrimaryImageKeys();
  renderImagePlaceholders(imageKeys);
  if (!imageKeys.length || !draftRows.length) return;
  let readyCount = 0;
  imageKeys.forEach((key) => {
    const card = imageGrid.querySelector(`[data-key="${CSS.escape(key)}"]`);
    if (!card) return;
    const src = frameBuffer.get(bufferKey(currentRowIndex, key)) || null;
    if (src) {
      readyCount += 1;
      const currentImg = card.querySelector("img");
      if (currentImg) {
        if (currentImg.src !== src) currentImg.src = src;
      } else {
        card.innerHTML = `<div class="image-head"><strong>${key.split(".").pop()}</strong><code>${key}</code></div><img alt="${key}" src="${src}">`;
      }
    } else if (!card.querySelector("img")) {
      card.innerHTML = `<div class="image-head"><strong>${key.split(".").pop()}</strong><code>${key}</code></div><div class="image-placeholder">正在预取该帧图像</div>`;
    }
  });
  cameraSummary.textContent = `${imageKeys.length}/${getImageFeatureKeys().length} 路相机 | ${readyCount}/${imageKeys.length} 已就绪${prefetchInFlight ? " | 预取中" : ""}`;
}

function stopStreamingImages() {
  imageGrid.querySelectorAll("img").forEach((img) => {
    if (img.dataset.stream === "true") {
      img.removeAttribute("src");
      delete img.dataset.stream;
    }
  });
}

function startStreamingImages() {
  if (!currentDataset || !currentEpisodeName) return;
  const imageKeys = getPrimaryImageKeys();
  renderImagePlaceholders(imageKeys);
  imageKeys.forEach((key) => {
    const card = imageGrid.querySelector(`[data-key="${CSS.escape(key)}"]`);
    if (!card) return;
    const src = `/api/datasets/${encodeURIComponent(currentDataset.id)}/episode/${encodeURIComponent(currentEpisodeName)}/stream?imageKey=${encodeURIComponent(key)}&start=${currentRowIndex}&fps=${getDisplayFps()}&width=${STREAM_WIDTH}&quality=${STREAM_QUALITY}&t=${Date.now()}`;
    const currentImg = card.querySelector("img");
    if (currentImg) {
      currentImg.src = src;
      currentImg.dataset.stream = "true";
    } else {
      card.innerHTML = `<div class="image-head"><strong>${key.split(".").pop()}</strong><code>${key}</code></div><img alt="${key}" src="${src}" data-stream="true">`;
    }
  });
  cameraSummary.textContent = `${imageKeys.length}/${getImageFeatureKeys().length} 路相机 | 流式播放中`;
}

function updateSelectionVisuals() {
  if (!draftRows.length) {
    selectionTimelineRange.style.left = "0%";
    selectionTimelineRange.style.width = "0%";
    selectionBarLabel.textContent = "未选择";
    return;
  }
  const selection = getSelectionRange();
  if (!selection) {
    selectionTimelineRange.style.left = "0%";
    selectionTimelineRange.style.width = "0%";
    selectionBarLabel.textContent = "未选择";
    return;
  }
  const maxFrame = Math.max(getLastFrameNumber(), 1);
  const startFrame = getRowFrameExtent(selection.startRow).start;
  const endFrame = getRowFrameExtent(selection.endRow).end;
  const left = (startFrame / maxFrame) * 100;
  const width = ((endFrame - startFrame) / maxFrame) * 100;
  selectionTimelineRange.style.left = `${left}%`;
  selectionTimelineRange.style.width = `${Math.max(width, 0.5)}%`;
  selectionBarLabel.textContent = `row ${selection.startRow}-${selection.endRow}`;
}

function updateTimelineUi() {
  const lastFrame = getLastFrameNumber();
  timelineRange.max = String(Math.max(lastFrame, 0));
  timelineRange.value = String(getRowFrameNumber(draftRows[currentRowIndex], currentRowIndex));
  updateTimeLabels();
  durationLabel.textContent = draftRows.length ? `${durationLabel.textContent} | frame ${lastFrame} | rows ${draftRows.length}` : "00:00.0";
  updateSelectionVisuals();
}

function renderEditorState() {
  const selection = getSelectionRange();
  const editingDisabled = !draftRows.length || deleteWholeEpisodePending;
  [selectionStartInput, selectionEndInput, segmentTaskIndexInput, useCurrentAsStartButton, useCurrentAsEndButton, selectCurrentSliceButton, applySegmentButton, deleteSegmentButton]
    .forEach((element) => { element.disabled = editingDisabled; });
  undoButton.disabled = draftHistory.length === 0;
  saveButton.disabled = !hasUnsavedChanges;
  deleteEpisodeButton.disabled = !draftRows.length && !deleteWholeEpisodePending;

  if (deleteWholeEpisodePending) {
    selectedSegmentBadge.textContent = "整条数据待删除";
    selectionHint.textContent = "该 episode 已标记删除，点击保存后会真正写入数据集。";
  } else if (selection) {
    selectedSegmentBadge.textContent = `row ${selection.startRow}-${selection.endRow}`;
    selectionHint.textContent = `当前选择 row ${selection.startRow}-${selection.endRow}，共 ${selection.endRow - selection.startRow + 1} 帧`;
    selectionStartInput.value = String(selection.startRow);
    selectionEndInput.value = String(selection.endRow);
  } else {
    selectedSegmentBadge.textContent = "未选择区间";
    selectionHint.textContent = editingDisabled ? "当前不可编辑" : "row 区间未选择";
    selectionStartInput.value = "";
    selectionEndInput.value = "";
  }

  const segments = buildSegments();
  const draftState = hasUnsavedChanges ? "有未保存修改" : "当前没有未保存修改";
  segmentSummary.textContent = deleteWholeEpisodePending
    ? `${draftState} | 保存后将删除整条 episode`
    : `${draftState} | 当前 episode 共 ${segments.length} 个任务切片`;
  updateTaskPreview();
  updateSelectionVisuals();
}

function renderSegmentList() {
  const segments = buildSegments();
  segmentList.innerHTML = "";
  segmentCountLabel.textContent = String(segments.length);
  if (!segments.length) {
    const placeholder = document.createElement("div");
    placeholder.className = "segment-item";
    placeholder.textContent = deleteWholeEpisodePending ? "该 episode 已标记删除" : "当前 episode 没有切片";
    segmentList.appendChild(placeholder);
    return;
  }
  const selection = getSelectionRange();
  segments.forEach((segment) => {
    const card = document.createElement("div");
    const active = selection && selection.startRow === segment.startRow && selection.endRow === segment.endRow;
    card.className = `segment-item${active ? " active" : ""}`;
    card.innerHTML = `<div class="segment-item-head"><span class="segment-range">row ${segment.startRow}-${segment.endRow}</span><span class="segment-pill">task_index ${segment.task_index}</span></div><p>${segment.prompt}</p><div class="segment-item-meta"><span class="segment-pill">${segment.endRow - segment.startRow + 1} 帧</span></div>`;
    card.addEventListener("click", () => {
      selectionStartRow = segment.startRow;
      selectionEndRow = segment.endRow;
      renderEditorState();
      renderSegmentList();
      drawChart();
    });
    segmentList.appendChild(card);
  });
}

function refreshStaticViews() {
  renderTaskMeta();
  renderEditorState();
  renderSegmentList();
  updateTimelineUi();
  drawChart();
  renderRowDetails();
}

function refreshFrameView() {
  refreshStaticViews();
  if (streamingPlayback) {
    startStreamingImages();
  } else {
    renderCurrentImages();
    primeFrameBuffer(currentRowIndex);
  }
}

function setCurrentRow(index) {
  if (!draftRows.length) return;
  currentRowIndex = Math.min(Math.max(index, 0), draftRows.length - 1);
  refreshFrameView();
}

function clearPendingSeek() {
  if (pendingSeekTimer !== null) {
    window.clearTimeout(pendingSeekTimer);
    pendingSeekTimer = null;
  }
}

async function seekToRow(index) {
  if (!draftRows.length) return;
  clearPendingSeek();
  const token = ++seekRequestToken;
  currentRowIndex = Math.min(Math.max(index, 0), draftRows.length - 1);
  refreshStaticViews();
  if (streamingPlayback) {
    stopStreamingImages();
    startStreamingImages();
    return;
  }
  const ready = await ensureFrameReady(currentRowIndex);
  if (token !== seekRequestToken) return;
  if (ready) {
    renderCurrentImages();
    primeFrameBuffer(currentRowIndex);
  }
}

function previewRow(index) {
  if (!draftRows.length) return;
  currentRowIndex = Math.min(Math.max(index, 0), draftRows.length - 1);
  refreshStaticViews();
  if (streamingPlayback) {
    stopStreamingImages();
    startStreamingImages();
    return;
  }
  renderCurrentImages();
}

function scheduleSeekToRow(index, options = {}) {
  const { immediate = false } = options;
  previewRow(index);
  clearPendingSeek();
  if (immediate) {
    void seekToRow(index);
    return;
  }
  const targetIndex = Math.min(Math.max(index, 0), draftRows.length - 1);
  pendingSeekTimer = window.setTimeout(() => {
    pendingSeekTimer = null;
    void seekToRow(targetIndex);
  }, SCRUB_FETCH_DELAY_MS);
}

function stepFrame(offset) {
  if (!draftRows.length) return;
  seekToRow(Math.min(Math.max(currentRowIndex + offset, 0), draftRows.length - 1));
}

function getRowIndexFromChart(clientX) {
  if (!draftRows.length) return 0;
  const rect = featureChart.getBoundingClientRect();
  const ratio = rect.width > 0 ? (clientX - rect.left) / rect.width : 0;
  const targetFrame = Math.min(Math.max(ratio, 0), 1) * Math.max(getLastFrameNumber(), 1);
  return findNearestRowIndexByFrame(targetFrame);
}

function getRowIndexFromSelectionTimeline(clientX) {
  if (!draftRows.length) return 0;
  const rect = selectionTimeline.getBoundingClientRect();
  const ratio = rect.width > 0 ? (clientX - rect.left) / rect.width : 0;
  const targetFrame = Math.min(Math.max(ratio, 0), 1) * Math.max(getLastFrameNumber(), 1);
  return findNearestRowIndexByFrame(targetFrame);
}

function getRowIndexFromTimelineValue(rawValue) {
  const frameValue = Number(rawValue);
  if (!Number.isFinite(frameValue)) return 0;
  return findNearestRowIndexByFrame(frameValue);
}

function startTimelineSelection(clientX) {
  timelineDragStart = getRowIndexFromSelectionTimeline(clientX);
  selectionStartRow = timelineDragStart;
  selectionEndRow = timelineDragStart;
  renderEditorState();
  renderSegmentList();
  drawChart();
}

function moveTimelineSelection(clientX) {
  if (timelineDragStart === null) return;
  selectionStartRow = timelineDragStart;
  selectionEndRow = getRowIndexFromSelectionTimeline(clientX);
  renderEditorState();
  renderSegmentList();
  drawChart();
}

function stopTimelineSelection() {
  timelineDragStart = null;
}

async function loadEpisodes(dataset) {
  const payload = await fetchJson(`/api/datasets/${encodeURIComponent(dataset.id)}/episodes`);
  return payload.episodes || [];
}

function applyDatasetState(dataset, meta, episodeEntries) {
  currentInfo = meta;
  currentTasks = new Map((currentInfo.tasks || []).map((task) => [Number(task.task_index), task.task]));
  dataset.episodeEntries = episodeEntries;
  currentEpisodes = dataset.episodeEntries.map((item) => makeEpisodeFileName(item.episode_index));
  episodeCount.textContent = String(currentEpisodes.length);
  displayFps = Number(currentInfo.displayFps) || 30;
  displayFpsInput.value = String(displayFps);
  fpsValue.textContent = `${displayFps} 显示 FPS / ${currentInfo.totalFrames || "-"} 帧`;
  renderEpisodeOptions();
  renderTaskOptions();
  renderFeatureOptions();
}

async function refreshDatasetState(datasetId, options = {}) {
  const { preserveEpisodeName = currentEpisodeName } = options;
  const dataset = catalog.find((item) => item.id === datasetId);
  if (!dataset) return;
  const [meta, episodeEntries] = await Promise.all([
    fetchJson(`/api/datasets/${encodeURIComponent(dataset.id)}/meta`),
    loadEpisodes(dataset),
  ]);
  applyDatasetState(dataset, meta, episodeEntries);
  if (preserveEpisodeName && currentEpisodes.includes(preserveEpisodeName)) {
    episodeSelect.value = preserveEpisodeName;
  }
}

function removeEpisodeFromCurrentList(episodeName) {
  const episodeIndex = getEpisodeIndex(episodeName);
  currentEpisodes = currentEpisodes.filter((item) => item !== episodeName);
  if (currentDataset) {
    currentDataset.episodeEntries = (currentDataset.episodeEntries || []).filter((item) => item.episode_index !== episodeIndex);
  }
  episodeCount.textContent = String(currentEpisodes.length);
  renderEpisodeOptions();
}

async function loadEpisodeSeries(dataset, episodeName) {
  const payload = await fetchJson(`/api/datasets/${encodeURIComponent(dataset.id)}/episode/${encodeURIComponent(episodeName)}/series`);
  return {
    rows: (payload.rowMeta || []).map((row, index) => ({ ...row, originalRow: index })),
    rowCount: Number(payload.rowCount) || 0,
    featureData: payload.featureData || {},
  };
}

function resetDraftFromSeries(series) {
  draftRows = cloneRows(series.rows);
  draftFeatureData = cloneFeatureData(series.featureData);
  draftHistory = [];
  hasUnsavedChanges = false;
  deleteWholeEpisodePending = false;
  frameBuffer = new Map();
  requestedFrameWindows = new Set();
  clearPendingSeek();
}

async function loadEpisode(episodeName, options = {}) {
  const { force = false } = options;
  if (!currentDataset) return;
  if (isSaving && !force) {
    setStatus("正在保存，暂时不能切换数据", true);
    return;
  }
  stopPlayback();
  currentEpisodeName = episodeName;
  currentEpisodeLabel.textContent = `${currentDataset.label} / ${episodeName.replace(".hdf5", "")}`;
  episodeSelect.value = episodeName;
  episodeInput.value = getEpisodeIndex(episodeName) ?? "";
  currentEpisodeEntry = currentDataset.episodeEntries.find((item) => item.episode_index === (getEpisodeIndex(episodeName) ?? 0)) || null;
  setStatus(`正在加载 ${episodeName}`);
  try {
    currentSeries = await loadEpisodeSeries(currentDataset, episodeName);
    resetDraftFromSeries(currentSeries);
    currentRowIndex = 0;
    const segment = buildSegments()[0] || null;
    selectionStartRow = segment?.startRow ?? 0;
    selectionEndRow = segment?.endRow ?? 0;
    await ensureFrameReady(0);
    refreshFrameView();
    setStatus(`已加载 ${episodeName} | rows ${draftRows.length}`);
  } catch (error) {
    currentSeries = null;
    draftRows = [];
    draftFeatureData = {};
    setStatus(error.message, true);
    clearChart("加载失败");
  }
}

async function changeDataset(datasetId, options = {}) {
  const { force = false } = options;
  if (isSaving && !force) {
    setStatus("正在保存，暂时不能切换数据集", true);
    return;
  }
  const dataset = catalog.find((item) => item.id === datasetId);
  if (!dataset) return;
  stopPlayback();
  currentDataset = dataset;
  datasetSelect.value = dataset.id;
  datasetName.textContent = dataset.label;
  setStatus(`正在读取 ${dataset.label} 元数据`);
  try {
    const [meta, episodeEntries] = await Promise.all([
      fetchJson(`/api/datasets/${encodeURIComponent(dataset.id)}/meta`),
      loadEpisodes(dataset),
    ]);
    applyDatasetState(dataset, meta, episodeEntries);
    if (currentEpisodes.length > 0) {
      await loadEpisode(currentEpisodes[0], { force });
    } else {
      setStatus("当前数据集没有 episode", true);
    }
  } catch (error) {
    setStatus(error.message, true);
  }
}

async function loadCatalog() {
  const payload = await fetchJson("/api/datasets");
  catalog = (payload.datasets || []).map((dataset) => ({
    ...dataset,
    id: dataset.id || dataset.name,
    label: dataset.label || dataset.name,
  }));
  if (catalog.length === 0) {
    throw new Error("datasets.json 中没有可用 HDF5 数据集");
  }
  renderDatasetOptions();
  await changeDataset(catalog[0].id);
}

function jumpToEpisodeFromInput() {
  if (isSaving) {
    setStatus("正在保存，暂时不能切换数据", true);
    return;
  }
  const value = Number(episodeInput.value);
  if (!Number.isInteger(value) || value < 0) {
    setStatus("请输入合法的 episode 编号", true);
    return;
  }
  const fileName = makeEpisodeFileName(value);
  if (!currentEpisodes.includes(fileName)) {
    setStatus(`未找到 ${fileName}`, true);
    return;
  }
  loadEpisode(fileName);
}

function moveEpisode(offset) {
  if (isSaving) {
    setStatus("正在保存，暂时不能切换数据", true);
    return;
  }
  if (!currentEpisodeName || hasUnsavedChanges) {
    if (hasUnsavedChanges) setStatus("请先保存或撤销当前草稿修改", true);
    return;
  }
  const currentIndex = currentEpisodes.indexOf(currentEpisodeName);
  const nextIndex = currentIndex + offset;
  if (nextIndex >= 0 && nextIndex < currentEpisodes.length) {
    loadEpisode(currentEpisodes[nextIndex]);
  }
}

function applyTaskToDraft() {
  const selection = getSelectionRange();
  const taskIndex = Number(segmentTaskIndexInput.value);
  if (!selection) {
    setStatus("请先选择一个 row 区间", true);
    return;
  }
  if (!Number.isInteger(taskIndex)) {
    setStatus("请选择合法的 task_id", true);
    return;
  }
  pushHistory();
  for (let rowIndex = selection.startRow; rowIndex <= selection.endRow; rowIndex += 1) {
    draftRows[rowIndex].task_index = taskIndex;
  }
  hasUnsavedChanges = true;
  refreshStaticViews();
  setStatus(`已将 row ${selection.startRow}-${selection.endRow} 应用到草稿 task_id ${taskIndex}`);
}

function deleteSelectionFromDraft() {
  const selection = getSelectionRange();
  if (!selection) {
    setStatus("请先选择一个 row 区间", true);
    return;
  }
  if (selection.endRow - selection.startRow + 1 >= draftRows.length) {
    setStatus("如果要删除整条数据，请使用“删除整条数据”按钮", true);
    return;
  }
  pushHistory();
  draftRows.splice(selection.startRow, selection.endRow - selection.startRow + 1);
  Object.keys(draftFeatureData).forEach((key) => {
    draftFeatureData[key].splice(selection.startRow, selection.endRow - selection.startRow + 1);
  });
  currentRowIndex = Math.min(selection.startRow, Math.max(draftRows.length - 1, 0));
  const nextSegment = getCurrentSegment() || buildSegments()[0] || null;
  selectionStartRow = nextSegment?.startRow ?? 0;
  selectionEndRow = nextSegment?.endRow ?? 0;
  hasUnsavedChanges = true;
  frameBuffer = new Map();
  requestedFrameWindows = new Set();
  refreshStaticViews();
  setStatus(`已从草稿删除 row ${selection.startRow}-${selection.endRow}`);
}

function markDeleteWholeEpisode() {
  if (!currentEpisodeName) return;
  pushHistory();
  deleteWholeEpisodePending = true;
  hasUnsavedChanges = true;
  refreshStaticViews();
  setStatus(`已将 ${currentEpisodeName} 标记为删除，点击保存后生效`);
}

function undoDraftChange() {
  const snapshot = draftHistory.pop();
  if (!snapshot) {
    setStatus("当前没有可撤销的修改", true);
    return;
  }
  draftRows = cloneRows(snapshot.rows);
  draftFeatureData = cloneFeatureData(snapshot.featureData);
  selectionStartRow = snapshot.selectionStartRow;
  selectionEndRow = snapshot.selectionEndRow;
  deleteWholeEpisodePending = snapshot.deleteWholeEpisodePending;
  hasUnsavedChanges = draftHistory.length > 0 || deleteWholeEpisodePending || draftRows.length !== (currentSeries?.rows?.length || 0) || JSON.stringify(draftRows.map((row) => row.task_index)) !== JSON.stringify((currentSeries?.rows || []).map((row) => row.task_index));
  currentRowIndex = Math.min(currentRowIndex, Math.max(draftRows.length - 1, 0));
  frameBuffer = new Map();
  requestedFrameWindows = new Set();
  refreshStaticViews();
  setStatus("已撤销上一步草稿修改");
}

async function saveDraftChanges() {
  if (!currentDataset || !currentEpisodeName || !hasUnsavedChanges) {
    setStatus("当前没有需要保存的修改", true);
    return;
  }
  if (isSaving) {
    setStatus("保存进行中，请稍候", true);
    return;
  }
  isSaving = true;
  syncBusyState();
  const episodeName = currentEpisodeName;
  const datasetId = currentDataset.id;
  const episodeSnapshot = [...currentEpisodes];
  const episodeIndex = episodeSnapshot.indexOf(episodeName);
  const fallbackEpisodeName = episodeIndex >= 0
    ? (episodeSnapshot[episodeIndex + 1] || episodeSnapshot[episodeIndex - 1] || null)
    : null;
  try {
    if (deleteWholeEpisodePending) {
      const deleteRequest = fetchJson(`/api/datasets/${encodeURIComponent(datasetId)}/episode/${encodeURIComponent(episodeName)}`, { method: "DELETE" });
      removeEpisodeFromCurrentList(episodeName);
      if (fallbackEpisodeName && currentEpisodes.includes(fallbackEpisodeName)) {
        setStatus(`正在后台删除 ${episodeName}，跳转到 ${fallbackEpisodeName}...`);
        await loadEpisode(fallbackEpisodeName, { force: true });
        setStatus(`已跳转到 ${fallbackEpisodeName}，${episodeName} 正在后台删除`);
      } else {
        setStatus(`正在后台删除 ${episodeName}...`);
      }
      isSaving = false;
      syncBusyState();
      void deleteRequest.then(async () => {
        if (currentDataset?.id === datasetId) {
          await refreshDatasetState(datasetId, { preserveEpisodeName: currentEpisodeName });
        }
        setStatus(`已删除 ${episodeName}`);
      }).catch(async (error) => {
        if (currentDataset?.id === datasetId) {
          await refreshDatasetState(datasetId, { preserveEpisodeName: currentEpisodeName });
        }
        setStatus(`删除 ${episodeName} 失败：${error.message}`, true);
      });
      return;
    }
    const saveRequest = fetchJson(`/api/datasets/${encodeURIComponent(datasetId)}/episode/${encodeURIComponent(episodeName)}/save-edits`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        keepRows: draftRows.map((row) => Number(row.originalRow)),
        taskIndices: draftRows.map((row) => Number(row.task_index)),
      }),
    });
    if (fallbackEpisodeName && currentEpisodes.includes(fallbackEpisodeName)) {
      setStatus(`正在后台保存 ${episodeName}，跳转到 ${fallbackEpisodeName}...`);
      await loadEpisode(fallbackEpisodeName, { force: true });
      setStatus(`已跳转到 ${fallbackEpisodeName}，${episodeName} 正在后台保存`);
    } else {
      setStatus(`正在后台保存 ${episodeName}...`);
    }
    isSaving = false;
    syncBusyState();
    void saveRequest.then(async () => {
      if (currentDataset?.id === datasetId) {
        await refreshDatasetState(datasetId, { preserveEpisodeName: currentEpisodeName });
      }
      setStatus(`已保存 ${episodeName} 的修改`);
    }).catch(async (error) => {
      if (currentDataset?.id === datasetId) {
        await refreshDatasetState(datasetId, { preserveEpisodeName: currentEpisodeName });
      }
      setStatus(`保存 ${episodeName} 失败：${error.message}`, true);
    });
  } finally {
    if (isSaving) {
      isSaving = false;
      syncBusyState();
    }
  }
}

datasetSelect.addEventListener("change", (event) => {
  if (hasUnsavedChanges) {
    setStatus("请先保存或撤销当前草稿修改", true);
    datasetSelect.value = currentDataset?.id || "";
    return;
  }
  changeDataset(event.target.value);
});

episodeSelect.addEventListener("change", (event) => {
  if (hasUnsavedChanges) {
    setStatus("请先保存或撤销当前草稿修改", true);
    episodeSelect.value = currentEpisodeName || "";
    return;
  }
  loadEpisode(event.target.value);
});

loadButton.addEventListener("click", jumpToEpisodeFromInput);
episodeInput.addEventListener("keydown", (event) => { if (event.key === "Enter") jumpToEpisodeFromInput(); });
prevEpisodeButton.addEventListener("click", () => moveEpisode(-1));
nextEpisodeButton.addEventListener("click", () => moveEpisode(1));
prevFrameButton.addEventListener("click", () => stepFrame(-1));
nextFrameButton.addEventListener("click", () => stepFrame(1));
togglePlaybackButton.addEventListener("click", () => {
  if (!draftRows.length) return;
  if (playbackTimer) {
    stopPlayback();
    ensureFrameReady(currentRowIndex).then(() => refreshFrameView());
    return;
  }
  streamingPlayback = true;
  startStreamingImages();
  playbackTimer = window.setInterval(async () => {
    if (playbackStepBusy) return;
    playbackStepBusy = true;
    try {
      if (currentRowIndex >= draftRows.length - 1) {
        stopPlayback();
        return;
      }
      const nextRow = currentRowIndex + 1;
      currentRowIndex = nextRow;
      refreshStaticViews();
      if (nextRow % Math.max(Math.floor(FRAME_BATCH_SIZE / 2), 1) === 0) {
        primeFrameBuffer(nextRow);
      }
    } finally {
      playbackStepBusy = false;
    }
  }, Math.max(Math.round(1000 / getDisplayFps()), 16));
  togglePlaybackButton.textContent = "暂停";
});

timelineRange.addEventListener("input", () => { scheduleSeekToRow(getRowIndexFromTimelineValue(timelineRange.value), { immediate: false }); });
timelineRange.addEventListener("change", () => { scheduleSeekToRow(getRowIndexFromTimelineValue(timelineRange.value), { immediate: true }); });
displayFpsInput.addEventListener("change", () => {
  displayFps = Math.max(Number(displayFpsInput.value) || 30, 1);
  displayFpsInput.value = String(displayFps);
  fpsValue.textContent = `${displayFps} 显示 FPS / ${currentInfo?.totalFrames || "-"} 帧`;
  refreshStaticViews();
});

featureSelect.addEventListener("change", () => { currentFeatureKey = featureSelect.value || null; drawChart(); renderRowDetails(); });
segmentTaskIndexInput.addEventListener("change", updateTaskPreview);
selectionStartInput.addEventListener("change", () => {
  selectionStartRow = Number(selectionStartInput.value);
  renderEditorState();
  renderSegmentList();
  drawChart();
});
selectionEndInput.addEventListener("change", () => {
  selectionEndRow = Number(selectionEndInput.value);
  renderEditorState();
  renderSegmentList();
  drawChart();
});
useCurrentAsStartButton.addEventListener("click", () => { selectionStartRow = currentRowIndex; if (selectionEndRow === null) selectionEndRow = currentRowIndex; renderEditorState(); renderSegmentList(); drawChart(); });
useCurrentAsEndButton.addEventListener("click", () => { selectionEndRow = currentRowIndex; if (selectionStartRow === null) selectionStartRow = currentRowIndex; renderEditorState(); renderSegmentList(); drawChart(); });
selectCurrentSliceButton.addEventListener("click", () => {
  const segment = getCurrentSegment();
  if (!segment) return;
  selectionStartRow = segment.startRow;
  selectionEndRow = segment.endRow;
  renderEditorState();
  renderSegmentList();
  drawChart();
});
applySegmentButton.addEventListener("click", applyTaskToDraft);
deleteSegmentButton.addEventListener("click", deleteSelectionFromDraft);
undoButton.addEventListener("click", undoDraftChange);
saveButton.addEventListener("click", () => { saveDraftChanges(); });
deleteEpisodeButton.addEventListener("click", markDeleteWholeEpisode);

featureChart.addEventListener("pointerdown", (event) => {
  if (!draftRows.length) return;
  chartScrubbing = true;
  featureChart.setPointerCapture(event.pointerId);
  scheduleSeekToRow(getRowIndexFromChart(event.clientX), { immediate: false });
});
featureChart.addEventListener("pointermove", (event) => {
  if (!chartScrubbing) return;
  scheduleSeekToRow(getRowIndexFromChart(event.clientX), { immediate: false });
});
featureChart.addEventListener("pointerup", () => {
  if (chartScrubbing) {
    scheduleSeekToRow(currentRowIndex, { immediate: true });
  }
  chartScrubbing = false;
});
featureChart.addEventListener("pointercancel", () => {
  if (chartScrubbing) {
    scheduleSeekToRow(currentRowIndex, { immediate: true });
  }
  chartScrubbing = false;
});

selectionTimeline.addEventListener("pointerdown", (event) => {
  if (!draftRows.length) return;
  selectionTimeline.setPointerCapture(event.pointerId);
  startTimelineSelection(event.clientX);
});
selectionTimeline.addEventListener("pointermove", (event) => moveTimelineSelection(event.clientX));
selectionTimeline.addEventListener("pointerup", stopTimelineSelection);
selectionTimeline.addEventListener("pointercancel", stopTimelineSelection);

window.addEventListener("keydown", (event) => {
  if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement || event.target instanceof HTMLTextAreaElement) return;
  if (event.key === "ArrowLeft") stepFrame(-1);
  else if (event.key === "ArrowRight") stepFrame(1);
  else if (event.key === "ArrowUp") moveEpisode(-1);
  else if (event.key === "ArrowDown") moveEpisode(1);
  else if (event.code === "Space") {
    event.preventDefault();
    togglePlaybackButton.click();
  }
});

window.addEventListener("beforeunload", () => stopPlayback());
new ResizeObserver(() => drawChart()).observe(featureChart);

loadCatalog().catch((error) => {
  console.error(error);
  setStatus(error.message, true);
});
