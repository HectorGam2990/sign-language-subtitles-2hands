import { HandLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0";

const statusText = document.getElementById("statusText");
const datasetText = document.getElementById("datasetText");
const confText = document.getElementById("confText");
const rawText = document.getElementById("rawText");
const stableText = document.getElementById("stableText");
const subtitleText = document.getElementById("subtitleText");
const datasetFile = document.getElementById("datasetFile");
const toggleCamBtn = document.getElementById("toggleCam");
const undoBtn = document.getElementById("undoBtn");
const resetBtn = document.getElementById("resetBtn");
const video = document.getElementById("webcam");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");

const config = {
  historyLen: 25,
  commitHold: 0.9,
  cooldown: 1.0,
  minConf: 0.6,
  k: 9,
};

let landmarker = null;
let stream = null;
let running = false;
let dataset = null;

let history = [];
let stable = "REST";
let stableSince = null;
let sentence = [];
let lastCommit = 0;
let lastWord = "";

function setStatus(text) {
  statusText.textContent = text;
}

function setDatasetStatus(text) {
  datasetText.textContent = text;
}

function updateConf(value) {
  confText.textContent = value.toFixed(2);
}

function updateTexts(raw, stableLabel, subtitle) {
  rawText.textContent = raw;
  stableText.textContent = stableLabel;
  subtitleText.textContent = subtitle || "---";
}

function resizeCanvas() {
  const width = video.videoWidth || 640;
  const height = video.videoHeight || 480;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
}

function drawLandmarks(landmarks) {
  if (!landmarks) return;
  const width = canvas.width;
  const height = canvas.height;
  ctx.fillStyle = "rgba(126, 245, 215, 0.9)";
  for (const lm of landmarks) {
    ctx.beginPath();
    ctx.arc(lm.x * width, lm.y * height, 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

function vecFromHand(landmarks) {
  const vec = [];
  for (const lm of landmarks) {
    vec.push(lm.x, lm.y, lm.z);
  }
  const wx = vec[0];
  const wy = vec[1];
  const wz = vec[2];
  for (let i = 0; i < vec.length; i += 3) {
    vec[i] -= wx;
    vec[i + 1] -= wy;
    vec[i + 2] -= wz;
  }
  return vec;
}

function vec2Hands(result) {
  const zero = new Array(63).fill(0);
  let left = zero.slice();
  let right = zero.slice();

  if (!result || !result.landmarks || result.landmarks.length === 0) {
    return new Array(126).fill(0);
  }

  result.landmarks.forEach((landmarks, index) => {
    const handedness = result.handednesses?.[index]?.[0]?.categoryName || "Unknown";
    const vec = vecFromHand(landmarks);
    if (handedness === "Left") {
      left = vec;
    } else if (handedness === "Right") {
      right = vec;
    } else if (left.every((v) => v === 0)) {
      left = vec;
    } else {
      right = vec;
    }
  });

  return left.concat(right);
}

function computeMeanStd(features) {
  const count = features.length;
  const dim = features[0].length;
  const mean = new Array(dim).fill(0);
  for (const row of features) {
    for (let i = 0; i < dim; i++) {
      mean[i] += row[i];
    }
  }
  for (let i = 0; i < dim; i++) {
    mean[i] /= count;
  }
  const variance = new Array(dim).fill(0);
  for (const row of features) {
    for (let i = 0; i < dim; i++) {
      const diff = row[i] - mean[i];
      variance[i] += diff * diff;
    }
  }
  const std = variance.map((v) => {
    const value = Math.sqrt(v / count);
    return value < 1e-12 ? 1 : value;
  });
  return { mean, std };
}

function normalizeDataset(ds) {
  if (!ds.mean || !ds.std) {
    const { mean, std } = computeMeanStd(ds.features);
    ds.mean = mean;
    ds.std = std;
  }
  ds.k = ds.k || config.k;
  ds.featuresStd = ds.features.map((row) =>
    row.map((value, idx) => (value - ds.mean[idx]) / ds.std[idx])
  );
  return ds;
}

function standardize(vec) {
  return vec.map((value, idx) => (value - dataset.mean[idx]) / dataset.std[idx]);
}

function predictKnn(vec) {
  if (!dataset || !dataset.featuresStd || dataset.featuresStd.length === 0) {
    return { label: "REST", conf: 0 };
  }
  const x = standardize(vec);
  const distances = dataset.featuresStd.map((row, idx) => {
    let sum = 0;
    for (let i = 0; i < row.length; i++) {
      const diff = row[i] - x[i];
      sum += diff * diff;
    }
    return { idx, dist: Math.sqrt(sum) };
  });
  distances.sort((a, b) => a.dist - b.dist);
  const k = Math.min(dataset.k, distances.length);
  const weights = {};
  let total = 0;
  for (let i = 0; i < k; i++) {
    const { idx, dist } = distances[i];
    const label = dataset.labels[idx];
    const weight = 1 / (dist + 1e-6);
    weights[label] = (weights[label] || 0) + weight;
    total += weight;
  }
  let bestLabel = "REST";
  let bestWeight = 0;
  for (const [label, weight] of Object.entries(weights)) {
    if (weight > bestWeight) {
      bestWeight = weight;
      bestLabel = label;
    }
  }
  const conf = total > 0 ? bestWeight / total : 0;
  return { label: bestLabel, conf };
}

function updateStable(raw, now) {
  history.push(raw);
  if (history.length > config.historyLen) history.shift();
  const counts = {};
  for (const label of history) {
    counts[label] = (counts[label] || 0) + 1;
  }
  let newStable = stable;
  let best = -1;
  for (const [label, count] of Object.entries(counts)) {
    if (count > best) {
      best = count;
      newStable = label;
    }
  }
  if (newStable !== stable) {
    stable = newStable;
    stableSince = now;
  } else if (stableSince === null) {
    stableSince = now;
  }

  if (stable !== "REST") {
    const held = now - stableSince;
    const cooled = now - lastCommit >= config.cooldown;
    if (held >= config.commitHold && cooled && stable !== lastWord) {
      sentence.push(stable);
      lastWord = stable;
      lastCommit = now;
      stableSince = now;
    }
  }
}

function resetSentence() {
  sentence = [];
  lastWord = "";
  lastCommit = 0;
  updateTexts(rawText.textContent, stable, "");
}

function undoSentence() {
  if (sentence.length > 0) {
    sentence.pop();
    lastWord = sentence[sentence.length - 1] || "";
    lastCommit = performance.now() / 1000;
  }
}

async function setupLandmarker() {
  setStatus("Cargando modelo...");
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm"
  );
  landmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.6,
    minHandPresenceConfidence: 0.6,
    minTrackingConfidence: 0.6,
  });
  setStatus("Listo");
}

async function startCamera() {
  if (running) {
    stopCamera();
    return;
  }
  if (!landmarker) {
    await setupLandmarker();
  }
  stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: "user" },
    audio: false,
  });
  video.srcObject = stream;
  await video.play();
  running = true;
  toggleCamBtn.textContent = "Detener camara";
  setStatus("Camara activa");
  requestAnimationFrame(processFrame);
}

function stopCamera() {
  running = false;
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  toggleCamBtn.textContent = "Iniciar camara";
  setStatus("Camara detenida");
}

function processFrame() {
  if (!running) return;
  if (video.readyState < 2) {
    requestAnimationFrame(processFrame);
    return;
  }
  resizeCanvas();
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const nowMs = performance.now();
  const result = landmarker.detectForVideo(video, nowMs);
  let raw = "REST";
  let conf = 0;

  if (result.landmarks && result.landmarks.length > 0 && dataset) {
    for (const landmarks of result.landmarks) {
      drawLandmarks(landmarks);
    }
    const feat = vec2Hands(result);
    const prediction = predictKnn(feat);
    raw = prediction.label;
    conf = prediction.conf;
    if (conf < config.minConf) {
      raw = "REST";
    }
    updateStable(raw, nowMs / 1000);
  }

  updateConf(conf);
  updateTexts(raw, stable, sentence.join(" "));
  requestAnimationFrame(processFrame);
}

async function loadDatasetFromJson() {
  try {
    const response = await fetch("./dataset/signs_2hands.json");
    if (!response.ok) throw new Error("No dataset file");
    const data = await response.json();
    dataset = normalizeDataset(data);
    setDatasetStatus("Cargado desde JSON");
  } catch (err) {
    setDatasetStatus("No encontrado");
  }
}

async function loadDatasetFromCsv(file) {
  const text = await file.text();
  const lines = text.trim().split(/\r?\n/);
  if (lines.length <= 1) {
    setDatasetStatus("CSV vacio");
    return;
  }
  lines.shift();
  const labels = [];
  const features = [];
  for (const line of lines) {
    if (!line) continue;
    const parts = line.split(",");
    if (parts.length < 2) continue;
    labels.push(parts[0]);
    const row = parts.slice(1).map((value) => Number.parseFloat(value));
    features.push(row);
  }
  dataset = normalizeDataset({ labels, features, k: config.k });
  setDatasetStatus("Cargado desde CSV");
}

toggleCamBtn.addEventListener("click", () => {
  startCamera().catch((err) => {
    setStatus("Error al iniciar camara");
    console.error(err);
  });
});

undoBtn.addEventListener("click", () => {
  undoSentence();
});

resetBtn.addEventListener("click", () => {
  resetSentence();
});

datasetFile.addEventListener("change", (event) => {
  const file = event.target.files?.[0];
  if (file) {
    loadDatasetFromCsv(file).catch((err) => {
      setDatasetStatus("Error CSV");
      console.error(err);
    });
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key === "u" || event.key === "U") {
    undoSentence();
  } else if (event.key === "r" || event.key === "R") {
    resetSentence();
  } else if (event.key === "Enter") {
    console.log("FRASE:", sentence.join(" "));
  }
});

loadDatasetFromJson();
setupLandmarker().catch((err) => {
  setStatus("Error cargando modelo");
  console.error(err);
});
