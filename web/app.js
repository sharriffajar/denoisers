const W = 320;
const H = 200;

const canvas = document.getElementById("studioCanvas");
const ctx = canvas.getContext("2d");
const stage = document.getElementById("stage");
const divider = document.getElementById("divider");
const rightLabel = document.getElementById("rightLabel");
const statusBadge = document.getElementById("statusBadge");

const splitSlider = document.getElementById("splitSlider");
const splitVal = document.getElementById("splitVal");
const noiseSlider = document.getElementById("noiseSlider");
const noiseVal = document.getElementById("noiseVal");
const strengthSlider = document.getElementById("strengthSlider");
const strengthVal = document.getElementById("strengthVal");
const strengthLabel = document.getElementById("strengthLabel");

const noisyPsnrEl = document.getElementById("noisyPsnr");
const denoisedPsnrEl = document.getElementById("denoisedPsnr");
const gainPsnrEl = document.getElementById("gainPsnr");
const computeMsEl = document.getElementById("computeMs");

const modeButtons = Array.from(document.querySelectorAll(".seg button"));

let wasm = null;
let mode = 0; // 0 = hqdn3d, 1 = nlmeans
let splitPct = 50;
let noisyImg = null;
let denoisedImg = null;
let composite = ctx.createImageData(W, H);

function formatDb(val) {
  if (!Number.isFinite(val)) return "inf";
  return `${val.toFixed(2)} dB`;
}

function drawSplit() {
  if (!noisyImg || !denoisedImg) return;
  const splitX = Math.round((splitPct / 100) * W);
  const dst = composite.data;
  const a = noisyImg.data;
  const b = denoisedImg.data;

  for (let y = 0; y < H; y++) {
    const row = y * W * 4;
    for (let x = 0; x < W; x++) {
      const i = row + x * 4;
      const src = x < splitX ? a : b;
      dst[i] = src[i];
      dst[i + 1] = src[i + 1];
      dst[i + 2] = src[i + 2];
      dst[i + 3] = 255;
    }
  }
  ctx.putImageData(composite, 0, 0);
  divider.style.left = `${splitPct}%`;
  splitVal.textContent = `${Math.round(splitPct)}%`;
}

function renderWasm() {
  if (!wasm) return;
  const sigma = parseFloat(noiseSlider.value);
  const strength = parseFloat(strengthSlider.value);

  noiseVal.textContent = sigma.toFixed(1);
  strengthVal.textContent = mode === 1 ? strength.toFixed(2) : strength.toFixed(1);
  rightLabel.textContent = mode === 1 ? "DENOISED (nlmeans)" : "DENOISED (hqdn3d)";

  const t0 = performance.now();
  const rc = wasm.studio_render(W, H, sigma, strength, mode);
  const dt = performance.now() - t0;
  if (rc !== 0) {
    statusBadge.textContent = "Render error";
    return;
  }

  const mem = new Uint8ClampedArray(wasm.memory.buffer);
  const nPtr = wasm.studio_noisy_ptr();
  const dPtr = wasm.studio_denoised_ptr();
  const byteLen = W * H * 4;

  noisyImg = new ImageData(mem.slice(nPtr, nPtr + byteLen), W, H);
  denoisedImg = new ImageData(mem.slice(dPtr, dPtr + byteLen), W, H);

  const np = wasm.studio_noisy_psnr();
  const dp = wasm.studio_denoised_psnr();
  const gp = wasm.studio_psnr_gain();

  noisyPsnrEl.textContent = formatDb(np);
  denoisedPsnrEl.textContent = formatDb(dp);
  gainPsnrEl.textContent = Number.isFinite(gp) ? `${gp >= 0 ? "+" : ""}${gp.toFixed(2)} dB` : "--";
  computeMsEl.textContent = `${dt.toFixed(1)} ms`;

  drawSplit();
}

modeButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    mode = parseInt(btn.dataset.mode, 10);
    modeButtons.forEach((b) => b.classList.toggle("active", b === btn));
    if (mode === 1) {
      strengthLabel.textContent = "NLM Strength (s)";
      strengthSlider.min = "0";
      strengthSlider.max = "3.5";
      strengthSlider.step = "0.1";
      strengthSlider.value = "1.5";
    } else {
      strengthLabel.textContent = "Spatial Strength";
      strengthSlider.min = "0";
      strengthSlider.max = "48";
      strengthSlider.step = "1";
      strengthSlider.value = "18";
    }
    renderWasm();
  });
});

splitSlider.addEventListener("input", () => {
  splitPct = parseFloat(splitSlider.value);
  drawSplit();
});

noiseSlider.addEventListener("input", renderWasm);
strengthSlider.addEventListener("input", renderWasm);

let dragging = false;
function updateFromPointer(e) {
  const rect = stage.getBoundingClientRect();
  const pct = ((e.clientX - rect.left) / rect.width) * 100;
  splitPct = Math.max(0, Math.min(100, pct));
  splitSlider.value = String(Math.round(splitPct));
  drawSplit();
}
stage.addEventListener("pointerdown", (e) => {
  dragging = true;
  stage.setPointerCapture(e.pointerId);
  updateFromPointer(e);
});
stage.addEventListener("pointermove", (e) => {
  if (dragging) updateFromPointer(e);
});
stage.addEventListener("pointerup", () => {
  dragging = false;
});

async function boot() {
  try {
    const resp = await fetch("denoisers_web.wasm");
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    wasm = instance.exports;
    statusBadge.textContent = `WASM ready (${(bytes.byteLength / 1024).toFixed(1)} KB)`;
    renderWasm();
  } catch (err) {
    statusBadge.textContent = "WASM failed to load";
    console.error(err);
  }
}

boot();
