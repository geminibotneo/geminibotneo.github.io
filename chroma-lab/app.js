// app.js — Interactive UI & Canvas Renderers for Chroma & Nanostructure Atelier
import {
  WAVELENGTHS,
  PIGMENTS,
  GARTSIDE_PLATES,
  DEEP_SEA_PRESETS,
  spectrumToRGB,
  wavelengthToRGB,
  reflectanceToKS,
  ksToReflectance,
  mixKubelkaMunk,
  mixNaiveRGB,
  computeMayaBlueState,
  computePolliaSpectrum,
  generatePolliaMosaic,
  simulateMelanosomeTrap,
  mulberry32,
} from './chroma_physics.js';

// Precompute spectral rainbow stops for 400..700 nm charts
const RAINBOW_RGB = WAVELENGTHS.map((nm) => wavelengthToRGB(nm));

// ============================================================================
// SHARED SPECTROMETER RENDERER
// ============================================================================
function drawSpectrumChart(canvas, curves, opts = {}) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;
  const pad = { l: 34, r: 10, t: 10, b: 24 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = opts.dark ? '#0a101c' : '#fffdf8';
  ctx.fillRect(0, 0, W, H);

  // Subtle vertical rainbow spectrum bands across 400..700 nm
  for (let i = 0; i < 30; i++) {
    const x0 = pad.l + (i / 30) * pw;
    const x1 = pad.l + ((i + 1) / 30) * pw;
    const c = RAINBOW_RGB[i];
    ctx.fillStyle = `rgba(${c.r}, ${c.g}, ${c.b}, ${opts.dark ? 0.14 : 0.11})`;
    ctx.fillRect(x0, pad.t, x1 - x0 + 0.5, ph);
  }

  // Grid lines
  ctx.strokeStyle = opts.dark ? 'rgba(255,255,255,0.10)' : 'rgba(25,28,36,0.10)';
  ctx.lineWidth = 1;
  ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillStyle = opts.dark ? '#8ea3c2' : '#6b675c';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';

  const maxY = opts.maxY || 1.0;
  for (const frac of [0, 0.5, 1.0]) {
    const y = pad.t + ph * (1 - frac);
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + pw, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(frac * maxY * 100)}%`, pad.l - 5, y);
  }

  // Wavelength ticks
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const nm of [400, 450, 500, 550, 600, 650, 700]) {
    const x = pad.l + ((nm - 400) / 300) * pw;
    ctx.beginPath();
    ctx.moveTo(x, pad.t + ph);
    ctx.lineTo(x, pad.t + ph + 4);
    ctx.stroke();
    ctx.fillText(`${nm}`, x, pad.t + ph + 6);
  }

  // Optional vertical marker (e.g. Bragg peak lambda_B)
  if (opts.markerNm && opts.markerNm >= 400 && opts.markerNm <= 700) {
    const mx = pad.l + ((opts.markerNm - 400) / 300) * pw;
    ctx.save();
    ctx.strokeStyle = '#1d4ed8';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(mx, pad.t);
    ctx.lineTo(mx, pad.t + ph);
    ctx.stroke();
    ctx.restore();
  }

  // Curves
  for (const curve of curves) {
    const R = curve.R;
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i < 31; i++) {
      const x = pad.l + (i / 30) * pw;
      const val = Math.max(0, Math.min(maxY, R[i]));
      const y = pad.t + ph * (1 - val / maxY);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    if (curve.fill) {
      ctx.save();
      ctx.lineTo(pad.l + pw, pad.t + ph);
      ctx.lineTo(pad.l, pad.t + ph);
      ctx.closePath();
      ctx.fillStyle = curve.fill;
      ctx.fill();
      ctx.restore();
    }
    ctx.strokeStyle = curve.stroke || '#191c24';
    ctx.lineWidth = curve.width || 2.2;
    if (curve.dash) ctx.setLineDash(curve.dash);
    ctx.stroke();
    ctx.restore();
  }

  // Legend
  if (opts.legend) {
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    let lx = pad.l + 6;
    for (const item of opts.legend) {
      ctx.fillStyle = item.color;
      ctx.fillRect(lx, pad.t + 4, 10, 3);
      ctx.fillStyle = opts.dark ? '#d5e2f5' : '#35342f';
      ctx.fillText(item.label, lx + 14, pad.t + 1);
      lx += 14 + ctx.measureText(item.label).width + 12;
    }
  }
}

// ============================================================================
// BENCH I: MARY GARTSIDE 1808 BLOTS (31-BAND KUBELKA-MUNK ENGINE)
// ============================================================================
const gartsideState = {
  plateId: 'prismProof',
  blots: GARTSIDE_PLATES.prismProof.blots.map((b) => ({ ...b })),
  activePigment: 'ultramarine',
  brushSize: 0.16,
  washLoad: 0.68,
  mixMode: 'km', // 'km' | 'rgb'
  illuminant: 'd65',
  sampleX: 0.50,
  sampleY: 0.50,
  isPainting: false,
  lastPaintX: -1,
  lastPaintY: -1,
};

// Offscreen spectral grid for genuine per-pixel 31-band Kubelka-Munk compositing
const GW = 190;
const GH = 118;
const gFieldKS = new Float32Array(GW * GH * 31);
const gFieldRGB = new Float32Array(GW * GH * 3);
const gOffscreen = document.createElement('canvas');
gOffscreen.width = GW;
gOffscreen.height = GH;
const gOffCtx = gOffscreen.getContext('2d');
const gImgData = gOffCtx.createImageData(GW, GH);

// Precompute subtle deterministic cotton rag paper fiber texture
const paperGrain = new Float32Array(GW * GH);
{
  const rng = mulberry32(1808);
  for (let i = 0; i < GW * GH; i++) {
    paperGrain[i] = 0.965 + rng() * 0.055;
  }
}

function organicBlotAlpha(dx, dy, rx, ry, rot, seed) {
  const c = Math.cos(rot), s = Math.sin(rot);
  const lx = (dx * c + dy * s) / rx;
  const ly = (-dx * s + dy * c) / ry;
  const ang = Math.atan2(ly, lx);
  // Multi-harmonic organic watercolor edge lobes (unique per seed)
  const lobe =
    1.0 +
    0.16 * Math.sin(3 * ang + seed * 1.1) +
    0.10 * Math.cos(5 * ang - seed * 0.7) +
    0.06 * Math.sin(7 * ang + seed * 2.3);
  const r = Math.hypot(lx, ly) / lobe;
  if (r >= 1.04) return 0;
  // Soft capillary fade + authentic watercolor wet-edge backrun ridge near r ~ 0.86
  const core = r < 0.78 ? 1.0 : Math.max(0, 1 - (r - 0.78) / 0.26);
  const backrun = Math.exp(-Math.pow((r - 0.85) / 0.09, 2)) * 0.28;
  return Math.min(1.18, core * 0.90 + backrun);
}

function renderGartsideCanvas() {
  const canvas = document.getElementById('canvas-gartside');
  const ctx = canvas.getContext('2d');
  const ill = gartsideState.illuminant;
  const paperR = PIGMENTS.ragPaper.R;
  const paperKS = PIGMENTS.ragPaper.KS;
  const paperRGB = spectrumToRGB(paperR, ill);

  // Precompute pigment sRGB under current illuminant for naive RGB comparison
  const pigRGBCache = {};
  for (const p of Object.values(PIGMENTS)) {
    pigRGBCache[p.id] = spectrumToRGB(p.R, ill);
  }

  // Initialize rag paper substrate
  if (gartsideState.mixMode === 'km') {
    for (let idx = 0; idx < GW * GH; idx++) {
      const base = idx * 31;
      for (let b = 0; b < 31; b++) gFieldKS[base + b] = paperKS[b];
    }
    // Deposit each watercolor blot in 31-band Kubelka-Munk K/S space!
    for (const blot of gartsideState.blots) {
      const pig = PIGMENTS[blot.pigment];
      if (!pig) continue;
      const pKS = pig.KS;
      const xMin = Math.max(0, Math.floor((blot.x - blot.rx * 1.45) * GW));
      const xMax = Math.min(GW - 1, Math.ceil((blot.x + blot.rx * 1.45) * GW));
      const yMin = Math.max(0, Math.floor((blot.y - blot.ry * 1.45) * GH));
      const yMax = Math.min(GH - 1, Math.ceil((blot.y + blot.ry * 1.45) * GH));
      for (let py = yMin; py <= yMax; py++) {
        const ny = (py + 0.5) / GH;
        for (let px = xMin; px <= xMax; px++) {
          const nx = (px + 0.5) / GW;
          const a = organicBlotAlpha(nx - blot.x, ny - blot.y, blot.rx, blot.ry, blot.rot, blot.seed);
          if (a <= 0.002) continue;
          const grain = paperGrain[py * GW + px];
          const load = Math.min(1.2, a * blot.wash * (0.88 + 0.24 * (grain - 0.965) / 0.055));
          const base = (py * GW + px) * 31;
          for (let b = 0; b < 31; b++) {
            gFieldKS[base + b] = gFieldKS[base + b] * (1 - 0.14 * Math.min(1, load)) + pKS[b] * load * 0.95;
          }
        }
      }
    }

    // Integrate every pixel's 31-band reflectance against CIE 1931 observer
    const tmpR = new Array(31);
    const data = gImgData.data;
    for (let idx = 0; idx < GW * GH; idx++) {
      const base = idx * 31;
      const grain = paperGrain[idx];
      for (let b = 0; b < 31; b++) {
        const k = gFieldKS[base + b];
        tmpR[b] = (1 + k - Math.sqrt(k * k + 2 * k)) * grain;
      }
      const c = spectrumToRGB(tmpR, ill);
      const o = idx * 4;
      data[o] = c.r;
      data[o + 1] = c.g;
      data[o + 2] = c.b;
      data[o + 3] = 255;
    }
  } else {
    // Naive RGB alpha-blending mode (shows why RGB pixels turn blue+yellow muddy!)
    for (let idx = 0; idx < GW * GH; idx++) {
      const o = idx * 3;
      const grain = paperGrain[idx];
      gFieldRGB[o] = paperRGB.r * grain;
      gFieldRGB[o + 1] = paperRGB.g * grain;
      gFieldRGB[o + 2] = paperRGB.b * grain;
    }
    for (const blot of gartsideState.blots) {
      const c = pigRGBCache[blot.pigment];
      if (!c) continue;
      const xMin = Math.max(0, Math.floor((blot.x - blot.rx * 1.45) * GW));
      const xMax = Math.min(GW - 1, Math.ceil((blot.x + blot.rx * 1.45) * GW));
      const yMin = Math.max(0, Math.floor((blot.y - blot.ry * 1.45) * GH));
      const yMax = Math.min(GH - 1, Math.ceil((blot.y + blot.ry * 1.45) * GH));
      for (let py = yMin; py <= yMax; py++) {
        const ny = (py + 0.5) / GH;
        for (let px = xMin; px <= xMax; px++) {
          const nx = (px + 0.5) / GW;
          const a = organicBlotAlpha(nx - blot.x, ny - blot.y, blot.rx, blot.ry, blot.rot, blot.seed);
          if (a <= 0.002) continue;
          const t = Math.min(0.88, a * blot.wash * 0.78);
          const o = (py * GW + px) * 3;
          gFieldRGB[o] = gFieldRGB[o] * (1 - t) + c.r * t;
          gFieldRGB[o + 1] = gFieldRGB[o + 1] * (1 - t) + c.g * t;
          gFieldRGB[o + 2] = gFieldRGB[o + 2] * (1 - t) + c.b * t;
        }
      }
    }
    const data = gImgData.data;
    for (let idx = 0; idx < GW * GH; idx++) {
      const o3 = idx * 3, o4 = idx * 4;
      data[o4] = Math.max(0, Math.min(255, Math.round(gFieldRGB[o3])));
      data[o4 + 1] = Math.max(0, Math.min(255, Math.round(gFieldRGB[o3 + 1])));
      data[o4 + 2] = Math.max(0, Math.min(255, Math.round(gFieldRGB[o3 + 2])));
      data[o4 + 3] = 255;
    }
  }

  gOffCtx.putImageData(gImgData, 0, 0);

  // Upscale smoothly onto crisp folio plate canvas with engraved border
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(gOffscreen, 0, 0, canvas.width, canvas.height);

  // Delicate 1808 copperplate framing rule
  ctx.strokeStyle = 'rgba(42, 36, 26, 0.22)';
  ctx.lineWidth = 1;
  ctx.strokeRect(14.5, 14.5, canvas.width - 29, canvas.height - 29);

  // Sample crosshair
  const sx = gartsideState.sampleX * canvas.width;
  const sy = gartsideState.sampleY * canvas.height;
  ctx.save();
  ctx.strokeStyle = 'rgba(25, 28, 36, 0.85)';
  ctx.fillStyle = 'rgba(255, 255, 255, 0.85)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(sx, sy, 6, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(sx, sy, 2, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  updateGartsideSampleReadout();
}

function updateGartsideSampleReadout() {
  const px = Math.max(0, Math.min(GW - 1, Math.floor(gartsideState.sampleX * GW)));
  const py = Math.max(0, Math.min(GH - 1, Math.floor(gartsideState.sampleY * GH)));
  const idx = py * GW + px;

  let R;
  let hex;
  if (gartsideState.mixMode === 'km') {
    const base = idx * 31;
    R = new Array(31);
    for (let b = 0; b < 31; b++) {
      const k = gFieldKS[base + b];
      R[b] = 1 + k - Math.sqrt(k * k + 2 * k);
    }
    hex = spectrumToRGB(R, gartsideState.illuminant).hex;
  } else {
    const o3 = idx * 3;
    const r = Math.round(gFieldRGB[o3]), g = Math.round(gFieldRGB[o3 + 1]), b = Math.round(gFieldRGB[o3 + 2]);
    hex = '#' + [r, g, b].map((v) => Math.max(0, Math.min(255, v)).toString(16).padStart(2, '0')).join('');
    // Approximate flat-channel spectrum for display in naive RGB mode
    R = WAVELENGTHS.map((nm) => {
      if (nm < 490) return b / 255;
      if (nm < 580) return g / 255;
      return r / 255;
    });
  }

  document.getElementById('sample-dot').style.background = hex;
  document.getElementById('sample-hex').textContent = hex;

  drawSpectrumChart(
    document.getElementById('canvas-gartside-spec'),
    [
      {
        R,
        stroke: gartsideState.mixMode === 'km' ? '#1e4d7b' : '#9c4221',
        fill: gartsideState.mixMode === 'km' ? 'rgba(30, 77, 123, 0.18)' : 'rgba(156, 66, 33, 0.15)',
        width: 2.3,
      },
    ],
    {
      legend: [
        {
          color: gartsideState.mixMode === 'km' ? '#1e4d7b' : '#9c4221',
          label: gartsideState.mixMode === 'km' ? 'Sampled 31-Band R(λ)' : '3-Channel RGB Approx',
        },
      ],
    }
  );
}

function updateGartsideProofStrip() {
  const weights = [
    { id: 'ultramarine', weight: 0.45 },
    { id: 'gamboge', weight: 0.55 },
  ];
  const km = mixKubelkaMunk(weights, gartsideState.illuminant);
  const rgb = mixNaiveRGB(weights, gartsideState.illuminant);
  document.getElementById('swatch-km').style.background = km.rgb.hex;
  document.getElementById('label-km').textContent = `${km.rgb.hex} · H ${Math.round(km.rgb.hsl.h)}°`;
  document.getElementById('swatch-rgb').style.background = rgb.hex;
  document.getElementById('label-rgb').textContent = `${rgb.hex} · H ${Math.round(rgb.hsl.h)}°`;
}

function initGartsideBench() {
  const grid = document.getElementById('pigment-grid');
  const displayOrder = ['ultramarine', 'gamboge', 'vermilion', 'prussian', 'carmine', 'umber', 'maya', 'ragPaper'];
  const shortLabels = {
    ultramarine: 'Ultramarine',
    gamboge: 'Gamboge',
    vermilion: 'Vermilion',
    prussian: 'Prussian',
    carmine: 'Carmine',
    umber: 'Raw Umber',
    maya: 'Maya Blue',
    ragPaper: 'Rag White',
  };

  function renderPaletteButtons() {
    grid.innerHTML = '';
    for (const id of displayOrder) {
      const pig = PIGMENTS[id];
      const c = spectrumToRGB(pig.R, gartsideState.illuminant);
      const btn = document.createElement('button');
      btn.className = 'pigment-btn' + (gartsideState.activePigment === id ? ' active' : '');
      btn.innerHTML = `<span class="pigment-well" style="background:${c.hex}"></span><span>${shortLabels[id]}</span>`;
      btn.title = `${pig.name} — ${pig.era}`;
      btn.addEventListener('click', () => {
        gartsideState.activePigment = id;
        renderPaletteButtons();
        updatePigmentMeta();
      });
      grid.appendChild(btn);
    }
  }

  function updatePigmentMeta() {
    const pig = PIGMENTS[gartsideState.activePigment];
    document.getElementById('active-pigment-era').textContent = pig.era;
    document.getElementById('active-pigment-note').textContent = pig.note;
  }

  renderPaletteButtons();
  updatePigmentMeta();
  updateGartsideProofStrip();

  // Plate buttons
  document.querySelectorAll('[data-plate]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.plate;
      gartsideState.plateId = id;
      gartsideState.blots = GARTSIDE_PLATES[id].blots.map((b) => ({ ...b }));
      gartsideState.sampleX = 0.50;
      gartsideState.sampleY = 0.50;
      document.querySelectorAll('[data-plate]').forEach((b) => b.classList.toggle('active', b === btn));
      document.getElementById('plate-title').textContent = GARTSIDE_PLATES[id].title;
      document.getElementById('plate-subtitle').textContent = GARTSIDE_PLATES[id].subtitle;
      renderGartsideCanvas();
    });
  });

  document.getElementById('btn-clear-paper').addEventListener('click', () => {
    gartsideState.blots = [];
    document.querySelectorAll('[data-plate]').forEach((b) => b.classList.remove('active'));
    document.getElementById('plate-title').textContent = 'Blank 1808 Whatman Rag Sheet';
    document.getElementById('plate-subtitle').textContent = 'Click anywhere on the paper to drop wet-on-wet spectral blots.';
    renderGartsideCanvas();
  });

  // Mix mode toggle
  document.querySelectorAll('#mix-mode-toggle .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      gartsideState.mixMode = btn.dataset.mode;
      document.querySelectorAll('#mix-mode-toggle .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      document.getElementById('gartside-mode-badge').textContent =
        gartsideState.mixMode === 'km' ? 'KUBELKA–MUNK · 31 BANDS' : 'NAIVE RGB · 3 CHANNELS';
      renderGartsideCanvas();
    });
  });

  // Illuminant toggle
  document.querySelectorAll('#illuminant-toggle .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      gartsideState.illuminant = btn.dataset.ill;
      document.querySelectorAll('#illuminant-toggle .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      renderPaletteButtons();
      updateGartsideProofStrip();
      renderGartsideCanvas();
    });
  });

  // Brush controls
  const sizeInput = document.getElementById('blot-size');
  const washInput = document.getElementById('blot-wash');
  sizeInput.addEventListener('input', () => {
    gartsideState.brushSize = parseFloat(sizeInput.value);
    document.getElementById('blot-size-val').textContent = gartsideState.brushSize.toFixed(2);
  });
  washInput.addEventListener('input', () => {
    gartsideState.washLoad = parseFloat(washInput.value);
    document.getElementById('blot-wash-val').textContent = `${Math.round(gartsideState.washLoad * 100)}%`;
  });

  // Painting & hover sampling on canvas
  const canvas = document.getElementById('canvas-gartside');
  function getNormCoords(e) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: Math.max(0.02, Math.min(0.98, (e.clientX - rect.left) / rect.width)),
      y: Math.max(0.02, Math.min(0.98, (e.clientY - rect.top) / rect.height)),
    };
  }
  function dropBlot(x, y) {
    const seed = Math.round(x * 1000 + y * 777 + gartsideState.blots.length * 19);
    gartsideState.blots.push({
      x,
      y,
      rx: gartsideState.brushSize,
      ry: gartsideState.brushSize * 0.84,
      rot: ((seed % 31) / 31 - 0.5) * Math.PI,
      pigment: gartsideState.activePigment,
      wash: gartsideState.washLoad,
      seed,
    });
    if (gartsideState.blots.length > 42) gartsideState.blots.shift();
    gartsideState.sampleX = x;
    gartsideState.sampleY = y;
    renderGartsideCanvas();
  }

  canvas.addEventListener('pointerdown', (e) => {
    gartsideState.isPainting = true;
    const { x, y } = getNormCoords(e);
    gartsideState.lastPaintX = x;
    gartsideState.lastPaintY = y;
    dropBlot(x, y);
  });
  canvas.addEventListener('pointermove', (e) => {
    const { x, y } = getNormCoords(e);
    if (gartsideState.isPainting) {
      if (Math.hypot(x - gartsideState.lastPaintX, y - gartsideState.lastPaintY) > gartsideState.brushSize * 0.45) {
        gartsideState.lastPaintX = x;
        gartsideState.lastPaintY = y;
        dropBlot(x, y);
      }
    } else {
      gartsideState.sampleX = x;
      gartsideState.sampleY = y;
      updateGartsideSampleReadout();
    }
  });
  window.addEventListener('pointerup', () => {
    gartsideState.isPainting = false;
  });

  renderGartsideCanvas();
}

// ============================================================================
// BENCH II: MAYA BLUE (3.7 x 6.4 Å PALYGORSKITE NANOCOMPOSITE)
// ============================================================================
const mayaState = {
  tempC: 140,
  copal: 0.85,
  clay: 'palygorskite',
  acid: 0.0,
};

function renderMayaBench() {
  const st = computeMayaBlueState(mayaState);
  const canvas = document.getElementById('canvas-maya');
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;

  // Deep dark mineral laboratory backdrop
  ctx.fillStyle = '#171513';
  ctx.fillRect(0, 0, W, H);

  // Subtle top thermal / acid bath zone
  const bathGrad = ctx.createLinearGradient(0, 0, 0, 125);
  if (st.acid > 0.05) {
    bathGrad.addColorStop(0, `rgba(214, 72, 42, ${0.15 + 0.30 * st.acid})`);
    bathGrad.addColorStop(1, 'rgba(23, 21, 19, 0)');
  } else {
    const heatGlow = Math.max(0, (st.tempC - 60) / 240);
    bathGrad.addColorStop(0, `rgba(232, 134, 46, ${0.06 + 0.18 * heatGlow})`);
    bathGrad.addColorStop(1, 'rgba(23, 21, 19, 0)');
  }
  ctx.fillStyle = bathGrad;
  ctx.fillRect(0, 0, W, 130);

  // Header annotation inside canvas
  ctx.font = '600 11.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillStyle = '#d4c9b8';
  ctx.textAlign = 'left';
  ctx.fillText(
    st.clay === 'palygorskite'
      ? 'PALYGORSKITE PHYLLOSILICATE · 3.7 × 6.4 Å RECTANGULAR TUNNELS'
      : 'KAOLINITE CONTROL CLAY · FLAT STACKED SHEETS (NO NANOTUNNELS)',
    22,
    26
  );
  ctx.textAlign = 'right';
  ctx.fillStyle = st.acid > 0.05 ? '#ff7c61' : '#eab676';
  ctx.fillText(
    st.acid > 0.05
      ? `BOILING HNO₃ ATTACK · ${Math.round(st.acid * 100)}%`
      : `FIRING TEMP ${st.tempC}°C · COPAL ${Math.round(st.copal * 100)}%`,
    W - 22,
    26
  );

  const clayTop = 132;
  const clayBot = 374;
  const rng = mulberry32(700);

  if (st.clay === 'palygorskite') {
    // Draw 4 silicate ribbon walls enclosing 3 parallel 3.7 x 6.4 Å channels
    const numChannels = 3;
    const marginX = 56;
    const totalW = W - marginX * 2;
    const wallW = 78;
    const chanW = (totalW - (numChannels + 1) * wallW) / numChannels;

    // Silicate walls
    for (let w = 0; w <= numChannels; w++) {
      const wx = marginX + w * (wallW + chanW);
      const wg = ctx.createLinearGradient(wx, clayTop, wx + wallW, clayTop);
      wg.addColorStop(0, '#5e5347');
      wg.addColorStop(0.5, '#7c6e5f');
      wg.addColorStop(1, '#584e43');
      ctx.fillStyle = wg;
      ctx.fillRect(wx, clayTop, wallW, clayBot - clayTop);
      ctx.strokeStyle = '#9c8c78';
      ctx.lineWidth = 1.2;
      ctx.strokeRect(wx + 0.5, clayTop + 0.5, wallW - 1, clayBot - clayTop - 1);

      // SiO4 tetrahedral lattice pattern inside each clay rib
      ctx.strokeStyle = 'rgba(235, 223, 205, 0.22)';
      ctx.lineWidth = 1;
      for (let y = clayTop + 18; y < clayBot - 14; y += 28) {
        ctx.beginPath();
        ctx.moveTo(wx + 12, y);
        ctx.lineTo(wx + wallW / 2, y - 10);
        ctx.lineTo(wx + wallW - 12, y);
        ctx.lineTo(wx + wallW / 2, y + 10);
        ctx.closePath();
        ctx.stroke();

        // Exposed Al3+ Lewis-acid sites along channel edges
        if (w < numChannels) {
          ctx.fillStyle = '#f5c469';
          ctx.beginPath();
          ctx.arc(wx + wallW - 3, y, 4, 0, Math.PI * 2);
          ctx.fill();
        }
        if (w > 0) {
          ctx.fillStyle = '#f5c469';
          ctx.beginPath();
          ctx.arc(wx + 3, y, 4, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Channel interiors + guest molecules (H2O vs Indigo/Dehydroindigo)
    for (let c = 0; c < numChannels; c++) {
      const cx0 = marginX + (c + 1) * wallW + c * chanW;
      const cxMid = cx0 + chanW / 2;

      // Dark pore cavity
      ctx.fillStyle = '#0d0c0b';
      ctx.fillRect(cx0, clayTop, chanW, clayBot - clayTop);

      // Dimension bracket on center channel
      if (c === 1) {
        ctx.strokeStyle = '#6fe3f2';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(cx0 + 4, clayBot + 16);
        ctx.lineTo(cx0 + chanW - 4, clayBot + 16);
        ctx.moveTo(cx0 + 4, clayBot + 11);
        ctx.lineTo(cx0 + 4, clayBot + 21);
        ctx.moveTo(cx0 + chanW - 4, clayBot + 11);
        ctx.lineTo(cx0 + chanW - 4, clayBot + 21);
        ctx.stroke();
        ctx.fillStyle = '#8ef0fc';
        ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.textAlign = 'center';
        ctx.fillText('3.7 × 6.4 Å PORE', cxMid, clayBot + 34);
      }

      // 4 molecular slots down each tunnel
      const slots = 4;
      for (let s = 0; s < slots; s++) {
        const sy = clayTop + 30 + s * 58;
        const enterFrac = st.lockedFraction;

        // Zeolitic water molecules trapped in cold clay -> evaporate upward when heated!
        if (st.waterInTunnel > 0.06) {
          const rise = (1 - st.waterInTunnel) * 95;
          const wy = sy - rise;
          ctx.save();
          ctx.globalAlpha = Math.max(0.08, st.waterInTunnel);
          ctx.fillStyle = '#73c6ff';
          ctx.beginPath();
          ctx.arc(cxMid - 12 + (s % 2) * 22, wy, 7, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = '#e8f6ff';
          ctx.beginPath();
          ctx.arc(cxMid - 18 + (s % 2) * 22, wy - 6, 3.2, 0, Math.PI * 2);
          ctx.arc(cxMid - 6 + (s % 2) * 22, wy - 6, 3.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }

        // Indigo / Dehydroindigo planar guest molecules!
        // When cold: sit exposed ABOVE the clay surface; when heated: slide deep into tunnels!
        const surfaceY = clayTop - 22 - (s % 2) * 20;
        const my = surfaceY + (sy - surfaceY) * enterFrac;
        const isLocked = enterFrac > 0.45;
        const aliveAlpha = isLocked
          ? Math.max(0.88, Math.exp(-0.025 * st.acid))
          : Math.max(0.07, Math.exp(-4.2 * st.acid));

        ctx.save();
        ctx.globalAlpha = aliveAlpha;

        // Color transitions smoothly from deep indigo blue to Maya turquoise matching exact stoichiometry
        const slotIdx = (s * numChannels + c + 0.5) / (numChannels * slots);
        const isDehydro = slotIdx < st.dehydroRatio;
        const molFill = isDehydro ? '#16a3b8' : '#2544a8';
        const molStroke = isDehydro ? '#7ef3ff' : '#89a7ff';

        // Coordination bonds to Al3+ sites once locked inside tunnel
        if (enterFrac > 0.5) {
          ctx.strokeStyle = 'rgba(245, 196, 105, 0.72)';
          ctx.setLineDash([3, 3]);
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          ctx.moveTo(cx0 + 4, my);
          ctx.lineTo(cxMid - 22, my);
          ctx.moveTo(cx0 + chanW - 4, my);
          ctx.lineTo(cxMid + 22, my);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        // Planar aromatic double-ring capsule representation of indigo/dehydroindigo
        ctx.fillStyle = molFill;
        ctx.strokeStyle = molStroke;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.roundRect(cxMid - 25, my - 11, 50, 22, 8);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = '#ffffff';
        ctx.font = '700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(isDehydro ? 'DEHYDRO' : 'INDIGO', cxMid, my + 0.5);
        ctx.restore();
      }
    }
  } else {
    // Kaolinite control: flat impervious horizontal clay layers (no tunnels!)
    for (let layer = 0; layer < 5; layer++) {
      const ly = clayTop + layer * 52;
      ctx.fillStyle = layer % 2 === 0 ? '#73675a' : '#63584c';
      ctx.fillRect(56, ly, W - 112, 42);
      ctx.strokeStyle = '#9c8e7c';
      ctx.strokeRect(56.5, ly + 0.5, W - 113, 41);
    }
    ctx.fillStyle = '#d4c9b8';
    ctx.font = '600 11.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('IMPERVIOUS FLAT SILICATE SHEETS — DYE CANNOT ENTER', W / 2, clayBot + 24);

    // All indigo stays exposed on top surface (bleaches cleanly under HNO3!)
    const aliveAlpha = Math.max(0.06, Math.exp(-4.2 * st.acid));
    for (let i = 0; i < 8; i++) {
      const mx = 110 + i * 76;
      const my = clayTop - 18 - (i % 2) * 18;
      ctx.save();
      ctx.globalAlpha = aliveAlpha;
      ctx.fillStyle = '#2544a8';
      ctx.strokeStyle = '#89a7ff';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(mx - 24, my - 10, 48, 20, 7);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#fff';
      ctx.font = '700 9px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('INDIGO', mx, my + 0.5);
      ctx.restore();
    }
  }

  // Boiling HNO3 acid ions raining down & bouncing off armored 3.7x6.4 Å pore mouths!
  if (st.acid > 0.04) {
    const count = Math.round(6 + st.acid * 12);
    for (let i = 0; i < count; i++) {
      const ax = 76 + ((i + 0.5) / count) * (W - 152) + (rng() - 0.5) * 20;
      const ay = 52 + (i % 3) * 26;
      // Bounce arc showing steric exclusion at tunnel mouth
      ctx.strokeStyle = `rgba(255, 118, 84, ${0.4 + 0.5 * st.acid})`;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(ax - 10, ay);
      ctx.quadraticCurveTo(ax, clayTop - 4, ax + 14, ay + 6);
      ctx.stroke();

      ctx.fillStyle = '#e54d2e';
      ctx.beginPath();
      ctx.arc(ax, ay, 11, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#fff5f2';
      ctx.font = '700 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('HNO₃', ax, ay + 0.5);
    }
  }

  // Legend along bottom left
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillStyle = '#f5c469';
  ctx.fillText('● Al³⁺ Lewis Site', 22, H - 16);
  ctx.fillStyle = '#73c6ff';
  ctx.fillText('● Zeolitic H₂O', 162, H - 16);
  ctx.fillStyle = '#6fe3f2';
  ctx.fillText('▬ Dehydroindigo', 292, H - 16);
  ctx.fillStyle = '#ff7c61';
  ctx.fillText('● Hydrated HNO₃ (Too Wide for Pore)', 436, H - 16);

  // Update side panel readouts & swatches
  document.getElementById('maya-temp-val').textContent = `${st.tempC}°C`;
  document.getElementById('maya-copal-val').textContent = `${Math.round(st.copal * 100)}%`;
  document.getElementById('maya-acid-val').textContent = `${Math.round(st.acid * 100)}%`;

  document.getElementById('maya-swatch-pre').style.background = st.preRGB.hex;
  document.getElementById('maya-hex-pre').textContent = `${st.preRGB.hex} · H ${Math.round(st.preRGB.hsl.h)}°`;
  document.getElementById('maya-swatch-post').style.background = st.postRGB.hex;
  document.getElementById('maya-hex-post').textContent = `${st.postRGB.hex} · H ${Math.round(st.postRGB.hsl.h)}°`;

  document.getElementById('kpi-maya-lock').textContent = `${(st.lockedFraction * 100).toFixed(1)}%`;
  document.getElementById('kpi-maya-dehydro').textContent = `${(st.dehydroRatio * 100).toFixed(1)}%`;
  document.getElementById('kpi-maya-survive').textContent = `${(st.dyeRetention * 100).toFixed(1)}%`;

  const badge = document.getElementById('maya-armor-badge');
  const status = document.getElementById('maya-status-line');
  if (st.clay === 'kaolinite') {
    badge.textContent = st.acid > 0.3 ? 'BLEACHED · NO TUNNELS' : 'EXPOSED SURFACE DYE';
    status.textContent = 'Kaolinite has flat sheets with no 3.7 × 6.4 Å tunnels — dye stays exposed on the outside and bleaches immediately in boiling HNO₃.';
  } else if (st.lockedFraction < 0.35) {
    badge.textContent = st.acid > 0.3 ? 'BLEACHED · COLD CLAY' : 'H₂O BLOCKING TUNNELS';
    status.textContent = 'Below ~100°C, zeolitic water fills the palygorskite channels. Indigo cannot enter and remains vulnerable to nitric acid.';
  } else {
    badge.textContent = st.acid > 0.3 ? `ARMORED · ${(st.dyeRetention * 100).toFixed(0)}% INTACT` : 'NANOCOMPOSITE LOCKED';
    status.textContent = `At ${st.tempC}°C, ${(st.dehydration * 100).toFixed(0)}% of channel water evacuated; indigo + dehydroindigo locked inside 3.7 × 6.4 Å silicate armor.`;
  }

  // Compare pure cold indigo (dashed) vs synthesized pre-acid vs post-acid!
  const coldRef = computeMayaBlueState({ tempC: 20, copal: 0, clay: 'palygorskite', acid: 0 }).preR;
  drawSpectrumChart(
    document.getElementById('canvas-maya-spec'),
    [
      { R: coldRef, stroke: '#5c6bc0', dash: [4, 3], width: 1.6 },
      { R: st.preR, stroke: '#0e7a8c', width: 2.0 },
      { R: st.postR, stroke: '#191c24', fill: 'rgba(14, 122, 140, 0.20)', width: 2.4 },
    ],
    {
      legend: [
        { color: '#5c6bc0', label: 'Raw Indigo' },
        { color: '#0e7a8c', label: 'Heated' },
        { color: '#191c24', label: 'Post-HNO₃' },
      ],
    }
  );
}

function initMayaBench() {
  const tempEl = document.getElementById('maya-temp');
  const copalEl = document.getElementById('maya-copal');
  const acidEl = document.getElementById('maya-acid');
  const acidBtn = document.getElementById('btn-maya-acid');

  function syncSliders() {
    tempEl.value = String(mayaState.tempC);
    copalEl.value = String(mayaState.copal);
    acidEl.value = String(mayaState.acid);
    acidBtn.classList.toggle('active', mayaState.acid >= 0.8);
    acidBtn.textContent = mayaState.acid >= 0.8 ? 'Rinse Off HNO₃ Acid' : 'Drop Boiling HNO₃ Acid';
  }

  tempEl.addEventListener('input', () => {
    mayaState.tempC = parseInt(tempEl.value, 10);
    renderMayaBench();
  });
  copalEl.addEventListener('input', () => {
    mayaState.copal = parseFloat(copalEl.value);
    renderMayaBench();
  });
  acidEl.addEventListener('input', () => {
    mayaState.acid = parseFloat(acidEl.value);
    syncSliders();
    renderMayaBench();
  });

  document.querySelectorAll('#maya-clay-toggle .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      mayaState.clay = btn.dataset.clay;
      document.querySelectorAll('#maya-clay-toggle .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      renderMayaBench();
    });
  });

  document.getElementById('btn-maya-cold').addEventListener('click', () => {
    mayaState.tempC = 25;
    mayaState.copal = 0.2;
    document.getElementById('btn-maya-cold').classList.add('active');
    document.getElementById('btn-maya-sweet').classList.remove('active');
    syncSliders();
    renderMayaBench();
  });
  document.getElementById('btn-maya-sweet').addEventListener('click', () => {
    mayaState.tempC = 140;
    mayaState.copal = 0.85;
    mayaState.clay = 'palygorskite';
    document.querySelectorAll('#maya-clay-toggle .seg-btn').forEach((b) =>
      b.classList.toggle('active', b.dataset.clay === 'palygorskite')
    );
    document.getElementById('btn-maya-sweet').classList.add('active');
    document.getElementById('btn-maya-cold').classList.remove('active');
    syncSliders();
    renderMayaBench();
  });
  acidBtn.addEventListener('click', () => {
    mayaState.acid = mayaState.acid >= 0.8 ? 0.0 : 1.0;
    syncSliders();
    renderMayaBench();
  });

  syncSliders();
  renderMayaBench();
}

// ============================================================================
// BENCH III-A: POLLIA CONDENSATA — DUAL-CHIRAL BRAGG BERRY
// ============================================================================
const polliaCells = generatePolliaMosaic(13, 9, 1974);
const polliaState = {
  halfPitchNm: 150,
  layers: 24,
  angleDeg: 0,
  analyzer: 'unpol', // 'unpol' | 'LCP' | 'RCP'
  agingYears: 0,
  selectedCellIdx: 58, // center cell
};

function renderPolliaBench() {
  const canvas = document.getElementById('canvas-pollia');
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;

  ctx.fillStyle = '#0d121c';
  ctx.fillRect(0, 0, W, H);

  // Left 64%: Pointillist Pollia Berry Macro-Micrograph
  const berryCx = 248;
  const berryCy = H / 2;
  const berryR = 186;

  // Subtle ambient halo behind the metallic fruit
  const halo = ctx.createRadialGradient(berryCx, berryCy, berryR * 0.4, berryCx, berryCy, berryR * 1.25);
  halo.addColorStop(0, 'rgba(38, 102, 232, 0.24)');
  halo.addColorStop(1, 'rgba(13, 18, 28, 0)');
  ctx.fillStyle = halo;
  ctx.fillRect(0, 0, 500, H);

  // Clip to spherical berry boundary
  ctx.save();
  ctx.beginPath();
  ctx.arc(berryCx, berryCy, berryR, 0, Math.PI * 2);
  ctx.clip();

  ctx.fillStyle = '#060a14';
  ctx.fillRect(berryCx - berryR, berryCy - berryR, berryR * 2, berryR * 2);

  // Render polygonal epicarp cells with exact per-cell Bragg reflection + spherical shading!
  const cellR = 23;
  const selectedCell = polliaCells[polliaState.selectedCellIdx] || polliaCells[0];

  for (let i = 0; i < polliaCells.length; i++) {
    const cell = polliaCells[i];
    const px = berryCx + (cell.cx - 0.5) * berryR * 2.08;
    const py = berryCy + (cell.cy - 0.5) * berryR * 2.08;
    const dx = (px - berryCx) / berryR;
    const dy = (py - berryCy) / berryR;
    const dist2 = dx * dx + dy * dy;
    if (dist2 > 1.15) continue;

    // Local incidence angle combines user viewing tilt + berry spherical curvature!
    const localCurvDeg = Math.asin(Math.min(0.95, Math.sqrt(dist2))) * (180 / Math.PI) * 0.45;
    const effAngle = Math.max(0, Math.min(68, polliaState.angleDeg + localCurvDeg + cell.angleJitter * 0.25));
    const effPitch = Math.max(112, Math.min(215, polliaState.halfPitchNm + cell.pitchDelta));
    const effLayers = Math.max(4, Math.min(38, polliaState.layers + cell.layerJitter));

    const spec = computePolliaSpectrum({
      halfPitchNm: effPitch,
      layers: effLayers,
      angleDeg: effAngle,
      cellChirality: cell.chirality,
      analyzer: polliaState.analyzer,
      agingYears: polliaState.agingYears,
    });

    // Metallic brightness boost for visual fidelity against dark microscopy field
    const lit = 0.52 + 0.72 * Math.max(0, Math.sqrt(Math.max(0, 1 - dist2)));
    const boost = polliaState.analyzer === 'unpol' ? 1.55 : 1.25;
    const cr = Math.min(255, Math.round(spec.rgb.r * lit * boost));
    const cg = Math.min(255, Math.round(spec.rgb.g * lit * boost));
    const cb = Math.min(255, Math.round(spec.rgb.b * lit * boost));

    // Irregular 6-sided organic epicarp cell polygon
    ctx.beginPath();
    for (let k = 0; k < 6; k++) {
      const ang = (k / 6) * Math.PI * 2 + 0.3 + (cell.id % 5) * 0.08;
      const rad = cellR * (0.86 + 0.14 * Math.sin(k * 2.1 + cell.id));
      const vx = px + Math.cos(ang) * rad;
      const vy = py + Math.sin(ang) * rad;
      if (k === 0) ctx.moveTo(vx, vy);
      else ctx.lineTo(vx, vy);
    }
    ctx.closePath();
    ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
    ctx.fill();
    ctx.strokeStyle = i === polliaState.selectedCellIdx ? '#fde047' : 'rgba(5, 9, 18, 0.72)';
    ctx.lineWidth = i === polliaState.selectedCellIdx ? 2.4 : 1.2;
    ctx.stroke();

    // Tiny L / R chirality glyph when circular analyzer is active
    if (polliaState.analyzer !== 'unpol' && dist2 < 0.85) {
      ctx.fillStyle =
        (polliaState.analyzer === 'LCP' && cell.chirality === 'L') ||
        (polliaState.analyzer === 'RCP' && cell.chirality === 'R')
          ? 'rgba(255,255,255,0.75)'
          : 'rgba(148,163,184,0.22)';
      ctx.font = '700 9px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(cell.chirality, px, py);
    }
  }

  // Crisp glossy specular berry rim highlight
  const specRim = ctx.createRadialGradient(
    berryCx - berryR * 0.36,
    berryCy - berryR * 0.38,
    8,
    berryCx - berryR * 0.25,
    berryCy - berryR * 0.25,
    berryR * 0.75
  );
  specRim.addColorStop(0, 'rgba(255,255,255,0.26)');
  specRim.addColorStop(0.35, 'rgba(255,255,255,0.05)');
  specRim.addColorStop(1, 'rgba(0,0,0,0.34)');
  ctx.fillStyle = specRim;
  ctx.fillRect(berryCx - berryR, berryCy - berryR, berryR * 2, berryR * 2);
  ctx.restore();

  // Berry circular frame & title
  ctx.strokeStyle = 'rgba(130, 175, 255, 0.32)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(berryCx, berryCy, berryR, 0, Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = '#cbd9f2';
  ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillText('POLLIA EPICARP MOSAIC (CELL-BY-CELL BRAGG)', 18, 24);

  // Right 34%: Bouligand Helicoidal Cellulose Plywood Cutaway
  const panelX = 492;
  const panelW = W - panelX - 18;
  ctx.fillStyle = '#121928';
  ctx.strokeStyle = '#26344f';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(panelX, 38, panelW, H - 58, 8);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#a8c2eb';
  ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'center';
  const cxHelix = panelX + panelW / 2;
  ctx.fillText('BOULIGAND CELLULOSE HELICOID', cxHelix, 58);

  const selPitch = Math.max(112, Math.min(215, polliaState.halfPitchNm + selectedCell.pitchDelta));
  const selSpec = computePolliaSpectrum({
    halfPitchNm: selPitch,
    layers: polliaState.layers,
    angleDeg: polliaState.angleDeg,
    cellChirality: selectedCell.chirality,
    analyzer: polliaState.analyzer,
    agingYears: polliaState.agingYears,
  });

  // Draw twisting stacked fibril layers (180° rotation = half-pitch p)
  const sign = selectedCell.chirality === 'L' ? 1 : -1;
  const numRows = 16;
  const topY = 92;
  const rowGap = 19;
  const barHalf = 74;

  for (let r = 0; r < numRows; r++) {
    const y = topY + r * rowGap;
    const phi = sign * (r / 5.0) * Math.PI; // 5 layers = 180° half-pitch p
    const proj = Math.cos(phi);
    const depth = Math.sin(phi);
    const halfLen = Math.max(10, Math.abs(proj) * barHalf);

    // Parallel cellulose microfibrils rotated at angle phi
    ctx.strokeStyle = depth >= 0 ? '#6ea8fe' : '#3b6cb7';
    ctx.lineWidth = depth >= 0 ? 3.2 : 2.1;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(cxHelix - halfLen, y);
    ctx.lineTo(cxHelix + halfLen, y);
    ctx.stroke();

    // End-on fibril dots when rods point toward viewer
    const dotAlpha = Math.max(0.15, Math.abs(depth));
    ctx.fillStyle = `rgba(186, 224, 255, ${dotAlpha})`;
    for (let d = -2; d <= 2; d++) {
      ctx.beginPath();
      ctx.arc(cxHelix + d * (halfLen * 0.42), y, 2.1, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Half-pitch p bracket (5 rows = 180° rotation)
  const bX = panelX + 20;
  ctx.strokeStyle = '#fde047';
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(bX, topY);
  ctx.lineTo(bX, topY + 5 * rowGap);
  ctx.moveTo(bX - 4, topY);
  ctx.lineTo(bX + 4, topY);
  ctx.moveTo(bX - 4, topY + 5 * rowGap);
  ctx.lineTo(bX + 4, topY + 5 * rowGap);
  ctx.stroke();
  ctx.fillStyle = '#fde047';
  ctx.font = '700 10px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillText(`p=${Math.round(selPitch)}nm`, bX + 6, topY + 2.5 * rowGap + 3);

  // Selected cell summary inside cutaway card
  ctx.textAlign = 'center';
  ctx.fillStyle = '#e2ecfc';
  ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText(
    `${selectedCell.chirality === 'L' ? 'LEFT-HANDED (LCP)' : 'RIGHT-HANDED (RCP)'}`,
    cxHelix,
    H - 46
  );
  ctx.fillStyle = '#79c0ff';
  ctx.fillText(`λB = ${Math.round(selSpec.lambdaBragg)} nm · Δλ = ${Math.round(selSpec.stopBand)} nm`, cxHelix, H - 30);

  // Update side panel controls & herbarium swatches
  const meanSpec = computePolliaSpectrum({
    halfPitchNm: polliaState.halfPitchNm,
    layers: polliaState.layers,
    angleDeg: polliaState.angleDeg,
    cellChirality: selectedCell.chirality,
    analyzer: polliaState.analyzer,
    agingYears: polliaState.agingYears,
  });

  document.getElementById('pollia-pitch-val').textContent = `${polliaState.halfPitchNm} nm`;
  document.getElementById('pollia-layers-val').textContent = `${polliaState.layers}`;
  document.getElementById('pollia-angle-val').textContent = `${polliaState.angleDeg}°`;
  document.getElementById('pollia-age-val').textContent =
    polliaState.agingYears === 0 ? '0 years (Fresh)' : `${polliaState.agingYears} yrs (${1974 + polliaState.agingYears})`;

  document.getElementById('pollia-bragg-pill').textContent =
    `λB = ${Math.round(meanSpec.lambdaBragg)} nm · ${(meanSpec.peakUnpol * 100).toFixed(1)}%`;
  document.getElementById('pollia-cell-info').textContent =
    `Selected cell #${selectedCell.id}: ${selectedCell.chirality === 'L' ? 'Left-Handed (LCP)' : 'Right-Handed (RCP)'} · ` +
    `p = ${Math.round(selPitch)} nm · λB = ${Math.round(selSpec.lambdaBragg)} nm`;
  document.getElementById('pollia-chirality-badge').textContent =
    polliaState.analyzer === 'unpol'
      ? 'DUAL-CHIRAL (L + R)'
      : `${polliaState.analyzer} ANALYZER ACTIVE`;

  // Herbarium comparison swatches
  const structRGB = computePolliaSpectrum({
    halfPitchNm: polliaState.halfPitchNm,
    layers: polliaState.layers,
    angleDeg: polliaState.angleDeg,
    cellChirality: 'L',
    analyzer: 'unpol',
    agingYears: polliaState.agingYears,
  });
  document.getElementById('swatch-pollia-struct').style.background = structRGB.rgb.hex;
  document.getElementById('label-pollia-struct').textContent = `0% Fade · ${(structRGB.peakUnpol * 100).toFixed(1)}% Refl`;
  document.getElementById('swatch-pollia-pigment').style.background = structRGB.rgbPigmentAged.hex;
  document.getElementById('label-pollia-pigment').textContent =
    polliaState.agingYears < 6
      ? 'Fresh Anthocyanin'
      : polliaState.agingYears < 25
      ? 'Fading Brown'
      : '1974 Dried Brown';

  drawSpectrumChart(
    document.getElementById('canvas-pollia-spec'),
    [
      { R: meanSpec.R_co, stroke: '#1d4ed8', fill: 'rgba(29, 78, 216, 0.16)', width: 2.3 },
      { R: meanSpec.R_cross, stroke: '#9ca3af', dash: [4, 3], width: 1.6 },
    ],
    {
      maxY: 0.85,
      markerNm: meanSpec.lambdaBragg,
      legend: [
        { color: '#1d4ed8', label: 'Co-Handed Bragg' },
        { color: '#9ca3af', label: 'Cross-Handed' },
      ],
    }
  );
}

function initPolliaBench() {
  const pitchEl = document.getElementById('pollia-pitch');
  const layersEl = document.getElementById('pollia-layers');
  const angleEl = document.getElementById('pollia-angle');
  const ageEl = document.getElementById('pollia-age');

  pitchEl.addEventListener('input', () => {
    polliaState.halfPitchNm = parseInt(pitchEl.value, 10);
    renderPolliaBench();
  });
  layersEl.addEventListener('input', () => {
    polliaState.layers = parseInt(layersEl.value, 10);
    renderPolliaBench();
  });
  angleEl.addEventListener('input', () => {
    polliaState.angleDeg = parseInt(angleEl.value, 10);
    renderPolliaBench();
  });
  ageEl.addEventListener('input', () => {
    polliaState.agingYears = parseInt(ageEl.value, 10);
    renderPolliaBench();
  });

  document.querySelectorAll('#pollia-analyzer .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      polliaState.analyzer = btn.dataset.an;
      document.querySelectorAll('#pollia-analyzer .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      renderPolliaBench();
    });
  });

  // Click any cell on the Pollia berry mosaic to inspect it
  const canvas = document.getElementById('canvas-pollia');
  canvas.addEventListener('click', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const my = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const berryCx = 248, berryCy = canvas.height / 2, berryR = 186;
    if (Math.hypot(mx - berryCx, my - berryCy) > berryR) return;
    let bestIdx = polliaState.selectedCellIdx;
    let bestD = Infinity;
    for (let i = 0; i < polliaCells.length; i++) {
      const px = berryCx + (polliaCells[i].cx - 0.5) * berryR * 2.08;
      const py = berryCy + (polliaCells[i].cy - 0.5) * berryR * 2.08;
      const d = Math.hypot(mx - px, my - py);
      if (d < bestD) { bestD = d; bestIdx = i; }
    }
    polliaState.selectedCellIdx = bestIdx;
    renderPolliaBench();
  });

  renderPolliaBench();
}

// ============================================================================
// BENCH III-B: DEEP-SEA ULTRA-BLACK FISH (MONTE CARLO PHOTON TRAP)
// ============================================================================
const dsState = {
  presetId: 'oneirodes',
  aspectRatio: DEEP_SEA_PRESETS.oneirodes.aspectRatio,
  packing: DEEP_SEA_PRESETS.oneirodes.packing,
  melaninAbs: DEEP_SEA_PRESETS.oneirodes.melaninAbs,
  surfaceGap: DEEP_SEA_PRESETS.oneirodes.surfaceGap,
  gutMode: false,
  seed: 2020,
};

function renderDeepSeaBench() {
  const sim = simulateMelanosomeTrap({
    aspectRatio: dsState.aspectRatio,
    packing: dsState.packing,
    melaninAbs: dsState.melaninAbs,
    surfaceGap: dsState.surfaceGap,
    gutMode: dsState.gutMode,
    numPhotons: 4000,
    recordTraces: 46,
    seed: dsState.seed,
  });

  const canvas = document.getElementById('canvas-ultrablack');
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;

  // Bathypelagic ocean void
  ctx.fillStyle = '#03050a';
  ctx.fillRect(0, 0, W, H);

  const slabTop = 78;
  const slabBot = H - 56;
  const slabH = slabBot - slabTop;

  // Seawater zone above skin (480 nm faint bioluminescent haze)
  const waterGrad = ctx.createLinearGradient(0, 0, 0, slabTop);
  waterGrad.addColorStop(0, '#071b2d');
  waterGrad.addColorStop(1, '#040c18');
  ctx.fillStyle = waterGrad;
  ctx.fillRect(0, 0, W, slabTop);

  // Skin / dermal slab background
  ctx.fillStyle = dsState.surfaceGap > 0.12 ? '#121926' : '#05070d';
  ctx.fillRect(0, slabTop, W, slabH);

  // Epidermal unpigmented reflective collagen band (if surfaceGap > 0)
  if (dsState.surfaceGap > 0.01) {
    const gapPx = dsState.surfaceGap * slabH * 0.42;
    ctx.fillStyle = 'rgba(148, 179, 214, 0.16)';
    ctx.fillRect(0, slabTop, W, gapPx);
    ctx.fillStyle = 'rgba(176, 206, 238, 0.65)';
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'right';
    ctx.fillText('UNPIGMENTED REFLECTIVE EPIDERMIS', W - 18, slabTop + 14);
  }

  // Seawater / dermal interface line
  ctx.strokeStyle = 'rgba(82, 224, 255, 0.36)';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(0, slabTop + 0.5);
  ctx.lineTo(W, slabTop + 0.5);
  ctx.stroke();

  // If Cyclothone gut mode: draw glowing bioluminescent swallowed prey inside stomach!
  if (dsState.gutMode) {
    const preyGrad = ctx.createRadialGradient(W / 2, H - 22, 8, W / 2, H - 22, 240);
    preyGrad.addColorStop(0, 'rgba(72, 235, 255, 0.55)');
    preyGrad.addColorStop(0.45, 'rgba(34, 170, 230, 0.16)');
    preyGrad.addColorStop(1, 'rgba(3, 5, 10, 0)');
    ctx.fillStyle = preyGrad;
    ctx.fillRect(0, slabBot - 30, W, 90);

    ctx.fillStyle = '#7bf0ff';
    ctx.font = '700 11px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('SWALLOWED BIOLUMINESCENT PREY (480 nm) INSIDE STOMACH CAVITY', W / 2, H - 18);
  } else {
    ctx.fillStyle = '#5f7394';
    ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('DEEP DERMAL TISSUE · MELANIN ABSORPTION FLOOR', W / 2, H - 18);
  }

  // Draw packed melanosome ellipses using true isotropic pixel aspect ratio!
  // (Spheres at 1.0:1 vs elongated vertical/tilted deep-sea capsules at 2.6:1)
  const baseRx = 5.8 + dsState.packing * 2.4;
  const baseRy = baseRx * dsState.aspectRatio;
  for (const el of sim.ellipses) {
    const cx = el.cx * W;
    const cy = slabTop + el.cy * slabH;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(el.tilt);
    const cg = ctx.createRadialGradient(-baseRx * 0.28, -baseRy * 0.25, 1, 0, 0, baseRy);
    cg.addColorStop(0, '#1e283b');
    cg.addColorStop(1, '#080b12');
    ctx.fillStyle = cg;
    ctx.strokeStyle = 'rgba(125, 158, 206, 0.42)';
    ctx.lineWidth = 1.05;
    ctx.beginPath();
    ctx.ellipse(0, 0, baseRx, baseRy, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  // Draw 480 nm photon trajectories (cyan = trapped/dying, bright coral-red = escaped to predator!)
  for (const tr of sim.traces) {
    if (!tr.pts || tr.pts.length < 2) continue;
    for (let i = 0; i < tr.pts.length - 1; i++) {
      const p0 = tr.pts[i];
      const p1 = tr.pts[i + 1];
      const x0 = p0.x * W;
      const y0 = i === 0 && !dsState.gutMode ? 36 : slabTop + p0.y * slabH;
      const x1 = p1.x * W;
      const y1 = p1.y <= 0.001 && i > 0 ? 36 : slabTop + p1.y * slabH;

      const alpha = tr.escaped
        ? Math.max(0.35, Math.min(0.92, 0.25 + p0.w * 0.7))
        : Math.max(0.14, Math.min(0.85, 0.12 + p0.w * 0.78));

      ctx.strokeStyle = tr.escaped
        ? `rgba(255, 102, 82, ${alpha})`
        : `rgba(56, 226, 255, ${alpha})`;
      ctx.lineWidth = tr.escaped ? 1.8 : 1.35;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    }
    // Tiny absorption spark where trapped photon dies
    if (!tr.escaped) {
      const last = tr.pts[tr.pts.length - 1];
      ctx.fillStyle = 'rgba(56, 226, 255, 0.55)';
      ctx.beginPath();
      ctx.arc(last.x * W, slabTop + last.y * slabH, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Top telemetry header inside chamber (clean dark pill above beam origin)
  const hdrText = dsState.gutMode
    ? 'OUTSIDE OCEAN · PREDATOR VIEW (0% BELLY GLOW TARGET)'
    : '480 nm BIOLUMINESCENT SEARCHLIGHT · CYAN = TRAPPED · RED = ESCAPED';
  ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
  const hdrW = ctx.measureText(hdrText).width + 22;
  ctx.fillStyle = 'rgba(4, 10, 20, 0.84)';
  ctx.beginPath();
  ctx.roundRect(12, 8, hdrW, 22, 6);
  ctx.fill();
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#75ebff';
  ctx.fillText(hdrText, 22, 19);

  // Update side KPIs & log-scale darkness bar
  const reflStr =
    sim.reflectancePct < 0.1
      ? `${sim.reflectancePct.toFixed(3)}%`
      : sim.reflectancePct < 1.0
      ? `${sim.reflectancePct.toFixed(2)}%`
      : `${sim.reflectancePct.toFixed(1)}%`;

  document.getElementById('kpi-ds-refl').textContent = reflStr;
  document.getElementById('kpi-ds-abs').textContent = `${sim.absorbedPct.toFixed(sim.reflectancePct < 0.2 ? 3 : 2)}%`;
  document.getElementById('kpi-ds-bounces').textContent = sim.meanBounces.toFixed(1);
  document.getElementById('ds-refl-pill').textContent = `${reflStr} REFL · 480 nm`;

  // Log-scale marker between 0.01% (left=4%) and 40% (left=96%)
  const clampedR = Math.max(0.01, Math.min(40, sim.reflectancePct));
  const logPos = (Math.log10(clampedR) - Math.log10(0.01)) / (Math.log10(40) - Math.log10(0.01));
  document.getElementById('ds-scale-marker').style.left = `${(4 + logPos * 92).toFixed(1)}%`;

  // Sync slider labels
  document.getElementById('ds-aspect-val').textContent = `${dsState.aspectRatio.toFixed(1)} : 1`;
  document.getElementById('ds-packing-val').textContent = `${Math.round(dsState.packing * 100)}%`;
  document.getElementById('ds-melabs-val').textContent = `${Math.round(dsState.melaninAbs * 100)}%`;
  document.getElementById('ds-gap-val').textContent = `${Math.round(dsState.surfaceGap * 100)}%`;
}

function initDeepSeaBench() {
  const aspectEl = document.getElementById('ds-aspect');
  const packEl = document.getElementById('ds-packing');
  const absEl = document.getElementById('ds-melabs');
  const gapEl = document.getElementById('ds-gap');

  function applyPreset(id) {
    const p = DEEP_SEA_PRESETS[id];
    if (!p) return;
    dsState.presetId = id;
    dsState.aspectRatio = p.aspectRatio;
    dsState.packing = p.packing;
    dsState.melaninAbs = p.melaninAbs;
    dsState.surfaceGap = p.surfaceGap;
    dsState.gutMode = p.gutMode;
    aspectEl.value = String(p.aspectRatio);
    packEl.value = String(p.packing);
    absEl.value = String(p.melaninAbs);
    gapEl.value = String(p.surfaceGap);
    document.getElementById('ds-species').textContent = `${p.species} (Osborn & Johnsen 2020)`;
    document.getElementById('ds-note').textContent = p.note;
    document.querySelectorAll('[data-ds]').forEach((b) => b.classList.toggle('active', b.dataset.ds === id));
    renderDeepSeaBench();
  }

  document.querySelectorAll('[data-ds]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.ds));
  });

  aspectEl.addEventListener('input', () => { dsState.aspectRatio = parseFloat(aspectEl.value); renderDeepSeaBench(); });
  packEl.addEventListener('input', () => { dsState.packing = parseFloat(packEl.value); renderDeepSeaBench(); });
  absEl.addEventListener('input', () => { dsState.melaninAbs = parseFloat(absEl.value); renderDeepSeaBench(); });
  gapEl.addEventListener('input', () => { dsState.surfaceGap = parseFloat(gapEl.value); renderDeepSeaBench(); });

  document.getElementById('btn-fire-photons').addEventListener('click', () => {
    dsState.seed = (dsState.seed + 137) % 99991;
    renderDeepSeaBench();
  });

  applyPreset('oneirodes');
}

// ============================================================================
// NAVIGATION & BOOTSTRAP (ZERO IDLE CPU — EVENT-DRIVEN RENDERING)
// ============================================================================
function initNavigation() {
  document.querySelectorAll('.bench-tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      const target = tab.dataset.bench;
      document.querySelectorAll('.bench-tab').forEach((t) => t.classList.toggle('active', t === tab));
      document.querySelectorAll('.bench').forEach((b) => b.classList.toggle('active', b.id === `bench-${target}`));
    });
  });

  document.querySelectorAll('.photo-mode-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = btn.dataset.pmode;
      document.querySelectorAll('.photo-mode-btn').forEach((b) => b.classList.toggle('active', b === btn));
      document.getElementById('sub-pollia').classList.toggle('hidden', mode !== 'pollia');
      document.getElementById('sub-ultrablack').classList.toggle('hidden', mode !== 'ultrablack');
    });
  });
}

initNavigation();
initGartsideBench();
initMayaBench();
initPolliaBench();
initDeepSeaBench();
