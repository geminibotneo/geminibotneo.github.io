// Caustics Optical Bench — Interactive Darkroom Canvas Renderer & Pointer Controller
import {
  createPresets,
  traceScene,
  getPrismVertices,
  getLensGeometry,
  waterSurface,
} from './physics.js';

const LOGIC_W = 960;
const LOGIC_H = 620;

const canvas = document.getElementById('benchCanvas');
const ctx = canvas.getContext('2d', { alpha: false });

const els = {
  presetGrid: document.getElementById('presetGrid'),
  ctrlRays: document.getElementById('ctrlRays'),
  valRays: document.getElementById('valRays'),
  ctrlDispersion: document.getElementById('ctrlDispersion'),
  valDispersion: document.getElementById('valDispersion'),
  ctrlBounces: document.getElementById('ctrlBounces'),
  valBounces: document.getElementById('valBounces'),
  rowWaveAmp: document.getElementById('rowWaveAmp'),
  ctrlWaveAmp: document.getElementById('ctrlWaveAmp'),
  valWaveAmp: document.getElementById('valWaveAmp'),
  ctrlEnvelope: document.getElementById('ctrlEnvelope'),
  ctrlMono: document.getElementById('ctrlMono'),
  btnPlayPause: document.getElementById('btnPlayPause'),
  btnReset: document.getElementById('btnReset'),
  statRays: document.getElementById('statRays'),
  statSpecial: document.getElementById('statSpecial'),
  storyBadge: document.getElementById('storyBadge'),
  storyTitle: document.getElementById('storyTitle'),
  storyBody: document.getElementById('storyBody'),
  storyHint: document.getElementById('storyHint'),
  canvasBadge: document.getElementById('canvasBadge'),
  focusToast: document.getElementById('focusToast'),
};

const presetsCatalog = createPresets();
const PRESET_ORDER = ['coffee', 'raindrop', 'pool', 'prism', 'whispering', 'cardioid'];

const state = {
  presetId: 'coffee',
  scene: null,
  rayCount: 260,
  dispersion: 0.35,
  maxBounces: 3,
  showEnvelope: false,
  monochrome: false,
  wavePlaying: true,
  waveTime: 0.7,
  lastFrameTs: 0,
  lastActivityTs: performance.now(),
  rafId: null,
  dragTarget: null,
  hoverTarget: null,
  focusLocked: false,
  dpr: Math.min(window.devicePixelRatio || 1, 2),
};

function setupHiDPI() {
  state.dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(LOGIC_W * state.dpr);
  canvas.height = Math.round(LOGIC_H * state.dpr);
  ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
}

function cloneScene(preset) {
  return JSON.parse(JSON.stringify(preset));
}

function buildPresetButtons() {
  els.presetGrid.innerHTML = '';
  for (const id of PRESET_ORDER) {
    const p = presetsCatalog[id];
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'preset-btn';
    btn.dataset.presetId = id;
    btn.innerHTML = `<span class="p-name">${p.name}</span><span class="p-tag">${p.badge}</span>`;
    btn.addEventListener('click', () => loadPreset(id));
    els.presetGrid.appendChild(btn);
  }
}

function loadPreset(id) {
  const base = presetsCatalog[id];
  if (!base) return;
  state.presetId = id;
  state.scene = cloneScene(base);
  state.rayCount = base.defaultRays;
  state.dispersion = base.defaultDispersion;
  state.maxBounces = base.defaultBounces;
  state.monochrome = !!base.defaultMonochrome;
  state.focusLocked = false;
  state.wavePlaying = !!base.animated;
  state.lastActivityTs = performance.now();

  // Sync UI controls
  els.ctrlRays.value = state.rayCount;
  els.valRays.textContent = `${state.rayCount}`;
  els.ctrlDispersion.value = state.dispersion;
  els.valDispersion.textContent = `${state.dispersion.toFixed(2)}×`;
  els.ctrlBounces.value = state.maxBounces;
  els.valBounces.textContent = `${state.maxBounces}`;
  els.ctrlMono.checked = state.monochrome;

  const waterEl = state.scene.elements.find((e) => e.type === 'water-surface');
  if (waterEl) {
    els.rowWaveAmp.classList.remove('hidden');
    els.ctrlWaveAmp.value = waterEl.amplitude;
    els.valWaveAmp.textContent = `${waterEl.amplitude} px`;
    els.btnPlayPause.classList.remove('hidden');
    els.btnPlayPause.textContent = state.wavePlaying ? 'Pause Waves' : 'Play Waves';
  } else {
    els.rowWaveAmp.classList.add('hidden');
    els.btnPlayPause.classList.add('hidden');
  }

  // Story card
  els.storyBadge.textContent = base.badge;
  els.storyTitle.textContent = base.name;
  els.storyBody.textContent = base.story;
  els.storyHint.textContent = `Try this: ${base.hint}`;
  els.canvasBadge.textContent = base.animated
    ? 'Drag the Sun to tilt daylight · Live rippling water'
    : 'Drag the glowing lamp or optics directly on the table';

  // Active button
  for (const btn of els.presetGrid.querySelectorAll('.preset-btn')) {
    btn.classList.toggle('active', btn.dataset.presetId === id);
  }

  updateFocusToast();
  renderOnce();
  syncAnimationLoop();
}

function syncAnimationLoop() {
  if (state.rafId !== null) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  if (state.scene && state.scene.animated && state.wavePlaying && !document.hidden) {
    state.lastFrameTs = performance.now();
    state.rafId = requestAnimationFrame(tickWave);
  }
}

function tickWave(ts) {
  if (!state.scene || !state.scene.animated || !state.wavePlaying || document.hidden) {
    state.rafId = null;
    return;
  }
  // Auto-pause after 60s of inactivity to stay ultra-kind to laptop CPU
  if (ts - state.lastActivityTs > 60000) {
    state.wavePlaying = false;
    els.btnPlayPause.textContent = 'Resume Waves';
    els.canvasBadge.textContent = 'Waves auto-paused while idle — click Resume Waves';
    state.rafId = null;
    return;
  }
  const dt = Math.min(0.05, (ts - state.lastFrameTs) / 1000);
  state.lastFrameTs = ts;
  state.waveTime += dt;
  renderOnce();
  state.rafId = requestAnimationFrame(tickWave);
}

// --- Rendering ---

function drawOpticalTableBackground() {
  // Deep darkroom vignette
  const grad = ctx.createRadialGradient(LOGIC_W * 0.5, LOGIC_H * 0.48, 80, LOGIC_W * 0.5, LOGIC_H * 0.5, LOGIC_W * 0.7);
  grad.addColorStop(0, '#0a101d');
  grad.addColorStop(1, '#04060c');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, LOGIC_W, LOGIC_H);

  // Subtle optical bench millimeter hole grid
  ctx.fillStyle = 'rgba(148, 179, 219, 0.08)';
  const step = 40;
  for (let y = 20; y < LOGIC_H; y += step) {
    for (let x = 20; x < LOGIC_W; x += step) {
      ctx.fillRect(x - 0.8, y - 0.8, 1.6, 1.6);
    }
  }
}

function drawPreRaySceneBackdrop(scene) {
  // Coffee cup warm dark espresso backdrop inside mug
  if (scene.id === 'coffee') {
    const mug = scene.elements[0];
    const g = ctx.createRadialGradient(mug.x, mug.y, 12, mug.x, mug.y, mug.radius);
    g.addColorStop(0, 'rgba(38, 19, 9, 0.65)');
    g.addColorStop(0.82, 'rgba(26, 13, 7, 0.52)');
    g.addColorStop(1, 'rgba(72, 42, 22, 0.35)');
    ctx.beginPath();
    ctx.arc(mug.x, mug.y, mug.radius, 0, Math.PI * 2);
    ctx.fillStyle = g;
    ctx.fill();
  }

  // Water body below rippling surface in Pool preset
  const waterEl = scene.elements.find((e) => e.type === 'water-surface');
  const floorEl = scene.elements.find((e) => e.type === 'floor');
  if (waterEl && floorEl) {
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(0, floorEl.y);
    for (let x = 0; x <= LOGIC_W; x += 6) {
      const { y } = waterSurface(x, waterEl, state.waveTime);
      ctx.lineTo(x, y);
    }
    ctx.lineTo(LOGIC_W, floorEl.y);
    ctx.closePath();
    const wg = ctx.createLinearGradient(0, waterEl.y, 0, floorEl.y);
    wg.addColorStop(0, 'rgba(14, 74, 118, 0.28)');
    wg.addColorStop(1, 'rgba(6, 30, 56, 0.52)');
    ctx.fillStyle = wg;
    ctx.fill();
    ctx.restore();
  }
}

function drawSpectralRays(result) {
  const { spectra, segmentsBySpec } = result;
  const numSpecs = spectra.length;
  // IMPORTANT Canvas 2D detail:
  // Multiple lines inside ONE beginPath()..stroke() do NOT add together at intersections!
  // By splitting segments into interleaved stride batches (g = segIdx % STRIDES),
  // neighboring rays that converge at a caustic land in DIFFERENT stroke() calls,
  // producing true additive HDR caustic accumulation at 60 FPS!
  const STRIDES = numSpecs === 1 ? 40 : 24;
  const densityScale = Math.pow(240 / Math.max(60, state.rayCount), 0.72);
  const baseAlpha = numSpecs === 1
    ? Math.min(0.16, Math.max(0.032, 0.068 * densityScale))
    : Math.min(0.11, Math.max(0.020, 0.042 * densityScale));

  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.lineWidth = state.rayCount > 320 ? 1.0 : 1.2;
  ctx.lineCap = 'round';

  for (let s = 0; s < numSpecs; s++) {
    const spec = spectra[s];
    const segs = segmentsBySpec[s];
    const r = Math.min(255, Math.round(spec.nr * 255));
    const g = Math.min(255, Math.round(spec.ng * 255));
    const b = Math.min(255, Math.round(spec.nb * 255));

    // Bucket into [intensityBand][stride] for true additive overlap!
    const bands = [
      Array.from({ length: STRIDES }, () => []),
      Array.from({ length: STRIDES }, () => []),
      Array.from({ length: STRIDES }, () => []),
      Array.from({ length: STRIDES }, () => []),
    ];

    let segOrd = 0;
    for (let i = 0; i < segs.length; i += 6) {
      const w = segs[i + 4];
      const bounce = segs[i + 5];
      let bIdx;
      if (bounce === 0) bIdx = 0;
      else if (w > 0.72) bIdx = 3;
      else if (w > 0.34) bIdx = 2;
      else bIdx = 1;
      const slot = bands[bIdx][segOrd % STRIDES];
      slot.push(segs[i], segs[i + 1], segs[i + 2], segs[i + 3]);
      segOrd++;
    }

    const alphas = numSpecs === 1
      ? [baseAlpha * 0.34, baseAlpha * 0.58, baseAlpha * 0.92, baseAlpha * 1.25]
      : [baseAlpha * 0.38, baseAlpha * 0.65, baseAlpha * 1.12, baseAlpha * 1.55];

    for (let bi = 0; bi < 4; bi++) {
      const alphaStr = Math.min(0.42, alphas[bi]).toFixed(4);
      ctx.strokeStyle = `rgba(${r},${g},${b},${alphaStr})`;
      const strideArrs = bands[bi];
      for (let st = 0; st < STRIDES; st++) {
        const arr = strideArrs[st];
        if (arr.length === 0) continue;
        ctx.beginPath();
        for (let j = 0; j < arr.length; j += 4) {
          ctx.moveTo(arr[j], arr[j + 1]);
          ctx.lineTo(arr[j + 2], arr[j + 3]);
        }
        ctx.stroke();
      }
    }
  }
  ctx.restore();
}

function drawEnvelopeOverlay(envelopePoints) {
  if (!state.showEnvelope || !envelopePoints.length) return;
  ctx.save();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';

  // Soft outer cyan halo
  ctx.strokeStyle = 'rgba(94, 234, 212, 0.35)';
  ctx.lineWidth = 6;
  ctx.beginPath();
  for (const line of envelopePoints) {
    ctx.moveTo(line[0].x, line[0].y);
    for (let i = 1; i < line.length; i++) ctx.lineTo(line[i].x, line[i].y);
  }
  ctx.stroke();

  // Crisp bright core curve
  ctx.strokeStyle = '#e6fffa';
  ctx.lineWidth = 1.9;
  ctx.beginPath();
  for (const line of envelopePoints) {
    ctx.moveTo(line[0].x, line[0].y);
    for (let i = 1; i < line.length; i++) ctx.lineTo(line[i].x, line[i].y);
  }
  ctx.stroke();
  ctx.restore();
}

function drawPoolFloorIrradiance(scene, floorBins) {
  const floorEl = scene.elements.find((e) => e.type === 'floor');
  if (!floorEl || !floorBins) return;

  const yFloor = floorEl.y;
  const binW = LOGIC_W / floorBins.length;
  let maxVal = 0.001;
  for (let i = 0; i < floorBins.length; i++) {
    if (floorBins[i] > maxVal) maxVal = floorBins[i];
  }

  // Glowing sandy pool floor strip lit directly by incident irradiance
  for (let i = 0; i < floorBins.length; i++) {
    const norm = Math.min(1.0, floorBins[i] / (maxVal * 0.85));
    const x = i * binW;
    const r = Math.round(16 + norm * 239);
    const g = Math.round(42 + norm * 204);
    const b = Math.round(74 + norm * 145);
    ctx.fillStyle = `rgb(${r},${g},${b})`;
    ctx.fillRect(x, yFloor, binW + 0.6, 12);
  }

  // Mini live irradiance sparkline below the pool floor
  const plotTop = yFloor + 16;
  const plotH = LOGIC_H - plotTop - 8;
  ctx.fillStyle = 'rgba(5, 10, 20, 0.82)';
  ctx.fillRect(0, plotTop - 2, LOGIC_W, plotH + 10);

  ctx.beginPath();
  ctx.moveTo(0, plotTop + plotH);
  for (let i = 0; i < floorBins.length; i++) {
    const x = (i + 0.5) * binW;
    const h = (floorBins[i] / maxVal) * (plotH - 4);
    ctx.lineTo(x, plotTop + plotH - h);
  }
  ctx.lineTo(LOGIC_W, plotTop + plotH);
  ctx.closePath();
  const pg = ctx.createLinearGradient(0, plotTop, 0, plotTop + plotH);
  pg.addColorStop(0, 'rgba(246, 196, 83, 0.55)');
  pg.addColorStop(1, 'rgba(94, 234, 212, 0.08)');
  ctx.fillStyle = pg;
  ctx.fill();

  ctx.beginPath();
  for (let i = 0; i < floorBins.length; i++) {
    const x = (i + 0.5) * binW;
    const h = (floorBins[i] / maxVal) * (plotH - 4);
    if (i === 0) ctx.moveTo(x, plotTop + plotH - h);
    else ctx.lineTo(x, plotTop + plotH - h);
  }
  ctx.strokeStyle = '#fde68a';
  ctx.lineWidth = 1.6;
  ctx.stroke();

  ctx.fillStyle = 'rgba(203, 213, 225, 0.72)';
  ctx.font = '11px system-ui, sans-serif';
  ctx.fillText('Pool Floor Light Intensity Profile', 12, plotTop + 12);
}

function drawOpticalElements(scene) {
  ctx.save();
  for (let idx = 0; idx < scene.elements.length; idx++) {
    const el = scene.elements[idx];
    const isHovered = state.hoverTarget && state.hoverTarget.kind === 'element' && state.hoverTarget.index === idx;

    if (el.type === 'circle-mirror') {
      // Subtle full mug rim outline if partial arc
      if (el.arcStart !== undefined && el.arcEnd !== undefined) {
        ctx.beginPath();
        ctx.arc(el.x, el.y, el.radius, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(180, 145, 110, 0.22)';
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 6]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.beginPath();
      ctx.arc(el.x, el.y, el.radius, el.arcStart ?? 0, el.arcEnd ?? Math.PI * 2);
      ctx.strokeStyle = 'rgba(232, 240, 255, 0.85)';
      ctx.lineWidth = 4.2;
      ctx.stroke();
      ctx.strokeStyle = 'rgba(246, 196, 83, 0.45)';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    } else if (el.type === 'ellipse-mirror') {
      ctx.save();
      ctx.translate(el.x, el.y);
      ctx.rotate(el.rotation || 0);
      ctx.beginPath();
      ctx.ellipse(0, 0, el.rx, el.ry, 0, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(226, 238, 255, 0.85)';
      ctx.lineWidth = 4;
      ctx.stroke();

      // Draw exact foci F1 and F2 crosshairs!
      const c = Math.sqrt(Math.max(0, el.rx * el.rx - el.ry * el.ry));
      for (const [fx, label] of [[-c, 'F₁'], [c, 'F₂']]) {
        ctx.strokeStyle = 'rgba(94, 234, 212, 0.7)';
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(fx - 7, 0); ctx.lineTo(fx + 7, 0);
        ctx.moveTo(fx, -7); ctx.lineTo(fx, 7);
        ctx.stroke();
        ctx.fillStyle = 'rgba(94, 234, 212, 0.85)';
        ctx.font = '600 12px system-ui, sans-serif';
        ctx.fillText(label, fx - 7, 21);
      }
      ctx.restore();
    } else if (el.type === 'droplet' || el.type === 'glass-circle') {
      const g = ctx.createRadialGradient(el.x - el.radius * 0.25, el.y - el.radius * 0.25, 10, el.x, el.y, el.radius);
      g.addColorStop(0, 'rgba(180, 238, 255, 0.14)');
      g.addColorStop(0.85, 'rgba(90, 190, 245, 0.08)');
      g.addColorStop(1, 'rgba(160, 235, 255, 0.24)');
      ctx.beginPath();
      ctx.arc(el.x, el.y, el.radius, 0, Math.PI * 2);
      ctx.fillStyle = g;
      ctx.fill();
      ctx.strokeStyle = isHovered ? '#fde68a' : 'rgba(165, 234, 255, 0.78)';
      ctx.lineWidth = isHovered ? 3 : 2.2;
      ctx.stroke();
      ctx.fillStyle = 'rgba(186, 230, 253, 0.85)';
      ctx.font = '500 12px system-ui, sans-serif';
      ctx.fillText(el.label || `n = ${el.ior}`, el.x - 62, el.y + el.radius + 20);
    } else if (el.type === 'lens') {
      const g = getLensGeometry(el);
      ctx.beginPath();
      ctx.arc(g.c1.x, g.c1.y, g.R, g.arc1Start, g.arc1End);
      ctx.arc(g.c2.x, g.c2.y, g.R, g.arc2Start, g.arc2End);
      ctx.closePath();
      ctx.fillStyle = 'rgba(130, 215, 255, 0.12)';
      ctx.fill();
      ctx.strokeStyle = isHovered ? '#fde68a' : 'rgba(155, 228, 255, 0.82)';
      ctx.lineWidth = isHovered ? 2.8 : 2;
      ctx.stroke();
      ctx.fillStyle = 'rgba(186, 230, 253, 0.78)';
      ctx.font = '500 11.5px system-ui, sans-serif';
      ctx.fillText(`Lens (n=${el.ior})`, el.x - 36, el.y + el.halfHeight + 20);
    } else if (el.type === 'prism') {
      const verts = getPrismVertices(el);
      ctx.beginPath();
      ctx.moveTo(verts[0].x, verts[0].y);
      ctx.lineTo(verts[1].x, verts[1].y);
      ctx.lineTo(verts[2].x, verts[2].y);
      ctx.closePath();
      ctx.fillStyle = 'rgba(155, 225, 255, 0.12)';
      ctx.fill();
      ctx.strokeStyle = isHovered ? '#fde68a' : 'rgba(175, 232, 255, 0.85)';
      ctx.lineWidth = isHovered ? 2.8 : 2;
      ctx.stroke();
      ctx.fillStyle = 'rgba(186, 230, 253, 0.78)';
      ctx.font = '500 11.5px system-ui, sans-serif';
      ctx.fillText(`Prism (n=${el.ior})`, el.x - 38, el.y + el.radius + 14);
    } else if (el.type === 'flat-mirror') {
      const half = el.length * 0.5;
      const c = Math.cos(el.rotation || 0);
      const s = Math.sin(el.rotation || 0);
      const x1 = el.x - half * c, y1 = el.y - half * s;
      const x2 = el.x + half * c, y2 = el.y + half * s;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.strokeStyle = isHovered ? '#fde68a' : '#e2e8f0';
      ctx.lineWidth = isHovered ? 5 : 4;
      ctx.lineCap = 'round';
      ctx.stroke();
    } else if (el.type === 'water-surface') {
      ctx.beginPath();
      for (let x = 0; x <= LOGIC_W; x += 5) {
        const { y } = waterSurface(x, el, state.waveTime);
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = 'rgba(125, 226, 255, 0.88)';
      ctx.lineWidth = 2.5;
      ctx.stroke();
    }
  }
  ctx.restore();
}

function drawLightHandle(light) {
  const isHovered = state.hoverTarget && state.hoverTarget.kind === 'light';
  ctx.save();
  if (light.type === 'beam') {
    const dx = Math.cos(light.angle);
    const dy = Math.sin(light.angle);
    const px = -dy;
    const py = dx;
    const halfW = Math.min(light.beamWidth * 0.5, 220);

    // Subtle emitter rail
    ctx.beginPath();
    ctx.moveTo(light.x - px * halfW, light.y - py * halfW);
    ctx.lineTo(light.x + px * halfW, light.y + py * halfW);
    ctx.strokeStyle = 'rgba(246, 196, 83, 0.42)';
    ctx.lineWidth = 3;
    ctx.lineCap = 'round';
    ctx.stroke();

    // Direction arrow
    const ax = light.x + dx * 28;
    const ay = light.y + dy * 28;
    ctx.beginPath();
    ctx.moveTo(light.x, light.y);
    ctx.lineTo(ax, ay);
    ctx.strokeStyle = '#fde68a';
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // Glowing sun/lantern orb
  const g = ctx.createRadialGradient(light.x, light.y, 2, light.x, light.y, isHovered ? 24 : 18);
  g.addColorStop(0, 'rgba(255, 252, 232, 1)');
  g.addColorStop(0.42, 'rgba(246, 196, 83, 0.85)');
  g.addColorStop(1, 'rgba(246, 196, 83, 0)');
  ctx.beginPath();
  ctx.arc(light.x, light.y, isHovered ? 24 : 18, 0, Math.PI * 2);
  ctx.fillStyle = g;
  ctx.fill();

  ctx.beginPath();
  ctx.arc(light.x, light.y, isHovered ? 8 : 6.5, 0, Math.PI * 2);
  ctx.fillStyle = '#fffbeb';
  ctx.strokeStyle = '#f59e0b';
  ctx.lineWidth = 2;
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function updateHUD(result) {
  const totalSpectralRays = state.rayCount * result.spectra.length;
  els.statRays.textContent = `${totalSpectralRays.toLocaleString()} spectral rays · ${result.stats.totalSegments.toLocaleString()} segments`;

  if (state.scene.id === 'raindrop' && result.stats.rainbowAngles.length > 0) {
    let redMax = 0, violetMax = 0;
    for (const a of result.stats.rainbowAngles) {
      if (a.nm >= 640 && a.deg > redMax) redMax = a.deg;
      if (a.nm <= 445 && a.deg > violetMax) violetMax = a.deg;
    }
    if (redMax > 0 && violetMax > 0) {
      els.statSpecial.textContent = `Rainbow Edge: Red ${redMax.toFixed(1)}° · Violet ${violetMax.toFixed(1)}°`;
    } else {
      const m = Math.max(...result.stats.rainbowAngles.map((a) => a.deg));
      els.statSpecial.textContent = `Rainbow Turning Angle: ${m.toFixed(1)}°`;
    }
  } else if (state.scene.id === 'pool') {
    els.statSpecial.textContent = `Peak Sunlight Focus: ${result.stats.floorPeakGain.toFixed(2)}× average`;
  } else if (state.scene.id === 'whispering') {
    els.statSpecial.textContent = state.focusLocked ? '★ Exact Focus-to-Focus Star' : 'Astroid Cusp Caustic';
  } else {
    els.statSpecial.textContent = `${state.scene.badge}`;
  }
}

function updateFocusToast() {
  els.focusToast.classList.toggle('hidden', !state.focusLocked);
}

function renderOnce() {
  if (!state.scene) return;
  drawOpticalTableBackground();
  drawPreRaySceneBackdrop(state.scene);

  const result = traceScene(state.scene, {
    width: LOGIC_W,
    height: LOGIC_H,
    rayCount: state.rayCount,
    dispersion: state.dispersion,
    maxBounces: state.maxBounces,
    time: state.waveTime,
    monochrome: state.monochrome,
  });

  drawSpectralRays(result);
  drawEnvelopeOverlay(result.envelopePoints);
  if (result.floorBins) {
    drawPoolFloorIrradiance(state.scene, result.floorBins);
  }
  drawOpticalElements(state.scene);
  drawLightHandle(state.scene.light);
  updateHUD(result);
}

// --- Pointer Interaction ---

function getPointerPos(evt) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: ((evt.clientX - rect.left) / rect.width) * LOGIC_W,
    y: ((evt.clientY - rect.top) / rect.height) * LOGIC_H,
  };
}

function hitTest(pos) {
  const { light, elements } = state.scene;
  if (light.draggable && Math.hypot(pos.x - light.x, pos.y - light.y) < 28) {
    return { kind: 'light' };
  }
  for (let i = elements.length - 1; i >= 0; i--) {
    const el = elements[i];
    if (!el.draggable) continue;
    if (el.type === 'droplet' || el.type === 'glass-circle') {
      if (Math.hypot(pos.x - el.x, pos.y - el.y) < el.radius) {
        return { kind: 'element', index: i, dx: pos.x - el.x, dy: pos.y - el.y };
      }
    } else if (el.type === 'prism') {
      if (Math.hypot(pos.x - el.x, pos.y - el.y) < el.radius * 0.9) {
        return { kind: 'element', index: i, dx: pos.x - el.x, dy: pos.y - el.y };
      }
    } else if (el.type === 'lens') {
      if (Math.hypot(pos.x - el.x, pos.y - el.y) < el.halfHeight) {
        return { kind: 'element', index: i, dx: pos.x - el.x, dy: pos.y - el.y };
      }
    } else if (el.type === 'flat-mirror') {
      if (Math.hypot(pos.x - el.x, pos.y - el.y) < el.length * 0.55) {
        return { kind: 'element', index: i, dx: pos.x - el.x, dy: pos.y - el.y };
      }
    }
  }
  return null;
}

function applyDrag(pos) {
  const target = state.dragTarget;
  if (!target) return;
  const { light, elements } = state.scene;
  state.lastActivityTs = performance.now();

  if (target.kind === 'light') {
    if (light.rotateAround) {
      // Coffee cup: orbit sun around mug center and keep mug opening facing the sun!
      const cx = light.rotateAround.x;
      const cy = light.rotateAround.y;
      const a = Math.atan2(pos.y - cy, pos.x - cx);
      const orbitR = 390;
      light.x = cx + Math.cos(a) * orbitR;
      light.y = cy + Math.sin(a) * orbitR;
      light.angle = a + Math.PI;
      const mug = elements[0];
      if (mug && mug.type === 'circle-mirror') {
        const farAngle = a + Math.PI;
        mug.arcStart = farAngle - Math.PI * 0.62;
        mug.arcEnd = farAngle + Math.PI * 0.62;
      }
    } else if (light.dragMode === 'sun-arc') {
      // Pool sun moves along top sky bar and aims toward pool center
      light.x = Math.max(90, Math.min(LOGIC_W - 90, pos.x));
      light.y = 36;
      const aimX = LOGIC_W * 0.5;
      const aimY = 340;
      light.angle = Math.atan2(aimY - light.y, aimX - light.x);
    } else if (light.dragMode === 'beam-y') {
      light.y = Math.max(60, Math.min(LOGIC_H - 60, pos.y));
      light.x = Math.max(40, Math.min(260, pos.x));
    } else if (light.dragMode === 'inside-ellipse') {
      const el = elements[0];
      const dx = (pos.x - el.x) / (el.rx - 14);
      const dy = (pos.y - el.y) / (el.ry - 14);
      const d = Math.hypot(dx, dy);
      const scale = d > 1 ? 1 / d : 1;
      let nx = el.x + dx * scale * (el.rx - 14);
      let ny = el.y + dy * scale * (el.ry - 14);

      // Gentle magnetic snap to either focus F1 or F2!
      const c = Math.sqrt(el.rx * el.rx - el.ry * el.ry);
      state.focusLocked = false;
      for (const fx of [el.x - c, el.x + c]) {
        if (Math.hypot(nx - fx, ny - el.y) < 16) {
          nx = fx;
          ny = el.y;
          state.focusLocked = true;
          break;
        }
      }
      light.x = nx;
      light.y = ny;
      updateFocusToast();
    } else if (light.dragMode === 'inside-circle') {
      const el = elements[0];
      const dx = pos.x - el.x;
      const dy = pos.y - el.y;
      const d = Math.hypot(dx, dy);
      const maxR = el.radius - 6;
      if (d > maxR) {
        light.x = el.x + (dx / d) * maxR;
        light.y = el.y + (dy / d) * maxR;
      } else {
        light.x = pos.x;
        light.y = pos.y;
      }
    } else {
      // Free-aim bench lamp
      light.x = Math.max(35, Math.min(LOGIC_W - 35, pos.x));
      light.y = Math.max(35, Math.min(LOGIC_H - 35, pos.y));
    }
  } else if (target.kind === 'element') {
    const el = elements[target.index];
    el.x = Math.max(60, Math.min(LOGIC_W - 60, pos.x - target.dx));
    el.y = Math.max(60, Math.min(LOGIC_H - 60, pos.y - target.dy));
  }

  renderOnce();
}

canvas.addEventListener('pointerdown', (evt) => {
  const pos = getPointerPos(evt);
  const hit = hitTest(pos);
  if (hit) {
    state.dragTarget = hit;
    canvas.setPointerCapture(evt.pointerId);
    canvas.style.cursor = 'grabbing';
  }
});

canvas.addEventListener('pointermove', (evt) => {
  const pos = getPointerPos(evt);
  if (state.dragTarget) {
    applyDrag(pos);
  } else {
    const hit = hitTest(pos);
    const changed = JSON.stringify(hit) !== JSON.stringify(state.hoverTarget);
    state.hoverTarget = hit;
    canvas.style.cursor = hit ? 'grab' : 'default';
    if (changed && !state.scene.animated) renderOnce();
  }
});

canvas.addEventListener('pointerup', (evt) => {
  if (state.dragTarget) {
    state.dragTarget = null;
    canvas.releasePointerCapture(evt.pointerId);
    canvas.style.cursor = state.hoverTarget ? 'grab' : 'default';
  }
});

canvas.addEventListener('wheel', (evt) => {
  const pos = getPointerPos(evt);
  const hit = hitTest(pos);
  if (hit && hit.kind === 'element') {
    const el = state.scene.elements[hit.index];
    if (el.type === 'prism' || el.type === 'lens' || el.type === 'flat-mirror') {
      evt.preventDefault();
      el.rotation = (el.rotation || 0) + Math.sign(evt.deltaY) * 0.08;
      renderOnce();
    }
  } else if (hit && hit.kind === 'light' && state.scene.light.dragMode === 'free-aim') {
    evt.preventDefault();
    state.scene.light.angle += Math.sign(evt.deltaY) * 0.06;
    renderOnce();
  }
}, { passive: false });

// --- Control Listeners ---

els.ctrlRays.addEventListener('input', () => {
  state.rayCount = Number(els.ctrlRays.value);
  els.valRays.textContent = `${state.rayCount}`;
  state.lastActivityTs = performance.now();
  renderOnce();
});

els.ctrlDispersion.addEventListener('input', () => {
  state.dispersion = Number(els.ctrlDispersion.value);
  els.valDispersion.textContent = `${state.dispersion.toFixed(2)}×`;
  state.lastActivityTs = performance.now();
  renderOnce();
});

els.ctrlBounces.addEventListener('input', () => {
  state.maxBounces = Number(els.ctrlBounces.value);
  els.valBounces.textContent = `${state.maxBounces}`;
  state.lastActivityTs = performance.now();
  renderOnce();
});

els.ctrlWaveAmp.addEventListener('input', () => {
  const waterEl = state.scene.elements.find((e) => e.type === 'water-surface');
  if (waterEl) {
    waterEl.amplitude = Number(els.ctrlWaveAmp.value);
    els.valWaveAmp.textContent = `${waterEl.amplitude} px`;
    state.lastActivityTs = performance.now();
    renderOnce();
  }
});

els.ctrlEnvelope.addEventListener('change', () => {
  state.showEnvelope = els.ctrlEnvelope.checked;
  renderOnce();
});

els.ctrlMono.addEventListener('change', () => {
  state.monochrome = els.ctrlMono.checked;
  renderOnce();
});

els.btnPlayPause.addEventListener('click', () => {
  state.wavePlaying = !state.wavePlaying;
  state.lastActivityTs = performance.now();
  els.btnPlayPause.textContent = state.wavePlaying ? 'Pause Waves' : 'Play Waves';
  els.canvasBadge.textContent = state.wavePlaying
    ? 'Drag the Sun to tilt daylight · Live rippling water'
    : 'Waves paused — drag the Sun or inspect the floor brightness meter';
  syncAnimationLoop();
  renderOnce();
});

els.btnReset.addEventListener('click', () => loadPreset(state.presetId));

document.addEventListener('visibilitychange', () => {
  if (document.hidden && state.rafId !== null) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  } else if (!document.hidden && state.scene && state.scene.animated && state.wavePlaying) {
    state.lastActivityTs = performance.now();
    syncAnimationLoop();
  }
});

window.addEventListener('resize', () => {
  setupHiDPI();
  renderOnce();
});

// Expose tiny debug hook for automated visual verification
window.__causticsBench = {
  loadPreset,
  setEnvelope: (v) => { state.showEnvelope = !!v; els.ctrlEnvelope.checked = !!v; renderOnce(); },
  setDispersion: (v) => { state.dispersion = v; els.ctrlDispersion.value = v; els.valDispersion.textContent = `${v.toFixed(2)}×`; renderOnce(); },
  pauseWaves: () => { state.wavePlaying = false; syncAnimationLoop(); renderOnce(); },
  snapFocus: () => {
    if (state.scene.id === 'whispering') {
      const el = state.scene.elements[0];
      const c = Math.sqrt(el.rx * el.rx - el.ry * el.ry);
      state.scene.light.x = el.x - c;
      state.scene.light.y = el.y;
      state.focusLocked = true;
      updateFocusToast();
      renderOnce();
    }
  },
};

// Boot!
setupHiDPI();
buildPresetButtons();
loadPreset('coffee');
