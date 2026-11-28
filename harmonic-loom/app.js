import {
  TWO_PI,
  bjorklund,
  arrayLcm,
  computeVoiceStates,
  countCrossings,
  kuramotoOrder,
  describeSymmetry,
  scaleFrequency,
  scaleNoteLabel,
  centsBetween,
  voiceColor,
  PRESETS,
} from './math.js';
import { HarmonicSynth } from './audio.js';

const canvas = document.getElementById('loomCanvas');
const ctx = canvas.getContext('2d');
const synth = new HarmonicSynth();

// ============================================================
// Application State
// ============================================================

const state = {
  presetId: PRESETS[0].id,
  mode: 'pendulum', // 'pendulum' | 'orbital' | 'euclidean'
  playing: true,
  speed: 1.0,
  count: 15,
  baseCycles: 15,
  cycleSeconds: 60,
  ratioMode: 'arithmetic',
  triggerMode: 'cycle',
  scaleId: 'lydian_dream',
  tuning: 'just',
  timbre: 'kalimba',
  rootHz: 130.81278265,

  // Continuous phase clock for pendulum/orbital
  elapsedCycles: 0, // fractional grand cycles (0..infinity), displayed mod 1
  prevVoiceTurns: [],
  voiceFlashes: [], // 0..1 strike glow decay per voice
  mutedVoices: new Set(),
  trails: [], // array of recent x/angle points per voice for luminous ribbons
  ripples: [], // { x, y, r, maxR, color, alpha }
  chordFlashes: [], // { points: [{x,y}], color, alpha }

  // Euclidean wheel state
  bpm: 118,
  euclidClock: 'polymeter', // 'polymeter' | 'polyrhythm'
  euclidStepsElapsed: 0, // total 16th-note steps elapsed
  euclidRings: [], // { name, pulses, steps, rotation, noteIdx, pattern, muted, lastStepIdx, flash }
  euclidHitZones: [], // interactive click targets populated during draw

  // Interactive hit zones for pendulum/orbital
  voiceHitZones: [],

  // Idle auto-pause safety
  lastInteractionMs: performance.now(),
  idlePaused: false,
  lastFrameMs: 0,
  dpr: 1,
  width: 900,
  height: 560,
};

// ============================================================
// DOM References
// ============================================================

const els = {
  presetStrip: document.getElementById('presetStrip'),
  playBtn: document.getElementById('playBtn'),
  resetBtn: document.getElementById('resetBtn'),
  audioBtn: document.getElementById('audioBtn'),
  segBtns: Array.from(document.querySelectorAll('.seg-btn')),
  symmetryBadge: document.getElementById('symmetryBadge'),
  hudLeft: document.getElementById('hudLeft'),
  hudRight: document.getElementById('hudRight'),
  scrubberCard: document.getElementById('scrubberCard'),
  phaseScrubber: document.getElementById('phaseScrubber'),
  bookmarks: Array.from(document.querySelectorAll('.bm-btn')),

  presetTitle: document.getElementById('presetTitle'),
  presetTag: document.getElementById('presetTag'),
  presetBlurb: document.getElementById('presetBlurb'),

  orderCard: document.getElementById('orderCard'),
  waveControlsCard: document.getElementById('waveControlsCard'),
  euclidControlsCard: document.getElementById('euclidControlsCard'),

  barR: [null, document.getElementById('barR1'), document.getElementById('barR2'), document.getElementById('barR3'), document.getElementById('barR4')],
  valR: [null, document.getElementById('valR1'), document.getElementById('valR2'), document.getElementById('valR3'), document.getElementById('valR4')],

  countSlider: document.getElementById('countSlider'),
  countVal: document.getElementById('countVal'),
  baseSlider: document.getElementById('baseSlider'),
  baseVal: document.getElementById('baseVal'),
  speedSlider: document.getElementById('speedSlider'),
  speedVal: document.getElementById('speedVal'),
  ratioSelect: document.getElementById('ratioSelect'),
  triggerSelect: document.getElementById('triggerSelect'),

  bpmSlider: document.getElementById('bpmSlider'),
  bpmVal: document.getElementById('bpmVal'),
  euclidClockSelect: document.getElementById('euclidClockSelect'),
  euclidRingList: document.getElementById('euclidRingList'),
  lcmBadge: document.getElementById('lcmBadge'),

  timbreSelect: document.getElementById('timbreSelect'),
  scaleSelect: document.getElementById('scaleSelect'),
  tuningSelect: document.getElementById('tuningSelect'),
  volSlider: document.getElementById('volSlider'),
  volVal: document.getElementById('volVal'),
  tuningDiff: document.getElementById('tuningDiff'),
};

// ============================================================
// Initialization & Presets
// ============================================================

function initVoiceBuffers() {
  const states = computeVoiceStates(
    state.elapsedCycles,
    state.count,
    state.baseCycles,
    state.cycleSeconds,
    state.ratioMode
  );
  state.prevVoiceTurns = states.map((s) => s.rawTurns);
  state.voiceFlashes = new Array(state.count).fill(0);
  state.trails = Array.from({ length: state.count }, () => []);
}

function loadEuclideanFromSpec(specs) {
  state.euclidRings = specs.map((spec) => ({
    name: spec.name,
    pulses: spec.pulses,
    steps: spec.steps,
    rotation: spec.rotation || 0,
    noteIdx: spec.noteIdx,
    pattern: bjorklund(spec.pulses, spec.steps, spec.rotation || 0),
    muted: false,
    lastStepIdx: -1,
    flash: 0,
    activeVertex: -1,
  }));
  state.euclidStepsElapsed = 0;
  renderEuclideanControls();
}

function applyPreset(presetId) {
  const p = PRESETS.find((item) => item.id === presetId) || PRESETS[0];
  state.presetId = p.id;
  state.mode = p.mode;
  state.count = p.count;
  state.baseCycles = p.baseCycles;
  state.cycleSeconds = p.cycleSeconds;
  state.ratioMode = p.ratioMode;
  state.triggerMode = p.triggerMode;
  state.scaleId = p.scaleId;
  state.tuning = p.tuning;
  state.timbre = p.timbre;
  state.rootHz = p.rootHz;
  state.bpm = p.bpm || 116;
  state.speed = 1.0;
  state.elapsedCycles = 0;
  state.mutedVoices.clear();
  state.ripples = [];
  state.chordFlashes = [];

  synth.setTimbre(state.timbre);
  loadEuclideanFromSpec(p.euclideanRings);
  initVoiceBuffers();

  // Sync UI
  els.presetTitle.textContent = p.name;
  els.presetTag.textContent = p.badge;
  els.presetBlurb.textContent = p.blurb;

  els.countSlider.value = String(state.count);
  els.countVal.textContent = String(state.count);
  els.baseSlider.value = String(state.baseCycles);
  els.baseVal.textContent = String(state.baseCycles);
  els.speedSlider.value = String(state.speed);
  els.speedVal.textContent = `${state.speed.toFixed(2)}×`;
  els.ratioSelect.value = state.ratioMode;
  els.triggerSelect.value = state.triggerMode;
  els.bpmSlider.value = String(state.bpm);
  els.bpmVal.textContent = `${state.bpm} BPM`;
  els.timbreSelect.value = state.timbre;
  els.scaleSelect.value = state.scaleId;
  els.tuningSelect.value = state.tuning;

  document.querySelectorAll('.preset-pill').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.preset === p.id);
  });

  syncModeUI();
  updateTuningInfo();
}

function buildPresetStrip() {
  els.presetStrip.innerHTML = '';
  for (const p of PRESETS) {
    const btn = document.createElement('button');
    btn.className = 'preset-pill';
    btn.dataset.preset = p.id;
    btn.innerHTML = `<span>${p.name}</span><span class="pill-tag">${p.badge}</span>`;
    btn.addEventListener('click', () => {
      markInteraction();
      applyPreset(p.id);
    });
    els.presetStrip.appendChild(btn);
  }
}

function syncModeUI() {
  els.segBtns.forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.mode === state.mode);
  });
  const isEuclid = state.mode === 'euclidean';
  els.scrubberCard.classList.toggle('hidden', isEuclid);
  els.orderCard.classList.toggle('hidden', isEuclid);
  els.waveControlsCard.classList.toggle('hidden', isEuclid);
  els.euclidControlsCard.classList.toggle('hidden', !isEuclid);

  els.hudLeft.textContent = isEuclid
    ? 'Click any vertex on a ring to toggle beat · Adjust E(k, n) on right'
    : 'Click any pendulum or ring to pluck · Shift+click to mute/unmute';
}

function updateTuningInfo() {
  const c3 = state.rootHz;
  const fJust3 = scaleFrequency(2, 'just_pentatonic', c3, 'just');
  const fTet3 = scaleFrequency(2, 'just_pentatonic', c3, 'tet12');
  const thirdCents = Math.abs(centsBetween(fJust3, fTet3)).toFixed(1);
  if (state.tuning === 'just') {
    els.tuningDiff.innerHTML = `<strong>Just Intonation:</strong> Pure small-integer ratios (major 3rd is <strong>${thirdCents}¢</strong> purer than 12-TET piano) — unison chords lock with zero acoustic beating.`;
  } else {
    els.tuningDiff.innerHTML = `<strong>12-TET Equal Temperament:</strong> Standard piano spacing (major 3rd is <strong>+${thirdCents}¢</strong> sharp vs 5/4) — compare with Just Intonation during a unison chord!`;
  }
}

function renderEuclideanControls() {
  const stepsArr = state.euclidRings.map((r) => r.steps);
  const grandLcm = arrayLcm(stepsArr, 1e9);
  els.lcmBadge.textContent =
    state.euclidClock === 'polyrhythm'
      ? 'Bar-Locked'
      : `LCM: ${grandLcm.toLocaleString()} steps`;

  els.euclidRingList.innerHTML = '';
  state.euclidRings.forEach((ring, idx) => {
    const color = voiceColor(idx, state.euclidRings.length);
    const note = scaleNoteLabel(ring.noteIdx, state.scaleId);
    const row = document.createElement('div');
    row.className = 'euclid-row';
    row.innerHTML = `
      <div class="euclid-row-head">
        <span><span class="euclid-dot" style="background:${color}"></span><strong>${ring.name}</strong> · E(${ring.pulses},${ring.steps}) · ${note}</span>
        <button class="bm-btn" data-mute="${idx}">${ring.muted ? 'Muted' : 'On'}</button>
      </div>
      <div class="euclid-controls">
        <label class="mini-ctl">Hits (k): ${ring.pulses}
          <input type="range" min="0" max="${ring.steps}" value="${ring.pulses}" data-field="pulses" data-idx="${idx}" />
        </label>
        <label class="mini-ctl">Steps (n): ${ring.steps}
          <input type="range" min="3" max="16" value="${ring.steps}" data-field="steps" data-idx="${idx}" />
        </label>
        <label class="mini-ctl">Rotate: ${ring.rotation}
          <input type="range" min="0" max="${Math.max(1, ring.steps - 1)}" value="${ring.rotation}" data-field="rotation" data-idx="${idx}" />
        </label>
      </div>
    `;
    els.euclidRingList.appendChild(row);
  });

  els.euclidRingList.querySelectorAll('button[data-mute]').forEach((btn) => {
    btn.addEventListener('click', () => {
      markInteraction();
      const idx = Number(btn.dataset.mute);
      state.euclidRings[idx].muted = !state.euclidRings[idx].muted;
      renderEuclideanControls();
    });
  });

  els.euclidRingList.querySelectorAll('input[data-field]').forEach((inp) => {
    inp.addEventListener('input', () => {
      markInteraction();
      const idx = Number(inp.dataset.idx);
      const field = inp.dataset.field;
      const ring = state.euclidRings[idx];
      ring[field] = Number(inp.value);
      if (ring.pulses > ring.steps) ring.pulses = ring.steps;
      if (ring.rotation >= ring.steps) ring.rotation = ring.steps - 1;
      ring.pattern = bjorklund(ring.pulses, ring.steps, ring.rotation);
      renderEuclideanControls();
    });
  });
}

// ============================================================
// Audio & Visual Trigger Helpers
// ============================================================

function spawnRipple(x, y, color, maxR = 46) {
  state.ripples.push({ x, y, r: 5, maxR, color, alpha: 0.9 });
  if (state.ripples.length > 70) state.ripples.shift();
}

function pluckVoice(idx, visualX, visualY, forcePreview = false) {
  if (state.mutedVoices.has(idx) && !forcePreview) return;
  const freq = scaleFrequency(idx, state.scaleId, state.rootHz, state.tuning);
  const pan = state.count > 1 ? (idx / (state.count - 1)) * 1.3 - 0.65 : 0;
  synth.trigger(freq, 0.72, pan, forcePreview);
  if (idx < state.voiceFlashes.length) {
    state.voiceFlashes[idx] = 1.0;
  }
  const color = voiceColor(idx, state.count);
  spawnRipple(visualX, visualY, color, 42);
}

// ============================================================
// Simulation Step
// ============================================================

function stepSimulation(dt) {
  // Decay flashes, ripples, chord glows
  const decay = Math.exp(-dt * 5.2);
  for (let i = 0; i < state.voiceFlashes.length; i++) {
    state.voiceFlashes[i] *= decay;
  }
  for (let i = state.ripples.length - 1; i >= 0; i--) {
    const rp = state.ripples[i];
    rp.r += (rp.maxR - rp.r) * Math.min(1, dt * 8.5);
    rp.alpha -= dt * 1.9;
    if (rp.alpha <= 0.01) state.ripples.splice(i, 1);
  }
  for (let i = state.chordFlashes.length - 1; i >= 0; i--) {
    state.chordFlashes[i].alpha -= dt * 2.1;
    if (state.chordFlashes[i].alpha <= 0.01) state.chordFlashes.splice(i, 1);
  }

  if (!state.playing) return;

  if (state.mode === 'euclidean') {
    const stepsPerSec = (state.bpm / 60) * 4; // 16th-note pulse
    const prevSteps = state.euclidStepsElapsed;
    state.euclidStepsElapsed += dt * stepsPerSec;

    const triggeredPts = [];
    const { cx, cy, minR, maxR } = getOrbitalGeometry();
    const ringCount = state.euclidRings.length;

    for (let i = 0; i < ringCount; i++) {
      const ring = state.euclidRings[i];
      ring.flash *= decay;
      const r = ringCount === 1
        ? (minR + maxR) * 0.5
        : maxR - (i / (ringCount - 1)) * (maxR - minR);

      let currFloat, prevFloat;
      if (state.euclidClock === 'polyrhythm') {
        // Every ring completes 1 revolution per 16 sixteenth-note steps (1 bar)
        const barSteps = 16;
        prevFloat = (prevSteps / barSteps) * ring.steps;
        currFloat = (state.euclidStepsElapsed / barSteps) * ring.steps;
      } else {
        prevFloat = prevSteps;
        currFloat = state.euclidStepsElapsed;
      }

      const prevIdx = Math.floor(prevFloat);
      const currIdx = Math.floor(currFloat);
      if (currIdx > prevIdx) {
        const stepInRing = ((currIdx % ring.steps) + ring.steps) % ring.steps;
        ring.activeVertex = stepInRing;
        if (ring.pattern[stepInRing] === 1 && !ring.muted) {
          ring.flash = 1.0;
          const angle = -Math.PI / 2 + (stepInRing / ring.steps) * TWO_PI;
          const vx = cx + Math.cos(angle) * r;
          const vy = cy + Math.sin(angle) * r;
          const freq = scaleFrequency(ring.noteIdx, state.scaleId, state.rootHz, state.tuning);
          const pan = ringCount > 1 ? (i / (ringCount - 1)) * 1.2 - 0.6 : 0;
          synth.trigger(freq, 0.78, pan, false);
          spawnRipple(vx, vy, voiceColor(i, ringCount), 36);
          triggeredPts.push({ x: vx, y: vy, color: voiceColor(i, ringCount) });
        }
      }
    }

    if (triggeredPts.length >= 2) {
      state.chordFlashes.push({ points: triggeredPts, alpha: 0.75 });
    }
    return;
  }

  // Pendulum Wave & Orbital Polyrhythm continuous engine
  const dCycles = (dt * state.speed) / state.cycleSeconds;
  state.elapsedCycles += dCycles;

  const states = computeVoiceStates(
    state.elapsedCycles,
    state.count,
    state.baseCycles,
    state.cycleSeconds,
    state.ratioMode
  );

  const struckPts = [];
  for (let i = 0; i < states.length; i++) {
    const s = states[i];
    const prevT = state.prevVoiceTurns[i] ?? s.rawTurns;
    const hits = countCrossings(prevT, s.rawTurns, state.triggerMode);
    state.prevVoiceTurns[i] = s.rawTurns;

    // Record trail point
    const trail = state.trails[i];
    trail.push({ x: s.x, phase: s.wrappedPhase });
    if (trail.length > 26) trail.shift();

    if (hits > 0 && !state.mutedVoices.has(i)) {
      const pos = getVoiceCanvasPos(i, s);
      pluckVoice(i, pos.x, pos.y, false);
      struckPts.push({ x: pos.x, y: pos.y, color: voiceColor(i, state.count) });
    }
  }

  if (struckPts.length >= 2 && state.mode === 'orbital') {
    state.chordFlashes.push({ points: struckPts, alpha: 0.85 });
  }
}

// ============================================================
// Geometry Helpers
// ============================================================

function getPendulumGeometry() {
  const padX = Math.max(76, state.width * 0.14);
  const padTop = 38;
  const padBot = 52;
  const cx = state.width * 0.52;
  const amp = Math.max(120, Math.min(state.width * 0.34, state.width - cx - 44));
  const spanY = Math.max(180, state.height - padTop - padBot);
  return { cx, amp, padTop, padBot, spanY, padX };
}

function getOrbitalGeometry() {
  const cx = state.width * 0.5;
  const cy = state.height * 0.5;
  const maxR = Math.min(state.width, state.height) * 0.41;
  const minR = maxR * 0.22;
  return { cx, cy, minR, maxR };
}

function getVoiceCanvasPos(idx, voiceState) {
  if (state.mode === 'pendulum') {
    const { cx, amp, padTop, spanY } = getPendulumGeometry();
    const t = state.count > 1 ? idx / (state.count - 1) : 0.5;
    const y = padTop + t * spanY;
    const x = cx + voiceState.x * amp;
    return { x, y };
  }
  const { cx, cy, minR, maxR } = getOrbitalGeometry();
  const r = state.count > 1
    ? maxR - (idx / (state.count - 1)) * (maxR - minR)
    : (minR + maxR) * 0.5;
  const angle = -Math.PI / 2 + voiceState.wrappedPhase;
  return {
    x: cx + Math.cos(angle) * r,
    y: cy + Math.sin(angle) * r,
    r,
    angle,
  };
}

// ============================================================
// Rendering
// ============================================================

function render() {
  const w = state.width;
  const h = state.height;
  ctx.save();
  ctx.clearRect(0, 0, w, h);

  // Subtle observatory radial vignette
  const bgGrad = ctx.createRadialGradient(w * 0.5, h * 0.48, 20, w * 0.5, h * 0.5, Math.max(w, h) * 0.65);
  bgGrad.addColorStop(0, '#12182b');
  bgGrad.addColorStop(0.65, '#090d18');
  bgGrad.addColorStop(1, '#06080f');
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, w, h);

  if (state.mode === 'pendulum') {
    renderPendulumWave();
  } else if (state.mode === 'orbital') {
    renderOrbitalPolyrhythm();
  } else {
    renderEuclideanWheel();
  }

  // Render luminous strike ripples (additive)
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  for (const rp of state.ripples) {
    ctx.beginPath();
    ctx.arc(rp.x, rp.y, rp.r, 0, TWO_PI);
    ctx.strokeStyle = rp.color;
    ctx.globalAlpha = Math.max(0, rp.alpha * 0.55);
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  ctx.restore();

  ctx.restore();
}

function renderPendulumWave() {
  const { cx, amp, padTop, spanY } = getPendulumGeometry();
  const u = ((state.elapsedCycles % 1) + 1) % 1;
  const states = computeVoiceStates(
    state.elapsedCycles,
    state.count,
    state.baseCycles,
    state.cycleSeconds,
    state.ratioMode
  );

  // Update telemetry & Kuramoto symmetry spectrum
  updateWaveHUD(u, states);

  // Draw central Golden Strike String
  const strikeGlow = ctx.createLinearGradient(cx, padTop - 16, cx, padTop + spanY + 16);
  strikeGlow.addColorStop(0, 'rgba(244, 197, 92, 0.06)');
  strikeGlow.addColorStop(0.5, 'rgba(244, 197, 92, 0.48)');
  strikeGlow.addColorStop(1, 'rgba(244, 197, 92, 0.06)');
  ctx.beginPath();
  ctx.moveTo(cx, padTop - 18);
  ctx.lineTo(cx, padTop + spanY + 18);
  ctx.strokeStyle = strikeGlow;
  ctx.lineWidth = 2;
  ctx.stroke();

  // Subtle boundary rails at x = +-amp
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
  ctx.setLineDash([4, 6]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx - amp, padTop);
  ctx.lineTo(cx - amp, padTop + spanY);
  ctx.moveTo(cx + amp, padTop);
  ctx.lineTo(cx + amp, padTop + spanY);
  ctx.stroke();
  ctx.setLineDash([]);

  // Physical length scale reference (left column)
  const maxLen = states[0]?.lengthMeters || 1;
  const points = [];
  state.voiceHitZones = [];

  for (let i = 0; i < states.length; i++) {
    const s = states[i];
    const t = states.length > 1 ? i / (states.length - 1) : 0.5;
    const y = padTop + t * spanY;
    const x = cx + s.x * amp;
    const color = voiceColor(i, states.length);
    const muted = state.mutedVoices.has(i);
    points.push({ x, y, color, muted, s });

    state.voiceHitZones.push({ idx: i, x, y, trackY: y, r: 16 });

    // Horizontal track wire
    ctx.beginPath();
    ctx.moveTo(cx - amp, y);
    ctx.lineTo(cx + amp, y);
    ctx.strokeStyle = muted ? 'rgba(255,255,255,0.03)' : 'rgba(255,255,255,0.075)';
    ctx.lineWidth = 1;
    ctx.stroke();

    // Left-hand physical length bar L_k and note label
    const barMaxW = Math.min(72, cx - amp - 52);
    if (barMaxW > 18) {
      const lenRatio = s.lengthMeters / maxLen;
      const bw = Math.max(4, lenRatio * barMaxW);
      ctx.fillStyle = muted ? 'rgba(140,150,175,0.18)' : voiceColor(i, states.length, 0.45);
      ctx.fillRect(16, y - 2.5, bw, 5);
    }

    ctx.font = '600 10.5px -apple-system, BlinkMacSystemFont, Inter, sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = muted ? 'rgba(154,160,180,0.35)' : 'rgba(225,229,242,0.72)';
    const note = scaleNoteLabel(i, state.scaleId);
    ctx.fillText(note, cx - amp - 12, y);

    // Motion trail ribbon behind bob
    const trail = state.trails[i];
    if (trail && trail.length > 2 && !muted) {
      for (let j = 1; j < trail.length; j++) {
        const a = j / trail.length;
        ctx.beginPath();
        ctx.moveTo(cx + trail[j - 1].x * amp, y);
        ctx.lineTo(cx + trail[j].x * amp, y);
        ctx.strokeStyle = voiceColor(i, states.length, a * 0.36);
        ctx.lineWidth = 2 + a * 3.5;
        ctx.stroke();
      }
    }
  }

  // Luminous Silk Warp Thread connecting consecutive bobs
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.beginPath();
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (i === 0) {
      ctx.moveTo(p.x, p.y);
    } else {
      const prev = points[i - 1];
      const midX = (prev.x + p.x) * 0.5;
      const midY = (prev.y + p.y) * 0.5;
      ctx.quadraticCurveTo(prev.x, prev.y, midX, midY);
    }
  }
  if (points.length > 1) {
    const last = points[points.length - 1];
    ctx.lineTo(last.x, last.y);
  }
  ctx.strokeStyle = 'rgba(160, 210, 255, 0.24)';
  ctx.lineWidth = 2.2;
  ctx.stroke();

  // Secondary even/odd braid threads (pop out magically at u = 1/2!)
  for (let parity = 0; parity < 2; parity++) {
    ctx.beginPath();
    let started = false;
    for (let i = parity; i < points.length; i += 2) {
      const p = points[i];
      if (!started) {
        ctx.moveTo(p.x, p.y);
        started = true;
      } else {
        ctx.lineTo(p.x, p.y);
      }
    }
    ctx.strokeStyle = parity === 0 ? 'rgba(244, 197, 92, 0.22)' : 'rgba(82, 209, 220, 0.22)';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  ctx.restore();

  // Draw glowing pendulum bobs
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const flash = state.voiceFlashes[i] || 0;
    const baseR = Math.max(5.5, Math.min(9.5, spanY / (states.length * 2.6)));
    const r = baseR + flash * 4.5;

    if (!p.muted) {
      const glow = ctx.createRadialGradient(p.x, p.y, 1, p.x, p.y, r * 2.8);
      glow.addColorStop(0, voiceColor(i, states.length, 0.72 + flash * 0.28));
      glow.addColorStop(0.5, voiceColor(i, states.length, 0.22 + flash * 0.3));
      glow.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r * 2.8, 0, TWO_PI);
      ctx.fill();
    }

    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, TWO_PI);
    ctx.fillStyle = p.muted ? '#2b3246' : p.color;
    ctx.fill();

    if (!p.muted) {
      ctx.beginPath();
      ctx.arc(p.x - r * 0.25, p.y - r * 0.25, r * 0.35, 0, TWO_PI);
      ctx.fillStyle = 'rgba(255,255,255,0.75)';
      ctx.fill();
    }
  }
}

function renderOrbitalPolyrhythm() {
  const { cx, cy, minR, maxR } = getOrbitalGeometry();
  const u = ((state.elapsedCycles % 1) + 1) % 1;
  const states = computeVoiceStates(
    state.elapsedCycles,
    state.count,
    state.baseCycles,
    state.cycleSeconds,
    state.ratioMode
  );

  updateWaveHUD(u, states);

  // Draw faint compass rays at 12, 3, 6, 9 o'clock
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.045)';
  ctx.lineWidth = 1;
  for (let q = 0; q < 4; q++) {
    const a = (q * Math.PI) / 2;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(a) * (minR * 0.5), cy + Math.sin(a) * (minR * 0.5));
    ctx.lineTo(cx + Math.cos(a) * (maxR + 18), cy + Math.sin(a) * (maxR + 18));
    ctx.stroke();
  }

  // Golden 12-o'clock Strike Meridian
  const merGrad = ctx.createLinearGradient(cx, cy - minR * 0.6, cx, cy - maxR - 20);
  merGrad.addColorStop(0, 'rgba(244, 197, 92, 0.15)');
  merGrad.addColorStop(0.5, 'rgba(244, 197, 92, 0.78)');
  merGrad.addColorStop(1, 'rgba(244, 197, 92, 0.25)');
  ctx.beginPath();
  ctx.moveTo(cx, cy - minR * 0.65);
  ctx.lineTo(cx, cy - maxR - 18);
  ctx.strokeStyle = merGrad;
  ctx.lineWidth = 2.4;
  ctx.stroke();

  const pts = [];
  state.voiceHitZones = [];

  for (let i = 0; i < states.length; i++) {
    const s = states[i];
    const r = states.length > 1
      ? maxR - (i / (states.length - 1)) * (maxR - minR)
      : (minR + maxR) * 0.5;
    const angle = -Math.PI / 2 + s.wrappedPhase;
    const x = cx + Math.cos(angle) * r;
    const y = cy + Math.sin(angle) * r;
    const color = voiceColor(i, states.length);
    const muted = state.mutedVoices.has(i);
    pts.push({ x, y, r, angle, color, muted });

    state.voiceHitZones.push({ idx: i, x, y, ringR: r, cx, cy, r: 16 });

    // Concentric orbital ring
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, TWO_PI);
    ctx.strokeStyle = muted
      ? 'rgba(255, 255, 255, 0.035)'
      : voiceColor(i, states.length, 0.16 + (state.voiceFlashes[i] || 0) * 0.45);
    ctx.lineWidth = 1.2 + (state.voiceFlashes[i] || 0) * 1.4;
    ctx.stroke();

    // Comet arc trailing behind bead
    if (!muted) {
      const arcLen = 0.55;
      ctx.beginPath();
      ctx.arc(cx, cy, r, angle - arcLen, angle);
      ctx.strokeStyle = voiceColor(i, states.length, 0.45);
      ctx.lineWidth = 3;
      ctx.stroke();
    }
  }

  // Spiral loom web connecting consecutive pearls
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.beginPath();
  for (let i = 0; i < pts.length; i++) {
    if (i === 0) ctx.moveTo(pts[i].x, pts[i].y);
    else ctx.lineTo(pts[i].x, pts[i].y);
  }
  ctx.strokeStyle = 'rgba(130, 195, 255, 0.25)';
  ctx.lineWidth = 1.6;
  ctx.stroke();

  // Chord-flash polygons when voices strike together
  for (const cf of state.chordFlashes) {
    if (cf.points.length < 2) continue;
    ctx.beginPath();
    ctx.moveTo(cf.points[0].x, cf.points[0].y);
    for (let k = 1; k < cf.points.length; k++) {
      ctx.lineTo(cf.points[k].x, cf.points[k].y);
    }
    if (cf.points.length >= 3) ctx.closePath();
    ctx.strokeStyle = `rgba(244, 197, 92, ${cf.alpha * 0.6})`;
    ctx.lineWidth = 1.8;
    ctx.stroke();
  }
  ctx.restore();

  // Pearls
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    const flash = state.voiceFlashes[i] || 0;
    const rad = 5.5 + flash * 4;
    if (!p.muted) {
      const glow = ctx.createRadialGradient(p.x, p.y, 1, p.x, p.y, rad * 3);
      glow.addColorStop(0, voiceColor(i, states.length, 0.75));
      glow.addColorStop(0.5, voiceColor(i, states.length, 0.22));
      glow.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(p.x, p.y, rad * 3, 0, TWO_PI);
      ctx.fill();
    }
    ctx.beginPath();
    ctx.arc(p.x, p.y, rad, 0, TWO_PI);
    ctx.fillStyle = p.muted ? '#2b3246' : p.color;
    ctx.fill();
  }

  // Center emblem showing current symmetry order R1
  const r1 = kuramotoOrder(states.map((s) => s.phase), 1);
  ctx.beginPath();
  ctx.arc(cx, cy, minR * 0.42, 0, TWO_PI);
  ctx.fillStyle = 'rgba(13, 18, 32, 0.85)';
  ctx.fill();
  ctx.strokeStyle = `rgba(244, 197, 92, ${0.25 + r1 * 0.65})`;
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = '#f0eee8';
  ctx.font = '700 13px -apple-system, BlinkMacSystemFont, Inter, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(`${Math.round(u * 100)}%`, cx, cy - 5);
  ctx.fillStyle = 'rgba(154,160,180,0.85)';
  ctx.font = '600 9.5px -apple-system, BlinkMacSystemFont, Inter, sans-serif';
  ctx.fillText('CYCLE', cx, cy + 10);
}

function renderEuclideanWheel() {
  const { cx, cy, minR, maxR } = getOrbitalGeometry();
  const rings = state.euclidRings;
  const ringCount = rings.length;
  state.euclidHitZones = [];

  // HUD updates for Euclidean mode
  const totalBeats = Math.floor(state.euclidStepsElapsed);
  const grandLcm = arrayLcm(rings.map((r) => r.steps), 1e9);
  els.symmetryBadge.textContent =
    state.euclidClock === 'polyrhythm'
      ? `Bar-Locked Cross-Rhythm · ${state.bpm} BPM`
      : `Polymetric LCM: ${grandLcm.toLocaleString()} steps · ${state.bpm} BPM`;
  els.hudRight.textContent = `Step ${totalBeats} · ${rings.map((r) => `E(${r.pulses},${r.steps})`).join(' · ')}`;

  // If Bar-Locked, draw a single unified golden radar hand
  if (state.euclidClock === 'polyrhythm') {
    const barFrac = ((state.euclidStepsElapsed / 16) % 1 + 1) % 1;
    const beamA = -Math.PI / 2 + barFrac * TWO_PI;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + Math.cos(beamA) * (maxR + 18), cy + Math.sin(beamA) * (maxR + 18));
    ctx.strokeStyle = 'rgba(244, 197, 92, 0.55)';
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  for (let i = 0; i < ringCount; i++) {
    const ring = rings[i];
    const r = ringCount === 1
      ? (minR + maxR) * 0.5
      : maxR - (i / (ringCount - 1)) * (maxR - minR);
    const color = voiceColor(i, ringCount);

    // Base ring circle
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, TWO_PI);
    ctx.strokeStyle = ring.muted ? 'rgba(255,255,255,0.05)' : voiceColor(i, ringCount, 0.24 + ring.flash * 0.35);
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Compute vertex positions and inscribed Euclidean polygon
    const activePts = [];
    for (let s = 0; s < ring.steps; s++) {
      const a = -Math.PI / 2 + (s / ring.steps) * TWO_PI;
      const vx = cx + Math.cos(a) * r;
      const vy = cy + Math.sin(a) * r;
      const isHit = ring.pattern[s] === 1;
      if (isHit) activePts.push({ x: vx, y: vy, step: s });
      state.euclidHitZones.push({ ringIdx: i, stepIdx: s, x: vx, y: vy, r: 12 });
    }

    // Draw inscribed Euclidean Polygon
    if (activePts.length >= 2 && !ring.muted) {
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      ctx.beginPath();
      ctx.moveTo(activePts[0].x, activePts[0].y);
      for (let k = 1; k < activePts.length; k++) {
        ctx.lineTo(activePts[k].x, activePts[k].y);
      }
      if (activePts.length >= 3) ctx.closePath();
      ctx.fillStyle = voiceColor(i, ringCount, 0.06 + ring.flash * 0.12);
      ctx.fill();
      ctx.strokeStyle = voiceColor(i, ringCount, 0.48 + ring.flash * 0.4);
      ctx.lineWidth = 1.8 + ring.flash * 1.4;
      ctx.stroke();
      ctx.restore();
    }

    // Ring-specific smooth playhead bead (in polymeter mode)
    const ringFrac = state.euclidClock === 'polyrhythm'
      ? ((state.euclidStepsElapsed / 16) % 1 + 1) % 1
      : (((state.euclidStepsElapsed / ring.steps) % 1) + 1) % 1;
    const headA = -Math.PI / 2 + ringFrac * TWO_PI;
    const hx = cx + Math.cos(headA) * r;
    const hy = cy + Math.sin(headA) * r;

    ctx.beginPath();
    ctx.arc(hx, hy, 4, 0, TWO_PI);
    ctx.fillStyle = ring.muted ? 'rgba(255,255,255,0.25)' : '#fff4d4';
    ctx.fill();

    // Draw step vertices (pulses bright, rests subtle hollow dots)
    for (let s = 0; s < ring.steps; s++) {
      const a = -Math.PI / 2 + (s / ring.steps) * TWO_PI;
      const vx = cx + Math.cos(a) * r;
      const vy = cy + Math.sin(a) * r;
      const isHit = ring.pattern[s] === 1;
      const isActive = s === ring.activeVertex && ring.flash > 0.1;

      if (isHit) {
        const rad = isActive ? 7.5 + ring.flash * 3 : 5.5;
        ctx.beginPath();
        ctx.arc(vx, vy, rad, 0, TWO_PI);
        ctx.fillStyle = ring.muted ? '#333b52' : color;
        ctx.fill();
        if (isActive && !ring.muted) {
          ctx.beginPath();
          ctx.arc(vx, vy, rad * 0.45, 0, TWO_PI);
          ctx.fillStyle = '#ffffff';
          ctx.fill();
        }
      } else {
        ctx.beginPath();
        ctx.arc(vx, vy, 3.2, 0, TWO_PI);
        ctx.fillStyle = '#0e1320';
        ctx.fill();
        ctx.strokeStyle = 'rgba(255,255,255,0.22)';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    }
  }

  // Chord flashes across simultaneous Euclidean pulses
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  for (const cf of state.chordFlashes) {
    if (cf.points.length < 2) continue;
    ctx.beginPath();
    ctx.moveTo(cf.points[0].x, cf.points[0].y);
    for (let k = 1; k < cf.points.length; k++) ctx.lineTo(cf.points[k].x, cf.points[k].y);
    if (cf.points.length >= 3) ctx.closePath();
    ctx.strokeStyle = `rgba(244, 197, 92, ${cf.alpha * 0.65})`;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  ctx.restore();

  // Center medallion
  ctx.beginPath();
  ctx.arc(cx, cy, minR * 0.46, 0, TWO_PI);
  ctx.fillStyle = 'rgba(13, 18, 32, 0.9)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(82, 209, 220, 0.45)';
  ctx.lineWidth = 1.8;
  ctx.stroke();
  ctx.fillStyle = '#f0eee8';
  ctx.font = '700 12px -apple-system, BlinkMacSystemFont, Inter, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('BJORKLUND', cx, cy - 5);
  ctx.fillStyle = 'rgba(154,160,180,0.85)';
  ctx.font = '600 10px -apple-system, BlinkMacSystemFont, Inter, sans-serif';
  ctx.fillText('E(k, n)', cx, cy + 9);
}

function updateWaveHUD(u, states) {
  const phases = states.map((s) => s.phase);
  for (let m = 1; m <= 4; m++) {
    const r = kuramotoOrder(phases, m);
    els.barR[m].style.height = `${Math.max(4, Math.round(r * 100))}%`;
    els.valR[m].textContent = r.toFixed(2);
  }
  els.symmetryBadge.textContent = describeSymmetry(u, state.ratioMode);
  const sec = (u * state.cycleSeconds).toFixed(1);
  els.hudRight.textContent = `Cycle ${(u * 100).toFixed(1)}% · ${sec}s / ${state.cycleSeconds}s`;

  // Sync scrubber without fighting pointer drag
  if (document.activeElement !== els.phaseScrubber) {
    els.phaseScrubber.value = u.toFixed(4);
  }
}

// ============================================================
// Interaction & Resize
// ============================================================

function markInteraction() {
  state.lastInteractionMs = performance.now();
  if (state.idlePaused) {
    state.idlePaused = false;
    state.playing = true;
    syncPlayButton();
  }
}

function syncPlayButton() {
  els.playBtn.textContent = state.playing ? '⏸ Pause' : '▶ Play';
}

function resizeCanvas() {
  const rect = canvas.getBoundingClientRect();
  state.dpr = Math.min(2, window.devicePixelRatio || 1);
  state.width = Math.max(320, Math.round(rect.width));
  state.height = Math.max(320, Math.round(rect.height));
  canvas.width = Math.round(state.width * state.dpr);
  canvas.height = Math.round(state.height * state.dpr);
  ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
}

canvas.addEventListener('click', (ev) => {
  markInteraction();
  const rect = canvas.getBoundingClientRect();
  const mx = ev.clientX - rect.left;
  const my = ev.clientY - rect.top;

  if (state.mode === 'euclidean') {
    for (const hz of state.euclidHitZones) {
      if (Math.hypot(mx - hz.x, my - hz.y) <= hz.r + 3) {
        const ring = state.euclidRings[hz.ringIdx];
        ring.pattern[hz.stepIdx] = ring.pattern[hz.stepIdx] ? 0 : 1;
        ring.pulses = ring.pattern.reduce((a, b) => a + b, 0);
        const freq = scaleFrequency(ring.noteIdx, state.scaleId, state.rootHz, state.tuning);
        synth.trigger(freq, 0.75, 0, true);
        spawnRipple(hz.x, hz.y, voiceColor(hz.ringIdx, state.euclidRings.length), 34);
        renderEuclideanControls();
        return;
      }
    }
    return;
  }

  // Pendulum or Orbital click: find closest bob or ring/row
  let bestIdx = -1;
  let bestDist = Infinity;
  for (const hz of state.voiceHitZones) {
    let d;
    if (state.mode === 'pendulum') {
      d = Math.abs(my - hz.trackY);
    } else {
      const distCenter = Math.hypot(mx - hz.cx, my - hz.cy);
      d = Math.abs(distCenter - hz.ringR);
    }
    if (d < bestDist) {
      bestDist = d;
      bestIdx = hz.idx;
    }
  }

  if (bestIdx >= 0 && bestDist < 22) {
    if (ev.shiftKey) {
      if (state.mutedVoices.has(bestIdx)) state.mutedVoices.delete(bestIdx);
      else state.mutedVoices.add(bestIdx);
    } else {
      const hz = state.voiceHitZones[bestIdx];
      pluckVoice(bestIdx, hz.x, hz.y, true);
    }
  }
});

// Controls wiring
els.playBtn.addEventListener('click', () => {
  markInteraction();
  state.playing = !state.playing;
  syncPlayButton();
  if (!state.playing) synth.suspend();
  else synth.resumeIfEnabled();
});

els.resetBtn.addEventListener('click', () => {
  markInteraction();
  state.elapsedCycles = 0;
  state.euclidStepsElapsed = 0;
  state.ripples = [];
  state.chordFlashes = [];
  initVoiceBuffers();
});

els.audioBtn.addEventListener('click', async () => {
  markInteraction();
  const next = !synth.enabled;
  await synth.setEnabled(next);
  els.audioBtn.textContent = next ? '🔊 Sound On' : '🔇 Sound Off';
  els.audioBtn.classList.toggle('btn-audio-on', next);
  if (next) {
    // Gentle welcoming arpeggio chime on C-G so user immediately hears the timbre
    synth.trigger(scaleFrequency(0, state.scaleId, state.rootHz, state.tuning), 0.55, -0.25, true);
    setTimeout(() => {
      if (synth.enabled) synth.trigger(scaleFrequency(3, state.scaleId, state.rootHz, state.tuning), 0.55, 0.25, true);
    }, 95);
  }
});

els.segBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    markInteraction();
    state.mode = btn.dataset.mode;
    syncModeUI();
  });
});

els.phaseScrubber.addEventListener('input', () => {
  markInteraction();
  const u = Number(els.phaseScrubber.value);
  state.elapsedCycles = Math.floor(state.elapsedCycles) + u;
  initVoiceBuffers();
});

els.bookmarks.forEach((btn) => {
  btn.addEventListener('click', () => {
    markInteraction();
    const u = Number(btn.dataset.u);
    state.elapsedCycles = Math.floor(state.elapsedCycles) + u;
    initVoiceBuffers();
  });
});

els.countSlider.addEventListener('input', () => {
  markInteraction();
  state.count = Number(els.countSlider.value);
  els.countVal.textContent = String(state.count);
  initVoiceBuffers();
});

els.baseSlider.addEventListener('input', () => {
  markInteraction();
  state.baseCycles = Number(els.baseSlider.value);
  els.baseVal.textContent = String(state.baseCycles);
  initVoiceBuffers();
});

els.speedSlider.addEventListener('input', () => {
  markInteraction();
  state.speed = Number(els.speedSlider.value);
  els.speedVal.textContent = `${state.speed.toFixed(2)}×`;
});

els.ratioSelect.addEventListener('change', () => {
  markInteraction();
  state.ratioMode = els.ratioSelect.value;
  initVoiceBuffers();
});

els.triggerSelect.addEventListener('change', () => {
  markInteraction();
  state.triggerMode = els.triggerSelect.value;
});

els.bpmSlider.addEventListener('input', () => {
  markInteraction();
  state.bpm = Number(els.bpmSlider.value);
  els.bpmVal.textContent = `${state.bpm} BPM`;
});

els.euclidClockSelect.addEventListener('change', () => {
  markInteraction();
  state.euclidClock = els.euclidClockSelect.value;
  renderEuclideanControls();
});

els.timbreSelect.addEventListener('change', () => {
  markInteraction();
  state.timbre = els.timbreSelect.value;
  synth.setTimbre(state.timbre);
});

els.scaleSelect.addEventListener('change', () => {
  markInteraction();
  state.scaleId = els.scaleSelect.value;
  renderEuclideanControls();
});

els.tuningSelect.addEventListener('change', () => {
  markInteraction();
  state.tuning = els.tuningSelect.value;
  updateTuningInfo();
});

els.volSlider.addEventListener('input', () => {
  markInteraction();
  const pct = Number(els.volSlider.value);
  els.volVal.textContent = `${pct}%`;
  synth.setVolume(pct / 100);
});

window.addEventListener('keydown', (ev) => {
  if (ev.target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(ev.target.tagName)) return;
  if (ev.code === 'Space') {
    ev.preventDefault();
    els.playBtn.click();
  } else if (ev.key === 'm' || ev.key === 'M') {
    els.audioBtn.click();
  } else if (ev.key === 'r' || ev.key === 'R') {
    els.resetBtn.click();
  } else if (ev.key === '1') {
    state.mode = 'pendulum';
    syncModeUI();
  } else if (ev.key === '2') {
    state.mode = 'orbital';
    syncModeUI();
  } else if (ev.key === '3') {
    state.mode = 'euclidean';
    syncModeUI();
  }
});

// Power-saving visibility & idle auto-pause
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    synth.suspend();
  } else if (state.playing) {
    state.lastFrameMs = performance.now();
    synth.resumeIfEnabled();
  }
});

window.addEventListener('resize', resizeCanvas);

// Expose tiny debug hook for automated Chromium verification
window.__HARMONIC_LOOM__ = {
  state,
  applyPreset,
  jumpToPhase(u) {
    state.elapsedCycles = u;
    initVoiceBuffers();
    render();
  },
  setMode(mode) {
    state.mode = mode;
    syncModeUI();
    render();
  },
};

// ============================================================
// Main Loop
// ============================================================

function loop(now) {
  if (!document.hidden) {
    const dt = state.lastFrameMs ? Math.min(0.05, (now - state.lastFrameMs) / 1000) : 0.016;
    state.lastFrameMs = now;

    // Auto-pause after 180s idle ONLY if audio is off (never interrupt active music listening)
    if (state.playing && !synth.enabled && now - state.lastInteractionMs > 180000) {
      state.playing = false;
      state.idlePaused = true;
      syncPlayButton();
    }

    stepSimulation(dt);
    render();
  } else {
    state.lastFrameMs = now;
  }
  requestAnimationFrame(loop);
}

// Boot
buildPresetStrip();
resizeCanvas();
applyPreset(PRESETS[0].id);
requestAnimationFrame(loop);
