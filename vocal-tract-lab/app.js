import {
  DEFAULT_ARTICULATION,
  DEFAULT_N,
  DEFAULT_NOSE_N,
  NOSE_START,
  PHONEME_PRESETS,
  PHRASE_LIBRARY,
  analyzeVocalTract,
  clamp,
  computeTractDiameters,
  evaluatePhraseFrame,
  interpolateArticulation,
} from './tract_physics.js';
import { VocalTractAudioEngine } from './audio_engine.js';

// ============================================================================
// STATE & AUDIO ENGINE
// ============================================================================
const engine = new VocalTractAudioEngine();

const state = {
  activeBench: 'tract', // 'tract' | 'kempelen' | 'coart'
  voiceOn: false,
  sourceMode: 'human',  // 'human' | 'kempelen'
  pitchHz: 140,
  masterGain: 0.62,
  tenseness: 0.68,
  trillHold: false,
  activePhoneme: 'schwa',

  // Current physical articulation
  art: { ...DEFAULT_ARTICULATION },
  // Target for smooth click-to-vowel glides
  targetArt: null,

  // Extra consonant excitations
  voicing: 1.0,
  fricative: 0.0,
  fricFreq: 4200,
  aspiration: 0.0,
  trill: 0.0,

  // Live analysis & telemetry
  analysis: null,
  oralP: new Float32Array(DEFAULT_N),
  nasalP: new Float32Array(DEFAULT_NOSE_N),
  rms: 0,
  vowelTrail: [],

  // Bench II Kempelen physical rig
  kemp: {
    bellows: 0.0,
    bellowsHeld: false,
    nostrils: false,
    trill: false,
    whistleS: false,
    whistleSH: false,
    handCover: 0.22,  // 0 = wide open (/a/), 1 = tightly cupped (/u/ or /m/)
    squeeze: 0.35,    // 0 = back open, 1 = front narrow (/i/)
  },

  // Bench III Coarticulation sequencer
  coart: {
    phraseKey: 'mama_papa',
    mode: 'coarticulated', // 'coarticulated' | 'chopped'
    glideMs: 85,
    speed: 1.0,
    playing: false,
    playOnBench: 'coart', // 'coart' | 'kempelen'
    startTime: 0,
    elapsed: 0,
    customSeq: ['m', 'a', 'r', 'i', 'a'],
    useCustom: false,
    trackCache: null,
  },
};

// Precompute exact waveguide (F1, F2) reference coordinates for the 7 cardinal vowels
const VOWEL_KEYS = ['i', 'e', 'ae', 'a', 'o', 'u', 'schwa'];
const CONSONANT_KEYS = ['m', 'n', 'ng', 's', 'sh', 'p', 't', 'l', 'r', 'h'];
const VOWEL_REFS = {};
for (const k of VOWEL_KEYS) {
  const res = analyzeVocalTract(PHONEME_PRESETS[k].state);
  VOWEL_REFS[k] = {
    key: k,
    symbol: PHONEME_PRESETS[k].symbol,
    f1: res.formants[0]?.freq ?? PHONEME_PRESETS[k].targetF1,
    f2: res.formants[1]?.freq ?? PHONEME_PRESETS[k].targetF2,
  };
}

// ============================================================================
// DOM REFERENCES
// ============================================================================
const $ = (id) => document.getElementById(id);
const cvTract = $('cv-tract');
const cvSpectrum = $('cv-spectrum');
const cvQuad = $('cv-quad');
const cvKempelen = $('cv-kempelen');
const cvCoart = $('cv-coart');

const btnVoice = $('btn-voice');
const btnVoiceLabel = $('btn-voice-label');
const slPitch = $('sl-pitch');
const outPitch = $('out-pitch');
const slVol = $('sl-vol');

const slLength = $('sl-length');
const outLength = $('out-length');
const slVelum = $('sl-velum');
const outVelum = $('out-velum');
const slRound = $('sl-round');
const outRound = $('out-round');
const slTense = $('sl-tense');
const outTense = $('out-tense');
const slJaw = $('sl-jaw');
const outJaw = $('out-jaw');
const btnTrillHold = $('btn-trill-hold');
const btnTipClear = $('btn-tip-clear');

const pillPhoneme = $('pill-phoneme');
const pillNasal = $('pill-nasal');
const readoutFormants = $('readout-formants');
const tractNote = $('tract-note');

const kbtnBellows = $('kbtn-bellows');
const kbtnNostril = $('kbtn-nostril');
const kbtnTrill = $('kbtn-trill');
const kbtnS = $('kbtn-s');
const kbtnSH = $('kbtn-sh');
const slKBellows = $('sl-kbellows');
const outKBellows = $('out-kbellows');
const slKCover = $('sl-kcover');
const outKCover = $('out-kcover');
const slKSqueeze = $('sl-ksqueeze');
const outKSqueeze = $('out-ksqueeze');
const pillKempStatus = $('pill-kemp-status');

const btnPlayPhrase = $('btn-play-phrase');
const coartTitle = $('coart-title');
const coartSubtitle = $('coart-subtitle');
const slGlide = $('sl-glide');
const outGlide = $('out-glide');
const slSpeed = $('sl-speed');
const outSpeed = $('out-speed');
const customTape = $('custom-tape');

// ============================================================================
// HIGH-DPI CANVAS HELPER
// ============================================================================
function prepCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.width;
  const h = canvas.height;
  if (canvas._logicalW !== w || canvas._logicalH !== h || canvas._dpr !== dpr) {
    canvas._logicalW = w;
    canvas._logicalH = h;
    canvas._dpr = dpr;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function getLogicalCoords(canvas, clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const w = canvas._logicalW || canvas.width;
  const h = canvas._logicalH || canvas.height;
  return {
    x: ((clientX - rect.left) / rect.width) * w,
    y: ((clientY - rect.top) / rect.height) * h,
  };
}

// ============================================================================
// ACOUSTIC SYNC & ANALYSIS
// ============================================================================
let analysisDirty = true;

function markDirty() {
  analysisDirty = true;
}

function syncAudioParams() {
  if (!engine.ready) return;
  let bellows = state.voiceOn ? 0.90 : 0.0;
  let voicing = state.voicing;
  let fricative = state.fricative;
  let fricFreq = state.fricFreq;
  let aspiration = state.aspiration;
  let trill = state.trillHold ? 1.0 : state.trill;
  let pitchHz = state.pitchHz;

  if (state.activeBench === 'kempelen' && !state.coart.playing) {
    bellows = Math.max(state.kemp.bellows, state.kemp.bellowsHeld ? 0.92 : 0.0, state.voiceOn ? 0.85 : 0.0);
    trill = state.kemp.trill ? 1.0 : 0.0;
    if (state.kemp.whistleS) {
      fricative = 0.95; fricFreq = 5600; voicing = 0.0;
    } else if (state.kemp.whistleSH) {
      fricative = 0.92; fricFreq = 2700; voicing = 0.0;
    } else {
      fricative = 0.0; voicing = 1.0;
    }
  }

  engine.setArticulation(state.art);
  engine.setParams({
    pitchHz,
    bellows,
    voicing,
    tenseness: state.tenseness,
    aspiration,
    fricative,
    fricFreq,
    trill,
    sourceMode: state.sourceMode,
    masterGain: state.masterGain,
  });
}

function runAnalysisNow() {
  state.analysis = analyzeVocalTract(state.art, { fftSize: 1024, maxFreq: 4200 });
  analysisDirty = false;

  const fmts = state.analysis.formants;
  const f1 = fmts[0]?.freq;
  const f2 = fmts[1]?.freq;
  const f3 = fmts[2]?.freq;

  readoutFormants.innerHTML =
    `<span class="f1">F1 ${f1 ? Math.round(f1) : '—'}</span>` +
    `<span class="f2">F2 ${f2 ? Math.round(f2) : '—'}</span>` +
    `<span class="f3">F3 ${f3 ? Math.round(f3) : '—'}</span>`;

  const nPct = Math.round(state.analysis.nasalFraction * 100);
  pillNasal.textContent = nPct > 1 ? `Nasal ${nPct}%` : 'Oral 100%';

  if (f1 && f2 && f1 < 950 && f2 < 2750) {
    const last = state.vowelTrail[state.vowelTrail.length - 1];
    if (!last || Math.hypot(last.f1 - f1, last.f2 - f2) > 12) {
      state.vowelTrail.push({ f1, f2 });
      if (state.vowelTrail.length > 26) state.vowelTrail.shift();
    }
  }
}

function syncSlidersFromArt() {
  slLength.value = state.art.tractLengthCm.toFixed(1);
  outLength.textContent = `${state.art.tractLengthCm.toFixed(1)} cm`;
  slVelum.value = state.art.velumDiameter.toFixed(2);
  outVelum.textContent = `${state.art.velumDiameter.toFixed(2)} cm`;
  slRound.value = state.art.lipProtrusion.toFixed(2);
  outRound.textContent = `${Math.round(state.art.lipProtrusion * 100)}%`;
  slTense.value = state.tenseness.toFixed(2);
  outTense.textContent = `${Math.round(state.tenseness * 100)}%`;
  slJaw.value = state.art.jawOpen.toFixed(2);
  outJaw.textContent = `${Math.round(state.art.jawOpen * 100)}%`;
}

function applyPhoneme(key, { smooth = true } = {}) {
  const p = PHONEME_PRESETS[key];
  if (!p) return;
  state.activePhoneme = key;
  const nextArt = { ...DEFAULT_ARTICULATION, ...p.state, tractLengthCm: state.art.tractLengthCm };
  if (smooth) {
    state.targetArt = nextArt;
  } else {
    state.art = nextArt;
    state.targetArt = null;
  }
  state.voicing = p.voicing ?? 1.0;
  state.tenseness = p.tenseness ?? 0.68;
  state.fricative = p.fricative ?? 0.0;
  state.fricFreq = p.fricFreq ?? 4200;
  state.aspiration = p.aspiration ?? 0.0;
  state.trill = p.trill ?? 0.0;

  pillPhoneme.textContent = `/${p.symbol}/ ${p.label.split(' ')[0] === '/' + p.symbol + '/' ? p.label.slice(p.symbol.length + 3) : p.label}`;
  tractNote.textContent = p.desc;

  document.querySelectorAll('#chips-vowels .chip, #chips-consonants .chip').forEach((el) => {
    el.classList.toggle('active', el.dataset.key === key);
  });
  syncSlidersFromArt();
  markDirty();
  syncAudioParams();
}

// ============================================================================
// BENCH I: MIDSAGITTAL TRACT GEOMETRY & DRAWING
// ============================================================================
// Single C-infinity smooth cubic Bezier centerline for 44 oral sections
// (glottis -> pharynx -> smooth velar arch -> hard palate -> lips) — zero normal kinks!
function oralCenterPoint(i, N = DEFAULT_N) {
  const u = i / (N - 1); // 0 = glottis, 1 = lips
  const p0 = { x: 132, y: 368 };
  const p1 = { x: 124, y: 142 };
  const p2 = { x: 356, y: 120 };
  const p3 = { x: 568, y: 224 };
  const mt = 1 - u;
  return {
    x: mt * mt * mt * p0.x + 3 * mt * mt * u * p1.x + 3 * mt * u * u * p2.x + u * u * u * p3.x,
    y: mt * mt * mt * p0.y + 3 * mt * mt * u * p1.y + 3 * mt * u * u * p2.y + u * u * u * p3.y,
  };
}

function nasalCenterPoint(j, M = DEFAULT_NOSE_N) {
  const u = j / (M - 1);
  // Branches cleanly from oral section NOSE_START (velum) up over the palate to the nostrils
  const vPt = oralCenterPoint(NOSE_START, DEFAULT_N);
  const p0 = { x: vPt.x + 2, y: vPt.y - 10 };
  const p1 = { x: 266, y: 64 };
  const p2 = { x: 452, y: 66 };
  const p3 = { x: 558, y: 136 };
  const mt = 1 - u;
  const x = mt * mt * mt * p0.x + 3 * mt * mt * u * p1.x + 3 * mt * u * u * p2.x + u * u * u * p3.x;
  const y = mt * mt * mt * p0.y + 3 * mt * mt * u * p1.y + 3 * mt * u * u * p2.y + u * u * u * p3.y;
  return { x, y };
}

function buildTubeGeometry(centerFn, diameters, scalePx = 15.5) {
  const N = diameters.length;
  const pts = [];
  for (let i = 0; i < N; i++) pts.push(centerFn(i, N));
  const upper = [];
  const lower = [];
  const normals = [];
  for (let i = 0; i < N; i++) {
    const prev = pts[Math.max(0, i - 1)];
    const next = pts[Math.min(N - 1, i + 1)];
    const dx = next.x - prev.x;
    const dy = next.y - prev.y;
    const len = Math.hypot(dx, dy) || 1;
    // Normal pointing "up/back" (roof of tract)
    const nx = dy / len;
    const ny = -dx / len;
    normals.push({ nx, ny });
    const halfW = diameters[i] * scalePx * 0.5;
    // Fixed bony roof bias: roof moves less, tongue/floor moves more (anatomically realistic!)
    upper.push({ x: pts[i].x + nx * (halfW * 0.72 + 4), y: pts[i].y + ny * (halfW * 0.72 + 4) });
    lower.push({ x: pts[i].x - nx * (halfW * 1.28 - 4), y: pts[i].y - ny * (halfW * 1.28 - 4) });
  }
  return { pts, upper, lower, normals };
}

// Compute live handle positions for direct canvas dragging
function getTractHandles() {
  const { diameters, noseDiameters } = state.analysis || computeTractDiameters(state.art);
  const oral = buildTubeGeometry(oralCenterPoint, diameters, 15.5);
  const nasal = buildTubeGeometry(nasalCenterPoint, noseDiameters, 13.0);

  const tIdx = clamp(Math.round(state.art.tongueIndex * (DEFAULT_N - 1)), 6, DEFAULT_N - 5);
  const tongueHandle = {
    x: oral.lower[tIdx].x,
    y: oral.lower[tIdx].y + 8,
  };
  const lipHandle = {
    x: oral.pts[DEFAULT_N - 1].x + 12 + state.art.lipProtrusion * 18,
    y: oral.lower[DEFAULT_N - 1].y + 4,
  };
  const velumHandle = {
    x: nasal.pts[2].x + 4,
    y: nasal.pts[2].y - state.art.velumDiameter * 11,
  };
  return { oral, nasal, tongueHandle, lipHandle, velumHandle };
}

function drawTractCanvas(nowSec) {
  const { ctx, w, h } = prepCanvas(cvTract);
  ctx.clearRect(0, 0, w, h);

  // Subtle dark anatomical grid backdrop
  ctx.fillStyle = '#0c0908';
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(216, 167, 92, 0.05)';
  ctx.lineWidth = 1;
  for (let gx = 40; gx < w; gx += 40) {
    ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke();
  }
  for (let gy = 40; gy < h; gy += 40) {
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
  }

  // Stylized head/profile engraving silhouette in background
  ctx.save();
  ctx.strokeStyle = 'rgba(216, 167, 92, 0.16)';
  ctx.fillStyle = 'rgba(38, 28, 22, 0.35)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(64, 410);
  ctx.quadraticCurveTo(56, 210, 128, 86);
  ctx.quadraticCurveTo(240, 16, 435, 32);
  ctx.quadraticCurveTo(516, 44, 558, 92);
  ctx.lineTo(594, 134); // nose tip
  ctx.lineTo(568, 152); // under nose
  ctx.lineTo(584, 194); // upper lip outer
  ctx.quadraticCurveTo(594, 224, 582, 254); // lips
  ctx.lineTo(564, 300); // chin
  ctx.quadraticCurveTo(515, 344, 385, 348);
  ctx.quadraticCurveTo(280, 355, 252, 410);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.restore();

  const { oral, nasal, tongueHandle, lipHandle, velumHandle } = getTractHandles();
  const { diameters, noseDiameters } = state.analysis || computeTractDiameters(state.art);

  // Helper to draw pressure-illuminated acoustic tube
  const drawTube = (geom, pressureArr, diams, isNasal) => {
    const N = geom.pts.length;
    // Dark lumen cavity
    ctx.beginPath();
    ctx.moveTo(geom.upper[0].x, geom.upper[0].y);
    for (let i = 1; i < N; i++) ctx.lineTo(geom.upper[i].x, geom.upper[i].y);
    for (let i = N - 1; i >= 0; i--) ctx.lineTo(geom.lower[i].x, geom.lower[i].y);
    ctx.closePath();
    ctx.fillStyle = isNasal ? 'rgba(18, 32, 44, 0.85)' : 'rgba(24, 14, 12, 0.92)';
    ctx.fill();

    // Per-section standing-wave pressure glow
    const liveActive = (state.voiceOn || state.coart.playing || state.kemp.bellows > 0.05) && state.rms > 0.002;
    for (let i = 0; i < N - 1; i++) {
      if (diams[i] < 0.03 && diams[i + 1] < 0.03) continue;
      let pVal;
      if (liveActive) {
        pVal = clamp(pressureArr[i] * 2.8, -1, 1);
      } else {
        // Gentle preview of F1/F2 standing-wave eigenmode so tube feels acoustically alive even when silent
        const u = i / (N - 1);
        const env = isNasal ? (state.art.velumDiameter > 0.05 ? 0.35 : 0.0) : 0.28;
        pVal = env * Math.cos(u * Math.PI * 0.5) * Math.sin(nowSec * 2.4 - u * 4.2);
      }
      const mag = Math.abs(pVal);
      if (mag < 0.015) continue;
      ctx.beginPath();
      ctx.moveTo(geom.upper[i].x, geom.upper[i].y);
      ctx.lineTo(geom.upper[i + 1].x, geom.upper[i + 1].y);
      ctx.lineTo(geom.lower[i + 1].x, geom.lower[i + 1].y);
      ctx.lineTo(geom.lower[i].x, geom.lower[i].y);
      ctx.closePath();
      if (isNasal) {
        ctx.fillStyle = `rgba(78, 168, 222, ${0.14 + mag * 0.55})`;
      } else if (pVal >= 0) {
        ctx.fillStyle = `rgba(224, 90, 71, ${0.12 + mag * 0.58})`;
      } else {
        ctx.fillStyle = `rgba(78, 168, 222, ${0.10 + mag * 0.45})`;
      }
      ctx.fill();
    }

    // Anatomical tube walls
    ctx.strokeStyle = isNasal
      ? (state.art.velumDiameter > 0.05 ? '#6bbbe8' : 'rgba(78, 168, 222, 0.32)')
      : '#d8a75c';
    ctx.lineWidth = isNasal ? 1.8 : 2.3;
    ctx.beginPath();
    ctx.moveTo(geom.upper[0].x, geom.upper[0].y);
    for (let i = 1; i < N; i++) ctx.lineTo(geom.upper[i].x, geom.upper[i].y);
    ctx.stroke();

    ctx.strokeStyle = isNasal
      ? (state.art.velumDiameter > 0.05 ? '#6bbbe8' : 'rgba(78, 168, 222, 0.32)')
      : '#e06c58';
    ctx.beginPath();
    ctx.moveTo(geom.lower[0].x, geom.lower[0].y);
    for (let i = 1; i < N; i++) ctx.lineTo(geom.lower[i].x, geom.lower[i].y);
    ctx.stroke();
  };

  // Draw nasal branch then oral tract
  drawTube(nasal, state.nasalP, noseDiameters, true);
  drawTube(oral, state.oralP, diameters, false);

  // Draw filled Tongue muscle mass beneath oral floor (sections 12..39)
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(oral.lower[10].x, oral.lower[10].y);
  for (let i = 11; i <= 40; i++) ctx.lineTo(oral.lower[i].x, oral.lower[i].y);
  ctx.quadraticCurveTo(430, 326, 260, 324);
  ctx.quadraticCurveTo(212, 315, oral.lower[10].x, oral.lower[10].y);
  ctx.closePath();
  const tgGrad = ctx.createLinearGradient(240, 180, 380, 330);
  tgGrad.addColorStop(0, 'rgba(184, 66, 52, 0.42)');
  tgGrad.addColorStop(1, 'rgba(92, 32, 26, 0.25)');
  ctx.fillStyle = tgGrad;
  ctx.fill();
  ctx.restore();

  // Glottal vocal-fold reed indicator at bottom-left
  const glot = oral.pts[0];
  const glotPulse = (state.voiceOn || state.coart.playing) ? 4 + 4 * Math.sin(nowSec * 36) : 3;
  ctx.fillStyle = state.sourceMode === 'kempelen' ? '#f0c983' : '#e05a47';
  ctx.beginPath();
  ctx.ellipse(glot.x, glot.y + 4, 16, glotPulse, 0, 0, Math.PI * 2);
  ctx.fill();

  // Radiating sound wave arcs outside lips & nostrils when voiced!
  const activeSound = state.voiceOn || state.coart.playing;
  if (activeSound) {
    const lipPt = oral.pts[DEFAULT_N - 1];
    const nosePt = nasal.pts[DEFAULT_NOSE_N - 1];
    const nasalFrac = state.analysis?.nasalFraction ?? 0;
    for (let k = 0; k < 3; k++) {
      const phase = ((nowSec * 1.9 + k / 3) % 1);
      const rad = 14 + phase * 62;
      const alpha = (1 - phase) * 0.65;
      if (state.art.lipDiameter > 0.05) {
        ctx.strokeStyle = `rgba(240, 201, 131, ${alpha * (1 - nasalFrac * 0.7)})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(lipPt.x + 8, lipPt.y, rad, -0.55, 0.55);
        ctx.stroke();
      }
      if (state.art.velumDiameter > 0.05) {
        ctx.strokeStyle = `rgba(78, 168, 222, ${alpha * Math.max(0.35, nasalFrac)})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(nosePt.x + 6, nosePt.y, rad * 0.72, -0.45, 0.55);
        ctx.stroke();
      }
    }
  }

  // Interactive Draggable Handles
  const drawHandle = (pt, label, color, sublabel) => {
    ctx.save();
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 13, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(16, 12, 10, 0.85)';
    ctx.fill();
    ctx.lineWidth = 2.4;
    ctx.strokeStyle = color;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();

    ctx.font = '600 11px -apple-system, sans-serif';
    ctx.fillStyle = '#f3e9d8';
    ctx.textAlign = 'center';
    ctx.fillText(label, pt.x, pt.y + 26);
    if (sublabel) {
      ctx.font = '10px ui-monospace, monospace';
      ctx.fillStyle = '#b5a38e';
      ctx.fillText(sublabel, pt.x, pt.y + 38);
    }
    ctx.restore();
  };

  drawHandle(tongueHandle, 'Tongue', '#e05a47', `d=${state.art.tongueDiameter.toFixed(1)}cm`);
  drawHandle(lipHandle, 'Lips', '#f0c983', `d=${state.art.lipDiameter.toFixed(1)}cm`);
  drawHandle(velumHandle, 'Velum', '#4ea8de', state.art.velumDiameter > 0.05 ? 'OPEN' : 'SEALED');

  // Clean anatomical callout labels (positioned outside collision zones)
  ctx.font = '600 10.5px -apple-system, sans-serif';
  ctx.fillStyle = 'rgba(243, 233, 216, 0.62)';
  ctx.textAlign = 'left';
  ctx.fillText('NASAL CAVITY (28 sect.)', 278, 56);
  ctx.fillText('NOSTRILS', 574, 126);
  ctx.fillText('HARD PALATE', 352, 134);
  ctx.fillText('PHARYNX', 68, 272);
  ctx.fillText(state.sourceMode === 'kempelen' ? '1791 IVORY REED' : 'GLOTTIS / LARYNX', 150, 392);

  // Effective length readout corner tag
  const effLen = state.analysis?.effectiveLengthCm ?? state.art.tractLengthCm;
  ctx.textAlign = 'right';
  ctx.font = '11px ui-monospace, monospace';
  ctx.fillStyle = 'rgba(216, 167, 92, 0.8)';
  ctx.fillText(`L_eff = ${effLen.toFixed(1)} cm · c = 350 m/s`, w - 14, h - 12);
}

// ============================================================================
// BENCH I: SPECTRUM |H(f)| & IPA (F1, F2) VOWEL QUADRILATERAL
// ============================================================================
function drawSpectrumCanvas() {
  const { ctx, w, h } = prepCanvas(cvSpectrum);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#0c0908';
  ctx.fillRect(0, 0, w, h);

  const padL = 42, padR = 14, padT = 22, padB = 26;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const maxF = 4200;
  const minDb = -40, maxDb = 5;

  const xOfF = (f) => padL + (clamp(f, 0, maxF) / maxF) * pw;
  const yOfDb = (db) => padT + ((maxDb - clamp(db, minDb, maxDb)) / (maxDb - minDb)) * ph;

  // Gridlines & schwa odd-harmonic reference lines
  ctx.font = '10px ui-monospace, monospace';
  for (let f = 500; f <= 4000; f += 500) {
    const x = xOfF(f);
    const isOdd = (f % 1000 === 500);
    ctx.strokeStyle = isOdd ? 'rgba(216, 167, 92, 0.14)' : 'rgba(255, 255, 255, 0.04)';
    ctx.setLineDash(isOdd ? [3, 4] : []);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + ph); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#7f6d5b';
    ctx.textAlign = 'center';
    ctx.fillText(f >= 1000 ? `${(f / 1000).toFixed(1)}k` : `${f}`, x, h - 8);
  }
  for (const db of [0, -15, -30]) {
    const y = yOfDb(db);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
    ctx.fillStyle = '#7f6d5b';
    ctx.textAlign = 'right';
    ctx.fillText(`${db} dB`, padL - 6, y + 3);
  }

  const res = state.analysis;
  if (!res) return;

  // Filled spectral curve
  ctx.beginPath();
  ctx.moveTo(xOfF(res.freqs[0]), padT + ph);
  for (let i = 0; i < res.freqs.length; i++) {
    if (res.freqs[i] > maxF) break;
    ctx.lineTo(xOfF(res.freqs[i]), yOfDb(res.magDb[i]));
  }
  ctx.lineTo(xOfF(maxF), padT + ph);
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, padT, 0, padT + ph);
  grad.addColorStop(0, 'rgba(216, 167, 92, 0.34)');
  grad.addColorStop(0.6, 'rgba(224, 90, 71, 0.14)');
  grad.addColorStop(1, 'rgba(12, 9, 8, 0.0)');
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.beginPath();
  for (let i = 0; i < res.freqs.length; i++) {
    if (res.freqs[i] > maxF) break;
    const x = xOfF(res.freqs[i]);
    const y = yOfDb(res.magDb[i]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = '#f0c983';
  ctx.lineWidth = 2;
  ctx.stroke();

  // Formant peak pins (F1..F4)
  const fmtColors = ['#e05a47', '#f0c983', '#52c49e', '#4ea8de'];
  let lastLabelX = -999;
  res.formants.slice(0, 4).forEach((fm, idx) => {
    if (fm.freq > maxF) return;
    const x = xOfF(fm.freq);
    const y = yOfDb(fm.db);
    const col = fmtColors[idx];
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.2;
    ctx.setLineDash([2, 3]);
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, padT + ph); ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.fill();

    // Avoid label collisions when F1 & F2 are close (/a/, /o/)
    const lx = Math.max(x, lastLabelX + 46);
    lastLabelX = lx;
    ctx.font = '700 10.5px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(`F${idx + 1}`, lx, Math.max(13, y - 8));
  });
}

// IPA Vowel Quadrilateral coordinate mapping (standard inverted axes!)
const QUAD_F2_MAX = 2550, QUAD_F2_MIN = 550;
const QUAD_F1_MIN = 150, QUAD_F1_MAX = 860;

function drawQuadCanvas() {
  const { ctx, w, h } = prepCanvas(cvQuad);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#0c0908';
  ctx.fillRect(0, 0, w, h);

  const padL = 46, padR = 18, padT = 26, padB = 28;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const xOfF2 = (f2) => padL + ((QUAD_F2_MAX - clamp(f2, QUAD_F2_MIN, QUAD_F2_MAX)) / (QUAD_F2_MAX - QUAD_F2_MIN)) * pw;
  const yOfF1 = (f1) => padT + ((clamp(f1, QUAD_F1_MIN, QUAD_F1_MAX) - QUAD_F1_MIN) / (QUAD_F1_MAX - QUAD_F1_MIN)) * ph;

  // Grid & Inverted Axis Labels
  ctx.font = '10px ui-monospace, monospace';
  for (const f2 of [2400, 2000, 1600, 1200, 800]) {
    const x = xOfF2(f2);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + ph); ctx.stroke();
    ctx.fillStyle = '#7f6d5b';
    ctx.textAlign = 'center';
    ctx.fillText(`${f2}`, x, padT - 9);
  }
  for (const f1 of [200, 400, 600, 800]) {
    const y = yOfF1(f1);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
    ctx.fillStyle = '#7f6d5b';
    ctx.textAlign = 'right';
    ctx.fillText(`${f1}`, padL - 7, y + 3);
  }

  ctx.fillStyle = '#b5a38e';
  ctx.font = '600 10px -apple-system, sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText('← FRONT (High F2)', padL, h - 8);
  ctx.textAlign = 'right';
  ctx.fillText('BACK (Low F2) →', padL + pw, h - 8);
  ctx.save();
  ctx.translate(13, padT + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = 'center';
  ctx.fillText('F1 (Hz) · OPEN ↓', 0, 0);
  ctx.restore();

  // Reference Vowel Perimeter Polygon (i -> e -> ae -> a -> o -> u -> i)
  const polyKeys = ['i', 'e', 'ae', 'a', 'o', 'u'];
  ctx.beginPath();
  polyKeys.forEach((k, idx) => {
    const v = VOWEL_REFS[k];
    const x = xOfF2(v.f2), y = yOfF1(v.f1);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.closePath();
  ctx.fillStyle = 'rgba(216, 167, 92, 0.06)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(216, 167, 92, 0.30)';
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1.3;
  ctx.stroke();
  ctx.setLineDash([]);

  // Vowel reference islands
  for (const k of VOWEL_KEYS) {
    const v = VOWEL_REFS[k];
    const x = xOfF2(v.f2);
    const y = yOfF1(v.f1);
    const isSel = state.activePhoneme === k;
    ctx.beginPath();
    ctx.arc(x, y, isSel ? 17 : 14, 0, Math.PI * 2);
    ctx.fillStyle = isSel ? 'rgba(216, 167, 92, 0.24)' : 'rgba(216, 167, 92, 0.10)';
    ctx.fill();
    ctx.strokeStyle = isSel ? '#f0c983' : 'rgba(216, 167, 92, 0.42)';
    ctx.lineWidth = isSel ? 1.8 : 1;
    ctx.stroke();

    ctx.font = '700 13px Georgia, serif';
    ctx.fillStyle = isSel ? '#fff3dc' : '#d8c8b0';
    ctx.textAlign = 'center';
    ctx.fillText(v.symbol, x, y + 4);
  }

  // Motion trail
  if (state.vowelTrail.length > 1) {
    for (let i = 1; i < state.vowelTrail.length; i++) {
      const a = state.vowelTrail[i - 1];
      const b = state.vowelTrail[i];
      const frac = i / state.vowelTrail.length;
      ctx.strokeStyle = `rgba(224, 90, 71, ${frac * 0.7})`;
      ctx.lineWidth = 1.5 + frac * 1.5;
      ctx.beginPath();
      ctx.moveTo(xOfF2(a.f2), yOfF1(a.f1));
      ctx.lineTo(xOfF2(b.f2), yOfF1(b.f1));
      ctx.stroke();
    }
  }

  // Live glowing cursor at actual computed (F1, F2)
  const fmts = state.analysis?.formants;
  if (fmts && fmts.length >= 2) {
    const cx = xOfF2(fmts[1].freq);
    const cy = yOfF1(fmts[0].freq);
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, 11, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(224, 90, 71, 0.28)';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(cx, cy, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = '#e05a47';
    ctx.strokeStyle = '#fff5ea';
    ctx.lineWidth = 1.8;
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }
}

// ============================================================================
// BENCH II: WOLFGANG VON KEMPELEN'S 1791 SPRACHMASCHINE CANVAS
// ============================================================================
function applyKempelenHandToArt() {
  // Map Kempelen's 2D left-hand funnel control (handCover, squeeze) + nostrils to physical vocal tract
  const c = state.kemp.handCover; // 0 = wide open (/a/), 1 = cupped shut (/u/ or /m/)
  const sq = state.kemp.squeeze;  // 0 = back open (/a/, /o/), 1 = front narrow (/e/, /i/)

  const lipDiam = c > 0.90 ? 0.0 : clamp(2.85 * (1 - c * 0.85), 0.32, 2.95);
  const tongueIdx = 0.28 + sq * 0.42;
  const tongueDiam = clamp(1.95 - sq * 1.25 - c * 0.35, 0.52, 2.3);
  const jawOpen = clamp(0.90 - c * 0.62 - sq * 0.35, 0.22, 0.92);

  state.art.tongueIndex = tongueIdx;
  state.art.tongueDiameter = tongueDiam;
  state.art.lipDiameter = state.kemp.nostrils && c > 0.72 ? 0.0 : lipDiam;
  state.art.lipProtrusion = clamp(c * 0.9, 0, 1);
  state.art.jawOpen = jawOpen;
  state.art.velumDiameter = state.kemp.nostrils ? 1.55 : 0.0;
  state.art.tipDiameter = 3.5;

  markDirty();
  syncSlidersFromArt();
  syncAudioParams();
}

function drawKempelenCanvas(nowSec) {
  const { ctx, w, h } = prepCanvas(cvKempelen);
  ctx.clearRect(0, 0, w, h);

  // Warm Viennese mahogany studio backdrop
  const bg = ctx.createRadialGradient(360, 200, 40, 360, 215, 420);
  bg.addColorStop(0, '#1d1510');
  bg.addColorStop(1, '#0c0908');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  // Workbench tabletop
  ctx.fillStyle = '#231812';
  ctx.fillRect(24, 344, w - 48, 22);
  ctx.strokeStyle = '#4e3929';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(24, 344, w - 48, 22);

  const press = state.coart.playing
    ? 0.85
    : Math.max(state.kemp.bellows, state.kemp.bellowsHeld ? 0.92 : 0.0, state.voiceOn ? 0.82 : 0.0);
  const nostrilsOpen = state.coart.playing ? state.art.velumDiameter > 0.2 : state.kemp.nostrils;
  const trillActive = state.coart.playing ? state.trill > 0.3 : state.kemp.trill;
  const sActive = state.coart.playing ? (state.fricative > 0.4 && state.fricFreq > 4000) : state.kemp.whistleS;
  const shActive = state.coart.playing ? (state.fricative > 0.4 && state.fricFreq <= 4000) : state.kemp.whistleSH;

  // 1. WOODEN & LEATHER BELLOWS (left side: x = 44 .. 232)
  const hingeX = 228, hingeY = 286;
  const openAngle = 0.42 - press * 0.28 + (press > 0.1 ? 0.02 * Math.sin(nowSec * 12) : 0);
  const topLen = 178;
  const topTipX = hingeX - Math.cos(openAngle) * topLen;
  const topTipY = hingeY - Math.sin(openAngle) * topLen - 34;

  // Leather pleats
  ctx.fillStyle = '#3b2419';
  ctx.strokeStyle = '#754b35';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(hingeX - 4, hingeY - 26);
  ctx.lineTo(topTipX + 8, topTipY + 10);
  ctx.lineTo(54, 316);
  ctx.lineTo(hingeX - 4, 326);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Pleat fold lines
  ctx.strokeStyle = 'rgba(216, 167, 92, 0.26)';
  for (let p = 1; p <= 4; p++) {
    const f = p / 5;
    const lx = topTipX + (54 - topTipX) * f + 6;
    const ly = topTipY + (316 - topTipY) * f + 6;
    ctx.beginPath();
    ctx.moveTo(lx, ly);
    ctx.lineTo(hingeX - 6, hingeY - 22 + f * 52);
    ctx.stroke();
  }

  // Lower & Upper mahogany bellows boards
  ctx.fillStyle = '#5c3a25';
  ctx.strokeStyle = '#c49452';
  ctx.lineWidth = 1.6;
  ctx.fillRect(48, 322, 182, 16);
  ctx.strokeRect(48, 322, 182, 16);

  ctx.save();
  ctx.translate(hingeX, hingeY - 28);
  ctx.rotate(openAngle);
  ctx.fillStyle = '#6d452c';
  ctx.fillRect(-topLen, -12, topLen, 14);
  ctx.strokeRect(-topLen, -12, topLen, 14);
  // Brass handle on bellows top
  ctx.fillStyle = '#d8a75c';
  ctx.beginPath(); ctx.arc(-topLen + 22, -16, 7, 0, Math.PI * 2); ctx.fill();
  ctx.restore();

  // 2. WINDLADE (WOODEN WINDCHEST, x = 230 .. 392, y = 216 .. 344)
  ctx.fillStyle = '#2d1e15';
  ctx.strokeStyle = '#c49452';
  ctx.lineWidth = 2;
  ctx.fillRect(230, 214, 164, 128);
  ctx.strokeRect(230, 214, 164, 128);

  // Cutaway interior window showing ivory reed + leather shallot
  ctx.fillStyle = '#140e0b';
  ctx.fillRect(246, 232, 132, 92);
  ctx.strokeStyle = 'rgba(216, 167, 92, 0.35)';
  ctx.strokeRect(246, 232, 132, 92);

  // Airflow streamlines inside windchest when pumped
  if (press > 0.05) {
    ctx.strokeStyle = `rgba(240, 201, 131, ${0.22 + press * 0.45})`;
    ctx.lineWidth = 1.4;
    for (let s = 0; s < 3; s++) {
      const yy = 264 + s * 14;
      const offset = (nowSec * 90 + s * 22) % 36;
      ctx.beginPath();
      ctx.moveTo(234 + offset * 0.4, yy);
      ctx.lineTo(356, yy);
      ctx.stroke();
    }
  }

  // Brass shallot + vibrating 0.4 mm ivory reed
  ctx.fillStyle = '#b98b46';
  ctx.fillRect(284, 282, 62, 11);
  const reedVib = press > 0.05 ? Math.sin(nowSec * 95) * (3.5 * press) : 0;
  ctx.strokeStyle = '#f8f0df';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(286, 281);
  ctx.quadraticCurveTo(318, 272 + reedVib, 350, 274 + reedVib * 1.4);
  ctx.stroke();

  // Hinged Brass R-Trill Wire resting above / tapping onto the reed
  const wireDrop = trillActive ? 16 + Math.sin(nowSec * 165) * 3 : 0;
  ctx.strokeStyle = trillActive ? '#e05a47' : '#d8a75c';
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  ctx.moveTo(264, 240);
  ctx.lineTo(334, 254 + wireDrop);
  ctx.stroke();
  ctx.fillStyle = trillActive ? '#e05a47' : '#d8a75c';
  ctx.beginPath();
  ctx.arc(334, 254 + wireDrop, 4.5, 0, Math.PI * 2);
  ctx.fill();

  // 3. TWIN PAPER NOSTRIL PIPES rising from windchest (x = 312, 344)
  for (let n = 0; n < 2; n++) {
    const nx = 304 + n * 28;
    ctx.fillStyle = nostrilsOpen ? '#243a47' : '#3a2b22';
    ctx.strokeStyle = nostrilsOpen ? '#6bbbe8' : '#967653';
    ctx.lineWidth = 1.6;
    ctx.fillRect(nx, 116, 16, 98);
    ctx.strokeRect(nx, 116, 16, 98);

    // Valve cap on top
    ctx.fillStyle = nostrilsOpen ? '#4ea8de' : '#855a3b';
    ctx.fillRect(nx - 2, nostrilsOpen ? 98 : 112, 20, 6);

    if (nostrilsOpen && press > 0.08) {
      for (let k = 0; k < 3; k++) {
        const ph = (nowSec * 2.2 + k * 0.33 + n * 0.15) % 1;
        ctx.strokeStyle = `rgba(78, 168, 222, ${(1 - ph) * 0.75})`;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(nx + 8, 98 - ph * 34, 6 + ph * 14, Math.PI * 1.15, Math.PI * 1.85);
        ctx.stroke();
      }
    }
  }

  // 4. AUXILIARY FRICATIVE WHISTLE PIPES (S & SH)
  const drawWhistle = (x, y, active, label) => {
    ctx.fillStyle = active ? '#5c3c22' : '#2d2118';
    ctx.strokeStyle = active ? '#f0c983' : '#8e6d45';
    ctx.lineWidth = 1.5;
    ctx.fillRect(x, y, 66, 15);
    ctx.strokeRect(x, y, 66, 15);
    ctx.font = '700 10.5px ui-monospace, monospace';
    ctx.fillStyle = active ? '#fff3dc' : '#b5a38e';
    ctx.textAlign = 'center';
    ctx.fillText(label, x + 33, y + 11);
    if (active && press > 0.05) {
      ctx.strokeStyle = 'rgba(240, 201, 131, 0.75)';
      ctx.beginPath();
      for (let t = 0; t < 24; t += 4) {
        ctx.moveTo(x + 68 + t, y + 7 + Math.sin(nowSec * 60 + t) * 4);
        ctx.lineTo(x + 71 + t, y + 7 - Math.sin(nowSec * 60 + t) * 4);
      }
      ctx.stroke();
    }
  };
  drawWhistle(394, 156, sActive, 'PIPE /s/');
  drawWhistle(394, 180, shActive, 'PIPE /ʃ/');

  // 5. CONICAL RUBBER / LEATHER ORAL FUNNEL (x = 394 .. 592)
  const sq = state.coart.playing ? clamp((state.art.tongueIndex - 0.25) / 0.5, 0, 1) : state.kemp.squeeze;
  const cover = state.coart.playing ? clamp(1 - state.art.lipDiameter / 2.85, 0, 1) : state.kemp.handCover;
  const pinchY = sq * 26;

  ctx.beginPath();
  ctx.moveTo(394, 246);
  ctx.quadraticCurveTo(486, 240 + pinchY, 592, 204);
  ctx.lineTo(592, 346);
  ctx.quadraticCurveTo(486, 310 - pinchY, 394, 304);
  ctx.closePath();
  const funGrad = ctx.createLinearGradient(394, 204, 592, 346);
  funGrad.addColorStop(0, '#5a2d24');
  funGrad.addColorStop(0.5, '#7c3d30');
  funGrad.addColorStop(1, '#4b221a');
  ctx.fillStyle = funGrad;
  ctx.fill();
  ctx.strokeStyle = '#d8a75c';
  ctx.lineWidth = 2.2;
  ctx.stroke();

  // Bell opening ellipse
  ctx.beginPath();
  ctx.ellipse(592, 275, 16, 71, 0, 0, Math.PI * 2);
  ctx.fillStyle = '#180d0a';
  ctx.fill();
  ctx.strokeStyle = '#f0c983';
  ctx.lineWidth = 2;
  ctx.stroke();

  // Acoustic waves radiating from leather bell
  if (press > 0.08 && cover < 0.92 && !sActive && !shActive) {
    for (let k = 0; k < 3; k++) {
      const ph = (nowSec * 2.0 + k / 3) % 1;
      ctx.strokeStyle = `rgba(224, 90, 71, ${(1 - ph) * (1 - cover * 0.7) * 0.75})`;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(604, 275, 18 + ph * 76, -0.65, 0.65);
      ctx.stroke();
    }
  }

  // 6. DRAGGABLE VIRTUAL LEFT HAND CUPPING THE ORAL BELL
  const handX = 636 - cover * 42;
  const handY = 275 + (0.5 - sq) * 44;
  ctx.save();
  ctx.translate(handX, handY);
  ctx.rotate(-0.18 + cover * 0.25);
  ctx.fillStyle = 'rgba(240, 201, 131, 0.22)';
  ctx.strokeStyle = '#f0c983';
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.roundRect(-14, -44, 28, 88, 13);
  ctx.fill();
  ctx.stroke();
  // Drag grip dots
  ctx.fillStyle = '#f0c983';
  for (let d = -16; d <= 16; d += 16) {
    ctx.beginPath(); ctx.arc(0, d, 2.8, 0, Math.PI * 2); ctx.fill();
  }
  ctx.restore();

  // Clean Copperplate Engraving Labels
  ctx.font = '600 10.5px -apple-system, sans-serif';
  ctx.fillStyle = 'rgba(243, 233, 216, 0.72)';
  ctx.textAlign = 'center';
  ctx.fillText('LEATHER BELLOWS', 136, 386);
  ctx.fillText('WINDLADE & 0.4mm IVORY REED', 312, 386);
  ctx.fillText('RUBBER / LEATHER FUNNEL', 494, 386);
  ctx.fillText('DRAG HAND', 642, 386);
  ctx.fillText('NOSTRIL PIPES', 326, 78);

  // Live formant overlay badge
  const fmts = state.analysis?.formants || [];
  const fTxt = fmts.length >= 2 ? `F1 ${Math.round(fmts[0].freq)} Hz · F2 ${Math.round(fmts[1].freq)} Hz` : '—';
  ctx.textAlign = 'right';
  ctx.font = '11px ui-monospace, monospace';
  ctx.fillStyle = '#f0c983';
  ctx.fillText(fTxt, w - 16, 26);
}

// ============================================================================
// BENCH III: COARTICULATION SPECTROGRAM & TRAJECTORY CACHE
// ============================================================================
function getActivePhraseSegments() {
  if (state.coart.useCustom && state.coart.customSeq.length > 0) {
    return state.coart.customSeq.map((p, idx) => ({
      phoneme: p,
      dur: PHONEME_PRESETS[p]?.category === 'vowel' ? 0.30 : 0.18,
      pitchHz: 142 + Math.sin(idx * 0.9) * 14,
      label: PHONEME_PRESETS[p]?.symbol || p,
    }));
  }
  return PHRASE_LIBRARY[state.coart.phraseKey].segments;
}

function rebuildCoartTrackCache() {
  const segs = getActivePhraseSegments();
  let totalDur = 0;
  for (const s of segs) totalDur += s.dur;
  const steps = 120;
  const frames = [];
  const glideSec = state.coart.glideMs / 1000;

  for (let i = 0; i <= steps; i++) {
    const t = (i / steps) * (totalDur - 0.001);
    const fr = evaluatePhraseFrame(segs, t, {
      mode: state.coart.mode,
      tractLengthCm: state.art.tractLengthCm,
      glideSec,
    });
    const res = analyzeVocalTract(fr.state, { fftSize: 512, maxFreq: 3800 });
    frames.push({
      t,
      frac: i / steps,
      f1: res.formants[0]?.freq ?? null,
      f2: res.formants[1]?.freq ?? null,
      f3: res.formants[2]?.freq ?? null,
      lip: fr.state.lipDiameter,
      velum: fr.state.velumDiameter,
      tongue: fr.state.tongueIndex,
      pitchHz: fr.pitchHz,
      bellows: fr.bellowsPressure,
    });
  }
  state.coart.trackCache = { segs, totalDur, frames };
}

function drawCoartCanvas() {
  if (!state.coart.trackCache) rebuildCoartTrackCache();
  const { segs, totalDur, frames } = state.coart.trackCache;
  const { ctx, w, h } = prepCanvas(cvCoart);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#0c0908';
  ctx.fillRect(0, 0, w, h);

  const padL = 54, padR = 18;
  const headerH = 30;
  const specTop = headerH + 6, specH = 188;
  const kinTop = specTop + specH + 24, kinH = 84;
  const pw = w - padL - padR;

  const xOfT = (t) => padL + (t / Math.max(totalDur, 0.01)) * pw;
  const yOfFreq = (f) => specTop + (1 - clamp(f, 150, 3500) / 3500) * specH;

  // Phoneme segment header blocks & vertical boundaries
  let acc = 0;
  segs.forEach((seg, idx) => {
    const x0 = xOfT(acc);
    const x1 = xOfT(acc + seg.dur);
    acc += seg.dur;

    ctx.fillStyle = idx % 2 === 0 ? 'rgba(216, 167, 92, 0.09)' : 'rgba(255, 255, 255, 0.03)';
    ctx.fillRect(x0, 4, x1 - x0 - 1, headerH - 4);
    ctx.strokeStyle = 'rgba(216, 167, 92, 0.16)';
    ctx.beginPath(); ctx.moveTo(x0, headerH); ctx.lineTo(x0, kinTop + kinH); ctx.stroke();

    ctx.font = '700 13px Georgia, serif';
    ctx.fillStyle = '#f0c983';
    ctx.textAlign = 'center';
    ctx.fillText(seg.label, (x0 + x1) * 0.5, 22);
  });

  // Spectrogram horizontal frequency lines
  ctx.font = '10px ui-monospace, monospace';
  for (const f of [500, 1000, 1500, 2000, 2500, 3000]) {
    const y = yOfFreq(f);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
    ctx.fillStyle = '#7f6d5b';
    ctx.textAlign = 'right';
    ctx.fillText(`${f}`, padL - 7, y + 3);
  }

  // Plot F1, F2, F3 formant tracks
  const drawTrack = (key, color, width) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    let started = false;
    for (const fr of frames) {
      const val = fr[key];
      if (!val || fr.bellows < 0.18) { started = false; continue; }
      const x = xOfT(fr.t);
      const y = yOfFreq(val);
      if (!started) { ctx.moveTo(x, y); started = true; }
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };
  drawTrack('f3', '#52c49e', 2.0);
  drawTrack('f2', '#f0c983', 2.6);
  drawTrack('f1', '#e05a47', 2.8);

  // Panel divider & Kinematics label
  ctx.fillStyle = '#b5a38e';
  ctx.font = '600 10.5px -apple-system, sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText('ARTICULATORY KINEMATICS (LIP APERTURE & VELUM NASAL PORT)', padL, kinTop - 7);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
  ctx.strokeRect(padL, kinTop, pw, kinH);

  // Plot Lip Aperture (coral-amber) and Velum Nasal Opening (cerulean)
  const plotKin = (fn, color, fill) => {
    ctx.beginPath();
    frames.forEach((fr, i) => {
      const x = xOfT(fr.t);
      const y = kinTop + kinH - clamp(fn(fr), 0, 1) * (kinH - 8) - 4;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.stroke();
    if (fill) {
      ctx.lineTo(padL + pw, kinTop + kinH);
      ctx.lineTo(padL, kinTop + kinH);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
    }
  };
  plotKin((fr) => fr.velum / 1.8, '#4ea8de', 'rgba(78, 168, 222, 0.16)');
  plotKin((fr) => fr.lip / 3.0, '#e89d6b', null);

  // Mode watermark badge inside spectrogram
  ctx.font = '700 11px ui-monospace, monospace';
  ctx.textAlign = 'right';
  ctx.fillStyle = state.coart.mode === 'coarticulated' ? '#52c49e' : '#e05a47';
  ctx.fillText(
    state.coart.mode === 'coarticulated'
      ? `COARTICULATED · C² MINIMUM-JERK GLIDE (${state.coart.glideMs} ms)`
      : 'CHOPPED STATIC PHONEMES · 0 ms ABRUPT JUMPS',
    padL + pw - 8,
    specTop + 16
  );

  // Live Playhead
  if (state.coart.playing) {
    const px = xOfT(state.coart.elapsed);
    ctx.strokeStyle = '#fff5ea';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 4);
    ctx.lineTo(px, kinTop + kinH);
    ctx.stroke();
  }
}

// ============================================================================
// PHRASE PLAYBACK ENGINE (BENCH II & BENCH III)
// ============================================================================
async function startPhrasePlayback(phraseKey, { onBench = 'coart', useCustom = false } = {}) {
  await engine.init();
  if (phraseKey && PHRASE_LIBRARY[phraseKey]) {
    state.coart.phraseKey = phraseKey;
    state.coart.useCustom = false;
    updatePhraseUI();
  } else if (useCustom) {
    state.coart.useCustom = true;
    rebuildCoartTrackCache();
  }
  state.coart.playing = true;
  state.coart.playOnBench = onBench;
  state.coart.startTime = performance.now();
  state.coart.elapsed = 0;

  btnPlayPhrase.textContent = '■ Stop Phrase';
  btnPlayPhrase.classList.add('playing');
  document.querySelectorAll('.demo-btn').forEach((b) => {
    b.classList.toggle('playing', onBench === 'kempelen' && b.dataset.demo === phraseKey);
  });
}

function stopPhrasePlayback() {
  state.coart.playing = false;
  btnPlayPhrase.textContent = '▶ Speak / Sing Phrase';
  btnPlayPhrase.classList.remove('playing');
  document.querySelectorAll('.demo-btn').forEach((b) => b.classList.remove('playing'));
  if (!state.voiceOn && !state.kemp.bellowsHeld) {
    engine.setParams({ bellows: 0, fricative: 0, aspiration: 0, trill: 0 });
  }
}

function updatePhraseUI() {
  const p = PHRASE_LIBRARY[state.coart.phraseKey];
  coartTitle.textContent = p.title;
  coartSubtitle.textContent = p.subtitle;
  document.querySelectorAll('#coart-phrase-chips .chip').forEach((el) => {
    el.classList.toggle('active', !state.coart.useCustom && el.dataset.phrase === state.coart.phraseKey);
  });
  rebuildCoartTrackCache();
}

// ============================================================================
// INTERACTION HANDLERS (DRAG TRACT, CLICK VOWEL QUAD, DRAG KEMPELEN HAND)
// ============================================================================
let dragTarget = null;

cvTract.addEventListener('pointerdown', async (e) => {
  const pt = getLogicalCoords(cvTract, e.clientX, e.clientY);
  const { tongueHandle, lipHandle, velumHandle } = getTractHandles();
  const dT = Math.hypot(pt.x - tongueHandle.x, pt.y - tongueHandle.y);
  const dL = Math.hypot(pt.x - lipHandle.x, pt.y - lipHandle.y);
  const dV = Math.hypot(pt.x - velumHandle.x, pt.y - velumHandle.y);

  if (dV < 28) dragTarget = 'velum';
  else if (dL < 30) dragTarget = 'lips';
  else if (dT < 36) dragTarget = 'tongue';
  else if (pt.x > 390 && pt.x < 540 && pt.y > 145 && pt.y < 240) dragTarget = 'tip';
  else dragTarget = 'tongue';

  cvTract.setPointerCapture(e.pointerId);
  state.targetArt = null;
  if (!state.voiceOn) {
    await engine.init();
    toggleVoice(true);
  }
  handleTractDrag(pt);
});

cvTract.addEventListener('pointermove', (e) => {
  if (!dragTarget) return;
  handleTractDrag(getLogicalCoords(cvTract, e.clientX, e.clientY));
});

cvTract.addEventListener('pointerup', () => { dragTarget = null; });
cvTract.addEventListener('pointercancel', () => { dragTarget = null; });

function handleTractDrag(pt) {
  if (dragTarget === 'tongue') {
    state.art.tongueIndex = clamp((pt.x - 165) / 320, 0.22, 0.80);
    state.art.tongueDiameter = clamp((pt.y - 148) / 52, 0.25, 3.0);
    state.art.jawOpen = clamp(0.2 + (state.art.tongueDiameter - 0.5) * 0.35, 0.2, 0.95);
    state.voicing = 1.0; state.fricative = 0.0; state.aspiration = 0.0;
    pillPhoneme.textContent = 'Custom Sculpt';
  } else if (dragTarget === 'lips') {
    state.art.lipDiameter = clamp((pt.y - 210) / 28, 0.0, 3.1);
    state.art.lipProtrusion = clamp((pt.x - 580) / 36, 0.0, 1.0);
    pillPhoneme.textContent = state.art.lipDiameter < 0.08 ? 'Lips Sealed' : 'Custom Lips';
  } else if (dragTarget === 'velum') {
    state.art.velumDiameter = clamp((168 - pt.y) / 24, 0.0, 1.8);
  } else if (dragTarget === 'tip') {
    state.art.tipIndex = clamp(0.72 + (pt.x - 390) / 600, 0.72, 0.94);
    state.art.tipDiameter = clamp((pt.y - 162) / 32, 0.0, 2.5);
  }
  syncSlidersFromArt();
  markDirty();
  syncAudioParams();
}

// Click/drag inside IPA Vowel Quadrilateral to glide smoothly between vowels
let quadDragging = false;
function targetFromQuad(pt) {
  const w = cvQuad._logicalW || cvQuad.width;
  const h = cvQuad._logicalH || cvQuad.height;
  const padL = 46, padR = 18, padT = 26, padB = 28;
  const f2 = QUAD_F2_MAX - clamp((pt.x - padL) / (w - padL - padR), 0, 1) * (QUAD_F2_MAX - QUAD_F2_MIN);
  const f1 = QUAD_F1_MIN + clamp((pt.y - padT) / (h - padT - padB), 0, 1) * (QUAD_F1_MAX - QUAD_F1_MIN);

  // Inverse-distance Shepard weighting across the 7 cardinal vowels in normalized (F1, F2) space
  let wSum = 0;
  const blended = { ...DEFAULT_ARTICULATION, tractLengthCm: state.art.tractLengthCm, velumDiameter: state.art.velumDiameter };
  const keys = ['tongueIndex', 'tongueDiameter', 'lipDiameter', 'lipProtrusion', 'jawOpen'];
  for (const k of keys) blended[k] = 0;

  let closest = 'schwa', closestD = 1e9;
  for (const vk of VOWEL_KEYS) {
    const ref = VOWEL_REFS[vk];
    const dn = Math.hypot((f1 - ref.f1) / 240, (f2 - ref.f2) / 650);
    if (dn < closestD) { closestD = dn; closest = vk; }
    const wt = 1.0 / (dn * dn + 0.025);
    wSum += wt;
    const pst = PHONEME_PRESETS[vk].state;
    for (const k of keys) blended[k] += pst[k] * wt;
  }
  for (const k of keys) blended[k] /= wSum;
  state.art = blended;
  state.targetArt = null;
  state.voicing = 1.0; state.fricative = 0.0; state.aspiration = 0.0;
  pillPhoneme.textContent = closestD < 0.25 ? `/${PHONEME_PRESETS[closest].symbol}/` : 'Vowel Glide';
  syncSlidersFromArt();
  markDirty();
  syncAudioParams();
}

cvQuad.addEventListener('pointerdown', async (e) => {
  quadDragging = true;
  cvQuad.setPointerCapture(e.pointerId);
  if (!state.voiceOn) { await engine.init(); toggleVoice(true); }
  targetFromQuad(getLogicalCoords(cvQuad, e.clientX, e.clientY));
});
cvQuad.addEventListener('pointermove', (e) => {
  if (quadDragging) targetFromQuad(getLogicalCoords(cvQuad, e.clientX, e.clientY));
});
cvQuad.addEventListener('pointerup', () => { quadDragging = false; });

// Bench II: Direct canvas dragging on Kempelen's Left Hand & Bellows
let kempDrag = null;
cvKempelen.addEventListener('pointerdown', async (e) => {
  const pt = getLogicalCoords(cvKempelen, e.clientX, e.clientY);
  await engine.init();
  stopPhrasePlayback();
  if (pt.x < 236) {
    kempDrag = 'bellows';
    state.kemp.bellowsHeld = true;
    kbtnBellows.classList.add('active');
  } else {
    kempDrag = 'hand';
    if (state.kemp.bellows < 0.15 && !state.voiceOn) {
      state.kemp.bellows = 0.85;
      slKBellows.value = '0.85';
      outKBellows.textContent = '85%';
    }
  }
  cvKempelen.setPointerCapture(e.pointerId);
  handleKempDrag(pt);
});
cvKempelen.addEventListener('pointermove', (e) => {
  if (kempDrag) handleKempDrag(getLogicalCoords(cvKempelen, e.clientX, e.clientY));
});
cvKempelen.addEventListener('pointerup', () => {
  if (kempDrag === 'bellows') {
    state.kemp.bellowsHeld = false;
    kbtnBellows.classList.remove('active');
    syncAudioParams();
  }
  kempDrag = null;
});

function handleKempDrag(pt) {
  if (kempDrag === 'bellows') {
    state.kemp.bellows = clamp((pt.y - 165) / 135, 0.15, 1.0);
    slKBellows.value = state.kemp.bellows.toFixed(2);
    outKBellows.textContent = `${Math.round(state.kemp.bellows * 100)}%`;
    syncAudioParams();
  } else if (kempDrag === 'hand') {
    state.kemp.handCover = clamp((648 - pt.x) / 68, 0.0, 1.0);
    state.kemp.squeeze = clamp((330 - pt.y) / 110, 0.0, 1.0);
    slKCover.value = state.kemp.handCover.toFixed(2);
    outKCover.textContent = `${Math.round(state.kemp.handCover * 100)}%`;
    slKSqueeze.value = state.kemp.squeeze.toFixed(2);
    outKSqueeze.textContent = `${Math.round(state.kemp.squeeze * 100)}%`;
    applyKempelenHandToArt();
  }
}

// ============================================================================
// UI WIRING
// ============================================================================
async function toggleVoice(force) {
  const next = force !== undefined ? force : !state.voiceOn;
  if (next) await engine.init();
  state.voiceOn = next;
  btnVoice.classList.toggle('active', next);
  btnVoiceLabel.textContent = next ? 'Bellows: Speaking (Space)' : 'Bellows: Off (Space)';
  syncAudioParams();
}

btnVoice.addEventListener('click', () => toggleVoice());

window.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && !['INPUT', 'TEXTAREA'].includes(document.activeElement?.tagName)) {
    e.preventDefault();
    toggleVoice();
  }
});

// Source voice toggle (Human Glottis vs Kempelen 1791 Ivory Reed)
document.querySelectorAll('[data-source]').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.sourceMode = btn.dataset.source;
    document.querySelectorAll('[data-source]').forEach((b) => b.classList.toggle('active', b === btn));
    pillKempStatus.textContent = state.sourceMode === 'kempelen' ? '1791 Ivory Reed Active' : 'Human Glottis Active';
    syncAudioParams();
  });
});

slPitch.addEventListener('input', () => {
  state.pitchHz = Number(slPitch.value);
  outPitch.textContent = `${state.pitchHz} Hz`;
  syncAudioParams();
});
slVol.addEventListener('input', () => {
  state.masterGain = Number(slVol.value);
  syncAudioParams();
});

// Bench tab switching
document.querySelectorAll('.bench-tab').forEach((tab) => {
  tab.addEventListener('click', () => {
    const bench = tab.dataset.bench;
    state.activeBench = bench;
    document.querySelectorAll('.bench-tab').forEach((t) => {
      const isA = t === tab;
      t.classList.toggle('active', isA);
      t.setAttribute('aria-selected', String(isA));
    });
    document.querySelectorAll('.bench').forEach((sec) => {
      sec.classList.toggle('active', sec.id === `bench-${bench}`);
    });
    if (bench === 'kempelen') {
      // Automatically select Kempelen's authentic 1791 Ivory Reed when entering Bench II!
      state.sourceMode = 'kempelen';
      document.querySelectorAll('[data-source]').forEach((b) => b.classList.toggle('active', b.dataset.source === 'kempelen'));
      pillKempStatus.textContent = '1791 Ivory Reed Active';
    }
    if (bench === 'coart') rebuildCoartTrackCache();
    syncAudioParams();
  });
});

// Build Phoneme Chips (Bench I) & Custom Composer Palette (Bench III)
function populateChips() {
  const vWrap = $('chips-vowels');
  VOWEL_KEYS.forEach((k) => {
    const p = PHONEME_PRESETS[k];
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chip' + (k === 'schwa' ? ' active' : '');
    b.dataset.key = k;
    b.textContent = `/${p.symbol}/`;
    b.title = p.label;
    b.addEventListener('click', () => applyPhoneme(k));
    vWrap.appendChild(b);
  });

  const cWrap = $('chips-consonants');
  CONSONANT_KEYS.forEach((k) => {
    const p = PHONEME_PRESETS[k];
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chip' + (p.category === 'nasal' ? ' nasal' : '');
    b.dataset.key = k;
    b.textContent = `/${p.symbol}/`;
    b.title = p.label;
    b.addEventListener('click', () => applyPhoneme(k));
    cWrap.appendChild(b);
  });

  // Bench III phrase chips
  const pWrap = $('coart-phrase-chips');
  Object.entries(PHRASE_LIBRARY).forEach(([key, item]) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chip' + (key === state.coart.phraseKey ? ' active' : '');
    b.dataset.phrase = key;
    b.textContent = item.title.split(':')[1]?.trim() || item.title;
    b.addEventListener('click', () => {
      state.coart.phraseKey = key;
      state.coart.useCustom = false;
      updatePhraseUI();
    });
    pWrap.appendChild(b);
  });

  // Bench III custom syllable palette
  const compWrap = $('composer-palette');
  ['a', 'i', 'u', 'e', 'o', 'm', 'n', 'p', 't', 's', 'sh', 'l', 'r', 'h'].forEach((k) => {
    const p = PHONEME_PRESETS[k];
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chip';
    b.textContent = `/${p.symbol}/`;
    b.addEventListener('click', () => {
      if (state.coart.customSeq.length < 14) {
        state.coart.customSeq.push(k);
        renderCustomTape();
        if (state.coart.useCustom) rebuildCoartTrackCache();
      }
    });
    compWrap.appendChild(b);
  });
  renderCustomTape();
}

function renderCustomTape() {
  if (state.coart.customSeq.length === 0) {
    customTape.textContent = 'Click tiles above to chain phonemes…';
  } else {
    customTape.textContent = state.coart.customSeq.map((k) => `/${PHONEME_PRESETS[k]?.symbol || k}/`).join('  →  ');
  }
}

// Bench I sliders
slLength.addEventListener('input', () => {
  state.art.tractLengthCm = Number(slLength.value);
  outLength.textContent = `${state.art.tractLengthCm.toFixed(1)} cm`;
  markDirty(); syncAudioParams();
  if (state.activeBench === 'coart') rebuildCoartTrackCache();
});
slVelum.addEventListener('input', () => {
  state.art.velumDiameter = Number(slVelum.value);
  outVelum.textContent = `${state.art.velumDiameter.toFixed(2)} cm`;
  markDirty(); syncAudioParams();
});
slRound.addEventListener('input', () => {
  state.art.lipProtrusion = Number(slRound.value);
  outRound.textContent = `${Math.round(state.art.lipProtrusion * 100)}%`;
  markDirty(); syncAudioParams();
});
slTense.addEventListener('input', () => {
  state.tenseness = Number(slTense.value);
  outTense.textContent = `${Math.round(state.tenseness * 100)}%`;
  syncAudioParams();
});
slJaw.addEventListener('input', () => {
  state.art.jawOpen = Number(slJaw.value);
  outJaw.textContent = `${Math.round(state.art.jawOpen * 100)}%`;
  markDirty(); syncAudioParams();
});

btnTrillHold.addEventListener('click', () => {
  state.trillHold = !state.trillHold;
  btnTrillHold.classList.toggle('active', state.trillHold);
  btnTrillHold.textContent = state.trillHold ? 'R-Trill Wire: ON' : 'R-Trill Wire: Off';
  syncAudioParams();
});
btnTipClear.addEventListener('click', () => {
  state.art.tipDiameter = 3.5;
  markDirty(); syncAudioParams();
});

// Bench II mechanical keys & demos
const bindHoldKey = (btn, onChange) => {
  const down = async () => { await engine.init(); btn.classList.add('active'); onChange(true); };
  const up = () => { btn.classList.remove('active'); onChange(false); };
  btn.addEventListener('pointerdown', down);
  btn.addEventListener('pointerup', up);
  btn.addEventListener('pointerleave', up);
};

bindHoldKey(kbtnBellows, (on) => { state.kemp.bellowsHeld = on; syncAudioParams(); });
bindHoldKey(kbtnS, (on) => { state.kemp.whistleS = on; syncAudioParams(); });
bindHoldKey(kbtnSH, (on) => { state.kemp.whistleSH = on; syncAudioParams(); });

kbtnNostril.addEventListener('click', async () => {
  await engine.init();
  state.kemp.nostrils = !state.kemp.nostrils;
  kbtnNostril.classList.toggle('active', state.kemp.nostrils);
  applyKempelenHandToArt();
});
kbtnTrill.addEventListener('click', async () => {
  await engine.init();
  state.kemp.trill = !state.kemp.trill;
  kbtnTrill.classList.toggle('active', state.kemp.trill);
  syncAudioParams();
});

slKBellows.addEventListener('input', async () => {
  await engine.init();
  state.kemp.bellows = Number(slKBellows.value);
  outKBellows.textContent = `${Math.round(state.kemp.bellows * 100)}%`;
  syncAudioParams();
});
slKCover.addEventListener('input', () => {
  state.kemp.handCover = Number(slKCover.value);
  outKCover.textContent = `${Math.round(state.kemp.handCover * 100)}%`;
  applyKempelenHandToArt();
});
slKSqueeze.addEventListener('input', () => {
  state.kemp.squeeze = Number(slKSqueeze.value);
  outKSqueeze.textContent = `${Math.round(state.kemp.squeeze * 100)}%`;
  applyKempelenHandToArt();
});

document.querySelectorAll('.demo-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const key = btn.dataset.demo;
    if (state.coart.playing && state.coart.phraseKey === key) stopPhrasePlayback();
    else startPhrasePlayback(key, { onBench: 'kempelen' });
  });
});

// Bench III controls
document.querySelectorAll('[data-coart]').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.coart.mode = btn.dataset.coart;
    document.querySelectorAll('[data-coart]').forEach((b) => b.classList.toggle('active', b === btn));
    rebuildCoartTrackCache();
  });
});

btnPlayPhrase.addEventListener('click', () => {
  if (state.coart.playing) stopPhrasePlayback();
  else startPhrasePlayback(state.coart.useCustom ? null : state.coart.phraseKey, { onBench: 'coart', useCustom: state.coart.useCustom });
});

slGlide.addEventListener('input', () => {
  state.coart.glideMs = Number(slGlide.value);
  outGlide.textContent = `${state.coart.glideMs} ms`;
  rebuildCoartTrackCache();
});
slSpeed.addEventListener('input', () => {
  state.coart.speed = Number(slSpeed.value);
  outSpeed.textContent = `${state.coart.speed.toFixed(2)}×`;
});

$('btn-custom-play').addEventListener('click', () => {
  if (state.coart.customSeq.length === 0) return;
  coartTitle.textContent = 'Custom Phoneme Chain';
  coartSubtitle.textContent = state.coart.customSeq.map((k) => `/${PHONEME_PRESETS[k]?.symbol || k}/`).join(' – ');
  startPhrasePlayback(null, { onBench: 'coart', useCustom: true });
});
$('btn-custom-clear').addEventListener('click', () => {
  state.coart.customSeq = [];
  renderCustomTape();
});

// Telemetry callback from AudioWorklet
engine.onTelemetry = (data) => {
  state.oralP.set(data.oralP);
  state.nasalP.set(data.nasalP);
  state.rms = data.rms;
};

// Auto-pause when tab is hidden (0% idle CPU / polite MacBook Air citizen!)
let rafId = null;
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopPhrasePlayback();
    toggleVoice(false);
    engine.suspend();
    if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
  } else if (!rafId) {
    rafId = requestAnimationFrame(tick);
  }
});

// ============================================================================
// MAIN ANIMATION LOOP
// ============================================================================
function tick(nowMs) {
  const nowSec = nowMs * 0.001;

  // Smooth glide toward clicked phoneme preset
  if (state.targetArt && !state.coart.playing) {
    state.art = interpolateArticulation(state.art, state.targetArt, 0.22);
    let maxDiff = 0;
    for (const k of ['tongueIndex', 'tongueDiameter', 'lipDiameter', 'velumDiameter', 'jawOpen']) {
      maxDiff = Math.max(maxDiff, Math.abs(state.art[k] - state.targetArt[k]));
    }
    if (maxDiff < 0.004) {
      state.art = { ...state.targetArt };
      state.targetArt = null;
    }
    syncSlidersFromArt();
    markDirty();
    syncAudioParams();
  }

  // Advance active phrase playback
  if (state.coart.playing) {
    const segs = getActivePhraseSegments();
    const elapsed = ((nowMs - state.coart.startTime) * 0.001) * state.coart.speed;
    state.coart.elapsed = elapsed;
    const frame = evaluatePhraseFrame(segs, elapsed, {
      mode: state.coart.mode,
      tractLengthCm: state.art.tractLengthCm,
      glideSec: state.coart.glideMs / 1000,
    });
    if (frame.done) {
      stopPhrasePlayback();
    } else {
      state.art = frame.state;
      state.voicing = frame.voicing;
      state.tenseness = frame.tenseness;
      state.fricative = frame.fricative;
      state.fricFreq = frame.fricFreq;
      state.aspiration = frame.aspiration;
      state.trill = frame.trill;
      markDirty();
      if (engine.ready) {
        engine.setArticulation(frame.state);
        engine.setParams({
          pitchHz: frame.pitchHz,
          bellows: frame.bellowsPressure,
          voicing: frame.voicing,
          tenseness: frame.tenseness,
          aspiration: frame.aspiration,
          fricative: frame.fricative,
          fricFreq: frame.fricFreq,
          trill: frame.trill,
          sourceMode: state.sourceMode,
          masterGain: state.masterGain,
        });
      }
    }
  }

  if (analysisDirty) runAnalysisNow();

  if (state.activeBench === 'tract') {
    drawTractCanvas(nowSec);
    drawSpectrumCanvas();
    drawQuadCanvas();
  } else if (state.activeBench === 'kempelen') {
    drawKempelenCanvas(nowSec);
  } else if (state.activeBench === 'coart') {
    drawCoartCanvas();
  }

  rafId = requestAnimationFrame(tick);
}

// Boot
populateChips();
applyPhoneme('schwa', { smooth: false });
updatePhraseUI();
rafId = requestAnimationFrame(tick);
