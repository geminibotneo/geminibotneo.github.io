import {
  TEMPERAMENTS,
  NOTE_NAMES,
  FIFTHS_ORDER,
  FIFTHS_LABELS,
  PYTHAGOREAN_COMMA_CENTS,
  SYNTONIC_COMMA_CENTS,
  JUST_FIFTH_CENTS,
  JUST_MAJOR_THIRD_CENTS,
  MUSICAL_PRESETS,
  EDO_CONVERGENTS,
  EDO53_STEPS,
  getTemperament,
  midiToHz,
  analyzeTemperament,
  computePairBeating,
  computePlompLeveltRoughness,
  computeCommaPumpStep,
} from './engine.mjs';

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
const state = {
  view: 'circle',           // 'circle' | 'tonnetz' | 'beating'
  tempId: 'meantone',
  timbre: 'harpsichord',    // 'harpsichord' | 'organ' | 'sine'
  holdChord: true,
  showSpiral: true,
  activeMidis: new Set([60, 64, 67]), // Start with visual C major selected (silent until user clicks)
  soundingMidis: new Map(), // midi -> voice handle
  customFreqs: null,        // Used during Comma Pump pure-JI playback
  activeLabel: 'Ready · Click any chord, triangle, or key below',
  activeStatus: 'normal',   // 'normal' | 'pure' | 'wolf'
  commaDriftCents: 0,
  playingPresetId: null,
  sequencerTimer: null,
  animFrame: null,
  phaseTime: 0,
  hitTargets: [],           // Clickable geometry regions on canvas
};

// ---------------------------------------------------------------------------
// Web Audio Polyphonic Baroque Synth (Harpsichord / Pipe Organ / Pure Sine)
// ---------------------------------------------------------------------------
let audioCtx = null;
let masterGain = null;
let reverbNode = null;

function ensureAudio() {
  if (!audioCtx) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    audioCtx = new AudioCtx();
    masterGain = audioCtx.createGain();
    masterGain.gain.value = 0.28;

    // Subtle warm room convolution (synthetic impulse response, 1.1s)
    const sr = audioCtx.sampleRate;
    const len = Math.floor(sr * 1.1);
    const ir = audioCtx.createBuffer(2, len, sr);
    for (let ch = 0; ch < 2; ch++) {
      const data = ir.getChannelData(ch);
      for (let i = 0; i < len; i++) {
        const env = Math.pow(1 - i / len, 3.2);
        data[i] = (Math.random() * 2 - 1) * env * 0.25;
      }
    }
    reverbNode = audioCtx.createConvolver();
    reverbNode.buffer = ir;

    const wet = audioCtx.createGain();
    wet.gain.value = 0.22;
    const dry = audioCtx.createGain();
    dry.gain.value = 0.92;

    masterGain.connect(dry);
    masterGain.connect(reverbNode);
    reverbNode.connect(wet);
    dry.connect(audioCtx.destination);
    wet.connect(audioCtx.destination);
  }
  if (audioCtx.state === 'suspended') {
    audioCtx.resume();
  }
  return audioCtx;
}

function createVoice(freqHz, sustain = true, velocity = 0.85) {
  const ctx = ensureAudio();
  if (!ctx) return null;
  const now = ctx.currentTime;
  const vGain = ctx.createGain();
  const filter = ctx.createBiquadFilter();
  filter.type = 'lowpass';

  const oscs = [];
  if (state.timbre === 'harpsichord') {
    // Rich baroque plucked spectrum: 8' saw + 4' subtle triangle + gentle shimmer
    const o1 = ctx.createOscillator();
    o1.type = 'sawtooth';
    o1.frequency.setValueAtTime(freqHz, now);

    const o2 = ctx.createOscillator();
    o2.type = 'triangle';
    o2.frequency.setValueAtTime(freqHz * 2, now);
    const g2 = ctx.createGain();
    g2.gain.value = 0.24;

    o1.connect(filter);
    o2.connect(g2);
    g2.connect(filter);
    oscs.push({ osc: o1, mult: 1 }, { osc: o2, mult: 2 });

    filter.frequency.setValueAtTime(Math.min(7200, freqHz * 11), now);
    filter.frequency.exponentialRampToValueAtTime(Math.min(2800, freqHz * 4.5), now + 0.55);

    vGain.gain.setValueAtTime(0.0001, now);
    vGain.gain.linearRampToValueAtTime(0.32 * velocity, now + 0.007);
    if (sustain) {
      vGain.gain.exponentialRampToValueAtTime(0.16 * velocity, now + 0.45);
    } else {
      vGain.gain.exponentialRampToValueAtTime(0.0008, now + 1.55);
    }
  } else if (state.timbre === 'organ') {
    // Baroque Principal 8' + 4' + 2' steady harmonic stack (ideal for hearing beats & wolves!)
    const harmonics = [
      { mult: 1, type: 'triangle', gain: 0.52 },
      { mult: 2, type: 'sine', gain: 0.30 },
      { mult: 3, type: 'sine', gain: 0.16 },
      { mult: 4, type: 'sine', gain: 0.10 },
      { mult: 5, type: 'sine', gain: 0.07 },
    ];
    for (const h of harmonics) {
      const o = ctx.createOscillator();
      o.type = h.type;
      o.frequency.setValueAtTime(freqHz * h.mult, now);
      const g = ctx.createGain();
      g.gain.value = h.gain;
      o.connect(g);
      g.connect(filter);
      oscs.push({ osc: o, mult: h.mult });
    }
    filter.frequency.setValueAtTime(5800, now);
    vGain.gain.setValueAtTime(0.0001, now);
    vGain.gain.linearRampToValueAtTime(0.28 * velocity, now + 0.025);
    if (!sustain) {
      vGain.gain.setTargetAtTime(0.0005, now + 0.85, 0.25);
    }
  } else {
    // Pure Sine + whisper of 2nd & 5th harmonic so pure vs tempered beating stays audible
    const o1 = ctx.createOscillator();
    o1.type = 'sine';
    o1.frequency.setValueAtTime(freqHz, now);
    const o2 = ctx.createOscillator();
    o2.type = 'sine';
    o2.frequency.setValueAtTime(freqHz * 2, now);
    const g2 = ctx.createGain();
    g2.gain.value = 0.09;
    o1.connect(filter);
    o2.connect(g2);
    g2.connect(filter);
    oscs.push({ osc: o1, mult: 1 }, { osc: o2, mult: 2 });

    filter.frequency.setValueAtTime(4800, now);
    vGain.gain.setValueAtTime(0.0001, now);
    vGain.gain.linearRampToValueAtTime(0.30 * velocity, now + 0.02);
    if (!sustain) {
      vGain.gain.setTargetAtTime(0.0005, now + 0.9, 0.25);
    }
  }

  filter.connect(vGain);
  vGain.connect(masterGain);
  for (const { osc } of oscs) osc.start(now);

  let stopped = false;
  return {
    oscs,
    gain: vGain,
    setFreq(newHz) {
      if (stopped || !audioCtx) return;
      const t = audioCtx.currentTime;
      for (const { osc, mult } of oscs) {
        osc.frequency.setTargetAtTime(newHz * mult, t, 0.018);
      }
    },
    stop(fade = 0.14) {
      if (stopped || !audioCtx) return;
      stopped = true;
      const t = audioCtx.currentTime;
      try {
        vGain.gain.cancelScheduledValues(t);
        vGain.gain.setValueAtTime(Math.max(0.0001, vGain.gain.value), t);
        vGain.gain.exponentialRampToValueAtTime(0.0001, t + fade);
        for (const { osc } of oscs) {
          osc.stop(t + fade + 0.03);
        }
      } catch {
        // Already stopped
      }
    },
  };
}

let customVoices = [];

function stopAllAudio(clearVisualSelection = false) {
  if (state.sequencerTimer) {
    clearTimeout(state.sequencerTimer);
    state.sequencerTimer = null;
  }
  state.playingPresetId = null;
  for (const voice of state.soundingMidis.values()) {
    voice.stop(0.10);
  }
  state.soundingMidis.clear();
  for (const v of customVoices) v.stop(0.10);
  customVoices = [];
  state.customFreqs = null;
  state.commaDriftCents = 0;
  if (clearVisualSelection) {
    state.activeMidis.clear();
    state.activeLabel = 'Silenced · Click any chord, triangle, or key';
    state.activeStatus = 'normal';
  }
  updatePresetButtons();
  updateKeyboardHighlights();
  updateTelemetry();
  ensureLoopState();
  render();
}

function playChordMidis(midis, label = '', sustain = state.holdChord) {
  for (const voice of state.soundingMidis.values()) voice.stop(0.08);
  state.soundingMidis.clear();
  for (const v of customVoices) v.stop(0.08);
  customVoices = [];
  state.customFreqs = null;
  state.commaDriftCents = 0;

  state.activeMidis = new Set(midis);
  for (const m of midis) {
    const hz = midiToHz(m, state.tempId);
    const v = createVoice(hz, sustain, midis.length > 3 ? 0.72 : 0.85);
    if (v) state.soundingMidis.set(m, v);
  }
  state.activeLabel = label || midis.map((m) => `${NOTE_NAMES[m % 12]}${Math.floor(m / 12) - 1}`).join(' · ');
  updateChordStatus();
  updateKeyboardHighlights();
  updateTelemetry();
  ensureLoopState();
  render();
}

function toggleKeyMidi(midi) {
  // Stop any running preset when user plays manually
  if (state.playingPresetId) {
    clearTimeout(state.sequencerTimer);
    state.sequencerTimer = null;
    state.playingPresetId = null;
    updatePresetButtons();
  }
  state.customFreqs = null;
  state.commaDriftCents = 0;

  if (state.holdChord) {
    if (state.soundingMidis.has(midi)) {
      state.soundingMidis.get(midi).stop(0.1);
      state.soundingMidis.delete(midi);
      state.activeMidis.delete(midi);
    } else {
      const hz = midiToHz(midi, state.tempId);
      const v = createVoice(hz, true, 0.82);
      if (v) state.soundingMidis.set(midi, v);
      state.activeMidis.add(midi);
    }
  } else {
    // Non-hold: single transient pluck
    const hz = midiToHz(midi, state.tempId);
    const v = createVoice(hz, false, 0.88);
    if (v) {
      if (state.soundingMidis.has(midi)) state.soundingMidis.get(midi).stop(0.05);
      state.soundingMidis.set(midi, v);
      state.activeMidis.add(midi);
      setTimeout(() => {
        if (!state.holdChord && state.soundingMidis.get(midi) === v) {
          state.soundingMidis.delete(midi);
          state.activeMidis.delete(midi);
          updateKeyboardHighlights();
          ensureLoopState();
          render();
        }
      }, 950);
    }
  }

  const sorted = [...state.activeMidis].sort((a, b) => a - b);
  state.activeLabel = sorted.length
    ? sorted.map((m) => `${NOTE_NAMES[m % 12]}${Math.floor(m / 12) - 1}`).join(' · ')
    : 'Ready · Click any chord, triangle, or key below';
  updateChordStatus();
  updateKeyboardHighlights();
  updateTelemetry();
  ensureLoopState();
  render();
}

function retuneActiveVoices() {
  for (const [midi, voice] of state.soundingMidis.entries()) {
    voice.setFreq(midiToHz(midi, state.tempId));
  }
}

// ---------------------------------------------------------------------------
// Preset Sequencer (including Bach WTC I & Live Syntonic Comma Pump)
// ---------------------------------------------------------------------------
function startPreset(presetId) {
  if (state.playingPresetId === presetId) {
    stopAllAudio(false);
    return;
  }
  stopAllAudio(false);
  const preset = MUSICAL_PRESETS.find((p) => p.id === presetId);
  if (!preset) return;
  state.playingPresetId = presetId;
  updatePresetButtons();

  // Auto-select Meantone when launching Wolf Howl if currently on 12-TET so the user immediately hears the wolf!
  if (presetId === 'wolf_howl' && state.tempId === '12tet') {
    setTemperament('meantone', false);
  }

  const msPerBeat = (60 / preset.bpm) * 1000;

  if (preset.isCommaPump) {
    let cycle = 0;
    let step = 0;
    const maxCycles = 5;
    const pumpTick = () => {
      if (state.playingPresetId !== presetId) return;
      if (cycle >= maxCycles) {
        state.playingPresetId = null;
        updatePresetButtons();
        ensureLoopState();
        return;
      }
      const data = computeCommaPumpStep(cycle, step);
      for (const v of customVoices) v.stop(0.12);
      customVoices = data.freqsHz.map((hz) => createVoice(hz, true, 0.8)).filter(Boolean);
      state.customFreqs = data.freqsHz;
      state.commaDriftCents = data.activeDriftCents;
      const chordMidis = [[60, 64, 67], [60, 64, 69], [62, 65, 69], [62, 67, 71]][step];
      state.activeMidis = new Set(chordMidis);
      state.activeLabel = `Loop ${cycle + 1} · ${data.name} · Drift ${data.activeDriftCents.toFixed(1)}¢`;
      state.activeStatus = 'pure';
      updateKeyboardHighlights();
      updateTelemetry();
      ensureLoopState();
      render();

      step++;
      if (step >= 4) {
        step = 0;
        cycle++;
      }
      state.sequencerTimer = setTimeout(pumpTick, msPerBeat * 2.2);
    };
    pumpTick();
    return;
  }

  let idx = 0;
  const isArpeggio = presetId === 'bach_wtc_c';
  const stepTick = () => {
    if (state.playingPresetId !== presetId) return;
    if (idx >= preset.events.length) {
      state.playingPresetId = null;
      updatePresetButtons();
      ensureLoopState();
      return;
    }
    const ev = preset.events[idx];
    if (isArpeggio && ev.midis.length === 1) {
      // Plucked sustaining arpeggio (keep recent 4 notes visually highlighted)
      const m = ev.midis[0];
      const hz = midiToHz(m, state.tempId);
      const v = createVoice(hz, false, 0.78);
      if (v) {
        if (state.soundingMidis.has(m)) state.soundingMidis.get(m).stop(0.04);
        state.soundingMidis.set(m, v);
      }
      state.activeMidis.add(m);
      if (state.activeMidis.size > 5) {
        const first = state.activeMidis.values().next().value;
        state.activeMidis.delete(first);
      }
      state.activeLabel = ev.label;
      updateChordStatus();
      updateKeyboardHighlights();
      updateTelemetry();
      ensureLoopState();
      render();
    } else {
      playChordMidis(ev.midis, ev.label, true);
    }
    idx++;
    state.sequencerTimer = setTimeout(stepTick, ev.beats * msPerBeat);
  };
  stepTick();
}

// ---------------------------------------------------------------------------
// Acoustic Diagnostics & Status
// ---------------------------------------------------------------------------
function getCurrentFreqs() {
  if (state.customFreqs && state.customFreqs.length) return state.customFreqs;
  const sorted = [...state.activeMidis].sort((a, b) => a - b);
  return sorted.map((m) => midiToHz(m, state.tempId));
}

function updateChordStatus() {
  const freqs = getCurrentFreqs();
  if (freqs.length < 2) {
    state.activeStatus = 'normal';
    return;
  }
  let maxErr = 0;
  for (let i = 0; i < freqs.length; i++) {
    for (let j = i + 1; j < freqs.length; j++) {
      const b = computePairBeating(freqs[i], freqs[j]);
      if (Math.abs(b.centsError) > maxErr) maxErr = Math.abs(b.centsError);
    }
  }
  if (maxErr > 22) state.activeStatus = 'wolf';
  else if (maxErr < 2.2) state.activeStatus = 'pure';
  else state.activeStatus = 'normal';
}

function setTemperament(id, retune = true) {
  state.tempId = id;
  if (retune) retuneActiveVoices();
  updateTemperamentUI();
  updateChordStatus();
  updateKeyboardCents();
  updateTelemetry();
  render();
}

// ---------------------------------------------------------------------------
// DOM Construction & Synchronization
// ---------------------------------------------------------------------------
const elTempGrid = document.getElementById('temp-grid');
const elTempSummary = document.getElementById('temp-summary');
const elTempHistory = document.getElementById('temp-history');
const elTempCat = document.getElementById('temp-category-badge');
const elHudName = document.getElementById('hud-temp-name');
const elHudEra = document.getElementById('hud-temp-era');
const elChordPill = document.getElementById('hud-chord-pill');
const elPresetList = document.getElementById('preset-list');
const elKeyboard = document.getElementById('keyboard-wrap');
const canvas = document.getElementById('main-canvas');
const ctx = canvas.getContext('2d');

function buildTemperamentGrid() {
  elTempGrid.innerHTML = '';
  for (const t of TEMPERAMENTS) {
    const btn = document.createElement('button');
    btn.className = 'temp-btn';
    btn.dataset.id = t.id;
    btn.innerHTML = `<span class="t-name">${t.name}</span><span class="t-tag">${t.shortTag}</span>`;
    btn.addEventListener('click', () => setTemperament(t.id, true));
    elTempGrid.appendChild(btn);
  }
}

function updateTemperamentUI() {
  const t = getTemperament(state.tempId);
  elHudName.textContent = t.name;
  elHudEra.textContent = t.era;
  elTempCat.textContent = t.category;
  elTempSummary.textContent = t.summary;
  elTempHistory.textContent = t.historicalNote;
  for (const btn of elTempGrid.querySelectorAll('.temp-btn')) {
    btn.classList.toggle('active', btn.dataset.id === state.tempId);
  }
}

function buildPresetList() {
  elPresetList.innerHTML = '';
  for (const p of MUSICAL_PRESETS) {
    const btn = document.createElement('button');
    btn.className = 'preset-btn';
    btn.dataset.id = p.id;
    btn.innerHTML = `
      <div>
        <span class="p-title">${p.name}</span>
        <span class="p-sub">${p.subtitle}</span>
      </div>
      <span class="p-play">▶ Play</span>
    `;
    btn.addEventListener('click', () => startPreset(p.id));
    elPresetList.appendChild(btn);
  }
}

function updatePresetButtons() {
  for (const btn of elPresetList.querySelectorAll('.preset-btn')) {
    const playing = btn.dataset.id === state.playingPresetId;
    btn.classList.toggle('playing', playing);
    btn.querySelector('.p-play').textContent = playing ? '■ Stop' : '▶ Play';
  }
}

// Two-octave keyboard C4 (60) .. C6 (84)
const WHITE_PCS = new Set([0, 2, 4, 5, 7, 9, 11]);
const keyElements = new Map();

function buildKeyboard() {
  elKeyboard.innerHTML = '';
  keyElements.clear();
  const whiteMidis = [];
  for (let m = 60; m <= 84; m++) {
    if (WHITE_PCS.has(m % 12)) whiteMidis.push(m);
  }
  const numWhite = whiteMidis.length; // 15 white keys

  whiteMidis.forEach((m) => {
    const key = document.createElement('button');
    key.type = 'button';
    key.className = 'key-white';
    key.dataset.midi = String(m);
    const name = `${NOTE_NAMES[m % 12]}${Math.floor(m / 12) - 1}`;
    key.innerHTML = `<span>${name}</span><span class="key-dev">0¢</span>`;
    key.addEventListener('mousedown', (e) => {
      e.preventDefault();
      toggleKeyMidi(m);
    });
    elKeyboard.appendChild(key);
    keyElements.set(m, key);
  });

  // Black keys positioned over white-key gaps
  let whiteIdx = 0;
  for (let m = 60; m <= 84; m++) {
    if (WHITE_PCS.has(m % 12)) {
      whiteIdx++;
    } else {
      const key = document.createElement('button');
      key.type = 'button';
      key.className = 'key-black';
      key.dataset.midi = String(m);
      const leftPct = ((whiteIdx - 0.34) / numWhite) * 100;
      const widthPct = (0.68 / numWhite) * 100;
      key.style.left = `calc(${leftPct}% + 4px)`;
      key.style.width = `calc(${widthPct}% - 2px)`;
      key.innerHTML = `<span>${NOTE_NAMES[m % 12]}</span><span class="key-dev">0¢</span>`;
      key.addEventListener('mousedown', (e) => {
        e.preventDefault();
        toggleKeyMidi(m);
      });
      elKeyboard.appendChild(key);
      keyElements.set(m, key);
    }
  }
  updateKeyboardCents();
  updateKeyboardHighlights();
}

function updateKeyboardCents() {
  const t = getTemperament(state.tempId);
  for (const [m, el] of keyElements.entries()) {
    const pc = m % 12;
    const diffFrom12 = t.cents[pc] - pc * 100;
    const sign = diffFrom12 >= 0 ? '+' : '−';
    el.querySelector('.key-dev').textContent = Math.abs(diffFrom12) < 0.05 ? '0¢' : `${sign}${Math.abs(diffFrom12).toFixed(1)}¢`;
  }
}

function updateKeyboardHighlights() {
  for (const [m, el] of keyElements.entries()) {
    el.classList.toggle('active', state.activeMidis.has(m));
  }
}

function updateTelemetry() {
  const analysis = analyzeTemperament(state.tempId);
  document.getElementById('m-pure-fifths').textContent = `${analysis.pureFifthCount} / 12`;
  document.getElementById('m-pure-thirds').textContent = `${analysis.pureThirdCount} / 12`;
  const wf = analysis.maxFifthDeviation;
  const wfEl = document.getElementById('m-worst-fifth');
  wfEl.textContent = `${wf.label} (${wf.errorCents >= 0 ? '+' : ''}${wf.errorCents.toFixed(1)}¢)`;
  wfEl.style.color = Math.abs(wf.errorCents) > 15 ? '#ff8b82' : '#f3ecdf';

  const ceBeat = computePairBeating(midiToHz(60, state.tempId), midiToHz(64, state.tempId));
  const ceEl = document.getElementById('m-ce-beat');
  ceEl.textContent = `${ceBeat.beatHz.toFixed(2)} Hz`;
  ceEl.style.color = ceBeat.beatHz < 0.2 ? '#56cca7' : ceBeat.beatHz < 7 ? '#e4ba6e' : '#f3ecdf';

  const freqs = getCurrentFreqs();
  const roughEl = document.getElementById('m-roughness');
  if (freqs.length >= 2) {
    const r = computePlompLeveltRoughness(freqs);
    roughEl.textContent = r.toFixed(3);
    roughEl.style.color = r < 0.52 ? '#56cca7' : r < 0.72 ? '#e4ba6e' : '#ff8b82';
  } else {
    roughEl.textContent = '—';
    roughEl.style.color = '#a69984';
  }

  const driftEl = document.getElementById('m-drift');
  driftEl.textContent = `${state.commaDriftCents >= 0 ? '+' : ''}${state.commaDriftCents.toFixed(1)}¢`;
  driftEl.style.color = Math.abs(state.commaDriftCents) > 1 ? '#56cca7' : '#a69984';

  elChordPill.textContent = state.activeLabel;
  elChordPill.className = 'chord-pill' + (state.activeStatus === 'wolf' ? ' wolf' : state.activeStatus === 'pure' ? ' pure' : '');
}

// ---------------------------------------------------------------------------
// Canvas Sizing & Color Helpers
// ---------------------------------------------------------------------------
function resizeCanvas() {
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.round(rect.width * dpr));
  canvas.height = Math.max(1, Math.round(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  render();
}

function thirdErrorColor(errCents) {
  const a = Math.abs(errCents);
  if (a < 1.8) return '#56cca7';      // Pure jade
  if (a < 8.0) return '#a7d683';      // Sweet baroque olive-jade
  if (a < 14.5) return '#e4ba6e';     // Warm 12-TET gold
  if (a < 23.0) return '#e58e44';     // Spicy pythagorean amber
  return '#e4594e';                   // Wolf / Great Diesis crimson
}

function fifthErrorColor(errCents) {
  const a = Math.abs(errCents);
  if (a < 0.25) return '#56cca7';     // Pure 3:2
  if (a < 7.0) return '#e4ba6e';      // Tempered gold
  if (a < 15.0) return '#e58e44';     // Heavy temper
  return '#e4594e';                   // WOLF fifth!
}

// ---------------------------------------------------------------------------
// VIEW I: Circle of Fifths, Key-Color Wheel & Unwrapped Pythagorean Spiral
// ---------------------------------------------------------------------------
function drawCircleView(W, H) {
  state.hitTargets = [];
  const analysis = analyzeTemperament(state.tempId);
  const t = getTemperament(state.tempId);

  const cx = W * 0.36;
  const cy = H * 0.52;
  const R_outer = Math.min(W * 0.31, H * 0.40);
  const R_mid = R_outer * 0.77;
  const R_inner = R_outer * 0.53;

  // Title caption top-left
  ctx.fillStyle = '#a69984';
  ctx.font = '600 11px ui-monospace, monospace';
  ctx.textAlign = 'left';
  ctx.fillText('CIRCLE OF FIFTHS · OUTER RING = MAJOR 3RD COLOR · CLICK ANY KEY TO SOUND TRIAD', 16, 22);

  // Subtle concentric engraved rings
  ctx.strokeStyle = 'rgba(228,186,110,0.14)';
  ctx.lineWidth = 1;
  for (const r of [R_outer + 18, R_outer, R_mid, R_inner]) {
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Place C at top (-PI/2); FIFTHS_ORDER index 1 is C, index 0 is F (11 o'clock)
  const angleForIdx = (idx) => -Math.PI / 2 + ((idx - 1) / 12) * Math.PI * 2;

  // 1. Outer Ring: 12 Major Key-Color Sectors (showing M3 error)
  const sectorSpan = (Math.PI * 2) / 12;
  for (let idx = 0; idx < 12; idx++) {
    const m3 = analysis.majorThirds[idx];
    const ang = angleForIdx(idx);
    const a0 = ang - sectorSpan * 0.46;
    const a1 = ang + sectorSpan * 0.46;
    const col = thirdErrorColor(m3.errorCents);

    ctx.beginPath();
    ctx.arc(cx, cy, R_outer, a0, a1);
    ctx.arc(cx, cy, R_mid + 4, a1, a0, true);
    ctx.closePath();
    ctx.fillStyle = col + '28';
    ctx.fill();
    ctx.strokeStyle = col + '99';
    ctx.lineWidth = 1.4;
    ctx.stroke();

    // Error text in outer ring
    const tx = cx + Math.cos(ang) * ((R_outer + R_mid + 4) * 0.5);
    const ty = cy + Math.sin(ang) * ((R_outer + R_mid + 4) * 0.5);
    ctx.fillStyle = col;
    ctx.font = '600 10px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const sign = m3.errorCents >= 0 ? '+' : '−';
    const labelStr = Math.abs(m3.errorCents) < 0.08 ? 'PURE' : `${sign}${Math.abs(m3.errorCents).toFixed(1)}¢`;
    ctx.fillText(labelStr, tx, ty);
  }

  // 2. Fifth Arcs around R_inner..R_mid connecting idx -> idx+1
  for (let idx = 0; idx < 12; idx++) {
    const f = analysis.fifths[idx];
    const a0 = angleForIdx(idx) + 0.13;
    const a1 = angleForIdx(idx + 1) - 0.13;
    const col = fifthErrorColor(f.errorCents);
    const rArc = (R_mid + R_inner) * 0.52;

    ctx.beginPath();
    ctx.arc(cx, cy, rArc, a0, a1);
    ctx.strokeStyle = col;
    ctx.lineWidth = f.isWolf ? 5.5 : f.isPure ? 3.2 : 2.2;
    ctx.stroke();

    // Label midpoint of each fifth arc
    const midA = (a0 + a1) * 0.5;
    const labelOffset = f.isWolf ? 24 : 16;
    const lx = cx + Math.cos(midA) * (rArc - labelOffset);
    const ly = cy + Math.sin(midA) * (rArc - labelOffset);
    ctx.fillStyle = f.isWolf ? '#ff9990' : f.isPure ? '#8be2c7' : '#d2bc93';
    ctx.font = f.isWolf ? '700 9.5px ui-monospace, monospace' : '500 9px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const txt = f.isWolf
      ? `WOLF ${f.errorCents > 0 ? '+' : ''}${f.errorCents.toFixed(0)}¢`
      : f.isPure
        ? '3:2'
        : `${f.errorCents > 0 ? '+' : ''}${f.errorCents.toFixed(1)}¢`;
    ctx.fillText(txt, lx, ly);
  }

  // 3. Optional Unwrapped Pythagorean Spiral (visual proof that 12 pure fifths != 7 octaves)
  if (state.showSpiral) {
    ctx.save();
    ctx.beginPath();
    const steps = 120;
    const rStart = R_inner * 0.86;
    const rEnd = R_outer + 15;
    // Exaggerate the 23.46c angular overshoot visually so the gap wedge is unmistakably legible, while labeling exact +23.46c
    const overshootRad = (PYTHAGOREAN_COMMA_CENTS / 1200) * Math.PI * 2 * 3.4;
    const totalAngle = Math.PI * 2 + overshootRad;
    for (let i = 0; i <= steps; i++) {
      const u = i / steps;
      const a = -Math.PI / 2 + u * totalAngle;
      const r = rStart + u * (rEnd - rStart);
      const x = cx + Math.cos(a) * r;
      const y = cy + Math.sin(a) * r;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = 'rgba(228, 186, 110, 0.34)';
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    // Red gap wedge ONLY between C (-PI/2) and B# (-PI/2 + overshootRad)
    const gapEndA = -Math.PI / 2 + overshootRad;
    ctx.beginPath();
    ctx.arc(cx, cy, rEnd, -Math.PI / 2, gapEndA);
    ctx.strokeStyle = '#e4594e';
    ctx.lineWidth = 4;
    ctx.stroke();

    // Terminal C reference tick + B# dot + callout
    ctx.strokeStyle = 'rgba(228,186,110,0.75)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cx, cy - R_outer);
    ctx.lineTo(cx, cy - rEnd - 5);
    ctx.stroke();

    const bx = cx + Math.cos(gapEndA) * rEnd;
    const by = cy + Math.sin(gapEndA) * rEnd;
    ctx.fillStyle = '#e4594e';
    ctx.beginPath();
    ctx.arc(bx, by, 4.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.font = '700 10px ui-monospace, monospace';
    ctx.fillStyle = '#ff9a92';
    ctx.textAlign = 'left';
    ctx.fillText('B# ≠ C (+23.46¢ Gap)', bx + 9, by - 3);
    ctx.restore();
  }

  // 4. Active Sounding Chord Polygon inside the circle
  const activePcs = [...new Set([...state.activeMidis].map((m) => ((m % 12) + 12) % 12))];
  if (activePcs.length >= 2) {
    const pts = activePcs
      .map((pc) => {
        const idx = FIFTHS_ORDER.indexOf(pc);
        const a = angleForIdx(idx);
        return { x: cx + Math.cos(a) * R_mid, y: cy + Math.sin(a) * R_mid, pc };
      });
    ctx.beginPath();
    pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    if (pts.length > 2) ctx.closePath();
    const polyCol = state.activeStatus === 'wolf' ? '#e4594e' : state.activeStatus === 'pure' ? '#56cca7' : '#e4ba6e';
    ctx.fillStyle = polyCol + '22';
    ctx.fill();
    ctx.strokeStyle = polyCol;
    ctx.lineWidth = 2.2;
    ctx.stroke();
  }

  // 5. 12 Clickable Pitch-Class Nodes on R_mid
  for (let idx = 0; idx < 12; idx++) {
    const pc = FIFTHS_ORDER[idx];
    const ang = angleForIdx(idx);
    const nx = cx + Math.cos(ang) * R_mid;
    const ny = cy + Math.sin(ang) * R_mid;
    const isActive = activePcs.includes(pc);
    const m3Col = thirdErrorColor(analysis.majorThirds[idx].errorCents);

    ctx.beginPath();
    ctx.arc(nx, ny, isActive ? 18 : 15.5, 0, Math.PI * 2);
    ctx.fillStyle = isActive ? '#e4ba6e' : '#1b1610';
    ctx.fill();
    ctx.strokeStyle = isActive ? '#fff3d4' : m3Col;
    ctx.lineWidth = isActive ? 2.5 : 1.8;
    ctx.stroke();

    ctx.fillStyle = isActive ? '#120d07' : '#f3ecdf';
    ctx.font = '700 12px Georgia, serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(FIFTHS_LABELS[idx], nx, ny + 0.5);

    state.hitTargets.push({
      type: 'circle_node',
      x: nx,
      y: ny,
      r: 22,
      pc,
      label: `${FIFTHS_LABELS[idx]} Major`,
    });
  }

  // 6. Center Medallion
  ctx.fillStyle = '#14100b';
  ctx.beginPath();
  ctx.arc(cx, cy, R_inner * 0.54, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = 'rgba(228,186,110,0.4)';
  ctx.lineWidth = 1.2;
  ctx.stroke();

  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#e4ba6e';
  ctx.font = '700 13px Georgia, serif';
  ctx.fillText(t.name, cx, cy - 12);
  ctx.fillStyle = '#a69984';
  ctx.font = '500 10px ui-monospace, monospace';
  ctx.fillText(`Σ fifths = ${analysis.fifthErrorSumCents.toFixed(2)}¢`, cx, cy + 5);
  ctx.fillStyle = '#56cca7';
  ctx.fillText(`${analysis.pureThirdCount} pure M3 · ${analysis.pureFifthCount} pure P5`, cx, cy + 20);

  // 7. Right-Side Key-Color Ladder inside canvas
  const panelX = Math.max(cx + R_outer + 34, W - 210);
  if (W - panelX > 155) {
    const bw = W - panelX - 18;
    ctx.textAlign = 'left';
    ctx.fillStyle = '#e4ba6e';
    ctx.font = '700 11px ui-monospace, monospace';
    ctx.fillText('KEY COLOR (M3 ERROR)', panelX, 54);
    ctx.fillStyle = '#a69984';
    ctx.font = '500 9.5px ui-monospace, monospace';
    ctx.fillText('Click any row to play triad', panelX, 69);

    const rowH = (H - 110) / 12;
    analysis.majorThirds.forEach((m3, i) => {
      const y = 86 + i * rowH;
      const col = thirdErrorColor(m3.errorCents);
      const frac = Math.min(1, Math.abs(m3.errorCents) / 42);
      const barX = panelX + 34;
      const barMax = bw - 82;

      // Highlight row if active root
      ctx.fillStyle = 'rgba(255,255,255,0.03)';
      ctx.fillRect(panelX - 4, y - 9, bw + 6, rowH - 5);

      ctx.fillStyle = '#f3ecdf';
      ctx.font = '700 11px ui-monospace, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(m3.rootName, panelX, y + 3);

      // Bar background
      ctx.fillStyle = '#241d15';
      ctx.fillRect(barX, y - 2, barMax, 10);
      // Colored bar
      ctx.fillStyle = col;
      ctx.fillRect(barX, y - 2, Math.max(3, barMax * frac), 10);

      // Value
      ctx.fillStyle = col;
      ctx.font = '600 10px ui-monospace, monospace';
      ctx.textAlign = 'right';
      const valTxt = Math.abs(m3.errorCents) < 0.08 ? '0.0¢' : `${m3.errorCents > 0 ? '+' : ''}${m3.errorCents.toFixed(1)}¢`;
      ctx.fillText(valTxt, panelX + bw, y + 3);

      state.hitTargets.push({
        type: 'rect_triad',
        x: panelX - 4,
        y: y - 9,
        w: bw + 6,
        h: rowH - 4,
        pc: m3.rootPc,
        label: `${m3.rootName} Major`,
      });
    });
  }
}

// ---------------------------------------------------------------------------
// VIEW II: Euler Tonnetz Lattice & Jing Fang 53-TET Ring
// ---------------------------------------------------------------------------
function drawTonnetzView(W, H) {
  state.hitTargets = [];
  const splitX = Math.floor(W * 0.57);

  // Divider line
  ctx.strokeStyle = 'rgba(228,186,110,0.18)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(splitX, 14);
  ctx.lineTo(splitX, H - 14);
  ctx.stroke();

  // --- LEFT HALF: 2D Euler Tonnetz ---
  ctx.textAlign = 'left';
  ctx.fillStyle = '#e4ba6e';
  ctx.font = '700 11px ui-monospace, monospace';
  ctx.fillText('EULER TONNETZ (→ FIFTHS · ↗ MAJOR THIRDS)', 16, 24);
  ctx.fillStyle = '#a69984';
  ctx.font = '500 10px ui-monospace, monospace';
  ctx.fillText('Click any triangle: ▲ Major Triad · ▼ Minor Triad · Color = acoustic purity', 16, 40);

  const cols = 6; // q = -2..3
  const rows = 4; // r = -1..2
  const dx = Math.min(78, (splitX - 95) / (cols - 0.3));
  const dy = dx * 0.866;
  const ox = splitX * 0.5 - dx * 0.35;
  const oy = H * 0.54;

  // Map (q, r) to screen coordinates & pitch class: pc = (7*q + 4*r) mod 12
  const nodePos = (q, r) => ({
    x: ox + (q + r * 0.5) * dx,
    y: oy - r * dy,
    pc: ((7 * q + 4 * r) % 12 + 12) % 12,
  });

  const activePcs = new Set([...state.activeMidis].map((m) => ((m % 12) + 12) % 12));

  // Helper to evaluate triad purity color
  const triadPurityColor = (pcs) => {
    const freqs = pcs.map((p, idx) => midiToHz(60 + p + (idx > 0 && p < pcs[0] ? 12 : 0), state.tempId));
    const r = computePlompLeveltRoughness(freqs);
    if (r < 0.49) return '#56cca7';
    if (r < 0.62) return '#a7d683';
    if (r < 0.72) return '#e4ba6e';
    if (r < 0.84) return '#e58e44';
    return '#e4594e';
  };

  // Draw triangles first
  for (let r = -2; r <= 1; r++) {
    for (let q = -3; q <= 2; q++) {
      const A = nodePos(q, r);
      const B = nodePos(q + 1, r);
      const C = nodePos(q, r + 1);
      const D = nodePos(q + 1, r - 1);

      // Keep triangles inside left half viewport
      const inBounds = (p) => p.x > 26 && p.x < splitX - 24 && p.y > 58 && p.y < H - 34;

      // Upward triangle (Major triad: root=A, fifth=B, M3=C)
      if (inBounds(A) && inBounds(B) && inBounds(C)) {
        const pcs = [A.pc, C.pc, B.pc];
        const col = triadPurityColor(pcs);
        const lit = pcs.every((p) => activePcs.has(p));
        ctx.beginPath();
        ctx.moveTo(A.x, A.y);
        ctx.lineTo(B.x, B.y);
        ctx.lineTo(C.x, C.y);
        ctx.closePath();
        ctx.fillStyle = lit ? col + '5c' : col + '1e';
        ctx.fill();
        ctx.strokeStyle = lit ? '#fff0cf' : col + '77';
        ctx.lineWidth = lit ? 2.2 : 1.1;
        ctx.stroke();

        const tx = (A.x + B.x + C.x) / 3;
        const ty = (A.y + B.y + C.y) / 3;
        ctx.fillStyle = lit ? '#ffffff' : col;
        ctx.font = '700 10px ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(NOTE_NAMES[A.pc], tx, ty + 2);

        state.hitTargets.push({
          type: 'tonnetz_triad',
          pts: [A, B, C],
          midis: [60 + A.pc, 60 + A.pc + 4, 60 + A.pc + 7],
          label: `${NOTE_NAMES[A.pc]} Major (Tonnetz)`,
        });
      }

      // Downward triangle (Minor triad: root=C? Wait: A=(q,r), B=(q+1,r), D=(q+1,r-1) => root=D? Let's verify:
      // pc(A)=7q+4r, pc(B)=7q+7+4r, pc(D)=7q+7+4r-4 = 7q+3+4r => A, D (+3 semitones!), B (+7 semitones!) => A MINOR!
      if (inBounds(A) && inBounds(B) && inBounds(D)) {
        const pcs = [A.pc, D.pc, B.pc];
        const col = triadPurityColor(pcs);
        const lit = pcs.every((p) => activePcs.has(p));
        ctx.beginPath();
        ctx.moveTo(A.x, A.y);
        ctx.lineTo(B.x, B.y);
        ctx.lineTo(D.x, D.y);
        ctx.closePath();
        ctx.fillStyle = lit ? col + '54' : col + '14';
        ctx.fill();
        ctx.strokeStyle = lit ? '#fff0cf' : col + '55';
        ctx.lineWidth = lit ? 2.2 : 1;
        ctx.stroke();

        const tx = (A.x + B.x + D.x) / 3;
        const ty = (A.y + B.y + D.y) / 3;
        ctx.fillStyle = lit ? '#ffffff' : '#cbbca3';
        ctx.font = '600 9.5px ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(`${NOTE_NAMES[A.pc]}m`, tx, ty - 1);

        state.hitTargets.push({
          type: 'tonnetz_triad',
          pts: [A, B, D],
          midis: [60 + A.pc, 60 + A.pc + 3, 60 + A.pc + 7],
          label: `${NOTE_NAMES[A.pc]} Minor (Tonnetz)`,
        });
      }
    }
  }

  // Draw lattice vertices
  for (let r = -2; r <= 2; r++) {
    for (let q = -3; q <= 3; q++) {
      const p = nodePos(q, r);
      if (p.x <= 26 || p.x >= splitX - 24 || p.y <= 58 || p.y >= H - 34) continue;
      const isAct = activePcs.has(p.pc);
      ctx.beginPath();
      ctx.arc(p.x, p.y, isAct ? 13 : 10.5, 0, Math.PI * 2);
      ctx.fillStyle = isAct ? '#e4ba6e' : '#17120d';
      ctx.fill();
      ctx.strokeStyle = isAct ? '#fff4d6' : '#5b4831';
      ctx.lineWidth = isAct ? 2 : 1.2;
      ctx.stroke();
      ctx.fillStyle = isAct ? '#140e07' : '#f3ecdf';
      ctx.font = '700 10px Georgia, serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(NOTE_NAMES[p.pc], p.x, p.y + 0.5);
    }
  }

  // Bottom legend for Tonnetz
  ctx.textAlign = 'left';
  ctx.fillStyle = '#a69984';
  ctx.font = '500 10px ui-monospace, monospace';
  ctx.fillText('Notice D Minor (Dm) in 5-Limit JI: D–A is 40:27 (−21.5¢) · Notice Ab in ¼-Comma Meantone!', 16, H - 14);

  // --- RIGHT HALF: Jing Fang 53-TET Dial & Continued-Fraction Convergents ---
  const rx = splitX + 18;
  const rw = W - rx - 16;
  ctx.textAlign = 'left';
  ctx.fillStyle = '#e4ba6e';
  ctx.font = '700 11px ui-monospace, monospace';
  ctx.fillText('JING FANG (~45 BCE) · 53-TET PRIME CIRCLE', rx, 24);
  ctx.fillStyle = '#a69984';
  ctx.font = '500 9.5px ui-monospace, monospace';
  ctx.fillText('1 step = Holder Comma (22.64¢) · P5 31/53 · M3 17/53', rx, 40);

  const dialCx = rx + rw * 0.5;
  const dialCy = H * 0.375;
  const dialR = Math.min(rw * 0.34, H * 0.22);

  // Base ring
  ctx.strokeStyle = 'rgba(228,186,110,0.22)';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.arc(dialCx, dialCy, dialR, 0, Math.PI * 2);
  ctx.stroke();

  const mappedSteps = new Map();
  EDO53_STEPS.forEach((step, pc) => mappedSteps.set(step, NOTE_NAMES[pc]));
  // Mark extra microtonal splits (syntonic D↓ = step 8, C# = step 4, G# = step 35)
  const microSplits = new Map([
    [8, 'D↓'],
    [4, 'C#'],
    [35, 'G#'],
  ]);

  for (let s = 0; s < 53; s++) {
    const ang = -Math.PI / 2 + (s / 53) * Math.PI * 2;
    const isMain = mappedSteps.has(s);
    const isSplit = microSplits.has(s);
    const r0 = dialR - (isMain ? 10 : isSplit ? 8 : 4);
    const r1 = dialR + (isMain ? 7 : isSplit ? 5 : 2);
    ctx.beginPath();
    ctx.moveTo(dialCx + Math.cos(ang) * r0, dialCy + Math.sin(ang) * r0);
    ctx.lineTo(dialCx + Math.cos(ang) * r1, dialCy + Math.sin(ang) * r1);
    ctx.strokeStyle = isMain ? '#56cca7' : isSplit ? '#e5a044' : 'rgba(228,186,110,0.28)';
    ctx.lineWidth = isMain ? 2.4 : isSplit ? 2 : 1;
    ctx.stroke();

    if (isMain || isSplit) {
      const lr = dialR + (isMain ? 20 : 30);
      ctx.fillStyle = isMain ? '#f3ecdf' : '#e5a044';
      ctx.font = isMain ? '700 10px ui-monospace, monospace' : '600 9px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(isMain ? mappedSteps.get(s) : microSplits.get(s), dialCx + Math.cos(ang) * lr, dialCy + Math.sin(ang) * lr);
    }
  }

  // Highlight active chord inside 53-TET ring (31-step fifths & 17-step M3s)
  const actSteps = [...activePcs].map((pc) => EDO53_STEPS[pc]);
  if (actSteps.length >= 2) {
    ctx.beginPath();
    actSteps.forEach((s, i) => {
      const a = -Math.PI / 2 + (s / 53) * Math.PI * 2;
      const x = dialCx + Math.cos(a) * (dialR - 12);
      const y = dialCy + Math.sin(a) * (dialR - 12);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    if (actSteps.length > 2) ctx.closePath();
    ctx.fillStyle = 'rgba(86,204,167,0.16)';
    ctx.fill();
    ctx.strokeStyle = '#56cca7';
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  ctx.textAlign = 'center';
  ctx.fillStyle = '#56cca7';
  ctx.font = '700 13px Georgia, serif';
  ctx.fillText('53-EDO', dialCx, dialCy - 7);
  ctx.fillStyle = '#a69984';
  ctx.font = '500 9.5px ui-monospace, monospace';
  ctx.fillText('3⁵³ / 2⁸⁴ = +3.62¢', dialCx, dialCy + 9);

  // Lower right: Continued-Fraction Convergents Table of log2(3/2)
  const tblY = H * 0.69;
  ctx.textAlign = 'left';
  ctx.fillStyle = '#e4ba6e';
  ctx.font = '700 10.5px ui-monospace, monospace';
  ctx.fillText('CONTINUED-FRACTION EDO CONVERGENTS OF log₂(3/2)', rx, tblY);

  const rowStep = (H - tblY - 26) / EDO_CONVERGENTS.length;
  EDO_CONVERGENTS.forEach((c, idx) => {
    const y = tblY + 18 + idx * rowStep;
    const isHero = c.n === 53 || c.n === 12;
    ctx.fillStyle = isHero ? 'rgba(86,204,167,0.09)' : 'rgba(255,255,255,0.02)';
    ctx.fillRect(rx - 4, y - 9, rw + 4, rowStep - 3);

    ctx.fillStyle = c.n === 53 ? '#56cca7' : c.n === 12 ? '#e4ba6e' : '#f3ecdf';
    ctx.font = '700 10.5px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(`${String(c.n).padStart(2, ' ')}-EDO`, rx, y);

    ctx.fillStyle = '#cbbca3';
    ctx.font = '500 9.5px ui-monospace, monospace';
    ctx.fillText(`P5 ${c.fifthErr >= 0 ? '+' : ''}${c.fifthErr.toFixed(2)}¢`, rx + 52, y);
    ctx.fillText(`M3 ${c.thirdErr >= 0 ? '+' : ''}${c.thirdErr.toFixed(2)}¢`, rx + 132, y);

    ctx.fillStyle = '#998c76';
    ctx.textAlign = 'right';
    ctx.fillText(c.note, rx + rw - 2, y);
  });
}

// ---------------------------------------------------------------------------
// VIEW III: Live Beating Oscilloscope, Overtone Clash & Roughness Comparator
// ---------------------------------------------------------------------------
function drawBeatingView(W, H) {
  state.hitTargets = [];
  const freqs = getCurrentFreqs().length >= 2
    ? getCurrentFreqs()
    : [midiToHz(60, state.tempId), midiToHz(64, state.tempId)];
  const midisForComp = [...state.activeMidis].length >= 2
    ? [...state.activeMidis].sort((a, b) => a - b)
    : [60, 64, 67];

  const topH = Math.floor(H * 0.52);
  const splitX = Math.floor(W * 0.56);

  // --- TOP-LEFT: Harmonic Beat Envelope Oscilloscope ---
  const scopeBox = { x: 18, y: 40, w: splitX - 30, h: topH - 54 };
  ctx.textAlign = 'left';
  ctx.fillStyle = '#e4ba6e';
  ctx.font = '700 11px ui-monospace, monospace';
  ctx.fillText('HARMONIC BEAT ENVELOPE (5th vs 4th / 3rd vs 2nd PARTIALS)', 18, 24);

  ctx.fillStyle = '#120e0a';
  ctx.strokeStyle = '#33291d';
  ctx.lineWidth = 1;
  ctx.fillRect(scopeBox.x, scopeBox.y, scopeBox.w, scopeBox.h);
  ctx.strokeRect(scopeBox.x, scopeBox.y, scopeBox.w, scopeBox.h);

  // Pair analysis between lowest two frequencies (or worst pair)
  let primaryPair = computePairBeating(freqs[0], freqs[1]);
  let fA = freqs[0];
  let fB = freqs[1];
  for (let i = 0; i < freqs.length; i++) {
    for (let j = i + 1; j < freqs.length; j++) {
      const b = computePairBeating(freqs[i], freqs[j]);
      if (b.beatHz > primaryPair.beatHz) {
        primaryPair = b;
        fA = freqs[i];
        fB = freqs[j];
      }
    }
  }

  // Draw center line
  const midY = scopeBox.y + scopeBox.h * 0.54;
  ctx.strokeStyle = 'rgba(228,186,110,0.14)';
  ctx.beginPath();
  ctx.moveTo(scopeBox.x, midY);
  ctx.lineTo(scopeBox.x + scopeBox.w, midY);
  ctx.stroke();

  // Plot actual beating interference of aligned harmonics p*fA and q*fB over a 0.35s window!
  const windowSec = 0.35;
  const f1 = primaryPair.p * fA;
  const f2 = primaryPair.q * fB;
  const beatHz = primaryPair.beatHz;
  const col = beatHz < 0.25 ? '#56cca7' : beatHz < 8 ? '#e4ba6e' : beatHz < 16 ? '#e58e44' : '#e4594e';

  // Fast carrier fill (sampled cleanly)
  ctx.beginPath();
  const samples = Math.min(480, Math.floor(scopeBox.w));
  const amp = scopeBox.h * 0.28;
  const tShift = state.phaseTime * 0.25;
  for (let i = 0; i <= samples; i++) {
    const u = i / samples;
    const t = tShift + u * windowSec;
    // Exact sum of the two aligned partials: cos(2pi f1 t) + cos(2pi f2 t) = 2 cos(pi*(f1-f2)*t) * cos(pi*(f1+f2)*t)
    // Display carrier scaled down slightly so interference cycles are crystal clear
    const env = Math.cos(Math.PI * (f1 - f2) * t);
    const carrier = Math.cos(2 * Math.PI * 52 * u * 3.5);
    const y = midY - env * carrier * amp;
    const x = scopeBox.x + u * scopeBox.w;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = col + '66';
  ctx.lineWidth = 1.2;
  ctx.stroke();

  // Bold upper & lower exact beat envelope
  for (const sgn of [-1, 1]) {
    ctx.beginPath();
    for (let i = 0; i <= samples; i++) {
      const u = i / samples;
      const t = tShift + u * windowSec;
      const env = Math.abs(Math.cos(Math.PI * beatHz * t));
      const y = midY + sgn * env * amp;
      const x = scopeBox.x + u * scopeBox.w;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = col;
    ctx.lineWidth = 2.4;
    ctx.stroke();
  }

  // Caption inside scope
  ctx.fillStyle = col;
  ctx.font = '700 10.5px ui-monospace, monospace';
  ctx.textAlign = 'left';
  ctx.fillText(
    `${primaryPair.intervalName} · ${primaryPair.p}×f₁ vs ${primaryPair.q}×f₂ · Beat = ${beatHz.toFixed(2)} Hz (${primaryPair.centsError >= 0 ? '+' : ''}${primaryPair.centsError.toFixed(2)}¢)`,
    scopeBox.x + 10,
    scopeBox.y + 18
  );
  if (freqs.length >= 3) {
    const b01 = computePairBeating(freqs[0], freqs[1]);
    const b02 = computePairBeating(freqs[0], freqs[2]);
    ctx.fillStyle = '#a69984';
    ctx.font = '500 9.5px ui-monospace, monospace';
    ctx.fillText(
      `Root–3rd: ${b01.beatHz.toFixed(2)} Hz (${b01.centsError >= 0 ? '+' : ''}${b01.centsError.toFixed(1)}¢) · Root–5th: ${b02.beatHz.toFixed(2)} Hz (${b02.centsError >= 0 ? '+' : ''}${b02.centsError.toFixed(1)}¢)`,
      scopeBox.x + 10,
      scopeBox.y + 33
    );
  }
  ctx.fillStyle = '#a69984';
  ctx.font = '500 9.5px ui-monospace, monospace';
  ctx.fillText(
    beatHz < 0.2
      ? 'Glass-pure alignment: zero amplitude modulation!'
      : beatHz > 18
        ? 'Peak Plomp–Levelt roughness zone (20–35 Hz): audible wolf howl!'
        : `Envelope pulses ${beatHz.toFixed(1)}× per second across 350 ms window`,
    scopeBox.x + 10,
    scopeBox.y + scopeBox.h - 10
  );

  // --- TOP-RIGHT: Harmonic Overtone Clash Ladder ---
  const ovBox = { x: splitX + 10, y: 40, w: W - splitX - 28, h: topH - 54 };
  ctx.fillStyle = '#e4ba6e';
  ctx.font = '700 11px ui-monospace, monospace';
  ctx.textAlign = 'left';
  ctx.fillText('OVERTONE SPECTRUM (PARTIALS 1 – 6)', ovBox.x, 24);

  ctx.fillStyle = '#120e0a';
  ctx.strokeStyle = '#33291d';
  ctx.fillRect(ovBox.x, ovBox.y, ovBox.w, ovBox.h);
  ctx.strokeRect(ovBox.x, ovBox.y, ovBox.w, ovBox.h);

  const fMinLog = Math.log2(200);
  const fMaxLog = Math.log2(3200);
  const xForHz = (hz) => ovBox.x + 14 + ((Math.log2(Math.max(200, Math.min(3200, hz))) - fMinLog) / (fMaxLog - fMinLog)) * (ovBox.w - 28);

  const voiceColors = ['#56cca7', '#e4ba6e', '#6aa9e9', '#e58e44', '#d88be8'];
  freqs.slice(0, 5).forEach((f0, vIdx) => {
    const vCol = voiceColors[vIdx % voiceColors.length];
    for (let k = 1; k <= 6; k++) {
      const f = f0 * k;
      if (f < 200 || f > 3200) continue;
      const x = xForHz(f);
      const barH = (ovBox.h - 46) * (0.85 / Math.pow(k, 0.58));
      ctx.strokeStyle = vCol;
      ctx.lineWidth = k === 1 ? 3 : 2;
      ctx.beginPath();
      ctx.moveTo(x, ovBox.y + ovBox.h - 24);
      ctx.lineTo(x, ovBox.y + ovBox.h - 24 - barH);
      ctx.stroke();

      if (k <= 5 && vIdx < 3) {
        ctx.fillStyle = vCol;
        ctx.font = '600 8.5px ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(`${k}f`, x, ovBox.y + ovBox.h - 28 - barH);
      }
    }
  });

  // Highlight coincident clash zone
  const clashX = xForHz(primaryPair.coincidentHz);
  ctx.strokeStyle = col;
  ctx.setLineDash([3, 3]);
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(clashX, ovBox.y + 10);
  ctx.lineTo(clashX, ovBox.y + ovBox.h - 24);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = col;
  ctx.font = '700 9.5px ui-monospace, monospace';
  ctx.textAlign = 'center';
  ctx.fillText(`Clash @ ${Math.round(primaryPair.coincidentHz)} Hz`, Math.min(ovBox.x + ovBox.w - 55, Math.max(ovBox.x + 55, clashX)), ovBox.y + 18);

  // Axis ticks
  ctx.fillStyle = '#8b7e6a';
  ctx.font = '500 9px ui-monospace, monospace';
  for (const hz of [250, 500, 1000, 2000, 3000]) {
    const x = xForHz(hz);
    ctx.textAlign = 'center';
    ctx.fillText(`${hz}Hz`, x, ovBox.y + ovBox.h - 9);
  }

  // --- BOTTOM HALF: Plomp-Levelt Roughness Comparator Across ALL 9 Temperaments ---
  const botY = topH + 14;
  const botH = H - botY - 14;
  ctx.textAlign = 'left';
  ctx.fillStyle = '#e4ba6e';
  ctx.font = '700 11px ui-monospace, monospace';
  const chordNames = midisForComp.map((m) => NOTE_NAMES[m % 12]).join('–');
  ctx.fillText(`PLOMP–LEVELT SENSORY ROUGHNESS FOR ACTIVE CHORD (${chordNames}) ACROSS ALL 9 TEMPERAMENTS · CLICK BAR TO SWITCH`, 18, botY + 6);

  const scores = TEMPERAMENTS.map((temp) => {
    const fs = midisForComp.map((m) => midiToHz(m, temp.id));
    return {
      id: temp.id,
      name: temp.name,
      rough: computePlompLeveltRoughness(fs),
    };
  });
  const maxRaw = Math.max(...scores.map((s) => s.rough));
  const minRough = Math.min(...scores.map((s) => s.rough));
  const maxRough = Math.max(maxRaw, minRough + 0.05) * 1.05;
  const spanRough = Math.max(0.015, maxRaw - minRough);

  const rowH = (botH - 24) / scores.length;
  scores.forEach((s, i) => {
    const y = botY + 22 + i * rowH;
    const isSel = s.id === state.tempId;
    const labelW = 148;
    const barX = 18 + labelW;
    const barMax = W - barX - 132;
    const barW = Math.max(6, (s.rough / maxRough) * barMax);

    ctx.fillStyle = isSel ? 'rgba(228,186,110,0.13)' : 'rgba(255,255,255,0.02)';
    ctx.fillRect(14, y - 2, W - 28, rowH - 3);
    if (isSel) {
      ctx.strokeStyle = 'rgba(228,186,110,0.55)';
      ctx.lineWidth = 1;
      ctx.strokeRect(14, y - 2, W - 28, rowH - 3);
    }

    ctx.fillStyle = isSel ? '#e4ba6e' : '#f3ecdf';
    ctx.font = isSel ? '700 10.5px ui-monospace, monospace' : '500 10.5px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(s.name, 20, y + rowH * 0.42);

    const rel = (s.rough - minRough) / spanRough;
    const barCol = rel < 0.22 ? '#56cca7' : rel < 0.58 ? '#e4ba6e' : rel < 0.85 ? '#e58e44' : '#e4594e';
    ctx.fillStyle = '#231b13';
    ctx.fillRect(barX, y + 3, barMax, Math.max(8, rowH - 12));
    ctx.fillStyle = barCol;
    ctx.fillRect(barX, y + 3, barW, Math.max(8, rowH - 12));

    const pct = minRough > 0 ? ((s.rough - minRough) / minRough) * 100 : 0;
    const suffix = pct < 0.5 ? 'purest' : `+${pct.toFixed(0)}%`;
    ctx.fillStyle = barCol;
    ctx.font = '600 9.5px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.fillText(`${s.rough.toFixed(3)} (${suffix})`, W - 20, y + rowH * 0.42);

    state.hitTargets.push({
      type: 'temp_bar',
      x: 14,
      y: y - 2,
      w: W - 28,
      h: rowH - 2,
      tempId: s.id,
    });
  });
}

// ---------------------------------------------------------------------------
// Main Render & Zero-Idle-CPU Loop Management
// ---------------------------------------------------------------------------
function render() {
  const rect = canvas.parentElement.getBoundingClientRect();
  const W = rect.width;
  const H = rect.height;
  ctx.clearRect(0, 0, W, H);

  if (state.view === 'circle') drawCircleView(W, H);
  else if (state.view === 'tonnetz') drawTonnetzView(W, H);
  else drawBeatingView(W, H);
}

function shouldAnimate() {
  if (document.hidden) return false;
  return state.view === 'beating' && (state.soundingMidis.size > 0 || customVoices.length > 0 || state.playingPresetId !== null);
}

let lastTs = 0;
function tick(ts) {
  if (!shouldAnimate()) {
    state.animFrame = null;
    return;
  }
  const dt = lastTs ? Math.min(0.05, (ts - lastTs) / 1000) : 0.016;
  lastTs = ts;
  state.phaseTime += dt;
  render();
  state.animFrame = requestAnimationFrame(tick);
}

function ensureLoopState() {
  if (shouldAnimate() && !state.animFrame) {
    lastTs = 0;
    state.animFrame = requestAnimationFrame(tick);
  } else if (!shouldAnimate() && state.animFrame) {
    cancelAnimationFrame(state.animFrame);
    state.animFrame = null;
  }
}

// ---------------------------------------------------------------------------
// Canvas Hit-Testing (Point in Triangle / Circle / Rect)
// ---------------------------------------------------------------------------
function pointInTriangle(px, py, a, b, c) {
  const s = (a.x - c.x) * (py - c.y) - (a.y - c.y) * (px - c.x);
  const t = (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.y);
  if ((s < 0) !== (t < 0) && s !== 0 && t !== 0) return false;
  const d = (c.x - b.x) * (py - b.y) - (c.y - b.y) * (px - b.y);
  return d === 0 || (d < 0) === (s + t <= 0);
}

canvas.addEventListener('click', (e) => {
  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;

  for (let i = state.hitTargets.length - 1; i >= 0; i--) {
    const h = state.hitTargets[i];
    if (h.type === 'circle_node') {
      if (Math.hypot(x - h.x, y - h.y) <= h.r) {
        const root = 60 + h.pc;
        playChordMidis([root, root + 4, root + 7], h.label, true);
        return;
      }
    } else if (h.type === 'rect_triad') {
      if (x >= h.x && x <= h.x + h.w && y >= h.y && y <= h.y + h.h) {
        const root = 60 + h.pc;
        playChordMidis([root, root + 4, root + 7], h.label, true);
        return;
      }
    } else if (h.type === 'tonnetz_triad') {
      if (pointInTriangle(x, y, h.pts[0], h.pts[1], h.pts[2])) {
        playChordMidis(h.midis, h.label, true);
        return;
      }
    } else if (h.type === 'temp_bar') {
      if (x >= h.x && x <= h.x + h.w && y >= h.y && y <= h.y + h.h) {
        setTemperament(h.tempId, true);
        return;
      }
    }
  }
});

// ---------------------------------------------------------------------------
// Wire Up Controls & Computer Keyboard
// ---------------------------------------------------------------------------
document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.view = btn.dataset.view;
    document.querySelectorAll('.tab-btn').forEach((b) => {
      const act = b === btn;
      b.classList.toggle('active', act);
      b.setAttribute('aria-selected', String(act));
    });
    document.getElementById('spiral-toggle-row').style.display = state.view === 'circle' ? 'block' : 'none';
    ensureLoopState();
    render();
  });
});

document.querySelectorAll('.timbre-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.timbre = btn.dataset.timbre;
    document.querySelectorAll('.timbre-btn').forEach((b) => b.classList.toggle('active', b === btn));
    // Re-trigger held chord with new timbre if sounding
    if (state.soundingMidis.size > 0 && !state.playingPresetId) {
      playChordMidis([...state.activeMidis], state.activeLabel, state.holdChord);
    }
  });
});

document.getElementById('btn-sustain').addEventListener('click', (e) => {
  state.holdChord = !state.holdChord;
  e.currentTarget.classList.toggle('active', state.holdChord);
  e.currentTarget.textContent = state.holdChord ? '🔒 Hold Chord' : '🔓 Pluck Only';
});

document.getElementById('btn-stop').addEventListener('click', () => stopAllAudio(true));

document.getElementById('chk-spiral').addEventListener('change', (e) => {
  state.showSpiral = e.target.checked;
  render();
});

document.querySelectorAll('.qc-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    if (state.playingPresetId) {
      clearTimeout(state.sequencerTimer);
      state.sequencerTimer = null;
      state.playingPresetId = null;
      updatePresetButtons();
    }
    const midis = btn.dataset.chord.split(',').map(Number);
    playChordMidis(midis, btn.textContent.trim(), true);
  });
});

const KEY_TO_MIDI = {
  a: 60, w: 61, s: 62, e: 63, d: 64, f: 65, t: 66,
  g: 67, y: 68, h: 69, u: 70, j: 71, k: 72,
};

window.addEventListener('keydown', (e) => {
  if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === 'Escape') {
    stopAllAudio(true);
    return;
  }
  const midi = KEY_TO_MIDI[e.key.toLowerCase()];
  if (midi !== undefined) {
    toggleKeyMidi(midi);
  }
});

document.addEventListener('visibilitychange', () => {
  if (document.hidden && state.playingPresetId) {
    stopAllAudio(false);
  }
  ensureLoopState();
});

window.addEventListener('resize', resizeCanvas);

// Boot
buildTemperamentGrid();
buildPresetList();
buildKeyboard();
updateTemperamentUI();
updateChordStatus();
updateTelemetry();
resizeCanvas();
