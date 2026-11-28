import {
  TAU,
  TROPICAL_YEAR_DAYS,
  DEFAULT_PIN_OFFSET_MM,
  DEFAULT_PIN_RADIUS_MM,
  MOON_ECCENTRICITY,
  OMEGA,
  GEARS,
  ZODIAC_SIGNS,
  EGYPTIAN_MONTHS,
  CORINTHIAN_MONTHS,
  GAMES_SECTORS,
  EXELIGMOS_SECTORS,
  SAROS_GLYPHS,
  mod,
  pinAndSlot,
  keplerAnomaly,
  comparePinSlotVsKepler,
  computeState,
  jumpToEclipse,
} from './engine.mjs';

// ── State ─────────────────────────────────────────────────────────────────────
const SPEED_PRESETS = [
  { daysPerSec: 1,   label: '1 d/s' },
  { daysPerSec: 5,   label: '5 d/s' },
  { daysPerSec: 15,  label: '15 d/s' },
  { daysPerSec: 60,  label: '2 mo/s' },
  { daysPerSec: 180, label: '6 mo/s' },
  { daysPerSec: 365.24219, label: '1 yr/s' },
];

const app = {
  view: 'front',          // 'front' | 'back' | 'xray'
  years: 0.0,             // t = 0 → May 205 BCE
  running: false,
  direction: 1,
  speedIdx: 2,
  ringMode: '365',        // '365' | '354'
  showPlanets: true,
  showGhostGear: true,
  pinOffsetMm: DEFAULT_PIN_OFFSET_MM,
  audioEnabled: false,
  crankAngle: 0,
  lastTickPhase: 0,
  animTargetYears: null,  // smooth glide for presets
  lastFrameMs: 0,
  rafId: null,
  idleTimer: null,
};

// ── DOM References ────────────────────────────────────────────────────────────
const canvas = document.getElementById('mechanism-canvas');
const ctx = canvas.getContext('2d');
const crankCanvas = document.getElementById('crank-canvas');
const cctx = crankCanvas.getContext('2d');

const els = {
  date: document.getElementById('readout-date'),
  day: document.getElementById('readout-day'),
  eclBanner: document.getElementById('eclipse-banner'),
  eclText: document.getElementById('eclipse-banner-text'),
  btnPlay: document.getElementById('btn-play'),
  btnRev: document.getElementById('btn-rev'),
  btnFwd: document.getElementById('btn-fwd'),
  btnAudio: document.getElementById('btn-audio'),
  speedSlider: document.getElementById('speed-slider'),
  speedLabel: document.getElementById('speed-label'),
  offsetSlider: document.getElementById('offset-slider'),
  offsetLabel: document.getElementById('offset-label'),
  readoutE: document.getElementById('readout-e'),
  readoutRms: document.getElementById('readout-rms'),
  ringNote: document.getElementById('ring-note'),
  chkPlanets: document.getElementById('chk-planets'),
  chkGhost: document.getElementById('chk-ghost-gear'),
  telSun: document.getElementById('tel-sun'),
  telMoon: document.getElementById('tel-moon'),
  telAnom: document.getElementById('tel-anom'),
  telPhase: document.getElementById('tel-phase'),
  telCal: document.getElementById('tel-cal'),
  telMetonic: document.getElementById('tel-metonic'),
  telSaros: document.getElementById('tel-saros'),
  telGames: document.getElementById('tel-games'),
};

// ── Subtle Web Audio Bronze Gear Clicks ───────────────────────────────────────
let audioCtx = null;
function playBronzeTick(intensity = 0.25) {
  if (!app.audioEnabled) return;
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === 'suspended') audioCtx.resume();
    const now = audioCtx.currentTime;
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    const filter = audioCtx.createBiquadFilter();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(1450 + Math.random() * 240, now);
    osc.frequency.exponentialRampToValueAtTime(380, now + 0.018);
    filter.type = 'bandpass';
    filter.frequency.setValueAtTime(1900, now);
    filter.Q.value = 3.2;
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.045 * intensity, now + 0.002);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.022);
    osc.connect(filter).connect(gain).connect(audioCtx.destination);
    osc.start(now);
    osc.stop(now + 0.025);
  } catch { /* audio optional */ }
}

function checkGearTicks(newYears) {
  const toothCount = Math.floor(newYears * 365.24219 * 0.6); // subtle click rate
  if (toothCount !== app.lastTickPhase) {
    app.lastTickPhase = toothCount;
    playBronzeTick(0.6);
  }
}

// ── HiDPI Canvas Sizing ───────────────────────────────────────────────────────
function resizeCanvases() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  if (rect.width > 0 && rect.height > 0) {
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  const crect = crankCanvas.getBoundingClientRect();
  if (crect.width > 0) {
    crankCanvas.width = Math.round(crect.width * dpr);
    crankCanvas.height = Math.round(crect.height * dpr);
    cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
}

// ── Drawing Helpers (Triangular Bronze Gears & Patina) ────────────────────────
function drawTriangularGear(g, cx, cy, outerR, teeth, rotAngle, opts = {}) {
  const {
    fill = 'rgba(182, 136, 72, 0.25)',
    stroke = 'rgba(220, 178, 108, 0.8)',
    spokes = 4,
    hubR = outerR * 0.22,
    toothDepth = Math.max(3, Math.min(8, (TAU * outerR) / Math.max(teeth, 12) * 0.65)),
    lineWidth = 1.2,
    solid = false,
  } = opts;

  const rootR = outerR - toothDepth;
  const drawTeeth = Math.min(teeth, 110); // crisp visual density while preserving exact angle

  g.save();
  g.translate(cx, cy);
  g.rotate(rotAngle);

  // Authentic 60° equilateral triangular tooth profile!
  g.beginPath();
  for (let i = 0; i < drawTeeth; i++) {
    const a0 = (i / drawTeeth) * TAU;
    const aTip = ((i + 0.5) / drawTeeth) * TAU;
    const a1 = ((i + 1) / drawTeeth) * TAU;
    if (i === 0) g.moveTo(rootR * Math.cos(a0), rootR * Math.sin(a0));
    g.lineTo(outerR * Math.cos(aTip), outerR * Math.sin(aTip));
    g.lineTo(rootR * Math.cos(a1), rootR * Math.sin(a1));
  }
  g.closePath();

  if (solid) {
    g.fillStyle = fill;
    g.fill();
    g.strokeStyle = stroke;
    g.lineWidth = lineWidth;
    g.stroke();
  } else {
    // Rim & spokes cutout
    g.fillStyle = fill;
    g.fill();
    g.strokeStyle = stroke;
    g.lineWidth = lineWidth;
    g.stroke();

    const innerRim = rootR * 0.80;
    if (spokes > 0 && innerRim > hubR + 4) {
      g.save();
      g.globalCompositeOperation = 'destination-out';
      // Punch windows between spokes? Avoid erasing background — instead draw dark bronze cutouts!
      g.restore();

      const spokeHalf = Math.min(0.14, 0.45 / spokes);
      for (let s = 0; s < spokes; s++) {
        const aStart = (s / spokes) * TAU + spokeHalf;
        const aEnd = ((s + 1) / spokes) * TAU - spokeHalf;
        if (aEnd > aStart) {
          g.beginPath();
          g.arc(0, 0, innerRim, aStart, aEnd);
          g.arc(0, 0, hubR + 3, aEnd, aStart, true);
          g.closePath();
          g.fillStyle = 'rgba(14, 11, 8, 0.72)';
          g.fill();
          g.strokeStyle = 'rgba(207, 161, 90, 0.35)';
          g.lineWidth = 0.9;
          g.stroke();
        }
      }
    }
  }

  // Center hub
  g.beginPath();
  g.arc(0, 0, hubR, 0, TAU);
  g.fillStyle = '#241c13';
  g.fill();
  g.strokeStyle = stroke;
  g.lineWidth = 1.2;
  g.stroke();

  g.restore();
}

function drawBronzePlateBackground(g, w, h) {
  const grad = g.createRadialGradient(w * 0.5, h * 0.48, 20, w * 0.5, h * 0.5, Math.max(w, h) * 0.65);
  grad.addColorStop(0, '#221a12');
  grad.addColorStop(0.55, '#15100b');
  grad.addColorStop(1, '#0b0907');
  g.fillStyle = grad;
  g.fillRect(0, 0, w, h);

  // Subtle museum frame corners
  g.strokeStyle = 'rgba(207, 161, 90, 0.16)';
  g.lineWidth = 1;
  g.strokeRect(12, 12, w - 24, h - 24);
}

// ── VIEW 1: FRONT FACE (Cosmos & Calendar Ring) ───────────────────────────────
function renderFrontView(g, w, h, st) {
  const cx = w * 0.5;
  const cy = h * 0.505;
  const R = Math.min(w, h) * 0.43;

  // Outer Corinthian Bronze Bezel
  const bezelGrad = g.createRadialGradient(cx - R * 0.25, cy - R * 0.25, R * 0.2, cx, cy, R * 1.07);
  bezelGrad.addColorStop(0, '#5a4427');
  bezelGrad.addColorStop(0.75, '#332515');
  bezelGrad.addColorStop(1, '#1a130b');
  g.beginPath();
  g.arc(cx, cy, R * 1.06, 0, TAU);
  g.fillStyle = bezelGrad;
  g.fill();
  g.strokeStyle = 'rgba(236, 199, 132, 0.45)';
  g.lineWidth = 1.8;
  g.stroke();

  // 1) Outer Removable Calendar Ring (365d Egyptian vs 354d Woan-Bayley 2024 Lunar)
  const rCalOut = R * 1.01;
  const rCalIn = R * 0.855;
  g.beginPath();
  g.arc(cx, cy, rCalOut, 0, TAU);
  g.arc(cx, cy, rCalIn, 0, TAU, true);
  g.fillStyle = app.ringMode === '354' ? '#1e2722' : '#261d13';
  g.fill();
  g.strokeStyle = app.ringMode === '354' ? 'rgba(84, 178, 150, 0.65)' : 'rgba(207, 161, 90, 0.65)';
  g.lineWidth = 1.4;
  g.stroke();

  if (app.ringMode === '365') {
    // 365-day Egyptian Solar Calendar Ring
    let dayAcc = 0;
    for (const m of EGYPTIAN_MONTHS) {
      const a0 = -Math.PI / 2 + (dayAcc / 365) * TAU;
      const aMid = -Math.PI / 2 + ((dayAcc + m.days * 0.5) / 365) * TAU;
      // Month boundary tick
      g.beginPath();
      g.moveTo(cx + rCalIn * Math.cos(a0), cy + rCalIn * Math.sin(a0));
      g.lineTo(cx + rCalOut * Math.cos(a0), cy + rCalOut * Math.sin(a0));
      g.strokeStyle = 'rgba(236, 199, 132, 0.55)';
      g.lineWidth = 1.1;
      g.stroke();

      // Label
      g.save();
      g.translate(cx + (rCalIn + rCalOut) * 0.5 * Math.cos(aMid), cy + (rCalIn + rCalOut) * 0.5 * Math.sin(aMid));
      g.rotate(aMid + Math.PI / 2);
      g.fillStyle = m.days === 5 ? '#ecc784' : '#d7be92';
      g.font = `600 ${Math.max(8, R * 0.036)}px Georgia, serif`;
      g.textAlign = 'center';
      g.textBaseline = 'middle';
      g.fillText(m.days === 5 ? 'ΕΠΑΓ' : m.greek, 0, 0);
      g.restore();

      // Fine 5-day ticks
      for (let d = 5; d < m.days; d += 5) {
        const ad = -Math.PI / 2 + ((dayAcc + d) / 365) * TAU;
        g.beginPath();
        g.moveTo(cx + rCalIn * Math.cos(ad), cy + rCalIn * Math.sin(ad));
        g.lineTo(cx + (rCalIn + 5) * Math.cos(ad), cy + (rCalIn + 5) * Math.sin(ad));
        g.strokeStyle = 'rgba(207, 161, 90, 0.35)';
        g.lineWidth = 0.7;
        g.stroke();
      }
      dayAcc += m.days;
    }
  } else {
    // 354-day Lunar Calendar Ring (Woan & Bayley 2024, LIGO-MCMC hole count!)
    const rHole = (rCalIn + rCalOut) * 0.52;
    for (let i = 0; i < 354; i++) {
      const a = -Math.PI / 2 + (i / 354) * TAU;
      const isMonth = i % 30 === 0 || (i > 0 && i % 59 === 29);
      const hx = cx + rHole * Math.cos(a);
      const hy = cy + rHole * Math.sin(a);
      g.beginPath();
      g.arc(hx, hy, isMonth ? 2.1 : 1.05, 0, TAU);
      g.fillStyle = (i + 1 === st.lunarRingHole)
        ? '#8ff7d7'
        : (isMonth ? 'rgba(84, 178, 150, 0.9)' : 'rgba(84, 178, 150, 0.38)');
      g.fill();
    }
    // 12 Lunar synodic sectors (29/30d alternating = 354d)
    for (let m = 0; m < 12; m++) {
      const dayStart = Math.round(m * 29.5);
      const a0 = -Math.PI / 2 + (dayStart / 354) * TAU;
      const aMid = -Math.PI / 2 + ((dayStart + 14.75) / 354) * TAU;
      g.beginPath();
      g.moveTo(cx + rCalIn * Math.cos(a0), cy + rCalIn * Math.sin(a0));
      g.lineTo(cx + (rCalIn + 10) * Math.cos(a0), cy + (rCalIn + 10) * Math.sin(a0));
      g.strokeStyle = 'rgba(84, 178, 150, 0.7)';
      g.lineWidth = 1.1;
      g.stroke();

      g.save();
      g.translate(cx + (rCalIn + (rCalOut - rCalIn) * 0.27) * Math.cos(aMid), cy + (rCalIn + (rCalOut - rCalIn) * 0.27) * Math.sin(aMid));
      g.rotate(aMid + Math.PI / 2);
      g.fillStyle = '#9be0ca';
      g.font = `600 ${Math.max(7.5, R * 0.032)}px monospace`;
      g.textAlign = 'center';
      g.textBaseline = 'middle';
      g.fillText(`M${m + 1}`, 0, 0);
      g.restore();
    }
  }

  // 2) Greek Zodiac Ring (360°)
  const rZodOut = rCalIn - 3;
  const rZodIn = R * 0.69;
  g.beginPath();
  g.arc(cx, cy, rZodOut, 0, TAU);
  g.arc(cx, cy, rZodIn, 0, TAU, true);
  g.fillStyle = '#1b150e';
  g.fill();
  g.strokeStyle = 'rgba(207, 161, 90, 0.6)';
  g.lineWidth = 1.3;
  g.stroke();

  // 360 degree ticks + 12 Greek Zodiac signs
  for (let deg = 0; deg < 360; deg += 2) {
    const a = -Math.PI / 2 + (deg / 360) * TAU;
    const isMajor = deg % 30 === 0;
    const isTen = deg % 10 === 0;
    const len = isMajor ? (rZodOut - rZodIn) : (isTen ? 9 : 4);
    g.beginPath();
    g.moveTo(cx + rZodIn * Math.cos(a), cy + rZodIn * Math.sin(a));
    g.lineTo(cx + (rZodIn + len) * Math.cos(a), cy + (rZodIn + len) * Math.sin(a));
    g.strokeStyle = isMajor ? 'rgba(236, 199, 132, 0.7)' : 'rgba(207, 161, 90, 0.28)';
    g.lineWidth = isMajor ? 1.3 : 0.7;
    g.stroke();
  }

  for (let s = 0; s < 12; s++) {
    const aMid = -Math.PI / 2 + ((s + 0.5) / 12) * TAU;
    const sign = ZODIAC_SIGNS[s];
    g.save();
    g.translate(cx + (rZodIn + rZodOut) * 0.52 * Math.cos(aMid), cy + (rZodIn + rZodOut) * 0.52 * Math.sin(aMid));
    g.rotate(aMid + Math.PI / 2);
    g.fillStyle = '#e7cf9e';
    g.font = `600 ${Math.max(8, R * 0.036)}px Georgia, serif`;
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.fillText(sign.greek, 0, 0);
    g.restore();
  }

  // 3) Inner Cosmos Basin
  const basinGrad = g.createRadialGradient(cx, cy, 10, cx, cy, rZodIn);
  basinGrad.addColorStop(0, '#18130d');
  basinGrad.addColorStop(1, '#0e0b08');
  g.beginPath();
  g.arc(cx, cy, rZodIn, 0, TAU);
  g.fillStyle = basinGrad;
  g.fill();

  // Optional Ghost of Main 4-Spoked Drive Wheel b1 (224 teeth)
  if (app.showGhostGear) {
    drawTriangularGear(g, cx, cy, rZodIn * 0.90, 72, st.sunLon, {
      fill: 'rgba(176, 132, 68, 0.11)',
      stroke: 'rgba(207, 161, 90, 0.25)',
      spokes: 4,
      hubR: R * 0.12,
      lineWidth: 1,
    });
  }

  // 4) Optional Freeth 2021 Reconstructed Classical Planets (nested bronze rings + beads)
  if (app.showPlanets) {
    const radii = [0.29, 0.38, 0.52, 0.60, 0.67].map(f => rZodIn * f);
    st.planets.forEach((p, idx) => {
      const pr = radii[idx];
      // Track ring
      g.beginPath();
      g.arc(cx, cy, pr, 0, TAU);
      g.strokeStyle = 'rgba(207, 161, 90, 0.16)';
      g.lineWidth = 1;
      g.stroke();

      const a = -Math.PI / 2 + p.lon;
      const px = cx + pr * Math.cos(a);
      const py = cy + pr * Math.sin(a);

      // Subtle guide spoke
      g.beginPath();
      g.moveTo(cx + pr * 0.25 * Math.cos(a), cy + pr * 0.25 * Math.sin(a));
      g.lineTo(px, py);
      g.strokeStyle = 'rgba(207, 161, 90, 0.22)';
      g.lineWidth = 0.9;
      g.stroke();

      // Retrograde halo if moving backward!
      if (p.retrograde) {
        g.beginPath();
        g.arc(px, py, 9.5, 0, TAU);
        g.strokeStyle = 'rgba(217, 107, 74, 0.85)';
        g.lineWidth = 1.4;
        g.setLineDash([2.5, 2.5]);
        g.stroke();
        g.setLineDash([]);
      }

      // Planet bead
      g.beginPath();
      g.arc(px, py, 5.2, 0, TAU);
      g.fillStyle = p.color;
      g.fill();
      g.strokeStyle = '#140f0a';
      g.lineWidth = 1.2;
      g.stroke();

      // Short label
      g.fillStyle = p.retrograde ? '#ff9d7e' : 'rgba(240, 228, 206, 0.82)';
      g.font = '600 9.5px monospace';
      g.textAlign = 'left';
      g.textBaseline = 'middle';
      g.fillText(p.name.slice(0, 3).toUpperCase() + (p.retrograde ? ' ℞' : ''), px + 8, py);
    });
  }

  // 5) Ghost Mean Moon Needle + Anomaly Arc (visualizes the k1/k2 pin-and-slot offset!)
  const aMeanMoon = -Math.PI / 2 + st.meanMoonLon;
  const aTrueMoon = -Math.PI / 2 + st.trueMoonLon;
  const rMoonTip = rZodIn * 0.96;

  if (app.showGhostGear && Math.abs(st.pinSlot.delta) > 0.002) {
    // Shaded wedge between Mean Moon and True Anomalous Moon
    g.beginPath();
    g.moveTo(cx, cy);
    const anticlockwise = st.pinSlot.delta < 0;
    g.arc(cx, cy, rMoonTip * 0.92, aMeanMoon, aTrueMoon, anticlockwise);
    g.closePath();
    g.fillStyle = st.pinSlot.speedRatio > 1 ? 'rgba(84, 178, 150, 0.16)' : 'rgba(207, 161, 90, 0.14)';
    g.fill();

    // Dashed Mean Moon needle
    g.beginPath();
    g.moveTo(cx, cy);
    g.lineTo(cx + rMoonTip * Math.cos(aMeanMoon), cy + rMoonTip * Math.sin(aMeanMoon));
    g.strokeStyle = 'rgba(240, 228, 206, 0.35)';
    g.lineWidth = 1.2;
    g.setLineDash([4, 4]);
    g.stroke();
    g.setLineDash([]);
  }

  // 6) Golden Mean Sun Pointer (reaches out to the Calendar Ring!)
  const aSun = -Math.PI / 2 + st.sunLon;
  g.save();
  g.translate(cx, cy);
  g.rotate(aSun);
  // Pointer blade
  g.beginPath();
  g.moveTo(-18, -3.5);
  g.lineTo(rCalIn + 14, -1.2);
  g.lineTo(rCalIn + 22, 0);
  g.lineTo(rCalIn + 14, 1.2);
  g.lineTo(-18, 3.5);
  g.closePath();
  const sunGrad = g.createLinearGradient(0, -4, rCalIn, 4);
  sunGrad.addColorStop(0, '#a87b35');
  sunGrad.addColorStop(0.5, '#f2cf7e');
  sunGrad.addColorStop(1, '#fff0c2');
  g.fillStyle = sunGrad;
  g.fill();
  g.strokeStyle = '#3c2a12';
  g.lineWidth = 0.9;
  g.stroke();

  // Golden Sun medallion
  const rSunMed = rZodIn * 0.45;
  g.beginPath();
  g.arc(rSunMed, 0, 10.5, 0, TAU);
  const orbGrad = g.createRadialGradient(rSunMed - 3, -3, 1, rSunMed, 0, 11);
  orbGrad.addColorStop(0, '#fff7d6');
  orbGrad.addColorStop(0.6, '#eab653');
  orbGrad.addColorStop(1, '#9e6b20');
  g.fillStyle = orbGrad;
  g.fill();
  g.strokeStyle = '#fff0c2';
  g.lineWidth = 1;
  g.stroke();
  g.restore();

  // 7) Anomalous Lunar Pointer + Half-Silver / Half-Obsidian Rotating Moon Phase Ball (r)!
  g.save();
  g.translate(cx, cy);
  g.rotate(aTrueMoon);

  // Silver-bronze lunar arm
  g.beginPath();
  g.moveTo(-14, -3);
  g.lineTo(rZodOut - 4, -1.1);
  g.lineTo(rZodOut + 4, 0);
  g.lineTo(rZodOut - 4, 1.1);
  g.lineTo(-14, 3);
  g.closePath();
  g.fillStyle = '#c8d6d0';
  g.fill();
  g.strokeStyle = '#1c2421';
  g.lineWidth = 0.9;
  g.stroke();

  // Rotating Half-Painted Moon Phase Ball mounted at r = 0.78 * rZodIn
  const rBall = rZodIn * 0.77;
  const ballRad = 12;
  g.save();
  g.translate(rBall, 0);
  // Outer bronze bezel around ball
  g.beginPath();
  g.arc(0, 0, ballRad + 2.5, 0, TAU);
  g.fillStyle = '#3d2e1b';
  g.fill();
  g.strokeStyle = '#cfa15a';
  g.lineWidth = 1.2;
  g.stroke();

  // Clip to moon sphere
  g.beginPath();
  g.arc(0, 0, ballRad, 0, TAU);
  g.clip();
  // Dark half (obsidian)
  g.fillStyle = '#14171a';
  g.fillRect(-ballRad, -ballRad, ballRad * 2, ballRad * 2);

  // Illuminated half computed from exact synodic phaseAngle (0=New, pi=Full)
  const p = st.phaseAngle;
  const cosP = Math.cos(p); // +1 New, 0 Quarter, -1 Full
  const waxing = p <= Math.PI;
  const rx = Math.abs(cosP) * ballRad;
  if (st.illumination > 0.992) {
    g.fillStyle = '#eef4f0';
    g.beginPath();
    g.arc(0, 0, ballRad, 0, TAU);
    g.fill();
  } else if (st.illumination > 0.008) {
    // 1) Draw lit half-disk (right for waxing, left for waning)
    g.fillStyle = '#eef4f0';
    g.beginPath();
    if (waxing) g.arc(0, 0, ballRad, -Math.PI / 2, Math.PI / 2, false);
    else g.arc(0, 0, ballRad, Math.PI / 2, -Math.PI / 2, false);
    g.closePath();
    g.fill();
    // 2) Overlay terminator ellipse: lit if gibbous (cosP < 0), dark if crescent (cosP > 0)
    g.fillStyle = cosP < 0 ? '#eef4f0' : '#14171a';
    g.beginPath();
    g.ellipse(0, 0, rx, ballRad, 0, 0, TAU);
    g.fill();
  }
  g.restore(); // end ball clip

  g.restore(); // end moon arm

  // Central Earth / Coaxial Boss
  g.beginPath();
  g.arc(cx, cy, 13, 0, TAU);
  const hubGrad = g.createRadialGradient(cx - 4, cy - 4, 2, cx, cy, 14);
  hubGrad.addColorStop(0, '#f0d295');
  hubGrad.addColorStop(0.7, '#8d6630');
  hubGrad.addColorStop(1, '#3a2811');
  g.fillStyle = hubGrad;
  g.fill();
  g.strokeStyle = '#f5dfb0';
  g.lineWidth = 1.2;
  g.stroke();

  // Corner Archaeological Legend
  g.fillStyle = 'rgba(240, 228, 206, 0.72)';
  g.font = '600 11px monospace';
  g.textAlign = 'left';
  g.fillText(
    app.ringMode === '354'
      ? 'OUTER RING: 354-HOLE LUNAR (WOAN & BAYLEY 2024)'
      : 'OUTER RING: 365-DAY EGYPTIAN SOLAR',
    22, 28
  );
  g.fillStyle = st.pinSlot.speedRatio >= 1 ? '#54b296' : '#cfa15a';
  g.fillText(
    `MOON SPEED: ${st.pinSlot.speedRatio.toFixed(3)}× (${st.pinSlot.speedRatio >= 1 ? 'NEAR PERIGEE · FAST' : 'NEAR APOGEE · SLOW'})`,
    22, h - 22
  );
  g.textAlign = 'right';
  g.fillStyle = 'rgba(166, 151, 126, 0.85)';
  g.fillText(
    app.showPlanets ? 'PLANETS: FREETH 2021 RECONSTRUCTION (℞ = RETROGRADE)' : 'SURVIVING CT-SCANNED SUN & MOON ONLY',
    w - 22, h - 22
  );
}

// ── VIEW 2: BACK FACE (Metonic 5-Turn & Saros 4-Turn Eclipse Spirals) ─────────
function drawSpiralDial(g, cx, cy, rInner, rOuter, turns, totalCells, currentPos, opts) {
  const { title, subtitle, accent, cellLabels, glyphsMap, showQuadrants } = opts;

  // Outer engraved rim
  g.beginPath();
  g.arc(cx, cy, rOuter + 10, 0, TAU);
  g.fillStyle = '#18130d';
  g.fill();
  g.strokeStyle = 'rgba(207, 161, 90, 0.5)';
  g.lineWidth = 1.6;
  g.stroke();

  // Spiral track curve (Archimedean r(u) from rInner to rOuter as u goes 0..turns)
  const rAt = (u) => rInner + (u / turns) * (rOuter - rInner);
  const trackSteps = turns * 120;

  // Draw groove walls (turns + 1 nested spiral boundary curves)
  g.beginPath();
  for (let i = 0; i <= trackSteps; i++) {
    const u = (i / trackSteps) * turns;
    const a = -Math.PI / 2 + u * TAU;
    const r = rAt(u);
    const x = cx + r * Math.cos(a);
    const y = cy + r * Math.sin(a);
    if (i === 0) g.moveTo(x, y);
    else g.lineTo(x, y);
  }
  g.strokeStyle = 'rgba(207, 161, 90, 0.45)';
  g.lineWidth = 1.2;
  g.stroke();

  // Outer spiral closure ring
  g.beginPath();
  g.arc(cx, cy, rOuter, 0, TAU);
  g.strokeStyle = 'rgba(207, 161, 90, 0.35)';
  g.lineWidth = 1;
  g.stroke();

  // Full Moon Cycle Quadrants (for Saros: 239 - 223 = 16 quadrants = 4 per turn!)
  if (showQuadrants) {
    for (let q = 0; q < 4; q++) {
      const a = -Math.PI / 2 + (q / 4) * TAU;
      g.beginPath();
      g.moveTo(cx + rInner * Math.cos(a), cy + rInner * Math.sin(a));
      g.lineTo(cx + rOuter * Math.cos(a), cy + rOuter * Math.sin(a));
      g.strokeStyle = 'rgba(84, 178, 150, 0.32)';
      g.lineWidth = 1.1;
      g.setLineDash([3, 3]);
      g.stroke();
      g.setLineDash([]);
    }
  }

  // Cell dividers + Eclipse glyphs
  const turnWidth = (rOuter - rInner) / turns;
  for (let c = 0; c < totalCells; c++) {
    const u0 = (c / totalCells) * turns;
    const uMid = ((c + 0.5) / totalCells) * turns;
    const a0 = -Math.PI / 2 + u0 * TAU;
    const aMid = -Math.PI / 2 + uMid * TAU;
    const r0 = rAt(u0);
    const rMid = rAt(uMid) + turnWidth * 0.5;

    // Cell radial tick
    g.beginPath();
    g.moveTo(cx + r0 * Math.cos(a0), cy + r0 * Math.sin(a0));
    g.lineTo(cx + Math.min(rOuter, r0 + turnWidth) * Math.cos(a0), cy + Math.min(rOuter, r0 + turnWidth) * Math.sin(a0));
    g.strokeStyle = 'rgba(207, 161, 90, 0.22)';
    g.lineWidth = 0.7;
    g.stroke();

    // If Saros eclipse glyph exists in cell (c+1)
    if (glyphsMap && glyphsMap.has(c + 1)) {
      const gl = glyphsMap.get(c + 1);
      const gx = cx + Math.min(rOuter - 5, rMid) * Math.cos(aMid);
      const gy = cy + Math.min(rOuter - 5, rMid) * Math.sin(aMid);
      const isActive = Math.floor(currentPos) + 1 === gl.month;

      g.beginPath();
      g.arc(gx, gy, isActive ? 7.2 : 4.2, 0, TAU);
      if (gl.hasLunar && gl.hasSolar) {
        g.fillStyle = isActive ? '#ffe694' : 'rgba(236, 175, 92, 0.85)';
      } else if (gl.hasSolar) {
        g.fillStyle = isActive ? '#fff2b2' : 'rgba(236, 199, 132, 0.72)';
      } else {
        g.fillStyle = isActive ? '#ff9d7e' : 'rgba(217, 107, 74, 0.72)';
      }
      g.fill();
      if (isActive) {
        g.strokeStyle = '#ffffff';
        g.lineWidth = 1.6;
        g.stroke();
      }
    }

    // Metonic outer rim Corinthian month markers (12 per year around outer turn)
    if (cellLabels && c >= totalCells - 47 && c % 4 === 0) {
      const lbl = cellLabels[c];
      if (lbl) {
        const lx = cx + (rOuter + 2) * Math.cos(aMid);
        const ly = cy + (rOuter + 2) * Math.sin(aMid);
        g.save();
        g.translate(lx, ly);
        g.rotate(aMid + Math.PI / 2);
        g.fillStyle = 'rgba(231, 207, 158, 0.65)';
        g.font = '600 7.5px Georgia, serif';
        g.textAlign = 'center';
        g.fillText(lbl.greek.slice(0, 5), 0, -4);
        g.restore();
      }
    }
  }

  // Current pointer arm + sliding radial stylus riding the spiral track!
  const uNow = (currentPos / totalCells) * turns;
  const aNow = -Math.PI / 2 + uNow * TAU;
  const rStylus = Math.min(rOuter - 2, rAt(uNow) + turnWidth * 0.5);

  g.save();
  g.translate(cx, cy);
  g.rotate(aNow);
  // Slotted bronze pointer arm
  g.beginPath();
  g.moveTo(-12, -3);
  g.lineTo(rOuter + 2, -1.5);
  g.lineTo(rOuter + 2, 1.5);
  g.lineTo(-12, 3);
  g.closePath();
  g.fillStyle = 'rgba(207, 161, 90, 0.78)';
  g.fill();
  g.strokeStyle = '#2d2010';
  g.lineWidth = 0.8;
  g.stroke();

  // Sliding radial stylus pin sitting directly in the active turn groove!
  g.beginPath();
  g.arc(rStylus, 0, 5.5, 0, TAU);
  g.fillStyle = accent;
  g.fill();
  g.strokeStyle = '#140f0a';
  g.lineWidth = 1.5;
  g.stroke();
  g.restore();

  // Center spindle
  g.beginPath();
  g.arc(cx, cy, 8, 0, TAU);
  g.fillStyle = '#cfa15a';
  g.fill();
  g.strokeStyle = '#261b0e';
  g.lineWidth = 1.2;
  g.stroke();

  // Titles beside dial
  g.fillStyle = '#ecc784';
  g.font = '600 12.5px Georgia, serif';
  g.textAlign = 'center';
  g.fillText(title, cx, cy - rOuter - 22);
  g.fillStyle = '#a6977e';
  g.font = '500 10.5px monospace';
  g.fillText(subtitle, cx, cy + rOuter + 24);
}

function drawSubDial(g, cx, cy, r, sectors, activeIdx, ptrAngle, title, subLabel, isCCW = false) {
  g.beginPath();
  g.arc(cx, cy, r, 0, TAU);
  g.fillStyle = '#19140e';
  g.fill();
  g.strokeStyle = isCCW ? 'rgba(84, 178, 150, 0.75)' : 'rgba(207, 161, 90, 0.6)';
  g.lineWidth = 1.5;
  g.stroke();

  const n = sectors.length;
  for (let i = 0; i < n; i++) {
    // Games dial runs CCW from top; Exeligmos/Callippic run CW
    const a0 = -Math.PI / 2 + (isCCW ? -1 : 1) * (i / n) * TAU;
    const a1 = -Math.PI / 2 + (isCCW ? -1 : 1) * ((i + 1) / n) * TAU;
    const aMid = (a0 + a1) * 0.5;

    if (i === activeIdx) {
      g.beginPath();
      g.moveTo(cx, cy);
      g.arc(cx, cy, r - 2, a0, a1, isCCW);
      g.closePath();
      g.fillStyle = isCCW ? 'rgba(84, 178, 150, 0.18)' : 'rgba(207, 161, 90, 0.18)';
      g.fill();
    }

    g.beginPath();
    g.moveTo(cx, cy);
    g.lineTo(cx + r * Math.cos(a0), cy + r * Math.sin(a0));
    g.strokeStyle = 'rgba(207, 161, 90, 0.35)';
    g.lineWidth = 1;
    g.stroke();

    const lx = cx + r * 0.58 * Math.cos(aMid);
    const ly = cy + r * 0.58 * Math.sin(aMid);
    g.fillStyle = i === activeIdx ? '#fff1cf' : '#c9b48e';
    g.font = '600 9.5px Georgia, serif';
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.fillText(sectors[i].short, lx, ly);
    if (sectors[i].sub) {
      g.fillStyle = i === activeIdx ? '#8ff7d7' : '#8d7f68';
      g.font = '500 8px monospace';
      g.fillText(sectors[i].sub, lx, ly + 11);
    }
  }

  // Pointer needle
  const pa = -Math.PI / 2 + ptrAngle;
  g.beginPath();
  g.moveTo(cx - 8 * Math.cos(pa), cy - 8 * Math.sin(pa));
  g.lineTo(cx + (r - 6) * Math.cos(pa), cy + (r - 6) * Math.sin(pa));
  g.strokeStyle = isCCW ? '#8ff7d7' : '#ecc784';
  g.lineWidth = 2.4;
  g.stroke();

  g.beginPath();
  g.arc(cx, cy, 4.5, 0, TAU);
  g.fillStyle = '#cfa15a';
  g.fill();

  g.fillStyle = '#ecc784';
  g.font = '600 11px Georgia, serif';
  g.textAlign = 'center';
  g.fillText(title, cx, cy - r - 12);
  g.fillStyle = isCCW ? '#54b296' : '#a6977e';
  g.font = '500 9.5px monospace';
  g.fillText(subLabel, cx, cy + r + 14);
}

const sarosGlyphMap = new Map(SAROS_GLYPHS.map(g => [g.month, g]));

function renderBackView(g, w, h, st) {
  const dialR = Math.min(w * 0.20, h * 0.27);
  const leftX = w * 0.265;
  const rightX = w * 0.735;
  const topY = h * 0.39;

  // Upper/Left: 5-Turn Metonic Spiral (235 synodic months = 19 yr)
  drawSpiralDial(g, leftX, topY, dialR * 0.34, dialR, 5, 235, st.metonic.pos, {
    title: 'ΜΕΤΩΝΙΚΟΣ · METONIC SPIRAL (5 TURNS)',
    subtitle: `Month ${st.metonic.monthIdx + 1}/235 · Yr ${st.metonic.info.year}/19 · ${st.metonic.info.greek}`,
    accent: '#54b296',
    cellLabels: null,
    glyphsMap: null,
    showQuadrants: false,
  });

  // Right: 4-Turn Saros Eclipse Spiral (223 synodic months = 18.03 yr)
  drawSpiralDial(g, rightX, topY, dialR * 0.34, dialR, 4, 223, st.saros.pos, {
    title: 'ΣΑΡΟΣ · SAROS ECLIPSE SPIRAL (4 TURNS)',
    subtitle: `Month ${st.saros.month}/223 · 51 Glyphs (38 Σ · 28 Η)`,
    accent: st.saros.activeGlyph ? '#ffe68c' : '#d96b4a',
    cellLabels: null,
    glyphsMap: sarosGlyphMap,
    showQuadrants: true,
  });

  // Lower Row: 3 Authentic Subsidiary Dials (Callippic 76y, Olympiad Games 4y CCW, Exeligmos 54y)
  const subY = h * 0.84;
  const subR = Math.min(w * 0.072, h * 0.102);

  drawSubDial(
    g, w * 0.20, subY, subR,
    [
      { short: 'I', sub: '1–19y' },
      { short: 'II', sub: '20–38y' },
      { short: 'III', sub: '39–57y' },
      { short: 'IV', sub: '58–76y' },
    ],
    st.callippic.quarter - 1,
    st.callippic.angle,
    'CALLIPPIC (q1)',
    `76-Yr · Quarter ${st.callippic.quarter}/4`
  );

  drawSubDial(
    g, w * 0.50, subY, subR,
    GAMES_SECTORS.map(s => ({ short: s.code, sub: s.games[1].slice(0, 5) })),
    st.games.sectorIdx,
    st.games.angleCCW,
    'GAMES / OLYMPIAD (o1)',
    `↺ ONLY CCW DIAL · ${st.games.info.english}`,
    true
  );

  drawSubDial(
    g, w * 0.80, subY, subR,
    EXELIGMOS_SECTORS.map(s => ({ short: s.greek, sub: `+${s.hours}h` })),
    st.exeligmos.sectorIdx,
    st.exeligmos.angle,
    'EXELIGMOS (i1)',
    `54-Yr · ${st.exeligmos.info.label}`
  );

  // Legend at top
  g.fillStyle = 'rgba(217, 107, 74, 0.9)';
  g.beginPath(); g.arc(28, 26, 4.5, 0, TAU); g.fill();
  g.fillStyle = '#d7be92';
  g.font = '600 10.5px monospace';
  g.textAlign = 'left';
  g.textBaseline = 'middle';
  g.fillText('Σ Lunar (38)', 38, 26);

  g.fillStyle = 'rgba(236, 199, 132, 0.9)';
  g.beginPath(); g.arc(146, 26, 4.5, 0, TAU); g.fill();
  g.fillStyle = '#d7be92';
  g.fillText('Η Solar (28)', 156, 26);

  g.fillStyle = '#ffe694';
  g.beginPath(); g.arc(262, 26, 4.5, 0, TAU); g.fill();
  g.fillStyle = '#d7be92';
  g.fillText('Σ·Η Dual (15)', 272, 26);

  g.textAlign = 'right';
  g.fillStyle = 'rgba(84, 178, 150, 0.85)';
  g.fillText('DASHED QUADRANTS: 239 − 223 = 16 FULL MOON CYCLES', w - 22, 26);
}

// ── VIEW 3: X-RAY CUTAWAY (Pin-and-Slot Mechanics + Kepler Oscilloscope) ──────
function renderXrayView(g, w, h, st) {
  const bMm = app.pinOffsetMm;
  const rMm = DEFAULT_PIN_RADIUS_MM;
  const ps = st.pinSlot;

  // Layout: Left = Pin-and-Slot Mechanical Cutaway, Right = Equation of Center Scope, Bottom = Prime Gear Strip
  const topH = h * 0.66;
  const leftW = w * 0.50;

  // Divider lines
  g.strokeStyle = 'rgba(207, 161, 90, 0.2)';
  g.lineWidth = 1;
  g.beginPath();
  g.moveTo(leftW, 18); g.lineTo(leftW, topH);
  g.moveTo(18, topH); g.lineTo(w - 18, topH);
  g.stroke();

  // ── Left: Pin-and-Slot Cutaway on Rotating Carrier e3 (223 teeth!) ──
  const cx = leftW * 0.50;
  const cy = topH * 0.53;
  const scale = Math.min(leftW, topH) * 0.025; // pixels per mm (visually magnified ~12×!)
  const gearR = 11.8 * scale;
  const e3R = Math.min(leftW * 0.43, topH * 0.43);

  // Title
  g.fillStyle = '#ecc784';
  g.font = '600 12.5px Georgia, serif';
  g.textAlign = 'center';
  g.fillText('PIN-AND-SLOT LUNAR ANOMALY CUTAWAY (k1 / k2 ON e3)', cx, 32);

  // Outer Slowly Precessing 223-tooth Saros Carrier Wheel e3 (8.8826 yr)
  drawTriangularGear(g, cx, cy, e3R, 96, -st.e3Angle, {
    fill: 'rgba(84, 178, 150, 0.08)',
    stroke: 'rgba(84, 178, 150, 0.52)',
    spokes: 4,
    hubR: gearR * 1.12,
    toothDepth: 5.5,
  });

  // Carrier label
  g.fillStyle = '#54b296';
  g.font = '600 10px monospace';
  g.textAlign = 'left';
  g.fillText('e3 (223t carrier · 8.88 yr)', 24, 54);

  // Visual magnification of eccentricity offset b so even 1.1mm is unmistakable!
  const bVis = bMm * scale * 2.4;
  const rVis = rMm * scale;
  const c1x = cx + bVis * 0.5;
  const c1y = cy;
  const c2x = cx - bVis * 0.5;
  const c2y = cy;

  // Driving gear k1 (50 teeth, uniform rotation about C1)
  drawTriangularGear(g, c1x, c1y, gearR, 50, ps.alpha, {
    fill: 'rgba(207, 161, 90, 0.22)',
    stroke: 'rgba(236, 199, 132, 0.85)',
    spokes: 0,
    solid: true,
    hubR: 5,
    toothDepth: 4.5,
  });

  // Driven slotted gear k2 (50 teeth, eccentric rotation about C2, translucent cutaway!)
  const betaVis = Math.atan2(rVis * Math.sin(ps.alpha), rVis * Math.cos(ps.alpha) + bVis);
  drawTriangularGear(g, c2x, c2y, gearR, 50, betaVis, {
    fill: 'rgba(84, 178, 150, 0.14)',
    stroke: 'rgba(130, 232, 200, 0.85)',
    spokes: 0,
    solid: true,
    hubR: 5,
    toothDepth: 4.5,
  });

  // Draw Radial Slot machined into k2 (centered at C2, pointing along betaVis)
  g.save();
  g.translate(c2x, c2y);
  g.rotate(betaVis);
  const slotStart = 12;
  const slotEnd = gearR - 7;
  g.fillStyle = '#0c0a08';
  g.strokeStyle = '#8ff7d7';
  g.lineWidth = 1.6;
  g.beginPath();
  g.roundRect(slotStart, -5, slotEnd - slotStart, 10, 5);
  g.fill();
  g.stroke();
  g.restore();

  // Apogee / Perigee axis markers
  g.strokeStyle = 'rgba(255, 255, 255, 0.18)';
  g.setLineDash([3, 3]);
  g.beginPath();
  g.moveTo(cx - e3R - 6, cy);
  g.lineTo(cx + e3R + 6, cy);
  g.stroke();
  g.setLineDash([]);
  g.fillStyle = '#54b296';
  g.font = '600 9.5px monospace';
  g.textAlign = 'left';
  g.fillText('PERIGEE (FAST)', 22, cy - 10);
  g.fillStyle = '#cfa15a';
  g.textAlign = 'right';
  g.fillText('APOGEE (SLOW)', leftW - 14, cy - 10);

  // Pin P fixed on k1 at radius rVis!
  const px = c1x + rVis * Math.cos(ps.alpha);
  const py = c1y + rVis * Math.sin(ps.alpha);

  // Lever arm vector C2 → P
  g.beginPath();
  g.moveTo(c2x, c2y);
  g.lineTo(px, py);
  g.strokeStyle = '#8ff7d7';
  g.lineWidth = 2;
  g.stroke();

  // Driving radius vector C1 → P
  g.beginPath();
  g.moveTo(c1x, c1y);
  g.lineTo(px, py);
  g.strokeStyle = '#ecc784';
  g.lineWidth = 1.6;
  g.stroke();

  // Centers C1 (gold) and C2 (teal)
  g.beginPath(); g.arc(c1x, c1y, 4, 0, TAU); g.fillStyle = '#ecc784'; g.fill();
  g.beginPath(); g.arc(c2x, c2y, 4, 0, TAU); g.fillStyle = '#54b296'; g.fill();

  // Golden Bronze Pin P
  g.beginPath();
  g.arc(px, py, 6.2, 0, TAU);
  g.fillStyle = '#fff0b8';
  g.fill();
  g.strokeStyle = '#6e4612';
  g.lineWidth = 2;
  g.stroke();

  // Live mechanical readout below cutaway
  g.textAlign = 'center';
  g.fillStyle = '#f0e4ce';
  g.font = '600 10.5px monospace';
  g.fillText(
    `b = ${bMm.toFixed(2)} mm · Lever ρ = ${ps.rho.toFixed(2)} mm · dβ/dα = ${ps.speedRatio.toFixed(3)}×`,
    cx, topH - 14
  );

  // ── Right: Equation of Center Oscilloscope (Bronze Pin-in-Slot vs Kepler) ──
  const sx = leftW + 46;
  const sy = 64;
  const sw = w - leftW - 72;
  const sh = topH - 118;

  g.fillStyle = '#ecc784';
  g.font = '600 12.5px Georgia, serif';
  g.textAlign = 'center';
  g.fillText('EQUATION OF CENTER: BRONZE PIN-IN-SLOT vs KEPLER', sx + sw * 0.5, 32);

  // Oscilloscope frame
  g.fillStyle = '#100d0a';
  g.fillRect(sx, sy, sw, sh);
  g.strokeStyle = 'rgba(207, 161, 90, 0.35)';
  g.lineWidth = 1;
  g.strokeRect(sx, sy, sw, sh);

  const maxDegPlot = Math.max(8, Math.ceil((bMm / rMm) * 62) + 2);
  const yMid = sy + sh * 0.5;
  const yForDeg = (d) => yMid - (d / maxDegPlot) * (sh * 0.44);

  // Grid lines
  g.strokeStyle = 'rgba(207, 161, 90, 0.14)';
  g.beginPath();
  g.moveTo(sx, yMid); g.lineTo(sx + sw, yMid);
  for (const frac of [0.25, 0.5, 0.75]) {
    g.moveTo(sx + sw * frac, sy); g.lineTo(sx + sw * frac, sy + sh);
  }
  g.stroke();

  // Y axis labels
  g.fillStyle = '#a6977e';
  g.font = '500 9.5px monospace';
  g.textAlign = 'right';
  g.fillText(`+${maxDegPlot}°`, sx - 6, yForDeg(maxDegPlot) + 3);
  g.fillText('0°', sx - 6, yMid + 3);
  g.fillText(`-${maxDegPlot}°`, sx - 6, yForDeg(-maxDegPlot) + 3);

  // X axis labels
  g.textAlign = 'center';
  g.fillText('0° Apogee', sx + 22, sy + sh + 14);
  g.fillText('180° Perigee', sx + sw * 0.5, sy + sh + 14);
  g.fillText('360°', sx + sw - 12, sy + sh + 14);

  // Curve 1: True Keplerian Moon (teal)
  g.beginPath();
  for (let i = 0; i <= 180; i++) {
    const a = (i / 180) * TAU;
    const deg = keplerAnomaly(a, MOON_ECCENTRICITY).delta * (180 / Math.PI);
    const x = sx + (i / 180) * sw;
    const y = yForDeg(deg);
    if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
  }
  g.strokeStyle = '#54b296';
  g.lineWidth = 2.2;
  g.stroke();

  // Curve 2: Antikythera Bronze Pin-and-Slot (gold)
  g.beginPath();
  for (let i = 0; i <= 180; i++) {
    const a = (i / 180) * TAU;
    const deg = pinAndSlot(a, bMm, rMm).delta * (180 / Math.PI);
    const x = sx + (i / 180) * sw;
    const y = yForDeg(deg);
    if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
  }
  g.strokeStyle = '#ecc784';
  g.lineWidth = 2.2;
  g.stroke();

  // Live marker at current alpha!
  const alphaNorm = mod(ps.alpha, TAU) / TAU;
  const mx = sx + alphaNorm * sw;
  const myBronze = yForDeg(ps.delta * (180 / Math.PI));
  const myKepler = yForDeg(st.kepler.delta * (180 / Math.PI));

  g.strokeStyle = 'rgba(255, 240, 194, 0.35)';
  g.setLineDash([3, 3]);
  g.beginPath(); g.moveTo(mx, sy); g.lineTo(mx, sy + sh); g.stroke();
  g.setLineDash([]);

  g.beginPath(); g.arc(mx, myKepler, 4.5, 0, TAU); g.fillStyle = '#54b296'; g.fill();
  g.beginPath(); g.arc(mx, myBronze, 5.5, 0, TAU); g.fillStyle = '#fff0b8'; g.fill();
  g.strokeStyle = '#8a5d1c'; g.lineWidth = 1.5; g.stroke();

  // Scope Legend & Exact Formula
  const cmp = comparePinSlotVsKepler(bMm, rMm, MOON_ECCENTRICITY, 180);
  g.textAlign = 'left';
  g.font = '600 10.5px monospace';
  g.fillStyle = '#ecc784';
  g.fillText(`━ Bronze Pin-in-Slot (±${cmp.maxBronzeDeg.toFixed(2)}°)`, sx + 8, sy + 16);
  g.fillStyle = '#54b296';
  g.fillText(`━ True Kepler Moon (±${cmp.maxKeplerDeg.toFixed(2)}°)`, sx + 8, sy + 32);
  g.fillStyle = '#a6977e';
  g.fillText(`tan(q) = e sin(α) / (1 + e cos α)   ·   RMS Δ = ${cmp.rmsDeg.toFixed(2)}°`, sx, topH - 14);

  // ── Bottom Strip: Live Spinning Prime-Factorized Surviving Gear Train ──
  const stripY = topH + 18;
  const stripH = h - topH - 28;
  g.fillStyle = '#ecc784';
  g.font = '600 11.5px Georgia, serif';
  g.textAlign = 'left';
  g.fillText('LIVE CT-SCANNED GEAR TRAIN · 254×223 − 235×239 = 9×53', 24, stripY + 12);

  g.textAlign = 'right';
  g.font = '600 10px monospace';
  g.fillStyle = '#54b296';
  g.fillText('■ SURVIVING CT BRONZE   ', w - 145, stripY + 12);
  g.fillStyle = '#cfa15a';
  g.fillText('■ RECONSTRUCTED', w - 24, stripY + 12);

  const featuredIds = ['b2', 'c1', 'd2', 'k1', 'k2', 'l2', 'm3', 'e3', 'e4', 'f1', 'g1', 'o1'];
  const featured = featuredIds.map(id => GEARS.find(x => x.id === id));
  const cellW = (w - 48) / featured.length;
  const gcy = stripY + stripH * 0.56;

  featured.forEach((gear, i) => {
    const gcx = 24 + cellW * (i + 0.5);
    const gr = Math.min(cellW * 0.38, stripH * 0.28);
    const isSurv = gear.status === 'surviving';
    const angle = st.yearsFromEpoch * gear.omega * TAU;
    drawTriangularGear(g, gcx, gcy, gr, Math.min(gear.teeth, 36), angle, {
      fill: isSurv ? 'rgba(84, 178, 150, 0.16)' : 'rgba(207, 161, 90, 0.16)',
      stroke: isSurv ? 'rgba(84, 178, 150, 0.85)' : 'rgba(236, 199, 132, 0.85)',
      spokes: gear.teeth >= 100 ? 4 : 0,
      solid: gear.teeth < 100,
      hubR: 3.5,
      toothDepth: 3.5,
      lineWidth: 1.1,
    });

    // Reference spoke line so rotation speed is immediately visible!
    g.beginPath();
    g.moveTo(gcx, gcy);
    g.lineTo(gcx + (gr - 4) * Math.cos(angle), gcy + (gr - 4) * Math.sin(angle));
    g.strokeStyle = isSurv ? '#b7f5e1' : '#fff0b8';
    g.lineWidth = 1.4;
    g.stroke();

    // Gear label & tooth count
    g.textAlign = 'center';
    g.fillStyle = '#f0e4ce';
    g.font = '700 10.5px monospace';
    g.fillText(`${gear.id}`, gcx, gcy + gr + 14);
    g.fillStyle = isSurv ? '#54b296' : '#ecc784';
    g.font = '600 9.5px monospace';
    g.fillText(`${gear.teeth}t`, gcx, gcy + gr + 26);
  });
}

// ── Render Interactive Brass Hand Crank ───────────────────────────────────────
function renderCrank() {
  const w = crankCanvas.getBoundingClientRect().width || 112;
  const h = crankCanvas.getBoundingClientRect().height || 112;
  const cx = w / 2, cy = h / 2, r = Math.min(w, h) * 0.42;

  cctx.clearRect(0, 0, w, h);

  // Outer recessed brass ring
  cctx.beginPath();
  cctx.arc(cx, cy, r + 4, 0, TAU);
  cctx.fillStyle = '#120e0a';
  cctx.fill();
  cctx.strokeStyle = '#5a4427';
  cctx.lineWidth = 1.6;
  cctx.stroke();

  // Knurled rim ticks
  for (let i = 0; i < 24; i++) {
    const a = (i / 24) * TAU + app.crankAngle;
    cctx.beginPath();
    cctx.moveTo(cx + (r - 4) * Math.cos(a), cy + (r - 4) * Math.sin(a));
    cctx.lineTo(cx + (r + 1) * Math.cos(a), cy + (r + 1) * Math.sin(a));
    cctx.strokeStyle = 'rgba(207, 161, 90, 0.45)';
    cctx.lineWidth = 1.2;
    cctx.stroke();
  }

  // Crank arm
  const hx = cx + (r * 0.72) * Math.cos(app.crankAngle);
  const hy = cy + (r * 0.72) * Math.sin(app.crankAngle);
  cctx.beginPath();
  cctx.moveTo(cx, cy);
  cctx.lineTo(hx, hy);
  cctx.strokeStyle = '#cfa15a';
  cctx.lineWidth = 6;
  cctx.lineCap = 'round';
  cctx.stroke();

  // Center axle
  cctx.beginPath();
  cctx.arc(cx, cy, 8, 0, TAU);
  cctx.fillStyle = '#3a2b18';
  cctx.fill();
  cctx.strokeStyle = '#ecc784';
  cctx.lineWidth = 1.4;
  cctx.stroke();

  // Turning knob handle
  const kGrad = cctx.createRadialGradient(hx - 3, hy - 3, 1, hx, hy, 10);
  kGrad.addColorStop(0, '#fff0c2');
  kGrad.addColorStop(0.6, '#cfa15a');
  kGrad.addColorStop(1, '#5a3d16');
  cctx.beginPath();
  cctx.arc(hx, hy, 9.5, 0, TAU);
  cctx.fillStyle = kGrad;
  cctx.fill();
  cctx.strokeStyle = '#24180a';
  cctx.lineWidth = 1.2;
  cctx.stroke();
}

// ── Master Render & DOM Telemetry Update ──────────────────────────────────────
function renderAll() {
  const rect = canvas.getBoundingClientRect();
  const w = rect.width || 900;
  const h = rect.height || 720;

  const st = computeState(app.years, { pinOffsetMm: app.pinOffsetMm });

  drawBronzePlateBackground(ctx, w, h);
  if (app.view === 'front') renderFrontView(ctx, w, h, st);
  else if (app.view === 'back') renderBackView(ctx, w, h, st);
  else renderXrayView(ctx, w, h, st);

  renderCrank();

  // Update Header & Telemetry
  els.date.textContent = st.bceLabel;
  els.day.textContent = `Day ${st.daysFromEpoch.toFixed(1)} (${st.yearsFromEpoch.toFixed(2)} yr)`;

  const ag = st.saros.activeGlyph;
  els.eclBanner.className = 'eclipse-banner';
  if (ag) {
    els.eclBanner.classList.add(ag.hasSolar ? 'active-solar' : 'active-lunar');
    const shortChar = ag.hasSolar ? (ag.nearPerigee ? 'Total Solar' : 'Annular Solar') : 'Lunar (ΣΕΛΗΝΗ)';
    els.eclText.textContent = `ECLIPSE · Saros M${ag.month} [${ag.glyph}] · ${ag.timeTag} · ${shortChar}`;
  } else {
    els.eclText.textContent = `Saros M${st.saros.month}/223 · Next: M${st.saros.nearestGlyph.month} [${st.saros.nearestGlyph.glyph}]`;
  }

  els.telSun.textContent = `${st.sunSign.symbol} ${st.sunSign.latin} ${st.sunSignDeg.toFixed(1)}°`;
  els.telMoon.textContent = `${st.moonSign.symbol} ${st.moonSign.latin} ${st.moonSignDeg.toFixed(1)}°`;
  const anomDeg = st.pinSlot.delta * (180 / Math.PI);
  els.telAnom.textContent = `${anomDeg >= 0 ? '+' : ''}${anomDeg.toFixed(2)}° (${st.pinSlot.speedRatio.toFixed(2)}×)`;

  const phaseName = st.illumination < 0.06 ? 'New'
    : st.illumination > 0.94 ? 'Full'
    : (st.phaseAngle < Math.PI ? 'Waxing' : 'Waning');
  els.telPhase.textContent = `${phaseName} (${Math.round(st.illumination * 100)}%)`;

  els.telCal.textContent = app.ringMode === '354'
    ? `Hole ${st.lunarRingHole}/354 (Lunar)`
    : `${st.egyptian.month.name} ${st.egyptian.dayInMonth} (d${st.egyptian.dayOfYear})`;

  els.telMetonic.textContent = `M${st.metonic.monthIdx + 1}/235 · ${st.metonic.info.name}`;
  els.telSaros.textContent = `M${st.saros.month}/223 · Turn ${Math.floor(st.saros.turn) + 1}/4`;
  els.telGames.textContent = `${st.games.info.code} ${st.games.info.games[1]} · +${st.exeligmos.info.hours}h`;
}

// ── Animation Loop (Zero Idle CPU!) ───────────────────────────────────────────
function ensureLoop() {
  if (app.rafId !== null) return;
  app.lastFrameMs = performance.now();
  app.rafId = requestAnimationFrame(tick);
}

function stopLoop() {
  if (app.rafId !== null) {
    cancelAnimationFrame(app.rafId);
    app.rafId = null;
  }
}

function tick(now) {
  const dt = Math.min((now - app.lastFrameMs) / 1000, 0.05);
  app.lastFrameMs = now;
  let needsMore = false;

  if (app.animTargetYears !== null) {
    const diff = app.animTargetYears - app.years;
    if (Math.abs(diff) < 1e-4) {
      app.years = app.animTargetYears;
      app.animTargetYears = null;
    } else {
      const step = diff * Math.min(1, dt * 7.5);
      app.years += step;
      app.crankAngle += step * 18;
      checkGearTicks(app.years);
      needsMore = true;
    }
  } else if (app.running) {
    const dps = SPEED_PRESETS[app.speedIdx].daysPerSec;
    const dYears = (dps * dt * app.direction) / TROPICAL_YEAR_DAYS;
    app.years += dYears;
    app.crankAngle += dYears * 24;
    checkGearTicks(app.years);
    needsMore = true;
  }

  renderAll();

  if (needsMore && !document.hidden) {
    app.rafId = requestAnimationFrame(tick);
  } else {
    app.rafId = null;
  }
}

function setRunning(flag) {
  app.running = flag;
  app.animTargetYears = null;
  els.btnPlay.textContent = flag ? '⏸ Pause' : '▶ Run';
  els.btnPlay.classList.toggle('running', flag);
  if (flag) ensureLoop();
  else renderAll();
}

// Pause automatically if tab is hidden (zero background CPU!)
document.addEventListener('visibilitychange', () => {
  if (document.hidden) stopLoop();
  else if (app.running || app.animTargetYears !== null) ensureLoop();
});

// ── Event Wiring ──────────────────────────────────────────────────────────────
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => {
      b.classList.toggle('active', b === btn);
      b.setAttribute('aria-selected', b === btn ? 'true' : 'false');
    });
    app.view = btn.dataset.view;
    renderAll();
  });
});

document.querySelectorAll('#ring-mode .seg-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#ring-mode .seg-btn').forEach(b => b.classList.toggle('active', b === btn));
    app.ringMode = btn.dataset.ring;
    els.ringNote.textContent = app.ringMode === '354'
      ? 'Woan & Bayley (2024, arXiv:2403.00040): LIGO-style MCMC on Fragment C holes → 354.08 ± 1.44 lunar holes (0.028 mm spacing).'
      : 'Classical Freeth/Wright reconstruction: 12 × 30d Egyptian months + 5 epagomenal days.';
    renderAll();
  });
});

els.btnPlay.addEventListener('click', () => setRunning(!app.running));
els.btnRev.addEventListener('click', () => { app.direction = -1; setRunning(true); });
els.btnFwd.addEventListener('click', () => { app.direction = 1; setRunning(true); });

document.getElementById('btn-next-ecl').addEventListener('click', () => {
  app.running = false;
  els.btnPlay.textContent = '▶ Run';
  els.btnPlay.classList.remove('running');
  app.animTargetYears = jumpToEclipse(app.years, 1);
  ensureLoop();
});

document.getElementById('btn-prev-ecl').addEventListener('click', () => {
  app.running = false;
  els.btnPlay.textContent = '▶ Run';
  els.btnPlay.classList.remove('running');
  app.animTargetYears = jumpToEclipse(app.years, -1);
  ensureLoop();
});

document.getElementById('btn-plus-mo').addEventListener('click', () => {
  app.animTargetYears = app.years + 1 / OMEGA.moonSyn;
  ensureLoop();
});
document.getElementById('btn-minus-mo').addEventListener('click', () => {
  app.animTargetYears = app.years - 1 / OMEGA.moonSyn;
  ensureLoop();
});

els.speedSlider.addEventListener('input', () => {
  app.speedIdx = Number(els.speedSlider.value);
  els.speedLabel.textContent = SPEED_PRESETS[app.speedIdx].label;
});

function updateOffsetMetrics() {
  const b = app.pinOffsetMm;
  els.offsetLabel.textContent = `${b.toFixed(2)} mm`;
  els.readoutE.textContent = (b / DEFAULT_PIN_RADIUS_MM).toFixed(4);
  const cmp = comparePinSlotVsKepler(b, DEFAULT_PIN_RADIUS_MM, MOON_ECCENTRICITY, 180);
  els.readoutRms.textContent = `${cmp.rmsDeg.toFixed(2)}°`;
}

els.offsetSlider.addEventListener('input', () => {
  app.pinOffsetMm = Number(els.offsetSlider.value);
  updateOffsetMetrics();
  renderAll();
});

els.chkPlanets.addEventListener('change', () => { app.showPlanets = els.chkPlanets.checked; renderAll(); });
els.chkGhost.addEventListener('change', () => { app.showGhostGear = els.chkGhost.checked; renderAll(); });

els.btnAudio.addEventListener('click', () => {
  app.audioEnabled = !app.audioEnabled;
  els.btnAudio.classList.toggle('on', app.audioEnabled);
  els.btnAudio.textContent = app.audioEnabled ? '🔊 Bronze Ticks On' : '🔇 Sound Off';
  if (app.audioEnabled) playBronzeTick(0.8);
});

// Historic Presets
document.querySelectorAll('.preset-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const p = btn.dataset.preset;
    setRunning(false);
    if (p === 'epoch205') {
      app.animTargetYears = 0.0;
      ensureLoop();
    } else if (p === 'nextEclipse') {
      document.querySelector('.tab-btn[data-view="back"]').click();
      app.animTargetYears = jumpToEclipse(app.years, 1);
      ensureLoop();
    } else if (p === 'perigeeSprint') {
      document.querySelector('.tab-btn[data-view="xray"]').click();
      // Align alpha to ~180° (Perigee)
      const anomCycle = Math.floor(app.years * OMEGA.moonAnom);
      app.animTargetYears = (anomCycle + 0.5) / OMEGA.moonAnom;
      ensureLoop();
    } else if (p === 'olympia') {
      document.querySelector('.tab-btn[data-view="back"]').click();
      const base4 = Math.floor(app.years / 4) * 4;
      app.animTargetYears = base4 + 0.25;
      ensureLoop();
    } else if (p === 'metonic19') {
      app.speedIdx = 5;
      els.speedSlider.value = '5';
      els.speedLabel.textContent = SPEED_PRESETS[5].label;
      app.animTargetYears = app.years + 19.0;
      ensureLoop();
    }
  });
});

// Interactive Circular Hand Crank Dragging
let crankDragging = false;
let prevDragAngle = 0;

function pointerAngle(ev) {
  const rect = crankCanvas.getBoundingClientRect();
  const cx = rect.left + rect.width / 2;
  const cy = rect.top + rect.height / 2;
  const clientX = ev.touches ? ev.touches[0].clientX : ev.clientX;
  const clientY = ev.touches ? ev.touches[0].clientY : ev.clientY;
  return Math.atan2(clientY - cy, clientX - cx);
}

crankCanvas.addEventListener('pointerdown', (ev) => {
  crankCanvas.setPointerCapture(ev.pointerId);
  crankDragging = true;
  setRunning(false);
  prevDragAngle = pointerAngle(ev);
});

crankCanvas.addEventListener('pointermove', (ev) => {
  if (!crankDragging) return;
  const a = pointerAngle(ev);
  let da = a - prevDragAngle;
  if (da > Math.PI) da -= TAU;
  if (da < -Math.PI) da += TAU;
  prevDragAngle = a;
  app.crankAngle += da;
  // 1 full hand crank turn ≈ 1 synodic month (~29.5 days) — tactile & responsive!
  app.years += (da / TAU) / OMEGA.moonSyn;
  checkGearTicks(app.years);
  renderAll();
});

crankCanvas.addEventListener('pointerup', () => { crankDragging = false; });
crankCanvas.addEventListener('pointercancel', () => { crankDragging = false; });

// Keyboard shortcut: Space toggles Run/Pause
window.addEventListener('keydown', (ev) => {
  if (ev.code === 'Space' && ev.target.tagName !== 'BUTTON' && ev.target.tagName !== 'INPUT') {
    ev.preventDefault();
    setRunning(!app.running);
  }
});

window.addEventListener('resize', () => { resizeCanvases(); renderAll(); });

// Boot
resizeCanvases();
updateOffsetMetrics();
renderAll();
