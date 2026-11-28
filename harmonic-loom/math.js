// Exact mathematical engine for Harmonic Loom:
// - Pendulum Wave phase & physical length kinematics
// - Kuramoto m-fold symmetry order parameters R_m(t)
// - Bjorklund's exact Euclidean rhythm algorithm E(k, n)
// - Just Intonation, Natural Harmonic Series, and 12-TET pitch systems
// - Curated musical/geometric presets

export const TWO_PI = Math.PI * 2;
export const GRAVITY = 9.80665;

export function gcd(a, b) {
  let x = Math.abs(Math.round(a));
  let y = Math.abs(Math.round(b));
  while (y !== 0) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x || 1;
}

export function lcm(a, b) {
  const x = Math.abs(Math.round(a));
  const y = Math.abs(Math.round(b));
  if (x === 0 || y === 0) return 0;
  return (x / gcd(x, y)) * y;
}

export function arrayLcm(values, cap = 1e9) {
  let acc = 1;
  for (const v of values) {
    const iv = Math.max(1, Math.round(v));
    const next = lcm(acc, iv);
    if (next > cap) return cap;
    acc = next;
  }
  return acc;
}

/**
 * Bjorklund's algorithm for maximally even Euclidean rhythm E(k, n).
 * Returns an array of length n containing k ones and (n - k) zeros,
 * rotated right by `rotation` steps (starting with a pulse at index 0 when rotation=0 and k>0).
 */
export function bjorklund(pulses, steps, rotation = 0) {
  const n = Math.max(1, Math.round(steps));
  const k = Math.max(0, Math.min(n, Math.round(pulses)));
  if (k === 0) return new Array(n).fill(0);
  if (k === n) return new Array(n).fill(1);

  let groups = [];
  for (let i = 0; i < k; i++) groups.push([1]);
  let remainder = [];
  for (let i = 0; i < n - k; i++) remainder.push([0]);

  while (remainder.length > 1) {
    const count = Math.min(groups.length, remainder.length);
    const nextGroups = [];
    for (let i = 0; i < count; i++) {
      nextGroups.push(groups[i].concat(remainder[i]));
    }
    const leftoverGroups = groups.slice(count);
    const leftoverRemainder = remainder.slice(count);
    groups = nextGroups;
    remainder = leftoverGroups.length > 0 ? leftoverGroups : leftoverRemainder;
    if (leftoverGroups.length > 0 && leftoverRemainder.length > 0) {
      // Unreachable because count === min(len(groups), len(remainder))
      break;
    }
  }

  const raw = groups.concat(remainder).flat();
  const rot = ((Math.round(rotation) % n) + n) % n;
  if (rot === 0) return raw;
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    out[(i + rot) % n] = raw[i];
  }
  return out;
}

/**
 * Compute voice cycle counts (oscillations per grand cycle T).
 * ratioMode:
 *  - 'arithmetic': baseCycles + k (classic Harvard pendulum wave)
 *  - 'harmonic':   k + 1 (pure harmonic overtone ratios 1:2:3:...:N)
 *  - 'prime':      first N primes or gentle odd/prime spacing for non-repeating polyrhythms
 */
const SMALL_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89];

export function voiceCycleCounts(count, baseCycles, ratioMode = 'arithmetic') {
  const arr = new Array(count);
  for (let i = 0; i < count; i++) {
    if (ratioMode === 'harmonic') {
      arr[i] = i + 1;
    } else if (ratioMode === 'prime') {
      arr[i] = SMALL_PRIMES[i % SMALL_PRIMES.length];
    } else {
      arr[i] = baseCycles + i;
    }
  }
  return arr;
}

/**
 * Compute exact physical and kinematic state of N voices at normalized cycle fraction u = t / T.
 * Phase phi_k(u) = 2*pi * cycles_k * u.
 * Displacement x_k = sin(phi_k) so at u=0 all pendulums start at x=0 moving right (cos=1)
 * OR cosine displacement cos(phi_k) so at u=0 all start at max right peak.
 * Using x_k = cos(phi_k) makes unison visually crisp at u=0 (all aligned at peak)
 * and crossings at phi_k = pi/2, 3pi/2; OR using orbital angle theta_k = phi_k makes
 * u=0 align all beads at 12 o'clock (exact strike line!) and u=1/2 split into 12 & 6 o'clock!
 *
 * Even better:
 * - Orbital angle theta_k = phi_k (mod 2*pi), strike at theta_k = 0 (12 o'clock)
 * - Pendulum horizontal x_k = sin(phi_k), strike at x_k = 0 with cos(phi_k) > 0 (or both crossings).
 * Both unify at u = 0!
 */
export function computeVoiceStates(u, count, baseCycles, cycleSeconds, ratioMode = 'arithmetic') {
  const counts = voiceCycleCounts(count, baseCycles, ratioMode);
  const states = new Array(count);
  for (let i = 0; i < count; i++) {
    const cycles = counts[i];
    const freqHz = cycles / cycleSeconds;
    const rawTurns = cycles * u;
    const phase = TWO_PI * rawTurns;
    const wrappedPhase = ((phase % TWO_PI) + TWO_PI) % TWO_PI;
    const x = Math.sin(phase);
    const vx = Math.cos(phase);
    // Physical simple pendulum length L = g / (2*pi*f)^2
    const omega = TWO_PI * freqHz;
    const lengthMeters = GRAVITY / (omega * omega);
    states[i] = {
      index: i,
      cycles,
      freqHz,
      lengthMeters,
      rawTurns,
      phase,
      wrappedPhase,
      x,
      vx,
    };
  }
  return states;
}

/**
 * Detect how many strike crossings occurred in interval (prevTurns, currTurns].
 * If triggerMode === 'cycle', triggers once per full cycle (at integer turns: 1, 2, 3, ... — 12 o'clock / rightward center crossing).
 * If triggerMode === 'half', triggers twice per full cycle (at every 0.5 turn — both center crossings).
 */
export function countCrossings(prevTurns, currTurns, triggerMode = 'cycle') {
  const mult = triggerMode === 'half' ? 2 : 1;
  const a = prevTurns * mult;
  const b = currTurns * mult;
  if (b <= a) return 0;
  // Use small epsilon to avoid floating point boundary jitter right on exact integers
  const eps = 1e-12;
  return Math.max(0, Math.floor(b + eps) - Math.floor(a + eps));
}

/**
 * Kuramoto m-fold order parameter R_m = | (1/N) * sum_{k=0}^{N-1} exp(i * m * phi_k) |
 * For an arithmetic pendulum wave with phi_k = 2*pi*(M0 + k)*u:
 *   - u = 0       => R_1 = 1 (Unison)
 *   - u = 1/2     => R_2 = 1 (2 opposing braids)
 *   - u = 1/3,2/3 => R_3 = 1 (3 intertwined helices)
 *   - u = 1/4,3/4 => R_4 = 1 (4 braids)
 */
export function kuramotoOrder(phases, m = 1) {
  const n = phases.length;
  if (n === 0) return 0;
  let sumCos = 0;
  let sumSin = 0;
  for (let i = 0; i < n; i++) {
    const angle = m * phases[i];
    sumCos += Math.cos(angle);
    sumSin += Math.sin(angle);
  }
  return Math.hypot(sumCos / n, sumSin / n);
}

/**
 * Human-readable symmetry label for the current normalized cycle fraction u in [0, 1).
 */
export function describeSymmetry(u, ratioMode = 'arithmetic') {
  if (ratioMode !== 'arithmetic') {
    if (ratioMode === 'harmonic') {
      const nearest = Math.min(u, 1 - u);
      if (nearest < 0.015) return 'Grand Overtone Convergence';
      if (Math.abs(u - 0.5) < 0.015) return 'Half-Cycle Parity Split';
      if (Math.abs(u - 1 / 3) < 0.015 || Math.abs(u - 2 / 3) < 0.015) return 'Triadic Harmonic Lock';
      return 'Overtone Phase Bloom';
    }
    return 'Aperiodic Prime Weave';
  }
  const landmarks = [
    { frac: 0, label: 'Unison Alignment (1 Wave)' },
    { frac: 1, label: 'Unison Alignment (1 Wave)' },
    { frac: 1 / 2, label: 'Dual Anti-Phase Braids (1/2)' },
    { frac: 1 / 3, label: 'Triple Helix (1/3)' },
    { frac: 2 / 3, label: 'Triple Helix (2/3)' },
    { frac: 1 / 4, label: 'Quadruple Braid (1/4)' },
    { frac: 3 / 4, label: 'Quadruple Braid (3/4)' },
    { frac: 1 / 5, label: '5-Strand Ribbon (1/5)' },
    { frac: 2 / 5, label: '5-Strand Ribbon (2/5)' },
    { frac: 3 / 5, label: '5-Strand Ribbon (3/5)' },
    { frac: 4 / 5, label: '5-Strand Ribbon (4/5)' },
    { frac: 1 / 6, label: '6-Fold Lattice (1/6)' },
    { frac: 5 / 6, label: '6-Fold Lattice (5/6)' },
  ];
  for (const lm of landmarks) {
    if (Math.abs(u - lm.frac) < 0.014) return lm.label;
  }
  return 'Interference Drift';
}

// ============================================================
// Musical Scales & Tuning Systems (Just Intonation vs 12-TET)
// ============================================================

export const SCALES = {
  just_pentatonic: {
    name: 'Just Pentatonic (Warm)',
    ratios: [1 / 1, 9 / 8, 5 / 4, 3 / 2, 5 / 3],
    semitones: [0, 2, 4, 7, 9],
    noteNames: ['C', 'D', 'E', 'G', 'A'],
  },
  lydian_dream: {
    name: 'Lydian Dream (Luminous)',
    ratios: [1 / 1, 9 / 8, 5 / 4, 45 / 32, 3 / 2, 27 / 16, 15 / 8],
    semitones: [0, 2, 4, 6, 7, 9, 11],
    noteNames: ['C', 'D', 'E', 'F♯', 'G', 'A', 'B'],
  },
  minor_pentatonic: {
    name: 'Minor Pentatonic (Deep)',
    ratios: [1 / 1, 6 / 5, 4 / 3, 3 / 2, 9 / 5],
    semitones: [0, 3, 5, 7, 10],
    noteNames: ['C', 'E♭', 'F', 'G', 'B♭'],
  },
  harmonic_series: {
    name: 'Natural Harmonic Series',
    ratios: null, // Computed directly as (index + 1) * baseHz
    semitones: null,
    noteNames: null,
  },
};

export function scaleFrequency(index, scaleId = 'lydian_dream', rootHz = 130.81278265, tuning = 'just') {
  if (scaleId === 'harmonic_series') {
    const harmonicNum = index + 1;
    const exactHz = rootHz * harmonicNum;
    if (tuning === 'tet12') {
      const semi = Math.round(12 * Math.log2(harmonicNum));
      return rootHz * Math.pow(2, semi / 12);
    }
    return exactHz;
  }

  const scale = SCALES[scaleId] || SCALES.lydian_dream;
  const len = scale.ratios.length;
  const octave = Math.floor(index / len);
  const degree = ((index % len) + len) % len;

  if (tuning === 'tet12') {
    const semi = octave * 12 + scale.semitones[degree];
    return rootHz * Math.pow(2, semi / 12);
  }
  return rootHz * Math.pow(2, octave) * scale.ratios[degree];
}

export function scaleNoteLabel(index, scaleId = 'lydian_dream', baseOctave = 3) {
  if (scaleId === 'harmonic_series') {
    return `H${index + 1}`;
  }
  const scale = SCALES[scaleId] || SCALES.lydian_dream;
  const len = scale.noteNames.length;
  const octave = baseOctave + Math.floor(index / len);
  const degree = ((index % len) + len) % len;
  return `${scale.noteNames[degree]}${octave}`;
}

export function centsBetween(freqA, freqB) {
  return 1200 * Math.log2(freqA / freqB);
}

/**
 * Luminous spectrum color for voice i of N (warm amber -> cyan -> violet -> coral).
 */
export function voiceColor(index, total, alpha = 1) {
  const t = total <= 1 ? 0 : index / (total - 1);
  // Smooth curated studio palette stops (no harsh neon)
  const stops = [
    [244, 197, 92],  // warm gold
    [255, 138, 101], // coral amber
    [224, 118, 178], // rose orchid
    [154, 134, 255], // luminous amethyst
    [82, 209, 220],  // studio cyan
    [110, 231, 183], // mint aurora
  ];
  const scaled = t * (stops.length - 1);
  const lo = Math.floor(scaled);
  const hi = Math.min(stops.length - 1, lo + 1);
  const f = scaled - lo;
  const r = Math.round(stops[lo][0] + (stops[hi][0] - stops[lo][0]) * f);
  const g = Math.round(stops[lo][1] + (stops[hi][1] - stops[lo][1]) * f);
  const b = Math.round(stops[lo][2] + (stops[hi][2] - stops[lo][2]) * f);
  return alpha >= 1 ? `rgb(${r}, ${g}, ${b})` : `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

// ============================================================
// Curated Presets
// ============================================================

export const PRESETS = [
  {
    id: 'harvard-wave',
    name: 'Harvard Pendulum Wave',
    badge: 'Classic Physics',
    blurb: '15 uncoupled pendulums tuned to 15..29 cycles per minute. Watch unison dissolve into dual, triple, and quad helices — then magically snap back.',
    mode: 'pendulum',
    count: 15,
    baseCycles: 15,
    cycleSeconds: 60,
    ratioMode: 'arithmetic',
    triggerMode: 'cycle',
    scaleId: 'lydian_dream',
    tuning: 'just',
    timbre: 'kalimba',
    rootHz: 130.81278265, // C3
    bpm: 112,
    euclideanRings: [
      { name: 'Low Pulse', pulses: 3, steps: 8, rotation: 0, noteIdx: 0 },
      { name: 'Mid Bell', pulses: 5, steps: 8, rotation: 0, noteIdx: 2 },
      { name: 'Clave', pulses: 5, steps: 16, rotation: 0, noteIdx: 4 },
      { name: 'Ripple', pulses: 7, steps: 12, rotation: 0, noteIdx: 7 },
      { name: 'Shimmer', pulses: 9, steps: 16, rotation: 0, noteIdx: 9 },
    ],
  },
  {
    id: 'celestial-orrery',
    name: 'Celestial Polyrhythm Orrery',
    badge: 'Orbital Loom',
    blurb: '12 concentric orbital voices crossing the golden 12-o’clock strike line. Simultaneous crossings weave luminous consonance chords across the rings.',
    mode: 'orbital',
    count: 12,
    baseCycles: 12,
    cycleSeconds: 48,
    ratioMode: 'arithmetic',
    triggerMode: 'cycle',
    scaleId: 'just_pentatonic',
    tuning: 'just',
    timbre: 'harp',
    rootHz: 146.83238396, // D3
    bpm: 116,
    euclideanRings: [
      { name: 'Bass', pulses: 3, steps: 8, rotation: 0, noteIdx: 0 },
      { name: 'Fifth', pulses: 5, steps: 12, rotation: 0, noteIdx: 3 },
      { name: 'Octave', pulses: 5, steps: 8, rotation: 0, noteIdx: 5 },
      { name: 'Upper', pulses: 7, steps: 16, rotation: 0, noteIdx: 7 },
      { name: 'Crown', pulses: 11, steps: 16, rotation: 0, noteIdx: 9 },
    ],
  },
  {
    id: 'overtone-spiral',
    name: 'Natural Overtone Spiral',
    badge: 'Pure Harmonics',
    blurb: 'Exact 1 : 2 : 3 : … : 10 integer frequency ratios paired with the natural harmonic overtone series. Pure acoustics made visible.',
    mode: 'orbital',
    count: 10,
    baseCycles: 1,
    cycleSeconds: 18,
    ratioMode: 'harmonic',
    triggerMode: 'cycle',
    scaleId: 'harmonic_series',
    tuning: 'just',
    timbre: 'glass',
    rootHz: 98.0, // G2
    bpm: 120,
    euclideanRings: [
      { name: 'H1', pulses: 1, steps: 8, rotation: 0, noteIdx: 0 },
      { name: 'H2', pulses: 2, steps: 8, rotation: 0, noteIdx: 1 },
      { name: 'H3', pulses: 3, steps: 8, rotation: 0, noteIdx: 2 },
      { name: 'H5', pulses: 5, steps: 12, rotation: 0, noteIdx: 4 },
      { name: 'H7', pulses: 7, steps: 16, rotation: 0, noteIdx: 6 },
    ],
  },
  {
    id: 'afro-cuban-loom',
    name: 'Afro-Cuban Euclidean Wheel',
    badge: 'Bjorklund Geometry',
    blurb: 'Five classic maximally-even Euclidean rhythms — Tresillo E(3,8), Cinquillo E(5,8), Bossa E(5,16), West African Bell E(7,12), and Shimmer E(9,16). Click any vertex to edit live!',
    mode: 'euclidean',
    count: 12,
    baseCycles: 12,
    cycleSeconds: 48,
    ratioMode: 'arithmetic',
    triggerMode: 'cycle',
    scaleId: 'minor_pentatonic',
    tuning: 'just',
    timbre: 'kalimba',
    rootHz: 130.81278265,
    bpm: 118,
    euclideanRings: [
      { name: 'Tresillo E(3,8)', pulses: 3, steps: 8, rotation: 0, noteIdx: 0 },
      { name: 'Cinquillo E(5,8)', pulses: 5, steps: 8, rotation: 0, noteIdx: 3 },
      { name: 'Bossa E(5,16)', pulses: 5, steps: 16, rotation: 0, noteIdx: 5 },
      { name: 'Bell E(7,12)', pulses: 7, steps: 12, rotation: 0, noteIdx: 7 },
      { name: 'Shimmer E(9,16)', pulses: 9, steps: 16, rotation: 1, noteIdx: 9 },
    ],
  },
  {
    id: 'reich-phase',
    name: 'Minimalist Phase Loom',
    badge: 'Steve Reich Drift',
    blurb: '12 tightly-spaced voices (24..35 cycles) drifting slowly out of phase like Steve Reich’s phasing marimbas, creating emergent phantom melodies.',
    mode: 'pendulum',
    count: 12,
    baseCycles: 24,
    cycleSeconds: 72,
    ratioMode: 'arithmetic',
    triggerMode: 'cycle',
    scaleId: 'just_pentatonic',
    tuning: 'just',
    timbre: 'kalimba',
    rootHz: 164.81377846, // E3
    bpm: 124,
    euclideanRings: [
      { name: 'A', pulses: 5, steps: 12, rotation: 0, noteIdx: 0 },
      { name: 'B', pulses: 5, steps: 12, rotation: 2, noteIdx: 2 },
      { name: 'C', pulses: 7, steps: 12, rotation: 0, noteIdx: 4 },
      { name: 'D', pulses: 7, steps: 12, rotation: 3, noteIdx: 6 },
      { name: 'E', pulses: 5, steps: 11, rotation: 0, noteIdx: 8 },
    ],
  },
  {
    id: 'temple-bells',
    name: 'Prime-Cycle Temple Bells',
    badge: 'Non-Repeating',
    blurb: 'Five coprime Euclidean cycles — E(3,7), E(4,9), E(5,11), E(5,12), E(7,13) — whose grand alignment takes 36,036 beats to repeat.',
    mode: 'euclidean',
    count: 10,
    baseCycles: 10,
    cycleSeconds: 50,
    ratioMode: 'prime',
    triggerMode: 'cycle',
    scaleId: 'lydian_dream',
    tuning: 'just',
    timbre: 'glass',
    rootHz: 146.83238396,
    bpm: 108,
    euclideanRings: [
      { name: 'E(3,7)', pulses: 3, steps: 7, rotation: 0, noteIdx: 0 },
      { name: 'E(4,9)', pulses: 4, steps: 9, rotation: 0, noteIdx: 2 },
      { name: 'E(5,11)', pulses: 5, steps: 11, rotation: 0, noteIdx: 4 },
      { name: 'E(5,12)', pulses: 5, steps: 12, rotation: 0, noteIdx: 6 },
      { name: 'E(7,13)', pulses: 7, steps: 13, rotation: 0, noteIdx: 8 },
    ],
  },
];
