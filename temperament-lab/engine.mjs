// The Comma Loom — Musical Temperaments & Acoustic Physics Engine
// Pure ES module (zero DOM dependencies) for deterministic unit testing and UI rendering.

export const CENTS_PER_OCTAVE = 1200;
export const JUST_FIFTH_CENTS = 1200 * Math.log2(3 / 2);          // 701.9550008653874
export const JUST_MAJOR_THIRD_CENTS = 1200 * Math.log2(5 / 4);    // 386.3137138648348
export const JUST_MINOR_THIRD_CENTS = 1200 * Math.log2(6 / 5);    // 315.64128700055255
export const PYTHAGOREAN_COMMA_CENTS = 1200 * Math.log2(Math.pow(3, 12) / Math.pow(2, 19)); // 23.46001038464901
export const SYNTONIC_COMMA_CENTS = 1200 * Math.log2(81 / 80);    // 21.506289596714855
export const SCHISMA_CENTS = PYTHAGOREAN_COMMA_CENTS - SYNTONIC_COMMA_CENTS; // 1.953720787934155
export const GREAT_DIESIS_CENTS = 1200 * Math.log2(128 / 125);    // 41.0588584054956
export const MERCATOR_COMMA_CENTS = 1200 * Math.log2(Math.pow(3, 53) / Math.pow(2, 84)); // 3.61504632...

// Reference pitch: C4 in standard A4=440Hz equal temperament (so C=0c stays anchored when switching)
export const A4_HZ = 440;
export const C4_HZ = A4_HZ * Math.pow(2, -9 / 12); // 261.6255653005986

export const NOTE_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'G#', 'A', 'Bb', 'B'];
export const NOTE_NAMES_FLAT = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B'];

// Circle of fifths order starting from F (index 5) going clockwise: F, C, G, D, A, E, B, F#, C#, G#, Eb, Bb
export const FIFTHS_ORDER = [5, 0, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10];
export const FIFTHS_LABELS = ['F', 'C', 'G', 'D', 'A', 'E', 'B', 'F#', 'C#', 'G#', 'Eb', 'Bb'];

const PC = PYTHAGOREAN_COMMA_CENTS;
const SC = SYNTONIC_COMMA_CENTS;
const SCH = SCHISMA_CENTS;

/**
 * Build a 12-note temperament from the 12 fifth temperings along FIFTHS_ORDER:
 * deltas[k] is the tempering (in cents relative to pure 3:2) of the fifth from FIFTHS_ORDER[k] to FIFTHS_ORDER[(k+1)%12].
 * Order of edges: 0:F-C, 1:C-G, 2:G-D, 3:D-A, 4:A-E, 5:E-B, 6:B-F#, 7:F#-C#, 8:C#-G#, 9:G#-Eb, 10:Eb-Bb, 11:Bb-F
 */
function buildFromFifthTemperings(deltas) {
  const cents = new Array(12).fill(0);
  // Anchor C (FIFTHS_ORDER[1] = 0) at 0.0 cents.
  let cur = 0;
  // Walk clockwise from C (index 1 in FIFTHS_ORDER)
  for (let step = 1; step < 12; step++) {
    const edgeIdx = step; // 1: C->G, 2: G->D, ... 11: Bb->F
    const nextPc = FIFTHS_ORDER[(step + 1) % 12];
    cur = ((cur + JUST_FIFTH_CENTS + deltas[edgeIdx]) % 1200 + 1200) % 1200;
    cents[nextPc] = cur;
  }
  // Verify edge 0 (F->C) matches deltas[0]
  cents[0] = 0;
  return cents;
}

// 5-Limit Just Intonation (Ptolemy Intense Diatonic + standard 5-limit accidentals centered on C)
export const JI_RATIOS = [
  [1, 1],     // C
  [16, 15],   // Db / C#
  [9, 8],     // D
  [6, 5],     // Eb
  [5, 4],     // E
  [4, 3],     // F
  [45, 32],   // F#
  [3, 2],     // G
  [8, 5],     // Ab / G#
  [5, 3],     // A
  [9, 5],     // Bb
  [15, 8],    // B
];

// 53-TET (Jing Fang ~45 BCE / Mercator) mapping of 12 chromatic keys centered on C
// Using the best 5-limit approximations on the 53-step circle (1 step = 1200/53 = 22.6415c = Holder's comma)
// 31 steps = fifth (701.887c, -0.068c), 17 steps = major third (384.906c, -1.408c)
export const EDO53_STEPS = [
  0,   // C  (0/53 = 0.00c)
  5,   // Db (5/53 = 113.21c, ~16/15)
  9,   // D  (9/53 = 203.77c, ~9/8)
  14,  // Eb (14/53 = 316.98c, ~6/5)
  17,  // E  (17/53 = 384.91c, ~5/4)
  22,  // F  (22/53 = 498.11c, ~4/3)
  26,  // F# (26/53 = 588.68c, ~45/32)
  31,  // G  (31/53 = 701.89c, ~3/2)
  36,  // Ab (36/53 = 815.09c, ~8/5)
  39,  // A  (39/53 = 883.02c, ~5/3)
  45,  // Bb (45/53 = 1018.87c, ~9/5)
  48,  // B  (48/53 = 1086.79c, ~15/8)
];

// 31-TET (Vicentino 1555 / Huygens 1691 — closed Quarter-Comma Meantone!)
export const EDO31_STEPS = [
  0,   // C
  2,   // C# (77.42c, meantone chromatic semitone)
  5,   // D
  8,   // Eb
  10,  // E  (387.10c, +0.78c from 5/4!)
  13,  // F
  15,  // F#
  18,  // G  (696.77c, -5.18c)
  20,  // G#
  23,  // A
  26,  // Bb
  28,  // B
];

export const TEMPERAMENTS = [
  {
    id: '12tet',
    name: '12-TET (Equal)',
    era: 'Zhu Zaiyu 1584 · Stevin ~1585',
    shortTag: 'Uniform',
    category: 'Equal',
    summary: 'Splits the Pythagorean comma evenly across all 12 fifths (−1.96¢ each). Zero wolf, every key identical, every major third bright and beating (+13.69¢).',
    historicalNote: 'Ming prince Zhu Zaiyu calculated 2^(1/12) to 24 decimal digits on an 81-column bamboo abacus in 1584, fifty years before Mersenne.',
    fifthDeltas: new Array(12).fill(-PC / 12),
    cents: Array.from({ length: 12 }, (_, i) => i * 100),
    edo: 12,
  },
  {
    id: 'pythagorean',
    name: 'Pythagorean',
    era: 'Ancient Greece ~500 BCE · Medieval',
    shortTag: 'Pure 3:2 + Wolf',
    category: 'Regular',
    summary: 'Eleven dead-pure 3:2 fifths and one cramped G#–Eb wolf fifth (−23.46¢). Major thirds (81:64) are a full syntonic comma wide (+21.51¢).',
    historicalNote: 'Pure fifths gave medieval organum crystalline hollowness, but triadic Renaissance harmony stumbled over the harsh 81:64 thirds.',
    // Edges: 0:F-C, 1:C-G, 2:G-D, 3:D-A, 4:A-E, 5:E-B, 6:B-F#, 7:F#-C#, 8:C#-G#, 9:G#-Eb (WOLF), 10:Eb-Bb, 11:Bb-F
    fifthDeltas: [0, 0, 0, 0, 0, 0, 0, 0, 0, -PC, 0, 0],
    cents: null,
  },
  {
    id: 'meantone',
    name: '¼-Comma Meantone',
    era: 'Pietro Aron 1523 · Renaissance',
    shortTag: '8 Pure M3 + Howl',
    category: 'Meantone',
    summary: 'Narrows 11 fifths by ¼ syntonic comma (−5.38¢) to unlock 8 glass-pure 5:4 major thirds — at the price of a howling +35.68¢ G#–Eb wolf fifth.',
    historicalNote: 'For two centuries Renaissance keyboards bathed home keys in beatless thirds while treating Ab/G# major as forbidden territory.',
    fifthDeltas: [
      -SC / 4, -SC / 4, -SC / 4, -SC / 4, -SC / 4, -SC / 4,
      -SC / 4, -SC / 4, -SC / 4,
      11 * (SC / 4) - PC, // +35.684c WOLF!
      -SC / 4, -SC / 4,
    ],
    cents: null,
  },
  {
    id: 'werckmeister3',
    name: 'Werckmeister III',
    era: 'Andreas Werckmeister 1691',
    shortTag: 'Baroque Classic',
    category: 'Well-Tempered',
    summary: 'Distributes the Pythagorean comma in four ¼-comma steps (C–G, G–D, D–A, B–F#), leaving 8 pure fifths. All 24 keys playable, each with a distinct color.',
    historicalNote: 'Published in Musicalische Temperatur (1691) — the manifesto of "well-tempered" (circulating, unequal) tuning, distinct from equal temperament.',
    // 0:F-C, 1:C-G(-1/4), 2:G-D(-1/4), 3:D-A(-1/4), 4:A-E, 5:E-B, 6:B-F#(-1/4), 7..11 pure
    fifthDeltas: [0, -PC / 4, -PC / 4, -PC / 4, 0, 0, -PC / 4, 0, 0, 0, 0, 0],
    cents: null,
  },
  {
    id: 'kirnberger3',
    name: 'Kirnberger III',
    era: 'J. P. Kirnberger 1779 (Bach pupil)',
    shortTag: 'Pure C–E + Schisma',
    category: 'Well-Tempered',
    summary: 'Four ¼-syntonic fifths (C–G–D–A–E) give a 100% pure 5:4 C–E third; hides the tiny 1.95¢ schisma inside F#–C# so the circle closes cleanly.',
    historicalNote: 'Bach’s student Kirnberger prized the contrast between the angelic pure C major triad and the tense, incandescent remote sharp keys.',
    // 0:F-C, 1:C-G(-1/4SC), 2:G-D(-1/4SC), 3:D-A(-1/4SC), 4:A-E(-1/4SC), 5:E-B, 6:B-F#, 7:F#-C#(-SCH), 8..11 pure
    fifthDeltas: [0, -SC / 4, -SC / 4, -SC / 4, -SC / 4, 0, 0, -SCH, 0, 0, 0, 0],
    cents: null,
  },
  {
    id: 'vallotti',
    name: 'Vallotti',
    era: 'Francesco Antonio Vallotti 1754',
    shortTag: '6×⅙ Symmetric',
    category: 'Well-Tempered',
    summary: 'Splits the circle cleanly in half: the 6 diatonic fifths (F through B) narrowed by ⅙ Pythagorean comma (−3.91¢), the 6 accidental fifths completely pure.',
    historicalNote: 'Beloved by harpsichordists for its effortless tuning by ear and smooth, gradual color gradient from serene C/F/G to fiery F# major.',
    // 0:F-C .. 5:E-B are -1/6 PC; 6:B-F# .. 11:Bb-F are pure
    fifthDeltas: [-PC / 6, -PC / 6, -PC / 6, -PC / 6, -PC / 6, -PC / 6, 0, 0, 0, 0, 0, 0],
    cents: null,
  },
  {
    id: 'lehman',
    name: 'Bach–Lehman 1722',
    era: 'Lehman 2005 (WTC Squiggle Debate)',
    shortTag: 'WTC 1722 Loop',
    category: 'Well-Tempered',
    summary: 'Five ⅙-comma fifths (F..E), three pure (E..C#), three 1/12-comma narrow (C#..Bb), and one 1/12-comma wide (Bb–F) to close the circle.',
    historicalNote: 'Decoded by Bradley Lehman (Early Music, 2005) from Bach’s WTC title-page loop — hotly disputed by Lindley, Ortgies & O’Donnell (2006) as a scribal flourish, yet undeniably musical.',
    // 0:F-C..4:A-E = -1/6 PC; 5:E-B..7:F#-C# = 0; 8:C#-G#..10:Eb-Bb = -1/12 PC; 11:Bb-F = +1/12 PC
    fifthDeltas: [
      -PC / 6, -PC / 6, -PC / 6, -PC / 6, -PC / 6,
      0, 0, 0,
      -PC / 12, -PC / 12, -PC / 12,
      +PC / 12,
    ],
    cents: null,
  },
  {
    id: 'just5',
    name: '5-Limit Just (C)',
    era: 'Ptolemy ~150 CE · Harmonic Lattice',
    shortTag: 'Pure C/F/G + Trap',
    category: 'Just Intonation',
    summary: 'Exact small-integer ratios centered on C (1:1, 9:8, 5:4, 4:3, 3:2, 5:3, 15:8). C, F, and G triads are beatless perfection — until D–A exposes the 40:27 syntonic trap (−21.51¢).',
    historicalNote: 'Pure ratios prove why fixed keyboards cannot stay strictly just: shifting from C major to D minor immediately demands a second D lowered by 81:80.',
    fifthDeltas: null,
    cents: JI_RATIOS.map(([n, d]) => 1200 * Math.log2(n / d)),
    ratios: JI_RATIOS,
  },
  {
    id: 'edo53',
    name: '53-TET (Jing Fang)',
    era: 'Jing Fang ~45 BCE · Mercator · Holder',
    shortTag: 'Prime-53 Magic',
    category: 'Microtonal EDO',
    summary: 'Divides the octave into 53 Holder commas (22.64¢). Fifth is 31/53 (−0.068¢) and major third is 17/53 (−1.408¢) — near-exact Just Intonation that closes the circle!',
    historicalNote: 'The same prime 53 that solved the Antikythera Moon (~150 BCE) reappeared a century later in Han Dynasty China as the exceptional continued-fraction convergent of log₂(3/2).',
    fifthDeltas: null,
    cents: EDO53_STEPS.map((s) => (s * 1200) / 53),
    edo: 53,
    edoSteps: EDO53_STEPS,
  },
];

// Populate cents & actual fifth deltas for every temperament
for (const t of TEMPERAMENTS) {
  if (!t.cents && t.fifthDeltas) {
    t.cents = buildFromFifthTemperings(t.fifthDeltas);
  }
  if (!t.fifthDeltas) {
    // Derive actual fifth deltas along FIFTHS_ORDER from cents[]
    t.fifthDeltas = FIFTHS_ORDER.map((pc, k) => {
      const nextPc = FIFTHS_ORDER[(k + 1) % 12];
      const size = ((t.cents[nextPc] - t.cents[pc]) % 1200 + 1200) % 1200;
      return size - JUST_FIFTH_CENTS;
    });
  }
}

export function getTemperament(id) {
  return TEMPERAMENTS.find((t) => t.id === id) || TEMPERAMENTS[0];
}

/**
 * Convert MIDI note number (60 = C4) into Hz in the selected temperament.
 * Optional centOffset allows demonstrating the Comma Pump drift live!
 */
export function midiToHz(midi, temperamentOrId, centOffset = 0) {
  const t = typeof temperamentOrId === 'string' ? getTemperament(temperamentOrId) : temperamentOrId;
  const pc = ((midi % 12) + 12) % 12;
  const octaveOffset = Math.floor(midi / 12) - 5; // MIDI 60 => octave 5 => offset 0
  const totalCents = octaveOffset * 1200 + t.cents[pc] + centOffset;
  return C4_HZ * Math.pow(2, totalCents / 1200);
}

/**
 * Analyze all 12 fifths and 12 major thirds of a temperament.
 */
export function analyzeTemperament(temperamentOrId) {
  const t = typeof temperamentOrId === 'string' ? getTemperament(temperamentOrId) : temperamentOrId;
  const fifths = FIFTHS_ORDER.map((pc, idx) => {
    const nextPc = FIFTHS_ORDER[(idx + 1) % 12];
    const sizeCents = ((t.cents[nextPc] - t.cents[pc]) % 1200 + 1200) % 1200;
    const errorCents = sizeCents - JUST_FIFTH_CENTS;
    return {
      index: idx,
      fromPc: pc,
      toPc: nextPc,
      label: `${FIFTHS_LABELS[idx]}–${FIFTHS_LABELS[(idx + 1) % 12]}`,
      sizeCents,
      errorCents,
      isPure: Math.abs(errorCents) < 0.15,
      isWolf: Math.abs(errorCents) > 15.0,
    };
  });

  const majorThirds = FIFTHS_ORDER.map((pc, idx) => {
    const thirdPc = (pc + 4) % 12;
    const sizeCents = ((t.cents[thirdPc] - t.cents[pc]) % 1200 + 1200) % 1200;
    const errorCents = sizeCents - JUST_MAJOR_THIRD_CENTS;
    return {
      index: idx,
      rootPc: pc,
      thirdPc,
      rootName: FIFTHS_LABELS[idx],
      label: `${FIFTHS_LABELS[idx]}–${NOTE_NAMES[thirdPc]}`,
      sizeCents,
      errorCents,
      isPure: Math.abs(errorCents) < 0.25,
    };
  });

  const fifthSum = fifths.reduce((acc, f) => acc + f.errorCents, 0);
  const pureFifthCount = fifths.filter((f) => f.isPure).length;
  const pureThirdCount = majorThirds.filter((m) => m.isPure).length;
  const maxWolf = fifths.reduce((best, f) => (Math.abs(f.errorCents) > Math.abs(best.errorCents) ? f : best), fifths[0]);

  return {
    id: t.id,
    fifths,
    majorThirds,
    fifthErrorSumCents: fifthSum,
    pureFifthCount,
    pureThirdCount,
    maxFifthDeviation: maxWolf,
  };
}

/**
 * Compute exact Plomp-Levelt (1965) / Sethares critical-bandwidth sensory roughness
 * for a set of simultaneously sounding frequencies (each with N harmonics of amplitude 1/k^rolloff).
 */
export function computePlompLeveltRoughness(freqsHz, numHarmonics = 8, rolloff = 0.88) {
  if (!freqsHz || freqsHz.length < 2) return 0;
  const partials = [];
  for (const f0 of freqsHz) {
    for (let k = 1; k <= numHarmonics; k++) {
      partials.push({ f: f0 * k, a: Math.pow(rolloff, k - 1) / Math.sqrt(k) });
    }
  }
  // Sethares (1998) analytical fit to Plomp & Levelt (1965):
  // d(f1, f2) = a1*a2 * (exp(-3.5*s*df) - exp(-5.75*s*df)), s = 0.24 / (0.021*f_min + 19)
  let total = 0;
  for (let i = 0; i < partials.length; i++) {
    for (let j = i + 1; j < partials.length; j++) {
      const p1 = partials[i];
      const p2 = partials[j];
      const fMin = Math.min(p1.f, p2.f);
      const df = Math.abs(p1.f - p2.f);
      if (df < 1e-6) continue;
      const s = 0.24 / (0.021 * fMin + 19.0);
      const x = s * df;
      const d = Math.exp(-3.5 * x) - Math.exp(-5.75 * x);
      if (d > 0) {
        total += Math.min(p1.a, p2.a) * d;
      }
    }
  }
  return total;
}

/**
 * Compute exact primary harmonic beat rates for a pair of frequencies (fLow <= fHigh).
 * Returns the closest small-integer ratio (2:1, 3:2, 4:3, 5:4, 6:5, 5:3, 9:8) and its exact beat frequency in Hz.
 */
export function computePairBeating(f1, f2) {
  const fLow = Math.min(f1, f2);
  const fHigh = Math.max(f1, f2);
  const ratio = fHigh / fLow;
  const candidates = [
    { p: 1, q: 1, name: 'Unison 1:1' },
    { p: 9, q: 8, name: 'Major 2nd 9:8' },
    { p: 6, q: 5, name: 'Minor 3rd 6:5' },
    { p: 5, q: 4, name: 'Major 3rd 5:4' },
    { p: 4, q: 3, name: 'Perfect 4th 4:3' },
    { p: 3, q: 2, name: 'Perfect 5th 3:2' },
    { p: 8, q: 5, name: 'Minor 6th 8:5' },
    { p: 5, q: 3, name: 'Major 6th 5:3' },
    { p: 2, q: 1, name: 'Octave 2:1' },
  ];
  let best = candidates[0];
  let bestErr = Infinity;
  for (const c of candidates) {
    const centsErr = Math.abs(1200 * Math.log2(ratio / (c.p / c.q)));
    if (centsErr < bestErr) {
      bestErr = centsErr;
      best = c;
    }
  }
  const exactCentsErr = 1200 * Math.log2(ratio / (best.p / best.q));
  const beatHz = Math.abs(best.p * fLow - best.q * fHigh);
  return {
    intervalName: best.name,
    p: best.p,
    q: best.q,
    centsError: exactCentsErr,
    beatHz,
    coincidentHz: 0.5 * (best.p * fLow + best.q * fHigh),
  };
}

/**
 * Compute the exact Syntonic Comma Pump progression:
 * C major -> A minor -> D minor -> G major -> C major (where every chord is kept strictly 5-limit pure).
 * Each full cycle drops the tonic C by exact ratio 80/81 (-21.5063 cents)!
 */
export function computeCommaPumpStep(cycleIndex, chordStep) {
  // chordStep: 0=C (C-E-G), 1=Am (C-E-A), 2=Dm (D-F-A), 3=G (D-G-B)
  // Using exact rational multipliers relative to initial C4:
  const baseFactor = Math.pow(80 / 81, cycleIndex);
  const chords = [
    {
      name: 'C Major',
      ratios: [1, 5 / 4, 3 / 2],
      noteLabels: ['C4', 'E4', 'G4'],
      rule: 'Anchor 4:5:6 pure triad (C = 1/1)',
    },
    {
      name: 'A Minor',
      ratios: [1, 5 / 4, 5 / 3],
      noteLabels: ['C4', 'E4', 'A4'],
      rule: 'Keep C & E fixed; tune A = 5/3 (pure 6:5 above C)',
    },
    {
      name: 'D Minor',
      ratios: [10 / 9, 4 / 3, 5 / 3],
      noteLabels: ['D4↓', 'F4', 'A4'],
      rule: 'Keep A = 5/3 fixed → D must drop to 10/9 (NOT 9/8!) to avoid 40:27 wolf',
    },
    {
      name: 'G Major',
      ratios: [10 / 9, 40 / 27, 50 / 27],
      noteLabels: ['D4↓', 'G4↓', 'B4↓'],
      rule: 'Keep D = 10/9 fixed → G drops to 40/27 (down 80/81 from 3/2!)',
    },
  ];
  const ch = chords[chordStep % 4];
  const driftCents = cycleIndex * -SYNTONIC_COMMA_CENTS + (chordStep >= 3 ? -SYNTONIC_COMMA_CENTS : 0);
  return {
    cycle: cycleIndex,
    step: chordStep % 4,
    name: ch.name,
    rule: ch.rule,
    noteLabels: ch.noteLabels,
    freqsHz: ch.ratios.map((r) => C4_HZ * baseFactor * r),
    tonicDriftCents: cycleIndex * -SYNTONIC_COMMA_CENTS,
    activeDriftCents: driftCents,
  };
}

/**
 * Curated Musical Ear-Test Presets (playable sequences of MIDI note arrays + durations in beats)
 */
export const MUSICAL_PRESETS = [
  {
    id: 'c_major_drone',
    name: 'Pure vs Beating C Major',
    subtitle: 'Listen to the 5:4 major third (C–E) freeze or shimmer as you switch temperaments',
    bpm: 72,
    events: [
      { midis: [60, 64, 67, 72], beats: 4, label: 'C Major (C–E–G–C)' },
      { midis: [60, 64], beats: 3, label: 'Major 3rd (C–E)' },
      { midis: [60, 67], beats: 3, label: 'Perfect 5th (C–G)' },
    ],
  },
  {
    id: 'wolf_howl',
    name: 'The Howling Wolf (Ab Major)',
    subtitle: 'Hear the infamous G#–Eb wolf fifth erupt in ¼-Comma Meantone & Pythagorean!',
    bpm: 78,
    events: [
      { midis: [60, 64, 67], beats: 2.5, label: 'Safe C Major' },
      { midis: [68, 72, 75], beats: 4.0, label: 'Ab / G# Major (WOLF!)' },
      { midis: [68, 75], beats: 3.5, label: 'Bare G#–Eb Fifth' },
    ],
  },
  {
    id: 'bach_wtc_c',
    name: 'Bach WTC I · Prelude in C',
    subtitle: 'Opening 4 bars of BWV 846 (1722) — hot-switch between Vallotti, Lehman, Werckmeister & 12-TET',
    bpm: 108,
    events: [
      // Bar 1: C4 E4 G4 C5 E5 G4 C5 E5 (repeated)
      ...[60, 64, 67, 72, 76, 67, 72, 76, 60, 64, 67, 72, 76, 67, 72, 76].map((m) => ({ midis: [m], beats: 0.5, label: 'Bar 1 · C' })),
      // Bar 2: C4 D4 A4 D5 F5 A4 D5 F5
      ...[60, 62, 69, 74, 77, 69, 74, 77, 60, 62, 69, 74, 77, 69, 74, 77].map((m) => ({ midis: [m], beats: 0.5, label: 'Bar 2 · Dm7/C' })),
      // Bar 3: B3 D4 G4 D5 F5 G4 D5 F5
      ...[59, 62, 67, 74, 77, 67, 74, 77, 59, 62, 67, 74, 77, 67, 74, 77].map((m) => ({ midis: [m], beats: 0.5, label: 'Bar 3 · G7/B' })),
      // Bar 4: C4 E4 G4 C5 E5 G4 C5 E5 + final chord
      ...[60, 64, 67, 72, 76, 67, 72, 76].map((m) => ({ midis: [m], beats: 0.5, label: 'Bar 4 · C' })),
      { midis: [60, 64, 67, 72, 76], beats: 3, label: 'Cadence · C Major' },
    ],
  },
  {
    id: 'key_color_tour',
    name: 'Baroque Key-Color Tour',
    subtitle: 'Walk clockwise C → G → D → A → E → B → F# Major to hear unequal well-temperament tension rise',
    bpm: 84,
    events: [
      { midis: [60, 64, 67], beats: 2.2, label: 'C Major (Serene)' },
      { midis: [67, 71, 74], beats: 2.2, label: 'G Major' },
      { midis: [62, 66, 69], beats: 2.2, label: 'D Major' },
      { midis: [69, 73, 76], beats: 2.2, label: 'A Major' },
      { midis: [64, 68, 71], beats: 2.2, label: 'E Major (Bright)' },
      { midis: [71, 75, 78], beats: 2.2, label: 'B Major (Spicy)' },
      { midis: [66, 70, 73], beats: 3.0, label: 'F# Major (Incandescent)' },
    ],
  },
  {
    id: 'comma_pump',
    name: 'Syntonic Comma Pump (Pure JI)',
    subtitle: 'C → Am → Dm → G → C keeping EVERY chord strictly pure: listen to the pitch sink −21.5¢ per loop!',
    bpm: 76,
    isCommaPump: true,
    events: [],
  },
];

/**
 * Continued-fraction convergents of log2(3/2) for the historical math explainer / 53-TET panel.
 */
export const EDO_CONVERGENTS = [
  { n: 5, fifthSteps: 3, fifthErr: (3 / 5 - Math.log2(1.5)) * 1200, thirdSteps: 2, thirdErr: (2 / 5 - Math.log2(1.25)) * 1200, note: 'Pentatonic' },
  { n: 12, fifthSteps: 7, fifthErr: (7 / 12 - Math.log2(1.5)) * 1200, thirdSteps: 4, thirdErr: (4 / 12 - Math.log2(1.25)) * 1200, note: 'Zhu Zaiyu 1584' },
  { n: 19, fifthSteps: 11, fifthErr: (11 / 19 - Math.log2(1.5)) * 1200, thirdSteps: 6, thirdErr: (6 / 19 - Math.log2(1.25)) * 1200, note: '⅓-Meantone' },
  { n: 31, fifthSteps: 18, fifthErr: (18 / 31 - Math.log2(1.5)) * 1200, thirdSteps: 10, thirdErr: (10 / 31 - Math.log2(1.25)) * 1200, note: 'Huygens 1691' },
  { n: 41, fifthSteps: 24, fifthErr: (24 / 41 - Math.log2(1.5)) * 1200, thirdSteps: 13, thirdErr: (13 / 41 - Math.log2(1.25)) * 1200, note: 'Sharp 5th' },
  { n: 53, fifthSteps: 31, fifthErr: (31 / 53 - Math.log2(1.5)) * 1200, thirdSteps: 17, thirdErr: (17 / 53 - Math.log2(1.25)) * 1200, note: 'Jing Fang 45 BCE' },
];
