/**
 * Vocal Tract Acoustic Physics & Kelly-Lochbaum Digital Waveguide (1962)
 * Grounded in:
 *   - Wolfgang von Kempelen (1791), Mechanismus der menschlichen Sprache
 *   - Gunnar Fant (1960), Acoustic Theory of Speech Production
 *   - John L. Kelly & Carol C. Lochbaum (1962), Speech Synthesis (Bell Labs)
 *   - Chiba & Kajiyama (1941), The Vowel: Its Nature and Structure
 *
 * Pure JS (ES module), zero external dependencies — runs identically in Node.js tests,
 * browser UI spectrum/formant analysis, and real-time audio synthesis.
 */

export const SPEED_OF_SOUND_CM_S = 35000; // Warm moist vocal-tract air at 37 C
export const DEFAULT_N = 44;              // 44 oral sections (~17.5 cm at 88.2 kHz sub-rate)
export const DEFAULT_NOSE_N = 28;         // 28 nasal sections (~11.1 cm)
export const NOSE_START = 17;             // Velopharyngeal port (~6.8 cm above glottis)
export const WALL_DAMPING = 0.996;        // Soft tissue wall absorption per sub-step
export const GLOTTIS_REFLECTION = 0.78;   // Subglottal pressure reflection (closed-ish end)
export const LIP_REFLECTION = -0.88;      // Free-space lip pressure reflection (open end)
export const NOSE_REFLECTION = -0.86;     // Nostril radiation reflection

/**
 * Articulatory state parameterization (continuous physical control space):
 *   tongueIndex:     normalized position along oral tract [0.20 .. 0.88] (0=glottis, 1=lips)
 *   tongueDiameter:  constriction diameter in cm [0.18 .. 3.4]
 *   tipIndex:        optional front/coronal constriction position [0.68 .. 0.98]
 *   tipDiameter:     optional secondary constriction diameter in cm [0.0 .. 3.5] (3.5 = inactive)
 *   lipDiameter:     lip aperture diameter in cm [0.0 .. 3.4]
 *   lipProtrusion:   lip rounding / length extension [0.0 .. 1.0] (lowers all formants slightly)
 *   velumDiameter:   velopharyngeal nasal port diameter in cm [0.0 .. 1.8] (0 = sealed oral)
 *   tractLengthCm:   physical vocal tract length in cm [13.5 .. 21.0] (17.5 = adult male)
 *   jawOpen:         overall oral cavity openness [0.0 .. 1.0]
 */
export const DEFAULT_ARTICULATION = {
  tongueIndex: 0.50,
  tongueDiameter: 2.20,
  tipIndex: 0.85,
  tipDiameter: 3.50,
  lipDiameter: 1.80,
  lipProtrusion: 0.0,
  velumDiameter: 0.0,
  tractLengthCm: 17.5,
  jawOpen: 0.50,
};

/**
 * Curated phonetic & Kempelen presets with empirical target formant bands (Fant 1960 / Peterson-Barney 1952)
 */
export const PHONEME_PRESETS = {
  schwa: {
    symbol: 'ə',
    label: 'Schwa (Uniform Tube)',
    desc: 'Nearly uniform 17.5 cm cylinder — odd quarter-wave formants at 500, 1500, 2500 Hz.',
    category: 'vowel',
    state: { tongueIndex: 0.50, tongueDiameter: 2.05, tipIndex: 0.86, tipDiameter: 3.5, lipDiameter: 2.05, lipProtrusion: 0.0, velumDiameter: 0.0, jawOpen: 0.50 },
    targetF1: 500, targetF2: 1500, targetF3: 2500,
    voicing: 1.0, tenseness: 0.65,
  },
  i: {
    symbol: 'i',
    label: '/i/ as in "heed"',
    desc: 'High front palatal constriction + wide pharynx -> very low F1 (~280 Hz), very high F2 (~2250 Hz).',
    category: 'vowel',
    state: { tongueIndex: 0.68, tongueDiameter: 0.56, tipIndex: 0.86, tipDiameter: 3.5, lipDiameter: 1.85, lipProtrusion: 0.0, velumDiameter: 0.0, jawOpen: 0.30 },
    targetF1: 280, targetF2: 2250, targetF3: 2950,
    voicing: 1.0, tenseness: 0.72,
  },
  e: {
    symbol: 'e',
    label: '/e/ as in "bay"',
    desc: 'Mid-high front tongue arch — clear separation between F1 (~420 Hz) and F2 (~2050 Hz).',
    category: 'vowel',
    state: { tongueIndex: 0.66, tongueDiameter: 1.08, tipIndex: 0.86, tipDiameter: 3.5, lipDiameter: 2.10, lipProtrusion: 0.0, velumDiameter: 0.0, jawOpen: 0.45 },
    targetF1: 420, targetF2: 2050, targetF3: 2750,
    voicing: 1.0, tenseness: 0.68,
  },
  ae: {
    symbol: 'æ',
    label: '/æ/ as in "had"',
    desc: 'Low front jaw opening + wide oral front -> high F1 (~580 Hz) & mid-high F2 (~1620 Hz).',
    category: 'vowel',
    state: { tongueIndex: 0.44, tongueDiameter: 1.42, tipIndex: 0.86, tipDiameter: 3.5, lipDiameter: 2.95, lipProtrusion: 0.0, velumDiameter: 0.0, jawOpen: 0.94 },
    targetF1: 580, targetF2: 1620, targetF3: 2500,
    voicing: 1.0, tenseness: 0.70,
  },
  a: {
    symbol: 'a',
    label: '/a/ as in "father"',
    desc: 'Low back pharyngeal constriction + flared open mouth -> high F1 (~740 Hz) & low-mid F2 (~1120 Hz).',
    category: 'vowel',
    state: { tongueIndex: 0.27, tongueDiameter: 0.92, tipIndex: 0.86, tipDiameter: 3.5, lipDiameter: 2.85, lipProtrusion: 0.0, velumDiameter: 0.0, jawOpen: 0.90 },
    targetF1: 740, targetF2: 1120, targetF3: 2500,
    voicing: 1.0, tenseness: 0.74,
  },
  o: {
    symbol: 'o',
    label: '/o/ as in "go"',
    desc: 'Mid-back velar constriction + rounded lips -> mid F1 (~480 Hz) & low F2 (~880 Hz).',
    category: 'vowel',
    state: { tongueIndex: 0.36, tongueDiameter: 0.90, tipIndex: 0.86, tipDiameter: 3.5, lipDiameter: 0.92, lipProtrusion: 0.65, velumDiameter: 0.0, jawOpen: 0.45 },
    targetF1: 480, targetF2: 880, targetF3: 2450,
    voicing: 1.0, tenseness: 0.68,
  },
  u: {
    symbol: 'u',
    label: '/u/ as in "who"',
    desc: 'High-back velar narrowing + tightly rounded protruded lips -> double Helmholtz low F1 (~310 Hz) & F2 (~780 Hz).',
    category: 'vowel',
    state: { tongueIndex: 0.48, tongueDiameter: 0.72, tipIndex: 0.86, tipDiameter: 3.5, lipDiameter: 0.56, lipProtrusion: 0.95, velumDiameter: 0.0, jawOpen: 0.25 },
    targetF1: 310, targetF2: 780, targetF3: 2300,
    voicing: 1.0, tenseness: 0.64,
  },
  m: {
    symbol: 'm',
    label: '/m/ Bilabial Nasal',
    desc: 'Lips pinched completely shut + velum lowered (Kempelen nostrils open) -> sound radiates via nose with oral side-branch anti-formant.',
    category: 'nasal',
    state: { tongueIndex: 0.48, tongueDiameter: 2.00, tipIndex: 0.86, tipDiameter: 3.5, lipDiameter: 0.0, lipProtrusion: 0.1, velumDiameter: 1.55, jawOpen: 0.35 },
    targetF1: 270, targetF2: 1100, targetF3: 2250,
    voicing: 1.0, tenseness: 0.58,
  },
  n: {
    symbol: 'n',
    label: '/n/ Alveolar Nasal',
    desc: 'Tongue tip seals alveolar ridge + velum open -> shorter closed oral cavity shifts anti-formant higher than /m/.',
    category: 'nasal',
    state: { tongueIndex: 0.56, tongueDiameter: 1.85, tipIndex: 0.84, tipDiameter: 0.0, lipDiameter: 1.40, lipProtrusion: 0.0, velumDiameter: 1.55, jawOpen: 0.35 },
    targetF1: 280, targetF2: 1450, targetF3: 2350,
    voicing: 1.0, tenseness: 0.58,
  },
  ng: {
    symbol: 'ŋ',
    label: '/ŋ/ Velar Nasal',
    desc: 'Tongue dorsum seals soft palate while velum stays open — pure pharyngeal-nasal murmur.',
    category: 'nasal',
    state: { tongueIndex: 0.52, tongueDiameter: 0.0, tipIndex: 0.86, tipDiameter: 3.5, lipDiameter: 1.60, lipProtrusion: 0.0, velumDiameter: 1.55, jawOpen: 0.45 },
    targetF1: 280, targetF2: 1300, targetF3: 2300,
    voicing: 1.0, tenseness: 0.56,
  },
  s: {
    symbol: 's',
    label: '/s/ Alveolar Fricative',
    desc: 'Unvoiced jet squeezed through narrow alveolar groove — Kempelen used a dedicated auxiliary whistle pipe.',
    category: 'fricative',
    state: { tongueIndex: 0.62, tongueDiameter: 1.40, tipIndex: 0.88, tipDiameter: 0.22, lipDiameter: 1.45, lipProtrusion: 0.0, velumDiameter: 0.0, jawOpen: 0.25 },
    targetF1: 350, targetF2: 1750, targetF3: 2800,
    voicing: 0.0, tenseness: 0.35, fricative: 0.95, fricFreq: 5600,
  },
  sh: {
    symbol: 'ʃ',
    label: '/ʃ/ Postalveolar "sh"',
    desc: 'Wider, slightly further back palatal-alveolar constriction + rounded lips -> deeper ~2600 Hz noise band.',
    category: 'fricative',
    state: { tongueIndex: 0.66, tongueDiameter: 1.15, tipIndex: 0.79, tipDiameter: 0.26, lipDiameter: 0.95, lipProtrusion: 0.6, velumDiameter: 0.0, jawOpen: 0.25 },
    targetF1: 380, targetF2: 1850, targetF3: 2550,
    voicing: 0.0, tenseness: 0.35, fricative: 0.90, fricFreq: 2700,
  },
  p: {
    symbol: 'p',
    label: '/p/ Bilabial Stop',
    desc: 'Complete lip closure + sealed nostrils builds subglottal air pressure before an aspirated burst.',
    category: 'stop',
    state: { tongueIndex: 0.45, tongueDiameter: 1.90, tipIndex: 0.86, tipDiameter: 3.5, lipDiameter: 0.0, lipProtrusion: 0.1, velumDiameter: 0.0, jawOpen: 0.30 },
    targetF1: 260, targetF2: 1000, targetF3: 2200,
    voicing: 0.0, tenseness: 0.30, aspiration: 0.85,
  },
  t: {
    symbol: 't',
    label: '/t/ Alveolar Stop',
    desc: 'Tongue tip seals alveolar ridge behind teeth; release triggers crisp high-frequency burst & rapid F2 transition.',
    category: 'stop',
    state: { tongueIndex: 0.58, tongueDiameter: 1.60, tipIndex: 0.85, tipDiameter: 0.0, lipDiameter: 1.45, lipProtrusion: 0.0, velumDiameter: 0.0, jawOpen: 0.30 },
    targetF1: 300, targetF2: 1750, targetF3: 2650,
    voicing: 0.0, tenseness: 0.30, aspiration: 0.75,
  },
  l: {
    symbol: 'l',
    label: '/l/ Lateral Approximant',
    desc: 'Raised tongue tip with lowered sides — lowers F2 slightly and adds a crisp high F3.',
    category: 'liquid',
    state: { tongueIndex: 0.44, tongueDiameter: 1.45, tipIndex: 0.84, tipDiameter: 0.62, lipDiameter: 1.75, lipProtrusion: 0.0, velumDiameter: 0.0, jawOpen: 0.45 },
    targetF1: 360, targetF2: 1200, targetF3: 2750,
    voicing: 1.0, tenseness: 0.65,
  },
  r: {
    symbol: 'r',
    label: '/r/ Kempelen Wire Trill',
    desc: 'Alveolar/retroflex dip + Kempelen\'s mechanical ~26 Hz wire tapping the vibrating ivory reed.',
    category: 'liquid',
    state: { tongueIndex: 0.52, tongueDiameter: 1.15, tipIndex: 0.78, tipDiameter: 0.72, lipDiameter: 1.25, lipProtrusion: 0.45, velumDiameter: 0.0, jawOpen: 0.40 },
    targetF1: 420, targetF2: 1250, targetF3: 1750,
    voicing: 1.0, tenseness: 0.70, trill: 1.0,
  },
  h: {
    symbol: 'h',
    label: '/h/ Glottal Aspiration',
    desc: 'Open vocal folds let turbulent breath rush through the downstream vowel cavity.',
    category: 'fricative',
    state: { tongueIndex: 0.50, tongueDiameter: 2.00, tipIndex: 0.86, tipDiameter: 3.5, lipDiameter: 2.15, lipProtrusion: 0.0, velumDiameter: 0.0, jawOpen: 0.55 },
    targetF1: 520, targetF2: 1500, targetF3: 2500,
    voicing: 0.0, tenseness: 0.25, aspiration: 1.0,
  },
};

export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Convert an articulatory state into physical oral & nasal diameters (cm)
 * across N oral sections (0=glottis .. N-1=lips) and M nasal sections.
 *
 * Carefully calibrated against Chiba & Kajiyama (1941) & Fant (1960) perturbation theory:
 *   - Pure schwa yields a nearly uniform tube -> F1~500, F2~1500, F3~2500 Hz.
 *   - Front palatal constriction (tongueIndex ~0.68) with wide pharynx -> /i/.
 *   - Low-back pharyngeal constriction (tongueIndex ~0.28) with wide open mouth -> /a/.
 *   - High-back constriction + narrow rounded lips -> /u/.
 */
export function computeTractDiameters(state, N = DEFAULT_N, noseN = DEFAULT_NOSE_N) {
  const s = { ...DEFAULT_ARTICULATION, ...state };
  const diameters = new Float64Array(N);

  const tPos = clamp(s.tongueIndex, 0.16, 0.90) * (N - 1);
  const tDiam = clamp(s.tongueDiameter, 0.0, 3.4);
  const tipPos = clamp(s.tipIndex, 0.65, 0.98) * (N - 1);
  const tipDiam = clamp(s.tipDiameter, 0.0, 3.5);
  const lipDiam = clamp(s.lipDiameter, 0.0, 3.4);
  const jaw = clamp(s.jawOpen, 0.0, 1.0);
  const round = clamp(s.lipProtrusion, 0.0, 1.0);

  // Determine how strongly the tongue pulls forward (front vowel widens pharynx)
  // vs back (back vowel widens front oral cavity depending on jaw/lips).
  const frontness = clamp((s.tongueIndex - 0.48) / 0.24, -1.0, 1.0);
  const constrictionDepth = clamp((2.05 - tDiam) / 1.55, 0.0, 1.0);

  for (let i = 0; i < N; i++) {
    const u = i / (N - 1); // 0 = glottis, 1 = lips

    // 1. Neutral rest tube (uniform 2.05 cm for pure schwa)
    let d = 2.05;

    // 2. Mild anatomical cavity shaping modulated by articulation
    if (u < 0.42) {
      // Pharyngeal region: widens for front high vowels (/i/, /e/), narrows for low back (/a/)
      const pharEnv = Math.sin((u / 0.42) * Math.PI);
      d += pharEnv * (frontness * 0.72 * constrictionDepth);
      // Slight jaw/back-cavity adjustment
      d -= pharEnv * Math.max(0, jaw - 0.5) * (0.65 * Math.max(0, -frontness));
    } else if (u < 0.86) {
      // Oral palatal-velar cavity: opens with jaw for /a/, /æ/
      const oralEnv = Math.sin(((u - 0.42) / 0.44) * Math.PI);
      d += oralEnv * ((jaw - 0.5) * 1.45);
    }

    // 3. Primary tongue body constriction (smooth raised-cosine / Gaussian arch)
    // Width spans ~26% of tract length (~4.5 cm) like a real genioglossus/styloglossus arch
    const sigmaT = N * 0.135;
    const dt = (i - tPos) / sigmaT;
    const tWeight = Math.exp(-0.5 * dt * dt);
    if (tDiam < d) {
      d = d * (1 - tWeight) + tDiam * tWeight;
    } else if (tWeight > 0.01) {
      // Slight widening if tongue is deliberately depressed
      d = d * (1 - 0.35 * tWeight) + tDiam * (0.35 * tWeight);
    }

    // 4. Secondary coronal/alveolar tongue-tip constriction (for /n/, /t/, /s/, /ʃ/, /l/, /r/)
    if (tipDiam < 3.2) {
      const sigmaTip = N * 0.055;
      const dTip = (i - tipPos) / sigmaTip;
      const tipW = Math.exp(-0.5 * dTip * dTip);
      if (tipDiam < d) {
        d = d * (1 - tipW) + tipDiam * tipW;
      }
    }

    // 5. Lip aperture & rounding over final ~13% of tract
    const lipSpan = 0.13 + 0.05 * round;
    if (u > 1.0 - lipSpan) {
      const k = (u - (1.0 - lipSpan)) / lipSpan; // 0 -> 1 at lips
      const smooth = k * k * (3 - 2 * k);
      d = d * (1 - smooth) + lipDiam * smooth;
    }

    diameters[i] = clamp(d, 0.0, 3.6);
  }

  // Nasal tract profile (fixed anatomical cavities except velopharyngeal port at nose[0..3])
  const noseDiameters = new Float64Array(noseN);
  const velum = clamp(s.velumDiameter, 0.0, 2.0);
  for (let i = 0; i < noseN; i++) {
    const u = i / (noseN - 1);
    let nd;
    if (u < 0.18) {
      // Velopharyngeal port transitions from velum valve diameter into nasal pharynx
      const k = u / 0.18;
      nd = velum * (1 - k) + Math.min(2.1, Math.max(velum, 0.4 + 1.5 * k)) * k;
      // When velum is closed (0), seal the entrance cleanly
      if (velum < 0.02) nd = 0.0;
    } else if (u < 0.65) {
      // Broad middle nasal meatus (sinus-coupled acoustic cavity)
      nd = 2.05 + 0.45 * Math.sin(((u - 0.18) / 0.47) * Math.PI);
    } else {
      // Anterior naris tapering smoothly to nostrils
      const k = (u - 0.65) / 0.35;
      nd = 2.05 * (1 - k) + 1.15 * k;
    }
    noseDiameters[i] = clamp(nd, 0.0, 3.0);
  }
  noseDiameters[0] = velum;

  return { diameters, noseDiameters };
}

/**
 * Compute exact pressure reflection coefficients r_i = (A_i - A_{i+1}) / (A_i + A_{i+1})
 * where A_i = (pi/4) * d_i^2 (pi/4 cancels in every ratio!).
 */
export function computeReflectionCoeffs(diameters) {
  const N = diameters.length;
  const A = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const d = Math.max(diameters[i], 0.0);
    A[i] = d * d;
  }
  const r = new Float64Array(N - 1);
  for (let i = 0; i < N - 1; i++) {
    const sum = A[i] + A[i + 1];
    if (sum < 1e-9) {
      r[i] = 0.0;
    } else {
      r[i] = (A[i] - A[i + 1]) / sum;
    }
  }
  return { A, r };
}

/**
 * Pure Kelly-Lochbaum + 3-way Velopharyngeal Nasal Digital Waveguide Simulator.
 * Can run step-by-step for both deterministic impulse-response analysis and unit tests.
 */
export class VocalTractWaveguide {
  constructor(N = DEFAULT_N, noseN = DEFAULT_NOSE_N, noseStart = NOSE_START) {
    this.N = N;
    this.noseN = noseN;
    this.noseStart = noseStart;

    this.R = new Float64Array(N);       // Right-going (glottis -> lips) pressure wave
    this.L = new Float64Array(N);       // Left-going (lips -> glottis) pressure wave
    this.newR = new Float64Array(N);
    this.newL = new Float64Array(N);

    this.noseR = new Float64Array(noseN);
    this.noseL = new Float64Array(noseN);
    this.newNoseR = new Float64Array(noseN);
    this.newNoseL = new Float64Array(noseN);

    this.A = new Float64Array(N);
    this.r = new Float64Array(N - 1);
    this.noseA = new Float64Array(noseN);
    this.noseR_coef = new Float64Array(noseN - 1);

    this.wallDamping = WALL_DAMPING;
    this.glottisRefl = GLOTTIS_REFLECTION;
    this.lipRefl = LIP_REFLECTION;
    this.noseRefl = NOSE_REFLECTION;

    this.prevLipOut = 0;
    this.prevNoseOut = 0;

    // Default to neutral schwa
    const { diameters, noseDiameters } = computeTractDiameters(PHONEME_PRESETS.schwa.state, N, noseN);
    this.setDiameters(diameters, noseDiameters);
  }

  reset() {
    this.R.fill(0);
    this.L.fill(0);
    this.noseR.fill(0);
    this.noseL.fill(0);
    this.prevLipOut = 0;
    this.prevNoseOut = 0;
  }

  setDiameters(diameters, noseDiameters) {
    const oral = computeReflectionCoeffs(diameters);
    this.A.set(oral.A);
    this.r.set(oral.r);

    const nasal = computeReflectionCoeffs(noseDiameters);
    this.noseA.set(nasal.A);
    this.noseR_coef.set(nasal.r);
  }

  /**
   * Advance the waveguide by ONE spatial sub-step (1/2 audio sample at 2x oversampling).
   * @param {number} glottalInput  Pressure wave injected at glottis (i = 0)
   * @param {number} turbIndex     Optional section index for turbulent fricative injection (-1 = none)
   * @param {number} turbAmp       Turbulent pressure injection amplitude
   * @returns {{ lip: number, nose: number, total: number }}
   */
  stepSubsample(glottalInput, turbIndex = -1, turbAmp = 0) {
    const { N, noseN, noseStart, R, L, newR, newL, r, A } = this;
    const { noseR, noseL, newNoseR, newNoseL, noseR_coef, noseA } = this;
    const damp = this.wallDamping;

    // 1. Glottis boundary (section 0)
    newR[0] = glottalInput + this.glottisRefl * L[0];

    // 2. Internal 2-way Kelly-Lochbaum scattering junctions
    for (let i = 0; i < N - 1; i++) {
      if (i === noseStart) continue; // handled by 3-way velopharyngeal junction below
      const ri = r[i];
      const w = ri * (R[i] - L[i + 1]);
      newR[i + 1] = (R[i] + w) * damp;
      newL[i] = (L[i + 1] + w) * damp;
    }

    // 3. 3-way Velopharyngeal Nasal Scattering Junction between:
    //    a = pharynx (oral[noseStart])
    //    b = oral cavity (oral[noseStart + 1])
    //    c = nasal port (nose[0])
    const Aa = A[noseStart];
    const Ab = A[noseStart + 1];
    const Ac = noseA[0];
    const denom = Aa + Ab + Ac;
    if (denom > 1e-9) {
      const pJ = (2.0 * (Aa * R[noseStart] + Ab * L[noseStart + 1] + Ac * noseL[0])) / denom;
      newL[noseStart] = (pJ - R[noseStart]) * damp;
      newR[noseStart + 1] = (pJ - L[noseStart + 1]) * damp;
      newNoseR[0] = (pJ - noseL[0]) * damp;
    } else {
      newL[noseStart] = 0;
      newR[noseStart + 1] = 0;
      newNoseR[0] = 0;
    }

    // 4. Nasal tract internal 2-way scattering junctions
    for (let j = 0; j < noseN - 1; j++) {
      const rj = noseR_coef[j];
      const w = rj * (noseR[j] - noseL[j + 1]);
      newNoseR[j + 1] = (noseR[j] + w) * damp;
      newNoseL[j] = (noseL[j + 1] + w) * damp;
    }

    // 5. Lip & Nostril open-end boundaries (pressure-inverting reflection + radiation)
    const lipOpen = A[N - 1] > 1e-4 ? 1.0 : 0.0;
    const lipReflEff = lipOpen > 0 ? this.lipRefl : 0.96; // Closed lips act as rigid wall (+0.96)
    newL[N - 1] = lipReflEff * R[N - 1] * damp;
    const lipPressure = lipOpen > 0 ? R[N - 1] * (1.0 + this.lipRefl) : 0.0;

    const noseOpen = Ac > 1e-4 ? 1.0 : 0.0;
    newNoseL[noseN - 1] = this.noseRefl * noseR[noseN - 1] * damp;
    const nosePressure = noseOpen > 0 ? noseR[noseN - 1] * (1.0 + this.noseRefl) : 0.0;

    // 6. Optional local turbulent noise injection (fricatives /s/, /ʃ/, /f/)
    if (turbIndex >= 1 && turbIndex < N - 1 && turbAmp !== 0) {
      newR[turbIndex] += turbAmp;
      newL[turbIndex] -= turbAmp * 0.5;
    }

    // Commit wave buffers
    R.set(newR);
    L.set(newL);
    noseR.set(newNoseR);
    noseL.set(newNoseL);

    // Lip radiation acts as a gentle high-pass differentiator (+6 dB/oct, Fant 1960)
    const lipRad = lipPressure - 0.55 * this.prevLipOut;
    this.prevLipOut = lipPressure;
    const noseRad = nosePressure - 0.45 * this.prevNoseOut;
    this.prevNoseOut = nosePressure;

    return { lip: lipRad, nose: noseRad, total: lipRad + noseRad };
  }

  /**
   * Compute total local pressure P_i = R_i + L_i across oral & nasal sections (for visualization).
   */
  getPressureProfile() {
    const oral = new Float32Array(this.N);
    for (let i = 0; i < this.N; i++) oral[i] = this.R[i] + this.L[i];
    const nasal = new Float32Array(this.noseN);
    for (let j = 0; j < this.noseN; j++) nasal[j] = this.noseR[j] + this.noseL[j];
    return { oral, nasal };
  }
}

/**
 * Radix-2 Cooley-Tukey FFT (pure JS) for exact real-time transfer function |H(f)|
 */
export function fftReal(signal) {
  const N = signal.length;
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  for (let i = 0; i < N; i++) re[i] = signal[i];

  // Bit-reversal permutation
  let j = 0;
  for (let i = 0; i < N; i++) {
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
    }
    let m = N >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  // Butterfly passes
  for (let size = 2; size <= N; size <<= 1) {
    const half = size >> 1;
    const theta = (-2 * Math.PI) / size;
    const wpr = Math.cos(theta);
    const wpi = Math.sin(theta);
    for (let start = 0; start < N; start += size) {
      let wr = 1.0;
      let wi = 0.0;
      for (let k = 0; k < half; k++) {
        const u = start + k;
        const v = u + half;
        const tr = wr * re[v] - wi * im[v];
        const ti = wr * im[v] + wi * re[v];
        re[v] = re[u] - tr;
        im[v] = im[u] - ti;
        re[u] += tr;
        im[u] += ti;
        const nwr = wr * wpr - wi * wpi;
        wi = wr * wpi + wi * wpr;
        wr = nwr;
      }
    }
  }
  return { re, im };
}

/**
 * Compute exact acoustic transfer function |H(f)| and formant peaks (F1, F2, F3, F4)
 * by exciting the exact discrete Kelly-Lochbaum + nasal waveguide with a unit impulse.
 *
 * Notice how physical tract length L scales the effective sub-step sample rate:
 *   F_sub = (2 * N * c) / (2 * L_eff) -> Wait: quarter-wave F1 = F_sub / (4*N) = c / (4*L_eff),
 *   so F_sub = N * c / L_eff!
 *   Check: L_eff = 17.5 cm, N = 44, c = 35000 cm/s => F_sub = 44 * 35000 / 17.5 = 88,000 Hz!
 *   And 1 audio sample = 2 sub-steps => F_s = 44,000 Hz! Exact!
 */
export function analyzeVocalTract(state, { fftSize = 1024, maxFreq = 4500 } = {}) {
  const s = { ...DEFAULT_ARTICULATION, ...state };
  const N = DEFAULT_N;
  const noseN = DEFAULT_NOSE_N;
  const { diameters, noseDiameters } = computeTractDiameters(s, N, noseN);

  const wg = new VocalTractWaveguide(N, noseN, NOSE_START);
  wg.setDiameters(diameters, noseDiameters);

  // Effective acoustic length includes lip protrusion elongation (+0 to +1.6 cm, Fant 1960)
  const effectiveLengthCm = clamp(s.tractLengthCm, 12.0, 23.0) + 1.45 * clamp(s.lipProtrusion, 0, 1);
  const fSub = (N * SPEED_OF_SOUND_CM_S) / effectiveLengthCm;
  const sampleRate = fSub / 2.0; // 2 waveguide sub-steps per output sample

  const ir = new Float64Array(fftSize);
  const irOral = new Float64Array(fftSize);
  const irNasal = new Float64Array(fftSize);

  for (let n = 0; n < fftSize; n++) {
    const inp = n === 0 ? 1.0 : 0.0;
    const s1 = wg.stepSubsample(inp);
    const s2 = wg.stepSubsample(0.0);
    // Apply Hann right-half window only on tail to prevent truncation ringing
    const win = n > fftSize * 0.75 ? 0.5 * (1 + Math.cos(Math.PI * (n - fftSize * 0.75) / (fftSize * 0.25))) : 1.0;
    ir[n] = 0.5 * (s1.total + s2.total) * win;
    irOral[n] = 0.5 * (s1.lip + s2.lip) * win;
    irNasal[n] = 0.5 * (s1.nose + s2.nose) * win;
  }

  const { re, im } = fftReal(ir);
  const binHz = sampleRate / fftSize;
  const maxBin = Math.min(fftSize / 2 - 1, Math.ceil(maxFreq / binHz));

  const freqs = [];
  const magDb = [];
  let maxMag = 1e-12;
  const mags = new Float64Array(maxBin + 1);
  for (let k = 0; k <= maxBin; k++) {
    const m = Math.hypot(re[k], im[k]);
    mags[k] = m;
    if (k > 1 && m > maxMag) maxMag = m;
  }

  for (let k = 0; k <= maxBin; k++) {
    freqs.push(k * binHz);
    magDb.push(20 * Math.log10(Math.max(mags[k] / maxMag, 1e-4)));
  }

  // Robust formant peak detector: finds local maxima above 160 Hz and checks prominence
  // against the nearest valley on each side (catches closely spaced F1/F2 in /a/ and /o/).
  const peaks = [];
  const minBin = Math.max(2, Math.floor(160 / binHz));
  const maxSpan = Math.max(4, Math.round(320 / binHz));
  for (let k = minBin; k < maxBin - 1; k++) {
    if (magDb[k] > magDb[k - 1] && magDb[k] >= magDb[k + 1] && magDb[k] > -34) {
      let leftMin = magDb[k];
      for (let j = k - 1; j >= Math.max(1, k - maxSpan); j--) {
        if (magDb[j] < leftMin) leftMin = magDb[j];
        else if (magDb[j] > leftMin + 0.5) break; // passed valley
      }
      let rightMin = magDb[k];
      for (let j = k + 1; j <= Math.min(maxBin, k + maxSpan); j++) {
        if (magDb[j] < rightMin) rightMin = magDb[j];
        else if (magDb[j] > rightMin + 0.5) break; // passed valley
      }
      const prom = magDb[k] - Math.max(leftMin, rightMin);
      if (prom >= 0.30) {
        // Parabolic peak interpolation for sub-bin accuracy
        const y0 = magDb[k - 1], y1 = magDb[k], y2 = magDb[k + 1];
        const denom = (y0 - 2 * y1 + y2);
        const delta = Math.abs(denom) > 1e-9 ? 0.5 * (y0 - y2) / denom : 0;
        const fPeak = (k + clamp(delta, -0.5, 0.5)) * binHz;
        peaks.push({ freq: fPeak, db: y1, prominence: prom });
      }
    }
  }

  // Filter out peaks closer than 210 Hz (keep the stronger one)
  const formants = [];
  for (const p of peaks) {
    if (formants.length > 0 && p.freq - formants[formants.length - 1].freq < 210) {
      if (p.db > formants[formants.length - 1].db) {
        formants[formants.length - 1] = p;
      }
    } else {
      formants.push(p);
    }
  }

  // Compute nasal energy fraction
  let eOral = 0, eNasal = 0;
  for (let n = 0; n < fftSize; n++) {
    eOral += irOral[n] * irOral[n];
    eNasal += irNasal[n] * irNasal[n];
  }
  const nasalFraction = (eOral + eNasal) > 1e-12 ? eNasal / (eOral + eNasal) : 0;

  return {
    diameters,
    noseDiameters,
    sampleRate,
    effectiveLengthCm,
    freqs,
    magDb,
    formants: formants.slice(0, 5),
    nasalFraction,
  };
}

/**
 * Coarticulation Trajectory Generator (Kempelen 1791 & Haskins Locus Transitions):
 * Compares:
 *   mode = 'chopped'       -> abrupt step jumps between static phoneme snapshots
 *   mode = 'coarticulated' -> C2 minimum-jerk continuous articulatory gestures with anticipatory velum/lip rounding
 */
export function minimumJerk(t) {
  const x = clamp(t, 0, 1);
  return x * x * x * (10 + x * (-15 + 6 * x));
}

export function interpolateArticulation(a, b, alpha) {
  const t = clamp(alpha, 0, 1);
  const out = {};
  const keys = [
    'tongueIndex', 'tongueDiameter', 'tipIndex', 'tipDiameter',
    'lipDiameter', 'lipProtrusion', 'velumDiameter', 'tractLengthCm', 'jawOpen',
  ];
  for (const k of keys) {
    const va = a[k] !== undefined ? a[k] : DEFAULT_ARTICULATION[k];
    const vb = b[k] !== undefined ? b[k] : DEFAULT_ARTICULATION[k];
    out[k] = va + (vb - va) * t;
  }
  return out;
}

/**
 * Curated coarticulation phrases & historic demonstrations
 * Each segment: { phoneme, dur (sec), pitchHz, gain, label }
 */
export const PHRASE_LIBRARY = {
  mama_papa: {
    title: 'Kempelen 1791: "Ma-ma ... Pa-pa"',
    subtitle: 'Identical lip closures — distinguished solely by velum timing & voice-onset time (VOT)',
    segments: [
      { phoneme: 'm', dur: 0.24, pitchHz: 132, label: 'm' },
      { phoneme: 'a', dur: 0.30, pitchHz: 146, label: 'a' },
      { phoneme: 'm', dur: 0.20, pitchHz: 136, label: 'm' },
      { phoneme: 'a', dur: 0.38, pitchHz: 122, label: 'a' },
      { phoneme: 'p', dur: 0.22, pitchHz: 130, label: 'p', silence: true },
      { phoneme: 'a', dur: 0.28, pitchHz: 148, label: 'a' },
      { phoneme: 'p', dur: 0.18, pitchHz: 134, label: 'p', silence: true },
      { phoneme: 'a', dur: 0.42, pitchHz: 118, label: 'a' },
    ],
  },
  mariana: {
    title: 'Kempelen 1791: "Ma-ri-a-na"',
    subtitle: 'Kempelen\'s Vienna showcase — nasal nostrils, rolled R-wire, and smooth front-back vowel glide',
    segments: [
      { phoneme: 'm', dur: 0.22, pitchHz: 138, label: 'm' },
      { phoneme: 'a', dur: 0.24, pitchHz: 145, label: 'a' },
      { phoneme: 'r', dur: 0.22, pitchHz: 148, label: 'r' },
      { phoneme: 'i', dur: 0.28, pitchHz: 158, label: 'i' },
      { phoneme: 'a', dur: 0.30, pitchHz: 148, label: 'a' },
      { phoneme: 'n', dur: 0.20, pitchHz: 138, label: 'n' },
      { phoneme: 'a', dur: 0.42, pitchHz: 124, label: 'a' },
    ],
  },
  vowels: {
    title: 'Cardinal Vowel Sweep: "i – e – a – o – u"',
    subtitle: 'Complete perimeter tour around the IPA (F1, F2) Vowel Quadrilateral',
    segments: [
      { phoneme: 'i', dur: 0.45, pitchHz: 140, label: 'i' },
      { phoneme: 'e', dur: 0.45, pitchHz: 144, label: 'e' },
      { phoneme: 'a', dur: 0.48, pitchHz: 148, label: 'a' },
      { phoneme: 'o', dur: 0.45, pitchHz: 138, label: 'o' },
      { phoneme: 'u', dur: 0.52, pitchHz: 128, label: 'u' },
    ],
  },
  daisy: {
    title: 'Bell Labs 1961: "Dai-sy, Dai-sy..."',
    subtitle: 'Kelly & Lochbaum\'s historic IBM 704 sung melody — born directly from this waveguide math',
    segments: [
      { phoneme: 't', dur: 0.11, pitchHz: 261.6, label: 'd', voicedStop: true },
      { phoneme: 'a', dur: 0.36, pitchHz: 261.6, label: 'a' },
      { phoneme: 'i', dur: 0.30, pitchHz: 261.6, label: 'i' },
      { phoneme: 's', dur: 0.16, pitchHz: 220.0, label: 'z', voicedFric: true },
      { phoneme: 'i', dur: 0.56, pitchHz: 220.0, label: 'y' },
      { phoneme: 't', dur: 0.11, pitchHz: 174.6, label: 'd', voicedStop: true },
      { phoneme: 'a', dur: 0.34, pitchHz: 174.6, label: 'a' },
      { phoneme: 'i', dur: 0.28, pitchHz: 174.6, label: 'i' },
      { phoneme: 's', dur: 0.16, pitchHz: 130.8, label: 'z', voicedFric: true },
      { phoneme: 'i', dur: 0.56, pitchHz: 130.8, label: 'y' },
      { phoneme: 'a', dur: 0.22, pitchHz: 146.8, label: 'ah' },
      { phoneme: 'e', dur: 0.22, pitchHz: 164.8, label: 'eh' },
      { phoneme: 'u', dur: 0.62, pitchHz: 174.6, label: 'oo' },
    ],
  },
  hello: {
    title: 'Aspiration & Diphthong: "He-llo"',
    subtitle: 'Glottal breath (/h/) -> mid-front (/e/) -> lateral (/l/) -> rounded glide (/o/ -> /u/)',
    segments: [
      { phoneme: 'h', dur: 0.18, pitchHz: 145, label: 'h' },
      { phoneme: 'e', dur: 0.24, pitchHz: 152, label: 'e' },
      { phoneme: 'l', dur: 0.22, pitchHz: 148, label: 'l' },
      { phoneme: 'o', dur: 0.34, pitchHz: 158, label: 'o' },
      { phoneme: 'u', dur: 0.42, pitchHz: 128, label: 'u' },
    ],
  },
};

/**
 * Evaluate a phrase at time `tSec` under either 'coarticulated' or 'chopped' mode.
 * Returns full articulatory + excitation frame.
 */
export function evaluatePhraseFrame(segments, tSec, { mode = 'coarticulated', tractLengthCm = 17.5, glideSec = 0.085 } = {}) {
  let totalDur = 0;
  for (const seg of segments) totalDur += seg.dur;
  if (totalDur <= 0 || tSec < 0 || tSec >= totalDur) {
    return { done: true, totalDur, progress: clamp(tSec / Math.max(totalDur, 1e-6), 0, 1) };
  }

  let acc = 0;
  let idx = 0;
  for (let i = 0; i < segments.length; i++) {
    if (tSec < acc + segments[i].dur) {
      idx = i;
      break;
    }
    acc += segments[i].dur;
  }

  const cur = segments[idx];
  const prev = idx > 0 ? segments[idx - 1] : cur;
  const next = idx < segments.length - 1 ? segments[idx + 1] : cur;
  const localT = tSec - acc;
  const curPreset = PHONEME_PRESETS[cur.phoneme] || PHONEME_PRESETS.schwa;
  const prevPreset = PHONEME_PRESETS[prev.phoneme] || curPreset;
  const nextPreset = PHONEME_PRESETS[next.phoneme] || curPreset;

  let state;
  let pitchHz = cur.pitchHz || 140;
  let voicing = cur.voicedStop ? 0.55 : cur.voicedFric ? 0.65 : (curPreset.voicing ?? 1.0);
  let tenseness = curPreset.tenseness ?? 0.68;
  let fricative = curPreset.fricative ?? 0.0;
  let fricFreq = curPreset.fricFreq ?? 3800;
  let aspiration = curPreset.aspiration ?? 0.0;
  let trill = curPreset.trill ?? 0.0;
  let bellowsPressure = cur.silence ? 0.12 : 0.92;

  if (mode === 'chopped') {
    // Abrupt step switches with a brief dead gap between segments — demonstrates Kempelen's 1791 problem!
    state = { ...DEFAULT_ARTICULATION, ...curPreset.state, tractLengthCm };
    if (localT < 0.018 || localT > cur.dur - 0.018) {
      bellowsPressure *= 0.15;
    }
  } else {
    // Truly C2-continuous coarticulated physical gesture:
    // Each boundary transition spans `glideSec` centered on the boundary
    // (s in [0, 0.5] at tail of prev segment -> s in [0.5, 1.0] at head of cur segment),
    // guaranteeing continuous position, velocity, and zero snap-back!
    const halfIn = idx > 0 ? Math.min(glideSec * 0.5, cur.dur * 0.48, prev.dur * 0.48) : 0;
    const halfOut = idx < segments.length - 1 ? Math.min(glideSec * 0.5, cur.dur * 0.48, next.dur * 0.48) : 0;

    if (idx > 0 && localT < halfIn) {
      const s = 0.5 + 0.5 * (localT / Math.max(halfIn, 1e-4));
      const alpha = minimumJerk(s);
      state = interpolateArticulation(prevPreset.state, curPreset.state, alpha);
      pitchHz = (prev.pitchHz || 140) + (pitchHz - (prev.pitchHz || 140)) * alpha;
      const pV = prev.voicedStop ? 0.55 : prev.voicedFric ? 0.65 : (prevPreset.voicing ?? 1.0);
      voicing = pV + (voicing - pV) * alpha;
      // Plosive burst right upon releasing a stop (/p/, /t/) into a vowel!
      if (prevPreset.category === 'stop' && curPreset.category === 'vowel' && localT < 0.032) {
        aspiration = Math.max(aspiration, 0.85 * (1 - localT / 0.032));
        bellowsPressure = 1.05;
      }
    } else if (idx < segments.length - 1 && localT > cur.dur - halfOut) {
      const s = 0.5 * ((localT - (cur.dur - halfOut)) / Math.max(halfOut, 1e-4));
      const alpha = minimumJerk(s);
      state = interpolateArticulation(curPreset.state, nextPreset.state, alpha);
      pitchHz = pitchHz + ((next.pitchHz || pitchHz) - pitchHz) * alpha;
      const nV = next.voicedStop ? 0.55 : next.voicedFric ? 0.65 : (nextPreset.voicing ?? 1.0);
      voicing = voicing + (nV - voicing) * alpha;
    } else {
      state = { ...DEFAULT_ARTICULATION, ...curPreset.state };
    }
    state.tractLengthCm = tractLengthCm;
  }

  // Gentle natural phrase-final fade
  const remaining = totalDur - tSec;
  if (remaining < 0.08) {
    bellowsPressure *= clamp(remaining / 0.08, 0, 1);
  }

  return {
    done: false,
    segmentIndex: idx,
    label: cur.label || curPreset.symbol,
    phoneme: cur.phoneme,
    progress: clamp(tSec / totalDur, 0, 1),
    totalDur,
    state,
    pitchHz,
    voicing,
    tenseness,
    fricative,
    fricFreq,
    aspiration,
    trill,
    bellowsPressure,
  };
}
