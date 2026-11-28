// Pure mathematical & primary-source data core for "Beyond the Straight Line"
// Zero external dependencies; verified by test_plates.mjs in Node and imported by plates.mjs in browser.

// ─── PLATE I: HANGUL ARTICULATORY COMPOSER & CREE DIHEDRAL SYLLABICS ─────────

export const HANGUL_CONSONANTS = [
  {
    id: 'velar',
    base: 'ㄱ',
    organ: 'Velar · Tongue root blocking soft palate',
    steps: [
      { jamo: 'ㄱ', idx: 0, rom: 'g/k', name: 'Giyeok (base)', stroke: '0 strokes added — profile of tongue root raised to velum' },
      { jamo: 'ㅋ', idx: 15, rom: 'kʰ', name: 'Kieuk (+aspiration)', stroke: '+1 horizontal stroke — forceful burst of air' },
    ],
  },
  {
    id: 'alveolar',
    base: 'ㄴ',
    organ: 'Alveolar · Tongue tip pressing upper gum ridge',
    steps: [
      { jamo: 'ㄴ', idx: 2, rom: 'n', name: 'Nieun (base)', stroke: '0 strokes added — tongue tip curled against alveolar ridge' },
      { jamo: 'ㄷ', idx: 3, rom: 'd/t', name: 'Digeut (+occlusion)', stroke: '+1 top bar — full oral stop blocking nasal airflow' },
      { jamo: 'ㅌ', idx: 16, rom: 'tʰ', name: 'Tieut (+aspiration)', stroke: '+2 bars — strongly aspirated coronal stop' },
    ],
  },
  {
    id: 'bilabial',
    base: 'ㅁ',
    organ: 'Bilabial · Front silhouette of closed lips/mouth',
    steps: [
      { jamo: 'ㅁ', idx: 6, rom: 'm', name: 'Mieum (base)', stroke: '0 strokes added — square outline of the closed mouth' },
      { jamo: 'ㅂ', idx: 7, rom: 'b/p', name: 'Bieup (+occlusion)', stroke: '+2 vertical horns — bilabial stop release' },
      { jamo: 'ㅍ', idx: 17, rom: 'pʰ', name: 'Pieup (+aspiration)', stroke: 'Crossed frame — aspirated bilabial burst' },
    ],
  },
  {
    id: 'dental',
    base: 'ㅅ',
    organ: 'Dental / Sibilant · Sharp profile of incisor tooth',
    steps: [
      { jamo: 'ㅅ', idx: 9, rom: 's', name: 'Siot (base)', stroke: '0 strokes added — sharp triangular tooth outline' },
      { jamo: 'ㅈ', idx: 12, rom: 'j/ch', name: 'Jieut (+occlusion)', stroke: '+1 cap stroke — affricate stop + hiss' },
      { jamo: 'ㅊ', idx: 14, rom: 'chʰ', name: 'Chieut (+aspiration)', stroke: '+2 strokes — aspirated affricate' },
    ],
  },
  {
    id: 'glottal',
    base: 'ㅇ',
    organ: 'Glottal / Laryngeal · Circular opening of the throat',
    steps: [
      { jamo: 'ㅇ', idx: 11, rom: '∅/ng', name: 'Ieung (base)', stroke: '0 strokes added — open circular throat (silent initial)' },
      { jamo: 'ㅎ', idx: 18, rom: 'h', name: 'Hieut (+aspiration)', stroke: '+2 top strokes (via obsolete ㆆ) — glottal fricative' },
    ],
  },
];

export const HANGUL_VOWELS = [
  { jamo: 'ㅏ', idx: 0, rom: 'a', cosmo: 'Human (ㅣ) + Heaven (ㆍ) east · Bright (Yang)', desc: 'Open front/central vowel; tongue forward & low' },
  { jamo: 'ㅓ', idx: 4, rom: 'eo', cosmo: 'Heaven (ㆍ) west + Human (ㅣ) · Dark (Yin)', desc: 'Mid-open back vowel; tongue retracted' },
  { jamo: 'ㅗ', idx: 8, rom: 'o', cosmo: 'Heaven (ㆍ) above Earth (ㅡ) · Bright (Yang)', desc: 'Rounded back vowel; lips rounded' },
  { jamo: 'ㅜ', idx: 13, rom: 'u', cosmo: 'Heaven (ㆍ) below Earth (ㅡ) · Dark (Yin)', desc: 'High rounded back vowel; tongue retracted & high' },
  { jamo: 'ㅡ', idx: 18, rom: 'eu', cosmo: 'Pure Earth (ㅡ) · Neutral', desc: 'Flat unrounded central vowel; flat tongue' },
  { jamo: 'ㅣ', idx: 20, rom: 'i', cosmo: 'Pure Human (ㅣ) · Neutral', desc: 'High front vowel; upright tongue blade' },
];

export const HANGUL_FINALS = [
  { jamo: '∅', idx: 0, rom: '', label: 'Open (CV)' },
  { jamo: 'ㄴ', idx: 4, rom: 'n', label: '+ ㄴ (-n)' },
  { jamo: 'ㄹ', idx: 8, rom: 'l', label: '+ ㄹ (-l)' },
  { jamo: 'ㅁ', idx: 16, rom: 'm', label: '+ ㅁ (-m)' },
  { jamo: 'ㅇ', idx: 21, rom: 'ng', label: '+ ㅇ (-ng)' },
];

/** Compose standard Unicode Hangul Syllable block (U+AC00..U+D7A3). */
export function composeHangul(initialIdx, medialIdx, finalIdx = 0) {
  if (initialIdx < 0 || initialIdx > 18) throw new RangeError('Invalid initialIdx');
  if (medialIdx < 0 || medialIdx > 20) throw new RangeError('Invalid medialIdx');
  if (finalIdx < 0 || finalIdx > 27) throw new RangeError('Invalid finalIdx');
  return String.fromCharCode(0xAC00 + initialIdx * 588 + medialIdx * 28 + finalIdx);
}

/** Cree / Canadian Aboriginal Syllabics dihedral rotation table (4 vowel orientations). */
export const CREE_SERIES = [
  {
    consonant: 'p',
    shape: 'chevron',
    desc: 'Open chevron — rotates through 4 compass quarters',
    forms: [
      { angle: 0, glyph: 'ᐱ', syl: 'pi', dir: 'Up (North)' },
      { angle: 90, glyph: 'ᐳ', syl: 'po', dir: 'Right (East)' },
      { angle: 180, glyph: 'ᐸ', syl: 'pa', dir: 'Down (South)' },
      { angle: 270, glyph: 'ᐯ', syl: 'pe', dir: 'Left (West)' },
    ],
  },
  {
    consonant: 't',
    shape: 'arc',
    desc: 'Semicircular arch — 90° steps encode all 4 core vowels',
    forms: [
      { angle: 0, glyph: 'ᑎ', syl: 'ti', dir: 'Up (North)' },
      { angle: 90, glyph: 'ᑐ', syl: 'to', dir: 'Right (East)' },
      { angle: 180, glyph: 'ᑕ', syl: 'ta', dir: 'Down (South)' },
      { angle: 270, glyph: 'ᑌ', syl: 'te', dir: 'Left (West)' },
    ],
  },
  {
    consonant: 'k',
    shape: 'hook',
    desc: 'Asymmetric right-angle hook — reflection & rotation group',
    forms: [
      { angle: 0, glyph: 'ᑭ', syl: 'ki', dir: 'Up (North)' },
      { angle: 90, glyph: 'ᑯ', syl: 'ko', dir: 'Right (East)' },
      { angle: 180, glyph: 'ᑲ', syl: 'ka', dir: 'Down (South)' },
      { angle: 270, glyph: 'ᑫ', syl: 'ke', dir: 'Left (West)' },
    ],
  },
  {
    consonant: 'm',
    shape: 'corner',
    desc: 'Closed L-bracket — identical geometry, 4 vowel states',
    forms: [
      { angle: 0, glyph: 'ᒥ', syl: 'mi', dir: 'Up (North)' },
      { angle: 90, glyph: 'ᒧ', syl: 'mo', dir: 'Right (East)' },
      { angle: 180, glyph: 'ᒪ', syl: 'ma', dir: 'Down (South)' },
      { angle: 270, glyph: 'ᒣ', syl: 'me', dir: 'Left (West)' },
    ],
  },
];

// ─── PLATE II: MARSHALLESE WAVE REFRACTION & SWELL INTERFERENCE ──────────────

/**
 * Computes normalized ocean surface elevation at (x, y) around an idealized coral atoll
 * at (ix, iy) with reef radius R under an easterly trade-wind swell (rilib) propagating
 * along unit vector (cos theta, sin theta).
 * Combines:
 *  1) Incident trade-wind swell attenuated in the leeward geometric shadow
 *  2) Two refracted wave trains bending around the northern and southern reef flanks
 *     (crossing in the lee to form the confused nit in kōt & inter-island dilep)
 *  3) Faint upstream reflected wave off the steep windward reef wall (jur in okme)
 */
export function evalMarshalleseWaveField(x, y, ix, iy, R, swellAngleRad, phase) {
  const dx = x - ix;
  const dy = y - iy;
  const r = Math.hypot(dx, dy);
  if (r < R * 0.92) return { h: 0, zone: 'land', upstreamAmp: 0, crossAmp: 0 };

  const ux = Math.cos(swellAngleRad);
  const uy = Math.sin(swellAngleRad);
  // Along-wave coordinate (s > 0 is leeward/downwave, s < 0 is windward/upwave)
  const s = dx * ux + dy * uy;
  // Cross-wave coordinate (perp to swell propagation)
  const p = -dx * uy + dy * ux;

  const k = 0.23; // wavenumber (rad / px)

  // Leeward shadow mask behind island (s > 0, |p| < R*1.3)
  const leeFactor = s > 0 ? Math.min(1, s / (R * 1.4)) : 0;
  const shadow = leeFactor * Math.exp(-(p * p) / (2 * (R * 1.05) * (R * 1.05)));
  const incidentAmp = 1.0 - 0.68 * shadow;
  const hIncident = incidentAmp * Math.cos(k * s - phase);

  // Refracted wave trains bending inward from the +p and -p flanks of the reef
  const flankN_x = ix - uy * R * 0.95;
  const flankN_y = iy + ux * R * 0.95;
  const flankS_x = ix + uy * R * 0.95;
  const flankS_y = iy - ux * R * 0.95;

  const rN = Math.hypot(x - flankN_x, y - flankN_y);
  const rS = Math.hypot(x - flankS_x, y - flankS_y);

  // Stronger in the lee (s > -0.3*R)
  const refractGate = 1 / (1 + Math.exp(-(s + R * 0.25) / (R * 0.7)));
  const ampN = refractGate * 0.56 / Math.pow(1 + rN / (R * 2.2), 0.65);
  const ampS = refractGate * 0.56 / Math.pow(1 + rS / (R * 2.2), 0.65);
  const hRefract = ampN * Math.cos(k * rN - phase + 0.6) + ampS * Math.cos(k * rS - phase + 0.6);

  // Faint upstream reflection off the windward reef face (s < 0):
  // Detected by blindfolded ri-meto hulls even below moored buoy SNR!
  const windwardGate = 1 / (1 + Math.exp((s + R * 0.2) / (R * 0.6)));
  const upstreamAmp = windwardGate * 0.28 / Math.pow(1 + Math.max(0, r - R) / (R * 1.8), 0.85);
  const hReflect = upstreamAmp * Math.cos(k * (r - R) - phase);

  const h = (hIncident + hRefract + hReflect) / 1.45;
  const crossAmp = Math.min(ampN, ampS) * 2.0;

  let zone = 'open';
  if (shadow > 0.35 && crossAmp > 0.28) zone = 'nit_in_kot';
  else if (s > R * 1.4 && Math.abs(p) < R * 0.65 && crossAmp > 0.14) zone = 'dilep';
  else if (s < -R * 0.8 && upstreamAmp > 0.08) zone = 'jur_in_okme';

  return { h, zone, upstreamAmp, crossAmp };
}

// ─── PLATE III: ANDEAN KHIPU DECIMAL ENCODER & PRIMARY-SOURCE AUDIT DATA ─────

/**
 * Encodes an integer (0..9999) into standard Inka decimal knot registers:
 * - thousands, hundreds, tens: Single (S) knots (count = digit)
 * - units: 0 = empty, 1 = Figure-8 (E) knot, 2..9 = Long (L) knot with N turns
 */
export function encodeKhipuNumber(n) {
  const val = Math.max(0, Math.min(9999, Math.round(n)));
  const thousands = Math.floor(val / 1000);
  const hundreds = Math.floor((val % 1000) / 100);
  const tens = Math.floor((val % 100) / 10);
  const units = val % 10;
  let unitType = 'none';
  if (units === 1) unitType = 'E'; // Figure-8 knot
  else if (units >= 2) unitType = 'L'; // Long knot with `units` turns
  return { value: val, thousands, hundreds, tens, units, unitType };
}

export function decodeKhipuRegisters(reg) {
  return reg.thousands * 1000 + reg.hundreds * 100 + reg.tens * 10 + reg.units;
}

export const KHIPU_RECEIPTS = {
  puruchuco: {
    title: 'Puruchuco Parallel Audit (UR068 vs UR064)',
    subtitle: 'Same 1-1-1 place-name header, two parallel 3-section palace ledgers — with an exact 2-unit transfer between columns in Section 2',
    header: [1, 1, 1],
    sections: [
      { name: 'Section 1', ur068: [1213, 43, 64, 17], ur064: [1212, 43, 64, 16], note: 'Matches within ±1 across 4 columns' },
      { name: 'Section 2', ur068: [46, 59, 10], ur064: [46, 57, 12], note: 'Exact 2-unit transfer: 59 + 10 = 57 + 12 = 69!' },
      { name: 'Section 3', ur068: [459, 44, 39, 103], ur064: [459, 44, 38, 0], note: 'First three columns align; final entry zeroed in UR064' },
    ],
  },
  paracas: {
    title: 'Paracas Top-Cord Summation (UR118)',
    subtitle: 'Upward-hanging summary cord (CORD_LEVEL = −1) equals the exact integer sum of its 6 pendant cords (verified across 33 exact 6-cord clusters in khipu.db)',
    clusters: [
      { topCord: 530, pendants: [16, 151, 30, 267, 47, 19] },
      { topCord: 392, pendants: [16, 67, 38, 222, 19, 30] },
    ],
  },
  incahuasi: {
    title: 'Incahuasi Chirality Blocks (UR270)',
    subtitle: 'Single knots are 100% Z (1,245 Z / 0 S), while Long knots form razor-sharp spatial blocks along the primary cord: 55 consecutive Z Long knots before flipping to S (22 runs vs 95.9 random, z ≈ −10.7)',
    singleZ: 1245,
    singleS: 0,
    longPrefixZ: 55,
    runsObserved: 22,
    runsExpected: 95.9,
    zScore: -10.7,
  },
};

// ─── PLATE V: ANTIKYTHERA MECHANISM PIN-AND-SLOT & PRIME-53 GEAR RECEIPTS ────

export const ANTIKYTHERA_PRIME_IDENTITY = {
  lhs: 254 * 223 - 235 * 239,
  rhs: 9 * 53,
  siderealPer19yr: 254,
  synodicPer19yr: 235,
  sarosSynodic: 223,
  sarosAnomalistic: 239,
};

/**
 * Exact pin-and-slot kinematics of gears k1/k2 on the 223-tooth Saros carrier e3.
 * Input: mean anomaly M (radians, 0 = perigee, pi = apogee), pin eccentricity e = b/r.
 * Returns equation of center (degrees) for both the bronze pin-and-slot and Kepler's exact ellipse.
 */
export function evalAntikytheraAnomaly(M, ePin = 0.1098, eMoon = 0.0549) {
  // Alpha measured from apogee: alpha = M + pi
  const alpha = M + Math.PI;
  const beta = Math.atan2(Math.sin(alpha), Math.cos(alpha) + ePin);
  // Pin-and-slot angular anomaly (wrap to [-pi, pi])
  let diffPin = beta - alpha;
  while (diffPin > Math.PI) diffPin -= 2 * Math.PI;
  while (diffPin < -Math.PI) diffPin += 2 * Math.PI;

  // Solve Kepler's equation E - e*sin(E) = M via Newton-Raphson (6 iterations -> ~1e-15)
  let E = M;
  for (let i = 0; i < 6; i++) {
    E = E - (E - eMoon * Math.sin(E) - M) / (1 - eMoon * Math.cos(E));
  }
  const nu = 2 * Math.atan2(
    Math.sqrt(1 + eMoon) * Math.sin(E / 2),
    Math.sqrt(1 - eMoon) * Math.cos(E / 2),
  );
  let diffKepler = nu - M;
  while (diffKepler > Math.PI) diffKepler -= 2 * Math.PI;
  while (diffKepler < -Math.PI) diffKepler += 2 * Math.PI;

  const pinDeg = (diffPin * 180) / Math.PI;
  const keplerDeg = (diffKepler * 180) / Math.PI;
  return {
    M,
    pinDeg,
    keplerDeg,
    errorDeg: pinDeg - keplerDeg,
  };
}

export function computePinSlotRmsDeg(ePin = 0.1098, eMoon = 0.0549, samples = 360) {
  let sumSq = 0;
  for (let i = 0; i < samples; i++) {
    const M = (i / samples) * 2 * Math.PI;
    const { errorDeg } = evalAntikytheraAnomaly(M, ePin, eMoon);
    sumSq += errorDeg * errorDeg;
  }
  return Math.sqrt(sumSq / samples);
}

// ─── PLATE VI: MUSICAL TEMPERAMENTS & PRIME 53 (JING FANG ~45 BCE) ───────────

export const PC_CENTS = 1200 * Math.log2(Math.pow(3, 12) / Math.pow(2, 19)); // 23.46001¢
export const SC_CENTS = 1200 * Math.log2(81 / 80); // 21.50629¢
export const JING_FANG_COMMA_CENTS = 1200 * Math.log2(Math.pow(3, 53) / Math.pow(2, 84)); // 3.61505¢
export const PURE_P5_CENTS = 1200 * Math.log2(1.5); // 701.95500¢
export const PURE_M3_CENTS = 1200 * Math.log2(1.25); // 386.31371¢

export const ESSAY_TUNINGS = {
  just5: {
    name: '5-Limit Just (Pure C)',
    year: 'Pure Ratios',
    note: 'C–E is an exact 5:4 ratio (0.00 Hz beating), but D–A collapses by −21.5¢ and modulation sinks.',
    // C, C#, D, Eb, E, F, F#, G, G#, A, Bb, B (cents from C)
    cents: [0, 111.731, 203.910, 315.641, 386.314, 498.045, 590.224, 701.955, 813.686, 884.359, 1017.596, 1088.269],
  },
  meantone: {
    name: '¼-Comma Meantone',
    year: 'Pietro Aron · 1523',
    note: 'Eight angelic 5:4 major thirds — paid for by a howling G#–Eb wolf fifth (+35.7¢, ~26 Hz beat)!',
    cents: [0, 76.049, 193.157, 310.265, 386.314, 503.422, 579.471, 696.578, 772.627, 889.735, 1006.843, 1082.892],
  },
  vallotti: {
    name: 'Vallotti Well-Temperament',
    year: 'Francesco Vallotti · 1754',
    note: 'Six ⅙-comma fifths, six pure fifths: gentle +5.9¢ shimmer in C, vivid tension in remote keys, zero wolf.',
    cents: [0, 90.225, 196.090, 294.135, 392.180, 501.955, 592.180, 698.045, 796.090, 894.135, 996.090, 1090.225],
  },
  tet12: {
    name: '12-TET (Equal)',
    year: 'Zhu Zaiyu · 1584',
    note: 'Every fifth shaved −1.96¢; every key identical — at the cost of briskly beating +13.7¢ major thirds (10.4 Hz).',
    cents: [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100],
  },
  edo53: {
    name: 'Jing Fang 53-TET',
    year: 'Han Dynasty · ~45 BCE',
    note: 'Prime 53 returns! 31/53 fifth (−0.07¢) & 17/53 major third (−1.41¢) — near-pure harmony in every key.',
    // Best 12-note diatonic/chromatic slice inside 53-EDO (C=0, C#=5, D=9, Eb=14, E=17, F=22, F#=26, G=31, G#=36, A=39, Bb=44, B=48)
    cents: [0, 5, 9, 14, 17, 22, 26, 31, 36, 39, 44, 48].map((s) => (s * 1200) / 53),
  },
};

export function tuningNoteFreq(tuningId, midi) {
  const t = ESSAY_TUNINGS[tuningId];
  const c4 = 261.6255653;
  const rel = midi - 60;
  const oct = Math.floor(rel / 12);
  const pc = ((rel % 12) + 12) % 12;
  const totalCents = oct * 1200 + t.cents[pc];
  return c4 * Math.pow(2, totalCents / 1200);
}

/** Beat rate (Hz) between 5th partial of root and 4th partial of major 3rd (for C4-E4 or Ab4-C5). */
export function majorThirdBeatHz(tuningId, rootMidi, thirdMidi) {
  const f1 = tuningNoteFreq(tuningId, rootMidi);
  const f2 = tuningNoteFreq(tuningId, thirdMidi);
  return Math.abs(5 * f1 - 4 * f2);
}

/** Beat rate (Hz) between 3rd partial of root and 2nd partial of fifth. */
export function fifthBeatHz(tuningId, rootMidi, fifthMidi) {
  const f1 = tuningNoteFreq(tuningId, rootMidi);
  const f2 = tuningNoteFreq(tuningId, fifthMidi);
  return Math.abs(3 * f1 - 2 * f2);
}
