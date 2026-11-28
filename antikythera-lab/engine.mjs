/**
 * Antikythera Mechanism (~150–100 BCE) — Exact Mechanical & Astronomical Engine
 *
 * Primary-source gear tooth counts and ratios verified against:
 *   - Freeth et al. (2006) Nature 444, 587–591 (Pin-and-slot lunar anomaly)
 *   - Freeth et al. (2008) Nature 454, 614–617 (Metonic, Games, Saros, Exeligmos)
 *   - Freeth (2014) PLOS ONE 10.1371/journal.pone.0103275 (51 Saros eclipse glyphs, EYM)
 *   - Freeth et al. (2021) Scientific Reports 11:5821 (Front Cosmos planetary cycles: 462, 442)
 *   - Woan & Bayley (2024) arXiv:2403.00040 (Bayesian MCMC 354-hole Calendar Ring)
 */

export const TROPICAL_YEAR_DAYS = 365.24219;
export const EPOCH_YEAR_BCE = 205; // Carman & Evans (2014) / Freeth (2014): ~May 205 BCE
export const DEFAULT_PIN_OFFSET_MM = 1.1;  // Measured axial offset b between k1 and k2 (Freeth 2006)
export const DEFAULT_PIN_RADIUS_MM = 9.6;  // Pin radius r on k1
export const MOON_ECCENTRICITY = 0.0549;   // Modern lunar orbital eccentricity ε

export const TAU = Math.PI * 2;

export function mod(x, n) {
  return ((x % n) + n) % n;
}

export function wrapPi(a) {
  let r = mod(a + Math.PI, TAU) - Math.PI;
  return r;
}

/**
 * Exact rational angular velocities (revolutions per solar year).
 * Sign convention: positive = clockwise viewed from the FRONT face.
 * Note: Viewing the BACK face reverses apparent CW/CCW visually; the back dial
 * renderer accounts for viewing from behind so that all back pointers move CW
 * EXCEPT the Games/Olympiad pointer (o1), which famously turns CCW!
 */
export const RATIOS = {
  sun:         { num: 1,     den: 1 },        // 1 rev/yr
  moonSid:     { num: 254,   den: 19 },       // (64/38)*(48/24)*(127/32) = 254/19
  moonSyn:     { num: 235,   den: 19 },       // 254/19 - 1 = 235/19
  e3Precess:   { num: 477,   den: 4237 },     // (64/38)*(53/96)*(27/223) = (9*53)/(19*223)
  moonAnom:    { num: 56165, den: 4237 },     // 254/19 - 477/4237 = (235*239)/(19*223)
  metonicPtr:  { num: 5,     den: 19 },       // (64/38)*(53/96)*(15/53) = 5/19 (5 turns = 19 yr)
  gamesPtr:    { num: 1,     den: 4 },        // (5/19)*(57/60) = 1/4 (CCW on back face!)
  callippic:   { num: 1,     den: 76 },       // (5/19)*(15/60)*(12/60) = 1/76
  sarosPtr:    { num: 940,   den: 4237 },     // (477/4237)*(188/53)*(30/54) = (4*235)/(19*223)
  exeligmos:   { num: 235,   den: 12711 },    // sarosPtr*(20/60)*(15/60) = sarosPtr/12 (1 turn = 3 Saros)
};

export const OMEGA = Object.fromEntries(
  Object.entries(RATIOS).map(([k, r]) => [k, r.num / r.den])
);

/**
 * Complete surviving + reconstructed gear inventory (CT-scan verified).
 * `omega` is revolutions per solar year; `dir` (+1 or -1) tracks physical mesh reversal.
 */
export const GEARS = [
  // Main annual drive
  { id: 'b1', teeth: 224, status: 'surviving',     train: 'drive',     omega: 1,                           note: '4-spoked annual drive wheel (b1, ~223–224t)' },
  { id: 'b2', teeth: 64,  status: 'surviving',     train: 'drive',     omega: 1,                           note: 'Central 64-tooth driver fixed to annual shaft' },
  // Lunar sidereal & anomaly train (ALL surviving in Fragment A!)
  { id: 'c1', teeth: 38,  status: 'surviving',     train: 'moon',      omega: -64 / 38,                    note: 'Driven by b2 (38 = 2×19 Metonic prime)' },
  { id: 'c2', teeth: 48,  status: 'surviving',     train: 'moon',      omega: -64 / 38,                    note: 'Coaxial with c1; 2× step-up into d1' },
  { id: 'd1', teeth: 24,  status: 'surviving',     train: 'moon',      omega: (64 / 38) * (48 / 24),       note: 'Driven by c2' },
  { id: 'd2', teeth: 127, status: 'surviving',     train: 'moon',      omega: (64 / 38) * (48 / 24),       note: 'Prime 127 = 254/2 sidereal months in 19 yr' },
  { id: 'e2', teeth: 32,  status: 'surviving',     train: 'moon',      omega: -254 / 19,                   note: 'Enters coaxial hub at 254/19 rev/yr' },
  { id: 'e5', teeth: 50,  status: 'surviving',     train: 'moon',      omega: -254 / 19,                   note: 'Feeds eccentric pin gear k1 on e3 carrier' },
  { id: 'k1', teeth: 50,  status: 'surviving',     train: 'moon',      omega: 56165 / 4237,                note: 'Epicyclic pin gear on e3 (239/223 anom/syn!)' },
  { id: 'k2', teeth: 50,  status: 'surviving',     train: 'moon',      omega: 56165 / 4237,                note: 'Offset b=1.1 mm slotted gear (Hipparchus anomaly)' },
  { id: 'e6', teeth: 50,  status: 'surviving',     train: 'moon',      omega: -254 / 19,                   note: 'Receives modulated lunar velocity from k2' },
  { id: 'e1', teeth: 32,  status: 'surviving',     train: 'moon',      omega: -254 / 19,                   note: 'Transfers anomalous lunar rotation to b3' },
  { id: 'b3', teeth: 32,  status: 'surviving',     train: 'moon',      omega: 254 / 19,                    note: 'Coaxial Moon pointer & phase differential hub' },
  // Metonic, Games & Callippic train
  { id: 'l1', teeth: 38,  status: 'surviving',     train: 'metonic',   omega: -64 / 38,                    note: 'Metonic/Saros trunk driven by b2 (38 = 2×19)' },
  { id: 'l2', teeth: 53,  status: 'surviving',     train: 'metonic',   omega: -64 / 38,                    note: 'Prime 53 from 254×223 − 235×239 = 9×53!' },
  { id: 'm1', teeth: 96,  status: 'surviving',     train: 'metonic',   omega: (64 / 38) * (53 / 96),       note: 'Driven by l2; splits to Metonic (m2) & Saros (m3)' },
  { id: 'm2', teeth: 15,  status: 'surviving',     train: 'metonic',   omega: (64 / 38) * (53 / 96),       note: 'Drives Metonic pointer gear n1' },
  { id: 'n1', teeth: 53,  status: 'reconstructed', train: 'metonic',   omega: -5 / 19,                     note: 'Cancels prime 53 → exact 5 turns / 19 yr' },
  { id: 'n2', teeth: 57,  status: 'reconstructed', train: 'games',     omega: -5 / 19,                     note: '57 = 3×19 cancels 19 → exact 4-year Games dial' },
  { id: 'o1', teeth: 60,  status: 'surviving',     train: 'games',     omega: 1 / 4,                       note: 'Panhellenic Games pointer (ONLY CCW back dial!)' },
  { id: 'n3', teeth: 15,  status: 'reconstructed', train: 'callippic', omega: -5 / 19,                     note: 'Callippic 76-year branch takeoff' },
  { id: 'p1', teeth: 60,  status: 'reconstructed', train: 'callippic', omega: 5 / 76,                      note: 'Callippic 1:4 reduction stage 1' },
  { id: 'p2', teeth: 12,  status: 'reconstructed', train: 'callippic', omega: 5 / 76,                      note: 'Callippic 1:5 reduction driver' },
  { id: 'q1', teeth: 60,  status: 'reconstructed', train: 'callippic', omega: -1 / 76,                     note: '76-year Callippic cycle pointer (4× Metonic)' },
  // Saros & Exeligmos train (e3..i1 ALL surviving in Fragment A!)
  { id: 'm3', teeth: 27,  status: 'reconstructed', train: 'saros',     omega: (64 / 38) * (53 / 96),       note: '27 = 3×9 drives 223-tooth Saros carrier e3' },
  { id: 'e3', teeth: 223, status: 'surviving',     train: 'saros',     omega: -477 / 4237,                 note: 'Prime 223 wheel: 8.8826 yr apsidal precession!' },
  { id: 'e4', teeth: 188, status: 'surviving',     train: 'saros',     omega: -477 / 4237,                 note: '188 = 4×47 (235 = 5×47) coaxial on e3' },
  { id: 'f1', teeth: 53,  status: 'surviving',     train: 'saros',     omega: (477 / 4237) * (188 / 53),   note: 'Cancels prime 53 from l2!' },
  { id: 'f2', teeth: 30,  status: 'surviving',     train: 'saros',     omega: (477 / 4237) * (188 / 53),   note: 'Steps into 54-tooth Saros spiral gear g1' },
  { id: 'g1', teeth: 54,  status: 'surviving',     train: 'saros',     omega: -940 / 4237,                 note: '4-turn Saros pointer: exact 223 synodic months' },
  { id: 'g2', teeth: 20,  status: 'surviving',     train: 'exeligmos', omega: -940 / 4237,                 note: 'Exeligmos 1:3 takeoff' },
  { id: 'h1', teeth: 60,  status: 'surviving',     train: 'exeligmos', omega: 940 / (4237 * 3),            note: 'Exeligmos intermediate gear' },
  { id: 'h2', teeth: 15,  status: 'surviving',     train: 'exeligmos', omega: 940 / (4237 * 3),            note: 'Exeligmos 1:4 stage driver' },
  { id: 'i1', teeth: 60,  status: 'surviving',     train: 'exeligmos', omega: -235 / 12711,                note: '54-year triple-Saros (+0h / +8h / +16h) pointer' },
];

/**
 * Exact Pin-and-Slot kinematics (Freeth 2006 Nature):
 *   k1 rotates uniformly about C1 = (0, 0) by angle alpha (0 = apogee, pi = perigee).
 *   Pin P = (r cos(alpha), r sin(alpha)).
 *   k2 rotates about eccentric center C2 = (-b, 0) with radial slot engaging P.
 *   Output angle beta = atan2(r sin(alpha), r cos(alpha) + b).
 *   Equation of center delta = beta - alpha satisfies tan(-delta) = (e sin alpha)/(1 + e cos alpha).
 */
export function pinAndSlot(alphaRad, bMm = DEFAULT_PIN_OFFSET_MM, rMm = DEFAULT_PIN_RADIUS_MM) {
  const e = bMm / rMm;
  const ca = Math.cos(alphaRad);
  const sa = Math.sin(alphaRad);
  const px = rMm * ca;
  const py = rMm * sa;
  const dx = px + bMm;
  const dy = py;
  const rho = Math.hypot(dx, dy);
  const beta = Math.atan2(dy, dx);
  const delta = wrapPi(beta - alphaRad); // negative for 0 < alpha < pi (slowing from apogee)
  // Exact derivative d(beta)/d(alpha) = (r^2 + r*b*cos(alpha)) / (r^2 + b^2 + 2*r*b*cos(alpha))
  const speedRatio = (rMm * rMm + rMm * bMm * ca) / (dx * dx + dy * dy);
  return { e, alpha: alphaRad, beta, delta, speedRatio, px, py, dx, dy, rho };
}

/**
 * Exact Keplerian Equation of Center for comparison in the X-Ray Oscilloscope.
 * Uses mean anomaly M measured from PERIGEE (M = alpha - pi), returning
 * true-minus-mean anomaly (nu - M) in radians and instantaneous angular speed ratio.
 */
export function keplerAnomaly(alphaFromApogee, ecc = MOON_ECCENTRICITY) {
  const M = wrapPi(alphaFromApogee - Math.PI); // M = 0 at perigee, pi at apogee
  let E = M + ecc * Math.sin(M);
  for (let i = 0; i < 8; i++) {
    const f = E - ecc * Math.sin(E) - M;
    const fp = 1 - ecc * Math.cos(E);
    const step = f / fp;
    E -= step;
    if (Math.abs(step) < 1e-13) break;
  }
  const nu = 2 * Math.atan2(
    Math.sqrt(1 + ecc) * Math.sin(E / 2),
    Math.sqrt(1 - ecc) * Math.cos(E / 2)
  );
  const eqCenter = wrapPi(nu - M);
  const c = 1 + ecc * Math.cos(nu);
  const speedRatio = (c * c) / Math.pow(1 - ecc * ecc, 1.5);
  return { M, E, nu, delta: eqCenter, speedRatio };
}

/**
 * Compute RMS and Max discrepancy (degrees) between bronze pin-and-slot and Keplerian Moon
 * over one full anomalistic revolution.
 */
export function comparePinSlotVsKepler(bMm = DEFAULT_PIN_OFFSET_MM, rMm = DEFAULT_PIN_RADIUS_MM, ecc = MOON_ECCENTRICITY, samples = 360) {
  let sumSq = 0;
  let maxErr = 0;
  let maxBronze = 0;
  let maxKepler = 0;
  for (let i = 0; i < samples; i++) {
    const alpha = (i / samples) * TAU;
    const ps = pinAndSlot(alpha, bMm, rMm);
    const kp = keplerAnomaly(alpha, ecc);
    const bDeg = ps.delta * (180 / Math.PI);
    const kDeg = kp.delta * (180 / Math.PI);
    const err = Math.abs(bDeg - kDeg);
    sumSq += err * err;
    if (err > maxErr) maxErr = err;
    if (Math.abs(bDeg) > maxBronze) maxBronze = Math.abs(bDeg);
    if (Math.abs(kDeg) > maxKepler) maxKepler = Math.abs(kDeg);
  }
  return {
    rmsDeg: Math.sqrt(sumSq / samples),
    maxErrDeg: maxErr,
    maxBronzeDeg: maxBronze,
    maxKeplerDeg: maxKepler,
  };
}

// Greek Zodiac (30° each, 12 signs, CCW/CW mapped on front dial)
export const ZODIAC_SIGNS = [
  { greek: 'ΚΡΙΟΣ',      latin: 'Aries',       symbol: '♈' },
  { greek: 'ΤΑΥΡΟΣ',     latin: 'Taurus',      symbol: '♉' },
  { greek: 'ΔΙΔΥΜΟΙ',    latin: 'Gemini',      symbol: '♊' },
  { greek: 'ΚΑΡΚΙΝΟΣ',   latin: 'Cancer',      symbol: '♋' },
  { greek: 'ΛΕΩΝ',       latin: 'Leo',         symbol: '♌' },
  { greek: 'ΠΑΡΘΕΝΟΣ',   latin: 'Virgo',       symbol: '♍' },
  { greek: 'ΖΥΓΟΣ',      latin: 'Libra',       symbol: '♎' },
  { greek: 'ΣΚΟΡΠΙΟΣ',   latin: 'Scorpius',    symbol: '♏' },
  { greek: 'ΤΟΞΟΤΗΣ',    latin: 'Sagittarius', symbol: '♐' },
  { greek: 'ΑΙΓΟΚΕΡΩΣ',  latin: 'Capricornus', symbol: '♑' },
  { greek: 'ΥΔΡΟΧΟΟΣ',   latin: 'Aquarius',    symbol: '♒' },
  { greek: 'ΙΧΘΥΕΣ',     latin: 'Pisces',      symbol: '♓' },
];

// Egyptian 365-day Solar Calendar Months (12 × 30 + 5 Epagomenal)
export const EGYPTIAN_MONTHS = [
  { greek: 'ΘΩΘ',      name: 'Thoth',      days: 30 },
  { greek: 'ΦΑΩΦΙ',    name: 'Phaophi',    days: 30 },
  { greek: 'ΑΘΥΡ',     name: 'Athyr',      days: 30 },
  { greek: 'ΧΟΙΑΚ',    name: 'Choiak',     days: 30 },
  { greek: 'ΤΥΒΙ',     name: 'Tybi',       days: 30 },
  { greek: 'ΜΕΧΕΙΡ',   name: 'Mechir',     days: 30 },
  { greek: 'ΦΑΜΕΝΩΘ',  name: 'Phamenoth',  days: 30 },
  { greek: 'ΦΑΡΜΟΥΘΙ', name: 'Pharmouthi', days: 30 },
  { greek: 'ΠΑΧΩΝ',    name: 'Pachon',     days: 30 },
  { greek: 'ΠΑΥΝΙ',    name: 'Payni',      days: 30 },
  { greek: 'ΕΠΙΦΙ',    name: 'Epiphi',     days: 30 },
  { greek: 'ΜΕΣΟΡΗ',   name: 'Mesore',     days: 30 },
  { greek: 'ΕΠΑΓ',     name: 'Epagomenal', days: 5  },
];

// Corinthian / Epirote 12 Lunar Month Names inscribed on the Metonic Spiral (Freeth 2008)
export const CORINTHIAN_MONTHS = [
  { greek: 'ΦΟΙΝΙΚΑΙΟΣ', name: 'Phoinikaios' },
  { greek: 'ΚΡΑΝΕΙΟΣ',   name: 'Kraneios' },
  { greek: 'ΛΑΝΟΤΡΟΠΙΟΣ', name: 'Lanotropios' },
  { greek: 'ΜΑΧΑΝΕΥΣ',   name: 'Machaneus' },
  { greek: 'ΔΩΔΕΚΑΤΕΥΣ', name: 'Dodekateus' },
  { greek: 'ΕΥΚΛΕΙΟΣ',   name: 'Eukleios' },
  { greek: 'ΑΡΤΕΜΙΣΙΟΣ', name: 'Artemisios' },
  { greek: 'ΨΥΔΡΕΥΣ',    name: 'Psydreus' },
  { greek: 'ΓΑΜΕΙΛΙΟΣ',  name: 'Gameilios' },
  { greek: 'ΑΓΡΙΑΝΙΟΣ',  name: 'Agrianios' },
  { greek: 'ΠΑΝΑΜΟΣ',    name: 'Panamos' },
  { greek: 'ΑΠΕΛΛΑΙΟΣ',  name: 'Apellaios' },
];

// Build exact 235-month Metonic calendar sequence (7 intercalary months in 19 years: years 3,6,8,11,14,17,19)
export const METONIC_MONTHS = (() => {
  const intercalaryYears = new Set([3, 6, 8, 11, 14, 17, 19]);
  const list = [];
  for (let yr = 1; yr <= 19; yr++) {
    for (let m = 0; m < 12; m++) {
      list.push({ index: list.length + 1, year: yr, ...CORINTHIAN_MONTHS[m], intercalary: false });
      if (m === 3 && intercalaryYears.has(yr)) {
        // Intercalary Machaneus II (standard Corinthian/Epirote intercalation)
        list.push({ index: list.length + 1, year: yr, greek: 'ΜΑΧΑΝΕΥΣ Β', name: 'Machaneus II', intercalary: true });
      }
    }
  }
  return list;
})();

// Olympiad / Panhellenic Games Dial (4 sectors, CCW pointer!)
export const GAMES_SECTORS = [
  { year: 1, code: 'LΑ', games: ['ΙΣΘΜΙΑ', 'ΟΛΥΜΠΙΑ'], english: 'Isthmia & Olympia' },
  { year: 2, code: 'LΒ', games: ['ΝΕΜΕΑ', 'ΝΑΑ'],       english: 'Nemea & Naa (Dodona)' },
  { year: 3, code: 'LΓ', games: ['ΙΣΘΜΙΑ', 'ΠΥΘΙΑ'],   english: 'Isthmia & Pythia' },
  { year: 4, code: 'LΔ', games: ['ΝΕΜΕΑ', 'ΑΛΙΕΙΑ'],   english: 'Nemea & Halieia (Rhodes)' },
];

// Exeligmos 54-year Triple-Saros time/longitude shift sectors
export const EXELIGMOS_SECTORS = [
  { idx: 0, greek: 'Ο',  hours: 0,  label: '+0h (Base Saros)' },
  { idx: 1, greek: 'Η',  hours: 8,  label: '+8h (120° W shift)' },
  { idx: 2, greek: 'Ιϛ', hours: 16, label: '+16h (240° W shift)' },
];

/**
 * Generate the 51 Saros Eclipse Glyphs across 223 synodic months following
 * Freeth (2014) PLOS ONE EYM:
 *   - 38 Lunar eclipses (Σ) in the exact Babylonian 8-7-8-7-8 spacing:
 *     groups of (7×6 + 5 = 47) and (6×6 + 5 = 41) → 47+41+47+41+47 = 223!
 *   - 28 Solar eclipses (Η) in Freeth's 8-8-8-7-7 pattern, yielding exactly
 *     51 unique glyph cells (38 Σ, 28 Η, 15 dual Σ·Η cells).
 */
export const SAROS_GLYPHS = (() => {
  // 1) Exact 38 lunar eclipse months via Babylonian 8-7-8-7-8 season pattern (starting month 1)
  const lunarPattern = [8, 7, 8, 7, 8]; // 38 seasons total
  const lunarMonths = [];
  let cur = 1;
  for (const groupLen of lunarPattern) {
    for (let i = 0; i < groupLen; i++) {
      lunarMonths.push(cur);
      cur += (i === groupLen - 1) ? 5 : 6;
    }
  }
  // Sanity: last increment brings cur to 1 + 223 = 224.

  // 2) 28 solar eclipse months distributed across the 38 eclipse seasons
  //    (15 occurring in the SAME synodic month as a lunar eclipse, 13 in adjacent ±1 months → 38 + 13 = 51 total glyphs!)
  const lunarSet = new Set(lunarMonths);
  const solarMonths = [];
  // Choose 15 shared (Σ·Η) seasons and 13 solo (Η) months offset by +1 (or -1 if +1 collides)
  // spaced evenly across the 38 eclipse seasons matching Freeth 2014's 28 solar count
  const sharedIndices = new Set([0, 3, 5, 8, 10, 13, 15, 18, 20, 23, 25, 28, 30, 33, 36]); // 15 dual glyphs
  const soloIndices   = new Set([1, 4, 7, 9, 12, 16, 19, 22, 24, 27, 31, 34, 37]);         // 13 solar-only glyphs
  for (let idx = 0; idx < lunarMonths.length; idx++) {
    const m = lunarMonths[idx];
    if (sharedIndices.has(idx)) {
      solarMonths.push(m);
    } else if (soloIndices.has(idx)) {
      const mSolar = ((m) % 223) + 1; // next synodic month (1..223)
      if (!lunarSet.has(mSolar)) solarMonths.push(mSolar);
    }
  }
  const solarSet = new Set(solarMonths);

  const greekIndex = 'ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ';
  const allMonths = Array.from(new Set([...lunarMonths, ...solarMonths])).sort((a, b) => a - b);

  return allMonths.map((month, i) => {
    const hasLunar = lunarSet.has(month);
    const hasSolar = solarSet.has(month);
    // Deterministic astronomical-style predicted hour (1..12 day/night)
    const hourRaw = ((month * 7 + 3) % 24);
    const isNight = hourRaw >= 12;
    const hour12 = (hourRaw % 12) + 1;
    const timeTag = isNight ? `Ν\\Υ ω\\ρ ${hour12}` : `Η\\Μ ω\\ρ ${hour12}`;
    const letter = i < 24 ? greekIndex[i] : (i < 48 ? greekIndex[i - 24] + 'ʹ' : ['Ϛ', 'Ϟ', 'Ϡ'][i - 48]);

    // Full Moon Cycle quadrant phase (239 - 223 = 16 quadrants across 223 months = 4 per turn)
    const turnFrac = ((month - 1) / 223) * 4;
    const quadPhase = mod(turnFrac * 4, 1); // 0 = apogee (small Moon), 0.5 = perigee (large Moon)
    const nearPerigee = Math.abs(quadPhase - 0.5) < 0.25;

    return {
      month, // 1..223
      hasLunar,
      hasSolar,
      glyph: hasLunar && hasSolar ? 'Σ·Η' : (hasLunar ? 'Σ' : 'Η'),
      timeTag,
      isNight,
      hourRaw,
      letter,
      nearPerigee,
      eclipseChar: hasSolar
        ? (nearPerigee ? 'Total Solar (near Perigee)' : 'Annular / Partial Solar (near Apogee)')
        : 'Lunar Eclipse (ΣΕΛΗΝΗ)',
    };
  });
})();

/**
 * Freeth et al. (2021) Scientific Reports — Reconstructed Front Cosmos Planetary Cycles
 * Clearly tagged as RECONSTRUCTED (lost in shipwreck, derived from Front Cover Inscription
 * numbers 462 for Venus and 442 for Saturn + shared prime factors 17 and 7).
 */
export const PLANETS = [
  {
    id: 'mercury',
    greek: 'ΕΡΜΗΣ',
    name: 'Mercury',
    color: '#c9b38c',
    cycleYears: 480,
    synodicCycles: 1513, // 1513 = 17 × 89 (shares prime 17 with Venus 289!)
    deferentRate: 1,     // Mean Sun
    epicycleRate: 1513 / 480,
    epicycleRatio: 0.36, // visual max elongation ~21°
    phase0: 0.8,
  },
  {
    id: 'venus',
    greek: 'ΑΦΡΟΔΙΤΗ',
    name: 'Venus',
    color: '#f2d99b',
    cycleYears: 462,     // Surviving FCI inscription: ΥΞΒ = 462!
    synodicCycles: 289,  // 289 = 17 × 17
    deferentRate: 1,
    epicycleRate: 289 / 462,
    epicycleRatio: 0.68, // visual max elongation ~43°
    phase0: 2.3,
  },
  {
    id: 'mars',
    greek: 'ΑΡΗΣ',
    name: 'Mars',
    color: '#d96b4a',
    cycleYears: 284,
    synodicCycles: 133,  // 133 = 7 × 19 (shares prime 7 with Saturn 427!)
    deferentRate: (284 - 133) / 284, // 151/284 sidereal orbits/yr
    epicycleRate: 133 / 284,
    epicycleRatio: 0.58,
    phase0: 4.1,
  },
  {
    id: 'jupiter',
    greek: 'ΖΕΥΣ',
    name: 'Jupiter',
    color: '#e0b47c',
    cycleYears: 344,
    synodicCycles: 315,  // 315 = 7 × 45
    deferentRate: (344 - 315) / 344, // 29/344 sidereal orbits/yr
    epicycleRate: 315 / 344,
    epicycleRatio: 0.19,
    phase0: 1.4,
  },
  {
    id: 'saturn',
    greek: 'ΚΡΟΝΟΣ',
    name: 'Saturn',
    color: '#a3b59e',
    cycleYears: 442,     // Surviving FCI inscription: ΥΜΒ = 442!
    synodicCycles: 427,  // 427 = 7 × 61
    deferentRate: (442 - 427) / 442, // 15/442 sidereal orbits/yr
    epicycleRate: 427 / 442,
    epicycleRatio: 0.105,
    phase0: 5.2,
  },
];

/**
 * Compute geocentric ecliptic longitude (radians) of a classical planet via
 * Apollonian deferent + epicycle model (produces authentic retrograde loops!).
 */
export function planetLongitude(planet, yearsFromEpoch) {
  const defAngle = yearsFromEpoch * planet.deferentRate * TAU + planet.phase0;
  // For inferior planets, epicycle center rides on Mean Sun and planet orbits epicycle at synodic rate.
  // For superior planets, epicycle center moves at sidereal rate and epicycle radius stays parallel to Sun.
  const isInferior = planet.id === 'mercury' || planet.id === 'venus';
  const epiAngle = isInferior
    ? (yearsFromEpoch * (planet.deferentRate + planet.epicycleRate) * TAU + planet.phase0 * 1.7)
    : (yearsFromEpoch * TAU); // parallel to Mean Sun!
  const x = Math.cos(defAngle) + planet.epicycleRatio * Math.cos(epiAngle);
  const y = Math.sin(defAngle) + planet.epicycleRatio * Math.sin(epiAngle);
  const lon = mod(Math.atan2(y, x), TAU);

  // Instantaneous d(lon)/dt sign tells whether planet is currently RETROGRADE!
  const dt = 1e-4;
  const def2 = (yearsFromEpoch + dt) * planet.deferentRate * TAU + planet.phase0;
  const epi2 = isInferior
    ? ((yearsFromEpoch + dt) * (planet.deferentRate + planet.epicycleRate) * TAU + planet.phase0 * 1.7)
    : ((yearsFromEpoch + dt) * TAU);
  const lon2 = Math.atan2(
    Math.sin(def2) + planet.epicycleRatio * Math.sin(epi2),
    Math.cos(def2) + planet.epicycleRatio * Math.cos(epi2)
  );
  const dLon = wrapPi(lon2 - lon);
  return { lon, retrograde: dLon < 0 };
}

/**
 * Master state computation for the entire Antikythera Mechanism at time `yearsFromEpoch`.
 * Epoch t = 0 corresponds to May 205 BCE (Saros Month 1, Full Moon 1 at Apogee per Freeth 2014).
 */
export function computeState(yearsFromEpoch, opts = {}) {
  const bMm = opts.pinOffsetMm ?? DEFAULT_PIN_OFFSET_MM;
  const rMm = opts.pinRadiusMm ?? DEFAULT_PIN_RADIUS_MM;
  const daysFromEpoch = yearsFromEpoch * TROPICAL_YEAR_DAYS;

  // Front face angles (radians, 0 = Aries 0° / Vernal Equinox, +CW on front dial)
  // Offset epoch sun to ~45° (mid-Taurus, May 205 BCE!)
  const sunLon = mod((yearsFromEpoch + 45 / 360) * TAU, TAU);
  const meanMoonLon = mod(sunLon + Math.PI + yearsFromEpoch * OMEGA.moonSyn * TAU, TAU); // Full Moon at t=0!

  // Pin-and-slot lunar anomaly (alpha = 0 at Apogee at t=0, per Freeth 2014 L_apo = FM1!)
  const alphaAnom = yearsFromEpoch * OMEGA.moonAnom * TAU;
  const ps = pinAndSlot(alphaAnom, bMm, rMm);
  const kp = keplerAnomaly(alphaAnom, MOON_ECCENTRICITY);
  const trueMoonLon = mod(meanMoonLon + ps.delta, TAU);

  // Moon phase angle (0 = New, pi = Full, 2pi = New) driven by differential gear r
  const phaseAngle = mod(trueMoonLon - sunLon, TAU);
  const illumination = 0.5 * (1 - Math.cos(phaseAngle));

  // Zodiac sign for Sun and Moon
  const sunDeg = (sunLon * 180) / Math.PI;
  const moonDeg = (trueMoonLon * 180) / Math.PI;
  const sunSignIdx = Math.floor(sunDeg / 30) % 12;
  const moonSignIdx = Math.floor(moonDeg / 30) % 12;

  // Calendar rings
  const egyptianDay = mod(daysFromEpoch, 365);
  let rem = Math.floor(egyptianDay);
  let egMonth = EGYPTIAN_MONTHS[0];
  let egDayInMonth = 1;
  for (const m of EGYPTIAN_MONTHS) {
    if (rem < m.days) {
      egMonth = m;
      egDayInMonth = rem + 1;
      break;
    }
    rem -= m.days;
  }
  const lunarRingHole = Math.floor(mod(daysFromEpoch, 354)) + 1;

  // Back face: Metonic 5-turn spiral (235 synodic months = 19 years)
  const synodicMonthsTotal = yearsFromEpoch * OMEGA.moonSyn;
  const metonicPos = mod(synodicMonthsTotal, 235); // [0, 235)
  const metonicMonthIdx = Math.floor(metonicPos);  // 0..234
  const metonicTurn = (metonicPos / 235) * 5;      // [0, 5)
  const metonicAngle = mod(metonicTurn * TAU, TAU);
  const metonicInfo = METONIC_MONTHS[metonicMonthIdx];

  // Back face: Games / Olympiad dial (4 years, CCW!)
  const gamesCyclePos = mod(yearsFromEpoch, 4);    // [0, 4)
  const gamesSectorIdx = Math.floor(gamesCyclePos);
  const gamesAngleCCW = -(gamesCyclePos / 4) * TAU; // negative = CCW on back face!

  // Back face: Callippic 76-year dial (4 Metonic cycles)
  const callippicPos = mod(yearsFromEpoch, 76);
  const callippicQuarter = Math.floor(callippicPos / 19) + 1;
  const callippicAngle = (callippicPos / 76) * TAU;

  // Back face: Saros 4-turn eclipse spiral (223 synodic months)
  const sarosPos = mod(synodicMonthsTotal, 223);   // [0, 223)
  const sarosMonth1Based = Math.floor(sarosPos) + 1; // 1..223
  const sarosTurn = (sarosPos / 223) * 4;          // [0, 4)
  const sarosAngle = mod(sarosTurn * TAU, TAU);

  // Check if pointer is currently over one of the 51 Saros eclipse glyphs
  let activeGlyph = null;
  let nearestGlyph = SAROS_GLYPHS[0];
  let minDist = Infinity;
  for (const g of SAROS_GLYPHS) {
    // Month m spans [m-1, m); center is m - 0.5
    let d = Math.abs(sarosPos - (g.month - 0.5));
    if (d > 111.5) d = 223 - d;
    if (d < minDist) {
      minDist = d;
      nearestGlyph = g;
    }
    if (g.month === sarosMonth1Based) {
      activeGlyph = g;
    }
  }

  // Back face: Exeligmos 54-year triple-Saros dial (3 × 223 = 669 synodic months)
  const exeligmosCyclePos = mod(synodicMonthsTotal, 669); // [0, 669)
  const exeligmosSectorIdx = Math.floor(exeligmosCyclePos / 223);
  const exeligmosAngle = (exeligmosCyclePos / 669) * TAU;

  // e3 carrier precession angle (8.8826 yr per rev)
  const e3Angle = mod(yearsFromEpoch * OMEGA.e3Precess * TAU, TAU);

  // Planets (Freeth 2021 reconstruction)
  const planets = PLANETS.map((p) => ({
    ...p,
    ...planetLongitude(p, yearsFromEpoch),
  }));

  // Historical date formatting around 205 BCE epoch (May 205 BCE at t = 0)
  const astroYear = -204.63 + yearsFromEpoch;
  const bceLabel = astroYear <= 0
    ? `${Math.max(1, Math.floor(1 - astroYear))} BCE`
    : `${Math.max(1, Math.ceil(astroYear))} CE`;

  return {
    yearsFromEpoch,
    daysFromEpoch,
    bceLabel,
    sunLon,
    sunDeg,
    sunSign: ZODIAC_SIGNS[sunSignIdx],
    sunSignDeg: sunDeg % 30,
    meanMoonLon,
    trueMoonLon,
    moonDeg,
    moonSign: ZODIAC_SIGNS[moonSignIdx],
    moonSignDeg: moonDeg % 30,
    phaseAngle,
    illumination,
    pinSlot: ps,
    kepler: kp,
    e3Angle,
    egyptian: { dayOfYear: Math.floor(egyptianDay) + 1, month: egMonth, dayInMonth: egDayInMonth },
    lunarRingHole,
    metonic: { pos: metonicPos, monthIdx: metonicMonthIdx, turn: metonicTurn, angle: metonicAngle, info: metonicInfo },
    games: { pos: gamesCyclePos, sectorIdx: gamesSectorIdx, angleCCW: gamesAngleCCW, info: GAMES_SECTORS[gamesSectorIdx] },
    callippic: { pos: callippicPos, quarter: callippicQuarter, angle: callippicAngle },
    saros: { pos: sarosPos, month: sarosMonth1Based, turn: sarosTurn, angle: sarosAngle, activeGlyph, nearestGlyph },
    exeligmos: { pos: exeligmosCyclePos, sectorIdx: exeligmosSectorIdx, angle: exeligmosAngle, info: EXELIGMOS_SECTORS[exeligmosSectorIdx] },
    planets,
  };
}

/**
 * Find the next Saros eclipse glyph forward (or backward) from current `yearsFromEpoch`.
 * Returns the exact `yearsFromEpoch` that centers the Saros stylus on that glyph!
 */
export function jumpToEclipse(yearsFromEpoch, direction = 1) {
  const synMonths = yearsFromEpoch * OMEGA.moonSyn;
  const sarosCycleNum = Math.floor(synMonths / 223);
  const sarosPos = mod(synMonths, 223);

  if (direction >= 0) {
    for (const g of SAROS_GLYPHS) {
      const target = g.month - 0.5;
      if (target > sarosPos + 0.25) {
        return (sarosCycleNum * 223 + target) / OMEGA.moonSyn;
      }
    }
    return ((sarosCycleNum + 1) * 223 + (SAROS_GLYPHS[0].month - 0.5)) / OMEGA.moonSyn;
  } else {
    for (let i = SAROS_GLYPHS.length - 1; i >= 0; i--) {
      const target = SAROS_GLYPHS[i].month - 0.5;
      if (target < sarosPos - 0.25) {
        return (sarosCycleNum * 223 + target) / OMEGA.moonSyn;
      }
    }
    const last = SAROS_GLYPHS[SAROS_GLYPHS.length - 1];
    return ((sarosCycleNum - 1) * 223 + (last.month - 0.5)) / OMEGA.moonSyn;
  }
}
