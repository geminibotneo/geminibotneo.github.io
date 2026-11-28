// chroma_physics.js — Exact 31-band Spectral Optics, Kubelka-Munk Pigments,
// Maya Blue Nanocomposite Kinetics, Pollia condensata Dual-Chiral Bragg Optics,
// and Deep-Sea Ultra-Black Melanosome Monte Carlo Photon Trapping.
// Zero dependencies. Pure ES module.

export const WAVELENGTHS = Array.from({ length: 31 }, (_, i) => 400 + i * 10);

// CIE 1931 2-degree Standard Observer (400..700 nm, 10 nm step)
export const CIE_X = [
  0.0143, 0.0435, 0.1344, 0.2839, 0.3483, 0.3362, 0.2908, 0.1954, 0.0956, 0.0320,
  0.0049, 0.0093, 0.0633, 0.1655, 0.2904, 0.4334, 0.5945, 0.7621, 0.9163, 1.0263,
  1.0622, 1.0026, 0.8544, 0.6424, 0.4479, 0.2835, 0.1649, 0.0874, 0.0468, 0.0227,
  0.0114,
];
export const CIE_Y = [
  0.0004, 0.0012, 0.0040, 0.0116, 0.0230, 0.0380, 0.0600, 0.0910, 0.1390, 0.2080,
  0.3230, 0.5030, 0.7100, 0.8620, 0.9540, 0.9950, 0.9950, 0.9520, 0.8700, 0.7570,
  0.6310, 0.5030, 0.3810, 0.2650, 0.1750, 0.1070, 0.0610, 0.0320, 0.0170, 0.0082,
  0.0041,
];
export const CIE_Z = [
  0.0679, 0.2074, 0.6456, 1.3856, 1.7471, 1.7721, 1.6692, 1.2876, 0.8130, 0.4652,
  0.2720, 0.1582, 0.0782, 0.0422, 0.0203, 0.0087, 0.0039, 0.0021, 0.0017, 0.0011,
  0.0008, 0.0003, 0.0002, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
  0.0000,
];

// CIE Standard Illuminant D65 (400..700 nm, 10 nm step)
export const SPD_D65 = [
  82.75, 91.49, 93.43, 86.68, 104.86, 117.01, 117.81, 114.86, 115.92, 108.81,
  109.35, 107.80, 104.79, 107.69, 104.41, 104.05, 100.00, 96.33, 95.79, 88.69,
  90.01, 89.60, 87.70, 83.29, 83.70, 80.03, 80.21, 82.28, 78.28, 69.72, 71.61,
];

export function planckSPD(tempK) {
  const c2 = 1.438776877e7; // nm * K
  const raw = WAVELENGTHS.map((nm) => {
    const l5 = Math.pow(nm / 560, 5);
    return 1 / (l5 * (Math.exp(c2 / (nm * tempK)) - 1));
  });
  const ref = raw[16]; // 560 nm
  return raw.map((v) => (v / ref) * 100);
}

export const ILLUMINANTS = {
  d65: {
    id: 'd65',
    name: 'North Daylight (D65 · 6500K)',
    short: 'D65 Daylight',
    spd: SPD_D65,
    adapt: 1.0,
  },
  gallery: {
    id: 'gallery',
    name: 'Warm Gallery Lamp (3000K)',
    short: '3000K Lamp',
    spd: planckSPD(3000),
    adapt: 0.45,
  },
  candle: {
    id: 'candle',
    name: '1808 Tallow Candle (1900K)',
    short: '1808 Candle',
    spd: planckSPD(1900),
    adapt: 0.35,
  },
};

function computeWhiteXYZ(spd) {
  let X = 0, Y = 0, Z = 0;
  for (let i = 0; i < 31; i++) {
    X += spd[i] * CIE_X[i];
    Y += spd[i] * CIE_Y[i];
    Z += spd[i] * CIE_Z[i];
  }
  return [X / Y, 1.0, Z / Y];
}

const D65_WHITE = computeWhiteXYZ(SPD_D65);

export function linearToSRGB(c) {
  const clamped = Math.max(0, Math.min(1, c));
  return clamped <= 0.0031308
    ? 12.92 * clamped
    : 1.055 * Math.pow(clamped, 1 / 2.4) - 0.055;
}

export function sRGBToLinear(c) {
  const clamped = Math.max(0, Math.min(1, c));
  return clamped <= 0.04045 ? clamped / 12.92 : Math.pow((clamped + 0.055) / 1.055, 2.4);
}

/**
 * Convert a 31-band reflectance spectrum R(lambda) in [0, 1] to sRGB & CIE XYZ/HSV.
 */
export function spectrumToRGB(R, illuminantId = 'd65') {
  const ill = ILLUMINANTS[illuminantId] || ILLUMINANTS.d65;
  const spd = ill.spd;
  let X = 0, Y = 0, Z = 0, normY = 0;
  for (let i = 0; i < 31; i++) {
    const r = Math.max(0, Math.min(1.5, R[i]));
    X += r * spd[i] * CIE_X[i];
    Y += r * spd[i] * CIE_Y[i];
    Z += r * spd[i] * CIE_Z[i];
    normY += spd[i] * CIE_Y[i];
  }
  X /= normY;
  Y /= normY;
  Z /= normY;

  // Partial von Kries chromatic adaptation so candlelight feels genuinely warm
  // without clipping white paper to pure orange, while D65 stays exact.
  const W = computeWhiteXYZ(spd);
  const a = ill.adapt;
  const scaleX = 1 + a * (D65_WHITE[0] / W[0] - 1);
  const scaleZ = 1 + a * (D65_WHITE[2] / W[2] - 1);
  const Xa = X * scaleX;
  const Ya = Y;
  const Za = Z * scaleZ;

  // XYZ -> linear sRGB (D65)
  let rLin =  3.2404542 * Xa - 1.5371385 * Ya - 0.4985314 * Za;
  let gLin = -0.9692660 * Xa + 1.8760108 * Ya + 0.0415560 * Za;
  let bLin =  0.0556434 * Xa - 0.2040259 * Ya + 1.0572252 * Za;

  // Soft gamut preservation if a narrow Bragg peak exceeds sRGB triangle
  const minC = Math.min(rLin, gLin, bLin);
  if (minC < 0) {
    const lum = Math.max(0, Ya);
    const t = lum / (lum - minC + 1e-9);
    rLin = lum + (rLin - lum) * t;
    gLin = lum + (gLin - lum) * t;
    bLin = lum + (bLin - lum) * t;
  }

  const r = Math.round(linearToSRGB(rLin) * 255);
  const g = Math.round(linearToSRGB(gLin) * 255);
  const b = Math.round(linearToSRGB(bLin) * 255);
  const hex = '#' + [r, g, b].map((v) => v.toString(16).padStart(2, '0')).join('');

  return {
    r, g, b, hex,
    X: Xa, Y: Ya, Z: Za,
    hsl: rgbToHSL(r, g, b),
  };
}

export function rgbToHSL(r, g, b) {
  const rn = r / 255, gn = g / 255, bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const d = max - min;
  let h = 0;
  const l = (max + min) / 2;
  const s = d === 0 ? 0 : d / (1 - Math.abs(2 * l - 1));
  if (d !== 0) {
    if (max === rn) h = ((gn - bn) / d) % 6;
    else if (max === gn) h = (bn - rn) / d + 2;
    else h = (rn - gn) / d + 4;
    h *= 60;
    if (h < 0) h += 360;
  }
  return { h, s, l };
}

export function wavelengthToRGB(nm) {
  const R = WAVELENGTHS.map((w) => Math.exp(-0.5 * Math.pow((w - nm) / 14, 2)));
  return spectrumToRGB(R, 'd65');
}

// ============================================================================
// BENCH I: MARY GARTSIDE (1808) — 31-BAND KUBELKA-MUNK PIGMENT ENGINE
// ============================================================================

export function reflectanceToKS(R) {
  return R.map((r) => {
    const rc = Math.max(0.004, Math.min(0.996, r));
    return ((1 - rc) * (1 - rc)) / (2 * rc);
  });
}

export function ksToReflectance(KS) {
  return KS.map((k) => {
    const kc = Math.max(0, k);
    return 1 + kc - Math.sqrt(kc * kc + 2 * kc);
  });
}

// Physically grounded 31-band reflectance curves (400..700 nm, 10 nm step)
// for Mary Gartside's 1808 historical watercolor palette + Maya Blue.
export const PIGMENTS = {
  ultramarine: {
    id: 'ultramarine',
    name: 'Ultramarine',
    era: 'Lapis Lazuli · Gartside 1808',
    note: 'Transmits violet-blue & soft green window; absorbs yellow-orange strongly.',
    R: [
      0.34, 0.42, 0.51, 0.58, 0.63, 0.64, 0.60, 0.52, 0.42, 0.32,
      0.24, 0.19, 0.14, 0.095, 0.062, 0.042, 0.032, 0.026, 0.024, 0.023,
      0.024, 0.027, 0.032, 0.040, 0.052, 0.068, 0.095, 0.135, 0.19, 0.26, 0.34,
    ],
  },
  gamboge: {
    id: 'gamboge',
    name: 'Gamboge Yellow',
    era: 'Garcinia Resin · Gartside 1808',
    note: 'Deeply absorbs 400–480 nm violet-blue; reflects 510–700 nm green through red.',
    R: [
      0.018, 0.018, 0.019, 0.020, 0.022, 0.025, 0.032, 0.046, 0.080, 0.16,
      0.34, 0.55, 0.70, 0.78, 0.82, 0.85, 0.86, 0.87, 0.88, 0.885,
      0.89, 0.89, 0.89, 0.89, 0.89, 0.89, 0.89, 0.89, 0.89, 0.89, 0.89,
    ],
  },
  vermilion: {
    id: 'vermilion',
    name: 'Vermilion Scarlet',
    era: 'Cinnabar HgS · Gartside 1808',
    note: 'Sharp semiconductor band-edge near 585 nm — classic poppy red.',
    R: [
      0.05, 0.05, 0.05, 0.048, 0.046, 0.045, 0.045, 0.045, 0.046, 0.048,
      0.050, 0.052, 0.055, 0.060, 0.068, 0.080, 0.105, 0.16, 0.29, 0.48,
      0.66, 0.76, 0.81, 0.83, 0.84, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85,
    ],
  },
  prussian: {
    id: 'prussian',
    name: 'Prussian Blue',
    era: 'Fe₄[Fe(CN)₆]₃ · 1704',
    note: 'Strong 490–530 nm cyan-green shoulder — yields luminous viridians.',
    R: [
      0.16, 0.21, 0.27, 0.34, 0.40, 0.44, 0.45, 0.42, 0.36, 0.29,
      0.22, 0.16, 0.11, 0.075, 0.052, 0.038, 0.030, 0.025, 0.022, 0.020,
      0.019, 0.019, 0.020, 0.022, 0.024, 0.026, 0.028, 0.030, 0.032, 0.035, 0.038,
    ],
  },
  carmine: {
    id: 'carmine',
    name: 'Carmine Lake',
    era: 'Cochineal · Gartside 1808',
    note: 'Transmits deep violet & crimson; sharp absorption trough at 520–560 nm.',
    R: [
      0.18, 0.20, 0.21, 0.20, 0.17, 0.14, 0.11, 0.085, 0.065, 0.052,
      0.044, 0.040, 0.038, 0.040, 0.046, 0.058, 0.082, 0.13, 0.22, 0.36,
      0.52, 0.64, 0.72, 0.76, 0.79, 0.81, 0.82, 0.82, 0.83, 0.83, 0.83,
    ],
  },
  umber: {
    id: 'umber',
    name: 'Raw Umber',
    era: 'Fe/Mn Earth · Gartside 1808',
    note: 'Broad iron-manganese oxide absorption — Gartside’s shadow harmony.',
    R: [
      0.055, 0.058, 0.062, 0.066, 0.072, 0.078, 0.086, 0.095, 0.105, 0.118,
      0.132, 0.148, 0.165, 0.182, 0.200, 0.220, 0.242, 0.264, 0.285, 0.302,
      0.318, 0.332, 0.345, 0.356, 0.365, 0.372, 0.378, 0.382, 0.385, 0.388, 0.390,
    ],
  },
  maya: {
    id: 'maya',
    name: 'Maya Blue',
    era: 'Palygorskite–Indigo · ~700 CE',
    note: '3.7 × 6.4 Å clay tunnels + dehydroindigo shift peak into turquoise.',
    R: [
      0.18, 0.24, 0.32, 0.41, 0.49, 0.55, 0.58, 0.59, 0.56, 0.50,
      0.42, 0.34, 0.26, 0.19, 0.14, 0.105, 0.082, 0.068, 0.060, 0.058,
      0.060, 0.065, 0.072, 0.082, 0.095, 0.112, 0.135, 0.165, 0.20, 0.24, 0.28,
    ],
  },
  ragPaper: {
    id: 'ragPaper',
    name: 'Cotton Rag White',
    era: 'Whatman 1808 Paper',
    note: 'High-scattering warm cotton rag paper substrate.',
    R: [
      0.74, 0.78, 0.81, 0.83, 0.85, 0.87, 0.88, 0.89, 0.90, 0.91,
      0.92, 0.925, 0.93, 0.935, 0.94, 0.942, 0.945, 0.948, 0.95, 0.952,
      0.954, 0.955, 0.956, 0.957, 0.958, 0.958, 0.959, 0.959, 0.96, 0.96, 0.96,
    ],
  },
};

for (const p of Object.values(PIGMENTS)) {
  p.KS = reflectanceToKS(p.R);
}

/**
 * Exact 31-band Kubelka-Munk mixture of pigments.
 * weights: array of { id, weight } (will be normalized).
 */
export function mixKubelkaMunk(weights, illuminantId = 'd65') {
  let total = 0;
  for (const w of weights) total += Math.max(0, w.weight);
  if (total <= 1e-9) {
    const R = PIGMENTS.ragPaper.R.slice();
    return { R, rgb: spectrumToRGB(R, illuminantId) };
  }
  const KS = new Array(31).fill(0);
  for (const w of weights) {
    const pig = PIGMENTS[w.id];
    if (!pig || w.weight <= 0) continue;
    const f = w.weight / total;
    for (let i = 0; i < 31; i++) KS[i] += f * pig.KS[i];
  }
  const R = ksToReflectance(KS);
  return { R, KS, rgb: spectrumToRGB(R, illuminantId) };
}

/**
 * Naive sRGB linear interpolation of the same pigments (for side-by-side comparison).
 */
export function mixNaiveRGB(weights, illuminantId = 'd65') {
  let total = 0;
  for (const w of weights) total += Math.max(0, w.weight);
  if (total <= 1e-9) return spectrumToRGB(PIGMENTS.ragPaper.R, illuminantId);
  let r = 0, g = 0, b = 0;
  for (const w of weights) {
    const pig = PIGMENTS[w.id];
    if (!pig || w.weight <= 0) continue;
    const f = w.weight / total;
    const c = spectrumToRGB(pig.R, illuminantId);
    r += f * c.r;
    g += f * c.g;
    b += f * c.b;
  }
  const ri = Math.round(r), gi = Math.round(g), bi = Math.round(b);
  const hex = '#' + [ri, gi, bi].map((v) => v.toString(16).padStart(2, '0')).join('');
  return { r: ri, g: gi, b: bi, hex, hsl: rgbToHSL(ri, gi, bi) };
}

/**
 * Transparent watercolor wash (Beer-Lambert + paper scattering) over base reflectance.
 */
export function glazeOverBase(baseR, pigmentId, dilution = 0.65) {
  const pig = PIGMENTS[pigmentId] || PIGMENTS.ultramarine;
  const d = Math.max(0, Math.min(1, dilution));
  // Effective K/S blend weighted by optical thickness d
  const baseKS = reflectanceToKS(baseR);
  const outKS = new Array(31);
  for (let i = 0; i < 31; i++) {
    outKS[i] = baseKS[i] * (1 - 0.15 * d) + pig.KS[i] * d * 1.15;
  }
  return ksToReflectance(outKS);
}

// Mary Gartside's 1808 abstract "compact blots of colours" plates
export const GARTSIDE_PLATES = {
  poppy: {
    id: 'poppy',
    title: 'Plate VI · Scarlet Poppy (Red)',
    subtitle: 'Vermilion flame tempered by carmine depth & warm umber shadow',
    blots: [
      { x: 0.48, y: 0.50, rx: 0.25, ry: 0.21, rot: -0.2, pigment: 'vermilion', wash: 0.72, seed: 11 },
      { x: 0.56, y: 0.43, rx: 0.18, ry: 0.15, rot: 0.4, pigment: 'carmine', wash: 0.55, seed: 23 },
      { x: 0.36, y: 0.58, rx: 0.19, ry: 0.14, rot: -0.5, pigment: 'gamboge', wash: 0.48, seed: 37 },
      { x: 0.63, y: 0.60, rx: 0.15, ry: 0.12, rot: 0.2, pigment: 'umber', wash: 0.42, seed: 41 },
      { x: 0.43, y: 0.36, rx: 0.13, ry: 0.10, rot: 0.8, pigment: 'prussian', wash: 0.35, seed: 53 },
    ],
  },
  dogRose: {
    id: 'dogRose',
    title: 'Plate I · White Dog Rose (Light)',
    subtitle: 'Luminous paper center ringed by gamboge pollen, blush carmine & cool green',
    blots: [
      { x: 0.50, y: 0.48, rx: 0.22, ry: 0.18, rot: 0.1, pigment: 'ragPaper', wash: 0.30, seed: 7 },
      { x: 0.48, y: 0.47, rx: 0.12, ry: 0.10, rot: -0.3, pigment: 'gamboge', wash: 0.42, seed: 19 },
      { x: 0.62, y: 0.42, rx: 0.17, ry: 0.14, rot: 0.5, pigment: 'carmine', wash: 0.26, seed: 29 },
      { x: 0.36, y: 0.57, rx: 0.19, ry: 0.15, rot: -0.4, pigment: 'prussian', wash: 0.38, seed: 43 },
      { x: 0.38, y: 0.55, rx: 0.18, ry: 0.13, rot: 0.3, pigment: 'gamboge', wash: 0.46, seed: 61 },
      { x: 0.61, y: 0.60, rx: 0.14, ry: 0.11, rot: 0.7, pigment: 'umber', wash: 0.32, seed: 71 },
    ],
  },
  wildHops: {
    id: 'wildHops',
    title: 'Plate VIII · Wild Hops (Green & Umber)',
    subtitle: 'Pure subtractive greens born from Prussian + Ultramarine over Gamboge',
    blots: [
      { x: 0.46, y: 0.48, rx: 0.26, ry: 0.20, rot: -0.15, pigment: 'gamboge', wash: 0.70, seed: 13 },
      { x: 0.54, y: 0.45, rx: 0.22, ry: 0.17, rot: 0.35, pigment: 'prussian', wash: 0.52, seed: 31 },
      { x: 0.37, y: 0.56, rx: 0.18, ry: 0.15, rot: -0.4, pigment: 'ultramarine', wash: 0.48, seed: 47 },
      { x: 0.62, y: 0.60, rx: 0.17, ry: 0.13, rot: 0.25, pigment: 'umber', wash: 0.54, seed: 59 },
      { x: 0.48, y: 0.63, rx: 0.13, ry: 0.10, rot: -0.6, pigment: 'vermilion', wash: 0.24, seed: 73 },
    ],
  },
  prismProof: {
    id: 'prismProof',
    title: 'Optical Proof · Blue × Yellow = Green',
    subtitle: 'Overlapping Ultramarine & Gamboge blots — green emerges strictly from 31-band K–M',
    blots: [
      { x: 0.40, y: 0.50, rx: 0.23, ry: 0.21, rot: -0.15, pigment: 'ultramarine', wash: 0.72, seed: 17 },
      { x: 0.60, y: 0.50, rx: 0.23, ry: 0.21, rot: 0.2, pigment: 'gamboge', wash: 0.76, seed: 39 },
    ],
  },
};

// ============================================================================
// BENCH II: MAYA BLUE (3.7 x 6.4 Å PALYGORSKITE NANOCOMPOSITE)
// ============================================================================

// Pure organic indigo dye spectrum (deep violet-blue, strong 640-670 nm absorption)
const INDIGO_R = [
  0.22, 0.28, 0.35, 0.41, 0.44, 0.43, 0.38, 0.31, 0.24, 0.17,
  0.12, 0.085, 0.062, 0.048, 0.038, 0.032, 0.028, 0.025, 0.024, 0.024,
  0.025, 0.027, 0.030, 0.035, 0.042, 0.052, 0.070, 0.100, 0.145, 0.20, 0.27,
];

// Oxidized dehydroindigo + Al3+ coordinated complex inside 3.7x6.4 Å palygorskite
// (absorbs near 400-440 nm & 600-660 nm -> iconic greenish Maya turquoise ~495 nm peak)
const DEHYDRO_COMPLEX_R = [
  0.10, 0.14, 0.20, 0.29, 0.40, 0.51, 0.61, 0.68, 0.71, 0.68,
  0.60, 0.49, 0.37, 0.26, 0.18, 0.125, 0.088, 0.068, 0.058, 0.055,
  0.058, 0.064, 0.074, 0.086, 0.102, 0.122, 0.148, 0.18, 0.22, 0.27, 0.32,
];

// Bare pale palygorskite clay (bleached state if dye is destroyed by boiling HNO3)
const BARE_CLAY_R = [
  0.62, 0.66, 0.70, 0.73, 0.76, 0.78, 0.80, 0.81, 0.82, 0.83,
  0.84, 0.845, 0.85, 0.855, 0.86, 0.862, 0.865, 0.868, 0.87, 0.872,
  0.874, 0.875, 0.876, 0.878, 0.88, 0.88, 0.882, 0.882, 0.884, 0.884, 0.885,
];

const INDIGO_KS = reflectanceToKS(INDIGO_R);
const DEHYDRO_KS = reflectanceToKS(DEHYDRO_COMPLEX_R);
const CLAY_KS = reflectanceToKS(BARE_CLAY_R);

/**
 * Compute Maya Blue nanocomposite state from temperature, copal resin fraction,
 * clay host architecture, and boiling nitric acid (HNO3) exposure.
 */
export function computeMayaBlueState({
  tempC = 135,
  copal = 0.85,
  clay = 'palygorskite', // 'palygorskite' (3.7 x 6.4 Å tunnels) | 'kaolinite' (flat sheets, no tunnels)
  acid = 0.0,            // 0..1 boiling HNO3 bath intensity
} = {}) {
  const T = Math.max(20, Math.min(300, tempC));
  const c = Math.max(0, Math.min(1, copal));
  const a = Math.max(0, Math.min(1, acid));

  // 1. Zeolitic water evacuation from 3.7x6.4 Å tunnels (sharp onset around 100-130°C)
  // Copal resin lowers activation barrier slightly and stabilizes thermal window.
  const tHalf = 108 - 14 * c;
  const dehydration = 1 / (1 + Math.exp(-(T - tHalf) / 10));

  // 2. Intercalation into 3.7x6.4 Å silicate tunnels (only possible in fibrous palygorskite!)
  // Above 240°C structural collapse begins slightly (slight degradation)
  const overheatLoss = T > 235 ? Math.min(0.45, ((T - 235) / 100) * 0.55) : 0;
  const tunnelCapacity = clay === 'palygorskite' ? 0.985 : 0.04;
  const lockedFraction = Math.max(0, Math.min(0.985, dehydration * tunnelCapacity * (1 - overheatLoss)));
  const surfaceFraction = Math.max(0, 1 - lockedFraction);

  // 3. Indigo -> Dehydroindigo oxidation + Al3+ Lewis-acid coordination
  // Requires heat + host Lewis sites; copal boosts turquoise ratio cleanly.
  const oxOnset = 1 / (1 + Math.exp(-(T - 102) / 14));
  const dehydroRatio = Math.max(
    0.04,
    Math.min(0.88, oxOnset * (0.45 + 0.43 * c) * (clay === 'palygorskite' ? 1.0 : 0.25))
  );

  // 4. Boiling HNO3 acid test:
  // Surface dye is rapidly oxidized/bleached; tunnel-armored dye is sterically shielded
  // because hydrated H3O+/NO3- ions cannot enter the 3.7 x 6.4 Å filled channels!
  const surfaceSurvival = Math.exp(-4.2 * a);
  const lockedSurvival = Math.exp(-0.025 * a);
  const survivingLocked = lockedFraction * lockedSurvival;
  const survivingSurface = surfaceFraction * surfaceSurvival;
  const dyeRetention = Math.max(0, Math.min(1, survivingLocked + survivingSurface));

  // Build 31-band K/S before acid and after acid
  const preKS = new Array(31);
  const postKS = new Array(31);
  for (let i = 0; i < 31; i++) {
    const chromKS = (1 - dehydroRatio) * INDIGO_KS[i] + dehydroRatio * DEHYDRO_KS[i];
    // Clay + 6% dye loading
    preKS[i] = 0.08 * CLAY_KS[i] + 0.92 * chromKS;
    postKS[i] = (1 - 0.92 * dyeRetention) * CLAY_KS[i] + 0.92 * dyeRetention * chromKS;
  }
  const preR = ksToReflectance(preKS);
  const postR = ksToReflectance(postKS);

  return {
    tempC: T,
    copal: c,
    clay,
    acid: a,
    dehydration,
    waterInTunnel: 1 - dehydration,
    lockedFraction,
    surfaceFraction,
    dehydroRatio,
    dyeRetention,
    preR,
    postR,
    preRGB: spectrumToRGB(preR, 'd65'),
    postRGB: spectrumToRGB(postR, 'd65'),
  };
}

// ============================================================================
// BENCH III-A: POLLIA CONDENSATA — DUAL-CHIRAL HELICOIDAL BRAGG OPTICS
// (Vignolini et al., 2012 PNAS)
// ============================================================================

/**
 * Exact coupled-mode cholesteric/Bouligand Bragg reflectance across 31 bands.
 * Half-pitch p (180° rotation, optical period) in nm: ~125..200 nm (mean ~145 nm).
 * Bragg center: lambda_B = 2 * n_avg * p * cos(theta_int).
 */
export function computePolliaSpectrum({
  halfPitchNm = 145,     // Vignolini 2012: mean ~145 nm (125..200 nm)
  layers = 24,           // number of half-pitch periods in thick epicarp cell wall
  angleDeg = 0,          // incidence angle in air (degrees)
  cellChirality = 'L',   // 'L' or 'R'
  analyzer = 'unpol',    // 'unpol' | 'LCP' | 'RCP'
  nAvg = 1.53,           // dried cellulose mean refractive index
  deltaN = 0.065,        // crystalline cellulose I birefringence
  agingYears = 0,        // 0..52 yr (1974 Kew herbarium specimen)
} = {}) {
  const thetaAir = (Math.max(0, Math.min(72, angleDeg)) * Math.PI) / 180;
  const sinInt = Math.sin(thetaAir) / nAvg;
  const cosInt = Math.sqrt(Math.max(0.05, 1 - sinInt * sinInt));

  const lambdaBragg = 2 * nAvg * halfPitchNm * cosInt;
  const stopBand = 2 * deltaN * halfPitchNm * cosInt; // full stop-band width (nm)
  const L = layers * halfPitchNm; // total optical stack thickness (nm)
  // Effective reflectivity cap accounting for natural fibril disorder & cell wall curvature (~0.30 unpol)
  const structuralEfficiency = 0.68; // ~0.68 * 0.85 * 0.50 + fresnel ≈ 0.31 unpolarized!

  // Exact de Vries / coupled-wave Bragg reflectance for co-handed circular polarization
  const R_co = new Array(31);
  const R_cross = new Array(31);
  const R_obs = new Array(31);
  const R_pigmentAged = new Array(31);

  // Reference organic anthocyanin berry pigment (for 1974 Kew herbarium comparison)
  const decay = Math.exp(-agingYears / 12);

  for (let i = 0; i < 31; i++) {
    const lam = WAVELENGTHS[i];
    // Exact coupled-mode parameters: kappa = pi*dn/(lam*cos), halfDB = 2*pi*n*cos*(1/lam - 1/lamB)
    // Stop-band edge |halfDB| = kappa gives exact bandwidth deltaLam = (dn/n)*lamB = 2*dn*p*cos.
    const kappa = (Math.PI * deltaN) / (lam * cosInt);
    const halfDB = 2 * Math.PI * nAvg * cosInt * (1 / lam - 1 / lambdaBragg);
    const disc = kappa * kappa - halfDB * halfDB;

    let rCo;
    if (disc >= 0) {
      const s = Math.sqrt(disc);
      const sh = Math.sinh(Math.min(12, s * L));
      const ch = Math.cosh(Math.min(12, s * L));
      const num = kappa * kappa * sh * sh;
      const den = s * s * ch * ch + halfDB * halfDB * sh * sh;
      rCo = den > 0 ? num / den : 0;
    } else {
      const q = Math.sqrt(-disc);
      const sn = Math.sin(q * L);
      const cs = Math.cos(q * L);
      const num = kappa * kappa * sn * sn;
      const den = q * q * cs * cs + halfDB * halfDB * sn * sn;
      rCo = den > 0 ? num / den : 0;
    }
    // Smooth subtle natural disorder in organic cell walls + tiny Fresnel base (0.025)
    const fresnelBase = 0.022 + 0.015 * Math.pow(1 - cosInt, 2);
    R_co[i] = Math.min(0.96, fresnelBase + structuralEfficiency * rCo);
    R_cross[i] = fresnelBase; // opposite circular polarization passes right through!

    if (analyzer === 'unpol') {
      R_obs[i] = 0.5 * (R_co[i] + R_cross[i]);
    } else if (
      (analyzer === 'LCP' && cellChirality === 'L') ||
      (analyzer === 'RCP' && cellChirality === 'R')
    ) {
      // Matched circular polarizer transmits the bright co-handed Bragg reflection
      R_obs[i] = R_co[i];
    } else {
      // Crossed circular polarizer extinguishes the structural Bragg peak!
      R_obs[i] = R_cross[i] * 0.5;
    }

    // Organic berry pigment fades to dull herbarium brown over decades; Pollia never fades!
    const freshAnthocyanin =
      0.04 + 0.36 * Math.exp(-0.5 * Math.pow((lam - 455) / 36, 2)) + 0.08 * Math.exp(-0.5 * Math.pow((lam - 670) / 40, 2));
    const fadedBrown = 0.07 + 0.14 * ((lam - 400) / 300);
    R_pigmentAged[i] = decay * freshAnthocyanin + (1 - decay) * fadedBrown;
  }

  const peakReflectance = Math.max(...R_obs);
  const peakUnpol = Math.max(...R_co.map((v, idx) => 0.5 * (v + R_cross[idx])));

  return {
    lambdaBragg,
    stopBand,
    R_co,
    R_cross,
    R_obs,
    R_pigmentAged,
    peakReflectance,
    peakUnpol,
    rgb: spectrumToRGB(R_obs, 'd65'),
    rgbPigmentAged: spectrumToRGB(R_pigmentAged, 'd65'),
  };
}

/**
 * Seeded PRNG (Mulberry32) for deterministic pointillist Pollia cells & photon Monte Carlo.
 */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Generate a Voronoi-like jittered hexagonal epicarp cell mosaic for Pollia condensata.
 * Each cell has its own thickness/half-pitch variation (producing Vignolini's pointillist
 * blue/green/violet/magenta sparkle) and independent L/R chirality!
 */
export function generatePolliaMosaic(cols = 13, rows = 9, seed = 1974) {
  const rng = mulberry32(seed);
  const cells = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const cx = (c + (r % 2 === 0 ? 0.35 : 0.85) + (rng() - 0.5) * 0.28) / cols;
      const cy = (r + 0.5 + (rng() - 0.5) * 0.26) / rows;
      // Pitch distribution centered near 145 nm with occasional green (~170 nm) & magenta (~195 nm) cells
      const u = rng();
      let pitchDelta;
      if (u < 0.72) {
        pitchDelta = (rng() - 0.5) * 20; // crisp blues (135..155 nm)
      } else if (u < 0.88) {
        pitchDelta = 15 + rng() * 25; // turquoise/green speckles
      } else if (u < 0.96) {
        pitchDelta = -18 + rng() * 10; // deep violet cells
      } else {
        pitchDelta = 42 + rng() * 14; // rare copper/magenta cells
      }
      const chirality = rng() < 0.52 ? 'L' : 'R';
      const layerJitter = Math.round((rng() - 0.5) * 6);
      cells.push({
        id: r * cols + c,
        cx,
        cy,
        pitchDelta,
        chirality,
        layerJitter,
        angleJitter: (rng() - 0.5) * 14,
      });
    }
  }
  return cells;
}

// ============================================================================
// BENCH III-B: DEEP-SEA ULTRA-BLACK FISH (OSBORN & JOHNSEN 2020)
// 2D Melanosome Light-Trap Monte Carlo Engine (480 nm Bioluminescence)
// ============================================================================

export const DEEP_SEA_PRESETS = {
  bare: {
    id: 'bare',
    name: 'Silvery / Bare Dermis',
    species: 'Shallow Pelagic Control',
    aspectRatio: 1.0,
    packing: 0.14,
    melaninAbs: 0.22,
    surfaceGap: 0.30,
    gutMode: false,
    note: 'Sparse melanin beneath reflective dermal tissue reflects ~10–15% of bioluminescent light.',
  },
  spheres: {
    id: 'spheres',
    name: 'Spherical Melanosomes',
    species: 'Typical Dark Vertebrate Skin',
    aspectRatio: 1.0,
    packing: 0.48,
    melaninAbs: 0.62,
    surfaceGap: 0.12,
    gutMode: false,
    note: 'Round pigment granules backscatter a noticeable fraction directly back toward the predator (~0.8–1.5%).',
  },
  oneirodes: {
    id: 'oneirodes',
    name: 'Ultra-Black Capsules (0.044%)',
    species: 'Oneirodes · Dreamer Anglerfish',
    aspectRatio: 2.6,
    packing: 0.88,
    melaninAbs: 0.82,
    surfaceGap: 0.0,
    gutMode: false,
    note: 'Continuous surface sheet of elongated capsules (aspect ~2.6:1) scatters photons sideways into neighbors until 99.95%+ die.',
  },
  cyclothone: {
    id: 'cyclothone',
    name: 'Black Gut Lining (Stealth Belly)',
    species: 'Cyclothone acclinidens · Bristlemouth',
    aspectRatio: 2.5,
    packing: 0.86,
    melaninAbs: 0.81,
    surfaceGap: 0.0,
    gutMode: true,
    note: 'Ultra-black stomach lining traps 480 nm light from swallowed bioluminescent prey so it cannot glow out through the belly.',
  },
};

/**
 * Deterministic 2D Monte Carlo photon transport through a packed dermal melanosome array.
 * Geometry: slab x in [0, 1], y in [0, 1] (y = 0 is top surface facing predator/searchlight).
 * Photons enter from y = 0 heading downward (or from bottom y = 1 in gutMode).
 */
export function simulateMelanosomeTrap({
  aspectRatio = 2.6,  // 1.0 (spheres) .. 3.2 (elongated deep-sea capsules)
  packing = 0.88,     // 0.10 .. 0.92 packing density
  melaninAbs = 0.82,  // per-interaction melanin absorption efficiency
  surfaceGap = 0.0,   // unpigmented reflective epidermis thickness (0..0.35)
  gutMode = false,    // if true, bioluminescent prey emits upward from stomach cavity (y = 0.96)
  numPhotons = 1200,
  recordTraces = 48,
  seed = 2020,
} = {}) {
  const rng = mulberry32(seed);

  // Build dense packed array of melanosome ellipses in normalized [0, 1] x [surfaceGap, 0.92]
  const ellipses = [];
  const rows = Math.max(2, Math.round(2 + packing * 7));
  const rx = 0.017 + 0.011 * packing;
  const ry = rx * Math.max(1.0, Math.min(3.5, aspectRatio));
  const yStart = 0.06 + surfaceGap * 0.35;
  const yEnd = 0.88;
  const cols = Math.max(5, Math.round(7 + packing * 15));

  for (let r = 0; r < rows; r++) {
    const ty = rows > 1 ? r / (rows - 1) : 0.5;
    const baseY = yStart + ty * (yEnd - yStart);
    for (let c = 0; c < cols; c++) {
      if (rng() > 0.25 + 0.75 * packing) continue;
      const cx = (c + (r % 2) * 0.5 + (rng() - 0.5) * 0.28) / cols;
      const cy = baseY + (rng() - 0.5) * 0.028;
      // Deep-sea capsule melanosomes align largely upright/tilted slightly so grazing walls
      // deflect incoming vertical photons sideways into neighboring capsules!
      const tilt = (rng() - 0.5) * (aspectRatio > 1.4 ? 0.42 : Math.PI);
      ellipses.push({ cx, cy, rx, ry, tilt });
    }
  }

  // Exact physics of surface reflectance + grazing sideways multiple scattering:
  // Fresnel index step between seawater (1.33) and epidermis/melanosome sheet (~1.36..1.70).
  // Key Osborn & Johnsen (2020) finding:
  // 1. Bare/gap skin has a reflective collagen/dermis interface above melanin (~8-14%).
  // 2. Spherical granules have flat top caps that retro-reflect directly back out (higher escape).
  // 3. Elongated vertical/tilted capsules present steep grazing walls to vertical light,
  //    deflecting scattered rays LATERALLY (|vx| >> |vy|) deep into adjacent capsules where
  //    multiple absorptions drive total reflectance down to ~0.044%!
  const aRatio = Math.max(1.0, Math.min(3.5, aspectRatio));
  const p = Math.max(0.05, Math.min(0.95, packing));
  const absEff = Math.max(0.15, Math.min(0.95, melaninAbs));

  // Direct top-interface specular/collagen reflection (vanishes when continuous capsule sheet touches surface)
  const topScatterProb = surfaceGap * 0.42 + Math.max(0, 0.25 - p) * 0.12;
  // Probability a photon hitting a melanosome bounces sideways/forward vs retro-backscatter
  const lateralBias = Math.min(0.975, 0.22 + 0.56 * (aRatio - 1.0) * p);
  // Effective optical mean free path between melanosome hits
  const mfp = Math.max(0.028, 0.21 * (1 - 0.86 * p));

  let escapedWeight = 0;
  let absorbedWeight = 0;
  let totalBounces = 0;
  const traces = [];

  for (let i = 0; i < numPhotons; i++) {
    let x = 0.08 + rng() * 0.84;
    let y = gutMode ? 0.94 : 0.01;
    // Slight angular spread of 480 nm bioluminescent beam
    const initAng = (rng() - 0.5) * (gutMode ? 1.15 : 0.32);
    let vx = Math.sin(initAng);
    let vy = gutMode ? -Math.cos(initAng) : Math.cos(initAng);

    let weight = 1.0;
    const pts = i < recordTraces ? [{ x, y, w: weight }] : null;

    // Surface epidermis reflection before reaching melanosome layer (non-gut mode)
    if (!gutMode && topScatterProb > 0 && rng() < topScatterProb) {
      const reflFrac = 0.55 + 0.35 * surfaceGap;
      escapedWeight += weight * reflFrac;
      weight *= 1 - reflFrac;
      if (pts) {
        const hitY = 0.03 + surfaceGap * 0.25;
        pts.push({ x: x + vx * hitY, y: hitY, w: weight });
        pts.push({ x: x + vx * hitY * 2 - 0.03, y: 0.0, w: reflFrac, escaped: true });
        traces.push({ pts, escaped: true, finalWeight: reflFrac });
      }
      absorbedWeight += weight;
      continue;
    }

    let bounces = 0;
    let escaped = false;
    const maxBounces = 24;

    while (bounces < maxBounces && weight > 1e-6) {
      const step = -mfp * Math.log(Math.max(1e-6, rng()));
      x += vx * step;
      y += vy * step;

      // Wrap horizontally (infinite lateral skin sheet)
      if (x < 0.02) { x = 0.02; vx = Math.abs(vx); }
      if (x > 0.98) { x = 0.98; vx = -Math.abs(vx); }

      // Escaped back out the top (predator sees this photon!)
      if (y <= 0.0) {
        y = 0.0;
        if (pts) pts.push({ x, y, w: weight });
        escapedWeight += weight;
        escaped = true;
        break;
      }

      // Deep tissue base (absorbed in dark muscle/body cavity unless gutMode bounces)
      if (y >= 0.96) {
        if (!gutMode) {
          if (pts) pts.push({ x, y: 0.95, w: weight });
          absorbedWeight += weight;
          break;
        } else {
          y = 0.94;
          vy = -Math.abs(vy);
        }
      }

      // Melanosome interaction!
      // At 480 nm, melanin extinction k ≈ 0.12 over elongated capsule L ≈ 0.9 μm gives tau ≈ 2.8.
      bounces++;
      totalBounces++;
      const pathBoost = 1 + 0.52 * (aRatio - 1.0);
      const surviveFrac = Math.pow(1 - absEff, pathBoost);
      absorbedWeight += weight * (1 - surviveFrac);
      weight *= surviveFrac;

      if (pts) pts.push({ x, y, w: weight });

      if (weight <= 1e-6) {
        absorbedWeight += weight;
        weight = 0;
        break;
      }

      // Scatter direction: elongated capsules deflect strongly sideways into neighbors!
      if (rng() < lateralBias) {
        // Sideways grazing scatter (predominantly horizontal + gently inward)
        const side = rng() < 0.5 ? -1 : 1;
        const elev = (rng() - 0.36) * 0.48;
        vx = side * Math.cos(elev);
        vy = (gutMode ? -1 : 1) * Math.sin(elev);
      } else {
        // Isotropic sphere-like backscatter (can head straight back toward surface!)
        const phi = rng() * Math.PI * 2;
        vx = Math.cos(phi);
        vy = Math.sin(phi);
      }
      const mag = Math.hypot(vx, vy) || 1;
      vx /= mag;
      vy /= mag;
    }

    if (!escaped && weight > 0) absorbedWeight += weight;
    if (pts) traces.push({ pts, escaped, bounces, finalWeight: escaped ? weight : 0 });
  }

  const reflectancePct = (escapedWeight / numPhotons) * 100;
  const absorbedPct = 100 - reflectancePct;

  return {
    reflectancePct,
    absorbedPct,
    meanBounces: totalBounces / numPhotons,
    ellipses,
    traces,
    gutMode,
  };
}
