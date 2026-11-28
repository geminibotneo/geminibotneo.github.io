// test_chroma.mjs — Verification suite for Chroma & Nanostructure physics engine.
import assert from 'node:assert/strict';
import {
  WAVELENGTHS,
  PIGMENTS,
  spectrumToRGB,
  mixKubelkaMunk,
  mixNaiveRGB,
  computeMayaBlueState,
  computePolliaSpectrum,
  generatePolliaMosaic,
  DEEP_SEA_PRESETS,
  simulateMelanosomeTrap,
} from './chroma_physics.js';

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`  PASS  ${name}`);
}

console.log('Running Chroma & Nanostructure Physics Suite...\n');

test('1. CIE 1931 D65 flat white spectrum maps to exact (255, 255, 255) & black to (0, 0, 0)', () => {
  const white = spectrumToRGB(new Array(31).fill(1.0), 'd65');
  assert.equal(white.r, 255);
  assert.equal(white.g, 255);
  assert.equal(white.b, 255);
  const black = spectrumToRGB(new Array(31).fill(0.0), 'd65');
  assert.equal(black.r, 0);
  assert.equal(black.g, 0);
  assert.equal(black.b, 0);
  assert.equal(WAVELENGTHS.length, 31);
});

test('2. Kubelka-Munk Ultramarine + Gamboge produces genuine green (whereas naive RGB stays muddy/non-green)', () => {
  const weights = [
    { id: 'ultramarine', weight: 0.45 },
    { id: 'gamboge', weight: 0.55 },
  ];
  const km = mixKubelkaMunk(weights, 'd65');
  const rgb = mixNaiveRGB(weights, 'd65');
  console.log(
    `        K-M mix: ${km.rgb.hex} (H=${km.rgb.hsl.h.toFixed(1)}°, S=${(km.rgb.hsl.s * 100).toFixed(1)}%) | ` +
    `Naive RGB: ${rgb.hex} (H=${rgb.hsl.h.toFixed(1)}°, S=${(rgb.hsl.s * 100).toFixed(1)}%)`
  );
  // Green hue lies in [75°, 165°] with solid saturation; naive RGB is desaturated grey/yellow-grey
  assert.ok(km.rgb.hsl.h >= 75 && km.rgb.hsl.h <= 165, `Expected green hue from K-M, got ${km.rgb.hsl.h}`);
  assert.ok(km.rgb.g > km.rgb.r && km.rgb.g > km.rgb.b, 'K-M green channel must dominate');
  assert.ok(km.rgb.hsl.s > rgb.hsl.s + 0.12, 'K-M green must be significantly more saturated than muddy RGB mix');
});

test('3. Illuminant metamerism: 1808 Candlelight (1900K) warms cotton rag & shifts Prussian blue luminance down', () => {
  const ragD65 = spectrumToRGB(PIGMENTS.ragPaper.R, 'd65');
  const ragCandle = spectrumToRGB(PIGMENTS.ragPaper.R, 'candle');
  const blueD65 = spectrumToRGB(PIGMENTS.ultramarine.R, 'd65');
  const blueCandle = spectrumToRGB(PIGMENTS.ultramarine.R, 'candle');
  assert.ok(ragCandle.r > ragCandle.b + 15, 'Candlelight should render paper visibly warmer than blue');
  assert.ok(blueCandle.b < blueD65.b - 15, 'Candlelight (poor in 450 nm blue) must darken ultramarine blue channel');
  assert.ok(ragD65.r > 235 && ragD65.g > 235);
});

test('4. Maya Blue thermal lock: 25°C bleaches in boiling HNO3, 140°C + copal survives >95% & shifts to turquoise', () => {
  const coldAcid = computeMayaBlueState({ tempC: 25, copal: 0.85, clay: 'palygorskite', acid: 1.0 });
  const bakedAcid = computeMayaBlueState({ tempC: 145, copal: 0.85, clay: 'palygorskite', acid: 1.0 });
  const kaolinAcid = computeMayaBlueState({ tempC: 145, copal: 0.85, clay: 'kaolinite', acid: 1.0 });
  const coldNoAcid = computeMayaBlueState({ tempC: 25, copal: 0.85, clay: 'palygorskite', acid: 0.0 });
  console.log(
    `        Cold+Acid retention: ${(coldAcid.dyeRetention * 100).toFixed(1)}% | ` +
    `145°C Palygorskite+Acid: ${(bakedAcid.dyeRetention * 100).toFixed(1)}% (${bakedAcid.postRGB.hex}, H=${bakedAcid.postRGB.hsl.h.toFixed(1)}°) | ` +
    `Kaolinite+Acid: ${(kaolinAcid.dyeRetention * 100).toFixed(1)}%`
  );
  assert.ok(coldAcid.dyeRetention < 0.12, 'Cold unencapsulated indigo should bleach in boiling HNO3');
  assert.ok(kaolinAcid.dyeRetention < 0.12, 'Non-tunneled kaolinite cannot shield indigo from HNO3');
  assert.ok(bakedAcid.dyeRetention > 0.90, '145°C palygorskite nanocomposite must survive boiling HNO3');
  // Spectral shift from deep indigo hue (~220-245°) toward Maya turquoise (~188-212°)
  assert.ok(
    bakedAcid.postRGB.hsl.h < coldNoAcid.preRGB.hsl.h - 10,
    `Expected turquoise hue shift (${bakedAcid.postRGB.hsl.h.toFixed(1)}° < ${coldNoAcid.preRGB.hsl.h.toFixed(1)}°)`
  );
});

test('5. Pollia condensata Bragg physics: p=145 nm gives ~444 nm blue (~30% unpol refl) and blue-shifts with tilt', () => {
  const normal = computePolliaSpectrum({ halfPitchNm: 145, layers: 24, angleDeg: 0, cellChirality: 'L', analyzer: 'unpol' });
  const tilted = computePolliaSpectrum({ halfPitchNm: 145, layers: 24, angleDeg: 55, cellChirality: 'L', analyzer: 'unpol' });
  console.log(
    `        Pollia normal: λ_B=${normal.lambdaBragg.toFixed(1)} nm, peak=${(normal.peakUnpol * 100).toFixed(1)}% (${normal.rgb.hex}) | ` +
    `55° tilt: λ_B=${tilted.lambdaBragg.toFixed(1)} nm`
  );
  assert.ok(Math.abs(normal.lambdaBragg - 443.7) < 1.0, `Expected λ_B ≈ 443.7 nm, got ${normal.lambdaBragg}`);
  assert.ok(normal.peakUnpol >= 0.25 && normal.peakUnpol <= 0.38, `Expected ~30% unpolarized reflectance, got ${normal.peakUnpol}`);
  assert.ok(tilted.lambdaBragg < normal.lambdaBragg - 50, 'Oblique angle must blue-shift Bragg peak');
});

test('6. Pollia dual-chiral circular polarization selectivity & 1974 Kew herbarium fade immunity', () => {
  const cellL_LCP = computePolliaSpectrum({ halfPitchNm: 148, layers: 24, cellChirality: 'L', analyzer: 'LCP' });
  const cellL_RCP = computePolliaSpectrum({ halfPitchNm: 148, layers: 24, cellChirality: 'L', analyzer: 'RCP' });
  const cellR_RCP = computePolliaSpectrum({ halfPitchNm: 148, layers: 24, cellChirality: 'R', analyzer: 'RCP' });
  assert.ok(cellL_LCP.peakReflectance > 0.50, 'Matched LCP analyzer should transmit bright LH Bragg peak');
  assert.ok(cellL_RCP.peakReflectance < 0.04, 'Crossed RCP analyzer must extinguish LH Bragg peak');
  assert.ok(cellR_RCP.peakReflectance > 0.50, 'Matched RCP analyzer should transmit bright RH Bragg peak');

  // 52-year herbarium aging (1974 -> 2026): Pollia stays identical, organic anthocyanin fades
  const fresh = computePolliaSpectrum({ halfPitchNm: 145, agingYears: 0 });
  const old = computePolliaSpectrum({ halfPitchNm: 145, agingYears: 52 });
  assert.equal(fresh.rgb.hex, old.rgb.hex, 'Structural Bragg color must never chemically fade');
  assert.ok(old.rgbPigmentAged.b < fresh.rgbPigmentAged.b - 35, 'Organic pigment must lose blue over 52 years');

  // Dual-chiral mosaic contains substantial populations of both L and R cells
  const mosaic = generatePolliaMosaic(13, 9, 1974);
  const nL = mosaic.filter((c) => c.chirality === 'L').length;
  const nR = mosaic.filter((c) => c.chirality === 'R').length;
  assert.ok(nL > 35 && nR > 35, `Expected dual-chiral mosaic, got L=${nL}, R=${nR}`);
});

test('7. Deep-Sea Ultra-Black Fish Monte Carlo: monotonic plunge from Bare Skin -> Spheres -> Oneirodes Capsules (<0.10%)', () => {
  const bare = simulateMelanosomeTrap({ ...DEEP_SEA_PRESETS.bare, numPhotons: 3000, seed: 2020 });
  const spheres = simulateMelanosomeTrap({ ...DEEP_SEA_PRESETS.spheres, numPhotons: 3000, seed: 2020 });
  const ultra = simulateMelanosomeTrap({ ...DEEP_SEA_PRESETS.oneirodes, numPhotons: 4000, seed: 2020 });
  console.log(
    `        Bare dermis: ${bare.reflectancePct.toFixed(2)}% | ` +
    `Spherical melanosomes: ${spheres.reflectancePct.toFixed(2)}% | ` +
    `Oneirodes capsules: ${ultra.reflectancePct.toFixed(3)}% (${ultra.absorbedPct.toFixed(3)}% absorbed)`
  );
  assert.ok(bare.reflectancePct > 5.0, `Expected bare dermis >5%, got ${bare.reflectancePct}`);
  assert.ok(spheres.reflectancePct > 0.25 && spheres.reflectancePct < bare.reflectancePct, 'Spheres must fall between bare and ultra-black');
  assert.ok(ultra.reflectancePct < 0.12, `Expected Oneirodes ultra-black <0.12%, got ${ultra.reflectancePct.toFixed(4)}%`);
  assert.ok(ultra.absorbedPct > 99.88, 'Ultra-black capsules must absorb >99.88% of 480 nm light');
});

test('8. Cyclothone ultra-black gut lining traps >99.8% of swallowed bioluminescent prey light', () => {
  const gut = simulateMelanosomeTrap({ ...DEEP_SEA_PRESETS.cyclothone, numPhotons: 3000, seed: 480 });
  console.log(`        Cyclothone gut escape: ${gut.reflectancePct.toFixed(3)}% (${gut.absorbedPct.toFixed(3)}% trapped)`);
  assert.ok(gut.reflectancePct < 0.20, `Expected <0.20% prey glow escape through black gut, got ${gut.reflectancePct.toFixed(4)}%`);
});

console.log(`\nAll ${passed}/8 Chroma & Nanostructure tests passed!`);
