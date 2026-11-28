// test_schiehallion.mjs — Node.js verification suite for Schiehallion 1774 Geodesy Engine
import assert from 'node:assert/strict';
import {
  TerrainField,
  DEFAULT_STATIONS,
  PLAYFAIR_PRESETS,
  computeHuttonRingIntegral,
  computeCartesianGravityIntegral,
  solveEarthDensityFromExperiment,
  extractContours,
  generateSurveyStakes,
  interpolateFromStakes,
  computePlayfairInhomogeneousIntegral,
  solveRequiredCoreDensity,
  HUTTON_OBSERVED_ARCSEC,
  METERS_PER_ARCSEC_LAT,
} from './schiehallion_math.js';

let passed = 0;
function test(name, fn) {
  try {
    fn();
    passed++;
    console.log(`  PASS  ${name}`);
  } catch (err) {
    console.error(`  FAIL  ${name}\n   `, err.message);
    process.exitCode = 1;
  }
}

console.log('Schiehallion 1774 Geodesy & Contour Engine — Verification Suite\n');

const terrain = new TerrainField('schiehallion', 85, 2600);
const heightFn = (x, y) => terrain.sample(x, y);

test('1. Schiehallion terrain summit, relief & Burrow N–S geodetic arc match 1774 survey', () => {
  const st = terrain.stats();
  assert.ok(st.maxZ > 1050 && st.maxZ < 1130, `Summit ${st.maxZ.toFixed(1)} m outside expected ~1083 m`);
  const nsMeters = DEFAULT_STATIONS.north.y - DEFAULT_STATIONS.south.y;
  const geodArcsec = nsMeters / METERS_PER_ARCSEC_LAT;
  assert.ok(Math.abs(geodArcsec - 42.94) < 0.25, `Geodetic arc ${geodArcsec.toFixed(2)}" should match 42.94"`);
  console.log(`        Summit: ${st.maxZ.toFixed(1)} m | N–S span: ${nsMeters} m = ${geodArcsec.toFixed(2)}" (Burrow 1774: 42.94")`);
});

test('2. Hutton cylindrical ring-sector integral agrees with independent 3D Cartesian prism integral (< 2%)', () => {
  const hN = computeHuttonRingIntegral(heightFn, DEFAULT_STATIONS.north, { numRings: 20, sectorsPerQuad: 12 });
  const hS = computeHuttonRingIntegral(heightFn, DEFAULT_STATIONS.south, { numRings: 20, sectorsPerQuad: 12 });
  const cN = computeCartesianGravityIntegral(heightFn, DEFAULT_STATIONS.north, { gridN: 120 });
  const cS = computeCartesianGravityIntegral(heightFn, DEFAULT_STATIONS.south, { gridN: 120 });

  const hComb = (-hN.Iy) + hS.Iy;
  const cComb = (-cN.Iy) + cS.Iy;
  const relErr = Math.abs(hComb - cComb) / cComb;
  assert.ok(hN.Iy < 0, 'North station must be pulled Southward (-y)');
  assert.ok(hS.Iy > 0, 'South station must be pulled Northward (+y)');
  assert.ok(relErr < 0.02, `Hutton (${hComb.toFixed(1)} m) vs Cartesian (${cComb.toFixed(1)} m) err ${(relErr * 100).toFixed(2)}%`);
  console.log(`        Hutton I_comb = ${hComb.toFixed(1)} m | Cartesian = ${cComb.toFixed(1)} m | diff = ${(relErr * 100).toFixed(2)}%`);
});

test('3. Hutton 1778 equal-density ratio (~9,933) and Earth density (~4.50 g/cm³) calibration', () => {
  const hN = computeHuttonRingIntegral(heightFn, DEFAULT_STATIONS.north, { numRings: 20, sectorsPerQuad: 12 });
  const hS = computeHuttonRingIntegral(heightFn, DEFAULT_STATIONS.south, { numRings: 20, sectorsPerQuad: 12 });
  const res = solveEarthDensityFromExperiment(hN.Iy, hS.Iy, HUTTON_OBSERVED_ARCSEC, 2.50);
  console.log(`        Equal-density ratio = ${res.equalDensityRatio.toFixed(0)} (Hutton 1778: 9,933) | eq-deflection = ${res.equalDensityArcsec.toFixed(2)}" | ρ⊕(2.50) = ${res.impliedEarthDensity.toFixed(3)} g/cm³`);
  assert.ok(res.equalDensityRatio > 9200 && res.equalDensityRatio < 10700, `Ratio ${res.equalDensityRatio.toFixed(0)} should be near 9,933`);
  assert.ok(res.impliedEarthDensity > 4.2 && res.impliedEarthDensity < 4.85, `Implied Earth density ${res.impliedEarthDensity.toFixed(2)} should be near 4.50`);
});

test('4. Marching Squares extracts closed contour rings cleanly across elevation levels', () => {
  const levels = [400, 500, 600, 700, 800, 900, 1000];
  const contours = extractContours(terrain.grid, terrain.gridN, terrain.halfSpan, levels);
  assert.equal(contours.length, levels.length);
  for (const c of contours) {
    assert.ok(c.segments.length >= 16, `Level ${c.level}m has too few segments: ${c.segments.length}`);
  }
  console.log(`        Extracted ${contours.reduce((a, c) => a + c.segments.length, 0)} contour segments across ${levels.length} elevation bands`);
});

test('5. Sparse survey-stake interpolation converges monotonically toward true terrain & gravity', () => {
  const trueN = computeHuttonRingIntegral(heightFn, DEFAULT_STATIONS.north, { numRings: 16, sectorsPerQuad: 10 });
  const trueS = computeHuttonRingIntegral(heightFn, DEFAULT_STATIONS.south, { numRings: 16, sectorsPerQuad: 10 });
  const trueI = (-trueN.Iy) + trueS.Iy;

  const evalCount = (n) => {
    const stakes = generateSurveyStakes(terrain, n, 1774);
    const interpGrid = interpolateFromStakes(stakes, 61, terrain.halfSpan);
    const tf = new TerrainField('schiehallion', 61, terrain.halfSpan);
    tf.grid = interpGrid;
    const fn = (x, y) => tf.sample(x, y);
    const iN = computeHuttonRingIntegral(fn, DEFAULT_STATIONS.north, { numRings: 16, sectorsPerQuad: 10 });
    const iS = computeHuttonRingIntegral(fn, DEFAULT_STATIONS.south, { numRings: 16, sectorsPerQuad: 10 });
    return Math.abs(((-iN.Iy) + iS.Iy) - trueI) / trueI;
  };

  const err25 = evalCount(25);
  const err200 = evalCount(200);
  console.log(`        Survey gravity error: 25 stakes = ${(err25 * 100).toFixed(2)}% → 200 stakes = ${(err200 * 100).toFixed(2)}%`);
  assert.ok(err200 < err25 && err200 < 0.05, `Interpolation did not converge cleanly: ${err25} -> ${err200}`);
});

test('6. Playfair (1811) subsurface bounds: Vertical (~4.56–4.75) < Horizontal (~4.85–5.00), both > Hutton (~4.50)', () => {
  const hRes = computePlayfairInhomogeneousIntegral(heightFn, DEFAULT_STATIONS, PLAYFAIR_PRESETS.hutton1778);
  const pVert = computePlayfairInhomogeneousIntegral(heightFn, DEFAULT_STATIONS, PLAYFAIR_PRESETS.playfairVert);
  const pHoriz = computePlayfairInhomogeneousIntegral(heightFn, DEFAULT_STATIONS, PLAYFAIR_PRESETS.playfairHoriz);
  const pMod = computePlayfairInhomogeneousIntegral(heightFn, DEFAULT_STATIONS, PLAYFAIR_PRESETS.modernGeodesy);

  console.log(`        Hutton 1778:        ρ_m=${hRes.effectiveRhoMountain.toFixed(3)} → ρ⊕=${hRes.impliedEarthDensity.toFixed(3)}`);
  console.log(`        Playfair I (Vert):  ρ_m=${pVert.effectiveRhoMountain.toFixed(3)} → ρ⊕=${pVert.impliedEarthDensity.toFixed(3)} (1811: 4.56)`);
  console.log(`        Playfair II (Horiz):ρ_m=${pHoriz.effectiveRhoMountain.toFixed(3)} → ρ⊕=${pHoriz.impliedEarthDensity.toFixed(3)} (1811: 4.87)`);
  console.log(`        Modern + Highland:  ρ_m=${pMod.effectiveRhoMountain.toFixed(3)} → ρ⊕=${pMod.impliedEarthDensity.toFixed(3)} (CODATA: 5.515)`);

  assert.ok(pVert.impliedEarthDensity > hRes.impliedEarthDensity, 'Playfair Vertical must raise ρ⊕ above Hutton');
  assert.ok(pHoriz.impliedEarthDensity > pVert.impliedEarthDensity, 'Playfair Horizontal base must exceed Vertical core (matching 4.867 > 4.559!)');
  assert.ok(Math.abs(pMod.impliedEarthDensity - 5.515) < 0.25, `Modern estimate ${pMod.impliedEarthDensity.toFixed(2)} should approach 5.515`);
});

test('7. Core-mantle 2-layer solver proves Earth core must be metallic (>10 g/cm³)', () => {
  const solHutton = solveRequiredCoreDensity(4.50, 3.3, 0.545);
  const solModern = solveRequiredCoreDensity(5.515, 4.1, 0.545);
  console.log(`        At ρ⊕=4.50 (mantle 3.3): required core = ${solHutton.rhoCore.toFixed(2)} g/cm³ | At 5.515 (mantle 4.1): ${solModern.rhoCore.toFixed(2)} g/cm³`);
  assert.ok(solHutton.rhoCore > 10.0, 'Even Hutton 4.50 already forces a metallic core > 10 g/cm³');
  assert.ok(solModern.rhoCore > 11.5 && solModern.rhoCore < 14.0, 'Modern core density should match iron-nickel (~12.8 g/cm³)');
});

console.log(`\nSummary: ${passed}/7 tests passed.`);
