import assert from 'node:assert/strict';
import {
  OCEAN_PRESETS,
  munkProfile,
  criticalAngleDeg,
  traceRay,
  computeTimefront,
  measureConvergenceZone,
  seawaterAbsorptionDbPerKm,
  wenzNoiseDb,
  ACOUSTIC_SOURCES,
  computeAcousticHorizonKm,
  HEARD_ISLAND_PATHS,
  generateWhaleSongSession,
  analyzeWhaleGrammar,
} from './sofar-engine.js';

let passed = 0;
function test(name, fn) {
  fn();
  console.log(`  PASS  ${name}`);
  passed++;
}

console.log('Running SOFAR & Whale Song Engine verification suite...');

test('1. Munk (1974) profile has strict minimum at z1 = 1300 m and ~14.4 deg trapping angle', () => {
  const p = OCEAN_PRESETS.midlat;
  const atAxis = munkProfile(p.z1, p);
  const above = munkProfile(p.z1 - 400, p);
  const below = munkProfile(p.z1 + 400, p);
  const surf = munkProfile(0, p);
  assert.ok(Math.abs(atAxis.c - p.c1) < 1e-12);
  assert.ok(Math.abs(atAxis.dcdz) < 1e-12);
  assert.ok(above.c > atAxis.c && above.dcdz < 0);
  assert.ok(below.c > atAxis.c && below.dcdz > 0);
  assert.ok(surf.c > 1538 && surf.c < 1543, `surface c=${surf.c}`);
  const crit = criticalAngleDeg(p);
  assert.ok(crit > 13.8 && crit < 15.0, `critical angle=${crit.toFixed(2)} deg`);
  console.log(`        c(0)=${surf.c.toFixed(2)} m/s, c(1300)=${atAxis.c.toFixed(2)} m/s, theta_crit=${crit.toFixed(2)}°`);
});

test('2. RK4 Snell ray tracer conserves Snell invariant p = cos(theta)/c(z) to < 1e-10 over 200 km', () => {
  const ray = traceRay({
    z0: 1300,
    angleDeg: 10,
    maxRange: 200000,
    ds: 200,
    params: OCEAN_PRESETS.midlat,
  });
  assert.equal(ray.trapped, true);
  assert.equal(ray.surfaceBounces, 0);
  assert.equal(ray.bottomBounces, 0);
  assert.ok(ray.turningPoints >= 5, `turningPoints=${ray.turningPoints}`);
  assert.ok(ray.maxSnellErr < 1e-10, `maxSnellErr=${ray.maxSnellErr}`);
  console.log(`        200 km ray (+10°): ${ray.turningPoints} turning pts, max Snell err=${ray.maxSnellErr.toExponential(2)}`);
});

test('3. SOFAR Finale Paradox: steeper rays arrive STRICTLY BEFORE the axial ray at 1,000 km', () => {
  const p = OCEAN_PRESETS.midlat;
  const axial = traceRay({ z0: p.z1, angleDeg: 0, maxRange: 1000000, ds: 400, params: p });
  const steep = traceRay({ z0: p.z1, angleDeg: 12, maxRange: 1000000, ds: 400, params: p });
  const leadSec = axial.travelTime - steep.travelTime;
  assert.equal(steep.trapped, true);
  assert.ok(leadSec > 1.5, `Expected steep ray to arrive >1.5s earlier, got ${leadSec.toFixed(3)}s`);
  const tf = computeTimefront({ z0: p.z1, receiverZ: p.z1, rangeMeters: 1000000, params: p });
  assert.ok(tf.minRel < -1.5, `minRel=${tf.minRel.toFixed(2)}s`);
  assert.ok(tf.eigenrays.length >= 10, `eigenrays=${tf.eigenrays.length}`);
  console.log(`        1,000 km: axial=${axial.travelTime.toFixed(2)}s, +12°=${steep.travelTime.toFixed(2)}s (steep arrives ${leadSec.toFixed(2)}s FIRST!), ${tf.eigenrays.length} eigenrays`);
});

test('4. Convergence Zone (CZ) refocusing spacing matches deep-ocean ~52–68 km benchmark', () => {
  const czKm = measureConvergenceZone(OCEAN_PRESETS.midlat, 50);
  assert.ok(czKm > 48 && czKm < 70, `czKm=${czKm.toFixed(1)}`);
  console.log(`        First Convergence Zone (shallow source z0=50 m): ${czKm.toFixed(1)} km`);
});

test('5. Thorp/low-freq absorption & Wenz shipping noise collapse baleen whale acoustic horizon > 10x', () => {
  const a20 = seawaterAbsorptionDbPerKm(20);
  const a57 = seawaterAbsorptionDbPerKm(57);
  const a10k = seawaterAbsorptionDbPerKm(10000);
  assert.ok(a20 < 0.001 && a57 < 0.002 && a10k > 0.9, `a20=${a20}, a57=${a57}, a10k=${a10k}`);

  const wenzQuiet = wenzNoiseDb(20, 0.0);
  const wenzHeavy = wenzNoiseDb(20, 1.0);
  assert.ok(wenzHeavy - wenzQuiet > 20, `noise rise=${(wenzHeavy - wenzQuiet).toFixed(1)} dB`);

  const fin = ACOUSTIC_SOURCES.find((s) => s.id === 'fin');
  const hPre = computeAcousticHorizonKm(fin, 0.0);
  const hMod = computeAcousticHorizonKm(fin, 0.85);
  const ratio = hPre / hMod;
  assert.ok(hPre > 1500, `fin pre-industrial horizon=${hPre.toFixed(0)} km`);
  assert.ok(ratio > 10, `horizon collapse ratio=${ratio.toFixed(1)}x`);

  const hift = ACOUSTIC_SOURCES.find((s) => s.id === 'hift');
  const hHift = computeAcousticHorizonKm(hift, 0.5);
  assert.ok(hHift >= 16000, `HIFT horizon=${hHift.toFixed(0)} km`);
  console.log(`        Fin Whale 20 Hz: pre-industrial ${hPre.toFixed(0)} km -> modern ${hMod.toFixed(0)} km (${ratio.toFixed(1)}x collapse!); HIFT 57 Hz: ${hHift.toFixed(0)} km`);
});

test('6. Heard Island (1991) geodesic paths match ~1.47 km/s SOFAR axial speed', () => {
  for (const path of HEARD_ISLAND_PATHS) {
    const avgSpeed = (path.distKm * 1000) / (path.travelMin * 60);
    assert.ok(avgSpeed > 1440 && avgSpeed < 1515, `${path.name}: ${avgSpeed.toFixed(1)} m/s`);
  }
  console.log(`        All ${HEARD_ISLAND_PATHS.length} HIFT stations verified (~1,470–1,480 m/s effective SOFAR speed)`);
});

test('7. Arnon et al. (2025) TP infant segmentation reveals Zipf law + Zipf brevity + Menzerath law vs shuffled null', () => {
  const realSess = generateWhaleSongSession('new_caledonia', 260, 20250207);
  const realStats = analyzeWhaleGrammar(realSess, 0.5);

  const nullSess = generateWhaleSongSession('shuffled_null', 260, 20250207);
  const nullStats = analyzeWhaleGrammar(nullSess, 0.5);

  assert.ok(realStats.zipfAlpha > 0.75 && realStats.zipfAlpha < 1.65, `real zipfAlpha=${realStats.zipfAlpha.toFixed(2)}`);
  assert.ok(realStats.zipfR2 > 0.85, `real zipfR2=${realStats.zipfR2.toFixed(3)}`);
  assert.ok(realStats.zipfAlpha > nullStats.zipfAlpha + 0.15, `real alpha ${realStats.zipfAlpha.toFixed(2)} should exceed shuffled ${nullStats.zipfAlpha.toFixed(2)}`);
  assert.ok(realStats.brevityCorr < -0.35, `real brevityCorr=${realStats.brevityCorr.toFixed(3)}`);
  assert.ok(realStats.menzerathCorr < -0.5, `real menzerathCorr=${realStats.menzerathCorr.toFixed(3)}`);
  assert.ok(Math.abs(nullStats.menzerathCorr) < 0.25, `null menzerathCorr=${nullStats.menzerathCorr.toFixed(3)}`);

  console.log(`        New Caledonia: Zipf alpha=${realStats.zipfAlpha.toFixed(2)} (R²=${realStats.zipfR2.toFixed(3)}), Brevity r=${realStats.brevityCorr.toFixed(2)}, Menzerath r=${realStats.menzerathCorr.toFixed(2)}`);
  console.log(`        Shuffled Null: Zipf alpha=${nullStats.zipfAlpha.toFixed(2)} (R²=${nullStats.zipfR2.toFixed(3)}), Brevity r=${nullStats.brevityCorr.toFixed(2)}, Menzerath r=${nullStats.menzerathCorr.toFixed(2)}`);
});

console.log(`\nAll ${passed}/7 SOFAR & Whale Song tests passed!`);
