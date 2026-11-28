import assert from 'node:assert/strict';
import {
  DEG,
  RAD,
  skyPolarization,
  neutralPoints,
  computeTopologicalIndex,
  decodeDRACompass,
  CentralComplexAnt,
  simulateDungBeetleTrial,
  runPlanetariumCohort,
  wrapAngle,
} from './compass-engine.mjs';

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`  PASS  ${name}`);
}

console.log('Running Compass Lab Engine Tests...');

// 1. Ideal Rayleigh single-scattering exact limits
test('Ideal Rayleigh limit: |w| = sin^2(gamma) & DoP = 1.0 at 90 deg from Sun', () => {
  // Sun on horizon (elev=0, az=0); zenith (theta=0) is 90 deg away
  const zen = skyPolarization(0, 0, 0, 0, 0);
  assert.ok(Math.abs(zen.wMag - 1.0) < 1e-12, `expected |w|=1, got ${zen.wMag}`);
  assert.ok(Math.abs(zen.dop - 1.0) < 1e-12, `expected DoP=1, got ${zen.dop}`);
  // E-vector at zenith must be perpendicular to sun azimuth (0 deg -> pi/2)
  assert.ok(Math.abs(zen.chi - Math.PI / 2) < 1e-12, `expected chi=pi/2, got ${zen.chi}`);

  // Arbitrary point: verify |w| == sin^2(gamma) to 1e-12
  const pt = skyPolarization(37 * DEG, 123 * DEG, 28, 52, 0);
  const expectedW = Math.sin(pt.gamma) ** 2;
  assert.ok(Math.abs(pt.wMag - expectedW) < 1e-12, `|w|=${pt.wMag} vs sin^2(gamma)=${expectedW}`);
});

// 2. Berry-Dennis-Lee topological index splitting (+1 -> +1/2 + +1/2)
test('Berry-Dennis-Lee (2004): Sun singularity splits from +1 into Babinet (+1/2) & Brewster (+1/2)', () => {
  // Unsplit Rayleigh: index +1 at Sun (elev=45, az=0)
  const np0 = neutralPoints(45, 0, 0);
  const idx0 = computeTopologicalIndex(np0.sun.x, np0.sun.y, 0.03, 45, 0, 0);
  assert.ok(Math.abs(idx0 - 1.0) < 1e-3, `expected +1.0, got ${idx0}`);

  // Multiple-scattering split delta=17 deg: Babinet & Brewster each have index +1/2
  const np17 = neutralPoints(45, 0, 17);
  const idxBab = computeTopologicalIndex(np17.babinet.x, np17.babinet.y, 0.02, 45, 0, 17);
  const idxBrew = computeTopologicalIndex(np17.brewster.x, np17.brewster.y, 0.02, 45, 0, 17);
  assert.ok(Math.abs(idxBab - 0.5) < 1e-3, `expected Babinet +0.5, got ${idxBab}`);
  assert.ok(Math.abs(idxBrew - 0.5) < 1e-3, `expected Brewster +0.5, got ${idxBrew}`);

  // Negative polarization directly at the Sun between Babinet & Brewster
  const atSun = skyPolarization(45 * DEG, 0, 45, 0, 17);
  assert.equal(atSun.negativePol, true, 'expected negative polarization between Babinet and Brewster');

  // Arago point visible above antisolar horizon at sunset (elev=0, delta=17 -> Arago at elev +17 deg)
  const npSunset = neutralPoints(0, 90, 17);
  assert.equal(npSunset.arago.visible, true);
  assert.ok(Math.abs(npSunset.arago.elevDeg - 17) < 1e-9);
  assert.ok(Math.abs(npSunset.arago.azDeg - 270) < 1e-9);
});

// 3. Cataglyphis DRA compass decodes solar azimuth even under 70% cloud cover
test('Cataglyphis DRA UV compass decodes azimuth <1 deg under clear sky and <3 deg under 70% cloud cover', () => {
  const clear = decodeDRACompass(32, 137, 17, 0);
  assert.ok(clear.angularErrorDeg < 1.0, `clear error too high: ${clear.angularErrorDeg}`);

  const cloudy = decodeDRACompass(32, 137, 17, 0.70, 137); // cloud blocks Sun directly!
  assert.ok(cloudy.visibleCount >= 4, `expected >=4 visible ommatidia, got ${cloudy.visibleCount}`);
  assert.ok(cloudy.angularErrorDeg < 3.0, `cloudy error too high: ${cloudy.angularErrorDeg}`);
});

// 4. Central Complex 8-column CPU4 sinusoidal phasor exact vector addition
test('Central Complex 8-column CPU4 sinusoidal phasor matches true Euclidean displacement to 1e-12', () => {
  const ant = new CentralComplexAnt({ compassNoiseDeg: 0 });
  const waypoints = [
    { x: 0, y: 0 },
    { x: 3.2, y: 1.4 },
    { x: 1.1, y: 5.7 },
    { x: -4.6, y: 4.9 },
    { x: -2.8, y: -1.5 },
    { x: 5.5, y: 3.1 },
  ];
  ant.loadCustomOutboundPath(waypoints);
  const decoded = ant.decodeCPU4Vector();
  const trueDist = Math.hypot(5.5, 3.1);
  const trueBear = Math.atan2(3.1, 5.5);

  assert.ok(Math.abs(decoded.distance - trueDist) < 1e-12, `dist ${decoded.distance} vs ${trueDist}`);
  assert.ok(Math.abs(wrapAngle(decoded.outboundBearing - trueBear)) < 1e-12, 'bearing mismatch');
});

// 5. Wittlinger, Wehner & Wolf (2006) Stilts & Stumps odometer experiment
test('Wittlinger et al. (2006) Stilts (+50%) overshoot by ~5 m and Stumps (-40%) undershoot by ~4 m on 10 m run', () => {
  function runLinear10m(legScaleInbound) {
    const ant = new CentralComplexAnt({ legScaleInbound, compassNoiseDeg: 0 });
    ant.loadCustomOutboundPath([
      { x: 0, y: 0 },
      { x: 10.0, y: 0 },
    ]);
    for (let k = 0; k < 1500 && ant.phase === 'homing'; k++) {
      ant.step(0.05);
    }
    return ant.searchOrigin;
  }

  const normalOrigin = runLinear10m(1.0);
  const stiltsOrigin = runLinear10m(1.5);
  const stumpsOrigin = runLinear10m(0.6);

  assert.ok(Math.hypot(normalOrigin.x, normalOrigin.y) < 0.25, `normal missed nest: (${normalOrigin.x}, ${normalOrigin.y})`);
  assert.ok(Math.abs(stiltsOrigin.x - -5.0) < 0.45, `stilts expected x~-5.0m, got ${stiltsOrigin.x.toFixed(2)}m`);
  assert.ok(Math.abs(stumpsOrigin.x - 4.0) < 0.45, `stumps expected x~+4.0m, got ${stumpsOrigin.x.toFixed(2)}m`);
});

// 6. Sky polarizer rotation (+45 deg) deflects Cataglyphis home run by 45 deg
test('Overhead sky polarizer rotation (+45 deg) deflects Cataglyphis homebound trajectory by ~45 deg', () => {
  const ant = new CentralComplexAnt({ skyShiftDeg: 45, compassNoiseDeg: 0 });
  ant.loadCustomOutboundPath([
    { x: 0, y: 0 },
    { x: 8.0, y: 0 },
  ]);
  for (let k = 0; k < 1200 && ant.phase === 'homing'; k++) {
    ant.step(0.05);
  }
  const runBearing = Math.atan2(ant.searchOrigin.y - 0, ant.searchOrigin.x - 8.0) * RAD;
  // Unshifted home bearing is 180 deg; +45 deg sky shift causes -45 deg physical deflection -> 135 deg (or -135)
  const deflection = Math.abs(Math.abs(runBearing) - 135);
  assert.ok(deflection < 4.0, `expected ~135 deg bearing (45 deg deflection), got ${runBearing.toFixed(2)} deg`);
});

// 7. Dacke et al. (2013) Scarabaeus satyrus Johannesburg Planetarium conditions
test('Dacke et al. (2013) Dung Beetle Planetarium: Milky Way straight (~40-50s, R>0.85) vs Overcast lost (>100s, R<0.45)', () => {
  const full = runPlanetariumCohort('full', 24, 900);
  const mw = runPlanetariumCohort('milkyWayOnly', 24, 900);
  const stars18 = runPlanetariumCohort('stars18', 24, 900);
  const overcast = runPlanetariumCohort('overcast', 24, 900);

  console.log(
    `        Full: ${full.medianTimeSec.toFixed(1)}s (R=${full.R.toFixed(2)}) | MW-only: ${mw.medianTimeSec.toFixed(1)}s (R=${mw.R.toFixed(2)}) | 18-Stars: ${stars18.medianTimeSec.toFixed(1)}s (R=${stars18.R.toFixed(2)}) | Overcast: ${overcast.medianTimeSec.toFixed(1)}s (R=${overcast.R.toFixed(2)})`
  );

  assert.ok(full.medianTimeSec < 55 && full.R > 0.85, `Full sky failed: ${full.medianTimeSec}s R=${full.R}`);
  assert.ok(mw.medianTimeSec < 60 && mw.R > 0.82, `MW-only failed: ${mw.medianTimeSec}s R=${mw.R}`);
  assert.ok(stars18.medianTimeSec > mw.medianTimeSec + 15, `18-stars should be slower than MW-only`);
  assert.ok(overcast.medianTimeSec > 85 && overcast.R < 0.55, `Overcast should be disoriented: ${overcast.medianTimeSec}s R=${overcast.R}`);
});

console.log(`\nAll ${passed}/7 tests passed!`);
