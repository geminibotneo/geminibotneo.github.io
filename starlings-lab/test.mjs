/**
 * test.mjs — Quantitative first-principles verification of STARFLAG physics in starling-engine.js
 */
import assert from 'node:assert/strict';
import {
  MurmurationSim,
  TurnWaveDuel,
  ScaleFreeLab,
} from './starling-engine.js';

let passed = 0;
function test(name, fn) {
  fn();
  console.log(`  PASS  ${name}`);
  passed++;
}

console.log('STARFLAG Superfluid Starling Observatory — Physics Test Suite\n');

// 1. Calibration: topological vs metric start with comparable mean degree (~7) and 1 connected flock
test('Bench I: Fair t=0 calibration (topological k=7 vs metric r_c start with 1 giant flock & deg ~7)', () => {
  const topo = new MurmurationSim({ mode: 'topological', kTopo: 7, seed: 4207 });
  const metric = new MurmurationSim({ mode: 'metric', kTopo: 7, seed: 4207 });
  assert.equal(topo.metrics.nComponents, 1);
  assert.equal(metric.metrics.nComponents, 1);
  assert.ok(Math.abs(topo.metrics.meanDegree - 7) < 0.01, `topo deg=${topo.metrics.meanDegree}`);
  assert.ok(metric.metrics.meanDegree >= 5.5 && metric.metrics.meanDegree <= 9.0, `metric deg=${metric.metrics.meanDegree}`);
  console.log(`        t=0 mean degree: topo=${topo.metrics.meanDegree.toFixed(2)}, metric=${metric.metrics.meanDegree.toFixed(2)} (r_c=${metric.rMetric.toFixed(1)}px)`);
});

// 2. Ballerini 2008: Peregrine Falcon strike fragments Metric flock, Topological k=7 stays cohesive!
test('Bench I: Ballerini 2008 falcon-strike fracture (topological k=7 stays 100% cohesive while metric shatters)', () => {
  const topo = new MurmurationSim({ mode: 'topological', kTopo: 7, seed: 4207 });
  const metric = new MurmurationSim({ mode: 'metric', kTopo: 7, seed: 4207 });
  topo.launchFalcon();
  metric.launchFalcon();
  for (let i = 0; i < 210; i++) {
    topo.step(0.016);
    metric.step(0.016);
  }
  console.log(
    `        Post-falcon: topo giant=${(topo.metrics.minGiantFrac * 100).toFixed(1)}% (maxComp=${topo.metrics.maxComponents}), ` +
    `metric giant=${(metric.metrics.minGiantFrac * 100).toFixed(1)}% (maxComp=${metric.metrics.maxComponents})`
  );
  assert.ok(topo.metrics.minGiantFrac >= 0.99, `Topological flock fragmented: ${topo.metrics.minGiantFrac}`);
  assert.ok(metric.metrics.maxComponents >= 3, `Metric flock failed to fragment: maxComp=${metric.metrics.maxComponents}`);
  assert.ok(metric.metrics.minGiantFrac < 0.92, `Metric giant fraction stayed too high: ${metric.metrics.minGiantFrac}`);
});

// 3. Attanasi 2014: ISM ballistic second-sound turn wave beats overdamped Vicsek diffusion
test('Bench II: Attanasi 2014 ISM ballistic turn wave (linear alpha ~ 1.0, fast, undamped) vs diffusive Vicsek', () => {
  const duel = new TurnWaveDuel({ chi: 0.24, eta: 0.06, J: 52.0, noiseAmp: 0.02, seed: 2014 });
  for (let i = 0; i < 360; i++) duel.step(0.01);
  const ism = duel.analyzeDispersion(duel.ism);
  const vic = duel.analyzeDispersion(duel.vicsek);
  console.log(
    `        ISM:    c_s=${ism.speed.toFixed(1)} px/s, alpha=${ism.alpha.toFixed(2)}, R2=${ism.r2Linear.toFixed(4)}, retention=${(ism.retention * 100).toFixed(1)}%, reach=${(ism.reachFrac * 100).toFixed(0)}%`
  );
  console.log(
    `        Vicsek: v_eff=${vic.speed.toFixed(1)} px/s, alpha=${vic.alpha.toFixed(2)}, R2=${vic.r2Linear.toFixed(4)}, retention=${(vic.retention * 100).toFixed(1)}%, reach=${(vic.reachFrac * 100).toFixed(0)}%`
  );
  assert.ok(ism.reachFrac >= 0.95, `ISM wave did not traverse flock: ${ism.reachFrac}`);
  assert.ok(ism.r2Linear > 0.985, `ISM dispersion not linear enough: R2=${ism.r2Linear}`);
  assert.ok(ism.alpha > 0.85 && ism.alpha < 1.18, `ISM exponent not ballistic: alpha=${ism.alpha}`);
  assert.ok(vic.alpha < 0.72, `Vicsek exponent should be diffusive (<0.72): alpha=${vic.alpha}`);
  assert.ok(ism.speed > vic.speed * 1.4, `ISM not faster than Vicsek: ${ism.speed} vs ${vic.speed}`);
  assert.ok(ism.retention > vic.retention * 1.5, `ISM did not preserve turn sharpness better than Vicsek`);
});

// 4. Attanasi 2014: Wave speed c_s scales with sqrt(1/chi) (behavioral inertia law)
test('Bench II: Second-sound speed c_s increases when behavioral inertia chi decreases (c_s ~ sqrt(J/chi))', () => {
  const lowChi = new TurnWaveDuel({ chi: 0.14, eta: 0.05, J: 52.0, noiseAmp: 0.0, seed: 2014 });
  const highChi = new TurnWaveDuel({ chi: 0.56, eta: 0.05, J: 52.0, noiseAmp: 0.0, seed: 2014 });
  for (let i = 0; i < 420; i++) {
    lowChi.step(0.01);
    highChi.step(0.01);
  }
  const sLow = lowChi.analyzeDispersion(lowChi.ism).speed;
  const sHigh = highChi.analyzeDispersion(highChi.ism).speed;
  const ratio = sLow / sHigh;
  console.log(`        chi=0.14 -> c_s=${sLow.toFixed(1)}, chi=0.56 -> c_s=${sHigh.toFixed(1)}, ratio=${ratio.toFixed(2)} (theory ~2.00)`);
  assert.ok(ratio > 1.65 && ratio < 2.35, `Expected ~2.0 ratio for 4x chi change, got ${ratio}`);
});

// 5. Attanasi 2014: Increasing polarization Phi speeds up sound speed c_s
test('Bench II: Higher orientational polarization Phi yields faster turn-wave propagation c_s', () => {
  const ordered = new TurnWaveDuel({ chi: 0.24, eta: 0.06, J: 52.0, noiseAmp: 0.01, seed: 2014 });
  const noisy = new TurnWaveDuel({ chi: 0.24, eta: 0.06, J: 52.0, noiseAmp: 0.45, seed: 2014 });
  for (let i = 0; i < 360; i++) {
    ordered.step(0.01);
    noisy.step(0.01);
  }
  const sOrd = ordered.analyzeDispersion(ordered.ism).speed;
  const sNoisy = noisy.analyzeDispersion(noisy.ism).speed;
  console.log(`        Ordered (Phi=${ordered.ism.polarization.toFixed(2)}) c_s=${sOrd.toFixed(1)} vs Noisy (Phi=${noisy.ism.polarization.toFixed(2)}) c_s=${sNoisy.toFixed(1)}`);
  assert.ok(ordered.ism.polarization > noisy.ism.polarization + 0.04);
  assert.ok(sOrd > sNoisy * 1.08, `Expected ordered flock to propagate faster: ${sOrd} vs ${sNoisy}`);
});

// 6. Overdamped limit: cranking spin friction eta collapses ISM down toward slow diffusive Vicsek
test('Bench II: High spin damping eta smoothly collapses ISM back into slow overdamped regime', () => {
  const superfluid = new TurnWaveDuel({ chi: 0.24, eta: 0.06, J: 52.0, noiseAmp: 0.0, seed: 2014 });
  const damped = new TurnWaveDuel({ chi: 0.24, eta: 2.20, J: 52.0, noiseAmp: 0.0, seed: 2014 });
  for (let i = 0; i < 360; i++) {
    superfluid.step(0.01);
    damped.step(0.01);
  }
  const dSup = superfluid.analyzeDispersion(superfluid.ism);
  const dDamp = damped.analyzeDispersion(damped.ism);
  console.log(`        eta=0.06: c_s=${dSup.speed.toFixed(1)}, retention=${(dSup.retention * 100).toFixed(1)}% | eta=2.20: v=${dDamp.speed.toFixed(1)}, retention=${(dDamp.retention * 100).toFixed(1)}%`);
  assert.ok(dSup.speed > dDamp.speed * 1.4);
  assert.ok(dSup.retention > dDamp.retention * 1.4);
});

// 7. Cavagna 2010: Scale-free velocity fluctuation correlations xi_0 ~ 0.35 L across flock sizes!
test('Bench III: Cavagna 2010 scale-free law xi_0 = a * L (a ~ 0.35) across 4 flock sizes at constant density', () => {
  const lab = new ScaleFreeLab({ seed: 2010 });
  const sizes = [100, 190, 310, 460];
  const results = sizes.map((n) => lab.measureEnsemble(n, 2010 + n));
  for (const r of results) {
    console.log(`        N=${r.n.toString().padStart(3)}: L=${r.L.toFixed(1)} px, xi_0=${r.xi0.toFixed(1)} px, xi_0/L=${r.ratio.toFixed(3)}`);
  }
  // Verify monotonic scaling of xi_0 with L and ratio clustered right around Cavagna's 0.35!
  for (let i = 1; i < results.length; i++) {
    assert.ok(results[i].L > results[i - 1].L * 1.15, 'L did not grow');
    assert.ok(results[i].xi0 > results[i - 1].xi0 * 1.08, 'xi_0 did not grow with L');
  }
  const meanRatio = results.reduce((s, r) => s + r.ratio, 0) / results.length;
  console.log(`        Mean xi_0 / L = ${meanRatio.toFixed(3)} (Cavagna 2010 PNAS Rome empirical: 0.35)`);
  assert.ok(meanRatio > 0.28 && meanRatio < 0.42, `xi_0/L outside Cavagna range: ${meanRatio}`);
});

// 8. Connected correlation function boundary sanity: C(0)=1 and crosses negative at large r
test('Bench III: Connected correlation C(r) starts at +1.0 and goes negative beyond xi_0', () => {
  const lab = new ScaleFreeLab({ n: 220, seed: 2010 });
  const corr = lab.computeCorrelation();
  assert.equal(corr.cVals[0], 1.0);
  const minC = Math.min(...corr.cVals);
  assert.ok(minC < -0.1, `Expected negative anti-correlated lobe at r > xi_0, got minC=${minC}`);
  assert.ok(corr.xi0 > corr.L * 0.2 && corr.xi0 < corr.L * 0.55);
});

console.log(`\nAll ${passed}/8 STARFLAG physics verification tests passed!`);
