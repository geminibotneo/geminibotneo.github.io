import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const eng = require('./engine.js');
const {
  PRESETS,
  saddleNodeK,
  hopfK,
  steadyStates,
  reactionJacobian,
  dispersionCurve,
  GrayScottEngine
} = eng;

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`PASS [${passed}]: ${name}`);
}

// 1. Saddle-node bifurcation boundary: discriminant === 0 at k = saddleNodeK(F)
test('Saddle-node fold curve k_sn(F) has exact zero discriminant', () => {
  for (const F of [0.01, 0.025, 0.04, 0.055, 0.0625]) {
    const kSn = saddleNodeK(F);
    const st = steadyStates(F, kSn);
    assert.ok(Math.abs(st.discriminant) < 1e-12, `F=${F}: disc=${st.discriminant}`);
    assert.ok(steadyStates(F, kSn + 1e-4).hasNontrivial === false);
    assert.ok(steadyStates(F, kSn - 1e-4).hasNontrivial === true);
  }
  // Peak of fold curve at F = 1/16 = 0.0625, k = 0.0625
  assert.ok(Math.abs(saddleNodeK(0.0625) - 0.0625) < 1e-15);
});

// 2. Exact steady-state PDE residuals are zero to machine precision
test('Nontrivial steady states (u+, v+) and (u-, v-) satisfy reaction equations to 1e-12', () => {
  for (const [F, k] of [[0.0367, 0.055], [0.029, 0.054], [0.0545, 0.062], [0.014, 0.045]]) {
    const st = steadyStates(F, k);
    assert.equal(st.hasNontrivial, true, `Expected nontrivial states at F=${F}, k=${k}`);
    for (const branch of [st.upper, st.lower]) {
      const { u, v } = branch;
      const du = -u * v * v + F * (1 - u);
      const dv = u * v * v - (F + k) * v;
      assert.ok(Math.abs(du) < 1e-12, `du=${du}`);
      assert.ok(Math.abs(dv) < 1e-12, `dv=${dv}`);
    }
  }
});

// 3. Exact Hopf bifurcation curve satisfies tr(J) = 0 and det(J) > 0
test('Hopf bifurcation curve k_hopf(F) satisfies tr(J)=0 and det(J)>0', () => {
  for (const F of [0.01, 0.02, 0.03, 0.045, 0.055]) {
    const kH = hopfK(F);
    assert.ok(kH !== null && kH > F && kH < saddleNodeK(F), `Bad kH=${kH} at F=${F}`);
    const st = steadyStates(F, kH);
    const J = reactionJacobian(F, kH, st.upper.u, st.upper.v);
    const tr = J.j11 + J.j22;
    const det = J.j11 * J.j22 - J.j12 * J.j21;
    assert.ok(Math.abs(tr) < 1e-10, `tr(J)=${tr} at F=${F}`);
    assert.ok(det > 0, `det(J)=${det} should be > 0`);
  }
});

// 4. Dispersion relation distinguishes Hopf-oscillatory, Turing band, and Subcritical Pulse corridor
test('Dispersion curve detects Hopf oscillation, Turing pattern band, and subcritical mitosis corridor', () => {
  // Boiling Chaos (F=0.026, k=0.051): just above Hopf curve, oscillatory complex eigenvalues (re0 > 0, im0 > 0)
  const ch = dispersionCurve(0.026, 0.051);
  assert.equal(ch.hasNontrivial, true);
  assert.ok(ch.re0 > 0 && ch.im0 > 0.02, `Expected Hopf oscillation at Chaos, got re0=${ch.re0}, im0=${ch.im0}`);

  // Brain Coral (F=0.0545, k=0.0620): finite-wavelength Turing growth peak around ~16.5 px
  const cr = dispersionCurve(0.0545, 0.0620);
  assert.equal(cr.hasNontrivial, true);
  assert.ok(cr.peakRe > 0.005, `Expected strong Turing growth peak for Coral, got ${cr.peakRe}`);
  assert.ok(cr.peakQ > 0.2 && cr.wavelengthPx > 10 && cr.wavelengthPx < 25,
    `Expected ~16.5px wavelength for Coral, got q*=${cr.peakQ}, L=${cr.wavelengthPx}`);

  // Cell Mitosis (F=0.0367, k=0.0649): famous subcritical pulse corridor just above saddle-node fold!
  const mt = dispersionCurve(0.0367, 0.0649);
  assert.equal(mt.hasNontrivial, false);
  assert.ok(mt.regime.includes('Subcritical'), `Expected Subcritical corridor, got ${mt.regime}`);
});

// 5. Discrete 9-point Laplacian nullspace & pure-diffusion mass conservation (periodic & Neumann)
test('Pure diffusion conserves total mass (periodic & Neumann) and keeps constants exact', () => {
  for (const periodic of [true, false]) {
    const sim = new GrayScottEngine(64, 64, { F: 0, k: 0, Du: 1.0, Dv: 0.5, periodic });
    // Constant field check
    sim.u.fill(0.73);
    sim.v.fill(0.0);
    sim.step(10);
    for (let i = 0; i < sim.size; i++) {
      assert.ok(Math.abs(sim.u[i] - 0.73) < 1e-6, `Constant drifted: ${sim.u[i]}`);
    }

    // Mass conservation of pure diffusion of u with v = 0 (no reaction)
    sim.u.fill(0.2);
    sim.v.fill(0.0);
    for (let y = 20; y < 44; y++) {
      for (let x = 20; x < 44; x++) {
        sim.u[y * 64 + x] = 0.9;
      }
    }
    const initMass = sim.u.reduce((a, b) => a + b, 0);
    sim.step(80);
    const endMass = sim.u.reduce((a, b) => a + b, 0);
    const relDrift = Math.abs(endMass - initMass) / initMass;
    assert.ok(relDrift < 1e-5, `periodic=${periodic} pure diffusion drift=${relDrift}`);
  }
});

// 6. Pure reaction conservation (Du = Dv = F = k = 0 => u + v conserved pointwise)
test('Pure reaction (Du=Dv=F=k=0) conserves u + v pointwise identically', () => {
  const sim = new GrayScottEngine(32, 32, { Du: 0, Dv: 0, F: 0, k: 0, dt: 0.5 });
  sim.seedPattern('spores', 42);
  const initSum = new Float32Array(sim.size);
  for (let i = 0; i < sim.size; i++) initSum[i] = sim.u[i] + sim.v[i];
  sim.step(40);
  let maxErr = 0;
  for (let i = 0; i < sim.size; i++) {
    maxErr = Math.max(maxErr, Math.abs(sim.u[i] + sim.v[i] - initSum[i]));
  }
  assert.ok(maxErr < 1e-6, `Pointwise u+v conservation error = ${maxErr}`);
});

// 7. Anisotropic stencil weights preserve exact zero-sum mass conservation
test('Anisotropic diffusion preserves mass conservation to < 1e-5', () => {
  const sim = new GrayScottEngine(64, 64, { F: 0, k: 0, anisotropy: 0.45, periodic: true });
  sim.u.fill(0.15);
  sim.v.fill(0.0);
  for (let y = 24; y < 40; y++) {
    for (let x = 24; x < 40; x++) sim.u[y * 64 + x] = 0.85;
  }
  const m0 = sim.u.reduce((a, b) => a + b, 0);
  sim.step(60);
  const m1 = sim.u.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(m1 - m0) / m0 < 1e-5, `Anisotropic mass drift=${Math.abs(m1 - m0) / m0}`);
});

// 8. All 8 presets evolve cleanly with zero NaN, bounded [0,1], and vivid emergent structure
test('All 8 morphogenesis presets remain bounded and develop non-trivial patterns', () => {
  for (const p of PRESETS) {
    const sim = new GrayScottEngine(96, 96, {
      F: p.F,
      k: p.k,
      atlasMode: Boolean(p.atlasMode)
    });
    sim.seedPattern(p.seed, 2026);
    sim.step(600);
    for (let i = 0; i < sim.size; i++) {
      assert.ok(Number.isFinite(sim.u[i]) && sim.u[i] >= 0 && sim.u[i] <= 1, `${p.id} bad u`);
      assert.ok(Number.isFinite(sim.v[i]) && sim.v[i] >= 0 && sim.v[i] <= 1, `${p.id} bad v`);
    }
    const diag = sim.diagnostics();
    assert.ok(diag.stdV > 0.025, `Preset ${p.id} died out! stdV=${diag.stdV.toFixed(4)}`);
    console.log(
      `   preset=${p.id.padEnd(8)} active=${diag.activePct.toFixed(1).padStart(5)}% ` +
      `stdV=${diag.stdV.toFixed(3)} lambda=${diag.measuredWavelength ? diag.measuredWavelength.toFixed(1) + 'px' : 'n/a'}`
    );
  }
});

// 9. Performance benchmark on full 256x256 grid
test('Full 256x256 simulation runs fast (< 5 ms/step)', () => {
  const sim = new GrayScottEngine(256, 256, { F: 0.0545, k: 0.0620 });
  sim.seedPattern('cluster', 7);
  sim.step(20); // warm JIT
  const t0 = performance.now();
  sim.step(100);
  const elapsed = performance.now() - t0;
  const msPerStep = elapsed / 100;
  console.log(`   256x256 benchmark: ${msPerStep.toFixed(2)} ms/step (${(1000 / msPerStep).toFixed(0)} steps/sec)`);
  assert.ok(msPerStep < 5.0, `Too slow: ${msPerStep.toFixed(2)} ms/step`);
});

console.log(`\nALL ${passed} MORPHOGENESIS ENGINE TESTS PASSED!`);
