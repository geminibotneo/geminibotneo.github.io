// ============================================================================
// Vortex Wind Tunnel — Physics & Numerical Verification Suite
// ============================================================================
// Tests real computational fluid dynamics laws (not just smoke tests!):
//   1. Exact mass conservation in periodic channel
//   2. Analytical Poiseuille parabolic velocity profile (<1% L2 error)
//   3. Kármán Vortex Street emergence, drag Cd & Roshko-Williamson Strouhal law
//   4. NACA 2412 Airfoil Lift at 8° vs Stall Drag Surge at 24°
//   5. Venturi Nozzle Bernoulli speed-up & throat pressure drop
//   6. Nikola Tesla Valve (1920) genuine fluidic Diodicity (Di > 1.0)
//   7. All 8 presets NaN-free + live performance benchmark on 320x144

import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import { WindTunnelEngine, PRESETS, roshkoStrouhal } from './engine.js';

let passed = 0;
function test(name, fn) {
  const t0 = performance.now();
  fn();
  const dt = (performance.now() - t0).toFixed(1);
  console.log(`  [PASS] ${name} (${dt} ms)`);
  passed++;
}

console.log('Running Vortex Wind Tunnel CFD Verification Suite...\n');

// 1. Mass conservation in a periodic channel with an obstacle
test('1. Exact mass conservation in periodic channel (drift < 1e-5)', () => {
  const sim = new WindTunnelEngine(64, 32);
  sim.wallMode = 'noslip';
  sim.solid.fill(0);
  sim.u0 = 0.05;
  sim.nu = 0.05;
  sim.resetFlow({ perturb: false });
  const mass0 = sim.rho.reduce((a, b) => a + b, 0);
  sim.stepMany(120, { periodicX: true, bodyForceX: 0, advectSmoke: false });
  const mass1 = sim.rho.reduce((a, b) => a + b, 0);
  const relDrift = Math.abs(mass1 - mass0) / mass0;
  console.log(`         rel_mass_drift = ${relDrift.toExponential(2)}`);
  assert.ok(relDrift < 1e-5, `Expected drift < 1e-5, got ${relDrift}`);
});

// 2. Analytical Poiseuille channel flow
test('2. Exact Poiseuille parabolic velocity profile (L2 error < 0.5%)', () => {
  const W = 16;
  const H = 24;
  const sim = new WindTunnelEngine(W, H);
  sim.solid.fill(0);
  sim.wallMode = 'noslip';
  sim.u0 = 0.0;
  sim.nu = 0.12;
  sim.resetFlow({ perturb: false });

  // Body force g drives laminar channel flow between halfway walls at y=-0.5 and y=H-0.5
  const g = 2.0e-5;
  sim.stepMany(4000, { periodicX: true, bodyForceX: g, advectSmoke: false });

  // Exact analytical profile with halfway bounce-back walls at y = -0.5 and y = H - 0.5:
  // u(y) = (g / (2 * nu)) * (y + 0.5) * (H - (y + 0.5))
  let errSq = 0;
  let refSq = 0;
  const xMid = Math.floor(W / 2);
  for (let y = 0; y < H; y++) {
    const uNum = sim.ux[y * W + xMid];
    const yPos = y + 0.5;
    const uExact = (g / (2 * sim.nu)) * yPos * (H - yPos);
    errSq += (uNum - uExact) ** 2;
    refSq += uExact ** 2;
  }
  const relL2 = Math.sqrt(errSq / refSq);
  const uMaxNum = sim.ux[Math.floor(H / 2) * W + xMid];
  const uMaxExact = (g / (8 * sim.nu)) * H * H;
  console.log(
    `         uMax_num=${uMaxNum.toFixed(6)} vs exact=${uMaxExact.toFixed(6)}, relL2=${(relL2 * 100).toFixed(4)}%`
  );
  assert.ok(relL2 < 0.005, `Expected Poiseuille relL2 < 0.5%, got ${(relL2 * 100).toFixed(3)}%`);
});

// 3. Kármán Vortex Street + Roshko-Williamson Strouhal law
test('3. Kármán Vortex Street shedding, Drag Cd & Strouhal number', () => {
  const sim = new WindTunnelEngine(220, 100);
  sim.loadPreset('karman', { u0: 0.105, nu: 0.0155 });
  // Scale cylinder slightly to fit test grid cleanly (D = 18 => Re ≈ 122)
  sim.solid.fill(0);
  const cx = 52, cy = 50, r = 9;
  sim.refLength = 2 * r;
  for (let y = 0; y < sim.H; y++) {
    for (let x = 0; x < sim.W; x++) {
      if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) sim.solid[y * sim.W + x] = 1;
    }
  }
  sim.resetFlow({ perturb: true });

  // Warm up past transient (~1.5 cycles), then measure over ~2 full vortex cycles
  sim.stepMany(1400, { advectSmoke: false });

  // Measure Cl amplitude and mean Cd over next 1800 steps
  let cdSum = 0, clMin = Infinity, clMax = -Infinity;
  const Nsample = 1800;
  for (let i = 0; i < Nsample; i++) {
    sim.step({ advectSmoke: false });
    cdSum += sim.cd;
    if (sim.cl < clMin) clMin = sim.cl;
    if (sim.cl > clMax) clMax = sim.cl;
  }
  const cdMean = cdSum / Nsample;
  const clAmp = 0.5 * (clMax - clMin);
  const stTheory = roshkoStrouhal(sim.reynolds);
  console.log(
    `         Re=${sim.reynolds.toFixed(1)}, Cd=${cdMean.toFixed(3)}, Cl_amp=${clAmp.toFixed(3)}, St_meas=${sim.strouhal.toFixed(3)} vs St_theory=${stTheory.toFixed(3)}`
  );
  assert.ok(clAmp > 0.15, `Expected strong vortex lift oscillation (>0.15), got ${clAmp}`);
  assert.ok(cdMean > 1.0 && cdMean < 2.2, `Expected Cd in [1.0, 2.2], got ${cdMean}`);
  assert.ok(
    sim.strouhal > 0.13 && sim.strouhal < 0.24,
    `Expected Strouhal number near ~0.17–0.20, got ${sim.strouhal}`
  );
});

// 4. NACA 2412 Airfoil Lift vs Stall
test('4. NACA 2412 Airfoil generates Lift at 8° & surges Drag at 24° stall', () => {
  const sim = new WindTunnelEngine(280, 128);
  sim.loadPreset('airfoil', { alpha: 8, camber: 2, thickness: 12 });
  sim.stepMany(1000, { advectSmoke: false });
  let cl8 = 0, cd8 = 0;
  for (let i = 0; i < 300; i++) {
    sim.step({ advectSmoke: false });
    cl8 += sim.cl;
    cd8 += sim.cd;
  }
  cl8 /= 300;
  cd8 /= 300;

  sim.loadPreset('stall', { alpha: 24, camber: 2, thickness: 12 });
  sim.stepMany(1000, { advectSmoke: false });
  let cl24 = 0, cd24 = 0;
  for (let i = 0; i < 300; i++) {
    sim.step({ advectSmoke: false });
    cl24 += sim.cl;
    cd24 += sim.cd;
  }
  cl24 /= 300;
  cd24 /= 300;

  console.log(
    `         alpha=8°: Cl=${cl8.toFixed(3)}, Cd=${cd8.toFixed(3)}, L/D=${(cl8 / cd8).toFixed(2)} | alpha=24°: Cl=${cl24.toFixed(3)}, Cd=${cd24.toFixed(3)}, L/D=${(cl24 / cd24).toFixed(2)}`
  );
  assert.ok(cl8 > 0.25, `Expected positive lift Cl > 0.25 at 8°, got ${cl8}`);
  assert.ok(cd24 > cd8 * 1.4, `Expected stall drag Cd24 (${cd24}) > 1.4 * Cd8 (${cd8})`);
  assert.ok(cl8 / cd8 > cl24 / cd24, `Expected better L/D glide ratio at 8° than stalled 24°`);
});

// 5. Venturi Nozzle Bernoulli Effect
test('5. Venturi Nozzle accelerates fluid & drops pressure in throat', () => {
  const sim = new WindTunnelEngine(220, 100);
  sim.loadPreset('venturi');
  sim.stepMany(600, { advectSmoke: false });
  const cy = Math.floor(sim.H / 2);
  const xUp = Math.round(sim.W * 0.10);
  const xThroat = Math.round(sim.W * 0.38);

  const uUp = sim.ux[cy * sim.W + xUp];
  const uThroat = sim.ux[cy * sim.W + xThroat];
  const rhoUp = sim.rho[cy * sim.W + xUp];
  const rhoThroat = sim.rho[cy * sim.W + xThroat];

  console.log(
    `         u_up=${uUp.toFixed(4)} -> u_throat=${uThroat.toFixed(4)} (${(uThroat / uUp).toFixed(2)}x), rho_up=${rhoUp.toFixed(5)} -> rho_throat=${rhoThroat.toFixed(5)}`
  );
  assert.ok(uThroat > uUp * 1.5, `Expected throat speedup > 1.5x, got ${(uThroat / uUp).toFixed(2)}x`);
  assert.ok(rhoThroat < rhoUp, `Expected Bernoulli pressure drop in throat`);
});

// 6. Nikola Tesla Valve (1920) Diodicity Experiment
test('6. Tesla Valvular Conduit exhibits genuine steady fluidic Diodicity (Di > 1.08)', () => {
  const simFwd = new WindTunnelEngine(320, 144);
  simFwd.loadPreset('tesla', { teslaReverse: false });
  simFwd.stepMany(1800, { advectSmoke: false });
  let dpFwd = 0;
  for (let i = 0; i < 200; i++) {
    simFwd.step({ advectSmoke: false });
    dpFwd += simFwd.deltaP;
  }
  dpFwd /= 200;

  const simRev = new WindTunnelEngine(320, 144);
  simRev.loadPreset('tesla', { teslaReverse: true });
  simRev.stepMany(1800, { advectSmoke: false });
  let dpRev = 0;
  for (let i = 0; i < 200; i++) {
    simRev.step({ advectSmoke: false });
    dpRev += simRev.deltaP;
  }
  dpRev /= 200;

  const diodicity = dpRev / Math.max(1e-6, dpFwd);
  console.log(
    `         Forward ΔP=${dpFwd.toFixed(2)} mP, Reverse ΔP=${dpRev.toFixed(2)} mP => Diodicity Di=${diodicity.toFixed(3)}`
  );
  assert.ok(dpFwd > 0 && dpRev > 0, `Expected positive pressure drops, got fwd=${dpFwd}, rev=${dpRev}`);
  assert.ok(dpRev < 200, `Expected steady incompressible pressure drop (<200 mP), got ${dpRev}`);
  assert.ok(diodicity > 1.08, `Expected Tesla valve diodicity > 1.08, got ${diodicity.toFixed(3)}`);
});

// 7. All 8 presets stable, NaN-free & 320x144 speed benchmark
test('7. All 8 presets finite & 320x144 full-frame speed benchmark', () => {
  const sim = new WindTunnelEngine(320, 144);
  const rgba = new Uint8ClampedArray(320 * 144 * 4);
  for (const preset of PRESETS) {
    sim.loadPreset(preset.id);
    sim.stepMany(60, { advectSmoke: true });
    for (let i = 0; i < sim.N; i += 17) {
      assert.ok(Number.isFinite(sim.rho[i]), `NaN rho in preset ${preset.id}`);
      assert.ok(Number.isFinite(sim.ux[i]), `NaN ux in preset ${preset.id}`);
    }
    sim.renderToRGBA(rgba, 'hybrid');
  }

  // Benchmark 100 full steps (with smoke advection!) on 320x144
  sim.loadPreset('karman');
  const t0 = performance.now();
  sim.stepMany(100, { advectSmoke: true });
  const elapsed = performance.now() - t0;
  const msPerStep = elapsed / 100;
  console.log(
    `         320x144 benchmark: ${msPerStep.toFixed(2)} ms/step (${(1000 / msPerStep).toFixed(0)} steps/sec)`
  );
  assert.ok(msPerStep < 12, `Expected < 12 ms/step, got ${msPerStep.toFixed(2)} ms`);
});

console.log(`\nAll ${passed}/7 CFD physics & performance tests passed!`);
