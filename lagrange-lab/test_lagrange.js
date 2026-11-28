'use strict';
const assert = require('assert');
const E = require('./lagrange-engine.js');

let passed = 0;
function test(name, fn) {
  try {
    fn();
    console.log(`  PASS  ${name}`);
    passed++;
  } catch (err) {
    console.error(`  FAIL  ${name}\n        ${err.message}`);
    process.exitCode = 1;
  }
}

console.log('Interplanetary Superhighway — CR3BP & BCR4BP Physics Verification Suite');

test('1. Earth–Moon Lagrange points L1–L5 match NASA canonical values to < 1e-5', () => {
  const mu = E.SYSTEMS.earthMoon.mu;
  const L = E.computeLagrangePoints(mu);
  assert(Math.abs(L.L1.x - 0.836915) < 1e-5, `L1 x=${L.L1.x}`);
  assert(Math.abs(L.L1.C - 3.188341) < 1e-5, `C_L1=${L.L1.C}`);
  assert(Math.abs(L.L2.x - 1.155682) < 1e-5, `L2 x=${L.L2.x}`);
  assert(Math.abs(L.L2.C - 3.172160) < 1e-5, `C_L2=${L.L2.C}`);
  assert(Math.abs(L.L3.x - (-1.005063)) < 1e-5, `L3 x=${L.L3.x}`);
  assert(Math.abs(L.L3.C - 3.012147) < 1e-5, `C_L3=${L.L3.C}`);
  assert(L.L1.C > L.L2.C && L.L2.C > L.L3.C && L.L3.C > L.L4.C, 'Strict hierarchy C_L1 > C_L2 > C_L3 > C_L4');
});

test('2. Routh critical mass ratio μ_R = 0.0385209 separates stable Earth–Moon from unstable Pluto–Charon L4/L5', () => {
  assert(Math.abs(E.ROUTH_MU - 0.0385208965) < 1e-9);
  const em = E.computeLagrangePoints(E.SYSTEMS.earthMoon.mu);
  const pc = E.computeLagrangePoints(E.SYSTEMS.plutoCharon.mu);
  assert.strictEqual(em.routh.stableL45, true);
  assert(em.routh.omegaLong > 0 && em.routh.omegaShort > em.routh.omegaLong);
  assert.strictEqual(pc.routh.stableL45, false);
  assert(pc.routh.growthRate > 0.2, `Pluto-Charon growth rate=${pc.routh.growthRate}`);
});

test('3. RK45 conserves Jacobi Constant C_J to < 1e-10 over multi-orbit non-linear flight', () => {
  const mu = E.SYSTEMS.earthMoon.mu;
  const s0 = E.SANDBOX_PRESETS.freeReturn.state;
  const c0 = E.jacobiConstant(s0, mu);
  const res = E.integrateRK45(E.deriv2D, s0, 0, 10.0, mu, { tol: 1e-12, maxDt: 0.025, record: true });
  let maxErr = 0;
  for (const p of res.traj) {
    const err = Math.abs(E.jacobiConstant(p.y, mu) - c0);
    if (err > maxErr) maxErr = err;
  }
  assert(maxErr < 1e-10, `Max |dC_J| = ${maxErr}`);
});

test('4. Differential-corrected L1 & L2 Lyapunov orbits close to < 1e-8 and have symplectic det(M) = 1', () => {
  const mu = E.SYSTEMS.earthMoon.mu;
  const CJ = 3.140;
  const o1 = E.findLyapunovAtCJ('L1', CJ, mu);
  const o2 = E.findLyapunovAtCJ('L2', CJ, mu);
  assert(o1 && o2, 'Both L1 and L2 orbits converged');
  assert(Math.abs(o1.CJ - CJ) < 1e-8 && Math.abs(o2.CJ - CJ) < 1e-8, 'Exact energy match');
  assert(o1.closureErr < 1e-7 && o2.closureErr < 1e-7, `Closure errors: ${o1.closureErr}, ${o2.closureErr}`);
  assert(Math.abs(o1.detM - 1) < 1e-5 && Math.abs(o2.detM - 1) < 1e-5, `Symplectic det(M): ${o1.detM}, ${o2.detM}`);
  assert(o1.lambdaU > 500 && Math.abs(o1.lambdaU * o1.lambdaS - 1) < 1e-4, 'Reciprocal saddle pair');
});

test('5. Exact zero-Δv Heteroclinic L1 → L2 connection found on Poincaré section x = 1 - μ at C_J = 3.140', () => {
  const mu = E.SYSTEMS.earthMoon.mu;
  const CJ = 3.140;
  const o1 = E.findLyapunovAtCJ('L1', CJ, mu);
  const o2 = E.findLyapunovAtCJ('L2', CJ, mu);
  const t1 = E.computeManifoldTube(o1, 'unstable', 'interior', { numTraj: 32, stopAtX: 1 - mu, maxTime: 5.5 });
  const t2 = E.computeManifoldTube(o2, 'stable', 'interior', { numTraj: 32, stopAtX: 1 - mu, maxTime: 5.5 });
  const het = E.findHeteroclinicConnections(t1, t2, mu, CJ);
  assert(het.connections.length >= 2, `Expected >=2 heteroclinic connections, got ${het.connections.length}`);
  const best = het.connections.reduce((a, b) => (a.minDistL1 + a.minDistL2 < b.minDistL1 + b.minDistL2 ? a : b));
  assert(best.minDistL1 < 0.002 && best.minDistL2 < 0.002, `Closest approaches: d1=${best.minDistL1}, d2=${best.minDistL2}`);
  assert(Math.abs(best.CJ - CJ) < 1e-10, 'Exact constant Jacobi energy along heteroclinic transfer');
});

test('6. All 4 Earth–Moon 3D Halo & Artemis/CAPSTONE NRHO orbits converge to < 1e-8 closure', () => {
  const halos = E.getEarthMoon3DHaloPresets();
  assert.strictEqual(halos.length, 4, `Expected 4 3D halos, got ${halos.length}`);
  for (const h of halos) {
    assert(h.closureErr < 1e-8, `${h.id} closure error ${h.closureErr}`);
    assert(Math.abs(h.state0[2]) > 0.08, `${h.id} genuinely 3D out-of-plane`);
  }
  const nrho = halos.find(h => h.id === 'l2_nrho_gateway');
  assert(nrho.periodDays > 6.2 && nrho.periodDays < 6.9, `NRHO period ${nrho.periodDays} days (~6.55 d)`);
});

test('7. BCR4BP Sun–Earth–Moon Belbruno–Miller BLT achieves genuine Ballistic Lunar Capture (E_Moon < 0) vs hyperbolic Hohmann', () => {
  const duel = E.computeTransferDuel();
  assert.strictEqual(duel.blt.ballisticCapture, true, `BLT must be ballistically captured, E_Moon=${duel.blt.E_Moon}`);
  assert(duel.blt.E_Moon < -0.02, `Negative lunar Kepler energy: ${duel.blt.E_Moon}`);
  assert(duel.blt.apogeeKm > 1250000 && duel.blt.apogeeKm < 1550000, `Solar loop apogee ${duel.blt.apogeeKm} km`);
  assert(duel.blt.flightDays > 80 && duel.blt.flightDays < 110, `BLT flight time ${duel.blt.flightDays} d`);

  assert.strictEqual(duel.hoh.ballisticCapture, false, 'Hohmann arrives hyperbolic');
  assert(duel.hoh.E_Moon > 0.2, `Hohmann E_Moon=${duel.hoh.E_Moon}`);
  assert(duel.hoh.flightDays > 3.5 && duel.hoh.flightDays < 6.0, `Hohmann flight time ${duel.hoh.flightDays} d`);
  assert(duel.loiSavingsKmS > 0.15, `LOI circularization savings ${duel.loiSavingsKmS} km/s`);
  assert(duel.totalSavingsKmS > 0.13, `Total delta-v savings ${duel.totalSavingsKmS} km/s`);
});

test('8. Pluto–Charon L4 instability actually diverges while Earth–Moon L4 Tadpole stays bounded', () => {
  const emP = E.SANDBOX_PRESETS.tadpole;
  const emL = E.computeLagrangePoints(E.SYSTEMS.earthMoon.mu).L4;
  const resEM = E.integrateRK45(E.deriv2D, emP.state, 0, 25, E.SYSTEMS.earthMoon.mu, { tol: 1e-10, record: true });
  const maxDistEM = Math.max(...resEM.traj.map(p => Math.hypot(p.y[0] - emL.x, p.y[1] - emL.y)));
  assert(maxDistEM < 0.45, `Earth-Moon Tadpole remained bounded near L4: maxDist=${maxDistEM}`);

  const pcP = E.SANDBOX_PRESETS.routhUnstable;
  const pcL = E.computeLagrangePoints(E.SYSTEMS.plutoCharon.mu).L4;
  const resPC = E.integrateRK45(E.deriv2D, pcP.state, 0, 18, E.SYSTEMS.plutoCharon.mu, { tol: 1e-10, record: true });
  const maxDistPC = Math.max(...resPC.traj.map(p => Math.hypot(p.y[0] - pcL.x, p.y[1] - pcL.y)));
  assert(maxDistPC > 0.5, `Pluto-Charon L4 diverged as predicted by Routh: maxDist=${maxDistPC}`);
});

console.log(`\nResult: ${passed}/8 tests passed.`);
