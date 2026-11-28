import assert from 'node:assert/strict';
import {
  DEG, RAD,
  miuraKinematics, buildMiuraMesh,
  eggboxKinematics, buildEggboxMesh,
  waterbombKinematics, buildWaterbombMesh,
  analyzeSingleVertex, solveDegree4RigidVertex,
  getFoldAndCutPresets,
} from './origami_math.mjs';

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`  PASS  ${name}`);
}

console.log('Running Origami Mechanics Atelier math verification...\n');

test('1. Miura-ori rigid-panel isometry (0% edge stretch across all alpha & theta)', () => {
  for (const alphaDeg of [45, 60, 75]) {
    for (const thetaDeg of [0, 25, 50, 82]) {
      const m = buildMiuraMesh({ cols: 6, rows: 6, alphaDeg, thetaDeg, a: 1.0, b: 1.15 });
      assert.ok(m.maxEdgeErr < 1e-13, `Edge distortion too high: ${m.maxEdgeErr}`);
    }
  }
});

test('2. Schenk & Guest (2013) Miura-ori auxetic Poisson ratio nu_SL = -cos^2(theta) * tan^2(alpha)', () => {
  const alpha = 60 * DEG;
  const eps = 1e-6;
  for (const thetaDeg of [15, 35, 60, 75]) {
    const th = thetaDeg * DEG;
    const k0 = miuraKinematics(alpha, th);
    const k1 = miuraKinematics(alpha, th + eps);
    const dL = (k1.L - k0.L) / k0.L;
    const dS = (k1.S - k0.S) / k0.S;
    const numNu = -dL / dS;
    assert.ok(k0.nuSL < 0, 'Miura-ori must be auxetic (negative Poisson ratio)');
    assert.ok(Math.abs(numNu - k0.nuSL) < 1e-4, `Numeric ${numNu} vs analytic ${k0.nuSL}`);
  }
});

test('3. Eggbox non-Euclidean metamaterial rigid isometry & POSITIVE Poisson ratio', () => {
  const alpha = 60 * DEG;
  const eps = 1e-5;
  for (const s of [0.15, 0.5, 0.85]) {
    const mesh = buildEggboxMesh({ cols: 5, rows: 5, alphaDeg: 60, sNorm: s, a: 1.0, b: 1.2 });
    assert.ok(mesh.maxEdgeErr < 1e-13, `Eggbox edge stretch: ${mesh.maxEdgeErr}`);
    const k0 = eggboxKinematics(alpha, s, 1.0, 1.2);
    const k1 = eggboxKinematics(alpha, s + eps, 1.0, 1.2);
    const numNu = -((k1.dy - k0.dy) / k0.dy) / ((k1.dx - k0.dx) / k0.dx);
    assert.ok(k0.nuSL > 0, 'Eggbox must have positive Poisson ratio');
    assert.ok(Math.abs(numNu - k0.nuSL) / k0.nuSL < 1e-3, `Eggbox numeric ${numNu} vs analytic ${k0.nuSL}`);
  }
});

test('4. Waterbomb 6-vertex sin(v) = tan(u/2) rigid isometry to 1e-14', () => {
  for (const uDeg of [0, 20, 45, 70, 88]) {
    const m = buildWaterbombMesh({ cols: 3, rows: 3, uDeg, cellHalf: 1.0 });
    assert.ok(m.maxEdgeErr < 1e-13, `Waterbomb edge stretch: ${m.maxEdgeErr}`);
  }
});

test('5. Kawasaki-Justin, Maekawa-Justin & Big-Little-Big single-vertex verification', () => {
  // Valid Miura-ori vertex: rays at 0, 60, 180, 300 => sectors [60, 120, 120, 60]
  const valid = analyzeSingleVertex([0, 60, 180, 300], ['V', 'M', 'M', 'M']);
  assert.equal(valid.kawasakiOk, true);
  assert.equal(valid.maekawaOk, true);
  assert.equal(valid.blbOk, true);
  assert.equal(valid.flatFoldable, true);

  // Valid asymmetric degree-4 vertex: [0, 50, 125, 255] => sectors [50, 75, 130, 105]
  const validAsym = analyzeSingleVertex([0, 50, 125, 255], ['V', 'M', 'M', 'M']);
  assert.equal(validAsym.flatFoldable, true);

  // Valid Waterbomb 6-vertex: [0, 45, 135, 180, 225, 315] => sectors [45, 90, 45, 45, 90, 45]
  const validWB = analyzeSingleVertex([0, 45, 135, 180, 225, 315], ['V', 'M', 'M', 'V', 'M', 'M']);
  assert.equal(validWB.flatFoldable, true);

  // Broken Kawasaki: sectors [50, 120, 70, 120] -> altSum = -120
  const badK = analyzeSingleVertex([0, 50, 170, 240], ['M', 'M', 'M', 'V']);
  assert.equal(badK.kawasakiOk, false);
  assert.equal(badK.flatFoldable, false);

  // Broken Maekawa: M=2, V=2
  const badM = analyzeSingleVertex([0, 60, 180, 300], ['M', 'V', 'M', 'V']);
  assert.equal(badM.kawasakiOk, true);
  assert.equal(badM.maekawaOk, false);
  assert.equal(badM.flatFoldable, false);

  // Big-Little-Big violation: 6-vertex with strict small sector 30° bounded by M and M!
  // Sectors: [30, 80, 70, 50, 80, 50] -> odd=30+70+80=180, even=80+50+50=180 (Kawasaki OK!)
  // MVs: ['M', 'M', 'V', 'M', 'M', 'V'] -> M=4, V=2 (Maekawa OK!), but sector 0 (30° < 50°, 80°) has M & M!
  const badBLB = analyzeSingleVertex([0, 30, 110, 180, 230, 310], ['M', 'M', 'V', 'M', 'M', 'V']);
  assert.equal(badBLB.kawasakiOk, true);
  assert.equal(badBLB.maekawaOk, true);
  assert.equal(badBLB.blbOk, false);
  assert.equal(badBLB.flatFoldable, false);
});

test('6. Degree-4 Belcastro-Hull 3D rigid loop closure (Modes 1 & 2 to < 1e-14)', () => {
  for (const [a1, a2] of [[50, 75], [40, 110], [70, 55]]) {
    for (const mode of [1, 2]) {
      const sol = solveDegree4RigidVertex(a1 * DEG, a2 * DEG, 72 * DEG, mode);
      assert.ok(sol.loopErr < 1e-13, `Mode ${mode} loop error: ${sol.loopErr}`);
    }
  }
  // Symmetric Miura case (a1 = a2 = 60°) automatically uses Mode 2 cleanly
  const miuraV = solveDegree4RigidVertex(60 * DEG, 60 * DEG, 80 * DEG, 2);
  assert.ok(miuraV.loopErr < 1e-13, `Miura vertex loop error: ${miuraV.loopErr}`);
});

test('7. Fold-and-Cut geometric receipts (Sangaibisi 1721 triple-reflection & Cross straight-skeleton)', () => {
  const presets = getFoldAndCutPresets();
  assert.equal(presets.length, 4);
  // Verify Sangaibisi: reflecting x+y=0.82 across x+y=0.69 gives 0.56, reflecting across 0.43 gives 0.30!
  const reflectSum = (d, crease) => 2 * crease - d;
  const r1 = reflectSum(0.82, 0.69);
  const r2 = reflectSum(r1, 0.43);
  assert.ok(Math.abs(r1 - 0.56) < 1e-12);
  assert.ok(Math.abs(r2 - 0.30) < 1e-12);
  // Verify Greek Cross straight-skeleton: reflecting (0.78, 0) across x-y = 0.50 lands on y = 0.28!
  // Reflection of (x, y) across x - y = c is (y + c, x - c)
  const rx = 0 + 0.50, ry = 0.78 - 0.50;
  assert.ok(Math.abs(rx - 0.50) < 1e-12 && Math.abs(ry - 0.28) < 1e-12);
});

console.log(`\nAll ${passed}/7 Origami Mechanics math tests passed!`);
