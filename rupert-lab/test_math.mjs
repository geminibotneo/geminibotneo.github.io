import assert from 'node:assert/strict';
import {
  NIEUWLAND_CUBE,
  createPolyhedraCatalog,
  evaluatePassage,
  solveMaxScaleLP,
  projectPoints3D,
  convexHull2DIndices,
  viewRotation,
  axisToSpherical,
  analyzeSilhouette,
  RupertHunter,
  sub3,
  dot3,
  norm3,
} from './rupert_math.js';

const cat = createPolyhedraCatalog();
let passed = 0;

function test(name, fn) {
  fn();
  passed++;
  console.log(`  [PASS] ${name}`);
}

console.log('Running Prince Rupert & 7-Vertex Septopert Geometry Suite...');

test('1. Exact V, E, F and Euler characteristic (V - E + F = 2) for all 8 polyhedra', () => {
  const expected = {
    cube: [8, 12, 6],
    septopert: [7, 15, 10],
    tetrahedron: [4, 6, 4],
    octahedron: [6, 12, 8],
    icosahedron: [12, 30, 20],
    dodecahedron: [20, 30, 12],
    snub_cube: [24, 60, 38],
    noperthedron: [90, 240, 152],
  };
  for (const [id, [V, E, F]] of Object.entries(expected)) {
    const s = cat[id];
    assert.equal(s.V, V, `${id} V`);
    assert.equal(s.E, E, `${id} E`);
    assert.equal(s.F, F, `${id} F`);
    assert.equal(s.V - s.E + s.F, 2, `${id} Euler`);
  }
  const nopFaceSizes = {};
  for (const f of cat.noperthedron.faces) {
    nopFaceSizes[f.length] = (nopFaceSizes[f.length] || 0) + 1;
  }
  assert.equal(nopFaceSizes[3], 150);
  assert.equal(nopFaceSizes[15], 2);
});

test('2. Canonical Septopert receipts: 90° cube corner, volume 4018/3, exact (1,1,1) Triforce', () => {
  const v = cat.septopert.rawVerts;
  // Cube corner at v6 = (7,7,7) to v0, v1, v2
  const e0 = sub3(v[0], v[6]);
  const e1 = sub3(v[1], v[6]);
  const e2 = sub3(v[2], v[6]);
  assert.equal(norm3(e0), 14);
  assert.equal(norm3(e1), 14);
  assert.equal(norm3(e2), 14);
  assert.equal(dot3(e0, e1), 0);
  assert.equal(dot3(e1, e2), 0);
  assert.equal(dot3(e2, e0), 0);
  // Exact volume = 4018 / 3
  assert.ok(Math.abs(cat.septopert.rawVolume - 4018 / 3) < 1e-6, `vol=${cat.septopert.rawVolume}`);
  // Exact (1,1,1) Triforce medial triangle
  const tri = axisToSpherical([1, 1, 1]);
  const p = projectPoints3D(v, viewRotation(tri.theta, tri.phi, 0));
  const mid12 = [(p[1][0] + p[2][0]) / 2, (p[1][1] + p[2][1]) / 2];
  const mid20 = [(p[2][0] + p[0][0]) / 2, (p[2][1] + p[0][1]) / 2];
  const mid01 = [(p[0][0] + p[1][0]) / 2, (p[0][1] + p[1][1]) / 2];
  assert.ok(Math.hypot(p[3][0] - mid12[0], p[3][1] - mid12[1]) < 1e-10);
  assert.ok(Math.hypot(p[4][0] - mid20[0], p[4][1] - mid20[1]) < 1e-10);
  assert.ok(Math.hypot(p[5][0] - mid01[0], p[5][1] - mid01[1]) < 1e-10);
});

test('3. Exact Nieuwland constant 3*sqrt(2)/4 = 1.06066017 for Cube & Octahedron', () => {
  const pc = cat.cube.optimalPose;
  const rc = evaluatePassage(cat.cube, pc.thH, pc.phH, pc.thP, pc.phP, pc.psiP);
  assert.ok(Math.abs(rc.sigma - NIEUWLAND_CUBE) < 1e-8, `cube sigma=${rc.sigma}`);
  assert.ok(rc.passes && rc.minClearanceAt1 > 0.03);

  const po = cat.octahedron.optimalPose;
  const ro = evaluatePassage(cat.octahedron, po.thH, po.phH, po.thP, po.phP, po.psiP);
  assert.ok(Math.abs(ro.sigma - NIEUWLAND_CUBE) < 1e-4, `oct sigma=${ro.sigma}`);
  assert.ok(ro.passes && ro.minClearanceAt1 > 0.02);
});

test('4. Verified Rupert passages for Tetrahedron, Icosahedron, Dodecahedron', () => {
  for (const id of ['tetrahedron', 'icosahedron', 'dodecahedron']) {
    const p = cat[id].optimalPose;
    const r = evaluatePassage(cat[id], p.thH, p.phH, p.thP, p.phP, p.psiP);
    assert.ok(r.sigma > 1.01, `${id} expected > 1.01, got ${r.sigma}`);
    assert.ok(r.passes && r.minClearanceAt1 > 0, `${id} clearance=${r.minClearanceAt1}`);
  }
});

test('5. Exact Seidel 3D LP matches brute-force triple solver on 90-v Noperthedron (< 1e-9)', () => {
  const nop = cat.noperthedron;
  const Rh = viewRotation(1.13, 0.77, 0);
  const Rp = viewRotation(0.84, 1.91, 0.52);
  const pH = projectPoints3D(nop.verts, Rh);
  const pP = projectPoints3D(nop.verts, Rp);
  const hull = convexHull2DIndices(pH).map((i) => pH[i]);
  assert.ok(hull.length > 11, `expected >11 hull edges on Noperthedron, got ${hull.length}`);
  const seidel = solveMaxScaleLP(hull, pP);

  // Brute-force triple check
  const cons = hull.map((a, i) => {
    const b = hull[(i + 1) % hull.length];
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const nx = (b[1] - a[1]) / L, ny = -(b[0] - a[0]) / L;
    const rhs = nx * a[0] + ny * a[1];
    const sp = Math.max(...pP.map((q) => nx * q[0] + ny * q[1]));
    return { nx, ny, sp, rhs };
  });
  let brute = 0;
  for (let i = 0; i < cons.length; i++) {
    for (let j = i + 1; j < cons.length; j++) {
      for (let l = j + 1; l < cons.length; l++) {
        const c1 = cons[i], c2 = cons[j], c3 = cons[l];
        const det = c1.nx * (c2.ny * c3.sp - c3.ny * c2.sp)
          - c1.ny * (c2.nx * c3.sp - c3.nx * c2.sp)
          + c1.sp * (c2.nx * c3.ny - c3.nx * c2.ny);
        if (Math.abs(det) < 1e-12) continue;
        const sig = (c1.nx * (c2.ny * c3.rhs - c3.ny * c2.rhs)
          - c1.ny * (c2.nx * c3.rhs - c3.nx * c2.rhs)
          + c1.rhs * (c2.nx * c3.ny - c3.nx * c2.ny)) / det;
        if (sig <= brute + 1e-11) continue;
        const tx = (c1.rhs * (c2.ny * c3.sp - c3.ny * c2.sp)
          - c1.ny * (c2.rhs * c3.sp - c3.rhs * c2.sp)
          + c1.sp * (c2.rhs * c3.ny - c3.rhs * c2.ny)) / det;
        const ty = (c1.nx * (c2.rhs * c3.sp - c3.rhs * c2.sp)
          - c1.rhs * (c2.nx * c3.sp - c3.nx * c2.sp)
          + c1.sp * (c2.nx * c3.rhs - c3.nx * c2.rhs)) / det;
        if (cons.every((c) => c.nx * tx + c.ny * ty + c.sp * sig <= c.rhs + 1e-8)) {
          brute = sig;
        }
      }
    }
  }
  assert.ok(Math.abs(seidel.sigma - brute) < 1e-8, `seidel=${seidel.sigma} vs brute=${brute}`);
  assert.ok(seidel.sigma < 1.0, `Noperthedron pose must be < 1, got ${seidel.sigma}`);
});

test('6. Bench II Local SO(3) Wiggle & Silhouette Locks: Octahedron/Cube unlock (>1.005), Septopert Triforce & Cube-Corner locked!', () => {
  const octAn = analyzeSilhouette(cat.octahedron, 0.55, 0.35);
  assert.ok(octAn.isStrictlyUnimodal, 'Octahedron (0.55, 0.35) should be unimodal');
  assert.ok(octAn.bestWiggle.works, 'Octahedron unimodal view must admit local SO(3) wiggle');
  assert.ok(octAn.bestWiggle.sigma > 1.005, `Octahedron local wiggle=${octAn.bestWiggle.sigma}`);

  const cubeAn = analyzeSilhouette(cat.cube, 0.0005, 0.0);
  assert.ok(cubeAn.bestWiggle.works && cubeAn.bestWiggle.sigma > 1.004, `Cube local wiggle=${cubeAn.bestWiggle.sigma}`);

  const tri = axisToSpherical([1, 1, 1]);
  const septTri = analyzeSilhouette(cat.septopert, tri.theta, tri.phi);
  assert.equal(septTri.boundaryNodes.length, 6, 'Triforce boundary must include 3 corners + 3 medial midpoints');
  assert.equal(septTri.peaks, 3, 'Triforce boundary alternates 3 peaks / 3 valleys');
  assert.ok(!septTri.bestWiggle.works, 'Septopert Triforce view must block ALL local wiggles');
  assert.ok(septTri.bestWiggle.sigma <= 1.000001);

  const septCorner = analyzeSilhouette(cat.septopert, 0.0002, 0.0);
  assert.ok(septCorner.hasStackedCorner, 'Septopert (0,0,1) view must detect vertical cube-corner edge');
  assert.ok(!septCorner.bestWiggle.works, 'Septopert cube-corner view must block ALL local wiggles');
});

test('7. Bench III RupertHunter smashes > 1.05 on Cube & stays strictly <= 1.0000 on Septopert, Snub Cube, Noperthedron', () => {
  const hCube = new RupertHunter(cat.cube, 42);
  hCube.step(450);
  assert.ok(hCube.bestSigma > 1.05, `Cube hunter expected > 1.05, got ${hCube.bestSigma}`);

  for (const id of ['septopert', 'snub_cube', 'noperthedron']) {
    const h = new RupertHunter(cat[id], 99);
    h.step(220);
    assert.ok(h.bestSigma <= 1.000001, `${id} is Nopert! Got ${h.bestSigma}`);
  }
});

console.log(`\nAll ${passed}/7 geometry & optimization tests passed!`);
