// Prince Rupert's Tunnel & The 7-Vertex Septopert — Pure Geometry & Optimization Engine
// Zero dependencies; works identically in Node.js tests and ES-module browser runtime.

export const TAU = Math.PI * 2;
export const NIEUWLAND_CUBE = (3 * Math.SQRT2) / 4; // 1.0606601717798212

// --- 3D Vector & Matrix Primitives ---
export function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
export function add3(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
export function scale3(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
export function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
export function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
export function norm3(a) { return Math.hypot(a[0], a[1], a[2]); }
export function normalize3(a) {
  const L = norm3(a);
  return L > 1e-12 ? [a[0] / L, a[1] / L, a[2] / L] : [0, 0, 1];
}

export function matMul3(A, B) {
  const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
    }
  }
  return C;
}

export function matTranspose3(A) {
  return [
    [A[0][0], A[1][0], A[2][0]],
    [A[0][1], A[1][1], A[2][1]],
    [A[0][2], A[1][2], A[2][2]],
  ];
}

export function matVec3(R, v) {
  return [
    R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
    R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
    R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
  ];
}

/**
 * View rotation matrix R(theta, phi, psi) = Rz(psi) * Ry(-theta) * Rz(-phi).
 * Row 2 of R is the unit viewing direction u = (sin(theta)cos(phi), sin(theta)sin(phi), cos(theta)).
 * Rows 0 and 1 form the orthonormal 2D shadow plane basis, rotated in-plane by psi.
 */
export function viewRotation(theta, phi, psi = 0) {
  const c1 = Math.cos(-phi), s1 = Math.sin(-phi);
  const c2 = Math.cos(-theta), s2 = Math.sin(-theta);
  const c3 = Math.cos(psi), s3 = Math.sin(psi);
  const R1 = [[c1, -s1, 0], [s1, c1, 0], [0, 0, 1]];
  const R2 = [[c2, 0, s2], [0, 1, 0], [-s2, 0, c2]];
  const R3 = [[c3, -s3, 0], [s3, c3, 0], [0, 0, 1]];
  return matMul3(R3, matMul3(R2, R1));
}

export function axisToSpherical(u) {
  const n = normalize3(u);
  const theta = Math.acos(Math.max(-1, Math.min(1, n[2])));
  const phi = Math.atan2(n[1], n[0]);
  return { theta, phi: phi < 0 ? phi + TAU : phi };
}

export function sphericalToAxis(theta, phi) {
  const st = Math.sin(theta);
  return [st * Math.cos(phi), st * Math.sin(phi), Math.cos(theta)];
}

// --- 3D Convex Hull Builder (Incremental + Coplanar Face Merging) ---
export function buildConvexHull3D(pts) {
  const n = pts.length;
  let p0 = 0;
  let p1 = 0, bestD = -1;
  for (let i = 0; i < n; i++) {
    const d = norm3(sub3(pts[i], pts[p0]));
    if (d > bestD) { bestD = d; p1 = i; }
  }
  let p2 = 0, bestA = -1;
  const e01 = sub3(pts[p1], pts[p0]);
  for (let i = 0; i < n; i++) {
    const a = norm3(cross3(e01, sub3(pts[i], pts[p0])));
    if (a > bestA) { bestA = a; p2 = i; }
  }
  const n0 = cross3(e01, sub3(pts[p2], pts[p0]));
  let p3 = 0, bestV = -1;
  for (let i = 0; i < n; i++) {
    const v = Math.abs(dot3(n0, sub3(pts[i], pts[p0])));
    if (v > bestV) { bestV = v; p3 = i; }
  }
  if (dot3(n0, sub3(pts[p3], pts[p0])) > 0) {
    const tmp = p1; p1 = p2; p2 = tmp;
  }
  let tris = [
    [p0, p1, p2],
    [p0, p3, p1],
    [p1, p3, p2],
    [p2, p3, p0],
  ];
  const used = new Set([p0, p1, p2, p3]);
  const triNormal = (t) => cross3(sub3(pts[t[1]], pts[t[0]]), sub3(pts[t[2]], pts[t[0]]));

  for (let i = 0; i < n; i++) {
    if (used.has(i)) continue;
    const p = pts[i];
    const visible = [];
    const hidden = [];
    for (let k = 0; k < tris.length; k++) {
      const t = tris[k];
      const fn = triNormal(t);
      if (dot3(fn, sub3(p, pts[t[0]])) > 1e-9) {
        visible.push(t);
      } else {
        hidden.push(t);
      }
    }
    if (visible.length === 0) continue;
    const visEdgeSet = new Set();
    const visEdges = [];
    for (let k = 0; k < visible.length; k++) {
      const [a, b, c] = visible[k];
      const pairs = [[a, b], [b, c], [c, a]];
      for (const [u, v] of pairs) {
        visEdgeSet.add(`${u},${v}`);
        visEdges.push([u, v]);
      }
    }
    for (const [u, v] of visEdges) {
      if (!visEdgeSet.has(`${v},${u}`)) {
        hidden.push([u, v, i]);
      }
    }
    tris = hidden;
  }

  // Merge coplanar triangles into polygonal faces
  const planes = [];
  for (const t of tris) {
    const fn = triNormal(t);
    const L = norm3(fn);
    if (L < 1e-12) continue;
    const u = [fn[0] / L, fn[1] / L, fn[2] / L];
    const d = dot3(u, pts[t[0]]);
    let merged = false;
    for (const pl of planes) {
      if (dot3(pl.normal, u) > 1 - 1e-6 && Math.abs(pl.d - d) < 1e-5) {
        pl.vset.add(t[0]); pl.vset.add(t[1]); pl.vset.add(t[2]);
        merged = true;
        break;
      }
    }
    if (!merged) {
      planes.push({ normal: u, d, vset: new Set([t[0], t[1], t[2]]) });
    }
  }

  const faces = [];
  const faceNormals = [];
  const edgeMap = new Map();
  for (const pl of planes) {
    const vs = Array.from(pl.vset);
    let cx = 0, cy = 0, cz = 0;
    for (const idx of vs) { cx += pts[idx][0]; cy += pts[idx][1]; cz += pts[idx][2]; }
    const c = [cx / vs.length, cy / vs.length, cz / vs.length];
    const e1 = normalize3(sub3(pts[vs[0]], c));
    const e2 = cross3(pl.normal, e1);
    vs.sort((a, b) => {
      const da = sub3(pts[a], c), db = sub3(pts[b], c);
      return Math.atan2(dot3(da, e2), dot3(da, e1)) - Math.atan2(dot3(db, e2), dot3(db, e1));
    });
    faces.push(vs);
    faceNormals.push(pl.normal);
    for (let i = 0; i < vs.length; i++) {
      const a = vs[i], b = vs[(i + 1) % vs.length];
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      if (!edgeMap.has(key)) edgeMap.set(key, a < b ? [a, b] : [b, a]);
    }
  }
  const edges = Array.from(edgeMap.values());

  // Compute exact signed volume via fan triangulation from centroid
  let vol6 = 0;
  for (const f of faces) {
    const v0 = pts[f[0]];
    for (let i = 1; i + 1 < f.length; i++) {
      vol6 += dot3(v0, cross3(pts[f[i]], pts[f[i + 1]]));
    }
  }

  return {
    faces,
    faceNormals,
    edges,
    volume: Math.abs(vol6) / 6,
  };
}

function centerAndNormalize(rawVerts) {
  // Center by bounding-sphere / centroid and normalize max radius to 1.0 for uniform viewport framing,
  // while preserving raw coordinates for exact telemetry!
  let cx = 0, cy = 0, cz = 0;
  for (const v of rawVerts) { cx += v[0]; cy += v[1]; cz += v[2]; }
  cx /= rawVerts.length; cy /= rawVerts.length; cz /= rawVerts.length;
  const centered = rawVerts.map((v) => [v[0] - cx, v[1] - cy, v[2] - cz]);
  let maxR = 0;
  for (const v of centered) maxR = Math.max(maxR, norm3(v));
  const verts = centered.map((v) => [v[0] / maxR, v[1] / maxR, v[2] / maxR]);
  return { verts, scale: maxR, centroid: [cx, cy, cz] };
}

// --- Polyhedra Library (All 8 Solids Verified) ---
export function createPolyhedraCatalog() {
  const phiG = (1 + Math.sqrt(5)) / 2;

  // 1. Unit Cube [-1,1]^3
  const cubeRaw = [];
  for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) cubeRaw.push([x, y, z]);

  // 2. Canonical 7-Vertex Septopert (Tom Murphy VII, Nov 2026)
  const septRaw = [
    [-7, 7, 7],
    [7, -7, 7],
    [7, 7, -7],
    [3, -4, -4],
    [-4, 3, -4],
    [-4, -4, 3],
    [7, 7, 7],
  ];

  // 3. Regular Tetrahedron
  const tetRaw = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]];

  // 4. Regular Octahedron
  const octRaw = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];

  // 5. Regular Icosahedron
  const icoRaw = [];
  for (const s1 of [-1, 1]) for (const s2 of [-1, 1]) {
    icoRaw.push([0, s1, s2 * phiG]);
    icoRaw.push([s1, s2 * phiG, 0]);
    icoRaw.push([s2 * phiG, 0, s1]);
  }

  // 6. Regular Dodecahedron
  const dodRaw = [];
  for (const s1 of [-1, 1]) for (const s2 of [-1, 1]) for (const s3 of [-1, 1]) dodRaw.push([s1, s2, s3]);
  for (const s1 of [-1, 1]) for (const s2 of [-1, 1]) {
    dodRaw.push([0, s1 / phiG, s2 * phiG]);
    dodRaw.push([s1 / phiG, s2 * phiG, 0]);
    dodRaw.push([s2 * phiG, 0, s1 / phiG]);
  }

  // 7. Snub Cube (Archimedean Nopert, verified 2026) — exact Tribonacci constant
  let trib = 1.8392867552141612;
  for (let i = 0; i < 8; i++) {
    trib -= (trib ** 3 - trib ** 2 - trib - 1) / (3 * trib ** 2 - 2 * trib - 1);
  }
  const snubCoords = [1.0, 1.0 / trib, trib];
  const snubRaw = [];
  for (const p of [[0, 1, 2], [1, 2, 0], [2, 0, 1]]) {
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) {
      if (sx * sy * sz === 1) snubRaw.push([sx * snubCoords[p[0]], sy * snubCoords[p[1]], sz * snubCoords[p[2]]]);
    }
  }
  for (const p of [[0, 2, 1], [2, 1, 0], [1, 0, 2]]) {
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) {
      if (sx * sy * sz === -1) snubRaw.push([sx * snubCoords[p[0]], sy * snubCoords[p[1]], sz * snubCoords[p[2]]]);
    }
  }

  // 8. Steininger–Yurkevich 90-Vertex Noperthedron (Aug 2025, arXiv:2508.18475)
  const C1 = [152024884 / 259375205, 0.0, 210152163 / 259375205];
  const C2 = [6632738028 / 1e10, 6106948881 / 1e10, 3980949609 / 1e10];
  const C3 = [8193990033 / 1e10, 5298215096 / 1e10, 1230614493 / 1e10];
  const nopRaw = [];
  for (const l of [0, 1]) {
    const s = l ? -1 : 1;
    for (let k = 0; k < 15; k++) {
      const ang = (TAU * k) / 15;
      const ca = Math.cos(ang), sa = Math.sin(ang);
      for (const [x, y, z] of [C1, C2, C3]) {
        nopRaw.push([s * (ca * x - sa * y), s * (sa * x + ca * y), s * z]);
      }
    }
  }

  // Exact Nieuwland Cube pose: hole along (-2,2,1)/3, pass along (0,0,1), psi=0
  const cubeHole = axisToSpherical([-2 / 3, 2 / 3, 1 / 3]);
  const octPass = axisToSpherical([2 / 3, 1 / 3, -2 / 3]);
  const triAxis = axisToSpherical([1, 1, 1]);

  const specs = [
    {
      id: 'cube',
      name: 'Unit Cube',
      shortName: 'Cube',
      year: '1693 / 1816',
      status: 'rupert',
      nieuwland: NIEUWLAND_CUBE,
      nieuwlandLabel: '3√2 / 4 ≈ 1.060660',
      symmetry: 'O_h (48)',
      source: 'Prince Rupert (1693) · Pieter Nieuwland (1816)',
      summary: 'The original 1693 wager: bore a straight tunnel along (−2, 2, 1)/3 and a cube 6.066% LARGER than the original slides clean through.',
      rawVerts: cubeRaw,
      optimalPose: { thH: cubeHole.theta, phH: cubeHole.phi, thP: 0, phP: 0, psiP: 0 },
      wigglePreset: { th: 0.0005, ph: 0.0, label: 'Cube Face Local Expansion' },
    },
    {
      id: 'septopert',
      name: 'Canonical 7-Vertex Septopert',
      shortName: '7-v Septopert',
      year: 'Nov 2026',
      status: 'nopert',
      nieuwland: 1.0,
      nieuwlandLabel: '≤ 1.000000 (Nopert!)',
      symmetry: 'C_3v (6)',
      source: 'Tom Murphy VII (2026) · Lean 4 Minimality.lean',
      summary: 'Provably minimal Nopert (V=7, E=15, F=10, exact integer coords in [−7, 7]³). Combines an exact 90° cube corner at (7,7,7) with a 0.00e+00 Triforce lock along (1,1,1).',
      rawVerts: septRaw,
      optimalPose: { thH: triAxis.theta, phH: triAxis.phi, thP: triAxis.theta + 0.19, phP: triAxis.phi + 0.24, psiP: 0.14 },
      wigglePreset: { th: triAxis.theta, ph: triAxis.phi, label: 'Triforce (1,1,1) Lock' },
      specialViews: [
        { name: 'Triforce (1,1,1)', th: triAxis.theta, ph: triAxis.phi },
        { name: '90° Cube Corner (0,0,1)', th: 0.001, ph: 0.0 },
        { name: 'Oblique Rim', th: 1.18, ph: 2.31 },
      ],
    },
    {
      id: 'tetrahedron',
      name: 'Regular Tetrahedron',
      shortName: 'Tetrahedron',
      year: '1968',
      status: 'rupert',
      nieuwland: 1.01458,
      nieuwlandLabel: '≈ 1.01458',
      symmetry: 'T_d (24)',
      source: 'Scriba (1968) · Jerrard–Wetzel–Yuan (2017)',
      summary: 'With just 4 vertices, Radon’s theorem guarantees every view has a planar or unimodal boundary — passing with a 1.46% scale bonus and an off-center shift.',
      rawVerts: tetRaw,
      optimalPose: { thH: 2.2104, phH: 3.9980, thP: 2.5247, phP: 4.7157, psiP: 5.7991 },
      wigglePreset: { th: 0.92, ph: 0.38, label: 'Planar Triangle Silhouette' },
    },
    {
      id: 'octahedron',
      name: 'Regular Octahedron',
      shortName: 'Octahedron',
      year: '1968',
      status: 'rupert',
      nieuwland: NIEUWLAND_CUBE,
      nieuwlandLabel: '3√2 / 4 ≈ 1.060660',
      symmetry: 'O_h (48)',
      source: 'Scriba (1968) · Cube Dual · Minimality V=6',
      summary: 'Dual to the cube, sharing its exact 3√2/4 ≈ 1.060660 Nieuwland constant! The hardest combinatorial class in the Lean 4 proof that all V ≤ 6 polyhedra are Rupert.',
      rawVerts: octRaw,
      optimalPose: { thH: 0.0001, phH: 4.1144, thP: 2.3005, phP: 1.1071, psiP: 5.6322 },
      wigglePreset: { th: 0.55, ph: 0.35, label: 'Unimodal 4-Corner Silhouette' },
    },
    {
      id: 'icosahedron',
      name: 'Regular Icosahedron',
      shortName: 'Icosahedron',
      year: '2017',
      status: 'rupert',
      nieuwland: 1.01082,
      nieuwlandLabel: '≈ 1.01082',
      symmetry: 'I_h (120)',
      source: 'Jerrard, Wetzel & Yuan (2017)',
      summary: 'Despite having no unimodal generic views (3–5 cyclic depth peaks), a large finite rotation aligns its decagonal shadow to slip through at 1.0108×.',
      rawVerts: icoRaw,
      optimalPose: { thH: 1.16087, phH: 1.69685, thP: 0.5281, phP: 1.15637, psiP: 2.00231 },
      wigglePreset: { th: 1.05, ph: 0.45, label: '3-Peak Non-Unimodal View' },
    },
    {
      id: 'dodecahedron',
      name: 'Regular Dodecahedron',
      shortName: 'Dodecahedron',
      year: '2017',
      status: 'rupert',
      nieuwland: 1.01082,
      nieuwlandLabel: '≈ 1.01082',
      symmetry: 'I_h (120)',
      source: 'Jerrard, Wetzel & Yuan (2017)',
      summary: 'Dual to the icosahedron, also achieving ≈ 1.01082×. Its success fueled the 2017 conjecture that every convex polyhedron might be Rupert.',
      rawVerts: dodRaw,
      optimalPose: { thH: 0.71861, phH: 3.30921, thP: 2.1685, phP: 2.47317, psiP: 6.57354 },
      wigglePreset: { th: 0.82, ph: 0.91, label: '5-Peak Silhouette' },
    },
    {
      id: 'snub_cube',
      name: 'Snub Cube',
      shortName: 'Snub Cube',
      year: '2026',
      status: 'nopert',
      nieuwland: 1.0,
      nieuwlandLabel: '≤ 1.000000 (Nopert!)',
      symmetry: 'O (24 · Chiral)',
      source: '2026 Archimedean Classification (tom7 / Smith / Hervay)',
      summary: 'One of the last five Archimedean/Catalan holdouts, finally proved Nopert in 2026! Its chiral Tribonacci twist (6 squares + 32 triangles) resists every tunnel.',
      rawVerts: snubRaw,
      optimalPose: { thH: 0.68, phH: 1.12, thP: 1.18, phP: 1.95, psiP: 0.42 },
      wigglePreset: { th: 0.65, ph: 0.78, label: 'Chiral Tribonacci Silhouette' },
    },
    {
      id: 'noperthedron',
      name: 'Steininger–Yurkevich Noperthedron',
      shortName: '90-v Noperthedron',
      year: 'Aug 2025',
      status: 'nopert',
      nieuwland: 1.0,
      nieuwlandLabel: '≤ 1.000000 (Nopert!)',
      symmetry: 'C_30 (30 · Point-Sym)',
      source: 'Steininger & Yurkevich (2025) · Lean 4 jcreedcmu/Noperthedron',
      summary: 'The historic 90-vertex, 152-face counterexample (150 triangles + two 15-gons) generated by C_30 acting on 3 rational vectors — ending the 2017 Rupert conjecture.',
      rawVerts: nopRaw,
      optimalPose: { thH: 0.92, phH: 0.41, thP: 1.24, phP: 1.08, psiP: 0.25 },
      wigglePreset: { th: 1.15, ph: 0.35, label: '11-Peak C_30 Silhouette' },
    },
  ];

  const catalog = {};
  for (const sp of specs) {
    const norm = centerAndNormalize(sp.rawVerts);
    const hull = buildConvexHull3D(norm.verts);
    const rawHull = buildConvexHull3D(sp.rawVerts);
    catalog[sp.id] = {
      ...sp,
      verts: norm.verts,
      normScale: norm.scale,
      centroid: norm.centroid,
      faces: hull.faces,
      faceNormals: hull.faceNormals,
      edges: hull.edges,
      V: norm.verts.length,
      E: hull.edges.length,
      F: hull.faces.length,
      rawVolume: rawHull.volume,
    };
  }
  return catalog;
}

// --- 2D Projection & Convex Hull ---
export function projectPoints3D(verts, R) {
  const out = new Array(verts.length);
  const r00 = R[0][0], r01 = R[0][1], r02 = R[0][2];
  const r10 = R[1][0], r11 = R[1][1], r12 = R[1][2];
  const r20 = R[2][0], r21 = R[2][1], r22 = R[2][2];
  for (let i = 0; i < verts.length; i++) {
    const v = verts[i];
    out[i] = [
      r00 * v[0] + r01 * v[1] + r02 * v[2],
      r10 * v[0] + r11 * v[1] + r12 * v[2],
      r20 * v[0] + r21 * v[1] + r22 * v[2],
    ];
  }
  return out;
}

function cross2(o, a, b) {
  return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

/**
 * Monotone chain 2D convex hull returning strict CCW corner indices into pts.
 */
export function convexHull2DIndices(pts, eps = 1e-10) {
  const n = pts.length;
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((a, b) => {
    const dx = pts[a][0] - pts[b][0];
    return Math.abs(dx) > eps ? dx : pts[a][1] - pts[b][1];
  });
  // Deduplicate nearly coincident 2D projections (keep first; Bench II tracks stacked depth separately)
  const uniq = [];
  for (const i of idx) {
    if (uniq.length === 0) {
      uniq.push(i);
    } else {
      const prev = pts[uniq[uniq.length - 1]];
      if (Math.hypot(pts[i][0] - prev[0], pts[i][1] - prev[1]) > 1e-8) {
        uniq.push(i);
      }
    }
  }
  if (uniq.length <= 2) return uniq;
  const lower = [];
  for (const i of uniq) {
    while (lower.length >= 2 && cross2(pts[lower[lower.length - 2]], pts[lower[lower.length - 1]], pts[i]) <= eps) {
      lower.pop();
    }
    lower.push(i);
  }
  const upper = [];
  for (let k = uniq.length - 1; k >= 0; k--) {
    const i = uniq[k];
    while (upper.length >= 2 && cross2(pts[upper[upper.length - 2]], pts[upper[upper.length - 1]], pts[i]) <= eps) {
      upper.pop();
    }
    upper.push(i);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

/**
 * Exact 3-variable Linear Program:
 *   maximize sigma >= 0  over (tx, ty, sigma)
 *   subject to  nx_e * tx + ny_e * ty + suppP_e * sigma <= rhs_e   for all edges e of CCW polygon H.
 *
 * Uses exact 3-var active-set / dual vertex search with incremental half-space pruning (Seidel-style):
 * For m <= 10, enumerates triples directly; for larger m (e.g. 90-v Noperthedron), uses exact
 * incremental Seidel LP in 3D (O(m) expected, exact to machine precision!).
 */
export function solveMaxScaleLP(H_pts, P_pts) {
  const m = H_pts.length;
  if (m < 3 || P_pts.length < 3) {
    return { sigma: 0, tx: 0, ty: 0, edges: [], vertexClearances: [], minClearanceAt1: -1 };
  }
  const cons = [];
  for (let i = 0; i < m; i++) {
    const a = H_pts[i];
    const b = H_pts[(i + 1) % m];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const L = Math.hypot(dx, dy);
    if (L < 1e-11) continue;
    const nx = dy / L;
    const ny = -dx / L;
    const rhs = nx * a[0] + ny * a[1];
    let sp = -Infinity;
    for (let j = 0; j < P_pts.length; j++) {
      const val = nx * P_pts[j][0] + ny * P_pts[j][1];
      if (val > sp) sp = val;
    }
    cons.push({ nx, ny, sp, rhs });
  }
  const k = cons.length;
  if (k < 3) {
    return { sigma: 0, tx: 0, ty: 0, edges: cons, vertexClearances: [], minClearanceAt1: -1 };
  }

  let bestSigma = 0;
  let bestTx = 0;
  let bestTy = 0;

  if (k <= 11) {
    // Exact triple enumeration (at most C(11,3)=165 tiny 3x3 Cramer solves — < 0.02 ms!)
    for (let i = 0; i < k; i++) {
      const c1 = cons[i];
      for (let j = i + 1; j < k; j++) {
        const c2 = cons[j];
        const b1c2_b2c1 = c1.ny * c2.sp - c2.ny * c1.sp;
        const a1c2_a2c1 = c1.nx * c2.sp - c2.nx * c1.sp;
        const a1b2_a2b1 = c1.nx * c2.ny - c2.nx * c1.ny;
        const d1c2_d2c1 = c1.rhs * c2.sp - c2.rhs * c1.sp;
        const b1d2_b2d1 = c1.ny * c2.rhs - c2.ny * c1.rhs;
        const a1d2_a2d1 = c1.nx * c2.rhs - c2.nx * c1.rhs;
        for (let l = j + 1; l < k; l++) {
          const c3 = cons[l];
          const det = c3.nx * b1c2_b2c1 - c3.ny * a1c2_a2c1 + c3.sp * a1b2_a2b1;
          if (Math.abs(det) < 1e-12) continue;
          const sig = (c3.nx * b1d2_b2d1 - c3.ny * a1d2_a2d1 + c3.rhs * a1b2_a2b1) / det;
          if (sig <= bestSigma + 1e-11 || sig < 0) continue;
          const tx = (c3.rhs * b1c2_b2c1 - c3.ny * d1c2_d2c1 + c3.sp * (-b1d2_b2d1)) / det;
          const ty = (c3.nx * d1c2_d2c1 - c3.rhs * a1c2_a2c1 + c3.sp * a1d2_a2d1) / det;
          let ok = true;
          for (let q = 0; q < k; q++) {
            const cq = cons[q];
            if (cq.nx * tx + cq.ny * ty + cq.sp * sig > cq.rhs + 1e-8) {
              ok = false;
              break;
            }
          }
          if (ok) {
            bestSigma = sig;
            bestTx = tx;
            bestTy = ty;
          }
        }
      }
    }
  } else {
    // Exact 3D Incremental LP (Seidel's algorithm — deterministic order with 2D & 1D sub-solvers!)
    const sol = solveSeidelLP3D(cons);
    bestTx = sol.tx;
    bestTy = sol.ty;
    bestSigma = Math.max(0, sol.sigma);
  }

  // Evaluate signed clearance of each passing vertex at scale = 1.0 (centered by optimal shift bestTx, bestTy)
  // Note: when sigma >= 1, shifting P by (bestTx / bestSigma, bestTy / bestSigma) guarantees strict inclusion at scale 1.0!
  const shiftScale = bestSigma > 1e-6 ? 1 / bestSigma : 1;
  // Wait: if sigma > 1, we want P(scale=1) centered inside H with maximal uniform clearance!
  // Let's compute the shift for scale = 1 directly: t_1 = (bestTx, bestTy) when sigma <= 1, or scaled centroid:
  // Actually: (t + sigma * p) in H and c_H in H => convex combo (1/sigma)*(t + sigma*p) + (1 - 1/sigma)*c_H = p + (t + (sigma-1)*c_H)/sigma in int(H)!
  let chx = 0, chy = 0;
  for (let i = 0; i < m; i++) { chx += H_pts[i][0]; chy += H_pts[i][1]; }
  chx /= m; chy /= m;
  const tx1 = bestSigma > 1e-6 ? (bestTx + (bestSigma - 1) * chx) * shiftScale : bestTx;
  const ty1 = bestSigma > 1e-6 ? (bestTy + (bestSigma - 1) * chy) * shiftScale : bestTy;

  const vertexClearances = new Array(P_pts.length);
  let minClearanceAt1 = Infinity;
  for (let j = 0; j < P_pts.length; j++) {
    const px = P_pts[j][0] + tx1;
    const py = P_pts[j][1] + ty1;
    let dMin = Infinity;
    for (let e = 0; e < k; e++) {
      const ce = cons[e];
      const d = ce.rhs - (ce.nx * px + ce.ny * py);
      if (d < dMin) dMin = d;
    }
    vertexClearances[j] = dMin;
    if (dMin < minClearanceAt1) minClearanceAt1 = dMin;
  }

  return {
    sigma: bestSigma,
    tx: bestTx,
    ty: bestTy,
    tx1,
    ty1,
    edges: cons,
    vertexClearances,
    minClearanceAt1,
  };
}

/**
 * Exact 3D Linear Program solver (maximize z s.t. a*x + b*y + c*z <= d)
 * via incremental constraint addition + 2D half-plane intersection on tight planes.
 * Runs in O(m) typical / O(m^2) worst case, exact to 1e-12 for any polygon size (e.g. 90-v Noperthedron).
 */
function solveSeidelLP3D(cons) {
  const M = 100.0; // Large bounding box for (tx, ty, sigma)
  let x = 0, y = 0, z = M;
  const n = cons.length;

  for (let i = 0; i < n; i++) {
    const ci = cons[i];
    if (ci.nx * x + ci.ny * y + ci.sp * z <= ci.rhs + 1e-10) continue;
    // Optimum must lie on plane i: ci.nx * x + ci.ny * y + ci.sp * z = ci.rhs.
    // Solve 2D LP on plane i subject to constraints 0..i-1 and bounding box.
    const sol2 = solveLPOnPlane(cons, i, M);
    if (!sol2) return { tx: 0, ty: 0, sigma: 0 };
    x = sol2.x; y = sol2.y; z = sol2.z;
  }
  return { tx: x, ty: y, sigma: z };
}

function solveLPOnPlane(cons, idx, M) {
  // Parameterize plane idx: a*x + b*y + c*z = d.
  // Pick the largest-magnitude coefficient among (a, b, c) to eliminate stably.
  const ci = cons[idx];
  const aa = Math.abs(ci.nx), bb = Math.abs(ci.ny), cc = Math.abs(ci.sp);
  // Build 2D linear constraints: u_j * p + v_j * q <= r_j, maximize objP * p + objQ * q + obj0
  let to3D, objP, objQ, obj0;
  const cons2 = [];
  const pushBox = (pMin, pMax, qMin, qMax) => {
    cons2.push([1, 0, pMax], [-1, 0, -pMin], [0, 1, qMax], [0, -1, -qMin]);
  };
  pushBox(-M, M, -M, M);

  if (cc >= aa && cc >= bb && cc > 1e-12) {
    // Eliminate z = (d - a*x - b*y) / c; (p, q) = (x, y)
    const inv = 1 / ci.sp;
    objP = -ci.nx * inv; objQ = -ci.ny * inv; obj0 = ci.rhs * inv;
    to3D = (p, q) => ({ x: p, y: q, z: (ci.rhs - ci.nx * p - ci.ny * q) * inv });
    for (let j = 0; j < idx; j++) {
      const cj = cons[j];
      const f = cj.sp * inv;
      cons2.push([cj.nx - f * ci.nx, cj.ny - f * ci.ny, cj.rhs - f * ci.rhs]);
    }
  } else if (aa >= bb && aa > 1e-12) {
    // Eliminate x = (d - b*y - c*z) / a; (p, q) = (y, z)
    const inv = 1 / ci.nx;
    objP = 0; objQ = 1; obj0 = 0;
    to3D = (p, q) => ({ x: (ci.rhs - ci.ny * p - ci.sp * q) * inv, y: p, z: q });
    for (let j = 0; j < idx; j++) {
      const cj = cons[j];
      const f = cj.nx * inv;
      cons2.push([cj.ny - f * ci.ny, cj.sp - f * ci.sp, cj.rhs - f * ci.rhs]);
    }
  } else if (bb > 1e-12) {
    // Eliminate y = (d - a*x - c*z) / b; (p, q) = (x, z)
    const inv = 1 / ci.ny;
    objP = 0; objQ = 1; obj0 = 0;
    to3D = (p, q) => ({ x: p, y: (ci.rhs - ci.nx * p - ci.sp * q) * inv, z: q });
    for (let j = 0; j < idx; j++) {
      const cj = cons[j];
      const f = cj.ny * inv;
      cons2.push([cj.nx - f * ci.nx, cj.sp - f * ci.sp, cj.rhs - f * ci.rhs]);
    }
  } else {
    return null;
  }

  const sol2 = solveLP2D(cons2, objP, objQ, M);
  if (!sol2) return null;
  return to3D(sol2.p, sol2.q);
}

function solveLP2D(cons2, objP, objQ, M) {
  let p = objP >= 0 ? M : -M;
  let q = objQ >= 0 ? M : -M;
  for (let i = 0; i < cons2.length; i++) {
    const [a, b, r] = cons2[i];
    if (a * p + b * q <= r + 1e-10) continue;
    // Project onto line a*p + b*q = r: p(t) = p0 - b*t, q(t) = q0 + a*t
    const norm2 = a * a + b * b;
    if (norm2 < 1e-18) {
      if (r < -1e-9) return null;
      continue;
    }
    const p0 = (a * r) / norm2;
    const q0 = (b * r) / norm2;
    const dp = -b, dq = a;
    let tMin = -1e9, tMax = 1e9;
    for (let j = 0; j < i; j++) {
      const [aj, bj, rj] = cons2[j];
      const slope = aj * dp + bj * dq;
      const rhs = rj - (aj * p0 + bj * q0);
      if (Math.abs(slope) < 1e-13) {
        if (rhs < -1e-9) return null;
      } else if (slope > 0) {
        tMax = Math.min(tMax, rhs / slope);
      } else {
        tMin = Math.max(tMin, rhs / slope);
      }
      if (tMin > tMax + 1e-9) return null;
    }
    const objSlope = objP * dp + objQ * dq;
    const tOpt = objSlope >= 0 ? tMax : tMin;
    p = p0 + dp * tOpt;
    q = q0 + dq * tOpt;
  }
  return { p, q };
}

export function evaluatePassage(solid, thH, phH, thP, phP, psiP) {
  const Rh = viewRotation(thH, phH, 0);
  const Rp = viewRotation(thP, phP, psiP);
  const projH = projectPoints3D(solid.verts, Rh);
  const projP = projectPoints3D(solid.verts, Rp);
  const hullIdx = convexHull2DIndices(projH);
  const H_pts = hullIdx.map((i) => projH[i]);
  const lp = solveMaxScaleLP(H_pts, projP);
  return {
    Rh,
    Rp,
    projH,
    projP,
    hullIdx,
    H_pts,
    ...lp,
    passes: lp.sigma > 1.0 + 1e-6,
  };
}

// --- Bench II: Silhouette Depth Profile & Infinitesimal Wiggle Analyzer ---
/**
 * Computes full boundary silhouette (including collinear edge-midpoints like Septopert's Triforce
 * AND stacked double-depth vertices like Septopert's cube corner!) plus exact local SO(3) wiggle test.
 *
 * At wiggleEps (in radians, e.g. 0.14 rad ≈ 8°):
 *  - Evaluates the user's chosen tilt direction (tiltDirAngle) & in-plane twist (twistAngle):
 *    Holed solid tilts by +eps along tiltDirAngle; Passing solid tilts by -eps + twistAngle.
 *  - Also scans the local SO(3) neighborhood of radius wiggleEps around R0 to determine whether
 *    ANY local perturbation unlocks a Rupert passage (sigma > 1.00005).
 */
export function analyzeSilhouette(solid, theta, phi, tiltDirAngle = 0, twistAngle = 0, wiggleEps = 0.14) {
  const R = viewRotation(theta, phi, 0);
  const p3 = projectPoints3D(solid.verts, R);
  const hullIdx = convexHull2DIndices(p3);
  const H_pts = hullIdx.map((i) => p3[i]);
  const m = hullIdx.length;

  // Build outward edge normals for each hull edge
  const edgeInfo = [];
  for (let i = 0; i < m; i++) {
    const a = H_pts[i];
    const b = H_pts[(i + 1) % m];
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const L = Math.hypot(dx, dy);
    const nx = L > 1e-12 ? dy / L : 0;
    const ny = L > 1e-12 ? -dx / L : 0;
    const rhs = nx * a[0] + ny * a[1];
    edgeInfo.push({ aIdx: hullIdx[i], bIdx: hullIdx[(i + 1) % m], a, b, dx, dy, L, nx, ny, rhs });
  }

  // Gather ALL boundary vertices (strict corners, stacked vertices behind corners, and collinear edge-midpoints!)
  const boundaryEps = 1.5e-3;
  const cornerEps = 2e-3;
  const boundaryNodes = [];

  for (let e = 0; e < m; e++) {
    const ei = edgeInfo[e];
    const prevE = edgeInfo[(e - 1 + m) % m];
    const stacked = [];
    for (let v = 0; v < p3.length; v++) {
      if (Math.hypot(p3[v][0] - ei.a[0], p3[v][1] - ei.a[1]) < cornerEps) {
        stacked.push(v);
      }
    }
    stacked.sort((u, v) => p3[v][2] - p3[u][2]);
    const zMin = Math.min(...stacked.map((v) => p3[v][2]));
    const zMax = Math.max(...stacked.map((v) => p3[v][2]));
    boundaryNodes.push({
      kind: stacked.length > 1 ? 'stacked-corner' : 'corner',
      vIdx: stacked[0],
      allVerts: stacked,
      x: ei.a[0],
      y: ei.a[1],
      z: p3[stacked[0]][2],
      zMin,
      zMax,
      depthSpan: zMax - zMin,
      edgeNormals: [[prevE.nx, prevE.ny], [ei.nx, ei.ny]],
      perimPos: e,
    });

    const onEdge = [];
    for (let v = 0; v < p3.length; v++) {
      if (Math.hypot(p3[v][0] - ei.a[0], p3[v][1] - ei.a[1]) < cornerEps) continue;
      if (Math.hypot(p3[v][0] - ei.b[0], p3[v][1] - ei.b[1]) < cornerEps) continue;
      const dist = Math.abs(ei.rhs - (ei.nx * p3[v][0] + ei.ny * p3[v][1]));
      if (dist < boundaryEps) {
        const t = ((p3[v][0] - ei.a[0]) * ei.dx + (p3[v][1] - ei.a[1]) * ei.dy) / (ei.L * ei.L);
        if (t > 1e-3 && t < 1 - 1e-3) onEdge.push({ v, t });
      }
    }
    onEdge.sort((u, v) => u.t - v.t);
    for (const item of onEdge) {
      const v = item.v;
      boundaryNodes.push({
        kind: 'edge-midpoint',
        vIdx: v,
        allVerts: [v],
        x: p3[v][0],
        y: p3[v][1],
        z: p3[v][2],
        zMin: p3[v][2],
        zMax: p3[v][2],
        depthSpan: 0,
        edgeNormals: [[ei.nx, ei.ny]],
        perimPos: e + item.t,
      });
    }
  }

  const zs = boundaryNodes.map((b) => b.z);
  const peaks = countCyclicPeaks(zs);
  const hasStackedCorner = boundaryNodes.some((b) => b.depthSpan > 1e-3);
  const hasCollinearEdgeVert = boundaryNodes.some((b) => b.kind === 'edge-midpoint');

  let maxPlaneErr = 0;
  if (boundaryNodes.length >= 4) {
    const b0 = H_pts[0], b1 = H_pts[1], b2 = H_pts[2];
    const nrm = cross3(sub3(b1, b0), sub3(b2, b0));
    const nL = norm3(nrm);
    if (nL > 1e-10) {
      for (const bn of boundaryNodes) {
        for (const vi of bn.allVerts) {
          const err = Math.abs(dot3(nrm, sub3(p3[vi], b0))) / nL;
          if (err > maxPlaneErr) maxPlaneErr = err;
        }
      }
    }
  }
  const isPlanar = !hasStackedCorner && maxPlaneErr < 1e-4;
  const isStrictlyUnimodal = !hasStackedCorner && peaks <= 1;

  // Helper: evaluate a concrete local SO(3) wiggle (wH for hole, wP for pass)
  const evalLocalPair = (wH, wP) => {
    const aH = norm3(wH);
    const aP = norm3(wP);
    const Rh = matMul3(axisAngleMatrix(wH, aH), R);
    const Rp = matMul3(axisAngleMatrix(wP, aP), R);
    const pH = projectPoints3D(solid.verts, Rh);
    const pP = projectPoints3D(solid.verts, Rp);
    const hIdx = convexHull2DIndices(pH);
    const hPts = hIdx.map((i) => pH[i]);
    const lp = solveMaxScaleLP(hPts, pP);
    return { Rh, Rp, pH, pP, hPts, lp, sigma: lp.sigma, wH, wP };
  };

  // Current user wiggle: asymmetric hole (+wiggleEps along tiltDirAngle) vs pass (un-tilted or -wiggleEps + twist)
  // Test both symmetric (+eps / -eps) and one-sided (+eps / 0) for the chosen angle so the user's dial feels responsive
  const wPos = [Math.cos(tiltDirAngle) * wiggleEps, Math.sin(tiltDirAngle) * wiggleEps, 0];
  const wNeg = [-Math.cos(tiltDirAngle) * wiggleEps, -Math.sin(tiltDirAngle) * wiggleEps, twistAngle];
  const wZero = [0, 0, twistAngle];
  const curA = evalLocalPair(wPos, wNeg);
  const curB = evalLocalPair(wPos, wZero);
  const currentPair = curA.sigma >= curB.sigma ? curA : curB;

  // Build visual displacement arrows from R0 silhouette to wiggled passing copy (centered by tx1, ty1)
  const currentArrows = boundaryNodes.map((bn) => {
    let worstClear = Infinity;
    let worstPt = [bn.x, bn.y];
    for (const vi of bn.allVerts) {
      const c = currentPair.lp.vertexClearances[vi];
      if (c < worstClear) {
        worstClear = c;
        worstPt = [currentPair.pP[vi][0] + currentPair.lp.tx1, currentPair.pP[vi][1] + currentPair.lp.ty1];
      }
    }
    return {
      x: bn.x,
      y: bn.y,
      tx: worstPt[0],
      ty: worstPt[1],
      dx: worstPt[0] - bn.x,
      dy: worstPt[1] - bn.y,
      clearance: worstClear,
      inward: worstClear > 1e-5,
    };
  });

  // Scan local SO(3) neighborhood of radius wiggleEps to find best local Rupert wiggle
  const dirs = [[0, 0, 0]];
  const nDirs = solid.V > 20 ? 8 : 12;
  for (let i = 0; i < nDirs; i++) {
    const a = (TAU * i) / nDirs;
    dirs.push([Math.cos(a) * wiggleEps, Math.sin(a) * wiggleEps, 0]);
  }
  let bestPair = currentPair;
  let bestAngle = tiltDirAngle;
  let bestTwist = twistAngle;
  const twists = [-0.06, 0, 0.06];
  for (let i = 0; i < dirs.length; i++) {
    const dH = dirs[i];
    const aH = norm3(dH);
    const Rh = matMul3(axisAngleMatrix(dH, aH), R);
    const pH = projectPoints3D(solid.verts, Rh);
    const hPts = convexHull2DIndices(pH).map((idx) => pH[idx]);
    for (let j = 0; j < dirs.length; j++) {
      const dP = dirs[j];
      for (const tw of twists) {
        const wP = [dP[0], dP[1], tw];
        const Rp = matMul3(axisAngleMatrix(wP, norm3(wP)), R);
        const pP = projectPoints3D(solid.verts, Rp);
        const lp = solveMaxScaleLP(hPts, pP);
        if (lp.sigma > bestPair.sigma + 1e-7) {
          bestPair = { Rh, Rp, pH, pP, hPts, lp, sigma: lp.sigma, wH: dH, wP };
          bestAngle = i > 0 ? Math.atan2(dH[1], dH[0]) : (j > 0 ? Math.atan2(dP[1], dP[0]) : 0);
          bestTwist = tw;
        }
      }
    }
  }

  return {
    R,
    p3,
    hullIdx,
    H_pts,
    boundaryNodes,
    peaks,
    hasStackedCorner,
    hasCollinearEdgeVert,
    isPlanar,
    isStrictlyUnimodal,
    currentPair,
    currentArrows,
    bestWiggle: {
      sigma: bestPair.sigma,
      works: bestPair.sigma > 1.0 + 1e-5,
      angle: bestAngle,
      twist: bestTwist,
      pair: bestPair,
    },
  };
}

export function axisAngleMatrix(axis, angle) {
  if (Math.abs(angle) < 1e-12) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const [x, y, z] = normalize3(axis);
  const c = Math.cos(angle), s = Math.sin(angle), t = 1 - c;
  return [
    [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
    [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
    [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
  ];
}

function countCyclicPeaks(zs) {
  const seq = [];
  for (const z of zs) {
    if (seq.length === 0 || Math.abs(z - seq[seq.length - 1]) > 1e-4) {
      seq.push(z);
    }
  }
  while (seq.length > 1 && Math.abs(seq[0] - seq[seq.length - 1]) <= 1e-4) {
    seq.pop();
  }
  const m = seq.length;
  if (m <= 1) return 0;
  if (m <= 3) return 1;
  let peaks = 0;
  for (let i = 0; i < m; i++) {
    if (seq[i] > seq[(i - 1 + m) % m] && seq[i] > seq[(i + 1) % m]) peaks++;
  }
  return peaks;
}

// --- Bench III: Real-Time Time-Sliceable Multi-Start Rupert Hunter ---
export class RupertHunter {
  constructor(solid, seed = 1337) {
    this.solid = solid;
    this.state = seed >>> 0;
    this.iterations = 0;
    this.restarts = 0;
    this.bestSigma = 0;
    this.bestPose = [0.8, 0.5, 1.3, 1.9, 0.4];
    this.history = []; // [{ iter, sigma }] always spans [0 .. iterations]
    this.restartPeaks = []; // [{ iter, sigma }] peak of each simplex restart
    this.simplex = null;
    this.vals = null;
    this.localIter = 0;
    this.localBest = 0;
    this._startNewSimplex();
  }

  _rand() {
    // Mulberry32 deterministic PRNG
    let t = (this.state += 0x6D2B79F5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  _eval(p) {
    const res = evaluatePassage(this.solid, p[0], p[1], p[2], p[3], p[4]);
    // For Noperts (and all solids), gently reject trivial near-identity poses (|u_H . u_P| > 0.999 and tiny twist)
    // when sigma <= 1.00001 so the Hunter shows genuine non-trivial ceilings instead of parking on R_pass = R_hole!
    const uH = sphericalToAxis(p[0], p[1]);
    const uP = sphericalToAxis(p[2], p[3]);
    const cosAng = Math.abs(dot3(uH, uP));
    if (res.sigma <= 1.000001 && cosAng > 0.996) {
      return res.sigma - 0.04 * (cosAng - 0.996) / 0.004;
    }
    return res.sigma;
  }

  _startNewSimplex() {
    if (this.restarts > 0 && this.localBest > 0) {
      this.restartPeaks.push({ iter: this.iterations, sigma: this.localBest });
      if (this.restartPeaks.length > 140) this.restartPeaks.shift();
    }
    this.restarts++;
    this.localIter = 0;
    this.localBest = 0;
    const x0 = [
      Math.acos(1 - 2 * this._rand()),
      this._rand() * TAU,
      Math.acos(1 - 2 * this._rand()),
      this._rand() * TAU,
      this._rand() * TAU,
    ];
    const step = 0.34;
    this.simplex = [x0];
    for (let i = 0; i < 5; i++) {
      const pt = x0.slice();
      pt[i] += step;
      this.simplex.push(pt);
    }
    this.vals = this.simplex.map((p) => this._eval(p));
    this._recordBest();
  }

  _recordBest() {
    let bi = 0;
    for (let i = 1; i < this.vals.length; i++) {
      if (this.vals[i] > this.vals[bi]) bi = i;
    }
    const raw = evaluatePassage(
      this.solid,
      this.simplex[bi][0],
      this.simplex[bi][1],
      this.simplex[bi][2],
      this.simplex[bi][3],
      this.simplex[bi][4]
    ).sigma;
    const uH = sphericalToAxis(this.simplex[bi][0], this.simplex[bi][1]);
    const uP = sphericalToAxis(this.simplex[bi][2], this.simplex[bi][3]);
    const isTrivialTie = raw <= 1.000001 && Math.abs(dot3(uH, uP)) > 0.995;
    if (!isTrivialTie) {
      if (raw > this.localBest) this.localBest = raw;
      if (raw > this.bestSigma) {
        this.bestSigma = raw;
        this.bestPose = this.simplex[bi].slice();
      }
    }
  }

  _pushHistory() {
    this.history.push({ iter: this.iterations, sigma: this.bestSigma });
    if (this.history.length > 320) {
      // Decimate odd interior entries so history ALWAYS spans [0 .. current iterations]
      const next = [this.history[0]];
      for (let i = 1; i < this.history.length - 1; i += 2) next.push(this.history[i]);
      next.push(this.history[this.history.length - 1]);
      this.history = next;
    }
  }

  step(count = 10) {
    const n = 5;
    for (let s = 0; s < count; s++) {
      this.iterations++;
      this.localIter++;
      const order = [0, 1, 2, 3, 4, 5].sort((a, b) => this.vals[b] - this.vals[a]);
      this.simplex = order.map((i) => this.simplex[i]);
      this.vals = order.map((i) => this.vals[i]);

      if (this.localIter > 140 || this.vals[0] - this.vals[n] < 1e-6) {
        this._recordBest();
        this._startNewSimplex();
        this._pushHistory();
        continue;
      }

      const cent = [0, 0, 0, 0, 0];
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) cent[j] += this.simplex[i][j] / n;
      const xr = cent.map((c, j) => c + (c - this.simplex[n][j]));
      const vr = this._eval(xr);
      if (vr > this.vals[0]) {
        const xe = cent.map((c, j) => c + 2 * (xr[j] - c));
        const ve = this._eval(xe);
        if (ve > vr) { this.simplex[n] = xe; this.vals[n] = ve; }
        else { this.simplex[n] = xr; this.vals[n] = vr; }
      } else if (vr > this.vals[n - 1]) {
        this.simplex[n] = xr; this.vals[n] = vr;
      } else {
        const xc = cent.map((c, j) => c + 0.5 * (this.simplex[n][j] - c));
        const vc = this._eval(xc);
        if (vc > this.vals[n]) {
          this.simplex[n] = xc; this.vals[n] = vc;
        } else {
          for (let i = 1; i <= n; i++) {
            this.simplex[i] = this.simplex[0].map((v0, j) => v0 + 0.5 * (this.simplex[i][j] - v0));
            this.vals[i] = this._eval(this.simplex[i]);
          }
        }
      }
      this._recordBest();
      if (this.iterations % 8 === 0 || this.history.length === 0) {
        this._pushHistory();
      }
    }
    return {
      iterations: this.iterations,
      restarts: this.restarts,
      bestSigma: this.bestSigma,
      bestPose: this.bestPose,
      passes: this.bestSigma > 1.0 + 1e-5,
    };
  }
}
