import {
  TAU,
  createPolyhedraCatalog,
  evaluatePassage,
  analyzeSilhouette,
  RupertHunter,
  viewRotation,
  axisToSpherical,
  sphericalToAxis,
  matMul3,
  matTranspose3,
  matVec3,
  dot3,
  sub3,
  add3,
  scale3,
  normalize3,
  convexHull2DIndices,
} from './rupert_math.js';

const CATALOG = createPolyhedraCatalog();
const SOLID_ORDER = [
  'cube',
  'septopert',
  'tetrahedron',
  'octahedron',
  'icosahedron',
  'dodecahedron',
  'snub_cube',
  'noperthedron',
];

const RAD2DEG = 180 / Math.PI;

// --- Application State ---
const state = {
  bench: 'bench1',
  solidId: 'cube',

  // Bench I pose (in radians)
  thH: CATALOG.cube.optimalPose.thH,
  phH: CATALOG.cube.optimalPose.phH,
  thP: CATALOG.cube.optimalPose.thP,
  phP: CATALOG.cube.optimalPose.phP,
  psiP: CATALOG.cube.optimalPose.psiP,
  scaleMode: 'identical', // 'identical' | 'max'
  slideS: 0.0,
  slidePlaying: false,
  slideDir: 1,

  // Bench I 3D camera spherical orbit (in Holed Tunnel frame!)
  camYaw: 0.62,
  camPitch: 0.42,

  // Bench II silhouette view & wiggle controls
  b2Th: CATALOG.septopert.wigglePreset.th,
  b2Ph: CATALOG.septopert.wigglePreset.ph,
  b2TiltDir: 0.0,
  b2Eps: 0.14,
  b2Twist: 0.0,

  // Bench III Rupert Hunter
  hunter: null,
  hunterRunning: false,

  hidden: false,
};

// --- DOM References ---
const $ = (id) => document.getElementById(id);
const els = {
  solidStrip: $('solidStrip'),
  topSigma: $('topSigma'),
  topBadge: $('topBadge'),
  topSub: $('topSub'),
  blueprintCanvas: $('blueprintCanvas'),
  tunnel3dCanvas: $('tunnel3dCanvas'),
  wiggleCanvas: $('wiggleCanvas'),
  depthProfileCanvas: $('depthProfileCanvas'),
  hunterChartCanvas: $('hunterChartCanvas'),
  hunterPreviewCanvas: $('hunterPreviewCanvas'),
  tSigma: $('tSigma'),
  tMargin: $('tMargin'),
  tShift: $('tShift'),
  tTopo: $('tTopo'),
  slThH: $('slThH'),
  slPhH: $('slPhH'),
  slThP: $('slThP'),
  slPhP: $('slPhP'),
  slPsiP: $('slPsiP'),
  valThH: $('valThH'),
  valPhH: $('valPhH'),
  valThP: $('valThP'),
  valPhP: $('valPhP'),
  valPsiP: $('valPsiP'),
  slidePlayBtn: $('slidePlayBtn'),
  slideScrubber: $('slideScrubber'),
  scaleIdenticalBtn: $('scaleIdenticalBtn'),
  scaleMaxBtn: $('scaleMaxBtn'),
  b1SpecialPresets: $('b1SpecialPresets'),
  b1SolidBlurb: $('b1SolidBlurb'),
  b2Badge: $('b2Badge'),
  b2PeakTag: $('b2PeakTag'),
  b2DiagNote: $('b2DiagNote'),
  slTiltDir: $('slTiltDir'),
  slWiggleEps: $('slWiggleEps'),
  slWiggleTwist: $('slWiggleTwist'),
  valTiltDir: $('valTiltDir'),
  valWiggleEps: $('valWiggleEps'),
  valWiggleTwist: $('valWiggleTwist'),
  hSolidLabel: $('hSolidLabel'),
  btnHunterToggle: $('btnHunterToggle'),
  hIters: $('hIters'),
  hRestarts: $('hRestarts'),
  hBestSigma: $('hBestSigma'),
  hVerdict: $('hVerdict'),
  hBadge: $('hBadge'),
  lineageTableBody: $('lineageTableBody'),
};

// --- Helper: High-DPI Canvas Setup ---
function prepCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(240, Math.round(rect.width || canvas.width));
  const h = Math.max(180, Math.round(rect.height || canvas.height));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawBlueprintGrid(ctx, w, h) {
  ctx.fillStyle = '#070b12';
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(94, 178, 224, 0.07)';
  ctx.lineWidth = 1;
  const step = 28;
  ctx.beginPath();
  for (let x = (w / 2) % step; x < w; x += step) {
    ctx.moveTo(x, 0); ctx.lineTo(x, h);
  }
  for (let y = (h / 2) % step; y < h; y += step) {
    ctx.moveTo(0, y); ctx.lineTo(w, y);
  }
  ctx.stroke();

  // Subtle crosshairs
  ctx.strokeStyle = 'rgba(94, 178, 224, 0.14)';
  ctx.beginPath();
  ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h);
  ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2);
  ctx.stroke();
}

// --- Solid Selection & UI Sync ---
function selectSolid(id, snapOptimal = true) {
  if (!CATALOG[id]) return;
  state.solidId = id;
  const s = CATALOG[id];

  if (snapOptimal) {
    const p = s.optimalPose;
    state.thH = p.thH; state.phH = p.phH;
    state.thP = p.thP; state.phP = p.phP; state.psiP = p.psiP;
    state.slideS = 0.0;
    els.slideScrubber.value = '0';
  }
  state.b2Th = s.wigglePreset.th;
  state.b2Ph = s.wigglePreset.ph;
  state.b2TiltDir = 0;
  state.b2Twist = 0;

  // Reset hunter for newly selected solid
  state.hunterRunning = false;
  state.hunter = new RupertHunter(s, 100 + SOLID_ORDER.indexOf(id) * 37);
  updateHunterButton();

  syncSolidPills();
  syncSliders();
  renderSpecialPresets();
  renderLineageTable();
  renderActiveBench();
}

function syncSolidPills() {
  els.solidStrip.innerHTML = '';
  for (const id of SOLID_ORDER) {
    const s = CATALOG[id];
    const btn = document.createElement('button');
    btn.className = `solid-pill${id === state.solidId ? ' active' : ''}`;
    btn.innerHTML = `<span class="s-dot ${s.status}"></span>${s.shortName} <span class="s-meta">V=${s.V}</span>`;
    btn.addEventListener('click', () => selectSolid(id, true));
    els.solidStrip.appendChild(btn);
  }
}

function syncSliders() {
  const wrap = (v) => ((v % TAU) + TAU) % TAU;
  els.slThH.value = Math.max(0.001, Math.min(Math.PI - 0.001, state.thH)).toFixed(3);
  els.slPhH.value = wrap(state.phH).toFixed(3);
  els.slThP.value = Math.max(0, Math.min(Math.PI, state.thP)).toFixed(3);
  els.slPhP.value = wrap(state.phP).toFixed(3);
  els.slPsiP.value = wrap(state.psiP).toFixed(3);
  els.valThH.textContent = `${(state.thH * RAD2DEG).toFixed(1)}°`;
  els.valPhH.textContent = `${(wrap(state.phH) * RAD2DEG).toFixed(1)}°`;
  els.valThP.textContent = `${(state.thP * RAD2DEG).toFixed(1)}°`;
  els.valPhP.textContent = `${(wrap(state.phP) * RAD2DEG).toFixed(1)}°`;
  els.valPsiP.textContent = `${(wrap(state.psiP) * RAD2DEG).toFixed(1)}°`;

  els.slTiltDir.value = wrap(state.b2TiltDir).toFixed(2);
  els.slWiggleEps.value = state.b2Eps.toFixed(3);
  els.slWiggleTwist.value = state.b2Twist.toFixed(3);
  els.valTiltDir.textContent = `${(wrap(state.b2TiltDir) * RAD2DEG).toFixed(0)}°`;
  els.valWiggleEps.textContent = `${(state.b2Eps * RAD2DEG).toFixed(1)}°`;
  els.valWiggleTwist.textContent = `${(state.b2Twist * RAD2DEG).toFixed(1)}°`;
}

function renderSpecialPresets() {
  const s = CATALOG[state.solidId];
  els.b1SolidBlurb.textContent = s.summary;
  els.b1SpecialPresets.innerHTML = '';
  if (s.specialViews) {
    for (const sv of s.specialViews) {
      const b = document.createElement('button');
      b.className = 'mini-btn';
      b.textContent = `View: ${sv.name}`;
      b.addEventListener('click', () => {
        state.thH = sv.th; state.phH = sv.ph;
        state.thP = sv.th + 0.14; state.phP = sv.ph + 0.18; state.psiP = 0.08;
        syncSliders();
        renderBench1();
      });
      els.b1SpecialPresets.appendChild(b);
    }
  }
}

function updateGlobalVerdict(solid, res) {
  const passes = res.passes;
  els.topSigma.textContent = `${res.sigma.toFixed(6)}×`;
  els.topSigma.className = `sigma-big${passes ? '' : ' blocked'}`;
  els.topBadge.textContent = passes ? 'RUPERT PASSAGE' : (solid.status === 'nopert' ? 'BLOCKED · NOPERT' : 'BLOCKED POSE');
  els.topBadge.className = `verdict-badge ${passes ? 'pass' : 'fail'}`;
  const marginStr = `${res.minClearanceAt1 >= 0 ? '+' : ''}${res.minClearanceAt1.toFixed(4)}`;
  els.topSub.textContent = `${solid.name} · V=${solid.V} E=${solid.E} F=${solid.F} · Clearance ${marginStr}`;
  return marginStr;
}

// --- BENCH I RENDERING ---
function renderBench1() {
  const solid = CATALOG[state.solidId];
  const res = evaluatePassage(solid, state.thH, state.phH, state.thP, state.phP, state.psiP);

  // Update header & telemetry
  const passes = res.passes;
  const marginStr = updateGlobalVerdict(solid, res);

  els.tSigma.textContent = `${res.sigma.toFixed(6)}×`;
  els.tSigma.style.color = passes ? 'var(--emerald)' : 'var(--coral)';
  els.tMargin.textContent = marginStr;
  els.tMargin.style.color = res.minClearanceAt1 > 1e-5 ? 'var(--emerald)' : 'var(--coral)';
  els.tShift.textContent = `(${res.tx1.toFixed(3)}, ${res.ty1.toFixed(3)})`;
  els.tTopo.textContent = `V=${solid.V} · E=${solid.E} · F=${solid.F}`;

  drawBlueprint2D(els.blueprintCanvas, solid, res, true);
  drawTunnel3D(solid, res);
}

function drawBlueprint2D(canvas, solid, res, showDetailedLabels) {
  const { ctx, w, h } = prepCanvas(canvas);
  drawBlueprintGrid(ctx, w, h);

  const cx = w / 2, cy = h / 2 + 6;
  const Rscale = Math.min(w, h) * 0.315;
  const toScreen = (x, y) => [cx + x * Rscale, cy - y * Rscale];

  const useScale = state.scaleMode === 'max' ? res.sigma : 1.0;
  const shiftX = state.scaleMode === 'max' ? res.tx : res.tx1;
  const shiftY = state.scaleMode === 'max' ? res.ty : res.ty1;

  // 1) Holed Shadow Polygon H (glowing brass/gold)
  if (res.H_pts.length >= 3) {
    ctx.save();
    ctx.beginPath();
    res.H_pts.forEach((p, i) => {
      const [sx, sy] = toScreen(p[0], p[1]);
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    });
    ctx.closePath();
    ctx.fillStyle = res.passes ? 'rgba(52, 211, 153, 0.08)' : 'rgba(240, 192, 90, 0.08)';
    ctx.fill();
    ctx.lineWidth = 2.4;
    ctx.strokeStyle = '#f0c05a';
    ctx.stroke();
    ctx.restore();
  }

  // Subtle internal wireframe of Holed Solid (helps read 3D depth like the Triforce!)
  ctx.save();
  ctx.strokeStyle = 'rgba(240, 192, 90, 0.24)';
  ctx.lineWidth = solid.V > 30 ? 0.65 : 1.0;
  ctx.beginPath();
  for (const [a, b] of solid.edges) {
    const [ax, ay] = toScreen(res.projH[a][0], res.projH[a][1]);
    const [bx, by] = toScreen(res.projH[b][0], res.projH[b][1]);
    ctx.moveTo(ax, ay); ctx.lineTo(bx, by);
  }
  ctx.stroke();
  ctx.restore();

  // 2) Passing Shadow Polygon P (shifted & scaled)
  const pScreen = res.projP.map((p) => [p[0] * useScale + shiftX, p[1] * useScale + shiftY]);
  const pHullIdx = convexHull2DIndices(pScreen);
  if (pHullIdx.length >= 3) {
    ctx.save();
    ctx.beginPath();
    pHullIdx.forEach((idx, i) => {
      const [sx, sy] = toScreen(pScreen[idx][0], pScreen[idx][1]);
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    });
    ctx.closePath();
    ctx.fillStyle = res.passes ? 'rgba(94, 234, 212, 0.16)' : 'rgba(251, 113, 133, 0.13)';
    ctx.fill();
    ctx.lineWidth = 2.1;
    ctx.strokeStyle = res.passes ? '#5eead4' : '#fb7185';
    ctx.stroke();
    ctx.restore();
  }

  // Internal edges of Passing Solid
  ctx.save();
  ctx.strokeStyle = res.passes ? 'rgba(94, 234, 212, 0.34)' : 'rgba(251, 113, 133, 0.32)';
  ctx.lineWidth = solid.V > 30 ? 0.6 : 1.05;
  ctx.beginPath();
  for (const [a, b] of solid.edges) {
    const [ax, ay] = toScreen(pScreen[a][0], pScreen[a][1]);
    const [bx, by] = toScreen(pScreen[b][0], pScreen[b][1]);
    ctx.moveTo(ax, ay); ctx.lineTo(bx, by);
  }
  ctx.stroke();
  ctx.restore();

  // 3) Highlight colliding vertices (when blocked at 1.0x) or emerald clearance vertices
  if (showDetailedLabels) {
    for (let i = 0; i < pScreen.length; i++) {
      const clr = res.vertexClearances[i];
      const [sx, sy] = toScreen(pScreen[i][0], pScreen[i][1]);
      if (clr < -1e-5 && state.scaleMode === 'identical') {
        ctx.beginPath();
        ctx.arc(sx, sy, 6.5, 0, TAU);
        ctx.fillStyle = 'rgba(251, 113, 133, 0.25)';
        ctx.fill();
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = '#fb7185';
        ctx.stroke();
      } else if (solid.V <= 12) {
        ctx.beginPath();
        ctx.arc(sx, sy, 3.2, 0, TAU);
        ctx.fillStyle = res.passes ? '#34d399' : '#5eead4';
        ctx.fill();
      }
    }

    // Label Septopert's vertices radially outward so zero labels overlap polygon edges!
    if (solid.id === 'septopert') {
      ctx.font = '600 10.5px "JetBrains Mono", monospace';
      for (let i = 0; i < res.projH.length; i++) {
        const [sx, sy] = toScreen(res.projH[i][0], res.projH[i][1]);
        ctx.beginPath();
        ctx.arc(sx, sy, 3.5, 0, TAU);
        ctx.fillStyle = i === 6 ? '#fde68a' : '#f0c05a';
        ctx.fill();
        ctx.fillStyle = 'rgba(240, 192, 90, 0.94)';
        const lbl = i === 6 ? 'v6(7,7,7)' : `v${i}`;
        const rx = sx - cx, ry = sy - cy;
        const rL = Math.hypot(rx, ry);
        if (rL < 14) {
          ctx.textAlign = 'left';
          ctx.fillText(lbl, sx + 8, sy - 7);
        } else {
          const ox = (rx / rL) * 14;
          const oy = (ry / rL) * 14;
          ctx.textAlign = ox < -4 ? 'right' : (ox > 4 ? 'left' : 'center');
          ctx.fillText(lbl, sx + ox, sy + oy + 4);
        }
      }
      ctx.textAlign = 'left';
    }
  }

  // Corner HUD overlay
  ctx.font = '600 11px "JetBrains Mono", monospace';
  ctx.fillStyle = res.passes ? '#34d399' : '#fb7185';
  const statusText = res.passes
    ? `PASSES · σ* = ${res.sigma.toFixed(6)}× (${state.scaleMode === 'max' ? 'SHOWN AT MAX FIT' : 'SHOWN AT 1.000×'})`
    : `BLOCKED · σ* = ${res.sigma.toFixed(6)}× (CORAL RINGS = BREACH)`;
  ctx.fillText(statusText, 14, 22);
}

// --- 3D Painter's-Algorithm Crystal Tunnel Renderer ---
function drawTunnel3D(solid, res) {
  const { ctx, w, h } = prepCanvas(els.tunnel3dCanvas);
  drawBlueprintGrid(ctx, w, h);

  // Camera matrix in Tunnel Coordinates (where z_tunnel is along the bore axis!)
  const cy = Math.cos(state.camYaw), sy = Math.sin(state.camYaw);
  const cp = Math.cos(state.camPitch), sp = Math.sin(state.camPitch);
  // Camera rotates tunnel frame: first yaw around Y, then pitch around X
  const Rcam = matMul3(
    [[1, 0, 0], [0, cp, -sp], [0, sp, cp]],
    [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
  );

  const cx = w / 2, cyScr = h / 2;
  const perspDist = 4.6;
  const focal = Math.min(w, h) * 0.92;
  const projectCam = (ptTunnel) => {
    const c = matVec3(Rcam, ptTunnel);
    const zDepth = perspDist - c[2];
    const k = focal / Math.max(0.8, zDepth);
    return { x: cx + c[0] * k, y: cyScr - c[1] * k, z: c[2], cam: c };
  };

  // Holed solid vertices are already in Tunnel Coordinates = res.projH!
  const holeVertsT = res.projH;

  // Passing solid vertices in Tunnel Coordinates = scale * res.projP + (shiftX, shiftY, slideZ)
  const useScale = state.scaleMode === 'max' ? res.sigma : 1.0;
  const shiftX = state.scaleMode === 'max' ? res.tx : res.tx1;
  const shiftY = state.scaleMode === 'max' ? res.ty : res.ty1;
  // If blocked and user slides through, clamp or show collision glow inside [-1.0, 1.0]
  const slideZ = state.slideS * 1.45;
  const isCollidingNow = !res.passes && Math.abs(slideZ) < 1.25;
  const passVertsT = res.projP.map((p) => [
    p[0] * useScale + shiftX,
    p[1] * useScale + shiftY,
    p[2] * useScale + slideZ,
  ]);

  // Compute bore tunnel prism walls (extrude Passing 2D hull along z in [-1.4, +1.4])
  const p2D = res.projP.map((p) => [p[0] * useScale + shiftX, p[1] * useScale + shiftY]);
  const pHull = convexHull2DIndices(p2D).map((i) => p2D[i]);

  // Draw tunnel axis guideline first
  const axA = projectCam([shiftX, shiftY, -2.0]);
  const axB = projectCam([shiftX, shiftY, 2.0]);
  ctx.save();
  ctx.setLineDash([5, 5]);
  ctx.strokeStyle = res.passes ? 'rgba(52, 211, 153, 0.45)' : 'rgba(251, 113, 133, 0.45)';
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(axA.x, axA.y); ctx.lineTo(axB.x, axB.y);
  ctx.stroke();
  ctx.restore();

  // Build sortable polygon draw list (Holed faces + Passing faces + Tunnel Prism ribbons)
  const drawList = [];
  const lightDir = normalize3([0.45, 0.65, 0.85]);

  // 1) Tunnel Bore Prism ribbons (subtle translucent sleeve showing the cut straight through!)
  const zExt = 1.22;
  for (let i = 0; i < pHull.length; i++) {
    const a = pHull[i], b = pHull[(i + 1) % pHull.length];
    const quad = [
      [a[0], a[1], -zExt],
      [b[0], b[1], -zExt],
      [b[0], b[1], zExt],
      [a[0], a[1], zExt],
    ];
    const proj = quad.map(projectCam);
    const avgZ = (proj[0].z + proj[1].z + proj[2].z + proj[3].z) / 4;
    drawList.push({
      kind: 'tunnel',
      z: avgZ - 0.02,
      proj,
      fill: res.passes ? 'rgba(52, 211, 153, 0.055)' : 'rgba(251, 113, 133, 0.045)',
      stroke: res.passes ? 'rgba(52, 211, 153, 0.25)' : 'rgba(251, 113, 133, 0.22)',
      lw: 0.9,
    });
  }

  // 2) Holed Solid Faces (translucent architectural brass crystal)
  for (let fi = 0; fi < solid.faces.length; fi++) {
    const face = solid.faces[fi];
    const pts = face.map((vi) => holeVertsT[vi]);
    const proj = pts.map(projectCam);
    let avgZ = 0;
    for (const pr of proj) avgZ += pr.z;
    avgZ /= proj.length;
    const nTunnel = matVec3(res.Rh, solid.faceNormals[fi]);
    const nCam = matVec3(Rcam, nTunnel);
    const ndl = Math.max(0.15, Math.abs(dot3(nCam, lightDir)));
    const frontFacing = nCam[2] > 0;
    const alpha = frontFacing ? 0.17 + 0.14 * ndl : 0.07;
    drawList.push({
      kind: 'hole',
      z: avgZ,
      proj,
      fill: `rgba(240, 192, 90, ${alpha.toFixed(3)})`,
      stroke: frontFacing ? 'rgba(240, 192, 90, 0.72)' : 'rgba(240, 192, 90, 0.22)',
      lw: solid.V > 30 ? 0.65 : (frontFacing ? 1.35 : 0.75),
    });
  }

  // 3) Passing Solid Faces (solid glowing ice-cyan, or coral-tinted on collision!)
  for (let fi = 0; fi < solid.faces.length; fi++) {
    const face = solid.faces[fi];
    const pts = face.map((vi) => passVertsT[vi]);
    const proj = pts.map(projectCam);
    let avgZ = 0;
    for (const pr of proj) avgZ += pr.z;
    avgZ /= proj.length;
    const nTunnel = matVec3(res.Rp, solid.faceNormals[fi]);
    const nCam = matVec3(Rcam, nTunnel);
    if (nCam[2] < -0.05) continue; // Backface cull solid passing copy for crisp crystal feel
    const ndl = Math.max(0.22, dot3(nCam, lightDir));
    const fill = isCollidingNow
      ? `rgba(${Math.round(210 + 45 * ndl)}, ${Math.round(65 + 45 * ndl)}, ${Math.round(95 + 40 * ndl)}, 0.78)`
      : `rgba(${Math.round(32 + 65 * ndl)}, ${Math.round(145 + 90 * ndl)}, ${Math.round(150 + 80 * ndl)}, 0.78)`;
    const stroke = isCollidingNow ? 'rgba(255, 175, 188, 0.92)' : 'rgba(165, 248, 236, 0.88)';
    drawList.push({
      kind: 'pass',
      z: avgZ + 0.01,
      proj,
      fill,
      stroke,
      lw: solid.V > 30 ? 0.65 : 1.25,
    });
  }

  // Painter's sort back-to-front (smaller z is further from viewer)
  drawList.sort((a, b) => a.z - b.z);
  for (const item of drawList) {
    ctx.beginPath();
    item.proj.forEach((pr, idx) => {
      if (idx === 0) ctx.moveTo(pr.x, pr.y); else ctx.lineTo(pr.x, pr.y);
    });
    ctx.closePath();
    ctx.fillStyle = item.fill;
    ctx.fill();
    ctx.lineWidth = item.lw;
    ctx.strokeStyle = item.stroke;
    ctx.stroke();
  }

  // Draw glowing bore end-caps on front & back of tunnel prism
  for (const zEnd of [-zExt, zExt]) {
    ctx.beginPath();
    pHull.forEach((pt, idx) => {
      const pr = projectCam([pt[0], pt[1], zEnd]);
      if (idx === 0) ctx.moveTo(pr.x, pr.y); else ctx.lineTo(pr.x, pr.y);
    });
    ctx.closePath();
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = res.passes ? 'rgba(52, 211, 153, 0.78)' : 'rgba(251, 113, 133, 0.68)';
    ctx.stroke();
  }

  // Flash breach rings in 3D when colliding inside the holed solid!
  if (isCollidingNow && state.scaleMode === 'identical') {
    for (let i = 0; i < passVertsT.length; i++) {
      if (res.vertexClearances[i] < -1e-5) {
        const pr = projectCam(passVertsT[i]);
        ctx.beginPath();
        ctx.arc(pr.x, pr.y, 7, 0, TAU);
        ctx.fillStyle = 'rgba(251, 113, 133, 0.35)';
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#ff8da1';
        ctx.stroke();
      }
    }
  }

  // HUD label
  ctx.font = '600 11px "JetBrains Mono", monospace';
  ctx.fillStyle = isCollidingNow ? '#fb7185' : (res.passes ? '#34d399' : '#9eb1c9');
  const label = isCollidingNow
    ? 'WALL COLLISION! PASSING VERTICES BREACH HOLED SHELL'
    : (res.passes ? `TUNNEL CLEAR · SLIDE s = ${state.slideS.toFixed(2)}` : `BLOCKED POSE · SLIDE s = ${state.slideS.toFixed(2)}`);
  ctx.fillText(label, 14, 22);
}

// --- BENCH II RENDERING ---
function renderBench2() {
  const solid = CATALOG[state.solidId];
  const an = analyzeSilhouette(solid, state.b2Th, state.b2Ph, state.b2TiltDir, state.b2Twist, state.b2Eps);

  // Update badges & diagnostic note
  const unlocked = an.bestWiggle.works;
  els.b2Badge.textContent = unlocked
    ? `LOCAL WIGGLE UNLOCKED (σ = ${an.bestWiggle.sigma.toFixed(5)}×)`
    : 'ALL LOCAL WIGGLES LOCKED (σ ≤ 1.0000)';
  els.b2Badge.className = `verdict-badge ${unlocked ? 'pass' : 'fail'}`;

  let lockTags = [];
  if (an.hasStackedCorner) lockTags.push('Vertical-Edge Stack ↕');
  if (an.hasCollinearEdgeVert) lockTags.push('Edge Midpoints ◆');
  if (an.isPlanar) lockTags.push('Planar');
  else if (an.isStrictlyUnimodal) lockTags.push('Unimodal');
  else lockTags.push(`${an.peaks} Peaks / ${an.peaks} Valleys`);
  els.b2PeakTag.textContent = lockTags.join(' · ');

  if (solid.id === 'septopert' && an.hasCollinearEdgeVert) {
    els.b2DiagNote.textContent =
      'Triforce (1,1,1) Lock active: outer corners v0, v1, v2 sit in front (+z) while inner vertices v3, v4, v5 sit at exact edge midpoints in back (−z), creating an alternating 3-peak lock that blocks every tilt direction.';
  } else if (solid.id === 'septopert' && an.hasStackedCorner) {
    els.b2DiagNote.textContent =
      'Exact 90° Cube-Corner Lock active: vertex v6 = (7,7,7) stacks directly in front of v2 = (7,7,−7). Any tilt that pulls v6 inward simultaneously swings v2 outward across the shadow rim.';
  } else if (unlocked) {
    els.b2DiagNote.textContent =
      `Local SO(3) Rupert passage found within ε = ${(state.b2Eps * RAD2DEG).toFixed(1)}°! Expanding the holed silhouette while counter-tilting the passing copy achieves σ = ${an.bestWiggle.sigma.toFixed(5)}× (current dial: ${an.currentPair.sigma.toFixed(5)}×).`;
  } else if (solid.status === 'nopert') {
    els.b2DiagNote.textContent =
      `${solid.name} is provably Nopert: this view has ${an.peaks} alternating depth peaks around the silhouette, defeating every local SO(3) wiggle (and every global rotation too!).`;
  } else {
    els.b2DiagNote.textContent =
      `This viewing angle has ${an.peaks} cyclic depth peaks — no tiny local wiggle works here, though ${solid.shortName} IS globally Rupert via a larger finite rotation (try Bench I or drag to a unimodal angle!).`;
  }

  drawWiggleCanvas(solid, an);
  drawDepthProfileCanvas(solid, an);
}

function drawWiggleCanvas(solid, an) {
  const { ctx, w, h } = prepCanvas(els.wiggleCanvas);
  drawBlueprintGrid(ctx, w, h);

  const cx = w / 2, cy = h / 2 + 6;
  const Rscale = Math.min(w, h) * 0.305;
  const toScreen = (x, y) => [cx + x * Rscale, cy - y * Rscale];

  // Depth range for color-coding vertices (gold = near +z, ice-blue = far -z)
  let zMin = Infinity, zMax = -Infinity;
  for (const p of an.p3) { if (p[2] < zMin) zMin = p[2]; if (p[2] > zMax) zMax = p[2]; }
  const zColor = (z) => {
    const t = zMax > zMin + 1e-6 ? (z - zMin) / (zMax - zMin) : 0.5;
    const r = Math.round(70 + 180 * t);
    const g = Math.round(170 + 40 * t);
    const b = Math.round(235 - 155 * t);
    return `rgb(${r},${g},${b})`;
  };

  // 1) Wiggled Holed Shadow (dashed gold) & Wiggled Passing Shadow (cyan/coral)
  const cp = an.currentPair;
  if (cp.hPts.length >= 3) {
    ctx.save();
    ctx.beginPath();
    cp.hPts.forEach((p, i) => {
      const [sx, sy] = toScreen(p[0], p[1]);
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    });
    ctx.closePath();
    ctx.fillStyle = cp.sigma > 1.00001 ? 'rgba(52, 211, 153, 0.08)' : 'rgba(240, 192, 90, 0.07)';
    ctx.fill();
    ctx.lineWidth = 2.0;
    ctx.strokeStyle = 'rgba(240, 192, 90, 0.85)';
    ctx.stroke();
    ctx.restore();
  }

  const pWiggled = cp.pP.map((p) => [p[0] + cp.lp.tx1, p[1] + cp.lp.ty1]);
  const pWHull = convexHull2DIndices(pWiggled);
  if (pWHull.length >= 3) {
    ctx.save();
    ctx.beginPath();
    pWHull.forEach((idx, i) => {
      const [sx, sy] = toScreen(pWiggled[idx][0], pWiggled[idx][1]);
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    });
    ctx.closePath();
    ctx.lineWidth = 1.9;
    ctx.strokeStyle = cp.sigma > 1.00001 ? '#34d399' : '#fb7185';
    ctx.fillStyle = cp.sigma > 1.00001 ? 'rgba(52, 211, 153, 0.14)' : 'rgba(251, 113, 133, 0.10)';
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  // 2) Base view wireframe (subtle)
  ctx.save();
  ctx.strokeStyle = 'rgba(142, 161, 186, 0.22)';
  ctx.lineWidth = solid.V > 30 ? 0.55 : 1.0;
  ctx.beginPath();
  for (const [a, b] of solid.edges) {
    const [ax, ay] = toScreen(an.p3[a][0], an.p3[a][1]);
    const [bx, by] = toScreen(an.p3[b][0], an.p3[b][1]);
    ctx.moveTo(ax, ay); ctx.lineTo(bx, by);
  }
  ctx.stroke();
  ctx.restore();

  // 3) Draw displacement arrows & depth-coded boundary nodes!
  for (let i = 0; i < an.boundaryNodes.length; i++) {
    const bn = an.boundaryNodes[i];
    const arr = an.currentArrows[i];
    const [sx, sy] = toScreen(bn.x, bn.y);
    const [ex, ey] = toScreen(bn.x + arr.dx * 2.1, bn.y + arr.dy * 2.1);

    // Arrow line
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(ex, ey);
    ctx.lineWidth = 2.1;
    ctx.strokeStyle = arr.inward ? '#34d399' : '#fb7185';
    ctx.stroke();

    // Arrowhead
    const ang = Math.atan2(ey - sy, ex - sx);
    const len = Math.hypot(ex - sx, ey - sy);
    if (len > 4) {
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - 7 * Math.cos(ang - 0.45), ey - 7 * Math.sin(ang - 0.45));
      ctx.lineTo(ex - 7 * Math.cos(ang + 0.45), ey - 7 * Math.sin(ang + 0.45));
      ctx.closePath();
      ctx.fillStyle = arr.inward ? '#34d399' : '#fb7185';
      ctx.fill();
    }

    // Node marker
    if (bn.kind === 'edge-midpoint') {
      ctx.save();
      ctx.translate(sx, sy);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = zColor(bn.z);
      ctx.fillRect(-5, -5, 10, 10);
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.4;
      ctx.strokeRect(-5, -5, 10, 10);
      ctx.restore();
    } else if (bn.kind === 'stacked-corner') {
      ctx.beginPath();
      ctx.arc(sx, sy, 8, 0, TAU);
      ctx.strokeStyle = '#fb7185';
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(sx, sy, 4.5, 0, TAU);
      ctx.fillStyle = zColor(bn.zMax);
      ctx.fill();
    } else {
      ctx.beginPath();
      ctx.arc(sx, sy, 5, 0, TAU);
      ctx.fillStyle = zColor(bn.z);
      ctx.fill();
      ctx.strokeStyle = '#0b0f17';
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }

    if (an.boundaryNodes.length <= 12) {
      ctx.font = '600 10px "JetBrains Mono", monospace';
      ctx.fillStyle = '#dce6f5';
      const tag = bn.kind === 'stacked-corner'
        ? `v${bn.allVerts.join('/')}`
        : `v${bn.vIdx}`;
      const rx = sx - cx, ry = sy - cy;
      const rL = Math.hypot(rx, ry) || 1;
      const ox = (rx / rL) * 16;
      const oy = (ry / rL) * 15;
      ctx.textAlign = ox < -4 ? 'right' : (ox > 4 ? 'left' : 'center');
      ctx.fillText(tag, sx + ox, sy + oy + 3);
      ctx.textAlign = 'left';
    }
  }

  // Tilt axis compass indicator in top-right
  const rx = w - 42, ry = 42, rr = 22;
  ctx.beginPath();
  ctx.arc(rx, ry, rr, 0, TAU);
  ctx.strokeStyle = 'rgba(142, 161, 186, 0.35)';
  ctx.lineWidth = 1.2;
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(rx, ry);
  ctx.lineTo(rx + Math.cos(state.b2TiltDir) * rr, ry - Math.sin(state.b2TiltDir) * rr);
  ctx.strokeStyle = '#f0c05a';
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.font = '600 9px "JetBrains Mono", monospace';
  ctx.fillStyle = '#8ea1ba';
  ctx.textAlign = 'center';
  ctx.fillText('TILT', rx, ry + rr + 11);
  ctx.textAlign = 'left';

  ctx.font = '600 11px "JetBrains Mono", monospace';
  ctx.fillStyle = cp.sigma > 1.00001 ? '#34d399' : '#fb7185';
  ctx.fillText(
    `CURRENT DIAL σ = ${cp.sigma.toFixed(6)}× · BEST LOCAL σ = ${an.bestWiggle.sigma.toFixed(6)}×`,
    14,
    22
  );
}

function drawDepthProfileCanvas(solid, an) {
  const { ctx, w, h } = prepCanvas(els.depthProfileCanvas);
  ctx.fillStyle = '#070b12';
  ctx.fillRect(0, 0, w, h);

  const padL = 44, padR = 20, padT = 24, padB = 30;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  // Grid & zero line
  ctx.strokeStyle = 'rgba(94, 178, 224, 0.1)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i <= 4; i++) {
    const y = padT + (ph * i) / 4;
    ctx.moveTo(padL, y); ctx.lineTo(w - padR, y);
  }
  ctx.stroke();

  const nodes = an.boundaryNodes;
  const n = nodes.length;
  if (n < 2) return;

  let zMin = Infinity, zMax = -Infinity;
  for (const bn of nodes) {
    if (bn.zMin < zMin) zMin = bn.zMin;
    if (bn.zMax > zMax) zMax = bn.zMax;
  }
  const span = Math.max(0.25, zMax - zMin);
  const yOf = (z) => padT + ph * (1 - (z - (zMin - span * 0.12)) / (span * 1.24));
  const xOf = (i) => padL + (pw * i) / n;

  // Zero-depth reference line if within range
  const yZero = yOf(0);
  if (yZero > padT && yZero < padT + ph) {
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(142, 161, 186, 0.35)';
    ctx.beginPath();
    ctx.moveTo(padL, yZero); ctx.lineTo(w - padR, yZero);
    ctx.stroke();
    ctx.restore();
  }

  // Plot cyclic depth polyline (wrapping back to node 0 at right edge)
  ctx.beginPath();
  for (let i = 0; i <= n; i++) {
    const bn = nodes[i % n];
    const x = xOf(i), y = yOf(bn.z);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = an.peaks <= 1 && !an.hasStackedCorner ? '#34d399' : '#f0c05a';
  ctx.lineWidth = 2.2;
  ctx.stroke();

  // Fill subtle area
  ctx.lineTo(xOf(n), padT + ph);
  ctx.lineTo(xOf(0), padT + ph);
  ctx.closePath();
  ctx.fillStyle = an.peaks <= 1 && !an.hasStackedCorner ? 'rgba(52, 211, 153, 0.08)' : 'rgba(240, 192, 90, 0.07)';
  ctx.fill();

  // Draw vertical span bars for stacked corners & markers for all boundary nodes
  for (let i = 0; i <= n; i++) {
    const bn = nodes[i % n];
    const x = xOf(i), y = yOf(bn.z);
    if (bn.kind === 'stacked-corner') {
      const yLo = yOf(bn.zMin), yHi = yOf(bn.zMax);
      ctx.strokeStyle = '#fb7185';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(x, yHi); ctx.lineTo(x, yLo);
      ctx.stroke();
      ctx.fillStyle = '#fb7185';
      ctx.beginPath(); ctx.arc(x, yLo, 4, 0, TAU); ctx.fill();
      ctx.beginPath(); ctx.arc(x, yHi, 4, 0, TAU); ctx.fill();
    } else if (bn.kind === 'edge-midpoint') {
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = '#5eead4';
      ctx.fillRect(-4.2, -4.2, 8.4, 8.4);
      ctx.restore();
    } else {
      ctx.beginPath();
      ctx.arc(x, y, 4.2, 0, TAU);
      ctx.fillStyle = '#f0c05a';
      ctx.fill();
    }

    if (i < n && n <= 14) {
      ctx.font = '600 9.5px "JetBrains Mono", monospace';
      ctx.fillStyle = '#9bb0ca';
      ctx.textAlign = 'center';
      ctx.fillText(`v${bn.vIdx}`, x, h - 10);
    }
  }

  // Axis labels
  ctx.textAlign = 'left';
  ctx.font = '600 10px "JetBrains Mono", monospace';
  ctx.fillStyle = '#8ea1ba';
  ctx.fillText('+z (front)', 6, padT + 6);
  ctx.fillText('−z (back)', 6, padT + ph);
  ctx.textAlign = 'right';
  ctx.fillText('0° → Perimeter Angle → 360° (wraps)', w - padR, 15);
  ctx.textAlign = 'left';
}

// --- BENCH III RENDERING (Live Rupert Hunter + Lineage Table) ---
function updateHunterButton() {
  els.btnHunterToggle.textContent = state.hunterRunning ? '⏸ Pause Hunter' : '▶ Launch Hunter';
}

function renderBench3() {
  const solid = CATALOG[state.solidId];
  const h = state.hunter;
  els.hSolidLabel.textContent = solid.shortName;
  els.hIters.textContent = String(h.iterations);
  els.hRestarts.textContent = String(h.restarts);
  els.hBestSigma.textContent = `${h.bestSigma.toFixed(6)}×`;

  const passes = h.bestSigma > 1.0 + 1e-5;
  els.hBestSigma.style.color = passes ? 'var(--emerald)' : (h.iterations > 0 ? 'var(--coral)' : 'var(--text)');
  els.hVerdict.textContent = h.iterations === 0
    ? 'READY'
    : (passes ? 'RUPERT FOUND!' : (solid.status === 'nopert' ? 'HIT NOPERT CEILING' : 'SEARCHING…'));
  els.hVerdict.style.color = passes ? 'var(--emerald)' : (solid.status === 'nopert' && h.iterations > 40 ? 'var(--coral)' : 'var(--gold)');

  els.hBadge.textContent = passes ? `σ = ${h.bestSigma.toFixed(5)}×` : (h.iterations > 0 ? `CEILING ${h.bestSigma.toFixed(5)}×` : 'READY');
  els.hBadge.className = `verdict-badge ${passes ? 'pass' : (h.iterations > 0 ? 'fail' : 'neutral')}`;

  drawHunterChart(solid, h);

  // Render preview of hunter's current best pose
  const p = h.bestPose;
  const prevRes = evaluatePassage(solid, p[0], p[1], p[2], p[3], p[4]);
  drawBlueprint2D(els.hunterPreviewCanvas, solid, prevRes, false);
}

function drawHunterChart(solid, hunter) {
  const { ctx, w, h } = prepCanvas(els.hunterChartCanvas);
  ctx.fillStyle = '#070b12';
  ctx.fillRect(0, 0, w, h);

  const padL = 56, padR = 22, padT = 24, padB = 34;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const yMin = 0.88;
  const yMax = Math.max(1.075, hunter.bestSigma + 0.015);
  const yOf = (s) => padT + ph * (1 - (s - yMin) / (yMax - yMin));

  // Horizontal reference ticks
  ctx.font = '600 10px "JetBrains Mono", monospace';
  const ticks = [0.90, 0.95, 1.00, 1.03, 1.06];
  for (const tk of ticks) {
    if (tk > yMax) continue;
    const y = yOf(tk);
    ctx.strokeStyle = tk === 1.0 ? 'rgba(251, 113, 133, 0.72)' : 'rgba(94, 178, 224, 0.1)';
    ctx.lineWidth = tk === 1.0 ? 1.8 : 1;
    ctx.save();
    if (tk === 1.0) ctx.setLineDash([6, 5]);
    ctx.beginPath();
    ctx.moveTo(padL, y); ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = tk === 1.0 ? '#fb7185' : '#7f93ad';
    ctx.textAlign = 'right';
    ctx.fillText(tk.toFixed(2), padL - 8, y + 3.5);
  }

  // Highlight Rupert Passing Zone (above 1.00)
  const yOne = yOf(1.0);
  ctx.fillStyle = 'rgba(52, 211, 153, 0.06)';
  ctx.fillRect(padL, padT, pw, Math.max(0, yOne - padT));
  ctx.textAlign = 'right';
  ctx.fillStyle = 'rgba(52, 211, 153, 0.78)';
  ctx.fillText('RUPERT ZONE (σ > 1.000)', w - padR - 6, padT + 14);
  ctx.fillStyle = 'rgba(251, 113, 133, 0.78)';
  ctx.fillText('σ = 1.000 BARRIER', w - padR - 6, yOne - 5);

  // Known exact Nieuwland dashed reference line if Rupert
  if (solid.status === 'rupert') {
    const yOpt = yOf(solid.nieuwland);
    ctx.save();
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = 'rgba(240, 192, 90, 0.55)';
    ctx.beginPath();
    ctx.moveTo(padL, yOpt); ctx.lineTo(w - padR, yOpt);
    ctx.stroke();
    ctx.restore();
    ctx.textAlign = 'left';
    ctx.fillStyle = '#f0c05a';
    ctx.fillText(`Known σ* ≈ ${solid.nieuwland.toFixed(4)}`, padL + 8, yOpt - 4);
  }

  // Plot restart peaks scatter + best-so-far envelope curve
  const hist = hunter.history;
  if (hist.length >= 2) {
    const maxIter = Math.max(100, hist[hist.length - 1].iter);
    const xOf = (it) => padL + (pw * it) / maxIter;

    // Scatter dots for each restart's local peak
    if (hunter.restartPeaks && hunter.restartPeaks.length > 0) {
      for (const rp of hunter.restartPeaks) {
        const px = xOf(rp.iter);
        const py = yOf(Math.max(yMin, rp.sigma));
        ctx.beginPath();
        ctx.arc(px, py, 2.7, 0, TAU);
        ctx.fillStyle = rp.sigma > 1.00001 ? 'rgba(52, 211, 153, 0.55)' : 'rgba(240, 192, 90, 0.48)';
        ctx.fill();
      }
    }

    ctx.beginPath();
    hist.forEach((pt, i) => {
      const x = xOf(pt.iter), y = yOf(Math.max(yMin, pt.sigma));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    const passes = hunter.bestSigma > 1.0 + 1e-5;
    ctx.strokeStyle = passes ? '#34d399' : '#5eead4';
    ctx.lineWidth = 2.4;
    ctx.stroke();

    // Glowing endpoint dot
    const last = hist[hist.length - 1];
    ctx.beginPath();
    ctx.arc(xOf(last.iter), yOf(Math.max(yMin, last.sigma)), 4.5, 0, TAU);
    ctx.fillStyle = passes ? '#34d399' : '#fb7185';
    ctx.fill();
  } else {
    ctx.textAlign = 'center';
    ctx.fillStyle = '#7f93ad';
    ctx.font = '500 12px "Inter", sans-serif';
    ctx.fillText('Click "Launch Hunter" to run live 5-DOF Nelder–Mead optimization', padL + pw / 2, padT + ph / 2);
  }

  ctx.textAlign = 'center';
  ctx.font = '600 10px "JetBrains Mono", monospace';
  ctx.fillStyle = '#7f93ad';
  ctx.fillText('Simplex Evaluations (Iterations)', padL + pw / 2, h - 10);
  ctx.textAlign = 'left';
}

function renderLineageTable() {
  els.lineageTableBody.innerHTML = '';
  for (const id of SOLID_ORDER) {
    const s = CATALOG[id];
    const tr = document.createElement('tr');
    if (id === state.solidId) tr.className = 'selected-row';
    tr.innerHTML = `
      <td><strong>${s.name}</strong></td>
      <td class="mono">${s.V} / ${s.E} / ${s.F}</td>
      <td class="mono">${s.symmetry}</td>
      <td class="mono">${s.nieuwlandLabel}</td>
      <td><span class="verdict-badge ${s.status === 'rupert' ? 'pass' : 'fail'}">${s.status === 'rupert' ? 'RUPERT' : 'NOPERT'}</span></td>
      <td>${s.source}</td>
      <td>
        <div class="mini-btn-group">
          <button class="mini-btn" data-inspect="${id}">Bench I</button>
          <button class="mini-btn" data-hunt="${id}">Hunt</button>
        </div>
      </td>
    `;
    els.lineageTableBody.appendChild(tr);
  }
  els.lineageTableBody.querySelectorAll('[data-inspect]').forEach((btn) => {
    btn.addEventListener('click', () => {
      selectSolid(btn.dataset.inspect, true);
      switchBench('bench1');
    });
  });
  els.lineageTableBody.querySelectorAll('[data-hunt]').forEach((btn) => {
    btn.addEventListener('click', () => {
      selectSolid(btn.dataset.hunt, true);
      state.hunterRunning = true;
      updateHunterButton();
      renderBench3();
    });
  });
}

function renderActiveBench() {
  if (state.bench === 'bench1') {
    renderBench1();
  } else {
    const solid = CATALOG[state.solidId];
    const res = evaluatePassage(solid, state.thH, state.phH, state.thP, state.phP, state.psiP);
    updateGlobalVerdict(solid, res);
    if (state.bench === 'bench2') renderBench2();
    else renderBench3();
  }
}

function switchBench(benchId) {
  state.bench = benchId;
  if (benchId !== 'bench1') {
    state.slidePlaying = false;
    els.slidePlayBtn.textContent = '▶ Slide Through Tunnel';
  }
  if (benchId !== 'bench3') {
    state.hunterRunning = false;
    updateHunterButton();
  }
  document.querySelectorAll('.bench-tab').forEach((t) => {
    const on = t.dataset.bench === benchId;
    t.classList.toggle('active', on);
    t.setAttribute('aria-selected', on ? 'true' : 'false');
  });
  document.querySelectorAll('.bench-panel').forEach((p) => {
    p.classList.toggle('active', p.id === benchId);
  });
  renderActiveBench();
}

// --- Direct Canvas Pointer Interactions ---
function bindDrag(canvas, onDelta) {
  let dragging = false, lastX = 0, lastY = 0;
  canvas.addEventListener('pointerdown', (e) => {
    dragging = true;
    lastX = e.clientX; lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    onDelta(dx, dy, e);
  });
  const end = () => { dragging = false; };
  canvas.addEventListener('pointerup', end);
  canvas.addEventListener('pointercancel', end);
}

bindDrag(els.blueprintCanvas, (dx, dy, e) => {
  if (e.shiftKey) {
    state.psiP = (state.psiP + dx * 0.012 + TAU) % TAU;
  } else {
    state.phP = (state.phP + dx * 0.01 + TAU) % TAU;
    state.thP = Math.max(0.001, Math.min(Math.PI - 0.001, state.thP + dy * 0.01));
  }
  syncSliders();
  renderBench1();
});

bindDrag(els.tunnel3dCanvas, (dx, dy) => {
  state.camYaw += dx * 0.01;
  state.camPitch = Math.max(-1.45, Math.min(1.45, state.camPitch + dy * 0.01));
  renderBench1();
});

bindDrag(els.wiggleCanvas, (dx, dy) => {
  state.b2Ph = (state.b2Ph + dx * 0.01 + TAU) % TAU;
  state.b2Th = Math.max(0.001, Math.min(Math.PI - 0.001, state.b2Th + dy * 0.01));
  renderBench2();
});

// --- Wire Up UI Events ---
document.querySelectorAll('.bench-tab').forEach((tab) => {
  tab.addEventListener('click', () => switchBench(tab.dataset.bench));
});

const bindSlider = (el, key, onChange) => {
  el.addEventListener('input', () => {
    state[key] = parseFloat(el.value);
    syncSliders();
    onChange();
  });
};
bindSlider(els.slThH, 'thH', renderBench1);
bindSlider(els.slPhH, 'phH', renderBench1);
bindSlider(els.slThP, 'thP', renderBench1);
bindSlider(els.slPhP, 'phP', renderBench1);
bindSlider(els.slPsiP, 'psiP', renderBench1);

bindSlider(els.slTiltDir, 'b2TiltDir', renderBench2);
bindSlider(els.slWiggleEps, 'b2Eps', renderBench2);
bindSlider(els.slWiggleTwist, 'b2Twist', renderBench2);

els.slideScrubber.addEventListener('input', () => {
  state.slidePlaying = false;
  els.slidePlayBtn.textContent = '▶ Slide Through Tunnel';
  state.slideS = parseFloat(els.slideScrubber.value);
  renderBench1();
});

els.slidePlayBtn.addEventListener('click', () => {
  state.slidePlaying = !state.slidePlaying;
  if (state.slidePlaying && Math.abs(state.slideS) > 1.55) {
    state.slideS = -1.6;
    state.slideDir = 1;
  }
  els.slidePlayBtn.textContent = state.slidePlaying ? '⏸ Pause Slide' : '▶ Slide Through Tunnel';
});

els.scaleIdenticalBtn.addEventListener('click', () => {
  state.scaleMode = 'identical';
  els.scaleIdenticalBtn.classList.add('active');
  els.scaleMaxBtn.classList.remove('active');
  renderBench1();
});
els.scaleMaxBtn.addEventListener('click', () => {
  state.scaleMode = 'max';
  els.scaleMaxBtn.classList.add('active');
  els.scaleIdenticalBtn.classList.remove('active');
  renderBench1();
});

$('camIsoBtn').addEventListener('click', () => { state.camYaw = 0.62; state.camPitch = 0.42; renderBench1(); });
$('camTunnelBtn').addEventListener('click', () => { state.camYaw = 0.0; state.camPitch = 0.0; renderBench1(); });
$('camSideBtn').addEventListener('click', () => { state.camYaw = Math.PI / 2; state.camPitch = 0.14; renderBench1(); });

$('btnOptimalPose').addEventListener('click', () => {
  const p = CATALOG[state.solidId].optimalPose;
  state.thH = p.thH; state.phH = p.phH; state.thP = p.thP; state.phP = p.phP; state.psiP = p.psiP;
  syncSliders();
  renderBench1();
});
$('btnRandomPose').addEventListener('click', () => {
  state.thH = Math.acos(1 - 2 * Math.random());
  state.phH = Math.random() * TAU;
  state.thP = Math.acos(1 - 2 * Math.random());
  state.phP = Math.random() * TAU;
  state.psiP = Math.random() * TAU;
  syncSliders();
  renderBench1();
});
$('btnAlignSame').addEventListener('click', () => {
  state.thP = state.thH; state.phP = state.phH; state.psiP = 0;
  syncSliders();
  renderBench1();
});

// Bench II controls
$('btnAutoWiggle').addEventListener('click', () => {
  const solid = CATALOG[state.solidId];
  const an = analyzeSilhouette(solid, state.b2Th, state.b2Ph, state.b2TiltDir, state.b2Twist, state.b2Eps);
  state.b2TiltDir = (an.bestWiggle.angle + TAU) % TAU;
  state.b2Twist = an.bestWiggle.twist;
  syncSliders();
  renderBench2();
});

document.querySelectorAll('[data-b2preset]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const k = btn.dataset.b2preset;
    const tri = axisToSpherical([1, 1, 1]);
    if (k === 'sept_triforce') {
      selectSolid('septopert', false);
      state.b2Th = tri.theta; state.b2Ph = tri.phi;
    } else if (k === 'sept_corner') {
      selectSolid('septopert', false);
      state.b2Th = 0.0002; state.b2Ph = 0.0;
    } else if (k === 'oct_uni') {
      selectSolid('octahedron', false);
      state.b2Th = 0.55; state.b2Ph = 0.35;
      const an = analyzeSilhouette(CATALOG.octahedron, 0.55, 0.35, 0, 0, state.b2Eps);
      state.b2TiltDir = (an.bestWiggle.angle + TAU) % TAU;
      state.b2Twist = an.bestWiggle.twist;
    } else if (k === 'cube_face') {
      selectSolid('cube', false);
      state.b2Th = 0.0005; state.b2Ph = 0.0;
      const an = analyzeSilhouette(CATALOG.cube, 0.0005, 0.0, 0, 0, state.b2Eps);
      state.b2TiltDir = (an.bestWiggle.angle + TAU) % TAU;
      state.b2Twist = an.bestWiggle.twist;
    }
    syncSliders();
    renderBench2();
  });
});

// Bench III controls
els.btnHunterToggle.addEventListener('click', () => {
  state.hunterRunning = !state.hunterRunning;
  updateHunterButton();
});
$('btnHunterReset').addEventListener('click', () => {
  state.hunterRunning = false;
  state.hunter = new RupertHunter(CATALOG[state.solidId], Math.floor(Math.random() * 99999) + 1);
  updateHunterButton();
  renderBench3();
});
$('btnHunterInspect').addEventListener('click', () => {
  const p = state.hunter.bestPose;
  state.thH = p[0]; state.phH = p[1]; state.thP = p[2]; state.phP = p[3]; state.psiP = p[4];
  syncSliders();
  switchBench('bench1');
});

// --- Animation Loop (0% idle CPU when paused or hidden!) ---
let lastTime = 0;
function tick(ts) {
  if (!state.hidden) {
    const dt = lastTime ? Math.min(0.05, (ts - lastTime) / 1000) : 0.016;
    lastTime = ts;

    if (state.bench === 'bench1' && state.slidePlaying) {
      state.slideS += state.slideDir * dt * 0.95;
      if (state.slideS > 1.62) { state.slideS = 1.62; state.slideDir = -1; }
      if (state.slideS < -1.62) { state.slideS = -1.62; state.slideDir = 1; }
      els.slideScrubber.value = state.slideS.toFixed(2);
      renderBench1();
    } else if (state.bench === 'bench3' && state.hunterRunning) {
      const batch = CATALOG[state.solidId].V > 30 ? 3 : 8;
      state.hunter.step(batch);
      if (state.hunter.iterations >= 8000) {
        state.hunterRunning = false;
        updateHunterButton();
      }
      renderBench3();
    }
  } else {
    lastTime = 0;
  }
  requestAnimationFrame(tick);
}

document.addEventListener('visibilitychange', () => {
  state.hidden = document.hidden;
  if (document.hidden) {
    state.slidePlaying = false;
    state.hunterRunning = false;
    els.slidePlayBtn.textContent = '▶ Slide Through Tunnel';
    updateHunterButton();
  }
});

window.addEventListener('resize', () => renderActiveBench());

// Boot
selectSolid('cube', true);
requestAnimationFrame(tick);
