import {
  DEG, RAD,
  vSub, vCross, vDot, vNorm,
  miuraKinematics, buildMiuraMesh,
  eggboxKinematics, buildEggboxMesh,
  buildWaterbombMesh,
  analyzeSingleVertex, solveDegree4RigidVertex,
  getFoldAndCutPresets,
} from './origami_math.mjs';

// =========================================================================
// SHARED 3D PROJECTION & ARCHITECTURAL PAPER SHADER (Zero External Deps)
// =========================================================================
function projectPoint3D(p, cam, cx, cy, scale) {
  // Yaw around Z, then Pitch around X
  const cyaw = Math.cos(cam.yaw), syaw = Math.sin(cam.yaw);
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);

  const x1 = p[0] * cyaw - p[1] * syaw;
  const y1 = p[0] * syaw + p[1] * cyaw;
  const z1 = p[2];

  const x2 = x1;
  const y2 = y1 * cp - z1 * sp;
  const z2 = y1 * sp + z1 * cp;

  const dist = cam.dist;
  const persp = dist / Math.max(1.2, dist - y2);
  return {
    sx: cx + x2 * scale * persp,
    sy: cy - z2 * scale * persp,
    depth: y2,
    v3: [x2, y2, z2],
  };
}

function shadePaperColor(normalView, isFront, parity) {
  // Camera sits at +Y in view space; orient shading normal toward camera
  const n = normalView[1] >= 0
    ? normalView
    : [-normalView[0], -normalView[1], -normalView[2]];
  // Key light upper-left-front (+Y = camera side, +Z = above), warm fill lower-right
  const key = vNorm([-0.44, 0.72, 0.54]);
  const fill = vNorm([0.52, 0.42, -0.32]);
  const ndl = Math.max(0, vDot(n, key));
  const ndf = Math.max(0, vDot(n, fill));
  const lit = 0.46 + 0.50 * ndl + 0.12 * ndf;

  // Two-tone Japanese kami origami paper: warm ivory front, slate-indigo reverse
  const base = isFront
    ? (parity ? [252, 246, 232] : [242, 233, 214])
    : (parity ? [92, 124, 166] : [74, 104, 144]);

  const r = Math.min(255, Math.round(base[0] * lit));
  const g = Math.min(255, Math.round(base[1] * lit));
  const b = Math.min(255, Math.round(base[2] * lit));
  return `rgb(${r},${g},${b})`;
}

function syncCanvasDPR(canvas) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(200, Math.round(rect.width * dpr));
  const h = Math.max(120, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  return { w, h, dpr };
}

// =========================================================================
// TAB SWITCHING & IDLE-SAFE ANIMATION LOOP
// =========================================================================
let activeTab = 'metamaterials';
const tabBtns = document.querySelectorAll('.tab-btn');
const panels = {
  metamaterials: document.getElementById('panel-metamaterials'),
  vertex: document.getElementById('panel-vertex'),
  foldcut: document.getElementById('panel-foldcut'),
};

tabBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    activeTab = btn.dataset.tab;
    tabBtns.forEach((b) => {
      const on = b === btn;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', String(on));
    });
    Object.entries(panels).forEach(([k, el]) => {
      el.classList.toggle('active', k === activeTab);
    });
    stopMetaAnim();
    stopFcAnim();
    renderActiveTab();
  });
});

document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopMetaAnim();
    stopFcAnim();
  }
});

// =========================================================================
// TAB I: 3D RIGID METAMATERIALS
// =========================================================================
const metaState = {
  model: 'miura', // 'miura' | 'eggbox' | 'waterbomb'
  foldParam: 40,  // degrees (0..85) for miura/waterbomb, or mapped 0..100 for eggbox
  alphaDeg: 60,
  gridCols: 6,
  gridRows: 6,
  showCreaseInset: true,
  cam: { yaw: -0.48, pitch: 0.84, dist: 16, zoom: 1.24 },
  animating: false,
  animRaf: 0,
  animStartMs: 0,
  animPhase: 0,
};

const metaCanvas = document.getElementById('meta-canvas');
const poissonCanvas = document.getElementById('poisson-canvas');
const slFold = document.getElementById('sl-fold');
const slAlpha = document.getElementById('sl-alpha');
const valFold = document.getElementById('val-fold');
const valAlpha = document.getElementById('val-alpha');
const lblFold = document.getElementById('lbl-fold');
const alphaBlock = document.getElementById('alpha-block');
const btnAnimateMeta = document.getElementById('btn-animate-meta');

function stopMetaAnim() {
  if (metaState.animating) {
    metaState.animating = false;
    cancelAnimationFrame(metaState.animRaf);
    btnAnimateMeta.textContent = '▶ Animate 1-DOF Fold';
  }
}

function getCurrentMetaMesh() {
  if (metaState.model === 'miura') {
    return buildMiuraMesh({
      cols: metaState.gridCols,
      rows: metaState.gridRows,
      alphaDeg: metaState.alphaDeg,
      thetaDeg: metaState.foldParam,
      a: 1.0,
      b: 1.0,
    });
  }
  if (metaState.model === 'eggbox') {
    const sNorm = metaState.foldParam / 100;
    return buildEggboxMesh({
      cols: metaState.gridCols,
      rows: metaState.gridRows,
      alphaDeg: metaState.alphaDeg,
      sNorm,
      a: 1.0,
      b: 1.0,
    });
  }
  const wbCols = Math.max(2, Math.round(metaState.gridCols / 2));
  const wbRows = Math.max(2, Math.round(metaState.gridRows / 2));
  return buildWaterbombMesh({
    cols: wbCols,
    rows: wbRows,
    uDeg: metaState.foldParam,
    cellHalf: 0.95,
  });
}

function drawCreasePatternInset(ctx, w, h, dpr) {
  const pad = 14 * dpr;
  const boxW = 146 * dpr;
  const boxH = 112 * dpr;
  const x0 = pad;
  const y0 = h - boxH - pad;

  ctx.save();
  ctx.fillStyle = 'rgba(251, 248, 241, 0.92)';
  ctx.strokeStyle = '#bfb39d';
  ctx.lineWidth = 1.2 * dpr;
  ctx.beginPath();
  ctx.roundRect(x0, y0, boxW, boxH, 8 * dpr);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#5a606c';
  ctx.font = `700 ${9.5 * dpr}px -apple-system, sans-serif`;
  ctx.fillText('2D FLAT CREASE PATTERN', x0 + 9 * dpr, y0 + 15 * dpr);

  const innerX = x0 + 14 * dpr;
  const innerY = y0 + 24 * dpr;
  const innerW = boxW - 28 * dpr;
  const innerH = boxH - 34 * dpr;

  if (metaState.model === 'miura') {
    const cols = 4, rows = 4;
    const alpha = metaState.alphaDeg * DEG;
    const dx = innerW / (cols + 0.45);
    const dy = innerH / rows;
    const zig = Math.min(dx * 0.42, dy / Math.tan(alpha));

    const pt = (i, j) => [innerX + i * dx + (j % 2) * zig, innerY + j * dy];
    // Border
    ctx.strokeStyle = '#1a1d24';
    ctx.lineWidth = 1.1 * dpr;
    ctx.beginPath();
    for (let j = 0; j <= rows; j++) {
      const [px, py] = pt(0, j);
      j === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    }
    for (let j = rows; j >= 0; j--) {
      const [px, py] = pt(cols, j);
      ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.stroke();

    // Vertical zigzags
    for (let i = 1; i < cols; i++) {
      ctx.strokeStyle = i % 2 === 1 ? '#c83e2b' : '#215596';
      ctx.setLineDash(i % 2 === 1 ? [] : [4 * dpr, 2.5 * dpr]);
      ctx.beginPath();
      for (let j = 0; j <= rows; j++) {
        const [px, py] = pt(i, j);
        j === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    // Horizontal alternating
    for (let j = 1; j < rows; j++) {
      for (let i = 0; i < cols; i++) {
        const [xA, yA] = pt(i, j);
        const [xB, yB] = pt(i + 1, j);
        const isM = (i + j) % 2 === 1;
        ctx.strokeStyle = isM ? '#c83e2b' : '#215596';
        ctx.setLineDash(isM ? [] : [4 * dpr, 2.5 * dpr]);
        ctx.beginPath();
        ctx.moveTo(xA, yA);
        ctx.lineTo(xB, yB);
        ctx.stroke();
      }
    }
  } else if (metaState.model === 'eggbox') {
    // Non-Euclidean cone vertex schematic: 4 rhombi with angular deficit wedge!
    const cx = innerX + innerW * 0.5;
    const cy = innerY + innerH * 0.52;
    const R = Math.min(innerW, innerH) * 0.44;
    const aRad = metaState.alphaDeg * DEG;
    const total = 4 * aRad;
    const deficit = 2 * Math.PI - total;

    ctx.fillStyle = 'rgba(200, 62, 43, 0.14)';
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, R, -deficit / 2, deficit / 2);
    ctx.closePath();
    ctx.fill();

    for (let k = 0; k <= 4; k++) {
      const ang = deficit / 2 + k * aRad;
      ctx.strokeStyle = k === 0 || k === 4 ? '#1a1d24' : (k % 2 === 1 ? '#c83e2b' : '#215596');
      ctx.setLineDash(k % 2 === 0 && k > 0 && k < 4 ? [3 * dpr, 2 * dpr] : []);
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + R * Math.cos(ang), cy + R * Math.sin(ang));
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.fillStyle = '#c83e2b';
    ctx.font = `700 ${8.5 * dpr}px ui-monospace, monospace`;
    ctx.fillText(`Δ=${Math.round(360 - 4 * metaState.alphaDeg)}° cut`, cx + 4 * dpr, cy + 3 * dpr);
  } else {
    // Waterbomb 6-crease unit cell
    const sz = Math.min(innerW, innerH) * 0.86;
    const bx = innerX + (innerW - sz) / 2;
    const by = innerY + (innerH - sz) / 2;
    ctx.strokeStyle = '#1a1d24';
    ctx.lineWidth = 1.1 * dpr;
    ctx.strokeRect(bx, by, sz, sz);
    // Horizontal valley
    ctx.strokeStyle = '#215596';
    ctx.setLineDash([4 * dpr, 2.5 * dpr]);
    ctx.beginPath();
    ctx.moveTo(bx, by + sz / 2);
    ctx.lineTo(bx + sz, by + sz / 2);
    ctx.stroke();
    // Diagonals mountain
    ctx.strokeStyle = '#c83e2b';
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(bx, by); ctx.lineTo(bx + sz, by + sz);
    ctx.moveTo(bx + sz, by); ctx.lineTo(bx, by + sz);
    ctx.stroke();
  }
  ctx.restore();
}

function renderPoissonPlot() {
  const { w, h, dpr } = syncCanvasDPR(poissonCanvas);
  const ctx = poissonCanvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);

  const padL = 42 * dpr, padR = 14 * dpr, padT = 18 * dpr, padB = 24 * dpr;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const alpha = metaState.alphaDeg * DEG;

  if (metaState.model === 'waterbomb') {
    // Plot Y-contraction cos(v) = sqrt(1 - tan^2(u/2)) vs u!
    ctx.strokeStyle = '#bfb39d';
    ctx.lineWidth = 1 * dpr;
    ctx.strokeRect(padL, padT, pw, ph);

    ctx.strokeStyle = '#215596';
    ctx.lineWidth = 2.2 * dpr;
    ctx.beginPath();
    for (let i = 0; i <= 80; i++) {
      const uDeg = (i / 80) * 88;
      const sinV = Math.min(0.9999, Math.tan((uDeg * DEG) / 2));
      const cosV = Math.sqrt(Math.max(0, 1 - sinV * sinV));
      const x = padL + (uDeg / 88) * pw;
      const y = padT + (1 - cosV) * ph;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();

    const uNow = Math.min(88, metaState.foldParam);
    const sinV = Math.min(0.9999, Math.tan((uNow * DEG) / 2));
    const cosV = Math.sqrt(Math.max(0, 1 - sinV * sinV));
    const px = padL + (uNow / 88) * pw;
    const py = padT + (1 - cosV) * ph;

    ctx.fillStyle = '#c83e2b';
    ctx.beginPath();
    ctx.arc(px, py, 4.5 * dpr, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#5a606c';
    ctx.font = `600 ${9.5 * dpr}px ui-monospace, monospace`;
    ctx.fillText('1.0', 8 * dpr, padT + 4 * dpr);
    ctx.fillText('0.0', 8 * dpr, padT + ph + 3 * dpr);
    ctx.fillText('Waterbomb Y-Span cos(v) vs u', padL + 6 * dpr, padT + 13 * dpr);
    ctx.fillText('u = 0°', padL, h - 7 * dpr);
    ctx.fillText('88°', padL + pw - 22 * dpr, h - 7 * dpr);
    return;
  }

  const isMiura = metaState.model === 'miura';
  // Y-axis range: Miura [-maxNu, +0.4], Eggbox [-0.4, +4.0]
  const yMin = isMiura ? -Math.min(8, Math.max(2.5, Math.tan(alpha) ** 2 * 1.1)) : -0.5;
  const yMax = isMiura ? 0.5 : 4.2;
  const mapY = (val) => {
    const clamped = Math.max(yMin, Math.min(yMax, val));
    return padT + ((yMax - clamped) / (yMax - yMin)) * ph;
  };

  // Shaded negative (auxetic) vs positive regions
  const yZero = mapY(0);
  ctx.fillStyle = 'rgba(200, 62, 43, 0.08)';
  ctx.fillRect(padL, yZero, pw, padT + ph - yZero);
  ctx.fillStyle = 'rgba(33, 85, 150, 0.07)';
  ctx.fillRect(padL, padT, pw, yZero - padT);

  // Zero axis
  ctx.strokeStyle = '#7e7667';
  ctx.setLineDash([4 * dpr, 3 * dpr]);
  ctx.lineWidth = 1.1 * dpr;
  ctx.beginPath();
  ctx.moveTo(padL, yZero);
  ctx.lineTo(padL + pw, yZero);
  ctx.stroke();
  ctx.setLineDash([]);

  // Frame
  ctx.strokeStyle = '#bfb39d';
  ctx.lineWidth = 1 * dpr;
  ctx.strokeRect(padL, padT, pw, ph);

  // Curve
  ctx.strokeStyle = isMiura ? '#c83e2b' : '#215596';
  ctx.lineWidth = 2.3 * dpr;
  ctx.beginPath();
  for (let i = 0; i <= 90; i++) {
    const t = i / 90;
    const nu = isMiura
      ? miuraKinematics(alpha, t * 85 * DEG).nuSL
      : eggboxKinematics(alpha, t).nuSL;
    const x = padL + t * pw;
    const y = mapY(nu);
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Current dot
  const tNow = isMiura ? metaState.foldParam / 85 : metaState.foldParam / 100;
  const nuNow = isMiura
    ? miuraKinematics(alpha, metaState.foldParam * DEG).nuSL
    : eggboxKinematics(alpha, tNow).nuSL;
  const dotX = padL + tNow * pw;
  const dotY = mapY(nuNow);

  ctx.strokeStyle = '#9e762f';
  ctx.lineWidth = 1 * dpr;
  ctx.beginPath();
  ctx.moveTo(dotX, padT); ctx.lineTo(dotX, padT + ph);
  ctx.stroke();

  ctx.fillStyle = '#9e762f';
  ctx.beginPath();
  ctx.arc(dotX, dotY, 4.8 * dpr, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 1.5 * dpr;
  ctx.stroke();

  // Labels
  ctx.fillStyle = '#5a606c';
  ctx.font = `600 ${9.5 * dpr}px ui-monospace, monospace`;
  ctx.fillText('0', 22 * dpr, yZero + 3 * dpr);
  ctx.fillText(isMiura ? yMin.toFixed(1) : `+${yMax.toFixed(1)}`, 6 * dpr, isMiura ? padT + ph : padT + 8 * dpr);
  ctx.fillStyle = isMiura ? '#c83e2b' : '#215596';
  if (isMiura) {
    ctx.fillText('AUXETIC (ν < 0)', padL + 8 * dpr, yZero + 14 * dpr);
  } else {
    ctx.fillText('CONVENTIONAL (ν > 0)', padL + pw - 122 * dpr, padT + 14 * dpr);
  }
  ctx.fillStyle = '#5a606c';
  ctx.fillText(isMiura ? 'θ = 0°' : 'X-wide', padL, h - 7 * dpr);
  ctx.fillText(isMiura ? '85°' : 'Y-wide', padL + pw - 36 * dpr, h - 7 * dpr);
}

function renderMeta3D() {
  const { w, h, dpr } = syncCanvasDPR(metaCanvas);
  const ctx = metaCanvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);

  const mesh = getCurrentMetaMesh();
  const baseScale = Math.min(w, h) * 0.115 * metaState.cam.zoom;
  const cx = w * 0.5;
  const cy = h * 0.47;

  // Project and depth-sort all rigid facets (painter's algorithm)
  const renderFaces = mesh.faces.map((f) => {
    const proj = f.pts.map((p) => projectPoint3D(p, metaState.cam, cx, cy, baseScale));
    let avgDepth = 0;
    for (const q of proj) avgDepth += q.depth;
    avgDepth /= proj.length;

    const e1 = vSub(proj[1].v3, proj[0].v3);
    const e2 = vSub(proj[2].v3, proj[0].v3);
    const nView = vNorm(vCross(e1, e2));
    // Screen-space winding: CCW world face viewed from above (+Z) has cross2D < 0
    const cross2D = (proj[1].sx - proj[0].sx) * (proj[2].sy - proj[0].sy)
                  - (proj[1].sy - proj[0].sy) * (proj[2].sx - proj[0].sx);
    const isFront = cross2D < 0;
    return { proj, edges: f.edges || [], avgDepth, nView, isFront, parity: f.parity };
  });

  renderFaces.sort((a, b) => a.avgDepth - b.avgDepth);

  // Subtle floor shadow under the floating metamaterial
  ctx.save();
  ctx.fillStyle = 'rgba(26, 29, 36, 0.065)';
  ctx.beginPath();
  ctx.ellipse(cx, cy + h * 0.30, Math.max(48, mesh.totalWidth * baseScale * 0.44), Math.max(20, mesh.totalHeight * baseScale * 0.14), 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // Draw faces WITH occlusion-correct per-face Mountain/Valley/Border creases!
  for (const rf of renderFaces) {
    ctx.beginPath();
    rf.proj.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.sx, p.sy) : ctx.lineTo(p.sx, p.sy)));
    ctx.closePath();
    ctx.fillStyle = shadePaperColor(rf.nView, rf.isFront, rf.parity);
    ctx.fill();

    // Per-edge crease rendering (sorted right with the face — zero see-through creases!)
    const n = rf.proj.length;
    for (let k = 0; k < n; k++) {
      const a = rf.proj[k];
      const b = rf.proj[(k + 1) % n];
      const t = rf.edges[k] || 'B';
      ctx.save();
      if (t === 'M') {
        ctx.strokeStyle = 'rgba(200, 62, 43, 0.88)';
        ctx.lineWidth = 1.65 * dpr;
        ctx.setLineDash([]);
      } else if (t === 'V') {
        ctx.strokeStyle = 'rgba(33, 85, 150, 0.85)';
        ctx.lineWidth = 1.55 * dpr;
        ctx.setLineDash([5 * dpr, 3 * dpr]);
      } else {
        ctx.strokeStyle = 'rgba(26, 29, 36, 0.34)';
        ctx.lineWidth = 1.0 * dpr;
        ctx.setLineDash([]);
      }
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();
      ctx.restore();
    }
  }

  // 2D crease map inset
  if (metaState.showCreaseInset) {
    drawCreasePatternInset(ctx, w, h, dpr);
  }

  // Update telemetry
  const k = mesh.kinematics;
  document.getElementById('meta-stretch-badge').textContent =
    `Edge Stretch: ${(mesh.maxEdgeErr * 100).toFixed(4)}%`;

  const nuPill = document.getElementById('nu-live-pill');
  if (metaState.model === 'miura') {
    nuPill.textContent = `ν = ${k.nuSL.toFixed(2)}`;
    nuPill.className = 'mono-pill fail';
  } else if (metaState.model === 'eggbox') {
    nuPill.textContent = `ν = +${k.nuSL.toFixed(2)}`;
    nuPill.className = 'mono-pill pass';
  } else {
    nuPill.textContent = `sin(v) = tan(u/2)`;
    nuPill.className = 'mono-pill';
  }

  document.getElementById('stat-area').textContent = `${(k.areaRatio * 100).toFixed(1)}%`;
  document.getElementById('stat-height').textContent = `${k.H.toFixed(2)} a`;
  document.getElementById('stat-x').textContent = `${((mesh.totalWidth / mesh.flatWidth) * 100).toFixed(1)}%`;
  document.getElementById('stat-y').textContent = `${((mesh.totalHeight / mesh.flatHeight) * 100).toFixed(1)}%`;

  renderPoissonPlot();
}

function syncMetaUI() {
  const cap = document.getElementById('meta-caption');
  if (metaState.model === 'miura') {
    lblFold.textContent = 'Deployment Fold θ';
    slFold.min = '0'; slFold.max = '85'; slFold.step = '0.5';
    slFold.value = String(metaState.foldParam);
    valFold.textContent = `${Number(metaState.foldParam).toFixed(1)}°`;
    alphaBlock.style.display = 'block';
    cap.innerHTML = `<strong>Miura-ori (Koryo Miura, 1970 · JAXA Space Flyer Unit, 1995):</strong> Every parallelogram stays strictly rigid (0% stretch). Pulling along Y expands X simultaneously — an <em>auxetic</em> metamaterial with exact Poisson's ratio <code>ν = −cos²θ·tan²α &lt; 0</code>.`;
  } else if (metaState.model === 'eggbox') {
    lblFold.textContent = 'Shear Deployment s';
    slFold.min = '4'; slFold.max = '96'; slFold.step = '1';
    slFold.value = String(metaState.foldParam);
    valFold.textContent = `${Math.round(metaState.foldParam)}%`;
    alphaBlock.style.display = 'block';
    cap.innerHTML = `<strong>Non-Euclidean Eggbox Dual (Schenk &amp; Guest 2013):</strong> Built from the <em>exact same rigid parallelogram panels</em>, but vertices sum to <code>4α = ${4 * metaState.alphaDeg}° &lt; 360°</code>. That single topological change flips Poisson's ratio strictly positive: <code>ν = +(H_y·dx / H_x·dy)² &gt; 0</code>!`;
  } else {
    lblFold.textContent = 'Actuator Angle u';
    slFold.min = '0'; slFold.max = '86'; slFold.step = '0.5';
    slFold.value = String(metaState.foldParam);
    valFold.textContent = `${Number(metaState.foldParam).toFixed(1)}°`;
    alphaBlock.style.display = 'none';
    cap.innerHTML = `<strong>Waterbomb 6-Vertex Tessellation:</strong> Each square cell has 6 rigid triangles (45°/45°/90°) coupled by the exact closed-form law <code>sin(v) = tan(u/2)</code>, collapsing smoothly into a flat packet with zero panel bending.`;
  }
  valAlpha.textContent = `${metaState.alphaDeg}°`;
  renderMeta3D();
}

// Meta controls
document.getElementById('meta-model-btns').addEventListener('click', (e) => {
  const btn = e.target.closest('.seg-btn');
  if (!btn) return;
  stopMetaAnim();
  metaState.model = btn.dataset.model;
  metaState.foldParam = metaState.model === 'eggbox' ? 50 : 40;
  document.querySelectorAll('#meta-model-btns .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
  syncMetaUI();
});

slFold.addEventListener('input', () => {
  stopMetaAnim();
  metaState.foldParam = Number(slFold.value);
  syncMetaUI();
});

slAlpha.addEventListener('input', () => {
  metaState.alphaDeg = Number(slAlpha.value);
  syncMetaUI();
});

document.getElementById('grid-size-btns').addEventListener('click', (e) => {
  const btn = e.target.closest('.chip-btn');
  if (!btn) return;
  const g = Number(btn.dataset.grid);
  metaState.gridCols = g;
  metaState.gridRows = g === 8 ? 6 : g;
  document.querySelectorAll('#grid-size-btns .chip-btn').forEach((b) => b.classList.toggle('active', b === btn));
  renderMeta3D();
});

document.getElementById('chk-cp-inset').addEventListener('change', (e) => {
  metaState.showCreaseInset = e.target.checked;
  renderMeta3D();
});

document.getElementById('btn-flatten-meta').addEventListener('click', () => {
  stopMetaAnim();
  metaState.foldParam = metaState.model === 'eggbox' ? 50 : 0;
  syncMetaUI();
});

document.getElementById('btn-stow-meta').addEventListener('click', () => {
  stopMetaAnim();
  metaState.foldParam = metaState.model === 'eggbox' ? 88 : 80;
  syncMetaUI();
});

document.getElementById('btn-reset-cam').addEventListener('click', () => {
  metaState.cam = { yaw: -0.48, pitch: 0.84, dist: 16, zoom: 1.24 };
  renderMeta3D();
});

btnAnimateMeta.addEventListener('click', () => {
  if (metaState.animating) {
    stopMetaAnim();
    return;
  }
  metaState.animating = true;
  metaState.animStartMs = performance.now();
  btnAnimateMeta.textContent = '⏸ Pause Fold';
  const tick = (now) => {
    if (!metaState.animating) return;
    const elapsed = (now - metaState.animStartMs) / 1000;
    if (elapsed > 28) { stopMetaAnim(); return; } // Auto-pause after 28s idle
    const wave = 0.5 - 0.5 * Math.cos(elapsed * 1.15);
    metaState.foldParam = metaState.model === 'eggbox' ? 8 + wave * 84 : wave * 82;
    syncMetaUI();
    metaState.animRaf = requestAnimationFrame(tick);
  };
  metaState.animRaf = requestAnimationFrame(tick);
});

// 3D Orbit Drag on Meta Canvas
let metaDrag = null;
metaCanvas.addEventListener('pointerdown', (e) => {
  metaDrag = { x: e.clientX, y: e.clientY, yaw: metaState.cam.yaw, pitch: metaState.cam.pitch };
  metaCanvas.setPointerCapture(e.pointerId);
});
metaCanvas.addEventListener('pointermove', (e) => {
  if (!metaDrag) return;
  metaState.cam.yaw = metaDrag.yaw + (e.clientX - metaDrag.x) * 0.008;
  metaState.cam.pitch = Math.max(-1.25, Math.min(1.45, metaDrag.pitch + (e.clientY - metaDrag.y) * 0.008));
  renderMeta3D();
});
metaCanvas.addEventListener('pointerup', () => { metaDrag = null; });
metaCanvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  metaState.cam.zoom = Math.max(0.55, Math.min(1.85, metaState.cam.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
  renderMeta3D();
}, { passive: false });

// =========================================================================
// TAB II: SINGLE-VERTEX FLAT-FOLDABILITY LAB
// =========================================================================
const vertexPresets = {
  miura60:     { rays: [0, 60, 180, 300], mvs: ['V', 'M', 'M', 'M'], mode: 1 },
  asym:        { rays: [0, 50, 125, 255], mvs: ['V', 'M', 'M', 'M'], mode: 2 },
  waterbomb6:  { rays: [0, 45, 135, 180, 225, 315], mvs: ['V', 'M', 'M', 'V', 'M', 'M'], mode: 2 },
  badKawasaki: { rays: [0, 52, 165, 242], mvs: ['V', 'M', 'M', 'M'], mode: 2 },
  badBLB:      { rays: [0, 30, 110, 180, 230, 310], mvs: ['M', 'M', 'V', 'M', 'M', 'V'], mode: 2 },
};

const vertexState = {
  rays: [...vertexPresets.miura60.rays],
  mvs: [...vertexPresets.miura60.mvs],
  gamma1Deg: 85,
  mode: 1,
  cam: { yaw: -0.55, pitch: 0.62, dist: 8, zoom: 1.0 },
  dragIdx: -1,
  movedDuringDrag: false,
};

const v2dCanvas = document.getElementById('vertex-2d-canvas');
const v3dCanvas = document.getElementById('vertex-3d-canvas');
const slGamma1 = document.getElementById('sl-gamma1');

function renderVertexLab() {
  const analysis = analyzeSingleVertex(vertexState.rays, vertexState.mvs);

  // Update theorem cards
  const setBadge = (id, ok) => {
    const el = document.getElementById(id);
    el.textContent = ok ? 'PASS' : 'FAIL';
    el.className = `thm-badge ${ok ? 'pass' : 'fail'}`;
  };
  setBadge('badge-kawasaki', analysis.kawasakiOk);
  setBadge('badge-maekawa', analysis.maekawaOk);
  setBadge('badge-blb', analysis.blbOk && analysis.flatFoldable);

  document.getElementById('math-kawasaki').textContent =
    `Σ(−1)ⁱ αᵢ = ${analysis.altSum >= 0 ? '+' : ''}${analysis.altSum.toFixed(1)}° · Odd = ${analysis.oddSum.toFixed(1)}°, Even = ${analysis.evenSum.toFixed(1)}°`;
  document.getElementById('math-maekawa').textContent =
    `M = ${analysis.mCount}, V = ${analysis.vCount} · M − V = ${analysis.maekawaDiff >= 0 ? '+' : ''}${analysis.maekawaDiff} (needs ±2)`;
  document.getElementById('math-blb').textContent = analysis.blbViolations.length > 0
    ? `Violation at sector α${analysis.blbViolations[0].sectorIndex + 1} (${analysis.blbViolations[0].angle.toFixed(1)}°): both edges are ${analysis.blbViolations[0].mv}!`
    : (analysis.flatFoldable
        ? 'Iterative Justin crimping succeeds cleanly — zero layer crossings.'
        : 'Fix Kawasaki/Maekawa first to crimp all wedges flat.');

  const statusPill = document.getElementById('vertex-status-pill');
  statusPill.textContent = analysis.flatFoldable ? 'FLAT-FOLDABLE' : 'NOT FLAT-FOLDABLE';
  statusPill.className = `mono-pill ${analysis.flatFoldable ? 'pass' : 'fail'}`;

  document.getElementById('vertex-sectors-readout').textContent =
    'Sectors: ' + analysis.sectorsDeg.map((a, i) => `α${i + 1}=${a.toFixed(1)}°`).join(' · ');

  // Draw 2D Crease Disk
  drawVertex2D(analysis);
  // Draw 3D Rigid Vertex Preview
  drawVertex3D(analysis);
}

function drawVertex2D(analysis) {
  const { w, h, dpr } = syncCanvasDPR(v2dCanvas);
  const ctx = v2dCanvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);

  const cx = w * 0.5;
  const cy = h * 0.5;
  const R = Math.min(w, h) * 0.37;

  // Paper disk base with alternating odd/even Kawasaki sector tints
  const sorted = analysis.sorted;
  const badSet = new Set(analysis.blbViolations.map((v) => v.sectorIndex));
  for (let i = 0; i < sorted.length; i++) {
    const a0 = sorted[i].ang * DEG;
    const a1 = a0 + analysis.sectorsDeg[i] * DEG;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, R, -a1, -a0); // CCW math angle
    ctx.closePath();
    if (badSet.has(i)) {
      ctx.fillStyle = 'rgba(200, 62, 43, 0.24)';
    } else {
      ctx.fillStyle = i % 2 === 0 ? 'rgba(251, 248, 241, 0.96)' : 'rgba(232, 223, 203, 0.85)';
    }
    ctx.fill();

    // Sector angle label
    const mid = (a0 + a1) * 0.5;
    const lx = cx + Math.cos(mid) * R * 0.6;
    const ly = cy - Math.sin(mid) * R * 0.6;
    ctx.fillStyle = badSet.has(i) ? '#b63226' : '#5a606c';
    ctx.font = `700 ${11 * dpr}px ui-monospace, monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`${Math.round(analysis.sectorsDeg[i])}°`, lx, ly);
  }

  // Disk outline
  ctx.strokeStyle = '#9f9481';
  ctx.lineWidth = 1.6 * dpr;
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.stroke();

  // Crease rays & draggable handles
  for (let i = 0; i < sorted.length; i++) {
    const s = sorted[i];
    const rad = s.ang * DEG;
    const ex = cx + Math.cos(rad) * R;
    const ey = cy - Math.sin(rad) * R;
    const isM = s.mv === 'M';

    ctx.save();
    ctx.strokeStyle = isM ? '#c83e2b' : '#215596';
    ctx.lineWidth = 2.8 * dpr;
    ctx.setLineDash(isM ? [] : [7 * dpr, 4 * dpr]);
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(ex, ey);
    ctx.stroke();
    ctx.restore();

    // Draggable handle on rim
    ctx.fillStyle = isM ? '#c83e2b' : '#215596';
    ctx.beginPath();
    ctx.arc(ex, ey, 9 * dpr, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#fbf8f1';
    ctx.lineWidth = 2 * dpr;
    ctx.stroke();

    ctx.fillStyle = '#fff';
    ctx.font = `800 ${10 * dpr}px ui-monospace, monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(s.mv, ex, ey + 0.5 * dpr);
  }

  // Center vertex pin
  ctx.fillStyle = '#1a1d24';
  ctx.beginPath();
  ctx.arc(cx, cy, 4.5 * dpr, 0, Math.PI * 2);
  ctx.fill();
}

function drawVertex3D(analysis) {
  const { w, h, dpr } = syncCanvasDPR(v3dCanvas);
  const ctx = v3dCanvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);

  const loopPill = document.getElementById('vertex-loop-pill');
  const gammasEl = document.getElementById('val-gammas');
  const btnM1 = document.getElementById('btn-mode-1');
  const btnM2 = document.getElementById('btn-mode-2');

  if (analysis.n !== 4 || !analysis.kawasakiOk) {
    loopPill.textContent = analysis.n !== 4 ? '6-CREASE (2-DOF)' : 'KAWASAKI BROKEN';
    loopPill.className = `mono-pill ${analysis.n === 6 && analysis.flatFoldable ? 'pass' : 'fail'}`;
    gammasEl.textContent = analysis.n === 6
      ? 'Degree-6 vertices have 3 DOF (extra freedom beyond 1-DOF degree-4!)'
      : 'Click "Snap to Kawasaki" to close the 3D rigid loop.';

    // Draw clean schematic message on canvas
    ctx.fillStyle = '#5a606c';
    ctx.font = `600 ${13 * dpr}px Georgia, serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    if (analysis.n === 6) {
      ctx.fillText('Degree-6 Vertex (3 Degrees of Freedom)', w / 2, h / 2 - 14 * dpr);
      ctx.font = `500 ${11 * dpr}px -apple-system, sans-serif`;
      ctx.fillText('Check Tab I → Waterbomb for symmetric 1-DOF degree-6 folding,', w / 2, h / 2 + 12 * dpr);
      ctx.fillText('or select a 4-crease preset above for exact Huffman–Tachi 3D folding.', w / 2, h / 2 + 30 * dpr);
    } else {
      ctx.fillStyle = '#b63226';
      ctx.fillText(`Cannot fold flat rigidly: Σ(−1)ⁱ αᵢ = ${analysis.altSum.toFixed(1)}° ≠ 0°`, w / 2, h / 2 - 10 * dpr);
      ctx.fillStyle = '#5a606c';
      ctx.font = `500 ${11 * dpr}px -apple-system, sans-serif`;
      ctx.fillText('Drag crease handles until odd & even sectors both sum to 180°, or click "Snap to Kawasaki".', w / 2, h / 2 + 16 * dpr);
    }
    return;
  }

  const a1 = analysis.sectorsDeg[0] * DEG;
  const a2 = analysis.sectorsDeg[1] * DEG;
  const sol = solveDegree4RigidVertex(a1, a2, vertexState.gamma1Deg * DEG, vertexState.mode);

  btnM1.classList.toggle('active', sol.activeMode === 1);
  btnM2.classList.toggle('active', sol.activeMode === 2);
  loopPill.textContent = `‖Π R − I‖ = ${sol.loopErr.toExponential(1)}`;
  loopPill.className = 'mono-pill pass';
  gammasEl.textContent = `γ = [${sol.gammas.map((g) => `${Math.round(g * RAD)}°`).join(', ')}]`;

  // Center the 3D folded cone nicely in the viewport
  let meanX = 0, meanY = 0, meanZ = 0, cnt = 0;
  for (const f of sol.faces) {
    for (const p of f.rimPts) { meanX += p[0]; meanY += p[1]; meanZ += p[2]; cnt++; }
  }
  const shift = [meanX / (cnt * 1.6), meanY / (cnt * 1.6), meanZ / (cnt * 1.6)];
  const adj = (p) => [p[0] - shift[0], p[1] - shift[1], p[2] - shift[2]];

  const cx = w * 0.5;
  const cy = h * 0.50;
  const scale = Math.min(w, h) * 0.44;

  // Build triangular fan slices for smooth depth-sorted 3D paper sectors
  const tris = [];
  for (const f of sol.faces) {
    for (let s = 0; s < f.rimPts.length - 1; s++) {
      const p0 = projectPoint3D(adj(f.origin), vertexState.cam, cx, cy, scale);
      const p1 = projectPoint3D(adj(f.rimPts[s]), vertexState.cam, cx, cy, scale);
      const p2 = projectPoint3D(adj(f.rimPts[s + 1]), vertexState.cam, cx, cy, scale);
      const e1 = vSub(p1.v3, p0.v3);
      const e2 = vSub(p2.v3, p0.v3);
      const nView = vNorm(vCross(e1, e2));
      const cross2D = (p1.sx - p0.sx) * (p2.sy - p0.sy) - (p1.sy - p0.sy) * (p2.sx - p0.sx);
      tris.push({
        pts: [p0, p1, p2],
        depth: (p0.depth + p1.depth + p2.depth) / 3,
        nView,
        isFront: cross2D < 0,
        parity: f.sectorIndex % 2,
      });
    }
  }
  tris.sort((a, b) => a.depth - b.depth);

  for (const t of tris) {
    ctx.beginPath();
    ctx.moveTo(t.pts[0].sx, t.pts[0].sy);
    ctx.lineTo(t.pts[1].sx, t.pts[1].sy);
    ctx.lineTo(t.pts[2].sx, t.pts[2].sy);
    ctx.closePath();
    ctx.fillStyle = shadePaperColor(t.nView, t.isFront, t.parity);
    ctx.fill();
    ctx.strokeStyle = ctx.fillStyle;
    ctx.lineWidth = 0.6 * dpr;
    ctx.stroke();

    // Crisp outer rim stroke
    ctx.strokeStyle = 'rgba(26, 29, 36, 0.42)';
    ctx.lineWidth = 1.2 * dpr;
    ctx.beginPath();
    ctx.moveTo(t.pts[1].sx, t.pts[1].sy);
    ctx.lineTo(t.pts[2].sx, t.pts[2].sy);
    ctx.stroke();
  }

  // Draw the 4 exact 3D crease rays colored by sign of gamma_i!
  const o2d = projectPoint3D(adj([0, 0, 0]), vertexState.cam, cx, cy, scale);
  sol.rays3D.forEach((ray, i) => {
    const end2d = projectPoint3D(adj(ray), vertexState.cam, cx, cy, scale);
    const isM = sol.gammas[i] >= 0;
    ctx.save();
    ctx.strokeStyle = isM ? '#c83e2b' : '#215596';
    ctx.lineWidth = 2.6 * dpr;
    ctx.setLineDash(isM ? [] : [6 * dpr, 3 * dpr]);
    ctx.beginPath();
    ctx.moveTo(o2d.sx, o2d.sy);
    ctx.lineTo(end2d.sx, end2d.sy);
    ctx.stroke();
    ctx.restore();
  });
}

// Interactive 2D Disk Drag & Click-to-Flip
function getDiskPointer(e) {
  const rect = v2dCanvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const cx = rect.width * 0.5;
  const cy = rect.height * 0.5;
  const R = Math.min(rect.width, rect.height) * 0.37;
  return { x, y, cx, cy, R };
}

v2dCanvas.addEventListener('pointerdown', (e) => {
  const { x, y, cx, cy, R } = getDiskPointer(e);
  let bestIdx = -1, bestDist = 22;
  vertexState.rays.forEach((ang, idx) => {
    const hx = cx + Math.cos(ang * DEG) * R;
    const hy = cy - Math.sin(ang * DEG) * R;
    const d = Math.hypot(x - hx, y - hy);
    if (d < bestDist) { bestDist = d; bestIdx = idx; }
  });
  if (bestIdx >= 0) {
    vertexState.dragIdx = bestIdx;
    vertexState.movedDuringDrag = false;
    v2dCanvas.setPointerCapture(e.pointerId);
    return;
  }
  // Click near a crease ray line -> toggle M/V directly!
  const clickAng = ((Math.atan2(-(y - cy), x - cx) * RAD) + 360) % 360;
  const distFromCenter = Math.hypot(x - cx, y - cy);
  if (distFromCenter > 14 && distFromCenter < R + 12) {
    let closest = -1, minDiff = 10;
    vertexState.rays.forEach((ang, idx) => {
      const diff = Math.min(Math.abs(ang - clickAng), 360 - Math.abs(ang - clickAng));
      if (diff < minDiff) { minDiff = diff; closest = idx; }
    });
    if (closest >= 0) {
      vertexState.mvs[closest] = vertexState.mvs[closest] === 'M' ? 'V' : 'M';
      renderVertexLab();
    }
  }
});

v2dCanvas.addEventListener('pointermove', (e) => {
  if (vertexState.dragIdx < 0) return;
  const { x, y, cx, cy } = getDiskPointer(e);
  let ang = ((Math.atan2(-(y - cy), x - cx) * RAD) + 360) % 360;
  ang = Math.round(ang);
  if (Math.abs(ang - vertexState.rays[vertexState.dragIdx]) >= 1) {
    vertexState.movedDuringDrag = true;
    vertexState.rays[vertexState.dragIdx] = ang;
    renderVertexLab();
  }
});

v2dCanvas.addEventListener('pointerup', () => {
  if (vertexState.dragIdx >= 0 && !vertexState.movedDuringDrag) {
    // Tapping a handle flips M <-> V!
    const i = vertexState.dragIdx;
    vertexState.mvs[i] = vertexState.mvs[i] === 'M' ? 'V' : 'M';
    renderVertexLab();
  }
  vertexState.dragIdx = -1;
});

// Orbit 3D vertex canvas
let v3Drag = null;
v3dCanvas.addEventListener('pointerdown', (e) => {
  v3Drag = { x: e.clientX, y: e.clientY, yaw: vertexState.cam.yaw, pitch: vertexState.cam.pitch };
  v3dCanvas.setPointerCapture(e.pointerId);
});
v3dCanvas.addEventListener('pointermove', (e) => {
  if (!v3Drag) return;
  vertexState.cam.yaw = v3Drag.yaw + (e.clientX - v3Drag.x) * 0.009;
  vertexState.cam.pitch = Math.max(-1.25, Math.min(1.45, v3Drag.pitch + (e.clientY - v3Drag.y) * 0.009));
  renderVertexLab();
});
v3dCanvas.addEventListener('pointerup', () => { v3Drag = null; });

document.querySelectorAll('[data-vpreset]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const p = vertexPresets[btn.dataset.vpreset];
    vertexState.rays = [...p.rays];
    vertexState.mvs = [...p.mvs];
    vertexState.mode = p.mode;
    document.querySelectorAll('[data-vpreset]').forEach((b) => b.classList.toggle('active', b === btn));
    renderVertexLab();
  });
});

document.getElementById('btn-snap-kawasaki').addEventListener('click', () => {
  const analysis = analyzeSingleVertex(vertexState.rays, vertexState.mvs);
  if (analysis.n === 4) {
    // Keep ray 0 and ray 1, force ray 2 = ray 0 + 180? No: sectors [a1, a2, 180-a1, 180-a2]
    // => ray 2 = ray 0 + a1 + a2 (stays!), ray 3 = ray 0 + 180 + a2? Wait:
    // sector 0 = r1 - r0 = a1
    // sector 1 = r2 - r1 = a2
    // sector 2 = r3 - r2 = 180 - a1 => r3 = r2 + 180 - a1 = r0 + a1 + a2 + 180 - a1 = r0 + a2 + 180!
    const r0 = analysis.sorted[0].ang;
    const r1 = analysis.sorted[1].ang;
    const r2 = analysis.sorted[2].ang;
    const a2 = analysis.sectorsDeg[1];
    const r3 = (r0 + a2 + 180) % 360;
    vertexState.rays = [r0, r1, r2, r3];
    vertexState.mvs = analysis.sorted.map((s) => s.mv);
    renderVertexLab();
  } else if (analysis.n === 6) {
    // Adjust last ray by -altSum/2 to restore Kawasaki!
    const sorted = analysis.sorted;
    const delta = analysis.altSum / 2;
    vertexState.rays = sorted.map((s, idx) => idx === 5 ? (s.ang - delta + 360) % 360 : s.ang);
    vertexState.mvs = sorted.map((s) => s.mv);
    renderVertexLab();
  }
});

document.getElementById('btn-flip-all-mv').addEventListener('click', () => {
  vertexState.mvs = vertexState.mvs.map((m) => (m === 'M' ? 'V' : 'M'));
  renderVertexLab();
});

slGamma1.addEventListener('input', () => {
  vertexState.gamma1Deg = Number(slGamma1.value);
  document.getElementById('val-gamma1').textContent = `${vertexState.gamma1Deg}°`;
  renderVertexLab();
});

document.getElementById('btn-mode-1').addEventListener('click', () => {
  vertexState.mode = 1;
  renderVertexLab();
});
document.getElementById('btn-mode-2').addEventListener('click', () => {
  vertexState.mode = 2;
  renderVertexLab();
});

// =========================================================================
// TAB III: FOLD-AND-CUT THEATER (ONE STRAIGHT CUT)
// =========================================================================
const fcPresets = getFoldAndCutPresets();
const fcState = {
  presetIdx: 0,
  progress: 0, // 0..100 folding, 100..200 cutting, 200..300 unfolding & separating!
  animating: false,
  raf: 0,
  startMs: 0,
};

const fcSheetCanvas = document.getElementById('fc-sheet-canvas');
const fcFoldedCanvas = document.getElementById('fc-folded-canvas');
const slFcProgress = document.getElementById('sl-fc-progress');
const btnFcPlay = document.getElementById('btn-fc-play');

function stopFcAnim() {
  if (fcState.animating) {
    fcState.animating = false;
    cancelAnimationFrame(fcState.raf);
    btnFcPlay.textContent = '✂ Fold, Cut & Unfold';
  }
}

function renderFoldAndCut() {
  const preset = fcPresets[fcState.presetIdx];
  const p = fcState.progress;
  const foldT = Math.min(1, p / 100);
  const cutT = Math.max(0, Math.min(1, (p - 100) / 100));
  const unfoldT = Math.max(0, Math.min(1, (p - 200) / 100));

  document.getElementById('fc-year-pill').textContent = preset.year;
  document.getElementById('fc-desc').textContent = preset.subtitle;

  const phaseIdx = p < 35 ? 0 : (p < 110 ? 1 : (p < 210 ? 2 : 3));
  document.querySelectorAll('.step-pill').forEach((el, idx) => {
    el.classList.toggle('active', idx === phaseIdx);
  });

  const stageNames = [
    'Inspecting Crease Pattern',
    'Folding Paper onto Cut Line',
    'Slicing ONE Straight Cut',
    'Unfolding Cut-Out Shape!',
  ];
  document.getElementById('val-fc-progress').textContent = `${Math.round(p / 3)}% · ${stageNames[phaseIdx]}`;
  const stagePill = document.getElementById('fc-stage-pill');
  stagePill.textContent = unfoldT > 0.2 ? 'ONE-CUT COMPLETE' : (cutT > 0.05 ? 'CUTTING...' : (foldT > 0.9 ? 'EDGES COLLINEAR!' : 'FOLDING...'));
  stagePill.className = `mono-pill ${unfoldT > 0.2 || foldT > 0.9 ? 'pass' : ''}`;

  drawFcSheet(preset, unfoldT);
  drawFcFolded(preset, foldT, cutT, unfoldT);
}

function drawFcSheet(preset, unfoldT) {
  const { w, h, dpr } = syncCanvasDPR(fcSheetCanvas);
  const ctx = fcSheetCanvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);

  const cx = w * 0.5;
  const cy = h * 0.5;
  const S = Math.min(w, h) * 0.39;
  const map = ([x, y]) => [cx + x * S, cy + y * S];

  // Outer square paper sheet (shifts slightly down-left when cut-out lifts off!)
  const lift = unfoldT * 14 * dpr;
  ctx.save();
  ctx.shadowColor = 'rgba(26, 29, 36, 0.14)';
  ctx.shadowBlur = 12 * dpr;
  ctx.shadowOffsetY = 4 * dpr;
  ctx.fillStyle = unfoldT > 0.1 ? '#eae2d0' : '#fbf8f1';
  ctx.strokeStyle = '#6d6658';
  ctx.lineWidth = 1.6 * dpr;
  ctx.fillRect(cx - S, cy - S, S * 2, S * 2);
  ctx.strokeRect(cx - S, cy - S, S * 2, S * 2);
  ctx.restore();

  // Clip creases to square sheet
  ctx.save();
  ctx.beginPath();
  ctx.rect(cx - S, cy - S, S * 2, S * 2);
  ctx.clip();

  for (const cr of preset.creases) {
    const [x0, y0] = map(cr.p0);
    const [x1, y1] = map(cr.p1);
    ctx.strokeStyle = cr.type === 'M' ? 'rgba(200, 62, 43, 0.55)' : 'rgba(33, 85, 150, 0.55)';
    ctx.lineWidth = 1.4 * dpr;
    ctx.setLineDash(cr.type === 'M' ? [] : [5 * dpr, 3.5 * dpr]);
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // If unfolded after cut: show hollow dark cutout hole in the waste frame!
  if (unfoldT > 0.02) {
    ctx.fillStyle = `rgba(26, 29, 36, ${(0.18 * unfoldT).toFixed(3)})`;
    preset.polys.forEach((poly, pIdx) => {
      if (preset.id === 'sangaibisi' && pIdx !== 2) return;
      ctx.beginPath();
      poly.forEach((pt, idx) => {
        const [px, py] = map(pt);
        idx === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fill();
    });
  }
  ctx.restore();

  // Draw target polygon(s) — lifting cleanly out of the sheet as unfoldT -> 1!
  ctx.save();
  if (unfoldT > 0.02) {
    ctx.translate(lift * 0.7, -lift);
    ctx.shadowColor = 'rgba(26, 29, 36, 0.28)';
    ctx.shadowBlur = 16 * dpr * unfoldT;
    ctx.shadowOffsetY = 8 * dpr * unfoldT;
  }

  preset.polys.forEach((poly, pIdx) => {
    ctx.beginPath();
    poly.forEach((pt, idx) => {
      const [px, py] = map(pt);
      idx === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    });
    ctx.closePath();

    if (unfoldT > 0.02) {
      if (preset.id === 'sangaibisi') {
        const colors = ['#fbf8f1', '#efe4c8', '#dfc99b'];
        ctx.fillStyle = colors[pIdx % 3];
      } else {
        ctx.fillStyle = '#fbf8f1';
      }
      ctx.fill();
    } else {
      ctx.fillStyle = 'rgba(158, 118, 47, 0.11)';
      ctx.fill();
    }
    ctx.strokeStyle = '#9e762f';
    ctx.lineWidth = (2.4 + unfoldT * 0.8) * dpr;
    ctx.stroke();
  });
  ctx.restore();

  // Legend pill at bottom
  ctx.fillStyle = '#5a606c';
  ctx.font = `600 ${10.5 * dpr}px -apple-system, sans-serif`;
  ctx.textAlign = 'center';
  ctx.fillText(
    unfoldT > 0.35
      ? 'Cut-out shape lifts cleanly away from the frame — created by ONE single straight scissor cut!'
      : 'Gold = target cut edges · Red solid = Mountain · Blue dashed = Valley',
    cx,
    h - 14 * dpr
  );
}

function drawFcFolded(preset, foldT, cutT, unfoldT) {
  const { w, h, dpr } = syncCanvasDPR(fcFoldedCanvas);
  const ctx = fcFoldedCanvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);

  const cx = w * 0.5;
  const cy = h * 0.54;
  const S = Math.min(w, h) * 0.42;

  // Smoothly collapse wedges from 360° fan down to the single folded fundamental wedge!
  // After cutT === 1, re-open smoothly with unfoldT!
  const closedness = foldT * (1 - unfoldT * 0.85);
  const wedgeRad = preset.wedgeAngleDeg * DEG;
  const numCopies = Math.round(360 / preset.wedgeAngleDeg);

  // Compute the single straight cut line in fundamental wedge coordinates
  const [c0, c1] = preset.cutSegment;
  // Normalize fundamental wedge presentation nicely centered on the canvas
  const centerShiftX = -closedness * Math.sin(wedgeRad * 0.5) * S * 0.45;
  const centerShiftY = closedness * S * 0.24;
  ctx.save();
  ctx.translate(cx + centerShiftX, cy + centerShiftY);

  // Draw stacked folded layers
  const totalSpread = (1 - closedness);
  for (let k = numCopies - 1; k >= 0; k--) {
    const mirror = k % 2 === 1;
    // Fan angle collapses to 0 as closedness -> 1
    const baseAngle = k * wedgeRad * totalSpread;
    ctx.save();
    ctx.rotate(baseAngle);

    // Subtle z-layer stack offset when folded flat
    const stackOff = closedness * k * 0.85 * dpr;
    ctx.translate(stackOff * 0.4, -stackOff * 0.3);

    // Draw wedge slice
    ctx.beginPath();
    ctx.moveTo(0, 0);
    const angStart = preset.id === 'star5' || preset.id === 'star8' ? -Math.PI / 2 : -Math.PI / 2;
    const angEnd = angStart + wedgeRad;
    ctx.arc(0, 0, S * 0.94, angStart, angEnd);
    ctx.closePath();

    // If cut is complete, slightly separate the waste tip outside the cut!
    ctx.fillStyle = k === 0 ? '#fbf8f1' : (mirror ? '#ebe3d2' : '#f4eee0');
    ctx.fill();
    ctx.strokeStyle = 'rgba(26, 29, 36, 0.28)';
    ctx.lineWidth = 1.1 * dpr;
    ctx.stroke();

    // Target edge inside each wedge — notice as closedness -> 1, ALL gold edges stack onto ONE line!
    let pA, pB;
    if (preset.id === 'star5' || preset.id === 'star8') {
      pA = [c0[0] * S, c0[1] * S];
      pB = [c1[0] * S, c1[1] * S];
    } else if (preset.id === 'sangaibisi') {
      // Three nested diamonds mapped onto the single 45° diagonal x+y=0.30 (rotated cleanly into top-right wedge)
      pA = [0, -0.42 * S];
      pB = [0.42 * S, 0];
    } else {
      // Greek cross: both horizontal & folded vertical edge lie collinearly on y = -0.36*S!
      pA = [0, -0.36 * S];
      pB = [0.76 * S * Math.sin(wedgeRad), -0.76 * S * Math.cos(wedgeRad)];
    }

    ctx.strokeStyle = '#9e762f';
    ctx.lineWidth = 2.6 * dpr;
    ctx.beginPath();
    ctx.moveTo(pA[0], pA[1]);
    ctx.lineTo(pB[0], pB[1]);
    ctx.stroke();

    ctx.restore();
  }

  // Draw the ONE STRAIGHT SCISSOR CUT LINE across the folded packet (fades cleanly as paper unfolds!)
  if (foldT > 0.75 && unfoldT < 0.92) {
    const lineAlpha = Math.min(1, (foldT - 0.75) * 4) * Math.max(0, 1 - unfoldT * 1.25);
    let lx0, ly0, lx1, ly1;
    if (preset.id === 'star5' || preset.id === 'star8') {
      const dx = (c1[0] - c0[0]) * S;
      const dy = (c1[1] - c0[1]) * S;
      lx0 = c0[0] * S - dx * 0.55;
      ly0 = c0[1] * S - dy * 0.55;
      lx1 = c1[0] * S + dx * 0.75;
      ly1 = c1[1] * S + dy * 0.75;
    } else if (preset.id === 'sangaibisi') {
      lx0 = -0.22 * S; ly0 = -0.64 * S;
      lx1 = 0.66 * S;  ly1 = 0.24 * S;
    } else {
      const ex = 0.76 * S * Math.sin(wedgeRad);
      const ey = -0.76 * S * Math.cos(wedgeRad);
      const dx = ex, dy = ey + 0.36 * S;
      lx0 = -dx * 0.45; ly0 = -0.36 * S - dy * 0.45;
      lx1 = ex + dx * 0.55; ly1 = ey + dy * 0.55;
    }

    ctx.save();
    ctx.globalAlpha = lineAlpha;
    ctx.strokeStyle = '#c83e2b';
    ctx.lineWidth = 2.2 * dpr;
    ctx.setLineDash([7 * dpr, 4 * dpr]);
    ctx.beginPath();
    ctx.moveTo(lx0, ly0);
    ctx.lineTo(lx1, ly1);
    ctx.stroke();
    ctx.setLineDash([]);

    // Animated razor / scissor indicator sliding along the SINGLE straight line!
    if (cutT > 0) {
      const sx = lx0 + (lx1 - lx0) * cutT;
      const sy = ly0 + (ly1 - ly0) * cutT;
      // Completed cut trail
      ctx.strokeStyle = '#c83e2b';
      ctx.lineWidth = 3.2 * dpr;
      ctx.beginPath();
      ctx.moveTo(lx0, ly0);
      ctx.lineTo(sx, sy);
      ctx.stroke();

      // Scissor badge
      ctx.fillStyle = '#c83e2b';
      ctx.beginPath();
      ctx.arc(sx, sy, 11 * dpr, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#fff';
      ctx.font = `700 ${12 * dpr}px sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('✂', sx, sy + 0.5 * dpr);
    }
    ctx.restore();
  }

  ctx.restore();

  // Caption inside right stage
  ctx.fillStyle = '#5a606c';
  ctx.font = `600 ${10.5 * dpr}px -apple-system, sans-serif`;
  ctx.textAlign = 'center';
  const totalEdges = preset.polys.reduce((s, p) => s + p.length, 0);
  ctx.fillText(
    unfoldT > 0.12
      ? `Unfolding — all ${totalEdges} polygon edges emerged from that one straight cut!`
      : (foldT > 0.9
          ? `All ${totalEdges} polygon edges now stack onto ONE straight cut line!`
          : `Folding ${numCopies} paper layers onto the fundamental ${preset.wedgeAngleDeg}° wedge`),
    cx,
    h - 14 * dpr
  );
}

// Fold-and-Cut Controls
document.getElementById('fc-preset-btns').addEventListener('click', (e) => {
  const btn = e.target.closest('.chip-btn');
  if (!btn) return;
  stopFcAnim();
  fcState.presetIdx = fcPresets.findIndex((p) => p.id === btn.dataset.fc);
  fcState.progress = 0;
  slFcProgress.value = '0';
  document.querySelectorAll('#fc-preset-btns .chip-btn').forEach((b) => b.classList.toggle('active', b === btn));
  renderFoldAndCut();
});

slFcProgress.addEventListener('input', () => {
  stopFcAnim();
  fcState.progress = Number(slFcProgress.value);
  renderFoldAndCut();
});

document.querySelectorAll('.step-pill').forEach((btn) => {
  btn.addEventListener('click', () => {
    stopFcAnim();
    const targets = [0, 100, 200, 300];
    fcState.progress = targets[Number(btn.dataset.phase)];
    slFcProgress.value = String(fcState.progress);
    renderFoldAndCut();
  });
});

document.getElementById('btn-fc-reset').addEventListener('click', () => {
  stopFcAnim();
  fcState.progress = 0;
  slFcProgress.value = '0';
  renderFoldAndCut();
});

btnFcPlay.addEventListener('click', () => {
  if (fcState.animating) {
    stopFcAnim();
    return;
  }
  if (fcState.progress >= 298) fcState.progress = 0;
  fcState.animating = true;
  const startProg = fcState.progress;
  fcState.startMs = performance.now();
  btnFcPlay.textContent = '⏸ Pause';

  const tick = (now) => {
    if (!fcState.animating) return;
    const elapsed = (now - fcState.startMs) / 1000;
    fcState.progress = Math.min(300, startProg + elapsed * 58);
    slFcProgress.value = String(Math.round(fcState.progress));
    renderFoldAndCut();
    if (fcState.progress >= 300) {
      stopFcAnim();
      return;
    }
    fcState.raf = requestAnimationFrame(tick);
  };
  fcState.raf = requestAnimationFrame(tick);
});

// =========================================================================
// INITIAL RENDER & RESIZE
// =========================================================================
function renderActiveTab() {
  if (activeTab === 'metamaterials') syncMetaUI();
  else if (activeTab === 'vertex') renderVertexLab();
  else renderFoldAndCut();
}

window.addEventListener('resize', () => renderActiveTab());
syncMetaUI();
