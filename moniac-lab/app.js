import {
  GRAVITY,
  CAM_REGIMES,
  MONIAC_PRESETS,
  MoniacCabinet,
  sutroWidth,
  sutroDischargeExact,
  sutroDischargeNumeric,
  rectWeirDischarge,
  orificeDischarge,
  evaluateWeirLinearity,
  PID_PRESETS,
  phillipsRouthHurwitz,
  simulatePhillipsPID,
  MEADE_PRESETS,
  MeadeTwinMoniacs,
} from './moniac-engine.mjs';

// ============================================================================
// SHARED CANVAS & UI UTILITIES
// ============================================================================

function setupHiDPI(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Number(canvas.getAttribute('width'));
  const h = Number(canvas.getAttribute('height'));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function roundRectPath(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function drawPerspexTank(ctx, { x, y, w, h, fillFrac, color, glowColor, label, sublabel, phase = 0, showFloat = false }) {
  const clamped = Math.max(0.02, Math.min(0.96, fillFrac));
  const fluidH = (h - 6) * clamped;
  const fluidY = y + h - 3 - fluidH;

  // Tank back glass
  ctx.save();
  roundRectPath(ctx, x, y, w, h, 7);
  ctx.fillStyle = 'rgba(11, 16, 26, 0.88)';
  ctx.fill();
  ctx.clip();

  // Subtle internal millimeter scale
  ctx.strokeStyle = 'rgba(230, 190, 108, 0.13)';
  ctx.lineWidth = 1;
  for (let i = 1; i < 6; i++) {
    const ty = y + (h * i) / 6;
    ctx.beginPath();
    ctx.moveTo(x + 3, ty);
    ctx.lineTo(x + 11, ty);
    ctx.moveTo(x + w - 11, ty);
    ctx.lineTo(x + w - 3, ty);
    ctx.stroke();
  }

  // Dyed liquid body with animated wave meniscus
  const grad = ctx.createLinearGradient(x, fluidY, x, y + h);
  grad.addColorStop(0, glowColor);
  grad.addColorStop(0.25, color);
  grad.addColorStop(1, 'rgba(10, 16, 26, 0.82)');
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.moveTo(x, y + h);
  ctx.lineTo(x, fluidY);
  const segs = 18;
  for (let i = 0; i <= segs; i++) {
    const px = x + (w * i) / segs;
    const py = fluidY + Math.sin(phase * 3.1 + i * 0.65) * 1.7;
    ctx.lineTo(px, py);
  }
  ctx.lineTo(x + w, y + h);
  ctx.closePath();
  ctx.fill();

  // Bright meniscus line
  ctx.strokeStyle = glowColor;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i <= segs; i++) {
    const px = x + (w * i) / segs;
    const py = fluidY + Math.sin(phase * 3.1 + i * 0.65) * 1.7;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();

  // Specular Perspex reflection streak
  ctx.fillStyle = 'rgba(255, 255, 255, 0.06)';
  ctx.fillRect(x + 5, y + 4, 8, h - 8);

  // Buoyant wooden/brass float
  if (showFloat) {
    const fw = Math.min(34, w * 0.42);
    const fx = x + w * 0.5 - fw * 0.5;
    const fy = fluidY - 5;
    roundRectPath(ctx, fx, fy, fw, 10, 3);
    ctx.fillStyle = '#d4a853';
    ctx.fill();
    ctx.strokeStyle = '#fff1c9';
    ctx.lineWidth = 1;
    ctx.stroke();
  }
  ctx.restore();

  // Brass-rimmed Perspex border
  roundRectPath(ctx, x, y, w, h, 7);
  ctx.strokeStyle = 'rgba(230, 190, 108, 0.48)';
  ctx.lineWidth = 1.6;
  ctx.stroke();

  // Labels
  ctx.fillStyle = '#f3ede0';
  ctx.font = '600 11px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.fillText(label, x + w * 0.5, y - 6);
  if (sublabel) {
    ctx.fillStyle = '#d7d2c6';
    ctx.font = '600 11px ui-monospace, Menlo, monospace';
    ctx.fillText(sublabel, x + w * 0.5, y + h - 8);
  }

  return { fluidY, cx: x + w * 0.5 };
}

function drawFlowPipe(ctx, points, { flow = 10, maxFlow = 35, color = '#f2546d', phase = 0, label = '', labelPos = 0.5 }) {
  const norm = Math.max(0.06, Math.min(1.0, Math.abs(flow) / maxFlow));
  const width = 4.0 + norm * 7.5;

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Outer Perspex tube
  ctx.beginPath();
  points.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
  ctx.strokeStyle = 'rgba(230, 190, 108, 0.25)';
  ctx.lineWidth = width + 3.2;
  ctx.stroke();

  // Inner dyed water stream
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.30 + 0.50 * norm;
  ctx.lineWidth = width;
  ctx.stroke();

  // Animated luminous flow beads proportional to volumetric flow rate!
  ctx.globalAlpha = 0.92;
  let totalLen = 0;
  const segLens = [];
  for (let i = 0; i < points.length - 1; i++) {
    const dx = points[i + 1][0] - points[i][0];
    const dy = points[i + 1][1] - points[i][1];
    const d = Math.hypot(dx, dy);
    segLens.push(d);
    totalLen += d;
  }

  const spacing = 22;
  const speed = 22 + norm * 72;
  const dir = flow >= 0 ? 1 : -1;
  const offset = ((phase * speed * dir) % spacing + spacing) % spacing;

  ctx.fillStyle = '#ffffff';
  for (let dist = offset; dist < totalLen; dist += spacing) {
    let rem = dist;
    for (let i = 0; i < segLens.length; i++) {
      if (rem <= segLens[i]) {
        const u = rem / Math.max(1e-6, segLens[i]);
        const bx = points[i][0] + u * (points[i + 1][0] - points[i][0]);
        const by = points[i][1] + u * (points[i + 1][1] - points[i][1]);
        ctx.beginPath();
        ctx.arc(bx, by, 1.8 + norm * 1.4, 0, Math.PI * 2);
        ctx.fill();
        break;
      }
      rem -= segLens[i];
    }
  }

  // Optional label pill at labelPos
  if (label) {
    let rem = totalLen * labelPos;
    let lx = points[0][0], ly = points[0][1];
    for (let i = 0; i < segLens.length; i++) {
      if (rem <= segLens[i]) {
        const u = rem / Math.max(1e-6, segLens[i]);
        lx = points[i][0] + u * (points[i + 1][0] - points[i][0]);
        ly = points[i][1] + u * (points[i + 1][1] - points[i][1]);
        break;
      }
      rem -= segLens[i];
    }
    ctx.font = '600 10px ui-monospace, Menlo, monospace';
    const tw = ctx.measureText(label).width + 10;
    roundRectPath(ctx, lx - tw * 0.5, ly - 9, tw, 17, 4);
    ctx.fillStyle = 'rgba(8, 11, 17, 0.90)';
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = '#f4f0e6';
    ctx.textAlign = 'center';
    ctx.fillText(label, lx, ly + 3);
  }
  ctx.restore();
}

// ============================================================================
// APPLICATION STATE
// ============================================================================

let activeBench = 'bench1';
let bench3Sub = 'pid';
let animTime = 0;
let lastFrameTs = performance.now();
let isHidden = false;

// Bench I state
const cabinet = new MoniacCabinet(MONIAC_PRESETS.equilibrium);
let b1Paused = false;

// Bench II state
const b2 = {
  plate: 'sutro',     // 'sutro' | 'rect' | 'orifice'
  h: 0.35,            // m
  a: 0.05,            // m
  b: 0.04,            // m
  camFunc: 'liquidity', // 'liquidity' | 'progTax' | 'trap'
};

// Bench III Mode A state
const b3Pid = {
  fp: 1.5,
  fi: 1.2,
  fd: 0.7,
  lag: 0.50, // 1/beta in years (0.50 yr = 6 months)
  v: 0.25,
};
let cachedStabilityMap = null;
let cachedStabilityKey = '';

// Bench III Mode B state
const twin = new MeadeTwinMoniacs(MEADE_PRESETS.symmetric);

// ============================================================================
// BENCH I RENDERING & INTERACTION
// ============================================================================

const canvasB1 = document.getElementById('canvas-bench1');

function renderBench1() {
  const { ctx, w, h } = setupHiDPI(canvasB1);
  const f = cabinet.evaluateFlows();

  // Cabinet slate background + subtle blueprint grid
  ctx.fillStyle = '#090c13';
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(230, 190, 108, 0.045)';
  ctx.lineWidth = 1;
  for (let gx = 20; gx < w; gx += 28) {
    ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke();
  }
  for (let gy = 20; gy < h; gy += 28) {
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
  }

  // Outer brass cabinet bezel (left hydraulic cabinet: x=14..590)
  roundRectPath(ctx, 14, 14, 578, h - 28, 12);
  ctx.fillStyle = 'rgba(14, 19, 29, 0.72)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(230, 190, 108, 0.35)';
  ctx.lineWidth = 1.8;
  ctx.stroke();

  // Cabinet nameplate
  ctx.fillStyle = '#e6be6c';
  ctx.font = '700 10.5px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillText('LSE MARK II HYDRAULIC FRAME · PERSPEX STOCK-FLOW CIRCUIT', 28, 33);

  // ---- PIPES (drawn behind tanks) ----
  // 1. Main Lancaster Bomber Riser: M1 sump left -> Pump -> Top Income Distributor
  drawFlowPipe(ctx, [[84, 505], [48, 505], [48, 72], [176, 72]], {
    flow: f.Y, maxFlow: 130, color: '#f2546d', phase: animTime,
    label: `Y = ${f.Y.toFixed(1)}`, labelPos: 0.45,
  });

  // 2. Central Income Cascade downward: Top Distributor (176,72) -> C return -> Expenditure -> M1
  drawFlowPipe(ctx, [[176, 72], [176, 466]], {
    flow: f.C, maxFlow: 70, color: '#f2546d', phase: animTime,
    label: `C = ${f.C.toFixed(1)}`, labelPos: 0.57,
  });

  // 3. Tax Branch T -> Mgov Treasury Tank
  drawFlowPipe(ctx, [[176, 110], [295, 110]], {
    flow: f.T, maxFlow: 40, color: '#f4c057', phase: animTime,
    label: `T ${f.T.toFixed(1)}`, labelPos: 0.50,
  });
  // Govt Spending G: Mgov -> Expenditure channel
  drawFlowPipe(ctx, [[295, 152], [234, 152], [234, 466]], {
    flow: f.G, maxFlow: 40, color: '#f4c057', phase: animTime,
    label: `G ${f.G.toFixed(1)}`, labelPos: 0.22,
  });

  // 4. Savings Branch S -> M2 Surplus Balances Tank
  drawFlowPipe(ctx, [[176, 224], [295, 224]], {
    flow: f.S, maxFlow: 32, color: '#3ad6e8', phase: animTime,
    label: `S ${f.S.toFixed(1)}`, labelPos: 0.50,
  });
  // Treasury Bond Borrowing pipe connecting M2 <-> Mgov (routed cleanly right of M2 header)
  drawFlowPipe(ctx, [[391, 226], [408, 226], [408, 134], [391, 134]], {
    flow: f.Bgov, maxFlow: 15, color: '#e6be6c', phase: animTime,
    label: `B ${f.Bgov >= 0 ? '+' : ''}${f.Bgov.toFixed(1)}`, labelPos: 0.50,
  });
  // Investment Return I(r): M2 -> Expenditure channel -> M1
  drawFlowPipe(ctx, [[295, 286], [216, 286], [216, 466]], {
    flow: f.I, maxFlow: 32, color: '#3ad6e8', phase: animTime,
    label: `I ${f.I.toFixed(1)}`, labelPos: 0.30,
  });

  // 5. Imports Branch M -> M3 Foreign Sterling Tank
  drawFlowPipe(ctx, [[176, 360], [295, 360]], {
    flow: f.Mimp, maxFlow: 30, color: '#3be0a0', phase: animTime,
    label: `M ${f.Mimp.toFixed(1)}`, labelPos: 0.50,
  });
  // Exports Return X(e): M3 -> M1
  drawFlowPipe(ctx, [[295, 412], [254, 412], [254, 466]], {
    flow: f.X, maxFlow: 30, color: '#3be0a0', phase: animTime,
    label: `X ${f.X.toFixed(1)}`, labelPos: 0.34,
  });

  // ---- LANCASTER BOMBER PUMP (bottom-left) ----
  const pumpX = 48, pumpY = 305;
  ctx.save();
  ctx.beginPath();
  ctx.arc(pumpX, pumpY, 21, 0, Math.PI * 2);
  ctx.fillStyle = '#151b28';
  ctx.fill();
  ctx.strokeStyle = '#e6be6c';
  ctx.lineWidth = 2.2;
  ctx.stroke();
  const omega = animTime * (1.8 + f.Y * 0.04);
  for (let i = 0; i < 6; i++) {
    const ang = omega + (i * Math.PI) / 3;
    ctx.beginPath();
    ctx.moveTo(pumpX, pumpY);
    ctx.lineTo(pumpX + Math.cos(ang) * 15, pumpY + Math.sin(ang) * 15);
    ctx.strokeStyle = '#f2546d';
    ctx.lineWidth = 2.4;
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.arc(pumpX, pumpY, 4.5, 0, Math.PI * 2);
  ctx.fillStyle = '#e6be6c';
  ctx.fill();
  ctx.fillStyle = '#c5bca8';
  ctx.font = '600 9px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.fillText('LANCASTER', pumpX + 38, pumpY - 4);
  ctx.fillText('PUMP', pumpX + 38, pumpY + 8);
  ctx.restore();

  // ---- FOUR CONSERVED PERSPEX TANKS ----
  // Top Income Header Chamber
  roundRectPath(ctx, 134, 56, 84, 30, 6);
  ctx.fillStyle = 'rgba(242, 84, 109, 0.24)';
  ctx.fill();
  ctx.strokeStyle = '#f2546d';
  ctx.lineWidth = 1.4;
  ctx.stroke();
  ctx.fillStyle = '#ffe5ea';
  ctx.font = '700 10px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.fillText(`INCOME Y`, 176, 69);
  ctx.fillText(`£${(f.Y * 0.1).toFixed(2)}B/yr`, 176, 81);

  // Treasury Tank (Mgov)
  drawPerspexTank(ctx, {
    x: 295, y: 80, w: 96, h: 92,
    fillFrac: cabinet.Mgov / 30.0,
    color: 'rgba(244, 192, 87, 0.72)', glowColor: '#ffe08a',
    label: 'TREASURY (Mgov)', sublabel: `${cabinet.Mgov.toFixed(1)}`,
    phase: animTime + 0.7, showFloat: false,
  });

  // Surplus / Idle Balances Tank (M2) with buoyant float!
  const m2Tank = drawPerspexTank(ctx, {
    x: 295, y: 206, w: 96, h: 108,
    fillFrac: cabinet.M2 / 55.0,
    color: 'rgba(58, 214, 232, 0.70)', glowColor: '#8bf1ff',
    label: 'SURPLUS BALANCES (M2)', sublabel: `${cabinet.M2.toFixed(1)}`,
    phase: animTime + 1.9, showFloat: true,
  });

  // Foreign-Owned Sterling Tank (M3) with float/peg!
  const m3Tank = drawPerspexTank(ctx, {
    x: 295, y: 344, w: 96, h: 90,
    fillFrac: cabinet.M3 / 35.0,
    color: 'rgba(59, 224, 160, 0.68)', glowColor: '#8effd2',
    label: 'FOREIGN STERLING (M3)', sublabel: `${cabinet.M3.toFixed(1)}`,
    phase: animTime + 3.2, showFloat: true,
  });

  // Active Transactions Sump (M1) at bottom
  drawPerspexTank(ctx, {
    x: 84, y: 466, w: 308, h: 88,
    fillFrac: cabinet.M1 / 62.0,
    color: 'rgba(242, 84, 109, 0.74)', glowColor: '#ff8da1',
    label: '',
    sublabel: `M1 = ${cabinet.M1.toFixed(1)}  |  E = ${f.E.toFixed(1)} → Y = ${f.Y.toFixed(1)}`,
    phase: animTime, showFloat: false,
  });
  // Clean plaque inside top of M1 tank so return pipes never collide with title
  roundRectPath(ctx, 114, 473, 248, 17, 4);
  ctx.fillStyle = 'rgba(9, 12, 19, 0.86)';
  ctx.fill();
  ctx.fillStyle = '#ffe5ea';
  ctx.font = '700 10px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.fillText('ACTIVE BALANCES (M1) · SUTRO OUTLET', 238, 485);

  // ---- INLAID PERSPEX LIQUIDITY-PREFERENCE CAM PLATE r(M2) ----
  const camX = 420, camY = 194, camW = 156, camH = 128;
  roundRectPath(ctx, camX, camY, camW, camH, 8);
  ctx.fillStyle = 'rgba(24, 34, 48, 0.84)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(139, 241, 255, 0.48)';
  ctx.lineWidth = 1.4;
  ctx.stroke();

  // Pulley cord from M2 float to Cam Plate
  ctx.save();
  ctx.strokeStyle = '#e6be6c';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(m2Tank.cx, m2Tank.fluidY - 5);
  ctx.lineTo(m2Tank.cx, 190);
  ctx.lineTo(camX + 18, 190);
  ctx.stroke();
  ctx.setLineDash([]);
  // Brass pulley wheels
  for (const [px, py] of [[m2Tank.cx, 190], [camX + 18, 190]]) {
    ctx.beginPath(); ctx.arc(px, py, 4, 0, Math.PI * 2);
    ctx.fillStyle = '#e6be6c'; ctx.fill();
  }
  ctx.restore();

  const cam = CAM_REGIMES[cabinet.regime];
  ctx.fillStyle = '#8bf1ff';
  ctx.font = '700 9.5px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.fillText(`PERSPEX CAM: ${cam.shortLabel.toUpperCase()}`, camX + camW * 0.5, camY + 15);

  // Plot r(M2) curve inside cam plate (M2 horizontal 8..52, r vertical 0..12%)
  const px0 = camX + 22, py0 = camY + camH - 22, pw = camW - 34, ph = camH - 46;
  ctx.strokeStyle = 'rgba(255,255,255,0.16)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(px0, camY + 24); ctx.lineTo(px0, py0); ctx.lineTo(px0 + pw, py0);
  ctx.stroke();

  // Milled groove slot
  ctx.beginPath();
  for (let i = 0; i <= 50; i++) {
    const m2v = 8 + (44 * i) / 50;
    const rv = Math.min(12, Math.max(0, cam.rFn(m2v)));
    const cx = px0 + ((m2v - 8) / 44) * pw;
    const cy = py0 - (rv / 12) * ph;
    if (i === 0) ctx.moveTo(cx, cy);
    else ctx.lineTo(cx, cy);
  }
  ctx.strokeStyle = 'rgba(58, 214, 232, 0.25)';
  ctx.lineWidth = 6;
  ctx.stroke();
  ctx.strokeStyle = '#3ad6e8';
  ctx.lineWidth = 2;
  ctx.stroke();

  // Live brass follower pin on cam
  const pinM2 = Math.max(8, Math.min(52, cabinet.M2));
  const pinR = Math.min(12, Math.max(0, f.r));
  const pinX = px0 + ((pinM2 - 8) / 44) * pw;
  const pinY = py0 - (pinR / 12) * ph;
  ctx.beginPath(); ctx.arc(pinX, pinY, 5, 0, Math.PI * 2);
  ctx.fillStyle = '#e6be6c'; ctx.fill();
  ctx.strokeStyle = '#090c13'; ctx.lineWidth = 1.5; ctx.stroke();

  ctx.fillStyle = '#c9d4e4';
  ctx.font = '600 9px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.fillText(`M2=${cabinet.M2.toFixed(1)} → r=${f.r.toFixed(2)}%`, camX + camW * 0.5, camY + camH - 7);

  // ---- FX EXCHANGE RATE DIAL / BRETTON WOODS LOCK ----
  const fxX = 420, fxY = 344, fxW = 156, fxH = 90;
  roundRectPath(ctx, fxX, fxY, fxW, fxH, 8);
  ctx.fillStyle = 'rgba(16, 26, 24, 0.85)';
  ctx.fill();
  ctx.strokeStyle = cabinet.floating ? 'rgba(59, 224, 160, 0.48)' : 'rgba(244, 192, 87, 0.60)';
  ctx.lineWidth = 1.4;
  ctx.stroke();

  // Cord from M3 float to FX gauge
  ctx.strokeStyle = '#3be0a0';
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.moveTo(m3Tank.cx + 48, m3Tank.fluidY);
  ctx.lineTo(fxX, fxY + 45);
  ctx.stroke();

  ctx.fillStyle = cabinet.floating ? '#5eead4' : '#ffd166';
  ctx.font = '700 9.5px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.fillText(cabinet.floating ? 'FLOATING FX FLOAT' : 'BRETTON WOODS PEG', fxX + fxW * 0.5, fxY + 17);
  ctx.fillStyle = '#f5f2ea';
  ctx.font = '700 18px ui-monospace, Menlo, monospace';
  ctx.fillText(`e = ${f.e.toFixed(3)}`, fxX + fxW * 0.5, fxY + 46);
  ctx.fillStyle = f.tradeBalance >= -0.05 ? '#3be0a0' : '#f2546d';
  ctx.font = '600 10px ui-monospace, Menlo, monospace';
  ctx.fillText(`X − M = ${f.tradeBalance >= 0 ? '+' : ''}${f.tradeBalance.toFixed(2)}`, fxX + fxW * 0.5, fxY + 67);
  ctx.fillStyle = '#9aa3b2';
  ctx.font = '500 9px ui-monospace, Menlo, monospace';
  ctx.fillText(cabinet.floating ? 'Auto-clears trade' : 'Pegged at 1.000', fxX + fxW * 0.5, fxY + 81);

  // ---- RIGHT ROLLING INK-PEN CHART RECORDER ----
  const rcX = 606, rcY = 14, rcW = w - rcX - 14, rcH = h - 28;
  roundRectPath(ctx, rcX, rcY, rcW, rcH, 12);
  ctx.fillStyle = '#0e131b';
  ctx.fill();
  ctx.strokeStyle = 'rgba(230, 190, 108, 0.42)';
  ctx.lineWidth = 1.6;
  ctx.stroke();

  ctx.fillStyle = '#e6be6c';
  ctx.font = '700 10px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.fillText('INK-PEN STRIP RECORDER', rcX + rcW * 0.5, rcY + 20);

  // Three stacked chart strips: Income Y, Interest r, Trade Balance X-M
  const strips = [
    { key: 'Y', title: 'NATIONAL INCOME Y', min: 75, max: 135, color: '#f2546d', unit: '', top: 38, height: 158 },
    { key: 'r', title: 'INTEREST RATE r (%)', min: 0.5, max: 9.0, color: '#3ad6e8', unit: '%', top: 214, height: 156 },
    { key: 'TB', title: 'TRADE BALANCE (X−M)', min: -10, max: 10, color: '#3be0a0', unit: '', top: 388, height: 158 },
  ];

  const hist = cabinet.history;
  for (const s of strips) {
    const sx = rcX + 12, sy = rcY + s.top, sw = rcW - 24, sh = s.height;
    roundRectPath(ctx, sx, sy, sw, sh, 7);
    ctx.fillStyle = '#080b11';
    ctx.fill();
    ctx.strokeStyle = 'rgba(230, 190, 108, 0.16)';
    ctx.lineWidth = 1;
    ctx.stroke();

    // Horizontal gridlines
    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    for (let g = 1; g <= 3; g++) {
      const gy = sy + (sh * g) / 4;
      ctx.beginPath(); ctx.moveTo(sx, gy); ctx.lineTo(sx + sw, gy); ctx.stroke();
    }

    // Header
    ctx.fillStyle = s.color;
    ctx.font = '700 9.5px ui-monospace, Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(s.title, sx + 8, sy + 14);

    if (hist.length > 1) {
      ctx.beginPath();
      let lastX = sx + 6, lastY = sy + sh * 0.5;
      for (let i = 0; i < hist.length; i++) {
        const u = i / Math.max(1, hist.length - 1);
        const val = hist[i][s.key];
        const norm = (val - s.min) / (s.max - s.min);
        const cx = sx + 6 + u * (sw - 18);
        const cy = sy + sh - 12 - Math.max(0, Math.min(1, norm)) * (sh - 32);
        if (i === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
        lastX = cx; lastY = cy;
      }
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2;
      ctx.stroke();

      // Brass stylus pen tip
      ctx.beginPath();
      ctx.arc(lastX, lastY, 4, 0, Math.PI * 2);
      ctx.fillStyle = '#e6be6c';
      ctx.fill();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Live value tag
      const curVal = hist[hist.length - 1][s.key];
      ctx.fillStyle = '#f5f2ea';
      ctx.textAlign = 'right';
      ctx.fillText(`${curVal.toFixed(2)}${s.unit}`, sx + sw - 7, sy + 14);
    }
  }

  // Update DOM telemetry
  document.getElementById('b1-time-label').textContent = `t = ${cabinet.t.toFixed(1)} yr`;
  document.getElementById('m1-Y').textContent = `£${(f.Y * 0.1).toFixed(2)}B`;
  document.getElementById('m1-M1').textContent = `M1: ${cabinet.M1.toFixed(1)}`;
  document.getElementById('m1-r').textContent = `${f.r.toFixed(2)}%`;
  document.getElementById('m1-M2').textContent = `M2: ${cabinet.M2.toFixed(1)}`;
  document.getElementById('m1-e').textContent = f.e.toFixed(3);
  document.getElementById('m1-M3').textContent = `M3: ${cabinet.M3.toFixed(1)}`;
  document.getElementById('m1-I').textContent = f.I.toFixed(2);
  document.getElementById('m1-S').textContent = `Savings S: ${f.S.toFixed(1)}`;
  document.getElementById('m1-fisc').textContent = `${f.fiscalBalance >= 0 ? '+' : ''}${f.fiscalBalance.toFixed(2)}`;
  document.getElementById('m1-Mgov').textContent = `Treasury: ${cabinet.Mgov.toFixed(1)}`;
  document.getElementById('m1-tb').textContent = `${f.tradeBalance >= 0 ? '+' : ''}${f.tradeBalance.toFixed(2)}`;
  document.getElementById('m1-mult').textContent = `Mult k: ${cabinet.theoreticalMultiplier().toFixed(2)}×`;
  document.getElementById('b1-conservation-badge').textContent =
    `ΣM = ${f.totalWater.toFixed(2)} · |ΔM| = ${Math.abs(f.waterDrift).toExponential(1)}`;
}

// ============================================================================
// BENCH II RENDERING — SUTRO ABEL-INTEGRAL WEIR & PERSPEX CAM FOLLOWER
// ============================================================================

const canvasB2 = document.getElementById('canvas-bench2');

function evalBench2Cam(uNorm, camFunc) {
  // uNorm in [0, 1] maps to vertical float travel
  if (camFunc === 'liquidity') {
    const m2 = 10 + uNorm * 40;
    const r = 1.2 + 12.5 * Math.exp(-m2 / 20.0);
    return { yVal: r, yNorm: r / 12.0, label: `r = ${r.toFixed(2)}%` };
  }
  if (camFunc === 'trap') {
    const m2 = 10 + uNorm * 40;
    const r = 1.5 + 18.0 * Math.exp(-Math.max(0, m2 - 4.0) / 2.5);
    return { yVal: r, yNorm: Math.min(1, r / 12.0), label: `r = ${r.toFixed(2)}%` };
  }
  // Progressive UK post-war tax schedule T(Y)
  const Y = 60 + uNorm * 80;
  const T = 0.14 * Y + 0.0014 * Math.max(0, Y - 75) ** 2;
  return { yVal: T, yNorm: Math.min(1, T / 42.0), label: `T = ${T.toFixed(1)}` };
}

function renderBench2() {
  const { ctx, w, h } = setupHiDPI(canvasB2);
  ctx.fillStyle = '#090c13';
  ctx.fillRect(0, 0, w, h);

  const head = b2.h;
  const a = b2.a;
  const b = b2.b;
  const hMax = 0.60;

  // Compute live Torricelli discharges
  const qSutroNum = sutroDischargeNumeric(head, a, b);
  const qSutroExact = sutroDischargeExact(head, a, b);
  const abelErr = Math.abs(qSutroNum - qSutroExact);
  const qActive =
    b2.plate === 'sutro' ? qSutroNum
      : b2.plate === 'rect' ? rectWeirDischarge(head, 0.325, a, b)
        : orificeDischarge(head, 0.325, a, b);
  const linStats = evaluateWeirLinearity(b2.plate, a, b, hMax, 44);

  // ---- LEFT PANEL: LIVE PERSPEX WEIR TANK + TORRICELLI VELOCITY PROFILE ----
  roundRectPath(ctx, 14, 14, 336, h - 28, 12);
  ctx.fillStyle = 'rgba(14, 19, 29, 0.78)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(230, 190, 108, 0.35)';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = '#e6be6c';
  ctx.font = '700 10.5px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillText('PERSPEX WEIR CROSS-SECTION & JET', 28, 34);

  const tx = 44, ty = 62, tw = 160, th = 370;
  const headFrac = head / hMax;
  const fluidTopY = ty + th - headFrac * th;

  // Water tank interior
  drawPerspexTank(ctx, {
    x: tx, y: ty, w: tw, h: th,
    fillFrac: headFrac,
    color: 'rgba(58, 214, 232, 0.66)', glowColor: '#8bf1ff',
    label: `HEAD h = ${head.toFixed(3)} m`, sublabel: '',
    phase: animTime, showFloat: false,
  });

  // Draw the carved brass orifice plate on the front face of the tank!
  const plateCx = tx + tw * 0.5;
  const pxScaleW = 1400; // visual pixels per meter width
  ctx.save();
  ctx.fillStyle = 'rgba(10, 13, 20, 0.88)';
  ctx.strokeStyle = '#e6be6c';
  ctx.lineWidth = 2;

  if (b2.plate === 'sutro') {
    ctx.beginPath();
    const steps = 64;
    for (let i = 0; i <= steps; i++) {
      const z = (hMax * i) / steps;
      const wz = sutroWidth(z, a, b) * pxScaleW * 0.5;
      const py = ty + th - (z / hMax) * th;
      if (i === 0) ctx.moveTo(plateCx - wz, py);
      else ctx.lineTo(plateCx - wz, py);
    }
    for (let i = steps; i >= 0; i--) {
      const z = (hMax * i) / steps;
      const wz = sutroWidth(z, a, b) * pxScaleW * 0.5;
      const py = ty + th - (z / hMax) * th;
      ctx.lineTo(plateCx + wz, py);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  } else if (b2.plate === 'rect') {
    const rw = b * pxScaleW * 0.48;
    ctx.fillRect(plateCx - rw * 0.5, ty + 6, rw, th - 6);
    ctx.strokeRect(plateCx - rw * 0.5, ty + 6, rw, th - 6);
  } else {
    const rad = Math.max(10, b * pxScaleW * 0.36);
    ctx.beginPath();
    ctx.arc(plateCx, ty + th - rad - 6, rad, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();

  // Animated Torricelli water jet streaming to the right from submerged orifice!
  const jetX0 = tx + tw + 2;
  const basinY = ty + th + 32;
  const numStreams = b2.plate === 'orifice' ? 4 : 9;
  for (let i = 0; i < numStreams; i++) {
    const frac = b2.plate === 'orifice' ? (0.04 + i * 0.025) : ((i + 0.5) / numStreams) * headFrac;
    const z = frac * hMax;
    if (z >= head) continue;
    const depth = head - z;
    const vz = Math.sqrt(2 * GRAVITY * depth);
    const startY = ty + th - frac * th;
    const reach = Math.min(126, 26 + vz * 30);

    ctx.beginPath();
    ctx.moveTo(jetX0, startY);
    ctx.quadraticCurveTo(jetX0 + reach * 0.72, startY, jetX0 + reach, basinY);
    ctx.strokeStyle = b2.plate === 'sutro' ? 'rgba(59, 224, 160, 0.55)' : 'rgba(58, 214, 232, 0.52)';
    ctx.lineWidth = b2.plate === 'sutro' ? 1.5 + (sutroWidth(z, a, b) / b) * 3.0 : 2.6;
    ctx.stroke();

    // Flowing droplet along parabola
    const u = ((animTime * (0.9 + vz * 0.25) + i * 0.17) % 1);
    const bx = (1 - u) * (1 - u) * jetX0 + 2 * (1 - u) * u * (jetX0 + reach * 0.72) + u * u * (jetX0 + reach);
    const by = (1 - u) * (1 - u) * startY + 2 * (1 - u) * u * startY + u * u * basinY;
    ctx.beginPath(); ctx.arc(bx, by, 2.3, 0, Math.PI * 2);
    ctx.fillStyle = '#e6fcff'; ctx.fill();
  }

  // Catchment basin below jets
  roundRectPath(ctx, tx, basinY - 4, 294, 48, 8);
  ctx.fillStyle = 'rgba(58, 214, 232, 0.14)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(230, 190, 108, 0.35)';
  ctx.lineWidth = 1.3;
  ctx.stroke();
  ctx.fillStyle = '#d8f6ff';
  ctx.font = '600 10.5px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.fillText(`CATCHMENT FLOW Q = ${(qActive * 1000).toFixed(2)} L/s`, tx + 147, basinY + 17);
  ctx.fillStyle = '#e6be6c';
  ctx.font = '600 9.5px ui-monospace, Menlo, monospace';
  ctx.fillText(`Sutro Linear Datum z₀ = a/3 = ${(a / 3).toFixed(3)} m`, tx + 147, basinY + 33);

  // ---- TOP-RIGHT PANEL: Q(h) DISCHARGE CURVES ----
  const gx = 366, gy = 14, gw = w - gx - 14, gh = 262;
  roundRectPath(ctx, gx, gy, gw, gh, 12);
  ctx.fillStyle = 'rgba(14, 19, 29, 0.80)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(230, 190, 108, 0.35)';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = '#e6be6c';
  ctx.font = '700 10.5px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillText('DISCHARGE CURVE Q(h) · ABEL LINEARIZATION', gx + 14, gy + 22);

  const px = gx + 48, py = gy + 38, pw = gw - 68, ph = gh - 74;
  ctx.strokeStyle = 'rgba(255,255,255,0.16)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(px, py); ctx.lineTo(px, py + ph); ctx.lineTo(px + pw, py + ph);
  ctx.stroke();

  const qMax = Math.max(sutroDischargeExact(hMax, a, b), rectWeirDischarge(hMax, 0.325, a, b)) * 1.08;
  const mapX = (hv) => px + (hv / hMax) * pw;
  const mapY = (qv) => py + ph - (qv / qMax) * ph;

  // Draw all 3 curves for direct visual comparison
  const curves = [
    { id: 'orifice', label: 'Orifice √h', color: '#f2546d', fn: (hv) => orificeDischarge(hv, 0.325, a, b) },
    { id: 'rect', label: 'Rect h^(3/2)', color: '#f4c057', fn: (hv) => rectWeirDischarge(hv, 0.325, a, b) },
    { id: 'sutro', label: 'Sutro (Linear!)', color: '#3be0a0', fn: (hv) => sutroDischargeNumeric(hv, a, b, 0.62, 120) },
  ];

  for (const c of curves) {
    const isSel = c.id === b2.plate;
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i <= 60; i++) {
      const hv = (hMax * i) / 60;
      const cx = mapX(hv), cy = mapY(c.fn(hv));
      if (i === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    }
    ctx.strokeStyle = c.color;
    ctx.lineWidth = isSel ? 3.0 : 1.5;
    if (!isSel) ctx.setLineDash([5, 4]);
    ctx.globalAlpha = isSel ? 1.0 : 0.62;
    ctx.stroke();
    ctx.restore();
  }

  // Active head vertical cursor & glowing dot
  const hx = mapX(head), hy = mapY(qActive);
  ctx.save();
  ctx.strokeStyle = 'rgba(230, 190, 108, 0.45)';
  ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(hx, py); ctx.lineTo(hx, py + ph); ctx.stroke();
  ctx.restore();
  ctx.beginPath(); ctx.arc(hx, hy, 5.5, 0, Math.PI * 2);
  ctx.fillStyle = '#e6be6c'; ctx.fill();
  ctx.strokeStyle = '#090c13'; ctx.lineWidth = 1.5; ctx.stroke();

  // Legend & axis labels
  ctx.font = '600 9.5px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillStyle = '#3be0a0'; ctx.fillText('— Sutro (exact linear h ≥ a)', px + 8, py + 14);
  ctx.fillStyle = '#f4c057'; ctx.fillText('-- Rect (h^3/2 convex)', px + 8, py + 28);
  ctx.fillStyle = '#f2546d'; ctx.fillText('-- Orifice (√h concave)', px + 8, py + 42);
  ctx.fillStyle = '#9aa3b2';
  ctx.textAlign = 'center';
  ctx.fillText('Water Head h (m)', px + pw * 0.5, py + ph + 24);

  // ---- BOTTOM-RIGHT PANEL: MILLED PERSPEX CAM-PLATE FOLLOWER ----
  const cy0 = 290, ch = h - cy0 - 14;
  roundRectPath(ctx, gx, cy0, gw, ch, 12);
  ctx.fillStyle = 'rgba(14, 19, 29, 0.80)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(139, 241, 255, 0.35)';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = '#8bf1ff';
  ctx.font = '700 10.5px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillText('MILLED PERSPEX FUNCTION CAM & ±2% TOLERANCE BAND', gx + 14, cy0 + 22);

  const cx = gx + 48, ctop = cy0 + 40, cw = gw - 120, cph = ch - 68;
  // Acrylic sheet frame
  roundRectPath(ctx, cx, ctop, cw, cph, 6);
  ctx.fillStyle = 'rgba(42, 62, 84, 0.22)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(139, 241, 255, 0.32)';
  ctx.lineWidth = 1.2;
  ctx.stroke();

  // ±2% Perspex machining band
  ctx.beginPath();
  for (let i = 0; i <= 60; i++) {
    const u = i / 60;
    const ev = evalBench2Cam(u, b2.camFunc);
    const pxp = cx + u * cw;
    const pyp = ctop + cph - Math.min(1, ev.yNorm * 1.02 + 0.015) * cph;
    if (i === 0) ctx.moveTo(pxp, pyp);
    else ctx.lineTo(pxp, pyp);
  }
  for (let i = 60; i >= 0; i--) {
    const u = i / 60;
    const ev = evalBench2Cam(u, b2.camFunc);
    const pxp = cx + u * cw;
    const pyp = ctop + cph - Math.max(0, ev.yNorm * 0.98 - 0.015) * cph;
    ctx.lineTo(pxp, pyp);
  }
  ctx.closePath();
  ctx.fillStyle = 'rgba(230, 190, 108, 0.14)';
  ctx.fill();

  // Milled cam slot curve
  ctx.beginPath();
  for (let i = 0; i <= 60; i++) {
    const u = i / 60;
    const ev = evalBench2Cam(u, b2.camFunc);
    const pxp = cx + u * cw;
    const pyp = ctop + cph - ev.yNorm * cph;
    if (i === 0) ctx.moveTo(pxp, pyp);
    else ctx.lineTo(pxp, pyp);
  }
  ctx.strokeStyle = '#3ad6e8';
  ctx.lineWidth = 2.6;
  ctx.stroke();

  // Follower pin driven by tank head h!
  const uHead = (head - 0.06) / (hMax - 0.06);
  const activeCam = evalBench2Cam(uHead, b2.camFunc);
  const fpx = cx + uHead * cw;
  const fpy = ctop + cph - activeCam.yNorm * cph;

  // Horizontal brass rod pushing right-side sluice gate
  ctx.strokeStyle = '#e6be6c';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(fpx, fpy);
  ctx.lineTo(cx + cw + 42, fpy);
  ctx.stroke();

  // Sluice gate block on right
  roundRectPath(ctx, cx + cw + 24, fpy - 12, 34, 24, 4);
  ctx.fillStyle = 'rgba(242, 84, 109, 0.24)';
  ctx.fill();
  ctx.strokeStyle = '#f2546d';
  ctx.lineWidth = 1.6;
  ctx.stroke();
  ctx.fillStyle = '#ffe5ea';
  ctx.font = '700 9px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.fillText('SLUICE', cx + cw + 41, fpy + 3);

  // Follower pin dot
  ctx.beginPath(); ctx.arc(fpx, fpy, 5.5, 0, Math.PI * 2);
  ctx.fillStyle = '#e6be6c'; ctx.fill();
  ctx.strokeStyle = '#090c13'; ctx.lineWidth = 1.5; ctx.stroke();

  ctx.fillStyle = '#9aa3b2';
  ctx.font = '600 9.5px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.fillText(`Float Input (h) → Brass Pin → ${activeCam.label}`, cx + cw * 0.5, cy0 + ch - 10);

  // Update Bench II DOM metrics
  document.getElementById('m2-Q').textContent = `${(qActive * 1000).toFixed(2)} L/s`;
  document.getElementById('m2-vtop').textContent = `v_max = ${Math.sqrt(2 * GRAVITY * head).toFixed(2)} m/s`;
  document.getElementById('m2-r2').textContent = linStats.r2.toFixed(6);
  document.getElementById('m2-err').textContent = `Max dev: ${linStats.maxRelErrPct.toFixed(2)}%`;
  document.getElementById('m2-abel').textContent = abelErr.toExponential(2);
  document.getElementById('m2-camout').textContent = activeCam.label;
  document.getElementById('b2-abel-badge').textContent = `Abel |Q_num − Q_exact| = ${abelErr.toExponential(1)}`;
}

// ============================================================================
// BENCH III MODE A — PHILLIPS (1954) PID STABILISATION & ROUTH-HURWITZ MAP
// ============================================================================

const canvasB3Pid = document.getElementById('canvas-bench3-pid');

function getStabilityMap(fd, beta, v) {
  const key = `${fd.toFixed(2)}|${beta.toFixed(2)}|${v.toFixed(2)}`;
  if (cachedStabilityKey === key && cachedStabilityMap) return cachedStabilityMap;
  const cols = 72, rows = 56;
  const grid = new Uint8Array(cols * rows);
  for (let r = 0; r < rows; r++) {
    const fi = 3.5 * (1 - r / (rows - 1));
    for (let c = 0; c < cols; c++) {
      const fp = 4.5 * (c / (cols - 1));
      const rh = phillipsRouthHurwitz({ fp, fi, fd, beta, v });
      grid[r * cols + c] = rh.stable ? 1 : 0;
    }
  }
  cachedStabilityKey = key;
  cachedStabilityMap = { cols, rows, grid };
  return cachedStabilityMap;
}

function renderBench3PID() {
  const { ctx, w, h } = setupHiDPI(canvasB3Pid);
  ctx.fillStyle = '#090c13';
  ctx.fillRect(0, 0, w, h);

  const beta = 1.0 / b3Pid.lag;
  const params = { fp: b3Pid.fp, fi: b3Pid.fi, fd: b3Pid.fd, beta, v: b3Pid.v };
  const res = simulatePhillipsPID(params, 18.0, 0.01);
  const baseUnc = simulatePhillipsPID({ fp: 0, fi: 0, fd: 0, beta, v: b3Pid.v }, 18.0, 0.02);
  const basePid = simulatePhillipsPID({ fp: 1.5, fi: 1.2, fd: 0.7, beta, v: b3Pid.v }, 18.0, 0.02);

  // ---- TOP PANEL: TIME-SERIES Y(t) & G_pol(t) ----
  const tx = 14, ty = 14, tw = w - 28, th = 258;
  roundRectPath(ctx, tx, ty, tw, th, 12);
  ctx.fillStyle = 'rgba(14, 19, 29, 0.80)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(230, 190, 108, 0.35)';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = '#e6be6c';
  ctx.font = '700 10.5px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillText('NATIONAL INCOME DEVIATION Y(t) AFTER PERMANENT −1.0 DEMAND SHOCK', tx + 14, ty + 22);

  const px = tx + 52, py = ty + 36, pw = tw - 72, ph = th - 66;
  const yMin = -5.5, yMax = 2.8;
  const mapX = (t) => px + (t / 18.0) * pw;
  const mapY = (y) => py + ph - ((Math.max(yMin, Math.min(yMax, y)) - yMin) / (yMax - yMin)) * ph;

  // Grid & target Y=0 line
  ctx.strokeStyle = 'rgba(255,255,255,0.07)';
  ctx.lineWidth = 1;
  for (const yv of [-5, -4, -3, -2, -1, 0, 1, 2]) {
    const gy = mapY(yv);
    ctx.beginPath(); ctx.moveTo(px, gy); ctx.lineTo(px + pw, gy); ctx.stroke();
    ctx.fillStyle = '#8b97ab';
    ctx.font = '600 9px ui-monospace, Menlo, monospace';
    ctx.textAlign = 'right';
    ctx.fillText(yv.toFixed(0), px - 8, gy + 3);
  }
  // Highlight Target Y = 0
  ctx.strokeStyle = 'rgba(230, 190, 108, 0.45)';
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(px, mapY(0)); ctx.lineTo(px + pw, mapY(0)); ctx.stroke();
  ctx.setLineDash([]);

  // Ghost baselines
  const drawSeries = (ser, key, color, lw, dashed = false, alpha = 1.0) => {
    ctx.save();
    ctx.beginPath();
    ser.forEach((pt, i) => {
      const cx = mapX(pt.t), cy = mapY(pt[key]);
      if (i === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.globalAlpha = alpha;
    if (dashed) ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.restore();
  };

  drawSeries(baseUnc.series, 'Y', '#9aa3b2', 1.4, true, 0.45);
  drawSeries(basePid.series, 'Y', '#3be0a0', 1.4, true, 0.40);
  drawSeries(res.series, 'Gpol', '#f4c057', 1.5, true, 0.65);
  drawSeries(res.series, 'Y', res.routh.stable ? '#3ad6e8' : '#f2546d', 2.8, false, 1.0);

  // Legend
  ctx.font = '600 9.5px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'right';
  ctx.fillStyle = res.routh.stable ? '#3ad6e8' : '#f2546d';
  ctx.fillText('— Active Y(t)', px + pw, py + 12);
  ctx.fillStyle = '#f4c057';
  ctx.fillText('-- Policy G_pol(t)', px + pw - 108, py + 12);
  ctx.fillStyle = '#9aa3b2';
  ctx.fillText('-- Uncontrolled (-4.0)', px + pw - 244, py + 12);
  ctx.textAlign = 'center';
  ctx.fillText('Time t (years)', px + pw * 0.5, py + ph + 20);

  // ---- BOTTOM-LEFT: PHASE-PLANE PORTRAIT (Y, dY/dt) ----
  const lx = 14, ly = 286, lw = 402, lh = h - ly - 14;
  roundRectPath(ctx, lx, ly, lw, lh, 12);
  ctx.fillStyle = 'rgba(14, 19, 29, 0.80)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(230, 190, 108, 0.35)';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = '#e6be6c';
  ctx.font = '700 10.5px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillText('PHASE-PLANE PORTRAIT (Y vs dY/dt)', lx + 14, ly + 22);

  const ppx = lx + 44, ppy = ly + 36, ppw = lw - 62, pph = lh - 64;
  const xSpan = 6.0, dySpan = 6.0;
  const mapPX = (y) => ppx + ((Math.max(-xSpan, Math.min(xSpan, y)) + xSpan) / (2 * xSpan)) * ppw;
  const mapPY = (dy) => ppy + pph - ((Math.max(-dySpan, Math.min(dySpan, dy)) + dySpan) / (2 * dySpan)) * pph;

  // Axes
  ctx.strokeStyle = 'rgba(255,255,255,0.16)';
  ctx.beginPath();
  ctx.moveTo(mapPX(0), ppy); ctx.lineTo(mapPX(0), ppy + pph);
  ctx.moveTo(ppx, mapPY(0)); ctx.lineTo(ppx + ppw, mapPY(0));
  ctx.stroke();

  // Trajectory spiral
  ctx.beginPath();
  res.series.forEach((pt, i) => {
    const cx = mapPX(pt.Y), cy = mapPY(pt.dY);
    if (i === 0) ctx.moveTo(cx, cy);
    else ctx.lineTo(cx, cy);
  });
  ctx.strokeStyle = res.routh.stable ? '#3ad6e8' : '#f2546d';
  ctx.lineWidth = 2.2;
  ctx.stroke();

  // Target origin (0, 0)
  ctx.beginPath(); ctx.arc(mapPX(0), mapPY(0), 5, 0, Math.PI * 2);
  ctx.fillStyle = '#3be0a0'; ctx.fill();
  ctx.fillStyle = '#9aa3b2';
  ctx.font = '600 9px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.fillText('Target (0, 0)', mapPX(0) + 38, mapPY(0) - 8);
  ctx.fillText('Income Gap Y', ppx + ppw * 0.5, ppy + pph + 18);

  // ---- BOTTOM-RIGHT: 2D ROUTH-HURWITZ STABILITY MAP (f_p vs f_i) ----
  const rx = 430, ry = 286, rw = w - rx - 14, rh = lh;
  roundRectPath(ctx, rx, ry, rw, rh, 12);
  ctx.fillStyle = 'rgba(14, 19, 29, 0.80)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(230, 190, 108, 0.35)';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = '#e6be6c';
  ctx.font = '700 10.5px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillText(`ROUTH–HURWITZ MAP (f_p vs f_i · f_d=${b3Pid.fd.toFixed(2)})`, rx + 14, ry + 22);

  const mx = rx + 42, my = ry + 36, mw = rw - 58, mh = rh - 64;
  const smap = getStabilityMap(b3Pid.fd, beta, b3Pid.v);
  const cwCell = mw / smap.cols;
  const chCell = mh / smap.rows;
  for (let r = 0; r < smap.rows; r++) {
    for (let c = 0; c < smap.cols; c++) {
      const ok = smap.grid[r * smap.cols + c] === 1;
      ctx.fillStyle = ok ? 'rgba(59, 224, 160, 0.28)' : 'rgba(242, 84, 109, 0.26)';
      ctx.fillRect(mx + c * cwCell, my + r * chCell, cwCell + 0.5, chCell + 0.5);
    }
  }
  ctx.strokeStyle = 'rgba(255,255,255,0.22)';
  ctx.strokeRect(mx, my, mw, mh);

  // Crosshair for current (fp, fi)
  const ux = mx + (b3Pid.fp / 4.5) * mw;
  const uy = my + (1 - b3Pid.fi / 3.5) * mh;
  ctx.strokeStyle = '#e6be6c';
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(ux - 9, uy); ctx.lineTo(ux + 9, uy);
  ctx.moveTo(ux, uy - 9); ctx.lineTo(ux, uy + 9);
  ctx.stroke();
  ctx.beginPath(); ctx.arc(ux, uy, 4.5, 0, Math.PI * 2);
  ctx.fillStyle = '#e6be6c'; ctx.fill();

  ctx.font = '600 9px ui-monospace, Menlo, monospace';
  ctx.fillStyle = '#8effd2'; ctx.textAlign = 'right';
  ctx.fillText('STABLE ZONE', mx + mw - 8, my + mh - 8);
  ctx.fillStyle = '#ff9cb0'; ctx.textAlign = 'left';
  ctx.fillText('UNSTABLE', mx + 6, my + 14);
  ctx.fillStyle = '#9aa3b2'; ctx.textAlign = 'center';
  ctx.fillText('Proportional f_p (0 → 4.5)', mx + mw * 0.5, my + mh + 18);

  // Update Bench III Mode A DOM telemetry
  const badge = document.getElementById('b3-routh-badge');
  badge.textContent = res.routh.stable ? 'ROUTH–HURWITZ: STABLE' : 'ROUTH–HURWITZ: UNSTABLE!';
  badge.className = res.routh.stable ? 'canvas-badge' : 'canvas-badge warn';

  document.getElementById('m3-yend').textContent = res.exploded ? 'DIVERGED' : res.finalY.toFixed(3);
  document.getElementById('m3-yend').className = res.routh.stable ? 'metric-value emerald' : 'metric-value crimson';
  document.getElementById('m3-ymin').textContent = res.exploded ? '< -50' : res.minY.toFixed(2);
  document.getElementById('m3-over').textContent = res.exploded ? '> +50' : `+${res.overshoot.toFixed(3)}`;
  document.getElementById('m3-margin').textContent = `${res.routh.margin >= 0 ? '+' : ''}${res.routh.margin.toFixed(2)}`;
}

// ============================================================================
// BENCH III MODE B — MEADE'S COUPLED TWIN MONIACS (UK <-> USA)
// ============================================================================

const canvasB3Meade = document.getElementById('canvas-bench3-meade');

function renderBench3Meade() {
  const { ctx, w, h } = setupHiDPI(canvasB3Meade);
  const f = twin.evaluate();

  ctx.fillStyle = '#090c13';
  ctx.fillRect(0, 0, w, h);

  // ---- TWO COUPLED MONIAC CABINETS + CENTRAL FX TANK ----
  // Left UK Cabinet (18..298)
  roundRectPath(ctx, 18, 16, 276, 344, 12);
  ctx.fillStyle = 'rgba(22, 16, 24, 0.78)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(242, 84, 109, 0.45)';
  ctx.lineWidth = 1.6;
  ctx.stroke();
  ctx.fillStyle = '#ff8da1';
  ctx.font = '700 11px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.fillText('MACHINE A · UNITED KINGDOM (£)', 156, 36);

  // Right USA Cabinet (546..822)
  roundRectPath(ctx, 546, 16, 276, 344, 12);
  ctx.fillStyle = 'rgba(14, 21, 34, 0.78)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(92, 158, 255, 0.48)';
  ctx.lineWidth = 1.6;
  ctx.stroke();
  ctx.fillStyle = '#8cc0ff';
  ctx.fillText('MACHINE B · UNITED STATES ($)', 684, 36);

  // Connecting Rubber Hoses across the Atlantic!
  // Upper Hose: UK Imports M_uk flowing UK -> USA
  drawFlowPipe(ctx, [[274, 126], [358, 102], [482, 102], [566, 126]], {
    flow: f.M_uk, maxFlow: 26, color: '#f2546d', phase: animTime,
    label: `UK Imports → US (${f.M_uk.toFixed(1)})`, labelPos: 0.50,
  });
  // Lower Hose: US Imports M_us flowing USA -> UK
  drawFlowPipe(ctx, [[566, 264], [482, 288], [358, 288], [274, 264]], {
    flow: f.M_us, maxFlow: 26, color: '#5c9eff', phase: animTime,
    label: `US Imports → UK (${f.M_us.toFixed(1)})`, labelPos: 0.50,
  });

  // UK Tanks
  drawPerspexTank(ctx, {
    x: 42, y: 74, w: 104, h: 120,
    fillFrac: twin.M2_uk / 50.0,
    color: 'rgba(244, 192, 87, 0.68)', glowColor: '#ffe08a',
    label: 'UK SURPLUS M2', sublabel: `r = ${f.r_uk.toFixed(2)}%`,
    phase: animTime + 0.5, showFloat: true,
  });
  drawPerspexTank(ctx, {
    x: 164, y: 74, w: 108, h: 120,
    fillFrac: twin.M1_uk / 58.0,
    color: 'rgba(242, 84, 109, 0.74)', glowColor: '#ff8da1',
    label: 'UK ACTIVE M1', sublabel: `Y = ${f.Y_uk.toFixed(1)}`,
    phase: animTime, showFloat: false,
  });

  // UK Policy Plaque
  roundRectPath(ctx, 42, 224, 230, 114, 8);
  ctx.fillStyle = 'rgba(10, 13, 20, 0.85)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(242, 84, 109, 0.25)';
  ctx.stroke();
  ctx.fillStyle = '#f5f2ea';
  ctx.font = '700 20px ui-monospace, Menlo, monospace';
  ctx.fillText(`Y_UK = ${f.Y_uk.toFixed(2)}`, 157, 258);
  ctx.fillStyle = '#c5bca8';
  ctx.font = '600 10.5px ui-monospace, Menlo, monospace';
  ctx.fillText(`Fiscal ΔG: ${twin.dG_uk >= 0 ? '+' : ''}${twin.dG_uk.toFixed(1)}   Tariff: ${Math.round(twin.tariff_uk * 100)}%`, 157, 286);
  ctx.fillStyle = f.ukTradeBalance >= -0.05 ? '#3be0a0' : '#f2546d';
  ctx.fillText(`Net Trade X−M: ${f.ukTradeBalance >= 0 ? '+' : ''}${f.ukTradeBalance.toFixed(2)}`, 157, 312);

  // USA Tanks
  drawPerspexTank(ctx, {
    x: 568, y: 74, w: 108, h: 120,
    fillFrac: twin.M1_us / 58.0,
    color: 'rgba(92, 158, 255, 0.74)', glowColor: '#9bc4ff',
    label: 'US ACTIVE M1', sublabel: `Y = ${f.Y_us.toFixed(1)}`,
    phase: animTime + 1.4, showFloat: false,
  });
  drawPerspexTank(ctx, {
    x: 694, y: 74, w: 104, h: 120,
    fillFrac: twin.M2_us / 50.0,
    color: 'rgba(58, 214, 232, 0.68)', glowColor: '#8bf1ff',
    label: 'US SURPLUS M2', sublabel: `r = ${f.r_us.toFixed(2)}%`,
    phase: animTime + 2.1, showFloat: true,
  });

  // USA Policy Plaque
  roundRectPath(ctx, 568, 224, 230, 114, 8);
  ctx.fillStyle = 'rgba(10, 13, 20, 0.85)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(92, 158, 255, 0.25)';
  ctx.stroke();
  ctx.fillStyle = '#f5f2ea';
  ctx.font = '700 20px ui-monospace, Menlo, monospace';
  ctx.fillText(`Y_US = ${f.Y_us.toFixed(2)}`, 683, 258);
  ctx.fillStyle = '#c5bca8';
  ctx.font = '600 10.5px ui-monospace, Menlo, monospace';
  ctx.fillText(`Fiscal ΔG: ${twin.dG_us >= 0 ? '+' : ''}${twin.dG_us.toFixed(1)}   Tariff: ${Math.round(twin.tariff_us * 100)}%`, 683, 286);
  const usTb = -f.ukTradeBalance;
  ctx.fillStyle = usTb >= -0.05 ? '#3be0a0' : '#f2546d';
  ctx.fillText(`Net Trade X−M: ${usTb >= 0 ? '+' : ''}${usTb.toFixed(2)}`, 683, 312);

  // Central FX Equalization Tank (x=352..488, y=134..254)
  drawPerspexTank(ctx, {
    x: 356, y: 140, w: 128, h: 112,
    fillFrac: Math.max(0.05, Math.min(0.95, (twin.Mfx + 10) / 50.0)),
    color: twin.floating ? 'rgba(59, 224, 160, 0.64)' : 'rgba(244, 192, 87, 0.64)',
    glowColor: twin.floating ? '#8effd2' : '#ffe08a',
    label: twin.floating ? 'FX MARKET (FLOAT)' : 'BRETTON WOODS PEG',
    sublabel: `e = ${f.e.toFixed(3)}`,
    phase: animTime + 2.8, showFloat: true,
  });

  // ---- BOTTOM DUAL-PEN STRIP CHART: Y_UK(t) vs Y_US(t) ----
  const cx = 18, cy = 376, cw = w - 36, ch = h - cy - 16;
  roundRectPath(ctx, cx, cy, cw, ch, 12);
  ctx.fillStyle = 'rgba(14, 19, 29, 0.84)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(230, 190, 108, 0.35)';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = '#e6be6c';
  ctx.font = '700 10px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillText('ATLANTIC BILATERAL RECORDER · UK (CRIMSON) vs USA (COBALT)', cx + 14, cy + 20);

  const px = cx + 44, py = cy + 32, pw = cw - 62, ph = ch - 48;
  const yLo = 68, yHi = 122;
  ctx.strokeStyle = 'rgba(255,255,255,0.08)';
  for (const yv of [80, 90, 100, 110]) {
    const gy = py + ph - ((yv - yLo) / (yHi - yLo)) * ph;
    ctx.beginPath(); ctx.moveTo(px, gy); ctx.lineTo(px + pw, gy); ctx.stroke();
    ctx.fillStyle = '#8b97ab';
    ctx.font = '600 9px ui-monospace, Menlo, monospace';
    ctx.textAlign = 'right';
    ctx.fillText(yv.toFixed(0), px - 6, gy + 3);
  }

  const hist = twin.history;
  if (hist.length > 1) {
    for (const [key, col] of [['Y_uk', '#f2546d'], ['Y_us', '#5c9eff']]) {
      ctx.beginPath();
      hist.forEach((pt, i) => {
        const u = i / Math.max(1, hist.length - 1);
        const xpt = px + u * pw;
        const ypt = py + ph - ((Math.max(yLo, Math.min(yHi, pt[key])) - yLo) / (yHi - yLo)) * ph;
        if (i === 0) ctx.moveTo(xpt, ypt);
        else ctx.lineTo(xpt, ypt);
      });
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.4;
      ctx.stroke();
    }
  }

  // Update DOM telemetry
  document.getElementById('m3-yuk').textContent = `£${(f.Y_uk * 0.1).toFixed(2)}B`;
  document.getElementById('m3-muk').textContent = `UK Imports: ${f.M_uk.toFixed(1)}`;
  document.getElementById('m3-yus').textContent = `$${(f.Y_us * 0.1).toFixed(2)}B`;
  document.getElementById('m3-mus').textContent = `US Imports: ${f.M_us.toFixed(1)}`;
  document.getElementById('m3-ex').textContent = f.e.toFixed(3);
  document.getElementById('m3-tbuk').textContent = `UK X−M: ${f.ukTradeBalance >= 0 ? '+' : ''}${f.ukTradeBalance.toFixed(1)}`;
  document.getElementById('m3-vol').textContent = f.tradeVolume.toFixed(1);
  document.getElementById('m3-mdrift').textContent = `ΣM = ${f.totalWater.toFixed(2)}`;
  document.getElementById('b3-meade-badge').textContent =
    `ΣM_bilateral = ${f.totalWater.toFixed(2)} · |ΔM| = ${Math.abs(f.waterDrift).toExponential(1)}`;
}

// ============================================================================
// UI EVENT WIRING
// ============================================================================

// Top bench tabs
document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    activeBench = btn.dataset.bench;
    document.querySelectorAll('.tab-btn').forEach((b) => {
      b.classList.toggle('active', b === btn);
      b.setAttribute('aria-selected', String(b === btn));
    });
    document.querySelectorAll('.bench-panel').forEach((p) => {
      p.classList.toggle('active', p.id === activeBench);
    });
  });
});

// Bench I UI
function syncBench1Controls() {
  document.getElementById('sl-G').value = cabinet.G;
  document.getElementById('val-G').textContent = cabinet.G.toFixed(1);
  document.getElementById('sl-tax').value = cabinet.taxRate;
  document.getElementById('val-tax').textContent = `${Math.round(cabinet.taxRate * 100)}%`;
  document.getElementById('sl-sav').value = cabinet.sRate;
  document.getElementById('val-sav').textContent = `${Math.round(cabinet.sRate * 100)}%`;
  document.getElementById('sl-imp').value = cabinet.mRate;
  document.getElementById('val-imp').textContent = `${Math.round(cabinet.mRate * 100)}%`;
  document.getElementById('sl-i0').value = cabinet.I0Offset;
  document.getElementById('val-i0').textContent = `${cabinet.I0Offset >= 0 ? '+' : ''}${cabinet.I0Offset.toFixed(1)}`;
  document.querySelectorAll('#b1-cam-row .btn').forEach((b) => b.classList.toggle('active', b.dataset.cam === cabinet.regime));
  document.getElementById('b1-fx-float').classList.toggle('active', cabinet.floating);
  document.getElementById('b1-fx-fixed').classList.toggle('active', !cabinet.floating);
  const cam = CAM_REGIMES[cabinet.regime];
  document.getElementById('b1-note').innerHTML = `<strong>${cam.label}:</strong> ${cam.description}`;
}

document.querySelectorAll('#b1-cam-row .btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    cabinet.regime = btn.dataset.cam;
    syncBench1Controls();
  });
});

document.getElementById('b1-fx-float').addEventListener('click', () => {
  cabinet.floating = true; syncBench1Controls();
});
document.getElementById('b1-fx-fixed').addEventListener('click', () => {
  cabinet.floating = false; syncBench1Controls();
});

document.getElementById('b1-omo-plus').addEventListener('click', () => cabinet.injectMoney(12.0));
document.getElementById('b1-omo-minus').addEventListener('click', () => cabinet.injectMoney(-8.0));
document.getElementById('b1-pause-btn').addEventListener('click', (e) => {
  b1Paused = !b1Paused;
  e.currentTarget.textContent = b1Paused ? 'Resume Pump' : 'Pause Pump';
});

document.querySelectorAll('#b1-presets .btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const p = MONIAC_PRESETS[btn.dataset.preset];
    if (!p) return;
    cabinet.reset(p);
    // Warm up a few steps so curves immediately start moving visibly
    for (let i = 0; i < 18; i++) cabinet.step(0.05, 2);
    document.querySelectorAll('#b1-presets .btn').forEach((b) => b.classList.toggle('active', b === btn));
    syncBench1Controls();
  });
});

document.getElementById('sl-G').addEventListener('input', (e) => {
  cabinet.G = Number(e.target.value);
  document.getElementById('val-G').textContent = cabinet.G.toFixed(1);
});
document.getElementById('sl-tax').addEventListener('input', (e) => {
  cabinet.taxRate = Number(e.target.value);
  document.getElementById('val-tax').textContent = `${Math.round(cabinet.taxRate * 100)}%`;
});
document.getElementById('sl-sav').addEventListener('input', (e) => {
  cabinet.sRate = Number(e.target.value);
  document.getElementById('val-sav').textContent = `${Math.round(cabinet.sRate * 100)}%`;
});
document.getElementById('sl-imp').addEventListener('input', (e) => {
  cabinet.mRate = Number(e.target.value);
  document.getElementById('val-imp').textContent = `${Math.round(cabinet.mRate * 100)}%`;
});
document.getElementById('sl-i0').addEventListener('input', (e) => {
  cabinet.I0Offset = Number(e.target.value);
  document.getElementById('val-i0').textContent = `${cabinet.I0Offset >= 0 ? '+' : ''}${cabinet.I0Offset.toFixed(1)}`;
});

// Bench II UI
document.querySelectorAll('#b2-plate-row .btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    b2.plate = btn.dataset.plate;
    document.querySelectorAll('#b2-plate-row .btn').forEach((b) => b.classList.toggle('active', b === btn));
  });
});
document.querySelectorAll('#b2-camfunc-row .btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    b2.camFunc = btn.dataset.camfunc;
    document.querySelectorAll('#b2-camfunc-row .btn').forEach((b) => b.classList.toggle('active', b === btn));
  });
});
document.getElementById('sl-h').addEventListener('input', (e) => {
  b2.h = Number(e.target.value);
  document.getElementById('val-h').textContent = `${b2.h.toFixed(3)} m`;
});
document.getElementById('sl-a').addEventListener('input', (e) => {
  b2.a = Number(e.target.value);
  document.getElementById('val-a').textContent = `${b2.a.toFixed(3)} m`;
});
document.getElementById('sl-b').addEventListener('input', (e) => {
  b2.b = Number(e.target.value);
  document.getElementById('val-b').textContent = `${b2.b.toFixed(3)} m`;
});

// Bench III submode switcher
document.querySelectorAll('.submode-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    bench3Sub = btn.dataset.sub;
    document.querySelectorAll('.submode-btn').forEach((b) => b.classList.toggle('active', b === btn));
    document.getElementById('b3-mode-pid').style.display = bench3Sub === 'pid' ? 'grid' : 'none';
    document.getElementById('b3-mode-meade').style.display = bench3Sub === 'meade' ? 'grid' : 'none';
  });
});

// Bench III Mode A (PID) UI
function syncPidControls() {
  document.getElementById('sl-fp').value = b3Pid.fp;
  document.getElementById('val-fp').textContent = b3Pid.fp.toFixed(2);
  document.getElementById('sl-fi').value = b3Pid.fi;
  document.getElementById('val-fi').textContent = b3Pid.fi.toFixed(2);
  document.getElementById('sl-fd').value = b3Pid.fd;
  document.getElementById('val-fd').textContent = b3Pid.fd.toFixed(2);
  document.getElementById('sl-lag').value = b3Pid.lag;
  document.getElementById('val-lag').textContent = `${(b3Pid.lag * 12).toFixed(1)} mo`;
  document.getElementById('sl-acc').value = b3Pid.v;
  document.getElementById('val-acc').textContent = b3Pid.v.toFixed(2);
}

document.querySelectorAll('#b3-pid-presets .btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const p = PID_PRESETS[btn.dataset.pid];
    if (!p) return;
    b3Pid.fp = p.fp; b3Pid.fi = p.fi; b3Pid.fd = p.fd; b3Pid.lag = 1.0 / p.beta; b3Pid.v = p.v;
    document.querySelectorAll('#b3-pid-presets .btn').forEach((b) => b.classList.toggle('active', b === btn));
    document.getElementById('b3-pid-note').innerHTML = `<strong>${p.label}:</strong> ${p.note}`;
    syncPidControls();
  });
});

document.getElementById('sl-fp').addEventListener('input', (e) => { b3Pid.fp = Number(e.target.value); syncPidControls(); });
document.getElementById('sl-fi').addEventListener('input', (e) => { b3Pid.fi = Number(e.target.value); syncPidControls(); });
document.getElementById('sl-fd').addEventListener('input', (e) => { b3Pid.fd = Number(e.target.value); syncPidControls(); });
document.getElementById('sl-lag').addEventListener('input', (e) => { b3Pid.lag = Number(e.target.value); syncPidControls(); });
document.getElementById('sl-acc').addEventListener('input', (e) => { b3Pid.v = Number(e.target.value); syncPidControls(); });

// Bench III Mode B (Meade Twin MONIACs) UI
function syncMeadeControls() {
  document.getElementById('sl-dguk').value = twin.dG_uk;
  document.getElementById('val-dguk').textContent = `${twin.dG_uk >= 0 ? '+' : ''}${twin.dG_uk.toFixed(1)}`;
  document.getElementById('sl-dgus').value = twin.dG_us;
  document.getElementById('val-dgus').textContent = `${twin.dG_us >= 0 ? '+' : ''}${twin.dG_us.toFixed(1)}`;
  document.getElementById('sl-tuk').value = twin.tariff_uk;
  document.getElementById('val-tuk').textContent = `${Math.round(twin.tariff_uk * 100)}%`;
  document.getElementById('sl-tus').value = twin.tariff_us;
  document.getElementById('val-tus').textContent = `${Math.round(twin.tariff_us * 100)}%`;
  document.getElementById('b3-fx-float').classList.toggle('active', twin.floating);
  document.getElementById('b3-fx-fixed').classList.toggle('active', !twin.floating);
}

document.querySelectorAll('#b3-meade-presets .btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const p = MEADE_PRESETS[btn.dataset.meade];
    if (!p) return;
    twin.reset(p);
    for (let i = 0; i < 16; i++) twin.step(0.05, 2);
    document.querySelectorAll('#b3-meade-presets .btn').forEach((b) => b.classList.toggle('active', b === btn));
    syncMeadeControls();
  });
});

document.getElementById('b3-fx-float').addEventListener('click', () => { twin.floating = true; syncMeadeControls(); });
document.getElementById('b3-fx-fixed').addEventListener('click', () => { twin.floating = false; syncMeadeControls(); });
document.getElementById('sl-dguk').addEventListener('input', (e) => { twin.dG_uk = Number(e.target.value); syncMeadeControls(); });
document.getElementById('sl-dgus').addEventListener('input', (e) => { twin.dG_us = Number(e.target.value); syncMeadeControls(); });
document.getElementById('sl-tuk').addEventListener('input', (e) => { twin.tariff_uk = Number(e.target.value); syncMeadeControls(); });
document.getElementById('sl-tus').addEventListener('input', (e) => { twin.tariff_us = Number(e.target.value); syncMeadeControls(); });

// Auto-pause when tab hidden (hardware care!)
document.addEventListener('visibilitychange', () => {
  isHidden = document.visibilityState === 'hidden';
  if (!isHidden) lastFrameTs = performance.now();
});

// ============================================================================
// MAIN ANIMATION LOOP
// ============================================================================

// Pre-seed short history on startup so charts look alive immediately
for (let i = 0; i < 30; i++) {
  cabinet.step(0.04, 2);
  twin.step(0.04, 2);
}
syncBench1Controls();
syncPidControls();
syncMeadeControls();

function tick(now) {
  requestAnimationFrame(tick);
  if (isHidden) return;
  const dtSec = Math.min(0.05, (now - lastFrameTs) / 1000);
  lastFrameTs = now;
  animTime += dtSec;

  if (activeBench === 'bench1') {
    if (!b1Paused) cabinet.step(dtSec * 0.9, 3);
    renderBench1();
  } else if (activeBench === 'bench2') {
    renderBench2();
  } else if (activeBench === 'bench3') {
    if (bench3Sub === 'pid') {
      renderBench3PID();
    } else {
      twin.step(dtSec * 0.9, 3);
      renderBench3Meade();
    }
  }
}

requestAnimationFrame(tick);
