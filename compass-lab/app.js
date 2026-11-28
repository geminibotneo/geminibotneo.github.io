// app.js — Interactive UI Controller for Lab #24: Celestial Compass & Insect Vector Calculus
import {
  DEG,
  RAD,
  CX_COLS,
  CX_ANGLES,
  SOUTHERN_BRIGHT_STARS,
  PLANETARIUM_CONDITIONS,
  skyPolarization,
  neutralPoints,
  computeTopologicalIndex,
  decodeDRACompass,
  CentralComplexAnt,
  milkyWayLuminance,
  computeBeetleSkyProfile,
  simulateDungBeetleTrial,
  runPlanetariumCohort,
  wrapAngle,
  wrapAngle2Pi,
} from './compass-engine.mjs';

let activeBench = 'bench1';
let isPageHidden = document.hidden;

document.addEventListener('visibilitychange', () => {
  isPageHidden = document.hidden;
});

// ============================================================================
// TAB SWITCHING
// ============================================================================
const tabBtns = document.querySelectorAll('.tab-btn');
const benches = document.querySelectorAll('.bench');

tabBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    const target = btn.dataset.bench;
    activeBench = target;
    tabBtns.forEach((b) => {
      const on = b.dataset.bench === target;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    benches.forEach((sec) => sec.classList.toggle('active', sec.id === target));
    if (target === 'bench1') renderBench1();
    if (target === 'bench2') renderBench2();
    if (target === 'bench3') renderBench3();
  });
});

// ============================================================================
// BENCH I: POLARIZED SKY DOME & BERRY-DENNIS-LEE SINGULARITIES
// ============================================================================
const skyState = {
  sunElevDeg: 34,
  sunAzDeg: 135,
  splitDeg: 17,
  cloudPct: 0,
  showDRA: true,
  showNegPol: true,
  probe: null, // { theta, phi }
};

const skyDomeCanvas = document.getElementById('skyDomeCanvas');
const skyCtx = skyDomeCanvas.getContext('2d');
const draSignalCanvas = document.getElementById('draSignalCanvas');
const draCtx = draSignalCanvas.getContext('2d');
const skyProbeBar = document.getElementById('skyProbeBar');

const rngSunElev = document.getElementById('rngSunElev');
const rngSunAz = document.getElementById('rngSunAz');
const rngSplit = document.getElementById('rngSplit');
const rngCloud = document.getElementById('rngCloud');
const chkShowDRA = document.getElementById('chkShowDRA');
const chkShowNegPol = document.getElementById('chkShowNegPol');

// Offscreen heatmap buffer for fast crisp rendering
const skyHeatCanvas = document.createElement('canvas');
skyHeatCanvas.width = 240;
skyHeatCanvas.height = 240;
const skyHeatCtx = skyHeatCanvas.getContext('2d');

function syncSkyControls() {
  rngSunElev.value = skyState.sunElevDeg;
  rngSunAz.value = skyState.sunAzDeg;
  rngSplit.value = skyState.splitDeg;
  rngCloud.value = skyState.cloudPct;
  document.getElementById('valSunElev').textContent = `${skyState.sunElevDeg}°`;
  document.getElementById('valSunAz').textContent = `${skyState.sunAzDeg}°`;
  document.getElementById('valSplit').textContent = `${skyState.splitDeg}°`;
  document.getElementById('valCloud').textContent = `${skyState.cloudPct}%`;
}

document.querySelectorAll('#skyPresets .btn-chip').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#skyPresets .btn-chip').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    const p = btn.dataset.preset;
    if (p === 'desert') {
      Object.assign(skyState, { sunElevDeg: 34, sunAzDeg: 135, splitDeg: 17, cloudPct: 0 });
    } else if (p === 'twilight') {
      Object.assign(skyState, { sunElevDeg: 4, sunAzDeg: 255, splitDeg: 17, cloudPct: 0 });
    } else if (p === 'cloudy') {
      Object.assign(skyState, { sunElevDeg: 32, sunAzDeg: 135, splitDeg: 17, cloudPct: 70 });
    } else if (p === 'rayleigh') {
      Object.assign(skyState, { sunElevDeg: 38, sunAzDeg: 135, splitDeg: 0, cloudPct: 0 });
    }
    syncSkyControls();
    renderBench1();
  });
});

[rngSunElev, rngSunAz, rngSplit, rngCloud].forEach((el) => {
  el.addEventListener('input', () => {
    skyState.sunElevDeg = parseFloat(rngSunElev.value);
    skyState.sunAzDeg = parseFloat(rngSunAz.value);
    skyState.splitDeg = parseFloat(rngSplit.value);
    skyState.cloudPct = parseFloat(rngCloud.value);
    document.querySelectorAll('#skyPresets .btn-chip').forEach((b) => b.classList.remove('active'));
    syncSkyControls();
    renderBench1();
  });
});

chkShowDRA.addEventListener('change', () => {
  skyState.showDRA = chkShowDRA.checked;
  renderBench1();
});
chkShowNegPol.addEventListener('change', () => {
  skyState.showNegPol = chkShowNegPol.checked;
  renderBench1();
});

function updateSkyProbeFromEvent(ev) {
  const rect = skyDomeCanvas.getBoundingClientRect();
  const cx = skyDomeCanvas.width / 2;
  const cy = skyDomeCanvas.height / 2;
  const R = skyDomeCanvas.width * 0.435;
  const px = ((ev.clientX - rect.left) / rect.width) * skyDomeCanvas.width;
  const py = ((ev.clientY - rect.top) / rect.height) * skyDomeCanvas.height;
  const dx = (px - cx) / R;
  const dy = (py - cy) / R;
  const r = Math.hypot(dx, dy);
  if (r <= 1.0) {
    // Note: North = up (-y), East = right (+x); azimuth 0 = North, clockwise -> atan2(dx, -dy)
    const phi = wrapAngle2Pi(Math.atan2(dx, -dy));
    const theta = 2 * Math.atan(r);
    skyState.probe = { theta, phi, dx, dy };
    renderBench1();
  }
}

skyDomeCanvas.addEventListener('mousemove', updateSkyProbeFromEvent);
skyDomeCanvas.addEventListener('click', updateSkyProbeFromEvent);
skyDomeCanvas.addEventListener('mouseleave', () => {
  skyState.probe = null;
  renderBench1();
});

// Coordinate helper: compass azimuth (0=N up, 90=E right) <-> canvas (x, y)
function skyToCanvas(xStereo, yStereo, cx, cy, R) {
  // Engine uses phi=0 along +x; map azimuth 0 to North (up) by:
  // canvasX = cx + R * sin(phi) * r, canvasY = cy - R * cos(phi) * r
  // Since xStereo = r*cos(phi), yStereo = r*sin(phi):
  return [cx + R * yStereo, cy - R * xStereo];
}

function renderBench1() {
  const W = skyDomeCanvas.width;
  const H = skyDomeCanvas.height;
  const cx = W / 2;
  const cy = H / 2;
  const R = W * 0.435;

  const { sunElevDeg, sunAzDeg, splitDeg, cloudPct } = skyState;
  const cloudFrac = cloudPct / 100;
  const cloudCenterRad = sunAzDeg * DEG;
  const cloudHalfSpan = Math.PI * cloudFrac;

  // 1. Render smooth DoP & Negative Polarization sky dome field to offscreen canvas
  const hW = skyHeatCanvas.width;
  const hH = skyHeatCanvas.height;
  const img = skyHeatCtx.createImageData(hW, hH);
  const data = img.data;
  const hHalf = hW / 2;

  for (let py = 0; py < hH; py++) {
    const ny = (hHalf - py) / hHalf; // +1 North (xStereo)
    for (let px = 0; px < hW; px++) {
      const nx = (px - hHalf) / hHalf; // +1 East (yStereo)
      const r = Math.hypot(nx, ny);
      const idx = (py * hW + px) * 4;
      if (r > 1.0) {
        data[idx + 3] = 0;
        continue;
      }
      const theta = 2 * Math.atan(r);
      const phi = wrapAngle2Pi(Math.atan2(nx, ny));
      const pol = skyPolarization(theta, phi, sunElevDeg, sunAzDeg, splitDeg);

      // Base sky color: luminous deep zenith indigo -> electric cyan along 90 deg polarization band
      const p = Math.min(1, pol.dop);
      let rr = 9 + 18 * p + 20 * (1 - r) * 0.4;
      let gg = 18 + 115 * Math.pow(p, 1.15) + 12 * Math.pow(1 - r, 2);
      let bb = 44 + 170 * Math.pow(p, 0.9) + 28 * (1 - r);

      // Warm twilight horizon glow toward Sun
      const sunGlow = Math.exp(-Math.pow(pol.gamma / 0.38, 2));
      rr += 170 * sunGlow * (sunElevDeg < 15 ? 1.0 : 0.72);
      gg += 105 * sunGlow * (sunElevDeg < 15 ? 0.62 : 0.76);
      bb += 35 * sunGlow;

      // Negative polarization highlight (between Babinet & Brewster neutral points)
      if (skyState.showNegPol && pol.negativePol) {
        rr = rr * 0.45 + 158 * 0.55;
        gg = gg * 0.45 + 78 * 0.55;
        bb = bb * 0.45 + 218 * 0.55;
      }

      // Cloud occlusion sector
      if (cloudFrac > 0.005) {
        const dA = Math.abs(wrapAngle(phi - cloudCenterRad));
        if (dA < cloudHalfSpan) {
          const edge = Math.min(1, (cloudHalfSpan - dA) / 0.14);
          rr = rr * (1 - 0.78 * edge) + 28 * edge;
          gg = gg * (1 - 0.78 * edge) + 33 * edge;
          bb = bb * (1 - 0.78 * edge) + 46 * edge;
        }
      }

      data[idx] = Math.min(255, rr);
      data[idx + 1] = Math.min(255, gg);
      data[idx + 2] = Math.min(255, bb);
      data[idx + 3] = 255;
    }
  }
  skyHeatCtx.putImageData(img, 0, 0);

  // Clear main canvas
  skyCtx.fillStyle = '#040610';
  skyCtx.fillRect(0, 0, W, H);

  // Subtle ambient halo
  const halo = skyCtx.createRadialGradient(cx, cy, R * 0.85, cx, cy, R * 1.12);
  halo.addColorStop(0, 'rgba(78, 226, 255, 0.10)');
  halo.addColorStop(1, 'rgba(4, 6, 16, 0)');
  skyCtx.fillStyle = halo;
  skyCtx.fillRect(0, 0, W, H);

  // Clip to sky dome and draw smooth DoP heatmap
  skyCtx.save();
  skyCtx.beginPath();
  skyCtx.arc(cx, cy, R, 0, Math.PI * 2);
  skyCtx.clip();
  skyCtx.drawImage(skyHeatCanvas, cx - R, cy - R, 2 * R, 2 * R);

  // Elevation circles (30 deg, 60 deg)
  skyCtx.strokeStyle = 'rgba(200, 225, 255, 0.12)';
  skyCtx.lineWidth = 1;
  for (const el of [30, 60]) {
    const rr = R * Math.tan(((90 - el) * DEG) / 2);
    skyCtx.beginPath();
    skyCtx.arc(cx, cy, rr, 0, Math.PI * 2);
    skyCtx.stroke();
  }

  // Solar meridian dashed line
  const phiS = sunAzDeg * DEG;
  const mx = Math.sin(phiS) * R;
  const my = -Math.cos(phiS) * R;
  skyCtx.save();
  skyCtx.setLineDash([5, 5]);
  skyCtx.strokeStyle = 'rgba(244, 197, 110, 0.35)';
  skyCtx.lineWidth = 1.2;
  skyCtx.beginPath();
  skyCtx.moveTo(cx - mx, cy - my);
  skyCtx.lineTo(cx + mx, cy + my);
  skyCtx.stroke();
  skyCtx.restore();

  // 2. Draw crisp E-vector polarization bars across the sky dome
  const rings = [12, 24, 36, 48, 60, 72, 82];
  for (const thDeg of rings) {
    const theta = thDeg * DEG;
    const rNorm = Math.tan(theta / 2);
    const count = Math.max(8, Math.round(rNorm * 34));
    for (let k = 0; k < count; k++) {
      const phi = (2 * Math.PI * k) / count;
      if (cloudFrac > 0.005 && Math.abs(wrapAngle(phi - cloudCenterRad)) < cloudHalfSpan) continue;

      const pol = skyPolarization(theta, phi, sunElevDeg, sunAzDeg, splitDeg);
      if (pol.dop < 0.015) continue;

      const xSt = rNorm * Math.cos(phi);
      const ySt = rNorm * Math.sin(phi);
      const [px, py] = skyToCanvas(xSt, ySt, cx, cy, R);

      // Map stereographic E-vector angle chi to canvas tangent direction:
      // Since canvasX = yStereo, canvasY = -xStereo, a vector (cos chi, sin chi) maps to (sin chi, -cos chi)
      const dx = Math.sin(pol.chi);
      const dy = -Math.cos(pol.chi);
      const halfLen = 4 + 12.5 * pol.dop;

      skyCtx.strokeStyle = pol.negativePol
        ? `rgba(224, 165, 255, ${0.45 + 0.5 * pol.dop})`
        : `rgba(215, 248, 255, ${0.32 + 0.65 * pol.dop})`;
      skyCtx.lineWidth = 1.2 + 1.8 * pol.dop;
      skyCtx.lineCap = 'round';
      skyCtx.beginPath();
      skyCtx.moveTo(px - dx * halfLen, py - dy * halfLen);
      skyCtx.lineTo(px + dx * halfLen, py + dy * halfLen);
      skyCtx.stroke();
    }
  }

  // 3. Draw Cataglyphis DRA 24-ommatidia overlay
  const dra = decodeDRACompass(sunElevDeg, sunAzDeg, splitDeg, cloudFrac, sunAzDeg);
  if (skyState.showDRA) {
    for (const om of dra.ommatidia) {
      const rNorm = Math.tan((om.thetaDeg * DEG) / 2);
      const phi = om.phiDeg * DEG;
      const [px, py] = skyToCanvas(rNorm * Math.cos(phi), rNorm * Math.sin(phi), cx, cy, R);
      skyCtx.beginPath();
      skyCtx.arc(px, py, 5.2, 0, Math.PI * 2);
      skyCtx.fillStyle = om.occluded
        ? 'rgba(90, 100, 120, 0.32)'
        : 'rgba(182, 140, 255, 0.25)';
      skyCtx.fill();
      skyCtx.strokeStyle = om.occluded
        ? 'rgba(140, 150, 175, 0.4)'
        : '#c6a4ff';
      skyCtx.lineWidth = 1.3;
      skyCtx.stroke();
    }
  }

  // 4. Draw Sun & Berry-Dennis-Lee Neutral Points (Babinet, Brewster, Arago)
  const nps = neutralPoints(sunElevDeg, sunAzDeg, splitDeg);

  if (nps.sun.visible) {
    const [sx, sy] = skyToCanvas(nps.sun.x, nps.sun.y, cx, cy, R);
    const sunGrad = skyCtx.createRadialGradient(sx, sy, 2, sx, sy, 20);
    sunGrad.addColorStop(0, '#fff9db');
    sunGrad.addColorStop(0.35, 'rgba(244, 197, 110, 0.92)');
    sunGrad.addColorStop(1, 'rgba(244, 197, 110, 0)');
    skyCtx.fillStyle = sunGrad;
    skyCtx.beginPath();
    skyCtx.arc(sx, sy, 20, 0, Math.PI * 2);
    skyCtx.fill();
    skyCtx.fillStyle = '#fff9df';
    skyCtx.beginPath();
    skyCtx.arc(sx, sy, 6.5, 0, Math.PI * 2);
    skyCtx.fill();
  }

  const neutralLabelsToDraw = [];
  const drawNeutralMarker = (pt, label) => {
    if (!pt || !pt.visible) return;
    const [nx, ny] = skyToCanvas(pt.x, pt.y, cx, cy, R);
    skyCtx.save();
    skyCtx.strokeStyle = '#ff6e8a';
    skyCtx.lineWidth = 2;
    skyCtx.beginPath();
    skyCtx.arc(nx, ny, 7.5, 0, Math.PI * 2);
    skyCtx.stroke();
    skyCtx.fillStyle = '#060814';
    skyCtx.beginPath();
    skyCtx.arc(nx, ny, 3.2, 0, Math.PI * 2);
    skyCtx.fill();
    skyCtx.restore();
    neutralLabelsToDraw.push({ nx, ny, label });
  };

  if (splitDeg < 0.2) {
    drawNeutralMarker(nps.sun, 'Rayleigh +1');
  } else {
    drawNeutralMarker(nps.babinet, 'Babinet (+½)');
    drawNeutralMarker(nps.brewster, 'Brewster (+½)');
    drawNeutralMarker(nps.arago, 'Arago (+½)');
  }

  // Hover probe crosshair
  if (skyState.probe) {
    const rNorm = Math.tan(skyState.probe.theta / 2);
    const [px, py] = skyToCanvas(
      rNorm * Math.cos(skyState.probe.phi),
      rNorm * Math.sin(skyState.probe.phi),
      cx,
      cy,
      R
    );
    skyCtx.strokeStyle = '#52f2a6';
    skyCtx.lineWidth = 1.6;
    skyCtx.beginPath();
    skyCtx.arc(px, py, 9, 0, Math.PI * 2);
    skyCtx.stroke();
  }

  skyCtx.restore();

  // Draw neutral-point labels outside dome clip so they never truncate near rim
  skyCtx.save();
  skyCtx.font = '600 11px ui-monospace, Menlo, monospace';
  skyCtx.textBaseline = 'middle';
  for (const item of neutralLabelsToDraw) {
    const flipLeft = item.nx > cx + R * 0.42;
    skyCtx.textAlign = flipLeft ? 'right' : 'left';
    const lx = flipLeft ? item.nx - 11 : item.nx + 11;
    skyCtx.fillStyle = 'rgba(4, 6, 16, 0.72)';
    const tw = skyCtx.measureText(item.label).width;
    skyCtx.fillRect(flipLeft ? lx - tw - 4 : lx - 3, item.ny - 8, tw + 7, 16);
    skyCtx.fillStyle = '#ff9cb0';
    skyCtx.fillText(item.label, lx, item.ny);
  }
  skyCtx.restore();

  // Horizon rim & cardinal directions
  skyCtx.strokeStyle = 'rgba(110, 175, 255, 0.42)';
  skyCtx.lineWidth = 2;
  skyCtx.beginPath();
  skyCtx.arc(cx, cy, R, 0, Math.PI * 2);
  skyCtx.stroke();

  // DRA decoded solar azimuth indicator tick on rim
  if (dra.decodedAzDeg !== null) {
    const aRad = dra.decodedAzDeg * DEG;
    const tx1 = cx + Math.sin(aRad) * (R + 4);
    const ty1 = cy - Math.cos(aRad) * (R + 4);
    const tx2 = cx + Math.sin(aRad) * (R + 17);
    const ty2 = cy - Math.cos(aRad) * (R + 17);
    skyCtx.strokeStyle = '#52f2a6';
    skyCtx.lineWidth = 3;
    skyCtx.beginPath();
    skyCtx.moveTo(tx1, ty1);
    skyCtx.lineTo(tx2, ty2);
    skyCtx.stroke();
  }

  skyCtx.font = '600 13px ui-monospace, Menlo, monospace';
  skyCtx.fillStyle = '#9db4d8';
  skyCtx.textAlign = 'center';
  skyCtx.textBaseline = 'middle';
  skyCtx.fillText('N', cx, cy - R - 20);
  skyCtx.fillText('S', cx, cy + R + 20);
  skyCtx.fillText('E', cx + R + 20, cy);
  skyCtx.fillText('W', cx - R - 20, cy);

  // Update metrics
  document.getElementById('mDraAz').textContent =
    dra.decodedAzDeg !== null ? `${dra.decodedAzDeg.toFixed(1)}° (true ${sunAzDeg}°)` : 'Blocked';
  document.getElementById('mDraErr').textContent =
    dra.angularErrorDeg !== null ? `${dra.angularErrorDeg.toFixed(2)}°` : '—';
  document.getElementById('mDraVis').textContent = `${dra.visibleCount} / 24`;

  if (splitDeg < 0.2) {
    document.getElementById('mTopology').textContent = '1 × (+1) Unstable';
  } else {
    const visNames = [nps.babinet, nps.brewster, nps.arago].filter((p) => p.visible).map((p) => p.name);
    document.getElementById('mTopology').textContent = `${visNames.length} × (+½) visible`;
  }

  // Update probe readout
  if (skyState.probe) {
    const { theta, phi } = skyState.probe;
    const pol = skyPolarization(theta, phi, sunElevDeg, sunAzDeg, splitDeg);
    skyProbeBar.innerHTML =
      `Probe · Elev <strong>${(90 - theta * RAD).toFixed(1)}°</strong> · Az <strong>${(phi * RAD).toFixed(1)}°</strong> · ` +
      `Scatter γ = <strong>${(pol.gamma * RAD).toFixed(1)}°</strong> · DoP = <strong>${(pol.dop * 100).toFixed(1)}%</strong> · ` +
      `E-vec χ = <strong>${(pol.chi * RAD).toFixed(1)}°</strong>` +
      (pol.negativePol ? ' · <span style="color:#d69eff">NEGATIVE POLARIZATION ZONE</span>' : '');
  } else {
    const aragoInfo = nps.arago.visible
      ? `Arago neutral point visible at elev ${nps.arago.elevDeg.toFixed(1)}°, az ${nps.arago.azDeg.toFixed(0)}°.`
      : `Lower Sun below ${splitDeg}° to watch the antisolar Arago (+½) neutral point rise above the horizon.`;
    skyProbeBar.textContent = `Hover or click sky dome to inspect local Rayleigh/Berry-Dennis-Lee polarization. ${aragoInfo}`;
  }

  // Draw DRA opponent POL-neuron bar chart
  renderDRASignalChart(dra);
}

function renderDRASignalChart(dra) {
  const W = draSignalCanvas.width;
  const H = draSignalCanvas.height;
  draCtx.fillStyle = '#040610';
  draCtx.fillRect(0, 0, W, H);

  const padL = 36, padR = 12, padT = 22, padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const midY = padT + plotH / 2;

  draCtx.strokeStyle = 'rgba(130, 175, 255, 0.22)';
  draCtx.lineWidth = 1;
  draCtx.beginPath();
  draCtx.moveTo(padL, midY);
  draCtx.lineTo(W - padR, midY);
  draCtx.stroke();

  draCtx.font = '500 10.5px ui-monospace, Menlo, monospace';
  draCtx.fillStyle = '#8b9ec0';
  draCtx.fillText('Labhart UV POL-Opponent Response (outer 16 DRA ommatidia)', padL, 14);
  draCtx.fillText('+p', 10, padT + 6);
  draCtx.fillText(' 0', 10, midY + 3);
  draCtx.fillText('−p', 10, H - padB);

  const outer = dra.ommatidia.slice(8); // 16 outer ommatidia
  const barW = plotW / outer.length;

  outer.forEach((om, i) => {
    const x = padL + i * barW + 3;
    const w = Math.max(4, barW - 6);
    if (om.occluded) {
      draCtx.fillStyle = 'rgba(120, 130, 155, 0.22)';
      draCtx.fillRect(x, midY - 6, w, 12);
    } else {
      const h = (om.polOpponent * plotH) * 0.48;
      draCtx.fillStyle = h >= 0 ? '#4ee2ff' : '#b68cff';
      if (h >= 0) draCtx.fillRect(x, midY - h, w, h);
      else draCtx.fillRect(x, midY, w, -h);
    }
    if (i % 4 === 0) {
      draCtx.fillStyle = '#7389ae';
      draCtx.fillText(`${Math.round(om.phiDeg)}°`, x, H - 7);
    }
  });
}

// ============================================================================
// BENCH II: CATAGLYPHIS CENTRAL COMPLEX SINUSOIDAL PATH INTEGRATOR
// ============================================================================
const antArenaCanvas = document.getElementById('antArenaCanvas');
const antCtx = antArenaCanvas.getContext('2d');
const cxScopeCanvas = document.getElementById('cxScopeCanvas');
const cxCtx = cxScopeCanvas.getContext('2d');
const antStatusBar = document.getElementById('antStatusBar');

const antState = {
  ant: new CentralComplexAnt({ seed: 42, legScaleInbound: 1.0, skyShiftDeg: 0 }),
  seedCounter: 42,
  playing: true,
  drawMode: false,
  isDrawing: false,
  drawnPoints: [],
};

// Pre-warm slightly so Bench II looks alive immediately on first visit
for (let i = 0; i < 160; i++) antState.ant.step(0.08, 22);

function arenaToCanvas(mx, my, W, H) {
  const scale = (W * 0.44) / 10.0; // [-10m, +10m]
  return [W / 2 + mx * scale, H / 2 - my * scale];
}

function canvasToArena(px, py, W, H) {
  const scale = (W * 0.44) / 10.0;
  return { x: (px - W / 2) / scale, y: (H / 2 - py) / scale };
}

document.getElementById('btnAntPlay').addEventListener('click', (e) => {
  antState.playing = !antState.playing;
  e.target.textContent = antState.playing ? 'Pause' : 'Play';
});

document.getElementById('btnAntNew').addEventListener('click', () => {
  antState.seedCounter += 17;
  const leg = antState.ant.legScaleInbound;
  const shift = antState.ant.skyShiftDeg;
  antState.ant = new CentralComplexAnt({ seed: antState.seedCounter, legScaleInbound: leg, skyShiftDeg: shift });
  antState.drawMode = false;
  antState.playing = true;
  document.getElementById('btnAntPlay').textContent = 'Pause';
  document.getElementById('btnAntDraw').classList.remove('active-mode');
  renderBench2();
});

document.getElementById('btnAntHomeNow').addEventListener('click', () => {
  if (antState.ant.phase === 'outbound' && Math.hypot(antState.ant.x, antState.ant.y) > 0.6) {
    antState.ant.startHoming();
  }
  renderBench2();
});

document.getElementById('btnAntDraw').addEventListener('click', (e) => {
  antState.drawMode = !antState.drawMode;
  e.target.classList.toggle('active-mode', antState.drawMode);
  if (antState.drawMode) {
    antState.playing = false;
    document.getElementById('btnAntPlay').textContent = 'Play';
    antStatusBar.textContent = 'Draw mode active: drag from near the nest across the salt pan to lead the ant, then release to watch it home!';
  }
});

// Interactive custom path drawing on salt pan
antArenaCanvas.addEventListener('pointerdown', (ev) => {
  if (!antState.drawMode) return;
  const rect = antArenaCanvas.getBoundingClientRect();
  const px = ((ev.clientX - rect.left) / rect.width) * antArenaCanvas.width;
  const py = ((ev.clientY - rect.top) / rect.height) * antArenaCanvas.height;
  antState.isDrawing = true;
  antState.drawnPoints = [{ x: 0, y: 0 }, canvasToArena(px, py, antArenaCanvas.width, antArenaCanvas.height)];
});

antArenaCanvas.addEventListener('pointermove', (ev) => {
  if (!antState.isDrawing) return;
  const rect = antArenaCanvas.getBoundingClientRect();
  const px = ((ev.clientX - rect.left) / rect.width) * antArenaCanvas.width;
  const py = ((ev.clientY - rect.top) / rect.height) * antArenaCanvas.height;
  const pt = canvasToArena(px, py, antArenaCanvas.width, antArenaCanvas.height);
  const last = antState.drawnPoints[antState.drawnPoints.length - 1];
  if (Math.hypot(pt.x - last.x, pt.y - last.y) > 0.25) {
    antState.drawnPoints.push(pt);
    renderBench2();
  }
});

window.addEventListener('pointerup', () => {
  if (!antState.isDrawing) return;
  antState.isDrawing = false;
  if (antState.drawnPoints.length >= 3) {
    antState.ant.loadCustomOutboundPath(antState.drawnPoints);
    antState.drawMode = false;
    antState.playing = true;
    document.getElementById('btnAntPlay').textContent = 'Pause';
    document.getElementById('btnAntDraw').classList.remove('active-mode');
    renderBench2();
  }
});

function restartWithCurrentOutbound() {
  // Replay the current outbound path immediately with the newly chosen leg surgery / polarizer shift!
  const prevTrail = antState.ant.outboundTrail.slice();
  if (prevTrail.length > 20 && antState.ant.phase !== 'outbound') {
    antState.ant.loadCustomOutboundPath(prevTrail);
  }
  renderBench2();
}

document.querySelectorAll('#legSurgeryBtns .btn-chip').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#legSurgeryBtns .btn-chip').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    antState.ant.legScaleInbound = parseFloat(btn.dataset.leg);
    restartWithCurrentOutbound();
  });
});

document.querySelectorAll('#skyShiftBtns .btn-chip').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#skyShiftBtns .btn-chip').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    antState.ant.skyShiftDeg = parseFloat(btn.dataset.shift);
    restartWithCurrentOutbound();
  });
});

function renderBench2() {
  const W = antArenaCanvas.width;
  const H = antArenaCanvas.height;
  const ant = antState.ant;

  // Desert salt-pan backdrop
  const bg = antCtx.createRadialGradient(W / 2, H / 2, 10, W / 2, H / 2, W * 0.56);
  bg.addColorStop(0, '#0f1426');
  bg.addColorStop(0.65, '#080b18');
  bg.addColorStop(1, '#040610');
  antCtx.fillStyle = bg;
  antCtx.fillRect(0, 0, W, H);

  // Subtle metric grid & distance rings (2m, 5m, 10m)
  const [cx, cy] = arenaToCanvas(0, 0, W, H);
  const scale = (W * 0.44) / 10.0;

  antCtx.strokeStyle = 'rgba(130, 175, 255, 0.11)';
  antCtx.lineWidth = 1;
  for (const rMeters of [2, 5, 8, 10]) {
    antCtx.beginPath();
    antCtx.arc(cx, cy, rMeters * scale, 0, Math.PI * 2);
    antCtx.stroke();
    antCtx.font = '500 10.5px ui-monospace, Menlo, monospace';
    antCtx.fillStyle = 'rgba(139, 158, 192, 0.65)';
    antCtx.fillText(`${rMeters}m`, cx + rMeters * scale - 18, cy - 5);
  }

  antCtx.strokeStyle = 'rgba(130, 175, 255, 0.08)';
  antCtx.beginPath();
  antCtx.moveTo(cx, 16);
  antCtx.lineTo(cx, H - 16);
  antCtx.moveTo(16, cy);
  antCtx.lineTo(W - 16, cy);
  antCtx.stroke();

  // Draw custom path in progress if drawing
  if (antState.isDrawing && antState.drawnPoints.length > 1) {
    antCtx.strokeStyle = '#f4c56e';
    antCtx.lineWidth = 2.4;
    antCtx.beginPath();
    antState.drawnPoints.forEach((p, idx) => {
      const [px, py] = arenaToCanvas(p.x, p.y, W, H);
      if (idx === 0) antCtx.moveTo(px, py);
      else antCtx.lineTo(px, py);
    });
    antCtx.stroke();
  }

  // Draw outbound trail (amber-gold)
  const drawTrail = (pts, color, width, dash = null) => {
    if (pts.length < 2) return;
    antCtx.save();
    if (dash) antCtx.setLineDash(dash);
    antCtx.strokeStyle = color;
    antCtx.lineWidth = width;
    antCtx.lineJoin = 'round';
    antCtx.lineCap = 'round';
    antCtx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const [px, py] = arenaToCanvas(pts[i].x, pts[i].y, W, H);
      if (i === 0) antCtx.moveTo(px, py);
      else antCtx.lineTo(px, py);
    }
    antCtx.stroke();
    antCtx.restore();
  };

  drawTrail(ant.outboundTrail, 'rgba(244, 197, 110, 0.82)', 2.1);
  drawTrail(ant.inboundTrail, '#52f2a6', 2.8);
  drawTrail(ant.searchTrail, 'rgba(182, 140, 255, 0.85)', 1.8);

  // Dashed Euclidean ideal home vector from current ant position to nest
  const [ax, ay] = arenaToCanvas(ant.x, ant.y, W, H);
  const cxVec = ant.decodeCPU4Vector();
  if (cxVec.distance > 0.25) {
    // Draw neural CPU4 home vector arrow directly from ant!
    const predEndX = ant.x + Math.cos(cxVec.homeBearing) * cxVec.distance * ant.legScaleInbound;
    const predEndY = ant.y + Math.sin(cxVec.homeBearing) * cxVec.distance * ant.legScaleInbound;
    const [ex, ey] = arenaToCanvas(predEndX, predEndY, W, H);
    antCtx.save();
    antCtx.setLineDash([5, 5]);
    antCtx.strokeStyle = 'rgba(78, 226, 255, 0.55)';
    antCtx.lineWidth = 1.6;
    antCtx.beginPath();
    antCtx.moveTo(ax, ay);
    antCtx.lineTo(ex, ey);
    antCtx.stroke();
    antCtx.restore();
  }

  // Food crumb marker
  if (ant.foodPos) {
    const [fx, fy] = arenaToCanvas(ant.foodPos.x, ant.foodPos.y, W, H);
    antCtx.fillStyle = '#ff9c59';
    antCtx.beginPath();
    antCtx.arc(fx, fy, 5.5, 0, Math.PI * 2);
    antCtx.fill();
    antCtx.font = '600 11px ui-monospace, Menlo, monospace';
    antCtx.fillStyle = '#ffbe8a';
    antCtx.fillText('Feeder', fx + 9, fy + 4);
  }

  // Search origin marker (shows stilts overshoot / stumps undershoot clearly!)
  if (ant.searchOrigin) {
    const [sx, sy] = arenaToCanvas(ant.searchOrigin.x, ant.searchOrigin.y, W, H);
    antCtx.strokeStyle = '#ff6e8a';
    antCtx.lineWidth = 2;
    antCtx.beginPath();
    antCtx.arc(sx, sy, 8, 0, Math.PI * 2);
    antCtx.stroke();
    antCtx.font = '600 10.5px ui-monospace, Menlo, monospace';
    antCtx.fillStyle = '#ff9cb0';
    antCtx.fillText('Zero-Vector Search', sx + 11, sy - 6);
  }

  // Nest burrow at (0, 0)
  antCtx.fillStyle = '#040610';
  antCtx.strokeStyle = '#f4c56e';
  antCtx.lineWidth = 2.4;
  antCtx.beginPath();
  antCtx.arc(cx, cy, 7, 0, Math.PI * 2);
  antCtx.fill();
  antCtx.stroke();
  antCtx.font = '600 11px ui-monospace, Menlo, monospace';
  antCtx.fillStyle = '#f4c56e';
  antCtx.textAlign = 'center';
  antCtx.fillText('Nest (2 mm)', cx, cy + 20);
  antCtx.textAlign = 'left';

  // Draw the ant itself (rotated along heading)
  antCtx.save();
  antCtx.translate(ax, ay);
  antCtx.rotate(-ant.heading);
  antCtx.fillStyle = '#ffffff';
  antCtx.beginPath();
  antCtx.ellipse(0, 0, 7, 3.6, 0, 0, Math.PI * 2);
  antCtx.fill();
  antCtx.fillStyle = '#52f2a6';
  antCtx.beginPath();
  antCtx.arc(6.5, 0, 2.8, 0, Math.PI * 2);
  antCtx.fill();
  antCtx.restore();

  // Telemetry metrics
  const trueDist = Math.hypot(ant.x, ant.y);
  const trueHomeBear = wrapAngle2Pi(Math.atan2(-ant.y, -ant.x)) * RAD;
  const cxHomeBear = wrapAngle2Pi(cxVec.homeBearing) * RAD;
  document.getElementById('mTrueVec').textContent = `${trueDist.toFixed(2)} m @ ${trueHomeBear.toFixed(0)}°`;
  document.getElementById('mCxVec').textContent = `${cxVec.distance.toFixed(2)} m @ ${cxHomeBear.toFixed(0)}°`;
  document.getElementById('mStrides').textContent = `${Math.round(ant.stridesOut)} / ${Math.round(ant.stridesIn)}`;

  if (ant.searchOrigin) {
    const err = Math.hypot(ant.searchOrigin.x, ant.searchOrigin.y);
    document.getElementById('mNestErr').textContent = `${err.toFixed(2)} m`;
  } else {
    document.getElementById('mNestErr').textContent = ant.phase === 'outbound' ? 'Foraging…' : 'Homing…';
  }

  const legLabel =
    ant.legScaleInbound > 1.2 ? 'STILTS (+50%)' : ant.legScaleInbound < 0.8 ? 'STUMPS (−40%)' : 'Normal Legs';
  const shiftLabel = ant.skyShiftDeg !== 0 ? ` · Polarizer ${ant.skyShiftDeg > 0 ? '+' : ''}${ant.skyShiftDeg}°` : '';
  if (!antState.drawMode) {
    antStatusBar.textContent =
      `Phase: ${ant.phase.toUpperCase()} · ${legLabel}${shiftLabel} · Outbound path ${ant.distOut.toFixed(1)} m · ` +
      `CPU4 phasor amplitude ${cxVec.distance.toFixed(2)} m (0 Cartesian coords stored).`;
  }

  // Render Central Complex Neural Oscilloscope
  renderCXScope(ant, cxVec);
}

function renderCXScope(ant, cxVec) {
  const W = cxScopeCanvas.width;
  const H = cxScopeCanvas.height;
  cxCtx.fillStyle = '#040610';
  cxCtx.fillRect(0, 0, W, H);

  // --- TOP LEFT: TB1 / Delta7 8-column Compass Ring Attractor ---
  const ringCx = 92, ringCy = 86, ringR = 54;
  cxCtx.font = '600 10.5px ui-monospace, Menlo, monospace';
  cxCtx.fillStyle = '#8b9ec0';
  cxCtx.fillText('TB1 / Δ7 Compass Ring', 18, 18);

  cxCtx.strokeStyle = 'rgba(110, 175, 255, 0.2)';
  cxCtx.lineWidth = 1.2;
  cxCtx.beginPath();
  cxCtx.arc(ringCx, ringCy, ringR, 0, Math.PI * 2);
  cxCtx.stroke();

  for (let i = 0; i < CX_COLS; i++) {
    const a = CX_ANGLES[i];
    const nx = ringCx + Math.cos(a) * ringR;
    const ny = ringCy - Math.sin(a) * ringR;
    const act = ant.tb1[i];
    cxCtx.fillStyle = `rgba(78, 226, 255, ${0.15 + 0.85 * act})`;
    cxCtx.beginPath();
    cxCtx.arc(nx, ny, 7 + 5 * act, 0, Math.PI * 2);
    cxCtx.fill();
    cxCtx.strokeStyle = '#4ee2ff';
    cxCtx.lineWidth = 1;
    cxCtx.stroke();
  }
  // Heading needle inside ring
  const hdx = Math.cos(ant.heading) * (ringR - 18);
  const hdy = -Math.sin(ant.heading) * (ringR - 18);
  cxCtx.strokeStyle = '#f4c56e';
  cxCtx.lineWidth = 2.4;
  cxCtx.beginPath();
  cxCtx.moveTo(ringCx, ringCy);
  cxCtx.lineTo(ringCx + hdx, ringCy + hdy);
  cxCtx.stroke();

  // --- TOP RIGHT: CPU4 Sinusoidal Vector Memory Wave ---
  const waveX = 182, waveY = 28, waveW = W - 198, waveH = 118;
  cxCtx.fillStyle = '#8b9ec0';
  cxCtx.fillText('CPU4 Sinusoidal Vector Memory (8 cols)', waveX, 18);

  const midWave = waveY + waveH / 2;
  cxCtx.strokeStyle = 'rgba(110, 175, 255, 0.18)';
  cxCtx.beginPath();
  cxCtx.moveTo(waveX, midWave);
  cxCtx.lineTo(waveX + waveW, midWave);
  cxCtx.stroke();

  const maxAmp = Math.max(
    2.0,
    cxVec.distance * 1.15,
    ant.foodPos ? Math.hypot(ant.foodPos.x, ant.foodPos.y) * 1.15 : 0
  );

  // Subtle dashed gold peak CPU4 sinusoid recorded at Feeder (so you can compare live decay vs feeder peak!)
  if (ant.foodPos) {
    const fDist = Math.hypot(ant.foodPos.x, ant.foodPos.y);
    const fBear = Math.atan2(ant.foodPos.y, ant.foodPos.x);
    cxCtx.save();
    cxCtx.setLineDash([4, 4]);
    cxCtx.strokeStyle = 'rgba(244, 197, 110, 0.48)';
    cxCtx.lineWidth = 1.5;
    cxCtx.beginPath();
    for (let px = 0; px <= waveW; px += 2) {
      const phi = (px / waveW) * 2 * Math.PI;
      const val = fDist * Math.cos(fBear - phi);
      const py = midWave - (val / maxAmp) * (waveH * 0.44);
      if (px === 0) cxCtx.moveTo(waveX + px, py);
      else cxCtx.lineTo(waveX + px, py);
    }
    cxCtx.stroke();
    cxCtx.restore();
  }

  // Smooth fitted live sinusoid (proving exact phasor encoding!)
  cxCtx.strokeStyle = 'rgba(82, 242, 166, 0.78)';
  cxCtx.lineWidth = 2;
  cxCtx.beginPath();
  for (let px = 0; px <= waveW; px += 2) {
    const phi = (px / waveW) * 2 * Math.PI;
    const val = cxVec.distance * Math.cos(cxVec.outboundBearing - phi);
    const py = midWave - (val / maxAmp) * (waveH * 0.44);
    if (px === 0) cxCtx.moveTo(waveX + px, py);
    else cxCtx.lineTo(waveX + px, py);
  }
  cxCtx.stroke();

  // 8 discrete CPU4 neuron column bars
  const colStep = waveW / CX_COLS;
  for (let i = 0; i < CX_COLS; i++) {
    const bx = waveX + (i + 0.5) * colStep;
    const val = ant.cpu4[i];
    const bh = (val / maxAmp) * (waveH * 0.44);
    cxCtx.fillStyle = val >= 0 ? '#52f2a6' : '#b68cff';
    if (bh >= 0) cxCtx.fillRect(bx - 6, midWave - bh, 12, bh);
    else cxCtx.fillRect(bx - 6, midWave, 12, -bh);

    cxCtx.fillStyle = '#7389ae';
    cxCtx.fillText(`C${i}`, bx - 6, waveY + waveH + 12);
  }

  // --- BOTTOM PANEL: CPU1 / PFL3 Left vs Right Phase-Shifted Steering ---
  const stX = 18, stY = 182, stW = W - 36, stH = 158;
  cxCtx.strokeStyle = 'rgba(110, 175, 255, 0.16)';
  cxCtx.strokeRect(stX, stY, stW, stH);

  cxCtx.fillStyle = '#8b9ec0';
  cxCtx.fillText('CPU1 / PFL3 Left (+90°) vs Right (−90°) Steering Comparator', stX + 10, stY + 18);

  const steerMidY = stY + 86;
  cxCtx.strokeStyle = 'rgba(110, 175, 255, 0.18)';
  cxCtx.beginPath();
  cxCtx.moveTo(stX + 12, steerMidY);
  cxCtx.lineTo(stX + stW - 12, steerMidY);
  cxCtx.stroke();

  const sScale = Math.max(2.0, cxVec.distance * 1.15);
  const slotW = (stW - 24) / CX_COLS;
  for (let i = 0; i < CX_COLS; i++) {
    const sx = stX + 12 + i * slotW + slotW * 0.16;
    const bw = slotW * 0.3;
    const hL = (ant.cpu1L[i] / sScale) * 46;
    const hR = (ant.cpu1R[i] / sScale) * 46;

    cxCtx.fillStyle = 'rgba(78, 226, 255, 0.82)';
    if (hL >= 0) cxCtx.fillRect(sx, steerMidY - hL, bw, hL);
    else cxCtx.fillRect(sx, steerMidY, bw, -hL);

    cxCtx.fillStyle = 'rgba(255, 156, 89, 0.88)';
    if (hR >= 0) cxCtx.fillRect(sx + bw + 3, steerMidY - hR, bw, hR);
    else cxCtx.fillRect(sx + bw + 3, steerMidY, bw, -hR);
  }

  // Net steering gauge at bottom of panel
  const gaugeY = stY + stH - 18;
  const gaugeMidX = stX + stW / 2;
  const normSteer = Math.max(-1, Math.min(1, ant.steerSignal / Math.max(1.0, cxVec.distance)));
  cxCtx.fillStyle = 'rgba(255,255,255,0.06)';
  cxCtx.fillRect(stX + 18, gaugeY - 5, stW - 36, 10);
  cxCtx.fillStyle = normSteer >= 0 ? '#52f2a6' : '#ff6e8a';
  const gw = normSteer * ((stW - 36) / 2);
  if (gw >= 0) cxCtx.fillRect(gaugeMidX, gaugeY - 5, gw, 10);
  else cxCtx.fillRect(gaugeMidX + gw, gaugeY - 5, -gw, 10);

  cxCtx.fillStyle = '#cad9f0';
  cxCtx.fillText('← TURN RIGHT', stX + 18, gaugeY - 9);
  cxCtx.fillText('TURN LEFT →', stX + stW - 92, gaugeY - 9);
}

// ============================================================================
// BENCH III: SCARABAEUS SATYRUS MILKY WAY PLANETARIUM (DACKE ET AL. 2013)
// ============================================================================
const milkyWayCanvas = document.getElementById('milkyWayCanvas');
const mwCtx = milkyWayCanvas.getContext('2d');
const beetleArenaCanvas = document.getElementById('beetleArenaCanvas');
const baCtx = beetleArenaCanvas.getContext('2d');
const snapshotCanvas = document.getElementById('snapshotCanvas');
const snapCtx = snapshotCanvas.getContext('2d');
const benchmarkCanvas = document.getElementById('benchmarkCanvas');
const benchCtx = benchmarkCanvas.getContext('2d');
const beetlePhaseTag = document.getElementById('beetlePhaseTag');
const beetleStatusBar = document.getElementById('beetleStatusBar');

const mwOffscreen = document.createElement('canvas');
mwOffscreen.width = 200;
mwOffscreen.height = 200;
const mwOffCtx = mwOffscreen.getContext('2d');

const beetleState = {
  conditionId: 'full',
  beetleEyeBlur: false,
  rotateMidRoll: false,
  cohortSeed: 900,
  cohortsCache: {},
  activeTrial: null,
  activeCohort: null,
  animStep: 0,
  danceTimer: 0, // 0..1 during 360 deg orientation dance
};

function computeAllBenchmarks() {
  for (const id of Object.keys(PLANETARIUM_CONDITIONS)) {
    beetleState.cohortsCache[id] = runPlanetariumCohort(id, 24, beetleState.cohortSeed);
  }
}

function selectPlanetariumCondition(condId, reseed = false) {
  beetleState.conditionId = condId;
  if (reseed) {
    beetleState.cohortSeed += 41;
    computeAllBenchmarks();
  }
  beetleState.activeCohort = beetleState.cohortsCache[condId];
  beetleState.activeTrial = simulateDungBeetleTrial(condId, {
    seed: beetleState.cohortSeed + 7,
    targetHeading: 0,
    midRollSkyShiftDeg: beetleState.rotateMidRoll ? 90 : 0,
  });
  beetleState.danceTimer = 0;
  beetleState.animStep = 0;
  renderBench3();
}

computeAllBenchmarks();
selectPlanetariumCondition('full');

document.querySelectorAll('#planetariumBtns .btn-chip').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#planetariumBtns .btn-chip').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    selectPlanetariumCondition(btn.dataset.cond);
  });
});

document.getElementById('chkBeetleBlur').addEventListener('change', (e) => {
  beetleState.beetleEyeBlur = e.target.checked;
  renderBench3();
});

document.getElementById('chkRotateMW').addEventListener('change', (e) => {
  beetleState.rotateMidRoll = e.target.checked;
  selectPlanetariumCondition(beetleState.conditionId);
});

document.getElementById('btnBeetleReplay').addEventListener('click', () => {
  beetleState.danceTimer = 0;
  beetleState.animStep = 0;
  renderBench3();
});

document.getElementById('btnBeetleCohort').addEventListener('click', () => {
  selectPlanetariumCondition(beetleState.conditionId, true);
});

function renderMilkyWayDome(skyRotationRad = 0) {
  const W = milkyWayCanvas.width;
  const H = milkyWayCanvas.height;
  const cx = W / 2, cy = H / 2, R = W * 0.44;
  const cond = PLANETARIUM_CONDITIONS[beetleState.conditionId];

  // Offscreen smooth Milky Way band rendering
  const oW = mwOffscreen.width, oH = mwOffscreen.height, oHalf = oW / 2;
  const img = mwOffCtx.createImageData(oW, oH);
  const data = img.data;

  for (let py = 0; py < oH; py++) {
    const ny = (oHalf - py) / oHalf;
    for (let px = 0; px < oW; px++) {
      const nx = (px - oHalf) / oHalf;
      const r = Math.hypot(nx, ny);
      const idx = (py * oW + px) * 4;
      if (r > 1.0) {
        data[idx + 3] = 0;
        continue;
      }
      const theta = 2 * Math.atan(r);
      const phi = wrapAngle2Pi(Math.atan2(nx, ny));
      let lum = cond.showMilkyWay ? milkyWayLuminance(theta, phi, skyRotationRad) : 0;
      if (!cond.showMilkyWay && !cond.showStars) {
        // Overcast dark gray cloud deck
        data[idx] = 20;
        data[idx + 1] = 23;
        data[idx + 2] = 32;
        data[idx + 3] = 255;
        continue;
      }
      // Subtle galactic indigo/silver-gold dust coloration
      const l = Math.min(1.4, lum);
      data[idx] = Math.min(255, 6 + 152 * Math.pow(l, 1.15));
      data[idx + 1] = Math.min(255, 10 + 168 * Math.pow(l, 1.05));
      data[idx + 2] = Math.min(255, 22 + 215 * Math.pow(l, 0.92));
      data[idx + 3] = 255;
    }
  }
  mwOffCtx.putImageData(img, 0, 0);

  mwCtx.fillStyle = '#03050d';
  mwCtx.fillRect(0, 0, W, H);

  mwCtx.save();
  mwCtx.beginPath();
  mwCtx.arc(cx, cy, R, 0, Math.PI * 2);
  mwCtx.clip();

  if (beetleState.beetleEyeBlur) {
    mwCtx.filter = 'blur(8px)';
  }
  mwCtx.drawImage(mwOffscreen, cx - R, cy - R, 2 * R, 2 * R);

  // Draw the 18 brightest southern-hemisphere stars
  if (cond.showStars) {
    for (const st of SOUTHERN_BRIGHT_STARS) {
      const theta = (90 - st.elevDeg) * DEG;
      const phi = st.azDeg * DEG + skyRotationRad;
      const rNorm = Math.tan(theta / 2);
      const sx = cx + R * rNorm * Math.sin(phi);
      const sy = cy - R * rNorm * Math.cos(phi);
      const brightness = Math.max(0.35, Math.min(1.0, (2.2 - st.mag) / 3.6));
      const rad = beetleState.beetleEyeBlur ? 2.2 : 1.4 + 2.4 * brightness;

      mwCtx.fillStyle = `rgba(240, 247, 255, ${beetleState.beetleEyeBlur ? brightness * 0.45 : brightness})`;
      mwCtx.beginPath();
      mwCtx.arc(sx, sy, rad, 0, Math.PI * 2);
      mwCtx.fill();

      if (!beetleState.beetleEyeBlur && st.mag < 0.2) {
        mwCtx.font = '500 9.5px ui-monospace, Menlo, monospace';
        mwCtx.textAlign = 'left';
        mwCtx.textBaseline = 'middle';
        mwCtx.fillStyle = 'rgba(205, 225, 255, 0.72)';
        mwCtx.fillText(st.name, sx + 7, sy);
      }
    }
  }
  mwCtx.restore();

  mwCtx.strokeStyle = 'rgba(110, 175, 255, 0.36)';
  mwCtx.lineWidth = 1.8;
  mwCtx.beginPath();
  mwCtx.arc(cx, cy, R, 0, Math.PI * 2);
  mwCtx.stroke();

  mwCtx.font = '600 10.5px ui-monospace, Menlo, monospace';
  mwCtx.fillStyle = '#8b9ec0';
  mwCtx.textAlign = 'center';
  mwCtx.fillText(
    beetleState.beetleEyeBlur ? 'Superposition Compound Eye (~5.5° Δρ)' : 'Human Sky View (−26.2° S)',
    cx,
    H - 8
  );
}

function renderBeetleArena() {
  const W = beetleArenaCanvas.width;
  const H = beetleArenaCanvas.height;
  const cx = W / 2, cy = H / 2, R = W * 0.42;
  const cohort = beetleState.activeCohort;
  const trial = beetleState.activeTrial;

  baCtx.fillStyle = '#040610';
  baCtx.fillRect(0, 0, W, H);

  // 1.0 m circular sand arena
  const arenaGrad = baCtx.createRadialGradient(cx, cy, 8, cx, cy, R);
  arenaGrad.addColorStop(0, '#131727');
  arenaGrad.addColorStop(1, '#080b16');
  baCtx.fillStyle = arenaGrad;
  baCtx.beginPath();
  baCtx.arc(cx, cy, R, 0, Math.PI * 2);
  baCtx.fill();

  baCtx.strokeStyle = 'rgba(244, 197, 110, 0.38)';
  baCtx.lineWidth = 2;
  baCtx.beginPath();
  baCtx.arc(cx, cy, R, 0, Math.PI * 2);
  baCtx.stroke();

  // Concentric 25cm ring
  baCtx.strokeStyle = 'rgba(110, 175, 255, 0.14)';
  baCtx.lineWidth = 1;
  baCtx.beginPath();
  baCtx.arc(cx, cy, R * 0.5, 0, Math.PI * 2);
  baCtx.stroke();

  // Draw all 24 faint cohort trails + exit rose-plot dots on rim
  const scale = R / 0.5; // arenaRadius = 0.5 m
  if (cohort) {
    for (const tr of cohort.trials) {
      baCtx.strokeStyle = 'rgba(78, 226, 255, 0.14)';
      baCtx.lineWidth = 1.1;
      baCtx.beginPath();
      for (let i = 0; i < tr.trail.length; i += 2) {
        const px = cx + tr.trail[i].x * scale;
        const py = cy - tr.trail[i].y * scale;
        if (i === 0) baCtx.moveTo(px, py);
        else baCtx.lineTo(px, py);
      }
      baCtx.stroke();

      // Exit heading tick on circular perimeter
      const ex = cx + Math.cos(tr.exitHeading) * (R + 6);
      const ey = cy - Math.sin(tr.exitHeading) * (R + 6);
      baCtx.fillStyle = 'rgba(82, 242, 166, 0.78)';
      baCtx.beginPath();
      baCtx.arc(ex, ey, 2.7, 0, Math.PI * 2);
      baCtx.fill();
    }

    // Rayleigh mean resultant vector arrow from center
    const rLen = cohort.R * R * 0.82;
    const aRad = cohort.meanAngleDeg * DEG;
    baCtx.strokeStyle = 'rgba(244, 197, 110, 0.48)';
    baCtx.lineWidth = 2.2;
    baCtx.setLineDash([4, 4]);
    baCtx.beginPath();
    baCtx.moveTo(cx, cy);
    baCtx.lineTo(cx + Math.cos(aRad) * rLen, cy - Math.sin(aRad) * rLen);
    baCtx.stroke();
    baCtx.setLineDash([]);
  }

  // Active animated beetle trajectory
  if (trial) {
    const idxMax = Math.min(trial.trail.length - 1, Math.floor(beetleState.animStep));
    baCtx.strokeStyle = '#52f2a6';
    baCtx.lineWidth = 2.6;
    baCtx.beginPath();
    for (let i = 0; i <= idxMax; i++) {
      const px = cx + trial.trail[i].x * scale;
      const py = cy - trial.trail[i].y * scale;
      if (i === 0) baCtx.moveTo(px, py);
      else baCtx.lineTo(px, py);
    }
    baCtx.stroke();

    // Beetle + dung ball sprite
    const cur = trial.trail[idxMax];
    const bx = cx + cur.x * scale;
    const by = cy - cur.y * scale;
    const prev = trial.trail[Math.max(0, idxMax - 1)];
    const heading =
      beetleState.danceTimer < 1
        ? beetleState.danceTimer * Math.PI * 2
        : Math.atan2(cur.y - prev.y, cur.x - prev.x);

    // Dung ball
    baCtx.fillStyle = '#c89b59';
    baCtx.beginPath();
    baCtx.arc(bx, by, 6.2, 0, Math.PI * 2);
    baCtx.fill();
    baCtx.strokeStyle = '#f4c56e';
    baCtx.lineWidth = 1.2;
    baCtx.stroke();

    // Beetle body (dancing atop ball or pushing behind)
    baCtx.save();
    baCtx.translate(bx, by);
    baCtx.rotate(-heading);
    baCtx.fillStyle = '#e7f4ff';
    const offset = beetleState.danceTimer < 1 ? 0 : -8.5;
    baCtx.beginPath();
    baCtx.ellipse(offset, 0, 5.2, 3.3, 0, 0, Math.PI * 2);
    baCtx.fill();
    baCtx.restore();

    beetlePhaseTag.textContent =
      beetleState.danceTimer < 1
        ? `Orientation Dance ${Math.round(beetleState.danceTimer * 360)}°`
        : idxMax >= trial.trail.length - 1
          ? `Exited in ${trial.exitTimeSec.toFixed(1)} s`
          : `Rolling · t = ${cur.t.toFixed(1)} s`;
  }

  baCtx.font = '600 10.5px ui-monospace, Menlo, monospace';
  baCtx.fillStyle = '#8b9ec0';
  baCtx.textAlign = 'center';
  baCtx.fillText('1.0 m Diameter Arena · Green dots = 24 exits', cx, H - 8);
}

function renderSnapshotAndBenchmarks() {
  const trial = beetleState.activeTrial;
  const cohort = beetleState.activeCohort;

  // --- Snapshot & Matched Filter Canvas ---
  const W = snapshotCanvas.width, H = snapshotCanvas.height;
  snapCtx.fillStyle = '#040610';
  snapCtx.fillRect(0, 0, W, H);

  const padL = 42, padR = 12;
  const plotW = W - padL - padR;

  snapCtx.font = '500 10.5px ui-monospace, Menlo, monospace';
  snapCtx.fillStyle = '#8b9ec0';
  snapCtx.fillText('360° Celestial Snapshot I(φ)  &  Matched-Filter Correlation C(Δφ)', padL, 14);

  if (trial) {
    // Top half: Azimuthal luminance profile I(phi)
    const prof = trial.snapshot;
    const maxP = Math.max(0.5, ...prof);
    snapCtx.strokeStyle = '#4ee2ff';
    snapCtx.lineWidth = 2;
    snapCtx.beginPath();
    for (let i = 0; i < prof.length; i++) {
      const x = padL + (i / (prof.length - 1)) * plotW;
      const y = 78 - (prof[i] / maxP) * 52;
      if (i === 0) snapCtx.moveTo(x, y);
      else snapCtx.lineTo(x, y);
    }
    snapCtx.stroke();
    snapCtx.fillStyle = '#4ee2ff';
    snapCtx.fillText('I(φ)', 8, 52);

    // Bottom half: Circular matched-filter correlation centered at Δφ = 0°
    const curve = trial.initialCurve;
    const midY = 128;
    snapCtx.strokeStyle = 'rgba(130, 175, 255, 0.2)';
    snapCtx.beginPath();
    snapCtx.moveTo(padL, midY);
    snapCtx.lineTo(W - padR, midY);
    snapCtx.stroke();

    snapCtx.strokeStyle = '#52f2a6';
    snapCtx.lineWidth = 2.2;
    snapCtx.beginPath();
    const n = curve.length;
    for (let k = 0; k < n; k++) {
      // Shift so 0 deg is at center (-180..+180)
      const idx = (k + n / 2) % n;
      const x = padL + (k / (n - 1)) * plotW;
      const y = midY - curve[idx] * 36;
      if (k === 0) snapCtx.moveTo(x, y);
      else snapCtx.lineTo(x, y);
    }
    snapCtx.stroke();

    snapCtx.fillStyle = '#52f2a6';
    snapCtx.fillText('C(Δφ)', 5, 130);
    snapCtx.fillStyle = '#7389ae';
    snapCtx.fillText('−180°', padL, H - 6);
    snapCtx.fillText('0° (Locked)', padL + plotW / 2 - 30, H - 6);
    snapCtx.fillText('+180°', W - padR - 32, H - 6);
  }

  // --- 4-Condition Benchmark Canvas ---
  const bW = benchmarkCanvas.width, bH = benchmarkCanvas.height;
  benchCtx.fillStyle = '#040610';
  benchCtx.fillRect(0, 0, bW, bH);

  benchCtx.font = '500 10.5px ui-monospace, Menlo, monospace';
  benchCtx.fillStyle = '#8b9ec0';
  benchCtx.fillText('Median Exit Time (s) — Simulated (n=24) vs. Dacke et al. (2013)', 12, 16);

  const condOrder = ['full', 'milkyWayOnly', 'stars18', 'overcast'];
  const shortNames = {
    full: 'Full + MW',
    milkyWayOnly: 'MW Only',
    stars18: '18 Stars',
    overcast: 'Overcast',
  };
  const colors = {
    full: '#52f2a6',
    milkyWayOnly: '#4ee2ff',
    stars18: '#f4c56e',
    overcast: '#ff6e8a',
  };

  const maxSec = 175;
  const barX0 = 92;
  const barMaxW = bW - barX0 - 76;

  condOrder.forEach((id, i) => {
    const c = beetleState.cohortsCache[id];
    const pub = PLANETARIUM_CONDITIONS[id].publishedMedianSec;
    const y = 30 + i * 29;
    const isSel = id === beetleState.conditionId;

    benchCtx.fillStyle = isSel ? '#ffffff' : '#96a9c8';
    benchCtx.fillText(shortNames[id], 12, y + 14);

    // Simulated bar
    const simW = Math.min(barMaxW, (c.medianTimeSec / maxSec) * barMaxW);
    benchCtx.fillStyle = colors[id];
    benchCtx.globalAlpha = isSel ? 0.95 : 0.52;
    benchCtx.fillRect(barX0, y + 2, simW, 16);
    benchCtx.globalAlpha = 1;

    // Published Dacke 2013 vertical diamond/tick marker
    const pubX = barX0 + Math.min(barMaxW, (pub / maxSec) * barMaxW);
    benchCtx.strokeStyle = '#ffffff';
    benchCtx.lineWidth = 2;
    benchCtx.beginPath();
    benchCtx.moveTo(pubX, y);
    benchCtx.lineTo(pubX, y + 20);
    benchCtx.stroke();

    benchCtx.fillStyle = '#dce8fa';
    benchCtx.fillText(`${c.medianTimeSec.toFixed(0)}s (R=${c.R.toFixed(2)})`, barX0 + simW + 6, y + 14);
  });

  benchCtx.fillStyle = '#7c93b8';
  benchCtx.fillText('White tick = Dacke et al. (2013) published benchmark', 12, bH - 6);

  // Metrics update
  if (cohort && trial) {
    document.getElementById('mBeetleTime').textContent = `${cohort.medianTimeSec.toFixed(1)} s`;
    document.getElementById('mBeetleR').textContent = `${cohort.R.toFixed(3)} (p=${cohort.rayleighP < 1e-4 ? '<1e-4' : cohort.rayleighP.toFixed(3)})`;
    document.getElementById('mBeetleStraight').textContent = `${(cohort.meanStraightness * 100).toFixed(1)}%`;
    document.getElementById('mBeetleSnr').textContent = `${(trial.snr * 100).toFixed(1)}%`;

    const condLabel = PLANETARIUM_CONDITIONS[beetleState.conditionId].label;
    beetleStatusBar.textContent =
      `Condition: ${condLabel}${beetleState.rotateMidRoll ? ' (+90° mid-roll sky rotation!)' : ''} · ` +
      `24-beetle median exit ${cohort.medianTimeSec.toFixed(1)} s · Rayleigh R = ${cohort.R.toFixed(2)}.`;
  }
}

function renderBench3() {
  const trial = beetleState.activeTrial;
  let activeSkyRot = 0;
  if (beetleState.rotateMidRoll && trial) {
    const idx = Math.min(trial.trail.length - 1, Math.floor(beetleState.animStep));
    const cur = trial.trail[idx];
    if (Math.hypot(cur.x, cur.y) > 0.21) activeSkyRot = 90 * DEG;
  }
  renderMilkyWayDome(activeSkyRot);
  renderBeetleArena();
  renderSnapshotAndBenchmarks();
}

// ============================================================================
// MAIN ANIMATION LOOP (AUTO-PAUSES WHEN TAB HIDDEN)
// ============================================================================
let lastTs = 0;
function tick(ts) {
  requestAnimationFrame(tick);
  if (isPageHidden) {
    lastTs = ts;
    return;
  }
  const dtFrame = Math.min(0.05, (ts - lastTs) / 1000 || 0.016);
  lastTs = ts;

  if (activeBench === 'bench2' && antState.playing && !antState.drawMode) {
    // Advance ant ~3 steps per frame for crisp smooth pacing
    for (let k = 0; k < 2; k++) {
      if (antState.ant.searchTrail.length < 480) {
        antState.ant.step(0.08, 22);
      }
    }
    renderBench2();
  } else if (activeBench === 'bench3' && beetleState.activeTrial) {
    if (beetleState.danceTimer < 1) {
      beetleState.danceTimer = Math.min(1, beetleState.danceTimer + dtFrame * 0.9);
      renderBeetleArena();
    } else if (beetleState.animStep < beetleState.activeTrial.trail.length - 1) {
      const prevIdx = Math.floor(beetleState.animStep);
      beetleState.animStep = Math.min(
        beetleState.activeTrial.trail.length - 1,
        beetleState.animStep + dtFrame * 42
      );
      // Only re-render Milky Way dome if mid-roll sky shift just crossed threshold
      const curIdx = Math.floor(beetleState.animStep);
      if (beetleState.rotateMidRoll && curIdx !== prevIdx) {
        const cur = beetleState.activeTrial.trail[curIdx];
        const prev = beetleState.activeTrial.trail[prevIdx];
        if (Math.hypot(prev.x, prev.y) <= 0.21 && Math.hypot(cur.x, cur.y) > 0.21) {
          renderMilkyWayDome(90 * DEG);
        }
      }
      renderBeetleArena();
    }
  }
}

// Initial render
syncSkyControls();
renderBench1();
renderBench2();
renderBench3();
requestAnimationFrame(tick);
