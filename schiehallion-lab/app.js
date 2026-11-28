// app.js — Schiehallion 1774: Weighing the Earth & Inventing Contour Lines
import {
  TerrainField,
  TERRAIN_PRESETS,
  DEFAULT_STATIONS,
  MASKELYNE_STARS,
  PLAYFAIR_PRESETS,
  HUTTON_BASE_ELEV,
  HUTTON_OBSERVED_ARCSEC,
  MASKELYNE_GEODETIC_ARCSEC,
  METERS_PER_ARCSEC_LAT,
  TRUE_EARTH_DENSITY,
  computeHuttonRingIntegral,
  computeCartesianGravityIntegral,
  solveEarthDensityFromExperiment,
  extractContours,
  generateSurveyStakes,
  interpolateFromStakes,
  rockPropertiesAt,
  computePlayfairInhomogeneousIntegral,
  solveRequiredCoreDensity,
} from './schiehallion_math.js';

// ============================================================================
// GLOBAL STATE
// ============================================================================
const state = {
  activeBench: 'bench1',
  terrain: new TerrainField('schiehallion', 85, 2600),
  stations: {
    north: { ...DEFAULT_STATIONS.north },
    south: { ...DEFAULT_STATIONS.south },
  },
  // Bench I
  viewMode: 'honeycomb', // 'stakes' | 'contours' | 'honeycomb'
  toolMode: 'stations',  // 'stations' | 'raise' | 'carve'
  ringFocus: 'north',    // 'north' | 'south' | 'both'
  useStakesInterp: false,
  stakeCount: 100,
  numRings: 20,
  sectorsPerQuad: 12,
  reliefYaw: -0.58,
  stakesCache: null,
  interpTerrain: null,
  // Cached Bench I results
  huttonNorth: null,
  huttonSouth: null,
  cartDiffPct: 0.99,
  experimentResult: null,
  // Bench II
  starIdx: 0,
  exag: 2400,
  obsStation: 'north',
  micrometer: 0,
  observations: [],
  eyepiecePhase: 0,
  // Bench III
  playfairKey: 'playfairVert',
  dipDeg: 85,
  rhoQuartzite: 2.64,
  rhoSchist: 2.83,
  rhoLimestone: 2.77,
  regionalFactor: 1.0,
  mantleDensity: 3.60,
  coreRadiusFrac: 0.545,
  playfairResult: null,
};

// DPR helper for razor-sharp engraving canvases
function prepCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Number(canvas.getAttribute('width'));
  const h = Number(canvas.getAttribute('height'));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function activeField() {
  if (state.useStakesInterp && state.interpTerrain) return state.interpTerrain;
  return state.terrain;
}

function rebuildStakesAndInterp() {
  state.stakesCache = generateSurveyStakes(state.terrain, state.stakeCount, 1774);
  if (state.useStakesInterp) {
    const tf = new TerrainField(state.terrain.presetId, 55, state.terrain.halfSpan);
    tf.grid = interpolateFromStakes(state.stakesCache, 55, state.terrain.halfSpan);
    state.interpTerrain = tf;
  }
}

function recomputeBench1(includeCartesian = true) {
  const field = activeField();
  const hFn = (x, y) => field.sample(x, y);
  const opts = {
    numRings: state.numRings,
    sectorsPerQuad: state.sectorsPerQuad,
    collectCells: true,
  };
  state.huttonNorth = computeHuttonRingIntegral(hFn, state.stations.north, opts);
  state.huttonSouth = computeHuttonRingIntegral(hFn, state.stations.south, opts);
  state.experimentResult = solveEarthDensityFromExperiment(
    state.huttonNorth.Iy,
    state.huttonSouth.Iy,
    HUTTON_OBSERVED_ARCSEC,
    2.50
  );

  if (includeCartesian) {
    const cN = computeCartesianGravityIntegral(hFn, state.stations.north, { gridN: 90 });
    const cS = computeCartesianGravityIntegral(hFn, state.stations.south, { gridN: 90 });
    const cComb = (-cN.Iy) + cS.Iy;
    const hComb = state.experimentResult.I_combined;
    state.cartDiffPct = cComb > 1 ? (Math.abs(hComb - cComb) / cComb) * 100 : 0;
  }

  updateBench1Ledger();
}

function updateBench1Ledger() {
  const r = state.experimentResult;
  const stats = activeField().stats();
  document.getElementById('hdr-ratio').textContent = isFinite(r.equalDensityRatio)
    ? Math.round(r.equalDensityRatio).toLocaleString('en-US')
    : '∞';
  document.getElementById('hdr-rho').textContent = `${r.impliedEarthDensity.toFixed(2)} g/cm³`;

  document.getElementById('m-ratio').textContent = isFinite(r.equalDensityRatio)
    ? Math.round(r.equalDensityRatio).toLocaleString('en-US')
    : '∞';
  document.getElementById('m-ratio-note').textContent = `Hutton 1778: 9,933 (${r.equalDensityArcsec.toFixed(2)}″ eq.)`;
  document.getElementById('m-rho').textContent = `${r.impliedEarthDensity.toFixed(2)} g/cm³`;
  document.getElementById('m-int').textContent = `${Math.round(r.I_combined).toLocaleString('en-US')} m`;
  document.getElementById('m-int-split').textContent =
    `North ${Math.round(state.huttonNorth.Iy)} m · South +${Math.round(state.huttonSouth.Iy)} m`;
  document.getElementById('m-conv').textContent = `${state.cartDiffPct.toFixed(2)}%`;
  document.getElementById('m-cells').textContent =
    `${state.huttonNorth.totalCells} honeycomb prisms · 0 singularity`;

  const presetName = TERRAIN_PRESETS[state.terrain.presetId]?.name || 'Custom Ridge';
  const srcTag = state.useStakesInterp ? `TPS(${state.stakeCount} stakes)` : 'True DEM';
  document.getElementById('map-badge').textContent =
    `${presetName} · ${Math.round(stats.maxZ)} m · ${state.numRings} Rings × ${state.sectorsPerQuad} sin(φ) · ${srcTag}`;
  document.getElementById('relief-badge').textContent =
    `Summit ${Math.round(stats.maxZ)} m · Relief ${Math.round(stats.maxZ - HUTTON_BASE_ELEV)} m · Vol ${stats.volumeKm3.toFixed(2)} km³`;
}

// ============================================================================
// BENCH I RENDERER: COPPERPLATE TOPOGRAPHIC MAP & HONEYCOMB GRAVITY RINGS
// ============================================================================
function worldToMap(x, y, w, h, halfSpan) {
  // Fit [-halfSpan, halfSpan] cleanly inside canvas with slight framing margin
  const padX = 28;
  const padY = 22;
  const plotW = w - 2 * padX;
  const plotH = h - 2 * padY;
  const scale = Math.min(plotW / (2 * halfSpan), plotH / (2 * halfSpan * 0.72));
  const cx = w * 0.5;
  const cy = h * 0.5;
  return [cx + x * scale, cy - y * scale, scale];
}

function mapToWorld(px, py, w, h, halfSpan) {
  const padX = 28;
  const padY = 22;
  const plotW = w - 2 * padX;
  const plotH = h - 2 * padY;
  const scale = Math.min(plotW / (2 * halfSpan), plotH / (2 * halfSpan * 0.72));
  const cx = w * 0.5;
  const cy = h * 0.5;
  return [(px - cx) / scale, (cy - py) / scale];
}

function renderMapCanvas() {
  const canvas = document.getElementById('mapCanvas');
  const { ctx, w, h } = prepCanvas(canvas);
  const field = activeField();
  const halfSpan = field.halfSpan;
  const [, , scale] = worldToMap(0, 0, w, h, halfSpan);

  // 1. Copperplate hypsometric parchment hillshade (fast downsampled image buffer)
  const bw = 185;
  const bh = 123;
  const off = document.createElement('canvas');
  off.width = bw;
  off.height = bh;
  const octx = off.getContext('2d');
  const img = octx.createImageData(bw, bh);
  const data = img.data;

  for (let py = 0; py < bh; py++) {
    const sy = ((py + 0.5) / bh) * h;
    for (let px = 0; px < bw; px++) {
      const sx = ((px + 0.5) / bw) * w;
      const [wx, wy] = mapToWorld(sx, sy, w, h, halfSpan);
      const z = field.sample(wx, wy);
      const dzdx = (field.sample(wx + 45, wy) - field.sample(wx - 45, wy)) / 90;
      const dzdy = (field.sample(wx, wy + 45) - field.sample(wx, wy - 45)) / 90;

      // NW copperplate illumination
      const nx = -dzdx * 1.45;
      const ny = -dzdy * 1.45;
      const nz = 1;
      const nLen = Math.hypot(nx, ny, nz);
      const dot = (nx * -0.55 + ny * 0.62 + nz * 0.56) / nLen;
      const shade = 0.80 + 0.28 * Math.max(-0.4, Math.min(0.65, dot - 0.35));

      const t = Math.max(0, Math.min(1, (z - HUTTON_BASE_ELEV) / 760));
      // Warm rag-paper hypsometric ramp: moorland parchment -> olive-tan slopes -> bright quartzite ridge
      let r, g, b;
      if (t < 0.45) {
        const u = t / 0.45;
        r = 242 - 14 * u;
        g = 235 - 19 * u;
        b = 216 - 28 * u;
      } else if (t < 0.82) {
        const u = (t - 0.45) / 0.37;
        r = 228 - 10 * u;
        g = 216 - 17 * u;
        b = 188 - 22 * u;
      } else {
        const u = (t - 0.82) / 0.18;
        r = 218 + 20 * u;
        g = 199 + 30 * u;
        b = 166 + 44 * u;
      }
      const idx = (py * bw + px) * 4;
      data[idx] = Math.max(0, Math.min(255, r * shade));
      data[idx + 1] = Math.max(0, Math.min(255, g * shade));
      data[idx + 2] = Math.max(0, Math.min(255, b * shade));
      data[idx + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, w, h);

  // Subtle cartographic graticule (500 m ticks)
  ctx.strokeStyle = 'rgba(120, 102, 74, 0.16)';
  ctx.lineWidth = 0.8;
  for (let gx = -2500; gx <= 2500; gx += 500) {
    const [x0, y0] = worldToMap(gx, -2200, w, h, halfSpan);
    const [x1, y1] = worldToMap(gx, 2200, w, h, halfSpan);
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  }
  for (let gy = -2000; gy <= 2000; gy += 500) {
    const [x0, y0] = worldToMap(-2600, gy, w, h, halfSpan);
    const [x1, y1] = worldToMap(2600, gy, w, h, halfSpan);
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  }

  // 2. Hutton's Honeycomb Gravity Rings (if viewMode === 'honeycomb')
  if (state.viewMode === 'honeycomb') {
    const drawHoneycomb = (res, sign) => {
      if (!res || !res.cells) return;
      const [ox, oy] = worldToMap(res.station.x, res.station.y, w, h, halfSpan);
      const maxPull = Math.max(1e-6, res.maxAbsIy);

      for (const cell of res.cells) {
        const inward = sign * cell.Iy; // positive = pulls toward mountain!
        const norm = Math.min(1, Math.abs(inward) / (maxPull * 0.78));
        if (norm > 0.03) {
          // Canvas angles: phi=0 is North (-pi/2 in canvas), increasing clockwise!
          const a1 = cell.phi1 - Math.PI / 2;
          const a2 = cell.phi2 - Math.PI / 2;
          ctx.beginPath();
          ctx.arc(ox, oy, cell.r2 * scale, a1, a2, false);
          ctx.arc(ox, oy, cell.r1 * scale, a2, a1, true);
          ctx.closePath();
          if (inward >= 0) {
            ctx.fillStyle = `rgba(181, 58, 39, ${(0.08 + 0.44 * Math.pow(norm, 0.72)).toFixed(3)})`;
          } else {
            ctx.fillStyle = `rgba(29, 79, 115, ${(0.06 + 0.28 * Math.pow(norm, 0.75)).toFixed(3)})`;
          }
          ctx.fill();
        }
      }

      // Draw crisp brass concentric rings & equal-sin(phi) radial rays
      ctx.strokeStyle = 'rgba(130, 90, 26, 0.34)';
      ctx.lineWidth = 0.75;
      for (let i = 0; i < res.radii.length; i++) {
        ctx.beginPath();
        ctx.arc(ox, oy, res.radii[i] * scale, 0, Math.PI * 2);
        ctx.stroke();
      }
      const rIn = res.radii[0] * scale;
      const rOut = res.radii[res.radii.length - 1] * scale;
      for (let i = 0; i < res.phis.length - 1; i++) {
        const a = res.phis[i] - Math.PI / 2;
        ctx.beginPath();
        ctx.moveTo(ox + rIn * Math.cos(a), oy + rIn * Math.sin(a));
        ctx.lineTo(ox + rOut * Math.cos(a), oy + rOut * Math.sin(a));
        ctx.stroke();
      }
    };

    if (state.ringFocus === 'north' || state.ringFocus === 'both') drawHoneycomb(state.huttonNorth, -1);
    if (state.ringFocus === 'south' || state.ringFocus === 'both') drawHoneycomb(state.huttonSouth, +1);
  }

  // 3. Hutton's "Faint Lines" (Marching Squares Contours) — shown in modes 2 & 3
  if (state.viewMode !== 'stakes') {
    const levels = [];
    for (let lv = 400; lv <= 1500; lv += 50) levels.push(lv);
    const contours = extractContours(field.grid, field.gridN, field.halfSpan, levels);

    for (const c of contours) {
      if (!c.segments.length) continue;
      const isMajor = c.level % 100 === 0;
      ctx.strokeStyle = isMajor ? 'rgba(24, 68, 102, 0.84)' : 'rgba(29, 79, 115, 0.38)';
      ctx.lineWidth = isMajor ? 1.45 : 0.75;
      ctx.beginPath();
      for (const seg of c.segments) {
        const [x0, y0] = worldToMap(seg[0], seg[1], w, h, halfSpan);
        const [x1, y1] = worldToMap(seg[2], seg[3], w, h, halfSpan);
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
      }
      ctx.stroke();

      // Label major contour every 200 m on the eastern flank
      if (c.level % 200 === 0 && c.segments.length > 6) {
        let best = c.segments[0];
        let bestScore = -Infinity;
        for (const seg of c.segments) {
          const mx = 0.5 * (seg[0] + seg[2]);
          const my = 0.5 * (seg[1] + seg[3]);
          const sc = mx - Math.abs(my) * 0.4;
          if (sc > bestScore) { bestScore = sc; best = seg; }
        }
        const [lx, ly] = worldToMap(0.5 * (best[0] + best[2]), 0.5 * (best[1] + best[3]), w, h, halfSpan);
        ctx.font = '600 9.5px "SFMono-Regular", Menlo, monospace';
        ctx.fillStyle = 'rgba(250, 246, 236, 0.85)';
        ctx.fillRect(lx - 15, ly - 6, 30, 11);
        ctx.fillStyle = '#184466';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(`${c.level}m`, lx, ly);
      }
    }
  }

  // 4. Sparse 1774 Survey Stakes (in Mode 1 OR whenever TPS-from-Stakes is enabled)
  if (state.viewMode === 'stakes' || state.useStakesInterp) {
    if (!state.stakesCache) rebuildStakesAndInterp();
    const showNumbers = state.viewMode === 'stakes';
    ctx.font = '600 8.5px "SFMono-Regular", Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    for (let i = 0; i < state.stakesCache.length; i++) {
      const st = state.stakesCache[i];
      const [px, py] = worldToMap(st.x, st.y, w, h, halfSpan);
      if (px < 12 || px > w - 12 || py < 12 || py > h - 12) continue;
      ctx.fillStyle = '#faf6ec';
      ctx.beginPath(); ctx.arc(px, py, showNumbers ? 3.2 : 2.3, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#3b2b1d';
      ctx.lineWidth = 1.1;
      ctx.stroke();
      ctx.fillStyle = '#b53a27';
      ctx.beginPath(); ctx.arc(px, py, 1.2, 0, Math.PI * 2); ctx.fill();
      if (showNumbers && i % 2 === 0) {
        ctx.fillStyle = 'rgba(34, 27, 20, 0.82)';
        ctx.fillText(`${Math.round(st.z)}`, px + 4.5, py);
      }
    }
  }

  // 5. Geodetic Baseline connecting North & South Observatories
  const [nx, ny] = worldToMap(state.stations.north.x, state.stations.north.y, w, h, halfSpan);
  const [sx, sy] = worldToMap(state.stations.south.x, state.stations.south.y, w, h, halfSpan);
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = 'rgba(40, 106, 89, 0.78)';
  ctx.lineWidth = 1.4;
  ctx.beginPath(); ctx.moveTo(nx, ny); ctx.lineTo(sx, sy); ctx.stroke();
  ctx.restore();

  // Summit Benchmark triangle (label cleanly on the West side so it never overlaps East contour labels!)
  const [sumX, sumY] = worldToMap(0, 0, w, h, halfSpan);
  const sumZ = Math.round(field.sample(0, 0));
  ctx.fillStyle = '#221b14';
  ctx.beginPath();
  ctx.moveTo(sumX, sumY - 6);
  ctx.lineTo(sumX - 5, sumY + 4);
  ctx.lineTo(sumX + 5, sumY + 4);
  ctx.closePath();
  ctx.fill();
  ctx.font = '700 10px Georgia, serif';
  const sumTxt = `▲ ${sumZ} m`;
  const sumTw = ctx.measureText(sumTxt).width + 10;
  ctx.fillStyle = 'rgba(250, 246, 236, 0.92)';
  ctx.strokeStyle = 'rgba(111, 92, 65, 0.55)';
  ctx.lineWidth = 0.9;
  ctx.fillRect(sumX - sumTw - 8, sumY - 8, sumTw, 15);
  ctx.strokeRect(sumX - sumTw - 8, sumY - 8, sumTw, 15);
  ctx.fillStyle = '#221b14';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  ctx.fillText(sumTxt, sumX - 13, sumY);

  // 6. North & South Observatory Pins + Plumb-Bob Pull Vectors
  const drawStation = (st, label, res) => {
    const [px, py] = worldToMap(st.x, st.y, w, h, halfSpan);
    // Gravity pull arrow (scaled visually from Iy, Ix)
    const pullMag = Math.hypot(res.Ix, res.Iy);
    if (pullMag > 20) {
      const len = Math.min(54, Math.max(18, pullMag * 0.03));
      const ux = res.Ix / pullMag;
      const uy = -res.Iy / pullMag; // canvas y points down
      const ax = px + ux * len;
      const ay = py + uy * len;
      ctx.strokeStyle = '#b53a27';
      ctx.lineWidth = 2.4;
      ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(ax, ay); ctx.stroke();
      const ang = Math.atan2(ay - py, ax - px);
      ctx.fillStyle = '#b53a27';
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(ax - 8 * Math.cos(ang - 0.42), ay - 8 * Math.sin(ang - 0.42));
      ctx.lineTo(ax - 8 * Math.cos(ang + 0.42), ay - 8 * Math.sin(ang + 0.42));
      ctx.closePath();
      ctx.fill();
    }

    // Station badge
    ctx.fillStyle = '#faf6ec';
    ctx.beginPath(); ctx.arc(px, py, 9.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#b53a27';
    ctx.lineWidth = 2.2;
    ctx.stroke();
    ctx.fillStyle = '#b53a27';
    ctx.font = '700 10px Georgia, serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, px, py + 0.5);

    const tag = label === 'N' ? 'North Hut' : 'South Hut';
    const tagY = label === 'N' ? py - 17 : py + 17;
    ctx.font = '700 10px Georgia, serif';
    const tw = ctx.measureText(tag).width + 10;
    ctx.fillStyle = 'rgba(250, 246, 236, 0.92)';
    ctx.strokeStyle = 'rgba(181, 58, 39, 0.5)';
    ctx.lineWidth = 1;
    ctx.fillRect(px - tw / 2, tagY - 7.5, tw, 15);
    ctx.strokeRect(px - tw / 2, tagY - 7.5, tw, 15);
    ctx.fillStyle = '#221b14';
    ctx.fillText(tag, px, tagY + 0.5);
  };

  drawStation(state.stations.north, 'N', state.huttonNorth);
  drawStation(state.stations.south, 'S', state.huttonSouth);

  // 7. Engraved Scale Bar (0 - 1,000 m with clean tick spacing) & Compass Rose
  const barPx = 1000 * scale;
  const bx = 18;
  const by = h - 22;
  ctx.fillStyle = 'rgba(250, 246, 236, 0.92)';
  ctx.fillRect(bx - 6, by - 16, barPx + 18, 24);
  ctx.strokeStyle = '#221b14';
  ctx.lineWidth = 1.2;
  ctx.strokeRect(bx, by - 4, barPx, 5);
  ctx.fillStyle = '#221b14';
  ctx.fillRect(bx, by - 4, barPx * 0.5, 5);
  ctx.font = '600 9px "SFMono-Regular", Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillText('0', bx, by - 10);
  ctx.textAlign = 'right';
  ctx.fillText('1 km', bx + barPx, by - 10);

  // Compass Rose (top right)
  const rx = w - 34;
  const ry = 38;
  ctx.save();
  ctx.translate(rx, ry);
  ctx.fillStyle = 'rgba(250, 246, 236, 0.88)';
  ctx.beginPath(); ctx.arc(0, 0, 20, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = '#9f8b69';
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = '#b53a27';
  ctx.beginPath(); ctx.moveTo(0, -15); ctx.lineTo(4, 0); ctx.lineTo(-4, 0); ctx.closePath(); ctx.fill();
  ctx.fillStyle = '#5f5040';
  ctx.beginPath(); ctx.moveTo(0, 15); ctx.lineTo(4, 0); ctx.lineTo(-4, 0); ctx.closePath(); ctx.fill();
  ctx.font = '700 9px Georgia, serif';
  ctx.fillStyle = '#221b14';
  ctx.textAlign = 'center';
  ctx.fillText('N', 0, -21);
  ctx.restore();

  // Outer copperplate double border
  ctx.strokeStyle = '#6f5c41';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(3, 3, w - 6, h - 6);
}

// ============================================================================
// BENCH I RIGHT: 2.5D ISOMETRIC CONTOUR STACK & PLUMB-BOB CUTAWAY
// ============================================================================
function renderReliefCanvas() {
  const canvas = document.getElementById('reliefCanvas');
  const { ctx, w, h } = prepCanvas(canvas);
  const field = activeField();

  ctx.fillStyle = '#f5efe2';
  ctx.fillRect(0, 0, w, h);

  const cosY = Math.cos(state.reliefYaw);
  const sinY = Math.sin(state.reliefYaw);
  const pitch = 0.52;
  const cosP = Math.cos(pitch);
  const sinP = Math.sin(pitch);

  const proj = (x, y, z) => {
    const xr = x * cosY - y * sinY;
    const yr = x * sinY + y * cosY;
    const zScale = (z - HUTTON_BASE_ELEV) * 1.45;
    const sx = w * 0.5 + xr * 0.095;
    const sy = h * 0.72 - (yr * sinP * 0.088 + zScale * cosP * 0.13);
    return [sx, sy, yr];
  };

  // Base datum diamond
  const span = 2100;
  const corners = [
    proj(-span, -span * 0.75, HUTTON_BASE_ELEV),
    proj(span, -span * 0.75, HUTTON_BASE_ELEV),
    proj(span, span * 0.75, HUTTON_BASE_ELEV),
    proj(-span, span * 0.75, HUTTON_BASE_ELEV),
  ];
  ctx.fillStyle = '#ebe1cc';
  ctx.strokeStyle = '#b4a383';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(corners[0][0], corners[0][1]);
  for (let i = 1; i < 4; i++) ctx.lineTo(corners[i][0], corners[i][1]);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Draw stacked horizontal contour slices ("Hutton's basaltine slices") from bottom to top!
  const levels = [380, 440, 500, 560, 620, 680, 740, 800, 860, 920, 980, 1040];
  const contours = extractContours(field.grid, field.gridN, field.halfSpan, levels);

  for (let li = 0; li < contours.length; li++) {
    const c = contours[li];
    if (!c.segments.length) continue;
    const t = li / (contours.length - 1);
    ctx.strokeStyle = li % 2 === 0
      ? `rgba(29, 79, 115, ${(0.38 + 0.52 * t).toFixed(2)})`
      : `rgba(110, 85, 56, ${(0.28 + 0.42 * t).toFixed(2)})`;
    ctx.lineWidth = li % 2 === 0 ? 1.4 : 0.85;
    ctx.beginPath();
    for (const seg of c.segments) {
      const [x0, y0] = proj(seg[0], seg[1], c.level);
      const [x1, y1] = proj(seg[2], seg[3], c.level);
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
    }
    ctx.stroke();
  }

  // Highlight N-S meridian terrain spine through the observatories
  ctx.strokeStyle = 'rgba(40, 106, 89, 0.9)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let y = -1800; y <= 1800; y += 60) {
    const x = 70;
    const z = field.sample(x, y);
    const [px, py] = proj(x, y, z);
    if (y === -1800) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();

  // Draw North & South Observatories with exaggerated hanging plumb-bobs!
  const drawPlumb = (st, label, res) => {
    const z = field.sample(st.x, st.y);
    const [bx, by] = proj(st.x, st.y, z);
    const [tx, ty] = proj(st.x, st.y, z + 380); // Wooden hut tripod top

    // Tripod & true vertical
    ctx.strokeStyle = '#5f5040';
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(bx - 6, by + 2); ctx.lineTo(tx, ty); ctx.lineTo(bx + 6, by + 2); ctx.stroke();

    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = '#1d4f73';
    ctx.lineWidth = 1.1;
    ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(bx, by); ctx.stroke();
    ctx.restore();

    // Deflected plumb bob tilted inward along gravity pull vector!
    const pullSignY = Math.sign(res.Iy || (label === 'N' ? -1 : 1));
    const pullMag = Math.min(1.6, Math.abs(res.Iy) / 1300);
    const [dx, dy] = proj(st.x, st.y + pullSignY * 260 * pullMag, z + 20);
    ctx.strokeStyle = '#b53a27';
    ctx.lineWidth = 2.1;
    ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(dx, dy); ctx.stroke();
    ctx.fillStyle = '#b53a27';
    ctx.beginPath(); ctx.arc(dx, dy, 3.8, 0, Math.PI * 2); ctx.fill();

    ctx.font = '700 10px Georgia, serif';
    ctx.fillStyle = '#221b14';
    ctx.textAlign = 'center';
    ctx.fillText(label === 'N' ? 'N Hut' : 'S Hut', tx, ty - 7);
  };

  drawPlumb(state.stations.north, 'N', state.huttonNorth);
  drawPlumb(state.stations.south, 'S', state.huttonSouth);

  ctx.strokeStyle = '#8d795a';
  ctx.lineWidth = 1;
  ctx.strokeRect(2, 2, w - 4, h - 4);
}

// ============================================================================
// BENCH II: MASKELYNE'S 1774 BRASS ZENITH SECTOR & STAR TRANSIT LAB
// ============================================================================
function getCurrentBench2Stats() {
  if (state.observations.length === 0) {
    // Baseline Maskelyne 1774 published campaign
    return {
      meanTheta: HUTTON_OBSERVED_ARCSEC,
      stdErr: 0.19,
      count: 43,
      isBaseline: true,
    };
  }
  const vals = state.observations.map((o) => o.theta);
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
  let varSum = 0;
  for (const v of vals) varSum += (v - mean) ** 2;
  const sd = vals.length > 1 ? Math.sqrt(varSum / (vals.length - 1)) : 0.45;
  return {
    meanTheta: mean,
    stdErr: sd / Math.sqrt(vals.length),
    count: vals.length,
    isBaseline: false,
  };
}

function updateBench2Metrics() {
  const s = getCurrentBench2Stats();
  const res = solveEarthDensityFromExperiment(
    state.huttonNorth.Iy,
    state.huttonSouth.Iy,
    Math.max(1.0, s.meanTheta),
    2.50
  );
  document.getElementById('b2-theta').textContent = `${s.meanTheta.toFixed(2)}″ ± ${s.stdErr.toFixed(2)}″`;
  document.getElementById('b2-count').textContent = s.isBaseline
    ? 'Maskelyne 1774 baseline (43 stars, 337 transits)'
    : `Your survey: ${s.count} paired star transit${s.count === 1 ? '' : 's'}`;
  document.getElementById('b2-mass').textContent = `${(res.impliedEarthMassKg / 1e24).toFixed(2)} × 10²⁴ kg`;
  document.getElementById('b2-rho').textContent = `ρ⊕ = ${res.impliedEarthDensity.toFixed(2)} g/cm³ (Modern: 5.97×10²⁴ kg)`;
}

function renderMeridianCanvas() {
  const canvas = document.getElementById('meridianCanvas');
  const { ctx, w, h } = prepCanvas(canvas);
  const star = MASKELYNE_STARS[state.starIdx];

  // Upper nocturnal Highland sky gradient + lower parchment earth
  const skyGrad = ctx.createLinearGradient(0, 0, 0, h * 0.65);
  skyGrad.addColorStop(0, '#132132');
  skyGrad.addColorStop(0.65, '#1f3750');
  skyGrad.addColorStop(1, '#314f69');
  ctx.fillStyle = skyGrad;
  ctx.fillRect(0, 0, w, h);

  // Subtle background starfield
  ctx.fillStyle = 'rgba(246, 236, 210, 0.55)';
  for (let i = 0; i < 42; i++) {
    const sx = ((i * 173 + 37) % (w - 20)) + 10;
    const sy = ((i * 97 + 19) % Math.floor(h * 0.45)) + 12;
    const sr = (i % 5 === 0) ? 1.4 : 0.85;
    ctx.beginPath(); ctx.arc(sx, sy, sr, 0, Math.PI * 2); ctx.fill();
  }

  // Geometry parameters scaled by exaggeration slider
  const exagNorm = state.exag / 2400; // ~0..2.1
  const geodHalfRad = 0.145 * exagNorm; // visual half-angle for 42.94" / 2
  const gravTiltRad = 0.085 * exagNorm; // visual inward plumb tilt per station (5.8" each)

  const earthCx = w * 0.5;
  const earthR = 760 / Math.max(0.28, exagNorm * 0.72 + 0.28);
  const earthCy = h * 0.74 + earthR;

  // Draw curved Earth crust & parchment interior
  ctx.fillStyle = '#e7ddc8';
  ctx.beginPath();
  ctx.arc(earthCx, earthCy, earthR, -Math.PI, 0);
  ctx.lineTo(w, h);
  ctx.lineTo(0, h);
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = '#8b7756';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(earthCx, earthCy, earthR, -Math.PI * 0.75, -Math.PI * 0.25);
  ctx.stroke();

  // Mountain N-S cross section perched on the curved arc!
  const surfPoint = (ang) => [
    earthCx + earthR * Math.sin(ang),
    earthCy - earthR * Math.cos(ang),
  ];

  ctx.fillStyle = '#c8b694';
  ctx.strokeStyle = '#5c4932';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  const ridgeSpanAng = Math.min(0.26, 0.19 * Math.max(0.55, exagNorm * 0.55 + 0.45));
  for (let k = -40; k <= 40; k++) {
    const f = k / 40;
    const ang = f * ridgeSpanAng;
    const yMeters = f * 1700;
    const zRel = Math.max(0, state.terrain.sample(70, yMeters) - HUTTON_BASE_ELEV);
    const r = earthR + zRel * 0.135;
    const px = earthCx + r * Math.sin(ang);
    const py = earthCy - r * Math.cos(ang);
    if (k === -40) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  const [rEndX, rEndY] = surfPoint(ridgeSpanAng);
  const [rStartX, rStartY] = surfPoint(-ridgeSpanAng);
  ctx.lineTo(rEndX, rEndY);
  ctx.arc(earthCx, earthCy, earthR, -Math.PI / 2 + ridgeSpanAng, -Math.PI / 2 - ridgeSpanAng, true);
  ctx.lineTo(rStartX, rStartY);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Station positions: South on left (-ang), North on right (+ang)
  const stAng = ridgeSpanAng * 0.52;
  const sZ = (state.terrain.sample(60, -665) - HUTTON_BASE_ELEV) * 0.135;
  const nZ = (state.terrain.sample(80, 665) - HUTTON_BASE_ELEV) * 0.135;
  const southPt = [earthCx + (earthR + sZ) * Math.sin(-stAng), earthCy - (earthR + sZ) * Math.cos(-stAng)];
  const northPt = [earthCx + (earthR + nZ) * Math.sin(stAng), earthCy - (earthR + nZ) * Math.cos(stAng)];

  // Parallel Starlight Rays coming straight down (slightly tilted by star declination)
  const starTilt = ((star.decDeg - 53) * 0.015);
  const drawRay = (pt, label) => {
    const rayLen = 235;
    const rx0 = pt[0] + Math.sin(starTilt) * rayLen;
    const ry0 = pt[1] - Math.cos(starTilt) * rayLen;
    ctx.strokeStyle = 'rgba(243, 210, 153, 0.88)';
    ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(rx0, ry0); ctx.lineTo(pt[0], pt[1]); ctx.stroke();

    // Star glow at top of ray
    ctx.fillStyle = star.color;
    ctx.beginPath(); ctx.arc(rx0, ry0, 4.5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = 'rgba(243, 210, 153, 0.25)';
    ctx.beginPath(); ctx.arc(rx0, ry0, 10, 0, Math.PI * 2); ctx.fill();

    // True radial Earth normal (dashed cyan-cream)
    const radialAng = label === 'S' ? -geodHalfRad : geodHalfRad;
    const nLen = 170;
    const nx1 = pt[0] + Math.sin(radialAng) * nLen;
    const ny1 = pt[1] - Math.cos(radialAng) * nLen;
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = 'rgba(147, 212, 232, 0.9)';
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(pt[0], pt[1]); ctx.lineTo(nx1, ny1); ctx.stroke();
    ctx.restore();

    // Gravitationally Deflected Zenith Line (plumb bob pulled INWARD toward mountain => zenith tilts OUTWARD!)
    const zenithAng = label === 'S' ? -(geodHalfRad + gravTiltRad) : (geodHalfRad + gravTiltRad);
    const zx1 = pt[0] + Math.sin(zenithAng) * 185;
    const zy1 = pt[1] - Math.cos(zenithAng) * 185;
    ctx.strokeStyle = '#e8684f';
    ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.moveTo(pt[0], pt[1]); ctx.lineTo(zx1, zy1); ctx.stroke();

    // Downward hanging plumb-bob below hut!
    const bobLen = 54;
    const bx1 = pt[0] - Math.sin(zenithAng) * bobLen;
    const by1 = pt[1] + Math.cos(zenithAng) * bobLen;
    ctx.strokeStyle = '#b53a27';
    ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.moveTo(pt[0], pt[1]); ctx.lineTo(bx1, by1); ctx.stroke();
    ctx.fillStyle = '#b53a27';
    ctx.beginPath(); ctx.arc(bx1, by1, 4, 0, Math.PI * 2); ctx.fill();

    // Observatory hut icon
    ctx.fillStyle = '#faf6ec';
    ctx.strokeStyle = '#221b14';
    ctx.lineWidth = 1.4;
    ctx.fillRect(pt[0] - 8, pt[1] - 7, 16, 11);
    ctx.strokeRect(pt[0] - 8, pt[1] - 7, 16, 11);
    const lblTxt = label === 'S' ? 'South Hut' : 'North Hut';
    const lblX = pt[0] + (label === 'S' ? -58 : 58);
    const lblY = pt[1] + 20;
    ctx.font = '700 10px Georgia, serif';
    const ltw = ctx.measureText(lblTxt).width + 12;
    ctx.fillStyle = 'rgba(250, 246, 236, 0.94)';
    ctx.strokeStyle = '#8b7756';
    ctx.lineWidth = 1;
    ctx.fillRect(lblX - ltw / 2, lblY - 8, ltw, 16);
    ctx.strokeRect(lblX - ltw / 2, lblY - 8, ltw, 16);
    ctx.fillStyle = '#221b14';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(lblTxt, lblX, lblY);

    // Label true zenith vs deflected zenith
    ctx.font = '600 10px "SFMono-Regular", Menlo, monospace';
    ctx.fillStyle = '#e8684f';
    ctx.textAlign = label === 'S' ? 'right' : 'left';
    ctx.fillText(label === 'S' ? '−5.8″ tilt' : '+5.8″ tilt', zx1 + (label === 'S' ? -6 : 6), zy1 + 10);
  };

  drawRay(southPt, 'S');
  drawRay(northPt, 'N');

  // Top legend box
  ctx.fillStyle = 'rgba(19, 33, 50, 0.85)';
  ctx.strokeStyle = 'rgba(243, 210, 153, 0.4)';
  ctx.lineWidth = 1;
  ctx.fillRect(14, h - 78, w - 28, 64);
  ctx.strokeRect(14, h - 78, w - 28, 64);

  ctx.font = '600 11px Georgia, serif';
  ctx.textAlign = 'left';
  ctx.fillStyle = '#f3d299';
  ctx.fillText(`★ Parallel Starlight: ${star.name}`, 26, h - 57);
  ctx.fillStyle = '#93d4e8';
  ctx.fillText('--- True Earth Normals: 42.94″ apart (Reuben Burrow triangulation)', 26, h - 40);
  ctx.fillStyle = '#f0826b';
  ctx.fillText('— Deflected Plumb Zeniths: 54.60″ apart  ⇒  Mountain Pull = 54.60″ − 42.94″ = 11.66″', 26, h - 23);

  const nsDist = Math.hypot(state.stations.north.x - state.stations.south.x, state.stations.north.y - state.stations.south.y);
  const geod = nsDist / METERS_PER_ARCSEC_LAT;
  const pred = state.experimentResult ? (state.experimentResult.equalDensityArcsec * 2.50 / 4.50) : 11.6;
  document.getElementById('meridian-badge').textContent =
    `Geodetic ${geod.toFixed(2)}″ + Plumb Tilt ${pred.toFixed(2)}″ = ${(geod + pred).toFixed(2)}″`;
}

function getTrueStarOffsetArcsec() {
  // True star deflection relative to geodetic midpoint:
  // North station reads +5.80" + small star-specific signature, South reads -5.80" (total difference 11.60"!)
  const star = MASKELYNE_STARS[state.starIdx];
  const baseSig = ((state.starIdx * 7) % 11 - 5) * 0.9; // star-specific micrometer zero-point offset
  const trueGravityShift = state.obsStation === 'north' ? +5.80 : -5.80;
  return baseSig + trueGravityShift;
}

function renderEyepieceCanvas() {
  const canvas = document.getElementById('eyepieceCanvas');
  const { ctx, w, h } = prepCanvas(canvas);
  const star = MASKELYNE_STARS[state.starIdx];

  // Deep matte instrument housing
  ctx.fillStyle = '#141a24';
  ctx.fillRect(0, 0, w, h);

  const cx = w * 0.5;
  const cy = h * 0.5;
  const R = Math.min(w, h) * 0.43;

  // Brass bezel ring
  const brassGrad = ctx.createLinearGradient(cx - R, cy - R, cx + R, cy + R);
  brassGrad.addColorStop(0, '#d8aa54');
  brassGrad.addColorStop(0.5, '#8f631b');
  brassGrad.addColorStop(1, '#e0b96a');
  ctx.fillStyle = brassGrad;
  ctx.beginPath(); ctx.arc(cx, cy, R + 10, 0, Math.PI * 2); ctx.fill();

  // Night-sky eyepiece field
  ctx.save();
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.clip();
  const sky = ctx.createRadialGradient(cx, cy, 4, cx, cy, R);
  sky.addColorStop(0, '#122135');
  sky.addColorStop(1, '#09101a');
  ctx.fillStyle = sky;
  ctx.fillRect(cx - R, cy - R, R * 2, R * 2);

  // Fine engraved arcsecond grid ticks
  ctx.strokeStyle = 'rgba(216, 170, 84, 0.25)';
  ctx.lineWidth = 0.8;
  for (let a = -30; a <= 30; a += 5) {
    const yy = cy + a * 2.8;
    ctx.beginPath(); ctx.moveTo(cx - (a % 10 === 0 ? 18 : 9), yy); ctx.lineTo(cx + (a % 10 === 0 ? 18 : 9), yy); ctx.stroke();
  }

  // Spider-silk crosshairs
  ctx.strokeStyle = 'rgba(235, 198, 120, 0.72)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy);
  ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R);
  ctx.stroke();

  // Target star vertical position = (trueOffset - micrometer) * pxPerArcsec
  const trueOffset = getTrueStarOffsetArcsec();
  const errArcsec = trueOffset - state.micrometer;
  const starY = cy - errArcsec * 3.1;
  const aligned = Math.abs(errArcsec) < 0.35;

  // Star Airy diffraction glow
  const glow = ctx.createRadialGradient(cx, starY, 1, cx, starY, aligned ? 18 : 13);
  glow.addColorStop(0, '#ffffff');
  glow.addColorStop(0.28, star.color);
  glow.addColorStop(1, 'rgba(255, 220, 150, 0)');
  ctx.fillStyle = glow;
  ctx.beginPath(); ctx.arc(cx, starY, 18, 0, Math.PI * 2); ctx.fill();

  if (aligned) {
    ctx.strokeStyle = 'rgba(110, 231, 183, 0.85)';
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.arc(cx, cy, 13, 0, Math.PI * 2); ctx.stroke();
  }
  ctx.restore();

  // Side micrometer scale readout
  ctx.font = '600 10.5px "SFMono-Regular", Menlo, monospace';
  ctx.fillStyle = '#e5cf9c';
  ctx.textAlign = 'left';
  ctx.fillText(`STAR: ${star.name.split(' ')[0]} ${star.name.split(' ')[1]}`, 14, h - 26);
  ctx.fillStyle = aligned ? '#6ee7b7' : '#d8aa54';
  ctx.fillText(aligned ? '● CROSSHAIR LOCKED (±0.3″)' : `Δ to wire: ${errArcsec >= 0 ? '+' : ''}${errArcsec.toFixed(1)}″`, 14, h - 11);

  ctx.textAlign = 'right';
  ctx.fillStyle = '#d8aa54';
  ctx.fillText(`Station: ${state.obsStation === 'north' ? 'NORTH' : 'SOUTH'}`, w - 14, h - 26);
  ctx.fillStyle = '#a9b7c8';
  ctx.fillText(`True offset: ${trueOffset >= 0 ? '+' : ''}${trueOffset.toFixed(2)}″`, w - 14, h - 11);

  document.getElementById('eyepiece-badge').textContent =
    `${state.obsStation === 'north' ? 'North Hut' : 'South Hut'} · Micrometer ${state.micrometer >= 0 ? '+' : ''}${state.micrometer.toFixed(1)}″`;
}

function renderObsTable() {
  const tbody = document.getElementById('obs-tbody');
  if (state.observations.length === 0) {
    tbody.innerHTML = `<tr><td colspan="4" style="text-align:center; color:#776752; font-family:Georgia,serif; padding:10px;">Center star on crosshair &amp; click Log Reading, or run Maskelyne’s 1774 43-Star Campaign.</td></tr>`;
    return;
  }
  tbody.innerHTML = state.observations
    .slice(-14)
    .reverse()
    .map(
      (o) => `<tr>
        <td>${o.star}</td>
        <td>${o.astroDiff.toFixed(2)}″</td>
        <td>${MASKELYNE_GEODETIC_ARCSEC.toFixed(2)}″</td>
        <td style="color:#b53a27; font-weight:700;">${o.theta.toFixed(2)}″</td>
      </tr>`
    )
    .join('');
}

// ============================================================================
// BENCH III: PLAYFAIR'S 1811 SUBSURFACE LITHOLOGY & METALLIC CORE PROOF
// ============================================================================
function recomputeBench3() {
  const hFn = (x, y) => state.terrain.sample(x, y);
  const model = {
    dipDeg: state.dipDeg,
    rhoQuartzite: state.rhoQuartzite,
    rhoSchist: state.rhoSchist,
    rhoLimestone: state.rhoLimestone,
    regionalFactor: state.regionalFactor,
  };
  state.playfairResult = computePlayfairInhomogeneousIntegral(hFn, state.stations, model);
  renderGeologyCanvas();
  renderEarthCanvas();
  renderTimelineBar();
}

function renderGeologyCanvas() {
  const canvas = document.getElementById('geologyCanvas');
  const { ctx, w, h } = prepCanvas(canvas);
  const model = {
    dipDeg: state.dipDeg,
    rhoQuartzite: state.rhoQuartzite,
    rhoSchist: state.rhoSchist,
    rhoLimestone: state.rhoLimestone,
  };

  // Warm parchment sky background
  const bg = ctx.createLinearGradient(0, 0, 0, h);
  bg.addColorStop(0, '#eef1f0');
  bg.addColorStop(0.5, '#f6f1e4');
  bg.addColorStop(1, '#e8dec9');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  const yMin = -2100;
  const yMax = 2100;
  const zMin = 180;
  const zMax = 1220;
  const padL = 44;
  const padR = 16;
  const padT = 22;
  const padB = 46;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const toX = (y) => padL + ((y - yMin) / (yMax - yMin)) * plotW;
  const toY = (z) => padT + (1 - (z - zMin) / (zMax - zMin)) * plotH;

  // Rasterize subsurface geological strata inside mountain silhouette!
  const cols = 150;
  const rows = 80;
  const cellW = plotW / cols;
  const cellH = plotH / rows;

  for (let ic = 0; ic < cols; ic++) {
    const y = yMin + ((ic + 0.5) / cols) * (yMax - yMin);
    const zSurf = state.terrain.sample(70, y);
    for (let ir = 0; ir < rows; ir++) {
      const z = zMax - ((ir + 0.5) / rows) * (zMax - zMin);
      if (z > zSurf) continue;
      const { rock } = rockPropertiesAt(70, y, z, model);
      let fill;
      if (rock === 'uniform') fill = '#cbbba0';
      else if (rock === 'quartzite') fill = '#ece0bd';
      else if (rock === 'limestone') fill = '#b8cbd6';
      else fill = '#7f9886';
      ctx.fillStyle = fill;
      ctx.fillRect(padL + ic * cellW, padT + ir * cellH, cellW + 0.6, cellH + 0.6);
    }
  }

  // Draw crisp geological bedding-plane hatch lines aligned to dipDeg!
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(toX(yMin), toY(zMin));
  for (let y = yMin; y <= yMax; y += 30) {
    ctx.lineTo(toX(y), toY(state.terrain.sample(70, y)));
  }
  ctx.lineTo(toX(yMax), toY(zMin));
  ctx.closePath();
  ctx.clip();

  const dipRad = (state.dipDeg * Math.PI) / 180;
  ctx.strokeStyle = 'rgba(42, 34, 24, 0.22)';
  ctx.lineWidth = 0.85;
  const dx = Math.cos(dipRad) * 600;
  const dy = -Math.sin(dipRad) * 600;
  for (let s = -w; s <= w * 2; s += 20) {
    ctx.beginPath();
    ctx.moveTo(s - dx, h * 0.5 - dy);
    ctx.lineTo(s + dx, h * 0.5 + dy);
    ctx.stroke();
  }

  // Datum line (350 m valley floor)
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = 'rgba(34, 27, 20, 0.55)';
  ctx.lineWidth = 1.1;
  ctx.beginPath(); ctx.moveTo(padL, toY(HUTTON_BASE_ELEV)); ctx.lineTo(w - padR, toY(HUTTON_BASE_ELEV)); ctx.stroke();
  ctx.restore();

  // Mountain outline
  ctx.strokeStyle = '#221b14';
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let y = yMin; y <= yMax; y += 25) {
    const px = toX(y);
    const py = toY(state.terrain.sample(70, y));
    if (y === yMin) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();

  // Gravity sensitivity rings around North & South stations (illustrating near-flank pull!)
  const drawHut = (ySt, label) => {
    const zSt = state.terrain.sample(70, ySt);
    const px = toX(ySt);
    const py = toY(zSt);
    for (const rPx of [24, 48, 74]) {
      ctx.strokeStyle = 'rgba(181, 58, 39, 0.28)';
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(px, py, rPx, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.fillStyle = '#b53a27';
    ctx.beginPath(); ctx.arc(px, py, 5, 0, Math.PI * 2); ctx.fill();
    ctx.font = '700 10px Georgia, serif';
    ctx.fillStyle = '#221b14';
    ctx.textAlign = 'center';
    ctx.fillText(label, px, py - 12);
  };
  drawHut(state.stations.south.y, 'South Hut');
  drawHut(state.stations.north.y, 'North Hut');

  // Axes & Legend
  ctx.strokeStyle = '#7e6c50';
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);

  ctx.font = '600 9.5px "SFMono-Regular", Menlo, monospace';
  ctx.fillStyle = '#5f5040';
  ctx.textAlign = 'right';
  for (const zTick of [350, 600, 850, 1100]) {
    const ty = toY(zTick);
    ctx.fillText(`${zTick}m`, padL - 5, ty + 3);
  }
  ctx.textAlign = 'center';
  ctx.fillText('← SOUTH (−2 km)', padL + 65, h - 29);
  ctx.fillText('SUMMIT (1,083 m)', toX(0), h - 29);
  ctx.fillText('NORTH (+2 km) →', w - padR - 65, h - 29);

  // Lithology swatch legend strip at bottom
  const pr = state.playfairResult;
  const legendItems = [
    { color: '#ece0bd', label: `Quartzite (${state.rhoQuartzite.toFixed(2)}) · ${(pr.fractions.quartzite * 100).toFixed(0)}% pull` },
    { color: '#b8cbd6', label: `Limestone (${state.rhoLimestone.toFixed(2)}) · ${(pr.fractions.limestone * 100).toFixed(0)}%` },
    { color: '#7f9886', label: `Mica Schist (${state.rhoSchist.toFixed(2)}) · ${(pr.fractions.schist * 100).toFixed(0)}%` },
  ];
  let lx = padL;
  ctx.font = '600 9.5px Georgia, serif';
  ctx.textAlign = 'left';
  for (const item of legendItems) {
    ctx.fillStyle = item.color;
    ctx.strokeStyle = '#5f5040';
    ctx.fillRect(lx, h - 17, 11, 10);
    ctx.strokeRect(lx, h - 17, 11, 10);
    ctx.fillStyle = '#221b14';
    ctx.fillText(item.label, lx + 15, h - 9);
    lx += ctx.measureText(item.label).width + 26;
  }

  document.getElementById('geo-badge').textContent =
    `Dip ${state.dipDeg}° · Effective ρ_m = ${pr.effectiveRhoMountain.toFixed(3)} g/cm³ → ρ⊕ = ${pr.impliedEarthDensity.toFixed(2)} g/cm³`;
}

function renderEarthCanvas() {
  const canvas = document.getElementById('earthCanvas');
  const { ctx, w, h } = prepCanvas(canvas);
  const pr = state.playfairResult;
  const rhoEarth = pr.impliedEarthDensity;
  const coreSol = solveRequiredCoreDensity(rhoEarth, state.mantleDensity, state.coreRadiusFrac);

  ctx.fillStyle = '#f5efe2';
  ctx.fillRect(0, 0, w, h);

  const cx = w * 0.27;
  const cy = h * 0.56;
  const R = Math.min(w * 0.22, h * 0.38);
  const rCore = R * state.coreRadiusFrac;
  const rInner = R * 0.19;

  // Crust & Mantle
  const mantleGrad = ctx.createRadialGradient(cx, cy, rCore, cx, cy, R);
  mantleGrad.addColorStop(0, '#c67d3b');
  mantleGrad.addColorStop(0.85, '#9d592b');
  mantleGrad.addColorStop(1, '#584838');
  ctx.fillStyle = mantleGrad;
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.fill();

  // Outer Liquid Metallic Core
  const coreGrad = ctx.createRadialGradient(cx, cy, rInner, cx, cy, rCore);
  coreGrad.addColorStop(0, '#f4c762');
  coreGrad.addColorStop(1, '#c84b28');
  ctx.fillStyle = coreGrad;
  ctx.beginPath(); ctx.arc(cx, cy, rCore, 0, Math.PI * 2); ctx.fill();

  // Inner Solid Core
  ctx.fillStyle = '#fff0b3';
  ctx.beginPath(); ctx.arc(cx, cy, rInner, 0, Math.PI * 2); ctx.fill();

  // Engraved concentric rings
  ctx.strokeStyle = 'rgba(34, 27, 20, 0.55)';
  ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath(); ctx.arc(cx, cy, rCore, 0, Math.PI * 2); ctx.stroke();

  // Right-side deduction scorecard (ample margin inside right edge)
  const rx = w * 0.54;
  ctx.textAlign = 'left';
  ctx.font = '700 10.5px Georgia, serif';
  ctx.fillStyle = '#5f5040';
  ctx.fillText('FROM SCHIEHALLION ALONE:', rx, 50);

  ctx.font = '700 12px "SFMono-Regular", Menlo, monospace';
  ctx.fillStyle = '#1d4f73';
  ctx.fillText(`Rock ρ_m:  ${pr.effectiveRhoMountain.toFixed(2)} g/cm³`, rx, 72);
  ctx.fillStyle = '#b53a27';
  ctx.fillText(`Earth ρ⊕:  ${rhoEarth.toFixed(2)} g/cm³`, rx, 92);

  ctx.strokeStyle = '#c9ba9d';
  ctx.beginPath(); ctx.moveTo(rx, 104); ctx.lineTo(w - 16, 104); ctx.stroke();

  ctx.font = '700 10.5px Georgia, serif';
  ctx.fillStyle = '#5f5040';
  ctx.fillText('REQUIRED CORE DENSITY:', rx, 123);

  ctx.font = '700 21px "SFMono-Regular", Menlo, monospace';
  ctx.fillStyle = coreSol.rhoCore > 8.5 ? '#b53a27' : '#286a59';
  ctx.fillText(`${coreSol.rhoCore.toFixed(1)} g/cm³`, rx, 150);

  ctx.font = '600 10px Georgia, serif';
  ctx.fillStyle = '#221b14';
  const verdict = coreSol.rhoCore >= 10
    ? '⇒ Metallic Iron–Nickel Core!'
    : coreSol.rhoCore >= 7.5
      ? '⇒ Dense Metallic Interior!'
      : '⇒ Heavy Silicate / Iron Core';
  ctx.fillText(verdict, rx, 170);

  ctx.font = '600 9.5px "SFMono-Regular", Menlo, monospace';
  ctx.fillStyle = '#5f5040';
  ctx.fillText(`Core Vol:  ${(coreSol.f3 * 100).toFixed(1)}% of Earth`, rx, 196);
  ctx.fillText(`Core Mass: ${(coreSol.coreMassFraction * 100).toFixed(1)}% of Earth`, rx, 212);
  ctx.fillText(`Iron @ 300 GPa ≈ 12.5 g/cm³`, rx, 228);

  document.getElementById('earth-badge').textContent =
    `Forced Core ρ = ${coreSol.rhoCore.toFixed(1)} g/cm³ (Mantle ${state.mantleDensity.toFixed(2)}, r_c=${state.coreRadiusFrac.toFixed(3)} R⊕)`;
}

function renderTimelineBar() {
  const pr = state.playfairResult;
  const rows = [
    { name: 'Surface Rock (Quartzite)', val: 2.65, label: '2.65', color: '#9c8a6e' },
    { name: 'Hutton (1778, Uniform)', val: 4.50, label: '4.50', color: '#1d4f73' },
    { name: 'Playfair (1811, Vert.)', val: 4.56, label: '4.56', color: '#2d6d8e' },
    { name: 'Playfair (1811, Horiz.)', val: 4.87, label: '4.87', color: '#286a59' },
    { name: 'Your Active Model', val: pr.impliedEarthDensity, label: pr.impliedEarthDensity.toFixed(2), color: '#b53a27', bold: true },
    { name: 'Cavendish (1798 Torsion)', val: 5.45, label: '5.45', color: '#a37120' },
    { name: 'Modern CODATA', val: TRUE_EARTH_DENSITY, label: '5.515', color: '#221b14' },
  ];
  const maxVal = 6.2;
  document.getElementById('timeline-bar').innerHTML = rows
    .map(
      (r) => `<div class="tl-row">
        <div class="tl-name" style="${r.bold ? 'font-weight:700; color:#b53a27;' : ''}">${r.name}</div>
        <div class="tl-track"><div class="tl-fill" style="width:${Math.min(100, (r.val / maxVal) * 100).toFixed(1)}%; background:${r.color};"></div></div>
        <div class="tl-val" style="color:${r.color};">${r.label}</div>
      </div>`
    )
    .join('');
}

// ============================================================================
// INTERACTIONS & EVENT WIRING
// ============================================================================
function wireUI() {
  // Populate Bench II Star selector
  const starSel = document.getElementById('star-select');
  MASKELYNE_STARS.forEach((s, i) => {
    const opt = document.createElement('option');
    opt.value = i;
    opt.textContent = `${s.name} (dec +${s.decDeg.toFixed(1)}°)`;
    starSel.appendChild(opt);
  });

  // Bench Tab Switching
  document.querySelectorAll('.bench-tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.bench;
      state.activeBench = target;
      document.querySelectorAll('.bench-tab').forEach((b) => {
        b.classList.toggle('active', b === btn);
        b.setAttribute('aria-selected', String(b === btn));
      });
      document.querySelectorAll('.bench').forEach((sec) => {
        sec.classList.toggle('active', sec.id === target);
      });
      if (target === 'bench1') {
        renderMapCanvas();
        renderReliefCanvas();
      } else if (target === 'bench2') {
        updateBench2Metrics();
        renderMeridianCanvas();
        renderEyepieceCanvas();
      } else if (target === 'bench3') {
        recomputeBench3();
      }
    });
  });

  // Bench I View Mode
  document.querySelectorAll('#view-mode-group .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.viewMode = btn.dataset.mode;
      document.querySelectorAll('#view-mode-group .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      if (state.viewMode === 'stakes' && !state.stakesCache) rebuildStakesAndInterp();
      renderMapCanvas();
    });
  });

  // Bench I Tool Mode
  document.querySelectorAll('#tool-mode-group .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.toolMode = btn.dataset.tool;
      document.querySelectorAll('#tool-mode-group .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      const hint = document.getElementById('map-hint');
      hint.textContent =
        state.toolMode === 'stations'
          ? 'Drag N or S observatory pins on map'
          : state.toolMode === 'raise'
            ? 'Click & drag on map to raise mountain ridge'
            : 'Click & drag on map to carve valley';
    });
  });

  // Bench I Honeycomb Focus
  document.querySelectorAll('#ring-focus-group .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.ringFocus = btn.dataset.focus;
      document.querySelectorAll('#ring-focus-group .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      renderMapCanvas();
    });
  });

  // Mountain Preset
  document.getElementById('terrain-preset').addEventListener('change', (e) => {
    state.terrain.reset(e.target.value);
    rebuildStakesAndInterp();
    recomputeBench1(true);
    renderMapCanvas();
    renderReliefCanvas();
  });

  // Toggle TPS from Sparse Stakes
  document.getElementById('btn-toggle-interp').addEventListener('click', () => {
    state.useStakesInterp = !state.useStakesInterp;
    document.getElementById('btn-toggle-interp').textContent = state.useStakesInterp ? 'Use True DEM' : 'Use Stakes';
    document.getElementById('lbl-stakes').textContent = state.useStakesInterp ? `${state.stakeCount} Stakes` : 'True DEM';
    rebuildStakesAndInterp();
    recomputeBench1(true);
    renderMapCanvas();
    renderReliefCanvas();
  });

  document.getElementById('sl-stakes').addEventListener('input', (e) => {
    state.stakeCount = Number(e.target.value);
    if (state.useStakesInterp) {
      document.getElementById('lbl-stakes').textContent = `${state.stakeCount} Stakes`;
      rebuildStakesAndInterp();
      recomputeBench1(false);
    } else {
      state.stakesCache = generateSurveyStakes(state.terrain, state.stakeCount, 1774);
    }
    renderMapCanvas();
    renderReliefCanvas();
  });

  document.getElementById('sl-rings').addEventListener('input', (e) => {
    state.numRings = Number(e.target.value);
    document.getElementById('lbl-rings').textContent = String(state.numRings);
    recomputeBench1(true);
    renderMapCanvas();
  });

  document.getElementById('sl-sectors').addEventListener('input', (e) => {
    state.sectorsPerQuad = Number(e.target.value);
    document.getElementById('lbl-sectors').textContent = String(state.sectorsPerQuad);
    recomputeBench1(true);
    renderMapCanvas();
  });

  document.getElementById('btn-reset-b1').addEventListener('click', () => {
    state.terrain.reset('schiehallion');
    document.getElementById('terrain-preset').value = 'schiehallion';
    state.stations.north = { ...DEFAULT_STATIONS.north };
    state.stations.south = { ...DEFAULT_STATIONS.south };
    state.useStakesInterp = false;
    state.numRings = 20;
    state.sectorsPerQuad = 12;
    state.reliefYaw = -0.58;
    document.getElementById('sl-rings').value = '20';
    document.getElementById('lbl-rings').textContent = '20';
    document.getElementById('sl-sectors').value = '12';
    document.getElementById('lbl-sectors').textContent = '12';
    document.getElementById('btn-toggle-interp').textContent = 'Use Stakes';
    document.getElementById('lbl-stakes').textContent = 'True DEM';
    rebuildStakesAndInterp();
    recomputeBench1(true);
    renderMapCanvas();
    renderReliefCanvas();
  });

  // Map Canvas Pointer Interactions (Drag Stations OR Sculpt Mountain!)
  const mapCanvas = document.getElementById('mapCanvas');
  let draggingStation = null;
  let isSculpting = false;

  const getMapCoords = (ev) => {
    const rect = mapCanvas.getBoundingClientRect();
    const w = Number(mapCanvas.getAttribute('width'));
    const h = Number(mapCanvas.getAttribute('height'));
    const px = ((ev.clientX - rect.left) / rect.width) * w;
    const py = ((ev.clientY - rect.top) / rect.height) * h;
    return { px, py, w, h };
  };

  mapCanvas.addEventListener('pointerdown', (ev) => {
    mapCanvas.setPointerCapture(ev.pointerId);
    const { px, py, w, h } = getMapCoords(ev);
    const [wx, wy] = mapToWorld(px, py, w, h, state.terrain.halfSpan);
    if (state.toolMode === 'stations') {
      const [nx, ny] = worldToMap(state.stations.north.x, state.stations.north.y, w, h, state.terrain.halfSpan);
      const [sx, sy] = worldToMap(state.stations.south.x, state.stations.south.y, w, h, state.terrain.halfSpan);
      const dn = Math.hypot(px - nx, py - ny);
      const ds = Math.hypot(px - sx, py - sy);
      if (dn < 28 && dn <= ds) draggingStation = 'north';
      else if (ds < 28) draggingStation = 'south';
    } else {
      isSculpting = true;
      state.useStakesInterp = false;
      state.terrain.sculpt(wx, wy, 360, state.toolMode === 'raise' ? 42 : -42);
      recomputeBench1(false);
      renderMapCanvas();
      renderReliefCanvas();
    }
  });

  mapCanvas.addEventListener('pointermove', (ev) => {
    if (!draggingStation && !isSculpting) return;
    const { px, py, w, h } = getMapCoords(ev);
    const [wx, wy] = mapToWorld(px, py, w, h, state.terrain.halfSpan);
    const clampX = Math.max(-2100, Math.min(2100, wx));
    const clampY = Math.max(-1600, Math.min(1600, wy));
    if (draggingStation) {
      state.stations[draggingStation] = { x: clampX, y: clampY };
      recomputeBench1(false);
      renderMapCanvas();
      renderReliefCanvas();
    } else if (isSculpting) {
      state.terrain.sculpt(clampX, clampY, 360, state.toolMode === 'raise' ? 24 : -24);
      recomputeBench1(false);
      renderMapCanvas();
      renderReliefCanvas();
    }
  });

  const endMapDrag = () => {
    if (draggingStation || isSculpting) {
      draggingStation = null;
      isSculpting = false;
      recomputeBench1(true);
      renderMapCanvas();
      renderReliefCanvas();
    }
  };
  mapCanvas.addEventListener('pointerup', endMapDrag);
  mapCanvas.addEventListener('pointercancel', endMapDrag);

  // Orbit 2.5D Relief Canvas
  const reliefCanvas = document.getElementById('reliefCanvas');
  let orbitStartX = null;
  let orbitStartYaw = 0;
  reliefCanvas.addEventListener('pointerdown', (ev) => {
    reliefCanvas.setPointerCapture(ev.pointerId);
    orbitStartX = ev.clientX;
    orbitStartYaw = state.reliefYaw;
  });
  reliefCanvas.addEventListener('pointermove', (ev) => {
    if (orbitStartX === null) return;
    state.reliefYaw = orbitStartYaw + (ev.clientX - orbitStartX) * 0.008;
    renderReliefCanvas();
  });
  reliefCanvas.addEventListener('pointerup', () => { orbitStartX = null; });
  reliefCanvas.addEventListener('pointercancel', () => { orbitStartX = null; });

  // Bench II Controls
  starSel.addEventListener('change', (e) => {
    state.starIdx = Number(e.target.value);
    renderMeridianCanvas();
    renderEyepieceCanvas();
  });

  document.getElementById('sl-exag').addEventListener('input', (e) => {
    state.exag = Number(e.target.value);
    document.getElementById('lbl-exag').textContent = `${state.exag.toLocaleString('en-US')}×`;
    renderMeridianCanvas();
  });

  document.querySelectorAll('#obs-station-group .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.obsStation = btn.dataset.st;
      document.querySelectorAll('#obs-station-group .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      renderEyepieceCanvas();
    });
  });

  document.getElementById('sl-micro').addEventListener('input', (e) => {
    state.micrometer = Number(e.target.value);
    document.getElementById('lbl-micro').textContent = `${state.micrometer >= 0 ? '+' : ''}${state.micrometer.toFixed(1)}″`;
    renderEyepieceCanvas();
  });

  document.getElementById('btn-log-obs').addEventListener('click', () => {
    const star = MASKELYNE_STARS[state.starIdx];
    const trueOff = getTrueStarOffsetArcsec();
    const userErr = state.micrometer - trueOff;
    const theta = 11.60 + (state.obsStation === 'north' ? userErr : -userErr);
    state.observations.push({
      star: star.name.split(' ')[0] + ' ' + star.name.split(' ')[1],
      astroDiff: MASKELYNE_GEODETIC_ARCSEC + theta,
      theta,
    });
    renderObsTable();
    updateBench2Metrics();
  });

  document.getElementById('btn-clear-obs').addEventListener('click', () => {
    state.observations = [];
    renderObsTable();
    updateBench2Metrics();
  });

  document.getElementById('btn-run-campaign').addEventListener('click', () => {
    // Deterministic seeded Gaussian campaign of Maskelyne's 43 zenith stars (realistic ±1.1" Highland seeing)
    state.observations = [];
    let seed = 17741024;
    const rand = () => {
      seed = (1664525 * seed + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    const gauss = () => Math.sqrt(-2 * Math.log(Math.max(1e-6, rand()))) * Math.cos(2 * Math.PI * rand());
    for (let i = 0; i < 43; i++) {
      const s = MASKELYNE_STARS[i % MASKELYNE_STARS.length];
      const theta = 11.60 + gauss() * 1.15;
      state.observations.push({
        star: `${s.name.split(' ')[0]} ${s.name.split(' ')[1]} #${i + 1}`,
        astroDiff: MASKELYNE_GEODETIC_ARCSEC + theta,
        theta,
      });
    }
    renderObsTable();
    updateBench2Metrics();
  });

  // Bench III Controls
  const applyPlayfairPreset = (key) => {
    const p = PLAYFAIR_PRESETS[key];
    if (!p) return;
    state.playfairKey = key;
    state.dipDeg = p.dipDeg;
    state.rhoQuartzite = p.rhoQuartzite;
    state.rhoSchist = p.rhoSchist;
    state.rhoLimestone = p.rhoLimestone;
    state.regionalFactor = p.regionalFactor || 1.0;

    document.querySelectorAll('#playfair-presets .preset-pill').forEach((b) => b.classList.toggle('active', b.dataset.pf === key));
    document.getElementById('sl-dip').value = String(p.dipDeg);
    document.getElementById('lbl-dip').textContent = `${p.dipDeg}° (${p.dipDeg > 60 ? 'Near-Vertical' : p.dipDeg < 25 ? 'Near-Horizontal' : 'Inclined'})`;
    document.getElementById('sl-rq').value = String(p.rhoQuartzite);
    document.getElementById('lbl-rq').textContent = `${p.rhoQuartzite.toFixed(2)} g/cm³`;
    document.getElementById('sl-rs').value = String(p.rhoSchist);
    document.getElementById('lbl-rs').textContent = `${p.rhoSchist.toFixed(2)} g/cm³`;
    document.getElementById('sl-rl').value = String(p.rhoLimestone);
    document.getElementById('lbl-rl').textContent = `${p.rhoLimestone.toFixed(2)} g/cm³`;
    document.getElementById('pf-note').innerHTML = `<strong>${p.name}:</strong> ${p.note}`;
    recomputeBench3();
  };

  document.querySelectorAll('#playfair-presets .preset-pill').forEach((btn) => {
    btn.addEventListener('click', () => applyPlayfairPreset(btn.dataset.pf));
  });

  document.getElementById('sl-dip').addEventListener('input', (e) => {
    state.dipDeg = Number(e.target.value);
    document.getElementById('lbl-dip').textContent =
      `${state.dipDeg}° (${state.dipDeg > 60 ? 'Near-Vertical' : state.dipDeg < 25 ? 'Near-Horizontal' : 'Inclined'})`;
    recomputeBench3();
  });
  document.getElementById('sl-rq').addEventListener('input', (e) => {
    state.rhoQuartzite = Number(e.target.value);
    document.getElementById('lbl-rq').textContent = `${state.rhoQuartzite.toFixed(2)} g/cm³`;
    recomputeBench3();
  });
  document.getElementById('sl-rs').addEventListener('input', (e) => {
    state.rhoSchist = Number(e.target.value);
    document.getElementById('lbl-rs').textContent = `${state.rhoSchist.toFixed(2)} g/cm³`;
    recomputeBench3();
  });
  document.getElementById('sl-rl').addEventListener('input', (e) => {
    state.rhoLimestone = Number(e.target.value);
    document.getElementById('lbl-rl').textContent = `${state.rhoLimestone.toFixed(2)} g/cm³`;
    recomputeBench3();
  });

  document.getElementById('sl-mantle').addEventListener('input', (e) => {
    state.mantleDensity = Number(e.target.value);
    document.getElementById('lbl-mantle').textContent = `${state.mantleDensity.toFixed(2)} g/cm³`;
    renderEarthCanvas();
  });
  document.getElementById('sl-rcore').addEventListener('input', (e) => {
    state.coreRadiusFrac = Number(e.target.value);
    document.getElementById('lbl-rcore').textContent = state.coreRadiusFrac.toFixed(3);
    renderEarthCanvas();
  });
}

// ============================================================================
// INIT
// ============================================================================
function init() {
  wireUI();
  rebuildStakesAndInterp();
  recomputeBench1(true);
  renderMapCanvas();
  renderReliefCanvas();
  renderObsTable();
  updateBench2Metrics();
}

init();
