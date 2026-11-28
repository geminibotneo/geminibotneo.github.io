/* Groove & Microtiming Atelier — Interactive Canvas Views & Precision Scheduler */

(function () {
  'use strict';

  const RM = window.RhythmMath;
  const audio = new window.GrooveAudio();

  // ---------- Global Application State ----------
  const state = {
    activeTab: 'simplex', // 'simplex' | 'micro' | 'bachata'
    playing: false,
    rigidClick: false,

    // Tab 1: Rhythm Simplex (Jacoby 2024)
    simplex: {
      ratios: RM.normalizeRatios(3, 3, 2),
      cycleMs: 1400,
      cultureId: 'mali_sagele',
      activeLandmarkId: 'tresillo',
      phonePath: null,
      dragging: false,
      heatmapCache: null,
      heatmapCulture: null
    },

    // Tab 2: Microtiming & High Groove Zone
    micro: {
      presetId: 'samba', // 'samba' | 'dilla' | 'malian' | 'syncopation'
      bpm: 98,
      sennScale: 100,
      savedLivingScale: 100,
      dillaKickMs: 24,
      dillaSnareMs: 18,
      dillaHatMs: 0,
      malianMode: 'ternary',
      witekLevel: 3,
      customWitek: {
        kick: RM.WITEK_PATTERNS[3].kick.slice(),
        snare: RM.WITEK_PATTERNS[3].snare.slice(),
        hat: RM.WITEK_PATTERNS[3].hat.slice()
      }
    },

    // Tab 3: Bachata Architecture
    bachata: {
      sectionId: 'derecho', // 'derecho' | 'majao' | 'mambo'
      bpm: 126,
      influencePocket: 0,
      mixer: {
        bongo:    { label: 'Bongó',    color: '#e26d3d', gain: 0.92, mute: false, solo: false },
        guira:    { label: 'Güira',    color: '#e9b44c', gain: 0.80, mute: false, solo: false },
        bass:     { label: 'Bass',     color: '#4ba3c3', gain: 0.90, mute: false, solo: false },
        segunda:  { label: 'Segunda',  color: '#5bbf8a', gain: 0.72, mute: false, solo: false },
        requinto: { label: 'Requinto', color: '#c97bdb', gain: 0.78, mute: false, solo: false }
      }
    }
  };

  // ---------- Precision Lookahead Scheduler State ----------
  const sched = {
    timerId: null,
    rafId: null,
    lookaheadSec: 0.12,
    // Simplex clock
    simplexCycleStart: 0,
    simplexNextBeatIdx: 0,
    simplexNextTime: 0,
    // Microtiming clock (step-based bar loop)
    microBarStart: 0,
    microNextBarTime: 0,
    microScheduledBar: -1,
    // Bachata clock (32-step loop)
    bachataNextStepTime: 0,
    bachataNextStep: 0,
    bachataLoopStart: 0,
    // Visual event flashes [{ time, voice, key, step, beat, offsetMs }]
    flashes: []
  };

  // ---------- DOM References ----------
  const playBtn = document.getElementById('playBtn');
  const clickBtn = document.getElementById('clickBtn');
  const volSlider = document.getElementById('volSlider');
  const tabBtns = Array.from(document.querySelectorAll('.tab-btn'));
  const tabPanels = {
    simplex: document.getElementById('tab-simplex'),
    micro: document.getElementById('tab-micro'),
    bachata: document.getElementById('tab-bachata')
  };

  // Simplex DOM
  const simplexCanvas = document.getElementById('simplexCanvas');
  const phaseRingCanvas = document.getElementById('phaseRingCanvas');
  const simplexCultureBadge = document.getElementById('simplexCultureBadge');
  const simplexRatioBadge = document.getElementById('simplexRatioBadge');
  const simplexPctVal = document.getElementById('simplexPctVal');
  const simplexMsVal = document.getElementById('simplexMsVal');
  const simplexConcVal = document.getElementById('simplexConcVal');
  const simplexCycleSlider = document.getElementById('simplexCycleSlider');
  const simplexCycleVal = document.getElementById('simplexCycleVal');
  const simplexLandmarkNote = document.getElementById('simplexLandmarkNote');
  const cultureBtnsEl = document.getElementById('cultureBtns');
  const landmarkBtnsEl = document.getElementById('landmarkBtns');
  const runPhoneBtn = document.getElementById('runPhoneBtn');
  const clearPhoneBtn = document.getElementById('clearPhoneBtn');
  const phoneReadout = document.getElementById('phoneReadout');

  // Microtiming DOM
  const microCanvas = document.getElementById('microCanvas');
  const curveCanvas = document.getElementById('curveCanvas');
  const microPresetBadge = document.getElementById('microPresetBadge');
  const microNoteBox = document.getElementById('microNoteBox');
  const curveTitle = document.getElementById('curveTitle');
  const curveBadge = document.getElementById('curveBadge');
  const abQuantBtn = document.getElementById('abQuantBtn');
  const microBpmSlider = document.getElementById('microBpmSlider');
  const microBpmVal = document.getElementById('microBpmVal');
  const sennScaleSlider = document.getElementById('sennScaleSlider');
  const sennScaleVal = document.getElementById('sennScaleVal');
  const dillaControls = document.getElementById('dillaControls');
  const dillaKickSlider = document.getElementById('dillaKickSlider');
  const dillaKickVal = document.getElementById('dillaKickVal');
  const dillaSnareSlider = document.getElementById('dillaSnareSlider');
  const dillaSnareVal = document.getElementById('dillaSnareVal');
  const dillaHatSlider = document.getElementById('dillaHatSlider');
  const dillaHatVal = document.getElementById('dillaHatVal');
  const malianControls = document.getElementById('malianControls');
  const witekControls = document.getElementById('witekControls');
  const witekLevelSlider = document.getElementById('witekLevelSlider');
  const witekLevelVal = document.getElementById('witekLevelVal');
  const witekPresetDesc = document.getElementById('witekPresetDesc');
  const witekEditorWrap = document.getElementById('witekEditorWrap');
  const witekStepGrid = document.getElementById('witekStepGrid');
  const witekScoreBadge = document.getElementById('witekScoreBadge');
  const mStat1K = document.getElementById('mStat1K');
  const mStat1V = document.getElementById('mStat1V');
  const mStat2K = document.getElementById('mStat2K');
  const mStat2V = document.getElementById('mStat2V');
  const mStat3K = document.getElementById('mStat3K');
  const mStat3V = document.getElementById('mStat3V');

  // Bachata DOM
  const bachataCanvas = document.getElementById('bachataCanvas');
  const bachataCountBadge = document.getElementById('bachataCountBadge');
  const bachataNoteBox = document.getElementById('bachataNoteBox');
  const bachataMixerEl = document.getElementById('bachataMixer');
  const bachataBpmSlider = document.getElementById('bachataBpmSlider');
  const bachataBpmVal = document.getElementById('bachataBpmVal');
  const bachataPocketSlider = document.getElementById('bachataPocketSlider');
  const bachataPocketVal = document.getElementById('bachataPocketVal');

  // ---------- High-DPI Canvas Helper ----------
  function prepCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const logicalW = canvas.width;
    const logicalH = canvas.height;
    // Store base dimensions once
    if (!canvas.dataset.baseW) {
      canvas.dataset.baseW = String(logicalW);
      canvas.dataset.baseH = String(logicalH);
    }
    const bw = Number(canvas.dataset.baseW);
    const bh = Number(canvas.dataset.baseH);
    if (canvas.width !== Math.round(bw * dpr) || canvas.height !== Math.round(bh * dpr)) {
      canvas.width = Math.round(bw * dpr);
      canvas.height = Math.round(bh * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: bw, h: bh };
  }

  // ---------- Simplex Geometry Helper ----------
  function getSimplexTriangle(w, h) {
    const padTop = 44;
    const padBot = 54;
    const triH = h - padTop - padBot;
    const halfW = triH / Math.sqrt(3);
    const cx = w * 0.5;
    return {
      v0: { x: cx, y: padTop },                  // r1 = 100%
      v1: { x: cx - halfW, y: padTop + triH },   // r2 = 100%
      v2: { x: cx + halfW, y: padTop + triH }    // r3 = 100%
    };
  }

  // Warm espresso -> terracotta -> ochre -> cream color map for cultural prior density
  function densityColor(t) {
    t = Math.max(0, Math.min(1, t));
    // Stops: 0=#18130f, 0.25=#4b221a, 0.55=#b84824, 0.80=#e89c38, 1.0=#fff0c2
    const stops = [
      [24, 19, 15],
      [75, 34, 26],
      [184, 72, 36],
      [232, 156, 56],
      [255, 240, 194]
    ];
    const scaled = t * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(scaled));
    const f = scaled - i;
    const c0 = stops[i];
    const c1 = stops[i + 1];
    return [
      Math.round(c0[0] + (c1[0] - c0[0]) * f),
      Math.round(c0[1] + (c1[1] - c0[1]) * f),
      Math.round(c0[2] + (c1[2] - c0[2]) * f)
    ];
  }

  function buildSimplexHeatmap(w, h, cultureId) {
    const off = document.createElement('canvas');
    off.width = w;
    off.height = h;
    const octx = off.getContext('2d');
    const img = octx.createImageData(w, h);
    const data = img.data;
    const tri = getSimplexTriangle(w, h);

    const x0 = tri.v0.x, y0 = tri.v0.y;
    const x1 = tri.v1.x, y1 = tri.v1.y;
    const x2 = tri.v2.x, y2 = tri.v2.y;
    const det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);

    // Sample max density for crisp normalization
    let maxD = 1;
    for (let i = 1; i <= 28; i++) {
      for (let j = 1; j <= 28 - i; j++) {
        const k = 29 - i - j;
        const r = RM.normalizeRatios(i, j, k);
        const d = RM.evaluateCulturalPrior(r, cultureId);
        if (d > maxD) maxD = d;
      }
    }

    const minX = Math.max(0, Math.floor(tri.v1.x) - 1);
    const maxX = Math.min(w - 1, Math.ceil(tri.v2.x) + 1);
    const minY = Math.max(0, Math.floor(tri.v0.y) - 1);
    const maxY = Math.min(h - 1, Math.ceil(tri.v1.y) + 1);

    for (let py = minY; py <= maxY; py++) {
      for (let px = minX; px <= maxX; px++) {
        const l0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / det;
        const l1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / det;
        const l2 = 1 - l0 - l1;
        if (l0 >= 0 && l1 >= 0 && l2 >= 0) {
          const d = RM.evaluateCulturalPrior([l0, l1, l2], cultureId);
          // Slight gamma lift so subtle ridges stay readable
          const norm = Math.pow(Math.max(0, Math.min(1, (d - 4.7) / (maxD - 4.7))), 0.68);
          const [rC, gC, bC] = densityColor(norm);
          const idx = (py * w + px) * 4;
          data[idx] = rC;
          data[idx + 1] = gC;
          data[idx + 2] = bC;
          data[idx + 3] = 255;
        }
      }
    }
    octx.putImageData(img, 0, 0);
    return off;
  }

  // ---------- Render Tab 1: Simplex & Phase Ring ----------
  function renderSimplex(nowSec) {
    const { ctx, w, h } = prepCanvas(simplexCanvas);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#14100c';
    ctx.fillRect(0, 0, w, h);

    const tri = getSimplexTriangle(w, h);
    if (!state.simplex.heatmapCache || state.simplex.heatmapCulture !== state.simplex.cultureId) {
      state.simplex.heatmapCache = buildSimplexHeatmap(w, h, state.simplex.cultureId);
      state.simplex.heatmapCulture = state.simplex.cultureId;
    }
    ctx.drawImage(state.simplex.heatmapCache, 0, 0);

    // Subtle barycentric gridlines (every 10%)
    ctx.save();
    ctx.strokeStyle = 'rgba(244, 237, 225, 0.10)';
    ctx.lineWidth = 1;
    for (let step = 1; step < 10; step++) {
      const f = step / 10;
      const pA = RM.ratiosToPoint([f, 1 - f, 0], tri);
      const pB = RM.ratiosToPoint([f, 0, 1 - f], tri);
      const pC = RM.ratiosToPoint([0, f, 1 - f], tri);
      const pD = RM.ratiosToPoint([1 - f, f, 0], tri);
      const pE = RM.ratiosToPoint([1 - f, 0, f], tri);
      const pF = RM.ratiosToPoint([0, 1 - f, f], tri);
      ctx.beginPath();
      ctx.moveTo(pA.x, pA.y); ctx.lineTo(pB.x, pB.y);
      ctx.moveTo(pC.x, pC.y); ctx.lineTo(pD.x, pD.y);
      ctx.moveTo(pE.x, pE.y); ctx.lineTo(pF.x, pF.y);
      ctx.stroke();
    }

    // Triangle outline
    ctx.strokeStyle = 'rgba(233, 180, 76, 0.65)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(tri.v0.x, tri.v0.y);
    ctx.lineTo(tri.v1.x, tri.v1.y);
    ctx.lineTo(tri.v2.x, tri.v2.y);
    ctx.closePath();
    ctx.stroke();

    // Vertex labels
    ctx.font = '600 12px "JetBrains Mono", monospace';
    ctx.fillStyle = '#e9b44c';
    ctx.textAlign = 'center';
    ctx.fillText('Interval 1 (r₁ = 100%)', tri.v0.x, tri.v0.y - 16);
    ctx.textAlign = 'left';
    ctx.fillText('Interval 2 (r₂ = 100%)', tri.v1.x - 16, tri.v1.y + 24);
    ctx.textAlign = 'right';
    ctx.fillText('Interval 3 (r₃ = 100%)', tri.v2.x + 16, tri.v2.y + 24);

    // Draw Telephone Game transmission path if active
    if (state.simplex.phonePath && state.simplex.phonePath.length > 1) {
      const path = state.simplex.phonePath;
      ctx.strokeStyle = '#5eead4';
      ctx.lineWidth = 2.4;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      path.forEach((r, idx) => {
        const pt = RM.ratiosToPoint(r, tri);
        if (idx === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      path.forEach((r, idx) => {
        const pt = RM.ratiosToPoint(r, tri);
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, idx === 0 ? 7 : idx === path.length - 1 ? 8 : 5, 0, Math.PI * 2);
        ctx.fillStyle = idx === 0 ? '#e37082' : idx === path.length - 1 ? '#5eead4' : '#181410';
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#5eead4';
        ctx.stroke();

        ctx.font = '700 10px "JetBrains Mono", monospace';
        ctx.fillStyle = '#ffffff';
        ctx.textAlign = 'center';
        ctx.fillText(idx === 0 ? 'G0' : `G${idx}`, pt.x, pt.y - 11);
      });
    }

    // Draw world landmarks with collision-free callout positions
    const lmOffsets = {
      iso:       { dx:  20, dy:  16, align: 'left'  },
      tresillo:  { dx: -18, dy:  22, align: 'right' },
      aksak7:    { dx:  16, dy:   6, align: 'left'  },
      malian_41: { dx:  24, dy: -16, align: 'left'  },
      maraka:    { dx:  14, dy:   4, align: 'left'  },
      march:     { dx:  16, dy:  -6, align: 'left'  },
      aksak5:    { dx: -14, dy:   4, align: 'right' }
    };
    RM.SIMPLEX_LANDMARKS.forEach((lm) => {
      const pt = RM.ratiosToPoint(lm.ratios, tri);
      const isSelected = state.simplex.activeLandmarkId === lm.id;
      const off = lmOffsets[lm.id] || { dx: 12, dy: 4, align: 'left' };

      // Leader hairline for callouts offset further from cluster
      if (Math.hypot(off.dx, off.dy) > 17) {
        ctx.strokeStyle = lm.color;
        ctx.globalAlpha = 0.55;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(pt.x, pt.y);
        ctx.lineTo(pt.x + off.dx, pt.y + off.dy - 3);
        ctx.stroke();
        ctx.globalAlpha = 1;
      }

      ctx.beginPath();
      ctx.arc(pt.x, pt.y, isSelected ? 7.5 : 5, 0, Math.PI * 2);
      ctx.fillStyle = isSelected ? lm.color : 'rgba(20,16,12,0.78)';
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = lm.color;
      ctx.stroke();

      // Label pill
      ctx.font = '700 11px "JetBrains Mono", monospace';
      const tw = ctx.measureText(lm.label).width;
      const lx = off.align === 'right' ? pt.x + off.dx - tw : pt.x + off.dx;
      const ly = pt.y + off.dy;
      ctx.fillStyle = 'rgba(18, 14, 10, 0.88)';
      ctx.fillRect(lx - 4, ly - 10, tw + 8, 14);
      ctx.fillStyle = lm.color;
      ctx.textAlign = 'left';
      ctx.fillText(lm.label, lx, ly + 1);
    });

    // Draw live draggable puck
    const puck = RM.ratiosToPoint(state.simplex.ratios, tri);
    // Subtle pulse halo when playing
    let pulse = 0;
    if (state.playing && state.activeTab === 'simplex') {
      for (const fl of sched.flashes) {
        if (fl.key === 'simplex' && nowSec >= fl.time && nowSec - fl.time < 0.25) {
          pulse = Math.max(pulse, 1 - (nowSec - fl.time) / 0.25);
        }
      }
    }
    ctx.beginPath();
    ctx.arc(puck.x, puck.y, 15 + pulse * 10, 0, Math.PI * 2);
    ctx.fillStyle = `rgba(233, 180, 76, ${0.18 + pulse * 0.28})`;
    ctx.fill();

    ctx.beginPath();
    ctx.arc(puck.x, puck.y, 9, 0, Math.PI * 2);
    ctx.fillStyle = '#fffaf0';
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = '#e26d3d';
    ctx.stroke();

    // Legend bar top-right (clear of all vertices)
    const legX = w - 202, legY = 16;
    ctx.fillStyle = 'rgba(20,16,12,0.82)';
    ctx.fillRect(legX, legY, 186, 28);
    ctx.strokeStyle = 'rgba(233,180,76,0.28)';
    ctx.lineWidth = 1;
    ctx.strokeRect(legX, legY, 186, 28);
    for (let x = 0; x < 86; x++) {
      const [rc, gc, bc] = densityColor(x / 85);
      ctx.fillStyle = `rgb(${rc},${gc},${bc})`;
      ctx.fillRect(legX + 10 + x, legY + 9, 1.5, 10);
    }
    ctx.font = '600 10px "JetBrains Mono", monospace';
    ctx.fillStyle = '#b0a391';
    ctx.textAlign = 'left';
    ctx.fillText('Prior Density', legX + 102, legY + 18);
    ctx.restore();

    renderPhaseRing(nowSec);
  }

  function renderPhaseRing(nowSec) {
    const { ctx, w, h } = prepCanvas(phaseRingCanvas);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#14100c';
    ctx.fillRect(0, 0, w, h);

    const r = state.simplex.ratios;
    const onsets = [0, r[0], r[0] + r[1]];
    const colors = ['#e26d3d', '#e9b44c', '#4ba3c3'];
    const labels = ['Beat 1', 'Beat 2', 'Beat 3'];

    // Left: Circular phase ring
    const cx = 104, cy = h * 0.5, rad = 74;
    ctx.strokeStyle = '#332a22';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.stroke();

    // Arc segments colored by interval
    for (let i = 0; i < 3; i++) {
      const a0 = -Math.PI / 2 + onsets[i] * Math.PI * 2;
      const a1 = -Math.PI / 2 + (i < 2 ? onsets[i + 1] : 1) * Math.PI * 2;
      ctx.strokeStyle = colors[i];
      ctx.globalAlpha = 0.42;
      ctx.lineWidth = 7;
      ctx.beginPath();
      ctx.arc(cx, cy, rad, a0, a1);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // Inscribed triangle polygon
    ctx.strokeStyle = 'rgba(244, 237, 225, 0.35)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    onsets.forEach((f, i) => {
      const ang = -Math.PI / 2 + f * Math.PI * 2;
      const px = cx + Math.cos(ang) * rad;
      const py = cy + Math.sin(ang) * rad;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.closePath();
    ctx.stroke();

    // Live sweep hand
    let phase = 0;
    if (state.playing && state.activeTab === 'simplex' && sched.simplexCycleStart > 0) {
      const cycSec = state.simplex.cycleMs / 1000;
      phase = (((nowSec - sched.simplexCycleStart) % cycSec) + cycSec) % cycSec / cycSec;
      const ang = -Math.PI / 2 + phase * Math.PI * 2;
      ctx.strokeStyle = '#fffaf0';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + Math.cos(ang) * (rad + 4), cy + Math.sin(ang) * (rad + 4));
      ctx.stroke();
    }

    // Onset dots with strike flash
    onsets.forEach((f, i) => {
      const ang = -Math.PI / 2 + f * Math.PI * 2;
      const px = cx + Math.cos(ang) * rad;
      const py = cy + Math.sin(ang) * rad;
      let flash = 0;
      if (state.playing && state.activeTab === 'simplex') {
        for (const fl of sched.flashes) {
          if (fl.key === 'simplex' && fl.step === i && nowSec >= fl.time && nowSec - fl.time < 0.24) {
            flash = Math.max(flash, 1 - (nowSec - fl.time) / 0.24);
          }
        }
      }
      if (flash > 0) {
        ctx.beginPath();
        ctx.arc(px, py, 9 + flash * 12, 0, Math.PI * 2);
        ctx.fillStyle = colors[i];
        ctx.globalAlpha = flash * 0.35;
        ctx.fill();
        ctx.globalAlpha = 1;
      }
      ctx.beginPath();
      ctx.arc(px, py, 7 + flash * 2.5, 0, Math.PI * 2);
      ctx.fillStyle = colors[i];
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#14100c';
      ctx.stroke();
    });

    // Right: Horizontal interval bars & millisecond timing strip
    const bx = 212, bw = w - bx - 18;
    ctx.font = '700 11px "JetBrains Mono", monospace';
    ctx.fillStyle = '#b0a391';
    ctx.textAlign = 'left';
    ctx.fillText('ONE CYCLE INTERVAL GEOMETRY', bx, 34);

    // Proportional ribbon
    let curX = bx;
    for (let i = 0; i < 3; i++) {
      const segW = r[i] * bw;
      ctx.fillStyle = colors[i];
      ctx.globalAlpha = 0.85;
      ctx.fillRect(curX, 46, Math.max(2, segW - 2), 26);
      ctx.globalAlpha = 1;
      ctx.fillStyle = '#14100c';
      ctx.font = '700 11px "JetBrains Mono", monospace';
      if (segW > 34) {
        ctx.textAlign = 'center';
        ctx.fillText(`${Math.round(r[i] * 100)}%`, curX + segW / 2, 63);
      }
      curX += segW;
    }
    if (state.playing && state.activeTab === 'simplex') {
      const px = bx + phase * bw;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 42);
      ctx.lineTo(px, 76);
      ctx.stroke();
    }

    // Individual interval rows
    for (let i = 0; i < 3; i++) {
      const y = 104 + i * 32;
      const ms = Math.round(r[i] * state.simplex.cycleMs);
      ctx.fillStyle = colors[i];
      ctx.beginPath();
      ctx.arc(bx + 6, y - 4, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = '600 12px "JetBrains Mono", monospace';
      ctx.fillStyle = '#f4ede1';
      ctx.textAlign = 'left';
      ctx.fillText(`${labels[i]} →`, bx + 18, y);
      ctx.textAlign = 'right';
      ctx.fillStyle = colors[i];
      ctx.fillText(`${ms} ms  (${(r[i] * 100).toFixed(1)}%)`, w - 18, y);
    }
  }

  // ---------- Render Tab 2: Microtiming Magnifier & Senn/Witek Curves ----------
  const MICRO_VOICE_META = {
    samba: [
      { id: 'ganza', label: 'Ganzá (16ths)', color: '#4ba3c3' },
      { id: 'tamborim', label: 'Tamborim', color: '#e9b44c' },
      { id: 'surdoHigh', label: 'Surdo High', color: '#5bbf8a' },
      { id: 'surdoLow', label: 'Surdo Low', color: '#e26d3d' }
    ],
    dilla: [
      { id: 'hat', label: 'Hi-Hat (Grid)', color: '#4ba3c3' },
      { id: 'snare', label: 'Snare (Pocket)', color: '#e9b44c' },
      { id: 'kick', label: 'Kick (MPC Drag)', color: '#e26d3d' }
    ],
    malian: [
      { id: 'bell', label: 'Kenkeni Bell', color: '#4ba3c3' },
      { id: 'jembeSlap', label: 'Jembe Slap', color: '#e9b44c' },
      { id: 'jembeTone', label: 'Jembe Tone', color: '#5bbf8a' },
      { id: 'dundun', label: 'Dundun Bass', color: '#e26d3d' }
    ],
    syncopation: [
      { id: 'hat', label: 'Hi-Hat', color: '#4ba3c3' },
      { id: 'snare', label: 'Snare', color: '#e9b44c' },
      { id: 'kick', label: 'Kick', color: '#e26d3d' }
    ]
  };

  function getCurrentMicroData() {
    const m = state.micro;
    return RM.buildMicrotimingEvents(m.presetId, m.bpm, m.sennScale, {
      kickDragMs: m.dillaKickMs,
      snareDragMs: m.dillaSnareMs,
      hatSwingMs: m.dillaHatMs,
      malianMode: m.malianMode,
      witekLevel: m.witekLevel,
      customPattern: m.customWitek
    });
  }

  function renderMicro(nowSec) {
    const { ctx, w, h } = prepCanvas(microCanvas);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#14100c';
    ctx.fillRect(0, 0, w, h);

    const data = getCurrentMicroData();
    const voices = MICRO_VOICE_META[state.micro.presetId];
    const barSec = (4 * 60) / state.micro.bpm;
    const barMs = barSec * 1000;

    const leftPad = 114;
    const rightPad = 24;
    const plotW = w - leftPad - rightPad;

    // Top Beat Microscope Band (1 beat zoomed: 0.0 -> 1.0 beat)
    const microTop = 18;
    const microH = 72;
    ctx.fillStyle = '#1b1611';
    ctx.fillRect(leftPad, microTop, plotW, microH);
    ctx.strokeStyle = '#332a22';
    ctx.lineWidth = 1;
    ctx.strokeRect(leftPad, microTop, plotW, microH);

    ctx.font = '700 10px "JetBrains Mono", monospace';
    ctx.fillStyle = '#e9b44c';
    ctx.textAlign = 'left';
    ctx.fillText('BEAT 1', 16, microTop + 26);
    ctx.fillStyle = '#9c8f7d';
    ctx.fillText('MICROSCOPE', 16, microTop + 41);
    ctx.fillStyle = '#7e7264';
    ctx.fillText('Early ← 0 → Late', 16, microTop + 56);

    const subPerBeat = data.gridSubdivision / 4;
    const ibiMs = 60000 / state.micro.bpm;
    for (let s = 0; s < subPerBeat; s++) {
      const gx = leftPad + (s / subPerBeat) * plotW;
      ctx.strokeStyle = s === 0 ? 'rgba(233,180,76,0.45)' : 'rgba(244,237,225,0.16)';
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(gx, microTop);
      ctx.lineTo(gx, microTop + microH);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = '#7e7264';
      ctx.textAlign = 'center';
      ctx.fillText(s === 0 ? '1.0' : `sub ${s + 1}`, gx + 14, microTop + 13);
    }

    // Plot beat-1 hits inside microscope (beat < 1.0)
    const beat1Events = data.events.filter(e => e.beat < 1.0);
    const labeledSteps = new Set();
    beat1Events.forEach((ev) => {
      const vIdx = voices.findIndex(v => v.id === ev.voice);
      if (vIdx < 0) return;
      const vMeta = voices[vIdx];
      const gx = leftPad + ev.beat * plotW;
      const shiftPx = (ev.offsetMs / ibiMs) * plotW;
      const ax = Math.max(leftPad + 4, Math.min(leftPad + plotW - 4, gx + shiftPx));
      const y = microTop + 26 + (vIdx / Math.max(1, voices.length - 1)) * (microH - 38);

      // Deviation stem from rigid grid to actual hit
      if (Math.abs(ev.offsetMs) >= 1.5) {
        ctx.strokeStyle = ev.offsetMs < 0 ? '#4ba3c3' : '#e26d3d';
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.moveTo(gx, y);
        ctx.lineTo(ax, y);
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(ax, y, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = vMeta.color;
      ctx.fill();

      // Label each subdivision offset once cleanly (no overlapping duplicate text)
      const labelKey = `${ev.step}_${Math.round(ev.offsetMs)}`;
      if (Math.abs(ev.offsetMs) >= 4 && !labeledSteps.has(labelKey)) {
        labeledSteps.add(labelKey);
        ctx.font = '700 9.5px "JetBrains Mono", monospace';
        ctx.fillStyle = ev.offsetMs < 0 ? '#7fd0eb' : '#f59a73';
        ctx.textAlign = 'center';
        const sign = ev.offsetMs > 0 ? '+' : '';
        ctx.fillText(`${sign}${Math.round(ev.offsetMs)}ms`, Math.max(leftPad + 18, ax), y - 10);
      }
    });

    // Main 4-Beat Timeline Lanes
    const laneTop = 108;
    const laneAreaH = h - laneTop - 26;
    const laneH = laneAreaH / voices.length;

    // Beat & subdivision gridlines
    for (let s = 0; s <= data.gridSubdivision; s++) {
      const x = leftPad + (s / data.gridSubdivision) * plotW;
      const isBeat = (s % subPerBeat) === 0;
      ctx.strokeStyle = isBeat ? 'rgba(233, 180, 76, 0.34)' : 'rgba(244, 237, 225, 0.08)';
      ctx.lineWidth = isBeat ? 1.4 : 1;
      ctx.beginPath();
      ctx.moveTo(x, laneTop);
      ctx.lineTo(x, laneTop + laneAreaH);
      ctx.stroke();
      if (isBeat && s < data.gridSubdivision) {
        ctx.font = '700 11px "JetBrains Mono", monospace';
        ctx.fillStyle = '#e9b44c';
        ctx.textAlign = 'left';
        ctx.fillText(`Beat ${Math.floor(s / subPerBeat) + 1}`, x + 5, laneTop + laneAreaH + 16);
      }
    }

    // Voice lanes
    voices.forEach((v, idx) => {
      const yMid = laneTop + idx * laneH + laneH * 0.5;
      ctx.fillStyle = idx % 2 === 0 ? 'rgba(255,255,255,0.018)' : 'rgba(0,0,0,0)';
      ctx.fillRect(leftPad, laneTop + idx * laneH, plotW, laneH);
      ctx.strokeStyle = 'rgba(244,237,225,0.08)';
      ctx.beginPath();
      ctx.moveTo(leftPad, yMid);
      ctx.lineTo(leftPad + plotW, yMid);
      ctx.stroke();

      ctx.font = '700 11px "Inter", sans-serif';
      ctx.fillStyle = v.color;
      ctx.textAlign = 'right';
      ctx.fillText(v.label, leftPad - 12, yMid + 4);
    });

    // Plot hits with magnified offset vector arrows (3x visual magnification on 4-beat overview so ±18ms pops!)
    const visMag = 2.6;
    data.events.forEach((ev) => {
      const vIdx = voices.findIndex(v => v.id === ev.voice);
      if (vIdx < 0) return;
      const vMeta = voices[vIdx];
      const yMid = laneTop + vIdx * laneH + laneH * 0.5;
      const gx = leftPad + (ev.beat / 4) * plotW;
      const dx = ((ev.offsetMs / barMs) * plotW) * visMag;
      const ax = Math.max(leftPad + 3, Math.min(leftPad + plotW - 3, gx + dx));

      // Ghost marker on rigid grid
      ctx.strokeStyle = 'rgba(244,237,225,0.22)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(gx, yMid - 8);
      ctx.lineTo(gx, yMid + 8);
      ctx.stroke();

      // Deviation bar
      if (Math.abs(dx) > 1.2) {
        ctx.strokeStyle = ev.offsetMs < 0 ? 'rgba(75, 163, 195, 0.85)' : 'rgba(226, 109, 61, 0.85)';
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(gx, yMid);
        ctx.lineTo(ax, yMid);
        ctx.stroke();
      }

      // Flash glow if recently fired
      let flash = 0;
      if (state.playing && state.activeTab === 'micro') {
        for (const fl of sched.flashes) {
          if (fl.key === 'micro' && fl.voice === ev.voice && fl.step === ev.step && nowSec >= fl.time && nowSec - fl.time < 0.2) {
            flash = Math.max(flash, 1 - (nowSec - fl.time) / 0.2);
          }
        }
      }

      if (flash > 0) {
        ctx.beginPath();
        ctx.arc(ax, yMid, 7 + flash * 10, 0, Math.PI * 2);
        ctx.fillStyle = vMeta.color;
        ctx.globalAlpha = flash * 0.35;
        ctx.fill();
        ctx.globalAlpha = 1;
      }

      ctx.beginPath();
      ctx.arc(ax, yMid, 4.8 + ev.vel * 2 + flash * 2, 0, Math.PI * 2);
      ctx.fillStyle = vMeta.color;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = '#14100c';
      ctx.stroke();
    });

    // Live playhead
    if (state.playing && state.activeTab === 'micro' && sched.microBarStart > 0) {
      const frac = (((nowSec - sched.microBarStart) % barSec) + barSec) % barSec / barSec;
      const px = leftPad + frac * plotW;
      ctx.strokeStyle = 'rgba(255, 250, 240, 0.85)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, laneTop);
      ctx.lineTo(px, laneTop + laneAreaH);
      ctx.stroke();

      // Update Witek step-editor active column highlight
      if (state.micro.presetId === 'syncopation') {
        const curStep = Math.floor(frac * 16) % 16;
        highlightWitekCol(curStep);
      }
    } else if (state.micro.presetId === 'syncopation') {
      highlightWitekCol(-1);
    }

    renderCurveCanvas();
  }

  function renderCurveCanvas() {
    const { ctx, w, h } = prepCanvas(curveCanvas);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#14100c';
    ctx.fillRect(0, 0, w, h);

    const padL = 56, padR = 26, padT = 26, padB = 34;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    if (state.micro.presetId === 'syncopation') {
      // Witek et al. (2014) Inverted-U Curve
      curveTitle.textContent = 'Witek et al. (2014) — Syncopation Inverted-U Curve';
      curveBadge.textContent = 'PLOS ONE e94446 · Motor Gap-Filling Peak';

      // Grid
      ctx.strokeStyle = 'rgba(244,237,225,0.08)';
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const y = padT + (i / 4) * ph;
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
      }

      // Sweet-spot band (S = 16..34)
      const xS1 = padL + (16 / 65) * pw;
      const xS2 = padL + (34 / 65) * pw;
      ctx.fillStyle = 'rgba(233, 180, 76, 0.11)';
      ctx.fillRect(xS1, padT, xS2 - xS1, ph);
      ctx.font = '700 10px "JetBrains Mono", monospace';
      ctx.fillStyle = '#e9b44c';
      ctx.textAlign = 'center';
      ctx.fillText('OPTIMAL GROOVE POCKET', (xS1 + xS2) / 2, padT + 14);

      // Draw Desire to Move & Pleasure curves
      const drawSeries = (key, color, dashed) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.6;
        ctx.setLineDash(dashed ? [6, 4] : []);
        ctx.beginPath();
        for (let s = 0; s <= 65; s++) {
          const val = RM.witekGrooveCurve(s)[key];
          const x = padL + (s / 65) * pw;
          const y = padT + (1 - val) * ph;
          if (s === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      };
      drawSeries('pleasure', '#e9b44c', true);
      drawSeries('move', '#e26d3d', false);

      // Current pattern marker
      const curS = RM.computeKitSyncopation(state.micro.customWitek.kick, state.micro.customWitek.snare);
      const curVal = RM.witekGrooveCurve(curS);
      const cx = padL + (Math.min(65, curS) / 65) * pw;

      ctx.strokeStyle = 'rgba(255,250,240,0.65)';
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + ph); ctx.stroke();

      ctx.beginPath();
      ctx.arc(cx, padT + (1 - curVal.move) * ph, 6.5, 0, Math.PI * 2);
      ctx.fillStyle = '#e26d3d';
      ctx.fill();
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(cx, padT + (1 - curVal.pleasure) * ph, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = '#e9b44c';
      ctx.fill();
      ctx.stroke();

      // Axis labels & legend
      ctx.font = '600 10.5px "JetBrains Mono", monospace';
      ctx.fillStyle = '#a59a8a';
      ctx.textAlign = 'center';
      [0, 15, 30, 45, 60].forEach(s => {
        ctx.fillText(String(s), padL + (s / 65) * pw, h - 12);
      });
      ctx.fillText('Longuet-Higgins & Lee Syncopation Index (S)', padL + pw * 0.5, h - 2);

      ctx.textAlign = 'right';
      ctx.fillStyle = '#e26d3d';
      ctx.fillText('— Desire to Move', padL + pw, padT + 14);
      ctx.fillStyle = '#e9b44c';
      ctx.fillText('--- Aesthetic Pleasure', padL + pw, padT + 28);
    } else {
      // Senn et al. (2016) High Groove Zone
      curveTitle.textContent = 'Senn et al. (2016) — The "High Groove Zone"';
      curveBadge.textContent = '0%–100% Plateau · r = 0.148 Mind–Body Gap';

      // Shaded High Groove Zone (0% to 100%)
      const x100 = padL + 0.5 * pw;
      ctx.fillStyle = 'rgba(91, 191, 138, 0.10)';
      ctx.fillRect(padL, padT, x100 - padL, ph);
      ctx.fillStyle = 'rgba(227, 112, 130, 0.08)';
      ctx.fillRect(x100, padT, pw * 0.5, ph);

      ctx.font = '700 10px "JetBrains Mono", monospace';
      ctx.fillStyle = '#5bbf8a';
      ctx.textAlign = 'center';
      ctx.fillText('HIGH GROOVE ZONE (0%–100%)', padL + pw * 0.25, padT + 14);
      ctx.fillStyle = '#e37082';
      ctx.fillText('EXAGGERATED / IRRITATION CLIFF (>110%)', padL + pw * 0.75, padT + 14);

      // Gridlines
      ctx.strokeStyle = 'rgba(244,237,225,0.08)';
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const y = padT + (i / 4) * ph;
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
      }

      const drawCurve = (key, color, dashed) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.5;
        ctx.setLineDash(dashed ? [5, 4] : []);
        ctx.beginPath();
        for (let s = 0; s <= 200; s += 2) {
          const val = RM.sennHighGrooveZone(s)[key];
          const x = padL + (s / 200) * pw;
          const y = padT + (1 - val) * ph;
          if (s === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      };
      drawCurve('headMotion', '#4ba3c3', true);
      drawCurve('irritation', '#e37082', false);
      drawCurve('groove', '#e9b44c', false);

      // Live vertical cursor
      const curS = state.micro.sennScale;
      const curV = RM.sennHighGrooveZone(curS);
      const cx = padL + (curS / 200) * pw;

      ctx.strokeStyle = 'rgba(255,250,240,0.75)';
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + ph); ctx.stroke();

      [
        ['groove', '#e9b44c'],
        ['irritation', '#e37082'],
        ['headMotion', '#4ba3c3']
      ].forEach(([k, col]) => {
        ctx.beginPath();
        ctx.arc(cx, padT + (1 - curV[k]) * ph, 5.5, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = '#fff';
        ctx.stroke();
      });

      // X-axis ticks
      ctx.font = '600 10.5px "JetBrains Mono", monospace';
      ctx.fillStyle = '#a59a8a';
      ctx.textAlign = 'center';
      [0, 50, 100, 150, 200].forEach(s => {
        const lbl = s === 0 ? '0% (Quant)' : s === 100 ? '100% (Expert)' : `${s}%`;
        ctx.fillText(lbl, padL + (s / 200) * pw, h - 10);
      });

      // Legend cleanly below the curves along plot floor
      ctx.textAlign = 'left';
      ctx.fillStyle = '#e9b44c';
      ctx.fillText('— Groove Rating', padL + 8, padT + ph - 6);
      ctx.fillStyle = '#e37082';
      ctx.fillText('— Irritation', padL + 132, padT + ph - 6);
      ctx.fillStyle = '#4ba3c3';
      ctx.fillText('--- Periodic Head Motion (r = 0.148)', padL + 230, padT + ph - 6);
    }
  }

  // ---------- Render Tab 3: Bachata 8-Count Compass & 5-Voice Timeline ----------
  function renderBachata(nowSec) {
    const { ctx, w, h } = prepCanvas(bachataCanvas);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#14100c';
    ctx.fillRect(0, 0, w, h);

    const sec = RM.BACHATA_SECTIONS[state.bachata.sectionId];
    const leftPad = 94;
    const rightPad = 20;
    const plotW = w - leftPad - rightPad;

    // Determine live step (0..31)
    const stepDurSec = 60 / state.bachata.bpm / 4;
    const loopDurSec = stepDurSec * 32;
    let curStepFloat = 0;
    let curStep = -1;
    if (state.playing && state.activeTab === 'bachata' && sched.bachataLoopStart > 0) {
      const elapsed = (((nowSec - sched.bachataLoopStart) % loopDurSec) + loopDurSec) % loopDurSec;
      curStepFloat = elapsed / stepDurSec;
      curStep = Math.floor(curStepFloat) % 32;
      const beatNum = Math.floor(curStep / 4) + 1;
      bachataCountBadge.textContent = `Count ${beatNum}${beatNum === 4 || beatNum === 8 ? ' (HIP TAP!)' : ''} · ${beatNum <= 4 ? 'Am' : 'E7'}`;
    }

    // Top Band: 8-Count Dancer Footwork & Hip-Tap Compass
    const topY = 16;
    const topH = 66;
    const beatW = plotW / 8;
    const stepLabels = ['L Step', 'R Close', 'L Step', 'R TAP!', 'R Step', 'L Close', 'R Step', 'L TAP!'];

    ctx.font = '700 10px "JetBrains Mono", monospace';
    ctx.fillStyle = '#e9b44c';
    ctx.textAlign = 'right';
    ctx.fillText('8-COUNT', leftPad - 12, topY + 26);
    ctx.fillStyle = '#9c8f7d';
    ctx.fillText('FOOTWORK', leftPad - 12, topY + 41);

    for (let b = 0; b < 8; b++) {
      const bx = leftPad + b * beatW;
      const isTap = (b === 3 || b === 7);
      const isActive = curStep >= 0 && Math.floor(curStep / 4) === b;

      ctx.fillStyle = isActive
        ? (isTap ? 'rgba(226, 109, 61, 0.34)' : 'rgba(233, 180, 76, 0.22)')
        : (isTap ? 'rgba(226, 109, 61, 0.11)' : '#1c1712');
      ctx.fillRect(bx + 2, topY, beatW - 4, topH);

      ctx.strokeStyle = isActive ? '#fff3dc' : (isTap ? 'rgba(226, 109, 61, 0.55)' : '#322921');
      ctx.lineWidth = isActive ? 2 : 1;
      ctx.strokeRect(bx + 2, topY, beatW - 4, topH);

      ctx.font = '700 16px "JetBrains Mono", monospace';
      ctx.fillStyle = isTap ? '#f39166' : '#f4ede1';
      ctx.textAlign = 'center';
      ctx.fillText(String(b + 1), bx + beatW * 0.5, topY + 28);

      ctx.font = '600 10px "Inter", sans-serif';
      ctx.fillStyle = isTap ? '#ffd0ba' : '#a59a8a';
      ctx.fillText(stepLabels[b], bx + beatW * 0.5, topY + 47);

      if (b === 0 || b === 4) {
        ctx.font = '700 9.5px "JetBrains Mono", monospace';
        ctx.fillStyle = '#4ba3c3';
        ctx.textAlign = 'left';
        ctx.fillText(b === 0 ? 'Am' : 'E7', bx + 7, topY + 14);
      }
    }

    // 5-Voice 32-Step Timeline
    const lanes = [
      { key: 'requinto', label: 'Requinto', color: '#c97bdb' },
      { key: 'segunda',  label: 'Segunda',  color: '#5bbf8a' },
      { key: 'bongo',    label: 'Bongó',    color: '#e26d3d' },
      { key: 'guira',    label: 'Güira',    color: '#e9b44c' },
      { key: 'bass',     label: 'Bass',     color: '#4ba3c3' }
    ];
    const laneTop = 98;
    const laneAreaH = h - laneTop - 22;
    const laneH = laneAreaH / lanes.length;
    const stepW = plotW / 32;

    // Vertical gridlines
    for (let s = 0; s <= 32; s++) {
      const x = leftPad + s * stepW;
      const isBar = s % 16 === 0;
      const isBeat = s % 4 === 0;
      ctx.strokeStyle = isBar ? 'rgba(233,180,76,0.5)' : isBeat ? 'rgba(244,237,225,0.16)' : 'rgba(244,237,225,0.05)';
      ctx.lineWidth = isBar ? 1.8 : 1;
      ctx.beginPath();
      ctx.moveTo(x, laneTop);
      ctx.lineTo(x, laneTop + laneAreaH);
      ctx.stroke();
    }

    const anySolo = Object.values(state.bachata.mixer).some(m => m.solo);

    lanes.forEach((lane, lIdx) => {
      const m = state.bachata.mixer[lane.key];
      const audible = !m.mute && (!anySolo || m.solo);
      const y0 = laneTop + lIdx * laneH;
      const yMid = y0 + laneH * 0.5;

      ctx.fillStyle = lIdx % 2 === 0 ? 'rgba(255,255,255,0.018)' : 'rgba(0,0,0,0)';
      ctx.fillRect(leftPad, y0, plotW, laneH);

      ctx.font = '700 11.5px "Inter", sans-serif';
      ctx.fillStyle = audible ? lane.color : '#5a5046';
      ctx.textAlign = 'right';
      ctx.fillText(lane.label, leftPad - 12, yMid + 4);

      const arr = sec[lane.key];
      ctx.globalAlpha = audible ? 1 : 0.22;

      for (let s = 0; s < 32; s++) {
        const val = arr[s];
        if (!val || val === '.') continue;
        const offMs = RM.bachataStepOffsetMs(s, lane.key, state.bachata.influencePocket);
        const shiftPx = (offMs / (stepDurSec * 1000)) * stepW * 0.65;
        const cx = leftPad + (s + 0.5) * stepW + shiftPx;
        const isLit = curStep === s;

        if (lane.key === 'bongo') {
          if (val === 'h') {
            // Resonant open hembra pop (large glowing circle)
            ctx.beginPath();
            ctx.arc(cx, yMid, isLit ? 10 : 8, 0, Math.PI * 2);
            ctx.fillStyle = '#e26d3d';
            ctx.fill();
            ctx.strokeStyle = '#ffd5be';
            ctx.lineWidth = 2;
            ctx.stroke();
          } else if (val === 's') {
            // Crisp slap diamond
            ctx.save();
            ctx.translate(cx, yMid);
            ctx.rotate(Math.PI / 4);
            const sz = isLit ? 7.5 : 5.8;
            ctx.fillStyle = '#f5a676';
            ctx.fillRect(-sz, -sz, sz * 2, sz * 2);
            ctx.restore();
          } else {
            // Macho tap
            ctx.beginPath();
            ctx.arc(cx, yMid, isLit ? 6 : 4.2, 0, Math.PI * 2);
            ctx.fillStyle = '#c85b30';
            ctx.fill();
          }
        } else if (lane.key === 'guira') {
          const barH = val === 'a' ? laneH * 0.62 : val === 'o' ? laneH * 0.44 : laneH * 0.24;
          ctx.fillStyle = val === 'a' ? '#ffd978' : val === 'o' ? '#e9b44c' : '#a88135';
          ctx.fillRect(cx - (isLit ? 4 : 3), yMid - barH / 2, isLit ? 8 : 6, barH);
        } else if (lane.key === 'bass') {
          // Pitch height encodes MIDI note (40..52)
          const norm = (val - 39) / 14;
          const py = y0 + laneH - 10 - norm * (laneH - 20);
          ctx.beginPath();
          ctx.arc(cx, py, isLit ? 7.5 : 5.5, 0, Math.PI * 2);
          ctx.fillStyle = '#4ba3c3';
          ctx.fill();
          if (isLit) {
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1.8;
            ctx.stroke();
          }
        } else if (lane.key === 'segunda') {
          const rSz = val === 4 ? 6.5 : 4.5;
          const py = val === 4 ? yMid : y0 + laneH - 10 - (val / 3.5) * (laneH - 18);
          ctx.fillStyle = '#5bbf8a';
          ctx.fillRect(cx - rSz, py - 4, rSz * 2, 8);
        } else if (lane.key === 'requinto') {
          const norm = (val - 67) / 13;
          const py = y0 + laneH - 9 - norm * (laneH - 18);
          ctx.beginPath();
          ctx.arc(cx, py, isLit ? 6.8 : 4.6, 0, Math.PI * 2);
          ctx.fillStyle = '#c97bdb';
          ctx.fill();
        }
      }
      ctx.globalAlpha = 1;
    });

    // Playhead
    if (curStep >= 0) {
      const px = leftPad + (curStepFloat / 32) * plotW;
      ctx.strokeStyle = 'rgba(255, 250, 240, 0.85)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, laneTop);
      ctx.lineTo(px, laneTop + laneAreaH);
      ctx.stroke();
    }

    // Legend footer inside canvas
    ctx.font = '600 10px "JetBrains Mono", monospace';
    ctx.fillStyle = '#9c8f7d';
    ctx.textAlign = 'left';
    ctx.fillText('Bongó: ● Macho   ◆ Slap   ◉ Open Hembra (Beats 4 & 8)   |   Güira: ▮ Choke / Shimmer / Accent', leftPad, h - 6);
  }

  // ---------- Sample-Accurate Audio Scheduler ----------
  function pushFlash(item) {
    sched.flashes.push(item);
    if (sched.flashes.length > 96) {
      sched.flashes.splice(0, sched.flashes.length - 64);
    }
  }

  function schedulerTick() {
    if (!state.playing) return;
    const ctx = audio.ctx;
    if (!ctx) return;
    const now = ctx.currentTime;
    const horizon = now + sched.lookaheadSec;

    if (state.activeTab === 'simplex') {
      const cycSec = state.simplex.cycleMs / 1000;
      while (sched.simplexNextTime < horizon) {
        const beatIdx = sched.simplexNextBeatIdx;
        const t = sched.simplexNextTime;
        audio.playSimplexBeat(beatIdx, t, beatIdx === 0 ? 0.96 : 0.84);
        if (state.rigidClick && beatIdx === 0) {
          audio.playClick(t, true);
          audio.playClick(t + cycSec / 3, false);
          audio.playClick(t + (2 * cycSec) / 3, false);
        }
        if (beatIdx === 0) {
          sched.simplexCycleStart = t;
        }
        pushFlash({ key: 'simplex', step: beatIdx, time: t });
        const dur = state.simplex.ratios[beatIdx] * cycSec;
        sched.simplexNextTime += Math.max(0.04, dur);
        sched.simplexNextBeatIdx = (beatIdx + 1) % 3;
      }
    } else if (state.activeTab === 'micro') {
      const barSec = (4 * 60) / state.micro.bpm;
      const beatSec = 60 / state.micro.bpm;
      while (sched.microNextBarTime < horizon) {
        const barStart = sched.microNextBarTime;
        sched.microBarStart = barStart;
        const data = getCurrentMicroData();

        // Schedule rigid click if enabled
        if (state.rigidClick) {
          for (let b = 0; b < 4; b++) {
            audio.playClick(barStart + b * beatSec, b === 0);
          }
        }

        // Schedule every microtimed voice hit with ±1 ms precision!
        data.events.forEach((ev) => {
          let t = barStart + ev.beat * beatSec + ev.offsetMs / 1000;
          if (t < now - 0.01) t = now; // safeguard if first note pulled slightly negative on bar 0
          audio.playVoice(ev.voice, t, ev.vel);
          pushFlash({ key: 'micro', voice: ev.voice, step: ev.step, time: t });
        });

        sched.microNextBarTime += barSec;
      }
    } else if (state.activeTab === 'bachata') {
      const stepDur = 60 / state.bachata.bpm / 4;
      const sec = RM.BACHATA_SECTIONS[state.bachata.sectionId];
      const mix = state.bachata.mixer;
      const anySolo = Object.values(mix).some(m => m.solo);
      const gainOf = (k) => {
        const m = mix[k];
        if (m.mute || (anySolo && !m.solo)) return 0;
        return m.gain;
      };

      while (sched.bachataNextStepTime < horizon) {
        const s = sched.bachataNextStep;
        const baseT = sched.bachataNextStepTime;
        if (s === 0) sched.bachataLoopStart = baseT;

        if (state.rigidClick && s % 4 === 0) {
          audio.playClick(baseT, s === 0 || s === 16);
        }

        const p = state.bachata.influencePocket;
        // Bongo
        const gBongo = gainOf('bongo');
        const bCode = sec.bongo[s];
        if (gBongo > 0 && bCode !== '.') {
          const t = Math.max(now, baseT + RM.bachataStepOffsetMs(s, 'bongo', p) / 1000);
          const vName = bCode === 'h' ? 'bongoHembra' : bCode === 's' ? 'bongoSlap' : 'bongoMacho';
          audio.playVoice(vName, t, gBongo);
        }

        // Guira
        const gGuira = gainOf('guira');
        const gCode = sec.guira[s];
        if (gGuira > 0 && gCode !== '.') {
          const t = Math.max(now, baseT + RM.bachataStepOffsetMs(s, 'guira', p) / 1000);
          const vName = gCode === 'a' ? 'guiraAccent' : gCode === 'o' ? 'guiraOpen' : 'guiraClosed';
          audio.playVoice(vName, t, gGuira * 0.85);
        }

        // Bass
        const gBass = gainOf('bass');
        const bassMidi = sec.bass[s];
        if (gBass > 0 && bassMidi > 0) {
          const t = Math.max(now, baseT + RM.bachataStepOffsetMs(s, 'bass', p) / 1000);
          audio.playVoice('bass', t, gBass, bassMidi);
        }

        // Segunda
        const gSeg = gainOf('segunda');
        const segType = sec.segunda[s];
        if (gSeg > 0 && segType > 0) {
          const t = Math.max(now, baseT + RM.bachataStepOffsetMs(s, 'segunda', p) / 1000);
          audio.playVoice('segunda', t, gSeg, s >= 16 ? 1 : 0, segType);
        }

        // Requinto
        const gReq = gainOf('requinto');
        const reqMidi = sec.requinto[s];
        if (gReq > 0 && reqMidi > 0) {
          const t = Math.max(now, baseT + RM.bachataStepOffsetMs(s, 'requinto', p) / 1000);
          audio.playVoice('requinto', t, gReq, reqMidi);
        }

        sched.bachataNextStepTime += stepDur;
        sched.bachataNextStep = (s + 1) % 32;
      }
    }
  }

  function resetClockForActiveTab() {
    const now = audio.ctx ? audio.ctx.currentTime : 0;
    const startT = now + 0.05;
    sched.flashes = [];
    sched.simplexCycleStart = startT;
    sched.simplexNextTime = startT;
    sched.simplexNextBeatIdx = 0;

    sched.microBarStart = startT;
    sched.microNextBarTime = startT;

    sched.bachataLoopStart = startT;
    sched.bachataNextStepTime = startT;
    sched.bachataNextStep = 0;
  }

  function renderActiveTab() {
    const nowSec = audio.now();
    if (state.activeTab === 'simplex') renderSimplex(nowSec);
    else if (state.activeTab === 'micro') renderMicro(nowSec);
    else renderBachata(nowSec);
  }

  function animLoop() {
    if (!state.playing) {
      sched.rafId = null;
      return;
    }
    renderActiveTab();
    sched.rafId = requestAnimationFrame(animLoop);
  }

  function startPlayback() {
    audio.ensureContext();
    state.playing = true;
    resetClockForActiveTab();
    playBtn.textContent = '■ Pause';
    playBtn.classList.add('playing');
    if (sched.timerId) clearInterval(sched.timerId);
    sched.timerId = setInterval(schedulerTick, 25);
    schedulerTick();
    if (!sched.rafId) sched.rafId = requestAnimationFrame(animLoop);
  }

  function stopPlayback() {
    state.playing = false;
    playBtn.textContent = '▶ Play Groove';
    playBtn.classList.remove('playing');
    if (sched.timerId) {
      clearInterval(sched.timerId);
      sched.timerId = null;
    }
    if (sched.rafId) {
      cancelAnimationFrame(sched.rafId);
      sched.rafId = null;
    }
    audio.suspend();
    renderActiveTab();
  }

  // ---------- UI Sync Functions ----------
  function updateSimplexReadouts() {
    const r = state.simplex.ratios;
    const info = RM.formatSmallRatio(r);
    const ms = r.map(v => Math.round(v * state.simplex.cycleMs));
    const prof = RM.CULTURAL_PRIORS[state.simplex.cultureId];
    const conc = RM.computeSimplexConcentration(state.simplex.cultureId, 32);

    simplexCultureBadge.textContent = prof.name;
    simplexRatioBadge.textContent = info.nearest;
    simplexPctVal.textContent = info.pctStr;
    simplexMsVal.textContent = `${ms[0]} · ${ms[1]} · ${ms[2]}`;
    simplexConcVal.textContent = `${(conc.topThirdMass * 100).toFixed(1)}%`;

    const approxBpm = Math.round((3 * 60000) / state.simplex.cycleMs);
    simplexCycleVal.textContent = `${state.simplex.cycleMs} ms (~${approxBpm} pulse/m)`;

    // Highlight active landmark button if close
    document.querySelectorAll('#landmarkBtns .chip-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.landmark === state.simplex.activeLandmarkId);
    });
    document.querySelectorAll('#cultureBtns .chip-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.culture === state.simplex.cultureId);
    });
  }

  const MICRO_NOTES = {
    samba: '<strong>Brazilian Samba (Gerischer 2006; Gouyon 2007; Naveda &amp; Leman 2009):</strong> The 3rd and 4th sixteenth-notes inside each beat pull systematically ahead of the rigid grid by ~18–24 ms (proportional to tempo), locking into dancers\' periodic body kinetics. Flip <strong>A/B: Quantized</strong> to feel the samba bounce vanish.',
    dilla: '<strong>J Dilla — "Conflicted Time" (Dan Charnas):</strong> Instead of global MPC swing, Dilla layered a <em>dead-straight</em> hi-hat grid against late, unquantized kicks (+24 ms) and laid-back snares (+18 ms). Toggle <strong>Rigid Click</strong> or drag the Kick/Snare sliders independently to feel two simultaneous clocks rub against each other.',
    malian: '<strong>Malian Non-Isochronous Meter (Polak &amp; London 2014, <em>MTO</em> 20.1):</strong> In Segu Bambara <em>Ngòn Fariman</em> (<code>41:31:28</code>) and Khasonka <em>Bire</em> (<code>59:41</code>), uneven beat subdivisions are NOT expressive deviations from a straight grid — they ARE the stable local metric clock. Sweep the scale slider from 0% (rigid European grid) to 100% (Malian grid)!',
    syncopation: '<strong>Syncopation Inverted-U (Witek et al. 2014, <em>PLOS ONE</em> e94446):</strong> Pure audio entropy fails to predict groove. Moderate syncopation leaves strong beats open right after an offbeat hit — inviting your body to fill the gap. Too much syncopation collapses the metric anchor. Click any cell below to watch the real LHL score move on the curve!'
  };

  function updateMicroUI() {
    const m = state.micro;
    const presetNames = {
      samba: 'Brazilian Samba (−18 ms)',
      dilla: 'J Dilla (Straight + Swung Friction)',
      malian: m.malianMode === 'ternary' ? 'Malian 41:31:28 (Ngòn Fariman)' : 'Malian 59:41 (Khasonka Bire)',
      syncopation: 'Witek 2014 Syncopation Lab'
    };
    microPresetBadge.textContent = presetNames[m.presetId];
    microNoteBox.innerHTML = MICRO_NOTES[m.presetId];
    microBpmVal.textContent = `${m.bpm} BPM`;

    const sLbl = m.sennScale === 0 ? '0% (Quantized)'
      : m.sennScale <= 105 ? `${m.sennScale}% (High Groove)`
      : `${m.sennScale}% (Exaggerated!)`;
    sennScaleVal.textContent = sLbl;
    abQuantBtn.textContent = m.sennScale === 0 ? 'A/B: Quantized (0%)' : `A/B: Living (${m.sennScale}%)`;

    dillaControls.style.display = m.presetId === 'dilla' ? 'block' : 'none';
    malianControls.style.display = m.presetId === 'malian' ? 'block' : 'none';
    witekControls.style.display = m.presetId === 'syncopation' ? 'block' : 'none';
    witekEditorWrap.style.display = m.presetId === 'syncopation' ? 'block' : 'none';

    dillaKickVal.textContent = `${m.dillaKickMs >= 0 ? '+' : ''}${m.dillaKickMs} ms`;
    dillaSnareVal.textContent = `${m.dillaSnareMs >= 0 ? '+' : ''}${m.dillaSnareMs} ms`;
    dillaHatVal.textContent = m.dillaHatMs === 0 ? '0 ms (Straight!)' : `+${m.dillaHatMs} ms`;

    if (m.presetId === 'syncopation') {
      const sScore = RM.computeKitSyncopation(m.customWitek.kick, m.customWitek.snare);
      const wCurve = RM.witekGrooveCurve(sScore);
      const preset = RM.WITEK_PATTERNS[m.witekLevel];
      witekLevelVal.textContent = `${m.witekLevel} / 6 — ${preset.name.split(' (')[0]}`;
      witekPresetDesc.textContent = preset.desc;
      witekScoreBadge.textContent = `LHL Syncopation Score: ${sScore}`;
      mStat1K.textContent = 'Syncopation S';
      mStat1V.textContent = String(sScore);
      mStat2K.textContent = 'Desire to Move';
      mStat2V.textContent = `${Math.round(wCurve.move * 100)}%`;
      mStat3K.textContent = 'Pleasure';
      mStat3V.textContent = `${Math.round(wCurve.pleasure * 100)}%`;
    } else {
      const data = getCurrentMicroData();
      const meanAbs = data.events.reduce((acc, e) => acc + Math.abs(e.offsetMs), 0) / Math.max(1, data.events.length);
      const senn = RM.sennHighGrooveZone(m.sennScale);
      mStat1K.textContent = 'Mean |Offset|';
      mStat1V.textContent = `${meanAbs.toFixed(1)} ms`;
      mStat2K.textContent = 'Groove Rating';
      mStat2V.textContent = `${Math.round(senn.groove * 100)}%`;
      mStat3K.textContent = 'Irritation';
      mStat3V.textContent = `${Math.round(senn.irritation * 100)}%`;
    }

    document.querySelectorAll('#microPresetBtns .chip-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.preset === m.presetId);
    });
    document.querySelectorAll('#malianControls .chip-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.malian === m.malianMode);
    });
  }

  function buildWitekStepGrid() {
    witekStepGrid.innerHTML = '';
    const rows = [
      { key: 'hat', label: 'Hi-Hat', cls: 'on-hat' },
      { key: 'snare', label: 'Snare', cls: 'on-snare' },
      { key: 'kick', label: 'Kick', cls: 'on-kick' }
    ];
    rows.forEach((row) => {
      const lbl = document.createElement('div');
      lbl.className = 'step-row-lbl';
      lbl.textContent = row.label;
      witekStepGrid.appendChild(lbl);

      for (let i = 0; i < 16; i++) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'step-cell' + (i % 4 === 0 ? ' beat-start' : '') + (state.micro.customWitek[row.key][i] ? ` ${row.cls}` : '');
        btn.dataset.row = row.key;
        btn.dataset.step = String(i);
        btn.title = `${row.label} step ${i + 1}`;
        btn.addEventListener('click', () => {
          const cur = state.micro.customWitek[row.key][i];
          state.micro.customWitek[row.key][i] = cur ? 0 : 1;
          btn.classList.toggle(row.cls, !cur);
          updateMicroUI();
          renderActiveTab();
        });
        witekStepGrid.appendChild(btn);
      }
    });
  }

  let lastLitWitekCol = -1;
  function highlightWitekCol(col) {
    if (col === lastLitWitekCol) return;
    lastLitWitekCol = col;
    const cells = witekStepGrid.querySelectorAll('.step-cell');
    cells.forEach((c) => {
      c.classList.toggle('playing-col', Number(c.dataset.step) === col);
    });
  }

  function buildBachataMixer() {
    bachataMixerEl.innerHTML = '';
    Object.keys(state.bachata.mixer).forEach((key) => {
      const m = state.bachata.mixer[key];
      const row = document.createElement('div');
      row.className = 'mix-row';

      const name = document.createElement('div');
      name.className = 'mix-name';
      name.innerHTML = `<span class="mix-dot" style="background:${m.color}"></span><span>${m.label}</span>`;

      const soloBtn = document.createElement('button');
      soloBtn.type = 'button';
      soloBtn.className = 'mini-btn' + (m.solo ? ' solo-on' : '');
      soloBtn.textContent = 'S';
      soloBtn.title = `Solo ${m.label}`;
      soloBtn.addEventListener('click', () => {
        m.solo = !m.solo;
        if (m.solo) m.mute = false;
        buildBachataMixer();
        renderActiveTab();
      });

      const muteBtn = document.createElement('button');
      muteBtn.type = 'button';
      muteBtn.className = 'mini-btn' + (m.mute ? ' mute-on' : '');
      muteBtn.textContent = 'M';
      muteBtn.title = `Mute ${m.label}`;
      muteBtn.addEventListener('click', () => {
        m.mute = !m.mute;
        if (m.mute) m.solo = false;
        buildBachataMixer();
        renderActiveTab();
      });

      const slider = document.createElement('input');
      slider.type = 'range';
      slider.min = '0';
      slider.max = '100';
      slider.value = String(Math.round(m.gain * 100));

      const pct = document.createElement('div');
      pct.className = 'mix-pct';
      pct.textContent = `${Math.round(m.gain * 100)}%`;

      slider.addEventListener('input', () => {
        m.gain = Number(slider.value) / 100;
        pct.textContent = `${slider.value}%`;
      });

      row.appendChild(name);
      row.appendChild(soloBtn);
      row.appendChild(muteBtn);
      row.appendChild(slider);
      row.appendChild(pct);
      bachataMixerEl.appendChild(row);
    });
  }

  function updateBachataUI() {
    const sec = RM.BACHATA_SECTIONS[state.bachata.sectionId];
    bachataNoteBox.innerHTML = `<strong>${sec.name} (${sec.role}):</strong> ${sec.summary}`;
    bachataBpmVal.textContent = `${state.bachata.bpm} BPM`;
    const pPct = Math.round(state.bachata.influencePocket * 100);
    bachataPocketVal.textContent = pPct === 0 ? '0% Traditional'
      : pPct < 55 ? `${pPct}% Subtle Pocket`
      : `${pPct}% Influence Feel`;

    document.querySelectorAll('#bachataSectionBtns .sec-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.sec === state.bachata.sectionId);
    });
  }

  // ---------- Populate Dynamic Controls ----------
  Object.values(RM.CULTURAL_PRIORS).forEach((prof) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'chip-btn secondary' + (prof.id === state.simplex.cultureId ? ' active' : '');
    btn.dataset.culture = prof.id;
    btn.textContent = prof.name.split(' (')[0];
    btn.title = prof.subtitle;
    btn.addEventListener('click', () => {
      state.simplex.cultureId = prof.id;
      state.simplex.heatmapCache = null;
      simplexLandmarkNote.innerHTML = `<strong>${prof.name}:</strong> ${prof.subtitle}`;
      updateSimplexReadouts();
      renderActiveTab();
    });
    cultureBtnsEl.appendChild(btn);
  });

  RM.SIMPLEX_LANDMARKS.forEach((lm) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'chip-btn' + (lm.id === state.simplex.activeLandmarkId ? ' active' : '');
    btn.dataset.landmark = lm.id;
    btn.textContent = `${lm.label} ${lm.name.split(' ')[0]}`;
    btn.addEventListener('click', () => {
      state.simplex.ratios = lm.ratios.slice();
      state.simplex.activeLandmarkId = lm.id;
      simplexLandmarkNote.innerHTML = `<strong>${lm.label} — ${lm.name} (${lm.region}):</strong> ${lm.note}`;
      updateSimplexReadouts();
      renderActiveTab();
    });
    landmarkBtnsEl.appendChild(btn);
  });

  // ---------- Event Listeners ----------
  playBtn.addEventListener('click', () => {
    if (state.playing) stopPlayback();
    else startPlayback();
  });

  clickBtn.addEventListener('click', () => {
    state.rigidClick = !state.rigidClick;
    clickBtn.classList.toggle('active', state.rigidClick);
    clickBtn.textContent = state.rigidClick ? 'Rigid Click: On' : 'Rigid Click: Off';
  });

  volSlider.addEventListener('input', () => {
    audio.setVolume(Number(volSlider.value) / 100);
  });

  tabBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const next = btn.dataset.tab;
      if (next === state.activeTab) return;
      state.activeTab = next;
      tabBtns.forEach(b => {
        const isOn = b.dataset.tab === next;
        b.classList.toggle('active', isOn);
        b.setAttribute('aria-selected', String(isOn));
      });
      Object.keys(tabPanels).forEach(k => {
        tabPanels[k].classList.toggle('active', k === next);
      });
      if (state.playing) {
        resetClockForActiveTab();
      }
      renderActiveTab();
    });
  });

  // Simplex canvas dragging
  function simplexPointerToRatios(evt) {
    const rect = simplexCanvas.getBoundingClientRect();
    const bw = Number(simplexCanvas.dataset.baseW || 760);
    const bh = Number(simplexCanvas.dataset.baseH || 580);
    const x = ((evt.clientX - rect.left) / rect.width) * bw;
    const y = ((evt.clientY - rect.top) / rect.height) * bh;
    const tri = getSimplexTriangle(bw, bh);
    return RM.pointToRatios(x, y, tri);
  }

  simplexCanvas.addEventListener('pointerdown', (evt) => {
    state.simplex.dragging = true;
    simplexCanvas.setPointerCapture(evt.pointerId);
    state.simplex.ratios = simplexPointerToRatios(evt);
    state.simplex.activeLandmarkId = null;
    // Check if near any landmark
    for (const lm of RM.SIMPLEX_LANDMARKS) {
      const d = Math.hypot(
        state.simplex.ratios[0] - lm.ratios[0],
        state.simplex.ratios[1] - lm.ratios[1],
        state.simplex.ratios[2] - lm.ratios[2]
      );
      if (d < 0.032) {
        state.simplex.ratios = lm.ratios.slice();
        state.simplex.activeLandmarkId = lm.id;
        simplexLandmarkNote.innerHTML = `<strong>${lm.label} — ${lm.name} (${lm.region}):</strong> ${lm.note}`;
        break;
      }
    }
    updateSimplexReadouts();
    renderActiveTab();
  });

  simplexCanvas.addEventListener('pointermove', (evt) => {
    if (!state.simplex.dragging) return;
    state.simplex.ratios = simplexPointerToRatios(evt);
    state.simplex.activeLandmarkId = null;
    updateSimplexReadouts();
    renderActiveTab();
  });

  const endDrag = () => { state.simplex.dragging = false; };
  simplexCanvas.addEventListener('pointerup', endDrag);
  simplexCanvas.addEventListener('pointercancel', endDrag);

  simplexCycleSlider.addEventListener('input', () => {
    state.simplex.cycleMs = Number(simplexCycleSlider.value);
    updateSimplexReadouts();
    renderActiveTab();
  });

  runPhoneBtn.addEventListener('click', () => {
    // Pick a genuinely irregular random starting rhythm on the simplex
    const u1 = 0.12 + Math.random() * 0.62;
    const u2 = 0.12 + Math.random() * (0.82 - u1);
    const u3 = Math.max(0.10, 1 - u1 - u2);
    const start = RM.clampSimplex(u1, u2, u3);
    const seed = Math.floor(Math.random() * 1e7);
    const path = RM.runIteratedTransmission(start, state.simplex.cultureId, 5, 0.068, seed);
    state.simplex.phonePath = path;
    state.simplex.ratios = path[path.length - 1].slice();
    state.simplex.activeLandmarkId = null;

    const sInfo = RM.formatSmallRatio(path[0]);
    const eInfo = RM.formatSmallRatio(path[path.length - 1]);
    phoneReadout.innerHTML = `Started at irregular <strong>${sInfo.pctStr}</strong> → after 5 generations of oral tapping under <strong>${RM.CULTURAL_PRIORS[state.simplex.cultureId].name.split(' (')[0]}</strong> priors, snapped to <strong>${eInfo.nearest}</strong> (${eInfo.pctStr})!`;
    updateSimplexReadouts();
    renderActiveTab();
  });

  clearPhoneBtn.addEventListener('click', () => {
    state.simplex.phonePath = null;
    phoneReadout.textContent = 'Watch how an arbitrary irregular 3-beat loop gets pulled generation by generation into the selected culture\'s mental attractors!';
    renderActiveTab();
  });

  // Microtiming controls
  document.querySelectorAll('#microPresetBtns .chip-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.preset;
      state.micro.presetId = id;
      const defaultBpms = { samba: 98, dilla: 88, malian: 118, syncopation: 102 };
      state.micro.bpm = defaultBpms[id];
      microBpmSlider.value = String(state.micro.bpm);
      if (state.playing && state.activeTab === 'micro') resetClockForActiveTab();
      updateMicroUI();
      renderActiveTab();
    });
  });

  microBpmSlider.addEventListener('input', () => {
    state.micro.bpm = Number(microBpmSlider.value);
    updateMicroUI();
    renderActiveTab();
  });

  sennScaleSlider.addEventListener('input', () => {
    state.micro.sennScale = Number(sennScaleSlider.value);
    if (state.micro.sennScale > 0) state.micro.savedLivingScale = state.micro.sennScale;
    updateMicroUI();
    renderActiveTab();
  });

  abQuantBtn.addEventListener('click', () => {
    if (state.micro.sennScale === 0) {
      state.micro.sennScale = state.micro.savedLivingScale || 100;
    } else {
      state.micro.savedLivingScale = state.micro.sennScale;
      state.micro.sennScale = 0;
    }
    sennScaleSlider.value = String(state.micro.sennScale);
    updateMicroUI();
    renderActiveTab();
  });

  dillaKickSlider.addEventListener('input', () => {
    state.micro.dillaKickMs = Number(dillaKickSlider.value);
    updateMicroUI();
    renderActiveTab();
  });
  dillaSnareSlider.addEventListener('input', () => {
    state.micro.dillaSnareMs = Number(dillaSnareSlider.value);
    updateMicroUI();
    renderActiveTab();
  });
  dillaHatSlider.addEventListener('input', () => {
    state.micro.dillaHatMs = Number(dillaHatSlider.value);
    updateMicroUI();
    renderActiveTab();
  });

  document.querySelectorAll('#malianControls .chip-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      state.micro.malianMode = btn.dataset.malian;
      updateMicroUI();
      renderActiveTab();
    });
  });

  witekLevelSlider.addEventListener('input', () => {
    const lvl = Number(witekLevelSlider.value);
    state.micro.witekLevel = lvl;
    const p = RM.WITEK_PATTERNS[lvl];
    state.micro.customWitek = {
      kick: p.kick.slice(),
      snare: p.snare.slice(),
      hat: p.hat.slice()
    };
    buildWitekStepGrid();
    updateMicroUI();
    renderActiveTab();
  });

  // Bachata controls
  document.querySelectorAll('#bachataSectionBtns .sec-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      state.bachata.sectionId = btn.dataset.sec;
      updateBachataUI();
      renderActiveTab();
    });
  });

  bachataBpmSlider.addEventListener('input', () => {
    state.bachata.bpm = Number(bachataBpmSlider.value);
    updateBachataUI();
    renderActiveTab();
  });

  bachataPocketSlider.addEventListener('input', () => {
    state.bachata.influencePocket = Number(bachataPocketSlider.value) / 100;
    updateBachataUI();
    renderActiveTab();
  });

  // Auto-pause when tab is hidden (0% idle CPU & considerate roommate!)
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && state.playing) {
      stopPlayback();
    }
  });

  // Keyboard shortcut: Space toggles playback (except when focused on button/input)
  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space' && !['INPUT', 'BUTTON', 'TEXTAREA'].includes(document.activeElement.tagName)) {
      e.preventDefault();
      if (state.playing) stopPlayback();
      else startPlayback();
    }
  });

  // ---------- Initial Render ----------
  buildWitekStepGrid();
  buildBachataMixer();
  updateSimplexReadouts();
  updateMicroUI();
  updateBachataUI();
  renderSimplex(0);
})();
