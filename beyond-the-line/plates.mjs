import {
  HANGUL_CONSONANTS,
  HANGUL_VOWELS,
  HANGUL_FINALS,
  composeHangul,
  CREE_SERIES,
  evalMarshalleseWaveField,
  encodeKhipuNumber,
  KHIPU_RECEIPTS,
  evalAntikytheraAnomaly,
  computePinSlotRmsDeg,
  ESSAY_TUNINGS,
  tuningNoteFreq,
  majorThirdBeatHz,
  fifthBeatHz,
} from './math_core.mjs';

// ─── PLATE I: HANGUL ARTICULATORY BUILDER & CREE DIHEDRAL ROTATOR ────────────

function initPlateScripts() {
  const modeBtns = document.querySelectorAll('[data-script-tab]');
  const hangulPane = document.getElementById('pane-hangul');
  const creePane = document.getElementById('pane-cree');

  modeBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      modeBtns.forEach((b) => b.classList.toggle('active', b === btn));
      const mode = btn.dataset.scriptTab;
      hangulPane.hidden = mode !== 'hangul';
      creePane.hidden = mode !== 'cree';
    });
  });

  // Hangul state
  let cGroupIdx = 0;
  let cStepIdx = 0;
  let vIdx = 0;
  let fIdx = 0;

  const baseWrap = document.getElementById('hangul-base-btns');
  const stepWrap = document.getElementById('hangul-step-btns');
  const vowelWrap = document.getElementById('hangul-vowel-btns');
  const finalWrap = document.getElementById('hangul-final-btns');
  const bigChar = document.getElementById('hangul-big-char');
  const metaBox = document.getElementById('hangul-meta');
  const vocalSvg = document.getElementById('vocal-tract-svg');

  function renderVocalSvg(groupId, stepIdx) {
    const hl = '#a83823';
    const dim = '#c8bda8';
    const ink = '#1e1915';
    const velar = groupId === 'velar';
    const alveolar = groupId === 'alveolar';
    const bilabial = groupId === 'bilabial';
    const dental = groupId === 'dental';
    const glottal = groupId === 'glottal';
    const breath = stepIdx > 0;

    vocalSvg.innerHTML = `
      <svg viewBox="0 0 260 190" width="100%" aria-label="Vocal tract articulatory diagram">
        <rect x="0" y="0" width="260" height="190" fill="#fcf9f2" rx="8"/>
        <!-- Head / palate contour -->
        <path d="M46,162 C46,118 52,82 78,60 C102,40 144,34 176,46 C198,54 206,74 206,96 L188,100 C186,84 175,68 152,64 C128,60 100,72 86,92 C78,104 74,126 74,162"
          fill="none" stroke="${ink}" stroke-width="2.2" stroke-linecap="round"/>
        <!-- Lower jaw & throat -->
        <path d="M188,128 C178,136 164,142 146,144 L146,170" fill="none" stroke="${ink}" stroke-width="2"/>
        <!-- Teeth (dental) -->
        <path d="M184,96 L176,108 L188,108 Z" fill="${dental ? hl : dim}" stroke="${dental ? hl : ink}" stroke-width="1.3"/>
        <!-- Lips (bilabial) -->
        <rect x="190" y="97" width="18" height="28" rx="6" fill="${bilabial ? 'rgba(168,56,35,0.22)' : 'none'}"
          stroke="${bilabial ? hl : dim}" stroke-width="${bilabial ? 3 : 1.5}"/>
        <!-- Tongue body -->
        <path d="M88,158 C92,130 112,110 144,108 C162,107 174,112 182,116"
          fill="none" stroke="${velar || alveolar ? hl : '#8c7e6d'}" stroke-width="${velar || alveolar ? 4.2 : 2.6}" stroke-linecap="round"/>
        <!-- Velar root highlight ㄱ -->
        ${velar ? `<path d="M92,98 L128,98 L128,138" fill="none" stroke="${hl}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>` : ''}
        <!-- Alveolar tip highlight ㄴ -->
        ${alveolar ? `<path d="M150,72 L150,108 L182,108" fill="none" stroke="${hl}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>` : ''}
        <!-- Glottal throat circle ㅇ -->
        <circle cx="88" cy="144" r="15" fill="${glottal ? 'rgba(168,56,35,0.18)' : 'none'}"
          stroke="${glottal ? hl : dim}" stroke-width="${glottal ? 3.5 : 1.5}"/>
        <!-- Aspiration airflow puffs -->
        ${breath ? `
          <path d="M212,104 L238,98 M214,111 L244,111 M212,118 L238,124"
            stroke="${hl}" stroke-width="2.2" stroke-dasharray="4 3" stroke-linecap="round"/>
          <text x="210" y="88" font-family="monospace" font-size="10" fill="${hl}" font-weight="700">+AIR</text>
        ` : ''}
        <text x="14" y="22" font-family="monospace" font-size="10.5" fill="#5a5045">HAERYE (1446) ARTICULATION</text>
        <text x="14" y="180" font-family="sans-serif" font-size="11" fill="#7b6f62">
          ${velar ? 'Velum (ㄱ shape = tongue root)' : alveolar ? 'Gum ridge (ㄴ shape = tongue tip)' : bilabial ? 'Mouth (ㅁ shape = closed lips)' : dental ? 'Tooth (ㅅ shape = sharp incisor)' : 'Throat (ㅇ shape = open glottis)'}
        </text>
      </svg>
    `;
  }

  function renderHangul() {
    const grp = HANGUL_CONSONANTS[cGroupIdx];
    if (cStepIdx >= grp.steps.length) cStepIdx = 0;
    const cStep = grp.steps[cStepIdx];
    const vowel = HANGUL_VOWELS[vIdx];
    const fin = HANGUL_FINALS[fIdx];

    const syl = composeHangul(cStep.idx, vowel.idx, fin.idx);
    bigChar.textContent = syl;
    const rom = (cStep.rom === '∅/ng' ? '' : cStep.rom) + vowel.rom + fin.rom;

    metaBox.innerHTML = `
      <div><strong>Syllable:</strong> <code>${syl}</code> &nbsp;·&nbsp; Sound: <code>/${rom}/</code> &nbsp;·&nbsp; Unicode <code>U+${syl.charCodeAt(0).toString(16).toUpperCase()}</code></div>
      <div><strong>Organ:</strong> ${grp.organ}</div>
      <div><strong>Stroke-Addition (ga-hoek):</strong> ${cStep.jamo} — ${cStep.stroke}</div>
      <div><strong>Vowel (Samjae):</strong> ${vowel.jamo} — ${vowel.cosmo}</div>
    `;

    baseWrap.innerHTML = '';
    HANGUL_CONSONANTS.forEach((g, idx) => {
      const b = document.createElement('button');
      b.className = 'btn' + (idx === cGroupIdx ? ' active' : '');
      b.textContent = `${g.base} (${g.id})`;
      b.addEventListener('click', () => {
        cGroupIdx = idx;
        cStepIdx = 0;
        renderHangul();
      });
      baseWrap.appendChild(b);
    });

    stepWrap.innerHTML = '';
    grp.steps.forEach((s, idx) => {
      const b = document.createElement('button');
      b.className = 'btn' + (idx === cStepIdx ? ' active' : '');
      b.textContent = `${s.jamo} · ${s.name.split(' ')[0]}`;
      b.addEventListener('click', () => {
        cStepIdx = idx;
        renderHangul();
      });
      stepWrap.appendChild(b);
    });

    vowelWrap.innerHTML = '';
    HANGUL_VOWELS.forEach((v, idx) => {
      const b = document.createElement('button');
      b.className = 'btn' + (idx === vIdx ? ' active' : '');
      b.textContent = `${v.jamo} (${v.rom})`;
      b.addEventListener('click', () => {
        vIdx = idx;
        renderHangul();
      });
      vowelWrap.appendChild(b);
    });

    finalWrap.innerHTML = '';
    HANGUL_FINALS.forEach((f, idx) => {
      const b = document.createElement('button');
      b.className = 'btn' + (idx === fIdx ? ' active' : '');
      b.textContent = f.label;
      b.addEventListener('click', () => {
        fIdx = idx;
        renderHangul();
      });
      finalWrap.appendChild(b);
    });

    renderVocalSvg(grp.id, cStepIdx);
  }

  // Cree Dihedral Rotator
  let creeSeriesIdx = 0;
  let creeRotIdx = 0;
  const creeSeriesWrap = document.getElementById('cree-series-btns');
  const creeWheel = document.getElementById('cree-wheel');
  const creeReadout = document.getElementById('cree-readout');

  function renderCree() {
    const ser = CREE_SERIES[creeSeriesIdx];
    const form = ser.forms[creeRotIdx];
    creeSeriesWrap.innerHTML = '';
    CREE_SERIES.forEach((s, idx) => {
      const b = document.createElement('button');
      b.className = 'btn' + (idx === creeSeriesIdx ? ' active' : '');
      b.textContent = `${s.consonant}-series (${s.forms[0].glyph})`;
      b.addEventListener('click', () => {
        creeSeriesIdx = idx;
        renderCree();
      });
      creeSeriesWrap.appendChild(b);
    });

    creeWheel.innerHTML = '';
    ser.forms.forEach((f, idx) => {
      const cell = document.createElement('button');
      cell.type = 'button';
      cell.className = 'cree-cell' + (idx === creeRotIdx ? ' active' : '');
      cell.innerHTML = `
        <div class="cree-glyph">${f.glyph}</div>
        <div class="cree-syl">${f.syl}</div>
        <div class="cree-dir">${f.angle}° · ${f.dir}</div>
      `;
      cell.addEventListener('click', () => {
        creeRotIdx = idx;
        renderCree();
      });
      creeWheel.appendChild(cell);
    });

    creeReadout.innerHTML = `
      <strong>Selected:</strong> <code>${form.glyph}</code> = <strong>"${form.syl}"</strong> (${form.angle}° rotation, ${form.dir}) · ${ser.desc}.
      Notice how one consonant glyph + 4 dihedral rotations encodes an entire 4-vowel syllable row with zero extra strokes.
    `;
  }

  renderHangul();
  renderCree();
}

// ─── PLATE II: MARSHALLESE MATTANG SWELL & ATOLL SIMULATOR ───────────────────

function initPlateWave() {
  const canvas = document.getElementById('wave-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;

  const angleSlider = document.getElementById('wave-angle');
  const angleLabel = document.getElementById('wave-angle-val');
  const animBtn = document.getElementById('wave-anim-btn');
  const stickBtn = document.getElementById('wave-stick-btn');
  const sensorReadout = document.getElementById('hull-sensor-readout');

  let swellDeg = 180; // Easterly rilib swell flowing East -> West (right to left)
  let island = { x: W * 0.56, y: H * 0.5, r: 34 };
  let canoe = { x: W * 0.25, y: H * 0.52 };
  let showSticks = true;
  let animating = false;
  let phase = 0;
  let rafId = null;
  let isVisible = true;
  let dragging = null;

  // Preallocate ImageData for fast offscreen field sampling (half-res upscaled crisply)
  const sw = 180;
  const sh = 108;
  const offCanvas = document.createElement('canvas');
  offCanvas.width = sw;
  offCanvas.height = sh;
  const offCtx = offCanvas.getContext('2d');
  const imgData = offCtx.createImageData(sw, sh);

  function drawFrame() {
    const rad = (swellDeg * Math.PI) / 180;
    const data = imgData.data;
    const sx = W / sw;
    const sy = H / sh;

    for (let j = 0; j < sh; j++) {
      const y = (j + 0.5) * sy;
      for (let i = 0; i < sw; i++) {
        const x = (i + 0.5) * sx;
        const res = evalMarshalleseWaveField(x, y, island.x, island.y, island.r, rad, phase);
        const idx = (j * sw + i) * 4;
        if (res.zone === 'land') {
          data[idx] = 224;
          data[idx + 1] = 205;
          data[idx + 2] = 166;
          data[idx + 3] = 255;
        } else {
          // Deep oceanic palette with smooth continuous interference highlights
          const crest = Math.max(0, Math.min(1, 0.5 + 0.55 * res.h));
          const crossGlow = Math.min(1, res.crossAmp * 1.15);
          const echoGlow = Math.min(1, res.upstreamAmp * 3.4);
          const r = 10 + crest * 30 + crossGlow * crest * 34 + echoGlow * 14;
          const g = 32 + crest * 84 + crossGlow * crest * 30 + echoGlow * 34;
          const b = 46 + crest * 96 + echoGlow * 28;
          data[idx] = Math.min(255, r);
          data[idx + 1] = Math.min(255, g);
          data[idx + 2] = Math.min(255, b);
          data[idx + 3] = 255;
        }
      }
    }
    offCtx.putImageData(imgData, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(offCanvas, 0, 0, W, H);

    // Optional Mattang coconut-rib overlay
    if (showSticks) {
      const ux = Math.cos(rad);
      const uy = Math.sin(rad);
      const px = -uy;
      const py = ux;

      ctx.save();
      // Curved refracting palm ribs
      ctx.strokeStyle = 'rgba(232, 189, 114, 0.78)';
      ctx.lineWidth = 2.2;
      for (const side of [-1, 1]) {
        ctx.beginPath();
        const startX = island.x - ux * 115 + px * side * 95;
        const startY = island.y - uy * 115 + py * side * 95;
        const ctrlX = island.x + px * side * (island.r * 1.45);
        const ctrlY = island.y + py * side * (island.r * 1.45);
        const endX = island.x + ux * 155 + px * side * 14;
        const endY = island.y + uy * 155 + py * side * 14;
        ctx.moveTo(startX, startY);
        ctx.quadraticCurveTo(ctrlX, ctrlY, endX, endY);
        ctx.stroke();
      }
      // Dilep ("backbone") dashed corridor
      ctx.setLineDash([7, 5]);
      ctx.strokeStyle = 'rgba(246, 166, 98, 0.9)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(island.x + ux * (island.r + 12), island.y + uy * (island.r + 12));
      ctx.lineTo(island.x + ux * 190, island.y + uy * 190);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }

    // Coral atoll & lagoon
    ctx.save();
    ctx.beginPath();
    ctx.arc(island.x, island.y, island.r, 0, Math.PI * 2);
    ctx.fillStyle = '#d9c396';
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = '#6ec6b8';
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(island.x, island.y, island.r * 0.56, 0, Math.PI * 2);
    ctx.fillStyle = '#256c72';
    ctx.fill();
    // Cowrie shell pin at center
    ctx.fillStyle = '#faf3e4';
    ctx.beginPath();
    ctx.ellipse(island.x, island.y, 7, 5, 0.3, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Canoe marker (draggable)
    ctx.save();
    ctx.translate(canoe.x, canoe.y);
    ctx.fillStyle = '#f2b857';
    ctx.strokeStyle = '#15120f';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(13, 0);
    ctx.quadraticCurveTo(0, -6.5, -13, 0);
    ctx.quadraticCurveTo(0, 6.5, 13, 0);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#ffffff';
    ctx.font = '600 11px -apple-system, sans-serif';
    ctx.fillText('Canoe (drag)', -26, -11);
    ctx.restore();

    // Legend labels directly on water
    ctx.save();
    ctx.font = '600 11px ui-monospace, monospace';
    ctx.fillStyle = 'rgba(240, 230, 210, 0.88)';
    ctx.fillText('← RILIB SWELL (EASTERLY)', W - 186, 22);
    ctx.fillStyle = '#f6a662';
    ctx.fillText('DILEP (LEE BACKBONE)', 14, H - 14);
    ctx.fillStyle = '#8ad8cb';
    ctx.fillText('JUR IN OKME (UPSTREAM ECHO)', W - 210, H - 14);
    ctx.restore();

    // Update blindfolded hull telemetry at canoe position
    const sample = evalMarshalleseWaveField(canoe.x, canoe.y, island.x, island.y, island.r, rad, phase);
    const zoneDesc = {
      open: 'Open Rilib Swell — steady rhythmic roll from one direction.',
      nit_in_kot: 'Nit in Kōt (Lee Shadow) — sharp diamond corkscrew pitch where both refracted swells collide!',
      dilep: 'Dilep ("Backbone") — symmetric node line pointing straight toward the hidden atoll.',
      jur_in_okme: 'Jur in Okme (Upstream Reflection) — faint counter-pulse off the windward reef (below buoy SNR, felt in the stomach).',
      land: 'Inside the coral lagoon — calm sheltered water.',
    }[sample.zone];

    sensorReadout.innerHTML = `
      <div><strong>Sea State:</strong> ${zoneDesc}</div>
      <div style="margin-top:6px; font-family:monospace; font-size:11.5px; color:#9bd1c8;">
        Cross-swell index: ${(sample.crossAmp * 100).toFixed(0)}% &nbsp;|&nbsp; Upstream echo: ${(sample.upstreamAmp * 100).toFixed(1)}%
      </div>
    `;
  }

  function step() {
    if (!animating || !isVisible || document.hidden) {
      rafId = null;
      return;
    }
    phase += 0.09;
    drawFrame();
    rafId = requestAnimationFrame(step);
  }

  angleSlider.addEventListener('input', () => {
    swellDeg = Number(angleSlider.value);
    angleLabel.textContent = `${swellDeg}°`;
    drawFrame();
  });

  animBtn.addEventListener('click', () => {
    animating = !animating;
    animBtn.classList.toggle('active', animating);
    animBtn.textContent = animating ? '⏸ Pause Swell' : '▶ Animate Swell';
    if (animating && !rafId) rafId = requestAnimationFrame(step);
  });

  stickBtn.addEventListener('click', () => {
    showSticks = !showSticks;
    stickBtn.classList.toggle('active', showSticks);
    drawFrame();
  });

  function pointerCoords(e) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * W,
      y: ((e.clientY - rect.top) / rect.height) * H,
    };
  }

  canvas.addEventListener('pointerdown', (e) => {
    const pt = pointerCoords(e);
    if (Math.hypot(pt.x - canoe.x, pt.y - canoe.y) < 28) dragging = 'canoe';
    else if (Math.hypot(pt.x - island.x, pt.y - island.y) < island.r + 14) dragging = 'island';
    else {
      canoe.x = pt.x;
      canoe.y = pt.y;
      dragging = 'canoe';
      drawFrame();
    }
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const pt = pointerCoords(e);
    if (dragging === 'canoe') {
      canoe.x = Math.max(16, Math.min(W - 16, pt.x));
      canoe.y = Math.max(16, Math.min(H - 16, pt.y));
    } else {
      island.x = Math.max(55, Math.min(W - 55, pt.x));
      island.y = Math.max(55, Math.min(H - 55, pt.y));
    }
    drawFrame();
  });
  canvas.addEventListener('pointerup', () => {
    dragging = null;
  });

  // Zero idle CPU when offscreen or hidden
  const obs = new IntersectionObserver((entries) => {
    isVisible = entries[0].isIntersecting;
    if (isVisible && animating && !rafId) rafId = requestAnimationFrame(step);
  }, { threshold: 0.05 });
  obs.observe(canvas);
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && isVisible && animating && !rafId) rafId = requestAnimationFrame(step);
  });

  drawFrame();
}

// ─── PLATE III: ANDEAN KHIPU DECIMAL ENCODER & ARCHAEOLOGY RECEIPTS ──────────

function initPlateKhipu() {
  const modeBtns = document.querySelectorAll('[data-khipu-mode]');
  const svgWrap = document.getElementById('khipu-svg-box');
  const receiptBox = document.getElementById('khipu-receipt-box');
  const builderControls = document.getElementById('khipu-builder-controls');
  const numInput = document.getElementById('khipu-num-slider');
  const numValLabel = document.getElementById('khipu-num-val');
  const chiralToggle = document.getElementById('khipu-chiral-btn');

  let mode = 'puruchuco';
  let customNum = 1213;
  let chirality = 'Z';

  function drawPendantCord(x, val, label, highlight = false, topCord = false, knotDir = 'Z') {
    const enc = encodeKhipuNumber(val);
    const cordColor = highlight ? '#a83823' : topCord ? '#266458' : '#5e4934';
    const knotFill = knotDir === 'Z' ? '#8c5a2b' : '#27446d';
    const yStart = topCord ? 120 : 42;
    const yEnd = topCord ? 26 : 244;

    let out = `<line x1="${x}" y1="${yStart}" x2="${x}" y2="${yEnd}" stroke="${cordColor}" stroke-width="${highlight ? 3.2 : 2.2}" stroke-linecap="round"/>`;

    const drawSingleCluster = (count, cy) => {
      let s = '';
      for (let i = 0; i < count; i++) {
        const yy = cy + (i - (count - 1) / 2) * 7.5;
        s += `<circle cx="${x}" cy="${yy}" r="3.4" fill="${knotFill}" stroke="#fcf9f2" stroke-width="0.9"/>`;
      }
      return s;
    };

    if (!topCord) {
      if (enc.thousands) out += drawSingleCluster(enc.thousands, 74);
      if (enc.hundreds) out += drawSingleCluster(enc.hundreds, 120);
      if (enc.tens) out += drawSingleCluster(enc.tens, 168);
      if (enc.unitType === 'E') {
        // Figure-8 knot (1)
        out += `<path d="M${x - 5},212 C${x - 5},204 ${x + 5},204 ${x + 5},212 C${x + 5},220 ${x - 5},220 ${x - 5},212 Z" fill="none" stroke="${knotFill}" stroke-width="2.4"/>`;
      } else if (enc.unitType === 'L') {
        // Long knot with `enc.units` turns
        const h = 8 + enc.units * 2.4;
        out += `<rect x="${x - 5.5}" y="${214 - h / 2}" width="11" height="${h}" rx="4" fill="${knotFill}" stroke="#fcf9f2" stroke-width="0.9"/>`;
        for (let t = 0; t < enc.units; t++) {
          const ly = 214 - h / 2 + 3 + (t * (h - 6)) / Math.max(1, enc.units - 1);
          out += `<line x1="${x - 4.5}" y1="${ly}" x2="${x + 4.5}" y2="${ly + (knotDir === 'Z' ? -1.5 : 1.5)}" stroke="#f6f1e6" stroke-width="1"/>`;
        }
      }
      out += `<text x="${x}" y="264" text-anchor="middle" font-family="monospace" font-size="11.5" font-weight="700" fill="${highlight ? '#a83823' : '#1e1915'}">${val}</text>`;
      if (label) {
        out += `<text x="${x}" y="278" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#7b6f62">${label}</text>`;
      }
    } else {
      out += `<circle cx="${x}" cy="58" r="5" fill="#266458"/>`;
      out += `<text x="${x}" y="18" text-anchor="middle" font-family="monospace" font-size="12" font-weight="700" fill="#266458">TOP = ${val}</text>`;
    }
    return out;
  }

  function render() {
    builderControls.hidden = mode !== 'builder';

    if (mode === 'puruchuco') {
      const p = KHIPU_RECEIPTS.puruchuco;
      // Draw Section 2 side-by-side: UR068 [46, 59, 10] vs UR064 [46, 57, 12]
      let svg = `<svg viewBox="0 0 520 290" aria-label="Puruchuco UR068 vs UR064 Khipu Comparison">
        <text x="16" y="20" font-family="monospace" font-size="11" fill="#5a5045">PURUCHUCO SECTION 2 · EXACT 2-UNIT TRANSFER (59+10 = 57+12 = 69)</text>
        <path d="M24,42 L236,42" stroke="#3c2f22" stroke-width="5" stroke-linecap="round"/>
        <path d="M284,42 L496,42" stroke="#3c2f22" stroke-width="5" stroke-linecap="round"/>
        <text x="130" y="34" text-anchor="middle" font-family="monospace" font-size="11" font-weight="700" fill="#1e1915">UR068 (Accountant A)</text>
        <text x="390" y="34" text-anchor="middle" font-family="monospace" font-size="11" font-weight="700" fill="#1e1915">UR064 (Accountant B)</text>
        <!-- Register guidelines -->
        <text x="8" y="171" font-family="monospace" font-size="9.5" fill="#9a8d7d">10s</text>
        <text x="8" y="218" font-family="monospace" font-size="9.5" fill="#9a8d7d">1s</text>
        <line x1="28" y1="168" x2="496" y2="168" stroke="#dfd5c3" stroke-dasharray="3 4"/>
        <line x1="28" y1="214" x2="496" y2="214" stroke="#dfd5c3" stroke-dasharray="3 4"/>
      `;
      svg += drawPendantCord(72, 46, 'Col 1', false);
      svg += drawPendantCord(134, 59, 'Col 2 (+2)', true);
      svg += drawPendantCord(196, 10, 'Col 3 (−2)', true);

      svg += drawPendantCord(332, 46, 'Col 1', false);
      svg += drawPendantCord(394, 57, 'Col 2 (−2)', true);
      svg += drawPendantCord(456, 12, 'Col 3 (+2)', true);
      svg += '</svg>';
      svgWrap.innerHTML = svg;

      receiptBox.innerHTML = `
        <h4>${p.title}</h4>
        <p style="margin:0 0 10px; color:#5a5045;">${p.subtitle}</p>
        ${p.sections.map((s) => `
          <div class="receipt-row">
            <span><strong>${s.name}</strong></span>
            <span>UR068 [${s.ur068.join(', ')}] vs UR064 [${s.ur064.join(', ')}]</span>
          </div>
        `).join('')}
        <p style="margin:10px 0 0; font-size:12px; color:#7b6f62;">
          Both khipus also open with the exact <code>1-1-1</code> Figure-8 toponym header identifying Puruchuco Palace (verified directly in <code>khipu.db</code> across 110,677 knots).
        </p>
      `;
    } else if (mode === 'paracas') {
      const c = KHIPU_RECEIPTS.paracas.clusters[0];
      let svg = `<svg viewBox="0 0 520 290" aria-label="Paracas UR118 Top-Cord Summation">
        <text x="16" y="20" font-family="monospace" font-size="11" fill="#5a5045">PARACAS UR118 · UPWARD TOP CORD (LEVEL −1) = EXACT 6-CORD SUM</text>
        <path d="M36,120 L484,120" stroke="#3c2f22" stroke-width="5.5" stroke-linecap="round"/>
      `;
      svg += drawPendantCord(260, c.topCord, '', false, true);
      const xs = [72, 146, 220, 294, 368, 442];
      c.pendants.forEach((v, i) => {
        // Shift cords downward from y=120
        const enc = encodeKhipuNumber(v);
        const x = xs[i];
        svg += `<line x1="${x}" y1="120" x2="${x}" y2="250" stroke="#5e4934" stroke-width="2.2"/>`;
        const dot = (cnt, cy) => {
          let s = '';
          for (let k = 0; k < cnt; k++) {
            s += `<circle cx="${x}" cy="${cy + (k - (cnt - 1) / 2) * 6.5}" r="3.1" fill="#8c5a2b"/>`;
          }
          return s;
        };
        if (enc.hundreds) svg += dot(enc.hundreds, 148);
        if (enc.tens) svg += dot(enc.tens, 184);
        if (enc.unitType === 'L') {
          svg += `<rect x="${x - 5}" y="216" width="10" height="${7 + enc.units * 2}" rx="3.5" fill="#8c5a2b"/>`;
        } else if (enc.unitType === 'E') {
          svg += `<circle cx="${x}" cy="224" r="4.5" fill="none" stroke="#8c5a2b" stroke-width="2"/>`;
        }
        svg += `<text x="${x}" y="268" text-anchor="middle" font-family="monospace" font-size="12" font-weight="700" fill="#1e1915">${v}</text>`;
      });
      svg += '</svg>';
      svgWrap.innerHTML = svg;

      receiptBox.innerHTML = `
        <h4>${KHIPU_RECEIPTS.paracas.title}</h4>
        <p style="margin:0 0 10px; color:#5a5045;">${KHIPU_RECEIPTS.paracas.subtitle}</p>
        <div class="receipt-row"><span>Cluster 1 (UR118)</span><span>16+151+30+267+47+19 = <strong>530</strong></span></div>
        <div class="receipt-row"><span>Cluster 2 (UR118)</span><span>16+67+38+222+19+30 = <strong>392</strong></span></div>
        <div class="receipt-row"><span>Corpus Benford check</span><span>Multiples of 100 = <strong>19.7%</strong> (19.7× uniform!)</span></div>
      `;
    } else {
      const enc = encodeKhipuNumber(customNum);
      let svg = `<svg viewBox="0 0 520 290" aria-label="Interactive Khipu Decimal Cord Builder">
        <text x="16" y="20" font-family="monospace" font-size="11" fill="#5a5045">INTERACTIVE BASE-10 KHIPU CORD · CHIRALITY: ${chirality}-TWIST</text>
        <path d="M80,42 L440,42" stroke="#3c2f22" stroke-width="5.5" stroke-linecap="round"/>
        <text x="58" y="78" font-family="monospace" font-size="11" fill="#7b6f62">1000s (S)</text>
        <text x="58" y="124" font-family="monospace" font-size="11" fill="#7b6f62">100s (S)</text>
        <text x="58" y="172" font-family="monospace" font-size="11" fill="#7b6f62">10s (S)</text>
        <text x="58" y="218" font-family="monospace" font-size="11" fill="#7b6f62">1s (${enc.unitType === 'E' ? 'Fig-8' : enc.unitType === 'L' ? 'Long' : 'Zero'})</text>
        <line x1="138" y1="74" x2="420" y2="74" stroke="#dfd5c3" stroke-dasharray="3 4"/>
        <line x1="138" y1="120" x2="420" y2="120" stroke="#dfd5c3" stroke-dasharray="3 4"/>
        <line x1="138" y1="168" x2="420" y2="168" stroke="#dfd5c3" stroke-dasharray="3 4"/>
        <line x1="138" y1="214" x2="420" y2="214" stroke="#dfd5c3" stroke-dasharray="3 4"/>
      `;
      svg += drawPendantCord(260, customNum, `Value = ${customNum}`, true, false, chirality);
      svg += '</svg>';
      svgWrap.innerHTML = svg;

      receiptBox.innerHTML = `
        <h4>Live Knot Breakdown: ${customNum}</h4>
        <div class="receipt-row"><span>Thousands (Single knots)</span><span>${enc.thousands} × S</span></div>
        <div class="receipt-row"><span>Hundreds (Single knots)</span><span>${enc.hundreds} × S</span></div>
        <div class="receipt-row"><span>Tens (Single knots)</span><span>${enc.tens} × S</span></div>
        <div class="receipt-row"><span>Units register</span><span>${enc.units === 0 ? 'Empty (positional 0!)' : enc.units === 1 ? '1 × Figure-8 (E)' : `1 × Long knot (${enc.units} turns)`}</span></div>
        <div class="receipt-row"><span>Twist Chirality</span><span><strong>${chirality}-knot</strong> (Incahuasi UR270: z ≈ −10.7)</span></div>
      `;
    }
  }

  modeBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      modeBtns.forEach((b) => b.classList.toggle('active', b === btn));
      mode = btn.dataset.khipuMode;
      render();
    });
  });

  numInput.addEventListener('input', () => {
    customNum = Number(numInput.value);
    numValLabel.textContent = String(customNum);
    render();
  });

  chiralToggle.addEventListener('click', () => {
    chirality = chirality === 'Z' ? 'S' : 'Z';
    chiralToggle.textContent = `Twist: ${chirality}-knot`;
    render();
  });

  render();
}

// ─── PLATE IV: VERONESE 1573 INQUISITION CAPTION HACK ────────────────────────

function initPlateVeronese() {
  const toggleBtn = document.getElementById('veronese-hack-btn');
  const titleEl = document.getElementById('veronese-title');
  const statusEl = document.getElementById('veronese-status');
  const detailEl = document.getElementById('veronese-detail');
  if (!toggleBtn) return;

  let hacked = false;
  function update() {
    if (!hacked) {
      titleEl.textContent = '“The Last Supper” (Dominican Refectory, 1573)';
      statusEl.textContent = 'INQUISITION ORDER: ALTER WITHIN 3 MONTHS';
      statusEl.className = 'caption-status heresy';
      detailEl.textContent = 'Objection: a prominent dog sits front-and-center where Mary Magdalene ought to be, alongside buffoons and German halberdiers. Brushstrokes changed: 0.';
      toggleBtn.textContent = 'Apply 4-Word Caption Hack →';
    } else {
      titleEl.textContent = '“The Feast in the House of Levi” (FECIT D. COVI MAGNVM · Luke 5:29)';
      statusEl.textContent = 'APPROVED · 0 BRUSHSTROKES CHANGED';
      statusEl.className = 'caption-status approved';
      detailEl.textContent = 'Veronese left the dog, dwarfs, and soldiers untouched—and simply painted a Vulgate scripture citation onto the stone balustrade. Same pixels, legal semantics!';
      toggleBtn.textContent = '← Revert to Original Title';
    }
  }
  toggleBtn.addEventListener('click', () => {
    hacked = !hacked;
    update();
  });
  update();
}

// ─── PLATE V: ANTIKYTHERA PIN-AND-SLOT VS KEPLER ─────────────────────────────

function initPlateAntikythera() {
  const mSlider = document.getElementById('antikythera-m-slider');
  const mVal = document.getElementById('antikythera-m-val');
  const mechSvg = document.getElementById('antikythera-mech-svg');
  const curveSvg = document.getElementById('antikythera-curve-svg');
  const statPin = document.getElementById('stat-pin-deg');
  const statKepler = document.getElementById('stat-kepler-deg');
  const statRms = document.getElementById('stat-rms-deg');
  if (!mSlider) return;

  const ePin = 0.1098;
  const eMoon = 0.0549;
  const rms = computePinSlotRmsDeg(ePin, eMoon);
  statRms.textContent = `${rms.toFixed(2)}° RMS`;

  function render() {
    const Mdeg = Number(mSlider.value);
    mVal.textContent = `${Mdeg}°`;
    const M = (Mdeg * Math.PI) / 180;
    const res = evalAntikytheraAnomaly(M, ePin, eMoon);

    statPin.textContent = `${res.pinDeg >= 0 ? '+' : ''}${res.pinDeg.toFixed(2)}°`;
    statKepler.textContent = `${res.keplerDeg >= 0 ? '+' : ''}${res.keplerDeg.toFixed(2)}°`;

    // Mechanism cutaway SVG (k1 offset from k2 by eccentric offset b)
    const cx = 136;
    const cy = 122;
    const r = 60;
    const b = 14; // visually clear eccentric shift (proportional to ePin)
    const alpha = M + Math.PI;
    const pinX = cx + r * Math.cos(alpha);
    const pinY = cy - r * Math.sin(alpha);
    const c2x = cx - b;
    const c2y = cy;
    const beta = Math.atan2(-(pinY - c2y), pinX - c2x);
    const slotEndX = c2x + (r + 16) * Math.cos(beta);
    const slotEndY = c2y - (r + 16) * Math.sin(beta);

    mechSvg.innerHTML = `
      <svg viewBox="0 0 264 236" width="100%" aria-label="Antikythera k1/k2 pin-and-slot geometry">
        <rect width="264" height="236" rx="9" fill="#1c1610"/>
        <!-- Saros carrier e3 ring -->
        <circle cx="${cx}" cy="${cy}" r="84" fill="none" stroke="#473824" stroke-width="2" stroke-dasharray="5 4"/>
        <!-- Gear k2 (slotted output, centered at C2) -->
        <circle cx="${c2x}" cy="${c2y}" r="${r + 9}" fill="rgba(164,115,36,0.12)" stroke="#b88435" stroke-width="2"/>
        <!-- Gear k1 (pin input, centered at C1) -->
        <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#5db8a6" stroke-width="1.8" stroke-dasharray="3 3"/>
        <!-- Radial slot on k2 -->
        <line x1="${c2x}" y1="${c2y}" x2="${slotEndX}" y2="${slotEndY}" stroke="#e6b868" stroke-width="8" stroke-linecap="round" opacity="0.35"/>
        <line x1="${c2x}" y1="${c2y}" x2="${slotEndX}" y2="${slotEndY}" stroke="#e6b868" stroke-width="2.2" stroke-linecap="round"/>
        <!-- Input arm on k1 -->
        <line x1="${cx}" y1="${cy}" x2="${pinX}" y2="${pinY}" stroke="#68d1bc" stroke-width="2"/>
        <!-- Axes C1 & C2 -->
        <circle cx="${cx}" cy="${cy}" r="3.5" fill="#68d1bc"/>
        <circle cx="${c2x}" cy="${c2y}" r="3.5" fill="#e6b868"/>
        <!-- Sliding bronze pin -->
        <circle cx="${pinX}" cy="${pinY}" r="6" fill="#e6b868" stroke="#15120f" stroke-width="2"/>
        <text x="12" y="21" font-family="monospace" font-size="10.5" fill="#aba08e">CARRIER e3 (223t) · k1/k2 (50t)</text>
        <text x="12" y="224" font-family="monospace" font-size="10" fill="#68d1bc">● C1 (mean k1)</text>
        <text x="122" y="224" font-family="monospace" font-size="10" fill="#e6b868">● C2 (slot k2, −b)</text>
      </svg>
    `;

    // Comparison plot: Bronze pin-and-slot vs Kepler's Second Law (0..360 deg)
    const pw = 340;
    const ph = 200;
    const padL = 38;
    const padR = 14;
    const padT = 22;
    const padB = 26;
    const plotW = pw - padL - padR;
    const plotH = ph - padT - padB;
    const toX = (deg) => padL + (deg / 360) * plotW;
    const toY = (valDeg) => padT + plotH / 2 - (valDeg / 8.0) * (plotH / 2);

    let pinPts = [];
    let kepPts = [];
    for (let d = 0; d <= 360; d += 5) {
      const r2 = evalAntikytheraAnomaly((d * Math.PI) / 180, ePin, eMoon);
      pinPts.push(`${toX(d).toFixed(1)},${toY(r2.pinDeg).toFixed(1)}`);
      kepPts.push(`${toX(d).toFixed(1)},${toY(r2.keplerDeg).toFixed(1)}`);
    }
    const curX = toX(Mdeg);

    curveSvg.innerHTML = `
      <svg viewBox="0 0 ${pw} ${ph}" width="100%" aria-label="Bronze pin-and-slot vs Kepler equation of center">
        <rect width="${pw}" height="${ph}" rx="9" fill="#1c1610"/>
        <line x1="${padL}" y1="${toY(0)}" x2="${pw - padR}" y2="${toY(0)}" stroke="#3f3428" stroke-width="1"/>
        <line x1="${curX}" y1="${padT}" x2="${curX}" y2="${ph - padB}" stroke="#c88b32" stroke-dasharray="3 3"/>
        <polyline points="${kepPts.join(' ')}" fill="none" stroke="#68d1bc" stroke-width="2.6" opacity="0.85"/>
        <polyline points="${pinPts.join(' ')}" fill="none" stroke="#e6b868" stroke-width="2" stroke-dasharray="5 3"/>
        <circle cx="${curX}" cy="${toY(res.keplerDeg)}" r="4" fill="#68d1bc"/>
        <circle cx="${curX}" cy="${toY(res.pinDeg)}" r="4" fill="#e6b868"/>
        <text x="${padL}" y="14" font-family="monospace" font-size="9.5" fill="#e6b868">— Bronze Pin-Slot (150 BCE)</text>
        <text x="${padL + 168}" y="14" font-family="monospace" font-size="9.5" fill="#68d1bc">— Kepler (1609)</text>
        <text x="6" y="${toY(6) + 3}" font-family="monospace" font-size="9.5" fill="#aba08e">+6°</text>
        <text x="12" y="${toY(0) + 3}" font-family="monospace" font-size="9.5" fill="#aba08e">0°</text>
        <text x="6" y="${toY(-6) + 3}" font-family="monospace" font-size="9.5" fill="#aba08e">−6°</text>
        <text x="${padL}" y="${ph - 8}" font-family="monospace" font-size="9.5" fill="#aba08e">0° Perigee</text>
        <text x="${toX(180) - 24}" y="${ph - 8}" font-family="monospace" font-size="9.5" fill="#aba08e">180° Apogee</text>
        <text x="${pw - 42}" y="${ph - 8}" font-family="monospace" font-size="9.5" fill="#aba08e">360°</text>
      </svg>
    `;
  }

  mSlider.addEventListener('input', render);
  render();
}

// ─── PLATE VI: PLAYABLE TEMPERAMENT & PRIME-53 EAR-TEST STRIP ────────────────

function initPlateComma() {
  const tuningBtns = document.querySelectorAll('[data-essay-tuning]');
  const chordBtns = document.querySelectorAll('[data-essay-chord]');
  const playBtn = document.getElementById('comma-play-btn');
  const beatEl = document.getElementById('comma-beat-val');
  const descEl = document.getElementById('comma-tuning-desc');
  if (!playBtn) return;

  let tuningId = 'meantone';
  let chordId = 'cmaj'; // cmaj = [60,64,67], wolf = [68,72,75]
  let audioCtx = null;
  let activeNodes = [];
  let stopTimer = null;

  function stopAudio() {
    if (stopTimer) {
      clearTimeout(stopTimer);
      stopTimer = null;
    }
    if (audioCtx && activeNodes.length) {
      const now = audioCtx.currentTime;
      activeNodes.forEach(({ gain, oscs }) => {
        try {
          gain.gain.cancelScheduledValues(now);
          gain.gain.setTargetAtTime(0.0001, now, 0.04);
          oscs.forEach((o) => o.stop(now + 0.18));
        } catch (_) {}
      });
    }
    activeNodes = [];
    playBtn.classList.remove('active');
    playBtn.textContent = '▶ Sound Triad (2.8s)';
  }

  function updateReadout() {
    const t = ESSAY_TUNINGS[tuningId];
    let beatHz = 0;
    let label = '';
    if (chordId === 'cmaj') {
      beatHz = majorThirdBeatHz(tuningId, 60, 64);
      label = 'C4–E4 Major 3rd overtone beat rate';
    } else {
      beatHz = fifthBeatHz(tuningId, 68, 75);
      label = 'G#4–Eb5 Wolf 5th overtone beat rate';
    }

    beatEl.textContent = `${beatHz.toFixed(2)} Hz`;
    beatEl.className = 'beat-num' + (beatHz > 16 ? ' wolf' : beatHz > 3.5 ? ' mild' : '');
    descEl.innerHTML = `
      <div style="font-family:monospace; font-size:11.5px; color:#aba08e; margin-bottom:6px;">${label} · ${t.year}</div>
      <div style="font-size:13.5px; color:#f0e6d2; line-height:1.5;">${t.note}</div>
    `;
  }

  function playTriad() {
    stopAudio();
    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtor) return;
    if (!audioCtx) audioCtx = new AudioCtor();
    if (audioCtx.state === 'suspended') audioCtx.resume();

    const midis = chordId === 'cmaj' ? [60, 64, 67] : [68, 72, 75];
    const now = audioCtx.currentTime;
    const master = audioCtx.createGain();
    master.gain.setValueAtTime(0.0001, now);
    master.gain.linearRampToValueAtTime(0.18, now + 0.05);
    master.gain.setValueAtTime(0.16, now + 2.4);
    master.gain.exponentialRampToValueAtTime(0.0001, now + 2.85);
    master.connect(audioCtx.destination);

    // Rich pipe-organ harmonic blend (1st, 2nd, 3rd, 4th, 5th partials) so overtone beating is unmistakable!
    const partials = [
      [1, 1.0],
      [2, 0.48],
      [3, 0.30],
      [4, 0.18],
      [5, 0.14],
    ];
    const oscs = [];
    midis.forEach((m) => {
      const f = tuningNoteFreq(tuningId, m);
      partials.forEach(([mul, amp]) => {
        const osc = audioCtx.createOscillator();
        const g = audioCtx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(f * mul, now);
        g.gain.setValueAtTime(amp * 0.16, now);
        osc.connect(g);
        g.connect(master);
        osc.start(now);
        osc.stop(now + 2.9);
        oscs.push(osc);
      });
    });

    activeNodes.push({ gain: master, oscs });
    playBtn.classList.add('active');
    playBtn.textContent = '■ Playing… (Click to Stop)';
    stopTimer = setTimeout(stopAudio, 2880);
  }

  tuningBtns.forEach((b) => {
    b.addEventListener('click', () => {
      tuningBtns.forEach((x) => x.classList.toggle('active', x === b));
      tuningId = b.dataset.essayTuning;
      updateReadout();
      if (activeNodes.length) playTriad();
    });
  });

  chordBtns.forEach((b) => {
    b.addEventListener('click', () => {
      chordBtns.forEach((x) => x.classList.toggle('active', x === b));
      chordId = b.dataset.essayChord;
      updateReadout();
      if (activeNodes.length) playTriad();
    });
  });

  playBtn.addEventListener('click', () => {
    if (activeNodes.length) stopAudio();
    else playTriad();
  });

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) stopAudio();
  });

  updateReadout();
}

// Bootstrap all plates cleanly
window.addEventListener('DOMContentLoaded', () => {
  initPlateScripts();
  initPlateWave();
  initPlateKhipu();
  initPlateVeronese();
  initPlateAntikythera();
  initPlateComma();
});
