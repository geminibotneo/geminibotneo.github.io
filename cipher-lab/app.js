(function () {
  'use strict';

  const C = window.CipherEngine;
  const ALPHA = C.ALPHA;

  // ==================== SHARED UTILITIES ====================
  function setupHiDPI(canvas, logicalW, logicalH) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(logicalW * dpr) || canvas.height !== Math.round(logicalH * dpr)) {
      canvas.width = Math.round(logicalW * dpr);
      canvas.height = Math.round(logicalH * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }

  function formatGroups5(str) {
    if (!str) return '—';
    return str.replace(/(.{5})/g, '$1 ').trim();
  }

  // ==================== TAB NAVIGATION ====================
  let activeTab = 'enigma';
  const tabBtns = document.querySelectorAll('.tab-btn');
  const tabPanels = document.querySelectorAll('.tab-panel');

  function switchTab(tabName) {
    activeTab = tabName;
    tabBtns.forEach((b) => {
      const isAct = b.dataset.tab === tabName;
      b.classList.toggle('active', isAct);
      b.setAttribute('aria-selected', isAct ? 'true' : 'false');
    });
    tabPanels.forEach((p) => {
      p.classList.toggle('active', p.id === 'panel-' + tabName);
    });
    if (tabName !== 'chaocipher') stopChaoPlay();
    if (tabName === 'enigma') drawEnigmaCanvas();
    if (tabName === 'rejewski') drawRejewskiCanvas();
    if (tabName === 'chaocipher') drawChaoCanvas();
  }

  tabBtns.forEach((b) => b.addEventListener('click', () => switchTab(b.dataset.tab)));

  // ==================== TAB I: ENIGMA I / M3 ====================
  const ENIGMA_PRESETS = {
    barbarossa: {
      rotors: ['II', 'IV', 'V'],
      reflector: 'B',
      rings: 'BUL',
      pos: 'LSD',
      plugboard: 'AV BS CG DL FU HZ IN KM OW RX',
      sampleInput:
        'SFBWDNJUSEGQOBHKRTAREEZMWKPPRBXOHDROEQGBBGTQVPGVKBVVGBIMHUSZYDAJQIROAXSSSNREHYGGRPISEZBOVMQIEMMZCYSGQDGRERVBILEKXYQIRGIRQNRDNVRXCYYTNJR',
      note: 'Authentic July 7, 1941 Army Group North cipher traffic (Rotors II–IV–V, UKW-B, Rings BUL, Pos LSD, 10 plugs). Step or process to watch German plaintext DREI GEHT LANGSAM ABER SIQER VORWAERTS… emerge byte-for-byte.',
    },
    manual1930: {
      rotors: ['II', 'I', 'III'],
      reflector: 'A',
      rings: 'XMV',
      pos: 'ABL',
      plugboard: 'AM FI NV PS TU WZ',
      sampleInput:
        'FEINDLIQEINFANTERIEKOLONNEBEOBAQTETXANFANGSUEDAUSGANGBACRWALDEXENDEDREIKMOS',
      note: '1930 Wehrmacht Enigma Instruction Manual (UK National Archives HW 25/9): UKW-A, II–I–III, Rings XMV, Pos ABL, 6 plugs. Encrypts to GCDSE AHUGW TQGRK…',
    },
    doublestep: {
      rotors: ['I', 'II', 'III'],
      reflector: 'B',
      rings: 'AAA',
      pos: 'ADU',
      plugboard: '',
      sampleInput: 'ENIGMADOUBLESTEP',
      note: 'Middle rotor II has notch E; right rotor III has notch V. Starting at ADU, watch the windows step ADU → ADV → AEW → BFX! Position AE_ lasts only 1 keypress, shrinking Enigma period from 17,576 to 16,900.',
    },
  };

  let enigmaPresetKey = 'barbarossa';
  let enigmaMachine = new C.EnigmaMachine(ENIGMA_PRESETS.barbarossa);
  let enigmaInTape = '';
  let enigmaOutTape = '';
  let enigmaLastTrace = null;
  let enigmaDemoCursor = 0;

  const enigmaCanvas = document.getElementById('enigmaCanvas');
  const enigmaTraceBar = document.getElementById('enigmaTraceBar');
  const doubleStepBadge = document.getElementById('doubleStepBadge');
  const involutionBadge = document.getElementById('involutionBadge');
  const qwertzKeyboard = document.getElementById('qwertzKeyboard');
  const enigmaInputTapeEl = document.getElementById('enigmaInputTape');
  const enigmaOutputTapeEl = document.getElementById('enigmaOutputTape');
  const enigmaCountInEl = document.getElementById('enigmaCountIn');
  const enigmaCountOutEl = document.getElementById('enigmaCountOut');
  const enigmaPresetNote = document.getElementById('enigmaPresetNote');
  const plugboardInput = document.getElementById('plugboardInput');
  const plugCountBadge = document.getElementById('plugCountBadge');
  const reflectorSel = document.getElementById('reflectorSel');

  // Populate rotor & ring dropdowns
  for (let slot = 0; slot < 3; slot++) {
    const rSel = document.getElementById('rotorSel' + slot);
    Object.keys(C.ENIGMA_ROTORS).forEach((name) => {
      const opt = document.createElement('option');
      opt.value = name;
      opt.textContent = name;
      rSel.appendChild(opt);
    });
    rSel.addEventListener('change', () => {
      enigmaMachine.rotorNames[slot] = rSel.value;
      enigmaLastTrace = null;
      syncEnigmaUI();
    });

    const ringSel = document.getElementById('ringSel' + slot);
    for (let i = 0; i < 26; i++) {
      const opt = document.createElement('option');
      opt.value = ALPHA[i];
      opt.textContent = ALPHA[i] + ' (' + String(i + 1).padStart(2, '0') + ')';
      ringSel.appendChild(opt);
    }
    ringSel.addEventListener('change', () => {
      enigmaMachine.rings[slot] = ringSel.value.charCodeAt(0) - 65;
      enigmaLastTrace = null;
      syncEnigmaUI();
    });
  }

  document.querySelectorAll('.step-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const slot = Number(btn.dataset.posSlot);
      const delta = Number(btn.dataset.delta);
      enigmaMachine.pos[slot] = (enigmaMachine.pos[slot] + delta + 26) % 26;
      enigmaLastTrace = null;
      syncEnigmaUI();
    });
  });

  reflectorSel.addEventListener('change', () => {
    enigmaMachine.setReflector(reflectorSel.value);
    enigmaLastTrace = null;
    syncEnigmaUI();
  });

  plugboardInput.addEventListener('input', () => {
    enigmaMachine.setPlugboard(plugboardInput.value);
    plugCountBadge.textContent = enigmaMachine.plugPairs.length + ' pairs';
    enigmaLastTrace = null;
    drawEnigmaCanvas();
  });

  document.getElementById('enigmaRandPlugBtn').addEventListener('click', () => {
    const str = C.randomPlugboard(10);
    plugboardInput.value = str;
    enigmaMachine.setPlugboard(str);
    enigmaLastTrace = null;
    syncEnigmaUI();
  });

  document.getElementById('enigmaClearPlugBtn').addEventListener('click', () => {
    plugboardInput.value = '';
    enigmaMachine.setPlugboard('');
    enigmaLastTrace = null;
    syncEnigmaUI();
  });

  // Build QWERTZ Keyboard
  const QWERTZ_ROWS = ['QWERTZUIO', 'ASDFGHJK', 'PYXCVBNML'];
  const keyButtons = {};
  QWERTZ_ROWS.forEach((rowStr) => {
    const rowDiv = document.createElement('div');
    rowDiv.className = 'qwertz-row';
    for (const ch of rowStr) {
      const btn = document.createElement('button');
      btn.className = 'enigma-key';
      btn.textContent = ch;
      btn.dataset.letter = ch;
      btn.addEventListener('click', () => pressEnigmaKey(ch));
      rowDiv.appendChild(btn);
      keyButtons[ch] = btn;
    }
    qwertzKeyboard.appendChild(rowDiv);
  });

  function loadEnigmaPreset(key) {
    enigmaPresetKey = key;
    const p = ENIGMA_PRESETS[key];
    enigmaMachine = new C.EnigmaMachine(p);
    enigmaInTape = '';
    enigmaOutTape = '';
    enigmaLastTrace = null;
    enigmaDemoCursor = 0;
    document.querySelectorAll('[data-enigma-preset]').forEach((b) => {
      b.classList.toggle('active', b.dataset.enigmaPreset === key);
    });
    enigmaPresetNote.textContent = p.note;
    plugboardInput.value = p.plugboard;
    doubleStepBadge.classList.add('hidden');
    syncEnigmaUI();
    // Auto-step 1 letter on Barbarossa so the initial hero screen immediately shows a live luminous signal path!
    if (key === 'barbarossa') {
      pressEnigmaKey(p.sampleInput[0]);
      enigmaDemoCursor = 1;
    }
  }

  document.querySelectorAll('[data-enigma-preset]').forEach((b) => {
    b.addEventListener('click', () => loadEnigmaPreset(b.dataset.enigmaPreset));
  });

  function pressEnigmaKey(letter) {
    const tr = enigmaMachine.pressKey(letter);
    if (!tr) return;
    enigmaLastTrace = tr;
    enigmaInTape += tr.inputChar;
    enigmaOutTape += tr.outputChar;

    // Verify involution at current stepped rotor position
    const backCheck = enigmaMachine.traceAtCurrent(tr.output).outputChar;
    involutionBadge.textContent = `E(${tr.inputChar})=${tr.outputChar} & E(${tr.outputChar})=${backCheck} · 0% Self-Enc`;
    doubleStepBadge.classList.toggle('hidden', !tr.stepInfo.doubleStepped);

    const f = tr.forward.map((i) => ALPHA[i]);
    const b = tr.backward.map((i) => ALPHA[i]);
    enigmaTraceBar.textContent =
      `[${tr.stepInfo.before} → ${tr.stepInfo.after}${tr.stepInfo.doubleStepped ? ' ⚡DOUBLE-STEP' : ''}]  ` +
      `FWD: ${f[0]} →(Plug) ${f[1]} →(${enigmaMachine.rotorNames[2]}) ${f[2]} →(${enigmaMachine.rotorNames[1]}) ${f[3]} →(${enigmaMachine.rotorNames[0]}) ${f[4]}  ⇄  ` +
      `UKW-${enigmaMachine.reflectorName}: ${b[0]}  →  REV: ${b[1]} → ${b[2]} → ${b[3]} →(Plug) ${b[4]}`;

    syncEnigmaUI();
  }

  document.getElementById('enigmaStepDemoBtn').addEventListener('click', () => {
    const p = ENIGMA_PRESETS[enigmaPresetKey];
    if (enigmaDemoCursor >= p.sampleInput.length) {
      loadEnigmaPreset(enigmaPresetKey);
      return;
    }
    pressEnigmaKey(p.sampleInput[enigmaDemoCursor++]);
  });

  document.getElementById('enigmaRunAllBtn').addEventListener('click', () => {
    const p = ENIGMA_PRESETS[enigmaPresetKey];
    if (enigmaDemoCursor >= p.sampleInput.length) {
      enigmaMachine = new C.EnigmaMachine(p);
      enigmaInTape = '';
      enigmaOutTape = '';
      enigmaDemoCursor = 0;
    }
    while (enigmaDemoCursor < p.sampleInput.length) {
      const ch = p.sampleInput[enigmaDemoCursor++];
      const tr = enigmaMachine.pressKey(ch);
      enigmaLastTrace = tr;
      enigmaInTape += tr.inputChar;
      enigmaOutTape += tr.outputChar;
    }
    if (enigmaLastTrace) {
      const tr = enigmaLastTrace;
      const backCheck = enigmaMachine.traceAtCurrent(tr.output).outputChar;
      involutionBadge.textContent = `E(${tr.inputChar})=${tr.outputChar} & E(${tr.outputChar})=${backCheck} · 0% Self-Enc`;
      doubleStepBadge.classList.toggle('hidden', !tr.stepInfo.doubleStepped);
      enigmaTraceBar.textContent =
        `Processed ${enigmaInTape.length} chars · Final rotors ${tr.pos} · Last: ${tr.inputChar} ↔ ${tr.outputChar}`;
    }
    syncEnigmaUI();
  });

  document.getElementById('enigmaClearTapeBtn').addEventListener('click', () => {
    const p = ENIGMA_PRESETS[enigmaPresetKey];
    enigmaMachine = new C.EnigmaMachine(p);
    enigmaInTape = '';
    enigmaOutTape = '';
    enigmaLastTrace = null;
    enigmaDemoCursor = 0;
    doubleStepBadge.classList.add('hidden');
    involutionBadge.textContent = 'Involution: E(E(x)) = x · 0% Self-Enc';
    enigmaTraceBar.textContent = 'Machine reset to preset start position. Click any key or press A–Z on your keyboard.';
    syncEnigmaUI();
  });

  function syncEnigmaUI() {
    for (let s = 0; s < 3; s++) {
      document.getElementById('rotorSel' + s).value = enigmaMachine.rotorNames[s];
      document.getElementById('ringSel' + s).value = ALPHA[enigmaMachine.rings[s]];
      const win = document.getElementById('posWin' + s);
      const curChar = ALPHA[enigmaMachine.pos[s]];
      const notchChar = C.ENIGMA_ROTORS[enigmaMachine.rotorNames[s]].notch;
      win.textContent = curChar;
      win.classList.toggle('at-notch', s > 0 && curChar === notchChar);
      document.getElementById('notchInfo' + s).textContent = 'Notch: ' + notchChar;
    }
    reflectorSel.value = enigmaMachine.reflectorName;
    plugCountBadge.textContent = enigmaMachine.plugPairs.length + ' pairs';
    enigmaInputTapeEl.textContent = formatGroups5(enigmaInTape);
    enigmaOutputTapeEl.textContent = formatGroups5(enigmaOutTape);
    enigmaCountInEl.textContent = `(${enigmaInTape.length} char${enigmaInTape.length === 1 ? '' : 's'})`;
    enigmaCountOutEl.textContent = `(${enigmaOutTape.length} char${enigmaOutTape.length === 1 ? '' : 's'})`;

    Object.values(keyButtons).forEach((b) => {
      b.classList.remove('active-in', 'active-lamp');
    });
    if (enigmaLastTrace) {
      if (keyButtons[enigmaLastTrace.inputChar]) keyButtons[enigmaLastTrace.inputChar].classList.add('active-in');
      if (keyButtons[enigmaLastTrace.outputChar]) keyButtons[enigmaLastTrace.outputChar].classList.add('active-lamp');
    }
    drawEnigmaCanvas();
  }

  function drawEnigmaCanvas() {
    const W = 820;
    const H = 400;
    const ctx = setupHiDPI(enigmaCanvas, W, H);

    // Bakelite background
    ctx.fillStyle = '#171614';
    ctx.fillRect(0, 0, W, H);

    // Subtle brass grid
    ctx.strokeStyle = 'rgba(214, 158, 46, 0.06)';
    ctx.lineWidth = 1;
    for (let x = 20; x < W; x += 28) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, H);
      ctx.stroke();
    }

    // 7 stage columns: KEY/LAMP, PLUG, ETW, R(Fast), M(Mid), L(Slow), UKW
    const cols = [
      { x: 54,  title: 'KEY/LAMP', sub: 'I/O' },
      { x: 162, title: 'PLUGBOARD', sub: enigmaMachine.plugPairs.length + ' pairs' },
      { x: 274, title: 'ETW', sub: 'A–Z' },
      { x: 396, title: 'ROTOR ' + enigmaMachine.rotorNames[2], sub: 'R · ' + ALPHA[enigmaMachine.pos[2]], slot: 2 },
      { x: 518, title: 'ROTOR ' + enigmaMachine.rotorNames[1], sub: 'M · ' + ALPHA[enigmaMachine.pos[1]], slot: 1 },
      { x: 640, title: 'ROTOR ' + enigmaMachine.rotorNames[0], sub: 'L · ' + ALPHA[enigmaMachine.pos[0]], slot: 0 },
      { x: 756, title: 'UKW-' + enigmaMachine.reflectorName, sub: 'Reflector' },
    ];

    const topY = 56;
    const botY = 382;
    const rowStep = (botY - topY) / 25;
    function yOf(i) {
      return topY + i * rowStep;
    }

    // Draw column housings
    cols.forEach((col, ci) => {
      const boxW = ci === 0 ? 52 : ci === 6 ? 64 : 68;
      const isNotch =
        col.slot !== undefined &&
        col.slot > 0 &&
        ALPHA[enigmaMachine.pos[col.slot]] === C.ENIGMA_ROTORS[enigmaMachine.rotorNames[col.slot]].notch;

      ctx.fillStyle = ci === 6 ? 'rgba(181, 124, 28, 0.14)' : 'rgba(255, 250, 235, 0.035)';
      ctx.strokeStyle = isNotch ? 'rgba(224, 90, 77, 0.72)' : 'rgba(214, 158, 46, 0.24)';
      ctx.lineWidth = isNotch ? 1.6 : 1;
      ctx.beginPath();
      ctx.roundRect(col.x - boxW / 2, 12, boxW, H - 20, 8);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = isNotch ? '#ff9489' : '#e3ad42';
      ctx.font = '700 10px ui-monospace, Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(col.title, col.x, 28);

      ctx.fillStyle = '#9c927f';
      ctx.font = '600 9.5px ui-monospace, Menlo, monospace';
      ctx.fillText(col.sub, col.x, 42);
    });

    // Subtle background internal wiring preview for all 26 lines across rotors
    ctx.lineWidth = 0.6;
    ctx.strokeStyle = 'rgba(227, 173, 66, 0.08)';
    for (let i = 0; i < 26; i++) {
      // Plugboard connections
      const pOut = enigmaMachine.plug[i];
      if (pOut !== i && i < pOut) {
        ctx.beginPath();
        ctx.moveTo(cols[0].x + 22, yOf(i));
        ctx.bezierCurveTo(cols[1].x - 24, yOf(i), cols[1].x - 24, yOf(pOut), cols[1].x + 14, yOf(pOut));
        ctx.stroke();
      }
    }

    // Draw contact labels A..Z on columns 0, 2, 3, 4, 5, 6
    ctx.font = '600 9px ui-monospace, Menlo, monospace';
    ctx.textBaseline = 'middle';
    for (let i = 0; i < 26; i++) {
      const y = yOf(i);
      const isIn = enigmaLastTrace && enigmaLastTrace.input === i;
      const isOut = enigmaLastTrace && enigmaLastTrace.output === i;

      // Key/Lamp column
      ctx.textAlign = 'center';
      if (isOut) {
        ctx.fillStyle = '#ffca4b';
        ctx.beginPath();
        ctx.arc(cols[0].x, y, 7.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#171614';
      } else if (isIn) {
        ctx.fillStyle = '#d96b27';
        ctx.beginPath();
        ctx.arc(cols[0].x, y, 7, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#fff';
      } else {
        ctx.fillStyle = '#8b8170';
      }
      ctx.fillText(ALPHA[i], cols[0].x, y + 0.5);

      // Tiny brass pin dots on intermediate columns
      for (let ci = 1; ci <= 6; ci++) {
        ctx.fillStyle = 'rgba(227, 173, 66, 0.35)';
        ctx.beginPath();
        ctx.arc(cols[ci].x, y, 1.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Draw active glowing signal trace!
    if (enigmaLastTrace) {
      const fwd = enigmaLastTrace.forward; // [in, afterPlug, afterR2, afterR1, afterR0]
      const rev = enigmaLastTrace.backward; // [afterRef, afterR0Rev, afterR1Rev, afterR2Rev, out]

      const fwdPoints = [
        { x: cols[0].x + 8, y: yOf(fwd[0]), ch: ALPHA[fwd[0]] },
        { x: cols[1].x,     y: yOf(fwd[1]), ch: ALPHA[fwd[1]] },
        { x: cols[2].x,     y: yOf(fwd[1]), ch: ALPHA[fwd[1]] },
        { x: cols[3].x,     y: yOf(fwd[2]), ch: ALPHA[fwd[2]] },
        { x: cols[4].x,     y: yOf(fwd[3]), ch: ALPHA[fwd[3]] },
        { x: cols[5].x,     y: yOf(fwd[4]), ch: ALPHA[fwd[4]] },
        { x: cols[6].x - 12, y: yOf(fwd[4]), ch: ALPHA[fwd[4]] },
      ];

      const revPoints = [
        { x: cols[6].x - 12, y: yOf(rev[0]), ch: ALPHA[rev[0]] },
        { x: cols[5].x,     y: yOf(rev[1]), ch: ALPHA[rev[1]] },
        { x: cols[4].x,     y: yOf(rev[2]), ch: ALPHA[rev[2]] },
        { x: cols[3].x,     y: yOf(rev[3]), ch: ALPHA[rev[3]] },
        { x: cols[2].x,     y: yOf(rev[3]), ch: ALPHA[rev[3]] },
        { x: cols[1].x,     y: yOf(rev[3]), ch: ALPHA[rev[3]] },
        { x: cols[0].x + 8, y: yOf(rev[4]), ch: ALPHA[rev[4]] },
      ];

      function drawBezierPath(pts, color, glowColor) {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.6;
        ctx.shadowColor = glowColor;
        ctx.shadowBlur = 10;
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        for (let k = 0; k < pts.length - 1; k++) {
          const p0 = pts[k];
          const p1 = pts[k + 1];
          const mx = (p0.x + p1.x) * 0.5;
          ctx.bezierCurveTo(mx, p0.y, mx, p1.y, p1.x, p1.y);
        }
        ctx.stroke();
        ctx.restore();
      }

      // Forward copper path
      drawBezierPath(fwdPoints, '#f08238', 'rgba(240, 130, 56, 0.75)');

      // Reflector U-turn loop on column 6
      ctx.save();
      ctx.strokeStyle = '#ffca4b';
      ctx.lineWidth = 2.6;
      ctx.shadowColor = 'rgba(255, 202, 75, 0.8)';
      ctx.shadowBlur = 10;
      const yA = yOf(fwd[4]);
      const yB = yOf(rev[0]);
      ctx.beginPath();
      ctx.moveTo(cols[6].x - 12, yA);
      ctx.bezierCurveTo(cols[6].x + 28, yA, cols[6].x + 28, yB, cols[6].x - 12, yB);
      ctx.stroke();
      ctx.restore();

      // Return cobalt-teal path
      drawBezierPath(revPoints, '#27b8d0', 'rgba(39, 184, 208, 0.75)');

      // Highlight stage nodes with letter pills
      function drawNodePill(x, y, label, bg) {
        ctx.fillStyle = bg;
        ctx.beginPath();
        ctx.arc(x, y, 6.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#12110f';
        ctx.font = '800 8.5px ui-monospace, Menlo, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(label, x, y + 0.5);
      }

      for (let k = 1; k <= 5; k++) {
        drawNodePill(fwdPoints[k].x, fwdPoints[k].y, fwdPoints[k].ch, '#f08238');
      }
      for (let k = 1; k <= 4; k++) {
        drawNodePill(revPoints[k].x, revPoints[k].y, revPoints[k].ch, '#27b8d0');
      }
    }
  }

  // Physical keyboard listener when Enigma tab is active and not typing in an input
  window.addEventListener('keydown', (e) => {
    if (activeTab !== 'enigma') return;
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA')) {
      return;
    }
    if (!e.metaKey && !e.ctrlKey && !e.altKey && /^[a-zA-Z]$/.test(e.key)) {
      pressEnigmaKey(e.key.toUpperCase());
    }
  });

  // ==================== TAB II: REJEWSKI 1932 ====================
  const rejCanvas = document.getElementById('rejewskiCanvas');
  const rejOrderSel = document.getElementById('rejOrderSel');
  const rejPosInput = document.getElementById('rejPosInput');
  const rejPlugDisplay = document.getElementById('rejPlugDisplay');
  const rejInterceptSlider = document.getElementById('rejInterceptSlider');
  const rejCountLabel = document.getElementById('rejCountLabel');
  const rejCoverageRow = document.getElementById('rejCoverageRow');
  const rejSampleList = document.getElementById('rejSampleList');
  const rejSigStrip = document.getElementById('rejSigStrip');
  const rejScanTime = document.getElementById('rejScanTime');
  const rejMatchSummary = document.getElementById('rejMatchSummary');
  const rejMatchPills = document.getElementById('rejMatchPills');

  let rejState = {
    rotors: ['I', 'II', 'III'],
    reflector: 'B',
    pos: 'AAA',
    plugboard: 'AV BS CG DL FU HZ IN KM OW RX',
    intercepts: 120,
    seed: 19321209,
    data: null,
    sim: null,
    scan: null,
  };

  function recomputeRejewski(runScan) {
    const opts = {
      rotors: rejState.rotors,
      reflector: rejState.reflector,
      rings: 'AAA',
      pos: rejState.pos,
      plugboard: rejState.plugboard,
    };
    rejState.data = C.computeRejewskiCharacteristics(opts);
    rejState.sim = C.simulateIntercepts(opts, rejState.intercepts, rejState.seed);

    rejPlugDisplay.textContent = rejState.plugboard || '(No plugboard cables)';
    rejCountLabel.textContent = rejState.intercepts + ' messages';

    const names = ['AD (1→4)', 'BE (2→5)', 'CF (3→6)'];
    rejCoverageRow.innerHTML = rejState.sim.edgeCounts
      .map((cnt, i) => `<div class="cov-chip"><strong>${names[i]}</strong><br/>${cnt}/26 edges</div>`)
      .join('');

    rejSampleList.innerHTML =
      '<strong>Sample Intercepted Indicators (XYZXYZ):</strong><br/>' +
      rejState.sim.sampleIndicators
        .slice(0, 4)
        .map((s) => `${s.plainKey}${s.plainKey} → <strong>${s.cipher6}</strong>`)
        .join(' &nbsp;|&nbsp; ');

    const sigParts = rejState.data.characteristics.map((c) => `${c.name}: (${c.lengths.join(', ')})`);
    rejSigStrip.textContent =
      `Characteristic Signature (100% Plugboard-Invariant):  ` + sigParts.join('   ·   ');

    if (runScan) {
      runCyclometerScan();
    }
    drawRejewskiCanvas();
  }

  function runCyclometerScan() {
    const scan = C.scanCyclometerCatalog(rejState.rotors, rejState.reflector, rejState.data.fullSignature);
    rejState.scan = scan;
    rejScanTime.textContent = `${scan.elapsedMs.toFixed(1)} ms`;
    const pct = ((scan.matches.length / scan.scanned) * 100).toFixed(3);
    rejMatchSummary.innerHTML =
      `Scanned <strong>17,576</strong> rotor settings (ignoring <strong>150.7 trillion</strong> plugboard wirings) → ` +
      `<strong>${scan.matches.length}</strong> match${scan.matches.length === 1 ? '' : 'es'} (${pct}%):`;
    rejMatchPills.innerHTML = scan.matches
      .slice(0, 48)
      .map(
        (m) =>
          `<span class="match-pill ${m === rejState.pos ? 'is-secret' : ''}">${m}${
            m === rejState.pos ? ' ★' : ''
          }</span>`
      )
      .join('');
    if (scan.matches.length > 48) {
      rejMatchPills.innerHTML += `<span class="match-pill">+${scan.matches.length - 48} more</span>`;
    }
  }

  document.querySelectorAll('[data-rej-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-rej-preset]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const k = btn.dataset.rejPreset;
      if (k === 'RAND') {
        rejState.pos =
          ALPHA[Math.floor(Math.random() * 26)] +
          ALPHA[Math.floor(Math.random() * 26)] +
          ALPHA[Math.floor(Math.random() * 26)];
      } else {
        rejState.pos = k;
      }
      rejPosInput.value = rejState.pos;
      recomputeRejewski(true);
    });
  });

  rejOrderSel.addEventListener('change', () => {
    rejState.rotors = rejOrderSel.value.split(',');
    recomputeRejewski(true);
  });

  rejPosInput.addEventListener('input', () => {
    const clean = rejPosInput.value.toUpperCase().replace(/[^A-Z]/g, '');
    if (clean.length === 3) {
      rejState.pos = clean;
      recomputeRejewski(true);
    }
  });

  document.getElementById('rejScramblePlugBtn').addEventListener('click', () => {
    rejState.plugboard = C.randomPlugboard(10);
    // Note: no need to rescan — signature is mathematically invariant! We still verify fast.
    recomputeRejewski(false);
  });

  rejInterceptSlider.addEventListener('input', () => {
    rejState.intercepts = Number(rejInterceptSlider.value);
    recomputeRejewski(false);
  });

  document.getElementById('rejScanBtn').addEventListener('click', () => {
    runCyclometerScan();
  });

  function drawRejewskiCanvas() {
    if (!rejState.data) return;
    const W = 820;
    const H = 420;
    const ctx = setupHiDPI(rejCanvas, W, H);

    ctx.fillStyle = '#171614';
    ctx.fillRect(0, 0, W, H);

    const PAIR_COLORS = ['#f0b94b', '#2bc0d6', '#e86f51', '#b78bfa', '#58c987', '#f071a8', '#8ab4f8'];
    const bayW = (W - 36) / 3;

    rejState.data.characteristics.forEach((ch, bi) => {
      const bx = 12 + bi * (bayW + 6);
      const by = 12;
      const bh = H - 24;

      // Bay panel
      ctx.fillStyle = 'rgba(255, 250, 238, 0.03)';
      ctx.strokeStyle = 'rgba(214, 158, 46, 0.25)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, by, bayW, bh, 10);
      ctx.fill();
      ctx.stroke();

      // Header
      ctx.fillStyle = '#e3ad42';
      ctx.font = '700 12px ui-monospace, Menlo, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
      ctx.fillText(`Permutation ${ch.name}`, bx + 12, by + 24);

      ctx.fillStyle = '#9f9583';
      ctx.font = '600 10px ui-monospace, Menlo, monospace';
      ctx.textAlign = 'right';
      ctx.fillText(`(${ch.lengths.join(',')})`, bx + bayW - 12, by + 24);

      // Lay out twin pairs vertically inside this bay
      const numPairs = ch.cycles.length / 2;
      const areaTop = by + 40;
      const areaH = bh - 50;
      const rowH = areaH / Math.max(1, numPairs);
      const obsArr = rejState.sim.observed[bi];

      for (let p = 0; p < numPairs; p++) {
        const color = PAIR_COLORS[p % PAIR_COLORS.length];
        const cycA = ch.cycles[2 * p];
        const cycB = ch.cycles[2 * p + 1];
        const cy = areaTop + (p + 0.5) * rowH;
        const maxR = Math.min(rowH * 0.35, bayW * 0.16, 42);
        const r = cycA.length === 1 ? 13 : Math.max(18, Math.min(maxR, 12 + cycA.length * 3.4));

        // Draw subtle twin-pair bracket label
        ctx.fillStyle = 'rgba(255,255,255,0.06)';
        ctx.beginPath();
        ctx.roundRect(bx + 8, cy - Math.max(r + 12, 22), bayW - 16, Math.max((r + 12) * 2, 44), 8);
        ctx.fill();

        const cxA = bx + bayW * 0.25;
        const cxB = bx + bayW * 0.75;

        // Twin length pill in center
        ctx.fillStyle = color;
        ctx.font = '700 9.5px ui-monospace, Menlo, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(`2×${cycA.length}`, bx + bayW * 0.5, cy);

        [
          { cyc: cycA, cx: cxA },
          { cyc: cycB, cx: cxB },
        ].forEach(({ cyc, cx }) => {
          const n = cyc.length;
          if (n === 1) {
            const seen = obsArr[cyc[0]] !== -1;
            ctx.strokeStyle = seen ? color : 'rgba(180,170,150,0.35)';
            ctx.lineWidth = 1.6;
            ctx.setLineDash(seen ? [] : [3, 3]);
            ctx.beginPath();
            ctx.arc(cx, cy, 13, 0, Math.PI * 2);
            ctx.stroke();
            ctx.setLineDash([]);

            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(cx, cy, 8.5, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = '#171614';
            ctx.font = '800 9.5px ui-monospace, Menlo, monospace';
            ctx.fillText(ALPHA[cyc[0]], cx, cy + 0.5);
            return;
          }

          const pts = [];
          for (let k = 0; k < n; k++) {
            const ang = -Math.PI / 2 + (k / n) * Math.PI * 2;
            pts.push({ x: cx + Math.cos(ang) * r, y: cy + Math.sin(ang) * r, idx: cyc[k] });
          }

          // Directed edges
          for (let k = 0; k < n; k++) {
            const p0 = pts[k];
            const p1 = pts[(k + 1) % n];
            const seen = obsArr[p0.idx] !== -1;
            ctx.strokeStyle = seen ? color : 'rgba(170, 160, 145, 0.3)';
            ctx.lineWidth = seen ? 1.8 : 1.1;
            ctx.setLineDash(seen ? [] : [3, 3]);
            ctx.beginPath();
            ctx.moveTo(p0.x, p0.y);
            ctx.lineTo(p1.x, p1.y);
            ctx.stroke();
          }
          ctx.setLineDash([]);

          // Nodes
          const nodeR = n > 9 ? 7.2 : 8.5;
          for (let k = 0; k < n; k++) {
            const pt = pts[k];
            const seen = obsArr[pt.idx] !== -1;
            ctx.fillStyle = seen ? color : '#2f2c26';
            ctx.strokeStyle = color;
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, nodeR, 0, Math.PI * 2);
            ctx.fill();
            if (!seen) ctx.stroke();

            ctx.fillStyle = seen ? '#161411' : '#d8ccb4';
            ctx.font = n > 9 ? '800 8px ui-monospace, Menlo, monospace' : '800 9px ui-monospace, Menlo, monospace';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(ALPHA[pt.idx], pt.x, pt.y + 0.5);
          }
        });
      }
    });
  }

  // ==================== TAB III: CHAOCIPHER & RADIO DUEL ====================
  const chaoCanvas = document.getElementById('chaoCanvas');
  const chaoModeSel = document.getElementById('chaoModeSel');
  const chaoInput = document.getElementById('chaoInput');
  const chaoOutputTape = document.getElementById('chaoOutputTape');
  const chaoScrubber = document.getElementById('chaoScrubber');
  const chaoStepBadge = document.getElementById('chaoStepBadge');
  const chaoRuleBar = document.getElementById('chaoRuleBar');
  const chaoStepDetails = document.getElementById('chaoStepDetails');
  const chaoPlayBtn = document.getElementById('chaoPlayBtn');

  let chaoRun = null;
  let chaoCursor = 1;
  let chaoTimer = null;

  function recomputeChaocipher() {
    const decrypt = chaoModeSel.value === 'decrypt';
    const clean = chaoInput.value.toUpperCase().replace(/[^A-Z]/g, '');
    chaoRun = C.chaocipherProcess(clean, C.CHAOCIPHER_DEFAULT_LEFT, C.CHAOCIPHER_DEFAULT_RIGHT, decrypt);
    chaoOutputTape.textContent = chaoRun.output || '—';
    chaoScrubber.max = String(chaoRun.steps.length);
    if (chaoCursor > chaoRun.steps.length) chaoCursor = chaoRun.steps.length;
    chaoScrubber.value = String(chaoCursor);
    syncChaoStepUI();
  }

  function syncChaoStepUI() {
    const total = chaoRun ? chaoRun.steps.length : 0;
    chaoStepBadge.textContent = `Step ${chaoCursor} / ${total} · Keyspace (26!)² ≈ 176.8 bits`;
    if (chaoCursor === 0 || !chaoRun || total === 0) {
      chaoRuleBar.textContent =
        'Initial Wheels (Byrne 1918 / Rubin 2010): Left CT = HXUCZVAMDSLKPEFJRIGTWOBNYQ · Right PT = PTLNBQDEOYSFAVZKGJRIHWXUMC';
      chaoStepDetails.innerHTML =
        `<strong>Initial State (Step 0)</strong><br/>` +
        `Left (CT):  ${C.CHAOCIPHER_DEFAULT_LEFT}<br/>` +
        `Right (PT): ${C.CHAOCIPHER_DEFAULT_RIGHT}<br/>` +
        `Press <strong>Step ▶</strong> to watch both wheels rotate to Zenith and permute to Nadir.`;
    } else {
      const st = chaoRun.steps[chaoCursor - 1];
      const modeWord = chaoModeSel.value === 'decrypt' ? 'Decrypt' : 'Encrypt';
      chaoRuleBar.textContent =
        `Step ${chaoCursor}: ${modeWord} ${st.inputChar} → ${st.outputChar} (matched at slot ${st.hitIdx + 1}) · ` +
        `Left extracted '${st.leftExtracted}' (2→14) · Right +1 shift, extracted '${st.rightExtracted}' (3→14)`;
      chaoStepDetails.innerHTML =
        `<strong>Step ${chaoCursor}: ${st.inputChar} → ${st.outputChar}</strong> (slot #${st.hitIdx + 1})<br/>` +
        `L after: ${st.leftAfter}<br/>` +
        `R after: ${st.rightAfter}<br/>` +
        `Output so far: <strong>${chaoRun.output.slice(0, chaoCursor)}</strong>`;
    }
    drawChaoCanvas();
  }

  function stopChaoPlay() {
    if (chaoTimer) {
      clearInterval(chaoTimer);
      chaoTimer = null;
    }
    chaoPlayBtn.textContent = '▶ Play';
  }

  chaoPlayBtn.addEventListener('click', () => {
    if (chaoTimer) {
      stopChaoPlay();
      return;
    }
    if (!chaoRun || chaoRun.steps.length === 0) return;
    if (chaoCursor >= chaoRun.steps.length) chaoCursor = 0;
    chaoPlayBtn.textContent = '⏸ Pause';
    chaoTimer = setInterval(() => {
      if (document.hidden || activeTab !== 'chaocipher') {
        stopChaoPlay();
        return;
      }
      if (chaoCursor < chaoRun.steps.length) {
        chaoCursor++;
        chaoScrubber.value = String(chaoCursor);
        syncChaoStepUI();
      } else {
        stopChaoPlay();
      }
    }, 650);
  });

  document.getElementById('chaoResetBtn').addEventListener('click', () => {
    stopChaoPlay();
    chaoCursor = 0;
    chaoScrubber.value = '0';
    syncChaoStepUI();
  });

  document.getElementById('chaoPrevBtn').addEventListener('click', () => {
    stopChaoPlay();
    if (chaoCursor > 0) {
      chaoCursor--;
      chaoScrubber.value = String(chaoCursor);
      syncChaoStepUI();
    }
  });

  document.getElementById('chaoNextBtn').addEventListener('click', () => {
    stopChaoPlay();
    if (chaoRun && chaoCursor < chaoRun.steps.length) {
      chaoCursor++;
      chaoScrubber.value = String(chaoCursor);
      syncChaoStepUI();
    }
  });

  chaoScrubber.addEventListener('input', () => {
    stopChaoPlay();
    chaoCursor = Number(chaoScrubber.value);
    syncChaoStepUI();
  });

  chaoModeSel.addEventListener('change', () => {
    stopChaoPlay();
    chaoCursor = 1;
    recomputeChaocipher();
  });

  chaoInput.addEventListener('input', () => {
    stopChaoPlay();
    chaoCursor = 1;
    recomputeChaocipher();
  });

  document.getElementById('chaoCanonicalBtn').addEventListener('click', () => {
    stopChaoPlay();
    chaoModeSel.value = 'encrypt';
    chaoInput.value = 'WELLDONEISBETTERTHANWELLSAID';
    chaoCursor = 1;
    recomputeChaocipher();
  });

  document.getElementById('chaoSwapBtn').addEventListener('click', () => {
    stopChaoPlay();
    if (!chaoRun || !chaoRun.output) return;
    chaoInput.value = chaoRun.output;
    chaoModeSel.value = chaoModeSel.value === 'encrypt' ? 'decrypt' : 'encrypt';
    chaoCursor = 1;
    recomputeChaocipher();
  });

  function drawChaoCanvas() {
    const W = 820;
    const H = 360;
    const ctx = setupHiDPI(chaoCanvas, W, H);

    ctx.fillStyle = '#171614';
    ctx.fillRect(0, 0, W, H);

    const stepObj = chaoCursor > 0 && chaoRun && chaoRun.steps[chaoCursor - 1] ? chaoRun.steps[chaoCursor - 1] : null;
    const leftStr = stepObj ? stepObj.leftAfter : C.CHAOCIPHER_DEFAULT_LEFT;
    const rightStr = stepObj ? stepObj.rightAfter : C.CHAOCIPHER_DEFAULT_RIGHT;

    function drawWheel(cx, cy, radius, alphabetStr, title, subtitle, extractSlot, extractedChar) {
      // Wooden/brass notched wheel body
      const grad = ctx.createRadialGradient(cx, cy, 18, cx, cy, radius + 16);
      grad.addColorStop(0, '#2c251c');
      grad.addColorStop(0.75, '#221d16');
      grad.addColorStop(1, '#3b3021');
      ctx.fillStyle = grad;
      ctx.strokeStyle = '#9c7330';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, radius + 15, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Inner brass hub
      ctx.fillStyle = '#191714';
      ctx.strokeStyle = 'rgba(227, 173, 66, 0.45)';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(cx, cy, radius - 30, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Center title
      ctx.fillStyle = '#e3ad42';
      ctx.font = '700 12px ui-monospace, Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(title, cx, cy - 12);
      ctx.fillStyle = '#9e9482';
      ctx.font = '600 10px ui-monospace, Menlo, monospace';
      ctx.fillText(subtitle, cx, cy + 6);
      if (extractedChar) {
        ctx.fillStyle = '#2bc0d6';
        ctx.font = '700 10px ui-monospace, Menlo, monospace';
        ctx.fillText(`Drop '${extractedChar}' → #14`, cx, cy + 24);
      }

      // Draw extraction arc inside wheel (slot 2 or 3 -> nadir slot 14)
      const angStart = -Math.PI / 2 + ((extractSlot - 1) / 26) * Math.PI * 2;
      const angNadir = -Math.PI / 2 + (13 / 26) * Math.PI * 2; // 6 o'clock
      ctx.save();
      ctx.strokeStyle = 'rgba(43, 192, 214, 0.55)';
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(cx, cy, radius - 22, angStart, angNadir);
      ctx.stroke();
      ctx.restore();

      // 26 teeth/letters
      for (let i = 0; i < 26; i++) {
        const ang = -Math.PI / 2 + (i / 26) * Math.PI * 2;
        const x = cx + Math.cos(ang) * radius;
        const y = cy + Math.sin(ang) * radius;
        const isZenith = i === 0;
        const isNadir = i === 13;
        const isExtractedTarget = i === 13 && !!extractedChar;

        ctx.beginPath();
        ctx.arc(x, y, isZenith || isNadir ? 11 : 9.5, 0, Math.PI * 2);
        if (isZenith) {
          ctx.fillStyle = '#ffca4b';
        } else if (isExtractedTarget) {
          ctx.fillStyle = '#2bc0d6';
        } else if (isNadir) {
          ctx.fillStyle = '#c8463a';
        } else {
          ctx.fillStyle = '#2c2822';
        }
        ctx.fill();
        ctx.strokeStyle = isZenith ? '#fff2be' : isNadir ? '#ff9f96' : 'rgba(227, 173, 66, 0.35)';
        ctx.lineWidth = 1.1;
        ctx.stroke();

        ctx.fillStyle = isZenith || isNadir || isExtractedTarget ? '#151310' : '#efe7d5';
        ctx.font = '800 10px ui-monospace, Menlo, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(alphabetStr[i], x, y + 0.5);
      }

      // Zenith (+) & Nadir (*) exterior markers
      ctx.fillStyle = '#ffca4b';
      ctx.font = '700 10px ui-monospace, Menlo, monospace';
      ctx.fillText('ZENITH (+) #1', cx, cy - radius - 24);

      ctx.fillStyle = '#e5685d';
      ctx.fillText('NADIR (*) #14', cx, cy + radius + 26);
    }

    drawWheel(
      215,
      180,
      126,
      leftStr,
      'LEFT WHEEL',
      'Ciphertext (CT)',
      2,
      stepObj ? stepObj.leftExtracted : null
    );
    drawWheel(
      605,
      180,
      126,
      rightStr,
      'RIGHT WHEEL',
      'Plaintext (PT)',
      3,
      stepObj ? stepObj.rightExtracted : null
    );

    // Center engagement badge
    ctx.fillStyle = '#242019';
    ctx.strokeStyle = '#9c7330';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.roundRect(365, 146, 90, 68, 10);
    ctx.fill();
    ctx.stroke();

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    if (stepObj) {
      ctx.fillStyle = '#9e9482';
      ctx.font = '700 9px ui-monospace, Menlo, monospace';
      ctx.fillText(`STEP ${chaoCursor}`, 410, 162);
      ctx.fillStyle = '#ffca4b';
      ctx.font = '800 18px ui-monospace, Menlo, monospace';
      ctx.fillText(`${stepObj.inputChar} → ${stepObj.outputChar}`, 410, 183);
      ctx.fillStyle = '#2bc0d6';
      ctx.font = '600 9px ui-monospace, Menlo, monospace';
      ctx.fillText(`slot #${stepObj.hitIdx + 1}`, 410, 202);
    } else {
      ctx.fillStyle = '#e3ad42';
      ctx.font = '700 10px ui-monospace, Menlo, monospace';
      ctx.fillText('READY', 410, 174);
      ctx.fillStyle = '#9e9482';
      ctx.font = '600 9px ui-monospace, Menlo, monospace';
      ctx.fillText('Step ▶', 410, 192);
    }
  }

  // ==================== RADIO STATIC GLITCH DUEL ====================
  const DUEL_PLAINTEXT = 'WEATHERREPORTNORTHATLANTICCLEARSKIES';
  let duelGlitchIdx = 6;

  function renderRadioDuel() {
    const duel = C.runRadioGlitchDuel(DUEL_PLAINTEXT, duelGlitchIdx);
    const clickStrip = document.getElementById('duelClickTape');
    const enigmaStrip = document.getElementById('duelEnigmaTape');
    const chaoStrip = document.getElementById('duelChaoTape');

    document.getElementById('duelEnigmaStat').textContent =
      `Enigma Error: ${duel.enigma.errorCount}/${duel.plaintext.length} (${duel.enigma.errorPct.toFixed(1)}%)`;
    document.getElementById('duelChaoStat').textContent =
      `Chaocipher Error: ${duel.chaocipher.errorCount}/${duel.plaintext.length} (${duel.chaocipher.errorPct.toFixed(0)}%)`;

    clickStrip.innerHTML = '';
    enigmaStrip.innerHTML = '';
    chaoStrip.innerHTML = '';

    for (let i = 0; i < duel.plaintext.length; i++) {
      const cCell = document.createElement('span');
      cCell.className = 'ch-cell' + (i === duelGlitchIdx ? ' glitch-here' : '');
      cCell.textContent = duel.plaintext[i];
      cCell.title = `Inject 1-letter radio static error at position ${i + 1}`;
      cCell.addEventListener('click', () => {
        duelGlitchIdx = i;
        renderRadioDuel();
      });
      clickStrip.appendChild(cCell);

      const eCell = document.createElement('span');
      const eOk = duel.enigma.decrypted[i] === duel.plaintext[i];
      eCell.className = 'ch-cell ' + (eOk ? 'ok-char' : 'err-char');
      eCell.textContent = duel.enigma.decrypted[i];
      enigmaStrip.appendChild(eCell);

      const chCell = document.createElement('span');
      const chOk = duel.chaocipher.decrypted[i] === duel.plaintext[i];
      chCell.className = 'ch-cell ' + (chOk ? 'ok-char' : 'err-char');
      chCell.textContent = duel.chaocipher.decrypted[i];
      chaoStrip.appendChild(chCell);
    }
  }

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) stopChaoPlay();
  });

  // ==================== BOOT ====================
  loadEnigmaPreset('barbarossa');
  recomputeRejewski(true);
  recomputeChaocipher();
  renderRadioDuel();
})();
