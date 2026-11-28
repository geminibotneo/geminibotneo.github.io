import {
  ROWS,
  COLS,
  SolariBoard,
  DEPARTURE_BOARDS,
  VOYAGER_BOARDS,
  HAIKU_BOARDS,
  MOSAIC_BOARDS,
  buildWorldClockBoard,
} from './drum.js';
import { SolariFoley } from './audio.js';
import { SolariRenderer } from './renderer.js';

const canvas = document.getElementById('boardCanvas');
const boardStage = document.getElementById('boardStage');
const chassisWrap = document.getElementById('chassisWrap');
const boardSubtitle = document.getElementById('boardSubtitle');
const ledDot = document.getElementById('ledDot');
const statActive = document.getElementById('statActive');
const statFlips = document.getElementById('statFlips');

const btnSound = document.getElementById('btnSound');
const soundIcon = document.getElementById('soundIcon');
const soundLabel = document.getElementById('soundLabel');
const btnNext = document.getElementById('btnNext');
const btnClear = document.getElementById('btnClear');
const presetGrid = document.getElementById('presetGrid');

const selPattern = document.getElementById('selPattern');
const selSpeed = document.getElementById('selSpeed');
const selTheme = document.getElementById('selTheme');
const selVenue = document.getElementById('selVenue');

const composerInput = document.getElementById('composerInput');
const composerAlignHint = document.getElementById('composerAlignHint');
const btnAlign = document.getElementById('btnAlign');
const btnSend = document.getElementById('btnSend');

const board = new SolariBoard(ROWS, COLS, 1966);
const foley = new SolariFoley();
const renderer = new SolariRenderer(canvas, board);

let currentMode = 'departures';
let deckIndices = { departures: 0, voyager: 0, haiku: 0, mosaic: 0 };
let composerAlign = 'left';

let rafId = null;
let lastFrameMs = 0;
let clockIntervalId = null;
let idleTimeoutId = null;
let isIdlePaused = false;

const DECKS = {
  departures: DEPARTURE_BOARDS,
  voyager: VOYAGER_BOARDS,
  haiku: HAIKU_BOARDS,
  mosaic: MOSAIC_BOARDS,
};

function resetIdleTimer() {
  isIdlePaused = false;
  if (idleTimeoutId) clearTimeout(idleTimeoutId);
  // Auto-pause Live World Clock after 5 minutes of inactivity so idle CPU stays 0%
  idleTimeoutId = setTimeout(() => {
    isIdlePaused = true;
    stopClockTimer();
    updateTelemetry();
  }, 5 * 60 * 1000);
}

function updateTelemetry() {
  if (!board.isSettled()) {
    ledDot.classList.add('busy');
    statActive.textContent = `SPINNING · ${board.activeCount} DRUMS`;
  } else {
    ledDot.classList.remove('busy');
    statActive.textContent = isIdlePaused ? 'PAUSED (IDLE)' : 'SETTLED (0% CPU)';
  }
  statFlips.textContent = `${board.totalFlips.toLocaleString()} FLAPS`;
}

function ensureAnimating() {
  if (rafId !== null) return;
  lastFrameMs = performance.now();
  rafId = requestAnimationFrame(tick);
}

function tick(nowMs) {
  const dt = Math.min(0.05, Math.max(0.001, (nowMs - lastFrameMs) / 1000));
  lastFrameMs = nowMs;

  const active = board.step(dt, (cell) => {
    foley.triggerFlap(cell, Math.max(1, board.activeCount));
  });

  renderer.render();
  updateTelemetry();

  if (active > 0) {
    rafId = requestAnimationFrame(tick);
  } else {
    // Completely stop RAF loop once every mechanical drum snaps home!
    rafId = null;
  }
}

function stopClockTimer() {
  if (clockIntervalId !== null) {
    clearInterval(clockIntervalId);
    clockIntervalId = null;
  }
}

function startClockTimer() {
  stopClockTimer();
  const pushClock = (isFirst = false) => {
    if (document.hidden || isIdlePaused) return;
    const item = buildWorldClockBoard(new Date());
    boardSubtitle.textContent = item.subtitle;
    if (isFirst) {
      composerInput.value = item.lines.join('\n');
    }
    const moved = board.setTarget(item.lines, {
      align: 'left',
      pattern: isFirst ? board.cascadePattern : 'sync',
    });
    if (moved > 0) ensureAnimating();
  };

  pushClock(true);
  clockIntervalId = setInterval(() => pushClock(false), 1000);
}

function loadBoardItem(item, { snap = false } = {}) {
  boardSubtitle.textContent = item.subtitle;
  composerInput.value = item.lines.join('\n');
  composerAlign = item.align ?? 'left';
  syncAlignUi();

  if (snap) {
    board.snapTo(item.lines, composerAlign);
    renderer.render();
    updateTelemetry();
  } else {
    const moved = board.setTarget(item.lines, { align: composerAlign });
    if (moved > 0) {
      ensureAnimating();
    } else {
      // If user clicked same card, gently roll it anyway for fun feedback
      board.setTarget(item.lines, { align: composerAlign, forceRoll: true });
      ensureAnimating();
    }
  }
}

function setMode(mode, { advance = false, snap = false } = {}) {
  resetIdleTimer();
  currentMode = mode;

  for (const btn of presetGrid.querySelectorAll('button[data-mode]')) {
    btn.classList.toggle('active', btn.dataset.mode === mode);
  }

  if (mode === 'clock') {
    startClockTimer();
    return;
  }

  stopClockTimer();
  const deck = DECKS[mode];
  if (!deck) return;

  if (advance) {
    deckIndices[mode] = (deckIndices[mode] + 1) % deck.length;
  }
  loadBoardItem(deck[deckIndices[mode]], { snap });
}

function syncAlignUi() {
  composerAlignHint.textContent = composerAlign === 'center' ? 'CENTER ALIGN' : 'LEFT ALIGN';
  btnAlign.textContent = composerAlign === 'center' ? 'Left' : 'Center';
}

/* -------------------------------------------------------------------------- */
/* Event Wiring                                                               */
/* -------------------------------------------------------------------------- */

presetGrid.addEventListener('click', (e) => {
  const btn = e.target.closest('button[data-mode]');
  if (!btn) return;
  const mode = btn.dataset.mode;
  const sameMode = mode === currentMode && mode !== 'clock';
  setMode(mode, { advance: sameMode });
});

btnNext.addEventListener('click', () => {
  resetIdleTimer();
  if (currentMode === 'clock') {
    setMode('departures');
    return;
  }
  if (!DECKS[currentMode]) {
    setMode('departures');
    return;
  }
  setMode(currentMode, { advance: true });
});

btnClear.addEventListener('click', () => {
  resetIdleTimer();
  stopClockTimer();
  boardSubtitle.textContent = 'Standby — All 132 Mechanical Drums Parked';
  const blank = Array(ROWS).fill('');
  composerInput.value = '';
  const moved = board.setTarget(blank, { align: 'left' });
  if (moved > 0) ensureAnimating();
});

btnSound.addEventListener('click', async () => {
  resetIdleTimer();
  const on = await foley.setEnabled(!foley.enabled);
  btnSound.classList.toggle('sound-on', on);
  soundIcon.textContent = on ? '🔊' : '🔇';
  soundLabel.textContent = on ? 'Sound On' : 'Sound Off';
  if (on) {
    // Tactile single test click so user hears the matte PVC sound immediately
    foley.triggerFlap({ pitchFactor: 1.0, pan: 0, r: 2, c: 11 }, 1);
  }
});

selPattern.addEventListener('change', () => {
  resetIdleTimer();
  board.cascadePattern = selPattern.value;
});

selSpeed.addEventListener('change', () => {
  resetIdleTimer();
  board.baseFlipsPerSec = Number(selSpeed.value) || 19;
});

selTheme.addEventListener('change', () => {
  resetIdleTimer();
  const t = selTheme.value;
  chassisWrap.dataset.theme = t;
  renderer.setTheme(t);
  renderer.render();
});

selVenue.addEventListener('change', () => {
  resetIdleTimer();
  foley.setVenue(selVenue.value);
  if (foley.enabled) {
    foley.triggerFlap({ pitchFactor: 1.02, pan: 0, r: 2, c: 11 }, 1);
  }
});

btnAlign.addEventListener('click', () => {
  resetIdleTimer();
  composerAlign = composerAlign === 'left' ? 'center' : 'left';
  syncAlignUi();
});

function sendCustomMessage() {
  resetIdleTimer();
  stopClockTimer();
  for (const btn of presetGrid.querySelectorAll('button[data-mode]')) {
    btn.classList.remove('active');
  }
  currentMode = 'custom';
  boardSubtitle.textContent = 'Custom Dispatch — Live Mechanical Composition';
  const lines = composerInput.value.split('\n').slice(0, ROWS);
  while (lines.length < ROWS) lines.push('');
  const moved = board.setTarget(lines, { align: composerAlign });
  if (moved > 0) ensureAnimating();
}

btnSend.addEventListener('click', sendCustomMessage);

composerInput.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
    e.preventDefault();
    sendCustomMessage();
  }
});

for (const sw of document.querySelectorAll('.swatch')) {
  sw.addEventListener('click', () => {
    resetIdleTimer();
    const token = sw.dataset.token;
    const start = composerInput.selectionStart ?? composerInput.value.length;
    const end = composerInput.selectionEnd ?? composerInput.value.length;
    const val = composerInput.value;
    composerInput.value = val.slice(0, start) + token + val.slice(end);
    composerInput.selectionStart = composerInput.selectionEnd = start + token.length;
    composerInput.focus();
  });
}

// Click any cell on the canvas to step that single physical drum forward by 1 flap
canvas.addEventListener('click', (e) => {
  resetIdleTimer();
  const rect = canvas.getBoundingClientRect();
  const hit = renderer.hitTest(e.clientX - rect.left, e.clientY - rect.top);
  if (!hit) return;
  board.stepCell(hit.r, hit.c);
  ensureAnimating();
});

// Keyboard shortcuts (ignored when typing inside the composer)
window.addEventListener('keydown', (e) => {
  if (document.activeElement === composerInput || document.activeElement?.tagName === 'SELECT') {
    return;
  }
  if (e.code === 'Space') {
    e.preventDefault();
    btnNext.click();
  } else if (e.key.toLowerCase() === 'm') {
    btnSound.click();
  } else if (e.key >= '1' && e.key <= '5') {
    const modes = ['departures', 'voyager', 'clock', 'haiku', 'mosaic'];
    setMode(modes[Number(e.key) - 1]);
  }
});

// Visibility guard: pause background clock ticks cleanly when tab is hidden
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopClockTimer();
  } else if (currentMode === 'clock' && !isIdlePaused) {
    startClockTimer();
  }
});

// Responsive resize observer
const ro = new ResizeObserver((entries) => {
  for (const entry of entries) {
    renderer.resize(entry.contentRect.width);
    renderer.render();
  }
});
ro.observe(boardStage);

// Initial boot: show classic Milano Centrale board after a brief iconic arrival cascade
renderer.resize(boardStage.clientWidth || 980);
board.snapTo([
  '                      ',
  '                      ',
  '    SOLARI  1966      ',
  '                      ',
  '                      ',
  '                      ',
]);
renderer.render();
updateTelemetry();

setTimeout(() => {
  setMode('departures');
}, 260);
