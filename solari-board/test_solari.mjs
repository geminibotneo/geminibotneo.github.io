import assert from 'node:assert/strict';
import {
  ROWS,
  COLS,
  FLAP_RING,
  RING_LEN,
  COLOR_FLAPS,
  normalizeChar,
  indexOfChar,
  forwardSteps,
  evaluateFlapKinematics,
  formatLinesToGrid,
  computeCascadeDelay,
  SolariBoard,
  DEPARTURE_BOARDS,
  VOYAGER_BOARDS,
  HAIKU_BOARDS,
  MOSAIC_BOARDS,
  buildWorldClockBoard,
} from './drum.js';

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`✓ ${name}`);
}

test('FLAP_RING has unique characters and includes all color flaps', () => {
  const unique = new Set(FLAP_RING);
  assert.equal(unique.size, RING_LEN);
  assert.equal(FLAP_RING[0], ' ');
  for (const token of Object.keys(COLOR_FLAPS)) {
    assert.ok(unique.has(token), `Missing color flap ${token}`);
  }
});

test('normalizeChar handles lowercase, diacritics, punctuation, and fallback', () => {
  assert.equal(normalizeChar('a'), 'A');
  assert.equal(normalizeChar('é'), 'E');
  assert.equal(normalizeChar('Ü'), 'U');
  assert.equal(normalizeChar('—'), '-');
  assert.equal(normalizeChar(','), '.');
  assert.equal(normalizeChar('■'), '■');
  assert.equal(normalizeChar('🚀'), ' ');
});

test('forwardSteps computes exact single-direction modular drum distance', () => {
  const idxA = indexOfChar('A');
  const idxZ = indexOfChar('Z');
  assert.equal(forwardSteps(idxA, idxA), 0);
  assert.equal(forwardSteps(idxA, idxZ), 25);
  assert.equal(forwardSteps(idxZ, idxA), RING_LEN - 25);
  assert.equal(forwardSteps(idxA, idxZ) + forwardSteps(idxZ, idxA), RING_LEN);
});

test('evaluateFlapKinematics is smooth, monotonic, and continuous across 90°', () => {
  let prevAngle = -1;
  for (let i = 0; i <= 100; i++) {
    const p = i / 100;
    const k = evaluateFlapKinematics(p);
    assert.ok(k.angleDeg >= prevAngle - 1e-12, `Non-monotonic at p=${p}`);
    prevAngle = k.angleDeg;
    assert.ok(k.scaleY > 0 && k.scaleY <= 1.0001);
    assert.ok(k.shade >= 0 && k.shade <= 1);
    assert.ok(k.gloss >= 0 && k.gloss <= 1);
  }
  const start = evaluateFlapKinematics(0);
  const end = evaluateFlapKinematics(1);
  assert.equal(start.half, 'top');
  assert.equal(start.angleDeg, 0);
  assert.equal(end.half, 'bottom');
  assert.equal(end.angleDeg, 180);
});

test('formatLinesToGrid supports left, center, and right alignment cleanly', () => {
  const left = formatLinesToGrid(['HI'], 1, 6, 'left');
  assert.deepEqual(
    Array.from(left).map((i) => FLAP_RING[i]).join(''),
    'HI    '
  );
  const center = formatLinesToGrid(['HI'], 1, 6, 'center');
  assert.deepEqual(
    Array.from(center).map((i) => FLAP_RING[i]).join(''),
    '  HI  '
  );
  const right = formatLinesToGrid(['HI'], 1, 6, 'right');
  assert.deepEqual(
    Array.from(right).map((i) => FLAP_RING[i]).join(''),
    '    HI'
  );
});

test('SolariBoard settles cleanly to exact target with exact total flap count', () => {
  const board = new SolariBoard(2, 5, 42);
  board.snapTo(['AAAAA', 'BBBBB']);
  assert.equal(board.isSettled(), true);

  const expectedFlips =
    forwardSteps(indexOfChar('A'), indexOfChar('C')) * 5 +
    forwardSteps(indexOfChar('B'), indexOfChar('A')) * 5;

  const moving = board.setTarget(['CCCCC', 'AAAAA'], { pattern: 'wave' });
  assert.equal(moving, 10);

  let callbacks = 0;
  let steps = 0;
  while (!board.isSettled() && steps < 5000) {
    board.step(0.016, () => callbacks++);
    steps++;
  }
  assert.equal(board.isSettled(), true);
  assert.equal(callbacks, expectedFlips);
  assert.equal(board.totalFlips, expectedFlips);
  assert.deepEqual(board.readLines(), ['CCCCC', 'AAAAA']);
});

test('SolariBoard does zero work on unchanged cells and supports single-cell click step', () => {
  const board = new SolariBoard(2, 4, 7);
  board.snapTo(['TEST', '1966']);
  const moving = board.setTarget(['TEST', '1966']);
  assert.equal(moving, 0);
  assert.equal(board.isSettled(), true);

  board.stepCell(0, 0);
  assert.equal(board.isSettled(), false);
  for (let i = 0; i < 30; i++) board.step(0.016);
  assert.equal(board.isSettled(), true);
  assert.equal(board.readLines()[0], 'UEST');
});

test('Cascade patterns produce non-negative ordered delays', () => {
  for (const pattern of ['wave', 'rows', 'center', 'sync']) {
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const d = computeCascadeDelay(r, c, pattern, ROWS, COLS, 0.5);
        assert.ok(Number.isFinite(d) && d >= 0);
      }
    }
  }
  // Wave moves strictly left-to-right on same row (at fixed jitter=0.5)
  assert.ok(
    computeCascadeDelay(0, 0, 'wave', ROWS, COLS, 0.5) <
    computeCascadeDelay(0, 10, 'wave', ROWS, COLS, 0.5)
  );
});

test('Curated presets and World Clock fit cleanly inside 6x22 dimensions', () => {
  for (const deck of [DEPARTURE_BOARDS, VOYAGER_BOARDS, HAIKU_BOARDS, MOSAIC_BOARDS]) {
    for (const item of deck) {
      assert.equal(item.lines.length, ROWS);
      for (const line of item.lines) {
        assert.ok(line.length <= COLS, `Line exceeds ${COLS} cols: "${line}" (${line.length})`);
      }
      const grid = formatLinesToGrid(item.lines, ROWS, COLS, item.align ?? 'left');
      assert.equal(grid.length, ROWS * COLS);
    }
  }
  const clock = buildWorldClockBoard(new Date('2026-11-26T10:45:30Z'));
  assert.equal(clock.lines.length, ROWS);
  for (const line of clock.lines) {
    assert.ok(line.length <= COLS, `Clock line exceeds ${COLS} cols: "${line}"`);
  }
  assert.ok(clock.lines[1].includes('10:45:30'));
  assert.ok(clock.lines[0].includes('THU 26 NOV'));
});

console.log(`\nAll ${passed}/${passed} Solari 1966 drum tests passed.`);
