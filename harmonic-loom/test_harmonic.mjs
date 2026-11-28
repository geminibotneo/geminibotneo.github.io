import assert from 'node:assert/strict';
import {
  bjorklund,
  arrayLcm,
  computeVoiceStates,
  countCrossings,
  kuramotoOrder,
  scaleFrequency,
  centsBetween,
  PRESETS,
} from './math.js';

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`  PASS  ${name}`);
}

console.log('Running Harmonic Loom mathematical verification suite...');

test('Bjorklund E(3,8) = Cuban Tresillo [1,0,0,1,0,0,1,0]', () => {
  assert.deepEqual(bjorklund(3, 8), [1, 0, 0, 1, 0, 0, 1, 0]);
});

test('Bjorklund E(5,8) = Cuban Cinquillo [1,0,1,1,0,1,1,0]', () => {
  assert.deepEqual(bjorklund(5, 8), [1, 0, 1, 1, 0, 1, 1, 0]);
});

test('Bjorklund E(5,16) = Bossa Nova / necklace has exact 5 pulses & maximal evenness', () => {
  const pat = bjorklund(5, 16);
  assert.equal(pat.length, 16);
  assert.equal(pat.reduce((a, b) => a + b, 0), 5);
  // Inter-onset intervals must only differ by at most 1 (3 and 4)
  const idx = pat.map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
  const iois = idx.map((v, i) => ((idx[(i + 1) % idx.length] - v + 16) % 16));
  assert.equal(Math.max(...iois) - Math.min(...iois) <= 1, true);
});

test('Bjorklund E(7,12) = West African Bell maximal evenness', () => {
  const pat = bjorklund(7, 12);
  assert.equal(pat.length, 12);
  assert.equal(pat.reduce((a, b) => a + b, 0), 7);
  const idx = pat.map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
  const iois = idx.map((v, i) => ((idx[(i + 1) % idx.length] - v + 12) % 12));
  assert.equal(Math.max(...iois) - Math.min(...iois) <= 1, true);
});

test('Bjorklund edge cases k=0, k=n, and cyclic rotation', () => {
  assert.deepEqual(bjorklund(0, 8), [0, 0, 0, 0, 0, 0, 0, 0]);
  assert.deepEqual(bjorklund(5, 5), [1, 1, 1, 1, 1]);
  assert.deepEqual(bjorklund(3, 8, 1), [0, 1, 0, 0, 1, 0, 0, 1]);
});

test('Grand cycle LCM for Prime-Cycle Temple Bells (7,9,11,12,13) = 36,036', () => {
  assert.equal(arrayLcm([7, 9, 11, 12, 13]), 36036);
});

test('Kuramoto m-fold symmetry order parameters R_m hit 1.000000000000 at exact fractions', () => {
  const N = 15;
  const M0 = 15;
  const T = 60;

  const phasesAt = (u) => computeVoiceStates(u, N, M0, T, 'arithmetic').map((s) => s.phase);

  // u = 0 => Unison R_1 = 1
  assert.ok(Math.abs(kuramotoOrder(phasesAt(0), 1) - 1) < 1e-12);

  // u = 1/2 => Dual anti-phase braids: R_2 = 1, R_1 = 1/15 (since N=15 odd)
  assert.ok(Math.abs(kuramotoOrder(phasesAt(0.5), 2) - 1) < 1e-12);
  assert.ok(Math.abs(kuramotoOrder(phasesAt(0.5), 1) - 1 / N) < 1e-12);

  // u = 1/3 => Triple helix: R_3 = 1, R_1 = 0 (since 3 | 15)
  assert.ok(Math.abs(kuramotoOrder(phasesAt(1 / 3), 3) - 1) < 1e-12);
  assert.ok(kuramotoOrder(phasesAt(1 / 3), 1) < 1e-12);

  // u = 1/4 => Quadruple braid: R_4 = 1
  assert.ok(Math.abs(kuramotoOrder(phasesAt(0.25), 4) - 1) < 1e-12);

  // u = 1/5 => 5-strand ribbon: R_5 = 1, R_1 = 0 (since 5 | 15)
  assert.ok(Math.abs(kuramotoOrder(phasesAt(0.2), 5) - 1) < 1e-12);
  assert.ok(kuramotoOrder(phasesAt(0.2), 1) < 1e-12);
});

test('Strike crossing detector counts exact M0 + k triggers over one full cycle (no misses or doubles)', () => {
  const N = 15;
  const M0 = 15;
  const T = 60;
  const steps = 3600; // 60 FPS for 60 seconds
  const totals = new Array(N).fill(0);
  let prev = computeVoiceStates(0, N, M0, T, 'arithmetic');
  for (let s = 1; s <= steps; s++) {
    const u = s / steps;
    const curr = computeVoiceStates(u, N, M0, T, 'arithmetic');
    for (let i = 0; i < N; i++) {
      totals[i] += countCrossings(prev[i].rawTurns, curr[i].rawTurns, 'cycle');
    }
    prev = curr;
  }
  for (let i = 0; i < N; i++) {
    assert.equal(totals[i], M0 + i);
  }
});

test('Physical pendulum lengths decrease monotonically with L_k = g / (2*pi*f_k)^2', () => {
  const states = computeVoiceStates(0, 15, 15, 60, 'arithmetic');
  for (let i = 1; i < states.length; i++) {
    assert.ok(states[i].lengthMeters < states[i - 1].lengthMeters);
    assert.ok(states[i].lengthMeters > 0);
  }
  // f_0 = 15/60 = 0.25 Hz => period 4s => L = g / (pi/2)^2 ~ 3.974 m
  assert.ok(Math.abs(states[0].lengthMeters - 9.80665 / (Math.PI / 2) ** 2) < 1e-12);
});

test('Just Intonation vs 12-TET acoustic interval cents match exact music theory', () => {
  const C3 = 130.81278265;
  // Just Pentatonic index 2 = major third (5/4 vs 2^(4/12)) => -13.686 cents
  const eJust = scaleFrequency(2, 'just_pentatonic', C3, 'just');
  const eTet = scaleFrequency(2, 'just_pentatonic', C3, 'tet12');
  const thirdCents = centsBetween(eJust, eTet);
  assert.ok(Math.abs(thirdCents - (-13.686286)) < 1e-4);

  // Just Pentatonic index 3 = perfect fifth (3/2 vs 2^(7/12)) => +1.955 cents
  const gJust = scaleFrequency(3, 'just_pentatonic', C3, 'just');
  const gTet = scaleFrequency(3, 'just_pentatonic', C3, 'tet12');
  const fifthCents = centsBetween(gJust, gTet);
  assert.ok(Math.abs(fifthCents - 1.955001) < 1e-4);
});

test('All 6 presets validate cleanly with finite positive pitches and valid Euclidean specs', () => {
  assert.equal(PRESETS.length, 6);
  for (const p of PRESETS) {
    assert.ok(p.count >= 4 && p.count <= 24);
    assert.ok(p.cycleSeconds > 0);
    for (let i = 0; i < p.count; i++) {
      const f = scaleFrequency(i, p.scaleId, p.rootHz, p.tuning);
      assert.ok(Number.isFinite(f) && f > 20 && f < 10000);
    }
    for (const r of p.euclideanRings) {
      const pat = bjorklund(r.pulses, r.steps, r.rotation);
      assert.equal(pat.length, r.steps);
    }
  }
});

console.log(`\nAll ${passed} Harmonic Loom mathematical tests passed!`);
