import assert from 'node:assert/strict';
import {
  composeHangul,
  CREE_SERIES,
  evalMarshalleseWaveField,
  encodeKhipuNumber,
  decodeKhipuRegisters,
  KHIPU_RECEIPTS,
  ANTIKYTHERA_PRIME_IDENTITY,
  evalAntikytheraAnomaly,
  computePinSlotRmsDeg,
  PC_CENTS,
  SC_CENTS,
  JING_FANG_COMMA_CENTS,
  ESSAY_TUNINGS,
  majorThirdBeatHz,
  fifthBeatHz,
} from './math_core.mjs';

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`✓ ${name}`);
}

test('Hangul Unicode composer matches exact Korean syllables (한글 = ㅎ+ㅏ+ㄴ, ㄱ+ㅡ+ㄹ)', () => {
  assert.equal(composeHangul(18, 0, 4), '한');
  assert.equal(composeHangul(0, 18, 8), '글');
  assert.equal(composeHangul(0, 0, 0), '가');
});

test('Cree dihedral series covers 4 distinct vowel orientations per consonant', () => {
  assert.equal(CREE_SERIES.length, 4);
  for (const s of CREE_SERIES) {
    assert.equal(s.forms.length, 4);
    assert.deepEqual(s.forms.map((f) => f.angle), [0, 90, 180, 270]);
  }
});

test('Marshallese wave field distinguishes island interior, leeward refraction, and upstream echo', () => {
  const rad = Math.PI; // easterly swell flowing right-to-left (ux = -1)
  const center = evalMarshalleseWaveField(200, 150, 200, 150, 34, rad, 0);
  assert.equal(center.zone, 'land');
  // Windward side (x > ix since swell travels right -> left) has upstream echo
  const windward = evalMarshalleseWaveField(265, 150, 200, 150, 34, rad, 0);
  assert.ok(windward.upstreamAmp > 0.08, `Expected upstream echo > 0.08, got ${windward.upstreamAmp}`);
  // Leeward shadow (x < ix) has crossing refracted waves
  const leeward = evalMarshalleseWaveField(120, 150, 200, 150, 34, rad, 0);
  assert.ok(leeward.crossAmp > 0.25, `Expected leeward crossAmp > 0.25, got ${leeward.crossAmp}`);
});

test('Andean khipu decimal encoder round-trips and encodes 0/1/2..9 unit knot types accurately', () => {
  for (const n of [0, 1, 7, 10, 59, 530, 1213, 9999]) {
    const enc = encodeKhipuNumber(n);
    assert.equal(decodeKhipuRegisters(enc), n);
  }
  assert.equal(encodeKhipuNumber(10).unitType, 'none');
  assert.equal(encodeKhipuNumber(11).unitType, 'E');
  assert.equal(encodeKhipuNumber(1213).unitType, 'L');
});

test('Primary-source khipu receipts hold identically (Puruchuco Section 2 transfer & Paracas UR118 top-cord sums)', () => {
  const sec2 = KHIPU_RECEIPTS.puruchuco.sections[1];
  const sum68 = sec2.ur068.reduce((a, b) => a + b, 0);
  const sum64 = sec2.ur064.reduce((a, b) => a + b, 0);
  assert.equal(sum68, sum64);
  assert.equal(sec2.ur068[1] + sec2.ur068[2], 69);
  assert.equal(sec2.ur064[1] + sec2.ur064[2], 69);

  for (const cl of KHIPU_RECEIPTS.paracas.clusters) {
    assert.equal(cl.pendants.reduce((a, b) => a + b, 0), cl.topCord);
  }
});

test('Antikythera prime-53 Diophantine identity & pin-and-slot Kepler RMS accuracy (< 0.15°)', () => {
  assert.equal(ANTIKYTHERA_PRIME_IDENTITY.lhs, 477);
  assert.equal(ANTIKYTHERA_PRIME_IDENTITY.rhs, 477);
  const rms = computePinSlotRmsDeg(0.1098, 0.0549);
  assert.ok(rms < 0.15, `Expected RMS < 0.15 deg, got ${rms}`);
  const atApogee = evalAntikytheraAnomaly(Math.PI, 0.1098, 0.0549);
  assert.ok(Math.abs(atApogee.pinDeg) < 1e-9 && Math.abs(atApogee.keplerDeg) < 1e-9);
});

test('Musical commas & Jing Fang 53-TET precision receipts match exact arithmetic', () => {
  assert.ok(Math.abs(PC_CENTS - 23.46001) < 1e-3);
  assert.ok(Math.abs(SC_CENTS - 21.50629) < 1e-3);
  assert.ok(Math.abs(JING_FANG_COMMA_CENTS - 3.61505) < 1e-3);
  // 53-TET fifth (31/53) error = -0.068¢; M3 (17/53) error = -1.408¢
  const p5Err = ESSAY_TUNINGS.edo53.cents[7] - 1200 * Math.log2(1.5);
  const m3Err = ESSAY_TUNINGS.edo53.cents[4] - 1200 * Math.log2(1.25);
  assert.ok(Math.abs(p5Err - (-0.0682)) < 0.01);
  assert.ok(Math.abs(m3Err - (-1.408)) < 0.01);
});

test('Overtone beat rates match acoustic theory (0 Hz in Meantone C-E, ~10.4 Hz in 12-TET, >24 Hz Wolf)', () => {
  assert.ok(majorThirdBeatHz('just5', 60, 64) < 0.01);
  assert.ok(majorThirdBeatHz('meantone', 60, 64) < 0.01);
  const tetBeat = majorThirdBeatHz('tet12', 60, 64);
  assert.ok(tetBeat > 10.0 && tetBeat < 10.8, `Expected ~10.38 Hz, got ${tetBeat}`);
  const wolfBeat = fifthBeatHz('meantone', 68, 75);
  assert.ok(wolfBeat > 24.0 && wolfBeat < 28.0, `Expected ~26 Hz wolf, got ${wolfBeat}`);
});

console.log(`\nAll ${passed}/${passed} Beyond-the-Straight-Line mathematical & primary-source receipt tests passed!`);
