import assert from 'node:assert/strict';
import {
  DEFAULT_N,
  DEFAULT_NOSE_N,
  NOSE_START,
  PHONEME_PRESETS,
  PHRASE_LIBRARY,
  VocalTractWaveguide,
  computeTractDiameters,
  computeReflectionCoeffs,
  analyzeVocalTract,
  evaluatePhraseFrame,
} from './tract_physics.js';

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`PASS [${passed}]: ${name}`);
}

// 1. Acoustic reflection coefficient physics & power conservation
test('2-way reflection coefficients obey open/closed limits & acoustic power conservation', () => {
  const { A, r } = computeReflectionCoeffs(new Float64Array([1.0, 2.0, 0.5, 0.0]));
  // Expanding tube (A0 < A1) -> negative pressure reflection r0 < 0
  assert(r[0] < 0, `expected r[0] < 0, got ${r[0]}`);
  // Contracting tube (A1 > A2) -> positive pressure reflection r1 > 0
  assert(r[1] > 0, `expected r[1] > 0, got ${r[1]}`);
  // Closed wall (A3 = 0) -> r2 = +1
  assert(Math.abs(r[2] - 1.0) < 1e-9, `expected r[2] == 1, got ${r[2]}`);

  // Exact acoustic power conservation: A_i * r_i^2 + A_{i+1} * (1 + r_i)^2 == A_i
  for (let i = 0; i < 3; i++) {
    const pRefl = A[i] * r[i] * r[i];
    const pTrans = A[i + 1] * (1 + r[i]) * (1 + r[i]);
    assert(Math.abs(pRefl + pTrans - A[i]) < 1e-12, `power conservation failed at ${i}`);
  }
});

// 2. Uniform tube (Schwa /ə/) quarter-wave odd harmonics: 500, 1500, 2500, 3500 Hz
test('Uniform 17.5 cm tube (Schwa) yields exact odd quarter-wave formants (~500, 1500, 2500 Hz)', () => {
  const res = analyzeVocalTract(PHONEME_PRESETS.schwa.state);
  const f1 = res.formants[0]?.freq;
  const f2 = res.formants[1]?.freq;
  const f3 = res.formants[2]?.freq;
  console.log(`    Schwa formants: F1=${f1?.toFixed(1)}, F2=${f2?.toFixed(1)}, F3=${f3?.toFixed(1)} Hz`);
  assert(f1 > 460 && f1 < 540, `Schwa F1 out of range: ${f1}`);
  assert(f2 > 1420 && f2 < 1580, `Schwa F2 out of range: ${f2}`);
  assert(f3 > 2380 && f3 < 2620, `Schwa F3 out of range: ${f3}`);
});

// 3. Cardinal Vowel /i/ ("heed"): low F1 (< 380 Hz) & very high F2 (> 2000 Hz)
test('Cardinal /i/ hits low F1 & high F2 from palatal constriction + wide pharynx', () => {
  const res = analyzeVocalTract(PHONEME_PRESETS.i.state);
  const f1 = res.formants[0]?.freq;
  const f2 = res.formants[1]?.freq;
  console.log(`    /i/ formants:   F1=${f1?.toFixed(1)}, F2=${f2?.toFixed(1)} Hz`);
  assert(f1 > 180 && f1 < 390, `/i/ F1 out of range: ${f1}`);
  assert(f2 > 1950 && f2 < 2650, `/i/ F2 out of range: ${f2}`);
});

// 4. Cardinal Vowel /a/ ("father"): high F1 (> 620 Hz) & low-mid F2 (950-1400 Hz)
test('Cardinal /a/ hits high F1 & mid-low F2 from pharyngeal narrowing + open jaw', () => {
  const res = analyzeVocalTract(PHONEME_PRESETS.a.state);
  const f1 = res.formants[0]?.freq;
  const f2 = res.formants[1]?.freq;
  console.log(`    /a/ formants:   F1=${f1?.toFixed(1)}, F2=${f2?.toFixed(1)} Hz`);
  assert(f1 > 600 && f1 < 880, `/a/ F1 out of range: ${f1}`);
  assert(f2 > 950 && f2 < 1420, `/a/ F2 out of range: ${f2}`);
});

// 5. Cardinal Vowel /u/ ("who"): double-Helmholtz low F1 (< 420 Hz) & low F2 (< 1050 Hz)
test('Cardinal /u/ hits low F1 & low F2 from velar narrowing + lip rounding', () => {
  const res = analyzeVocalTract(PHONEME_PRESETS.u.state);
  const f1 = res.formants[0]?.freq;
  const f2 = res.formants[1]?.freq;
  console.log(`    /u/ formants:   F1=${f1?.toFixed(1)}, F2=${f2?.toFixed(1)} Hz`);
  assert(f1 > 190 && f1 < 430, `/u/ F1 out of range: ${f1}`);
  assert(f2 > 580 && f2 < 1050, `/u/ F2 out of range: ${f2}`);
});

// 6. All 7 vowels occupy distinct ordered regions in (F1, F2) space
test('Vowel quadrilateral geometry preserves F1(/i/) < F1(/e/) < F1(/a/) and F2(/u/) < F2(/a/) < F2(/i/)', () => {
  const ri = analyzeVocalTract(PHONEME_PRESETS.i.state);
  const re = analyzeVocalTract(PHONEME_PRESETS.e.state);
  const ra = analyzeVocalTract(PHONEME_PRESETS.a.state);
  const ro = analyzeVocalTract(PHONEME_PRESETS.o.state);
  const ru = analyzeVocalTract(PHONEME_PRESETS.u.state);
  console.log(`    /e/: F1=${re.formants[0]?.freq.toFixed(0)}, F2=${re.formants[1]?.freq.toFixed(0)} | /o/: F1=${ro.formants[0]?.freq.toFixed(0)}, F2=${ro.formants[1]?.freq.toFixed(0)}`);
  assert(ri.formants[0].freq < re.formants[0].freq, 'F1(i) < F1(e)');
  assert(re.formants[0].freq < ra.formants[0].freq, 'F1(e) < F1(a)');
  assert(ru.formants[1].freq < ra.formants[1].freq, 'F2(u) < F2(a)');
  assert(ra.formants[1].freq < ri.formants[1].freq, 'F2(a) < F2(i)');
});

// 7. 3-way Velopharyngeal Nasal Coupling (/m/ vs /a/)
test('Bilabial nasal /m/ routes 100% of radiated acoustic energy through nostrils when lips seal', () => {
  const rm = analyzeVocalTract(PHONEME_PRESETS.m.state);
  const ra = analyzeVocalTract(PHONEME_PRESETS.a.state);
  console.log(`    /m/ nasalFraction=${rm.nasalFraction.toFixed(3)}, F1=${rm.formants[0]?.freq.toFixed(0)} Hz | /a/ nasalFraction=${ra.nasalFraction.toFixed(3)}`);
  assert(rm.nasalFraction > 0.99, `expected /m/ nasalFraction > 0.99, got ${rm.nasalFraction}`);
  assert(ra.nasalFraction < 0.001, `expected /a/ nasalFraction ~0, got ${ra.nasalFraction}`);
  assert(rm.formants[0].freq < 400, `expected nasal murmur F1 < 400 Hz, got ${rm.formants[0].freq}`);
});

// 8. Tract length scaling law: F_n inversely proportional to L
test('Tract length scaling (14.0 cm soprano vs 21.0 cm bass) shifts formants by exact 1.5x ratio', () => {
  const rShort = analyzeVocalTract({ ...PHONEME_PRESETS.schwa.state, tractLengthCm: 14.0 });
  const rLong = analyzeVocalTract({ ...PHONEME_PRESETS.schwa.state, tractLengthCm: 21.0 });
  const ratio = rShort.formants[0].freq / rLong.formants[0].freq;
  console.log(`    14cm F1=${rShort.formants[0].freq.toFixed(1)} Hz vs 21cm F1=${rLong.formants[0].freq.toFixed(1)} Hz (ratio=${ratio.toFixed(3)})`);
  assert(Math.abs(ratio - 1.5) < 0.03, `expected 1.5x scaling, got ${ratio}`);
});

// 9. Waveguide long-run stability (zero NaN, bounded energy under continuous excitation)
test('Kelly-Lochbaum waveguide stays strictly bounded & NaN-free across 20,000 sub-steps', () => {
  const wg = new VocalTractWaveguide(DEFAULT_N, DEFAULT_NOSE_N, NOSE_START);
  const { diameters, noseDiameters } = computeTractDiameters(PHONEME_PRESETS.n.state);
  wg.setDiameters(diameters, noseDiameters);
  let peak = 0;
  for (let i = 0; i < 20000; i++) {
    const g = Math.sin(i * 0.015) * 0.5;
    const out = wg.stepSubsample(g, 36, (Math.random() - 0.5) * 0.02);
    assert(Number.isFinite(out.total), `non-finite output at step ${i}`);
    peak = Math.max(peak, Math.abs(out.total));
  }
  assert(peak > 0.05 && peak < 25.0, `unexpected waveguide peak amplitude: ${peak}`);
});

// 10. Coarticulation smoothness vs chopped static phoneme jumps
test('Coarticulated phrase trajectory smoothly bridges lip closure /m/ -> /a/ while chopped jumps abruptly', () => {
  const segs = PHRASE_LIBRARY.mama_papa.segments;
  const boundaryT = segs[0].dur; // exact transition from /m/ to /a/
  const beforeC = evaluatePhraseFrame(segs, boundaryT - 0.0005, { mode: 'coarticulated' });
  const afterC = evaluatePhraseFrame(segs, boundaryT + 0.0005, { mode: 'coarticulated' });
  const beforeS = evaluatePhraseFrame(segs, boundaryT - 0.0005, { mode: 'chopped' });
  const afterS = evaluatePhraseFrame(segs, boundaryT + 0.0005, { mode: 'chopped' });

  const jumpCoart = Math.abs(afterC.state.lipDiameter - beforeC.state.lipDiameter);
  const jumpChop = Math.abs(afterS.state.lipDiameter - beforeS.state.lipDiameter);
  console.log(`    1ms lip delta across /m/->/a/: coarticulated=${jumpCoart.toFixed(4)} cm vs chopped=${jumpChop.toFixed(3)} cm`);
  assert(jumpChop > 2.0, `expected large chopped jump, got ${jumpChop}`);
  assert(jumpCoart < 0.08, `expected C2-continuous coarticulated transition, got ${jumpCoart}`);
});

console.log(`\nALL ${passed}/${passed} VOCAL TRACT PHYSICS TESTS PASSED!`);
