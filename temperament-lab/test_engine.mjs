import assert from 'node:assert/strict';
import {
  PYTHAGOREAN_COMMA_CENTS,
  SYNTONIC_COMMA_CENTS,
  SCHISMA_CENTS,
  GREAT_DIESIS_CENTS,
  MERCATOR_COMMA_CENTS,
  JUST_FIFTH_CENTS,
  JUST_MAJOR_THIRD_CENTS,
  TEMPERAMENTS,
  getTemperament,
  midiToHz,
  analyzeTemperament,
  computePairBeating,
  computePlompLeveltRoughness,
  computeCommaPumpStep,
  EDO_CONVERGENTS,
} from './engine.mjs';

function approx(actual, expected, tol = 1e-4, msg = '') {
  assert.ok(
    Math.abs(actual - expected) <= tol,
    `${msg} expected ${expected}, got ${actual} (diff ${Math.abs(actual - expected)})`
  );
}

// 1. Exact fundamental comma identities
approx(PYTHAGOREAN_COMMA_CENTS, 23.460010, 1e-5, 'Pythagorean comma');
approx(SYNTONIC_COMMA_CENTS, 21.506290, 1e-5, 'Syntonic comma');
approx(SCHISMA_CENTS, 1.953721, 1e-5, 'Schisma');
approx(GREAT_DIESIS_CENTS, 41.058858, 1e-5, 'Great diesis');
approx(MERCATOR_COMMA_CENTS, 3.615046, 1e-5, 'Mercator/Jing Fang comma');
console.log('✓ Test 1: Fundamental comma constants verified to 1e-5 cents');

// 2. Circle-of-fifths closure across ALL circulating 12-note temperaments
const circulatingIds = ['12tet', 'pythagorean', 'meantone', 'werckmeister3', 'kirnberger3', 'vallotti', 'lehman'];
for (const id of circulatingIds) {
  const analysis = analyzeTemperament(id);
  approx(analysis.fifthErrorSumCents, -PYTHAGOREAN_COMMA_CENTS, 1e-6, `${id} fifth closure`);
}
console.log('✓ Test 2: Circle-of-fifths closure == -Pythagorean comma for all 7 circulating temperaments');

// 3. Quarter-Comma Meantone: 8 pure 5:4 major thirds + howling +35.68c G#-Eb wolf
const mt = analyzeTemperament('meantone');
assert.equal(mt.pureThirdCount, 8, 'Meantone must have exactly 8 pure 5:4 major thirds');
const mtWolf = mt.fifths.find((f) => f.label === 'G#–Eb');
approx(mtWolf.sizeCents, 737.6374, 1e-3, 'Meantone G#-Eb wolf fifth');
approx(mtWolf.errorCents, 35.6824, 1e-3, 'Meantone wolf error');
console.log('✓ Test 3: Quarter-Comma Meantone (8 pure 5:4 thirds, +35.68¢ G#-Eb wolf)');

// 4. Pythagorean: 11 pure fifths, 1 cramped -23.46c wolf, +21.51c major thirds
const pyth = analyzeTemperament('pythagorean');
assert.equal(pyth.pureFifthCount, 11, 'Pythagorean has 11 pure fifths');
const pythWolf = pyth.fifths.find((f) => f.label === 'G#–Eb');
approx(pythWolf.sizeCents, 678.4950, 1e-3, 'Pythagorean wolf size');
const pythCE = pyth.majorThirds.find((m) => m.rootName === 'C');
approx(pythCE.errorCents, SYNTONIC_COMMA_CENTS, 1e-4, 'Pythagorean M3 error == Syntonic comma');
console.log('✓ Test 4: Pythagorean tuning (11 pure fifths, 678.50¢ wolf, +21.51¢ M3)');

// 5. Kirnberger III: pure C-E major third + F#-C# schisma fifth
const kirn = analyzeTemperament('kirnberger3');
const kirnCE = kirn.majorThirds.find((m) => m.rootName === 'C');
approx(kirnCE.errorCents, 0, 1e-6, 'Kirnberger III C-E must be exact 5:4');
const kirnSchisma = kirn.fifths.find((f) => f.label === 'F#–C#');
approx(kirnSchisma.errorCents, -SCHISMA_CENTS, 1e-5, 'Kirnberger III F#-C# must be -1 Schisma');
assert.equal(kirn.pureFifthCount, 7, 'Kirnberger III has 7 pure fifths');
console.log('✓ Test 5: Kirnberger III (pure C–E 5:4 third, F#–C# schisma, 7 pure fifths)');

// 6. Bach-Lehman 1722 published cent table verification
const lehman = getTemperament('lehman');
const expectedLehman = [0.0, 98.0, 196.1, 298.0, 392.2, 502.0, 596.1, 698.0, 798.0, 894.1, 998.0, 1094.1];
for (let i = 0; i < 12; i++) {
  approx(lehman.cents[i], expectedLehman[i], 0.06, `Bach-Lehman pitch class ${i}`);
}
const lehmanAnalysis = analyzeTemperament('lehman');
assert.equal(lehmanAnalysis.pureFifthCount, 3, 'Bach-Lehman has 3 pure fifths (E-B, B-F#, F#-C#)');
console.log('✓ Test 6: Bach–Lehman 1722 matches published 12-note cent table');

// 7. 5-Limit Just Intonation D-A Syntonic Trap & Comma Pump drift
const ji = analyzeTemperament('just5');
const jiDA = ji.fifths.find((f) => f.label === 'D–A');
approx(jiDA.errorCents, -SYNTONIC_COMMA_CENTS, 1e-5, 'JI D-A fifth must be flat by 1 syntonic comma (40/27)');
const pump0 = computeCommaPumpStep(0, 0);
const pump1 = computeCommaPumpStep(1, 0);
approx(1200 * Math.log2(pump1.freqsHz[0] / pump0.freqsHz[0]), -SYNTONIC_COMMA_CENTS, 1e-6, 'Comma pump drops 80/81 per cycle');
console.log('✓ Test 7: 5-Limit JI exposes D–A 40:27 trap & Comma Pump drops −21.506¢/cycle');

// 8. 53-TET (Jing Fang ~45 BCE) & 31-TET (Huygens) convergents
const c53 = EDO_CONVERGENTS.find((c) => c.n === 53);
approx(c53.fifthErr, -0.0682, 1e-3, '53-EDO fifth error');
approx(c53.thirdErr, -1.4081, 1e-3, '53-EDO major third error');
const c31 = EDO_CONVERGENTS.find((c) => c.n === 31);
approx(c31.thirdErr, 0.7831, 1e-3, '31-EDO major third error');
console.log('✓ Test 8: 53-TET (−0.068¢ fifth, −1.408¢ M3) & 31-TET (+0.783¢ M3) verified');

// 9. Acoustic beating & Plomp-Levelt sensory roughness physics
const beat12 = computePairBeating(midiToHz(60, '12tet'), midiToHz(64, '12tet'));
const beatMT = computePairBeating(midiToHz(60, 'meantone'), midiToHz(64, 'meantone'));
approx(beatMT.beatHz, 0, 1e-9, 'Meantone C4-E4 must have 0.00 Hz beating');
assert.ok(beat12.beatHz > 10.0 && beat12.beatHz < 10.8, `12-TET C4-E4 should beat ~10.38 Hz, got ${beat12.beatHz}`);

const roughC_JI = computePlompLeveltRoughness([midiToHz(60, 'just5'), midiToHz(64, 'just5'), midiToHz(67, 'just5')]);
const roughC_12 = computePlompLeveltRoughness([midiToHz(60, '12tet'), midiToHz(64, '12tet'), midiToHz(67, '12tet')]);
const roughAb_12 = computePlompLeveltRoughness([midiToHz(68, '12tet'), midiToHz(72, '12tet'), midiToHz(75, '12tet')]);
const roughWolf_MT = computePlompLeveltRoughness([midiToHz(68, 'meantone'), midiToHz(72, 'meantone'), midiToHz(75, 'meantone')]);
assert.ok(roughC_JI < roughC_12, `JI C-major roughness (${roughC_JI}) should be < 12-TET (${roughC_12})`);
assert.ok(roughWolf_MT > roughAb_12 * 1.15, `Meantone Ab wolf roughness (${roughWolf_MT}) must far exceed 12-TET Ab (${roughAb_12})`);
// Also check Great Diesis on G#-C in Meantone
const mtGsharp = mt.majorThirds.find((m) => m.rootName === 'G#');
approx(mtGsharp.errorCents, GREAT_DIESIS_CENTS, 1e-3, 'Meantone G#-C third error == Great Diesis (+41.06c)');
console.log(`✓ Test 9: Beating (0.00 Hz vs ${beat12.beatHz.toFixed(2)} Hz) & Plomp–Levelt roughness (C: JI ${roughC_JI.toFixed(3)} < 12-TET ${roughC_12.toFixed(3)}; Ab: 12-TET ${roughAb_12.toFixed(3)} < Meantone Wolf ${roughWolf_MT.toFixed(3)})`);

console.log('\nALL 9 TEMPERAMENT ENGINE TESTS PASSED ✓');
