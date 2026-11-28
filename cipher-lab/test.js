'use strict';

const assert = require('assert');
const C = require('./engine.js');

const tests = [];
function test(name, fn) {
  tests.push({ name, fn });
}

test('1. Enigma I-II-III Double-Stepping (ADU -> ADV -> AEW -> BFX -> BFY)', () => {
  const m = new C.EnigmaMachine({ rotors: ['I', 'II', 'III'], reflector: 'B', rings: 'AAA', pos: 'ADU' });
  const seq = [m.getPosString()];
  const doubleFlags = [];
  for (let i = 0; i < 4; i++) {
    const info = m.step();
    seq.push(info.after);
    doubleFlags.push(info.doubleStepped);
  }
  assert.deepStrictEqual(seq, ['ADU', 'ADV', 'AEW', 'BFX', 'BFY']);
  assert.deepStrictEqual(doubleFlags, [false, false, true, false]);
});

test('2. Historical Operation Barbarossa (July 7, 1941) Exact 135-Char Decryption', () => {
  const ct =
    'SFBWDNJUSEGQOBHKRTAREEZMWKPPRBXOHDROEQGBBGTQVPGVKBVVGBIMHUSZYDAJQIROAXSSSNREHYGGRPISEZBOVMQIEMMZCYSGQDGRERVBILEKXYQIRGIRQNRDNVRXCYYTNJR';
  const expectedPt =
    'DREIGEHTLANGSAMABERSIQERVORWAERTSXEINSSIEBENNULLSEQSXUHRXROEMXEINSXINFRGTXDREIXAUFFLIEGERSTRASZEMITANFANGXEINSSEQSXKMXKMXOSTWXKAMENECXK';
  const m = new C.EnigmaMachine({
    rotors: ['II', 'IV', 'V'],
    reflector: 'B',
    rings: 'BUL',
    pos: 'LSD',
    plugboard: 'AV BS CG DL FU HZ IN KM OW RX',
  });
  const dec = m.process(ct);
  assert.strictEqual(dec, expectedPt);
});

test('3. Historical 1930 Enigma Manual (UKW-A) Exact Round-Trip & Ciphertext Prefix', () => {
  const pt = 'FEINDLIQEINFANTERIEKOLONNEBEOBAQTETXANFANGSUEDAUSGANGBACRWALDEXENDEDREIKMOS';
  const encM = new C.EnigmaMachine({
    rotors: ['II', 'I', 'III'],
    reflector: 'A',
    rings: 'XMV',
    pos: 'ABL',
    plugboard: 'AM FI NV PS TU WZ',
  });
  const ct = encM.process(pt);
  assert.ok(ct.startsWith('GCDSEAHUGWTQGRKVLFGXUCALXVYMIGMMNMFDXTGN'), 'Unexpected 1930 manual ciphertext: ' + ct);
  const decM = new C.EnigmaMachine({
    rotors: ['II', 'I', 'III'],
    reflector: 'A',
    rings: 'XMV',
    pos: 'ABL',
    plugboard: 'AM FI NV PS TU WZ',
  });
  assert.strictEqual(decM.process(ct), pt);
});

test('4. Fatal Reflector Involution & Zero Self-Encryption across 500 Steps', () => {
  const m = new C.EnigmaMachine({
    rotors: ['III', 'V', 'I'],
    reflector: 'C',
    rings: 'KLP',
    pos: 'QWE',
    plugboard: 'AB CD EF GH IJ KL MN OP QR ST',
  });
  for (let step = 0; step < 500; step++) {
    m.step();
    const p = m.permutationAtCurrent();
    for (let x = 0; x < 26; x++) {
      assert.notStrictEqual(p[x], x, 'Self-encryption impossible on Enigma!');
      assert.strictEqual(p[p[x]], x, 'Must be strict involution E(E(x)) = x');
    }
  }
});

test('5. Rejewski 1932 Theorem (Paired Twin Cycles) & 10-Pair Plugboard Conjugation Invariance', () => {
  const noPlug = C.computeRejewskiCharacteristics({
    rotors: ['I', 'II', 'III'],
    reflector: 'B',
    rings: 'AAA',
    pos: 'AAA',
    plugboard: '',
  });
  const tenPlug = C.computeRejewskiCharacteristics({
    rotors: ['I', 'II', 'III'],
    reflector: 'B',
    rings: 'AAA',
    pos: 'AAA',
    plugboard: 'AV BS CG DL FU HZ IN KM OW RX',
  });
  assert.strictEqual(noPlug.fullSignature, '9,9,4,4|6,6,5,5,2,2|6,6,4,4,3,3');
  assert.strictEqual(noPlug.fullSignature, tenPlug.fullSignature);
  for (const ch of tenPlug.characteristics) {
    assert.strictEqual(ch.pairedValid, true, 'All characteristic cycles must occur in equal-length pairs');
  }
});

test('6. Rejewski Cyclometer 17,576-Position Scan Recovers AAA Uniquely (1/17,576) Despite 10 Plugs', () => {
  const tenPlug = C.computeRejewskiCharacteristics({
    rotors: ['I', 'II', 'III'],
    reflector: 'B',
    rings: 'AAA',
    pos: 'AAA',
    plugboard: 'ZQ WX EC RV TB YN UM IK OL PA',
  });
  const scan = C.scanCyclometerCatalog(['I', 'II', 'III'], 'B', tenPlug.fullSignature);
  assert.strictEqual(scan.scanned, 17576);
  assert.deepStrictEqual(scan.matches, ['AAA']);
  assert.ok(scan.elapsedMs < 1500, 'Cyclometer scan too slow: ' + scan.elapsedMs + 'ms');
});

test('7. Chaocipher (Byrne 1918 / Moshe Rubin 2010) Canonical Test Vector & Decrypt Round-Trip', () => {
  const pt = 'WELLDONEISBETTERTHANWELLSAID';
  const expectedCt = 'OAHQHCNYNXTSZJRRHJBYHQKSOUJY';
  const enc = C.chaocipherProcess(pt, C.CHAOCIPHER_DEFAULT_LEFT, C.CHAOCIPHER_DEFAULT_RIGHT, false);
  assert.strictEqual(enc.output, expectedCt);
  const dec = C.chaocipherProcess(enc.output, C.CHAOCIPHER_DEFAULT_LEFT, C.CHAOCIPHER_DEFAULT_RIGHT, true);
  assert.strictEqual(dec.output, pt);
});

test('8. 1918 Radio Glitch Duel: Enigma Localizes 1 Error vs Chaocipher Autokey Avalanche', () => {
  const msg = 'THEQUICKBROWNFOXJUMPSOVERTHELAZYDOGWITHEARLYMORNINGRADIOSIGNALS';
  const duel = C.runRadioGlitchDuel(msg, 5);
  assert.strictEqual(duel.enigma.errorCount, 1);
  assert.strictEqual(duel.enigma.selfEncCount, 0);
  assert.ok(duel.chaocipher.errorCount > msg.length * 0.75, 'Chaocipher should suffer massive autokey avalanche');
});

let passed = 0;
for (const t of tests) {
  try {
    t.fn();
    console.log('PASS:', t.name);
    passed++;
  } catch (err) {
    console.error('FAIL:', t.name, err.message);
    process.exitCode = 1;
  }
}
console.log(`\n${passed}/${tests.length} cipher engine tests passed.`);
