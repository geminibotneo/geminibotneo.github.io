const assert = require('assert');
const RM = require('./rhythm_math.js');

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`  PASS  ${name}`);
}

console.log('Running Groove & Microtiming Atelier math verification suite...');

test('1. Bjorklund Euclidean E(3,8) produces tresillo [3,3,2] and E(5,8) cinquillo', () => {
  const e38 = RM.bjorklund(3, 8);
  assert.strictEqual(e38.length, 8);
  assert.strictEqual(e38.reduce((a, b) => a + b, 0), 3);
  // Compute inter-onset intervals
  const idx = e38.map((v, i) => (v ? i : -1)).filter(i => i >= 0);
  const iois = idx.map((v, i) => (i < idx.length - 1 ? idx[i + 1] - v : 8 - v + idx[0]));
  assert.deepStrictEqual(iois, [3, 3, 2]);
  const e58 = RM.bjorklund(5, 8);
  assert.strictEqual(e58.reduce((a, b) => a + b, 0), 5);
});

test('2. Barycentric simplex round-trip ratiosToPoint <-> pointToRatios', () => {
  const tri = { v0: { x: 200, y: 20 }, v1: { x: 40, y: 300 }, v2: { x: 360, y: 300 } };
  for (const lm of RM.SIMPLEX_LANDMARKS) {
    const pt = RM.ratiosToPoint(lm.ratios, tri);
    const back = RM.pointToRatios(pt.x, pt.y, tri);
    for (let i = 0; i < 3; i++) {
      assert(Math.abs(back[i] - lm.ratios[i]) < 1e-6, `Mismatch on ${lm.id}`);
    }
  }
});

test('3. Jacoby 2024 cultural prior concentration (~60-85% mass in top 33% of simplex)', () => {
  for (const id of Object.keys(RM.CULTURAL_PRIORS)) {
    const stats = RM.computeSimplexConcentration(id, 36);
    assert(stats.topThirdMass > 0.62 && stats.topThirdMass < 0.92,
      `${id} topThirdMass=${stats.topThirdMass.toFixed(3)} out of empirical range`);
    assert(stats.peakToUniform > 4.0, `${id} peakToUniform=${stats.peakToUniform.toFixed(2)} too flat`);
  }
});

test('4. Cultural prior divergence: Mali peaks at 3:3:2 & 7:2:3; Bulgaria peaks at 2:2:3; Botswana has both 3:3:2 & 2:2:1', () => {
  const r332 = RM.normalizeRatios(3, 3, 2);
  const r223 = RM.normalizeRatios(2, 2, 3);
  const r723 = RM.normalizeRatios(7, 2, 3);
  const r221 = RM.normalizeRatios(2, 2, 1);

  assert(RM.evaluateCulturalPrior(r332, 'mali_sagele') > RM.evaluateCulturalPrior(r332, 'western') * 2.2);
  assert(RM.evaluateCulturalPrior(r723, 'mali_sagele') > RM.evaluateCulturalPrior(r723, 'western') * 5.0);
  assert(RM.evaluateCulturalPrior(r223, 'balkan_turkey') > RM.evaluateCulturalPrior(r223, 'western') * 5.0);
  assert(RM.evaluateCulturalPrior(r221, 'botswana_san') > RM.evaluateCulturalPrior(r221, 'mali_sagele') * 2.0);
  assert(RM.evaluateCulturalPrior(r332, 'botswana_san') > RM.evaluateCulturalPrior(r332, 'western') * 1.5);
});

test('5. Iterated reproduction ("Telephone Game") increases prior density over 5 generations', () => {
  const start = RM.normalizeRatios(0.45, 0.34, 0.21); // off-mode irregular rhythm near 3:3:2
  const path = RM.runIteratedTransmission(start, 'mali_sagele', 5, 0.065, 42);
  assert.strictEqual(path.length, 6);
  const d0 = RM.evaluateCulturalPrior(path[0], 'mali_sagele');
  const d5 = RM.evaluateCulturalPrior(path[5], 'mali_sagele');
  assert(d5 > d0 * 1.4, `Expected prior density increase: d0=${d0.toFixed(2)}, d5=${d5.toFixed(2)}`);
  for (const p of path) {
    const sum = p[0] + p[1] + p[2];
    assert(Math.abs(sum - 1) < 1e-6);
  }
});

test('6. Witek 2014 syncopation continuum strictly increases and produces inverted-U groove peak', () => {
  const scores = RM.WITEK_PATTERNS.map(p => RM.computeKitSyncopation(p.kick, p.snare));
  for (let i = 1; i < scores.length; i++) {
    assert(scores[i] > scores[i - 1], `Non-monotonic Witek scores: ${scores.join(', ')}`);
  }
  const low = RM.witekGrooveCurve(scores[0]);
  const mid = RM.witekGrooveCurve(scores[3]);
  const high = RM.witekGrooveCurve(scores[6]);
  assert(mid.move > low.move && mid.move > high.move, 'Move should form inverted-U');
  assert(mid.pleasure > low.pleasure && mid.pleasure > high.pleasure, 'Pleasure should form inverted-U');
  // Empirical asymmetry: low syncopation beats high syncopation for desire to move
  assert(low.move > high.move, `Expected low.move (${low.move}) > high.move (${high.move})`);
});

test('7. Senn 2016 High Groove Zone plateau (0%-100%) and irritation cliff (>100%)', () => {
  const q0 = RM.sennHighGrooveZone(0);
  const q80 = RM.sennHighGrooveZone(80);
  const q100 = RM.sennHighGrooveZone(100);
  const q180 = RM.sennHighGrooveZone(180);
  assert(Math.abs(q0.groove - q100.groove) < 0.05, '0% and 100% should share high groove plateau');
  assert(q80.groove >= q0.groove, 'Slight peak inside high groove zone');
  assert(q180.groove < q100.groove * 0.55, 'Groove should drop sharply past 100%');
  assert(q180.irritation > q100.irritation * 3.0, 'Irritation should spike past 100%');
  assert(q100.headMotion > q0.headMotion, 'Head motion rises with microtiming (Kilchenmann & Senn dissociation)');
});

test('8. Samba -18ms, Dilla simultaneous straight/swung, and Malian 41:31:28 & 59:41 microtiming math', () => {
  const samba = RM.buildMicrotimingEvents('samba', 100, 100);
  const tambSub2 = samba.events.find(e => e.voice === 'tamborim' && e.step % 4 === 2);
  assert(tambSub2 && Math.abs(tambSub2.offsetMs - (-18)) < 0.1, `Expected -18ms on 3rd 16th, got ${tambSub2 && tambSub2.offsetMs}`);

  const dilla = RM.buildMicrotimingEvents('dilla', 90, 100, { kickDragMs: 24, snareDragMs: 18, hatSwingMs: 0 });
  const hatOff = dilla.events.find(e => e.voice === 'hat' && e.step === 2);
  const snare4 = dilla.events.find(e => e.voice === 'snare' && e.step === 4);
  assert.strictEqual(hatOff.offsetMs, 0);
  assert.strictEqual(snare4.offsetMs, 18);

  // Malian 41:31:28 at 120 BPM (IBI = 500ms): 2nd sub shifts by (0.408 - 1/3)*500 = +37.33ms
  const malT = RM.buildMicrotimingEvents('malian', 120, 100, { malianMode: 'ternary' });
  const sub1 = malT.events.find(e => e.step === 1);
  assert(Math.abs(sub1.offsetMs - (0.408 - 1 / 3) * 500) < 0.1);

  // Malian 59:41 at 120 BPM (IBI = 500ms): 2nd sub shifts by (0.586 - 0.5)*500 = +43.0ms
  const malB = RM.buildMicrotimingEvents('malian', 120, 100, { malianMode: 'binary' });
  const bin1 = malB.events.find(e => e.step === 1);
  assert(Math.abs(bin1.offsetMs - 43.0) < 0.1);
});

test('9. Bachata Direito/Majao/Mambo density progression & 32-step alignment', () => {
  const ids = ['derecho', 'majao', 'mambo'];
  const counts = ids.map(id => {
    const sec = RM.BACHATA_SECTIONS[id];
    assert.strictEqual(sec.bongo.length, 32);
    assert.strictEqual(sec.guira.length, 32);
    assert.strictEqual(sec.bass.length, 32);
    assert.strictEqual(sec.segunda.length, 32);
    assert.strictEqual(sec.requinto.length, 32);
    // Count total percussion & lead hits
    const bHits = sec.bongo.filter(x => x !== '.').length;
    const gHits = sec.guira.filter(x => x !== '.').length;
    const rHits = sec.requinto.filter(x => x > 0).length;
    return bHits + gHits + rHits;
  });
  assert(counts[0] < counts[1] && counts[1] < counts[2],
    `Expected Derecho < Majao < Mambo density, got ${counts.join(', ')}`);
  // Beat 4 hembra pull in traditional vs positive pocket delay in Influence
  assert(RM.bachataStepOffsetMs(12, 'bongo', 0) < 0);
  assert(RM.bachataStepOffsetMs(12, 'bongo', 1) > 10);
});

console.log(`\nALL ${passed}/${passed} TESTS PASSED!`);
