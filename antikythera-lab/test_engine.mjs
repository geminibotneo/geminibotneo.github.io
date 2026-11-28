import assert from 'node:assert/strict';
import {
  GEARS,
  OMEGA,
  TROPICAL_YEAR_DAYS,
  SAROS_GLYPHS,
  METONIC_MONTHS,
  pinAndSlot,
  keplerAnomaly,
  comparePinSlotVsKepler,
  computeState,
  jumpToEclipse,
} from './engine.mjs';

const tests = [];
function test(name, fn) { tests.push({ name, fn }); }

test('1. Surviving Moon train produces exact 254/19 sidereal months/yr (27.321 d)', () => {
  const byId = Object.fromEntries(GEARS.map(g => [g.id, g.teeth]));
  const ratio = (byId.b2 / byId.c1) * (byId.c2 / byId.d1) * (byId.d2 / byId.e2)
              * (byId.e5 / byId.k1) * (byId.k2 / byId.e6) * (byId.e1 / byId.b3);
  assert.ok(Math.abs(ratio - 254 / 19) < 1e-12, `Expected 254/19, got ${ratio}`);
  const sidDays = TROPICAL_YEAR_DAYS / ratio;
  assert.ok(Math.abs(sidDays - 27.321661) < 0.001, `Sidereal month off: ${sidDays}`);
});

test('2. Diophantine prime-53 identity: 254*223 - 235*239 = 9*53 gives exact 239/223 anomalistic ratio', () => {
  const byId = Object.fromEntries(GEARS.map(g => [g.id, g.teeth]));
  const wE3 = (byId.b2 / byId.l1) * (byId.l2 / byId.m1) * (byId.m3 / byId.e3);
  assert.ok(Math.abs(wE3 - 477 / 4237) < 1e-12);
  const wAnom = (254 / 19) - wE3;
  const wSyn = 235 / 19;
  assert.ok(Math.abs(wAnom / wSyn - 239 / 223) < 1e-12, `Anom/Syn ratio ${wAnom / wSyn} != 239/223`);
  const precessYears = 1 / wE3;
  assert.ok(Math.abs(precessYears - 8.8826) < 0.001);
});

test('3. Metonic (235 mo / 5 turns), Games (4 yr CCW), Callippic (76 yr) exact ratios', () => {
  const byId = Object.fromEntries(GEARS.map(g => [g.id, g.teeth]));
  const wMet = (byId.b2 / byId.l1) * (byId.l2 / byId.m1) * (byId.m2 / byId.n1);
  assert.ok(Math.abs(wMet - 5 / 19) < 1e-12);
  assert.equal(METONIC_MONTHS.length, 235);

  const wGames = wMet * (byId.n2 / byId.o1);
  assert.ok(Math.abs(wGames - 1 / 4) < 1e-12);
  const st1 = computeState(1.0);
  assert.ok(st1.games.angleCCW < 0, 'Games dial pointer must rotate CCW on back face');

  const wCal = wMet * (byId.n3 / byId.p1) * (byId.p2 / byId.q1);
  assert.ok(Math.abs(wCal - 1 / 76) < 1e-12);
});

test('4. Saros (223 mo / 4 turns) & Exeligmos (3 Saros = 669 mo) exact ratios', () => {
  const byId = Object.fromEntries(GEARS.map(g => [g.id, g.teeth]));
  const wE3 = (byId.b2 / byId.l1) * (byId.l2 / byId.m1) * (byId.m3 / byId.e3);
  const wSaros = wE3 * (byId.e4 / byId.f1) * (byId.f2 / byId.g1);
  const synPer4Turns = (4 / wSaros) * (235 / 19);
  assert.ok(Math.abs(synPer4Turns - 223) < 1e-11, `Expected 223 synodic months, got ${synPer4Turns}`);

  const wExel = wSaros * (byId.g2 / byId.h1) * (byId.h2 / byId.i1);
  const sarosPerExel = (1 / wExel) / (4 / wSaros);
  assert.ok(Math.abs(sarosPerExel - 3) < 1e-11, `Expected 3 Saros per Exeligmos, got ${sarosPerExel}`);
});

test('5. Pin-and-slot obeys exact tan(q) = e sin(alpha)/(1 + e cos(alpha)) & tracks Kepler < 0.35 deg', () => {
  const b = 1.1, r = 9.6;
  const e = b / r;
  for (let deg = 0; deg < 360; deg += 15) {
    const alpha = (deg * Math.PI) / 180;
    const ps = pinAndSlot(alpha, b, r);
    const q = -ps.delta;
    const lhs = Math.tan(q);
    const rhs = (e * Math.sin(alpha)) / (1 + e * Math.cos(alpha));
    assert.ok(Math.abs(lhs - rhs) < 1e-12, `Trig identity failed at ${deg}°`);
    // Also verify sin(q) = e * sin(beta)
    assert.ok(Math.abs(Math.sin(q) - e * Math.sin(ps.beta)) < 1e-12);
  }
  // Apogee slowest, perigee fastest
  const apo = pinAndSlot(0, b, r);
  const peri = pinAndSlot(Math.PI, b, r);
  assert.ok(Math.abs(apo.speedRatio - 1 / (1 + e)) < 1e-12);
  assert.ok(Math.abs(peri.speedRatio - 1 / (1 - e)) < 1e-12);
  assert.ok(peri.speedRatio > 1.1 && apo.speedRatio < 0.91);

  // Compare with Keplerian Moon (ε = 0.0549)
  const cmp = comparePinSlotVsKepler(b, r, 0.0549);
  assert.ok(cmp.rmsDeg < 0.28, `RMS error vs Kepler too high: ${cmp.rmsDeg.toFixed(3)}°`);
  assert.ok(cmp.maxErrDeg < 0.45, `Max error vs Kepler too high: ${cmp.maxErrDeg.toFixed(3)}°`);
  // At tuned b = 1.054 mm (e = 2*ε), error drops below 0.14°!
  const cmpTuned = comparePinSlotVsKepler(9.6 * 2 * 0.0549, 9.6, 0.0549);
  assert.ok(cmpTuned.maxErrDeg < 0.15, `Tuned max error ${cmpTuned.maxErrDeg.toFixed(3)}°`);
});

test('6. Saros EYM generates exact 51 eclipse glyphs (38 Lunar Σ, 28 Solar Η, 15 dual)', () => {
  assert.equal(SAROS_GLYPHS.length, 51);
  const lunar = SAROS_GLYPHS.filter(g => g.hasLunar).length;
  const solar = SAROS_GLYPHS.filter(g => g.hasSolar).length;
  const both = SAROS_GLYPHS.filter(g => g.hasLunar && g.hasSolar).length;
  assert.equal(lunar, 38);
  assert.equal(solar, 28);
  assert.equal(both, 15);
  assert.ok(SAROS_GLYPHS.every(g => g.month >= 1 && g.month <= 223));
});

test('7. Eclipse jump snaps cleanly onto active glyphs forward and backward', () => {
  let t = 0;
  for (let i = 0; i < 6; i++) {
    t = jumpToEclipse(t, 1);
    const st = computeState(t);
    assert.ok(st.saros.activeGlyph !== null, `Step ${i} did not land on an eclipse glyph`);
  }
  const tBack = jumpToEclipse(t, -1);
  assert.ok(tBack < t);
  assert.ok(computeState(tBack).saros.activeGlyph !== null);
});

test('8. Classical planets exhibit genuine retrograde loops over their synodic cycles', () => {
  const seenRetro = new Set();
  for (let d = 0; d < 800; d += 3) {
    const st = computeState(d / TROPICAL_YEAR_DAYS);
    for (const p of st.planets) {
      if (p.retrograde) seenRetro.add(p.id);
    }
  }
  assert.equal(seenRetro.size, 5, `Expected all 5 planets to retrograde, got ${[...seenRetro]}`);
});

let passed = 0;
for (const { name, fn } of tests) {
  try {
    fn();
    console.log(`PASS  ${name}`);
    passed++;
  } catch (err) {
    console.error(`FAIL  ${name}\n  ${err.message}`);
    process.exitCode = 1;
  }
}
console.log(`\n${passed}/${tests.length} Antikythera engine tests passed.`);
