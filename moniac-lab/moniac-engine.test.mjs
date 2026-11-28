import assert from 'node:assert/strict';
import {
  MoniacCabinet,
  sutroDischargeExact,
  sutroDischargeNumeric,
  evaluateWeirLinearity,
  phillipsRouthHurwitz,
  simulatePhillipsPID,
  MeadeTwinMoniacs,
} from './moniac-engine.mjs';

let passed = 0;
function test(name, fn) {
  try {
    fn();
    passed++;
    console.log(`  PASS  ${name}`);
  } catch (err) {
    console.error(`  FAIL  ${name}`);
    console.error('       ', err.message);
    process.exitCode = 1;
  }
}

console.log('=== MONIAC (1949) Hydraulic Engine Verification ===');

test('1. Mark II MONIAC exact fluid mass conservation across all 3 Perspex cams + OMO tap', () => {
  for (const regime of ['standard', 'trap', 'classical']) {
    const cab = new MoniacCabinet({ regime, G: 29.0, floating: true });
    for (let i = 0; i < 400; i++) cab.step(0.05, 4);
    const f1 = cab.evaluateFlows();
    assert.ok(Math.abs(f1.waterDrift) < 1e-10, `${regime} water drift too large: ${f1.waterDrift}`);

    // Open-Market Operations tap: inject +12M into M2 and verify conservation of new total
    cab.injectMoney(12.0);
    for (let i = 0; i < 200; i++) cab.step(0.05, 4);
    const f2 = cab.evaluateFlows();
    assert.ok(Math.abs(f2.totalWater - 112.0) < 1e-10, `${regime} post-OMO total wrong: ${f2.totalWater}`);
    assert.ok(Math.abs(f2.waterDrift) < 1e-10, `${regime} post-OMO drift: ${f2.waterDrift}`);
  }
});

test('2. Keynesian Liquidity Trap: +12M pushes on a string (dY ~ 0), +5G hits exact multiplier 2.50', () => {
  const base = new MoniacCabinet({ regime: 'trap', G: 25.0, floating: true });
  const mon = new MoniacCabinet({ regime: 'trap', G: 25.0, floating: true, resetWater: 112.0 });
  const fisc = new MoniacCabinet({ regime: 'trap', G: 30.0, floating: true });
  for (let i = 0; i < 1200; i++) {
    base.step(0.05, 2);
    mon.step(0.05, 2);
    fisc.step(0.05, 2);
  }
  const fb = base.evaluateFlows();
  const fm = mon.evaluateFlows();
  const ff = fisc.evaluateFlows();
  const dY_mon = fm.Y - fb.Y;
  const dY_fisc = ff.Y - fb.Y;
  const mult = dY_fisc / 5.0;
  assert.ok(Math.abs(dY_mon) < 0.05, `Expected Trap +12M dY ~ 0, got ${dY_mon}`);
  assert.ok(Math.abs(mult - 2.50) < 0.04, `Expected Trap fiscal mult ~ 2.50, got ${mult}`);
  assert.ok(Math.abs(ff.r - fb.r) < 0.02, `Expected zero interest crowding out in Trap, got dr=${ff.r - fb.r}`);
});

test('3. Classical Vertical-LM Cam: strong fiscal crowding out vs strong monetary expansion', () => {
  const base = new MoniacCabinet({ regime: 'classical', G: 25.0, floating: true });
  const fisc = new MoniacCabinet({ regime: 'classical', G: 30.0, floating: true });
  const mon = new MoniacCabinet({ regime: 'classical', G: 25.0, floating: true, resetWater: 112.0 });
  for (let i = 0; i < 1200; i++) {
    base.step(0.05, 2);
    fisc.step(0.05, 2);
    mon.step(0.05, 2);
  }
  const fb = base.evaluateFlows();
  const ff = fisc.evaluateFlows();
  const fm = mon.evaluateFlows();
  const fiscalMult = (ff.Y - fb.Y) / 5.0;
  const dY_mon = fm.Y - fb.Y;
  assert.ok(fiscalMult < 1.3, `Expected Classical crowding-out mult < 1.3, got ${fiscalMult}`);
  assert.ok(ff.r - fb.r > 0.7, `Expected Classical interest spike > +0.7%, got ${ff.r - fb.r}`);
  assert.ok(dY_mon > 11.0, `Expected Classical monetary boom dY > +11, got ${dY_mon}`);
});

test('4. Sutro Proportional Weir exact Abel-integral identity (< 1e-12) vs Rectangular & Orifice', () => {
  const a = 0.05, b = 0.04;
  for (const h of [0.05, 0.12, 0.25, 0.45, 0.75]) {
    const exact = sutroDischargeExact(h, a, b);
    const num = sutroDischargeNumeric(h, a, b, 0.62);
    const err = Math.abs(num - exact);
    assert.ok(err < 1e-12, `Sutro quadrature mismatch at h=${h}: |err|=${err}`);
  }
  const linSutro = evaluateWeirLinearity('sutro', a, b, 0.60);
  const linRect = evaluateWeirLinearity('rect', a, b, 0.60);
  const linOrif = evaluateWeirLinearity('orifice', a, b, 0.60);
  assert.ok(linSutro.r2 > 0.999999999, `Sutro R^2 should be 1.0, got ${linSutro.r2}`);
  assert.ok(linSutro.maxRelErrPct < 1e-6, `Sutro max error should be ~0%, got ${linSutro.maxRelErrPct}%`);
  assert.ok(linRect.maxRelErrPct > 3.0, `Rectangular weir should have >3% nonlinearity, got ${linRect.maxRelErrPct}%`);
  assert.ok(linOrif.maxRelErrPct > 6.0, `Circular orifice should have >6% nonlinearity, got ${linOrif.maxRelErrPct}%`);
});

test('5. Phillips (1954) PID Stabilisation & Routh-Hurwitz stability criterion', () => {
  const unc = simulatePhillipsPID({ fp: 0, fi: 0, fd: 0 }, 24.0, 0.01);
  const prop = simulatePhillipsPID({ fp: 1.5, fi: 0, fd: 0 }, 24.0, 0.01);
  const piBad = simulatePhillipsPID({ fp: 1.0, fi: 2.6, fd: 0 }, 24.0, 0.01);
  const pid = simulatePhillipsPID({ fp: 1.5, fi: 1.2, fd: 0.7 }, 24.0, 0.01);

  assert.ok(Math.abs(unc.finalY - (-4.0)) < 0.01, `Uncontrolled should settle to -4.0, got ${unc.finalY}`);
  assert.ok(Math.abs(prop.finalY - (-1.0 / 1.75)) < 0.01, `Proportional steady-state mismatch: ${prop.finalY}`);
  assert.equal(phillipsRouthHurwitz({ fp: 1.0, fi: 2.6, fd: 0 }).stable, false, 'P+I under lag should fail Routh-Hurwitz');
  assert.equal(piBad.exploded, true, 'P+I under lag should be unstable');
  assert.equal(phillipsRouthHurwitz({ fp: 1.5, fi: 1.2, fd: 0.7 }).stable, true, 'Phillips PID should pass Routh-Hurwitz');
  assert.ok(Math.abs(pid.finalY) < 0.005, `Phillips PID should eliminate steady-state error, got ${pid.finalY}`);
  assert.ok(pid.overshoot < 0.05, `Phillips PID overshoot should be tiny, got ${pid.overshoot}`);
});

test('6. Meade Coupled Twin MONIACs exact bilateral water conservation (< 1e-10)', () => {
  for (const floating of [true, false]) {
    const twin = new MeadeTwinMoniacs({ dG_uk: 6.0, tariff_uk: 0.20, floating });
    for (let i = 0; i < 600; i++) twin.step(0.05, 4);
    const f = twin.evaluate();
    assert.ok(Math.abs(f.waterDrift) < 1e-10, `Twin MONIAC water drift (${floating}): ${f.waterDrift}`);
  }
});

test('7. Meade Mundell-Fleming: Floating insulates USA, Fixed Peg sloshes UK boom into USA', () => {
  const fl = new MeadeTwinMoniacs({ dG_uk: 6.0, floating: true });
  const fx = new MeadeTwinMoniacs({ dG_uk: 6.0, floating: false });
  for (let i = 0; i < 1200; i++) {
    fl.step(0.05, 2);
    fx.step(0.05, 2);
  }
  const fFl = fl.evaluate();
  const fFx = fx.evaluate();
  assert.ok(fFl.e < 0.96, `Expected pound depreciation under floating UK boom, got e=${fFl.e}`);
  assert.ok(fFl.Y_uk - fFl.Y_us > 6.0, `Floating should keep boom mostly in UK: ${fFl.Y_uk} vs ${fFl.Y_us}`);
  assert.ok(Math.abs(fFx.Y_uk - fFx.Y_us) < 0.5, `Fixed peg should equalize UK/US booms via hoses: ${fFx.Y_uk} vs ${fFx.Y_us}`);
});

test('8. Meade Beggar-Thy-Neighbor Tariff vs Retaliatory Tariff War deadweight collapse', () => {
  const sym = new MeadeTwinMoniacs({ floating: false });
  const uni = new MeadeTwinMoniacs({ tariff_uk: 0.35, floating: false });
  const war = new MeadeTwinMoniacs({ tariff_uk: 0.35, tariff_us: 0.35, floating: false });
  for (let i = 0; i < 1200; i++) {
    sym.step(0.05, 2);
    uni.step(0.05, 2);
    war.step(0.05, 2);
  }
  const fSym = sym.evaluate();
  const fUni = uni.evaluate();
  const fWar = war.evaluate();
  assert.ok(fUni.Y_uk > 110.0 && fUni.Y_us < 76.0, `Unilateral tariff should siphon US water to UK: ${fUni.Y_uk}/${fUni.Y_us}`);
  assert.ok(Math.abs(fWar.Y_uk - fSym.Y_uk) < 0.2 && Math.abs(fWar.Y_us - fSym.Y_us) < 0.2, 'Retaliatory war cancels GDP gains');
  assert.ok(fWar.tradeVolume < fSym.tradeVolume * 0.70, `Tariff war should collapse Atlantic trade >30%: ${fWar.tradeVolume} vs ${fSym.tradeVolume}`);
});

console.log(`\nResult: ${passed}/8 tests passed.`);
