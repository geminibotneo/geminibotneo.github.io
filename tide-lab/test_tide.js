#!/usr/bin/env node
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const sandbox = { module: { exports: {} }, exports: {} };
vm.runInNewContext(fs.readFileSync(path.join(__dirname, 'tide-engine.js'), 'utf8'), sandbox);
const T = sandbox.module.exports;

let passed = 0;
function test(name, fn) {
  try {
    fn();
    console.log(`  PASS  ${name}`);
    passed++;
  } catch (err) {
    console.error(`  FAIL  ${name}\n        ${err.message}`);
    process.exitCode = 1;
  }
}

console.log('=== TIDE MACHINE (1872) — Engine Verification Suite ===');

// 1. Kelvin 10-pulley vertical-tangent wire conservation
test('1. Kelvin 10-pulley wire length conserved to < 1e-11 px across 500 steps', () => {
  const port = T.PORTS.fundy;
  let maxErr = 0;
  for (let i = 0; i < 500; i++) {
    const st = T.kelvinPulleyState(port.amps, port.phases, port.z0, i * 0.17, null, { pxPerMeter: 8 });
    maxErr = Math.max(maxErr, Math.abs(st.wireError));
  }
  assert(maxErr < 1e-11, `Expected |dL| < 1e-11, got ${maxErr}`);
});

// 2. Mechanical pen height equals exact analytical Fourier sum
test('2. Mechanical pen position matches exact Fourier sum to < 1e-12 m', () => {
  const port = T.PORTS.sanfrancisco;
  const layout = { yPenZero: 210, pxPerMeter: 40 };
  let maxDiff = 0;
  for (let i = 0; i < 200; i++) {
    const t = i * 0.31;
    const st = T.kelvinPulleyState(port.amps, port.phases, port.z0, t, null, layout);
    const penMeters = port.z0 + (layout.yPenZero - st.pen.y) / layout.pxPerMeter;
    const exact = T.evaluateTide(port.amps, port.phases, port.z0, t).h;
    maxDiff = Math.max(maxDiff, Math.abs(penMeters - exact));
  }
  assert(maxDiff < 1e-12, `Expected |pen - exact| < 1e-12, got ${maxDiff}`);
});

// 3. Form factor classification across real ports
test('3. Form factor F = (K1+O1)/(M2+S2) classifies Fundy, SF & Pensacola accurately', () => {
  const fFundy = T.getFormFactor(T.PORTS.fundy.amps);
  const fSF = T.getFormFactor(T.PORTS.sanfrancisco.amps);
  const fPcola = T.getFormFactor(T.PORTS.pensacola.amps);
  assert(fFundy.F < 0.1 && fFundy.label === 'Semidiurnal', `Fundy F=${fFundy.F}`);
  assert(fSF.F > 0.7 && fSF.F < 1.0 && fSF.label === 'Mixed, Mainly Semidiurnal', `SF F=${fSF.F}`);
  assert(fPcola.F > 8.0 && fPcola.label === 'Pure Diurnal', `Pensacola F=${fPcola.F}`);
});

// 4. Southampton Double High Water driven by M4/M6 overtides
test('4. Southampton exhibits Double High Water with M4/M6 & collapses to single peak without them', () => {
  const s = T.PORTS.southampton;
  const findPeaks = (mask) => {
    const pts = [];
    for (let i = 0; i <= 300; i++) {
      const t = 8.0 + i * 0.025; // 8h..15.5h window covering one tidal high
      pts.push([t, T.evaluateTide(s.amps, s.phases, s.z0, t, mask).h]);
    }
    const peaks = [];
    for (let i = 1; i < pts.length - 1; i++) {
      if (pts[i][1] > pts[i - 1][1] && pts[i][1] > pts[i + 1][1]) peaks.push(pts[i]);
    }
    return peaks;
  };
  const withOvertides = findPeaks([1, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
  const noOvertides = findPeaks([1, 1, 1, 1, 1, 1, 1, 0, 0, 0]);
  assert(withOvertides.length === 2, `Expected 2 peaks (Double HW), got ${withOvertides.length}`);
  const sep = withOvertides[1][0] - withOvertides[0][0];
  assert(sep > 1.8 && sep < 3.5, `Expected peak separation ~2-3h, got ${sep.toFixed(2)}h`);
  assert(noOvertides.length === 1, `Expected 1 peak without M4/M6, got ${noOvertides.length}`);
});

// 5. Omaha Beach June 6, 1944 historical calibration
test('5. Omaha Beach June 6, 1944 nails LW 05:23 DBST, HW 10:12 DBST & Full Moon >= 98%', () => {
  const days = T.ddayWindowAnalysis();
  const d6 = days[5]; // June 6
  assert.strictEqual(d6.day, 6);
  assert(Math.abs(d6.lwTime - (5 + 23 / 60)) * 60 < 2.0, `LW=${T.formatHM(d6.lwTime)}, expected 05:23`);
  assert(Math.abs(d6.hwTime - (10 + 12 / 60)) * 60 < 2.0, `HW=${T.formatHM(d6.hwTime)}, expected 10:12`);
  assert(d6.moonIllum >= 0.98, `Moon=${d6.moonIllum}`);
  assert(d6.rateAtHHour > 1.0, `Expected steep H-hour rise >1.0 m/hr, got ${d6.rateAtHHour}`);
  assert.strictEqual(d6.status, 'go');
});

// 6. June 1944 tactical window selects ONLY June 5-7 as GO
test('6. June 1944 30-day constraint matrix yields exactly June 5, 6, 7 as full GO window', () => {
  const days = T.ddayWindowAnalysis();
  const goDays = days.filter(d => d.status === 'go').map(d => d.day);
  const darkDays = days.filter(d => d.status === 'dark_moon').map(d => d.day);
  assert.deepStrictEqual(Array.from(goDays), [5, 6, 7], `Expected GO=[5,6,7], got ${JSON.stringify(goDays)}`);
  assert(darkDays.includes(20) && darkDays.includes(21), `Expected June 20-21 in dark_moon, got ${JSON.stringify(darkDays)}`);
});

// 7. Taylor 2D Rotating Basin: Northern CCW (+1) vs Southern CW (-1) Amphidromic Point!
test('7. Taylor 2D Rotating Basin produces CCW (+1.0) Northern & CW (-1.0) Southern amphidrome', () => {
  const north = new T.TaylorBasinSolver({ f: +1.19e-4, Lx: 600e3, Ly: 380e3, H: 40, r: 1.8e-5 });
  const aN = north.solveSteadyState(5);
  assert(aN.detected, `Expected Northern amphidrome detected (minAmp=${aN.minAmp}, winding=${aN.winding})`);
  assert(aN.minAmp < 0.08, `Expected near-zero node, got ${aN.minAmp}`);
  assert(Math.abs(aN.winding - 1.0) < 0.05, `Expected +1.0 CCW winding, got ${aN.winding}`);

  const south = new T.TaylorBasinSolver({ f: -1.19e-4, Lx: 600e3, Ly: 380e3, H: 40, r: 1.8e-5 });
  const aS = south.solveSteadyState(5);
  assert(aS.detected, `Expected Southern amphidrome detected`);
  assert(Math.abs(aS.winding + 1.0) < 0.05, `Expected -1.0 CW winding, got ${aS.winding}`);
});

// 8. Bay of Fundy Quarter-Wave Resonance (f = 0)
test('8. Bay of Fundy quarter-wave resonance peaks at L = c*T_M2/4 (~303 km) with > 6x gain', () => {
  const gainAt303 = T.quarterWaveAmplification(303.2, 75.0, 2.2e-5);
  const gainOff = T.quarterWaveAmplification(150.0, 75.0, 2.2e-5);
  assert(gainAt303 > 6.0, `Expected resonant gain > 6x at 303 km, got ${gainAt303.toFixed(2)}x`);
  assert(gainAt303 > 4.0 * gainOff, `Expected sharp resonance peak vs 150 km (${gainOff.toFixed(2)}x)`);

  // Also verify 2D non-rotating solver amplifies strongly at L=303 km, H=75m!
  const fundy2D = new T.TaylorBasinSolver({ f: 0.0, Lx: 303.2e3, Ly: 140e3, H: 75.0, r: 2.2e-5 });
  const res = fundy2D.solveSteadyState(6);
  assert(!res.detected, 'Non-rotating bay should have no amphidromic point');
  assert(res.amplification > 5.0, `Expected 2D non-rotating Fundy gain > 5x, got ${res.amplification.toFixed(2)}x`);
});

console.log(`\nResult: ${passed}/8 tests passed.`);
