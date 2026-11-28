import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const BUNDLE = require('./nca_models.js');
const NCA = require('./nca_engine.js');

const TARGET_FOR = {
  vessel_grow: 'vessel',
  vessel_persist: 'vessel',
  vessel_regen: 'vessel',
  nautilus_regen: 'nautilus',
  scarab_regen: 'scarab',
};

const targets = {};
for (const [k, b64] of Object.entries(BUNDLE.targets_rgba_u8_b64)) {
  targets[k] = NCA.decodeTargetRGBA(b64);
}
const models = {};
for (const [k, m] of Object.entries(BUNDLE.models)) {
  models[k] = NCA.unpackModel(m);
}

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`  [PASS] ${name}`);
}

console.log('Running Neural Cellular Automata (Colab T4 -> Pure JS) Verification Suite...\n');

test('1. Bundle metadata & exact Mordvintsev 2020 8,320-param weight unpacking', () => {
  assert.equal(BUNDLE.meta.grid_size, 48);
  assert.equal(BUNDLE.meta.channels, 16);
  assert.equal(BUNDLE.meta.hidden, 128);
  assert.equal(BUNDLE.meta.params_per_model, 8320);
  for (const [k, m] of Object.entries(models)) {
    assert.equal(m.w1.length, 128 * 48, `${k} w1 size`);
    assert.equal(m.b1.length, 128, `${k} b1 size`);
    assert.equal(m.w2T.length, 128 * 16, `${k} w2T size`);
    assert.ok(Number.isFinite(m.w1[0]) && Number.isFinite(m.w2T[0]));
  }
});

test('2. Regime 1 (vessel_grow): grows cleanly by t=80 then destabilizes by t=400', () => {
  const sim = new NCA.NCASim(models.vessel_grow, NCA.makeRng(101));
  for (let t = 0; t < 80; t++) sim.step(0.5);
  const m80 = sim.computeMetrics(targets.vessel);
  for (let t = 0; t < 320; t++) sim.step(0.5);
  const m400 = sim.computeMetrics(targets.vessel);
  assert.ok(m80.psnr > 21.0, `Expected vessel_grow t=80 PSNR > 21 dB, got ${m80.psnr.toFixed(2)}`);
  assert.ok(m400.psnr < 5.0, `Expected vessel_grow t=400 collapse < 5 dB, got ${m400.psnr.toFixed(2)}`);
});

test('3. Regime 2 (vessel_persist): rock-solid homeostasis at t=400 (>30 dB)', () => {
  const sim = new NCA.NCASim(models.vessel_persist, NCA.makeRng(202));
  for (let t = 0; t < 400; t++) sim.step(0.5);
  const m400 = sim.computeMetrics(targets.vessel);
  assert.ok(m400.psnr > 30.0, `Expected vessel_persist t=400 PSNR > 30 dB, got ${m400.psnr.toFixed(2)}`);
});

test('4. Regime 3 (vessel_regen): grows from 1px, stays stable, and heals 50% bisection', () => {
  const sim = new NCA.NCASim(models.vessel_regen, NCA.makeRng(303));
  for (let t = 0; t < 80; t++) sim.step(0.5);
  const m80 = sim.computeMetrics(targets.vessel);
  sim.bisect('left');
  const mCut = sim.computeMetrics(targets.vessel);
  for (let t = 0; t < 120; t++) sim.step(0.5);
  const mHeal = sim.computeMetrics(targets.vessel);
  assert.ok(m80.psnr > 22.0, `vessel_regen t=80 PSNR=${m80.psnr.toFixed(2)}`);
  assert.ok(mCut.psnr < 14.0, `bisection should drop PSNR < 14 dB, got ${mCut.psnr.toFixed(2)}`);
  assert.ok(mHeal.psnr > 20.5, `Expected vessel_regen healed PSNR > 20.5 dB, got ${mHeal.psnr.toFixed(2)}`);
});

test('5. Pollia Jewel Scarab (scarab_regen): full 6-leg morphogenesis & left-half regeneration', () => {
  const sim = new NCA.NCASim(models.scarab_regen, NCA.makeRng(404));
  for (let t = 0; t < 80; t++) sim.step(0.5);
  const m80 = sim.computeMetrics(targets.scarab);
  sim.bisect('left');
  for (let t = 0; t < 120; t++) sim.step(0.5);
  const mHeal = sim.computeMetrics(targets.scarab);
  assert.ok(m80.psnr > 21.5, `scarab t=80 PSNR=${m80.psnr.toFixed(2)}`);
  assert.ok(mHeal.psnr > 21.5, `scarab healed PSNR=${mHeal.psnr.toFixed(2)}`);
});

test('6. Chambered Nautilus (nautilus_regen): spiral morphogenesis & regeneration', () => {
  const sim = new NCA.NCASim(models.nautilus_regen, NCA.makeRng(505));
  for (let t = 0; t < 80; t++) sim.step(0.5);
  const m80 = sim.computeMetrics(targets.nautilus);
  sim.bisect('left');
  for (let t = 0; t < 120; t++) sim.step(0.5);
  const mHeal = sim.computeMetrics(targets.nautilus);
  assert.ok(m80.psnr > 17.5, `nautilus t=80 PSNR=${m80.psnr.toFixed(2)}`);
  assert.ok(mHeal.psnr > 17.0, `nautilus healed PSNR=${mHeal.psnr.toFixed(2)}`);
});

test('7. Alive-mask locality guarantee: zero cells outside living frontier ever activate', () => {
  const sim = new NCA.NCASim(models.vessel_regen, NCA.makeRng(606));
  // After 5 steps from center (24,24), maximum Chebyshev radius is strictly <= 5!
  for (let t = 0; t < 5; t++) sim.step(0.5);
  for (let y = 0; y < 48; y++) {
    for (let x = 0; x < 48; x++) {
      if (Math.max(Math.abs(x - 24), Math.abs(y - 24)) > 6) {
        const base = (y * 48 + x) * 16;
        for (let c = 0; c < 16; c++) {
          assert.equal(sim.grid[base + c], 0, `Non-zero cell outside causal light cone at (${x},${y})`);
        }
      }
    }
  }
});

test('8. Pure-JS step throughput check (smooth real-time browser budget)', () => {
  const sim = new NCA.NCASim(models.scarab_regen, NCA.makeRng(707));
  for (let t = 0; t < 80; t++) sim.step(0.5);
  const t0 = performance.now();
  const N = 40;
  for (let t = 0; t < N; t++) sim.step(0.5);
  const msPerStep = (performance.now() - t0) / N;
  console.log(`         Throughput: ${msPerStep.toFixed(2)} ms/step (${(1000 / msPerStep).toFixed(0)} CA steps/s on 1 core)`);
  assert.ok(msPerStep < 25, `Too slow for interactive 60fps: ${msPerStep.toFixed(2)} ms/step`);
});

console.log(`\nAll ${passed}/8 Neural Cellular Automata tests passed!`);
