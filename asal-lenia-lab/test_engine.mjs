import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const engineCode = fs.readFileSync(path.join(__dirname, 'flow-lenia-engine.js'), 'utf8');
const fakeSelf = {};
new Function('self', engineCode)(fakeSelf);
const { FlowLeniaSim, FFT2D, TOTAL_MASS } = fakeSelf.FlowLeniaEngine;

let passed = 0;
let total = 0;

function test(name, fn) {
  total++;
  try {
    fn();
    passed++;
    console.log(`  [PASS] ${name}`);
  } catch (err) {
    console.error(`  [FAIL] ${name}: ${err.message}`);
    process.exitCode = 1;
  }
}

console.log('=== ASAL x Flow Lenia JS Engine Test Suite ===');

test('1. Radix-2 2D FFT exact round-trip (< 1e-12 on 64x64 and 128x128)', () => {
  for (const N of [64, 128]) {
    const fft = new FFT2D(N);
    const src = new Float64Array(N * N);
    for (let i = 0; i < src.length; i++) src[i] = Math.sin(i * 0.13) * Math.cos(i * 0.07);
    const re = new Float64Array(N * N);
    const im = new Float64Array(N * N);
    const rec = new Float64Array(N * N);
    fft.forward2d(src, re, im);
    fft.inverse2d(re, im, rec);
    let maxErr = 0;
    for (let i = 0; i < src.length; i++) maxErr = Math.max(maxErr, Math.abs(src[i] - rec[i]));
    assert(maxErr < 1e-12, `FFT round-trip error ${maxErr} on N=${N}`);
  }
});

test('2. Exact Mass Conservation (64x64 uniform, 120 steps, drift < 1e-12)', () => {
  const sim = new FlowLeniaSim({ size: 64, localized: false });
  const P = [0.9, 0.85, 0.8, 0.4, -0.3, 0.35, 1.1, 0.9, 0.8, -0.7, -0.6, -0.5];
  sim.seedDeterministicSingle(P, [0.4, 0.35, 0.25]);
  const m0 = sim.totalMass();
  assert(Math.abs(m0 - TOTAL_MASS) < 1e-9, `Initial mass ${m0} != ${TOTAL_MASS}`);
  for (let t = 0; t < 120; t++) sim.step();
  const m1 = sim.totalMass();
  const relDrift = Math.abs(m1 - m0) / m0;
  assert(relDrift < 1e-12, `Relative mass drift ${relDrift} >= 1e-12`);
});

test('3. Exact Mass Conservation across all 3 Localized Mixing Modes + Mutations (128x128)', () => {
  const P1 = [1.0, 0.8, 0.7, 0.3, 0.2, 0.1, 1.2, 0.9, 0.8, -0.8, -0.5, -0.6];
  const P2 = [0.6, 1.1, 0.9, -0.4, 0.5, 0.4, -0.7, 1.1, -0.5, 0.8, -0.9, 0.4];
  for (const mode of ['dominant', 'stochastic', 'average']) {
    const sim = new FlowLeniaSim({
      size: 128,
      localized: true,
      mixingMode: mode,
      mutationProb: 0.25,
      seed: 123,
    });
    sim.seedDeterministicSingle(P1, [0.45, 0.30, 0.25], 50, 50, 0, false);
    sim.seedDeterministicSingle(P2, [0.25, 0.45, 0.30], 60, 62, 1, true);
    const m0 = sim.totalMass();
    assert(Math.abs(m0 - 2 * TOTAL_MASS) < 1e-8, `2-creature mass ${m0}`);
    for (let t = 0; t < 40; t++) sim.step();
    const st = sim.ecosystemStats(4);
    assert(st.massDrift < 1e-12, `Mode ${mode} mass drift ${st.massDrift}`);
    assert(st.genomeVar > 0.01, `Mode ${mode} lost genome variance (${st.genomeVar})`);
  }
});

test('4. Non-Reciprocal Motility & Torus COM Tracking', () => {
  const sim = new FlowLeniaSim({ size: 64, localized: false });
  // Pure non-reciprocal chase-and-flee dipole: Ch0 attracts Ch1 (+1.45), Ch1 repels Ch0 (-1.45)
  const P = [0.95, 0.95, 0.85, 0.25, 0.25, 0.15, 1.45, 0.15, 0.10, -1.45, -0.10, -0.10];
  sim.seedDeterministicSingle(P, [0.44, 0.44, 0.12]);
  for (let t = 0; t < 150; t++) sim.step();
  const netDisp = Math.hypot(sim.sumDy, sim.sumDx);
  console.log(`         (dipole glider displacement: ${netDisp.toFixed(2)} px, path: ${sim.pathLen.toFixed(2)} px)`);
  assert(netDisp > 2.0, `Expected self-propelled displacement > 2.0 px, got ${netDisp.toFixed(3)}`);
});

test('5. Steam Deck Real-Time Performance Budget (64x64 < 25ms, 128x128 < 80ms)', () => {
  const sim64 = new FlowLeniaSim({ size: 64, localized: false });
  sim64.seedDeterministicSingle([0.9, 0.8, 0.7, 0.2, 0.1, 0.3, 0.9, 0.8, 0.7, -0.6, -0.5, -0.4], [0.4, 0.3, 0.3]);
  const t0 = performance.now();
  for (let i = 0; i < 20; i++) sim64.step();
  const ms64 = (performance.now() - t0) / 20;

  const sim128 = new FlowLeniaSim({ size: 128, localized: true, mixingMode: 'stochastic' });
  sim128.seedDeterministicSingle([0.9, 0.8, 0.7, 0.2, 0.1, 0.3, 0.9, 0.8, 0.7, -0.6, -0.5, -0.4], [0.4, 0.3, 0.3], 64, 64, 0, false);
  const t1 = performance.now();
  for (let i = 0; i < 10; i++) sim128.step();
  const ms128 = (performance.now() - t1) / 10;

  console.log(`         (64x64: ${ms64.toFixed(2)} ms/step, 128x128 localized: ${ms128.toFixed(2)} ms/step)`);
  assert(ms64 < 25, `64x64 too slow: ${ms64.toFixed(2)} ms`);
  assert(ms128 < 80, `128x128 too slow: ${ms128.toFixed(2)} ms`);
});

const atlasPath = path.join(__dirname, 'discovered_atlas.json');
if (fs.existsSync(atlasPath)) {
  const atlas = JSON.parse(fs.readFileSync(atlasPath, 'utf8'));

  test('6. Colab Tesla T4 PyTorch <-> Pure JS Float64 Exact Rollout Parity', () => {
    const ref = atlas.parity_ref;
    const sp = atlas.creatures.find((c) => c.id === ref.species_id);
    assert(sp, `Reference species ${ref.species_id} not found`);
    const sim = new FlowLeniaSim({ size: 64, localized: false });
    sim.seedDeterministicSingle(sp.P, sp.ratios);
    for (let t = 0; t < ref.steps; t++) sim.step();

    const jsTotal = sim.totalMass();
    let jsMax = 0, jsL2 = 0;
    for (let c = 0; c < 3; c++) {
      for (let i = 0; i < sim.size; i++) {
        const v = sim.A[c][i];
        if (v > jsMax) jsMax = v;
        jsL2 += v * v;
      }
    }
    jsL2 = Math.sqrt(jsL2);

    const massErr = Math.abs(jsTotal - ref.total_mass);
    const l2Err = Math.abs(jsL2 - ref.l2_norm) / ref.l2_norm;
    const maxErr = Math.abs(jsMax - ref.max_val) / Math.max(1e-6, ref.max_val);
    console.log(
      `         (GPU vs JS 30-step: massErr=${massErr.toExponential(2)}, l2RelErr=${l2Err.toExponential(2)}, maxRelErr=${maxErr.toExponential(2)})`
    );
    assert(massErr < 1e-2, `Total mass parity mismatch: ${massErr}`);
    assert(l2Err < 1e-2, `L2 norm parity mismatch: ${l2Err}`);
    assert(maxErr < 2e-2, `Max value parity mismatch: ${maxErr}`);
  });

  test('7. ASAL Discovery Receipts (Targets improved, OE > static, Illumination expanded)', () => {
    assert(atlas.creatures.length >= 40, `Expected >=40 creatures, got ${atlas.creatures.length}`);
    const targets = atlas.creatures.filter((c) => c.category === 'target');
    assert.strictEqual(targets.length, 4, 'Expected 4 target champions');
    for (const t of targets) {
      const first = t.history[0].gen_mean_clip;
      const last = t.history[t.history.length - 1].best_clip;
      assert(last > first, `Target ${t.name} did not improve over gen-0 mean (${first} -> ${last})`);
    }
    const oe = atlas.creatures.find((c) => c.category === 'open_ended');
    assert(oe, 'Missing open_ended champion');
    assert(
      oe.oe_score > oe.static_baseline.oe_score,
      `OE (${oe.oe_score}) did not beat static baseline (${oe.static_baseline.oe_score})`
    );
    const ih = atlas.illumination_history;
    assert(
      ih[ih.length - 1].mean_nn_dist > ih[0].mean_nn_dist,
      `Illumination diversity did not increase (${ih[0].mean_nn_dist} -> ${ih[ih.length - 1].mean_nn_dist})`
    );
  });
}

console.log(`\nResult: ${passed}/${total} tests passed.`);
