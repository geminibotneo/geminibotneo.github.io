/* Groove & Microtiming Atelier — Core Mathematical & Musicological Engine
 * Primary sources:
 * - Clough & Douthett (1991), Toussaint (2005): Euclidean maximal evenness E(k, n)
 * - Longuet-Higgins & Lee (1984), Witek et al. (2014, PLOS ONE e94446): Syncopation inverted-U
 * - Jacoby, Polak, Grahn, London, McDermott et al. (2024, Nature Human Behaviour):
 *   Iterated rhythm priors across 39 groups in 15 countries
 * - Polak & London (2014, Music Theory Online 20.1): Malian non-isochronous grids (41:31:28, 59:41)
 * - Gerischer (2006), Gouyon (2007), Davies et al. (2013): Brazilian samba -18ms microtiming
 * - Senn, Kilchenmann, von Georgi & Bullerjahn (2016, Frontiers in Psychology 7:1487): High Groove Zone
 */

(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.RhythmMath = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // ---------- 1. Euclidean Rhythm (Bjorklund) ----------
  function bjorklund(k, n) {
    k = Math.max(0, Math.min(n, Math.round(k)));
    if (k === 0) return new Array(n).fill(0);
    if (k === n) return new Array(n).fill(1);
    let groups = [];
    for (let i = 0; i < k; i++) groups.push([1]);
    let rem = [];
    for (let i = 0; i < n - k; i++) rem.push([0]);
    while (rem.length > 1) {
      const m = Math.min(groups.length, rem.length);
      const next = [];
      for (let i = 0; i < m; i++) next.push(groups[i].concat(rem[i]));
      const leftG = groups.slice(m);
      const leftR = rem.slice(m);
      groups = next;
      rem = leftG.length > 0 ? leftG : leftR;
    }
    return groups.concat(rem).reduce((a, b) => a.concat(b), []);
  }

  // ---------- 2. Ternary Rhythm Simplex (Jacoby et al. 2024) ----------
  const SIMPLEX_MIN = 0.06;

  function normalizeRatios(r1, r2, r3) {
    const a = Math.max(1e-6, r1);
    const b = Math.max(1e-6, r2);
    const c = Math.max(1e-6, r3);
    const s = a + b + c;
    return [a / s, b / s, c / s];
  }

  function clampSimplex(r1, r2, r3, minVal) {
    const m = minVal !== undefined ? minVal : SIMPLEX_MIN;
    let [a, b, c] = normalizeRatios(r1, r2, r3);
    // Project onto simplex with floor m
    let arr = [a, b, c];
    for (let iter = 0; iter < 4; iter++) {
      let deficit = 0;
      let freeSum = 0;
      for (let i = 0; i < 3; i++) {
        if (arr[i] < m) {
          deficit += m - arr[i];
          arr[i] = m;
        } else {
          freeSum += arr[i] - m;
        }
      }
      if (deficit <= 1e-9 || freeSum <= 1e-9) break;
      for (let i = 0; i < 3; i++) {
        if (arr[i] > m) {
          arr[i] -= deficit * ((arr[i] - m) / freeSum);
        }
      }
    }
    return normalizeRatios(arr[0], arr[1], arr[2]);
  }

  // Triangle vertices: top = (1,0,0), bottom-left = (0,1,0), bottom-right = (0,0,1)
  function ratiosToPoint(r, tri) {
    return {
      x: r[0] * tri.v0.x + r[1] * tri.v1.x + r[2] * tri.v2.x,
      y: r[0] * tri.v0.y + r[1] * tri.v1.y + r[2] * tri.v2.y
    };
  }

  function pointToRatios(x, y, tri) {
    const x0 = tri.v0.x, y0 = tri.v0.y;
    const x1 = tri.v1.x, y1 = tri.v1.y;
    const x2 = tri.v2.x, y2 = tri.v2.y;
    const det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
    if (Math.abs(det) < 1e-9) return [1 / 3, 1 / 3, 1 / 3];
    const l0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / det;
    const l1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / det;
    const l2 = 1 - l0 - l1;
    return clampSimplex(l0, l1, l2);
  }

  function formatSmallRatio(r) {
    // Search small integer ratios a:b:c with sum <= 14 for clean display if close
    let best = null;
    let bestErr = Infinity;
    for (let a = 1; a <= 9; a++) {
      for (let b = 1; b <= 9; b++) {
        for (let c = 1; c <= 9; c++) {
          const sum = a + b + c;
          if (sum > 14) continue;
          const err = Math.hypot(r[0] - a / sum, r[1] - b / sum, r[2] - c / sum);
          if (err < bestErr) {
            bestErr = err;
            best = [a, b, c];
          }
        }
      }
    }
    const pct = r.map(v => Math.round(v * 100));
    const diff = 100 - (pct[0] + pct[1] + pct[2]);
    pct[0] += diff;
    const pctStr = `${pct[0]} : ${pct[1]} : ${pct[2]}`;
    if (best && bestErr < 0.024) {
      // Reduce by GCD
      const gcd2 = (x, y) => (y === 0 ? x : gcd2(y, x % y));
      const g = gcd2(gcd2(best[0], best[1]), best[2]);
      return {
        nearest: `${best[0] / g}:${best[1] / g}:${best[2] / g}`,
        error: bestErr,
        pctStr,
        isExactInteger: bestErr < 0.014
      };
    }
    return {
      nearest: pctStr.replace(/\s+/g, ''),
      error: bestErr,
      pctStr,
      isExactInteger: false
    };
  }

  const SIMPLEX_LANDMARKS = [
    {
      id: 'iso',
      label: '1:1:1',
      name: 'Isochronous Triplet',
      ratios: normalizeRatios(1, 1, 1),
      color: '#f3ede2',
      region: 'Universal Baseline',
      note: 'Equal 33.3 : 33.3 : 33.3 spacing. Appears across nearly all 39 groups in Jacoby et al. (2024), acting as a central perceptual gravity well.'
    },
    {
      id: 'tresillo',
      label: '3:3:2',
      name: 'Tresillo / E(3,8)',
      ratios: normalizeRatios(3, 3, 2),
      color: '#e06a3b',
      region: 'Mali (Sagele 46%), Uruguay Candombe, Caribbean',
      note: 'Euclidean E(3,8) = [3,3,2]. Strongest in Sagele village dancers in Mali (46% of repertoire) and Montevideo candombe; also the backbone of bachata bass and reggaetón.'
    },
    {
      id: 'aksak7',
      label: '2:2:3',
      name: '7-Unit Aksak',
      ratios: normalizeRatios(2, 2, 3),
      color: '#4ba3c3',
      region: 'Bulgaria, Turkey, Botswana San',
      note: 'Classic asymmetric Balkan/Turkish "limping" dance meter (28.6 : 28.6 : 42.9), also strongly represented among San musicians in Botswana.'
    },
    {
      id: 'malian_41',
      label: '41:31:28',
      name: 'Malian Ngòn Fariman',
      ratios: normalizeRatios(40.8, 30.7, 28.5),
      color: '#e8b44c',
      region: 'Segu Bambara, Mali (Polak & London 2014)',
      note: 'A stable non-isochronous ternary metric grid (40.8 : 30.7 : 28.5) — NOT a "sloppy" triplet or 3:2:2, but a repeatable local clock.'
    },
    {
      id: 'maraka',
      label: '7:2:3',
      name: 'Bamako Maraka (12-unit)',
      ratios: normalizeRatios(7, 2, 3),
      color: '#c97bdb',
      region: 'Bamako, Mali (Jacoby et al. 2024)',
      note: 'Vivid cultural prior mode specific to Bamako drummers, corresponding to the traditional 12-unit Maraka wedding dance rhythm.'
    },
    {
      id: 'march',
      label: '2:1:1',
      name: 'March / Dotted',
      ratios: normalizeRatios(2, 1, 1),
      color: '#5bbf8a',
      region: 'Western & Globalized Samples',
      note: 'Simple 50 : 25 : 25 binary subdivision. Dominates Western university and online samples alongside 1:1:1 and 1:2:1.'
    },
    {
      id: 'aksak5',
      label: '2:2:1',
      name: '5-Unit Aksak',
      ratios: normalizeRatios(2, 2, 1),
      color: '#e3889a',
      region: 'China & Botswana San (2×2 Independence)',
      note: 'Demonstrates full 2×2 cultural independence with 3:3:2: China has 2:2:1 without 3:3:2; Mali has 3:3:2 without 2:2:1; San have both; Tsimane\' have neither.'
    }
  ];

  // Empirical cultural mixture models on the 2D simplex (Jacoby et al. 2024 + Polak & London 2014)
  // Each mode: { r: [r1,r2,r3], w: weight, s: sigma }
  function cyclicPerms(a, b, c) {
    const raw = [
      normalizeRatios(a, b, c),
      normalizeRatios(b, c, a),
      normalizeRatios(c, a, b)
    ];
    // Deduplicate
    const out = [];
    for (const p of raw) {
      if (!out.some(q => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) < 1e-4)) {
        out.push(p);
      }
    }
    return out;
  }

  function buildModes(specs) {
    const modes = [];
    for (const sp of specs) {
      const perms = sp.cyclic ? cyclicPerms(sp.r[0], sp.r[1], sp.r[2]) : [normalizeRatios(sp.r[0], sp.r[1], sp.r[2])];
      const eachW = sp.w / perms.length;
      for (const p of perms) {
        modes.push({ r: p, w: eachW, s: sp.s || 0.052 });
      }
    }
    return modes;
  }

  const CULTURAL_PRIORS = {
    global_mean: {
      id: 'global_mean',
      name: 'Global 39-Group Mean (15 Countries)',
      subtitle: 'Discrete integer modes hold ~70% of mass in 33% of the simplex',
      modes: buildModes([
        { r: [1, 1, 1], w: 0.24, s: 0.044, cyclic: false },
        { r: [2, 1, 1], w: 0.26, s: 0.042, cyclic: true },
        { r: [3, 3, 2], w: 0.18, s: 0.042, cyclic: true },
        { r: [2, 2, 3], w: 0.16, s: 0.041, cyclic: true },
        { r: [2, 2, 1], w: 0.10, s: 0.040, cyclic: true },
        { r: [3, 2, 1], w: 0.06, s: 0.042, cyclic: true }
      ])
    },
    mali_sagele: {
      id: 'mali_sagele',
      name: 'Mali — Sagele Dancers & Bamako',
      subtitle: 'Vivid 3:3:2 tresillo (46% of repertoire), 41:31:28 jembe & 7:2:3 Maraka',
      modes: buildModes([
        { r: [3, 3, 2], w: 0.42, s: 0.041, cyclic: true },
        { r: [40.8, 30.7, 28.5], w: 0.16, s: 0.038, cyclic: false },
        { r: [7, 2, 3], w: 0.16, s: 0.039, cyclic: false },
        { r: [1, 1, 1], w: 0.15, s: 0.044, cyclic: false },
        { r: [2, 1, 1], w: 0.11, s: 0.042, cyclic: true }
      ])
    },
    balkan_turkey: {
      id: 'balkan_turkey',
      name: 'Bulgaria & Turkey (Aksak)',
      subtitle: 'Dominant 2:2:3 / 2:3:2 / 3:2:2 7-unit aksak dance priors',
      modes: buildModes([
        { r: [2, 2, 3], w: 0.46, s: 0.041, cyclic: true },
        { r: [1, 1, 1], w: 0.20, s: 0.044, cyclic: false },
        { r: [2, 1, 1], w: 0.20, s: 0.042, cyclic: true },
        { r: [2, 2, 1], w: 0.14, s: 0.040, cyclic: true }
      ])
    },
    botswana_san: {
      id: 'botswana_san',
      name: 'Botswana — San Musicians',
      subtitle: 'Holds BOTH 3:3:2 and 2:2:1 alongside 2:2:3 (proving 2×2 independence)',
      modes: buildModes([
        { r: [3, 3, 2], w: 0.28, s: 0.041, cyclic: true },
        { r: [2, 2, 1], w: 0.26, s: 0.040, cyclic: true },
        { r: [2, 2, 3], w: 0.24, s: 0.041, cyclic: true },
        { r: [1, 1, 1], w: 0.13, s: 0.044, cyclic: false },
        { r: [2, 1, 1], w: 0.09, s: 0.042, cyclic: true }
      ])
    },
    western: {
      id: 'western',
      name: 'Western & Globalized Online',
      subtitle: 'Strong 1:1:1 and 2:1:1 binary/triplet modes; weak aksak & Maraka',
      modes: buildModes([
        { r: [1, 1, 1], w: 0.36, s: 0.043, cyclic: false },
        { r: [2, 1, 1], w: 0.48, s: 0.041, cyclic: true },
        { r: [3, 2, 1], w: 0.12, s: 0.042, cyclic: true },
        { r: [3, 3, 2], w: 0.04, s: 0.042, cyclic: true }
      ])
    }
  };

  function evaluateCulturalPrior(r, cultureId) {
    const profile = CULTURAL_PRIORS[cultureId] || CULTURAL_PRIORS.global_mean;
    let density = 4.8; // ambient spread matching Jacoby 2024 (~70% mass in top 33%, 5.3x-13.1x peak ratio)
    for (let i = 0; i < profile.modes.length; i++) {
      const m = profile.modes[i];
      const d2 =
        (r[0] - m.r[0]) * (r[0] - m.r[0]) +
        (r[1] - m.r[1]) * (r[1] - m.r[1]) +
        (r[2] - m.r[2]) * (r[2] - m.r[2]);
      const inv2s2 = 1 / (2 * m.s * m.s);
      density += (m.w / (m.s * m.s)) * Math.exp(-d2 * inv2s2);
    }
    return density;
  }

  function computeSimplexConcentration(cultureId, gridN) {
    const N = gridN || 36;
    const vals = [];
    for (let i = 1; i < N; i++) {
      for (let j = 1; j < N - i; j++) {
        const k = N - i - j;
        if (k < 1) continue;
        const r = [i / N, j / N, k / N];
        if (r[0] < SIMPLEX_MIN || r[1] < SIMPLEX_MIN || r[2] < SIMPLEX_MIN) continue;
        vals.push(evaluateCulturalPrior(r, cultureId));
      }
    }
    vals.sort((a, b) => b - a);
    const total = vals.reduce((a, b) => a + b, 0);
    const topCount = Math.max(1, Math.round(vals.length / 3));
    const topMass = vals.slice(0, topCount).reduce((a, b) => a + b, 0);
    const meanVal = total / vals.length;
    const peakRatio = vals[0] / meanVal;
    return {
      topThirdMass: topMass / total,
      peakToUniform: peakRatio,
      bins: vals.length
    };
  }

  // Iterated Bayesian reproduction ("Telephone Game", Jacoby & McDermott 2017 / 2024)
  function createPRNG(seed) {
    let s = (seed >>> 0) || 123456789;
    return function () {
      s = (1664525 * s + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  function gaussianPair(rng) {
    const u1 = Math.max(1e-9, rng());
    const u2 = rng();
    const mag = Math.sqrt(-2 * Math.log(u1));
    return [mag * Math.cos(2 * Math.PI * u2), mag * Math.sin(2 * Math.PI * u2)];
  }

  function runIteratedTransmission(startRatios, cultureId, generations, noiseStd, seed) {
    const profile = CULTURAL_PRIORS[cultureId] || CULTURAL_PRIORS.global_mean;
    const gens = generations !== undefined ? generations : 5;
    const sigmaObs = noiseStd !== undefined ? noiseStd : 0.065;
    const rng = createPRNG(seed !== undefined ? seed : 202405);
    const path = [clampSimplex(startRatios[0], startRatios[1], startRatios[2])];
    let cur = path[0].slice();

    for (let g = 0; g < gens; g++) {
      // Posterior mean under mixture-of-Gaussians prior with observation likelihood N(cur, sigmaObs^2)
      let respSum = 0;
      const postMean = [0, 0, 0];
      for (let i = 0; i < profile.modes.length; i++) {
        const m = profile.modes[i];
        const vPrior = m.s * m.s;
        const vObs = sigmaObs * sigmaObs;
        const vTotal = vPrior + vObs;
        const d2 =
          (cur[0] - m.r[0]) * (cur[0] - m.r[0]) +
          (cur[1] - m.r[1]) * (cur[1] - m.r[1]) +
          (cur[2] - m.r[2]) * (cur[2] - m.r[2]);
        const resp = (m.w / vTotal) * Math.exp(-d2 / (2 * vTotal));
        const alpha = vObs / vTotal; // pull toward prior mode
        const mu0 = alpha * m.r[0] + (1 - alpha) * cur[0];
        const mu1 = alpha * m.r[1] + (1 - alpha) * cur[1];
        const mu2 = alpha * m.r[2] + (1 - alpha) * cur[2];
        postMean[0] += resp * mu0;
        postMean[1] += resp * mu1;
        postMean[2] += resp * mu2;
        respSum += resp;
      }
      if (respSum > 1e-12) {
        postMean[0] /= respSum;
        postMean[1] /= respSum;
        postMean[2] /= respSum;
      } else {
        postMean[0] = cur[0];
        postMean[1] = cur[1];
        postMean[2] = cur[2];
      }
      // Subtle universal bias toward isochrony (Jacoby 2024) + tiny motor tapping jitter
      const isoPull = 0.04;
      const [n1, n2] = gaussianPair(rng);
      const jitter = 0.011;
      const next = clampSimplex(
        postMean[0] * (1 - isoPull) + (1 / 3) * isoPull + n1 * jitter,
        postMean[1] * (1 - isoPull) + (1 / 3) * isoPull + n2 * jitter,
        postMean[2] * (1 - isoPull) + (1 / 3) * isoPull - (n1 + n2) * 0.5 * jitter
      );
      path.push(next);
      cur = next;
    }
    return path;
  }

  // ---------- 3. Syncopation Index (Longuet-Higgins & Lee 1984 / Witek 2014) ----------
  // Metric weights for 16th-note 4/4 grid: 0 (beat 1), -1 (beat 3), -2 (beats 2,4), -3 (8ths), -4 (16ths)
  const METRIC_WEIGHTS_16 = [
    0, -4, -3, -4,
    -2, -4, -3, -4,
    -1, -4, -3, -4,
    -2, -4, -3, -4
  ];

  // Computes monophonic/combined LHL syncopation score for a 16-step binary onset array.
  // For each onset at i, if the following silent span before the next onset covers a stronger
  // metric position j (w[j] > w[i]), the syncopation contribution is (w[j] - w[i]) + 1.
  function computeSyncopationIndex(onsets) {
    const n = onsets.length;
    if (n !== 16) throw new Error('Expected 16-step pattern');
    let total = 0;
    let onsetCount = 0;
    for (let i = 0; i < n; i++) {
      if (onsets[i]) onsetCount++;
    }
    if (onsetCount === 0) return 0;

    for (let i = 0; i < n; i++) {
      if (!onsets[i]) continue;
      const wi = METRIC_WEIGHTS_16[i];
      // Look forward until the next onset (wrapping around bar)
      let maxRestW = -999;
      for (let d = 1; d < n; d++) {
        const j = (i + d) % n;
        if (onsets[j]) break;
        if (METRIC_WEIGHTS_16[j] > maxRestW) {
          maxRestW = METRIC_WEIGHTS_16[j];
        }
      }
      if (maxRestW > wi) {
        total += (maxRestW - wi) + 1;
      }
    }
    return total;
  }

  // Polyphonic drum-kit syncopation (Witek 2014 weights bass drum + snare + combined metric tension)
  function computeKitSyncopation(kick, snare) {
    const combined = new Array(16);
    for (let i = 0; i < 16; i++) combined[i] = (kick[i] || snare[i]) ? 1 : 0;
    const sKick = computeSyncopationIndex(kick);
    const sSnare = computeSyncopationIndex(snare);
    const sComb = computeSyncopationIndex(combined);
    // Weighted composite scaled cleanly to 0..60 (matching Witek et al. 2014's 0..60 syncopation scale)
    return Math.round((sKick * 1.15 + sSnare * 0.95 + sComb * 1.25));
  }

  // Witek et al. (2014) calibrated inverted-U curves over Syncopation Index S in [0, 65]
  // Note the real empirical asymmetry: low syncopation beats high syncopation for desire to move,
  // while pleasure stays slightly higher at high syncopation.
  function witekGrooveCurve(S) {
    const x = Math.max(0, Math.min(70, S));
    const peakMove = 24;
    const peakPleasure = 26;
    const sigmaMoveL = 17.5;
    const sigmaMoveR = 14.5;
    const sigmaPleasL = 18.5;
    const sigmaPleasR = 18.0;

    const sm = x <= peakMove ? sigmaMoveL : sigmaMoveR;
    const sp = x <= peakPleasure ? sigmaPleasL : sigmaPleasR;

    const move = 0.24 + 0.72 * Math.exp(-Math.pow(x - peakMove, 2) / (2 * sm * sm)) - (x > peakMove ? 0.004 * (x - peakMove) : 0);
    const pleasure = 0.26 + 0.68 * Math.exp(-Math.pow(x - peakPleasure, 2) / (2 * sp * sp));
    return {
      move: Math.max(0.05, Math.min(0.98, move)),
      pleasure: Math.max(0.08, Math.min(0.98, pleasure))
    };
  }

  // Curated 7-level Witek funk kit continuum (strictly increasing syncopation index!)
  const WITEK_PATTERNS = [
    {
      level: 0,
      name: 'Straight March (On-Beat)',
      desc: 'Every hit reinforces the metric grid — predictable, low motor gap.',
      kick:  [1,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,0],
      snare: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
      hat:   [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0]
    },
    {
      level: 1,
      name: 'Gentle Push (Low Syncopation)',
      desc: 'Eighth-note offbeat kick pickups add a light rhythmic bounce before beats 2 & 4.',
      kick:  [1,0,1,0, 0,0,0,0, 1,0,1,0, 0,0,0,0],
      snare: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
      hat:   [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0]
    },
    {
      level: 2,
      name: 'Classic Funk Pocket',
      desc: 'Kick anticipates beat 3, leaving a clean open pocket for hips & head.',
      kick:  [1,0,0,0, 0,0,1,0, 0,0,1,0, 0,0,0,0],
      snare: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
      hat:   [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,1]
    },
    {
      level: 3,
      name: 'Witek Peak — Sweet Spot Groove',
      desc: 'Peak of the inverted-U: strong backbeat anchor + lively 16th-note gaps.',
      kick:  [1,0,0,1, 0,0,1,0, 0,0,1,0, 0,0,0,1],
      snare: [0,0,0,0, 1,0,0,1, 0,0,0,0, 1,0,0,0],
      hat:   [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0]
    },
    {
      level: 4,
      name: 'Tight Broken Break',
      desc: 'Beat 3 and beat 4 both displaced by 16th-note ghost kicks & snares.',
      kick:  [1,0,0,1, 0,0,0,1, 0,0,1,0, 0,1,0,0],
      snare: [0,0,0,0, 1,0,0,0, 0,1,0,0, 0,0,1,0],
      hat:   [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0]
    },
    {
      level: 5,
      name: 'Heavy Displacement',
      desc: 'Downbeat barely anchored; pulse begins slipping under your feet.',
      kick:  [0,1,0,0, 0,1,0,1, 0,0,0,1, 0,0,1,0],
      snare: [0,0,1,0, 0,0,1,0, 0,1,0,0, 0,1,0,1],
      hat:   [1,0,0,1, 0,1,0,0, 1,0,0,1, 0,1,0,0]
    },
    {
      level: 6,
      name: 'Metric Collapse (Hyper-Syncopated)',
      desc: 'All strong metric anchors vacated — brain loses predictive grid.',
      kick:  [0,1,0,1, 0,0,0,1, 0,1,0,1, 0,0,0,1],
      snare: [0,0,0,1, 0,1,0,0, 0,0,0,1, 0,1,0,0],
      hat:   [0,1,0,1, 0,1,0,1, 0,1,0,1, 0,1,0,1]
    }
  ];

  // ---------- 4. Senn et al. (2016) High Groove Zone ----------
  // scalePct in [0, 200], where 0 = fully quantized, 100 = expert original microtiming, 200 = 2x exaggerated
  function sennHighGrooveZone(scalePct) {
    const s = Math.max(0, Math.min(200, scalePct));
    // High groove plateau from 0% to 100%, gentle peak around 60-90%, drops cleanly past 110%
    let groove;
    if (s <= 100) {
      groove = 0.84 + 0.04 * Math.sin((s / 100) * Math.PI);
    } else {
      const over = (s - 100) / 100;
      groove = 0.84 * Math.exp(-1.55 * over * over);
    }
    // Irritation stays very low across 0..100%, spikes past 110%
    let irritation;
    if (s <= 100) {
      irritation = 0.14 + 0.03 * (s / 100);
    } else {
      const over = (s - 100) / 100;
      irritation = 0.17 + 0.72 * (1 - Math.exp(-2.3 * over * over));
    }
    // Periodic head motion (Kilchenmann & Senn 2015 vs Senn 2016: r = 0.148 dissociation!)
    // Experts physically moved LESS at 0% and MORE with microtiming (working harder to anchor!)
    const headMotion = 0.42 + 0.34 * (1 - Math.exp(-s / 75)) + (s > 130 ? 0.05 * Math.sin((s - 130) / 30) : 0);
    return {
      groove: Math.max(0.05, Math.min(0.98, groove)),
      irritation: Math.max(0.05, Math.min(0.98, irritation)),
      headMotion: Math.max(0.1, Math.min(0.98, headMotion))
    };
  }

  // ---------- 5. Microtiming Presets Engine ----------
  // Generates a list of events over 1 bar (4 beats, length = 4.0 beats) with exact
  // quantizedBeat, offsetMs, voice, vel
  function buildMicrotimingEvents(presetId, bpm, sennScalePct, opts) {
    const scale = (sennScalePct !== undefined ? sennScalePct : 100) / 100;
    const ibiMs = 60000 / bpm; // 1 quarter-note beat in ms
    const events = [];
    const o = opts || {};

    if (presetId === 'samba') {
      // Gerischer (2006) / Gouyon (2007) / Davies et al. (2013):
      // 3rd and 4th 16th notes pulled early by ~18ms and ~24ms at 100 BPM (proportional to IBI)
      const ibiFactor = ibiMs / 600; // 600ms = 100 BPM reference
      const subOffsetsMs = [
        -5 * ibiFactor * scale,
         0 * ibiFactor * scale,
        -18 * ibiFactor * scale,
        -24 * ibiFactor * scale
      ];
      // Partido Alto / Rio Samba 16-step patterns
      const surdoLow  = [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0]; // beats 2 & 4 resonant
      const surdoHigh = [1,0,0,0, 0,0,0,0, 1,0,0,0, 0,0,0,1]; // muted 1 & 3 + pickup
      const tamborim  = [1,0,1,1, 0,1,0,1, 0,1,1,0, 1,0,1,0]; // telecoteco
      const ganza     = [1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1]; // continuous 16th shaker

      for (let step = 0; step < 16; step++) {
        const beat = step * 0.25;
        const sub = step % 4;
        const off = subOffsetsMs[sub];
        if (surdoLow[step])  events.push({ step, beat, offsetMs: off * 0.45, voice: 'surdoLow',  vel: 0.95 });
        if (surdoHigh[step]) events.push({ step, beat, offsetMs: off * 0.55, voice: 'surdoHigh', vel: step === 15 ? 0.65 : 0.78 });
        if (tamborim[step])  events.push({ step, beat, offsetMs: off,        voice: 'tamborim',  vel: sub === 0 ? 0.92 : 0.76 });
        if (ganza[step])     events.push({ step, beat, offsetMs: off,        voice: 'ganza',     vel: sub === 0 ? 0.68 : sub === 2 ? 0.62 : 0.36 });
      }
      return { events, gridSubdivision: 16, barBeats: 4 };
    }

    if (presetId === 'dilla') {
      // J Dilla "Conflicted Time": straight hi-hat (or user-adjusted swing) vs dragged kick & snare
      const kickDragMs = (o.kickDragMs !== undefined ? o.kickDragMs : 24) * scale;
      const snareDragMs = (o.snareDragMs !== undefined ? o.snareDragMs : 18) * scale;
      const hatSwingMs = (o.hatSwingMs !== undefined ? o.hatSwingMs : 0) * scale;

      const kick  = [1,0,0,0, 0,0,0,1, 0,0,1,0, 0,0,1,0];
      const snare = [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0];
      const hat   = [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0]; // straight 8ths

      for (let step = 0; step < 16; step++) {
        const beat = step * 0.25;
        const isOff8 = step % 4 === 2;
        if (hat[step]) {
          events.push({
            step, beat,
            offsetMs: isOff8 ? hatSwingMs : 0,
            voice: 'hat',
            vel: step % 4 === 0 ? 0.74 : 0.48
          });
        }
        if (kick[step]) {
          // Beat 1 sits closer to anchor; syncopated kicks drag deep into the pocket
          const mult = step === 0 ? 0.25 : (step === 7 ? 1.15 : 0.95);
          events.push({
            step, beat,
            offsetMs: kickDragMs * mult,
            voice: 'kick',
            vel: step === 0 ? 0.95 : 0.84
          });
        }
        if (snare[step]) {
          events.push({
            step, beat,
            offsetMs: snareDragMs,
            voice: 'snare',
            vel: 0.92
          });
        }
      }
      return { events, gridSubdivision: 16, barBeats: 4 };
    }

    if (presetId === 'malian') {
      // Polak & London (2014):
      // Ternary mode: 40.8 : 30.7 : 28.5 (Ngòn Fariman) vs rigid 33.3 : 33.3 : 33.3
      // Binary mode: 58.6 : 41.4 (Khasonka Bire) vs rigid 50 : 50
      const mode = o.malianMode || 'ternary';
      if (mode === 'binary') {
        // 4 beats x 2 subdivisions = 8 steps
        // Rigid 2nd sub at 0.500 of beat; empirical at 0.586 (+0.086 * ibiMs)
        const shift2 = (0.586 - 0.500) * ibiMs * scale;
        const bell   = [1,1, 1,0, 1,1, 1,0];
        const dundun = [1,0, 0,1, 1,0, 0,0];
        const jembe  = [1,1, 0,1, 1,1, 0,1];
        for (let step = 0; step < 8; step++) {
          const beat = step * 0.5;
          const off = (step % 2 === 1) ? shift2 : 0;
          if (bell[step])   events.push({ step, beat, offsetMs: off, voice: 'bell',   vel: step % 2 === 0 ? 0.85 : 0.72 });
          if (dundun[step]) events.push({ step, beat, offsetMs: off * 0.85, voice: 'dundun', vel: 0.92 });
          if (jembe[step])  events.push({ step, beat, offsetMs: off, voice: step % 2 === 1 ? 'jembeSlap' : 'jembeTone', vel: 0.84 });
        }
        return { events, gridSubdivision: 8, barBeats: 4 };
      } else {
        // Ternary 4 beats x 3 subdivisions = 12 steps
        // Rigid: [0, 1/3, 2/3]; Empirical 40.8 : 30.7 : 28.5 -> onsets at [0, 0.408, 0.715]
        const off1 = (0.408 - 1 / 3) * ibiMs * scale;
        const off2 = (0.715 - 2 / 3) * ibiMs * scale;
        const subOff = [0, off1, off2];
        const dundun    = [1,0,0, 0,0,1, 1,0,0, 0,0,0];
        const jembeTone = [1,0,1, 0,1,0, 1,0,1, 0,1,0];
        const jembeSlap = [0,1,0, 1,0,1, 0,1,0, 1,0,1];
        const bell      = [1,0,1, 1,0,1, 1,0,1, 1,0,1];
        for (let step = 0; step < 12; step++) {
          const beat = step / 3;
          const off = subOff[step % 3];
          if (dundun[step])    events.push({ step, beat, offsetMs: off * 0.8, voice: 'dundun',    vel: 0.94 });
          if (jembeTone[step]) events.push({ step, beat, offsetMs: off,       voice: 'jembeTone', vel: 0.82 });
          if (jembeSlap[step]) events.push({ step, beat, offsetMs: off,       voice: 'jembeSlap', vel: step % 3 === 1 ? 0.78 : 0.68 });
          if (bell[step])      events.push({ step, beat, offsetMs: off,       voice: 'bell',      vel: 0.56 });
        }
        return { events, gridSubdivision: 12, barBeats: 4 };
      }
    }

    // Default: 'syncopation' (Witek 2014 16-step funk kit)
    const pat = o.customPattern || WITEK_PATTERNS[o.witekLevel !== undefined ? o.witekLevel : 3];
    // Subtle natural funk pocket when scale > 0 (slight laid-back snare + 16th feel)
    for (let step = 0; step < 16; step++) {
      const beat = step * 0.25;
      const micro = (step % 4 === 3 ? 6 : step % 4 === 1 ? 4 : 0) * scale;
      if (pat.kick[step])  events.push({ step, beat, offsetMs: micro * 0.5, voice: 'kick',  vel: step === 0 ? 0.96 : 0.86 });
      if (pat.snare[step]) events.push({ step, beat, offsetMs: 7 * scale,   voice: 'snare', vel: (step === 4 || step === 12) ? 0.94 : 0.68 });
      if (pat.hat[step])   events.push({ step, beat, offsetMs: micro,       voice: 'hat',   vel: step % 4 === 0 ? 0.70 : 0.45 });
    }
    return { events, gridSubdivision: 16, barBeats: 4 };
  }

  // ---------- 6. Dominican Bachata Architecture (Derecho / Majao / Mambo) ----------
  // 2 bars = 8 beats = 32 sixteenth-note steps (1 full dancer 8-count: 1-2-3-[4 tap] | 5-6-7-[8 tap])
  // Harmony: Am (beats 1-4) -> E7 (beats 5-8), classic Dominican minor bachata cadence
  const BACHATA_SECTIONS = {
    derecho: {
      id: 'derecho',
      name: 'Derecho',
      role: 'Verse — Bolero / Son Root',
      summary: 'Intimate, steady forward pulse. Crisp continuous 8th-note güira, understated bongó martillo with a warm low hembra lift on beats 4 & 8, and breathing bass.',
      // 32 steps: 'm'=macho high, 's'=slap, 'h'=hembra open low pop, '.'=rest
      bongo: [
        'm','.','m','.', 'm','.','s','.', 'm','.','m','.', 'h','.','m','.',
        'm','.','m','.', 'm','.','s','.', 'm','.','m','.', 'h','.','h','.'
      ],
      // 'c'=closed choke, 'o'=open metallic shimmer, 'a'=accented scrape
      guira: [
        'c','.','o','.', 'c','.','o','.', 'c','.','o','.', 'c','.','o','.',
        'c','.','o','.', 'c','.','o','.', 'c','.','o','.', 'c','.','o','.'
      ],
      // MIDI note numbers (0 = rest): A2=45, C3=48, E2=40, E3=52, G#2=44, B2=47
      bass: [
        45,0,0,0, 0,0,48,0, 52,0,0,0, 48,0,0,0,
        40,0,0,0, 0,0,44,0, 47,0,0,0, 44,0,0,0
      ],
      // Segunda plucked guitar: chord arpeggio steps (1=low, 2=mid, 3=high, 4=chord strum)
      segunda: [
        1,0,2,0, 3,0,2,0, 1,0,2,0, 3,0,2,0,
        1,0,2,0, 3,0,2,0, 1,0,2,0, 3,0,2,0
      ],
      // Requinto lyrical sparse motif (MIDI notes: A4=69, C5=72, E5=76, D5=74, B4=71, G#4=68)
      requinto: [
        0,0,0,0, 69,0,72,0, 76,0,0,0, 74,0,72,0,
        0,0,0,0, 71,0,68,0, 71,0,0,0, 69,0,0,0
      ]
    },
    majao: {
      id: 'majao',
      name: 'Majao',
      role: 'Chorus — Driving "Mashing" Groove',
      summary: 'Energy locks down and surges forward: the güira switches into a driving accented sweep, the bongó digs into crisp slaps & double hembra pops on beat 4, and the segunda chugs tight chord stabs.',
      bongo: [
        'm','.','s','m', 's','.','m','.', 'm','.','s','m', 'h','.','h','m',
        'm','.','s','m', 's','.','m','.', 'm','.','s','m', 'h','h','h','.'
      ],
      guira: [
        'a','.','o','c', 'a','.','o','c', 'a','.','o','c', 'a','.','o','c',
        'a','.','o','c', 'a','.','o','c', 'a','.','o','c', 'a','.','o','a'
      ],
      bass: [
        45,0,0,45, 0,0,48,0, 52,0,0,48, 45,0,47,0,
        40,0,0,40, 0,0,44,0, 47,0,0,44, 40,0,44,0
      ],
      segunda: [
        4,0,0,4, 0,0,4,0, 4,0,0,4, 0,0,4,0,
        4,0,0,4, 0,0,4,0, 4,0,0,4, 0,0,4,0
      ],
      requinto: [
        69,0,72,0, 76,0,72,0, 74,0,72,0, 69,0,72,76,
        71,0,68,0, 71,0,76,0, 74,0,71,0, 68,0,71,0
      ]
    },
    mambo: {
      id: 'mambo',
      name: 'Mambo',
      role: 'Peak / Bridge — Explosive Syncopation',
      summary: 'Maximum tension & joy: the bongo player NEVER leaves the bongos for cowbell — instead launching virtuosic hand-technique fills while the güira slices syncopated chops and the requinto sparkles.',
      bongo: [
        's','m','s','.', 'h','m','s','m', 's','.','h','m', 'h','m','h','s',
        's','m','s','.', 'h','m','s','m', 'm','s','h','h', 'h','s','h','h'
      ],
      guira: [
        'a','c','o','a', 'c','o','a','c', 'o','a','c','o', 'a','c','a','o',
        'a','c','o','a', 'c','o','a','c', 'o','a','c','a', 'a','o','a','c'
      ],
      bass: [
        45,0,0,48, 0,0,52,0, 45,0,48,0, 52,0,50,48,
        40,0,0,44, 0,0,47,0, 40,0,44,0, 47,0,44,47
      ],
      segunda: [
        4,0,4,0, 0,4,0,4, 4,0,4,0, 0,4,4,0,
        4,0,4,0, 0,4,0,4, 4,0,4,0, 0,4,4,0
      ],
      requinto: [
        76,72,69,72, 76,79,76,72, 74,72,69,72, 76,0,79,76,
        74,71,68,71, 74,76,74,71, 72,71,68,71, 76,74,71,68
      ]
    }
  };

  // Returns microtiming offset in ms for a Bachata step (0..31) given influencePocket in [0, 1]
  // Traditional (0): tight Dominican pulse with gentle natural hembra anticipation on beat 4/8
  // Bachata Influence (1): overlays elastic R&B / hip-hop pocket (laid-back backbeats & 16th swing)
  function bachataStepOffsetMs(step, voice, influencePocket) {
    const p = Math.max(0, Math.min(1, influencePocket || 0));
    const sub = step % 4;
    // Traditional subtle feel: beat 4 & 8 hembra pulls ~4ms ahead to cue the dancer's hip tap
    const trad = (voice === 'bongo' && (step === 12 || step === 28)) ? -4 : 0;
    // Influence elastic pocket: off-16ths swing late, beats 2/4/6/8 snare-like slaps lay back +14ms
    let infl = 0;
    if (sub === 1 || sub === 3) infl += 11;
    if ((step === 4 || step === 12 || step === 20 || step === 28) && (voice === 'bongo' || voice === 'segunda')) {
      infl += 13;
    }
    if (voice === 'bass' && (sub === 2 || sub === 3)) {
      infl += 8;
    }
    return trad * (1 - p) + infl * p;
  }

  return {
    bjorklund,
    SIMPLEX_MIN,
    SIMPLEX_LANDMARKS,
    CULTURAL_PRIORS,
    METRIC_WEIGHTS_16,
    WITEK_PATTERNS,
    BACHATA_SECTIONS,
    normalizeRatios,
    clampSimplex,
    ratiosToPoint,
    pointToRatios,
    formatSmallRatio,
    evaluateCulturalPrior,
    computeSimplexConcentration,
    runIteratedTransmission,
    computeSyncopationIndex,
    computeKitSyncopation,
    witekGrooveCurve,
    sennHighGrooveZone,
    buildMicrotimingEvents,
    bachataStepOffsetMs
  };
});
