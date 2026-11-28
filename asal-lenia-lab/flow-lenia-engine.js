/**
 * ASAL x Flow Lenia — Pure Zero-Dependency Float64 2D FFT Engine
 *
 * Implements Plantec et al. (2023) Flow Lenia with:
 *  - Exact 2D Radix-2 Cooley-Tukey FFT convolution (64x64 single-creature OR 128x128 Tidepool)
 *  - Universal 12-kernel multi-ring radial bank (identical to Colab GPU asal_search.py)
 *  - Exact 3x3 continuous box-overlap Reintegration Tracking (mass drift ~1e-13 in Float64)
 *  - Full Parameter Localization: 12D genome field P(y,x) advected alongside matter
 *    with 3 mixing modes ('dominant' | 'stochastic' | 'average') + optional coherent patch mutations
 *  - Analytical deterministic dipolar seeding for exact GPU <-> Browser reproducibility
 */

(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.FlowLeniaEngine = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const C = 3;
  const M = 12;
  const BASE_RADIUS = 10.0;
  const DEFAULT_DT = 1.8;
  const THETA_A = 1.5;
  const N_REPULSION = 2.0;
  const SPREAD_S = 0.65;
  const MAX_STEP = 2.4;
  const TOTAL_MASS = 120.0;

  // Identical to KERNEL_BANK in asal_search.py
  const KERNEL_BANK = [
    { src: 0, dst: 0, rel_r: 1.00, rings: [[0.50, 0.15, 1.00]], mu: 0.15, sigma: 0.030 },
    { src: 1, dst: 1, rel_r: 1.00, rings: [[0.50, 0.15, 1.00]], mu: 0.16, sigma: 0.032 },
    { src: 2, dst: 2, rel_r: 1.00, rings: [[0.50, 0.15, 1.00]], mu: 0.14, sigma: 0.028 },
    { src: 0, dst: 0, rel_r: 0.88, rings: [[0.26, 0.11, 1.00], [0.74, 0.12, 0.75]], mu: 0.20, sigma: 0.040 },
    { src: 1, dst: 1, rel_r: 0.92, rings: [[0.30, 0.11, 0.85], [0.76, 0.12, 1.00]], mu: 0.18, sigma: 0.038 },
    { src: 2, dst: 2, rel_r: 0.84, rings: [[0.34, 0.12, 1.00], [0.78, 0.11, 0.65]], mu: 0.22, sigma: 0.042 },
    { src: 0, dst: 1, rel_r: 0.95, rings: [[0.50, 0.16, 1.00]], mu: 0.15, sigma: 0.040 },
    { src: 1, dst: 2, rel_r: 0.95, rings: [[0.50, 0.16, 1.00]], mu: 0.15, sigma: 0.040 },
    { src: 2, dst: 0, rel_r: 0.95, rings: [[0.50, 0.16, 1.00]], mu: 0.15, sigma: 0.040 },
    { src: 1, dst: 0, rel_r: 0.72, rings: [[0.45, 0.17, 1.00]], mu: 0.19, sigma: 0.048 },
    { src: 2, dst: 1, rel_r: 0.72, rings: [[0.45, 0.17, 1.00]], mu: 0.19, sigma: 0.048 },
    { src: 0, dst: 2, rel_r: 0.72, rings: [[0.45, 0.17, 1.00]], mu: 0.19, sigma: 0.048 },
  ];

  const PALETTE = [
    [0.10, 0.88, 1.00], // Bioluminescent Cyan
    [1.00, 0.54, 0.18], // Coral Amber
    [0.78, 0.28, 1.00], // Abyssal Violet
  ];
  const BG_RGB = [0.020, 0.032, 0.068];

  // Distinct species badge colors for Genome-Map X-Ray overlay
  const SPECIES_COLORS = [
    [56, 232, 255],
    [255, 146, 56],
    [198, 86, 255],
    [76, 240, 152],
    [255, 92, 138],
    [255, 224, 92],
    [120, 170, 255],
    [245, 165, 210],
  ];

  // -------------------------------------------------------------------------
  // Fast Radix-2 1D & 2D Complex FFT (power-of-2 sizes, zero allocations)
  // -------------------------------------------------------------------------
  class FFT2D {
    constructor(N) {
      if ((N & (N - 1)) !== 0) throw new Error(`FFT2D size must be power of 2, got ${N}`);
      this.N = N;
      this.bits = Math.round(Math.log2(N));
      this.rev = new Uint32Array(N);
      for (let i = 0; i < N; i++) {
        let r = 0;
        let x = i;
        for (let b = 0; b < this.bits; b++) {
          r = (r << 1) | (x & 1);
          x >>= 1;
        }
        this.rev[i] = r;
      }
      this.cosF = new Float64Array(N >> 1);
      this.sinF = new Float64Array(N >> 1);
      for (let k = 0; k < (N >> 1); k++) {
        const ang = (-2.0 * Math.PI * k) / N;
        this.cosF[k] = Math.cos(ang);
        this.sinF[k] = Math.sin(ang);
      }
      this.rowRe = new Float64Array(N);
      this.rowIm = new Float64Array(N);
      this.tmpRe = new Float64Array(N * N);
      this.tmpIm = new Float64Array(N * N);
    }

    fft1d(re, im, inverse) {
      const N = this.N;
      const rev = this.rev;
      for (let i = 0; i < N; i++) {
        const j = rev[i];
        if (i < j) {
          let t = re[i]; re[i] = re[j]; re[j] = t;
          t = im[i]; im[i] = im[j]; im[j] = t;
        }
      }
      const cosF = this.cosF;
      const sinF = this.sinF;
      const sign = inverse ? -1.0 : 1.0;

      for (let size = 2; size <= N; size <<= 1) {
        const half = size >> 1;
        const step = N / size;
        for (let i = 0; i < N; i += size) {
          for (let j = 0; j < half; j++) {
            const idx = j * step;
            const wr = cosF[idx];
            const wi = sign * sinF[idx];
            const k1 = i + j;
            const k2 = k1 + half;
            const tr = wr * re[k2] - wi * im[k2];
            const ti = wr * im[k2] + wi * re[k2];
            re[k2] = re[k1] - tr;
            im[k2] = im[k1] - ti;
            re[k1] += tr;
            im[k1] += ti;
          }
        }
      }
      if (inverse) {
        const invN = 1.0 / N;
        for (let i = 0; i < N; i++) {
          re[i] *= invN;
          im[i] *= invN;
        }
      }
    }

    forward2d(srcReal, outRe, outIm) {
      const N = this.N;
      const rowRe = this.rowRe;
      const rowIm = this.rowIm;
      for (let y = 0; y < N; y++) {
        const off = y * N;
        for (let x = 0; x < N; x++) {
          rowRe[x] = srcReal[off + x];
          rowIm[x] = 0.0;
        }
        this.fft1d(rowRe, rowIm, false);
        for (let x = 0; x < N; x++) {
          outRe[off + x] = rowRe[x];
          outIm[off + x] = rowIm[x];
        }
      }
      for (let x = 0; x < N; x++) {
        for (let y = 0; y < N; y++) {
          const idx = y * N + x;
          rowRe[y] = outRe[idx];
          rowIm[y] = outIm[idx];
        }
        this.fft1d(rowRe, rowIm, false);
        for (let y = 0; y < N; y++) {
          const idx = y * N + x;
          outRe[idx] = rowRe[y];
          outIm[idx] = rowIm[y];
        }
      }
    }

    /**
     * Exact paired inverse 2D FFT for TWO Hermitian-symmetric spectra F1 and F2 in ONE transform!
     * Given F1 (real output f1) and F2 (real output f2), IFFT(F1 + i*F2) = f1 + i*f2!
     * Cuts 12 inverse 2D FFTs down to 6 with identical Float64 precision (< 1e-14).
     */
    inverse2dPair(re1, im1, re2, im2, outReal1, outReal2) {
      const N = this.N;
      const sz = N * N;
      const tmpRe = this.tmpRe;
      const tmpIm = this.tmpIm;
      const rowRe = this.rowRe;
      const rowIm = this.rowIm;
      // F = F1 + i*F2 = (re1 - im2) + i*(im1 + re2)
      for (let i = 0; i < sz; i++) {
        tmpRe[i] = re1[i] - im2[i];
        tmpIm[i] = im1[i] + re2[i];
      }
      for (let y = 0; y < N; y++) {
        const off = y * N;
        for (let x = 0; x < N; x++) {
          rowRe[x] = tmpRe[off + x];
          rowIm[x] = tmpIm[off + x];
        }
        this.fft1d(rowRe, rowIm, true);
        for (let x = 0; x < N; x++) {
          tmpRe[off + x] = rowRe[x];
          tmpIm[off + x] = rowIm[x];
        }
      }
      for (let x = 0; x < N; x++) {
        for (let y = 0; y < N; y++) {
          const idx = y * N + x;
          rowRe[y] = tmpRe[idx];
          rowIm[y] = tmpIm[idx];
        }
        this.fft1d(rowRe, rowIm, true);
        for (let y = 0; y < N; y++) {
          const idx = y * N + x;
          outReal1[idx] = rowRe[y];
          outReal2[idx] = rowIm[y];
        }
      }
    }

    inverse2d(inRe, inIm, outReal) {
      const N = this.N;
      const rowRe = this.rowRe;
      const rowIm = this.rowIm;
      const tmpRe = this.tmpRe;
      const tmpIm = this.tmpIm;
      tmpRe.set(inRe);
      tmpIm.set(inIm);
      for (let y = 0; y < N; y++) {
        const off = y * N;
        for (let x = 0; x < N; x++) {
          rowRe[x] = tmpRe[off + x];
          rowIm[x] = tmpIm[off + x];
        }
        this.fft1d(rowRe, rowIm, true);
        for (let x = 0; x < N; x++) {
          tmpRe[off + x] = rowRe[x];
          tmpIm[off + x] = rowIm[x];
        }
      }
      for (let x = 0; x < N; x++) {
        for (let y = 0; y < N; y++) {
          const idx = y * N + x;
          rowRe[y] = tmpRe[idx];
          rowIm[y] = tmpIm[idx];
        }
        this.fft1d(rowRe, rowIm, true);
        for (let y = 0; y < N; y++) {
          outReal[y * N + x] = rowRe[y];
        }
      }
    }
  }

  // Deterministic xoshiro-like PRNG for reproducible stochastic genome mixing
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function overlap1d(mu, k, s) {
    const hi = Math.min(mu + s, k + 0.5);
    const lo = Math.max(mu - s, k - 0.5);
    const d = hi - lo;
    return d > 0 ? d / (2.0 * s) : 0.0;
  }

  class FlowLeniaSim {
    /**
     * @param {Object} opts
     * @param {number} [opts.size=64] Grid width & height (power of 2: 64 or 128)
     * @param {boolean} [opts.localized=false] True for multi-species localized P(y,x), false for fast uniform P
     * @param {string} [opts.mixingMode='stochastic'] 'dominant' | 'stochastic' | 'average'
     * @param {number} [opts.dt=1.6]
     * @param {number} [opts.seed=42]
     */
    constructor(opts = {}) {
      this.N = opts.size || 64;
      this.size = this.N * this.N;
      this.localized = Boolean(opts.localized);
      this.mixingMode = opts.mixingMode || 'stochastic';
      this.dt = opts.dt != null ? opts.dt : DEFAULT_DT;
      this.mutationProb = opts.mutationProb || 0.0;
      this.mutationScale = opts.mutationScale || 0.14;
      this.rng = mulberry32(opts.seed || 42);

      this.fft = new FFT2D(this.N);
      this.A = [new Float64Array(this.size), new Float64Array(this.size), new Float64Array(this.size)];
      this.newA = [new Float64Array(this.size), new Float64Array(this.size), new Float64Array(this.size)];
      this.U = [new Float64Array(this.size), new Float64Array(this.size), new Float64Array(this.size)];
      this.Asum = new Float64Array(this.size);
      this.alpha = new Float64Array(this.size);
      this.dAy = new Float64Array(this.size);
      this.dAx = new Float64Array(this.size);
      this.dUy = new Float64Array(this.size);
      this.dUx = new Float64Array(this.size);

      this.uniformP = new Float64Array(M);
      if (this.localized) {
        this.P = new Float64Array(this.size * M);
        this.newP = new Float64Array(this.size * M);
        this.sid = new Int16Array(this.size).fill(-1);
        this.newSid = new Int16Array(this.size).fill(-1);
        this.scoreBuf = new Float64Array(this.size);
        this.massInBuf = new Float64Array(this.size);
      }

      // Reusable FFT buffers (paired for 2x faster inverse FFT)
      this.aRe = [new Float64Array(this.size), new Float64Array(this.size), new Float64Array(this.size)];
      this.aIm = [new Float64Array(this.size), new Float64Array(this.size), new Float64Array(this.size)];
      this.prodRe1 = new Float64Array(this.size);
      this.prodIm1 = new Float64Array(this.size);
      this.prodRe2 = new Float64Array(this.size);
      this.prodIm2 = new Float64Array(this.size);
      this.convBuf1 = new Float64Array(this.size);
      this.convBuf2 = new Float64Array(this.size);
      this._wys = new Float64Array(3);
      this._wxs = new Float64Array(3);

      // Precompute universal 12 kernel FFTs for this grid size
      this.kernelRe = [];
      this.kernelIm = [];
      this._buildKernelFFTs();

      // Precompute circular COM trigonometry
      this.sinT = new Float64Array(this.N);
      this.cosT = new Float64Array(this.N);
      for (let i = 0; i < this.N; i++) {
        const ang = (2.0 * Math.PI * i) / this.N;
        this.sinT[i] = Math.sin(ang);
        this.cosT[i] = Math.cos(ang);
      }

      this.stepCount = 0;
      this.initialMass = 0.0;
      this.prevCom = null;
      this.sumDy = 0.0;
      this.sumDx = 0.0;
      this.pathLen = 0.0;
      this.trail = [];
    }

    _buildKernelFFTs() {
      const N = this.N;
      const half = N / 2;
      const kSpace = new Float64Array(this.size);
      for (let m = 0; m < M; m++) {
        const spec = KERNEL_BANK[m];
        const R = Math.max(3.0, spec.rel_r * BASE_RADIUS);
        let sum = 0.0;
        for (let y = 0; y < N; y++) {
          const fy = y < half ? y : y - N;
          const off = y * N;
          for (let x = 0; x < N; x++) {
            const fx = x < half ? x : x - N;
            const dist = Math.hypot(fy, fx) / R;
            let v = 0.0;
            if (dist <= 1.0) {
              for (let r = 0; r < spec.rings.length; r++) {
                const [rc, rw, rh] = spec.rings[r];
                const d = (dist - rc) / rw;
                v += rh * Math.exp(-0.5 * d * d);
              }
            }
            kSpace[off + x] = v;
            sum += v;
          }
        }
        if (sum > 0) {
          for (let i = 0; i < this.size; i++) kSpace[i] /= sum;
        }
        const re = new Float64Array(this.size);
        const im = new Float64Array(this.size);
        this.fft.forward2d(kSpace, re, im);
        this.kernelRe.push(re);
        this.kernelIm.push(im);
      }
    }

    clear() {
      for (let c = 0; c < C; c++) this.A[c].fill(0.0);
      if (this.localized) {
        this.P.fill(0.0);
        this.sid.fill(-1);
      }
      this.stepCount = 0;
      this.initialMass = 0.0;
      this.prevCom = null;
      this.sumDy = 0.0;
      this.sumDx = 0.0;
      this.pathLen = 0.0;
      this.trail = [];
    }

    /**
     * Deterministic 3-lobe dipolar seed identical to make_deterministic_seed in asal_search.py!
     */
    seedDeterministicSingle(Pvec, ratios, cy = null, cx = null, speciesIdx = 0, additive = false) {
      const N = this.N;
      if (!additive) this.clear();
      const centerY = cy != null ? cy : N / 2.0;
      const centerX = cx != null ? cx : N / 2.0;

      const lobes = [
        [centerY + 0.0, centerX - 4.5, 9.5, [0.76, 0.12, 0.12]],
        [centerY + 0.0, centerX + 4.5, 9.5, [0.12, 0.76, 0.12]],
        [centerY - 4.0, centerX + 0.5, 9.0, [0.12, 0.12, 0.76]],
      ];

      const tmp = [new Float64Array(this.size), new Float64Array(this.size), new Float64Array(this.size)];
      let mass = 0.0;

      for (let y = 0; y < N; y++) {
        for (let x = 0; x < N; x++) {
          const idx = y * N + x;
          // Local coordinates relative to center (for parity at 64x64 center=(32,32))
          const lx_ref = x - centerX + 32.0;
          const ly_ref = y - centerY + 32.0;
          for (let l = 0; l < 3; l++) {
            const [ly, lx, rad, wts] = lobes[l];
            let dy = y - ly;
            let dx = x - lx;
            if (dy > N * 0.5) dy -= N;
            else if (dy < -N * 0.5) dy += N;
            if (dx > N * 0.5) dx -= N;
            else if (dx < -N * 0.5) dx += N;
            const d2 = (dy * dy + dx * dx) / (rad * rad);
            if (d2 < 1.0) {
              const env = 1.0 - d2;
              for (let c = 0; c < C; c++) {
                const tex =
                  0.65 +
                  0.35 *
                    Math.sin(0.73 * lx_ref + 1.19 * ly_ref + 2.1 * c) *
                    Math.cos(0.91 * lx_ref - 0.57 * ly_ref - 0.8 * c);
                tmp[c][idx] += wts[c] * env * tex;
              }
            }
          }
          for (let c = 0; c < C; c++) {
            tmp[c][idx] *= ratios[c];
            mass += tmp[c][idx];
          }
        }
      }

      const scale = mass > 1e-12 ? TOTAL_MASS / mass : 0.0;
      for (let i = 0; i < this.size; i++) {
        const added = (tmp[0][i] + tmp[1][i] + tmp[2][i]) * scale;
        if (added > 0.0) {
          for (let c = 0; c < C; c++) this.A[c][i] += tmp[c][i] * scale;
          if (this.localized) {
            const base = i * M;
            for (let m = 0; m < M; m++) this.P[base + m] = Pvec[m];
            this.sid[i] = speciesIdx;
          }
        }
      }
      if (!this.localized) {
        for (let m = 0; m < M; m++) this.uniformP[m] = Pvec[m];
      }
      this.initialMass = this.totalMass();
      if (!additive) {
        const com = this.circularComAndConc();
        this.prevCom = [com.cy, com.cx];
        this.trail = [[com.cy, com.cx]];
      }
    }

    totalMass() {
      let s = 0.0;
      const sz = this.size;
      const A0 = this.A[0], A1 = this.A[1], A2 = this.A[2];
      for (let i = 0; i < sz; i++) s += A0[i] + A1[i] + A2[i];
      return s;
    }

    _sobel(field, outY, outX) {
      const N = this.N;
      const mask = N - 1;
      for (let y = 0; y < N; y++) {
        const ym = ((y - 1) & mask) * N;
        const y0 = y * N;
        const yp = ((y + 1) & mask) * N;
        for (let x = 0; x < N; x++) {
          const xm = (x - 1) & mask;
          const xp = (x + 1) & mask;
          const ul = field[ym + xm], up = field[ym + x], ur = field[ym + xp];
          const lt = field[y0 + xm],                     rt = field[y0 + xp];
          const dl = field[yp + xm], dn = field[yp + x], dr = field[yp + xp];
          outX[y0 + x] = (2.0 * (rt - lt) + (ur - ul) + (dr - dl)) * 0.125;
          outY[y0 + x] = (2.0 * (dn - up) + (dl - ul) + (dr - ur)) * 0.125;
        }
      }
    }

    step() {
      const N = this.N;
      const mask = N - 1;
      const sz = this.size;

      // 1. Forward 2D FFT of each channel
      for (let c = 0; c < C; c++) {
        this.fft.forward2d(this.A[c], this.aRe[c], this.aIm[c]);
        this.U[c].fill(0.0);
      }

      // 2. Affinity map U via 12 universal kernels (6 paired complex IFFTs = 2x faster, exact Float64!)
      const prodRe1 = this.prodRe1, prodIm1 = this.prodIm1;
      const prodRe2 = this.prodRe2, prodIm2 = this.prodIm2;
      const conv1 = this.convBuf1, conv2 = this.convBuf2;

      for (let m = 0; m < M; m += 2) {
        const sp1 = KERNEL_BANK[m];
        const sp2 = KERNEL_BANK[m + 1];
        const sRe1 = this.aRe[sp1.src], sIm1 = this.aIm[sp1.src];
        const kRe1 = this.kernelRe[m], kIm1 = this.kernelIm[m];
        const sRe2 = this.aRe[sp2.src], sIm2 = this.aIm[sp2.src];
        const kRe2 = this.kernelRe[m + 1], kIm2 = this.kernelIm[m + 1];

        for (let i = 0; i < sz; i++) {
          prodRe1[i] = sRe1[i] * kRe1[i] - sIm1[i] * kIm1[i];
          prodIm1[i] = sRe1[i] * kIm1[i] + sIm1[i] * kRe1[i];
          prodRe2[i] = sRe2[i] * kRe2[i] - sIm2[i] * kIm2[i];
          prodIm2[i] = sRe2[i] * kIm2[i] + sIm2[i] * kRe2[i];
        }
        this.fft.inverse2dPair(prodRe1, prodIm1, prodRe2, prodIm2, conv1, conv2);

        const dstU1 = this.U[sp1.dst];
        const mu1 = sp1.mu, inv1 = -0.5 / (sp1.sigma * sp1.sigma);
        const dstU2 = this.U[sp2.dst];
        const mu2 = sp2.mu, inv2 = -0.5 / (sp2.sigma * sp2.sigma);

        if (this.localized) {
          const P = this.P;
          for (let i = 0; i < sz; i++) {
            const base = i * M;
            const d1 = conv1[i] - mu1;
            dstU1[i] += P[base + m] * (2.0 * Math.exp(d1 * d1 * inv1) - 1.0);
            const d2 = conv2[i] - mu2;
            dstU2[i] += P[base + m + 1] * (2.0 * Math.exp(d2 * d2 * inv2) - 1.0);
          }
        } else {
          const pm1 = this.uniformP[m];
          const pm2 = this.uniformP[m + 1];
          if (Math.abs(pm1) > 1e-12) {
            for (let i = 0; i < sz; i++) {
              const d1 = conv1[i] - mu1;
              dstU1[i] += pm1 * (2.0 * Math.exp(d1 * d1 * inv1) - 1.0);
            }
          }
          if (Math.abs(pm2) > 1e-12) {
            for (let i = 0; i < sz; i++) {
              const d2 = conv2[i] - mu2;
              dstU2[i] += pm2 * (2.0 * Math.exp(d2 * d2 * inv2) - 1.0);
            }
          }
        }
      }

      // 3. Total mass & density-gated repulsion alpha
      const A0 = this.A[0], A1 = this.A[1], A2 = this.A[2];
      const Asum = this.Asum;
      const alpha = this.alpha;
      const invTheta = 1.0 / THETA_A;
      for (let i = 0; i < sz; i++) {
        const s = A0[i] + A1[i] + A2[i];
        Asum[i] = s;
        const ratio = s * invTheta;
        const a = ratio * ratio; // N_REPULSION = 2.0
        alpha[i] = a > 1.0 ? 1.0 : a;
      }
      this._sobel(Asum, this.dAy, this.dAx);

      // Prepare RT accumulation buffers
      for (let c = 0; c < C; c++) this.newA[c].fill(0.0);
      if (this.localized) {
        if (this.mixingMode === 'average') {
          this.newP.fill(0.0);
          this.massInBuf.fill(0.0);
          this.scoreBuf.fill(-1.0);
          this.newSid.set(this.sid);
        } else {
          this.newP.set(this.P);
          this.newSid.set(this.sid);
          this.scoreBuf.fill(this.mixingMode === 'dominant' ? -1.0 : -1e30);
        }
      }

      const dt = this.dt;
      const dAy = this.dAy, dAx = this.dAx;
      const dUy = this.dUy, dUx = this.dUx;
      const s = SPREAD_S;

      // 4. Per-channel flow + exact 3x3 Reintegration Tracking (+ localized genome advection)
      for (let c = 0; c < C; c++) {
        this._sobel(this.U[c], dUy, dUx);
        const Ac = this.A[c];
        const newAc = this.newA[c];

        for (let y = 0; y < N; y++) {
          const rowOff = y * N;
          for (let x = 0; x < N; x++) {
            const idx = rowOff + x;
            const mass = Ac[idx];
            if (mass <= 0.0) continue;

            const al = alpha[idx];
            const oneMinus = 1.0 - al;
            let sy = dt * (oneMinus * dUy[idx] - al * dAy[idx]);
            let sx = dt * (oneMinus * dUx[idx] - al * dAx[idx]);
            const spd = Math.sqrt(sy * sy + sx * sx + 1e-12);
            if (spd > MAX_STEP) {
              const sc = MAX_STEP / spd;
              sy *= sc;
              sx *= sc;
            }

            const muY = y + sy;
            const muX = x + sx;
            const baseY = Math.floor(muY + 0.5);
            const baseX = Math.floor(muX + 0.5);

            const wys = this._wys;
            const wxs = this._wxs;
            wys[0] = overlap1d(muY, baseY - 1, s);
            wys[1] = overlap1d(muY, baseY, s);
            wys[2] = overlap1d(muY, baseY + 1, s);
            wxs[0] = overlap1d(muX, baseX - 1, s);
            wxs[1] = overlap1d(muX, baseX, s);
            wxs[2] = overlap1d(muX, baseX + 1, s);

            for (let iy = 0; iy < 3; iy++) {
              const wy = wys[iy];
              if (wy <= 0.0) continue;
              const dstY = (baseY + iy - 1) & mask;
              const dstRow = dstY * N;
              for (let ix = 0; ix < 3; ix++) {
                const wx = wxs[ix];
                if (wx <= 0.0) continue;
                const flux = mass * wy * wx;
                if (flux <= 0.0) continue;
                const dstIdx = dstRow + ((baseX + ix - 1) & mask);
                newAc[dstIdx] += flux;

                if (this.localized && flux > 1e-12) {
                  if (this.mixingMode === 'average') {
                    this.massInBuf[dstIdx] += flux;
                    const srcBase = idx * M;
                    const dstBase = dstIdx * M;
                    for (let m = 0; m < M; m++) {
                      this.newP[dstBase + m] += flux * this.P[srcBase + m];
                    }
                    if (flux > this.scoreBuf[dstIdx]) {
                      this.scoreBuf[dstIdx] = flux;
                      this.newSid[dstIdx] = this.sid[idx];
                    }
                  } else if (this.mixingMode === 'dominant') {
                    if (flux > this.scoreBuf[dstIdx]) {
                      this.scoreBuf[dstIdx] = flux;
                      const srcBase = idx * M;
                      const dstBase = dstIdx * M;
                      for (let m = 0; m < M; m++) this.newP[dstBase + m] = this.P[srcBase + m];
                      this.newSid[dstIdx] = this.sid[idx];
                    }
                  } else {
                    // Stochastic proportional selection (Gumbel-max trick)
                    const u = Math.max(1e-12, Math.min(1.0 - 1e-12, this.rng()));
                    const score = Math.log(flux) - Math.log(-Math.log(u));
                    if (score > this.scoreBuf[dstIdx]) {
                      this.scoreBuf[dstIdx] = score;
                      const srcBase = idx * M;
                      const dstBase = dstIdx * M;
                      for (let m = 0; m < M; m++) this.newP[dstBase + m] = this.P[srcBase + m];
                      this.newSid[dstIdx] = this.sid[idx];
                    }
                  }
                }
              }
            }
          }
        }
      }

      // Swap A <-> newA
      const tmpA = this.A;
      this.A = this.newA;
      this.newA = tmpA;

      if (this.localized) {
        if (this.mixingMode === 'average') {
          for (let i = 0; i < sz; i++) {
            const mi = this.massInBuf[i];
            if (mi > 1e-12) {
              const inv = 1.0 / mi;
              const base = i * M;
              for (let m = 0; m < M; m++) this.newP[base + m] *= inv;
            } else {
              const base = i * M;
              for (let m = 0; m < M; m++) this.newP[base + m] = this.P[base + m];
            }
          }
        }
        const tmpP = this.P;
        this.P = this.newP;
        this.newP = tmpP;
        const tmpS = this.sid;
        this.sid = this.newSid;
        this.newSid = tmpS;

        // Optional coherent patch mutation (Plantec et al. evolutionary Flow Lenia)
        if (this.mutationProb > 0.0 && this.rng() < this.mutationProb) {
          this._applyPatchMutation();
        }
      }

      this.stepCount++;

      // Track unwrapped COM trajectory for single-specimen analysis
      if (!this.localized && this.stepCount % 4 === 0) {
        const com = this.circularComAndConc();
        if (this.prevCom) {
          let dy = com.cy - this.prevCom[0];
          let dx = com.cx - this.prevCom[1];
          if (dy > N * 0.5) dy -= N;
          else if (dy < -N * 0.5) dy += N;
          if (dx > N * 0.5) dx -= N;
          else if (dx < -N * 0.5) dx += N;
          this.sumDy += dy;
          this.sumDx += dx;
          this.pathLen += Math.hypot(dy, dx);
        }
        this.prevCom = [com.cy, com.cx];
        this.trail.push([com.cy, com.cx]);
        if (this.trail.length > 90) this.trail.shift();
      }
    }

    _applyPatchMutation() {
      const N = this.N;
      const mask = N - 1;
      // Pick a random active cell with mass > 0.1
      for (let tries = 0; tries < 25; tries++) {
        const idx = Math.floor(this.rng() * this.size);
        const m = this.A[0][idx] + this.A[1][idx] + this.A[2][idx];
        if (m > 0.12) {
          const cy = Math.floor(idx / N);
          const cx = idx % N;
          const delta = new Float64Array(M);
          for (let k = 0; k < M; k++) {
            // Box-Muller approximate normal
            const u1 = Math.max(1e-9, this.rng());
            const u2 = this.rng();
            delta[k] = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2) * this.mutationScale;
          }
          const rad = 4;
          for (let dy = -rad; dy <= rad; dy++) {
            for (let dx = -rad; dx <= rad; dx++) {
              if (dy * dy + dx * dx > rad * rad) continue;
              const ny = (cy + dy) & mask;
              const nx = (cx + dx) & mask;
              const nIdx = ny * N + nx;
              if (this.A[0][nIdx] + this.A[1][nIdx] + this.A[2][nIdx] > 0.05) {
                const base = nIdx * M;
                for (let k = 0; k < M; k++) {
                  this.P[base + k] = Math.max(-1.5, Math.min(1.5, this.P[base + k] + delta[k]));
                }
              }
            }
          }
          return;
        }
      }
    }

    circularComAndConc() {
      const N = this.N;
      const A0 = this.A[0], A1 = this.A[1], A2 = this.A[2];
      let total = 0.0;
      let sy = 0.0, cy_c = 0.0, sx = 0.0, cx_c = 0.0;
      const sinT = this.sinT, cosT = this.cosT;

      for (let y = 0; y < N; y++) {
        let rowM = 0.0;
        const off = y * N;
        for (let x = 0; x < N; x++) {
          const m = A0[off + x] + A1[off + x] + A2[off + x];
          rowM += m;
          sx += m * sinT[x];
          cx_c += m * cosT[x];
        }
        sy += rowM * sinT[y];
        cy_c += rowM * cosT[y];
        total += rowM;
      }
      if (total < 1e-12) return { cy: N / 2, cx: N / 2, conc: 0.0, total: 0.0 };
      sy /= total; cy_c /= total;
      sx /= total; cx_c /= total;
      const conc = 0.5 * (Math.hypot(sy, cy_c) + Math.hypot(sx, cx_c));
      let angY = Math.atan2(sy, cy_c);
      if (angY < 0) angY += 2.0 * Math.PI;
      let angX = Math.atan2(sx, cx_c);
      if (angX < 0) angX += 2.0 * Math.PI;
      return {
        cy: (angY * N) / (2.0 * Math.PI),
        cx: (angX * N) / (2.0 * Math.PI),
        conc,
        total,
      };
    }

    ecosystemStats(maxSpecies = 8) {
      const shares = new Float64Array(maxSpecies);
      let total = 0.0;
      const A0 = this.A[0], A1 = this.A[1], A2 = this.A[2];
      const sz = this.size;
      for (let i = 0; i < sz; i++) {
        const m = A0[i] + A1[i] + A2[i];
        total += m;
        if (this.localized) {
          const s = this.sid[i];
          if (s >= 0 && s < maxSpecies) shares[s] += m;
        }
      }
      let genomeVar = 0.0;
      if (this.localized && total > 1e-9) {
        const meanP = new Float64Array(M);
        for (let i = 0; i < sz; i++) {
          const m = A0[i] + A1[i] + A2[i];
          if (m > 1e-6) {
            const base = i * M;
            for (let k = 0; k < M; k++) meanP[k] += m * this.P[base + k];
          }
        }
        for (let k = 0; k < M; k++) meanP[k] /= total;
        for (let i = 0; i < sz; i++) {
          const m = A0[i] + A1[i] + A2[i];
          if (m > 1e-6) {
            const base = i * M;
            let d2 = 0.0;
            for (let k = 0; k < M; k++) {
              const d = this.P[base + k] - meanP[k];
              d2 += d * d;
            }
            genomeVar += (m / total) * d2;
          }
        }
      }
      const normShares = [];
      let shannon = 0.0;
      for (let s = 0; s < maxSpecies; s++) {
        const p = total > 1e-9 ? shares[s] / total : 0.0;
        normShares.push(p);
        if (p > 1e-6) shannon -= p * Math.log(p);
      }
      const massDrift =
        this.initialMass > 1e-9 ? Math.abs(total - this.initialMass) / this.initialMass : 0.0;
      return {
        totalMass: total,
        massDrift,
        shares: normShares,
        genomeVar,
        shannon,
      };
    }

    /**
     * Render into RGBA Uint8ClampedArray (length N*N*4).
     * mode: 'bio' (bioluminescent matter) | 'genome' (localized species/genome X-Ray) | 'affinity' (U potential)
     */
    renderRGBA(outRGBA, opts = {}) {
      const N = this.N;
      const mask = N - 1;
      const mode = opts.mode || 'bio';
      const centerLock = Boolean(opts.centerLock);

      let shiftY = 0, shiftX = 0;
      if (centerLock) {
        const com = this.circularComAndConc();
        shiftY = (N >> 1) - Math.round(com.cy);
        shiftX = (N >> 1) - Math.round(com.cx);
      }

      const A0 = this.A[0], A1 = this.A[1], A2 = this.A[2];
      const p0 = PALETTE[0], p1 = PALETTE[1], p2 = PALETTE[2];
      const bg0 = BG_RGB[0], bg1 = BG_RGB[1], bg2 = BG_RGB[2];

      for (let y = 0; y < N; y++) {
        const sy = (y - shiftY) & mask;
        const srcRow = sy * N;
        const dstRow = y * N;
        for (let x = 0; x < N; x++) {
          const sx = (x - shiftX) & mask;
          const sIdx = srcRow + sx;
          const dIdx = (dstRow + x) * 4;

          const a0 = A0[sIdx] > 0 ? A0[sIdx] : 0;
          const a1 = A1[sIdx] > 0 ? A1[sIdx] : 0;
          const a2 = A2[sIdx] > 0 ? A2[sIdx] : 0;
          const aSum = a0 + a1 + a2;

          let r, g, b;
          if (mode === 'genome' && this.localized) {
            const intensity = 1.0 - Math.exp(-1.9 * aSum);
            const sid = this.sid[sIdx];
            if (sid >= 0 && aSum > 0.015) {
              const col = SPECIES_COLORS[sid % SPECIES_COLORS.length];
              // Subtly shift tint with local mutated P[0..2]
              const base = sIdx * M;
              const pShift = (this.P[base] - this.P[base + 6]) * 18.0;
              r = bg0 * 255 + intensity * Math.max(0, Math.min(255, col[0] + pShift));
              g = bg1 * 255 + intensity * Math.max(0, Math.min(255, col[1] - pShift * 0.5));
              b = bg2 * 255 + intensity * col[2];
            } else {
              r = bg0 * 255; g = bg1 * 255; b = bg2 * 255;
            }
          } else if (mode === 'affinity') {
            const uSum = (this.U[0][sIdx] + this.U[1][sIdx] + this.U[2][sIdx]) * 0.45;
            const pos = Math.max(0, Math.min(1, uSum));
            const neg = Math.max(0, Math.min(1, -uSum));
            const matter = Math.min(1, aSum * 0.75);
            r = (bg0 + pos * 0.95 + matter * 0.35) * 255;
            g = (bg1 + pos * 0.65 + neg * 0.18 + matter * 0.45) * 255;
            b = (bg2 + neg * 0.85 + matter * 0.55) * 255;
          } else {
            const v0 = 1.0 - Math.exp(-1.55 * a0);
            const v1 = 1.0 - Math.exp(-1.55 * a1);
            const v2 = 1.0 - Math.exp(-1.55 * a2);
            const core = Math.max(0.0, Math.min(0.42, (aSum - 1.15) * 0.28));
            r = Math.min(1.0, bg0 + v0 * p0[0] + v1 * p1[0] + v2 * p2[0] + core) * 255;
            g = Math.min(1.0, bg1 + v0 * p0[1] + v1 * p1[1] + v2 * p2[1] + core) * 255;
            b = Math.min(1.0, bg2 + v0 * p0[2] + v1 * p1[2] + v2 * p2[2] + core) * 255;
          }

          outRGBA[dIdx] = r > 255 ? 255 : r < 0 ? 0 : r;
          outRGBA[dIdx + 1] = g > 255 ? 255 : g < 0 ? 0 : g;
          outRGBA[dIdx + 2] = b > 255 ? 255 : b < 0 ? 0 : b;
          outRGBA[dIdx + 3] = 255;
        }
      }
    }
  }

  return {
    FlowLeniaSim,
    FFT2D,
    KERNEL_BANK,
    PALETTE,
    BG_RGB,
    SPECIES_COLORS,
    TOTAL_MASS,
    DEFAULT_DT,
  };
});
