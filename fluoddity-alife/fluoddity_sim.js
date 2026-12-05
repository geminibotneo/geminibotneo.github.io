/**
 * Exact JavaScript port of Project Fluoddity's batched PyTorch GPU engine
 * (projects/fluoddity-alife/src/fluoddity_engine.py).
 *
 * Implements:
 *  - Periodic toroidal boundaries with exact bilinear sampling & splatting
 *  - Density-normalized deposition (dep_strength = H*W / N)
 *  - Exact separable 3x3 binomial Gaussian diffusion [1, 2, 1]/4
 *  - Zero-field-centered 16-feature Fourier steering brain (149 parameters)
 *  - Both 'vector_dir' (destructive 2D velocity-vector interference) and
 *    'scalar_grad' (constructive scalar deposition + body-frame grad/lap)
 *  - 4 optical renderers matching Phase 2 Exp 4:
 *      'hsv', 'zscore_gray', 'vorticity_mag', 'quiver'
 *  - Live wound ablation & vortex-injection interactive brushes
 *  - Live physical telemetry: gpol, CV, curl, destructive cancellation %
 */

(function (global) {
  "use strict";

  const FOURIER_K = 16;
  const TWO_PI = Math.PI * 2;

  function sigmoid(x) {
    return 1.0 / (1.0 + Math.exp(-x));
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function hsvToRgb(h, s, v) {
    // h in [0, 1), s in [0, 1], v in [0, 1] -> [r, g, b] in 0..255
    const h6 = (h - Math.floor(h)) * 6.0;
    const i = h6 | 0;
    const f = h6 - i;
    const p = v * (1.0 - s);
    const q = v * (1.0 - s * f);
    const t = v * (1.0 - s * (1.0 - f));
    let r, g, b;
    switch (i) {
      case 0: r = v; g = t; b = p; break;
      case 1: r = q; g = v; b = p; break;
      case 2: r = p; g = v; b = t; break;
      case 3: r = p; g = q; b = v; break;
      case 4: r = t; g = p; b = v; break;
      default: r = v; g = p; b = q; break;
    }
    return [(r * 255) | 0, (g * 255) | 0, (b * 255) | 0];
  }

  class FluoddityLiveSim {
    constructor(opts) {
      this.W = (opts && opts.size) || 128;
      this.H = this.W;
      this.N = (opts && opts.particles) || 12288;
      this.mode = (opts && opts.mode) || "vector_dir"; // 'vector_dir' | 'scalar_grad'
      this.baseSpeed = 1.2;
      this.stepCount = 0;
      this.seed = (opts && opts.seed) || 42;

      this.x = new Float32Array(this.N);
      this.y = new Float32Array(this.N);
      this.theta = new Float32Array(this.N);

      const cells = this.W * this.H;
      this.vx = new Float32Array(cells);
      this.vy = new Float32Array(cells);
      this.tmpA = new Float32Array(cells);
      this.tmpB = new Float32Array(cells);
      // Scalar grad/lap buffers & diagnostic density buffer
      this.gx = new Float32Array(cells);
      this.gy = new Float32Array(cells);
      this.lap = new Float32Array(cells);
      this.rho = new Float32Array(cells);
      this.scalarDep = new Float32Array(cells); // instantaneous |v| sum for cancellation metric

      // Brain weights
      this.W1 = new Float32Array(FOURIER_K * 6);
      this.b1 = new Float32Array(FOURIER_K);
      this.W2_turn = new Float32Array(FOURIER_K);
      this.W2_spd = new Float32Array(FOURIER_K);
      this.oTurn0 = 0.0;

      this.sensorDist = 8.0;
      this.sensorAngle = 0.6;
      this.decay = 0.92;
      this.diffRate = 0.4;
      this.turnScale = 0.5;
      this.rawGenome = new Float32Array(149);

      this.depStrength = (this.W * this.H) / this.N;

      // Live telemetry cache
      this.stats = {
        gpol: 0,
        cv: 0,
        meanCurl: 0,
        cancelPct: 0,
        meanSpeed: 1.2,
      };

      if (opts && opts.genome) {
        this.loadGenome(opts.genome);
      }
      this.reset(this.seed);
    }

    resize(size, particles) {
      this.W = size;
      this.H = size;
      this.N = particles;
      this.depStrength = (this.W * this.H) / this.N;
      this.x = new Float32Array(this.N);
      this.y = new Float32Array(this.N);
      this.theta = new Float32Array(this.N);
      const cells = this.W * this.H;
      this.vx = new Float32Array(cells);
      this.vy = new Float32Array(cells);
      this.tmpA = new Float32Array(cells);
      this.tmpB = new Float32Array(cells);
      this.gx = new Float32Array(cells);
      this.gy = new Float32Array(cells);
      this.lap = new Float32Array(cells);
      this.rho = new Float32Array(cells);
      this.scalarDep = new Float32Array(cells);
      this.reset(this.seed);
    }

    setMode(mode) {
      if (mode !== "vector_dir" && mode !== "scalar_grad") return;
      if (this.mode === mode) return;
      this.mode = mode;
      this.vx.fill(0);
      this.vy.fill(0);
      this.stepCount = 0;
    }

    loadGenome(arr) {
      const K = FOURIER_K;
      const dIn = 6;
      for (let i = 0; i < 149; i++) {
        this.rawGenome[i] = arr[i];
      }
      let idx = 0;
      const nW1 = K * dIn;
      for (let i = 0; i < nW1; i++) {
        this.W1[i] = arr[idx++] * 1.8;
      }
      for (let k = 0; k < K; k++) {
        this.b1[k] = arr[idx++] * Math.PI;
      }
      const invSqrtK = 1.0 / Math.sqrt(K);
      for (let k = 0; k < K; k++) {
        this.W2_turn[k] = arr[idx++] * invSqrtK;
      }
      for (let k = 0; k < K; k++) {
        this.W2_spd[k] = arr[idx++] * invSqrtK;
      }
      this.sensorDist = 3.0 + 15.0 * sigmoid(arr[idx++]);
      this.sensorAngle = 0.2 + 1.15 * sigmoid(arr[idx++]);
      this.decay = 0.82 + 0.165 * sigmoid(arr[idx++]);
      this.diffRate = 0.05 + 0.87 * sigmoid(arr[idx++]);
      this.turnScale = 0.15 + 1.0 * sigmoid(arr[idx++]);

      // Exact zero-field turn centering (o_turn_0 = sum(sin(b1) * W2_turn))
      let o0 = 0.0;
      for (let k = 0; k < K; k++) {
        o0 += Math.sin(this.b1[k]) * this.W2_turn[k];
      }
      this.oTurn0 = o0;
    }

    mutateGenome(sigma, seed) {
      const rng = mulberry32((seed || Date.now()) & 0xffffffff);
      const next = new Float32Array(149);
      for (let i = 0; i < 149; i++) {
        // Box-Muller
        const u1 = Math.max(1e-7, rng());
        const u2 = rng();
        const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(TWO_PI * u2);
        next[i] = this.rawGenome[i] + sigma * z;
      }
      this.loadGenome(next);
    }

    randomGenome(seed) {
      const rng = mulberry32((seed || Date.now()) & 0xffffffff);
      const next = new Float32Array(149);
      for (let i = 0; i < 149; i++) {
        const u1 = Math.max(1e-7, rng());
        const u2 = rng();
        next[i] = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(TWO_PI * u2);
      }
      this.loadGenome(next);
    }

    reset(seed) {
      if (seed !== undefined) this.seed = seed;
      const rng = mulberry32(this.seed);
      const W = this.W;
      const H = this.H;
      for (let i = 0; i < this.N; i++) {
        this.x[i] = rng() * W;
        this.y[i] = rng() * H;
        this.theta[i] = (rng() * 2.0 - 1.0) * Math.PI;
      }
      this.vx.fill(0);
      this.vy.fill(0);
      this.stepCount = 0;
    }

    applyWound(cxFrac, cyFrac, rFrac) {
      const W = this.W;
      const H = this.H;
      const cx = cxFrac * W;
      const cy = cyFrac * H;
      const R = rFrac * Math.min(W, H);
      const R2 = R * R;

      // Wipe trail inside periodic disk
      for (let yy = 0; yy < H; yy++) {
        let dy = yy - cy;
        if (dy > 0.5 * H) dy -= H;
        else if (dy < -0.5 * H) dy += H;
        const dy2 = dy * dy;
        const row = yy * W;
        for (let xx = 0; xx < W; xx++) {
          let dx = xx - cx;
          if (dx > 0.5 * W) dx -= W;
          else if (dx < -0.5 * W) dx += W;
          if (dx * dx + dy2 <= R2) {
            this.vx[row + xx] = 0;
            this.vy[row + xx] = 0;
          }
        }
      }

      // Scatter particles inside disk uniformly with random headings
      const rng = mulberry32((this.stepCount * 2654435761 + 999) >>> 0);
      for (let i = 0; i < this.N; i++) {
        let dx = this.x[i] - cx;
        if (dx > 0.5 * W) dx -= W;
        else if (dx < -0.5 * W) dx += W;
        let dy = this.y[i] - cy;
        if (dy > 0.5 * H) dy -= H;
        else if (dy < -0.5 * H) dy += H;
        if (dx * dx + dy * dy <= R2) {
          const r = R * Math.sqrt(rng());
          const ang = rng() * TWO_PI;
          let nx = (cx + r * Math.cos(ang)) % W;
          if (nx < 0) nx += W;
          let ny = (cy + r * Math.sin(ang)) % H;
          if (ny < 0) ny += H;
          this.x[i] = nx;
          this.y[i] = ny;
          this.theta[i] = (rng() * 2.0 - 1.0) * Math.PI;
        }
      }
    }

    injectVortex(cxFrac, cyFrac, rFrac, chirality) {
      const W = this.W;
      const H = this.H;
      const cx = cxFrac * W;
      const cy = cyFrac * H;
      const R = rFrac * Math.min(W, H);
      const R2 = R * R;
      const sign = chirality >= 0 ? 1 : -1;
      for (let i = 0; i < this.N; i++) {
        let dx = this.x[i] - cx;
        if (dx > 0.5 * W) dx -= W;
        else if (dx < -0.5 * W) dx += W;
        let dy = this.y[i] - cy;
        if (dy > 0.5 * H) dy -= H;
        else if (dy < -0.5 * H) dy += H;
        const d2 = dx * dx + dy * dy;
        if (d2 <= R2 && d2 > 1e-4) {
          this.theta[i] = Math.atan2(dy, dx) + sign * (Math.PI * 0.5);
        }
      }
    }

    _blurAndDecay(field, tmp, diff, decay) {
      const W = this.W;
      const H = this.H;
      const oneMinusDiff = 1.0 - diff;

      // Horizontal [1, 2, 1]/4
      for (let y = 0; y < H; y++) {
        const row = y * W;
        const last = row + W - 1;
        tmp[row] = 0.25 * field[last] + 0.5 * field[row] + 0.25 * field[row + 1];
        for (let x = 1; x < W - 1; x++) {
          const i = row + x;
          tmp[i] = 0.25 * field[i - 1] + 0.5 * field[i] + 0.25 * field[i + 1];
        }
        tmp[last] = 0.25 * field[last - 1] + 0.5 * field[last] + 0.25 * field[row];
      }

      // Vertical [1, 2, 1]/4 + blend + decay + safety clamp
      for (let y = 0; y < H; y++) {
        const row = y * W;
        const up = (y === 0 ? H - 1 : y - 1) * W;
        const dn = (y === H - 1 ? 0 : y + 1) * W;
        for (let x = 0; x < W; x++) {
          const i = row + x;
          const b = 0.25 * tmp[up + x] + 0.5 * tmp[i] + 0.25 * tmp[dn + x];
          let v = (oneMinusDiff * field[i] + diff * b) * decay;
          if (v > 1e4) v = 1e4;
          else if (v < -1e4) v = -1e4;
          field[i] = v;
        }
      }
    }

    _computeScalarGradLap() {
      const W = this.W;
      const H = this.H;
      const S = this.vx;
      const gx = this.gx;
      const gy = this.gy;
      const lap = this.lap;
      for (let y = 0; y < H; y++) {
        const row = y * W;
        const up = (y === 0 ? H - 1 : y - 1) * W;
        const dn = (y === H - 1 ? 0 : y + 1) * W;
        for (let x = 0; x < W; x++) {
          const xm = x === 0 ? W - 1 : x - 1;
          const xp = x === W - 1 ? 0 : x + 1;
          const i = row + x;
          const c = S[i];
          const l = S[row + xm];
          const r = S[row + xp];
          const u = S[up + x];
          const d = S[dn + x];
          gx[i] = 0.5 * (r - l);
          gy[i] = 0.5 * (d - u);
          lap[i] = l + r + u + d - 4.0 * c;
        }
      }
    }

    step(nSteps = 1) {
      const W = this.W;
      const H = this.H;
      const N = this.N;
      const isVector = this.mode === "vector_dir";
      const rs = this.sensorDist;
      const sa = this.sensorAngle;
      const turnScale = this.turnScale;
      const baseSpeed = this.baseSpeed;
      const oTurn0 = this.oTurn0;
      const dep = this.depStrength;
      const diff = this.diffRate;
      const decay = this.decay;

      const W1 = this.W1;
      const b1 = this.b1;
      const W2t = this.W2_turn;
      const W2s = this.W2_spd;

      const xs = this.x;
      const ys = this.y;
      const ths = this.theta;
      const vx = this.vx;
      const vy = this.vy;

      for (let st = 0; st < nSteps; st++) {
        if (!isVector) {
          this._computeScalarGradLap();
        }
        const gx = this.gx;
        const gy = this.gy;
        const lap = this.lap;

        const collectCancel =
          st === nSteps - 1 &&
          (nSteps >= 8 ||
            this.stepCount < 4 ||
            Math.floor((this.stepCount + 1) / 8) !== Math.floor((this.stepCount + 1 - nSteps) / 8));
        if (collectCancel) {
          this.scalarDep.fill(0);
          this.tmpA.fill(0);
          this.tmpB.fill(0);
        }

        let sumCos = 0.0;
        let sumSin = 0.0;
        let sumSpd = 0.0;

        for (let i = 0; i < N; i++) {
          const px = xs[i];
          const py = ys[i];
          const th = ths[i];
          const ct = Math.cos(th);
          const stSin = Math.sin(th);

          const thL = th + sa;
          const thR = th - sa;

          let xL = px + rs * Math.cos(thL);
          let yL = py + rs * Math.sin(thL);
          let xF = px + rs * ct;
          let yF = py + rs * stSin;
          let xR = px + rs * Math.cos(thR);
          let yR = py + rs * Math.sin(thR);

          // Fast periodic wrap
          xL = xL - Math.floor(xL / W) * W;
          yL = yL - Math.floor(yL / H) * H;
          xF = xF - Math.floor(xF / W) * W;
          yF = yF - Math.floor(yF / H) * H;
          xR = xR - Math.floor(xR / W) * W;
          yR = yR - Math.floor(yR / H) * H;

          // Bilinear sample L
          let x0 = xL | 0; if (x0 >= W) x0 = 0;
          let y0 = yL | 0; if (y0 >= H) y0 = 0;
          let x1 = x0 + 1; if (x1 === W) x1 = 0;
          let y1 = y0 + 1; if (y1 === H) y1 = 0;
          let wx = xL - x0, wy = yL - y0;
          let w00 = (1 - wx) * (1 - wy), w10 = wx * (1 - wy), w01 = (1 - wx) * wy, w11 = wx * wy;
          let r0 = y0 * W, r1 = y1 * W;
          let i00 = r0 + x0, i10 = r0 + x1, i01 = r1 + x0, i11 = r1 + x1;
          const sLx = vx[i00] * w00 + vx[i10] * w10 + vx[i01] * w01 + vx[i11] * w11;
          const sLy = isVector ? (vy[i00] * w00 + vy[i10] * w10 + vy[i01] * w01 + vy[i11] * w11) : 0;

          // Bilinear sample F
          x0 = xF | 0; if (x0 >= W) x0 = 0;
          y0 = yF | 0; if (y0 >= H) y0 = 0;
          x1 = x0 + 1; if (x1 === W) x1 = 0;
          y1 = y0 + 1; if (y1 === H) y1 = 0;
          wx = xF - x0; wy = yF - y0;
          w00 = (1 - wx) * (1 - wy); w10 = wx * (1 - wy); w01 = (1 - wx) * wy; w11 = wx * wy;
          r0 = y0 * W; r1 = y1 * W;
          i00 = r0 + x0; i10 = r0 + x1; i01 = r1 + x0; i11 = r1 + x1;
          const sFx = vx[i00] * w00 + vx[i10] * w10 + vx[i01] * w01 + vx[i11] * w11;
          let sFy = 0, gFx = 0, gFy = 0, lapF = 0;
          if (isVector) {
            sFy = vy[i00] * w00 + vy[i10] * w10 + vy[i01] * w01 + vy[i11] * w11;
          } else {
            gFx = gx[i00] * w00 + gx[i10] * w10 + gx[i01] * w01 + gx[i11] * w11;
            gFy = gy[i00] * w00 + gy[i10] * w10 + gy[i01] * w01 + gy[i11] * w11;
            lapF = lap[i00] * w00 + lap[i10] * w10 + lap[i01] * w01 + lap[i11] * w11;
          }

          // Bilinear sample R
          x0 = xR | 0; if (x0 >= W) x0 = 0;
          y0 = yR | 0; if (y0 >= H) y0 = 0;
          x1 = x0 + 1; if (x1 === W) x1 = 0;
          y1 = y0 + 1; if (y1 === H) y1 = 0;
          wx = xR - x0; wy = yR - y0;
          w00 = (1 - wx) * (1 - wy); w10 = wx * (1 - wy); w01 = (1 - wx) * wy; w11 = wx * wy;
          r0 = y0 * W; r1 = y1 * W;
          i00 = r0 + x0; i10 = r0 + x1; i01 = r1 + x0; i11 = r1 + x1;
          const sRx = vx[i00] * w00 + vx[i10] * w10 + vx[i01] * w01 + vx[i11] * w11;
          const sRy = isVector ? (vy[i00] * w00 + vy[i10] * w10 + vy[i01] * w01 + vy[i11] * w11) : 0;

          let u0, u1, u2, u3, u4, u5;
          if (isVector) {
            u0 = Math.asinh(sLx * ct + sLy * stSin);
            u1 = Math.asinh(-sLx * stSin + sLy * ct);
            u2 = Math.asinh(sFx * ct + sFy * stSin);
            u3 = Math.asinh(-sFx * stSin + sFy * ct);
            u4 = Math.asinh(sRx * ct + sRy * stSin);
            u5 = Math.asinh(-sRx * stSin + sRy * ct);
          } else {
            u0 = Math.asinh(sLx);
            u1 = Math.asinh(sFx);
            u2 = Math.asinh(sRx);
            u3 = Math.asinh(gFx * ct + gFy * stSin);
            u4 = Math.asinh(-gFx * stSin + gFy * ct);
            u5 = Math.asinh(lapF);
          }

          // 16-feature Fourier brain
          let outTurn = 0.0;
          let outSpd = 0.0;
          for (let k = 0; k < FOURIER_K; k++) {
            const off = k * 6;
            const z =
              u0 * W1[off] +
              u1 * W1[off + 1] +
              u2 * W1[off + 2] +
              u3 * W1[off + 3] +
              u4 * W1[off + 4] +
              u5 * W1[off + 5] +
              b1[k];
            const hk = Math.sin(z);
            outTurn += hk * W2t[k];
            outSpd += hk * W2s[k];
          }

          const dtheta = turnScale * Math.tanh(outTurn - oTurn0);
          const speed = baseSpeed * (0.5 + 1.0 / (1.0 + Math.exp(-outSpd)));

          let nth = th + dtheta;
          if (nth > Math.PI) nth -= TWO_PI;
          else if (nth < -Math.PI) nth += TWO_PI;
          ths[i] = nth;

          const nct = Math.cos(nth);
          const nst = Math.sin(nth);
          let nx = px + speed * nct;
          let ny = py + speed * nst;
          if (nx >= W) nx -= W;
          else if (nx < 0) nx += W;
          if (ny >= H) ny -= H;
          else if (ny < 0) ny += H;
          xs[i] = nx;
          ys[i] = ny;

          if (collectCancel) {
            sumCos += nct;
            sumSin += nst;
            sumSpd += speed;
          }

          // Bilinear splat onto trail
          x0 = nx | 0; if (x0 >= W) x0 = 0;
          y0 = ny | 0; if (y0 >= H) y0 = 0;
          x1 = x0 + 1; if (x1 === W) x1 = 0;
          y1 = y0 + 1; if (y1 === H) y1 = 0;
          wx = nx - x0; wy = ny - y0;
          w00 = (1 - wx) * (1 - wy); w10 = wx * (1 - wy); w01 = (1 - wx) * wy; w11 = wx * wy;
          r0 = y0 * W; r1 = y1 * W;
          i00 = r0 + x0; i10 = r0 + x1; i01 = r1 + x0; i11 = r1 + x1;

          if (isVector) {
            const dxDep = nct * dep;
            const dyDep = nst * dep;
            vx[i00] += dxDep * w00; vx[i10] += dxDep * w10; vx[i01] += dxDep * w01; vx[i11] += dxDep * w11;
            vy[i00] += dyDep * w00; vy[i10] += dyDep * w10; vy[i01] += dyDep * w01; vy[i11] += dyDep * w11;
            if (collectCancel) {
              this.scalarDep[i00] += dep * w00; this.scalarDep[i10] += dep * w10;
              this.scalarDep[i01] += dep * w01; this.scalarDep[i11] += dep * w11;
              this.tmpA[i00] += dxDep * w00; this.tmpA[i10] += dxDep * w10;
              this.tmpA[i01] += dxDep * w01; this.tmpA[i11] += dxDep * w11;
              this.tmpB[i00] += dyDep * w00; this.tmpB[i10] += dyDep * w10;
              this.tmpB[i01] += dyDep * w01; this.tmpB[i11] += dyDep * w11;
            }
          } else {
            vx[i00] += dep * w00; vx[i10] += dep * w10; vx[i01] += dep * w01; vx[i11] += dep * w11;
            if (collectCancel) {
              this.scalarDep[i00] += dep * w00; this.scalarDep[i10] += dep * w10;
              this.scalarDep[i01] += dep * w01; this.scalarDep[i11] += dep * w11;
            }
          }
        }

        // Compute live telemetry BEFORE blurring destroys tmpA/tmpB
        if (collectCancel) {
          const cells = W * H;
          let sumS = 0.0;
          let sumS2 = 0.0;
          let sumVecMag = 0.0;
          for (let c = 0; c < cells; c++) {
            const s = this.scalarDep[c];
            sumS += s;
            sumS2 += s * s;
            if (isVector) {
              sumVecMag += Math.hypot(this.tmpA[c], this.tmpB[c]);
            }
          }
          const meanS = sumS / cells;
          const varS = Math.max(0, sumS2 / cells - meanS * meanS);
          this.stats.cv = meanS > 1e-6 ? Math.sqrt(varS) / meanS : 0;
          this.stats.gpol = Math.hypot(sumCos, sumSin) / N;
          this.stats.meanSpeed = sumSpd / N;
          this.stats.cancelPct = isVector && sumS > 1e-6
            ? Math.max(0, Math.min(100, (1.0 - sumVecMag / sumS) * 100.0))
            : 0.0;
        }

        // Diffuse + decay
        this._blurAndDecay(vx, this.tmpA, diff, decay);
        if (isVector) {
          this._blurAndDecay(vy, this.tmpB, diff, decay);
        }

        if (collectCancel) {
          // Mean vorticity |curl(V)|
          let curlSum = 0.0;
          if (isVector) {
            for (let y = 0; y < H; y++) {
              const row = y * W;
              const up = (y === 0 ? H - 1 : y - 1) * W;
              const dn = (y === H - 1 ? 0 : y + 1) * W;
              for (let x = 0; x < W; x++) {
                const xm = x === 0 ? W - 1 : x - 1;
                const xp = x === W - 1 ? 0 : x + 1;
                const dvy_dx = 0.5 * (vy[row + xp] - vy[row + xm]);
                const dvx_dy = 0.5 * (vx[dn + x] - vx[up + x]);
                curlSum += Math.abs(dvy_dx - dvx_dy);
              }
            }
          }
          this.stats.meanCurl = curlSum / (W * H);
        }

        this.stepCount++;
      }
    }

    _splatRho() {
      const W = this.W;
      const H = this.H;
      const rho = this.rho;
      rho.fill(0);
      const dep = this.depStrength;
      for (let i = 0; i < this.N; i++) {
        const nx = this.x[i];
        const ny = this.y[i];
        let x0 = nx | 0; if (x0 >= W) x0 = 0;
        let y0 = ny | 0; if (y0 >= H) y0 = 0;
        const x1 = x0 + 1 === W ? 0 : x0 + 1;
        const y1 = y0 + 1 === H ? 0 : y0 + 1;
        const wx = nx - x0, wy = ny - y0;
        const r0 = y0 * W, r1 = y1 * W;
        rho[r0 + x0] += dep * (1 - wx) * (1 - wy);
        rho[r0 + x1] += dep * wx * (1 - wy);
        rho[r1 + x0] += dep * (1 - wx) * wy;
        rho[r1 + x1] += dep * wx * wy;
      }
      // Single 3x3 binomial smooth matching particle_fields()
      this._blurAndDecay(rho, this.tmpA, 1.0, 1.0);
    }

    renderToImageData(imgData, renderer) {
      const W = this.W;
      const H = this.H;
      const cells = W * H;
      const data = imgData.data;
      const isVector = this.mode === "vector_dir";
      const vx = this.vx;
      const vy = this.vy;

      if (renderer === "hsv" || renderer === "quiver") {
        // Compute robust scale (p95-ish via mean + 2.2*std) for vivid stable dark-field optics
        let sumM = 0, sumM2 = 0;
        for (let i = 0; i < cells; i++) {
          const m = isVector ? Math.hypot(vx[i], vy[i]) : Math.abs(vx[i]);
          sumM += m;
          sumM2 += m * m;
        }
        const meanM = sumM / cells;
        const stdM = Math.sqrt(Math.max(0, sumM2 / cells - meanM * meanM));
        const scale = Math.max(0.35, meanM + 2.3 * stdM);

        for (let i = 0; i < cells; i++) {
          const p = i * 4;
          if (isVector) {
            const fx = vx[i];
            const fy = vy[i];
            const mag = Math.hypot(fx, fy);
            const norm = Math.min(1.0, Math.pow(mag / scale, 0.72));
            const hue = (Math.atan2(fy, fx) / TWO_PI + 1.0) % 1.0;
            const sat = 0.86;
            const val = renderer === "quiver" ? norm * 0.78 : norm;
            const rgb = hsvToRgb(hue, sat, val);
            // Subtle dark-field obsidian floor (#090c12)
            data[p] = 9 + ((rgb[0] * 246) >> 8);
            data[p + 1] = 12 + ((rgb[1] * 243) >> 8);
            data[p + 2] = 18 + ((rgb[2] * 237) >> 8);
            data[p + 3] = 255;
          } else {
            // Scalar mode: warm amber-gold luminescence on dark-field
            const mag = Math.max(0, vx[i]);
            const norm = Math.min(1.0, Math.pow(mag / scale, 0.72));
            data[p] = (9 + norm * 240) | 0;
            data[p + 1] = (12 + Math.pow(norm, 1.25) * 195) | 0;
            data[p + 2] = (18 + Math.pow(norm, 2.2) * 115) | 0;
            data[p + 3] = 255;
          }
        }
        return;
      }

      this._splatRho();
      const rho = this.rho;

      if (renderer === "zscore_gray") {
        // Exact Exp 4 zscore_gray renderer: (rho - mean) / max(std, 0.45), mapped via sigmoid/clip
        let sum = 0, sum2 = 0;
        for (let i = 0; i < cells; i++) {
          const r = rho[i];
          sum += r;
          sum2 += r * r;
        }
        const mean = sum / cells;
        const std = Math.sqrt(Math.max(0, sum2 / cells - mean * mean));
        const denom = Math.max(std, 0.45);
        for (let i = 0; i < cells; i++) {
          const z = (rho[i] - mean) / denom;
          const v = Math.max(0, Math.min(1, 0.5 + z * 0.22));
          const c = (v * 255) | 0;
          const p = i * 4;
          data[p] = c;
          data[p + 1] = c;
          data[p + 2] = c;
          data[p + 3] = 255;
        }
        return;
      }

      // 'vorticity_mag': R = rho, G = |V|, B = |curl(V)| (rotation-invariant hydrodynamics)
      let maxR = 1.5, maxV = 1.0, maxW = 0.4;
      for (let i = 0; i < cells; i += 4) {
        if (rho[i] > maxR) maxR = rho[i];
        const m = isVector ? Math.hypot(vx[i], vy[i]) : Math.abs(vx[i]);
        if (m > maxV) maxV = m;
      }
      maxR *= 0.65;
      maxV *= 0.65;
      for (let y = 0; y < H; y++) {
        const row = y * W;
        const up = (y === 0 ? H - 1 : y - 1) * W;
        const dn = (y === H - 1 ? 0 : y + 1) * W;
        for (let x = 0; x < W; x++) {
          const xm = x === 0 ? W - 1 : x - 1;
          const xp = x === W - 1 ? 0 : x + 1;
          const i = row + x;
          const r = Math.min(1, Math.pow(rho[i] / maxR, 0.75));
          const m = isVector ? Math.hypot(vx[i], vy[i]) : Math.abs(vx[i]);
          const g = Math.min(1, Math.pow(m / maxV, 0.75));
          let curl = 0;
          if (isVector) {
            curl = Math.abs(0.5 * (vy[row + xp] - vy[row + xm]) - 0.5 * (vx[dn + x] - vx[up + x]));
          }
          const b = Math.min(1, Math.pow(curl / (maxV * 0.35 + 1e-4), 0.7));
          const p = i * 4;
          data[p] = (10 + r * 238) | 0;
          data[p + 1] = (12 + g * 225) | 0;
          data[p + 2] = (18 + b * 235) | 0;
          data[p + 3] = 255;
        }
      }
    }

    drawQuiverOverlay(ctx, canvasW, canvasH) {
      if (this.mode !== "vector_dir") return;
      const W = this.W;
      const H = this.H;
      const stride = Math.max(8, Math.floor(W / 18));
      const scaleX = canvasW / W;
      const scaleY = canvasH / H;
      ctx.save();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.72)";
      ctx.fillStyle = "rgba(255, 255, 255, 0.72)";
      ctx.lineWidth = 1.25;
      for (let y = stride >> 1; y < H; y += stride) {
        for (let x = stride >> 1; x < W; x += stride) {
          const i = y * W + x;
          const fx = this.vx[i];
          const fy = this.vy[i];
          const mag = Math.hypot(fx, fy);
          if (mag < 0.08) continue;
          const len = Math.min(stride * scaleX * 0.62, Math.log1p(mag) * 7.5);
          const ux = fx / mag;
          const uy = fy / mag;
          const x0 = x * scaleX;
          const y0 = y * scaleY;
          const x1 = x0 + ux * len;
          const y1 = y0 + uy * len;
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.stroke();
          // Tiny arrowhead
          const ah = 3.2;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x1 - ux * ah - uy * ah * 0.55, y1 - uy * ah + ux * ah * 0.55);
          ctx.lineTo(x1 - ux * ah + uy * ah * 0.55, y1 - uy * ah - ux * ah * 0.55);
          ctx.closePath();
          ctx.fill();
        }
      }
      ctx.restore();
    }
  }

  global.FluoddityLiveSim = FluoddityLiveSim;
})(window);
