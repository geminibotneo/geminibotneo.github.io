/**
 * Exact Mordvintsev et al. (2020) Growing Neural Cellular Automata Engine
 * Zero dependencies, works in Browser and Node.js.
 * Implements 48x48x16 grid, 3x3 Sobel perception (48 ch), 48->128(ReLU)->16 residual update,
 * stochastic asynchronous firing, and pre/post 3x3 alive-mask gating with sparse dead-cell skipping.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.NCAEngine = factory();
  }
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const SIZE = 48;
  const CH = 16;
  const HID = 128;
  const PERC = CH * 3; // 48

  function decodeBase64(b64) {
    if (typeof Buffer !== 'undefined') {
      const buf = Buffer.from(b64, 'base64');
      return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  // Exact IEEE-754 binary16 -> float32 decoder
  function f16ToF32(h) {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    if (e === 0) {
      return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    }
    if (e === 31) {
      return f ? NaN : (s ? -Infinity : Infinity);
    }
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  function decodeFloat16Array(b64) {
    const bytes = decodeBase64(b64);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const n = bytes.byteLength >> 1;
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      out[i] = f16ToF32(dv.getUint16(i * 2, true));
    }
    return out;
  }

  function decodeTargetRGBA(b64) {
    const u8 = decodeBase64(b64);
    const out = new Float32Array(u8.length);
    for (let i = 0; i < u8.length; i++) out[i] = u8[i] / 255.0;
    return out;
  }

  // Deterministic PRNG (Mulberry32) for reproducible tests & optional seeded playback
  function makeRng(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function unpackModel(modelEntry) {
    // Store W1 as (128, 48) and W2 transposed as (128, 16) for cache-friendly inner loop!
    const w1 = decodeFloat16Array(modelEntry.w1_f16_b64); // 128 * 48
    const b1 = decodeFloat16Array(modelEntry.b1_f16_b64); // 128
    const w2Raw = decodeFloat16Array(modelEntry.w2_f16_b64); // 16 * 128
    const w2T = new Float32Array(HID * CH);
    for (let o = 0; o < CH; o++) {
      for (let h = 0; h < HID; h++) {
        w2T[h * CH + o] = w2Raw[o * HID + h];
      }
    }
    return {
      name: modelEntry.name,
      regime: modelEntry.regime,
      steps: modelEntry.steps,
      w1,
      b1,
      w2T,
      eval_f16: modelEntry.eval_f16,
      loss_history: modelEntry.loss_history,
    };
  }

  class NCASim {
    constructor(model, rng) {
      this.model = model;
      this.size = SIZE;
      this.ch = CH;
      this.rng = rng || Math.random;
      this.grid = new Float32Array(SIZE * SIZE * CH);
      this.next = new Float32Array(SIZE * SIZE * CH);
      this.preAlive = new Uint8Array(SIZE * SIZE);
      this.percBuf = new Float32Array(PERC);
      this.dxBuf = new Float32Array(CH);
      this.stepCount = 0;
      this.aliveCount = 0;
      this.resetSeed();
    }

    setModel(model, keepState) {
      this.model = model;
      if (!keepState) this.resetSeed();
    }

    resetSeed(cx, cy) {
      this.grid.fill(0);
      this.stepCount = 0;
      const x0 = cx !== undefined ? cx : SIZE >> 1;
      const y0 = cy !== undefined ? cy : SIZE >> 1;
      this.plantSeed(x0, y0);
      this.aliveCount = 1;
    }

    plantSeed(cx, cy) {
      if (cx < 0 || cx >= SIZE || cy < 0 || cy >= SIZE) return;
      const base = (cy * SIZE + cx) * CH;
      this.grid[base] = 0;
      this.grid[base + 1] = 0;
      this.grid[base + 2] = 0;
      for (let c = 3; c < CH; c++) this.grid[base + c] = 1.0;
    }

    eraseCircle(cx, cy, radius) {
      const r2 = radius * radius;
      const y0 = Math.max(0, Math.floor(cy - radius));
      const y1 = Math.min(SIZE - 1, Math.ceil(cy + radius));
      const x0 = Math.max(0, Math.floor(cx - radius));
      const x1 = Math.min(SIZE - 1, Math.ceil(cx + radius));
      for (let y = y0; y <= y1; y++) {
        const dy = y - cy;
        for (let x = x0; x <= x1; x++) {
          const dx = x - cx;
          if (dx * dx + dy * dy <= r2) {
            const base = (y * SIZE + x) * CH;
            for (let c = 0; c < CH; c++) this.grid[base + c] = 0;
          }
        }
      }
    }

    bisect(mode) {
      const half = SIZE >> 1;
      for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
          let kill = false;
          if (mode === 'left') kill = x < half;
          else if (mode === 'right') kill = x >= half;
          else if (mode === 'bottom') kill = y >= half;
          else if (mode === 'top') kill = y < half;
          if (kill) {
            const base = (y * SIZE + x) * CH;
            for (let c = 0; c < CH; c++) this.grid[base + c] = 0;
          }
        }
      }
    }

    step(fireRate = 0.5) {
      const g = this.grid;
      const nxt = this.next;
      const pre = this.preAlive;
      const perc = this.percBuf;
      const dxBuf = this.dxBuf;
      const { w1, b1, w2T } = this.model;
      const rng = this.rng;
      const S = SIZE;

      // 1. Pre-life mask (3x3 max pool over alpha > 0.1)
      for (let y = 0; y < S; y++) {
        const ym = y > 0 ? y - 1 : 0;
        const yp = y < S - 1 ? y + 1 : S - 1;
        for (let x = 0; x < S; x++) {
          const xm = x > 0 ? x - 1 : 0;
          const xp = x < S - 1 ? x + 1 : S - 1;
          let alive = 0;
          for (let ny = ym; ny <= yp && !alive; ny++) {
            const row = ny * S;
            for (let nx = xm; nx <= xp; nx++) {
              if (g[(row + nx) * CH + 3] > 0.1) {
                alive = 1;
                break;
              }
            }
          }
          pre[y * S + x] = alive;
        }
      }

      // 2. Sparse local update ONLY on pre-alive cells (exact mathematical equivalence!)
      nxt.fill(0);
      for (let y = 0; y < S; y++) {
        const hasUp = y > 0;
        const hasDn = y < S - 1;
        for (let x = 0; x < S; x++) {
          const idx = y * S + x;
          if (!pre[idx]) continue;
          const base = idx * CH;

          if (fireRate < 1.0 && rng() > fireRate) {
            for (let c = 0; c < CH; c++) nxt[base + c] = g[base + c];
            continue;
          }

          const hasL = x > 0;
          const hasR = x < S - 1;
          const bUL = hasUp && hasL ? ((y - 1) * S + (x - 1)) * CH : -1;
          const bU  = hasUp         ? ((y - 1) * S + x) * CH       : -1;
          const bUR = hasUp && hasR ? ((y - 1) * S + (x + 1)) * CH : -1;
          const bL  = hasL          ? (y * S + (x - 1)) * CH       : -1;
          const bR  = hasR          ? (y * S + (x + 1)) * CH       : -1;
          const bDL = hasDn && hasL ? ((y + 1) * S + (x - 1)) * CH : -1;
          const bD  = hasDn         ? ((y + 1) * S + x) * CH       : -1;
          const bDR = hasDn && hasR ? ((y + 1) * S + (x + 1)) * CH : -1;

          // Build 48-element perception vector [id(0..15), gx(16..31), gy(32..47)]
          for (let c = 0; c < CH; c++) {
            const vUL = bUL >= 0 ? g[bUL + c] : 0;
            const vU  = bU  >= 0 ? g[bU  + c] : 0;
            const vUR = bUR >= 0 ? g[bUR + c] : 0;
            const vL  = bL  >= 0 ? g[bL  + c] : 0;
            const vR  = bR  >= 0 ? g[bR  + c] : 0;
            const vDL = bDL >= 0 ? g[bDL + c] : 0;
            const vD  = bD  >= 0 ? g[bD  + c] : 0;
            const vDR = bDR >= 0 ? g[bDR + c] : 0;

            perc[c]      = g[base + c];
            perc[16 + c] = (-vUL + vUR - 2 * vL + 2 * vR - vDL + vDR) * 0.125;
            perc[32 + c] = (-vUL - 2 * vU - vUR + vDL + 2 * vD + vDR) * 0.125;
          }

          // Fused 48 -> 128 (ReLU) -> 16 accumulation (skips dead ReLU neurons!)
          dxBuf.fill(0);
          for (let h = 0; h < HID; h++) {
            let s = b1[h];
            const w1Off = h * PERC;
            for (let k = 0; k < PERC; k++) {
              s += w1[w1Off + k] * perc[k];
            }
            if (s > 0) {
              const w2Off = h * CH;
              for (let o = 0; o < CH; o++) {
                dxBuf[o] += w2T[w2Off + o] * s;
              }
            }
          }

          for (let c = 0; c < CH; c++) {
            nxt[base + c] = g[base + c] + dxBuf[c];
          }
        }
      }

      // 3. Post-life mask (3x3 max pool over updated alpha > 0.1) & commit
      let aliveTotal = 0;
      for (let y = 0; y < S; y++) {
        const ym = y > 0 ? y - 1 : 0;
        const yp = y < S - 1 ? y + 1 : S - 1;
        for (let x = 0; x < S; x++) {
          const idx = y * S + x;
          const base = idx * CH;
          if (!pre[idx]) {
            for (let c = 0; c < CH; c++) g[base + c] = 0;
            continue;
          }
          const xm = x > 0 ? x - 1 : 0;
          const xp = x < S - 1 ? x + 1 : S - 1;
          let postAlive = 0;
          for (let ny = ym; ny <= yp && !postAlive; ny++) {
            const row = ny * S;
            for (let nx = xm; nx <= xp; nx++) {
              if (nxt[(row + nx) * CH + 3] > 0.1) {
                postAlive = 1;
                break;
              }
            }
          }
          if (postAlive) {
            for (let c = 0; c < CH; c++) g[base + c] = nxt[base + c];
            if (g[base + 3] > 0.1) aliveTotal++;
          } else {
            for (let c = 0; c < CH; c++) g[base + c] = 0;
          }
        }
      }

      this.stepCount++;
      this.aliveCount = aliveTotal;
    }

    computeMetrics(targetRGBA) {
      const g = this.grid;
      let mseSum = 0;
      let hidEnergy = 0;
      let active = 0;
      const N = SIZE * SIZE;
      for (let i = 0; i < N; i++) {
        const b = i * CH;
        const tb = i * 4;
        for (let c = 0; c < 4; c++) {
          const d = g[b + c] - targetRGBA[tb + c];
          mseSum += d * d;
        }
        if (g[b + 3] > 0.1) {
          active++;
          for (let c = 4; c < CH; c++) hidEnergy += g[b + c] * g[b + c];
        }
      }
      const mse = mseSum / (N * 4);
      const psnr = -10 * Math.log10(Math.max(mse, 1e-10));
      const rmsHidden = active > 0 ? Math.sqrt(hidEnergy / (active * 12)) : 0;
      return { mse, psnr, alive: active, rmsHidden };
    }
  }

  return {
    SIZE,
    CH,
    HID,
    decodeFloat16Array,
    decodeTargetRGBA,
    makeRng,
    unpackModel,
    NCASim,
  };
}));
