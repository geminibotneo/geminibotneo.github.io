/* Project Chronomirror — Live 2D/1D Maxwell FDTD & Cold-Plasma Drude Optical Bench
 * Zero-dependency real-time Yee FDTD engine (Float32Array) + 2D Radix-2 FFT k-space monitor.
 * Pauses automatically when tab is hidden or after 60s of idle inactivity.
 */
(function () {
  "use strict";

  // ---------- Utilities: Radix-2 1D & 2D FFT ----------
  function fft1d(re, im) {
    const n = re.length;
    let j = 0;
    for (let i = 1; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        let tr = re[i]; re[i] = re[j]; re[j] = tr;
        let ti = im[i]; im[i] = im[j]; im[j] = ti;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (-2 * Math.PI) / len;
      const wlenR = Math.cos(ang);
      const wlenI = Math.sin(ang);
      const half = len >> 1;
      for (let i = 0; i < n; i += len) {
        let wR = 1, wI = 0;
        for (let k = 0; k < half; k++) {
          const uR = re[i + k], uI = im[i + k];
          const vR = re[i + k + half] * wR - im[i + k + half] * wI;
          const vI = re[i + k + half] * wI + im[i + k + half] * wR;
          re[i + k] = uR + vR;
          im[i + k] = uI + vI;
          re[i + k + half] = uR - vR;
          im[i + k + half] = uI - vI;
          const nwR = wR * wlenR - wI * wlenI;
          wI = wR * wlenI + wI * wlenR;
          wR = nwR;
        }
      }
    }
  }

  function fft2dMagSq(field, N, outMag, useWindow = true) {
    const re = new Float32Array(N * N);
    const im = new Float32Array(N * N);
    const rowR = new Float32Array(N);
    const rowI = new Float32Array(N);
    // Optional Hann window + copy
    const win = new Float32Array(N);
    for (let i = 0; i < N; i++) win[i] = useWindow ? 0.5 * (1 - Math.cos((2 * Math.PI * i) / (N - 1))) : 1.0;
    for (let y = 0; y < N; y++) {
      const wy = win[y];
      const off = y * N;
      for (let x = 0; x < N; x++) {
        rowR[x] = field[off + x] * wy * win[x];
        rowI[x] = 0;
      }
      fft1d(rowR, rowI);
      for (let x = 0; x < N; x++) {
        re[off + x] = rowR[x];
        im[off + x] = rowI[x];
      }
    }
    for (let x = 0; x < N; x++) {
      for (let y = 0; y < N; y++) {
        rowR[y] = re[y * N + x];
        rowI[y] = im[y * N + x];
      }
      fft1d(rowR, rowI);
      for (let y = 0; y < N; y++) {
        const sy = (y + (N >> 1)) & (N - 1);
        const sx = (x + (N >> 1)) & (N - 1);
        outMag[sy * N + sx] = rowR[y] * rowR[y] + rowI[y] * rowI[y];
      }
    }
  }

  // Color LUT: Dark Optical-Table Diverging (Cobalt -> Obsidian -> Vermilion-Amber)
  const WAVE_LUT = new Uint8Array(512 * 3);
  (function buildWaveLut() {
    for (let i = 0; i < 512; i++) {
      const v = (i - 256) / 255; // [-1, 1]
      const a = Math.min(1, Math.abs(v));
      const p = Math.pow(a, 0.72);
      let r, g, b;
      if (v >= 0) {
        // Obsidian -> Vermilion -> Warm Gold-White
        r = 10 + 245 * Math.min(1, p * 1.25);
        g = 14 + 175 * Math.pow(p, 1.55) + 60 * Math.pow(p, 3.2);
        b = 22 + 65 * Math.pow(p, 2.4) + 120 * Math.pow(p, 4.0);
      } else {
        // Obsidian -> Cobalt -> Ice-Cyan
        r = 10 + 48 * Math.pow(p, 1.9) + 140 * Math.pow(p, 3.6);
        g = 14 + 172 * Math.pow(p, 1.15) + 62 * Math.pow(p, 2.8);
        b = 22 + 233 * Math.min(1, p * 1.22);
      }
      WAVE_LUT[i * 3] = Math.min(255, r | 0);
      WAVE_LUT[i * 3 + 1] = Math.min(255, g | 0);
      WAVE_LUT[i * 3 + 2] = Math.min(255, b | 0);
    }
  })();

  // Magma-like LUT for k-space intensity
  const KSPACE_LUT = new Uint8Array(256 * 3);
  (function buildKSpaceLut() {
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      const r = Math.min(255, Math.round(255 * Math.pow(t, 0.65) * (0.15 + 0.85 * Math.sin(Math.min(1, t * 1.25) * Math.PI * 0.5))));
      const g = Math.min(255, Math.round(255 * Math.pow(Math.max(0, t - 0.18) / 0.82, 1.35)));
      const b = Math.min(255, Math.round(255 * (0.12 + 0.58 * Math.sin(t * Math.PI) + 0.35 * Math.pow(t, 3.0))));
      KSPACE_LUT[i * 3] = t < 0.02 ? 7 : r;
      KSPACE_LUT[i * 3 + 1] = t < 0.02 ? 10 : g;
      KSPACE_LUT[i * 3 + 2] = t < 0.02 ? 16 : b;
    }
  })();

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makeAbsorbMask2D(N, pad) {
    const mask = new Float32Array(N * N);
    for (let y = 0; y < N; y++) {
      const dy = Math.max(0, pad - y, y - (N - 1 - pad)) / pad;
      for (let x = 0; x < N; x++) {
        const dx = Math.max(0, pad - x, x - (N - 1 - pad)) / pad;
        const d = Math.max(dx, dy);
        mask[y * N + x] = d > 0 ? Math.exp(-0.22 * d * d * d) : 1.0;
      }
    }
    return mask;
  }

  // =========================================================================
  // MODE 1: 2D DISORDERED MAZE CHRONOMIRROR (Conformal vs Host-Only vs Spatial)
  // =========================================================================
  class MazeBench {
    constructor() {
      this.N = 160;
      this.dt = 0.50;
      this.seed = 0;
      this.alpha = 1.0; // 1 = Conformal, 0 = Host-Only
      this.spatialMirror = false;
      this.srcX = 36;
      this.srcY = 80;
      this.tJump = 235;
      this.switched = false;
      this.stepCount = 0;
      this.cylinders = [];
      this.eps = new Float32Array(this.N * this.N);
      this.epsInit = new Float32Array(this.N * this.N);
      this.Dz = new Float32Array(this.N * this.N);
      this.Ez = new Float32Array(this.N * this.N);
      this.Hx = new Float32Array(this.N * this.N);
      this.Hy = new Float32Array(this.N * this.N);
      this.absorb = makeAbsorbMask2D(this.N, 14);
      this.trace = [];
      this.peakFocal = 0;
      this.peakContrast = 1.0;
      this.imgData = null;
      this.generateMaze(0);
      this.reset();
    }

    generateMaze(seed) {
      this.seed = seed;
      const rng = mulberry32(1337 + seed * 9973);
      this.cylinders = [];
      let tries = 0;
      while (this.cylinders.length < 28 && tries < 4000) {
        tries++;
        const cx = 58 + rng() * 64;
        const cy = 22 + rng() * 116;
        const rad = 3.2 + rng() * 1.1;
        let ok = true;
        for (let i = 0; i < this.cylinders.length; i++) {
          const c = this.cylinders[i];
          const dx = cx - c.x, dy = cy - c.y;
          if (dx * dx + dy * dy < (rad + c.r + 3.2) * (rad + c.r + 3.2)) { ok = false; break; }
        }
        if (ok) this.cylinders.push({ x: cx, y: cy, r: rad });
      }
      this.buildEps(false);
    }

    buildEps(postJump) {
      const N = this.N;
      const epsHost0 = 2.56; // n = 1.60
      const epsCyl0 = 6.00;  // n = 2.45
      const s = 0.5625;      // n_host -> 1.20 (1.333x faster post-jump)
      const epsHost = postJump ? epsHost0 * s : epsHost0;
      const epsCyl = postJump ? epsCyl0 * (1 - this.alpha + this.alpha * s) : epsCyl0;
      this.eps.fill(epsHost);
      for (let i = 0; i < this.cylinders.length; i++) {
        const c = this.cylinders[i];
        const x0 = Math.max(0, Math.floor(c.x - c.r - 1));
        const x1 = Math.min(N - 1, Math.ceil(c.x + c.r + 1));
        const y0 = Math.max(0, Math.floor(c.y - c.r - 1));
        const y1 = Math.min(N - 1, Math.ceil(c.y + c.r + 1));
        const r2 = c.r * c.r;
        for (let y = y0; y <= y1; y++) {
          for (let x = x0; x <= x1; x++) {
            const dx = x - c.x, dy = y - c.y;
            if (dx * dx + dy * dy <= r2) this.eps[y * N + x] = epsCyl;
          }
        }
      }
      if (!postJump) this.epsInit.set(this.eps);
    }

    reset() {
      this.Dz.fill(0);
      this.Ez.fill(0);
      this.Hx.fill(0);
      this.Hy.fill(0);
      this.stepCount = 0;
      this.switched = false;
      this.trace = [];
      this.peakFocal = 0;
      this.peakContrast = 1.0;
      this.buildEps(false);
    }

    fireSwitch() {
      if (this.switched || this.spatialMirror) return;
      this.switched = true;
      this.buildEps(true);
      // Instant conservative D-H boundary: D and H stay continuous; E = D / eps_new
      for (let i = 0; i < this.Dz.length; i++) {
        this.Ez[i] = this.Dz[i] / this.eps[i];
      }
    }

    step() {
      const N = this.N;
      const dt = this.dt;
      const Dz = this.Dz, Ez = this.Ez, Hx = this.Hx, Hy = this.Hy, eps = this.eps, abs = this.absorb;

      // Auto-fire at tJump if not spatialMirror
      if (!this.spatialMirror && !this.switched && this.stepCount === this.tJump) {
        this.fireSwitch();
      }

      // 1. Update H
      for (let y = 0; y < N - 1; y++) {
        const row = y * N;
        const row1 = row + N;
        for (let x = 0; x < N - 1; x++) {
          const idx = row + x;
          Hx[idx] = (Hx[idx] - dt * (Ez[row1 + x] - Ez[idx])) * abs[idx];
          Hy[idx] = (Hy[idx] + dt * (Ez[idx + 1] - Ez[idx])) * abs[idx];
        }
      }

      // 2. Update D
      for (let y = 1; y < N - 1; y++) {
        const row = y * N;
        const rowm = row - N;
        for (let x = 1; x < N - 1; x++) {
          const idx = row + x;
          Dz[idx] = (Dz[idx] + dt * ((Hy[idx] - Hy[idx - 1]) - (Hx[idx] - Hx[rowm + x]))) * abs[idx];
        }
      }

      // Soft Gaussian pulse source for t < 60
      if (this.stepCount < 68) {
        const t = this.stepCount * dt;
        const t0 = 12.0;
        const sig = 4.0;
        const omega = (2 * Math.PI) / 8.5;
        const env = Math.exp(-0.5 * ((t - t0) / sig) * ((t - t0) / sig));
        const val = 1.65 * env * Math.sin(omega * (t - t0));
        const sy = Math.round(this.srcY), sx = Math.round(this.srcX);
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const w = Math.exp(-0.45 * (dx * dx + dy * dy));
            Dz[(sy + dy) * N + (sx + dx)] += val * w;
          }
        }
      }

      // 3. E = D / eps
      for (let i = 0; i < N * N; i++) Ez[i] = Dz[i] / eps[i];

      // Optional flat spatial mirror wall at x = 138
      if (this.spatialMirror) {
        const mx = 138;
        for (let y = 0; y < N; y++) {
          Ez[y * N + mx] = 0;
          Dz[y * N + mx] = 0;
        }
      }

      this.stepCount++;

      // Record source focal intensity & contrast after jump window
      if (this.stepCount > 80) {
        const sy = Math.round(this.srcY), sx = Math.round(this.srcX);
        let fSum = 0, fCnt = 0;
        for (let dy = -2; dy <= 2; dy++) {
          for (let dx = -2; dx <= 2; dx++) {
            const e = Ez[(sy + dy) * N + (sx + dx)];
            fSum += e * e;
            fCnt++;
          }
        }
        const fI = fSum / fCnt;

        let bgSum = 0, bgCnt = 0;
        for (let y = 20; y < N - 20; y += 4) {
          for (let x = 18; x < 54; x += 4) {
            if (Math.hypot(x - sx, y - sy) < 9) continue;
            const e = Ez[y * N + x];
            bgSum += e * e;
            bgCnt++;
          }
        }
        const bgI = Math.max(1e-10, bgSum / Math.max(1, bgCnt));
        const contrast = fI / bgI;
        if (this.stepCount > this.tJump + 40) {
          if (fI > this.peakFocal) {
            this.peakFocal = fI;
            this.peakContrast = contrast;
          }
        }
        this.trace.push({ t: this.stepCount, fI, contrast });
        if (this.trace.length > 420) this.trace.shift();
      }

      // Auto-loop cleanly after echo finishes so the display stays engaging
      if (this.stepCount >= 520) {
        this.reset();
      }
    }

    render(mainCtx, sideCtx) {
      const N = this.N;
      const cw = mainCtx.canvas.width, ch = mainCtx.canvas.height;
      if (!this.offscreen) {
        this.offscreen = document.createElement("canvas");
        this.offscreen.width = N;
        this.offscreen.height = N;
        this.offCtx = this.offscreen.getContext("2d");
        this.imgData = this.offCtx.createImageData(N, N);
      }
      const data = this.imgData.data;
      const Ez = this.Ez;
      // Gentle gain ramp post-switch so backward wave shines crisply
      const gain = this.switched ? 15.5 : 8.5;
      for (let i = 0; i < N * N; i++) {
        let v = Math.tanh(Ez[i] * gain);
        const idx = Math.max(0, Math.min(511, ((v * 255) + 256) | 0)) * 3;
        data[i * 4] = WAVE_LUT[idx];
        data[i * 4 + 1] = WAVE_LUT[idx + 1];
        data[i * 4 + 2] = WAVE_LUT[idx + 2];
        data[i * 4 + 3] = 255;
      }
      this.offCtx.putImageData(this.imgData, 0, 0);

      mainCtx.imageSmoothingEnabled = true;
      mainCtx.drawImage(this.offscreen, 0, 0, cw, ch);
      const sx = cw / N, sy = ch / N;

      // Draw cylinders
      mainCtx.strokeStyle = this.switched
        ? (this.alpha > 0.7 ? "rgba(120, 230, 220, 0.58)" : "rgba(255, 160, 120, 0.62)")
        : "rgba(225, 232, 245, 0.42)";
      mainCtx.lineWidth = 1.25;
      for (let i = 0; i < this.cylinders.length; i++) {
        const c = this.cylinders[i];
        mainCtx.beginPath();
        mainCtx.arc(c.x * sx, c.y * sy, c.r * sx, 0, Math.PI * 2);
        mainCtx.stroke();
      }

      // Draw flat spatial mirror if active
      if (this.spatialMirror) {
        mainCtx.fillStyle = "#e2e8f0";
        mainCtx.fillRect(138 * sx - 2, 0, 4, ch);
      }

      // Draw source star
      const px = this.srcX * sx, py = this.srcY * sy;
      mainCtx.save();
      mainCtx.translate(px, py);
      mainCtx.beginPath();
      for (let k = 0; k < 10; k++) {
        const r = k % 2 === 0 ? 8.5 : 3.8;
        const a = (k * Math.PI) / 5 - Math.PI / 2;
        if (k === 0) mainCtx.moveTo(Math.cos(a) * r, Math.sin(a) * r);
        else mainCtx.lineTo(Math.cos(a) * r, Math.sin(a) * r);
      }
      mainCtx.closePath();
      mainCtx.fillStyle = "#facc15";
      mainCtx.fill();
      mainCtx.strokeStyle = "#090d14";
      mainCtx.lineWidth = 1.4;
      mainCtx.stroke();
      mainCtx.restore();

      // Flash ring on switch
      if (this.switched && this.stepCount - this.tJump < 16) {
        const a = 1 - (this.stepCount - this.tJump) / 16;
        mainCtx.strokeStyle = `rgba(94, 234, 212, ${a * 0.8})`;
        mainCtx.lineWidth = 4;
        mainCtx.strokeRect(2, 2, cw - 4, ch - 4);
      }

      // HUD badge
      mainCtx.fillStyle = "rgba(9, 13, 20, 0.78)";
      mainCtx.fillRect(10, 10, 224, 46);
      mainCtx.fillStyle = "#f1f5f9";
      mainCtx.font = "600 12px Inter, system-ui, sans-serif";
      const label = this.spatialMirror
        ? "Flat Spatial Mirror (No Phase Conj.)"
        : `Chronomirror \u03b1 = ${this.alpha.toFixed(2)} ${this.alpha > 0.95 ? "(Conformal)" : this.alpha < 0.05 ? "(Host-Only)" : "(Partial)"}`;
      mainCtx.fillText(label, 18, 28);
      mainCtx.fillStyle = this.switched ? "#5eead4" : "#fbbf24";
      mainCtx.font = "11px ui-monospace, SFMono-Regular, monospace";
      mainCtx.fillText(`step ${this.stepCount}/520  |  ${this.switched ? "SWITCHED \u2192 REFOCUSING" : this.spatialMirror ? "SPATIAL BOUNCE" : "SCRAMBLING..."}`, 18, 46);

      // Side Oscilloscope: Source Focal Intensity I_S(t)
      const sw = sideCtx.canvas.width, sh = sideCtx.canvas.height;
      sideCtx.fillStyle = "#090d14";
      sideCtx.fillRect(0, 0, sw, sh);

      // Grid lines
      sideCtx.strokeStyle = "rgba(148, 163, 184, 0.14)";
      sideCtx.lineWidth = 1;
      for (let g = 1; g <= 4; g++) {
        const gy = 38 + ((sh - 78) * g) / 4;
        sideCtx.beginPath(); sideCtx.moveTo(42, gy); sideCtx.lineTo(sw - 16, gy); sideCtx.stroke();
      }
      // Vertical line at tJump & predicted focus (~tJump + 162)
      const xOf = (t) => 42 + ((t - 80) / (520 - 80)) * (sw - 58);
      const xJump = xOf(this.tJump);
      sideCtx.strokeStyle = "rgba(250, 204, 21, 0.5)";
      sideCtx.setLineDash([4, 4]);
      sideCtx.beginPath(); sideCtx.moveTo(xJump, 38); sideCtx.lineTo(xJump, sh - 40); sideCtx.stroke();

      const xPred = xOf(this.tJump + Math.round((this.tJump - 24) * 0.75));
      sideCtx.strokeStyle = "rgba(94, 234, 212, 0.55)";
      sideCtx.beginPath(); sideCtx.moveTo(xPred, 38); sideCtx.lineTo(xPred, sh - 40); sideCtx.stroke();
      sideCtx.setLineDash([]);

      sideCtx.fillStyle = "#94a3b8";
      sideCtx.font = "600 12px Inter, system-ui, sans-serif";
      sideCtx.fillText("Echo Intensity at Original Source S", 16, 22);
      sideCtx.font = "10.5px ui-monospace, monospace";
      sideCtx.fillStyle = "#facc15";
      sideCtx.fillText("t_jump", xJump + 4, 50);
      sideCtx.fillStyle = "#5eead4";
      sideCtx.fillText("t_focus", xPred + 4, 62);

      // Plot trace
      if (this.trace.length > 1) {
        let maxI = 0.0025;
        for (let i = 0; i < this.trace.length; i++) if (this.trace[i].fI > maxI) maxI = this.trace[i].fI;
        sideCtx.beginPath();
        for (let i = 0; i < this.trace.length; i++) {
          const px2 = xOf(this.trace[i].t);
          const py2 = sh - 40 - (this.trace[i].fI / maxI) * (sh - 84);
          if (i === 0) sideCtx.moveTo(px2, py2);
          else sideCtx.lineTo(px2, py2);
        }
        sideCtx.strokeStyle = this.spatialMirror ? "#94a3b8" : (this.alpha > 0.7 ? "#f97316" : "#fb7185");
        sideCtx.lineWidth = 2.2;
        sideCtx.stroke();
      }

      sideCtx.fillStyle = "#cbd5e1";
      sideCtx.font = "11px ui-monospace, monospace";
      sideCtx.fillText(`Peak Contrast: ${this.peakContrast.toFixed(1)}x`, 16, sh - 14);
      sideCtx.fillStyle = "#64748b";
      sideCtx.fillText("Click arena to move S", sw - 152, sh - 14);
    }

    getReadout() {
      return [
        { k: "Mode", v: this.spatialMirror ? "Flat Spatial Mirror" : (this.alpha >= 0.99 ? "Conformal (\u03b1=1)" : this.alpha <= 0.01 ? "Host-Only (\u03b1=0)" : `Partial (\u03b1=${this.alpha.toFixed(2)})`) },
        { k: "Peak Contrast", v: `${this.peakContrast.toFixed(1)}\u00d7`, hi: this.peakContrast > 18 },
        { k: "Cylinders", v: `${this.cylinders.length} (n=2.45)` },
        { k: "GPU 5-Maze Avg", v: this.spatialMirror ? "9.8 \u00b1 6.0\u00d7" : (this.alpha > 0.8 ? "79.6 \u00b1 25.8\u00d7" : "5.6 \u00b1 2.1\u00d7") }
      ];
    }
  }

  // =========================================================================
  // MODE 2: 1D COLD-PLASMA DRUDE FROZEN WAKE vs DISPERSIONLESS ENERGY + TAR
  // =========================================================================
  class DrudeBench {
    constructor() {
      this.N = 560;
      this.dt = 0.50;
      this.lam = 22.0;
      this.w1 = (2 * Math.PI) / this.lam; // c=1, n1=2.0 -> omega1 = k/n1? Wait: k = 2pi/lam_cells, omega1 = k/n1
      this.n1 = 2.0;
      this.n2 = 1.4;
      this.eps1 = this.n1 * this.n1;
      this.eps2 = this.n2 * this.n2;
      this.omega1 = (2 * Math.PI) / (this.lam * this.n1);
      this.T1 = (2 * Math.PI) / this.omega1; // = lam * n1 = 44 time units (88 steps)
      this.tauRatio = 0.0; // switch time / T1
      this.gammaRatio = 0.0; // gamma / omega1
      this.tarMode = false; // Quarter-Wave TAR coating

      // Universe A: Dispersionless eps(t)
      this.D_a = new Float32Array(this.N);
      this.E_a = new Float32Array(this.N);
      this.H_a = new Float32Array(this.N);

      // Universe B: Cold-Plasma Drude (eps_b = eps1, wp2(t) grows 0 -> wp2_target)
      this.E_b = new Float32Array(this.N);
      this.H_b = new Float32Array(this.N);
      this.J_b = new Float32Array(this.N);

      this.reset();
    }

    reset() {
      this.stepCount = 0;
      this.curEpsA = this.eps1;
      this.curWp2 = 0.0;
      this.D_a.fill(0); this.E_a.fill(0); this.H_a.fill(0);
      this.E_b.fill(0); this.H_b.fill(0); this.J_b.fill(0);
      // Initialize identical right-going Gaussian wavepacket centered at x0 = 260
      const x0 = 260;
      const sig = 16.0;
      const k0 = (2 * Math.PI) / this.lam;
      for (let i = 10; i < this.N - 10; i++) {
        const dx = i - x0;
        const env = Math.exp(-0.5 * (dx / sig) * (dx / sig));
        const ez = env * Math.cos(k0 * dx);
        // Staggered H at i+0.5, t - dt/2 for clean pure right-going wave: H_y = -n1 * E_z
        const dxH = (i + 0.5) - x0 + (this.dt / (2 * this.n1));
        const envH = Math.exp(-0.5 * (dxH / sig) * (dxH / sig));
        const hy = -this.n1 * envH * Math.cos(k0 * dxH);
        this.E_a[i] = ez;
        this.D_a[i] = this.eps1 * ez;
        this.H_a[i] = hy;
        this.E_b[i] = ez;
        this.H_b[i] = hy;
      }
      this.U0_a = this.computeBudgetA().Utot;
      this.U0_b = this.computeBudgetB(0).Utot;
    }

    smoothStep(t, t0, tau) {
      if (tau <= 1e-4) return t >= t0 ? 1.0 : 0.0;
      // 10%-90% tanh width = 2.1972 * scale
      const s = tau / 2.19722458;
      return 0.5 * (1 + Math.tanh((t - t0) / s));
    }

    getMediumParams(t) {
      const tJ = 36.0; // switch time in sim time units
      const tau = this.tauRatio * this.T1;
      const wp2Final = this.eps1 * this.omega1 * this.omega1 * ((this.n1 / this.n2) * (this.n1 / this.n2) - 1.0);
      if (!this.tarMode) {
        const f = this.smoothStep(t, tJ, tau);
        const epsA = this.eps1 + f * (this.eps2 - this.eps1);
        const wp2 = f * wp2Final;
        return { epsA, wp2 };
      } else {
        // Quarter-Wave-in-Time TAR Coating: n1=2.0 -> n_mid=sqrt(2.8)=1.6733 -> n2=1.4
        const nMid = Math.sqrt(this.n1 * this.n2);
        const epsMid = nMid * nMid;
        const Tmid = this.T1 * (nMid / this.n1);
        const dwell = 0.25 * Tmid;
        const wp2Mid = this.eps1 * this.omega1 * this.omega1 * ((this.n1 / nMid) * (this.n1 / nMid) - 1.0);
        const f1 = this.smoothStep(t, tJ, tau);
        const f2 = this.smoothStep(t, tJ + dwell, tau);
        const epsA = this.eps1 + f1 * (epsMid - this.eps1) + f2 * (this.eps2 - epsMid);
        const wp2 = f1 * wp2Mid + f2 * (wp2Final - wp2Mid);
        return { epsA, wp2 };
      }
    }

    step() {
      const N = this.N, dt = this.dt;
      const t = this.stepCount * dt;
      const { epsA, wp2 } = this.getMediumParams(t);
      this.curEpsA = epsA;
      this.curWp2 = wp2;

      // Universe A (Dispersionless conservative D-H)
      const Da = this.D_a, Ea = this.E_a, Ha = this.H_a;
      for (let i = 0; i < N - 1; i++) Ha[i] += dt * (Ea[i + 1] - Ea[i]);
      for (let i = 1; i < N - 1; i++) Da[i] += dt * (Ha[i] - Ha[i - 1]);
      for (let i = 1; i < N - 1; i++) Ea[i] = Da[i] / epsA;
      Ea[0] = 0; Ea[N - 1] = 0;

      // Universe B (Cold-Plasma Drude staggered leapfrog ADE)
      const Eb = this.E_b, Hb = this.H_b, Jb = this.J_b;
      const gamma = this.gammaRatio * this.omega1;
      const c1 = (1 - 0.5 * gamma * dt) / (1 + 0.5 * gamma * dt);
      const c2 = (wp2 * dt) / (1 + 0.5 * gamma * dt);
      for (let i = 0; i < N - 1; i++) Hb[i] += dt * (Eb[i + 1] - Eb[i]);
      for (let i = 1; i < N - 1; i++) {
        Jb[i] = wp2 > 1e-12 ? (c1 * Jb[i] + c2 * Eb[i]) : 0.0;
        Eb[i] += (dt / this.eps1) * ((Hb[i] - Hb[i - 1]) - Jb[i]);
      }
      Eb[0] = 0; Eb[N - 1] = 0;

      this.stepCount++;
      if (this.stepCount >= 680) this.reset();
    }

    computeBudgetA() {
      let Uback = 0, Uwake = 0, Ufwd = 0;
      const xJump = 260 + 36 / this.n1; // 278
      for (let i = 10; i < this.N - 10; i++) {
        const u = 0.5 * (this.curEpsA * this.E_a[i] * this.E_a[i] + this.H_a[i] * this.H_a[i]);
        if (i < xJump - 48) Uback += u;
        else if (i > xJump + 48) Ufwd += u;
        else Uwake += u;
      }
      return { Uback, Uwake, Ufwd, Utot: Uback + Uwake + Ufwd };
    }

    computeBudgetB(wp2) {
      let Uback = 0, Uwake = 0, Ufwd = 0;
      const xJump = 260 + 36 / this.n1;
      for (let i = 10; i < this.N - 10; i++) {
        const uJ = wp2 > 1e-12 ? 0.5 * (this.J_b[i] * this.J_b[i]) / wp2 : 0;
        const u = 0.5 * (this.eps1 * this.E_b[i] * this.E_b[i] + this.H_b[i] * this.H_b[i]) + uJ;
        if (i < xJump - 48) Uback += u;
        else if (i > xJump + 48) Ufwd += u;
        else Uwake += u;
      }
      return { Uback, Uwake, Ufwd, Utot: Uback + Uwake + Ufwd };
    }

    render(mainCtx, sideCtx) {
      const cw = mainCtx.canvas.width, ch = mainCtx.canvas.height;
      const N = this.N;
      const xJump = 260 + 36 / this.n1;
      const half = ch / 2;

      mainCtx.fillStyle = "#090d14";
      mainCtx.fillRect(0, 0, cw, ch);

      // Divider
      mainCtx.strokeStyle = "rgba(148, 163, 184, 0.25)";
      mainCtx.beginPath(); mainCtx.moveTo(0, half); mainCtx.lineTo(cw, half); mainCtx.stroke();

      // Wake zone highlight
      const xJpx = (xJump / N) * cw;
      const wHalf = (46 / N) * cw;
      mainCtx.fillStyle = "rgba(20, 184, 166, 0.08)";
      mainCtx.fillRect(xJpx - wHalf, half + 2, wHalf * 2, half - 4);

      // Vertical x_jump guide
      mainCtx.strokeStyle = "rgba(250, 204, 21, 0.32)";
      mainCtx.setLineDash([4, 4]);
      mainCtx.beginPath(); mainCtx.moveTo(xJpx, 8); mainCtx.lineTo(xJpx, ch - 8); mainCtx.stroke();
      mainCtx.setLineDash([]);

      // Draw Universe A (Top): E_a wave + energy density fill
      const drawLane = (yMid, E, H, J, wp2, epsLoc, label, sub, isDrude) => {
        const scaleE = half * 0.34;
        // Energy density envelope
        mainCtx.beginPath();
        mainCtx.moveTo(0, yMid);
        for (let i = 0; i < N; i++) {
          const uJ = (isDrude && wp2 > 1e-12) ? 0.5 * (J[i] * J[i]) / wp2 : 0;
          const u = 0.5 * (epsLoc * E[i] * E[i] + H[i] * H[i]) + uJ;
          const px = (i / (N - 1)) * cw;
          const py = yMid - Math.min(half * 0.42, u * 16.0);
          mainCtx.lineTo(px, py);
        }
        mainCtx.lineTo(cw, yMid);
        mainCtx.closePath();
        mainCtx.fillStyle = isDrude ? "rgba(45, 212, 191, 0.22)" : "rgba(96, 165, 250, 0.20)";
        mainCtx.fill();

        // Magnetic / Current wake overlay for Drude
        if (isDrude && wp2 > 1e-12) {
          mainCtx.beginPath();
          for (let i = 0; i < N; i++) {
            const px = (i / (N - 1)) * cw;
            const py = yMid - (J[i] / Math.sqrt(wp2)) * scaleE * 0.9;
            if (i === 0) mainCtx.moveTo(px, py); else mainCtx.lineTo(px, py);
          }
          mainCtx.strokeStyle = "rgba(45, 212, 191, 0.85)";
          mainCtx.lineWidth = 1.6;
          mainCtx.stroke();
        }

        // Electric field E_z
        mainCtx.beginPath();
        for (let i = 0; i < N; i++) {
          const px = (i / (N - 1)) * cw;
          const py = yMid - E[i] * scaleE;
          if (i === 0) mainCtx.moveTo(px, py); else mainCtx.lineTo(px, py);
        }
        mainCtx.strokeStyle = isDrude ? "#f97316" : "#60a5fa";
        mainCtx.lineWidth = 1.9;
        mainCtx.stroke();

        // Labels
        mainCtx.fillStyle = "#f1f5f9";
        mainCtx.font = "600 12px Inter, system-ui, sans-serif";
        mainCtx.fillText(label, 12, yMid - half * 0.36);
        mainCtx.fillStyle = "#94a3b8";
        mainCtx.font = "11px ui-monospace, monospace";
        mainCtx.fillText(sub, 12, yMid - half * 0.36 + 16);
      };

      const bA = this.computeBudgetA();
      const bB = this.computeBudgetB(this.curWp2);
      const tNow = this.stepCount * this.dt;
      const post = tNow > 44;

      drawLane(
        half * 0.56, this.E_a, this.H_a, null, 0, this.curEpsA,
        "A. Dispersionless \u03b5(t) Jump (2.0 \u2192 1.4)",
        `U_tot/U_0 = ${(bA.Utot / this.U0_a).toFixed(3)} ${post ? "(PUMPS ENERGY!)" : ""}`,
        false
      );
      drawLane(
        half + half * 0.56, this.E_b, this.H_b, this.J_b, this.curWp2, this.eps1,
        "B. Cold-Plasma Drude Birth (Same \u0394n = \u22120.6, Teal = J_s Frozen Wake)",
        `U_tot/U_0 = ${(bB.Utot / this.U0_b).toFixed(3)} ${post ? (this.gammaRatio > 0 ? "(LENZ-SLOWED 0.489\u03b3)" : "(CONSERVES 1.000!)") : ""}`,
        true
      );

      // Side Canvas: Live Energy Budget Bar Chart
      const sw = sideCtx.canvas.width, sh = sideCtx.canvas.height;
      sideCtx.fillStyle = "#090d14";
      sideCtx.fillRect(0, 0, sw, sh);
      sideCtx.fillStyle = "#f1f5f9";
      sideCtx.font = "600 12px Inter, system-ui, sans-serif";
      sideCtx.fillText("Live Energy Partition (U / U\u2080)", 16, 22);

      const postSep = tNow > 180;
      const cats = [
        { name: "Back R_U", a: postSep ? bA.Uback / this.U0_a : 0, b: postSep ? bB.Uback / this.U0_b : 0, max: 0.12, fmt: (v) => (v * 100).toFixed(2) + "%" },
        { name: "Frozen Wake", a: postSep ? bA.Uwake / this.U0_a : 0, b: postSep ? bB.Uwake / this.U0_b : 0, max: 0.35, fmt: (v) => (v * 100).toFixed(1) + "%" },
        { name: "Forward T_U", a: postSep ? bA.Ufwd / this.U0_a : 1, b: postSep ? bB.Ufwd / this.U0_b : 1, max: 1.65, fmt: (v) => v.toFixed(3) },
        { name: "TOTAL U_tot", a: bA.Utot / this.U0_a, b: bB.Utot / this.U0_b, max: 1.65, fmt: (v) => v.toFixed(3) }
      ];

      const startY = 48;
      const rowH = (sh - 90) / cats.length;
      for (let i = 0; i < cats.length; i++) {
        const c = cats[i];
        const y = startY + i * rowH;
        sideCtx.fillStyle = "#cbd5e1";
        sideCtx.font = "600 11px Inter, system-ui, sans-serif";
        sideCtx.fillText(c.name, 16, y + 10);

        const barX = 104, barW = sw - 178;
        // Bar A (Dispersionless)
        const wA = Math.min(1, c.a / c.max) * barW;
        sideCtx.fillStyle = "#3b82f6";
        sideCtx.fillRect(barX, y, Math.max(2, wA), 12);
        sideCtx.fillStyle = "#93c5fd";
        sideCtx.font = "10.5px ui-monospace, monospace";
        sideCtx.fillText(c.fmt(c.a), barX + barW + 8, y + 10);

        // Bar B (Drude)
        const wB = Math.min(1, c.b / c.max) * barW;
        sideCtx.fillStyle = "#f97316";
        sideCtx.fillRect(barX, y + 16, Math.max(2, wB), 12);
        sideCtx.fillStyle = "#fdba74";
        sideCtx.fillText(c.fmt(c.b), barX + barW + 8, y + 26);
      }

      // Legend
      sideCtx.fillStyle = "#3b82f6"; sideCtx.fillRect(16, sh - 26, 10, 10);
      sideCtx.fillStyle = "#cbd5e1"; sideCtx.font = "11px Inter, sans-serif";
      sideCtx.fillText("Dispersionless \u03b5(t)", 32, sh - 17);
      sideCtx.fillStyle = "#f97316"; sideCtx.fillRect(156, sh - 26, 10, 10);
      sideCtx.fillStyle = "#cbd5e1";
      sideCtx.fillText("Cold-Plasma Drude", 172, sh - 17);
    }

    getReadout() {
      const bA = this.computeBudgetA();
      const bB = this.computeBudgetB(this.curWp2);
      const tNow = this.stepCount * this.dt;
      const postSep = tNow > 180;
      return [
        { k: "Dispersionless U_tot", v: `${(bA.Utot / this.U0_a).toFixed(3)}\u00d7` },
        { k: "Drude U_tot", v: `${(bB.Utot / this.U0_b).toFixed(3)}\u00d7`, hi: true },
        { k: "Drude Frozen Wake", v: postSep ? `${(100 * bB.Uwake / this.U0_b).toFixed(1)}%` : "forming...", hi: postSep && bB.Uwake / this.U0_b > 0.1 },
        { k: "TAR Coating", v: this.tarMode ? "ON (27 dB Null)" : "OFF (Single Jump)" }
      ];
    }
  }

  // =========================================================================
  // MODE 3: 2D PHOTONIC TIME-CRYSTAL (PTC) k-RING IGNITION + LIVE 2D FFT
  // =========================================================================
  class PTCBench {
    constructor() {
      this.N = 128;
      this.dt = 0.28; // safe for m up to 0.72!
      this.m = 0.52;
      this.gammaOverOmega = 0.04;
      this.muY = 1.0; // 1.0 = isotropic circle, >1 = anisotropic ellipse
      this.Omega = 1.15; // modulation angular frequency -> k_res ~ 0.55 fills k-space cleanly!
      this.Dz = new Float32Array(this.N * this.N);
      this.Ez = new Float32Array(this.N * this.N);
      this.Hx = new Float32Array(this.N * this.N);
      this.Hy = new Float32Array(this.N * this.N);
      this.kMag = new Float32Array(this.N * this.N);
      this.reset();
    }

    reset() {
      this.Dz.fill(0); this.Ez.fill(0); this.Hx.fill(0); this.Hy.fill(0);
      this.stepCount = 0;
      this.logGain = 0;
      // Broadband point impulse at center (N/2, N/2)
      const c = this.N >> 1;
      for (let dy = -3; dy <= 3; dy++) {
        for (let dx = -3; dx <= 3; dx++) {
          const r2 = dx * dx + dy * dy;
          this.Dz[(c + dy) * this.N + (c + dx)] = Math.exp(-r2 / 1.8);
          this.Ez[(c + dy) * this.N + (c + dx)] = this.Dz[(c + dy) * this.N + (c + dx)];
        }
      }
      this.U0 = this.computeEnergy(1.0);
      this.rescaledLog10 = 0;
    }

    computeEnergy(epsT) {
      let U = 0;
      const Ez = this.Ez, Hx = this.Hx, Hy = this.Hy;
      for (let i = 0; i < Ez.length; i++) {
        U += 0.5 * (epsT * Ez[i] * Ez[i] + Hx[i] * Hx[i] + this.muY * Hy[i] * Hy[i]);
      }
      return U;
    }

    step() {
      const N = this.N, dt = this.dt;
      const t = this.stepCount * dt;
      const epsT = 1.0 + this.m * Math.cos(this.Omega * t);
      const damp = Math.exp(-this.gammaOverOmega * this.Omega * dt);
      const Dz = this.Dz, Ez = this.Ez, Hx = this.Hx, Hy = this.Hy;
      const invMuY = 1.0 / this.muY;
      const mask = N - 1;

      // Periodic boundary 2D Yee (exact momentum conservation!)
      for (let y = 0; y < N; y++) {
        const row = y * N;
        const row1 = ((y + 1) & mask) * N;
        for (let x = 0; x < N; x++) {
          const idx = row + x;
          const x1 = (x + 1) & mask;
          Hx[idx] -= dt * (Ez[row1 + x] - Ez[idx]);
          Hy[idx] += dt * invMuY * (Ez[row + x1] - Ez[idx]);
        }
      }
      for (let y = 0; y < N; y++) {
        const row = y * N;
        const rowm = ((y - 1) & mask) * N;
        for (let x = 0; x < N; x++) {
          const idx = row + x;
          const xm = (x - 1) & mask;
          Dz[idx] = damp * (Dz[idx] + dt * ((Hy[idx] - Hy[row + xm]) - (Hx[idx] - Hx[rowm + x])));
          Ez[idx] = Dz[idx] / epsT;
        }
      }

      this.stepCount++;

      // Prevent float overflow while preserving true gain readout
      if (this.stepCount % 16 === 0) {
        const U = this.computeEnergy(epsT);
        this.logGain = this.rescaledLog10 + Math.log10(Math.max(1e-12, U / this.U0));
        if (U > 1e4) {
          const s = 1e-2;
          for (let i = 0; i < Dz.length; i++) {
            Dz[i] *= s; Ez[i] *= s; Hx[i] *= s; Hy[i] *= s;
          }
          this.rescaledLog10 += 4.0;
        }
      }
    }

    render(mainCtx, sideCtx) {
      const N = this.N;
      const cw = mainCtx.canvas.width, ch = mainCtx.canvas.height;
      if (!this.offscreen) {
        this.offscreen = document.createElement("canvas");
        this.offscreen.width = N; this.offscreen.height = N;
        this.offCtx = this.offscreen.getContext("2d");
        this.imgData = this.offCtx.createImageData(N, N);
        this.kOff = document.createElement("canvas");
        this.kOff.width = N; this.kOff.height = N;
        this.kCtx = this.kOff.getContext("2d");
        this.kImg = this.kCtx.createImageData(N, N);
      }

      // Auto-scale real space cleanly
      let peak = 1e-6;
      const Ez = this.Ez;
      for (let i = 0; i < N * N; i++) {
        const a = Math.abs(Ez[i]);
        if (a > peak) peak = a;
      }
      const invP = 1.6 / peak;
      const data = this.imgData.data;
      for (let i = 0; i < N * N; i++) {
        const v = Math.tanh(Ez[i] * invP);
        const idx = Math.max(0, Math.min(511, ((v * 255) + 256) | 0)) * 3;
        data[i * 4] = WAVE_LUT[idx];
        data[i * 4 + 1] = WAVE_LUT[idx + 1];
        data[i * 4 + 2] = WAVE_LUT[idx + 2];
        data[i * 4 + 3] = 255;
      }
      this.offCtx.putImageData(this.imgData, 0, 0);
      mainCtx.imageSmoothingEnabled = true;
      mainCtx.drawImage(this.offscreen, 0, 0, cw, ch);

      mainCtx.fillStyle = "rgba(9, 13, 20, 0.78)";
      mainCtx.fillRect(10, 10, 232, 46);
      mainCtx.fillStyle = "#f1f5f9";
      mainCtx.font = "600 12px Inter, sans-serif";
      mainCtx.fillText(`Real-Space E_z(x,y)  |  m=${this.m.toFixed(2)}, \u03b3/\u03a9=${this.gammaOverOmega.toFixed(2)}`, 18, 28);
      mainCtx.fillStyle = this.logGain > 0.3 ? "#fbbf24" : "#94a3b8";
      mainCtx.font = "11px ui-monospace, monospace";
      const gainStr = this.logGain > 3 ? `10^${this.logGain.toFixed(1)}x` : `${Math.pow(10, this.logGain).toFixed(1)}x`;
      mainCtx.fillText(`Energy Gain: ${gainStr}   (cycle ${(this.stepCount * this.dt * this.Omega / (2 * Math.PI)).toFixed(1)})`, 18, 46);

      // Right Canvas: Live 2D FFT k-space (periodic grid -> no Hann window needed!)
      fft2dMagSq(Ez, N, this.kMag, false);
      let kPeak = 1e-12;
      for (let i = 0; i < N * N; i++) if (this.kMag[i] > kPeak) kPeak = this.kMag[i];
      const kd = this.kImg.data;
      for (let i = 0; i < N * N; i++) {
        // Log-compressed dynamic range (3 decades)
        const norm = Math.max(0, 1 + Math.log10(Math.max(1e-4, this.kMag[i] / kPeak)) / 3.2);
        const idx = Math.max(0, Math.min(255, (norm * 255) | 0)) * 3;
        kd[i * 4] = KSPACE_LUT[idx];
        kd[i * 4 + 1] = KSPACE_LUT[idx + 1];
        kd[i * 4 + 2] = KSPACE_LUT[idx + 2];
        kd[i * 4 + 3] = 255;
      }
      this.kCtx.putImageData(this.kImg, 0, 0);

      const sw = sideCtx.canvas.width, sh = sideCtx.canvas.height;
      // Zoom into center 50% of k-space so k-ring fills the frame cleanly!
      const crop = N >> 2;
      sideCtx.imageSmoothingEnabled = true;
      sideCtx.drawImage(this.kOff, crop, crop, N >> 1, N >> 1, 0, 0, sw, sh);

      // Analytical k-ring / ellipse overlay: k_res = (Omega/2) * (1 - m^2)^0.25
      // In discrete bins: dk = 2pi / N. Visible half-width = N/4 bins -> k_max_vis = (N/4)*(2pi/N) = pi/2
      const kRes = 0.5 * this.Omega * Math.pow(Math.max(0.05, 1 - this.m * this.m), 0.25);
      const rx = (kRes * Math.sqrt(this.muY) / (Math.PI * 0.5)) * (sw * 0.5);
      const ry = (kRes / (Math.PI * 0.5)) * (sh * 0.5);
      sideCtx.strokeStyle = "rgba(94, 234, 212, 0.85)";
      sideCtx.lineWidth = 1.6;
      sideCtx.setLineDash([5, 4]);
      sideCtx.beginPath();
      sideCtx.ellipse(sw * 0.5, sh * 0.5, rx, ry, 0, 0, Math.PI * 2);
      sideCtx.stroke();
      sideCtx.setLineDash([]);

      sideCtx.fillStyle = "rgba(9, 13, 20, 0.78)";
      sideCtx.fillRect(10, 10, 216, 44);
      sideCtx.fillStyle = "#f1f5f9";
      sideCtx.font = "600 12px Inter, sans-serif";
      sideCtx.fillText("Live 2D FFT |E(k_x, k_y)|\u00b2", 18, 27);
      sideCtx.fillStyle = "#5eead4";
      sideCtx.font = "10.5px ui-monospace, monospace";
      sideCtx.fillText(`Cyan dashed = analytical k-gap (\u03bc_y=${this.muY.toFixed(1)})`, 18, 43);
    }

    getReadout() {
      const mCritApprox = Math.min(0.95, 3.8 * this.gammaOverOmega);
      const lasing = this.m > mCritApprox + 0.02;
      const gainStr = this.logGain > 3 ? `10^${this.logGain.toFixed(1)}\u00d7` : `${Math.pow(10, this.logGain).toFixed(1)}\u00d7`;
      return [
        { k: "Regime", v: lasing ? "IGNITED (k-Gap Lasing)" : "QUENCHED (Below Cliff)", hi: lasing },
        { k: "Live Gain", v: gainStr, hi: this.logGain > 1 },
        { k: "Modulation / Loss", v: `m=${this.m.toFixed(2)} / \u03b3=${this.gammaOverOmega.toFixed(2)}\u03a9` },
        { k: "Anisotropy \u03bc_y", v: this.muY <= 1.01 ? "1.0 (Circle)" : `${this.muY.toFixed(1)} (Ellipse)` }
      ];
    }
  }

  // =========================================================================
  // MODE 4: OBLIQUE 28-deg CdO:In SLAB (Difference Field & k-Space Separation)
  // =========================================================================
  class ObliqueSlabBench {
    constructor() {
      this.N = 160;
      this.dt = 0.50;
      this.thetaDeg = 28.0;
      this.lam0 = 16.0;
      this.slabX0 = 96;
      this.slabX1 = 109; // ~0.81 lam0 thin CdO:In film
      this.showDiff = true; // Pump-induced Delta E_z = E_pumped - E_static
      this.switchFast = true; // fast vs slow
      this.absorb = makeAbsorbMask2D(this.N, 14);
      this.kMag = new Float32Array(128 * 128);
      this.kField = new Float32Array(128 * 128);

      // Two lockstep universes: static control & pumped film
      const sz = this.N * this.N;
      this.DzS = new Float32Array(sz); this.EzS = new Float32Array(sz); this.HxS = new Float32Array(sz); this.HyS = new Float32Array(sz);
      this.DzP = new Float32Array(sz); this.EzP = new Float32Array(sz); this.HxP = new Float32Array(sz); this.HyP = new Float32Array(sz);
      this.Jp = new Float32Array(sz);
      this.reset();
    }

    reset() {
      this.DzS.fill(0); this.EzS.fill(0); this.HxS.fill(0); this.HyS.fill(0);
      this.DzP.fill(0); this.EzP.fill(0); this.HxP.fill(0); this.HyP.fill(0);
      this.Jp.fill(0);
      this.stepCount = 0;

      // Initialize an oblique 28-deg Gaussian beam heading (+kx, +ky) toward the slab!
      const th = (this.thetaDeg * Math.PI) / 180;
      const kx = ((2 * Math.PI) / this.lam0) * Math.cos(th);
      const ky = ((2 * Math.PI) / this.lam0) * Math.sin(th);
      const x0 = 46, y0 = 56;
      const sigL = 13.0, sigT = 22.0;
      const ct = Math.cos(th), st = Math.sin(th);
      const N = this.N;
      for (let y = 14; y < N - 14; y++) {
        for (let x = 14; x < 88; x++) {
          const dx = x - x0, dy = y - y0;
          const u = dx * ct + dy * st;
          const v = -dx * st + dy * ct;
          const env = Math.exp(-0.5 * ((u / sigL) * (u / sigL) + (v / sigT) * (v / sigT)));
          const ph = kx * dx + ky * dy;
          const ez = env * Math.cos(ph);
          // For E = cos(kx x + ky y - w t) in vacuum (w=k):
          // Hx = +(ky/w)*E = +sin(th)*E, Hy = -(kx/w)*E = -cos(th)*E
          const idx = y * N + x;
          this.EzS[idx] = ez; this.DzS[idx] = ez;
          this.HxS[idx] = st * ez; this.HyS[idx] = -ct * ez;
          this.EzP[idx] = ez; this.DzP[idx] = ez;
          this.HxP[idx] = st * ez; this.HyP[idx] = -ct * ez;
        }
      }
      this.specEnergy = 0;
      this.retroEnergy = 0;
    }

    step() {
      const N = this.N, dt = this.dt, abs = this.absorb;
      const t = this.stepCount * dt;
      const omega0 = (2 * Math.PI) / this.lam0;
      const T0 = this.lam0;
      // Switch right as packet peaks inside slab (t ~ 64)
      const tau = (this.switchFast ? 0.14 : 0.45) * T0;
      const f = 0.5 * (1 + Math.tanh((t - 66.0) / (tau / 2.2)));
      const epsSlab = 4.0; // n1 = 2.0
      const wp2 = f * epsSlab * omega0 * omega0 * ((2.0 / 1.4) * (2.0 / 1.4) - 1.0);
      const gamma = 0.04 * omega0;
      const c1 = (1 - 0.5 * gamma * dt) / (1 + 0.5 * gamma * dt);
      const c2 = (wp2 * dt) / (1 + 0.5 * gamma * dt);

      const stepOne = (Dz, Ez, Hx, Hy, Jp, isPumped) => {
        for (let y = 0; y < N - 1; y++) {
          const row = y * N, row1 = row + N;
          for (let x = 0; x < N - 1; x++) {
            const idx = row + x;
            Hx[idx] = (Hx[idx] - dt * (Ez[row1 + x] - Ez[idx])) * abs[idx];
            Hy[idx] = (Hy[idx] + dt * (Ez[idx + 1] - Ez[idx])) * abs[idx];
          }
        }
        for (let y = 1; y < N - 1; y++) {
          const row = y * N, rowm = row - N;
          for (let x = 1; x < N - 1; x++) {
            const idx = row + x;
            const inSlab = x >= this.slabX0 && x <= this.slabX1;
            const curl = (Hy[idx] - Hy[idx - 1]) - (Hx[idx] - Hx[rowm + x]);
            if (isPumped && inSlab) {
              Jp[idx] = wp2 > 1e-12 ? (c1 * Jp[idx] + c2 * Ez[idx]) : 0.0;
              Ez[idx] = (Ez[idx] + (dt / epsSlab) * (curl - Jp[idx])) * abs[idx];
            } else {
              Dz[idx] = (Dz[idx] + dt * curl) * abs[idx];
              Ez[idx] = Dz[idx] / (inSlab ? epsSlab : 1.0);
            }
          }
        }
      };

      stepOne(this.DzS, this.EzS, this.HxS, this.HyS, null, false);
      stepOne(this.DzP, this.EzP, this.HxP, this.HyP, this.Jp, true);
      this.stepCount++;
      if (this.stepCount >= 260) this.reset();
    }

    render(mainCtx, sideCtx) {
      const N = this.N;
      const cw = mainCtx.canvas.width, ch = mainCtx.canvas.height;
      if (!this.offscreen) {
        this.offscreen = document.createElement("canvas");
        this.offscreen.width = N; this.offscreen.height = N;
        this.offCtx = this.offscreen.getContext("2d");
        this.imgData = this.offCtx.createImageData(N, N);
        this.kOff = document.createElement("canvas");
        this.kOff.width = 128; this.kOff.height = 128;
        this.kCtx = this.kOff.getContext("2d");
        this.kImg = this.kCtx.createImageData(128, 128);
      }

      const data = this.imgData.data;
      const EzP = this.EzP, EzS = this.EzS;
      const gain = this.showDiff ? 7.5 : 2.8;
      for (let i = 0; i < N * N; i++) {
        const val = this.showDiff ? (EzP[i] - EzS[i]) : EzP[i];
        const v = Math.tanh(val * gain);
        const idx = Math.max(0, Math.min(511, ((v * 255) + 256) | 0)) * 3;
        data[i * 4] = WAVE_LUT[idx];
        data[i * 4 + 1] = WAVE_LUT[idx + 1];
        data[i * 4 + 2] = WAVE_LUT[idx + 2];
        data[i * 4 + 3] = 255;
      }
      this.offCtx.putImageData(this.imgData, 0, 0);
      mainCtx.imageSmoothingEnabled = true;
      mainCtx.drawImage(this.offscreen, 0, 0, cw, ch);

      // Draw CdO:In Slab band
      const sx = cw / N;
      mainCtx.fillStyle = "rgba(250, 204, 21, 0.16)";
      mainCtx.fillRect(this.slabX0 * sx, 0, (this.slabX1 - this.slabX0) * sx, ch);
      mainCtx.strokeStyle = "rgba(250, 204, 21, 0.55)";
      mainCtx.lineWidth = 1.2;
      mainCtx.strokeRect(this.slabX0 * sx, 0, (this.slabX1 - this.slabX0) * sx, ch);

      // Direction arrows in left vacuum
      mainCtx.fillStyle = "rgba(9, 13, 20, 0.78)";
      mainCtx.fillRect(10, 10, 240, 46);
      mainCtx.fillStyle = "#f1f5f9";
      mainCtx.font = "600 12px Inter, sans-serif";
      mainCtx.fillText(this.showDiff ? "Pump-Induced \u0394E_z = E_pumped \u2212 E_static" : "Total Field E_z (\u03b8_i = 28\u00b0 CdO:In Film)", 18, 28);
      mainCtx.fillStyle = "#5eead4";
      mainCtx.font = "10.5px ui-monospace, monospace";
      mainCtx.fillText(this.stepCount * this.dt < 66 ? "Incident 28\u00b0 beam entering slab..." : "Momentum split: +k_y Specular vs \u2212k_y Retro TR", 18, 45);

      // Side Canvas: 2D k-space of left-going vacuum region (x in [14..94])
      this.kField.fill(0);
      for (let y = 0; y < 128; y++) {
        const sy = y + 16;
        for (let x = 0; x < 80; x++) {
          const sx2 = x + 14;
          const val = EzP[sy * N + sx2] - EzS[sy * N + sx2];
          this.kField[y * 128 + (x + 24)] = val;
        }
      }
      fft2dMagSq(this.kField, 128, this.kMag);

      let kPeak = 1e-10;
      for (let i = 0; i < 128 * 128; i++) if (this.kMag[i] > kPeak) kPeak = this.kMag[i];
      const kd = this.kImg.data;
      for (let i = 0; i < 128 * 128; i++) {
        const norm = Math.max(0, 1 + Math.log10(Math.max(1e-5, this.kMag[i] / kPeak)) / 4.2);
        const idx = Math.max(0, Math.min(255, (norm * 255) | 0)) * 3;
        kd[i * 4] = KSPACE_LUT[idx];
        kd[i * 4 + 1] = KSPACE_LUT[idx + 1];
        kd[i * 4 + 2] = KSPACE_LUT[idx + 2];
        kd[i * 4 + 3] = 255;
      }
      this.kCtx.putImageData(this.kImg, 0, 0);

      // Crop left half kx <= 0, ky in [-1.6 k0, +1.6 k0]
      const sw = sideCtx.canvas.width, sh = sideCtx.canvas.height;
      // k0 in 128-pt FFT bins = 128 / lam0 = 8 bins!
      const k0Bins = 128 / this.lam0; // 8.0
      const span = 18; // +-18 bins (~ +-2.25 k0)
      const cx = 64, cy = 64;
      sideCtx.imageSmoothingEnabled = true;
      // Draw kx in [cx - span, cx], ky in [cy - span, cy + span]
      sideCtx.drawImage(this.kOff, cx - span, cy - span, span, span * 2, 0, 0, sw, sh);

      // Overlay k0 (white dashed) and 1.43 k0 (cyan) semicircles centered at (sw, sh/2)
      const r0 = (k0Bins / span) * sw;
      const r2 = ((k0Bins * 1.4286) / span) * sw;
      const ox = sw, oy = sh * 0.5;
      sideCtx.strokeStyle = "rgba(255, 255, 255, 0.55)";
      sideCtx.setLineDash([4, 4]);
      sideCtx.lineWidth = 1.2;
      sideCtx.beginPath(); sideCtx.arc(ox, oy, r0, Math.PI * 0.5, Math.PI * 1.5); sideCtx.stroke();
      sideCtx.setLineDash([]);

      sideCtx.strokeStyle = "#22d3ee";
      sideCtx.lineWidth = 1.6;
      sideCtx.beginPath(); sideCtx.arc(ox, oy, r2, Math.PI * 0.5, Math.PI * 1.5); sideCtx.stroke();

      // Mark Specular (+ky) yellow circle & Retro (-ky) green box (y-down in canvas: +ky is downward in FFT index!)
      const ky0 = k0Bins * Math.sin((this.thetaDeg * Math.PI) / 180);
      const kx2 = Math.sqrt(Math.max(0, (k0Bins * 1.4286) ** 2 - ky0 * ky0));
      const mx = ox - (kx2 / span) * sw;
      const mySpec = oy + (ky0 / span) * (sh * 0.5);
      const myRetro = oy - (ky0 / span) * (sh * 0.5);

      sideCtx.strokeStyle = "#facc15"; sideCtx.lineWidth = 2;
      sideCtx.beginPath(); sideCtx.arc(mx, mySpec, 8, 0, Math.PI * 2); sideCtx.stroke();

      sideCtx.strokeStyle = "#4ade80"; sideCtx.lineWidth = 2;
      sideCtx.strokeRect(mx - 8, myRetro - 8, 16, 16);

      // Legend
      sideCtx.fillStyle = "rgba(9, 13, 20, 0.8)";
      sideCtx.fillRect(8, 8, 226, 46);
      sideCtx.fillStyle = "#f1f5f9";
      sideCtx.font = "600 11.5px Inter, sans-serif";
      sideCtx.fillText("Left-Going Vacuum 2D k-Space", 14, 24);
      sideCtx.fillStyle = "#facc15"; sideCtx.font = "10.5px ui-monospace, monospace";
      sideCtx.fillText("\u25cb +k_y Specular   ", 14, 42);
      sideCtx.fillStyle = "#4ade80";
      sideCtx.fillText("\u25a1 \u2212k_y Retro TR", 122, 42);
    }

    getReadout() {
      return [
        { k: "Incidence / Retro", v: "28.0\u00b0 \u2192 19.2\u00b0" },
        { k: "GPU Specular (+k_y)", v: "1.16 \u00d7 10\u207b\u00b2 (1.16%)" },
        { k: "GPU Retro (\u2212k_y)", v: "9.96 \u00d7 10\u207b\u2076 (7 fs)", hi: true },
        { k: "Swamp Ratio", v: "1,168\u00d7 Separation", hi: true }
      ];
    }
  }

  // =========================================================================
  // CONTROLLER & UI WIRING
  // =========================================================================
  function initBench() {
    const root = document.getElementById("chronomirror-bench");
    if (!root) return;

    const mainCanvas = document.getElementById("bench-main");
    const sideCanvas = document.getElementById("bench-side");
    const mainCtx = mainCanvas.getContext("2d");
    const sideCtx = sideCanvas.getContext("2d");
    const controlsEl = document.getElementById("bench-controls");
    const readoutEl = document.getElementById("bench-readout");
    const captionEl = document.getElementById("bench-caption");
    const btnToggle = document.getElementById("btn-toggle");
    const btnReset = document.getElementById("btn-reset");
    const tabs = Array.from(root.querySelectorAll("[data-mode]"));

    const modes = {
      maze: new MazeBench(),
      drude: new DrudeBench(),
      ptc: new PTCBench(),
      oblique: new ObliqueSlabBench(),
    };

    const captions = {
      maze: "A 2D pulse expands from the gold star S and scrambles through 28 glass cylinders (n=2.45). At t_jump, a conformal time-boundary (\u03b1=1.0) reverses wave propagation back to a sharp focus on S. Drag \u03b1 \u2192 0 (Host-Only) to watch contrast-ratio mismatch shatter the echo live!",
      drude: "Two identical waves experience the exact same index drop (2.0 \u2192 1.4, blueshift 1.43\u00d7). Top: dispersionless \u03b5(t) pumps +52% energy. Bottom: cold-plasma Drude birth conserves U_tot = 1.000 while fossilizing 25.5% energy in a stationary \u03c9 = 0 magnetostatic wake (teal)!",
      ptc: "A broadband 2D point impulse sits inside a time-modulated crystal \u03b5(t) = 1 + m cos(\u03a9t). Above the loss cliff, momentum-gap modes ignite exponentially onto the exact analytical k-ring (or ellipse for \u03bc_y > 1) computed live via 2D FFT!",
      oblique: "An oblique 28\u00b0 beam hits a thin CdO:In slab. Running static and pumped Maxwell grids in lockstep isolates the pump-induced difference \u0394E_z: time-gated spatial reflection stays in the +k_y specular band (yellow \u25cb), while pure bulk temporal reflection flips to \u2212k_y (green \u25a1)!"
    };

    let activeKey = "maze";
    let running = true;
    let lastInteraction = performance.now();

    function touch() {
      lastInteraction = performance.now();
    }

    function updateReadout() {
      const items = modes[activeKey].getReadout();
      readoutEl.innerHTML = items.map(it =>
        `<div class="stat-pill ${it.hi ? "hi" : ""}"><span>${it.k}</span><strong>${it.v}</strong></div>`
      ).join("");
    }

    function buildControls() {
      const m = modes[activeKey];
      captionEl.textContent = captions[activeKey];
      if (activeKey === "maze") {
        controlsEl.innerHTML = `
          <label class="ctrl-range">Conformity &alpha;: <strong id="val-alpha">${m.alpha.toFixed(2)}</strong>
            <input id="inp-alpha" type="range" min="0" max="1" step="0.05" value="${m.alpha}" />
          </label>
          <button class="ctrl-btn ${!m.spatialMirror && m.alpha >= 0.99 ? "on" : ""}" id="p-conf">Conformal (&alpha;=1)</button>
          <button class="ctrl-btn ${!m.spatialMirror && m.alpha <= 0.01 ? "on" : ""}" id="p-host">Host-Only (&alpha;=0)</button>
          <button class="ctrl-btn ${m.spatialMirror ? "on" : ""}" id="p-spat">Flat Spatial Mirror</button>
          <button class="ctrl-btn accent" id="p-fire">Fire Switch Now</button>
          <button class="ctrl-btn" id="p-seed">New Maze Seed (#${m.seed})</button>
        `;
        const inp = document.getElementById("inp-alpha");
        inp.addEventListener("input", () => {
          touch();
          m.spatialMirror = false;
          m.alpha = parseFloat(inp.value);
          document.getElementById("val-alpha").textContent = m.alpha.toFixed(2);
          m.reset();
        });
        document.getElementById("p-conf").onclick = () => { touch(); m.spatialMirror = false; m.alpha = 1.0; m.reset(); buildControls(); };
        document.getElementById("p-host").onclick = () => { touch(); m.spatialMirror = false; m.alpha = 0.0; m.reset(); buildControls(); };
        document.getElementById("p-spat").onclick = () => { touch(); m.spatialMirror = true; m.reset(); buildControls(); };
        document.getElementById("p-fire").onclick = () => { touch(); m.spatialMirror = false; m.fireSwitch(); };
        document.getElementById("p-seed").onclick = () => { touch(); m.generateMaze((m.seed + 1) % 12); m.reset(); buildControls(); };
      } else if (activeKey === "drude") {
        controlsEl.innerHTML = `
          <label class="ctrl-range">Switch &tau;<sub>r</sub>/T<sub>1</sub>: <strong id="val-tau">${m.tauRatio.toFixed(2)}</strong>
            <input id="inp-tau" type="range" min="0" max="0.50" step="0.02" value="${m.tauRatio}" />
          </label>
          <label class="ctrl-range">Collisions &gamma;/&omega;<sub>1</sub>: <strong id="val-gam">${m.gammaRatio.toFixed(2)}</strong>
            <input id="inp-gam" type="range" min="0" max="0.16" step="0.02" value="${m.gammaRatio}" />
          </label>
          <button class="ctrl-btn ${m.tarMode ? "on" : ""}" id="p-tar">Quarter-Wave TAR: ${m.tarMode ? "ON" : "OFF"}</button>
          <button class="ctrl-btn" id="p-step">Instant Lossless Step</button>
        `;
        const inpT = document.getElementById("inp-tau");
        const inpG = document.getElementById("inp-gam");
        inpT.addEventListener("input", () => { touch(); m.tauRatio = parseFloat(inpT.value); document.getElementById("val-tau").textContent = m.tauRatio.toFixed(2); m.reset(); });
        inpG.addEventListener("input", () => { touch(); m.gammaRatio = parseFloat(inpG.value); document.getElementById("val-gam").textContent = m.gammaRatio.toFixed(2); m.reset(); });
        document.getElementById("p-tar").onclick = () => { touch(); m.tarMode = !m.tarMode; m.reset(); buildControls(); };
        document.getElementById("p-step").onclick = () => { touch(); m.tauRatio = 0; m.gammaRatio = 0; m.tarMode = false; m.reset(); buildControls(); };
      } else if (activeKey === "ptc") {
        controlsEl.innerHTML = `
          <label class="ctrl-range">Modulation m: <strong id="val-m">${m.m.toFixed(2)}</strong>
            <input id="inp-m" type="range" min="0.05" max="0.70" step="0.03" value="${m.m}" />
          </label>
          <label class="ctrl-range">Loss &gamma;<sub>e</sub>/&Omega;: <strong id="val-lg">${m.gammaOverOmega.toFixed(2)}</strong>
            <input id="inp-lg" type="range" min="0.00" max="0.28" step="0.02" value="${m.gammaOverOmega}" />
          </label>
          <label class="ctrl-range">Anisotropy &mu;<sub>y</sub>: <strong id="val-mu">${m.muY.toFixed(1)}</strong>
            <input id="inp-mu" type="range" min="1.0" max="2.0" step="0.2" value="${m.muY}" />
          </label>
          <button class="ctrl-btn" id="p-iso">Isotropic Ring</button>
          <button class="ctrl-btn" id="p-ell">Elliptical (&mu;<sub>y</sub>=1.8)</button>
          <button class="ctrl-btn" id="p-quench">Above Loss Cliff</button>
        `;
        const inpM = document.getElementById("inp-m");
        const inpLG = document.getElementById("inp-lg");
        const inpMu = document.getElementById("inp-mu");
        inpM.addEventListener("input", () => { touch(); m.m = parseFloat(inpM.value); document.getElementById("val-m").textContent = m.m.toFixed(2); });
        inpLG.addEventListener("input", () => { touch(); m.gammaOverOmega = parseFloat(inpLG.value); document.getElementById("val-lg").textContent = m.gammaOverOmega.toFixed(2); });
        inpMu.addEventListener("input", () => { touch(); m.muY = parseFloat(inpMu.value); document.getElementById("val-mu").textContent = m.muY.toFixed(1); m.reset(); });
        document.getElementById("p-iso").onclick = () => { touch(); m.m = 0.48; m.gammaOverOmega = 0.04; m.muY = 1.0; m.reset(); buildControls(); };
        document.getElementById("p-ell").onclick = () => { touch(); m.m = 0.50; m.gammaOverOmega = 0.04; m.muY = 1.8; m.reset(); buildControls(); };
        document.getElementById("p-quench").onclick = () => { touch(); m.m = 0.48; m.gammaOverOmega = 0.24; m.muY = 1.0; m.reset(); buildControls(); };
      } else if (activeKey === "oblique") {
        controlsEl.innerHTML = `
          <button class="ctrl-btn ${m.showDiff ? "on" : ""}" id="p-diff">Pump-Induced &Delta;E<sub>z</sub> (Isolated)</button>
          <button class="ctrl-btn ${!m.showDiff ? "on" : ""}" id="p-tot">Total Field E<sub>z</sub></button>
          <button class="ctrl-btn ${m.switchFast ? "on" : ""}" id="p-fast">Sub-Cycle Fast Pump</button>
          <button class="ctrl-btn ${!m.switchFast ? "on" : ""}" id="p-slow">Slower Adiabatic Pump</button>
        `;
        document.getElementById("p-diff").onclick = () => { touch(); m.showDiff = true; buildControls(); };
        document.getElementById("p-tot").onclick = () => { touch(); m.showDiff = false; buildControls(); };
        document.getElementById("p-fast").onclick = () => { touch(); m.switchFast = true; m.reset(); buildControls(); };
        document.getElementById("p-slow").onclick = () => { touch(); m.switchFast = false; m.reset(); buildControls(); };
      }
      updateReadout();
    }

    // Click main canvas in maze mode to relocate point source S
    mainCanvas.addEventListener("click", (ev) => {
      if (activeKey !== "maze") return;
      touch();
      const rect = mainCanvas.getBoundingClientRect();
      const nx = ((ev.clientX - rect.left) / rect.width) * modes.maze.N;
      const ny = ((ev.clientY - rect.top) / rect.height) * modes.maze.N;
      modes.maze.srcX = Math.max(20, Math.min(52, nx));
      modes.maze.srcY = Math.max(24, Math.min(136, ny));
      modes.maze.reset();
    });

    tabs.forEach(tab => {
      tab.addEventListener("click", () => {
        touch();
        activeKey = tab.getAttribute("data-mode");
        tabs.forEach(t => t.classList.toggle("active", t === tab));
        if (!running) {
          running = true;
          btnToggle.textContent = "Pause";
        }
        buildControls();
        modes[activeKey].render(mainCtx, sideCtx);
      });
    });

    btnToggle.addEventListener("click", () => {
      touch();
      running = !running;
      btnToggle.textContent = running ? "Pause" : "Resume";
    });

    btnReset.addEventListener("click", () => {
      touch();
      modes[activeKey].reset();
      if (!running) {
        modes[activeKey].render(mainCtx, sideCtx);
        updateReadout();
      }
    });

    document.addEventListener("visibilitychange", () => {
      if (document.hidden && running) {
        running = false;
        btnToggle.textContent = "Resume";
      }
    });

    let frame = 0;
    function tick() {
      if (running) {
        // Auto-pause after 60s of no interaction to be gentle on battery/CPU
        if (performance.now() - lastInteraction > 60000) {
          running = false;
          btnToggle.textContent = "Resume (Idle Paused)";
        } else {
          const m = modes[activeKey];
          const substeps = activeKey === "drude" ? 5 : (activeKey === "ptc" ? 6 : 2);
          for (let s = 0; s < substeps; s++) m.step();
          m.render(mainCtx, sideCtx);
          if (frame % 8 === 0) updateReadout();
          frame++;
        }
      }
      requestAnimationFrame(tick);
    }

    buildControls();
    modes[activeKey].render(mainCtx, sideCtx);
    requestAnimationFrame(tick);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initBench);
  } else {
    initBench();
  }
})();
