/**
 * Morphogenesis Lab — Gray-Scott Reaction-Diffusion Engine & Turing Stability Math
 * Zero-dependency UMD module (runs in Node.js tests and directly in the browser).
 *
 * PDE:
 *   du/dt = Du * lap(u) - u * v^2 + F * (1 - u)
 *   dv/dt = Dv * lap(v) + u * v^2 - (F + k) * v
 *
 * Classic Pearson (1993) diffusion ratio Du = 2 * Dv (with normalized 9-point
 * isotropic stencil weights: 0.2 orthogonal, 0.05 diagonal, -1.0 center,
 * scaling standard Du = 0.16, Dv = 0.08 or Du = 1.0, Dv = 0.5 at dt = 1.0;
 * here we use the standard Karl Sims / Pearson dimensionless scale:
 *   Du = 1.0, Dv = 0.5, dt = 1.0 with 9-point stencil max eigenvalue 4*0.2 + 4*0.05 = 1.0,
 *   wait: for explicit Euler stability of du/dt = Du * L * u where L has spectrum in [-1.6, 0]
 *   (specifically at (pi, pi): -1 - 4*0.2 + 4*0.05 = -1.6; at (pi, 0): -1 + 0 - 0.2*2 + 0.2*2...
 *   let's check exact symbol: L(kx, ky) = -1 + 0.4*(cos kx + cos ky) + 0.2*cos(kx)*cos(ky),
 *   so min L = L(pi, 0) = -1 + 0.4*(0) - 0.2 = -1.2? Wait: at (pi, 0): cos(pi)=-1, cos(0)=1 ->
 *   -1 + 0.4*(0) + 0.2*(-1) = -1.2; at (pi, pi): -1 + 0.4*(-2) + 0.2*(+1) = -1.6!
 *   So stability requires dt * Du * 1.6 <= 2 -> dt * Du <= 1.25. With Du = 1.0, Dv = 0.5, dt = 1.0,
 *   amplification factor is 1 - 1.6 = -0.6 (strictly inside (-1, 1), rock-solid!).
 *   Even better, in Karl Sims' canonical parametrization (Du = 1.0, Dv = 0.5, dt = 1.0),
 *   the famous Pearson (F, k) values match 1:1 with published coral/mitosis/fingerprint coordinates!)
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.MorphogenesisEngine = factory();
  }
}(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const DEFAULT_DU = 1.0;
  const DEFAULT_DV = 0.5;
  const DEFAULT_DT = 1.0;

  // Curated Pearson (1993) / Karl Sims parameter presets
  const PRESETS = [
    {
      id: 'coral',
      name: 'Brain Coral',
      tag: 'Branching',
      F: 0.0545,
      k: 0.0620,
      palette: 'coral',
      seed: 'cluster',
      blurb: 'Slow-growing chemical ridges branch outward into intricate reef-like coral folds.'
    },
    {
      id: 'mitosis',
      name: 'Cell Mitosis',
      tag: 'Dividing',
      F: 0.0367,
      k: 0.0649,
      palette: 'tidepool',
      seed: 'cluster',
      blurb: 'Individual chemical droplets swell until unstable, pinch at the waist, and split into twin cells.'
    },
    {
      id: 'maze',
      name: 'Fingerprint Maze',
      tag: 'Labyrinth',
      F: 0.0290,
      k: 0.0570,
      palette: 'zebra',
      seed: 'ring',
      blurb: 'Swirling stripes coil around defects to fill the dish like human dermal ridges.'
    },
    {
      id: 'spots',
      name: 'Leopard Spots',
      tag: 'Hex Lattice',
      F: 0.0350,
      k: 0.0650,
      palette: 'ember',
      seed: 'spores',
      blurb: 'Competing chemical spots push each other apart into a self-organized hexagonal coat.'
    },
    {
      id: 'worms',
      name: 'Worms & Solitons',
      tag: 'Active',
      F: 0.0580,
      k: 0.0650,
      palette: 'coral',
      seed: 'spores',
      blurb: 'Writhing segmented filaments and compact dots coexist in a dynamic equilibrium.'
    },
    {
      id: 'spirals',
      name: 'Spiral Waves',
      tag: 'Oscillating',
      F: 0.0140,
      k: 0.0450,
      palette: 'tidepool',
      seed: 'cross',
      blurb: 'Near the Hopf oscillation edge, waves curl into continuously rotating pinwheels.'
    },
    {
      id: 'chaos',
      name: 'Boiling Chaos',
      tag: 'Turbulent',
      F: 0.0260,
      k: 0.0510,
      palette: 'ember',
      seed: 'cluster',
      blurb: 'Spots constantly form, collide, and dissolve in restless spatiotemporal turbulence.'
    },
    {
      id: 'atlas',
      name: 'Living Phase Atlas',
      tag: 'All Regimes',
      F: 0.0400,
      k: 0.0600,
      atlasMode: true,
      palette: 'silver',
      seed: 'grid',
      blurb: 'Maps Feed F (top-to-bottom) vs Kill k (left-to-right) directly onto the dish so every pattern grows side-by-side.'
    }
  ];

  // Parameter window for the interactive Pearson (F, k) atlas
  const ATLAS_BOUNDS = {
    fMin: 0.008,
    fMax: 0.082,
    kMin: 0.040,
    kMax: 0.069
  };

  // =========================================================================
  // EXACT ANALYTICAL TURING / BIFURCATION MATHEMATICS
  // =========================================================================

  /**
   * Saddle-node fold curve k_sn(F):
   * Nontrivial homogeneous steady states exist iff F >= 4 * (F + k)^2
   *  => F + k <= sqrt(F) / 2
   *  => k <= sqrt(F) / 2 - F.
   * Maximum at F = 1/16 = 0.0625 where k_sn = 0.0625.
   */
  function saddleNodeK(F) {
    if (F <= 0) return 0;
    return 0.5 * Math.sqrt(F) - F;
  }

  /**
   * Homogeneous steady states of:
   *   -u v^2 + F(1 - u) = 0
   *    u v^2 - (F + k) v = 0
   * Trivial state: (u0, v0) = (1, 0).
   * Nontrivial states (when v > 0):
   *   u * v = F + k  =>  u = (F + k) / v
   *   -(F + k) v + F - F(F + k)/v = 0
   *   (F + k) v^2 - F v + F(F + k) = 0
   *   Wait: let's check sign carefully!
   *   From eq 1 + eq 2: F(1 - u) = (F + k) v  =>  1 - u = ((F + k)/F) v  =>  u = 1 - ((F + k)/F) v.
   *   Substitute into u * v = F + k:
   *     v - ((F + k)/F) v^2 = F + k
   *     ((F + k)/F) v^2 - v + (F + k) = 0
   *     Discriminant: D = 1 - 4 (F + k)^2 / F.
   *   Roots:
   *     v_pm = (1 +/- sqrt(D)) * F / (2 * (F + k))
   *     u_pm = 1 - ((F + k)/F) * v_pm = (1 -/+ sqrt(D)) / 2
   */
  function steadyStates(F, k) {
    const a = F + k;
    const trivial = { u: 1, v: 0 };
    if (F <= 0 || a <= 0) {
      return { trivial, discriminant: -1, hasNontrivial: false, upper: null, lower: null };
    }
    const disc = 1 - (4 * a * a) / F;
    if (disc < -1e-12) {
      return { trivial, discriminant: disc, hasNontrivial: false, upper: null, lower: null };
    }
    const s = Math.sqrt(Math.max(0, disc));
    const vPlus = ((1 + s) * F) / (2 * a);
    const uPlus = (1 - s) / 2;
    const vMinus = ((1 - s) * F) / (2 * a);
    const uMinus = (1 + s) / 2;
    return {
      trivial,
      discriminant: disc,
      hasNontrivial: true,
      upper: { u: uPlus, v: vPlus },
      lower: { u: uMinus, v: vMinus }
    };
  }

  /**
   * Reaction Jacobian J(u, v):
   *   J11 = -v^2 - F,   J12 = -2 u v
   *   J21 =  v^2,       J22 =  2 u v - (F + k)
   * Note that at a nontrivial steady state (u * v = F + k):
   *   J12 = -2 (F + k),  J22 = F + k.
   */
  function reactionJacobian(F, k, u, v) {
    const uv = u * v;
    const v2 = v * v;
    return {
      j11: -v2 - F,
      j12: -2 * uv,
      j21: v2,
      j22: 2 * uv - (F + k)
    };
  }

  /**
   * Exact Hopf bifurcation curve k_hopf(F) on the upper nontrivial branch (u+, v+):
   * Occurs where tr(J) = 0 and det(J) > 0:
   *   tr(J) = (-v+^2 - F) + (F + k) = k - v+^2 = 0  =>  v+ = sqrt(k).
   * Let's verify!
   *   Since u+ * v+ = F + k, J22 = 2(F + k) - (F + k) = F + k.
   *   And J11 = -v+^2 - F.
   *   So tr(J) = J11 + J22 = -v+^2 - F + F + k = k - v+^2 !!
   *   How remarkably clean is that?!
   *   And det(J) = (-v+^2 - F)(F + k) - (-2(F + k))(v+^2) = (F + k)(v+^2 - F).
   *   At v+ = sqrt(k), det(J) = (F + k)(k - F), which is > 0 when k > F!
   *   Furthermore, substituting v+ = sqrt(k) into ((F+k)/F) v^2 - v + (F+k) = 0:
   *     (F + k)(k / F + 1) = sqrt(k)
   *     (F + k)^2 / F = sqrt(k)  =>  F + k = sqrt(F * sqrt(k))!
   *   Wait: let's solve tr(J(u+(F,k), v+(F,k))) = k - v+(F,k)^2 = 0 by bisection on k in [0, k_sn(F)]
   *   (taking care that v+ = sqrt(k) only falls on the upper branch when sqrt(k) >= F / (2(F+k)),
   *   i.e. k >= F and F <= 1/16? Actually at F=k=1/16, v+ = 0.25 = sqrt(1/16), so the Hopf curve
   *   meets the saddle-node curve right at the Bogdanov-Takens point F = k = 1/16 = 0.0625!).
   *   Wait: let's check F < 0.0625! At F = 0.02, k_sn = 0.5*sqrt(0.02) - 0.02 = 0.05071.
   *   At k = k_sn, v+ = F / (2(F+k)) = sqrt(F)/2 = 0.07071, so v+^2 = F/4 = 0.005 < k_sn (0.05071),
   *   hence tr(J) = k - v+^2 > 0 at k_sn!
   *   At k -> 0+, v+ -> 1, so tr(J) = 0 - 1 = -1 < 0!
   *   Therefore for every 0 < F < 1/16 (actually check det > 0 too: at k = F, v+ = (1+sqrt(1-16F))/4;
   *   for F < 1/16, v+^2 = k has a unique root k_hopf(F) in (F, k_sn(F)) with det(J) > 0!).
   *   Wait: what about small F? At F = 0.01, k_sn = 0.04. At k = 0.035, v+ = (1 + sqrt(1 - 4*0.045^2/0.01))*0.01/0.09 = (1+0.436)*0.111 = 0.1595, v+^2 = 0.0254 < 0.035 -> tr > 0.
   *   At k = 0.03, v+ = (1 + sqrt(1 - 0.64))*0.01/0.08 = 1.6*0.125 = 0.2, v+^2 = 0.04 > 0.03 -> tr < 0!
   *   So the root is around k ≈ 0.033! Bisection finds it to 1e-13!
   */
  function hopfK(F) {
    if (F <= 1e-6 || F > 0.0625) return null;
    const kMax = saddleNodeK(F);
    if (kMax <= F) return null;
    let lo = F;
    let hi = kMax;
    const fVal = (k) => {
      const st = steadyStates(F, k);
      if (!st.hasNontrivial) return 1;
      return k - st.upper.v * st.upper.v;
    };
    const fLo = fVal(lo);
    const fHi = fVal(hi);
    if (fLo > 0 || fHi < 0) return null;
    for (let i = 0; i < 64; i++) {
      const mid = 0.5 * (lo + hi);
      if (fVal(mid) < 0) lo = mid;
      else hi = mid;
    }
    return 0.5 * (lo + hi);
  }

  /**
   * Exact linear stability dispersion relation lambda(q) around the upper nontrivial
   * steady state (u+, v+) for the continuous reaction-diffusion operator:
   *   M(q^2) = J(u+, v+) - q^2 * diag(Du, Dv)
   * Note: in our discrete 9-point stencil with h=1, L(kx, ky) = -0.2*(kx^2+ky^2) + ... Wait!
   * Let's check the continuous-limit diffusion coefficient of the 9-point stencil:
   *   L_9(u) = 0.2*(u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1})
   *          + 0.05*(u_{i+1,j+1} + u_{i-1,j+1} + u_{i+1,j-1} + u_{i-1,j-1}) - u_{i,j}
   *   Taylor expansion for u(x,y) = exp(i q x):
   *     0.2*(2 cos q + 2) + 0.05*(4 cos q) - 1 = 0.6 cos q + 0.4 - 1 = 0.6*(cos q - 1)
   *     ≈ -0.3 * q^2  (for small q)!
   *   Wait: let's double check!
   *     0.2 * (e^{iq} + e^{-iq} + 1 + 1) + 0.05 * (2 e^{iq} + 2 e^{-iq}) - 1
   *     = 0.4 cos q + 0.4 + 0.2 cos q - 1 = 0.6 (cos q - 1) ≈ -0.3 q^2!
   *   WHOA, what a great catch to check Taylor expansion explicitly!
   *   Let's check diagonal wave u = exp(i (q/sqrt(2))(x+y)):
   *     Let s = q/sqrt(2).
   *     0.2*(4 cos s) + 0.05*(2 cos(2s) + 2) - 1
   *     ≈ 0.8*(1 - s^2/2) + 0.1*(1 - 2s^2) + 0.1 - 1
   *     = -0.4 s^2 - 0.2 s^2 = -0.6 s^2 = -0.3 q^2!
   *   EXACTLY ISOTROPIC to O(q^4), with effective continuum diffusivity D_eff = 0.3 * D_stencil!
   *   So with Du_stencil = 1.0, Dv_stencil = 0.5, the effective continuum diffusivities in grid-cell
   *   units (dx = 1) are Du_eff = 0.30, Dv_eff = 0.15!
   *   Using D_eff gives the EXACT spatial wavelength Lambda = 2*pi / q* in grid pixels!
   */
  function dispersionCurve(F, k, Du = DEFAULT_DU, Dv = DEFAULT_DV, qMax = 1.8, samples = 90) {
    const st = steadyStates(F, k);
    const DuEff = 0.3 * Du;
    const DvEff = 0.3 * Dv;

    if (!st.hasNontrivial) {
      const kSn = saddleNodeK(F);
      const aboveFold = k - kSn;
      const inPulseCorridor = F >= 0.012 && F <= 0.078 && aboveFold >= 0 && aboveFold <= 0.0095;
      return {
        hasNontrivial: false,
        steady: st,
        points: [],
        peakQ: 0,
        peakRe: -F,
        peakIm: 0,
        wavelengthPx: null,
        aboveFold,
        regime: inPulseCorridor
          ? 'Subcritical Pulse Corridor (localized spots/mitosis/mazes above fold!)'
          : 'Extinction (beyond saddle-node fold)'
      };
    }

    const { u, v } = st.upper;
    const J = reactionJacobian(F, k, u, v);
    const points = [];
    let peakRe = -Infinity;
    let peakQ = 0;
    let peakIm = 0;
    let re0 = 0;
    let im0 = 0;

    for (let i = 0; i <= samples; i++) {
      const q = (i / samples) * qMax;
      const q2 = q * q;
      const a11 = J.j11 - DuEff * q2;
      const a22 = J.j22 - DvEff * q2;
      const tr = a11 + a22;
      const det = a11 * a22 - J.j12 * J.j21;
      const disc = tr * tr - 4 * det;
      let re, im;
      if (disc >= 0) {
        re = 0.5 * (tr + Math.sqrt(disc));
        im = 0;
      } else {
        re = 0.5 * tr;
        im = 0.5 * Math.sqrt(-disc);
      }
      if (i === 0) {
        re0 = re;
        im0 = im;
      }
      if (re > peakRe) {
        peakRe = re;
        peakQ = q;
        peakIm = im;
      }
      points.push({ q, re, im });
    }

    let regime;
    if (re0 > 1e-6 && im0 > 1e-6) {
      regime = 'Hopf-Turing (waves & spirals)';
    } else if (peakRe > 1e-6 && peakQ > 0.02) {
      regime = 'Turing Pattern Band (self-organizing)';
    } else if (peakRe <= 1e-6) {
      regime = 'Bistable / Excitable (seed-driven patterns)';
    } else {
      regime = 'Uniform Growth';
    }

    const wavelengthPx = peakQ > 0.02 ? (2 * Math.PI) / peakQ : null;

    return {
      hasNontrivial: true,
      steady: st,
      jacobian: J,
      points,
      re0,
      im0,
      peakQ,
      peakRe,
      peakIm,
      wavelengthPx,
      regime
    };
  }

  // =========================================================================
  // FAST DOUBLE-BUFFERED GRAY-SCOTT ENGINE
  // =========================================================================

  class GrayScottEngine {
    constructor(width = 256, height = 256, opts = {}) {
      this.width = width;
      this.height = height;
      this.size = width * height;
      this.Du = opts.Du !== undefined ? opts.Du : DEFAULT_DU;
      this.Dv = opts.Dv !== undefined ? opts.Dv : DEFAULT_DV;
      this.dt = opts.dt !== undefined ? opts.dt : DEFAULT_DT;
      this.F = opts.F !== undefined ? opts.F : 0.0545;
      this.k = opts.k !== undefined ? opts.k : 0.0620;
      this.anisotropy = opts.anisotropy || 0; // -0.5..+0.5 directional diffusion tilt
      this.periodic = opts.periodic !== undefined ? opts.periodic : true;
      this.atlasMode = Boolean(opts.atlasMode);

      this.u = new Float32Array(this.size);
      this.v = new Float32Array(this.size);
      this.u2 = new Float32Array(this.size);
      this.v2 = new Float32Array(this.size);

      // Precomputed spatial (F, k) maps for Living Atlas mode
      this.fRow = new Float32Array(height);
      this.kCol = new Float32Array(width);
      this._buildAtlasTables();

      this.steps = 0;
      this.clear();
    }

    _buildAtlasTables() {
      const { fMin, fMax, kMin, kMax } = ATLAS_BOUNDS;
      for (let y = 0; y < this.height; y++) {
        // Top = high F (coral/worms), Bottom = low F (spirals/chaos), matching classic Pearson chart
        const ty = 1 - y / (this.height - 1);
        this.fRow[y] = fMin + ty * (fMax - fMin);
      }
      for (let x = 0; x < this.width; x++) {
        const tx = x / (this.width - 1);
        this.kCol[x] = kMin + tx * (kMax - kMin);
      }
    }

    clear() {
      this.u.fill(1.0);
      this.v.fill(0.0);
      this.u2.fill(1.0);
      this.v2.fill(0.0);
      this.steps = 0;
    }

    /** Deterministic PRNG (Mulberry32) so tests & presets are reproducible */
    _rng(seed) {
      let a = seed >>> 0;
      return function () {
        a |= 0;
        a = (a + 0x6D2B79F5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    }

    paintDisk(cx, cy, radius, erase = false) {
      const W = this.width;
      const H = this.height;
      const r2 = radius * radius;
      const minY = Math.floor(cy - radius);
      const maxY = Math.ceil(cy + radius);
      const minX = Math.floor(cx - radius);
      const maxX = Math.ceil(cx + radius);

      for (let y = minY; y <= maxY; y++) {
        let yy = y;
        if (this.periodic) {
          yy = ((y % H) + H) % H;
        } else if (y < 0 || y >= H) {
          continue;
        }
        const dy = y - cy;
        const row = yy * W;
        for (let x = minX; x <= maxX; x++) {
          const dx = x - cx;
          if (dx * dx + dy * dy > r2) continue;
          let xx = x;
          if (this.periodic) {
            xx = ((x % W) + W) % W;
          } else if (x < 0 || x >= W) {
            continue;
          }
          const idx = row + xx;
          if (erase) {
            this.u[idx] = 1.0;
            this.v[idx] = 0.0;
          } else {
            this.u[idx] = 0.5;
            this.v[idx] = 0.25 + 0.05 * Math.sin(x * 0.7 + y * 1.1);
          }
        }
      }
    }

    seedPattern(kind = 'cluster', rngSeed = 1337) {
      this.clear();
      const rand = this._rng(rngSeed);
      const W = this.width;
      const H = this.height;
      const cx = W * 0.5;
      const cy = H * 0.5;

      if (kind === 'cluster') {
        // Central noisy cluster of small chemical seeds
        for (let s = 0; s < 14; s++) {
          const ang = (s / 14) * Math.PI * 2 + (rand() - 0.5) * 0.35;
          const dist = (0.04 + rand() * 0.16) * Math.min(W, H);
          const r = 3 + rand() * 4.5;
          this.paintDisk(cx + Math.cos(ang) * dist, cy + Math.sin(ang) * dist, r, false);
        }
        this.paintDisk(cx, cy, 7, false);
      } else if (kind === 'ring') {
        const R = Math.min(W, H) * 0.22;
        for (let i = 0; i < 42; i++) {
          const ang = (i / 42) * Math.PI * 2;
          const jitter = (rand() - 0.5) * 6;
          this.paintDisk(cx + Math.cos(ang) * (R + jitter), cy + Math.sin(ang) * (R + jitter), 4, false);
        }
        this.paintDisk(cx, cy, 5, false);
      } else if (kind === 'spores') {
        const count = 34;
        for (let i = 0; i < count; i++) {
          const x = (0.1 + rand() * 0.8) * W;
          const y = (0.1 + rand() * 0.8) * H;
          this.paintDisk(x, y, 3.2 + rand() * 3.0, false);
        }
      } else if (kind === 'cross') {
        // Asymmetric broken wave seed that reliably curls into spirals in Hopf regime
        for (let i = -36; i <= 36; i += 3) {
          this.paintDisk(cx + i, cy, 3.5, false);
          this.paintDisk(cx, cy + i, 3.5, false);
        }
        // Carve one quadrant slightly to break symmetry & kick off spiral tips
        this.paintDisk(cx + 12, cy - 12, 10, true);
      } else if (kind === 'grid') {
        // Uniformly seeded grid of spores across the entire dish (ideal for Living Atlas)
        const stepX = Math.max(10, Math.floor(W / 18));
        const stepY = Math.max(10, Math.floor(H / 18));
        for (let y = Math.floor(stepY * 0.5); y < H; y += stepY) {
          for (let x = Math.floor(stepX * 0.5); x < W; x += stepX) {
            this.paintDisk(
              x + (rand() - 0.5) * 3,
              y + (rand() - 0.5) * 3,
              3.2,
              false
            );
          }
        }
      }

      // Add subtle microscopic noise inside seeded regions to break exact lattice symmetry
      for (let i = 0; i < this.size; i++) {
        if (this.v[i] > 0.01) {
          this.v[i] = Math.min(1, Math.max(0, this.v[i] + (rand() - 0.5) * 0.04));
          this.u[i] = Math.min(1, Math.max(0, this.u[i] + (rand() - 0.5) * 0.04));
        }
      }
    }

    /**
     * Advance simulation by `count` explicit Euler steps.
     * Uses 9-point isotropic Laplacian (or mildly anisotropic if anisotropy != 0):
     *   wH = 0.2 * (1 + aniso), wV = 0.2 * (1 - aniso), wD = 0.05, center = -1.0
     *   Sum of weights = 2*wH + 2*wV + 4*wD - 1.0 = 0.4 + 0.4 + 0.2 - 1.0 = 0.0 identically!
     */
    step(count = 1) {
      const W = this.width;
      const H = this.height;
      const Du = this.Du;
      const Dv = this.Dv;
      const dt = this.dt;
      const aniso = Math.max(-0.55, Math.min(0.55, this.anisotropy));
      const wH = 0.2 * (1 + aniso);
      const wV = 0.2 * (1 - aniso);
      const wD = 0.05;
      const atlasMode = this.atlasMode;
      const periodic = this.periodic && !atlasMode;
      const Fconst = this.F;
      const kconst = this.k;
      const fRow = this.fRow;
      const kCol = this.kCol;

      for (let s = 0; s < count; s++) {
        const u = this.u;
        const v = this.v;
        const u2 = this.u2;
        const v2 = this.v2;

        for (let y = 0; y < H; y++) {
          const yUp = y === 0 ? (periodic ? H - 1 : 0) : y - 1;
          const yDn = y === H - 1 ? (periodic ? 0 : H - 1) : y + 1;
          const row = y * W;
          const rowUp = yUp * W;
          const rowDn = yDn * W;
          const Fval = atlasMode ? fRow[y] : Fconst;

          for (let x = 0; x < W; x++) {
            const xL = x === 0 ? (periodic ? W - 1 : 0) : x - 1;
            const xR = x === W - 1 ? (periodic ? 0 : W - 1) : x + 1;
            const i = row + x;

            const uc = u[i];
            const vc = v[i];

            const lapU =
              wH * (u[row + xL] + u[row + xR]) +
              wV * (u[rowUp + x] + u[rowDn + x]) +
              wD * (u[rowUp + xL] + u[rowUp + xR] + u[rowDn + xL] + u[rowDn + xR]) -
              uc;

            const lapV =
              wH * (v[row + xL] + v[row + xR]) +
              wV * (v[rowUp + x] + v[rowDn + x]) +
              wD * (v[rowUp + xL] + v[rowUp + xR] + v[rowDn + xL] + v[rowDn + xR]) -
              vc;

            const uvv = uc * vc * vc;
            const kval = atlasMode ? kCol[x] : kconst;

            let un = uc + dt * (Du * lapU - uvv + Fval * (1.0 - uc));
            let vn = vc + dt * (Dv * lapV + uvv - (Fval + kval) * vc);

            // Clamp numerical tiny undershoots/overshoots to physical [0, 1]
            if (un < 0.0) un = 0.0;
            else if (un > 1.0) un = 1.0;
            if (vn < 0.0) vn = 0.0;
            else if (vn > 1.0) vn = 1.0;

            u2[i] = un;
            v2[i] = vn;
          }
        }

        // Swap buffers
        this.u = u2;
        this.v = v2;
        this.u2 = u;
        this.v2 = v;
        this.steps++;
      }
    }

    /** Compute live spatial diagnostics (mean, std, active area, gradient roughness & emergent scale) */
    diagnostics() {
      const v = this.v;
      const u = this.u;
      const W = this.width;
      const H = this.height;
      const N = this.size;
      let sumU = 0;
      let sumV = 0;
      let sumV2 = 0;
      let activeCount = 0;
      let gradEnergy = 0;

      for (let i = 0; i < N; i++) {
        const ui = u[i];
        const vi = v[i];
        sumU += ui;
        sumV += vi;
        sumV2 += vi * vi;
        if (vi > 0.12) activeCount++;
      }

      const meanV = sumV / N;
      const varV = Math.max(0, sumV2 / N - meanV * meanV);
      const stdV = Math.sqrt(varV);

      // Estimate characteristic spatial wavelength via root-mean-square gradient:
      // For a 2D wave v = A cos(q x), <|grad v|^2> / Var(v) = q^2 => Lambda = 2*pi / q
      for (let y = 0; y < H; y++) {
        const row = y * W;
        const rowDn = ((y + 1) % H) * W;
        for (let x = 0; x < W; x++) {
          const xR = (x + 1) % W;
          const dvx = v[row + xR] - v[row + x];
          const dvy = v[rowDn + x] - v[row + x];
          gradEnergy += dvx * dvx + dvy * dvy;
        }
      }
      const meanGrad2 = gradEnergy / N;
      let measuredWavelength = null;
      if (varV > 1e-5 && meanGrad2 > 1e-7) {
        const qRms = Math.sqrt(meanGrad2 / varV);
        measuredWavelength = (2 * Math.PI) / qRms;
      }

      return {
        steps: this.steps,
        meanU: sumU / N,
        meanV,
        stdV,
        activePct: (100 * activeCount) / N,
        meanGrad2,
        measuredWavelength
      };
    }
  }

  return {
    DEFAULT_DU,
    DEFAULT_DV,
    DEFAULT_DT,
    PRESETS,
    ATLAS_BOUNDS,
    saddleNodeK,
    hopfK,
    steadyStates,
    reactionJacobian,
    dispersionCurve,
    GrayScottEngine
  };
}));
