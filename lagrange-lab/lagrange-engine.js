/**
 * Interplanetary Superhighway — Exact CR3BP & BCR4BP Astrodynamics Engine
 * Zero-dependency UMD module for both Node.js verification and browser rendering.
 *
 * Implements:
 * - Circular Restricted Three-Body Problem (CR3BP) in 2D & 3D synodic rotating frame
 * - Exact Newton-Raphson solver for L1, L2, L3, L4, L5 & Routh stability eigenvalues
 * - Jacobi Constant C_J = 2*Omega - v^2 & Zero-Velocity Hill's potential
 * - Adaptive Dormand-Prince RK45 & fixed-step RK4 with 4x4 and 6x6 State Transition Matrix (STM)
 * - Differential correction (single shooting) for Planar Lyapunov periodic orbits (L1, L2)
 * - Exact Monodromy Matrix M = Phi(T, 0) eigen-decomposition -> Stable (W^s) & Unstable (W^u) tubes
 * - Poincare Surface of Section (x = 1 - mu) & automatic Heteroclinic L1 <-> L2 zero-dv connection finder
 * - 3D Differential Correction for Northern/Southern Halo orbits & Near-Rectilinear Halo Orbits (NRHO)
 * - Bicircular Restricted Four-Body Problem (BCR4BP: Sun-Earth-Moon) for Ballistic Lunar Transfer vs Hohmann
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.LagrangeEngine = factory();
  }
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const ROUTH_MU = (1 - Math.sqrt(23 / 27)) / 2; // 0.03852089650455137

  const SYSTEMS = {
    earthMoon: {
      id: 'earthMoon',
      name: 'Earth–Moon',
      mu: 0.0121505856,
      lStarKm: 384400,
      tStarSec: 375190.26, // T_orbit / (2*pi) -> 1 TU = 4.34248 days
      vStarKmS: 1.024546,
      primaryName: 'Earth',
      secondaryName: 'Moon',
      rPrimary: 6378 / 384400,   // ~0.01659
      rSecondary: 1737.4 / 384400, // ~0.00452
      primaryColor: '#4da6ff',
      secondaryColor: '#cfd6e4',
      defaultCJ: 3.152
    },
    sunJupiter: {
      id: 'sunJupiter',
      name: 'Sun–Jupiter',
      mu: 0.0009537,
      lStarKm: 778479000,
      tStarSec: 59557200,
      vStarKmS: 13.071,
      primaryName: 'Sun',
      secondaryName: 'Jupiter',
      rPrimary: 0.025,
      rSecondary: 0.009,
      primaryColor: '#ffcf66',
      secondaryColor: '#e2a36b',
      defaultCJ: 3.030
    },
    plutoCharon: {
      id: 'plutoCharon',
      name: 'Pluto–Charon (μ > μ_R)',
      mu: 0.1085,
      lStarKm: 19591,
      tStarSec: 87830,
      vStarKmS: 0.22305,
      primaryName: 'Pluto',
      secondaryName: 'Charon',
      rPrimary: 1188.3 / 19591,
      rSecondary: 606 / 19591,
      primaryColor: '#d8b49c',
      secondaryColor: '#9fb0c8',
      defaultCJ: 3.550
    },
    binaryHeavy: {
      id: 'binaryHeavy',
      name: 'Heavy Binary (μ = 0.05)',
      mu: 0.05,
      lStarKm: 384400,
      tStarSec: 375190.26,
      vStarKmS: 1.024546,
      primaryName: 'Primary',
      secondaryName: 'Companion',
      rPrimary: 0.032,
      rSecondary: 0.015,
      primaryColor: '#7cb7ff',
      secondaryColor: '#e8b87d',
      defaultCJ: 3.360
    }
  };

  // ==================== POTENTIAL & JACOBI CONSTANT ====================

  function omega(x, y, z, mu) {
    const dx1 = x + mu;
    const dx2 = x - 1 + mu;
    const r1 = Math.sqrt(dx1 * dx1 + y * y + z * z);
    const r2 = Math.sqrt(dx2 * dx2 + y * y + z * z);
    return 0.5 * (x * x + y * y) + (1 - mu) / r1 + mu / r2;
  }

  function jacobiConstant(s, mu) {
    // Accepts 4D [x,y,vx,vy] or 6D [x,y,z,vx,vy,vz]
    if (s.length === 4) {
      const om = omega(s[0], s[1], 0, mu);
      return 2 * om - (s[2] * s[2] + s[3] * s[3]);
    }
    const om = omega(s[0], s[1], s[2], mu);
    return 2 * om - (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]);
  }

  // ==================== LAGRANGE POINTS & LINEAR STABILITY ====================

  function omegaXOnAxis(x, mu) {
    const d1 = x + mu;
    const d2 = x - 1 + mu;
    return x - (1 - mu) * Math.sign(d1) / (d1 * d1) - mu * Math.sign(d2) / (d2 * d2);
  }

  function omegaXXOnAxis(x, mu) {
    const d1 = Math.abs(x + mu);
    const d2 = Math.abs(x - 1 + mu);
    return 1 + 2 * (1 - mu) / (d1 * d1 * d1) + 2 * mu / (d2 * d2 * d2);
  }

  function solveCollinearRoot(xInit, xMin, xMax, mu) {
    let x = xInit;
    for (let i = 0; i < 60; i++) {
      const f = omegaXOnAxis(x, mu);
      const df = omegaXXOnAxis(x, mu);
      const step = f / df;
      x -= step;
      if (x <= xMin) x = 0.5 * (xMin + xInit);
      if (x >= xMax) x = 0.5 * (xMax + xInit);
      if (Math.abs(step) < 1e-15) break;
    }
    return x;
  }

  function computeLagrangePoints(mu) {
    const gamma = Math.cbrt(mu / 3);
    const xL1 = solveCollinearRoot(1 - mu - gamma, -mu + 1e-6, 1 - mu - 1e-6, mu);
    const xL2 = solveCollinearRoot(1 - mu + gamma, 1 - mu + 1e-6, 2.5, mu);
    const xL3 = solveCollinearRoot(-1 - (5 / 12) * mu, -2.5, -mu - 1e-6, mu);
    const xL4 = 0.5 - mu;
    const yL4 = Math.sqrt(3) / 2;

    const pts = {
      L1: { name: 'L1', x: xL1, y: 0, C: 2 * omega(xL1, 0, 0, mu) },
      L2: { name: 'L2', x: xL2, y: 0, C: 2 * omega(xL2, 0, 0, mu) },
      L3: { name: 'L3', x: xL3, y: 0, C: 2 * omega(xL3, 0, 0, mu) },
      L4: { name: 'L4', x: xL4, y: yL4, C: 2 * omega(xL4, yL4, 0, mu) },
      L5: { name: 'L5', x: xL4, y: -yL4, C: 2 * omega(xL4, -yL4, 0, mu) }
    };

    // Linear stability of L4/L5 (Routh's criterion: 27*mu*(1-mu) < 1)
    const disc = 1 - 27 * mu * (1 - mu);
    pts.routh = {
      mu,
      muCrit: ROUTH_MU,
      stableL45: disc > 0,
      discriminant: disc,
      // Characteristic roots lambda^4 + lambda^2 + (27/4)*mu*(1-mu) = 0
      // If disc > 0: purely imaginary +/- i*omega_long, +/- i*omega_short
      omegaLong: disc > 0 ? Math.sqrt(0.5 * (1 - Math.sqrt(disc))) : 0,
      omegaShort: disc > 0 ? Math.sqrt(0.5 * (1 + Math.sqrt(disc))) : 0,
      // If disc < 0: real growth rate alpha = Re(lambda) > 0
      growthRate: disc < 0 ? Math.sqrt(0.5 * (Math.sqrt((27 / 4) * mu * (1 - mu)) - 0.5)) : 0
    };
    return pts;
  }

  // Linear center manifold frequency & amplitude ratio at collinear point L_k
  function collinearLinearData(xL, mu) {
    const d1 = Math.abs(xL + mu);
    const d2 = Math.abs(xL - 1 + mu);
    const c2 = (1 - mu) / (d1 * d1 * d1) + mu / (d2 * d2 * d2);
    const uxx = 1 + 2 * c2;
    const uyy = 1 - c2;
    // Characteristic eq: s^4 + (2 - c2) s^2 + (1 + 2c2)(1 - c2) = 0
    const b = 2 - c2;
    const c = uxx * uyy; // negative for collinear points
    const disc = Math.sqrt(b * b - 4 * c);
    const beta1 = Math.sqrt(0.5 * (-b + disc)); // real saddle exponent
    const omegaP = Math.sqrt(0.5 * (b + disc)); // planar oscillation frequency
    const omegaZ = Math.sqrt(c2);               // vertical oscillation frequency
    // Planar periodic linear solution: x = -Ax cos(w t), y = kappa Ax sin(w t)
    // => vx = Ax w sin(w t), vy = kappa Ax w cos(w t)
    const kappa = (omegaP * omegaP + uxx) / (2 * omegaP);
    return { c2, uxx, uyy, beta1, omegaP, omegaZ, kappa, period: (2 * Math.PI) / omegaP };
  }

  // ==================== CR3BP EQUATIONS OF MOTION (2D & 3D + STM) ====================

  function deriv2D(s, mu, out) {
    const x = s[0], y = s[1], vx = s[2], vy = s[3];
    const dx1 = x + mu;
    const dx2 = x - 1 + mu;
    const r1Sq = dx1 * dx1 + y * y;
    const r2Sq = dx2 * dx2 + y * y;
    const r1Cub = r1Sq * Math.sqrt(r1Sq);
    const r2Cub = r2Sq * Math.sqrt(r2Sq);
    const m1 = 1 - mu;

    out[0] = vx;
    out[1] = vy;
    out[2] = 2 * vy + x - m1 * dx1 / r1Cub - mu * dx2 / r2Cub;
    out[3] = -2 * vx + y - m1 * y / r1Cub - mu * y / r2Cub;
  }

  function deriv2DWithSTM(s, mu, out) {
    // s has length 20: [x,y,vx,vy, Phi_00..Phi_33]
    const x = s[0], y = s[1], vx = s[2], vy = s[3];
    const dx1 = x + mu;
    const dx2 = x - 1 + mu;
    const r1Sq = dx1 * dx1 + y * y;
    const r2Sq = dx2 * dx2 + y * y;
    const r1 = Math.sqrt(r1Sq);
    const r2 = Math.sqrt(r2Sq);
    const r1Cub = r1Sq * r1;
    const r2Cub = r2Sq * r2;
    const r1_5 = r1Cub * r1Sq;
    const r2_5 = r2Cub * r2Sq;
    const m1 = 1 - mu;

    out[0] = vx;
    out[1] = vy;
    out[2] = 2 * vy + x - m1 * dx1 / r1Cub - mu * dx2 / r2Cub;
    out[3] = -2 * vx + y - m1 * y / r1Cub - mu * y / r2Cub;

    const uxx = 1 - m1 / r1Cub - mu / r2Cub + 3 * m1 * dx1 * dx1 / r1_5 + 3 * mu * dx2 * dx2 / r2_5;
    const uyy = 1 - m1 / r1Cub - mu / r2Cub + 3 * m1 * y * y / r1_5 + 3 * mu * y * y / r2_5;
    const uxy = 3 * m1 * dx1 * y / r1_5 + 3 * mu * dx2 * y / r2_5;

    // A = [0 0 1 0; 0 0 0 1; uxx uxy 0 2; uxy uyy -2 0]
    for (let col = 0; col < 4; col++) {
      const p0 = s[4 + col];
      const p1 = s[8 + col];
      const p2 = s[12 + col];
      const p3 = s[16 + col];
      out[4 + col] = p2;
      out[8 + col] = p3;
      out[12 + col] = uxx * p0 + uxy * p1 + 2 * p3;
      out[16 + col] = uxy * p0 + uyy * p1 - 2 * p2;
    }
  }

  function deriv3D(s, mu, out) {
    const x = s[0], y = s[1], z = s[2], vx = s[3], vy = s[4], vz = s[5];
    const dx1 = x + mu;
    const dx2 = x - 1 + mu;
    const r1Sq = dx1 * dx1 + y * y + z * z;
    const r2Sq = dx2 * dx2 + y * y + z * z;
    const r1Cub = r1Sq * Math.sqrt(r1Sq);
    const r2Cub = r2Sq * Math.sqrt(r2Sq);
    const m1 = 1 - mu;

    out[0] = vx;
    out[1] = vy;
    out[2] = vz;
    out[3] = 2 * vy + x - m1 * dx1 / r1Cub - mu * dx2 / r2Cub;
    out[4] = -2 * vx + y - m1 * y / r1Cub - mu * y / r2Cub;
    out[5] = -m1 * z / r1Cub - mu * z / r2Cub;
  }

  function deriv3DWithSTM(s, mu, out) {
    // s has length 42: [x,y,z,vx,vy,vz, Phi(6x6)]
    const x = s[0], y = s[1], z = s[2], vx = s[3], vy = s[4], vz = s[5];
    const dx1 = x + mu;
    const dx2 = x - 1 + mu;
    const r1Sq = dx1 * dx1 + y * y + z * z;
    const r2Sq = dx2 * dx2 + y * y + z * z;
    const r1 = Math.sqrt(r1Sq);
    const r2 = Math.sqrt(r2Sq);
    const r1Cub = r1Sq * r1;
    const r2Cub = r2Sq * r2;
    const r1_5 = r1Cub * r1Sq;
    const r2_5 = r2Cub * r2Sq;
    const m1 = 1 - mu;

    out[0] = vx;
    out[1] = vy;
    out[2] = vz;
    out[3] = 2 * vy + x - m1 * dx1 / r1Cub - mu * dx2 / r2Cub;
    out[4] = -2 * vx + y - m1 * y / r1Cub - mu * y / r2Cub;
    out[5] = -m1 * z / r1Cub - mu * z / r2Cub;

    const uxx = 1 - m1 / r1Cub - mu / r2Cub + 3 * m1 * dx1 * dx1 / r1_5 + 3 * mu * dx2 * dx2 / r2_5;
    const uyy = 1 - m1 / r1Cub - mu / r2Cub + 3 * m1 * y * y / r1_5 + 3 * mu * y * y / r2_5;
    const uzz = -m1 / r1Cub - mu / r2Cub + 3 * m1 * z * z / r1_5 + 3 * mu * z * z / r2_5;
    const uxy = 3 * m1 * dx1 * y / r1_5 + 3 * mu * dx2 * y / r2_5;
    const uxz = 3 * m1 * dx1 * z / r1_5 + 3 * mu * dx2 * z / r2_5;
    const uyz = 3 * m1 * y * z / r1_5 + 3 * mu * y * z / r2_5;

    for (let col = 0; col < 6; col++) {
      const p0 = s[6 + col];
      const p1 = s[12 + col];
      const p2 = s[18 + col];
      const p3 = s[24 + col];
      const p4 = s[30 + col];
      const p5 = s[36 + col];
      out[6 + col] = p3;
      out[12 + col] = p4;
      out[18 + col] = p5;
      out[24 + col] = uxx * p0 + uxy * p1 + uxz * p2 + 2 * p4;
      out[30 + col] = uxy * p0 + uyy * p1 + uyz * p2 - 2 * p3;
      out[36 + col] = uxz * p0 + uyz * p1 + uzz * p2;
    }
  }

  // ==================== DORMAND-PRINCE RK45 ADAPTIVE INTEGRATOR ====================

  const DP_A21 = 1 / 5;
  const DP_A31 = 3 / 40, DP_A32 = 9 / 40;
  const DP_A41 = 44 / 45, DP_A42 = -56 / 15, DP_A43 = 32 / 9;
  const DP_A51 = 19372 / 6561, DP_A52 = -25360 / 2187, DP_A53 = 64448 / 6561, DP_A54 = -212 / 729;
  const DP_A61 = 9017 / 3168, DP_A62 = -355 / 33, DP_A63 = 46732 / 5247, DP_A64 = 49 / 176, DP_A65 = -5103 / 18656;
  const DP_B1 = 35 / 384, DP_B3 = 500 / 1113, DP_B4 = 125 / 192, DP_B5 = -2187 / 6784, DP_B6 = 11 / 84;
  const DP_E1 = 71 / 57600, DP_E3 = -71 / 16695, DP_E4 = 71 / 1920, DP_E5 = -17253 / 339200, DP_E6 = 22 / 525, DP_E7 = -1 / 40;

  function integrateRK45(derivFn, y0, t0, tEnd, mu, opts) {
    opts = opts || {};
    const tol = opts.tol || 1e-11;
    const maxSteps = opts.maxSteps || 15000;
    const minDt = opts.minDt || 1e-9;
    const maxDt = opts.maxDt || 0.05;
    const record = opts.record !== false;
    const stopFn = opts.stopFn || null; // (t, y, prevT, prevY) => boolean or {hit, frac}

    const n = y0.length;
    const dir = tEnd >= t0 ? 1 : -1;
    let t = t0;
    let h = dir * Math.min(opts.initDt || 0.01, Math.abs(tEnd - t0));
    const y = new Float64Array(y0);
    const yNext = new Float64Array(n);
    const tmp = new Float64Array(n);
    const k1 = new Float64Array(n);
    const k2 = new Float64Array(n);
    const k3 = new Float64Array(n);
    const k4 = new Float64Array(n);
    const k5 = new Float64Array(n);
    const k6 = new Float64Array(n);
    const k7 = new Float64Array(n);

    const traj = record ? [{ t, y: Array.from(y) }] : null;
    derivFn(y, mu, k1, t);

    let steps = 0;
    let stopped = false;

    while (dir * (tEnd - t) > 1e-14 && steps < maxSteps) {
      if (dir * (t + h - tEnd) > 0) h = tEnd - t;

      for (let i = 0; i < n; i++) tmp[i] = y[i] + h * DP_A21 * k1[i];
      derivFn(tmp, mu, k2, t + h / 5);

      for (let i = 0; i < n; i++) tmp[i] = y[i] + h * (DP_A31 * k1[i] + DP_A32 * k2[i]);
      derivFn(tmp, mu, k3, t + (3 / 10) * h);

      for (let i = 0; i < n; i++) tmp[i] = y[i] + h * (DP_A41 * k1[i] + DP_A42 * k2[i] + DP_A43 * k3[i]);
      derivFn(tmp, mu, k4, t + (4 / 5) * h);

      for (let i = 0; i < n; i++) tmp[i] = y[i] + h * (DP_A51 * k1[i] + DP_A52 * k2[i] + DP_A53 * k3[i] + DP_A54 * k4[i]);
      derivFn(tmp, mu, k5, t + (8 / 9) * h);

      for (let i = 0; i < n; i++) tmp[i] = y[i] + h * (DP_A61 * k1[i] + DP_A62 * k2[i] + DP_A63 * k3[i] + DP_A64 * k4[i] + DP_A65 * k5[i]);
      derivFn(tmp, mu, k6, t + h);

      for (let i = 0; i < n; i++) {
        yNext[i] = y[i] + h * (DP_B1 * k1[i] + DP_B3 * k3[i] + DP_B4 * k4[i] + DP_B5 * k5[i] + DP_B6 * k6[i]);
      }
      derivFn(yNext, mu, k7, t + h);

      let errMax = 0;
      const errDim = opts.errDim || Math.min(n, 6);
      for (let i = 0; i < errDim; i++) {
        const err = Math.abs(h * (DP_E1 * k1[i] + DP_E3 * k3[i] + DP_E4 * k4[i] + DP_E5 * k5[i] + DP_E6 * k6[i] + DP_E7 * k7[i]));
        const sc = tol + tol * Math.max(Math.abs(y[i]), Math.abs(yNext[i]));
        const r = err / sc;
        if (r > errMax) errMax = r;
      }

      if (errMax <= 1 || Math.abs(h) <= minDt) {
        const prevT = t;
        const prevY = stopFn ? Array.from(y) : null;
        t += h;
        y.set(yNext);
        k1.set(k7);
        steps++;
        if (record) traj.push({ t, y: Array.from(y) });

        if (stopFn && stopFn(t, y, prevT, prevY)) {
          stopped = true;
          break;
        }
      }

      const fac = errMax === 0 ? 5 : Math.min(5, Math.max(0.2, 0.9 * Math.pow(errMax, -0.2)));
      h = dir * Math.min(maxDt, Math.max(minDt, Math.abs(h) * fac));
    }

    return { t, y: Array.from(y), traj, steps, stopped };
  }

  function rk4Step(derivFn, y, t, h, mu) {
    const n = y.length;
    const k1 = new Float64Array(n);
    const k2 = new Float64Array(n);
    const k3 = new Float64Array(n);
    const k4 = new Float64Array(n);
    const tmp = new Float64Array(n);
    derivFn(y, mu, k1, t);
    for (let i = 0; i < n; i++) tmp[i] = y[i] + 0.5 * h * k1[i];
    derivFn(tmp, mu, k2, t + 0.5 * h);
    for (let i = 0; i < n; i++) tmp[i] = y[i] + 0.5 * h * k2[i];
    derivFn(tmp, mu, k3, t + 0.5 * h);
    for (let i = 0; i < n; i++) tmp[i] = y[i] + h * k3[i];
    derivFn(tmp, mu, k4, t + h);
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = y[i] + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
    return out;
  }

  // ==================== EXACT SECTION CROSSING (HENON TRICK / NEWTON) ====================

  function propagateToYZero(s0, mu, tMin, maxT, withSTM) {
    const deriv = withSTM ? deriv2DWithSTM : deriv2D;
    let prevY = s0[1];
    let hitInfo = null;
    const res = integrateRK45(deriv, s0, 0, maxT, mu, {
      tol: 1e-12,
      maxDt: 0.04,
      record: false,
      errDim: 4,
      stopFn: (t, y, pt, py) => {
        if (t > tMin && py[1] * y[1] <= 0 && pt >= 0) {
          hitInfo = { pt, py, t, y: Array.from(y) };
          return true;
        }
        prevY = y[1];
        return false;
      }
    });
    if (!hitInfo) return null;

    // Refine exact y = 0 crossing with Newton steps on t
    let tc = hitInfo.pt;
    let sc = new Float64Array(hitInfo.py);
    // Linear initial step
    const frac = Math.abs(hitInfo.py[1]) / (Math.abs(hitInfo.py[1]) + Math.abs(hitInfo.y[1]) + 1e-30);
    let dt = frac * (hitInfo.t - hitInfo.pt);
    sc = rk4Step(deriv, sc, tc, dt, mu);
    tc += dt;

    for (let i = 0; i < 8; i++) {
      if (Math.abs(sc[1]) < 1e-14) break;
      const ddt = -sc[1] / sc[3]; // -y / vy
      sc = rk4Step(deriv, sc, tc, ddt, mu);
      tc += ddt;
    }
    return { t: tc, y: Array.from(sc) };
  }

  // ==================== DIFFERENTIAL CORRECTION: PLANAR LYAPUNOV ORBITS ====================

  function correctLyapunovFixedX(x0, vy0Guess, mu, tHalfGuess) {
    let vy0 = vy0Guess;
    let lastCross = null;
    const maxT = Math.max(4.0, (tHalfGuess || 1.6) * 2.5);
    const tMin = Math.min(0.4, (tHalfGuess || 1.5) * 0.25);

    for (let iter = 0; iter < 20; iter++) {
      const s0 = new Array(20).fill(0);
      s0[0] = x0;
      s0[1] = 0;
      s0[2] = 0;
      s0[3] = vy0;
      s0[4] = 1; s0[9] = 1; s0[14] = 1; s0[19] = 1; // I_4

      const cross = propagateToYZero(s0, mu, tMin, maxT, true);
      if (!cross) return null;
      lastCross = cross;

      const vxF = cross.y[2];
      if (Math.abs(vxF) < 1e-11) break;

      const d = new Float64Array(4);
      deriv2D(cross.y, mu, d);
      const axF = d[2];
      const vyF = cross.y[3];

      // Phi(T/2, 0): rows at offset 4 + 4*r + c
      const phi13 = cross.y[4 + 4 * 1 + 3]; // dy/dvy0
      const phi23 = cross.y[4 + 4 * 2 + 3]; // dvx/dvy0
      const dvxDvy0 = phi23 - (axF / vyF) * phi13;

      let dvy = -vxF / dvxDvy0;
      if (Math.abs(dvy) > 0.15) dvy = Math.sign(dvy) * 0.15;
      vy0 += dvy;
    }

    if (!lastCross || Math.abs(lastCross.y[2]) > 1e-8) return null;
    const T = 2 * lastCross.t;
    const state0 = [x0, 0, 0, vy0];
    const CJ = jacobiConstant(state0, mu);
    return { x0, vy0, state0, T, halfT: lastCross.t, CJ, residual: Math.abs(lastCross.y[2]) };
  }

  /**
   * Compute exact planar Lyapunov periodic orbit around L1 or L2 at target Jacobi Constant C_J.
   * Uses continuation from linear small-amplitude guess + Newton-secant targeting on C_J.
   */
  function findLyapunovAtCJ(pointName, targetCJ, mu) {
    const L = computeLagrangePoints(mu);
    const pt = L[pointName];
    if (!pt || targetCJ >= pt.C - 1e-6) return null;

    const lin = collinearLinearData(pt.x, mu);
    const sign = pointName === 'L1' ? -1 : 1; // step away from Moon initially (or toward)
    // Start with tiny amplitude and continue outward until C_J crosses targetCJ
    let amp = 0.002;
    let prev = null;
    let curr = null;

    for (let step = 0; step < 80; step++) {
      const x0 = pt.x + sign * amp;
      const vyGuess = prev
        ? prev.vy0 + (amp - Math.abs(prev.x0 - pt.x)) * (prev.vy0 / Math.max(1e-6, Math.abs(prev.x0 - pt.x)))
        : -sign * lin.kappa * lin.omegaP * amp;
      const tHalfGuess = prev ? prev.halfT : lin.period / 2;

      const orb = correctLyapunovFixedX(x0, vyGuess, mu, tHalfGuess);
      if (!orb) {
        amp *= 0.7;
        continue;
      }
      if (orb.CJ <= targetCJ) {
        curr = orb;
        break;
      }
      prev = orb;
      // Adaptive step growth based on how far CJ still is
      const dC = orb.CJ - targetCJ;
      const dPrevC = prev ? Math.abs(pt.C - orb.CJ) : 1e-4;
      const scale = Math.min(1.6, Math.max(1.12, Math.sqrt(Math.max(1.0, (dC + dPrevC) / Math.max(1e-6, dPrevC)))));
      amp = Math.min(0.22, amp * scale);
    }

    if (!curr) return prev;

    // Refine x0 by safeguarded secant/bisection so orb.CJ === targetCJ
    let a = prev || { x0: pt.x, vy0: 0, CJ: pt.C, halfT: lin.period / 2 };
    let b = curr;
    for (let iter = 0; iter < 30; iter++) {
      if (Math.abs(b.CJ - targetCJ) < 1e-11 || Math.abs(a.CJ - targetCJ) < 1e-11) break;
      let tFrac = (targetCJ - a.CJ) / (b.CJ - a.CJ);
      if (!(tFrac > 0.1 && tFrac < 0.9) || iter % 3 === 2) tFrac = 0.5;
      const xMid = a.x0 + tFrac * (b.x0 - a.x0);
      const vyMid = a.vy0 + tFrac * (b.vy0 - a.vy0);
      const mid = correctLyapunovFixedX(xMid, vyMid, mu, 0.5 * (a.halfT + b.halfT));
      if (!mid) break;
      if (mid.CJ > targetCJ) {
        a = mid;
      } else {
        b = mid;
      }
    }

    const best = Math.abs(b.CJ - targetCJ) < Math.abs(a.CJ - targetCJ) ? b : a;
    return enrichLyapunovWithMonodromy(best, pointName, mu);
  }

  // ==================== MONODROMY MATRIX & INVARIANT MANIFOLDS ====================

  function mat4MulVec(M, v) {
    const out = [0, 0, 0, 0];
    for (let r = 0; r < 4; r++) {
      out[r] = M[4 * r] * v[0] + M[4 * r + 1] * v[1] + M[4 * r + 2] * v[2] + M[4 * r + 3] * v[3];
    }
    return out;
  }

  function norm4(v) {
    return Math.hypot(v[0], v[1], v[2], v[3]);
  }

  function invert4x4(m) {
    const a = Array.from(m);
    const inv = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    for (let i = 0; i < 4; i++) {
      let piv = i;
      for (let r = i + 1; r < 4; r++) {
        if (Math.abs(a[4 * r + i]) > Math.abs(a[4 * piv + i])) piv = r;
      }
      if (piv !== i) {
        for (let c = 0; c < 4; c++) {
          let t = a[4 * i + c]; a[4 * i + c] = a[4 * piv + c]; a[4 * piv + c] = t;
          t = inv[4 * i + c]; inv[4 * i + c] = inv[4 * piv + c]; inv[4 * piv + c] = t;
        }
      }
      const d = a[4 * i + i];
      for (let c = 0; c < 4; c++) { a[4 * i + c] /= d; inv[4 * i + c] /= d; }
      for (let r = 0; r < 4; r++) {
        if (r === i) continue;
        const f = a[4 * r + i];
        for (let c = 0; c < 4; c++) {
          a[4 * r + c] -= f * a[4 * i + c];
          inv[4 * r + c] -= f * inv[4 * i + c];
        }
      }
    }
    return inv;
  }

  function det4x4(m) {
    const a = Array.from(m);
    let det = 1;
    for (let i = 0; i < 4; i++) {
      let piv = i;
      for (let r = i + 1; r < 4; r++) {
        if (Math.abs(a[4 * r + i]) > Math.abs(a[4 * piv + i])) piv = r;
      }
      if (Math.abs(a[4 * piv + i]) < 1e-18) return 0;
      if (piv !== i) {
        det = -det;
        for (let c = 0; c < 4; c++) {
          const t = a[4 * i + c]; a[4 * i + c] = a[4 * piv + c]; a[4 * piv + c] = t;
        }
      }
      det *= a[4 * i + i];
      for (let r = i + 1; r < 4; r++) {
        const f = a[4 * r + i] / a[4 * i + i];
        for (let c = i; c < 4; c++) a[4 * r + c] -= f * a[4 * i + c];
      }
    }
    return det;
  }

  function powerIterationDominant(M) {
    let v = [0.71, -0.37, 0.51, 0.29];
    let vn = norm4(v);
    v = v.map(x => x / vn);
    let lambda = 1;
    for (let i = 0; i < 80; i++) {
      const w = mat4MulVec(M, v);
      const wn = norm4(w);
      // Sign from dot product
      const dot = w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3];
      lambda = dot >= 0 ? wn : -wn;
      v = w.map(x => x / wn);
    }
    // Canonicalize x-component positive
    if (v[0] < 0) v = v.map(x => -x);
    return { lambda, vec: v };
  }

  function enrichLyapunovWithMonodromy(orb, pointName, mu) {
    const s0 = new Array(20).fill(0);
    s0[0] = orb.state0[0]; s0[1] = orb.state0[1]; s0[2] = orb.state0[2]; s0[3] = orb.state0[3];
    s0[4] = 1; s0[9] = 1; s0[14] = 1; s0[19] = 1;

    // Integrate full period T sampling N points along orbit + STM at each point
    const N = 72;
    const samples = [];
    let cur = s0;
    const dt = orb.T / N;
    for (let k = 0; k < N; k++) {
      samples.push({
        tau: k * dt,
        state: cur.slice(0, 4),
        phi: cur.slice(4, 20)
      });
      const res = integrateRK45(deriv2DWithSTM, cur, k * dt, (k + 1) * dt, mu, {
        tol: 1e-12, maxDt: 0.03, record: false, errDim: 4
      });
      cur = res.y;
    }

    const M = cur.slice(4, 20);
    const detM = det4x4(M);
    const unstable = powerIterationDominant(M);
    const Minv = invert4x4(M);
    const stableInv = powerIterationDominant(Minv);
    const lambdaU = unstable.lambda;
    const lambdaS = 1 / stableInv.lambda;

    return {
      pointName,
      mu,
      x0: orb.x0,
      vy0: orb.vy0,
      state0: orb.state0,
      T: orb.T,
      CJ: orb.CJ,
      closureErr: Math.hypot(cur[0] - s0[0], cur[1] - s0[1], cur[2] - s0[2], cur[3] - s0[3]),
      monodromy: M,
      detM,
      lambdaU,
      lambdaS,
      stabilityIndex: 0.5 * (lambdaU + lambdaS),
      vecU: unstable.vec,
      vecS: stableInv.vec,
      samples
    };
  }

  /**
   * Propagate invariant manifold trajectories from a periodic Lyapunov orbit.
   * kind: 'unstable' (forward) or 'stable' (backward)
   * branch: 'interior' (toward Moon x=1-mu) or 'exterior' (away from Moon)
   */
  function computeManifoldTube(orbit, kind, branch, opts) {
    opts = opts || {};
    const numTraj = opts.numTraj || 24;
    const eps = opts.eps || 1e-4;
    const maxTime = opts.maxTime || 4.8;
    const stopAtX = opts.stopAtX !== undefined ? opts.stopAtX : null; // e.g., 1 - mu
    const stopCutCount = opts.stopCutCount || 1;
    const mu = orbit.mu;
    const xMoon = 1 - mu;

    const baseVec = kind === 'unstable' ? orbit.vecU : orbit.vecS;
    const tSign = kind === 'unstable' ? 1 : -1;
    const rMoonMin = Math.max(0.004, (SYSTEMS.earthMoon.rSecondary) * 0.8);
    const rEarthMin = 0.014;

    const trajectories = [];
    const poincareCuts = [];

    for (let i = 0; i < numTraj; i++) {
      const idx = Math.floor((i * orbit.samples.length) / numTraj);
      const smp = orbit.samples[idx];
      const vLocal = mat4MulVec(smp.phi, baseVec);
      const vn = norm4(vLocal);
      for (let j = 0; j < 4; j++) vLocal[j] /= vn;

      // Determine which +/- sign heads toward interior (Moon) vs exterior
      // Test short step for both +1 and -1
      const sPlus = smp.state.map((val, j) => val + eps * vLocal[j]);
      const sMinus = smp.state.map((val, j) => val - eps * vLocal[j]);

      const testT = tSign * 0.35;
      const rPlus = integrateRK45(deriv2D, sPlus, 0, testT, mu, { tol: 1e-9, record: false });
      const rMinus = integrateRK45(deriv2D, sMinus, 0, testT, mu, { tol: 1e-9, record: false });

      const distPlus = Math.abs(rPlus.y[0] - xMoon);
      const distMinus = Math.abs(rMinus.y[0] - xMoon);
      // For interior branch: want smaller distance to Moon x = 1-mu
      let chosen;
      if (branch === 'interior') {
        chosen = distPlus < distMinus ? sPlus : sMinus;
      } else {
        chosen = distPlus >= distMinus ? sPlus : sMinus;
      }

      let cutsFound = 0;
      let cutState = null;

      const res = integrateRK45(deriv2D, chosen, 0, tSign * maxTime, mu, {
        tol: 1e-10,
        maxDt: 0.035,
        record: true,
        stopFn: (t, y, pt, py) => {
          // Collision guard
          const r2 = Math.hypot(y[0] - xMoon, y[1]);
          const r1 = Math.hypot(y[0] + mu, y[1]);
          if (r2 < rMoonMin || r1 < rEarthMin || Math.hypot(y[0], y[1]) > 2.6) return true;

          if (stopAtX !== null && Math.abs(t) > 0.25) {
            const dxPrev = py[0] - stopAtX;
            const dxCurr = y[0] - stopAtX;
            if ((dxPrev <= 0 && dxCurr > 0) || (dxPrev >= 0 && dxCurr < 0)) {
              cutsFound++;
              if (cutsFound >= stopCutCount) {
                // Refine exact crossing at x = stopAtX
                const frac = Math.abs(dxPrev) / (Math.abs(dxPrev) + Math.abs(dxCurr) + 1e-30);
                let dt = frac * (t - pt);
                let sc = rk4Step(deriv2D, new Float64Array(py), pt, dt, mu);
                let tc = pt + dt;
                for (let k = 0; k < 6; k++) {
                  if (Math.abs(sc[0] - stopAtX) < 1e-13) break;
                  const ddt = -(sc[0] - stopAtX) / sc[2];
                  sc = rk4Step(deriv2D, sc, tc, ddt, mu);
                  tc += ddt;
                }
                cutState = { t: tc, state: Array.from(sc), idx: i };
                return true;
              }
            }
          }
          return false;
        }
      });

      const pts = res.traj.map(p => [p.y[0], p.y[1]]);
      if (cutState) {
        pts[pts.length - 1] = [cutState.state[0], cutState.state[1]];
        poincareCuts.push(cutState);
      }
      trajectories.push({ pts, cut: cutState, init: chosen });
    }

    return { kind, branch, orbit, trajectories, poincareCuts };
  }

  // ==================== POINCARE INTERSECTION & HETEROCLINIC TRANSFER ====================

  function segmentIntersect2D(a, b, c, d) {
    const rX = b[0] - a[0], rY = b[1] - a[1];
    const sX = d[0] - c[0], sY = d[1] - c[1];
    const denom = rX * sY - rY * sX;
    if (Math.abs(denom) < 1e-14) return null;
    const qpX = c[0] - a[0], qpY = c[1] - a[1];
    const t = (qpX * sY - qpY * sX) / denom;
    const u = (qpX * rY - qpY * rX) / denom;
    if (t >= 0 && t <= 1 && u >= 0 && u <= 1) {
      return { x: a[0] + t * rX, y: a[1] + t * rY, t, u };
    }
    return null;
  }

  /**
   * Find exact Heteroclinic intersections between W^u(L1, interior) and W^s(L2, interior)
   * on the Poincare section U1: x = 1 - mu (with vx > 0, moving from L1 toward L2).
   */
  function findHeteroclinicConnections(tubeL1U, tubeL2S, mu, targetCJ) {
    const xSec = 1 - mu;
    const cuts1 = tubeL1U.poincareCuts.filter(c => c.state[2] > 0);
    const cuts2 = tubeL2S.poincareCuts.filter(c => c.state[2] > 0);

    // Order each closed loop around its centroid in (y, vy) plane
    function orderLoop(cuts) {
      if (cuts.length < 3) return [];
      // Sort by manifold sample index (natural periodic phase around the Lyapunov orbit!)
      const sorted = cuts.slice().sort((a, b) => a.idx - b.idx);
      return sorted.map(c => ({ y: c.state[1], vy: c.state[3], vx: c.state[2], t: c.t, idx: c.idx }));
    }

    const loop1 = orderLoop(cuts1);
    const loop2 = orderLoop(cuts2);
    const intersections = [];

    if (loop1.length >= 3 && loop2.length >= 3) {
      for (let i = 0; i < loop1.length; i++) {
        const p1 = loop1[i];
        const p2 = loop1[(i + 1) % loop1.length];
        // Skip huge jump if a cut missed
        if (Math.hypot(p2.y - p1.y, p2.vy - p1.vy) > 0.6) continue;
        for (let j = 0; j < loop2.length; j++) {
          const q1 = loop2[j];
          const q2 = loop2[(j + 1) % loop2.length];
          if (Math.hypot(q2.y - q1.y, q2.vy - q1.vy) > 0.6) continue;
          const hit = segmentIntersect2D([p1.y, p1.vy], [p2.y, p2.vy], [q1.y, q1.vy], [q2.y, q2.vy]);
          if (hit) {
            // Reconstruct exact 4D state on x = 1 - mu with exact Jacobi constant targetCJ and vx > 0
            const yH = hit.x;
            const vyH = hit.y;
            const om = omega(xSec, yH, 0, mu);
            const vxSq = 2 * om - targetCJ - vyH * vyH;
            if (vxSq > 1e-8) {
              const stateSec = [xSec, yH, Math.sqrt(vxSq), vyH];
              // Avoid duplicates
              if (!intersections.some(e => Math.hypot(e.y - yH, e.vy - vyH) < 1e-3)) {
                intersections.push({
                  y: yH,
                  vy: vyH,
                  vx: Math.sqrt(vxSq),
                  stateSec,
                  CJ: jacobiConstant(stateSec, mu)
                });
              }
            }
          }
        }
      }
    }

    // Build full zero-dv heteroclinic trajectories for each intersection (backward -> L1, forward -> L2)
    const connections = intersections.map((inter, k) => {
      const back = integrateRK45(deriv2D, inter.stateSec, 0, -4.6, mu, { tol: 1e-11, maxDt: 0.025, record: true });
      const fwd = integrateRK45(deriv2D, inter.stateSec, 0, 4.6, mu, { tol: 1e-11, maxDt: 0.025, record: true });

      const backPts = back.traj.slice().reverse().map(p => ({ t: p.t, y: p.y }));
      const fwdPts = fwd.traj.slice(1).map(p => ({ t: p.t, y: p.y }));
      const full = backPts.concat(fwdPts);
      const tShift = -full[0].t;
      const trajectory = full.map(p => ({ t: p.t + tShift, x: p.y[0], y: p.y[1], vx: p.y[2], vy: p.y[3] }));

      // Check closest approach to L1 orbit and L2 orbit
      const minDistL1 = Math.min(...back.traj.map(p => Math.min(...tubeL1U.orbit.samples.map(s => Math.hypot(p.y[0] - s.state[0], p.y[1] - s.state[1])))));
      const minDistL2 = Math.min(...fwd.traj.map(p => Math.min(...tubeL2S.orbit.samples.map(s => Math.hypot(p.y[0] - s.state[0], p.y[1] - s.state[1])))));

      return {
        id: k,
        y: inter.y,
        vy: inter.vy,
        vx: inter.vx,
        stateSec: inter.stateSec,
        CJ: inter.CJ,
        minDistL1,
        minDistL2,
        totalTime: trajectory[trajectory.length - 1].t,
        trajectory
      };
    });

    return { loop1, loop2, connections };
  }

  // ==================== 3D HALO & NRHO DIFFERENTIAL CORRECTION ====================

  function propagate3DToYZero(s0, mu, tMin, maxT) {
    let hit = null;
    integrateRK45(deriv3DWithSTM, s0, 0, maxT, mu, {
      tol: 1e-11,
      maxDt: 0.04,
      record: false,
      errDim: 6,
      stopFn: (t, y, pt, py) => {
        if (t > tMin && py[1] * y[1] <= 0) {
          hit = { pt, py, t, y: Array.from(y) };
          return true;
        }
        return false;
      }
    });
    if (!hit) return null;
    const frac = Math.abs(hit.py[1]) / (Math.abs(hit.py[1]) + Math.abs(hit.y[1]) + 1e-30);
    let dt = frac * (hit.t - hit.pt);
    let sc = rk4Step(deriv3DWithSTM, new Float64Array(hit.py), hit.pt, dt, mu);
    let tc = hit.pt + dt;
    for (let i = 0; i < 8; i++) {
      if (Math.abs(sc[1]) < 1e-13) break;
      const ddt = -sc[1] / sc[4];
      sc = rk4Step(deriv3DWithSTM, sc, tc, ddt, mu);
      tc += ddt;
    }
    return { t: tc, y: Array.from(sc) };
  }

  /**
   * 3D Single-Shooting Differential Corrector for symmetric Halo orbits (xz-plane symmetric).
   * Fixes z0 (or x0 when fixVar === 'x0') and solves for the remaining two of (x0, z0, vy0)
   * such that vx(T/2) = 0 and vz(T/2) = 0 at the y(T/2) = 0 crossing.
   */
  function correct3DHalo(x0Init, z0Init, vy0Init, mu, opts) {
    opts = opts || {};
    const fixVar = opts.fixVar || 'z0';
    let x0 = x0Init, z0 = z0Init, vy0 = vy0Init;
    const tMin = opts.tMin || 0.3;
    const maxT = opts.maxT || 3.5;
    let lastCross = null;

    for (let iter = 0; iter < 25; iter++) {
      const s0 = new Array(42).fill(0);
      s0[0] = x0; s0[1] = 0; s0[2] = z0; s0[3] = 0; s0[4] = vy0; s0[5] = 0;
      for (let d = 0; d < 6; d++) s0[6 + 6 * d + d] = 1;

      const cross = propagate3DToYZero(s0, mu, tMin, maxT);
      if (!cross) return null;
      lastCross = cross;

      const vxF = cross.y[3];
      const vzF = cross.y[5];
      if (Math.hypot(vxF, vzF) < 1e-10) break;

      const acc = new Float64Array(6);
      deriv3D(cross.y, mu, acc);
      const axF = acc[3], azF = acc[5], vyF = cross.y[4];
      const P = (r, c) => cross.y[6 + 6 * r + c];

      // Variable columns: either (x0=0, vy0=4) if fixing z0, or (z0=2, vy0=4) if fixing x0
      const cA = fixVar === 'z0' ? 0 : 2;
      const cB = 4;

      const j00 = P(3, cA) - (axF / vyF) * P(1, cA);
      const j01 = P(3, cB) - (axF / vyF) * P(1, cB);
      const j10 = P(5, cA) - (azF / vyF) * P(1, cA);
      const j11 = P(5, cB) - (azF / vyF) * P(1, cB);

      const det = j00 * j11 - j01 * j10;
      if (Math.abs(det) < 1e-14) return null;

      let dA = -(j11 * vxF - j01 * vzF) / det;
      let dB = -(-j10 * vxF + j00 * vzF) / det;
      const stepNorm = Math.hypot(dA, dB);
      if (stepNorm > 0.08) {
        dA *= 0.08 / stepNorm;
        dB *= 0.08 / stepNorm;
      }

      if (fixVar === 'z0') x0 += dA; else z0 += dA;
      vy0 += dB;
    }

    if (!lastCross || Math.hypot(lastCross.y[3], lastCross.y[5]) > 1e-7) return null;
    const T = 2 * lastCross.t;
    const state0 = [x0, 0, z0, 0, vy0, 0];

    // Integrate full 3D orbit for rendering & verification
    const full = integrateRK45(deriv3D, state0, 0, T, mu, { tol: 1e-11, maxDt: 0.02, record: true });
    const end = full.y;
    const closureErr = Math.hypot(end[0] - state0[0], end[1] - state0[1], end[2] - state0[2],
      end[3] - state0[3], end[4] - state0[4], end[5] - state0[5]);

    return {
      state0,
      T,
      halfT: lastCross.t,
      CJ: jacobiConstant(state0, mu),
      closureErr,
      pts: full.traj.map(p => [p.y[0], p.y[1], p.y[2]])
    };
  }

  /**
   * Generate a family of true 3D Earth-Moon Halo orbits by natural parameter continuation:
   * - L2 Northern Halo (classic)
   * - L2 Southern Halo (JWST-style / Apollo comms)
   * - L2 Southern Near-Rectilinear Halo Orbit (CAPSTONE / Artemis Gateway 9:2 NRHO!)
   * - L1 Northern Halo
   */
  function getEarthMoon3DHaloPresets() {
    const mu = SYSTEMS.earthMoon.mu;
    const presets = [];

    // Verified starting seeds in Earth-Moon CR3BP (refined to < 1e-10 by live 3D differential correction!)
    const seeds = [
      {
        id: 'l2_halo_north',
        name: 'Earth–Moon L2 Northern Halo',
        subtitle: 'Classic 3D bifurcation orbit (continuous Earth + lunar farside line-of-sight)',
        x0: 1.1540, z0: 0.1380, vy0: -0.2145, fixVar: 'z0', maxT: 2.5, tMin: 0.5,
        color: '#38e2d4'
      },
      {
        id: 'l2_halo_south',
        name: 'Earth–Moon L2 Southern Halo',
        subtitle: 'Mirror southern family (high south-pole visibility)',
        x0: 1.1540, z0: -0.1380, vy0: -0.2145, fixVar: 'z0', maxT: 2.5, tMin: 0.5,
        color: '#88c0ff'
      },
      {
        id: 'l2_nrho_gateway',
        name: 'Artemis / CAPSTONE Southern NRHO',
        subtitle: 'Near-Rectilinear Halo Orbit (~6.5 day period, nearly stable lunar polar swoop)',
        x0: 1.02188, z0: -0.1820, vy0: -0.1029, fixVar: 'x0', maxT: 1.6, tMin: 0.25,
        color: '#f6a944'
      },
      {
        id: 'l1_halo_north',
        name: 'Earth–Moon L1 Northern Halo',
        subtitle: 'Cislunar gateway staging orbit between Earth and Moon',
        x0: 0.83097, z0: 0.1200, vy0: 0.23486, fixVar: 'z0', maxT: 2.4, tMin: 0.4,
        color: '#b78cff'
      }
    ];

    for (const s of seeds) {
      const orb = correct3DHalo(s.x0, s.z0, s.vy0, mu, { fixVar: s.fixVar, maxT: s.maxT, tMin: s.tMin });
      if (orb) {
        presets.push(Object.assign({}, s, orb, {
          periodDays: (orb.T * SYSTEMS.earthMoon.tStarSec) / 86400
        }));
      }
    }
    return presets;
  }

  // ==================== BICIRCULAR 4-BODY PROBLEM (SUN-EARTH-MOON): HITEN vs HOHMANN ====================

  const BCR4BP = {
    mu: 0.0121505856,
    ms: 328900.54,      // M_Sun / (M_Earth + M_Moon)
    as: 388.81114,      // 1 AU / 384,400 km
    omegaS: -0.925195985 // Sun angular velocity in Earth-Moon rotating frame (rad / TU)
  };

  function derivBCR4BP(s, params, out, t) {
    const mu = params.mu;
    const ms = params.ms;
    const as = params.as;
    const thS = params.theta0 + params.omegaS * t;
    const xS = as * Math.cos(thS);
    const yS = as * Math.sin(thS);

    const x = s[0], y = s[1], vx = s[2], vy = s[3];
    const dx1 = x + mu;
    const dx2 = x - 1 + mu;
    const r1Sq = dx1 * dx1 + y * y;
    const r2Sq = dx2 * dx2 + y * y;
    const r1Cub = r1Sq * Math.sqrt(r1Sq);
    const r2Cub = r2Sq * Math.sqrt(r2Sq);

    const dxS = x - xS;
    const dyS = y - yS;
    const rSSq = dxS * dxS + dyS * dyS;
    const rSCub = rSSq * Math.sqrt(rSSq);
    const asCub = as * as * as;

    const m1 = 1 - mu;
    // Subtract Sun's acceleration on the Earth-Moon barycenter (-ms * [xS, yS] / as^3)
    const axSun = -ms * dxS / rSCub - ms * xS / asCub;
    const aySun = -ms * dyS / rSCub - ms * yS / asCub;

    out[0] = vx;
    out[1] = vy;
    out[2] = 2 * vy + x - m1 * dx1 / r1Cub - mu * dx2 / r2Cub + axSun;
    out[3] = -2 * vx + y - m1 * y / r1Cub - mu * y / r2Cub + aySun;
  }

  /**
   * Compute lunar-centric specific Keplerian energy E_Moon = 0.5*v_rel^2 - mu/r_Moon
   * (in inertial velocity relative to Moon!). E_Moon < 0 means genuine BALLISTIC CAPTURE!
   */
  function lunarKeplerEnergy(s, mu) {
    const x = s[0], y = s[1], vx = s[2], vy = s[3];
    const rx = x - (1 - mu);
    const ry = y;
    const r = Math.hypot(rx, ry);
    // Relative inertial velocity = rotating velocity + omega x r_rel
    const vix = vx - ry;
    const viy = vy + rx;
    const vSq = vix * vix + viy * viy;
    const E = 0.5 * vSq - mu / r;
    const vCirc = Math.sqrt(mu / r);
    const vRel = Math.sqrt(vSq);
    // Retrograde burn needed to circularize at radius r (in km/s)
    const dvCircKmS = Math.abs(vRel - vCirc) * SYSTEMS.earthMoon.vStarKmS;
    return { r, rKm: r * SYSTEMS.earthMoon.lStarKm, vRel, E, captured: E < 0, dvCircKmS };
  }

  // Convert synodic rotating coordinates (x, y) at time t to barycentric inertial frame
  function rotatingToInertial(x, y, t) {
    const c = Math.cos(t), s = Math.sin(t);
    return [c * x - s * y, s * x + c * y];
  }

  // ==================== VERIFIED MISSION PRESETS (BENCH I & BENCH III) ====================

  const SANDBOX_PRESETS = {
    tadpole: {
      id: 'tadpole',
      name: 'L4 Trojan Tadpole',
      system: 'earthMoon',
      desc: 'Stable libration around L4 (μ < μ_R = 0.03852) — like Jupiter’s Trojan asteroids',
      state: [0.5 - 0.0121505856 + 0.025, Math.sqrt(3) / 2 - 0.015, 0.008, -0.014],
      maxT: 36
    },
    horseshoe: {
      id: 'horseshoe',
      name: 'L4–L3–L5 Horseshoe',
      system: 'sunJupiter',
      desc: 'Co-orbital horseshoe looping past L4, L3, and L5 (like Saturn’s moons Janus & Epimetheus)',
      state: [0.5 - 0.0009537 + 0.024, Math.sqrt(3) / 2, 0, 0],
      maxT: 160
    },
    freeReturn: {
      id: 'freeReturn',
      name: 'Apollo Figure-8 Free Return',
      system: 'earthMoon',
      desc: 'Slingshots around the Moon and returns straight around Earth without a lunar burn',
      state: [1.090, 0.0, 0.0, -0.960],
      maxT: 9.5
    },
    l1Hopper: {
      id: 'l1Hopper',
      name: 'L1 Neck Transit (Earth ↔ Moon)',
      system: 'earthMoon',
      desc: 'C_J = 3.1744 sits strictly between C_L1 (3.188) and C_L2 (3.172): the L1 Earth–Moon bridge is OPEN while L2 to deep space stays SEALED!',
      state: [0.836915, 0.0, 0.118, 0.0],
      maxT: 18
    },
    routhUnstable: {
      id: 'routhUnstable',
      name: 'Pluto–Charon L4 Instability',
      system: 'plutoCharon',
      desc: 'μ = 0.1085 > μ_R (0.03852): Routh’s criterion fails, so L4 ejects the probe in an exponential spiral!',
      state: [0.5 - 0.1085 + 0.015, Math.sqrt(3) / 2, 0.0, 0.0],
      maxT: 24
    }
  };

  /**
   * Verified 4-Body (Sun-Earth-Moon BCR4BP) Ballistic Lunar Transfer (Belbruno-Miller / Hiten 1991 class)
   * vs. Classic Direct Hohmann Transfer — integrated live from exact equations of motion.
   */
  const TRANSFER_DUEL_SEEDS = {
    hitenBLT: {
      name: 'Belbruno–Miller BLT (Hiten 1991 class)',
      s0: [-0.028875807158870826, 0.005034673908971274, -3.0696610594356013, -10.131829878590377],
      thetaLaunch: 24.84152564,
      tArrival: 21.899694,
      tTotal: 23.1, // include short post-perilune ballistic capture arc
      tliKmS: 3.1594
    },
    hohmann: {
      name: 'Direct Hohmann Transfer (Apollo-style)',
      s0: [-0.019476391284290344, -0.015464999863273363, 9.616360714446332, -4.543141403207439],
      thetaLaunch: 0.4,
      tArrival: 1.0777,
      tTotal: 1.65, // shows hyperbolic flyby if no 749 m/s LOI burn is fired!
      tliKmS: 3.1351
    }
  };

  function computeTransferDuel() {
    const mu = BCR4BP.mu;
    const daysPerTU = SYSTEMS.earthMoon.tStarSec / 86400;

    function runOne(seed) {
      const params = Object.assign({}, BCR4BP, { theta0: seed.thetaLaunch });
      const res = integrateRK45(derivBCR4BP, seed.s0, 0, seed.tTotal, params, {
        tol: 1e-11, maxDt: 0.025, record: true
      });
      let minR2 = 999, periIdx = 0, maxR1 = 0;
      const pts = res.traj.map((p, i) => {
        const r1 = Math.hypot(p.y[0] + mu, p.y[1]);
        const r2 = Math.hypot(p.y[0] - (1 - mu), p.y[1]);
        if (r1 > maxR1) maxR1 = r1;
        if (p.t > seed.tArrival * 0.7 && r2 < minR2) {
          minR2 = r2;
          periIdx = i;
        }
        const ke = lunarKeplerEnergy(p.y, mu);
        const sunAng = seed.thetaLaunch + BCR4BP.omegaS * p.t;
        return {
          t: p.t,
          days: p.t * daysPerTU,
          x: p.y[0],
          y: p.y[1],
          vx: p.y[2],
          vy: p.y[3],
          r2,
          E_Moon: ke.E,
          captured: ke.captured,
          sunAng
        };
      });
      const peri = pts[periIdx];
      const kePeri = lunarKeplerEnergy([peri.x, peri.y, peri.vx, peri.vy], mu);
      return {
        name: seed.name,
        pts,
        periIdx,
        flightDays: peri.days,
        apogeeKm: maxR1 * SYSTEMS.earthMoon.lStarKm,
        periluneAltKm: (minR2 - SYSTEMS.earthMoon.rSecondary) * SYSTEMS.earthMoon.lStarKm,
        tliKmS: seed.tliKmS,
        loiCircKmS: kePeri.dvCircKmS,
        loiCaptureKmS: kePeri.captured ? 0 : Math.max(0, (Math.sqrt(2 * kePeri.E + 2 * mu / kePeri.r) - Math.sqrt(2 * mu / kePeri.r)) * SYSTEMS.earthMoon.vStarKmS),
        totalCircKmS: seed.tliKmS + kePeri.dvCircKmS,
        E_Moon: kePeri.E,
        ballisticCapture: kePeri.captured
      };
    }

    const blt = runOne(TRANSFER_DUEL_SEEDS.hitenBLT);
    const hoh = runOne(TRANSFER_DUEL_SEEDS.hohmann);
    return {
      blt,
      hoh,
      loiSavingsKmS: hoh.loiCircKmS - blt.loiCircKmS,
      totalSavingsKmS: hoh.totalCircKmS - blt.totalCircKmS
    };
  }

  return {
    ROUTH_MU,
    SYSTEMS,
    BCR4BP,
    SANDBOX_PRESETS,
    TRANSFER_DUEL_SEEDS,
    omega,
    jacobiConstant,
    computeLagrangePoints,
    collinearLinearData,
    deriv2D,
    deriv2DWithSTM,
    deriv3D,
    deriv3DWithSTM,
    derivBCR4BP,
    integrateRK45,
    rk4Step,
    correctLyapunovFixedX,
    findLyapunovAtCJ,
    computeManifoldTube,
    findHeteroclinicConnections,
    correct3DHalo,
    getEarthMoon3DHaloPresets,
    computeTransferDuel,
    lunarKeplerEnergy,
    rotatingToInertial,
    det4x4
  };
}));
