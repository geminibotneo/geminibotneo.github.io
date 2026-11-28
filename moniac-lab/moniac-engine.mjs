/**
 * MONIAC (1949) — Hydraulic Macroeconomic Computer & Control Theory Engine
 * Pure Float64 RK4 integrators + exact Abel-integral Torricelli quadrature.
 *
 * Modules:
 *  1. MoniacCabinet        — Mark II open-economy stock-flow hydraulic cabinet (Phillips 1950)
 *  2. SutroWeirLab         — Torricelli's Law & Sutro proportional weir exact Abel transform
 *  3. PhillipsPIDLab       — Lagged multiplier-accelerator + PID fiscal control (Phillips 1954)
 *  4. MeadeTwinMoniacs     — Coupled two-country hydraulic machines UK <-> USA (Meade 1951-52)
 */

export const GRAVITY = 9.80665;

// ============================================================================
// 1. MARK II MONIAC HYDRAULIC CABINET (Phillips 1950, Economica)
// ============================================================================

export const CAM_REGIMES = {
  standard: {
    id: 'standard',
    label: '1950 LSE Standard Keynesian',
    shortLabel: 'Standard IS–LM',
    description: 'Smooth hyperbolic liquidity-preference Perspex cam: both fiscal and monetary policy move output.',
    I0: 23.0,
    bInv: 2.0,
    rFn: (m2) => 1.2 + 12.5 * Math.exp(-Math.max(0.1, m2) / 20.0),
  },
  trap: {
    id: 'trap',
    label: 'Keynesian Liquidity Trap',
    shortLabel: 'Liquidity Trap',
    description: 'Flat floor at r = 1.5%: pouring Central Bank water into M2 does nothing, while +G pulls idle cash into M1 with zero crowding out.',
    I0: 15.0,
    bInv: 2.2,
    rFn: (m2) => 1.5 + 18.0 * Math.exp(-Math.max(0.0, m2 - 4.0) / 2.5),
  },
  classical: {
    id: 'classical',
    label: 'Classical Vertical-LM (Tight Money)',
    shortLabel: 'Classical Steep',
    description: 'Steep liquidity-preference cam: fiscal deficits drain M2, spiking r and crowding out private investment, while +M expands Y directly.',
    I0: 33.0,
    bInv: 4.5,
    rFn: (m2) => Math.max(0.4, 4.0 + 1.15 * (30.0 - m2)),
  },
};

export const MONIAC_PRESETS = {
  equilibrium: {
    label: '1950 Equilibrium',
    regime: 'standard',
    taxRate: 0.25,
    G: 25.0,
    sRate: 0.20,
    mRate: 0.15,
    I0Offset: 0.0,
    floating: true,
    resetWater: 100.0,
  },
  fiscalBoom: {
    label: 'Keynesian Fiscal (+5G)',
    regime: 'standard',
    taxRate: 0.25,
    G: 30.0,
    sRate: 0.20,
    mRate: 0.15,
    I0Offset: 0.0,
    floating: true,
    resetWater: 100.0,
  },
  liquidityTrapMonetary: {
    label: 'Trap + Money (+12M fails)',
    regime: 'trap',
    taxRate: 0.25,
    G: 25.0,
    sRate: 0.20,
    mRate: 0.15,
    I0Offset: 0.0,
    floating: true,
    resetWater: 112.0,
  },
  liquidityTrapFiscal: {
    label: 'Trap + Fiscal (+5G works!)',
    regime: 'trap',
    taxRate: 0.25,
    G: 30.0,
    sRate: 0.20,
    mRate: 0.15,
    I0Offset: 0.0,
    floating: true,
    resetWater: 100.0,
  },
  classicalCrowdingOut: {
    label: 'Classical Crowding Out',
    regime: 'classical',
    taxRate: 0.25,
    G: 31.0,
    sRate: 0.20,
    mRate: 0.15,
    I0Offset: 0.0,
    floating: true,
    resetWater: 100.0,
  },
  sterlingCrisis: {
    label: 'Sterling Crisis (Fixed Peg)',
    regime: 'standard',
    taxRate: 0.22,
    G: 31.0,
    sRate: 0.18,
    mRate: 0.20,
    I0Offset: 2.0,
    floating: false,
    resetWater: 100.0,
  },
};

export class MoniacCabinet {
  constructor(opts = {}) {
    this.kv = opts.kv ?? 2.5; // Velocity of active balances: Y = kv * M1
    this.r0 = 4.0;
    this.X0 = 15.0;
    this.MgovTarget = 15.0;
    this.reset(opts);
  }

  reset(opts = {}) {
    this.regime = opts.regime ?? 'standard';
    this.taxRate = opts.taxRate ?? 0.25;
    this.G = opts.G ?? 25.0;
    this.sRate = opts.sRate ?? 0.20;
    this.mRate = opts.mRate ?? 0.15;
    this.I0Offset = opts.I0Offset ?? 0.0;
    this.floating = opts.floating ?? true;

    const totalM = opts.resetWater ?? 100.0;
    const extraM2 = totalM - 100.0;
    // Conserved tank stocks [M1, M2, Mgov, M3] in £100m units (£10B total UK 1950 scale)
    this.M1 = 40.0;
    this.M2 = Math.max(4.0, 30.0 + extraM2);
    this.Mgov = 15.0;
    this.M3 = 15.0;
    this.initialWater = this.M1 + this.M2 + this.Mgov + this.M3;
    this.cumulativeInjected = 0.0;
    this.t = 0.0;

    this.history = [];
    this.recordHistory();
  }

  /** Open-Market Operations tap: physically pours/drains water into/from M2 */
  injectMoney(deltaM) {
    const actual = Math.max(-(this.M2 - 2.0), deltaM);
    this.M2 += actual;
    this.cumulativeInjected += actual;
    return actual;
  }

  interestRate(m2 = this.M2) {
    const cam = CAM_REGIMES[this.regime] || CAM_REGIMES.standard;
    return cam.rFn(Math.max(0.1, m2));
  }

  exchangeRate(m3 = this.M3) {
    if (!this.floating) return 1.0;
    return Math.max(0.55, Math.min(1.55, 1.0 - 0.025 * (m3 - 15.0)));
  }

  evaluateFlows(state = [this.M1, this.M2, this.Mgov, this.M3]) {
    const [m1, m2, mgov, m3] = state;
    const cam = CAM_REGIMES[this.regime] || CAM_REGIMES.standard;
    const Y = this.kv * Math.max(0.0, m1);
    const r = cam.rFn(Math.max(0.1, m2));
    const e = this.exchangeRate(m3);

    const T = this.taxRate * Y;
    const Yd = Y - T;
    const S = Math.max(0.0, Math.min(Yd, this.sRate * Yd + 0.35 * (r - this.r0)));
    const Cdom = Math.max(0.0, Yd - S);
    const Mimp = Math.max(0.0, Math.min(Cdom, this.mRate * Y + 8.0 * (e - 1.0)));
    const C = Cdom - Mimp;

    const I = Math.max(0.0, (cam.I0 + this.I0Offset) - cam.bInv * r);
    const X = Math.max(0.0, this.X0 - 10.0 * (e - 1.0));
    const G = Math.max(0.0, this.G);
    const E = C + G + I + X;

    // Bond-financed Treasury: deficits draw funds from Surplus Balances (M2) while holding Mgov buffer steady
    const Bgov = (G - T) + 0.55 * (this.MgovTarget - mgov);

    // Exact stock-flow derivatives: sum(dm) === 0 identically!
    const dm1 = (G - T) + (I - S) + (X - Mimp); // === E - Y
    const dm2 = S - I - Bgov;
    const dmgov = T - G + Bgov;
    const dm3 = Mimp - X;

    const totalWater = m1 + m2 + mgov + m3;
    const expectedWater = this.initialWater + this.cumulativeInjected;

    return {
      Y, r, e, T, Yd, S, C, Mimp, I, X, G, E, Bgov,
      tradeBalance: X - Mimp,
      fiscalBalance: T - G,
      totalWater,
      waterDrift: totalWater - expectedWater,
      dm: [dm1, dm2, dmgov, dm3],
    };
  }

  step(dt = 0.02, substeps = 4) {
    const h = dt / substeps;
    let s = [this.M1, this.M2, this.Mgov, this.M3];
    for (let k = 0; k < substeps; k++) {
      const k1 = this.evaluateFlows(s).dm;
      const s2 = s.map((v, i) => v + 0.5 * h * k1[i]);
      const k2 = this.evaluateFlows(s2).dm;
      const s3 = s.map((v, i) => v + 0.5 * h * k2[i]);
      const k3 = this.evaluateFlows(s3).dm;
      const s4 = s.map((v, i) => v + h * k3[i]);
      const k4 = this.evaluateFlows(s4).dm;
      s = s.map((v, i) => v + (h / 6.0) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
    }
    [this.M1, this.M2, this.Mgov, this.M3] = s;
    this.t += dt;
    this.recordHistory();
    return this.evaluateFlows();
  }

  recordHistory() {
    const f = this.evaluateFlows();
    this.history.push({
      t: this.t,
      Y: f.Y,
      r: f.r,
      e: f.e,
      TB: f.tradeBalance,
      M1: this.M1,
      M2: this.M2,
      M3: this.M3,
    });
    if (this.history.length > 360) this.history.shift();
  }

  /** Analytical Keynesian open-economy multiplier (ignoring r crowding-out) */
  theoreticalMultiplier() {
    const leakage = this.taxRate + this.sRate * (1 - this.taxRate) + (this.floating ? 0.0 : this.mRate);
    return 1.0 / leakage;
  }
}

// ============================================================================
// 2. SUTRO PROPORTIONAL WEIR & TORRICELLI ABEL-INTEGRAL PHYSICS
// ============================================================================

export function sutroWidth(z, a = 0.05, b = 0.04) {
  if (z < 0) return 0;
  if (z <= a) return b;
  return b * (1.0 - (2.0 / Math.PI) * Math.atan(Math.sqrt((z - a) / a)));
}

/**
 * Exact closed-form Abel integral of the Sutro Proportional Weir for h >= a:
 *   I_sutro(h) = int_0^h W_sutro(z) * sqrt(h - z) dz = b * sqrt(a) * (h - a/3)
 * For 0 <= h < a (inside rectangular base): I(h) = (2/3) * b * h^(3/2).
 */
export function sutroDischargeExact(h, a = 0.05, b = 0.04, Cd = 0.62) {
  const pref = Cd * Math.sqrt(2.0 * GRAVITY);
  if (h <= 0) return 0;
  if (h < a) return pref * (2.0 / 3.0) * b * Math.pow(h, 1.5);
  return pref * b * Math.sqrt(a) * (h - a / 3.0);
}

/**
 * High-precision numerical Torricelli quadrature of Q(h) = Cd*sqrt(2g) * int_0^h W(z)*sqrt(h-z) dz
 * Uses smooth trigonometric change of variables on [a, h]: z = a + (h-a)*sin^2(theta)
 * so both the sqrt(z-a) cusp at z=a and sqrt(h-z) cusp at z=h vanish identically!
 */
export function sutroDischargeNumeric(h, a = 0.05, b = 0.04, Cd = 0.62, n = 800) {
  const pref = Cd * Math.sqrt(2.0 * GRAVITY);
  if (h <= 0) return 0;
  // Base interval [0, min(h, a)]: exact integral of b * sqrt(h - z) dz
  const zTop = Math.min(h, a);
  const baseInt = (2.0 / 3.0) * b * (Math.pow(h, 1.5) - Math.pow(Math.max(0, h - zTop), 1.5));
  if (h <= a) return pref * baseInt;

  // Upper interval [a, h]: let z = a + (h - a)*sin^2(theta), theta in [0, pi/2]
  // dz = 2*(h-a)*sin(theta)*cos(theta) dtheta
  // sqrt(h - z) = sqrt(h - a)*cos(theta)
  // sqrt((z - a)/a) = sqrt((h - a)/a)*sin(theta)
  // Integrand = W(z) * 2*(h-a)^(3/2) * sin(theta) * cos^2(theta) — C^infty smooth!
  const ha = h - a;
  const factor = 2.0 * Math.pow(ha, 1.5);
  const ratio = Math.sqrt(ha / a);
  const halfPi = 0.5 * Math.PI;
  const step = halfPi / n;
  let sum = 0.0;
  for (let i = 0; i <= n; i++) {
    const th = i * step;
    const s = Math.sin(th);
    const c = Math.cos(th);
    const w = b * (1.0 - (2.0 / Math.PI) * Math.atan(ratio * s));
    const val = w * factor * s * c * c;
    const wt = (i === 0 || i === n) ? 1 : (i % 2 === 1 ? 4 : 2);
    sum += wt * val;
  }
  const upperInt = sum * step / 3.0;
  return pref * (baseInt + upperInt);
}

/** Rectangular weir Q(h) = (2/3) * Cd * sqrt(2g) * b_rect * h^(3/2), scaled to match Sutro at hRef */
export function rectWeirDischarge(h, hRef = 0.5, a = 0.05, b = 0.04, Cd = 0.62) {
  if (h <= 0) return 0;
  const qRef = sutroDischargeExact(hRef, a, b, Cd);
  return qRef * Math.pow(h / hRef, 1.5);
}

/** Circular bottom orifice Q(h) = Cd * A * sqrt(2g*h), scaled to match Sutro at hRef */
export function orificeDischarge(h, hRef = 0.5, a = 0.05, b = 0.04, Cd = 0.62) {
  if (h <= 0) return 0;
  const qRef = sutroDischargeExact(hRef, a, b, Cd);
  return qRef * Math.sqrt(h / hRef);
}

/** Compute linearity R^2 and max relative deviation vs ideal linear fit on [a, hMax] */
export function evaluateWeirLinearity(plateType, a = 0.05, b = 0.04, hMax = 0.60, samples = 48) {
  const hs = [];
  const qs = [];
  for (let i = 0; i < samples; i++) {
    const h = a + (hMax - a) * (i / (samples - 1));
    hs.push(h);
    if (plateType === 'sutro') qs.push(sutroDischargeNumeric(h, a, b));
    else if (plateType === 'rect') qs.push(rectWeirDischarge(h, 0.5 * (a + hMax), a, b));
    else qs.push(orificeDischarge(h, 0.5 * (a + hMax), a, b));
  }
  // Fit Q_hat = m * h + c via OLS
  const meanH = hs.reduce((s, x) => s + x, 0) / samples;
  const meanQ = qs.reduce((s, x) => s + x, 0) / samples;
  let num = 0, den = 0;
  for (let i = 0; i < samples; i++) {
    num += (hs[i] - meanH) * (qs[i] - meanQ);
    den += (hs[i] - meanH) * (hs[i] - meanH);
  }
  const slope = num / den;
  const intercept = meanQ - slope * meanH;
  let ssRes = 0, ssTot = 0, maxRelErr = 0;
  for (let i = 0; i < samples; i++) {
    const qHat = slope * hs[i] + intercept;
    const err = qs[i] - qHat;
    ssRes += err * err;
    ssTot += (qs[i] - meanQ) * (qs[i] - meanQ);
    const rel = Math.abs(err) / Math.max(1e-9, qs[samples - 1]);
    if (rel > maxRelErr) maxRelErr = rel;
  }
  const r2 = 1.0 - ssRes / Math.max(1e-18, ssTot);
  return { r2, maxRelErrPct: maxRelErr * 100.0, slope, intercept, hs, qs };
}

// ============================================================================
// 3. PHILLIPS (1954) PID MACROECONOMIC STABILISATION ENGINE
// ============================================================================

export const PID_PRESETS = {
  uncontrolled: {
    label: 'Uncontrolled (0, 0, 0)',
    fp: 0.0, fi: 0.0, fd: 0.0, beta: 2.0, v: 0.25,
    note: 'No fiscal feedback: permanent -1 demand shock settles to -4.0 (= -1/l).',
  },
  proportional: {
    label: 'Proportional Only (fp=1.5)',
    fp: 1.5, fi: 0.0, fd: 0.0, beta: 2.0, v: 0.25,
    note: 'Cuts slump depth, but leaves permanent steady-state error -1/(l + fp) = -0.57.',
  },
  piDestabilized: {
    label: 'P + I Under Lag (Explodes!)',
    fp: 1.0, fi: 2.6, fd: 0.0, beta: 2.0, v: 0.25,
    note: 'Integral policy eliminates bias in theory, but under 6-month lag excites growing boom-bust cycles!',
  },
  phillipsPID: {
    label: 'Phillips PID (fp=1.5, fi=1.2, fd=0.7)',
    fp: 1.5, fi: 1.2, fd: 0.7, beta: 2.0, v: 0.25,
    note: 'Derivative braking anticipates dY/dt momentum, crushing overshoot and driving error to 0.000!',
  },
};

/**
 * Routh-Hurwitz stability criterion for Phillips (1954) 4th-order closed-loop polynomial:
 *   s^4 + a3 s^3 + a2 s^2 + a1 s + a0 = 0
 * Derived from:
 *   dY/dt = alpha * (-l*Y + Iacc + Gpol + u)
 *   dIacc/dt = kappa * (v*dY/dt - Iacc)
 *   dGpol/dt = beta * (-fp*Y - fi*Ierr - fd*dY/dt - Gpol)
 *   dIerr/dt = Y
 */
export function phillipsRouthHurwitz({ fp, fi, fd, beta = 2.0, alpha = 4.0, l = 0.25, v = 0.25, kappa = 1.0 }) {
  // Exact characteristic equation via Laplace transform:
  // (s + alpha*l) - alpha*kappa*v*s/(s+kappa) + alpha*beta*(fp + fi/s + fd*s)/(s+beta) = 0
  // Multiply by s*(s+kappa)*(s+beta):
  // s*(s+alpha*l)*(s+kappa)*(s+beta) - alpha*kappa*v*s^2*(s+beta) + alpha*beta*(fd*s^2 + fp*s + fi)*(s+kappa) = 0
  const a4 = 1.0;
  const a3 = alpha * l + kappa + beta - alpha * kappa * v + alpha * beta * fd;
  const a2 =
    alpha * l * (kappa + beta) + kappa * beta
    - alpha * kappa * v * beta
    + alpha * beta * (fd * kappa + fp);
  const a1 = alpha * l * kappa * beta + alpha * beta * (fp * kappa + fi);
  const a0 = alpha * beta * fi * kappa;

  // Routh determinants for 4th-order (or 3rd-order when fi === 0):
  let stable = false;
  let margin = 0;
  if (fi <= 1e-12) {
    // Reduces to 3rd order: s^3 + a3 s^2 + a2 s + a1 = 0 (since a0 = 0, integral pole decoupled)
    const d2 = a3 * a2 - a1;
    stable = a3 > 0 && a2 > 0 && a1 > 0 && d2 > 0;
    margin = Math.min(a3, a2, a1, d2);
  } else {
    const d2 = a3 * a2 - a4 * a1;
    const d3 = d2 * a1 - a3 * a3 * a0;
    stable = a3 > 0 && a2 > 0 && a1 > 0 && a0 > 0 && d2 > 0 && d3 > 0;
    margin = Math.min(a3, a2, a1, a0, d2, d3);
  }
  return { coeffs: [a4, a3, a2, a1, a0], stable, margin };
}

export function simulatePhillipsPID(params, T = 18.0, dt = 0.01) {
  const { fp = 1.5, fi = 1.2, fd = 0.7, beta = 2.0, alpha = 4.0, l = 0.25, v = 0.25, kappa = 1.0 } = params;
  const steps = Math.round(T / dt);
  let st = [0.0, 0.0, 0.0, 0.0]; // [Y, Iacc, Gpol, Ierr]

  const deriv = (s) => {
    const [y, iacc, gpol, ierr] = s;
    const E = (1.0 - l) * y + iacc + gpol - 1.0; // Permanent -1.0 demand shock at t=0
    const dy = alpha * (E - y);
    const diacc = kappa * (v * dy - iacc);
    const gstar = -fp * y - fi * ierr - fd * dy;
    const dgpol = beta * (gstar - gpol);
    return [dy, diacc, dgpol, y];
  };

  const series = [];
  let minY = 0.0, maxOver = 0.0, maxAbs = 0.0;
  const routh = phillipsRouthHurwitz(params);

  for (let k = 0; k <= steps; k++) {
    const t = k * dt;
    const d = deriv(st);
    if (k % 2 === 0) {
      series.push({ t, Y: st[0], dY: d[0], Gpol: st[2] });
    }
    if (st[0] < minY) minY = st[0];
    if (st[0] > maxOver) maxOver = st[0];
    if (Math.abs(st[0]) > maxAbs) maxAbs = Math.abs(st[0]);
    if (maxAbs > 500) break; // Exploded

    // RK4 step
    const k1 = d;
    const k2 = deriv(st.map((x, i) => x + 0.5 * dt * k1[i]));
    const k3 = deriv(st.map((x, i) => x + 0.5 * dt * k2[i]));
    const k4 = deriv(st.map((x, i) => x + dt * k3[i]));
    st = st.map((x, i) => x + (dt / 6.0) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
  }

  return {
    series,
    finalY: st[0],
    minY,
    overshoot: maxOver,
    exploded: maxAbs > 50 || !routh.stable,
    routh,
  };
}

// ============================================================================
// 4. MEADE'S COUPLED TWO-NATION MONIACS (UK <-> USA VIA RUBBER HOSES)
// ============================================================================

export const MEADE_PRESETS = {
  symmetric: {
    label: 'Symmetric Equilibrium',
    dG_uk: 0.0, dG_us: 0.0, tariff_uk: 0.0, tariff_us: 0.0, floating: true,
  },
  ukFiscalFloat: {
    label: 'UK Fiscal +6G (Floating)',
    dG_uk: 6.0, dG_us: 0.0, tariff_uk: 0.0, tariff_us: 0.0, floating: true,
  },
  ukFiscalFixed: {
    label: 'UK Fiscal +6G (Bretton Woods Peg)',
    dG_uk: 6.0, dG_us: 0.0, tariff_uk: 0.0, tariff_us: 0.0, floating: false,
  },
  unilateralTariff: {
    label: 'Beggar-Thy-Neighbor (UK 35% Tariff)',
    dG_uk: 0.0, dG_us: 0.0, tariff_uk: 0.35, tariff_us: 0.0, floating: false,
  },
  tariffWar: {
    label: 'Retaliatory Tariff War (35% / 35%)',
    dG_uk: 0.0, dG_us: 0.0, tariff_uk: 0.35, tariff_us: 0.35, floating: false,
  },
};

export class MeadeTwinMoniacs {
  constructor(opts = {}) {
    this.kv = 2.5;
    this.reset(opts);
  }

  reset(opts = {}) {
    this.dG_uk = opts.dG_uk ?? 0.0;
    this.dG_us = opts.dG_us ?? 0.0;
    this.tariff_uk = opts.tariff_uk ?? 0.0;
    this.tariff_us = opts.tariff_us ?? 0.0;
    this.floating = opts.floating ?? true;

    // 4 conserved water tanks [M1_uk, M2_uk, M1_us, M2_us] (sum === 140.0) + FX meter Mfx
    this.M1_uk = 40.0;
    this.M2_uk = 30.0;
    this.M1_us = 40.0;
    this.M2_us = 30.0;
    this.Mfx = 15.0; // Accumulated UK external sterling liabilities (higher -> weaker £)
    this.initialWater = this.M1_uk + this.M2_uk + this.M1_us + this.M2_us;
    this.t = 0.0;
    this.history = [];
    this.recordHistory();
  }

  rCam(m2) {
    return 1.2 + 12.5 * Math.exp(-Math.max(0.1, m2) / 20.0);
  }

  evaluate(s = [this.M1_uk, this.M2_uk, this.M1_us, this.M2_us, this.Mfx]) {
    const [m1a, m2a, m1b, m2b, mfx] = s;
    const Y_uk = this.kv * Math.max(0.0, m1a);
    const Y_us = this.kv * Math.max(0.0, m1b);
    const r_uk = this.rCam(m2a);
    const r_us = this.rCam(m2b);
    const e = this.floating ? Math.max(0.60, Math.min(1.50, 1.0 - 0.025 * (mfx - 15.0))) : 1.0;

    const T_uk = 0.25 * Y_uk;
    const T_us = 0.25 * Y_us;
    const G_uk = 25.0 + this.dG_uk;
    const G_us = 25.0 + this.dG_us;

    const S_uk = Math.max(0.0, 0.20 * (Y_uk - T_uk) + 0.35 * (r_uk - 4.0));
    const S_us = Math.max(0.0, 0.20 * (Y_us - T_us) + 0.35 * (r_us - 4.0));
    const I_uk = Math.max(0.0, 23.0 - 2.0 * r_uk);
    const I_us = Math.max(0.0, 23.0 - 2.0 * r_us);

    const mRateUk = Math.max(0.02, 0.16 * (1.0 - this.tariff_uk));
    const mRateUs = Math.max(0.02, 0.16 * (1.0 - this.tariff_us));
    const M_uk = Math.max(0.0, mRateUk * Y_uk + 10.0 * (e - 1.0)); // UK imports -> hose to USA
    const M_us = Math.max(0.0, mRateUs * Y_us - 10.0 * (e - 1.0)); // US imports -> hose to UK

    // Exact 2-nation water conservation: dm1a + dm2a + dm1b + dm2b === 0 identically!
    const dm1a = (G_uk - T_uk) + (I_uk - S_uk) + (M_us - M_uk);
    const dm2a = S_uk - I_uk - (G_uk - T_uk);
    const dm1b = (G_us - T_us) + (I_us - S_us) + (M_uk - M_us);
    const dm2b = S_us - I_us - (G_us - T_us);
    const dmfx = M_uk - M_us;

    const totalWater = m1a + m2a + m1b + m2b;
    return {
      Y_uk, Y_us, r_uk, r_us, e, M_uk, M_us,
      tradeVolume: M_uk + M_us,
      ukTradeBalance: M_us - M_uk,
      totalWater,
      waterDrift: totalWater - this.initialWater,
      ds: [dm1a, dm2a, dm1b, dm2b, dmfx],
    };
  }

  step(dt = 0.02, substeps = 4) {
    const h = dt / substeps;
    let s = [this.M1_uk, this.M2_uk, this.M1_us, this.M2_us, this.Mfx];
    for (let k = 0; k < substeps; k++) {
      const k1 = this.evaluate(s).ds;
      const k2 = this.evaluate(s.map((v, i) => v + 0.5 * h * k1[i])).ds;
      const k3 = this.evaluate(s.map((v, i) => v + 0.5 * h * k2[i])).ds;
      const k4 = this.evaluate(s.map((v, i) => v + h * k3[i])).ds;
      s = s.map((v, i) => v + (h / 6.0) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
    }
    [this.M1_uk, this.M2_uk, this.M1_us, this.M2_us, this.Mfx] = s;
    this.t += dt;
    this.recordHistory();
    return this.evaluate();
  }

  recordHistory() {
    const f = this.evaluate();
    this.history.push({ t: this.t, Y_uk: f.Y_uk, Y_us: f.Y_us, e: f.e, vol: f.tradeVolume });
    if (this.history.length > 320) this.history.shift();
  }
}
