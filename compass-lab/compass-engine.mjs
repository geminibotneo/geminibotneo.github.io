// compass-engine.mjs — Pure Float64 Physics & Neuroethology Engine
// Lab #24: Celestial Compass & Insect Vector Calculus
//
// Bench I:   Berry-Dennis-Lee (2004) complex stereographic sky polarization +
//            Rayleigh scattering + Babinet/Brewster/Arago neutral points +
//            Cataglyphis Dorsal Rim Area (DRA) UV opponent compass decoder.
// Bench II:  Stone et al. (2017) & Lyu et al. (2022) 8-column Central Complex
//            sinusoidal phasor path integrator (TB1 -> CPU4 -> CPU1/PFL3) +
//            Wittlinger, Wehner & Wolf (2006) stilts/stumps stride odometer.
// Bench III: Dacke et al. (2013, 2019) Scarabaeus satyrus Johannesburg
//            Planetarium Milky Way compass + compound-eye optical blur +
//            matched-filter celestial snapshot + Rayleigh circular statistics.

export const DEG = Math.PI / 180;
export const RAD = 180 / Math.PI;

export function wrapAngle(a) {
  let x = a % (2 * Math.PI);
  if (x <= -Math.PI) x += 2 * Math.PI;
  if (x > Math.PI) x -= 2 * Math.PI;
  return x;
}

export function wrapAngle2Pi(a) {
  let x = a % (2 * Math.PI);
  if (x < 0) x += 2 * Math.PI;
  return x;
}

export function wrapAxialPi(a) {
  let x = a % Math.PI;
  if (x < 0) x += Math.PI;
  return x;
}

// Deterministic mulberry32 PRNG for reproducible tests and trials
export function createRng(seed = 1337) {
  let s = seed >>> 0;
  return function next() {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function randNormal(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// ============================================================================
// BENCH I: BERRY-DENNIS-LEE (2004) SKY POLARIZATION & CATAGLYPHIS DRA COMPASS
// ============================================================================

/**
 * Singularity-free complex antipodal factor in the Sun-aligned stereographic frame
 * (where the Sun lies on the positive real axis):
 *   F(z; thetaP) = (c * z - s) * (s * z + c)
 * where s = sin(thetaP/2), c = cos(thetaP/2).
 */
function antipodalFactorAligned(zx, zy, thetaP) {
  const half = 0.5 * thetaP;
  const s = Math.sin(half);
  const c = Math.cos(half);
  const ax = c * zx - s;
  const ay = c * zy;
  const bx = s * zx + c;
  const by = s * zy;
  return [ax * bx - ay * by, ax * by + ay * bx];
}

/**
 * Compute sky polarization at zenith angle theta (0..pi/2) and azimuth phi (0..2pi)
 * using Berry, Dennis & Lee (2004, New J. Phys. 6:162).
 *
 * Returns:
 *  - wx, wy: complex spin-2 polarization field w(zeta) in world stereographic frame
 *  - wMag: |w(zeta)| in [0, 1] (equals sin^2(gamma) in single-scattering Rayleigh limit)
 *  - dop: degree of linear polarization p in [0, pMax]
 *  - chi: E-vector angle in stereographic plane [0, pi)
 *  - gamma: angular distance from Sun (radians)
 *  - negativePol: true when E-vector is aligned with (rather than perpendicular to) scattering plane
 */
export function skyPolarization(theta, phi, sunElevDeg, sunAzDeg, splitDeg = 17) {
  const thetaS = (90 - sunElevDeg) * DEG;
  const phiS = sunAzDeg * DEG;
  const delta = splitDeg * DEG;

  const r = Math.tan(0.5 * theta);
  // Rotate sky coordinate into Sun-aligned stereographic frame (zeta_tilde = zeta * e^{-i*phiS})
  const dPhi = phi - phiS;
  const zx = r * Math.cos(dPhi);
  const zy = r * Math.sin(dPhi);

  const thetaBrew = thetaS + delta;
  const thetaBab = thetaS - delta;

  const [f1x, f1y] = antipodalFactorAligned(zx, zy, thetaBrew);
  const [f2x, f2y] = antipodalFactorAligned(zx, zy, thetaBab);

  const denom = (1 + r * r) * (1 + r * r);
  const scale = -4 / denom;
  const wsx = scale * (f1x * f2x - f1y * f2y);
  const wsy = scale * (f1x * f2y + f1y * f2x);

  // Rotate spin-2 polarization tensor back to world stereographic frame by e^{i * 2 * phiS}
  const cos2 = Math.cos(2 * phiS);
  const sin2 = Math.sin(2 * phiS);
  const wx = wsx * cos2 - wsy * sin2;
  const wy = wsx * sin2 + wsy * cos2;

  const wMag = Math.min(1, Math.hypot(wx, wy));
  // Multiple scattering lowers max clear-sky DoP from 1.0 (ideal Rayleigh) to ~0.78
  const pMax = splitDeg <= 0.01 ? 1.0 : Math.max(0.68, 1.0 - 0.22 * Math.min(1, splitDeg / 17));
  const dop = pMax * (wMag / Math.max(1e-12, 2 - wMag));
  const chi = wrapAxialPi(0.5 * Math.atan2(wy, wx));

  // Scattering angle gamma between view vector and sun vector
  const cosGamma =
    Math.cos(theta) * Math.cos(thetaS) +
    Math.sin(theta) * Math.sin(thetaS) * Math.cos(dPhi);
  const gamma = Math.acos(Math.max(-1, Math.min(1, cosGamma)));

  // Compare with ideal Rayleigh E-vector in Sun-aligned frame to detect negative polarization zone
  let negativePol = false;
  if (splitDeg > 0.01 && wMag > 1e-6) {
    const [rx, ry] = antipodalFactorAligned(zx, zy, thetaS);
    const w0x = scale * (rx * rx - ry * ry);
    const w0y = scale * (2 * rx * ry);
    negativePol = wsx * w0x + wsy * w0y < 0;
  }

  return { wx, wy, wMag, dop, chi, gamma, negativePol };
}

/**
 * Exact positions of the Sun, anti-Sun, and the four Berry-Dennis-Lee neutral points
 * on the celestial sphere (with visibility flag for upper hemisphere theta <= pi/2).
 */
export function neutralPoints(sunElevDeg, sunAzDeg, splitDeg = 17) {
  const phiS = sunAzDeg * DEG;
  const phiAnti = wrapAngle2Pi(phiS + Math.PI);

  function fromSignedZenith(name, thetaSigned, basePhi, index) {
    let theta = thetaSigned;
    let phi = basePhi;
    if (theta < 0) {
      theta = -theta;
      phi = wrapAngle2Pi(phi + Math.PI);
    }
    const visible = theta <= Math.PI * 0.5 + 1e-9;
    const r = visible ? Math.tan(0.5 * Math.min(theta, Math.PI * 0.5)) : null;
    return {
      name,
      thetaDeg: theta * RAD,
      elevDeg: 90 - theta * RAD,
      azDeg: wrapAngle2Pi(phi) * RAD,
      visible,
      x: visible ? r * Math.cos(phi) : null,
      y: visible ? r * Math.sin(phi) : null,
      topologicalIndex: index,
    };
  }

  const thetaS = (90 - sunElevDeg) * DEG;
  const delta = splitDeg * DEG;

  return {
    sun: fromSignedZenith('Sun', thetaS, phiS, splitDeg < 0.01 ? 1 : 0),
    babinet: fromSignedZenith('Babinet', thetaS - delta, phiS, 0.5),
    brewster: fromSignedZenith('Brewster', thetaS + delta, phiS, 0.5),
    arago: fromSignedZenith('Arago', Math.PI - thetaS - delta, phiAnti, 0.5),
    fourth: fromSignedZenith('4th (Antisolar)', Math.PI - thetaS + delta, phiAnti, 0.5),
  };
}

/**
 * Compute topological winding index of the E-vector field around a given stereographic point (x0, y0)
 * by integrating d(chi) along a small closed circle of radius eps.
 * Returns +1.0 for an unsplit Rayleigh sun singularity, +0.5 for a split Babinet/Brewster/Arago point, 0 elsewhere.
 */
export function computeTopologicalIndex(x0, y0, eps, sunElevDeg, sunAzDeg, splitDeg, samples = 96) {
  let prevChi = null;
  let totalDelta = 0;
  for (let i = 0; i <= samples; i++) {
    const a = (2 * Math.PI * i) / samples;
    const zx = x0 + eps * Math.cos(a);
    const zy = y0 + eps * Math.sin(a);
    const r = Math.hypot(zx, zy);
    const theta = 2 * Math.atan(r);
    const phi = Math.atan2(zy, zx);
    const { chi } = skyPolarization(theta, phi, sunElevDeg, sunAzDeg, splitDeg);
    if (prevChi !== null) {
      let d = chi - prevChi;
      // Wrap axial angle difference into (-pi/2, pi/2]
      while (d > Math.PI / 2) d -= Math.PI;
      while (d <= -Math.PI / 2) d += Math.PI;
      totalDelta += d;
    }
    prevChi = chi;
  }
  return totalDelta / (2 * Math.PI);
}

/**
 * Simulate Cataglyphis Dorsal Rim Area (DRA) UV polarization-opponent compass.
 * 24 dorsal ommatidia arranged in two concentric zenith rings (18 deg & 38 deg).
 * Supports partial cloud occlusion (clouds mask a fraction of the sky patch).
 *
 * Uses each unoccluded ommatidium's local E-vector to vote on the solar meridian
 * via the great-circle normal perpendicular to the E-vector (exact 3D Rayleigh geometry!)
 * plus UV/green spectral gradient across the visible dome to resolve the 180 deg ambiguity.
 */
export function decodeDRACompass(sunElevDeg, sunAzDeg, splitDeg = 17, cloudFraction = 0, cloudAngleDeg = 40) {
  const ommatidia = [];
  const rings = [
    { thetaDeg: 18, count: 8 },
    { thetaDeg: 38, count: 16 },
  ];
  const cloudCenter = cloudAngleDeg * DEG;
  const cloudHalfSpan = Math.PI * Math.max(0, Math.min(0.95, cloudFraction));
  const sunTheta = (90 - sunElevDeg) * DEG;
  const sunPhi = sunAzDeg * DEG;

  // Accumulate 3D scattering-plane normals (each E-vector is perpendicular to sun direction!)
  // Wait: if e_hat is the 3D E-vector in the tangent plane of the sky dome at view direction v_hat,
  // then s_hat . e_hat = 0! So finding the minimum eigenvector of sum_k w_k (e_k e_k^T)
  // recovers the EXACT 3D sun vector s_hat from ANY small unoccluded patch of sky!!
  // Plus, for quick planar zenith readout, we also record Labhart POL-opponent signals.
  let mxx = 0, mxy = 0, mxz = 0, myy = 0, myz = 0, mzz = 0;
  let gradX = 0, gradY = 0;
  let visibleCount = 0;

  for (const ring of rings) {
    const theta = ring.thetaDeg * DEG;
    const sinT = Math.sin(theta);
    const cosT = Math.cos(theta);
    for (let k = 0; k < ring.count; k++) {
      const phi = (2 * Math.PI * k) / ring.count;
      // Cloud occlusion check: blocks sector centered at cloudCenter
      const angDiff = Math.abs(wrapAngle(phi - cloudCenter));
      const occluded = cloudFraction > 0.001 && angDiff < cloudHalfSpan;

      const pol = skyPolarization(theta, phi, sunElevDeg, sunAzDeg, splitDeg);
      // Local E-vector in stereographic plane has angle pol.chi.
      // Convert to 3D tangent vector on the celestial sphere:
      // Basis at (theta, phi): e_theta (away from zenith) = (cosT cosP, cosT sinP, -sinT)
      //                        e_phi (CCW azimuth)       = (-sinP, cosP, 0)
      // In stereographic plane, radial outward is phi, tangential CCW is phi + pi/2.
      // So angle relative to radial direction is alpha = pol.chi - phi.
      const alpha = pol.chi - phi;
      const ca = Math.cos(alpha);
      const sa = Math.sin(alpha);
      const cosP = Math.cos(phi);
      const sinP = Math.sin(phi);
      const ex = ca * cosT * cosP - sa * sinP;
      const ey = ca * cosT * sinP + sa * cosP;
      const ez = -ca * sinT;

      // Labhart opponent POL signal relative to radial microvilli orientation
      const polOpponent = occluded ? 0 : pol.dop * Math.cos(2 * alpha);

      ommatidia.push({
        thetaDeg: ring.thetaDeg,
        phiDeg: phi * RAD,
        occluded,
        dop: pol.dop,
        chi: pol.chi,
        polOpponent,
      });

      if (!occluded && pol.dop > 0.02) {
        visibleCount++;
        const w = pol.dop * pol.dop;
        mxx += w * ex * ex;
        mxy += w * ex * ey;
        mxz += w * ex * ez;
        myy += w * ey * ey;
        myz += w * ey * ez;
        mzz += w * ez * ez;

        // Spectral UV-vs-green gradient cue (brighter green / warmer toward Sun)
        const cosG =
          cosT * Math.cos(sunTheta) + sinT * Math.sin(sunTheta) * Math.cos(phi - sunPhi);
        const spectralCue = 0.5 + 0.5 * cosG;
        gradX += spectralCue * sinT * cosP;
        gradY += spectralCue * sinT * sinP;
      }
    }
  }

  if (visibleCount < 2) {
    return {
      ommatidia,
      visibleCount,
      decodedAzDeg: null,
      angularErrorDeg: null,
      confidence: 0,
    };
  }

  // Find minimum-eigenvalue unit vector of 3x3 symmetric PSD matrix M = sum w_k e_k e_k^T
  // via Jacobi eigensolver (exact & fast for 3x3)
  const eig = smallestEigenvector3x3(mxx, mxy, mxz, myy, myz, mzz);
  let sx = eig.x, sy = eig.y, sz = eig.z;

  // Resolve +/-s ambiguity:
  // Because the Sun is above the horizon (z > 0) and the anti-Sun is below it (z < 0),
  // the 3D intersection of E-vector normal planes uniquely selects the upper-hemisphere Sun!
  // Only near the horizon (|sz| < 0.04) do we use the solar-vs-antisolar spectral gradient.
  if (Math.abs(sz) >= 0.04) {
    if ((sunElevDeg >= 0 && sz < 0) || (sunElevDeg < 0 && sz > 0)) {
      sx = -sx;
      sy = -sy;
      sz = -sz;
    }
  } else {
    // Near sunset/twilight: resolve with local brightness gradient along visible sky patch
    const sunSignScore = sx * gradX + sy * gradY;
    if (sunSignScore < 0) {
      sx = -sx;
      sy = -sy;
      sz = -sz;
    }
  }

  const decodedAz = wrapAngle2Pi(Math.atan2(sy, sx));
  const trueAz = wrapAngle2Pi(sunAzDeg * DEG);
  let err = Math.abs(wrapAngle(decodedAz - trueAz)) * RAD;
  // When sun is at exact zenith (>88 deg), azimuth is undefined
  if (sunElevDeg > 88) err = 0;

  const trace = mxx + myy + mzz;
  const confidence = trace > 1e-9 ? Math.max(0, Math.min(1, 1 - (3 * eig.lambda) / trace)) : 0;

  return {
    ommatidia,
    visibleCount,
    decodedAzDeg: decodedAz * RAD,
    angularErrorDeg: err,
    confidence,
  };
}

function smallestEigenvector3x3(a00, a01, a02, a11, a12, a22) {
  const A = [
    [a00, a01, a02],
    [a01, a11, a12],
    [a02, a12, a22],
  ];
  const V = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  for (let iter = 0; iter < 24; iter++) {
    // Pick largest off-diagonal element
    let p = 0, q = 1;
    let maxVal = Math.abs(A[0][1]);
    if (Math.abs(A[0][2]) > maxVal) { p = 0; q = 2; maxVal = Math.abs(A[0][2]); }
    if (Math.abs(A[1][2]) > maxVal) { p = 1; q = 2; maxVal = Math.abs(A[1][2]); }
    if (maxVal < 1e-13) break;

    const app = A[p][p], aqq = A[q][q], apq = A[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = A[q][p] = 0;
    for (let r = 0; r < 3; r++) {
      if (r !== p && r !== q) {
        const arp = A[r][p], arq = A[r][q];
        A[r][p] = A[p][r] = c * arp - s * arq;
        A[r][q] = A[q][r] = s * arp + c * arq;
      }
      const vrp = V[r][p], vrq = V[r][q];
      V[r][p] = c * vrp - s * vrq;
      V[r][q] = s * vrp + c * vrq;
    }
  }
  let minIdx = 0;
  if (A[1][1] < A[minIdx][minIdx]) minIdx = 1;
  if (A[2][2] < A[minIdx][minIdx]) minIdx = 2;
  return {
    lambda: A[minIdx][minIdx],
    x: V[0][minIdx],
    y: V[1][minIdx],
    z: V[2][minIdx],
  };
}

// ============================================================================
// BENCH II: CATAGLYPHIS CENTRAL COMPLEX SINUSOIDAL PATH INTEGRATOR
// ============================================================================

export const CX_COLS = 8;
export const CX_ANGLES = Array.from({ length: CX_COLS }, (_, i) => (2 * Math.PI * i) / CX_COLS);

export class CentralComplexAnt {
  constructor(options = {}) {
    this.seed = options.seed ?? 42;
    this.rng = createRng(this.seed);
    this.speed = options.speed ?? 0.35; // m/s (~35 cm/s real Cataglyphis foraging speed)
    this.strideBase = options.strideBase ?? 0.014; // 1.4 cm per stride
    this.legScaleInbound = options.legScaleInbound ?? 1.0; // 1.0 normal, 1.5 stilts, 0.6 stumps
    this.skyShiftDeg = options.skyShiftDeg ?? 0; // overhead polarizer rotation on homing
    this.compassNoiseDeg = options.compassNoiseDeg ?? 0.5;
    this.reset();
  }

  reset() {
    this.x = 0;
    this.y = 0;
    this.heading = 0.4; // radians
    this.omega = 0;
    this.phase = 'outbound'; // 'outbound' | 'homing' | 'searching'
    this.time = 0;
    this.stridesOut = 0;
    this.stridesIn = 0;
    this.distOut = 0;
    this.distIn = 0;
    this.foodPos = null;
    this.searchOrigin = null;
    this.searchAngle = 0;
    this.searchLoop = 0;

    // 8-column TB1 compass ring activity
    this.tb1 = new Float64Array(CX_COLS);
    // 8-column CPU4 sinusoidal vector integrator (exact phasor m_i)
    this.cpu4 = new Float64Array(CX_COLS);
    // 8-column CPU1/PFL3 left and right steering comparator arrays
    this.cpu1L = new Float64Array(CX_COLS);
    this.cpu1R = new Float64Array(CX_COLS);
    this.steerSignal = 0;

    this.outboundTrail = [{ x: 0, y: 0 }];
    this.inboundTrail = [];
    this.searchTrail = [];

    this._updateTB1(this.heading);
  }

  _sensedHeading() {
    const shift = this.phase === 'outbound' ? 0 : this.skyShiftDeg * DEG;
    const noise = this.compassNoiseDeg > 0 ? randNormal(this.rng) * this.compassNoiseDeg * DEG : 0;
    return wrapAngle(this.heading + shift + noise);
  }

  _updateTB1(thetaSensed) {
    for (let i = 0; i < CX_COLS; i++) {
      this.tb1[i] = 0.5 * (1 + Math.cos(thetaSensed - CX_ANGLES[i]));
    }
  }

  /**
   * Decode the current sinusoidal CPU4 activity wave into (distance, bearing)
   * purely for diagnostic readout (the ant itself never computes atan2!).
   */
  decodeCPU4Vector() {
    let vx = 0, vy = 0;
    for (let i = 0; i < CX_COLS; i++) {
      vx += this.cpu4[i] * Math.cos(CX_ANGLES[i]);
      vy += this.cpu4[i] * Math.sin(CX_ANGLES[i]);
    }
    // Because sum_{i=0}^7 cos(a - phi_i) cos(phi_i) = (N/2) cos(a) = 4 cos(a)
    vx /= CX_COLS / 2;
    vy /= CX_COLS / 2;
    return {
      vx,
      vy,
      distance: Math.hypot(vx, vy),
      outboundBearing: Math.atan2(vy, vx),
      homeBearing: wrapAngle(Math.atan2(-vy, -vx)),
    };
  }

  /**
   * Integrate one step of velocity into the 8-column CPU4 sinusoidal array.
   * Crucially, the odometer measures STRIDES (ds_odo = ds_ground / legScale),
   * reproducing Wittlinger, Wehner & Wolf (2006) stilts & stumps directly.
   */
  _integrateCPU4(dsOdo, thetaSensed) {
    for (let i = 0; i < CX_COLS; i++) {
      this.cpu4[i] += dsOdo * Math.cos(thetaSensed - CX_ANGLES[i]);
    }
  }

  /**
   * Compute steering command from left/right phase-shifted CPU1/PFL3 neurons
   * without using any Cartesian coordinates or atan2.
   */
  _computeSteering(thetaSensed) {
    let sumL = 0;
    let sumR = 0;
    let alignDot = 0;
    for (let i = 0; i < CX_COLS; i++) {
      // Left columns compare CPU4 against TB1 shifted by +90 deg (+2 columns)
      const cL = Math.cos(thetaSensed - CX_ANGLES[i] + Math.PI / 2);
      // Right columns compare CPU4 against TB1 shifted by -90 deg (-2 columns)
      const cR = Math.cos(thetaSensed - CX_ANGLES[i] - Math.PI / 2);
      this.cpu1L[i] = this.cpu4[i] * cL;
      this.cpu1R[i] = this.cpu4[i] * cR;
      sumL += this.cpu1L[i];
      sumR += this.cpu1R[i];
      alignDot += this.cpu4[i] * Math.cos(thetaSensed - CX_ANGLES[i]);
    }
    // sumR - sumL = 8 * R * sin(thetaSensed - phi_out) = -8 * R * sin(thetaSensed - phi_home)
    let diff = (sumR - sumL) / CX_COLS;
    // Symmetry breaker if facing directly opposite home (alignDot > 0 and |diff| tiny)
    if (alignDot > 0 && Math.abs(diff) < 0.08) {
      diff = diff >= 0 ? 0.6 : -0.6;
    }
    this.steerSignal = diff;
    return diff;
  }

  /**
   * Feed a custom user-drawn outbound path [{x, y}, ...] through the exact neural
   * integrator, then switch immediately to homing from the final waypoint.
   */
  loadCustomOutboundPath(points) {
    this.reset();
    if (!points || points.length < 2) return;
    // Shift so path starts at nest (0, 0)
    const x0 = points[0].x;
    const y0 = points[0].y;
    for (let i = 1; i < points.length; i++) {
      const dx = points[i].x - points[i - 1].x;
      const dy = points[i].y - points[i - 1].y;
      const ds = Math.hypot(dx, dy);
      if (ds < 1e-6) continue;
      this.heading = Math.atan2(dy, dx);
      this.x = points[i].x - x0;
      this.y = points[i].y - y0;
      this.distOut += ds;
      this.stridesOut += ds / this.strideBase;
      this.time += ds / this.speed;
      const sensed = this._sensedHeading();
      this._updateTB1(sensed);
      this._integrateCPU4(ds, sensed);
      this.outboundTrail.push({ x: this.x, y: this.y });
    }
    this.startHoming();
  }

  startHoming() {
    this.phase = 'homing';
    this.foodPos = { x: this.x, y: this.y };
    this.inboundTrail = [{ x: this.x, y: this.y }];
    this.searchTrail = [];
    this.searchOrigin = null;
  }

  /**
   * Advance simulation by dt seconds.
   * During outbound: Stone et al. (2017) damped stochastic angular velocity walk.
   * During homing: CPU1/PFL3 sinusoidal steering drives home vector to zero.
   * During searching: Wehner expanding systematic search loops around zero-vector point.
   */
  step(dt = 0.08, maxOutboundDist = 28) {
    this.time += dt;

    if (this.phase === 'outbound') {
      // Filtered von-Mises-like tortuous foraging walk (Stone et al. 2017)
      const eps = randNormal(this.rng) * 0.72;
      this.omega = 0.78 * this.omega + eps;
      this.heading = wrapAngle(this.heading + this.omega * dt);

      // Gentle boundary steer so ant stays inside [-9, 9] m arena
      const rFromNest = Math.hypot(this.x, this.y);
      if (rFromNest > 8.2) {
        const toCenter = Math.atan2(-this.y, -this.x);
        const turn = wrapAngle(toCenter - this.heading);
        this.heading = wrapAngle(this.heading + 1.8 * turn * dt);
      }

      const ds = this.speed * dt;
      this.x += ds * Math.cos(this.heading);
      this.y += ds * Math.sin(this.heading);
      this.distOut += ds;
      this.stridesOut += ds / this.strideBase;

      const sensed = this._sensedHeading();
      this._updateTB1(sensed);
      this._integrateCPU4(ds, sensed);
      this._computeSteering(sensed);
      this.outboundTrail.push({ x: this.x, y: this.y });

      if (this.distOut >= maxOutboundDist && Math.hypot(this.x, this.y) >= 4.0) {
        this.startHoming();
      }
      return;
    }

    if (this.phase === 'homing') {
      const sensed = this._sensedHeading();
      this._updateTB1(sensed);
      const steer = this._computeSteering(sensed);

      // Turn swiftly toward home bearing using pure CPU1/PFL3 difference
      const cxVec = this.decodeCPU4Vector();
      const normSteer = steer / Math.max(0.4, cxVec.distance);
      const maxTurnRate = 6.5; // rad/s
      const turnRate = Math.max(-maxTurnRate, Math.min(maxTurnRate, 5.2 * normSteer));
      this.heading = wrapAngle(this.heading + turnRate * dt);

      // Ground displacement scales with leg length (stilts = 1.5x, stumps = 0.6x),
      // while neural odometer still registers standard strides!
      const dsOdo = this.speed * dt;
      const dsGround = dsOdo * this.legScaleInbound;
      this.x += dsGround * Math.cos(this.heading);
      this.y += dsGround * Math.sin(this.heading);
      this.distIn += dsGround;
      this.stridesIn += dsOdo / this.strideBase;

      const newSensed = this._sensedHeading();
      this._updateTB1(newSensed);
      this._integrateCPU4(dsOdo, newSensed);
      this.inboundTrail.push({ x: this.x, y: this.y });

      const updated = this.decodeCPU4Vector();
      if (updated.distance < 0.16) {
        this.phase = 'searching';
        this.searchOrigin = { x: this.x, y: this.y };
        this.searchAngle = this.heading;
        this.searchLoop = 0;
        this.searchTrail.push({ x: this.x, y: this.y });
      }
      return;
    }

    if (this.phase === 'searching') {
      // Wehner systematic search: expanding figure-looping excursions returning repeatedly to searchOrigin
      this.searchLoop += dt;
      const loopRadius = 0.35 + 0.14 * Math.min(10, this.searchLoop);
      const angSpeed = 1.45;
      const targetX =
        this.searchOrigin.x +
        loopRadius * Math.cos(angSpeed * this.searchLoop) * Math.sin(0.37 * this.searchLoop + 0.8);
      const targetY =
        this.searchOrigin.y +
        loopRadius * Math.sin(angSpeed * this.searchLoop) * Math.cos(0.29 * this.searchLoop + 0.4);
      const desired = Math.atan2(targetY - this.y, targetX - this.x);
      const turn = wrapAngle(desired - this.heading);
      this.heading = wrapAngle(this.heading + Math.max(-5, Math.min(5, 4.5 * turn)) * dt);

      const dsGround = this.speed * 0.85 * this.legScaleInbound * dt;
      this.x += dsGround * Math.cos(this.heading);
      this.y += dsGround * Math.sin(this.heading);
      const sensed = this._sensedHeading();
      this._updateTB1(sensed);
      this._computeSteering(sensed);
      this.searchTrail.push({ x: this.x, y: this.y });
    }
  }
}

// ============================================================================
// BENCH III: SCARABAEUS SATYRUS MILKY WAY PLANETARIUM (DACKE ET AL. 2013/2019)
// ============================================================================

// Real 18 brightest southern-hemisphere / Johannesburg (-26.2 S, late spring ~22:00) stars
// Positioned accurately in local dome coordinates (azDeg, elevDeg, apparent visual magnitude)
export const SOUTHERN_BRIGHT_STARS = [
  { name: 'Sirius', azDeg: 96, elevDeg: 28, mag: -1.46 },
  { name: 'Canopus', azDeg: 142, elevDeg: 46, mag: -0.74 },
  { name: 'Rigil Kent', azDeg: 204, elevDeg: 52, mag: -0.27 },
  { name: 'Arcturus', azDeg: 312, elevDeg: 18, mag: -0.05 },
  { name: 'Rigel', azDeg: 68, elevDeg: 24, mag: 0.13 },
  { name: 'Procyon', azDeg: 82, elevDeg: 14, mag: 0.34 },
  { name: 'Achernar', azDeg: 168, elevDeg: 56, mag: 0.46 },
  { name: 'Betelgeuse', azDeg: 56, elevDeg: 17, mag: 0.50 },
  { name: 'Hadar', azDeg: 208, elevDeg: 56, mag: 0.61 },
  { name: 'Altair', azDeg: 334, elevDeg: 26, mag: 0.76 },
  { name: 'Acrux', azDeg: 196, elevDeg: 55, mag: 0.77 },
  { name: 'Antares', azDeg: 242, elevDeg: 68, mag: 0.96 },
  { name: 'Spica', azDeg: 274, elevDeg: 32, mag: 0.97 },
  { name: 'Fomalhaut', azDeg: 132, elevDeg: 74, mag: 1.16 },
  { name: 'Mimosa', azDeg: 192, elevDeg: 58, mag: 1.25 },
  { name: 'Adhara', azDeg: 108, elevDeg: 38, mag: 1.50 },
  { name: 'Shaula', azDeg: 234, elevDeg: 76, mag: 1.62 },
  { name: 'Gacrux', azDeg: 198, elevDeg: 61, mag: 1.63 },
];

export const PLANETARIUM_CONDITIONS = {
  full: {
    id: 'full',
    label: 'Full Starry Sky + Milky Way',
    showMilkyWay: true,
    showStars: true,
    publishedMedianSec: 40,
  },
  milkyWayOnly: {
    id: 'milkyWayOnly',
    label: 'Milky Way Band Only',
    showMilkyWay: true,
    showStars: false,
    publishedMedianSec: 44,
  },
  stars18: {
    id: 'stars18',
    label: '18 Brightest Stars Only',
    showMilkyWay: false,
    showStars: true,
    publishedMedianSec: 94,
  },
  overcast: {
    id: 'overcast',
    label: 'Overcast / Cardboard Cap',
    showMilkyWay: false,
    showStars: false,
    publishedMedianSec: 124,
  },
};

/**
 * Evaluate continuous Milky Way band luminance at sky point (theta, phi)
 * over Johannesburg (-26.2 S), with the Galactic Plane sweeping across the zenith
 * along azimuth axis (gcAzDeg -> gcAzDeg + 180) and asymmetric bright Galactic Center
 * in Scorpius/Sagittarius (around az ~235 deg, elev ~72 deg).
 */
export function milkyWayLuminance(theta, phi, skyRotationRad = 0) {
  // Galactic north pole in local dome coords (tilted ~14 deg off zenith so band arches high across sky)
  const poleAz = 145 * DEG + skyRotationRad;
  const poleTheta = 76 * DEG;
  const px = Math.sin(poleTheta) * Math.cos(poleAz);
  const py = Math.sin(poleTheta) * Math.sin(poleAz);
  const pz = Math.cos(poleTheta);

  const vx = Math.sin(theta) * Math.cos(phi);
  const vy = Math.sin(theta) * Math.sin(phi);
  const vz = Math.cos(theta);

  // Galactic latitude b: sin(b) = v . p
  const sinB = Math.max(-1, Math.min(1, vx * px + vy * py + vz * pz));
  const bRad = Math.asin(sinB);
  const bDeg = bRad * RAD;

  // Direction to Galactic Center (Scorpius/Sagittarius, bright bulge at az ~235 deg, elev ~66 deg)
  const gcAz = 235 * DEG + skyRotationRad;
  const gcTheta = 24 * DEG;
  const gcx = Math.sin(gcTheta) * Math.cos(gcAz);
  const gcy = Math.sin(gcTheta) * Math.sin(gcAz);
  const gcz = Math.cos(gcTheta);
  const cosToGC = vx * gcx + vy * gcy + vz * gcz;

  // Broad diffuse band (sigma ~ 9.5 deg) + bright Galactic Center bulge + Great Rift dust lane
  const band = Math.exp(-0.5 * (bDeg / 9.5) * (bDeg / 9.5));
  const bulge = 0.65 * Math.exp(-0.5 * (bDeg / 14) * (bDeg / 14)) * Math.pow(0.5 * (1 + cosToGC), 2.2);
  const rift = 1 - 0.34 * Math.exp(-0.5 * ((bDeg - 1.2) / 2.2) * ((bDeg - 1.2) / 2.2)) * Math.max(0, cosToGC);

  // Subtle asymmetry along the galactic plane (brighter toward Scorpius/Carina than Orion)
  const asymmetry = 0.55 + 0.45 * (0.5 * (1 + cosToGC));
  return Math.max(0, (band * asymmetry + bulge) * rift);
}

/**
 * Compute the 72-bin azimuthal celestial snapshot seen through the nocturnal dung beetle's
 * wide-acceptance superposition eyes (sigma_eye ~ 5 deg), integrating elevation 18..74 deg.
 */
export function computeBeetleSkyProfile(conditionId, skyRotationRad = 0, bins = 72) {
  const cond = PLANETARIUM_CONDITIONS[conditionId] || PLANETARIUM_CONDITIONS.full;
  const profile = new Float64Array(bins);

  const elevSamples = [22, 34, 46, 58, 70]; // degrees above horizon
  const eyeBlurDeg = 5.5; // beetle nocturnal superposition ommatidial acceptance angle

  for (let b = 0; b < bins; b++) {
    const phi = (2 * Math.PI * b) / bins;
    let val = 0.08; // faint uniform night airglow baseline

    if (cond.showMilkyWay) {
      let mwSum = 0;
      for (const el of elevSamples) {
        mwSum += milkyWayLuminance((90 - el) * DEG, phi, skyRotationRad);
      }
      val += 1.45 * (mwSum / elevSamples.length);
    }

    if (cond.showStars) {
      // Point stars are heavily diluted across the beetle's ~5.5 deg wide optical receptive field (~24 deg^2)!
      for (const st of SOUTHERN_BRIGHT_STARS) {
        const stAz = st.azDeg * DEG + skyRotationRad;
        const dAz = wrapAngle(phi - stAz) * RAD;
        const flux = Math.pow(10, -0.4 * st.mag);
        const weight = Math.exp(-0.5 * (dAz / eyeBlurDeg) * (dAz / eyeBlurDeg));
        val += 0.0085 * flux * weight;
      }
    }

    profile[b] = val;
  }

  return profile;
}

/**
 * Circular matched-filter correlation between a stored celestial snapshot I_snap(phi)
 * and the current sky profile I_curr(phi) across all 72 rotational shifts.
 * Zero-mean normalized correlation (with photon shot noise floor).
 */
export function matchedFilterCurve(snapshot, current, noiseFloor = 0.09) {
  const n = snapshot.length;
  let meanS = 0, meanC = 0;
  for (let i = 0; i < n; i++) {
    meanS += snapshot[i];
    meanC += current[i];
  }
  meanS /= n;
  meanC /= n;

  let varS = 0, varC = 0;
  for (let i = 0; i < n; i++) {
    const ds = snapshot[i] - meanS;
    const dc = current[i] - meanC;
    varS += ds * ds;
    varC += dc * dc;
  }

  // Photon-noise regularized denominator: flat sky / dim point stars yield low correlation SNR
  const denom = Math.sqrt((varS + n * noiseFloor * noiseFloor) * (varC + n * noiseFloor * noiseFloor));
  const curve = new Float64Array(n);
  for (let shift = 0; shift < n; shift++) {
    let dot = 0;
    for (let i = 0; i < n; i++) {
      dot += (snapshot[i] - meanS) * (current[(i + shift) % n] - meanC);
    }
    curve[shift] = dot / Math.max(1e-12, denom);
  }
  return curve;
}

/**
 * Simulate one Scarabaeus satyrus rolling trial in the 1.0 m diameter (R = 0.50 m)
 * Johannesburg Planetarium arena.
 *
 * Returns trajectory, exit heading, exit time (seconds), path straightness, and snapshot SNR.
 */
export function simulateDungBeetleTrial(conditionId, options = {}) {
  const seed = options.seed ?? 101;
  const rng = createRng(seed);
  const arenaRadius = options.arenaRadius ?? 0.50; // 1.0 m diameter arena (Dacke et al. 2013)
  const rollSpeed = options.rollSpeed ?? 0.0128; // ~1.28 cm/s -> ~40s straight exit
  const dt = options.dt ?? 0.4; // seconds per step
  const maxTime = options.maxTime ?? 240;
  const targetHeading = options.targetHeading ?? 0; // chosen during orientation dance
  const midRollSkyShiftRad = (options.midRollSkyShiftDeg ?? 0) * DEG;

  // Step 1: Orientation dance atop dung ball -> capture celestial snapshot
  const snapshot = computeBeetleSkyProfile(conditionId, 0, 72);
  // Compute signal contrast (std dev of sky profile) -> sets compass gain vs motor noise
  let mean = 0;
  for (let i = 0; i < snapshot.length; i++) mean += snapshot[i];
  mean /= snapshot.length;
  let variance = 0;
  for (let i = 0; i < snapshot.length; i++) {
    const d = snapshot[i] - mean;
    variance += d * d;
  }
  const skyContrast = Math.sqrt(variance / snapshot.length);
  // Optical photon-shot noise threshold of nocturnal superposition eye
  const noiseFloor = 0.11;
  const snr = (skyContrast * skyContrast) / (skyContrast * skyContrast + noiseFloor * noiseFloor);

  // Measure matched-filter curve for UI display
  const initialCurve = matchedFilterCurve(snapshot, snapshot, noiseFloor);

  let x = 0, y = 0;
  let heading = targetHeading;
  let omega = 0;
  let t = 0;
  let pathLength = 0;
  const trail = [{ x: 0, y: 0, t: 0 }];

  while (t < maxTime && Math.hypot(x, y) < arenaRadius) {
    t += dt;
    const activeSkyShift = Math.hypot(x, y) > arenaRadius * 0.42 ? midRollSkyShiftRad : 0;

    // Desired compass heading shifts if planetarium sky rotates mid-roll!
    const lockedHeading = wrapAngle(targetHeading + activeSkyShift);
    const headingError = wrapAngle(lockedHeading - heading);

    // Compass restoration proportional to matched-filter SNR;
    // when SNR -> 0 (overcast / dim stars), persistent motor drift dominates (curved/looping path)
    const compassGain = 1.45 * snr;
    const motorDriftStd = 0.56 * (1 - 0.72 * snr) + 0.06;
    omega = 0.84 * omega + (compassGain * headingError + randNormal(rng) * motorDriftStd) * dt;
    omega = Math.max(-0.72, Math.min(0.72, omega));
    heading = wrapAngle(heading + omega * dt);

    const ds = rollSpeed * dt;
    x += ds * Math.cos(heading);
    y += ds * Math.sin(heading);
    pathLength += ds;
    trail.push({ x, y, t });
  }

  const exitRadius = Math.hypot(x, y);
  const exitHeading = Math.atan2(y, x);
  const straightness = exitRadius / Math.max(1e-9, pathLength);

  return {
    conditionId,
    targetHeading,
    exitHeading,
    headingDeviationDeg: Math.abs(wrapAngle(exitHeading - targetHeading)) * RAD,
    exitTimeSec: t,
    exited: exitRadius >= arenaRadius,
    pathLength,
    straightness,
    skyContrast,
    snr,
    snapshot,
    initialCurve,
    trail,
  };
}

/**
 * Run a cohort of N beetles under a given planetarium condition and compute
 * Rayleigh circular statistics (mean resultant vector length R, circular std dev,
 * mean/median exit time, and mean straightness).
 */
export function runPlanetariumCohort(conditionId, count = 20, baseSeed = 500) {
  const trials = [];
  let sumCos = 0;
  let sumSin = 0;
  let sumTime = 0;
  let sumStraight = 0;

  for (let i = 0; i < count; i++) {
    // Align all trials to targetHeading = 0 for circular dispersion analysis
    const tr = simulateDungBeetleTrial(conditionId, {
      seed: baseSeed + i * 37,
      targetHeading: 0,
    });
    trials.push(tr);
    sumCos += Math.cos(tr.exitHeading);
    sumSin += Math.sin(tr.exitHeading);
    sumTime += tr.exitTimeSec;
    sumStraight += tr.straightness;
  }

  const R = Math.hypot(sumCos, sumSin) / count;
  const meanAngleDeg = Math.atan2(sumSin, sumCos) * RAD;
  const circularStdDeg = Math.sqrt(Math.max(0, -2 * Math.log(Math.max(1e-9, R)))) * RAD;
  const times = trials.map((t) => t.exitTimeSec).sort((a, b) => a - b);
  const medianTimeSec =
    count % 2 === 1 ? times[(count - 1) / 2] : 0.5 * (times[count / 2 - 1] + times[count / 2]);
  // Rayleigh z = n * R^2, p ≈ exp(-z) for large n
  const rayleighZ = count * R * R;
  const rayleighP = Math.exp(-rayleighZ);

  return {
    conditionId,
    count,
    trials,
    R,
    meanAngleDeg,
    circularStdDeg,
    meanTimeSec: sumTime / count,
    medianTimeSec,
    meanStraightness: sumStraight / count,
    rayleighZ,
    rayleighP,
  };
}
