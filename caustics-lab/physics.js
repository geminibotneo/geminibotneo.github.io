// Caustics Optical Bench — Exact 2D Float64 Raytracing & Spectral Optics Engine
// Supports:
//  - Circular / Arc Mirrors (coffee cup nephroid, cardioid rim lamp)
//  - Elliptical Mirrors (whispering gallery & cusp catastrophes)
//  - Dielectric Circles / Water Droplets (Snell + Fresnel + TIR -> 42° & 51° rainbows)
//  - Biconvex Spherical Lenses (real spherical aberration caustics)
//  - Polygonal Glass Prisms (Cauchy dispersion & total internal reflection)
//  - Animated Wavy Water Surface (diacaustics + floor irradiance profile)

export const SPECTRUM_7 = [
  // Balanced spectral wavelengths (nm) whose sRGB weights sum to warm-neutral white.
  { nm: 650, r: 1.00, g: 0.10, b: 0.04, label: 'Red' },
  { nm: 605, r: 1.00, g: 0.45, b: 0.04, label: 'Orange' },
  { nm: 575, r: 0.92, g: 0.85, b: 0.08, label: 'Gold' },
  { nm: 535, r: 0.22, g: 0.96, b: 0.22, label: 'Green' },
  { nm: 495, r: 0.06, g: 0.82, b: 0.95, label: 'Cyan' },
  { nm: 465, r: 0.14, g: 0.36, b: 1.00, label: 'Blue' },
  { nm: 435, r: 0.50, g: 0.12, b: 1.00, label: 'Violet' },
];

// Normalize channel sums so equal overlap sums to crisp neutral white
(() => {
  let sr = 0, sg = 0, sb = 0;
  for (const s of SPECTRUM_7) { sr += s.r; sg += s.g; sb += s.b; }
  const maxS = Math.max(sr, sg, sb);
  for (const s of SPECTRUM_7) {
    s.nr = (s.r / sr) * maxS * 0.42;
    s.ng = (s.g / sg) * maxS * 0.41;
    s.nb = (s.b / sb) * maxS * 0.39;
    // Clamp individually to [0, 1] for crisp chromaticity without clipping
    const m = Math.max(s.nr, s.ng, s.nb, 1.0);
    s.nr /= m;
    s.ng /= m;
    s.nb /= m;
  }
})();

const EPS = 1e-6;

/**
 * Cauchy-style refractive index at wavelength nm (reference 550 nm).
 * @param {number} n0 Refractive index at 550 nm (e.g. 1.333 water, 1.52 glass)
 * @param {number} nm Wavelength in nanometers
 * @param {number} dispersionScale Multiplier (0 = no dispersion, 1 = physical-ish, 2.5 = dramatic)
 * @param {number} baseSpread Material-intrinsic dispersion coefficient (e.g. 0.015 water, 0.035 flint)
 */
export function cauchyIndex(n0, nm, dispersionScale = 1.0, baseSpread = 0.025) {
  const ratio = 550.0 / nm;
  // (550/nm)^2 - 1 is positive for blue/violet, negative for red
  return Math.max(1.01, n0 + baseSpread * dispersionScale * (ratio * ratio - 1.0));
}

/**
 * Unpolarized Fresnel reflectance for dielectric interface n1 -> n2.
 * Returns { R, T, tir, tx, ty } where (tx, ty) is transmitted unit vector (if !tir).
 * Normal (nx, ny) MUST point against the incoming ray (dot(d, n) < 0).
 */
export function fresnelSnell(dx, dy, nx, ny, n1, n2) {
  const cosI = -(dx * nx + dy * ny);
  const eta = n1 / n2;
  const sin2T = eta * eta * Math.max(0.0, 1.0 - cosI * cosI);
  if (sin2T >= 1.0 - 1e-12) {
    return { R: 1.0, T: 0.0, tir: true, tx: 0, ty: 0 };
  }
  const cosT = Math.sqrt(Math.max(0.0, 1.0 - sin2T));
  const rsNum = n1 * cosI - n2 * cosT;
  const rsDen = n1 * cosI + n2 * cosT;
  const rpNum = n1 * cosT - n2 * cosI;
  const rpDen = n1 * cosT + n2 * cosI;
  const Rs = (rsNum / rsDen) ** 2;
  const Rp = (rpNum / rpDen) ** 2;
  const R = 0.5 * (Rs + Rp);
  const tx = eta * dx + (eta * cosI - cosT) * nx;
  const ty = eta * dy + (eta * cosI - cosT) * ny;
  const tLen = Math.hypot(tx, ty) || 1.0;
  return { R, T: 1.0 - R, tir: false, tx: tx / tLen, ty: ty / tLen };
}

export function reflect(dx, dy, nx, ny) {
  const dot = dx * nx + dy * ny;
  const rx = dx - 2 * dot * nx;
  const ry = dy - 2 * dot * ny;
  const len = Math.hypot(rx, ry) || 1.0;
  return { rx: rx / len, ry: ry / len };
}

// --- Ray-Primitive Intersections ---

function intersectCircle(ox, oy, dx, dy, cx, cy, r, arcStart = null, arcEnd = null) {
  const fx = ox - cx;
  const fy = oy - cy;
  const b = fx * dx + fy * dy;
  const c = fx * fx + fy * fy - r * r;
  const disc = b * b - c;
  if (disc < 0) return null;
  const sqrtD = Math.sqrt(disc);
  const roots = [-b - sqrtD, -b + sqrtD];
  for (const t of roots) {
    if (t > EPS) {
      const px = ox + t * dx;
      const py = oy + t * dy;
      if (arcStart !== null && arcEnd !== null) {
        let ang = Math.atan2(py - cy, px - cx);
        if (!angleInArc(ang, arcStart, arcEnd)) continue;
      }
      const nx = (px - cx) / r;
      const ny = (py - cy) / r;
      return { t, px, py, nx, ny };
    }
  }
  return null;
}

function angleInArc(a, start, end) {
  const TAU = Math.PI * 2;
  const norm = (x) => ((x % TAU) + TAU) % TAU;
  const na = norm(a - start);
  const span = norm(end - start);
  return na <= span + 1e-9;
}

function intersectEllipse(ox, oy, dx, dy, cx, cy, rx, ry, rot = 0) {
  // Transform ray into ellipse local frame
  const cosR = Math.cos(-rot);
  const sinR = Math.sin(-rot);
  const lx = (ox - cx) * cosR - (oy - cy) * sinR;
  const ly = (ox - cx) * sinR + (oy - cy) * cosR;
  const ldx = dx * cosR - dy * sinR;
  const ldy = dx * sinR + dy * cosR;

  const invRx2 = 1 / (rx * rx);
  const invRy2 = 1 / (ry * ry);
  const A = ldx * ldx * invRx2 + ldy * ldy * invRy2;
  const B = 2 * (lx * ldx * invRx2 + ly * ldy * invRy2);
  const C = lx * lx * invRx2 + ly * ly * invRy2 - 1;
  const disc = B * B - 4 * A * C;
  if (disc < 0) return null;
  const sqrtD = Math.sqrt(disc);
  const roots = [(-B - sqrtD) / (2 * A), (-B + sqrtD) / (2 * A)];
  for (const t of roots) {
    if (t > EPS) {
      const pxL = lx + t * ldx;
      const pyL = ly + t * ldy;
      // Outward normal in local frame
      let nxL = pxL * invRx2;
      let nyL = pyL * invRy2;
      const nLen = Math.hypot(nxL, nyL) || 1;
      nxL /= nLen;
      nyL /= nLen;
      // Rotate normal back to world frame
      const cF = Math.cos(rot);
      const sF = Math.sin(rot);
      const nx = nxL * cF - nyL * sF;
      const ny = nxL * sF + nyL * cF;
      return { t, px: ox + t * dx, py: oy + t * dy, nx, ny };
    }
  }
  return null;
}

function intersectSegment(ox, oy, dx, dy, x1, y1, x2, y2) {
  const vx = x2 - x1;
  const vy = y2 - y1;
  const denom = dx * vy - dy * vx;
  if (Math.abs(denom) < 1e-12) return null;
  const wx = x1 - ox;
  const wy = y1 - oy;
  const t = (wx * vy - wy * vx) / denom;
  const u = (wx * dy - wy * dx) / denom;
  if (t > EPS && u >= -1e-9 && u <= 1 + 1e-9) {
    const len = Math.hypot(vx, vy) || 1;
    // Right-hand outward normal for CCW polygon edge (x1,y1)->(x2,y2)
    // In screen coords (y down), if vertices are clockwise visually, adjust dynamically via dot check when needed.
    const nx = vy / len;
    const ny = -vx / len;
    return { t, px: ox + t * dx, py: oy + t * dy, nx, ny };
  }
  return null;
}

/**
 * Computes vertices of a regular equilateral prism or arbitrary rotated polygon.
 */
export function getPrismVertices(el) {
  const R = el.radius;
  const rot = el.rotation || 0;
  const verts = [];
  for (let i = 0; i < 3; i++) {
    const a = rot - Math.PI / 2 + (i * 2 * Math.PI) / 3;
    verts.push({ x: el.x + R * Math.cos(a), y: el.y + R * Math.sin(a) });
  }
  return verts;
}

/**
 * Computes the two spherical arcs defining a symmetric biconvex lens.
 * Center (x, y), halfHeight h, radius of curvature R (R > h), rotation rot.
 */
export function getLensGeometry(el) {
  const h = el.halfHeight;
  const R = Math.max(h + 4, el.curvature);
  const dxCenter = Math.sqrt(R * R - h * h); // offset of circle centers from lens center
  const halfAngle = Math.asin(h / R);
  const rot = el.rotation || 0;
  const cosR = Math.cos(rot);
  const sinR = Math.sin(rot);
  // Circle 1 is shifted along +axis, its left arc faces -axis (center + (dxCenter, 0), arc centered at PI)
  // Circle 2 is shifted along -axis, its right arc faces +axis (center - (dxCenter, 0), arc centered at 0)
  const c1 = { x: el.x + dxCenter * cosR, y: el.y + dxCenter * sinR };
  const c2 = { x: el.x - dxCenter * cosR, y: el.y - dxCenter * sinR };
  return {
    R, h, dxCenter, halfAngle, rot,
    c1, arc1Start: rot + Math.PI - halfAngle, arc1End: rot + Math.PI + halfAngle,
    c2, arc2Start: rot - halfAngle, arc2End: rot + halfAngle,
  };
}

/**
 * Water heightfield y(x, t) and exact slope dy/dx.
 */
export function waterSurface(x, el, time) {
  const amp = el.amplitude;
  const y0 = el.y;
  const k1 = el.k1 || 0.022;
  const k2 = el.k2 || 0.037;
  const k3 = el.k3 || 0.059;
  const ph1 = k1 * x - time * 1.45;
  const ph2 = k2 * x + time * 1.05 + 1.1;
  const ph3 = k3 * x - time * 2.15 + 2.4;
  const y = y0 + amp * (0.58 * Math.sin(ph1) + 0.30 * Math.sin(ph2) + 0.14 * Math.sin(ph3));
  const dydx = amp * (0.58 * k1 * Math.cos(ph1) + 0.30 * k2 * Math.cos(ph2) + 0.14 * k3 * Math.cos(ph3));
  return { y, dydx };
}

/**
 * Intersect ray (ox, oy, dx, dy) with wavy water surface y(x, t).
 * Uses coarse bracketing + Newton/bisection refinement for exact hits.
 */
function intersectWater(ox, oy, dx, dy, el, time, width) {
  // Only handle rays approaching from above or below smoothly
  const minX = 0;
  const maxX = width;
  const yBoundMin = el.y - el.amplitude * 1.3 - 2;
  const yBoundMax = el.y + el.amplitude * 1.3 + 2;

  // Quick vertical bounds for t
  let tStart = EPS;
  let tEnd = 2000;
  if (Math.abs(dy) > 1e-8) {
    const tA = (yBoundMin - oy) / dy;
    const tB = (yBoundMax - oy) / dy;
    tStart = Math.max(EPS, Math.min(tA, tB) - 2);
    tEnd = Math.max(tA, tB) + 2;
    if (tEnd <= EPS) return null;
  }

  const steps = 48;
  const dt = (tEnd - tStart) / steps;
  const evalF = (t) => {
    const x = ox + t * dx;
    const y = oy + t * dy;
    return y - waterSurface(x, el, time).y;
  };

  let prevT = tStart;
  let prevF = evalF(prevT);
  for (let i = 1; i <= steps; i++) {
    const curT = tStart + i * dt;
    const curF = evalF(curT);
    if (prevF * curF <= 0) {
      // Bisection refinement to 1e-9
      let lo = prevT, hi = curT, fLo = prevF;
      for (let k = 0; k < 28; k++) {
        const mid = 0.5 * (lo + hi);
        const fMid = evalF(mid);
        if (fLo * fMid <= 0) { hi = mid; } else { lo = mid; fLo = fMid; }
      }
      const t = 0.5 * (lo + hi);
      const px = ox + t * dx;
      const py = oy + t * dy;
      if (px < minX - 20 || px > maxX + 20) return null;
      const { dydx } = waterSurface(px, el, time);
      // Outward normal (pointing UP into air, i.e. negative y in screen coords)
      const len = Math.hypot(dydx, -1);
      return { t, px, py, nx: dydx / len, ny: -1 / len };
    }
    prevT = curT;
    prevF = curF;
  }
  return null;
}

/**
 * Find closest intersection of ray against all scene optical elements.
 */
function findClosestHit(ox, oy, dx, dy, elements, time, width) {
  let best = null;
  for (let idx = 0; idx < elements.length; idx++) {
    const el = elements[idx];
    let hit = null;
    if (el.type === 'circle-mirror' || el.type === 'droplet' || el.type === 'glass-circle') {
      hit = intersectCircle(ox, oy, dx, dy, el.x, el.y, el.radius, el.arcStart ?? null, el.arcEnd ?? null);
    } else if (el.type === 'ellipse-mirror') {
      hit = intersectEllipse(ox, oy, dx, dy, el.x, el.y, el.rx, el.ry, el.rotation || 0);
    } else if (el.type === 'flat-mirror') {
      const half = el.length * 0.5;
      const cosR = Math.cos(el.rotation || 0);
      const sinR = Math.sin(el.rotation || 0);
      hit = intersectSegment(
        ox, oy, dx, dy,
        el.x - half * cosR, el.y - half * sinR,
        el.x + half * cosR, el.y + half * sinR
      );
    } else if (el.type === 'prism') {
      const verts = getPrismVertices(el);
      // Check centroid to guarantee outward normal
      for (let e = 0; e < 3; e++) {
        const a = verts[e];
        const b = verts[(e + 1) % 3];
        const h = intersectSegment(ox, oy, dx, dy, a.x, a.y, b.x, b.y);
        if (h && (!hit || h.t < hit.t)) {
          // Ensure normal points away from prism center
          const mx = 0.5 * (a.x + b.x) - el.x;
          const my = 0.5 * (a.y + b.y) - el.y;
          if (h.nx * mx + h.ny * my < 0) { h.nx = -h.nx; h.ny = -h.ny; }
          hit = h;
        }
      }
    } else if (el.type === 'lens') {
      const g = getLensGeometry(el);
      const h1 = intersectCircle(ox, oy, dx, dy, g.c1.x, g.c1.y, g.R, g.arc1Start, g.arc1End);
      const h2 = intersectCircle(ox, oy, dx, dy, g.c2.x, g.c2.y, g.R, g.arc2Start, g.arc2End);
      if (h1 && (!h2 || h1.t < h2.t)) hit = h1;
      else if (h2) hit = h2;
    } else if (el.type === 'water-surface') {
      hit = intersectWater(ox, oy, dx, dy, el, time, width);
    } else if (el.type === 'floor') {
      if (Math.abs(dy) > 1e-8) {
        const t = (el.y - oy) / dy;
        if (t > EPS) {
          hit = { t, px: ox + t * dx, py: el.y, nx: 0, ny: -1 };
        }
      }
    }

    if (hit && (!best || hit.t < best.t)) {
      best = { ...hit, el, elIndex: idx };
    }
  }
  return best;
}

/**
 * Intersect ray with scene bounding box [0, width] x [0, height].
 */
function clipToBounds(ox, oy, dx, dy, width, height) {
  let tMax = 2500;
  if (dx > 1e-9) tMax = Math.min(tMax, (width - ox) / dx);
  else if (dx < -1e-9) tMax = Math.min(tMax, (0 - ox) / dx);
  if (dy > 1e-9) tMax = Math.min(tMax, (height - oy) / dy);
  else if (dy < -1e-9) tMax = Math.min(tMax, (0 - oy) / dy);
  tMax = Math.max(0, tMax);
  return { x: ox + tMax * dx, y: oy + tMax * dy, t: tMax };
}

/**
 * Trace a full scene for a set of spectral channels.
 * Returns:
 *  - segmentsBySpec: Array (per wavelength) of flat segment lists [x1, y1, x2, y2, weight, bounce, ...]
 *  - envelopeSegments: Array of outgoing rays from central wavelength for caustic envelope computation
 *  - floorBins: Optional irradiance histogram on pool floor (if a 'floor' element exists)
 *  - stats: { totalSegments, maxBouncesHit, floorPeakGain, rainbowAngles }
 */
export function traceScene(scene, opts = {}) {
  const {
    width = 960,
    height = 640,
    rayCount = 260,
    dispersion = 1.0,
    maxBounces = 4,
    time = 0,
    monochrome = false,
  } = opts;

  const spectra = monochrome
    ? [{ nm: 550, nr: 1.0, ng: 0.78, nb: 0.44 }]
    : SPECTRUM_7;

  const segmentsBySpec = spectra.map(() => []);
  const centralIdx = Math.floor(spectra.length / 2);

  // Track ordered rays per bounce/tag for exact discrete caustic envelope extraction
  // Key: `${bounce}:${branchTag}` -> array of { rayIdx, ox, oy, dx, dy, x2, y2 }
  const envelopeGroups = new Map();

  const floorEl = scene.elements.find((e) => e.type === 'floor');
  const floorBins = floorEl ? new Float64Array(160) : null;
  const floorBinW = width / 160;

  // Generate initial rays from scene light source
  const baseRays = generateLightRays(scene.light, rayCount);

  let totalSegments = 0;
  let maxBouncesHit = 0;
  const rainbowAngles = [];

  for (let sIdx = 0; sIdx < spectra.length; sIdx++) {
    const spec = spectra[sIdx];
    const segOut = segmentsBySpec[sIdx];
    const isCentral = sIdx === centralIdx;

    for (let rIdx = 0; rIdx < baseRays.length; rIdx++) {
      const initRay = baseRays[rIdx];
      // Iterative stack for Fresnel branching (e.g. droplet primary & secondary rainbow!)
      const stack = [{
        ox: initRay.ox,
        oy: initRay.oy,
        dx: initRay.dx,
        dy: initRay.dy,
        weight: 1.0,
        bounce: 0,
        tag: '0',
        insideWater: false,
      }];

      while (stack.length > 0) {
        const cur = stack.pop();
        if (cur.weight < 0.025 || cur.bounce > maxBounces) continue;

        const hit = findClosestHit(cur.ox, cur.oy, cur.dx, cur.dy, scene.elements, time, width);
        if (!hit) {
          const end = clipToBounds(cur.ox, cur.oy, cur.dx, cur.dy, width, height);
          segOut.push(cur.ox, cur.oy, end.x, end.y, cur.weight, cur.bounce);
          totalSegments++;

          if (isCentral && cur.bounce >= 1) {
            recordEnvelopeRay(envelopeGroups, `${cur.bounce}:${cur.tag}`, rIdx, cur.ox, cur.oy, cur.dx, cur.dy, end.x, end.y);
          }
          // Record exiting angle for raindrop rainbow diagnostics (1 internal bounce => tag '0T1R1T')
          if (scene.id === 'raindrop' && cur.tag === '0TRTE') {
            // Angle relative to backward incoming direction (-1, 0)
            const backDot = -(cur.dx * initRay.dx + cur.dy * initRay.dy);
            const deg = (Math.acos(Math.max(-1, Math.min(1, backDot))) * 180) / Math.PI;
            rainbowAngles.push({ nm: spec.nm, deg, impact: initRay.param });
          }
          continue;
        }

        // Record segment to hit point
        segOut.push(cur.ox, cur.oy, hit.px, hit.py, cur.weight, cur.bounce);
        totalSegments++;
        if (cur.bounce > maxBouncesHit) maxBouncesHit = cur.bounce;

        if (isCentral && cur.bounce >= 1) {
          recordEnvelopeRay(envelopeGroups, `${cur.bounce}:${cur.tag}`, rIdx, cur.ox, cur.oy, cur.dx, cur.dy, hit.px, hit.py);
        }

        const el = hit.el;
        if (el.type === 'floor') {
          if (floorBins) {
            const bin = Math.floor(hit.px / floorBinW);
            if (bin >= 0 && bin < floorBins.length) {
              floorBins[bin] += cur.weight / spectra.length;
            }
          }
          continue;
        }

        // Orient normal to face against incoming ray
        const dotDN = cur.dx * hit.nx + cur.dy * hit.ny;
        const entering = dotDN < 0;
        const nx = entering ? hit.nx : -hit.nx;
        const ny = entering ? hit.ny : -hit.ny;

        if (el.type === 'circle-mirror' || el.type === 'ellipse-mirror' || el.type === 'flat-mirror') {
          // Optional single-sided check for coffee cup rim if specified
          const { rx, ry } = reflect(cur.dx, cur.dy, nx, ny);
          const nextWeight = cur.weight * (el.reflectivity ?? 0.92);
          stack.push({
            ox: hit.px + rx * 1e-4,
            oy: hit.py + ry * 1e-4,
            dx: rx,
            dy: ry,
            weight: nextWeight,
            bounce: cur.bounce + 1,
            tag: cur.tag + 'M',
            insideWater: cur.insideWater,
          });
        } else if (el.type === 'droplet' || el.type === 'glass-circle' || el.type === 'prism' || el.type === 'lens' || el.type === 'water-surface') {
          const nMat = cauchyIndex(el.ior ?? 1.5, spec.nm, dispersion, el.dispersionSpread ?? 0.028);
          let n1, n2;
          if (el.type === 'water-surface') {
            n1 = entering ? 1.0 : nMat;
            n2 = entering ? nMat : 1.0;
          } else {
            n1 = entering ? 1.0 : nMat;
            n2 = entering ? nMat : 1.0;
          }

          const fr = fresnelSnell(cur.dx, cur.dy, nx, ny, n1, n2);
          const { rx, ry } = reflect(cur.dx, cur.dy, nx, ny);

          // For the water droplet rainbow mode, boost internal Fresnel reflection visibility
          // while keeping angles 100% physically exact, so primary (42°) & secondary (51°) rainbows shine!
          const isDroplet = el.type === 'droplet';
          if (fr.tir) {
            stack.push({
              ox: hit.px + rx * 1e-4,
              oy: hit.py + ry * 1e-4,
              dx: rx,
              dy: ry,
              weight: cur.weight * 0.96,
              bounce: cur.bounce + 1,
              tag: cur.tag + 'I',
              insideWater: !entering,
            });
          } else {
            // Transmitted ray
            const tBoost = isDroplet && !entering && cur.tag.includes('R') ? 1.35 : 1.0;
            const tWeight = Math.min(1.0, cur.weight * (isDroplet ? Math.max(fr.T, 0.35) : fr.T) * tBoost);
            const tTag = isDroplet && !entering ? cur.tag + 'TE' : cur.tag + 'T';
            if (tWeight > 0.03) {
              stack.push({
                ox: hit.px + fr.tx * 1e-4,
                oy: hit.py + fr.ty * 1e-4,
                dx: fr.tx,
                dy: fr.ty,
                weight: tWeight,
                bounce: cur.bounce + 1,
                tag: tTag,
                insideWater: entering,
              });
            }
            // Reflected ray (spawn for droplets on internal back wall, or when Fresnel R is noticeable)
            const shouldReflect = isDroplet
              ? (!entering && cur.bounce <= 3) || (entering && fr.R > 0.14)
              : (fr.R > 0.09 && cur.bounce < 3);
            if (shouldReflect) {
              // Inside a raindrop, real Fresnel R at the back wall is ~2-6%; we scale display intensity
              // slightly (preserving exact Snell geometry) so 1-bounce & 2-bounce rainbows are vivid.
              const rWeight = isDroplet && !entering
                ? cur.weight * Math.min(0.85, Math.max(0.42, fr.R * 6.0))
                : cur.weight * fr.R;
              if (rWeight > 0.03) {
                stack.push({
                  ox: hit.px + rx * 1e-4,
                  oy: hit.py + ry * 1e-4,
                  dx: rx,
                  dy: ry,
                  weight: rWeight,
                  bounce: cur.bounce + 1,
                  tag: cur.tag + 'R',
                  insideWater: !entering,
                });
              }
            }
          }
        }
      }
    }
  }

  // Extract discrete mathematical caustic envelope points from adjacent central rays
  const envelopePoints = extractEnvelopePoints(envelopeGroups, width, height);

  // Compute pool floor peak focus gain
  let floorPeakGain = 1.0;
  if (floorBins) {
    let sum = 0, count = 0, peak = 0;
    for (let i = 0; i < floorBins.length; i++) {
      if (floorBins[i] > 0) { sum += floorBins[i]; count++; }
      if (floorBins[i] > peak) peak = floorBins[i];
    }
    const avg = count > 0 ? sum / count : 1;
    floorPeakGain = avg > 0 ? peak / avg : 1.0;
  }

  return {
    spectra,
    segmentsBySpec,
    envelopePoints,
    floorBins,
    stats: {
      totalSegments,
      maxBouncesHit,
      floorPeakGain,
      rainbowAngles,
    },
  };
}

function recordEnvelopeRay(map, key, rayIdx, ox, oy, dx, dy, x2, y2) {
  let arr = map.get(key);
  if (!arr) { arr = []; map.set(key, arr); }
  arr.push({ rayIdx, ox, oy, dx, dy, x2, y2 });
}

/**
 * Intersect consecutive rays (rayIdx and rayIdx+1) within the same bounce family.
 * Their intersection point lies on the exact geometric caustic envelope!
 */
function extractEnvelopePoints(envelopeGroups, width, height) {
  const polylines = [];
  for (const [, rays] of envelopeGroups) {
    if (rays.length < 3) continue;
    rays.sort((a, b) => a.rayIdx - b.rayIdx);
    let currentLine = [];
    for (let i = 0; i < rays.length - 1; i++) {
      const a = rays[i];
      const b = rays[i + 1];
      if (b.rayIdx - a.rayIdx > 2) {
        if (currentLine.length >= 2) polylines.push(currentLine);
        currentLine = [];
        continue;
      }
      const det = a.dx * b.dy - a.dy * b.dx;
      if (Math.abs(det) < 1e-4) continue;
      const wx = b.ox - a.ox;
      const wy = b.oy - a.oy;
      const tA = (wx * b.dy - wy * b.dx) / det;
      const tB = (wx * a.dy - wy * a.dx) / det;
      const lenA = Math.hypot(a.x2 - a.ox, a.y2 - a.oy);
      const lenB = Math.hypot(b.x2 - b.ox, b.y2 - b.oy);
      if (tA > 2 && tB > 2 && tA < lenA + 2 && tB < lenB + 2) {
        const px = a.ox + tA * a.dx;
        const py = a.oy + tA * a.dy;
        if (px >= -20 && px <= width + 20 && py >= -20 && py <= height + 20) {
          if (currentLine.length > 0) {
            const prev = currentLine[currentLine.length - 1];
            if (Math.hypot(px - prev.x, py - prev.y) > 42) {
              if (currentLine.length >= 2) polylines.push(currentLine);
              currentLine = [];
            }
          }
          currentLine.push({ x: px, y: py });
        }
      }
    }
    if (currentLine.length >= 2) polylines.push(currentLine);
  }
  return polylines;
}

/**
 * Generates initial ray array from a point lamp or collimated parallel beam.
 */
export function generateLightRays(light, rayCount) {
  const rays = [];
  if (light.type === 'point') {
    const spread = light.spread ?? Math.PI * 2;
    const baseAngle = light.angle ?? 0;
    const fullCircle = Math.abs(spread - Math.PI * 2) < 1e-4;
    for (let i = 0; i < rayCount; i++) {
      const frac = fullCircle ? i / rayCount : (rayCount > 1 ? i / (rayCount - 1) - 0.5 : 0);
      const a = baseAngle + frac * spread;
      rays.push({
        ox: light.x,
        oy: light.y,
        dx: Math.cos(a),
        dy: Math.sin(a),
        param: frac,
      });
    }
  } else {
    // Parallel collimated beam centered at (x, y) pointing along angle, with width `beamWidth`
    const a = light.angle ?? 0;
    const dx = Math.cos(a);
    const dy = Math.sin(a);
    const px = -dy; // perpendicular
    const py = dx;
    const halfW = (light.beamWidth ?? 240) * 0.5;
    for (let i = 0; i < rayCount; i++) {
      const frac = rayCount > 1 ? (i / (rayCount - 1)) * 2 - 1 : 0; // [-1, 1]
      rays.push({
        ox: light.x + px * frac * halfW,
        oy: light.y + py * frac * halfW,
        dx,
        dy,
        param: frac,
      });
    }
  }
  return rays;
}

// --- Built-in Curated Optical Presets (coordinate space 960 x 620) ---

export function createPresets() {
  return {
    coffee: {
      id: 'coffee',
      name: 'Morning Coffee Cup',
      badge: 'Nephroid Caustic',
      subtitle: 'Parallel sunlight bouncing inside a glossy circular mug.',
      story: 'Every time sunlight hits the curved inside rim of a coffee mug, rays from near the edges cross sooner than rays near the middle. They pile up along a sharp, glowing double-lobed curve called a nephroid — literally "kidney-shaped"!',
      hint: 'Drag the sun handle on the left to swing the morning light, or toggle Envelope X-Ray to reveal the exact mathematical curve.',
      animated: false,
      defaultRays: 260,
      defaultDispersion: 0.35,
      defaultBounces: 3,
      defaultMonochrome: true,
      light: {
        type: 'beam',
        x: 115,
        y: 310,
        angle: 0.0,
        beamWidth: 424,
        draggable: true,
        rotateAround: { x: 520, y: 310 },
      },
      elements: [
        {
          type: 'circle-mirror',
          label: 'Ceramic Mug Rim',
          x: 520,
          y: 310,
          radius: 222,
          // Open slightly on the incoming side? Full glossy mug lets parallel rays enter from outside
          // Wait: rays start OUTSIDE and must enter the cup, so leave an open arc facing the beam?
          // Better: put the parallel beam emitter RIGHT INSIDE the left chord or leave left rim open!
          // Actually, a real mug is lit from above-left onto the FAR concave wall — leaving a 220° shiny concave arc on the right!
          arcStart: -Math.PI * 0.62,
          arcEnd: Math.PI * 0.62,
          reflectivity: 0.93,
          draggable: false,
        },
      ],
    },

    raindrop: {
      id: 'raindrop',
      name: 'Raindrop Rainbow (42°)',
      badge: 'Descartes Turning Angle',
      subtitle: 'Why every rainbow sits at exactly 42° — plus Alexander’s dark band.',
      story: 'Sunlight enters a spherical water droplet, reflects off the back wall, and exits toward your eyes. Because water bends violet slightly more than red, the outgoing rays jam up at a sharp maximum turning angle: 42.0° for red and 40.6° for violet — carving a bright rainbow edge and a darker band just outside it!',
      hint: 'Slide Dispersion to compare real water against crystal fire, or drag the droplet vertically to watch individual beam heights bend.',
      animated: false,
      defaultRays: 220,
      defaultDispersion: 1.35,
      defaultBounces: 4,
      defaultMonochrome: false,
      light: {
        type: 'beam',
        x: 75,
        y: 226,
        angle: 0.0,
        beamWidth: 164,
        draggable: true,
        dragMode: 'beam-y',
      },
      elements: [
        {
          type: 'droplet',
          label: 'Water Droplet (n = 1.333)',
          x: 590,
          y: 310,
          radius: 170,
          ior: 1.333,
          dispersionSpread: 0.032,
          draggable: true,
        },
      ],
    },

    pool: {
      id: 'pool',
      name: 'Sunlit Pool Floor',
      badge: 'Water Caustics',
      subtitle: 'Dancing bright filaments under gently rippling water.',
      story: 'Each gentle wave crest on a swimming pool acts like a moving convex lens, bending parallel sunbeams inward into blazing ribbons of light on the pool floor — while wave troughs spread rays apart into cool blue shadows.',
      hint: 'Drag the Sun to tilt the angle of daylight, adjust Wave Height, or pause the ripples to inspect the floor brightness meter below.',
      animated: true,
      defaultRays: 240,
      defaultDispersion: 0.85,
      defaultBounces: 2,
      defaultMonochrome: false,
      light: {
        type: 'beam',
        x: 480,
        y: 36,
        angle: Math.PI * 0.5,
        beamWidth: 880,
        draggable: true,
        dragMode: 'sun-arc',
      },
      elements: [
        {
          type: 'water-surface',
          label: 'Rippling Water Surface',
          y: 195,
          amplitude: 16,
          k1: 0.021,
          k2: 0.038,
          k3: 0.061,
          ior: 1.333,
          dispersionSpread: 0.026,
          draggable: false,
        },
        {
          type: 'floor',
          label: 'Pool Floor',
          y: 558,
          draggable: false,
        },
      ],
    },

    prism: {
      id: 'prism',
      name: 'Crystal Prism & Lens',
      badge: 'Optical Darkroom',
      subtitle: 'A hands-on glass bench with refraction, dispersion, and aberration.',
      story: 'Pass white light through a spherical glass lens and notice it doesn’t focus to one single point — outer rays bend steeper than inner ones, painting a glowing spearhead caustic! Then let a glass prism split the spectrum into pure rainbow fire.',
      hint: 'Drag the Lamp, Glass Lens, Crystal Prism, or Angled Mirror anywhere on the optical bench to build your own experiment.',
      animated: false,
      defaultRays: 210,
      defaultDispersion: 1.85,
      defaultBounces: 4,
      defaultMonochrome: false,
      light: {
        type: 'beam',
        x: 92,
        y: 310,
        angle: 0.0,
        beamWidth: 165,
        draggable: true,
        dragMode: 'free-aim',
      },
      elements: [
        {
          type: 'lens',
          label: 'Crown Glass Lens',
          x: 345,
          y: 310,
          halfHeight: 118,
          curvature: 168,
          rotation: 0,
          ior: 1.54,
          dispersionSpread: 0.038,
          draggable: true,
        },
        {
          type: 'prism',
          label: 'Flint Glass Prism',
          x: 615,
          y: 332,
          radius: 98,
          rotation: 0.06,
          ior: 1.66,
          dispersionSpread: 0.056,
          draggable: true,
        },
        {
          type: 'flat-mirror',
          label: 'Silver Mirror',
          x: 845,
          y: 445,
          length: 195,
          rotation: -0.72,
          reflectivity: 0.94,
          draggable: true,
        },
      ],
    },

    whispering: {
      id: 'whispering',
      name: 'Whispering Gallery',
      badge: 'Ellipse & Cusps',
      subtitle: 'From a razor-sharp twin focus to a blooming 4-cusp catastrophe.',
      story: 'An elliptical mirror has two magic focal points: place a lantern on one focus and every single ray bounces straight to the other! Drag the lantern off-focus and watch that single bright star unfold into a breathtaking diamond-like cusp caustic.',
      hint: 'Drag the glowing lantern smoothly around inside the ellipse — snap near either focus marker (+) to collapse the caustic back to a star!',
      animated: false,
      defaultRays: 260,
      defaultDispersion: 0.25,
      defaultBounces: 3,
      defaultMonochrome: true,
      light: {
        type: 'point',
        x: 320,
        y: 265,
        angle: 0,
        spread: Math.PI * 2,
        draggable: true,
        dragMode: 'inside-ellipse',
      },
      elements: [
        {
          type: 'ellipse-mirror',
          label: 'Silvered Elliptical Gallery',
          x: 480,
          y: 310,
          rx: 375,
          ry: 245,
          rotation: 0,
          reflectivity: 0.90,
          draggable: false,
        },
      ],
    },

    cardioid: {
      id: 'cardioid',
      name: 'Cardioid Lantern',
      badge: 'Heart Caustic',
      subtitle: 'A single lantern perched on the rim of a shiny circular ring.',
      story: 'Move a glowing point light right onto the inner edge of a circular mirror and the reflected rays carve a luminous heart — the classical Cardioid! Drag the lantern inward toward the center to watch the heart unfold into nested star caustics.',
      hint: 'Drag the lantern anywhere inside the circular mirror to morph smoothly from a heart-shaped Cardioid into concentric caustics.',
      animated: false,
      defaultRays: 280,
      defaultDispersion: 0.30,
      defaultBounces: 3,
      defaultMonochrome: true,
      light: {
        type: 'point',
        x: 246,
        y: 310,
        angle: 0,
        spread: Math.PI * 2,
        draggable: true,
        dragMode: 'inside-circle',
      },
      elements: [
        {
          type: 'circle-mirror',
          label: 'Circular Mirror Ring',
          x: 480,
          y: 310,
          radius: 242,
          reflectivity: 0.91,
          draggable: false,
        },
      ],
    },
  };
}
