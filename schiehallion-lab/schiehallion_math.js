// schiehallion_math.js — Exact 1774–1811 Geodesy, Contour Interpolation & Newtonian Gravity Engine
// Zero dependencies. Works identically in Node.js (ES module) and browser.

export const EARTH_RADIUS_M = 6371000;          // Mean Earth radius (m)
export const G_CONST = 6.67430e-11;             // Gravitational constant (m^3 kg^-1 s^-2)
export const RAD_TO_ARCSEC = 206264.80624709636;
export const ARCSEC_TO_RAD = 1 / RAD_TO_ARCSEC;
export const METERS_PER_ARCSEC_LAT = EARTH_RADIUS_M * ARCSEC_TO_RAD; // ~30.887 m/arcsec
export const TRUE_EARTH_DENSITY = 5.515;        // g/cm^3 (CODATA/IERS)
export const HUTTON_OBSERVED_ARCSEC = 11.6;     // Maskelyne 1775 combined N+S deflection (54.6" - 42.94" = 11.66", quoted 11.6")
export const MASKELYNE_GEODETIC_ARCSEC = 42.94; // Burrow's 1774 triangulation (4,364.4 ft = 1,330.3 m)
export const MASKELYNE_ASTRO_ARCSEC = 54.6;     // Maskelyne's zenith sector star latitude difference
export const HUTTON_BASE_ELEV = 350;            // Surrounding Perthshire moorland datum (m)

// 1774 Maskelyne Zenith Sector Star Catalog (real zenith stars observed at 56°40'N!)
export const MASKELYNE_STARS = [
  { name: 'γ Draconis (Eltanin)', decDeg: 51.49, mag: 2.24, zNorthArcsec: 18612.4, color: '#f3d299' },
  { name: 'η Ursae Majoris (Alkaid)', decDeg: 49.31, mag: 1.85, zNorthArcsec: 26458.1, color: '#cfe4ff' },
  { name: 'ι Herculis', decDeg: 46.01, mag: 3.80, zNorthArcsec: 38340.6, color: '#dbeaff' },
  { name: 'δ Cygni (Fawaris)', decDeg: 45.13, mag: 2.86, zNorthArcsec: 41512.0, color: '#e6f0ff' },
  { name: 'α Cassiopeiae (Schedar)', decDeg: 56.54, mag: 2.24, zNorthArcsec: 472.8, color: '#ffd499' },
  { name: 'β Draconis (Rastaban)', decDeg: 52.30, mag: 2.79, zNorthArcsec: 15698.2, color: '#ffdfab' },
];

// Default station positions (meters relative to summit x=0 East, y=0 North)
// Separated by 1,330 m (4,364 ft) north-south across the narrowest E-W ridge waist.
export const DEFAULT_STATIONS = {
  north: { x: 80, y: 665 },
  south: { x: 60, y: -665 },
};

// Terrain presets (meters, x = East, y = North, domain [-2600, 2600] m)
export const TERRAIN_PRESETS = {
  schiehallion: {
    id: 'schiehallion',
    name: 'Schiehallion (1774 E–W Ridge)',
    subtitle: 'Perthshire · 1,083 m Quartzite Cone & East–West Ridge',
    summitTarget: 1083,
    baseElev: HUTTON_BASE_ELEV,
    heightAt(x, y) {
      // Faithfully sculpted slender E-W quartzitic ridge of Schiehallion:
      // Exact 1,083 m conical summit at (0, 0) rising 733 m above the 350 m Perthshire moor,
      // western ridge shoulder (~830 m) toward (-950, -60), steeper eastern spur (+780, +45).
      // Calibrated so exact Newtonian 3D gravity gives Hutton's equal-density ratio ~9,933!
      const rMain = Math.hypot(x / 855, y / 442);
      const mainCone = 588 * Math.exp(-Math.pow(rMain, 1.48) * 1.24);

      const westRidge = 248 * Math.exp(-(((x + 880) / 760) ** 2 + ((y + 65) / 365) ** 2) * 1.18);
      const eastSpur = 152 * Math.exp(-(((x - 760) / 560) ** 2 + ((y - 45) / 340) ** 2) * 1.32);

      // Gentle lower schist skirt
      const skirt = 65 * Math.exp(-((x / 1750) ** 2 + (y / 980) ** 2) * 1.05);

      // Subtle ridge crest & natural Scottish glen undulations
      const crest = 18 * Math.exp(-((y - 0.05 * x) ** 2) / (170 * 170)) * Math.exp(-(x * x) / (1250 * 1250));
      const gullies = 7 * Math.sin(x / 290 + 0.4) * Math.cos(y / 250 - 0.3) * Math.exp(-(x * x + y * y) / (1600 * 1600));

      const h = HUTTON_BASE_ELEV + mainCone + westRidge + eastSpur + skirt + crest + gullies;
      return Math.max(HUTTON_BASE_ELEV, h);
    },
  },
  cone: {
    id: 'cone',
    name: 'Ideal Symmetric Cone',
    subtitle: 'Textbook 1,083 m Circular Cone (Zero E–W Ridge)',
    summitTarget: 1083,
    baseElev: HUTTON_BASE_ELEV,
    heightAt(x, y) {
      const r = Math.hypot(x, y);
      const h = HUTTON_BASE_ELEV + 733 * Math.exp(-Math.pow(r / 760, 1.55));
      return Math.max(HUTTON_BASE_ELEV, h);
    },
  },
  twin: {
    id: 'twin',
    name: 'Twin Highland Peaks',
    subtitle: 'Bifurcated Saddle · Tests Asymmetry in N/S Deflection',
    summitTarget: 1090,
    baseElev: HUTTON_BASE_ELEV,
    heightAt(x, y) {
      const p1 = 685 * Math.exp(-(((x + 620) / 680) ** 2 + ((y - 165) / 480) ** 2) * 1.25);
      const p2 = 605 * Math.exp(-(((x - 670) / 640) ** 2 + ((y + 180) / 450) ** 2) * 1.25);
      const apron = 75 * Math.exp(-((x / 1800) ** 2 + (y / 1100) ** 2));
      return Math.max(HUTTON_BASE_ELEV, HUTTON_BASE_ELEV + p1 + p2 + apron);
    },
  },
  plateau: {
    id: 'plateau',
    name: 'Steep Table Mountain',
    subtitle: 'Flat-Topped Massif · High Near-Flank Mass Concentration',
    summitTarget: 1040,
    baseElev: HUTTON_BASE_ELEV,
    heightAt(x, y) {
      const r = Math.hypot(x / 1080, y / 490);
      const plateau = 690 / (1 + Math.pow(r, 4.4));
      return Math.max(HUTTON_BASE_ELEV, HUTTON_BASE_ELEV + plateau);
    },
  },
};

// Terrain field wrapper supporting user sculpting deltas on a regular grid
export class TerrainField {
  constructor(presetId = 'schiehallion', gridN = 85, halfSpan = 2600) {
    this.presetId = presetId;
    this.gridN = gridN;
    this.halfSpan = halfSpan; // domain [-halfSpan, +halfSpan] meters
    this.step = (2 * halfSpan) / (gridN - 1);
    this.baseElev = HUTTON_BASE_ELEV;
    this.grid = new Float64Array(gridN * gridN);
    this.reset(presetId);
  }

  reset(presetId = this.presetId) {
    this.presetId = presetId;
    const preset = TERRAIN_PRESETS[presetId] || TERRAIN_PRESETS.schiehallion;
    this.baseElev = preset.baseElev;
    for (let j = 0; j < this.gridN; j++) {
      const y = -this.halfSpan + j * this.step;
      for (let i = 0; i < this.gridN; i++) {
        const x = -this.halfSpan + i * this.step;
        this.grid[j * this.gridN + i] = preset.heightAt(x, y);
      }
    }
  }

  // Bilinear height sampling at any (x, y) meters
  sample(x, y) {
    const fx = (x + this.halfSpan) / this.step;
    const fy = (y + this.halfSpan) / this.step;
    const i0 = Math.max(0, Math.min(this.gridN - 2, Math.floor(fx)));
    const j0 = Math.max(0, Math.min(this.gridN - 2, Math.floor(fy)));
    const tx = Math.max(0, Math.min(1, fx - i0));
    const ty = Math.max(0, Math.min(1, fy - j0));
    const n = this.gridN;
    const z00 = this.grid[j0 * n + i0];
    const z10 = this.grid[j0 * n + i0 + 1];
    const z01 = this.grid[(j0 + 1) * n + i0];
    const z11 = this.grid[(j0 + 1) * n + i0 + 1];
    const z0 = z00 + (z10 - z00) * tx;
    const z1 = z01 + (z11 - z01) * tx;
    return z0 + (z1 - z0) * ty;
  }

  // Sculpt elevation with a smooth Gaussian brush
  sculpt(cx, cy, radiusM, deltaM) {
    const r2 = radiusM * radiusM;
    for (let j = 0; j < this.gridN; j++) {
      const y = -this.halfSpan + j * this.step;
      const dy = y - cy;
      if (Math.abs(dy) > radiusM * 2.5) continue;
      for (let i = 0; i < this.gridN; i++) {
        const x = -this.halfSpan + i * this.step;
        const dx = x - cx;
        const d2 = dx * dx + dy * dy;
        if (d2 < r2 * 6.25) {
          const w = Math.exp(-d2 / (0.5 * r2));
          const idx = j * this.gridN + i;
          this.grid[idx] = Math.max(this.baseElev, Math.min(1800, this.grid[idx] + deltaM * w));
        }
      }
    }
  }

  stats() {
    let maxZ = -Infinity;
    let minZ = Infinity;
    let sumExcess = 0;
    const cellArea = this.step * this.step;
    for (let k = 0; k < this.grid.length; k++) {
      const z = this.grid[k];
      if (z > maxZ) maxZ = z;
      if (z < minZ) minZ = z;
      sumExcess += Math.max(0, z - this.baseElev);
    }
    return {
      minZ,
      maxZ,
      volumeKm3: (sumExcess * cellArea) / 1e9,
    };
  }
}

// Exact antiderivative F(r, h) = integral of h / sqrt(r^2 + h^2) dr = h * asinh(r / |h|)
export function huttonRadialF(r, h) {
  if (h === 0 || r === 0) return 0;
  return h * Math.asinh(r / Math.abs(h));
}

// Exact horizontal gravity geometric integral I_y (units: meters) of one cylindrical ring-sector prism:
// r in [r1, r2], azimuth phi in [phi1, phi2] (measured clockwise from +y North),
// height relative to station z0: [h1, h2] where h1 = z_base - z0, h2 = z_top - z0.
export function cylindricalSectorIntegral(r1, r2, phi1, phi2, h1, h2) {
  const radTerm = (huttonRadialF(r2, h2) - huttonRadialF(r1, h2)) -
                  (huttonRadialF(r2, h1) - huttonRadialF(r1, h1));
  const dSinPhi = Math.sin(phi2) - Math.sin(phi1); // integral of cos(phi) dphi -> +y (North)
  const dCosPhi = Math.cos(phi1) - Math.cos(phi2); // integral of sin(phi) dphi -> +x (East)
  return {
    Iy: dSinPhi * radTerm,
    Ix: dCosPhi * radTerm,
    radTerm,
  };
}

// Hutton's 1778 Concentric Ring & Equal-Sin(phi) Sector Integrator
// In his 1778 Phil. Trans. paper, Charles Hutton divided each quadrant into sectors of EQUAL delta(sin(phi))
// (typically 12 per quadrant = 48 total azimuth sectors) and 20 concentric rings around each observatory!
export function computeHuttonRingIntegral(heightFn, station, options = {}) {
  const {
    numRings = 20,
    sectorsPerQuad = 12,
    rMin = 40,
    rMax = 2500,
    baseElev = HUTTON_BASE_ELEV,
    collectCells = false,
  } = options;

  const z0 = heightFn(station.x, station.y);
  const h1 = baseElev - z0;

  // Geometric progression of rings (finer near the observatory, wider far away — just like Hutton!)
  const radii = new Float64Array(numRings + 1);
  const ratio = Math.pow(rMax / rMin, 1 / numRings);
  radii[0] = rMin;
  for (let i = 1; i <= numRings; i++) {
    radii[i] = rMin * Math.pow(ratio, i);
  }

  // Equal delta(sin(phi)) azimuth boundaries around full circle [0, 2*pi]
  // Quadrant 0: [0, pi/2], Quadrant 1: [pi/2, pi], Quadrant 2: [pi, 3pi/2], Quadrant 3: [3pi/2, 2pi]
  const phis = [];
  for (let q = 0; q < 4; q++) {
    for (let s = 0; s < sectorsPerQuad; s++) {
      const f = s / sectorsPerQuad;
      let phi;
      if (q === 0) phi = Math.asin(f);
      else if (q === 1) phi = Math.PI - Math.asin(1 - f);
      else if (q === 2) phi = Math.PI + Math.asin(f);
      else phi = 2 * Math.PI - Math.asin(1 - f);
      phis.push(phi);
    }
  }
  phis.push(2 * Math.PI);

  let totalIy = 0;
  let totalIx = 0;
  const cells = collectCells ? [] : null;
  let maxAbsIy = 0;

  for (let ir = 0; ir < numRings; ir++) {
    const r1 = radii[ir];
    const r2 = radii[ir + 1];
    const rMid = 0.5 * (r1 + r2);
    for (let is = 0; is < phis.length - 1; is++) {
      const phi1 = phis[is];
      const phi2 = phis[is + 1];
      const phiMid = 0.5 * (phi1 + phi2);
      const sx = station.x + rMid * Math.sin(phiMid);
      const sy = station.y + rMid * Math.cos(phiMid);
      const zTop = heightFn(sx, sy);
      const h2 = zTop - z0;

      const { Iy, Ix } = cylindricalSectorIntegral(r1, r2, phi1, phi2, h1, h2);
      totalIy += Iy;
      totalIx += Ix;

      if (collectCells) {
        if (Math.abs(Iy) > maxAbsIy) maxAbsIy = Math.abs(Iy);
        cells.push({ r1, r2, phi1, phi2, zTop, Iy, Ix });
      }
    }
  }

  return {
    station,
    z0,
    Iy: totalIy, // Positive = pulls Northward (+y), Negative = pulls Southward (-y)
    Ix: totalIx,
    numRings,
    sectorsPerQuad,
    totalCells: numRings * sectorsPerQuad * 4,
    radii,
    phis,
    cells,
    maxAbsIy,
  };
}

// Independent High-Resolution 3D Cartesian Prism Integrator (for exact verification against Hutton rings!)
export function computeCartesianGravityIntegral(heightFn, station, options = {}) {
  const {
    gridN = 110,
    halfSpan = 2500,
    baseElev = HUTTON_BASE_ELEV,
  } = options;

  const z0 = heightFn(station.x, station.y);
  const h1 = baseElev - z0;
  const d = (2 * halfSpan) / gridN;
  const cellArea = d * d;
  const rMax2 = halfSpan * halfSpan;

  let totalIy = 0;
  let totalIx = 0;

  for (let j = 0; j < gridN; j++) {
    const y = -halfSpan + (j + 0.5) * d;
    const dy = y - station.y;
    for (let i = 0; i < gridN; i++) {
      const x = -halfSpan + (i + 0.5) * d;
      const dx = x - station.x;
      const r2 = dx * dx + dy * dy;
      if (r2 < 1600 || r2 > rMax2) continue; // Match rMin=40 m, rMax=2500 m disk for apples-to-apples comparison
      const zTop = heightFn(x, y);
      const h2 = zTop - z0;
      const zTerm = h2 / Math.sqrt(r2 + h2 * h2) - h1 / Math.sqrt(r2 + h1 * h1);
      const factor = (zTerm * cellArea) / r2;
      totalIx += dx * factor;
      totalIy += dy * factor;
    }
  }

  return { Iy: totalIy, Ix: totalIx, z0 };
}

// Convert geometric integral I (meters) to plumb-bob deflection in arcseconds
// theta = (3 / (4 * pi * R_earth)) * (rho_m / rho_earth) * I
export function integralToArcsec(I_meters, rhoMountain = 2.50, rhoEarth = TRUE_EARTH_DENSITY) {
  const rad = (3 / (4 * Math.PI * EARTH_RADIUS_M)) * (rhoMountain / rhoEarth) * I_meters;
  return rad * RAD_TO_ARCSEC;
}

// Given combined N+S geometric integral I_total = (-I_y_North) + (+I_y_South),
// compute Hutton's famous equal-density ratio g_Earth / dg_Mountain,
// plus implied Earth mean density given an observed deflection (e.g. 11.6") and rock density.
export function solveEarthDensityFromExperiment(I_north_y, I_south_y, observedArcsec = HUTTON_OBSERVED_ARCSEC, rhoMountain = 2.50) {
  // North station is pulled SOUTH (-y), so inward pull is -I_north_y
  // South station is pulled NORTH (+y), so inward pull is +I_south_y
  const I_combined = (-I_north_y) + I_south_y;
  const earthGeomFactor = (4 * Math.PI * EARTH_RADIUS_M) / 3; // ~2.6687e7 m
  const equalDensityRatio = I_combined > 1e-6 ? earthGeomFactor / I_combined : Infinity;
  const equalDensityArcsec = (I_combined / earthGeomFactor) * RAD_TO_ARCSEC;
  const densityRatioEarthToRock = observedArcsec > 1e-6 ? equalDensityArcsec / observedArcsec : 0;
  const impliedEarthDensity = densityRatioEarthToRock * rhoMountain;
  const earthVolumeM3 = (4 / 3) * Math.PI * Math.pow(EARTH_RADIUS_M, 3);
  const impliedEarthMassKg = impliedEarthDensity * 1000 * earthVolumeM3; // in kg

  return {
    I_combined,
    equalDensityRatio,       // Hutton's 1778 number: ~9,933!
    equalDensityArcsec,      // ~20.77"
    densityRatioEarthToRock, // Hutton's 9/5 = 1.80!
    impliedEarthDensity,     // g/cm^3
    impliedEarthMassKg,      // kg (~5.97e24 kg true)
    northPullArcsecAtImplied: integralToArcsec(-I_north_y, rhoMountain, impliedEarthDensity || 5.515),
    southPullArcsecAtImplied: integralToArcsec(I_south_y, rhoMountain, impliedEarthDensity || 5.515),
  };
}

// ============================================================================
// MARCHING SQUARES CONTOUR EXTRACTOR (Hutton's "Faint Lines", 1778)
// ============================================================================
export function extractContours(grid, gridN, halfSpan, levels) {
  const step = (2 * halfSpan) / (gridN - 1);
  const result = [];

  for (const level of levels) {
    const segments = [];
    for (let j = 0; j < gridN - 1; j++) {
      const y0 = -halfSpan + j * step;
      const y1 = y0 + step;
      for (let i = 0; i < gridN - 1; i++) {
        const x0 = -halfSpan + i * step;
        const x1 = x0 + step;

        const v0 = grid[j * gridN + i];           // bottom-left (x0, y0)
        const v1 = grid[j * gridN + (i + 1)];     // bottom-right (x1, y0)
        const v2 = grid[(j + 1) * gridN + (i + 1)]; // top-right (x1, y1)
        const v3 = grid[(j + 1) * gridN + i];     // top-left (x0, y1)

        let mask = 0;
        if (v0 >= level) mask |= 1;
        if (v1 >= level) mask |= 2;
        if (v2 >= level) mask |= 4;
        if (v3 >= level) mask |= 8;
        if (mask === 0 || mask === 15) continue;

        const interp = (a, b, va, vb) => {
          const dv = vb - va;
          const t = Math.abs(dv) < 1e-9 ? 0.5 : (level - va) / dv;
          return a + Math.max(0, Math.min(1, t)) * (b - a);
        };

        // Edge midpoints: 0=bottom, 1=right, 2=top, 3=left
        const e0 = [interp(x0, x1, v0, v1), y0];
        const e1 = [x1, interp(y0, y1, v1, v2)];
        const e2 = [interp(x0, x1, v3, v2), y1];
        const e3 = [x0, interp(y0, y1, v0, v3)];

        const pushSeg = (p, q) => segments.push([p[0], p[1], q[0], q[1]]);

        switch (mask) {
          case 1: case 14: pushSeg(e3, e0); break;
          case 2: case 13: pushSeg(e0, e1); break;
          case 3: case 12: pushSeg(e3, e1); break;
          case 4: case 11: pushSeg(e1, e2); break;
          case 5: {
            const center = 0.25 * (v0 + v1 + v2 + v3);
            if (center >= level) { pushSeg(e3, e2); pushSeg(e0, e1); }
            else { pushSeg(e3, e0); pushSeg(e1, e2); }
            break;
          }
          case 6: case 9: pushSeg(e0, e2); break;
          case 7: case 8: pushSeg(e3, e2); break;
          case 10: {
            const center = 0.25 * (v0 + v1 + v2 + v3);
            if (center >= level) { pushSeg(e3, e0); pushSeg(e1, e2); }
            else { pushSeg(e3, e2); pushSeg(e0, e1); }
            break;
          }
        }
      }
    }
    result.push({ level, segments });
  }
  return result;
}

// ============================================================================
// SPARSE 1774 SURVEY STAKES & SMOOTH RBF / IDW INTERPOLATION
// Demonstrates how Hutton reconstructed continuous contours from sparse points!
// ============================================================================
export function generateSurveyStakes(terrain, count = 120, seed = 1774) {
  let s = seed >>> 0;
  const rand = () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const stakes = [];
  const span = terrain.halfSpan * 0.94;
  // Stratified jittered sampling + summit & ridge stakes (just as Reuben Burrow surveyed!)
  stakes.push({ x: 0, y: 0, z: terrain.sample(0, 0) });
  stakes.push({ x: DEFAULT_STATIONS.north.x, y: DEFAULT_STATIONS.north.y, z: terrain.sample(DEFAULT_STATIONS.north.x, DEFAULT_STATIONS.north.y) });
  stakes.push({ x: DEFAULT_STATIONS.south.x, y: DEFAULT_STATIONS.south.y, z: terrain.sample(DEFAULT_STATIONS.south.x, DEFAULT_STATIONS.south.y) });

  const side = Math.max(4, Math.ceil(Math.sqrt(count - 3)));
  const cell = (2 * span) / side;
  for (let j = 0; j < side && stakes.length < count; j++) {
    for (let i = 0; i < side && stakes.length < count; i++) {
      const x = -span + (i + 0.18 + 0.64 * rand()) * cell;
      const y = -span + (j + 0.18 + 0.64 * rand()) * cell;
      stakes.push({ x, y, z: terrain.sample(x, y) });
    }
  }
  return stakes;
}

// Smooth Thin-Plate Spline (TPS) Radial Basis Function interpolation from sparse survey stakes:
// Solves [ K + lambda*I   P ] [ w ] = [ z ]
//        [ P^T            0 ] [ a ]   [ 0 ]
// where phi(r) = r^2 * ln(r) in normalized domain coordinates — mathematically the smoothest
// curvature-minimizing surface passing through Reuben Burrow's 1774 elevation stakes!
export function interpolateFromStakes(stakes, gridN, halfSpan) {
  const n = stakes.length;
  const m = n + 3;
  const scale = halfSpan;
  const xs = new Float64Array(n);
  const ys = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    xs[i] = stakes[i].x / scale;
    ys[i] = stakes[i].y / scale;
  }

  const tps = (r2) => (r2 <= 1e-12 ? 0 : 0.5 * r2 * Math.log(r2));

  // Build augmented linear system A * sol = rhs
  const A = new Float64Array(m * m);
  const rhs = new Float64Array(m);
  const reg = 1e-4;

  for (let i = 0; i < n; i++) {
    rhs[i] = stakes[i].z;
    for (let j = i; j < n; j++) {
      const dx = xs[i] - xs[j];
      const dy = ys[i] - ys[j];
      const val = i === j ? reg : tps(dx * dx + dy * dy);
      A[i * m + j] = val;
      A[j * m + i] = val;
    }
    A[i * m + n] = 1;
    A[i * m + n + 1] = xs[i];
    A[i * m + n + 2] = ys[i];
    A[n * m + i] = 1;
    A[(n + 1) * m + i] = xs[i];
    A[(n + 2) * m + i] = ys[i];
  }

  // Gaussian elimination with partial pivoting
  for (let col = 0; col < m; col++) {
    let pivot = col;
    let maxAbs = Math.abs(A[col * m + col]);
    for (let row = col + 1; row < m; row++) {
      const v = Math.abs(A[row * m + col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivot = row;
      }
    }
    if (pivot !== col) {
      for (let k = col; k < m; k++) {
        const tmp = A[col * m + k];
        A[col * m + k] = A[pivot * m + k];
        A[pivot * m + k] = tmp;
      }
      const tr = rhs[col];
      rhs[col] = rhs[pivot];
      rhs[pivot] = tr;
    }
    const diag = A[col * m + col];
    if (Math.abs(diag) < 1e-14) continue;
    for (let row = col + 1; row < m; row++) {
      const factor = A[row * m + col] / diag;
      if (factor === 0) continue;
      for (let k = col + 1; k < m; k++) {
        A[row * m + k] -= factor * A[col * m + k];
      }
      rhs[row] -= factor * rhs[col];
    }
  }

  const sol = new Float64Array(m);
  for (let row = m - 1; row >= 0; row--) {
    let sum = rhs[row];
    for (let k = row + 1; k < m; k++) sum -= A[row * m + k] * sol[k];
    sol[row] = Math.abs(A[row * m + row]) > 1e-14 ? sum / A[row * m + row] : 0;
  }

  const grid = new Float64Array(gridN * gridN);
  const step = (2 * halfSpan) / (gridN - 1);
  const a0 = sol[n];
  const a1 = sol[n + 1];
  const a2 = sol[n + 2];

  for (let j = 0; j < gridN; j++) {
    const yn = (-halfSpan + j * step) / scale;
    for (let i = 0; i < gridN; i++) {
      const xn = (-halfSpan + i * step) / scale;
      let val = a0 + a1 * xn + a2 * yn;
      for (let k = 0; k < n; k++) {
        const dx = xn - xs[k];
        const dy = yn - ys[k];
        val += sol[k] * tps(dx * dx + dy * dy);
      }
      grid[j * gridN + i] = Math.max(HUTTON_BASE_ELEV, val);
    }
  }
  return grid;
}

// ============================================================================
// BENCH III: PLAYFAIR (1811) INHOMOGENEOUS SUBSURFACE LITHOLOGY MODEL
// ============================================================================
export const PLAYFAIR_PRESETS = {
  hutton1778: {
    id: 'hutton1778',
    name: 'Hutton (1778) — Uniform Stone',
    dipDeg: 0,
    rhoQuartzite: 2.50,
    rhoSchist: 2.50,
    rhoLimestone: 2.50,
    note: 'Treats Schiehallion as uniform 2.50 g/cm³ stone → ρ⊕ ≈ 4.50 g/cm³.',
  },
  playfairVert: {
    id: 'playfairVert',
    name: 'Playfair Bound I (1811) — Vertical Strata',
    dipDeg: 85,
    rhoQuartzite: 2.64,
    rhoSchist: 2.83,
    rhoLimestone: 2.77,
    note: 'Lighter quartzite core (2.64) extends vertically straight down through the mountain interior → Playfair lower bound ρ⊕ ≈ 4.56–4.72 g/cm³.',
  },
  playfairHoriz: {
    id: 'playfairHoriz',
    name: 'Playfair Bound II (1811) — Horizontal Base',
    dipDeg: 5,
    rhoQuartzite: 2.64,
    rhoSchist: 2.83,
    rhoLimestone: 2.77,
    note: 'Quartzite forms only an upper cap resting atop dense mica schist & hornblende (2.83) filling the entire base → Playfair upper bound ρ⊕ ≈ 4.87 g/cm³.',
  },
  modernGeodesy: {
    id: 'modernGeodesy',
    name: 'Modern Dalradian + Highland Bouguer',
    dipDeg: 80,
    rhoQuartzite: 2.67,
    rhoSchist: 2.86,
    rhoLimestone: 2.78,
    regionalFactor: 1.148, // Accounts for surrounding Perthshire Highland relief beyond Hutton's outer ring
    note: 'Dalradian subsurface lithology + surrounding Scottish Highland topography beyond 2.5 km → ρ⊕ ≈ 5.515 g/cm³.',
  },
};

// Rock type & specific gravity (g/cm^3) at 3D point (x, y, z) inside Schiehallion
// Playfair (1811) mapped a central summit core of compact Quartzite (~2.64) flanked on North & South
// lower slopes by Mica Schist / Hornblende Slate (~2.83) and bands of Crystalline Limestone (~2.77).
export function rockPropertiesAt(x, y, z, model) {
  const {
    dipDeg = 85,
    rhoQuartzite = 2.64,
    rhoSchist = 2.83,
    rhoLimestone = 2.77,
  } = model;

  if (Math.abs(rhoQuartzite - rhoSchist) < 1e-4 && Math.abs(rhoQuartzite - rhoLimestone) < 1e-4) {
    return { rock: 'uniform', rho: rhoQuartzite };
  }

  const dipRad = (dipDeg * Math.PI) / 180;
  const yEff = Math.abs(y + 0.06 * x);
  const zRel = z - HUTTON_BASE_ELEV; // 0..733 m

  // For dip=90° (vertical strata): lighter Quartzite fills the central ridge core (|y| < 460 m) all the way down!
  // For dip=0° (horizontal strata): Quartzite is an upper cap (zRel > 410 m) resting on dense Schist filling the entire lower mountain!
  const sVert = yEff / 460;
  const sHoriz = (733 - zRel) / 320;
  const wVert = Math.sin(dipRad) ** 2;
  const s = wVert * sVert + (1 - wVert) * sHoriz;

  if (s < 1.0) {
    return { rock: 'quartzite', rho: rhoQuartzite };
  } else if (s < 1.25) {
    return { rock: 'limestone', rho: rhoLimestone };
  } else {
    return { rock: 'schist', rho: rhoSchist };
  }
}

// Exact 3D Inhomogeneous Gravity Integral for Playfair's Lithology Model
// Integrates density-weighted horizontal gravity pull (g/cm^3 * meters) at North & South stations
export function computePlayfairInhomogeneousIntegral(heightFn, stations, model, options = {}) {
  const {
    numRings = 16,
    sectorsPerQuad = 10,
    zSlices = 10,
    rMin = 40,
    rMax = 2500,
    baseElev = HUTTON_BASE_ELEV,
  } = options;

  const integrateStation = (st) => {
    const z0 = heightFn(st.x, st.y);
    const ratio = Math.pow(rMax / rMin, 1 / numRings);
    const radii = new Float64Array(numRings + 1);
    radii[0] = rMin;
    for (let i = 1; i <= numRings; i++) radii[i] = rMin * Math.pow(ratio, i);

    const phis = [];
    for (let q = 0; q < 4; q++) {
      for (let s = 0; s < sectorsPerQuad; s++) {
        const f = s / sectorsPerQuad;
        if (q === 0) phis.push(Math.asin(f));
        else if (q === 1) phis.push(Math.PI - Math.asin(1 - f));
        else if (q === 2) phis.push(Math.PI + Math.asin(f));
        else phis.push(2 * Math.PI - Math.asin(1 - f));
      }
    }
    phis.push(2 * Math.PI);

    let weightedIy = 0;
    let geomIy = 0;
    let quartzContrib = 0;
    let schistContrib = 0;
    let limeContrib = 0;

    for (let ir = 0; ir < numRings; ir++) {
      const r1 = radii[ir];
      const r2 = radii[ir + 1];
      const rMid = 0.5 * (r1 + r2);
      for (let is = 0; is < phis.length - 1; is++) {
        const phi1 = phis[is];
        const phi2 = phis[is + 1];
        const phiMid = 0.5 * (phi1 + phi2);
        const sx = st.x + rMid * Math.sin(phiMid);
        const sy = st.y + rMid * Math.cos(phiMid);
        const zTop = heightFn(sx, sy);
        if (zTop <= baseElev + 0.1) continue;

        const dz = (zTop - baseElev) / zSlices;
        for (let k = 0; k < zSlices; k++) {
          const za = baseElev + k * dz;
          const zb = za + dz;
          const zMid = 0.5 * (za + zb);
          const { Iy } = cylindricalSectorIntegral(r1, r2, phi1, phi2, za - z0, zb - z0);
          const { rock, rho } = rockPropertiesAt(sx, sy, zMid, model);
          geomIy += Iy;
          weightedIy += rho * Iy;
          const signedContribution = (st === stations.north ? -1 : 1) * rho * Iy;
          if (rock === 'quartzite') quartzContrib += signedContribution;
          else if (rock === 'limestone') limeContrib += signedContribution;
          else schistContrib += signedContribution;
        }
      }
    }
    return { weightedIy, geomIy, quartzContrib, schistContrib, limeContrib };
  };

  const north = integrateStation(stations.north);
  const south = integrateStation(stations.south);
  const regionalFactor = model.regionalFactor || 1.0;

  const I_geom_combined = ((-north.geomIy) + south.geomIy) * regionalFactor;
  const I_weighted_combined = ((-north.weightedIy) + south.weightedIy) * regionalFactor;
  const effectiveRhoMountain = I_geom_combined > 1e-6 ? I_weighted_combined / I_geom_combined : 2.5;

  const earthGeomFactor = (4 * Math.PI * EARTH_RADIUS_M) / 3;
  const equalDensityArcsec = (I_geom_combined / earthGeomFactor) * RAD_TO_ARCSEC;
  const impliedEarthDensity = (equalDensityArcsec / HUTTON_OBSERVED_ARCSEC) * effectiveRhoMountain;

  const totalRock = Math.max(1e-9, north.quartzContrib + south.quartzContrib + north.schistContrib + south.schistContrib + north.limeContrib + south.limeContrib);

  return {
    I_geom_combined,
    I_weighted_combined,
    effectiveRhoMountain,
    equalDensityRatio: earthGeomFactor / Math.max(1e-6, I_geom_combined),
    impliedEarthDensity,
    fractions: {
      quartzite: (north.quartzContrib + south.quartzContrib) / totalRock,
      limestone: (north.limeContrib + south.limeContrib) / totalRock,
      schist: (north.schistContrib + south.schistContrib) / totalRock,
    },
  };
}

// 2-Layer Planetary Core-Mantle Solver:
// Given mean Earth density rhoMean, mantle density rhoMantle, and core radius fraction f = r_core / R_earth,
// solve the mathematically required core density rhoCore!
// rhoMean = f^3 * rhoCore + (1 - f^3) * rhoMantle
export function solveRequiredCoreDensity(rhoMean, rhoMantle = 3.4, coreRadiusFraction = 0.545) {
  const f3 = Math.pow(Math.max(0.1, Math.min(0.95, coreRadiusFraction)), 3);
  const rhoCore = (rhoMean - (1 - f3) * rhoMantle) / f3;
  return {
    f3,
    rhoCore,
    mantleMassFraction: ((1 - f3) * rhoMantle) / rhoMean,
    coreMassFraction: (f3 * rhoCore) / rhoMean,
  };
}
