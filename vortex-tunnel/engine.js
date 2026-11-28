// ============================================================================
// Vortex Wind Tunnel — D2Q9 Two-Relaxation-Time (TRT) Lattice Boltzmann Engine
// ============================================================================
// Pure ES module, zero dependencies, Float32Array SoA layout for 60 FPS fluid
// dynamics with exact Momentum Exchange Lift/Drag, Roshko-Williamson Strouhal
// tracking, NACA 4-digit airfoils, Tesla Valvular Conduit, and semi-Lagrangian
// dual-color smoke ribbons.

export const DEFAULT_W = 320;
export const DEFAULT_H = 144;

// D2Q9 lattice directions (screen coords: +x East, +y South/Down)
// Pair structure for TRT:
//   0: rest
//   (1, 3): (+1, 0), (-1, 0)
//   (2, 4): (0, +1), (0, -1)
//   (5, 7): (+1, +1), (-1, -1)
//   (6, 8): (-1, +1), (+1, -1)
export const EX = new Int8Array([0, 1, 0, -1, 0, 1, -1, -1, 1]);
export const EY = new Int8Array([0, 0, 1, 0, -1, 1, 1, -1, -1]);
export const OPP = new Uint8Array([0, 3, 4, 1, 2, 7, 8, 5, 6]);
export const W_LATTICE = new Float32Array([
  4 / 9,
  1 / 9, 1 / 9, 1 / 9, 1 / 9,
  1 / 36, 1 / 36, 1 / 36, 1 / 36,
]);

// Roshko-Williamson empirical Strouhal-Reynolds curve for a circular cylinder
// (valid in the laminar vortex-shedding regime Re in [47, ~200]).
export function roshkoStrouhal(re) {
  if (re < 47) return 0;
  if (re <= 220) {
    return Math.max(0, 0.198 * (1 - 19.7 / re));
  }
  // Gently plateaus near ~0.20 in early subcritical regime
  return 0.198 * (1 - 19.7 / 220) + 0.018 * Math.min(1, (re - 220) / 300);
}

// ============================================================================
// Geometry Helpers
// ============================================================================

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

// Build polygon points for a NACA 4-digit airfoil in screen coordinates.
export function buildNacaPolygon(cx, cy, chord, alphaDeg, camberPct = 2, camberPosTenths = 4, thicknessPct = 12, samples = 48) {
  const m = camberPct / 100;
  const p = camberPosTenths / 10;
  const t = thicknessPct / 100;
  const alpha = (alphaDeg * Math.PI) / 180;
  const cosA = Math.cos(alpha);
  const sinA = Math.sin(alpha);

  const upper = [];
  const lower = [];

  for (let i = 0; i <= samples; i++) {
    // Cosine spacing concentrates points at the rounded leading edge
    const beta = (Math.PI * i) / samples;
    const x = 0.5 * (1 - Math.cos(beta));
    const yt =
      5 *
      t *
      (0.2969 * Math.sqrt(x) -
        0.126 * x -
        0.3516 * x * x +
        0.2843 * x * x * x -
        0.1036 * x * x * x * x);

    let yc = 0;
    let dyc = 0;
    if (m > 0 && p > 0 && p < 1) {
      if (x < p) {
        yc = (m / (p * p)) * (2 * p * x - x * x);
        dyc = ((2 * m) / (p * p)) * (p - x);
      } else {
        const q = 1 - p;
        yc = (m / (q * q)) * (1 - 2 * p + 2 * p * x - x * x);
        dyc = ((2 * m) / (q * q)) * (p - x);
      }
    }

    const theta = Math.atan(dyc);
    const xu = x - yt * Math.sin(theta);
    const yu = yc + yt * Math.cos(theta);
    const xl = x + yt * Math.sin(theta);
    const yl = yc - yt * Math.cos(theta);

    // Rotate around quarter-chord (0.25, 0) in math coords (+y UP)
    const rxu = (xu - 0.25) * cosA + yu * sinA;
    const ryu = -(xu - 0.25) * sinA + yu * cosA;
    const rxl = (xl - 0.25) * cosA + yl * sinA;
    const ryl = -(xl - 0.25) * sinA + yl * cosA;

    upper.push([cx + chord * rxu, cy - chord * ryu]);
    lower.push([cx + chord * rxl, cy - chord * ryl]);
  }

  // Closed polygon: leading -> trailing along upper, then trailing -> leading along lower
  const poly = upper.slice();
  for (let i = lower.length - 2; i >= 1; i--) {
    poly.push(lower[i]);
  }
  return poly;
}

function pointInPolygon(px, py, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0];
    const yi = poly[i][1];
    const xj = poly[j][0];
    const yj = poly[j][1];
    const intersect =
      yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function rasterizePolygon(solid, W, H, poly, value = 1) {
  let minX = W, maxX = 0, minY = H, maxY = 0;
  for (const [x, y] of poly) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const x0 = Math.max(2, Math.floor(minX) - 1);
  const x1 = Math.min(W - 3, Math.ceil(maxX) + 1);
  const y0 = Math.max(1, Math.floor(minY) - 1);
  const y1 = Math.min(H - 2, Math.ceil(maxY) + 1);

  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      if (pointInPolygon(x + 0.5, y + 0.5, poly)) {
        solid[y * W + x] = value;
      }
    }
  }
}

function rasterizeCircle(solid, W, H, cx, cy, r, value = 1) {
  const r2 = r * r;
  const x0 = Math.max(2, Math.floor(cx - r - 1));
  const x1 = Math.min(W - 3, Math.ceil(cx + r + 1));
  const y0 = Math.max(1, Math.floor(cy - r - 1));
  const y1 = Math.min(H - 2, Math.ceil(cy + r + 1));
  for (let y = y0; y <= y1; y++) {
    const dy = y - cy;
    for (let x = x0; x <= x1; x++) {
      const dx = x - cx;
      if (dx * dx + dy * dy <= r2) {
        solid[y * W + x] = value;
      }
    }
  }
}

function rasterizeCapsule(solid, W, H, x1, y1, x2, y2, r, value = 1) {
  const minX = Math.max(1, Math.floor(Math.min(x1, x2) - r - 1));
  const maxX = Math.min(W - 2, Math.ceil(Math.max(x1, x2) + r + 1));
  const minY = Math.max(1, Math.floor(Math.min(y1, y2) - r - 1));
  const maxY = Math.min(H - 2, Math.ceil(Math.max(y1, y2) + r + 1));
  const vx = x2 - x1;
  const vy = y2 - y1;
  const len2 = vx * vx + vy * vy + 1e-12;
  const r2 = r * r;

  for (let y = minY; y <= maxY; y++) {
    for (let x = minX; x <= maxX; x++) {
      const t = clamp(((x - x1) * vx + (y - y1) * vy) / len2, 0, 1);
      const px = x1 + t * vx;
      const py = y1 + t * vy;
      const dx = x - px;
      const dy = y - py;
      if (dx * dx + dy * dy <= r2) {
        solid[y * W + x] = value;
      }
    }
  }
}

function carveCubicBezier(solid, W, H, p0, p1, p2, p3, radius, steps = 40) {
  let prevX = p0[0];
  let prevY = p0[1];
  for (let i = 1; i <= steps; i++) {
    const t = i / steps;
    const mt = 1 - t;
    const x =
      mt * mt * mt * p0[0] +
      3 * mt * mt * t * p1[0] +
      3 * mt * t * t * p2[0] +
      t * t * t * p3[0];
    const y =
      mt * mt * mt * p0[1] +
      3 * mt * mt * t * p1[1] +
      3 * mt * t * t * p2[1] +
      t * t * t * p3[1];
    rasterizeCapsule(solid, W, H, prevX, prevY, x, y, radius, 0);
    prevX = x;
    prevY = y;
  }
}

// Carves a 4-stage Symmetric Double-Loop Tesla Diode (inspired by US Patent 1,329,559
// & modern Nozzle-Cup fluidic diodes):
//   - FORWARD (left -> right): streamlined arrowheads part flow smoothly around twin arcs.
//   - REVERSE (right -> left): jets shoot straight into deep concave cups and whip 180°
//     around twin teardrop loops to collide head-on with the incoming stream!
export function buildTeslaValve(solid, W, H, reverse = false) {
  const cy = Math.floor(H / 2);
  const xStart = Math.round(W * 0.12);
  const xEnd = Math.round(W * 0.88);

  // Matched-area +/-16px inlet & outlet headers keep flow cleanly incompressible forever
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (Math.abs(y - cy) > 16) {
        solid[y * W + x] = 1;
      } else if (x >= xStart && x <= xEnd) {
        solid[y * W + x] = 1;
      } else {
        solid[y * W + x] = 0;
      }
    }
  }

  // Straight central nozzle-corridor (radius 6.8 keeps reverse jet focused)
  rasterizeCapsule(solid, W, H, xStart - 10, cy, xEnd + 10, cy, 6.8, 0);

  // Smooth bellmouths into the housing
  for (let i = 0; i <= 10; i++) {
    const t = i / 10;
    rasterizeCircle(solid, W, H, xStart - 2 + t * 10, cy, 6.8 + (1 - t) * 9, 0);
    rasterizeCircle(solid, W, H, xEnd + 2 - t * 10, cy, 6.8 + (1 - t) * 9, 0);
  }

  // 4 cascading symmetric Double-Loop Tesla Diode stages
  const stages = 4;
  const spacing = (xEnd - xStart - 16) / stages;
  for (let k = 0; k < stages; k++) {
    const x0 = xStart + 24 + k * spacing;

    // Twin wide symmetric return loops (top & bottom)
    for (const s of [-1, 1]) {
      carveCubicBezier(
        solid, W, H,
        [x0 + 22, cy],
        [x0 + 14, cy + s * 16],
        [x0 + 6, cy + s * 36],
        [x0 - 8, cy + s * 36],
        7.0,
        36
      );
      carveCubicBezier(
        solid, W, H,
        [x0 - 8, cy + s * 36],
        [x0 - 24, cy + s * 34],
        [x0 - 24, cy + s * 14],
        [x0 - 12, cy],
        7.0,
        36
      );
    }

    // Streamlined forward wedge / reverse concave parachute-cup island
    for (let dx = -12; dx <= 10; dx++) {
      const halfH = dx < 2 ? Math.max(0, (dx + 12) * 0.78) : Math.max(0, 11.0 - (dx - 2) * 0.25);
      for (let dy = -Math.ceil(halfH); dy <= Math.ceil(halfH); dy++) {
        if (dx > 0 && Math.abs(dy) < Math.min(8.5, dx * 1.15)) continue;
        const px = Math.round(x0 + dx);
        const py = cy + dy;
        if (px > 1 && px < W - 2 && py > 1 && py < H - 2) {
          solid[py * W + px] = 1;
        }
      }
    }
  }

  // Mirror horizontally for REVERSE orientation (wind still blows left->right!)
  if (reverse) {
    const copy = new Uint8Array(solid);
    for (let y = 0; y < H; y++) {
      const row = y * W;
      for (let x = 0; x < W; x++) {
        solid[row + x] = copy[row + (W - 1 - x)];
      }
    }
  }
}

// ============================================================================
// Presets Catalog (Plain-English Stories + Physics Parameters)
// ============================================================================

export const PRESETS = [
  {
    id: 'karman',
    name: 'Kármán Vortex Street',
    shortName: 'Vortex Street',
    category: 'Classic Wake',
    u0: 0.105,
    nu: 0.0155,
    wallMode: 'slip',
    refLength: 22,
    stepsPerFrame: 8,
    smokeMode: 'ribbons',
    hasAirfoil: false,
    hasTeslaFlip: false,
    summary:
      'Air flowing past a round post sheds a hypnotic alternating parade of spinning eddies — the exact rhythm that makes telephone wires hum in the wind and flags flutter.',
    physicsNote:
      'At Re ≈ 150, steady flow loses symmetry and locks onto the Roshko–Williamson Strouhal law St = fD/U ≈ 0.17–0.19.',
    build(solid, W, H) {
      solid.fill(0);
      rasterizeCircle(solid, W, H, Math.round(W * 0.24), Math.round(H * 0.5), 11, 1);
    },
  },
  {
    id: 'airfoil',
    name: 'NACA 2412 Airplane Wing',
    shortName: 'Airplane Wing',
    category: 'Aerodynamics',
    u0: 0.105,
    nu: 0.014,
    wallMode: 'slip',
    refLength: 62,
    stepsPerFrame: 8,
    smokeMode: 'ribbons',
    hasAirfoil: true,
    hasTeslaFlip: false,
    airfoilDefaults: { alpha: 8, camber: 2, thickness: 12 },
    summary:
      'Watch air speed up over the curved top of the wing (creating low-pressure suction!) and deflect downward behind it. Tilt the Angle of Attack slider past ~16° to feel the wing stall!',
    physicsNote:
      'Switch to Pressure & Bernoulli view to see the violet low-pressure suction dome directly above the wing and high-pressure stagnation at the nose.',
    build(solid, W, H, opts = {}) {
      solid.fill(0);
      const alpha = opts.alpha ?? 8;
      const camber = opts.camber ?? 2;
      const thickness = opts.thickness ?? 12;
      const chord = Math.round(W * 0.19);
      const poly = buildNacaPolygon(
        Math.round(W * 0.28),
        Math.round(H * 0.5),
        chord,
        alpha,
        camber,
        4,
        thickness
      );
      rasterizePolygon(solid, W, H, poly, 1);
    },
  },
  {
    id: 'stall',
    name: 'Stalling Wing (22°)',
    shortName: 'Wing Stall',
    category: 'Aerodynamics',
    u0: 0.105,
    nu: 0.014,
    wallMode: 'slip',
    refLength: 62,
    stepsPerFrame: 8,
    smokeMode: 'ribbons',
    hasAirfoil: true,
    hasTeslaFlip: false,
    airfoilDefaults: { alpha: 22, camber: 2, thickness: 12 },
    summary:
      'Tilted too steeply into the wind, the airflow can no longer hug the top surface. It peels away into giant rolling eddies — drag surges and steady lift breaks down.',
    physicsNote:
      'Aerodynamic stall happens when the adverse pressure gradient on the upper wing detaches the boundary layer, triggering deep vortex shedding.',
    build(solid, W, H, opts = {}) {
      solid.fill(0);
      const alpha = opts.alpha ?? 22;
      const camber = opts.camber ?? 2;
      const thickness = opts.thickness ?? 12;
      const chord = Math.round(W * 0.19);
      const poly = buildNacaPolygon(
        Math.round(W * 0.28),
        Math.round(H * 0.5),
        chord,
        alpha,
        camber,
        4,
        thickness
      );
      rasterizePolygon(solid, W, H, poly, 1);
    },
  },
  {
    id: 'tesla',
    name: 'Tesla One-Way Valve (1920)',
    shortName: 'Tesla Valve',
    category: 'Fluidic Diode',
    u0: 0.055,
    nu: 0.0105,
    wallMode: 'noslip',
    refLength: 16,
    stepsPerFrame: 10,
    smokeMode: 'center',
    hasAirfoil: false,
    hasTeslaFlip: true,
    summary:
      'Nikola Tesla’s 1920 pipe with zero moving parts! Forward flow glides straight through, while flipped (Reverse) flow gets scooped into teardrop loops that crash head-on into themselves.',
    physicsNote:
      'Click “Flip Valve Direction” and compare the Pressure Drop ΔP meter — the Reverse direction creates significantly higher flow resistance (Diodicity Di > 1) purely from fluid inertia!',
    build(solid, W, H, opts = {}) {
      buildTeslaValve(solid, W, H, Boolean(opts.teslaReverse));
    },
  },
  {
    id: 'venturi',
    name: 'Venturi Nozzle (Bernoulli)',
    shortName: 'Venturi Nozzle',
    category: 'Pipe Flow',
    u0: 0.048,
    nu: 0.014,
    wallMode: 'noslip',
    refLength: 36,
    stepsPerFrame: 8,
    smokeMode: 'ribbons',
    hasAirfoil: false,
    hasTeslaFlip: false,
    summary:
      'Squeezing air through a narrow throat forces it to sprint faster — and as speed climbs, pressure drops! That’s how carburetors, perfume atomizers, and jet injectors pull fluid upward.',
    physicsNote:
      'Switch to Pressure & Bernoulli or Flow Speed view to watch velocity double and pressure plunge right inside the hourglass waist.',
    build(solid, W, H) {
      solid.fill(0);
      const xCenter = W * 0.38;
      const sigma = W * 0.13;
      const maxBump = H * 0.30;
      for (let x = 2; x < W - 2; x++) {
        const dx = (x - xCenter) / sigma;
        const bump = Math.round(6 + maxBump * Math.exp(-0.5 * dx * dx));
        for (let y = 0; y < bump; y++) {
          solid[y * W + x] = 1;
          solid[(H - 1 - y) * W + x] = 1;
        }
      }
    },
  },
  {
    id: 'tandem',
    name: 'Drafting Twin Cylinders',
    shortName: 'Drafting Twins',
    category: 'Wake Interaction',
    u0: 0.105,
    nu: 0.015,
    wallMode: 'slip',
    refLength: 20,
    stepsPerFrame: 8,
    smokeMode: 'ribbons',
    hasAirfoil: false,
    hasTeslaFlip: false,
    summary:
      'Two posts lined up in the wind — just like cyclists drafting in a peloton or twin bridge piers. The front wake wraps around the rear body, changing its drag and amplifying vortex dance.',
    physicsNote:
      'Spacing-to-diameter ratio L/D ≈ 3.8 sits right past the critical wake-reattachment threshold where gap vortices begin slamming into the downstream cylinder.',
    build(solid, W, H) {
      solid.fill(0);
      const cy = Math.round(H * 0.5);
      rasterizeCircle(solid, W, H, Math.round(W * 0.21), cy, 10, 1);
      rasterizeCircle(solid, W, H, Math.round(W * 0.21) + 74, cy, 10, 1);
    },
  },
  {
    id: 'coanda',
    name: 'Coandă Curved Deflector',
    shortName: 'Coandă Effect',
    category: 'Jet Physics',
    u0: 0.095,
    nu: 0.015,
    wallMode: 'slip',
    refLength: 24,
    stepsPerFrame: 8,
    smokeMode: 'jet',
    hasAirfoil: false,
    hasTeslaFlip: false,
    summary:
      'Ever hold the back of a spoon under a kitchen faucet and watch the water bend around it? A fast jet pulls surrounding air in, creating low pressure that glues the stream to a curved surface.',
    physicsNote:
      'A narrow horizontal nozzle launches a jet right across the top shoulder of a curved cylinder — watch the smoke bend dramatically downward along the wall.',
    build(solid, W, H) {
      solid.fill(0);
      const cy = Math.round(H * 0.44);
      // Nozzle lips forming a focused jet on the left
      for (let x = 2; x <= 44; x++) {
        for (let y = 0; y < cy - 12; y++) solid[y * W + x] = 1;
        for (let y = cy + 6; y < H; y++) solid[y * W + x] = 1;
      }
      // Curved Coanda cylinder tangent to bottom lip of jet
      rasterizeCircle(solid, W, H, 78, cy + 25, 22, 1);
    },
  },
  {
    id: 'sandbox',
    name: 'Free Sketch Wind Tunnel',
    shortName: 'Free Sketch',
    category: 'Sandbox',
    u0: 0.10,
    nu: 0.015,
    wallMode: 'slip',
    refLength: 24,
    stepsPerFrame: 8,
    smokeMode: 'ribbons',
    hasAirfoil: false,
    hasTeslaFlip: false,
    summary:
      'An open wind tunnel waiting for your mouse! Draw a sports car silhouette, a curved ramp, a chimney, or a maze of islands — and watch the airflow sculpt itself around your shape in real time.',
    physicsNote:
      'Use Paint Solid to sculpt, Erase to carve openings, or Smoke Wand to release glowing dye right inside an eddy.',
    build(solid, W, H) {
      solid.fill(0);
      // Give a sleek teardrop starter shape so it looks alive immediately
      const cx = Math.round(W * 0.28);
      const cy = Math.round(H * 0.5);
      const poly = buildNacaPolygon(cx, cy, 48, 0, 0, 4, 24, 36);
      rasterizePolygon(solid, W, H, poly, 1);
    },
  },
];

// ============================================================================
// Main D2Q9 TRT Lattice Boltzmann Simulation Class
// ============================================================================

export class WindTunnelEngine {
  constructor(width = DEFAULT_W, height = DEFAULT_H) {
    this.W = width;
    this.H = height;
    this.N = width * height;

    // Double-buffered D2Q9 populations (Structure of Arrays for fast cache streaming)
    this.f = Array.from({ length: 9 }, () => new Float32Array(this.N));
    this.fNext = Array.from({ length: 9 }, () => new Float32Array(this.N));

    // Macroscopic fields
    this.rho = new Float32Array(this.N);
    this.ux = new Float32Array(this.N);
    this.uy = new Float32Array(this.N);
    this.curl = new Float32Array(this.N);

    // Passive smoke ribbons (2 channels: cyan/cool & amber/warm) + MacCormack scratch
    this.dyeA = new Float32Array(this.N);
    this.dyeB = new Float32Array(this.N);
    this.dyeANext = new Float32Array(this.N);
    this.dyeBNext = new Float32Array(this.N);
    this.dyeATmp = new Float32Array(this.N);
    this.dyeBTmp = new Float32Array(this.N);

    // Solid obstacle mask (0 = fluid, 1 = solid)
    this.solid = new Uint8Array(this.N);

    // Simulation parameters
    this.u0 = 0.105;
    this.nu = 0.0155;
    this.trtLambda = 3 / 16; // Exact halfway bounce-back wall placement!
    this.wallMode = 'slip'; // 'slip' | 'noslip'
    this.smokeMode = 'ribbons'; // 'ribbons' | 'center' | 'jet'
    this.refLength = 22;
    this.presetId = 'karman';
    this.stepCount = 0;

    // Live aerodynamic telemetry
    this.dragForce = 0;
    this.liftForce = 0;
    this.cd = 0;
    this.cl = 0;
    this.deltaP = 0; // Inlet - Outlet pressure drop (in lattice units * 1000)
    this.inletFlux = 0;

    // Rolling force history for oscilloscope & spectral Strouhal peak detection
    this.historyLen = 300;
    this.histStride = 8; // 300 * 8 = 2,400 steps (~2.5 full Kármán cycles)
    this.clHistory = new Float32Array(this.historyLen);
    this.cdHistory = new Float32Array(this.historyLen);
    this.histIdx = 0;
    this.histFilled = 0;

    // Spectral Strouhal tracker (Hann-windowed DFT peak on detrended C_L)
    this.clSmooth = 0;
    this.strouhal = 0;
    this.clRms = 0;

    // Small initial symmetry-breaking perturbation so Kármán streets start promptly
    this.loadPreset('karman');
  }

  get reynolds() {
    return (this.u0 * this.refLength) / Math.max(1e-5, this.nu);
  }

  setParameters({ u0, nu, wallMode, refLength, smokeMode } = {}) {
    if (u0 !== undefined) this.u0 = clamp(u0, 0.01, 0.16);
    if (nu !== undefined) this.nu = clamp(nu, 0.004, 0.12);
    if (wallMode !== undefined) this.wallMode = wallMode;
    if (refLength !== undefined) this.refLength = Math.max(4, refLength);
    if (smokeMode !== undefined) this.smokeMode = smokeMode;
  }

  loadPreset(presetId, opts = {}) {
    const preset = PRESETS.find((p) => p.id === presetId) || PRESETS[0];
    this.presetId = preset.id;
    this.u0 = opts.u0 ?? preset.u0;
    this.nu = opts.nu ?? preset.nu;
    this.wallMode = preset.wallMode;
    this.refLength = preset.refLength;
    this.smokeMode = preset.smokeMode;
    preset.build(this.solid, this.W, this.H, opts);
    this.resetFlow();
    return preset;
  }

  // Update obstacle geometry cleanly without wiping the whole wind flow
  // (great for live NACA angle-of-attack tilting!).
  updatePresetGeometry(presetId, opts = {}) {
    const preset = PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    const prevSolid = new Uint8Array(this.solid);
    preset.build(this.solid, this.W, this.H, opts);

    // Initialize newly uncovered fluid cells to local equilibrium
    const { W, H, f, rho, ux, uy, solid } = this;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        if (prevSolid[idx] === 1 && solid[idx] === 0) {
          // Average neighbor fluid velocity/density if available
          let rSum = 0, uxSum = 0, uySum = 0, cnt = 0;
          for (let d = 1; d <= 4; d++) {
            const nx = x + EX[d];
            const ny = y + EY[d];
            if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
              const nIdx = ny * W + nx;
              if (solid[nIdx] === 0) {
                rSum += rho[nIdx];
                uxSum += ux[nIdx];
                uySum += uy[nIdx];
                cnt++;
              }
            }
          }
          const r = cnt > 0 ? rSum / cnt : 1.0;
          const vx = cnt > 0 ? uxSum / cnt : this.u0 * 0.5;
          const vy = cnt > 0 ? uySum / cnt : 0;
          rho[idx] = r;
          ux[idx] = vx;
          uy[idx] = vy;
          this._setEquilibriumAt(idx, r, vx, vy);
        } else if (solid[idx] === 1) {
          ux[idx] = 0;
          uy[idx] = 0;
          this.dyeA[idx] = 0;
          this.dyeB[idx] = 0;
        }
      }
    }
    this._resetTelemetryHistory();
  }

  _setEquilibriumAt(idx, r, vx, vy) {
    const u2 = vx * vx + vy * vy;
    const f = this.f;
    for (let d = 0; d < 9; d++) {
      const eu = EX[d] * vx + EY[d] * vy;
      f[d][idx] = W_LATTICE[d] * r * (1 + 3 * eu + 4.5 * eu * eu - 1.5 * u2);
    }
  }

  _resetTelemetryHistory() {
    this.clHistory.fill(0);
    this.cdHistory.fill(0);
    this.histIdx = 0;
    this.histFilled = 0;
    this.clSmooth = 0;
    this.strouhal = 0;
    this.clRms = 0;
  }

  _estimateStrouhal() {
    const N = this.histFilled;
    if (N < 96) {
      this.strouhal = 0;
      return;
    }
    // Extract chronological window from ring buffer and subtract mean
    const start = (this.histIdx - N + this.historyLen) % this.historyLen;
    let mean = 0;
    for (let i = 0; i < N; i++) {
      mean += this.clHistory[(start + i) % this.historyLen];
    }
    mean /= N;

    let varSum = 0;
    for (let i = 0; i < N; i++) {
      const d = this.clHistory[(start + i) % this.historyLen] - mean;
      varSum += d * d;
    }
    const rms = Math.sqrt(varSum / N);
    this.clRms = rms;
    if (rms < 0.025) {
      this.strouhal = 0;
      return;
    }

    // Scan physical Strouhal band St in [0.08, 0.34] (immune to acoustic ripples)
    const dt = this.histStride;
    const convRate = Math.max(0.015, this.u0) / Math.max(4, this.refLength);
    let bestSt = 0;
    let bestPower = 0;

    for (let k = 0; k <= 52; k++) {
      const st = 0.08 + (0.26 * k) / 52;
      const freqPerSample = st * convRate * dt; // cycles per history sample
      const omega = 2 * Math.PI * freqPerSample;
      let re = 0;
      let im = 0;
      for (let i = 0; i < N; i++) {
        // Hann window minimizes spectral leakage on non-integer cycles
        const win = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (N - 1)));
        const val = (this.clHistory[(start + i) % this.historyLen] - mean) * win;
        const ang = omega * i;
        re += val * Math.cos(ang);
        im += val * Math.sin(ang);
      }
      const pwr = re * re + im * im;
      if (pwr > bestPower) {
        bestPower = pwr;
        bestSt = st;
      }
    }

    // Require clear periodic dominance over wideband noise
    const normAmp = (2 * Math.sqrt(bestPower)) / (N * 0.5);
    if (normAmp > 0.45 * rms) {
      this.strouhal = bestSt;
    }
  }

  resetFlow({ perturb = true } = {}) {
    const { W, H, solid, rho, ux, uy, dyeA, dyeB } = this;
    this.stepCount = 0;
    this.dragForce = 0;
    this.liftForce = 0;
    this.cd = 0;
    this.cl = 0;
    this.deltaP = 0;
    this._resetTelemetryHistory();

    for (let y = 0; y < H; y++) {
      const ny = y / H;
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        if (solid[idx]) {
          rho[idx] = 1.0;
          ux[idx] = 0;
          uy[idx] = 0;
          this._setEquilibriumAt(idx, 1.0, 0, 0);
          dyeA[idx] = 0;
          dyeB[idx] = 0;
        } else {
          // Gentle transverse sine perturbation triggers Kármán shedding smoothly
          // Start at 0.35*u0 (ramps smoothly to u0 over 50 steps) to avoid t=0 acoustic bang
          const vx = perturb ? this.u0 * 0.35 : this.u0;
          const vy = perturb ? 0.008 * this.u0 * Math.sin((2 * Math.PI * x) / 60 + ny * 3.1) : 0;
          rho[idx] = 1.0;
          ux[idx] = vx;
          uy[idx] = vy;
          this._setEquilibriumAt(idx, 1.0, vx, vy);
          dyeA[idx] = 0;
          dyeB[idx] = 0;
        }
      }
    }
    this._injectInletSmoke();
    this.computeCurl();
  }

  // Paint or erase solid obstacle at (cx, cy) with radius r
  paintSolid(cx, cy, radius, makeSolid = true) {
    const { W, H, solid, rho, ux, uy, dyeA, dyeB } = this;
    const r2 = radius * radius;
    const x0 = Math.max(3, Math.floor(cx - radius));
    const x1 = Math.min(W - 4, Math.ceil(cx + radius));
    const y0 = Math.max(1, Math.floor(cy - radius));
    const y1 = Math.min(H - 2, Math.ceil(cy + radius));
    const val = makeSolid ? 1 : 0;

    for (let y = y0; y <= y1; y++) {
      const dy = y - cy;
      for (let x = x0; x <= x1; x++) {
        const dx = x - cx;
        if (dx * dx + dy * dy <= r2) {
          const idx = y * W + x;
          if (solid[idx] !== val) {
            solid[idx] = val;
            if (val === 1) {
              ux[idx] = 0;
              uy[idx] = 0;
              dyeA[idx] = 0;
              dyeB[idx] = 0;
            } else {
              rho[idx] = 1.0;
              ux[idx] = this.u0 * 0.4;
              uy[idx] = 0;
              this._setEquilibriumAt(idx, 1.0, this.u0 * 0.4, 0);
            }
          }
        }
      }
    }
  }

  // Inject an interactive puff of smoke with the Smoke Wand tool
  injectSmokePuff(cx, cy, radius = 6, channel = 0) {
    const { W, H, solid, dyeA, dyeB } = this;
    const r2 = radius * radius;
    const x0 = Math.max(1, Math.floor(cx - radius));
    const x1 = Math.min(W - 2, Math.ceil(cx + radius));
    const y0 = Math.max(1, Math.floor(cy - radius));
    const y1 = Math.min(H - 2, Math.ceil(cy + radius));
    for (let y = y0; y <= y1; y++) {
      const dy = y - cy;
      for (let x = x0; x <= x1; x++) {
        const dx = x - cx;
        const d2 = dx * dx + dy * dy;
        if (d2 <= r2) {
          const idx = y * W + x;
          if (!solid[idx]) {
            const strength = Math.exp(-d2 / (0.45 * r2));
            if (channel === 0) dyeA[idx] = Math.min(1.2, dyeA[idx] + strength);
            else dyeB[idx] = Math.min(1.2, dyeB[idx] + strength);
          }
        }
      }
    }
  }

  clearObstacles() {
    const { W, H, solid, rho, ux, uy } = this;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        if (solid[idx]) {
          solid[idx] = 0;
          rho[idx] = 1.0;
          ux[idx] = this.u0 * 0.5;
          uy[idx] = 0;
          this._setEquilibriumAt(idx, 1.0, this.u0 * 0.5, 0);
        }
      }
    }
    this._resetTelemetryHistory();
  }

  _injectInletSmoke() {
    const { W, H, solid, dyeA, dyeB, smokeMode } = this;
    if (smokeMode === 'jet') {
      const cy = Math.round(H * 0.44);
      for (let y = cy - 10; y <= cy + 4; y++) {
        if (y <= 1 || y >= H - 2) continue;
        for (let x = 1; x <= 3; x++) {
          const idx = y * W + x;
          if (!solid[idx]) {
            const rel = (y - (cy - 3)) / 7;
            if (rel < 0) dyeA[idx] = 1.0;
            else dyeB[idx] = 1.0;
          }
        }
      }
      return;
    }

    if (smokeMode === 'center') {
      const cy = Math.floor(H / 2);
      for (let y = cy - 26; y <= cy + 26; y++) {
        if (y <= 1 || y >= H - 2) continue;
        const dy = Math.abs(y - cy);
        const band = dy % 8;
        if (band < 3) {
          for (let x = 1; x <= 3; x++) {
            const idx = y * W + x;
            if (!solid[idx]) {
              if (y < cy) dyeA[idx] = 1.0;
              else dyeB[idx] = 1.0;
            }
          }
        }
      }
      return;
    }

    // Default 'ribbons': 9 crisp NASA wind-tunnel smoke streams alternating cyan & amber
    const spacing = Math.max(10, Math.round(H / 11));
    const startY = Math.round((H - spacing * 8) * 0.5);
    for (let r = 0; r < 9; r++) {
      const yc = startY + r * spacing;
      const useA = r % 2 === 0;
      for (let dy = -1; dy <= 1; dy++) {
        const y = yc + dy;
        if (y <= 1 || y >= H - 2) continue;
        const val = dy === 0 ? 1.0 : 0.65;
        for (let x = 1; x <= 3; x++) {
          const idx = y * W + x;
          if (!solid[idx]) {
            if (useA) dyeA[idx] = Math.max(dyeA[idx], val);
            else dyeB[idx] = Math.max(dyeB[idx], val);
          }
        }
      }
    }
  }

  // MacCormack (BFECC) error-compensated semi-Lagrangian smoke advection with
  // min/max monotonicity limiter. Run every 4 LBM steps with dt=4 so ribbons
  // stay razor-sharp all the way to the outlet at 1/2 the CPU cost!
  _advectSmoke(dt = 4) {
    const { W, H, solid, ux, uy, dyeA, dyeB, dyeANext, dyeBNext, dyeATmp, dyeBTmp } = this;
    const decay = 0.997;

    // Pass 1: Forward semi-Lagrangian prediction phi_hat = SL(phi, -u*dt)
    for (let y = 1; y < H - 1; y++) {
      const row = y * W;
      for (let x = 1; x < W - 1; x++) {
        const idx = row + x;
        if (solid[idx]) {
          dyeATmp[idx] = 0;
          dyeBTmp[idx] = 0;
          continue;
        }
        const sx = clamp(x - ux[idx] * dt, 0.5, W - 1.5);
        const sy = clamp(y - uy[idx] * dt, 0.5, H - 1.5);
        const x0 = sx | 0;
        const y0 = sy | 0;
        const fx = sx - x0;
        const fy = sy - y0;
        const i00 = y0 * W + x0;
        const w00 = (1 - fx) * (1 - fy);
        const w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy;
        const w11 = fx * fy;
        dyeATmp[idx] =
          w00 * dyeA[i00] + w10 * dyeA[i00 + 1] + w01 * dyeA[i00 + W] + w11 * dyeA[i00 + W + 1];
        dyeBTmp[idx] =
          w00 * dyeB[i00] + w10 * dyeB[i00 + 1] + w01 * dyeB[i00 + W] + w11 * dyeB[i00 + W + 1];
      }
    }

    // Pass 2: Backward step + MacCormack error correction clamped to donor cell bounds
    for (let y = 1; y < H - 1; y++) {
      const row = y * W;
      for (let x = 1; x < W - 1; x++) {
        const idx = row + x;
        if (solid[idx]) {
          dyeANext[idx] = 0;
          dyeBNext[idx] = 0;
          continue;
        }
        // Forward trace for backward-error estimate
        const bx = clamp(x + ux[idx] * dt, 0.5, W - 1.5);
        const by = clamp(y + uy[idx] * dt, 0.5, H - 1.5);
        const bx0 = bx | 0;
        const by0 = by | 0;
        const bfx = bx - bx0;
        const bfy = by - by0;
        const bi00 = by0 * W + bx0;
        const bw00 = (1 - bfx) * (1 - bfy);
        const bw10 = bfx * (1 - bfy);
        const bw01 = (1 - bfx) * bfy;
        const bw11 = bfx * bfy;

        const revA =
          bw00 * dyeATmp[bi00] + bw10 * dyeATmp[bi00 + 1] + bw01 * dyeATmp[bi00 + W] + bw11 * dyeATmp[bi00 + W + 1];
        const revB =
          bw00 * dyeBTmp[bi00] + bw10 * dyeBTmp[bi00 + 1] + bw01 * dyeBTmp[bi00 + W] + bw11 * dyeBTmp[bi00 + W + 1];

        // Donor cell bounds for monotonicity clamp (zero overshoot!)
        const sx = clamp(x - ux[idx] * dt, 0.5, W - 1.5);
        const sy = clamp(y - uy[idx] * dt, 0.5, H - 1.5);
        const x0 = sx | 0;
        const y0 = sy | 0;
        const i00 = y0 * W + x0;

        const a0 = dyeA[i00], a1 = dyeA[i00 + 1], a2 = dyeA[i00 + W], a3 = dyeA[i00 + W + 1];
        const aMin = Math.min(a0, a1, a2, a3);
        const aMax = Math.max(a0, a1, a2, a3);
        const corrA = dyeATmp[idx] + 0.5 * (dyeA[idx] - revA);
        dyeANext[idx] = clamp(corrA, aMin, aMax) * decay;

        const b0 = dyeB[i00], b1 = dyeB[i00 + 1], b2 = dyeB[i00 + W], b3 = dyeB[i00 + W + 1];
        const bMin = Math.min(b0, b1, b2, b3);
        const bMax = Math.max(b0, b1, b2, b3);
        const corrB = dyeBTmp[idx] + 0.5 * (dyeB[idx] - revB);
        dyeBNext[idx] = clamp(corrB, bMin, bMax) * decay;
      }
    }

    // Swap smoke buffers
    this.dyeA = dyeANext;
    this.dyeANext = dyeA;
    this.dyeB = dyeBNext;
    this.dyeBNext = dyeB;

    this._injectInletSmoke();
  }

  // Advance one D2Q9 TRT Lattice Boltzmann time step.
  // Optional bodyForceX for periodic Poiseuille validation tests.
  step({ periodicX = false, bodyForceX = 0, advectSmoke = true } = {}) {
    const { W, H, f, fNext, rho, ux, uy, solid, u0, nu, wallMode } = this;
    const f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3], f4 = f[4],
      f5 = f[5], f6 = f[6], f7 = f[7], f8 = f[8];
    const g0 = fNext[0], g1 = fNext[1], g2 = fNext[2], g3 = fNext[3], g4 = fNext[4],
      g5 = fNext[5], g6 = fNext[6], g7 = fNext[7], g8 = fNext[8];

    // Base TRT relaxation rates: nu = (tau+ - 0.5) / 3
    const tauPlusBase = 3 * nu + 0.5;
    const omegaPlusBase = 1 / tauPlusBase;
    const tauMinusBase = this.trtLambda / Math.max(1e-5, tauPlusBase - 0.5) + 0.5;
    // Clamp omegaMinus slightly above 0.2 for clean acoustic damping at ultra-low nu
    const omegaMinusBase = Math.max(0.22, 1 / tauMinusBase);

    // Mild sponge layer in last 8 columns (non-periodic wind tunnel) absorbs outlet waves
    const spongeStart = W - 9;

    let forceX = 0;
    let forceY = 0;

    // 1. Collision (TRT) + Streaming + Halfway Bounce-Back (with Momentum Exchange!)
    for (let y = 0; y < H; y++) {
      const row = y * W;
      const yUp = y - 1;
      const yDn = y + 1;

      for (let x = 0; x < W; x++) {
        const idx = row + x;
        if (solid[idx]) continue;

        const p0 = f0[idx];
        const p1 = f1[idx];
        const p2 = f2[idx];
        const p3 = f3[idx];
        const p4 = f4[idx];
        const p5 = f5[idx];
        const p6 = f6[idx];
        const p7 = f7[idx];
        const p8 = f8[idx];

        const r = p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8;
        const invR = r > 1e-6 ? 1 / r : 1;
        let vx = (p1 - p3 + p5 - p6 - p7 + p8) * invR;
        let vy = (p2 - p4 + p5 + p6 - p7 - p8) * invR;

        // Apply optional body force (Guo-style velocity shift)
        if (bodyForceX !== 0) {
          vx += 0.5 * bodyForceX * invR;
        }

        // Guard Mach number to prevent numerical blowup near sharp user-drawn corners
        const speed2 = vx * vx + vy * vy;
        if (speed2 > 0.14) {
          const scale = Math.sqrt(0.14 / speed2);
          vx *= scale;
          vy *= scale;
        }

        rho[idx] = r;
        ux[idx] = vx;
        uy[idx] = vy;

        // Outlet sponge viscosity ramp (non-periodic tunnel only)
        let omP = omegaPlusBase;
        let omM = omegaMinusBase;
        if (!periodicX && x >= spongeStart) {
          const s = (x - spongeStart + 1) / 9;
          const nuLocal = nu + 0.14 * s * s;
          const tp = 3 * nuLocal + 0.5;
          omP = 1 / tp;
          omM = Math.max(0.22, 1 / (this.trtLambda / (tp - 0.5) + 0.5));
        }

        const u2 = vx * vx + vy * vy;
        const w0r = (4 / 9) * r;
        const wAr = (1 / 9) * r;
        const wDr = (1 / 36) * r;

        // Rest population (purely symmetric)
        let c0 = p0 - omP * (p0 - w0r * (1 - 1.5 * u2));

        // Pair (1, 3): e = (+1, 0), (-1, 0)
        const s13 = 0.5 * (p1 + p3);
        const a13 = 0.5 * (p1 - p3);
        const eqS13 = wAr * (1 + 4.5 * vx * vx - 1.5 * u2);
        const eqA13 = wAr * (3 * vx);
        const dS13 = omP * (s13 - eqS13);
        const dA13 = omM * (a13 - eqA13);
        let c1 = p1 - dS13 - dA13;
        let c3 = p3 - dS13 + dA13;

        // Pair (2, 4): e = (0, +1), (0, -1)
        const s24 = 0.5 * (p2 + p4);
        const a24 = 0.5 * (p2 - p4);
        const eqS24 = wAr * (1 + 4.5 * vy * vy - 1.5 * u2);
        const eqA24 = wAr * (3 * vy);
        const dS24 = omP * (s24 - eqS24);
        const dA24 = omM * (a24 - eqA24);
        let c2 = p2 - dS24 - dA24;
        let c4 = p4 - dS24 + dA24;

        // Pair (5, 7): e = (+1, +1), (-1, -1)
        const u5 = vx + vy;
        const s57 = 0.5 * (p5 + p7);
        const a57 = 0.5 * (p5 - p7);
        const eqS57 = wDr * (1 + 4.5 * u5 * u5 - 1.5 * u2);
        const eqA57 = wDr * (3 * u5);
        const dS57 = omP * (s57 - eqS57);
        const dA57 = omM * (a57 - eqA57);
        let c5 = p5 - dS57 - dA57;
        let c7 = p7 - dS57 + dA57;

        // Pair (6, 8): e = (-1, +1), (+1, -1)
        const u6 = -vx + vy;
        const s68 = 0.5 * (p6 + p8);
        const a68 = 0.5 * (p6 - p8);
        const eqS68 = wDr * (1 + 4.5 * u6 * u6 - 1.5 * u2);
        const eqA68 = wDr * (3 * u6);
        const dS68 = omP * (s68 - eqS68);
        const dA68 = omM * (a68 - eqA68);
        let c6 = p6 - dS68 - dA68;
        let c8 = p8 - dS68 + dA68;

        // Exact TRT Guo body-force source term: symmetric part uses (1 - 0.5*omP),
        // antisymmetric momentum-injecting part uses (1 - 0.5*omM).
        if (bodyForceX !== 0) {
          const fxS = bodyForceX * (1 - 0.5 * omP);
          const fxA = bodyForceX * (1 - 0.5 * omM);
          // Rest (purely symmetric)
          c0 += (4 / 9) * (-3 * vx) * fxS;
          // Pair (1, 3)
          const s13f = (1 / 9) * (6 * vx) * fxS;
          const a13f = (1 / 9) * 3 * fxA;
          c1 += s13f + a13f;
          c3 += s13f - a13f;
          // Pair (2, 4) (purely symmetric for Fx)
          const s24f = (1 / 9) * (-3 * vx) * fxS;
          c2 += s24f;
          c4 += s24f;
          // Pair (5, 7)
          const s57f = (1 / 36) * (6 * vx) * fxS;
          const a57f = (1 / 36) * (3 + 9 * vy) * fxA;
          c5 += s57f + a57f;
          c7 += s57f - a57f;
          // Pair (6, 8)
          const s68f = (1 / 36) * (6 * vx) * fxS;
          const a68f = (1 / 36) * (-3 - 9 * vy) * fxA;
          c6 += s68f + a68f;
          c8 += s68f - a68f;
        }

        // Stream c0 in place
        g0[idx] = c0;

        // Determine neighbor X coordinates
        const xE = x + 1 < W ? x + 1 : periodicX ? 0 : -1;
        const xW = x - 1 >= 0 ? x - 1 : periodicX ? W - 1 : -1;

        // Direction 1: (+1, 0)
        if (xE >= 0) {
          const nIdx = row + xE;
          if (solid[nIdx]) {
            g3[idx] = c1;
            forceX += 2 * c1;
          } else {
            g1[nIdx] = c1;
          }
        }
        // Direction 3: (-1, 0)
        if (xW >= 0) {
          const nIdx = row + xW;
          if (solid[nIdx]) {
            g1[idx] = c3;
            forceX -= 2 * c3;
          } else {
            g3[nIdx] = c3;
          }
        }
        // Direction 2: (0, +1) South
        if (yDn < H) {
          const nIdx = yDn * W + x;
          if (solid[nIdx]) {
            g4[idx] = c2;
            forceY += 2 * c2;
          } else {
            g2[nIdx] = c2;
          }
        } else {
          // Bottom wall boundary
          g4[idx] = c2;
        }
        // Direction 4: (0, -1) North
        if (yUp >= 0) {
          const nIdx = yUp * W + x;
          if (solid[nIdx]) {
            g2[idx] = c4;
            forceY -= 2 * c4;
          } else {
            g4[nIdx] = c4;
          }
        } else {
          // Top wall boundary
          g2[idx] = c4;
        }
        // Direction 5: (+1, +1) SE
        if (xE >= 0 && yDn < H) {
          const nIdx = yDn * W + xE;
          if (solid[nIdx]) {
            g7[idx] = c5;
            forceX += 2 * c5;
            forceY += 2 * c5;
          } else {
            g5[nIdx] = c5;
          }
        } else if (yDn >= H) {
          // Bottom wall
          if (wallMode === 'slip' && xE >= 0) {
            const nIdx = row + xE;
            if (!solid[nIdx]) g8[nIdx] = c5;
            else g7[idx] = c5;
          } else {
            g7[idx] = c5;
          }
        }
        // Direction 6: (-1, +1) SW
        if (xW >= 0 && yDn < H) {
          const nIdx = yDn * W + xW;
          if (solid[nIdx]) {
            g8[idx] = c6;
            forceX -= 2 * c6;
            forceY += 2 * c6;
          } else {
            g6[nIdx] = c6;
          }
        } else if (yDn >= H) {
          if (wallMode === 'slip' && xW >= 0) {
            const nIdx = row + xW;
            if (!solid[nIdx]) g7[nIdx] = c6;
            else g8[idx] = c6;
          } else {
            g8[idx] = c6;
          }
        }
        // Direction 7: (-1, -1) NW
        if (xW >= 0 && yUp >= 0) {
          const nIdx = yUp * W + xW;
          if (solid[nIdx]) {
            g5[idx] = c7;
            forceX -= 2 * c7;
            forceY -= 2 * c7;
          } else {
            g7[nIdx] = c7;
          }
        } else if (yUp < 0) {
          if (wallMode === 'slip' && xW >= 0) {
            const nIdx = row + xW;
            if (!solid[nIdx]) g6[nIdx] = c7;
            else g5[idx] = c7;
          } else {
            g5[idx] = c7;
          }
        }
        // Direction 8: (+1, -1) NE
        if (xE >= 0 && yUp >= 0) {
          const nIdx = yUp * W + xE;
          if (solid[nIdx]) {
            g6[idx] = c8;
            forceX += 2 * c8;
            forceY -= 2 * c8;
          } else {
            g8[nIdx] = c8;
          }
        } else if (yUp < 0) {
          if (wallMode === 'slip' && xE >= 0) {
            const nIdx = row + xE;
            if (!solid[nIdx]) g5[nIdx] = c8;
            else g6[idx] = c8;
          } else {
            g6[idx] = c8;
          }
        }
      }
    }

    // 2. Inlet (West, x=0) & Outlet (East, x=W-1) Boundary Conditions
    if (!periodicX) {
      let rhoInSum = 0, rhoInCnt = 0;
      let rhoOutSum = 0, rhoOutCnt = 0;
      let fluxIn = 0;

      // Soft acoustic ramp over first 50 steps eliminates t=0 pressure shockwave
      const ramp = this.stepCount < 50 ? 0.35 + 0.65 * (this.stepCount / 50) : 1.0;
      const uTarget = u0 * ramp;

      for (let y = 0; y < H; y++) {
        const idxIn = y * W;
        if (!solid[idxIn]) {
          // Exact Zou-He velocity inlet (u = (uTarget, 0))
          let uIn = uTarget;
          if (wallMode === 'noslip') {
            if (y === 0 || y === H - 1) uIn = 0;
            else if (y === 1 || y === H - 2) uIn = uTarget * 0.6;
          }
          const rIn =
            (g0[idxIn] +
              g2[idxIn] +
              g4[idxIn] +
              2 * (g3[idxIn] + g6[idxIn] + g7[idxIn])) /
            (1 - uIn);
          g1[idxIn] = g3[idxIn] + (2 / 3) * rIn * uIn;
          g5[idxIn] =
            g7[idxIn] - 0.5 * (g2[idxIn] - g4[idxIn]) + (1 / 6) * rIn * uIn;
          g8[idxIn] =
            g6[idxIn] + 0.5 * (g2[idxIn] - g4[idxIn]) + (1 / 6) * rIn * uIn;
          rhoInSum += rIn;
          rhoInCnt++;
          fluxIn += rIn * uIn;
        }

        // East Outlet (x = W - 1): Sommerfeld Characteristic Non-Reflecting BC
        // Matching acoustic impedance Z = rho*cs (rOut = 1 + sqrt(3)*(ux - u0))
        // lets pressure waves & vortices exit with near-zero reflection!
        const idxOut = y * W + (W - 1);
        const idxPrev = idxOut - 1;
        if (!solid[idxOut]) {
          const uPrev = ux[idxPrev];
          const rOut = clamp(1.0 + 1.55 * (uPrev - uTarget), 0.90, 1.12);
          const uOut = clamp(
            -1 +
              (g0[idxOut] +
                g2[idxOut] +
                g4[idxOut] +
                2 * (g1[idxOut] + g5[idxOut] + g8[idxOut])) /
                rOut,
            -0.02,
            0.24
          );
          g3[idxOut] = g1[idxOut] - (2 / 3) * rOut * uOut;
          g7[idxOut] =
            g5[idxOut] + 0.5 * (g2[idxOut] - g4[idxOut]) - (1 / 6) * rOut * uOut;
          g6[idxOut] =
            g8[idxOut] - 0.5 * (g2[idxOut] - g4[idxOut]) - (1 / 6) * rOut * uOut;

          rhoOutSum += rho[idxPrev];
          rhoOutCnt++;
        }
      }

      if (rhoInCnt > 0 && rhoOutCnt > 0) {
        // Pressure p = rho * cs^2 = rho / 3
        const pIn = (rhoInSum / rhoInCnt) / 3;
        const pOut = (rhoOutSum / rhoOutCnt) / 3;
        const rawDp = (pIn - pOut) * 1000; // milli-lattice pressure units
        this.deltaP = this.stepCount < 20 ? rawDp : 0.97 * this.deltaP + 0.03 * rawDp;
        this.inletFlux = fluxIn;
      }
    }

    // 3. Swap population buffers
    this.f = fNext;
    this.fNext = f;
    this.stepCount++;

    // 4. Update aerodynamic lift/drag & Strouhal frequency tracker
    this.dragForce = forceX;
    this.liftForce = -forceY; // Upward lift is -y in screen coordinates
    const qDyn = 0.5 * u0 * u0 * this.refLength;
    if (qDyn > 1e-8) {
      this.cd = this.dragForce / qDyn;
      this.cl = this.liftForce / qDyn;
    } else {
      this.cd = 0;
      this.cl = 0;
    }

    // Smooth C_L slightly for clean oscilloscope trace
    this.clSmooth = 0.90 * this.clSmooth + 0.10 * this.cl;

    // Record oscilloscope sample every histStride steps (covers 2,400 steps)
    if (this.stepCount % this.histStride === 0) {
      this.clHistory[this.histIdx] = this.clSmooth;
      this.cdHistory[this.histIdx] = this.cd;
      this.histIdx = (this.histIdx + 1) % this.historyLen;
      if (this.histFilled < this.historyLen) this.histFilled++;
      if (this.stepCount % 64 === 0) {
        this._estimateStrouhal();
      }
    }

    // 5. Advect passive smoke ribbons every 4 steps with MacCormack (sharp & fast!)
    if (advectSmoke && this.stepCount % 4 === 0) {
      this._advectSmoke(4);
    }
  }

  stepMany(count, opts) {
    for (let i = 0; i < count; i++) {
      this.step(opts);
    }
    this.computeCurl();
  }

  // Compute scalar vorticity (curl = d(uy)/dx - d(ux)/dy)
  computeCurl() {
    const { W, H, ux, uy, curl, solid } = this;
    for (let y = 1; y < H - 1; y++) {
      const row = y * W;
      for (let x = 1; x < W - 1; x++) {
        const idx = row + x;
        if (solid[idx]) {
          curl[idx] = 0;
        } else {
          const duyDx = 0.5 * (uy[idx + 1] - uy[idx - 1]);
          const duxDy = 0.5 * (ux[idx + W] - ux[idx - W]);
          curl[idx] = duyDx - duxDy;
        }
      }
    }
  }

  // Render the field directly into a Uint8ClampedArray (RGBA, length W * H * 4)
  renderToRGBA(pixels, mode = 'hybrid') {
    const { W, H, solid, ux, uy, rho, curl, dyeA, dyeB, u0 } = this;
    const invU = 1 / Math.max(0.03, u0);

    // For Bernoulli Pressure mode, auto-center on live mean fluid density so
    // suction zones (violet/cyan) and stagnation zones (coral/gold) always pop!
    let rhoRef = 1.0;
    if (mode === 'pressure') {
      let sum = 0, cnt = 0;
      for (let i = 0; i < this.N; i += 4) {
        if (!solid[i]) {
          sum += rho[i];
          cnt++;
        }
      }
      if (cnt > 0) rhoRef = sum / cnt;
    }

    for (let y = 0; y < H; y++) {
      const row = y * W;
      for (let x = 0; x < W; x++) {
        const idx = row + x;
        const p = idx * 4;

        if (solid[idx]) {
          // Sleek machined titanium-slate obstacle with rim highlight on exposed edges
          let rim = false;
          if (x > 0 && x < W - 1 && y > 0 && y < H - 1) {
            if (!solid[idx - 1] || !solid[idx - W]) rim = true;
          }
          if (rim) {
            pixels[p] = 148;
            pixels[p + 1] = 163;
            pixels[p + 2] = 184;
          } else {
            pixels[p] = 36;
            pixels[p + 1] = 43;
            pixels[p + 2] = 58;
          }
          pixels[p + 3] = 255;
          continue;
        }

        let r = 8;
        let g = 13;
        let b = 24;

        if (mode === 'hybrid') {
          // Signature view: deep ocean vorticity aurora + crisp glowing dual-color smoke
          const w = clamp(curl[idx] * 28 * (0.105 * invU), -1.4, 1.4);
          const absW = Math.abs(w);
          if (w > 0) {
            // Clockwise vortex -> warm amber/coral
            r += absW * 165;
            g += absW * 68;
            b += absW * 26;
          } else {
            // Counter-clockwise vortex -> electric cyan/teal
            r += absW * 18;
            g += absW * 120;
            b += absW * 185;
          }
          const sA = clamp(dyeA[idx], 0, 1.15);
          const sB = clamp(dyeB[idx], 0, 1.15);
          // Cyan-white top ribbons + warm gold-white bottom ribbons
          r += sA * 125 + sB * 235;
          g += sA * 225 + sB * 180;
          b += sA * 245 + sB * 92;
        } else if (mode === 'smoke') {
          // Classic NASA obsidian smoke tunnel
          const sA = clamp(dyeA[idx], 0, 1.2);
          const sB = clamp(dyeB[idx], 0, 1.2);
          r = 7 + sA * 155 + sB * 245;
          g = 11 + sA * 232 + sB * 195;
          b = 20 + sA * 250 + sB * 110;
        } else if (mode === 'vorticity') {
          // High-contrast scientific diverging curl colormap
          const w = clamp(curl[idx] * 36 * (0.105 * invU), -1, 1);
          if (w >= 0) {
            // Midnight -> Crimson -> Amber -> White-gold
            r = 10 + 245 * Math.pow(w, 0.72);
            g = 14 + 190 * Math.pow(w, 1.25);
            b = 28 + 90 * Math.pow(w, 2.2);
          } else {
            const a = -w;
            // Midnight -> Indigo -> Cyan -> Mint-white
            r = 10 + 110 * Math.pow(a, 1.8);
            g = 14 + 218 * Math.pow(a, 0.95);
            b = 28 + 227 * Math.pow(a, 0.65);
          }
        } else if (mode === 'pressure') {
          // Bernoulli pressure deviation relative to live mean fluid density
          const dp = clamp((rho[idx] - rhoRef) * 140 * (0.105 * invU) * (0.105 * invU), -1, 1);
          if (dp >= 0) {
            // High pressure (stagnation) -> warm coral/gold
            r = 16 + 239 * Math.pow(dp, 0.72);
            g = 22 + 150 * Math.pow(dp, 1.15);
            b = 38 + 45 * dp;
          } else {
            // Low pressure (suction / lift dome!) -> electric violet -> bright cyan
            const a = -dp;
            r = 16 + 115 * Math.pow(a, 1.3);
            g = 22 + 195 * Math.pow(a, 0.9);
            b = 38 + 217 * Math.pow(a, 0.62);
          }
          // Faint smoke trace overlay so flow direction remains readable
          const sm = (dyeA[idx] + dyeB[idx]) * 0.18;
          r += sm * 180;
          g += sm * 190;
          b += sm * 200;
        } else if (mode === 'speed') {
          // Fluid speed |u| / (1.8 * u0) in inferno-teal scale
          const sp = clamp(Math.hypot(ux[idx], uy[idx]) * invU * 0.56, 0, 1);
          if (sp < 0.35) {
            const t = sp / 0.35;
            r = 8 + 42 * t;
            g = 12 + 30 * t;
            b = 28 + 115 * t;
          } else if (sp < 0.72) {
            const t = (sp - 0.35) / 0.37;
            r = 50 + 185 * t;
            g = 42 + 88 * t;
            b = 143 - 65 * t;
          } else {
            const t = (sp - 0.72) / 0.28;
            r = 235 + 20 * t;
            g = 130 + 120 * t;
            b = 78 + 120 * t;
          }
        }

        pixels[p] = r > 255 ? 255 : r < 0 ? 0 : r | 0;
        pixels[p + 1] = g > 255 ? 255 : g < 0 ? 0 : g | 0;
        pixels[p + 2] = b > 255 ? 255 : b < 0 ? 0 : b | 0;
        pixels[p + 3] = 255;
      }
    }
  }
}
