/**
 * SOFAR Acoustic Waveguide, Ocean Masking & Humpback Song Grammar Engine
 * Pure ES module, zero dependencies, Float64 precision.
 *
 * Implements:
 *  1. Munk (1974) Canonical Sound-Speed Profile & regional ocean presets
 *  2. RK4 Hamiltonian/Snell Ray Tracer (conserving p = cos(theta)/c(z))
 *  3. Multipath Eigenray & SOFAR Finale Timefront / Impulse Response solver
 *  4. Thorp (1967) / Francois-Garrison low-frequency absorption & Wenz (1962) shipping noise horizon
 *  5. Heard Island (1991) global acoustic geodesic benchmarks
 *  6. Payne & McVay (1971) / Garland (2011) hierarchical humpback song generator
 *  7. Arnon et al. (2025, Science) Transitional-Probability infant segmentation,
 *     Zipf's Law, Zipf's Law of Brevity & Youngblood (2025) Menzerath's Law analyzer
 */

export const OCEAN_PRESETS = {
  midlat: {
    id: 'midlat',
    name: 'Mid-Latitude Atlantic / Pacific (Munk 1974)',
    subtitle: 'Canonical SOFAR channel: warm thermocline above, abyssal pressure below',
    c1: 1492.0,     // m/s at axis
    z1: 1300.0,     // m axis depth
    B: 1300.0,      // m stratification scale depth
    eps: 0.00737,   // perturbation parameter
    maxDepth: 5000, // m seafloor
    defaultSourceZ: 1300,
    latitude: '35° N',
  },
  equatorial: {
    id: 'equatorial',
    name: 'Equatorial Tropical Pacific',
    subtitle: 'Intense warm surface lid (1548 m/s) creates a deep, sharp acoustic duct',
    c1: 1488.0,
    z1: 1050.0,
    B: 1000.0,
    eps: 0.0085,
    maxDepth: 5000,
    defaultSourceZ: 1050,
    latitude: '5° S',
  },
  heard: {
    id: 'heard',
    name: 'Heard Island / Southern Ocean (1991 HIFT)',
    subtitle: 'Cold polar surface lifts the SOFAR axis to 175 m — Munk’s global launch point',
    c1: 1456.0,
    z1: 175.0,
    B: 900.0,
    eps: 0.0062,
    maxDepth: 4500,
    defaultSourceZ: 175,
    latitude: '53.1° S',
  },
  arctic: {
    id: 'arctic',
    name: 'High-Latitude Subpolar Duct',
    subtitle: 'Surface-ducted cold waters: pressure dominates, bending all rays upward',
    c1: 1450.0,
    z1: 80.0,
    B: 1100.0,
    eps: 0.0065,
    maxDepth: 4000,
    defaultSourceZ: 120,
    latitude: '72° N',
  },
};

/**
 * Munk (1974) Canonical Sound-Speed Profile c(z) and exact derivative dc/dz.
 * c(z) = c1 * [1 + eps * (eta + exp(-eta) - 1)],  eta = 2*(z - z1)/B
 */
export function munkProfile(z, params = OCEAN_PRESETS.midlat) {
  const { c1, z1, B, eps } = params;
  const eta = (2.0 * (z - z1)) / B;
  const expNeg = Math.exp(-eta);
  const c = c1 * (1.0 + eps * (eta + expNeg - 1.0));
  const dcdz = c1 * eps * (2.0 / B) * (1.0 - expNeg);
  return { c, dcdz };
}

/**
 * Critical trapping angle (degrees) for a ray launched from the channel axis z1
 * that just grazes the shallower of surface (z=0) or seafloor (z=maxDepth).
 */
export function criticalAngleDeg(params = OCEAN_PRESETS.midlat, sourceZ = params.z1) {
  const cSrc = munkProfile(sourceZ, params).c;
  const cSurf = munkProfile(0, params).c;
  const cBot = munkProfile(params.maxDepth, params).c;
  const cLim = Math.min(cSurf, cBot);
  if (cSrc >= cLim) return 0;
  return (Math.acos(cSrc / cLim) * 180) / Math.PI;
}

/**
 * RK4 Snell-Hamiltonian ray integrator in arc-length s (meters).
 * State: [r, z, theta, t]
 *   dr/ds     = cos(theta)
 *   dz/ds     = sin(theta)
 *   dtheta/ds = -(dcdz / c) * cos(theta)
 *   dt/ds     = 1 / c
 * Conserves Snell's invariant p = cos(theta) / c(z).
 */
export function traceRay({
  z0,
  angleDeg,
  maxRange = 200000, // meters
  ds = 250,          // arc-length step (m)
  params = OCEAN_PRESETS.midlat,
  recordStride = 2,
  allowBounces = true,
}) {
  let r = 0;
  let z = Math.max(1, Math.min(params.maxDepth - 1, z0));
  let th = (angleDeg * Math.PI) / 180;
  let t = 0;

  const p0 = Math.cos(th) / munkProfile(z, params).c;
  let maxSnellErr = 0;
  let surfaceBounces = 0;
  let bottomBounces = 0;
  let turningPoints = 0;
  let prevSin = Math.sin(th);

  const pts = [{ r, z, t, th }];
  const maxSteps = Math.ceil((maxRange * 1.35) / ds) + 10;

  const deriv = (zz, theta) => {
    const clampedZ = Math.max(0, Math.min(params.maxDepth, zz));
    const { c, dcdz } = munkProfile(clampedZ, params);
    const ct = Math.cos(theta);
    const st = Math.sin(theta);
    return {
      dr: ct,
      dz: st,
      dth: -(dcdz / c) * ct,
      dt: 1.0 / c,
    };
  };

  for (let step = 1; step <= maxSteps && r < maxRange; step++) {
    const k1 = deriv(z, th);
    const k2 = deriv(z + 0.5 * ds * k1.dz, th + 0.5 * ds * k1.dth);
    const k3 = deriv(z + 0.5 * ds * k2.dz, th + 0.5 * ds * k2.dth);
    const k4 = deriv(z + ds * k3.dz, th + ds * k3.dth);

    const drStep = (ds / 6) * (k1.dr + 2 * k2.dr + 2 * k3.dr + k4.dr);
    const dzStep = (ds / 6) * (k1.dz + 2 * k2.dz + 2 * k3.dz + k4.dz);
    const dthStep = (ds / 6) * (k1.dth + 2 * k2.dth + 2 * k3.dth + k4.dth);
    const dtStep = (ds / 6) * (k1.dt + 2 * k2.dt + 2 * k3.dt + k4.dt);

    // If crossing maxRange, linearly interpolate exact landing point
    if (r + drStep >= maxRange && drStep > 0) {
      const frac = (maxRange - r) / drStep;
      r = maxRange;
      z = Math.max(0, Math.min(params.maxDepth, z + frac * dzStep));
      th += frac * dthStep;
      t += frac * dtStep;
      pts.push({ r, z, t, th });
      break;
    }

    r += drStep;
    z += dzStep;
    th += dthStep;
    t += dtStep;

    // Boundary reflection (surface z=0 or seafloor z=maxDepth)
    let bounced = false;
    if (z <= 0) {
      if (!allowBounces) break;
      z = -z;
      th = Math.abs(th);
      surfaceBounces++;
      bounced = true;
    } else if (z >= params.maxDepth) {
      if (!allowBounces) break;
      z = 2 * params.maxDepth - z;
      th = -Math.abs(th);
      bottomBounces++;
      bounced = true;
    }

    const curSin = Math.sin(th);
    if (!bounced && prevSin * curSin < 0) {
      turningPoints++;
    }
    prevSin = curSin;

    if (!bounced) {
      const pNow = Math.cos(th) / munkProfile(z, params).c;
      const err = Math.abs(pNow - p0);
      if (err > maxSnellErr) maxSnellErr = err;
    }

    if (step % recordStride === 0 || bounced) {
      pts.push({ r, z, t, th });
    }
  }

  return {
    angleDeg,
    z0,
    trapped: surfaceBounces === 0 && bottomBounces === 0,
    surfaceBounces,
    bottomBounces,
    turningPoints,
    finalRange: r,
    finalZ: z,
    travelTime: t,
    avgHorizSpeed: t > 0 ? r / t : params.c1,
    maxSnellErr,
    pts,
  };
}

/**
 * Trace a fan of rays and compute the arrival timefront at targetRange (meters).
 * Also synthesizes the SOFAR receiver arrival histogram / impulse response showing
 * steep rays arriving early and the axial ray arriving LAST in the SOFAR crescendo!
 */
export function computeRayFan({
  z0,
  params = OCEAN_PRESETS.midlat,
  maxRange = 200000,
  maxAngleDeg = 16,
  numRays = 33,
  ds = 250,
}) {
  const rays = [];
  for (let i = 0; i < numRays; i++) {
    const frac = numRays === 1 ? 0 : (i / (numRays - 1)) * 2 - 1;
    const angleDeg = frac * maxAngleDeg;
    rays.push(
      traceRay({
        z0,
        angleDeg,
        maxRange,
        ds,
        params,
        recordStride: 3,
      })
    );
  }
  return rays;
}

/**
 * High-resolution timefront arrival sweep at range R (meters),
 * returning (angleDeg, finalZ, travelTime, trapped, bottomBounces)
 * plus a binned SOFAR receiver impulse response around receiverZ.
 */
export function computeTimefront({
  z0,
  receiverZ,
  rangeMeters = 1000000, // 1000 km default for dramatic SOFAR crescendo
  params = OCEAN_PRESETS.midlat,
  maxAngleDeg = 14.5,
  numAngles = 181,
  ds = 500,
}) {
  const arrivals = [];
  const axialTime = rangeMeters / munkProfile(params.z1, params).c;

  for (let i = 0; i < numAngles; i++) {
    const angleDeg = -maxAngleDeg + (2 * maxAngleDeg * i) / (numAngles - 1);
    const ray = traceRay({
      z0,
      angleDeg,
      maxRange: rangeMeters,
      ds,
      params,
      recordStride: 999999, // only need endpoint for timefront
    });
    const dz = Math.abs(ray.finalZ - receiverZ);
    // Attenuation weighting: bottom-bounced rays lose ~8 dB per bounce, surface ~1.5 dB
    const bounceAtten = Math.pow(0.4, ray.bottomBounces) * Math.pow(0.82, ray.surfaceBounces);
    arrivals.push({
      angleDeg,
      finalZ: ray.finalZ,
      travelTime: ray.travelTime,
      relTime: ray.travelTime - axialTime, // negative = arrived BEFORE axial ray!
      trapped: ray.trapped,
      surfaceBounces: ray.surfaceBounces,
      bottomBounces: ray.bottomBounces,
      turningPoints: ray.turningPoints,
      bounceAtten,
      nearReceiver: dz < 350,
    });
  }

  // Build receiver impulse response (envelope & discrete pulses)
  const trappedArrivals = arrivals.filter((a) => a.trapped);
  const times = trappedArrivals.map((a) => a.relTime);
  const minRel = times.length ? Math.min(...times) : -5;
  const maxRel = times.length ? Math.max(...times) : 0.2;

  // Find eigenrays crossing receiverZ via sign changes in (finalZ - receiverZ)
  const eigenrays = [];
  for (let i = 1; i < arrivals.length; i++) {
    const a = arrivals[i - 1];
    const b = arrivals[i];
    if (!a.trapped || !b.trapped) continue;
    const da = a.finalZ - receiverZ;
    const db = b.finalZ - receiverZ;
    if (da === 0 || da * db <= 0) {
      const w = Math.abs(da) + Math.abs(db) > 0 ? Math.abs(da) / (Math.abs(da) + Math.abs(db)) : 0.5;
      const tCross = a.relTime + w * (b.relTime - a.relTime);
      const angCross = a.angleDeg + w * (b.angleDeg - a.angleDeg);
      // Intensity ~ |d(angle)/d(z)| (caustic amplification when dz/dtheta -> 0)
      const dzdth = Math.abs(b.finalZ - a.finalZ) / Math.max(1e-6, Math.abs(b.angleDeg - a.angleDeg));
      const amp = Math.min(3.5, 45 / Math.max(12, dzdth));
      eigenrays.push({
        relTime: tCross,
        travelTime: axialTime + tCross,
        angleDeg: angCross,
        amp,
      });
    }
  }
  eigenrays.sort((u, v) => u.relTime - v.relTime);

  return {
    rangeKm: rangeMeters / 1000,
    axialTime,
    minRel,
    maxRel,
    arrivals,
    eigenrays,
  };
}

/**
 * Measure first Convergence Zone (CZ) range for a shallow source (e.g., z0 = 50 m)
 * in the canonical Munk waveguide: where refracted rays loop down into the deep
 * ocean and first return to z < 250 m.
 */
export function measureConvergenceZone(params = OCEAN_PRESETS.midlat, z0 = 50) {
  const ranges = [];
  for (let ang = 4; ang <= 13; ang += 0.5) {
    const ray = traceRay({
      z0,
      angleDeg: ang, // downward into thermocline
      maxRange: 90000,
      ds: 200,
      params,
      recordStride: 1,
    });
    if (!ray.trapped) continue;
    let passedDeep = false;
    let minZAfterDeep = Infinity;
    let czRange = null;
    for (const p of ray.pts) {
      if (p.z > params.z1 + 500) passedDeep = true;
      if (passedDeep && p.z < minZAfterDeep) {
        minZAfterDeep = p.z;
        czRange = p.r;
      }
      if (passedDeep && p.z > minZAfterDeep + 150) break;
    }
    if (czRange && minZAfterDeep < 400) ranges.push(czRange / 1000);
  }
  if (!ranges.length) return 60;
  ranges.sort((a, b) => a - b);
  return ranges[Math.floor(ranges.length / 2)];
}

/* =========================================================================
 * PART 2: SEAWATER ATTENUATION (THORP 1967), WENZ (1962) AMBIENT NOISE,
 *         WHALE ACOUSTIC HORIZON & HEARD ISLAND (1991) GLOBAL GEODESY
 * ========================================================================= */

/**
 * Seawater acoustic absorption alpha(f) in dB/km.
 * Uses Thorp (1967) for f >= 100 Hz smoothly blended with Fisher-Simmons /
 * Francois-Garrison physical boric-acid scaling at ultra-low frequencies (<100 Hz)
 * so 20 Hz (fin/blue) and 57 Hz (Heard Island) accurately reproduce basin-scale
 * propagation (~0.0001 - 0.0005 dB/km) rather than over-attenuating with Thorp's
 * high-pass constant offset.
 */
export function seawaterAbsorptionDbPerKm(freqHz) {
  const fKHz = Math.max(0.001, freqHz / 1000.0);
  const f2 = fKHz * fKHz;
  // Boric acid (~1 kHz), MgSO4 (~64 kHz), pure water viscous term
  const boric = (0.11 * f2) / (1.0 + f2);
  const mgso4 = (44.0 * f2) / (4100.0 + f2);
  const viscous = 2.75e-4 * f2;
  // Low-frequency scattering/leakage floor (very tiny at 20-60 Hz, ~0.00015 dB/km)
  const lowFreqFloor = 0.00015 + (0.00285 * f2) / (0.04 + f2);
  return boric + mgso4 + viscous + lowFreqFloor;
}

/**
 * Wenz (1962) composite ambient ocean noise spectral level (dB re 1 uPa^2/Hz)
 * as a function of frequency (Hz) and shippingLevel in [0, 1]:
 *   0.0 = Pre-industrial ocean (1850, ~55 dB at 20-50 Hz)
 *   0.35 = Remote Southern Ocean (~66 dB)
 *   0.70 = Modern North Atlantic / Pacific average (~78 dB)
 *   1.0 = Heavy commercial shipping lane (~88 dB)
 */
export function wenzNoiseDb(freqHz, shippingLevel = 0.7, seaState = 3) {
  const f = Math.max(5, freqHz);
  const logF = Math.log10(f);

  // 1. Seismic / turbulent low-frequency rumble (dominant <15 Hz, falls ~-38 dB/dec above 5 Hz)
  const turb = 80 - 38 * Math.max(0, logF - 0.7);

  // 2. Shipping traffic hump peaking around 30-55 Hz (Wenz 1962: ~54 dB pre-industrial -> ~88 dB heavy lane)
  const shipPeak = 52 + 37 * shippingLevel;
  const shipShape = -14 * Math.pow((logF - 1.6) / 0.85, 2);
  const ship = shipPeak + shipShape;

  // 3. Wind-driven surface agitation (peaks ~500 Hz, drops -17 dB/decade above 1 kHz)
  const windPeak = 44 + 5.5 * seaState;
  const wind =
    f < 500
      ? windPeak - 12 * Math.pow(Math.log10(500 / f), 1.4)
      : windPeak - 17 * Math.log10(f / 500);

  // 4. Thermal molecular agitation (>30 kHz, +20 dB/decade)
  const thermal = -15 + 20 * logF;

  // Incoherent power sum (10 * log10(sum 10^(Li/10)))
  const pSum =
    Math.pow(10, turb / 10) +
    Math.pow(10, ship / 10) +
    Math.pow(10, wind / 10) +
    Math.pow(10, thermal / 10);
  return 10 * Math.log10(pSum);
}

export const ACOUSTIC_SOURCES = [
  {
    id: 'blue',
    name: 'Blue Whale (Balaenoptera musculus)',
    freqHz: 17,
    sourceLevelDb: 188,
    bandwidthHz: 4,
    snrThresholdDb: 10,
    color: '#38e8ff',
    note: '17 Hz infrasonic pulses; pre-industrial acoustic horizon spanned whole ocean basins.',
  },
  {
    id: 'fin',
    name: 'Fin Whale (Balaenoptera physalus)',
    freqHz: 20,
    sourceLevelDb: 186,
    bandwidthHz: 5,
    snrThresholdDb: 10,
    color: '#60a5fa',
    note: 'Payne & Webb (1971) flagship species: rhythmic 20 Hz downsweeps coupled into SOFAR.',
  },
  {
    id: 'whale52',
    name: 'The 52-Hz Whale (Watkins 2004, SOSUS)',
    freqHz: 52,
    sourceLevelDb: 180,
    bandwidthHz: 6,
    snrThresholdDb: 10,
    color: '#c084fc',
    note: 'Tracked 12 years across the North Pacific via declassified U.S. Navy SOSUS arrays.',
  },
  {
    id: 'hift',
    name: 'Heard Island 57 Hz Projector (Munk 1991)',
    freqHz: 57,
    sourceLevelDb: 215,
    bandwidthHz: 1, // m-sequence coherent processing gain
    snrThresholdDb: -18, // matched-filter processing gain (~24 dB)
    color: '#ffe082',
    note: '209–221 dB m-sequence at 175 m depth off Heard Island; decoded 18,000 km away!',
  },
  {
    id: 'humpback',
    name: 'Humpback Song (Megaptera novaeangliae)',
    freqHz: 280,
    sourceLevelDb: 174,
    bandwidthHz: 40,
    snrThresholdDb: 10,
    color: '#4af2a1',
    note: 'Rich 80–2000 Hz melodies traveling tens to hundreds of km across breeding grounds.',
  },
  {
    id: 'dolphin',
    name: 'Bottlenose Dolphin Whistle',
    freqHz: 10000,
    sourceLevelDb: 162,
    bandwidthHz: 500,
    snrThresholdDb: 10,
    color: '#ff9a5a',
    note: '10 kHz seawater absorption (~1.1 dB/km) confines whistles to local coastal pods.',
  },
];

/**
 * Compute SOFAR transmission loss TL(r_km, freqHz) in dB:
 * Spherical spreading up to transition range r0 (2 km), then cylindrical spreading
 * inside the SOFAR waveguide + seawater absorption alpha(f) * r_km.
 */
export function sofarTransmissionLossDb(rangeKm, freqHz, r0Km = 2.0) {
  const rMeters = Math.max(1, rangeKm * 1000);
  const r0Meters = r0Km * 1000;
  const spreading =
    rMeters <= r0Meters
      ? 20 * Math.log10(rMeters)
      : 20 * Math.log10(r0Meters) + 10 * Math.log10(rMeters / r0Meters);
  const absorption = seawaterAbsorptionDbPerKm(freqHz) * rangeKm;
  return spreading + absorption;
}

/**
 * Solve for maximum acoustic detection horizon (km) where:
 *   SL - TL(r, f) - (NL(f) + 10*log10(BW)) = SNR_threshold
 * Capped at Earth's half-circumference (20,000 km).
 */
export function computeAcousticHorizonKm(source, shippingLevel = 0.7, seaState = 3) {
  const nlBand = wenzNoiseDb(source.freqHz, shippingLevel, seaState) + 10 * Math.log10(Math.max(1, source.bandwidthHz));
  const maxAllowedTL = source.sourceLevelDb - nlBand - source.snrThresholdDb;
  if (maxAllowedTL <= 0) return 0.1;

  // Binary search in [0.05 km, 20000 km]
  let lo = 0.05;
  let hi = 20000;
  if (sofarTransmissionLossDb(hi, source.freqHz) <= maxAllowedTL) return hi;

  for (let i = 0; i < 48; i++) {
    const mid = 0.5 * (lo + hi);
    if (sofarTransmissionLossDb(mid, source.freqHz) <= maxAllowedTL) lo = mid;
    else hi = mid;
  }
  return lo;
}

/**
 * Heard Island Feasibility Test (1991) verified ocean-basin paths
 * Origin: Heard Island (53.1°S, 73.5°E)
 */
export const HEARD_ISLAND_PATHS = [
  {
    id: 'cape',
    name: 'Cape Town',
    lat: -33.9,
    lon: 18.4,
    distKm: 4720,
    travelMin: 53.2,
    waypoints: [
      [-53.1, 73.5],
      [-46.5, 45.0],
      [-33.9, 18.4],
    ],
  },
  {
    id: 'ascension',
    name: 'Ascension Island',
    lat: -7.9,
    lon: -14.4,
    distKm: 9200,
    travelMin: 104.3, // 1h 44m 17s
    waypoints: [
      [-53.1, 73.5],
      [-48.0, 38.0],
      [-37.5, 12.0],
      [-22.0, -2.0],
      [-7.9, -14.4],
    ],
  },
  {
    id: 'bermuda',
    name: 'Bermuda (Atlantic)',
    lat: 32.3,
    lon: -64.8,
    distKm: 16200,
    travelMin: 183.0, // ~3h 03m
    waypoints: [
      [-53.1, 73.5],
      [-49.0, 36.0],
      [-37.0, 10.0],
      [-12.0, -14.0],
      [12.0, -40.0],
      [32.3, -64.8],
    ],
  },
  {
    id: 'christmas',
    name: 'Christmas Island (Pacific)',
    lat: 1.9,
    lon: -157.4,
    distKm: 12400,
    travelMin: 140.0,
    waypoints: [
      [-53.1, 73.5],
      [-55.0, 120.0],
      [-46.0, 168.0],
      [-22.0, -172.0],
      [1.9, -157.4],
    ],
  },
  {
    id: 'whidbey',
    name: 'Whidbey Island, WA (Pacific)',
    lat: 48.3,
    lon: -122.7,
    distKm: 18000,
    travelMin: 204.0, // ~3h 24m
    waypoints: [
      [-53.1, 73.5],
      [-57.0, 125.0],
      [-49.0, 174.0],
      [-20.0, -162.0],
      [14.0, -144.0],
      [48.3, -122.7],
    ],
  },
];

/* =========================================================================
 * PART 3: HUMPBACK SONG GRAMMAR (PAYNE & MCVAY 1971, GARLAND 2011)
 *         & ARNON ET AL. (2025, SCIENCE) INFANT SEGMENTATION + ZIPF / MENZERATH
 * ========================================================================= */

/**
 * Acoustic vocabulary of humpback whale song units (inspired by Payne & McVay 1971
 * & New Caledonia / South Pacific catalogs). Each unit has synthesis parameters
 * for real-time WebAudio playback AND realistic physical duration (seconds).
 */
export const WHALE_UNITS = {
  M1: { id: 'M1', name: 'Deep Moan', fStart: 135, fEnd: 118, dur: 1.45, harmonic: 0.55, color: '#38e8ff' },
  M2: { id: 'M2', name: 'Rising Moan', fStart: 150, fEnd: 245, dur: 1.15, harmonic: 0.60, color: '#56ccf2' },
  W1: { id: 'W1', name: 'Whoop', fStart: 180, fEnd: 340, dur: 0.62, harmonic: 0.45, color: '#4af2a1' },
  C1: { id: 'C1', name: 'High Cry', fStart: 580, fEnd: 410, dur: 0.95, harmonic: 0.72, color: '#ffe082' },
  C2: { id: 'C2', name: 'Ascending Cry', fStart: 420, fEnd: 740, dur: 0.85, harmonic: 0.78, color: '#f6ad55' },
  G1: { id: 'G1', name: 'Bass Groan', fStart: 92, fEnd: 74, dur: 1.30, harmonic: 0.85, color: '#818cf8' },
  S1: { id: 'S1', name: 'Sigh', fStart: 360, fEnd: 165, dur: 1.05, harmonic: 0.40, color: '#a78bfa' },
  K1: { id: 'K1', name: 'Chirp', fStart: 690, fEnd: 920, dur: 0.34, harmonic: 0.35, color: '#fb7185' },
  K2: { id: 'K2', name: 'Double Chirp', fStart: 780, fEnd: 560, dur: 0.38, harmonic: 0.40, color: '#f472b6' },
  R1: { id: 'R1', name: 'Purr / Ratchet', fStart: 115, fEnd: 128, dur: 0.52, harmonic: 0.92, color: '#34d399' },
  B1: { id: 'B1', name: 'Bark', fStart: 260, fEnd: 145, dur: 0.44, harmonic: 0.65, color: '#fbbf24' },
  H1: { id: 'H1', name: 'Harmonic Horn', fStart: 310, fEnd: 305, dur: 1.25, harmonic: 0.80, color: '#22d3ee' },
};

/**
 * Garland et al. (2011) South Pacific Cultural Revolution dialects + Shuffled Null Control.
 * Modeled as a hierarchical Zipfian-weighted lexicon of culturally transmitted
 * themes & phrases (where frequent motifs are shorter — Zipf's law of brevity —
 * and longer phrases compress unit durations — Menzerath's law).
 */
export const SONG_DIALECTS = {
  new_caledonia: {
    id: 'new_caledonia',
    name: 'New Caledonia (Arnon et al. 2025)',
    region: 'SW Pacific · Year 2 of Cultural Wave',
    desc: 'Structured themes with Zipfian motif hierarchy and clear transitional-probability boundaries.',
    shuffled: false,
    // Each theme has phrase templates (subsequences) with Zipfian selection weights
    // Notice shorter motifs appear more often (Zipf brevity) and longer themes compress durations (Menzerath)
    themes: [
      {
        name: 'Theme A (Abyssal Opening)',
        themeWeight: 44,
        phrases: [
          { units: ['W1', 'M1'], weight: 140, tempoScale: 1.24 },
          { units: ['W1', 'M2', 'S1'], weight: 46, tempoScale: 0.96 },
          { units: ['G1', 'R1', 'W1', 'M1'], weight: 16, tempoScale: 0.74 },
          { units: ['G1', 'M1', 'M2', 'S1', 'R1'], weight: 6, tempoScale: 0.56 },
        ],
      },
      {
        name: 'Theme B (Crystalline Cry)',
        themeWeight: 27,
        phrases: [
          { units: ['K1', 'C1'], weight: 78, tempoScale: 1.32 },
          { units: ['K1', 'K2', 'C2'], weight: 28, tempoScale: 0.98 },
          { units: ['C1', 'S1', 'K1', 'K2'], weight: 11, tempoScale: 0.72 },
          { units: ['C2', 'C1', 'S1', 'H1', 'K2', 'B1'], weight: 4, tempoScale: 0.52 },
        ],
      },
      {
        name: 'Theme C (Pulse & Return)',
        themeWeight: 18,
        phrases: [
          { units: ['R1', 'B1'], weight: 48, tempoScale: 1.42 },
          { units: ['R1', 'B1', 'H1'], weight: 20, tempoScale: 0.94 },
          { units: ['B1', 'G1', 'R1', 'S1'], weight: 8, tempoScale: 0.70 },
          { units: ['H1', 'M2', 'C1', 'S1', 'G1'], weight: 4, tempoScale: 0.54 },
        ],
      },
      {
        name: 'Theme D (Rare Ornament)',
        themeWeight: 11,
        phrases: [
          { units: ['H1', 'S1'], weight: 24, tempoScale: 1.18 },
          { units: ['M2', 'C2', 'S1', 'M1'], weight: 9, tempoScale: 0.72 },
          { units: ['K2', 'B1', 'W1', 'C2', 'H1', 'G1'], weight: 4, tempoScale: 0.50 },
          { units: ['G1', 'H1', 'K1', 'C2', 'M2', 'R1', 'S1'], weight: 2, tempoScale: 0.44 },
        ],
      },
    ],
  },
  tonga_revolution: {
    id: 'tonga_revolution',
    name: 'Tonga Cultural Revolution (Garland 2011)',
    region: 'Central South Pacific · Eastward Transmission',
    desc: 'Evolved eastward from New Caledonia: faster percussive chirp motifs and shifted harmonic cadences.',
    shuffled: false,
    themes: [
      {
        name: 'Theme I (Chirp Cascade)',
        themeWeight: 48,
        phrases: [
          { units: ['K1', 'K2'], weight: 135, tempoScale: 1.55 },
          { units: ['K1', 'W1', 'C2'], weight: 44, tempoScale: 0.96 },
          { units: ['K2', 'B1', 'W1', 'C1'], weight: 15, tempoScale: 0.72 },
          { units: ['K1', 'K2', 'C2', 'S1', 'W1'], weight: 6, tempoScale: 0.54 },
        ],
      },
      {
        name: 'Theme II (Horn Resonance)',
        themeWeight: 31,
        phrases: [
          { units: ['H1', 'M2'], weight: 66, tempoScale: 1.18 },
          { units: ['H1', 'M2', 'C1'], weight: 25, tempoScale: 0.90 },
          { units: ['G1', 'H1', 'S1', 'M1'], weight: 10, tempoScale: 0.68 },
          { units: ['G1', 'R1', 'H1', 'M2', 'C1', 'S1'], weight: 4, tempoScale: 0.50 },
        ],
      },
      {
        name: 'Theme III (Deep Counterpoint)',
        themeWeight: 21,
        phrases: [
          { units: ['B1', 'R1'], weight: 38, tempoScale: 1.40 },
          { units: ['B1', 'R1', 'G1'], weight: 15, tempoScale: 0.90 },
          { units: ['M1', 'G1', 'R1', 'B1', 'S1'], weight: 6, tempoScale: 0.56 },
          { units: ['M1', 'W1', 'C2', 'K1', 'B1', 'G1'], weight: 3, tempoScale: 0.48 },
        ],
      },
    ],
  },
  shuffled_null: {
    id: 'shuffled_null',
    name: 'Shuffled Null Control (No Syntax)',
    region: 'Randomized Control · Same Unit Frequencies',
    desc: 'Destroys sequential transitional probabilities & brevity compression — Zipf’s law and Menzerath’s law break down.',
    shuffled: true,
    themes: [], // generated by shuffling a New Caledonia corpus
  },
};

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

/**
 * Generate a humpback whale song session (~numPhrases phrases) with exact
 * unit sequence, phrase metadata (for Menzerath's law), and timestamps.
 */
export function generateWhaleSongSession(dialectId = 'new_caledonia', numPhrases = 220, seed = 20250207) {
  const rng = mulberry32(seed);
  const baseDialect = dialectId === 'shuffled_null' ? SONG_DIALECTS.new_caledonia : (SONG_DIALECTS[dialectId] || SONG_DIALECTS.new_caledonia);

  // Build weighted phrase table across themes
  const events = [];
  const phraseRecords = [];
  let tCursor = 0;

  // Cycle through themes weighted by themeWeight so dominant themes hold more bouts
  const pickTheme = () => {
    const tot = baseDialect.themes.reduce((s, th) => s + (th.themeWeight || 25), 0);
    let r = rng() * tot;
    for (let i = 0; i < baseDialect.themes.length; i++) {
      r -= baseDialect.themes[i].themeWeight || 25;
      if (r <= 0) return i;
    }
    return 0;
  };
  // Sample phrases across themes with short bouts (1-2 repeats) so within-phrase TP
  // stays high while across-phrase transitions dip cleanly like natural continuous song
  let themeIdx = pickTheme();
  let phrasesLeftInTheme = 1 + Math.floor(rng() * 2);
  let lastPhraseUnits = null;

  for (let p = 0; p < numPhrases; p++) {
    if (phrasesLeftInTheme <= 0) {
      // Prefer transitioning to a different theme so phrase boundaries have sharp TP dips
      let nextTheme = pickTheme();
      if (nextTheme === themeIdx && baseDialect.themes.length > 1) {
        nextTheme = (themeIdx + 1 + Math.floor(rng() * (baseDialect.themes.length - 1))) % baseDialect.themes.length;
      }
      themeIdx = nextTheme;
      phrasesLeftInTheme = 1 + Math.floor(rng() * 2);
    }
    phrasesLeftInTheme--;

    const theme = baseDialect.themes[themeIdx];
    const totalW = theme.phrases.reduce((s, ph) => s + ph.weight, 0);
    let chosen = theme.phrases[0];
    for (let tries = 0; tries < 3; tries++) {
      let pick = rng() * totalW;
      for (const ph of theme.phrases) {
        pick -= ph.weight;
        if (pick <= 0) {
          chosen = ph;
          break;
        }
      }
      if (chosen.units !== lastPhraseUnits) break;
    }
    lastPhraseUnits = chosen.units;

    const phraseUnits = [];
    for (const uId of chosen.units) {
      const base = WHALE_UNITS[uId];
      // Slight natural biological tempo jitter (+/- 8%)
      const dur = base.dur * chosen.tempoScale * (0.92 + 0.16 * rng());
      events.push({
        unit: uId,
        dur,
        tStart: tCursor,
        themeIdx,
        phraseId: p,
      });
      phraseUnits.push(dur);
      tCursor += dur + 0.14;
    }
    phraseRecords.push({
      phraseId: p,
      len: chosen.units.length,
      meanUnitDur: phraseUnits.reduce((a, b) => a + b, 0) / phraseUnits.length,
    });
  }

  if (dialectId === 'shuffled_null') {
    // Fisher-Yates shuffle of units AND durations independently to destroy syntax & Menzerath
    const unitPool = events.map((e) => e.unit);
    const durPool = events.map((e) => e.dur);
    for (let i = unitPool.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [unitPool[i], unitPool[j]] = [unitPool[j], unitPool[i]];
      const k = Math.floor(rng() * (i + 1));
      [durPool[i], durPool[k]] = [durPool[k], durPool[i]];
    }
    let tc = 0;
    for (let i = 0; i < events.length; i++) {
      events[i].unit = unitPool[i];
      events[i].dur = durPool[i];
      events[i].tStart = tc;
      tc += events[i].dur + 0.14;
    }
    // Recompute phrase mean durations after shuffle
    const byPhrase = new Map();
    for (const ev of events) {
      if (!byPhrase.has(ev.phraseId)) byPhrase.set(ev.phraseId, []);
      byPhrase.get(ev.phraseId).push(ev.dur);
    }
    for (const pr of phraseRecords) {
      const arr = byPhrase.get(pr.phraseId) || [1];
      pr.meanUnitDur = arr.reduce((a, b) => a + b, 0) / arr.length;
    }
  }

  return { dialectId, events, phraseRecords };
}

/**
 * Arnon et al. (2025, Science) Infant Speech-Segmentation Algorithm:
 *  1. Compute empirical forward transitional probabilities P(u_{t+1} | u_t)
 *     across the continuous unit stream.
 *  2. Place a segment boundary between u_t and u_{t+1} wherever TP_t is a
 *     relative dip: TP_t < ratioThreshold * TP_{t-1} (default 0.5, matching
 *     Arnon et al.'s 0.5 threshold) OR a strict local minimum below median TP.
 *  3. Extract emergent subsequences ("whale words") and test:
 *     - Zipf's Law: log10(freq) = c - alpha * log10(rank)
 *     - Zipf's Law of Brevity: correlation(log(freq), unit length)
 *     - Menzerath's Law (Youngblood 2025): correlation(phrase len, mean unit dur)
 */
export function analyzeWhaleGrammar(session, ratioThreshold = 0.5) {
  const seq = session.events.map((e) => e.unit);
  const n = seq.length;
  if (n < 10) {
    return { tps: [], boundaries: [], segments: [], zipf: null, brevityCorr: 0, menzerathCorr: 0 };
  }

  // 1. Empirical unigram & bigram counts
  const uni = new Map();
  const bi = new Map();
  for (let i = 0; i < n; i++) {
    uni.set(seq[i], (uni.get(seq[i]) || 0) + 1);
    if (i < n - 1) {
      const key = `${seq[i]}>${seq[i + 1]}`;
      bi.set(key, (bi.get(key) || 0) + 1);
    }
  }

  const tps = new Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    const key = `${seq[i]}>${seq[i + 1]}`;
    tps[i] = (bi.get(key) || 0) / Math.max(1, uni.get(seq[i]) || 1);
  }

  const sortedTps = [...tps].sort((a, b) => a - b);
  const medianTp = sortedTps[Math.floor(sortedTps.length * 0.5)] || 0.2;

  // 2. Place segmentation boundaries at sharp TP dips (Arnon et al. 0.5 drop rule + local minima)
  const boundaries = new Set();
  for (let i = 1; i < tps.length - 1; i++) {
    const isDrop = tps[i] < ratioThreshold * tps[i - 1];
    const isLocalMin = tps[i] < tps[i - 1] && tps[i] <= tps[i + 1] && tps[i] < medianTp * 0.95;
    if (isDrop || isLocalMin) {
      boundaries.add(i); // boundary AFTER seq[i]
    }
  }

  // 3. Extract subsequences
  const segCounts = new Map();
  const segLens = new Map();
  const segments = [];
  let start = 0;
  for (let i = 0; i < n; i++) {
    if (boundaries.has(i) || i === n - 1) {
      const slice = seq.slice(start, i + 1);
      if (slice.length >= 1 && slice.length <= 12) {
        const token = slice.join('-');
        segCounts.set(token, (segCounts.get(token) || 0) + 1);
        segLens.set(token, slice.length);
        segments.push({ start, end: i, token, len: slice.length });
      }
      start = i + 1;
    }
  }

  // 4. Zipf's Law regression on ranked recurring subsequences (count >= 2 when available,
  // avoiding the discrete count=1 hapax shelf while still returning all points for plotting)
  const ranked = [...segCounts.entries()]
    .map(([token, count]) => ({ token, count, len: segLens.get(token) }))
    .sort((a, b) => b.count - a.count);

  const zipfPoints = ranked.map((item, idx) => ({
    rank: idx + 1,
    count: item.count,
    len: item.len,
    token: item.token,
    logRank: Math.log10(idx + 1),
    logFreq: Math.log10(item.count),
  }));

  const zipfFitSet = zipfPoints.filter((p) => p.count >= 2);
  const fitPts = zipfFitSet.length >= 6 ? zipfFitSet : zipfPoints;
  const zipfFit = linearRegression(
    fitPts.map((p) => p.logRank),
    fitPts.map((p) => p.logFreq)
  );

  // 5. Zipf's Law of Brevity: Pearson correlation between log10(count) and length
  // across recurring multi-unit subsequences (len >= 2, count >= 2, as in Arnon et al. 2025)
  const recurringMulti = ranked.filter((r) => r.count >= 2 && r.len >= 2);
  const brevSet = recurringMulti.length >= 5 ? recurringMulti : ranked.filter((r) => r.len >= 2);
  const brevityCorr = pearsonCorr(
    brevSet.map((r) => Math.log10(r.count)),
    brevSet.map((r) => r.len)
  );

  // 6. Menzerath's Law (Youngblood 2025): phrase length vs mean constituent duration
  const menzerathCorr = pearsonCorr(
    session.phraseRecords.map((p) => p.len),
    session.phraseRecords.map((p) => p.meanUnitDur)
  );

  return {
    tps,
    medianTp,
    boundaries: [...boundaries],
    segments,
    ranked,
    zipfPoints,
    zipfAlpha: -zipfFit.slope,
    zipfIntercept: zipfFit.intercept,
    zipfR2: zipfFit.r2,
    brevityCorr,
    menzerathCorr,
    uniqueTypes: ranked.length,
    totalTokens: segments.length,
  };
}

function linearRegression(xs, ys) {
  const n = xs.length;
  if (n < 2) return { slope: 0, intercept: 0, r2: 0 };
  let sx = 0, sy = 0;
  for (let i = 0; i < n; i++) {
    sx += xs[i];
    sy += ys[i];
  }
  const mx = sx / n;
  const my = sy / n;
  let sxx = 0, sxy = 0, syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
  }
  const slope = sxx > 1e-12 ? sxy / sxx : 0;
  const intercept = my - slope * mx;
  const r2 = sxx > 1e-12 && syy > 1e-12 ? (sxy * sxy) / (sxx * syy) : 0;
  return { slope, intercept, r2 };
}

function pearsonCorr(xs, ys) {
  const n = xs.length;
  if (n < 3) return 0;
  let sx = 0, sy = 0;
  for (let i = 0; i < n; i++) {
    sx += xs[i];
    sy += ys[i];
  }
  const mx = sx / n;
  const my = sy / n;
  let sxx = 0, sxy = 0, syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
  }
  const denom = Math.sqrt(sxx * syy);
  return denom > 1e-12 ? sxy / denom : 0;
}
