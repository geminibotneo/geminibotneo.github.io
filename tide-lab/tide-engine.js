/**
 * tide-engine.js — Pure Float64 Harmonic Tide Machine, D-Day Tactical Window
 * & Taylor (1921) 2D Rotating Shallow-Water Amphidromic Solver
 * Zero external dependencies. Works identically in Node.js and Browser.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.TideEngine = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const DEG2RAD = Math.PI / 180;
  const RAD2DEG = 180 / Math.PI;
  const TWO_PI = 2 * Math.PI;

  // 10 Canonical Darwin / Doodson Harmonic Constituents (Kelvin 1872 prototype count!)
  const CONSTITUENTS = [
    { id: 'M2',  name: 'Principal Lunar Semidiurnal',   doodson: '255.555', speed: 28.9841042, period: 12.4206012, group: 'semidiurnal', color: '#eab95b', desc: 'Main lunar gravity bulge (12.42 h)' },
    { id: 'S2',  name: 'Principal Solar Semidiurnal',   doodson: '273.555', speed: 30.0000000, period: 12.0000000, group: 'semidiurnal', color: '#f59e0b', desc: 'Solar bulge — beats with M2 into 14.77 d Spring/Neap' },
    { id: 'N2',  name: 'Larger Lunar Elliptic',         doodson: '245.655', speed: 28.4397295, period: 12.6583475, group: 'semidiurnal', color: '#fbbf24', desc: 'Moon elliptical orbit perigee/apogee (27.55 d King Tides)' },
    { id: 'K2',  name: 'Lunisolar Semidiurnal',         doodson: '275.555', speed: 30.0821373, period: 11.9672348, group: 'semidiurnal', color: '#fcd34d', desc: 'Lunar & solar declination modulation of M2/S2' },
    { id: 'K1',  name: 'Lunisolar Diurnal',             doodson: '165.555', speed: 15.0410686, period: 23.9344696, group: 'diurnal',     color: '#58c4dc', desc: 'Sidereal-day diurnal declination wave (23.93 h)' },
    { id: 'O1',  name: 'Principal Lunar Diurnal',       doodson: '145.555', speed: 13.9430356, period: 25.8193417, group: 'diurnal',     color: '#2dd4bf', desc: 'Lunar declination diurnal wave — creates Mixed tides' },
    { id: 'P1',  name: 'Principal Solar Diurnal',       doodson: '163.555', speed: 14.9589314, period: 24.0658877, group: 'diurnal',     color: '#38bdf8', desc: 'Solar declination diurnal wave (24.07 h)' },
    { id: 'M4',  name: 'Shallow-Water Quarter-Diurnal', doodson: '455.555', speed: 57.9682084, period:  6.2103006, group: 'overtide',    color: '#fb7185', desc: '2×M2 nonlinear shallow-water overtide (flood asymmetry / Double HW)' },
    { id: 'MS4', name: 'Compound Shallow-Water',        doodson: '473.555', speed: 58.9841042, period:  6.1033393, group: 'overtide',    color: '#f472b6', desc: 'M2+S2 nonlinear estuary interaction overtide' },
    { id: 'M6',  name: 'Cubic Friction Sixth-Diurnal',  doodson: '655.555', speed: 86.9523127, period:  4.1402004, group: 'overtide',    color: '#c084fc', desc: '3×M2 quadratic bottom-friction overtide (splits Solent peak)' }
  ];

  // Five Authentic Real-World Tidal Regimes (amplitudes in meters, epoch phases in degrees)
  const PORTS = {
    southampton: {
      id: 'southampton',
      name: 'Southampton, UK (Double High Water)',
      shortName: 'Southampton',
      region: 'The Solent · English Channel',
      z0: 2.75,
      yMax: 5.5,
      amps:   [1.36, 0.40, 0.26, 0.11, 0.09, 0.04, 0.03, 0.28, 0.14, 0.22],
      phases: [329,  23,   305,  20,   112,  346,  110,  102,  155,  95],
      note: 'Shallow-water M4 & M6 overtides trough right atop M2’s crest, splitting high water into twin peaks ~2.8 h apart. Mute M4/M6 to watch the double crest fuse into one.'
    },
    fundy: {
      id: 'fundy',
      name: 'Burntcoat Head, Bay of Fundy (16 m Resonance)',
      shortName: 'Bay of Fundy',
      region: 'Nova Scotia · World Record Tidal Range',
      z0: 8.20,
      yMax: 16.5,
      amps:   [5.64, 0.94, 1.12, 0.26, 0.17, 0.13, 0.05, 0.18, 0.06, 0.09],
      phases: [342,  26,   312,  24,   145,  118,  142,  210,  252,  165],
      note: 'Pure semidiurnal resonance (F = 0.05): the ~300 km Gulf of Maine–Fundy shelf matches M2’s quarter-wavelength, amplifying ocean tides past 16 m at perigean springs.'
    },
    sanfrancisco: {
      id: 'sanfrancisco',
      name: 'San Francisco Golden Gate (NOAA 9414290)',
      shortName: 'San Francisco',
      region: 'California · Mixed Semidiurnal',
      z0: 1.05,
      yMax: 2.4,
      amps:   [0.576, 0.137, 0.122, 0.038, 0.370, 0.230, 0.115, 0.024, 0.011, 0.008],
      phases: [336.4, 336.2, 315.7, 331.0, 105.1,  96.8, 102.5,  42.0,  64.0, 180.0],
      note: 'Official NOAA 9414290 constants: strong K1 + O1 (F = 0.84) creates pronounced diurnal inequality (Higher High, Lower Low, Lower High, Higher Low).'
    },
    pensacola: {
      id: 'pensacola',
      name: 'Pensacola, Gulf of Mexico (Pure Diurnal)',
      shortName: 'Pensacola',
      region: 'Florida · One Tide Per Day',
      z0: 0.32,
      yMax: 0.75,
      amps:   [0.015, 0.008, 0.004, 0.002, 0.125, 0.118, 0.040, 0.002, 0.001, 0.001],
      phases: [100,   112,   82,    110,   308,   294,   305,   180,   190,   90],
      note: 'Form factor F = 10.6 > 3.0: Gulf geometry suppresses M2/S2 so K1 & O1 dominate, producing a single gentle high and low tide every ~24.8 hours.'
    },
    omaha: {
      id: 'omaha',
      name: 'Omaha Beach, Normandy — June 6, 1944 (DBST)',
      shortName: 'Omaha Beach 1944',
      region: 'Position Z · Bidston Observatory D-Day Model',
      z0: 3.85,
      yMax: 7.8,
      amps:   [1.92, 0.65, 0.36, 0.18, 0.08, 0.06, 0.03, 0.42, 0.18, 0.08],
      phases: [315,  325,  307,  325,  115,  355,  112,  194,  204,  105],
      note: 'Anchored to June 6, 1944 00:00 DBST (UTC+2): Low Water 05:23 (0.85 m), H-Hour 06:30 rising >1.1 m/hr, High Water 10:12 (7.34 m). Strong M4 drives the steep 4h49m flood.'
    }
  };

  function getFormFactor(amps, enabledMask) {
    const on = (i) => (enabledMask ? (enabledMask[i] ? 1 : 0) : 1);
    const k1 = amps[4] * on(4);
    const o1 = amps[5] * on(5);
    const m2 = amps[0] * on(0);
    const s2 = amps[1] * on(1);
    const denom = m2 + s2;
    const F = denom > 1e-9 ? (k1 + o1) / denom : 99.9;
    let label = 'Semidiurnal';
    if (F > 3.0) label = 'Pure Diurnal';
    else if (F > 1.5) label = 'Mixed, Mainly Diurnal';
    else if (F > 0.25) label = 'Mixed, Mainly Semidiurnal';
    return { F, label };
  }

  /**
   * Evaluate exact harmonic sum h(t) = z0 + sum_k A_k cos(omega_k * t - phi_k)
   */
  function evaluateTide(amps, phases, z0, tHours, enabledMask) {
    let sum = 0.0;
    const terms = new Float64Array(CONSTITUENTS.length);
    for (let k = 0; k < CONSTITUENTS.length; k++) {
      if (enabledMask && !enabledMask[k]) {
        terms[k] = 0.0;
        continue;
      }
      const angle = (CONSTITUENTS[k].speed * tHours - phases[k]) * DEG2RAD;
      const val = amps[k] * Math.cos(angle);
      terms[k] = val;
      sum += val;
    }
    return { h: z0 + sum, sum, terms };
  }

  /**
   * Exact mechanical state of Lord Kelvin's 10-pulley vertical-tangent wire machine.
   * Horizontal spacing between consecutive pulley centers equals 2*R so every wire
   * segment between pulleys is STRICTLY vertical -> exact linear summation with
   * L_wire(t) === constant to machine precision (<1e-12)!
   */
  function kelvinPulleyState(amps, phases, z0, tHours, enabledMask, layout) {
    const L = Object.assign({
      xStart: 64,
      pulleyRadius: 15,
      yTopBase: 108,
      yBotBase: 282,
      yAnchor: 332,
      yPenZero: 204,
      pxPerMeter: 18.0
    }, layout || {});

    const R = L.pulleyRadius;
    const stepX = 2 * R; // Vertical-tangent condition: rim-to-rim horizontal offset = 0!
    const { h, sum, terms } = evaluateTide(amps, phases, z0, tHours, enabledMask);

    const pulleys = [];
    for (let k = 0; k < CONSTITUENTS.length; k++) {
      const active = !enabledMask || !!enabledMask[k];
      const angle = (CONSTITUENTS[k].speed * tHours - phases[k]) * DEG2RAD;
      const amp = active ? amps[k] : 0.0;
      // Scotch yoke displaces pulley center vertically by 0.5 * A_k * scale * cos(angle)
      const crankR = 0.5 * amp * L.pxPerMeter;
      const disp = crankR * Math.cos(angle);
      const isTop = (k % 2 === 0);
      const x = L.xStart + (k + 1) * stepX;
      // Top pulley moves UP (-y) to take up +2*disp of wire; bottom moves DOWN (+y) to take up +2*disp
      const yBase = isTop ? L.yTopBase : L.yBotBase;
      const y = isTop ? (yBase - disp) : (yBase + disp);

      pulleys.push({
        index: k,
        id: CONSTITUENTS[k].id,
        color: CONSTITUENTS[k].color,
        isTop,
        active,
        angle,
        amp,
        crankR,
        disp,
        termMeters: terms[k],
        x,
        yBase,
        y
      });
    }

    // Fixed anchor on left (xAnchor = p0.x - R, aligning strictly vertically with left rim of pulley 0!)
    const xAnchor = L.xStart + R;
    // Fixed guide pulley after pulley 9 (last pulley is odd -> bottom row, wire rises up over fixed top guide to pen)
    const guideX = L.xStart + (CONSTITUENTS.length + 1) * stepX;
    const guideY = L.yTopBase;
    const penX = guideX + R;
    // Wire length conservation determines pen height:
    // L_wire = (yAnchor - y0) + sum_{k=0..8} |y_{k+1} - y_k| + (y9 - guideY) + (yPen - guideY) + 11 * pi * R
    // Since y_{2m} = yTop - d_{2m} and y_{2m+1} = yBot + d_{2m+1}:
    // L_internal = (yAnchor - yTop + 9*(yBot - yTop) + yBot - guideY) + 2*sum(d_k) + (yPen - guideY) + 11*pi*R
    // Therefore yPen = yPenZero - 2*sum(d_k) = yPenZero - sum_meters * pxPerMeter!
    const penY = L.yPenZero - sum * L.pxPerMeter;

    // Directly sum physical wire segment lengths to verify L_wire conservation!
    let wireLength = (L.yAnchor - pulleys[0].y);
    for (let k = 0; k < pulleys.length - 1; k++) {
      wireLength += Math.abs(pulleys[k + 1].y - pulleys[k].y);
    }
    wireLength += (pulleys[pulleys.length - 1].y - guideY);
    wireLength += (penY - guideY);
    wireLength += (CONSTITUENTS.length + 1) * Math.PI * R;

    // Reference baseline length (when all disp = 0)
    const wireLengthRef = (L.yAnchor - L.yTopBase)
      + 9 * (L.yBotBase - L.yTopBase)
      + (L.yBotBase - guideY)
      + (L.yPenZero - guideY)
      + (CONSTITUENTS.length + 1) * Math.PI * R;

    return {
      h,
      sum,
      terms,
      pulleys,
      anchor: { x: xAnchor, y: L.yAnchor },
      guide: { x: guideX, y: guideY },
      pen: { x: penX, y: penY },
      pulleyRadius: R,
      wireLength,
      wireLengthRef,
      wireError: wireLength - wireLengthRef
    };
  }

  /**
   * Bench II: Arthur Doodson's June 1-30, 1944 Normandy (Omaha Beach) Tactical Window Solver.
   * Timeframe: British Double Summer Time (DBST = UTC+2).
   * Full Moon: June 6, 1944 (18:58 UTC / 20:58 DBST), Synodic Month = 29.53059 days.
   * Sunrise at Omaha Beach (49.37°N, 0.88°W) in early June: ~05:58 DBST (First light ~05:15 DBST).
   */
  function ddayWindowAnalysis() {
    const omaha = PORTS.omaha;
    const days = [];
    const SYNODIC = 29.53059;
    const FULL_MOON_DAY = 6.75; // June 6 evening DBST

    for (let day = 1; day <= 30; day++) {
      const t0 = (day - 6) * 24.0; // hours relative to June 6 00:00 DBST

      // Find morning low water (search 00:00 .. 12:30 DBST at 1-min resolution)
      let lwTime = 0, lwHeight = 1e9;
      let hwTime = 0, hwHeight = -1e9;
      for (let m = 0; m <= 12 * 60 + 30; m++) {
        const th = m / 60.0;
        const val = evaluateTide(omaha.amps, omaha.phases, omaha.z0, t0 + th).h;
        if (val < lwHeight) {
          lwHeight = val;
          lwTime = th;
        }
      }
      // Find subsequent high water (2h..8h after low water)
      for (let m = Math.round((lwTime + 2.0) * 60); m <= Math.round((lwTime + 8.0) * 60); m++) {
        const th = m / 60.0;
        const val = evaluateTide(omaha.amps, omaha.phases, omaha.z0, t0 + th).h;
        if (val > hwHeight) {
          hwHeight = val;
          hwTime = th;
        }
      }

      // Lunar illumination at 02:00 DBST (airborne drop)
      const phaseDays = (day + 2 / 24.0) - FULL_MOON_DAY;
      const moonIllum = 0.5 * (1.0 + Math.cos(TWO_PI * phaseDays / SYNODIC));

      // Tactical H-Hour = 1h 07m after low water (or 06:30 DBST check)
      const idealHHour = lwTime + 1.12;
      const hAtHHour = evaluateTide(omaha.amps, omaha.phases, omaha.z0, t0 + idealHHour).h;
      const rateAtHHour = evaluateTide(omaha.amps, omaha.phases, omaha.z0, t0 + idealHHour + 0.5).h
        - evaluateTide(omaha.amps, omaha.phases, omaha.z0, t0 + idealHHour - 0.5).h;

      // Three Allied tactical criteria:
      // 1. Dawn low-rising tide: LW between 04:30 and 06:15 DBST (so H-Hour lands ~05:40..07:25 DBST right after first light!)
      const tideWindowOk = (lwTime >= 4.50 && lwTime <= 6.25);
      // 2. Airborne moonlight: >= 70% illumination for nocturnal glider/paratroop drops
      const moonOk = (moonIllum >= 0.70);
      // 3. Historic weather note (Stagg's June 5 gale & the catastrophic June 19-22 Channel storm)
      const historicStorm = (day === 5 || (day >= 19 && day <= 22));

      let status = 'tide_miss';
      let verdict = 'Tide Mismatch';
      if (tideWindowOk && moonOk) {
        status = 'go';
        verdict = day === 6 ? 'HISTORIC D-DAY (GO)' : (day === 5 ? 'WINDOW (Gale Postponed)' : 'BACKUP WINDOW (GO)');
      } else if (tideWindowOk && !moonOk) {
        status = 'dark_moon';
        verdict = historicStorm ? 'Dark Moon + Channel Gale' : 'Dark New Moon (No Airborne)';
      }

      days.push({
        day,
        t0,
        lwTime,
        lwHeight,
        hwTime,
        hwHeight,
        range: hwHeight - lwHeight,
        idealHHour,
        hAtHHour,
        rateAtHHour,
        moonIllum,
        tideWindowOk,
        moonOk,
        historicStorm,
        status,
        verdict
      });
    }
    return days;
  }

  function formatHM(hours) {
    let totalMin = Math.round(hours * 60);
    totalMin = ((totalMin % 1440) + 1440) % 1440;
    const hh = Math.floor(totalMin / 60);
    const mm = totalMin % 60;
    return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`;
  }

  /**
   * Bench III: G.I. Taylor (1921/1922) 2D Linearized Rotating Shallow-Water Basin Solver
   * Arakawa-C staggered grid, true right-handed coordinates:
   *   i = 0 .. nx-1 -> x East (0 = open ocean mouth, nx-1 = closed eastern head wall)
   *   j = 0 .. ny-1 -> y North (0 = closed south coast, ny-1 = closed north coast)
   * Equations:
   *   d(eta)/dt = -H * (du/dx + dv/dy)
   *   du/dt - f*v = -g * d(eta)/dx - r*u
   *   dv/dt + f*u = -g * d(eta)/dy - r*v
   * With y increasing North (upward), f > 0 (Northern Hemisphere) deflects eastward flow
   * southward, trapping incoming Kelvin wave on the SOUTH coast and reflected Kelvin wave
   * on the NORTH coast -> authentic COUNTER-CLOCKWISE (+2pi) amphidromic pinwheel!
   */
  class TaylorBasinSolver {
    constructor(opts) {
      const cfg = Object.assign({
        nx: 44,
        ny: 28,
        Lx: 600e3, // 600 km
        Ly: 380e3, // 380 km
        H: 40.0,   // 40 m shelf sea depth
        f: 1.19e-4, // 55°N Coriolis (rad/s)
        r: 1.8e-5,  // linear bottom friction (1/s)
        eta0: 1.0   // mouth forcing amplitude (m)
      }, opts || {});

      this.nx = cfg.nx;
      this.ny = cfg.ny;
      this.Lx = cfg.Lx;
      this.Ly = cfg.Ly;
      this.H = cfg.H;
      this.f = cfg.f;
      this.r = cfg.r;
      this.eta0 = cfg.eta0;
      this.g = 9.81;
      this.T_M2 = 12.4206012 * 3600.0;
      this.omega = TWO_PI / this.T_M2;

      this.dx = this.Lx / this.nx;
      this.dy = this.Ly / this.ny;
      this.c = Math.sqrt(this.g * this.H);

      // Safe CFL timestep dividing T_M2 evenly
      const dtMax = 0.42 * Math.min(this.dx, this.dy) / this.c;
      this.stepsPerCycle = Math.max(120, Math.ceil(this.T_M2 / dtMax));
      this.dt = this.T_M2 / this.stepsPerCycle;

      this.eta = new Float64Array(this.nx * this.ny);
      this.u = new Float64Array((this.nx + 1) * this.ny);
      this.v = new Float64Array(this.nx * (this.ny + 1));

      // Demodulated complex M2 harmonic fields (re, im) -> amp & phase
      this.re = new Float64Array(this.nx * this.ny);
      this.im = new Float64Array(this.nx * this.ny);
      this.amp = new Float64Array(this.nx * this.ny);
      this.phase = new Float64Array(this.nx * this.ny);

      this.stepCount = 0;
      this.time = 0.0;
      this.amphidrome = null;
      this.maxAmp = 1.0;
    }

    reset(opts) {
      if (opts) {
        if (opts.Lx !== undefined) this.Lx = opts.Lx;
        if (opts.Ly !== undefined) this.Ly = opts.Ly;
        if (opts.H !== undefined) this.H = opts.H;
        if (opts.f !== undefined) this.f = opts.f;
        if (opts.r !== undefined) this.r = opts.r;
        if (opts.eta0 !== undefined) this.eta0 = opts.eta0;
      }
      this.dx = this.Lx / this.nx;
      this.dy = this.Ly / this.ny;
      this.c = Math.sqrt(this.g * this.H);
      const dtMax = 0.42 * Math.min(this.dx, this.dy) / this.c;
      this.stepsPerCycle = Math.max(120, Math.ceil(this.T_M2 / dtMax));
      this.dt = this.T_M2 / this.stepsPerCycle;

      this.eta.fill(0);
      this.u.fill(0);
      this.v.fill(0);
      this.re.fill(0);
      this.im.fill(0);
      this.amp.fill(0);
      this.phase.fill(0);
      this.stepCount = 0;
      this.time = 0.0;
      this.amphidrome = null;
      this.maxAmp = this.eta0;
    }

    step(recordHarmonic) {
      const { nx, ny, dx, dy, dt, g, H, f, r, omega, eta0, eta, u, v } = this;
      const t = this.stepCount * dt;
      const drag = 1.0 / (1.0 + r * dt);

      // Open western mouth (i = 0) prescribed M2 elevation
      const mouthEta = eta0 * Math.cos(omega * t);
      for (let j = 0; j < ny; j++) {
        eta[j * nx + 0] = mouthEta;
      }

      // 1. Update u-velocity (i = 1 .. nx-1; closed eastern wall u[nx] = 0)
      const uStride = nx + 1;
      for (let j = 0; j < ny; j++) {
        const rowE = j * nx;
        const rowU = j * uStride;
        const rowV0 = j * nx;
        const rowV1 = (j + 1) * nx;
        for (let i = 1; i < nx; i++) {
          const vBar = 0.25 * (v[rowV0 + i - 1] + v[rowV0 + i] + v[rowV1 + i - 1] + v[rowV1 + i]);
          const gradX = (eta[rowE + i] - eta[rowE + i - 1]) / dx;
          u[rowU + i] = (u[rowU + i] + dt * (f * vBar - g * gradX)) * drag;
        }
        u[rowU + 0] = u[rowU + 1]; // open mouth free inflow
        u[rowU + nx] = 0.0;        // closed head wall
      }

      // 2. Update v-velocity (j = 1 .. ny-1; closed south j=0 & north j=ny walls have v=0)
      for (let j = 1; j < ny; j++) {
        const rowV = j * nx;
        const rowE0 = (j - 1) * nx;
        const rowE1 = j * nx;
        const rowU0 = (j - 1) * uStride;
        const rowU1 = j * uStride;
        for (let i = 0; i < nx; i++) {
          const uBar = 0.25 * (u[rowU0 + i] + u[rowU0 + i + 1] + u[rowU1 + i] + u[rowU1 + i + 1]);
          const gradY = (eta[rowE1 + i] - eta[rowE0 + i]) / dy;
          v[rowV + i] = (v[rowV + i] + dt * (-f * uBar - g * gradY)) * drag;
        }
      }

      // 3. Continuity: update eta (interior i = 1 .. nx-1)
      const coeff = dt * H;
      for (let j = 0; j < ny; j++) {
        const rowE = j * nx;
        const rowU = j * uStride;
        const rowV0 = j * nx;
        const rowV1 = (j + 1) * nx;
        for (let i = 1; i < nx; i++) {
          const div = (u[rowU + i + 1] - u[rowU + i]) / dx + (v[rowV1 + i] - v[rowV0 + i]) / dy;
          eta[rowE + i] -= coeff * div;
        }
      }

      if (recordHarmonic) {
        const c = Math.cos(omega * t);
        const s = Math.sin(omega * t);
        const w = 2.0 / this.stepsPerCycle;
        for (let idx = 0; idx < nx * ny; idx++) {
          this.re[idx] += w * eta[idx] * c;
          this.im[idx] += w * eta[idx] * s;
        }
      }

      this.stepCount++;
      this.time = this.stepCount * dt;
    }

    /**
     * Run nCycles M2 periods to steady harmonic state, demodulating the final cycle
     * to extract exact co-range |eta|, co-tidal phase, and amphidromic winding!
     */
    solveSteadyState(nCycles) {
      const cycles = nCycles || 5;
      this.re.fill(0);
      this.im.fill(0);
      const total = cycles * this.stepsPerCycle;
      const demodStart = (cycles - 1) * this.stepsPerCycle;
      for (let n = 0; n < total; n++) {
        this.step(n >= demodStart);
      }
      this.analyzeHarmonics();
      return this.amphidrome;
    }

    analyzeHarmonics() {
      const { nx, ny, re, im, amp, phase } = this;
      let maxA = 0.0;
      let minA = 1e9;
      let ai = -1, aj = -1;

      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          const idx = j * nx + i;
          const a = Math.hypot(re[idx], im[idx]);
          // High-water phase lag phi such that eta(t) = A cos(omega*t - phi)
          // Since re = A cos(phi), im = A sin(phi) => phi = atan2(im, re)
          const ph = Math.atan2(im[idx], re[idx]);
          amp[idx] = a;
          phase[idx] = ph;
          if (a > maxA) maxA = a;
          if (i >= 3 && i <= nx - 4 && j >= 3 && j <= ny - 4 && a < minA) {
            minA = a;
            ai = i;
            aj = j;
          }
        }
      }

      this.maxAmp = Math.max(maxA, 1e-6);

      // Compute exact topological winding number of phase lag around (ai, aj)
      // Traverse a COUNTER-CLOCKWISE loop in physical (x East, y North) coordinates:
      // Right -> Up-Right -> Up -> Up-Left -> Left -> Down-Left -> Down -> Down-Right
      // High water occurs at omega*t = phi; as time advances, the crest moves toward
      // INCREASING phi! So if phi increases counter-clockwise around the node,
      // winding = +1.00 => COUNTER-CLOCKWISE amphidromic rotation!
      let winding = 0.0;
      if (ai >= 2 && aj >= 2) {
        const ring = [
          [ai + 2, aj], [ai + 2, aj + 1], [ai + 1, aj + 2], [ai, aj + 2],
          [ai - 1, aj + 2], [ai - 2, aj + 1], [ai - 2, aj], [ai - 2, aj - 1],
          [ai - 1, aj - 2], [ai, aj - 2], [ai + 1, aj - 2], [ai + 2, aj - 1]
        ];
        const phis = ring.map(([ri, rj]) => phase[rj * nx + ri]);
        for (let k = 0; k < phis.length; k++) {
          let d = phis[(k + 1) % phis.length] - phis[k];
          while (d > Math.PI) d -= TWO_PI;
          while (d < -Math.PI) d += TWO_PI;
          winding += d;
        }
        winding /= TWO_PI;
      }

      const hasNode = (Math.abs(this.f) > 1e-6 && minA < 0.25 * this.maxAmp && Math.abs(Math.abs(winding) - 1.0) < 0.2);
      const Rd = Math.abs(this.f) > 1e-9 ? this.c / Math.abs(this.f) : Infinity;

      // Head-wall amplification (mean |eta| at eastern closed head i = nx-1)
      let headSum = 0;
      for (let j = 0; j < ny; j++) headSum += amp[j * nx + (nx - 1)];
      const headAmp = headSum / ny;

      this.amphidrome = {
        detected: hasNode,
        i: ai,
        j: aj,
        xKm: (ai + 0.5) * this.dx / 1000,
        yKm: (aj + 0.5) * this.dy / 1000,
        minAmp: minA,
        maxAmp: this.maxAmp,
        headAmp,
        amplification: headAmp / this.eta0,
        winding, // +1.0 = CCW (Northern Hemisphere), -1.0 = CW (Southern Hemisphere)
        rossbyKm: Rd / 1000,
        quarterWaveKm: (this.c * this.T_M2 / 4) / 1000
      };
      return this.amphidrome;
    }

    /**
     * Evaluate instantaneous elevation field at harmonic phase theta = omega*t (radians)
     * directly from converged complex solution: eta(x,y,theta) = Re * cos(theta) + Im * sin(theta).
     */
    fieldAtPhase(theta, outArr) {
      const n = this.nx * this.ny;
      const out = outArr || new Float64Array(n);
      const c = Math.cos(theta);
      const s = Math.sin(theta);
      for (let idx = 0; idx < n; idx++) {
        out[idx] = this.re[idx] * c + this.im[idx] * s;
      }
      return out;
    }
  }

  /**
   * Exact analytical 1D damped quarter-wave resonance curve for a gulf of length L,
   * depth H, friction r, forced at M2 frequency omega:
   *   |eta_head / eta_mouth| = 1 / |cos(k * L)|,  where k^2 = omega * (omega + i*r) / (g*H)
   */
  function quarterWaveAmplification(L_km, H_m, r_sec) {
    const g = 9.81;
    const T_M2 = 12.4206012 * 3600.0;
    const omega = TWO_PI / T_M2;
    const L = L_km * 1000.0;
    // Complex k^2 = (omega^2 + i * omega * r) / (g * H)
    const a = (omega * omega) / (g * H_m);
    const b = (omega * r_sec) / (g * H_m);
    const mag = Math.hypot(a, b);
    const kr = Math.sqrt(0.5 * (mag + a));
    const ki = Math.sqrt(0.5 * (mag - a));
    // cos(kr*L + i*ki*L) = cos(kr*L)*cosh(ki*L) - i*sin(kr*L)*sinh(ki*L)
    const cr = Math.cos(kr * L) * Math.cosh(ki * L);
    const ci = -Math.sin(kr * L) * Math.sinh(ki * L);
    const denom = Math.hypot(cr, ci);
    return 1.0 / Math.max(denom, 1e-6);
  }

  return {
    CONSTITUENTS,
    PORTS,
    getFormFactor,
    evaluateTide,
    kelvinPulleyState,
    ddayWindowAnalysis,
    formatHM,
    TaylorBasinSolver,
    quarterWaveAmplification
  };
});
