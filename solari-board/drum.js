/**
 * Solari 1966 — Pure Mechanical Split-Flap Drum Engine
 *
 * Models a real Italian Solari Udine split-flap display:
 *  - Single-direction 50-flap physical drum per cell (space, A-Z, 0-9, punctuation, 6 solid color flaps)
 *  - Authentic cyclic forward-only stepping distance
 *  - Realistic gravity-accelerated hinge flip curve (slow tip-over, rapid drop, crisp settle)
 *  - Per-cell micro-variance (motor speed tolerance & acoustic pitch character)
 *  - Cascade wave schedulers and curated boards (Departures, Voyager, Live Clock, Haiku, Color Mosaic)
 */

export const ROWS = 6;
export const COLS = 22;

/**
 * Color block tokens embedded directly on the physical flap drum.
 * Single-character codes used inside board strings:
 *   '!' -> Amber    '@' -> Crimson  '#' -> Emerald
 *   '$' -> Cobalt   '%' -> Cream    '^' -> Charcoal-Slate
 * (Wait: let's keep '!' as real exclamation mark and use clean bracket/private tokens:
 *  '■' Amber, '▲' Crimson, '●' Emerald, '◆' Cobalt, '★' Cream, '▪' Slate)
 */
export const COLOR_FLAPS = Object.freeze({
  '■': { name: 'Amber',    hex: '#f59e0b', text: '' },
  '▲': { name: 'Crimson',  hex: '#e11d48', text: '' },
  '●': { name: 'Emerald',  hex: '#10b981', text: '' },
  '◆': { name: 'Cobalt',   hex: '#2563eb', text: '' },
  '★': { name: 'Cream',    hex: '#f5f0e1', text: '' },
  '▪': { name: 'Slate',    hex: '#475569', text: '' },
});

/**
 * Authentic 50-flap ring sequence on every mechanical module.
 * Order matches classic European station drums: blank -> alphabet -> digits -> symbols -> color blocks.
 */
export const FLAP_RING = Object.freeze([
  ' ',
  'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
  'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
  '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
  ':', '.', '-', '/', '!', '?', '&', '°',
  '■', '▲', '●', '◆', '★', '▪',
]);

export const RING_LEN = FLAP_RING.length; // 51

const CHAR_TO_INDEX = new Map(FLAP_RING.map((ch, idx) => [ch, idx]));

/**
 * Normalize an arbitrary Unicode character onto the nearest available flap on the drum.
 */
export function normalizeChar(ch) {
  if (!ch) return ' ';
  if (CHAR_TO_INDEX.has(ch)) return ch;
  const upper = ch.toUpperCase();
  if (CHAR_TO_INDEX.has(upper)) return upper;
  // Strip common Latin diacritics (e.g., É -> E, Ü -> U, À -> A)
  const stripped = upper.normalize('NFD').replace(/[\u0300-\u036f]/g, '');
  if (stripped.length > 0 && CHAR_TO_INDEX.has(stripped[0])) {
    return stripped[0];
  }
  if (ch === '—' || ch === '–' || ch === '_') return '-';
  if (ch === ',' || ch === ';') return '.';
  if (ch === '+' || ch === '*') return '°';
  return ' ';
}

export function indexOfChar(ch) {
  const norm = normalizeChar(ch);
  return CHAR_TO_INDEX.get(norm) ?? 0;
}

/**
 * Forward-only modular steps required to rotate a drum from `fromIdx` to `toIdx`.
 */
export function forwardSteps(fromIdx, toIdx) {
  const a = ((fromIdx % RING_LEN) + RING_LEN) % RING_LEN;
  const b = ((toIdx % RING_LEN) + RING_LEN) % RING_LEN;
  return (b - a + RING_LEN) % RING_LEN;
}

/**
 * Deterministic PRNG (Mulberry32) so cell tolerances are reproducible and natural.
 */
export function mulberry32(seed) {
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
 * Gravity-accelerated split-flap hinge curve.
 * Input: linear phase p in [0, 1] for a single flap drop.
 * Output: { angleDeg in [0, 180], half: 'top' | 'bottom', scaleY in [0, 1], shade in [0, 1], gloss in [0, 1] }
 *
 * Physical behavior:
 *  - From 0..0.38: flap releases from top pawl and tips forward (accelerating gently).
 *  - From 0.38..0.86: gravity whips flap through vertical (90 deg) down onto the lower stack.
 *  - From 0.86..1.00: crisp stop with subtle micro-cushioning.
 */
export function evaluateFlapKinematics(p) {
  const clamped = Math.max(0, Math.min(1, p));
  // Smooth gravity-weighted S-curve biased toward fast mid-fall and crisp landing
  let u;
  if (clamped < 0.5) {
    // Tipping past detent: quadratic acceleration
    u = 2 * clamped * clamped;
  } else {
    // Falling under gravity into lower stop: steep deceleration right at contact
    const k = 1 - clamped;
    u = 1 - 2 * k * k;
  }
  // Slight acceleration bias so top falls slightly slower and bottom snaps harder
  const eased = Math.pow(u, 0.92);
  const angleDeg = eased * 180;
  const rad = (angleDeg * Math.PI) / 180;
  const cosVal = Math.cos(rad);
  const sinVal = Math.sin(rad);

  if (angleDeg <= 90) {
    // Upper half folding down toward viewer
    return {
      angleDeg,
      half: 'top',
      scaleY: Math.max(0.001, cosVal),
      // Top flap turns away from overhead light -> darkens smoothly
      shade: 0.48 * sinVal,
      gloss: 0,
      shadowCast: 0.55 * sinVal,
    };
  }
  // Lower half unfolding downward to snap flat
  const bottomScale = Math.max(0.001, -cosVal);
  // Grazing highlight peaks around ~125-140 degrees as matte PVC catches gallery light
  const glossPeak = Math.exp(-Math.pow((angleDeg - 130) / 22, 2));
  return {
    angleDeg,
    half: 'bottom',
    scaleY: bottomScale,
    shade: 0.32 * sinVal,
    gloss: 0.24 * glossPeak,
    shadowCast: 0.35 * sinVal,
  };
}

/**
 * Format an array of up to `rows` strings (or a single multiline string) into an exact
 * `rows * cols` array of normalized drum indices.
 */
export function formatLinesToGrid(input, rows = ROWS, cols = COLS, align = 'left') {
  const rawLines = Array.isArray(input) ? input : String(input).split('\n');
  const grid = new Uint8Array(rows * cols);

  for (let r = 0; r < rows; r++) {
    const line = (rawLines[r] ?? '').slice(0, cols);
    const padTotal = Math.max(0, cols - line.length);
    let padLeft = 0;
    if (align === 'center') padLeft = Math.floor(padTotal / 2);
    else if (align === 'right') padLeft = padTotal;

    for (let c = 0; c < cols; c++) {
      const srcIdx = c - padLeft;
      const ch = srcIdx >= 0 && srcIdx < line.length ? line[srcIdx] : ' ';
      grid[r * cols + c] = indexOfChar(ch);
    }
  }
  return grid;
}

/**
 * Compute cascade start delay (seconds) for cell (r, c) under a chosen stagger pattern.
 */
export function computeCascadeDelay(r, c, pattern, rows = ROWS, cols = COLS, rngVal = 0.5) {
  const jitter = (rngVal - 0.5) * 0.028;
  switch (pattern) {
    case 'rows':
      return Math.max(0, r * 0.14 + c * 0.014 + jitter);
    case 'center': {
      const dr = r - (rows - 1) / 2;
      const dc = (c - (cols - 1) / 2) * 0.45;
      const dist = Math.hypot(dr, dc);
      return Math.max(0, dist * 0.085 + jitter);
    }
    case 'sync':
      return Math.max(0, rngVal * 0.035);
    case 'wave':
    default:
      return Math.max(0, c * 0.026 + r * 0.048 + jitter);
  }
}

/**
 * Stateful mechanical split-flap board controller.
 */
export class SolariBoard {
  constructor(rows = ROWS, cols = COLS, seed = 1966) {
    this.rows = rows;
    this.cols = cols;
    this.count = rows * cols;
    this.baseFlipsPerSec = 18; // Default brisk Solari speed
    this.cascadePattern = 'wave';

    const rand = mulberry32(seed);
    this.cells = Array.from({ length: this.count }, (_, idx) => {
      const r = Math.floor(idx / cols);
      const c = idx % cols;
      // Subtle physical tolerances: +/- 8% motor speed variance, +/- 10% acoustic pitch variance
      const speedFactor = 0.92 + rand() * 0.16;
      const pitchFactor = 0.90 + rand() * 0.20;
      const pan = cols > 1 ? ((c / (cols - 1)) * 2 - 1) * 0.78 : 0;
      return {
        r,
        c,
        current: 0,
        target: 0,
        phase: 0,         // [0, 1) within current flap drop
        delay: 0,         // seconds remaining before motor engages
        flipping: false,
        speedFactor,
        pitchFactor,
        pan,
        randSeed: rand(),
        lastFlipTime: -1,
      };
    });

    this.totalFlips = 0;
    this.activeCount = 0;
  }

  /**
   * Immediately snap board to a grid without animation (used on first paint).
   */
  snapTo(lines, align = 'left') {
    const grid = formatLinesToGrid(lines, this.rows, this.cols, align);
    for (let i = 0; i < this.count; i++) {
      const cell = this.cells[i];
      cell.current = grid[i];
      cell.target = grid[i];
      cell.phase = 0;
      cell.delay = 0;
      cell.flipping = false;
    }
    this.activeCount = 0;
  }

  /**
   * Command all drums to rotate forward to a new target board.
   * If `forceCycle` is true, even unchanged non-space cells do a full visual refresh?
   * No—authentic Solari boards only move cells whose target differs! (Except manual full-flush.)
   */
  setTarget(lines, { align = 'left', pattern = this.cascadePattern, forceRoll = false } = {}) {
    const grid = formatLinesToGrid(lines, this.rows, this.cols, align);
    let moving = 0;

    for (let i = 0; i < this.count; i++) {
      const cell = this.cells[i];
      const nextTarget = grid[i];
      const alreadyThere = !cell.flipping && cell.current === nextTarget;

      cell.target = nextTarget;
      if (alreadyThere && !forceRoll) {
        cell.delay = 0;
        cell.phase = 0;
        cell.flipping = false;
      } else {
        // If already mid-flip, keep rolling seamlessly without re-delaying
        if (!cell.flipping) {
          cell.delay = computeCascadeDelay(
            cell.r,
            cell.c,
            pattern,
            this.rows,
            this.cols,
            cell.randSeed
          );
          cell.phase = 0;
          cell.flipping = true;
        }
        moving++;
      }
    }

    this.activeCount = moving;
    return moving;
  }

  /**
   * Manually nudge a single cell forward by 1 physical flap (click interaction).
   */
  stepCell(r, c) {
    if (r < 0 || r >= this.rows || c < 0 || c >= this.cols) return null;
    const cell = this.cells[r * this.cols + c];
    cell.target = (cell.target + 1) % RING_LEN;
    if (!cell.flipping) {
      cell.delay = 0;
      cell.phase = 0;
      cell.flipping = true;
      this.activeCount++;
    }
    return cell;
  }

  /**
   * Advance all active drums by `dt` seconds.
   * Invokes optional `onFlapLand(cell, flapIndex)` whenever a flap physically snaps down.
   * Returns number of still-moving cells (0 means completely settled -> idle CPU!).
   */
  step(dt, onFlapLand = null) {
    const safeDt = Math.min(Math.max(dt, 0), 0.08);
    let active = 0;

    for (let i = 0; i < this.count; i++) {
      const cell = this.cells[i];
      if (!cell.flipping) continue;

      if (cell.delay > 0) {
        cell.delay -= safeDt;
        if (cell.delay > 0) {
          active++;
          continue;
        }
        // Carry over leftover fraction smoothly
        const overflow = -cell.delay;
        cell.delay = 0;
        cell.phase += overflow * this.baseFlipsPerSec * cell.speedFactor;
      } else {
        cell.phase += safeDt * this.baseFlipsPerSec * cell.speedFactor;
      }

      // Advance one or more flaps if dt bridged multiple steps
      while (cell.phase >= 1) {
        cell.phase -= 1;
        cell.current = (cell.current + 1) % RING_LEN;
        this.totalFlips++;
        if (onFlapLand) onFlapLand(cell, cell.current);

        if (cell.current === cell.target) {
          cell.phase = 0;
          cell.flipping = false;
          break;
        }
      }

      if (cell.flipping) {
        active++;
      }
    }

    this.activeCount = active;
    return active;
  }

  isSettled() {
    return this.activeCount === 0;
  }

  readLines() {
    const out = [];
    for (let r = 0; r < this.rows; r++) {
      let s = '';
      for (let c = 0; c < this.cols; c++) {
        s += FLAP_RING[this.cells[r * this.cols + c].current];
      }
      out.push(s);
    }
    return out;
  }
}

/* -------------------------------------------------------------------------- */
/* Curated Boards, Poetry, Live World Clock & Dieter Rams Color Mosaics       */
/* -------------------------------------------------------------------------- */

export const DEPARTURE_BOARDS = [
  {
    subtitle: 'Milano Centrale — Platform Hall, 1974',
    lines: [
      'TIME  DESTINATION  STS',
      '08:15 PARIS LYON   ●OK',
      '08:42 ZURICH HB    ■BD',
      '09:10 VENICE S.L.  ●OK',
      '09:35 VIENNA WEST  ▲DL',
      '10:00 ORIENT EXP   ◆P4',
    ],
  },
  {
    subtitle: 'Grand Central Terminal — Evening Express',
    lines: [
      'TRACK  EXPRESS     STS',
      'TR 18  BOSTON SO.  ■BD',
      'TR 24  MONTREAL    ●OK',
      'TR 31  CHICAGO LTD ◆LC',
      'TR 39  NIAGARA FLS ●OK',
      'TR 42  HUDSON LCL  ▲12',
    ],
  },
  {
    subtitle: 'Tokyo & Kyoto — Night Shinkansen',
    lines: [
      'NOZOMI  DEST       PLT',
      '06:00  KYOTO       ●14',
      '06:15  OSAKA SHIN  ●15',
      '06:30  KANAZAWA    ■16',
      '06:48  SAPPORO EXP ◆18',
      '07:05  HAKATA      ●19',
    ],
  },
];

export const VOYAGER_BOARDS = [
  {
    subtitle: 'Deep Space Network — 1 Light-Day Out',
    lines: [
      'DEEP SPACE TELEMETRY  ',
      'VOYAGER 1  25.92B KM ●',
      'ONE-WAY LT  24H 01M  ■',
      'RAM BANK   69 KB OK  ●',
      'PIONEER 10  SILENT   ▪',
      'EARTH BASE  LISTENING◆',
    ],
  },
  {
    subtitle: 'Solar System Departures — Launchpad 39A',
    lines: [
      'CRAFT     TARGET   STS',
      'VOYAGER 1 INTERSTL ●OK',
      'VOYAGER 2 HELIOPS  ●OK',
      'NEW HORIZ KUIPER   ◆CR',
      'EUROPA CL JUPITER  ■EN',
      'ARTEMIS   LUNA SO. ★RD',
    ],
  },
];

export const HAIKU_BOARDS = [
  {
    subtitle: 'Haiku I — Station Waiting Room',
    align: 'center',
    lines: [
      '■  SOLARI  1966  ■',
      '',
      'SIXTY PLASTIC WINGS',
      'CLATTER INTO QUIET AIR',
      'NIGHT TRAIN TO MILAN',
      '',
    ],
  },
  {
    subtitle: 'Haiku II — One Light-Day',
    align: 'center',
    lines: [
      '◆  DEEP  SPACE  ◆',
      '',
      'TWENTY FOUR HOURS',
      'A WHISPER IN THE DARK',
      'STILL THE RADIO SINGS',
      '',
    ],
  },
  {
    subtitle: 'Haiku III — Rain on the Glass',
    align: 'center',
    lines: [
      '●  LATE  AUTUMN  ●',
      '',
      'RAIN ON PLATFORM NINE',
      'WARM STEAM OVER PAPER',
      'EVERY CLOCK AGREES',
      '',
    ],
  },
  {
    subtitle: 'Haiku IV — Craft',
    align: 'center',
    lines: [
      '★  STUDIO NOTE  ★',
      '',
      'NOTHING IN A RUSH',
      'GRAVITY AND COLD STEEL',
      'FINDING THE RIGHT WORD',
      '',
    ],
  },
  {
    subtitle: 'Haiku V — Midnight Express',
    align: 'center',
    lines: [
      '▲  LAST  CALL  ▲',
      '',
      'LAMPS ALONG THE TRACK',
      'GOLD LIGHT ON THE SNOW',
      'NEXT STOP MORNING AIR',
      '',
    ],
  },
];

export const MOSAIC_BOARDS = [
  {
    subtitle: 'Color Study I — Solari Horizon',
    lines: [
      '▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪▪',
      '◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆◆',
      '●●●●●●●●●●●●●●●●●●●●●●',
      '■■■■■■■■■■■■■■■■■■■■■■',
      '▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲',
      '★★★★★★★★★★★★★★★★★★★★★★',
    ],
  },
  {
    subtitle: 'Color Study II — Milan Diagonal',
    lines: [
      '■▲●◆★▪■▲●◆★▪■▲●◆★▪■▲●◆',
      '▲●◆★▪■▲●◆★▪■▲●◆★▪■▲●◆★',
      '●◆★▪■▲●◆★▪■▲●◆★▪■▲●◆★▪',
      '◆★▪■▲●◆★▪■▲●◆★▪■▲●◆★▪■',
      '★▪■▲●◆★▪■▲●◆★▪■▲●◆★▪■▲',
      '▪■▲●◆★▪■▲●◆★▪■▲●◆★▪■▲●',
    ],
  },
  {
    subtitle: 'Color Study III — Braun Matrix',
    lines: [
      '▪▪▪▪▪▪▪▪▪★▲■▪▪▪▪▪▪▪▪▪▪',
      '▪▪▪▪▪▪▪★▲■■▲★▪▪▪▪▪▪▪▪▪',
      '▪▪▪▪▪★▲■■●●■■▲★▪▪▪▪▪▪▪',
      '▪▪▪▪▪★▲■■●●■■▲★▪▪▪▪▪▪▪',
      '▪▪▪▪▪▪▪★▲■■▲★▪▪▪▪▪▪▪▪▪',
      '▪▪▪▪▪▪▪▪▪★▲■▪▪▪▪▪▪▪▪▪▪',
    ],
  },
];

/**
 * Format a live World Clock board from a given Date object (pure, testable).
 */
export function buildWorldClockBoard(date = new Date()) {
  const fmt = (tz) => {
    try {
      const parts = new Intl.DateTimeFormat('en-GB', {
        timeZone: tz,
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: false,
      }).formatToParts(date);
      const get = (t) => parts.find((p) => p.type === t)?.value ?? '00';
      return { hh: get('hour'), mm: get('minute'), ss: get('second') };
    } catch {
      const hh = String(date.getUTCHours()).padStart(2, '0');
      const mm = String(date.getUTCMinutes()).padStart(2, '0');
      const ss = String(date.getUTCSeconds()).padStart(2, '0');
      return { hh, mm, ss };
    }
  };

  const dayNames = ['SUN', 'MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT'];
  const monNames = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC'];
  const dayStr = `${dayNames[date.getUTCDay()]} ${String(date.getUTCDate()).padStart(2, '0')} ${monNames[date.getUTCMonth()]}`;

  const utc = fmt('UTC');
  const lon = fmt('Europe/London');
  const mil = fmt('Europe/Rome');
  const nyc = fmt('America/New_York');
  const tyo = fmt('Asia/Tokyo');

  const dot = (hhStr) => {
    const h = Number(hhStr);
    if (h >= 7 && h < 18) return '■'; // daytime amber
    if (h >= 18 && h < 21) return '▲'; // dusk crimson
    return '◆'; // night cobalt
  };

  return {
    subtitle: 'Live World Chronometer — Updating Automatically',
    lines: [
      `WORLD TIME  ${dayStr}`,
      `UTC    ${utc.hh}:${utc.mm}:${utc.ss}   ★GMT`,
      `MILAN  ${mil.hh}:${mil.mm}  ${dot(mil.hh)} CET   `,
      `LONDON ${lon.hh}:${lon.mm}  ${dot(lon.hh)} UK    `,
      `N.YORK ${nyc.hh}:${nyc.mm}  ${dot(nyc.hh)} EST   `,
      `TOKYO  ${tyo.hh}:${tyo.mm}  ${dot(tyo.hh)} JST   `,
    ],
  };
}
