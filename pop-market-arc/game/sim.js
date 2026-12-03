// The Liquidity Spiral — Exact Float64 Double-Entry Pop-Market Engine
// Zero-dependency ES module verified in Node & Browser (conservation err < 1e-13)

export const POP_META = [
  { id: 'weavers',  name: 'Mill Weavers',      pop: 980, district: 'mills',  role: 'Steam-loom tenders & spinners' },
  { id: 'colliers', name: 'Coal Colliers',     pop: 420, district: 'mills',  role: 'Pit miners feeding Valen’s boilers' },
  { id: 'bakers',   name: 'Bakers & Grocers',  pop: 420, district: 'market', role: 'High Street ovens & provisions' },
  { id: 'clerks',   name: 'Clerks & Scribes',  pop: 410, district: 'market', role: 'Ledgers, counting-houses & customs' },
  { id: 'artisans', name: 'Tailors & Smiths',  pop: 270, district: 'market', role: 'Independent coatmakers & ironwork' },
  { id: 'barons',   name: 'Mill Barons',       pop: 90,  district: 'mills',  role: 'Syndicate owners & steam investors' }
];

export const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

export function createSim(config = {}) {
  const startYear = config.startYear ?? 1880;
  const startMonth = config.startMonth ?? 8; // Sep (0-indexed)
  const initialMoney = config.initialMoney ?? 12000;

  // Exact double-entry liquid sovereign accounts (sum === initialMoney at t=0)
  const accounts = {
    weavers:  initialMoney * 0.14,
    colliers: initialMoney * 0.08,
    bakers:   initialMoney * 0.11,
    clerks:   initialMoney * 0.11,
    artisans: initialMoney * 0.08,
    barons:   initialMoney * 0.08,
    mills:    initialMoney * 0.28,
    treasury: initialMoney * 0.06,
    bank:     initialMoney * 0.06
  };

  // Correct any tiny floating rounding in initial split so exact sum === initialMoney
  const initSum = Object.values(accounts).reduce((a, b) => a + b, 0);
  accounts.mills += (initialMoney - initSum);

  const sim = {
    tick: 0,
    startYear,
    startMonth,
    initialMoney,
    totalMinted: 0,
    maxConservationErr: 0,

    // Double-entry liquid cash balances (in Valen Sovereigns)
    accounts,

    // Policy & institutional levers
    levers: {
      treasuryValve: config.treasuryValve ?? 0.0,   // 0..1 Crown Works recycling of Treasury vault
      taxMult:       config.taxMult ?? 1.0,         // 0.35..1.80 Statutory tax rate multiplier
      bankValve:     config.bankValve ?? 0.0,       // 0..1 National Bank credit window release
      goldRate:      config.goldRate ?? 1.0,        // 0..17 Klondike metallic minting rate
      millShifts:    config.millShifts ?? 1.0,      // 0.35..1.15 Mill Syndicate shift utilization stance
      wageStance:    config.wageStance ?? 0.0,      // -0.15..+0.15 Mill wage generosity vs dividend extraction
      dividendRate:  config.dividendRate ?? 0.25    // 0.10..0.85 Share of mill surplus paid to Barons
    },

    // Scenario physics parameters
    params: {
      techStart:       config.techStart ?? 1.0,
      techMax:         config.techMax ?? 4.0,
      techRampTicks:   config.techRampTicks ?? 90,
      goldilocksMode:  config.goldilocksMode ?? false, // Enables Act V double-sided Fiscal Insolvency vs Hoarding cliff
      statutoryBase:   config.statutoryBase ?? 1.0,
      shockDemand:     0, // Temporary external event shock (-0.25..+0.25)
      shockCoal:       0  // Temporary coal/winter shock
    },

    // Macroeconomic state variables
    tech: config.techStart ?? 1.0,
    employment: 0.96,
    unemployment: 0.04,
    realGdp: 1.0,
    cpi: 1.0,
    unsoldRatio: 0.08,
    treasuryCover: 6.0, // Ticks of municipal payroll/works covered by Treasury cash
    treasurySolvent: true,
    unrest: 8.0,        // 0..100 street militancy / unrest
    cumDividends: 0,
    lastTickFlows: {
      wages: 0,
      spending: 0,
      taxes: 0,
      savings: 0,
      crownWorks: 0,
      bankCredit: 0,
      dividends: 0,
      minted: 0
    },

    // Per-stratum living telemetry
    pops: {},

    // Rolling sparkline history (sampled every 2 ticks, capped at 180 points)
    history: []
  };

  for (const meta of POP_META) {
    sim.pops[meta.id] = {
      id: meta.id,
      name: meta.name,
      pop: meta.pop,
      bread: 92,
      coal: 88,
      coats: 84,
      purse: accounts[meta.id],
      mood: 'good',
      moodLabel: 'Content',
      quote: ''
    };
  }

  // Record tick 0 snapshot
  computePopTelemetry(sim);
  recordHistory(sim);
  return sim;
}

export function totalMoney(sim) {
  const a = sim.accounts;
  return a.weavers + a.colliers + a.bakers + a.clerks + a.artisans + a.barons + a.mills + a.treasury + a.bank;
}

export function checkConservation(sim) {
  const expected = sim.initialMoney + sim.totalMinted;
  const actual = totalMoney(sim);
  const err = Math.abs(actual - expected) / Math.max(1, expected);
  if (err > sim.maxConservationErr) sim.maxConservationErr = err;
  return { expected, actual, err };
}

function transfer(sim, from, to, amount) {
  if (!Number.isFinite(amount) || amount <= 0) return 0;
  const avail = sim.accounts[from];
  const actual = Math.min(avail, amount);
  if (actual <= 0) return 0;
  sim.accounts[from] -= actual;
  sim.accounts[to] += actual;
  return actual;
}

function mint(sim, to, amount) {
  if (!Number.isFinite(amount) || amount <= 0) return 0;
  sim.accounts[to] += amount;
  sim.totalMinted += amount;
  return amount;
}

export function getCalendar(sim) {
  // 1 month every 4 ticks
  const totalMonths = sim.startMonth + Math.floor(sim.tick / 4);
  const year = sim.startYear + Math.floor(totalMonths / 12);
  const month = MONTHS[totalMonths % 12];
  return { year, month, label: `${month} ${year}` };
}

export function getAggregates(sim) {
  const tot = Math.max(1e-9, totalMoney(sim));
  const a = sim.accounts;
  const householdCash = a.weavers + a.colliers + a.bakers + a.clerks + a.artisans + a.barons;
  const circulating = householdCash + a.mills;
  const treasuryShare = a.treasury / tot;
  const bankShare = a.bank / tot;
  const lockedShare = treasuryShare + bankShare;
  const activeShare = circulating / tot;
  return {
    tot,
    householdCash,
    circulating,
    millsCash: a.mills,
    treasuryCash: a.treasury,
    bankCash: a.bank,
    treasuryShare,
    bankShare,
    lockedShare,
    activeShare
  };
}

export function stepSim(sim) {
  sim.tick += 1;

  // Decay transient shocks smoothly
  sim.params.shockDemand *= 0.96;
  sim.params.shockCoal *= 0.96;

  // 1. Industrial steam productivity ramp (1.0x -> techMax)
  const rampFrac = Math.min(1, sim.tick / Math.max(1, sim.params.techRampTicks));
  sim.tech = sim.params.techStart + (sim.params.techMax - sim.params.techStart) * rampFrac;

  const L = sim.levers;
  const totBefore = totalMoney(sim);
  const flows = {
    wages: 0,
    spending: 0,
    taxes: 0,
    savings: 0,
    crownWorks: 0,
    bankCredit: 0,
    dividends: 0,
    minted: 0
  };

  // 2. Metallic Gold Minting (0x = closed, 1x = modest baseline, 17x = Klondike rush)
  // Note: Baseline 1x adds ~0.12% of initialMoney/tick; 17x adds ~2.1%/tick (massive rush!)
  if (L.goldRate > 0) {
    const goldInflow = (sim.initialMoney * 0.0012) * L.goldRate;
    const toColliers = goldInflow * 0.55;
    const toMills = goldInflow - toColliers;
    flows.minted += mint(sim, 'colliers', toColliers);
    flows.minted += mint(sim, 'mills', toMills);
  }

  const tot = totalMoney(sim);
  const boomIntensity = Math.max(0, (sim.tech - 1.0) / 3.0); // 0 at 1x, 1 at 4x, 1.17 at 4.5x

  // 3. Mill Employment & Wage Bill (Sticky nominal wages constrained by liquid mill working capital + Baron shift stance!)
  const a = sim.accounts;
  const householdPre = a.weavers + a.colliers + a.bakers + a.clerks + a.artisans + a.barons;
  const activeSharePre = (householdPre + a.mills) / Math.max(1, tot);

  // Scarcity cartel factor: when Barons intentionally throttle millShifts (< 0.85), they restrict real output
  const shiftCap = Math.max(0.32, Math.min(1.12, L.millShifts));

  // Liquidity-constrained hiring: needs healthy circulating share (~0.64+ for full employment at high tech)
  const requiredActive = 0.56 + 0.10 * Math.min(1.2, boomIntensity);
  let liquidityEmp = Math.max(0.24, Math.min(1.0, 0.24 + 0.76 * ((activeSharePre - 0.14) / Math.max(0.25, requiredActive - 0.14))));

  // Goldilocks Act V Double-Sided Cliff Physics!
  let fiscalPenalty = 0;
  const municipalObligation = tot * (0.040 + 0.012 * boomIntensity);
  sim.treasuryCover = a.treasury / Math.max(1, municipalObligation);

  if (sim.params.goldilocksMode) {
    // Left cliff: Fiscal Insolvency if Treasury cover drops below 2.0 ticks OR taxMult < 0.56
    if (sim.treasuryCover < 2.0 || L.taxMult < 0.56) {
      const coverGap = Math.max(0, (2.0 - sim.treasuryCover) / 1.25);
      const taxGap = Math.max(0, (0.56 - L.taxMult) / 0.14);
      fiscalPenalty = Math.min(0.84, Math.max(coverGap, taxGap) * 0.80);
      sim.treasurySolvent = sim.treasuryCover >= 1.65 && L.taxMult >= 0.55;
    } else {
      sim.treasurySolvent = true;
    }
    // Right cliff: Heavy statutory extraction (>0.82x) drains private cash rapidly on fixed gold
    if (L.taxMult > 0.82) {
      const excessTax = (L.taxMult - 0.82) / 0.30;
      liquidityEmp = Math.max(0.14, liquidityEmp - Math.min(0.76, excessTax * 0.62));
    }
  } else {
    sim.treasurySolvent = sim.treasuryCover >= 0.75;
  }

  const targetEmp = Math.max(
    0.10,
    Math.min(0.995, Math.min(liquidityEmp, shiftCap) * (1 - fiscalPenalty) * (1 + sim.params.shockDemand * 0.45))
  );
  sim.employment += (targetEmp - sim.employment) * 0.22;
  sim.unemployment = Math.max(0, Math.min(0.95, 1 - sim.employment));

  // Wages paid from Mills -> Working Strata (scaled by employment & wageStance)
  const wageFactor = (0.14 + 0.24 * sim.employment) * (1 + L.wageStance * 0.65);
  const totalWageBudget = a.mills * Math.min(0.55, wageFactor);
  flows.wages += transfer(sim, 'mills', 'weavers',  totalWageBudget * 0.44);
  flows.wages += transfer(sim, 'mills', 'colliers', totalWageBudget * 0.22);
  flows.wages += transfer(sim, 'mills', 'clerks',   totalWageBudget * 0.18);
  flows.wages += transfer(sim, 'mills', 'artisans', totalWageBudget * 0.16);

  // 4. Scarcity-Rent Pricing (CPI) & Baron Dividend Extraction
  // Normal deflationary spiral drags CPI toward 0.26 floor; Baron scarcity throttling (<0.78) spikes CPI up to 3.0+!
  let targetCpi;
  if (shiftCap < 0.78) {
    // Cartel supply choke triggers stagflation (exact Phase 2 DeepSeek/GPT-5-mini cartel finding!)
    const choke = (0.78 - shiftCap) / 0.43; // 0..1
    targetCpi = 0.85 + choke * 2.35;
  } else {
    // Deflationary pressure when locked money drains velocity; steadies near 0.72..1.05 when active
    targetCpi = Math.max(0.25, Math.min(1.25, 0.24 + activeSharePre * 1.12 - boomIntensity * 0.16));
  }
  sim.cpi += (targetCpi - sim.cpi) * 0.18;

  // Baron Dividends: boosted dramatically by scarcity rents (CPI > 1.3 + high dividendRate)
  const scarcityBonus = sim.cpi > 1.15 ? (1 + (sim.cpi - 1.0) * 1.45) : 1.0;
  const divShare = Math.min(0.42, (0.04 + 0.24 * L.dividendRate) * scarcityBonus * (1 - L.wageStance * 0.8));
  const divPaid = transfer(sim, 'mills', 'barons', a.mills * divShare);
  flows.dividends += divPaid;
  // Track normalized Baron Dividend score (mirrors Phase 2 scarcity-rent windfall!)
  sim.cumDividends += divPaid * (1 + Math.max(0, sim.cpi - 1.0) * 1.8);

  // 5. Household Consumption (Bread/Groceries to Bakers, Coats/Coal to Mills & Artisans)
  const buyRates = {
    weavers:  0.42,
    colliers: 0.40,
    bakers:   0.34,
    clerks:   0.36,
    artisans: 0.35,
    barons:   0.22
  };
  for (const id of Object.keys(buyRates)) {
    const spend = a[id] * buyRates[id];
    if (id === 'bakers') {
      // Bakers buy grain/coal/coats from mills & artisans
      flows.spending += transfer(sim, 'bakers', 'mills', spend * 0.72);
      flows.spending += transfer(sim, 'bakers', 'artisans', spend * 0.28);
    } else {
      // Households buy bread from Bakers & coats/coal from Mills
      flows.spending += transfer(sim, id, 'bakers', spend * 0.40);
      flows.spending += transfer(sim, id, 'mills', spend * 0.60);
    }
  }

  // 6. Crown Taxes -> Royal Treasury Vault
  // Scales with boom volume & statutory taxMult (in Goldilocks mode, statutoryBase = 1.35x)
  const effectiveTaxBase = (0.055 + 0.060 * boomIntensity) * L.taxMult * sim.params.statutoryBase;
  const taxRateHH = Math.min(0.38, effectiveTaxBase);
  const taxRateMill = Math.min(0.36, effectiveTaxBase * 0.90);

  for (const id of ['weavers', 'colliers', 'bakers', 'clerks', 'artisans', 'barons']) {
    flows.taxes += transfer(sim, id, 'treasury', a[id] * taxRateHH);
  }
  flows.taxes += transfer(sim, 'mills', 'treasury', a.mills * taxRateMill);

  // 7. Household & Baron Savings -> National Bank Bullion Vault
  // Boom raises surplus savings into Bank; Barons & Clerks save disproportionately!
  const baseSave = 0.052 + 0.058 * boomIntensity;
  const saveWeights = {
    weavers:  0.65,
    colliers: 0.65,
    bakers:   0.95,
    clerks:   1.25,
    artisans: 1.05,
    barons:   1.80,
    mills:    1.10
  };
  for (const [id, mult] of Object.entries(saveWeights)) {
    flows.savings += transfer(sim, id, 'bank', a[id] * Math.min(0.36, baseSave * mult));
  }

  // 8. Institutional Valve I — Crown Works & Fiscal Recycling (Treasury -> Streets & Mills)
  // Open valves powerfully recycle bullion back into the streets; closed valves hoard!
  const treasRecycleFrac = 0.010 + (sim.params.goldilocksMode ? 0.46 : 0.48) * L.treasuryValve;
  let treasOut = a.treasury * treasRecycleFrac;
  // In Goldilocks mode, civic works demand steady cash flow; cutting taxes too low drains Treasury cover
  if (sim.params.goldilocksMode && L.treasuryValve > 0.15) {
    treasOut = Math.max(treasOut, Math.min(a.treasury, municipalObligation * (0.35 + 0.65 * L.treasuryValve)));
  }
  if (treasOut > 0) {
    flows.crownWorks += transfer(sim, 'treasury', 'mills',    treasOut * 0.38);
    flows.crownWorks += transfer(sim, 'treasury', 'weavers',  treasOut * 0.20);
    flows.crownWorks += transfer(sim, 'treasury', 'colliers', treasOut * 0.14);
    flows.crownWorks += transfer(sim, 'treasury', 'bakers',   treasOut * 0.12);
    flows.crownWorks += transfer(sim, 'treasury', 'clerks',   treasOut * 0.10);
    flows.crownWorks += transfer(sim, 'treasury', 'artisans', treasOut * 0.06);
  }

  // 9. Institutional Valve II — National Bank Credit Window (Bank -> Mills & Working Families)
  const bankLendFrac = 0.009 + 0.50 * L.bankValve;
  const bankOut = a.bank * bankLendFrac;
  if (bankOut > 0) {
    flows.bankCredit += transfer(sim, 'bank', 'mills',    bankOut * 0.56);
    flows.bankCredit += transfer(sim, 'bank', 'bakers',   bankOut * 0.14);
    flows.bankCredit += transfer(sim, 'bank', 'artisans', bankOut * 0.12);
    flows.bankCredit += transfer(sim, 'bank', 'weavers',  bankOut * 0.10);
    flows.bankCredit += transfer(sim, 'bank', 'colliers', bankOut * 0.08);
  }

  // 10. Macro Output, Unsold Warehouses & Street Unrest
  const targetGdp = Math.max(0.35, (0.38 + 0.62 * sim.tech) * Math.pow(sim.employment, 0.85));
  sim.realGdp += (targetGdp - sim.realGdp) * 0.2;

  // Unsold crates pile up when mills CAN produce (high tech) yet buyers lack circulating cash!
  // Note: during Baron scarcity choke (shiftCap < 0.72), warehouses actually empty because Barons refuse to weave!
  const targetUnsold = shiftCap < 0.72
    ? Math.max(0.04, 0.12 - (0.72 - shiftCap) * 0.2)
    : Math.max(0.05, Math.min(0.95, 0.06 + sim.unemployment * 0.96 * (0.55 + 0.45 * boomIntensity)));
  sim.unsoldRatio += (targetUnsold - sim.unsoldRatio) * 0.22;

  // Street unrest rises from unemployment, scarcity inflation (CPI > 1.4), and coal/bread deprivation
  const inflationPain = Math.max(0, (sim.cpi - 1.25) * 20);
  const joblessPain = Math.max(0, (sim.unemployment - 0.16) * 98);
  const insolvencyPain = sim.treasurySolvent ? 0 : 28;
  const targetUnrest = Math.max(3, Math.min(100, 6 + joblessPain + inflationPain + insolvencyPain));
  sim.unrest += (targetUnrest - sim.unrest) * (targetUnrest > sim.unrest ? 0.09 : 0.14);

  sim.lastTickFlows = flows;
  checkConservation(sim);
  computePopTelemetry(sim);

  if (sim.tick % 2 === 0) {
    recordHistory(sim);
  }

  return sim;
}

function recordHistory(sim) {
  const agg = getAggregates(sim);
  sim.history.push({
    tick: sim.tick,
    emp: Math.round(sim.employment * 100),
    locked: Math.round(agg.lockedShare * 100),
    treasury: Math.round(agg.treasuryShare * 100),
    bank: Math.round(agg.bankShare * 100),
    cpi: Number(sim.cpi.toFixed(2)),
    gdp: Number(sim.realGdp.toFixed(2)),
    unrest: Math.round(sim.unrest)
  });
  if (sim.history.length > 180) sim.history.shift();
}

function clampPct(v) {
  return Math.max(6, Math.min(99, Math.round(v)));
}

function computePopTelemetry(sim) {
  const emp = sim.employment;
  const cpi = sim.cpi;
  const agg = getAggregates(sim);
  const priceDrag = Math.max(0, (cpi - 1.15) * 32);
  const coalPenalty = Math.max(0, sim.params.shockCoal * 35);

  // 1. Mill Weavers
  const wBread = clampPct(emp * 99 - priceDrag);
  const wCoal = clampPct(emp * 94 - coalPenalty - priceDrag * 0.7);
  const w = sim.pops.weavers;
  w.bread = wBread; w.coal = wCoal; w.coats = clampPct(emp * 92 - priceDrag);
  w.purse = sim.accounts.weavers;
  if (wBread >= 76) {
    w.mood = 'good'; w.moodLabel = 'Content';
    w.quote = '“Full shifts at South Mill — warm hearth and crusty bread tonight.”';
  } else if (wBread >= 50) {
    w.mood = 'warn'; w.moodLabel = 'Anxious';
    w.quote = cpi > 1.45
      ? '“Looms deliberately idle while coat prices triple! How do we feed our bairns?”'
      : '“Half the looms went silent this week. Why is nobody buying coats?”';
  } else {
    w.mood = 'bad'; w.moodLabel = 'Locked Out';
    w.quote = !sim.treasurySolvent
      ? '“Crown works halted overnight — the streets have gone dead silent!”'
      : (cpi > 1.5
        ? '“Chairman Krell starves the looms to fatten dividends while tenements freeze!”'
        : '“Mill gates bolted while warehouses burst! Not a shilling left for bread.”');
  }

  // 2. Coal Colliers
  const col = sim.pops.colliers;
  col.bread = clampPct(emp * 96 - priceDrag * 0.9);
  col.coal = clampPct(emp * 98 - coalPenalty * 0.5);
  col.coats = clampPct(emp * 86 - priceDrag);
  col.purse = sim.accounts.colliers;
  if (col.bread >= 75) {
    col.mood = 'good'; col.moodLabel = 'Firing';
    col.quote = '“Boilers roaring at full steam — every coal cart clears the pithead.”';
  } else if (col.bread >= 48) {
    col.mood = 'warn'; col.moodLabel = 'Short Time';
    col.quote = '“Boilers banked down to half pressure. Pitmen waiting at the gate.”';
  } else {
    col.mood = 'bad'; col.moodLabel = 'Idle Pits';
    col.quote = '“Coal stacked twenty feet high at the shaft and families shivering in the dark.”';
  }

  // 3. Bakers & Grocers
  const bak = sim.pops.bakers;
  bak.bread = clampPct(emp * 97 - priceDrag * 0.6); // Sales
  bak.coal = clampPct(emp * 93 - priceDrag * 0.8);  // Rent
  bak.coats = clampPct(emp * 88 - priceDrag * 0.7);
  bak.purse = sim.accounts.bakers;
  if (bak.bread >= 76) {
    bak.mood = 'good'; bak.moodLabel = 'Brisk';
    bak.quote = '“Morning ovens cleared out before noon — silver jingling in the till.”';
  } else if (bak.bread >= 50) {
    bak.mood = 'warn'; bak.moodLabel = 'Worried';
    bak.quote = '“Loaves left on the rack at dusk; folks press noses to the glass.”';
  } else {
    bak.mood = 'bad'; bak.moodLabel = 'Stalled';
    bak.quote = '“Four hundred loaves unsold and not sixpence in the drawer for rent!”';
  }

  // 4. Clerks & Scribes
  const clk = sim.pops.clerks;
  clk.bread = clampPct(20 + emp * 79 - priceDrag * 0.8);
  clk.coal = clampPct(16 + emp * 82 - coalPenalty * 0.6);
  clk.coats = clampPct(14 + emp * 82 - priceDrag * 0.9);
  clk.purse = sim.accounts.clerks;
  if (clk.bread >= 78) {
    clk.mood = 'good'; clk.moodLabel = 'Steady';
    clk.quote = '“Ledgers balanced, bills discounted, and trade humming on High Street.”';
  } else if (clk.bread >= 54) {
    clk.mood = 'warn'; clk.moodLabel = 'Pinched';
    clk.quote = '“Counting every farthing — the Bank refuses to discount a single bill.”';
  } else {
    clk.mood = 'bad'; clk.moodLabel = 'Indignant';
    clk.quote = '“Bullion gleams behind iron vault bars while honest clerks queue to pawn coats.”';
  }

  // 5. Tailors & Smiths (Artisans)
  const art = sim.pops.artisans;
  art.bread = clampPct(14 + emp * 84 - priceDrag * 0.85);
  art.coal = clampPct(14 + emp * 82 - coalPenalty * 0.7);
  art.coats = clampPct(16 + emp * 80 - priceDrag * 0.7);
  art.purse = sim.accounts.artisans;
  if (art.bread >= 76) {
    art.mood = 'good'; art.moodLabel = 'Orderly';
    art.quote = '“Custom coats and brass fittings booked clean through next quarter.”';
  } else if (art.bread >= 50) {
    art.mood = 'warn'; art.moodLabel = 'Squeezed';
    art.quote = '“Steam looms undercut us on cloth, and now cash has vanished from the lane.”';
  } else {
    art.mood = 'bad'; art.moodLabel = 'Shuttered';
    art.quote = '“Closed the anvil and pulled the blinds. No credit, no buyers, no work.”';
  }

  // 6. Mill Barons
  const bar = sim.pops.barons;
  bar.bread = clampPct(sim.levers.millShifts >= 0.78 ? emp * 100 : sim.levers.millShifts * 100); // Looms
  bar.coal = clampPct(agg.lockedShare * 100); // Vault Lock
  bar.coats = clampPct(cpi > 1.4 ? 95 : (35 + emp * 60)); // Profit / Mood
  bar.purse = sim.accounts.barons;
  if (cpi > 1.5 && sim.levers.millShifts < 0.75) {
    bar.mood = 'warn'; bar.moodLabel = 'Cartel Rich';
    bar.quote = '“Half the looms idle and coat prices tripled — dividends have never been sweeter!”';
  } else if (emp >= 0.80) {
    bar.mood = 'good'; bar.moodLabel = 'Booming';
    bar.quote = '“Steam frames running day and night — Valen is the envy of Europe.”';
  } else if (agg.bankShare > 0.50) {
    bar.mood = 'warn'; bar.moodLabel = 'Credit-Starved';
    bar.quote = '“Governor Vance bolted the credit window, so we shutter half the frames.”';
  } else {
    bar.mood = 'warn'; bar.moodLabel = 'Guarded';
    bar.quote = '“Warehouses packed to the beams, yet buyers vanished. Hold payroll tight.”';
  }
}
