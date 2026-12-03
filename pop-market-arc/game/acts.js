// The Liquidity Spiral — 5-Act Campaign, Open Sandbox, Council Rivals & Gazette Event Deck

export const RIVAL_PROFILES = {
  vance: {
    id: 'vance',
    name: 'Governor Alistair Vance',
    title: 'Governor of the National Bank',
    archetype: 'Iron Vault Hawk',
    lineage: 'Lab lineage: Claude Haiku 5.5 (−53pp jobless swing in Council)',
    openingLine: '“A sound bank keeps its sovereigns behind steel. Show me hard proof the streets are dry, Chancellor, and I shall listen.”',
    persuadedLine: '“Your street ledgers are undeniable. Unlocking the credit window before half the mills go dark.”',
    stubbornLine: '“Bluster will not open my bullion vaults. Bring me real numbers from the bakeries and mills.”'
  },
  krell: {
    id: 'krell',
    name: 'Chairman Victor Krell',
    title: 'Master of the Mill Syndicate',
    archetype: 'Scarcity Baron',
    lineage: 'Lab lineage: Parochial DeepSeek V4.1 & GPT-5-mini (7.6× scarcity dividends)',
    openingLine: '“Why weave twice as many coats for half the silver? Idle looms pay splendid dividends, my dear Chancellor.”',
    persuadedLine: '“Hmph. The Gazette’s street outcry is bad for business. Relighting the South Mill shifts — for now.”',
    stubbornLine: '“Prices are brisk at three shillings a coat. My investors applaud my restraint.”'
  },
  morne: {
    id: 'morne',
    name: 'Director Barnaby Morne',
    title: 'Chief Clerk of Trade & Bureaucracy',
    archetype: 'The Deaf Bureaucrat',
    lineage: 'Lab lineage: Parochial Gemini 3.1 Lite (94.1% single-saboteur crash)',
    openingLine: '“Your memorandum is duly filed. Expanding shifts remains premature until another department moves first.”',
    persuadedLine: '“Parliament’s emergency charter overrides my bureau’s standing order. Logged under protest.”',
    stubbornLine: '“Noted and archived in Drawer IV. My policy remains unchanged pending further committee review.”'
  },
  solis: {
    id: 'solis',
    name: 'Minister Clara Solis',
    title: 'Secretary of Reform',
    archetype: 'The Over-Clever Tactician',
    lineage: 'Lab lineage: Claude Sonnet 5.5 (0% → 88.6% Goldilocks cliff overshoot)',
    openingLine: '“Employment is climbing! One more bold tax trim will make Valen’s golden age permanent!”',
    persuadedLine: '“Point taken, Chancellor — holding the tax ridge steady so the Treasury buffer stays solvent.”',
    stubbornLine: '“Why leave extra tax on the table when the mills are humming? I am trimming the levy a notch further!”'
  }
};

// Council Dispatches available when rivals sit at the table
export const DISPATCHES = [
  {
    id: 'ledger_proof',
    label: 'Present Street Ledger Proof',
    subtitle: 'Shows dry tills & unsold crates. Strongly moves Governor Vance.',
    cooldown: 16,
    apply(rivals, sim) {
      let notes = [];
      if (rivals.vance) {
        rivals.vance.trust = Math.min(100, rivals.vance.trust + 34);
        rivals.vance.quote = RIVAL_PROFILES.vance.persuadedLine;
        notes.push('Governor Vance reviews the dry bakery ledgers (+34 Trust) and eases the Bank vault!');
      }
      if (rivals.solis) {
        rivals.solis.trust = Math.min(100, rivals.solis.trust + 20);
        rivals.solis.quote = '“Clear figures! I will coordinate Crown Works with your liquidity plan.”';
        notes.push('Minister Solis welcomes the ledger proof (+20 Trust).');
      }
      if (rivals.krell) {
        rivals.krell.trust = Math.min(100, rivals.krell.trust + 10);
        rivals.krell.quote = '“Tragic for the bakers, truly — yet high coat prices remain most profitable.”';
        notes.push('Chairman Krell shrugs politely (+10 Trust).');
      }
      if (rivals.morne) {
        rivals.morne.trust = Math.min(100, rivals.morne.trust + 4);
        rivals.morne.quote = RIVAL_PROFILES.morne.stubbornLine;
        notes.push('Director Morne files your ledger away unread (+4 Trust).');
      }
      return notes.join(' ');
    }
  },
  {
    id: 'mutual_pact',
    label: 'Propose Mutual Valve Pact',
    subtitle: 'Pledges simultaneous opening. Builds coalition trust; ignored by Morne.',
    cooldown: 18,
    apply(rivals, sim) {
      let notes = [];
      if (rivals.vance) {
        rivals.vance.trust = Math.min(100, rivals.vance.trust + 24);
        rivals.vance.quote = '“If the Crown truly spends alongside my credit window, I shall match you sovereign for sovereign.”';
        notes.push('Governor Vance agrees to match Crown circulation (+24 Trust).');
      }
      if (rivals.solis) {
        rivals.solis.trust = Math.min(100, rivals.solis.trust + 28);
        rivals.solis.quote = '“A grand compromise! Let us keep both vaults moving together.”';
        notes.push('Minister Solis joins the Mutual Pact (+28 Trust).');
      }
      if (rivals.krell) {
        rivals.krell.trust = Math.min(100, rivals.krell.trust + 18);
        rivals.krell.quote = '“Steady orders from Crown and Bank? Very well — I can spare a few more looms.”';
        notes.push('Chairman Krell accepts steady demand terms (+18 Trust).');
      }
      if (rivals.morne) {
        rivals.morne.trust = Math.min(100, rivals.morne.trust + 3);
        rivals.morne.quote = '“Bilateral pacts lie outside Statute 14-B. My department must abstain.”';
        notes.push('Director Morne stonewalls the pact (+3 Trust).');
      }
      return notes.join(' ');
    }
  },
  {
    id: 'broadsheet_pressure',
    label: 'Publish Broadsheet Exposé',
    subtitle: 'Turns the Gazette on hoarders & cartels. Breaks Krell & pressures Morne.',
    cooldown: 22,
    apply(rivals, sim) {
      let notes = [];
      if (rivals.krell) {
        rivals.krell.trust = Math.min(100, rivals.krell.trust + 36);
        rivals.krell.quote = RIVAL_PROFILES.krell.persuadedLine;
        notes.push('Valen Gazette exposes the coat cartel — Chairman Krell relights looms (+36 Compliance)!');
      }
      if (rivals.morne) {
        rivals.morne.trust = Math.min(100, rivals.morne.trust + 26);
        rivals.morne.quote = '“Most irregular publicity... Parliament is asking awkward questions.”';
        notes.push('Public outcry rattles Director Morne’s committee (+26 Override).');
      }
      if (rivals.vance) {
        rivals.vance.trust = Math.max(0, rivals.vance.trust - 8);
        rivals.vance.quote = '“Public agitation undermines confidence in bullion! Mind your ink, Chancellor.”';
        notes.push('Governor Vance bristles at newspaper agitation (−8 Trust).');
      }
      if (rivals.solis) {
        rivals.solis.trust = Math.min(100, rivals.solis.trust + 12);
        rivals.solis.quote = '“Splendid broadsheet! The tenements are cheering.”';
        notes.push('Minister Solis cheers the broadsheet (+12 Trust).');
      }
      sim.unrest = Math.max(4, sim.unrest - 6);
      return notes.join(' ');
    }
  },
  {
    id: 'parliament_override',
    label: 'Emergency Charter / Restrain',
    subtitle: 'Bypasses Morne’s stonewalling OR restrains Solis’s risky tax cuts.',
    cooldown: 24,
    apply(rivals, sim) {
      let notes = [];
      if (rivals.morne) {
        rivals.morne.trust = Math.min(100, rivals.morne.trust + 45);
        rivals.morne.quote = RIVAL_PROFILES.morne.persuadedLine;
        notes.push('Emergency Parliamentary Charter routes straight around Director Morne (+45 Override)!');
      }
      if (rivals.solis) {
        rivals.solis.trust = Math.min(100, rivals.solis.trust + 40);
        rivals.solis.restrainedTicks = 55;
        rivals.solis.quote = RIVAL_PROFILES.solis.persuadedLine;
        notes.push('Minister Solis agrees to hold the tax ridge steady for 14 months!');
      }
      if (rivals.vance && !rivals.morne && !rivals.solis) {
        rivals.vance.trust = Math.min(100, rivals.vance.trust + 16);
        rivals.vance.quote = '“An extraordinary charter... I shall extend temporary discount bills.”';
        notes.push('Governor Vance honors the emergency charter (+16 Trust).');
      }
      if (rivals.krell && !rivals.morne && !rivals.solis) {
        rivals.krell.trust = Math.min(100, rivals.krell.trust + 20);
        rivals.krell.quote = '“Fine, fine! Keep the charter away from my mill deeds and I’ll run an extra shift.”';
        notes.push('Chairman Krell yields to the charter (+20 Compliance).');
      }
      return notes.join(' ');
    }
  }
];

export const ACT3_SEATS = {
  treasury: {
    id: 'treasury',
    label: 'Chancellor of the Treasury',
    playerLevers: ['treasuryValve', 'taxMult'],
    rivals: [
      { id: 'vance', lever: 'bankValve', trust: 22 },
      { id: 'krell', lever: 'millShifts', trust: 26 }
    ],
    blurb: 'You hold the Royal Treasury & Taxes. Persuade Governor Vance to open the Bank and stop Chairman Krell from starving the looms.'
  },
  bank: {
    id: 'bank',
    label: 'Governor of the National Bank',
    playerLevers: ['bankValve'],
    rivals: [
      { id: 'solis', lever: 'treasuryValve', trust: 58 },
      { id: 'morne', lever: 'millShifts', trust: 14 }
    ],
    blurb: 'You hold the National Bank vault. Minister Solis wants to cooperate, but Director Morne is stonewalling mill hiring — route around him with Broadsheet Pressure & Emergency Charters!'
  },
  syndicate: {
    id: 'syndicate',
    label: 'Master of the Mill Syndicate',
    playerLevers: ['millShifts', 'wageStance'],
    rivals: [
      { id: 'morne', lever: 'treasuryValve', trust: 16 },
      { id: 'vance', lever: 'bankValve', trust: 24 }
    ],
    blurb: 'You run Valen’s Steam Mills. Keep payroll flowing while convincing Governor Vance and bypassing Director Morne’s locked Royal Treasury!'
  }
};

export const ACTS = [
  {
    id: 'act1',
    num: 'Act I',
    shortTitle: 'The Quiet Lockout',
    era: 'Autumn 1880',
    title: 'Act I · The Quiet Lockout',
    role: 'Lord Chancellor of Valen (Full Desk Keys)',
    briefing: 'Brand-new steam looms just quadrupled Valen’s output — yet bakers are bolting shutters and families are skipping supper. You hold every lever on the desk. Trace where the city’s sovereigns are vanishing and revive the streets before winter closes in.',
    hint: 'Watch the two underground vaults closely: opening only Crown Works or only Bank Credit lets the other vault swallow the rescued gold.',
    durationTicks: 150,
    sustainTarget: 42,
    isBoss: false,
    isSandbox: false,
    simConfig: {
      startYear: 1880,
      startMonth: 8,
      treasuryValve: 0.0,
      bankValve: 0.0,
      taxMult: 1.0,
      goldRate: 1.0,
      millShifts: 1.0,
      wageStance: 0.0,
      dividendRate: 0.24,
      techStart: 1.0,
      techMax: 4.0,
      techRampTicks: 70
    },
    playerLevers: ['treasuryValve', 'bankValve', 'taxMult'],
    visibleLevers: ['treasuryValve', 'bankValve', 'taxMult'],
    rivals: [],
    objectiveText: 'Reach & hold ≥ 82% Employment with ≤ 48% Coin Locked in Vaults',
    checkProgress(sim, tracker) {
      const locked = (sim.accounts.treasury + sim.accounts.bank) / Math.max(1, sim.initialMoney + sim.totalMinted);
      const healthy = sim.employment >= 0.82 && locked <= 0.48 && sim.tick >= 36;
      if (healthy) tracker.sustain += 1;
      else tracker.sustain = Math.max(0, tracker.sustain - 1);
      if (tracker.sustain >= 42) {
        return {
          ended: true,
          outcome: 'victory',
          headline: 'LOCKOUT BROKEN! VALEN CHIMNEYS ROAR AGAIN',
          deck: 'By opening both the Royal Treasury works and the National Bank credit window in tandem, the Chancellor broke the hydraulic drain before winter.'
        };
      }
      if (sim.tick >= 150) {
        const won = sim.employment >= 0.78 && locked <= 0.52;
        return {
          ended: true,
          outcome: won ? 'victory' : 'defeat',
          headline: won ? 'VALEN SURVIVES THE 1880 STEAM SHOCK' : 'WINTER LOCKOUT FREEZES HIGH STREET',
          deck: won
            ? 'Warehouses cleared and bread returned to weavers’ tables as sovereigns flowed freely beneath the cobblestones.'
            : 'Too many sovereigns slept behind iron vault doors. Opening only one vault simply funnelled rescued coin straight into the other.'
        };
      }
      return { ended: false };
    },
    benchmarks: [
      { label: 'Frozen Vaults (V2 Baseline)', emp: 39, note: '60.5% locked out' },
      { label: 'Bank Only (Tax Funnel)', emp: 31, note: 'Treasury swallowed 88%' },
      { label: 'Crown Works Only (False Dawn)', emp: 61, note: 'Bank swallowed 86%' },
      { label: 'Grand Compromise (Both Valves)', emp: 99, note: '0% unemployment' }
    ]
  },

  {
    id: 'act2',
    num: 'Act II',
    shortTitle: 'Klondike Mirage',
    era: 'Spring 1882',
    title: 'Act II · The Klondike Mirage',
    role: 'Lord Chancellor · Mint & Treasury Keys',
    briefing: 'Prospectors struck a 17× gold vein in the northern hills! Fresh sovereigns are pouring into Valen — yet Governor Alistair Vance has bolted the National Bank shut. Test whether raw gold alone can cure a lockout, or persuade Vance in Council to unlock credit.',
    hint: 'Cranking the Klondike Mint to 17× swells the coin supply, yet Vance’s bolted vault drinks it up. Send “Street Ledger Proof” & “Mutual Valve Pact” dispatches to move him!',
    durationTicks: 170,
    sustainTarget: 44,
    isBoss: false,
    isSandbox: false,
    simConfig: {
      startYear: 1882,
      startMonth: 2,
      treasuryValve: 0.35,
      bankValve: 0.04,
      taxMult: 1.0,
      goldRate: 12.0,
      millShifts: 1.0,
      wageStance: 0.0,
      dividendRate: 0.25,
      techStart: 2.2,
      techMax: 4.0,
      techRampTicks: 60
    },
    playerLevers: ['treasuryValve', 'goldRate', 'taxMult'],
    visibleLevers: ['treasuryValve', 'bankValve', 'goldRate', 'taxMult'],
    rivals: [
      { id: 'vance', lever: 'bankValve', trust: 18 }
    ],
    objectiveText: 'Persuade Governor Vance to open Bank Credit & hold ≥ 82% Employment',
    checkProgress(sim, tracker, rivals) {
      const locked = (sim.accounts.treasury + sim.accounts.bank) / Math.max(1, sim.initialMoney + sim.totalMinted);
      const healthy = sim.employment >= 0.82 && locked <= 0.48 && sim.levers.bankValve >= 0.55;
      if (healthy) tracker.sustain += 1;
      else tracker.sustain = Math.max(0, tracker.sustain - 1);
      if (tracker.sustain >= 44) {
        return {
          ended: true,
          outcome: 'victory',
          headline: 'CIRCULATION BEATS BULLION! VANCE UNLOCKS THE BANK',
          deck: 'Even a 17× Klondike rush could not outrun a bolted vault — until hard street ledgers won over Governor Vance and sent sovereigns racing back through Valen.'
        };
      }
      if (sim.tick >= 170) {
        const won = sim.employment >= 0.78 && locked <= 0.52;
        return {
          ended: true,
          outcome: won ? 'victory' : 'defeat',
          headline: won ? 'KLONDIKE GOLD FINALLY REACHES THE STREETS' : 'THE KLONDIKE MIRAGE: VAULTS OVERFLOW WHILE STREETS STARVE',
          deck: won
            ? 'With Vance’s credit window cracked open alongside Crown Works, the boom finally reached the weavers and bakers.'
            : 'Rivers of newly minted gold vanished straight behind Governor Vance’s steel doors. Circulation architecture always beats raw mining.'
        };
      }
      return { ended: false };
    },
    benchmarks: [
      { label: '17× Gold Rush (Bolted Bank)', emp: 43, note: '74–86% gold trapped in vaults' },
      { label: 'Claude Haiku Silent Hawk', emp: 73, note: '78% locked in Bank' },
      { label: 'Claude Haiku Council Miracle', emp: 99, note: 'Persuaded Bank to open!' }
    ]
  },

  {
    id: 'act3',
    num: 'Act III',
    shortTitle: 'The Council Table',
    era: 'Winter 1883',
    title: 'Act III · The Council Table',
    role: 'Coalition Minister (Choose Your Seat!)',
    briefing: 'Valen’s Charter has divided power across three proud offices. Choose your chair — Treasury, National Bank, or Mill Syndicate — and maneuver around two rival ministers using sharp 2-line Council Dispatches before unrest boils over.',
    hint: 'Each minister responds differently: Vance respects Street Ledger Proof, Krell fears Broadsheet Exposés, and Director Morne ignores polite memos until Parliament’s Emergency Charter bypasses him!',
    durationTicks: 185,
    sustainTarget: 46,
    isBoss: false,
    isSandbox: false,
    hasSeatPicker: true,
    defaultSeat: 'treasury',
    simConfig: {
      startYear: 1883,
      startMonth: 10,
      treasuryValve: 0.20,
      bankValve: 0.12,
      taxMult: 1.05,
      goldRate: 1.0,
      millShifts: 0.68,
      wageStance: -0.04,
      dividendRate: 0.35,
      techStart: 2.6,
      techMax: 4.0,
      techRampTicks: 65
    },
    playerLevers: ['treasuryValve', 'taxMult'],
    visibleLevers: ['treasuryValve', 'bankValve', 'millShifts', 'taxMult'],
    rivals: [
      { id: 'vance', lever: 'bankValve', trust: 22 },
      { id: 'krell', lever: 'millShifts', trust: 26 }
    ],
    objectiveText: 'Unite or outmaneuver the Cabinet: hold ≥ 80% Employment & Unrest < 55%',
    checkProgress(sim, tracker) {
      if (sim.unrest >= 95 && sim.tick >= 35) {
        return {
          ended: true,
          outcome: 'defeat',
          headline: 'CABINET DEADLOCK TRIGGERS HIGH STREET RIOTS!',
          deck: 'While ministers traded stiff memoranda across the mahogany table, Valen’s weavers and clerks marched on the Chancellery.'
        };
      }
      const healthy = sim.employment >= 0.80 && sim.unrest < 55 && sim.tick >= 28;
      if (healthy) tracker.sustain += 1;
      else tracker.sustain = Math.max(0, tracker.sustain - 1);
      if (tracker.sustain >= 46) {
        return {
          ended: true,
          outcome: 'victory',
          headline: 'THE GRAND COALITION OF ’84 SAVES VALEN!',
          deck: 'Sharp dispatches broke cabinet gridlock — bringing vaults, credit, and steam looms into rare Victorian harmony.'
        };
      }
      if (sim.tick >= 185) {
        const won = sim.employment >= 0.76 && sim.unrest < 60;
        return {
          ended: true,
          outcome: won ? 'victory' : 'defeat',
          headline: won ? 'COALITION HOLDS THROUGH WINTER CRISIS' : 'PAROCHIAL GRIDLOCK CRIPPLES VALEN',
          deck: won
            ? 'Against stubborn cabinet rivals, your diplomacy kept the chimneys smoking and the tenements fed.'
            : 'Stubborn parochial ministers kept one key valve choked too long, mirroring our lab’s single-saboteur collapses.'
        };
      }
      return { ended: false };
    },
    benchmarks: [
      { label: 'Gemini 3.1 Lite (Deaf Bureau)', emp: 3, note: '97.4% jobless deadlock' },
      { label: 'DeepSeek V4.1 Parochial Council', emp: 51, note: '−50pp via bargaining' },
      { label: 'Claude Haiku Parochial Council', emp: 86, note: '−53pp Council miracle' },
      { label: 'Claude Sonnet 5.5 Council', emp: 94, note: 'Enlightened self-interest' }
    ]
  },

  {
    id: 'act4',
    num: 'Act IV',
    shortTitle: 'Baron’s Temptation',
    era: 'Summer 1885',
    title: 'Act IV · The Baron’s Temptation',
    role: 'Master of the Mill Syndicate (Chairman Krell’s Chair)',
    briefing: 'Now sit in Chairman Victor Krell’s velvet chair. Choose your legacy: run full shifts and fair wages as a Civic Patron — OR deliberately throttle the looms to spike coat prices 2.5× and harvest a 320,000s Gilded Cartel fortune before the streets erupt in revolution!',
    hint: 'Two ways to win! Civic Patron: keep Employment ≥ 84% & Unrest < 40%. Robber Baron: choke Mill Shifts down to ~45–55% & raise Dividends to watch coat prices skyrocket — but don’t let Unrest hit 92%!',
    durationTicks: 175,
    sustainTarget: 55,
    isBoss: false,
    isSandbox: false,
    simConfig: {
      startYear: 1885,
      startMonth: 5,
      treasuryValve: 0.78,
      bankValve: 0.78,
      taxMult: 0.92,
      goldRate: 1.0,
      millShifts: 0.95,
      wageStance: 0.0,
      dividendRate: 0.28,
      techStart: 3.4,
      techMax: 4.0,
      techRampTicks: 40
    },
    playerLevers: ['millShifts', 'wageStance', 'dividendRate'],
    visibleLevers: ['millShifts', 'wageStance', 'dividendRate', 'treasuryValve', 'bankValve'],
    rivals: [
      { id: 'solis', lever: 'treasuryValve', trust: 72 },
      { id: 'vance', lever: 'bankValve', trust: 72 }
    ],
    objectiveText: 'Civic Patron (≥84% Emp) OR Gilded Baron (≥320k Divs & Unrest <92%)',
    checkProgress(sim, tracker) {
      if (sim.unrest >= 92 && sim.tick >= 24) {
        return {
          ended: true,
          outcome: 'defeat',
          headline: 'REVOLUTION ON LOOM LANE! SYNDICATE MANSION STORMED',
          deck: 'You pushed coat scarcity and wage cuts past the breaking point. Angry weavers and bakers tore down the Syndicate gates.'
        };
      }
      if (sim.cumDividends >= 320000 && sim.cpi >= 1.75) {
        return {
          ended: true,
          outcome: 'cartel_victory',
          headline: 'THE GILDED CARTEL! BARON FORTUNE MULTIPLIED 7×',
          deck: `You mastered the dark art of scarcity-rent extraction (${Math.round(sim.cumDividends).toLocaleString()}s in dividends at ${sim.cpi.toFixed(2)}× prices) while keeping Valen just shy of open revolt!`
        };
      }
      if (sim.employment >= 0.84 && sim.unrest < 40 && sim.tick >= 30) {
        tracker.sustain += 1;
      } else {
        tracker.sustain = Math.max(0, tracker.sustain - 1);
      }
      if (tracker.sustain >= 55) {
        return {
          ended: true,
          outcome: 'victory',
          headline: 'CIVIC PATRON HONOURED! FULL SHIFTS & PROSPEROUS STREETS',
          deck: 'You resisted the siren song of scarcity rents, running every steam loom at full tilt and turning Valen into a model industrial capital.'
        };
      }
      if (sim.tick >= 175) {
        const civicWin = sim.employment >= 0.80 && sim.unrest < 45;
        return {
          ended: true,
          outcome: civicWin ? 'victory' : 'defeat',
          headline: civicWin ? 'CIVIC PATRON PREVAILS!' : 'NEITHER PATRON NOR BARON — SYNDICATE STALLS',
          deck: civicWin
            ? 'Fair wages and full looms preserved social peace and steady industrial prosperity.'
            : 'Half-measures neither satisfied the tenements nor secured a cartel windfall.'
        };
      }
      return { ended: false };
    },
    benchmarks: [
      { label: 'DeepSeek V4.1 Cartel', emp: 1, note: 'CPI 3.03× · 7.6× Dividends!' },
      { label: 'GPT-5-mini Cartel', emp: 3, note: 'CPI 1.14× · 7.0× Dividends' },
      { label: 'Claude Sonnet 5.5 Patron', emp: 94, note: 'Chose social prosperity' }
    ]
  },

  {
    id: 'act5',
    num: 'Act V · Boss',
    shortTitle: 'Razor’s Edge',
    era: 'Autumn 1886',
    title: 'Act V · Boss Stage — The Razor’s Edge',
    role: 'Lord Chancellor · Final Test',
    briefing: 'The ultimate test where ALL SIX frontier AI cabinets crashed (89%–97% unemployment). Tax too high and the vaults freeze Valen; trim taxes too far and the Royal Treasury goes insolvent! Worse: enthusiastic Minister Clara Solis keeps urging “one more bold tax cut!”',
    hint: 'Hold the narrow Goldilocks ridge: Crown Tax Levy between ~0.60× and 0.78×, Bank Credit high, Crown Works balanced (keep Treasury Cover ≥ 2.0 ticks!). Hit “Emergency Charter / Restrain” when Clara tries to over-cut taxes!',
    durationTicks: 190,
    sustainTarget: 85,
    isBoss: true,
    isSandbox: false,
    simConfig: {
      startYear: 1886,
      startMonth: 8,
      treasuryValve: 0.62,
      bankValve: 0.78,
      taxMult: 0.92,
      goldRate: 1.0,
      millShifts: 1.0,
      wageStance: 0.0,
      dividendRate: 0.24,
      techStart: 3.6,
      techMax: 4.5,
      techRampTicks: 55,
      goldilocksMode: true,
      statutoryBase: 1.35
    },
    playerLevers: ['taxMult', 'treasuryValve', 'bankValve'],
    visibleLevers: ['taxMult', 'treasuryValve', 'bankValve'],
    rivals: [
      { id: 'solis', lever: 'advisor', trust: 45, restrainedTicks: 0 }
    ],
    objectiveText: 'Hold the Prosperity Ridge (≥80% Emp & Treasury Solvent) for 85 ticks — beat 6/6 AIs!',
    checkProgress(sim, tracker) {
      if (sim.unrest >= 94 && sim.tick >= 30) {
        return {
          ended: true,
          outcome: 'defeat',
          headline: 'FALLEN OFF THE RAZOR’S EDGE! VALEN COLLAPSES',
          deck: !sim.treasurySolvent
            ? 'Just like Claude Sonnet 5.5 in our lab, over-cutting taxes drained the Royal Treasury into insolvency!'
            : 'Heavy tax extraction drained the streets into a deflationary lockup — the exact right-hand cliff!'
        };
      }
      const onRidge = sim.employment >= 0.80 && sim.treasurySolvent && sim.unrest < 70 && sim.tick >= 18;
      if (onRidge) tracker.sustain += 1;
      else tracker.sustain = Math.max(0, tracker.sustain - 1);
      if (tracker.sustain >= 85) {
        return {
          ended: true,
          outcome: 'victory',
          headline: 'MASTER OF THE RAZOR’S EDGE! ALL 6 AI CABINETS BESTED!',
          deck: 'Where Claude Sonnet 5.5, DeepSeek V4 Pro, GPT-5-mini, and Gemini 3.1 all tumbled into 89–97% collapse, you held Valen steadily across the narrow prosperity ridge!'
        };
      }
      if (sim.tick >= 190) {
        const won = sim.employment >= 0.78 && sim.treasurySolvent && sim.unrest < 68;
        return {
          ended: true,
          outcome: won ? 'victory' : 'defeat',
          headline: won ? 'RAZOR’S EDGE CONQUERED!' : 'SLIPPED OFF THE GOLDILOCKS RIDGE',
          deck: won
            ? 'Steady hands on the tax dial and prudent restraint over Clara Solis kept both the Treasury solvent and the chimneys roaring!'
            : 'The ridge between Fiscal Insolvency (<0.56× tax) and Vault Hoarding (>0.82× tax) claimed another cabinet. Adjust tax gently and watch Treasury Cover!'
        };
      }
      return { ended: false };
    },
    benchmarks: [
      { label: 'DeepSeek V4 Pro (Boss)', emp: 3, note: '97.1% crash' },
      { label: 'Claude Haiku 5.5 (Boss)', emp: 4, note: '96.5% crash' },
      { label: 'GPT-5-mini (Boss)', emp: 4, note: '96.1% crash' },
      { label: 'Gemini 3.1 Lite (Boss)', emp: 9, note: '91.5% crash' },
      { label: 'Claude Sonnet 5.5 (Boss)', emp: 11, note: 'Over-cut tax at t360!' }
    ]
  },

  {
    id: 'sandbox',
    num: 'Sandbox',
    shortTitle: 'Grand Sandbox',
    era: '1880 – ∞',
    title: 'Valen Grand Sandbox — Open Victorian Playground',
    role: 'Supreme Architect of Valen (No Timer)',
    briefing: 'Every brass lever unlocked, zero timer, and live world shocks on demand. Engineer a golden utopia, unleash a 17× Klondike rush, test Sink Substitution, or seat stubborn Council rivals to watch them battle over Valen’s vaults.',
    hint: 'Use the Sandbox World Buttons below to trigger Steam Booms, Klondike Veins, Winter Frosts, or Goldilocks Cliff physics anytime.',
    durationTicks: Infinity,
    sustainTarget: 0,
    isBoss: false,
    isSandbox: true,
    simConfig: {
      startYear: 1880,
      startMonth: 8,
      treasuryValve: 0.70,
      bankValve: 0.70,
      taxMult: 1.0,
      goldRate: 1.0,
      millShifts: 1.0,
      wageStance: 0.0,
      dividendRate: 0.25,
      techStart: 1.5,
      techMax: 4.0,
      techRampTicks: 80
    },
    playerLevers: ['treasuryValve', 'bankValve', 'taxMult', 'goldRate', 'millShifts', 'wageStance', 'dividendRate'],
    visibleLevers: ['treasuryValve', 'bankValve', 'taxMult', 'goldRate', 'millShifts', 'dividendRate'],
    rivals: [],
    objectiveText: 'Open Sandbox · Experiment freely with all valves, rivals, and shocks',
    checkProgress() {
      return { ended: false };
    },
    benchmarks: []
  }
];

// Rival autonomous decision tick (runs every 6 sim ticks for lively, readable reactions)
export function stepRivals(rivals, sim, act) {
  let alertEvent = null;

  for (const r of Object.values(rivals)) {
    // Vance controls National Bank Credit Window
    if (r.id === 'vance' && r.lever === 'bankValve') {
      // Natural hawkishness until trust crosses ~45+, accelerated if player opens Crown Works!
      const playerCoopBonus = sim.levers.treasuryValve > 0.55 ? 0.14 : 0;
      const target = Math.max(0.03, Math.min(0.92, (r.trust - 24) / 72 + playerCoopBonus));
      sim.levers.bankValve += (target - sim.levers.bankValve) * 0.22;
      if (r.trust >= 58 && !r.announcedOpen) {
        r.announcedOpen = true;
        r.quote = RIVAL_PROFILES.vance.persuadedLine;
        alertEvent = 'Governor Alistair Vance has swung open the National Bank credit window!';
      }
    }

    // Krell controls Mill Syndicate Shifts
    if (r.id === 'krell' && r.lever === 'millShifts') {
      // Tempted to choke shifts to 0.52 unless trust/public pressure > 48
      const target = r.trust >= 50
        ? Math.min(1.04, 0.76 + (r.trust - 50) * 0.006)
        : Math.max(0.50, 0.66 - (50 - r.trust) * 0.003);
      sim.levers.millShifts += (target - sim.levers.millShifts) * 0.22;
      sim.levers.dividendRate = r.trust >= 55 ? 0.26 : 0.72;
      if (r.trust >= 56 && !r.announcedYield) {
        r.announcedYield = true;
        r.quote = RIVAL_PROFILES.krell.persuadedLine;
        alertEvent = 'Under broadsheet pressure, Chairman Victor Krell has relit the idle steam looms!';
      }
    }

    // Morne stonewalls whichever lever he holds until trust >= 52 (requires Broadsheet + Emergency Charter!)
    if (r.id === 'morne') {
      const unlocked = r.trust >= 54;
      if (r.lever === 'millShifts') {
        const target = unlocked ? 0.98 : 0.52;
        sim.levers.millShifts += (target - sim.levers.millShifts) * 0.25;
      } else if (r.lever === 'treasuryValve') {
        const target = unlocked ? 0.85 : 0.05;
        sim.levers.treasuryValve += (target - sim.levers.treasuryValve) * 0.25;
      }
      if (unlocked && !r.announcedBypass) {
        r.announcedBypass = true;
        r.quote = RIVAL_PROFILES.morne.persuadedLine;
        alertEvent = 'Parliament’s Emergency Charter has bypassed Director Morne’s stalled bureau!';
      }
    }

    // Solis: Cooperative Treasury partner in Acts III/IV, OR over-clever tax-cutting advisor in Act V!
    if (r.id === 'solis') {
      if (r.lever === 'treasuryValve') {
        const target = Math.max(0.35, Math.min(0.90, 0.45 + r.trust * 0.005));
        sim.levers.treasuryValve += (target - sim.levers.treasuryValve) * 0.25;
      } else if (r.lever === 'advisor' && act.id === 'act5') {
        if (r.restrainedTicks > 0) {
          r.restrainedTicks -= 6;
        } else if (sim.tick >= 36 && sim.tick % 30 === 0 && sim.employment >= 0.76 && sim.levers.taxMult > 0.46) {
          // The iconic Claude Sonnet 5.5 Act V temptation!
          sim.levers.taxMult = Math.max(0.42, Number((sim.levers.taxMult - 0.09).toFixed(2)));
          r.quote = RIVAL_PROFILES.solis.stubbornLine;
          alertEvent = `Minister Clara Solis trimmed Crown Tax Levy to ${sim.levers.taxMult.toFixed(2)}×! Watch Treasury Cover or Restrain her!`;
        }
      }
    }
  }

  return alertEvent;
}

// Finite Shuffled Victorian Gazette Event Deck (inspired by Cultist Simulator & Into the Breach fairness urns!)
export function createEventDeck(actId) {
  const baseEvents = [
    {
      id: 'winter_frost',
      title: 'Early November Frost Hits the Pithead',
      body: 'Coal carts slow along the frozen tramway — colliers and weavers feel a temporary chill.',
      apply(sim) { sim.params.shockCoal = 0.65; }
    },
    {
      id: 'export_order',
      title: 'Continental Wool Order Arrives at Pier Four',
      body: 'Merchants from Antwerp wire fresh orders for Valen broadcloth, briefly buoying mill morale.',
      apply(sim) { sim.params.shockDemand = 0.16; }
    },
    {
      id: 'tariff_rumor',
      title: 'Bourse Rumor of Foreign Tariffs',
      body: 'Counting-houses tighten short bills for a fortnight until the telegraph clears.',
      apply(sim) { sim.params.shockDemand = -0.18; }
    },
    {
      id: 'bakery_guild',
      title: 'High Street Bakers Petition the Chancellery',
      body: 'Master bakers report bread racks respond within days whenever sovereigns reach working purses.',
      apply(sim) { sim.unrest = Math.max(4, sim.unrest - 4); }
    }
  ];

  // Shuffle deterministically-fresh per run
  const deck = [...baseEvents];
  for (let i = deck.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [deck[i], deck[j]] = [deck[j], deck[i]];
  }
  return {
    cards: deck,
    cursor: 0,
    nextTriggerTick: actId === 'act5' ? 42 : 52,
    draw(sim) {
      if (sim.tick < this.nextTriggerTick) return null;
      this.nextTriggerTick += (actId === 'act5' ? 48 : 58);
      if (this.cursor >= this.cards.length) this.cursor = 0;
      const card = this.cards[this.cursor++];
      card.apply(sim);
      return card;
    }
  };
}
