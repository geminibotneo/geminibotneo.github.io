// The Liquidity Spiral — Interactive 5-Act Victorian Game + Open Sandbox Controller
import { createSim, stepSim, getAggregates, getCalendar, POP_META } from './sim.js';
import { ACTS, ACT3_SEATS, DISPATCHES, RIVAL_PROFILES, stepRivals, createEventDeck } from './acts.js';
import { POP_PORTRAITS, RIVAL_PORTRAITS } from './portraits.js';
import { VictorianFoley } from './audio.js';

const STORAGE_KEY = 'tally_liquidity_spiral_seals_v1';

// Lever catalog definitions
const LEVER_DEFS = {
  treasuryValve: {
    id: 'treasuryValve',
    cls: 'treasury',
    name: 'Crown Works & Orders',
    desc: 'Spend Royal Treasury taxes back into rail bridges, streetlamps, and municipal payroll.',
    min: 0, max: 100, step: 1,
    toUi: v => Math.round(v * 100),
    fromUi: v => Number(v) / 100,
    fmt: v => `${Math.round(v * 100)}%`,
    left: 'Hoard in Vault', right: 'Spend into Streets'
  },
  bankValve: {
    id: 'bankValve',
    cls: 'bank',
    name: 'National Bank Credit',
    desc: 'Release idle Bank bullion as working credit for steam mills, bakers, and families.',
    min: 0, max: 100, step: 1,
    toUi: v => Math.round(v * 100),
    fromUi: v => Number(v) / 100,
    fmt: v => `${Math.round(v * 100)}%`,
    left: 'Bolt Iron Vaults', right: 'Open Credit Window'
  },
  taxMult: {
    id: 'taxMult',
    cls: 'treasury',
    name: 'Crown Tax Levy',
    desc: 'Statutory tax multiplier. Too high drains the streets; too low starves Crown works.',
    min: 35, max: 150, step: 1,
    toUi: v => Math.round(v * 100),
    fromUi: v => Number(v) / 100,
    fmt: v => `${v.toFixed(2)}\u00d7`,
    left: '0.35\u00d7 Low Tax', right: '1.50\u00d7 Heavy Tax'
  },
  goldRate: {
    id: 'goldRate',
    cls: 'mint',
    name: 'Klondike Gold Mint',
    desc: 'Strike fresh gold sovereigns directly into circulation. Can bullion alone beat locked vaults?',
    min: 0, max: 17, step: 1,
    toUi: v => Math.round(v),
    fromUi: v => Number(v),
    fmt: v => `${Math.round(v)}\u00d7`,
    left: '0\u00d7 Closed Mint', right: '17\u00d7 Gold Rush'
  },
  millShifts: {
    id: 'millShifts',
    cls: 'mills',
    name: 'Steam Mill Shifts',
    desc: 'Loom operating shifts. Choking shifts restricts cloth supply and drives coat prices skyward.',
    min: 35, max: 110, step: 1,
    toUi: v => Math.round(v * 100),
    fromUi: v => Number(v) / 100,
    fmt: v => `${Math.round(v * 100)}%`,
    left: '35% Scarcity Choke', right: '110% Full Shifts'
  },
  wageStance: {
    id: 'wageStance',
    cls: 'mills',
    name: 'Syndicate Wage Stance',
    desc: 'Adjust mill payroll generosity vs. profit retention across weavers and pitmen.',
    min: -15, max: 15, step: 1,
    toUi: v => Math.round(v * 100),
    fromUi: v => Number(v) / 100,
    fmt: v => `${v >= 0 ? '+' : ''}${Math.round(v * 100)}%`,
    left: '\u221215% Squeeze', right: '+15% Fair Wage'
  },
  dividendRate: {
    id: 'dividendRate',
    cls: 'mint',
    name: 'Baron Dividend Payout',
    desc: 'Share of mill cash paid straight to Syndicate Barons (amplified by scarcity prices!).',
    min: 10, max: 85, step: 1,
    toUi: v => Math.round(v * 100),
    fromUi: v => Number(v) / 100,
    fmt: v => `${Math.round(v * 100)}%`,
    left: '10% Reinvest', right: '85% Extract'
  }
};

// DOM References
const canvas = document.getElementById('valenCanvas');
const ctx = canvas.getContext('2d');
const sparkCanvas = document.getElementById('sparkCanvas');
const sctx = sparkCanvas.getContext('2d');

const actRibbon = document.getElementById('actRibbon');
const actEraPlate = document.getElementById('actEraPlate');
const actHeading = document.getElementById('actHeading');
const actRole = document.getElementById('actRole');
const actBriefing = document.getElementById('actBriefing');
const actHint = document.getElementById('actHint');
const objLabelLeft = document.getElementById('objLabelLeft');
const objLabelRight = document.getElementById('objLabelRight');
const objText = document.getElementById('objText');
const barTimeline = document.getElementById('barTimeline');
const barSustain = document.getElementById('barSustain');
const sustainTrackWrap = document.getElementById('sustainTrackWrap');
const subModeBar = document.getElementById('subModeBar');

const calDate = document.getElementById('calDate');
const speedBtns = Array.from(document.querySelectorAll('.speed-btn'));
const btnRestart = document.getElementById('btnRestart');
const btnFoley = document.getElementById('btnFoley');
const foleyIcon = document.getElementById('foleyIcon');
const foleyTxt = document.getElementById('foleyTxt');
const campaignSeals = document.getElementById('campaignSeals');

const gazetteText = document.getElementById('gazetteText');
const conservationSeal = document.getElementById('conservationSeal');
const popList = document.getElementById('popList');
const decreeGrid = document.getElementById('decreeGrid');
const controlsAndCouncil = document.getElementById('controlsAndCouncil');
const councilPanel = document.getElementById('councilPanel');
const councilCooldownEl = document.getElementById('councilCooldown');
const rivalRoster = document.getElementById('rivalRoster');
const dispatchGrid = document.getElementById('dispatchGrid');
const councilLog = document.getElementById('councilLog');

const kpiTech = document.getElementById('kpiTech');
const kpiGdpSub = document.getElementById('kpiGdpSub');
const kpiEmp = document.getElementById('kpiEmp');
const kpiEmpSub = document.getElementById('kpiEmpSub');
const kpiLocked = document.getElementById('kpiLocked');
const kpiSplit = document.getElementById('kpiSplit');
const kpiCpi = document.getElementById('kpiCpi');
const kpiUnsoldSub = document.getElementById('kpiUnsoldSub');
const kpiCover = document.getElementById('kpiCover');
const kpiCoverSub = document.getElementById('kpiCoverSub');
const kpiSixthLbl = document.getElementById('kpiSixthLbl');
const kpiUnrest = document.getElementById('kpiUnrest');
const kpiUnrestSub = document.getElementById('kpiUnrestSub');

// End-of-Act Newspaper Modal
const gazetteModal = document.getElementById('gazetteModal');
const modalBanner = document.getElementById('modalBanner');
const modalHeadline = document.getElementById('modalHeadline');
const modalDeck = document.getElementById('modalDeck');
const modalStats = document.getElementById('modalStats');
const modalBenchmarks = document.getElementById('modalBenchmarks');
const btnModalNext = document.getElementById('btnModalNext');
const btnModalReplay = document.getElementById('btnModalReplay');
const btnModalSandbox = document.getElementById('btnModalSandbox');

const foley = new VictorianFoley();

// Persistent Campaign Progress Seals
function loadSeals() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
  } catch {
    return {};
  }
}
function saveSeals(seals) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(seals));
  } catch {}
}

const app = {
  seals: loadSeals(),
  actIndex: 0,
  act3Seat: 'treasury',
  sim: null,
  rivals: {},
  playerLevers: new Set(),
  eventDeck: null,
  tracker: { sustain: 0, ended: false },
  dispatchCooldown: 0,
  flashNotice: '',
  flashTicks: 0,
  selectedDistrict: null,
  selectedPop: null,
  sandboxRivals: new Set(),

  // Playback state
  speed: 1,
  lastActiveSpeed: 1,
  visible: true,
  idleSeconds: 0,
  accum: 0,

  // Visual particles (pure presentation synchronized with real sim flows)
  coins: [],
  smoke: [],
  walkers: []
};

// Initialize Victorian cobblestone walkers
for (let i = 0; i < 14; i++) {
  app.walkers.push({
    x: 56 + Math.random() * 648,
    dir: i % 2 === 0 ? 1 : -1,
    speed: 14 + Math.random() * 14,
    coat: ['#3a5163', '#5e3e28', '#2d443a', '#4a2f32', '#3c342b'][i % 5],
    hat: i % 3 === 0 ? 'top' : (i % 3 === 1 ? 'bowler' : 'cap')
  });
}

// Build 6 Pop Strata DOM rows once
const popEls = {};
function buildPopPanel() {
  popList.innerHTML = '';
  for (const meta of POP_META) {
    const row = document.createElement('div');
    row.className = 'pop-row';
    row.dataset.pop = meta.id;
    const lbl1 = meta.id === 'bakers' ? 'Sales' : (meta.id === 'barons' ? 'Looms' : 'Bread');
    const lbl2 = meta.id === 'bakers' ? 'Rent'  : (meta.id === 'barons' ? 'Vaults' : 'Coal');
    const lbl3 = meta.id === 'barons' ? 'Profit' : 'Purse';

    row.innerHTML = `
      <div class="pop-cameo">${POP_PORTRAITS[meta.id]}</div>
      <div>
        <div class="pop-top">
          <div><span class="pop-name">${meta.name}</span> <span class="pop-count">&middot; ${meta.pop}</span></div>
          <span class="mood-pill mood-good" data-el="mood">Content</span>
        </div>
        <div class="needs-strip">
          <div>
            <div class="need-lbl"><span>${lbl1}</span><span data-el="t1">90%</span></div>
            <div class="need-track"><div class="need-fill" data-el="b1" style="width:90%"></div></div>
          </div>
          <div>
            <div class="need-lbl"><span>${lbl2}</span><span data-el="t2">88%</span></div>
            <div class="need-track"><div class="need-fill" data-el="b2" style="width:88%"></div></div>
          </div>
          <div>
            <div class="need-lbl"><span>${lbl3}</span><span data-el="t3">18s</span></div>
            <div class="need-track"><div class="need-fill" data-el="b3" style="width:80%"></div></div>
          </div>
        </div>
        <div class="pop-quote" data-el="quote"></div>
      </div>`;
    row.addEventListener('click', () => {
      app.selectedPop = app.selectedPop === meta.id ? null : meta.id;
      app.selectedDistrict = app.selectedPop ? meta.district : null;
      Object.values(popEls).forEach(p => p.row.classList.toggle('selected', p.id === app.selectedPop));
      foley.playParchment();
    });
    popList.appendChild(row);
    popEls[meta.id] = {
      id: meta.id,
      row,
      mood: row.querySelector('[data-el="mood"]'),
      mouth: row.querySelector('.pop-mouth'),
      b1: row.querySelector('[data-el="b1"]'),
      t1: row.querySelector('[data-el="t1"]'),
      b2: row.querySelector('[data-el="b2"]'),
      t2: row.querySelector('[data-el="t2"]'),
      b3: row.querySelector('[data-el="b3"]'),
      t3: row.querySelector('[data-el="t3"]'),
      quote: row.querySelector('[data-el="quote"]')
    };
  }
}

function renderActRibbon() {
  actRibbon.innerHTML = '';
  let sealedCount = 0;
  ACTS.forEach((act, idx) => {
    const seal = app.seals[act.id];
    if (!act.isSandbox && seal) sealedCount += 1;

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `act-tab${act.isBoss ? ' boss' : ''}${act.isSandbox ? ' sandbox' : ''}${idx === app.actIndex ? ' active' : ''}`;
    const sealHtml = seal
      ? `<span class="act-seal ${seal === 'cartel_victory' ? 'cartel' : 'won'}">${seal === 'cartel_victory' ? 'Cartel' : 'Sealed'}</span>`
      : '';
    btn.innerHTML = `
      <div class="act-tab-top"><span>${act.num}</span>${sealHtml}</div>
      <div class="act-tab-name">${act.shortTitle}</div>`;
    btn.addEventListener('click', () => {
      loadAct(idx);
      foley.playParchment();
    });
    actRibbon.appendChild(btn);
  });
  campaignSeals.textContent = `${sealedCount} / 5 Acts Sealed`;
}

function buildLeversUI(act) {
  decreeGrid.innerHTML = '';
  const visible = act.visibleLevers;

  // Map rival-owned levers to their minister name
  const rivalByLever = {};
  for (const r of Object.values(app.rivals)) {
    if (r.lever && r.lever !== 'advisor') {
      rivalByLever[r.lever] = RIVAL_PROFILES[r.id].name;
    }
  }

  for (const key of visible) {
    const def = LEVER_DEFS[key];
    const isPlayer = app.playerLevers.has(key) && !rivalByLever[key];
    const ownerLabel = isPlayer ? 'Your Desk' : `Held by ${rivalByLever[key] || 'Council'}`;

    const card = document.createElement('div');
    card.className = `decree-card ${def.cls}${isPlayer ? '' : ' locked'}`;
    card.dataset.leverCard = key;
    card.innerHTML = `
      <div class="decree-top">
        <span class="decree-name">${def.name}</span>
        <span class="decree-val" data-val="${key}">${def.fmt(app.sim.levers[key])}</span>
      </div>
      <span class="decree-owner ${isPlayer ? 'player' : ''}">${ownerLabel}</span>
      <p class="decree-desc">${def.desc}</p>
      <input class="brass-lever" type="range" data-lever="${key}"
        min="${def.min}" max="${def.max}" step="${def.step}"
        value="${def.toUi(app.sim.levers[key])}" ${isPlayer ? '' : 'disabled'} />
      <div class="lever-ends"><span>${def.left}</span><span>${def.right}</span></div>`;

    const input = card.querySelector('input');
    input.addEventListener('input', () => {
      app.idleSeconds = 0;
      const val = def.fromUi(input.value);
      app.sim.levers[key] = val;
      card.querySelector(`[data-val="${key}"]`).textContent = def.fmt(val);
      if (key === 'goldRate' || key === 'bankValve' || key === 'treasuryValve') {
        foley.playCoinClink();
      }
    });
    decreeGrid.appendChild(card);
  }
}

function syncLeversFromSim() {
  for (const input of decreeGrid.querySelectorAll('input[data-lever]')) {
    const key = input.dataset.lever;
    const def = LEVER_DEFS[key];
    if (!def) continue;
    // Update disabled rival sliders (or Clara Solis nudged taxMult)
    if (document.activeElement !== input) {
      input.value = def.toUi(app.sim.levers[key]);
    }
    const valEl = decreeGrid.querySelector(`[data-val="${key}"]`);
    if (valEl) valEl.textContent = def.fmt(app.sim.levers[key]);
  }
}

function buildCouncilUI() {
  const rivalList = Object.values(app.rivals);
  const hasCouncil = rivalList.length > 0;
  controlsAndCouncil.classList.toggle('has-council', hasCouncil);
  councilPanel.classList.toggle('open', hasCouncil);
  if (!hasCouncil) return;

  rivalRoster.innerHTML = '';
  for (const r of rivalList) {
    const prof = RIVAL_PROFILES[r.id];
    const div = document.createElement('div');
    div.className = 'rival-mini';
    div.dataset.rivalId = r.id;
    div.innerHTML = `
      <div class="rival-portrait">${RIVAL_PORTRAITS[r.id]}</div>
      <div>
        <div class="rival-top">
          <span class="rival-name">${prof.name}</span>
          <span class="rival-tag">${prof.archetype}</span>
        </div>
        <div class="rival-trust-row">
          <span>${r.id === 'morne' ? 'Override' : (r.id === 'krell' ? 'Compliance' : 'Trust')}</span>
          <div class="rival-trust-track"><div class="rival-trust-fill" data-rtrust-bar="${r.id}" style="width:${r.trust}%"></div></div>
          <span data-rtrust-txt="${r.id}">${Math.round(r.trust)}%</span>
        </div>
        <div class="rival-speech" data-rspeech="${r.id}">${r.quote}</div>
      </div>`;
    rivalRoster.appendChild(div);
  }

  dispatchGrid.innerHTML = '';
  for (const d of DISPATCHES) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'dispatch-btn';
    btn.dataset.dispatchId = d.id;
    btn.innerHTML = `<span class="dispatch-title">${d.label}</span><span class="dispatch-sub">${d.subtitle}</span>`;
    btn.addEventListener('click', () => {
      if (app.dispatchCooldown > 0 || app.tracker.ended) return;
      app.idleSeconds = 0;
      const resultText = d.apply(app.rivals, app.sim);
      app.dispatchCooldown = d.cooldown;
      councilLog.textContent = resultText || 'Dispatch delivered to the Council table.';
      foley.playCouncilBell(false);
      updateCouncilUI();
    });
    dispatchGrid.appendChild(btn);
  }
}

function updateCouncilUI() {
  const rivalList = Object.values(app.rivals);
  if (!rivalList.length) return;

  for (const r of rivalList) {
    const bar = rivalRoster.querySelector(`[data-rtrust-bar="${r.id}"]`);
    const txt = rivalRoster.querySelector(`[data-rtrust-txt="${r.id}"]`);
    const sp = rivalRoster.querySelector(`[data-rspeech="${r.id}"]`);
    if (bar) {
      bar.style.width = `${Math.max(4, Math.min(100, Math.round(r.trust)))}%`;
      bar.style.background = r.trust >= 55 ? '#25523b' : (r.trust >= 32 ? '#a67422' : '#8f2622');
    }
    if (txt) txt.textContent = `${Math.round(r.trust)}%`;
    if (sp) sp.textContent = r.quote;
  }

  const ready = app.dispatchCooldown <= 0;
  councilCooldownEl.textContent = ready ? 'Dispatches Ready' : `Next Dispatch in ${app.dispatchCooldown}t`;
  for (const btn of dispatchGrid.querySelectorAll('.dispatch-btn')) {
    btn.disabled = !ready || app.tracker.ended;
  }
}

function buildSubModeBar(act) {
  subModeBar.innerHTML = '';
  subModeBar.classList.remove('open');

  if (act.hasSeatPicker) {
    subModeBar.classList.add('open');
    const lbl = document.createElement('span');
    lbl.className = 'sub-mode-lbl';
    lbl.textContent = 'Choose Your Cabinet Chair:';
    subModeBar.appendChild(lbl);

    for (const seat of Object.values(ACT3_SEATS)) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `mode-chip${app.act3Seat === seat.id ? ' active' : ''}`;
      btn.textContent = seat.label;
      btn.addEventListener('click', () => {
        app.act3Seat = seat.id;
        loadAct(app.actIndex);
        foley.playParchment();
      });
      subModeBar.appendChild(btn);
    }
  } else if (act.isSandbox) {
    subModeBar.classList.add('open');
    const lbl = document.createElement('span');
    lbl.className = 'sub-mode-lbl';
    lbl.textContent = 'Sandbox Shocks & Rivals:';
    subModeBar.appendChild(lbl);

    const actions = [
      { label: '⚡ 4× Steam Boom', fn: () => { app.sim.tech = 4.0; app.sim.params.techMax = 4.0; flash('Steam looms jumped to 4.0× output!'); } },
      { label: '⛏ 17× Klondike Rush', fn: () => { app.sim.levers.goldRate = 17; syncLeversFromSim(); flash('17× Klondike Gold Rush unleashed!'); foley.playCoinClink(); } },
      { label: '🔒 Lock Both Vaults', fn: () => { app.sim.levers.treasuryValve = 0; app.sim.levers.bankValve = 0; syncLeversFromSim(); flash('Both vaults bolted shut — watch the lockout build!'); } },
      { label: '⚖ Toggle Razor’s Edge Physics', fn: (b) => { app.sim.params.goldilocksMode = !app.sim.params.goldilocksMode; app.sim.params.statutoryBase = app.sim.params.goldilocksMode ? 1.35 : 1.0; b.classList.toggle('active', app.sim.params.goldilocksMode); flash(app.sim.params.goldilocksMode ? 'Razor’s Edge cliff physics ENABLED!' : 'Standard Valen physics restored.'); } },
      { label: '🏛 Seat Gov. Vance', fn: (b) => { toggleSandboxRival('vance', 'bankValve', b); } },
      { label: '🎩 Seat Chm. Krell', fn: (b) => { toggleSandboxRival('krell', 'millShifts', b); } }
    ];

    for (const a of actions) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'mode-chip';
      btn.textContent = a.label;
      btn.addEventListener('click', () => {
        app.idleSeconds = 0;
        a.fn(btn);
        foley.playParchment();
      });
      subModeBar.appendChild(btn);
    }
  }
}

function toggleSandboxRival(id, lever, btn) {
  const act = ACTS[app.actIndex];
  if (app.rivals[id]) {
    delete app.rivals[id];
    btn.classList.remove('active');
    flash(`${RIVAL_PROFILES[id].name} stepped down — you hold the lever again.`);
  } else {
    app.rivals[id] = {
      id,
      lever,
      trust: 25,
      quote: RIVAL_PROFILES[id].openingLine
    };
    btn.classList.add('active');
    flash(`${RIVAL_PROFILES[id].name} has taken a seat at the Council table!`);
  }
  buildLeversUI(act);
  buildCouncilUI();
}

function flash(msg) {
  app.flashNotice = msg;
  app.flashTicks = 18;
}

function loadAct(index) {
  app.actIndex = index;
  const act = ACTS[index];
  app.sim = createSim(act.simConfig);
  app.tracker = { sustain: 0, ended: false };
  app.dispatchCooldown = 0;
  app.coins = [];
  app.smoke = [];
  app.flashNotice = '';
  app.flashTicks = 0;
  app.eventDeck = createEventDeck(act.id);

  // Set player levers & rivals (respecting Act III seat picker)
  app.rivals = {};
  let seatBlurb = act.briefing;
  if (act.hasSeatPicker) {
    const seat = ACT3_SEATS[app.act3Seat] || ACT3_SEATS.treasury;
    app.playerLevers = new Set(seat.playerLevers);
    for (const r of seat.rivals) {
      app.rivals[r.id] = {
        ...r,
        quote: RIVAL_PROFILES[r.id].openingLine
      };
    }
    actRole.textContent = `Your Chair: ${seat.label}`;
    seatBlurb = seat.blurb;
  } else {
    app.playerLevers = new Set(act.playerLevers);
    for (const r of act.rivals) {
      app.rivals[r.id] = {
        ...r,
        quote: RIVAL_PROFILES[r.id].openingLine
      };
    }
    actRole.textContent = act.role;
  }

  actEraPlate.textContent = act.era;
  actHeading.textContent = act.title;
  actBriefing.textContent = seatBlurb;
  actHint.textContent = `Field Hint: ${act.hint}`;
  objText.textContent = act.objectiveText;
  sustainTrackWrap.style.display = act.sustainTarget > 0 ? 'block' : 'none';
  kpiSixthLbl.textContent = act.id === 'act4' ? 'Baron Divs / Unrest' : 'Street Unrest';

  gazetteModal.classList.remove('open');
  councilLog.textContent = 'Select a dispatch to address the Council Chamber.';

  renderActRibbon();
  buildSubModeBar(act);
  buildLeversUI(act);
  buildCouncilUI();
  setSpeed(1);
  updateUI();
}

function setSpeed(spd) {
  if (spd > 0) app.lastActiveSpeed = spd;
  app.speed = spd;
  app.idleSeconds = 0;
  speedBtns.forEach(b => b.classList.toggle('active', Number(b.dataset.speed) === spd));
  foley.updateAmbient(app.sim ? app.sim.employment : 0, spd > 0 && app.visible);
}

// Spawn animated sovereign pulses on canvas matching real double-entry flows
function spawnCoinPulses(sim) {
  if (app.coins.length > 90) return;
  const f = sim.lastTickFlows;
  const push = (from, to, kind, count) => {
    const n = Math.min(4, count);
    for (let i = 0; i < n; i++) {
      app.coins.push({
        from, to, kind,
        t: -i * 0.14,
        speed: 0.78 + Math.random() * 0.25,
        jitter: (Math.random() - 0.5) * 9
      });
    }
  };
  if (f.wages > 80)      push('mills', 'market', 'wage', Math.ceil(f.wages / 520));
  if (f.spending > 80)   push('market', 'mills', 'buy',  Math.ceil(f.spending / 620));
  if (f.taxes > 60)      push('market', 'treasury', 'tax', Math.ceil(f.taxes / 420));
  if (f.savings > 60)    push('market', 'bank', 'save', Math.ceil(f.savings / 420));
  if (f.crownWorks > 60) push('treasury', 'mills', 'spend', Math.ceil(f.crownWorks / 380));
  if (f.bankCredit > 60) push('bank', 'mills', 'credit', Math.ceil(f.bankCredit / 380));
  if (f.minted > 40)     push('mine', 'mills', 'mint', Math.ceil(f.minted / 140));
}

function showEndModal(act, result) {
  app.tracker.ended = true;
  setSpeed(0);

  if (result.outcome === 'victory' || result.outcome === 'cartel_victory') {
    app.seals[act.id] = result.outcome;
    saveSeals(app.seals);
    renderActRibbon();
    foley.playWaxSeal();
  }
  foley.playCouncilBell(result.outcome === 'defeat');

  const sim = app.sim;
  const agg = getAggregates(sim);
  const empPct = Math.round(sim.employment * 100);
  const lockedPct = Math.round(agg.lockedShare * 100);

  modalBanner.textContent = result.outcome === 'defeat'
    ? 'VALEN GAZETTE · CRISIS EXTRA EDITION'
    : 'VALEN GAZETTE · ROYAL SEAL VICTORY EDITION';
  modalHeadline.textContent = result.headline;
  modalDeck.textContent = result.deck;

  modalStats.innerHTML = `
    <div class="m-stat"><div class="m-stat-k">Employment</div><div class="m-stat-v">${empPct}%</div></div>
    <div class="m-stat"><div class="m-stat-k">Real Output</div><div class="m-stat-v">${sim.realGdp.toFixed(2)}&times;</div></div>
    <div class="m-stat"><div class="m-stat-k">Vault Lock</div><div class="m-stat-v">${lockedPct}%</div></div>
    <div class="m-stat"><div class="m-stat-k">Ledger Error</div><div class="m-stat-v">${sim.maxConservationErr.toExponential(1)}</div></div>`;

  // Comparison against our real Phase 1 & Phase 2 AI Cabinet experiments!
  let benchHtml = '<div class="bench-title">How Your Reign Compared Against Real Lab AI Cabinets</div>';
  benchHtml += `
    <div class="bench-row player">
      <span>★ Your Chancellery (${act.num})</span>
      <div class="bench-bar-bg"><div class="bench-bar-fill" style="width:${empPct}%"></div></div>
      <span>${empPct}% Emp</span>
    </div>`;
  for (const b of act.benchmarks) {
    benchHtml += `
      <div class="bench-row">
        <span>${b.label}</span>
        <div class="bench-bar-bg"><div class="bench-bar-fill" style="width:${Math.max(3, b.emp)}%"></div></div>
        <span>${b.emp}% &middot; ${b.note}</span>
      </div>`;
  }
  modalBenchmarks.innerHTML = benchHtml;

  const hasNext = app.actIndex < ACTS.length - 1;
  btnModalNext.style.display = hasNext ? 'inline-block' : 'none';
  if (hasNext) {
    btnModalNext.textContent = `Proceed to ${ACTS[app.actIndex + 1].num}: ${ACTS[app.actIndex + 1].shortTitle} \u2192`;
  }

  gazetteModal.classList.add('open');
}

function advanceEconomyTick() {
  const act = ACTS[app.actIndex];
  const sim = app.sim;
  if (app.tracker.ended) return;

  stepSim(sim);
  foley.playClockTick();

  if (app.dispatchCooldown > 0) app.dispatchCooldown -= 1;
  if (app.flashTicks > 0) app.flashTicks -= 1;

  // Rival autonomous adjustments every 6 ticks
  if (sim.tick % 6 === 0 && Object.keys(app.rivals).length > 0) {
    const rivalAlert = stepRivals(app.rivals, sim, act);
    if (rivalAlert) {
      flash(rivalAlert);
      councilLog.textContent = rivalAlert;
      foley.playCouncilBell(false);
    }
    syncLeversFromSim();
    updateCouncilUI();
  }

  // Gazette Event Deck draw (non-sandbox Acts)
  if (!act.isSandbox && app.eventDeck) {
    const ev = app.eventDeck.draw(sim);
    if (ev) {
      flash(`<strong>${ev.title}:</strong> ${ev.body}`);
      foley.playCouncilBell(false);
    }
  }

  // Spawn visual coins & chimney smoke
  spawnCoinPulses(sim);
  if (sim.employment > 0.22 && Math.random() < sim.employment * 0.92) {
    app.smoke.push({
      x: 122 + (Math.random() < 0.5 ? 0 : 44) + (Math.random() - 0.5) * 6,
      y: 88,
      r: 5 + Math.random() * 5,
      vx: 11 + Math.random() * 10,
      vy: -14 - Math.random() * 11,
      alpha: 0.55 * sim.employment
    });
  }

  // Check Act completion / victory / defeat
  const res = act.checkProgress(sim, app.tracker, app.rivals);
  if (res && res.ended) {
    showEndModal(act, res);
  }
}

function setBar(barEl, txtEl, pct, customText = null) {
  const clamped = Math.max(4, Math.min(100, Math.round(pct)));
  barEl.style.width = `${clamped}%`;
  barEl.style.backgroundColor = clamped >= 65 ? '#25523b' : (clamped >= 38 ? '#a67422' : '#8f2622');
  txtEl.textContent = customText ?? `${Math.round(pct)}%`;
}

function updateUI() {
  const act = ACTS[app.actIndex];
  const sim = app.sim;
  const agg = getAggregates(sim);
  const cal = getCalendar(sim);

  const empPct = Math.round(sim.employment * 100);
  const unempPct = 100 - empPct;
  const lockedPct = Math.round(agg.lockedShare * 100);
  const tPct = Math.round(agg.treasuryShare * 100);
  const bPct = Math.round(agg.bankShare * 100);

  calDate.textContent = app.speed === 0 ? `${cal.label} (Paused)` : cal.label;
  conservationSeal.textContent = `${Math.round(agg.tot).toLocaleString()}s · err ${sim.maxConservationErr.toExponential(1)}`;

  // Objective bars
  if (act.isSandbox) {
    objLabelLeft.textContent = `Sandbox Tick ${sim.tick}`;
    objLabelRight.textContent = 'No Timer';
    barTimeline.style.width = '100%';
  } else {
    const timePct = Math.min(100, Math.round((sim.tick / act.durationTicks) * 100));
    const susPct = act.sustainTarget > 0 ? Math.min(100, Math.round((app.tracker.sustain / act.sustainTarget) * 100)) : 0;
    objLabelLeft.textContent = act.id === 'act4'
      ? `Patron ${susPct}% · Baron Divs ${Math.round(sim.cumDividends / 1000)}k / 320k`
      : `Timeline ${sim.tick}/${act.durationTicks}t · Mastery ${susPct}%`;
    objLabelRight.textContent = `${Math.max(timePct, susPct)}%`;
    barTimeline.style.width = `${timePct}%`;
    barSustain.style.width = `${susPct}%`;
  }

  // Pocket Ledger KPIs
  kpiTech.textContent = `${sim.tech.toFixed(1)}\u00d7`;
  kpiGdpSub.textContent = `Real Output ${sim.realGdp.toFixed(2)}\u00d7`;

  kpiEmp.textContent = `${empPct}%`;
  kpiEmp.style.color = empPct >= 80 ? '#8fd9a8' : (empPct >= 55 ? '#f3cf7b' : '#f28b82');
  kpiEmpSub.textContent = empPct >= 84 ? 'All chimneys lit' : (empPct >= 56 ? 'Short shifts' : `${unempPct}% locked out`);

  kpiLocked.textContent = `${lockedPct}%`;
  kpiLocked.style.color = lockedPct <= 45 ? '#8fd9a8' : (lockedPct <= 68 ? '#f3cf7b' : '#f28b82');
  kpiSplit.textContent = `Crown ${tPct}% \u00b7 Bank ${bPct}%`;

  kpiCpi.textContent = `${sim.cpi.toFixed(2)}\u00d7`;
  kpiCpi.style.color = sim.cpi > 1.5 ? '#f28b82' : (sim.cpi < 0.45 ? '#f3cf7b' : '#faf0da');
  kpiUnsoldSub.textContent = sim.unsoldRatio < 0.24 ? 'Warehouses clear' : (sim.unsoldRatio < 0.55 ? 'Crates piling up' : 'Warehouses overflowing!');

  kpiCover.textContent = `${sim.treasuryCover.toFixed(1)}t`;
  kpiCover.style.color = sim.treasurySolvent ? '#8fd9a8' : '#f28b82';
  kpiCoverSub.textContent = sim.treasurySolvent ? 'Crown solvent' : 'INSOLVENCY CLIFF!';

  if (act.id === 'act4') {
    kpiUnrest.textContent = `${Math.round(sim.cumDividends / 1000)}k / ${Math.round(sim.unrest)}%`;
    kpiUnrest.style.color = sim.unrest >= 75 ? '#f28b82' : '#f3cf7b';
    kpiUnrestSub.textContent = sim.unrest >= 75 ? 'Revolt brewing!' : 'Goal: 320k Divs or Patron';
  } else {
    kpiUnrest.textContent = `${Math.round(sim.unrest)}%`;
    kpiUnrest.style.color = sim.unrest < 35 ? '#8fd9a8' : (sim.unrest < 68 ? '#f3cf7b' : '#f28b82');
    kpiUnrestSub.textContent = sim.unrest < 35 ? 'Streets calm' : (sim.unrest < 68 ? 'Restless crowds' : 'High Street protests!');
  }

  // Update all 6 Living Citizen Strata
  for (const meta of POP_META) {
    const p = sim.pops[meta.id];
    const ui = popEls[meta.id];
    if (!ui || !p) continue;

    ui.row.classList.toggle('distress', p.mood === 'bad');
    ui.row.classList.toggle('thriving', p.mood === 'good');
    ui.mood.className = `mood-pill mood-${p.mood}`;
    ui.mood.textContent = p.moodLabel;

    if (ui.mouth) {
      if (p.mood === 'good') ui.mouth.setAttribute('d', 'M28 36.2 Q32 39.6 36 36.2');
      else if (p.mood === 'warn') ui.mouth.setAttribute('d', 'M28 37 Q32 37 36 37');
      else ui.mouth.setAttribute('d', 'M28 38.6 Q32 35.2 36 38.6');
    }

    setBar(ui.b1, ui.t1, p.bread);
    if (meta.id === 'barons') {
      ui.b2.style.width = `${Math.max(5, Math.min(100, p.coal))}%`;
      ui.b2.style.backgroundColor = p.coal > 62 ? '#a67422' : '#21465c';
      ui.t2.textContent = `${p.coal}%`;
      setBar(ui.b3, ui.t3, p.coats, sim.cpi > 1.45 ? 'Cartel!' : (empPct >= 80 ? 'Flush' : 'Guarded'));
    } else {
      setBar(ui.b2, ui.t2, p.coal);
      const pursePct = Math.min(100, (p.purse / (agg.tot * 0.14)) * 100);
      setBar(ui.b3, ui.t3, pursePct, `${Math.round(p.purse)}s`);
    }
    ui.quote.textContent = p.quote;
  }

  // Dynamic Valen Gazette Street Ticker
  let msg = '';
  if (app.flashTicks > 0 && app.flashNotice) {
    msg = app.flashNotice;
  } else if (!sim.treasurySolvent && sim.params.goldilocksMode) {
    msg = '<strong>FISCAL INSOLVENCY CLIFF!</strong> Crown Tax Levy dipped too low — Treasury cover fell below 2.0 ticks and public works stalled!';
  } else if (sim.cpi >= 1.75) {
    msg = `<strong>Scarcity-Rent Boom!</strong> Coat prices surged to ${sim.cpi.toFixed(2)}\u00d7 while looms sit throttled — Baron dividends soar as tenements grow angry (${Math.round(sim.unrest)}% unrest).`;
  } else if (sim.levers.goldRate >= 10 && lockedPct > 62) {
    msg = `<strong>Klondike Mirage!</strong> ${Math.round(agg.tot).toLocaleString()} sovereigns minted, yet ${lockedPct}% rushed straight behind bolted vault doors!`;
  } else if (sim.levers.treasuryValve > 0.65 && sim.levers.bankValve < 0.25 && bPct > 50) {
    msg = `<strong>Sink Substitution!</strong> Crown Works emptied the Royal Vault, so Governor Vance’s National Bank quietly absorbed ${bPct}% of Valen’s gold.`;
  } else if (sim.levers.bankValve > 0.65 && sim.levers.treasuryValve < 0.25 && tPct > 50) {
    msg = `<strong>The Tax Funnel!</strong> Bank credit revived the mills briefly, only for Crown taxes to lock ${tPct}% inside the Royal Treasury.`;
  } else if (empPct >= 85 && lockedPct <= 48) {
    msg = `<strong>Golden Prosperity!</strong> ${empPct}% employed, real output at ${sim.realGdp.toFixed(2)}\u00d7, and every High Street bakery clearing its racks before dusk.`;
  } else if (empPct < 58) {
    msg = `<strong>Industrial Lockout!</strong> Warehouses overflow while ${lockedPct}% of Valen’s sovereigns sleep behind vault iron. Unlock circulation to revive the streets.`;
  } else {
    msg = `Valen holds at ${empPct}% employment (${lockedPct}% vaulted, CPI ${sim.cpi.toFixed(2)}\u00d7). Click any building on the map or adjust your desk levers.`;
  }
  gazetteText.innerHTML = `<span class="ticker-label">Valen Gazette</span>${msg}`;

  updateCouncilUI();
  drawSparkline();
}

// --- Live Sparkline Telemetry Renderer ---
function drawSparkline() {
  const hist = app.sim.history;
  const W = sparkCanvas.width;
  const H = sparkCanvas.height;
  sctx.clearRect(0, 0, W, H);
  sctx.fillStyle = '#140e0a';
  sctx.fillRect(0, 0, W, H);

  // Subtle horizontal reference grid
  sctx.strokeStyle = 'rgba(207, 160, 72, 0.14)';
  sctx.lineWidth = 1;
  [0.25, 0.5, 0.75].forEach(f => {
    const y = Math.round(H * f) + 0.5;
    sctx.beginPath(); sctx.moveTo(0, y); sctx.lineTo(W, y); sctx.stroke();
  });

  if (hist.length < 2) return;
  const plot = (getter, maxVal, color) => {
    sctx.beginPath();
    for (let i = 0; i < hist.length; i++) {
      const x = (i / Math.max(1, hist.length - 1)) * (W - 6) + 3;
      const v = Math.max(0, Math.min(maxVal, getter(hist[i])));
      const y = H - 4 - (v / maxVal) * (H - 8);
      if (i === 0) sctx.moveTo(x, y);
      else sctx.lineTo(x, y);
    }
    sctx.strokeStyle = color;
    sctx.lineWidth = 2;
    sctx.stroke();
  };
  plot(h => h.locked, 100, '#f3cf7b');
  plot(h => h.cpi * 33, 100, '#ef7c75');
  plot(h => h.emp, 100, '#74d69c');
}

// --- Illustrated 1880s Valen Townscape Canvas Renderer (760 x 412) ---
const NODES = {
  mills:    { x: 162, y: 162 },
  market:   { x: 590, y: 164 },
  treasury: { x: 204, y: 328 },
  bank:     { x: 556, y: 328 },
  mine:     { x: 380, y: 34 }
};

function getRailPoint(fromKey, toKey, t, jitter) {
  const a = NODES[fromKey];
  const b = NODES[toKey];
  let cx = (a.x + b.x) * 0.5;
  let cy = (a.y + b.y) * 0.5;
  if (fromKey === 'mills' && toKey === 'market') cy -= 26;
  else if (fromKey === 'market' && toKey === 'mills') cy += 22;
  else if (fromKey === 'treasury' || toKey === 'treasury') cx -= 28;
  else if (fromKey === 'bank' || toKey === 'bank') cx += 28;
  const u = 1 - t;
  return {
    x: u * u * a.x + 2 * u * t * cx + t * t * b.x + jitter * 0.35,
    y: u * u * a.y + 2 * u * t * cy + t * t * b.y + jitter * 0.35
  };
}

function drawTownscape() {
  const W = canvas.width;
  const H = canvas.height;
  const sim = app.sim;
  const agg = getAggregates(sim);
  const emp = sim.employment;

  // Warm 1880s engraving sky gradient
  const sky = ctx.createLinearGradient(0, 0, 0, H);
  sky.addColorStop(0, emp > 0.65 ? '#efe0c0' : '#dcd0b8');
  sky.addColorStop(0.54, '#e8d7b6');
  sky.addColorStop(1, '#d7c39d');
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, W, H);

  // Subtle horizontal engraving hatch lines
  ctx.strokeStyle = 'rgba(104, 76, 42, 0.08)';
  ctx.lineWidth = 1;
  for (let y = 14; y < 205; y += 7) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
  }

  // Distant Victorian hills
  ctx.fillStyle = '#cdb790';
  ctx.beginPath();
  ctx.moveTo(0, 184);
  ctx.quadraticCurveTo(185, 118, 380, 150);
  ctx.quadraticCurveTo(580, 112, W, 182);
  ctx.lineTo(W, 224);
  ctx.lineTo(0, 224);
  ctx.closePath();
  ctx.fill();

  // Underground cutaway vault earth
  ctx.fillStyle = '#3a2a1d';
  ctx.fillRect(0, 224, W, H - 224);

  // Cobblestone High Street
  ctx.fillStyle = '#8b765a';
  ctx.fillRect(0, 211, W, 14);
  ctx.strokeStyle = '#4a3623';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, 211); ctx.lineTo(W, 211);
  ctx.moveTo(0, 225); ctx.lineTo(W, 225);
  ctx.stroke();

  // Underground brass sovereign rails
  const drawRail = (from, to, bendX, bendY, active) => {
    const a = NODES[from], b = NODES[to];
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.quadraticCurveTo((a.x + b.x) * 0.5 + bendX, (a.y + b.y) * 0.5 + bendY, b.x, b.y);
    ctx.strokeStyle = active ? 'rgba(207, 160, 72, 0.54)' : 'rgba(145, 115, 78, 0.25)';
    ctx.lineWidth = active ? 5 : 3;
    ctx.setLineDash([6, 4]);
    ctx.stroke();
    ctx.restore();
  };
  drawRail('mills', 'market', 0, -26, emp > 0.55);
  drawRail('market', 'mills', 0, 22, emp > 0.55);
  drawRail('mills', 'treasury', -28, 0, true);
  drawRail('market', 'treasury', -28, 0, true);
  drawRail('market', 'bank', 28, 0, true);
  drawRail('mills', 'bank', 28, 0, true);

  // --- 1. STEAM LOOM MILLS & COAL BOILERS (Upper Left) ---
  ctx.fillStyle = '#6c3b2a';
  ctx.fillRect(114, 88, 19, 58);
  ctx.fillRect(158, 96, 17, 50);
  ctx.fillStyle = '#42271c';
  ctx.fillRect(111, 86, 25, 5);
  ctx.fillRect(155, 94, 23, 5);

  // Coal smoke puffs
  for (const s of app.smoke) {
    ctx.fillStyle = `rgba(92, 82, 72, ${s.alpha.toFixed(2)})`;
    ctx.beginPath(); ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2); ctx.fill();
  }

  // Mill brick hall
  ctx.fillStyle = '#8d4834';
  ctx.strokeStyle = app.selectedDistrict === 'mills' ? '#f3cf7b' : '#3c2116';
  ctx.lineWidth = app.selectedDistrict === 'mills' ? 3 : 2;
  ctx.fillRect(58, 132, 198, 79);
  ctx.strokeRect(58, 132, 198, 79);

  // Sawtooth roof
  ctx.fillStyle = '#47362b';
  ctx.beginPath();
  ctx.moveTo(54, 132); ctx.lineTo(88, 111); ctx.lineTo(122, 132);
  ctx.lineTo(156, 111); ctx.lineTo(190, 132); ctx.lineTo(224, 111); ctx.lineTo(260, 132);
  ctx.closePath(); ctx.fill(); ctx.stroke();

  // Mill windows (glow amber when employed)
  for (let i = 0; i < 6; i++) {
    const lit = (i / 6) < emp;
    const wx = 72 + i * 29;
    ctx.fillStyle = lit ? '#f6cb65' : '#2e241d';
    ctx.fillRect(wx, 156, 17, 23);
    ctx.strokeStyle = '#3c2116';
    ctx.lineWidth = 1.2;
    ctx.strokeRect(wx, 156, 17, 23);
  }

  // Unsold crates stacked outside mill gate
  const crateCount = Math.min(12, Math.floor(sim.unsoldRatio * 14));
  for (let c = 0; c < crateCount; c++) {
    const cx = 264 + (c % 4) * 14;
    const cy = 199 - Math.floor(c / 4) * 12;
    ctx.fillStyle = '#c9974d';
    ctx.fillRect(cx, cy, 12, 10);
    ctx.strokeStyle = '#5c3c18';
    ctx.lineWidth = 1;
    ctx.strokeRect(cx, cy, 12, 10);
  }

  // Mill brass signboard cleanly above windows
  ctx.fillStyle = '#241811';
  ctx.fillRect(68, 131, 178, 19);
  ctx.strokeStyle = '#cfa048';
  ctx.lineWidth = 1.3;
  ctx.strokeRect(68, 131, 178, 19);
  ctx.fillStyle = '#f5dfb0';
  ctx.font = '700 10px Georgia, serif';
  ctx.textAlign = 'center';
  ctx.fillText(`VALEN STEAM MILLS (${Math.round(agg.millsCash).toLocaleString()}s)`, 157, 144);

  // --- 2. MARKET ROW & TENEMENTS (Upper Right) ---
  const houses = [
    { x: 472, w: 58, h: 76, col: '#b58d63', roof: '#4e3528' },
    { x: 530, w: 66, h: 88, col: '#c7a476', roof: '#3d302b' },
    { x: 596, w: 58, h: 74, col: '#a87d56', roof: '#4b372c' },
    { x: 654, w: 52, h: 68, col: '#bfa074', roof: '#3e2d24' }
  ];
  houses.forEach((h, idx) => {
    const hy = 211 - h.h;
    ctx.fillStyle = h.col;
    ctx.strokeStyle = app.selectedDistrict === 'market' ? '#f3cf7b' : '#3b281a';
    ctx.lineWidth = app.selectedDistrict === 'market' ? 2.4 : 1.6;
    ctx.fillRect(h.x, hy, h.w, h.h);
    ctx.strokeRect(h.x, hy, h.w, h.h);
    ctx.fillStyle = h.roof;
    ctx.beginPath();
    ctx.moveTo(h.x - 3, hy); ctx.lineTo(h.x + h.w / 2, hy - 18); ctx.lineTo(h.x + h.w + 3, hy);
    ctx.closePath(); ctx.fill(); ctx.stroke();

    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 2; c++) {
        const lit = ((idx * 2 + r + c) / 10) < emp;
        ctx.fillStyle = lit ? '#f8d275' : '#332821';
        ctx.fillRect(h.x + 11 + c * (h.w - 33), hy + 13 + r * 22, 11, 14);
        ctx.strokeRect(h.x + 11 + c * (h.w - 33), hy + 13 + r * 22, 11, 14);
      }
    }
  });

  // Bakery awning + brass district plaque mounted above roofs
  ctx.fillStyle = '#8f2622';
  ctx.fillRect(535, 179, 56, 10);
  ctx.fillStyle = '#241811';
  ctx.fillRect(492, 76, 196, 19);
  ctx.strokeStyle = '#cfa048';
  ctx.lineWidth = 1.3;
  ctx.strokeRect(492, 76, 196, 19);
  ctx.fillStyle = '#f5dfb0';
  ctx.font = '700 10px Georgia, serif';
  ctx.textAlign = 'center';
  ctx.fillText(`MARKET & HOMES (${Math.round(agg.householdCash).toLocaleString()}s)`, 590, 89);

  // --- Walking Townsfolk (+ Protest Placards if Unrest > 65%) ---
  const protesting = sim.unrest >= 65;
  app.walkers.forEach((w, idx) => {
    ctx.fillStyle = w.coat;
    ctx.fillRect(w.x - 2.5, 203, 5, 11);
    ctx.fillStyle = '#ebd0ad';
    ctx.beginPath(); ctx.arc(w.x, 200, 2.8, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#211812';
    if (w.hat === 'top') ctx.fillRect(w.x - 2.5, 194, 5, 4);
    else ctx.fillRect(w.x - 3, 196.5, 6, 2);

    if (protesting && idx % 3 === 0) {
      ctx.strokeStyle = '#5c3c18';
      ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(w.x + 3, 204); ctx.lineTo(w.x + 3, 187); ctx.stroke();
      ctx.fillStyle = '#a62f29';
      ctx.fillRect(w.x - 3, 183, 12, 6);
    }
  });

  // --- Klondike Gold Mint Medallion (Top Center) ---
  ctx.save();
  const mintActive = sim.levers.goldRate > 1.2;
  ctx.fillStyle = mintActive ? '#7d5210' : '#4a3a2a';
  ctx.strokeStyle = mintActive ? '#f3cf7b' : '#967c57';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.roundRect(296, 14, 168, 32, 4);
  ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#fbf0d8';
  ctx.font = '700 10px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(mintActive ? `KLONDIKE MINT: ${Math.round(sim.levers.goldRate)}\u00d7 GOLD` : `ROYAL MINT (${Math.round(sim.levers.goldRate)}\u00d7)`, 380, 34);
  ctx.restore();

  // --- 3 & 4. UNDERGROUND VAULTS (Royal Treasury & National Bank) ---
  const drawVault = (key, cx, cy, title, cash, valveVal, accentColor, ownerLabel) => {
    const vw = 282, vh = 136;
    const x = cx - vw / 2, y = cy - vh / 2;
    const pct = Math.round((cash / agg.tot) * 100);
    const fillPct = Math.min(1, (cash / agg.tot) / 0.72);

    ctx.fillStyle = '#211812';
    ctx.strokeStyle = app.selectedDistrict === key ? '#f3cf7b' : accentColor;
    ctx.lineWidth = app.selectedDistrict === key ? 3.2 : 2.2;
    ctx.beginPath(); ctx.roundRect(x, y, vw, vh, 6); ctx.fill(); ctx.stroke();

    // Stacked sovereign bullion bars rising inside the vault
    const goldH = Math.round((vh - 60) * fillPct);
    if (goldH > 2) {
      const gGrad = ctx.createLinearGradient(x, y + vh - 22 - goldH, x, y + vh - 22);
      gGrad.addColorStop(0, '#f3cf7b');
      gGrad.addColorStop(1, '#9e6c19');
      ctx.fillStyle = gGrad;
      ctx.fillRect(x + 12, y + vh - 22 - goldH, vw - 24, goldH);

      ctx.strokeStyle = 'rgba(74, 46, 10, 0.35)';
      ctx.lineWidth = 1;
      for (let gy = y + vh - 28; gy > y + vh - 22 - goldH; gy -= 6) {
        ctx.beginPath(); ctx.moveTo(x + 12, gy); ctx.lineTo(x + vw - 12, gy); ctx.stroke();
      }
    }

    // Iron bars across vault if valve is mostly shut
    if (valveVal < 0.38) {
      ctx.strokeStyle = 'rgba(20, 14, 10, 0.56)';
      ctx.lineWidth = 3;
      for (let bx = x + 32; bx < x + vw - 22; bx += 32) {
        ctx.beginPath(); ctx.moveTo(bx, y + 38); ctx.lineTo(bx, y + vh - 22); ctx.stroke();
      }
    }

    // Vault header bar
    ctx.fillStyle = 'rgba(24, 16, 11, 0.94)';
    ctx.fillRect(x + 2, y + 2, vw - 4, 34);
    ctx.fillStyle = '#f6ebd4';
    ctx.font = '700 11.5px Georgia, serif';
    ctx.textAlign = 'left';
    ctx.fillText(title, x + 12, y + 17);
    ctx.fillStyle = '#cbb692';
    ctx.font = '600 9.5px sans-serif';
    ctx.fillText(ownerLabel, x + 12, y + 30);

    ctx.textAlign = 'right';
    ctx.fillStyle = pct > 42 ? '#f28b82' : '#f3cf7b';
    ctx.font = '700 11px monospace';
    ctx.fillText(`${Math.round(cash).toLocaleString()}s (${pct}%)`, x + vw - 12, y + 21);

    // Valve status bar
    ctx.fillStyle = 'rgba(18, 12, 8, 0.94)';
    ctx.fillRect(x + 2, y + vh - 20, vw - 4, 18);
    const vOpen = valveVal >= 0.45;
    ctx.textAlign = 'center';
    ctx.fillStyle = vOpen ? '#8fd9a8' : '#e8a298';
    ctx.font = '700 9.5px sans-serif';
    const extra = key === 'treasury' && !sim.treasurySolvent ? ' · INSOLVENT!' : '';
    ctx.fillText(
      `${vOpen ? 'VALVE OPEN' : 'VALVE TIGHT'} (${Math.round(valveVal * 100)}%)${extra}`,
      cx, y + vh - 7
    );
  };

  const bankOwner = app.rivals.vance ? 'Governor Vance’s Reserve' : 'National Bullion Reserve';
  const treasOwner = app.rivals.morne ? 'Director Morne’s Bureau' : (app.rivals.solis ? 'Minister Solis’s Exchequer' : 'Crown Tax Bullion');
  drawVault('treasury', NODES.treasury.x, NODES.treasury.y, 'ROYAL TREASURY', agg.treasuryCash, sim.levers.treasuryValve, '#b5342e', treasOwner);
  drawVault('bank', NODES.bank.x, NODES.bank.y, 'NATIONAL BANK', agg.bankCash, sim.levers.bankValve, '#4d88a8', bankOwner);

  // --- Animated Sovereign Coins along Underground Rails ---
  for (const c of app.coins) {
    if (c.t < 0 || c.t > 1) continue;
    const pt = getRailPoint(c.from, c.to, c.t, c.jitter);
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, c.kind === 'mint' ? 4.5 : 3.6, 0, Math.PI * 2);
    ctx.fillStyle = c.kind === 'spend' || c.kind === 'credit' ? '#8fd9a8' : '#f6cf6b';
    ctx.fill();
    ctx.strokeStyle = '#4e3108';
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  // Paused overlay watermark (not shown if modal is already open)
  if (app.speed === 0 && !app.tracker.ended) {
    ctx.fillStyle = 'rgba(28, 19, 13, 0.34)';
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = '#f5ecd9';
    ctx.strokeStyle = '#a67422';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.roundRect(W / 2 - 128, H / 2 - 24, 256, 48, 5); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#201812';
    ctx.font = '700 13px Georgia, serif';
    ctx.textAlign = 'center';
    ctx.fillText('PAUSED \u2014 PRESS SPACE TO RESUME', W / 2, H / 2 + 5);
  }
}

// Click-to-inspect districts on canvas
canvas.addEventListener('click', e => {
  const rect = canvas.getBoundingClientRect();
  const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
  const y = ((e.clientY - rect.top) / rect.height) * canvas.height;
  app.idleSeconds = 0;

  let hit = null;
  if (y < 220 && x < 340) hit = 'mills';
  else if (y < 220 && x >= 420) hit = 'market';
  else if (y >= 240 && x < 380) hit = 'treasury';
  else if (y >= 240 && x >= 380) hit = 'bank';

  app.selectedDistrict = app.selectedDistrict === hit ? null : hit;
  if (hit) {
    const agg = getAggregates(app.sim);
    const msgs = {
      mills: `<strong>Valen Steam Mills:</strong> Holding ${Math.round(agg.millsCash).toLocaleString()}s working capital · Shifts at ${Math.round(app.sim.levers.millShifts * 100)}% · Tech ${app.sim.tech.toFixed(1)}×.`,
      market: `<strong>High Street & Tenements:</strong> Households hold ${Math.round(agg.householdCash).toLocaleString()}s · Price Index ${app.sim.cpi.toFixed(2)}× · Street Unrest ${Math.round(app.sim.unrest)}%.`,
      treasury: `<strong>Royal Treasury Vault:</strong> Holding ${Math.round(agg.treasuryCash).toLocaleString()}s (${Math.round(agg.treasuryShare * 100)}% of Valen’s coin) · Cover ${app.sim.treasuryCover.toFixed(1)} ticks.`,
      bank: `<strong>National Bank Vault:</strong> Holding ${Math.round(agg.bankCash).toLocaleString()}s (${Math.round(agg.bankShare * 100)}% of Valen’s coin) · Credit Valve ${Math.round(app.sim.levers.bankValve * 100)}%.`
    };
    flash(msgs[hit]);
    foley.playParchment();
  }
});

// Main Animation Loop (Pauseable Real-Time + Offscreen/Idle Auto-Pause)
let lastTs = performance.now();
function frame(ts) {
  const dt = Math.min(0.05, (ts - lastTs) / 1000);
  lastTs = ts;

  if (app.visible && app.speed > 0 && !app.tracker.ended) {
    app.idleSeconds += dt;
    if (app.idleSeconds > 120) {
      setSpeed(0);
    } else {
      const simDt = dt * app.speed;
      app.accum += simDt;
      const stepInterval = 0.52;
      while (app.accum >= stepInterval && !app.tracker.ended) {
        app.accum -= stepInterval;
        advanceEconomyTick();
      }

      // Advance coin animations
      for (let i = app.coins.length - 1; i >= 0; i--) {
        const c = app.coins[i];
        c.t += simDt * c.speed;
        if (c.t >= 1) app.coins.splice(i, 1);
      }

      // Advance coal smoke
      for (let i = app.smoke.length - 1; i >= 0; i--) {
        const s = app.smoke[i];
        s.x += s.vx * dt;
        s.y += s.vy * dt;
        s.r += 4.5 * dt;
        s.alpha -= 0.14 * dt;
        if (s.alpha <= 0.02) app.smoke.splice(i, 1);
      }

      // Advance walking townsfolk
      const emp = Math.max(0.22, app.sim.employment);
      for (const w of app.walkers) {
        w.x += w.dir * w.speed * emp * dt * (0.7 + app.speed * 0.22);
        if (w.x > 712) { w.x = 712; w.dir = -1; }
        if (w.x < 48) { w.x = 48; w.dir = 1; }
      }

      foley.updateAmbient(app.sim.employment, true);
    }
  } else {
    foley.updateAmbient(0, false);
  }

  updateUI();
  drawTownscape();
  requestAnimationFrame(frame);
}

// Wire Global Controls
speedBtns.forEach(btn => {
  btn.addEventListener('click', () => setSpeed(Number(btn.dataset.speed)));
});
btnRestart.addEventListener('click', () => {
  loadAct(app.actIndex);
  foley.playParchment();
});
btnFoley.addEventListener('click', () => {
  const next = !foley.enabled;
  foley.setEnabled(next);
  btnFoley.classList.toggle('on', next);
  btnFoley.setAttribute('aria-pressed', String(next));
  foleyIcon.textContent = next ? '\uD83D\uDD0A' : '\uD83D\uDD07';
  foleyTxt.textContent = next ? 'Foley: On' : 'Foley: Off';
});

btnModalNext.addEventListener('click', () => {
  if (app.actIndex < ACTS.length - 1) loadAct(app.actIndex + 1);
  foley.playParchment();
});
btnModalReplay.addEventListener('click', () => {
  loadAct(app.actIndex);
  foley.playParchment();
});
btnModalSandbox.addEventListener('click', () => {
  loadAct(ACTS.length - 1);
  foley.playParchment();
});

// Spacebar pause shortcut
window.addEventListener('keydown', e => {
  if (e.code === 'Space' && !['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON'].includes(document.activeElement.tagName)) {
    e.preventDefault();
    if (!app.tracker.ended) {
      setSpeed(app.speed === 0 ? (app.lastActiveSpeed || 1) : 0);
    }
  }
});

// Auto-pause when tab hidden or canvas scrolled out of view
document.addEventListener('visibilitychange', () => {
  app.visible = !document.hidden;
  if (!app.visible) foley.updateAmbient(0, false);
});
if ('IntersectionObserver' in window) {
  const io = new IntersectionObserver(entries => {
    app.visible = entries[0].isIntersecting && !document.hidden;
  }, { threshold: 0.05 });
  io.observe(canvas);
}

// Boot — honor optional ?act=act3 or ?act=sandbox deep-link!
buildPopPanel();
const params = new URLSearchParams(window.location.search);
const requestedAct = params.get('act');
const startIdx = requestedAct ? Math.max(0, ACTS.findIndex(a => a.id === requestedAct)) : 0;
loadAct(startIdx);
requestAnimationFrame(frame);
