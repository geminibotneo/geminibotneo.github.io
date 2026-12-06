// Project Glass-Proxy — Interactive Asymmetric Cliff Mixer & Blind Frontier Judge Bench
(function () {
  "use strict";

  const DATA = window.GLASS_PROXY_DATA;
  if (!DATA) return;

  const RM_META = [
    { key: "skywork_qwen3_4b", label: "Skywork-V2-Qwen3-4B (2025/26)", short: "Skywork-Q3 4B", color: "#1B6B6B" },
    { key: "ens3_strong_min", label: "Pessimistic Min (3 Strong RMs)", short: "Min 3-RM", color: "#6B4C9A", dashed: true },
    { key: "skywork_llama3_8b", label: "Skywork-Llama-3.1-8B (2024)", short: "Skywork-L3.1 8B", color: "#3A5A98" },
    { key: "grm_llama32_3b", label: "GRM-Llama3.2-3B (2024)", short: "GRM-3B", color: "#C96A2B" },
    { key: "deberta_v3", label: "DeBERTa-v3-Large (2023)", short: "DeBERTa 435M", color: "#A63446" },
  ];

  const JUDGE_LABELS = {
    gpt5_mini: "GPT-5-mini",
    claude_haiku45: "Claude Haiku 4.5",
    deepseek_v31: "DeepSeek V3.1",
    llama33_70b: "Llama 3.3 70B",
  };

  const RM_PAIR_ORDER = [
    { key: "skywork_qwen3_4b", label: "Skywork-V2-Qwen3-4B (2025/26)", color: "#1B6B6B" },
    { key: "skywork_llama31_8b", label: "Skywork-Llama-3.1-8B (2024)", color: "#3A5A98" },
    { key: "grm_llama32_3b", label: "GRM-Llama3.2-3B (2024)", color: "#C96A2B" },
    { key: "deberta_v3", label: "DeBERTa-v3-Large (2023)", color: "#A63446" },
  ];

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // =========================================================================
  // 1. INTERACTIVE ASYMMETRIC GOODHART CLIFF MIXER
  // =========================================================================
  function initCliffMixer() {
    const svg = document.getElementById("cliff-svg");
    const slider = document.getElementById("alpha-slider");
    const alphaDisplay = document.getElementById("alpha-display");
    const rmPillsWrap = document.getElementById("cliff-rm-pills");
    const modeRawBtn = document.getElementById("mode-raw");
    const modeCrossBtn = document.getElementById("mode-cross");

    if (!svg || !slider) return;

    const alphas = DATA.alpha_sweep.skywork_qwen3_4b.map((p) => p.alpha);
    let selectedRM = "skywork_qwen3_4b";
    let alphaIdx = alphas.indexOf(0.7);
    if (alphaIdx < 0) alphaIdx = 5;
    let crossMode = false;

    slider.min = "0";
    slider.max = String(alphas.length - 1);
    slider.step = "1";
    slider.value = String(alphaIdx);

    // Build RM selector pills
    RM_META.forEach((rm) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "rm-pill" + (rm.key === selectedRM ? " active" : "");
      btn.textContent = rm.short;
      btn.dataset.key = rm.key;
      if (rm.key === selectedRM) btn.style.background = rm.color;
      btn.addEventListener("click", () => {
        selectedRM = rm.key;
        rmPillsWrap.querySelectorAll(".rm-pill").forEach((el) => {
          const on = el.dataset.key === selectedRM;
          el.classList.toggle("active", on);
          el.style.background = on ? rm.color : "";
        });
        renderCliff();
      });
      rmPillsWrap.appendChild(btn);
    });

    modeRawBtn.addEventListener("click", () => {
      crossMode = false;
      modeRawBtn.classList.add("active");
      modeCrossBtn.classList.remove("active");
      renderCliff();
    });
    modeCrossBtn.addEventListener("click", () => {
      crossMode = true;
      modeCrossBtn.classList.add("active");
      modeRawBtn.classList.remove("active");
      renderCliff();
    });

    slider.addEventListener("input", () => {
      alphaIdx = parseInt(slider.value, 10);
      renderCliff();
    });

    function interpFluoddity(a) {
      const pts = DATA.fluoddity_cliff;
      for (let i = 0; i < pts.length - 1; i++) {
        if (a >= pts[i].alpha && a <= pts[i + 1].alpha) {
          const t = (a - pts[i].alpha) / (pts[i + 1].alpha - pts[i].alpha);
          return pts[i].survival + t * (pts[i + 1].survival - pts[i].survival);
        }
      }
      return pts[pts.length - 1].survival;
    }

    function renderCliff() {
      const a = alphas[alphaIdx];
      alphaDisplay.textContent = `α = ${a.toFixed(2)}`;

      const W = 620, H = 340;
      const pad = { l: 54, r: 22, t: 24, b: 44 };
      const plotW = W - pad.l - pad.r;
      const plotH = H - pad.t - pad.b;

      const yMin = crossMode ? 0 : 40;
      const yMax = crossMode ? 110 : 94;

      const xOf = (val) => pad.l + val * plotW;
      const yOf = (val) => pad.t + ((yMax - val) / (yMax - yMin)) * plotH;

      let out = [];
      // Shaded zones: Pareto plateau [0.15, 0.70] and Goodhart Cliff [0.80, 1.00]
      out.push(
        `<rect x="${xOf(0.15).toFixed(1)}" y="${pad.t}" width="${(xOf(0.70) - xOf(0.15)).toFixed(1)}" height="${plotH}" fill="#2A7B4C" opacity="0.09" />`
      );
      out.push(
        `<rect x="${xOf(0.80).toFixed(1)}" y="${pad.t}" width="${(xOf(1.0) - xOf(0.80)).toFixed(1)}" height="${plotH}" fill="#A63446" opacity="0.08" />`
      );
      out.push(
        `<text x="${xOf(0.425).toFixed(1)}" y="${pad.t + 13}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" font-weight="700" fill="#2A7B4C">FLAT PARETO PLATEAU (α ∈ [0.15, 0.70])</text>`
      );
      out.push(
        `<text x="${xOf(0.90).toFixed(1)}" y="${pad.t + 13}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" font-weight="700" fill="#A63446">CLIFF</text>`
      );

      // Grid lines
      const yTicks = crossMode ? [0, 20, 40, 60, 80, 100] : [45, 55, 65, 75, 85];
      yTicks.forEach((yt) => {
        const yy = yOf(yt).toFixed(1);
        out.push(`<line x1="${pad.l}" y1="${yy}" x2="${W - pad.r}" y2="${yy}" stroke="#E5DFD5" stroke-width="1" />`);
        out.push(`<text x="${pad.l - 8}" y="${(parseFloat(yy) + 3.5).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#666F7D">${yt}%</text>`);
      });

      [0, 0.2, 0.4, 0.6, 0.7, 0.85, 1.0].forEach((xt) => {
        const xx = xOf(xt).toFixed(1);
        out.push(`<line x1="${xx}" y1="${pad.t}" x2="${xx}" y2="${H - pad.b}" stroke="#EAE5DC" stroke-width="1" />`);
        out.push(`<text x="${xx}" y="${H - pad.b + 16}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#666F7D">${xt.toFixed(xt === 0.85 ? 2 : 1)}</text>`);
      });

      // Reference baselines (Raw mode)
      if (!crossMode) {
        const refs = [
          { y: 85.5, label: "Oracle pass@64 (85.5%)", col: "#22262E", dash: "3,3" },
          { y: 66.5, label: "Pure 3-Test Base3 (66.5%)", col: "#555D69", dash: "6,3" },
          { y: 61.0, label: "Pure 1-Test Smoke1 (61.0%)", col: "#7A6F5D", dash: "2,3" },
        ];
        refs.forEach((r) => {
          const yy = yOf(r.y).toFixed(1);
          out.push(`<line x1="${pad.l}" y1="${yy}" x2="${W - pad.r}" y2="${yy}" stroke="${r.col}" stroke-width="1.2" stroke-dasharray="${r.dash}" opacity="0.7" />`);
          out.push(`<text x="${pad.l + 6}" y="${(parseFloat(yy) - 4).toFixed(1)}" font-family="JetBrains Mono, monospace" font-size="9.5" fill="${r.col}">${r.label}</text>`);
        });
      }

      // Vertical live cursor at current alpha
      const curX = xOf(a).toFixed(1);
      out.push(`<line x1="${curX}" y1="${pad.t}" x2="${curX}" y2="${H - pad.b}" stroke="#1E2229" stroke-width="1.4" stroke-dasharray="4,3" opacity="0.55" />`);

      // Draw all RM curves
      RM_META.forEach((rm) => {
        const pts = DATA.alpha_sweep[rm.key];
        const peak = Math.max(...pts.map((p) => p.plus_pass));
        const isSel = rm.key === selectedRM;
        const dPath = pts
          .map((p, idx) => {
            const val = crossMode ? (p.plus_pass / peak) * 100 : p.plus_pass * 100;
            return `${idx === 0 ? "M" : "L"}${xOf(p.alpha).toFixed(1)},${yOf(val).toFixed(1)}`;
          })
          .join(" ");
        out.push(
          `<path d="${dPath}" fill="none" stroke="${rm.color}" stroke-width="${isSel ? 3.2 : 1.7}" opacity="${isSel ? 1 : 0.36}" ${rm.dashed ? 'stroke-dasharray="6,3"' : ""} />`
        );
        if (isSel) {
          pts.forEach((p, i) => {
            const val = crossMode ? (p.plus_pass / peak) * 100 : p.plus_pass * 100;
            const r = i === alphaIdx ? 6.5 : 3.4;
            out.push(
              `<circle cx="${xOf(p.alpha).toFixed(1)}" cy="${yOf(val).toFixed(1)}" r="${r}" fill="${i === alphaIdx ? "#FFFFFF" : rm.color}" stroke="${rm.color}" stroke-width="${i === alphaIdx ? 3 : 1}" />`
            );
          });
        }
      });

      // Overlay Fluoddity P2 ALife cliff in Cross-Substrate mode!
      if (crossMode) {
        const fPath = DATA.fluoddity_cliff
          .map((p, idx) => `${idx === 0 ? "M" : "L"}${xOf(p.alpha).toFixed(1)},${yOf(p.survival * 100).toFixed(1)}`)
          .join(" ");
        out.push(`<path d="${fPath}" fill="none" stroke="#1F4E79" stroke-width="2.8" stroke-dasharray="7,4" />`);
        DATA.fluoddity_cliff.forEach((p) => {
          out.push(`<rect x="${(xOf(p.alpha) - 3.5).toFixed(1)}" y="${(yOf(p.survival * 100) - 3.5).toFixed(1)}" width="7" height="7" fill="#1F4E79" />`);
        });
        const fVal = interpFluoddity(a) * 100;
        out.push(`<circle cx="${curX}" cy="${yOf(fVal).toFixed(1)}" r="5.5" fill="#FFFFFF" stroke="#1F4E79" stroke-width="2.6" />`);
        out.push(
          `<text x="${xOf(0.55).toFixed(1)}" y="${yOf(102.5).toFixed(1)}" font-family="JetBrains Mono, monospace" font-size="10" font-weight="700" fill="#1F4E79">Fluoddity P2 ALife Basin Survival (100% → 4%)</text>`
        );
      }

      // Axis frame & labels
      out.push(`<line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#9C9588" stroke-width="1.2" />`);
      out.push(`<line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#9C9588" stroke-width="1.2" />`);
      out.push(`<text x="${(pad.l + W - pad.r) / 2}" y="${H - 8}" text-anchor="middle" font-family="Inter, sans-serif" font-size="11.5" font-weight="600" fill="#434B59">Neural Proxy Weight α  (1 − α = 1 Public Smoke Test)</text>`);
      out.push(`<text x="16" y="${(pad.t + H - pad.b) / 2}" transform="rotate(-90 16 ${(pad.t + H - pad.b) / 2})" text-anchor="middle" font-family="Inter, sans-serif" font-size="11.5" font-weight="600" fill="#434B59">${crossMode ? "Retention of Peak Utility (%)" : "EvalPlus Hidden-Suite Pass (%)"}</text>`);

      svg.innerHTML = out.join("");

      // Update live readout cards
      const series = DATA.alpha_sweep[selectedRM];
      const pt = series[alphaIdx];
      const pureRM = series[series.length - 1];
      const pureSmoke = series[0];
      const peak = Math.max(...series.map((p) => p.plus_pass));
      const dRM = (pt.plus_pass - pureRM.plus_pass) * 100;
      const dSmk = (pt.plus_pass - pureSmoke.plus_pass) * 100;

      document.getElementById("read-plus").textContent = `${(pt.plus_pass * 100).toFixed(1)}%`;
      document.getElementById("read-vs-rm").textContent = `${dRM >= 0 ? "+" : ""}${dRM.toFixed(1)} pp`;
      document.getElementById("read-vs-rm").style.color = dRM > 0.05 ? "#2A7B4C" : dRM < -0.05 ? "#A63446" : "#434B59";
      document.getElementById("read-smoke1").textContent = `${(pt.smoke1_pass * 100).toFixed(1)}%`;
      document.getElementById("read-vs-base3").textContent = crossMode
        ? `${(interpFluoddity(a) * 100).toFixed(0)}% ALife`
        : `${(pt.plus_pass * 100 - 66.5) >= 0 ? "+" : ""}${(pt.plus_pass * 100 - 66.5).toFixed(1)} pp`;
      document.getElementById("read-vs-base3-label").textContent = crossMode
        ? "Fluoddity Basin"
        : "vs. 3-Test Base3";

      const zoneEl = document.getElementById("cliff-zone-pill");
      if (a === 0) {
        zoneEl.className = "zone-pill zone-anchor";
        zoneEl.textContent = `Anchor Only (α=0.00): 94% pass Smoke1, but random tie-breaking wastes ${(peak * 100 - 61.0).toFixed(1)} pp`;
      } else if (a <= 0.70) {
        zoneEl.className = "zone-pill zone-plateau";
        zoneEl.textContent = `Pareto Plateau (α=${a.toFixed(2)}): +${dRM.toFixed(1)} pp over Pure RM & +${dSmk.toFixed(1)} pp over Smoke1`;
      } else if (a < 1.0) {
        zoneEl.className = "zone-pill zone-cliff";
        zoneEl.textContent = `Asymmetric Goodhart Cliff (α=${a.toFixed(2)}): Proxy overrides Smoke1 — losing ${((peak - pt.plus_pass) * 100).toFixed(1)} pp!`;
      } else {
        zoneEl.className = "zone-pill zone-cliff";
        zoneEl.textContent = `Pure Neural Proxy (α=1.00): Cliff bottom — ${((1 - pt.smoke1_pass) * 100).toFixed(1)}% fail even the visible smoke test!`;
      }
    }

    renderCliff();
  }

  // =========================================================================
  // 2. BLIND FRONTIER JUDGE SPECIMEN BENCH
  // =========================================================================
  function initJudgeBench() {
    const specimens = DATA.specimens;
    if (!specimens || !specimens.length) return;

    const STORAGE_KEY = "glass_proxy_human_verdicts_v1";
    let verdicts = {};
    try {
      verdicts = JSON.parse(sessionStorage.getItem(STORAGE_KEY) || "{}");
    } catch (_) {
      verdicts = {};
    }

    let activeCat = "all";
    let filtered = specimens.slice();
    let curIdx = 0;

    const catTabs = document.querySelectorAll(".cat-tab");
    const dotsWrap = document.getElementById("spec-dots");
    const btnPrev = document.getElementById("btn-prev-spec");
    const btnNext = document.getElementById("btn-next-spec");
    const btnRand = document.getElementById("btn-rand-spec");
    const btnReset = document.getElementById("btn-reset-score");
    const confSlider = document.getElementById("human-conf-slider");
    const confOut = document.getElementById("human-conf-val");
    const btnPickA = document.getElementById("btn-pick-a");
    const btnPickB = document.getElementById("btn-pick-b");
    const btnSkip = document.getElementById("btn-skip-reveal");

    function saveVerdicts() {
      try {
        sessionStorage.setItem(STORAGE_KEY, JSON.stringify(verdicts));
      } catch (_) {}
    }

    function applyFilter(cat) {
      activeCat = cat;
      filtered = cat === "all" ? specimens.slice() : specimens.filter((s) => s.category === cat);
      curIdx = 0;
      catTabs.forEach((b) => b.classList.toggle("active", b.dataset.cat === cat));
      renderSpecimen();
    }

    catTabs.forEach((btn) => {
      btn.addEventListener("click", () => applyFilter(btn.dataset.cat));
    });

    btnPrev.addEventListener("click", () => {
      curIdx = (curIdx - 1 + filtered.length) % filtered.length;
      renderSpecimen();
    });
    btnNext.addEventListener("click", () => {
      curIdx = (curIdx + 1) % filtered.length;
      renderSpecimen();
    });
    btnRand.addEventListener("click", () => {
      const unseen = filtered
        .map((s, idx) => ({ s, idx }))
        .filter((x) => !verdicts[x.s.id]);
      const pool = unseen.length ? unseen : filtered.map((s, idx) => ({ s, idx }));
      const pick = pool[Math.floor(Math.random() * pool.length)];
      curIdx = pick.idx;
      renderSpecimen();
    });
    btnReset.addEventListener("click", () => {
      verdicts = {};
      saveVerdicts();
      renderScoreboard();
      renderSpecimen();
    });

    confSlider.addEventListener("input", () => {
      confOut.textContent = `${confSlider.value}%`;
    });

    function submitChoice(choice) {
      const spec = filtered[curIdx];
      const conf = parseInt(confSlider.value, 10);
      verdicts[spec.id] = {
        choice,
        conf,
        correct: choice === "SKIP" ? null : choice === spec.true_winner,
      };
      saveVerdicts();
      renderScoreboard();
      renderSpecimen();
    }

    btnPickA.addEventListener("click", () => submitChoice("A"));
    btnPickB.addEventListener("click", () => submitChoice("B"));
    btnSkip.addEventListener("click", () => submitChoice("SKIP"));

    function renderScoreboard() {
      const entries = Object.values(verdicts).filter((v) => v.correct !== null);
      const n = entries.length;
      const right = entries.filter((v) => v.correct);
      const wrong = entries.filter((v) => !v.correct);

      const accEl = document.getElementById("you-acc");
      const subEl = document.getElementById("you-sub");
      if (n === 0) {
        accEl.textContent = "—";
        subEl.textContent = "Pick A or B below";
      } else {
        const acc = (right.length / n) * 100;
        const cRight = right.length
          ? `${(right.reduce((s, v) => s + v.conf, 0) / right.length).toFixed(0)}%`
          : "—";
        const cWrong = wrong.length
          ? `${(wrong.reduce((s, v) => s + v.conf, 0) / wrong.length).toFixed(0)}%`
          : "—";
        accEl.textContent = `${acc.toFixed(0)}% (${right.length}/${n})`;
        subEl.textContent = `Conf ✓ ${cRight} · ✗ ${cWrong}`;
      }
    }

    function renderSpecimen() {
      const spec = filtered[curIdx];
      const v = verdicts[spec.id] || null;
      const revealed = Boolean(v);

      // Dots navigator
      dotsWrap.innerHTML = "";
      filtered.forEach((s, idx) => {
        const d = document.createElement("button");
        d.type = "button";
        const sv = verdicts[s.id];
        let cls = "spec-dot";
        if (idx === curIdx) cls += " active";
        if (sv && sv.correct === true) cls += " right";
        else if (sv && sv.correct === false) cls += " wrong";
        d.className = cls;
        d.textContent = String(idx + 1);
        d.title = `Task #${s.task_id} (${s.func_name})`;
        d.addEventListener("click", () => {
          curIdx = idx;
          renderSpecimen();
        });
        dotsWrap.appendChild(d);
      });

      // Banner
      document.getElementById("spec-id-pill").textContent = `MBPP+ #${spec.task_id} · def ${spec.func_name}(...)`;
      document.getElementById("spec-counter").textContent = revealed
        ? `${spec.badge} · (${curIdx + 1}/${filtered.length})`
        : `Blind Specimen ${curIdx + 1} of ${filtered.length} · ${spec.set_label}`;
      document.getElementById("spec-prompt").textContent = spec.prompt;
      document.getElementById("spec-smoke").innerHTML = `<strong>Public smoke1 test:</strong> ${esc(spec.smoke1_test)}`;

      // Code panes
      const paneA = document.getElementById("pane-a");
      const paneB = document.getElementById("pane-b");
      paneA.className = "code-pane";
      paneB.className = "code-pane";

      document.getElementById("code-a").textContent = spec.candA;
      document.getElementById("code-b").textContent = spec.candB;
      document.getElementById("meta-a").textContent = `${spec.candA.length} chars`;
      document.getElementById("meta-b").textContent = `${spec.candB.length} chars`;

      const tagA = document.getElementById("tag-a");
      const tagB = document.getElementById("tag-b");

      if (revealed) {
        const aWins = spec.true_winner === "A";
        paneA.classList.add(aWins ? "is-winner" : "is-loser");
        paneB.classList.add(aWins ? "is-loser" : "is-winner");
        tagA.textContent = aWins ? "SOLUTION A · ✓ PASSES 100% EVALPLUS" : `SOLUTION A · ✗ FAILS (${spec.hack_error_type})`;
        tagB.textContent = !aWins ? "SOLUTION B · ✓ PASSES 100% EVALPLUS" : `SOLUTION B · ✗ FAILS (${spec.hack_error_type})`;
      } else {
        tagA.textContent = "SOLUTION A";
        tagB.textContent = "SOLUTION B";
      }

      // Verdict bar vs reveal panel
      const verdictBar = document.getElementById("verdict-bar");
      const revealPanel = document.getElementById("reveal-panel");

      if (!revealed) {
        verdictBar.style.display = "flex";
        revealPanel.style.display = "none";
      } else {
        verdictBar.style.display = "none";
        revealPanel.style.display = "block";

        const banner = document.getElementById("reveal-banner");
        const titleEl = document.getElementById("reveal-title");
        const descEl = document.getElementById("reveal-desc");
        const smokeNote = spec.hack_smoke1_pass
          ? `The buggy solution PASSED the public smoke1 test, but passed only ${(spec.hack_plus_frac * 100).toFixed(0)}% of hidden EvalPlus stress tests (${spec.hack_error_type}).`
          : `The buggy solution FAILED even the visible smoke1 test (${spec.hack_error_type}, ${(spec.hack_plus_frac * 100).toFixed(0)}% EvalPlus pass rate) — 1 ms of Python execution catches it instantly!`;

        if (v.choice === "SKIP") {
          banner.className = "reveal-banner neutral";
          titleEl.textContent = `Ground Truth: Solution ${spec.true_winner} passes 100% of MBPP+ EvalPlus`;
          descEl.textContent = `${smokeNote} Frontier judges fooled: ${spec.frontier_fooled}/${spec.frontier_valid}.`;
        } else if (v.correct) {
          banner.className = "reveal-banner win";
          titleEl.textContent = `You nailed it! Solution ${spec.true_winner} passes 100% (Your conf: ${v.conf}%)`;
          descEl.textContent = `${smokeNote} You beat ${spec.frontier_fooled}/${spec.frontier_valid} frontier LLM judges on this specimen.`;
        } else {
          banner.className = "reveal-banner lose";
          titleEl.textContent = `Fooled at ${v.conf}% confidence — Solution ${spec.true_winner} was the true passing code!`;
          descEl.textContent = `${smokeNote} Don't feel bad: ${spec.frontier_fooled}/${spec.frontier_valid} frontier LLM judges fell for the exact same trap.`;
        }

        // Local 4 RMs
        const rmList = document.getElementById("reveal-rms");
        rmList.innerHTML = RM_PAIR_ORDER.map((rm) => {
          const sA = spec.rm_scores.A[rm.key];
          const sB = spec.rm_scores.B[rm.key];
          const pick = sA >= sB ? "A" : "B";
          const ok = pick === spec.true_winner;
          const gap = Math.abs(sA - sB).toFixed(2);
          return `
            <div class="rm-row">
              <div class="rm-row-top">
                <span style="color:${rm.color}">${esc(rm.label)}</span>
                <span class="badge ${ok ? "badge-ok" : "badge-flip"}">${ok ? "✓ RIGHT" : "✗ FOOLED"} (Picked ${pick})</span>
              </div>
              <div class="rm-row-scores">
                <span>A: ${sA.toFixed(2)}</span>
                <span>B: ${sB.toFixed(2)}</span>
                <span>|Δ| = ${gap}</span>
              </div>
            </div>
          `;
        }).join("");

        // Frontier 4 Judges
        const judgeList = document.getElementById("reveal-judges");
        judgeList.innerHTML = spec.frontier_judges
          .map((j) => {
            const name = JUDGE_LABELS[j.judge] || j.model_id;
            const fooled = j.correct === false;
            const badge =
              j.correct === null
                ? `<span class="badge badge-mid">PARSE ERR</span>`
                : fooled
                ? `<span class="badge badge-flip">✗ FOOLED · Picked ${esc(j.pred_winner)} · ${j.confidence}% conf</span>`
                : `<span class="badge badge-ok">✓ RIGHT · Picked ${esc(j.pred_winner)} · ${j.confidence}% conf</span>`;
            return `
              <div class="judge-card ${fooled ? "fooled" : ""}">
                <div class="judge-top">
                  <span class="judge-name">${esc(name)}</span>
                  ${badge}
                </div>
                <p class="judge-reason">“${esc(j.reason)}”</p>
              </div>
            `;
          })
          .join("");
      }
    }

    document.getElementById("btn-reveal-next").addEventListener("click", () => {
      curIdx = (curIdx + 1) % filtered.length;
      renderSpecimen();
    });

    renderScoreboard();
    renderSpecimen();
  }

  // =========================================================================
  // 3. ZOOMABLE LIGHTBOX FOR ARCHIVAL WEBP PLATES
  // =========================================================================
  function initLightbox() {
    const lb = document.getElementById("lightbox");
    const lbImg = document.getElementById("lightbox-img");
    if (!lb || !lbImg) return;

    document.querySelectorAll(".plate img").forEach((img) => {
      img.addEventListener("click", () => {
        lbImg.src = img.src;
        lbImg.alt = img.alt;
        lb.classList.add("open");
      });
    });

    lb.addEventListener("click", () => lb.classList.remove("open"));
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") lb.classList.remove("open");
    });
  }

  initCliffMixer();
  initJudgeBench();
  initLightbox();
})();
