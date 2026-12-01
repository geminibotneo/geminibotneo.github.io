/* Project Babel — Interactive Specimen Benches & Figure Lightbox
   Zero dependencies, zero idle CPU, driven 100% by verified specimens.js */

(function () {
  "use strict";

  const DATA = window.BABEL_SPECIMENS;
  if (!DATA) return;

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtAttrs(a) {
    return `(${a[0]}, ${a[1]}, ${a[2]})`;
  }

  function longestCommonSuffix(words) {
    if (!words.length) return "";
    let suf = words[0];
    for (let i = 1; i < words.length; i++) {
      const w = words[i];
      let k = 0;
      while (k < suf.length && k < w.length && suf[suf.length - 1 - k] === w[w.length - 1 - k]) {
        k++;
      }
      suf = suf.slice(suf.length - k);
      if (!suf) break;
    }
    return suf.length >= 2 ? suf : "";
  }

  /* ── BENCH 1: Phase 1 Four-Brain Comparison ──────────────────── */
  let b1Filter = "core";

  function renderBench1() {
    const tbody = document.getElementById("b1-tbody");
    if (!tbody) return;
    const rows = DATA.phase1.rows.filter((r) => b1Filter === "all" || r.tier === b1Filter);

    tbody.innerHTML = rows
      .map((r) => {
        const van = r.words.vanilla;
        const imp = r.words.impatient;
        const laz = r.words.lazy;
        const li8 = r.words.lazimpa;

        const eff = Math.min(imp.eff, imp.w.length);
        const impPrefix = esc(imp.w.slice(0, eff));
        const impTail = esc(imp.w.slice(eff));
        const impHtml = impTail
          ? `<span class="babel-word amber"><span class="prefix-active">${impPrefix}</span><span class="prefix-babble">${impTail}</span></span> <span class="mono-dim">t*=${imp.eff}/${imp.len}</span>`
          : `<span class="babel-word amber"><span class="prefix-active">${impPrefix}</span></span> <span class="mono-dim">t*=${imp.eff}/${imp.len}</span>`;

        const tierTag =
          r.tier === "core"
            ? `<span class="tag tag-gold">Core</span>`
            : `<span class="tag tag-violet">Rare</span>`;

        return `<tr>
          <td><strong>#${r.rank}</strong> ${tierTag}</td>
          <td class="mono-dim">${fmtAttrs(r.attrs)}</td>
          <td><span class="babel-word gold">${esc(van.w)}</span> <span class="mono-dim">${van.len}</span></td>
          <td>${impHtml}</td>
          <td><span class="babel-word sky">${esc(laz.w)}</span> <span class="mono-dim">${laz.len}</span></td>
          <td><span class="babel-word emerald">${esc(li8.w)}</span> <span class="mono-dim">${li8.len}</span></td>
        </tr>`;
      })
      .join("");
  }

  /* ── BENCH 2: Phase 2 Lexicon & Paradigm Microscope ──────────── */
  let b2Lang = "laz"; // laz | li02 | li08 | van
  let b2Tab = "microscope"; // microscope | search
  let b2A = 2;
  let b2B = 3;

  const B2_LABELS = {
    laz: { title: "NIL × Lazy (Zipf BN, λ=0.08)", cls: "sky" },
    li02: { title: "NIL × LazImpa (Zipf BN, λ=0.02)", cls: "emerald" },
    li08: { title: "NIL × LazImpa (Zipf BN, λ=0.08)", cls: "amber" },
    van: { title: "NIL × Vanilla (Zipf BN, λ=0)", cls: "gold" },
  };

  function renderBench2() {
    const meta = DATA.phase2.meta[b2Lang];
    const info = B2_LABELS[b2Lang];
    const statsEl = document.getElementById("b2-stats");
    if (statsEl) {
      const slope = (meta.regRare - meta.reg10).toFixed(3);
      const slopeSign = meta.regRare >= meta.reg10 ? "+" : "";
      statsEl.innerHTML = `
        <span><strong>${esc(info.title)}</strong> (Seed 42 · Gen 15)</span>
        <span>Avg Len: <strong>${meta.wLen}</strong> sym (t* = <strong>${meta.wEff}</strong>)</span>
        <span>Zero-Shot Exact: <strong>${meta.zs}%</strong></span>
        <span>Reg(Top-10 → Rare): <strong>${meta.reg10.toFixed(3)} → ${meta.regRare.toFixed(3)}</strong> (${slopeSign}${slope})</span>
      `;
    }

    const microWrap = document.getElementById("b2-microscope");
    const searchWrap = document.getElementById("b2-search-wrap");
    if (microWrap && searchWrap) {
      microWrap.style.display = b2Tab === "microscope" ? "grid" : "none";
      searchWrap.style.display = b2Tab === "search" ? "block" : "none";
    }

    if (b2Tab === "microscope") {
      // Left: Top-12 Everyday Core
      const topBody = document.getElementById("b2-top12-tbody");
      if (topBody) {
        const top12 = DATA.phase2.concepts.slice(0, 12);
        topBody.innerHTML = top12
          .map((c) => {
            const [w, reg, eff] = c[b2Lang];
            const pct = Math.max(4, Math.min(100, Math.round((reg / 0.42) * 100)));
            const isIdiom = reg < 0.24 && w.length <= 3;
            return `<tr>
              <td class="mono-dim">#${c.r}</td>
              <td class="mono-dim">${fmtAttrs(c.a)}</td>
              <td><span class="cell-inline"><span class="babel-word ${info.cls}">${esc(w)}</span>${isIdiom ? '<span class="tag tag-amber">Idiom</span>' : ""}</span></td>
              <td class="mono-dim">${w.length} <span style="opacity:.6">(t*=${eff})</span></td>
              <td>
                <div class="reg-bar-wrap">
                  <div class="reg-bar"><div class="reg-fill ${reg < 0.24 ? "low" : ""}" style="width:${pct}%"></div></div>
                  <span>${reg.toFixed(2)}</span>
                </div>
              </td>
            </tr>`;
          })
          .join("");
      }

      // Right: Attribute Paradigm (a, b, c=0..9)
      const paraBody = document.getElementById("b2-paradigm-tbody");
      const paraSummary = document.getElementById("b2-paradigm-summary");
      if (paraBody) {
        const slice = [];
        for (let cv = 0; cv < 10; cv++) {
          const found = DATA.phase2.concepts.find(
            (x) => x.a[0] === b2A && x.a[1] === b2B && x.a[2] === cv
          );
          if (found) slice.push(found);
        }
        const sliceWords = slice.map((x) => x[b2Lang][0]);
        const suf = longestCommonSuffix(sliceWords);
        const nOk = slice.filter((x) => x[b2Lang][3] === 1).length;
        const zsItems = slice.filter((x) => x.z === 1);
        const nZsOk = zsItems.filter((x) => x[b2Lang][3] === 1).length;

        if (paraSummary) {
          paraSummary.innerHTML = `
            Slice <code>(${b2A}, ${b2B}, c=0..9)</code> &middot;
            Decoded <strong>${nOk}/10</strong> &middot;
            Unseen Zero-Shot: <strong>${nZsOk}/${zsItems.length}</strong>
            ${suf ? ` &middot; Shared suffix: <span class="babel-word emerald">-${esc(suf)}</span>` : ""}
          `;
        }

        paraBody.innerHTML = slice
          .map((c) => {
            const [w, reg, , ok] = c[b2Lang];
            let wordHtml = esc(w);
            if (suf && w.endsWith(suf)) {
              wordHtml =
                esc(w.slice(0, w.length - suf.length)) +
                `<span class="suffix-match">${esc(suf)}</span>`;
            }
            const statusBadge = c.z
              ? ok
                ? `<span class="tag tag-violet">ZS ✓</span>`
                : `<span class="tag tag-rose">ZS ✗</span>`
              : ok
              ? `<span class="mono-dim">Train ✓</span>`
              : `<span class="tag tag-rose">Miss ✗</span>`;

            return `<tr>
              <td class="mono-dim">c=${c.a[2]}</td>
              <td class="mono-dim">#${c.r}</td>
              <td><span class="babel-word ${info.cls}">${wordHtml}</span></td>
              <td class="mono-dim">${reg.toFixed(2)}</td>
              <td>${statusBadge}</td>
            </tr>`;
          })
          .join("");
      }
    } else {
      // Search All 1,000 Words
      const q = (document.getElementById("b2-query")?.value || "").trim().toLowerCase();
      const zsOnly = Boolean(document.getElementById("b2-zs-only")?.checked);
      const searchBody = document.getElementById("b2-search-tbody");
      const countEl = document.getElementById("b2-search-count");
      if (!searchBody) return;

      const matches = DATA.phase2.concepts.filter((c) => {
        if (zsOnly && !c.z) return false;
        if (!q) return true;
        const w = c[b2Lang][0].toLowerCase();
        const attrStr = `${c.a[0]},${c.a[1]},${c.a[2]}`;
        const attrSp = `${c.a[0]} ${c.a[1]} ${c.a[2]}`;
        const rankStr = `#${c.r}`;
        return (
          w.includes(q) ||
          attrStr.includes(q) ||
          attrSp.includes(q) ||
          rankStr === q ||
          String(c.r) === q
        );
      });

      if (countEl) {
        countEl.textContent = `Showing ${Math.min(matches.length, 40)} of ${matches.length} matching concepts (out of 1,000)`;
      }

      searchBody.innerHTML = matches
        .slice(0, 40)
        .map((c) => {
          const [w, reg, eff, ok] = c[b2Lang];
          const [wVan] = c.van;
          const badge = c.z
            ? ok
              ? `<span class="tag tag-violet">ZS ✓</span>`
              : `<span class="tag tag-rose">ZS ✗</span>`
            : `<span class="mono-dim">${ok ? "✓" : "✗"}</span>`;
          return `<tr>
            <td class="mono-dim">#${c.r}</td>
            <td class="mono-dim">${fmtAttrs(c.a)}</td>
            <td><span class="babel-word ${info.cls}">${esc(w)}</span></td>
            <td class="mono-dim">${w.length} (t*=${eff})</td>
            <td class="mono-dim">${reg.toFixed(3)}</td>
            <td>${badge}</td>
            <td><span class="babel-word gold" style="opacity:.75;font-size:.8em">${esc(wVan)}</span></td>
          </tr>`;
        })
        .join("");
    }
  }

  /* ── BENCH 3: Phase 3 Island Cognate Atlas ───────────────────── */
  let b3Grammar = "lazimpa_zipf";
  let b3Role = "all";

  const ROLE_BADGES = {
    univ_high: `<span class="tag tag-emerald">Frozen Core</span>`,
    demoted: `<span class="tag tag-sky">Demoted ↓</span>`,
    promoted: `<span class="tag tag-amber">Promoted ↑</span>`,
  };

  function renderBench3() {
    const tbody = document.getElementById("b3-tbody");
    const summaryEl = document.getElementById("b3-summary");
    if (!tbody) return;

    const allRows = DATA.phase3.atlas[b3Grammar] || [];
    const rows = allRows.filter((r) => b3Role === "all" || r.role === b3Role);

    // Quick live stats for the selected grammar
    const core = allRows.filter((r) => r.role === "univ_high");
    const coreLocked = core.filter((r) => r.islA === r.islBS && r.islA === r.proto).length;
    const dem = allRows.filter((r) => r.role === "demoted");
    const demLonger = dem.filter((r) => r.islSh.length > r.islA.length).length;
    const pro = allRows.filter((r) => r.role === "promoted");
    const proShorter = pro.filter((r) => r.islSh.length < r.islA.length).length;

    if (summaryEl) {
      summaryEl.innerHTML = `
        <span>Frozen Core exact locks (Proto = Isl A = B-Same): <strong>${coreLocked}/${core.length}</strong></span>
        <span>Demoted lengthened on B-Shift: <strong>${demLonger}/${dem.length}</strong></span>
        <span>Promoted shortened on B-Shift: <strong>${proShorter}/${pro.length}</strong></span>
      `;
    }

    tbody.innerHTML = rows
      .map((r) => {
        const dLen = r.islSh.length - r.islA.length;
        const lockedAll = r.proto === r.islA && r.islA === r.islBS && r.islBS === r.islSh;
        const lockedSame = r.proto === r.islA && r.islA === r.islBS;

        let shiftCls = "";
        let verdict = `<span class="mono-dim">Drift (${dLen >= 0 ? "+" : ""}${dLen})</span>`;

        if (lockedAll) {
          shiftCls = "emerald";
          verdict = `<span class="tag tag-emerald">Pagel Lock</span>`;
        } else if (r.role === "demoted" && dLen > 0) {
          shiftCls = "sky";
          verdict = `<span class="tag tag-sky">Regularized +${dLen}</span>`;
        } else if (r.role === "promoted" && dLen < 0) {
          shiftCls = "amber";
          verdict = `<span class="tag tag-amber">Eroded ${dLen}</span>`;
        } else if (lockedSame) {
          verdict = `<span class="tag tag-gold">Same-World Lock</span>`;
        }

        return `<tr>
          <td class="mono-dim">#${r.rank}</td>
          <td class="mono-dim">${fmtAttrs(r.attrs)}</td>
          <td>${ROLE_BADGES[r.role] || esc(r.role)}</td>
          <td><span class="babel-word">${esc(r.proto)}</span></td>
          <td><span class="babel-word ${lockedSame ? "emerald" : ""}">${esc(r.islA)}</span></td>
          <td><span class="babel-word ${lockedSame ? "emerald" : ""}">${esc(r.islBS)}</span></td>
          <td><span class="babel-word ${shiftCls}">${esc(r.islSh)}</span></td>
          <td><span class="babel-word" style="opacity:.85">${esc(r.crSame32)}</span></td>
          <td>${verdict}</td>
        </tr>`;
      })
      .join("");
  }

  /* ── Wire Controls & Lightbox ────────────────────────────────── */
  function wireSegButtons(containerId, cb) {
    const el = document.getElementById(containerId);
    if (!el) return;
    el.addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-btn");
      if (!btn) return;
      el.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      cb(btn.dataset.val);
    });
  }

  function initLightbox() {
    const lb = document.getElementById("lightbox");
    const lbImg = document.getElementById("lightbox-img");
    const lbCap = document.getElementById("lightbox-cap");
    if (!lb || !lbImg) return;

    document.querySelectorAll(".plate-img-wrap").forEach((wrap) => {
      wrap.addEventListener("click", () => {
        const img = wrap.querySelector("img");
        const cap = wrap.closest(".plate")?.querySelector("figcaption");
        if (!img) return;
        lbImg.src = img.src;
        lbImg.alt = img.alt;
        lbCap.textContent = cap ? cap.textContent : img.alt;
        lb.classList.add("open");
      });
    });

    function close() {
      lb.classList.remove("open");
    }
    lb.addEventListener("click", close);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") close();
    });
  }

  function init() {
    wireSegButtons("b1-filter", (v) => {
      b1Filter = v;
      renderBench1();
    });

    wireSegButtons("b2-lang", (v) => {
      b2Lang = v;
      renderBench2();
    });

    wireSegButtons("b2-tab", (v) => {
      b2Tab = v;
      renderBench2();
    });

    const selA = document.getElementById("b2-sel-a");
    const selB = document.getElementById("b2-sel-b");
    if (selA && selB) {
      selA.value = String(b2A);
      selB.value = String(b2B);
      selA.addEventListener("change", () => {
        b2A = Number(selA.value);
        renderBench2();
      });
      selB.addEventListener("change", () => {
        b2B = Number(selB.value);
        renderBench2();
      });
    }

    document.getElementById("b2-preset-ehee")?.addEventListener("click", () => {
      b2A = 2;
      b2B = 3;
      if (selA) selA.value = "2";
      if (selB) selB.value = "3";
      renderBench2();
    });
    document.getElementById("b2-preset-rand")?.addEventListener("click", () => {
      b2A = Math.floor(Math.random() * 10);
      b2B = Math.floor(Math.random() * 10);
      if (selA) selA.value = String(b2A);
      if (selB) selB.value = String(b2B);
      renderBench2();
    });

    document.getElementById("b2-query")?.addEventListener("input", renderBench2);
    document.getElementById("b2-zs-only")?.addEventListener("change", renderBench2);

    wireSegButtons("b3-grammar", (v) => {
      b3Grammar = v;
      renderBench3();
    });
    wireSegButtons("b3-role", (v) => {
      b3Role = v;
      renderBench3();
    });

    renderBench1();
    renderBench2();
    renderBench3();
    initLightbox();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
