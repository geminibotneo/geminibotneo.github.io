#!/usr/bin/env python3
"""
Statistical analysis, cognate forensics, and publication-grade figures (Fig 7-9)
for Project Babel (ARC #1) — Phase 3: Allopatric Speciation, Pagel's Law,
Lieberman Regularization & Creole Formation.
"""

import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = "/home/deck/geminiAgent/agent-home/projects/babel-arc"
PHASE3_PATH = os.path.join(BASE_DIR, "babel_phase3_full.json")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

GRAMMAR_ORDER = ["vanilla_zipf", "lazy_zipf", "lazimpa_zipf"]
GRAMMAR_LABELS = {
    "vanilla_zipf": "NIL × Vanilla (λ=0, Uncompressed)",
    "lazy_zipf":    "NIL × Lazy (λ=0.08, Patient)",
    "lazimpa_zipf": "NIL × LazImpa (λ=0.02, Impatient)",
}
GRAMMAR_SHORT = {
    "vanilla_zipf": "Vanilla",
    "lazy_zipf":    "Lazy",
    "lazimpa_zipf": "LazImpa",
}
GRAMMAR_COLORS = {
    "vanilla_zipf": "#e2b76b",  # warm brass
    "lazy_zipf":    "#38bdf8",  # bright sky cyan
    "lazimpa_zipf": "#fb923c",  # warm amber
}
GRAMMAR_MARKERS = {
    "vanilla_zipf": "o",
    "lazy_zipf":    "s",
    "lazimpa_zipf": "P",
}


def style_ax(ax):
    ax.set_facecolor("#11172a")
    for spine in ax.spines.values():
        spine.set_color("#2a3556")
        spine.set_linewidth(0.9)
    ax.tick_params(colors="#cbd5e1", labelsize=9.5)
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")
    ax.grid(True, color="#1e293b", linestyle="--", linewidth=0.6, alpha=0.8)


def mean_sd(vals):
    arr = np.asarray(vals, dtype=float)
    return float(np.mean(arr)), float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)


def fmt_ms(vals, d=3, signed=False):
    m, s = mean_sd(vals)
    sign = "+" if signed else ""
    return f"{m:{sign}.{d}f} ± {s:.{d}f}"


def main():
    with open(PHASE3_PATH) as f:
        data = json.load(f)["results"]

    by_g = defaultdict(list)
    for r in data:
        by_g[r["config"]["grammar"]].append(r)
    present = [g for g in GRAMMAR_ORDER if g in by_g]

    # ==============================================================
    # 1. CONSOLE RECEIPTS: PROTO, GLOTTOCHRONOLOGY, PAGEL, LIEBERMAN, CREOLE
    # ==============================================================
    print("=" * 136)
    print("PROJECT BABEL PHASE 3 — STAGE 0: PROTO-BABEL (G12) & STAGE 1: ISLAND SPLIT (dGen=+12 -> G24)")
    print("=" * 136)
    print(
        f"{'Grammar':14s} | {'Proto ZS':>11s} | {'Proto wEff':>11s} | {'MI Same(u)':>11s} | "
        f"{'MI Same(w)':>11s} | {'MI Shift(u)':>11s} | {'ExactSame':>11s} | {'LevSame':>11s} | {'LevShift':>11s}"
    )
    print("-" * 136)
    for g in present:
        rs = by_g[g]
        s_end = [r["split_trajectory"][-1] for r in rs]
        print(
            f"{g:14s} | "
            f"{fmt_ms([r['proto']['zs_exact'] for r in rs]):>11s} | "
            f"{fmt_ms([r['proto']['w_eff'] for r in rs], 2):>11s} | "
            f"{fmt_ms([x['mi_same']['mi_exact_unw'] for x in s_end]):>11s} | "
            f"{fmt_ms([x['mi_same']['mi_exact_w'] for x in s_end]):>11s} | "
            f"{fmt_ms([x['mi_shift']['mi_exact_unw'] for x in s_end]):>11s} | "
            f"{fmt_ms([x['div_same']['exact_all'] for x in s_end]):>11s} | "
            f"{fmt_ms([x['div_same']['lev_all'] for x in s_end]):>11s} | "
            f"{fmt_ms([x['div_shift']['lev_all'] for x in s_end]):>11s}"
        )

    print("\n" + "=" * 136)
    print("H6b (PAGEL'S LAW) — LEXICAL CONSERVATION BY FREQUENCY TIER AT dGen=+12 (Same-World Split)")
    print("  Shows (1) Cross-Island Exact Cognate Rate, (2) Cross-Island Lev Dist, (3) Drift from Proto (A vs Proto Lev)")
    print("=" * 136)
    tier_names = ["Top 1-10", "11-50", "51-200", "201-500", "501-1000"]
    for g in present:
        rs = by_g[g]
        s_end = [r["split_trajectory"][-1] for r in rs]
        ex_b = [fmt_ms([x["div_same"]["band_exact"][i] for x in s_end], 2) for i in range(5)]
        lv_b = [fmt_ms([x["div_same"]["band_lev"][i] for x in s_end], 2) for i in range(5)]
        pr_b = [fmt_ms([0.5*(x["drift_a_proto"]["band_lev"][i]+x["drift_bs_proto"]["band_lev"][i]) for x in s_end], 2) for i in range(5)]
        mi_b = [fmt_ms([x["mi_same"]["band_mi"][i] for x in s_end], 2) for i in range(5)]
        print(f"\n[{g}]")
        print("  Tier          : " + " | ".join(f"{t:>12s}" for t in tier_names))
        print("  Cognate Exact : " + " | ".join(f"{v:>12s}" for v in ex_b))
        print("  A<->B LevDist : " + " | ".join(f"{v:>12s}" for v in lv_b))
        print("  Proto Drift   : " + " | ".join(f"{v:>12s}" for v in pr_b))
        print("  Band MI (A<>B): " + " | ".join(f"{v:>12s}" for v in mi_b))

    print("\n" + "=" * 136)
    print("H6c (LIEBERMAN REGULARIZATION & DE-NOVO IDIOMATIZATION) — Ecological Shift (Island B-Shift vs Island A at G24)")
    print("=" * 136)
    grp_order = ["univ_high", "demoted", "promoted", "univ_rare"]
    for g in present:
        rs = by_g[g]
        s_end = [r["split_trajectory"][-1] for r in rs]
        print(f"\n[{g}]  (Delta = Island B-Shift minus Island A at G24)")
        print(f"  {'Group':12s} | {'Len(A)':>11s} | {'Len(B-Sh)':>11s} | {'dLen(Sh-A)':>12s} | {'Reg(A)':>11s} | {'Reg(B-Sh)':>11s} | {'dReg(Sh-A)':>12s} | {'MI_shift':>11s}")
        for grp in grp_order:
            la = [x["island_a"]["group_len"][grp] for x in s_end]
            lb = [x["island_b_shift"]["group_len"][grp] for x in s_end]
            dl = [b - a for a, b in zip(la, lb)]
            ra = [x["island_a"]["group_reg"][grp] for x in s_end]
            rb = [x["island_b_shift"]["group_reg"][grp] for x in s_end]
            dr = [b - a for a, b in zip(ra, rb)]
            mi = [x["mi_shift"]["group_mi"][grp] for x in s_end]
            print(
                f"  {grp:12s} | {fmt_ms(la,2):>11s} | {fmt_ms(lb,2):>11s} | {fmt_ms(dl,2,True):>12s} | "
                f"{fmt_ms(ra,3):>11s} | {fmt_ms(rb,3):>11s} | {fmt_ms(dr,3,True):>12s} | {fmt_ms(mi,3):>11s}"
            )

    print("\n" + "=" * 136)
    print("H6d (CREOLE REGULARIZATION & ANCESTRAL REVERSION) — Founder G25 (post_learn / post_interact) & Mature G32 vs Control-A")
    print("=" * 136)
    for g in present:
        rs = by_g[g]
        pl = [r["creole_trajectory"][0] for r in rs]   # cgen=1 post_learn
        c1 = [r["creole_trajectory"][1] for r in rs]   # cgen=1 post_interact
        c8 = [r["creole_trajectory"][-1] for r in rs]  # cgen=8 post_interact
        print(f"\n[{g}]")
        for label, snaps in [("G25 Founder (post_learn)", pl), ("G25 Founder (post_inter)", c1), ("G32 Mature  (cgen=+8)   ", c8)]:
            print(
                f"  {label} | "
                f"Ctrl[ZS={fmt_ms([x['control_a']['zs_exact'] for x in snaps],3)}, r10={fmt_ms([x['control_a']['reg_top10'] for x in snaps],3)}, rAll={fmt_ms([x['control_a']['reg_all'] for x in snaps],3)}] | "
                f"CrSame[ZS={fmt_ms([x['creole_same']['zs_exact'] for x in snaps],3)}, r10={fmt_ms([x['creole_same']['reg_top10'] for x in snaps],3)}, rAll={fmt_ms([x['creole_same']['reg_all'] for x in snaps],3)}] | "
                f"CrShift[ZS={fmt_ms([x['creole_shift']['zs_exact'] for x in snaps],3)}, r10={fmt_ms([x['creole_shift']['reg_top10'] for x in snaps],3)}]"
            )
            print(
                f"    -> ProtoSim: Ctrl={fmt_ms([x['ctrl_vs_proto']['sim_all'] for x in snaps],3)} vs CrSame={fmt_ms([x['cs_vs_proto']['sim_all'] for x in snaps],3)} | "
                f"CrSame MI->ParentA={fmt_ms([x['cs_mi_parent_a']['mi_exact_unw'] for x in snaps],3)}, ParentB={fmt_ms([x['cs_mi_parent_b']['mi_exact_unw'] for x in snaps],3)}"
            )

    # Print Seed 42 Sample Cognates for lazy_zipf & lazimpa_zipf
    for g in ["lazy_zipf", "lazimpa_zipf"]:
        if g not in by_g:
            continue
        r42 = [r for r in by_g[g] if r["config"]["seed"] == 42]
        if not r42 or not r42[0].get("sample_lexicon"):
            continue
        print(f"\n--- SEED 42 LIVE COGNATE TABLE [{g}] ---")
        print(f"  {'Rank':>4s} {'Attrs':>9s} {'Role':>10s} | {'Proto G12':>10s} | {'Isl-A G24':>10s} | {'Isl-BS G24':>10s} | {'Isl-Sh G24':>10s} | {'CrPL G25':>10s} | {'CrSm G32':>10s}")
        for row in r42[0]["sample_lexicon"][:18]:
            a_str = f"({row['attrs'][0]},{row['attrs'][1]},{row['attrs'][2]})"
            print(
                f"  {row['rank_a']:4d} {a_str:>9s} {row['role']:>10s} | "
                f"{row['proto_g12']:>10s} | {row['island_a_g24']:>10s} | {row['island_bs_g24']:>10s} | "
                f"{row['island_sh_g24']:>10s} | {row['creole_same_g25_pl']:>10s} | {row['creole_same_g32']:>10s}"
            )
        print("  ... Promoted Rare -> High on Island B-Shift:")
        for row in r42[0]["sample_lexicon"][20:26]:
            a_str = f"({row['attrs'][0]},{row['attrs'][1]},{row['attrs'][2]})"
            print(
                f"  {row['rank_a']:4d} {a_str:>9s} {row['role']:>10s} | "
                f"{row['proto_g12']:>10s} | {row['island_a_g24']:>10s} | {row['island_bs_g24']:>10s} | "
                f"{row['island_sh_g24']:>10s} | {row['creole_same_g25_pl']:>10s} | {row['creole_same_g32']:>10s}"
            )

    # ==============================================================
    # FIGURE 7: GLOTTOCHRONOLOGY (H6a) & PAGEL'S LAW (H6b)
    # ==============================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=180)
    fig.patch.set_facecolor("#0b1020")
    fig.suptitle(
        "PROJECT BABEL (PHASE 3) — ALLOPATRIC GLOTTOCHRONOLOGY & PAGEL'S LAW OF LEXICAL CONSERVATION",
        color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.97,
    )

    # Panel A: Mutual Intelligibility Decay dGen = 0..12
    style_ax(ax1)
    dgens = np.arange(len(by_g[present[0]][0]["split_trajectory"]))
    for g in present:
        rs = by_g[g]
        c = GRAMMAR_COLORS[g]
        mk = GRAMMAR_MARKERS[g]
        same_mat = np.array([[t["mi_same"]["mi_exact_unw"] for t in r["split_trajectory"]] for r in rs])
        shift_mat = np.array([[t["mi_shift"]["mi_exact_unw"] for t in r["split_trajectory"]] for r in rs])
        m_s, sd_s = same_mat.mean(axis=0), same_mat.std(axis=0, ddof=1)
        m_sh, sd_sh = shift_mat.mean(axis=0), shift_mat.std(axis=0, ddof=1)

        ax1.plot(dgens, m_s, color=c, marker=mk, markersize=5.5, linewidth=2.3, label=f"{GRAMMAR_SHORT[g]} (Same World)")
        ax1.fill_between(dgens, np.clip(m_s - sd_s, 0, 1), np.clip(m_s + sd_s, 0, 1), color=c, alpha=0.14)
        ax1.plot(dgens, m_sh, color=c, linestyle="--", linewidth=1.7, alpha=0.82, label=f"{GRAMMAR_SHORT[g]} (Ecology Shift)")

    ax1.set_title("A. Glottochronology: Cross-Island Mutual Intelligibility (dGen 0→12)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Generations of Isolation After Split (Δg)", fontsize=10)
    ax1.set_ylabel("Symmetric Mutual Intelligibility (Exact Match)", fontsize=10)
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlim(0, dgens[-1])
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.2, ncol=2, loc="lower left")

    # Panel B: Pagel's Law — Cognate Similarity (1 - Lev) vs Frequency Tier at dGen=12
    style_ax(ax2)
    x = np.arange(5)
    for g in present:
        rs = by_g[g]
        c = GRAMMAR_COLORS[g]
        mk = GRAMMAR_MARKERS[g]
        s_end = [r["split_trajectory"][-1] for r in rs]
        # Similarity between sister islands (1 - Lev) & similarity to Proto-Babel
        sim_ab = np.array([[1.0 - x["div_same"]["band_lev"][i] for i in range(5)] for x in s_end])
        sim_pr = np.array([[1.0 - 0.5*(x["drift_a_proto"]["band_lev"][i] + x["drift_bs_proto"]["band_lev"][i]) for i in range(5)] for x in s_end])

        m_ab, sd_ab = sim_ab.mean(axis=0), sim_ab.std(axis=0, ddof=1)
        m_pr, sd_pr = sim_pr.mean(axis=0), sim_pr.std(axis=0, ddof=1)
        ax2.errorbar(x, m_pr, yerr=sd_pr, color=c, marker=mk, markersize=7, linewidth=2.3, capsize=3.5, label=f"{GRAMMAR_SHORT[g]} (Retention vs Proto)")
        ax2.plot(x, m_ab, color=c, linestyle=":", linewidth=1.6, alpha=0.8, label=f"{GRAMMAR_SHORT[g]} (Sister A↔B Sim)")

    ax2.set_title("B. Pagel's Law: Lexical Retention Across Frequency Tiers (G24)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Top 1–10\n(Swadesh Core)", "11–50\n(Frequent)", "51–200\n(Mid-High)", "201–500\n(Mid-Rare)", "501–1000\n(Rare Tail)"])
    ax2.set_ylabel("Lexical Conservation (1 − Norm. Levenshtein)", fontsize=10)
    ax2.set_ylim(0.0, 1.05)
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.0, ncol=2, loc="lower left")

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    out7 = os.path.join(FIG_DIR, "fig7_glottochronology_and_pagel.png")
    plt.savefig(out7, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nSaved {out7}")

    # ==============================================================
    # FIGURE 8: LIEBERMAN REGULARIZATION & DE-NOVO IDIOMATIZATION (H6c)
    # ==============================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=180)
    fig.patch.set_facecolor("#0b1020")
    fig.suptitle(
        "PROJECT BABEL (PHASE 3) — ECOLOGICAL SHIFT: LIEBERMAN REGULARIZATION & DE-NOVO IDIOMATIZATION",
        color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.97,
    )

    grp_labels = [
        "Universal High\n(Stays Frequent)",
        "Demoted\n(High → Rare)",
        "Promoted\n(Rare → High)",
        "Universal Rare\n(Stays Rare)",
    ]
    gx = np.arange(len(grp_order))
    width = 0.25

    style_ax(ax1)
    style_ax(ax2)
    ax1.axhline(0.0, color="#94a3b8", linewidth=1.1, alpha=0.8)
    ax2.axhline(0.0, color="#94a3b8", linewidth=1.1, alpha=0.8)

    for gi, g in enumerate(present):
        rs = by_g[g]
        s_end = [r["split_trajectory"][-1] for r in rs]
        c = GRAMMAR_COLORS[g]
        offset = (gi - (len(present) - 1) / 2.0) * width

        dlen_m, dlen_sd = [], []
        dreg_m, dreg_sd = [], []
        for grp in grp_order:
            dl = [x["island_b_shift"]["group_len"][grp] - x["island_a"]["group_len"][grp] for x in s_end]
            dr = [x["island_b_shift"]["group_reg"][grp] - x["island_a"]["group_reg"][grp] for x in s_end]
            m1, s1 = mean_sd(dl)
            m2, s2 = mean_sd(dr)
            dlen_m.append(m1); dlen_sd.append(s1)
            dreg_m.append(m2); dreg_sd.append(s2)

        ax1.bar(gx + offset, dlen_m, width=width * 0.92, yerr=dlen_sd, color=c, alpha=0.9, capsize=3.5,
                error_kw={"ecolor": "#f8fafc", "elinewidth": 1.1}, label=GRAMMAR_LABELS[g])
        ax2.bar(gx + offset, dreg_m, width=width * 0.92, yerr=dreg_sd, color=c, alpha=0.9, capsize=3.5,
                error_kw={"ecolor": "#f8fafc", "elinewidth": 1.1}, label=GRAMMAR_LABELS[g])

    ax1.set_title("A. Zipf Reshaping: Word Length Shift ΔLen (Island B-Shift − Island A)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.set_xticks(gx); ax1.set_xticklabels(grp_labels)
    ax1.set_ylabel("Mean Raw Length Change (Symbols)", fontsize=10)
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.3, loc="upper right")

    ax2.set_title("B. Morphological Shift ΔReg(i): Demoted Regularize, Promoted Idiomatize", fontsize=10.8, fontweight="bold", pad=10)
    ax2.set_xticks(gx); ax2.set_xticklabels(grp_labels)
    ax2.set_ylabel("Regularity Change ΔReg (Island B-Shift − Island A)", fontsize=10)
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.3, loc="upper right")

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    out8 = os.path.join(FIG_DIR, "fig8_lieberman_ecological_shift.png")
    plt.savefig(out8, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out8}")

    # ==============================================================
    # FIGURE 9: CREOLE REUNION BRIDGE & LIVE COGNATE EVOLUTION PLATE
    # ==============================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.0), dpi=180, gridspec_kw={"width_ratios": [1.0, 1.25]})
    fig.patch.set_facecolor("#0b1020")
    fig.suptitle(
        "PROJECT BABEL (PHASE 3) — REUNION BRIDGE, CREOLE NULL (PAGEL LOCK), & LIVE COGNATE EVOLUTION",
        color="#f8fafc", fontsize=13.2, fontweight="bold", y=0.97,
    )

    # Panel A: Bilingual Bridge — Sister A<->B MI (G24) vs Founder Creole<->Parents MI (G25)
    style_ax(ax1)
    gx3 = np.arange(len(present))
    w3 = 0.24
    sis_m, sis_sd = [], []
    pa_m, pa_sd = [], []
    pb_m, pb_sd = [], []
    for g in present:
        rs = by_g[g]
        m1, s1 = mean_sd([r["split_trajectory"][-1]["mi_same"]["mi_exact_unw"] for r in rs])
        m2, s2 = mean_sd([r["creole_trajectory"][1]["cs_mi_parent_a"]["mi_exact_unw"] for r in rs])
        m3, s3 = mean_sd([r["creole_trajectory"][1]["cs_mi_parent_b"]["mi_exact_unw"] for r in rs])
        sis_m.append(m1); sis_sd.append(s1)
        pa_m.append(m2); pa_sd.append(s2)
        pb_m.append(m3); pb_sd.append(s3)

    ax1.bar(gx3 - w3, sis_m, width=w3 * 0.9, yerr=sis_sd, color="#64748b", alpha=0.92, capsize=3.5,
            error_kw={"ecolor": "#f8fafc", "elinewidth": 1.1}, label="Diverged Sisters A↔B (G24)")
    ax1.bar(gx3, pa_m, width=w3 * 0.9, yerr=pa_sd, color="#38bdf8", alpha=0.92, capsize=3.5,
            error_kw={"ecolor": "#f8fafc", "elinewidth": 1.1}, label="Founder Creole ↔ Parent A (G25)")
    ax1.bar(gx3 + w3, pb_m, width=w3 * 0.9, yerr=pb_sd, color="#34d399", alpha=0.92, capsize=3.5,
            error_kw={"ecolor": "#f8fafc", "elinewidth": 1.1}, label="Founder Creole ↔ Parent B (G25)")

    for i in range(len(present)):
        gain = 0.5 * (pa_m[i] + pb_m[i]) - sis_m[i]
        top_y = max(pa_m[i] + pa_sd[i], pb_m[i] + pb_sd[i]) + 0.03
        ax1.text(gx3[i] + 0.05, min(top_y, 0.98), f"+{gain*100:.0f} pp\nbridge",
                 color="#34d399", fontsize=8.8, fontweight="bold", ha="center", va="bottom")

    ax1.set_title("A. Reunion Creates a Symmetric Bilingual Bridge (+18 to +24 pp)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_xticks(gx3)
    ax1.set_xticklabels(["NIL × Vanilla\n(λ=0)", "NIL × Lazy\n(λ=0.08)", "NIL × LazImpa\n(λ=0.02)"])
    ax1.set_ylabel("Unweighted Mutual Intelligibility (Exact Match)", fontsize=10)
    ax1.set_ylim(0.0, 1.08)
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.2, loc="lower left")

    # Note box explaining why H6d idiom wipeout was tiny (Pagel lock!)
    ax1.text(
        0.50, 0.25,
        "Honest H6d Verdict: Creole ΔReg(Top-10) ≈ +0.01 (n.s.)\n"
        "Why? Pagel's Law kept 57–67% of Top-10 idioms identical\n"
        "across sister islands — no core conflict to regularize!",
        transform=ax1.transAxes, fontsize=8.0, color="#fde68a", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0f172a", edgecolor="#d97706", alpha=0.92),
    )

    # Panel B: Live Cognate Evolution Plate (Seed 42: LazImpa & Lazy highlights)
    ax2.set_facecolor("#11172a")
    for spine in ax2.spines.values():
        spine.set_color("#2a3556")
    ax2.set_xticks([]); ax2.set_yticks([])
    ax2.set_title("B. Live Cognate Forensics (Seed 42): Pagel Lock, Lieberman Shift & Idiomatization",
                  fontsize=10.5, fontweight="bold", color="#f8fafc", pad=10)

    r42_lz = [r for r in by_g["lazy_zipf"] if r["config"]["seed"] == 42][0]["sample_lexicon"]
    r42_li = [r for r in by_g["lazimpa_zipf"] if r["config"]["seed"] == 42][0]["sample_lexicon"]
    by_rank_lz = {row["rank_a"]: row for row in r42_lz}
    by_rank_li = {row["rank_a"]: row for row in r42_li}

    table_rows = [
        ("PAGEL LOCK (Universal Swadesh Core — Frozen Across All Islands)", None, None, "#34d399"),
        ("LazImpa #0", by_rank_li[0], "0→0", "#34d399"),
        ("LazImpa #4", by_rank_li[4], "4→4", "#34d399"),
        ("LazImpa #8", by_rank_li[8], "8→8", "#34d399"),
        ("Lazy    #16", by_rank_lz[16], "16→16", "#34d399"),
        ("LIEBERMAN REGULARIZATION (Demoted Idioms: High → Rare = 'holp → helped')", None, None, "#38bdf8"),
        ("Lazy    #7", by_rank_lz[7], "7→Rare", "#38bdf8"),
        ("LazImpa #3", by_rank_li[3], "3→Rare", "#38bdf8"),
        ("LazImpa #17", by_rank_li[17], "17→Rare", "#38bdf8"),
        ("Lazy    #3", by_rank_lz[3], "3→Rare", "#38bdf8"),
        ("DE-NOVO IDIOMATIZATION (Promoted Rare → High = Erosion into Short Stems)", None, None, "#fb923c"),
        ("LazImpa #500", by_rank_li[500], "500→Top", "#fb923c"),
        ("Lazy    #580", by_rank_lz[580], "580→Top", "#fb923c"),
        ("LazImpa #601", by_rank_li[601], "601→Top", "#fb923c"),
    ]

    cols_x = [0.02, 0.22, 0.36, 0.50, 0.65, 0.82]
    headers = ["Lineage / Rank", "Proto G12", "Isl-A G24", "Isl-BS G24", "Isl-Shift G24", "Creole G32"]
    y = 0.94
    for cx, h in zip(cols_x, headers):
        ax2.text(cx, y, h, transform=ax2.transAxes, color="#94a3b8", fontsize=8.4, fontweight="bold", family="monospace")
    ax2.plot([0.01, 0.99], [0.915, 0.915], transform=ax2.transAxes, color="#334155", linewidth=0.9)

    y = 0.865
    for label, row, shift_tag, col in table_rows:
        if row is None:
            ax2.text(0.02, y, label, transform=ax2.transAxes, color=col, fontsize=8.0, fontweight="bold")
            y -= 0.056
        else:
            vals = [label, row["proto_g12"], row["island_a_g24"], row["island_bs_g24"], row["island_sh_g24"], row["creole_same_g32"]]
            for j, (cx, val) in enumerate(zip(cols_x, vals)):
                txt_col = col if j == 4 else ("#f8fafc" if j == 1 else "#cbd5e1")
                fw = "bold" if j in (0, 4) else "normal"
                ax2.text(cx, y, val, transform=ax2.transAxes, color=txt_col, fontsize=8.6, fontweight=fw, family="monospace")
            y -= 0.060

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    out9 = os.path.join(FIG_DIR, "fig9_creole_regularization.png")
    plt.savefig(out9, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out9}")


if __name__ == "__main__":
    main()
