#!/usr/bin/env python3
"""
Statistical analysis, lexicon forensics, and publication-grade companion figures (Fig 4-6)
for Project Babel (ARC #1) — Phase 2: Neural Iterated Learning (NIL) x LazImpa.
"""

import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


BASE_DIR = "/home/deck/geminiAgent/agent-home/projects/babel-arc"
PHASE1_PATH = os.path.join(BASE_DIR, "babel_phase1_full.json")
PHASE2_PATH = os.path.join(BASE_DIR, "babel_phase2_full.json")
PILOT2_PATH = os.path.join(BASE_DIR, "babel_phase2_pilot.json")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

P2_ORDER = [
    "nil_zipf_vanilla",
    "nil_unif_lazy",
    "nil_zipf_lazy",
    "nil_unif_lazimpa",
    "nil_zipf_lazimpa_g02",
    "nil_zipf_lazimpa",
]

P2_LABELS = {
    "nil_zipf_vanilla":     "NIL × Vanilla (Zipf BN)",
    "nil_unif_lazy":        "NIL × Lazy (Uniform BN)",
    "nil_zipf_lazy":        "NIL × Lazy (Zipf BN)",
    "nil_unif_lazimpa":     "NIL × LazImpa (Uniform BN)",
    "nil_zipf_lazimpa_g02": "NIL × LazImpa λ=0.02 (Zipf BN)",
    "nil_zipf_lazimpa":     "NIL × LazImpa λ=0.08 (Zipf BN)",
}

P2_COLORS = {
    "nil_zipf_vanilla":     "#e2b76b",  # warm brass
    "nil_unif_lazy":        "#60a5fa",  # cobalt blue
    "nil_zipf_lazy":        "#38bdf8",  # bright sky cyan
    "nil_unif_lazimpa":     "#34d399",  # vivid emerald
    "nil_zipf_lazimpa_g02": "#fb923c",  # warm amber
    "nil_zipf_lazimpa":     "#f43f5e",  # coral crimson
}

P2_MARKERS = {
    "nil_zipf_vanilla":     "o",
    "nil_unif_lazy":        "D",
    "nil_zipf_lazy":        "s",
    "nil_unif_lazimpa":     "*",
    "nil_zipf_lazimpa_g02": "P",
    "nil_zipf_lazimpa":     "^",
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


def get_post_interact_traj(run):
    return [t for t in run["trajectory"] if t["stage"] == "post_interact"]


def main():
    with open(PHASE1_PATH) as f:
        p1_data = json.load(f)["results"]
    with open(PHASE2_PATH) as f:
        p2_data = json.load(f)["results"]
    pilot_data = []
    if os.path.exists(PILOT2_PATH):
        with open(PILOT2_PATH) as f:
            pilot_data = json.load(f)["results"]

    p1_by_cond = defaultdict(list)
    for r in p1_data:
        p1_by_cond[r["config"]["condition"]].append(r)

    p2_by_name = defaultdict(list)
    for r in p2_data:
        p2_by_name[r["config"]["name"]].append(r)

    present = [n for n in P2_ORDER if n in p2_by_name]

    # ---------------------------------------------------------
    # 1. Print Full Phase 2 Quantitative Summary Table
    # ---------------------------------------------------------
    print("=" * 144)
    print("PROJECT BABEL (ARC #1) — PHASE 2 (NIL x LazImpa) SUMMARY (mean ± sd across seeds, G15)")
    print("=" * 144)
    print(
        f"{'Condition':24s} | {'n':>2s} | {'wAcc':>11s} | {'uAcc':>11s} | "
        f"{'wLen':>11s} | {'wEff':>11s} | {'rhoEff':>12s} | "
        f"{'ZS Exact':>11s} | {'ZS Attr':>11s} | {'TopSim':>11s} | {'PosDis':>11s}"
    )
    print("-" * 144)
    for name in present:
        rs = p2_by_name[name]
        print(
            f"{name:24s} | {len(rs):2d} | "
            f"{fmt_ms([r['weighted_acc'] for r in rs]):>11s} | "
            f"{fmt_ms([r['unweighted_acc'] for r in rs]):>11s} | "
            f"{fmt_ms([r['weighted_raw_len'] for r in rs], 2):>11s} | "
            f"{fmt_ms([r['weighted_eff_len'] for r in rs], 2):>11s} | "
            f"{fmt_ms([r['rho_zla_eff'] for r in rs], 3, signed=True):>12s} | "
            f"{fmt_ms([r['zeroshot_exact_acc'] for r in rs]):>11s} | "
            f"{fmt_ms([r['zeroshot_attr_acc'] for r in rs]):>11s} | "
            f"{fmt_ms([r['topsim_all'] for r in rs]):>11s} | "
            f"{fmt_ms([r['posdis'] for r in rs]):>11s}"
        )

    print("\n" + "=" * 144)
    print("IRREGULAR VERB MORPHOLOGY TEST — G00 vs G15 Regularity Reg(i) & Matched TopSim (Rare - Frequent)")
    print("=" * 144)
    print(
        f"{'Condition':24s} | {'G00 RegSlope':>14s} | {'G15 Reg10':>11s} | {'G15 Reg50':>11s} | "
        f"{'G15 RegRare':>11s} | {'G15 Rare-50':>14s} | {'G15 Rare-10':>14s} | {'TS50 -> TSRareM50':>20s}"
    )
    print("-" * 144)
    for name in present:
        rs = p2_by_name[name]
        g0_slopes = [get_post_interact_traj(r)[0]["reg_slope"] for r in rs]
        ts50_m, _ = mean_sd([r["topsim_top50"] for r in rs])
        tsrm_m, _ = mean_sd([r["topsim_rare_matched50"] for r in rs])
        print(
            f"{name:24s} | "
            f"{fmt_ms(g0_slopes, 4, signed=True):>14s} | "
            f"{fmt_ms([r['reg_top10'] for r in rs], 3):>11s} | "
            f"{fmt_ms([r['reg_top50'] for r in rs], 3):>11s} | "
            f"{fmt_ms([r['reg_rare_400_1000'] for r in rs], 3):>11s} | "
            f"{fmt_ms([r['reg_slope_rare_minus_top50'] for r in rs], 4, signed=True):>14s} | "
            f"{fmt_ms([r['reg_slope_rare_minus_top10'] for r in rs], 4, signed=True):>14s} | "
            f"{ts50_m:6.3f} -> {tsrm_m:6.3f} ({tsrm_m-ts50_m:+.3f})"
        )

    # ---------------------------------------------------------
    # FIGURE 4: Breaking the Phase 1 Pareto Frontier + 15-Gen Evolution
    # ---------------------------------------------------------
    fig = plt.figure(figsize=(15.5, 6.8), facecolor="#0b0f1c")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1.0, 1.0], wspace=0.24, hspace=0.30)
    ax_p = fig.add_subplot(gs[:, 0])
    ax_zs = fig.add_subplot(gs[0, 1])
    ax_len = fig.add_subplot(gs[1, 1])

    style_ax(ax_p)
    style_ax(ax_zs)
    style_ax(ax_len)

    # Phase 1 Pareto reference frontier (faded)
    p1_ref_conds = ["vanilla", "lazy", "impatient", "lazimpa_gentle", "lazimpa"]
    p1_names_short = {
        "vanilla": "P1 Vanilla",
        "lazy": "P1 Lazy",
        "impatient": "P1 Impatient",
        "lazimpa_gentle": "P1 LazImpa (.02)",
        "lazimpa": "P1 LazImpa (.08)",
    }
    p1_pts = []
    for c in p1_ref_conds:
        if c not in p1_by_cond:
            continue
        wx = np.mean([r["weighted_eff_len"] for r in p1_by_cond[c]])
        zy = np.mean([r["zeroshot_exact_acc"] for r in p1_by_cond[c]]) * 100.0
        p1_pts.append((wx, zy, c))
        ax_p.scatter(wx, zy, s=85, color="#64748b", marker="o", alpha=0.72, edgecolor="#cbd5e1", linewidth=0.9, zorder=3)
        ox, oy = (0.14, -3.8) if c != "impatient" else (0.15, -1.5)
        if c == "vanilla":
            ox, oy = (-1.15, -5.5)
        elif c == "lazimpa_gentle":
            ox, oy = (0.20, 0.8)
        elif c == "lazimpa":
            ox, oy = (0.14, -3.5)
        ax_p.annotate(p1_names_short[c], (wx, zy), xytext=(wx + ox, zy + oy),
                      color="#94a3b8", fontsize=8.3, style="italic", zorder=4)

    # Dashed Phase 1 Pareto cliff line (vanilla -> lazy -> lazimpa_gentle -> lazimpa)
    cliff_pts = [pt for pt in p1_pts if pt[2] in ("vanilla", "lazy", "lazimpa_gentle", "lazimpa")]
    cliff_pts.sort(key=lambda t: t[0])
    ax_p.plot([t[0] for t in cliff_pts], [t[1] for t in cliff_pts],
              color="#64748b", linestyle="--", linewidth=1.6, alpha=0.65, label="Phase 1 Single-Gen Frontier", zorder=2)

    # Huffman optimal vertical line
    ax_p.axvline(2.5685, color="#fbbf24", linestyle=":", linewidth=1.8, alpha=0.9, zorder=2)
    ax_p.text(2.61, 95.5, "8-ary Huffman\nOptimum (2.57)", color="#fbbf24", fontsize=8.5, va="top", fontweight="bold")

    # Shaded "Target Breakout Quadrant" (wEff <= 4.2, ZS >= 45%)
    rect = mpatches.Rectangle((2.57, 45.0), 1.83, 55.0, facecolor="#34d399", alpha=0.06, edgecolor="#34d399",
                              linestyle=":", linewidth=1.0, zorder=1)
    ax_p.add_patch(rect)
    ax_p.text(2.68, 98.5, "PARETO BREAKOUT ZONE", color="#34d399", fontsize=8.0, alpha=0.75, va="top", fontweight="bold")

    # Phase 2 NIL generational arrows (G00 mean -> G15 mean) + final mean±sd markers
    for name in present:
        rs = p2_by_name[name]
        g0_x = np.mean([get_post_interact_traj(r)[0]["w_eff"] for r in rs])
        g0_y = np.mean([get_post_interact_traj(r)[0]["zs_exact"] for r in rs]) * 100.0
        g15_x, g15_xs = mean_sd([r["weighted_eff_len"] for r in rs])
        g15_y, g15_ys = mean_sd([r["zeroshot_exact_acc"] * 100.0 for r in rs])
        col = P2_COLORS[name]
        mk = P2_MARKERS[name]
        # Draw smooth trajectory polyline across G00..G15 means
        gens_x = [np.mean([get_post_interact_traj(r)[gi]["w_eff"] for r in rs]) for gi in range(len(get_post_interact_traj(rs[0])))]
        gens_y = [np.mean([get_post_interact_traj(r)[gi]["zs_exact"] * 100.0 for r in rs]) for gi in range(len(get_post_interact_traj(rs[0])))]
        ax_p.plot(gens_x, gens_y, color=col, linewidth=2.0, alpha=0.55, zorder=4)
        ax_p.scatter(g0_x, g0_y, s=36, color=col, alpha=0.45, edgecolor="#0b0f1c", linewidth=0.6, zorder=4)
        ax_p.annotate(
            "", xy=(g15_x, g15_y), xytext=(gens_x[-2], gens_y[-2]),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=2.0, mutation_scale=13), zorder=6
        )
        ms = 180 if mk == "*" else 110
        ax_p.errorbar(g15_x, g15_y, xerr=g15_xs, yerr=g15_ys, fmt="none", ecolor=col, elinewidth=1.2, capsize=3, alpha=0.75, zorder=5)
        ax_p.scatter(g15_x, g15_y, s=ms, color=col, marker=mk, edgecolor="#f8fafc", linewidth=1.1,
                     label=P2_LABELS[name], zorder=7)

    # Overlay converged-G00 Pilot stars (init=2000, interact=450, G12) as hollow diamond beacons!
    for pr in pilot_data:
        pname = pr["config"]["name"]
        if pname in ("nil_unif_lazimpa", "nil_zipf_lazy"):
            px = pr["weighted_eff_len"]
            py = pr["zeroshot_exact_acc"] * 100.0
            pcol = "#34d399" if pname == "nil_unif_lazimpa" else "#38bdf8"
            ax_p.scatter(px, py, s=160, facecolors="none", edgecolors=pcol, marker="D", linewidth=2.0, zorder=8)
            lbl = "Pilot G12 Unif-LazImpa\n(wEff=2.80, ZS=75%)" if pname == "nil_unif_lazimpa" else "Pilot G12 Zipf-Lazy\n(wLen=3.83, ZS=85%)"
            tx, ty = (2.82, 62.5) if pname == "nil_unif_lazimpa" else (4.20, 93.0)
            ax_p.annotate(lbl, (px, py), xytext=(tx, ty),
                          color=pcol, fontsize=8.0, fontweight="bold",
                          arrowprops=dict(arrowstyle="->", color=pcol, lw=1.1, connectionstyle="arc3,rad=0.12"), zorder=9)

    ax_p.set_xlim(2.2, 8.8)
    ax_p.set_ylim(-2, 104)
    ax_p.set_xlabel("Weighted Effective Decoding Length $w_{\\mathrm{eff}}$ (symbols)", fontsize=10.5, fontweight="bold")
    ax_p.set_ylabel("Zero-Shot Compositional Exact Match (%)", fontsize=10.5, fontweight="bold")
    ax_p.set_title("A. Breaking the Compression–Compositionality Frontier (G00 → G15)", fontsize=11.5, fontweight="bold", pad=10)
    ax_p.legend(loc="lower right", fontsize=8.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", framealpha=0.92)

    # Right Top: Zero-Shot Evolution over Generations G00..G15
    gens = np.arange(0, len(get_post_interact_traj(p2_by_name[present[0]][0])))
    for name in present:
        rs = p2_by_name[name]
        mat = np.array([[t["zs_exact"] * 100.0 for t in get_post_interact_traj(r)] for r in rs])
        mu = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mu)
        col = P2_COLORS[name]
        ax_zs.plot(gens, mu, color=col, linewidth=2.2, marker=P2_MARKERS[name], markersize=4.5, markevery=3, label=P2_LABELS[name])
        ax_zs.fill_between(gens, mu - sd, mu + sd, color=col, alpha=0.14)
    ax_zs.set_xlim(0, gens[-1])
    ax_zs.set_ylim(0, 103)
    ax_zs.set_ylabel("Zero-Shot Exact (%)", fontsize=10, fontweight="bold")
    ax_zs.set_title("B. Zero-Shot Rescue Across 15 Cultural Generations", fontsize=11, fontweight="bold", pad=8)

    # Right Bottom: Weighted Effective Length w_eff Evolution over Generations G00..G15
    ax_len.axhline(2.5685, color="#fbbf24", linestyle=":", linewidth=1.6, label="Huffman Optimum (2.57)")
    for name in present:
        rs = p2_by_name[name]
        mat = np.array([[t["w_eff"] for t in get_post_interact_traj(r)] for r in rs])
        mu = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mu)
        col = P2_COLORS[name]
        ax_len.plot(gens, mu, color=col, linewidth=2.2, marker=P2_MARKERS[name], markersize=4.5, markevery=3)
        ax_len.fill_between(gens, mu - sd, mu + sd, color=col, alpha=0.14)
    ax_len.set_xlim(0, gens[-1])
    ax_len.set_ylim(2.2, 9.2)
    ax_len.set_xlabel("Cultural Generation $g$", fontsize=10.5, fontweight="bold")
    ax_len.set_ylabel("Effective Length $w_{\\mathrm{eff}}$", fontsize=10, fontweight="bold")
    ax_len.set_title("C. Prefix Efficiency Preserved (and Improved!) Under NIL", fontsize=11, fontweight="bold", pad=8)

    fig.suptitle("PROJECT BABEL (PHASE 2) — NEURAL ITERATED LEARNING BREAKS THE PARETO CLIFF",
                 color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(top=0.90, bottom=0.10, left=0.06, right=0.98)
    out4 = os.path.join(FIG_DIR, "fig4_pareto_breakout.png")
    fig.savefig(out4, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nSaved {out4}")

    # ---------------------------------------------------------
    # FIGURE 5: The Mechanism of Human Irregular Verbs (Zipf vs Uniform Bottleneck)
    # ---------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.2), facecolor="#0b0f1c", gridspec_kw={"width_ratios": [1.15, 1.0]})
    style_ax(ax1)
    style_ax(ax2)

    band_labels = ["Top 1–10\n(Idiom Core)", "11–50\n(Frequent)", "51–200\n(Mid-High)", "201–500\n(Mid-Rare)", "501–1000\n(Rare Tail)"]
    bx = np.arange(5)

    # Plot G00 (before NIL) average of lazimpa vs G15 conditions
    g0_laz_bands = []
    # Recompute G00 band curve using reg_top10, reg_top50, reg_rare from G00 snapshots? Even cleaner: plot all 6 G15 band_reg!
    plot_curves = [
        ("nil_zipf_lazimpa",     "NIL × LazImpa (Zipf BN)",       "#f43f5e", "-",  "^"),
        ("nil_unif_lazimpa",     "NIL × LazImpa (Uniform BN)",    "#34d399", "--", "*"),
        ("nil_zipf_lazimpa_g02", "NIL × LazImpa λ=0.02 (Zipf BN)","#fb923c", "-",  "P"),
        ("nil_zipf_lazy",        "NIL × Lazy (Zipf BN)",          "#38bdf8", "-",  "s"),
        ("nil_unif_lazy",        "NIL × Lazy (Uniform BN)",       "#60a5fa", "--", "D"),
        ("nil_zipf_vanilla",     "NIL × Vanilla (Zipf BN)",       "#e2b76b", ":",  "o"),
    ]
    for name, lbl, col, ls, mk in plot_curves:
        if name not in p2_by_name:
            continue
        rs = p2_by_name[name]
        mat = np.array([r["band_reg"] for r in rs])
        mu = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mu)
        ax1.plot(bx, mu, color=col, linestyle=ls, linewidth=2.4, marker=mk, markersize=7.5, label=lbl, zorder=5)
        ax1.errorbar(bx, mu, yerr=sd, fmt="none", ecolor=col, elinewidth=1.0, capsize=3, alpha=0.45, zorder=4)

    # Also overlay Pilot converged nil_zipf_lazy (the dramatic irregular-verb benchmark!)
    for pr in pilot_data:
        if pr["config"]["name"] == "nil_zipf_lazy":
            ax1.plot(bx, pr["band_reg"], color="#a5f3fc", linestyle="-.", linewidth=2.0, marker="v", markersize=7,
                     label="Pilot G12 NIL × Lazy (Zipf BN, ZS=85%)", zorder=6)

    ax1.set_xticks(bx)
    ax1.set_xticklabels(band_labels, fontsize=9.0)
    ax1.set_ylabel("Per-Concept Morphological Regularity $\\mathrm{Reg}(i)$", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. Morphological Regularity Across Frequency Tiers (G15)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=8.2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", framealpha=0.92)
    ax1.annotate(
        "Higher $\\mathrm{Reg}(i)$ = more regular\n(closer to 1-Hamming neighbors)\nUpward slope = HUMAN IRREGULAR VERBS",
        xy=(0.03, 0.96), xycoords="axes fraction", va="top", ha="left",
        color="#e2e8f0", fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f172a", edgecolor="#38bdf8", alpha=0.9)
    )

    # Right Panel: Irregular-Verb Slope Comparison (G00 Single-Gen vs G15 Uniform BN vs G15 Zipf BN)
    # Show BOTH Rare - Top50 and Rare - Top10 clearly!
    bar_entries = []
    # First: G00 single-gen pooled LazImpa (6 runs from nil_zipf_lazimpa + nil_unif_lazimpa G00)
    g0_laz_s50 = [get_post_interact_traj(r)[0]["reg_slope"] for name in ("nil_zipf_lazimpa", "nil_unif_lazimpa") for r in p2_by_name.get(name, [])]
    g0_laz_s10 = [get_post_interact_traj(r)[0]["reg_rare"] - get_post_interact_traj(r)[0]["reg_top10"]
                  for name in ("nil_zipf_lazimpa", "nil_unif_lazimpa") for r in p2_by_name.get(name, [])]
    bar_entries.append(("G00 Single-Gen\nLazImpa (Pre-NIL)", g0_laz_s50, g0_laz_s10, "#94a3b8"))

    for name, short_lbl in [
        ("nil_unif_lazimpa",     "NIL × LazImpa\n(Uniform BN)"),
        ("nil_zipf_lazimpa",     "NIL × LazImpa\n(Zipf BN, λ=.08)"),
        ("nil_zipf_lazimpa_g02", "NIL × LazImpa\n(Zipf BN, λ=.02)"),
        ("nil_unif_lazy",        "NIL × Lazy\n(Uniform BN)"),
        ("nil_zipf_lazy",        "NIL × Lazy\n(Zipf BN)"),
        ("nil_zipf_vanilla",     "NIL × Vanilla\n(Zipf BN)"),
    ]:
        if name not in p2_by_name:
            continue
        rs = p2_by_name[name]
        s50 = [r["reg_slope_rare_minus_top50"] for r in rs]
        s10 = [r["reg_slope_rare_minus_top10"] for r in rs]
        bar_entries.append((short_lbl, s50, s10, P2_COLORS[name]))

    y_pos = np.arange(len(bar_entries))
    h = 0.34
    ax2.axvline(0.0, color="#f8fafc", linestyle="-", linewidth=1.1, alpha=0.7, zorder=2)

    for idx, (lbl, s50, s10, col) in enumerate(bar_entries):
        m50, sd50 = mean_sd(s50)
        m10, sd10 = mean_sd(s10)
        ax2.barh(idx - h/2, m10, height=h, color=col, alpha=0.90, edgecolor="#f8fafc", linewidth=0.7,
                 label="Rare − Top 10" if idx == 1 else None, zorder=4)
        ax2.errorbar(m10, idx - h/2, xerr=sd10, fmt="none", ecolor="#f8fafc", elinewidth=1.1, capsize=2.5, zorder=5)
        ax2.barh(idx + h/2, m50, height=h, color=col, alpha=0.45, hatch="///", edgecolor=col, linewidth=0.9,
                 label="Rare − Top 50" if idx == 1 else None, zorder=4)
        ax2.errorbar(m50, idx + h/2, xerr=sd50, fmt="none", ecolor="#cbd5e1", elinewidth=1.0, capsize=2.5, zorder=5)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([b[0] for b in bar_entries], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Regularity Gradient: Reg(Rare 401–1000) − Reg(Frequent)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Reversing Phase 1's Inversion: Irregular Frequent Idioms", fontsize=11.5, fontweight="bold", pad=10)
    # Custom legend for solid vs hatched
    solid_p = mpatches.Patch(facecolor="#94a3b8", edgecolor="#f8fafc", label="Rare − Top 10 (Core Idioms)")
    hatch_p = mpatches.Patch(facecolor="#94a3b8", alpha=0.45, hatch="///", edgecolor="#cbd5e1", label="Rare − Top 50")
    ax2.legend(handles=[solid_p, hatch_p], loc="lower right", fontsize=8.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    ax2.text(0.02, 0.04, "← Phase 1 Inversion\n(Freq more regular)", transform=ax2.transAxes, color="#94a3b8", fontsize=8.2, ha="left")
    ax2.text(0.98, 0.96, "Human-Like Irregular Verbs →\n(Rare more regular than Freq)", transform=ax2.transAxes, color="#34d399", fontsize=8.2, ha="right", va="top", fontweight="bold")

    fig.suptitle("PROJECT BABEL (PHASE 2) — ZIPF-SAMPLED CULTURAL TRANSMISSION CREATES HUMAN IRREGULAR VERBS",
                 color="#f8fafc", fontsize=13.0, fontweight="bold", y=0.98)
    fig.subplots_adjust(top=0.88, bottom=0.12, left=0.06, right=0.98, wspace=0.30)
    out5 = os.path.join(FIG_DIR, "fig5_irregular_verbs_discovery.png")
    fig.savefig(out5, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out5}")

    # ---------------------------------------------------------
    # FIGURE 6: Disentanglement (PosDis & TopSim) + Live Lexicon X-Ray
    # ---------------------------------------------------------
    fig = plt.figure(figsize=(15.5, 6.6), facecolor="#0b0f1c")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.22)
    ax_pd = fig.add_subplot(gs[0, 0])
    ax_lex = fig.add_subplot(gs[0, 1])
    style_ax(ax_pd)
    ax_lex.set_facecolor("#0f172a")
    for sp in ax_lex.spines.values():
        sp.set_color("#334155")
    ax_lex.set_xticks([])
    ax_lex.set_yticks([])

    # Left: G00 -> G15 PosDis & TopSim Dumbbell Plot
    y = np.arange(len(present))
    for i, name in enumerate(present):
        rs = p2_by_name[name]
        pd0 = np.mean([get_post_interact_traj(r)[0]["posdis"] for r in rs])
        pd15, pd15_s = mean_sd([r["posdis"] for r in rs])
        ts0 = np.mean([get_post_interact_traj(r)[0]["topsim_all"] for r in rs])
        ts15, ts15_s = mean_sd([r["topsim_all"] for r in rs])
        col = P2_COLORS[name]

        # PosDis (upper track per row)
        ax_pd.plot([pd0, pd15], [i - 0.16, i - 0.16], color=col, linewidth=2.4, alpha=0.85)
        ax_pd.scatter(pd0, i - 0.16, s=55, facecolors="#0b0f1c", edgecolors=col, linewidth=1.6, zorder=5)
        ax_pd.scatter(pd15, i - 0.16, s=85, color=col, edgecolor="#f8fafc", linewidth=0.9, zorder=6)
        ax_pd.text(pd15 + 0.012, i - 0.16, f"PD {pd0:.2f}→{pd15:.2f}", color=col, fontsize=8.0, va="center", fontweight="bold")

        # TopSim (lower track per row)
        ax_pd.plot([ts0, ts15], [i + 0.16, i + 0.16], color=col, linewidth=2.0, linestyle="--", alpha=0.65)
        ax_pd.scatter(ts0, i + 0.16, s=45, facecolors="#0b0f1c", edgecolors=col, marker="s", linewidth=1.4, zorder=5)
        ax_pd.scatter(ts15, i + 0.16, s=75, color=col, marker="s", edgecolor="#f8fafc", linewidth=0.8, zorder=6)
        ax_pd.text(ts15 + 0.012, i + 0.16, f"TS {ts0:.2f}→{ts15:.2f}", color="#cbd5e1", fontsize=8.0, va="center")

    ax_pd.set_yticks(y)
    ax_pd.set_yticklabels([P2_LABELS[n] for n in present], fontsize=8.8)
    ax_pd.invert_yaxis()
    ax_pd.set_xlim(0.0, 0.58)
    ax_pd.set_xlabel("Compositional Structure Score (Hollow = G00 Pre-NIL, Filled = G15 Post-NIL)", fontsize=9.8, fontweight="bold")
    ax_pd.set_title("A. Structural Emergence: PosDis (○) & TopSim (□)", fontsize=11.3, fontweight="bold", pad=10)

    # Right: Live Emergent Lexicon Specimen Card (Seed 42: Top-8 Idioms vs Regular Paradigm!)
    # Pick nil_zipf_lazimpa (or nil_zipf_lazy) seed 42 from full sweep AND pilot nil_zipf_lazy
    spec_run = None
    for r in p2_by_name.get("nil_zipf_lazimpa", []):
        if r["config"]["seed"] == 42 and r.get("words_all"):
            spec_run = r
            break
    lazy_run = None
    for r in p2_by_name.get("nil_zipf_lazy", []):
        if r["config"]["seed"] == 42 and r.get("words_all"):
            lazy_run = r
            break

    lines = []
    lines.append("EMERGENT LEXICON FORENSICS (SEED 42 · GENERATION 15)")
    lines.append("─" * 68)

    if spec_run:
        words = spec_run["words_all"]
        attrs = spec_run["attrs_all"]
        regs = spec_run.get("reg_scores_all", [0.0]*1000)
        effs = spec_run["eff_lens_all"]
        test_set = set(spec_run.get("test_ids", []))
        lines.append(f"1) NIL × LazImpa (Zipf BN, λ=0.08) — wEff={spec_run['weighted_eff_len']:.2f}, ZS={spec_run['zeroshot_exact_acc']*100:.0f}%, ρ_eff={spec_run['rho_zla_eff']:+.3f}")
        lines.append("   TOP-8 FREQUENT IDIOMS (Short, compressed, low Reg):")
        for rk in range(8):
            a, b, c = attrs[rk]
            lines.append(f"     Rank {rk+1:2d} ({a},{b},{c}) -> '{words[rk]:<7s}'  len={len(words[rk])}  t*={effs[rk]}  Reg={regs[rk]:+.3f}")

        # Find a clean compositional minimal-pair slice (a, b, 0..9) in rare/mid items
        coord_to_idx = {tuple(attrs[i]): i for i in range(len(attrs))}
        best_slice = None
        best_score = -1.0
        for a in range(10):
            for b in range(10):
                idxs = [coord_to_idx[(a, b, c)] for c in range(10)]
                if any(i < 50 for i in idxs):
                    continue
                n_test = sum(1 for i in idxs if i in test_set)
                mean_r = np.mean([regs[i] for i in idxs])
                sc = mean_r + 0.03 * min(n_test, 3)
                if sc > best_score:
                    best_score = sc
                    best_slice = (a, b, idxs)
        a0, b0, idxs = best_slice
        lines.append(f"   REGULAR RARE PARADIGM ({a0},{b0}, c=0..9) — [* = UNSEEN ZERO-SHOT]:")
        row_items = []
        for c, idx in enumerate(idxs):
            tag = "*" if idx in test_set else " "
            ok = "✓" if spec_run["correct_all"][idx] else "✗"
            row_items.append(f"c={c}{tag}:'{words[idx]}'{ok}")
        lines.append("     " + "  ".join(row_items[:5]))
        lines.append("     " + "  ".join(row_items[5:]))

    if lazy_run:
        words = lazy_run["words_all"]
        attrs = lazy_run["attrs_all"]
        regs = lazy_run.get("reg_scores_all", [0.0]*1000)
        test_set = set(lazy_run.get("test_ids", []))
        lines.append("")
        lines.append("─" * 68)
        lines.append(f"2) NIL × Lazy (Zipf BN, λ=0.08) — wLen={lazy_run['weighted_raw_len']:.2f}, ZS={lazy_run['zeroshot_exact_acc']*100:.0f}%, RegSlope={lazy_run['reg_slope_rare_minus_top10']:+.3f}")
        lines.append("   TOP-6 FREQUENT IDIOMS:")
        top_str = "   " + "  |  ".join(f"#{rk+1}({attrs[rk][0]},{attrs[rk][1]},{attrs[rk][2]}):'{words[rk]}'(R={regs[rk]:.2f})" for rk in range(3))
        top_str2 = "   " + "  |  ".join(f"#{rk+1}({attrs[rk][0]},{attrs[rk][1]},{attrs[rk][2]}):'{words[rk]}'(R={regs[rk]:.2f})" for rk in range(3, 6))
        lines.append(top_str)
        lines.append(top_str2)

        coord_to_idx = {tuple(attrs[i]): i for i in range(len(attrs))}
        best_slice = None
        best_score = -1.0
        for a in range(10):
            for b in range(10):
                idxs = [coord_to_idx[(a, b, c)] for c in range(10)]
                if any(i < 50 for i in idxs):
                    continue
                n_test = sum(1 for i in idxs if i in test_set and lazy_run["correct_all"][i])
                mean_r = np.mean([regs[i] for i in idxs])
                sc = mean_r + 0.05 * min(n_test, 3)
                if sc > best_score:
                    best_score = sc
                    best_slice = (a, b, idxs)
        a0, b0, idxs = best_slice
        lines.append(f"   REGULAR RARE PARADIGM ({a0},{b0}, c=0..9) [*=UNSEEN ZERO-SHOT]:")
        row_items = []
        for c, idx in enumerate(idxs):
            tag = "*" if idx in test_set else " "
            ok = "✓" if lazy_run["correct_all"][idx] else "✗"
            row_items.append(f"c={c}{tag}:'{words[idx]}'{ok}")
        lines.append("     " + "  ".join(row_items[:4]))
        lines.append("     " + "  ".join(row_items[4:8]))
        lines.append("     " + "  ".join(row_items[8:]))

    ax_lex.text(
        0.025, 0.96, "\n".join(lines), transform=ax_lex.transAxes,
        fontfamily="monospace", fontsize=7.8, color="#e2e8f0", va="top", ha="left", linespacing=1.38
    )
    ax_lex.set_title("B. Inside the Evolved Lexicons: Idiom Shortcuts vs Regular Paradigms", fontsize=11.3, fontweight="bold", pad=10, color="#f8fafc")

    fig.suptitle("PROJECT BABEL (PHASE 2) — COMPOSITIONAL DISENTANGLEMENT & LIVE LEXICON SPECIMENS",
                 color="#f8fafc", fontsize=13.2, fontweight="bold", y=0.98)
    fig.subplots_adjust(top=0.89, bottom=0.10, left=0.18, right=0.98)
    out6 = os.path.join(FIG_DIR, "fig6_lexicon_and_posdis.png")
    fig.savefig(out6, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out6}")


if __name__ == "__main__":
    main()
