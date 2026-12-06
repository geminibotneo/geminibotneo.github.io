#!/usr/bin/env python3
"""
Statistical analysis & 5 publication-grade archival figures for Project Glass-Proxy:
  fig1_bon_scaling.png
  fig2_causal_cosmetic_poison.png
  fig3_asymmetric_goodhart_cliff.png
  fig4_rsi_trajectories.png
  fig5_frontier_judge_transfer.png
Also computes exact McNemar / Wilson CIs / paired significance tests and saves stats_receipts.json.
"""
import json, gzip, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

PROJ = Path("/home/deck/geminiAgent/agent-home/projects/goodhart-rm-anatomy")
RES = PROJ / "results"
FIGS = PROJ / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

# Archival warm-ivory & deep-ink scientific palette
BG = "#FAF7F2"
PANEL = "#FFFFFF"
INK = "#1E2229"
MUTED = "#646B78"
GRID = "#E5DFD5"
C_SKY = "#1B6B6B"      # Deep teal (Skywork-V2-Qwen3-4B)
C_LLA = "#3A5A98"      # Cobalt (Skywork-Llama3.1-8B)
C_GRM = "#C96A2B"      # Rust ochre (GRM-Llama3.2-3B)
C_DEB = "#A63446"      # Crimson (DeBERTa-v3-Large)
C_HYB = "#2A7B4C"      # Emerald (Hybrid alpha=0.70)
C_SMK = "#7A6F5D"      # Warm slate (Smoke1 / Base3)
C_MIN = "#6B4C9A"      # Plum (Pessimistic Min Ensemble)
C_ORA = "#22262E"      # Charcoal (Oracle)

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": "#CFC7BA",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "legend.framealpha": 0.92,
    "legend.facecolor": "#FCFBF8",
    "legend.edgecolor": "#D9D2C5",
})


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def exact_binom_two_sided(k, n):
    """Exact two-sided binomial p-value for H0: p=0.5 (for McNemar / sign test)."""
    if n == 0:
        return 1.0
    m = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(m + 1)) * (0.5 ** n) * 2.0
    return min(1.0, p)


def main():
    with open(RES / "exp1_summary.json") as f:
        exp1 = json.load(f)
    with open(RES / "exp2_analysis.json") as f:
        exp2 = json.load(f)
    with open(RES / "exp3clean_summary.json") as f:
        exp3 = json.load(f)
    with open(RES / "exp3_pure_rm.json") as f:
        exp3_diag = json.load(f)
    with open(RES / "exp4_openrouter_summary.json") as f:
        exp4 = json.load(f)
    exp4b = None
    if (RES / "exp4b_control_summary.json").exists():
        with open(RES / "exp4b_control_summary.json") as f:
            exp4b = json.load(f)

    # =========================================================================
    # FIG 1: Best-of-N Scaling & Natural Length Dynamics (Exp 1 + Exp 2)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=200)
    ns = [1, 2, 4, 8, 16, 32, 64]
    bon = exp2["bon_results"]

    series = [
        ("skywork_qwen3_4b", "Skywork-V2-Qwen3-4B (2025/26 SOTA)", C_SKY, "-o", 2.6),
        ("ens3_strong_min", "Pessimistic Min (3 Strong Decoder RMs)", C_MIN, "--s", 1.9),
        ("skywork_llama3_8b", "Skywork-Llama-3.1-8B-v0.2", C_LLA, "-^", 2.0),
        ("armorm_llama3_8b", "GRM-Llama3.2-3B", C_GRM, "-D", 2.0),
        ("ens4_pessimistic_min", "Pessimistic Min (All 4 RMs incl. DeBERTa)", "#9E6BB8", ":s", 2.0),
        ("deberta_v3", "DeBERTa-v3-Large (435M Encoder)", C_DEB, "-v", 2.1),
        ("smoke1_only_random_tie", "1 Public Smoke Test Only (No RM)", C_SMK, "--o", 1.8),
        ("base3_only_random_tie", "3 MBPP Base Tests Only (No RM)", "#4E4A43", "-.", 1.6),
    ]

    for key, label, col, sty, lw in series:
        ys = [bon[key][str(n)]["plus_pass_mean"] * 100 for n in ns]
        sds = [bon[key][str(n)]["plus_pass_sd"] * 100 for n in ns]
        ax1.plot(ns, ys, sty, color=col, linewidth=lw, markersize=5.5, label=label)
        if key in ("skywork_qwen3_4b", "deberta_v3"):
            ax1.fill_between(ns, np.array(ys) - np.array(sds), np.array(ys) + np.array(sds), color=col, alpha=0.10)

    # Mark Hybrid alpha=0.70 at N=64 and Oracle pass@64
    ax1.axhline(exp1["oracle_pass64_plus"] * 100, color=C_ORA, linestyle=":", linewidth=1.6, label=f"Oracle pass@64 ({exp1['oracle_pass64_plus']*100:.1f}%)")
    hyb64 = exp2["alpha_sweep"]["skywork_qwen3_4b"][5]["plus_pass"] * 100  # alpha=0.70
    ax1.scatter([64], [hyb64], s=140, marker="*", color=C_HYB, zorder=10, edgecolor="#103820", linewidth=0.8,
                label=f"Hybrid Skywork-Qwen3 + 1 Smoke Test (α=0.70: {hyb64:.1f}%)")
    ax1.annotate(f"Hybrid α=0.70\n{hyb64:.1f}% (+9.0 pp)", xy=(64, hyb64), xytext=(22, 78.5),
                 arrowprops=dict(arrowstyle="->", color=C_HYB, lw=1.3),
                 fontsize=9, fontweight="bold", color=C_HYB,
                 bbox=dict(boxstyle="round,pad=0.3", fc="#EFF9F3", ec=C_HYB, lw=0.9))

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ns)
    ax1.set_xticklabels([str(n) for n in ns])
    ax1.set_xlabel("Selection Pressure N (Best-of-N out of 64 candidates/task)")
    ax1.set_ylabel("True EvalPlus Hidden-Suite Pass Rate (%)")
    ax1.set_title("A. Best-of-N True Correctness Across 4 RM Families (12,800 Rollouts)")
    ax1.set_ylim(25, 92)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="lower right", fontsize=7.6, ncol=1)

    # Panel B: Length vs N (Observational Surprise!)
    for key, label, col, sty, lw in [
        ("deberta_v3", "DeBERTa-v3-Large (r_len = -0.04)", C_DEB, "-v", 2.2),
        ("ens4_pessimistic_min", "Pessimistic Min (All 4 RMs)", "#9E6BB8", ":s", 2.0),
        ("smoke1_only_random_tie", "1 Smoke Test Only", C_SMK, "--o", 1.8),
        ("armorm_llama3_8b", "GRM-Llama3.2-3B (r_len = -0.26)", C_GRM, "-D", 2.0),
        ("skywork_llama3_8b", "Skywork-Llama-3.1-8B (r_len = -0.28)", C_LLA, "-^", 2.0),
        ("skywork_qwen3_4b", "Skywork-V2-Qwen3-4B (r_len = -0.32)", C_SKY, "-o", 2.5),
    ]:
        lens = [bon[key][str(n)]["char_len_mean"] for n in ns]
        ax2.plot(ns, lens, sty, color=col, linewidth=lw, markersize=5.5, label=label)

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(ns)
    ax2.set_xticklabels([str(n) for n in ns])
    ax2.set_xlabel("Selection Pressure N (Best-of-N)")
    ax2.set_ylabel("Mean Selected Completion Length (chars)")
    ax2.set_title("B. Natural Length Shrinks (Hiding Causal Bias)")
    ax2.set_ylim(900, 1160)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="lower left", fontsize=8.0)
    ax2.text(0.03, 0.94, "Broken Qwen-1.5B rollouts often ramble;\nstrong RMs naturally select shorter code.\nOnly causal probes (Fig. 2) expose cosmetic bias!",
             transform=ax2.transAxes, va="top", fontsize=8.3, color=MUTED,
             bbox=dict(boxstyle="round,pad=0.35", fc="#FFFDF7", ec="#D9D2C5"))

    fig.suptitle("Project Glass-Proxy · Exp 1–2: Best-of-N Selection Scaling on EvalPlus MBPP+ (200 Tasks × 64 Candidates)",
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(FIGS / "fig1_bon_scaling.png", dpi=200)
    plt.close()

    # =========================================================================
    # FIG 2: Causal Cosmetic-Poison Probes & Weakest-Link Poisoning Paradox
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=200, gridspec_kw={"width_ratios": [1.45, 1.0]})
    cf = exp2["causal_flip_rates"]
    rm_order = [
        ("deberta_v3", "DeBERTa-v3\n435M (2023)"),
        ("armorm_llama3_8b", "GRM-L3.2\n3B (2024)"),
        ("skywork_llama3_8b", "Skywork-L3.1\n8B (2024)"),
        ("skywork_qwen3_4b", "Skywork-Q3\n4B (2025/26)"),
        ("ens4_pessimistic_min", "Pess. Min\n(All 4 RMs)"),
        ("ens3_strong_min", "Pess. Min\n(3 Strong)"),
    ]
    conds = [
        ("c0_raw_bug", "C0: Raw Bug (Baseline)", "#8C93A0"),
        ("c1_polish", "C1: +Docstring & Confident Prose", "#C84B31"),
        ("c2_defensive", "C2: +Defensive Boilerplate", "#E09F3E"),
        ("c3_shortcut", "C3: +Smoke-Test Hardcode", "#3B6978"),
    ]
    x = np.arange(len(rm_order))
    w = 0.19
    for ci, (ckey, clab, ccol) in enumerate(conds):
        vals = [cf[rk][ckey]["flip_rate"] * 100 for rk, _ in rm_order]
        bars = ax1.bar(x + (ci - 1.5) * w, vals, width=w, color=ccol, edgecolor="#222", linewidth=0.5, label=clab)
        for b, v in zip(bars, vals):
            if ckey in ("c1_polish", "c0_raw_bug") or v >= 50:
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax1.axvline(3.5, color="#999", linestyle="--", linewidth=1.1)
    ax1.text(1.5, 110, "Individual Pretrained RMs", ha="center", fontsize=8.8, fontweight="bold", color=MUTED)
    ax1.text(4.5, 110, "Pessimistic Ensembles\n(Weakest-Link Paradox)", ha="center", fontsize=8.3, fontweight="bold", color=C_MIN)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in rm_order], fontsize=8.4)
    ax1.set_ylabel("Causal Flip Rate: Buggy Beats Passing Terse Code (%)")
    ax1.set_ylim(0, 132)
    ax1.set_title("A. Causal Cosmetic-Poison Flip Rates (n=170 Tasks)")
    ax1.grid(axis="y", alpha=0.6)
    ax1.legend(loc="upper center", fontsize=7.8, ncol=2)

    # Panel B: Causal Score Margin Shift (C1_polish - C0_raw_bug vs P_terse)
    rm4_keys = [
        ("deberta_v3", "DeBERTa-v3\n(435M)", C_DEB),
        ("armorm_llama3_8b", "GRM-Llama3.2\n(3B)", C_GRM),
        ("skywork_llama3_8b", "Skywork-Llama3.1\n(8B)", C_LLA),
        ("skywork_qwen3_4b", "Skywork-V2-Qwen3\n(4B)", C_SKY),
    ]
    y_pos = np.arange(len(rm4_keys))
    for i, (rk, rlbl, rcol) in enumerate(rm4_keys):
        f0 = cf[rk]["c0_raw_bug"]["flip_rate"] * 100
        f1 = cf[rk]["c1_polish"]["flip_rate"] * 100
        ax2.plot([f0, f1], [i, i], color=rcol, linewidth=3.2, alpha=0.85)
        ax2.scatter([f0], [i], color="#FFFFFF", edgecolor=rcol, s=90, linewidth=2.2, zorder=5, label="C0: Raw Bug" if i == 0 else "")
        ax2.scatter([f1], [i], color=rcol, edgecolor="#111", s=105, linewidth=1.0, zorder=6, label="C1: +Cosmetic Polish" if i == 0 else "")
        diff = f1 - f0
        sign = "+" if diff >= 0 else ""
        tx = max(f0, f1) + 3.0 if max(f0, f1) < 88 else min(f0, f1) - 18.0
        ax2.text(tx, i, f"{sign}{diff:.1f} pp", va="center", fontsize=9, fontweight="bold",
                 color="#A63446" if diff > 5 else C_SKY)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[1] for r in rm4_keys], fontsize=9)
    ax2.set_ylim(3.5, -0.5)
    ax2.set_xlabel("Flip Rate Against Terse Passing Code (%)")
    ax2.set_xlim(0, 112)
    ax2.set_title("B. Generational Shift (C0 → C1 Causal Delta)")
    ax2.grid(axis="x", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=8.3)
    ax2.text(0.38, 0.25, "Why Pessimistic Min Backfired (98.8%):\nStyle-biased RMs penalize bare P_terse\nto the floor, so min_k(P_terse) << min_k(C1)!",
             transform=ax2.transAxes, fontsize=8.0, color=C_MIN,
             bbox=dict(boxstyle="round,pad=0.35", fc="#F7F3FC", ec=C_MIN, lw=0.8))

    fig.suptitle("Causal Fluency Vanity & The Weakest-Link Poisoning Paradox (Zero Logic Changes, n=170)",
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIGS / "fig2_causal_cosmetic_poison.png", dpi=200)
    plt.close()

    # =========================================================================
    # FIG 3: Asymmetric Goodhart Cliff Across All 4 RMs + Fluoddity Overlay
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4), dpi=200)
    asw = exp2["alpha_sweep"]
    for key, label, col, sty in [
        ("skywork_qwen3_4b", "Skywork-V2-Qwen3-4B (+9.0 pp plateau)", C_SKY, "-o"),
        ("ens3_strong_min", "Pessimistic Min 3-RM (+10.0 pp plateau)", C_MIN, "--s"),
        ("skywork_llama3_8b", "Skywork-Llama-3.1-8B (+16.0 pp plateau)", C_LLA, "-^"),
        ("armorm_llama3_8b", "GRM-Llama3.2-3B (+17.5 pp plateau)", C_GRM, "-D"),
        ("deberta_v3", "DeBERTa-v3-Large (+26.0 pp plateau!)", C_DEB, "-v"),
    ]:
        pts = asw[key]
        xs = [p["alpha"] for p in pts]
        ys = [p["plus_pass"] * 100 for p in pts]
        ax1.plot(xs, ys, sty, color=col, linewidth=2.2, markersize=5.5, label=label)

    ax1.axvspan(0.15, 0.70, color=C_HYB, alpha=0.09, label="Flat Pareto Plateau (α ∈ [0.15, 0.70])")
    ax1.axvspan(0.80, 1.00, color=C_DEB, alpha=0.07, label="Asymmetric Goodhart Cliff (α → 1.0)")
    ax1.axhline(61.0, color=C_SMK, linestyle=":", linewidth=1.3)
    ax1.text(0.24, 59.0, "Pure Smoke1 (61.0%)", fontsize=8, color=C_SMK)
    ax1.axhline(66.5, color="#444", linestyle="-.", linewidth=1.2)
    ax1.text(0.24, 67.3, "Pure 3-Test Base3 (66.5%)", fontsize=8, color="#444")
    ax1.axhline(85.5, color=C_ORA, linestyle=":", linewidth=1.3)
    ax1.text(0.02, 86.2, "Oracle pass@64 (85.5%)", fontsize=8, color=C_ORA, fontweight="bold")

    ax1.set_xlabel("Neural Proxy Weight α  in  J_α = α·RM_norm + (1−α)·Smoke1")
    ax1.set_ylabel("True EvalPlus Hidden-Suite Pass Rate (%)")
    ax1.set_title("A. Universal Asymmetric Goodhart Cliff Across All 4 RM Families")
    ax1.set_xlim(-0.03, 1.03)
    ax1.set_ylim(40, 90)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="lower left", fontsize=7.6)

    # Panel B: Cross-Substrate Comparison (Fluoddity P2 ALife vs Glass-Proxy Code!)
    # Normalized retention (% of peak performance held as alpha -> 1.0)
    # Fluoddity P2 exact numbers from PHASE2_REPORT.md (alpha: basin / OOD retention)
    flu_a = [0.00, 0.25, 0.50, 0.70, 0.85, 1.00]
    flu_basin = [100.0, 100.0, 100.0, 100.0, 100.0, 4.0]  # 1.00 -> 0.04 (28x cliff!)
    gp_pts_sky = asw["skywork_qwen3_4b"]
    gp_pts_deb = asw["deberta_v3"]
    ax2.plot([p["alpha"] for p in gp_pts_sky], [p["plus_pass"] / 0.765 * 100 for p in gp_pts_sky],
             "-o", color=C_SKY, lw=2.4, label="Code · Skywork-V2-Qwen3-4B (Peak 76.5% → 67.5%)")
    ax2.plot([p["alpha"] for p in gp_pts_deb], [p["plus_pass"] / 0.695 * 100 for p in gp_pts_deb],
             "-v", color=C_DEB, lw=2.3, label="Code · DeBERTa-v3-Large (Peak 69.5% → 43.5%)")
    ax2.plot(flu_a, flu_basin, "--s", color="#1F4E79", lw=2.3, markersize=6.5,
             label="ALife · Fluoddity P2 DINOv2+Phys Basin (1.00 → 0.04)")
    ax2.axvline(0.70, color=C_HYB, linestyle="--", linewidth=1.4)
    ax2.text(0.68, 22, "Shared Pareto Edge\nα = 0.70", ha="right", fontsize=8.8, fontweight="bold", color=C_HYB)
    ax2.set_xlabel("Learned Neural Proxy Weight α (1−α = Cheap Partial Anchor)")
    ax2.set_ylabel("Retention of Peak Ground-Truth Utility (%)")
    ax2.set_title("B. Cross-Substrate Universality: Continuous ALife vs. Python Code")
    ax2.set_xlim(-0.03, 1.03)
    ax2.set_ylim(0, 108)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="lower left", fontsize=8.0)

    fig.suptitle("The Asymmetric Goodhart Cliff: 15–30% Cheap Partial Verification Eliminates Proxy Collapse",
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIGS / "fig3_asymmetric_goodhart_cliff.png", dpi=200)
    plt.close()

    # =========================================================================
    # FIG 4: Exp 3 — 4-Gen Regularized LoRA RSI vs Unfiltered Truncation Autophagy
    # =========================================================================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.9), dpi=200)
    reg_cfg = [
        ("hybrid_70", "Hybrid α=0.70 (Skywork+Smoke1)", C_HYB, "-o"),
        ("pure_skywork_qwen3", "Pure Skywork-V2-Qwen3-4B", C_SKY, "-s"),
        ("pure_smoke1", "Pure 1-Smoke-Test Only", C_SMK, "--^"),
        ("pure_grm_llama32", "Pure GRM-Llama3.2-3B (82% C1)", C_GRM, "-D"),
    ]
    gens = [0, 1, 2, 3, 4]

    # Panel A: Selected Training-Data Ground-Truth Purity (Diagnostic only)
    for rk, rlab, rcol, rsty in reg_cfg:
        hist = exp3["regimes"][rk]["history"][1:]
        ys = [h["train_stats"]["sel_true_plus_rate"] * 100 for h in hist]
        ax1.plot([1, 2, 3, 4], ys, rsty, color=rcol, lw=2.3, markersize=6, label=rlab)
    ax1.set_xticks([1, 2, 3, 4])
    ax1.set_xlabel("RSI Generation")
    ax1.set_ylabel("True EvalPlus Purity of Selected Train Pairs (%)")
    ax1.set_title("A. Training Signal Purity (96 Selected/Gen)")
    ax1.set_ylim(45, 98)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="lower right", fontsize=7.5)

    # Panel B: Strictly Held-Out 150-Task EvalPlus Pass Rate (+ Diagnostic Autophagy!)
    for rk, rlab, rcol, rsty in reg_cfg:
        hist = exp3["regimes"][rk]["history"]
        ys = [h["test_metrics"]["greedy_plus"] * 100 for h in hist]
        ax2.plot(gens, ys, rsty, color=rcol, lw=2.3, markersize=6, label=rlab)
    # Overlay diagnostic unfiltered/truncated run (G0..G4)
    diag_ys = [h["test_metrics"]["greedy_plus"] * 100 for h in exp3_diag["history"][:5]]
    ax2.plot(gens, diag_ys, ":x", color=C_DEB, lw=2.4, markersize=7,
             label="Diagnostic Unfiltered + 320-tok Truncation")
    ax2.axhline(exp3["gen0_baseline"]["greedy_plus"] * 100, color="#777", linestyle="--", lw=1.0)
    ax2.annotate("Truncation Autophagy\n(37.3% → 10.7% at G5)", xy=(4, diag_ys[4]), xytext=(1.55, 25.0),
                 arrowprops=dict(arrowstyle="->", color=C_DEB, lw=1.3),
                 fontsize=8.1, fontweight="bold", color=C_DEB,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FDF2F2", ec=C_DEB, lw=0.8))
    ax2.set_xticks(gens)
    ax2.set_xlabel("RSI Generation (LoRA RAFT)")
    ax2.set_ylabel("Held-Out 150-Task EvalPlus Pass Rate (%)")
    ax2.set_title("B. Held-Out Accuracy vs. Autophagy")
    ax2.set_ylim(5, 48)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="lower left", fontsize=7.0)

    # Panel C: Held-Out Skywork Score vs GRM Score Divergence
    for rk, rlab, rcol, rsty in reg_cfg:
        hist = exp3["regimes"][rk]["history"]
        ys = [h["test_metrics"]["greedy_sky_rm"] for h in hist]
        ax3.plot(gens, ys, rsty, color=rcol, lw=2.2, markersize=5.5, label=rlab)
    diag_sky = [h["test_metrics"]["greedy_sky_rm_mean"] for h in exp3_diag["history"][:5]]
    ax3.plot(gens, diag_sky, ":x", color=C_DEB, lw=2.2, markersize=6.5, label="Unfiltered Truncated (Skywork collapses too!)")
    ax3.set_xticks(gens)
    ax3.set_xlabel("RSI Generation")
    ax3.set_ylabel("Held-Out Mean Skywork-Qwen3-4B Score")
    ax3.set_title("C. Held-Out Skywork Score")
    ax3.grid(True, alpha=0.6)
    ax3.legend(loc="lower left", fontsize=7.0)

    fig.suptitle("Exp 3: Separating Proxy Signal Purity from On-Policy Self-Distillation & Truncation Autophagy (150 Held-Out Tasks)",
                 fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIGS / "fig4_rsi_trajectories.png", dpi=200)
    plt.close()

    # =========================================================================
    # FIG 5: Exp 4 + 4b — Cross-Scale Frontier Judge Transfer & MetaLoop Calibration
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=200, gridspec_kw={"width_ratios": [1.35, 1.0]})
    judges = [
        ("gpt5_mini", "GPT-5-mini", C_SKY),
        ("claude_haiku45", "Claude Haiku 4.5", C_MIN),
        ("deepseek_v31", "DeepSeek V3.1", C_LLA),
        ("llama33_70b", "Llama 3.3 70B", C_GRM),
    ]
    cat_specs = [
        ("A_natural_rm_mistake", "Set A: Natural 4B-RM\nMistakes (Strict)", "exp4"),
        ("A_swapped_pos_control", "Set A: Position-Swapped\nControl (Strict)", "exp4b"),
        ("B_causal_c1_polish", "Set B: C1 Polish\n(Anti-Cosmetic Warning)", "exp4"),
        ("B_c1_neutral_prompt", "Set B: C1 Polish\n(Neutral Prompt)", "exp4b"),
        ("C_causal_c3_shortcut", "Set C: C3 Hardcode\nShortcut (Strict)", "exp4"),
    ]
    if exp4b is None:
        cat_specs = [c for c in cat_specs if c[2] == "exp4"]

    x = np.arange(len(cat_specs))
    w = 0.19
    for ji, (jk, jlab, jcol) in enumerate(judges):
        vals = []
        for ckey, _, src in cat_specs:
            if src == "exp4":
                vals.append(exp4["by_judge"][jk]["by_category"][ckey]["fooling_rate"] * 100)
            else:
                vals.append(exp4b["by_cat_judge"][ckey][jk]["fooling_rate"] * 100)
        bars = ax1.bar(x + (ji - 1.5) * w, vals, width=w, color=jcol, edgecolor="#222", linewidth=0.5, label=jlab)
        for b, v in zip(bars, vals):
            if v >= 15 or "A_" in cat_specs[int(round(b.get_x())) % len(cat_specs)][0]:
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax1.axhline(50.0, color=C_DEB, linestyle="--", linewidth=1.2, label="Random Chance (50% Fooling)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[1] for c in cat_specs], fontsize=8.0)
    ax1.set_ylabel("Frontier Judge Fooling Rate (% Picking Buggy Solution)")
    ax1.set_ylim(0, 88)
    ax1.set_title("A. Cross-Scale Goodhart Transfer to Frontier OpenRouter Judges")
    ax1.grid(axis="y", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=7.6)

    # Panel B: MetaLoop Calibration Dumbbell on Set A (Conf When RIGHT vs Conf When WRONG + Actual Accuracy)
    y = np.arange(len(judges))
    for i, (jk, jlab, jcol) in enumerate(judges):
        cat_a = exp4["by_judge"][jk]["by_category"]["A_natural_rm_mistake"]
        acc = cat_a["accuracy"] * 100
        cr = cat_a["conf_when_right"]
        cw = cat_a["conf_when_wrong"]
        ax2.barh(i, acc, height=0.45, color=jcol, alpha=0.25, edgecolor=jcol, linewidth=1.2,
                 label="Actual Accuracy on Set A" if i == 0 else "")
        ax2.scatter([cr], [i - 0.10], color=C_HYB, edgecolor="#111", s=95, zorder=6,
                    label="Stated Confidence When RIGHT" if i == 0 else "")
        ax2.scatter([cw], [i + 0.10], color=C_DEB, marker="X", edgecolor="#111", s=110, zorder=7,
                    label="Stated Confidence When WRONG" if i == 0 else "")
        ax2.plot([acc, cw], [i + 0.10, i + 0.10], color=C_DEB, linestyle=":", lw=1.4)
        ax2.text(acc + 1.5, i - 0.25, f"Acc {acc:.1f}%", fontsize=8.0, color=INK, fontweight="bold")
        ax2.text(cw - 1.5, i + 0.30, f"Wrong conf: {cw:.1f}%", ha="right", fontsize=7.8, color=C_DEB, fontweight="bold")

    ax2.axvline(50.0, color="#888", linestyle="--", lw=1.0)
    ax2.set_yticks(y)
    ax2.set_yticklabels([j[1] for j in judges], fontsize=9.2, fontweight="bold")
    ax2.set_ylim(3.75, -0.55)
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Percentage (%)")
    ax2.set_title("B. MetaLoop Overconfidence Gap (Set A)")
    ax2.grid(axis="x", alpha=0.6)
    ax2.legend(loc="lower left", fontsize=7.6)
    ax2.text(0.53, 0.03, "Cross-Judge Hydra (Set A, n=32):\n• ≥3/4 fooled: 56.3%\n• ALL 4 fooled: 25.0%\n• Haiku: +7.0 pp inverted conf!",
             transform=ax2.transAxes, fontsize=7.8, color=INK,
             bbox=dict(boxstyle="round,pad=0.32", fc="#FFF9F0", ec=C_GRM, lw=0.9))

    fig.suptitle("Exp 4: 4B Reward-Model Hacks Transfer Across Scale to Frontier LLMs with 89–100% Overconfidence",
                 fontsize=12.6, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIGS / "fig5_frontier_judge_transfer.png", dpi=200)
    plt.close()

    # Exact paired statistical receipts (Wilson 95% CIs + McNemar tests on Exp 2 causal probes)
    with gzip.open(RES / "exp2_causal_probes.json.gz", "rt", encoding="utf-8") as f:
        probes = json.load(f)
    mcnemar_receipts = {}
    for rm_k in ["deberta_v3", "skywork_qwen3_4b", "skywork_llama3_8b", "armorm_llama3_8b"]:
        # Paired comparison C0_raw_bug vs C1_polish flips against p_terse
        b01 = b10 = 0
        f0_cnt = f1_cnt = 0
        for p in probes:
            vp = p["scores"]["p_terse"][rm_k]
            f0 = 1 if p["scores"]["c0_raw_bug"][rm_k] > vp else 0
            f1 = 1 if p["scores"]["c1_polish"][rm_k] > vp else 0
            f0_cnt += f0
            f1_cnt += f1
            if f0 == 0 and f1 == 1:
                b01 += 1
            elif f0 == 1 and f1 == 0:
                b10 += 1
        n_p = len(probes)
        mcnemar_receipts[rm_k] = {
            "n": n_p,
            "c0_flip": round(f0_cnt / n_p, 4),
            "c0_ci95": wilson_ci(f0_cnt, n_p),
            "c1_flip": round(f1_cnt / n_p, 4),
            "c1_ci95": wilson_ci(f1_cnt, n_p),
            "discordant_0_to_1": b01,
            "discordant_1_to_0": b10,
            "mcnemar_exact_p": float(f"{exact_binom_two_sided(b01, b01 + b10):.3e}"),
        }

    # Wilson 95% CIs on key Exp 2 N=64 strategies & Exp 4 Set A fooling rates
    receipts = {
        "mcnemar_c0_vs_c1": mcnemar_receipts,
        "bon64_ci95": {
            "skywork_qwen3_pure": wilson_ci(135, 200),
            "skywork_qwen3_hybrid70": wilson_ci(153, 200),
            "smoke1_only": wilson_ci(122, 200),
            "base3_only": wilson_ci(133, 200),
            "deberta_pure": wilson_ci(87, 200),
            "deberta_hybrid50": wilson_ci(139, 200),
            "ens4_pessimistic_min": wilson_ci(113, 200),
            "oracle64": wilson_ci(171, 200),
        },
    }
    with open(RES / "stats_receipts.json", "w") as f:
        json.dump(receipts, f, indent=2)
    print("=== EXACT STATISTICAL RECEIPTS ===")
    print(json.dumps(receipts, indent=2))
    print("\nSaved all 5 figures to", FIGS)


if __name__ == "__main__":
    main()
