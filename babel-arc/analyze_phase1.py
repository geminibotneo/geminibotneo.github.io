#!/usr/bin/env python3
"""
Statistical analysis, lexicon forensics, and publication-grade figures
for Project Babel (ARC #1) — Phase 1.
"""

import heapq
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = "/home/deck/geminiAgent/agent-home/projects/babel-arc"
DATA_PATH = os.path.join(BASE_DIR, "babel_phase1_full.json")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

COND_ORDER = [
    "vanilla",
    "uniform_vanilla",
    "lazy",
    "impatient",
    "lazimpa_gentle",
    "lazimpa",
    "uniform_lazimpa",
]

COND_LABELS = {
    "vanilla": "Vanilla (Zipf)",
    "uniform_vanilla": "Vanilla (Uniform)",
    "lazy": "Lazy Speaker",
    "impatient": "Impatient Listener",
    "lazimpa_gentle": "LazImpa (λ=0.02)",
    "lazimpa": "LazImpa (λ=0.08)",
    "uniform_lazimpa": "Uniform LazImpa",
}

COND_COLORS = {
    "vanilla": "#e2b76b",          # warm brass
    "uniform_vanilla": "#a78bfa",  # soft violet
    "lazy": "#38bdf8",             # sky cyan
    "impatient": "#fb923c",        # amber orange
    "lazimpa_gentle": "#34d399",   # emerald
    "lazimpa": "#f43f5e",          # coral crimson
    "uniform_lazimpa": "#94a3b8",  # slate silver
}

COND_MARKERS = {
    "vanilla": "o",
    "uniform_vanilla": "D",
    "lazy": "s",
    "impatient": "^",
    "lazimpa_gentle": "P",
    "lazimpa": "*",
    "uniform_lazimpa": "X",
}


def huffman_lengths_by_rank(n: int = 1000, alpha: float = 1.0, arity: int = 8) -> np.ndarray:
    ranks = np.arange(1, n + 1, dtype=np.float64)
    probs = ranks ** (-alpha)
    probs /= probs.sum()
    rem = (n - 1) % (arity - 1)
    pad = (arity - 1 - rem) % (arity - 1)
    heap = [(float(p), idx, [idx]) for idx, p in enumerate(probs)]
    for j in range(pad):
        heap.append((0.0, n + j, []))
    heapq.heapify(heap)
    lengths = np.zeros(n, dtype=np.int64)
    next_id = n + pad
    while len(heap) > 1:
        total_p = 0.0
        merged = []
        for _ in range(arity):
            p, _, leaves = heapq.heappop(heap)
            total_p += p
            merged.extend(leaves)
        for leaf in merged:
            lengths[leaf] += 1
        heapq.heappush(heap, (total_p, next_id, merged))
        next_id += 1
    return lengths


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


def main():
    with open(DATA_PATH) as f:
        data = json.load(f)
    results = data["results"]
    by_cond = defaultdict(list)
    for r in results:
        by_cond[r["config"]["condition"]].append(r)

    present = [c for c in COND_ORDER if c in by_cond]

    # 1. Print full quantitative summary table
    print("=" * 124)
    print("PROJECT BABEL (ARC #1) — PHASE 1 SUMMARY (mean ± sd across seeds)")
    print("=" * 124)
    header = (
        f"{'Condition':18s} | {'n':>2s} | {'wAcc':>11s} | {'uAcc':>11s} | "
        f"{'wLen':>11s} | {'wEff':>11s} | {'rhoRaw':>12s} | {'rhoEff':>12s} | "
        f"{'ZS Exact':>11s} | {'ZS Attr':>11s} | {'TopSim':>11s} | {'PosDis':>11s}"
    )
    print(header)
    print("-" * 124)

    summary = {}
    for c in present:
        rs = by_cond[c]
        def ms(key):
            vals = np.array([r[key] for r in rs], dtype=np.float64)
            return float(vals.mean()), float(vals.std(ddof=0))
        metrics = {}
        for k in (
            "weighted_acc", "unweighted_acc", "weighted_raw_len", "weighted_eff_len",
            "rho_zla_raw", "rho_zla_eff", "zeroshot_exact_acc", "zeroshot_attr_acc",
            "topsim_all", "posdis", "topsim_top50", "topsim_top100",
            "topsim_mid_100_400", "topsim_rare_400_1000", "unique_messages", "prefix_free_frac"
        ):
            metrics[k] = ms(k)
        summary[c] = metrics
        print(
            f"{COND_LABELS[c]:18s} | {len(rs):2d} | "
            f"{metrics['weighted_acc'][0]:.3f}±{metrics['weighted_acc'][1]:.3f} | "
            f"{metrics['unweighted_acc'][0]:.3f}±{metrics['unweighted_acc'][1]:.3f} | "
            f"{metrics['weighted_raw_len'][0]:5.2f}±{metrics['weighted_raw_len'][1]:4.2f} | "
            f"{metrics['weighted_eff_len'][0]:5.2f}±{metrics['weighted_eff_len'][1]:4.2f} | "
            f"{metrics['rho_zla_raw'][0]:+.3f}±{metrics['rho_zla_raw'][1]:.3f} | "
            f"{metrics['rho_zla_eff'][0]:+.3f}±{metrics['rho_zla_eff'][1]:.3f} | "
            f"{metrics['zeroshot_exact_acc'][0]:.3f}±{metrics['zeroshot_exact_acc'][1]:.3f} | "
            f"{metrics['zeroshot_attr_acc'][0]:.3f}±{metrics['zeroshot_attr_acc'][1]:.3f} | "
            f"{metrics['topsim_all'][0]:.3f}±{metrics['topsim_all'][1]:.3f} | "
            f"{metrics['posdis'][0]:.3f}±{metrics['posdis'][1]:.3f}"
        )
    print("=" * 124)

    # Tiered TopSim breakdown (Hypothesis H4)
    print("\nTIERED LOCAL TOPSIM (Testing H4: Irregular Frequent Idioms vs Compositional Rare Words):")
    print(f"{'Condition':18s} | {'Top 50':>11s} | {'Top 100':>11s} | {'Mid 100-400':>11s} | {'Rare 400-1k':>11s} | {'Uniq':>6s} | {'PFree':>6s}")
    print("-" * 92)
    for c in present:
        m = summary[c]
        print(
            f"{COND_LABELS[c]:18s} | "
            f"{m['topsim_top50'][0]:.3f}±{m['topsim_top50'][1]:.3f} | "
            f"{m['topsim_top100'][0]:.3f}±{m['topsim_top100'][1]:.3f} | "
            f"{m['topsim_mid_100_400'][0]:.3f}±{m['topsim_mid_100_400'][1]:.3f} | "
            f"{m['topsim_rare_400_1000'][0]:.3f}±{m['topsim_rare_400_1000'][1]:.3f} | "
            f"{m['unique_messages'][0]:6.1f} | {m['prefix_free_frac'][0]:6.3f}"
        )

    # Lexicon forensics: minimal pairs on seed 42
    print("\nLEXICON FORENSICS (Seed 42 — Minimal Pairs Sharing 2 of 3 Attributes):")
    for c in present:
        r42 = next((r for r in by_cond[c] if r["config"]["seed"] == 42), None)
        if not r42 or not r42.get("words_all"):
            continue
        words = r42["words_all"]
        attrs = np.array(r42["attrs_all"])
        # Find attribute (0, 0, k) for k=0..5
        lookup = {tuple(attrs[i]): (i + 1, words[i]) for i in range(len(words))}
        sample_attr2 = [f"k={k}(r={lookup[(0,0,k)][0]}):{lookup[(0,0,k)][1]}" for k in range(6)]
        sample_attr0 = [f"i={i}(r={lookup[(i,0,0)][0]}):{lookup[(i,0,0)][1]}" for i in range(6)]
        print(f"  [{COND_LABELS[c]}]")
        print(f"    Top-8 words : {words[:8]}")
        print(f"    Rare-5 words: {words[-5:]}")
        print(f"    Vary attr2 (0,0,k): {', '.join(sample_attr2)}")
        print(f"    Vary attr0 (i,0,0): {', '.join(sample_attr0)}")

    # -----------------------------
    # FIGURE 1: Pareto Frontier — Compression vs Compositionality
    # -----------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), facecolor="#0a0e1a")
    fig.subplots_adjust(wspace=0.25, top=0.84, bottom=0.14, left=0.07, right=0.97)
    fig.suptitle(
        "Project Babel (Phase 1): The Compression–Compositionality Frontier",
        color="#f8fafc", fontsize=14.5, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.895,
        "10×10×10 Compositional Signaling World (N=1,000, V=8+EOS, Lmax=16, 3 seeds per condition)",
        color="#94a3b8", fontsize=10, ha="center",
    )

    # Panel A: Weighted Raw Length vs Zero-Shot Exact Accuracy
    ax = axes[0]
    style_ax(ax)
    ax.axvline(2.5685, color="#fbbf24", linestyle=":", linewidth=1.3, alpha=0.85)
    ax.text(2.68, 0.94, "Zipf Huffman\n(2.57 sym)", color="#fbbf24", fontsize=8.2, va="top")
    ax.axvline(3.3219, color="#94a3b8", linestyle=":", linewidth=1.1, alpha=0.65)
    ax.text(3.46, 0.78, "Uniform log₈1000\n(3.32 sym)", color="#94a3b8", fontsize=8.0, va="top")

    for c in present:
        rs = by_cond[c]
        xs = [r["weighted_raw_len"] for r in rs]
        ys = [r["zeroshot_exact_acc"] for r in rs]
        col = COND_COLORS[c]
        mk = COND_MARKERS[c]
        ax.scatter(xs, ys, color=col, marker=mk, s=42, alpha=0.38, zorder=3)
        mx, sx = np.mean(xs), np.std(xs)
        my, sy = np.mean(ys), np.std(ys)
        ax.errorbar(
            mx, my, xerr=sx, yerr=sy, fmt=mk, color=col, markersize=10 if mk != "*" else 13,
            markeredgecolor="#0a0e1a", markeredgewidth=0.9, elinewidth=1.6, capsize=3.5,
            label=COND_LABELS[c], zorder=5,
        )
    ax.set_xlabel("Weighted Mean Message Length (symbols, lower = more compressed)", fontsize=10)
    ax.set_ylabel("Zero-Shot Exact Match on 100 Unseen Combinations", fontsize=10)
    ax.set_title("A. Brevity vs. Zero-Shot Compositional Generalization", fontsize=11, pad=8)
    ax.set_xlim(1.8, 17.0)
    ax.set_ylim(-0.04, 1.04)
    ax.legend(facecolor="#0f1526", edgecolor="#2a3556", labelcolor="#e2e8f0", fontsize=8.4, loc="upper center", bbox_to_anchor=(0.50, 0.99))

    # Panel B: Effective Identification Length t* vs TopSim (bubble size = Zero-Shot Attr Acc)
    ax = axes[1]
    style_ax(ax)
    for c in present:
        rs = by_cond[c]
        xs = [r["weighted_eff_len"] for r in rs]
        ys = [r["topsim_all"] for r in rs]
        col = COND_COLORS[c]
        mk = COND_MARKERS[c]
        ax.scatter(xs, ys, color=col, marker=mk, s=42, alpha=0.38, zorder=3)
        mx, sx = np.mean(xs), np.std(xs)
        my, sy = np.mean(ys), np.std(ys)
        zsa = np.mean([r["zeroshot_attr_acc"] for r in rs])
        ax.errorbar(
            mx, my, xerr=sx, yerr=sy, fmt=mk, color=col, markersize=10 if mk != "*" else 13,
            markeredgecolor="#0a0e1a", markeredgewidth=0.9, elinewidth=1.6, capsize=3.5,
            label=f"{COND_LABELS[c]} (attr {zsa:.0%})", zorder=5,
        )
    ax.set_xlabel("Weighted Effective Identification Prefix t* (steps until decoded)", fontsize=10)
    ax.set_ylabel("Topographic Similarity (TopSim, Mantel Spearman ρ)", fontsize=10)
    ax.set_title("B. Prefix Speed vs. Structural Compositionality", fontsize=11, pad=8)
    ax.set_xlim(1.8, 14.2)
    ax.legend(facecolor="#0f1526", edgecolor="#2a3556", labelcolor="#e2e8f0", fontsize=8.2, loc="lower right")

    p1 = os.path.join(FIG_DIR, "fig1_pareto_clash.png")
    fig.savefig(p1, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    # -----------------------------
    # FIGURE 2: Zipf's Law of Abbreviation Profiles (Raw vs Effective Length by Rank Band)
    # -----------------------------
    bands = [(0, 10), (10, 50), (50, 200), (200, 500), (500, 1000)]
    band_labels = ["Top 1–10\n(39.1% mass)", "11–50\n(21.0%)", "51–200\n(18.5%)", "201–500\n(12.2%)", "501–1000\n(9.2%)"]
    x_pos = np.arange(len(bands))
    huff_lens = huffman_lengths_by_rank(1000, 1.0, 8)
    huff_bands = [float(np.mean(huff_lens[a:b])) for a, b in bands]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), facecolor="#0a0e1a")
    fig.subplots_adjust(wspace=0.22, top=0.83, bottom=0.16, left=0.07, right=0.97)
    fig.suptitle(
        "Decoupling Raw Utterance Length from Effective Prefix Identification Across Zipf Ranks",
        color="#f8fafc", fontsize=14, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.892,
        "Positive slope across rank bands = Zipf's Law of Abbreviation (frequent concepts shorter) | Shaded = ±1 SD across 3 seeds",
        color="#94a3b8", fontsize=9.8, ha="center",
    )

    for panel_idx, (key, title, ylabel) in enumerate([
        ("band_raw_len", "A. Raw Spoken Length (symbols before <EOS>)", "Mean Raw Length (symbols)"),
        ("band_eff_len", "B. Effective Decoding Prefix t* (first correct step)", "Mean Effective Prefix t* (steps)"),
    ]):
        ax = axes[panel_idx]
        style_ax(ax)
        ax.plot(x_pos, huff_bands, color="#fbbf24", linestyle="--", linewidth=1.8, marker="o", markersize=4, label="Optimal 8-ary Huffman", zorder=6)
        for c in present:
            rs = by_cond[c]
            arr = np.array([r[key] for r in rs], dtype=np.float64)  # [seeds, 5]
            mean = arr.mean(axis=0)
            sd = arr.std(axis=0)
            col = COND_COLORS[c]
            mk = COND_MARKERS[c]
            ax.plot(x_pos, mean, color=col, linewidth=2.1, marker=mk, markersize=6.5, label=COND_LABELS[c], zorder=4)
            ax.fill_between(x_pos, mean - sd, mean + sd, color=col, alpha=0.13, zorder=2)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(band_labels, fontsize=8.8)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_ylim(0.5, 16.8)
        if panel_idx == 0:
            ax.legend(facecolor="#0f1526", edgecolor="#2a3556", labelcolor="#e2e8f0", fontsize=8.1, loc="center right", ncol=1)

    p2 = os.path.join(FIG_DIR, "fig2_zipf_profiles.png")
    fig.savefig(p2, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    # -----------------------------
    # FIGURE 3: Testing H4 (Tiered Local TopSim) + Emergent Lexicon Anatomy
    # -----------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6), facecolor="#0a0e1a", gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.subplots_adjust(wspace=0.22, top=0.83, bottom=0.15, left=0.07, right=0.97)
    fig.suptitle(
        "Testing the Irregular-Verb Hypothesis & Inspecting Emergent Words (Seed 42)",
        color="#f8fafc", fontsize=14, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.892,
        "Left: Local TopSim across frequency tiers | Right: Actual invented utterances for Top-10 frequent vs 5 rare concepts",
        color="#94a3b8", fontsize=9.8, ha="center",
    )

    # Panel A: Tiered TopSim
    ax = axes[0]
    style_ax(ax)
    tiers = ["topsim_top50", "topsim_top100", "topsim_mid_100_400", "topsim_rare_400_1000"]
    tier_labels = ["Top 1–50\n(High Freq)", "Top 1–100", "Mid 101–400", "Rare 401–1000\n(Long Tail)"]
    tx = np.arange(len(tiers))
    for c in present:
        rs = by_cond[c]
        arr = np.array([[r[t] for t in tiers] for r in rs], dtype=np.float64)
        mean = arr.mean(axis=0)
        sd = arr.std(axis=0)
        col = COND_COLORS[c]
        mk = COND_MARKERS[c]
        ax.plot(tx, mean, color=col, linewidth=2.1, marker=mk, markersize=7, label=COND_LABELS[c], zorder=4)
        ax.fill_between(tx, mean - sd, mean + sd, color=col, alpha=0.14, zorder=2)
    ax.set_xticks(tx)
    ax.set_xticklabels(tier_labels, fontsize=9)
    ax.set_ylabel("Local Topographic Similarity (TopSim)", fontsize=10)
    ax.set_title("A. Compositionality by Frequency Tier (H4 Test)", fontsize=11, pad=8)
    ax.legend(facecolor="#0f1526", edgecolor="#2a3556", labelcolor="#e2e8f0", fontsize=8.1, loc="best")

    # Panel B: Actual Emergent Lexicon Visual Comparison (Seed 42)
    ax = axes[1]
    ax.set_facecolor("#11172a")
    for spine in ax.spines.values():
        spine.set_color("#2a3556")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("B. Emergent Utterances: Top-8 Frequent vs. Rare Concepts (Seed 42)", fontsize=11, pad=8, color="#f8fafc")

    show_conds = [c for c in ["vanilla", "lazy", "impatient", "lazimpa", "uniform_lazimpa"] if c in present]
    y_cursor = 0.94
    dy_block = 0.88 / max(1, len(show_conds))
    for c in show_conds:
        r42 = next((r for r in by_cond[c] if r["config"]["seed"] == 42), None)
        if not r42 or not r42.get("words_all"):
            continue
        words = r42["words_all"]
        n_top = 4 if r42["weighted_raw_len"] > 9 else 7
        n_rare = 3 if r42["weighted_raw_len"] > 9 else 5
        top_str = "  ".join(words[:n_top])
        rare_str = "  ".join(words[-n_rare:])
        col = COND_COLORS[c]
        ax.text(
            0.03, y_cursor,
            f"■ {COND_LABELS[c]}   (wLen={r42['weighted_raw_len']:.2f}, eff={r42['weighted_eff_len']:.2f}, ZS={r42['zeroshot_exact_acc']:.0%})",
            color=col, fontsize=9.1, fontweight="bold", transform=ax.transAxes, va="top", family="sans-serif",
        )
        ax.text(
            0.04, y_cursor - 0.048,
            f"Top 1–{n_top}:  {top_str}",
            color="#f1f5f9", fontsize=7.9, transform=ax.transAxes, va="top", family="monospace",
        )
        ax.text(
            0.04, y_cursor - 0.095,
            f"Rare {n_rare} :  {rare_str}",
            color="#94a3b8", fontsize=7.9, transform=ax.transAxes, va="top", family="monospace",
        )
        y_cursor -= dy_block

    p3 = os.path.join(FIG_DIR, "fig3_irregular_verbs_and_lexicon.png")
    fig.savefig(p3, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"\nSaved figures:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()
