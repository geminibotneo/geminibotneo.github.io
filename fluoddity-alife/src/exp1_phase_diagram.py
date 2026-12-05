"""
Experiment 1: Matched 2x2 Scalar vs. Vector Interference Phase Diagram.

Tests Hypothesis H1 (Destructive Vector Interference vs. Directional Sensing):
  - 4 modes in a 2x2 factorial design:
      Row 1 (3-input magnitude sensing, PAIRED exact same 64 genomes):
        scalar_mag  vs.  vector_mag
      Row 2 (6-input directional sensing, PAIRED exact same 64 genomes):
        scalar_grad vs.  vector_dir
  - Scale: 64 genomes x 3 seeds x 4 modes = 768 GPU simulations
           (N = 32,768 particles on 192x192 or 65,536 on 256x256, 500 steps).
  - Measures apples-to-apples particle-velocity & density observables:
      enstrophy, rotational fraction, structured flow, mesoscale power,
      density contrast, temporal persistence, dynamic persistence, and AG score.
  - Saves JSON summary + raw per-genome arrays + high-res publication figures.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

import fluoddity_engine as fe


OUT_DIR = "/content/fluoddity_out"
os.makedirs(OUT_DIR, exist_ok=True)


def run_experiment_1(
    n_genomes: int = 96,
    n_seeds: int = 3,
    batch_size: int = 16,
    H: int = 192,
    W: int = 192,
    N: int = 36864,  # exact 1.0 particle/cell density
    T_total: int = 450,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp 1] Starting 2x2 Phase Diagram on {device}: {n_genomes} genomes x {n_seeds} seeds x 4 modes = {n_genomes*n_seeds*4} runs")
    print(f"        Grid={H}x{W}, N={N}, T={T_total}, batch_size={batch_size}")

    t_start = time.time()

    # PAIRED genomes: exact same random parameters for 3-input pair and 6-input pair!
    g_3in = fe.sample_random_genomes(n_genomes, "scalar_mag", device, seed=202601)
    g_6in = fe.sample_random_genomes(n_genomes, "vector_dir", device, seed=202602)

    mode_genomes = {
        "scalar_mag": g_3in,
        "vector_mag": g_3in,
        "scalar_grad": g_6in,
        "vector_dir": g_6in,
    }

    metric_keys = [
        "density_cv", "p_low", "p_meso", "p_high", "spec_entropy",
        "enstrophy", "div_sq", "rot_frac", "local_coherence",
        "global_polar", "structured_flow",
        "r_adj", "r_lag2", "rel_change", "v_persist",
        "dynamic_persistence", "survival_ratio", "ag_score",
    ]

    # Store per-mode arrays of shape (n_genomes, n_seeds)
    results_raw: Dict[str, Dict[str, np.ndarray]] = {
        m: {k: np.zeros((n_genomes, n_seeds), dtype=np.float32) for k in metric_keys}
        for m in mode_genomes
    }

    # Also save rendered exemplar images (top 4 by AG score per mode, at seed 0)
    exemplar_imgs: Dict[str, List[np.ndarray]] = {}
    exemplar_meta: Dict[str, List[dict]] = {}

    for mode, genomes in mode_genomes.items():
        t_m = time.time()
        all_seed0_imgs = []
        for s_idx in range(n_seeds):
            seed_val = 1000 * (s_idx + 1) + 77
            for b0 in range(0, n_genomes, batch_size):
                b1 = min(n_genomes, b0 + batch_size)
                gb = genomes[b0:b1]
                B = gb.shape[0]

                sim = fe.FluodditySim(
                    B=B, N=N, H=H, W=W, mode=mode, genomes=gb, device=device, seed=seed_val + b0
                )

                # Warmup to t=300, then sample 7 snapshots spaced by dt=25 (300..450)
                sim.step(300)
                rhos, vels = [], []
                for k_snap in range(7):
                    r, v = sim.particle_fields(blur_passes=1)
                    rhos.append(r)
                    vels.append(v)
                    if k_snap < 6:
                        sim.step(25)

                # Average snapshot physics across the last 3 snapshots for low variance
                sp_list = [fe.compute_snapshot_physics(rhos[i], vels[i]) for i in (-3, -2, -1)]
                sp = {k: torch.stack([d[k] for d in sp_list], dim=0).mean(dim=0) for k in sp_list[0]}
                tp = fe.compute_temporal_physics(rhos, vels)
                ag = fe.compute_antigoodhart_objective(sp, tp)

                merged = dict(sp)
                merged.update(tp)
                merged["ag_score"] = ag

                for k in metric_keys:
                    results_raw[mode][k][b0:b1, s_idx] = merged[k].detach().cpu().numpy()

                if s_idx == 0:
                    if mode.startswith("vector"):
                        rgb = fe.render_vector_trail_rgb(sim.trail, rhos[-1])
                    else:
                        rgb = fe.render_scalar_trail_rgb(sim.trail)
                    imgs_np = (rgb.permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                    all_seed0_imgs.append(imgs_np)

        imgs_cat = np.concatenate(all_seed0_imgs, axis=0)  # (n_genomes, H, W, 3)
        # Pick top 4 genomes by seed-averaged AG score
        ag_mean = results_raw[mode]["ag_score"].mean(axis=1)
        top_idx = np.argsort(-ag_mean)[:4]
        exemplar_imgs[mode] = [imgs_cat[i] for i in top_idx]
        exemplar_meta[mode] = [
            {
                "genome_idx": int(i),
                "ag_score": float(ag_mean[i]),
                "enstrophy": float(results_raw[mode]["enstrophy"][i].mean()),
                "rot_frac": float(results_raw[mode]["rot_frac"][i].mean()),
                "structured_flow": float(results_raw[mode]["structured_flow"][i].mean()),
                "r_adj": float(results_raw[mode]["r_adj"][i].mean()),
                "density_cv": float(results_raw[mode]["density_cv"][i].mean()),
            }
            for i in top_idx
        ]
        print(
            f"  [{mode:11s}] done in {time.time()-t_m:.1f}s | "
            f"enst={results_raw[mode]['enstrophy'].mean():.4f} "
            f"rot_frac={results_raw[mode]['rot_frac'].mean():.3f} "
            f"sflow={results_raw[mode]['structured_flow'].mean():.3f} "
            f"AG={results_raw[mode]['ag_score'].mean():.4f} "
            f"AG_p90={np.percentile(ag_mean, 90):.4f}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Statistical Summary & Paired Tests (Wilcoxon & Paired t-test across genomes!)
    # -----------------------------------------------------------------------
    summary = {"config": {"n_genomes": n_genomes, "n_seeds": n_seeds, "H": H, "W": W, "N": N, "T": T_total}}
    summary["modes"] = {}
    for mode in mode_genomes:
        # Average across seeds per genome first (so n=64 independent genomes)
        g_means = {k: results_raw[mode][k].mean(axis=1) for k in metric_keys}
        # Dynamical regime classification per genome
        #   - Living / Non-Equilibrium Self-Org: density_cv > 0.35, r_adj in [0.20, 0.96], structured_flow > 0.08
        #   - Static Crystal / Frozen Highway:   density_cv > 0.35, r_adj > 0.96
        #   - Uniform / Weak Gas:                density_cv <= 0.35, global_polar < 0.4
        #   - Global Flock:                      global_polar >= 0.4
        #   - Turbulent / Fast Flicker:          density_cv > 0.35, r_adj < 0.20
        living_mask = (g_means["density_cv"] > 0.35) & (g_means["r_adj"] >= 0.20) & (g_means["r_adj"] <= 0.96) & (g_means["structured_flow"] > 0.08)
        frozen_mask = (g_means["density_cv"] > 0.35) & (g_means["r_adj"] > 0.96)
        flock_mask = (g_means["global_polar"] >= 0.40) & (~living_mask)
        gas_mask = (g_means["density_cv"] <= 0.35) & (g_means["global_polar"] < 0.40)
        vort_rich_mask = (g_means["rot_frac"] > 0.55) & (g_means["enstrophy"] > 0.01)

        summary["modes"][mode] = {
            k: {
                "mean": float(np.mean(v)),
                "median": float(np.median(v)),
                "std": float(np.std(v)),
                "p90": float(np.percentile(v, 90)),
            }
            for k, v in g_means.items()
        }
        summary["modes"][mode]["regimes"] = {
            "living_non_eq_pct": float(100.0 * living_mask.mean()),
            "frozen_crystal_pct": float(100.0 * frozen_mask.mean()),
            "global_flock_pct": float(100.0 * flock_mask.mean()),
            "uniform_gas_pct": float(100.0 * gas_mask.mean()),
            "vortex_rich_pct": float(100.0 * vort_rich_mask.mean()),
        }
        summary["modes"][mode]["top_exemplars"] = exemplar_meta[mode]

    # Paired comparisons on exact same genomes!
    paired_tests = {}
    pairs = [
        ("vector_mag_vs_scalar_mag", "vector_mag", "scalar_mag"),
        ("vector_dir_vs_scalar_grad", "vector_dir", "scalar_grad"),
        ("vector_dir_vs_vector_mag", "vector_dir", "vector_mag"),
        ("scalar_grad_vs_scalar_mag", "scalar_grad", "scalar_mag"),
    ]
    for pname, mA, mB in pairs:
        paired_tests[pname] = {}
        for k in ["enstrophy", "rot_frac", "structured_flow", "p_meso", "density_cv", "dynamic_persistence", "r_adj", "ag_score"]:
            a = results_raw[mA][k].mean(axis=1)
            b = results_raw[mB][k].mean(axis=1)
            diff = a - b
            t_stat, p_t = stats.ttest_rel(a, b)
            try:
                w_stat, p_w = stats.wilcoxon(a, b)
            except ValueError:
                w_stat, p_w = 0.0, 1.0
            ratio = float(np.mean(a) / max(np.mean(b), 1e-8))
            paired_tests[pname][k] = {
                "mean_A": float(np.mean(a)),
                "mean_B": float(np.mean(b)),
                "ratio_A_over_B": ratio,
                "mean_diff": float(np.mean(diff)),
                "t_stat": float(t_stat),
                "p_ttest": float(p_t),
                "p_wilcoxon": float(p_w),
                "win_rate_A_pct": float(100.0 * (a > b).mean()),
            }
    summary["paired_tests"] = paired_tests
    summary["elapsed_sec"] = float(time.time() - t_start)

    with open(f"{OUT_DIR}/exp1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save raw npz
    np.savez_compressed(
        f"{OUT_DIR}/exp1_raw.npz",
        **{f"{m}__{k}": results_raw[m][k] for m in mode_genomes for k in metric_keys},
    )

    # -----------------------------------------------------------------------
    # Figure 1: 2x2 Phase Diagram Quantitative Comparison
    # -----------------------------------------------------------------------
    plt.rcParams.update({
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "text.color": "#e6edf3",
        "axes.labelcolor": "#c9d1d9",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "grid.color": "#21262d",
        "font.size": 10,
    })

    modes_order = ["scalar_mag", "vector_mag", "scalar_grad", "vector_dir"]
    mode_labels = ["Scalar-Mag\n(3-in)", "Vector-Mag\n(3-in, Destr.)", "Scalar-Grad\n(6-in)", "Vector-Dir\n(6-in, Destr.)"]
    colors = ["#f0883e", "#58a6ff", "#d29922", "#3fb950"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=180)
    fig.suptitle(
        "Experiment 1: Matched 2×2 Scalar vs. Vector-Trail Phase Diagram (1,152 GPU Runs, 96 Paired Genomes × 3 Seeds)",
        fontsize=14, fontweight="bold", y=0.98
    )

    panels = [
        ("enstrophy", "Particle-Field Enstrophy ⟨ω²⟩\n(Hydrodynamic Vorticity)", False),
        ("rot_frac", "Rotational Fraction ω² / (ω² + (∇·U)²)\n(Vortex vs. Radial Sink Collapse)", False),
        ("structured_flow", "Structured Flow (Local − Global Polar)\n(Coherent Currents, No Dumb Flocking)", False),
        ("dynamic_persistence", "Dynamic Persistence\n(Edge-of-Chaos Motility, 0=Static/Noise)", False),
        ("p_meso", "Mesoscale Spectral Power\n(Intermediate-Scale Self-Organization)", False),
        ("ag_score", "Physical Livingness (AG Score)\n(Coupled Mesoscale × Flow × Persistence)", False),
    ]

    for ax, (mkey, title, use_log) in zip(axes.flat, panels):
        data = [results_raw[m][mkey].mean(axis=1) for m in modes_order]
        bp = ax.boxplot(
            data, positions=range(4), widths=0.52, patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#ffffff", linewidth=2.0),
            whiskerprops=dict(color="#8b949e", linewidth=1.2),
            capprops=dict(color="#8b949e", linewidth=1.2),
        )
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.45)
            patch.set_edgecolor(col)
            patch.set_linewidth(1.5)

        # Jittered individual paired genomes
        rng = np.random.default_rng(42)
        for idx, (d, col) in enumerate(zip(data, colors)):
            jx = idx + rng.uniform(-0.16, 0.16, size=len(d))
            ax.scatter(jx, d, s=14, color=col, alpha=0.65, edgecolors="none", zorder=3)
            ax.scatter([idx], [np.mean(d)], s=55, marker="D", color="#ffffff", edgecolors=col, linewidth=1.2, zorder=5)

        ax.set_xticks(range(4))
        ax.set_xticklabels(mode_labels, fontsize=9)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        if use_log:
            ax.set_yscale("log")

        # Annotate paired Wilcoxon p-values for 3-in pair (0 vs 1) and 6-in pair (2 vs 3)
        p3 = paired_tests["vector_mag_vs_scalar_mag"].get(mkey, {}).get("p_wilcoxon", 1.0)
        p6 = paired_tests["vector_dir_vs_scalar_grad"].get(mkey, {}).get("p_wilcoxon", 1.0)
        r3 = paired_tests["vector_mag_vs_scalar_mag"].get(mkey, {}).get("ratio_A_over_B", 1.0)
        r6 = paired_tests["vector_dir_vs_scalar_grad"].get(mkey, {}).get("ratio_A_over_B", 1.0)
        ax.text(
            0.02, 0.97,
            f"3-in V/S: {r3:.2f}× (p={p3:.1e})\n6-in V/S: {r6:.2f}× (p={p6:.1e})",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0d1117", edgecolor="#30363d", alpha=0.88),
        )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(f"{OUT_DIR}/fig1_phase_2x2.png", dpi=180)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 2: Top 4 Exemplar Morphologies per Mode (4x4 Contact Sheet)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(4, 4, figsize=(13, 13.5), dpi=160)
    fig.suptitle(
        "Experiment 1: Top-4 Self-Organizing Genomes per Trail Physics (t=450, 192×192, 36,864 Particles)",
        fontsize=13, fontweight="bold", y=0.985
    )
    row_titles = [
        "Scalar-Mag (3-in)",
        "Vector-Mag (3-in, Destructive)",
        "Scalar-Grad (6-in)",
        "Vector-Dir (6-in, Destructive)",
    ]
    for r_i, (mode, rtitle) in enumerate(zip(modes_order, row_titles)):
        for c_i in range(4):
            ax = axes[r_i, c_i]
            ax.imshow(exemplar_imgs[mode][c_i])
            meta = exemplar_meta[mode][c_i]
            ax.set_title(
                f"g#{meta['genome_idx']} | AG={meta['ag_score']:.3f} | rot={meta['rot_frac']:.2f} | r={meta['r_adj']:.2f}",
                fontsize=8.2, pad=4,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if c_i == 0:
                ax.set_ylabel(rtitle, fontsize=10, fontweight="bold", labelpad=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(f"{OUT_DIR}/fig2_exemplars_2x2.png", dpi=160)
    plt.close(fig)

    print(f"[Exp 1] COMPLETE in {time.time()-t_start:.1f}s! Saved to {OUT_DIR}/")


if __name__ == "__main__":
    run_experiment_1()
