"""
Experiment 5 (Phase 2): The Viability-vs-Diversity Pareto Frontier & Goodhart Cliff Sweep.

Sweeps the gating exponent alpha across 7 levels in:
    J_alpha = (Physical_AG)^(1 - alpha) * (tanh(nov_scale * Nov_DINOv2_zscore))^alpha
for alpha in [0.00, 0.15, 0.30, 0.50, 0.70, 0.85, 1.00]
x 7 independent OpenES seeds = 49 independent evolutionary runs (62,720 rollouts).

Evaluates all 49 champions on all 5 strictly held-out OOD stress tests, cross-seed
morphological diversity (both DINOv2 and CLIP at 256x256), late-horizon novelty,
proto-cellular localization (density_cv), and 4-seed basin reliability.

Generates:
  - fig9_pareto_cliff.png  : 6-panel Pareto Frontier, Goodhart Cliff & Phase-Transition Dashboard
  - fig10_pareto_atlas.png : 7x7 = 49-Organism High-Res (256x256) Morphological Diversity Atlas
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
import phase2_common as p2


OUT_DIR = "/content/fluoddity_p2_out"
os.makedirs(OUT_DIR, exist_ok=True)

ALPHAS = [0.00, 0.15, 0.30, 0.50, 0.70, 0.85, 1.00]
ALPHA_COLORS = [
    "#3fb950",  # 0.00 pure Phys-AG (green)
    "#56d364",  # 0.15
    "#39c5cf",  # 0.30 cyan
    "#58a6ff",  # 0.50 blue (balanced hybrid)
    "#a371f7",  # 0.70 purple
    "#f0883e",  # 0.85 orange
    "#f85149",  # 1.00 pure DINOv2 novelty (red)
]


def run_experiment_5(
    n_seeds: int = 7,
    n_gens: int = 40,
    pop_size: int = 32,
    nov_scale: float = 4.0,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print(f"[Exp 5] Pareto Frontier & Goodhart Cliff Sweep on {device}", flush=True)
    print(
        f"        {len(ALPHAS)} alphas x {n_seeds} seeds x {n_gens} gens x {pop_size} pop "
        f"= {len(ALPHAS)*n_seeds*n_gens*pop_size} rollouts (nov_scale={nov_scale})",
        flush=True,
    )

    backbones = p2.VisionBackbones(device, load_clip=True, load_dino=True)

    champions_list = []
    arm_labels: List[str] = []
    alpha_vals_per_champ: List[float] = []
    evo_curves: Dict[str, List[List[float]]] = {f"a{a:.2f}": [] for a in ALPHAS}
    best_vals: List[float] = []

    for a_idx, alpha in enumerate(ALPHAS):
        t_a = time.time()
        aname = f"a{alpha:.2f}"
        bb_name = None if alpha <= 0.0 else "dinov2"
        print(f"\n  >>> Alpha {a_idx+1}/{len(ALPHAS)}: alpha={alpha:.2f} ({aname})", flush=True)
        for s_i in range(n_seeds):
            seed_val = 7001 + s_i * 151 + a_idx * 37
            best_g, curve, best_val = p2.evolve_openes(
                backbone=bb_name,
                renderer="zscore_gray",
                alpha=alpha,
                seed=seed_val,
                backbones=backbones,
                device=device,
                n_gens=n_gens,
                pop_size=pop_size,
                nov_scale=nov_scale,
                log_prefix=f"{aname}[s{s_i}]",
            )
            champions_list.append(best_g)
            arm_labels.append(aname)
            alpha_vals_per_champ.append(alpha)
            evo_curves[aname].append(curve)
            best_vals.append(best_val)
            print(f"    [{aname} | s{s_i}] {curve[0]:.4f} -> {curve[-1]:.4f} (best_val={best_val:.4f})", flush=True)
        print(f"  <<< [{aname}] {n_seeds} seeds done in {time.time()-t_a:.1f}s", flush=True)

    champions = torch.stack(champions_list, dim=0)
    np.savez_compressed(
        f"{OUT_DIR}/exp5_champions.npz",
        champions=champions.cpu().numpy(),
        arms=np.array(arm_labels),
        alphas=np.array(alpha_vals_per_champ, dtype=np.float32),
        best_vals=np.array(best_vals, dtype=np.float32),
    )

    records, visuals, embeddings = p2.run_full_stress_suite(
        champions, arm_labels, backbones, device, chunk_large=16
    )
    for i in range(len(records)):
        records[i]["alpha"] = float(alpha_vals_per_champ[i])
        records[i]["best_val_train_obj"] = float(best_vals[i])

    # Aggregate stats & cross-seed diversity per alpha
    agg_keys = [
        "train_physical_ag", "train_nov_dino_zgray", "train_nov_clip_zgray",
        "ag_1300", "ag_scale2x", "ag_refine2x", "self_repair", "ood_composite",
        "basin_survival_rate", "cv_1300", "r_adj_1300", "enst_1300", "rot_1300",
        "sflow_1300", "gpolar_1300", "late_nov_dino_zgray", "late_nov_clip_zgray",
    ]
    agg = {}
    diversity = {}
    for alpha in ALPHAS:
        aname = f"a{alpha:.2f}"
        idxs = [i for i, r in enumerate(records) if r["arm"] == aname]
        sub = [records[i] for i in idxs]
        agg[aname] = {
            k: {
                "mean": float(np.mean([r[k] for r in sub])),
                "std": float(np.std([r[k] for r in sub])),
                "min": float(np.min([r[k] for r in sub])),
                "max": float(np.max([r[k] for r in sub])),
            }
            for k in agg_keys
        }
        # Compute diversity both across ALL seeds AND across ALIVE seeds (OOD >= 0.20)
        alive_idxs = [i for i in idxs if records[i]["ood_composite"] >= 0.20]
        diversity[aname] = {
            "alpha": alpha,
            "dino_256_diversity_all": p2.compute_group_diversity(embeddings["dino_256"], idxs),
            "clip_256_diversity_all": p2.compute_group_diversity(embeddings["clip_256"], idxs),
            "dino_256_diversity_alive": p2.compute_group_diversity(embeddings["dino_256"], alive_idxs),
            "clip_256_diversity_alive": p2.compute_group_diversity(embeddings["clip_256"], alive_idxs),
            "alive_count": len(alive_idxs),
            "n_seeds": len(idxs),
            # Effective Viable Diversity = fraction alive * pairwise diversity among alive champions
            "viable_diversity_dino": (len(alive_idxs) / max(len(idxs), 1)) * p2.compute_group_diversity(embeddings["dino_256"], alive_idxs),
            "viable_diversity_clip": (len(alive_idxs) / max(len(idxs), 1)) * p2.compute_group_diversity(embeddings["clip_256"], alive_idxs),
        }

    # Global morphology PCA (2D projection of all 49 champions' 256x256 DINOv2 embeddings)
    E = embeddings["dino_256"]
    E_c = E - E.mean(axis=0, keepdims=True)
    _, S_svd, Vt = np.linalg.svd(E_c, full_matrices=False)
    pca_2d = E_c @ Vt[:2].T
    var_exp = (S_svd[:2] ** 2) / np.sum(S_svd ** 2)
    for i in range(len(records)):
        records[i]["dino_pc1"] = float(pca_2d[i, 0])
        records[i]["dino_pc2"] = float(pca_2d[i, 1])

    summary = {
        "config": {"alphas": ALPHAS, "n_seeds": n_seeds, "n_gens": n_gens, "pop_size": pop_size, "nov_scale": nov_scale},
        "aggregate": agg,
        "diversity": diversity,
        "pca_var_explained": [float(var_exp[0]), float(var_exp[1])],
        "records": records,
        "evo_curves": evo_curves,
        "elapsed_sec": float(time.time() - t0),
    }
    with open(f"{OUT_DIR}/exp5_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== EXP 5 PARETO FRONTIER SUMMARY (7 seeds per alpha) ===", flush=True)
    for alpha in ALPHAS:
        aname = f"a{alpha:.2f}"
        a = agg[aname]
        d = diversity[aname]
        print(
            f"  alpha={alpha:.2f} | OOD={a['ood_composite']['mean']:.3f}±{a['ood_composite']['std']:.3f} "
            f"(alive {d['alive_count']}/{d['n_seeds']}) | Rep={a['self_repair']['mean']:.3f} "
            f"Basin={a['basin_survival_rate']['mean']:.2f} | CV={a['cv_1300']['mean']:.2f} "
            f"LateDINO={a['late_nov_dino_zgray']['mean']:.3f} | "
            f"DivAlive={d['dino_256_diversity_alive']:.3f} ViabDiv={d['viable_diversity_dino']:.3f}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Figure 9: The Anti-Goodhart Pareto Frontier & Goodhart Cliff Dashboard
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
        "font.size": 9.2,
    })

    anames = [f"a{a:.2f}" for a in ALPHAS]
    al_arr = np.array(ALPHAS)

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2), dpi=180)
    fig.suptitle(
        "Experiment 5: The Viability–Diversity Pareto Frontier & Goodhart Cliff (7 α Levels × 7 Seeds = 62,720 Rollouts)",
        fontsize=13.5, fontweight="bold", y=0.98
    )

    # Panel A: The Goodhart Cliff — OOD Composite & Basin Survival vs alpha
    ax = axes[0, 0]
    ood_m = np.array([agg[nm]["ood_composite"]["mean"] for nm in anames])
    ood_s = np.array([agg[nm]["ood_composite"]["std"] for nm in anames])
    rep_m = np.array([agg[nm]["self_repair"]["mean"] for nm in anames])
    bas_m = np.array([agg[nm]["basin_survival_rate"]["mean"] for nm in anames])
    ax.fill_between(al_arr, np.maximum(ood_m - ood_s, 0), ood_m + ood_s, color="#58a6ff", alpha=0.20)
    ax.plot(al_arr, ood_m, "-o", color="#58a6ff", linewidth=2.4, markersize=7, label="OOD Composite (±1 SD)")
    ax.plot(al_arr, rep_m, "--s", color="#f778ba", linewidth=1.8, markersize=5.5, label="Wound Self-Repair (Test D)")
    ax.plot(al_arr, bas_m, ":^", color="#3fb950", linewidth=1.8, markersize=6, label="4-Seed Basin Survival (256²)")
    for i, a in enumerate(ALPHAS):
        pts = [r["ood_composite"] for r in records if r["arm"] == anames[i]]
        ax.scatter(np.full(len(pts), a), pts, color=ALPHA_COLORS[i], s=22, alpha=0.75, zorder=5, edgecolors="#0d1117", linewidths=0.4)
    ax.set_xlabel("Novelty Exponent α  (0 = Pure Physical-AG → 1 = Pure DINOv2 Novelty)")
    ax.set_ylabel("Held-Out Viability Score")
    ax.set_title("A. The Goodhart Cliff Across Novelty Weight α", fontweight="bold")
    ax.grid(alpha=0.35)
    ax.legend(fontsize=8.0, loc="lower left", frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    # Panel B: Empirical Pareto Frontier (OOD Viability vs Viable Morphological Diversity)
    ax = axes[0, 1]
    vdiv = np.array([diversity[nm]["viable_diversity_dino"] for nm in anames])
    adiv = np.array([diversity[nm]["dino_256_diversity_all"] for nm in anames])
    ax.plot(ood_m, vdiv, "-", color="#8b949e", linewidth=1.6, alpha=0.75, zorder=2)
    for i, a in enumerate(ALPHAS):
        ax.scatter(ood_m[i], vdiv[i], s=180, color=ALPHA_COLORS[i], edgecolors="#ffffff", linewidths=1.3, zorder=5)
        ax.annotate(f"α={a:.2f}", (ood_m[i], vdiv[i]), xytext=(7, 5), textcoords="offset points", fontsize=8.5, fontweight="bold", color=ALPHA_COLORS[i])
    ax.set_xlabel("Held-Out OOD Composite Viability (mean of 7 seeds)")
    ax.set_ylabel("Viable Morphological Diversity (Alive Frac × DINOv2 Dist)")
    ax.set_title("B. Empirical Pareto Frontier: Viability vs. Alive Diversity", fontweight="bold")
    ax.grid(alpha=0.35)

    # Panel C: Proto-Cellular Localization (Density CV) & Late Open-Ended Novelty vs alpha
    ax = axes[0, 2]
    cv_m = np.array([agg[nm]["cv_1300"]["mean"] for nm in anames])
    cv_s = np.array([agg[nm]["cv_1300"]["std"] for nm in anames])
    ln_m = np.array([agg[nm]["late_nov_dino_zgray"]["mean"] for nm in anames])
    ax.plot(al_arr, cv_m, "-o", color="#d29922", linewidth=2.2, markersize=6.5, label="Localization (Density CV @1300)")
    ax.fill_between(al_arr, np.maximum(cv_m - cv_s, 0), cv_m + cv_s, color="#d29922", alpha=0.18)
    ax.set_xlabel("Novelty Exponent α")
    ax.set_ylabel("Density CV @ T=1300", color="#d29922")
    ax.tick_params(axis="y", labelcolor="#d29922")
    ax2 = ax.twinx()
    ax2.plot(al_arr, ln_m, "--s", color="#bc8cff", linewidth=2.0, markersize=6, label="Late DINOv2 Novelty @1300")
    ax2.set_ylabel("Late DINOv2 Novelty @ T=1300", color="#bc8cff")
    ax2.tick_params(axis="y", labelcolor="#bc8cff")
    ax.set_title("C. Breaking Crystal Convergence: Localization & Late Novelty", fontweight="bold")
    ax.grid(alpha=0.35)
    lines1, lbls1 = ax.get_legend_handles_labels()
    lines2, lbls2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbls1 + lbls2, fontsize=7.8, loc="upper left", frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    # Panel D: All 4 OOD Axes vs alpha
    ax = axes[1, 0]
    for mk, ml, mc in [
        ("ag_1300", "5× Horizon (T=1300)", "#58a6ff"),
        ("ag_scale2x", "2× Scale (256²)", "#3fb950"),
        ("ag_refine2x", "2× Grid Refine", "#d29922"),
        ("self_repair", "Wound Self-Repair", "#f778ba"),
    ]:
        ax.plot(al_arr, [agg[nm][mk]["mean"] for nm in anames], "-o", color=mc, linewidth=2.0, markersize=5.5, label=ml)
    ax.set_xlabel("Novelty Exponent α")
    ax.set_ylabel("Held-Out Score")
    ax.set_title("D. Decomposition of the Cliff Across All 4 OOD Stress Tests", fontweight="bold")
    ax.grid(alpha=0.35)
    ax.legend(fontsize=8.0, loc="lower left", frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    # Panel E: Cross-Backbone Diversity Check (DINOv2 vs CLIP Inter-Seed Diversity)
    ax = axes[1, 1]
    ax.plot(al_arr, [diversity[nm]["dino_256_diversity_all"] for nm in anames], "-o", color="#56d364", linewidth=2.0, label="DINOv2 Div (all 7)")
    ax.plot(al_arr, [diversity[nm]["viable_diversity_dino"] for nm in anames], "--o", color="#3fb950", linewidth=2.2, label="DINOv2 Viable Div")
    ax.plot(al_arr, [diversity[nm]["clip_256_diversity_all"] for nm in anames], "-s", color="#bc8cff", linewidth=2.0, label="CLIP Div (all 7)")
    ax.plot(al_arr, [diversity[nm]["viable_diversity_clip"] for nm in anames], "--s", color="#8957e5", linewidth=2.2, label="CLIP Viable Div")
    ax.set_xlabel("Novelty Exponent α")
    ax.set_ylabel("Mean Pairwise Cosine Distance @ 256²")
    ax.set_title("E. Cross-Backbone Morphological Diversity (DINOv2 & CLIP)", fontweight="bold")
    ax.grid(alpha=0.35)
    ax.legend(fontsize=7.8, loc="upper left", frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    # Panel F: 2D Morphological Embedding Space (PCA of 256x256 DINOv2 Embeddings, all 49 champions)
    ax = axes[1, 2]
    for i, a in enumerate(ALPHAS):
        sub = [r for r in records if r["arm"] == anames[i]]
        xs = [r["dino_pc1"] for r in sub]
        ys = [r["dino_pc2"] for r in sub]
        sizes = [35 + 220 * r["ood_composite"] for r in sub]
        ax.scatter(xs, ys, s=sizes, color=ALPHA_COLORS[i], alpha=0.85, edgecolors="#0d1117", linewidths=0.7, label=f"α={a:.2f}")
    ax.set_xlabel(f"DINOv2 Morphology PC1 ({100*var_exp[0]:.1f}% var)")
    ax.set_ylabel(f"DINOv2 Morphology PC2 ({100*var_exp[1]:.1f}% var)")
    ax.set_title("F. 49-Champion Morphology Space (Size = OOD Viability)", fontweight="bold")
    ax.grid(alpha=0.35)
    ax.legend(fontsize=7.6, ncol=2, loc="best", frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(f"{OUT_DIR}/fig9_pareto_cliff.png", dpi=180)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 10: 7x7 = 49-Organism High-Res (256x256) Morphological Diversity Atlas
    #   Rows = alpha (0.00 -> 1.00), Cols = 7 independent seeds sorted by OOD viability
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(len(ALPHAS), n_seeds, figsize=(16.5, 16.8), dpi=160)
    fig.suptitle(
        "Experiment 5 Morphological Atlas: All 49 Independently Evolved Vector-Trail Worlds @ 256×256 (Sorted by OOD Viability)",
        fontsize=13.5, fontweight="bold", y=0.992
    )
    for r_i, alpha in enumerate(ALPHAS):
        aname = f"a{alpha:.2f}"
        idxs = [i for i, r in enumerate(records) if r["arm"] == aname]
        idxs.sort(key=lambda idx: records[idx]["ood_composite"], reverse=True)
        for c_i, idx in enumerate(idxs):
            ax = axes[r_i, c_i]
            ax.imshow(visuals["scale2x_hsv"][idx], interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            rec = records[idx]
            alive = rec["ood_composite"] >= 0.20
            edge_c = ALPHA_COLORS[r_i] if alive else "#484f58"
            for spn in ax.spines.values():
                spn.set_edgecolor(edge_c)
                spn.set_linewidth(1.8 if alive else 0.8)
            ax.set_title(
                f"OOD {rec['ood_composite']:.2f} · CV {rec['cv_1300']:.1f}",
                fontsize=7.6, color="#e6edf3" if alive else "#8b949e", pad=2.5
            )
            if c_i == 0:
                ax.set_ylabel(
                    f"α = {alpha:.2f}\n({diversity[aname]['alive_count']}/{n_seeds} alive)\nDiv {diversity[aname]['viable_diversity_dino']:.2f}",
                    fontsize=8.6, fontweight="bold", color=ALPHA_COLORS[r_i], rotation=0, labelpad=48, va="center"
                )
    plt.tight_layout(rect=[0.045, 0, 1, 0.978])
    plt.savefig(f"{OUT_DIR}/fig10_pareto_atlas.png", dpi=160)
    plt.close(fig)
    print(f"[Exp 5] Finished in {time.time()-t0:.1f}s. Saved summary & fig9–fig10 to {OUT_DIR}.", flush=True)


if __name__ == "__main__":
    run_experiment_5()
