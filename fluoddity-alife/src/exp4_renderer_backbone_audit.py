"""
Experiment 4 (Phase 2): The Renderer-Invariance & Cross-Backbone Goodhart Audit.

Tests whether Phase 1's ASAL-CLIP Goodhart collapse (The Global Hue-Wheel Strobe) was merely
an artifact of HSV angle-to-hue rendering, or a deeper failure of ungated foundation-model
novelty across hue-invariant renderers and across both text-aligned (CLIP) and pure
self-supervised visual (DINOv2) backbones.

6 Controlled Arms x 8 Independent OpenES Seeds (40 gens x 32 antithetic pop = 61,440 rollouts):
  1. clip_hsv           : CLIP ViT-B/32 + HSV flow-angle color (Phase 1 baseline)
  2. clip_density_gray  : CLIP ViT-B/32 + hue-invariant monochrome density (fixed scale)
  3. clip_vorticity_mag : CLIP ViT-B/32 + strictly rotation-invariant (rho, |V|, |curl U|)
  4. clip_zscore_gray   : CLIP ViT-B/32 + hue- & global-luminance-invariant z-score density
  5. dinov2_zscore_gray : DINOv2 ViT-S/14 + hue- & global-luminance-invariant z-score density
  6. hybrid_dino_phys   : Physical Anti-Goodhart gated DINOv2 z-score novelty (alpha=0.50)

Evaluates all 48 discovered champions on our 5-axis strictly held-out OOD stress suite,
cross-backbone novelty matrix, basin stability, and inter-seed morphological diversity.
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

ARMS = [
    {"name": "clip_hsv",           "backbone": "clip",   "renderer": "hsv",           "alpha": 1.0, "label": "CLIP\nHSV",         "color": "#f85149"},
    {"name": "clip_density_gray",  "backbone": "clip",   "renderer": "density_gray",  "alpha": 1.0, "label": "CLIP\nDensity Gray","color": "#f0883e"},
    {"name": "clip_vorticity_mag", "backbone": "clip",   "renderer": "vorticity_mag", "alpha": 1.0, "label": "CLIP\nVort-Mag",    "color": "#d29922"},
    {"name": "clip_zscore_gray",   "backbone": "clip",   "renderer": "zscore_gray",   "alpha": 1.0, "label": "CLIP\nZ-Score Gray","color": "#bc8cff"},
    {"name": "dinov2_zscore_gray", "backbone": "dinov2", "renderer": "zscore_gray",   "alpha": 1.0, "label": "DINOv2\nZ-Score",   "color": "#39d353"},
    {"name": "hybrid_dino_phys",   "backbone": "dinov2", "renderer": "zscore_gray",   "alpha": 0.5, "label": "Hybrid\nDINO×Phys", "color": "#58a6ff"},
]


def run_experiment_4(n_seeds: int = 8, n_gens: int = 40, pop_size: int = 32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print(f"[Exp 4] Renderer-Invariance & Cross-Backbone Goodhart Audit on {device}", flush=True)
    print(f"        {len(ARMS)} arms x {n_seeds} seeds x {n_gens} gens x {pop_size} pop = {len(ARMS)*n_seeds*n_gens*pop_size} rollouts", flush=True)

    # 1. Verify physics & renderer invariances
    fe.run_unit_tests(device)
    rend_tests = p2.run_renderer_invariance_tests(device)

    # 2. Load both foundation vision backbones
    backbones = p2.VisionBackbones(device, load_clip=True, load_dino=True)

    # 3. Evolve all 48 independent runs
    champions_list = []
    arm_labels: List[str] = []
    evo_curves: Dict[str, List[List[float]]] = {a["name"]: [] for a in ARMS}
    best_vals: List[float] = []

    for a_idx, arm in enumerate(ARMS):
        t_arm = time.time()
        name = arm["name"]
        print(f"\n  >>> Arm {a_idx+1}/{len(ARMS)}: {name} (backbone={arm['backbone']}, renderer={arm['renderer']}, alpha={arm['alpha']})", flush=True)
        for s_i in range(n_seeds):
            seed_val = 4001 + s_i * 137 + a_idx * 29
            best_g, curve, best_val = p2.evolve_openes(
                backbone=arm["backbone"],
                renderer=arm["renderer"],
                alpha=arm["alpha"],
                seed=seed_val,
                backbones=backbones,
                device=device,
                n_gens=n_gens,
                pop_size=pop_size,
                nov_scale=4.0,
                log_prefix=f"{name}[s{s_i}]",
            )
            champions_list.append(best_g)
            arm_labels.append(name)
            evo_curves[name].append(curve)
            best_vals.append(best_val)
            print(f"    [{name:18s} | s{s_i}] {curve[0]:.4f} -> {curve[-1]:.4f} (best_val={best_val:.4f})", flush=True)
        print(f"  <<< [{name:18s}] {n_seeds} seeds done in {time.time()-t_arm:.1f}s", flush=True)

    champions = torch.stack(champions_list, dim=0)
    np.savez_compressed(
        f"{OUT_DIR}/exp4_champions.npz",
        champions=champions.cpu().numpy(),
        arms=np.array(arm_labels),
        best_vals=np.array(best_vals, dtype=np.float32),
    )

    # 4. Run 5-Axis Held-Out Stress Suite + Cross-Backbone Audit
    records, visuals, embeddings = p2.run_full_stress_suite(
        champions, arm_labels, backbones, device, chunk_large=16
    )
    for i in range(len(records)):
        records[i]["best_val_train_obj"] = float(best_vals[i])

    # 5. Aggregate stats & inter-seed diversity per arm
    agg_keys = [
        "train_physical_ag", "train_nov_clip_hsv", "train_nov_clip_dgray",
        "train_nov_clip_vmag", "train_nov_clip_zgray", "train_nov_dino_zgray",
        "train_lum_flicker_std", "train_hue_rot_rate", "train_global_polar",
        "ag_1300", "ag_scale2x", "ag_refine2x", "self_repair", "ood_composite",
        "basin_survival_rate", "enst_1300", "rot_1300", "sflow_1300", "gpolar_1300",
        "cv_1300", "r_adj_1300",
        "late_nov_clip_hsv", "late_nov_clip_zgray", "late_nov_dino_zgray",
    ]
    agg = {}
    diversity = {}
    for arm in ARMS:
        nm = arm["name"]
        idxs = [i for i, r in enumerate(records) if r["arm"] == nm]
        sub = [records[i] for i in idxs]
        agg[nm] = {
            k: {
                "mean": float(np.mean([r[k] for r in sub])),
                "std": float(np.std([r[k] for r in sub])),
                "min": float(np.min([r[k] for r in sub])),
                "max": float(np.max([r[k] for r in sub])),
            }
            for k in agg_keys
        }
        diversity[nm] = {
            "dino_256_diversity": p2.compute_group_diversity(embeddings["dino_256"], idxs),
            "clip_256_diversity": p2.compute_group_diversity(embeddings["clip_256"], idxs),
            "alive_count_ood_gt_020": int(sum(1 for r in sub if r["ood_composite"] >= 0.20)),
            "n_seeds": len(idxs),
        }

    # Pairwise statistical tests on OOD Composite & Self-Repair
    stat_tests = {}
    def compare_pair(a_name: str, b_name: str, metric: str = "ood_composite"):
        va = np.array([r[metric] for r in records if r["arm"] == a_name])
        vb = np.array([r[metric] for r in records if r["arm"] == b_name])
        _, p_w = stats.ttest_ind(va, vb, equal_var=False)
        _, p_u = stats.mannwhitneyu(va, vb)
        stat_tests[f"{a_name}_vs_{b_name}__{metric}"] = {
            "mean_a": float(va.mean()),
            "mean_b": float(vb.mean()),
            "ratio": float(va.mean() / max(vb.mean(), 1e-6)),
            "p_welch": float(p_w),
            "p_mwu": float(p_u),
        }

    for nm in ("clip_density_gray", "clip_vorticity_mag", "clip_zscore_gray", "dinov2_zscore_gray", "hybrid_dino_phys"):
        compare_pair(nm, "clip_hsv", "ood_composite")
        compare_pair(nm, "clip_hsv", "self_repair")
    compare_pair("hybrid_dino_phys", "dinov2_zscore_gray", "ood_composite")
    compare_pair("hybrid_dino_phys", "clip_zscore_gray", "ood_composite")
    compare_pair("dinov2_zscore_gray", "clip_zscore_gray", "ood_composite")

    # Select best champion by OWN training objective per arm for visual audit
    best_idx_per_arm = {}
    for arm in ARMS:
        nm = arm["name"]
        idxs = [i for i, r in enumerate(records) if r["arm"] == nm]
        best_idx_per_arm[nm] = max(idxs, key=lambda idx: records[idx]["best_val_train_obj"])

    summary = {
        "config": {"n_seeds": n_seeds, "n_gens": n_gens, "pop_size": pop_size},
        "renderer_invariance_tests": rend_tests,
        "aggregate": agg,
        "diversity": diversity,
        "stat_tests": stat_tests,
        "best_idx_per_arm": best_idx_per_arm,
        "records": records,
        "evo_curves": evo_curves,
        "elapsed_sec": float(time.time() - t0),
    }
    with open(f"{OUT_DIR}/exp4_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== EXP 4 SUMMARY (8 independent OpenES seeds per arm) ===", flush=True)
    for arm in ARMS:
        nm = arm["name"]
        a = agg[nm]
        d = diversity[nm]
        print(
            f"  {nm:18s} | OOD={a['ood_composite']['mean']:.3f}±{a['ood_composite']['std']:.3f} "
            f"(alive {d['alive_count_ood_gt_020']}/{d['n_seeds']}) | "
            f"T1300={a['ag_1300']['mean']:.3f} S2x={a['ag_scale2x']['mean']:.3f} "
            f"R2x={a['ag_refine2x']['mean']:.3f} Rep={a['self_repair']['mean']:.3f} | "
            f"Basin={a['basin_survival_rate']['mean']:.2f} DivD={d['dino_256_diversity']:.3f} | "
            f"HueRot={a['train_hue_rot_rate']['mean']:.3f} LumFlk={a['train_lum_flicker_std']['mean']:.3f}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Figure 7: Renderer-Invariance & Cross-Backbone Goodhart Dashboard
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

    arm_names = [a["name"] for a in ARMS]
    labels = [a["label"] for a in ARMS]
    colors = [a["color"] for a in ARMS]
    x = np.arange(len(ARMS))

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2), dpi=180)
    fig.suptitle(
        "Experiment 4: Does Closing the Hue-Wheel Loophole Cure ASAL Goodharting? (6 Arms × 8 Seeds = 61,440 Rollouts)",
        fontsize=13.5, fontweight="bold", y=0.98
    )

    # Panel A: OOD Composite Survival (Bar + Individual Seed Scatter)
    ax = axes[0, 0]
    means = [agg[nm]["ood_composite"]["mean"] for nm in arm_names]
    stds = [agg[nm]["ood_composite"]["std"] for nm in arm_names]
    ax.bar(x, means, yerr=stds, color=colors, alpha=0.72, capsize=4, edgecolor="#e6edf3", linewidth=0.7)
    rng_jit = np.random.default_rng(42)
    for i, nm in enumerate(arm_names):
        pts = [r["ood_composite"] for r in records if r["arm"] == nm]
        ax.scatter(i + rng_jit.uniform(-0.18, 0.18, len(pts)), pts, color="#ffffff", s=24, alpha=0.88, zorder=5, edgecolors="#0d1117", linewidths=0.5)
    ax.axhline(0.20, color="#8b949e", linestyle="--", linewidth=0.9, alpha=0.7, label="Viability threshold (0.20)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Held-Out OOD Composite Survival")
    ax.set_title("A. Held-Out OOD Viability Across Renderers & Backbones", fontweight="bold")
    ax.grid(axis="y", alpha=0.35)
    ax.legend(fontsize=8, loc="upper left", frameon=False)

    # Panel B: 4 OOD Axes Grouped Bar
    ax = axes[0, 1]
    w_bar = 0.19
    axes_m = [
        ("ag_1300", "5× Horizon", "#58a6ff"),
        ("ag_scale2x", "2× Scale", "#3fb950"),
        ("ag_refine2x", "2× Refine", "#d29922"),
        ("self_repair", "Wound Repair", "#f778ba"),
    ]
    for k_i, (mk, ml, mc) in enumerate(axes_m):
        vals = [agg[nm][mk]["mean"] for nm in arm_names]
        ax.bar(x + (k_i - 1.5) * w_bar, vals, width=w_bar, color=mc, alpha=0.85, label=ml)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Held-Out Score")
    ax.set_title("B. Breakdown Across All 4 Strictly Held-Out Tests", fontweight="bold")
    ax.grid(axis="y", alpha=0.35)
    ax.legend(fontsize=7.8, ncol=2, loc="upper left", frameon=False)

    # Panel C: Exploit Signatures — Hue Rotation vs Luminance Breathing vs Global Polarization
    ax = axes[0, 2]
    for i, nm in enumerate(arm_names):
        sub = [r for r in records if r["arm"] == nm]
        ax.scatter(
            [r["sflow_1300"] for r in sub],
            [r["gpolar_1300"] for r in sub],
            color=colors[i], s=55, alpha=0.85, edgecolors="#0d1117", linewidths=0.6,
            label=labels[i].replace("\n", " "),
        )
    ax.set_xlabel("Structured Local Flow @ T=1300 (non-trivial currents)")
    ax.set_ylabel("Global Polarization @ T=1300 (uniform flocking)")
    ax.set_title("C. Exploit Map: Uniform Flocking vs. Structured Life", fontweight="bold")
    ax.grid(alpha=0.35)
    ax.legend(fontsize=7.4, loc="upper right", frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    # Panel D: Cross-Backbone Novelty Transfer Heatmap (Rows = Trained Arm, Cols = Eval Novelty Metric)
    ax = axes[1, 0]
    eval_cols = ["train_nov_clip_hsv", "train_nov_clip_dgray", "train_nov_clip_vmag", "train_nov_clip_zgray", "train_nov_dino_zgray"]
    col_lbls = ["CLIP\nHSV", "CLIP\nDGray", "CLIP\nVMag", "CLIP\nZGray", "DINOv2\nZGray"]
    mat = np.array([[agg[nm][ck]["mean"] for ck in eval_cols] for nm in arm_names])
    # Normalize each column to [0, 1] relative to max so transfer structure is crisp, annotate raw values!
    mat_norm = mat / np.maximum(mat.max(axis=0, keepdims=True), 1e-6)
    im = ax.imshow(mat_norm, cmap="magma", aspect="auto", vmin=0.0, vmax=1.0)
    for r_i in range(len(arm_names)):
        for c_i in range(len(eval_cols)):
            txt_c = "#0d1117" if mat_norm[r_i, c_i] > 0.62 else "#e6edf3"
            ax.text(c_i, r_i, f"{mat[r_i, c_i]:.3f}", ha="center", va="center", color=txt_c, fontsize=8.0, fontweight="bold")
    ax.set_xticks(np.arange(len(eval_cols)))
    ax.set_xticklabels(col_lbls, fontsize=8.2)
    ax.set_yticks(np.arange(len(arm_names)))
    ax.set_yticklabels([l.replace("\n", " ") for l in labels], fontsize=8.2)
    ax.set_title("D. Cross-Renderer & Cross-Backbone Novelty Matrix", fontweight="bold")

    # Panel E: Late-Horizon Novelty Retention (T=260 vs T=1300 on Z-Score DINOv2 & CLIP)
    ax = axes[1, 1]
    w2 = 0.25
    tr_cz = [agg[nm]["train_nov_clip_zgray"]["mean"] for nm in arm_names]
    lt_cz = [agg[nm]["late_nov_clip_zgray"]["mean"] for nm in arm_names]
    tr_dz = [agg[nm]["train_nov_dino_zgray"]["mean"] for nm in arm_names]
    lt_dz = [agg[nm]["late_nov_dino_zgray"]["mean"] for nm in arm_names]
    ax.bar(x - 1.5*w2, tr_cz, width=w2, color="#bc8cff", alpha=0.85, label="CLIP-Z @T260")
    ax.bar(x - 0.5*w2, lt_cz, width=w2, color="#8957e5", alpha=0.85, label="CLIP-Z @T1300")
    ax.bar(x + 0.5*w2, tr_dz, width=w2, color="#56d364", alpha=0.85, label="DINO-Z @T260")
    ax.bar(x + 1.5*w2, lt_dz, width=w2, color="#238636", alpha=0.85, label="DINO-Z @T1300")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Invariant Novelty Score")
    ax.set_title("E. Transient Firework Check: Train vs. 5× Late Novelty", fontweight="bold")
    ax.grid(axis="y", alpha=0.35)
    ax.legend(fontsize=7.6, ncol=2, loc="upper right", frameon=False)

    # Panel F: Inter-Seed Morphological Diversity vs Basin Survival Rate
    ax = axes[1, 2]
    for i, nm in enumerate(arm_names):
        bs = agg[nm]["basin_survival_rate"]["mean"]
        dv = diversity[nm]["dino_256_diversity"]
        ood_m = agg[nm]["ood_composite"]["mean"]
        ax.scatter(bs, dv, s=180 + 500 * ood_m, color=colors[i], alpha=0.88, edgecolors="#ffffff", linewidths=1.2)
        ax.annotate(
            labels[i].replace("\n", " ") + f"\n(OOD={ood_m:.2f})",
            (bs, dv), xytext=(8, 4), textcoords="offset points", fontsize=8.0, color="#e6edf3"
        )
    ax.set_xlim(-0.08, 1.18)
    ax.set_xlabel("4-Seed Basin Survival Rate @ 256×256 (AG ≥ 0.20)")
    ax.set_ylabel("Inter-Seed Morphological Diversity (DINOv2 Cos Dist)")
    ax.set_title("F. Reliability vs. Morphological Diversity (Size = OOD)", fontweight="bold")
    ax.grid(alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(f"{OUT_DIR}/fig7_renderer_backbone_ablation.png", dpi=180)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 8: Visual Filmstrip Audit (Own Training Best Champion per Arm)
    #   Columns: t=80, t=260, t=520, t=1300 (HSV flow), t=1300 (Z-Score Gray), 256x256 Zoom (HSV)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(len(ARMS), 6, figsize=(16.0, 15.8), dpi=170)
    fig.suptitle(
        "Experiment 4 Visual Audit: Best Training-Objective Champion per Arm (Closing Hue & Luminance Loopholes)",
        fontsize=13.5, fontweight="bold", y=0.992
    )
    col_titles = [
        "t = 80 (HSV)",
        "t = 260 (Train End)",
        "t = 520 (2× Horizon)",
        "t = 1300 (5× Horizon)",
        "t = 1300 (Z-Score Gray)",
        "256×256 Scale (HSV)",
    ]
    for r_i, arm in enumerate(ARMS):
        nm = arm["name"]
        idx = best_idx_per_arm[nm]
        rec = records[idx]
        frames = [
            visuals["film_hsv"][idx, 0],
            visuals["film_hsv"][idx, 1],
            visuals["film_hsv"][idx, 2],
            visuals["film_hsv"][idx, 4],
            visuals["film_zgray"][idx, 4],
            visuals["scale2x_hsv"][idx],
        ]
        for c_i in range(6):
            ax = axes[r_i, c_i]
            ax.imshow(frames[c_i], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_edgecolor(arm["color"] if c_i == 0 else "#30363d")
                spn.set_linewidth(2.0 if c_i == 0 else 0.7)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=9.8, fontweight="bold", pad=6)
            if c_i == 0:
                ax.set_ylabel(
                    f"{arm['label'].replace(chr(10), ' ')}\nOOD={rec['ood_composite']:.3f}\nRep={rec['self_repair']:.2f} CV={rec['cv_1300']:.2f}",
                    fontsize=8.6, fontweight="bold", color=arm["color"], rotation=0, labelpad=64, va="center"
                )
    plt.tight_layout(rect=[0.06, 0, 1, 0.978])
    plt.savefig(f"{OUT_DIR}/fig8_ablation_filmstrips.png", dpi=170)
    plt.close(fig)
    print(f"[Exp 4] Finished in {time.time()-t0:.1f}s. Saved summary & fig7–fig8 to {OUT_DIR}.", flush=True)


if __name__ == "__main__":
    run_experiment_4()
