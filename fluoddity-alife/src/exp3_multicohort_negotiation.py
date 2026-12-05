"""
Experiment 3: Multi-Cohort Vector Negotiation & Co-Evolution.

Tests whether destructive vector-trail interference enables two distinct particle cohorts
sharing a single physical medium to spontaneously negotiate spatial lanes, territorial
boundaries, and counter-flowing dipole vortices — compared against:
  - Scalar-Shared (constructive scalar medium, exact paired genomes)
  - Vector-Isolated (non-interacting null baseline, exact same genomes on separate trails)

Part 3A: 48 paired random cohort pairs x 2 seeds x 3 conditions = 288 GPU runs (192x192, 65,536 particles)
Part 3B: Co-evolution of (Genome A, Genome B) pairs under Vector-Shared vs. Scalar-Shared
         (3 seeds each, 32 gens x 20 pop = 3,840 rollouts), rendered at 256x256 with dual-cohort colors.

Saves exp3_summary.json and fig6_multicohort_negotiation.png.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

import fluoddity_engine as fe


OUT_DIR = "/content/fluoddity_out"
os.makedirs(OUT_DIR, exist_ok=True)


@torch.no_grad()
def compute_cohort_metrics(
    rhoA: torch.Tensor, velA: torch.Tensor,
    rhoB: torch.Tensor, velB: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    eps = 1e-6
    # 1. Spatial Segregation Index in [0, 1]: <|rhoA - rhoB|> / <rhoA + rhoB>
    seg = (rhoA - rhoB).abs().mean(dim=(1, 2, 3)) / (rhoA + rhoB).mean(dim=(1, 2, 3)).clamp(min=eps)

    # 2. Mesoscale Segregation (fraction of (rhoA - rhoB) power in mesoscale band vs giant DC half-planes)
    diff_f = (rhoA - rhoB)[:, 0]
    B, H, W = diff_f.shape
    diff_c = diff_f - diff_f.mean(dim=(1, 2), keepdim=True)
    fft = torch.fft.rfft2(diff_c)
    psd = fft.real ** 2 + fft.imag ** 2
    ky = torch.fft.fftfreq(H, device=rhoA.device) * H
    kx = torch.fft.rfftfreq(W, device=rhoA.device) * W
    KY, KX = torch.meshgrid(ky, kx, indexing="ij")
    K = torch.sqrt(KX * KX + KY * KY)
    p_tot = psd[:, K >= 0.5].sum(dim=-1).clamp(min=eps)
    seg_meso = psd[:, (K >= 2.5) & (K <= float(H) / 5.0)].sum(dim=-1) / p_tot

    # 3. Cross-cohort velocity alignment in [-1, 1]
    uAx = velA[:, 0] / (rhoA[:, 0] + 0.25)
    uAy = velA[:, 1] / (rhoA[:, 0] + 0.25)
    uBx = velB[:, 0] / (rhoB[:, 0] + 0.25)
    uBy = velB[:, 1] / (rhoB[:, 0] + 0.25)
    dot = (uAx * uBx + uAy * uBy).mean(dim=(1, 2))
    nA = torch.sqrt((uAx * uAx + uAy * uAy).mean(dim=(1, 2)).clamp(min=eps))
    nB = torch.sqrt((uBx * uBx + uBy * uBy).mean(dim=(1, 2)).clamp(min=eps))
    cross_align = (dot / (nA * nB + eps)).clamp(-1.0, 1.0)

    # 4. Combined total vorticity & interface shear vorticity
    rhoT = 0.5 * (rhoA + rhoB)
    velT = 0.5 * (velA + velB)
    spT = fe.compute_snapshot_physics(rhoT, velT)
    spA = fe.compute_snapshot_physics(rhoA, velA)
    spB = fe.compute_snapshot_physics(rhoB, velB)

    # Interface weight w = rhoA * rhoB (where the two cohorts actively meet)
    uTx = velT[:, 0] / (rhoT[:, 0] + 0.25)
    uTy = velT[:, 1] / (rhoT[:, 0] + 0.25)
    omT = 0.5 * (torch.roll(uTy, -1, dims=-1) - torch.roll(uTy, 1, dims=-1)) - 0.5 * (torch.roll(uTx, -1, dims=-2) - torch.roll(uTx, 1, dims=-2))
    w_if = (rhoA[:, 0] * rhoB[:, 0]).clamp(min=0.0)
    if_enst = ((omT * omT) * w_if).sum(dim=(1, 2)) / w_if.sum(dim=(1, 2)).clamp(min=eps)

    return {
        "segregation": seg,
        "seg_meso": seg_meso,
        "cross_align": cross_align,
        "abs_cross_align": cross_align.abs(),
        "total_enstrophy": spT["enstrophy"],
        "total_rot_frac": spT["rot_frac"],
        "total_sflow": spT["structured_flow"],
        "interface_enstrophy": if_enst,
        "mean_cohort_enstrophy": 0.5 * (spA["enstrophy"] + spB["enstrophy"]),
        "mean_cohort_cv": 0.5 * (spA["density_cv"] + spB["density_cv"]),
    }


def render_dual_cohort_rgb(rhoA: torch.Tensor, rhoB: torch.Tensor) -> np.ndarray:
    """
    Render Cohort A (warm amber-coral) vs Cohort B (luminous cyan-blue) on dark obsidian.
    Input (1, 1, H, W) each -> uint8 (H, W, 3).
    """
    a = torch.tanh(0.45 * rhoA[0, 0]).cpu().numpy()
    b = torch.tanh(0.45 * rhoB[0, 0]).cpu().numpy()
    r = np.clip(0.05 + 0.95 * a + 0.12 * b, 0.0, 1.0)
    g = np.clip(0.06 + 0.45 * a + 0.72 * b, 0.0, 1.0)
    bl = np.clip(0.09 + 0.10 * a + 0.95 * b, 0.0, 1.0)
    return (np.stack([r, g, bl], axis=-1) * 255).astype(np.uint8)


def run_experiment_3():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print(f"[Exp 3] Multi-Cohort Vector Negotiation on {device}", flush=True)

    # -----------------------------------------------------------------------
    # Part 3A: 48 Random Paired Cohort Encounters x 2 Seeds x 3 Conditions
    # -----------------------------------------------------------------------
    n_pairs = 48
    n_seeds = 2
    batch_size = 12
    H, W = 192, 192
    N_per = 18432  # 36,864 total particles = 1.0 / cell

    gA = fe.sample_random_genomes(n_pairs, "vector_dir", device, seed=30301)
    gB = fe.sample_random_genomes(n_pairs, "vector_dir", device, seed=30302)

    conditions = [
        ("vector_shared", "vector_dir", True),
        ("scalar_shared", "scalar_grad", True),
        ("vector_isolated", "vector_dir", False),
    ]
    mkeys = [
        "segregation", "seg_meso", "cross_align", "abs_cross_align",
        "total_enstrophy", "total_rot_frac", "total_sflow",
        "interface_enstrophy", "mean_cohort_enstrophy", "mean_cohort_cv",
        "dyn_persist_total",
    ]
    raw_3a = {c[0]: {k: np.zeros((n_pairs, n_seeds), dtype=np.float32) for k in mkeys} for c in conditions}

    for cname, mode, shared in conditions:
        t_c = time.time()
        for s_i in range(n_seeds):
            sd = 5000 + s_i * 333
            for b0 in range(0, n_pairs, batch_size):
                b1 = min(n_pairs, b0 + batch_size)
                sim = fe.MultiCohortFluodditySim(
                    b1 - b0, N_per, H, W, mode, gA[b0:b1], gB[b0:b1], shared, device, seed=sd + b0
                )
                sim.step(260)
                rhosT, velsT = [], []
                snap_ms = []
                for k_s in range(5):
                    rA, vA, rB, vB = sim.cohort_fields(blur_passes=1)
                    rhosT.append(0.5 * (rA + rB))
                    velsT.append(0.5 * (vA + vB))
                    if k_s >= 2:
                        snap_ms.append(compute_cohort_metrics(rA, vA, rB, vB))
                    if k_s < 4:
                        sim.step(30)
                tp = fe.compute_temporal_physics(rhosT, velsT)
                avg_m = {k: torch.stack([d[k] for d in snap_ms], dim=0).mean(dim=0) for k in snap_ms[0]}
                avg_m["dyn_persist_total"] = tp["dynamic_persistence"]
                for k in mkeys:
                    raw_3a[cname][k][b0:b1, s_i] = avg_m[k].cpu().numpy()
        print(
            f"  [3A {cname:15s}] {time.time()-t_c:.1f}s | "
            f"seg={raw_3a[cname]['segregation'].mean():.3f} "
            f"enst={raw_3a[cname]['total_enstrophy'].mean():.4f} "
            f"if_enst={raw_3a[cname]['interface_enstrophy'].mean():.4f} "
            f"rot={raw_3a[cname]['total_rot_frac'].mean():.3f} "
            f"cross_al={raw_3a[cname]['cross_align'].mean():+.3f}",
            flush=True,
        )

    # Paired stats for Part 3A
    stats_3a = {}
    for cname in ("vector_shared", "scalar_shared", "vector_isolated"):
        stats_3a[cname] = {
            k: {
                "mean": float(raw_3a[cname][k].mean(axis=1).mean()),
                "std": float(raw_3a[cname][k].mean(axis=1).std()),
                "p90": float(np.percentile(raw_3a[cname][k].mean(axis=1), 90)),
            }
            for k in mkeys
        }

    paired_3a = {}
    for pname, c1, c2 in (
        ("vector_shared_vs_scalar_shared", "vector_shared", "scalar_shared"),
        ("vector_shared_vs_vector_isolated", "vector_shared", "vector_isolated"),
    ):
        paired_3a[pname] = {}
        for k in ("segregation", "total_enstrophy", "interface_enstrophy", "total_rot_frac", "total_sflow", "abs_cross_align", "dyn_persist_total"):
            a = raw_3a[c1][k].mean(axis=1)
            b = raw_3a[c2][k].mean(axis=1)
            _, pw = stats.wilcoxon(a, b)
            paired_3a[pname][k] = {
                "mean_A": float(a.mean()),
                "mean_B": float(b.mean()),
                "ratio": float(a.mean() / max(b.mean(), 1e-8)),
                "p_wilcoxon": float(pw),
                "win_pct": float(100.0 * (a > b).mean()),
            }

    # -----------------------------------------------------------------------
    # Part 3B: Co-Evolution of Negotiating Cohorts (Vector-Shared vs Scalar-Shared)
    # -----------------------------------------------------------------------
    print("[Exp 3B] Co-evolving 2-cohort negotiating pairs (Vector-Shared vs Scalar-Shared)...", flush=True)
    D = fe.genome_dim("vector_dir")
    D2 = 2 * D

    def centered_ranks(x):
        order = torch.argsort(x)
        r = torch.empty_like(x)
        r[order] = torch.linspace(-0.5, 0.5, x.numel(), device=x.device)
        return r

    @torch.no_grad()
    def eval_pair_batch(pop_2d: torch.Tensor, mode: str, seed: int, H_e=128, W_e=128, N_e=8192):
        B = pop_2d.shape[0]
        g_a = pop_2d[:, :D]
        g_b = pop_2d[:, D:]
        sim = fe.MultiCohortFluodditySim(B, N_e, H_e, W_e, mode, g_a, g_b, True, device, seed=seed)
        sim.step(140)
        rhosA, velsA, rhosB, velsB = [], [], [], []
        ms = []
        for k_s in range(5):
            rA, vA, rB, vB = sim.cohort_fields(blur_passes=1)
            rhosA.append(rA); velsA.append(vA)
            rhosB.append(rB); velsB.append(vB)
            if k_s >= 2:
                ms.append(compute_cohort_metrics(rA, vA, rB, vB))
            if k_s < 4:
                sim.step(30)
        avg_m = {k: torch.stack([d[k] for d in ms], dim=0).mean(dim=0) for k in ms[0]}
        tpA = fe.compute_temporal_physics(rhosA, velsA)
        tpB = fe.compute_temporal_physics(rhosB, velsB)

        # Negotiation Fitness:
        # Both cohorts stay dynamically alive (not frozen, not white noise),
        # form mesoscale braided territories (seg * seg_meso), AND generate rich interface vorticity!
        c_seg = (avg_m["segregation"].clamp(1e-4, 0.95) * avg_m["seg_meso"].clamp(min=1e-4))
        c_vort = torch.tanh(torch.sqrt(avg_m["interface_enstrophy"].clamp(min=0.0)) * 2.2).clamp(min=1e-4)
        c_dyn = (
            torch.sqrt(tpA["dynamic_persistence"].clamp(min=1e-4) * tpB["dynamic_persistence"].clamp(min=1e-4))
            * torch.sqrt(tpA["v_persist"].clamp(min=1e-4) * tpB["v_persist"].clamp(min=1e-4))
        )
        c_flow = torch.tanh(avg_m["total_sflow"] * 2.5).clamp(min=1e-4)
        fit = (c_seg * c_vort * c_dyn * c_flow) ** 0.25
        return fit, avg_m

    coevo_results = {}
    coevo_imgs = {}

    for mode_name, mode in (("vector_shared", "vector_dir"), ("scalar_shared", "scalar_grad")):
        seed_records = []
        best_overall_score = -1.0
        best_overall_g = None
        for s_i in range(3):
            g_rng = torch.Generator(device=device)
            g_rng.manual_seed(8080 + s_i * 71)
            mu = torch.randn((D2,), generator=g_rng, device=device) * 0.65
            m_b = torch.zeros_like(mu)
            v_b = torch.zeros_like(mu)
            pop_sz = 20
            half = pop_sz // 2
            sigma = 0.24
            lr = 0.14
            best_g = mu.clone()
            best_v = -1.0

            for gen in range(32):
                eps = torch.randn((half, D2), generator=g_rng, device=device)
                eps_f = torch.cat([eps, -eps], dim=0)
                pop = mu.unsqueeze(0) + sigma * eps_f
                fit, _ = eval_pair_batch(pop, mode, seed=7000 + s_i * 500 + gen * 19)
                w = centered_ranks(fit)
                grad = (w.unsqueeze(1) * eps_f).mean(dim=0) / sigma
                m_b = 0.8 * m_b + 0.2 * grad
                v_b = 0.99 * v_b + 0.01 * (grad * grad)
                mu = (mu + lr * (m_b / (1 - 0.8 ** (gen + 1))) / (torch.sqrt(v_b / (1 - 0.99 ** (gen + 1))) + 1e-6)) * 0.995
                if (gen + 1) % 8 == 0 or gen == 31:
                    print(f"    [3B {mode_name} s={s_i} gen {gen+1:2d}/32] fit_mean={fit.mean():.4f} max={fit.max():.4f}", flush=True)
                    top_i = int(torch.argmax(fit).item())
                    cands = torch.stack([mu, pop[top_i]], dim=0)
                    fv, _ = eval_pair_batch(cands, mode, seed=9911 + s_i)
                    for idx_c in range(2):
                        if float(fv[idx_c]) > best_v:
                            best_v = float(fv[idx_c])
                            best_g = cands[idx_c].clone()

            # Evaluate best pair at high-res 256x256 (32,768 per cohort = 65,536 total)
            sim_hi = fe.MultiCohortFluodditySim(
                1, 32768, 256, 256, mode,
                best_g[:D].unsqueeze(0), best_g[D:].unsqueeze(0),
                True, device, seed=4242 + s_i
            )
            sim_hi.step(400)
            rA, vA, rB, vB = sim_hi.cohort_fields(blur_passes=1)
            m_hi = compute_cohort_metrics(rA, vA, rB, vB)
            rec = {
                "seed": s_i,
                "train_fitness": float(best_v),
                "hi_segregation": float(m_hi["segregation"][0]),
                "hi_seg_meso": float(m_hi["seg_meso"][0]),
                "hi_interface_enstrophy": float(m_hi["interface_enstrophy"][0]),
                "hi_total_enstrophy": float(m_hi["total_enstrophy"][0]),
                "hi_rot_frac": float(m_hi["total_rot_frac"][0]),
                "hi_cross_align": float(m_hi["cross_align"][0]),
                "hi_sflow": float(m_hi["total_sflow"][0]),
            }
            seed_records.append(rec)
            print(
                f"  [3B {mode_name:13s} s={s_i}] fit={best_v:.3f} | "
                f"seg={rec['hi_segregation']:.3f} if_enst={rec['hi_interface_enstrophy']:.4f} "
                f"rot={rec['hi_rot_frac']:.3f} cross_al={rec['hi_cross_align']:+.3f}",
                flush=True,
            )
            if best_v > best_overall_score:
                best_overall_score = best_v
                best_overall_g = best_g.clone()

        coevo_results[mode_name] = seed_records

        # Capture 3-frame temporal sequence at 256x256 for the winning co-evolved pair!
        sim_v = fe.MultiCohortFluodditySim(
            1, 32768, 256, 256, mode,
            best_overall_g[:D].unsqueeze(0), best_overall_g[D:].unsqueeze(0),
            True, device, seed=55555
        )
        snaps = []
        for dt_s in (160, 160, 180):
            sim_v.step(dt_s)
            rA, _, rB, _ = sim_v.cohort_fields(blur_passes=1)
            snaps.append(render_dual_cohort_rgb(rA, rB))
        coevo_imgs[mode_name] = snaps

    summary = {
        "part_3a_stats": stats_3a,
        "part_3a_paired": paired_3a,
        "part_3b_coevo": coevo_results,
        "elapsed_sec": float(time.time() - t0),
    }
    with open(f"{OUT_DIR}/exp3_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # -----------------------------------------------------------------------
    # Figure 6: Multi-Cohort Negotiation (Top: 3A Quantitative; Bottom: 3B Visuals)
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
        "font.size": 9.5,
    })

    fig = plt.figure(figsize=(16, 11.5), dpi=170)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.15, 1.0, 1.0], hspace=0.35, wspace=0.22)
    fig.suptitle(
        "Experiment 3: Multi-Cohort Vector Negotiation — Destructive Interference vs. Scalar Addition (65,536 Particles)",
        fontsize=13.5, fontweight="bold", y=0.98
    )

    c_order = ["vector_shared", "scalar_shared", "vector_isolated"]
    c_labels = ["Vector-Shared\n(Destructive)", "Scalar-Shared\n(Constructive)", "Vector-Isolated\n(Null Control)"]
    c_cols = ["#3fb950", "#f0883e", "#8b949e"]

    top_panels = [
        ("segregation", "3A: Spatial Territorial Segregation\n⟨|ρ_A − ρ_B|⟩ / ⟨ρ_A + ρ_B⟩"),
        ("interface_enstrophy", "3A: Interface Vorticity ⟨ω²⟩\n(Shear Turbulence Where Cohorts Meet)"),
        ("total_rot_frac", "3A: Rotational Fraction ω²/(ω²+(∇·U)²)\n(Vortical Negotiation vs. Sink Collapse)"),
    ]
    for idx_p, (mk, title) in enumerate(top_panels):
        ax = fig.add_subplot(gs[0, idx_p])
        data = [raw_3a[c][mk].mean(axis=1) for c in c_order]
        bp = ax.boxplot(
            data, positions=range(3), widths=0.5, patch_artist=True, showfliers=False,
            medianprops=dict(color="#ffffff", lw=2.0),
            whiskerprops=dict(color="#8b949e"), capprops=dict(color="#8b949e"),
        )
        for patch, col in zip(bp["boxes"], c_cols):
            patch.set_facecolor(col); patch.set_alpha(0.45); patch.set_edgecolor(col); patch.set_lw(1.5)
        rng = np.random.default_rng(19)
        for j, (d, col) in enumerate(zip(data, c_cols)):
            ax.scatter(j + rng.uniform(-0.15, 0.15, len(d)), d, s=16, color=col, alpha=0.7)
            ax.scatter([j], [np.mean(d)], s=55, marker="D", color="#ffffff", edgecolors=col, zorder=5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(c_labels, fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        p_vs = paired_3a["vector_shared_vs_scalar_shared"][mk]["p_wilcoxon"]
        r_vs = paired_3a["vector_shared_vs_scalar_shared"][mk]["ratio"]
        p_vi = paired_3a["vector_shared_vs_vector_isolated"][mk]["p_wilcoxon"]
        ax.text(
            0.03, 0.96, f"Vec/Sca: {r_vs:.2f}× (p={p_vs:.1e})\nvs Iso: p={p_vi:.1e}",
            transform=ax.transAxes, va="top", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0d1117", edgecolor="#30363d", alpha=0.88),
        )

    # Bottom 2 rows: 256x256 Co-Evolved Dual-Cohort Visuals (Amber = Cohort A, Cyan = Cohort B)
    t_labels = ["t = 160 (Early Contact)", "t = 320 (Negotiated Pattern)", "t = 500 (Sustained Ecology)"]
    for r_idx, (mname, rlbl, rcol) in enumerate((
        ("vector_shared", "3B Co-Evolved:\nVector-Shared\n(Amber A vs Cyan B)", "#3fb950"),
        ("scalar_shared", "3B Co-Evolved:\nScalar-Shared\n(Amber A vs Cyan B)", "#f0883e"),
    )):
        best_rec = max(coevo_results[mname], key=lambda x: x["train_fitness"])
        for c_idx in range(3):
            ax = fig.add_subplot(gs[r_idx + 1, c_idx])
            ax.imshow(coevo_imgs[mname][c_idx])
            ax.set_xticks([]); ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(t_labels[c_idx], fontsize=10, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(
                    f"{rlbl}\nseg={best_rec['hi_segregation']:.2f} | rot={best_rec['hi_rot_frac']:.2f}",
                    fontsize=9, fontweight="bold", color=rcol, labelpad=8
                )

    plt.savefig(f"{OUT_DIR}/fig6_multicohort_negotiation.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"[Exp 3] COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    run_experiment_3()
