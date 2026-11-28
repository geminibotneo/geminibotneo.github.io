"""
Spatial Biomes & Parapatric Speciation Lab for Flow Lenia.

Runs two controlled, strictly mass-conserving experiments:
1. Niche Partitioning (6 species, 2-Biome Reef/Abyss vs. Uniform Control):
   Tests whether contrasting physical biomes (low-theta_a viscous Reef vs.
   high-theta_a open Abyss + subtle channel affinity gradient) produce spatial
   niche segregation and higher biodiversity than a uniform world.
2. Parapatric Speciation (Single ancestral clone + coherent patch mutations):
   Starts from 12 genetically identical clones across both biomes and tracks
   whether West Reef and East Abyss diverge into distinct regions of 12-D
   genome space (measured via inter-biome genome distance and F_ST ratio,
   visualized by PCA-to-RGB genome coloring).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from engine import FlowLenia, FlowLeniaConfig
from experiment import render_frame, make_contact_sheet
from tournament import seed_angled_dipole


def build_two_biome_fields(H: int, W: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Create smooth periodic West-vs-East biome fields on an (H, W) torus.

    West half (x in [0, W/2)): 'Sunlit Reef'
      - Low theta_a (~0.75): strong crowding repulsion -> favors spread/territorial forms
      - Lower mobility dt_mult (~0.68)
      - Subtle environmental preference for Ch 0 & Ch 1
    East half (x in [W/2, W)): 'Abyssal Open'
      - High theta_a (~2.65): high packing tolerance -> favors dense ballistic gliders
      - Higher mobility dt_mult (~1.18)
      - Subtle environmental preference for Ch 2

    Returns (biome_t, theta_a_field, dt_field, env_affinity), where biome_t in [0, 1]
    is 0 in the Reef core and 1 in the Abyss core.
    """
    xs = np.linspace(0.0, 2.0 * np.pi, W, endpoint=False)
    # Smooth flat-topped transition: sin(xs) is +1 in West (0..pi), -1 in East (pi..2pi)
    s = np.tanh(2.4 * np.sin(xs))  # +1 in Reef (West), -1 in Abyss (East)
    biome_t = 0.5 * (1.0 - s)      # 0 = Reef (West), 1 = Abyss (East)

    theta_a_1d = 0.75 + 1.90 * biome_t
    dt_1d = 0.68 + 0.50 * biome_t

    theta_a_field = np.broadcast_to(theta_a_1d[None, :], (H, W)).copy()
    dt_field = np.broadcast_to(dt_1d[None, :], (H, W)).copy()

    # Gentle chemical niche potential (small enough not to trap matter like a wall,
    # strong enough to create ecological selection pressure across channels)
    env = np.zeros((H, W, 3), dtype=np.float64)
    env[:, :, 0] = (0.14 * s)[None, :]
    env[:, :, 1] = (0.04 * s)[None, :]
    env[:, :, 2] = (-0.16 * s)[None, :]

    return np.broadcast_to(biome_t[None, :], (H, W)).copy(), theta_a_field, dt_field, env


def js_divergence_bits(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits in [0, 1]."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.sum() <= 0 or q.sum() <= 0:
        return 0.0
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 1e-12
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def effective_species(shares: np.ndarray) -> float:
    """Hill number N1 = exp(Shannon entropy) of species mass distribution."""
    s = shares[shares > 1e-12]
    if s.size == 0:
        return 0.0
    s = s / s.sum()
    return float(np.exp(-np.sum(s * np.log(s))))


def overlay_biome_backdrop(img: Image.Image, biome_t: np.ndarray | None, scale: int = 2) -> Image.Image:
    """Add subtle Reef/Abyss tinting to empty space + crisp midline divider."""
    arr = np.asarray(img, dtype=np.float32)
    H_img, W_img, _ = arr.shape
    if biome_t is not None:
        bt = np.repeat(np.repeat(biome_t, scale, axis=0), scale, axis=1)
        # Empty-space factor: apply tint mainly where pixels are dark
        lum = arr.max(axis=2) / 255.0
        bg_w = np.clip(1.0 - lum * 2.2, 0.0, 1.0)
        # Reef (bt=0): warm teal-slate (14, 34, 38); Abyss (bt=1): deep indigo (12, 14, 36)
        reef = np.array([18.0, 42.0, 44.0], dtype=np.float32)
        abyss = np.array([14.0, 14.0, 38.0], dtype=np.float32)
        tint = (1.0 - bt[:, :, None]) * reef + bt[:, :, None] * abyss
        arr = np.clip(arr + bg_w[:, :, None] * (tint - 6.0), 0, 255)

    out = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(out)
    mid_x = W_img // 2
    if biome_t is not None:
        for y in range(0, H_img, 10):
            draw.line([(mid_x, y), (mid_x, min(H_img - 1, y + 4))], fill=(120, 150, 175), width=1)
        draw.text((8, 6), "REEF (low theta_a)", fill=(130, 220, 210))
        draw.text((mid_x + 8, 6), "ABYSS (high theta_a)", fill=(150, 165, 245))
    else:
        draw.text((8, 6), "UNIFORM CONTROL", fill=(180, 185, 200))
    return out


def render_genome_pca_frame(
    sim: FlowLenia,
    pca_mean: np.ndarray,
    pca_basis: np.ndarray,
    pca_scale: np.ndarray,
    biome_t: np.ndarray | None,
    scale: int = 2,
) -> Image.Image:
    """Color organisms by the top-3 principal components of their 12-D genome P(y, x)."""
    A_sum = sim.A.sum(axis=2)
    intensity = np.clip(A_sum / (np.percentile(A_sum[A_sum > 0.03], 96) + 1e-6) if np.any(A_sum > 0.03) else A_sum, 0.0, 1.0)
    proj = (sim.P - pca_mean[None, None, :]) @ pca_basis.T  # (H, W, 3)
    norm_proj = 0.5 + 0.45 * np.tanh(proj / (pca_scale[None, None, :] + 1e-6))  # in (0.05, 0.95)

    # Vivid perceptual palette from 3 orthogonal PCA axes
    # Axis 0: cyan <-> coral, Axis 1: lime <-> violet, Axis 2: brightness/gold tint
    c0, c1, c2 = norm_proj[:, :, 0], norm_proj[:, :, 1], norm_proj[:, :, 2]
    r = np.clip(0.18 + 0.82 * c0 + 0.25 * (c2 - 0.5), 0.05, 1.0)
    g = np.clip(0.18 + 0.78 * c1 + 0.20 * (1.0 - c0), 0.05, 1.0)
    b = np.clip(0.22 + 0.78 * (1.0 - c0) + 0.30 * (1.0 - c1), 0.05, 1.0)

    rgb = np.stack([r, g, b], axis=-1)
    bright = np.power(intensity, 0.72)[:, :, None]
    img_arr = np.clip(6.0 + 249.0 * bright * rgb, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_arr, mode="RGB")
    if scale != 1:
        img = img.resize((sim.W * scale, sim.H * scale), Image.Resampling.NEAREST)
    return overlay_biome_backdrop(img, biome_t, scale=scale)


def run_niche_experiment(out_dir: Path, steps: int = 1000, dt: float = 1.6, seed: int = 2026) -> dict:
    """Experiment 1: 6 species in 2-Biome Reef/Abyss vs. Uniform Control."""
    gliders = json.loads((out_dir / "gliders.json").read_text())[:6]
    H, W = 160, 160
    biome_t, theta_f, dt_f, env_f = build_two_biome_fields(H, W)

    results = {}
    for label, use_biomes in [("biomes", True), ("uniform", False)]:
        cfg = FlowLeniaConfig(
            height=H,
            width=W,
            channels=3,
            base_radius=12,
            dt=dt,
            theta_a=1.6,
            n_repulsion=2.0,
            spread_s=0.65,
            max_step=2.5,
            mixing_mode="stochastic",
            mutation_rate=0.0,
            seed=seed,
        )
        sim = FlowLenia(cfg)
        if use_biomes:
            sim.theta_a_field = theta_f
            sim.dt_field = dt_f
            sim.env_affinity = env_f

        rng = np.random.default_rng(seed + 101)
        # Seed 1 copy of each of the 6 species symmetrically in West (x~40) and East (x~120)
        for sp in range(len(gliders)):
            cy = int(round((sp + 0.5) * (H / len(gliders))))
            genome = np.array(gliders[sp]["genome"], dtype=np.float64)
            ang_w = float(rng.uniform(0, 2 * np.pi))
            ang_e = float(rng.uniform(0, 2 * np.pi))
            cx_w = 24 + (sp % 2) * 30
            cx_e = 104 + (sp % 2) * 30
            seed_angled_dipole(sim, cy, cx_w, ang_w, genome, species_idx=sp)
            seed_angled_dipole(sim, cy, cx_e, ang_e, genome, species_idx=sp)

        initial_mass = float(sim.A.sum())
        t0 = time.perf_counter()
        snap_steps = {0, 200, 500, 750, steps}
        snaps = []
        gif_frames = []
        history = []

        west_mask = np.zeros((H, W), dtype=bool)
        west_mask[:, : W // 2] = True
        east_mask = ~west_mask

        for s in range(steps + 1):
            if s in snap_steps:
                base_img = render_frame(sim, mode="hybrid", scale=2)
                snaps.append((s, overlay_biome_backdrop(base_img, biome_t if use_biomes else None, scale=2)))
            if use_biomes and s % 15 == 0:
                base_img = render_frame(sim, mode="hybrid", scale=2)
                gif_frames.append(overlay_biome_backdrop(base_img, biome_t, scale=2))
            if s % 200 == 0 or s == steps:
                A_sum = sim.A.sum(axis=2)
                total = np.array([float(A_sum[sim.species_id == sp].sum()) for sp in range(len(gliders))])
                west = np.array([float(A_sum[(sim.species_id == sp) & west_mask].sum()) for sp in range(len(gliders))])
                east = np.array([float(A_sum[(sim.species_id == sp) & east_mask].sum()) for sp in range(len(gliders))])
                jsd = js_divergence_bits(west, east)
                eff_sp = effective_species(total)
                west_mass_frac = float(A_sum[west_mask].sum() / (A_sum.sum() + 1e-12))
                rec = {
                    "step": s,
                    "rel_mass_drift": abs(float(A_sum.sum()) - initial_mass) / initial_mass,
                    "west_mass_frac": round(west_mass_frac, 4),
                    "js_segregation_bits": round(jsd, 4),
                    "effective_species": round(eff_sp, 3),
                    "west_shares": {f"sp{i}": round(float(west[i] / (west.sum() + 1e-12)), 3) for i in range(len(gliders))},
                    "east_shares": {f"sp{i}": round(float(east[i] / (east.sum() + 1e-12)), 3) for i in range(len(gliders))},
                    "total_shares": {f"sp{i}": round(float(total[i] / (total.sum() + 1e-12)), 3) for i in range(len(gliders))},
                }
                history.append(rec)
                print(
                    f"[niche:{label:7s}] step={s:4d} drift={rec['rel_mass_drift']:.2e} "
                    f"west_m={west_mass_frac:.2f} JSD={jsd:.3f}bits eff_sp={eff_sp:.2f} "
                    f"W_top=sp{int(np.argmax(west))}({west.max()/(west.sum()+1e-12):.2f}) "
                    f"E_top=sp{int(np.argmax(east))}({east.max()/(east.sum()+1e-12):.2f})"
                )
            if s < steps:
                sim.step()

        elapsed = time.perf_counter() - t0
        if use_biomes:
            make_contact_sheet(snaps, cols=5).save(out_dir / "biome_niche_sheet.png")
            final_img = overlay_biome_backdrop(render_frame(sim, mode="hybrid", scale=3), biome_t, scale=3)
            final_img.save(out_dir / "biome_niche_final.png")
            gif_frames[0].save(
                out_dir / "biome_niche.gif",
                save_all=True,
                append_images=gif_frames[1:],
                duration=80,
                loop=0,
                optimize=True,
            )
        else:
            final_img = overlay_biome_backdrop(render_frame(sim, mode="hybrid", scale=3), None, scale=3)
            final_img.save(out_dir / "biome_niche_control_final.png")

        results[label] = {
            "elapsed_sec": round(elapsed, 2),
            "ms_per_step": round(1000.0 * elapsed / steps, 2),
            "history": history,
            "final": history[-1],
        }
    return results


def genome_biome_stats(sim: FlowLenia) -> dict[str, float]:
    """Compute West vs. East mass-weighted genome divergence and F_ST speciation ratio."""
    A_sum = sim.A.sum(axis=2)
    W = sim.W
    west_m = (A_sum > 0.04) & (np.arange(W)[None, :] < W // 2)
    east_m = (A_sum > 0.04) & (np.arange(W)[None, :] >= W // 2)
    if not np.any(west_m) or not np.any(east_m):
        return {"inter_dist": 0.0, "within_std": 0.0, "fst_ratio": 0.0, "west_mass_frac": 0.5}

    wW = A_sum[west_m]
    wW = wW / wW.sum()
    wE = A_sum[east_m]
    wE = wE / wE.sum()
    PW = sim.P[west_m]
    PE = sim.P[east_m]

    meanW = (wW[:, None] * PW).sum(axis=0)
    meanE = (wE[:, None] * PE).sum(axis=0)
    inter_sq = float(np.sum((meanW - meanE) ** 2))
    varW = float(np.sum(wW[:, None] * (PW - meanW) ** 2))
    varE = float(np.sum(wE[:, None] * (PE - meanE) ** 2))
    within_var = 0.5 * (varW + varE)
    fst = inter_sq / (inter_sq + within_var + 1e-12)
    return {
        "inter_dist": round(float(np.sqrt(inter_sq)), 4),
        "within_std": round(float(np.sqrt(within_var)), 4),
        "fst_ratio": round(float(fst), 4),
        "west_mass_frac": round(float(A_sum[:, : W // 2].sum() / (A_sum.sum() + 1e-12)), 4),
        "mean_west": np.round(meanW, 3).tolist(),
        "mean_east": np.round(meanE, 3).tolist(),
    }


def run_speciation_experiment(out_dir: Path, steps: int = 1200, dt: float = 1.5, seed: int = 777) -> dict:
    """Experiment 2: Parapatric speciation from a single ancestral clone + patch mutations."""
    gliders = json.loads((out_dir / "gliders.json").read_text())
    ancestor = np.array(gliders[0]["genome"], dtype=np.float64)
    H, W = 160, 160
    biome_t, theta_f, dt_f, env_f = build_two_biome_fields(H, W)

    results = {}
    for label, use_biomes in [("biomes", True), ("uniform", False)]:
        cfg = FlowLeniaConfig(
            height=H,
            width=W,
            channels=3,
            base_radius=12,
            dt=dt,
            theta_a=1.6,
            n_repulsion=2.0,
            spread_s=0.65,
            max_step=2.5,
            mixing_mode="stochastic",
            mutation_rate=0.0,
            patch_mutation_prob=0.22,
            patch_mutation_radius=5,
            patch_mutation_scale=0.18,
            seed=seed,
        )
        sim = FlowLenia(cfg)
        if use_biomes:
            sim.theta_a_field = theta_f
            sim.dt_field = dt_f
            sim.env_affinity = env_f

        rng = np.random.default_rng(seed + 55)
        for i in range(6):
            cy = int(round((i + 0.5) * (H / 6.0)))
            seed_angled_dipole(sim, cy, 24 + (i % 2) * 30, float(rng.uniform(0, 2 * np.pi)), ancestor, species_idx=0)
            seed_angled_dipole(sim, cy, 104 + (i % 2) * 30, float(rng.uniform(0, 2 * np.pi)), ancestor, species_idx=0)

        initial_mass = float(sim.A.sum())
        t0 = time.perf_counter()
        snap_steps = {0, 300, 600, 900, steps}
        saved_states: list[tuple[int, np.ndarray, np.ndarray]] = []
        history = []

        for s in range(steps + 1):
            if s in snap_steps:
                saved_states.append((s, sim.A.copy(), sim.P.copy()))
            if s % 200 == 0 or s == steps:
                st = genome_biome_stats(sim)
                drift = abs(float(sim.A.sum()) - initial_mass) / initial_mass
                st["step"] = s
                st["rel_mass_drift"] = drift
                history.append(st)
                print(
                    f"[spec:{label:7s}] step={s:4d} drift={drift:.2e} "
                    f"inter_dist={st['inter_dist']:.3f} within_std={st['within_std']:.3f} "
                    f"F_ST={st['fst_ratio']:.3f} west_m={st['west_mass_frac']:.2f}"
                )
            if s < steps:
                sim.step()

        elapsed = time.perf_counter() - t0

        # Fit global 3D PCA on final active genomes so colors clearly show divergence
        A_sum = sim.A.sum(axis=2)
        act = A_sum > 0.04
        P_act = sim.P[act]
        w_act = A_sum[act]
        w_act = w_act / (w_act.sum() + 1e-12)
        pca_mean = (w_act[:, None] * P_act).sum(axis=0)
        centered = P_act - pca_mean
        cov = (centered * w_act[:, None]).T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1][:3]
        pca_basis = eigvecs[:, order].T  # (3, M)
        pca_scale = np.sqrt(np.maximum(eigvals[order], 1e-4))

        if use_biomes:
            snaps = []
            tmp = FlowLenia(cfg)
            for s, A_s, P_s in saved_states:
                tmp.A = A_s
                tmp.P = P_s
                snaps.append((s, render_genome_pca_frame(tmp, pca_mean, pca_basis, pca_scale, biome_t, scale=2)))
            make_contact_sheet(snaps, cols=5).save(out_dir / "biome_speciation_sheet.png")
            render_genome_pca_frame(sim, pca_mean, pca_basis, pca_scale, biome_t, scale=3).save(
                out_dir / "biome_speciation_final.png"
            )
        else:
            render_genome_pca_frame(sim, pca_mean, pca_basis, pca_scale, None, scale=3).save(
                out_dir / "biome_speciation_control_final.png"
            )

        results[label] = {
            "elapsed_sec": round(elapsed, 2),
            "ms_per_step": round(1000.0 * elapsed / steps, 2),
            "pca_var_explained": np.round(eigvals[order] / (eigvals.sum() + 1e-12), 3).tolist(),
            "history": history,
            "final": history[-1],
        }
    return results


def main() -> None:
    out_dir = Path("/home/agent/projects/flow-lenia/out")
    print("=== Experiment 1: 2-Biome Niche Partitioning (6 species) ===")
    niche = run_niche_experiment(out_dir, steps=1000, dt=1.6, seed=2026)
    print("\n=== Experiment 2: Parapatric Speciation (Single Ancestor + Patch Mutations) ===")
    spec = run_speciation_experiment(out_dir, steps=1200, dt=1.5, seed=777)

    summary = {"niche": niche, "speciation": spec}
    (out_dir / "biome_lab_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved biome_lab_summary.json and visualizations to", out_dir)


if __name__ == "__main__":
    main()
