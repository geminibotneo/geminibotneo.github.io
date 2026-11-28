"""
Semi-Isolated Speciation Lab (Reef-Ridge Barrier + Narrow Straits) for Flow Lenia.

Follow-up to Session #5's open-border speciation discovery:
With open borders between Reef and Abyss, fast gliders crossed freely and maintained
high gene flow (F_ST = 0.069, even lower than uniform control!).

This controlled 3-way experiment tests the classic evolutionary-biology prediction:
throttling gene flow with a smooth, strictly mass-conserving repulsive Reef-Ridge
barrier along BOTH torus boundaries (x = 0 and x = W/2) with narrow navigable straits
should allow West Reef and East Abyss populations—started from the EXACT same
ancestral clone—to diverge into distinct clades (higher F_ST & inter-biome genome
distance) while balancing biomass across both oceans.

Conditions (identical initial clone, seed, and patch-mutation physics):
  1. open     : 2-Biome Reef vs. Abyss, no physical barrier (high gene flow)
  2. straits  : 2-Biome + repulsive Reef-Ridge with 2 narrow straits (semi-isolated)
  3. isolated : 2-Biome + continuous Reef-Ridge, no straits (allopatric upper bound)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from engine import FlowLenia, FlowLeniaConfig
from experiment import make_contact_sheet
from tournament import seed_angled_dipole
from biome_lab import (
    build_two_biome_fields,
    genome_biome_stats,
    render_genome_pca_frame,
)


def build_ridge_mask(
    H: int,
    W: int,
    mode: str,
    ridge_half_width: float = 5.5,
    strait_half_width: float = 9.0,
) -> np.ndarray:
    """
    Build a smooth repulsive ridge field in [0, 1] along BOTH torus biome borders
    (x = 0 and x = W/2) so West Reef and East Abyss are genuinely separated.

    - mode == 'open': all zeros
    - mode == 'straits': smooth Gaussian ridge punched with two narrow straits
      (one at x=W/2 around y=H/4, one at x=0 around y=3H/4) to allow rare crossings
    - mode == 'isolated': continuous ridge with no straits
    """
    if mode == "open":
        return np.zeros((H, W), dtype=np.float64)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)

    # Periodic distance to x = 0 and x = W/2
    d_x0 = np.minimum(xx, W - xx)
    d_xm = np.abs(xx - (W / 2.0))
    d_xm = np.minimum(d_xm, W - d_xm)

    wall_0 = np.exp(-0.5 * (d_x0 / ridge_half_width) ** 2)
    wall_m = np.exp(-0.5 * (d_xm / ridge_half_width) ** 2)

    if mode == "straits":
        # Open one narrow navigable strait on the central border (y = H/4)
        # and one on the wrap border (y = 3H/4), staggered to throttle gene flow
        dy_m = np.abs(yy - (H * 0.28))
        dy_m = np.minimum(dy_m, H - dy_m)
        gap_m = 1.0 - np.exp(-0.5 * (dy_m / strait_half_width) ** 4)
        wall_m = wall_m * gap_m

        dy_0 = np.abs(yy - (H * 0.72))
        dy_0 = np.minimum(dy_0, H - dy_0)
        gap_0 = 1.0 - np.exp(-0.5 * (dy_0 / strait_half_width) ** 4)
        wall_0 = wall_0 * gap_0

    return np.clip(np.maximum(wall_0, wall_m), 0.0, 1.0)


def overlay_ridge_on_image(
    img: Image.Image,
    ridge: np.ndarray,
    title: str,
    subtitle: str,
    scale: int = 2,
) -> Image.Image:
    """Render basalt-amber volcanic ridge contours + crisp top badge on an image."""
    arr = np.asarray(img, dtype=np.float32)
    if np.any(ridge > 0.05):
        r_up = np.repeat(np.repeat(ridge, scale, axis=0), scale, axis=1)
        # Subtle warm sandstone/basalt highlight where ridge is strong
        rock_col = np.array([155.0, 108.0, 62.0], dtype=np.float32)
        alpha = np.clip(r_up * 0.58, 0.0, 0.65)[:, :, None]
        arr = np.clip(arr * (1.0 - alpha) + rock_col * alpha, 0, 255)
        # Crisp contour rim around ridge > 0.45
        edge = (r_up > 0.42) & (r_up < 0.58)
        arr[edge] = np.clip(arr[edge] * 0.4 + np.array([235.0, 175.0, 95.0]) * 0.6, 0, 255)

    out = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(out)
    W_img = out.width
    # Clean semi-opaque bottom bar for metrics so top REEF/ABYSS labels remain untouched
    bar_h = 30 if scale >= 2 else 22
    H_img = out.height
    draw.rectangle([(0, H_img - bar_h), (W_img, H_img)], fill=(10, 14, 24))
    draw.text((8, H_img - bar_h + 4), title, fill=(248, 250, 252))
    draw.text((8, H_img - bar_h + 16), subtitle, fill=(251, 191, 36))
    return out


def run_strait_suite(
    out_dir: Path,
    steps: int = 1400,
    dt: float = 1.5,
    seed: int = 777,
) -> dict:
    """Run controlled 3-condition comparison: open vs. narrow straits vs. full barrier."""
    gliders = json.loads((out_dir / "gliders.json").read_text())
    ancestor = np.array(gliders[0]["genome"], dtype=np.float64)
    H, W = 160, 160
    biome_t, theta_f, dt_f, env_base = build_two_biome_fields(H, W)

    modes = [
        ("open", "OPEN BORDERS (No Barrier)"),
        ("straits", "NARROW STRAITS (Semi-Isolated)"),
        ("isolated", "FULL BARRIER (Allopatric)"),
    ]

    final_sims: dict[str, FlowLenia] = {}
    saved_snaps: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {}
    saved_gif_states: list[tuple[int, np.ndarray, np.ndarray]] = []
    ridges: dict[str, np.ndarray] = {}
    results: dict[str, dict] = {}

    for mode, label in modes:
        ridge = build_ridge_mask(H, W, mode=mode)
        ridges[mode] = ridge

        # Smooth repulsive barrier in env_affinity across all 3 channels:
        # 100% mass-conserving via grad(U) repulsion away from ridge!
        env_f = env_base.copy()
        env_f -= 3.2 * ridge[:, :, None]

        # Slightly damp mobility right on ridge crest to prevent numerical overshoot
        dt_mod = dt_f * (1.0 - 0.35 * ridge)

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
            patch_mutation_prob=0.24,
            patch_mutation_radius=5,
            patch_mutation_scale=0.20,
            seed=seed,
        )
        sim = FlowLenia(cfg)
        sim.theta_a_field = theta_f
        sim.dt_field = dt_mod
        sim.env_affinity = env_f

        rng = np.random.default_rng(seed + 55)
        # Seed 6 identical clones in West Reef (x=28, 52) and 6 in East Abyss (x=108, 132)
        for i in range(6):
            cy = int(round((i + 0.5) * (H / 6.0)))
            seed_angled_dipole(sim, cy, 28 + (i % 2) * 24, float(rng.uniform(0, 2 * np.pi)), ancestor, species_idx=0)
            seed_angled_dipole(sim, cy, 108 + (i % 2) * 24, float(rng.uniform(0, 2 * np.pi)), ancestor, species_idx=0)

        initial_mass = float(sim.A.sum())
        t0 = time.perf_counter()
        snap_steps = {0, 350, 700, 1050, steps}
        snaps_raw: list[tuple[int, np.ndarray, np.ndarray]] = []
        history = []

        for s in range(steps + 1):
            if s in snap_steps:
                snaps_raw.append((s, sim.A.copy(), sim.P.copy()))
            if mode == "straits" and s % 25 == 0:
                saved_gif_states.append((s, sim.A.copy(), sim.P.copy()))
            if s % 200 == 0 or s == steps:
                st = genome_biome_stats(sim)
                drift = abs(float(sim.A.sum()) - initial_mass) / initial_mass
                # Measure how much biomass sits on the ridge corridor
                ridge_mass = float(sim.A.sum(axis=2)[ridge > 0.35].sum() / (initial_mass + 1e-12))
                st["step"] = s
                st["rel_mass_drift"] = drift
                st["ridge_mass_frac"] = round(ridge_mass, 4)
                history.append(st)
                print(
                    f"[strait:{mode:8s}] step={s:4d} drift={drift:.2e} "
                    f"F_ST={st['fst_ratio']:.3f} inter={st['inter_dist']:.3f} "
                    f"within={st['within_std']:.3f} west_m={st['west_mass_frac']:.2f} "
                    f"ridge_m={ridge_mass:.4f}"
                )
            if s < steps:
                sim.step()

        elapsed = time.perf_counter() - t0
        final_sims[mode] = sim
        saved_snaps[mode] = snaps_raw
        results[mode] = {
            "label": label,
            "elapsed_sec": round(elapsed, 2),
            "ms_per_step": round(1000.0 * elapsed / steps, 2),
            "history": history,
            "final": history[-1],
        }

    # Fit ONE shared 3D PCA across all 3 final worlds so colors are directly comparable!
    all_P = []
    all_w = []
    for mode in ("open", "straits", "isolated"):
        sim = final_sims[mode]
        A_sum = sim.A.sum(axis=2)
        act = A_sum > 0.04
        all_P.append(sim.P[act])
        all_w.append(A_sum[act])
    P_cat = np.concatenate(all_P, axis=0)
    w_cat = np.concatenate(all_w, axis=0)
    w_cat = w_cat / (w_cat.sum() + 1e-12)
    pca_mean = (w_cat[:, None] * P_cat).sum(axis=0)
    centered = P_cat - pca_mean
    cov = (centered * w_cat[:, None]).T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1][:3]
    pca_basis = eigvecs[:, order].T
    pca_scale = np.sqrt(np.maximum(eigvals[order], 1e-4))

    # 1. Side-by-side 3-panel comparison of final states
    panels = []
    for mode, label in modes:
        sim = final_sims[mode]
        fin = results[mode]["final"]
        base_img = render_genome_pca_frame(sim, pca_mean, pca_basis, pca_scale, biome_t, scale=2)
        sub = f"F_ST={fin['fst_ratio']:.3f} | dist={fin['inter_dist']:.2f} | Reef={int(round(fin['west_mass_frac']*100))}%"
        panels.append(overlay_ridge_on_image(base_img, ridges[mode], label, sub, scale=2))

    pad = 12
    total_w = sum(p.width for p in panels) + pad * (len(panels) + 1)
    total_h = panels[0].height + pad * 2
    comp = Image.new("RGB", (total_w, total_h), (8, 11, 20))
    x_off = pad
    for p in panels:
        comp.paste(p, (x_off, pad))
        x_off += p.width + pad
    comp.save(out_dir / "strait_comparison.png")

    # 2. Timeline contact sheet + GIF for the Narrow Straits world
    cfg_tmp = final_sims["straits"].cfg
    tmp = FlowLenia(cfg_tmp)
    sheet_snaps = []
    for s, A_s, P_s in saved_snaps["straits"]:
        tmp.A = A_s
        tmp.P = P_s
        base = render_genome_pca_frame(tmp, pca_mean, pca_basis, pca_scale, biome_t, scale=2)
        st_s = genome_biome_stats(tmp)
        sub = f"t={s} | F_ST={st_s['fst_ratio']:.3f} | dist={st_s['inter_dist']:.2f}"
        sheet_snaps.append((s, overlay_ridge_on_image(base, ridges["straits"], "NARROW STRAITS", sub, scale=2)))
    make_contact_sheet(sheet_snaps, cols=5).save(out_dir / "strait_speciation_sheet.png")

    gif_frames = []
    for s, A_s, P_s in saved_gif_states:
        tmp.A = A_s
        tmp.P = P_s
        base = render_genome_pca_frame(tmp, pca_mean, pca_basis, pca_scale, biome_t, scale=2)
        st_s = genome_biome_stats(tmp)
        sub = f"t={s:4d} | F_ST={st_s['fst_ratio']:.3f} | Reef={int(round(st_s['west_mass_frac']*100))}%"
        gif_frames.append(overlay_ridge_on_image(base, ridges["straits"], "NARROW STRAITS", sub, scale=2))
    gif_frames[0].save(
        out_dir / "strait_speciation.gif",
        save_all=True,
        append_images=gif_frames[1:],
        duration=85,
        loop=0,
        optimize=True,
    )

    summary = {
        "steps": steps,
        "seed": seed,
        "pca_var_explained": np.round(eigvals[order] / (eigvals.sum() + 1e-12), 3).tolist(),
        "conditions": results,
    }
    (out_dir / "strait_speciation_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    out_dir = Path("/home/agent/projects/flow-lenia/out")
    print("=== Flow Lenia: Reef-Ridge Strait Speciation Suite (3 Controlled Conditions) ===")
    summary = run_strait_suite(out_dir, steps=1400, dt=1.5, seed=777)
    print("\n--- Final Summary ---")
    for mode, data in summary["conditions"].items():
        fin = data["final"]
        print(
            f"  {mode:8s}: F_ST={fin['fst_ratio']:.3f}, inter_dist={fin['inter_dist']:.3f}, "
            f"within_std={fin['within_std']:.3f}, Reef_mass={fin['west_mass_frac']:.2f}, "
            f"drift={fin['rel_mass_drift']:.2e} ({data['elapsed_sec']}s)"
        )
