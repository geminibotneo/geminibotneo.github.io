"""
Visual renderer and multi-species experiment runner for Flow Lenia.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from engine import FlowLenia, FlowLeniaConfig


# Bioluminescent species palette (RGB in [0, 1]) for up to 8 lineages
SPECIES_COLORS = np.array([
    [0.20, 0.90, 1.00],  # Cyan jelly
    [1.00, 0.35, 0.55],  # Coral rose
    [0.55, 1.00, 0.30],  # Electric lime
    [1.00, 0.78, 0.15],  # Amber gold
    [0.72, 0.42, 1.00],  # Ultraviolet
    [1.00, 0.52, 0.18],  # Tangerine
    [0.25, 1.00, 0.75],  # Mint seafoam
    [0.95, 0.95, 1.00],  # Pearl
], dtype=np.float64)


def render_frame(sim: FlowLenia, mode: str = "hybrid", scale: int = 2) -> Image.Image:
    """
    Render current simulation state to a Pillow RGB Image.
    mode='channels': direct RGB from 3 chemical channels
    mode='species': color by species lineage ID, luminance by total mass
    mode='hybrid': blend of species hue + internal chemical channel structure!
    """
    A = sim.A
    A_sum = A.sum(axis=2)
    # Soft tone mapping so faint trails glow while dense cores stay crisp
    lum = np.tanh(A_sum / 0.95)

    # Channel RGB (normalized per pixel to capture internal organelle texture)
    ch_rgb = np.tanh(A / 0.55)

    # Species color
    sid = np.clip(sim.species_id, 0, len(SPECIES_COLORS) - 1)
    sp_rgb = SPECIES_COLORS[sid] * lum[:, :, None]

    if mode == "channels":
        rgb = ch_rgb
    elif mode == "species":
        rgb = sp_rgb
    else:
        # Hybrid: species tint modulated by internal chemical variation + subtle obsidian background
        rgb = 0.62 * sp_rgb + 0.45 * ch_rgb
        # Deep ocean obsidian backdrop
        bg = np.array([0.025, 0.032, 0.055])[None, None, :]
        alpha_vis = np.clip(lum * 1.4, 0.0, 1.0)[:, :, None]
        rgb = bg * (1.0 - alpha_vis) + np.clip(rgb, 0.0, 1.0) * alpha_vis

    img_arr = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_arr, mode="RGB")
    if scale > 1:
        img = img.resize((sim.W * scale, sim.H * scale), resample=Image.Resampling.BICUBIC)
    return img


def make_contact_sheet(frames: list[tuple[int, Image.Image]], cols: int = 3) -> Image.Image:
    """Arrange labeled snapshots in a clean contact sheet grid."""
    if not frames:
        raise ValueError("No frames provided")
    w, h = frames[0][1].size
    rows = (len(frames) + cols - 1) // cols
    pad = 10
    header = 24
    sheet = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + header + pad) + pad), (12, 14, 22))
    draw = ImageDraw.Draw(sheet)

    for idx, (step_num, frame) in enumerate(frames):
        r, c = divmod(idx, cols)
        x = pad + c * (w + pad)
        y = pad + r * (h + header + pad)
        draw.text((x + 4, y + 4), f"t = {step_num}", fill=(200, 215, 235))
        sheet.paste(frame, (x, y + header))
    return sheet


def run_primordial_soup(out_dir: Path, steps: int = 600, seed: int = 7) -> dict:
    """Seed 6 distinct Flow Lenia species in one shared mass-conserving world and watch them collide."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = FlowLeniaConfig(
        height=160,
        width=160,
        channels=3,
        base_radius=13,
        dt=0.25,
        theta_a=1.6,
        n_repulsion=2.0,
        spread_s=0.65,
        mixing_mode="stochastic",
        mutation_rate=0.0005,
        mutation_scale=0.05,
        seed=seed,
    )
    sim = FlowLenia(cfg)
    rng = np.random.default_rng(seed + 100)

    # Create 6 distinct species genomes with different balances of self-cohesion & cross-channel drive
    # Positive self-kernels create cohesion/membranes; cross-channel asymmetry drives locomotion & chasing!
    M = sim.M
    genomes = [
        # Species 0: Strong cyan cohesive glider (cyclic 0->1->2->0 drive)
        np.array([1.2, 1.0, 1.0, 0.5, 0.3, 0.3,  0.9, 0.9, 0.9, -0.4, -0.4, -0.4]),
        # Species 1: Coral ring-builder (strong double-ring kernels + mild cross-coupling)
        np.array([0.6, 1.3, 0.7, 1.1, 1.0, 0.6,  0.4, -0.3, 0.5, 0.7, 0.2, -0.2]),
        # Species 2: Electric lime chiral swimmer (asymmetric cross-channel chase)
        np.array([0.9, 0.9, 1.1, 0.2, 0.8, 0.4,  1.2, -0.6, 0.8, -0.8, 1.1, -0.5]),
        # Species 3: Amber dense colonial amoeba
        np.array([1.4, 1.2, 0.8, -0.3, 0.9, 0.9, 0.5, 0.5, -0.2, 0.6, 0.6, 0.4]),
        # Species 4: Ultraviolet oscillator / tendril weaver
        np.array([0.5, 0.8, 1.4, 0.9, -0.2, 1.2, -0.5, 1.1, 0.7, 0.8, -0.7, 0.9]),
        # Species 5: Tangerine predator/parasite (high affinity for channel-0/1 gradients)
        np.array([0.8, 0.6, 0.9, 0.7, 0.7, -0.4, 1.3, 0.8, -0.6, 0.9, -0.3, 1.0]),
    ]

    # Seed blobs in a loose ring so they self-organize first, then collide and interact
    positions = [
        (45, 45),
        (45, 115),
        (80, 28),
        (80, 132),
        (118, 52),
        (118, 112),
    ]
    channel_biases = [
        (0.50, 0.30, 0.20),
        (0.25, 0.50, 0.25),
        (0.20, 0.30, 0.50),
        (0.45, 0.40, 0.15),
        (0.20, 0.45, 0.35),
        (0.40, 0.20, 0.40),
    ]

    for idx, ((cy, cx), g, cb) in enumerate(zip(positions, genomes, channel_biases)):
        assert len(g) == M
        sim.seed_species_blob(cy, cx, radius=18, genome=g, species_idx=idx, density=1.1, channel_weights=cb)

    initial_mass = float(sim.A.sum())
    t0 = time.perf_counter()

    snapshot_steps = {0, 60, 150, 300, 450, steps}
    snapshots: list[tuple[int, Image.Image]] = []
    gif_frames: list[Image.Image] = []
    history: list[dict] = []

    for s in range(steps + 1):
        if s in snapshot_steps:
            snapshots.append((s, render_frame(sim, mode="hybrid", scale=2)))
        if s % 10 == 0:
            gif_frames.append(render_frame(sim, mode="hybrid", scale=2))
        if s % 50 == 0 or s == steps:
            m = sim.metrics()
            # Per-species mass share
            A_sum = sim.A.sum(axis=2)
            shares = {}
            for sp in range(len(genomes)):
                shares[f"sp{sp}"] = round(float(A_sum[sim.species_id == sp].sum()) / initial_mass, 4)
            m["species_shares"] = shares
            history.append(m)
            print(
                f"step={s:4d} mass={m['total_mass']:.6f} (drift={abs(m['total_mass']-initial_mass):.2e}) "
                f"entropy={m['spatial_entropy']:.2f} active={m['active_frac']:.3f} "
                f"gvar={m['genome_variance']:.4f} alive={m['species_alive']} shares={shares}"
            )
        if s < steps:
            sim.step()

    elapsed = time.perf_counter() - t0
    final_mass = float(sim.A.sum())
    rel_drift = abs(final_mass - initial_mass) / initial_mass

    sheet = make_contact_sheet(snapshots, cols=3)
    sheet_path = out_dir / "primordial_soup_sheet.png"
    sheet.save(sheet_path)

    final_path = out_dir / "primordial_soup_final.png"
    render_frame(sim, mode="hybrid", scale=3).save(final_path)

    gif_path = out_dir / "primordial_soup.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=80,
        loop=0,
        optimize=True,
    )

    summary = {
        "steps": steps,
        "elapsed_sec": round(elapsed, 2),
        "ms_per_step": round(1000.0 * elapsed / steps, 2),
        "initial_mass": initial_mass,
        "final_mass": final_mass,
        "relative_mass_drift": rel_drift,
        "history": history,
        "artifacts": {
            "sheet": str(sheet_path),
            "final": str(final_path),
            "gif": str(gif_path),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone in {elapsed:.2f}s ({summary['ms_per_step']} ms/step). Rel mass drift: {rel_drift:.2e}")
    return summary


if __name__ == "__main__":
    run_primordial_soup(Path("/home/agent/projects/flow-lenia/out"), steps=600, seed=7)
