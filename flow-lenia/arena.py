"""
Dense Multi-Species Collision Arena for Flow Lenia.
Seeds 12 organisms (2 per species) in a tighter torus so active swimmers,
mitotic weavers, and dipolar predators actually collide, hybridize, and compete!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np

from engine import FlowLenia, FlowLeniaConfig
from experiment import render_frame, make_contact_sheet


def run_collision_arena(out_dir: Path, steps: int = 1000, seed: int = 42) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = FlowLeniaConfig(
        height=160,
        width=160,
        channels=3,
        base_radius=13,
        dt=0.28,
        theta_a=1.6,
        n_repulsion=2.0,
        spread_s=0.65,
        mixing_mode="stochastic",
        mutation_rate=0.0008,
        mutation_scale=0.06,
        seed=seed,
    )
    sim = FlowLenia(cfg)

    genomes = [
        # 0: Cyan glider
        np.array([1.2, 1.0, 1.0, 0.5, 0.3, 0.3,  0.9, 0.9, 0.9, -0.4, -0.4, -0.4]),
        # 1: Coral ring
        np.array([0.6, 1.3, 0.7, 1.1, 1.0, 0.6,  0.4, -0.3, 0.5, 0.7, 0.2, -0.2]),
        # 2: Lime chiral swimmer
        np.array([0.9, 0.9, 1.1, 0.2, 0.8, 0.4,  1.2, -0.6, 0.8, -0.8, 1.1, -0.5]),
        # 3: Amber teardrop amoeba
        np.array([1.4, 1.2, 0.8, -0.3, 0.9, 0.9, 0.5, 0.5, -0.2, 0.6, 0.6, 0.4]),
        # 4: Ultraviolet mitotic weaver
        np.array([0.5, 0.8, 1.4, 0.9, -0.2, 1.2, -0.5, 1.1, 0.7, 0.8, -0.7, 0.9]),
        # 5: Tangerine rotating dipole
        np.array([0.8, 0.6, 0.9, 0.7, 0.7, -0.4, 1.3, 0.8, -0.6, 0.9, -0.3, 1.0]),
    ]
    channel_biases = [
        (0.50, 0.30, 0.20),
        (0.25, 0.50, 0.25),
        (0.20, 0.30, 0.50),
        (0.45, 0.40, 0.15),
        (0.20, 0.45, 0.35),
        (0.40, 0.20, 0.40),
    ]

    # 12 blobs arranged in a staggered 4x3 lattice with gentle jitter (closer together for active collisions!)
    rng = np.random.default_rng(seed + 99)
    placements = []
    idx = 0
    for row in range(3):
        for col in range(4):
            cy = int(28 + row * 52 + rng.integers(-6, 7))
            cx = int(22 + col * 38 + (14 if row % 2 == 1 else 0) + rng.integers(-5, 6)) % 160
            sp = idx % 6
            placements.append((cy, cx, sp))
            idx += 1

    for cy, cx, sp in placements:
        sim.seed_species_blob(
            cy, cx, radius=14, genome=genomes[sp], species_idx=sp, density=1.05, channel_weights=channel_biases[sp]
        )

    initial_mass = float(sim.A.sum())
    t0 = time.perf_counter()

    snapshot_steps = {0, 120, 300, 550, 800, steps}
    snapshots = []
    gif_frames = []
    history = []

    for s in range(steps + 1):
        if s in snapshot_steps:
            snapshots.append((s, render_frame(sim, mode="hybrid", scale=2)))
        if s % 15 == 0:
            gif_frames.append(render_frame(sim, mode="hybrid", scale=2))
        if s % 100 == 0 or s == steps:
            m = sim.metrics()
            A_sum = sim.A.sum(axis=2)
            shares = {
                f"sp{sp}": round(float(A_sum[sim.species_id == sp].sum()) / initial_mass, 4)
                for sp in range(len(genomes))
            }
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
    sheet_path = out_dir / "arena_sheet.png"
    sheet.save(sheet_path)

    final_path = out_dir / "arena_final.png"
    render_frame(sim, mode="hybrid", scale=3).save(final_path)

    gif_path = out_dir / "arena.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=85,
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
    (out_dir / "arena_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nArena done in {elapsed:.2f}s ({summary['ms_per_step']} ms/step). Rel mass drift: {rel_drift:.2e}")
    return summary


if __name__ == "__main__":
    run_collision_arena(Path("/home/agent/projects/flow-lenia/out"), steps=1000, seed=42)
