"""
High-Speed Glider Ecological Tournament for Flow Lenia (dt=1.8).

Pits the top 6 discovered non-reciprocal gliders (from hunt_gliders.py) against
each other in a 160x160 mass-conserving torus for 1,200 steps (~6x effective time
compared to dt=0.3, so gliders traverse the full arena multiple times!).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np

from engine import FlowLenia, FlowLeniaConfig
from experiment import render_frame, make_contact_sheet


def seed_angled_dipole(
    sim: FlowLenia,
    cy: int,
    cx: int,
    angle: float,
    genome: np.ndarray,
    species_idx: int,
) -> None:
    """Seed an asymmetric 3-channel dipole pointing along `angle`."""
    ca, sa = np.cos(angle), np.sin(angle)
    d = 4.5
    r = 10
    blobs = [
        (int(round(cy - sa * d)), int(round(cx - ca * d)), (0.80, 0.10, 0.10)),
        (int(round(cy + sa * d)), int(round(cx + ca * d)), (0.10, 0.80, 0.10)),
        (int(round(cy - ca * d * 0.8)), int(round(cx + sa * d * 0.8)), (0.10, 0.10, 0.80)),
    ]
    for by, bx, w in blobs:
        sim.seed_species_blob(
            by % sim.H, bx % sim.W, radius=r, genome=genome, species_idx=species_idx,
            density=0.92, channel_weights=w,
        )


def run_tournament(out_dir: Path, steps: int = 1200, dt: float = 1.8, seed: int = 2026) -> dict:
    gliders_path = out_dir / "gliders.json"
    gliders = json.loads(gliders_path.read_text())[:6]

    cfg = FlowLeniaConfig(
        height=160,
        width=160,
        channels=3,
        base_radius=12,
        dt=dt,
        theta_a=1.6,
        n_repulsion=2.0,
        spread_s=0.65,
        max_step=2.5,
        mixing_mode="stochastic",
        mutation_rate=0.0006,
        mutation_scale=0.05,
        seed=seed,
    )
    sim = FlowLenia(cfg)
    rng = np.random.default_rng(seed + 7)

    # Seed 12 gliders (2 of each champion) in two concentric rings aimed roughly inward/tangentially
    for ring_idx, radius_frac in enumerate([0.23, 0.39]):
        for sp in range(len(gliders)):
            ang = (sp / len(gliders)) * 2.0 * np.pi + ring_idx * (np.pi / 6.0)
            cy = int(round(80 + 160 * radius_frac * np.sin(ang)))
            cx = int(round(80 + 160 * radius_frac * np.cos(ang)))
            heading = ang + np.pi * (0.75 if ring_idx == 0 else -0.65) + float(rng.uniform(-0.3, 0.3))
            seed_angled_dipole(sim, cy, cx, heading, np.array(gliders[sp]["genome"]), species_idx=sp)

    initial_mass = float(sim.A.sum())
    t0 = time.perf_counter()

    snapshot_steps = {0, 150, 350, 600, 900, steps}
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
                for sp in range(len(gliders))
            }
            m["species_shares"] = shares
            history.append(m)
            print(
                f"step={s:4d} mass={m['total_mass']:.4f} (drift={abs(m['total_mass']-initial_mass)/initial_mass:.2e}) "
                f"ent={m['spatial_entropy']:.2f} act={m['active_frac']:.3f} "
                f"gvar={m['genome_variance']:.4f} alive={m['species_alive']} shares={shares}"
            )
        if s < steps:
            sim.step()

    elapsed = time.perf_counter() - t0
    final_mass = float(sim.A.sum())
    rel_drift = abs(final_mass - initial_mass) / initial_mass

    sheet_path = out_dir / "tournament_sheet.png"
    make_contact_sheet(snapshots, cols=3).save(sheet_path)

    final_path = out_dir / "tournament_final.png"
    render_frame(sim, mode="hybrid", scale=3).save(final_path)

    gif_path = out_dir / "tournament.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=75,
        loop=0,
        optimize=True,
    )

    summary = {
        "steps": steps,
        "dt": dt,
        "elapsed_sec": round(elapsed, 2),
        "ms_per_step": round(1000.0 * elapsed / steps, 2),
        "initial_mass": initial_mass,
        "final_mass": final_mass,
        "relative_mass_drift": rel_drift,
        "species_meta": [
            {"id": f"sp{i}", "family": g["family"], "hunt_disp": g["unwrapped_disp"]}
            for i, g in enumerate(gliders)
        ],
        "history": history,
        "artifacts": {
            "sheet": str(sheet_path),
            "final": str(final_path),
            "gif": str(gif_path),
        },
    }
    (out_dir / "tournament_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nTournament done in {elapsed:.2f}s ({summary['ms_per_step']} ms/step). Rel mass drift: {rel_drift:.2e}")
    return summary


if __name__ == "__main__":
    run_tournament(Path("/home/agent/projects/flow-lenia/out"), steps=1200, dt=1.8, seed=2026)
