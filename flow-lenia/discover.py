"""
Automated Flow Lenia Organism Hunter (ASAL-lite).

Samples candidate 12-D genomes, grows each on a fast 96x96 torus for 180 steps,
and scores them on:
  - cohesion: localized organism (not exploded dust, not collapsed dot)
  - motility: circular center-of-mass displacement from t=60 to t=180
  - vitality: sustained frame-to-frame internal dynamics (pulsing/gliding/spinning)
  - structure: strong spatial gradient energy (crisp membranes & organelles)

Saves top discoveries as JSON genomes + a contact sheet of the winners!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np

from engine import FlowLenia, FlowLeniaConfig, sobel_gradient
from experiment import render_frame, make_contact_sheet


def circular_com(mass_2d: np.ndarray) -> tuple[float, float]:
    """Torus-aware center of mass using circular angle averages."""
    H, W = mass_2d.shape
    total = float(mass_2d.sum()) + 1e-12
    theta_y = 2.0 * np.pi * np.arange(H) / H
    theta_x = 2.0 * np.pi * np.arange(W) / W

    my = mass_2d.sum(axis=1)
    mx = mass_2d.sum(axis=0)
    cy = np.arctan2(np.sum(my * np.sin(theta_y)), np.sum(my * np.cos(theta_y)))
    cx = np.arctan2(np.sum(mx * np.sin(theta_x)), np.sum(mx * np.cos(theta_x)))
    return (cy % (2.0 * np.pi)) * H / (2.0 * np.pi), (cx % (2.0 * np.pi)) * W / (2.0 * np.pi)


def torus_dist(p1: tuple[float, float], p2: tuple[float, float], H: int, W: int) -> float:
    dy = abs(p1[0] - p2[0])
    dx = abs(p1[1] - p2[1])
    dy = min(dy, H - dy)
    dx = min(dx, W - dx)
    return float(np.hypot(dy, dx))


def evaluate_genome(genome: np.ndarray, seed: int, steps: int = 180) -> tuple[dict, FlowLenia]:
    cfg = FlowLeniaConfig(
        height=96,
        width=96,
        channels=3,
        base_radius=12,
        dt=0.28,
        theta_a=1.6,
        n_repulsion=2.0,
        spread_s=0.65,
        mixing_mode="dominant",
        seed=seed,
    )
    sim = FlowLenia(cfg)
    sim.seed_species_blob(48, 48, radius=15, genome=genome, species_idx=seed % 8, density=1.1)

    com_60 = None
    prev_A = None
    vitality_accum = 0.0
    vitality_n = 0
    path_len = 0.0
    prev_com = None

    for t in range(steps):
        sim.step()
        if t >= 60 and t % 10 == 0:
            A_sum = sim.A.sum(axis=2)
            com = circular_com(A_sum)
            if com_60 is None:
                com_60 = com
            if prev_com is not None:
                path_len += torus_dist(prev_com, com, sim.H, sim.W)
            prev_com = com
            if prev_A is not None:
                vitality_accum += float(np.abs(sim.A - prev_A).mean())
                vitality_n += 1
            prev_A = sim.A.copy()

    A_sum = sim.A.sum(axis=2)
    final_com = circular_com(A_sum)
    net_disp = torus_dist(com_60, final_com, sim.H, sim.W) if com_60 else 0.0
    active_frac = float((A_sum > 0.05).mean())
    dy, dx = sobel_gradient(A_sum)
    edge_energy = float(np.sqrt(dy * dy + dx * dx).mean())
    vitality = vitality_accum / max(1, vitality_n)

    # Cohesion penalty: ideal localized creature covers ~4% to 25% of 96x96 grid
    if 0.04 <= active_frac <= 0.25:
        cohesion = 1.0
    else:
        cohesion = float(np.exp(-15.0 * min(abs(active_frac - 0.04), abs(active_frac - 0.25)) ** 2))

    # Composite "aliveness" score favoring sustained motility + internal dynamics + crisp form
    score = cohesion * (0.45 * net_disp + 0.20 * path_len + 40.0 * vitality + 8.0 * edge_energy)

    info = {
        "seed": seed,
        "score": round(score, 3),
        "net_disp": round(net_disp, 2),
        "path_len": round(path_len, 2),
        "vitality": round(vitality, 5),
        "edge_energy": round(edge_energy, 4),
        "active_frac": round(active_frac, 4),
        "cohesion": round(cohesion, 3),
        "genome": [round(float(x), 3) for x in genome],
    }
    return info, sim


def hunt_species(n_trials: int = 24, top_k: int = 6, seed: int = 2026) -> list[dict]:
    out_dir = Path("/home/agent/projects/flow-lenia/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    results = []
    t0 = time.perf_counter()
    for i in range(n_trials):
        # Bias self-kernels slightly positive for membrane cohesion, cross-kernels wide for asymmetric drive
        g = np.zeros(12, dtype=np.float64)
        g[:6] = rng.uniform(0.1, 1.5, size=6)
        g[6:] = rng.uniform(-1.3, 1.4, size=6)
        info, sim = evaluate_genome(g, seed=seed + i)
        results.append((info, render_frame(sim, mode="hybrid", scale=2)))
        print(
            f"trial={i:2d}/{n_trials} score={info['score']:6.2f} "
            f"disp={info['net_disp']:5.1f} path={info['path_len']:5.1f} "
            f"vit={info['vitality']:.4f} active={info['active_frac']:.3f}"
        )

    results.sort(key=lambda x: x[0]["score"], reverse=True)
    top = results[:top_k]
    sheet = make_contact_sheet([(int(r[0]["score"] * 10), r[1]) for r in top], cols=3)
    sheet.save(out_dir / "discovered_species_sheet.png")

    top_infos = [r[0] for r in top]
    (out_dir / "discovered_species.json").write_text(json.dumps(top_infos, indent=2))
    print(f"\nHunted {n_trials} genomes in {time.perf_counter()-t0:.1f}s. Top score: {top_infos[0]['score']}")
    return top_infos


if __name__ == "__main__":
    hunt_species()
