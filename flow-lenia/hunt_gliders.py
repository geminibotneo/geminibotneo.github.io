"""
Parallel Non-Reciprocal Glider Hunter for Flow Lenia (8-core).

Tests 64 genomes across three active-matter families:
  1. Non-reciprocal chase dipoles (A chases B, B flees A)
  2. Rock-paper-scissors cyclic swimmers (0->1->2->0 attraction, reverse repulsion)
  3. Evolutionary mutations around Session #4's first symmetry-breaking winners (manta ray & rocket dipole)

Uses dipolar 3-channel seeding + unwrapped torus trajectory tracking so fast gliders
wrapping around the periodic domain are scored accurately without aliasing.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from engine import FlowLenia, FlowLeniaConfig, sobel_gradient
from experiment import render_frame, make_contact_sheet


def circular_com_and_spread(mass_2d: np.ndarray) -> tuple[float, float, float]:
    """Torus-aware center of mass (cy, cx) and circular dispersion R in [0, 1]."""
    H, W = mass_2d.shape
    total = float(mass_2d.sum()) + 1e-12
    theta_y = 2.0 * np.pi * np.arange(H) / H
    theta_x = 2.0 * np.pi * np.arange(W) / W

    my = mass_2d.sum(axis=1) / total
    mx = mass_2d.sum(axis=0) / total

    sy, cy_cos = float(np.sum(my * np.sin(theta_y))), float(np.sum(my * np.cos(theta_y)))
    sx, cx_cos = float(np.sum(mx * np.sin(theta_x))), float(np.sum(mx * np.cos(theta_x)))

    Ry = np.hypot(sy, cy_cos)
    Rx = np.hypot(sx, cx_cos)
    concentration = 0.5 * (Ry + Rx)  # 1.0 = point mass, 0.0 = uniform dust

    ang_y = np.arctan2(sy, cy_cos) % (2.0 * np.pi)
    ang_x = np.arctan2(sx, cx_cos) % (2.0 * np.pi)
    return ang_y * H / (2.0 * np.pi), ang_x * W / (2.0 * np.pi), float(concentration)


def torus_delta(p_prev: tuple[float, float], p_curr: tuple[float, float], H: int, W: int) -> tuple[float, float]:
    """Signed shortest displacement vector (dy, dx) on periodic torus."""
    dy = p_curr[0] - p_prev[0]
    dx = p_curr[1] - p_prev[1]
    if dy > H / 2:
        dy -= H
    elif dy < -H / 2:
        dy += H
    if dx > W / 2:
        dx -= W
    elif dx < -W / 2:
        dx += W
    return dy, dx


def seed_dipole_organism(sim: FlowLenia, genome: np.ndarray, species_idx: int = 0) -> None:
    """Seed an asymmetric 3-channel dipolar organism to immediately excite self-propulsion."""
    cy, cx = sim.H // 2, sim.W // 2
    offsets = [
        (0, -5, (0.80, 0.10, 0.10)),
        (0, +5, (0.10, 0.80, 0.10)),
        (-4, 0, (0.10, 0.10, 0.80)),
    ]
    for dy, dx, weights in offsets:
        sim.seed_species_blob(
            cy + dy, cx + dx, radius=11, genome=genome, species_idx=species_idx,
            density=0.95, channel_weights=weights,
        )


def evaluate_candidate(args: tuple[int, str, list[float], int]) -> dict:
    idx, family, genome_list, seed = args
    genome = np.array(genome_list, dtype=np.float64)
    cfg = FlowLeniaConfig(
        height=96,
        width=96,
        channels=3,
        base_radius=12,
        dt=0.30,
        theta_a=1.6,
        n_repulsion=2.0,
        spread_s=0.65,
        mixing_mode="dominant",
        seed=seed,
    )
    sim = FlowLenia(cfg)
    seed_dipole_organism(sim, genome, species_idx=idx % 6)

    steps = 240
    trail: list[tuple[float, float]] = []
    sum_dy = 0.0
    sum_dx = 0.0
    path_len = 0.0
    prev_com: tuple[float, float] | None = None
    prev_A = None
    vit_acc = 0.0
    vit_n = 0

    for t in range(steps):
        sim.step()
        if t >= 50 and t % 10 == 0:
            A_sum = sim.A.sum(axis=2)
            cy, cx, _ = circular_com_and_spread(A_sum)
            trail.append((cy, cx))
            if prev_com is not None:
                dy, dx = torus_delta(prev_com, (cy, cx), sim.H, sim.W)
                sum_dy += dy
                sum_dx += dx
                path_len += float(np.hypot(dy, dx))
            prev_com = (cy, cx)
            if prev_A is not None:
                vit_acc += float(np.abs(sim.A - prev_A).mean())
                vit_n += 1
            prev_A = sim.A.copy()

    A_sum = sim.A.sum(axis=2)
    _, _, conc = circular_com_and_spread(A_sum)
    unwrapped_disp = float(np.hypot(sum_dy, sum_dx))
    straightness = unwrapped_disp / (path_len + 1e-6)
    active_frac = float((A_sum > 0.05).mean())
    dy_g, dx_g = sobel_gradient(A_sum)
    edge_energy = float(np.sqrt(dy_g * dy_g + dx_g * dx_g).mean())
    vitality = vit_acc / max(1, vit_n)

    # Compactness gate: require concentrated body (not exploded across grid)
    cohesion = float(np.clip((conc - 0.55) / 0.35, 0.0, 1.0))
    if active_frac < 0.025 or active_frac > 0.32:
        cohesion *= 0.25

    score = cohesion * (
        0.70 * unwrapped_disp
        + 0.25 * path_len
        + 25.0 * vitality
        + 8.0 * edge_energy
    )

    # Render final frame with trajectory trail overlaid
    img = render_frame(sim, mode="hybrid", scale=2)
    draw = ImageDraw.Draw(img)
    for k in range(1, len(trail)):
        y0, x0 = trail[k - 1]
        y1, x1 = trail[k]
        if abs(y1 - y0) < sim.H / 2 and abs(x1 - x0) < sim.W / 2:
            alpha_t = int(80 + 175 * (k / len(trail)))
            draw.line([(x0 * 2, y0 * 2), (x1 * 2, y1 * 2)], fill=(255, alpha_t, 70), width=1)
    if trail:
        yf, xf = trail[-1]
        draw.ellipse([xf * 2 - 2, yf * 2 - 2, xf * 2 + 2, yf * 2 + 2], outline=(255, 255, 255))

    return {
        "idx": idx,
        "family": family,
        "seed": seed,
        "score": round(score, 3),
        "unwrapped_disp": round(unwrapped_disp, 2),
        "path_len": round(path_len, 2),
        "straightness": round(straightness, 3),
        "concentration": round(conc, 3),
        "vitality": round(vitality, 5),
        "edge_energy": round(edge_energy, 4),
        "active_frac": round(active_frac, 4),
        "genome": [round(float(x), 3) for x in genome],
        "img_bytes": img.tobytes(),
        "img_size": img.size,
    }


def generate_candidates(seed: int = 31415) -> list[tuple[int, str, list[float], int]]:
    rng = np.random.default_rng(seed)
    cands = []
    idx = 0

    # Family 1: Non-reciprocal chase dipoles (24)
    for _ in range(24):
        g = np.zeros(12, dtype=np.float64)
        g[:6] = rng.uniform(0.3, 1.5, size=6)
        for pair in range(3):
            if rng.random() < 0.75:
                sign = 1.0 if rng.random() < 0.5 else -1.0
                g[6 + pair] = sign * rng.uniform(0.5, 1.5)
                g[9 + pair] = -sign * rng.uniform(0.5, 1.5)
            else:
                g[6 + pair] = rng.uniform(-1.3, 1.3)
                g[9 + pair] = rng.uniform(-1.3, 1.3)
        cands.append((idx, "chase-dipole", g.tolist(), seed + idx))
        idx += 1

    # Family 2: Rock-paper-scissors cyclic swimmers (20)
    for _ in range(20):
        g = np.zeros(12, dtype=np.float64)
        g[:6] = rng.uniform(0.2, 1.4, size=6)
        chirality = 1.0 if rng.random() < 0.5 else -1.0
        g[6:9] = chirality * rng.uniform(0.4, 1.5, size=3)
        g[9:12] = -chirality * rng.uniform(0.4, 1.5, size=3)
        cands.append((idx, "rps-cyclic", g.tolist(), seed + idx))
        idx += 1

    # Family 3: Evolutionary mutations around manta (2039) and rocket (2035) (20)
    parents = [
        np.array([1.206, 0.692, 0.357, 1.162, 0.876, 0.713, -0.65, 0.81, -0.314, -1.184, 1.306, -1.218]),
        np.array([0.98, 0.55, 1.018, 0.573, 1.036, 0.28, -0.544, -1.212, -1.073, 0.198, -0.674, 0.093]),
    ]
    for k in range(20):
        base = parents[k % 2]
        g = np.clip(base + rng.normal(0.0, 0.35, size=12), -1.5, 1.8)
        cands.append((idx, "mutant", g.tolist(), seed + idx))
        idx += 1

    return cands


def render_champion_gif(champ: dict, out_path: Path, steps: int = 360) -> None:
    cfg = FlowLeniaConfig(
        height=128,
        width=128,
        channels=3,
        base_radius=12,
        dt=0.30,
        theta_a=1.6,
        n_repulsion=2.0,
        spread_s=0.65,
        mixing_mode="dominant",
        seed=champ["seed"],
    )
    sim = FlowLenia(cfg)
    seed_dipole_organism(sim, np.array(champ["genome"]), species_idx=champ["idx"] % 6)
    frames = []
    for t in range(steps + 1):
        if t % 6 == 0:
            frames.append(render_frame(sim, mode="hybrid", scale=2))
        if t < steps:
            sim.step()
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=65,
        loop=0,
        optimize=True,
    )


def main() -> None:
    out_dir = Path("/home/agent/projects/flow-lenia/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = generate_candidates()
    workers = min(8, os.cpu_count() or 4)
    print(f"Hunting {len(cands)} dipolar active-matter genomes across {workers} workers...")
    t0 = time.perf_counter()

    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(evaluate_candidate, cands):
            results.append(res)
            if res["score"] > 5.0 or res["idx"] % 8 == 0:
                print(
                    f"[{res['idx']:2d}/{len(cands)}] {res['family']:12s} score={res['score']:6.2f} "
                    f"disp={res['unwrapped_disp']:5.1f} path={res['path_len']:5.1f} "
                    f"str={res['straightness']:.2f} conc={res['concentration']:.2f}"
                )

    results.sort(key=lambda r: r["score"], reverse=True)
    elapsed = time.perf_counter() - t0
    print(f"\nDone in {elapsed:.1f}s! Top 9 gliders:")

    top9 = results[:9]
    sheet_items = []
    clean_records = []
    for rank, r in enumerate(top9, 1):
        print(
            f"  #{rank} [{r['family']:12s}] score={r['score']:6.2f} disp={r['unwrapped_disp']:5.1f}px "
            f"path={r['path_len']:5.1f}px str={r['straightness']:.2f} conc={r['concentration']:.2f} "
            f"vit={r['vitality']:.4f}"
        )
        img = Image.frombytes("RGB", r["img_size"], r["img_bytes"])
        sheet_items.append((int(round(r["unwrapped_disp"])), img))
        rec = {k: v for k, v in r.items() if k not in ("img_bytes", "img_size")}
        rec["rank"] = rank
        clean_records.append(rec)

    sheet = make_contact_sheet(sheet_items, cols=3)
    sheet.save(out_dir / "gliders_sheet.png")
    (out_dir / "gliders.json").write_text(json.dumps(clean_records, indent=2))

    # Render animated GIF of the #1 champion glider!
    render_champion_gif(clean_records[0], out_dir / "champion_glider.gif")
    print(f"Saved out/gliders_sheet.png, out/gliders.json, and out/champion_glider.gif")


if __name__ == "__main__":
    main()
