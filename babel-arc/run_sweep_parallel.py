#!/usr/bin/env python3
"""
Parallel multi-seed launcher for Project Babel Phase 1 on Colab L4 GPU.
Runs 3 seeds concurrently per condition wave (3 processes sharing 24 GB L4 VRAM)
to cut wall-clock time & CCU spend ~3x while checkpointing after every wave.
"""

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch

sys.path.insert(0, "/content")
import phase1_babel as pb


CONDITIONS = [
    "vanilla",
    "lazy",
    "impatient",
    "lazimpa_gentle",
    "lazimpa",
    "uniform_vanilla",
    "uniform_lazimpa",
]
SEEDS = [42, 137, 2026]
STEPS = 5000
LAM = 0.08
OUT_PATH = "/content/babel_phase1_full.json"


def worker(cond: str, seed: int):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = pb.RunConfig(
        world="compositional",
        condition=cond,
        seed=seed,
        steps=STEPS,
        length_penalty=LAM,
    )
    res = pb.run_single(cfg, device, log_every=2500)
    return res


def main():
    t0 = time.time()
    print(
        f"Project Babel Phase 1 Full Sweep: {len(CONDITIONS)} conditions x {len(SEEDS)} seeds = "
        f"{len(CONDITIONS)*len(SEEDS)} runs ({STEPS} steps each)",
        flush=True,
    )
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)

    ctx = mp.get_context("spawn")
    all_results = []
    done_keys = set()
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH) as f:
            prev = json.load(f)
        all_results = prev.get("results", [])
        done_keys = {(r["config"]["condition"], r["config"]["seed"]) for r in all_results}
        print(f"Resuming from {OUT_PATH}: {len(done_keys)} runs already complete.", flush=True)

    for w_idx, cond in enumerate(CONDITIONS, 1):
        pending_seeds = [s for s in SEEDS if (cond, s) not in done_keys]
        if not pending_seeds:
            print(f"\n>>> Wave {w_idx}/{len(CONDITIONS)}: condition='{cond}' ALREADY DONE (skipping) <<<", flush=True)
            continue
        tw = time.time()
        print(f"\n>>> Wave {w_idx}/{len(CONDITIONS)}: condition='{cond}' ({len(pending_seeds)} parallel seeds) <<<", flush=True)
        wave_res = []
        with ProcessPoolExecutor(max_workers=len(pending_seeds), mp_context=ctx) as ex:
            futs = {ex.submit(worker, cond, s): s for s in pending_seeds}
            for fut in as_completed(futs):
                s = futs[fut]
                r = fut.result()
                wave_res.append(r)
                print(
                    f"  DONE [{cond:15s}|s{s}] ({r['elapsed_sec']}s) "
                    f"wAcc={r['weighted_acc']:.3f} uAcc={r['unweighted_acc']:.3f} "
                    f"wLen={r['weighted_raw_len']:.2f}(eff={r['weighted_eff_len']:.2f}) "
                    f"rhoRaw={r['rho_zla_raw']:+.3f} rhoEff={r['rho_zla_eff']:+.3f} "
                    f"zs={r['zeroshot_exact_acc']:.3f}(attr={r['zeroshot_attr_acc']:.3f}) "
                    f"topsim={r['topsim_all']:.3f} posdis={r['posdis']:.3f}",
                    flush=True,
                )
        wave_res.sort(key=lambda r: r["config"]["seed"])
        all_results.extend(wave_res)
        with open(OUT_PATH, "w") as f:
            json.dump(
                {
                    "meta": {
                        "world": "compositional",
                        "conditions": CONDITIONS,
                        "seeds": SEEDS,
                        "steps": STEPS,
                        "lam": LAM,
                        "elapsed_sec": round(time.time() - t0, 1),
                    },
                    "results": all_results,
                },
                f,
            )
        print(f"  Wave '{cond}' finished in {time.time()-tw:.1f}s (total {time.time()-t0:.1f}s), checkpointed.", flush=True)

    print(f"\nALL 21 RUNS COMPLETE in {time.time()-t0:.1f}s! Saved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
