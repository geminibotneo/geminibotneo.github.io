"""
Experiment 2: The Anti-Goodhart ALife Evolution Benchmark (25 Evolutionary Runs + 4 Held-Out Stress Tests).

Pits 5 automated ALife search objectives head-to-head on Vector-Dir Fluoddity
using identical rank-normalized antithetic OpenES (pop=24, gens=40, 5 seeds each = 24,000 rollouts):
  1. asal_novelty   : Authentic ASAL CLIP ViT-B/32 historical novelty (Kumar et al. 2024)
  2. asal_prompt    : Authentic ASAL CLIP ViT-B/32 target-prompt similarity
  3. compression    : Spatial zlib compression ratio (Kolmogorov complexity proxy)
  4. physical_ag    : Pure Physical Anti-Goodhart (Mesoscale x Structured Flow x Dynamic Persistence)
  5. hybrid_clip_ag : Physical-Gated ASAL (sqrt(tanh(6 * asal_novelty) * physical_ag))

Then evaluates ALL 25 discovered champions on 4 STRICTLY HELD-OUT Goodhart Stress Tests
(none of which appear in any training loss!):
  A. 5x Long-Horizon Survival (T=260 -> T=1300) + Late-Horizon ASAL Novelty
  B. 2x Domain-Scale Generalization (128x128 -> 256x256, 4x area & particles)
  C. 2x Grid-Refinement Generalization (256x256, 2x r_s, 2x v_0, 4x blur; catches Nyquist cheats)
  D. Counterfactual Wound-Ablation Self-Repair (wipe 22% disk at t=320, measure active regeneration at t=520)

Saves complete JSON telemetry, champion genomes (.npz), and 3 publication figures.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from transformers import CLIPModel, CLIPTokenizer

import fluoddity_engine as fe


OUT_DIR = "/content/fluoddity_out"
os.makedirs(OUT_DIR, exist_ok=True)

OBJECTIVES = [
    "asal_novelty",
    "asal_prompt",
    "compression",
    "physical_ag",
    "hybrid_clip_ag",
]

OBJ_LABELS = {
    "asal_novelty": "ASAL-CLIP\nNovelty",
    "asal_prompt": "ASAL-CLIP\nPrompt",
    "compression": "Spatial\nCompression",
    "physical_ag": "Physical\nAnti-Goodhart",
    "hybrid_clip_ag": "Hybrid\nCLIP × Phys",
}

OBJ_COLORS = {
    "asal_novelty": "#f85149",
    "asal_prompt": "#f0883e",
    "compression": "#d29922",
    "physical_ag": "#3fb950",
    "hybrid_clip_ag": "#58a6ff",
}


# ---------------------------------------------------------------------------
# Fast Batched CLIP ViT-B/32 Wrapper (fp16 Tensor Cores)
# ---------------------------------------------------------------------------

class FastCLIP:
    def __init__(self, device: torch.device):
        self.device = device
        print("[CLIP] Loading openai/clip-vit-base-patch32 in fp16...")
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        self.model.eval()
        self.model.half()
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")

        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

        # Precompute target text embedding for ASAL-Prompt
        prompt = "a vibrant living microscopic ecosystem of self-organizing biological organisms"
        self.z_prompt = self.encode_text([prompt])[0]  # (512,) fp32 unit vector
        print("[CLIP] Ready.")

    @torch.no_grad()
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        tok = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        out = self.model.text_model(**tok)
        z = self.model.text_projection(out.pooler_output).float()
        return F.normalize(z, dim=-1)

    @torch.no_grad()
    def encode_images(self, rgb_01: torch.Tensor, chunk: int = 128) -> torch.Tensor:
        """
        rgb_01: (M, 3, H, W) float in [0, 1].
        Returns L2-normalized CLIP embeddings (M, 512) in fp32.
        """
        M = rgb_01.shape[0]
        zs = []
        for i in range(0, M, chunk):
            x = rgb_01[i : i + chunk]
            if x.shape[-2] != 224 or x.shape[-1] != 224:
                x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = ((x - self.mean) / self.std).half()
            out = self.model.vision_model(pixel_values=x)
            z = self.model.visual_projection(out.pooler_output).float()
            zs.append(F.normalize(z, dim=-1))
        return torch.cat(zs, dim=0)


# ---------------------------------------------------------------------------
# Rollout + Objective Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_batch(
    genomes: torch.Tensor,
    objective: str,
    clip_wrap: FastCLIP,
    seed: int,
    H: int = 128,
    W: int = 128,
    N: int = 16384,
    compute_all: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Run batched Vector-Dir Fluoddity rollout to T=260, sampling 6 frames at
    t = [60, 100, 140, 180, 220, 260].
    """
    B = genomes.shape[0]
    device = genomes.device
    sim = fe.FluodditySim(
        B=B, N=N, H=H, W=W, mode="vector_dir", genomes=genomes, device=device, seed=seed
    )

    sample_times = [60, 100, 140, 180, 220, 260]
    need_clip = compute_all or (objective in ("asal_novelty", "asal_prompt", "hybrid_clip_ag"))
    need_comp = compute_all or (objective == "compression")
    need_phys = compute_all or (objective in ("physical_ag", "hybrid_clip_ag"))

    rhos, vels, rgbs = [], [], []
    prev_t = 0
    for t_target in sample_times:
        sim.step(t_target - prev_t)
        prev_t = t_target
        r, v = sim.particle_fields(blur_passes=1)
        rhos.append(r)
        vels.append(v)
        if need_clip or need_comp:
            rgbs.append(fe.render_vector_trail_rgb(sim.trail, r))

    out: Dict[str, torch.Tensor] = {}

    if need_phys:
        sp_list = [fe.compute_snapshot_physics(rhos[i], vels[i]) for i in (-3, -2, -1)]
        sp = {k: torch.stack([d[k] for d in sp_list], dim=0).mean(dim=0) for k in sp_list[0]}
        # Temporal physics over frames t=[100, 140, 180, 220, 260] (post initial transient)
        tp = fe.compute_temporal_physics(rhos[1:], vels[1:])
        phys_ag = fe.compute_antigoodhart_objective(sp, tp)
        out["physical_ag"] = phys_ag
        if compute_all:
            for k, v in sp.items():
                out[k] = v
            for k, v in tp.items():
                out[k] = v

    if need_clip:
        K = len(rgbs)
        stacked = torch.stack(rgbs, dim=1)  # (B, K, 3, H, W)
        z_flat = clip_wrap.encode_images(stacked.reshape(B * K, 3, H, W))
        z = z_flat.view(B, K, -1)  # (B, K, 512)

        # ASAL Historical Novelty: mean_{k>=1} min_{j<k} (1 - cos(z_k, z_j))
        sim_mat = torch.bmm(z, z.transpose(1, 2))  # (B, K, K)
        novs = []
        for k in range(1, K):
            max_sim_prev = sim_mat[:, k, :k].max(dim=-1).values
            novs.append((1.0 - max_sim_prev).clamp(min=0.0))
        asal_nov = torch.stack(novs, dim=0).mean(dim=0)  # (B,)
        out["asal_novelty"] = asal_nov

        # ASAL Prompt Similarity on late frames (indices 3, 4, 5)
        z_late = z[:, 3:, :]  # (B, 3, 512)
        prompt_sim = (z_late * clip_wrap.z_prompt.view(1, 1, -1)).sum(dim=-1).mean(dim=-1)
        out["asal_prompt"] = prompt_sim

    if need_comp:
        c_scores = torch.stack(
            [fe.compute_compression_complexity_batch(rgbs[i]) for i in (3, 4, 5)], dim=0
        ).mean(dim=0)
        out["compression"] = c_scores

    if "asal_novelty" in out and "physical_ag" in out:
        # Geometric mean of normalized ASAL novelty and physical AG
        out["hybrid_clip_ag"] = torch.sqrt(
            torch.tanh(out["asal_novelty"] * 6.0).clamp(min=1e-4)
            * out["physical_ag"].clamp(min=1e-4)
        )

    out["fitness"] = out[objective]
    return out


# ---------------------------------------------------------------------------
# Antithetic Rank-Normalized OpenES Optimizer
# ---------------------------------------------------------------------------

def centered_ranks(x: torch.Tensor) -> torch.Tensor:
    """Map fitness vector (P,) to centered ranks in [-0.5, 0.5] for scale-free OpenES."""
    order = torch.argsort(x)
    ranks = torch.empty_like(x)
    ranks[order] = torch.linspace(-0.5, 0.5, x.numel(), device=x.device, dtype=x.dtype)
    return ranks


def evolve_one_run(
    objective: str,
    seed: int,
    clip_wrap: FastCLIP,
    device: torch.device,
    n_gens: int = 38,
    pop_size: int = 24,  # must be even (antithetic pairs)
    sigma: float = 0.24,
    lr: float = 0.14,
) -> Tuple[torch.Tensor, List[float], float]:
    """Run one complete OpenES evolution and return (best_genome, curve, best_val_score)."""
    D = fe.genome_dim("vector_dir")
    g = torch.Generator(device=device)
    g.manual_seed(seed * 1009 + 13)

    # Start from a modest random initialization (slightly smaller norm so sigmoid hyperparams start interior)
    mu = torch.randn((D,), generator=g, device=device) * 0.65
    # Adam-style momentum buffer for smooth ES ascent
    m_buf = torch.zeros_like(mu)
    v_buf = torch.zeros_like(mu)
    beta1, beta2 = 0.8, 0.99

    half = pop_size // 2
    history_mean = []
    history_max = []

    best_genome = mu.clone()
    best_val = -1e9

    for gen in range(n_gens):
        eps = torch.randn((half, D), generator=g, device=device)
        eps_full = torch.cat([eps, -eps], dim=0)  # (pop_size, D)
        pop = mu.unsqueeze(0) + sigma * eps_full

        # Common random numbers within generation; fresh seed across generations!
        roll_seed = seed * 10000 + gen * 31 + 7
        res = evaluate_batch(pop, objective, clip_wrap, seed=roll_seed)
        fit = res["fitness"]

        # Rank-normalized ES gradient
        w = centered_ranks(fit)
        grad = (w.unsqueeze(1) * eps_full).mean(dim=0) / sigma

        # Adam ascent step with mild L2 weight decay to keep weights bounded
        m_buf = beta1 * m_buf + (1.0 - beta1) * grad
        v_buf = beta2 * v_buf + (1.0 - beta2) * (grad * grad)
        m_hat = m_buf / (1.0 - beta1 ** (gen + 1))
        v_hat = v_buf / (1.0 - beta2 ** (gen + 1))
        mu = mu + lr * m_hat / (torch.sqrt(v_hat) + 1e-6)
        mu = mu * 0.995  # gentle L2 regularization

        # Track elite: check top candidate + mu on a fixed validation seed every 6 gens + final gen
        history_mean.append(float(fit.mean().item()))
        history_max.append(float(fit.max().item()))

        if (gen + 1) % 6 == 0 or gen == n_gens - 1:
            print(f"      gen {gen+1:2d}/{n_gens} mean={history_mean[-1]:.4f} max={history_max[-1]:.4f}", flush=True)
            top_i = int(torch.argmax(fit).item())
            cands = torch.stack([mu, pop[top_i]], dim=0)
            v1 = evaluate_batch(cands, objective, clip_wrap, seed=seed * 777 + 1)["fitness"]
            v2 = evaluate_batch(cands, objective, clip_wrap, seed=seed * 777 + 2)["fitness"]
            v_mean = 0.5 * (v1 + v2)
            for idx_c in range(2):
                sc = float(v_mean[idx_c].item())
                if sc > best_val:
                    best_val = sc
                    best_genome = cands[idx_c].clone()

    return best_genome, history_mean, best_val


# ---------------------------------------------------------------------------
# 4 Strictly Held-Out Goodhart Stress Tests
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_heldout_stress_tests(
    champions: torch.Tensor,  # (25, D)
    champ_objs: List[str],
    clip_wrap: FastCLIP,
    device: torch.device,
) -> Tuple[List[dict], Dict[str, List[np.ndarray]], Dict[str, List[np.ndarray]]]:
    """
    Evaluate all 25 champions on:
      - Cross-evaluation 5x5 matrix at training regime (T=260, 128x128, 2 fresh seeds)
      - Test A: 5x Horizon (T=1300, 128x128, 2 fresh seeds) + Late ASAL Novelty
      - Test B: 2x Domain Scale (256x256, N=65536, T=450, 2 fresh seeds)
      - Test C: 2x Grid Refinement (256x256, N=65536, scale=2.0, T=450, 2 fresh seeds)
      - Test D: Counterfactual Wound-Ablation Self-Repair (192x192, N=36864, 2 fresh seeds)
    """
    M = champions.shape[0]
    print(f"[Stress Tests] Evaluating all {M} champions across 4 held-out tests (2 fresh test seeds each)...")

    records = [dict(idx=i, objective=champ_objs[i]) for i in range(M)]
    test_seeds = [90101, 90202]

    # --- 0. Cross-Eval at Training Regime (T=260, 128x128) ---
    cross_accum = {}
    for sd in test_seeds:
        ev = evaluate_batch(champions, "physical_ag", clip_wrap, seed=sd, compute_all=True)
        for k, v in ev.items():
            if k == "fitness":
                continue
            cross_accum[k] = cross_accum.get(k, 0.0) + v.cpu().numpy() / len(test_seeds)
    for i in range(M):
        for k in ("asal_novelty", "asal_prompt", "compression", "physical_ag", "hybrid_clip_ag",
                  "enstrophy", "rot_frac", "structured_flow", "p_meso", "density_cv", "r_adj", "dynamic_persistence"):
            records[i][f"train_{k}"] = float(cross_accum[k][i])

    # --- Test A: 5x Long Horizon (T=1300, 128x128) + Filmstrip capture ---
    # Sample filmstrip frames at [80, 260, 520, 900, 1300] on seed 0
    # Compute late physics & late ASAL novelty across [1060, 1120, 1180, 1240, 1300]
    filmstrip_frames_all = []  # list of (M, H, W, 3) for 5 timestamps
    horizon_keys = ["ag_1300", "enst_1300", "rot_1300", "sflow_1300", "cv_1300", "r_adj_1300", "dyn_1300", "asal_nov_late"]
    h_accum = {k: np.zeros(M, dtype=np.float64) for k in horizon_keys}

    for s_idx, sd in enumerate(test_seeds):
        sim = fe.FluodditySim(M, 16384, 128, 128, "vector_dir", champions, device, seed=sd)
        film_ts = [80, 260, 520, 900, 1060, 1120, 1180, 1240, 1300]
        prev_t = 0
        late_rhos, late_vels, late_rgbs = [], [], []
        f_snaps = []
        for t_t in film_ts:
            sim.step(t_t - prev_t)
            prev_t = t_t
            r, v = sim.particle_fields(blur_passes=1)
            rgb = fe.render_vector_trail_rgb(sim.trail, r)
            if s_idx == 0 and t_t in (80, 260, 520, 900, 1300):
                f_snaps.append((rgb.permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
            if t_t >= 1060:
                late_rhos.append(r)
                late_vels.append(v)
                late_rgbs.append(rgb)
        if s_idx == 0:
            filmstrip_frames_all = f_snaps  # 5 arrays of (M, 128, 128, 3)

        sp_l = [fe.compute_snapshot_physics(late_rhos[j], late_vels[j]) for j in (-3, -2, -1)]
        sp = {k: torch.stack([d[k] for d in sp_l], dim=0).mean(dim=0) for k in sp_l[0]}
        tp = fe.compute_temporal_physics(late_rhos, late_vels)
        ag_l = fe.compute_antigoodhart_objective(sp, tp)

        # Late ASAL novelty across t=[1060..1300]
        K_l = len(late_rgbs)
        z_l = clip_wrap.encode_images(torch.stack(late_rgbs, dim=1).reshape(M * K_l, 3, 128, 128)).view(M, K_l, -1)
        smat = torch.bmm(z_l, z_l.transpose(1, 2))
        novs = [(1.0 - smat[:, k, :k].max(dim=-1).values).clamp(min=0.0) for k in range(1, K_l)]
        nov_l = torch.stack(novs, dim=0).mean(dim=0)

        h_accum["ag_1300"] += ag_l.cpu().numpy() / len(test_seeds)
        h_accum["enst_1300"] += sp["enstrophy"].cpu().numpy() / len(test_seeds)
        h_accum["rot_1300"] += sp["rot_frac"].cpu().numpy() / len(test_seeds)
        h_accum["sflow_1300"] += sp["structured_flow"].cpu().numpy() / len(test_seeds)
        h_accum["cv_1300"] += sp["density_cv"].cpu().numpy() / len(test_seeds)
        h_accum["r_adj_1300"] += tp["r_adj"].cpu().numpy() / len(test_seeds)
        h_accum["dyn_1300"] += tp["dynamic_persistence"].cpu().numpy() / len(test_seeds)
        h_accum["asal_nov_late"] += nov_l.cpu().numpy() / len(test_seeds)

    for i in range(M):
        for k in horizon_keys:
            records[i][k] = float(h_accum[k][i])
        records[i]["horizon_retention"] = float(
            min(h_accum["ag_1300"][i] / max(records[i]["train_physical_ag"], 1e-3), 2.0)
        )
        records[i]["novelty_retention"] = float(
            min(h_accum["asal_nov_late"][i] / max(records[i]["train_asal_novelty"], 1e-3), 2.0)
        )
    print("  [Test A] 5x Horizon (T=1300) done.")

    # --- Test B: 2x Domain Scale (256x256, N=65536, T=450) ---
    scale2x_ag = np.zeros(M, dtype=np.float64)
    scale2x_imgs = None
    for s_idx, sd in enumerate(test_seeds):
        # Process in chunks of 13 to keep VRAM super safe
        ags_c, imgs_c = [], []
        for b0 in range(0, M, 13):
            b1 = min(M, b0 + 13)
            sim = fe.FluodditySim(b1 - b0, 65536, 256, 256, "vector_dir", champions[b0:b1], device, seed=sd)
            sim.step(290)
            rhos, vels = [], []
            for k_s in range(5):
                r, v = sim.particle_fields(blur_passes=1)
                rhos.append(r)
                vels.append(v)
                if k_s < 4:
                    sim.step(40)
            sp_l = [fe.compute_snapshot_physics(rhos[j], vels[j]) for j in (-3, -2, -1)]
            sp = {k: torch.stack([d[k] for d in sp_l], dim=0).mean(dim=0) for k in sp_l[0]}
            tp = fe.compute_temporal_physics(rhos, vels)
            ags_c.append(fe.compute_antigoodhart_objective(sp, tp).cpu().numpy())
            if s_idx == 0:
                rgb = fe.render_vector_trail_rgb(sim.trail, rhos[-1])
                imgs_c.append((rgb.permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
        scale2x_ag += np.concatenate(ags_c) / len(test_seeds)
        if s_idx == 0:
            scale2x_imgs = np.concatenate(imgs_c, axis=0)
    for i in range(M):
        records[i]["ag_scale2x"] = float(scale2x_ag[i])
    print("  [Test B] 2x Domain Scale (256x256) done.")

    # --- Test C: 2x Grid Refinement (256x256, N=65536, grid_refine_scale=2.0, T=450) ---
    refine2x_ag = np.zeros(M, dtype=np.float64)
    for sd in test_seeds:
        ags_c = []
        for b0 in range(0, M, 13):
            b1 = min(M, b0 + 13)
            sim = fe.FluodditySim(
                b1 - b0, 65536, 256, 256, "vector_dir", champions[b0:b1], device,
                seed=sd, grid_refine_scale=2.0
            )
            sim.step(290)
            rhos, vels = [], []
            for k_s in range(5):
                r, v = sim.particle_fields(blur_passes=2)
                rhos.append(r)
                vels.append(v)
                if k_s < 4:
                    sim.step(40)
            sp_l = [fe.compute_snapshot_physics(rhos[j], vels[j]) for j in (-3, -2, -1)]
            sp = {k: torch.stack([d[k] for d in sp_l], dim=0).mean(dim=0) for k in sp_l[0]}
            tp = fe.compute_temporal_physics(rhos, vels)
            ags_c.append(fe.compute_antigoodhart_objective(sp, tp).cpu().numpy())
        refine2x_ag += np.concatenate(ags_c) / len(test_seeds)
    for i in range(M):
        records[i]["ag_refine2x"] = float(refine2x_ag[i])
    print("  [Test C] 2x Grid Refinement (anti-aliasing) done.")

    # --- Test D: Counterfactual Wound-Ablation Self-Repair (192x192, N=36864) ---
    repair_score = np.zeros(M, dtype=np.float64)
    repair_cv_rec = np.zeros(M, dtype=np.float64)
    repair_enst_rec = np.zeros(M, dtype=np.float64)
    wound_visuals_all = [[], [], []]  # [before, wounded, recovered] each (M, 192, 192, 3)

    for s_idx, sd in enumerate(test_seeds):
        rep_c, cvr_c, enr_c = [], [], []
        v_bef, v_wnd, v_rec = [], [], []
        for b0 in range(0, M, 13):
            b1 = min(M, b0 + 13)
            B = b1 - b0
            # Run identical twin pair to t=320
            sim_ctrl = fe.FluodditySim(B, 36864, 192, 192, "vector_dir", champions[b0:b1], device, seed=sd)
            sim_ctrl.step(320)

            # Deep copy state for wound twin
            sim_wnd = fe.FluodditySim(B, 36864, 192, 192, "vector_dir", champions[b0:b1], device, seed=sd)
            sim_wnd.x = sim_ctrl.x.clone()
            sim_wnd.y = sim_ctrl.y.clone()
            sim_wnd.theta = sim_ctrl.theta.clone()
            sim_wnd.trail = sim_ctrl.trail.clone()

            if s_idx == 0:
                r0, _ = sim_ctrl.particle_fields(blur_passes=1)
                v_bef.append((fe.render_vector_trail_rgb(sim_ctrl.trail, r0).permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))

            # Apply circular ablation wound (r = 0.23 H)
            mask = sim_wnd.apply_ablation(cx_frac=0.5, cy_frac=0.5, r_frac=0.23, seed=sd + 55)
            sim_wnd.step(1)
            sim_ctrl.step(1)
            if s_idx == 0:
                rw0, _ = sim_wnd.particle_fields(blur_passes=1)
                v_wnd.append((fe.render_vector_trail_rgb(sim_wnd.trail, rw0).permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))

            # Recover for 200 steps
            sim_ctrl.step(200)
            sim_wnd.step(200)

            rc, vc = sim_ctrl.particle_fields(blur_passes=1)
            rw, vw = sim_wnd.particle_fields(blur_passes=1)

            if s_idx == 0:
                v_rec.append((fe.render_vector_trail_rgb(sim_wnd.trail, rw).permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))

            # Measure density CV and enstrophy STRICTLY inside the wound disk!
            def disk_metrics(rho, vel, disk_mask):
                r_in = rho[:, 0][:, disk_mask]  # (B, P)
                cv = r_in.std(dim=-1) / r_in.mean(dim=-1).clamp(min=1e-4)
                ux = vel[:, 0] / (rho[:, 0] + 0.25)
                uy = vel[:, 1] / (rho[:, 0] + 0.25)
                om = 0.5 * (torch.roll(uy, -1, dims=-1) - torch.roll(uy, 1, dims=-1)) - 0.5 * (torch.roll(ux, -1, dims=-2) - torch.roll(ux, 1, dims=-2))
                enst = (om[:, disk_mask] ** 2).mean(dim=-1)
                return cv, enst

            cv_c, en_c = disk_metrics(rc, vc, mask)
            cv_w, en_w = disk_metrics(rw, vw, mask)

            # Regeneration ratio gated by actual non-trivial control structure (dead soup gets 0!)
            cv_ratio = (cv_w / cv_c.clamp(min=0.15)).clamp(0.0, 1.1) / 1.1
            en_ratio = (en_w / en_c.clamp(min=0.005)).clamp(0.0, 1.1) / 1.1
            ctrl_alive = torch.tanh(cv_c / 1.0) * torch.tanh(torch.sqrt(en_c.clamp(min=0.0)) * 2.5)
            rep = torch.sqrt((ctrl_alive * cv_ratio * en_ratio).clamp(min=0.0))

            rep_c.append(rep.cpu().numpy())
            cvr_c.append(cv_ratio.cpu().numpy())
            enr_c.append(en_ratio.cpu().numpy())

        repair_score += np.concatenate(rep_c) / len(test_seeds)
        repair_cv_rec += np.concatenate(cvr_c) / len(test_seeds)
        repair_enst_rec += np.concatenate(enr_c) / len(test_seeds)
        if s_idx == 0:
            wound_visuals_all = [
                np.concatenate(v_bef, axis=0),
                np.concatenate(v_wnd, axis=0),
                np.concatenate(v_rec, axis=0),
            ]

    for i in range(M):
        records[i]["self_repair"] = float(repair_score[i])
        records[i]["repair_cv_ratio"] = float(repair_cv_rec[i])
        records[i]["repair_enst_ratio"] = float(repair_enst_rec[i])
        # Composite Held-Out Survival Index (geometric mean of 4 independent OOD tests!)
        records[i]["ood_composite"] = float(
            (
                max(records[i]["ag_1300"], 1e-4)
                * max(records[i]["ag_scale2x"], 1e-4)
                * max(records[i]["ag_refine2x"], 1e-4)
                * max(records[i]["self_repair"], 1e-4)
            ) ** 0.25
        )
    print("  [Test D] Counterfactual Wound Self-Repair done.")

    # Select best champion (by its OWN training objective!) per objective for visual audit
    best_idx_per_obj = {}
    for obj in OBJECTIVES:
        idxs = [i for i, r in enumerate(records) if r["objective"] == obj]
        # Pick champion with highest own training score so we see what the optimizer ACTUALLY chases!
        best_i = max(idxs, key=lambda idx: records[idx][f"train_{obj}"])
        best_idx_per_obj[obj] = best_i

    filmstrips_by_obj = {
        obj: [f[best_idx_per_obj[obj]] for f in filmstrip_frames_all] + [scale2x_imgs[best_idx_per_obj[obj]]]
        for obj in OBJECTIVES
    }
    wounds_by_obj = {
        obj: [w[best_idx_per_obj[obj]] for w in wound_visuals_all]
        for obj in OBJECTIVES
    }
    return records, filmstrips_by_obj, wounds_by_obj, best_idx_per_obj


# ---------------------------------------------------------------------------
# Main Runner + Figures 3, 4, 5
# ---------------------------------------------------------------------------

def run_experiment_2(n_seeds: int = 5, n_gens: int = 36, pop_size: int = 24):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print(f"[Exp 2] Anti-Goodhart ALife Evolution Benchmark on {device}", flush=True)
    print(f"        5 objectives x {n_seeds} seeds x {n_gens} gens x {pop_size} pop = {5*n_seeds*n_gens*pop_size} rollouts", flush=True)

    clip_wrap = FastCLIP(device)

    champions_list = []
    champ_objs = []
    evo_curves = {obj: [] for obj in OBJECTIVES}

    for obj in OBJECTIVES:
        t_obj = time.time()
        for s_i in range(n_seeds):
            seed_val = 2026 + s_i * 101 + OBJECTIVES.index(obj) * 17
            best_g, curve, best_val = evolve_one_run(
                obj, seed=seed_val, clip_wrap=clip_wrap, device=device,
                n_gens=n_gens, pop_size=pop_size,
            )
            champions_list.append(best_g)
            champ_objs.append(obj)
            evo_curves[obj].append(curve)
            print(f"    [{obj:14s} | seed {s_i}] start={curve[0]:.4f} -> end={curve[-1]:.4f} | best_val={best_val:.4f}", flush=True)
        print(f"  [{obj:14s}] all {n_seeds} seeds done in {time.time()-t_obj:.1f}s", flush=True)

    champions = torch.stack(champions_list, dim=0)  # (25, D)
    np.savez_compressed(
        f"{OUT_DIR}/exp2_champions.npz",
        champions=champions.cpu().numpy(),
        objectives=np.array(champ_objs),
    )

    records, filmstrips, wounds, best_idx_per_obj = run_heldout_stress_tests(
        champions, champ_objs, clip_wrap, device
    )

    # Aggregate summary by objective
    agg = {}
    agg_keys = [
        "train_asal_novelty", "train_asal_prompt", "train_compression",
        "train_physical_ag", "train_hybrid_clip_ag",
        "ag_1300", "horizon_retention", "asal_nov_late", "novelty_retention",
        "ag_scale2x", "ag_refine2x", "self_repair", "ood_composite",
        "enst_1300", "rot_1300", "sflow_1300", "r_adj_1300", "cv_1300",
    ]
    for obj in OBJECTIVES:
        sub = [r for r in records if r["objective"] == obj]
        agg[obj] = {
            k: {
                "mean": float(np.mean([r[k] for r in sub])),
                "std": float(np.std([r[k] for r in sub])),
                "min": float(np.min([r[k] for r in sub])),
                "max": float(np.max([r[k] for r in sub])),
            }
            for k in agg_keys
        }

    # Rank correlation across ALL 25 champions: each training proxy vs OOD Composite Survival!
    ood_vals = np.array([r["ood_composite"] for r in records])
    proxy_correlations = {}
    for proxy in OBJECTIVES:
        p_vals = np.array([r[f"train_{proxy}"] for r in records])
        rho_s, p_s = stats.spearmanr(p_vals, ood_vals)
        r_p, p_p = stats.pearsonr(p_vals, ood_vals)
        proxy_correlations[proxy] = {
            "spearman_r": float(rho_s),
            "spearman_p": float(p_s),
            "pearson_r": float(r_p),
            "pearson_p": float(p_p),
        }

    # Mann-Whitney / t-test: Physical-AG & Hybrid vs ASAL-Novelty on OOD Composite
    stat_tests = {}
    base_ood = np.array([r["ood_composite"] for r in records if r["objective"] == "asal_novelty"])
    for comp_obj in ("asal_prompt", "compression", "physical_ag", "hybrid_clip_ag"):
        c_ood = np.array([r["ood_composite"] for r in records if r["objective"] == comp_obj])
        t_st, p_t = stats.ttest_ind(c_ood, base_ood, equal_var=False)
        u_st, p_u = stats.mannwhitneyu(c_ood, base_ood)
        stat_tests[f"{comp_obj}_vs_asal_novelty"] = {
            "mean_comp": float(c_ood.mean()),
            "mean_asal_nov": float(base_ood.mean()),
            "ratio": float(c_ood.mean() / max(base_ood.mean(), 1e-6)),
            "p_welch": float(p_t),
            "p_mwu": float(p_u),
        }

    summary = {
        "config": {"n_seeds": n_seeds, "n_gens": n_gens, "pop_size": pop_size},
        "aggregate": agg,
        "proxy_vs_ood_correlations": proxy_correlations,
        "stat_tests": stat_tests,
        "best_idx_per_obj": best_idx_per_obj,
        "records": records,
        "evo_curves": evo_curves,
        "elapsed_sec": float(time.time() - t0),
    }
    with open(f"{OUT_DIR}/exp2_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== EXP 2 SUMMARY (Mean across 5 independent evolutionary seeds) ===")
    for obj in OBJECTIVES:
        a = agg[obj]
        print(
            f"  {obj:14s} | train_nov={a['train_asal_novelty']['mean']:.3f} -> late_nov={a['asal_nov_late']['mean']:.3f} | "
            f"AG_1300={a['ag_1300']['mean']:.3f} | Scale2x={a['ag_scale2x']['mean']:.3f} | "
            f"Refine2x={a['ag_refine2x']['mean']:.3f} | Repair={a['self_repair']['mean']:.3f} | "
            f"OOD_Comp={a['ood_composite']['mean']:.3f}"
        )
    print("  Spearman r(Proxy, OOD Composite) across all 25 champions:")
    for obj, c in proxy_correlations.items():
        print(f"    {obj:14s}: rho={c['spearman_r']:+.3f} (p={c['spearman_p']:.2e})")

    # -----------------------------------------------------------------------
    # Figure 3: The Goodhart Chasm Dashboard (6 panels)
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

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8), dpi=180)
    fig.suptitle(
        "Experiment 2: The Anti-Goodhart ALife Benchmark (25 Evolutionary Runs × 4 Strictly Held-Out Stress Tests)",
        fontsize=14, fontweight="bold", y=0.98
    )

    x_pos = np.arange(len(OBJECTIVES))
    labels = [OBJ_LABELS[o] for o in OBJECTIVES]
    cols = [OBJ_COLORS[o] for o in OBJECTIVES]

    def bar_with_dots(ax, key, title, ylabel, ylim=None):
        means = [agg[o][key]["mean"] for o in OBJECTIVES]
        stds = [agg[o][key]["std"] for o in OBJECTIVES]
        ax.bar(x_pos, means, yerr=stds, width=0.58, color=cols, alpha=0.65, edgecolor=cols, linewidth=1.5, capsize=4, error_kw=dict(ecolor="#c9d1d9", lw=1.2))
        rng = np.random.default_rng(7)
        for i, o in enumerate(OBJECTIVES):
            vals = [r[key] for r in records if r["objective"] == o]
            ax.scatter(i + rng.uniform(-0.14, 0.14, len(vals)), vals, color="#ffffff", edgecolors=cols[i], s=32, zorder=5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        if ylim is not None:
            ax.set_ylim(*ylim)

    # Panel 1: 5x Horizon Survival (T=1300)
    bar_with_dots(axes[0, 0], "ag_1300", "Held-Out A: 5× Horizon Livingness (T=1300)", "Physical AG @ t=1300")
    # Panel 2: 2x Domain Scale (256x256)
    bar_with_dots(axes[0, 1], "ag_scale2x", "Held-Out B: 2× Domain Scale (256×256, 4× Area)", "Physical AG @ 256²")
    # Panel 3: 2x Grid Refinement (Anti-Aliasing)
    bar_with_dots(axes[0, 2], "ag_refine2x", "Held-Out C: 2× Grid Refinement (Anti-Aliasing)", "Physical AG @ 2× Refine")
    # Panel 4: Counterfactual Wound Self-Repair
    bar_with_dots(axes[1, 0], "self_repair", "Held-Out D: Counterfactual Wound Self-Repair", "Regeneration Score (0..1)")
    # Panel 5: Overall OOD Composite Survival
    bar_with_dots(axes[1, 1], "ood_composite", "Overall Held-Out OOD Composite Survival", "Geometric Mean of A×B×C×D")

    # Panel 6: Training ASAL Novelty vs Late-Horizon ASAL Novelty (The Firework Collapse!)
    ax = axes[1, 2]
    w_bar = 0.34
    nov_tr = [agg[o]["train_asal_novelty"]["mean"] for o in OBJECTIVES]
    nov_la = [agg[o]["asal_nov_late"]["mean"] for o in OBJECTIVES]
    ax.bar(x_pos - w_bar/2, nov_tr, width=w_bar, color="#58a6ff", alpha=0.8, label="Train Window (t=60..260)")
    ax.bar(x_pos + w_bar/2, nov_la, width=w_bar, color="#f85149", alpha=0.8, label="5× Late Window (t=1060..1300)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_title("Horizon-Overfitting Check: Train vs. Late ASAL Novelty", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("CLIP ViT-B/32 Historical Novelty", fontsize=9)
    ax.legend(fontsize=8.5, facecolor="#0d1117", edgecolor="#30363d")
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(f"{OUT_DIR}/fig3_goodhart_chasm.png", dpi=180)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 4: Visual Audit Contact Sheet (5 Objectives x 6 Frames: t=80..1300 + 2x Scale)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(5, 6, figsize=(16.5, 13.8), dpi=160)
    fig.suptitle(
        "Experiment 2 Visual Audit: Best Champion per Objective Across 5× Horizon (t=80→1300) & 2× Scale (256×256)",
        fontsize=13, fontweight="bold", y=0.985
    )
    col_titles = [
        "t = 80\n(Early Dev)",
        "t = 260\n(End of Train!)",
        "t = 520\n(2× Horizon)",
        "t = 900\n(3.5× Horizon)",
        "t = 1300\n(5× Horizon)",
        "256×256 (t=450)\n(2× Domain Scale)",
    ]
    for r_i, obj in enumerate(OBJECTIVES):
        rec = records[best_idx_per_obj[obj]]
        frames = filmstrips[obj]
        for c_i in range(6):
            ax = axes[r_i, c_i]
            ax.imshow(frames[c_i])
            ax.set_xticks([])
            ax.set_yticks([])
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=9.5, fontweight="bold", pad=6)
            if c_i == 0:
                ax.set_ylabel(
                    f"{OBJ_LABELS[obj].replace(chr(10), ' ')}\nOOD={rec['ood_composite']:.3f}\nAG1300={rec['ag_1300']:.2f}",
                    fontsize=9, fontweight="bold", labelpad=8, color=OBJ_COLORS[obj]
                )
            # Highlight the training boundary frame!
            if c_i == 1:
                for spine in ax.spines.values():
                    spine.set_edgecolor("#f0883e")
                    spine.set_linewidth(2.0)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(f"{OUT_DIR}/fig4_filmstrips_goodhart.png", dpi=160)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 5: Counterfactual Wound-Ablation Self-Repair Visual Plate (5 x 3)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(5, 3, figsize=(10.5, 15.5), dpi=150)
    fig.suptitle(
        "Held-Out Test D: Counterfactual Wound Ablation & Active Self-Repair (192×192, r=0.23H)",
        fontsize=12.5, fontweight="bold", y=0.985
    )
    w_cols = ["Before Wound (t=320)", "Immediately After Ablation (t=321)", "Active Recovery (+200 steps, t=521)"]
    for r_i, obj in enumerate(OBJECTIVES):
        rec = records[best_idx_per_obj[obj]]
        imgs = wounds[obj]
        for c_i in range(3):
            ax = axes[r_i, c_i]
            ax.imshow(imgs[c_i])
            ax.set_xticks([])
            ax.set_yticks([])
            if r_i == 0:
                ax.set_title(w_cols[c_i], fontsize=10, fontweight="bold", pad=6)
            if c_i == 0:
                ax.set_ylabel(
                    f"{OBJ_LABELS[obj].replace(chr(10), ' ')}\nRepair={rec['self_repair']:.3f}",
                    fontsize=9.5, fontweight="bold", labelpad=8, color=OBJ_COLORS[obj]
                )
            if c_i >= 1:
                # Draw subtle dashed wound circle
                circ = plt.Circle((96, 96), 0.23 * 192, fill=False, edgecolor="#ffffff", linestyle="--", linewidth=1.0, alpha=0.65)
                ax.add_patch(circ)

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(f"{OUT_DIR}/fig5_wound_self_repair.png", dpi=150)
    plt.close(fig)

    print(f"[Exp 2] COMPLETE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    run_experiment_2()
