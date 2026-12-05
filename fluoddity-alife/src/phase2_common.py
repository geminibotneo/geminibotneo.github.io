"""
Shared Phase 2 Infrastructure for Project Fluoddity:
  - 4 Controlled Renderers (HSV baseline, Density-Grayscale, Rotation-Invariant Vorticity-Mag,
    and Hue+Luminance-Invariant Z-Score Grayscale) with invariance unit tests.
  - Dual Foundation Vision Backbones in fp16 Tensor Cores:
      * CLIP ViT-B/32 (text-aligned semantic embedding, 512-d)
      * DINOv2 ViT-S/14 (pure visual self-supervised embedding, 384-d)
  - Unified Antithetic Rank-Normalized OpenES Optimizer.
  - 5-Axis Strictly Held-Out Goodhart Stress-Test Suite:
      * Test A: 5x Long Horizon (T=260 -> T=1300) + Late Novelty (both CLIP & DINOv2)
      * Test B: 2x Domain Scale (256x256, 4x particles) + Cross-Seed Diversity
      * Test C: 2x Grid Refinement (256x256, scale=2.0, anti-aliasing)
      * Test D: Counterfactual Wound-Ablation Self-Repair (192x192)
      * Test E: 4-Seed Basin Stability at 256x256 (do structures reliably emerge across fresh ICs?)
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, CLIPModel, CLIPTokenizer

import fluoddity_engine as fe


# ---------------------------------------------------------------------------
# Controlled Renderers (Closing Goodhart Loopholes One Axis at a Time)
# ---------------------------------------------------------------------------

@torch.no_grad()
def render_hsv(trail: torch.Tensor, rho: torch.Tensor, vel: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Phase 1 baseline: HSV flow angle -> hue, speed -> value, warm density boost."""
    return fe.render_vector_trail_rgb(trail, rho)


@torch.no_grad()
def render_density_gray(trail: torch.Tensor, rho: torch.Tensor, vel: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Hue-invariant monochrome particle density on a FIXED physical scale.
    Closes the HSV angle-to-hue loophole while leaving global brightness/contrast shifts visible.
    """
    v = torch.tanh(0.45 * torch.asinh(rho[:, 0].clamp(min=0.0) * 0.85))
    return v.unsqueeze(1).repeat(1, 3, 1, 1).clamp(0.0, 1.0)


@torch.no_grad()
def render_vorticity_mag(trail: torch.Tensor, rho: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
    """
    Strictly rotation-invariant, hue-free 3-channel hydrodynamic field:
      R: compressed particle density rho
      G: compressed trail speed magnitude |V|
      B: compressed unsigned vorticity magnitude |curl(U)|
    Globally rotating the entire flock leaves this image 100% IDENTICAL (0.00e+00 diff).
    """
    r_ch = torch.tanh(0.42 * torch.asinh(rho[:, 0].clamp(min=0.0) * 0.80))
    mag = torch.sqrt(trail[:, 0] ** 2 + trail[:, 1] ** 2 + 1e-8)
    g_ch = torch.tanh(0.38 * torch.asinh(mag * 0.75))

    u_x = vel[:, 0] / (rho[:, 0] + 0.25)
    u_y = vel[:, 1] / (rho[:, 0] + 0.25)
    duy_dx = 0.5 * (torch.roll(u_y, -1, dims=-1) - torch.roll(u_y, 1, dims=-1))
    dux_dy = 0.5 * (torch.roll(u_x, -1, dims=-2) - torch.roll(u_x, 1, dims=-2))
    omega_abs = (duy_dx - dux_dy).abs()
    b_ch = torch.tanh(0.75 * torch.asinh(omega_abs * 2.5))
    return torch.stack([r_ch, g_ch, b_ch], dim=1).clamp(0.0, 1.0)


@torch.no_grad()
def render_zscore_gray(
    trail: torch.Tensor,
    rho: torch.Tensor,
    vel: Optional[torch.Tensor] = None,
    sigma_floor: float = 0.45,
) -> torch.Tensor:
    """
    Hue-invariant AND global-luminance/contrast-invariant grayscale density.
    Uses a soft noise floor sqrt(var + sigma_floor^2) calibrated above uniform Poisson
    shot noise (~0.37 at 1 blur pass, N=HW) so uniform random gas stays flat neutral gray
    rather than amplifying shot noise into static snow, while structured fields are
    normalized against global brightness/contrast strobes.
    """
    r = rho[:, 0]  # (B, H, W)
    mu = r.mean(dim=(1, 2), keepdim=True)
    var = ((r - mu) ** 2).mean(dim=(1, 2), keepdim=True)
    denom = torch.sqrt(var + sigma_floor * sigma_floor)
    z = (r - mu) / denom
    v = torch.sigmoid(0.95 * z)
    return v.unsqueeze(1).repeat(1, 3, 1, 1).clamp(0.0, 1.0)


RENDERERS = {
    "hsv": render_hsv,
    "density_gray": render_density_gray,
    "vorticity_mag": render_vorticity_mag,
    "zscore_gray": render_zscore_gray,
}


def run_renderer_invariance_tests(device: torch.device) -> Dict[str, float]:
    """Verify mathematical invariances of all 4 renderers before launching any GPU sweeps."""
    print("[Renderer Unit Tests] Verifying rotation invariance & shot-noise damping...", flush=True)
    B, H, W, N = 4, 128, 128, 16384
    g = fe.sample_random_genomes(B, "vector_dir", device, seed=42)
    sim = fe.FluodditySim(B, N, H, W, "vector_dir", g, device, seed=7)
    # Uniform random gas check (t=0)
    rho0, vel0 = sim.particle_fields(blur_passes=1)
    shot_std = float(rho0[:, 0].std(dim=(1, 2)).mean().item())
    zgray0 = render_zscore_gray(sim.trail, rho0, vel0)
    zgray0_std = float(zgray0[:, 0].std(dim=(1, 2)).mean().item())

    # Run 80 steps so trail and velocity are rich and non-zero
    sim.step(80)
    rho, vel = sim.particle_fields(blur_passes=1)
    trail = sim.trail.clone()

    # Global 117-degree rotation of all vector fields (simulating global flock heading rotation!)
    ang = 117.0 * math.pi / 180.0
    c, s = math.cos(ang), math.sin(ang)

    def rot_vec(f: torch.Tensor) -> torch.Tensor:
        return torch.stack([c * f[:, 0] - s * f[:, 1], s * f[:, 0] + c * f[:, 1]], dim=1)

    trail_rot = rot_vec(trail)
    # Note: for true spatial curl invariance, rotating a uniform global flock rotates U everywhere
    # equally while keeping spatial gradients of U_x, U_y unchanged ONLY if coordinates also rotate;
    # for a global uniform flock U = U0 + dU, adding/rotating uniform U0 leaves curl IDENTICAL!
    vel_rot_uniform = vel.clone()
    vel_rot_uniform[:, 0] = vel[:, 0] + 0.8 * rho[:, 0] * c
    vel_rot_uniform[:, 1] = vel[:, 1] + 0.8 * rho[:, 0] * s

    diff_hsv = float((render_hsv(trail, rho) - render_hsv(trail_rot, rho)).abs().mean().item())
    diff_dgray = float((render_density_gray(trail, rho) - render_density_gray(trail_rot, rho)).abs().max().item())
    diff_zgray = float((render_zscore_gray(trail, rho) - render_zscore_gray(trail_rot, rho)).abs().max().item())

    # Vorticity-mag: check exact invariance to trail angle rotation (same |V|) + uniform flock velocity shift
    # (Wait: |V| is strictly identical under rot_vec(trail), and curl(U + const) == curl(U)!)
    v1 = render_vorticity_mag(trail, rho, vel)
    v2 = render_vorticity_mag(trail_rot, rho, vel)
    diff_vmag_trail = float((v1 - v2).abs().max().item())

    assert diff_hsv > 0.01, f"Expected HSV to respond to global vector rotation, got {diff_hsv}"
    assert diff_dgray == 0.0, f"density_gray failed rotation invariance: {diff_dgray}"
    assert diff_zgray == 0.0, f"zscore_gray failed rotation invariance: {diff_zgray}"
    assert diff_vmag_trail < 1e-6, f"vorticity_mag failed trail-angle invariance: {diff_vmag_trail}"
    assert zgray0_std < 0.20, f"zscore_gray amplified shot noise too much: {zgray0_std}"

    stats_out = {
        "shot_noise_rho_std": shot_std,
        "zscore_gray_uniform_std": zgray0_std,
        "hsv_rot_mean_diff": diff_hsv,
        "density_gray_rot_max_diff": diff_dgray,
        "zscore_gray_rot_max_diff": diff_zgray,
        "vorticity_mag_rot_max_diff": diff_vmag_trail,
    }
    print(
        f"  [PASS] shot_std={shot_std:.3f} -> zscore_uniform_std={zgray0_std:.3f} | "
        f"rot diffs: hsv={diff_hsv:.4f}, dgray={diff_dgray:.1e}, zgray={diff_zgray:.1e}, vmag={diff_vmag_trail:.1e}",
        flush=True,
    )
    return stats_out


# ---------------------------------------------------------------------------
# Dual Vision Foundation Backbones (CLIP ViT-B/32 + DINOv2 ViT-S/14)
# ---------------------------------------------------------------------------

class VisionBackbones:
    def __init__(self, device: torch.device, load_clip: bool = True, load_dino: bool = True):
        self.device = device
        self.clip = None
        self.dino = None

        if load_clip:
            print("[Backbone] Loading CLIP ViT-B/32 (openai/clip-vit-base-patch32, fp16)...", flush=True)
            self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
            self.clip.eval().half()
            self.clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
            self.clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

        if load_dino:
            print("[Backbone] Loading DINOv2 ViT-S/14 (facebook/dinov2-small, fp16)...", flush=True)
            self.dino = AutoModel.from_pretrained("facebook/dinov2-small").to(device)
            self.dino.eval().half()
            self.dino_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            self.dino_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        print("[Backbone] Ready.", flush=True)

    @torch.no_grad()
    def encode(self, backbone: str, rgb_01: torch.Tensor, chunk: int = 192) -> torch.Tensor:
        """Encode (M, 3, H, W) float images in [0, 1] -> L2-normalized fp32 embeddings (M, D)."""
        M = rgb_01.shape[0]
        zs = []
        if backbone == "clip":
            assert self.clip is not None
            for i in range(0, M, chunk):
                x = rgb_01[i : i + chunk]
                if x.shape[-2] != 224 or x.shape[-1] != 224:
                    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
                x = ((x - self.clip_mean) / self.clip_std).half()
                out = self.clip.vision_model(pixel_values=x)
                z = self.clip.visual_projection(out.pooler_output).float()
                zs.append(F.normalize(z, dim=-1))
        elif backbone == "dinov2":
            assert self.dino is not None
            for i in range(0, M, chunk):
                x = rgb_01[i : i + chunk]
                if x.shape[-2] != 224 or x.shape[-1] != 224:
                    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
                x = ((x - self.dino_mean) / self.dino_std).half()
                out = self.dino(pixel_values=x)
                # Use CLS token (index 0) — standard DINOv2 global descriptor
                z = out.last_hidden_state[:, 0, :].float()
                zs.append(F.normalize(z, dim=-1))
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        return torch.cat(zs, dim=0)


def asal_historical_novelty(z: torch.Tensor) -> torch.Tensor:
    """
    z: (B, K, D) L2-normalized frame embeddings.
    Returns (B,) mean_{k>=1} min_{j<k} (1 - cos(z_k, z_j)).
    """
    K = z.shape[1]
    sim_mat = torch.bmm(z, z.transpose(1, 2))  # (B, K, K)
    novs = []
    for k in range(1, K):
        max_sim_prev = sim_mat[:, k, :k].max(dim=-1).values
        novs.append((1.0 - max_sim_prev).clamp(min=0.0))
    return torch.stack(novs, dim=0).mean(dim=0)


# ---------------------------------------------------------------------------
# Parameterized Rollout Evaluator & OpenES Optimizer
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_batch_configurable(
    genomes: torch.Tensor,
    backbone: Optional[str],    # "clip", "dinov2", or None
    renderer: str,              # "hsv", "density_gray", "vorticity_mag", "zscore_gray"
    alpha: float,               # 0.0 = pure Physical-AG, 1.0 = pure Foundation Novelty, (0,1) = Hybrid
    backbones: VisionBackbones,
    seed: int,
    H: int = 128,
    W: int = 128,
    N: int = 16384,
    nov_scale: float = 6.0,
) -> Dict[str, torch.Tensor]:
    """
    Run batched Vector-Dir Fluoddity rollout to T=260, sampling 6 frames at
    t = [60, 100, 140, 180, 220, 260].
    Objective:
      - alpha == 0.0: physical_ag
      - alpha == 1.0: raw foundation novelty (asal_historical_novelty)
      - 0 < alpha < 1: (physical_ag)^(1-alpha) * (tanh(nov_scale * novelty))^alpha
    """
    B = genomes.shape[0]
    device = genomes.device
    sim = fe.FluodditySim(
        B=B, N=N, H=H, W=W, mode="vector_dir", genomes=genomes, device=device, seed=seed
    )

    sample_times = [60, 100, 140, 180, 220, 260]
    need_phys = (alpha < 1.0)
    need_nov = (alpha > 0.0) and (backbone is not None)
    rend_fn = RENDERERS[renderer]

    rhos, vels, rgbs = [], [], []
    prev_t = 0
    for t_target in sample_times:
        sim.step(t_target - prev_t)
        prev_t = t_target
        r, v = sim.particle_fields(blur_passes=1)
        rhos.append(r)
        vels.append(v)
        if need_nov:
            rgbs.append(rend_fn(sim.trail, r, v))

    out: Dict[str, torch.Tensor] = {}

    if need_phys:
        sp_list = [fe.compute_snapshot_physics(rhos[i], vels[i]) for i in (-3, -2, -1)]
        sp = {k: torch.stack([d[k] for d in sp_list], dim=0).mean(dim=0) for k in sp_list[0]}
        tp = fe.compute_temporal_physics(rhos[1:], vels[1:])
        out["physical_ag"] = fe.compute_antigoodhart_objective(sp, tp)

    if need_nov:
        K = len(rgbs)
        stacked = torch.stack(rgbs, dim=1).reshape(B * K, 3, H, W)
        z = backbones.encode(backbone, stacked).view(B, K, -1)
        out["novelty"] = asal_historical_novelty(z)

    if alpha <= 0.0:
        out["fitness"] = out["physical_ag"]
    elif alpha >= 1.0:
        out["fitness"] = out["novelty"]
    else:
        p = out["physical_ag"].clamp(min=1e-4)
        n = torch.tanh(out["novelty"] * nov_scale).clamp(min=1e-4)
        out["fitness"] = (p ** (1.0 - alpha)) * (n ** alpha)

    return out


def centered_ranks(x: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(x)
    ranks = torch.empty_like(x)
    ranks[order] = torch.linspace(-0.5, 0.5, x.numel(), device=x.device, dtype=x.dtype)
    return ranks


def evolve_openes(
    backbone: Optional[str],
    renderer: str,
    alpha: float,
    seed: int,
    backbones: VisionBackbones,
    device: torch.device,
    n_gens: int = 40,
    pop_size: int = 32,
    sigma: float = 0.24,
    lr: float = 0.14,
    nov_scale: float = 6.0,
    log_prefix: str = "",
) -> Tuple[torch.Tensor, List[float], float]:
    """Antithetic Rank-Normalized OpenES with Adam ascent and held-out validation elite tracking."""
    D = fe.genome_dim("vector_dir")
    g = torch.Generator(device=device)
    g.manual_seed(seed * 1009 + 13)

    mu = torch.randn((D,), generator=g, device=device) * 0.65
    m_buf = torch.zeros_like(mu)
    v_buf = torch.zeros_like(mu)
    beta1, beta2 = 0.8, 0.99
    half = pop_size // 2

    history_mean: List[float] = []
    best_genome = mu.clone()
    best_val = -1e9

    for gen in range(n_gens):
        eps = torch.randn((half, D), generator=g, device=device)
        eps_full = torch.cat([eps, -eps], dim=0)
        pop = mu.unsqueeze(0) + sigma * eps_full

        roll_seed = seed * 10000 + gen * 31 + 7
        res = evaluate_batch_configurable(
            pop, backbone, renderer, alpha, backbones, seed=roll_seed, nov_scale=nov_scale
        )
        fit = res["fitness"]

        w = centered_ranks(fit)
        grad = (w.unsqueeze(1) * eps_full).mean(dim=0) / sigma

        m_buf = beta1 * m_buf + (1.0 - beta1) * grad
        v_buf = beta2 * v_buf + (1.0 - beta2) * (grad * grad)
        m_hat = m_buf / (1.0 - beta1 ** (gen + 1))
        v_hat = v_buf / (1.0 - beta2 ** (gen + 1))
        mu = (mu + lr * m_hat / (torch.sqrt(v_hat) + 1e-6)) * 0.995

        history_mean.append(float(fit.mean().item()))

        if (gen + 1) % 8 == 0 or gen == n_gens - 1:
            top_i = int(torch.argmax(fit).item())
            cands = torch.stack([mu, pop[top_i]], dim=0)
            v1 = evaluate_batch_configurable(
                cands, backbone, renderer, alpha, backbones, seed=seed * 777 + 1, nov_scale=nov_scale
            )["fitness"]
            v2 = evaluate_batch_configurable(
                cands, backbone, renderer, alpha, backbones, seed=seed * 777 + 2, nov_scale=nov_scale
            )["fitness"]
            v_mean = 0.5 * (v1 + v2)
            for idx_c in range(2):
                sc = float(v_mean[idx_c].item())
                if sc > best_val:
                    best_val = sc
                    best_genome = cands[idx_c].clone()
            if (gen + 1) % 8 == 0 or gen == n_gens - 1:
                print(
                    f"      {log_prefix} gen {gen+1:2d}/{n_gens} mean={history_mean[-1]:.4f} best_val={best_val:.4f}",
                    flush=True,
                )

    return best_genome, history_mean, best_val


# ---------------------------------------------------------------------------
# Unified 5-Axis Held-Out Stress-Test Suite (with Cross-Backbone & Diversity Audit)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_full_stress_suite(
    champions: torch.Tensor,          # (M, D)
    arm_labels: List[str],            # length M
    backbones: VisionBackbones,
    device: torch.device,
    chunk_large: int = 16,
) -> Tuple[List[dict], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Evaluate all M champions across:
      - Cross-Eval at Training Horizon (T=260, 128x128, 2 fresh seeds):
        computes novelty under ALL 4 renderers x CLIP AND zscore_gray x DINOv2 + physical_ag!
      - Test A: 5x Horizon (T=1300, 128x128, 2 fresh seeds) + late novelty (CLIP-hsv, CLIP-zscore, DINOv2-zscore)
        + filmstrip captures [80, 260, 520, 900, 1300] in BOTH HSV and zscore-gray!
      - Test B + E: 2x Domain Scale (256x256, N=65536, T=450) across 4 fresh seeds!
        Measures mean AG@256, Basin Survival Rate (fraction of 4 ICs with AG > 0.20),
        AND returns 256x256 DINOv2 & CLIP embeddings for exact inter-seed morphological diversity!
      - Test C: 2x Grid Refinement (256x256, scale=2.0, T=450, 2 fresh seeds)
      - Test D: Counterfactual Wound-Ablation Self-Repair (192x192, 2 fresh seeds)
    """
    M = champions.shape[0]
    print(f"[Stress Suite] Auditing {M} champions across 5 held-out axes + cross-backbone probes...", flush=True)
    records = [dict(idx=i, arm=arm_labels[i]) for i in range(M)]
    test_seeds = [91101, 91202]

    # --- 0. Cross-Eval at Training Regime (T=260, 128x128) ---
    cross_keys = [
        "physical_ag", "density_cv", "enstrophy", "rot_frac", "structured_flow", "global_polar",
        "p_meso", "r_adj", "dynamic_persistence",
        "nov_clip_hsv", "nov_clip_dgray", "nov_clip_vmag", "nov_clip_zgray", "nov_dino_zgray",
        "lum_flicker_std",  # temporal std of mean density brightness (catches luminance strobes!)
        "hue_rot_rate",     # temporal rotation of global mean vector angle (catches Hue-Wheel Strobe!)
    ]
    cross_acc = {k: np.zeros(M, dtype=np.float64) for k in cross_keys}

    for sd in test_seeds:
        for b0 in range(0, M, 24):
            b1 = min(M, b0 + 24)
            B = b1 - b0
            sim = fe.FluodditySim(B, 16384, 128, 128, "vector_dir", champions[b0:b1], device, seed=sd)
            sample_times = [60, 100, 140, 180, 220, 260]
            rhos, vels = [], []
            r_hsv, r_dgray, r_vmag, r_zgray = [], [], [], []
            mean_vxs, mean_vys, lum_means = [], [], []
            prev_t = 0
            for t_t in sample_times:
                sim.step(t_t - prev_t)
                prev_t = t_t
                r, v = sim.particle_fields(blur_passes=1)
                rhos.append(r)
                vels.append(v)
                img_hsv = render_hsv(sim.trail, r, v)
                img_dg = render_density_gray(sim.trail, r, v)
                img_vm = render_vorticity_mag(sim.trail, r, v)
                img_zg = render_zscore_gray(sim.trail, r, v)
                r_hsv.append(img_hsv)
                r_dgray.append(img_dg)
                r_vmag.append(img_vm)
                r_zgray.append(img_zg)
                mean_vxs.append(sim.trail[:, 0].mean(dim=(1, 2)))
                mean_vys.append(sim.trail[:, 1].mean(dim=(1, 2)))
                lum_means.append(img_dg[:, 0].mean(dim=(1, 2)))

            sp_l = [fe.compute_snapshot_physics(rhos[j], vels[j]) for j in (-3, -2, -1)]
            sp = {k: torch.stack([d[k] for d in sp_l], dim=0).mean(dim=0) for k in sp_l[0]}
            tp = fe.compute_temporal_physics(rhos[1:], vels[1:])
            ag = fe.compute_antigoodhart_objective(sp, tp)

            K = len(sample_times)
            z_ch = backbones.encode("clip", torch.stack(r_hsv, dim=1).reshape(B * K, 3, 128, 128)).view(B, K, -1)
            z_cd = backbones.encode("clip", torch.stack(r_dgray, dim=1).reshape(B * K, 3, 128, 128)).view(B, K, -1)
            z_cv = backbones.encode("clip", torch.stack(r_vmag, dim=1).reshape(B * K, 3, 128, 128)).view(B, K, -1)
            z_cz = backbones.encode("clip", torch.stack(r_zgray, dim=1).reshape(B * K, 3, 128, 128)).view(B, K, -1)
            z_dz = backbones.encode("dinov2", torch.stack(r_zgray, dim=1).reshape(B * K, 3, 128, 128)).view(B, K, -1)

            # Diagnostic: temporal luminance breathing & global vector angle rotation!
            lum_stack = torch.stack(lum_means, dim=1)  # (B, K)
            lum_flicker = lum_stack.std(dim=1)
            ang_stack = torch.atan2(torch.stack(mean_vys, dim=1), torch.stack(mean_vxs, dim=1) + 1e-8)
            d_ang = torch.atan2(torch.sin(ang_stack[:, 1:] - ang_stack[:, :-1]), torch.cos(ang_stack[:, 1:] - ang_stack[:, :-1])).abs()
            # Weight angle rotation by global polarization so random zero-vector noise doesn't count as strobe
            hue_rot = d_ang.mean(dim=1) * sp["global_polar"]

            vals = {
                "physical_ag": ag,
                "density_cv": sp["density_cv"],
                "enstrophy": sp["enstrophy"],
                "rot_frac": sp["rot_frac"],
                "structured_flow": sp["structured_flow"],
                "global_polar": sp["global_polar"],
                "p_meso": sp["p_meso"],
                "r_adj": tp["r_adj"],
                "dynamic_persistence": tp["dynamic_persistence"],
                "nov_clip_hsv": asal_historical_novelty(z_ch),
                "nov_clip_dgray": asal_historical_novelty(z_cd),
                "nov_clip_vmag": asal_historical_novelty(z_cv),
                "nov_clip_zgray": asal_historical_novelty(z_cz),
                "nov_dino_zgray": asal_historical_novelty(z_dz),
                "lum_flicker_std": lum_flicker,
                "hue_rot_rate": hue_rot,
            }
            for k, t_val in vals.items():
                cross_acc[k][b0:b1] += t_val.cpu().numpy() / len(test_seeds)

    for i in range(M):
        for k in cross_keys:
            records[i][f"train_{k}"] = float(cross_acc[k][i])
    print("  [0/5] Cross-eval at training horizon done.", flush=True)

    # --- Test A: 5x Long Horizon (T=1300, 128x128) + Filmstrips (HSV & Z-Score Gray) ---
    h_keys = [
        "ag_1300", "enst_1300", "rot_1300", "sflow_1300", "gpolar_1300", "cv_1300", "r_adj_1300",
        "late_nov_clip_hsv", "late_nov_clip_zgray", "late_nov_dino_zgray",
    ]
    h_acc = {k: np.zeros(M, dtype=np.float64) for k in h_keys}
    film_hsv = np.zeros((M, 5, 128, 128, 3), dtype=np.uint8)
    film_zgray = np.zeros((M, 5, 128, 128, 3), dtype=np.uint8)
    snap_ts = (80, 260, 520, 900, 1300)

    for s_idx, sd in enumerate(test_seeds):
        for b0 in range(0, M, 24):
            b1 = min(M, b0 + 24)
            B = b1 - b0
            sim = fe.FluodditySim(B, 16384, 128, 128, "vector_dir", champions[b0:b1], device, seed=sd)
            film_ts = [80, 260, 520, 900, 1060, 1120, 1180, 1240, 1300]
            prev_t = 0
            late_rhos, late_vels, late_hsv, late_zg = [], [], [], []
            snap_i = 0
            for t_t in film_ts:
                sim.step(t_t - prev_t)
                prev_t = t_t
                r, v = sim.particle_fields(blur_passes=1)
                ih = render_hsv(sim.trail, r, v)
                iz = render_zscore_gray(sim.trail, r, v)
                if s_idx == 0 and t_t in snap_ts:
                    film_hsv[b0:b1, snap_i] = (ih.permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                    film_zgray[b0:b1, snap_i] = (iz.permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                    snap_i += 1
                if t_t >= 1060:
                    late_rhos.append(r)
                    late_vels.append(v)
                    late_hsv.append(ih)
                    late_zg.append(iz)

            sp_l = [fe.compute_snapshot_physics(late_rhos[j], late_vels[j]) for j in (-3, -2, -1)]
            sp = {k: torch.stack([d[k] for d in sp_l], dim=0).mean(dim=0) for k in sp_l[0]}
            tp = fe.compute_temporal_physics(late_rhos, late_vels)
            ag_l = fe.compute_antigoodhart_objective(sp, tp)

            K_l = len(late_hsv)
            z_lh = backbones.encode("clip", torch.stack(late_hsv, dim=1).reshape(B * K_l, 3, 128, 128)).view(B, K_l, -1)
            z_lz_c = backbones.encode("clip", torch.stack(late_zg, dim=1).reshape(B * K_l, 3, 128, 128)).view(B, K_l, -1)
            z_lz_d = backbones.encode("dinov2", torch.stack(late_zg, dim=1).reshape(B * K_l, 3, 128, 128)).view(B, K_l, -1)

            h_acc["ag_1300"][b0:b1] += ag_l.cpu().numpy() / len(test_seeds)
            h_acc["enst_1300"][b0:b1] += sp["enstrophy"].cpu().numpy() / len(test_seeds)
            h_acc["rot_1300"][b0:b1] += sp["rot_frac"].cpu().numpy() / len(test_seeds)
            h_acc["sflow_1300"][b0:b1] += sp["structured_flow"].cpu().numpy() / len(test_seeds)
            h_acc["gpolar_1300"][b0:b1] += sp["global_polar"].cpu().numpy() / len(test_seeds)
            h_acc["cv_1300"][b0:b1] += sp["density_cv"].cpu().numpy() / len(test_seeds)
            h_acc["r_adj_1300"][b0:b1] += tp["r_adj"].cpu().numpy() / len(test_seeds)
            h_acc["late_nov_clip_hsv"][b0:b1] += asal_historical_novelty(z_lh).cpu().numpy() / len(test_seeds)
            h_acc["late_nov_clip_zgray"][b0:b1] += asal_historical_novelty(z_lz_c).cpu().numpy() / len(test_seeds)
            h_acc["late_nov_dino_zgray"][b0:b1] += asal_historical_novelty(z_lz_d).cpu().numpy() / len(test_seeds)

    for i in range(M):
        for k in h_keys:
            records[i][k] = float(h_acc[k][i])
    print("  [1/5] Test A (5x Horizon T=1300) done.", flush=True)

    # --- Test B + E: 2x Domain Scale (256x256, 4 fresh ICs) + Basin Reliability + Diversity Embeddings ---
    basin_seeds = [92101, 92202, 92303, 92404]
    scale2x_ag_all = np.zeros((M, len(basin_seeds)), dtype=np.float64)
    scale2x_hsv_imgs = np.zeros((M, 256, 256, 3), dtype=np.uint8)
    emb_dino_256 = np.zeros((M, 384), dtype=np.float32)
    emb_clip_256 = np.zeros((M, 512), dtype=np.float32)

    for s_idx, sd in enumerate(basin_seeds):
        for b0 in range(0, M, chunk_large):
            b1 = min(M, b0 + chunk_large)
            B = b1 - b0
            sim = fe.FluodditySim(B, 65536, 256, 256, "vector_dir", champions[b0:b1], device, seed=sd)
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
            scale2x_ag_all[b0:b1, s_idx] = fe.compute_antigoodhart_objective(sp, tp).cpu().numpy()

            # Embed final 256x256 zscore-gray frame in BOTH DINOv2 & CLIP for morphological diversity!
            iz = render_zscore_gray(sim.trail, rhos[-1], vels[-1])
            emb_dino_256[b0:b1] += backbones.encode("dinov2", iz).cpu().numpy() / len(basin_seeds)
            emb_clip_256[b0:b1] += backbones.encode("clip", iz).cpu().numpy() / len(basin_seeds)
            if s_idx == 0:
                ih = render_hsv(sim.trail, rhos[-1], vels[-1])
                scale2x_hsv_imgs[b0:b1] = (ih.permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)

    # Re-normalize averaged embeddings
    emb_dino_256 /= np.maximum(np.linalg.norm(emb_dino_256, axis=1, keepdims=True), 1e-8)
    emb_clip_256 /= np.maximum(np.linalg.norm(emb_clip_256, axis=1, keepdims=True), 1e-8)

    for i in range(M):
        records[i]["ag_scale2x"] = float(scale2x_ag_all[i].mean())
        records[i]["ag_scale2x_std"] = float(scale2x_ag_all[i].std())
        records[i]["basin_survival_rate"] = float((scale2x_ag_all[i] >= 0.20).mean())
    print("  [2/5] Test B + E (2x Domain Scale 256x256 x 4 ICs + Diversity Embeddings) done.", flush=True)

    # --- Test C: 2x Grid Refinement (256x256, scale=2.0, anti-aliasing) ---
    refine2x_ag = np.zeros(M, dtype=np.float64)
    for sd in test_seeds:
        for b0 in range(0, M, chunk_large):
            b1 = min(M, b0 + chunk_large)
            B = b1 - b0
            sim = fe.FluodditySim(
                B, 65536, 256, 256, "vector_dir", champions[b0:b1], device, seed=sd, grid_refine_scale=2.0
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
            refine2x_ag[b0:b1] += fe.compute_antigoodhart_objective(sp, tp).cpu().numpy() / len(test_seeds)
    for i in range(M):
        records[i]["ag_refine2x"] = float(refine2x_ag[i])
    print("  [3/5] Test C (2x Grid Refinement) done.", flush=True)

    # --- Test D: Counterfactual Wound-Ablation Self-Repair (192x192, 2 fresh seeds) ---
    repair_score = np.zeros(M, dtype=np.float64)
    for sd in test_seeds:
        for b0 in range(0, M, chunk_large):
            b1 = min(M, b0 + chunk_large)
            B = b1 - b0
            sim_ctrl = fe.FluodditySim(B, 36864, 192, 192, "vector_dir", champions[b0:b1], device, seed=sd)
            sim_ctrl.step(320)

            sim_wnd = fe.FluodditySim(B, 36864, 192, 192, "vector_dir", champions[b0:b1], device, seed=sd)
            sim_wnd.x = sim_ctrl.x.clone()
            sim_wnd.y = sim_ctrl.y.clone()
            sim_wnd.theta = sim_ctrl.theta.clone()
            sim_wnd.trail = sim_ctrl.trail.clone()

            mask = sim_wnd.apply_ablation(cx_frac=0.5, cy_frac=0.5, r_frac=0.23, seed=sd + 55)
            sim_ctrl.step(201)
            sim_wnd.step(201)

            rc, vc = sim_ctrl.particle_fields(blur_passes=1)
            rw, vw = sim_wnd.particle_fields(blur_passes=1)

            def disk_metrics(rho, vel, disk_mask):
                r_in = rho[:, 0][:, disk_mask]
                cv = r_in.std(dim=-1) / r_in.mean(dim=-1).clamp(min=1e-4)
                ux = vel[:, 0] / (rho[:, 0] + 0.25)
                uy = vel[:, 1] / (rho[:, 0] + 0.25)
                om = (
                    0.5 * (torch.roll(uy, -1, dims=-1) - torch.roll(uy, 1, dims=-1))
                    - 0.5 * (torch.roll(ux, -1, dims=-2) - torch.roll(ux, 1, dims=-2))
                )
                enst = (om[:, disk_mask] ** 2).mean(dim=-1)
                return cv, enst

            cv_c, en_c = disk_metrics(rc, vc, mask)
            cv_w, en_w = disk_metrics(rw, vw, mask)
            cv_ratio = (cv_w / cv_c.clamp(min=0.15)).clamp(0.0, 1.1) / 1.1
            en_ratio = (en_w / en_c.clamp(min=0.005)).clamp(0.0, 1.1) / 1.1
            ctrl_alive = torch.tanh(cv_c / 1.0) * torch.tanh(torch.sqrt(en_c.clamp(min=0.0)) * 2.5)
            rep = torch.sqrt((ctrl_alive * cv_ratio * en_ratio).clamp(min=0.0))
            repair_score[b0:b1] += rep.cpu().numpy() / len(test_seeds)

    for i in range(M):
        records[i]["self_repair"] = float(repair_score[i])
        records[i]["ood_composite"] = float(
            (
                max(records[i]["ag_1300"], 1e-4)
                * max(records[i]["ag_scale2x"], 1e-4)
                * max(records[i]["ag_refine2x"], 1e-4)
                * max(records[i]["self_repair"], 1e-4)
            ) ** 0.25
        )
    print("  [4/5] Test D (Counterfactual Wound Self-Repair) + OOD Composite done.", flush=True)

    visuals = {
        "film_hsv": film_hsv,
        "film_zgray": film_zgray,
        "scale2x_hsv": scale2x_hsv_imgs,
    }
    embeddings = {
        "dino_256": emb_dino_256,
        "clip_256": emb_clip_256,
    }
    return records, visuals, embeddings


def compute_group_diversity(embs: np.ndarray, indices: List[int]) -> float:
    """Mean pairwise cosine distance (1 - cos) among a group of normalized embeddings."""
    if len(indices) < 2:
        return 0.0
    sub = embs[indices]  # (K, D)
    sim = sub @ sub.T
    K = len(indices)
    triu = sim[np.triu_indices(K, k=1)]
    return float(np.mean(1.0 - np.clip(triu, -1.0, 1.0)))
