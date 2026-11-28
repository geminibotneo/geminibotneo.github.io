#!/usr/bin/env python3
"""
ASAL x Flow Lenia: Foundation-Model Artificial Life Discovery on GPU.

Implements:
  1. Batched PyTorch GPU Flow Lenia (Plantec et al., 2023) with exact 3x3
     Reintegration Tracking and a universal 12-kernel radial bank (64x64x3).
  2. Real OpenAI CLIP (ViT-B/32) perceptual scoring on GPU tensors.
  3. All three ASAL search paradigms (Kumar et al., 2024):
       - Experiment I:  Supervised Target Search (4 biological prompts via ES)
       - Experiment II: Open-Endedness (OE) Search (maximizing historical
                        nearest-neighbor novelty in CLIP space)
       - Experiment III: Illumination (Quality-Diversity) Search maximizing
                        mean nearest-neighbor cosine distance in CLIP space.
  4. Exports compact JSON (`discovered_atlas.json`) + visual contact sheet
     (`asal_contact_sheet.png`) + reference rollout for GPU<->JS parity tests.
"""

from __future__ import annotations

import base64
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Universal 12-Kernel Bank (shared identically between PyTorch GPU & JS)
# ---------------------------------------------------------------------------
H = 64
W = 64
C = 3
M = 12
BASE_RADIUS = 10.0
DT = 1.8
THETA_A = 1.5
N_REPULSION = 2.0
SPREAD_S = 0.65
MAX_STEP = 2.4
TOTAL_MASS = 120.0

# (src, dst, rel_radius, rings=[(center, width, height), ...], mu, sigma)
KERNEL_BANK = [
    (0, 0, 1.00, [(0.50, 0.15, 1.00)], 0.15, 0.030),
    (1, 1, 1.00, [(0.50, 0.15, 1.00)], 0.16, 0.032),
    (2, 2, 1.00, [(0.50, 0.15, 1.00)], 0.14, 0.028),
    (0, 0, 0.88, [(0.26, 0.11, 1.00), (0.74, 0.12, 0.75)], 0.20, 0.040),
    (1, 1, 0.92, [(0.30, 0.11, 0.85), (0.76, 0.12, 1.00)], 0.18, 0.038),
    (2, 2, 0.84, [(0.34, 0.12, 1.00), (0.78, 0.11, 0.65)], 0.22, 0.042),
    (0, 1, 0.95, [(0.50, 0.16, 1.00)], 0.15, 0.040),
    (1, 2, 0.95, [(0.50, 0.16, 1.00)], 0.15, 0.040),
    (2, 0, 0.95, [(0.50, 0.16, 1.00)], 0.15, 0.040),
    (1, 0, 0.72, [(0.45, 0.17, 1.00)], 0.19, 0.048),
    (2, 1, 0.72, [(0.45, 0.17, 1.00)], 0.19, 0.048),
    (0, 2, 0.72, [(0.45, 0.17, 1.00)], 0.19, 0.048),
]

# Deep-ocean bioluminescent rendering palette (shared identically with JS)
PALETTE = [
    [0.10, 0.88, 1.00],  # Ch 0: Bioluminescent Cyan
    [1.00, 0.54, 0.18],  # Ch 1: Coral Amber
    [0.78, 0.28, 1.00],  # Ch 2: Abyssal Violet
]
BG_RGB = [0.020, 0.032, 0.068]


def build_kernels_torch(device: torch.device):
    """Build normalized radial kernel FFTs and metadata tensors."""
    fy = np.fft.fftfreq(H) * H
    fx = np.fft.fftfreq(W) * W
    yy, xx = np.meshgrid(fy, fx, indexing="ij")
    rr = np.sqrt(yy * yy + xx * xx)

    k_ffts = []
    src_idx = []
    dst_mat = np.zeros((C, M), dtype=np.float32)
    mus = []
    sigmas = []

    for m, (src, dst, rel_r, rings, mu, sigma) in enumerate(KERNEL_BANK):
        R = max(3.0, rel_r * BASE_RADIUS)
        dist = rr / R
        k = np.zeros((H, W), dtype=np.float64)
        for rc, rw, rh in rings:
            k += rh * np.exp(-0.5 * ((dist - rc) / rw) ** 2)
        k[dist > 1.0] = 0.0
        k /= k.sum()
        k_ffts.append(np.fft.rfft2(k))
        src_idx.append(src)
        dst_mat[dst, m] = 1.0
        mus.append(mu)
        sigmas.append(sigma)

    k_fft_t = torch.tensor(np.stack(k_ffts, axis=0), dtype=torch.complex64, device=device)
    src_t = torch.tensor(src_idx, dtype=torch.long, device=device)
    dst_t = torch.tensor(dst_mat, dtype=torch.float32, device=device)
    mu_t = torch.tensor(mus, dtype=torch.float32, device=device).view(1, M, 1, 1)
    sigma_t = torch.tensor(sigmas, dtype=torch.float32, device=device).view(1, M, 1, 1)
    return k_fft_t, src_t, dst_t, mu_t, sigma_t


def make_deterministic_seed(channel_ratios: torch.Tensor) -> torch.Tensor:
    """
    Create deterministic 3-lobe dipolar asymmetric seed of shape (B, 3, H, W).
    Uses purely analytical trigonometry (zero RNG) so GPU and JS match exactly!
    channel_ratios: (B, 3) summing to 1.0.
    """
    device = channel_ratios.device
    B = channel_ratios.shape[0]
    yy = torch.arange(H, dtype=torch.float32, device=device).view(H, 1).expand(H, W)
    xx = torch.arange(W, dtype=torch.float32, device=device).view(1, W).expand(H, W)
    cy, cx = H / 2.0, W / 2.0

    # Three asymmetrically placed overlapping lobes to break radial symmetry
    lobes = [
        (cy + 0.0, cx - 4.5, 9.5, (0.76, 0.12, 0.12)),
        (cy + 0.0, cx + 4.5, 9.5, (0.12, 0.76, 0.12)),
        (cy - 4.0, cx + 0.5, 9.0, (0.12, 0.12, 0.76)),
    ]

    base = torch.zeros((3, H, W), dtype=torch.float32, device=device)
    for ly, lx, rad, wts in lobes:
        d2 = ((yy - ly) ** 2 + (xx - lx) ** 2) / (rad * rad)
        env = torch.clamp(1.0 - d2, min=0.0)
        for c in range(3):
            tex = 0.65 + 0.35 * torch.sin(0.73 * xx + 1.19 * yy + 2.1 * c) * torch.cos(
                0.91 * xx - 0.57 * yy - 0.8 * c
            )
            base[c] = base[c] + wts[c] * env * tex

    # Scale per-batch by channel_ratios and normalize total mass strictly to TOTAL_MASS
    A = base.unsqueeze(0).expand(B, 3, H, W) * channel_ratios.view(B, 3, 1, 1)
    mass = A.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
    A = A * (TOTAL_MASS / mass)
    return A


def decode_genomes(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Decode unconstrained 15D vector -> (P_weights (B,12) in [-1.5,1.5], ratios (B,3)).
    """
    P = 1.5 * torch.tanh(raw[:, :12])
    logits = raw[:, 12:15]
    probs = F.softmax(logits, dim=-1)
    # Keep every channel >= 0.10 so all 3 channels participate
    ratios = 0.10 + 0.70 * probs
    ratios = ratios / ratios.sum(dim=-1, keepdim=True)
    return P, ratios


class BatchedFlowLeniaGPU:
    def __init__(self, device: torch.device):
        self.device = device
        self.k_fft, self.src_idx, self.dst_mat, self.mu, self.sigma = build_kernels_torch(device)
        yy = torch.arange(H, dtype=torch.float32, device=device).view(1, 1, H, 1).expand(1, C, H, W)
        xx = torch.arange(W, dtype=torch.float32, device=device).view(1, 1, 1, W).expand(1, C, H, W)
        self.yy = yy
        self.xx = xx
        self.theta_y = (2.0 * math.pi * torch.arange(H, dtype=torch.float32, device=device) / H).view(1, H)
        self.theta_x = (2.0 * math.pi * torch.arange(W, dtype=torch.float32, device=device) / W).view(1, W)
        self.pal = torch.tensor(PALETTE, dtype=torch.float32, device=device)  # (3, 3)
        self.bg = torch.tensor(BG_RGB, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    @staticmethod
    def sobel_grad(f: torch.Tensor):
        """Periodic isotropic Sobel gradient on (..., H, W)."""
        up = torch.roll(f, 1, dims=-2)
        dn = torch.roll(f, -1, dims=-2)
        lt = torch.roll(f, 1, dims=-1)
        rt = torch.roll(f, -1, dims=-1)
        ul = torch.roll(up, 1, dims=-1)
        ur = torch.roll(up, -1, dims=-1)
        dl = torch.roll(dn, 1, dims=-1)
        dr = torch.roll(dn, -1, dims=-1)
        dx = (2.0 * (rt - lt) + (ur - ul) + (dr - dl)) * 0.125
        dy = (2.0 * (dn - up) + (dl - ul) + (dr - ur)) * 0.125
        return dy, dx

    @staticmethod
    def overlap_1d(mu: torch.Tensor, k: torch.Tensor, s: float) -> torch.Tensor:
        hi = torch.minimum(mu + s, k + 0.5)
        lo = torch.maximum(mu - s, k - 0.5)
        return torch.clamp(hi - lo, min=0.0) / (2.0 * s)

    @torch.no_grad()
    def step(self, A: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        """One batched mass-conserving Flow Lenia step. A:(B,3,H,W), P:(B,12)."""
        B = A.shape[0]
        A_fft = torch.fft.rfft2(A, dim=(-2, -1))
        conv = torch.fft.irfft2(A_fft[:, self.src_idx] * self.k_fft.unsqueeze(0), s=(H, W))
        growth = 2.0 * torch.exp(-0.5 * ((conv - self.mu) / self.sigma) ** 2) - 1.0
        weighted = growth * P.view(B, M, 1, 1)
        U = torch.einsum("cm,bmhw->bchw", self.dst_mat, weighted)

        A_sum = A.sum(dim=1, keepdim=True)
        alpha = torch.clamp((A_sum / THETA_A) ** N_REPULSION, 0.0, 1.0)
        dA_y, dA_x = self.sobel_grad(A_sum)
        dU_y, dU_x = self.sobel_grad(U)

        Fy = (1.0 - alpha) * dU_y - alpha * dA_y
        Fx = (1.0 - alpha) * dU_x - alpha * dA_x

        step_y = DT * Fy
        step_x = DT * Fx
        speed = torch.sqrt(step_y * step_y + step_x * step_x + 1e-12)
        scale = torch.minimum(torch.ones_like(speed), MAX_STEP / speed)
        step_y = step_y * scale
        step_x = step_x * scale

        mu_y = self.yy + step_y
        mu_x = self.xx + step_x
        base_y = torch.floor(mu_y + 0.5).long()
        base_x = torch.floor(mu_x + 0.5).long()

        wy_list = [self.overlap_1d(mu_y, (base_y + dy).float(), SPREAD_S) for dy in (-1, 0, 1)]
        wx_list = [self.overlap_1d(mu_x, (base_x + dx).float(), SPREAD_S) for dx in (-1, 0, 1)]

        new_A_flat = torch.zeros((B, C, H * W), dtype=A.dtype, device=A.device)
        for iy, dy in enumerate((-1, 0, 1)):
            dst_y = torch.remainder(base_y + dy, H)
            wy = wy_list[iy]
            for ix, dx in enumerate((-1, 0, 1)):
                dst_x = torch.remainder(base_x + dx, W)
                idx = (dst_y * W + dst_x).view(B, C, H * W)
                flux = (A * wy * wx_list[ix]).view(B, C, H * W)
                new_A_flat.scatter_add_(2, idx, flux)

        return new_A_flat.view(B, C, H, W)

    @torch.no_grad()
    def circular_com_and_conc(self, A: torch.Tensor):
        """Returns (cy, cx, conc) each shape (B,)."""
        mass_2d = A.sum(dim=1)  # (B, H, W)
        total = mass_2d.sum(dim=(1, 2)).clamp(min=1e-8)
        my = mass_2d.sum(dim=2) / total.unsqueeze(1)  # (B, H)
        mx = mass_2d.sum(dim=1) / total.unsqueeze(1)  # (B, W)
        sy = (my * torch.sin(self.theta_y)).sum(dim=1)
        cy_c = (my * torch.cos(self.theta_y)).sum(dim=1)
        sx = (mx * torch.sin(self.theta_x)).sum(dim=1)
        cx_c = (mx * torch.cos(self.theta_x)).sum(dim=1)
        Ry = torch.hypot(sy, cy_c)
        Rx = torch.hypot(sx, cx_c)
        conc = 0.5 * (Ry + Rx)
        ang_y = torch.remainder(torch.atan2(sy, cy_c), 2.0 * math.pi)
        ang_x = torch.remainder(torch.atan2(sx, cx_c), 2.0 * math.pi)
        return ang_y * (H / (2.0 * math.pi)), ang_x * (W / (2.0 * math.pi)), conc

    @torch.no_grad()
    def render_centered_rgb(self, A: torch.Tensor) -> torch.Tensor:
        """
        Render A:(B,3,H,W) -> RGB:(B,3,H,W) in [0,1], periodically shifted so each
        creature's circular COM sits cleanly at the center of the frame.
        """
        cy, cx, _ = self.circular_com_and_conc(A)
        B = A.shape[0]
        shifted = torch.empty_like(A)
        sh_y = (H // 2 - torch.round(cy).long()).tolist()
        sh_x = (W // 2 - torch.round(cx).long()).tolist()
        for b in range(B):
            shifted[b] = torch.roll(A[b], shifts=(sh_y[b], sh_x[b]), dims=(-2, -1))

        # Tone-mapped bioluminescent render (exact same formula in browser!)
        v = 1.0 - torch.exp(-1.55 * shifted.clamp(min=0.0))  # (B, 3, H, W)
        rgb = torch.einsum("bchw,cr->brhw", v, self.pal)
        a_sum = shifted.sum(dim=1, keepdim=True)
        core = torch.clamp((a_sum - 1.15) * 0.28, 0.0, 0.42)
        rgb = (self.bg + rgb + core).clamp(0.0, 1.0)
        return rgb

    @torch.no_grad()
    def rollout(self, raw_genomes: torch.Tensor, steps: int, sample_steps: list[int]):
        """
        Roll out batch of genomes, returning sampled centered RGB frames and physics metrics.
        """
        P, ratios = decode_genomes(raw_genomes)
        A = make_deterministic_seed(ratios)
        init_mass = A.sum(dim=(1, 2, 3))

        B = raw_genomes.shape[0]
        sample_set = set(sample_steps)
        frames = {}

        prev_cy, prev_cx = None, None
        sum_dy = torch.zeros(B, device=self.device)
        sum_dx = torch.zeros(B, device=self.device)
        path_len = torch.zeros(B, device=self.device)
        prev_A = None
        vitality = torch.zeros(B, device=self.device)
        vit_n = 0

        for t in range(1, steps + 1):
            A = self.step(A, P)
            if t >= 40 and t % 10 == 0:
                cy, cx, _ = self.circular_com_and_conc(A)
                if prev_cy is not None:
                    dy = cy - prev_cy
                    dx = cx - prev_cx
                    dy = torch.where(dy > H / 2, dy - H, torch.where(dy < -H / 2, dy + H, dy))
                    dx = torch.where(dx > W / 2, dx - W, torch.where(dx < -W / 2, dx + W, dx))
                    sum_dy += dy
                    sum_dx += dx
                    path_len += torch.hypot(dy, dx)
                prev_cy, prev_cx = cy, cx
                if prev_A is not None:
                    vitality += (A - prev_A).abs().mean(dim=(1, 2, 3))
                    vit_n += 1
                prev_A = A.clone()
            if t in sample_set:
                frames[t] = self.render_centered_rgb(A)

        final_mass = A.sum(dim=(1, 2, 3))
        mass_drift = ((final_mass - init_mass).abs() / init_mass.clamp(min=1e-8)).cpu().numpy()
        _, _, final_conc = self.circular_com_and_conc(A)
        net_disp = torch.hypot(sum_dy, sum_dx)
        straightness = (net_disp / path_len.clamp(min=1e-6)).clamp(0.0, 1.0)
        # Active pixel fraction (cells with mass > 0.05)
        area_frac = (A.sum(dim=1) > 0.05).float().mean(dim=(1, 2))
        metrics = {
            "net_disp": net_disp.cpu().numpy(),
            "path_len": path_len.cpu().numpy(),
            "straightness": straightness.cpu().numpy(),
            "conc": final_conc.cpu().numpy(),
            "area_frac": area_frac.cpu().numpy(),
            "vitality": (vitality / max(1, vit_n)).cpu().numpy(),
            "mass_drift": mass_drift,
        }
        return frames, metrics, A


# ---------------------------------------------------------------------------
# CLIP Perceptual Scorer (OpenAI CLIP ViT-B/32 via HuggingFace Transformers)
# ---------------------------------------------------------------------------
class CLIPVisionScorer:
    def __init__(self, device: torch.device):
        from transformers import CLIPModel, CLIPTokenizer

        self.device = device
        model_id = "openai/clip-vit-base-patch32"
        print(f"[CLIP] Loading {model_id} on {device}...", flush=True)
        self.model = CLIPModel.from_pretrained(model_id).to(device).eval()
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id)
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        toks = self.tokenizer(prompts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        out = self.model.get_text_features(**toks)
        feats = out if isinstance(out, torch.Tensor) else out.pooler_output
        return F.normalize(feats.float(), dim=-1)

    @torch.no_grad()
    def encode_images(self, rgb_bchw: torch.Tensor) -> torch.Tensor:
        """rgb_bchw: (B, 3, H, W) in [0, 1] -> L2-normalized CLIP embeddings (B, 512)."""
        x = F.interpolate(rgb_bchw, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        x = (x - self.mean) / self.std
        out = self.model.get_image_features(pixel_values=x)
        feats = out if isinstance(out, torch.Tensor) else out.pooler_output
        return F.normalize(feats.float(), dim=-1)


# ---------------------------------------------------------------------------
# Evolutionary Search Utilities
# ---------------------------------------------------------------------------
def sample_initial_raw(n: int, device: torch.device, gen: torch.Generator) -> torch.Tensor:
    """Sample structured initial genomes biased toward rich active-matter regimes."""
    raw = torch.randn((n, 15), device=device, generator=gen) * 0.65
    # Bias self-cohesion slightly positive for half the population so early generations are rich
    half = n // 2
    raw[:half, 0:3] = torch.abs(raw[:half, 0:3]) * 0.7 + 0.35
    raw[:, 12:15] *= 0.6
    return raw


def run_supervised_target(
    sim: BatchedFlowLeniaGPU,
    clip: CLIPVisionScorer,
    name: str,
    prompt: str,
    seed: int,
    generations: int = 24,
    pop_size: int = 32,
):
    """Experiment I: ASAL Supervised Target Search via elitist Gaussian ES."""
    t0 = time.time()
    g = torch.Generator(device=sim.device).manual_seed(seed)
    txt_emb = clip.encode_text([prompt])[0]  # (512,)

    mean = torch.zeros(15, device=sim.device)
    mean[0:3] = 0.55  # mild cohesive start
    sigma = torch.full((15,), 0.72, device=sim.device)

    best_score = -1e9
    best_raw = None
    best_clip = 0.0
    best_metrics = None
    best_frame = None
    best_emb = None
    history = []

    sample_steps = [120, 180, 220]

    for gen_idx in range(generations):
        if gen_idx == 0:
            pop = sample_initial_raw(pop_size, sim.device, g)
        else:
            eps = torch.randn((pop_size - 2, 15), device=sim.device, generator=g)
            children = mean.unsqueeze(0) + eps * sigma.unsqueeze(0)
            pop = torch.cat([best_raw.unsqueeze(0), mean.unsqueeze(0), children], dim=0)
        pop = pop.clamp(-2.8, 2.8)

        frames, metrics, _ = sim.rollout(pop, steps=220, sample_steps=sample_steps)
        # Multi-step ASAL target similarity (average over t=120, 180, 220)
        sims = []
        last_embs = None
        for st in sample_steps:
            embs = clip.encode_images(frames[st])
            sims.append((embs * txt_emb.unsqueeze(0)).sum(dim=-1))
            if st == 220:
                last_embs = embs
        clip_sim = torch.stack(sims, dim=0).mean(dim=0)  # (B,)

        # Gentle physical viability guard (reject uniform dust or single-pixel collapse)
        conc = torch.tensor(metrics["conc"], device=sim.device)
        area = torch.tensor(metrics["area_frac"], device=sim.device)
        vit = torch.tensor(metrics["vitality"], device=sim.device)
        penalty = (
            torch.clamp(0.30 - conc, min=0.0) * 0.40
            + torch.clamp(conc - 0.985, min=0.0) * 1.20
            + torch.clamp(0.025 - area, min=0.0) * 2.00
            + torch.clamp(0.0005 - vit, min=0.0) * 10.0
        )
        fitness = clip_sim - penalty

        order = torch.argsort(fitness, descending=True)
        top_idx = int(order[0].item())
        top_fit = float(fitness[top_idx].item())
        top_clip = float(clip_sim[top_idx].item())

        if top_fit > best_score:
            best_score = top_fit
            best_clip = top_clip
            best_raw = pop[top_idx].clone()
            best_frame = frames[220][top_idx].cpu().numpy()
            best_emb = last_embs[top_idx].cpu().numpy()
            best_metrics = {k: float(v[top_idx]) for k, v in metrics.items()}

        # Elite recombination (top 8 weighted)
        elites = pop[order[:8]]
        weights = torch.tensor([0.28, 0.21, 0.16, 0.12, 0.09, 0.06, 0.05, 0.03], device=sim.device)
        new_mean = (elites * weights.unsqueeze(1)).sum(dim=0)
        elite_std = torch.sqrt(((elites - new_mean.unsqueeze(0)) ** 2 * weights.unsqueeze(1)).sum(dim=0) + 1e-6)
        mean = 0.65 * new_mean + 0.35 * mean
        sigma = (0.72 * sigma + 0.28 * (elite_std * 1.15)).clamp(0.10, 0.85)

        history.append(
            {
                "gen": gen_idx,
                "best_clip": round(best_clip, 5),
                "gen_best_clip": round(top_clip, 5),
                "gen_mean_clip": round(float(clip_sim.mean().item()), 5),
            }
        )
        if (gen_idx + 1) % 8 == 0:
            print(f"    ... {name} gen {gen_idx+1}/{generations}: best CLIP={best_clip:.4f}", flush=True)

    elapsed = time.time() - t0
    P, ratios = decode_genomes(best_raw.unsqueeze(0))
    print(
        f"  [Target: {name}] CLIP={best_clip:.4f} | disp={best_metrics['net_disp']:.1f}px "
        f"| str={best_metrics['straightness']:.2f} | conc={best_metrics['conc']:.2f} "
        f"| drift={best_metrics['mass_drift']:.2e} ({elapsed:.1f}s)",
        flush=True,
    )
    return {
        "id": f"target_{name.lower().replace(' ', '_')}",
        "name": name,
        "category": "target",
        "prompt": prompt,
        "clip_target_score": round(best_clip, 5),
        "raw": [round(float(x), 5) for x in best_raw.cpu().tolist()],
        "P": [round(float(x), 5) for x in P[0].cpu().tolist()],
        "ratios": [round(float(x), 5) for x in ratios[0].cpu().tolist()],
        "metrics": {k: round(v, 6) for k, v in best_metrics.items()},
        "history": history,
        "emb": best_emb,
        "frame": best_frame,
    }


def compute_oe_scores(embs_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact ASAL Open-Endedness score (Kumar et al., 2024 Eq. 2):
      embs_seq: (S, B, D) normalized CLIP embeddings at S timesteps.
      For each k in 1..S-1: nearest_past_sim(k) = max_{0 <= j < k} <z_k, z_j>
      novelty(k) = 1 - nearest_past_sim(k)
      OE = mean_{k=1..S-1} novelty(k)   (higher = more open-ended!)
    Returns: (oe_score (B,), novelty_curve (B, S-1))
    """
    S, B, D = embs_seq.shape
    # Pairwise cosine similarity per batch element: (B, S, S)
    z = embs_seq.permute(1, 0, 2)  # (B, S, D)
    sim_mat = torch.bmm(z, z.transpose(1, 2))  # (B, S, S)
    novelties = []
    for k in range(1, S):
        max_past = sim_mat[:, k, :k].max(dim=-1).values
        novelties.append(1.0 - max_past)
    curve = torch.stack(novelties, dim=1)  # (B, S-1)
    return curve.mean(dim=1), curve


def run_open_endedness_search(
    sim: BatchedFlowLeniaGPU,
    clip: CLIPVisionScorer,
    seed: int = 303,
    generations: int = 18,
    pop_size: int = 24,
):
    """Experiment II: ASAL Open-Endedness Search (temporal historical novelty)."""
    t0 = time.time()
    g = torch.Generator(device=sim.device).manual_seed(seed)
    sample_steps = [30, 60, 90, 120, 150, 180, 210, 240, 270, 300]

    mean = torch.zeros(15, device=sim.device)
    sigma = torch.full((15,), 0.80, device=sim.device)

    best_oe = -1e9
    best_raw = None
    best_curve = None
    best_metrics = None
    best_frame = None
    best_emb = None
    history = []

    # Also capture a static coral baseline from gen 0 (lowest OE with high conc) for comparison
    static_baseline = None

    for gen_idx in range(generations):
        if gen_idx == 0:
            pop = sample_initial_raw(pop_size, sim.device, g)
        else:
            eps = torch.randn((pop_size - 2, 15), device=sim.device, generator=g)
            children = mean.unsqueeze(0) + eps * sigma.unsqueeze(0)
            pop = torch.cat([best_raw.unsqueeze(0), mean.unsqueeze(0), children], dim=0)
        pop = pop.clamp(-2.8, 2.8)

        frames, metrics, _ = sim.rollout(pop, steps=300, sample_steps=sample_steps)
        seq_embs = torch.stack([clip.encode_images(frames[st]) for st in sample_steps], dim=0)  # (S, B, 512)
        oe_scores, curves = compute_oe_scores(seq_embs)

        conc = torch.tensor(metrics["conc"], device=sim.device)
        area = torch.tensor(metrics["area_frac"], device=sim.device)
        penalty = (
            torch.clamp(0.28 - conc, min=0.0) * 0.25
            + torch.clamp(conc - 0.985, min=0.0) * 0.80
            + torch.clamp(0.03 - area, min=0.0) * 1.50
        )
        fitness = oe_scores - penalty

        if gen_idx == 0:
            # Find a clean, cohesive static baseline (high conc, low OE)
            valid_static = (conc > 0.55) & (conc < 0.96) & (area > 0.04)
            if valid_static.any():
                masked_oe = torch.where(valid_static, oe_scores, torch.full_like(oe_scores, 99.0))
                s_idx = int(torch.argmin(masked_oe).item())
            else:
                s_idx = int(torch.argmin(oe_scores).item())
            P_s, r_s = decode_genomes(pop[s_idx : s_idx + 1])
            static_baseline = {
                "oe_score": round(float(oe_scores[s_idx].item()), 5),
                "novelty_curve": [round(float(x), 5) for x in curves[s_idx].cpu().tolist()],
                "P": [round(float(x), 5) for x in P_s[0].cpu().tolist()],
                "ratios": [round(float(x), 5) for x in r_s[0].cpu().tolist()],
            }

        order = torch.argsort(fitness, descending=True)
        top_idx = int(order[0].item())
        top_fit = float(fitness[top_idx].item())
        top_oe = float(oe_scores[top_idx].item())

        if top_fit > best_oe:
            best_oe = top_fit
            best_raw = pop[top_idx].clone()
            best_curve = curves[top_idx].cpu().tolist()
            best_frame = frames[300][top_idx].cpu().numpy()
            best_emb = seq_embs[-1, top_idx].cpu().numpy()
            best_metrics = {k: float(v[top_idx]) for k, v in metrics.items()}
            best_oe_raw = top_oe

        elites = pop[order[:6]]
        weights = torch.tensor([0.30, 0.22, 0.17, 0.13, 0.10, 0.08], device=sim.device)
        new_mean = (elites * weights.unsqueeze(1)).sum(dim=0)
        elite_std = torch.sqrt(((elites - new_mean.unsqueeze(0)) ** 2 * weights.unsqueeze(1)).sum(dim=0) + 1e-6)
        mean = 0.65 * new_mean + 0.35 * mean
        sigma = (0.74 * sigma + 0.26 * (elite_std * 1.18)).clamp(0.12, 0.90)

        history.append(
            {
                "gen": gen_idx,
                "best_oe": round(best_oe_raw, 5),
                "gen_best_oe": round(top_oe, 5),
                "gen_mean_oe": round(float(oe_scores.mean().item()), 5),
            }
        )
        if (gen_idx + 1) % 6 == 0:
            print(f"    ... Open-Ended gen {gen_idx+1}/{generations}: best OE={best_oe_raw:.4f}", flush=True)

    elapsed = time.time() - t0
    P, ratios = decode_genomes(best_raw.unsqueeze(0))
    print(
        f"  [Open-Ended] OE={best_oe_raw:.4f} (vs static {static_baseline['oe_score']:.4f}) "
        f"| disp={best_metrics['net_disp']:.1f}px | vit={best_metrics['vitality']:.4f} ({elapsed:.1f}s)",
        flush=True,
    )
    return {
        "id": "open_ended_morpher",
        "name": "Protean Morpher",
        "category": "open_ended",
        "prompt": "ASAL Open-Endedness: max historical CLIP novelty",
        "oe_score": round(best_oe_raw, 5),
        "novelty_curve": [round(float(x), 5) for x in best_curve],
        "sample_steps": sample_steps[1:],
        "static_baseline": static_baseline,
        "raw": [round(float(x), 5) for x in best_raw.cpu().tolist()],
        "P": [round(float(x), 5) for x in P[0].cpu().tolist()],
        "ratios": [round(float(x), 5) for x in ratios[0].cpu().tolist()],
        "metrics": {k: round(v, 6) for k, v in best_metrics.items()},
        "history": history,
        "emb": best_emb,
        "frame": best_frame,
    }


def mean_nn_cosine_distance(embs: np.ndarray) -> float:
    """Mean nearest-neighbor cosine distance (ASAL Illumination objective)."""
    sim = embs @ embs.T
    np.fill_diagonal(sim, -2.0)
    max_sim = sim.max(axis=1)
    return float(np.mean(1.0 - max_sim))


def run_illumination(
    sim: BatchedFlowLeniaGPU,
    clip: CLIPVisionScorer,
    seed_items: list[dict],
    archive_size: int = 40,
    rounds: int = 24,
    batch_size: int = 32,
    seed: int = 707,
):
    """Experiment III: ASAL Illumination (Quality-Diversity in 512D CLIP space)."""
    t0 = time.time()
    g = torch.Generator(device=sim.device).manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Initialize archive with random genomes
    init_raw = sample_initial_raw(archive_size, sim.device, g)
    frames, metrics, _ = sim.rollout(init_raw, steps=200, sample_steps=[200])
    embs = clip.encode_images(frames[200]).cpu().numpy()

    arch_raw = init_raw.cpu().numpy()
    arch_embs = embs.copy()
    arch_frames = frames[200].cpu().numpy()
    arch_metrics = [{k: float(v[i]) for k, v in metrics.items()} for i in range(archive_size)]

    illum_history = []
    cur_div = mean_nn_cosine_distance(arch_embs)
    illum_history.append({"round": 0, "mean_nn_dist": round(cur_div, 5), "accepted": 0})

    for rd in range(1, rounds + 1):
        # Pick random parents from archive (plus occasional fresh exploration)
        parent_idx = rng.integers(0, archive_size, size=batch_size)
        parents = arch_raw[parent_idx].copy()
        noise_scale = 0.45 if rd < rounds // 2 else 0.28
        children = parents + rng.normal(0.0, noise_scale, size=parents.shape)
        # 25% totally fresh random explorers (half strongly non-reciprocal for fast motility!)
        n_fresh = batch_size // 4
        children[:n_fresh] = rng.normal(0.0, 0.85, size=(n_fresh, 15))
        n_nr = n_fresh // 2
        # Inject strong cyclic non-reciprocal chase-flee priors (P[6..8] > 0, P[9..11] < 0)
        children[:n_nr, 0:3] = rng.uniform(0.5, 1.4, size=(n_nr, 3))
        children[:n_nr, 6:9] = rng.uniform(0.8, 1.8, size=(n_nr, 3))
        children[:n_nr, 9:12] = rng.uniform(-1.8, -0.7, size=(n_nr, 3))
        children = np.clip(children, -2.8, 2.8).astype(np.float32)

        ch_t = torch.tensor(children, device=sim.device)
        c_frames, c_metrics, _ = sim.rollout(ch_t, steps=200, sample_steps=[200])
        c_embs = clip.encode_images(c_frames[200]).cpu().numpy()
        c_frames_np = c_frames[200].cpu().numpy()

        accepted = 0
        # Greedy ASAL Illumination swap: replace most-crowded archive member if candidate increases mean NN distance
        for i in range(batch_size):
            # Require physically structured creature (not empty dust or collapsed pixel)
            if c_metrics["conc"][i] < 0.22 or c_metrics["conc"][i] > 0.99 or c_metrics["area_frac"][i] < 0.02:
                continue
            # Find the currently most redundant (highest max cosine sim) archive member
            sim_mat = arch_embs @ arch_embs.T
            np.fill_diagonal(sim_mat, -2.0)
            nn_sims = sim_mat.max(axis=1)
            victim = int(np.argmax(nn_sims))

            cand_embs = arch_embs.copy()
            cand_embs[victim] = c_embs[i]
            new_div = mean_nn_cosine_distance(cand_embs)
            if new_div > cur_div + 1e-5:
                arch_embs[victim] = c_embs[i]
                arch_raw[victim] = children[i]
                arch_frames[victim] = c_frames_np[i]
                arch_metrics[victim] = {k: float(v[i]) for k, v in c_metrics.items()}
                cur_div = new_div
                accepted += 1

        illum_history.append({"round": rd, "mean_nn_dist": round(cur_div, 5), "accepted": accepted})
        if rd % 6 == 0:
            print(f"    ... Illumination round {rd}/{rounds}: mean NN CLIP dist={cur_div:.4f}", flush=True)

    elapsed = time.time() - t0
    print(
        f"  [Illumination] {archive_size} archive | mean NN CLIP dist: "
        f"{illum_history[0]['mean_nn_dist']:.4f} -> {cur_div:.4f} ({elapsed:.1f}s)",
        flush=True,
    )

    # Zero-shot semantic taxonomy labels for illuminated creatures
    tag_prompts = [
        "a glowing jellyfish",
        "a dividing cell",
        "a spiral nautilus",
        "a crawling worm",
        "a starfish or flower",
        "a ring or halo",
        "a coral reef cluster",
        "a glowing orb or planet",
        "a moth or butterfly",
        "a twin-lobed amoeba",
    ]
    short_tags = [
        "Medusa",
        "Mitotic",
        "Spiral",
        "Crawler",
        "Radiate",
        "Torus",
        "Coral",
        "Orb",
        "Winged",
        "Amoeba",
    ]
    tag_embs = clip.encode_text(tag_prompts).cpu().numpy()  # (10, 512)

    # Combine named champions + illuminated archive for joint 2D CLIP Atlas projection
    all_items = list(seed_items)
    P_arch, r_arch = decode_genomes(torch.tensor(arch_raw, device=sim.device))
    P_arch_np = P_arch.cpu().numpy()
    r_arch_np = r_arch.cpu().numpy()

    for i in range(archive_size):
        tag_sims = arch_embs[i] @ tag_embs.T
        best_tag_idx = int(np.argmax(tag_sims))
        all_items.append(
            {
                "id": f"illum_{i:02d}",
                "name": f"{short_tags[best_tag_idx]}-{i+1:02d}",
                "category": "illuminated",
                "tag": short_tags[best_tag_idx],
                "tag_score": round(float(tag_sims[best_tag_idx]), 4),
                "raw": [round(float(x), 5) for x in arch_raw[i].tolist()],
                "P": [round(float(x), 5) for x in P_arch_np[i].tolist()],
                "ratios": [round(float(x), 5) for x in r_arch_np[i].tolist()],
                "metrics": {k: round(v, 6) for k, v in arch_metrics[i].items()},
                "emb": arch_embs[i],
                "frame": arch_frames[i],
            }
        )

    # Also tag the named champions
    for item in all_items[: len(seed_items)]:
        tag_sims = item["emb"] @ tag_embs.T
        best_tag_idx = int(np.argmax(tag_sims))
        item["tag"] = short_tags[best_tag_idx]
        item["tag_score"] = round(float(tag_sims[best_tag_idx]), 4)

    # 2D CLIP Phenotype Atlas coordinates via centered SVD (PCA) on 512D CLIP embeddings
    E = np.stack([it["emb"] for it in all_items], axis=0)  # (N, 512)
    E_c = E - E.mean(axis=0, keepdims=True)
    U_svd, S_svd, _ = np.linalg.svd(E_c, full_matrices=False)
    coords = U_svd[:, :2] * S_svd[:2]
    # Normalize to [-1, 1]
    max_abs = np.max(np.abs(coords), axis=0, keepdims=True) + 1e-8
    coords = coords / max_abs
    var_exp = (S_svd[:2] ** 2) / (np.sum(S_svd**2) + 1e-12)

    # Compute each creature's nearest-neighbor novelty inside the full atlas
    sim_all = E @ E.T
    np.fill_diagonal(sim_all, -2.0)
    nn_dist_all = 1.0 - sim_all.max(axis=1)

    for idx, it in enumerate(all_items):
        it["atlas_xy"] = [round(float(coords[idx, 0]), 4), round(float(coords[idx, 1]), 4)]
        it["nn_clip_dist"] = round(float(nn_dist_all[idx]), 4)

    return all_items, illum_history, [round(float(v), 4) for v in var_exp.tolist()]


def save_contact_sheet(items: list[dict], out_path: Path):
    """Save a crisp labeled contact sheet PNG of all discovered species."""
    n = len(items)
    cols = 9
    rows = math.ceil(n / cols)
    tile = 128
    pad = 8
    header_h = 26
    canvas_w = cols * (tile + pad) + pad
    canvas_h = rows * (tile + header_h + pad) + pad + 36
    img = Image.new("RGB", (canvas_w, canvas_h), (8, 12, 22))
    draw = ImageDraw.Draw(img)
    draw.text((12, 10), f"ASAL x Flow Lenia — {n} Discovered Creatures (Colab T4 + CLIP ViT-B/32)", fill=(220, 235, 255))

    for i, it in enumerate(items):
        r = i // cols
        c = i % cols
        x0 = pad + c * (tile + pad)
        y0 = 36 + pad + r * (tile + header_h + pad)
        frame = (np.clip(it["frame"], 0.0, 1.0).transpose(1, 2, 0) * 255).astype(np.uint8)
        pil_tile = Image.fromarray(frame).resize((tile, tile), Image.Resampling.BICUBIC)
        img.paste(pil_tile, (x0, y0))
        border_col = (56, 232, 255) if it["category"] == "target" else ((255, 185, 64) if it["category"] == "open_ended" else (48, 66, 98))
        draw.rectangle([x0, y0, x0 + tile - 1, y0 + tile - 1], outline=border_col, width=2 if it["category"] != "illuminated" else 1)
        label = it["name"][:16]
        sub = f"d={it['metrics']['net_disp']:.0f}px"
        draw.text((x0 + 2, y0 + tile + 2), label, fill=(230, 240, 255))
        draw.text((x0 + 2, y0 + tile + 13), sub, fill=(130, 165, 210))

    img.save(out_path)
    print(f"[Saved] Contact sheet -> {out_path}", flush=True)


def main():
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ASAL x Flow Lenia] Device: {device} | PyTorch {torch.__version__}", flush=True)
    if device.type == "cuda":
        print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)

    sim = BatchedFlowLeniaGPU(device)
    clip = CLIPVisionScorer(device)

    # --- Experiment I: Supervised Target Search (4 distinct biological prompts) ---
    print("\n=== Experiment I: ASAL Supervised Target Search ===", flush=True)
    targets_spec = [
        ("Abyssal Medusa", "a glowing bioluminescent jellyfish swimming in dark ocean water", 101),
        ("Mitotic Cell", "a dividing living biological cell with glowing nuclei and membranes", 102),
        ("Chiral Nautilus", "a glowing spiral sea creature like a nautilus shell in deep water", 103),
        ("Benthic Crawler", "a glowing segmented caterpillar or marine worm crawling in the dark", 104),
    ]
    champions = []
    for name, prompt, seed in targets_spec:
        champions.append(run_supervised_target(sim, clip, name, prompt, seed=seed, generations=24, pop_size=32))

    # --- Experiment II: Open-Endedness Search ---
    print("\n=== Experiment II: ASAL Open-Endedness Search ===", flush=True)
    oe_champ = run_open_endedness_search(sim, clip, seed=303, generations=18, pop_size=24)
    champions.append(oe_champ)

    # --- Experiment III: Illumination Atlas (40 diverse illuminated + 5 champions = 45 total) ---
    print("\n=== Experiment III: ASAL Illumination Atlas ===", flush=True)
    all_items, illum_history, pca_var = run_illumination(
        sim, clip, champions, archive_size=40, rounds=24, batch_size=32, seed=707
    )

    # --- Reference parity test vector (exact 30-step rollout of Abyssal Medusa) ---
    medusa_raw = torch.tensor([champions[0]["raw"]], dtype=torch.float32, device=device)
    _, par_metrics, par_A = sim.rollout(medusa_raw, steps=30, sample_steps=[30])
    parity_ref = {
        "species_id": champions[0]["id"],
        "steps": 30,
        "total_mass": round(float(par_A.sum().item()), 6),
        "channel_masses": [round(float(par_A[0, c].sum().item()), 6) for c in range(3)],
        "max_val": round(float(par_A.max().item()), 6),
        "center_cell": [round(float(par_A[0, c, 32, 32].item()), 6) for c in range(3)],
        "l2_norm": round(float(torch.sqrt((par_A * par_A).sum()).item()), 6),
    }

    # Prepare serializable atlas (drop raw 512D emb & 64x64 float frame; keep tiny 24x24 base64 or RGB thumbs)
    out_dir = Path("/content/asal_out") if Path("/content").exists() else Path("./asal_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_contact_sheet(all_items, out_dir / "asal_contact_sheet.png")

    # Strip large arrays, keep compact 20x20 RGB thumbnail list (base64 or hex) for instant Atlas hover/cards
    serializable_creatures = []
    for it in all_items:
        # Downsample 64x64 frame to 24x24 uint8 RGB for crisp instant Atlas preview
        frame_u8 = (np.clip(it["frame"], 0.0, 1.0).transpose(1, 2, 0) * 255).astype(np.uint8)
        thumb = np.array(Image.fromarray(frame_u8).resize((24, 24), Image.Resampling.BILINEAR), dtype=np.uint8)
        entry = {k: v for k, v in it.items() if k not in ("emb", "frame", "raw")}
        entry["thumb_b64"] = base64.b64encode(thumb.tobytes()).decode("ascii")
        serializable_creatures.append(entry)

    payload = {
        "meta": {
            "model": "openai/clip-vit-base-patch32",
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "grid": [H, W, C],
            "base_radius": BASE_RADIUS,
            "dt": DT,
            "theta_a": THETA_A,
            "n_repulsion": N_REPULSION,
            "spread_s": SPREAD_S,
            "max_step": MAX_STEP,
            "total_mass": TOTAL_MASS,
            "elapsed_sec": round(time.time() - t_start, 2),
            "pca_variance_explained": pca_var,
        },
        "kernel_bank": [
            {"src": s, "dst": d, "rel_r": r, "rings": rings, "mu": mu, "sigma": sig}
            for (s, d, r, rings, mu, sig) in KERNEL_BANK
        ],
        "palette": PALETTE,
        "bg_rgb": BG_RGB,
        "illumination_history": illum_history,
        "parity_ref": parity_ref,
        "creatures": serializable_creatures,
    }

    json_path = out_dir / "discovered_atlas.json"
    with open(json_path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"[Saved] Atlas JSON ({json_path.stat().st_size / 1024:.1f} KB) -> {json_path}", flush=True)
    print(f"[Done] Total runtime: {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
