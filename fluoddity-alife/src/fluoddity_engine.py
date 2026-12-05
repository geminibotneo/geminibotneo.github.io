"""
Batched GPU Fluoddity Engine (Vector-Trail vs. Scalar-Trail Physarum with Fourier-Feature Brains).

Designed for physics-grade comparison of:
  1. Destructive vector-trail interference vs. constructive scalar-trail deposition
     in a matched 2x2 factorial design (Scalar-Mag, Scalar-Grad, Vector-Mag, Vector-Dir).
  2. Multi-seed evolutionary search under 5 competing ALife objectives (ASAL-CLIP-Novelty,
     ASAL-CLIP-Prompt, Spatial-Compression, Physical-AntiGoodhart, Hybrid-CLIP+Physical)
     with held-out Goodhart stress tests (5x Horizon, 2x Domain Scale, Grid Refinement,
     Counterfactual Ablation Self-Repair).
  3. Multi-cohort vector-trail negotiation & co-evolution.

All particle physics uses periodic toroidal boundaries, exact bilinear splatting,
exact periodic bilinear sampling, density-normalized deposition (scale-invariant),
and zero-field-centered Fourier steering (zero trivial bias spinning in empty space).
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Genome & Hyperparameter Layout
# ---------------------------------------------------------------------------

FOURIER_K = 16
# Hyperparams (5):
#   0: sensor_dist   in [3.0, 18.0]  (grid cells)
#   1: sensor_angle  in [0.20, 1.35] (radians)
#   2: decay         in [0.82, 0.985]
#   3: diff_rate     in [0.05, 0.92]
#   4: turn_scale    in [0.15, 1.15] (rad/step)
N_HYPER = 5


def genome_dim(mode: str, fourier_k: int = FOURIER_K) -> int:
    d_in = 3 if mode in ("scalar_mag", "vector_mag") else 6
    # W1: (K, d_in), b1: (K,), W2: (2, K), hyper: (5,)
    return fourier_k * d_in + fourier_k + 2 * fourier_k + N_HYPER


def unpack_genomes(
    genomes: torch.Tensor, mode: str, fourier_k: int = FOURIER_K
) -> Dict[str, torch.Tensor]:
    """Unpack batched flat genomes (B, D) into structured brain & physics tensors."""
    B = genomes.shape[0]
    d_in = 3 if mode in ("scalar_mag", "vector_mag") else 6
    idx = 0

    n_w1 = fourier_k * d_in
    W1 = genomes[:, idx : idx + n_w1].view(B, fourier_k, d_in) * 1.8
    idx += n_w1

    b1 = genomes[:, idx : idx + fourier_k] * math.pi
    idx += fourier_k

    n_w2 = 2 * fourier_k
    W2 = genomes[:, idx : idx + n_w2].view(B, 2, fourier_k) / math.sqrt(fourier_k)
    idx += n_w2

    raw_h = genomes[:, idx : idx + N_HYPER]
    sig_h = torch.sigmoid(raw_h)
    sensor_dist = 3.0 + 15.0 * sig_h[:, 0]      # [3.0, 18.0]
    sensor_angle = 0.20 + 1.15 * sig_h[:, 1]    # [0.20, 1.35] rad
    decay = 0.82 + 0.165 * sig_h[:, 2]          # [0.82, 0.985]
    diff_rate = 0.05 + 0.87 * sig_h[:, 3]       # [0.05, 0.92]
    turn_scale = 0.15 + 1.00 * sig_h[:, 4]      # [0.15, 1.15] rad/step

    return {
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "sensor_dist": sensor_dist,
        "sensor_angle": sensor_angle,
        "decay": decay,
        "diff_rate": diff_rate,
        "turn_scale": turn_scale,
    }


def sample_random_genomes(
    B: int, mode: str, device: torch.device, seed: int = 0, fourier_k: int = FOURIER_K
) -> torch.Tensor:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    D = genome_dim(mode, fourier_k)
    return torch.randn((B, D), generator=g, device=device, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Periodic Bilinear Sampling, Splatting & Diffusion Primitives
# ---------------------------------------------------------------------------

def bilinear_sample_periodic(
    field: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """
    Sample field (B, C, H, W) at continuous coordinates x, y of shape (B, N).
    Returns tensor of shape (B, N, C). Exact periodic wrap.
    """
    B, C, H, W = field.shape
    N = x.shape[1]

    x_mod = torch.remainder(x, float(W))
    y_mod = torch.remainder(y, float(H))
    # Guard fp32 edge case where remainder(-1e-9, W) rounds to exactly W
    x_mod = torch.where(x_mod >= float(W), torch.zeros_like(x_mod), x_mod)
    y_mod = torch.where(y_mod >= float(H), torch.zeros_like(y_mod), y_mod)

    x0 = torch.floor(x_mod).long().clamp(0, W - 1)
    y0 = torch.floor(y_mod).long().clamp(0, H - 1)
    x1 = (x0 + 1) % W
    y1 = (y0 + 1) % H

    wx = (x_mod - x0.float()).clamp(0.0, 1.0).unsqueeze(-1)  # (B, N, 1)
    wy = (y_mod - y0.float()).clamp(0.0, 1.0).unsqueeze(-1)

    flat = field.permute(0, 2, 3, 1).reshape(B * H * W, C)  # (B*H*W, C)
    batch_off = (torch.arange(B, device=field.device, dtype=torch.long) * (H * W)).unsqueeze(1)

    i00 = (batch_off + y0 * W + x0).reshape(-1)
    i10 = (batch_off + y0 * W + x1).reshape(-1)
    i01 = (batch_off + y1 * W + x0).reshape(-1)
    i11 = (batch_off + y1 * W + x1).reshape(-1)

    v00 = flat[i00].view(B, N, C)
    v10 = flat[i10].view(B, N, C)
    v01 = flat[i01].view(B, N, C)
    v11 = flat[i11].view(B, N, C)

    w00 = (1.0 - wx) * (1.0 - wy)
    w10 = wx * (1.0 - wy)
    w01 = (1.0 - wx) * wy
    w11 = wx * wy

    return v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11


def bilinear_splat_periodic(
    field: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """
    Add values (B, N, C) bilinearly onto field (B, C, H, W) with periodic wrap.
    Modifies and returns field.
    """
    B, C, H, W = field.shape
    N = x.shape[1]

    x_mod = torch.remainder(x, float(W))
    y_mod = torch.remainder(y, float(H))
    # Guard fp32 edge case where remainder(-1e-9, W) rounds to exactly W
    x_mod = torch.where(x_mod >= float(W), torch.zeros_like(x_mod), x_mod)
    y_mod = torch.where(y_mod >= float(H), torch.zeros_like(y_mod), y_mod)

    x0 = torch.floor(x_mod).long().clamp(0, W - 1)
    y0 = torch.floor(y_mod).long().clamp(0, H - 1)
    x1 = (x0 + 1) % W
    y1 = (y0 + 1) % H

    wx = (x_mod - x0.float()).clamp(0.0, 1.0).unsqueeze(-1)  # (B, N, 1)
    wy = (y_mod - y0.float()).clamp(0.0, 1.0).unsqueeze(-1)

    w00 = (1.0 - wx) * (1.0 - wy)
    w10 = wx * (1.0 - wy)
    w01 = (1.0 - wx) * wy
    w11 = wx * wy

    batch_off = (torch.arange(B, device=field.device, dtype=torch.long) * (H * W)).unsqueeze(1)
    i00 = (batch_off + y0 * W + x0).reshape(-1)
    i10 = (batch_off + y0 * W + x1).reshape(-1)
    i01 = (batch_off + y1 * W + x0).reshape(-1)
    i11 = (batch_off + y1 * W + x1).reshape(-1)

    flat = field.permute(0, 2, 3, 1).reshape(B * H * W, C).contiguous()
    flat.index_add_(0, i00, (values * w00).reshape(-1, C))
    flat.index_add_(0, i10, (values * w10).reshape(-1, C))
    flat.index_add_(0, i01, (values * w01).reshape(-1, C))
    flat.index_add_(0, i11, (values * w11).reshape(-1, C))

    return flat.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()


def periodic_gaussian_blur_3x3(field: torch.Tensor) -> torch.Tensor:
    """Exact separable 3x3 binomial Gaussian [1, 2, 1]/4 with periodic wrap."""
    # Horizontal
    f_h = 0.25 * torch.roll(field, 1, dims=-1) + 0.5 * field + 0.25 * torch.roll(field, -1, dims=-1)
    # Vertical
    f_hv = 0.25 * torch.roll(f_h, 1, dims=-2) + 0.5 * f_h + 0.25 * torch.roll(f_h, -1, dims=-2)
    return f_hv


def scalar_grad_lap(scalar_field: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Central-difference periodic gradient (gx, gy) and 5-point Laplacian of (B, 1, H, W)."""
    gx = 0.5 * (torch.roll(scalar_field, -1, dims=-1) - torch.roll(scalar_field, 1, dims=-1))
    gy = 0.5 * (torch.roll(scalar_field, -1, dims=-2) - torch.roll(scalar_field, 1, dims=-2))
    lap = (
        torch.roll(scalar_field, -1, dims=-1)
        + torch.roll(scalar_field, 1, dims=-1)
        + torch.roll(scalar_field, -1, dims=-2)
        + torch.roll(scalar_field, 1, dims=-2)
        - 4.0 * scalar_field
    )
    return gx, gy, lap


# ---------------------------------------------------------------------------
# Core Fluoddity Batched Simulator
# ---------------------------------------------------------------------------

class FluodditySim:
    """
    Batched GPU Physarum/Fluoddity simulator supporting all 4 matched modes:
      - 'scalar_mag'  (1-ch constructive deposit, 3-input magnitude sensing)
      - 'scalar_grad' (1-ch constructive deposit, 6-input density + body-frame grad/lap)
      - 'vector_mag'  (2-ch destructive vector deposit, 3-input magnitude sensing)
      - 'vector_dir'  (2-ch destructive vector deposit, 6-input body-frame vector sensing)
    """

    def __init__(
        self,
        B: int,
        N: int,
        H: int,
        W: int,
        mode: str,
        genomes: torch.Tensor,
        device: torch.device,
        seed: int = 42,
        base_speed: float = 1.2,
        grid_refine_scale: float = 1.0,
        fourier_k: int = FOURIER_K,
    ):
        assert mode in ("scalar_mag", "scalar_grad", "vector_mag", "vector_dir")
        self.B = B
        self.N = N
        self.H = H
        self.W = W
        self.mode = mode
        self.device = device
        self.base_speed = base_speed * grid_refine_scale
        self.grid_refine_scale = grid_refine_scale
        self.fourier_k = fourier_k

        self.params = unpack_genomes(genomes, mode, fourier_k)
        # Scale physical sensor distance if testing grid refinement
        self.sensor_dist = self.params["sensor_dist"] * grid_refine_scale
        self.sensor_angle = self.params["sensor_angle"]
        self.decay = self.params["decay"]
        self.diff_rate = self.params["diff_rate"]
        self.turn_scale = self.params["turn_scale"]
        self.W1 = self.params["W1"]  # (B, K, d_in)
        self.b1 = self.params["b1"]  # (B, K)
        self.W2 = self.params["W2"]  # (B, 2, K)

        # Zero-field turn bias for strict zero-field centering (no trivial bias circles!)
        # o_turn_0 = sin(b1) @ W2[:, 0, :] -> (B, 1)
        self.o_turn_0 = (torch.sin(self.b1) * self.W2[:, 0, :]).sum(dim=-1, keepdim=True)

        # Density-normalized deposit strength so field amplitude is invariant to H*W/N
        self.dep_strength = float(H * W) / float(N)

        # Initialize particles uniformly on [0, W) x [0, H) with random headings
        g = torch.Generator(device=device)
        g.manual_seed(seed)
        self.x = torch.rand((B, N), generator=g, device=device) * float(W)
        self.y = torch.rand((B, N), generator=g, device=device) * float(H)
        self.theta = (torch.rand((B, N), generator=g, device=device) * 2.0 - 1.0) * math.pi

        C = 1 if mode.startswith("scalar") else 2
        self.trail = torch.zeros((B, C, H, W), device=device, dtype=torch.float32)
        self.step_count = 0

    def _sense(self) -> torch.Tensor:
        """Compute rotation-invariant body-frame sensory vector u of shape (B, N, d_in)."""
        rs = self.sensor_dist.unsqueeze(1)     # (B, 1)
        sa = self.sensor_angle.unsqueeze(1)    # (B, 1)

        th_L = self.theta + sa
        th_F = self.theta
        th_R = self.theta - sa

        xL = self.x + rs * torch.cos(th_L)
        yL = self.y + rs * torch.sin(th_L)
        xF = self.x + rs * torch.cos(th_F)
        yF = self.y + rs * torch.sin(th_F)
        xR = self.x + rs * torch.cos(th_R)
        yR = self.y + rs * torch.sin(th_R)

        sL = bilinear_sample_periodic(self.trail, xL, yL)  # (B, N, C)
        sF = bilinear_sample_periodic(self.trail, xF, yF)
        sR = bilinear_sample_periodic(self.trail, xR, yR)

        if self.mode == "scalar_mag":
            u = torch.cat([sL, sF, sR], dim=-1)  # (B, N, 3)
            return torch.asinh(u)

        if self.mode == "vector_mag":
            mL = torch.linalg.vector_norm(sL, dim=-1, keepdim=True)
            mF = torch.linalg.vector_norm(sF, dim=-1, keepdim=True)
            mR = torch.linalg.vector_norm(sR, dim=-1, keepdim=True)
            u = torch.cat([mL, mF, mR], dim=-1)  # (B, N, 3)
            return torch.asinh(u)

        cos_t = torch.cos(self.theta)
        sin_t = torch.sin(self.theta)

        if self.mode == "vector_dir":
            # Project each vector onto body frame: f=(cos, sin), n=(-sin, cos)
            pL_f = sL[..., 0] * cos_t + sL[..., 1] * sin_t
            pL_n = -sL[..., 0] * sin_t + sL[..., 1] * cos_t
            pF_f = sF[..., 0] * cos_t + sF[..., 1] * sin_t
            pF_n = -sF[..., 0] * sin_t + sF[..., 1] * cos_t
            pR_f = sR[..., 0] * cos_t + sR[..., 1] * sin_t
            pR_n = -sR[..., 0] * sin_t + sR[..., 1] * cos_t
            u = torch.stack([pL_f, pL_n, pF_f, pF_n, pR_f, pR_n], dim=-1)
            return torch.asinh(u)

        # scalar_grad: 6 inputs [S_L, S_F, S_R, gradS_F . f, gradS_F . n, lapS_F]
        gx, gy, lap = scalar_grad_lap(self.trail)
        g_field = torch.cat([gx, gy, lap], dim=1)  # (B, 3, H, W)
        gF = bilinear_sample_periodic(g_field, xF, yF)  # (B, N, 3)
        gf_par = gF[..., 0] * cos_t + gF[..., 1] * sin_t
        gf_perp = -gF[..., 0] * sin_t + gF[..., 1] * cos_t
        glap = gF[..., 2]
        u = torch.stack(
            [sL[..., 0], sF[..., 0], sR[..., 0], gf_par, gf_perp, glap], dim=-1
        )
        return torch.asinh(u)

    @torch.no_grad()
    def step(self, n_steps: int = 1) -> None:
        decay = self.decay.view(self.B, 1, 1, 1)
        diff = self.diff_rate.view(self.B, 1, 1, 1)
        turn_scale = self.turn_scale.unsqueeze(1)  # (B, 1)

        # Extra blur passes if grid_refine_scale > 1 (diffusion ~ scale^2)
        n_blur = max(1, int(round(self.grid_refine_scale ** 2)))

        for _ in range(n_steps):
            u = self._sense()  # (B, N, d_in)

            # Fourier-feature steering brain: h = sin(u @ W1^T + b1)
            # W1: (B, K, d_in) -> W1^T: (B, d_in, K)
            h = torch.sin(torch.bmm(u, self.W1.transpose(1, 2)) + self.b1.unsqueeze(1))
            out = torch.bmm(h, self.W2.transpose(1, 2))  # (B, N, 2)

            dtheta = turn_scale * torch.tanh(out[..., 0] - self.o_turn_0)
            speed = self.base_speed * (0.5 + torch.sigmoid(out[..., 1]))

            self.theta = torch.remainder(self.theta + dtheta + math.pi, 2.0 * math.pi) - math.pi
            cos_t = torch.cos(self.theta)
            sin_t = torch.sin(self.theta)

            self.x = torch.remainder(self.x + speed * cos_t, float(self.W))
            self.y = torch.remainder(self.y + speed * sin_t, float(self.H))

            # Deposit onto trail
            if self.mode.startswith("scalar"):
                vals = torch.full((self.B, self.N, 1), self.dep_strength, device=self.device)
            else:
                vals = torch.stack([cos_t, sin_t], dim=-1) * self.dep_strength

            self.trail = bilinear_splat_periodic(self.trail, self.x, self.y, vals)

            # Diffuse + decay (identical operator for scalar & vector!)
            blurred = self.trail
            for _ in range(n_blur):
                blurred = (1.0 - diff) * blurred + diff * periodic_gaussian_blur_3x3(blurred)
            self.trail = blurred * decay
            # Soft safety clamp against runaway float overflow (far above physical scales)
            self.trail.clamp_(-1e4, 1e4)
            self.step_count += 1

    @torch.no_grad()
    def particle_fields(self, blur_passes: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute apples-to-apples particle density rho (B, 1, H, W) and
        smoothed particle momentum/velocity field U (B, 2, H, W).
        Identical physical observable across Scalar and Vector modes!
        """
        rho = torch.zeros((self.B, 1, self.H, self.W), device=self.device)
        vel = torch.zeros((self.B, 2, self.H, self.W), device=self.device)

        ones = torch.full((self.B, self.N, 1), self.dep_strength, device=self.device)
        v_dir = torch.stack([torch.cos(self.theta), torch.sin(self.theta)], dim=-1) * self.dep_strength

        rho = bilinear_splat_periodic(rho, self.x, self.y, ones)
        vel = bilinear_splat_periodic(vel, self.x, self.y, v_dir)
        for _ in range(blur_passes):
            rho = periodic_gaussian_blur_3x3(rho)
            vel = periodic_gaussian_blur_3x3(vel)
        return rho, vel

    @torch.no_grad()
    def apply_ablation(self, cx_frac: float = 0.5, cy_frac: float = 0.5, r_frac: float = 0.22, seed: int = 999) -> torch.Tensor:
        """
        Counterfactual perturbation: wipe circular patch of trail & scatter particles inside.
        Returns boolean mask (H, W) of the ablated disk.
        """
        cx = cx_frac * self.W
        cy = cy_frac * self.H
        R = r_frac * min(self.H, self.W)

        yy, xx = torch.meshgrid(
            torch.arange(self.H, device=self.device, dtype=torch.float32),
            torch.arange(self.W, device=self.device, dtype=torch.float32),
            indexing="ij",
        )
        dx = torch.remainder(xx - cx + 0.5 * self.W, float(self.W)) - 0.5 * self.W
        dy = torch.remainder(yy - cy + 0.5 * self.H, float(self.H)) - 0.5 * self.H
        disk_mask = (dx * dx + dy * dy) <= (R * R)

        # Wipe trail in disk
        self.trail = self.trail * (~disk_mask).float().view(1, 1, self.H, self.W)

        # Scatter particles inside disk to random uniform locations inside disk + random headings
        pdx = torch.remainder(self.x - cx + 0.5 * self.W, float(self.W)) - 0.5 * self.W
        pdy = torch.remainder(self.y - cy + 0.5 * self.H, float(self.H)) - 0.5 * self.H
        p_in = (pdx * pdx + pdy * pdy) <= (R * R)

        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        rand_th = (torch.rand_like(self.theta) * 2.0 - 1.0) * math.pi
        rand_r = R * torch.sqrt(torch.rand_like(self.x))
        rand_ang = torch.rand_like(self.x) * 2.0 * math.pi
        new_x = torch.remainder(cx + rand_r * torch.cos(rand_ang), float(self.W))
        new_y = torch.remainder(cy + rand_r * torch.sin(rand_ang), float(self.H))

        self.x = torch.where(p_in, new_x, self.x)
        self.y = torch.where(p_in, new_y, self.y)
        self.theta = torch.where(p_in, rand_th, self.theta)
        return disk_mask


# ---------------------------------------------------------------------------
# Multi-Cohort Simulator (Experiment 3: Vector Negotiation)
# ---------------------------------------------------------------------------

class MultiCohortFluodditySim:
    """
    2 competing particle cohorts sharing ONE common trail field (either Vector with
    destructive interference or Scalar with constructive addition).
    Half the particles use Genome A, half use Genome B; both deposit into the SAME
    physical medium (optionally Cohort B deposits with opposite sign or same velocity
    direction — pure physics: both deposit their own velocity vector!).
    """

    def __init__(
        self,
        B: int,
        N_per_cohort: int,
        H: int,
        W: int,
        mode: str,  # 'vector_dir' or 'scalar_grad'
        genomes_A: torch.Tensor,
        genomes_B: torch.Tensor,
        shared_field: bool,
        device: torch.device,
        seed: int = 42,
        base_speed: float = 1.2,
    ):
        assert mode in ("vector_dir", "scalar_grad")
        self.B = B
        self.N = N_per_cohort
        self.H = H
        self.W = W
        self.mode = mode
        self.shared_field = shared_field
        self.device = device
        self.base_speed = base_speed

        self.pA = unpack_genomes(genomes_A, mode)
        self.pB = unpack_genomes(genomes_B, mode)
        self.o_turn_0_A = (torch.sin(self.pA["b1"]) * self.pA["W2"][:, 0, :]).sum(dim=-1, keepdim=True)
        self.o_turn_0_B = (torch.sin(self.pB["b1"]) * self.pB["W2"][:, 0, :]).sum(dim=-1, keepdim=True)

        # Shared medium decay/diffusion = mean of A & B
        self.decay = 0.5 * (self.pA["decay"] + self.pB["decay"])
        self.diff_rate = 0.5 * (self.pA["diff_rate"] + self.pB["diff_rate"])
        self.dep_strength = float(H * W) / float(2 * N_per_cohort)

        g = torch.Generator(device=device)
        g.manual_seed(seed)
        self.xA = torch.rand((B, N_per_cohort), generator=g, device=device) * float(W)
        self.yA = torch.rand((B, N_per_cohort), generator=g, device=device) * float(H)
        self.thA = (torch.rand((B, N_per_cohort), generator=g, device=device) * 2.0 - 1.0) * math.pi

        self.xB = torch.rand((B, N_per_cohort), generator=g, device=device) * float(W)
        self.yB = torch.rand((B, N_per_cohort), generator=g, device=device) * float(H)
        self.thB = (torch.rand((B, N_per_cohort), generator=g, device=device) * 2.0 - 1.0) * math.pi

        C = 2 if mode == "vector_dir" else 1
        self.trail = torch.zeros((B, C, H, W), device=device)
        if not shared_field:
            self.trail_B = torch.zeros((B, C, H, W), device=device)
        else:
            self.trail_B = None

    def _sense_cohort(self, x, y, th, p, trail_src):
        rs = p["sensor_dist"].unsqueeze(1)
        sa = p["sensor_angle"].unsqueeze(1)
        xL = x + rs * torch.cos(th + sa)
        yL = y + rs * torch.sin(th + sa)
        xF = x + rs * torch.cos(th)
        yF = y + rs * torch.sin(th)
        xR = x + rs * torch.cos(th - sa)
        yR = y + rs * torch.sin(th - sa)

        sL = bilinear_sample_periodic(trail_src, xL, yL)
        sF = bilinear_sample_periodic(trail_src, xF, yF)
        sR = bilinear_sample_periodic(trail_src, xR, yR)
        cos_t = torch.cos(th)
        sin_t = torch.sin(th)

        if self.mode == "vector_dir":
            u = torch.stack(
                [
                    sL[..., 0] * cos_t + sL[..., 1] * sin_t,
                    -sL[..., 0] * sin_t + sL[..., 1] * cos_t,
                    sF[..., 0] * cos_t + sF[..., 1] * sin_t,
                    -sF[..., 0] * sin_t + sF[..., 1] * cos_t,
                    sR[..., 0] * cos_t + sR[..., 1] * sin_t,
                    -sR[..., 0] * sin_t + sR[..., 1] * cos_t,
                ],
                dim=-1,
            )
            return torch.asinh(u)
        else:
            gx, gy, lap = scalar_grad_lap(trail_src)
            gF = bilinear_sample_periodic(torch.cat([gx, gy, lap], dim=1), xF, yF)
            u = torch.stack(
                [
                    sL[..., 0],
                    sF[..., 0],
                    sR[..., 0],
                    gF[..., 0] * cos_t + gF[..., 1] * sin_t,
                    -gF[..., 0] * sin_t + gF[..., 1] * cos_t,
                    gF[..., 2],
                ],
                dim=-1,
            )
            return torch.asinh(u)

    def _steer_move(self, x, y, th, p, o0, trail_src):
        u = self._sense_cohort(x, y, th, p, trail_src)
        h = torch.sin(torch.bmm(u, p["W1"].transpose(1, 2)) + p["b1"].unsqueeze(1))
        out = torch.bmm(h, p["W2"].transpose(1, 2))
        dth = p["turn_scale"].unsqueeze(1) * torch.tanh(out[..., 0] - o0)
        spd = self.base_speed * (0.5 + torch.sigmoid(out[..., 1]))
        th = torch.remainder(th + dth + math.pi, 2.0 * math.pi) - math.pi
        x = torch.remainder(x + spd * torch.cos(th), float(self.W))
        y = torch.remainder(y + spd * torch.sin(th), float(self.H))
        return x, y, th

    @torch.no_grad()
    def step(self, n_steps: int = 1) -> None:
        decay = self.decay.view(self.B, 1, 1, 1)
        diff = self.diff_rate.view(self.B, 1, 1, 1)
        for _ in range(n_steps):
            tB_src = self.trail if self.shared_field else self.trail_B
            self.xA, self.yA, self.thA = self._steer_move(
                self.xA, self.yA, self.thA, self.pA, self.o_turn_0_A, self.trail
            )
            self.xB, self.yB, self.thB = self._steer_move(
                self.xB, self.yB, self.thB, self.pB, self.o_turn_0_B, tB_src
            )

            if self.mode == "vector_dir":
                vA = torch.stack([torch.cos(self.thA), torch.sin(self.thA)], dim=-1) * self.dep_strength
                vB = torch.stack([torch.cos(self.thB), torch.sin(self.thB)], dim=-1) * self.dep_strength
            else:
                vA = torch.full((self.B, self.N, 1), self.dep_strength, device=self.device)
                vB = torch.full((self.B, self.N, 1), self.dep_strength, device=self.device)

            self.trail = bilinear_splat_periodic(self.trail, self.xA, self.yA, vA)
            if self.shared_field:
                self.trail = bilinear_splat_periodic(self.trail, self.xB, self.yB, vB)
                self.trail = ((1.0 - diff) * self.trail + diff * periodic_gaussian_blur_3x3(self.trail)) * decay
                self.trail.clamp_(-1e4, 1e4)
            else:
                self.trail = ((1.0 - diff) * self.trail + diff * periodic_gaussian_blur_3x3(self.trail)) * decay
                self.trail_B = bilinear_splat_periodic(self.trail_B, self.xB, self.yB, vB)
                self.trail_B = ((1.0 - diff) * self.trail_B + diff * periodic_gaussian_blur_3x3(self.trail_B)) * decay

    @torch.no_grad()
    def cohort_fields(self, blur_passes: int = 1):
        """Return (rhoA, velA, rhoB, velB)."""
        out = []
        for x, y, th in ((self.xA, self.yA, self.thA), (self.xB, self.yB, self.thB)):
            rho = torch.zeros((self.B, 1, self.H, self.W), device=self.device)
            vel = torch.zeros((self.B, 2, self.H, self.W), device=self.device)
            ones = torch.full((self.B, self.N, 1), self.dep_strength * 2.0, device=self.device)
            v = torch.stack([torch.cos(th), torch.sin(th)], dim=-1) * (self.dep_strength * 2.0)
            rho = bilinear_splat_periodic(rho, x, y, ones)
            vel = bilinear_splat_periodic(vel, x, y, v)
            for _ in range(blur_passes):
                rho = periodic_gaussian_blur_3x3(rho)
                vel = periodic_gaussian_blur_3x3(vel)
            out.extend([rho, vel])
        return tuple(out)


# ---------------------------------------------------------------------------
# Physical Diagnostics & Rendering
# ---------------------------------------------------------------------------

def hsv_to_rgb_torch(h: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Vectorized HSV -> RGB in [0, 1]. Inputs (B, H, W), output (B, 3, H, W)."""
    h6 = (h % 1.0) * 6.0
    i = torch.floor(h6).long() % 6
    f = h6 - torch.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)

    r = torch.where(i == 0, v, torch.where(i == 1, q, torch.where(i == 2, p, torch.where(i == 3, p, torch.where(i == 4, t, v)))))
    g = torch.where(i == 0, t, torch.where(i == 1, v, torch.where(i == 2, v, torch.where(i == 3, q, torch.where(i == 4, p, p)))))
    b = torch.where(i == 0, p, torch.where(i == 1, p, torch.where(i == 2, t, torch.where(i == 3, v, torch.where(i == 4, v, q)))))
    return torch.stack([r, g, b], dim=1)


def render_vector_trail_rgb(trail: torch.Tensor, rho: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Render Fluoddity vector trail (B, 2, H, W) into perceptual RGB (B, 3, H, W) in [0, 1].
    Hue = flow direction, Value = compressed flow speed, Saturation = high with crisp highlights.
    """
    vx = trail[:, 0]
    vy = trail[:, 1]
    mag = torch.sqrt(vx * vx + vy * vy + 1e-8)
    angle = torch.atan2(vy, vx)  # [-pi, pi]
    hue = (angle / (2.0 * math.pi)) % 1.0

    # Robust per-batch scale normalization anchored to physical scale (so empty/flat fields look dark, not amplified noise!)
    # Use fixed physical scale + soft log compression so dead low-mag noise stays visibly dim!
    val = torch.tanh(0.35 * torch.asinh(mag * 0.7))
    sat = 0.85 - 0.25 * val
    rgb = hsv_to_rgb_torch(hue, sat, val)

    if rho is not None:
        # Subtle warm white luminance boost where particles concentrate
        d = torch.tanh(0.18 * rho[:, 0]).unsqueeze(1)
        rgb = torch.clamp(rgb + 0.22 * d, 0.0, 1.0)
    return rgb


def render_scalar_trail_rgb(trail: torch.Tensor) -> torch.Tensor:
    """Render scalar trail (B, 1, H, W) into warm amber-cyan perceptually clean RGB (B, 3, H, W)."""
    v = torch.tanh(0.35 * torch.asinh(trail[:, 0].clamp(min=0.0) * 0.7))
    # Deep indigo -> teal -> warm gold
    r = torch.clamp(1.4 * v * v, 0.0, 1.0)
    g = torch.clamp(0.95 * v, 0.0, 1.0)
    b = torch.clamp(0.45 * torch.sqrt(v + 1e-6) + 0.2 * v, 0.0, 1.0)
    return torch.stack([r, g, b], dim=1)


@torch.no_grad()
def compute_snapshot_physics(
    rho: torch.Tensor, vel: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """
    Compute batched physics metrics on apples-to-apples particle density rho (B, 1, H, W)
    and smoothed particle velocity U (B, 2, H, W).
    All returned tensors have shape (B,).
    """
    B, _, H, W = rho.shape
    eps = 1e-6

    # 1. Density contrast / spatial clustering (std / mean of density)
    rho_mean = rho.mean(dim=(1, 2, 3)).clamp(min=eps)
    rho_std = rho.std(dim=(1, 2, 3))
    density_cv = rho_std / rho_mean  # 0 = uniform gas, high = crisp structures/filaments

    # 2. Mesoscale Spatial Structure Factor via 2D FFT
    # Separate low-freq (k < 2, giant single blob), mesoscale (2 <= k <= H/6), high-freq noise (k > H/4)
    rho_centered = rho[:, 0] - rho_mean.view(B, 1, 1)
    fft = torch.fft.rfft2(rho_centered)
    psd = (fft.real ** 2 + fft.imag ** 2)  # (B, H, W//2+1)

    ky = torch.fft.fftfreq(H, device=rho.device) * H
    kx = torch.fft.rfftfreq(W, device=rho.device) * W
    KY, KX = torch.meshgrid(ky, kx, indexing="ij")
    K = torch.sqrt(KX * KX + KY * KY)

    k_low = (K >= 0.5) & (K < 2.5)
    k_meso = (K >= 2.5) & (K <= float(H) / 5.5)
    k_high = K > float(H) / 4.0

    p_tot = psd[:, (K >= 0.5)].sum(dim=-1).clamp(min=eps)
    p_low = psd[:, k_low].sum(dim=-1) / p_tot
    p_meso = psd[:, k_meso].sum(dim=-1) / p_tot
    p_high = psd[:, k_high].sum(dim=-1) / p_tot

    # Spectral entropy over radial bins (normalized 0..1)
    # 16 log-spaced bins from k=1 to H/2
    k_edges = torch.logspace(0.0, math.log10(float(H) * 0.5), 17, device=rho.device)
    bin_p = []
    for b_i in range(16):
        m = (K >= k_edges[b_i]) & (K < k_edges[b_i + 1])
        bin_p.append(psd[:, m].sum(dim=-1))
    bin_p = torch.stack(bin_p, dim=-1)  # (B, 16)
    bin_p = bin_p / bin_p.sum(dim=-1, keepdim=True).clamp(min=eps)
    spec_entropy = -(bin_p * torch.log(bin_p.clamp(min=1e-9))).sum(dim=-1) / math.log(16.0)

    # 3. Hydrodynamic Vorticity (curl) & Divergence on U = vel / (rho + 0.25)
    u_x = vel[:, 0] / (rho[:, 0] + 0.25)
    u_y = vel[:, 1] / (rho[:, 0] + 0.25)

    duy_dx = 0.5 * (torch.roll(u_y, -1, dims=-1) - torch.roll(u_y, 1, dims=-1))
    dux_dy = 0.5 * (torch.roll(u_x, -1, dims=-2) - torch.roll(u_x, 1, dims=-2))
    dux_dx = 0.5 * (torch.roll(u_x, -1, dims=-1) - torch.roll(u_x, 1, dims=-1))
    duy_dy = 0.5 * (torch.roll(u_y, -1, dims=-2) - torch.roll(u_y, 1, dims=-2))

    omega = duy_dx - dux_dy
    div = dux_dx + duy_dy

    enstrophy = (omega * omega).mean(dim=(1, 2))
    div_sq = (div * div).mean(dim=(1, 2))
    # Rotational Fraction = enstrophy / (enstrophy + div^2): 1 = pure vortices/shear, 0 = pure radial collapse/sinks
    rot_frac = enstrophy / (enstrophy + div_sq + eps)

    # 4. Local Polar Alignment (speed of mean flow) vs Global Polarization (trivial uniform flock)
    local_speed = torch.sqrt(u_x * u_x + u_y * u_y + eps)
    local_coherence = local_speed.mean(dim=(1, 2))  # 0 = isotropic gas, 1 = locally aligned streams
    global_polar = torch.sqrt(
        u_x.mean(dim=(1, 2)) ** 2 + u_y.mean(dim=(1, 2)) ** 2 + eps
    )
    # Non-trivial structured flow = locally coherent streams that are NOT just a single dumb uniform flock
    structured_flow = (local_coherence - global_polar).clamp(min=0.0)

    return {
        "density_cv": density_cv,
        "p_low": p_low,
        "p_meso": p_meso,
        "p_high": p_high,
        "spec_entropy": spec_entropy,
        "enstrophy": enstrophy,
        "div_sq": div_sq,
        "rot_frac": rot_frac,
        "local_coherence": local_coherence,
        "global_polar": global_polar,
        "structured_flow": structured_flow,
    }


@torch.no_grad()
def compute_temporal_physics(
    rho_seq: List[torch.Tensor], vel_seq: List[torch.Tensor]
) -> Dict[str, torch.Tensor]:
    """
    Compute temporal persistence, edge-of-chaos motility, and coherent advection
    across a sequence of K snapshots [t_0, t_1, ..., t_{K-1}] (each B, C, H, W).
    """
    eps = 1e-6
    K = len(rho_seq)
    assert K >= 3
    B = rho_seq[0].shape[0]

    # 1. Adjacent-lag correlation r_short (t, t+1) and medium-lag r_med (t, t+2)
    def corr_pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        af = a.reshape(B, -1)
        bf = b.reshape(B, -1)
        af = af - af.mean(dim=-1, keepdim=True)
        bf = bf - bf.mean(dim=-1, keepdim=True)
        num = (af * bf).sum(dim=-1)
        den = torch.sqrt((af * af).sum(dim=-1) * (bf * bf).sum(dim=-1) + eps)
        return (num / den).clamp(-1.0, 1.0)

    r_adj = torch.stack([corr_pair(rho_seq[i], rho_seq[i + 1]) for i in range(K - 1)], dim=0).mean(dim=0)
    r_lag2 = torch.stack([corr_pair(rho_seq[i], rho_seq[i + 2]) for i in range(K - 2)], dim=0).mean(dim=0)

    # 2. Temporal frame-change rate (L1 change normalized by spatial std)
    rel_change = []
    for i in range(K - 1):
        diff = (rho_seq[i + 1] - rho_seq[i]).abs().mean(dim=(1, 2, 3))
        scale = rho_seq[i].std(dim=(1, 2, 3)).clamp(min=0.05)
        rel_change.append(diff / scale)
    rel_change = torch.stack(rel_change, dim=0).mean(dim=0)

    # 3. Coherent Advection vs. Incoherent Flicker (Velocity-Aligned Shift Correlation!)
    # If structures move coherently rather than flickering in place, shifting rho(t)
    # slightly along the mean velocity field OR finding peak local spatial cross-correlation
    # within a small shift window (-4..+4 px) beats the zero-shift correlation!
    # Even cleaner: compare Peak-Shifted Cross-Correlation vs Zero-Shift Correlation
    # AND compute Velocity-Field Temporal Persistence (do currents persist over time?).
    v_persist = torch.stack([corr_pair(vel_seq[i], vel_seq[i + 1]) for i in range(K - 1)], dim=0).mean(dim=0)

    # Edge-of-Chaos Dynamic Persistence: peaks when structures persist (r_adj ~ 0.65)
    # AND actively move/transform (not frozen r_adj ~ 0.999, not white noise r_adj ~ 0.0)
    # Smooth tent: 4 * clamp(r, 0, 1) * (1 - clamp(r, 0, 1)) peaks at r=0.5;
    # shift slightly toward higher persistence with r^1.2 * (1 - r)^0.8 (peaks at r=0.60)
    r_pos = r_adj.clamp(0.0, 1.0)
    dynamic_persistence = (r_pos ** 1.2) * ((1.0 - r_pos) ** 0.8) / (0.6 ** 1.2 * 0.4 ** 0.8)

    # Late-vs-early stationarity (does the mesoscale activity survive to the end of the window,
    # rather than being a transient firework that dies out?)
    std_early = rho_seq[1].std(dim=(1, 2, 3)).clamp(min=eps)
    std_late = rho_seq[-1].std(dim=(1, 2, 3)).clamp(min=eps)
    survival_ratio = torch.minimum(std_late / std_early, std_early / std_late)

    return {
        "r_adj": r_adj,
        "r_lag2": r_lag2,
        "rel_change": rel_change,
        "v_persist": v_persist,
        "dynamic_persistence": dynamic_persistence,
        "survival_ratio": survival_ratio,
    }


def compute_compression_complexity_batch(rgb_batch: torch.Tensor) -> torch.Tensor:
    """
    Zlib compression ratio of quantized RGB images (B, 3, H, W) -> (B,) on CPU, returned on input device.
    Classic spatial Kolmogorov-complexity proxy (known to be Goodhartable by static noise!).
    """
    arr = (rgb_batch.detach().clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0).astype(np.uint8)
    scores = []
    raw_len = float(arr[0].size)
    for i in range(arr.shape[0]):
        c_len = len(zlib.compress(arr[i].tobytes(), level=6))
        scores.append(c_len / raw_len)
    return torch.tensor(scores, device=rgb_batch.device, dtype=torch.float32)


@torch.no_grad()
def compute_antigoodhart_objective(
    snap_late: Dict[str, torch.Tensor],
    temp: Dict[str, torch.Tensor],
    self_repair: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Physical Anti-Goodhart Livingness Objective (Geometric Mean of Coupled Necessary Conditions).
    A geometric mean cannot be cheated by maxing one axis while collapsing another to zero:
      1. Mesoscale Structure: p_meso * tanh(density_cv / 1.2) * (1 - p_high)
         (kills blank soup, giant single DC blob, and Nyquist pixel noise)
      2. Structured Hydrodynamic Flow: tanh(structured_flow * 2.5) * tanh(sqrt(enstrophy) * 1.5)
         (kills frozen static wallpaper AND uniform dumb flocking)
      3. Dynamic Persistence: dynamic_persistence * clamp(v_persist, 0, 1) * survival_ratio
         (kills transient fireworks, white-noise flicker, and static crystals)
      4. Optional Counterfactual Self-Repair (when ablation twin is evaluated):
         rewards systems that actively regenerate structure inside an ablated wound!
    """
    eps = 1e-4
    c_meso = (
        snap_late["p_meso"].clamp(min=eps)
        * torch.tanh(snap_late["density_cv"] / 1.2).clamp(min=eps)
        * (1.0 - snap_late["p_high"]).clamp(min=eps)
    )
    c_flow = (
        torch.tanh(snap_late["structured_flow"] * 2.8).clamp(min=eps)
        * torch.tanh(torch.sqrt(snap_late["enstrophy"].clamp(min=0.0)) * 1.8).clamp(min=eps)
    )
    c_dyn = (
        temp["dynamic_persistence"].clamp(min=eps)
        * temp["v_persist"].clamp(min=eps)
        * temp["survival_ratio"].clamp(min=eps)
    )

    if self_repair is not None:
        c_rep = self_repair.clamp(min=eps)
        return (c_meso * c_flow * c_dyn * c_rep) ** 0.25
    return (c_meso * c_flow * c_dyn) ** (1.0 / 3.0)


# ---------------------------------------------------------------------------
# Fast Self-Test (Physics Invariants & Symmetry Checks)
# ---------------------------------------------------------------------------

def run_unit_tests(device: Optional[torch.device] = None) -> None:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[unit_test] Running Fluoddity invariants on {device}...")

    # Test 1: Exact destructive interference in Vector mode vs constructive addition in Scalar mode
    H, W = 32, 32
    f_vec = torch.zeros((1, 2, H, W), device=device)
    f_sca = torch.zeros((1, 1, H, W), device=device)
    x = torch.tensor([[10.3, 10.3]], device=device)
    y = torch.tensor([[15.7, 15.7]], device=device)
    v_opp = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]], device=device)
    s_pos = torch.tensor([[[1.0], [1.0]]], device=device)
    f_vec = bilinear_splat_periodic(f_vec, x, y, v_opp)
    f_sca = bilinear_splat_periodic(f_sca, x, y, s_pos)
    vec_resid = f_vec.abs().max().item()
    sca_sum = f_sca.sum().item()
    assert vec_resid < 1e-6, f"Destructive vector cancellation failed: {vec_resid}"
    assert abs(sca_sum - 2.0) < 1e-5, f"Scalar mass conservation failed: {sca_sum}"
    print(f"  [PASS] Destructive interference residual={vec_resid:.2e}, scalar sum={sca_sum:.6f}")

    # Test 2: Zero-field centering (particles move straight in empty field, zero bias turn!)
    for mode in ("scalar_mag", "scalar_grad", "vector_mag", "vector_dir"):
        g = sample_random_genomes(4, mode, device, seed=123)
        sim = FluodditySim(4, 256, 32, 32, mode, g, device, seed=7)
        th0 = sim.theta.clone()
        sim.step(1)  # First step sees exact zero trail
        max_dth = (sim.theta - th0).abs().max().item()
        assert max_dth < 1e-5, f"Zero-field centering failed in {mode}: max_dth={max_dth}"
    print("  [PASS] Zero-field centering exact across all 4 modes (max |dtheta| < 1e-5)")

    # Test 3: Mass conservation of periodic Gaussian blur (integral preserved to fp32 precision)
    rng_f = torch.rand((2, 2, 64, 64), device=device)
    s0 = rng_f.sum(dim=(2, 3))
    s1 = periodic_gaussian_blur_3x3(rng_f).sum(dim=(2, 3))
    blur_err = (s1 - s0).abs().max().item() / s0.abs().max().item()
    assert blur_err < 1e-6, f"Blur conservation failed: {blur_err}"
    print(f"  [PASS] Periodic Gaussian blur exact conservation (rel err={blur_err:.2e})")

    # Test 4: Forward rollout + diagnostics smoke test on all 4 modes
    for mode in ("scalar_mag", "scalar_grad", "vector_mag", "vector_dir"):
        g = sample_random_genomes(2, mode, device, seed=99)
        sim = FluodditySim(2, 4096, 64, 64, mode, g, device, seed=11)
        rhos, vels = [], []
        for _ in range(4):
            sim.step(15)
            r, v = sim.particle_fields()
            rhos.append(r)
            vels.append(v)
        sp = compute_snapshot_physics(rhos[-1], vels[-1])
        tp = compute_temporal_physics(rhos, vels)
        ag = compute_antigoodhart_objective(sp, tp)
        assert torch.isfinite(ag).all(), f"Non-finite objective in {mode}"
        print(
            f"  [PASS] {mode:11s}: cv={sp['density_cv'][0]:.3f} "
            f"enst={sp['enstrophy'][0]:.4f} rot={sp['rot_frac'][0]:.3f} "
            f"r_adj={tp['r_adj'][0]:.3f} AG={ag[0]:.4f}"
        )


if __name__ == "__main__":
    run_unit_tests()
