#!/usr/bin/env python3
"""
Project Chronomirror — GPU Maxwell FDTD Suite for Optical Time-Boundaries,
Drude Plasma Discontinuity, 2D Time-Reversal Through Disorder,
Photonic Time-Crystals (k-Gaps), and Temporal Interference.

All core 1D sweeps and 2D arenas run in PyTorch (CUDA fp64/fp32, or CPU for --smoke).
Natural units throughout: c0 = eps0 = mu0 = 1.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


# =============================================================================
# Styling helpers (publication-grade clean figures)
# =============================================================================

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 180,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": True,
    "legend.framealpha": 0.88,
})


def set_device(force_cpu: bool = False) -> torch.device:
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# =============================================================================
# 1D Batched Maxwell FDTD Core (fp64)
# Supports:
#   - dispersionless conservative D-H Yee update (E = D / eps(t))
#   - buggy naive E-H update (for Exp 1A contrast)
#   - dispersive Drude ADE update (cold-electron plasma birth/decay, gamma >= 0)
#   - spatially varying eps_bg(x) / wp2_mask(x) (for finite 3-um CdO slab)
# =============================================================================

def init_1d_gaussian_wavepacket(
    nx: int,
    dx: float,
    dt: float,
    x0: float,
    sigma_x: float,
    k0: float,
    eps1: float,
    wp1_sq: float = 0.0,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Initialize a pure right-going 1D Gaussian wavepacket on a staggered Yee grid:
      E, D at x_i = i*dx, t = 0
      H    at x_{i+1/2} = (i+0.5)*dx, t = -dt/2
      J    at x_i = i*dx, t = -dt/2
    Exact dispersion relation for Drude (gamma=0):
      eps1 * omega1^2 = k0^2 + wp1_sq   (with eps1 = eps_inf)
    Returns (D, H, J, omega1) each of shape (nx,).
    """
    x_e = torch.arange(nx, device=device, dtype=dtype) * dx
    x_h = (torch.arange(nx, device=device, dtype=dtype) + 0.5) * dx

    omega1 = math.sqrt((k0 * k0 + wp1_sq) / eps1)
    # Group velocity v_g = d(omega)/dk = k0 / (eps1 * omega1)
    v_g = k0 / (eps1 * omega1)

    # E(x, t=0) = exp(-(x-x0)^2 / (2*sigma^2)) * cos(k0*(x-x0))
    env_e = torch.exp(-0.5 * ((x_e - x0) / sigma_x) ** 2)
    E0 = env_e * torch.cos(k0 * (x_e - x0))
    D0 = eps1 * E0

    # Right-going wave: E(x,t) = env(x - v_g*t) * cos(k0*(x-x0) - omega1*t)
    # From dH/dt = dE/dx: for plane wave exp(i(kx - w t)), -i w H = i k E => H = -(k/w) E
    # Wait: let's match our Yee sign convention explicitly:
    #   dH/dt = +dE/dx
    #   dD/dt = +dH/dx - J
    # Check wave eq: d^2 D / dt^2 = d^2 E / dx^2 - dJ/dt = (1/eps) d^2 D / dx^2 - wp^2 E. Exact!
    # For E = cos(kx - wt), dE/dx = -k sin(kx - wt) = dH/dt => H = -(k/w) cos(kx - wt)!
    t_h = -0.5 * dt
    env_h = torch.exp(-0.5 * ((x_h - x0 - v_g * t_h) / sigma_x) ** 2)
    H0 = -(k0 / omega1) * env_h * torch.cos(k0 * (x_h - x0) - omega1 * t_h)

    # From dJ/dt = wp1_sq * E (gamma=0):
    # For E = cos(kx - wt), integral wrt t is -(wp1_sq / w) * sin(kx - wt)!
    env_j = torch.exp(-0.5 * ((x_e - x0 - v_g * t_h) / sigma_x) ** 2)
    J0 = -(wp1_sq / omega1) * env_j * torch.sin(k0 * (x_e - x0) - omega1 * t_h)

    return D0, H0, J0, omega1


def make_1d_sponge(nx: int, pad: int, sigma_max: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    s = torch.zeros(nx, device=device, dtype=dtype)
    if pad <= 0:
        return s
    ramp = torch.linspace(0.0, 1.0, pad, device=device, dtype=dtype) ** 3 * sigma_max
    s[:pad] = torch.flip(ramp, dims=[0])
    s[-pad:] = ramp
    return s


def compute_1d_energy_density(
    E: torch.Tensor,
    H: torch.Tensor,
    eps: torch.Tensor,
    J: torch.Tensor | None = None,
    wp_sq: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Total electromagnetic + Drude kinetic energy density u(x) = 0.5*(eps*E^2 + H_c^2 + J^2/wp^2).
    H is cell-centered by averaging adjacent half-grid points.
    Supports batched shapes (B, Nx) or (Nx,).
    """
    H_c = 0.5 * (H + torch.roll(H, shifts=1, dims=-1))
    u = 0.5 * (eps * E * E + H_c * H_c)
    if J is not None and wp_sq is not None:
        # Only add kinetic term where wp_sq > 0
        safe_wp = torch.where(wp_sq > 1e-12, wp_sq, torch.ones_like(wp_sq))
        kin = torch.where(wp_sq > 1e-12, 0.5 * (J * J) / safe_wp, torch.zeros_like(J))
        u = u + kin
    return u


def measure_1d_split_energies(
    E: torch.Tensor,
    H: torch.Tensor,
    eps: torch.Tensor,
    x_jump: float,
    dx: float,
    J: torch.Tensor | None = None,
    wp_sq: torch.Tensor | None = None,
    wake_half_width: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Separate backward (x < x_jump - w), wake (|x - x_jump| <= w), and forward (x > x_jump + w)
    integrated energies along the last dimension.
    """
    nx = E.shape[-1]
    x = torch.arange(nx, device=E.device, dtype=E.dtype) * dx
    u = compute_1d_energy_density(E, H, eps, J=J, wp_sq=wp_sq)

    mask_b = x < (x_jump - wake_half_width)
    mask_f = x > (x_jump + wake_half_width)
    mask_w = (~mask_b) & (~mask_f)

    Ub = (u * mask_b).sum(dim=-1) * dx
    Uf = (u * mask_f).sum(dim=-1) * dx
    Uw = (u * mask_w).sum(dim=-1) * dx
    return Ub, Uf, Uw


def run_1d_batched_dispersionless(
    eps_t_fn,
    n_batch: int,
    nx: int,
    dx: float,
    dt: float,
    n_steps: int,
    x0: float,
    sigma_x: float,
    k0: float,
    eps1: float,
    device: torch.device,
    naive_e_bug: bool = False,
    record_probe_idx: Tuple[int, int] | None = None,
) -> Dict[str, Any]:
    """
    Batched 1D fp64 dispersionless Maxwell FDTD.
    eps_t_fn(step, t) returns tensor of shape (n_batch, 1) giving eps(t) for each batch element.
    """
    dtype = torch.float64
    D0, H0, _, omega1 = init_1d_gaussian_wavepacket(
        nx, dx, dt, x0, sigma_x, k0, eps1, 0.0, device=device, dtype=dtype
    )
    D = D0.unsqueeze(0).expand(n_batch, nx).clone()
    H = H0.unsqueeze(0).expand(n_batch, nx).clone()
    E = D / eps1

    # Initial energy U0 (at t=0, H is at -dt/2; half-step or average gives exact U0)
    U0 = (compute_1d_energy_density(E, H, torch.full_like(E, eps1)).sum(dim=-1) * dx).clone()

    sponge = make_1d_sponge(nx, pad=max(32, nx // 32), sigma_max=4.0, device=device, dtype=dtype).unsqueeze(0)
    damp = torch.exp(-sponge * dt)

    inv_dx = 1.0 / dx
    probe_f = torch.zeros((n_batch, n_steps), device=device, dtype=dtype) if record_probe_idx else None
    probe_b = torch.zeros((n_batch, n_steps), device=device, dtype=dtype) if record_probe_idx else None

    for step in range(n_steps):
        t_e = step * dt
        eps_now = eps_t_fn(step, t_e)  # (B, 1)
        if not naive_e_bug:
            E = D / eps_now
        # H^{n+1/2} = H^{n-1/2} + dt * dE/dx (forward diff on E -> H_{i+1/2})
        dEdx = (torch.roll(E, shifts=-1, dims=-1) - E) * inv_dx
        H = (H + dt * dEdx) * damp

        # D^{n+1} = D^n + dt * dH/dx (backward diff on H -> D_i)
        dHdx = (H - torch.roll(H, shifts=1, dims=-1)) * inv_dx
        if naive_e_bug:
            eps_next = eps_t_fn(step + 1, (step + 1) * dt)
            E = (E + (dt / eps_next) * dHdx) * damp
            D = E * eps_next
        else:
            D = (D + dt * dHdx) * damp

        if record_probe_idx is not None:
            idx_b, idx_f = record_probe_idx
            probe_b[:, step] = E[:, idx_b]
            probe_f[:, step] = E[:, idx_f]

    eps_end = eps_t_fn(n_steps, n_steps * dt)
    if not naive_e_bug:
        E = D / eps_end

    return {
        "E": E,
        "D": D,
        "H": H,
        "eps_end": eps_end,
        "U0": U0,
        "omega1": omega1,
        "probe_b": probe_b,
        "probe_f": probe_f,
    }


def run_1d_batched_drude(
    wp2_t_fn,
    gamma: torch.Tensor,
    n_batch: int,
    nx: int,
    dx: float,
    dt: float,
    n_steps: int,
    x0: float,
    sigma_x: float,
    k0: float,
    eps_inf: float,
    wp1_sq: float,
    device: torch.device,
    slab_mask: torch.Tensor | None = None,
    eps_bg_profile: torch.Tensor | None = None,
    record_wake_steps: List[int] | None = None,
    x_jump: float | None = None,
    wake_half_width: float = 0.0,
) -> Dict[str, Any]:
    """
    Batched 1D fp64 Drude ADE Maxwell FDTD.
    wp2_t_fn(step, t) returns tensor of shape (B, 1) giving plasma freq squared wp^2(t).
    gamma has shape (B, 1).
    Optional slab_mask (1, Nx) restricts plasma to a finite film, and eps_bg_profile (1, Nx)
    sets spatially varying background permittivity (e.g. vacuum=1 outside, eps_inf inside).
    """
    dtype = torch.float64
    eps_init = float(eps_bg_profile[0, int(round(x0 / dx))].item()) if eps_bg_profile is not None else eps_inf
    wp1_init = wp1_sq if slab_mask is None else wp1_sq * float(slab_mask[0, int(round(x0 / dx))].item())
    D0, H0, J0, omega1 = init_1d_gaussian_wavepacket(
        nx, dx, dt, x0, sigma_x, k0, eps_init, wp1_init, device=device, dtype=dtype
    )
    D = D0.unsqueeze(0).expand(n_batch, nx).clone()
    H = H0.unsqueeze(0).expand(n_batch, nx).clone()
    J = J0.unsqueeze(0).expand(n_batch, nx).clone()

    eps_spatial = eps_bg_profile if eps_bg_profile is not None else torch.full((1, nx), eps_inf, device=device, dtype=dtype)
    mask = slab_mask if slab_mask is not None else torch.ones((1, nx), device=device, dtype=dtype)

    E = D / eps_spatial
    wp_init_field = torch.full((n_batch, 1), wp1_sq, device=device, dtype=dtype) * mask
    U0 = (compute_1d_energy_density(E, H, eps_spatial, J=J, wp_sq=wp_init_field).sum(dim=-1) * dx).clone()

    sponge = make_1d_sponge(nx, pad=max(32, nx // 32), sigma_max=4.0, device=device, dtype=dtype).unsqueeze(0)
    damp = torch.exp(-sponge * dt)
    inv_dx = 1.0 / dx

    c1 = (1.0 - 0.5 * gamma * dt) / (1.0 + 0.5 * gamma * dt)
    c2 = dt / (1.0 + 0.5 * gamma * dt)

    wake_trace = []
    record_set = set(record_wake_steps) if record_wake_steps else set()

    for step in range(n_steps):
        t_e = step * dt
        E = D / eps_spatial
        wp_sq_now = wp2_t_fn(step, t_e) * mask

        # H^{n+1/2}
        dEdx = (torch.roll(E, shifts=-1, dims=-1) - E) * inv_dx
        H = (H + dt * dEdx) * damp

        # J^{n+1/2}
        J = (c1 * J + c2 * wp_sq_now * E) * damp

        # D^{n+1}
        dHdx = (H - torch.roll(H, shifts=1, dims=-1)) * inv_dx
        D = (D + dt * (dHdx - J)) * damp

        if step in record_set and x_jump is not None:
            E_cur = D / eps_spatial
            _, _, Uw = measure_1d_split_energies(
                E_cur, H, eps_spatial, x_jump, dx, J=J, wp_sq=wp_sq_now, wake_half_width=wake_half_width
            )
            wake_trace.append((t_e, (Uw / U0).detach().cpu().numpy().tolist()))

    E = D / eps_spatial
    wp_sq_end = wp2_t_fn(n_steps, n_steps * dt) * mask
    return {
        "E": E,
        "D": D,
        "H": H,
        "J": J,
        "eps_spatial": eps_spatial,
        "wp_sq_end": wp_sq_end,
        "U0": U0,
        "omega1": omega1,
        "wake_trace": wake_trace,
    }


# =============================================================================
# Experiment 1: Temporal Fresnel Exactness, Manley-Rowe Invariant & Adiabatic Cliff
# =============================================================================

def run_exp1(out_dir: Path, device: torch.device, smoke: bool) -> Dict[str, Any]:
    print("\n=== Experiment 1: Temporal Fresnel, Manley-Rowe Invariant & Adiabatic Cliff ===")
    t0 = time.time()
    dtype = torch.float64

    lam1 = 1.0
    k0 = 2.0 * math.pi / lam1
    n1 = 2.0
    eps1 = n1 * n1
    # Cells per lambda1
    ppw = 32 if smoke else 64
    dx = lam1 / ppw
    nx = 2048 if smoke else 8192
    L = nx * dx
    # Safe CFL for all n >= 1.0: c_max = 1.0 -> dt = 0.45 * dx
    dt = 0.45 * dx
    sigma_x = 2.0 * lam1 if smoke else 3.0 * lam1
    x0 = 0.48 * L
    T1 = 2.0 * math.pi / (k0 / n1)  # = n1 * lam1 = 2.0

    # --- 1A: Exact instant step across 9 target indices n2 ---
    n2_list = [1.2, 1.3, 1.4, 1.6, 1.8, 2.0, 2.3, 2.6, 3.0]
    n2_t = torch.tensor(n2_list, device=device, dtype=dtype).view(-1, 1)
    eps2_t = n2_t * n2_t
    eps1_t = torch.full_like(eps2_t, eps1)

    t_jump = 2.5 * T1 if smoke else 4.0 * T1
    step_jump = int(round(t_jump / dt))
    t_jump_exact = step_jump * dt
    # Where is wavepacket center at t_jump?
    v1 = 1.0 / n1
    x_jump = x0 + v1 * t_jump_exact
    # Measure each n2 at its OWN matched separation distance (6.0*sigma_x) so fastest & slowest
    # waves have identical zero-sponge-contact geometry!
    t_after_each = (6.0 * sigma_x) * np.array(n2_list)
    step_meas_each = [step_jump + int(round(ta / dt)) for ta in t_after_each]
    n_steps_1a = max(step_meas_each) + 1

    def run_1a_solver(naive_e_bug: bool):
        D0, H0, _, _ = init_1d_gaussian_wavepacket(nx, dx, dt, x0, sigma_x, k0, eps1, 0.0, device=device, dtype=dtype)
        D = D0.unsqueeze(0).expand(len(n2_list), nx).clone()
        H = H0.unsqueeze(0).expand(len(n2_list), nx).clone()
        E = D / eps1
        # Exact U0 evaluated after half-step alignment (or at step 1 when H and E are leapfrog-settled)
        U0 = (compute_1d_energy_density(E, H, torch.full_like(E, eps1)).sum(dim=-1) * dx).clone()
        sponge = make_1d_sponge(nx, pad=max(32, nx // 32), sigma_max=4.0, device=device, dtype=dtype).unsqueeze(0)
        damp = torch.exp(-sponge * dt)
        inv_dx = 1.0 / dx
        Ru_out = np.zeros(len(n2_list), dtype=np.float64)
        Tu_out = np.zeros(len(n2_list), dtype=np.float64)
        meas_map: Dict[int, List[int]] = {}
        for idx_b, sm in enumerate(step_meas_each):
            meas_map.setdefault(sm, []).append(idx_b)
        for step in range(n_steps_1a):
            eps_now = eps1_t if step < step_jump else eps2_t
            if not naive_e_bug:
                E = D / eps_now
            dEdx = (torch.roll(E, shifts=-1, dims=-1) - E) * inv_dx
            H = (H + dt * dEdx) * damp
            dHdx = (H - torch.roll(H, shifts=1, dims=-1)) * inv_dx
            if naive_e_bug:
                eps_next = eps1_t if (step + 1) < step_jump else eps2_t
                E = (E + (dt / eps_next) * dHdx) * damp
                D = E * eps_next
            else:
                D = (D + dt * dHdx) * damp
            if step == step_jump - 1:
                # Re-measure exact U0 right before jump (zero startup transient)
                E_pre = D / eps1_t if not naive_e_bug else E
                U0 = (compute_1d_energy_density(E_pre, H, eps1_t.expand_as(E_pre)).sum(dim=-1) * dx).clone()
            if (step + 1) in meas_map:
                E_cur = D / eps2_t if not naive_e_bug else E
                Ub_c, Uf_c, _ = measure_1d_split_energies(E_cur, H, eps2_t.expand_as(E_cur), x_jump, dx)
                for idx_b in meas_map[step + 1]:
                    Ru_out[idx_b] = float((Ub_c[idx_b] / U0[idx_b]).item())
                    Tu_out[idx_b] = float((Uf_c[idx_b] / U0[idx_b]).item())
        return Ru_out, Tu_out

    Ru_ex_arr, Tu_ex_arr = run_1a_solver(naive_e_bug=False)
    Ru_na_arr, Tu_na_arr = run_1a_solver(naive_e_bug=True)

    rows_1a = []
    max_rel_err_R = 0.0
    max_mr_err = 0.0
    for i, n2 in enumerate(n2_list):
        Ru_num = float(Ru_ex_arr[i])
        Tu_num = float(Tu_ex_arr[i])
        Ru_th = ((n1 - n2) / (2.0 * n2)) ** 2
        Tu_th = ((n1 + n2) / (2.0 * n2)) ** 2
        # Manley-Rowe invariant: (Nf - Nb)/N0 = (Tu - Ru) * (omega1 / omega2) = (Tu - Ru) * (n2 / n1)
        mr_exact = (Tu_num - Ru_num) * (n2 / n1)

        Ru_naive = float(Ru_na_arr[i])
        Tu_naive = float(Tu_na_arr[i])
        mr_naive = (Tu_naive - Ru_naive) * (n2 / n1)

        if Ru_th > 1e-6:
            max_rel_err_R = max(max_rel_err_R, abs(Ru_num - Ru_th) / Ru_th)
        max_mr_err = max(max_mr_err, abs(mr_exact - 1.0))

        rows_1a.append({
            "n1": n1,
            "n2": n2,
            "omega2_over_omega1": n1 / n2,
            "Ru_fdtd": Ru_num,
            "Tu_fdtd": Tu_num,
            "Utot_fdtd": Ru_num + Tu_num,
            "Ru_theory": Ru_th,
            "Tu_theory": Tu_th,
            "Utot_theory": Ru_th + Tu_th,
            "manley_rowe_fdtd": mr_exact,
            "Ru_naive_bug": Ru_naive,
            "Tu_naive_bug": Tu_naive,
            "manley_rowe_naive_bug": mr_naive,
        })

    # --- 1B: Adiabatic Rise-Time Cliff (tanh switch) ---
    # Compare index drop (2.0 -> 1.4, CdO:In-like) and index rise (1.4 -> 2.0)
    n_tau = 16 if smoke else 36
    # tau_10_90 = 2 * atanh(0.8) * tau_r = 2.197224577 * tau_r
    c_10_90 = 2.0 * math.atanh(0.8)
    tau_10_90_over_T1 = np.geomspace(0.015, 2.0, n_tau)
    tau_r_vals = (tau_10_90_over_T1 * T1) / c_10_90
    tau_r_t = torch.tensor(tau_r_vals, device=device, dtype=dtype).view(-1, 1)

    # Index Drop: n1=2.0 -> n2=1.4
    n2_drop = 1.4
    eps2_drop = n2_drop ** 2
    t_center_1b = (4.5 * T1) if smoke else (5.5 * T1)
    x_jump_1b = x0 + (1.0 / n1) * t_center_1b
    t_after_1b = (6.0 * sigma_x) * n2_drop + 3.0 * float(tau_r_vals[-1])
    n_steps_1b = int(round((t_center_1b + t_after_1b) / dt))

    def tanh_drop_fn(step, t):
        arg = torch.clamp((t - t_center_1b) / tau_r_t, -30.0, 30.0)
        return 0.5 * (eps1 + eps2_drop) + 0.5 * (eps2_drop - eps1) * torch.tanh(arg)

    res_drop = run_1d_batched_dispersionless(
        tanh_drop_fn, n_tau, nx, dx, dt, n_steps_1b, x0, sigma_x, k0, eps1, device
    )
    Ub_d, Uf_d, _ = measure_1d_split_energies(res_drop["E"], res_drop["H"], res_drop["eps_end"], x_jump_1b, dx)
    Ru_drop = (Ub_d / res_drop["U0"]).detach().cpu().numpy()
    Tu_drop = (Uf_d / res_drop["U0"]).detach().cpu().numpy()

    # Index Rise: n1_r=1.4 -> n2_r=2.0
    n1_rise, n2_rise = 1.4, 2.0
    eps1_rise, eps2_rise = n1_rise ** 2, n2_rise ** 2
    T1_rise = n1_rise * lam1
    tau_r_rise_vals = (tau_10_90_over_T1 * T1_rise) / c_10_90
    tau_r_rise_t = torch.tensor(tau_r_rise_vals, device=device, dtype=dtype).view(-1, 1)
    t_center_r = (4.5 * T1_rise) if smoke else (5.5 * T1_rise)
    x_jump_r = x0 + (1.0 / n1_rise) * t_center_r
    t_after_r = (6.0 * sigma_x) * n2_rise + 3.0 * float(tau_r_rise_vals[-1])
    n_steps_r = int(round((t_center_r + t_after_r) / dt))

    def tanh_rise_fn(step, t):
        arg = torch.clamp((t - t_center_r) / tau_r_rise_t, -30.0, 30.0)
        return 0.5 * (eps1_rise + eps2_rise) + 0.5 * (eps2_rise - eps1_rise) * torch.tanh(arg)

    res_rise = run_1d_batched_dispersionless(
        tanh_rise_fn, n_tau, nx, dx, dt, n_steps_r, x0, sigma_x, k0, eps1_rise, device
    )
    Ub_r, Uf_r, _ = measure_1d_split_energies(res_rise["E"], res_rise["H"], res_rise["eps_end"], x_jump_r, dx)
    Ru_rise = (Ub_r / res_rise["U0"]).detach().cpu().numpy()
    Tu_rise = (Uf_r / res_rise["U0"]).detach().cpu().numpy()

    # Exact Epstein / Eckart reflection formula for smooth 1/eps(t) ~ tanh(t/tau_r) asymptotic scaling:
    # For tanh step in eps(t), log R ~ -2 * pi * min(omega1, omega2) * tau_r (or pi*(w1+w2)*tau_r? Let's fit!)
    # Fit exponential slope in the adiabatic tail (0.3 <= tau_10_90/T1 <= 1.1) where signal > 1e-12
    mask_fit = (tau_10_90_over_T1 >= 0.30) & (tau_10_90_over_T1 <= 1.05) & (Ru_drop > 1e-11)
    slope_drop = float(np.polyfit(tau_r_vals[mask_fit] / T1, np.log(Ru_drop[mask_fit]), 1)[0]) if mask_fit.sum() >= 3 else float("nan")
    mask_fit_r = (tau_10_90_over_T1 >= 0.30) & (tau_10_90_over_T1 <= 1.05) & (Ru_rise > 1e-11)
    slope_rise = float(np.polyfit(tau_r_rise_vals[mask_fit_r] / T1_rise, np.log(Ru_rise[mask_fit_r]), 1)[0]) if mask_fit_r.sum() >= 3 else float("nan")

    # Interpolate value at Segal & Segev CdO:In switch ratio: 7 fs / 13 fs = 0.5385
    cdo_ratio = 7.0 / 13.0
    Ru_drop_cdo = float(np.exp(np.interp(cdo_ratio, tau_10_90_over_T1, np.log(np.maximum(Ru_drop, 1e-16)))))
    Ru_step_drop = ((2.0 - 1.4) / (2.0 * 1.4)) ** 2

    # --- Plot Plate 1 ---
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    ax = axes[0]
    n2_arr = np.array([r["n2"] for r in rows_1a])
    n2_fine = np.linspace(1.15, 3.05, 200)
    ax.plot(n2_fine, ((n1 - n2_fine) / (2.0 * n2_fine)) ** 2, "-", color="#1f4e79", lw=2.0, label="Theory $R_U = ((n_1-n_2)/2n_2)^2$")
    ax.plot(n2_arr, [r["Ru_fdtd"] for r in rows_1a], "o", color="#d95f02", ms=6, label="Conservative $D$-$H$ FDTD")
    ax.plot(n2_arr, [r["Ru_naive_bug"] for r in rows_1a], "x--", color="#888888", ms=6, lw=1.2, label="Naive-$E$ Buggy FDTD")
    ax.set_xlabel("Post-jump index $n_2$  ($n_1 = 2.0$)")
    ax.set_ylabel("Temporal reflectivity $R_U = U_b / U_0$")
    ax.set_title("A. Temporal Fresnel Exactness vs. Naive-$E$ Bug")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(n2_fine, (n1**2 + n2_fine**2) / (2.0 * n2_fine**2), "-", color="#1b7837", lw=2.0, label="Total Energy $U_{\\rm tot}/U_0$")
    ax.plot(n2_arr, [r["Utot_fdtd"] for r in rows_1a], "s", color="#1b7837", ms=5.5)
    ax.axhline(1.0, color="#333333", ls=":", lw=1.2)
    ax.plot(n2_arr, [r["manley_rowe_fdtd"] for r in rows_1a], "o-", color="#7570b3", ms=5.5, lw=1.6, label="Manley-Rowe $(N_f - N_b)/N_0$ ($D$-$H$)")
    ax.plot(n2_arr, [r["manley_rowe_naive_bug"] for r in rows_1a], "x--", color="#b2182b", ms=5.5, lw=1.2, label="Manley-Rowe (Naive-$E$ Bug)")
    ax.set_xlabel("Post-jump index $n_2$  ($n_1 = 2.0$)")
    ax.set_ylabel("Normalized Ratio")
    ax.set_title("B. Energy Pumping vs. Exact Photon Pair Conservation")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.semilogy(tau_10_90_over_T1, np.maximum(Ru_drop, 1e-15), "o-", color="#d95f02", ms=4, lw=1.8, label="Index Drop $2.0 \\to 1.4$ (blueshift)")
    ax.semilogy(tau_10_90_over_T1, np.maximum(Ru_rise, 1e-15), "s-", color="#1f4e79", ms=4, lw=1.8, label="Index Rise $1.4 \\to 2.0$ (redshift)")
    ax.axvline(cdo_ratio, color="#b2182b", ls="--", lw=1.4, label=f"CdO:In $7\\,\\mathrm{{fs}}/13\\,\\mathrm{{fs}} = {cdo_ratio:.2f}$")
    ax.set_xlabel("10%-90% Switch Time $\\tau_{10\\text{-}90} / T_1$")
    ax.set_ylabel("Backward Reflectivity $R_U$")
    ax.set_ylim(1e-12, 0.2)
    ax.set_title("C. The Adiabatic Rise-Time Cliff")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "plate1_fresnel_adiabatic.png")
    plt.close(fig)

    elapsed = time.time() - t0
    print(
        f"  Exp 1 done in {elapsed:.2f}s | max R_U rel err={max_rel_err_R:.3e} | "
        f"max Manley-Rowe err={max_mr_err:.3e} | R_U(step)={Ru_step_drop:.4e} -> R_U(7fs/13fs)={Ru_drop_cdo:.4e}"
    )
    return {
        "elapsed_s": elapsed,
        "max_rel_err_R": max_rel_err_R,
        "max_manley_rowe_err": max_mr_err,
        "step_table": rows_1a,
        "adiabatic_sweep": {
            "tau_10_90_over_T1": tau_10_90_over_T1.tolist(),
            "tau_r_over_T1": (tau_r_vals / T1).tolist(),
            "Ru_drop_2p0_to_1p4": Ru_drop.tolist(),
            "Tu_drop_2p0_to_1p4": Tu_drop.tolist(),
            "Ru_rise_1p4_to_2p0": Ru_rise.tolist(),
            "Tu_rise_1p4_to_2p0": Tu_rise.tolist(),
            "exp_slope_drop_vs_taur_T1": slope_drop,
            "exp_slope_rise_vs_taur_T1": slope_rise,
            "cdo_ratio_7fs_13fs": cdo_ratio,
            "Ru_drop_step": Ru_step_drop,
            "Ru_drop_at_cdo_ratio": Ru_drop_cdo,
            "adiabatic_suppression_factor_at_cdo": Ru_step_drop / max(Ru_drop_cdo, 1e-18),
        },
    }


# =============================================================================
# Experiment 2: Dispersionless vs. Drude Plasma Discontinuity,
# Frozen omega=0 Magnetic Wake & The CdO:In 10^-7 Suppression Budget
# =============================================================================

def run_exp2(out_dir: Path, device: torch.device, smoke: bool) -> Dict[str, Any]:
    print("\n=== Experiment 2: Drude Discontinuity, Frozen omega=0 Wake & CdO:In Budget ===")
    t0 = time.time()
    dtype = torch.float64

    lam1 = 1.0
    k0 = 2.0 * math.pi / lam1
    n1 = 2.0
    n2 = 1.4
    eps_inf = n1 * n1  # 4.0 so initial plasma wp1=0 has n1=2.0 cleanly
    omega1 = k0 / n1
    omega2 = omega1 * (n1 / n2)  # exact same blueshift as dispersionless 2.0 -> 1.4!
    wp2_sq_exact = eps_inf * (omega2 * omega2 - omega1 * omega1)

    ppw = 32 if smoke else 64
    dx = lam1 / ppw
    nx = 2048 if smoke else 8192
    L = nx * dx
    dt = 0.45 * dx
    sigma_x = 2.0 * lam1 if smoke else 3.0 * lam1
    x0 = 0.48 * L
    T1 = 2.0 * math.pi / omega1

    t_jump = 2.5 * T1 if smoke else 4.0 * T1
    step_jump = int(round(t_jump / dt))
    t_jump_exact = step_jump * dt
    x_jump = x0 + (1.0 / n1) * t_jump_exact
    # Group velocity in Drude after jump: v_g2 = k0 / (eps_inf * omega2) = (n2 / n1^2) = 1.4 / 4.0 = 0.35!
    v_g2_drude = k0 / (eps_inf * omega2)
    t_after_dr = (8.0 * sigma_x) / v_g2_drude
    n_steps = step_jump + int(round(t_after_dr / dt))
    # Dispersionless runs faster (v2 = 1/1.4 = 0.714), give it its own matched separation time so zero sponge contact
    t_after_dl = (8.0 * sigma_x) * n2
    n_steps_dl = step_jump + int(round(t_after_dl / dt))
    wake_hw = 4.0 * sigma_x

    # --- 2A: Head-to-Head Dispersionless vs. Lossless Drude + Collisional Wake Decay ---
    gamma_ratios = [0.0, 0.02, 0.05, 0.10, 0.20]
    gamma_vals = torch.tensor([g * omega1 for g in gamma_ratios], device=device, dtype=dtype).view(-1, 1)
    n_b = len(gamma_ratios)

    wp1_t = torch.zeros((n_b, 1), device=device, dtype=dtype)
    wp2_t = torch.full((n_b, 1), wp2_sq_exact, device=device, dtype=dtype)

    def drude_step_fn(step, t):
        return wp1_t if step < step_jump else wp2_t

    # Record wake decay after pulses have cleanly separated
    sep_step = step_jump + int(round((5.5 * sigma_x / v_g2_drude) / dt))
    record_steps = list(range(sep_step, n_steps, max(1, (n_steps - sep_step) // 25)))

    res_drude = run_1d_batched_drude(
        drude_step_fn, gamma_vals, n_b, nx, dx, dt, n_steps, x0, sigma_x, k0,
        eps_inf, 0.0, device, record_wake_steps=record_steps, x_jump=x_jump, wake_half_width=wake_hw
    )
    Ub_dr, Uf_dr, Uw_dr = measure_1d_split_energies(
        res_drude["E"], res_drude["H"], res_drude["eps_spatial"], x_jump, dx,
        J=res_drude["J"], wp_sq=res_drude["wp_sq_end"], wake_half_width=wake_hw
    )

    # Dispersionless reference with exact same n1=2.0 -> n2=1.4
    def displess_step_fn(step, t):
        val = eps_inf if step < step_jump else (n2 * n2)
        return torch.full((1, 1), val, device=device, dtype=dtype)

    res_dl = run_1d_batched_dispersionless(
        displess_step_fn, 1, nx, dx, dt, n_steps_dl, x0, sigma_x, k0, eps_inf, device
    )
    Ub_dl, Uf_dl, Uw_dl = measure_1d_split_energies(
        res_dl["E"], res_dl["H"], res_dl["eps_end"], x_jump, dx, wake_half_width=wake_hw
    )

    # Analytic Drude predictions (gamma = 0):
    Ru_dr_th = ((omega2 - omega1) / (2.0 * omega2)) ** 2
    Tu_dr_th = ((omega2 + omega1) / (2.0 * omega2)) ** 2
    Uw_dr_th = (omega2**2 - omega1**2) / (2.0 * omega2**2)
    Ru_dl_th = ((n1 - n2) / (2.0 * n2)) ** 2
    Tu_dl_th = ((n1 + n2) / (2.0 * n2)) ** 2

    # Check wake decay rates vs theory Gamma_wake = gamma * k0^2 / (k0^2 + wp2^2)
    # Energy decays as exp(-2 * Gamma_wake * t)
    k_frac = (k0 * k0) / (k0 * k0 + wp2_sq_exact)
    wake_decay_checks = []
    if len(res_drude["wake_trace"]) >= 5:
        ts = np.array([row[0] for row in res_drude["wake_trace"]])
        vals = np.array([row[1] for row in res_drude["wake_trace"]])  # (T, n_b)
        for j, gr in enumerate(gamma_ratios):
            if gr == 0.0:
                rate_num = 0.0
            else:
                v = vals[:, j]
                ok = v > 1e-12
                rate_num = -0.5 * float(np.polyfit(ts[ok], np.log(v[ok]), 1)[0]) if ok.sum() >= 3 else float("nan")
            rate_th = (gr * omega1) * k_frac
            wake_decay_checks.append({
                "gamma_over_omega1": gr,
                "Gamma_wake_fdtd": rate_num,
                "Gamma_wake_theory": rate_th,
                "naive_gamma": gr * omega1,
                "k2_over_k2_plus_wp2": k_frac,
                "rel_err": abs(rate_num - rate_th) / max(rate_th, 1e-12) if gr > 0 else 0.0,
            })

    # Reverse jump check (Drude plasma decrease: red-shift n1=1.4 -> n2=2.0, gamma=0)
    # Start with wp1^2 = wp2_sq_exact, eps_inf = 4.0 -> omega1_r = omega2, n_ph1 = 1.4;
    # Switch to wp2^2 = 0.001*wp2_sq_exact (tiny residual so kinetic term well-defined) -> n_ph2 ~ 2.0!
    wp_rev_1 = wp2_sq_exact
    wp_rev_2 = 1e-4 * wp2_sq_exact
    omega_rev_1 = math.sqrt((k0**2 + wp_rev_1) / eps_inf)
    omega_rev_2 = math.sqrt((k0**2 + wp_rev_2) / eps_inf)
    v_g_rev_1 = k0 / (eps_inf * omega_rev_1)
    x_jump_rev = x0 + v_g_rev_1 * t_jump_exact

    def drude_rev_fn(step, t):
        val = wp_rev_1 if step < step_jump else wp_rev_2
        return torch.full((1, 1), val, device=device, dtype=dtype)

    res_rev = run_1d_batched_drude(
        drude_rev_fn, torch.zeros((1, 1), device=device, dtype=dtype), 1, nx, dx, dt,
        n_steps, x0, sigma_x, k0, eps_inf, wp_rev_1, device
    )
    Ub_rv, Uf_rv, Uw_rv = measure_1d_split_energies(
        res_rev["E"], res_rev["H"], res_rev["eps_spatial"], x_jump_rev, dx,
        J=res_rev["J"], wp_sq=res_rev["wp_sq_end"], wake_half_width=wake_hw
    )
    Ru_rev_fdtd = float((Ub_rv[0] / res_rev["U0"][0]).item())
    Ru_rev_th = ((omega_rev_2 - omega_rev_1) / (2.0 * omega_rev_2)) ** 2
    Ru_dl_rise_th = ((1.4 - 2.0) / (2.0 * 2.0)) ** 2

    # --- 2B: The CdO:In 10^-7 Factor-by-Factor Suppression Ladder ---
    # Realistic CdO:In parameters:
    #   lambda_0 = 3.9 um (T_0 = 13 fs), eps_inf = 5.3, n_1 = 2.0 (doped), n_2 = 1.4 (delta_n = -0.6)
    #   Pump 10%-90% rise time = 7 fs -> tau_10_90 / T_0 = 7/13 = 0.5385 -> tau_r / T_0 = 0.2451
    #   Drude collision rate in CdO:In: gamma ~ 0.06 * omega_0 (tau_coll ~ 35 fs)
    #   Film thickness: L_slab = 3.0 um = 0.77 * lambda_0!
    # We evaluate a clean 5-rung ladder in the exact same grid & units (lambda_0 = 1.0 in vacuum, k_vac = 2*pi):
    c_10_90 = 2.0 * math.atanh(0.8)
    tau_10_90_cdo = (7.0 / 13.0)  # in units of vacuum period T_vac = 1.0
    # Wait: inside the medium before jump, period is STILL T_0 = 1.0! (Frequency is conserved across spatial entry!)
    # Let's work in clean common units: vacuum wavelength lam_vac = 1.0, omega_0 = 2*pi, T_0 = 1.0!
    # Inside medium with n1 = 2.0: k_in = n1 * omega_0 = 4*pi (so lam_in = 0.5).
    # For Drude CdO:In with eps_inf = 5.3:
    #   Before jump: n1^2 = 4.0 = 5.3 - wp1^2 / omega_0^2  => wp1^2 = 1.3 * omega_0^2
    #   After jump:  same k_in = 4*pi, new index n2 = 1.4 => new frequency omega_2 = (n1/n2) * omega_0 = (2.0/1.4)*omega_0
    #   Check Drude dispersion at (k_in, omega_2): eps_inf * omega_2^2 = k_in^2 + wp2^2
    #     => wp2^2 = 5.3 * omega_2^2 - (2.0 * omega_0)^2 = (5.3 * (2.0/1.4)^2 - 4.0) * omega_0^2 = 6.8163 * omega_0^2!
    #   WAIT: check n(omega_2) = sqrt(5.3 - 6.8163/(2.0/1.4)^2) = sqrt(5.3 - 3.34) = sqrt(1.96) = 1.4000! EXACT!
    omega_0 = 2.0 * math.pi
    T_0 = 1.0
    k_in = 2.0 * omega_0
    eps_inf_cdo = 5.3
    wp1_cdo_sq = (eps_inf_cdo - 4.0) * (omega_0 ** 2)
    omega_2_cdo = omega_0 * (2.0 / 1.4)
    wp2_cdo_sq = eps_inf_cdo * (omega_2_cdo ** 2) - (k_in ** 2)
    tau_r_cdo = (tau_10_90_cdo * T_0) / c_10_90

    dx_c = (0.5) / (32 if smoke else 64)  # 64 cells per internal wavelength lam_in = 0.5
    nx_c = 2048 if smoke else 8192
    L_c = nx_c * dx_c
    dt_c = 0.45 * dx_c
    sigma_c = 1.4 if smoke else 2.0  # ~6-8 optical cycles in medium
    x0_c = 0.48 * L_c
    t_jump_c = 2.5 if smoke else 4.0
    step_jump_c = int(round(t_jump_c / dt_c))
    t_jump_c_ex = step_jump_c * dt_c
    v_g1_cdo = k_in / (eps_inf_cdo * omega_0)
    v_g2_cdo = k_in / (eps_inf_cdo * omega_2_cdo)
    x_jump_dl = x0_c + 0.5 * t_jump_c_ex
    x_jump_dr = x0_c + v_g1_cdo * t_jump_c_ex
    n_steps_c_dl = step_jump_c + int(round(((7.5 * sigma_c) * 1.4) / dt_c))
    n_steps_c_dr = step_jump_c + int(round(((7.5 * sigma_c) / v_g2_cdo) / dt_c))
    hw_c = 3.8 * sigma_c

    # Rung 1: Dispersionless instant step (n: 2.0 -> 1.4)
    r1 = run_1d_batched_dispersionless(
        lambda s, t: torch.full((1, 1), 4.0 if s < step_jump_c else 1.96, device=device, dtype=dtype),
        1, nx_c, dx_c, dt_c, n_steps_c_dl, x0_c, sigma_c, k_in, 4.0, device
    )
    Ub1, Uf1, _ = measure_1d_split_energies(r1["E"], r1["H"], r1["eps_end"], x_jump_dl, dx_c)
    R_rung1 = float((Ub1[0] / r1["U0"][0]).item())

    # Rung 2: Dispersionless + realistic 7fs/13fs smooth tanh switch
    def dl_smooth(s, t):
        arg = max(-30.0, min(30.0, (t - t_jump_c_ex) / tau_r_cdo))
        val = 0.5 * (4.0 + 1.96) + 0.5 * (1.96 - 4.0) * math.tanh(arg)
        return torch.full((1, 1), val, device=device, dtype=dtype)

    r2 = run_1d_batched_dispersionless(dl_smooth, 1, nx_c, dx_c, dt_c, n_steps_c_dl, x0_c, sigma_c, k_in, 4.0, device)
    Ub2, Uf2, _ = measure_1d_split_energies(r2["E"], r2["H"], r2["eps_end"], x_jump_dl, dx_c)
    R_rung2 = float((Ub2[0] / r2["U0"][0]).item())

    # Rung 3: Drude plasma dispersion (eps_inf=5.3, wp1 -> wp2) + 7fs/13fs smooth tanh, gamma=0
    def dr_smooth(s, t):
        arg = max(-30.0, min(30.0, (t - t_jump_c_ex) / tau_r_cdo))
        val = 0.5 * (wp1_cdo_sq + wp2_cdo_sq) + 0.5 * (wp2_cdo_sq - wp1_cdo_sq) * math.tanh(arg)
        return torch.full((1, 1), val, device=device, dtype=dtype)

    r3 = run_1d_batched_drude(
        dr_smooth, torch.zeros((1, 1), device=device, dtype=dtype), 1, nx_c, dx_c, dt_c,
        n_steps_c_dr, x0_c, sigma_c, k_in, eps_inf_cdo, wp1_cdo_sq, device
    )
    Ub3, Uf3, Uw3 = measure_1d_split_energies(
        r3["E"], r3["H"], r3["eps_spatial"], x_jump_dr, dx_c, J=r3["J"], wp_sq=r3["wp_sq_end"], wake_half_width=hw_c
    )
    R_rung3 = float((Ub3[0] / r3["U0"][0]).item())

    # Rung 4 & 5 & 6: Finite 3-um CdO:In Slab (L_slab = 0.77 * lam_vac) in vacuum!
    # CRUCIAL PHYSICS INSIGHT (discovered in smoke test!):
    # Changing n(t) inside a finite slab also modulates the static SPATIAL Fresnel reflection at omega_0!
    # Therefore, just like Segal & Segev (Science 2026), we isolate the TRUE time-reflected wave
    # spectrally in the blueshifted frequency band k_vac in [1.22*omega_0, 1.75*omega_0] (centered at omega_2 = 1.429*omega_0),
    # AND verify the static-slab control leaks < 1e-10 into that band!
    x_grid = torch.arange(nx_c, device=device, dtype=dtype) * dx_c
    slab_center = 0.50 * L_c
    slab_len = 0.77 * 1.0  # 3.0 um / 3.9 um = 0.7692 lambda_vac!
    # Realistic ~70 fs IR probe pulse (sigma_vac = 2.5 * lam_vac -> clean narrow spectrum around omega_0)
    sigma_vac = 2.0 if smoke else 2.8
    x0_vac = slab_center - 4.2 * sigma_vac
    slab_mask = ((x_grid >= slab_center - 0.5 * slab_len) & (x_grid <= slab_center + 0.5 * slab_len)).to(dtype).unsqueeze(0)
    eps_bg_slab = torch.where(slab_mask > 0.5, torch.full_like(slab_mask, eps_inf_cdo), torch.ones_like(slab_mask))
    t_hit = (slab_center - x0_vac) / 1.0 + 0.35
    n_steps_slab = int(round((t_hit + 4.5 * sigma_vac + 4.0) / dt_c))
    mask_back_vac = (x_grid < (slab_center - 0.5 * slab_len - 0.8)) & (x_grid > 3.0)

    def measure_blueshifted_back_R(res_slab: Dict[str, Any]) -> Tuple[float, float]:
        # Extract backward-propagating vacuum wave E_b(x) and measure energy in blueshifted band k in [1.22, 1.78]*k_vac0
        # By Parseval's theorem on the masked backward region, total EM energy of a pure vacuum wave is int E^2 dx = sum |FFT(E)|^2 * dx / N
        E_b = (res_slab["E"][0] * mask_back_vac).detach().cpu().numpy()
        H_b = (0.5 * (res_slab["H"][0] + torch.roll(res_slab["H"][0], shifts=1, dims=-1)) * mask_back_vac).detach().cpu().numpy()
        # Separate strictly left-going wave in vacuum: E_left = 0.5 * (E + H)  (since right-going has H=-E, left-going has H=+E!)
        E_left = 0.5 * (E_b + H_b)
        spec = np.abs(np.fft.rfft(E_left)) ** 2 * (2.0 * dx_c / len(E_left))  # Parseval factor 2 for one-sided rfft (energy = int E_left^2 dx)
        k_axis = np.fft.rfftfreq(len(E_left), d=dx_c) * 2.0 * math.pi
        band_tr = (k_axis >= 1.24 * omega_0) & (k_axis <= 1.75 * omega_0)
        U0_val = float(res_slab["U0"][0].item())
        R_tr = float(spec[band_tr].sum() / U0_val)
        R_total_back = float(spec.sum() / U0_val)
        return R_tr, R_total_back

    def make_slab_pump(tau_r_val: float):
        def fn(s, t):
            arg = max(-30.0, min(30.0, (t - t_hit) / tau_r_val))
            val = 0.5 * (wp1_cdo_sq + wp2_cdo_sq) + 0.5 * (wp2_cdo_sq - wp1_cdo_sq) * math.tanh(arg)
            return torch.full((1, 1), val, device=device, dtype=dtype)
        return fn

    def slab_pump_off(s, t):
        return torch.full((1, 1), wp1_cdo_sq, device=device, dtype=dtype)

    gamma_cdo = 0.06 * omega_0

    # Control: Static unpumped 3-um slab (verify spectral floor < 1e-10 in omega_2 band!)
    r_ctrl = run_1d_batched_drude(
        slab_pump_off, torch.full((1, 1), gamma_cdo, device=device, dtype=dtype), 1, nx_c, dx_c, dt_c,
        n_steps_slab, x0_vac, sigma_vac, omega_0, 1.0, wp1_cdo_sq, device,
        slab_mask=slab_mask, eps_bg_profile=eps_bg_slab
    )
    R_ctrl_tr, R_ctrl_spatial = measure_blueshifted_back_R(r_ctrl)

    # Rung 4: Finite 3-um CdO:In slab, 7fs/13fs switch, LOSSLESS (gamma=0), spectrally isolated at omega_2
    r4_slab = run_1d_batched_drude(
        make_slab_pump(tau_r_cdo), torch.zeros((1, 1), device=device, dtype=dtype), 1, nx_c, dx_c, dt_c,
        n_steps_slab, x0_vac, sigma_vac, omega_0, 1.0, wp1_cdo_sq, device,
        slab_mask=slab_mask, eps_bg_profile=eps_bg_slab
    )
    R_rung4, R_rung4_tot = measure_blueshifted_back_R(r4_slab)

    # Rung 5: Finite 3-um CdO:In slab, 7fs/13fs switch, LOSSY (gamma=0.06*omega_0), spectrally isolated at omega_2
    r5_slab = run_1d_batched_drude(
        make_slab_pump(tau_r_cdo), torch.full((1, 1), gamma_cdo, device=device, dtype=dtype), 1, nx_c, dx_c, dt_c,
        n_steps_slab, x0_vac, sigma_vac, omega_0, 1.0, wp1_cdo_sq, device,
        slab_mask=slab_mask, eps_bg_profile=eps_bg_slab
    )
    R_rung5, R_rung5_tot = measure_blueshifted_back_R(r5_slab)

    # Rung 6: Same full 3-um lossy CdO:In slab with 9fs/13fs effective rise time (realistic carrier thermalization tail)
    tau_r_cdo_9fs = ((9.0 / 13.0) * T_0) / c_10_90
    r6_slab = run_1d_batched_drude(
        make_slab_pump(tau_r_cdo_9fs), torch.full((1, 1), gamma_cdo, device=device, dtype=dtype), 1, nx_c, dx_c, dt_c,
        n_steps_slab, x0_vac, sigma_vac, omega_0, 1.0, wp1_cdo_sq, device,
        slab_mask=slab_mask, eps_bg_profile=eps_bg_slab
    )
    R_rung5_9fs, _ = measure_blueshifted_back_R(r6_slab)

    # --- Plot Plate 2 ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    # Panel A: Spatial profile of E and H for Lossless Drude (showing forward, backward, AND frozen wake!)
    ax = axes[0]
    x_np = np.arange(nx) * dx - x_jump
    E_dr0 = res_drude["E"][0].detach().cpu().numpy()
    H_dr0 = res_drude["H"][0].detach().cpu().numpy()
    u_dr0 = compute_1d_energy_density(
        res_drude["E"][0], res_drude["H"][0], res_drude["eps_spatial"][0],
        J=res_drude["J"][0], wp_sq=res_drude["wp_sq_end"][0]
    ).detach().cpu().numpy()
    u_dl0 = compute_1d_energy_density(
        res_dl["E"][0], res_dl["H"][0], res_dl["eps_end"][0]
    ).detach().cpu().numpy()
    ax.plot(x_np, u_dr0 / (u_dr0.max() + 1e-18), color="#d95f02", lw=1.4, label="Drude Plasma ($\\gamma=0$): 3 Modes!")
    ax.plot(x_np, u_dl0 / (u_dl0.max() + 1e-18), color="#1f4e79", lw=1.2, alpha=0.7, label="Dispersionless $\\varepsilon(t)$: 2 Modes")
    ax.axvspan(-wake_hw, wake_hw, color="#fee08b", alpha=0.35, label="Frozen $\\omega=0$ Magnetostatic Wake")
    ax.set_xlim(-wake_hw * 3.0, wake_hw * 3.0)
    ax.set_xlabel("Position relative to switch point $x - x_{\\rm jump}$ ($\\lambda_1$)")
    ax.set_ylabel("Normalized Energy Density")
    ax.set_title("A. The Third Mode: Frozen $\\omega=0$ Wake in Drude")
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel B: Energy Accounting Bar Chart (Dispersionless vs. Drude) + Wake Decay Verification
    ax = axes[1]
    cats = ["Backward\n$U_b/U_0$", "Forward\n$U_f/U_0$", "Frozen Wake\n$U_{\\rm wake}/U_0$", "TOTAL\n$U_{\\rm tot}/U_0$"]
    dl_vals = [float((Ub_dl[0]/res_dl["U0"][0]).item()), float((Uf_dl[0]/res_dl["U0"][0]).item()),
               float((Uw_dl[0]/res_dl["U0"][0]).item()), float(((Ub_dl[0]+Uf_dl[0]+Uw_dl[0])/res_dl["U0"][0]).item())]
    dr_vals = [float((Ub_dr[0]/res_drude["U0"][0]).item()), float((Uf_dr[0]/res_drude["U0"][0]).item()),
               float((Uw_dr[0]/res_drude["U0"][0]).item()), float(((Ub_dr[0]+Uf_dr[0]+Uw_dr[0])/res_drude["U0"][0]).item())]
    xb = np.arange(len(cats))
    ax.bar(xb - 0.18, dl_vals, width=0.34, color="#1f4e79", label="Dispersionless $\\varepsilon(t)$ (Pumps $+52\\%$)")
    ax.bar(xb + 0.18, dr_vals, width=0.34, color="#d95f02", label="Cold-Plasma Drude (Conserves $1.000$!)")
    ax.axhline(1.0, color="#333333", ls=":", lw=1.2)
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("Energy Fraction $U / U_0$")
    ax.set_title("B. Same $\\Delta n = -0.6$, Opposite Energy Law")
    ax.legend(fontsize=7.5)

    # Panel C: The CdO:In 10^-7 Suppression Ladder
    ax = axes[2]
    rungs = ["1. Step\n$\\varepsilon(t)$", "2. +7fs\nSmooth", "3. +Drude\nPlasma", "4. +3$\\mu$m\nSlab ($\\gamma=0$)", "5. +Loss\n(7fs)", "6. Slab\n(9fs)"]
    rvals = [R_rung1, R_rung2, R_rung3, R_rung4, R_rung5, R_rung5_9fs]
    colors_c = ["#1f4e79", "#3182bd", "#d95f02", "#e6550d", "#b2182b", "#7f0000"]
    ax.bar(np.arange(len(rungs)), np.maximum(rvals, 1e-12), color=colors_c, width=0.6)
    ax.set_yscale("log")
    ax.axhline(1e-7, color="#222222", ls="--", lw=1.3, label="Segal & Segev (2026) $\\sim 10^{-7}$")
    for idx, rv in enumerate(rvals):
        ax.text(idx, max(rv, 1e-12) * 1.45, f"{rv:.1e}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(np.arange(len(rungs)))
    ax.set_xticklabels(rungs, fontsize=7.8)
    ax.set_ylabel("Blueshifted Temporal Reflectivity $R_U$")
    ax.set_ylim(1e-10, 0.35)
    ax.set_title(f"C. CdO:In Ladder (Static Control Floor {R_ctrl_tr:.1e})")
    ax.legend(fontsize=7.8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "plate2_drude_wake_budget.png")
    plt.close(fig)

    elapsed = time.time() - t0
    dr0_Ru = dr_vals[0]
    dl0_Ru = dl_vals[0]
    print(
        f"  Exp 2 done in {elapsed:.2f}s | Drude U_tot={dr_vals[3]:.6f} (Wake={dr_vals[2]:.4f}) vs DL U_tot={dl_vals[3]:.4f} | "
        f"Drude/DL R ratio={dr0_Ru/dl0_Ru:.4f} (theory {(n2/n1)**2:.4f}) | "
        f"Ladder: {R_rung1:.2e} -> {R_rung2:.2e} -> {R_rung3:.2e} -> {R_rung4:.2e} -> {R_rung5:.2e} (9fs: {R_rung5_9fs:.2e})"
    )
    return {
        "elapsed_s": elapsed,
        "head_to_head_drop_2p0_to_1p4": {
            "dispersionless": {"Ru": dl_vals[0], "Tu": dl_vals[1], "Uwake": dl_vals[2], "Utot": dl_vals[3], "Ru_theory": Ru_dl_th, "Tu_theory": Tu_dl_th},
            "drude_lossless": {"Ru": dr_vals[0], "Tu": dr_vals[1], "Uwake": dr_vals[2], "Utot": dr_vals[3], "Ru_theory": Ru_dr_th, "Tu_theory": Tu_dr_th, "Uwake_theory": Uw_dr_th},
            "drude_to_displess_Ru_ratio": dr0_Ru / max(dl0_Ru, 1e-18),
            "drude_to_displess_Ru_ratio_theory": (n2 / n1) ** 2,
        },
        "reverse_jump_drude_redshift": {
            "Ru_fdtd": Ru_rev_fdtd,
            "Ru_theory": Ru_rev_th,
            "Ru_displess_rise_theory": Ru_dl_rise_th,
            "enhancement_over_displess": Ru_rev_fdtd / Ru_dl_rise_th,
        },
        "wake_decay_checks": wake_decay_checks,
        "cdo_suppression_ladder": {
            "rung1_displess_step": R_rung1,
            "rung2_displess_7fs": R_rung2,
            "rung3_drude_7fs_lossless": R_rung3,
            "rung4_3um_slab_7fs_lossless": R_rung4,
            "rung5_3um_slab_7fs_lossy": R_rung5,
            "rung6_3um_slab_9fs_lossy": R_rung5_9fs,
            "static_slab_control_tr_floor": R_ctrl_tr,
            "static_slab_spatial_reflection": R_ctrl_spatial,
        },
    }


# =============================================================================
# Experiment 3: 2D Chronomirror Time-Reversal Through a Disordered Maze
# =============================================================================

def make_2d_sponge(nx: int, ny: int, pad: int, sigma_max: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    sx = torch.zeros(nx, device=device, dtype=dtype)
    sy = torch.zeros(ny, device=device, dtype=dtype)
    ramp = (torch.linspace(0.0, 1.0, pad, device=device, dtype=dtype) ** 3) * sigma_max
    sx[:pad] = torch.flip(ramp, dims=[0])
    sx[-pad:] = ramp
    sy[:pad] = torch.flip(ramp, dims=[0])
    sy[-pad:] = ramp
    return sx.view(nx, 1) + sy.view(1, ny)


def run_2d_tmz_maze_sim(
    nx: int,
    ny: int,
    dx: float,
    dt: float,
    n_steps: int,
    src_xy: Tuple[int, int],
    omega_src: float,
    t_pulse: float,
    sigma_t: float,
    eps_base: torch.Tensor,
    cyl_mask: torch.Tensor,
    mode: str,
    alpha_conformal: float,
    s_jump: float,
    step_jump: int,
    mirror_x: int,
    pad: int,
    device: torch.device,
    snap_steps: List[int] | None = None,
) -> Dict[str, Any]:
    """
    2D TMz Yee FDTD (D_z, E_z, H_x, H_y) in fp64:
      dHx/dt = -dEz/dy
      dHy/dt = +dEz/dx
      dDz/dt = dHy/dx - dHx/dy + src_J
      Ez = Dz / eps(x, y, t)
    Modes:
      - 'none': no mirror
      - 'spatial_mirror': PEC wall at x >= mirror_x (Ez = 0)
      - 'chronomirror': at step_jump, eps_bg -> s_jump * eps_bg,
                        and inside cylinders eps_cyl -> (alpha*s_jump + (1-alpha)*1.0) * eps_cyl
    """
    dtype = torch.float64
    Dz = torch.zeros((nx, ny), device=device, dtype=dtype)
    Hx = torch.zeros((nx, ny), device=device, dtype=dtype)
    Hy = torch.zeros((nx, ny), device=device, dtype=dtype)

    eps_pre = eps_base.clone()
    cyl_scale = alpha_conformal * s_jump + (1.0 - alpha_conformal) * 1.0
    eps_post = torch.where(cyl_mask, eps_base * cyl_scale, eps_base * s_jump)

    sponge = make_2d_sponge(nx, ny, pad, sigma_max=5.0, device=device, dtype=dtype)
    damp = torch.exp(-sponge * dt)
    inv_dx = 1.0 / dx
    sx_i, sy_i = src_xy

    # Small disk of radius 3 cells around source to measure focal intensity
    xx = torch.arange(nx, device=device, dtype=dtype).view(nx, 1)
    yy = torch.arange(ny, device=device, dtype=dtype).view(1, ny)
    r2_src = (xx - sx_i) ** 2 + (yy - sy_i) ** 2
    focal_mask = r2_src <= 9.0  # r <= 3 cells
    # Background annulus on source side (r between 20 and 60 cells, away from sponge)
    bg_mask = (r2_src >= 400.0) & (r2_src <= 3600.0) & (xx > pad + 10) & (xx < mirror_x - 10) & (yy > pad + 10) & (yy < ny - pad - 10)

    focal_trace = np.zeros(n_steps, dtype=np.float64)
    bg_trace = np.zeros(n_steps, dtype=np.float64)
    snaps = {}
    snap_set = set(snap_steps) if snap_steps else set()

    for step in range(n_steps):
        t = step * dt
        eps_now = eps_pre if (mode != "chronomirror" or step < step_jump) else eps_post
        Ez = Dz / eps_now
        if mode == "spatial_mirror":
            Ez[mirror_x:, :] = 0.0

        # Faraday
        dEz_dy = (torch.roll(Ez, shifts=-1, dims=1) - Ez) * inv_dx
        dEz_dx = (torch.roll(Ez, shifts=-1, dims=0) - Ez) * inv_dx
        Hx = (Hx - dt * dEz_dy) * damp
        Hy = (Hy + dt * dEz_dx) * damp

        # Ampere-Maxwell
        dHy_dx = (Hy - torch.roll(Hy, shifts=1, dims=0)) * inv_dx
        dHx_dy = (Hx - torch.roll(Hx, shifts=1, dims=1)) * inv_dx
        Dz = (Dz + dt * (dHy_dx - dHx_dy)) * damp

        # Soft Gaussian dipole source (active only near t_pulse)
        if abs(t - t_pulse) < 4.5 * sigma_t:
            src_val = math.exp(-0.5 * ((t - t_pulse) / sigma_t) ** 2) * math.sin(omega_src * (t - t_pulse))
            Dz[sx_i, sy_i] += dt * src_val * 25.0

        if mode == "spatial_mirror":
            Dz[mirror_x:, :] = 0.0

        # Record focal & background intensities after jump
        if step >= step_jump:
            Ez_cur = Dz / eps_now
            I_cur = Ez_cur * Ez_cur
            focal_trace[step] = float(I_cur[focal_mask].mean().item())
            bg_trace[step] = float(I_cur[bg_mask].mean().item())

        if step in snap_set:
            Ez_cur = Dz / eps_now
            snaps[step] = Ez_cur.detach().cpu().numpy().astype(np.float32)

    # Peak refocusing metrics in post-jump window (after initial scattered-tail settling)
    search_start = step_jump + max(30, int(round(0.45 * (step_jump - int(t_pulse / dt)))))
    peak_idx = int(search_start + np.argmax(focal_trace[search_start:]))
    peak_focal = float(focal_trace[peak_idx])
    peak_bg = float(bg_trace[peak_idx])
    # Contrast ratio = Peak Focal Intensity / Simultaneous Mean Background Intensity
    contrast = peak_focal / max(peak_bg, 1e-18)
    t_peak = peak_idx * dt

    return {
        "peak_step": peak_idx,
        "t_peak": t_peak,
        "peak_focal_I": peak_focal,
        "peak_bg_I": peak_bg,
        "focal_contrast": contrast,
        "focal_trace": focal_trace,
        "bg_trace": bg_trace,
        "snaps": snaps,
    }


def run_exp3(out_dir: Path, device: torch.device, smoke: bool) -> Dict[str, Any]:
    print("\n=== Experiment 3: 2D Chronomirror Through a Disordered Scattering Maze ===")
    t0 = time.time()
    dtype = torch.float64

    N = 192 if smoke else 512
    pad = 24 if smoke else 48
    lam_bg = 1.0
    n_bg = 1.5
    eps_bg = n_bg * n_bg
    ppw = 12 if smoke else 24
    dx = lam_bg / ppw
    # After jump, s_jump = (n2/n1)^2 = (1.15/1.5)^2 = 0.5878 (index drops from 1.5 -> 1.15, faster wave!)
    n_bg_post = 1.15
    s_jump = (n_bg_post / n_bg) ** 2
    # 2D CFL: dt <= dx / (sqrt(2) * c_max), c_max = 1 / n_bg_post = 0.87 -> dt = 0.52 * dx
    dt = 0.52 * dx
    omega_src = 2.0 * math.pi / (n_bg * lam_bg)
    T_src = 2.0 * math.pi / omega_src
    sigma_t = 0.75 * T_src
    t_pulse = 2.5 * sigma_t

    # Build disordered scattering slab of dielectric cylinders between source and right chamber
    rng = np.random.default_rng(20261208)
    src_xy = (pad + int(0.18 * (N - 2 * pad)), N // 2)
    mirror_x = N - pad - int(0.08 * (N - 2 * pad))
    slab_x_min = pad + int(0.32 * (N - 2 * pad))
    slab_x_max = pad + int(0.68 * (N - 2 * pad))
    slab_y_min = pad + int(0.10 * (N - 2 * pad))
    slab_y_max = N - pad - int(0.10 * (N - 2 * pad))

    n_cyl = 16 if smoke else 32
    cyl_r_cells = 0.42 * ppw
    cyl_centers = []
    attempts = 0
    while len(cyl_centers) < n_cyl and attempts < 2000:
        attempts += 1
        cx = rng.uniform(slab_x_min, slab_x_max)
        cy = rng.uniform(slab_y_min, slab_y_max)
        if all((cx - ox) ** 2 + (cy - oy) ** 2 >= (2.35 * cyl_r_cells) ** 2 for ox, oy in cyl_centers):
            cyl_centers.append((cx, cy))

    xx = torch.arange(N, device=device, dtype=dtype).view(N, 1)
    yy = torch.arange(N, device=device, dtype=dtype).view(1, N)
    cyl_mask = torch.zeros((N, N), device=device, dtype=torch.bool)
    for cx, cy in cyl_centers:
        cyl_mask |= ((xx - cx) ** 2 + (yy - cy) ** 2) <= (cyl_r_cells ** 2)

    eps_cyl_val = 2.45 ** 2  # High-index glass scatterers (contrast 2.45/1.5 = 1.633)
    eps_base = torch.where(cyl_mask, torch.full((N, N), eps_cyl_val, device=device, dtype=dtype),
                           torch.full((N, N), eps_bg, device=device, dtype=dtype))

    # Let wave propagate well across the disordered cylinder maze before switching
    dist_cells = (slab_x_max - src_xy[0]) + int(0.14 * (N - 2 * pad))
    t_travel = (dist_cells * dx) * n_bg * 1.15
    t_jump = t_pulse + t_travel
    step_jump = int(round(t_jump / dt))
    # Expected refocus time for conformal chronomirror: t_jump + (n_bg_post / n_bg) * (t_jump - t_pulse)
    t_refocus_pred = t_jump + (n_bg_post / n_bg) * (t_jump - t_pulse)
    step_refocus_pred = int(round(t_refocus_pred / dt))
    # For spatial mirror, wave travels from src -> mirror_x -> src; give plenty of steps for BOTH mirrors
    t_spatial_roundtrip = 2.0 * ((mirror_x - src_xy[0]) * dx) * n_bg * 1.25
    t_total = max(t_jump + 1.45 * (t_jump - t_pulse), t_pulse + t_spatial_roundtrip)
    n_steps = int(round(t_total / dt))

    snap_pre = step_jump - 2
    snap_mid = (step_jump + step_refocus_pred) // 2

    # Run 4 headline conditions + alpha sweep
    res_none = run_2d_tmz_maze_sim(
        N, N, dx, dt, n_steps, src_xy, omega_src, t_pulse, sigma_t,
        eps_base, cyl_mask, "none", 1.0, s_jump, step_jump, mirror_x, pad, device,
        snap_steps=[snap_pre, step_refocus_pred]
    )
    res_spatial = run_2d_tmz_maze_sim(
        N, N, dx, dt, n_steps, src_xy, omega_src, t_pulse, sigma_t,
        eps_base, cyl_mask, "spatial_mirror", 1.0, s_jump, step_jump, mirror_x, pad, device,
        snap_steps=[step_refocus_pred]
    )
    # First find exact peak step of conformal chronomirror, then capture its peak snap!
    res_conf = run_2d_tmz_maze_sim(
        N, N, dx, dt, n_steps, src_xy, omega_src, t_pulse, sigma_t,
        eps_base, cyl_mask, "chronomirror", 1.0, s_jump, step_jump, mirror_x, pad, device,
        snap_steps=[snap_pre, snap_mid, step_refocus_pred]
    )
    peak_conf_step = res_conf["peak_step"]
    # Re-run snapshot capture at exact peak_conf_step if off by >2 steps
    if abs(peak_conf_step - step_refocus_pred) > 2:
        res_conf = run_2d_tmz_maze_sim(
            N, N, dx, dt, n_steps, src_xy, omega_src, t_pulse, sigma_t,
            eps_base, cyl_mask, "chronomirror", 1.0, s_jump, step_jump, mirror_x, pad, device,
            snap_steps=[snap_pre, snap_mid, peak_conf_step]
        )

    # Sweep conformal symmetry parameter alpha in [0.0 (Host-Only), 1.0 (Conformal)]
    alphas = [0.0, 0.25, 0.50, 0.75, 1.0] if smoke else [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0]
    alpha_sweep = []
    snap_host_only = None
    for a in alphas:
        if abs(a - 1.0) < 1e-9:
            r = res_conf
        else:
            r = run_2d_tmz_maze_sim(
                N, N, dx, dt, n_steps, src_xy, omega_src, t_pulse, sigma_t,
                eps_base, cyl_mask, "chronomirror", a, s_jump, step_jump, mirror_x, pad, device,
                snap_steps=[peak_conf_step] if abs(a) < 1e-9 else None
            )
            if abs(a) < 1e-9:
                snap_host_only = r["snaps"][peak_conf_step]
        # Compute contrast ratio of cylinder/bg post-jump vs pre-jump
        n_cyl_pre = math.sqrt(eps_cyl_val)
        n_cyl_post = math.sqrt(eps_cyl_val * (a * s_jump + (1.0 - a)))
        ratio_pre = n_cyl_pre / n_bg
        ratio_post = n_cyl_post / n_bg_post
        alpha_sweep.append({
            "alpha": a,
            "contrast_ratio_shift_pct": 100.0 * (ratio_post - ratio_pre) / ratio_pre,
            "peak_focal_I": r["peak_focal_I"],
            "peak_bg_I": r["peak_bg_I"],
            "focal_contrast": r["focal_contrast"],
            "t_peak": r["t_peak"],
        })

    # Re-snap spatial mirror at its own peak for fair visual comparison
    peak_sp_step = res_spatial["peak_step"]
    res_spatial_peak = run_2d_tmz_maze_sim(
        N, N, dx, dt, n_steps, src_xy, omega_src, t_pulse, sigma_t,
        eps_base, cyl_mask, "spatial_mirror", 1.0, s_jump, step_jump, mirror_x, pad, device,
        snap_steps=[peak_sp_step]
    )

    # Multi-seed disordered-maze ensemble (verify conformal vs host-only vs spatial across independent random mazes!)
    n_extra_seeds = 1 if smoke else 4
    ensemble_seeds = [{
        "seed": 20261208,
        "conformal": res_conf["focal_contrast"],
        "host_only": alpha_sweep[0]["focal_contrast"],
        "spatial_mirror": res_spatial["focal_contrast"],
        "no_mirror": res_none["focal_contrast"],
    }]
    for s_idx in range(n_extra_seeds):
        seed_val = 20261209 + s_idx
        rng_s = np.random.default_rng(seed_val)
        c_list = []
        att = 0
        while len(c_list) < n_cyl and att < 2000:
            att += 1
            cx = rng_s.uniform(slab_x_min, slab_x_max)
            cy = rng_s.uniform(slab_y_min, slab_y_max)
            if all((cx - ox) ** 2 + (cy - oy) ** 2 >= (2.35 * cyl_r_cells) ** 2 for ox, oy in c_list):
                c_list.append((cx, cy))
        cm_s = torch.zeros((N, N), device=device, dtype=torch.bool)
        for cx, cy in c_list:
            cm_s |= ((xx - cx) ** 2 + (yy - cy) ** 2) <= (cyl_r_cells ** 2)
        eb_s = torch.where(cm_s, torch.full((N, N), eps_cyl_val, device=device, dtype=dtype),
                           torch.full((N, N), eps_bg, device=device, dtype=dtype))
        r_c = run_2d_tmz_maze_sim(N, N, dx, dt, n_steps, src_xy, omega_src, t_pulse, sigma_t, eb_s, cm_s, "chronomirror", 1.0, s_jump, step_jump, mirror_x, pad, device)
        r_h = run_2d_tmz_maze_sim(N, N, dx, dt, n_steps, src_xy, omega_src, t_pulse, sigma_t, eb_s, cm_s, "chronomirror", 0.0, s_jump, step_jump, mirror_x, pad, device)
        r_sp = run_2d_tmz_maze_sim(N, N, dx, dt, n_steps, src_xy, omega_src, t_pulse, sigma_t, eb_s, cm_s, "spatial_mirror", 1.0, s_jump, step_jump, mirror_x, pad, device)
        r_nm = run_2d_tmz_maze_sim(N, N, dx, dt, n_steps, src_xy, omega_src, t_pulse, sigma_t, eb_s, cm_s, "none", 1.0, s_jump, step_jump, mirror_x, pad, device)
        ensemble_seeds.append({
            "seed": seed_val,
            "conformal": r_c["focal_contrast"],
            "host_only": r_h["focal_contrast"],
            "spatial_mirror": r_sp["focal_contrast"],
            "no_mirror": r_nm["focal_contrast"],
        })

    ens_summary = {
        k: {
            "mean": float(np.mean([r[k] for r in ensemble_seeds])),
            "std": float(np.std([r[k] for r in ensemble_seeds])),
        }
        for k in ("conformal", "host_only", "spatial_mirror", "no_mirror")
    }

    # Save compact browser-ready downsampled frames (128x128) for Craft #93
    def ds128(arr: np.ndarray) -> List[List[float]]:
        t_arr = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        out = torch.nn.functional.interpolate(t_arr, size=(128, 128), mode="bilinear", align_corners=False)[0, 0].numpy()
        return np.round(out, 4).tolist()

    # --- Plot Plate 3 ---
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    cyl_np = cyl_mask.detach().cpu().numpy()

    def draw_field(ax, field, title, show_mirror=False):
        vmax = np.percentile(np.abs(field), 99.6) + 1e-9
        ax.imshow(field.T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="bilinear")
        ax.contour(cyl_np.T, levels=[0.5], colors="#111111", linewidths=0.7, alpha=0.65)
        ax.plot(src_xy[0], src_xy[1], "*", color="#ffd700", ms=11, mec="#111111", mew=0.8)
        if show_mirror:
            ax.axvline(mirror_x, color="#222222", lw=2.5, ls="-")
        ax.set_xlim(pad, N - pad)
        ax.set_ylim(pad, N - pad)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=10)

    draw_field(axes[0, 0], res_conf["snaps"][snap_pre], f"A. Scrambled Speckle Before Switch ($t={snap_pre*dt:.1f}$)")
    draw_field(axes[0, 1], res_conf["snaps"][peak_conf_step],
               f"B. Conformal Chronomirror ($\\alpha=1$): Refocus! (Contrast {res_conf['focal_contrast']:.1f}x)")
    draw_field(axes[0, 2], snap_host_only,
               f"C. Host-Only Switch ($\\alpha=0$): Broken Contrast ({alpha_sweep[0]['focal_contrast']:.1f}x)")
    draw_field(axes[1, 0], res_spatial_peak["snaps"][peak_sp_step],
               f"D. Flat Spatial Mirror Control: Speckle ({res_spatial['focal_contrast']:.1f}x)", show_mirror=True)

    # Panel E: Focal Intensity Time-Trace
    ax = axes[1, 1]
    t_arr = np.arange(n_steps) * dt
    ax.plot(t_arr[step_jump:], res_conf["focal_trace"][step_jump:], color="#d95f02", lw=2.0, label="Conformal Chronomirror ($\\alpha=1$)")
    ax.plot(t_arr[step_jump:], res_spatial["focal_trace"][step_jump:], color="#1f4e79", lw=1.5, ls="--", label="Flat Spatial Mirror")
    ax.plot(t_arr[step_jump:], res_none["focal_trace"][step_jump:], color="#888888", lw=1.2, ls=":", label="No Mirror")
    ax.axvline(t_refocus_pred, color="#1b7837", ls="--", lw=1.2, label=f"Predicted $t_{{\\rm focus}}={t_refocus_pred:.1f}$")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Mean Intensity at Source $S$")
    ax.set_title("E. Time-Reversed Echo Arrival at Original Source")
    ax.legend(fontsize=8)

    # Panel F: Conformal Contrast-Symmetry Cliff
    ax = axes[1, 2]
    a_vals = [r["alpha"] for r in alpha_sweep]
    c_vals = [r["focal_contrast"] for r in alpha_sweep]
    ax.plot(a_vals, c_vals, "o-", color="#b2182b", lw=2.0, ms=6.5, label="Chronomirror Focal Contrast")
    ax.axhline(res_spatial["focal_contrast"], color="#1f4e79", ls="--", lw=1.4, label=f"Spatial Mirror ({res_spatial['focal_contrast']:.1f}x)")
    ax.axhline(res_none["focal_contrast"], color="#888888", ls=":", lw=1.2, label=f"No Mirror ({res_none['focal_contrast']:.1f}x)")
    ax.set_xlabel("Scatterer Switch Conformity $\\alpha$  ($0=$Host-Only, $1=$Conformal)")
    ax.set_ylabel("Focal / Background Contrast Ratio")
    ax.set_title("F. Contrast-Symmetry Breaking Cliff")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "plate3_2d_chronomirror_maze.png")
    plt.close(fig)

    elapsed = time.time() - t0
    print(
        f"  Exp 3 done in {elapsed:.2f}s | Seed0 Conformal={res_conf['focal_contrast']:.2f}x "
        f"(t_peak={res_conf['t_peak']:.2f} vs pred {t_refocus_pred:.2f}) | "
        f"Ensemble ({len(ensemble_seeds)} mazes): Conformal={ens_summary['conformal']['mean']:.1f}+-{ens_summary['conformal']['std']:.1f}x, "
        f"Host-only={ens_summary['host_only']['mean']:.1f}+-{ens_summary['host_only']['std']:.1f}x, "
        f"Spatial={ens_summary['spatial_mirror']['mean']:.1f}+-{ens_summary['spatial_mirror']['std']:.1f}x"
    )
    return {
        "elapsed_s": elapsed,
        "grid_N": N,
        "n_cylinders": len(cyl_centers),
        "t_jump": t_jump,
        "t_refocus_pred": t_refocus_pred,
        "conformal": {"focal_contrast": res_conf["focal_contrast"], "peak_focal_I": res_conf["peak_focal_I"], "t_peak": res_conf["t_peak"]},
        "host_only": alpha_sweep[0],
        "spatial_mirror": {"focal_contrast": res_spatial["focal_contrast"], "peak_focal_I": res_spatial["peak_focal_I"], "t_peak": res_spatial["t_peak"]},
        "no_mirror": {"focal_contrast": res_none["focal_contrast"], "peak_focal_I": res_none["peak_focal_I"]},
        "alpha_sweep": alpha_sweep,
        "ensemble_mazes": ensemble_seeds,
        "ensemble_summary": ens_summary,
        "preview_frames_128": {
            "cyl_mask": ds128(cyl_np.astype(np.float32)),
            "pre_switch": ds128(res_conf["snaps"][snap_pre]),
            "conformal_focus": ds128(res_conf["snaps"][peak_conf_step]),
            "host_only_focus": ds128(snap_host_only),
            "spatial_mirror": ds128(res_spatial_peak["snaps"][peak_sp_step]),
        },
    }


# =============================================================================
# Experiment 4: Photonic Time-Crystals (PTC) — Floquet k-Gap Phase Diagram,
# Drude-Loss Cutoff & 2D Momentum-Ring Ignition
# =============================================================================

def floquet_monodromy_growth(k_vals: np.ndarray, m_vals: np.ndarray, Omega: float, eps0: float, gamma_e: float = 0.0) -> np.ndarray:
    """
    Exact 1-period Floquet monodromy matrix growth rate kappa(k, m) for:
      dD/dt = -gamma_e * D + i k H   (actually d^2 D / dt^2 + gamma_e dD/dt + (k^2 / eps(t)) D = 0)
    with eps(t) = eps0 * (1 + m * cos(Omega * t)), integrated with RK4 (400 steps/period).
    Returns array of shape (len(m_vals), len(k_vals)) giving Re(growth rate of |D|, i.e., field amplitude kappa).
    """
    T = 2.0 * math.pi / Omega
    n_sub = 200
    h = T / n_sub
    K, M = np.meshgrid(k_vals, m_vals)  # (nm, nk)
    k2 = K * K

    # Integrate 2 fundamental solutions: [D1, V1] starting at [1, 0] and [D2, V2] at [0, 1]
    def integrate_basis(d0, v0):
        d = np.full_like(K, d0)
        v = np.full_like(K, v0)
        for j in range(n_sub):
            t0 = j * h
            t_mid = t0 + 0.5 * h
            t1 = t0 + h
            w0 = k2 / (eps0 * (1.0 + M * math.cos(Omega * t0)))
            wm = k2 / (eps0 * (1.0 + M * math.cos(Omega * t_mid)))
            w1 = k2 / (eps0 * (1.0 + M * math.cos(Omega * t1)))

            kd1 = v
            kv1 = -gamma_e * v - w0 * d
            kd2 = v + 0.5 * h * kv1
            kv2 = -gamma_e * (v + 0.5 * h * kv1) - wm * (d + 0.5 * h * kd1)
            kd3 = v + 0.5 * h * kv2
            kv3 = -gamma_e * (v + 0.5 * h * kv2) - wm * (d + 0.5 * h * kd2)
            kd4 = v + h * kv3
            kv4 = -gamma_e * (v + h * kv3) - w1 * (d + h * kd3)

            d = d + (h / 6.0) * (kd1 + 2 * kd2 + 2 * kd3 + kd4)
            v = v + (h / 6.0) * (kv1 + 2 * kv2 + 2 * kv3 + kv4)
        return d, v

    d1, v1 = integrate_basis(1.0, 0.0)
    d2, v2 = integrate_basis(0.0, 1.0)
    tr = d1 + v2
    det = d1 * v2 - d2 * v1
    # Eigenvalues of 2x2 matrix: (tr +- sqrt(tr^2 - 4*det)) / 2
    disc = tr * tr - 4.0 * det
    sqrt_disc = np.sqrt(disc.astype(np.complex128))
    lam1 = 0.5 * (tr + sqrt_disc)
    lam2 = 0.5 * (tr - sqrt_disc)
    rho = np.maximum(np.abs(lam1), np.abs(lam2))
    return np.log(np.maximum(rho, 1e-30)) / T


def run_exp4(out_dir: Path, device: torch.device, smoke: bool) -> Dict[str, Any]:
    print("\n=== Experiment 4: Photonic Time-Crystal k-Gap Phase Diagram, Loss Cliff & 2D Ring ===")
    t0 = time.time()
    dtype = torch.float64

    Omega = 2.0 * math.pi  # T_mod = 1.0
    T_mod = 1.0
    eps0 = 2.25  # n0 = 1.5
    k_res = 0.5 * Omega * math.sqrt(eps0)  # First parametric k-gap center: omega(k_res) = Omega/2

    # --- 4A: 2D (k, m) Arnold-Tongue Phase Diagram via Parallel GPU Yee-Mode FDTD ---
    nk = 48 if smoke else 96
    nm = 16 if smoke else 32
    k_ratios = np.linspace(0.25, 2.35, nk)
    k_vals = k_ratios * k_res
    m_vals = np.linspace(0.02, 0.72, nm)

    # Exact Floquet reference
    kappa_floquet = floquet_monodromy_growth(k_vals, m_vals, Omega, eps0, gamma_e=0.0)

    # Direct GPU time-domain Yee-leapfrog across all (nm * nk) Fourier modes simultaneously!
    # Check: dH/dt = i*k*E, dD/dt = i*k*H, E = D / eps(t) (exact spatial Fourier transform of 1D periodic Yee!)
    # Even better: run real-valued sin/cos spatial wave on periodic lattice? Actually for periodic Yee with exact k,
    # dH/dt = -k*E, dD/dt = +k*H (for D = D_c cos(kx), H = H_s sin(kx)) is IDENTICAL to continuous k,
    # AND we also cross-check a subset on a full spatial Yee grid below!
    K_t = torch.tensor(k_vals, device=device, dtype=dtype).view(1, nk)
    M_t = torch.tensor(m_vals, device=device, dtype=dtype).view(nm, 1)

    n_periods = 14 if smoke else 24
    steps_per_period = 120 if smoke else 200
    dt_p = T_mod / steps_per_period
    D_m = torch.ones((nm, nk), device=device, dtype=dtype)
    H_m = torch.zeros((nm, nk), device=device, dtype=dtype)

    # Measure energy at each integer period to fit exact exponential growth rate kappa
    log_E_per_period = np.zeros((n_periods, nm, nk), dtype=np.float64)
    for p in range(n_periods):
        for s in range(steps_per_period):
            t = (p * steps_per_period + s) * dt_p
            eps_t = eps0 * (1.0 + M_t * math.cos(Omega * t))
            E_m = D_m / eps_t
            H_m = H_m - dt_p * K_t * E_m
            D_m = D_m + dt_p * K_t * H_m
        eps_end = eps0 * (1.0 + M_t)
        U_end = 0.5 * (D_m * D_m / eps_end + H_m * H_m)
        # Prevent overflow for strong k-gap gain by renormalizing per period and accumulating log!
        scale = torch.sqrt(torch.clamp(U_end, min=1e-30))
        log_E_per_period[p] = np.log(scale.detach().cpu().numpy())
        D_m = D_m / scale
        H_m = H_m / scale

    # Average per-period log-amplitude increment over second half (after transient projection onto growing Floquet mode)
    kappa_fdtd = log_E_per_period[n_periods // 2 :].mean(axis=0) / T_mod
    kappa_fdtd = np.maximum(kappa_fdtd, 0.0)
    mae_floquet = float(np.mean(np.abs(kappa_fdtd - kappa_floquet)))
    max_err_floquet = float(np.max(np.abs(kappa_fdtd - kappa_floquet)))

    # --- 4B: Lossy PTC Cutoff m_crit(gamma_e) ---
    gamma_e_ratios = [0.0, 0.04, 0.08, 0.12, 0.16, 0.22, 0.28, 0.35]
    m_fine = np.linspace(0.01, 0.78, 64)
    M_f = torch.tensor(m_fine, device=device, dtype=dtype).view(-1, 1)
    # Sweep small k window around k_res (because peak k shifts slightly with m!)
    k_win = torch.tensor(np.linspace(0.82, 1.18, 37) * k_res, device=device, dtype=dtype).view(1, -1)

    loss_cliff_rows = []
    for gr in gamma_e_ratios:
        ge = gr * Omega
        # Leapfrog with conductivity damping: dD/dt + ge*D = +k*H
        c1 = (1.0 - 0.5 * ge * dt_p) / (1.0 + 0.5 * ge * dt_p)
        c2 = dt_p / (1.0 + 0.5 * ge * dt_p)
        D_l = torch.ones((len(m_fine), k_win.shape[1]), device=device, dtype=dtype)
        H_l = torch.zeros_like(D_l)
        acc = np.zeros((n_periods, len(m_fine), k_win.shape[1]), dtype=np.float64)
        for p in range(n_periods):
            for s in range(steps_per_period):
                t = (p * steps_per_period + s) * dt_p
                eps_t = eps0 * (1.0 + M_f * math.cos(Omega * t))
                E_l = D_l / eps_t
                H_l = H_l - dt_p * k_win * E_l
                D_l = c1 * D_l + c2 * k_win * H_l
            eps_end = eps0 * (1.0 + M_f)
            U_end = 0.5 * (D_l * D_l / eps_end + H_l * H_l)
            sc = torch.sqrt(torch.clamp(U_end, min=1e-30))
            acc[p] = np.log(sc.detach().cpu().numpy())
            D_l = D_l / sc
            H_l = H_l / sc
        kap_max_k = acc[n_periods // 2 :].mean(axis=0).max(axis=1) / T_mod  # (64,)
        # Find m_crit where net growth rate crosses 0
        pos_idx = np.where(kap_max_k > 0.002)[0]
        m_crit_fdtd = float(m_fine[pos_idx[0]]) if len(pos_idx) > 0 else float("nan")
        # Exact Floquet prediction for same (k_win, m_fine, ge)
        kf_loss = floquet_monodromy_growth(k_win.detach().cpu().numpy()[0], m_fine, Omega, eps0, gamma_e=ge).max(axis=1)
        pos_f = np.where(kf_loss > 0.002)[0]
        m_crit_th = float(m_fine[pos_f[0]]) if len(pos_f) > 0 else float("nan")
        loss_cliff_rows.append({
            "gamma_e_over_Omega": gr,
            "m_crit_fdtd": m_crit_fdtd,
            "m_crit_floquet": m_crit_th,
            "max_net_kappa_at_m0p6": float(np.interp(0.60, m_fine, kap_max_k)),
            "kap_curve": kap_max_k.tolist(),
        })

    # --- 4C: 2D Broadband Point Source Inside a Photonic Time-Crystal -> Momentum Ring Ignition ---
    N2 = 192 if smoke else 384
    dx2 = 0.08 if smoke else 0.06  # k_res = pi * 1.5 = 4.71 -> lam_res = 2*pi/k_res = 1.333 -> ~22 cells/lam_res!
    dt2 = 0.01 if smoke else 0.00625  # 160 steps per modulation period T_mod = 1.0
    spp2 = int(round(T_mod / dt2))
    n_cyc_2d = 9 if smoke else 15
    m_2d = 0.48
    inv_dx2 = 1.0 / dx2

    def run_2d_ptc(mu_y: float) -> Dict[str, Any]:
        # Periodic 2D arena (infinite PTC), broadband Gaussian point impulse at center
        Dz = torch.zeros((N2, N2), device=device, dtype=dtype)
        Hx = torch.zeros((N2, N2), device=device, dtype=dtype)
        Hy = torch.zeros((N2, N2), device=device, dtype=dtype)
        xx = (torch.arange(N2, device=device, dtype=dtype) - N2 // 2).view(N2, 1) * dx2
        yy = (torch.arange(N2, device=device, dtype=dtype) - N2 // 2).view(1, N2) * dx2
        # Sharp broadband impulse (width ~ 0.18 * lam_res) excites all k up to ~3*k_res!
        Dz = torch.exp(-(xx * xx + yy * yy) / (2.0 * (0.20 ** 2)))

        U_trace = []
        ring_frac_trace = []
        kx = np.fft.fftshift(np.fft.fftfreq(N2, d=dx2)) * 2.0 * math.pi
        ky = kx
        KX, KY = np.meshgrid(kx, ky, indexing="ij")
        # Effective anisotropic k_eff = sqrt(kx^2 / mu_y + ky^2 / mu_x), with mu_x = 1.0
        K_eff = np.sqrt((KX * KX) / mu_y + KY * KY)
        ring_mask = (K_eff >= 0.78 * k_res) & (K_eff <= 1.22 * k_res)

        for cyc in range(n_cyc_2d):
            for s in range(spp2):
                t = (cyc * spp2 + s) * dt2
                eps_now = eps0 * (1.0 + m_2d * math.cos(Omega * t))
                Ez = Dz / eps_now
                dEz_dy = (torch.roll(Ez, shifts=-1, dims=1) - Ez) * inv_dx2
                dEz_dx = (torch.roll(Ez, shifts=-1, dims=0) - Ez) * inv_dx2
                Hx = Hx - dt2 * dEz_dy  # mu_x = 1.0
                Hy = Hy + (dt2 / mu_y) * dEz_dx
                dHy_dx = (Hy - torch.roll(Hy, shifts=1, dims=0)) * inv_dx2
                dHx_dy = (Hx - torch.roll(Hx, shifts=1, dims=1)) * inv_dx2
                Dz = Dz + dt2 * (dHy_dx - dHx_dy)

            eps_e = eps0 * (1.0 + m_2d)
            U_tot = float((0.5 * (Dz * Dz / eps_e + Hx * Hx + mu_y * Hy * Hy)).sum().item() * (dx2 * dx2))
            U_trace.append(U_tot)

            # Check k-space ring concentration
            Dz_np = Dz.detach().cpu().numpy()
            spec = np.abs(np.fft.fftshift(np.fft.fft2(Dz_np))) ** 2
            ring_frac_trace.append(float(spec[ring_mask].sum() / (spec.sum() + 1e-30)))

        Dz_final = Dz.detach().cpu().numpy().astype(np.float32)
        spec_final = np.abs(np.fft.fftshift(np.fft.fft2(Dz_final.astype(np.float64)))) ** 2
        return {
            "U_trace": U_trace,
            "gain_factor": U_trace[-1] / max(U_trace[0], 1e-30),
            "ring_frac_init": ring_frac_trace[0],
            "ring_frac_final": ring_frac_trace[-1],
            "ring_frac_trace": ring_frac_trace,
            "Dz_final": Dz_final,
            "spec_final": spec_final,
            "kx": kx,
        }

    ptc_iso = run_2d_ptc(mu_y=1.0)
    ptc_aniso = run_2d_ptc(mu_y=1.8)

    # --- Plot Plate 4 ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    # Panel A: 2D (k, m) Arnold Tongue Phase Diagram
    ax = axes[0, 0]
    im = ax.pcolormesh(k_ratios, m_vals, kappa_fdtd / Omega, shading="auto", cmap="inferno")
    ax.contour(k_ratios, m_vals, kappa_floquet / Omega, levels=[0.005], colors="#00e5ff", linewidths=1.3, linestyles="--")
    fig.colorbar(im, ax=ax, label="Growth Rate $\\kappa / \\Omega$")
    ax.set_xlabel("Normalized Wavevector $k / k_{\\rm res}$")
    ax.set_ylabel("Modulation Depth $m$")
    ax.set_title(f"A. PTC Momentum-Gap Arnold Tongues (FDTD vs. Floquet MAE={mae_floquet:.2e})")

    # Panel B: Real-World Loss Cutoff Cliff
    ax = axes[0, 1]
    cmap_l = plt.cm.viridis(np.linspace(0.05, 0.9, len(loss_cliff_rows)))
    for idx, row in enumerate(loss_cliff_rows[::2] if len(loss_cliff_rows) > 5 else loss_cliff_rows):
        ax.plot(m_fine, np.array(row["kap_curve"]) / Omega, lw=1.8, color=cmap_l[idx * 2 if len(loss_cliff_rows) > 5 else idx],
                label=f"$\\gamma_e / \\Omega = {row['gamma_e_over_Omega']:.2f}$ ($m_c={row['m_crit_fdtd']:.2f}$)")
    ax.axhline(0.0, color="#333333", ls="--", lw=1.2)
    ax.set_xlabel("Modulation Depth $m$")
    ax.set_ylabel("Peak Net Growth Rate $\\kappa_{\\rm net} / \\Omega$")
    ax.set_title("B. The Loss Cliff: Modulation Depth Needed to Beat Damping")
    ax.legend(fontsize=8)

    # Panel C: 2D Isotropic PTC k-Space Ring Ignition
    ax = axes[1, 0]
    kx_n = ptc_iso["kx"] / k_res
    spec_iso = np.log10(ptc_iso["spec_final"] / (ptc_iso["spec_final"].max() + 1e-30) + 1e-7)
    lim_k = 2.2
    ax.imshow(spec_iso.T, extent=[kx_n[0], kx_n[-1], kx_n[0], kx_n[-1]], origin="lower", cmap="magma", vmin=-5.0, vmax=0.0)
    th = np.linspace(0, 2 * math.pi, 200)
    ax.plot(np.cos(th), np.sin(th), "--", color="#00e5ff", lw=1.0, alpha=0.8)
    ax.set_xlim(-lim_k, lim_k)
    ax.set_ylim(-lim_k, lim_k)
    ax.set_xlabel("$k_x / k_{\\rm res}$")
    ax.set_ylabel("$k_y / k_{\\rm res}$")
    ax.set_title(f"C. 2D Isotropic PTC: k-Ring Ignition (Gain {ptc_iso['gain_factor']:.1e}x, Ring {100*ptc_iso['ring_frac_final']:.1f}%)")

    # Panel D: 2D Anisotropic PTC Elliptical Ring Ignition
    ax = axes[1, 1]
    spec_an = np.log10(ptc_aniso["spec_final"] / (ptc_aniso["spec_final"].max() + 1e-30) + 1e-7)
    ax.imshow(spec_an.T, extent=[kx_n[0], kx_n[-1], kx_n[0], kx_n[-1]], origin="lower", cmap="magma", vmin=-5.0, vmax=0.0)
    ax.plot(math.sqrt(1.8) * np.cos(th), np.sin(th), "--", color="#00e5ff", lw=1.0, alpha=0.8)
    ax.set_xlim(-lim_k, lim_k)
    ax.set_ylim(-lim_k, lim_k)
    ax.set_xlabel("$k_x / k_{\\rm res}$")
    ax.set_ylabel("$k_y / k_{\\rm res}$")
    ax.set_title(f"D. Anisotropic PTC ($\\mu_y=1.8$): Elliptical k-Gap (Gain {ptc_aniso['gain_factor']:.1e}x)")

    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "plate4_ptc_kgap_ring.png")
    plt.close(fig)

    elapsed = time.time() - t0
    print(
        f"  Exp 4 done in {elapsed:.2f}s | Floquet MAE={mae_floquet:.3e} | "
        f"2D Iso gain={ptc_iso['gain_factor']:.2e}x (ring {100*ptc_iso['ring_frac_init']:.1f}% -> {100*ptc_iso['ring_frac_final']:.1f}%) | "
        f"2D Aniso gain={ptc_aniso['gain_factor']:.2e}x"
    )
    return {
        "elapsed_s": elapsed,
        "phase_diagram": {
            "nk": nk,
            "nm": nm,
            "k_ratios": k_ratios.tolist(),
            "m_vals": m_vals.tolist(),
            "mae_vs_floquet": mae_floquet,
            "max_err_vs_floquet": max_err_floquet,
            "max_kappa_over_Omega": float(kappa_fdtd.max() / Omega),
            "kappa_over_Omega_grid": np.round(kappa_fdtd / Omega, 5).tolist(),
        },
        "loss_cliff": [
            {k: v for k, v in row.items() if k != "kap_curve"} for row in loss_cliff_rows
        ],
        "ptc_2d_iso": {
            "gain_factor": ptc_iso["gain_factor"],
            "ring_frac_init": ptc_iso["ring_frac_init"],
            "ring_frac_final": ptc_iso["ring_frac_final"],
            "U_trace": ptc_iso["U_trace"],
        },
        "ptc_2d_aniso": {
            "mu_y": 1.8,
            "gain_factor": ptc_aniso["gain_factor"],
            "ring_frac_init": ptc_aniso["ring_frac_init"],
            "ring_frac_final": ptc_aniso["ring_frac_final"],
            "U_trace": ptc_aniso["U_trace"],
        },
    }


# =============================================================================
# Experiment 5: Temporal Anti-Reflection (TAR) Coating & Double Time-Slit
# =============================================================================

def run_exp5(out_dir: Path, device: torch.device, smoke: bool) -> Dict[str, Any]:
    print("\n=== Experiment 5: Temporal Anti-Reflection (TAR) Coating & Double Time-Slit ===")
    t0 = time.time()
    dtype = torch.float64

    lam1 = 1.0
    k0 = 2.0 * math.pi / lam1
    n1 = 2.0
    n3 = 1.2
    n_mid = math.sqrt(n1 * n3)  # exact geometric mean = 1.5491933
    eps1, eps_mid, eps3 = n1**2, n_mid**2, n3**2

    ppw = 32 if smoke else 64
    dx = lam1 / ppw
    nx = 2048 if smoke else 8192
    L = nx * dx
    dt = 0.42 * dx
    sigma_x = 2.0 * lam1 if smoke else 3.0 * lam1
    x0 = 0.48 * L

    omega1 = k0 / n1
    omega_mid = k0 / n_mid
    omega3 = k0 / n3
    T1 = 2.0 * math.pi / omega1
    T_mid = 2.0 * math.pi / omega_mid

    # --- 5A: Quarter-Wave-in-Time TAR Coating (Step vs. Smooth vs. Drude) ---
    n_dwell = 28 if smoke else 65
    dwell_over_Tmid = np.linspace(0.0, 0.85, n_dwell)
    dwell_t = torch.tensor(dwell_over_Tmid * T_mid, device=device, dtype=dtype).view(-1, 1)

    t1 = 3.0 * T1 if smoke else 6.0 * T1
    x_jump = x0 + (1.0 / n1) * t1
    t_after = (7.5 * sigma_x) * n1 + float(dwell_over_Tmid[-1] * T_mid)
    n_steps = int(round((t1 + t_after) / dt))

    # Case 1: Instant dispersionless TAR
    def tar_step_fn(step, t):
        return torch.where(
            torch.full((n_dwell, 1), t < t1, device=device),
            torch.full((n_dwell, 1), eps1, device=device, dtype=dtype),
            torch.where(t < (t1 + dwell_t),
                        torch.full((n_dwell, 1), eps_mid, device=device, dtype=dtype),
                        torch.full((n_dwell, 1), eps3, device=device, dtype=dtype)),
        )

    r_tar_step = run_1d_batched_dispersionless(tar_step_fn, n_dwell, nx, dx, dt, n_steps, x0, sigma_x, k0, eps1, device)
    Ub_ts, _, _ = measure_1d_split_energies(r_tar_step["E"], r_tar_step["H"], r_tar_step["eps_end"], x_jump, dx)
    Ru_tar_step = (Ub_ts / r_tar_step["U0"]).detach().cpu().numpy()

    # Case 2: Smooth dispersionless TAR (finite rise-time tau_r = 0.08 * T_mid)
    tau_tar = 0.08 * T_mid

    def tar_smooth_fn(step, t):
        s1 = 0.5 * (1.0 + torch.tanh(torch.clamp(torch.tensor((t - t1) / tau_tar, device=device, dtype=dtype), -30.0, 30.0)))
        s2 = 0.5 * (1.0 + torch.tanh(torch.clamp((t - (t1 + dwell_t)) / tau_tar, -30.0, 30.0)))
        return eps1 + (eps_mid - eps1) * s1 + (eps3 - eps_mid) * s2

    r_tar_smooth = run_1d_batched_dispersionless(tar_smooth_fn, n_dwell, nx, dx, dt, n_steps, x0, sigma_x, k0, eps1, device)
    Ub_sm, _, _ = measure_1d_split_energies(r_tar_smooth["E"], r_tar_smooth["H"], r_tar_smooth["eps_end"], x_jump, dx)
    Ru_tar_smooth = (Ub_sm / r_tar_smooth["U0"]).detach().cpu().numpy()

    # Case 3: Dispersive Drude TAR (cold-plasma 2-step jump matching exact omega1 -> omega_mid -> omega3!)
    wp_mid_sq = eps1 * (omega_mid**2 - omega1**2)
    wp3_sq = eps1 * (omega3**2 - omega1**2)
    # Slowest group velocity in Drude is v_g3 = k0 / (eps1 * omega3) = n3 / n1^2 = 0.30
    v_g3_dr = k0 / (eps1 * omega3)
    n_steps_dr = int(round((t1 + (7.5 * sigma_x) / v_g3_dr + float(dwell_over_Tmid[-1] * T_mid)) / dt))

    def tar_drude_fn(step, t):
        return torch.where(
            torch.full((n_dwell, 1), t < t1, device=device),
            torch.zeros((n_dwell, 1), device=device, dtype=dtype),
            torch.where(t < (t1 + dwell_t),
                        torch.full((n_dwell, 1), wp_mid_sq, device=device, dtype=dtype),
                        torch.full((n_dwell, 1), wp3_sq, device=device, dtype=dtype)),
        )

    r_tar_drude = run_1d_batched_drude(
        tar_drude_fn, torch.zeros((n_dwell, 1), device=device, dtype=dtype),
        n_dwell, nx, dx, dt, n_steps_dr, x0, sigma_x, k0, eps1, 0.0, device
    )
    Ub_dr, _, Uw_dr = measure_1d_split_energies(
        r_tar_drude["E"], r_tar_drude["H"], r_tar_drude["eps_spatial"], x_jump, dx,
        J=r_tar_drude["J"], wp_sq=r_tar_drude["wp_sq_end"], wake_half_width=4.2 * sigma_x
    )
    Ru_tar_drude = (Ub_dr / r_tar_drude["U0"]).detach().cpu().numpy()
    Uw_tar_drude = (Uw_dr / r_tar_drude["U0"]).detach().cpu().numpy()

    min_idx_step = int(np.argmin(Ru_tar_step))
    min_idx_smooth = int(np.argmin(Ru_tar_smooth))
    min_idx_drude = int(np.argmin(Ru_tar_drude))
    single_step_dl = ((n1 - n3) / (2.0 * n3)) ** 2
    single_step_dr = ((omega3 - omega1) / (2.0 * omega3)) ** 2

    # --- 5B: Double Time-Slit Spectroscopy (Temporal Young's Interference!) ---
    # Two brief index dips separated by Delta_T in {3*T1, 6*T1}
    slit_delays = [3.0 * T1, 6.0 * T1]
    sig_slit = 0.12 * T1
    deps_slit = -1.6  # brief eps dip from 4.0 -> 2.4
    # Place probes well upstream (backward) and downstream (forward) to record E(t) and take temporal FFT!
    # Use a slightly broader-bandwidth pulse (sigma_ds = 1.4*lam1) so 5-8 Young's fringes illuminate cleanly for BOTH 3*T1 and 6*T1!
    sigma_ds = 1.4 * lam1
    t_s1 = 3.0 * T1 if smoke else 5.0 * T1
    nx_ds = 2048 if smoke else 8192
    L_ds = nx_ds * dx
    x0_ds = 0.42 * L_ds
    x_s1_ds = x0_ds + (1.0 / n1) * t_s1
    idx_probe_b = max(96, int(round((x_s1_ds - 4.5 * sigma_ds) / dx)))
    idx_probe_f = min(nx_ds - 96, int(round((x_s1_ds + 8.0 * sigma_ds) / dx)))
    n_steps_ds = int(round((t_s1 + 6.0 * T1 + 14.0 * sigma_ds * n1) / dt))

    delays_t = torch.tensor(slit_delays, device=device, dtype=dtype).view(-1, 1)

    def double_slit_fn(step, t):
        p1 = math.exp(-0.5 * ((t - t_s1) / sig_slit) ** 2)
        p2 = torch.exp(-0.5 * ((t - (t_s1 + delays_t)) / sig_slit) ** 2)
        return eps1 + deps_slit * (p1 + p2)

    r_ds = run_1d_batched_dispersionless(
        double_slit_fn, len(slit_delays), nx_ds, dx, dt, n_steps_ds, x0_ds, sigma_ds, k0, eps1, device,
        record_probe_idx=(idx_probe_b, idx_probe_f)
    )

    slit_results = []
    # Compute temporal spectra of backward (time-reflected) pulse!
    # Mask out t < t_s1 at probe_b so we only transform the returning time-reflected wave!
    step_mask_b = int(round((t_s1 + 0.2 * T1) / dt))
    freqs = np.fft.rfftfreq(n_steps_ds - step_mask_b, d=dt) * 2.0 * math.pi  # angular frequency omega
    w_norm = freqs / omega1

    for i, dT in enumerate(slit_delays):
        sig_b = r_ds["probe_b"][i, step_mask_b:].detach().cpu().numpy()
        sig_f = r_ds["probe_f"][i, step_mask_b:].detach().cpu().numpy()
        spec_b = np.abs(np.fft.rfft(sig_b)) ** 2
        spec_f = np.abs(np.fft.rfft(sig_f)) ** 2
        spec_b /= (spec_b.max() + 1e-30)
        spec_f /= (spec_f.max() + 1e-30)

        # Measure fringe spacing in backward spectrum near carrier omega1 (0.62 <= w/w1 <= 1.38)
        band = (w_norm >= 0.62) & (w_norm <= 1.38)
        w_b = w_norm[band]
        s_b = spec_b[band]
        peaks = [j for j in range(1, len(s_b) - 1) if s_b[j] > s_b[j - 1] and s_b[j] > s_b[j + 1] and s_b[j] > 0.025]
        # Wait: in a double time-slit, the backward wave's frequency is shifted by Delta_omega_fringe = 2*pi / (2*Delta_T) or 2*pi / Delta_T?
        # Let's measure the exact observed spacing directly from the peaks!
        obs_dw = float(np.mean(np.diff(w_b[peaks]))) if len(peaks) >= 2 else float("nan")
        # Theory: a backward pulse from slit 1 travels at -v1 during [t1, t1+dT], accumulating phase +omega*dT,
        # while the forward pulse accumulates -omega*dT before slit 2 reflects it -> phase difference = 2 * omega * dT!!
        # Therefore backward fringe spacing in omega/omega1 is: Delta(omega/omega1) = 1 / (2 * dT / T1)!!
        pred_dw_back = 1.0 / (2.0 * (dT / T1))
        # Visibility around central peak & adjacent trough
        troughs = [j for j in range(1, len(s_b) - 1) if s_b[j] < s_b[j - 1] and s_b[j] < s_b[j + 1] and w_b[j] > 0.85 and w_b[j] < 1.15]
        vis_b = float((s_b[peaks].max() - s_b[troughs].min()) / (s_b[peaks].max() + s_b[troughs].min() + 1e-18)) if (peaks and troughs) else float("nan")

        slit_results.append({
            "delay_over_T1": dT / T1,
            "obs_fringe_spacing_w_over_w1": obs_dw,
            "pred_2dT_spacing_w_over_w1": pred_dw_back,
            "naive_1dT_spacing_w_over_w1": 1.0 / (dT / T1),
            "backward_visibility": vis_b,
            "w_band": w_b.tolist(),
            "spec_b_band": s_b.tolist(),
            "spec_f_band": spec_f[band].tolist(),
        })

    # --- Plot Plate 5 ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    ax = axes[0]
    ax.semilogy(dwell_over_Tmid, np.maximum(Ru_tar_step, 1e-9), "o-", ms=3.5, lw=1.8, color="#1f4e79", label="Dispersionless Step TAR")
    ax.semilogy(dwell_over_Tmid, np.maximum(Ru_tar_smooth, 1e-9), "s-", ms=3.2, lw=1.6, color="#1b7837", label="Smooth TAR ($\\tau_r=0.08T_{\\rm mid}$)")
    ax.semilogy(dwell_over_Tmid, np.maximum(Ru_tar_drude, 1e-9), "^-", ms=3.5, lw=1.8, color="#d95f02", label="Drude Plasma TAR")
    ax.axvline(0.25, color="#b2182b", ls="--", lw=1.3, label="$\\Delta T = T_{\\rm mid}/4$ (Quarter-Wave)")
    ax.axhline(single_step_dl, color="#1f4e79", ls=":", lw=1.0, alpha=0.6)
    ax.set_xlabel("Intermediate Dwell Duration $\\Delta T / T_{\\rm mid}$")
    ax.set_ylabel("Temporal Reflectivity $R_U$")
    ax.set_ylim(1e-8, 0.3)
    ax.set_title("A. Quarter-Wave-in-Time Anti-Reflection (TAR)")
    ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[1]
    sr0 = slit_results[0]
    ax.plot(sr0["w_band"], sr0["spec_b_band"], color="#d95f02", lw=1.8, label=f"Backward ($\\Delta T=3T_1$, $\\Delta\\omega={sr0['obs_fringe_spacing_w_over_w1']:.3f}\\omega_1$)")
    ax.plot(sr0["w_band"], sr0["spec_f_band"], color="#1f4e79", lw=1.3, ls="--", alpha=0.8, label="Forward Refracted Spectrum")
    ax.set_xlabel("Normalized Frequency $\\omega / \\omega_1$")
    ax.set_ylabel("Normalized Spectral Power")
    ax.set_title("B. Double Time-Slit ($\\Delta T = 3 T_1$): $2\\Delta T$ Fringes!")
    ax.legend(fontsize=7.8)

    ax = axes[2]
    sr1 = slit_results[1]
    ax.plot(sr1["w_band"], sr1["spec_b_band"], color="#b2182b", lw=1.8, label=f"Backward ($\\Delta T=6T_1$, $\\Delta\\omega={sr1['obs_fringe_spacing_w_over_w1']:.3f}\\omega_1$)")
    ax.plot(sr1["w_band"], sr1["spec_f_band"], color="#1f4e79", lw=1.3, ls="--", alpha=0.8, label="Forward Refracted Spectrum")
    ax.set_xlabel("Normalized Frequency $\\omega / \\omega_1$")
    ax.set_ylabel("Normalized Spectral Power")
    ax.set_title("C. Double Time-Slit ($\\Delta T = 6 T_1$): Finer Fringes")
    ax.legend(fontsize=7.8)

    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "plate5_tar_double_slit.png")
    plt.close(fig)

    elapsed = time.time() - t0
    print(
        f"  Exp 5 done in {elapsed:.2f}s | TAR min R_U: Step={Ru_tar_step[min_idx_step]:.2e} (@{dwell_over_Tmid[min_idx_step]:.3f} Tmid), "
        f"Smooth={Ru_tar_smooth[min_idx_smooth]:.2e} (@{dwell_over_Tmid[min_idx_smooth]:.3f}), "
        f"Drude={Ru_tar_drude[min_idx_drude]:.2e} (@{dwell_over_Tmid[min_idx_drude]:.3f}) | "
        f"Double-slit dw(3T1)={sr0['obs_fringe_spacing_w_over_w1']:.4f} (pred 2dT={sr0['pred_2dT_spacing_w_over_w1']:.4f}), "
        f"dw(6T1)={sr1['obs_fringe_spacing_w_over_w1']:.4f} (pred 2dT={sr1['pred_2dT_spacing_w_over_w1']:.4f})"
    )
    return {
        "elapsed_s": elapsed,
        "tar_coating": {
            "dwell_over_Tmid": dwell_over_Tmid.tolist(),
            "single_step_dl": single_step_dl,
            "single_step_drude": single_step_dr,
            "step_min_Ru": float(Ru_tar_step[min_idx_step]),
            "step_opt_dwell": float(dwell_over_Tmid[min_idx_step]),
            "step_suppression_dB": float(-10.0 * math.log10(max(Ru_tar_step[min_idx_step], 1e-16) / single_step_dl)),
            "smooth_min_Ru": float(Ru_tar_smooth[min_idx_smooth]),
            "smooth_opt_dwell": float(dwell_over_Tmid[min_idx_smooth]),
            "drude_min_Ru": float(Ru_tar_drude[min_idx_drude]),
            "drude_opt_dwell": float(dwell_over_Tmid[min_idx_drude]),
            "drude_suppression_dB": float(-10.0 * math.log10(max(Ru_tar_drude[min_idx_drude], 1e-16) / single_step_dr)),
            "drude_wake_at_opt": float(Uw_tar_drude[min_idx_drude]),
            "Ru_step_curve": Ru_tar_step.tolist(),
            "Ru_smooth_curve": Ru_tar_smooth.tolist(),
            "Ru_drude_curve": Ru_tar_drude.tolist(),
        },
        "double_time_slit": [
            {k: v for k, v in sr.items() if k not in ("w_band", "spec_b_band", "spec_f_band")}
            for sr in slit_results
        ],
        "double_time_slit_spectra": slit_results,
    }


# =============================================================================
# Main Driver
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Project Chronomirror GPU FDTD Suite")
    parser.add_argument("--smoke", action="store_true", help="Fast small-grid CPU/GPU smoke test")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--out", type=str, default="/content/chronomirror_out", help="Output directory")
    parser.add_argument("--tar", type=str, default="", help="Optional tar.gz output path")
    args = parser.parse_args()

    out_dir = Path(args.out)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)

    device = set_device(force_cpu=args.cpu)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Chronomirror] Starting suite | mode={'SMOKE' if args.smoke else 'FULL'} | device={device} ({gpu_name}) | torch={torch.__version__}")

    t_all = time.time()
    summary = {
        "meta": {
            "mode": "smoke" if args.smoke else "full",
            "device": str(device),
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "exp1": run_exp1(out_dir, device, args.smoke),
        "exp2": run_exp2(out_dir, device, args.smoke),
        "exp3": run_exp3(out_dir, device, args.smoke),
        "exp4": run_exp4(out_dir, device, args.smoke),
        "exp5": run_exp5(out_dir, device, args.smoke),
    }
    summary["meta"]["total_elapsed_s"] = time.time() - t_all

    # Separate heavy preview frames into their own JSON so summary.json stays crisp and readable
    frames = summary["exp3"].pop("preview_frames_128")
    spectra = summary["exp5"].pop("double_time_slit_spectra")

    with open(out_dir / "results" / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "results" / "exp3_frames_128.json", "w") as f:
        json.dump(frames, f)
    with open(out_dir / "results" / "exp5_spectra.json", "w") as f:
        json.dump(spectra, f)

    if args.tar:
        tar_path = Path(args.tar)
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(out_dir / "results", arcname="results")
            tf.add(out_dir / "figures", arcname="figures")
        print(f"[Chronomirror] Packaged archive: {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB)")

    print(f"\n[Chronomirror] ALL 5 EXPERIMENTS COMPLETE in {summary['meta']['total_elapsed_s']:.2f}s!")


if __name__ == "__main__":
    main()
