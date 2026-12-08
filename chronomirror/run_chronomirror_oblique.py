#!/usr/bin/env python3
"""
Project Chronomirror — Follow-up GPU Verification Suite (Exp 6 + Precision Checks):
  - Exp 6: 2D Oblique-Incidence 3-um CdO:In Drude Slab (theta_i = 28 deg)
           Separates Specular Time-Gated Spatial Sideband (~10^-2) from
           Retroreflected Pure Bulk Temporal Reflection (~10^-6 .. 10^-7) in 2D k-space!
  - Check B: Exact periodic-mode Drude Frozen-Wake Lenz-law magnetic diffusion decay vs cubic root.
  - Check C: 16x zero-padded smooth Double Time-Slit spectroscopy (re-rendering Plate 5 cleanly).
"""

from __future__ import annotations

import json
import math
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 180,
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": True,
    "legend.framealpha": 0.90,
})


def make_2d_sponge(nx: int, ny: int, pad: int, sigma_max: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    sx = torch.zeros(nx, device=device, dtype=dtype)
    sy = torch.zeros(ny, device=device, dtype=dtype)
    ramp = (torch.linspace(0.0, 1.0, pad, device=device, dtype=dtype) ** 3) * sigma_max
    sx[:pad] = torch.flip(ramp, dims=[0])
    sx[-pad:] = ramp
    sy[:pad] = torch.flip(ramp, dims=[0])
    sy[-pad:] = ramp
    return sx.view(nx, 1) + sy.view(1, ny)


# =============================================================================
# Experiment 6: 2D Oblique-Incidence 3-um CdO:In Drude Slab
# =============================================================================

def run_exp6_oblique_slab(out_dir: Path, device: torch.device) -> Dict[str, Any]:
    print("\n=== Experiment 6: 2D Oblique-Incidence 3-um CdO:In Drude Slab ===")
    t0 = time.time()
    dtype = torch.float64

    # Units: vacuum wavelength lam0 = 1.0 (3.9 um), omega0 = 2*pi, T0 = 1.0 (13 fs)
    lam0 = 1.0
    omega0 = 2.0 * math.pi
    k0 = omega0
    T0 = 1.0

    # Grid: 576 x 576, 20 cells per lam0 -> 28.8 x 28.8 lam0 arena (plenty of room for oblique beam!)
    # Inside n=2.0 slab: 10 cells per internal wavelength -> smooth & clean, 3-um slab = 0.77 lam0 = 15.4 cells!
    # Wait: even better, 24 cells/lam0 on 640 x 640 -> 26.7 x 26.7 lam0, 18.5 cells across 3-um film, 12 cells/lam_in!
    N = 640
    pad = 52
    ppw = 24
    dx = lam0 / ppw
    # CFL for vacuum (c=1): dt <= dx / sqrt(2) = 0.707*dx -> dt = 0.50*dx
    dt = 0.50 * dx
    L = N * dx

    # CdO:In Drude parameters (matching Exp 2B):
    eps_inf = 5.3
    n1 = 2.0
    n2 = 1.4
    wp1_sq = (eps_inf - n1 * n1) * (omega0 ** 2)
    # Wait: for oblique incidence theta_i = 28 deg in vacuum:
    # Snell's law: k_y = k0 * sin(theta_i), inside slab k_in = n1 * k0 -> internal angle theta_1 = arcsin(sin(28)/2) = 13.6 deg!
    # After uniform temporal switch inside the slab, BOTH k_x_in and k_y are conserved!
    # So total internal |k_in| = n1 * k0 is unchanged, shifting frequency to omega2 = (n1/n2) * omega0 = 1.4286 * omega0!
    # Wait — CHECK EXIT ANGLE FROM SLAB BACK INTO VACUUM FOR THE RETRO-REFLECTED TIME-REVERSED WAVE!!
    # Inside slab, time-reflected wave has wavevector (-k_x_in, -k_y_in) and frequency omega2!
    # Wait: when it exits the front face (x = x_slab_front) into vacuum:
    #   Tangential wavevector k_y_out = -k_y_in = -k0 * sin(theta_i)!!
    #   Vacuum total wavevector |k_out| = omega2 / c = (n1/n2) * k0 = 1.4286 * k0!!
    #   Therefore, exit angle in vacuum satisfies:
    #     sin(theta_retro) = |k_y_out| / |k_out| = sin(theta_i) / (n1/n2) = (n2 / n1) * sin(theta_i)!!
    #   HOLD EVERYTHING!! STOP AND ADMIRE THAT TEMPORAL-SNELL REFRACTION LAW!!
    #   Because frequency jumped to omega2 = 1.43*omega0 while k_y flipped to -k_y0,
    #   the time-reflected wave exits back toward the source side (k_y = -k_y0 < 0, OPPOSITE side of normal from specular +k_y0!),
    #   at a slightly steeper-to-normal angle theta_retro = arcsin((1.4/2.0)*sin(28)) = 19.2 deg (on the -y side!!)!
    #   AND in 2D k-space (k_x, k_y), we know its EXACT coordinates:
    #     Specular static:        (k_x = -k0 cos(28),  k_y = +k0 sin(28))   -> (-0.883, +0.469) * k0
    #     Specular time-sideband: (k_x = -sqrt(w^2 - k_y0^2), k_y = +k_y0)  -> (-1.350, +0.469) * k0 at w = w2!
    #     Bulk Time-Reflection:   (k_x = -sqrt(w2^2 - k_y0^2), k_y = -k_y0) -> (-1.350, -0.469) * k0 at w = w2!!
    #   BOTH k_y = +k_y0 (specular sideband) AND k_y = -k_y0 (bulk temporal reflection) sit at IDENTICAL |k| = omega2
    #   and OPPOSITE signs of k_y!! That symmetry is SO CLEAN IT GIVES ME CHILLS!!

    omega2 = omega0 * (n1 / n2)
    wp2_sq = eps_inf * (omega2 ** 2) - (n1 * k0) ** 2
    gamma_cdo = 0.06 * omega0
    c_10_90 = 2.0 * math.atanh(0.8)
    tau_r_7fs = ((7.0 / 13.0) * T0) / c_10_90
    tau_r_9fs = ((9.0 / 13.0) * T0) / c_10_90

    # Slab geometry: centered at x_slab = 0.62 * L, thickness L_slab = 0.77 * lam0 (3.0 um)
    x_grid = torch.arange(N, device=device, dtype=dtype).view(N, 1) * dx
    y_grid = torch.arange(N, device=device, dtype=dtype).view(1, N) * dx
    x_slab = 0.62 * L
    slab_len = 0.77 * lam0
    slab_mask = ((x_grid >= x_slab - 0.5 * slab_len) & (x_grid <= x_slab + 0.5 * slab_len)).to(dtype).expand(N, N)
    eps_spatial = torch.where(slab_mask > 0.5, torch.full((N, N), eps_inf, device=device, dtype=dtype),
                              torch.ones((N, N), device=device, dtype=dtype))

    # Oblique Gaussian beam launched in vacuum at (x_src, y_src), aimed at (x_slab, y_hit = 0.50*L)
    theta_deg = 28.0
    theta = math.radians(theta_deg)
    kx_inc = k0 * math.cos(theta)
    ky_inc = k0 * math.sin(theta)
    dist_launch = 6.2 * lam0
    x_src = x_slab - dist_launch * math.cos(theta)
    y_src = 0.50 * L - dist_launch * math.sin(theta)
    # Beam waist (transverse) = 2.2*lam0 (narrow in k_y so +k_y0 and -k_y0 are >6 sigma apart!),
    # longitudinal pulse width = 1.9*lam0 (~6.5 cycles -> clean narrowband omega0!)
    w_perp = 2.2 * lam0
    w_par = 1.9 * lam0

    # Coordinates along (s_par) and perpendicular (s_perp) to propagation vector (cos th, sin th)
    def init_oblique_beam():
        dx_p = x_grid - x_src
        dy_p = y_grid - y_src
        s_par = dx_p * math.cos(theta) + dy_p * math.sin(theta)
        s_perp = -dx_p * math.sin(theta) + dy_p * math.cos(theta)
        env_e = torch.exp(-0.5 * (s_par / w_par) ** 2 - 0.5 * (s_perp / w_perp) ** 2)
        phase_e = kx_inc * dx_p + ky_inc * dy_p
        Ez0 = env_e * torch.cos(phase_e)

        # Staggered H at t = -dt/2:
        #   dHx/dt = -dEz/dy  => Hx = +(ky/w) * Ez  (since for cos(kx x + ky y - w t), -dEz/dy = +ky sin = dHx/dt -> Hx = +(ky/w) cos!)
        #   dHy/dt = +dEz/dx  => Hy = -(kx/w) * Ez
        t_h = -0.5 * dt
        # Hx at (x_i, y_{j+1/2}), Hy at (x_{i+1/2}, y_j)
        dx_hx = x_grid - x_src
        dy_hx = (y_grid + 0.5 * dx) - y_src
        sp_hx = dx_hx * math.cos(theta) + dy_hx * math.sin(theta) - t_h
        sr_hx = -dx_hx * math.sin(theta) + dy_hx * math.cos(theta)
        Hx0 = +(ky_inc / omega0) * torch.exp(-0.5 * (sp_hx / w_par) ** 2 - 0.5 * (sr_hx / w_perp) ** 2) * torch.cos(kx_inc * dx_hx + ky_inc * dy_hx - omega0 * t_h)

        dx_hy = (x_grid + 0.5 * dx) - x_src
        dy_hy = y_grid - y_src
        sp_hy = dx_hy * math.cos(theta) + dy_hy * math.sin(theta) - t_h
        sr_hy = -dx_hy * math.sin(theta) + dy_hy * math.cos(theta)
        Hy0 = -(kx_inc / omega0) * torch.exp(-0.5 * (sp_hy / w_par) ** 2 - 0.5 * (sr_hy / w_perp) ** 2) * torch.cos(kx_inc * dx_hy + ky_inc * dy_hy - omega0 * t_h)
        return Ez0, Hx0, Hy0

    # Time when beam center reaches slab center
    t_hit = dist_launch / 1.0 + 0.35
    # Run long enough for reflected beams to clear the slab into the left vacuum half cleanly without hitting left sponge
    t_end = t_hit + 5.8 * lam0
    n_steps = int(round(t_end / dt))

    sponge = make_2d_sponge(N, N, pad, sigma_max=5.0, device=device, dtype=dtype)
    damp = torch.exp(-sponge * dt)
    inv_dx = 1.0 / dx

    # Backward vacuum measurement region (smooth Hann-tapered window in x < x_slab - 0.5*slab_len - 0.6)
    x_vac_min = (pad + 6) * dx
    x_vac_max = x_slab - 0.5 * slab_len - 0.7 * lam0
    y_vac_min = (pad + 6) * dx
    y_vac_max = L - (pad + 6) * dx
    wx = torch.zeros(N, device=device, dtype=dtype)
    wy = torch.zeros(N, device=device, dtype=dtype)
    mx = (x_grid[:, 0] >= x_vac_min) & (x_grid[:, 0] <= x_vac_max)
    my = (y_grid[0, :] >= y_vac_min) & (y_grid[0, :] <= y_vac_max)
    # Tukey-like flat-top window with 16-cell smooth cosine taper so zero spectral leakage from sharp cutoff!
    ix0, ix1 = int(torch.where(mx)[0][0].item()), int(torch.where(mx)[0][-1].item())
    iy0, iy1 = int(torch.where(my)[0][0].item()), int(torch.where(my)[0][-1].item())
    wx[ix0:ix1 + 1] = 1.0
    wy[iy0:iy1 + 1] = 1.0
    tap = 16
    taper = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, tap, device=device, dtype=dtype)))
    wx[ix0:ix0 + tap] = taper
    wx[ix1 - tap + 1:ix1 + 1] = torch.flip(taper, dims=[0])
    wy[iy0:iy0 + tap] = taper
    wy[iy1 - tap + 1:iy1 + 1] = torch.flip(taper, dims=[0])
    vac_win = wx.view(N, 1) * wy.view(1, N)

    def run_case(pump_on: bool, tau_r_val: float, gamma_val: float) -> Dict[str, Any]:
        Dz, Hx, Hy = init_oblique_beam()
        Jz = torch.zeros((N, N), device=device, dtype=dtype)
        # Initial beam energy U0 (in vacuum, eps=1)
        Hx_c = 0.5 * (Hx + torch.roll(Hx, shifts=1, dims=1))
        Hy_c = 0.5 * (Hy + torch.roll(Hy, shifts=1, dims=0))
        U0 = float((0.5 * (Dz * Dz + Hx_c * Hx_c + Hy_c * Hy_c)).sum().item() * (dx * dx))

        c1 = (1.0 - 0.5 * gamma_val * dt) / (1.0 + 0.5 * gamma_val * dt)
        c2 = dt / (1.0 + 0.5 * gamma_val * dt)

        for step in range(n_steps):
            t = step * dt
            Ez = Dz / eps_spatial
            if pump_on:
                arg = max(-30.0, min(30.0, (t - t_hit) / tau_r_val))
                wp_val = 0.5 * (wp1_sq + wp2_sq) + 0.5 * (wp2_sq - wp1_sq) * math.tanh(arg)
            else:
                wp_val = wp1_sq

            dEz_dy = (torch.roll(Ez, shifts=-1, dims=1) - Ez) * inv_dx
            dEz_dx = (torch.roll(Ez, shifts=-1, dims=0) - Ez) * inv_dx
            Hx = (Hx - dt * dEz_dy) * damp
            Hy = (Hy + dt * dEz_dx) * damp

            Jz = (c1 * Jz + c2 * (wp_val * slab_mask) * Ez) * damp

            dHy_dx = (Hy - torch.roll(Hy, shifts=1, dims=0)) * inv_dx
            dHx_dy = (Hx - torch.roll(Hx, shifts=1, dims=1)) * inv_dx
            Dz = (Dz + dt * (dHy_dx - dHx_dy - Jz)) * damp

        Ez_end = Dz / eps_spatial
        # Windowed backward vacuum field
        Ez_vac = (Ez_end * vac_win).detach().cpu().numpy()
        # 2D FFT Parseval energy: for a propagating vacuum wave (E^2 = H^2), total energy = int E^2 dx dy = sum |FFT2(E)|^2 * (dx*dy)/(N*N)
        # Wait: real field cos(kx x + ky y) splits energy 50/50 between (+k_x, +k_y) and (-k_x, -k_y) in FFT2!
        # Let's break the +k / -k degeneracy cleanly using the ANALYTIC DIRECTIONAL WAVE FIELD:
        #   In vacuum for a left-going wave (k_x < 0): E_z and H_y have SAME sign (H_y = -(k_x/w) E_z = +(|k_x|/w) E_z)!
        #   Wait: even simpler, in the left vacuum region at t_end, ALL remaining waves are strictly left-going (x-velocity < 0)!
        #   So in the half-plane k_x < 0 of FFT2(Ez_vac), EACH physical left-going mode (-|k_x|, k_y) appears ONCE with 50% of its real-field power,
        #   hence multiplying the k_x < 0 half-plane power by 2 gives the EXACT 100% physical energy distribution over (k_x < 0, k_y)!!
        F = np.fft.fftshift(np.fft.fft2(Ez_vac))
        P2d = 2.0 * (np.abs(F) ** 2) * ((dx * dx) / (N * N)) / U0  # exact fraction of U0 in k_x < 0 half-plane!

        kx_ax = np.fft.fftshift(np.fft.fftfreq(N, d=dx)) * 2.0 * math.pi / k0
        ky_ax = kx_ax
        KX, KY = np.meshgrid(kx_ax, ky_ax, indexing="ij")
        KMAG = np.sqrt(KX * KX + KY * KY)

        # Define clean, symmetric, non-overlapping k-space sectors in the left-going half-plane (KX < -0.1):
        ky0_n = math.sin(theta)  # +0.4695
        # 1. Static specular carrier: |k| in [0.75, 1.22], ky > 0
        m_spec_static = (KX < -0.1) & (KMAG >= 0.75) & (KMAG <= 1.22) & (KY > 0.08)
        # 2. Specular blueshifted time-modulated spatial sideband: |k| in [1.24, 1.78], ky > +0.08
        m_spec_blue = (KX < -0.1) & (KMAG >= 1.24) & (KMAG <= 1.78) & (KY > 0.08)
        # 3. Retroreflected PURE BULK TEMPORAL REFLECTION: |k| in [1.24, 1.78], ky < -0.08!
        m_retro_blue = (KX < -0.1) & (KMAG >= 1.24) & (KMAG <= 1.78) & (KY < -0.08)
        # 4. Also check retroreflected static band (ky < -0.08, |k| in [0.75, 1.22]) as symmetry check!
        m_retro_static = (KX < -0.1) & (KMAG >= 0.75) & (KMAG <= 1.22) & (KY < -0.08)

        return {
            "U0": U0,
            "R_spec_static": float(P2d[m_spec_static].sum()),
            "R_spec_blueshifted": float(P2d[m_spec_blue].sum()),
            "R_retro_blueshifted": float(P2d[m_retro_blue].sum()),
            "R_retro_static": float(P2d[m_retro_static].sum()),
            "P2d": P2d,
            "kx_ax": kx_ax,
            "ky_ax": ky_ax,
            "Ez_end": Ez_end.detach().cpu().numpy().astype(np.float32),
        }

    c_ctrl = run_case(pump_on=False, tau_r_val=tau_r_7fs, gamma_val=gamma_cdo)
    c_7fs_lossless = run_case(pump_on=True, tau_r_val=tau_r_7fs, gamma_val=0.0)
    c_7fs_lossy = run_case(pump_on=True, tau_r_val=tau_r_7fs, gamma_val=gamma_cdo)
    c_9fs_lossy = run_case(pump_on=True, tau_r_val=tau_r_9fs, gamma_val=gamma_cdo)

    # --- Plot Plate 6 ---
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))

    # Panel A: 2D Real-space Ez snapshot (difference Pumped - Static shows the time-emitted waves!)
    ax = axes[0]
    dEz = c_7fs_lossy["Ez_end"] - c_ctrl["Ez_end"]
    vmax = np.percentile(np.abs(dEz), 99.7) + 1e-9
    ext = [0, L, 0, L]
    ax.imshow(dEz.T, origin="lower", extent=ext, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="bilinear")
    ax.axvspan(x_slab - 0.5 * slab_len, x_slab + 0.5 * slab_len, color="#ffd700", alpha=0.25, label="3-$\\mu$m CdO:In Film")
    ax.set_xlim(pad * dx, L - pad * dx)
    ax.set_ylim(pad * dx, L - pad * dx)
    ax.set_xlabel("$x / \\lambda_0$")
    ax.set_ylabel("$y / \\lambda_0$")
    ax.set_title("A. Pump-Induced Field $\\Delta E_z$ ($\\theta_i = 28^\\circ$)")
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: 2D k-Space Map (k_x < 0) of Pumped Lossy CdO:In Slab (log10 power!)
    ax = axes[1]
    kx_ax = c_7fs_lossy["kx_ax"]
    P_log = np.log10(c_7fs_lossy["P2d"] + 1e-13)
    ax.imshow(P_log.T, extent=[kx_ax[0], kx_ax[-1], kx_ax[0], kx_ax[-1]], origin="lower", cmap="inferno", vmin=-10.5, vmax=-2.0)
    # Draw |k|=1.0 (omega0) and |k|=1.429 (omega2) semicircles in k_x < 0
    ang = np.linspace(0.5 * math.pi, 1.5 * math.pi, 200)
    ax.plot(np.cos(ang), np.sin(ang), "--", color="#ffffff", lw=1.0, alpha=0.75, label="$|\\mathbf{k}| = k_0$ ($\\omega_0$)")
    ax.plot((n1 / n2) * np.cos(ang), (n1 / n2) * np.sin(ang), "-", color="#00e5ff", lw=1.2, alpha=0.9, label="$|\\mathbf{k}| = 1.43 k_0$ ($\\omega_2$)")
    # Mark exact predicted spots
    ky0_n = math.sin(theta)
    kx_tr = -math.sqrt((n1 / n2) ** 2 - ky0_n ** 2)
    ax.plot(kx_tr, +ky0_n, "o", mfc="none", mec="#ffd700", ms=12, mew=1.8, label="Specular Sideband ($+k_y$)")
    ax.plot(kx_tr, -ky0_n, "s", mfc="none", mec="#00ff88", ms=12, mew=1.8, label="Retro Time-Refl ($-k_y$)")
    ax.set_xlim(-2.0, 0.05)
    ax.set_ylim(-1.5, 1.5)
    ax.set_xlabel("$k_x / k_0$  (left-going vacuum)")
    ax.set_ylabel("$k_y / k_0$")
    ax.set_title("B. 2D $k$-Space Separation: Specular vs. Retro")
    ax.legend(fontsize=7.3, loc="lower left")

    # Panel C: Quantitative Bar Comparison (Static Control vs Specular Sideband vs Pure Retro Time-Reflection)
    ax = axes[2]
    labels = [
        "Static\nSpecular\n($\\omega_0, +k_y$)",
        "Time-Gated\nSpecular\n($\\omega_2, +k_y$)",
        "Retro TR\n7fs $\\gamma=0$\n($\\omega_2, -k_y$)",
        "Retro TR\n7fs Lossy\n($\\omega_2, -k_y$)",
        "Retro TR\n9fs Lossy\n($\\omega_2, -k_y$)",
        "Static Ctrl\nNoise Floor\n($\\omega_2, -k_y$)",
    ]
    vals = [
        c_7fs_lossy["R_spec_static"],
        c_7fs_lossy["R_spec_blueshifted"],
        c_7fs_lossless["R_retro_blueshifted"],
        c_7fs_lossy["R_retro_blueshifted"],
        c_9fs_lossy["R_retro_blueshifted"],
        c_ctrl["R_retro_blueshifted"],
    ]
    cols = ["#555555", "#d95f02", "#1f4e79", "#2b8cbe", "#1b7837", "#999999"]
    ax.bar(np.arange(len(labels)), np.maximum(vals, 1e-13), color=cols, width=0.62)
    ax.set_yscale("log")
    ax.axhline(1e-7, color="#b2182b", ls="--", lw=1.4, label="Segal & Segev (2026) $\\sim 10^{-7}$")
    for idx, v in enumerate(vals):
        ax.text(idx, max(v, 1e-13) * 1.5, f"{v:.1e}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Energy Fraction $R_U = U_{\\rm sector} / U_0$")
    ax.set_ylim(1e-12, 0.5)
    ax.set_title("C. Why Oblique Geometry Uncovers $10^{-7}$ TR")
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "plate6_oblique_cdo_slab.png")
    plt.close(fig)

    elapsed = time.time() - t0
    ratio_swamp = c_7fs_lossy["R_spec_blueshifted"] / max(c_7fs_lossy["R_retro_blueshifted"], 1e-18)
    print(
        f"  Exp 6 done in {elapsed:.2f}s | Specular blueshifted (+ky)={c_7fs_lossy['R_spec_blueshifted']:.2e} | "
        f"Retro TR 7fs lossless={c_7fs_lossless['R_retro_blueshifted']:.2e} | "
        f"Retro TR 7fs lossy={c_7fs_lossy['R_retro_blueshifted']:.2e} | "
        f"Retro TR 9fs lossy={c_9fs_lossy['R_retro_blueshifted']:.2e} | "
        f"Static ctrl retro floor={c_ctrl['R_retro_blueshifted']:.2e} | Specular/Retro swamp ratio={ratio_swamp:.1f}x"
    )
    return {
        "elapsed_s": elapsed,
        "theta_deg": theta_deg,
        "slab_len_lam0": slab_len,
        "static_ctrl": {k: c_ctrl[k] for k in ("R_spec_static", "R_spec_blueshifted", "R_retro_blueshifted", "R_retro_static")},
        "pumped_7fs_lossless": {k: c_7fs_lossless[k] for k in ("R_spec_static", "R_spec_blueshifted", "R_retro_blueshifted", "R_retro_static")},
        "pumped_7fs_lossy": {k: c_7fs_lossy[k] for k in ("R_spec_static", "R_spec_blueshifted", "R_retro_blueshifted", "R_retro_static")},
        "pumped_9fs_lossy": {k: c_9fs_lossy[k] for k in ("R_spec_static", "R_spec_blueshifted", "R_retro_blueshifted", "R_retro_static")},
        "specular_to_retro_swamp_ratio_7fs_lossy": ratio_swamp,
    }


# =============================================================================
# Check B: Exact Single-Mode Drude Frozen-Wake Lenz-Law Magnetic Diffusion
# =============================================================================

def run_check_wake_diffusion(device: torch.device) -> Dict[str, Any]:
    print("\n=== Check B: Exact Single-Mode Drude Wake Lenz-Law Diffusion ===")
    dtype = torch.float64
    k0 = 2.0 * math.pi
    eps_inf = 4.0
    omega1 = k0 / 2.0
    omega2 = omega1 * (2.0 / 1.4)
    wp2_sq = eps_inf * (omega2 ** 2 - omega1 ** 2)

    # Single spatial Fourier mode k0:
    #   dH/dt = -k0 * E,  dJ/dt + gamma*J = wp^2 * E,  dD/dt = +k0 * H - J,  E = D / eps_inf
    # Pure frozen wake initial state (or jump from plane wave and project out oscillating modes via 1-cycle average!)
    # Even better: excite via the EXACT instant jump from right-going plane wave at t=0,
    # and apply a low-pass / 2-period moving average (or exact eigenmode projection) to track pure H_s(t)!
    # Actually, on the periodic 3-ODE system (D, H, J) with pure wake initial condition:
    #   E(0) = 0, H(0) = 1.0, J(0) = k0 * H(0)  (exact frozen magnetostatic grating!)
    # Check how it decays in leapfrog FDTD!
    gamma_ratios = [0.0, 0.02, 0.05, 0.10, 0.20]
    dt = 0.002
    n_steps = 8000  # T = 16.0

    rows = []
    for gr in gamma_ratios:
        g = gr * omega1
        # Exact cubic root
        x = g * k0**2 / (k0**2 + wp2_sq)
        for _ in range(40):
            fv = -eps_inf*x**3 + eps_inf*g*x**2 - (k0**2 + wp2_sq)*x + k0**2*g
            df = -3*eps_inf*x**2 + 2*eps_inf*g*x - (k0**2 + wp2_sq)
            x -= fv / df
        gamma_exact = x

        c1 = (1.0 - 0.5 * g * dt) / (1.0 + 0.5 * g * dt)
        c2 = dt / (1.0 + 0.5 * g * dt)
        D = 0.0
        H = 1.0
        J = k0 * 1.0
        ts = []
        hs = []
        for s in range(n_steps):
            t = s * dt
            E = D / eps_inf
            H = H - dt * k0 * E
            J = c1 * J + c2 * wp2_sq * E
            D = D + dt * (k0 * H - J)
            if s >= 1000 and s % 40 == 0:
                ts.append(t)
                hs.append(abs(H))
        ts_np = np.array(ts)
        hs_np = np.array(hs)
        rate_fdtd = 0.0 if gr == 0.0 else float(-np.polyfit(ts_np, np.log(hs_np), 1)[0])
        rel_err = abs(rate_fdtd - gamma_exact) / max(gamma_exact, 1e-12) if gr > 0 else 0.0
        rows.append({
            "gamma_over_omega1": gr,
            "Gamma_wake_fdtd": rate_fdtd,
            "Gamma_wake_exact_cubic": gamma_exact,
            "naive_gamma": g,
            "lenz_slowing_ratio": rate_fdtd / max(g, 1e-12) if gr > 0 else float("nan"),
            "rel_err": rel_err,
        })
        print(f"  gamma/w1={gr:.2f}: FDTD={rate_fdtd:.6f} | exact={gamma_exact:.6f} | rel_err={rel_err:.2e} | ratio/gamma={rows[-1]['lenz_slowing_ratio']:.4f}")
    return {"rows": rows, "max_rel_err": max(r["rel_err"] for r in rows)}


# =============================================================================
# Check C: 16x Zero-Padded Smooth Double Time-Slit Spectroscopy (Plate 5B/C)
# =============================================================================

def run_check_double_slit_smooth(out_dir: Path, device: torch.device) -> Dict[str, Any]:
    print("\n=== Check C: 16x Zero-Padded Smooth Double Time-Slit Spectroscopy ===")
    dtype = torch.float64
    lam1 = 1.0
    k0 = 2.0 * math.pi / lam1
    n1 = 2.0
    eps1 = n1 * n1
    omega1 = k0 / n1
    T1 = 2.0 * math.pi / omega1

    dx = lam1 / 64
    dt = 0.42 * dx
    nx = 8192
    L = nx * dx
    sigma_ds = 1.4 * lam1
    x0 = 0.42 * L
    t_s1 = 5.0 * T1
    x_s1 = x0 + (1.0 / n1) * t_s1
    idx_probe_b = max(96, int(round((x_s1 - 4.5 * sigma_ds) / dx)))
    idx_probe_f = min(nx - 96, int(round((x_s1 + 8.0 * sigma_ds) / dx)))
    n_steps = int(round((t_s1 + 6.0 * T1 + 14.0 * sigma_ds * n1) / dt))

    slit_delays = [3.0 * T1, 6.0 * T1]
    delays_t = torch.tensor(slit_delays, device=device, dtype=dtype).view(-1, 1)
    sig_slit = 0.12 * T1
    deps_slit = -1.6

    x_e = torch.arange(nx, device=device, dtype=dtype) * dx
    x_h = (torch.arange(nx, device=device, dtype=dtype) + 0.5) * dx
    v_g = 1.0 / n1
    D0 = eps1 * torch.exp(-0.5 * ((x_e - x0) / sigma_ds) ** 2) * torch.cos(k0 * (x_e - x0))
    t_h = -0.5 * dt
    H0 = -(k0 / omega1) * torch.exp(-0.5 * ((x_h - x0 - v_g * t_h) / sigma_ds) ** 2) * torch.cos(k0 * (x_h - x0) - omega1 * t_h)
    D = D0.unsqueeze(0).expand(2, nx).clone()
    H = H0.unsqueeze(0).expand(2, nx).clone()
    pad = 256
    s = torch.zeros(nx, device=device, dtype=dtype)
    ramp = torch.linspace(0.0, 1.0, pad, device=device, dtype=dtype) ** 3 * 4.0
    s[:pad] = torch.flip(ramp, dims=[0])
    s[-pad:] = ramp
    damp = torch.exp(-s.unsqueeze(0) * dt)
    inv_dx = 1.0 / dx

    probe_b = torch.zeros((2, n_steps), device=device, dtype=dtype)
    probe_f = torch.zeros((2, n_steps), device=device, dtype=dtype)
    for step in range(n_steps):
        t = step * dt
        p1 = math.exp(-0.5 * ((t - t_s1) / sig_slit) ** 2)
        p2 = torch.exp(-0.5 * ((t - (t_s1 + delays_t)) / sig_slit) ** 2)
        eps_now = eps1 + deps_slit * (p1 + p2)
        E = D / eps_now
        H = (H + dt * (torch.roll(E, shifts=-1, dims=-1) - E) * inv_dx) * damp
        D = (D + dt * (H - torch.roll(H, shifts=1, dims=-1)) * inv_dx) * damp
        probe_b[:, step] = E[:, idx_probe_b]
        probe_f[:, step] = E[:, idx_probe_f]

    step_mask_b = int(round((t_s1 + 0.2 * T1) / dt))
    n_sig = n_steps - step_mask_b
    n_fft = 16 * (1 << (n_sig - 1).bit_length())  # 16x zero-padded smooth spectrum!
    freqs = np.fft.rfftfreq(n_fft, d=dt) * 2.0 * math.pi
    w_norm = freqs / omega1

    out_slits = []
    for i, dT in enumerate(slit_delays):
        sb = probe_b[i, step_mask_b:].detach().cpu().numpy()
        sf = probe_f[i, step_mask_b:].detach().cpu().numpy()
        spec_b = np.abs(np.fft.rfft(sb, n=n_fft)) ** 2
        spec_f = np.abs(np.fft.rfft(sf, n=n_fft)) ** 2
        spec_b /= (spec_b.max() + 1e-30)
        spec_f /= (spec_f.max() + 1e-30)

        band = (w_norm >= 0.65) & (w_norm <= 1.35)
        wb = w_norm[band]
        s_b = spec_b[band]
        s_f = spec_f[band]
        peaks = [j for j in range(1, len(s_b) - 1) if s_b[j] > s_b[j - 1] and s_b[j] > s_b[j + 1] and s_b[j] > 0.04]
        troughs = [j for j in range(1, len(s_b) - 1) if s_b[j] < s_b[j - 1] and s_b[j] < s_b[j + 1] and wb[j] > 0.80 and wb[j] < 1.20]
        # Note: measure spacing of the central fringes AND also check the Gaussian-envelope-normalized interference fringes s_b / (s_f + 1e-6)!
        ratio_int = s_b / np.maximum(s_f, 1e-4)
        mask_env = s_f > 0.06
        wb_e = wb[mask_env]
        r_e = ratio_int[mask_env]
        p_norm = [j for j in range(1, len(r_e) - 1) if r_e[j] > r_e[j - 1] and r_e[j] > r_e[j + 1] and r_e[j] > 0.3 * r_e.max()]
        obs_dw_raw = float(np.mean(np.diff(wb[peaks]))) if len(peaks) >= 2 else float("nan")
        obs_dw_deconv = float(np.mean(np.diff(wb_e[p_norm]))) if len(p_norm) >= 2 else float("nan")
        pred_2dT = 1.0 / (2.0 * (dT / T1))
        vis = float((s_b[peaks].max() - s_b[troughs].min()) / (s_b[peaks].max() + s_b[troughs].min())) if (peaks and troughs) else float("nan")
        print(f"  dT={dT/T1:.0f}T1: raw dw={obs_dw_raw:.4f} | env-deconv dw={obs_dw_deconv:.4f} | pred 1/(2*dT/T1)={pred_2dT:.4f} | vis={vis:.4f}")
        out_slits.append({
            "delay_over_T1": dT / T1,
            "obs_dw_raw": obs_dw_raw,
            "obs_dw_deconv": obs_dw_deconv,
            "pred_2dT": pred_2dT,
            "visibility": vis,
            "w_band": wb[::4].tolist(),
            "spec_b_band": s_b[::4].tolist(),
            "spec_f_band": s_f[::4].tolist(),
        })
    return {"slits": out_slits}


def main():
    out_dir = Path("/content/chronomirror_followup")
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Follow-up] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    t_all = time.time()
    exp6 = run_exp6_oblique_slab(out_dir, device)
    wake = run_check_wake_diffusion(device)
    slit = run_check_double_slit_smooth(out_dir, device)

    payload = {
        "elapsed_s": time.time() - t_all,
        "exp6_oblique_slab": exp6,
        "check_wake_diffusion": wake,
        "check_double_slit_smooth": {
            "slits_summary": [{k: v for k, v in s.items() if k not in ("w_band", "spec_b_band", "spec_f_band")} for s in slit["slits"]]
        },
    }
    with open(out_dir / "results" / "followup_summary.json", "w") as f:
        json.dump(payload, f, indent=2)
    with open(out_dir / "results" / "exp5_smooth_spectra.json", "w") as f:
        json.dump(slit["slits"], f)

    tar_path = Path("/content/chronomirror_followup.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(out_dir / "results", arcname="results")
        tf.add(out_dir / "figures", arcname="figures")
    print(f"\n[Follow-up] DONE in {payload['elapsed_s']:.2f}s | archive={tar_path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
