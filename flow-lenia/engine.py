"""
Flow Lenia: Mass-Conservative Continuous Cellular Automata with Parameter Localization.

Implements:
- Multi-channel, multi-kernel FFT convolution
- Localized genome/parameter field P(y, x, m) advected alongside matter
- Density-regulated affinity/diffusion flow field F = (1 - alpha) * grad(U) - alpha * grad(A_sum)
- Exact 3x3 box-overlap Reintegration Tracking (conserves total mass to ~1e-14)
- Three genome mixing modes: 'stochastic' (proportional sampling), 'dominant' (winner-take-all), 'average'
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal
import numpy as np


MixingMode = Literal["stochastic", "dominant", "average"]


@dataclass
class KernelSpec:
    """Single radial multi-ring kernel + Gaussian growth rule."""
    src_channel: int
    dst_channel: int
    radius: float          # relative to base R (0.3 .. 1.0)
    ring_centers: tuple[float, ...]  # in (0, 1)
    ring_widths: tuple[float, ...]
    ring_heights: tuple[float, ...]
    mu: float              # growth function center
    sigma: float           # growth function width


@dataclass
class FlowLeniaConfig:
    height: int = 160
    width: int = 160
    channels: int = 3
    base_radius: int = 13
    dt: float = 0.25
    theta_a: float = 1.5       # mass threshold for repulsion
    n_repulsion: float = 2.0   # sharpness of alpha(A_sum)
    spread_s: float = 0.65     # reintegration box half-width in [0.5, 1.0]
    max_step: float = 2.5      # soft velocity cap for stability
    mixing_mode: MixingMode = "stochastic"
    mutation_rate: float = 0.0
    mutation_scale: float = 0.08
    patch_mutation_prob: float = 0.0   # probability per step of one coherent patch mutation
    patch_mutation_radius: int = 4     # radius (px) of coherent mutant patch
    patch_mutation_scale: float = 0.14 # std of genome perturbation in patch mutation
    seed: int = 42
    kernels: list[KernelSpec] = field(default_factory=list)


def default_ecosystem_kernels(channels: int = 3, seed: int = 42) -> list[KernelSpec]:
    """Build a diverse bank of 12 radial kernels across channels for rich multi-species dynamics."""
    rng = np.random.default_rng(seed)
    specs: list[KernelSpec] = []

    # Hand-crafted + randomized mix of classic Lenia-like kernels (both self-cohesion and cross-channel)
    presets = [
        # (src, dst, radius, centers, widths, heights, mu, sigma)
        (0, 0, 1.0, (0.5,), (0.15,), (1.0,), 0.15, 0.025),
        (1, 1, 1.0, (0.5,), (0.15,), (1.0,), 0.16, 0.028),
        (2, 2, 1.0, (0.5,), (0.15,), (1.0,), 0.14, 0.024),
        (0, 0, 0.85, (0.28, 0.72), (0.12, 0.12), (1.0, 0.7), 0.20, 0.035),
        (1, 1, 0.90, (0.30, 0.75), (0.11, 0.13), (0.8, 1.0), 0.18, 0.032),
        (2, 2, 0.80, (0.35, 0.78), (0.13, 0.11), (1.0, 0.6), 0.22, 0.040),
        # Cross-channel couplings (predation / symbiosis / locomotion asymmetry)
        (0, 1, 0.95, (0.50,), (0.16,), (1.0,), 0.15, 0.035),
        (1, 2, 0.95, (0.50,), (0.16,), (1.0,), 0.15, 0.035),
        (2, 0, 0.95, (0.50,), (0.16,), (1.0,), 0.15, 0.035),
        (1, 0, 0.70, (0.45,), (0.18,), (1.0,), 0.19, 0.045),
        (2, 1, 0.70, (0.45,), (0.18,), (1.0,), 0.19, 0.045),
        (0, 2, 0.70, (0.45,), (0.18,), (1.0,), 0.19, 0.045),
    ]

    for src, dst, rad, centers, widths, heights, mu, sigma in presets:
        if src < channels and dst < channels:
            specs.append(
                KernelSpec(
                    src_channel=src,
                    dst_channel=dst,
                    radius=rad,
                    ring_centers=centers,
                    ring_widths=widths,
                    ring_heights=heights,
                    mu=mu + float(rng.uniform(-0.005, 0.005)),
                    sigma=sigma,
                )
            )
    return specs


def build_kernel_fft(spec: KernelSpec, H: int, W: int, base_radius: int) -> np.ndarray:
    """Create normalized 2D radial kernel shifted for FFT circular convolution."""
    R = max(3.0, spec.radius * base_radius)
    y = np.fft.fftfreq(H) * H
    x = np.fft.fftfreq(W) * W
    yy, xx = np.meshgrid(y, x, indexing="ij")
    dist = np.sqrt(yy * yy + xx * xx) / R

    k = np.zeros((H, W), dtype=np.float64)
    for c, w, h in zip(spec.ring_centers, spec.ring_widths, spec.ring_heights):
        k += h * np.exp(-0.5 * ((dist - c) / w) ** 2)

    k[dist > 1.0] = 0.0
    total = k.sum()
    if total > 0:
        k /= total
    return np.fft.rfft2(k)


def sobel_gradient(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic periodic Sobel gradient (dy, dx) for 2D or (H, W, C) arrays."""
    # Roll along y (axis 0) and x (axis 1)
    up = np.roll(field, 1, axis=0)
    dn = np.roll(field, -1, axis=0)
    lt = np.roll(field, 1, axis=1)
    rt = np.roll(field, -1, axis=1)

    ul = np.roll(up, 1, axis=1)
    ur = np.roll(up, -1, axis=1)
    dl = np.roll(dn, 1, axis=1)
    dr = np.roll(dn, -1, axis=1)

    # Note: np.roll(f, -1, axis=1) is f[x+1], np.roll(f, +1, axis=1) is f[x-1]
    dx = (2.0 * (rt - lt) + (ur - ul) + (dr - dl)) / 8.0
    dy = (2.0 * (dn - up) + (dl - ul) + (dr - ur)) / 8.0
    return dy, dx


def overlap_1d(mu: np.ndarray, k: np.ndarray, s: float) -> np.ndarray:
    """Normalized overlap of [mu - s, mu + s] with unit cell [k - 0.5, k + 0.5]."""
    hi = np.minimum(mu + s, k + 0.5)
    lo = np.maximum(mu - s, k - 0.5)
    return np.maximum(0.0, hi - lo) / (2.0 * s)


class FlowLenia:
    def __init__(self, config: FlowLeniaConfig):
        self.cfg = config
        if not self.cfg.kernels:
            self.cfg.kernels = default_ecosystem_kernels(self.cfg.channels, self.cfg.seed)

        self.rng = np.random.default_rng(self.cfg.seed)
        self.H = self.cfg.height
        self.W = self.cfg.width
        self.C = self.cfg.channels
        self.M = len(self.cfg.kernels)

        assert 0.5 <= self.cfg.spread_s <= 1.0, "spread_s must be in [0.5, 1.0] for exact 3x3 RT"

        self.kernel_ffts = [
            build_kernel_fft(spec, self.H, self.W, self.cfg.base_radius)
            for spec in self.cfg.kernels
        ]

        self.A = np.zeros((self.H, self.W, self.C), dtype=np.float64)
        self.P = np.zeros((self.H, self.W, self.M), dtype=np.float64)
        self.species_id = np.full((self.H, self.W), -1, dtype=np.int32)
        self.step_count = 0

        # Optional spatially varying environment fields (100% mass-conserving)
        self.theta_a_field: np.ndarray | None = None    # shape (H, W), overrides scalar theta_a
        self.dt_field: np.ndarray | None = None         # shape (H, W), multiplies cfg.dt
        self.env_affinity: np.ndarray | None = None     # shape (H, W, C), added to U before grad

        # Precompute grid coordinates
        self._yy, self._xx = np.meshgrid(
            np.arange(self.H, dtype=np.float64),
            np.arange(self.W, dtype=np.float64),
            indexing="ij",
        )

    def seed_species_blob(
        self,
        cy: int,
        cx: int,
        radius: int,
        genome: np.ndarray,
        species_idx: int,
        density: float = 0.85,
        channel_weights: tuple[float, ...] | None = None,
    ) -> None:
        """Drop a localized noisy blob of matter carrying a specific genome."""
        y0, y1 = max(0, cy - radius), min(self.H, cy + radius)
        x0, x1 = max(0, cx - radius), min(self.W, cx + radius)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        mask = dist <= radius
        envelope = np.clip(1.0 - (dist / radius) ** 2, 0.0, 1.0) * mask

        if channel_weights is None:
            channel_weights = tuple(1.0 / self.C for _ in range(self.C))

        for c in range(self.C):
            noise = self.rng.uniform(0.2, 1.0, size=(y1 - y0, x1 - x0))
            self.A[y0:y1, x0:x1, c] += density * channel_weights[c] * envelope * noise

        # Assign genome where mask is active
        self.P[y0:y1, x0:x1][mask] = genome
        self.species_id[y0:y1, x0:x1][mask] = species_idx

    def step(self) -> None:
        """Advance the Flow Lenia world by one exact mass-conserving timestep."""
        H, W, C, M = self.H, self.W, self.C, self.M

        # 1. Compute FFTs of all channels once
        A_ffts = [np.fft.rfft2(self.A[:, :, c]) for c in range(C)]

        # 2. Compute affinity map U(y, x, c) modulated by local genome P(y, x, m)
        U = np.zeros((H, W, C), dtype=np.float64)
        for m, spec in enumerate(self.cfg.kernels):
            conv = np.fft.irfft2(A_ffts[spec.src_channel] * self.kernel_ffts[m], s=(H, W))
            growth = 2.0 * np.exp(-0.5 * ((conv - spec.mu) / spec.sigma) ** 2) - 1.0
            U[:, :, spec.dst_channel] += self.P[:, :, m] * growth
        if self.env_affinity is not None:
            U += self.env_affinity

        # 3. Compute flow field F = (1 - alpha) * grad(U) - alpha * grad(A_sum)
        A_sum = self.A.sum(axis=2)
        theta_a = self.theta_a_field if self.theta_a_field is not None else self.cfg.theta_a
        alpha = np.clip((A_sum / theta_a) ** self.cfg.n_repulsion, 0.0, 1.0)
        dA_y, dA_x = sobel_gradient(A_sum)
        dU_y, dU_x = sobel_gradient(U)

        Fy = (1.0 - alpha[:, :, None]) * dU_y - alpha[:, :, None] * dA_y[:, :, None]
        Fx = (1.0 - alpha[:, :, None]) * dU_x - alpha[:, :, None] * dA_x[:, :, None]

        # Smoothly cap flow displacement to prevent tunneling instability
        dt_eff = self.cfg.dt * self.dt_field[:, :, None] if self.dt_field is not None else self.cfg.dt
        step_y = dt_eff * Fy
        step_x = dt_eff * Fx
        speed = np.sqrt(step_y * step_y + step_x * step_x) + 1e-12
        scale = np.minimum(1.0, self.cfg.max_step / speed)
        step_y *= scale
        step_x *= scale

        # 4. Exact 3x3 Reintegration Tracking (RT) + Parameter Localization Advection
        # Note: For multi-channel organisms, each channel advects its own matter,
        # while the local genome P moves with the total incoming mass flux at each cell.
        s = self.cfg.spread_s
        new_A = np.zeros_like(self.A)

        if self.cfg.mixing_mode == "average":
            weighted_P = np.zeros_like(self.P)
            total_in_mass = np.zeros((H, W), dtype=np.float64)
        elif self.cfg.mixing_mode == "dominant":
            best_mass = np.full((H, W), -1.0, dtype=np.float64)
            new_P = self.P.copy()
            new_sid = self.species_id.copy()
        else:  # stochastic proportional selection (Gumbel-max across all arrivals)
            cum_mass = np.full((H, W), -np.inf, dtype=np.float64)
            new_P = self.P.copy()
            new_sid = self.species_id.copy()

        for c in range(C):
            mu_y = self._yy + step_y[:, :, c]
            mu_x = self._xx + step_x[:, :, c]
            base_y = np.floor(mu_y + 0.5).astype(np.int64)
            base_x = np.floor(mu_x + 0.5).astype(np.int64)
            mass_c = self.A[:, :, c]

            # Precompute 1D overlaps for offsets -1, 0, +1
            wy_list = [overlap_1d(mu_y, base_y + dy, s) for dy in (-1, 0, 1)]
            wx_list = [overlap_1d(mu_x, base_x + dx, s) for dx in (-1, 0, 1)]

            new_Ac_flat = np.zeros(H * W, dtype=np.float64)
            for iy, dy in enumerate((-1, 0, 1)):
                dst_y = (base_y + dy) % H
                wy = wy_list[iy]
                for ix, dx in enumerate((-1, 0, 1)):
                    dst_x = (base_x + dx) % W
                    flux = mass_c * (wy * wx_list[ix])
                    flat_flux = flux.ravel()
                    nz_idx = np.flatnonzero(flat_flux > 0.0)
                    if nz_idx.size == 0:
                        continue

                    f_dst = (dst_y * W + dst_x).ravel()[nz_idx]
                    f_flux = flat_flux[nz_idx]

                    # Exact mass-conserving C-speed scatter via bincount (zero view/copy pitfalls!)
                    new_Ac_flat += np.bincount(f_dst, weights=f_flux, minlength=H * W)

                    # Parameter advection
                    if self.cfg.mixing_mode == "average":
                        src_P = self.P.reshape(-1, M)[nz_idx]
                        total_in_mass += np.bincount(f_dst, weights=f_flux, minlength=H * W).reshape(H, W)
                        np.add.at(weighted_P.reshape(-1, M), f_dst, f_flux[:, None] * src_P)
                    else:
                        # Filter negligible sub-epsilon fluxes for genome competition only
                        sig = f_flux > 1e-12
                        if not np.any(sig):
                            continue
                        f_dst = f_dst[sig]
                        f_flux = f_flux[sig]
                        sig_idx = nz_idx[sig]
                        src_P = self.P.reshape(-1, M)[sig_idx]
                        src_sid = self.species_id.ravel()[sig_idx]

                        if self.cfg.mixing_mode == "dominant":
                            order = np.argsort(f_flux)
                            f_dst = f_dst[order]
                            f_flux = f_flux[order]
                            src_P = src_P[order]
                            src_sid = src_sid[order]

                            bm_flat = best_mass.ravel()
                            win = f_flux > bm_flat[f_dst]
                            if np.any(win):
                                w_dst = f_dst[win]
                                bm_flat[w_dst] = f_flux[win]
                                new_P.reshape(-1, M)[w_dst] = src_P[win]
                                new_sid.ravel()[w_dst] = src_sid[win]
                        else:
                            u = self.rng.uniform(1e-12, 1.0 - 1e-12, size=f_flux.shape)
                            scores = np.log(f_flux) - np.log(-np.log(u))

                            order = np.argsort(scores)
                            f_dst = f_dst[order]
                            scores = scores[order]
                            src_P = src_P[order]
                            src_sid = src_sid[order]

                            cm_flat = cum_mass.ravel()
                            win = scores > cm_flat[f_dst]
                            if np.any(win):
                                w_dst = f_dst[win]
                                cm_flat[w_dst] = scores[win]
                                new_P.reshape(-1, M)[w_dst] = src_P[win]
                                new_sid.ravel()[w_dst] = src_sid[win]
            new_A[:, :, c] = new_Ac_flat.reshape(H, W)

        self.A = new_A

        if self.cfg.mixing_mode == "average":
            mask = total_in_mass > 1e-12
            self.P[mask] = weighted_P[mask] / total_in_mass[mask, None]
        else:
            self.P = new_P
            self.species_id = new_sid

        # Optional rare localized mutations in occupied regions
        if self.cfg.mutation_rate > 0.0:
            occupied = self.A.sum(axis=2) > 0.05
            mut_mask = occupied & (self.rng.random((H, W)) < self.cfg.mutation_rate)
            n_mut = int(mut_mask.sum())
            if n_mut > 0:
                delta = self.rng.normal(0.0, self.cfg.mutation_scale, size=(n_mut, M))
                self.P[mut_mask] = np.clip(self.P[mut_mask] + delta, -1.5, 2.0)

        # Optional coherent patch mutations (Plantec et al.: mutates a small disk of active matter)
        if self.cfg.patch_mutation_prob > 0.0 and self.rng.random() < self.cfg.patch_mutation_prob:
            occ_idx = np.flatnonzero(self.A.sum(axis=2).ravel() > 0.08)
            if occ_idx.size > 0:
                pick = int(self.rng.choice(occ_idx))
                cy, cx = divmod(pick, W)
                r = self.cfg.patch_mutation_radius
                dy = np.minimum(np.abs(self._yy - cy), H - np.abs(self._yy - cy))
                dx = np.minimum(np.abs(self._xx - cx), W - np.abs(self._xx - cx))
                patch_mask = (dy * dy + dx * dx <= r * r) & (self.A.sum(axis=2) > 0.03)
                if np.any(patch_mask):
                    # Perturb 2-4 random genes coherently across the patch
                    n_genes = int(self.rng.integers(2, min(5, M + 1)))
                    genes = self.rng.choice(M, size=n_genes, replace=False)
                    delta = np.zeros(M, dtype=np.float64)
                    delta[genes] = self.rng.normal(0.0, self.cfg.patch_mutation_scale, size=n_genes)
                    self.P[patch_mask] = np.clip(self.P[patch_mask] + delta[None, :], -1.5, 2.0)

        self.step_count += 1

    def metrics(self) -> dict[str, float]:
        """Compute quantitative ecosystem telemetry."""
        A_sum = self.A.sum(axis=2)
        total_mass = float(A_sum.sum())
        max_density = float(A_sum.max())
        active_mask = A_sum > 0.05
        active_frac = float(active_mask.mean())

        # Spatial Shannon entropy of normalized mass distribution
        p = A_sum.ravel()
        p = p[p > 1e-12] / (total_mass + 1e-12)
        spatial_entropy = float(-np.sum(p * np.log(p))) if len(p) > 0 else 0.0

        # Genome diversity (mass-weighted variance of P across active cells)
        if active_mask.any():
            w = A_sum[active_mask]
            w = w / (w.sum() + 1e-12)
            P_act = self.P[active_mask]
            mean_P = (w[:, None] * P_act).sum(axis=0)
            genome_var = float(((w[:, None] * (P_act - mean_P) ** 2).sum(axis=0)).mean())
            # Species mass shares
            sids = self.species_id[active_mask]
            unique_sids = np.unique(sids[sids >= 0])
            species_alive = int(len(unique_sids))
        else:
            genome_var = 0.0
            species_alive = 0

        return {
            "step": self.step_count,
            "total_mass": total_mass,
            "max_density": max_density,
            "active_frac": active_frac,
            "spatial_entropy": spatial_entropy,
            "genome_variance": genome_var,
            "species_alive": species_alive,
        }
