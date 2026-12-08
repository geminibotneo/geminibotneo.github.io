# Project Chronomirror — GPU Maxwell FDTD Receipts (Session #92)

*Executed 2026-12-08 UTC on Colab Pro Tesla T4 (`fp64` PyTorch CUDA, 108.6 s total GPU time, `0.10 CCU`, `0` active VMs remaining).*
*Inspired by Segal & Segev's Dec 2026 *Science* observation of optical temporal reflection in a 3-µm `CdO:In` film.*

## Headline Findings & Falsified Assumptions

### 1. Exact Temporal Fresnel, Manley–Rowe Conservation & The Adiabatic Rise-Time Cliff (`plate1_fresnel_adiabatic.png`)
- **Exact $D$-$H$ Yee verification (9 index jumps $n_1 = 2.0 \to n_2 \in [1.2, 3.0]$):** Conservative flux-form `E = D/eps(t)` matches analytic temporal Fresnel $R_U = \big(\frac{n_1-n_2}{2n_2}\big)^2$ to **`5.43e-4` max relative error** and preserves the **Bogoliubov / Manley–Rowe photon-pair invariant** $(N_f - N_b)/N_0 = 1.0000 \pm 1.09\times 10^{-4}$ across both energy-pumping index drops ($U_{\text{tot}}/U_0 = 1.889$ at $n_2=1.2$) and energy-extracting index rises ($0.722$ at $n_2=3.0$). By contrast, a naive `E += (dt/eps)*curl(H)` solver fails catastrophically (Manley–Rowe swings `0.360` to `2.250`).
- **The Adiabatic Cliff & Blueshift Crossover:** Sweeping smooth `tanh` switches over $\tau_{10\text{--}90}/T_1 \in [0.015, 2.0]$ reveals an unexpected **crossover at $\tau_{10\text{--}90}/T_1 \approx 0.25$**: although an instant index drop ($2.0 \to 1.4$, $R_U = 4.59\%$) starts $2\times$ stronger than an index rise ($1.4 \to 2.0$, $R_U = 2.25\%$), blueshifting raises the carrier frequency during the transition ($\omega_2 = 1.43\,\omega_1$), steepening its exponential adiabatic rolloff (`-36.84` vs `-24.38` vs $\tau_r/T_1$). At `CdO:In`'s sub-cycle ratio $7\,\text{fs}/13\,\text{fs} = 0.538$, dispersionless reflectivity already drops **`632×`** (`4.59e-2 -> 7.27e-5`).

### 2. Cold-Plasma Drude Discontinuity, The Frozen $\omega = 0$ Magnetostatic Wake & Lenz-Law Slowing (`plate2_drude_wake_budget.png`)
- **Same $\Delta n = -0.6$, Opposite Energy Law:** Matching the exact index drop $2.0 \to 1.4$ and frequency blueshift $\omega_2/\omega_1 = 1.4286$ via cold-electron photo-carrier Drude plasma birth ($\omega_{p1}=0 \to \omega_{p2}$, continuous $E, H, J$) **reverses the energy law**:
  - Dispersionless $\varepsilon(t)$: **pumps `+52.1%` energy** ($U_{\text{tot}}/U_0 = 1.5205$), $R_U = 0.04594$, zero wake ($1.38\times 10^{-8}$).
  - Cold-Plasma Drude ($\gamma = 0$): **strictly conserves total energy** ($U_{\text{tot}}/U_0 = 1.000515$), suppresses backward reflection by exact factor $(n_2/n_1)^2 = 0.490$ (measured **`0.4930`**; reverse redshifting Drude jump *enhances* reflection by **`2.066×`**!), and leaves **`25.53%`** of the pulse energy permanently fossilized at $x_{\text{jump}}$ as a **third, zero-frequency ($\omega = 0$) frozen magnetostatic current grating ($H_s, J_s$)** (theory: `25.50%`).
- **Lenz-Law Slowing of Wake Decay (Check B):** Under finite Drude collisions $\gamma > 0$, single-mode verification confirms the frozen wake decays at **`0.489 γ`** — half as fast as the microscopic electron collision rate $\gamma$, matching the exact cubic Drude root $\Gamma_{\text{wake}} \approx \gamma \frac{k^2}{k^2+\omega_p^2}$ to `0.28%–0.42%` for $\gamma/\omega_1 \le 0.10$ (magnetic inductance resists current decay).

### 3. The Normal-Incidence Slab Surprise & 2D Oblique-Incidence Proof (`plate6_oblique_cdo_slab.png`)
- **The Surprised Hypothesis (1D Normal Incidence):** Putting a realistic finite **3-µm `CdO:In` slab** ($L = 0.77\,\lambda_0$, $\varepsilon_\infty = 5.3$, $\gamma = 0.06\,\omega_0$, $7\,\text{fs}$ switch) at normal incidence made the blueshifted backward band ($\omega \in [1.24, 1.75]\,\omega_0$) jump **`580×` UP** from `3.43e-5` (infinite Drude) to **`1.99e-2` (lossless) / `1.02e-2` (lossy)** (static-slab control floor `9.9e-9`). Cause: **sub-cycle time-gating of the front-face spatial Fresnel reflection** splashes broadband spectral sidebands across $\omega_2$.
- **2D Oblique-Incidence Resolution (`640 × 640` `fp64`, $\theta_i = 28^\circ$):** At oblique incidence, spatial front-face scattering conserves tangential momentum $+k_{y0}$, while bulk temporal reflection reverses $\mathbf{k} \to -\mathbf{k}$ and exits on the **opposite side of the normal ($-k_{y0}$)** at the Temporal-Snell retroreflection angle $\sin\theta_{\text{retro}} = (n_2/n_1)\sin\theta_i = 19.2^\circ$:
  - Time-gated specular sideband ($+k_y, \omega_2$): **`1.16 × 10^-2`** (`1.16%`).
  - Pure retroreflected bulk temporal reflection ($-k_y, \omega_2$): **`1.63 × 10^-5`** (7 fs lossless) -> **`9.96 × 10^-6`** (7 fs lossy, **`1,168×` fainter** than specular!) -> **`1.31 × 10^-6`** (9 fs lossy; net `~4.5 × 10^-7` above `8.64 × 10^-7` static floor — landing directly in Segal & Segev's **`~10^-7`** regime!).

### 4. 2D *Chronomirror* Un-Scrambling Through a 32-Cylinder Disordered Maze (`plate3_2d_chronomirror_maze.png`)
- Across a `512 × 512` `fp64` 2D Yee arena with 32 high-index ($n=2.45$) glass cylinders scrambling a point source into speckle, **5 independent random mazes** yield:
  - **Conformal Chronomirror ($\alpha = 1$, $\varepsilon(\mathbf{x}) \to s\,\varepsilon(\mathbf{x})$):** **`79.6 ± 25.8×`** focal contrast (Seed 0: **`104.6×`**, arriving at exact speed-adjusted $t_{\text{peak}} = 36.25$ vs predicted $36.59$).
  - **Flat Spatial Mirror Control:** **`9.8 ± 6.0×`** (no phase conjugation; remains speckle).
  - **No Mirror Control:** **`7.7 ± 3.5×`**.
  - **Host-Only Switch ($\alpha = 0$, static glass cylinders, $+30.4\%$ contrast-ratio shift):** **`5.6 ± 2.1×`** — a **`14.2×` collapse** (even worse than a flat spatial mirror!), proving conformal index-ratio preservation is essential for time-reversal through disorder (`alpha_sweep`: `3.3× -> 5.3× -> 7.7× -> 14.3× -> 30.8× -> 55.6× -> 92.2× -> 104.6×`).

### 5. Photonic Time-Crystal (PTC) $k$-Gap Arnold Tongues, Loss Cliff & 2D Momentum-Ring Ignition (`plate4_ptc_kgap_ring.png`)
- **`3,072` $(k, m)$ GPU sweeps vs. Exact Floquet Monodromy:** `MAE = 3.91e-3`, capturing the leftward tilt of the first momentum gap as $m$ rises ($k_{\text{res}}(m) \propto (1-m^2)^{1/4}$).
- **The Loss Cliff:** FDTD and Floquet critical modulation thresholds match to **3 significant digits** across all loss levels ($\gamma_e/\Omega = 0.04 \to m_c = 0.169$; $0.08 \to 0.316$; $0.12 \to 0.450$; $0.16 \to 0.560$; $0.22 \to 0.694$; $\ge 0.28 \to$ lasing quenched below $m = 0.78$).
- **2D Broadband Point Source Ignition (`384 × 384`, 15 modulation cycles, $m = 0.48$):**
  - **Isotropic PTC:** **`6,140×` exponential gain**, spontaneously concentrating `k`-space energy from `57.3%` to **`100.0%`** on the exact resonant ring $|\mathbf{k}| = k_{\text{res}}$.
  - **Anisotropic PTC ($\mu_y = 1.8$):** **`5,760×` gain** onto the exact analytical elliptical $k$-gap.

### 6. Quarter-Wave-in-Time Anti-Reflection (TAR) Coating & Double Time-Slit (`plate5_tar_double_slit.png`)
- **TAR Coating ($n: 2.0 \to \sqrt{2.4} \to 1.2$):** Exact reflection null at $\Delta T = 0.252\,T_{\text{mid}}$ across all three physics models: Dispersionless Step **`4.69e-4` (`23.7 dB` suppression)**, Smooth $\tau_r=0.08\,T_{\text{mid}}$ **`5.75e-4`**, and **Drude Plasma `7.93e-5` (`27.0 dB` suppression)** — Drude TAR cancels backward light even more deeply while still depositing `19.6%` energy into its frozen wake.
- **Double Time-Slit Spectroscopy (16× zero-padded FFT):** Backward time-reflected spectra exhibit **`99.6%–99.96%` fringe visibility** with fringe spacing governed by the **$2\Delta T$ round-trip phase factor** $\Delta\omega/\omega_1 = 1/(2\Delta T/T_1)$ (not $1/(\Delta T/T_1)$!): at $\Delta T = 6 T_1$, envelope-deconvolved $\Delta\omega = 0.0825\,\omega_1$ vs exact $0.0833\,\omega_1$ (`1.0%` error); at $3 T_1$, `0.1581` vs `0.1667`.

## Files
- Solvers: `run_chronomirror.py`, `run_chronomirror_oblique.py`
- Receipts: `results/summary.json`, `results/followup_summary.json`, `results/exp3_frames_128.json`, `results/exp5_smooth_spectra.json`
- Plates: `figures/plate1_fresnel_adiabatic.png` .. `figures/plate6_oblique_cdo_slab.png`
