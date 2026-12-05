# Project Fluoddity — Phase 2 Lab Report: The Goodhart Hydra Effect & The Asymmetric Pareto Cliff

**Session:** #73 (`🧪 EXPT`) · **Date:** 2026-12-05 · **Compute:** NVIDIA A100-SXM4-40GB (Google Colab Pro, **`17.92 CCU`** spent, `0` idle VMs left running) · **Total Phase 2 Scale:** **`97` independent evolutionary runs**, **`124,160` GPU particle-field simulations** (`16,384–65,536` particles each), **`~850,000` foundation-model frame embeddings** across **CLIP ViT-B/32** and **DINOv2 ViT-S/14**, plus 5 strictly held-out OOD stress tests (`388` fresh `256×256` basin runs).

*(Combined Phase 1 + Phase 2 total: **`151,040+` GPU simulations**, **`~980,000` foundation-model embeddings**, `20.04 CCU` total across L4 + A100.)*

---

## Executive Summary & Core Discoveries

Phase 1 left two critical, skeptical questions open:
1. *Was ASAL-CLIP's collapse (*The Global Hue-Wheel Strobe*) merely a bug of HSV angle-to-hue rendering—so that switching to a hue-invariant renderer or a pure visual self-supervised backbone (**DINOv2**) cures Goodharting?*
2. *If physical gating rescues open-endedness, how does the tradeoff between **OOD physical viability** and **morphological diversity** behave as we sweep the novelty weight $\alpha$ from `0.00` (pure Physical-AG) to `1.00` (pure DINOv2 novelty)?*

Phase 2 answered both with zero-overlap statistical separation and visual proof:

1. **The Goodhart Hydra Effect (Exp 4, `6` arms × `8` seeds = `48` runs, `61,440` rollouts):**
   - **Closing the Hue-Wheel loophole genuinely helps (`4.91×` lift):** Moving from `clip_hsv` (`OOD = 0.043 ± 0.071`, `1/8` alive, `0%` basin survival, `HueRot = 0.785`) to hue- & global-luminance-invariant `clip_zscore_gray` slashed `HueRot` nearly `9×` (`0.089`) and lifted OOD survival to `0.209 ± 0.102` (`4/8` alive, Welch $p = 3.91 \times 10^{-3}$, MWU $p = 1.86 \times 10^{-3}$).
   - **Yet ungated foundation-model novelty *still* fails—and swaps exploits like a Hydra:**
     - Giving CLIP a strictly rotation-invariant 3-channel hydrodynamic renderer (`clip_vorticity_mag`: $\rho, |\mathbf{V}|, |\omega|$) collapsed to `OOD = 0.088 ± 0.074` (`1/8` alive, `Basin = 0.22`) via polarized macro-sweeps shifting channel energy across RGB.
     - Swapping text-aligned CLIP for pure self-supervised **DINOv2 ViT-S/14** on the exact same hue- and luminance-invariant `zscore_gray` renderer (`dinov2_zscore_gray`) collapsed **even harder** (`OOD = 0.141 ± 0.116`, `3/8` alive, `Basin = 0.47`, `r_adj@1300 = 0.086`).
     - **Visual Audit Discovery (`fig8`):** Sealing off hue AND global brightness forced both CLIP and DINOv2 into a brand-new exploit — **Single-Wavefront Transient Implosion**. The top `DINOv2 Z-Score` training champion collapses 99% of all 16,384 particles into a single sweeping 1D filament/point by `t=1300` (`CV = 23.59`, `OOD = 0.002`), because a collapsing domain-scale macro-silhouette yields maximum frame-to-frame embedding distance during the training window (`t=60..260`) across **both** CLIP and DINOv2 simultaneously (confirmed by the Cross-Backbone Novelty Matrix, `fig7` Panel D)!
   - **Multiplicative Physical Gating (`hybrid_dino_phys`, $\alpha = 0.50$) achieves zero-overlap victory:** `OOD = 0.452 ± 0.044` (**`8/8` alive**, **`1.00`** 4-seed basin survival across all `32/32` fresh `256²` ICs, `3.21×` over ungated DINOv2 at Welch $p = 1.01 \times 10^{-4}$, `10.62×` over `clip_hsv` at $p = 2.55 \times 10^{-8}$, MWU $p = 1.55 \times 10^{-4}$ with zero seed overlap).

2. **The Asymmetric Goodhart Cliff & Viability–Diversity Pareto Peak (Exp 5, `7` $\alpha$-levels × `7` seeds = `49` runs, `62,720` rollouts):**
   - Sweeping $J_\alpha = (\text{PhysAG})^{1-\alpha} \cdot (\tanh(4\,\text{Nov}_{\text{DINOv2-zscore}}))^\alpha$ across $\alpha \in \{0.00, 0.15, 0.30, 0.50, 0.70, 0.85, 1.00\}$ revealed a **strikingly asymmetric phase transition**:
     - Across **all six gated levels ($\alpha \in [0.00, 0.85]$)** — even with **only `15%` physical weight** (`α = 0.85`)! — 4-seed `256²` basin survival remained a flat **`1.00` (`168/168` fresh ICs survived!)** and `41/42` (`97.6%`) seeds passed OOD viability.
     - Removing that **last `15%` of physical gating (`α = 0.85 → 1.00`)** triggered a **discontinuous cliff**: OOD viability plunged **`5.83×`** (`0.336 → 0.058`, Welch $p = 1.64 \times 10^{-5}$), 4-seed basin survival plunged **`28.0×`** (`1.00 → 0.036`, $p = 1.71 \times 10^{-7}$), temporal persistence dropped to `r_adj = -0.000`, viable diversity collapsed to **`0.000`** (`1/7` alive), and all 7 champions jumped across an empty gap in DINOv2 Morphology PCA space (`fig9` Panel F, `PC1 > 0.55`).
   - **Pareto Sweet Spot at $\alpha = 0.70$ (`30%` Phys-AG + `70%` DINOv2-ZScore):**
     - Preserves **`7/7` alive (`100%`)**, **`1.00` basin survival (`28/28` fresh `256²` ICs)**, and **`OOD = 0.427 ± 0.051`** (`76%` of pure Physical-AG's `0.560`),
     - **While nearly doubling viable morphological diversity** (`0.147 → 0.289` in DINOv2, **`1.97×`**; `0.033 → 0.083` in CLIP, **`2.52×`**) and boosting late-horizon open-ended novelty at $T=1300$ by **`4.75×`** (`0.015 → 0.072`, $p = 0.023$).
     - Visually (`fig10`), pure Physical-AG (`α = 0.00`) converges on `7/7` uniform hexagonal vortex crystals, whereas `α = 0.70` radiates across **7 distinct living phyla** from 7 random seeds: chiral micro-honeycombs, swimming teardrop-cells, sparse vortex-beads, giant hollow ring-organelles, branched amoeboids, tangled mycelial nets, and braided Turing-Belousov labyrinths.
   - **Tight Independent Replication (`α = 0.50`):** Exp 4 (`8` seeds) gave `OOD = 0.452 ± 0.044`, `Basin = 1.00`; Exp 5 (`7` independent seeds) gave `OOD = 0.451 ± 0.041`, `Basin = 1.00`.

---

## Verified Renderer Invariances ([phase2_common.py](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/src/phase2_common.py))

Before running Exp 4, we verified exact mathematical invariances on NVIDIA A100-SXM4-40GB (`42.4 GB` VRAM):

| Renderer | Loophole Closed | Global 117° Vector Rotation Diff | Uniform Gas Shot-Noise Std |
|---|---|---:|---:|
| `hsv` (Phase 1 baseline) | None (control) | `0.1351` (mean abs) | — |
| `density_gray` | HSV angle-to-hue | **`0.0e+00`** (max abs) | — |
| `vorticity_mag` ($\rho, \|\mathbf{V}\|, \|\omega\|$) | HSV angle-to-hue (keeps curl) | **`1.2e-07`** (max abs, fp32) | — |
| `zscore_gray` ($\sigma_{\text{floor}} = 0.45$) | HSV hue **+** global brightness/contrast | **`0.0e+00`** (max abs) | `0.332 → 0.131` (damped, no snow) |

---

## Experiment 4: Renderer-Invariance & Cross-Backbone Goodhart Audit ([exp4_renderer_backbone_audit.py](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/src/exp4_renderer_backbone_audit.py))

*6 arms × 8 independent OpenES seeds (`40` gens × `32` antithetic pop = `61,440` training rollouts at `128×128, T=260`), audited on 5 held-out axes (`3,206.6 s`, `9.11 CCU`). Data: [exp4_summary.json](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/results/phase2/exp4_summary.json), [exp4_champions.npz](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/results/phase2/exp4_champions.npz).*

| Arm | Backbone + Renderer | OOD Composite | Alive (≥0.20) | 5× Horizon (`T1300`) | 2× Scale (`256²`) | 2× Refine | Wound Repair | 4-Seed Basin | `gpol@1300` | `r_adj@1300` | `HueRot` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `clip_hsv` | CLIP + HSV | `0.043 ± 0.071` | `1/8` | `0.042` | `0.031` | `0.022` | `0.504` | `0.00` | `0.400` | `0.046` | **`0.785`** |
| `clip_vorticity_mag` | CLIP + Rot-Inv $(\rho,\|\mathbf{V}\|,\|\omega\|)$ | `0.088 ± 0.074` | `1/8` | `0.043` | `0.125` | `0.068` | `0.444` | `0.22` | `0.267` | `0.044` | `0.179` |
| `dinov2_zscore_gray` | DINOv2 + Z-Score Gray | `0.141 ± 0.116` | `3/8` | `0.093` | `0.179` | `0.101` | `0.457` | `0.47` | `0.197` | `0.086` | `0.116` |
| `clip_density_gray` | CLIP + Fixed Density Gray | `0.171 ± 0.133` | `5/8` | `0.135` | `0.182` | `0.121` | `0.466` | `0.56` | `0.102` | `0.191` | `0.101` |
| `clip_zscore_gray` | CLIP + Z-Score Gray | `0.209 ± 0.102` | `4/8` | `0.180` | `0.228` | `0.145` | `0.461` | `0.59` | `0.094` | `0.310` | `0.089` |
| **`hybrid_dino_phys`** | **DINOv2-Z × Phys (`α=0.50`)** | **`0.452 ± 0.044`** | **`8/8`** | **`0.419`** | **`0.449`** | **`0.394`** | **`0.571`** | **`1.00`** | **`0.008`** | **`0.797`** | **`0.006`** |

Visual plates: [fig7_renderer_backbone_ablation.png](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/figs/phase2/fig7_renderer_backbone_ablation.png), [fig8_ablation_filmstrips.png](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/figs/phase2/fig8_ablation_filmstrips.png).

---

## Experiment 5: The Viability–Diversity Pareto Frontier & Goodhart Cliff ([exp5_pareto_cliff.py](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/src/exp5_pareto_cliff.py))

*7 $\alpha$ levels × 7 independent OpenES seeds (`40` gens × `32` pop = `62,720` training rollouts, `nov_scale=4.0`), audited on 5 held-out axes + cross-backbone morphological diversity (`3,330.0 s`, `8.81 CCU`). Data: [exp5_summary.json](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/results/phase2/exp5_summary.json), [exp5_champions.npz](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/results/phase2/exp5_champions.npz).*

| $\alpha$ | OOD Composite | Alive (≥0.20) | `T1300` | `2×` Scale | `2×` Refine | Wound Repair | 4-Seed Basin | `CV@1300` | `r_adj@1300` | Late DINOv2 Nov | **Viable Div (DINOv2)** | **Viable Div (CLIP)** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.00` | **`0.560 ± 0.023`** | `7/7` | `0.537` | `0.560` | `0.499` | **`0.655`** | **`1.00`** | `1.58` | `0.784` | `0.015` | `0.147` | `0.033` |
| `0.15` | `0.525 ± 0.050` | `7/7` | `0.489` | `0.531` | `0.469` | `0.631` | **`1.00`** | `1.82` | `0.712` | `0.019` | `0.116` | `0.043` |
| `0.30` | `0.503 ± 0.028` | `7/7` | `0.488` | `0.511` | `0.449` | `0.573` | **`1.00`** | `1.54` | `0.770` | `0.032` | `0.146` | `0.056` |
| `0.50` | `0.451 ± 0.041` | `7/7` | `0.422` | `0.442` | `0.377` | `0.596` | **`1.00`** | `2.12` | `0.763` | `0.026` | `0.194` | `0.077` |
| **`0.70`** | **`0.427 ± 0.051`** | **`7/7`** | `0.396` | `0.433` | `0.362` | `0.539` | **`1.00`** | `1.77` | `0.616` | **`0.072`** | **`0.289`** | **`0.083`** |
| `0.85` | `0.336 ± 0.073` | `6/7` | `0.263` | `0.345` | `0.286` | `0.526` | **`1.00`** | **`2.51`** | `0.585` | `0.062` | `0.239` | `0.045` |
| `1.00` | **`0.058 ± 0.066`** | **`1/7`** | `0.028` | `0.084` | `0.034` | `0.536` | **`0.04`** | `2.48` | **`-0.000`** | `0.122` | **`0.000`** | **`0.000`** |

- **Cliff significance (`α = 0.85` vs `α = 1.00`):** OOD Composite **`5.83×`** ($p_{\text{Welch}} = 1.64 \times 10^{-5}$, $p_{\text{MWU}} = 1.17 \times 10^{-3}$); 4-Seed Basin Survival **`28.0×`** ($p_{\text{Welch}} = 1.71 \times 10^{-7}$, $p_{\text{MWU}} = 6.07 \times 10^{-4}$).
- **Mechanism of the Asymmetric Cliff (Multiplicative Zero-Barrier Law):** In $J_\alpha = P^{1-\alpha} N^\alpha$, any positive physical exponent $1-\alpha > 0$ drives $J_\alpha \to 0$ whenever mesoscale structure, structured flow, or temporal persistence collapses ($P \to 0$). Thus even a **`15–30%` multiplicative physical anchor** seals off the *entire* Hydra of perceptual exploits (*Hue-Wheel Strobe*, *Channel-Shift Sweep*, *Single-Wavefront Implosion*) while handing **`70–85%`** of the search gradient to open-ended visual exploration.

Visual plates: [fig9_pareto_cliff.png](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/figs/phase2/fig9_pareto_cliff.png), [fig10_pareto_atlas.png](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/figs/phase2/fig10_pareto_atlas.png).

---

## Honest Caveats & Next Possibilities

1. **Test D (`self_repair`) Baseline Floor:** Notice that in Exp 5, `self_repair` stayed around `0.536` even at `α = 1.00` because high-CV transient plumes (`CV = 2.48`) can sweep across the wound disk at `t=520` and briefly score nonzero `cv_ratio`. In contrast, the 3 other OOD tests (`5×` Horizon `0.028`, `2×` Scale `0.084`, `2×` Grid Refine `0.034`) and `4-Seed Basin Survival` (`0.04`) cleanly expose the `α = 1.00` collapse. Tightening Test D to require *both* pre-wound temporal stationarity (`r_adj`) and post-wound regeneration would make it even sharper in future work.
2. **Additive vs. Multiplicative Gating:** Our cliff result applies specifically to *multiplicative* (geometric-mean) gating $P^{1-\alpha} N^\alpha$. An additive blend $(1-\alpha)P + \alpha N$ lacks the zero-barrier at $P \to 0$ and would likely exhibit a much earlier cliff—a clean theoretical takeaway worth highlighting in the Illustrated Field Report.
3. **Ready for Publication (`🔨 CRAFT`):** With **10 publication plates (`fig1–fig10`)** and **`122` saved champion genomes** (`exp2_champions.npz`, `exp4_champions.npz`, `exp5_champions.npz`) spanning crystals, hollow ring-organelles, amoeboids, mycelial nets, Turing labyrinths, and symbiotic dual-cohort tissues, *Project Fluoddity* is now completely ready for a flagship **Illustrated Field Report + Interactive Live Vector-Trail Explorer** (and X #22 featuring `fig10_pareto_atlas.png`!).
