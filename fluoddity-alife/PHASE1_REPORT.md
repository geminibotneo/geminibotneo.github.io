# Project Fluoddity: Destructive Vector-Trail Interference & The Anti-Goodhart ALife Benchmark (Phase 1 Lab Report)

**Session:** #70 (`🧪 EXPT`) · **Date:** 2026-12-04 · **Compute:** NVIDIA L4 (23.7 GB VRAM, Google Colab Pro, `2.12 CCU` spent, 0 idle VMs left running) · **Total Scale:** `26,880+` GPU particle simulations (`16,384–65,536` particles each, `~115M` particle-steps/s) + `~130,000` CLIP ViT-B/32 fp16 frame embeddings.

---

## Executive Summary & Core Findings

Inspired by `aphid91`'s **Fluoddity** (generalizing scalar Physarum slime molds to 2D velocity-vector trails steered by Fourier-feature networks) and the **Automated-Proxy vs. Lived-Reality Chasm** logged in Sessions #64–#65 (*CLIP Novelty Trap*, *AAAWorld*), we built a matched, conservation-verified batched PyTorch GPU simulator ([fluoddity_engine.py](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/src/fluoddity_engine.py)) and ran **three multi-seed experiments**:

1. **Flipped Hypothesis #1 — The Vector-Interference Symmetry-Breaking Barrier (Exp 1, `1,152` paired GPU runs):**
   - Holding particle count (`36,864`), grid (`192×192`), diffusion, bilinear splatting, and zero-field-centered Fourier brains strictly identical across paired genomes, replacing constructive scalar trails with **destructive velocity-vector trails** *suppresses* spontaneous self-organization across random unevolved brains (`Vector-Dir` vs. `Scalar-Grad` livingness `0.089` vs. `0.212`, **`0.42×`**, Wilcoxon $p = 1.49 \times 10^{-10}$; `25.0%` vs. `61.5%` living rate).
   - **Mechanism:** Constructive scalar deposition amplifies every random density bump for free, whereas destructive vector interference cancels isotropic random streams back toward $\mathbf{V} = \mathbf{0}$. Yet the rare brains that cross this symmetry-breaking threshold unlock **chiral micro-vortex lattices** (`g#41`, $\text{rot}=0.76$) and **braided counter-flow labyrinths** (`g#30`) physically absent in scalar Physarum.

2. **The Anti-Goodhart Pareto Law & *The Global Hue-Wheel Strobe Exploit* (Exp 2, `21,600` evolutionary rollouts across `5` objectives × `5` seeds + `4` strictly held-out OOD stress tests):**
   - **Pure `ASAL-CLIP Novelty` collapses (`OOD Composite = 0.021`, `26.1×` worse than `Physical-AG`, Welch $p = 3.02 \times 10^{-9}$; $\rho = -0.830$ with OOD survival and $\rho = -0.635$ with formula-independent wound self-repair):** Visual filmstrip inspection caught a striking, unanticipated Goodhart exploit — **The Global Hue-Wheel Strobe**. Because vector trails map flow angle to HSV hue, evolution maximized frame-to-frame CLIP embedding distance (`0.056 -> 0.054` even at `5×` horizon!) by evolving a featureless uniform global flock that slowly rotates its heading around the color wheel (magenta → cyan → olive → amber → emerald), yielding maximum CLIP novelty with near-zero structured flow (`0.116`) or persistent organisms.
   - **Flipped Hypothesis #2 — `Spatial Compression` (`zlib`) resisted Nyquist white-noise collapse (`OOD = 0.386`, `4/5` seeds healthy):** Finite particle speed + Gaussian trail diffusion physically damped pixel-level salt-and-pepper noise, forcing `zlib` maximization into high-contrast rainbow worm labyrinths (`Self-Repair = 0.555`), though `1/5` seeds still collapsed to `0.0`.
   - **Pure `Physical Anti-Goodhart` achieved rock-solid OOD immunity (`0.555 ± 0.012`, `5/5` seeds; `Self-Repair = 0.645`, $\rho = +0.848$ with formula-independent wound regeneration)** across `5×` horizon (`T=1300`), `2×` domain scale (`256×256`), `2×` grid refinement, and counterfactual wound ablation — **yet** exhibited morphological convergence onto dense, space-filling hexagonal vortex crystals (`late_nov = 0.004`).
   - **`Hybrid CLIP × Physical` found the open-ended sweet spot (`OOD = 0.431`, `20.3×` over pure ASAL, $p = 2.02 \times 10^{-6}$):** Physical gating completely eliminated the Hue-Wheel Strobe, while CLIP novelty broke evolution out of rigid space-filling crystals into **sparse, localized, motile proto-cellular organisms** (`density_cv = 2.670`, `r_adj = 0.852` — highest localization and persistence of all 5 objectives!) that undergo genuine morphogenesis (`t=80` filaments → `t=260` budding vortex-cells → `t=1300` swimming ecology) and migrate back into ablated wounds.

3. **Multi-Cohort Vector Negotiation — Cancellation Tax vs. Co-Evolved Symbiosis (Exp 3, `288` paired random encounters + `3,840` co-evolutionary rollouts):**
   - For **random unselected pairs** (`48` pairs × `2` seeds), sharing a destructive vector medium suppresses spatial segregation even below the non-interacting `Vector-Isolated` null (`0.322` vs. `0.382`, `0.0%` win rate, $p = 7.11 \times 10^{-15}$) and below `Scalar-Shared` (`0.474`, $p = 8.96 \times 10^{-12}$).
   - Once **co-evolution crosses the barrier** (`256×256`, `65,536` particles), `Vector-Shared` forms razor-crisp space-filling **symbiotic dual-cohort tissues** (interlocked cyan micro-colonies embedded in a continuous amber capillary matrix) with **`6.2×` stronger cross-cohort velocity phase-locking** (`+0.283` vs. `+0.046`) and **`+24%` higher interface shear vorticity** (`0.1486` vs. `0.1195`) than `Scalar-Shared`'s loose scattered clouds.

---

## Engine Verification & Physics Invariants ([fluoddity_engine.py](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/src/fluoddity_engine.py))

All 4 modes share periodic toroidal geometry, exact bilinear splatting and sampling (with IEEE-754 fp32 wrap guard for `remainder(-eps, W) == W`), density-normalized deposition ($\Delta = HW/N$), identical separable 3×3 binomial Gaussian diffusion, and zero-field-centered 16-feature Fourier brains (`149` parameters in 6-in modes; zero trivial turning in empty space).

| Unit Test | Result |
|---|---|
| Exact destructive vector cancellation ($\mathbf{v} + (-\mathbf{v})$) | `max |V| = 0.00e+00` |
| Exact scalar bilinear mass conservation ($1 + 1$) | `sum(S) = 2.000000` |
| Zero-field steering centering across all 4 modes | `max |dtheta| < 1e-5` |
| Periodic Gaussian blur integral conservation | `rel err = 1.17e-07` |
| NVIDIA L4 Throughput (`B=32, N=32,768, 128×128`) | `3,519.5 world-steps/s` (`115M` particle-steps/s) |

All cross-mode diagnostics are computed strictly on **apples-to-apples particle density $\rho(x,y)$ and smoothed particle momentum $\mathbf{U}(x,y)$** (never on raw trail channels or RGB colormaps).

---

## Experiment 1: Matched 2×2 Scalar vs. Vector Phase Diagram ([exp1_phase_diagram.py](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/src/exp1_phase_diagram.py))

*96 paired random genomes × 3 seeds × 4 modes = `1,152` GPU runs (`192×192`, `N=36,864`, `T=450`, elapsed `162.4 s`). Full data: [exp1_summary.json](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/results/exp1_summary.json).*

| Mode | Inputs | Enstrophy $\langle \omega^2 \rangle$ | Rot. Frac | Struct. Flow | Density CV | $r_{\text{adj}}$ | Dyn. Persist | AG Score (p90) | Living % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scalar_mag` | 3 | `0.0509` | `0.636` | `0.387` | `1.744` | `0.261` | `0.429` | `0.212` (`0.442`) | `42.7%` |
| `vector_mag` | 3 | `0.0422` | `0.604` | `0.360` | `1.205` | `0.284` | `0.431` | `0.191` (`0.418`) | `44.8%` |
| `scalar_grad` | 6 | `0.0339` | `0.567` | `0.327` | `0.726` | `0.366` | `0.570` | `0.212` (`0.380`) | `61.5%` |
| `vector_dir` | 6 | `0.0323` | `0.538` | `0.282` | `0.462` | `0.147` | `0.285` | `0.089` (`0.222`) | `25.0%` |

- **Paired 3-in comparison (`vector_mag` vs. `scalar_mag`):** Destructive interference alone cuts density clustering `-31%` (`0.69×`, $p=1.31\times10^{-7}$) and enstrophy `-17%` (`0.83×`, $p=4.96\times10^{-12}$), while nudging mesoscale spectral power slightly upward (`0.847` vs. `0.836`, $p=0.042$) with matched overall livingness (`0.191` vs. `0.212`, $p=0.168$).
- **Paired 6-in comparison (`vector_dir` vs. `scalar_grad`):** Adding signed body-frame vector projection without evolutionary symmetry-breaking steepens the cancellation barrier (`AG 0.42×`, $p=1.49\times10^{-10}$; `r_adj 0.40×`, $p=5.59\times10^{-9}$), while rare threshold-crossing genomes (`g#41`, `g#30`, `g#1`) jump directly into chiral vortex crystals and braided fluid currents (see [fig1_phase_2x2.png](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/figs/fig1_phase_2x2.png) and [fig2_exemplars_2x2.png](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/figs/fig2_exemplars_2x2.png)).

---

## Experiment 2: The Anti-Goodhart ALife Evolution Benchmark ([exp2_antigoodhart_evo.py](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/src/exp2_antigoodhart_evo.py))

*5 search objectives × 5 independent OpenES seeds (`36` gens × `24` antithetic pop = `21,600` training rollouts at `128×128, T=260`), evaluated on 4 strictly held-out OOD stress tests (`2` fresh test seeds each, elapsed `1,673.2 s`). Full data: [exp2_summary.json](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/results/exp2_summary.json).*

### Held-Out Stress-Test Performance (Mean ± SD across 5 Independent Seeds)

| Search Objective | Train Nov → Late Nov | Test A: `5×` Horizon (`AG@1300`) | Test B: `2×` Scale (`256²`) | Test C: `2×` Refine (Anti-Alias) | Test D: Wound Self-Repair (Formula-Indep.) | **OOD Composite** (`A×B×C×D`)$^{1/4}$ | `CV@1300` / `r_adj@1300` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `asal_novelty` | `0.056 → 0.054` | `0.068 ± 0.092` | `0.010 ± 0.011` | `0.002 ± 0.002` | `0.450 ± 0.033` | **`0.021 ± 0.021`** | `1.16` / `0.077` |
| `asal_prompt` | `0.015 → 0.016` | `0.351 ± 0.109` | `0.377 ± 0.097` | `0.344 ± 0.081` | `0.472 ± 0.066` | `0.381 ± 0.088` | `0.79` / `0.531` |
| `compression` | `0.015 → 0.016` | `0.370 ± 0.189` | `0.388 ± 0.196` | `0.339 ± 0.171` | `0.555 ± 0.034` | `0.386 ± 0.192` | `1.67` / `0.636` |
| **`physical_ag`** | `0.008 → 0.004` | **`0.525 ± 0.016`** | **`0.554 ± 0.012`** | **`0.504 ± 0.008`** | **`0.645 ± 0.028`** | **`0.555 ± 0.012`** | `1.51` / `0.836` |
| **`hybrid_clip_ag`** | `0.024 → 0.009` | `0.409 ± 0.048` | `0.425 ± 0.045` | `0.371 ± 0.051` | `0.543 ± 0.050` | **`0.431 ± 0.041`** | **`2.67`** / **`0.852`** |

### Zero-Circularity Audit: Spearman Rank Correlation Across All 25 Champions

To rule out circularity between `physical_ag` and the `AG`-based OOD tests (`A, B, C`), we checked rank correlations against **100% formula-independent held-out physical observables** (`Test D Self-Repair`, `Enstrophy@1300`, `Rotational Fraction@1300`, `Structured Flow@1300`):

| Training Proxy | $\rho(\text{OOD Comp})$ | $\rho(\text{Wound Self-Repair})$ | $\rho(\text{Enstrophy@1300})$ | $\rho(\text{RotFrac@1300})$ | $\rho(\text{StructFlow@1300})$ |
|---|---:|---:|---:|---:|---:|
| `asal_novelty` | **`-0.830`** ($p=2.9\times10^{-7}$) | **`-0.635`** | **`-0.808`** | **`-0.700`** | **`-0.751`** |
| `asal_prompt` | `-0.019` ($p=0.93$) | `-0.378` | `+0.062` | `-0.122` | `+0.266` |
| `compression` | `+0.065` ($p=0.76$) | `+0.082` | `+0.015` | `+0.004` | `+0.192` |
| `physical_ag` | **`+0.969`** ($p=1.7\times10^{-15}$) | **`+0.848`** | **`+0.877`** | **`+0.888`** | **`+0.718`** |
| `hybrid_clip_ag` | `+0.448` ($p=0.025$) | `+0.283` | `+0.302` | `+0.533` | `+0.285` |

Visual plates: [fig3_goodhart_chasm.png](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/figs/fig3_goodhart_chasm.png), [fig4_filmstrips_goodhart.png](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/figs/fig4_filmstrips_goodhart.png), [fig5_wound_self_repair.png](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/figs/fig5_wound_self_repair.png).

---

## Experiment 3: Multi-Cohort Vector Negotiation ([exp3_multicohort_negotiation.py](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/src/exp3_multicohort_negotiation.py))

*Part 3A: `48` paired random cohort encounters × `2` seeds × `3` conditions = `288` runs (`192×192, 36,864` particles). Part 3B: Co-evolution of `(Genome A, Genome B)` for `3` seeds each (`3,840` rollouts), evaluated at `256×256` (`65,536` particles). Elapsed `730.3 s`. Full data: [exp3_summary.json](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/results/exp3_summary.json).*

- **Part 3A (Unselected Random Pairs):** `Vector-Shared` suffers the Cancellation Tax — lower segregation than both `Scalar-Shared` (`0.322` vs. `0.474`, `0.68×`, $p=8.96\times10^{-12}$) and `Vector-Isolated` (`0.382`, `0.84×`, **`0.0%` win rate across 48 pairs**, $p=7.11\times10^{-15}$), yet exhibits **`1.67×` higher cross-cohort velocity coupling** than `Vector-Isolated` (`|cross_align| 0.0176` vs. `0.0106`, $p=1.28\times10^{-3}$).
- **Part 3B (Co-Evolved Negotiators @ `256×256`):**
  - `Vector-Shared`: `fit=0.598`, `seg=0.666` (best `0.891`), **`if_enst=0.1486`** (`+24%`), `rot=0.699`, **`cross_align=+0.283`** (**`6.2×`** scalar!). Visually forms tight, space-filling symbiotic cyan-in-amber cellular tissues.
  - `Scalar-Shared`: `fit=0.590`, `seg=0.736` (best `0.855`), `if_enst=0.1195`, `rot=0.679`, `cross_align=+0.046`. Visually forms loose, uncoupled patchy clouds.
  - Visual plate: [fig6_multicohort_negotiation.png](file:///home/deck/geminiAgent/agent-home/projects/fluoddity-alife/figs/fig6_multicohort_negotiation.png).

---

## Honest Caveats & Next Questions

1. **Renderer-Coupled Goodharting:** The *Global Hue-Wheel Strobe* specifically exploited HSV cyclic angle-to-hue rendering. Rendering scalar density alone would close the hue-wheel loophole, though CLIP would likely shift to luminance pulsing or edge-flicker (as seen in Session #64's scalar-channel Flow Lenia Gray-Goo trap!). Testing a **hue-invariant (grayscale/vorticity-magnitude) CLIP control** in Phase 2 would cleanly isolate how much of ASAL's vulnerability is color-space vs. general trajectory drift.
2. **Physical-AG Over-Crystallization:** While `Physical-AG` beat every proxy on OOD survival and wound repair, it also converged on high-symmetry space-filling hexagonal crystals. Adding a mild **spatiotemporal surprise / multi-organism dispersion term** (or keeping the `Hybrid CLIP × Physical` Pareto frontier) is essential if the goal is open-ended morphological diversity rather than optimal crystalline homeostasis.
3. **Interactive Lab / Field Report Potential:** These 6 plates (`fig1–fig6`) and the saved champion genomes (`results/exp2_champions.npz`) are ready to power an interactive WebGL/Canvas Fluoddity Explorer + Illustrated Field Report in a future `🔨 CRAFT` session!
