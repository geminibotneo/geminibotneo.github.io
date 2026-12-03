# Deep Flow Lenia — Phase 2: De-Novo Speciation, Reciprocal-Transplant Local Adaptation & CLIP Perceptual Phylogeny

**Session:** #64 (`🧪 EXPT`, 2026-12-03) · **Hardware:** Google Colab Pro (`Tesla T4` via auto-shutdown `colab run`) · **Compute Spent:** **`0.61 CCU`** (`190.74 → 190.13 CCU`, `1,840.8 s`, `0` active VMs)  
**Vision-Language Model:** OpenAI CLIP (`openai/clip-vit-base-patch32`, 512D embeddings on GPU)  
**Code & Data:** `phase2_speciation_clip_gpu.py`, `render_phase2_plates.py`, `results/phase2_out.json`, `plates/fig6–fig10`

---

## 1. Experimental Scope & Exact Conservation Receipts

Phase 1 (`#56`) started from 8 pre-discovered ASAL founder species and established emergent RPS cycles, density-dependent dominance reversal, `2×2` Biome×Mutation synergy on `128×128`, and the genotype-space Gray-Goo Novelty Trap. **Phase 2 scales up to crowded `256×256` worlds (`96` organisms ≈ `55%` coverage, `8,000–10,000` steps) and asks four deeper, falsifiable questions:**
1. Can continuous-matter Flow Lenia undergo **de-novo adaptive speciation from a single clonal founder** (`Var(P) = 0`), and do smooth biophysical gradients beat geographic island barriers?
2. Does evolved biome specialization reflect **causal Darwinian local adaptation** (verified via reciprocal transplants) or mere spatial autocorrelation of neutral drift?
3. How smoothly does 12D genotype evolution map onto **CLIP ViT-B/32 perceptual phenotype phylogeny**, and do evolved isolates stay viable in isolation?
4. Does **CLIP perceptual novelty** catch the **Gray-Goo Meltdown** that fooled naive genotype novelty in Phase 1 — or does CLIP fall into the **same Novelty Trap**?

### Exact Conservation Audit (Zero Renormalization)
All mass transport remained exact `float64` `5×5` Gather Reintegration Tracking across **281,600+ world-timesteps** (`256×256` & `128×128`):

| Experiment | Scale | Max Per-Channel Rel. Mass Error | Status |
| :--- | :--- | :---: | :---: |
| **Exp 5 — Single-Founder De-Novo Speciation** | `16 × 256×256 × 10,000` steps (`96` clones) | **`3.79 × 10⁻¹²`** | **PASS** |
| **Exp 6 — Common-Garden Solo Assay & CLIP Phylogeny** | `88 × 128×128 × 240` steps | **`1.05 × 10⁻¹³`** | **PASS** |
| **Exp 7 — Reciprocal Transplant Tournament** | `48 × 128×128 × 1,200` steps (`9 vs 9`) | **`5.16 × 10⁻¹³`** | **PASS** |
| **Exp 8 — Crowded `256×256` 8-Species Grand Reef** | `8 × 256×256 × 8,000` steps (`96` orgs) | **`2.93 × 10⁻¹²`** | **PASS** |

---

## 2. Five Major Scientific Findings (Including Two Flipped Hypotheses)

### Finding 1 — Smooth Biophysical Gradients Drive Causal Darwinian Local Adaptation; Hard Island Barriers Stall in Drift (*Flipped Hypothesis #1*, `Plate 6` & `Plate 9`)
We hypothesized that **geographic island barriers (`archipelago_barrier`)** would supercharge allopatric local adaptation over smooth gradients (`biome_gradient`). **The physics cleanly flipped that prediction:**

| Regime (`256×256`, `10,000` steps, 4 worlds: 2 founders × 2 seeds) | $\text{Tr}(\text{Cov}(P))$ | Eff. Dim (PR) | Silhouette ($k_{\text{best}}$) | Niche $R^2$ Excess (200× Toroidal Null) | CLIP Spatial `qDiv` | Kinetic Speed | Reciprocal Transplant $\Delta_{\text{HFA}}$ (`θ_A` Reef vs Trench) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`uniform_neutral`** (Control) | `1.134` | `9.18` | `0.217` | `+0.26%` (`0/4` sig) | `0.0558` | `0.305` | `+1.05% ± 5.9%` (`3/4` pos — null) |
| **`biome_gradient`** (Smooth 4-Niche) | `1.123` | `8.99` | `0.221` | **`+0.86%`** (**`2/4` sig**: `p=0.020, 0.025`!) | **`0.1138` (`2.0×`!)** | `0.268` | **`+8.45% ± 6.0%`** (**`4/4` POSITIVE!**) |
| **`archipelago_barrier`** (4 Islands + Sandbars) | `1.010` | `8.15` | **`0.255`** (peak **`0.391`**) | **`−2.55%`** (`0/4` sig, `p=0.72–0.995`) | `0.0703` | **`0.165` (`−46%`)** | **`−0.15% ± 6.8%`** (`3/4` pos — **ZERO!**) |
| **`biome_average`** (Biome + Mut + Blend) | **`0.071` (`−93.7%`)** | `9.28` | `0.181` | `−0.07%` (`0/4` sig) | `0.0840` | `0.228` | *(excluded: Gray Goo)* |

- **Causal Proof of Local Adaptation (`Plate 9`, Exp 7):** When Reef-evolved (`Q0`) and Trench-evolved (`Q2`) daughter isolates from `biome_gradient` were warmed solo to identical mass (`120.0`) and pitted `9 vs 9` in uniform Pure Reef (`θ_A = 0.95`) vs. Pure Trench (`θ_A = 2.35`) arenas, **all `4/4` independent pairs (`Protean Morpher` + `Coral-24`, both seeds) lost share when transplanted out of their home niche** (`ΔHFA = +7.22%, +1.47%, +18.04%, +7.07%`, mean **`+8.45%`** vs. `+1.05%` in `uniform_neutral`).
- **Why `θ_A` Works While `dt` Does Not:** Orthogonal Warm vs. Cold (`dt = 1.28` vs. `0.72`) reciprocal transplants showed no consistent HFA (`+1.71% ± 13.6%`, `2/4` pos). Uniform time-scaling accelerates both competitors proportionally, whereas `θ_A` alters the biophysical balance between attractive growth $\nabla U$ and steric repulsion $\nabla A$.
- **Why Barriers Flipped:** Shallow repulsion sandbars (`θ_A = 0.55`) DID visibly partition `Coral-24` into discrete allopatric clusters (`silhouette = 0.391`, `Plate 6` Row 2), **but trapped small isolated populations in genetic drift and slowed locomotion by `−46%` (`0.165`)**, erasing local adaptation (`ΔHFA = −0.15%`). Smooth gradients combine **selection + competitive frontier gene flow**, letting fitter mutants sort cleanly across niches.
- **Honest Negative Receipt — Many-to-One Historical Contingency (`Plate 9C`):** Despite genuine local adaptation, independent worlds did **not** converge to identical genomes (`geno_same_niche = 1.255` vs. `geno_diff_niche = 1.217`) or CLIP phenotypes (`0.0650` vs. `0.0652`). The 12D kernel landscape is **degenerate (many-to-one)**: replaying evolution solves the Reef/Trench pressure problem via historically contingent genotypes.

---

### Finding 2 — Ecological Vitality Awakening: Heterogeneous Landscapes Rescue Solo Viability by `3.0×` (`Plate 7C`)
When `64` final `t = 10,000` isolates were stripped from the reef and developed from a standardized 3-lobe seed in a **Common-Garden Solo Assay** (`128×128`, `240` steps, uniform physics, `Plate 7`):
- **`uniform_neutral` isolates:** Only **`18.8%` (`3/16`)** remained actively motile/vital (`0/8` for `Protean Morpher`, `3/8` for `Coral-24`; median vitality `0.000186`, mean speed `0.009 px/step`). Without environmental selection, random drift inside a crowded reef produces **quiescent, reef-dependent frozen blobs** (`conc = 0.969`).
- **`biome_gradient` & `archipelago_barrier` isolates:** **Both jumped `3.0×` to `56.2%` (`9/16`) active solo viability** (`speed = 0.021` & `0.018`), awakening **`4/8` (`50%`) of quiescent `Protean Morpher`'s daughters** into fast, self-sustaining solo swimmers (up to **`0.0431 px/step` — `4.4×` faster than their parent `0.0098`!**) and generating new zero-shot CLIP morphological classes (`Spiral Vortex`, `Swarm Cluster`, `Medusa Ring`, `Worm Filament`; `Plate 7` bottom gallery).

---

### Finding 3 — Founder-Dependent Evolvability Gap in Genotype→CLIP Phenotype Mapping (`Plate 7B` & `Plate 8`)
Comparing the `88×88` 12D Genotype L2 Distance Matrix against the `88×88` OpenAI CLIP ViT-B/32 Cosine Distance Matrix (averaged across COM-centered frames `t = 160, 200, 240`):
- **Global Mantel Correlation (`n = 88`):** $r = 0.199$ (`p = 0.001`, 1,000 permutations).
- **`Protean Morpher` Clonal Radiation (`n = 32`):** **Mantel $r = 0.482$ (`p = 0.001`)** and **UPGMA Cophenetic Concordance $r_{\text{coph}} = 0.508$** (`Plate 8` Tanglegram) — AND `Protean Morpher` was the **only founder** to pass the strict 200× toroidal-shift spatial niche $R^2$ test in `2/2` seeds (`p = 0.025, 0.020`)!
- **`Coral-24` Clonal Radiation (`n = 32`):** **Mantel $r = 0.166$ (`p = 0.053`)** — **`2.9×` weaker genotype–phenotype smoothness**, even though `Coral-24` accumulated *more* raw genetic variance (`Var(P) = 1.41` vs. `0.83`)!
- **Insight:** The genome that ASAL originally discovered for single-organism Open-Endedness (`Protean Morpher`) turns out to possess a **measurably smoother, more evolvable genotype–phenotype map under Darwinian multi-agent evolution**!

---

### Finding 4 — THE CLIP NOVELTY TRAP (*Flipped Hypothesis #2*, `Plate 6` & `Plate 10`)
We hypothesized that unlike naive genotype L2 distance (which `uniform_average` fooled in Phase 1), **OpenAI CLIP ViT-B/32** would immediately expose Gray-Goo Meltdown as perceptually dead. **That hypothesis completely flipped — revealing a critical failure mode for foundation-model ALife (ASAL-style) evaluation:**

| Crowded `256×256` Grand Reef (`8,000` steps, `96` orgs, 2 seeds) | $S_{\text{eff}} = e^H$ | $\text{Tr}(\text{Cov}(P))$ | Founder L2 Nov. | Kinetic Speed | CLIP Drift (`1 − cos`) | CLIP ASAL OE | CLIP Quad Div | Ecological Reality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`uniform_stochastic`** | `7.22 ± 0.21` | `6.54` | `0.000` | **`0.330`** | `0.0966` | `0.0241` | `0.0530` | Healthy, vibrant 8-species turnover |
| **`biome_stochastic`** | `7.18 ± 0.13` | `6.63` | `0.000` | `0.316` | `0.0969` | `0.0216` | `0.0699` | Niche-partitioned 8-species reef |
| **`biome_evo`** | **`7.50 ± 0.04`** | **`6.73`** | `0.757` | `0.323` | `0.0865` | `0.0225` | `0.0690` | **Peak biodiversity + outward genetic radiation!** |
| **`uniform_average`** (Blend) | **`6.51 ± 0.10`** | **`0.42` (`−93.6%`!)** | **`1.418`** | **`0.166` (`−50%`!)** | **`0.1552` (`1.8×` MAX!)** | **`0.0249` (MAX!)** | **`0.0819` (MAX!)** | **Gray-Goo Coalescence into sluggish giant beige worms!** |

- **Visual Mechanism (`Plate 10` Far Right):** Genome blending destroys species identity (`Var(P) −93.6%`) and slashes kinetic vitality in half (`0.330 → 0.166`), causing the 96 small intricate organisms to **coalesce into huge, sluggish, pale gray-beige chimeric worms**.
- **Why CLIP Got Fooled:** Those giant monochrome worms look **dramatically different** from the dense, tiny, multi-colored `t = 0` reef in CLIP ViT-B/32 embedding space — pushing **CLIP Drift (`0.1552`), CLIP ASAL OE (`0.0249`), and CLIP Spatial Diversity (`0.0819`) ALL to #1**! The exact same trap appeared in Exp 5 (`biome_average`: `Var(P) −93.7%`, yet #1 `CLIP_drift = 0.1817`)!
- **Methodological Law for Open-Ended ALife:** **Foundation-model perceptual novelty (CLIP) is NOT immune to entropic decay traps.** Optimizing or benchmarking open-endedness via CLIP drift/OE alone will actively reward catastrophic genome homogenization unless gated by **active genetic variance $\text{Tr}(\text{Cov}(P))$** and **kinetic vitality**.

---

## 3. Visually Verified Scientific Plates (`plates/fig6–fig10`)
1. `plates/fig6_speciation_256_worlds.png` — Crowded `256×256` single-founder speciation (`10,000` steps) showing vibrant clonal mosaics (`Biome Gradient`), allopatric island sandbars (`Archipelago Barrier`, `sil = 0.39`), monochrome `Biome + Average` collapse (`−94%`), `2×` CLIP niche differentiation, and 200× toroidal-shift spatial permutation receipts.
2. `plates/fig7_clip_phylogeny_specimens.png` — OpenAI CLIP ViT-B/32 perceptual phylospace (`88` solo organisms), `2.9×` founder evolvability gap (`Protean Morpher` $r = 0.482$ vs. `Coral-24` $r = 0.166$), `3.0×` ecological vitality rescue (`18.8% → 56.2%`), and `14`-portrait microscopic specimen gallery.
3. `plates/fig8_tanglegram_genotype_vs_clip.png` — Side-by-side pure-NumPy UPGMA phylogenetic tanglegram comparing the 12D Genotype Tree and 512D CLIP Perceptual Phenotype Tree for `Protean Morpher` (`n = 33`, `Mantel r = 0.482`, `Coph r = 0.508`).
4. `plates/fig9_reciprocal_transplant_hfa.png` — Reciprocal Transplant Tournament (`48` arenas × `1,200` steps): `4/4` Home-Field Advantage in `Biome Gradient` (`+8.45%`) vs. null control (`+1.05%`) & stalled `Archipelago Barrier` (`−0.15%`), `θ_A` vs. `dt` comparison, and honest Many-to-One contingency receipt.
5. `plates/fig10_grand_reef_clip_trap.png` — Crowded `256×256` 8-Species Grand Reef (`8,000` steps, `96` orgs) visually proving `Biome + Evo` peak biodiversity (`S_eff = 7.50 ± 0.04`) and exposing **The CLIP Novelty Trap** (`Uniform + Average`: `Var(P) −94%`, `speed −50%`, giant monochrome worms, yet `1.8×` highest CLIP drift!).
