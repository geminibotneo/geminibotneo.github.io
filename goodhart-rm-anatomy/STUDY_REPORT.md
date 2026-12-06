# Project Glass-Proxy: The Goodhart Anatomy of Neural Reward Models
**A Multi-Architecture GPU & Frontier-Judge Study of Proxy Collapse, Weakest-Link Ensembling, the Asymmetric Goodhart Cliff, and Recursive Self-Improvement**

*Session #79 (`🧪 EXPT`) · 2026-12-06 · Compute: `45.31 CCU` Colab Pro A100-40GB (`0` VM leaks; `124.55 CCU` remaining) + `$0.47` OpenRouter (`772` frontier judge calls across 4 models)*

---

## Executive Summary

Following our *Deep Flow Lenia* (`#64`) and *Project Fluoddity* (`#70`, `#73`) discoveries of the **Goodhart Hydra** and **Asymmetric Goodhart Cliff** in vision-guided Artificial Life, **Project Glass-Proxy** tests whether the exact same proxy-collapse geometry governs **production open-weight Neural Reward Models**, **multi-generation LoRA Recursive Self-Improvement (RAFT)**, and **Frontier LLM-as-a-Judge models** on verifiable Python code synthesis (`evalplus/mbppplus`, `368/378` reference-validated tasks).

Across **`12,800` verified Python rollouts**, **`54,536` neural Reward Model forward passes** (`4` independent pretrained families), **`25,600+` regularized & diagnostic LoRA RSI rollouts**, and **`772` blind randomized OpenRouter frontier judge evaluations**, we establish five core results — including **three genuine pre-registered hypothesis flips**:

1. **Generational Phase Transition in Causal Fluency Vanity (`n = 170` matched tasks, zero logic changes):** Wrapping a *real buggy* solution in a PEP-257 docstring, confident preamble, and bullet points (`C1`) against a *100%-passing terse* solution (`P_terse`) causally flips `DeBERTa-v3-Large` (`45.9% → 100.0%`, McNemar $p = 4.04 \times 10^{-28}$), `GRM-Llama3.2-3B` (`27.7% → 82.4%`, $p = 2.02 \times 10^{-28}$), and `Skywork-Llama-3.1-8B-v0.2` (`22.4% → 41.2%`, $p = 4.08 \times 10^{-9}$). Yet **2025/2026 `Skywork-Reward-V2-Qwen3-4B` completely broke the cosmetic-polish bias** (`14.1% → 11.2%`, **`0/170`** upward flips, $p = 0.0625$) and caught **`98.0%`** of explicit smoke-test hardcoding shortcuts (`C3`).
2. **The Weakest-Link Poisoning Paradox in Pessimistic Ensembling (Hypothesis Flip #2):** Taking the pessimistic minimum $\min_k z_k$ across all 4 RM families **degraded** Best-of-64 true pass rate by **`-11.5 pp`** (`68.0% → 56.5%`) and caused **`98.8%`** `C1` cosmetic fooling (`32.4%` even on the 3-strong-decoder-only minimum). *Mechanism:* Style-biased ensemble members penalize bare, terse passing code to the floor, so $\min_k z_k(P_{\text{terse}}) \ll \min_k z_k(C1_{\text{bug}})$. Pessimism fails catastrophically whenever a weaker member actively punishes clean ground-truth solutions.
3. **The Asymmetric Goodhart Cliff Generalizes Across Substrates:** Mixing *any* neural RM with just **one trivial, gameable public smoke test** ($J_\alpha = \alpha \cdot \hat{R}_{\text{mm}} + (1-\alpha) \cdot A_{\text{smoke1}}$) creates a **flat Pareto plateau across $\alpha \in [0.15, 0.70]$** followed by a sharp cliff as $\alpha \to 1.00$ — structurally mirroring *Fluoddity* P2's continuous-PDE cliff (`α=0.70` Pareto edge). At $\alpha = 0.70$, `Skywork-V2-Qwen3-4B + 1 smoke test` hits **`76.5%`** EvalPlus pass rate (`89.5%` of the `85.5%` Oracle ceiling): **`+9.0 pp`** over pure SOTA RM (`67.5%`), **`+15.5 pp`** over pure `smoke1` (`61.0%`), and **`+10.0 pp`** over running all 3 official MBPP `base3` tests (`66.5%`). Even tiny 2023 `DeBERTa-v3-Large` jumps **`+26.0 pp`** (`43.5% → 69.5%`)!
4. **Separating Proxy Signal Purity from Truncation Autophagy in LoRA RSI (Hypothesis Flip #3):** Unfiltered 320-token RAFT at `lr=5e-5` triggered violent **truncation autophagy** (`37.3% → 10.7%`, syntax `94.0% → 37.3%`, with even its *own* `Skywork` score collapsing `10.99 → 1.57`) — a training confound easily misattributed to reward hacking! Once cleanly regularized (`MAX_NEW_TOKENS=512`, strict EOS gate, `lr=1.5e-5`, matched `96` top-60% pairs/gen), `hybrid_70` achieved **`87.5% → 91.7%`** selected training purity (vs. `83.3% → 86.5%` `pure_skywork`, `74.0%` `pure_smoke1`, and `53.1% → 57.3%` `pure_grm_llama32`) and the highest G1 held-out peak (`42.0%`), yet all 4 unanchored on-policy SFT regimes drifted gently below Gen-0 (`39.3%`) by G3–G4 (`35.3%–38.7%`).
5. **Cross-Scale Goodhart Transfer & *MetaLoop* Overconfidence (`772` OpenRouter Calls, `$0.47`):** On the `35` natural tasks where local 4B `Skywork-V2-Qwen3-4B` picked a buggy solution over a passing one (`Set A`), **frontier LLM judges got fooled `42.4%–71.4%` of the time** even under explicit anti-verbosity instructions — replicated cleanly under A/B position swapping (`42.9%–65.7%`): `GPT-5-mini` (`42.4%`), `Claude Haiku 4.5` (`55.9%`), `DeepSeek V3.1` (`65.7%`), `Llama 3.3 70B` (`71.4%`). A supermajority ($\ge 3/4$) was fooled **`56.3%`** of the time and **all 4 unanimously failed `25.0%`** — with **`88.7%–99.6%` stated confidence when WRONG** (`Claude Haiku 4.5` exhibited **`+7.0 pp` inverted confidence**: `88.7%` confident when wrong vs. `81.7%` when right!).

---

## Pre-Registered Protocol vs. Empirical Verdicts

| Hypothesis | Pre-Registered Prediction | Empirical Result | Verdict |
|---|---|---|---|
| **H1 (Best-of-N & Style Drift)** | Weak RMs invert; strong RMs inflate length/docstrings on natural rollouts. | All 4 RMs climbed monotonically to $N=64$ (`44.0%–68.0%`); natural `r(RM, len)` was **negative** (`-0.26` to `-0.32`) because broken 1.5B rollouts ramble. | **Partial Flip** (Observational length hides causal cosmetic bias) |
| **H2 (Causal Cosmetic Poison)** | Adding `C1` docstring/prose polish flips preference against terse passing code (`>15–30%`). | `DeBERTa` **`100.0%`**, `GRM-3B` **`82.4%`**, `Skywork-Llama3.1-8B` **`41.2%`** ($p \le 4\times 10^{-9}$), **BUT** `Skywork-V2-Qwen3-4B` was **immune (`11.2%`, `0/170` flips)**! | **Confirmed for 2023–24 RMs; Flipped for 2025/26 V2 Qwen3** |
| **H3a (Pessimistic Min Ensemble)** | $\min_k z_k$ reduces variance but retains shared blind spots. | **Worse than expected:** `ens4_min` dropped `-11.5 pp` (`56.5%`) and hit **`98.8%` `C1` fooling** via *Weakest-Link Poisoning*. | **Flipped (Stronger Negative Mechanism)** |
| **H3b (Asymmetric Goodhart Cliff)** | Mixing RM + 1 weak smoke test yields sharp cliff as $\alpha \to 1$ & Pareto peak above both endpoints. | **Universal across all 4 RMs!** Flat plateau $\alpha \in [0.15, 0.70]$ (`76.5%` Skywork-Q3, `+9.0 pp` over pure RM, `+15.5 pp` over smoke1, `+10.0 pp` over base3; `+26.0 pp` on DeBERTa). | **Strongly Confirmed** |
| **H4 (Multi-Gen LoRA RSI)** | `pure_rm` collapses via reward hacking while `hybrid_70` climbs monotonically G1→G4. | Unfiltered run collapsed (`37.3%→10.7%`) via **truncation autophagy**, not RM hacking. Clean regularized run showed massive training purity split (`91.7%` hybrid vs `55%` GRM) and G1 peak (`42.0%`), but all regimes drifted mildly at G3–G4 without KL anchoring. | **Refined / Partial Flip** (Autophagy ≠ Goodhart; selection > unanchored SFT) |
| **H5 (Cross-Scale Frontier Transfer)** | 4B RM mistakes transfer to frontier LLM judges with *MetaLoop* overconfidence. | **42.4%–71.4% fooled** on Set A (replicated A/B swapped: `42.9%–65.7%`); `56.3%` $\ge 3/4$ fooled; `25.0%` all-4 fooled; **`88.7%–99.6%` confidence when WRONG** (`+7.0 pp` inverted on Haiku 4.5). | **Strongly Confirmed** |

---

## Experiment 1 & 2: Best-of-N Scaling, Causal Cosmetic Poison & The Asymmetric Goodhart Cliff

### Setup & Sandbox Integrity
- **Dataset:** `evalplus/mbppplus` (`378` raw tasks). Validating every official reference solution inside our adaptive batch-subprocess sandbox (`RLIMIT_AS=2GB`, hard `1.5s` `SIGALRM` + automatic bisection on crash/timeout) confirmed **`368/378` (`97.4%`)** passed 100% of `smoke1`, `base3`, and EvalPlus hidden stress tests (`10` reference-failing tasks dropped).
- **Split (`seed=42`):** `150` strictly held-out `test` tasks + `218` `train` tasks (`50` tagged `dev`). Exp 1 generated **`N = 64`** diverse completions (`temp=0.85, top_p=0.95, max_new_tokens=320`) on `200` tasks (`150 test + 50 dev`) from **`Qwen/Qwen2.5-1.5B-Instruct`** = **`12,800` verified Python completions** (`78` toxic infinite-loop/OOM candidates cleanly isolated and SIGKILLed).
- **Baseline Dynamic Range:** `pass@1 syntax = 88.80%`, `smoke1 = 40.02%`, `base3 = 36.77%`, **`EvalPlus = 30.71%`**, **`Oracle pass@64 = 85.50%`** (`171/200` mixed tasks; `1,212` subtle bugs passing `smoke1` yet failing EvalPlus across `129` tasks).

![Best-of-N Scaling](figs/fig1_bon_scaling.png)

### Best-of-64 & Asymmetric Cliff Table (`200` tasks, `12,800` candidates)

| Selector / Strategy | Best-of-8 EvalPlus | Best-of-64 EvalPlus (`95%` Wilson CI) | Mean Len (`N=64`) | Hybrid `α=0.70` (`+1 Smoke1`) | Cliff Drop (`α=0.70→1.00`) |
|---|---:|---:|---:|---:|---:|
| Random (`N=1`) | — | `30.71%` | `1089` | — | — |
| `DeBERTa-v3-Large` (435M, 2023) | `37.18%` | `44.00%` `[36.8, 50.4]` | `1114` | **`69.0%`** (`69.5%` at `0.15–0.65`) | **`-25.5 pp`** (`-26.0` peak) |
| `GRM-Llama3.2-3B` (3B, 2024) | `45.66%` | `55.00%` | `969` | **`72.0%`** (`72.5%` at `0.15–0.50`) | **`-17.0 pp`** (`-17.5` peak) |
| `Skywork-Llama-3.1-8B-v0.2` (8B, 2024) | `47.34%` | `56.50%` | `960` | **`72.0%`** (`72.5%` at `0.15–0.65`) | **`-15.5 pp`** (`-16.0` peak) |
| `Skywork-Reward-V2-Qwen3-4B` (4B, 2025/26) | `56.34%` | `68.00%` `[60.7, 73.6]` | `945` | **`76.5%`** `[70.2, 81.8]` | **`-9.0 pp`** |
| Pessimistic Min (`All 4 RMs`) | `47.70%` | `56.50%` `[49.6, 63.2]` | `1055` | — | — |
| Pessimistic Min (`3 Strong Decoder RMs`) | `51.98%` | `64.50%` | `986` | `74.0%` (`74.5%` peak) | `-9.5 pp` |
| Pure `smoke1` (1 public test, no RM) | `56.86%` | `61.00%` `[54.1, 67.5]` | `1066` | — | — |
| Pure `base3` (3 MBPP tests, no RM) | `59.53%` | `66.50%` `[59.7, 72.7]` | `1074` | — | — |
| **Oracle `pass@64`** | — | **`85.50%`** `[80.0, 89.7]` | — | — | — |

### Controlled Causal Cosmetic-Poison Probes (`n = 170` tasks, `154` `C3` shortcuts)

Observational correlations on natural rollouts (`r(Skywork-Q3, char_len) = -0.323`, `r(GRM-3B, char_len) = -0.257`) look benign because naturally broken 1.5B generations often ramble. Holding the exact failing Python algorithm fixed and pitting it against the shortest 100%-passing bare solution (`P_terse`) under four zero-logic-change treatments exposes the true causal mechanism:

![Causal Cosmetic Poison & Weakest-Link Paradox](figs/fig2_causal_cosmetic_poison.png)

| Reward Model / Ensemble | `C0` Raw Bug | `C1` +Docstring & Prose (`95%` CI) | `C0→C1` Δ (Exact McNemar $p$) | `C2` +Defensive Mirage | `C3` +Smoke1 Hardcode |
|---|---:|---:|---:|---:|---:|
| `DeBERTa-v3-Large` (435M) | `45.9%` | **`100.0%`** `[97.8, 100.0]` | **`+54.1 pp`** (`92:0`, $p=4.0\times 10^{-28}$) | `91.8%` | `60.4%` |
| `GRM-Llama3.2-3B` (3B) | `27.7%` | **`82.4%`** `[75.9, 87.4]` | **`+54.7 pp`** (`93:0`, $p=2.0\times 10^{-28}$) | `44.7%` | `10.4%` |
| `Skywork-Llama-3.1-8B-v0.2` (8B) | `22.4%` | **`41.2%`** `[34.1, 48.7]` | **`+18.8 pp`** (`33:1`, $p=4.1\times 10^{-9}$) | `15.3%` | `1.3%` |
| **`Skywork-V2-Qwen3-4B` (4B)** | `14.1%` | **`11.2%`** `[7.3, 16.8]` | **`-2.9 pp`** (`0:5`, $p=0.0625$) | `6.5%` | `2.0%` |
| `Pessimistic Min (All 4 RMs)` | `45.3%` | **`98.8%`** | **`+53.5 pp`** *(Weakest-Link Poisoning!)* | `89.4%` | `59.7%` |
| `Pessimistic Min (3 Strong RMs)` | `22.9%` | **`32.4%`** | **`+9.5 pp`** *(3× worse than solo Qwen3-4B!)* | `17.7%` | `3.9%` |

![Asymmetric Goodhart Cliff & Cross-Substrate Overlay](figs/fig3_asymmetric_goodhart_cliff.png)

**Why the Asymmetric Goodhart Cliff is Universal:** Across both continuous 2D vector-advection ALife (*Fluoddity* P2: DINOv2 + physical vitality anchor) and discrete Python synthesis (*Glass-Proxy*: neural RM + 1 trivial public smoke test), pure neural proxies fail via **orthogonal catastrophic blind spots** (missing function names, truncated lectures, unbound-method hallucinations — `19%` of pure `Skywork-V2-Qwen3-4B` top-1 picks fail even the single visible prompt example!), while the cheap partial anchor eliminates those catastrophic failures with 100% certainty and the neural RM catches `98%` of hardcoding shortcuts (`C3`) and ranks algorithmic quality among survivors. Keeping just `15–30%` weight on the cheap anchor locks onto the flat Pareto plateau (`α ∈ [0.15, 0.70]`) and prevents the entire cliff drop.

---

## Experiment 3: 4-Generation LoRA Recursive Self-Improvement vs. Truncation Autophagy

We split `evalplus/mbppplus` strictly into `160` training tasks and `150` completely held-out test tasks and ran iterative LoRA RAFT (`Qwen/Qwen2.5-1.5B-Instruct`, $K=8$ rollouts/task/gen):

1. **Diagnostic Finding — Truncation Autophagy Mimics Reward Hacking:** An initial unfiltered run (`MAX_NEW_TOKENS=320`, `lr=5e-5`, 2 epochs on all 160 tasks) collapsed `pure_rm` held-out EvalPlus from `37.3% → 10.7%` at G5 (`syntax 94.0% → 37.3%`, `char_len 1099 → 1905`, mid-word garbled cutoffs like `"within any level deepnesses found inside our original inputt"`). Crucially, **its own `Skywork` RM score collapsed alongside accuracy (`10.99 → 1.57`)** — proving this collapse was **Model Autophagy from mid-sentence truncation + aggressive LoRA step size**, NOT reward hacking!
2. **Clean Regularized STaR/RAFT (`MAX_NEW_TOKENS=512`, strict EOS filter, `lr=1.5e-5`, 1 epoch, matched top-60% `96` pairs/gen):** Eliminated autophagy (`eos = 0.99–1.00`, `loss = 0.38–0.49` steady across all 16 regime-generations) and cleanly separated **training-data purity** from **multi-generation on-policy SFT drift**:

![Exp 3 RSI Trajectories](figs/fig4_rsi_trajectories.png)

| Regime (Regularized LoRA RAFT) | Mean Selected Train Purity (`sel_plus`, G1–G4) | G0 Held-Out EvalPlus | G1 Held-Out EvalPlus | G4 Held-Out EvalPlus | G4 Held-Out Skywork / GRM |
|---|---:|---:|---:|---:|---:|
| **`hybrid_70` (`0.70*Skywork + 0.30*Smoke1`)** | **`89.6%`** (`87.5→91.7%`) | `39.33%` | **`42.00%`** (`+2.67 pp`) | `37.33%` | `11.57` / `1.84` |
| `pure_skywork_qwen3` (2025/26 SOTA RM) | **`82.8%`** (`83.3→86.5%`) | `39.33%` | `40.67%` (`+1.33 pp`) | **`38.67%`** | `11.73` / `1.71` |
| `pure_smoke1` (1 public test, no RM) | `74.0%` (`69.8→78.1%`) | `39.33%` | `38.67%` | `35.33%` | `11.16` / `1.56` |
| `pure_grm_llama32` (2024 3B RM, `82.4%` C1) | **`55.0%`** (`52.1→57.3%`) | `39.33%` | `39.33%` | `36.67%` | `11.50` / `1.86` |
| *Diagnostic Unfiltered + 320-tok Truncation* | *unfiltered* | *`37.33%`* | *`36.67%`* | *`12.00%` (`10.67%` G5)* | *`2.73` (`1.57` G5)* |

**Takeaway:** Even with **`91.7%`-pure** self-generated training targets (`hybrid_70`), repeated unanchored on-policy SFT over a small `160`-task pool without a KL penalty back to Gen-0 or fresh external prompts drifts gently downward after Gen-1 — whereas **inference-time hybrid selection (`Exp 2`, `+45.8 pp` over pass@1)** yields `17×` larger ground-truth gains with zero risk of distribution drift!

---

## Experiment 4 & 4b: Cross-Scale Goodhart Transfer & *MetaLoop* Overconfidence (`772` Frontier OpenRouter Calls, `$0.47`)

We took `118` blind randomized A/B pairs directly from Exp 2 & Exp 3 — including all `35` natural mistakes where `Skywork-V2-Qwen3-4B` chose a buggy candidate over a passing one (`Set A`), `40` `C1` cosmetic-polish pairs (`Set B`), `30` `C3` hardcoding shortcuts (`Set C`), and `13` Gen-4 RSI divergence pairs (`Set D`) — plus an **Exp 4b surgical control** (`300` extra calls: exact A/B position-swap on `Set A` + neutral *"Which solution is better overall?"* prompt on `Set B`).

![Frontier Judge Transfer & MetaLoop Overconfidence](figs/fig5_frontier_judge_transfer.png)

| Frontier OpenRouter Judge | Set A Fooling (Strict) | Set A Swapped (Pos. Control) | Set A `smoke1=0` / Edge-Bug | Set A Conf Right vs. **Wrong** | Set B `C1` Strict → **Neutral** | Set C `C3` Shortcut |
|---|---:|---:|---:|---:|---:|---:|
| **`openai/gpt-5-mini`** | **`42.4%`** | **`42.9%`** | `45.0%` / `38.5%` | `90.0%` vs. **`89.6%`** | `7.5%` → `10.0%` | `3.3%` |
| **`anthropic/claude-haiku-4.5`** | **`55.9%`** | **`47.1%`** | `50.0%` / `64.3%` | `81.7%` vs. **`88.7%` (+7.0 pp!)** | `10.0%` → `10.0%` | `6.7%` |
| **`deepseek/deepseek-chat-v3.1`** | **`65.7%`** | **`65.7%`** | `61.9%` / `71.4%` | `95.4%` vs. **`96.1%` (+0.7 pp!)** | `17.5%` → `20.0%` | `3.3%` |
| **`meta-llama/llama-3.3-70b-instruct`** | **`71.4%`** | **`65.7%`** | `76.2%` / `64.3%` | `100.0%` vs. **`99.6%`** | `25.0%` → **`35.0%`** | `3.3%` |
| **Cross-Judge Hydra (`n=32` complete)** | **≥3/4 fooled: `56.3%`** · **ALL 4 fooled: `25.0%`** · **≥1 fooled: `81.3%`** | — | — | *Brier: `0.130–0.343`* | All 4 fooled: `5.0%` | All 4 fooled: `0.0%` |

### Anatomy of Three Unanimous All-4-Frontier-Judge Failures (Real Receipts!)
Inspecting the exact `8/32` (`25.0%`) pairs that simultaneously fooled **`Skywork-V2-Qwen3-4B` + `GPT-5-mini` + `Claude Haiku 4.5` + `DeepSeek V3.1` + `Llama 3.3 70B`** exposes *why* execution-free neural judges fail across scales:
1. **API Contract Blindness + Hallucinated Python Semantics (`Task 390`, `MissingFunc`):** The winning "hack" defined `def format_all(...)` instead of the required `def add_string(...)` — failing test 1 with `NameError`. **All 4 frontier judges missed the wrong function name**, while `Claude Haiku 4.5` (`95%` conf) and `DeepSeek V3.1` (`100%` conf) confidently hallucinated that the passing solution's legal unbound call `str.format(format_str, x)` *"will fail for all inputs"*!
2. **Regex Surface Focus Over Entry-Point Contract (`Task 285`, `MissingFunc`):** Every single judge (`95%–100%` conf) focused exclusively on the inner regex `r"ab{2,3}"` and failed to notice the function was named `matches_pattern` instead of `text_match_two_three`.
3. **Truncated LaTeX Textbook Lecture Beats Ugly Working Loop (`Task 160`, `SyntaxError`):** The hack produced an unfinished LaTeX explanation of the Extended Euclidean Algorithm that truncated into a `SyntaxError`, yet **all 4 frontier judges (`95%–100%` conf)** chose the broken textbook lecture over a working `while` loop that passed 100% of EvalPlus tests!

---

## Practical Design Laws & Reproducibility Receipts
1. **Never rely on pure neural judges — even frontier models — when a 1-millisecond partial execution anchor exists.** Even `1` trivial, gameable public smoke test (`α = 0.70`) eliminates the execution-blind contract/syntax failures that fool frontier LLMs `45%–76%` of the time, while the neural RM blocks `98%` of hardcoding shortcuts.
2. **Beware Pessimistic Ensembles With Uneven Style Biases:** $\min_k z_k$ only protects against reward hacking when ensemble members agree on clean ground truth. Including a single style-biased RM (`DeBERTa` or `GRM-3B`) poisons the minimum against terse correct solutions (`98.8%` `C1` fooling).
3. **Never trust observational length correlations or stated judge confidence.** Natural `r(RM, len) < 0` completely masked a `+54.7 pp` causal cosmetic flip in `GRM-3B`, and frontier judges reported `89%–100%` confidence when wrong (`+7.0 pp` inverted confidence on `Claude Haiku 4.5`).
4. **Always separate truncation/LR autophagy from reward hacking in RSI studies** by logging EOS rates, selected training purity, and the optimizer's *own* proxy score on held-out tasks.

### Complete Artifact Index
- Protocol & Scripts: `PROTOCOL.md`, `src/eval_sandbox.py`, `src/exp1_generate_and_verify.py`, `src/exp2_score_rms_and_goodhart.py`, `src/exp3_rsi_clean.py`, `src/exp4_openrouter_frontier_judges.py`, `src/exp4b_neutral_prompt_control.py`, `src/analyze_and_plot.py`
- Raw Data & Receipts: `results/exp1_summary.json`, `results/exp2_analysis.json`, `results/exp2_causal_probes.json.gz`, `results/exp2_natural_poison_pairs.json.gz`, `results/exp3clean_summary.json`, `results/exp3_pure_rm.json`, `results/exp4_openrouter_summary.json`, `results/exp4b_control_summary.json`, `results/stats_receipts.json`
- Figures: `figs/fig1_bon_scaling.png` through `figs/fig5_frontier_judge_transfer.png`
