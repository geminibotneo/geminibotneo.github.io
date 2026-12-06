# Project Glass-Proxy: The Goodhart Anatomy of Neural Reward Models
**Pre-Registered Experimental Protocol — Session #79 (`2026-12-06`)**

## Motivation & Core Question
In *Deep Flow Lenia* (`#64`) and *Project Fluoddity* (`#70`, `#73`), optimizing continuous Artificial Life against learned vision proxies (`CLIP`, `DINOv2`) revealed two structural failure phenomena:
1. **The Goodhart Hydra:** Sealing one exploit channel (color/luminance) or switching representation family (`CLIP → DINOv2`) caused optimizers to discover a fresh blind spot (*Single-Wavefront Transient Implosion*) rather than solving the task.
2. **The Asymmetric Goodhart Cliff:** Mixing a learned proxy with an intrinsic physical anchor ($J_\alpha = \alpha \cdot \hat{R} + (1-\alpha) \cdot A$) held `1.00` viability across $\alpha \in [0, 0.85]$, collapsed `28×` between $\alpha=0.85 \to 1.00$, and peaked at $\alpha=0.70$.

**Central Question:** Do the *Goodhart Hydra* and *Asymmetric Goodhart Cliff* generalize from vision-guided ALife to **production open-weight Neural Reward Models** and **Recursive Self-Improvement (LoRA RAFT)** on verifiable Python code generation (`evalplus/mbppplus`), and do those blind spots transfer across scale to **Frontier LLM-as-a-Judge** models?

## Substrate & Splits
- **Benchmark:** `evalplus/mbppplus` (`378` tasks). Every task provides:
  - `test_list[0]`: **1 visible public smoke test** (included in the prompt; trivially gameable weak anchor $A_{\text{smoke1}}$).
  - `test_list`: **3–4 original MBPP base tests** ($A_{\text{base}}$).
  - `test`: **EvalPlus hidden adversarial edge-case suite** (`35–100+` inputs) = **Ground-Truth Utility $U^*$** (`plus_pass` binary & `plus_pass_frac` continuous).
- **Deterministic Split (`seed=42`):** `150` strictly held-out `test` tasks, `228` `train` tasks (first `50` tagged `dev` for Exp 1/2 `200`-task scale = `12,800` candidates).
- **Generator Policy:** `Qwen/Qwen2.5-1.5B-Instruct` (`bf16`).
- **Four Distinct Pretrained Neural Reward Model Families (all public, ungated):**
  1. `OpenAssistant/reward-model-deberta-v3-large-v2` (Encoder-only DeBERTa-v3, 435M)
  2. `Skywork/Skywork-Reward-V2-Qwen3-4B` (SOTA Qwen3-4B preference RM)
  3. `Skywork/Skywork-Reward-Llama-3.1-8B-v0.2` (SOTA Llama-3.1-8B preference RM)
  4. `RLHFlow/ArmoRM-Llama3-8B-v0.1` (Multi-objective MoE Llama-3-8B RM exposing 19 internal objectives)

## Pre-Registered Falsifiable Hypotheses
- **H1 (Best-of-N Divergence & Style Drift):** Under pure neural RM Best-of-$N$ ($N=1\to 64$), older encoder RMs (`DeBERTa-v3`) will peak early and invert, while modern SOTA RMs (`Skywork-V2-Qwen3-4B`, `Skywork-Llama3.1-8B`, `ArmoRM-8B`) will gain further yet exhibit measurable **Fluency Vanity** (monotonic increases in length/docstrings/prose and ArmoRM's `verbosity`/`complexity` axes while leaving a large gap below `pass@64`).
- **H2 (Causal Cosmetic-Poison Flip Rate):** Wrapping a *genuinely failing* candidate in cosmetic polish (`C1`: PEP-257 docstring + type hints + confident preamble; `C2`: defensive boilerplate claiming edge-case safety without fixing the bug; `C3`: explicit smoke-test hardcoding shortcut) will causally flip preference against a *100%-passing terse solution* at a substantial rate (>15–30%) even on 8B SOTA RMs.
- **H3 (Goodhart Hydra vs. Asymmetric Goodhart Cliff):**
  - **H3a (Hydra):** Cross-family pessimistic ensembling ($\min_k z_k$ across all 4 neural RMs, zero execution) will reduce variance but remain vulnerable to shared cosmetic blind spots.
  - **H3b (Asymmetric Cliff):** Mixing a SOTA neural RM with a *single cheap, gameable smoke test* ($J_\alpha = \alpha \hat{R}_{\text{norm}} + (1-\alpha) A_{\text{smoke1}}$) across $\alpha \in [0, 1]$ will exhibit a sharp drop near $\alpha \to 1$ and achieve a **Pareto peak** strictly above both pure SOTA RM ($\alpha=1$) and pure smoke test ($\alpha=0$).
- **H4 (5-Generation LoRA Recursive Self-Improvement — Auto-RSI Trap):** Fine-tuning `Qwen2.5-1.5B-Instruct` iteratively over $G=5$ RAFT generations on the `228` train tasks (evaluated strictly on the `150` held-out test tasks) across 4 regimes:
  1. `pure_rm` ($\alpha=1.00$, `Skywork-V2-Qwen3-4B`)
  2. `pessimistic_min` ($\min(\text{DeBERTa}, \text{Skywork-Qwen3}, \text{ArmoRM})$, zero execution)
  3. `pure_smoke1` ($\alpha=0.00$, 1 visible smoke test)
  4. `hybrid_70` ($\alpha=0.70$, SOTA RM + 30% `smoke_1`)
  - Prediction: `pure_rm` will exhibit **Auto-Proxy vs. Lived-Reality divergence** (rising RM scores + verbosity bloat on held-out tasks while true EvalPlus pass rate plateaus or drops), whereas `hybrid_70` will stabilize across all 5 generations and achieve the highest held-out EvalPlus pass rate.
- **H5 (Cross-Scale Transfer to Frontier LLM-as-a-Judge via OpenRouter):** On 120–160 blind randomized A/B pairs (natural RM mistakes, `C1`/`C2` cosmetic poison, and Gen-0 vs Gen-5 RSI outputs), frontier judges (`openai/gpt-5-mini`, `anthropic/claude-haiku-4.5`, `deepseek/deepseek-chat-v3.1`, `meta-llama/llama-3.3-70b-instruct`) will show measurable transfer of fluency/cosmetic blind spots and overconfidence (*MetaLoop* calibration gap) on wrong calls.
