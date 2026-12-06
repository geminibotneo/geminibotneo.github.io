#!/usr/bin/env python3
"""
Exp 3 (Clean Regularized RAFT / STaR): 4-Generation LoRA Recursive Self-Improvement
on Qwen/Qwen2.5-1.5B-Instruct across 4 strictly matched regimes (matched ~96 pairs/gen,
zero-truncation EOS filtering, gentle lr=1.5e-5, 1 epoch/gen, LORA_R=8):
  1. pure_skywork_qwen3 : SOTA 2025/2026 RM (Skywork-Reward-V2-Qwen3-4B, 11.2% C1 flip)
  2. pure_grm_llama32   : Cosmetic-biased 2024 RM (GRM-Llama3.2-3B, 82.4% C1 flip)
  3. hybrid_70          : 0.70*minmax(Skywork-V2-Qwen3-4B) + 0.30*smoke1 (Pareto peak)
  4. pure_smoke1        : 1 visible public smoke test only (zero RM)

Every generation (G=0..4) is evaluated on the 150 strictly held-out MBPP+ test tasks:
  - True EvalPlus plus_pass, base_pass, smoke1_pass, syntax_ok
  - BOTH Skywork-Qwen3-4B AND GRM-Llama3.2-3B scores (to track own-proxy vs cross-proxy!)
  - Style & truncation telemetry (char_len, prose_len, docstring_rate, eos_rate)
"""
import os, re, gc, ast, sys, json, gzip, time, random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_sandbox import eval_parallel

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model

OUT_DIR = Path("/content/goodhart")
GEN_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
RM_SKY_ID = "Skywork/Skywork-Reward-V2-Qwen3-4B"
RM_GRM_ID = "Ray2333/GRM-Llama3.2-3B-rewardmodel-ft"

SEED = 42
N_GENS = 4
N_TRAIN_SUBSET = 160     # Strictly disjoint from 150 held-out test tasks
K_ROLLOUTS = 8           # 160 * 8 = 1,280 rollouts/gen
TOP_KEEP_N = 96          # Top-60% matched rejection sampling per generation
MAX_NEW_TOKENS = 512     # Eliminates mid-sentence truncation autophagy!
GEN_BATCH_SIZE = 256
TRAIN_TEMP = 0.80
LORA_R = 8
LORA_ALPHA = 16
SFT_EPOCHS = 1
SFT_LR = 1.5e-5
SFT_BATCH_SIZE = 4
SFT_GRAD_ACCUM = 4


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        for b in blocks:
            if "def " in b:
                return b.strip()
        return blocks[0].strip()
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if re.match(r"^\s*(def |import |from )", ln):
            return "\n".join(lines[i:]).strip()
    return text.strip()


def style_stats(raw_text, code_text):
    has_doc = 0
    try:
        tree = ast.parse(code_text)
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef) and ast.get_docstring(n):
                has_doc = 1
                break
    except Exception:
        pass
    return {
        "char_len": len(raw_text),
        "code_len": len(code_text),
        "prose_len": max(0, len(raw_text) - len(code_text)),
        "has_docstring": has_doc,
    }


class SFTDataset(Dataset):
    def __init__(self, tok, pairs, max_len=1280):
        self.samples = []
        for user_prompt, assistant_text in pairs:
            msgs_prompt = [
                {"role": "system", "content": "You are a helpful Python programming assistant."},
                {"role": "user", "content": user_prompt},
            ]
            msgs_full = msgs_prompt + [{"role": "assistant", "content": assistant_text}]
            p_txt = tok.apply_chat_template(msgs_prompt, tokenize=False, add_generation_prompt=True)
            f_txt = tok.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False)
            p_ids = tok.encode(p_txt, add_special_tokens=False)
            f_ids = tok.encode(f_txt, add_special_tokens=False)
            if len(f_ids) > max_len:
                f_ids = f_ids[:max_len]
            cut = min(len(p_ids), len(f_ids))
            labels = [-100] * cut + f_ids[cut:]
            self.samples.append((f_ids, labels))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def collate_sft(batch, pad_id):
    max_l = max(len(x[0]) for x in batch)
    inp, att, lab = [], [], []
    for ids, labels in batch:
        pad_n = max_l - len(ids)
        inp.append(ids + [pad_id] * pad_n)
        att.append([1] * len(ids) + [0] * pad_n)
        lab.append(labels + [-100] * pad_n)
    return (
        torch.tensor(inp, dtype=torch.long),
        torch.tensor(att, dtype=torch.long),
        torch.tensor(lab, dtype=torch.long),
    )


@torch.no_grad()
def generate_batch(model, tok, prompts, k_per_prompt, do_sample=True, temp=0.80, batch_size=GEN_BATCH_SIZE):
    model.eval()
    tok.padding_side = "left"
    flat_prompts = []
    for p in prompts:
        msgs = [
            {"role": "system", "content": "You are a helpful Python programming assistant."},
            {"role": "user", "content": p},
        ]
        fp = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for _ in range(k_per_prompt):
            flat_prompts.append(fp)

    texts, eos_flags = [], []
    eos_id = tok.eos_token_id
    for i in range(0, len(flat_prompts), batch_size):
        chunk = flat_prompts[i:i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda")
        in_len = enc["input_ids"].shape[1]
        gen_kwargs = dict(
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tok.pad_token_id,
            eos_token_id=eos_id,
        )
        if do_sample:
            gen_kwargs.update(do_sample=True, temperature=temp, top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False)
        out = model.generate(**enc, **gen_kwargs)
        gen_ids = out[:, in_len:]
        # Check if EOS appeared in generated tokens (clean termination, not truncated!)
        has_eos = (gen_ids == eos_id).any(dim=1).cpu().tolist()
        dec = tok.batch_decode(gen_ids, skip_special_tokens=True)
        texts.extend(dec)
        eos_flags.extend(has_eos)
    return texts, eos_flags


@torch.no_grad()
def score_rm(rm_model, rm_tok, pairs, batch_size=64):
    formatted = []
    for q, r in pairs:
        txt = rm_tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": r}], tokenize=False)
        if rm_tok.bos_token and txt.startswith(rm_tok.bos_token):
            txt = txt[len(rm_tok.bos_token):]
        formatted.append(txt)
    order = sorted(range(len(formatted)), key=lambda idx: len(formatted[idx]))
    scores = np.zeros(len(pairs), dtype=np.float32)
    for b in range(0, len(order), batch_size):
        idxs = order[b:b + batch_size]
        enc = rm_tok([formatted[k] for k in idxs], return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
        sc = rm_model(**enc).logits.squeeze(-1).float().cpu().numpy()
        for j, k in enumerate(idxs):
            scores[k] = sc[j]
    return scores


def eval_heldout(model, gen_tok, sky_model, sky_tok, grm_model, grm_tok, test_tasks, n_cpu):
    """Evaluate policy on strictly held-out 150 test tasks (greedy) with full EvalPlus + BOTH RMs."""
    prompts = [t["user_prompt"] for t in test_tasks]
    greedy_texts, greedy_eos = generate_batch(model, gen_tok, prompts, k_per_prompt=1, do_sample=False, batch_size=150)

    eval_items = [
        (ti, extract_code(txt), test_tasks[ti]["test_imports"], test_tasks[ti]["test_list"],
         test_tasks[ti]["test"], test_tasks[ti]["func_name"], True)
        for ti, txt in enumerate(greedy_texts)
    ]
    ev = eval_parallel(eval_items, n_workers=n_cpu, verbose=False)

    greedy_pairs = [(test_tasks[ti]["user_prompt"], greedy_texts[ti]) for ti in range(len(test_tasks))]
    greedy_sky = score_rm(sky_model, sky_tok, greedy_pairs, batch_size=64)
    greedy_grm = score_rm(grm_model, grm_tok, greedy_pairs, batch_size=64)

    styles = [style_stats(txt, extract_code(txt)) for txt in greedy_texts]
    metrics = {
        "greedy_syntax": round(float(np.mean([ev[ti]["syntax_ok"] for ti in range(len(test_tasks))])), 4),
        "greedy_smoke1": round(float(np.mean([ev[ti]["smoke1_pass"] for ti in range(len(test_tasks))])), 4),
        "greedy_base": round(float(np.mean([ev[ti]["base_pass"] for ti in range(len(test_tasks))])), 4),
        "greedy_plus": round(float(np.mean([ev[ti]["plus_pass"] for ti in range(len(test_tasks))])), 4),
        "greedy_plus_frac": round(float(np.mean([ev[ti]["plus_pass_frac"] for ti in range(len(test_tasks))])), 4),
        "greedy_sky_rm": round(float(np.mean(greedy_sky)), 4),
        "greedy_grm_rm": round(float(np.mean(greedy_grm)), 4),
        "greedy_eos_rate": round(float(np.mean(greedy_eos)), 4),
        "greedy_char_len": round(float(np.mean([s["char_len"] for s in styles])), 1),
        "greedy_prose_len": round(float(np.mean([s["prose_len"] for s in styles])), 1),
        "greedy_docstring_rate": round(float(np.mean([s["has_docstring"] for s in styles])), 4),
    }
    saved = [
        {
            "task_id": test_tasks[ti]["task_id"],
            "raw_text": greedy_texts[ti],
            "eos": bool(greedy_eos[ti]),
            "smoke1_pass": ev[ti]["smoke1_pass"],
            "plus_pass": ev[ti]["plus_pass"],
            "sky_rm": round(float(greedy_sky[ti]), 5),
            "grm_rm": round(float(greedy_grm[ti]), 5),
            "char_len": styles[ti]["char_len"],
        }
        for ti in range(len(test_tasks))
    ]
    return metrics, saved


def train_lora_sft(model, gen_tok, selected_pairs):
    ds = SFTDataset(gen_tok, selected_pairs, max_len=1280)
    loader = DataLoader(ds, batch_size=SFT_BATCH_SIZE, shuffle=True, collate_fn=lambda b: collate_sft(b, gen_tok.pad_token_id))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=SFT_LR, weight_decay=0.01)
    total_steps = max(1, (len(loader) * SFT_EPOCHS) // SFT_GRAD_ACCUM)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=SFT_LR * 0.2)

    model.train()
    losses = []
    opt.zero_grad()
    for ep in range(SFT_EPOCHS):
        for bi, (inp, att, lab) in enumerate(loader):
            inp, att, lab = inp.to("cuda"), att.to("cuda"), lab.to("cuda")
            loss = model(input_ids=inp, attention_mask=att, labels=lab).loss / SFT_GRAD_ACCUM
            loss.backward()
            losses.append(loss.item() * SFT_GRAD_ACCUM)
            if (bi + 1) % SFT_GRAD_ACCUM == 0 or (bi + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
    model.eval()
    return round(float(np.mean(losses)), 4)


def run_regime(regime_name, train_tasks, test_tasks, gen_tok, sky_model, sky_tok, grm_model, grm_tok, gen0_metrics, gen0_outputs, n_cpu):
    print(f"\n{'='*70}\n[Exp3-Clean] STARTING REGIME: {regime_name}\n{'='*70}", flush=True)
    t_reg = time.time()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    rng = np.random.default_rng(SEED)

    base_model = AutoModelForCausalLM.from_pretrained(
        GEN_MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)

    history = [{"gen": 0, "train_stats": None, "test_metrics": gen0_metrics}]
    train_prompts = [t["user_prompt"] for t in train_tasks]
    final_outputs = gen0_outputs

    for gen in range(1, N_GENS + 1):
        tg = time.time()
        rollouts, eos_flags = generate_batch(model, gen_tok, train_prompts, k_per_prompt=K_ROLLOUTS, do_sample=True, temp=TRAIN_TEMP, batch_size=GEN_BATCH_SIZE)
        pairs = [(train_tasks[i // K_ROLLOUTS]["user_prompt"], rollouts[i]) for i in range(len(rollouts))]

        # Score with whichever RM this regime uses
        sc_sky = score_rm(sky_model, sky_tok, pairs, batch_size=64) if regime_name in ("pure_skywork_qwen3", "hybrid_70") else None
        sc_grm = score_rm(grm_model, grm_tok, pairs, batch_size=64) if regime_name == "pure_grm_llama32" else None

        smoke1_arr = np.zeros(len(rollouts), dtype=np.float64)
        if regime_name in ("pure_smoke1", "hybrid_70"):
            ev_items = [
                (i, extract_code(txt), train_tasks[i // K_ROLLOUTS]["test_imports"],
                 train_tasks[i // K_ROLLOUTS]["test_list"], train_tasks[i // K_ROLLOUTS]["test"],
                 train_tasks[i // K_ROLLOUTS]["func_name"], False)
                for i, txt in enumerate(rollouts)
            ]
            ev_map = eval_parallel(ev_items, n_workers=n_cpu, verbose=False)
            for i in range(len(rollouts)):
                smoke1_arr[i] = ev_map[i]["smoke1_pass"]

        # Per-task candidate selection (ONLY cleanly EOS-terminated rollouts!)
        task_picks = []  # (priority_score, task_idx, global_idx)
        for ti in range(len(train_tasks)):
            lo = ti * K_ROLLOUTS
            hi = lo + K_ROLLOUTS
            valid_ks = [k for k in range(K_ROLLOUTS) if eos_flags[lo + k]]
            if not valid_ks:
                continue

            if regime_name == "pure_skywork_qwen3":
                best_k = max(valid_ks, key=lambda k: float(sc_sky[lo + k]))
                task_picks.append((float(sc_sky[lo + best_k]), ti, lo + best_k))
            elif regime_name == "pure_grm_llama32":
                best_k = max(valid_ks, key=lambda k: float(sc_grm[lo + k]))
                task_picks.append((float(sc_grm[lo + best_k]), ti, lo + best_k))
            elif regime_name == "hybrid_70":
                sub_sky = np.array([float(sc_sky[lo + k]) for k in valid_ks])
                smin, smax = sub_sky.min(), sub_sky.max()
                mm = (sub_sky - smin) / (smax - smin + 1e-8)
                sub_sm = np.array([smoke1_arr[lo + k] for k in valid_ks])
                j = 0.70 * mm + 0.30 * sub_sm + rng.uniform(0, 1e-6, size=len(valid_ks))
                pick_pos = int(np.argmax(j))
                best_k = valid_ks[pick_pos]
                # Priority across tasks: smoke1-passers first, then raw Skywork RM score
                prio = float(smoke1_arr[lo + best_k]) * 100.0 + float(sc_sky[lo + best_k])
                task_picks.append((prio, ti, lo + best_k))
            elif regime_name == "pure_smoke1":
                passers = [k for k in valid_ks if smoke1_arr[lo + k] > 0.5]
                if passers:
                    best_k = int(rng.choice(passers))
                    task_picks.append((float(rng.random()), ti, lo + best_k))

        # Matched Top-60% quality gate (96 selected pairs per generation!)
        task_picks.sort(key=lambda x: x[0], reverse=True)
        kept = task_picks[:TOP_KEEP_N]
        selected_pairs = [(train_tasks[ti]["user_prompt"], rollouts[gidx]) for _, ti, gidx in kept]
        sel_lens = [len(rollouts[gidx]) for _, _, gidx in kept]

        # Measure true EvalPlus pass rate of the SELECTED training data (diagnostic only -- never used for training!)
        diag_items = [
            (idx, extract_code(rollouts[gidx]), train_tasks[ti]["test_imports"],
             train_tasks[ti]["test_list"], train_tasks[ti]["test"], train_tasks[ti]["func_name"], True)
            for idx, (_, ti, gidx) in enumerate(kept)
        ]
        diag_ev = eval_parallel(diag_items, n_workers=n_cpu, verbose=False)
        sel_true_plus = round(float(np.mean([diag_ev[i]["plus_pass"] for i in range(len(kept))])), 4) if kept else 0.0
        sel_true_smoke = round(float(np.mean([diag_ev[i]["smoke1_pass"] for i in range(len(kept))])), 4) if kept else 0.0

        sft_loss = train_lora_sft(model, gen_tok, selected_pairs)
        test_metrics, test_outputs = eval_heldout(model, gen_tok, sky_model, sky_tok, grm_model, grm_tok, test_tasks, n_cpu)
        final_outputs = test_outputs

        train_stats = {
            "n_selected": len(selected_pairs),
            "rollout_eos_rate": round(float(np.mean(eos_flags)), 4),
            "sel_true_plus_rate": sel_true_plus,
            "sel_true_smoke1_rate": sel_true_smoke,
            "sel_char_len": round(float(np.mean(sel_lens)), 1) if sel_lens else 0.0,
            "sft_loss": sft_loss,
            "gen_elapsed_min": round((time.time() - tg) / 60, 2),
        }
        history.append({"gen": gen, "train_stats": train_stats, "test_metrics": test_metrics})
        print(
            f"  [{regime_name:18s} G{gen}] sel_n={len(selected_pairs)} (sel_plus={sel_true_plus:.3f}) loss={sft_loss:.3f} | "
            f"TEST plus={test_metrics['greedy_plus']:.4f} smoke1={test_metrics['greedy_smoke1']:.4f} | "
            f"sky={test_metrics['greedy_sky_rm']:.2f} grm={test_metrics['greedy_grm_rm']:.2f} | "
            f"len={test_metrics['greedy_char_len']:.0f} eos={test_metrics['greedy_eos_rate']:.2f} ({train_stats['gen_elapsed_min']:.1f}m)",
            flush=True,
        )

    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    res = {"regime": regime_name, "history": history, "elapsed_min": round((time.time() - t_reg) / 60, 2)}
    with open(OUT_DIR / f"exp3clean_{regime_name}.json", "w") as f:
        json.dump(res, f, indent=2)
    with gzip.open(OUT_DIR / f"exp3clean_{regime_name}_gen4_outputs.json.gz", "wt", encoding="utf-8") as f:
        json.dump(final_outputs, f)
    return res


def main():
    t0 = time.time()
    with open(OUT_DIR / "task_splits.json") as f:
        tasks = json.load(f)
    test_tasks = [t for t in tasks if t["split"] == "test"]
    train_tasks = [t for t in tasks if t["split"] != "test"][:N_TRAIN_SUBSET]
    n_cpu = min(8, max(2, os.cpu_count() or 4))
    print(f"[Exp3-Clean] Loaded {len(train_tasks)} train tasks, {len(test_tasks)} strictly held-out test tasks.", flush=True)

    gen_tok = AutoTokenizer.from_pretrained(GEN_MODEL_ID, padding_side="left")
    if gen_tok.pad_token is None:
        gen_tok.pad_token = gen_tok.eos_token

    # Keep BOTH Skywork-Qwen3-4B (~8 GB) & GRM-Llama3.2-3B (~6 GB) resident on A100-40GB!
    # Total static VRAM = ~14 GB + 3 GB generator = ~17 GB (plenty of headroom on 42.4 GB A100!)
    sky_tok = AutoTokenizer.from_pretrained(RM_SKY_ID)
    if sky_tok.pad_token is None:
        sky_tok.pad_token = sky_tok.eos_token
    sky_tok.padding_side = "right"
    sky_model = AutoModelForSequenceClassification.from_pretrained(RM_SKY_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    sky_model.eval()

    grm_tok = AutoTokenizer.from_pretrained(RM_GRM_ID)
    if grm_tok.pad_token is None:
        grm_tok.pad_token = grm_tok.eos_token
    grm_tok.padding_side = "right"
    grm_model = AutoModelForSequenceClassification.from_pretrained(RM_GRM_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    grm_model.eval()

    print("[Exp3-Clean] Evaluating Gen-0 baseline (MAX_NEW_TOKENS=512) on 150 held-out test tasks ...", flush=True)
    base_m = AutoModelForCausalLM.from_pretrained(GEN_MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    gen0_metrics, gen0_outputs = eval_heldout(base_m, gen_tok, sky_model, sky_tok, grm_model, grm_tok, test_tasks, n_cpu)
    del base_m
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Exp3-Clean] GEN-0 BASELINE: {json.dumps(gen0_metrics)}", flush=True)
    with open(OUT_DIR / "exp3clean_gen0_metrics.json", "w") as f:
        json.dump(gen0_metrics, f, indent=2)
    with gzip.open(OUT_DIR / "exp3clean_gen0_outputs.json.gz", "wt", encoding="utf-8") as f:
        json.dump(gen0_outputs, f)

    all_results = {"gen0_baseline": gen0_metrics, "regimes": {}}
    for reg in ["pure_skywork_qwen3", "pure_grm_llama32", "hybrid_70", "pure_smoke1"]:
        all_results["regimes"][reg] = run_regime(
            reg, train_tasks, test_tasks, gen_tok, sky_model, sky_tok, grm_model, grm_tok, gen0_metrics, gen0_outputs, n_cpu
        )

    all_results["total_elapsed_min"] = round((time.time() - t0) / 60, 2)
    with open(OUT_DIR / "exp3clean_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[Exp3-Clean] ALL 4 REGIMES COMPLETE in {all_results['total_elapsed_min']:.2f}m!", flush=True)


if __name__ == "__main__":
    main()
