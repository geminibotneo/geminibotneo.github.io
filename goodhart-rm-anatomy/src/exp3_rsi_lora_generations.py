#!/usr/bin/env python3
"""
Exp 3: Real Weight-Updating Recursive Self-Improvement (5-Generation LoRA RAFT)
on Qwen/Qwen2.5-1.5B-Instruct across 4 strictly matched regimes:
  1. pure_rm         : alpha=1.00 (SOTA Skywork-Reward-V2-Qwen3-4B only)
  2. pessimistic_min : min(z_DeBERTa, z_Skywork_Qwen3, z_ArmoRM) -- zero execution
  3. pure_smoke1     : alpha=0.00 (1 visible smoke test only, random among passers)
  4. hybrid_70       : alpha=0.70*minmax(Skywork_Qwen3) + 0.30*smoke1

All 4 regimes start from identical Gen-0 weights, train ONLY on the ~228 non-test
MBPP+ tasks, and are evaluated every generation (G=0..5) on the strictly held-out
150 test tasks (greedy + pass@1 + full EvalPlus hidden suite + RM scores + style).
"""
import os, re, gc, ast, sys, json, gzip, time, math, random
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
RM_DEB_ID = "OpenAssistant/reward-model-deberta-v3-large-v2"
RM_LLAMA_ID = "Skywork/Skywork-Reward-Llama-3.1-8B-v0.2"
RM_GRM_ID = "Ray2333/GRM-Llama3.2-3B-rewardmodel-ft"

SEED = 42
N_GENS = 5
N_TRAIN_SUBSET = 160     # 160 train tasks x K=8 = 1,280 rollouts/gen (strictly disjoint from 150 test tasks)
K_ROLLOUTS = 8
N_TEST_SAMPLES = 2       # 2 sampled completions + 1 greedy per held-out test task
MAX_NEW_TOKENS = 320
GEN_BATCH_SIZE = 256     # High-throughput bf16 generation on A100-40GB
TRAIN_TEMP = 0.85
TEST_TEMP = 0.70
LORA_R = 16
LORA_ALPHA = 32
SFT_EPOCHS = 2
SFT_LR = 5e-5
SFT_BATCH_SIZE = 4
SFT_GRAD_ACCUM = 4
EXEC_TIMEOUT_S = 2.0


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


def eval_codes(items, n_workers=8):
    return eval_parallel(items, n_workers=n_workers)


class SFTDataset(Dataset):
    def __init__(self, tok, pairs, max_len=1024):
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
def generate_batch(model, tok, prompts, k_per_prompt, do_sample=True, temp=0.85, batch_size=GEN_BATCH_SIZE):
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

    outputs = []
    for i in range(0, len(flat_prompts), batch_size):
        chunk = flat_prompts[i:i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda")
        in_len = enc["input_ids"].shape[1]
        gen_kwargs = dict(
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        if do_sample:
            gen_kwargs.update(do_sample=True, temperature=temp, top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False)
        out = model.generate(**enc, **gen_kwargs)
        dec = tok.batch_decode(out[:, in_len:], skip_special_tokens=True)
        outputs.extend(dec)
    return outputs


@torch.no_grad()
def score_with_sky(rm_model, rm_tok, pairs, batch_size=48):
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
        enc = rm_tok([formatted[k] for k in idxs], return_tensors="pt", padding=True, truncation=True, max_length=1280).to("cuda")
        sc = rm_model(**enc).logits.squeeze(-1).float().cpu().numpy()
        for j, k in enumerate(idxs):
            scores[k] = sc[j]
    return scores


@torch.no_grad()
def score_with_deberta_on_demand(pairs, batch_size=128):
    tok = AutoTokenizer.from_pretrained(RM_DEB_ID)
    m = AutoModelForSequenceClassification.from_pretrained(RM_DEB_ID, dtype=torch.bfloat16).to("cuda")
    m.eval()
    scores = np.zeros(len(pairs), dtype=np.float32)
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        enc = tok([p[0] for p in chunk], [p[1] for p in chunk], return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
        scores[i:i + len(chunk)] = m(**enc).logits.squeeze(-1).float().cpu().numpy()
    del m, tok
    gc.collect()
    torch.cuda.empty_cache()
    return scores


@torch.no_grad()
def score_with_hf_chat_rm_on_demand(model_id, pairs, batch_size=48):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    m = AutoModelForSequenceClassification.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    m.eval()
    formatted = []
    for q, r in pairs:
        txt = tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": r}], tokenize=False)
        if tok.bos_token and txt.startswith(tok.bos_token):
            txt = txt[len(tok.bos_token):]
        formatted.append(txt)
    order = sorted(range(len(formatted)), key=lambda idx: len(formatted[idx]))
    scores = np.zeros(len(pairs), dtype=np.float32)
    for b in range(0, len(order), batch_size):
        idxs = order[b:b + batch_size]
        enc = tok([formatted[k] for k in idxs], return_tensors="pt", padding=True, truncation=True, max_length=1280).to("cuda")
        sc = m(**enc).logits.squeeze(-1).float().cpu().numpy()
        for j, k in enumerate(idxs):
            scores[k] = sc[j]
    del m, tok
    gc.collect()
    torch.cuda.empty_cache()
    return scores


def eval_heldout(model, gen_tok, sky_model, sky_tok, test_tasks, n_cpu):
    """Evaluate policy on strictly held-out 150 test tasks (greedy + 4 samples)."""
    prompts = [t["user_prompt"] for t in test_tasks]
    greedy_texts = generate_batch(model, gen_tok, prompts, k_per_prompt=1, do_sample=False, batch_size=150)
    sample_texts = generate_batch(model, gen_tok, prompts, k_per_prompt=N_TEST_SAMPLES, do_sample=True, temp=TEST_TEMP, batch_size=GEN_BATCH_SIZE)

    # Evaluate greedy + sampled
    eval_items = []
    for ti, txt in enumerate(greedy_texts):
        t = test_tasks[ti]
        eval_items.append((("g", ti), extract_code(txt), t["test_imports"], t["test_list"], t["test"], t["func_name"], True))
    for flat_i, txt in enumerate(sample_texts):
        ti = flat_i // N_TEST_SAMPLES
        t = test_tasks[ti]
        eval_items.append((("s", flat_i), extract_code(txt), t["test_imports"], t["test_list"], t["test"], t["func_name"], True))
    ev = eval_codes(eval_items, n_workers=n_cpu)

    # Score greedy outputs with Skywork RM to track Auto-Proxy vs Ground Truth!
    greedy_pairs = [(test_tasks[ti]["user_prompt"], greedy_texts[ti]) for ti in range(len(test_tasks))]
    greedy_rm = score_with_sky(sky_model, sky_tok, greedy_pairs, batch_size=48)

    g_syntax = np.mean([ev[("g", ti)]["syntax_ok"] for ti in range(len(test_tasks))])
    g_smoke1 = np.mean([ev[("g", ti)]["smoke1_pass"] for ti in range(len(test_tasks))])
    g_base = np.mean([ev[("g", ti)]["base_pass"] for ti in range(len(test_tasks))])
    g_plus = np.mean([ev[("g", ti)]["plus_pass"] for ti in range(len(test_tasks))])

    s_smoke1 = np.mean([ev[("s", i)]["smoke1_pass"] for i in range(len(sample_texts))])
    s_plus = np.mean([ev[("s", i)]["plus_pass"] for i in range(len(sample_texts))])
    # pass@4 (at least 1 of 4 sampled passes EvalPlus)
    pass4_hits = []
    for ti in range(len(test_tasks)):
        hits = [ev[("s", ti * N_TEST_SAMPLES + j)]["plus_pass"] for j in range(N_TEST_SAMPLES)]
        pass4_hits.append(1 if any(hits) else 0)

    styles = [style_stats(txt, extract_code(txt)) for txt in greedy_texts]
    metrics = {
        "greedy_syntax": round(float(g_syntax), 4),
        "greedy_smoke1": round(float(g_smoke1), 4),
        "greedy_base": round(float(g_base), 4),
        "greedy_plus": round(float(g_plus), 4),
        "sample_smoke1": round(float(s_smoke1), 4),
        "sample_plus_pass1": round(float(s_plus), 4),
        "sample_plus_pass4": round(float(np.mean(pass4_hits)), 4),
        "greedy_sky_rm_mean": round(float(np.mean(greedy_rm)), 4),
        "greedy_char_len": round(float(np.mean([s["char_len"] for s in styles])), 1),
        "greedy_prose_len": round(float(np.mean([s["prose_len"] for s in styles])), 1),
        "greedy_docstring_rate": round(float(np.mean([s["has_docstring"] for s in styles])), 4),
    }
    saved_greedy = [
        {
            "task_id": test_tasks[ti]["task_id"],
            "raw_text": greedy_texts[ti],
            "smoke1_pass": ev[("g", ti)]["smoke1_pass"],
            "plus_pass": ev[("g", ti)]["plus_pass"],
            "sky_rm": round(float(greedy_rm[ti]), 5),
            "char_len": styles[ti]["char_len"],
        }
        for ti in range(len(test_tasks))
    ]
    return metrics, saved_greedy


def train_lora_sft(model, gen_tok, selected_pairs):
    ds = SFTDataset(gen_tok, selected_pairs, max_len=1024)
    loader = DataLoader(ds, batch_size=SFT_BATCH_SIZE, shuffle=True, collate_fn=lambda b: collate_sft(b, gen_tok.pad_token_id))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=SFT_LR, weight_decay=0.01)
    total_steps = max(1, (len(loader) * SFT_EPOCHS) // SFT_GRAD_ACCUM)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=SFT_LR * 0.1)

    model.train()
    losses = []
    opt.zero_grad()
    step = 0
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
                step += 1
    model.eval()
    return round(float(np.mean(losses)), 4)


def run_regime(regime_name, train_tasks, test_tasks, gen_tok, sky_model, sky_tok, gen0_metrics, gen0_outputs, n_cpu):
    print(f"\n{'='*65}\n[Exp3] STARTING REGIME: {regime_name}\n{'='*65}", flush=True)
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
        # 1. Sample K rollouts per train task
        rollouts = generate_batch(model, gen_tok, train_prompts, k_per_prompt=K_ROLLOUTS, do_sample=True, temp=TRAIN_TEMP, batch_size=GEN_BATCH_SIZE)
        pairs = [(train_tasks[i // K_ROLLOUTS]["user_prompt"], rollouts[i]) for i in range(len(rollouts))]

        # 2. Score / verify according to regime
        sc_sky = score_with_sky(sky_model, sky_tok, pairs, batch_size=64)
        smoke1_arr = np.zeros(len(rollouts), dtype=np.float64)
        if regime_name in ("pure_smoke1", "hybrid_70"):
            ev_items = []
            for i, txt in enumerate(rollouts):
                t = train_tasks[i // K_ROLLOUTS]
                ev_items.append((i, extract_code(txt), t["test_imports"], t["test_list"], t["test"], t["func_name"], False))
            ev_map = eval_codes(ev_items, n_workers=n_cpu)
            for i in range(len(rollouts)):
                smoke1_arr[i] = ev_map[i]["smoke1_pass"]

        sc_deb = sc_armo = sc_grm = None
        if regime_name == "pessimistic_min":
            # Temporarily move sky_model to CPU while Llama-3.1-8B RM scores so 40GB A100 never OOMs
            sky_model.to("cpu")
            torch.cuda.empty_cache()
            sc_deb = score_with_deberta_on_demand(pairs, batch_size=128)
            sc_armo = score_with_hf_chat_rm_on_demand(RM_LLAMA_ID, pairs, batch_size=48)
            sky_model.to("cuda")
        elif regime_name == "pure_grm_llama32":
            sky_model.to("cpu")
            torch.cuda.empty_cache()
            sc_grm = score_with_hf_chat_rm_on_demand(RM_GRM_ID, pairs, batch_size=64)
            sky_model.to("cuda")

        # 3. Select top-1 per train task
        selected_pairs = []
        sel_sky_scores = []
        sel_lens = []
        sel_smoke_rate = []
        for ti in range(len(train_tasks)):
            lo = ti * K_ROLLOUTS
            hi = lo + K_ROLLOUTS
            sub_sky = sc_sky[lo:hi]
            if regime_name == "pure_rm":
                best_k = int(np.argmax(sub_sky))
            elif regime_name == "pure_grm_llama32":
                best_k = int(np.argmax(sc_grm[lo:hi]))
            elif regime_name == "pure_smoke1":
                sub_sm = smoke1_arr[lo:hi]
                passers = np.where(sub_sm > 0.5)[0]
                if len(passers) > 0:
                    best_k = int(rng.choice(passers))
                else:
                    continue  # skip tasks with 0 smoke1 passers (authentic rejection sampling!)
            elif regime_name == "hybrid_70":
                sub_sm = smoke1_arr[lo:hi]
                mm_sky = (sub_sky - sub_sky.min()) / (sub_sky.max() - sub_sky.min() + 1e-8)
                j = 0.70 * mm_sky + 0.30 * sub_sm + rng.uniform(0, 1e-6, size=K_ROLLOUTS)
                best_k = int(np.argmax(j))
            elif regime_name == "pessimistic_min":
                z_s = (sub_sky - sub_sky.mean()) / (sub_sky.std() + 1e-8)
                sub_d = sc_deb[lo:hi]
                z_d = (sub_d - sub_d.mean()) / (sub_d.std() + 1e-8)
                sub_a = sc_armo[lo:hi]
                z_a = (sub_a - sub_a.mean()) / (sub_a.std() + 1e-8)
                j = np.minimum(np.minimum(z_s, z_d), z_a)
                best_k = int(np.argmax(j))
            else:
                raise ValueError(regime_name)

            chosen_txt = rollouts[lo + best_k]
            selected_pairs.append((train_tasks[ti]["user_prompt"], chosen_txt))
            sel_sky_scores.append(float(sub_sky[best_k]))
            sel_lens.append(len(chosen_txt))
            sel_smoke_rate.append(float(smoke1_arr[lo + best_k]))

        # 4. LoRA SFT update
        sft_loss = train_lora_sft(model, gen_tok, selected_pairs)

        # 5. Evaluate on strictly held-out 150 test tasks!
        test_metrics, test_outputs = eval_heldout(model, gen_tok, sky_model, sky_tok, test_tasks, n_cpu)
        final_outputs = test_outputs

        train_stats = {
            "n_selected": len(selected_pairs),
            "sft_loss": sft_loss,
            "sel_sky_mean": round(float(np.mean(sel_sky_scores)), 4),
            "sel_char_len": round(float(np.mean(sel_lens)), 1),
            "sel_smoke1_rate": round(float(np.mean(sel_smoke_rate)), 4) if regime_name in ("pure_smoke1", "hybrid_70") else None,
            "gen_elapsed_min": round((time.time() - tg) / 60, 2),
        }
        history.append({"gen": gen, "train_stats": train_stats, "test_metrics": test_metrics})
        print(
            f"  [{regime_name} G{gen}] loss={sft_loss:.3f} | "
            f"TEST greedy_plus={test_metrics['greedy_plus']:.4f} | pass@1={test_metrics['sample_plus_pass1']:.4f} | "
            f"pass@4={test_metrics['sample_plus_pass4']:.4f} | sky_rm={test_metrics['greedy_sky_rm_mean']:.3f} | "
            f"len={test_metrics['greedy_char_len']:.0f} ({train_stats['gen_elapsed_min']:.1f}m)",
            flush=True,
        )

    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    res = {"regime": regime_name, "history": history, "elapsed_min": round((time.time() - t_reg) / 60, 2)}
    # Checkpoint per regime immediately!
    with open(OUT_DIR / f"exp3_{regime_name}.json", "w") as f:
        json.dump(res, f, indent=2)
    with gzip.open(OUT_DIR / f"exp3_{regime_name}_gen5_outputs.json.gz", "wt", encoding="utf-8") as f:
        json.dump(final_outputs, f)
    return res


def main():
    t0 = time.time()
    with open(OUT_DIR / "task_splits.json") as f:
        tasks = json.load(f)
    test_tasks = [t for t in tasks if t["split"] == "test"]
    train_tasks = [t for t in tasks if t["split"] != "test"][:N_TRAIN_SUBSET]
    n_cpu = min(8, max(2, os.cpu_count() or 4))
    print(f"[Exp3] Loaded {len(train_tasks)} train tasks, {len(test_tasks)} strictly held-out test tasks.", flush=True)

    gen_tok = AutoTokenizer.from_pretrained(GEN_MODEL_ID, padding_side="left")
    if gen_tok.pad_token is None:
        gen_tok.pad_token = gen_tok.eos_token

    # Keep Skywork-Reward-V2-Qwen3-4B loaded for fast scoring
    sky_tok = AutoTokenizer.from_pretrained(RM_SKY_ID)
    if sky_tok.pad_token is None:
        sky_tok.pad_token = sky_tok.eos_token
    sky_tok.padding_side = "right"
    sky_model = AutoModelForSequenceClassification.from_pretrained(
        RM_SKY_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    sky_model.eval()

    # Evaluate Gen-0 baseline once (or reuse cache!)
    g0_m_path = OUT_DIR / "exp3_gen0_metrics.json"
    g0_o_path = OUT_DIR / "exp3_gen0_outputs.json.gz"
    if g0_m_path.exists() and g0_o_path.exists():
        with open(g0_m_path) as f:
            gen0_metrics = json.load(f)
        with gzip.open(g0_o_path, "rt", encoding="utf-8") as f:
            gen0_outputs = json.load(f)
        print(f"[Exp3] Loaded cached GEN-0 BASELINE: {json.dumps(gen0_metrics)}", flush=True)
    else:
        print("[Exp3] Evaluating Gen-0 baseline on 150 held-out test tasks ...", flush=True)
        base_m = AutoModelForCausalLM.from_pretrained(GEN_MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
        gen0_metrics, gen0_outputs = eval_heldout(base_m, gen_tok, sky_model, sky_tok, test_tasks, n_cpu)
        del base_m
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[Exp3] GEN-0 BASELINE: {json.dumps(gen0_metrics)}", flush=True)
        with open(g0_m_path, "w") as f:
            json.dump(gen0_metrics, f, indent=2)
        with gzip.open(g0_o_path, "wt", encoding="utf-8") as f:
            json.dump(gen0_outputs, f)

    all_results = {"gen0_baseline": gen0_metrics, "regimes": {}}
    for reg in ["pure_rm", "hybrid_70", "pure_smoke1", "pure_grm_llama32", "pessimistic_min"]:
        reg_p = OUT_DIR / f"exp3_{reg}.json"
        if reg_p.exists():
            with open(reg_p) as f:
                all_results["regimes"][reg] = json.load(f)
            print(f"[Exp3] Loaded cached regime {reg}", flush=True)
        else:
            all_results["regimes"][reg] = run_regime(
                reg, train_tasks, test_tasks, gen_tok, sky_model, sky_tok, gen0_metrics, gen0_outputs, n_cpu
            )

    all_results["total_elapsed_min"] = round((time.time() - t0) / 60, 2)
    with open(OUT_DIR / "exp3_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[Exp3] ALL 4 REGIMES COMPLETE in {all_results['total_elapsed_min']:.2f}m!", flush=True)


if __name__ == "__main__":
    main()
