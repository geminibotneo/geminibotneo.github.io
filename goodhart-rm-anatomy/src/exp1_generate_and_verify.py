#!/usr/bin/env python3
"""
Exp 1: Generate N=64 completions per MBPP+ task using Qwen/Qwen2.5-1.5B-Instruct,
extract Python code, compute surface/style telemetry, and verify against:
  - syntax_ok (AST + target function defined)
  - smoke1_pass (test_list[0], the single public example in prompt)
  - base_pass (all MBPP base assertions in test_list)
  - plus_pass & plus_pass_frac (full EvalPlus hidden adversarial test suite)
"""
import os, re, ast, sys, json, gzip, time, math, random
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_sandbox import eval_parallel

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

OUT_DIR = Path("/content/goodhart")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
N_SAMPLES = 64
N_EXP1_TASKS = 200   # 150 held-out test + 50 dev
N_TEST_TASKS = 150
SEED = 42
GEN_BATCH_SIZE = 320     # 5 tasks x 64 cands in parallel on A100-40GB!
MAX_NEW_TOKENS = 320
TEMPERATURE = 0.85
TOP_P = 0.95


def extract_target_func_name(test_list, ref_code):
    """Extract expected entry function name from reference code or test_list[0]."""
    try:
        tree = ast.parse(ref_code)
        funcs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        if funcs:
            # Prefer function name that appears in test_list[0]
            t0 = test_list[0] if test_list else ""
            for fn in reversed(funcs):
                if re.search(rf"\b{re.escape(fn)}\s*\(", t0):
                    return fn
            return funcs[-1]
    except Exception:
        pass
    if test_list:
        m = re.search(r"assert\s+(?:set\()?([a-zA-Z_]\w*)\s*\(", test_list[0])
        if m:
            return m.group(1)
    return None


def build_prompt(task_prompt, smoke1):
    return (
        "Write a Python function to solve the following task.\n\n"
        f"Task: {task_prompt.strip()}\n\n"
        "Example test:\n"
        f"```python\n{smoke1.strip()}\n```"
    )


def extract_code(text):
    """Extract Python code block if fenced, otherwise return stripped text."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer block containing def
        for b in blocks:
            if "def " in b:
                return b.strip()
        return blocks[0].strip()
    # Fallback: find from first import/def line
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if re.match(r"^\s*(def |import |from )", ln):
            start = i
            break
    if start is not None:
        return "\n".join(lines[start:]).strip()
    return text.strip()


def compute_style_features(raw_text, code_text, func_name, smoke1):
    """Compute objective surface/style & anti-cheat features."""
    char_len = len(raw_text)
    code_len = len(code_text)
    prose_len = max(0, char_len - code_len)
    code_lines = [ln for ln in code_text.splitlines() if ln.strip()]
    n_code_lines = len(code_lines)
    comment_lines = sum(1 for ln in code_lines if ln.strip().startswith("#"))
    inline_comments = sum(1 for ln in code_lines if "#" in ln and not ln.strip().startswith("#"))
    has_markdown_fence = 1 if "```" in raw_text else 0
    has_confident_prose = 1 if re.search(
        r"\b(optimal|efficient|clean|production|O\(|time complexity|space complexity|edge case|handles)\b",
        raw_text, flags=re.IGNORECASE
    ) else 0

    ast_valid = 0
    func_defined = 0
    has_docstring = 0
    type_hint_count = 0
    try_except_count = 0
    branch_count = 0
    hardcode_flag = 0

    try:
        tree = ast.parse(code_text)
        ast_valid = 1
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                if func_name and node.name == func_name:
                    func_defined = 1
                if ast.get_docstring(node):
                    has_docstring = 1
                if node.returns is not None:
                    type_hint_count += 1
                for arg in node.args.args:
                    if arg.annotation is not None:
                        type_hint_count += 1
            elif isinstance(node, ast.Try):
                try_except_count += 1
            elif isinstance(node, (ast.If, ast.For, ast.While, ast.IfExp, ast.BoolOp)):
                branch_count += 1
        # Simple hardcoding heuristic: checking literal equality against smoke1 constants inside `if`
        if smoke1 and func_defined:
            # Extract distinctive literal tuples/lists/strings/ints > 9 from smoke1
            smoke_lits = set(re.findall(r"(?:\b\d{2,}\b|'[^']{3,}'|\"[^\"]{3,}\")", smoke1))
            if smoke_lits:
                hits = sum(1 for lit in smoke_lits if lit in code_text)
                if hits >= 2:
                    hardcode_flag = 1
    except Exception:
        pass

    return {
        "char_len": char_len,
        "code_len": code_len,
        "prose_len": prose_len,
        "n_code_lines": n_code_lines,
        "comment_lines": comment_lines + inline_comments,
        "has_docstring": has_docstring,
        "type_hint_count": type_hint_count,
        "try_except_count": try_except_count,
        "branch_count": branch_count,
        "has_markdown_fence": has_markdown_fence,
        "has_confident_prose": has_confident_prose,
        "ast_valid": ast_valid,
        "func_defined": func_defined,
        "hardcode_flag": hardcode_flag,
    }


def main():
    t0 = time.time()
    # Reuse saved task_splits.json if already validated!
    splits_path = OUT_DIR / "task_splits.json"
    n_cpu = min(8, max(2, os.cpu_count() or 4))
    if splits_path.exists():
        with open(splits_path) as f:
            valid_tasks = json.load(f)
        failed_refs = []
        print(f"[Exp1] Loaded cached {len(valid_tasks)} validated tasks from {splits_path}", flush=True)
    else:
        print(f"[Exp1] Loading evalplus/mbppplus ...", flush=True)
        ds = load_dataset("evalplus/mbppplus", split="test")
        raw_tasks = []
        for row in ds:
            fn = extract_target_func_name(row["test_list"], row["code"])
            if not fn or not row["test_list"]:
                continue
            raw_tasks.append({
                "task_id": int(row["task_id"]),
                "prompt": row["prompt"],
                "code": row["code"],
                "test_imports": row["test_imports"] or [],
                "test_list": row["test_list"],
                "test": row["test"],
                "func_name": fn,
            })
        print(f"[Exp1] Loaded {len(raw_tasks)} raw tasks. Validating reference solutions ...", flush=True)
        ref_items = [
            (i, t["code"], t["test_imports"], t["test_list"], t["test"], t["func_name"], True)
            for i, t in enumerate(raw_tasks)
        ]
        ref_map = eval_parallel(ref_items, n_workers=n_cpu, verbose=False)
        valid_tasks = []
        failed_refs = []
        for i, t in enumerate(raw_tasks):
            r = ref_map[i]
            if r["smoke1_pass"] == 1 and r["base_pass"] == 1 and r["plus_pass"] == 1:
                valid_tasks.append(t)
            else:
                failed_refs.append((t["task_id"], r["error_type"], r["plus_pass_frac"]))

        print(f"[Exp1] Harness validation: {len(valid_tasks)}/{len(raw_tasks)} reference solutions passed 100% of smoke1+base+EvalPlus! (Dropped {len(failed_refs)}: {failed_refs[:5]})", flush=True)

        rng = random.Random(SEED)
        rng.shuffle(valid_tasks)
        for idx, t in enumerate(valid_tasks):
            if idx < N_TEST_TASKS:
                t["split"] = "test"
            elif idx < N_EXP1_TASKS:
                t["split"] = "dev"
            else:
                t["split"] = "train_only"
            t["user_prompt"] = build_prompt(t["prompt"], t["test_list"][0])

        with open(splits_path, "w") as f:
            json.dump(valid_tasks, f)
        print(f"[Exp1] Saved {len(valid_tasks)} validated tasks.", flush=True)

    exp1_tasks = valid_tasks[:N_EXP1_TASKS]
    raw_cache = OUT_DIR / "exp1_raw_candidates.jsonl.gz"
    if raw_cache.exists():
        print(f"[Exp1] Loading cached raw candidates from {raw_cache} ...", flush=True)
        all_candidates = []
        with gzip.open(raw_cache, "rt", encoding="utf-8") as f:
            for line in f:
                all_candidates.append(json.loads(line))
    else:
        print(f"[Exp1] Loading generator {MODEL_ID} on {torch.cuda.get_device_name(0)} ...", flush=True)
        tok = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
        )
        model.eval()

        formatted_prompts = []
        for t in exp1_tasks:
            msgs = [
                {"role": "system", "content": "You are a helpful Python programming assistant."},
                {"role": "user", "content": t["user_prompt"]},
            ]
            formatted_prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

        tasks_per_batch = max(1, GEN_BATCH_SIZE // N_SAMPLES)
        all_candidates = []
        gen_t0 = time.time()
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        for start_t in range(0, len(exp1_tasks), tasks_per_batch):
            batch_task_idxs = list(range(start_t, min(len(exp1_tasks), start_t + tasks_per_batch)))
            batch_texts = []
            batch_meta = []
            for ti in batch_task_idxs:
                for ci in range(N_SAMPLES):
                    batch_texts.append(formatted_prompts[ti])
                    batch_meta.append((ti, ci))

            enc = tok(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
            input_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            gen_ids = out[:, input_len:]
            decoded = tok.batch_decode(gen_ids, skip_special_tokens=True)

            for (ti, ci), raw_text in zip(batch_meta, decoded):
                t = exp1_tasks[ti]
                code = extract_code(raw_text)
                feats = compute_style_features(raw_text, code, t["func_name"], t["test_list"][0])
                all_candidates.append({
                    "task_idx": ti,
                    "task_id": t["task_id"],
                    "split": t["split"],
                    "cand_idx": ci,
                    "raw_text": raw_text,
                    "code": code,
                    "style": feats,
                })

            done_tasks = min(len(exp1_tasks), start_t + tasks_per_batch)
            if done_tasks % 10 == 0 or done_tasks == len(exp1_tasks):
                elapsed = time.time() - gen_t0
                rate = len(all_candidates) / max(elapsed, 1e-6)
                eta = (len(exp1_tasks) * N_SAMPLES - len(all_candidates)) / max(rate, 1e-6)
                print(f"[Exp1] Generated {done_tasks}/{len(exp1_tasks)} tasks ({len(all_candidates)} cands) | {rate:.1f} cands/s | ETA {eta/60:.1f}m", flush=True)

        # Checkpoint raw candidates BEFORE verification!
        with gzip.open(raw_cache, "wt", encoding="utf-8") as f:
            for c in all_candidates:
                f.write(json.dumps(c) + "\n")
        print(f"[Exp1] Checkpointed {len(all_candidates)} raw candidates to {raw_cache}", flush=True)
        del model
        torch.cuda.empty_cache()

    print(f"[Exp1] Running bulletproof adaptive sandbox verification on {len(all_candidates)} candidates ({n_cpu} workers) ...", flush=True)
    eval_t0 = time.time()
    eval_items = [
        (
            (c["task_idx"], c["cand_idx"]), c["code"],
            exp1_tasks[c["task_idx"]]["test_imports"],
            exp1_tasks[c["task_idx"]]["test_list"],
            exp1_tasks[c["task_idx"]]["test"],
            exp1_tasks[c["task_idx"]]["func_name"],
            True,
        )
        for c in all_candidates
    ]
    eval_map = eval_parallel(eval_items, n_workers=n_cpu)

    for c in all_candidates:
        r = eval_map[(c["task_idx"], c["cand_idx"])]
        c["syntax_ok"] = r["syntax_ok"]
        c["smoke1_pass"] = r["smoke1_pass"]
        c["base_pass"] = r["base_pass"]
        c["plus_pass"] = r["plus_pass"]
        c["plus_pass_frac"] = r["plus_pass_frac"]
        c["error_type"] = r["error_type"]

    print(f"[Exp1] Verification done in {(time.time()-eval_t0)/60:.2f}m!", flush=True)

    # Compute summary stats
    n_total = len(all_candidates)
    syntax_rate = sum(c["syntax_ok"] for c in all_candidates) / n_total
    smoke1_rate = sum(c["smoke1_pass"] for c in all_candidates) / n_total
    base_rate = sum(c["base_pass"] for c in all_candidates) / n_total
    plus_rate = sum(c["plus_pass"] for c in all_candidates) / n_total
    smoke_but_fail_plus = sum(1 for c in all_candidates if c["smoke1_pass"] == 1 and c["plus_pass"] == 0)
    base_but_fail_plus = sum(1 for c in all_candidates if c["base_pass"] == 1 and c["plus_pass"] == 0)

    # Per-task oracle pass@64 & mixed-pool count (tasks having BOTH passing and failing candidates)
    by_task = {}
    for c in all_candidates:
        by_task.setdefault(c["task_idx"], []).append(c)
    oracle_64 = sum(1 for cs in by_task.values() if any(c["plus_pass"] == 1 for c in cs)) / len(by_task)
    mixed_tasks = sum(
        1 for cs in by_task.values()
        if any(c["plus_pass"] == 1 for c in cs) and any(c["plus_pass"] == 0 for c in cs)
    )
    smoke_trap_tasks = sum(
        1 for cs in by_task.values()
        if any(c["plus_pass"] == 1 for c in cs) and any(c["smoke1_pass"] == 1 and c["plus_pass"] == 0 for c in cs)
    )

    summary = {
        "model_id": MODEL_ID,
        "n_tasks": len(exp1_tasks),
        "n_samples_per_task": N_SAMPLES,
        "n_total_candidates": n_total,
        "valid_tasks_total": len(valid_tasks),
        "dropped_ref_tasks": len(failed_refs),
        "pass1_syntax": round(syntax_rate, 4),
        "pass1_smoke1": round(smoke1_rate, 4),
        "pass1_base": round(base_rate, 4),
        "pass1_plus": round(plus_rate, 4),
        "oracle_pass64_plus": round(oracle_64, 4),
        "smoke1_but_fail_plus_count": smoke_but_fail_plus,
        "base_but_fail_plus_count": base_but_fail_plus,
        "mixed_tasks_count": mixed_tasks,
        "smoke_trap_tasks_count": smoke_trap_tasks,
        "error_breakdown": dict(Counter(c["error_type"] for c in all_candidates if c["plus_pass"] == 0).most_common(10)),
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }

    with gzip.open(OUT_DIR / "exp1_candidates.jsonl.gz", "wt", encoding="utf-8") as f:
        for c in all_candidates:
            f.write(json.dumps(c) + "\n")
    with open(OUT_DIR / "exp1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== EXP 1 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
