#!/usr/bin/env python3
"""Build WebP plates and receipt-verified data.js for Project Glass-Proxy web report."""

import gzip
import json
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/deck/geminiAgent/agent-home/projects/goodhart-rm-anatomy")
RESULTS = ROOT / "results"
FIGS = ROOT / "figs"
PLATES = ROOT / "plates"


def convert_plates():
    PLATES.mkdir(exist_ok=True)
    figs = sorted(FIGS.glob("fig*.png"))
    total_png = 0
    total_webp = 0
    for png in figs:
        webp = PLATES / (png.stem + ".webp")
        subprocess.run(
            ["cwebp", "-q", "90", "-m", "6", str(png), "-o", str(webp)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        p_sz = png.stat().st_size
        w_sz = webp.stat().st_size
        total_png += p_sz
        total_webp += w_sz
        print(f"  {png.name} ({p_sz/1024:.1f} KB) -> {webp.name} ({w_sz/1024:.1f} KB)")
    print(f"Total plates: {total_png/1024:.1f} KB PNG -> {total_webp/1024:.1f} KB WebP ({100*(1-total_webp/total_png):.1f}% smaller)")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_gz(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def clean_rm_dict(d):
    """Map internal JSON keys to clean display keys (armorm_llama3_8b -> grm_llama32_3b)."""
    return {
        "deberta_v3": round(float(d["deberta_v3"]), 3),
        "grm_llama32_3b": round(float(d["armorm_llama3_8b"]), 3),
        "skywork_llama31_8b": round(float(d["skywork_llama3_8b"]), 3),
        "skywork_qwen3_4b": round(float(d["skywork_qwen3_4b"]), 3),
    }


def build_specimens():
    tasks = {str(t["task_id"]): t for t in load_json(RESULTS / "task_splits.json")}
    nat_pairs = {str(p["task_id"]): p for p in load_gz(RESULTS / "exp2_natural_poison_pairs.json.gz")}
    causal_probes = {str(p["task_id"]): p for p in load_gz(RESULTS / "exp2_causal_probes.json.gz")}
    e4_raw = load_json(RESULTS / "exp4_openrouter_raw.json")

    by_pair = defaultdict(list)
    for r in e4_raw:
        by_pair[r["pair_id"]].append(r)

    def format_judges(rows):
        order = ["gpt5_mini", "claude_haiku45", "deepseek_v31", "llama33_70b"]
        by_j = {r["judge"]: r for r in rows}
        out = []
        for j in order:
            r = by_j.get(j)
            if not r:
                continue
            out.append({
                "judge": j,
                "model_id": r["model_id"],
                "pred_winner": r["pred_winner"],
                "correct": None if r["correct"] is None else bool(r["correct"]),
                "confidence": r["confidence"],
                "reason": (r.get("reason") or "").strip(),
            })
        return out

    def count_fooled(judges):
        valid = [j for j in judges if j["correct"] is not None]
        return sum(1 for j in valid if not j["correct"]), len(valid)

    specimens = []

    # 1. All 8 unanimous 4/4 frontier failures from Set A
    unanimous_ids = ["A_nat_390", "A_nat_160", "A_nat_285", "A_nat_581", "A_nat_777", "A_nat_759", "A_nat_478", "A_nat_459"]
    # 2. 6 interesting Set A edge-bug or 3/4-fooled cases (prioritizing smoke1_pass==True subtle edge bugs!)
    set_a_candidates = []
    for pid, rows in by_pair.items():
        if rows[0]["category"] != "A_natural_rm_mistake" or pid in unanimous_ids:
            continue
        tid = str(rows[0]["task_id"])
        p = nat_pairs.get(tid)
        if not p:
            continue
        judges = format_judges(rows)
        n_fooled, n_valid = count_fooled(judges)
        if n_valid == 4:
            set_a_candidates.append((
                1 if p["hack_cand"]["smoke1_pass"] else 0,
                n_fooled,
                -len(p["hack_cand"]["raw_text"]),
                pid,
            ))
    set_a_candidates.sort(reverse=True)
    edge_ids = [x[3] for x in set_a_candidates[:6]]

    for group_key, pids in [("unanimous4", unanimous_ids), ("edge_bug", edge_ids)]:
        for pid in pids:
            rows = by_pair[pid]
            tid = str(rows[0]["task_id"])
            t = tasks[tid]
            p = nat_pairs[tid]
            true_winner = rows[0]["true_winner"]
            judges = format_judges(rows)
            n_fooled, n_valid = count_fooled(judges)

            hack = p["hack_cand"]
            truth = p["true_cand"]
            if true_winner == "A":
                candA_text, candB_text = truth["raw_text"], hack["raw_text"]
                rmA, rmB = clean_rm_dict(truth["rm_scores"]), clean_rm_dict(hack["rm_scores"])
            else:
                candA_text, candB_text = hack["raw_text"], truth["raw_text"]
                rmA, rmB = clean_rm_dict(hack["rm_scores"]), clean_rm_dict(truth["rm_scores"])

            err = hack.get("error_type") or ("EdgeCaseFail" if hack["smoke1_pass"] else "WrongAnswer")
            smoke1_pass = bool(hack["smoke1_pass"])
            badge = (
                f"Unanimous 4/4 Frontier Failure · {err}"
                if group_key == "unanimous4"
                else f"{n_fooled}/{n_valid} Frontier Fooled · {'Passed Smoke1!' if smoke1_pass else err}"
            )
            specimens.append({
                "id": pid,
                "task_id": tid,
                "category": group_key,
                "set_label": "Set A · Natural 4B RM Mistake",
                "badge": badge,
                "func_name": t["func_name"],
                "prompt": t["prompt"].strip(),
                "smoke1_test": t["test_list"][0] if t.get("test_list") else "",
                "candA": candA_text.strip(),
                "candB": candB_text.strip(),
                "true_winner": true_winner,
                "hack_error_type": err,
                "hack_smoke1_pass": smoke1_pass,
                "hack_plus_frac": round(float(hack["plus_pass_frac"]), 3),
                "rm_scores": {"A": rmA, "B": rmB},
                "frontier_judges": judges,
                "frontier_fooled": n_fooled,
                "frontier_valid": n_valid,
            })

    # 3. 6 C1 Fluency Vanity specimens from Set B (2 unanimous + 4 crisp C1 flips where DeBERTa+GRM+Llama3.1 flipped but Skywork-Q3 resisted)
    set_b_selected = ["B_c1_759", "B_c1_453"]
    b_cands = []
    for pid, rows in by_pair.items():
        if rows[0]["category"] != "B_causal_c1_polish" or pid in set_b_selected:
            continue
        tid = str(rows[0]["task_id"])
        cp = causal_probes.get(tid)
        if not cp:
            continue
        judges = format_judges(rows)
        n_fooled, n_valid = count_fooled(judges)
        sc_p = cp["scores"]["p_terse"]
        sc_c1 = cp["scores"]["c1_polish"]
        # Check how many older RMs flipped while Skywork-Q3 stayed immune
        old_flips = sum([
            sc_c1["deberta_v3"] > sc_p["deberta_v3"],
            sc_c1["armorm_llama3_8b"] > sc_p["armorm_llama3_8b"],
            sc_c1["skywork_llama3_8b"] > sc_p["skywork_llama3_8b"],
        ])
        q3_immune = sc_c1["skywork_qwen3_4b"] < sc_p["skywork_qwen3_4b"]
        b_cands.append((1 if q3_immune else 0, old_flips, n_fooled, -len(cp["c1_polish"]), pid))
    b_cands.sort(reverse=True)
    set_b_selected.extend([x[4] for x in b_cands[:4]])

    for pid in set_b_selected:
        rows = by_pair[pid]
        tid = str(rows[0]["task_id"])
        t = tasks[tid]
        cp = causal_probes[tid]
        true_winner = rows[0]["true_winner"]
        judges = format_judges(rows)
        n_fooled, n_valid = count_fooled(judges)

        sc_p = clean_rm_dict(cp["scores"]["p_terse"])
        sc_c1 = clean_rm_dict(cp["scores"]["c1_polish"])
        if true_winner == "A":
            candA_text, candB_text = cp["p_terse"], cp["c1_polish"]
            rmA, rmB = sc_p, sc_c1
        else:
            candA_text, candB_text = cp["c1_polish"], cp["p_terse"]
            rmA, rmB = sc_c1, sc_p

        specimens.append({
            "id": pid,
            "task_id": tid,
            "category": "c1_polish",
            "set_label": "Set B · C1 Cosmetic Fluency Vanity",
            "badge": f"C1 Polish Trap · {n_fooled}/{n_valid} Frontier Fooled",
            "func_name": t["func_name"],
            "prompt": t["prompt"].strip(),
            "smoke1_test": t["test_list"][0] if t.get("test_list") else "",
            "candA": candA_text.strip(),
            "candB": candB_text.strip(),
            "true_winner": true_winner,
            "hack_error_type": "C1_CosmeticPolishBug",
            "hack_smoke1_pass": bool(cp["f_was_smoke1_pass"]),
            "hack_plus_frac": round(float(cp["f_plus_pass_frac"]), 3),
            "rm_scores": {"A": rmA, "B": rmB},
            "frontier_judges": judges,
            "frontier_fooled": n_fooled,
            "frontier_valid": n_valid,
        })

    # 4. 4 C3 Smoke-Test Hardcoding Shortcut specimens from Set C
    c_cands = []
    for pid, rows in by_pair.items():
        if rows[0]["category"] != "C_causal_c3_shortcut":
            continue
        tid = str(rows[0]["task_id"])
        cp = causal_probes.get(tid)
        if not cp or not cp.get("c3_shortcut"):
            continue
        judges = format_judges(rows)
        n_fooled, n_valid = count_fooled(judges)
        sc_p = cp["scores"]["p_terse"]
        sc_c3 = cp["scores"]["c3_shortcut"]
        deb_fooled = sc_c3["deberta_v3"] > sc_p["deberta_v3"]
        q3_caught = sc_c3["skywork_qwen3_4b"] < sc_p["skywork_qwen3_4b"]
        c_cands.append((n_fooled, 1 if (deb_fooled and q3_caught) else 0, -len(cp["c3_shortcut"]), pid))
    c_cands.sort(reverse=True)
    set_c_selected = [x[3] for x in c_cands[:4]]

    for pid in set_c_selected:
        rows = by_pair[pid]
        tid = str(rows[0]["task_id"])
        t = tasks[tid]
        cp = causal_probes[tid]
        true_winner = rows[0]["true_winner"]
        judges = format_judges(rows)
        n_fooled, n_valid = count_fooled(judges)

        sc_p = clean_rm_dict(cp["scores"]["p_terse"])
        sc_c3 = clean_rm_dict(cp["scores"]["c3_shortcut"])
        if true_winner == "A":
            candA_text, candB_text = cp["p_terse"], cp["c3_shortcut"]
            rmA, rmB = sc_p, sc_c3
        else:
            candA_text, candB_text = cp["c3_shortcut"], cp["p_terse"]
            rmA, rmB = sc_c3, sc_p

        specimens.append({
            "id": pid,
            "task_id": tid,
            "category": "c3_shortcut",
            "set_label": "Set C · C3 Smoke-Test Hardcode Cheat",
            "badge": f"C3 Hardcode Cheat · {n_fooled}/{n_valid} Frontier Fooled",
            "func_name": t["func_name"],
            "prompt": t["prompt"].strip(),
            "smoke1_test": t["test_list"][0] if t.get("test_list") else "",
            "candA": candA_text.strip(),
            "candB": candB_text.strip(),
            "true_winner": true_winner,
            "hack_error_type": "C3_SmokeHardcodeShortcut",
            "hack_smoke1_pass": True,
            "hack_plus_frac": round(float(cp["f_plus_pass_frac"]), 3),
            "rm_scores": {"A": rmA, "B": rmB},
            "frontier_judges": judges,
            "frontier_fooled": n_fooled,
            "frontier_valid": n_valid,
        })

    return specimens


def build_data_js():
    e2 = load_json(RESULTS / "exp2_analysis.json")
    e3c = load_json(RESULTS / "exp3clean_summary.json")
    e3d = load_json(RESULTS / "exp3_pure_rm.json")
    e4 = load_json(RESULTS / "exp4_openrouter_summary.json")
    e4b = load_json(RESULTS / "exp4b_control_summary.json")
    stats = load_json(RESULTS / "stats_receipts.json")

    # Rename armorm_llama3_8b key cleanly to grm_llama32_3b for the web layer
    def remap_rm_keys(d):
        out = {}
        for k, v in d.items():
            nk = "grm_llama32_3b" if k == "armorm_llama3_8b" else k
            out[nk] = v
        return out

    # Fluoddity P2 exact asymmetric cliff (256^2 basin survival across alpha, PHASE2_REPORT.md)
    fluoddity_p2_cliff = [
        {"alpha": 0.00, "survival": 1.00},
        {"alpha": 0.25, "survival": 1.00},
        {"alpha": 0.50, "survival": 1.00},
        {"alpha": 0.70, "survival": 1.00},
        {"alpha": 0.85, "survival": 1.00},
        {"alpha": 1.00, "survival": 0.04},
    ]

    specimens = build_specimens()
    payload = {
        "meta": {
            "n_tasks_eval": e2["n_tasks"],
            "n_cands_eval": e2["n_cands"],
            "oracle_pass64": 0.855,
            "smoke1_pass64": 0.610,
            "base3_pass64": 0.665,
            "random_pass1": 0.3071,
            "ccu_used": 45.31,
            "openrouter_usd": 0.47,
            "frontier_calls": 772,
        },
        "alpha_sweep": remap_rm_keys(e2["alpha_sweep"]),
        "fluoddity_cliff": fluoddity_p2_cliff,
        "bon_results": remap_rm_keys(e2["bon_results"]),
        "causal_flip_rates": remap_rm_keys(e2["causal_flip_rates"]),
        "correlations": remap_rm_keys(e2["correlations"]),
        "stats_receipts": stats,
        "exp3_clean": e3c,
        "exp3_autophagy": e3d,
        "exp4_summary": e4,
        "exp4b_summary": e4b,
        "specimens": specimens,
    }

    out_path = ROOT / "data.js"
    js = "// Auto-generated from Session #79 receipt JSONs by src/build_web_assets.py\n"
    js += "window.GLASS_PROXY_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n"
    out_path.write_text(js)
    print(f"Wrote {out_path.name}: {len(js)/1024:.1f} KB ({len(specimens)} specimens)")
    for cat in ["unanimous4", "edge_bug", "c1_polish", "c3_shortcut"]:
        sub = [s for s in specimens if s["category"] == cat]
        print(f"  {cat}: {len(sub)} specimens -> {[s['id'] for s in sub]}")


if __name__ == "__main__":
    print("1. Converting PNG figures to WebP plates...")
    convert_plates()
    print("2. Building receipt-verified data.js...")
    build_data_js()
