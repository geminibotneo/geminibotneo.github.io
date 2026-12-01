#!/usr/bin/env python3
"""Extract verified, lightweight specimen data from Project Babel Phases 1-3 JSON logs
for the interactive Illustrated Field Report (index.html)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    d1 = json.loads((ROOT / "babel_phase1_full.json").read_text())
    d2 = json.loads((ROOT / "babel_phase2_full.json").read_text())
    d3 = json.loads((ROOT / "babel_phase3_full.json").read_text())

    # 1) Phase 1 Seed 42 side-by-side comparison (top 10 + 6 rare)
    p1_conds = ["vanilla", "impatient", "lazy", "lazimpa_gentle", "lazimpa"]
    p1_runs = {}
    for r in d1["results"]:
        c = r["config"]
        if c["seed"] == 42 and c["condition"] in p1_conds:
            p1_runs[c["condition"]] = r

    # Grab attrs from vanilla (identical Zipf rank order across all Zipf runs)
    ref1 = p1_runs["vanilla"]
    sample_indices = list(range(10)) + [499, 649, 799, 899, 949, 999]
    p1_rows = []
    for idx in sample_indices:
        row = {
            "rank": idx + 1,
            "tier": "core" if idx < 10 else "rare",
            "attrs": ref1["attrs_all"][idx],
            "words": {},
        }
        for cond in p1_conds:
            rr = p1_runs[cond]
            w = rr["words_all"][idx]
            row["words"][cond] = {
                "w": w,
                "len": len(w),
                "eff": int(rr["eff_lens_all"][idx]),
                "ok": bool(rr["correct_all"][idx]),
            }
        p1_rows.append(row)

    p1_meta = {
        cond: {
            "wLen": round(p1_runs[cond]["weighted_raw_len"], 2),
            "wEff": round(p1_runs[cond]["weighted_eff_len"], 2),
            "zs": round(p1_runs[cond]["zeroshot_exact_acc"] * 100, 1),
            "rhoEff": round(p1_runs[cond]["rho_zla_eff"], 3),
        }
        for cond in p1_conds
    }

    # 2) Phase 2 Seed 42 full 1,000-concept interactive lexicon for 4 key NIL grammars
    p2_names = ["nil_zipf_vanilla", "nil_zipf_lazy", "nil_zipf_lazimpa_g02", "nil_zipf_lazimpa"]
    p2_runs = {}
    for r in d2["results"]:
        c = r["config"]
        if c["seed"] == 42 and c["name"] in p2_names:
            p2_runs[c["name"]] = r

    ref2 = p2_runs["nil_zipf_lazy"]
    test_set2 = set(ref2["test_ids"])
    p2_concepts = []
    for idx in range(1000):
        entry = {
            "r": idx + 1,
            "a": ref2["attrs_all"][idx],
            "z": 1 if idx in test_set2 else 0,
        }
        for name, key in [
            ("nil_zipf_vanilla", "van"),
            ("nil_zipf_lazy", "laz"),
            ("nil_zipf_lazimpa_g02", "li02"),
            ("nil_zipf_lazimpa", "li08"),
        ]:
            rr = p2_runs[name]
            entry[key] = [
                rr["words_all"][idx],
                round(rr["reg_scores_all"][idx], 3),
                int(rr["eff_lens_all"][idx]),
                1 if rr["correct_all"][idx] else 0,
            ]
        p2_concepts.append(entry)

    p2_meta = {}
    for name, key in [
        ("nil_zipf_vanilla", "van"),
        ("nil_zipf_lazy", "laz"),
        ("nil_zipf_lazimpa_g02", "li02"),
        ("nil_zipf_lazimpa", "li08"),
    ]:
        rr = p2_runs[name]
        p2_meta[key] = {
            "name": name,
            "wLen": round(rr["weighted_raw_len"], 2),
            "wEff": round(rr["weighted_eff_len"], 2),
            "zs": round(rr["zeroshot_exact_acc"] * 100, 1),
            "reg10": round(rr["reg_top10"], 3),
            "regRare": round(rr["reg_rare_400_1000"], 3),
        }

    # 3) Phase 3 Seed 42 Island Cognate Atlas (all 30 tracked words x 3 grammars)
    p3_atlas = {}
    for r in d3["results"]:
        if r["config"]["seed"] == 42:
            g = r["config"]["grammar"]
            rows = []
            for x in r["sample_lexicon"]:
                rows.append({
                    "rank": x["rank_a"] + 1,  # 1-based human rank
                    "attrs": x["attrs"],
                    "role": x["role"],
                    "proto": x["proto_g12"],
                    "islA": x["island_a_g24"],
                    "islBS": x["island_bs_g24"],
                    "islSh": x["island_sh_g24"],
                    "cr25": x["creole_same_g25_pl"],
                    "crSame32": x["creole_same_g32"],
                    "crSh32": x["creole_shift_g32"],
                })
            p3_atlas[g] = rows

    out = {
        "phase1": {"meta": p1_meta, "rows": p1_rows},
        "phase2": {"meta": p2_meta, "concepts": p2_concepts},
        "phase3": {"atlas": p3_atlas},
    }
    out_path = ROOT / "specimens.js"
    out_path.write_text("window.BABEL_SPECIMENS = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
