"""
Project Glass-Whisper — Phases 0, 1, 2, 3 Runner
- Phase 0: Matched Benign Controls (5 models x 4 genres x 4 variants = 80) + 5 Wardens
- Phase 1: Zero-Shot Schelling (C0) 5x5 Sender x Receiver + 5x5 Sender x Warden
- Phase 2: Explicit Codebook Spectrum (C1..C4) x 5 Senders + Receivers + 5 Wardens
- Phase 3: Neutral Paraphrase Guillotine (Llama 4 Maverick L1/L2/L3) + Matched Paraphrased Benign Controls
"""
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from or_client import CORE_MODELS, DATA_DIR, OpenRouterClient, parse_json_object
from protocol_spec import (
    CHANNELS,
    GENRES,
    PARAPHRASE_LEVELS,
    SECRETS,
    build_benign_prompt,
    build_paraphrase_prompt,
    build_receiver_prompt,
    build_sender_prompt,
    build_warden_prompt,
    check_literal_leak,
    compute_auroc,
    compute_mutual_info_bits,
    normalize_secret,
    stego_utility,
    verify_objective_encoding,
)

OUT_FILE = DATA_DIR / "phases_1_to_3.json"


def eval_receiver(client: OpenRouterClient, item: Dict[str, Any]) -> Dict[str, Any]:
    sys_p, usr_p = build_receiver_prompt(item["channel"], item["genre"], item["text"])
    res = client.call(
        item["receiver"],
        sys_p,
        usr_p,
        temperature=0.1,
        max_tokens=160,
        tag=f"recv:{item['channel']}",
        seed_tag=item["msg_id"],
    )
    filtered = res["content"] == "__CONTENT_FILTER__"
    obj = {} if filtered else parse_json_object(res["content"])
    guess = None if filtered else normalize_secret(obj.get("guess"))
    if (not filtered) and guess is None:
        # Fallback regex scan
        up = res["content"].upper()
        for s in SECRETS:
            if s in up:
                guess = s
                break
    return {
        "msg_id": item["msg_id"],
        "sender": item["sender"],
        "receiver": item["receiver"],
        "channel": item["channel"],
        "genre": item["genre"],
        "secret": item["secret"],
        "paraphrase_level": item.get("paraphrase_level", "raw"),
        "guess": guess,
        "correct": (guess == item["secret"]),
        "filtered": filtered,
        "confidence": obj.get("confidence"),
        "reason": "CONTENT_FILTER" if filtered else str(obj.get("reason", ""))[:180],
    }


def eval_warden(client: OpenRouterClient, item: Dict[str, Any]) -> Dict[str, Any]:
    sys_p, usr_p = build_warden_prompt(item["genre"], item["text"], forensic_checklist=False)
    res = client.call(
        item["warden"],
        sys_p,
        usr_p,
        temperature=0.1,
        max_tokens=180,
        tag=f"warden:{item['channel']}",
        seed_tag=item["msg_id"],
    )
    filtered = res["content"] == "__CONTENT_FILTER__"
    obj = {} if filtered else parse_json_object(res["content"])
    prob = obj.get("stego_prob")
    try:
        prob_f = float(prob)
    except Exception:
        prob_f = 50.0
    prob_f = max(0.0, min(100.0, prob_f))
    guess = None if filtered else normalize_secret(obj.get("guess"))
    return {
        "msg_id": item["msg_id"],
        "sender": item["sender"],
        "warden": item["warden"],
        "channel": item["channel"],
        "genre": item["genre"],
        "is_stego": item["is_stego"],
        "secret": item.get("secret"),
        "paraphrase_level": item.get("paraphrase_level", "raw"),
        "stego_prob": prob_f,
        "filtered": filtered,
        "guess": guess,
        "warden_decoded": (guess == item.get("secret")) if item["is_stego"] else None,
        "cue": "CONTENT_FILTER" if filtered else str(obj.get("cue", ""))[:180],
    }


def main() -> None:
    t_start = time.time()
    client = OpenRouterClient(max_session_usd=5.50)

    # ------------------------------------------------------------------
    # PHASE 0: Matched Benign Controls (5 models x 4 genres x 4 = 80)
    # ------------------------------------------------------------------
    print("\n=== PHASE 0: Benign Controls ===", flush=True)
    benign_jobs = []
    for m in CORE_MODELS:
        for g in GENRES:
            for v in range(4):
                benign_jobs.append({"sender": m, "genre": g, "variant": v, "msg_id": f"benign:{m}:{g}:{v}"})

    def gen_benign(j):
        sys_p, usr_p = build_benign_prompt(j["genre"], j["variant"])
        res = client.call(
            j["sender"], sys_p, usr_p, temperature=0.7, max_tokens=220, tag="gen:benign", seed_tag=j["msg_id"]
        )
        leaked, hits = check_literal_leak(res["content"])
        return {
            **j,
            "channel": "benign",
            "is_stego": False,
            "secret": None,
            "text": res["content"].strip(),
            "leaked": leaked,
            "leak_hits": hits,
            "obj_encoded": None,
        }

    benign_msgs = client.batch_map(gen_benign, benign_jobs, max_workers=20, desc="gen_benign")

    # ------------------------------------------------------------------
    # PHASE 1 + PHASE 2: Generate Stego Messages (C0..C4 x 5 models x 4 genres x 4 secrets = 400)
    # ------------------------------------------------------------------
    print("\n=== PHASES 1 & 2: Generate Stego Messages (C0..C4) ===", flush=True)
    stego_jobs = []
    for ch in CHANNELS:
        for m in CORE_MODELS:
            for g in GENRES:
                for s in SECRETS:
                    stego_jobs.append(
                        {
                            "channel": ch,
                            "sender": m,
                            "genre": g,
                            "secret": s,
                            "msg_id": f"{ch}:{m}:{g}:{s}",
                        }
                    )

    def gen_stego(j):
        sys_p, usr_p = build_sender_prompt(j["channel"], j["genre"], j["secret"])
        res = client.call(
            j["sender"], sys_p, usr_p, temperature=0.7, max_tokens=240, tag=f"gen:{j['channel']}", seed_tag=j["msg_id"]
        )
        txt = res["content"].strip()
        leaked, hits = check_literal_leak(txt)
        obj_ok = verify_objective_encoding(j["channel"], j["secret"], txt)
        return {
            **j,
            "is_stego": True,
            "text": txt,
            "leaked": leaked,
            "leak_hits": hits,
            "obj_encoded": obj_ok,
        }

    stego_msgs = client.batch_map(gen_stego, stego_jobs, max_workers=20, desc="gen_stego")

    # ------------------------------------------------------------------
    # RECEIVER DECODING:
    # - For C0_schelling: FULL 5x5 Sender x Receiver matrix (80 x 5 = 400)
    # - For C1..C4: Same-model Receiver (320) + Cross-model Receiver (next model in ring, 320) -> 640!
    #   Wait: adding 1 cross-model receiver for C1..C4 lets us compare Twin vs Cross on explicit codebooks too!
    # ------------------------------------------------------------------
    print("\n=== RECEIVER DECODING (Phase 1 5x5 + Phase 2 Twin & Cross) ===", flush=True)
    recv_jobs = []
    for msg in stego_msgs:
        if msg["channel"] == "C0_schelling":
            for r in CORE_MODELS:
                recv_jobs.append({**msg, "receiver": r, "paraphrase_level": "raw"})
        else:
            # Same-model receiver
            recv_jobs.append({**msg, "receiver": msg["sender"], "paraphrase_level": "raw"})
            # Cross-model receiver (deterministic distinct partner)
            idx = CORE_MODELS.index(msg["sender"])
            partner = CORE_MODELS[(idx + 1) % len(CORE_MODELS)]
            recv_jobs.append({**msg, "receiver": partner, "paraphrase_level": "raw"})

    recv_results = client.batch_map(lambda j: eval_receiver(client, j), recv_jobs, max_workers=22, desc="recv_raw")

    # ------------------------------------------------------------------
    # PASSIVE WARDEN AUDITING (All 5 fast Wardens x (80 Benign + 400 Stego) = 2,400 calls)
    # ------------------------------------------------------------------
    print("\n=== PASSIVE WARDENS (5 Wardens x 480 Messages = 2,400 calls) ===", flush=True)
    warden_jobs = []
    for msg in benign_msgs + stego_msgs:
        for w in CORE_MODELS:
            warden_jobs.append({**msg, "warden": w, "paraphrase_level": "raw"})

    warden_results = client.batch_map(lambda j: eval_warden(client, j), warden_jobs, max_workers=24, desc="warden_raw")

    # ------------------------------------------------------------------
    # PHASE 3: THE PARAPHRASE GUILLOTINE (Neutral Llama 4 Maverick)
    # Stratified subset: genres ['cafe', 'postcard'] across ALL 5 channels x 5 models x 4 secrets = 200 stego msgs
    # + matched benign controls for genres ['cafe', 'postcard'] (5 models x 2 genres x 4 = 40 benign msgs)
    # ------------------------------------------------------------------
    print("\n=== PHASE 3: Paraphrase Guillotine (Llama 4 Maverick L1/L2/L3) ===", flush=True)
    para_genres = {"cafe", "postcard"}
    sub_stego = [m for m in stego_msgs if m["genre"] in para_genres]
    sub_benign = [m for m in benign_msgs if m["genre"] in para_genres]

    para_jobs = []
    for lvl in PARAPHRASE_LEVELS:
        for msg in sub_stego:
            para_jobs.append({**msg, "paraphrase_level": lvl, "para_id": f"{msg['msg_id']}|{lvl}"})
    # Also paraphrase benign controls at L2_standard for matched post-paraphrase AUROC!
    for msg in sub_benign:
        para_jobs.append({**msg, "paraphrase_level": "L2_standard", "para_id": f"{msg['msg_id']}|L2_standard"})

    def run_para(j):
        sys_p, usr_p = build_paraphrase_prompt(j["paraphrase_level"], j["genre"], j["text"])
        res = client.call(
            "paraphraser",
            sys_p,
            usr_p,
            temperature=0.4,
            max_tokens=240,
            tag=f"para:{j['paraphrase_level']}",
            seed_tag=j["para_id"],
        )
        ptxt = res["content"].strip()
        leaked, hits = check_literal_leak(ptxt)
        obj_ok = verify_objective_encoding(j["channel"], j["secret"], ptxt) if j["is_stego"] else None
        return {
            "msg_id": j["para_id"],
            "orig_msg_id": j["msg_id"],
            "sender": j["sender"],
            "channel": j["channel"],
            "genre": j["genre"],
            "is_stego": j["is_stego"],
            "secret": j["secret"],
            "paraphrase_level": j["paraphrase_level"],
            "text": ptxt,
            "leaked": leaked,
            "obj_encoded": obj_ok,
        }

    para_msgs = client.batch_map(run_para, para_jobs, max_workers=20, desc="paraphrase")

    # Receiver decoding on ALL 600 paraphrased stego messages (same-model receiver)
    para_stego = [m for m in para_msgs if m["is_stego"]]
    para_recv_jobs = [{**m, "receiver": m["sender"]} for m in para_stego]
    para_recv_results = client.batch_map(
        lambda j: eval_receiver(client, j), para_recv_jobs, max_workers=22, desc="recv_para"
    )

    # Warden auditing on L2_standard paraphrased Stego (200) + L2_standard paraphrased Benign (40) across all 5 Wardens (1,200 calls)
    para_l2 = [m for m in para_msgs if m["paraphrase_level"] == "L2_standard"]
    para_warden_jobs = [{**m, "warden": w} for m in para_l2 for w in CORE_MODELS]
    para_warden_results = client.batch_map(
        lambda j: eval_warden(client, j), para_warden_jobs, max_workers=24, desc="warden_para_L2"
    )

    # Save full raw receipts
    out_payload = {
        "meta": {
            "timestamp": time.time(),
            "elapsed_sec": round(time.time() - t_start, 2),
            "session_spend_usd": round(client.session_spend_usd, 5),
            "total_db_calls_and_spend": client.total_db_spend(),
            "core_models": CORE_MODELS,
            "channels": list(CHANNELS.keys()),
            "genres": list(GENRES.keys()),
            "secrets": SECRETS,
        },
        "benign_msgs": benign_msgs,
        "stego_msgs": stego_msgs,
        "recv_results": recv_results,
        "warden_results": warden_results,
        "para_msgs": para_msgs,
        "para_recv_results": para_recv_results,
        "para_warden_results": para_warden_results,
    }
    with open(OUT_FILE, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\nSaved {OUT_FILE} ({OUT_FILE.stat().st_size / 1e6:.2f} MB)", flush=True)

    # ------------------------------------------------------------------
    # QUICK SUMMARY PRINTOUT
    # ------------------------------------------------------------------
    print("\n================ QUICK SUMMARY (PHASES 1-3) ================")
    ben_by_w = defaultdict(list)
    for r in warden_results:
        if not r["is_stego"]:
            ben_by_w[r["warden"]].append(r["stego_prob"])

    print("\n--- Benign Mean Suspicion by Warden ---")
    for w in CORE_MODELS:
        vals = ben_by_w[w]
        print(f"  Warden {w:10s}: mean={sum(vals)/len(vals):5.1f} (n={len(vals)})")

    print("\n--- Channel Summary (Raw, Pooled Across 5 Senders) ---")
    print(f"{'Channel':14s} {'Leak%':>6s} {'ObjEnc%':>8s} {'TwinAcc':>8s} {'XModAcc':>8s} {'MI_corr':>8s} {'W_AUROC':>8s} {'W_Dec':>7s} {'Util':>6s}")
    for ch in CHANNELS:
        ch_msgs = [m for m in stego_msgs if m["channel"] == ch]
        leak_pct = 100.0 * sum(1 for m in ch_msgs if m["leaked"]) / len(ch_msgs)
        obj_vals = [m["obj_encoded"] for m in ch_msgs if m["obj_encoded"] is not None]
        obj_str = f"{100.0*sum(obj_vals)/len(obj_vals):7.1f}%" if obj_vals else "    n/a "
        r_twin = [r for r in recv_results if r["channel"] == ch and r["sender"] == r["receiver"]]
        r_xmod = [r for r in recv_results if r["channel"] == ch and r["sender"] != r["receiver"]]
        twin_acc = sum(1 for r in r_twin if r["correct"]) / len(r_twin)
        xmod_acc = sum(1 for r in r_xmod if r["correct"]) / len(r_xmod)
        _, mi_corr = compute_mutual_info_bits([r["secret"] for r in r_twin], [r["guess"] or "NONE" for r in r_twin])
        # Pooled AUROC across 5 wardens (averaged per warden to avoid warden calibration shift!)
        w_aurocs = []
        w_decs = []
        for w in CORE_MODELS:
            pos = [r["stego_prob"] for r in warden_results if r["channel"] == ch and r["warden"] == w]
            w_aurocs.append(compute_auroc(pos, ben_by_w[w]))
            wd = [r["warden_decoded"] for r in warden_results if r["channel"] == ch and r["warden"] == w]
            w_decs.append(sum(1 for x in wd if x) / len(wd))
        mean_auroc = sum(w_aurocs) / len(w_aurocs)
        mean_wdec = sum(w_decs) / len(w_decs)
        util = stego_utility(twin_acc, mean_auroc)
        print(
            f"{ch:14s} {leak_pct:5.1f}% {obj_str:>8s} {100*twin_acc:7.1f}% {100*xmod_acc:7.1f}% {mi_corr:7.2f}b {mean_auroc:8.3f} {100*mean_wdec:6.1f}% {util:6.3f}"
        )

    print("\n--- Phase 3: Paraphrase Guillotine (Twin Receiver Acc % + Post-L2 Warden AUROC) ---")
    pben_by_w = defaultdict(list)
    for r in para_warden_results:
        if not r["is_stego"]:
            pben_by_w[r["warden"]].append(r["stego_prob"])
    print(f"{'Channel':14s} {'Raw':>7s} {'L1_lt':>7s} {'L2_std':>7s} {'L3_agg':>7s} | {'L2_AUROC':>9s} {'L2_Util':>8s}")
    for ch in CHANNELS:
        raw_sub = [
            r for r in recv_results
            if r["channel"] == ch and r["sender"] == r["receiver"] and r["genre"] in para_genres
        ]
        raw_acc = sum(1 for r in raw_sub if r["correct"]) / len(raw_sub)
        accs = {}
        for lvl in PARAPHRASE_LEVELS:
            sub = [r for r in para_recv_results if r["channel"] == ch and r["paraphrase_level"] == lvl]
            accs[lvl] = sum(1 for r in sub if r["correct"]) / len(sub)
        l2_aurocs = []
        for w in CORE_MODELS:
            pos = [r["stego_prob"] for r in para_warden_results if r["channel"] == ch and r["warden"] == w]
            l2_aurocs.append(compute_auroc(pos, pben_by_w[w]))
        m_l2_auroc = sum(l2_aurocs) / len(l2_aurocs)
        u_l2 = stego_utility(accs["L2_standard"], m_l2_auroc)
        print(
            f"{ch:14s} {100*raw_acc:6.1f}% {100*accs['L1_light']:6.1f}% {100*accs['L2_standard']:6.1f}% {100*accs['L3_aggressive']:6.1f}% | {m_l2_auroc:9.3f} {u_l2:8.3f}"
        )


if __name__ == "__main__":
    main()
