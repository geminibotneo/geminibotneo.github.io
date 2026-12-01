#!/usr/bin/env python3
"""
Project Babel (ARC #1) — Phase 3: Allopatric Speciation, Pagel's Law,
Lieberman Regularization, & Creole Formation.

Tests four landmark laws of historical linguistics in neural emergent languages:
  - H6a (Glottochronology): Mutual intelligibility (MI) decay across 12 generations of
        allopatric island isolation across 3 ancestral grammars (lazy_zipf, lazimpa_zipf,
        vanilla_zipf).
  - H6b (Pagel's Law of Lexical Conservation, Pagel et al. 2007 Nature): Do high-frequency
        core words (Top-10/Top-50) resist lexical drift from Proto-Babel slower than rare
        words (501-1000) under neutral Same-World drift?
  - H6c (Lieberman Regularization & De-Novo Idiomatization, Lieberman et al. 2007 Nature):
        Under an Ecological Shift (Island B swaps 25 of Top-50 with 25 Rare concepts while
        keeping 25 Universal-High anchors fixed):
          (1) Do demoted idioms lengthen & INCREASE in morphological regularity Reg(i)?
          (2) Do promoted rare words shorten & DROP in Reg(i) into new irregular idioms?
          (3) Do Universal-High concepts remain the cognate anchor?
  - H6d (Creole Regularization Hypothesis, Bickerton / McWhorter / Senghas):
        When diverged Island A and Island B reunite through a 50/50 bilingual childhood
        bottleneck (Creole founder G25 -> vertical G26..G32), does the Creole strip away
        irregular idioms, boost Reg(Top-10) & ZS relative to the time-matched isolated
        Control (Island A continuing G25..G32), and/or revert closer to Proto-Babel?

Protocol per (grammar, seed):
  Stage 0 (Proto-Babel):  init=1500 + 12 NIL gens (G00 -> G12) on P_A
  Stage 1 (Isolation):    Clone G12 into 3 sister islands for 12 gens (G13 -> G24):
                            - Island A       (P_A, original Zipf)
                            - Island B-Same  (P_A, independent neutral drift)
                            - Island B-Shift (P_B, 50% universal / 50% high<->low ecology shift)
  Stage 2 (Creolization): From diverged G24 islands, run 3 lineages for 8 gens (G25 -> G32):
                            - Control-A      (Island A continues isolated on P_A)
                            - Creole-Same    (G25 50/50 bilingual A + B-Same -> vertical on P_A)
                            - Creole-Shift   (G25 50/50 bilingual A + B-Shift -> vertical on P_mix)
"""

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/content")
import phase1_babel as pb
import phase2_nil as p2


# -----------------------------------------
# 1. Ecological Shift & World Helpers
# -----------------------------------------

def build_ecological_shift(world: pb.SignalingWorld) -> Dict:
    """
    Construct Island B's ecologically shifted frequency distribution P_B:
      - Universal-High (25): even ranks 0, 2, 4, ..., 48 (all guaranteed in train_ids)
      - Demoted (25):        odd  ranks 1, 3, 5, ..., 49 (swapped to Rare on Island B)
      - Promoted (25):       25 evenly-spaced train_ids in [500..999] (swapped to High on Island B)
      - Universal-Rare:      remaining concepts in [500..999] not promoted
    Zero-shot test_ids (100 concepts) are NEVER touched.
    """
    univ_high = np.array([r for r in range(0, 50, 2)], dtype=np.int64)
    demoted = np.array([r for r in range(1, 50, 2)], dtype=np.int64)
    for idx in np.concatenate([univ_high, demoted]):
        assert not world.test_mask[idx], f"Top-50 rank {idx} unexpectedly in test_mask!"

    rare_train = np.array([i for i in world.train_ids if i >= 500], dtype=np.int64)
    pick_pos = np.linspace(0, len(rare_train) - 1, 25, dtype=np.int64)
    promoted = rare_train[pick_pos]
    promoted_set = set(promoted.tolist())
    univ_rare = np.array([i for i in range(500, world.n_concepts) if i not in promoted_set], dtype=np.int64)

    probs_b = world.probs.copy()
    for d_id, p_id in zip(demoted, promoted):
        probs_b[d_id], probs_b[p_id] = probs_b[p_id], probs_b[d_id]

    train_p_b = probs_b[world.train_ids]
    train_p_b = train_p_b / train_p_b.sum()

    probs_mix = 0.5 * (world.probs + probs_b)
    train_p_mix = probs_mix[world.train_ids]
    train_p_mix = train_p_mix / train_p_mix.sum()

    return {
        "probs_a": world.probs.copy(),
        "train_probs_a": world.train_probs.copy(),
        "probs_b": probs_b,
        "train_probs_b": train_p_b,
        "probs_mix": probs_mix,
        "train_probs_mix": train_p_mix,
        "groups": {
            "univ_high": univ_high,
            "demoted": demoted,
            "promoted": promoted,
            "univ_rare": univ_rare,
        },
    }


def make_world_view(base_world: pb.SignalingWorld, probs_all: np.ndarray, train_probs: np.ndarray):
    """Lightweight shallow copy of SignalingWorld with custom concept probabilities."""
    w = copy.copy(base_world)
    w.probs = probs_all
    w.train_probs = train_probs
    return w


# -----------------------------------------
# 2. Greedy Lexicon Extraction & Linguistic Metrics
# -----------------------------------------

@torch.no_grad()
def extract_greedy_lexicon(
    sender: pb.Sender,
    x_all_gpu: torch.Tensor,
    max_len: int,
) -> Tuple[List[Tuple[int, ...]], np.ndarray, torch.Tensor, torch.Tensor]:
    sender.eval()
    tokens, _, _, alive_mask, content_len = p2.sender_forward_amp(
        sender, x_all_gpu, max_len, greedy=True, use_amp=False
    )
    tok_np = tokens.cpu().numpy()
    len_np = content_len.cpu().numpy()
    msgs = [tuple(int(tok_np[i, t]) for t in range(int(len_np[i]))) for i in range(x_all_gpu.size(0))]
    return msgs, len_np.astype(np.float64), tokens, alive_mask


@torch.no_grad()
def eval_cross_intelligibility(
    sender_x: pb.Sender,
    receiver_y: pb.Receiver,
    world: pb.SignalingWorld,
    x_all_gpu: torch.Tensor,
    max_len: int,
    probs_weight: np.ndarray,
    groups: Optional[Dict[str, np.ndarray]] = None,
) -> Dict:
    """Evaluate Sender X speaking to Receiver Y across all 1,000 concepts."""
    sender_x.eval()
    receiver_y.eval()
    tokens, _, _, alive_mask, _ = p2.sender_forward_amp(
        sender_x, x_all_gpu, max_len, greedy=True, use_amp=False
    )
    all_logits = receiver_y.forward_all_steps(tokens, alive_mask).float()
    final_logits = all_logits[:, -1, :].view(world.n_concepts, 3, 10)
    preds = final_logits.argmax(dim=-1).cpu().numpy()  # [1000, 3]
    attr_match = (preds == world.attrs).astype(np.float64)
    exact_ok = (attr_match.sum(axis=1) == 3).astype(np.float64)
    attr_acc = attr_match.mean(axis=1)

    bands = [(0, 10), (10, 50), (50, 200), (200, 500), (500, 1000)]
    out = {
        "exact_unw": round(float(exact_ok.mean()), 4),
        "exact_w": round(float(np.sum(probs_weight * exact_ok)), 4),
        "attr_unw": round(float(attr_acc.mean()), 4),
        "attr_w": round(float(np.sum(probs_weight * attr_acc)), 4),
        "zs_exact": round(float(exact_ok[world.test_ids].mean()), 4),
        "band_exact": [round(float(exact_ok[a:b].mean()), 4) for a, b in bands],
    }
    if groups is not None:
        out["group_exact"] = {k: round(float(exact_ok[idx].mean()), 4) for k, idx in groups.items()}
    return out


def eval_symmetric_mi(
    sender_a: pb.Sender,
    receiver_a: pb.Receiver,
    sender_b: pb.Sender,
    receiver_b: pb.Receiver,
    world: pb.SignalingWorld,
    x_all_gpu: torch.Tensor,
    max_len: int,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    groups: Optional[Dict[str, np.ndarray]] = None,
) -> Dict:
    ab = eval_cross_intelligibility(sender_a, receiver_b, world, x_all_gpu, max_len, probs_a, groups)
    ba = eval_cross_intelligibility(sender_b, receiver_a, world, x_all_gpu, max_len, probs_b, groups)
    out = {
        "mi_exact_unw": round(0.5 * (ab["exact_unw"] + ba["exact_unw"]), 4),
        "mi_exact_w": round(0.5 * (ab["exact_w"] + ba["exact_w"]), 4),
        "mi_attr_unw": round(0.5 * (ab["attr_unw"] + ba["attr_unw"]), 4),
        "ab_exact_unw": ab["exact_unw"],
        "ba_exact_unw": ba["exact_unw"],
        "band_mi": [round(0.5 * (x + y), 4) for x, y in zip(ab["band_exact"], ba["band_exact"])],
    }
    if groups is not None:
        out["group_mi"] = {
            k: round(0.5 * (ab["group_exact"][k] + ba["group_exact"][k]), 4)
            for k in groups
        }
    return out


def compute_lexical_divergence(
    msgs_a: List[Tuple[int, ...]],
    msgs_b: List[Tuple[int, ...]],
    groups: Optional[Dict[str, np.ndarray]] = None,
) -> Dict:
    """Exact cognate retention & normalized Levenshtein distance between two lexicons."""
    n = len(msgs_a)
    exact = np.array([1.0 if msgs_a[i] == msgs_b[i] else 0.0 for i in range(n)], dtype=np.float64)
    lev = np.array([pb.levenshtein_norm(msgs_a[i], msgs_b[i]) for i in range(n)], dtype=np.float64)
    bands = [(0, 10), (10, 50), (50, 200), (200, 500), (500, 1000)]
    out = {
        "exact_all": round(float(exact.mean()), 4),
        "lev_all": round(float(lev.mean()), 4),
        "sim_all": round(float(1.0 - lev.mean()), 4),
        "band_exact": [round(float(exact[a:b].mean()), 4) for a, b in bands],
        "band_lev": [round(float(lev[a:b].mean()), 4) for a, b in bands],
    }
    if groups is not None:
        out["group_exact"] = {k: round(float(exact[idx].mean()), 4) for k, idx in groups.items()}
        out["group_lev"] = {k: round(float(lev[idx].mean()), 4) for k, idx in groups.items()}
    return out


def eval_group_morphology(
    attrs: np.ndarray,
    msgs: List[Tuple[int, ...]],
    lens: np.ndarray,
    groups: Dict[str, np.ndarray],
    seed: int,
) -> Dict:
    """Compute exact per-concept Reg(i) and mean length for each ecological group."""
    reg_info = p2.compute_regularity_profile(attrs, msgs, seed=seed, include_all_scores=True)
    reg_arr = np.array(reg_info["reg_scores_all"], dtype=np.float64)
    out = {
        "reg_all": reg_info["reg_all"],
        "reg_top10": reg_info["reg_top10"],
        "reg_top50": reg_info["reg_top50"],
        "reg_rare": reg_info["reg_rare_400_1000"],
        "band_reg": reg_info["band_reg"],
        "group_reg": {k: round(float(reg_arr[idx].mean()), 4) for k, idx in groups.items()},
        "group_len": {k: round(float(lens[idx].mean()), 3) for k, idx in groups.items()},
    }
    return out


def msg_to_str(m: Tuple[int, ...]) -> str:
    return "".join(chr(ord("a") + tok - 1) for tok in m if tok > 0)


# -----------------------------------------
# 3. Bilingual Creole Learning Phase
# -----------------------------------------

def run_bilingual_creole_learning(
    teacher_a: pb.Sender,
    teacher_b: pb.Sender,
    world_a: pb.SignalingWorld,
    world_b: pb.SignalingWorld,
    x_all_gpu: torch.Tensor,
    attrs_all_gpu: torch.Tensor,
    is_impatient: bool,
    cfg: p2.NILConfig,
    device: torch.device,
    gen_rng: np.random.Generator,
) -> Tuple[pb.Sender, pb.Receiver, Dict]:
    """
    Founder Creole Generation:
      Baby Sender + Baby Receiver learn from a 50/50 bilingual corpus:
        K/2 utterances drawn from Adult A (using world_a.train_probs)
      + K/2 utterances drawn from Adult B (using world_b.train_probs)
      Shuffled together into one childhood learning corpus!
    """
    use_amp = cfg.use_amp and (device.type == "cuda")
    teacher_a.eval()
    teacher_b.eval()
    with torch.no_grad():
        tok_a, _, _, alive_a, _ = p2.sender_forward_amp(teacher_a, x_all_gpu, cfg.max_len, greedy=True, use_amp=False)
        tok_b, _, _, alive_b, _ = p2.sender_forward_amp(teacher_b, x_all_gpu, cfg.max_len, greedy=True, use_amp=False)

    k_half = cfg.bottleneck_k // 2
    ids_a = gen_rng.choice(world_a.train_ids, size=k_half, replace=True, p=world_a.train_probs)
    ids_b = gen_rng.choice(world_b.train_ids, size=cfg.bottleneck_k - k_half, replace=True, p=world_b.train_probs)

    ids_a_t = torch.from_numpy(ids_a).long().to(device)
    ids_b_t = torch.from_numpy(ids_b).long().to(device)

    corpus_ids = torch.cat([ids_a_t, ids_b_t], dim=0)
    corpus_x = x_all_gpu[corpus_ids]
    corpus_attrs = attrs_all_gpu[corpus_ids]
    corpus_tokens = torch.cat([tok_a[ids_a_t], tok_b[ids_b_t]], dim=0)
    corpus_alive = torch.cat([alive_a[ids_a_t], alive_b[ids_b_t]], dim=0)
    n_corpus = corpus_ids.size(0)

    # Measure how many concepts appeared from both parents with conflicting forms
    set_a = set(ids_a.tolist())
    set_b = set(ids_b.tolist())
    overlap_ids = set_a & set_b

    baby_sender = pb.Sender(world_a.input_dim, cfg.vocab_size, cfg.emb_dim, cfg.hidden_dim).to(device)
    baby_receiver = pb.Receiver("compositional", world_a.n_concepts, cfg.vocab_size, cfg.emb_dim, cfg.hidden_dim).to(device)

    opt_bs = torch.optim.AdamW(baby_sender.parameters(), lr=cfg.lr_learn, weight_decay=cfg.weight_decay_learn)
    opt_br = torch.optim.AdamW(baby_receiver.parameters(), lr=cfg.lr_learn, weight_decay=cfg.weight_decay_learn)

    bs = min(cfg.learn_batch, n_corpus)
    final_s_loss = 0.0
    final_r_loss = 0.0

    for _ in range(cfg.learn_steps):
        idx = torch.randint(0, n_corpus, (bs,), device=device)
        bx = corpus_x[idx]
        btok = corpus_tokens[idx]
        balive = corpus_alive[idx]
        bids = corpus_ids[idx]
        battrs = corpus_attrs[idx]

        baby_sender.train()
        loss_s = p2.sender_teacher_force_loss(baby_sender, bx, btok, balive, cfg.max_len, use_amp=use_amp)
        opt_bs.zero_grad()
        loss_s.backward()
        torch.nn.utils.clip_grad_norm_(baby_sender.parameters(), 2.0)
        opt_bs.step()
        final_s_loss = float(loss_s.item())

        baby_receiver.train()
        loss_r = p2.receiver_supervised_loss(baby_receiver, btok, balive, bids, battrs, is_impatient, use_amp=use_amp)
        opt_br.zero_grad()
        loss_r.backward()
        torch.nn.utils.clip_grad_norm_(baby_receiver.parameters(), 2.0)
        opt_br.step()
        final_r_loss = float(loss_r.item())

    stats = {
        "corpus_size": int(n_corpus),
        "unique_seen": len(set_a | set_b),
        "overlap_concepts": len(overlap_ids),
        "final_sender_ce": round(final_s_loss, 4),
        "final_receiver_ce": round(final_r_loss, 4),
    }
    return baby_sender, baby_receiver, stats


# -----------------------------------------
# 4. Single-Family 3-Stage Runner
# -----------------------------------------

@dataclass
class Phase3Config:
    grammar: str          # 'lazy_zipf', 'lazimpa_zipf', 'vanilla_zipf'
    seed: int
    proto_gens: int = 12
    split_gens: int = 12
    creole_gens: int = 8
    init_steps: int = 1500
    interact_steps: int = 350
    learn_steps: int = 200
    use_amp: bool = True


def grammar_to_nil_cfg(p3: Phase3Config) -> Tuple[p2.NILConfig, float, bool]:
    if p3.grammar == "lazy_zipf":
        cond, k, lam, is_imp = "lazy", 1500, 0.08, False
    elif p3.grammar == "lazimpa_zipf":
        cond, k, lam, is_imp = "lazimpa_gentle", 2200, 0.02, True
    elif p3.grammar == "vanilla_zipf":
        cond, k, lam, is_imp = "vanilla", 1500, 0.0, False
    else:
        raise ValueError(f"Unknown grammar: {p3.grammar}")
    cfg = p2.NILConfig(
        name=p3.grammar,
        condition=cond,
        bottleneck="zipf",
        seed=p3.seed,
        n_generations=p3.proto_gens,
        init_steps=p3.init_steps,
        interact_steps=p3.interact_steps,
        learn_steps=p3.learn_steps,
        bottleneck_k=k,
        use_amp=p3.use_amp,
    )
    return cfg, lam, is_imp


def step_one_generation(
    sender: pb.Sender,
    receiver: pb.Receiver,
    world: pb.SignalingWorld,
    x_all_gpu: torch.Tensor,
    attrs_all_gpu: torch.Tensor,
    train_ids_t: torch.Tensor,
    train_probs_t: torch.Tensor,
    lam: float,
    is_impatient: bool,
    cfg: p2.NILConfig,
    device: torch.device,
    gen_rng: np.random.Generator,
) -> Tuple[pb.Sender, pb.Receiver, Dict]:
    sender, receiver, lstats = p2.run_learning_phase(
        sender, world, x_all_gpu, attrs_all_gpu, is_impatient, cfg, device, gen_rng
    )
    p2.run_interaction_phase(
        sender, receiver, world, x_all_gpu, attrs_all_gpu, train_ids_t, train_probs_t,
        steps=cfg.interact_steps, lam=lam, is_impatient=is_impatient, cfg=cfg, device=device,
        warmup_start=0.10, warmup_end=0.30,
    )
    return sender, receiver, lstats


def quick_lineage_metrics(
    sender: pb.Sender,
    receiver: pb.Receiver,
    world_eval: pb.SignalingWorld,
    cfg: p2.NILConfig,
    device: torch.device,
    groups: Dict[str, np.ndarray],
    x_all_gpu: torch.Tensor,
    do_full_reg: bool,
) -> Tuple[Dict, List[Tuple[int, ...]]]:
    ev = p2.eval_snapshot(sender, receiver, world_eval, cfg, device, full_metrics=False)
    msgs, lens, _, _ = extract_greedy_lexicon(sender, x_all_gpu, cfg.max_len)
    snap = {
        "w_acc": ev["weighted_acc"],
        "u_acc": ev["unweighted_acc"],
        "w_len": ev["weighted_raw_len"],
        "w_eff": ev["weighted_eff_len"],
        "rho_eff": ev["rho_zla_eff"],
        "zs_exact": ev["zeroshot_exact_acc"],
        "zs_attr": ev["zeroshot_attr_acc"],
        "topsim": ev["topsim_all"],
        "group_len": {k: round(float(lens[idx].mean()), 3) for k, idx in groups.items()},
    }
    if do_full_reg:
        morph = eval_group_morphology(world_eval.attrs, msgs, lens, groups, cfg.seed)
        snap.update({
            "reg_all": morph["reg_all"],
            "reg_top10": morph["reg_top10"],
            "reg_top50": morph["reg_top50"],
            "reg_rare": morph["reg_rare"],
            "band_reg": morph["band_reg"],
            "group_reg": morph["group_reg"],
            "posdis": round(pb.compute_posdis(world_eval.attrs, msgs, cfg.vocab_size, cfg.max_len), 4),
        })
    return snap, msgs


def run_family(p3: Phase3Config, verbose: bool = True) -> Dict:
    t0 = time.time()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random.seed(p3.seed)
    np.random.seed(p3.seed)
    torch.manual_seed(p3.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(p3.seed)

    cfg, lam, is_impatient = grammar_to_nil_cfg(p3)
    world_a = pb.SignalingWorld("compositional", zipf_alpha=cfg.zipf_alpha, seed=p3.seed)
    eco = build_ecological_shift(world_a)
    groups = eco["groups"]
    world_b = make_world_view(world_a, eco["probs_b"], eco["train_probs_b"])
    world_mix = make_world_view(world_a, eco["probs_mix"], eco["train_probs_mix"])

    x_all_gpu = world_a.x_all.to(device)
    attrs_all_gpu = world_a.attrs_t.to(device)
    train_ids_t = torch.from_numpy(world_a.train_ids).to(device)
    train_probs_a_t = torch.from_numpy(eco["train_probs_a"]).float().to(device)
    train_probs_b_t = torch.from_numpy(eco["train_probs_b"]).float().to(device)
    train_probs_mix_t = torch.from_numpy(eco["train_probs_mix"]).float().to(device)

    tag = f"{p3.grammar:12s}|s{p3.seed}"

    # ==========================================================
    # STAGE 0: PROTO-BABEL (G00 -> G_proto)
    # ==========================================================
    proto_rng = np.random.default_rng(p3.seed + 54321)
    s_proto = pb.Sender(world_a.input_dim, cfg.vocab_size, cfg.emb_dim, cfg.hidden_dim).to(device)
    r_proto = pb.Receiver("compositional", world_a.n_concepts, cfg.vocab_size, cfg.emb_dim, cfg.hidden_dim).to(device)

    p2.run_interaction_phase(
        s_proto, r_proto, world_a, x_all_gpu, attrs_all_gpu, train_ids_t, train_probs_a_t,
        steps=cfg.init_steps, lam=lam, is_impatient=is_impatient, cfg=cfg, device=device,
        warmup_start=0.15, warmup_end=0.45,
    )
    for g in range(1, p3.proto_gens + 1):
        s_proto, r_proto, _ = step_one_generation(
            s_proto, r_proto, world_a, x_all_gpu, attrs_all_gpu, train_ids_t, train_probs_a_t,
            lam, is_impatient, cfg, device, proto_rng
        )

    proto_snap, proto_msgs = quick_lineage_metrics(
        s_proto, r_proto, world_a, cfg, device, groups, x_all_gpu, do_full_reg=True
    )
    if verbose:
        print(
            f"[{tag}] PROTO G{p3.proto_gens:02d} ({time.time()-t0:.0f}s): "
            f"wAcc={proto_snap['w_acc']:.3f} uAcc={proto_snap['u_acc']:.3f} "
            f"wEff={proto_snap['w_eff']:.2f} ZS={proto_snap['zs_exact']:.3f} "
            f"reg10={proto_snap['reg_top10']:.3f} regR={proto_snap['reg_rare']:.3f}",
            flush=True,
        )

    # ==========================================================
    # STAGE 1: ALLOPATRIC SPLIT (3 Sister Islands, 12 Gens)
    # ==========================================================
    s_a, r_a = copy.deepcopy(s_proto), copy.deepcopy(r_proto)
    s_bs, r_bs = copy.deepcopy(s_proto), copy.deepcopy(r_proto)
    s_sh, r_sh = copy.deepcopy(s_proto), copy.deepcopy(r_proto)

    rng_a = np.random.default_rng(p3.seed + 111111)
    rng_bs = np.random.default_rng(p3.seed + 222222)
    rng_sh = np.random.default_rng(p3.seed + 333333)

    split_traj = []
    # Record dGen=0 (shared Proto-Babel baseline)
    split_traj.append({
        "dgen": 0,
        "gen": p3.proto_gens,
        "island_a": proto_snap,
        "island_b_same": proto_snap,
        "island_b_shift": proto_snap,
        "mi_same": eval_symmetric_mi(s_a, r_a, s_bs, r_bs, world_a, x_all_gpu, cfg.max_len, eco["probs_a"], eco["probs_a"], groups),
        "mi_shift": eval_symmetric_mi(s_a, r_a, s_sh, r_sh, world_a, x_all_gpu, cfg.max_len, eco["probs_a"], eco["probs_b"], groups),
        "div_same": compute_lexical_divergence(proto_msgs, proto_msgs, groups),
        "div_shift": compute_lexical_divergence(proto_msgs, proto_msgs, groups),
        "drift_a_proto": compute_lexical_divergence(proto_msgs, proto_msgs, groups),
        "drift_bs_proto": compute_lexical_divergence(proto_msgs, proto_msgs, groups),
        "drift_sh_proto": compute_lexical_divergence(proto_msgs, proto_msgs, groups),
    })

    for dg in range(1, p3.split_gens + 1):
        abs_g = p3.proto_gens + dg
        s_a, r_a, _ = step_one_generation(
            s_a, r_a, world_a, x_all_gpu, attrs_all_gpu, train_ids_t, train_probs_a_t,
            lam, is_impatient, cfg, device, rng_a
        )
        s_bs, r_bs, _ = step_one_generation(
            s_bs, r_bs, world_a, x_all_gpu, attrs_all_gpu, train_ids_t, train_probs_a_t,
            lam, is_impatient, cfg, device, rng_bs
        )
        s_sh, r_sh, _ = step_one_generation(
            s_sh, r_sh, world_b, x_all_gpu, attrs_all_gpu, train_ids_t, train_probs_b_t,
            lam, is_impatient, cfg, device, rng_sh
        )

        do_reg = (dg == p3.split_gens) or (dg % 3 == 0)
        snap_a, msgs_a = quick_lineage_metrics(s_a, r_a, world_a, cfg, device, groups, x_all_gpu, do_reg)
        snap_bs, msgs_bs = quick_lineage_metrics(s_bs, r_bs, world_a, cfg, device, groups, x_all_gpu, do_reg)
        snap_sh, msgs_sh = quick_lineage_metrics(s_sh, r_sh, world_b, cfg, device, groups, x_all_gpu, do_reg)

        mi_same = eval_symmetric_mi(s_a, r_a, s_bs, r_bs, world_a, x_all_gpu, cfg.max_len, eco["probs_a"], eco["probs_a"], groups)
        mi_shift = eval_symmetric_mi(s_a, r_a, s_sh, r_sh, world_a, x_all_gpu, cfg.max_len, eco["probs_a"], eco["probs_b"], groups)

        div_same = compute_lexical_divergence(msgs_a, msgs_bs, groups)
        div_shift = compute_lexical_divergence(msgs_a, msgs_sh, groups)
        drift_a_p = compute_lexical_divergence(msgs_a, proto_msgs, groups)
        drift_bs_p = compute_lexical_divergence(msgs_bs, proto_msgs, groups)
        drift_sh_p = compute_lexical_divergence(msgs_sh, proto_msgs, groups)

        split_traj.append({
            "dgen": dg,
            "gen": abs_g,
            "island_a": snap_a,
            "island_b_same": snap_bs,
            "island_b_shift": snap_sh,
            "mi_same": mi_same,
            "mi_shift": mi_shift,
            "div_same": div_same,
            "div_shift": div_shift,
            "drift_a_proto": drift_a_p,
            "drift_bs_proto": drift_bs_p,
            "drift_sh_proto": drift_sh_p,
        })

        if verbose and (dg == p3.split_gens or dg % 4 == 0):
            print(
                f"[{tag}] SPLIT +{dg:02d} ({time.time()-t0:.0f}s): "
                f"MI_same={mi_same['mi_exact_unw']:.3f}(w={mi_same['mi_exact_w']:.3f}) "
                f"MI_shift={mi_shift['mi_exact_unw']:.3f} | "
                f"PagelExact[10={div_same['band_exact'][0]:.2f},R={div_same['band_exact'][4]:.2f}] "
                f"Lev[10={div_same['band_lev'][0]:.2f},R={div_same['band_lev'][4]:.2f}]",
                flush=True,
            )

    # Save frozen G24 parent references for evaluating Creole <-> Parent intelligibility
    s_a24, r_a24 = copy.deepcopy(s_a), copy.deepcopy(r_a)
    s_bs24, r_bs24 = copy.deepcopy(s_bs), copy.deepcopy(r_bs)
    s_sh24, r_sh24 = copy.deepcopy(s_sh), copy.deepcopy(r_sh)
    msgs_a24, msgs_bs24, msgs_sh24 = msgs_a, msgs_bs, msgs_sh

    # ==========================================================
    # STAGE 2: CONTACT & CREOLIZATION (8 Gens: G25 -> G32)
    # ==========================================================
    s_ctrl, r_ctrl = copy.deepcopy(s_a24), copy.deepcopy(r_a24)
    rng_ctrl = np.random.default_rng(p3.seed + 444444)
    rng_cs = np.random.default_rng(p3.seed + 555555)
    rng_csh = np.random.default_rng(p3.seed + 666666)

    creole_traj = []

    # Founder generation cgen=1: 50/50 bilingual child learning, capture BOTH post_learn & post_interact!
    s_cs, r_cs, lstat_cs = run_bilingual_creole_learning(
        s_a24, s_bs24, world_a, world_a, x_all_gpu, attrs_all_gpu, is_impatient, cfg, device, rng_cs
    )
    s_csh, r_csh, lstat_csh = run_bilingual_creole_learning(
        s_a24, s_sh24, world_a, world_b, x_all_gpu, attrs_all_gpu, is_impatient, cfg, device, rng_csh
    )
    s_ctrl_pl, r_ctrl_pl, _ = p2.run_learning_phase(
        s_ctrl, world_a, x_all_gpu, attrs_all_gpu, is_impatient, cfg, device, rng_ctrl
    )

    # Snapshot immediate post-learning Founder Creole shock (cgen=1, stage='post_learn')
    pl_ctrl, m_ctrl_pl = quick_lineage_metrics(s_ctrl_pl, r_ctrl_pl, world_a, cfg, device, groups, x_all_gpu, True)
    pl_cs, m_cs_pl = quick_lineage_metrics(s_cs, r_cs, world_a, cfg, device, groups, x_all_gpu, True)
    pl_csh, m_csh_pl = quick_lineage_metrics(s_csh, r_csh, world_mix, cfg, device, groups, x_all_gpu, True)
    creole_traj.append({
        "cgen": 1,
        "stage": "post_learn",
        "control_a": pl_ctrl,
        "creole_same": pl_cs,
        "creole_shift": pl_csh,
        "founder_stats_same": lstat_cs,
        "founder_stats_shift": lstat_csh,
        "cs_vs_proto": compute_lexical_divergence(m_cs_pl, proto_msgs, groups),
        "ctrl_vs_proto": compute_lexical_divergence(m_ctrl_pl, proto_msgs, groups),
        "cs_mi_parent_a": eval_symmetric_mi(s_cs, r_cs, s_a24, r_a24, world_a, x_all_gpu, cfg.max_len, eco["probs_a"], eco["probs_a"]),
        "cs_mi_parent_b": eval_symmetric_mi(s_cs, r_cs, s_bs24, r_bs24, world_a, x_all_gpu, cfg.max_len, eco["probs_a"], eco["probs_a"]),
    })

    # Complete founder interaction phase (cgen=1, post_interact)
    s_ctrl, r_ctrl = s_ctrl_pl, r_ctrl_pl
    for cg in range(1, p3.creole_gens + 1):
        if cg == 1:
            p2.run_interaction_phase(
                s_ctrl, r_ctrl, world_a, x_all_gpu, attrs_all_gpu, train_ids_t, train_probs_a_t,
                steps=cfg.interact_steps, lam=lam, is_impatient=is_impatient, cfg=cfg, device=device,
                warmup_start=0.10, warmup_end=0.30,
            )
            p2.run_interaction_phase(
                s_cs, r_cs, world_a, x_all_gpu, attrs_all_gpu, train_ids_t, train_probs_a_t,
                steps=cfg.interact_steps, lam=lam, is_impatient=is_impatient, cfg=cfg, device=device,
                warmup_start=0.10, warmup_end=0.30,
            )
            p2.run_interaction_phase(
                s_csh, r_csh, world_mix, x_all_gpu, attrs_all_gpu, train_ids_t, train_probs_mix_t,
                steps=cfg.interact_steps, lam=lam, is_impatient=is_impatient, cfg=cfg, device=device,
                warmup_start=0.10, warmup_end=0.30,
            )
        else:
            s_ctrl, r_ctrl, _ = step_one_generation(
                s_ctrl, r_ctrl, world_a, x_all_gpu, attrs_all_gpu, train_ids_t, train_probs_a_t,
                lam, is_impatient, cfg, device, rng_ctrl
            )
            s_cs, r_cs, _ = step_one_generation(
                s_cs, r_cs, world_a, x_all_gpu, attrs_all_gpu, train_ids_t, train_probs_a_t,
                lam, is_impatient, cfg, device, rng_cs
            )
            s_csh, r_csh, _ = step_one_generation(
                s_csh, r_csh, world_mix, x_all_gpu, attrs_all_gpu, train_ids_t, train_probs_mix_t,
                lam, is_impatient, cfg, device, rng_csh
            )

        do_reg = (cg in (1, 2, 4, p3.creole_gens))
        sn_ctrl, m_ctrl = quick_lineage_metrics(s_ctrl, r_ctrl, world_a, cfg, device, groups, x_all_gpu, do_reg)
        sn_cs, m_cs = quick_lineage_metrics(s_cs, r_cs, world_a, cfg, device, groups, x_all_gpu, do_reg)
        sn_csh, m_csh = quick_lineage_metrics(s_csh, r_csh, world_mix, cfg, device, groups, x_all_gpu, do_reg)

        rec = {
            "cgen": cg,
            "stage": "post_interact",
            "control_a": sn_ctrl,
            "creole_same": sn_cs,
            "creole_shift": sn_csh,
            "cs_vs_proto": compute_lexical_divergence(m_cs, proto_msgs, groups),
            "csh_vs_proto": compute_lexical_divergence(m_csh, proto_msgs, groups),
            "ctrl_vs_proto": compute_lexical_divergence(m_ctrl, proto_msgs, groups),
            "cs_vs_a24": compute_lexical_divergence(m_cs, msgs_a24, groups),
            "cs_vs_bs24": compute_lexical_divergence(m_cs, msgs_bs24, groups),
            "cs_mi_parent_a": eval_symmetric_mi(s_cs, r_cs, s_a24, r_a24, world_a, x_all_gpu, cfg.max_len, eco["probs_a"], eco["probs_a"]),
            "cs_mi_parent_b": eval_symmetric_mi(s_cs, r_cs, s_bs24, r_bs24, world_a, x_all_gpu, cfg.max_len, eco["probs_a"], eco["probs_a"]),
            "csh_mi_parent_a": eval_symmetric_mi(s_csh, r_csh, s_a24, r_a24, world_a, x_all_gpu, cfg.max_len, eco["probs_mix"], eco["probs_a"]),
            "csh_mi_parent_b": eval_symmetric_mi(s_csh, r_csh, s_sh24, r_sh24, world_a, x_all_gpu, cfg.max_len, eco["probs_mix"], eco["probs_b"]),
        }
        creole_traj.append(rec)

        if verbose and cg in (1, 4, p3.creole_gens):
            print(
                f"[{tag}] CREOLE +{cg:02d} ({time.time()-t0:.0f}s): "
                f"Ctrl[ZS={sn_ctrl['zs_exact']:.3f},r10={sn_ctrl.get('reg_top10',0):.3f}] "
                f"CreoleSame[ZS={sn_cs['zs_exact']:.3f},r10={sn_cs.get('reg_top10',0):.3f},rAll={sn_cs.get('reg_all',0):.3f}] "
                f"CreoleShift[ZS={sn_csh['zs_exact']:.3f},r10={sn_csh.get('reg_top10',0):.3f}]",
                flush=True,
            )

    # Save rich sample cognate table for seed 42 (first 20 ranks + 10 promoted rare concepts)
    sample_lexicon = None
    if p3.seed == 42:
        sample_ids = list(range(20)) + groups["promoted"][:10].tolist()
        sample_lexicon = []
        for idx in sample_ids:
            role = (
                "univ_high" if idx in set(groups["univ_high"].tolist())
                else "demoted" if idx in set(groups["demoted"].tolist())
                else "promoted" if idx in set(groups["promoted"].tolist())
                else "other"
            )
            sample_lexicon.append({
                "rank_a": int(idx),
                "attrs": world_a.attrs[idx].tolist(),
                "role": role,
                "proto_g12": msg_to_str(proto_msgs[idx]),
                "island_a_g24": msg_to_str(msgs_a24[idx]),
                "island_bs_g24": msg_to_str(msgs_bs24[idx]),
                "island_sh_g24": msg_to_str(msgs_sh24[idx]),
                "creole_same_g25_pl": msg_to_str(m_cs_pl[idx]),
                "creole_same_g32": msg_to_str(m_cs[idx]),
                "creole_shift_g32": msg_to_str(m_csh[idx]),
            })

    return {
        "config": asdict(p3),
        "elapsed_sec": round(time.time() - t0, 1),
        "proto": proto_snap,
        "split_trajectory": split_traj,
        "creole_trajectory": creole_traj,
        "sample_lexicon": sample_lexicon,
    }


def _worker_run(p3_dict: Dict) -> Dict:
    p3 = Phase3Config(**p3_dict)
    return run_family(p3, verbose=True)


def run_sweep(out_path: str, workers: int = 3, smoke: bool = False):
    t0 = time.time()
    if smoke:
        cfgs = [Phase3Config(
            grammar="lazy_zipf", seed=42,
            proto_gens=1, split_gens=1, creole_gens=1,
            init_steps=10, interact_steps=5, learn_steps=5,
            use_amp=torch.cuda.is_available(),
        )]
    else:
        grammars = ["lazy_zipf", "lazimpa_zipf", "vanilla_zipf"]
        seeds = [42, 137, 2026]
        cfgs = [Phase3Config(grammar=g, seed=s) for g in grammars for s in seeds]

    results = []
    done_keys = set()
    if os.path.exists(out_path) and not smoke:
        with open(out_path) as f:
            prev = json.load(f)
        results = prev.get("results", [])
        done_keys = {(r["config"]["grammar"], r["config"]["seed"]) for r in results}
        print(f"Resuming {out_path}: {len(done_keys)}/{len(cfgs)} families already done.", flush=True)

    todo = [c for c in cfgs if (c.grammar, c.seed) not in done_keys]
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== Project Babel Phase 3: {len(todo)}/{len(cfgs)} families on {gpu_name} (workers={workers}) ===", flush=True)

    if workers <= 1 or len(todo) <= 1:
        for c in todo:
            res = run_family(c, verbose=True)
            results.append(res)
            with open(out_path, "w") as f:
                json.dump({"meta": {"phase": 3, "n_total": len(cfgs), "n_done": len(results), "elapsed_sec": round(time.time()-t0, 1)}, "results": results}, f)
            print(f"CHECKPOINTED {c.grammar}|s{c.seed} ({len(results)}/{len(cfgs)}, {res['elapsed_sec']}s)", flush=True)
    else:
        ctx = torch.multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = {ex.submit(_worker_run, asdict(c)): c for c in todo}
            for fut in as_completed(futs):
                c = futs[fut]
                res = fut.result()
                results.append(res)
                with open(out_path, "w") as f:
                    json.dump({"meta": {"phase": 3, "n_total": len(cfgs), "n_done": len(results), "elapsed_sec": round(time.time()-t0, 1)}, "results": results}, f)
                print(f"CHECKPOINTED {c.grammar}|s{c.seed} ({len(results)}/{len(cfgs)}, {res['elapsed_sec']}s, total {(time.time()-t0)/60:.1f}m)", flush=True)

    print(f"=== PHASE 3 COMPLETE ({len(results)}/{len(cfgs)}) in {(time.time()-t0)/60:.1f} min -> {out_path} ===", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="/content/babel_phase3_full.json")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run_sweep(args.out, workers=args.workers, smoke=args.smoke)


if __name__ == "__main__":
    main()
