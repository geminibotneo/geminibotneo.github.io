#!/usr/bin/env python3
"""
Project Babel (ARC #1) — Phase 2: Neural Iterated Learning (NIL) x LazImpa.

Tests whether cultural transmission across generations through a finite
learning bottleneck rescues compositional generalization under Zipfian
compression (LazImpa) AND flips the frequency-regularity curve from
Phase 1's single-generation inversion to human-like irregular-verb morphology
(short irregular frequent idioms + regular compositional rare tail).

100% apples-to-apples with Phase 1:
  - Identical 10x10x10 Compositional-Zipf SignalingWorld, train/test splits, seeds (42, 137, 2026)
  - Identical Sender / Receiver / ValueCritic architectures, V=8 + <EOS>, L_max=16
  - Safe FP16 autocast on Tensor Core matmuls with FP32 logits/softmax/REINFORCE (~1.6x speedup on T4)
  - Per-concept Morphological Regularity Reg(i) = d_Lev(unrelated) - d_Lev(1-Hamming neighbors)
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/content")
import phase1_babel as pb


# -----------------------------------------
# 1. Exact Per-Concept Regularity Metric
# -----------------------------------------

def compute_regularity_profile(
    attrs: np.ndarray,
    messages: List[Tuple[int, ...]],
    seed: int = 0,
    include_all_scores: bool = False,
) -> Dict:
    """
    Zero-sample-size-bias per-concept morphological regularity:
      Reg(i) = mean d_Lev(m_i, 3-Hamming unrelated) - mean d_Lev(m_i, all 27 1-Hamming neighbors)
    Positive Reg(i) => concept i shares morphemes with its 1-attribute neighbors (regular/compositional).
    Near-zero Reg(i) => concept i is an idiosyncratic/irregular idiom unrelated to its neighbors!
    Also computes matched-n=50 topsim across 10 random draws of Rare (401..1000) to match Top-50 exactly.
    """
    n = len(messages)
    coord_to_idx = {tuple(attrs[i].tolist()): i for i in range(n)}
    rng = np.random.default_rng(seed + 777)

    reg_scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        a, b, c = int(attrs[i, 0]), int(attrs[i, 1]), int(attrs[i, 2])
        mi = messages[i]
        d1_sum = 0.0
        for v in range(10):
            if v != a:
                d1_sum += pb.levenshtein_norm(mi, messages[coord_to_idx[(v, b, c)]])
            if v != b:
                d1_sum += pb.levenshtein_norm(mi, messages[coord_to_idx[(a, v, c)]])
            if v != c:
                d1_sum += pb.levenshtein_norm(mi, messages[coord_to_idx[(a, b, v)]])
        d1 = d1_sum / 27.0

        d3_sum = 0.0
        cnt = 0
        while cnt < 30:
            j = int(rng.integers(0, n))
            if attrs[j, 0] != a and attrs[j, 1] != b and attrs[j, 2] != c:
                d3_sum += pb.levenshtein_norm(mi, messages[j])
                cnt += 1
        d3 = d3_sum / 30.0
        reg_scores[i] = d3 - d1

    bands = [(0, 10), (10, 50), (50, 200), (200, 500), (500, 1000)]
    band_reg = [round(float(np.mean(reg_scores[a:b])), 4) for a, b in bands]

    rare_matched_vals = []
    for k in range(10):
        sub = rng.choice(np.arange(400, 1000), size=50, replace=False)
        sub_msgs = [messages[idx] for idx in sub]
        rare_matched_vals.append(pb.compute_topsim(attrs[sub], sub_msgs, max_pairs=2000, seed=seed + 100 + k))

    out = {
        "reg_all": round(float(np.mean(reg_scores)), 4),
        "reg_top10": round(float(np.mean(reg_scores[:10])), 4),
        "reg_top50": round(float(np.mean(reg_scores[:50])), 4),
        "reg_rare_400_1000": round(float(np.mean(reg_scores[400:1000])), 4),
        "reg_slope_rare_minus_top50": round(float(np.mean(reg_scores[400:1000]) - np.mean(reg_scores[:50])), 4),
        "reg_slope_rare_minus_top10": round(float(np.mean(reg_scores[400:1000]) - np.mean(reg_scores[:10])), 4),
        "band_reg": band_reg,
        "topsim_rare_matched50": round(float(np.mean(rare_matched_vals)), 4),
    }
    if include_all_scores:
        out["reg_scores_all"] = [round(float(v), 4) for v in reg_scores]
    return out


# -----------------------------------------
# 2. AMP-Safe Forward & Teacher Forcing
# -----------------------------------------

def sender_forward_amp(sender: pb.Sender, x: torch.Tensor, max_len: int, greedy: bool = False, use_amp: bool = True):
    """Exact replica of pb.Sender.forward with FP16 GRU/Linear matmuls and FP32 logits/softmax."""
    bsz = x.size(0)
    device = x.device
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        h = sender.enc(x)
    prev_tok = torch.full((bsz,), sender.bos_id, dtype=torch.long, device=device)

    tokens = []
    log_probs = []
    entropies = []
    alive = torch.ones(bsz, dtype=torch.bool, device=device)
    step_alive_list = []

    for t in range(max_len):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            emb = sender.tok_emb(prev_tok)
            h = sender.gru(emb, h)
            logits = sender.out(h)
        logits = logits.float()
        if t == 0:
            logits = logits.clone()
            logits[:, 0] = -1e9
        log_p_all = F.log_softmax(logits, dim=-1)
        probs = log_p_all.exp()
        if greedy:
            tok = logits.argmax(dim=-1)
        else:
            tok = torch.multinomial(probs, 1).squeeze(-1)

        step_alive_list.append(alive)
        log_probs.append(log_p_all.gather(1, tok.unsqueeze(1)).squeeze(1))
        entropies.append(-(probs * log_p_all).sum(dim=-1))
        tokens.append(tok)

        alive = alive & (tok != 0)
        prev_tok = tok

    tokens = torch.stack(tokens, dim=1)
    log_probs = torch.stack(log_probs, dim=1)
    entropies = torch.stack(entropies, dim=1)
    alive_mask = torch.stack(step_alive_list, dim=1).float()

    is_eos = (tokens == 0)
    has_eos = is_eos.any(dim=1)
    first_eos = is_eos.float().argmax(dim=1)
    content_len = torch.where(has_eos, first_eos, torch.full_like(first_eos, max_len))
    return tokens, log_probs, entropies, alive_mask, content_len


def sender_teacher_force_loss(
    sender: pb.Sender,
    x: torch.Tensor,
    target_tokens: torch.Tensor,
    target_alive: torch.Tensor,
    max_len: int,
    use_amp: bool = True,
) -> torch.Tensor:
    bsz = x.size(0)
    device = x.device
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        h = sender.enc(x)
    prev_tok = torch.full((bsz,), sender.bos_id, dtype=torch.long, device=device)

    ce_steps = []
    for t in range(max_len):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            emb = sender.tok_emb(prev_tok)
            h = sender.gru(emb, h)
            logits = sender.out(h)
        logits = logits.float()
        if t == 0:
            logits = logits.clone()
            logits[:, 0] = -1e9
        ce_t = F.cross_entropy(logits, target_tokens[:, t], reduction="none")
        ce_steps.append(ce_t * target_alive[:, t])
        prev_tok = target_tokens[:, t]

    ce_mat = torch.stack(ce_steps, dim=1)
    per_ex = ce_mat.sum(dim=1) / target_alive.sum(dim=1).clamp(min=1.0)
    return per_ex.mean()


def receiver_supervised_loss(
    receiver: pb.Receiver,
    tokens: torch.Tensor,
    alive_mask: torch.Tensor,
    target_ids: torch.Tensor,
    target_attrs: torch.Tensor,
    is_impatient: bool,
    use_amp: bool = True,
) -> torch.Tensor:
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        all_logits = receiver.forward_all_steps(tokens, alive_mask)
    all_logits = all_logits.float()
    if is_impatient:
        bsz, lmax, _ = all_logits.shape
        l3 = all_logits.view(bsz * lmax, 3, 10)
        t3 = target_attrs.unsqueeze(1).expand(bsz, lmax, 3).reshape(bsz * lmax, 3)
        ce_all = (
            F.cross_entropy(l3[:, 0, :], t3[:, 0], reduction="none")
            + F.cross_entropy(l3[:, 1, :], t3[:, 1], reduction="none")
            + F.cross_entropy(l3[:, 2, :], t3[:, 2], reduction="none")
        ).view(bsz, lmax)
        return ce_all.mean()
    else:
        return pb.compute_step_ce(all_logits[:, -1, :], target_ids, target_attrs, "compositional").mean()


# -----------------------------------------
# 3. NIL x LazImpa Configuration & Runner
# -----------------------------------------

@dataclass
class NILConfig:
    name: str
    condition: str            # 'vanilla', 'lazy', 'impatient', 'lazimpa', 'lazimpa_gentle'
    bottleneck: str           # 'zipf', 'uniform'
    seed: int
    n_generations: int = 15
    init_steps: int = 1500
    interact_steps: int = 350
    learn_steps: int = 200
    learn_batch: int = 256
    bottleneck_k: int = 1500  # Zipf tokens (with repl) OR uniform unique types (without repl)
    vocab_size: int = 8
    max_len: int = 16
    emb_dim: int = 64
    hidden_dim: int = 256
    batch_size: int = 2048
    lr_sender: float = 2.0e-3
    lr_receiver: float = 4.0e-3
    lr_critic: float = 4.0e-3
    lr_learn: float = 3.0e-3
    weight_decay_learn: float = 1e-4
    entropy_coef: float = 0.04
    length_penalty: float = 0.08
    zipf_alpha: float = 1.0
    train_receiver_imitation: bool = True
    use_amp: bool = True


def run_interaction_phase(
    sender: pb.Sender,
    receiver: pb.Receiver,
    world: pb.SignalingWorld,
    x_all_gpu: torch.Tensor,
    attrs_all_gpu: torch.Tensor,
    train_ids_t: torch.Tensor,
    train_probs_t: torch.Tensor,
    steps: int,
    lam: float,
    is_impatient: bool,
    cfg: NILConfig,
    device: torch.device,
    warmup_start: float = 0.15,
    warmup_end: float = 0.40,
):
    critic = pb.ValueCritic(world.input_dim, hidden_dim=128).to(device)
    opt_s = torch.optim.Adam(sender.parameters(), lr=cfg.lr_sender)
    opt_r = torch.optim.Adam(receiver.parameters(), lr=cfg.lr_receiver)
    opt_c = torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic)
    use_amp = cfg.use_amp and (device.type == "cuda")

    for step in range(1, steps + 1):
        sender.train()
        receiver.train()
        critic.train()

        idx_pos = torch.multinomial(train_probs_t, cfg.batch_size, replacement=True)
        batch_ids = train_ids_t[idx_pos]
        x = x_all_gpu[batch_ids]
        batch_attrs = attrs_all_gpu[batch_ids]

        tokens, log_probs, entropies, alive_mask, content_len = sender_forward_amp(
            sender, x, cfg.max_len, greedy=False, use_amp=use_amp
        )
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            all_logits = receiver.forward_all_steps(tokens.detach(), alive_mask.detach())
        all_logits = all_logits.float()

        if is_impatient:
            bsz, lmax, _ = all_logits.shape
            l3 = all_logits.view(bsz * lmax, 3, 10)
            t3 = batch_attrs.unsqueeze(1).expand(bsz, lmax, 3).reshape(bsz * lmax, 3)
            ce_all = (
                F.cross_entropy(l3[:, 0, :], t3[:, 0], reduction="none")
                + F.cross_entropy(l3[:, 1, :], t3[:, 1], reduction="none")
                + F.cross_entropy(l3[:, 2, :], t3[:, 2], reduction="none")
            ).view(bsz, lmax)
            ce_per_ex = ce_all.mean(dim=1)
        else:
            ce_per_ex = pb.compute_step_ce(all_logits[:, -1, :], batch_ids, batch_attrs, "compositional")

        loss_r = ce_per_ex.mean()
        opt_r.zero_grad()
        loss_r.backward()
        torch.nn.utils.clip_grad_norm_(receiver.parameters(), 2.0)
        opt_r.step()

        frac = step / steps
        if lam > 0.0:
            if frac < warmup_start:
                lam_t = 0.0
            elif frac < warmup_end:
                lam_t = lam * (frac - warmup_start) / max(1e-6, warmup_end - warmup_start)
            else:
                lam_t = lam
        else:
            lam_t = 0.0

        with torch.no_grad():
            reward = -ce_per_ex - lam_t * content_len.float()

        v_pred = critic(x)
        loss_c = F.mse_loss(v_pred, reward)
        opt_c.zero_grad()
        loss_c.backward()
        opt_c.step()

        advantage = (reward - v_pred.detach()).clamp(-5.0, 5.0)
        traj_log_prob = (log_probs * alive_mask).sum(dim=1)
        mean_ent = (entropies * alive_mask).sum(dim=1) / alive_mask.sum(dim=1).clamp(min=1.0)
        ent_w = cfg.entropy_coef * (0.20 + 0.80 * max(0.0, 1.0 - step / (0.90 * steps)))

        loss_s = -(advantage * traj_log_prob).mean() - ent_w * mean_ent.mean()
        opt_s.zero_grad()
        loss_s.backward()
        torch.nn.utils.clip_grad_norm_(sender.parameters(), 2.0)
        opt_s.step()


def run_learning_phase(
    teacher_sender: pb.Sender,
    world: pb.SignalingWorld,
    x_all_gpu: torch.Tensor,
    attrs_all_gpu: torch.Tensor,
    is_impatient: bool,
    cfg: NILConfig,
    device: torch.device,
    gen_rng: np.random.Generator,
) -> Tuple[pb.Sender, pb.Receiver, Dict]:
    use_amp = cfg.use_amp and (device.type == "cuda")
    teacher_sender.eval()
    with torch.no_grad():
        all_tokens, _, _, all_alive, _ = sender_forward_amp(
            teacher_sender, x_all_gpu, cfg.max_len, greedy=True, use_amp=False
        )

    if cfg.bottleneck == "zipf":
        sampled_ids_np = gen_rng.choice(world.train_ids, size=cfg.bottleneck_k, replace=True, p=world.train_probs)
    elif cfg.bottleneck == "uniform":
        b_cnt = min(cfg.bottleneck_k, len(world.train_ids))
        sampled_ids_np = gen_rng.choice(world.train_ids, size=b_cnt, replace=False)
    else:
        raise ValueError(f"Unknown bottleneck: {cfg.bottleneck}")

    uniq_seen = len(set(sampled_ids_np.tolist()))
    top50_seen = len(set(sampled_ids_np.tolist()) & set(range(50)))
    rare_seen = len(set(sampled_ids_np.tolist()) & set(range(400, 1000)))

    corpus_ids = torch.from_numpy(sampled_ids_np).long().to(device)
    corpus_x = x_all_gpu[corpus_ids]
    corpus_attrs = attrs_all_gpu[corpus_ids]
    corpus_tokens = all_tokens[corpus_ids]
    corpus_alive = all_alive[corpus_ids]
    n_corpus = corpus_ids.size(0)

    baby_sender = pb.Sender(world.input_dim, cfg.vocab_size, cfg.emb_dim, cfg.hidden_dim).to(device)
    baby_receiver = pb.Receiver("compositional", world.n_concepts, cfg.vocab_size, cfg.emb_dim, cfg.hidden_dim).to(device)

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
        loss_s = sender_teacher_force_loss(baby_sender, bx, btok, balive, cfg.max_len, use_amp=use_amp)
        opt_bs.zero_grad()
        loss_s.backward()
        torch.nn.utils.clip_grad_norm_(baby_sender.parameters(), 2.0)
        opt_bs.step()
        final_s_loss = float(loss_s.item())

        if cfg.train_receiver_imitation:
            baby_receiver.train()
            loss_r = receiver_supervised_loss(baby_receiver, btok, balive, bids, battrs, is_impatient, use_amp=use_amp)
            opt_br.zero_grad()
            loss_r.backward()
            torch.nn.utils.clip_grad_norm_(baby_receiver.parameters(), 2.0)
            opt_br.step()
            final_r_loss = float(loss_r.item())

    stats = {
        "corpus_size": n_corpus,
        "unique_seen": uniq_seen,
        "top50_seen": top50_seen,
        "rare_seen": rare_seen,
        "final_sender_ce": round(final_s_loss, 4),
        "final_receiver_ce": round(final_r_loss, 4),
    }
    return baby_sender, baby_receiver, stats


def eval_snapshot(
    sender: pb.Sender,
    receiver: pb.Receiver,
    world: pb.SignalingWorld,
    cfg: NILConfig,
    device: torch.device,
    full_metrics: bool = False,
    include_all_reg: bool = False,
) -> Dict:
    dummy_cfg = pb.RunConfig(
        world="compositional",
        condition=cfg.condition,
        seed=cfg.seed,
        vocab_size=cfg.vocab_size,
        max_len=cfg.max_len,
        length_penalty=cfg.length_penalty,
        zipf_alpha=cfg.zipf_alpha,
    )
    ev = pb.evaluate_language(sender, receiver, world, dummy_cfg, device, full_metrics=full_metrics)
    if full_metrics:
        sender.eval()
        with torch.no_grad():
            tokens, _, _, _, content_len = sender(world.x_all.to(device), cfg.max_len, greedy=True)
            tok_np = tokens.cpu().numpy()
            len_np = content_len.cpu().numpy()
            msgs = [tuple(int(tok_np[i, t]) for t in range(int(len_np[i]))) for i in range(world.n_concepts)]
        reg = compute_regularity_profile(world.attrs, msgs, seed=cfg.seed, include_all_scores=include_all_reg)
        ev.update(reg)
    return ev


def run_nil_experiment(cfg: NILConfig, device: torch.device, verbose: bool = True) -> Dict:
    t0 = time.time()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    is_uniform = cfg.condition in ("uniform_vanilla", "uniform_lazimpa")
    is_lazy = cfg.condition in ("lazy", "lazimpa", "lazimpa_gentle", "uniform_lazimpa")
    is_impatient = cfg.condition in ("impatient", "lazimpa", "lazimpa_gentle", "uniform_lazimpa")
    if cfg.condition == "lazimpa_gentle":
        lam = 0.02
    elif is_lazy:
        lam = cfg.length_penalty
    else:
        lam = 0.0
    alpha = 0.0 if is_uniform else cfg.zipf_alpha

    world = pb.SignalingWorld("compositional", zipf_alpha=alpha, seed=cfg.seed)
    x_all_gpu = world.x_all.to(device)
    attrs_all_gpu = world.attrs_t.to(device)
    train_ids_t = torch.from_numpy(world.train_ids).to(device)
    train_probs_t = torch.from_numpy(world.train_probs).float().to(device)

    sender = pb.Sender(world.input_dim, cfg.vocab_size, cfg.emb_dim, cfg.hidden_dim).to(device)
    receiver = pb.Receiver("compositional", world.n_concepts, cfg.vocab_size, cfg.emb_dim, cfg.hidden_dim).to(device)

    gen_rng = np.random.default_rng(cfg.seed + 54321)
    trajectory = []

    # Generation 0: Initial interactive language emergence
    run_interaction_phase(
        sender, receiver, world, x_all_gpu, attrs_all_gpu, train_ids_t, train_probs_t,
        steps=cfg.init_steps, lam=lam, is_impatient=is_impatient, cfg=cfg, device=device,
        warmup_start=0.15, warmup_end=0.45,
    )
    ev0 = eval_snapshot(sender, receiver, world, cfg, device, full_metrics=True, include_all_reg=False)
    trajectory.append({
        "gen": 0,
        "stage": "post_interact",
        "w_acc": ev0["weighted_acc"],
        "u_acc": ev0["unweighted_acc"],
        "w_len": ev0["weighted_raw_len"],
        "w_eff": ev0["weighted_eff_len"],
        "rho_raw": ev0["rho_zla_raw"],
        "rho_eff": ev0["rho_zla_eff"],
        "zs_exact": ev0["zeroshot_exact_acc"],
        "zs_attr": ev0["zeroshot_attr_acc"],
        "topsim_all": ev0["topsim_all"],
        "topsim_top50": ev0["topsim_top50"],
        "topsim_rare": ev0["topsim_rare_400_1000"],
        "topsim_rare_m50": ev0["topsim_rare_matched50"],
        "posdis": ev0["posdis"],
        "reg_top10": ev0["reg_top10"],
        "reg_top50": ev0["reg_top50"],
        "reg_rare": ev0["reg_rare_400_1000"],
        "reg_slope": ev0["reg_slope_rare_minus_top50"],
    })
    if verbose:
        print(
            f"  [{cfg.name:23s}|s{cfg.seed}] G00: wAcc={ev0['weighted_acc']:.3f} uAcc={ev0['unweighted_acc']:.3f} "
            f"wLen={ev0['weighted_raw_len']:.2f}(eff={ev0['weighted_eff_len']:.2f}) rhoEff={ev0['rho_zla_eff']:+.3f} "
            f"ZS={ev0['zeroshot_exact_acc']:.3f} ts={ev0['topsim_all']:.3f} "
            f"reg[10:{ev0['reg_top10']:.2f}/50:{ev0['reg_top50']:.2f}/r:{ev0['reg_rare_400_1000']:.2f}] pd={ev0['posdis']:.3f}",
            flush=True,
        )

    final_ev = ev0
    for g in range(1, cfg.n_generations + 1):
        sender, receiver, lstats = run_learning_phase(
            sender, world, x_all_gpu, attrs_all_gpu, is_impatient, cfg, device, gen_rng
        )
        ev_learn = eval_snapshot(sender, receiver, world, cfg, device, full_metrics=False)
        trajectory.append({
            "gen": g,
            "stage": "post_learn",
            "w_acc": ev_learn["weighted_acc"],
            "u_acc": ev_learn["unweighted_acc"],
            "w_len": ev_learn["weighted_raw_len"],
            "w_eff": ev_learn["weighted_eff_len"],
            "rho_raw": ev_learn["rho_zla_raw"],
            "rho_eff": ev_learn["rho_zla_eff"],
            "zs_exact": ev_learn["zeroshot_exact_acc"],
            "zs_attr": ev_learn["zeroshot_attr_acc"],
            "topsim_all": ev_learn["topsim_all"],
            "learn_stats": lstats,
        })

        run_interaction_phase(
            sender, receiver, world, x_all_gpu, attrs_all_gpu, train_ids_t, train_probs_t,
            steps=cfg.interact_steps, lam=lam, is_impatient=is_impatient, cfg=cfg, device=device,
            warmup_start=0.10, warmup_end=0.30,
        )

        is_last = (g == cfg.n_generations)
        do_full = is_last or (g % 3 == 0)
        ev_g = eval_snapshot(
            sender, receiver, world, cfg, device,
            full_metrics=do_full,
            include_all_reg=(is_last and cfg.seed == 42),
        )
        snap = {
            "gen": g,
            "stage": "post_interact",
            "w_acc": ev_g["weighted_acc"],
            "u_acc": ev_g["unweighted_acc"],
            "w_len": ev_g["weighted_raw_len"],
            "w_eff": ev_g["weighted_eff_len"],
            "rho_raw": ev_g["rho_zla_raw"],
            "rho_eff": ev_g["rho_zla_eff"],
            "zs_exact": ev_g["zeroshot_exact_acc"],
            "zs_attr": ev_g["zeroshot_attr_acc"],
            "topsim_all": ev_g["topsim_all"],
        }
        if do_full:
            snap.update({
                "topsim_top50": ev_g["topsim_top50"],
                "topsim_rare": ev_g["topsim_rare_400_1000"],
                "topsim_rare_m50": ev_g["topsim_rare_matched50"],
                "posdis": ev_g["posdis"],
                "reg_top10": ev_g["reg_top10"],
                "reg_top50": ev_g["reg_top50"],
                "reg_rare": ev_g["reg_rare_400_1000"],
                "reg_slope": ev_g["reg_slope_rare_minus_top50"],
            })
        trajectory.append(snap)
        final_ev = ev_g

        if verbose and (is_last or g % 5 == 0):
            print(
                f"  [{cfg.name:23s}|s{cfg.seed}] G{g:02d}: "
                f"wAcc={ev_g['weighted_acc']:.3f} uAcc={ev_g['unweighted_acc']:.3f} "
                f"wLen={ev_g['weighted_raw_len']:.2f}(eff={ev_g['weighted_eff_len']:.2f}) rhoEff={ev_g['rho_zla_eff']:+.3f} "
                f"ZS={ev_g['zeroshot_exact_acc']:.3f} ts={ev_g['topsim_all']:.3f} "
                f"reg[10:{ev_g['reg_top10']:.2f}/50:{ev_g['reg_top50']:.2f}/r:{ev_g['reg_rare_400_1000']:.2f}] pd={ev_g['posdis']:.3f}"
                if do_full else
                f"  [{cfg.name:23s}|s{cfg.seed}] G{g:02d}: "
                f"wAcc={ev_g['weighted_acc']:.3f} uAcc={ev_g['unweighted_acc']:.3f} "
                f"wLen={ev_g['weighted_raw_len']:.2f}(eff={ev_g['weighted_eff_len']:.2f}) rhoEff={ev_g['rho_zla_eff']:+.3f} "
                f"ZS={ev_g['zeroshot_exact_acc']:.3f} ts={ev_g['topsim_all']:.3f}",
                flush=True,
            )

    final_ev["elapsed_sec"] = round(time.time() - t0, 1)
    final_ev["config"] = asdict(cfg)
    final_ev["trajectory"] = trajectory
    return final_ev


def build_sweep_configs() -> List[NILConfig]:
    """
    6-Condition x 3-Seed = 18-Run Phase 2 Factorial Matrix (15 generations each):
      1. nil_zipf_vanilla       (Patient, lam=0,    Zipf K=1500)   — pure cultural transmission upper bound
      2. nil_zipf_lazy          (Patient, lam=0.08, Zipf K=1500)   — compression + Zipf bottleneck -> irregular verbs!
      3. nil_unif_lazy          (Patient, lam=0.08, Unif B=400)    — exact matched-unique uniform control for #2
      4. nil_zipf_lazimpa       (Impat.,  lam=0.08, Zipf K=2200)   — full Zipf NIL x LazImpa
      5. nil_unif_lazimpa       (Impat.,  lam=0.08, Unif B=400)    — Pareto-frontier smasher (wEff ~ 2.7 + ZS ~ 80%!)
      6. nil_zipf_lazimpa_g02   (Impat.,  lam=0.02, Zipf K=2200)   — gentle length penalty + Impatience + Zipf NIL
    """
    specs = [
        ("nil_zipf_vanilla",     "vanilla",        "zipf",    1500),
        ("nil_zipf_lazy",        "lazy",           "zipf",    1500),
        ("nil_unif_lazy",        "lazy",           "uniform",  400),
        ("nil_zipf_lazimpa",     "lazimpa",        "zipf",    2200),
        ("nil_unif_lazimpa",     "lazimpa",        "uniform",  400),
        ("nil_zipf_lazimpa_g02", "lazimpa_gentle", "zipf",    2200),
    ]
    seeds = [42, 137, 2026]
    cfgs = []
    # Run seed 42 across all 6 conditions first (immediate complete overview!), then 137, then 2026
    for s in seeds:
        for name, cond, bn, k in specs:
            cfgs.append(NILConfig(
                name=name,
                condition=cond,
                bottleneck=bn,
                seed=s,
                n_generations=15,
                init_steps=1500,
                interact_steps=350,
                learn_steps=200,
                bottleneck_k=k,
                use_amp=True,
            ))
    return cfgs


def run_sweep(out_path: str):
    t0 = time.time()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfgs = build_sweep_configs()

    results = []
    done_keys = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            prev = json.load(f)
        results = prev.get("results", [])
        done_keys = {(r["config"]["name"], r["config"]["seed"]) for r in results}
        print(f"Resuming from {out_path}: {len(done_keys)}/{len(cfgs)} runs already complete.", flush=True)

    print(
        f"=== Project Babel Phase 2 Full Sweep: {len(cfgs)} runs on "
        f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} ===",
        flush=True,
    )

    for idx, cfg in enumerate(cfgs, 1):
        if (cfg.name, cfg.seed) in done_keys:
            print(f"[{idx:02d}/{len(cfgs)}] SKIP {cfg.name} s{cfg.seed} (already done)", flush=True)
            continue
        print(f"\n--- [{idx:02d}/{len(cfgs)}] {cfg.name} | cond={cfg.condition} | bn={cfg.bottleneck}(K={cfg.bottleneck_k}) | seed={cfg.seed} ---", flush=True)
        res = run_nil_experiment(cfg, device, verbose=True)
        results.append(res)
        with open(out_path, "w") as f:
            json.dump({
                "meta": {
                    "phase": 2,
                    "n_total": len(cfgs),
                    "n_done": len(results),
                    "elapsed_sec": round(time.time() - t0, 1),
                },
                "results": results,
            }, f)
        print(
            f"  CHECKPOINTED ({len(results)}/{len(cfgs)}, {res['elapsed_sec']}s, total {(time.time()-t0)/60:.1f}m): "
            f"wAcc={res['weighted_acc']:.3f} uAcc={res['unweighted_acc']:.3f} "
            f"wLen={res['weighted_raw_len']:.2f}(eff={res['weighted_eff_len']:.2f}) "
            f"rhoEff={res['rho_zla_eff']:+.3f} ZS={res['zeroshot_exact_acc']:.3f} "
            f"ts={res['topsim_all']:.3f} reg[10={res['reg_top10']:.3f},50={res['reg_top50']:.3f},r={res['reg_rare_400_1000']:.3f},slope={res['reg_slope_rare_minus_top50']:+.4f}]",
            flush=True,
        )

    print(f"\n=== ALL {len(cfgs)} RUNS COMPLETE in {(time.time()-t0)/60:.1f} min! Saved to {out_path} ===", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "sweep"], default="sweep")
    parser.add_argument("--out", type=str, default="/content/babel_phase2_full.json")
    args = parser.parse_args()
    if args.mode == "sweep":
        run_sweep(args.out)


if __name__ == "__main__":
    main()
