#!/usr/bin/env python3
"""
Project Babel (ARC #1) — Phase 1: Zipf's Law of Abbreviation, Anti-Efficient Encoding,
and the "Irregular Verb" Clash in Compositional Emergent Communication.

Runs controlled multi-seed REINFORCE signaling games on GPU across:
  World A (Atomic-Zipf):        1000 atomic concepts, Zipf(alpha=1.0), H_8(P)=2.495 sym
  World B (Compositional-Zipf): 10x10x10 structured attributes, IDENTICAL Zipf(alpha=1.0)
                                with 100 held-out unseen combinations for zero-shot testing.

Conditions:
  1. vanilla        (Zipf world, patient listener, lambda=0)
  2. lazy           (Zipf world, patient listener, lambda>0)
  3. impatient      (Zipf world, impatient all-prefix listener, lambda=0)
  4. lazimpa        (Zipf world, impatient listener + lambda>0)
  5. uniform_lazimpa(Uniform world control, impatient listener + lambda>0)
"""

import argparse
import heapq
import json
import math
import os
import random
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# 1. Information Theory Helpers
# -----------------------------

def zipf_probs(n: int, alpha: float = 1.0) -> np.ndarray:
    ranks = np.arange(1, n + 1, dtype=np.float64)
    w = ranks ** (-alpha)
    return w / w.sum()


def shannon_entropy_base(probs: np.ndarray, base: int) -> float:
    p = probs[probs > 0]
    return float(-np.sum(p * np.log(p)) / math.log(base))


def huffman_avg_length(probs: np.ndarray, arity: int) -> float:
    """Exact optimal V-ary prefix-free Huffman average codeword length."""
    n = len(probs)
    if n <= 1:
        return 0.0
    # Pad with zero-probability dummy leaves so (n - 1) % (arity - 1) == 0
    rem = (n - 1) % (arity - 1)
    pad = (arity - 1 - rem) % (arity - 1)
    heap = [(float(p), idx, [idx]) for idx, p in enumerate(probs)]
    for j in range(pad):
        heap.append((0.0, n + j, []))
    heapq.heapify(heap)
    lengths = np.zeros(n, dtype=np.int64)
    next_id = n + pad
    while len(heap) > 1:
        total_p = 0.0
        merged = []
        for _ in range(arity):
            p, _, leaves = heapq.heappop(heap)
            total_p += p
            merged.extend(leaves)
        for leaf in merged:
            lengths[leaf] += 1
        heapq.heappush(heap, (total_p, next_id, merged))
        next_id += 1
    return float(np.sum(probs * lengths))


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    # Average ranks for ties
    for arr, r in ((x, rx), (y, ry)):
        order = np.argsort(arr)
        s = arr[order]
        i = 0
        while i < len(s):
            j = i + 1
            while j < len(s) and s[j] == s[i]:
                j += 1
            if j - i > 1:
                avg = 0.5 * (i + j - 1)
                r[order[i:j]] = avg
            i = j
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 1e-12 else 0.0


def levenshtein_norm(a: Tuple[int, ...], b: Tuple[int, ...]) -> float:
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 0.0
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb] / max(la, lb)


def compute_topsim(attrs: np.ndarray, messages: List[Tuple[int, ...]], max_pairs: int = 8000, seed: int = 0) -> float:
    """Topographic similarity: Spearman corr(semantic Hamming dist, normalized Levenshtein dist)."""
    n = len(messages)
    if n < 4:
        return 0.0
    rng = np.random.default_rng(seed)
    total_pairs = n * (n - 1) // 2
    sem_d = []
    msg_d = []
    if total_pairs <= max_pairs:
        for i in range(n):
            for j in range(i + 1, n):
                sem_d.append(float(np.sum(attrs[i] != attrs[j])))
                msg_d.append(levenshtein_norm(messages[i], messages[j]))
    else:
        i_idx = rng.integers(0, n, size=max_pairs)
        j_idx = rng.integers(0, n, size=max_pairs)
        for i, j in zip(i_idx, j_idx):
            if i == j:
                continue
            sem_d.append(float(np.sum(attrs[i] != attrs[j])))
            msg_d.append(levenshtein_norm(messages[i], messages[j]))
    return spearman_corr(np.array(sem_d), np.array(msg_d))


def compute_posdis(attrs: np.ndarray, messages: List[Tuple[int, ...]], vocab_size: int, max_len: int) -> float:
    """Positional disentanglement (Chaabouni et al., 2020): normalized MI gap per symbol position."""
    n, n_attr = attrs.shape
    # Pad messages with 0 (EOS/pad) to fixed width
    pos_scores = []
    for t in range(max_len):
        syms = np.array([m[t] if t < len(m) else 0 for m in messages], dtype=np.int64)
        # Entropy of symbol at position t
        _, cnts = np.unique(syms, return_counts=True)
        p_s = cnts / n
        h_s = float(-np.sum(p_s * np.log(p_s + 1e-12)))
        if h_s < 0.05:
            continue
        mis = []
        for a in range(n_attr):
            vals = attrs[:, a]
            # Joint MI(syms, vals)
            joint = np.zeros((vocab_size + 1, 10), dtype=np.float64)
            for s_v, a_v in zip(syms, vals):
                joint[s_v, a_v] += 1.0
            joint /= n
            ps = joint.sum(axis=1, keepdims=True)
            pa = joint.sum(axis=0, keepdims=True)
            mask = joint > 0
            mi = float(np.sum(joint[mask] * np.log(joint[mask] / (ps @ pa)[mask])))
            mis.append(mi)
        mis.sort(reverse=True)
        pos_scores.append((mis[0] - mis[1]) / h_s)
    return float(np.mean(pos_scores)) if pos_scores else 0.0


# -----------------------------
# 2. World Definitions
# -----------------------------

class SignalingWorld:
    def __init__(self, mode: str, zipf_alpha: float, seed: int):
        """
        mode: 'atomic' (1000 one-hot concepts) or 'compositional' (10x10x10 attributes)
        """
        self.mode = mode
        self.n_concepts = 1000
        self.n_attr = 3
        self.n_val = 10
        rng = np.random.default_rng(seed + 10007)

        # Build canonical 10x10x10 attribute table, then randomly permute ranks so
        # Zipf frequency is assigned to specific combinations while marginals stay balanced.
        grid = np.array([(a, b, c) for a in range(10) for b in range(10) for c in range(10)], dtype=np.int64)
        perm = rng.permutation(self.n_concepts)
        self.attrs = grid[perm]  # shape [1000, 3], index = frequency rank (0 = most frequent)

        if zipf_alpha > 0.0:
            self.probs = zipf_probs(self.n_concepts, zipf_alpha)
        else:
            self.probs = np.full(self.n_concepts, 1.0 / self.n_concepts, dtype=np.float64)

        # Train / zero-shot held-out split (for compositional world, hold out 100 mid/rare items)
        self.test_mask = np.zeros(self.n_concepts, dtype=bool)
        if mode == "compositional":
            # Hold out 100 items from ranks 50..999 (so top-50 frequent idioms & all attribute values are seen)
            candidates = np.arange(50, self.n_concepts)
            chosen = rng.choice(candidates, size=100, replace=False)
            self.test_mask[chosen] = True
            # Verify every attribute value appears in train >= 50 times
            train_attrs = self.attrs[~self.test_mask]
            for col in range(3):
                counts = np.bincount(train_attrs[:, col], minlength=10)
                assert counts.min() >= 50, f"Sparse attribute value in train split: {counts}"

        self.train_ids = np.where(~self.test_mask)[0]
        self.test_ids = np.where(self.test_mask)[0]
        train_p = self.probs[self.train_ids]
        self.train_probs = train_p / train_p.sum()

        # Precompute input features for all 1000 concepts
        if mode == "atomic":
            self.input_dim = self.n_concepts
            self.x_all = torch.eye(self.n_concepts, dtype=torch.float32)
        else:
            self.input_dim = self.n_attr * self.n_val  # 30
            feats = np.zeros((self.n_concepts, self.input_dim), dtype=np.float32)
            for i in range(self.n_concepts):
                for a in range(3):
                    feats[i, a * 10 + self.attrs[i, a]] = 1.0
            self.x_all = torch.from_numpy(feats)

        self.attrs_t = torch.from_numpy(self.attrs)


# -----------------------------
# 3. Neural Agents (Sender, Receiver, Critic)
# -----------------------------

class Sender(nn.Module):
    def __init__(self, input_dim: int, vocab_size: int, emb_dim: int, hidden_dim: int):
        super().__init__()
        # Token 0 = EOS, tokens 1..vocab_size = content symbols, token vocab_size+1 = BOS
        self.vocab_size = vocab_size
        self.bos_id = vocab_size + 1
        self.enc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.tok_emb = nn.Embedding(vocab_size + 2, emb_dim)
        self.gru = nn.GRUCell(emb_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, vocab_size + 1)  # 0..vocab_size (0 = EOS)

    def forward(self, x: torch.Tensor, max_len: int, greedy: bool = False):
        bsz = x.size(0)
        device = x.device
        h = self.enc(x)
        prev_tok = torch.full((bsz,), self.bos_id, dtype=torch.long, device=device)

        tokens = []
        log_probs = []
        entropies = []
        alive = torch.ones(bsz, dtype=torch.bool, device=device)
        step_alive_list = []

        for t in range(max_len):
            emb = self.tok_emb(prev_tok)
            h = self.gru(emb, h)
            logits = self.out(h)
            if t == 0:
                # Forbid empty 0-length message: every utterance has >= 1 content symbol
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

            # Sequence ends once EOS (0) is emitted; EOS step itself is still "alive" for gradient
            alive = alive & (tok != 0)
            prev_tok = tok

        tokens = torch.stack(tokens, dim=1)          # [B, L]
        log_probs = torch.stack(log_probs, dim=1)    # [B, L]
        entropies = torch.stack(entropies, dim=1)    # [B, L]
        alive_mask = torch.stack(step_alive_list, dim=1).float()  # [B, L], 1 up to & incl EOS

        # Content length = number of non-EOS symbols before first EOS
        # If EOS emitted at index k, alive_mask has (k+1) ones and tokens[:, k] == 0 -> content_len = k
        # If never emitted EOS, alive_mask has max_len ones and tokens[:, -1] != 0 -> content_len = max_len
        is_eos = (tokens == 0)
        has_eos = is_eos.any(dim=1)
        first_eos = is_eos.float().argmax(dim=1)  # valid only where has_eos
        content_len = torch.where(has_eos, first_eos, torch.full_like(first_eos, max_len))

        return tokens, log_probs, entropies, alive_mask, content_len


class Receiver(nn.Module):
    def __init__(self, mode: str, n_concepts: int, vocab_size: int, emb_dim: int, hidden_dim: int):
        super().__init__()
        self.mode = mode
        self.tok_emb = nn.Embedding(vocab_size + 1, emb_dim)  # 0=EOS, 1..V=content
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        if mode == "atomic":
            self.head = nn.Linear(hidden_dim, n_concepts)
        else:
            self.head = nn.Linear(hidden_dim, 30)  # 3 x 10

    def forward_all_steps(self, tokens: torch.Tensor, alive_mask: torch.Tensor) -> torch.Tensor:
        """
        Fused cuDNN GRU over tokens, causally clamped at the first EOS (last alive step).
        Bit-equivalent to freezing hidden state after EOS, ~10x faster on GPU.
        Returns logits of shape [B, L, out_dim].
        """
        bsz, max_len = tokens.shape
        emb = self.tok_emb(tokens)                # [B, L, E]
        out_h, _ = self.gru(emb)                  # [B, L, H]
        # Last alive index = sum(alive_mask) - 1 (in 0..max_len-1)
        last_idx = alive_mask.sum(dim=1).long().clamp(min=1) - 1  # [B]
        steps = torch.arange(max_len, device=tokens.device).unsqueeze(0)  # [1, L]
        clamped = torch.minimum(steps, last_idx.unsqueeze(1))     # [B, L]
        gathered_h = out_h.gather(1, clamped.unsqueeze(-1).expand(-1, -1, out_h.size(-1)))
        return self.head(gathered_h)


class ValueCritic(nn.Module):
    """Unbiased per-input baseline V(x) to cut REINFORCE variance on skewed Zipf tails."""
    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# -----------------------------
# 4. Loss & Training Loop
# -----------------------------

@dataclass
class RunConfig:
    world: str           # 'atomic' or 'compositional'
    condition: str       # 'vanilla', 'lazy', 'impatient', 'lazimpa', 'uniform_lazimpa'
    seed: int
    vocab_size: int = 8
    max_len: int = 16
    emb_dim: int = 64
    hidden_dim: int = 256
    batch_size: int = 2048
    steps: int = 5000
    lr_sender: float = 2.0e-3
    lr_receiver: float = 4.0e-3
    lr_critic: float = 4.0e-3
    entropy_coef: float = 0.04
    length_penalty: float = 0.08  # nats per symbol (used in lazy / lazimpa / uniform_lazimpa)
    zipf_alpha: float = 1.0


def compute_step_ce(logits_t: torch.Tensor, target_ids: torch.Tensor, target_attrs: torch.Tensor, mode: str) -> torch.Tensor:
    """Returns per-example cross-entropy in nats, shape [B]."""
    if mode == "atomic":
        return F.cross_entropy(logits_t, target_ids, reduction="none")
    else:
        b = logits_t.size(0)
        l3 = logits_t.view(b, 3, 10)
        ce = (
            F.cross_entropy(l3[:, 0, :], target_attrs[:, 0], reduction="none")
            + F.cross_entropy(l3[:, 1, :], target_attrs[:, 1], reduction="none")
            + F.cross_entropy(l3[:, 2, :], target_attrs[:, 2], reduction="none")
        )
        return ce


def evaluate_language(
    sender: Sender,
    receiver: Receiver,
    world: SignalingWorld,
    cfg: RunConfig,
    device: torch.device,
    full_metrics: bool = True,
) -> Dict:
    sender.eval()
    receiver.eval()
    with torch.no_grad():
        x_all = world.x_all.to(device)
        attrs_all = world.attrs_t.to(device)
        ids_all = torch.arange(world.n_concepts, device=device)

        tokens, _, _, alive_mask, content_len = sender(x_all, cfg.max_len, greedy=True)
        all_logits = receiver.forward_all_steps(tokens, alive_mask)  # [N, L, D]

        # Accuracy at every prefix step t = 0..L-1
        if world.mode == "atomic":
            preds = all_logits.argmax(dim=-1)  # [N, L]
            correct_steps = (preds == ids_all.unsqueeze(1))  # [N, L]
            final_ce = compute_step_ce(all_logits[:, -1, :], ids_all, attrs_all, "atomic")
        else:
            l3 = all_logits.view(world.n_concepts, cfg.max_len, 3, 10)
            preds = l3.argmax(dim=-1)  # [N, L, 3]
            attr_match = (preds == attrs_all.unsqueeze(1))  # [N, L, 3]
            correct_steps = attr_match.all(dim=-1)  # [N, L]
            final_attr_acc = attr_match[:, -1, :].float().mean(dim=-1)  # [N]
            final_ce = compute_step_ce(all_logits[:, -1, :], ids_all, attrs_all, "compositional")

        final_correct = correct_steps[:, -1].cpu().numpy().astype(np.float64)
        raw_lens = content_len.cpu().numpy().astype(np.int64)
        tokens_np = tokens.cpu().numpy()
        correct_steps_np = correct_steps.cpu().numpy()

        # Effective identification length t*: earliest step (1-indexed) where receiver is correct
        # AND remains correct through the end (or max_len if never right at end)
        eff_lens = np.full(world.n_concepts, cfg.max_len, dtype=np.int64)
        for i in range(world.n_concepts):
            if final_correct[i] > 0.5:
                # Find earliest t such that correct_steps_np[i, t:] are all True
                for t in range(cfg.max_len):
                    if correct_steps_np[i, t:].all():
                        eff_lens[i] = t + 1
                        break

        # Extract discrete messages as tuples of content symbols (1..V)
        messages: List[Tuple[int, ...]] = []
        alphabet = "abcdefgh"
        word_strings: List[str] = []
        for i in range(world.n_concepts):
            L = int(raw_lens[i])
            seq = tuple(int(tokens_np[i, t]) for t in range(L))
            messages.append(seq)
            word_strings.append("".join(alphabet[s - 1] for s in seq))

        # Prefix-free check among unique messages
        unique_msgs = set(messages)
        prefix_collisions = 0
        for m in messages:
            is_prefix_of_other = any((len(other) > len(m) and other[:len(m)] == m) for other in unique_msgs)
            if is_prefix_of_other:
                prefix_collisions += 1
        prefix_free_frac = 1.0 - prefix_collisions / world.n_concepts

        probs = world.probs
        train_idx = world.train_ids
        test_idx = world.test_ids

        # Weighted & unweighted accuracies
        weighted_acc = float(np.sum(probs[train_idx] / probs[train_idx].sum() * final_correct[train_idx]))
        unweighted_acc = float(np.mean(final_correct[train_idx]))
        weighted_len = float(np.sum(probs * raw_lens))
        unweighted_len = float(np.mean(raw_lens))
        weighted_eff_len = float(np.sum(probs * eff_lens))
        unweighted_eff_len = float(np.mean(eff_lens))

        # Zipf's Law of Abbreviation correlations (on train items)
        log_p_train = np.log(probs[train_idx])
        rho_zla_raw = spearman_corr(log_p_train, raw_lens[train_idx])
        rho_zla_eff = spearman_corr(log_p_train, eff_lens[train_idx])
        # Also correlate against negative rank (identical to log_p for Zipf, informative for Uniform control!)
        neg_rank_train = -train_idx.astype(np.float64)
        rho_rank_raw = spearman_corr(neg_rank_train, raw_lens[train_idx])

        # Rank-band mean lengths (1-10, 11-50, 51-200, 201-500, 501-1000)
        bands = [(0, 10), (10, 50), (50, 200), (200, 500), (500, 1000)]
        band_raw_len = [float(np.mean(raw_lens[a:b])) for a, b in bands]
        band_eff_len = [float(np.mean(eff_lens[a:b])) for a, b in bands]
        band_acc = [float(np.mean(final_correct[a:b])) for a, b in bands]

        res = {
            "weighted_acc": round(weighted_acc, 4),
            "unweighted_acc": round(unweighted_acc, 4),
            "final_ce_weighted": round(float(np.sum(probs * final_ce.cpu().numpy())), 4),
            "weighted_raw_len": round(weighted_len, 4),
            "unweighted_raw_len": round(unweighted_len, 4),
            "weighted_eff_len": round(weighted_eff_len, 4),
            "unweighted_eff_len": round(unweighted_eff_len, 4),
            "huffman_bound": round(huffman_avg_length(probs, cfg.vocab_size), 4),
            "shannon_bound": round(shannon_entropy_base(probs, cfg.vocab_size), 4),
            "rho_zla_raw": round(rho_zla_raw, 4),
            "rho_zla_eff": round(rho_zla_eff, 4),
            "rho_rank_raw": round(rho_rank_raw, 4),
            "unique_messages": len(unique_msgs),
            "prefix_free_frac": round(prefix_free_frac, 4),
            "band_raw_len": [round(v, 3) for v in band_raw_len],
            "band_eff_len": [round(v, 3) for v in band_eff_len],
            "band_acc": [round(v, 3) for v in band_acc],
            "top20_words": word_strings[:20],
            "rare10_words": word_strings[-10:],
            "raw_lens_all": raw_lens.tolist(),
            "eff_lens_all": eff_lens.tolist(),
            "correct_all": final_correct.astype(int).tolist(),
        }

        if world.mode == "compositional":
            zs_exact = float(np.mean(final_correct[test_idx]))
            zs_attr = float(final_attr_acc[test_idx].mean().item())
            train_attr = float(final_attr_acc[train_idx].mean().item())
            res.update({
                "train_attr_acc": round(train_attr, 4),
                "zeroshot_exact_acc": round(zs_exact, 4),
                "zeroshot_attr_acc": round(zs_attr, 4),
            })
            if full_metrics:
                topsim_all = compute_topsim(world.attrs, messages, max_pairs=12000, seed=cfg.seed)
                # Tiered local topsim to test Hypothesis H4 (The Irregular Verb Hypothesis!)
                topsim_top50 = compute_topsim(world.attrs[:50], messages[:50], max_pairs=5000, seed=cfg.seed + 1)
                topsim_top100 = compute_topsim(world.attrs[:100], messages[:100], max_pairs=5000, seed=cfg.seed + 2)
                topsim_mid = compute_topsim(world.attrs[100:400], messages[100:400], max_pairs=8000, seed=cfg.seed + 3)
                topsim_rare = compute_topsim(world.attrs[400:1000], messages[400:1000], max_pairs=8000, seed=cfg.seed + 4)
                posdis = compute_posdis(world.attrs, messages, cfg.vocab_size, cfg.max_len)
                res.update({
                    "topsim_all": round(topsim_all, 4),
                    "topsim_top50": round(topsim_top50, 4),
                    "topsim_top100": round(topsim_top100, 4),
                    "topsim_mid_100_400": round(topsim_mid, 4),
                    "topsim_rare_400_1000": round(topsim_rare, 4),
                    "posdis": round(posdis, 4),
                    "top20_attrs": world.attrs[:20].tolist(),
                    "rare10_attrs": world.attrs[-10:].tolist(),
                    "words_all": word_strings if cfg.seed == 42 else None,
                    "attrs_all": world.attrs.tolist() if cfg.seed == 42 else None,
                    "test_ids": world.test_ids.tolist() if cfg.seed == 42 else None,
                })
            else:
                res["topsim_all"] = round(compute_topsim(world.attrs, messages, max_pairs=2500, seed=cfg.seed), 4)

        return res


def run_single(cfg: RunConfig, device: torch.device, log_every: int = 2000) -> Dict:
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

    world = SignalingWorld(cfg.world, zipf_alpha=alpha, seed=cfg.seed)
    sender = Sender(world.input_dim, cfg.vocab_size, cfg.emb_dim, cfg.hidden_dim).to(device)
    receiver = Receiver(world.mode, world.n_concepts, cfg.vocab_size, cfg.emb_dim, cfg.hidden_dim).to(device)
    critic = ValueCritic(world.input_dim, hidden_dim=128).to(device)

    opt_s = torch.optim.Adam(sender.parameters(), lr=cfg.lr_sender)
    opt_r = torch.optim.Adam(receiver.parameters(), lr=cfg.lr_receiver)
    opt_c = torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic)

    x_all_gpu = world.x_all.to(device)
    attrs_all_gpu = world.attrs_t.to(device)
    train_ids_t = torch.from_numpy(world.train_ids).to(device)
    train_probs_t = torch.from_numpy(world.train_probs).float().to(device)

    history = []

    for step in range(1, cfg.steps + 1):
        sender.train()
        receiver.train()
        critic.train()

        # Sample training batch from world distribution
        idx_pos = torch.multinomial(train_probs_t, cfg.batch_size, replacement=True)
        batch_ids = train_ids_t[idx_pos]
        x = x_all_gpu[batch_ids]
        batch_attrs = attrs_all_gpu[batch_ids]

        tokens, log_probs, entropies, alive_mask, content_len = sender(x, cfg.max_len, greedy=False)
        # Detach tokens going into receiver (pure discrete channel, zero gradient leakage)
        all_logits = receiver.forward_all_steps(tokens.detach(), alive_mask.detach())

        if is_impatient:
            # Vectorized cross-entropy across ALL prefix steps 0..L_max-1 (frozen after EOS)
            bsz, lmax, dim = all_logits.shape
            if world.mode == "atomic":
                ce_all = F.cross_entropy(
                    all_logits.reshape(bsz * lmax, dim),
                    batch_ids.unsqueeze(1).expand(bsz, lmax).reshape(bsz * lmax),
                    reduction="none",
                ).view(bsz, lmax)
            else:
                l3 = all_logits.view(bsz * lmax, 3, 10)
                t3 = batch_attrs.unsqueeze(1).expand(bsz, lmax, 3).reshape(bsz * lmax, 3)
                ce_all = (
                    F.cross_entropy(l3[:, 0, :], t3[:, 0], reduction="none")
                    + F.cross_entropy(l3[:, 1, :], t3[:, 1], reduction="none")
                    + F.cross_entropy(l3[:, 2, :], t3[:, 2], reduction="none")
                ).view(bsz, lmax)
            ce_per_ex = ce_all.mean(dim=1)  # [B]
        else:
            # Patient listener: only final post-EOS (or L_max) prediction matters
            ce_per_ex = compute_step_ce(all_logits[:, -1, :], batch_ids, batch_attrs, world.mode)

        # Receiver update (exact supervised gradient)
        loss_r = ce_per_ex.mean()
        opt_r.zero_grad()
        loss_r.backward()
        torch.nn.utils.clip_grad_norm_(receiver.parameters(), 2.0)
        opt_r.step()

        # Communication-first length penalty warmup:
        # 0..15%: lam=0 (establish multi-symbol channel); 15%..40%: linear ramp to lam_max; 40%..100%: lam_max
        frac = step / cfg.steps
        if lam > 0.0:
            if frac < 0.15:
                lam_t = 0.0
            elif frac < 0.40:
                lam_t = lam * (frac - 0.15) / 0.25
            else:
                lam_t = lam
        else:
            lam_t = 0.0

        # Sender REINFORCE reward: -CE - lam_t * content_len (measured cleanly in nats!)
        with torch.no_grad():
            reward = -ce_per_ex - lam_t * content_len.float()

        # Critic baseline V(x)
        v_pred = critic(x)
        loss_c = F.mse_loss(v_pred, reward)
        opt_c.zero_grad()
        loss_c.backward()
        opt_c.step()

        # Raw (un-inflated) advantage in nats prevents step-1 variance-division collapse!
        advantage = (reward - v_pred.detach()).clamp(-5.0, 5.0)

        traj_log_prob = (log_probs * alive_mask).sum(dim=1)
        # Mean entropy per emitted step (prevents entropy-farming bloat!)
        mean_ent = (entropies * alive_mask).sum(dim=1) / alive_mask.sum(dim=1).clamp(min=1.0)
        # Keep exploration alive through warmup & ramp, then sharpen late
        ent_w = cfg.entropy_coef * (0.20 + 0.80 * max(0.0, 1.0 - step / (0.90 * cfg.steps)))

        loss_s = -(advantage * traj_log_prob).mean() - ent_w * mean_ent.mean()
        opt_s.zero_grad()
        loss_s.backward()
        torch.nn.utils.clip_grad_norm_(sender.parameters(), 2.0)
        opt_s.step()

        if step % log_every == 0 or step == cfg.steps:
            ev = evaluate_language(sender, receiver, world, cfg, device, full_metrics=(step == cfg.steps))
            snap = {
                "step": step,
                "w_acc": ev["weighted_acc"],
                "u_acc": ev["unweighted_acc"],
                "w_len": ev["weighted_raw_len"],
                "w_eff": ev["weighted_eff_len"],
                "rho_raw": ev["rho_zla_raw"],
                "rho_eff": ev["rho_zla_eff"],
            }
            if world.mode == "compositional":
                snap["zs_exact"] = ev["zeroshot_exact_acc"]
                snap["zs_attr"] = ev["zeroshot_attr_acc"]
                snap["topsim"] = ev["topsim_all"]
            history.append(snap)
            extra = (
                f" zs={ev['zeroshot_exact_acc']:.3f}(attr={ev['zeroshot_attr_acc']:.3f}) topsim={ev['topsim_all']:.3f}"
                if world.mode == "compositional"
                else ""
            )
            print(
                f"  [{cfg.world[:4]}|{cfg.condition:15s}|s{cfg.seed}] step={step:5d} "
                f"wAcc={ev['weighted_acc']:.3f} uAcc={ev['unweighted_acc']:.3f} "
                f"wLen={ev['weighted_raw_len']:.2f}(eff={ev['weighted_eff_len']:.2f}) "
                f"rhoRaw={ev['rho_zla_raw']:+.3f} rhoEff={ev['rho_zla_eff']:+.3f}{extra}",
                flush=True,
            )

    elapsed = round(time.time() - t0, 1)
    ev["elapsed_sec"] = elapsed
    ev["config"] = asdict(cfg)
    ev["history"] = history
    return ev


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lam", type=float, default=0.08)
    parser.add_argument("--out", type=str, default="/content/babel_phase1_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    runs: List[RunConfig] = []
    if args.mode == "pilot":
        # Fast pilot: compare Vanilla vs LazImpa on Atomic + Compositional (1 seed, 8000 steps)
        for w in ("atomic", "compositional"):
            for cond in ("vanilla", "lazimpa"):
                runs.append(RunConfig(world=w, condition=cond, seed=42, steps=args.steps, length_penalty=args.lam))
    else:
        # Full Phase 1 matrix:
        # World A (atomic): all 5 conditions x 3 seeds = 15 runs
        # World B (compositional): all 5 conditions x 3 seeds = 15 runs -> 30 total runs
        for w in ("atomic", "compositional"):
            for cond in ("vanilla", "lazy", "impatient", "lazimpa", "uniform_lazimpa"):
                for seed in (42, 137, 2026):
                    runs.append(RunConfig(world=w, condition=cond, seed=seed, steps=args.steps, length_penalty=args.lam))

    all_results = []
    t_start = time.time()
    for i, cfg in enumerate(runs, 1):
        print(f"\n=== Run {i}/{len(runs)}: world={cfg.world} cond={cfg.condition} seed={cfg.seed} ===", flush=True)
        res = run_single(cfg, device, log_every=max(1000, cfg.steps // 6))
        all_results.append(res)
        # Checkpoint after every run so partial progress is never lost
        with open(args.out, "w") as f:
            json.dump({"results": all_results, "elapsed_total_sec": round(time.time() - t_start, 1)}, f)

        print(f"  Summary [{cfg.world}|{cfg.condition}|s{cfg.seed}] ({res['elapsed_sec']}s): "
              f"Huff={res['huffman_bound']} wLen={res['weighted_raw_len']}(eff={res['weighted_eff_len']}) "
              f"rhoRaw={res['rho_zla_raw']:+.3f} rhoEff={res['rho_zla_eff']:+.3f} "
              f"uniq={res['unique_messages']} pfree={res['prefix_free_frac']:.3f}", flush=True)
        print(f"    bands raw_len={res['band_raw_len']} eff_len={res['band_eff_len']} acc={res['band_acc']}", flush=True)
        print(f"    top12={res['top20_words'][:12]} | rare5={res['rare10_words'][-5:]}", flush=True)
        if cfg.world == "compositional":
            print(f"    comp: zs_exact={res['zeroshot_exact_acc']:.3f} zs_attr={res['zeroshot_attr_acc']:.3f} "
                  f"posdis={res['posdis']:.3f} topsim[all={res['topsim_all']:.3f}, top50={res['topsim_top50']:.3f}, "
                  f"top100={res['topsim_top100']:.3f}, mid={res['topsim_mid_100_400']:.3f}, rare={res['topsim_rare_400_1000']:.3f}]", flush=True)

    print(f"\nALL DONE in {time.time() - t_start:.1f}s! Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
