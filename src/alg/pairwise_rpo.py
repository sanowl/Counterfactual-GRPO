from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Literal, Dict
from collections import deque
import math

import torch
import torch.nn.functional as F


@dataclass
class ReplayItem:
    reward: float
    logprob_old: float
    # Token storage (optional but recommended for real replay)
    input_ids: Optional[torch.Tensor] = None           # [T]
    attention_mask: Optional[torch.Tensor] = None      # [T]
    prompt_ids: Optional[torch.Tensor] = None          # [Tp]
    response_ids: Optional[torch.Tensor] = None        # [Tr]
    group_id: Optional[int] = None

    @property
    def can_rescore(self) -> bool:
        return (self.input_ids is not None and self.attention_mask is not None) or (
            self.prompt_ids is not None and self.response_ids is not None
        )


@dataclass
class ReplayBuffer:
    capacity: int
    items: deque = field(default_factory=lambda: deque(maxlen=1000))

    def __post_init__(self):
        # Ensure deque has correct maxlen tied to capacity
        self.items = deque(maxlen=int(self.capacity))

    def _move_tokens_to_cpu(self, item: ReplayItem) -> ReplayItem:
        # Move any token tensors to CPU to save VRAM
        if item.input_ids is not None:
            item.input_ids = item.input_ids.to("cpu")
        if item.attention_mask is not None:
            item.attention_mask = item.attention_mask.to("cpu")
        if item.prompt_ids is not None:
            item.prompt_ids = item.prompt_ids.to("cpu")
        if item.response_ids is not None:
            item.response_ids = item.response_ids.to("cpu")
        return item

    def add(self, item: ReplayItem) -> None:
        self.items.append(self._move_tokens_to_cpu(item))

    def sample(self, n: int) -> List[ReplayItem]:
        if len(self.items) == 0:
            return []
        n = min(int(n), len(self.items))
        if n <= 0:
            return []
        idx = torch.randint(0, len(self.items), (n,)).tolist()
        # Access by index from deque by conversion to list for small n; for very large buffers consider reservoir sampling
        data = list(self.items)
        return [data[i] for i in idx]


def pairwise_margin_loss(
    logprobs: torch.Tensor,        # shape [B, K]
    rewards: torch.Tensor,         # shape [B, K]
    margin: float = 0.1,
    importance_w: Optional[torch.Tensor] = None,  # shape [B, K], clipped weights per sample (detached)
    max_pairs: Optional[int] = None,
    # Pair construction/scaling
    pair_mode: Literal["all", "topk_vs_rest"] = "all",
    topk: int = 0,
    # Pair weighting: combine sides
    pair_weight_mode: Literal["min", "mean", "pos_only", "none"] = "min",
    # Decouple sharpness (temperature) and logit margin for the logistic
    logit_temp: float = 1.0,
    logit_margin: float = 0.0,
    # Loss form
    loss_mode: Literal["logistic", "hinge"] = "logistic",
) -> Tuple[torch.Tensor, int, Dict[str, float]]:
    B, K = logprobs.shape
    device = logprobs.device
    rewards = rewards.to(dtype=logprobs.dtype, device=device)
    imp = importance_w if importance_w is not None else torch.ones_like(logprobs)
    imp = imp.to(dtype=logprobs.dtype, device=device)
    if pair_mode == "all":
        r_i = rewards.unsqueeze(-1)              # [B, K, 1]
        r_j = rewards.unsqueeze(-2)              # [B, 1, K]
        mask = (r_i >= r_j + margin)            # [B, K, K]
        eye = torch.eye(K, dtype=torch.bool, device=device).unsqueeze(0)
        mask = mask & (~eye)
        idx = mask.nonzero(as_tuple=False)
    elif pair_mode == "topk_vs_rest":
        k = max(1, min(K - 1, int(topk))) if K > 1 else 1
        topk_vals, topk_idx = rewards.topk(k, dim=1)  # [B, k]
        top_mask = torch.zeros((B, K), dtype=torch.bool, device=device)
        top_mask.scatter_(1, topk_idx, True)
        i_mask = top_mask.unsqueeze(2).expand(B, K, K)
        j_mask = (~top_mask).unsqueeze(1).expand(B, K, K)
        r_i = rewards.unsqueeze(-1)
        r_j = rewards.unsqueeze(-2)
        mask = (r_i >= r_j + margin) & i_mask & j_mask
        idx = mask.nonzero(as_tuple=False)
    else:
        raise ValueError(f"Unknown pair_mode: {pair_mode}")
    num_pairs = int(idx.shape[0])
    if num_pairs == 0:
        return logprobs.new_zeros(()), 0, {"logits_mean": 0.0, "imp_mean": float(imp.mean().item())}

    if max_pairs is not None and num_pairs > max_pairs:
        perm = torch.randperm(num_pairs, device=device)[:max_pairs]
        idx = idx[perm]
        num_pairs = int(idx.shape[0])

    b_idx = idx[:, 0]
    i_idx = idx[:, 1]
    j_idx = idx[:, 2]

    lp_i = logprobs[b_idx, i_idx]
    lp_j = logprobs[b_idx, j_idx]
    w_i = imp[b_idx, i_idx]
    w_j = imp[b_idx, j_idx]

    if pair_weight_mode == "min":
        w_pair = torch.minimum(w_i, w_j)
    elif pair_weight_mode == "mean":
        w_pair = 0.5 * (w_i + w_j)
    elif pair_weight_mode == "pos_only":
        w_pair = w_i
    elif pair_weight_mode == "none":
        w_pair = torch.ones_like(w_i)
    else:
        raise ValueError(f"Unknown pair_weight_mode: {pair_weight_mode}")

    t = torch.as_tensor(logit_temp, device=device, dtype=logprobs.dtype).clamp_min(1e-6)
    m = torch.as_tensor(logit_margin, device=device, dtype=logprobs.dtype)
    if t.ndim > 0:
        t_eff = t[b_idx]
    else:
        t_eff = t
    if m.ndim > 0:
        m_eff = m[b_idx]
    else:
        m_eff = m

    logits = (lp_i - lp_j - m_eff) / t_eff
    if loss_mode == "logistic":
        loss = F.softplus(-logits)
    elif loss_mode == "hinge":
        loss = F.relu(1.0 - logits)
    else:
        raise ValueError(f"Unknown loss_mode: {loss_mode}")
    loss = (loss * w_pair).mean()
    with torch.no_grad():
        debug = {
            "logits_mean": float(logits.mean().item()),
            "imp_mean": float(w_pair.mean().item()),
        }
    return loss, num_pairs, debug


def clipped_importance_weights(
    logprob_curr: torch.Tensor,  # [B, K]
    logprob_old: torch.Tensor,   # [B, K]
    eps: float = 0.2,
) -> torch.Tensor:
    eps = float(max(1e-6, min(0.99, eps)))
    delta = (logprob_curr - logprob_old).detach()  # stop gradients through current logprob
    low_log = math.log(1.0 - eps)
    high_log = math.log(1.0 + eps)
    delta = torch.clamp(delta, min=low_log, max=high_log)
    w = torch.exp(delta)
    return w  # already detached


def adaptive_kl_loss(
    kl_per_prompt: torch.Tensor,  # [B]
    beta_per_prompt: torch.Tensor,  # [B]
) -> torch.Tensor:
    return (beta_per_prompt * kl_per_prompt).mean()


def per_prompt_kl_from_logits(
    logits_curr: torch.Tensor,   # [B, T, V]
    logits_ref: torch.Tensor,    # [B, T, V]
    attention_mask: Optional[torch.Tensor] = None,  # [B, T]
    reduce: Literal["mean", "sum"] = "mean",
) -> torch.Tensor:
    logp_curr = logits_curr.log_softmax(dim=-1)
    logp_ref = logits_ref.log_softmax(dim=-1)
    p_ref = logp_ref.exp()
    kl_tok = (p_ref * (logp_ref - logp_curr)).sum(dim=-1)  # [B, T]
    if attention_mask is not None:
        mask = attention_mask.to(kl_tok.dtype)
        kl_sum = (kl_tok * mask).sum(dim=1)
        tok_count = mask.sum(dim=1).clamp_min(1.0)
    else:
        kl_sum = kl_tok.sum(dim=1)
        tok_count = torch.full_like(kl_sum, fill_value=kl_tok.shape[1], dtype=kl_sum.dtype)
    if reduce == "mean":
        return kl_sum / tok_count
    else:
        return kl_sum


def update_beta_controller(
    beta: torch.Tensor,               # [B] current β(x)
    kl_measured: torch.Tensor,        # [B] current KL per prompt
    target_kl: float = 0.1,
    increase_factor: float = 1.5,
    decrease_factor: float = 1.5,
    min_beta: float = 1e-4,
    max_beta: float = 10.0,
) -> torch.Tensor:
    beta = beta.clone()
    kl_measured = torch.nan_to_num(kl_measured, nan=0.0, posinf=max_beta, neginf=0.0)
    target = torch.tensor(target_kl, device=beta.device, dtype=beta.dtype)
    hi = kl_measured > target
    lo = ~hi
    beta[hi] = (beta[hi] * increase_factor).clamp(min_beta, max_beta)
    beta[lo] = (beta[lo] / decrease_factor).clamp(min_beta, max_beta)
    return beta


def margin_rpo_objective(
    logprobs: torch.Tensor,      # [B, K] current θ
    rewards: torch.Tensor,       # [B, K]
    logprobs_old: Optional[torch.Tensor] = None,   # [B, K] for replay; if None, weights=1
    margin: float = 0.1,
    eps_clip: float = 0.2,
    max_pairs: Optional[int] = None,
    kl_per_prompt: Optional[torch.Tensor] = None,  # [B]
    beta_per_prompt: Optional[torch.Tensor] = None, # [B]
    lambda_kl: float = 1.0,
    # Pairing/weighting controls
    pair_mode: Literal["all", "topk_vs_rest"] = "all",
    topk: int = 0,
    pair_weight_mode: Literal["min", "mean", "pos_only", "none"] = "min",
    logit_temp: float = 1.0,
    logit_margin: float = 0.0,
    loss_mode: Literal["logistic", "hinge"] = "logistic",
) -> Tuple[torch.Tensor, dict]:
    importance_w = None
    if logprobs_old is not None:
        importance_w = clipped_importance_weights(logprobs, logprobs_old, eps=eps_clip)

    l_pair, num_pairs, debug = pairwise_margin_loss(
        logprobs=logprobs,
        rewards=rewards,
        margin=margin,
        importance_w=importance_w,
        max_pairs=max_pairs,
        pair_mode=pair_mode,
        topk=topk,
        pair_weight_mode=pair_weight_mode,
        logit_temp=logit_temp,
        logit_margin=logit_margin,
        loss_mode=loss_mode,
    )

    if kl_per_prompt is not None and beta_per_prompt is not None and lambda_kl != 0.0:
        l_kl = adaptive_kl_loss(kl_per_prompt, beta_per_prompt)
    else:
        l_kl = torch.zeros_like(l_pair)

    loss = l_pair + lambda_kl * l_kl
    B, K = logprobs.shape
    denom_pairs = max(1, B * K * max(0, K - 1))
    stats = {
        "loss": float(loss.detach().cpu().item()),
        "l_pair": float(l_pair.detach().cpu().item()),
        "l_kl": float(l_kl.detach().cpu().item()),
        "num_pairs": int(num_pairs),
        "pair_util": float(num_pairs) / float(denom_pairs),
        "logits_mean": debug.get("logits_mean", 0.0),
        "imp_mean": debug.get("imp_mean", 0.0),
    }
    return loss, stats
