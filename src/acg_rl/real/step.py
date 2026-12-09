"""Policy-gradient step for the real-data runs (token-sum loss, as acg_rl.v2.policy.train_step).

Differs from the v2 function only in what it reports: the mean log-probability of the trained tokens (an
on-policy estimate of minus the per-token entropy at the sampling temperature) split by the sign of the advantage.
"""
from __future__ import annotations

import torch

from acg_rl.v2.policy import sequence_logprobs


def train_step(policy, optimizer, items, *, device="cuda", max_grad_norm=1.0, chunk=1024, norm="token"):
    """items: list of (prompt_ids, completion_ids, advantage).

    norm="token": loss = -sum_i A_i sum_t log pi / total tokens (every token weighs the same);
    norm="sample": loss = -mean_i A_i mean_t log pi (GRPO's original per-sample length normalisation: every
    rollout weighs the same, so a group's pushed-up and pushed-down mass balance exactly).
    """
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    total = sum(len(c) for _, c, _ in items)
    if total == 0:
        return dict(loss=0.0, grad_norm=0.0, trained_tokens=0, trained_samples=0, logp_tok=0.0)
    loss_value = 0.0
    lp = {True: 0.0, False: 0.0}
    nt = {True: 0, False: 0}
    for prompt_ids, completion_ids, advantage in sorted(items, key=lambda x: len(x[0]) + len(x[1])):
        ids = torch.tensor([list(prompt_ids) + list(completion_ids)], device=device)
        logp = sequence_logprobs(policy, ids, len(prompt_ids), chunk=chunk)
        if norm == "sample":
            loss = -(logp.sum() * float(advantage)) / (max(1, len(completion_ids)) * len(items))
        else:
            loss = -(logp.sum() * float(advantage)) / total
        loss.backward()
        loss_value += float(loss.detach())
        lp[advantage > 0] += float(logp.sum().detach())
        nt[advantage > 0] += len(completion_ids)
    grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    # The rollout engine shares this GPU from another process: hand the allocator's cached blocks back, otherwise
    # the engine's own allocations can fail during the next generation or evaluation (seen once after 30M tokens).
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(
        loss=loss_value,
        grad_norm=float(grad_norm),
        trained_tokens=total,
        trained_samples=len(items),
        logp_tok=(lp[True] + lp[False]) / total,
        logp_tok_pos=lp[True] / max(1, nt[True]),
        logp_tok_neg=lp[False] / max(1, nt[False]),
    )
