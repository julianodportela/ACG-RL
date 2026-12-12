"""HF + PEFT policy for v2: memory-safe token log-probs and the on-policy GRPO-style loss.

Rollouts come from vLLM (single update per batch, so the importance ratio is one and the
surrogate gradient equals the REINFORCE-with-group-baseline gradient). The full-vocabulary
logits are never materialized for a whole sequence: the LM head runs in checkpointed chunks.
"""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_policy(model, revision, *, lora_r, lora_alpha, device="cuda", attn="sdpa"):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        model, revision=revision, dtype=torch.bfloat16, attn_implementation=attn
    )
    base.config.use_cache = False
    base.to(device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=TARGET_MODULES,
        task_type="CAUSAL_LM",
    )
    policy = get_peft_model(base, config)
    policy.train()
    return policy


def _chunk_logp(hidden, targets, weight):
    logits = F.linear(hidden, weight).float()
    return torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def sequence_logprobs(policy, input_ids, start, chunk=1024):
    """Log-probs of input_ids[start:] given the prefix, for one unpadded sequence [1, T]."""
    model = policy.get_base_model()
    hidden = model.model(input_ids=input_ids).last_hidden_state  # [1, T, H]
    hidden = hidden[:, start - 1 : -1]
    targets = input_ids[:, start:]
    weight = model.lm_head.weight
    parts = []
    for left in range(0, hidden.shape[1], chunk):
        parts.append(
            checkpoint(
                _chunk_logp,
                hidden[:, left : left + chunk],
                targets[:, left : left + chunk],
                weight,
                use_reentrant=False,
            )
        )
    return torch.cat(parts, dim=1)  # [1, C]


def group_advantages(rewards, scale="none"):
    mean = sum(rewards) / len(rewards)
    if scale == "std":
        var = sum((r - mean) ** 2 for r in rewards) / max(1, len(rewards) - 1)
        return [(r - mean) / (var**0.5 + 1e-4) for r in rewards]
    return [r - mean for r in rewards]


def train_step(policy, optimizer, items, *, device="cuda", max_grad_norm=1.0, chunk=1024):
    """items: list of (prompt_ids, completion_ids, advantage). Token-mean loss over items."""
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    total = sum(len(c) for _, c, _ in items)
    if total == 0:
        return dict(loss=0.0, grad_norm=0.0, trained_tokens=0, trained_samples=0)
    loss_value = 0.0
    for prompt_ids, completion_ids, advantage in sorted(items, key=lambda x: len(x[0]) + len(x[1])):
        ids = torch.tensor([list(prompt_ids) + list(completion_ids)], device=device)
        logp = sequence_logprobs(policy, ids, len(prompt_ids), chunk=chunk)
        loss = -(logp.sum() * float(advantage)) / total
        loss.backward()
        loss_value += float(loss.detach())
    grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return dict(
        loss=loss_value,
        grad_norm=float(grad_norm),
        trained_tokens=total,
        trained_samples=len(items),
    )
