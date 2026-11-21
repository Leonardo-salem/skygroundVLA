"""Policy-gradient pieces for D6's RL step (#129): GRPO advantages over a group of flights of one episode and the
PPO-clipped surrogate, with DAPO's higher upper clip and no KL term, as SimpleVLA-RL."""

import torch


def group_advantages(rewards: list[float]) -> list[float]:
    """GRPO: each flight's reward minus its group's mean, over the group's standard deviation; all zero when the
    flights agree (the group carries no signal)."""
    n = len(rewards)
    mean = sum(rewards) / n
    std = (sum((r - mean) ** 2 for r in rewards) / n) ** 0.5
    if std == 0:
        return [0.0] * n
    return [(r - mean) / std for r in rewards]


def clipped_loss(
    logp: torch.Tensor, old: torch.Tensor, adv: torch.Tensor, mask: torch.Tensor, low: float, high: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum over the answer tokens of the negated PPO-clipped surrogate (the caller divides by its token count), and
    the share of tokens whose ratio was clipped. logp, old, mask: (batch, k) per answer token; adv: (batch,) per
    sample, every token of a sample carrying its flight's advantage."""
    ratio = torch.exp(logp - old)
    a = adv[:, None]
    surrogate = torch.minimum(ratio * a, torch.clamp(ratio, 1 - low, 1 + high) * a)
    clipped = ((ratio < 1 - low) & (a < 0)) | ((ratio > 1 + high) & (a > 0))
    return -(surrogate * mask).sum(), (clipped & mask).sum() / mask.sum()
