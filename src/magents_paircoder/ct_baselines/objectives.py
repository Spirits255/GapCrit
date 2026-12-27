"""Critic objectives; imports PyTorch only when an objective is called."""
import math


def rco_mse_loss(policy_tokens, reference_tokens, utilities, *, beta, normalization_lengths):
    import torch
    if beta <= 0 or len(policy_tokens) != len(reference_tokens) or len(policy_tokens) != len(utilities) or len(policy_tokens) != len(normalization_lengths):
        raise ValueError('all candidates and scores must belong to the same group')
    if not len(utilities) or any(length <= 0 for length in normalization_lengths):
        raise ValueError('invalid group or normalization length')
    policy = torch.stack([v.sum() / n for v, n in zip(policy_tokens, normalization_lengths)])
    reference = torch.stack([v.detach().sum() / n for v, n in zip(reference_tokens, normalization_lengths)])
    utilities = torch.as_tensor(utilities, dtype=policy.dtype, device=policy.device)
    if not torch.isfinite(utilities).all() or (utilities < 0).any() or (utilities > 1).any():
        raise ValueError('utility must lie in [0,1]')
    log_z = torch.logsumexp(utilities / beta, dim=0) - math.log(len(utilities))
    return (beta * (policy - reference + log_z) - utilities).square().mean()


def dpo_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected, *, beta):
    import torch.nn.functional as F
    if beta <= 0:
        raise ValueError('beta must be positive')
    delta = (policy_chosen - policy_rejected) - (reference_chosen.detach() - reference_rejected.detach())
    return -F.logsigmoid(beta * delta).mean()
