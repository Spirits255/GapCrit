"""Execution-only GRPO microbatches; retain sample means and update boundaries."""
import os
import time

from .ctrl import grpo_loss
from .efficiency import bounded_batches


def generation_settings():
    size = int(os.environ.get('CT_GRPO_GENERATION_BATCH', '16'))
    tokens = int(os.environ.get('CT_GRPO_GENERATION_TOKENS', '32768'))
    if size < 1 or tokens < 1:
        raise ValueError('positive GRPO generation batch and token budget required')
    return dict(max_batch=size, token_budget=tokens)


def record_phase(runtime, name, started, **details):
    emit = getattr(runtime, '_batch_event', None)
    if emit:
        emit(dict(event=name, duration_seconds=time.monotonic()-started, **details))


def backward_group(runtime, candidates, context_count, *, beta):
    """Backward exactly eight response-mean losses with original normalization."""
    import torch
    if len(candidates) != 8 or context_count < 1:
        raise ValueError('eight candidates and positive context count required')
    started = time.monotonic()
    total = 0.
    for chunk in bounded_batches(candidates, 4, 8192,
            lambda c: len(c['prompt'])+len(c['response'])):
        pairs = [(c['prompt'], c['response']) for c in chunk]
        references = runtime.token_log_probs_batch(pairs, reference=True)
        # Switch reference -> actor before constructing graphs. Checkpoint replay
        # must see the actor adapter; never switch to reference between F/B.
        current = runtime.token_log_probs_batch(pairs, requires_grad=True)
        terms = [grpo_loss(value, torch.tensor(c['old'], device=value.device, dtype=value.dtype),
                          ref, c['advantage'], beta=beta)
                 for c, value, ref in zip(chunk, current, references)]
        loss = torch.stack(terms).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite GRPO loss')
        (loss/(8*context_count)).backward()
        total += float(loss.detach())/8
        del references, current, terms, loss
    record_phase(runtime, 'grpo_group_backward', started, candidates=8, contexts=context_count)
    return total
