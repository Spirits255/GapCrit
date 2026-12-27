"""Bounded microbatches and durable, frozen-reference score caching."""
from pathlib import Path

from .store import DurableStore, digest


def bounded_batches(items, max_items, token_budget, length):
    batch, maximum = [], 0
    for item in items:
        size = length(item)
        if batch and (len(batch) >= max_items or max(maximum, size)*(len(batch)+1) > token_budget):
            yield batch
            batch, maximum = [], 0
        batch.append(item)
        maximum = max(maximum, size)
    if batch:
        yield batch


class ReferenceCache:
    def __init__(self, directory, identity):
        self.directory = Path(directory)
        self.identity = identity

    def sums(self, runtime, pairs):
        states, missing = {}, {}
        for prompt, response in pairs:
            request = dict(prompt=prompt, response=response)
            key = digest(request)
            if key not in states:
                state = DurableStore(self.directory/(key+'.json'), digest(self.identity))
                states[key] = state
                if 'score' not in state.data['requests']:
                    missing[key] = request
        if missing:
            for chunk in bounded_batches(list(missing.items()), 4, 8192,
                    lambda item: len(item[1]['prompt'])+len(item[1]['response'])):
                pending = [(r['prompt'], r['response']) for _, r in chunk]
                if hasattr(runtime, 'token_log_probs_batch'):
                    values = runtime.token_log_probs_batch(pending, reference=True)
                else:
                    values = [runtime.token_log_probs(p, r, reference=True) for p, r in pending]
                for (key, request), value in zip(chunk, values):
                    score = float(value.detach().sum().cpu())
                    states[key].get_or_create('score', request, lambda score=score: score)
        return [states[digest(dict(prompt=p, response=r))].get_or_create(
            'score', dict(prompt=p, response=r), lambda: (_ for _ in ()).throw(RuntimeError('missing cached reference')))
            for p, r in pairs]


def save_generation_batches(runtime, state, jobs, role, budget, max_batch=8):
    """Replay identical keys; only generate missing requests, with original seeds."""
    save_generation_jobs(runtime, [(state, *job) for job in jobs], role, budget,
                         max_batch=max_batch, token_budget=16384, sort_by_length=False)


def save_generation_jobs(runtime, jobs, role, budget, *, max_batch, token_budget,
                         sort_by_length=True):
    """Batch independent requests from multiple stores, preserving durable keys."""
    missing = []
    for state, key, request, messages, sampling in jobs:
        if key in state.data['requests']:
            state.get_or_create(key, request, lambda: None)
        else:
            missing.append((state, key, request, messages, sampling,
                            len(runtime.encode(messages))+budget))
    if sort_by_length:
        missing.sort(key=lambda job: job[5])
    for chunk in bounded_batches(missing, max_batch, token_budget, lambda job: job[5]):
        records = runtime.generate_records_batch([job[3] for job in chunk], role, budget, [job[4] for job in chunk])
        if len(records) != len(chunk):
            raise ValueError('incomplete generation batch')
        for (state, key, request, _, _, _), record in zip(chunk, records):
            state.get_or_create(key, request, lambda record=record: record)
