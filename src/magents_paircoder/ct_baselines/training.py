"""Response-only SFT, original RCO, standard DPO and on-policy CTRL updates."""
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

from .objectives import dpo_loss, rco_mse_loss
from .records import token_pair
from .store import atomic_json, digest


def validate_training_partition(audit):
    if any(row.get('partition') != 'train' for row in audit):
        raise ValueError('only train partition may receive gradients')


def _checkpoint(path, runtime, optimizer, progress):
    import torch
    import numpy as np
    state = dict(parameters={n:p.detach().cpu().clone() for n,p in runtime.model.named_parameters() if p.requires_grad},
                 optimizer=optimizer.state_dict(), progress=progress, python_rng=random.getstate(),
                 numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)
    fd, temporary = tempfile.mkstemp(prefix='checkpoint-', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'wb') as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _restore(path, runtime, optimizer):
    import torch
    import numpy as np
    state = torch.load(path, map_location='cpu', weights_only=False)
    parameters = dict(runtime.model.named_parameters())
    expected = {n for n,p in parameters.items() if p.requires_grad}
    if expected != set(state['parameters']):
        raise ValueError('checkpoint trainable parameters changed')
    with torch.no_grad():
        for name, value in state['parameters'].items():
            parameters[name].copy_(value.to(parameters[name].device))
    optimizer.load_state_dict(state['optimizer'])
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng'] is not None:
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['progress']


def _pairs(tokenizer, row, method):
    targets = row['feedbacks'] if method == 'rco' else ([row['chosen'], row['rejected']] if method == 'steer-dpo' else [row['target']])
    return [token_pair(tokenizer, row['messages'], target) for target in targets]


def fit_records(runtime, rows, dev_rows, method, output, *, identity, epochs, accumulation, lr, beta,
                seed=0, resume=False, max_updates=None, save_every=10, rollout=None, efficient=None):
    import torch
    from .ctrl import grpo_loss
    from .provenance import efficient_enabled, execution_provenance
    from .efficiency import ReferenceCache, bounded_batches
    efficient = efficient_enabled() if efficient is None else efficient
    if not rows or accumulation < 1 or epochs < 1 or lr <= 0:
        raise ValueError('nonempty training rows and positive optimizer settings required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    runtime.performance_event_path = output/'performance.jsonl'
    config = dict(identity=identity, method=method, epochs=epochs, accumulation=accumulation,
                  lr=lr, beta=beta, seed=seed, max_updates=max_updates)
    reference_cache = ReferenceCache(output/'reference_cache', config) if efficient and method == 'rco' else None
    manifest_path, checkpoint_path = output/'training_manifest.json', output/'checkpoint.pt'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if not resume or previous['identity'] != config:
            raise ValueError('training resume identity changed')
        if previous['status'] == 'completed':
            return previous
    encoded = [] if method == 'ctrl-grpo' else [_pairs(runtime.tokenizer, row, method) for row in rows]
    lengths = [len(p)+len(r) for group in encoded for p,r in group]
    normalization_length = math.ceil(max(lengths or [128])/128)*128
    limit = getattr(getattr(runtime.model, 'config', None), 'max_position_embeddings', 32768)
    if normalization_length > limit:
        raise ValueError('complete training sequence exceeds model context; no truncation permitted')
    optimizer = torch.optim.AdamW(runtime.trainparams(), lr=lr, weight_decay=0.1 if method == 'rco' else 0.0)
    orders = [random.Random(seed+epoch).sample(range(len(rows)), len(rows)) for epoch in range(epochs)]
    batches = [(epoch, order[start:start+accumulation]) for epoch,order in enumerate(orders)
               for start in range(0, len(order), accumulation)]
    if max_updates is not None:
        batches = batches[:max_updates]
    progress = dict(global_step=0, total_loss=0., examples=0)
    if resume and checkpoint_path.exists():
        progress = _restore(checkpoint_path, runtime, optimizer)
    report = dict(status='running', identity=config, global_step=progress['global_step'],
                  expected_steps=len(batches), normalization_length=normalization_length,
                  train_examples=len(rows), dev_examples=len(dev_rows), target_tokens=sum(len(r) for g in encoded for p,r in g),
                  started_at=time.time(), adapter_path=None)
    report['execution'] = execution_provenance()
    report['execution']['efficient'] = efficient
    report['resumed_from_step'] = progress['global_step']
    atomic_json(manifest_path, report)
    if progress['global_step']:
        print(json.dumps(dict(event='training_resume', method=method,
            global_step=progress['global_step'], expected_steps=len(batches))), flush=True)
    started = time.monotonic()
    try:
        for step in range(progress['global_step'], len(batches)):
            update_started = time.monotonic()
            epoch, indices = batches[step]
            optimizer.zero_grad(set_to_none=True)
            if efficient and method == 'ctrl-grpo' and hasattr(rollout, 'prepare_batch'):
                rollout.prepare_batch(indices, step, runtime)
            losses = []
            for index in indices:
                row = rows[index]
                if method == 'ctrl-grpo':
                    if rollout is None:
                        raise ValueError('CTRL requires an on-policy rollout callback')
                    candidates = rollout(index, step, runtime)
                    if len(candidates) != 8:
                        raise ValueError('incomplete GRPO group')
                    if efficient and hasattr(runtime, 'token_log_probs_batch'):
                        from .grpo_batch import backward_group
                        losses.append(backward_group(runtime, candidates, len(indices), beta=beta))
                        continue
                    total = 0.
                    for candidate in candidates:
                        current = runtime.token_log_probs(candidate['prompt'], candidate['response'], requires_grad=True)
                        old = torch.tensor(candidate['old'], device=current.device, dtype=current.dtype)
                        reference = runtime.token_log_probs(candidate['prompt'], candidate['response'], reference=True)
                        loss = grpo_loss(current, old, reference, candidate['advantage'], beta=beta)
                        if not torch.isfinite(loss):
                            raise FloatingPointError('nonfinite GRPO loss')
                        (loss / (8*len(indices))).backward()
                        total += float(loss.detach())/8
                    losses.append(total)
                elif method == 'rco':
                    # Each term has an independent policy derivative. Backward it
                    # immediately rather than retaining four 7B activation graphs.
                    utilities = torch.tensor(row['utilities'], device=runtime.device)
                    log_z = torch.logsumexp(utilities/beta, 0)-math.log(4)
                    total = 0.
                    if efficient:
                        references = reference_cache.sums(runtime, encoded[index])
                        chunks = bounded_batches(list(enumerate(encoded[index])), 4, 8192,
                            lambda item: len(item[1][0])+len(item[1][1]))
                        for chunk in chunks:
                            pairs = [pair for _, pair in chunk]
                            values = runtime.token_log_probs_batch(pairs, requires_grad=True)
                            terms = []
                            for (candidate, _), current in zip(chunk, values):
                                residual = beta*((current.sum()-references[candidate])/(normalization_length-1)+log_z)-utilities[candidate]
                                terms.append(residual.square())
                            loss = torch.stack(terms).sum()
                            if not torch.isfinite(loss):
                                raise FloatingPointError('nonfinite RCO loss')
                            (loss/(4*len(indices))).backward()
                            total += float(loss.detach())/4
                        losses.append(total)
                        continue
                    for candidate, (prompt,response) in enumerate(encoded[index]):
                        reference = runtime.token_log_probs(prompt, response, reference=True)
                        current = runtime.token_log_probs(prompt, response, requires_grad=True)
                        residual = beta*((current.sum()-reference.sum())/(normalization_length-1)+log_z)-utilities[candidate]
                        loss = residual.square()
                        if not torch.isfinite(loss):
                            raise FloatingPointError('nonfinite RCO loss')
                        (loss/(4*len(indices))).backward()
                        total += float(loss.detach())/4
                    losses.append(total)
                elif method == 'steer-dpo':
                    values, references = [], []
                    for prompt,response in encoded[index]:
                        references.append(runtime.token_log_probs(prompt,response,reference=True).sum())
                        values.append(runtime.token_log_probs(prompt,response,requires_grad=True).sum())
                    loss = dpo_loss(values[0], values[1], references[0], references[1], beta=beta)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite DPO loss')
                    (loss/len(indices)).backward()
                    losses.append(float(loss.detach()))
                else:
                    prompt, response = encoded[index][0]
                    loss = -runtime.token_log_probs(prompt, response, requires_grad=True).mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite SFT loss')
                    (loss/len(indices)).backward()
                    losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(runtime.trainparams(), 1.)
            for group in optimizer.param_groups:
                group['lr'] = lr*(1-step/max(1, len(batches)))
            optimizer.step()
            if method == 'ctrl-grpo':
                from .grpo_batch import record_phase
                record_phase(runtime, 'grpo_update', update_started, step=step+1, contexts=len(indices))
            progress = dict(global_step=step+1, total_loss=progress['total_loss']+sum(losses), examples=progress['examples']+len(losses))
            if (step+1) % save_every == 0 or step+1 == len(batches):
                _checkpoint(checkpoint_path, runtime, optimizer, progress)
                report.update(global_step=step+1, epoch=epoch+1, train_loss=progress['total_loss']/progress['examples'], elapsed_seconds=time.monotonic()-started)
                atomic_json(manifest_path, report)
                print(json.dumps(dict(event='training_update', method=method, **progress)), flush=True)
        dev_loss = None
        if method in ('cft', 'steer-sft', 'ctrl-sft') and dev_rows:
            losses = []
            for row in dev_rows:
                prompt,response = token_pair(runtime.tokenizer, row['messages'], row['target'])
                losses.append(float(-runtime.token_log_probs(prompt,response).mean()))
            dev_loss = sum(losses)/len(losses)
        adapter_path = runtime.save_adapter(output/'adapter')
        report.update(status='completed', global_step=progress['global_step'], adapter_path=str(Path(adapter_path).resolve()),
             duration_seconds=time.monotonic()-started, dev_loss=dev_loss, completed_at=time.time())
        if str(runtime.device).startswith('cuda'):
            report['peak_allocated_gpu_bytes'] = torch.cuda.max_memory_allocated()
        atomic_json(manifest_path, report)
        return report
    except BaseException as exc:
        report.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error_type=type(exc).__name__)
        atomic_json(manifest_path, report)
        raise
