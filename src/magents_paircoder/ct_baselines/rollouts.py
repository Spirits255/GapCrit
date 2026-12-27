"""On-policy common-EDP CTRL rollouts, including invalid-feedback zero reward."""
from dataclasses import asdict
import json

from .cft import messages_for
from .ctrl import checked_execution, group_advantages, training_reward
from .records import parse_edp
from .store import DurableStore, digest


def policy_fingerprint(runtime):
    import hashlib
    import torch
    sha = hashlib.sha256()
    for name, parameter in runtime.model.named_parameters():
        if parameter.requires_grad:
            sha.update(name.encode())
            sha.update(parameter.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()


def make_ctrl_rollout(contexts, directory, identity, verify, efficient=None):
    from pathlib import Path
    from .provenance import efficient_enabled
    import time
    from .efficiency import save_generation_jobs, bounded_batches
    from .grpo_batch import generation_settings, record_phase
    efficient = efficient_enabled() if efficient is None else efficient
    directory = Path(directory)
    fingerprints = {}
    def open_state(index, step, runtime):
        context = contexts[index]
        if step not in fingerprints:
            fingerprints.clear()
            fingerprints[step] = policy_fingerprint(runtime)
        actor = fingerprints[step]
        binding = dict(run=identity, context=context.identity, update=step, actor=actor)
        state = DurableStore(directory/('%d-%s.json' % (step, digest(context.task_id))), digest(binding))
        return context, binding, actor, state

    def prepare_batch(indices, step, runtime):
        from magents_paircoder.native_edp_k4 import coder_messages_edp
        started = time.monotonic()
        slots = [open_state(index, step, runtime) for index in indices]
        slots = [slot for slot in slots if slot[3].data.get('status') != 'complete']
        feedback_jobs = []
        for context, binding, actor, state in slots:
            messages = messages_for(context, 'ctrl-grpo')
            for i in range(8):
                seed = 100000+step*8+i
                request = dict(binding=binding, messages=messages, seed=seed, budget=512, temperature=1., top_p=1.)
                feedback_jobs.append((state, 'feedback/%d'%i, request, messages, dict(seed=seed, temperature=1., top_p=1.)))
        settings = generation_settings()
        save_generation_jobs(runtime, feedback_jobs, 'reviewer', 512, **settings)
        repair_jobs = []
        for context, binding, actor, state in slots:
            for i in range(8):
                generation = state.data['requests']['feedback/%d'%i]['response']
                try:
                    if generation['truncated']:
                        raise ValueError('truncated')
                    feedback = parse_edp(generation['text'])
                except ValueError:
                    continue
                seed = 100000+step*8+i
                repair_messages = coder_messages_edp(context.task, context.initial_code, *(feedback[k] for k in feedback))
                request = dict(binding=binding, messages=repair_messages, seed=seed)
                repair_jobs.append((state, 'repair/%d'%i, request, repair_messages, dict(seed=seed, temperature=.8, top_p=.95)))
        save_generation_jobs(runtime, repair_jobs, 'driver', 512, **settings)
        scoring_started = time.monotonic()
        missing = []
        for context, binding, actor, state in slots:
            for i in range(8):
                generation = state.data['requests']['feedback/%d'%i]['response']
                request = dict(actor=actor, prompt=generation['prompt_ids'], response=generation['response_ids'])
                key = 'old/%d'%i
                if key in state.data['requests']:
                    state.get_or_create(key, request, lambda: None)
                else:
                    missing.append((state, key, request))
        for chunk in bounded_batches(missing, 4, 8192,
                lambda job: len(job[2]['prompt'])+len(job[2]['response'])):
            pairs = [(request['prompt'], request['response']) for _, _, request in chunk]
            values = (runtime.token_log_probs_batch(pairs) if hasattr(runtime, 'token_log_probs_batch')
                      else [runtime.token_log_probs(p, r) for p, r in pairs])
            for (state, key, request), value in zip(chunk, values):
                result = value.detach().cpu().tolist()
                state.get_or_create(key, request, lambda result=result: result)
        record_phase(runtime, 'grpo_old_scoring', scoring_started, requests=len(missing), step=step)
        record_phase(runtime, 'grpo_prepare', started, contexts=len(slots), step=step)

    def rollout(index, step, runtime):
        from magents_paircoder.native_edp_k4 import coder_messages_edp
        from magents_paircoder.backend import extract_candidate
        context, binding, actor, state = open_state(index, step, runtime)
        if state.data.get('status') == 'complete':
            return state.data['rollouts']
        if efficient:
            prepare_batch([index], step, runtime)
            context, binding, actor, state = open_state(index, step, runtime)
        messages = messages_for(context, 'ctrl-grpo')
        outputs, rewards = [], []
        for i in range(8):
            seed = 100000+step*8+i
            request = dict(binding=binding, messages=messages, seed=seed, budget=512, temperature=1., top_p=1.)
            generation = state.get_or_create('feedback/%d'%i, request, lambda seed=seed:
                runtime.generate_record(messages, 'reviewer', 512, dict(seed=seed, temperature=1., top_p=1.)))
            old = state.get_or_create('old/%d'%i, dict(actor=actor, prompt=generation['prompt_ids'], response=generation['response_ids']),
                lambda generation=generation: runtime.token_log_probs(generation['prompt_ids'],generation['response_ids']).cpu().tolist())
            try:
                if generation['truncated']:
                    raise ValueError('invalid feedback: truncated')
                feedback = parse_edp(generation['text'])
            except ValueError:
                reward = 0.
            else:
                repair_messages = coder_messages_edp(context.task, context.initial_code, *(feedback[k] for k in feedback))
                repaired = state.get_or_create('repair/%d'%i, dict(binding=binding, messages=repair_messages, seed=seed),
                     lambda: runtime.generate_record(repair_messages, 'driver', 512, dict(seed=seed, temperature=0.8, top_p=0.95)))
                code = extract_candidate(repaired['text'], context.task.entry_point) or '# Empty generated program\n'
                scores = {}
                for suite in ('base','plus'):
                    scores[suite] = state.get_or_create('execution/'+digest((code,suite)),
                        dict(context=context.identity, code=code,suite=suite),
                        lambda suite=suite: checked_execution(verify(context.task,code,suite)))
                reward = training_reward(scores['base'], scores['plus'])
            outputs.append(dict(prompt=generation['prompt_ids'],response=generation['response_ids'],old=old,reward=reward))
            rewards.append(reward)
        advantages = group_advantages(rewards)
        for item,advantage in zip(outputs,advantages):
            item['advantage'] = advantage
        state.data.update(status='complete',rollouts=outputs)
        state.save()
        return outputs
    rollout.prepare_batch = prepare_batch
    return rollout
