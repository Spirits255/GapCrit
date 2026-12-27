"""Batch model operations with response masks and independent request RNGs."""
import inspect
import json
import time


def logits_options(model, count):
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    parameters = inspect.signature(base.forward).parameters
    key = 'logits_to_keep' if 'logits_to_keep' in parameters else 'num_logits_to_keep'
    return {key: count} if key in parameters else {}


def unpadded_repetition_penalty(input_ids, scores, left_padding, penalty):
    """Apply the checkpoint's penalty to real prompt/generated tokens only."""
    import torch
    for i, padding in enumerate(left_padding):
        tokens = input_ids[i:i+1, padding:]
        values = scores[i:i+1].gather(1, tokens)
        values = torch.where(values < 0, values*penalty, values/penalty)
        scores[i:i+1].scatter_(1, tokens, values)
    return scores


class BatchedRuntime:
    def _batch_event(self, event):
        path = getattr(self, 'performance_event_path', None)
        if path:
            with open(path, 'a') as handle:
                handle.write(json.dumps(event) + '\n')

    def token_log_probs_batch(self, pairs, reference=False, requires_grad=False):
        import torch
        if reference and requires_grad:
            raise ValueError('reference cannot require gradients')
        if requires_grad and not self.training:
            raise ValueError('runtime not initialized for training')
        if not pairs or any(not p or not r for p, r in pairs):
            raise ValueError('nonempty prompts and responses required')
        for prompt, response in pairs:
            self._check_length(len(prompt)+len(response))
        width = max(len(p)+len(r)-1 for p, r in pairs)
        inputs = torch.full((len(pairs), width), self.tokenizer.pad_token_id, dtype=torch.long, device=self.device)
        mask = torch.zeros_like(inputs)
        for i, (prompt, response) in enumerate(pairs):
            tokens = prompt+response[:-1]
            inputs[i, -len(tokens):] = torch.tensor(tokens, device=self.device)
            mask[i, -len(tokens):] = 1
        positions = (mask.cumsum(-1)-1).clamp_min(0)
        count = max(len(r) for _, r in pairs)
        with self._policy('reference' if reference else 'reviewer', requires_grad), torch.set_grad_enabled(requires_grad):
            logits = self.model(input_ids=inputs, attention_mask=mask, position_ids=positions,
                use_cache=False, **logits_options(self.model, count)).logits
            values = []
            for i, (_, response) in enumerate(pairs):
                row = logits[i, -len(response):]
                targets = torch.tensor(response, device=self.device)
                chunks = []
                for start in range(0, len(response), 64):
                    chunk = row[start:start+64].float()
                    chunks.append(chunk.gather(1, targets[start:start+64, None]).squeeze(1)-torch.logsumexp(chunk, -1))
                values.append(torch.cat(chunks))
            return values

    def generate_records_batch(self, messages_list, role, max_new_tokens, samplings=None):
        import torch
        from transformers import LogitsProcessorList, TopPLogitsWarper
        if not messages_list or max_new_tokens < 1:
            raise ValueError('nonempty generation batch and positive budget required')
        samplings = samplings or [None]*len(messages_list)
        if len(samplings) != len(messages_list):
            raise ValueError('one sampling configuration per request required')
        prompts = [self.encode(messages) for messages in messages_list]
        for prompt in prompts:
            self._check_length(len(prompt)+max_new_tokens)
        width = max(map(len, prompts))
        inputs = torch.full((len(prompts), width), self.tokenizer.pad_token_id, dtype=torch.long, device=self.device)
        mask = torch.zeros_like(inputs)
        for i, prompt in enumerate(prompts):
            inputs[i, -len(prompt):] = torch.tensor(prompt, device=self.device)
            mask[i, -len(prompt):] = 1
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        generators = []
        repetition_penalty = self.model.generation_config.repetition_penalty
        left_padding = [width-len(prompt) for prompt in prompts]
        for settings in samplings:
            if settings is not None:
                if settings['seed'] < 0 or settings['temperature'] <= 0 or not 0 < settings['top_p'] <= 1:
                    raise ValueError('invalid request sampling settings')
                generators.append(torch.Generator(device=self.device).manual_seed(settings['seed']))
            else:
                generators.append(None)
        class RequestSampler:
            def __call__(self, input_ids, scores):
                if repetition_penalty != 1.:
                    scores = unpadded_repetition_penalty(input_ids, scores, left_padding, repetition_penalty)
                chosen = []
                for i, settings in enumerate(samplings):
                    if settings is None:
                        token = scores[i].argmax()
                    else:
                        filtered = scores[i:i+1].float()/settings['temperature']
                        if settings['top_p'] < 1:
                            filtered = TopPLogitsWarper(settings['top_p'])(input_ids[i:i+1], filtered)
                        token = torch.multinomial(filtered.softmax(-1)[0], 1, generator=generators[i])[0]
                    # HF handles EOS/padding after this processor. Each row has
                    # its own RNG, so sampling an already-finished row cannot
                    # change any live request; avoid a GPU sync per row/token.
                    chosen.append(token)
                forced = torch.full_like(scores, -float('inf'))
                return forced.scatter_(1, torch.stack(chosen)[:, None], 0.)
        started = time.time()
        with self._policy(role), torch.inference_mode():
            output = self.model.generate(inputs, attention_mask=mask, max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id, use_cache=True, do_sample=False,
                temperature=None, top_p=None, top_k=None, repetition_penalty=1.,
                logits_processor=LogitsProcessorList([RequestSampler()]), **logits_options(self.model, 1))
            responses = output[:, width:].cpu().tolist()
        duration = time.time()-started
        records = []
        for prompt, response in zip(prompts, responses):
            for i, token in enumerate(response):
                if token in eos:
                    response = response[:i+1]
                    break
            raw = self.tokenizer.decode(response, skip_special_tokens=True)
            records.append(dict(raw_text=raw, text=raw.strip(), input_tokens=len(prompt), output_tokens=len(response),
                duration_ms=duration*1000, duration_scope='shared_batch', batch_size=len(prompts),
                role=role, prompt_ids=prompt, response_ids=response,
                truncated=len(response) >= max_new_tokens and response[-1] not in eos))
        self._batch_event(dict(event='generation_batch', role=role, batch_size=len(prompts),
            started_at=started, duration_seconds=duration, input_tokens=sum(map(len, prompts)),
            output_tokens=sum(r['output_tokens'] for r in records)))
        return records
