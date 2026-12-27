"""Sample the same full-softmax Reviewer policy used by GRPO log-prob scoring."""
from contextlib import contextmanager

REVIEWER_POLICY = dict(version='ctrl-full-softmax-v1', temperature=1., top_p=1., top_k=0,
                       repetition_penalty=1., no_repeat_ngram_size=0, scoring='raw-log-softmax')


class PolicyRuntime:
    """Wrap one training runtime; never alter its frozen Coder generation defaults."""
    def __init__(self, runtime):
        self.runtime = runtime

    def __getattr__(self, name):
        return getattr(self.runtime, name)

    @property
    def performance_event_path(self):
        return getattr(self.runtime, 'performance_event_path', None)

    @performance_event_path.setter
    def performance_event_path(self, value):
        self.runtime.performance_event_path = value

    @contextmanager
    def reviewer_generation(self, samplings):
        from transformers import GenerationConfig
        if not samplings or any(s is None or s['temperature'] != 1. or s['top_p'] != 1.
                                or s.get('repetition_penalty', 1.) != 1. or s.get('top_k', 0) != 0
                                for s in samplings):
            raise ValueError('GRPO Reviewer requires full-softmax sampling')
        original = self.model.generation_config
        # A fresh configuration prevents hidden forced/suppressed/repetition processors.
        self.model.generation_config = GenerationConfig(bos_token_id=original.bos_token_id,
            eos_token_id=original.eos_token_id, pad_token_id=original.pad_token_id,
            do_sample=False, top_k=None, repetition_penalty=1., no_repeat_ngram_size=0)
        try:
            yield
        finally:
            self.model.generation_config = original

    def generate_records_batch(self, messages_list, role, max_new_tokens, samplings=None):
        if role != 'reviewer':
            return self.runtime.generate_records_batch(messages_list, role, max_new_tokens, samplings)
        with self.reviewer_generation(samplings):
            results = self.runtime.generate_records_batch(messages_list, role, max_new_tokens, samplings)
        for result in results:
            result['sampling_policy'] = dict(REVIEWER_POLICY)
        return results

    def generate_record(self, messages, role, max_new_tokens, sampling=None):
        if role == 'reviewer':
            return self.generate_records_batch([messages], role, max_new_tokens, [sampling])[0]
        return self.runtime.generate_record(messages, role, max_new_tokens, sampling)
