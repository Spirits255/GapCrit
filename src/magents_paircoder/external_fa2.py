"""FA2 owner for base and Reviewer-adapted conditions."""
from dataclasses import replace
from .external_context import ModelContextReviewerBackend


class FA2ReviewerBackend(ModelContextReviewerBackend):
    def __init__(self, backend, **kwargs):
        if backend.model.config._attn_implementation != 'flash_attention_2':
            raise ValueError('FA2 continuation requires flash_attention_2')
        super().__init__(backend, **kwargs)

    def generate(self, *args, **kwargs):
        result = super().generate(*args, **kwargs)
        return replace(result, inference_metadata=dict(result.inference_metadata,
            attention_implementation='flash_attention_2', backend='hf-native-continuous-fa2-v1'))
