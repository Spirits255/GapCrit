"""Adapter-isolated cohorts on the existing continuous GPU owner."""
from contextlib import nullcontext
from dataclasses import replace

from .continuous_backend import ContinuousBatchBackend


class AdapterContinuousBackend(ContinuousBatchBackend):
    def for_condition_task(self, condition, task_id):
        if condition not in ("baseline", "tuned"):
            raise ValueError("unknown evaluation condition")
        owner = self
        class Bound:
            def generate(self, messages, role, max_new_tokens, sampling=None):
                if role not in ("driver", "reviewer"):
                    raise ValueError("unknown model role")
                ids = owner.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
                if len(ids) + max_new_tokens > 8192:
                    raise RuntimeError("context exceeds8192 tokens; no truncation")
                result = owner.generate(messages, condition + ":" + role, max_new_tokens, sampling, task_id=task_id)
                metadata = dict(result.inference_metadata, condition=condition, adapter="base" if condition == "baseline" else role)
                return replace(result, role=role, inference_metadata=metadata)
        return Bound()

    def _cohort(self, mode, blocks, active):
        condition, role = mode[0].split(":", 1)
        model = self.backend.model
        if condition == "tuned":
            model.set_adapter(role)
        context = model.disable_adapter() if condition == "baseline" else nullcontext()
        # All native requests finish and the native thread joins before this
        # context exits or the single GPU owner can activate another adapter.
        with context:
            super()._cohort(mode, blocks, active)
