"""Preserve the frozen role policy while accepting the model's actual context."""
from dataclasses import replace

from .reviewer_only import ReviewerOnlyContinuousBackend


class ModelContextReviewerBackend(ReviewerOnlyContinuousBackend):
    def for_condition_task(self,condition,task_id):
        if condition not in ('baseline','tuned'):
            raise ValueError('unknown evaluation condition')
        owner=self
        class Bound:
            def generate(self,messages,role,max_new_tokens,sampling=None):
                if role not in ('driver','reviewer'):
                    raise ValueError('unknown model role')
                ids=owner.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=False)
                limit=owner.backend.model.config.max_position_embeddings
                if len(ids)+max_new_tokens>limit:
                    raise RuntimeError('complete context exceeds%d tokens; no truncation'%limit)
                result=owner.generate(messages,condition+':'+role,max_new_tokens,sampling,task_id=task_id)
                adapter='reviewer' if condition=='tuned' and role=='reviewer' else 'base'
                return replace(result,role=role,inference_metadata=dict(result.inference_metadata,condition=condition,adapter=adapter))
        return Bound()
