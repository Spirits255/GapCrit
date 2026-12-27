"""Strict assistant masking shared by all supervised fits."""
from typing import Any, Mapping, Sequence

MAX_LENGTH = 2112


def encode_sft_messages(
    tokenizer: Any, messages: Sequence[Mapping[str, Any]], target: str, max_length: int = MAX_LENGTH
) -> dict:
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
        raise ValueError("max_length must be positive")
    prompt_ids = list(
        tokenizer.apply_chat_template(list(messages), tokenize=True, add_generation_prompt=True,)
    )
    full_ids = list(
        tokenizer.apply_chat_template(
            list(messages) + [{"role": "assistant", "content": target}],
            tokenize=True,
            add_generation_prompt=False,
        )
    )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("assistant target is not a prompt-prefix continuation")
    if len(full_ids) > max_length:
        raise ValueError("training sequence exceeds max_length=%d; no truncation is allowed" % max_length)
    if len(full_ids) <= len(prompt_ids):
        raise ValueError("training sequence contains no assistant target tokens")
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :],
    }
