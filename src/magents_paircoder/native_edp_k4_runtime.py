"""Base-only FA2 owner and legacy-sampling Teacher for native EDP on the existing transport."""
from dataclasses import replace
from types import SimpleNamespace

from .continuous_backend import ContinuousBatchBackend


class BaseFA2Backend(ContinuousBatchBackend):
    def __init__(self, backend, **kwargs):
        if getattr(backend.model, "peft_config", None):
            raise ValueError("native collection must not load any adapter")
        if backend.model.config._attn_implementation != "flash_attention_2":
            raise ValueError("native collection requires FA2")
        super().__init__(backend, **kwargs)

    def generate(self, *args, **kwargs):
        result = super().generate(*args, **kwargs)
        return replace(
            result,
            inference_metadata=dict(
                result.inference_metadata or {},
                adapter="base",
                attention_implementation="flash_attention_2",
                backend="native-edp-base-only-fa2-v1",
            ),
        )


def load_base(model_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.mem_get_info()[0] < 24000 * 1024 ** 2:
        raise RuntimeError("collection needs 24000 MiB free")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="flash_attention_2",
    )
    model.eval()
    return SimpleNamespace(model=model, tokenizer=tokenizer, torch=torch)


def teacher_client(base_url, api_key, model="MiniMax-M2.7"):
    from magents_paircoder.teacher import FinalV4TeacherClient

    client = FinalV4TeacherClient(base_url, api_key, model, timeout=240.0, max_tokens=4096)

    def generate(messages):
        value = client("teacher_edp", messages)
        value["model"] = value.get("raw_response", {}).get("model", model)
        return value

    return generate
