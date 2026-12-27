import os
import re
import time
from dataclasses import dataclass
from typing import List, Optional, Protocol

from .types import GenerationResult


@dataclass(frozen=True)
class SamplingSettings:
    seed: int
    temperature: float = 0.8
    top_p: float = 0.95

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")


def configure_runtime_environment() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _resolve_runtime_device(torch, requested_device=None) -> str:
    value = "auto" if requested_device is None else str(requested_device).strip()
    if value == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if value.isdigit():
        value = "cuda:" + value
    elif value == "cuda":
        value = "cuda:0"
    if value == "cpu":
        return value
    if value.startswith("cuda:") and value[5:].isdigit():
        return value
    raise ValueError("device must be cpu, auto, or cuda:<index>")


def _runtime_model_options(torch, requested_device=None, require_cuda=False) -> dict:
    device = _resolve_runtime_device(torch, requested_device)
    if device.startswith("cuda:") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the requested model device")
    if require_cuda and device == "cpu":
        raise RuntimeError("CUDA is required for local model verification")
    options = {"local_files_only": True, "torch_dtype": torch.float16}
    if device.startswith("cuda:"):
        options["device_map"] = {"": int(device[5:])}
    return options


class TextGenerationBackend(Protocol):
    def generate(
        self,
        messages,
        role: str,
        max_new_tokens: int,
        sampling: Optional[SamplingSettings] = None,
    ) -> GenerationResult:
        ...


def generated_token_slice(output_ids: List[int], prompt_length: int) -> List[int]:
    return output_ids[prompt_length:]


def generation_kwargs(settings: Optional[SamplingSettings]) -> dict:
    if settings is None:
        return {
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "top_k": None,
        }
    return {
        "do_sample": True,
        "temperature": settings.temperature,
        "top_p": settings.top_p,
        "top_k": 0,
    }


def extract_candidate(raw_text: str, entry_point: str) -> str:
    blocks = re.findall(
        r"```(?:python|py)?\s*(.*?)```",
        raw_text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if blocks:
        matching = [
            block.strip() for block in blocks if "def " + entry_point in block
        ]
        return matching[0] if matching else blocks[0].strip()
    stripped = raw_text.strip()
    opening_fence = re.match(
        r"^```(?:python|py)?[ \t]*(?:\r?\n)?",
        stripped,
        flags=re.IGNORECASE,
    )
    if opening_fence:
        return stripped[opening_fence.end():].strip()
    return stripped


class LocalTransformersBackend:
    def __init__(self, model_path: str, device=None, require_cuda=False):
        configure_runtime_environment()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = _resolve_runtime_device(torch, device)
        model_options = _runtime_model_options(torch, self.device, require_cuda=require_cuda)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            **model_options,
        )
        self.model.eval()

    def generate(
        self,
        messages,
        role: str,
        max_new_tokens: int,
        sampling: Optional[SamplingSettings] = None,
    ) -> GenerationResult:
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(self.device)
        attention_mask = self.torch.ones_like(inputs)
        if sampling is not None:
            self.torch.manual_seed(sampling.seed)
        if sampling is not None and self.torch.cuda.is_available():
            self.torch.cuda.manual_seed_all(sampling.seed)
        started = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(
                inputs,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
                **generation_kwargs(sampling),
            )
        duration_ms = (time.perf_counter() - started) * 1000
        ids = generated_token_slice(
            output[0].detach().cpu().tolist(), inputs.shape[-1]
        )
        terminated_by_eos = bool(ids and ids[-1] == self.tokenizer.eos_token_id)
        raw = self.tokenizer.decode(ids, skip_special_tokens=True)
        return GenerationResult(
            raw, raw.strip(), inputs.shape[-1], len(ids), duration_ms, role,
            terminated_by_eos,
        )
