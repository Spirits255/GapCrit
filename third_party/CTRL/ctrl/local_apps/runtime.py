"""Resource-bounded, single-base-model PEFT runtime for the APPS CTRL adaptation.

The frozen Driver, trainable actor and immutable SFT reference share base weights.
This intentionally replaces CTRL's multi-node full-parameter runtime, not its
execution-feedback reward or group-relative training objective.
"""

import contextlib
import gc
import os
import time
from pathlib import Path

from magents_paircoder.types import GenerationResult


LORA_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
]


class Runtime:
    def __init__(self, model_path, adapter_path=None, quantized=False,
                 training=False, reference=False, eval_dtype="bfloat16",
                 device="cuda:0"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        torch.set_num_threads(int(os.environ.get("CTRL_CPU_THREADS", "4")))
        device = "cuda:0" if device == "cuda" else str(device)
        if eval_dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError("eval_dtype must be bfloat16, float16 or float32")
        if device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("CTRL GPU runtime requires CUDA; CPU fallback is disabled")
            fraction = float(os.environ.get("CTRL_GPU_MEMORY_FRACTION", "0.55"))
            if not 0 < fraction <= 0.95:
                raise ValueError("CTRL_GPU_MEMORY_FRACTION must be in (0, 0.95]")
            torch.cuda.set_per_process_memory_fraction(fraction, torch.device(device))
        elif quantized:
            raise ValueError("4-bit CTRL SFT requires CUDA")
        options = {
            "local_files_only": True,
            "torch_dtype": getattr(torch, eval_dtype),
            "attn_implementation": "sdpa",
        }
        if device.startswith("cuda"):
            options["device_map"] = {"": device}
        if quantized:
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
            )
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_path, **options)
        if not device.startswith("cuda"):
            model.to(device)
        self._initialize(model, tokenizer, adapter_path, training, reference, quantized)

    @classmethod
    def from_model(cls, model, tokenizer, training=False, reference=False,
                   adapter_path=None, quantized=False):
        """Use already constructed local model/tokenizer objects (including CPU)."""
        instance = cls.__new__(cls)
        instance._initialize(model, tokenizer, adapter_path, training, reference, quantized)
        return instance

    def _initialize(self, model, tokenizer, adapter_path, training, reference, quantized):
        import torch
        from peft import (LoraConfig, PeftModel, get_peft_model,
                          get_peft_model_state_dict, prepare_model_for_kbit_training,
                          set_peft_model_state_dict)

        self.training = bool(training)
        self.has_reference = bool(reference)
        self.tokenizer = tokenizer
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if quantized and training:
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        use_adapter = bool(adapter_path or training or reference)
        if adapter_path:
            adapter_path = Path(adapter_path)
            if not (adapter_path / "adapter_config.json").is_file():
                adapter_path = adapter_path / "actor"
            if not (adapter_path / "adapter_config.json").is_file():
                raise ValueError("adapter_path must contain adapter_config.json")
            model = PeftModel.from_pretrained(
                model, str(adapter_path), adapter_name="actor", is_trainable=training,
            )
        elif use_adapter:
            model = get_peft_model(model, LoraConfig(
                task_type="CAUSAL_LM", r=16, lora_alpha=32,
                lora_dropout=0.05 if quantized else 0.0, bias="none",
                target_modules=LORA_MODULES,
            ), adapter_name="actor")
        self.has_actor = use_adapter
        if reference:
            if adapter_path:
                model.load_adapter(str(adapter_path), adapter_name="reference", is_trainable=False)
            else:
                import copy
                model.add_adapter("reference", copy.deepcopy(model.peft_config["actor"]))
                state = {k: v.detach().clone() for k, v in
                         get_peft_model_state_dict(model, adapter_name="actor").items()}
                set_peft_model_state_dict(model, state, adapter_name="reference")
            # Rollout/update probability ratios must refer to the same policy.
            for module in model.modules():
                if isinstance(module, torch.nn.Dropout):
                    module.p = 0.0
        self.model = model
        self.device = next(model.parameters()).device
        if training:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
            model.enable_input_require_grads()
        model.config.use_cache = not training
        self._activate_actor()
        model.eval()

    def _activate_actor(self):
        if self.has_actor:
            self.model.set_adapter("actor")
        # PEFT set_adapter() toggles requires_grad, including for the reference.
        # Reassert the invariant after *every* switch, not just initialization.
        for name, parameter in self.model.named_parameters():
            parameter.requires_grad_(self.training and ".actor." in name)

    @contextlib.contextmanager
    def _policy(self, role, requires_grad=False):
        old_mode = self.model.training
        try:
            if role == "reference":
                if not self.has_reference:
                    raise ValueError("reference adapter is not available")
                self.model.set_adapter("reference")
                for parameter in self.model.parameters():
                    parameter.requires_grad_(False)
            else:
                self._activate_actor()
            self.model.train(bool(requires_grad))
            if role == "driver" and self.has_actor:
                with self.model.disable_adapter():
                    yield
            else:
                yield
        finally:
            self._activate_actor()
            # Checkpoint replay must retain training-mode dropout for SFT.
            self.model.train(True if requires_grad else old_mode)

    def _check_length(self, length):
        limit = min(
            int(os.environ.get("CTRL_MAX_SEQUENCE_TOKENS", "8192")),
            int(getattr(self.model.config, "max_position_embeddings", 32768)),
        )
        if length > limit:
            raise ValueError("sequence has %d tokens, exceeding context limit %d" % (length, limit))

    def encode(self, messages):
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
        )
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if not ids or isinstance(ids[0], list):
            raise ValueError("chat prompt must encode as one nonempty token sequence")
        self._check_length(len(ids))
        return ids

    def generate_record(self, messages, role, max_new_tokens, sampling=None):
        import torch

        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        prompt = self.encode(messages)
        self._check_length(len(prompt) + max_new_tokens)
        inputs = torch.tensor([prompt], dtype=torch.long, device=self.device)
        settings = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        seed = None
        if sampling is not None:
            get = sampling.get if isinstance(sampling, dict) else lambda k, d=None: getattr(sampling, k, d)
            seed = int(get("seed", 0))
            temperature, top_p = float(get("temperature", 1.0)), float(get("top_p", 1.0))
            if seed < 0 or temperature <= 0 or not 0 < top_p <= 1:
                raise ValueError("invalid sampling seed, temperature or top_p")
            settings = {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": 0}
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        started = time.perf_counter()
        with self._policy(role), torch.random.fork_rng(devices=devices), torch.inference_mode():
            if seed is not None:
                torch.random.default_generator.manual_seed(seed)
                if devices:
                    torch.cuda.manual_seed(seed)
            output = self.model.generate(
                inputs, attention_mask=torch.ones_like(inputs),
                max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id,
                use_cache=True, **settings,
            )
            response = output[0, len(prompt):].detach().cpu().tolist()
        raw = self.tokenizer.decode(response, skip_special_tokens=True)
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        return {
            "raw_text": raw, "text": raw.strip(), "input_tokens": len(prompt),
            "output_tokens": len(response), "duration_ms": (time.perf_counter()-started)*1000,
            "role": role, "prompt_ids": prompt, "response_ids": response,
            "truncated": len(response) >= max_new_tokens and (not response or response[-1] not in eos),
        }

    def generate(self, messages, role, max_new_tokens, sampling=None):
        record = self.generate_record(messages, role, max_new_tokens, sampling)
        return GenerationResult(**{k: record[k] for k in (
            "raw_text", "text", "input_tokens", "output_tokens", "duration_ms", "role",
        )})

    def token_log_probs(self, prompt_ids, response_ids, reference=False, requires_grad=False):
        import torch

        if reference and requires_grad:
            raise ValueError("reference policy cannot require gradients")
        if requires_grad and not self.training:
            raise ValueError("runtime was not initialized for training")
        if not prompt_ids:
            raise ValueError("prompt_ids must be nonempty")
        self._check_length(len(prompt_ids) + len(response_ids))
        if not response_ids:
            return torch.empty(0, dtype=torch.float32, device=self.device)
        inputs = torch.tensor([list(prompt_ids) + list(response_ids[:-1])],
                              dtype=torch.long, device=self.device)
        targets = torch.tensor(response_ids, dtype=torch.long, device=self.device)
        grad_context = torch.enable_grad() if requires_grad else torch.no_grad()
        with self._policy("reference" if reference else "reviewer", requires_grad), grad_context:
            # Qwen2 supports computing only the response-position vocabulary
            # logits; avoid allocating prompt_length x 152k logits.
            logits = self.model(
                input_ids=inputs, attention_mask=torch.ones_like(inputs),
                use_cache=False, num_logits_to_keep=len(response_ids),
            ).logits[0]
            values = []
            for start in range(0, len(response_ids), 64):
                chunk = logits[start:start+64].float()
                chosen = chunk.gather(1, targets[start:start+64, None]).squeeze(1)
                values.append(chosen - torch.logsumexp(chunk, dim=-1))
            return torch.cat(values)

    def trainparams(self):
        self._activate_actor()
        return [p for p in self.model.parameters() if p.requires_grad]

    def save_adapter(self, path):
        if not self.has_actor:
            raise ValueError("runtime has no actor adapter to save")
        self._activate_actor()
        self.model.save_pretrained(str(path), selected_adapters=["actor"], safe_serialization=True)
        actual = Path(path) / "actor"
        self.tokenizer.save_pretrained(str(actual))
        return str(actual)

    def close(self):
        device = self.device
        self.model = None
        self.tokenizer = None
        gc.collect()
        if device.type == "cuda":
            import torch
            torch.cuda.empty_cache()
