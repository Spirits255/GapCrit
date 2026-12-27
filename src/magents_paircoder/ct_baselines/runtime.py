"""Isolated model ownership, explicit actor/base routing and auditable API calls."""
from contextlib import contextmanager
from dataclasses import asdict
import importlib.util
import json
import os
from pathlib import Path
import ssl
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import ROOT, TEACHER_MODEL
from .store import file_hash


def load_ctrl_module(name):
    path = ROOT / ('third_party/CTRL/ctrl/local_apps/' + name + '.py')
    spec = importlib.util.spec_from_file_location('ct_upstream_ctrl_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def adapted_runtime_class(base):
    """Version compatibility stays here; the downloaded CTRL snapshot is unchanged."""
    from .batching import BatchedRuntime
    class AdaptedRuntime(BatchedRuntime, base):
        def encode(self,messages):
            ids=list(self.tokenizer.apply_chat_template(messages,tokenize=True,
                add_generation_prompt=True,return_dict=False))
            if not ids or any(type(value) is not int for value in ids):
                raise ValueError('chat prompt must encode as one nonempty token sequence')
            self._check_length(len(ids))
            return ids

        def token_log_probs(self,prompt_ids,response_ids,reference=False,requires_grad=False):
            import inspect
            import torch
            if reference and requires_grad:raise ValueError('reference cannot require gradients')
            if requires_grad and not self.training:raise ValueError('runtime not initialized for training')
            if not prompt_ids:raise ValueError('prompt_ids required')
            self._check_length(len(prompt_ids)+len(response_ids))
            if not response_ids:return torch.empty(0,device=self.device)
            inputs=torch.tensor([list(prompt_ids)+list(response_ids[:-1])],dtype=torch.long,device=self.device)
            targets=torch.tensor(response_ids,dtype=torch.long,device=self.device)
            model=self.model.get_base_model() if hasattr(self.model,'get_base_model') else self.model
            parameters=inspect.signature(model.forward).parameters
            keyword='logits_to_keep' if 'logits_to_keep' in parameters else 'num_logits_to_keep'
            options={keyword:len(response_ids)} if keyword in parameters else {}
            with self._policy('reference' if reference else 'reviewer',requires_grad), torch.set_grad_enabled(requires_grad):
                logits=self.model(input_ids=inputs,attention_mask=torch.ones_like(inputs),use_cache=False,**options).logits[0,-len(response_ids):]
                values=[]
                for start in range(0,len(response_ids),64):
                    chunk=logits[start:start+64].float()
                    values.append(chunk.gather(1,targets[start:start+64,None]).squeeze(1)-torch.logsumexp(chunk,-1))
                return torch.cat(values)
    return AdaptedRuntime


def make_runtime(model_path, adapter_path=None, *, training=False, reference=False, device='cuda:0', attention=None):
    """Reuse tested actor/reference isolation; replace loading, not method objectives."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    cls = adapted_runtime_class(load_ctrl_module('runtime').Runtime)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    attention = attention or ('sdpa' if training else 'flash_attention_2')
    options = dict(local_files_only=True, attn_implementation='eager' if device == 'cpu' else attention,
                   torch_dtype=torch.float32 if device == 'cpu' else (torch.bfloat16 if training else torch.float16))
    quantized = training and device != 'cpu'
    if device != 'cpu':
        options['device_map'] = {'': device}
    if quantized:
        options['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(str(model_path), **options)
    if device == 'cpu':
        model.to('cpu')
    runtime = cls.from_model(model, tokenizer, training=training, reference=reference,
                             adapter_path=adapter_path, quantized=quantized)
    runtime.torch = torch
    return runtime


class LocalGenerator:
    def __init__(self, runtime, model_path, adapter_path=None):
        import threading
        self.runtime = runtime
        self.lock = threading.Lock()
        self.identity = dict(model=str(Path(model_path).resolve()), adapter=None if adapter_path is None else str(Path(adapter_path).resolve()),
                             attention=runtime.model.config._attn_implementation,
                             dtype=str(next(runtime.model.parameters()).dtype))
        if adapter_path:
            path = Path(adapter_path)
            self.identity['adapter_files'] = {p.name: file_hash(p) for p in path.glob('*') if p.is_file() and p.suffix in ('.json', '.safetensors', '.bin')}

    def __call__(self, messages, role, budget, seed=None, temperature=0.8, top_p=0.95):
        sampling = None if seed is None else dict(seed=seed, temperature=temperature, top_p=top_p)
        with self.lock:
            return self.runtime.generate_record(messages, role, budget, sampling)


class TeacherAPI:
    def __init__(self, *, secret_file, base_url='https://api.minimaxi.com/v1', model=TEACHER_MODEL, budget=4096, temperature=1.0, top_p=1.0):
        self.key = Path(secret_file).read_text().strip()
        if not self.key:
            raise ValueError('empty API credential')
        self.url = base_url.rstrip('/') + '/chat/completions'
        self.settings = dict(model=model, max_tokens=budget, temperature=temperature, top_p=top_p,
                             response_format={'type': 'json_object'}, reasoning_split=True)
        self.identity = dict(endpoint=self.url, **self.settings)
        bundle = Path('/etc/pki/tls/certs/ca-bundle.crt')
        self.context = ssl.create_default_context(cafile=str(bundle) if bundle.exists() else None)

    def __call__(self, messages, role='teacher', budget=None, **kwargs):
        body = dict(self.settings, messages=messages)
        if budget is not None:
            body['max_tokens'] = budget
        errors = []
        for attempt in range(3):
            started = time.time()
            request = Request(self.url, data=json.dumps(body, ensure_ascii=False).encode(),
                 headers={'Authorization': 'Bearer ' + self.key, 'Content-Type': 'application/json'})
            try:
                with urlopen(request, context=self.context, timeout=240) as response:
                    envelope = json.load(response)
                choice = envelope['choices'][0]
                actual_model = envelope.get('model', body['model'])
                if actual_model != body['model']:
                    raise ValueError('API returned unexpected model')
                return dict(text=choice['message'].get('content') or '', truncated=choice.get('finish_reason') == 'length',
                    model=actual_model, finish_reason=choice.get('finish_reason'), usage=envelope.get('usage', {}),
                    raw_response=envelope, duration_seconds=time.time()-started, physical_calls=attempt+1,
                    transport_errors=errors)
            except HTTPError as exc:
                # Never print headers, credential, or arbitrary provider error body.
                errors.append(dict(type='HTTPError', code=exc.code))
                if exc.code != 429 and exc.code < 500:
                    raise RuntimeError('Teacher HTTP status %d' % exc.code) from None
            except (URLError, TimeoutError, OSError) as exc:
                errors.append(dict(type=type(exc).__name__))
            if attempt < 2:
                time.sleep(2 ** attempt)
        raise RuntimeError('Teacher transport failed after three requests: ' + json.dumps(errors))


def routed_owner_class(base, runtime):
    """The scheduler invokes _open_context, whose base alias bypasses overrides."""
    class RoutedOwner(base):
        @contextmanager
        def _open_context(self, mode, blocks):
            with runtime._policy(mode[0]):
                with super()._native_context(mode, blocks) as manager:
                    yield manager
    return RoutedOwner


@contextmanager
def inference_generator(model_path, adapter_path=None, *, continuous=True, event_path=None):
    """Same FA2/continuous owner as the main experiment, with frozen Driver."""
    runtime = make_runtime(model_path, adapter_path)
    if not continuous:
        try:
            yield LocalGenerator(runtime, model_path, adapter_path)
        finally:
            runtime.close()
        return
    from magents_paircoder.continuous_backend import ContinuousBatchBackend
    from magents_paircoder.backend import SamplingSettings
    # Model operations, including adapter activation, occur only in the owner thread.
    RoutedOwner = routed_owner_class(ContinuousBatchBackend, runtime)
    owner = RoutedOwner(runtime, max_requests=16, cache_blocks=256, max_batch_tokens=4096,
                        event_path=event_path, mode_seconds=30.)
    def generate(messages, role, budget, seed=None, temperature=0.8, top_p=0.95):
        sampling = None if seed is None else SamplingSettings(seed, temperature=temperature, top_p=top_p)
        value = owner.generate(messages, role, budget, sampling)
        result = asdict(value)
        result['truncated'] = value.output_tokens >= budget and value.terminated_by_eos is not True
        return result
    generate.identity = LocalGenerator(runtime, model_path, adapter_path).identity
    try:
        yield generate
    finally:
        owner.close()
        runtime.close()
