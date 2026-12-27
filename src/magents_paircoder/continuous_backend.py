"""One GPU owner for bounded, task-bound native continuous generation."""

from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import threading
import sys
import time
import uuid

from .backend import generation_kwargs
from .types import GenerationResult


@dataclass(frozen=True)
class ContinuousGenerationResult(GenerationResult):
    inference_metadata: dict = None


class ContinuousBatchBackend:
    def __init__(self, backend, max_requests=16, cache_blocks=256, max_batch_tokens=4096,
                 event_path=None, mode_seconds=30.0):
        if min(max_requests, cache_blocks, max_batch_tokens) < 1 or mode_seconds <= 0:
            raise ValueError("continuous limits must be positive")
        self.backend, self.tokenizer = backend, backend.tokenizer
        self.max_requests, self.cache_blocks = max_requests, cache_blocks
        self.max_batch_tokens, self.mode_seconds = max_batch_tokens, mode_seconds
        self.event_path = Path(event_path) if event_path else None
        self.condition = threading.Condition()
        self.pending = []
        self.closing, self.fatal_error = False, None
        self.session_id = uuid.uuid4().hex[:12]
        self.counter, self.context_counter = 0, 0
        self.worker = threading.Thread(target=self._run, name="edp-gpu-owner", daemon=True)
        self.worker.start()

    def for_task(self, task_id):
        owner = self

        class BoundBackend:
            def generate(self, messages, role, max_new_tokens, sampling=None):
                return owner.generate(messages, role, max_new_tokens, sampling, task_id=task_id)

        return BoundBackend()

    def generate(self, messages, role, max_new_tokens, sampling=None, task_id=None):
        with self.condition:
            if self.fatal_error is not None:
                raise self.fatal_error
            if self.closing:
                raise RuntimeError("continuous backend is closed")
            ids = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=False)
            mode = (role, max_new_tokens, sampling.seed if sampling else None,
                    sampling.temperature if sampling else None, sampling.top_p if sampling else None)
            self.counter += 1
            job = {"request_id": self.session_id + "-%06d" % self.counter,
                   "task_id": task_id, "ids": list(ids), "mode": mode,
                   "sampling": sampling, "queued": time.perf_counter(), "future": Future(),
                   "blocks": math.ceil((len(ids) + max_new_tokens) / 256)}
            model_limit = getattr(getattr(self.backend.model, "config", None), "max_position_embeddings", None)
            if model_limit and len(ids) + max_new_tokens > model_limit:
                raise ValueError("complete input plus output exceeds model context; no truncation applied")
            if math.ceil(job["blocks"] / 0.8) > 1536:
                raise ValueError("single request exceeds tested KV capacity; no truncation applied")
            self.pending.append(job)
            self.condition.notify_all()
        return job["future"].result()

    def _native_context(self, mode, blocks):
        if not hasattr(self.backend.model, "continuous_batching_context_manager"):
            raise RuntimeError("continuous collection requires the isolated native runtime")
        from transformers import GenerationConfig
        from transformers.generation import ContinuousBatchingConfig
        role, limit, seed, temperature, top_p = mode
        settings = None if seed is None else type("Settings", (), {
            "temperature": temperature, "top_p": top_p})()
        generation = GenerationConfig(
            max_new_tokens=limit, **generation_kwargs(settings),
            eos_token_id=self.backend.model.generation_config.eos_token_id,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        config = ContinuousBatchingConfig(
            page_size=256, num_blocks=blocks, max_batch_tokens=self.max_batch_tokens,
            max_requests_per_batch=self.max_requests, allow_block_sharing=False,
            use_cuda_graph=False, use_async_batching=False, default_compile_level=0,
            auto_switch_to_flash=False, seed=seed or 0,
        )
        return self.backend.model.continuous_batching_context_manager(
            generation_config=generation, continuous_batching_config=config, warmup=False)

    _open_context = _native_context

    def _fail_requests(self, exc, active):
        with self.condition:
            self.fatal_error = exc
            for job in list(active.values()) + self.pending:
                if not job["future"].done():
                    job["future"].set_exception(exc)
            self.pending.clear()
            self.condition.notify_all()

    @contextmanager
    def _bounded_context(self, mode, blocks, active):
        context = self._open_context(mode, blocks)
        manager = context.__enter__()
        error = (None, None, None)
        try:
            yield manager
        except BaseException as exc:
            error = sys.exc_info()
            # Wake callers before native __exit__, whose internal join is unbounded.
            self._fail_requests(exc, active)
            raise
        finally:
            failures = []

            def cleanup():
                try:
                    context.__exit__(*error)
                except BaseException as exc:
                    failures.append(exc)

            shutdown = threading.Thread(target=cleanup, name="edp-native-cleanup", daemon=True)
            shutdown.start()
            shutdown.join(timeout=20)
            if shutdown.is_alive():
                exc = RuntimeError("native shutdown stalled for20 seconds; exiting collection process")
                self._fail_requests(exc, active)
                try:
                    self._event({"event": "fatal_shutdown", "message": str(exc)})
                    print(str(exc), file=sys.stderr, flush=True)
                finally:
                    # Native generation threads are non-daemon. Their stalled CUDA
                    # work cannot safely be reused; checkpointed states are durable.
                    os._exit(1)
            if failures:
                raise failures[0]

    def _event(self, row):
        if self.event_path:
            self.event_path.parent.mkdir(parents=True, exist_ok=True)
            with self.event_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(dict(row, time_unix=time.time()), ensure_ascii=False) + "\n")
                handle.flush()

    def _cohort(self, mode, blocks, active):
        self.context_counter += 1
        context_id = self.session_id + "-context%d" % self.context_counter
        began = time.perf_counter()
        budget = max(1, int(blocks * 0.8))
        draining = False
        with self._bounded_context(mode, blocks, active) as manager:
            while True:
                with self.condition:
                    if time.perf_counter() - began >= self.mode_seconds:
                        draining = draining or any(j["mode"] != mode for j in self.pending)
                    compatible = sorted((j for j in self.pending if j["mode"] == mode),
                                        key=lambda j: (len(j["ids"]), j["queued"]))
                    reserved = sum(j["blocks"] for j in active.values())
                    for job in compatible:
                        if draining or len(active) >= self.max_requests:
                            break
                        if reserved + job["blocks"] > budget:
                            continue
                        self.pending.remove(job)
                        active[job["request_id"]] = job
                        reserved += job["blocks"]
                        job["submitted"] = time.perf_counter()
                        returned_id = manager.add_request(
                            job["ids"], request_id=job["request_id"],
                            max_new_tokens=mode[1], record_timestamps=True)
                        if returned_id != job["request_id"]:
                            raise RuntimeError("native manager rejected a generation request")
                        self._event({"event": "submitted", "request_id": job["request_id"],
                                     "task_id": job["task_id"], "role": mode[0], "seed": mode[2],
                                     "context_id": context_id, "active_requests": len(active),
                                     "reserved_blocks": reserved, "cache_blocks": blocks})
                    if not active:
                        if self.pending or self.closing:
                            return
                        self.condition.wait(timeout=0.05)
                        if not self.pending:
                            return
                        continue
                result = manager.get_result(timeout=0.1)
                fatal = getattr(getattr(manager, "background_thread_status", None), "fatal_error", None)
                if fatal is not None:
                    raise RuntimeError("native generation worker failed: " + str(fatal))
                if result is None:
                    if time.perf_counter() - min(j["submitted"] for j in active.values()) > 1800:
                        raise TimeoutError("native generation produced no completion within1800 seconds")
                    continue
                if result.request_id not in active:
                    raise RuntimeError("unexpected or duplicate native request ID")
                if result.error is not None:
                    raise RuntimeError("native generation failed: " + str(result.error))
                job = active[result.request_id]
                tokens = list(result.generated_tokens)
                raw = self.tokenizer.decode(tokens, skip_special_tokens=True)
                ended = time.perf_counter()
                eos = self.backend.model.generation_config.eos_token_id
                eos = eos if isinstance(eos, list) else [eos]
                metadata = {"backend": "hf-native-continuous-v1", "request_id": result.request_id,
                            "task_id": job["task_id"], "context_id": context_id,
                            "requested_seed": mode[2], "rng_scope": "native context shared stream",
                            "queue_seconds": job["submitted"] - job["queued"],
                            "queue_and_generation_seconds": ended - job["queued"],
                            "native_lifespan": list(result.lifespan), "cache_blocks": blocks,
                            "max_requests": self.max_requests}
                generation = ContinuousGenerationResult(
                    raw, raw.strip(), len(job["ids"]), len(tokens),
                    (ended - job["submitted"]) * 1000, mode[0], bool(tokens and tokens[-1] in eos), metadata)
                self._event(dict(metadata, event="completed", output_tokens=len(tokens)))
                del active[result.request_id]
                job["future"].set_result(generation)

    def _run(self):
        active = {}
        try:
            while True:
                with self.condition:
                    while not self.pending and not self.closing:
                        self.condition.wait()
                    if not self.pending:
                        return
                    first = min(self.pending, key=lambda j: j["queued"])
                    blocks = max(self.cache_blocks, math.ceil(first["blocks"] / 0.8))
                self._cohort(first["mode"], blocks, active)
                gc.collect()
                if hasattr(self.backend, "torch"):
                    self.backend.torch.cuda.empty_cache()
        except BaseException as exc:
            self._fail_requests(exc, active)

    def close(self):
        with self.condition:
            self.closing = True
            self.condition.notify_all()
        self.worker.join(timeout=30)
        if self.worker.is_alive():
            raise RuntimeError("GPU owner did not terminate after collection")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
