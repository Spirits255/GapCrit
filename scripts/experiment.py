"""Dispatch only the fits and evaluation arms used by GapCrit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial, lru_cache
import gzip
import json
import os
from pathlib import Path
import sys
import threading
from types import FunctionType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "analysis")]
from sources import ARTIFACTS, backbone, DATA, BASELINES, SETS, methods, FIELDS
from magents_paircoder.ct_baselines.config import MODEL, training_defaults
from magents_paircoder.ct_baselines.store import atomic_json
from magents_paircoder.final_edp_online import identity_hash
from magents_paircoder.native_edp_k4_full_online import run_trajectory, EDPOnlineRunner

DEEP_REV = "e5d64addd26a6a1db0f9b863abf6ee3141936807"
DEEP = Path(
    os.environ.get(
        "GAPCRIT_DEEPSEEK",
        Path.home()
        / ".cache/huggingface/hub/models--deepseek-ai--deepseek-coder-6.7b-instruct/snapshots"
        / DEEP_REV,
    )
)
FITS = {p.stem: json.loads(p.read_bytes()) for p in sorted((DATA / "fits").glob("*.json"))}
from scripts.reminder import REMINDER


def fit_for(name):
    if name.startswith("DS-"):
        return "deepseek"
    if name.startswith("native-"):
        return name.rsplit("-", 1)[0]
    if name.startswith("dev-"):
        _, w, seed = name.split("-")
        label = {"W6": "W0", "W0": "W1", "W4": "W3"}.get(w, "dev-" + w)
        return label + "-" + seed
    return {
        "W0": "W0-seed0",
        "untuned": "W0-seed0",
        "W0_rem": "W0-seed0",
        "W3": "W3-seed0",
        "no_local_rem": "no_local",
    }.get(name, name)


def records(name, split="train"):
    if name == "ctrl-grpo":
        from scripts.prepare_ct_baseline_sources import prepare

        return prepare().train
    path = ARTIFACTS / "training" / FITS[name]["dataset"] / (split + ".jsonl")
    if not path.is_file():
        if split == "dev" and name in ("steer-dpo", "rco"):
            return []
        raise FileNotFoundError(path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if name in ("rco", "steer-dpo"):
        from magents_paircoder.ct_baselines.records import validate_preference, validate_rco_group

        validate = validate_rco_group if name == "rco" else validate_preference
        rows = [{k: v for k, v in row.items() if k not in ("task_id", "tier")} for row in rows]
        for row in rows:
            validate(row)
    return rows


def seed_of(name):
    return int(name[-1]) if "-seed" in name else 0


def supervised(name, model, path):
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
        set_seed,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from magents_paircoder.encoding import encode_sft_messages
    from magents_paircoder.weighted_sft import AssistantOnlyCollator, _weighted_trainer_class

    cfg = FITS[name]["config"]
    seed = seed_of(name)
    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)

    def features(split):
        return Dataset.from_list(
            [
                dict(
                    encode_sft_messages(tok, row["messages"], row["target"], cfg.get("max_length", 2112)),
                    loss_weight=float(row["loss_weight"]),
                )
                for row in records(name, split)
            ]
        )

    train, dev = features("train"), features("dev")
    set_seed(seed)
    targets = FITS["W0-seed0"]["config"]["target_modules"]
    base = AutoModelForCausalLM.from_pretrained(
        str(model),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ),
    )
    base.config.use_cache = False
    actor = get_peft_model(
        prepare_model_for_kbit_training(base),
        LoraConfig(
            task_type="CAUSAL_LM",
            bias="none",
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=targets,
        ),
    )
    actor.gradient_checkpointing_enable()
    args = TrainingArguments(
        output_dir=str(path / "checkpoints"),
        num_train_epochs=8,
        max_steps=2368 if name.startswith("no_") else -1,
        learning_rate=1e-4,
        lr_scheduler_type="linear",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        gradient_checkpointing=True,
        bf16=True,
        seed=seed,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=100,
        save_total_limit=3,
        logging_steps=10,
        logging_nan_inf_filter=False,
        report_to=[],
        remove_unused_columns=False,
        optim="adamw_torch",
        weight_decay=0.0,
        warmup_steps=0,
        max_grad_norm=1.0,
    )
    trainer = _weighted_trainer_class(Trainer, torch)(
        model=actor,
        args=args,
        train_dataset=train,
        eval_dataset=dev,
        data_collator=AssistantOnlyCollator(tok.pad_token_id, torch),
    )
    result = trainer.train()
    assert trainer.state.global_step == FITS[name]["global_step"]
    evaluation = trainer.evaluate()
    actor.save_pretrained(path / "adapter", safe_serialization=True)
    return dict(steps=trainer.state.global_step, train=result.metrics, dev=evaluation)


def advanced(name, model, path, work):
    from transformers import set_seed
    from magents_paircoder.ct_baselines.runtime import make_runtime
    from magents_paircoder.ct_baselines.training import fit_records
    from magents_paircoder.ct_baselines.execution import apps_training_verifier
    from magents_paircoder.ct_baselines.rollouts import make_ctrl_rollout
    from magents_paircoder.ct_completion.policy import PolicyRuntime

    method = "ctrl-sft" if name == "ctrl-grpo-parent" else name
    parent = FITS[name].get("parent")
    adapter = adapter_path(work, parent) if parent else None
    rows = records(name)
    dev = records(name, "dev") if name == "ctrl-grpo-parent" else []
    set_seed(0)
    runtime = make_runtime(model, adapter, training=True, reference=method != "ctrl-sft", attention="sdpa")
    identity = dict(fit=name, manifest=FITS[name]["source_sha256"])
    rollout = None
    try:
        if name == "ctrl-grpo":
            runtime = PolicyRuntime(runtime)
            rollout = make_ctrl_rollout(
                rows, path / "rollouts", identity, apps_training_verifier(rows), efficient=True
            )
        report = fit_records(
            runtime,
            rows,
            dev,
            method,
            path,
            identity=identity,
            seed=0,
            **training_defaults(method),
            save_every=10 if name.startswith("ctrl-grpo") else 100,
            efficient=True,
            rollout=rollout,
        )
        assert report["global_step"] == FITS[name]["global_step"]
        return dict(steps=report["global_step"], loss=report["train_loss"])
    finally:
        runtime.close()


def adapter_path(work, name):
    p = work / "fits" / name
    if not (p / "completed.json").is_file():
        raise FileNotFoundError(f"Run train {name} first, under {work}")
    folder = p / "adapter"
    if (folder / "actor").is_dir():
        folder = folder / "actor"
    if not (folder / "adapter_config.json").is_file():
        raise FileNotFoundError(folder)
    return folder


def train(name, work):
    parent = FITS[name].get("parent")
    if parent:
        adapter_path(work, parent)
    path = work / "fits" / name
    path.mkdir(parents=True, exist_ok=False)
    model = DEEP if name == "deepseek" else MODEL
    if name in ("ctrl-grpo", "ctrl-grpo-parent", "steer-dpo", "rco"):
        summary = advanced(name, model, path, work)
    else:
        summary = supervised(name, model, path)
    atomic_json(path / "completed.json", dict(fit=name, model=str(model), **summary))


@lru_cache(None)
def tasks(ds):
    from magents_eval.datasets import load_tasks
    from magents_paircoder.apps_easyhard500 import load_panel
    from magents_paircoder.external_review import load_external_tasks
    from magents_paircoder.humaneval_review import load_humaneval_tasks

    b = ARTIFACTS / "benchmarks"
    if ds == "humaneval":
        rows, plus = load_humaneval_tasks(b / "HumanEval.jsonl.gz", b / "HumanEvalPlus.jsonl.gz")
    elif ds == "mbppplus":
        rows, plus = load_external_tasks(
            b / "base.jsonl.gz", b / "plus.jsonl.gz", json.loads((b / "task_ids.json").read_bytes())
        )
    else:
        if ds == "apps500":
            rows, _ = load_panel(b)
        else:
            ids = set(json.loads((DATA / "collection/adaptation_split.json").read_bytes())["dev"])
            rows = [t for t in load_tasks(b / "apps1000.jsonl.gz") if t.task_id in ids]
        plus = {t.task_id: t for t in rows}
    assert len(rows) == SETS[ds]
    return {t.task_id: t for t in rows}, plus


def verifier(ds, plus):
    from magents_paircoder.apps_easyhard500 import APPSVerifier
    from magents_paircoder.humaneval_review import HumanEvalVerifier
    from magents_paircoder.external_review import ExternalVerifier, CachedVerifier
    from magents_paircoder.verifier_config import CPU_PYTHON

    if ds == "apps500":
        raw = APPSVerifier(plus, CPU_PYTHON)
    elif ds == "humaneval":
        raw = HumanEvalVerifier(plus, 5.0, 60.0)
    else:
        raw = ExternalVerifier(plus, 5.0, CPU_PYTHON)
    return CachedVerifier(raw)


def controller(name):
    if name.startswith("native-"):
        from magents_paircoder.native_feedback_k4 import make_protocol

        return make_protocol(name.split("-")[1]).run_trajectory
    if name in FIELDS:
        from magents_paircoder.native_edp_matched_fields_online import run_trajectory as matched

        return partial(matched, mode=name)
    if name == "output":
        from magents_paircoder.native_edp_output_online import run_trajectory as outcome

        return outcome
    if not (name.endswith("_rem") or name.startswith("DS-format-")):
        return run_trajectory
    # Only modify ordinary reviews. The terminal code request bypasses this runner.
    class FormatRunner(EDPOnlineRunner):
        def __init__(self, backend, *args, **kwargs):
            class Wrapped:
                def generate(self, messages, role, max_new_tokens, sampling=None):
                    if role == "reviewer":
                        last = messages[-1]
                        messages = [*messages[:-1], dict(last, content=last["content"] + REMINDER)]
                    return backend.generate(messages, role, max_new_tokens, sampling)

            super().__init__(Wrapped(), *args, **kwargs)

    fn = run_trajectory
    bound = FunctionType(
        fn.__code__,
        dict(fn.__globals__, FormatOnlyRunner=FormatRunner),
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )
    bound.__kwdefaults__ = fn.__kwdefaults__
    return bound


def initials(ds, name):
    """Paired arms share the same Coder generation and verifier evidence."""
    with gzip.open(ARTIFACTS / "initials" / ds / (backbone(name)+".jsonl.gz")) as f:
        yield from map(json.loads, f)


def archived(ds, name):
    with gzip.open(ARTIFACTS / "trajectories" / ds / (name + ".jsonl.gz")) as f:
        yield from map(json.loads, f)


def check():
    """Exercise the actual prompts, parsing, selection and terminal call without inference."""

    def unexpected(*args, **kwargs):
        raise ValueError("Archived trace missing a verifier outcome")

    for ds in SETS:
        bank, plus = tasks(ds)
        verifier(ds, plus)
        for m in methods(ds):
            assert fit_for(m) in FITS
            run = controller(m)
            length = 0
            for s in archived(ds, m):
                r = s["result"]
                if len(s["generations"]) <= length:
                    continue
                run(bank[r["task_id"]], None, unexpected, r["inference_seed"], s)
                length = len(s["generations"])
                if length == 6:
                    break
        print("Checked", ds, len(bank), "tasks and", len(list(methods(ds))), "controller configurations")
    for name, fit in FITS.items():
        rows = records(name)
        assert len(rows) == (
            fit["stats"]["train"]["examples"]
            if "stats" in fit
            else fit.get("train_examples", fit["global_step"] // 8)
        ), name
    print("Checked", len(FITS), "training configurations")


def owner_for(work, name, output):
    from peft import PeftModel
    from magents_paircoder.native_edp_k4_runtime import load_base
    from magents_paircoder.external_fa2 import FA2ReviewerBackend

    fit = fit_for(name)
    model = DEEP if fit == "deepseek" else MODEL
    adapter = adapter_path(work, fit)
    base = load_base(model)
    base.model = PeftModel.from_pretrained(
        base.model, str(adapter), adapter_name="reviewer", is_trainable=False
    )
    base.model.eval()
    blocks = 256
    if fit == "deepseek":
        cfg = base.model.config
        per_block = (
            2
            * cfg.num_hidden_layers
            * cfg.num_key_value_heads
            * (cfg.hidden_size // cfg.num_attention_heads)
            * 2
            * 256
        )
        blocks = (8 * 1024 ** 3) // per_block

    class TransferBackend(FA2ReviewerBackend):
        def _native_context(self, mode, blocks):
            if blocks > self.cache_blocks:
                raise ValueError("Request exceeds the DeepSeek KV cache budget")
            return super()._native_context(mode, blocks)

        _open_context = _native_context

    backend = TransferBackend if fit == "deepseek" else FA2ReviewerBackend
    return backend(
        base,
        max_requests=16,
        cache_blocks=blocks,
        max_batch_tokens=4096,
        mode_seconds=30.0,
        event_path=output / "requests.jsonl",
    )


def prefix(s):
    # Carry over only the shared Coder call and its visible and strict checks.
    r = s["result"]
    code = r["initial"]["code"]
    return dict(
        generations=s["generations"][:1],
        evaluations={identity_hash((code, k)): r["initial"][k] for k in ("base", "plus")},
    )


def evaluate(name, ds, work):
    from magents_paircoder.budget import CandidateSelector

    if name not in set(methods(ds)):
        raise ValueError("Arm not reported on " + ds)
    bank, plus = tasks(ds)
    verify = verifier(ds, plus)
    gate = threading.BoundedSemaphore(4)
    out = work / "evaluations" / ds / name
    out.mkdir(exist_ok=False, parents=True)
    condition = "baseline" if name == "untuned" or name.endswith("-baseline") else "tuned"
    run = controller(name)
    with owner_for(work, name, out) as owner:

        def one(s):
            r = s["result"]
            task, draw = bank[r["task_id"]], r["inference_seed"]
            backend = owner.for_condition_task(condition, task.task_id)

            def check_code(code, suite):
                with gate:
                    if ds == "dev125" and suite == "plus" and not task.plus_input:
                        return replace(verify(task, code, "base"), suite="plus")
                    return verify(task, code, suite)

            state = prefix(s)
            state["evaluation_identity"] = identity_hash([name, ds, fit_for(name), condition])
            result = run(task, backend, check_code, draw, state)
            assert result["initial"] == r["initial"]
            if ds == "apps500" and name in BASELINES + ["untuned", "W0", "W0-seed1", "W0-seed2"]:
                cs = [
                    SimpleNamespace(**dict(c, evidence=SimpleNamespace(**c["evidence"])))
                    for c in result["candidates"][:2]
                ]
                code = CandidateSelector().select(cs).code
                key = identity_hash((code, "plus"))
                if key not in state["evaluations"]:
                    state["evaluations"][key] = check_code(code, "plus").to_dict()
            atomic_json(out / (identity_hash([task.task_id, draw]) + ".json"), state)
            return state

        # Limit memory to one draw at a time. Source order is preserved in the archive.
        rows = iter(initials(ds, name))
        import itertools

        with ThreadPoolExecutor(max_workers=64) as pool, gzip.open(
            out.parent / (name + ".jsonl.gz"), "wt"
        ) as f:
            for i in range(5):
                batch = list(itertools.islice(rows, SETS[ds]))
                assert len(batch) == SETS[ds]
                for state in pool.map(one, batch):
                    print(json.dumps(state, ensure_ascii=False), file=f)
    from traces import read

    read((work / "evaluations", ds, name, work / "decisions"))
    from metrics import passk
    import numpy as np
    import csv

    with gzip.open(work / "decisions" / ds / (name + ".csv.gz"), "rt") as f:
        flags = np.array([int(r["full"]) for r in csv.DictReader(f)]).reshape(-1, 5)
    result = {f"pass{k}": float(100 * passk(flags, k).mean()) for k in (1, 5)}
    atomic_json(out / "summary.json", result)
    print(name, ds, result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT / "work")
    actions = p.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    actions.add_parser("check")
    actions.add_parser("pilot")
    a = actions.add_parser("train")
    a.add_argument("fit", choices=list(FITS))
    a = actions.add_parser("evaluate")
    a.add_argument("dataset", choices=list(SETS))
    a.add_argument("method")
    args = p.parse_args()
    work = args.work.resolve()
    if args.action!="list":
        from scripts.assets import require
        require("inputs")
        if args.action=="check":require("traces")
    if args.action == "list":
        for ds in SETS:
            for name in methods(ds):
                print(ds, name, fit_for(name), FITS[fit_for(name)].get("parent", "-"))
    elif args.action == "check":
        check()
    elif args.action == "pilot":
        from scripts.reminder import generate

        out = work / "deepseek_dev"
        out.mkdir(exist_ok=False, parents=True)
        with owner_for(work, "DS-tuned", out) as owner:
            report = generate(owner, ARTIFACTS / "collection/deepseek_dev.jsonl.gz", out)
            atomic_json(out / "summary.json", report)
            print(report)
    elif args.action == "train":
        train(args.fit, work)
    else:
        evaluate(args.method, args.dataset, work)


if __name__ == "__main__":
    main()
