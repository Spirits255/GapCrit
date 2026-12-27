"""Check the frozen APPS initial pool or regenerate it with the original sampling settings."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from magents_eval.datasets import load_tasks
from magents_eval.evaluator import evaluate_task
from magents_paircoder.backend import LocalTransformersBackend, SamplingSettings, extract_candidate
from magents_paircoder.ct_baselines.config import DATASET, MODEL, MODEL_REVISION, SOURCE
from magents_paircoder.training import normalized_code_hash


def inputs():
    tasks = {t.task_id: t for t in load_tasks(DATASET)}
    seen = set()
    with (SOURCE / "candidates.jsonl").open() as f:
        for row in map(json.loads, f):
            key = (row["task_id"], row["seed"])
            assert key not in seen and key[1] in range(4)
            seen.add(key)
            task = tasks[key[0]]
            prompt = json.dumps(row["prompt"], ensure_ascii=True, separators=(",", ":"), sort_keys=True)
            assert hashlib.sha256(prompt.encode()).hexdigest() == row["prompt_sha256"]
            assert row["model_revision"] == MODEL_REVISION
            assert row["code"] == extract_candidate(row["raw_generation_text"], task.entry_point)
            assert row["code_sha256"] == normalized_code_hash(row["code"])
            yield task, row
    assert len(tasks) == 1000 and len(seen) == 4000


def generate(folder):
    folder.mkdir(parents=True, exist_ok=False)
    model = LocalTransformersBackend(str(MODEL), require_cuda=True)
    (folder / "adaptation_split.json").write_bytes((SOURCE / "adaptation_split.json").read_bytes())
    with (folder / "candidates.jsonl").open("w", encoding="utf8") as out:
        for task, row in inputs():
            gen = model.generate(row["prompt"], "driver", 512, SamplingSettings(row["seed"]))
            code = extract_candidate(gen.raw_text, task.entry_point)
            if not code.strip():
                raise ValueError("Empty candidate for " + task.task_id)
            score = evaluate_task(task, code, "base", 5.0)
            if score.failure_type in ("runner_error", "oracle_unavailable", "invalid_suite"):
                raise RuntimeError(score.message)
            result = {
                k: row[k]
                for k in (
                    "task_id",
                    "seed",
                    "prompt",
                    "prompt_sha256",
                    "adaptation_partition",
                    "model_revision",
                )
            }
            result.update(
                status="completed",
                error="",
                generation_attempt=1,
                raw_generation_text=gen.raw_text,
                code=code,
                code_sha256=normalized_code_hash(code),
                base_outcome=score.to_dict(),
                generation_metrics=dict(
                    input_tokens=gen.input_tokens,
                    output_tokens=gen.output_tokens,
                    duration_ms=gen.duration_ms,
                ),
            )
            print(json.dumps(result, ensure_ascii=False), file=out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generate", type=Path, help="Write a new pool in a separate, unused directory")
    a = p.parse_args()
    if a.generate:
        generate(a.generate)
    else:
        print("Verified", sum(1 for _ in inputs()), "APPS candidates")
