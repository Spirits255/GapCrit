"""Reduce the optional text archives to the numeric records needed for all tables."""
from collections import Counter
import gzip
import hashlib
import json
import re

from sources import ARTIFACTS, DATA, SETS, backbone


def lines(path):
    with (gzip.open(path) if path.suffix == ".gz" else path.open("rb")) as src:
        yield from map(json.loads, src)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write(target, rows):
    target.parent.mkdir(exist_ok=True, parents=True)
    with gzip.GzipFile(str(target), "wb", mtime=0) as f:
        for row in rows:
            f.write((json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n").encode())


def apps():
    for split, filename in (("adaptation", "apps1000"), ("test", "tasks")):
        for r in lines(ARTIFACTS / f"benchmarks/{filename}.jsonl.gz"):
            normalized = " ".join(r["prompt"].split("\n", 1)[1].casefold().split())
            yield dict(
                split=split,
                task_id=r["task_id"],
                difficulty=r.get("difficulty"),
                evaluation_mode=r["evaluation_mode"],
                statement_hash=digest(normalized),
                visible=len(r["base_input"]),
                extra=len(r["plus_input"]),
                reference=r.get("source_reference_present", True),
            )


def candidates():
    from scripts.initials import inputs

    for _, r in inputs():
        g = r["generation_metrics"]
        yield dict(
            task_id=r["task_id"],
            seed=r["seed"],
            split=r["adaptation_partition"],
            passed=r["base_outcome"]["ok"],
            code_hash=r["code_sha256"],
            input_tokens=g["input_tokens"],
            output_tokens=g["output_tokens"],
            generation_ms=g["duration_ms"],
            check_ms=r["base_outcome"]["duration_ms"],
        )


def api(response):
    u = response.get("usage") or {}
    return Counter(
        api_calls=response.get("physical_calls", 1),
        api_cached=u.get("prompt_tokens_details", {}).get("cached_tokens", 0),
        api_input=u.get("prompt_tokens", 0),
        api_output=u.get("completion_tokens", 0),
        api_total=u.get("total_tokens", 0),
        missing_usage=int(not u),
    )


def routing(states):
    for s in states.values():
        r = s["result"]
        local = Counter(checks=sum(v["suite"] == "base" for v in s["executions"].values()))
        for key, v in s["generations"].items():
            if key.startswith("local/"):
                g = v["generation"]
                local.update(local_calls=1, local_input=g["input_tokens"], local_output=g["output_tokens"])
        branches = {}
        for key, attempts in r.get("branches", {}).items():
            branches[key] = []
            for a in attempts:
                g = s["generations"][f"teacher/{key}/{a['seed']}"]["generation"]
                branches[key].append(
                    dict(
                        seed=a["seed"],
                        ok=a["score"]["ok"],
                        code_hash=digest(a["code"]),
                        input_tokens=g["input_tokens"],
                        output_tokens=g["output_tokens"],
                    )
                )
        yield dict(
            task_id=r["task_id"],
            split=s["split"],
            status=r["status"],
            label=r.get("label"),
            attempted_seeds=r["selection"]["attempted_seeds"],
            repair_rounds=r.get("local", {}).get("usage", {}).get("repair_rounds", 0),
            local=local,
            teacher=[api(a["response"]) for a in s.get("teacher_attempts", [])],
            branches=branches,
        )


def training(tok):
    from supervision import QwenChat

    chat = QwenChat(tok)

    def size(messages, generate):
        return len(
            chat.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=generate, return_dict=False
            )
        )

    for method in ("W0", "ctrl-sft", "ctrl-grpo-parent", "steer-sft", "steer-dpo", "cft", "rco"):
        for row in lines(ARTIFACTS / f"training/{method}/train.jsonl"):
            messages = row["messages"]
            pre = size(messages, True)
            if method == "rco":
                targets = row["feedbacks"]
            elif method == "steer-dpo":
                targets = [row["chosen"], row["rejected"]]
            else:
                targets = [row["target"]]
            lengths = [size(messages + [dict(role="assistant", content=t)], False) - pre for t in targets]
            meta = dict(method=method, task_id=row.get("task_id"), prompt=pre, targets=lengths)
            if method == "W0":
                meta.update(
                    weight=row["loss_weight"],
                    target_length=len(tok.encode(row["target"]).ids),
                    han=bool(re.search("[\u4e00-\u9fff]", row["target"])),
                )
            yield meta


def replay_collections():
    """Replay candidate selection, routing and teacher grading using recorded calls only."""
    from magents_eval.datasets import load_tasks
    from magents_paircoder.ct_baselines.config import MODEL_REVISION
    from magents_paircoder.native_edp_k4 import run_task
    from magents_paircoder.native_edp_k4_data import prepare_source
    from magents_paircoder.native_feedback_k4 import make_protocol

    def missing(*args):
        raise RuntimeError("Missing recorded collection response or test outcome")

    bank = {t.task_id: t for t in load_tasks(ARTIFACTS / "benchmarks/apps1000.jsonl.gz")}
    split, selections, _ = prepare_source(ARTIFACTS / "collection", MODEL_REVISION)
    assert split == json.loads((DATA / "collection/adaptation_split.json").read_bytes())
    assert set(bank) == set(selections)
    states = {}
    for schema in ("EDP", "ED", "DP"):
        run = run_task if schema == "EDP" else make_protocol(schema.lower()).run_task
        seen = set()
        for state in lines(ARTIFACTS / f"collection/{schema}.jsonl.gz"):
            expected = state["result"]
            task = expected["task_id"]
            assert state["status"] == "complete" and task not in seen
            assert task in split[state["split"]] and expected["selection"] == selections[task]
            # run_task replaces state["result"]. The fit consumed the serialized
            # checkpoint, where atomic_write_json sorted the target's field names.
            actual = run(bank[task], selections[task], None, missing, missing, state.copy())
            assert actual == expected, (schema, task)
            if actual["target"] is not None:
                assert sorted(actual["target"]) == list(expected["target"]), (schema, task)
            seen.add(task)
            if schema == "EDP":
                states[task] = state
        assert seen == set(bank)
        print(f"Replayed {len(seen)} {schema} collection records", flush=True)
    return states


def project(destination, training_output=None):
    from tokenizers import Tokenizer
    from supervision import verify
    from scripts.reminder import summarize
    from experiment import tasks

    tok = Tokenizer.from_file(str(ARTIFACTS / "tokenizer/tokenizer.json"))
    for ds, n in SETS.items():
        assert len(tasks(ds)[0]) == n
    states = replay_collections()
    verify(states, tok, training_output)
    checks = list(lines(ARTIFACTS / "collection/deepseek_dev.jsonl.gz"))
    assert summarize(checks) == json.loads((DATA / "collection/deepseek_dev.json").read_bytes())
    pilot = ({k: r[k] for k in ("task", "arm", "variant", "valid", "cap", "echo")} for r in checks)
    for name, rows in [
        ("apps", apps()),
        ("initials", candidates()),
        ("routing", routing(states)),
        ("training", training(tok)),
        ("reminders", pilot),
    ]:
        write(destination / (name + ".jsonl.gz"), rows)


def shared_initials(destination):
    """Save just the shared Coder generation and checks once per backbone and benchmark."""
    from sources import methods

    for ds in SETS:
        reference = {}
        for m in methods(ds):
            family = backbone(m)
            if family in reference:
                continue

            def cases():
                for s in lines(ARTIFACTS / f"trajectories/{ds}/{m}.jsonl.gz"):
                    r = s["result"]
                    yield dict(
                        result={k: r[k] for k in ("task_id", "inference_seed", "initial")},
                        generations=s["generations"][:1],
                    )

            write(destination / ds / (family + ".jsonl.gz"), cases())
            reference[family] = m
