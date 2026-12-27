"""Reconstruct supervised Reviewer records from the three collections."""
from collections import Counter
import gzip
import json
import random
from jinja2 import Environment

from sources import ARTIFACTS, ROOT, DATA, DROPS, FIELDS, TIERS
from magents_paircoder.native_edp_k4_data import compact_row
from magents_paircoder.native_feedback_k4_data import make_data_protocol
from magents_paircoder.native_edp_weights import normalized_weights, reweight_rows
from magents_paircoder.native_edp_matched_fields import messages, fields
from magents_paircoder.native_edp_output import output_messages, _label_proof




class QwenChat:
    """Use the frozen chat template and Rust tokenizer without loading model weights."""

    def __init__(self, tok):
        self.tok = tok
        cfg = json.loads((ARTIFACTS / "tokenizer/tokenizer_config.json").read_bytes())
        self.template = Environment(trim_blocks=True, lstrip_blocks=True).from_string(cfg["chat_template"])

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        assert tokenize and not return_dict
        text = self.template.render(messages=messages, add_generation_prompt=add_generation_prompt)
        return self.tok.encode(text, add_special_tokens=False).ids


def collect(name, states, split, chat):
    compact = compact_row if name == "EDP" else make_data_protocol(name.lower()).compact_row
    rows = []
    audit = []
    for task, s in sorted(states.items()):
        r = s["result"]
        if s["split"] != split or r["target"] is None:
            continue
        row = dict(
            messages=r["training_messages"],
            target=json.dumps(r["target"], ensure_ascii=False, separators=(",", ":")),
            loss_weight=r["loss_weight"],
        )
        row, _ = compact(row, chat)
        rows.append(row)
        audit.append(dict(task_id=task, label=r["label"], line=len(rows), loss_weight=r["loss_weight"]))
    assert audit == json.loads((DATA / f"collection/{name}_{split}.json").read_bytes()), (name, split)
    return rows, audit


def derive(data, tok):
    chat = QwenChat(tok)
    weights = json.loads((ROOT / "config/weights.json").read_bytes())
    lookup = {"W6": "W0", "W0": "W1", "W9": "W2", "W4": "W3"}
    for split in ("train", "dev"):
        base, audit = collect("EDP", data, split, chat)
        if split == "train":
            counts = Counter(a["label"] for a in audit)
        samples = {}
        for w, ratios in weights.items():
            samples[lookup.get(w, "dev-" + w)] = reweight_rows(
                base, audit, normalized_weights(counts, ratios)
            )
        assert base == samples["W1"]
        main = samples["W0"]
        samples["deepseek"] = main
        donors = list(range(len(main)))
        if split == "train":
            random.Random(20261118).shuffle(donors)
        samples["W4"] = [dict(r, loss_weight=main[j]["loss_weight"]) for r, j in zip(main, donors)]
        for name, tier in zip(DROPS, TIERS):
            samples[name] = [r for r, a in zip(main, audit) if split == "dev" or a["label"] != tier]
        for name in FIELDS:

            def project(row):
                target = json.loads(row["target"])
                return dict(
                    row,
                    messages=messages(row["messages"][1]["content"], name),
                    target=json.dumps(
                        {k: target[k] for k in fields(name)}, ensure_ascii=False, separators=(",", ":")
                    ),
                )

            samples[name] = [project(row) for row in main]
        samples["output"] = []
        for row, a in zip(main, audit):
            task = a["task_id"]
            label, _, _ = _label_proof(data[task], json.loads(row["target"]), task)
            samples["output"].append(
                dict(
                    row,
                    messages=output_messages(row["messages"][1]["content"]),
                    target=row["target"][:-1] + ',"output":%d}' % label,
                )
            )
        for k, v in samples.items():
            yield k, split, v
    for name in ("ED", "DP"):
        with gzip.open(ARTIFACTS / f"collection/{name}.jsonl.gz") as f:
            states = {s["result"]["task_id"]: s for s in map(json.loads, f)}
        assert set(states) == set(data)
        for split in ("train", "dev"):
            rows, _ = collect(name, states, split, chat)
            yield "native-" + name.lower(), split, rows


def verify(data, tok, destination=None):
    for name, split, rows in derive(data, tok):
        rel = f"{name}/{split}.jsonl"
        expected = list(map(json.loads, (ARTIFACTS / "training" / rel).read_text().splitlines()))
        assert rows == expected, (name, split, len(rows), len(expected))
        if destination:
            target = destination / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("w", encoding="utf8") as f:
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=f)
