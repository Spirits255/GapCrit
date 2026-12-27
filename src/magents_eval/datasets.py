from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from typing import Any, List, Tuple, Union


PathLike = Union[str, Path]


@dataclass(frozen=True)
class CodeTask:
    task_id: str
    prompt: str
    canonical_solution: str
    entry_point: str
    test: str
    base_input: Tuple[Any, ...] = ()
    plus_input: Tuple[Any, ...] = ()
    contract: str = ""
    evaluation_mode: str = "python"
    atol: float = 0.0
    oracle_base_output: Any = None
    oracle_plus_output: Any = None
    oracle_precompute_skipped: bool = False
    base_test_methods: Tuple[str, ...] = ()
    plus_test_methods: Tuple[str, ...] = ()

    @classmethod
    def from_record(cls, record: dict) -> "CodeTask":
        required = ("task_id", "prompt", "canonical_solution", "entry_point", "test")
        missing = [name for name in required if name not in record]
        if missing:
            raise ValueError("missing task fields: " + ", ".join(missing))
        return cls(
            task_id=record["task_id"],
            prompt=record["prompt"],
            canonical_solution=record["canonical_solution"],
            entry_point=record["entry_point"],
            test=record["test"],
            base_input=tuple(_decode_typed_value(record.get("base_input", ()))),
            plus_input=tuple(_decode_typed_value(record.get("plus_input", ()))),
            contract=record.get("contract", ""),
            evaluation_mode=record.get("evaluation_mode", "python"),
            atol=float(record.get("atol", 0.0)),
            oracle_base_output=(
                tuple(_decode_typed_value(record["oracle_base_output"]))
                if "oracle_base_output" in record
                else None
            ),
            oracle_plus_output=(
                tuple(_decode_typed_value(record["oracle_plus_output"]))
                if "oracle_plus_output" in record
                else None
            ),
            oracle_precompute_skipped=bool(record.get("oracle_precompute_skipped", False)),
            base_test_methods=tuple(record.get("base_test_methods", ())),
            plus_test_methods=tuple(record.get("plus_test_methods", ())),
        )


def load_tasks(path: PathLike) -> List[CodeTask]:
    """Load ordered code-generation tasks from a gzip-compressed JSONL file."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)

    tasks = []
    with gzip.open(source, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError("invalid JSON at line %d in %s" % (line_number, source)) from exc
            tasks.append(CodeTask.from_record(record))
    return tasks


def _decode_typed_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_decode_typed_value(item) for item in value]
    if isinstance(value, dict):
        marker = value.get("__magents_type__")
        if marker == "tuple":
            return tuple(_decode_typed_value(item) for item in value.get("items", ()))
        if marker == "complex":
            real, imaginary = value.get("items", (0.0, 0.0))
            return complex(real, imaginary)
        if marker == "set":
            return set(_decode_typed_value(item) for item in value.get("items", ()))
        if marker == "dict":
            return {
                _decode_typed_value(key): _decode_typed_value(item)
                for key, item in value.get("items", ())
            }
        return {key: _decode_typed_value(item) for key, item in value.items()}
    return value
