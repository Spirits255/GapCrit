from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Optional

from .datasets import CodeTask
from .process import terminate_process_group


DIAGNOSTIC_LIMIT = 64 * 1024
PROCESS_GROUP_GRACE_SECONDS = 0.5


@dataclass(frozen=True)
class EvaluationResult:
    task_id: str
    suite: str
    ok: bool
    passed_cases: int
    total_cases: int
    failure_type: Optional[str]
    message: str
    duration_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_CHILD_SCRIPT = r'''
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


DIAGNOSTIC_LIMIT = 64 * 1024


def _set_limit(resource_module, kind, soft, hard):
    try:
        _, current_hard = resource_module.getrlimit(kind)
        if current_hard != resource_module.RLIM_INFINITY:
            hard = min(hard, current_hard)
        soft = min(soft, hard)
        resource_module.setrlimit(kind, (soft, hard))
    except (OSError, ValueError):
        pass


def apply_resource_limits(timeout_seconds):
    try:
        import resource
    except ImportError:
        return
    cpu_soft = max(1, int(math.ceil(timeout_seconds)) + 1)
    _set_limit(resource, resource.RLIMIT_CPU, cpu_soft, cpu_soft + 1)
    if hasattr(resource, "RLIMIT_AS"):
        _set_limit(resource, resource.RLIMIT_AS, 2 * 1024 ** 3, 2 * 1024 ** 3)
    _set_limit(resource, resource.RLIMIT_FSIZE, 8 * 1024 ** 2, 8 * 1024 ** 2)
    _set_limit(resource, resource.RLIMIT_CORE, 0, 0)


class CappedTextBuffer:
    def __init__(self, limit=DIAGNOSTIC_LIMIT):
        self.limit = limit
        self.value = ""

    def write(self, text):
        text = str(text)
        self.value = (self.value + text)[-self.limit:]
        return len(text)

    def flush(self):
        pass

    def getvalue(self):
        return self.value


def load_namespace(source, prompt, entry_point, allow_solution_method=False):
    namespace = {"__name__": "__candidate__"}
    try:
        compiled_source = compile(source, "<candidate>", "exec")
    except Exception as direct_error:
        try:
            exec(compile(prompt + "\n" + source, "<candidate_with_prompt>", "exec"), namespace)
        except Exception:
            raise direct_error
    else:
        try:
            exec(compile(prompt, "<prompt>", "exec"), namespace)
        except Exception:
            namespace = {"__name__": "__candidate__"}
        exec(compiled_source, namespace)
    solution = namespace.get("Solution")
    if (
        allow_solution_method
        and isinstance(solution, type)
        and hasattr(solution, entry_point)
    ):
        return namespace
    if entry_point not in namespace:
        namespace = {"__name__": "__candidate__"}
        exec(compile(prompt + "\n" + source, "<candidate_with_prompt>", "exec"), namespace)
    return namespace


def same_value(left, right, atol):
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if isinstance(left, int) and isinstance(right, int):
            return left == right
        try:
            return math.isclose(float(left), float(right), rel_tol=1e-7, abs_tol=atol)
        except OverflowError:
            return left == right
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            same_value(a, b, atol) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            same_value(left[key], right[key], atol) for key in left
        )
    return left == right


def apps_json_value(value):
    if isinstance(value, dict):
        return {str(key): apps_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [apps_json_value(item) for item in value]
    return value


def apps_same_value(left, right, atol):
    left = apps_json_value(left)
    right = apps_json_value(right)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            apps_same_value(a, b, atol) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            apps_same_value(left[key], right[key], atol) for key in left
        )
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        try:
            return math.isclose(float(left), float(right), rel_tol=1e-7, abs_tol=atol)
        except OverflowError:
            return left == right
    return left == right


def normalize_stdio_output(value):
    value = str(value).replace("\\r\\n", "\\n").replace("\\r", "\\n")
    lines = [line.rstrip() for line in value.split("\\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\\n".join(lines)


def read_tail(handle, limit=DIAGNOSTIC_LIMIT):
    handle.seek(0, 2)
    end = handle.tell()
    handle.seek(max(0, end - limit))
    return handle.read()


def codecontests_outputs_match(actual, expected):
    # DeepMind execution/tester_sandboxer.cc: SplitAndLowercase/ValuesMatch.
    left = re.split(r"[ \n\t\r\v]+", actual.strip(" \n\t\r\v").lower())
    right = re.split(r"[ \n\t\r\v]+", expected.strip(" \n\t\r\v").lower())
    left = [token for token in left if token]
    right = [token for token in right if token]
    if left == right:
        return True
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        try:
            ad, bd = float(a), float(b)
        except ValueError:
            if a != b:
                return False
        else:
            if not abs(ad - bd) < 1e-5:
                return False
    return True


def apps_numeric_outputs_match(actual, expected):
    # Explicit local protocol: preserve labels/order and exact integer answers,
    # but accept finite decimal/scientific outputs within1e-6 absolute/relative.
    from decimal import Decimal, InvalidOperation
    left, right = str(actual).split(), str(expected).split()
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        try:
            ad, bd = Decimal(a), Decimal(b)
        except InvalidOperation:
            if a != b:
                return False
            continue
        if not ad.is_finite() or not bd.is_finite():
            return False
        numeric = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
        if not re.fullmatch(numeric, a) or not re.fullmatch(numeric, b):
            return False
        if re.fullmatch(r"[+-]?[0-9]+", b):
            if ad != bd:
                return False
        else:
            af, bf = float(ad), float(bd)
            if not math.isfinite(af) or not math.isfinite(bf):
                return False
            if not math.isclose(af, bf, rel_tol=1e-6, abs_tol=1e-6):
                return False
    return True


def run_stdio_case(candidate_path, input_text, expected_text, timeout_seconds,
                   codecontests=False, apps_numeric=False):
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stdin, tempfile.TemporaryFile(
        mode="w+t", encoding="utf-8"
    ) as stdout, tempfile.TemporaryFile(
        mode="w+t", encoding="utf-8"
    ) as stderr:
        if codecontests:
            stdin.write(str(input_text))
            stdin.seek(0)
        process = subprocess.Popen(
            [sys.executable, "-I"]
            + (["-X", "int_max_str_digits=0"] if sys.version_info >= (3, 11) else [])
            + [str(candidate_path)],
            stdin=stdin if codecontests else subprocess.PIPE,
            stdout=stdout,
            stderr=stderr,
            text=True,
            close_fds=True,
        )
        try:
            process.communicate(input=None if codecontests else str(input_text), timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            return result(False, 0, 1, "timeout", "stdio case exceeded timeout")
        if codecontests:
            stdout.seek(0)
            stdout_text = stdout.read(8 * 1024 ** 2 + 1)
        else:
            stdout_text = read_tail(stdout)
        stderr_text = read_tail(stderr)
    if process.returncode != 0:
        return result(
            False,
            0,
            1,
            "runtime_error",
            (stderr_text or "candidate exited with code %d" % process.returncode)[-4000:],
        )
    matches = (
        codecontests_outputs_match(stdout_text, str(expected_text))
        if codecontests else
        (apps_numeric_outputs_match(stdout_text, str(expected_text)) if apps_numeric else
         normalize_stdio_output(stdout_text) == normalize_stdio_output(expected_text))
    )
    if not matches:
        return result(False, 0, 1, "wrong_answer", "stdio output mismatch")
    return result(True, 1, 1)


def mbpp_special_match(entry_point, expected, actual, args, atol):
    if entry_point == "are_equivalent":
        return True
    if entry_point == "sum_div":
        return same_value(expected, actual, atol) or actual == 0
    if entry_point == "surface_Area":
        base_edge, height = args
        slant_height = math.sqrt((base_edge / 2) ** 2 + height ** 2)
        reference = round(base_edge ** 2 + 4 * (base_edge * slant_height) / 2)
        return same_value(expected, actual, atol) or abs(actual - reference) <= atol
    if entry_point == "digit_distance_nums":
        left_text, right_text = str(args[0]), str(args[1])
        width = max(len(left_text), len(right_text))
        left_text = left_text.zfill(width)
        right_text = right_text.zfill(width)
        reference = sum(
            abs(int(left) - int(right))
            for left, right in zip(left_text, right_text)
        )
        return same_value(expected, actual, atol) or actual == reference
    if entry_point in {
        "similar_elements",
        "find_char_long",
        "common_in_nested_lists",
        "extract_singly",
        "larg_nnum",
        "intersection_array",
        "find_dissimilar",
        "Diff",
    }:
        return set(actual) == set(expected)
    if entry_point in {"check_str", "text_match_three", "text_starta_endb"}:
        expected_exists = expected if isinstance(expected, bool) else expected is not None
        return (actual is not None) == expected_exists
    return same_value(expected, actual, atol)


def result(ok, passed, total, failure_type=None, message=""):
    return {
        "ok": bool(ok),
        "passed_cases": int(passed),
        "total_cases": int(total),
        "failure_type": failure_type,
        "message": str(message)[:4000],
    }


def decode_runtime_value(value):
    if isinstance(value, list):
        return [decode_runtime_value(item) for item in value]
    if isinstance(value, dict):
        marker = value.get("__magents_type__")
        if marker == "tuple":
            return tuple(decode_runtime_value(item) for item in value.get("items", ()))
        if marker == "complex":
            real, imaginary = value.get("items", (0.0, 0.0))
            return complex(real, imaginary)
        if marker == "set":
            return set(decode_runtime_value(item) for item in value.get("items", ()))
        if marker == "dict":
            return {
                decode_runtime_value(key): decode_runtime_value(item)
                for key, item in value.get("items", ())
            }
        return {key: decode_runtime_value(item) for key, item in value.items()}
    return value


payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
candidate_source = Path(sys.argv[2]).read_text(encoding="utf-8")
suite = payload["suite"]
prompt = payload["prompt"]
entry_point = payload["entry_point"]
evaluation_mode = payload.get("evaluation_mode", "python")
payload["base_input"] = decode_runtime_value(payload["base_input"])
payload["plus_input"] = decode_runtime_value(payload["plus_input"])
if payload.get("oracle_base_output") is not None:
    payload["oracle_base_output"] = decode_runtime_value(payload["oracle_base_output"])
if payload.get("oracle_plus_output") is not None:
    payload["oracle_plus_output"] = decode_runtime_value(payload["oracle_plus_output"])
if evaluation_mode == "codecontests_stdio":
    total_cases = len(payload["base_input"])
    if suite == "plus":
        total_cases += len(payload["plus_input"])
elif evaluation_mode == "unittest_split":
    total_cases = len(payload["base_test_methods"])
    if suite == "plus":
        total_cases += len(payload["plus_test_methods"])
else:
    total_cases = 1 if suite == "base" else len(payload["base_input"]) + len(payload["plus_input"])
timeout_seconds = float(payload.get("timeout_seconds", 5.0))
apply_resource_limits(
    timeout_seconds * max(1, total_cases)
    if evaluation_mode == "codecontests_stdio" else timeout_seconds
)

captured_out = CappedTextBuffer()
captured_err = CappedTextBuffer()
try:
    if evaluation_mode in ("apps_stdio", "codecontests_stdio", "lcb_functional"):
        inputs = payload["base_input"] if suite == "base" else payload["base_input"] + payload["plus_input"]
        if suite == "base":
            outputs = payload.get("oracle_base_output")
        else:
            outputs = (payload.get("oracle_base_output") or ()) + (payload.get("oracle_plus_output") or ())
        if not isinstance(outputs, (list, tuple)) or len(outputs) != len(inputs):
            outcome = result(False, 0, len(inputs), "oracle_unavailable", "stdio oracle/input count mismatch")
        else:
            if evaluation_mode == "lcb_functional":
                with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err):
                    namespace = load_namespace(
                        candidate_source,
                        prompt,
                        entry_point,
                        allow_solution_method=True,
                    )
                    solution = namespace.get("Solution")
                    target = solution() if solution is not None else namespace[entry_point]
                    passed = 0
                    for index, (raw_input, expected) in enumerate(zip(inputs, outputs)):
                        lines = raw_input.splitlines()
                        if lines and lines[-1] == "":
                            lines.pop()
                        args = []
                        for line in lines:
                            try:
                                args.append(json.loads(line))
                            except Exception:
                                args.append(line)
                        actual = (
                            getattr(target, entry_point)(*copy.deepcopy(args))
                            if solution is not None
                            else target(*copy.deepcopy(args))
                        )
                        try:
                            expected_value = json.loads(expected)
                        except Exception:
                            expected_value = expected
                        if not same_value(expected_value, actual, payload["atol"]):
                            outcome = result(
                                False,
                                passed,
                                len(inputs),
                                "wrong_answer",
                                "functional input index %d" % index,
                            )
                            break
                        passed += 1
                    else:
                        outcome = result(True, passed, len(inputs))
            else:
                passed = 0
                for raw_input, expected in zip(inputs, outputs):
                    case = run_stdio_case(
                        Path(sys.argv[2]), raw_input, expected, timeout_seconds,
                        codecontests=evaluation_mode == "codecontests_stdio",
                        apps_numeric=(evaluation_mode == "apps_stdio" and payload.get("apps_stdio_float_tolerance", False)),
                    )
                    if not case["ok"]:
                        outcome = result(False, passed, len(inputs), case.get("failure_type"), case.get("message", ""))
                        break
                    passed += 1
                else:
                    outcome = result(True, passed, len(inputs))
    elif evaluation_mode == "unittest_split":
        with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err):
            namespace = load_namespace(candidate_source, prompt, entry_point)
            exec(compile(payload["test"], "<tests>", "exec"), namespace)
            method_names = list(payload["base_test_methods"])
            if suite == "plus":
                method_names += list(payload["plus_test_methods"])
            tests = unittest.TestSuite()
            for method_spec in method_names:
                class_name, method_name = method_spec.rsplit(".", 1)
                tests.addTest(namespace[class_name](method_name))
            stream = io.StringIO()
            report = unittest.TextTestRunner(stream=stream, verbosity=0).run(tests)
            failures = len(report.failures)
            errors = len(report.errors)
            # A single unittest can contribute both a failure and a teardown
            # error, so count distinct failed tests instead of result entries.
            failed_test_ids = {
                test_case.id() for test_case, _traceback in report.failures + report.errors
            }
            passed = max(0, report.testsRun - len(failed_test_ids))
            if report.wasSuccessful():
                outcome = result(True, passed, len(method_names))
            else:
                failure_type = "assertion_error" if failures else "runtime_error"
                outcome = result(
                    False, passed, len(method_names), failure_type, stream.getvalue()
                )
    else:
        with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err):
            candidate = load_namespace(candidate_source, prompt, entry_point)
            if suite == "base":
                tests = dict(candidate)
                exec(compile(payload["test"], "<tests>", "exec"), tests)
                tests["check"](candidate[entry_point])
                outcome = result(True, 1, 1)
            elif suite == "plus":
                inputs = payload["base_input"] + payload["plus_input"]
                precomputed = payload.get("oracle_plus_output")
                if precomputed is None:
                    oracle = load_namespace(
                        prompt + "\n" + payload["canonical_solution"], prompt, entry_point
                    )
                    expected_values = [
                        oracle[entry_point](*copy.deepcopy(raw_args if isinstance(raw_args, (list, tuple)) else [raw_args]))
                        for raw_args in inputs
                    ]
                else:
                    base_precomputed = payload.get("oracle_base_output")
                    if base_precomputed is None:
                        base_precomputed = ()
                    expected_values = base_precomputed + precomputed
                passed = 0
                for index, raw_args in enumerate(inputs):
                    args = raw_args if isinstance(raw_args, (list, tuple)) else [raw_args]
                    expected = expected_values[index]
                    actual = candidate[entry_point](*copy.deepcopy(args))
                    if evaluation_mode == "apps_json":
                        matches = apps_same_value(expected, actual, payload["atol"])
                    else:
                        matches = mbpp_special_match(
                            entry_point, expected, actual, args, payload["atol"]
                        )
                    if not matches:
                        outcome = result(False, passed, len(inputs), "wrong_answer", "plus input index %d" % index)
                        break
                    passed += 1
                else:
                    outcome = result(True, passed, len(inputs))
            else:
                outcome = result(False, 0, 0, "invalid_suite", suite)
except AssertionError as exc:
    outcome = result(False, 0, total_cases, "assertion_error", exc)
except KeyError as exc:
    outcome = result(False, 0, total_cases, "missing_entry_point", exc)
except Exception as exc:
    outcome = result(False, 0, total_cases, "runtime_error", "%s: %s" % (type(exc).__name__, exc))

outcome["stdout"] = captured_out.getvalue()[-2000:]
outcome["stderr"] = captured_err.getvalue()[-2000:]
print(json.dumps(outcome, ensure_ascii=True))
'''


def _encode_runtime_value(value):
    if isinstance(value, tuple):
        return {
            "__magents_type__": "tuple",
            "items": [_encode_runtime_value(item) for item in value],
        }
    if isinstance(value, complex):
        return {
            "__magents_type__": "complex",
            "items": [value.real, value.imag],
        }
    if isinstance(value, set):
        return {
            "__magents_type__": "set",
            "items": [_encode_runtime_value(item) for item in sorted(value, key=repr)],
        }
    if isinstance(value, list):
        return [_encode_runtime_value(item) for item in value]
    if isinstance(value, dict):
        if all(isinstance(key, str) for key in value):
            return {key: _encode_runtime_value(item) for key, item in value.items()}
        return {
            "__magents_type__": "dict",
            "items": [
                [_encode_runtime_value(key), _encode_runtime_value(item)]
                for key, item in value.items()
            ],
        }
    return value


def _read_binary_tail(handle, limit=DIAGNOSTIC_LIMIT):
    handle.seek(0, 2)
    end = handle.tell()
    handle.seek(max(0, end - limit))
    return handle.read().decode("utf-8", errors="replace")


def evaluate_task(
    task: CodeTask,
    candidate: str,
    suite: str = "base",
    timeout_seconds: float = 5.0,
    apps_stdio_float_tolerance: bool = False,
) -> EvaluationResult:
    """Evaluate one candidate in a short-lived Python subprocess."""
    if suite not in ("base", "plus"):
        raise ValueError("suite must be 'base' or 'plus'")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if type(apps_stdio_float_tolerance) is not bool:
        raise ValueError("apps_stdio_float_tolerance must be boolean")
    if task.evaluation_mode == "codecontests_stdio":
        expected_total = len(task.base_input)
        if suite == "plus":
            expected_total += len(task.plus_input)
    elif task.evaluation_mode == "unittest_split":
        expected_total = len(task.base_test_methods)
        if suite == "plus":
            expected_total += len(task.plus_test_methods)
    else:
        expected_total = 1 if suite == "base" else len(task.base_input) + len(task.plus_input)
    if suite == "plus" and task.oracle_precompute_skipped:
        return EvaluationResult(
            task_id=task.task_id,
            suite=suite,
            ok=False,
            passed_cases=0,
            total_cases=expected_total,
            failure_type="oracle_unavailable",
            message="canonical oracle output was skipped because it exceeds the storage budget",
            duration_ms=0.0,
        )

    payload = {
        "suite": suite,
        "prompt": task.prompt,
        "canonical_solution": task.canonical_solution,
        "entry_point": task.entry_point,
        "test": task.test,
        "evaluation_mode": task.evaluation_mode,
        "base_input": _encode_runtime_value(task.base_input),
        "plus_input": _encode_runtime_value(task.plus_input),
        "atol": task.atol,
        "oracle_base_output": (
            _encode_runtime_value(task.oracle_base_output)
            if task.oracle_base_output is not None
            else None
        ),
        "oracle_plus_output": (
            _encode_runtime_value(task.oracle_plus_output)
            if task.oracle_plus_output is not None
            else None
        ),
        "base_test_methods": list(task.base_test_methods),
        "plus_test_methods": list(task.plus_test_methods),
        "timeout_seconds": timeout_seconds,
        "apps_stdio_float_tolerance": apps_stdio_float_tolerance,
    }
    suite_timeout_seconds = (
        (timeout_seconds + 0.1) * max(1, expected_total) + 1
        if task.evaluation_mode == "codecontests_stdio" else timeout_seconds
    )
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="magents_eval_") as directory:
        root = Path(directory)
        payload_path = root / "payload.json"
        candidate_path = root / "candidate.py"
        payload_path.write_text(json.dumps(payload), encoding="utf-8")
        candidate_path.write_text(candidate, encoding="utf-8")
        outer_process = None
        timed_out = False
        returncode = None
        stdout_text = ""
        stderr_text = ""
        with tempfile.TemporaryFile(mode="w+b") as stdout, tempfile.TemporaryFile(
            mode="w+b"
        ) as stderr:
            try:
                outer_process = subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        *(["-X", "int_max_str_digits=0"] if sys.version_info >= (3, 11) else []),
                        "-c",
                        _CHILD_SCRIPT,
                        str(payload_path),
                        str(candidate_path),
                    ],
                    cwd=root,
                    stdout=stdout,
                    stderr=stderr,
                    start_new_session=(os.name == "posix"),
                    close_fds=True,
                )
                try:
                    returncode = outer_process.wait(timeout=suite_timeout_seconds)
                except subprocess.TimeoutExpired:
                    timed_out = True
            finally:
                if outer_process is not None:
                    terminate_process_group(
                        outer_process,
                        group_id=outer_process.pid if os.name == "posix" else None,
                        grace_seconds=(
                            PROCESS_GROUP_GRACE_SECONDS if timed_out else 0.0
                        ),
                    )
                stdout_text = _read_binary_tail(stdout)
                stderr_text = _read_binary_tail(stderr)
        if timed_out:
            return EvaluationResult(
                task_id=task.task_id,
                suite=suite,
                ok=False,
                passed_cases=0,
                total_cases=expected_total,
                failure_type="timeout",
                message="execution exceeded %.3f seconds" % timeout_seconds,
                duration_ms=(time.perf_counter() - started) * 1000,
            )

    try:
        output = json.loads(stdout_text.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        output = {
            "ok": False,
            "passed_cases": 0,
            "total_cases": expected_total,
            "failure_type": "runner_error",
            "message": (stderr_text or stdout_text)[-4000:],
        }
    if returncode != 0 and output.get("ok"):
        output.update(
            ok=False,
            failure_type="runner_error",
            message=stderr_text[-4000:],
        )
    return EvaluationResult(
        task_id=task.task_id,
        suite=suite,
        ok=bool(output.get("ok")),
        passed_cases=int(output.get("passed_cases", 0)),
        total_cases=int(output.get("total_cases", 0)),
        failure_type=output.get("failure_type"),
        message=output.get("message", ""),
        duration_ms=(time.perf_counter() - started) * 1000,
    )
