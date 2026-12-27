"""Small process-group and child-resource helpers for code evaluation."""

import math
import os
import signal
import time
from typing import Any, Callable, Optional

try:
    import resource
except ImportError:  # pragma: no cover - resource is POSIX-only
    resource = None


DEFAULT_MEMORY_LIMIT_BYTES = 2 * 1024 ** 3
DEFAULT_FILE_SIZE_LIMIT_BYTES = 8 * 1024 ** 2


def _set_limit(kind: int, soft: int, hard: int) -> None:
    if resource is None:
        return
    current_soft, current_hard = resource.getrlimit(kind)
    if current_hard != resource.RLIM_INFINITY:
        hard = min(hard, current_hard)
    soft = min(soft, hard)
    resource.setrlimit(kind, (soft, hard))


def child_resource_limits(
    timeout_seconds: float,
    memory_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES,
    file_size_bytes: int = DEFAULT_FILE_SIZE_LIMIT_BYTES,
) -> Callable[[], None]:
    """Return a child setup callback with POSIX-only resource limits."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if memory_bytes <= 0 or file_size_bytes <= 0:
        raise ValueError("resource limits must be positive")

    cpu_soft = max(1, int(math.ceil(timeout_seconds)) + 1)
    cpu_hard = cpu_soft + 1

    def setup() -> None:
        if resource is None:
            return
        _set_limit(resource.RLIMIT_CPU, cpu_soft, cpu_hard)
        if hasattr(resource, "RLIMIT_AS"):
            _set_limit(resource.RLIMIT_AS, memory_bytes, memory_bytes)
        _set_limit(resource.RLIMIT_FSIZE, file_size_bytes, file_size_bytes)
        _set_limit(resource.RLIMIT_CORE, 0, 0)

    return setup


def _signal_group(group_id: int, signum: signal.Signals) -> None:
    try:
        os.killpg(group_id, signum)
    except (OSError, ProcessLookupError):
        pass


def terminate_process_group(
    process: Any,
    group_id: Optional[int] = None,
    grace_seconds: float = 0.5,
) -> None:
    """Terminate a process group without masking the original failure."""
    if os.name != "posix":
        try:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=max(0.0, grace_seconds))
        except Exception:
            try:
                process.kill()
                process.wait()
            except Exception:
                pass
        return

    if group_id is None:
        try:
            group_id = os.getpgid(process.pid)
        except (OSError, ProcessLookupError, AttributeError):
            group_id = None
    if group_id is None:
        return

    grace = max(0.0, float(grace_seconds))
    _signal_group(group_id, signal.SIGTERM)
    deadline = time.monotonic() + grace
    try:
        process.wait(timeout=grace)
    except Exception:
        pass
    remaining = deadline - time.monotonic()
    if remaining > 0:
        time.sleep(remaining)
    _signal_group(group_id, signal.SIGKILL)
    try:
        process.wait(timeout=max(0.1, grace))
    except Exception:
        pass
