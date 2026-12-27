"""Atomic, locked request replay. A failed call is never relabelled as evidence."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import threading


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w') as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


@contextmanager
def exclusive_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class RequestMismatch(ValueError):
    pass


class DurableStore:
    def __init__(self, path, identity=None):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.key_locks = {}
        self.data = json.loads(self.path.read_text()) if self.path.exists() else dict(requests={}, errors=[])
        if identity is not None:
            if self.data.get('identity', identity) != identity:
                raise RequestMismatch('state identity changed')
            self.data['identity'] = identity

    def save(self):
        with self.lock:
            atomic_json(self.path, self.data)

    def get_or_create(self, key, request, produce):
        with self.lock:
            key_lock = self.key_locks.setdefault(key, threading.RLock())
        with key_lock:
            return self._get_or_create(key, request, produce)

    def _get_or_create(self, key, request, produce):
        request_hash = digest(request)
        previous = self.data['requests'].get(key)
        if previous is not None:
            if previous['request_hash'] != request_hash or previous['request'] != request:
                raise RequestMismatch('saved request changed: ' + key)
            return previous['response']
        started = time.time()
        try:
            response = produce()
            # Validate serializability before modifying the durable state.
            digest(response)
        except Exception as exc:
            with self.lock:
                self.data['errors'].append(dict(key=key, error_type=type(exc).__name__, at=time.time()))
                self.save()
            raise
        with self.lock:
            self.data['requests'][key] = dict(request=request, request_hash=request_hash,
                                             response=response, started=started, ended=time.time())
            self.save()
        return response
