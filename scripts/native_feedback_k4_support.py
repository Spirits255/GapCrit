"""CPU-only integrity helpers for the independent native ED/DP pipeline."""
import inspect
import json
from pathlib import Path
from types import FunctionType

from magents_paircoder.adapters import sha256_file
from magents_paircoder.protocol import atomic_write_json
from magents_paircoder.native_edp_weights import seal_artifacts, verify_artifacts

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'work/collection/native'


def adapt(fn, namespace, replacements, filename):
    """Fail closed if the frozen function changed rather than patching loosely."""
    source = inspect.getsource(fn)
    for before, after in replacements.items():
        if source.count(before) != 1:
            raise ValueError('frozen adaptation guard changed: ' + before)
        source = source.replace(before, after)
    exec(compile(source, filename, 'exec'), namespace)
    return namespace[fn.__name__]


def bind(fn, namespace):
    result = FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)
    result.__kwdefaults__ = fn.__kwdefaults__
    return result


def read(path):
    return json.loads(Path(path).read_text())


def check_sources(protocol):
    for key in ('source_sha256', 'input_sha256'):
        for name, digest in protocol.get(key, {}).items():
            path = Path(name) if Path(name).is_absolute() else ROOT / name
            if sha256_file(path) != digest:
                raise ValueError('frozen source/input changed: ' + name)


def seal_manifest(path, files):
    """Seal outputs once; resuming a complete stage must verify its first seal."""
    path = Path(path)
    value = read(path)
    if value.get('artifact_sha256'):
        verify_artifacts(dict(value, status='completed'))
        return value
    value['artifact_sha256'] = seal_artifacts([Path(f) for f in files if Path(f).is_file() and Path(f) != path])
    if not value['artifact_sha256']:
        raise ValueError('cannot seal an empty stage')
    atomic_write_json(path, value)
    return value


def option_path(argv, option, default):
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(option, type=Path, default=default)
    return getattr(parser.parse_known_args(argv)[0], option[2:].replace('-', '_')).resolve()
