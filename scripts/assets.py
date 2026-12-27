"""Install or check the optional GapCrit archives against the public manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "artifacts"
BUNDLES = json.loads((ROOT / "config/assets.json").read_text())


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(*groups, verify=False):
    for group in groups:
        spec = BUNDLES[group]
        for rel, digest in spec["files"].items():
            p = STORE / rel
            if not p.is_file():
                raise SystemExit(
                    f"Missing artifacts/{rel}. Run python3 scripts/assets.py install /path/to/{spec['file']}"
                )
            if verify and sha256(p) != digest:
                raise SystemExit(f"Content mismatch for {p}")


def install(path):
    if not path.is_file():
        raise SystemExit(f"Archive not found: {path}")
    digest = sha256(path)
    group = next((k for k, v in BUNDLES.items() if v["sha256"] == digest), None)
    if group is None:
        raise SystemExit(f"Unknown archive or SHA-256 mismatch: {path}")
    files = BUNDLES[group]["files"]
    if STORE.is_symlink():
        raise SystemExit(f"Expected a local directory at {STORE}")
    STORE.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=STORE) as temp, zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(files):
            raise SystemExit("Archive file list differs from manifest")
        pending = []
        for rel, expected in files.items():
            target = STORE / rel
            if STORE not in target.resolve().parents or target.is_symlink():
                raise SystemExit(f"Invalid destination for {rel}")
            if target.exists():
                if not target.is_file() or sha256(target) != expected:
                    raise SystemExit(f"Refusing to overwrite a different file at {target}")
                continue
            staged = Path(temp) / rel
            staged.parent.mkdir(exist_ok=True, parents=True)
            with archive.open(rel) as f, staged.open("xb") as out:
                shutil.copyfileobj(f, out)
            if sha256(staged) != expected:
                raise SystemExit(f"Content mismatch for {rel}")
            pending.append((staged, target))
        for staged, target in pending:
            target.parent.mkdir(exist_ok=True, parents=True)
            staged.rename(target)
    print(f"{group}: checked {len(files)} files, installed {len(pending)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    actions.add_parser("install").add_argument("archives", type=Path, nargs="+")
    actions.add_parser("check").add_argument("groups", choices=sorted(BUNDLES), nargs="+")
    args = p.parse_args()
    if args.action == "install":
        for path in args.archives:
            install(path)
    elif args.action == "check":
        require(*args.groups, verify=True)
        print("All requested assets passed SHA-256 verification")
    else:
        for spec in BUNDLES.values():
            print(spec["file"], spec["bytes"], spec["sha256"])


if __name__ == "__main__":
    main()
