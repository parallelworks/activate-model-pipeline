#!/usr/bin/env python3
"""Check of a served file and its engine build against a config under configs/served/.

Checks, in order:

  1. the file has the name in served.file
  2. a fresh SHA-256 of the file equals served.sha256
  3. with --engine: the digest of the directory that holds the engine executable equals
     served.engine_sha256. The digest covers every file in that directory, since a llama.cpp
     build keeps most of its code in the shared libraries beside the executable. A config
     without served.engine_sha256 does not pin a build, and the digest is printed for the record.

Exit codes: 0 every check passed, 2 usage, 6 a check failed.

Usage: python -I scripts/check_served.py configs/served/<model>.json --file <file> [--engine <executable>]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import dir_manifest, manifest_digest, sha256_file  # noqa: E402


def engine_digest(executable) -> str:
    """One hash for an engine build: the manifest digest of the executable's directory."""
    return manifest_digest(dir_manifest(Path(executable).resolve().parent))


def check(served: dict, file, engine=None) -> list:
    """The checks as (name, passed or None for a note, detail) rows."""
    file = Path(file)
    rows = [("file name is the one the config names", file.name == served["file"], f"{file.name}, config {served['file']}")]
    got = sha256_file(file)
    rows.append(("file hash equals the config's", got == served["sha256"], got if got == served["sha256"]
                 else f"{got}, config {served['sha256']}"))
    if engine:
        got, pinned = engine_digest(engine), served.get("engine_sha256")
        if pinned:
            rows.append(("engine build digest equals the config's", got == pinned, got if got == pinned else f"{got}, config {pinned}"))
        else:
            rows.append(("engine build is not pinned in the config", None, got))
    return rows


def main():
    ap = argparse.ArgumentParser(description="Check a served file and its engine build against a served config.")
    ap.add_argument("config")
    ap.add_argument("--file", required=True, help="the model file the engine is to load")
    ap.add_argument("--engine", help="the engine executable")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    if "served" not in cfg:
        print(f"{a.config} has no served block")
        sys.exit(2)
    for path in filter(None, (a.file, a.engine)):
        if not Path(path).is_file():
            print(f"not a file: {path}")
            sys.exit(2)
    rows = check(cfg["served"], a.file, a.engine)
    for name, ok, detail in rows:
        print(f"  {'note' if ok is None else 'pass' if ok else 'FAIL'}  {name}: {detail}")
    if any(ok is False for _, ok, _ in rows):
        sys.exit(6)


if __name__ == "__main__":
    main()
