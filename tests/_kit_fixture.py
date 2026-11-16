"""A small source tree for the handoff kit tests: a repository at a commit, an accepted intake
record, weights, a guard model, datasets and one image file. Sizes are a few kilobytes."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

REV, GUARD_REV, DATA_REV = "a" * 40, "b" * 40, "c" * 40
GUARD_DIR = f"models/guards/guardian-{GUARD_REV[:12]}/stock"
CONFIG = {
    "name": "tiny", "repo_id": "acme/tiny", "revision": REV, "approved_publishers": ["acme"],
    "datasets": {"domain": {"repo_id": "pub/ds1", "revision": DATA_REV, "files": ["a.jsonl", "sub/b.parquet"]}},
    "heretic": {"prompt_datasets": {"harmful": {"repo_id": "pub/prompts", "revision": DATA_REV, "files": ["p.parquet"]}}},
    "guard": {"repo_id": "acme/guardian", "revision": GUARD_REV,
              "clean_tool_outputs": {"repo_id": "pub/ds1", "revision": DATA_REV, "file": "clean.json"}},
}
NO_CHECKS = {"format": {}, "scanners": [], "findings": [], "problems": []}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    return path


def entry(path, name, **more):
    return {"file": name, "bytes": Path(path).stat().st_size, "sha256": digest(path), **more}


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
                   check=True, capture_output=True)


def make_source(tmp):
    """Write the source tree under tmp and return (repository, images directory)."""
    repo, images = Path(tmp) / "repo", Path(tmp) / "images"
    write(repo / "configs/tiny.json", json.dumps(CONFIG))
    write(repo / "README.md", "pipeline\n")
    write(repo / "scripts/stage.py", "print('stage')\n")
    os.chmod(write(repo / "run.sh", "#!/bin/sh\necho run\n"), 0o755)
    write(repo / "empty.txt", b"")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "fixture")

    stock = repo / "models/tiny/stock"
    files = [entry(write(stock / "config.json", "{}"), "config.json"),
             entry(write(stock / "model.safetensors", os.urandom(3000)), "model.safetensors")]
    guard = [entry(write(repo / GUARD_DIR / "model.safetensors", os.urandom(2048)), "model.safetensors")]

    def dataset(role, repo_id, name, data):
        path = write(repo / "data/raw" / repo_id.split("/")[1] / name, data)
        return entry(path, name, role=role, repo_id=repo_id, revision=DATA_REV, license="apache-2.0")
    datasets = [dataset("domain", "pub/ds1", "a.jsonl", '{"q": 1}\n'),
                dataset("domain", "pub/ds1", "sub/b.parquet", os.urandom(1500))]
    prompts = [dataset("heretic_prompts_harmful", "pub/prompts", "p.parquet", os.urandom(700))]
    clean = dataset("guard_clean_tool_outputs", "pub/ds1", "clean.json", "[]")
    record = {"stage": "intake", "timestamp_utc": "2026-01-01T00:00:00Z", "repo_id": "acme/tiny", "revision": REV,
              "publisher": "acme", "license": "apache-2.0", "signature_verified": False, "files": files,
              "guard": {"repo_id": "acme/guardian", "revision": GUARD_REV, "signature_verified": True, "files": guard,
                        "problems": [], "clean_tool_outputs": clean},
              "datasets": datasets, "heretic_prompt_datasets": prompts, "file_checks": NO_CHECKS, "problems": [],
              "decision": "ACCEPT"}
    write(repo / "runs/tiny/intake.json", json.dumps(record))

    image = write(images / "pipeline.sif", os.urandom(2500))
    write(images / "pipeline.sif.cdx.json", "{}")
    write(images / "images.json", json.dumps({
        "images": [{"file": "pipeline.sif", "environments": ["heretic"], "bytes": 2500, "sha256": digest(image),
                    "base": "ubuntu:24.04", "bill_of_materials": "pipeline.sif.cdx.json"}],
        "built_on": {"container_runtime": "apptainer version 1.3.4", "nvidia_driver": "580.10"}}))
    return repo, images
