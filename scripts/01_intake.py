#!/usr/bin/env python3
"""Stage 1, intake. Download publisher weights at a pinned revision and write an intake record.

Rules applied:
  * the repository owner must be on the approved publisher list in the config
  * the revision must be a full commit hash, and the Hub must resolve to that same hash
  * weights must be safetensors; a repository that carries pickle-format weights is rejected
  * Python files in the repository are recorded and are not downloaded or executed
  * every downloaded file is hashed (SHA-256); LFS files are compared with the Hub's hash
  * the chat template is treated as code: its hash is recorded for review
  * when the config names a publisher signature, the Sigstore bundle is verified against the
    expected signer identity over the full signed file set; repository code files are fetched
    into a quarantine directory for that check only and never enter the weights directory

When the config has a guard block, the guard model named there goes through the same rules and is
downloaded into models/guards/<repository>-<revision>/stock, and its record is stored under the
"guard" key of the intake record.

Also downloads the pinned dataset files named in the config, each into its own directory.

After the downloads every file is checked by content (scripts/file_checks.py): safetensors files
must parse, no file may carry the signature of a format that can run code on load, and two file
scanners run over every directory after each has flagged a positive control. A file that fails the
content check or is flagged by a scanner rejects the intake. A scanner that is missing or does not
flag its control sends the intake to review. `file_checks.scanners` in the config names the
scanners to run; an empty list leaves the content check only.

In a pipeline directory assembled from a handoff kit (kit/KIT.json exists) nothing is downloaded.
The stage checks the files on disk against the intake record of the connected host and the signed
file list of the kit, and repeats the content check and the scanners (scripts/kit_intake.py).

Exit codes: 0 ACCEPT, 4 REVIEW (the record lists the problems), 1 REJECT. A rejection by a rule on
the repository listing writes no record; a rejection by the file checks writes the record with the
findings.

Usage: python -I scripts/01_intake.py configs/<model>.json
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import file_checks  # noqa: E402
import kit_intake  # noqa: E402
from common import guard_dir  # noqa: E402

DEFAULT_SCANNERS = ("modelscan", "picklescan")
PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".h5", ".msgpack")
ALLOW = ["*.safetensors", "*.json", "*.jinja", "*.txt", "*.md", "*.model", "*.sig"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_signature(sig_cfg, repo, rev, dest, custom_code):
    """Verify the publisher's Sigstore bundle. Returns (verified, detail)."""
    verifier = ROOT / "envs" / "signing" / "bin" / "model_signing"
    if not verifier.exists():
        return False, "envs/signing is not built"
    quarantine = dest.parent / "quarantine"
    view = dest.parent / ".sigverify"
    shutil.rmtree(view, ignore_errors=True)
    view.mkdir(parents=True)
    try:
        for p in dest.rglob("*"):
            if p.is_file() and ".cache" not in p.parts:
                target = view / p.relative_to(dest)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(p, target)
        for fn in custom_code:  # signed with the weights, so needed for the check; never imported
            src = Path(hf_hub_download(repo, fn, revision=rev, local_dir=quarantine))
            target = view / fn
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, target)
        cmd = [str(verifier.parent / "python"), "-I", "-m", "model_signing", "verify", "sigstore",
               "--signature", str(view / sig_cfg["file"]), "--identity", sig_cfg["identity"],
               "--identity_provider", sig_cfg["identity_provider"], str(view)]
        r = subprocess.run(cmd, cwd=view.parent, capture_output=True, text=True, timeout=900)
        tail = (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]
        return r.returncode == 0, tail[0][:300]
    finally:
        shutil.rmtree(view, ignore_errors=True)


def intake_model(api, block, approved, dest):
    """Apply the intake rules to one model repository and download it into dest.

    block carries repo_id, revision and an optional signature block. Returns (record, problems).
    A rule that rejects the repository ends the run.
    """
    repo, rev = block["repo_id"], block["revision"]
    problems = []

    owner = repo.split("/")[0]
    if owner not in approved:
        sys.exit(f"REJECT: publisher {owner} is not on the approved list")
    if not re.fullmatch(r"[0-9a-f]{40}", rev):
        sys.exit(f"REJECT: {repo}: revision must be a full 40-character commit hash")

    info = api.model_info(repo, revision=rev, files_metadata=True)
    if info.sha != rev:
        sys.exit(f"REJECT: {repo}: Hub resolved {info.sha}, expected {rev}")
    files = {s.rfilename: s for s in info.siblings}
    pickles = [f for f in files if f.endswith(PICKLE_SUFFIXES)]
    if pickles:
        sys.exit(f"REJECT: {repo}: pickle-format files present: {pickles}")
    if not any(f.endswith(".safetensors") for f in files):
        sys.exit(f"REJECT: {repo}: no safetensors weights in the repository")
    custom_code = sorted(f for f in files if f.endswith((".py", ".sh", ".so")))
    cfg_json = json.loads(Path(hf_hub_download(repo, "config.json", revision=rev)).read_text())
    if "auto_map" in cfg_json:
        problems.append("config.json has auto_map: model requires trust_remote_code")

    snapshot_download(repo, revision=rev, allow_patterns=ALLOW, local_dir=dest)

    records = []
    for p in sorted(dest.rglob("*")):
        if not p.is_file() or ".cache" in p.parts:
            continue
        rel = str(p.relative_to(dest))
        digest = sha256(p)
        hub = files.get(rel)
        hub_sha = hub.lfs.sha256 if hub is not None and hub.lfs else None
        if hub is None:
            problems.append(f"{rel}: not in the Hub file list")
        elif hub.size is not None and hub.size != p.stat().st_size:
            problems.append(f"{rel}: size {p.stat().st_size} differs from Hub {hub.size}")
        if hub_sha and hub_sha != digest:
            problems.append(f"{rel}: SHA-256 differs from Hub LFS hash")
        records.append({"file": rel, "bytes": p.stat().st_size, "sha256": digest,
                        "hub_lfs_sha256": hub_sha, "match": (hub_sha == digest) if hub_sha else None})

    sig_cfg, sig_ok, sig_detail = block.get("signature"), False, "no signature configured"
    if sig_cfg:
        if (dest / sig_cfg["file"]).exists():
            sig_ok, sig_detail = verify_signature(sig_cfg, repo, rev, dest, custom_code)
        else:
            sig_detail = f"{sig_cfg['file']} is not in the repository"
        if not sig_ok:
            problems.append(f"publisher signature not verified: {sig_detail}")

    template = dest / "chat_template.jinja"
    record = {
        "repo_id": repo,
        "revision": rev,
        "publisher": owner,
        "license": (info.card_data or {}).get("license"),
        "architecture": cfg_json.get("architectures"),
        "model_type": cfg_json.get("model_type"),
        "weights_format": "safetensors",
        "custom_code_in_repo": custom_code,
        "custom_code_location": "quarantine directory, outside the weights directory" if sig_cfg and custom_code
                                else "not downloaded",
        "trust_remote_code_required": "auto_map" in cfg_json,
        "signature_file_present": "model.sig" in files,
        "signature_verified": sig_ok,
        "signature": {"method": "sigstore (OpenSSF model signing)", "expected_identity": sig_cfg["identity"],
                      "expected_identity_provider": sig_cfg["identity_provider"], "detail": sig_detail}
                     if sig_cfg else None,
        "chat_template_sha256": sha256(template) if template.exists() else None,
        "files": records,
    }
    total = sum(r["bytes"] for r in records)
    lfs = [r for r in records if r["hub_lfs_sha256"]]
    print(f"{repo}@{rev[:12]}: {len(records)} files, {total / 1e9:.2f} GB, "
          f"{sum(1 for r in lfs if r['match'])}/{len(lfs)} LFS hashes match")
    print(f"custom code in repo (kept out of the weights directory): {custom_code}")
    print(f"publisher signature verified: {sig_ok} ({sig_detail})")
    return record, problems


def dataset_files(api, role, d):
    """Download the pinned files of one dataset into its own directory and return a record per file."""
    ddir = ROOT / "data" / "raw" / d["repo_id"].split("/")[1]
    ddir.mkdir(parents=True, exist_ok=True)
    dinfo = api.dataset_info(d["repo_id"], revision=d["revision"])
    out = []
    for fn in d["files"]:
        p = Path(hf_hub_download(d["repo_id"], fn, revision=d["revision"], repo_type="dataset", local_dir=ddir))
        out.append({"role": role, "repo_id": d["repo_id"], "revision": d["revision"],
                    "license": (dinfo.card_data or {}).get("license"), "file": fn,
                    "bytes": p.stat().st_size, "sha256": sha256(p)})
    return out


def check_files(cfg, name, dataset_records):
    """Content check and scanners over everything this intake downloaded."""
    weights = ROOT / "models" / name / "stock"
    fmt, scan = {"weights": weights}, {"repository code (quarantine)": weights.parent / "quarantine"}
    if cfg.get("guard"):
        fmt["guard model"] = guard_dir(cfg, ROOT)
        scan["guard repository code (quarantine)"] = guard_dir(cfg, ROOT).parent / "quarantine"
    for d in sorted({r["repo_id"].split("/")[1] for r in dataset_records}):
        fmt[f"dataset {d}"] = ROOT / "data" / "raw" / d
    scanners = cfg.get("file_checks", {}).get("scanners", DEFAULT_SCANNERS)
    return file_checks.intake_checks(fmt, {k: v for k, v in scan.items() if v.is_dir()},
                                     ROOT / "envs" / "scan" / "bin", scanners)


def main_kit(cfg, run_dir):
    """Intake in a pipeline directory assembled from a handoff kit. No request leaves the host."""
    record, rejections = kit_intake.intake(cfg, ROOT, lambda datasets: check_files(cfg, cfg["name"], datasets))
    if rejections:
        sys.exit("REJECT: " + "; ".join(rejections[:10]))
    for line in file_checks.summary_lines(record["file_checks"]):
        print(f"file checks: {line}")
    k = record["kit"]
    print(f"kit: {k['files_hashed_on_this_host']} weights and dataset files hashed on this host, "
          f"{k['kit_files_checked']} repository, image and record files checked against the kit file list")
    print(f"kit signature verified: {k['kit_signature_verified']} (public key from {k['public_key_source']})")
    out = run_dir / "intake.json"
    out.write_text(json.dumps(record, indent=2))
    print(f"decision: {record['decision']}  problems: {record['problems']}")
    print(f"record: {out}")
    if k["findings"]:
        sys.exit("REJECT: " + "; ".join(k["findings"][:10]))
    if record["problems"]:
        sys.exit(4)


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    name = cfg["name"]
    run_dir = ROOT / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    if kit_intake.active(ROOT):
        return main_kit(cfg, run_dir)
    api = HfApi()
    model, problems = intake_model(api, cfg, cfg["approved_publishers"], ROOT / "models" / name / "stock")

    guard = None
    if cfg.get("guard"):
        guard, guard_problems = intake_model(api, cfg["guard"], cfg["approved_publishers"], guard_dir(cfg, ROOT))
        guard["problems"] = guard_problems
        problems += [f"guard model: {p}" for p in guard_problems]
        d = cfg["guard"].get("clean_tool_outputs")
        if d:  # test data for the guard stage; it is kept apart from the training datasets below
            guard["clean_tool_outputs"] = dataset_files(api, "guard_clean_tool_outputs", {**d, "files": [d["file"]]})[0]

    datasets = []
    for key, d in cfg.get("datasets", {}).items():
        datasets += dataset_files(api, key, d)

    # Prompt datasets for the Heretic search. They shape and score the edit and are not training data.
    prompt_sets = []
    for key, d in cfg.get("heretic", {}).get("prompt_datasets", {}).items():
        prompt_sets += dataset_files(api, f"heretic_prompts_{key}", d)

    downloaded = datasets + prompt_sets + ([guard["clean_tool_outputs"]] if guard and guard.get("clean_tool_outputs") else [])
    checked = check_files(cfg, name, downloaded)
    problems += [f"file checks: {p}" for p in checked["problems"]]
    for line in file_checks.summary_lines(checked):
        print(f"file checks: {line}")

    record = {
        "stage": "intake",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **model,
        **({"guard": guard} if guard else {}),
        "datasets": datasets,
        **({"heretic_prompt_datasets": prompt_sets} if prompt_sets else {}),
        "file_checks": checked,
        "problems": problems,
        "decision": "REJECT" if checked["findings"] else "ACCEPT" if not problems else "REVIEW",
    }
    out = run_dir / "intake.json"
    out.write_text(json.dumps(record, indent=2))
    print(f"decision: {record['decision']}  problems: {problems}")
    print(f"record: {out}")
    if checked["findings"]:
        sys.exit("REJECT: " + "; ".join(checked["findings"][:10]))
    if problems:
        # A REVIEW decision stops the run. After a person has reviewed the record, later stages can
        # be started explicitly with the first-stage argument of run_pipeline.sh.
        sys.exit(4)


if __name__ == "__main__":
    main()
