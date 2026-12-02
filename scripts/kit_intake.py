"""Intake from a handoff kit, for a host with no network.

The intake stage runs this path when the pipeline directory was assembled from a kit
(kit/KIT.json exists). Nothing is downloaded and no request leaves the host. The stage:

  * applies the rules that need no network: approved publisher, full commit hash as revision
  * requires the model, the guard model and every dataset file named in the config to be the
    ones the intake record of the connected host accepted
  * hashes every weights and dataset file on disk and compares it with that record and with the
    file list of the kit; a file that differs, is missing or was added rejects the intake
  * checks the repository files and the container images against the file list of the kit, and
    the chain from the public key through the manifest signature to that list
  * repeats the content check and the file scanners, from the scanner environment in the image

The checks that need the network were made on the connected host: resolving the revision on the
Hub, comparing with the Hub's file hashes, and verifying the publisher's Sigstore signature. Their
results are carried into the record from kit/intake.connected.json, and the record says so.

The public key of the kit is read from the file named by PIPELINE_KIT_PUBKEY, or from kit/kit.pub
where `kit.py assemble --pubkey` stored it. Without a key the signature is not checked and the
intake goes to review.
"""
import json
import os
import re
import time
from pathlib import Path

import kit as kitlib

CARRIED = ("repo_id", "revision", "publisher", "license", "architecture", "model_type", "weights_format",
           "custom_code_in_repo", "custom_code_location", "trust_remote_code_required", "signature_file_present",
           "signature_verified", "signature", "chat_template_sha256")
NOTE = ("The publisher, license, Hub revision and Hub file hash results and the publisher signature result are "
        "carried from the intake record of the connected host. The file hashes, the content check and the "
        "scanner results in this record were computed on this host.")
COMMIT = re.compile(r"[0-9a-f]{40}")


def active(root):
    """True when the pipeline directory was assembled from a kit."""
    return (Path(root) / "kit" / kitlib.RECORD).is_file()


def config_datasets(cfg):
    """(role, repo_id, revision, file) for every dataset file the config names."""
    out = set()
    for role, d in cfg.get("datasets", {}).items():
        out |= {(role, d["repo_id"], d["revision"], f) for f in d["files"]}
    for key, d in cfg.get("heretic", {}).get("prompt_datasets", {}).items():
        out |= {(f"heretic_prompts_{key}", d["repo_id"], d["revision"], f) for f in d["files"]}
    d = (cfg.get("guard") or {}).get("clean_tool_outputs")
    if d:
        out.add(("guard_clean_tool_outputs", d["repo_id"], d["revision"], d["file"]))
    return out


def connected_datasets(connected):
    """Dataset file records of the connected intake record, with the guard test data last."""
    records = connected.get("datasets", []) + connected.get("heretic_prompt_datasets", [])
    extra = (connected.get("guard") or {}).get("clean_tool_outputs")
    return records + ([extra] if extra else [])


def rule_rejections(cfg, connected):
    """Reasons to reject before any file is read. An empty list lets the intake continue."""
    out = []
    approved = cfg.get("approved_publishers", [])
    blocks = [("model", cfg, connected)]
    if cfg.get("guard") or connected.get("guard"):
        blocks.append(("guard model", cfg.get("guard") or {}, connected.get("guard") or {}))
    for label, block, record in blocks:
        repo, rev = block.get("repo_id"), block.get("revision")
        if not repo or not record:
            out.append(f"{label}: named in the config or in the connected intake record, and missing in the other")
            continue
        if repo.split("/")[0] not in approved:
            out.append(f"{label}: publisher {repo.split('/')[0]} is not on the approved list")
        if not COMMIT.fullmatch(rev or ""):
            out.append(f"{label}: revision must be a full 40-character commit hash")
        if (repo, rev) != (record.get("repo_id"), record.get("revision")):
            out.append(f"{label}: the config names {repo} at {rev}, and the connected intake accepted "
                       f"{record.get('repo_id')} at {record.get('revision')}")
    if connected.get("decision") != "ACCEPT":
        out.append(f"the connected intake record has decision {connected.get('decision')}")
    recorded = {(r["role"], r["repo_id"], r["revision"], r["file"]) for r in connected_datasets(connected)}
    wanted = config_datasets(cfg)
    for role, repo, rev, name in sorted(wanted - recorded):
        out.append(f"dataset file {repo}/{name} at {rev[:12]} ({role}) is not in the connected intake record")
    for role, repo, rev, name in sorted(recorded - wanted):
        out.append(f"dataset file {repo}/{name} ({role}) is in the connected intake record and not in the config")
    return out


def rehash_dir(directory, recorded, listed, prefix):
    """Hash the files of one directory and compare them with the recorded file entries.

    recorded is the list of file entries of the connected intake record for the directory, listed
    maps a path of the assembled directory to the SHA-256 in the file list of the kit, and prefix
    is the path of the directory inside the pipeline directory. Returns (entries, findings).
    """
    directory = Path(directory)
    want = {r["file"]: r for r in recorded}
    have = set(kitlib.tree_files(directory)) if directory.is_dir() else set()
    have = {f for f in have if ".cache" not in Path(f).parts}
    findings = [f"{prefix}/{f}: in the connected intake record and missing on disk" for f in sorted(set(want) - have)]
    findings += [f"{prefix}/{f}: on disk and not in the connected intake record" for f in sorted(have - set(want))]
    entries = []
    for name in sorted(have & set(want)):
        path = directory / name
        if path.is_symlink():
            findings.append(f"{prefix}/{name}: not a regular file")
            continue
        digest = kitlib.sha256_file(path)
        if digest != want[name]["sha256"]:
            findings.append(f"{prefix}/{name}: SHA-256 differs from the connected intake record")
        if listed.get(f"{prefix}/{name}") != digest:
            findings.append(f"{prefix}/{name}: SHA-256 differs from the file list of the kit")
        entries.append({**want[name], "bytes": path.stat().st_size, "sha256": digest})
    return entries, findings


def public_key(root):
    """(path, source) of the public key of the kit, or (None, None)."""
    named = os.environ.get("PIPELINE_KIT_PUBKEY")
    if named:
        return Path(named), "PIPELINE_KIT_PUBKEY"
    stored = Path(root) / "kit" / kitlib.PUBLIC_KEY
    return (stored, "kit/kit.pub, stored at assembly") if stored.is_file() else (None, None)


def intake(cfg, root, check_files):
    """Run the kit intake. Returns (record, rejections).

    check_files(dataset_records) runs the content check and the scanners and returns the file check
    record. Rejections found by the rules end the intake before any file is read, and the record is
    then None.
    """
    root = Path(root)
    kit_dir = root / "kit"
    connected_path = root / kitlib.CONNECTED_INTAKE
    if not connected_path.is_file():
        return None, [f"{kitlib.CONNECTED_INTAKE} is missing"]
    connected = json.loads(connected_path.read_text())
    kit_record = kitlib.kit_record(root)
    rejections = rule_rejections(cfg, connected)
    if (kit_record.get("model") or {}) != {"repo_id": cfg.get("repo_id"), "revision": cfg.get("revision")}:
        rejections.append("the kit record names a different model than the config")
    if rejections:
        return None, rejections

    listed = kitlib.read_manifest(kit_dir / kitlib.FILES)
    name = cfg["name"]
    findings, problems = [], []
    files, found = rehash_dir(root / "models" / name / "stock", connected["files"], listed, f"models/{name}/stock")
    findings += found
    guard = None
    if connected.get("guard"):
        base = kitlib.guard_stock(cfg)
        guard_files, found = rehash_dir(root / base, connected["guard"]["files"], listed, base)
        findings += found
        guard = {**connected["guard"], "files": guard_files}

    by_dir = {}
    for r in connected_datasets(connected):
        by_dir.setdefault(r["repo_id"].split("/")[1], {})[r["file"]] = r
    rehashed = {}
    for dname, records in sorted(by_dir.items()):
        entries, found = rehash_dir(root / "data" / "raw" / dname, list(records.values()), listed, f"data/raw/{dname}")
        findings += found
        rehashed.update({(dname, e["file"]): e for e in entries})

    def current(r):
        e = rehashed.get((r["repo_id"].split("/")[1], r["file"]))
        return {**r, **({"bytes": e["bytes"], "sha256": e["sha256"]} if e else {})}
    datasets = [current(r) for r in connected.get("datasets", [])]
    prompt_sets = [current(r) for r in connected.get("heretic_prompt_datasets", [])]
    if guard and guard.get("clean_tool_outputs"):
        guard["clean_tool_outputs"] = current(guard["clean_tool_outputs"])

    key, key_source = public_key(root)
    chain = kitlib.check(root, groups={"repository", "images", "records"}, pubkey=key)
    findings += [f"kit: {p}" for p in chain["problems"]]
    if key is None:
        problems.append("kit signature not checked: no public key (set PIPELINE_KIT_PUBKEY, or assemble with --pubkey)")

    checked = check_files(datasets + prompt_sets + ([guard["clean_tool_outputs"]] if guard and guard.get("clean_tool_outputs") else []))
    findings += checked["findings"]
    problems += [f"file checks: {p}" for p in checked["problems"]]

    record = {
        "stage": "intake",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **{k: connected.get(k) for k in CARRIED},
        "files": files,
        **({"guard": guard} if guard else {}),
        "datasets": datasets,
        **({"heretic_prompt_datasets": prompt_sets} if prompt_sets else {}),
        "file_checks": checked,
        "kit": {
            "source": "handoff kit, no network",
            "pipeline_commit": (kit_record.get("pipeline") or {}).get("commit"),
            "kit_created_utc": kit_record.get("created_utc"),
            "kit_manifest_sha256": chain.get("kit_manifest_sha256"),
            "kit_signature_verified": chain.get("signature_verified"),
            "public_key_sha256": chain.get("public_key_sha256"),
            "public_key_source": key_source,
            "connected_intake": {"file": kitlib.CONNECTED_INTAKE, "sha256": kitlib.sha256_file(connected_path),
                                 "timestamp_utc": connected.get("timestamp_utc"), "decision": connected.get("decision")},
            "files_hashed_on_this_host": len(files) + len(guard["files"] if guard else []) + len(rehashed),
            "kit_files_checked": chain.get("files_checked"),
            "findings": findings,
            "note": NOTE,
        },
        "problems": problems,
        "decision": "REJECT" if findings else "ACCEPT" if not problems else "REVIEW",
    }
    return record, []
