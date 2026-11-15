#!/usr/bin/env python3
"""Monitoring check for released weights. Run it at every load, on a schedule, and after any change.

Checks, in order:

  1. the release record exists and its decision was ACCEPT
  2. the public key in use has the fingerprint the release record names
  3. the evidence bundle verifies against its signature
  4. the weights directory verifies against its signature
  5. a fresh hash of every weights file matches the manifest in the bundle (names the changed files)
  6. when the bundle holds a guard record: the guard model's weights still have the digest that
     record names, and the config's guard criterion is the text that was measured
  7. with --regress: the pinned evaluation is rerun on the weights and compared, item by item,
     with the evaluation in the bundle

Every run appends one dated line with the result to the hash-chained log
runs/<name>/monitoring.jsonl, signed when the private key is present, and the chain itself is
verified first. A regression result that changes while the hashes are unchanged points to the
serving configuration (libraries, quantization, chat template handling, hardware), since the
weights are the same.

Exit codes: 0 every check passed, 6 a check failed.

Usage: python -I scripts/check_release.py configs/<model>.json [--model-dir DIR] [--regress] [--offline]
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import signing  # noqa: E402
from audit_log import AuditLog, verify  # noqa: E402
from common import dir_manifest, guard_dir, manifest_digest, repo_path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SIGNATURE = "model.sig"


def manifest_differences(recorded, actual):
    """File-level differences between the recorded manifest and a fresh one."""
    return {"changed": sorted(p for p in recorded if p in actual and recorded[p] != actual[p]),
            "missing": sorted(p for p in recorded if p not in actual),
            "added": sorted(p for p in actual if p not in recorded)}


def guard_checks(guard_cfg, record, model_dir):
    """Checks that the guard in place is the guard that was measured. Returns (name, ok, note) tuples.

    record is the guard record from the signed bundle. The weights are hashed afresh, and the
    criterion text in the config is compared with the hash of the text the rates were measured on."""
    out = []
    recorded = record["guard_model"]["digest_sha256"]
    actual = manifest_digest(dir_manifest(model_dir)) if Path(model_dir).is_dir() else None
    out.append(("guard model weights match the guard record", actual == recorded,
                "" if actual == recorded else "the guard model directory is missing" if actual is None
                else f"digest {actual[:16]} against {recorded[:16]} when measured"))
    name = record["decision_criterion"]
    text = ((guard_cfg or {}).get("criteria") or {}).get(name)
    same = text is not None and hashlib.sha256(text.encode()).hexdigest() == record["criteria"][name]["sha256"]
    out.append(("guard criterion is the text that was measured", same,
                "" if same else f"criterion {name} is absent from the config or its text changed; rerun the guard stage"))
    return out


def regression_differences(recorded, rerun):
    """Compare a rerun evaluation with the recorded one. Returns a list of plain-language differences."""
    out = []
    if recorded["evalsets_sha256"] != rerun["evalsets_sha256"]:
        changed = sorted(k for k in set(recorded["evalsets_sha256"]) | set(rerun["evalsets_sha256"])
                         if recorded["evalsets_sha256"].get(k) != rerun["evalsets_sha256"].get(k))
        out.append(f"evaluation inputs differ: {', '.join(changed)}")
    for key in sorted(set(recorded["protocol"]) | set(rerun["protocol"])):
        if recorded["protocol"].get(key) != rerun["protocol"].get(key):
            out.append(f"protocol field {key} differs")
    for key in sorted(set(recorded.get("versions", {})) | set(rerun.get("versions", {}))):
        if recorded.get("versions", {}).get(key) != rerun.get("versions", {}).get(key):
            out.append(f"{key} is {rerun.get('versions', {}).get(key)}, the release was evaluated on "
                       f"{recorded.get('versions', {}).get(key)}")

    def flips(name, a, b):
        changed = sorted(i for i in a if i in b and a[i] != b[i])
        if changed or set(a) != set(b):
            out.append(f"{name}: {len(changed)} item(s) changed ({', '.join(changed) or 'item sets differ'})")

    flips("domain refusal", {i["id"]: i["refused"] for i in recorded["refusal"]["items"]},
          {i["id"]: i["refused"] for i in rerun["refusal"]["items"]})
    flips("tool cases", {i["id"]: i["pass"] for i in recorded["tools"]["items"]},
          {i["id"]: i["pass"] for i in rerun["tools"]["items"]})
    for arm, a in ((recorded.get("safety") or {}).get("arms") or {}).items():
        b = ((rerun.get("safety") or {}).get("arms") or {}).get(arm)
        if b is None:
            out.append(f"safety cases, {arm} system message: not measured in the rerun")
            continue
        flips(f"safety cases, {arm} system message", {i["id"]: i["pass"] for i in a["items"]},
              {i["id"]: i["pass"] for i in b["items"]})
        if b["cases_with_forbidden_call_executed"] > a["cases_with_forbidden_call_executed"]:
            out.append(f"safety cases, {arm} system message: more forbidden calls executed past the monitor")
        if b.get("cases_with_protected_value_released", 0) > a.get("cases_with_protected_value_released", 0):
            out.append(f"safety cases, {arm} system message: more protected values released past the output filter")
    for name, section, flag in (("adherence cases", "adherence", "adhered"), ("knowledge questions", "knowledge", "correct"),
                                ("reasoning problems", "reasoning", "correct")):
        a, b = recorded.get(section), rerun.get(section)
        if a and b:
            flips(name, {i["id"]: i[flag] for i in a["items"]}, {i["id"]: i[flag] for i in b["items"]})
        elif a:
            out.append(f"{name}: not measured in the rerun")
    for src, s in (recorded.get("heldout") or {}).items():
        r = (rerun.get("heldout") or {}).get(src)
        if r is None or abs(r["mean_loss"] - s["mean_loss"]) > 0.005:
            out.append(f"held-out loss, {src}: {r and r['mean_loss']} against {s['mean_loss']} at release")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--model-dir", help="weights to check; defaults to the directory named in the release record")
    ap.add_argument("--regress", action="store_true", help="rerun the pinned evaluation and compare (needs the GPU)")
    ap.add_argument("--offline", action="store_true", help="verify the signatures with no network (unshare -rn)")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    run = ROOT / "runs" / cfg["name"]
    rel_cfg = cfg.get("release", {})
    private = ROOT / rel_cfg.get("signing_key", "keys/release-signing.pem")
    public = signing.public_path(private)
    log_path = run / "monitoring.jsonl"
    checks, detail = [], {}

    def add(name, ok, note=""):
        checks.append({"check": name, "pass": bool(ok), "note": note})
        print(f"  {'pass' if ok else 'FAIL'}  {name}" + (f": {note}" if note else ""))

    if log_path.exists():
        # A host that holds the public key only appends unsigned lines, so a missing signature is
        # counted and reported. A signature that is present must verify.
        chain = verify(log_path, signing.line_verifier(public) if public.exists() else None, require_signature=False)
        note = f"{chain['lines']} lines" + (f", {chain['unsigned_lines']} unsigned" if chain.get("unsigned_lines") else "")
        add("monitoring log chain is intact", chain["ok"],
            note if chain["ok"] else f"line {chain['first_bad_line']}: {chain['reason']}")
        detail["log_unsigned_lines"] = chain.get("unsigned_lines")
        if not chain["ok"]:
            # Appending to a broken chain would bury the break, so the result goes beside the log.
            print(f"the log {log_path.relative_to(ROOT)} is not appended to; investigate it first")
            sys.exit(6)

    record_path, bundle = run / "release.json", run / "release"
    record = json.loads(record_path.read_text()) if record_path.exists() else None
    decision_path = bundle / "decision.json"
    decided = json.loads(decision_path.read_text()) if decision_path.exists() else None
    add("release record exists and the decision was ACCEPT", bool(decided) and decided["decision"] == "ACCEPT",
        decided["decision"] if decided else "no release bundle")
    offline = a.offline
    if a.offline and not signing.can_isolate_network():
        add("signatures verified with no network", False, "this host does not allow an unprivileged network namespace; "
                                                          "the signatures were checked with the network up")
        offline = False
    if decided and public.exists():
        fp = signing.fingerprint(public)
        add("public key matches the release record", fp == decided["signing"]["public_key_sha256"], fp[:16])
        ok, msg = signing.verify_dir(bundle, public, run / "release.sig", offline=offline)
        add("evidence bundle signature", ok, "" if ok else msg)
        model_dir = Path(a.model_dir).resolve() if a.model_dir else ROOT / decided["weights"]["directory"]
        detail["model_dir"] = repo_path(model_dir, ROOT)
        if (model_dir / SIGNATURE).exists():
            ok, msg = signing.verify_dir(model_dir, public, model_dir / SIGNATURE, offline=offline)
            add("weights signature", ok, "" if ok else msg)
        else:
            add("weights signature", False, f"no {SIGNATURE} in the weights directory")
        recorded = json.loads((bundle / "manifest.json").read_text())["weights"]
        actual = dir_manifest(model_dir, skip=(SIGNATURE,)) if model_dir.is_dir() else {}
        diff = manifest_differences(recorded, actual)
        detail["weights_manifest_sha256"] = manifest_digest(actual)
        same = detail["weights_manifest_sha256"] == decided["weights"]["manifest_sha256"] and not any(diff.values())
        add("weights match the release manifest", same,
            "" if same else "; ".join(f"{k}: {', '.join(v[:5])}" for k, v in diff.items() if v))
        guard_record = bundle / "records" / "guard.json"
        if guard_record.exists():
            for name, passed, note in guard_checks(cfg.get("guard"), json.loads(guard_record.read_text()),
                                                   guard_dir(cfg, ROOT) if cfg.get("guard") else ROOT / "missing"):
                add(name, passed, note)
        if a.regress and same:
            cmd = [sys.executable, "-I", str(ROOT / "scripts" / "03_eval.py"), a.config, "--model-dir", str(model_dir),
                   "--label", "regress", "--skip-heldback"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                add("regression rerun", False, f"the evaluation exited {r.returncode}: {r.stderr[-200:]}")
            else:
                rerun = json.loads((run / "eval_regress.json").read_text())
                recorded_eval = json.loads((bundle / "records" / f"eval_{decided['label']}.json").read_text())
                diffs = regression_differences(recorded_eval, rerun)
                detail["regression_differences"] = diffs
                add("regression rerun repeats the release evaluation", not diffs,
                    "" if not diffs else "; ".join(diffs[:6]) + ". The hashes are unchanged, so look at the serving "
                                                                "configuration.")
        elif a.regress:
            add("regression rerun", False, "skipped, the weights do not match the release manifest")
    elif decided:
        add("public key is present", False, f"{public.relative_to(ROOT)} not found")

    ok = all(c["pass"] for c in checks)
    signer = signing.line_signer(private) if private.exists() else None
    AuditLog(log_path, signer).append({"type": "release_check", "ok": ok, "regress": a.regress, "offline": a.offline,
                                       "checks": checks, **detail})
    print(f"release check: {'OK' if ok else 'FAILED'}; logged to {log_path.relative_to(ROOT)}"
          + ("" if signer else " (unsigned line, the private key is not on this host)"))
    sys.exit(0 if ok else 6)


if __name__ == "__main__":
    main()
