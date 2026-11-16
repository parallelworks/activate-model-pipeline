#!/usr/bin/env python3
"""Handoff kit: one directory of plain files that carries the pipeline, its container images, the
stock weights and the pinned datasets to a host with no network.

  build       on a connected host, after intake has accepted the model: copy the repository files,
              the images, the weights, the guard model and the datasets into a kit, cut large
              files into parts of a fixed size, write the manifests and sign the kit manifest
  verify      check every file of a kit against its manifest, and the signature when a public key
              is given
  assemble    verify a kit and write a pipeline directory from it, joining the parts
  check       check an assembled pipeline directory against the file list of its kit
  check-host  compare the NVIDIA driver of this host with the version the kit names

Layout of a kit:

  README.txt         the receiving steps, with standard tools only
  KIT.json           what the kit holds: pipeline commit, model, part size, every file and its parts
  FILES.sha256       SHA-256 of every file of the assembled pipeline directory
  MANIFEST.sha256    SHA-256 of every file of the kit except itself and the signature
  MANIFEST.sig       signature over MANIFEST.sha256 (ECDSA P-256, SHA-256, DER)
  payload/           the pipeline directory; a file larger than the part size is stored as
                     <file>.part-0000, <file>.part-0001 and so on

Both manifests are in the format of `sha256sum`, so `sha256sum -c MANIFEST.sha256` checks a kit and
`openssl dgst -sha256 -verify <public key> -signature MANIFEST.sig MANIFEST.sha256` checks the
signature before any file of the kit is run. The public key is written beside the kit and is
never part of it.

The module uses the standard library only, so it runs on the receiving host before any stage
environment exists.

Usage:
  python3 scripts/kit.py build configs/<model>.json --images <dir> --out <kit dir>
                               [--source <pipeline dir>] [--part-size 4G] [--key keys/kit.key]
  python3 scripts/kit.py verify <kit dir> [--pubkey kit.pub]
  python3 scripts/kit.py assemble <kit dir> <pipeline dir> [--pubkey kit.pub]
  python3 scripts/kit.py check [<pipeline dir>]
  python3 scripts/kit.py check-host [<pipeline dir>]
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KIT_FORMAT = 1
PART = ".part-"
PART_NAME = re.compile(r"\.part-\d{4}$")
MANIFEST, SIGNATURE, FILES, RECORD, README = "MANIFEST.sha256", "MANIFEST.sig", "FILES.sha256", "KIT.json", "README.txt"
CONNECTED_INTAKE = "kit/intake.connected.json"
PUBLIC_KEY = "kit.pub"   # in kit/ of an assembled directory, the key given to assemble
OPENSSL = shutil.which("openssl") or "/usr/bin/openssl"
CHUNK = 1 << 22
SIZE = re.compile(r"(\d+)([KMG]?)", re.I)
UNITS = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30}

README_TEXT = """Handoff kit for {name} ({repo_id} at {revision})
Pipeline commit {commit}. {files} files, {gb:.1f} GB, in parts of at most {part} bytes.

Receiving steps. Steps 1 and 2 use sha256sum and openssl only, so nothing from the kit runs
before the kit is verified. The public key arrives by a separate path. Its SHA-256 fingerprint
(DER form) is {fingerprint}.

1. In this directory:   sha256sum -c --quiet MANIFEST.sha256
2. In this directory:   openssl dgst -sha256 -verify <public key> -signature MANIFEST.sig MANIFEST.sha256
3. Write the pipeline directory, joining the parts and checking every file again:
       python3 payload/scripts/kit.py assemble . <pipeline directory> --pubkey <public key>
   Without Python: copy payload/ to the pipeline directory, join each set of parts with
       cat <file>.part-* > <file> && rm <file>.part-*
   copy KIT.json, FILES.sha256, MANIFEST.sha256 and MANIFEST.sig into its kit/ directory, mark the
   files that KIT.json lists as executable, and run there:   sha256sum -c --quiet kit/FILES.sha256
4. In the pipeline directory:   IMAGES=images ./setup_envs.sh
5. In the pipeline directory:   ./run_pipeline.sh {config} <GPU index>

Review material: KIT.json (contents), payload/{intake} (publisher, revision, file
hashes, content checks and scanner results from the connected host) and
payload/images/*.cdx.json (packages in each container image).
"""


class KitError(Exception):
    pass


def parse_size(text):
    m = SIZE.fullmatch(str(text).strip())
    if not m or int(m.group(1)) <= 0:
        raise KitError(f"size {text!r}: expected a whole number with an optional K, M or G")
    return int(m.group(1)) * UNITS[m.group(2).upper()]


def version_tuple(text):
    return tuple(int(n) for n in re.findall(r"\d+", str(text or "")))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def manifest_lines(entries):
    """Lines in the format of sha256sum for (path, hash) pairs, sorted by path."""
    return "".join(f"{digest}  {path}\n" for path, digest in sorted(entries))


def read_manifest(path):
    """Return {path: hash} from a file in the format of sha256sum."""
    out = {}
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        m = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        if not m:
            raise KitError(f"{Path(path).name} line {n}: not a SHA-256 line")
        if m.group(2) in out:
            raise KitError(f"{Path(path).name} line {n}: {m.group(2)} is listed twice")
        out[m.group(2)] = m.group(1)
    return out


def safe_relative(path):
    """A path that both manifests can carry and that stays inside the directory it is joined to."""
    parts = Path(path).parts
    return (bool(parts) and not Path(path).is_absolute() and ".." not in parts
            and not any(c in str(path) for c in "\n\r\\") and not str(path).startswith(" "))


def tree_files(root):
    root = Path(root)
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() or p.is_symlink())


def guard_stock(cfg):
    g = cfg["guard"]
    return f"models/guards/{g['repo_id'].split('/')[1]}-{g['revision'][:12]}/stock"


# ---------------------------------------------------------------- signature


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=3600)


def ensure_key(private):
    """Create the EC P-256 pair when the private key is missing. Returns (private, public)."""
    private = Path(private)
    public = private.with_suffix(".pub")
    if not private.exists():
        private.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(private.parent, 0o700)
        r = run([OPENSSL, "ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", str(private)])
        if r.returncode:
            raise KitError(f"key generation failed: {r.stderr[:200]}")
        os.chmod(private, 0o600)
    if not public.exists():
        r = run([OPENSSL, "ec", "-in", str(private), "-pubout", "-out", str(public)])
        if r.returncode:
            raise KitError(f"public key export failed: {r.stderr[:200]}")
    return private, public


def fingerprint(public):
    """SHA-256 of the public key in DER form, the value to compare out of band."""
    r = subprocess.run([OPENSSL, "pkey", "-pubin", "-in", str(public), "-outform", "DER"], capture_output=True)
    if r.returncode:
        raise KitError(f"cannot read the public key {public}")
    return hashlib.sha256(r.stdout).hexdigest()


def sign_manifest(kit, private):
    r = run([OPENSSL, "dgst", "-sha256", "-sign", str(private), "-out", str(Path(kit) / SIGNATURE),
             str(Path(kit) / MANIFEST)])
    if r.returncode:
        raise KitError(f"signing failed: {r.stderr[:200]}")


def signature_ok(directory, public):
    """True when MANIFEST.sig in the directory verifies over MANIFEST.sha256 with the public key."""
    d = Path(directory)
    if not (d / SIGNATURE).is_file() or not (d / MANIFEST).is_file():
        return False
    r = run([OPENSSL, "dgst", "-sha256", "-verify", str(public), "-signature", str(d / SIGNATURE), str(d / MANIFEST)])
    return r.returncode == 0


# ---------------------------------------------------------------- build


def git(repo, *args):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if r.returncode:
        raise KitError(f"git {args[0]} failed in {repo}: {r.stderr.strip()[:200]}")
    return r.stdout


def repository_files(repo, allow_dirty=False):
    """Tracked files at HEAD and the commit. A kit is built from a clean checkout."""
    commit = git(repo, "rev-parse", "HEAD").strip()
    dirty = bool(git(repo, "status", "--porcelain", "--untracked-files=no").strip())
    if dirty and not allow_dirty:
        raise KitError("the checkout has uncommitted changes to tracked files; commit them or pass --allow-dirty")
    files = [f for f in git(repo, "ls-files", "-z").split("\0") if f]
    return files, commit, dirty


def expected_payload(cfg, intake, source):
    """(group, assembled path, source file, recorded SHA-256) for every weights and dataset file.

    The list comes from the intake record, so a kit holds exactly the files intake accepted.
    """
    source, name = Path(source), cfg["name"]
    out = [("weights", f"models/{name}/stock/{r['file']}", source / "models" / name / "stock" / r["file"], r["sha256"])
           for r in intake["files"]]
    guard = intake.get("guard")
    if guard:
        base = guard_stock(cfg)
        out += [("guard model", f"{base}/{r['file']}", source / base / r["file"], r["sha256"]) for r in guard["files"]]
    datasets = intake.get("datasets", []) + intake.get("heretic_prompt_datasets", [])
    if guard and guard.get("clean_tool_outputs"):
        datasets = datasets + [guard["clean_tool_outputs"]]
    seen = {}
    for d in datasets:
        rel = f"data/raw/{d['repo_id'].split('/')[1]}/{d['file']}"
        if rel in seen:
            if seen[rel] != d["sha256"]:
                raise KitError(f"{rel}: the intake record lists two different hashes")
            continue
        seen[rel] = d["sha256"]
        out.append(("datasets", rel, source / rel, d["sha256"]))
    return out


def check_intake(cfg, intake):
    if intake.get("decision") != "ACCEPT":
        raise KitError(f"the intake record has decision {intake.get('decision')}; a kit is built after ACCEPT")
    if (intake.get("repo_id"), intake.get("revision")) != (cfg["repo_id"], cfg["revision"]):
        raise KitError("the intake record is for a different repository or revision than the config")
    if bool(cfg.get("guard")) != bool(intake.get("guard")):
        raise KitError("the config and the intake record disagree on the guard model")
    if cfg.get("guard") and (intake["guard"]["repo_id"], intake["guard"]["revision"]) != \
            (cfg["guard"]["repo_id"], cfg["guard"]["revision"]):
        raise KitError("the intake record is for a different guard model than the config")


def store(src, dest, part_bytes):
    """Copy one file into the kit, in parts when it is larger than part_bytes.

    Returns (bytes, SHA-256 of the whole file, [(part file name, bytes, SHA-256)]). A file that
    fits in one part is stored under its own name and has that one entry.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = os.path.getsize(src)
    split = size > part_bytes
    whole, parts, total = hashlib.sha256(), [], 0
    with open(src, "rb") as f:
        index = 0
        while True:
            name = f"{dest.name}{PART}{index:04d}" if split else dest.name
            h, written = hashlib.sha256(), 0
            with open(dest.parent / name, "wb") as out:
                while written < part_bytes:
                    block = f.read(min(CHUNK, part_bytes - written))
                    if not block:
                        break
                    out.write(block)
                    h.update(block)
                    whole.update(block)
                    written += len(block)
            total += written
            if written or not parts:
                parts.append((name, written, h.hexdigest()))
            else:
                os.remove(dest.parent / name)
            if not split or written < part_bytes:
                break
            index += 1
    if total != size:
        raise KitError(f"{src}: read {total} bytes, expected {size}")
    return total, whole.hexdigest(), parts


def host_versions():
    def first_line(cmd):
        try:
            r = run(cmd)
        except (OSError, subprocess.TimeoutExpired):
            return None
        lines = r.stdout.strip().splitlines()
        return lines[0].strip() if r.returncode == 0 and lines else None
    return {"nvidia_driver": first_line(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
            "container_runtime": first_line([os.environ.get("CONTAINER_RUNTIME", "apptainer"), "--version"])}


def build(config, out, images, source=None, repo=ROOT, part_bytes=4 << 30, key=None, min_driver=None,
          allow_dirty=False, log=print):
    """Write a kit to the directory out. Returns the kit record."""
    repo, out = Path(repo), Path(out)
    source = Path(source) if source else repo
    config = Path(config)
    config_rel = str(config.resolve().relative_to(repo.resolve()))
    cfg = json.loads(config.read_text())
    intake_path = source / "runs" / cfg["name"] / "intake.json"
    if not intake_path.is_file():
        raise KitError(f"no intake record at {intake_path}; run the intake stage first")
    intake = json.loads(intake_path.read_text())
    check_intake(cfg, intake)
    if out.exists() and any(out.iterdir()):
        raise KitError(f"{out} exists and is not empty")

    tracked, commit, dirty = repository_files(repo, allow_dirty)
    if config_rel not in tracked:
        raise KitError(f"{config_rel} is not a tracked file of the repository")
    plan = [("repository", f, repo / f, None) for f in tracked]
    plan += expected_payload(cfg, intake, source)
    plan.append(("records", CONNECTED_INTAKE, intake_path, None))

    images = Path(images)
    index_path = images / "images.json"
    if not index_path.is_file():
        raise KitError(f"no images.json in {images}; build the images with packaging/build_images.sh")
    index = json.loads(index_path.read_text())
    plan.append(("images", "images/images.json", index_path, None))
    for image in index["images"]:
        plan.append(("images", f"images/{image['file']}", images / image["file"], image["sha256"]))
        plan.append(("images", f"images/{image['bill_of_materials']}", images / image["bill_of_materials"], None))

    seen = set()
    for _, rel, src, _ in plan:
        if not safe_relative(rel) or PART_NAME.search(rel):
            raise KitError(f"{rel}: not a file name a kit can carry")
        if rel in seen or rel.startswith("kit/") and rel != CONNECTED_INTAKE:
            raise KitError(f"{rel}: listed twice or inside the kit record directory")
        if not Path(src).is_file() or Path(src).is_symlink():
            raise KitError(f"{rel}: {src} is missing or is not a regular file")
        seen.add(rel)

    payload = out / "payload"
    files, kit_hashes = [], []
    for group, rel, src, recorded in plan:
        size, digest, parts = store(src, payload / rel, part_bytes)
        if recorded and recorded != digest:
            shutil.rmtree(out)
            raise KitError(f"{rel}: SHA-256 differs from the recorded value; nothing was written")
        directory = str(Path("payload") / rel).rsplit("/", 1)[0]
        for name, _, part_digest in parts:
            kit_hashes.append((f"{directory}/{name}", part_digest))
        entry = {"path": rel, "group": group, "bytes": size, "sha256": digest}
        if os.access(src, os.X_OK):
            entry["executable"] = True
        if len(parts) > 1 or parts[0][0] != Path(rel).name:
            entry["parts"] = [{"file": f"{directory}/{name}", "bytes": n} for name, n, _ in parts]
        files.append(entry)
        if size > part_bytes:
            log(f"  {rel}: {size / 1e9:.2f} GB in {len(parts)} parts")

    private, public = ensure_key(key or repo / "keys" / "kit.key")
    host = host_versions()
    groups = {}
    for f in files:
        g = groups.setdefault(f["group"], {"files": 0, "bytes": 0})
        g["files"] += 1
        g["bytes"] += f["bytes"]
    record = {
        "kit_format": KIT_FORMAT,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "name": cfg["name"],
        "config": config_rel,
        "model": {"repo_id": cfg["repo_id"], "revision": cfg["revision"]},
        **({"guard_model": {"repo_id": cfg["guard"]["repo_id"], "revision": cfg["guard"]["revision"]}}
           if cfg.get("guard") else {}),
        "pipeline": {"commit": commit, "uncommitted_changes": dirty},
        "connected_intake": {"file": CONNECTED_INTAKE, "timestamp_utc": intake.get("timestamp_utc"),
                             "decision": intake["decision"],
                             "publisher_signature_verified": intake.get("signature_verified")},
        "images": [{k: i[k] for k in ("file", "environments", "sha256", "base")} for i in index["images"]],
        "host": {"built_on": host, "images_built_on": index.get("built_on"),
                 "min_nvidia_driver": min_driver or str((version_tuple(host["nvidia_driver"]) or ("",))[0])},
        "part_bytes": part_bytes,
        "hash": "SHA-256",
        "signature": {"file": SIGNATURE, "over": MANIFEST, "algorithm": "ECDSA P-256 with SHA-256, DER",
                      "public_key_sha256": fingerprint(public)},
        "totals": {"files": len(files), "bytes": sum(f["bytes"] for f in files), "kit_files": len(kit_hashes) + 3},
        "groups": groups,
        "files": files,
    }
    (out / RECORD).write_text(json.dumps(record, indent=1) + "\n")
    (out / FILES).write_text(manifest_lines((f["path"], f["sha256"]) for f in files))
    (out / README).write_text(README_TEXT.format(
        name=cfg["name"], repo_id=cfg["repo_id"], revision=cfg["revision"], commit=commit, files=len(files),
        gb=record["totals"]["bytes"] / 1e9, part=part_bytes, fingerprint=record["signature"]["public_key_sha256"],
        config=config_rel, intake=CONNECTED_INTAKE))
    kit_hashes += [(n, sha256_file(out / n)) for n in (RECORD, FILES, README)]
    (out / MANIFEST).write_text(manifest_lines(kit_hashes))
    sign_manifest(out, private)
    if not signature_ok(out, public):
        raise KitError("the signature written to the kit does not verify")
    log(f"kit: {out}  {len(files)} files, {record['totals']['bytes'] / 1e9:.2f} GB, "
        f"{len(kit_hashes)} kit files, pipeline commit {commit[:12]}")
    log(f"public key (send by a separate path): {public}  SHA-256 {record['signature']['public_key_sha256']}")
    return record


# ---------------------------------------------------------------- verify and assemble


def kit_listing_problems(kit):
    """Compare the files present in a kit with the kit manifest, without hashing."""
    kit = Path(kit)
    listed = read_manifest(kit / MANIFEST)
    present = set(tree_files(kit)) - {MANIFEST, SIGNATURE}
    problems = [f"{p}: listed in the manifest and missing" for p in sorted(set(listed) - present)]
    problems += [f"{p}: in the kit and not listed in the manifest" for p in sorted(present - set(listed))]
    problems += [f"{p}: not a regular file" for p in sorted(present) if (kit / p).is_symlink()]
    return listed, problems


def verify(kit, pubkey=None):
    """Hash every file of a kit against MANIFEST.sha256. Returns (problems, signature result).

    The signature result is True or False when a public key is given and None otherwise.
    """
    kit = Path(kit)
    signed = signature_ok(kit, pubkey) if pubkey else None
    if signed is False:
        return [f"{SIGNATURE} does not verify over {MANIFEST} with the given public key"], False
    listed, problems = kit_listing_problems(kit)
    for path, digest in sorted(listed.items()):
        if (kit / path).is_file() and not (kit / path).is_symlink() and sha256_file(kit / path) != digest:
            problems.append(f"{path}: SHA-256 differs from the manifest")
    return problems, signed


def join(sources, dest):
    """Concatenate files into dest. Returns (SHA-256 of each source, SHA-256 of dest, bytes)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    whole, digests, total = hashlib.sha256(), [], 0
    with open(dest, "wb") as out:
        for src in sources:
            h = hashlib.sha256()
            with open(src, "rb") as f:
                for block in iter(lambda: f.read(CHUNK), b""):
                    out.write(block)
                    h.update(block)
                    whole.update(block)
                    total += len(block)
            digests.append(h.hexdigest())
    return digests, whole.hexdigest(), total


def assemble(kit, dest, pubkey=None, log=print):
    """Write a pipeline directory from a kit. Every part and every joined file is hashed on the way.

    Raises KitError and removes what it wrote when anything differs from the manifests.
    """
    kit, dest = Path(kit), Path(dest)
    signed = signature_ok(kit, pubkey) if pubkey else None
    if signed is False:
        raise KitError(f"{SIGNATURE} does not verify over {MANIFEST} with the given public key")
    listed, problems = kit_listing_problems(kit)
    if problems:
        raise KitError("; ".join(problems[:10]))
    for name in (RECORD, FILES, README):
        if sha256_file(kit / name) != listed.get(name):
            raise KitError(f"{name}: SHA-256 differs from the manifest")
    record = json.loads((kit / RECORD).read_text())
    if record.get("kit_format") != KIT_FORMAT:
        raise KitError(f"kit format {record.get('kit_format')} is not supported by this script ({KIT_FORMAT})")
    expected = read_manifest(kit / FILES)
    if set(expected) != {f["path"] for f in record["files"]}:
        raise KitError(f"{RECORD} and {FILES} list different files")
    if dest.exists() and any(dest.iterdir()):
        raise KitError(f"{dest} exists and is not empty")

    used = set()
    try:
        for f in record["files"]:
            rel = f["path"]
            if not safe_relative(rel):
                raise KitError(f"{rel}: not a path inside the pipeline directory")
            parts = [p["file"] for p in f.get("parts", [])] or [f"payload/{rel}"]
            if any(not safe_relative(p) or not p.startswith("payload/") or p not in listed for p in parts):
                raise KitError(f"{rel}: a part is not listed in the manifest")
            digests, whole, size = join([kit / p for p in parts], dest / rel)
            for p, digest in zip(parts, digests):
                if digest != listed[p]:
                    raise KitError(f"{p}: SHA-256 differs from the manifest")
            if whole != expected[rel] or size != f["bytes"]:
                raise KitError(f"{rel}: the joined file differs from {FILES}")
            if f.get("executable"):
                os.chmod(dest / rel, 0o755)
            used.update(parts)
        unused = {p for p in listed if p.startswith("payload/")} - used
        if unused:
            raise KitError(f"{sorted(unused)[0]}: in the manifest and not part of any file")
        (dest / "kit").mkdir(exist_ok=True)
        for name in (RECORD, FILES, MANIFEST, SIGNATURE):
            shutil.copyfile(kit / name, dest / "kit" / name)
        if pubkey:
            shutil.copyfile(pubkey, dest / "kit" / PUBLIC_KEY)
        (dest / "kit" / "assembly.json").write_text(json.dumps({
            "assembled_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "kit_manifest_sha256": sha256_file(kit / MANIFEST),
            "signature_verified": signed,
            "public_key_sha256": fingerprint(pubkey) if pubkey else None,
            "files": len(record["files"]), "bytes": record["totals"]["bytes"]}, indent=1) + "\n")
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    log(f"assembled {len(record['files'])} files, {record['totals']['bytes'] / 1e9:.2f} GB, into {dest}")
    log("kit signature: " + {True: "verified", None: "not checked (no public key given)"}[signed])
    return record


# ---------------------------------------------------------------- assembled directory


def kit_record(root=ROOT):
    """The kit record of an assembled pipeline directory, or None in a checkout."""
    path = Path(root) / "kit" / RECORD
    return json.loads(path.read_text()) if path.is_file() else None


def check(root=ROOT, groups=None, pubkey=None):
    """Check an assembled pipeline directory against kit/FILES.sha256.

    The chain is: public key, signature, kit manifest, file list, files. Returns a dict with the
    problems found; groups limits the hashing to those groups of the kit record.
    """
    root = Path(root)
    kit = root / "kit"
    record = kit_record(root)
    if record is None:
        return {"problems": [f"no kit record at {kit / RECORD}"]}
    problems = []
    listed = read_manifest(kit / MANIFEST)
    for name in (RECORD, FILES):
        if sha256_file(kit / name) != listed.get(name):
            problems.append(f"kit/{name}: SHA-256 differs from the kit manifest")
    signed = signature_ok(kit, pubkey) if pubkey else None
    if signed is False:
        problems.append("the kit manifest signature does not verify with the given public key")
    expected = read_manifest(kit / FILES)
    checked = 0
    for f in record["files"]:
        if groups and f["group"] not in groups:
            continue
        path = root / f["path"]
        checked += 1
        if not path.is_file():
            problems.append(f"{f['path']}: missing")
        elif sha256_file(path) != expected.get(f["path"]):
            problems.append(f"{f['path']}: SHA-256 differs from the kit file list")
    return {"kit_manifest_sha256": sha256_file(kit / MANIFEST), "signature_verified": signed,
            "public_key_sha256": fingerprint(pubkey) if pubkey else None,
            "files_checked": checked, "groups": sorted(groups) if groups else "all", "problems": problems}


def host_problems(record, driver):
    """Compare the driver of this host with the lowest version the kit names."""
    need = record.get("host", {}).get("min_nvidia_driver")
    if not need:
        return []
    if not driver:
        return [f"no NVIDIA driver found; the kit names {need} or later"]
    if version_tuple(driver) < version_tuple(need):
        return [f"NVIDIA driver {driver} is older than {need}, the lowest version the kit names"]
    return []


# ---------------------------------------------------------------- command line


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("config")
    b.add_argument("--images", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--source", help="pipeline directory that holds models/, data/ and runs/ (this checkout)")
    b.add_argument("--part-size", default="4G")
    b.add_argument("--key", help="private signing key; created when missing (keys/kit.key)")
    b.add_argument("--min-driver", help="lowest NVIDIA driver version to accept on the receiving host")
    b.add_argument("--allow-dirty", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("kit")
    v.add_argument("--pubkey")
    a = sub.add_parser("assemble")
    a.add_argument("kit")
    a.add_argument("dest")
    a.add_argument("--pubkey")
    c = sub.add_parser("check")
    c.add_argument("root", nargs="?", default=str(ROOT))
    c.add_argument("--pubkey")
    h = sub.add_parser("check-host")
    h.add_argument("root", nargs="?", default=str(ROOT))
    args = ap.parse_args(argv)
    try:
        if args.command == "build":
            build(args.config, args.out, args.images, source=args.source, part_bytes=parse_size(args.part_size),
                  key=args.key, min_driver=args.min_driver, allow_dirty=args.allow_dirty)
        elif args.command == "verify":
            problems, signed = verify(args.kit, args.pubkey)
            print("kit signature: " + {True: "verified", False: "FAILED", None: "not checked (no public key given)"}[signed])
            for p in problems[:50]:
                print(f"PROBLEM {p}")
            if problems:
                return 1
            print("every file matches the kit manifest")
        elif args.command == "assemble":
            assemble(args.kit, args.dest, args.pubkey)
        elif args.command == "check":
            result = check(args.root, pubkey=args.pubkey)
            for p in result["problems"][:50]:
                print(f"PROBLEM {p}")
            if result["problems"]:
                return 1
            print(f"{result['files_checked']} files match the kit file list")
        elif args.command == "check-host":
            record = kit_record(args.root)
            if record is None:
                print("not an assembled kit; nothing to check")
                return 0
            driver = host_versions()["nvidia_driver"]
            problems = host_problems(record, driver)
            print(f"NVIDIA driver {driver}; the kit names {record['host'].get('min_nvidia_driver')} or later; "
                  f"images built on driver {(record['host'].get('images_built_on') or {}).get('nvidia_driver')}")
            for p in problems:
                print(f"PROBLEM {p}")
            return 1 if problems else 0
    except KitError as e:
        print(f"kit: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
