#!/usr/bin/env python3
"""Package inventory of a container image built by packaging/build_images.sh.

Reads the Python packages of every environment and the operating system packages from inside the
image, writes a bill of materials in CycloneDX 1.7 JSON form beside the image, and records the
image in images.json in the same directory. The inventory lists what is installed. It is not a
vulnerability scan; a site runs its own scanner over the image or over this list.

The module uses the standard library only.

Usage: python3 scripts/image_bom.py <image directory> <image file> <environment> [...]
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import quote

ENV_ROOT = "/opt/pipeline/envs"
RUNTIME = os.environ.get("CONTAINER_RUNTIME", "apptainer")

# Runs inside the image with each environment's interpreter.
PROBE = r"""
import importlib.metadata as m, json
out = []
for d in m.distributions():
    md = d.metadata
    lic = (md.get("License-Expression") or "").strip()
    if not lic:
        lines = (md.get("License") or "").strip().splitlines()
        lic = lines[0].strip() if lines else ""
    if not lic or len(lic) > 100:
        named = [c.split("::")[-1].strip() for c in (md.get_all("Classifier") or []) if c.startswith("License ::")]
        lic = named[0] if named else ""
    out.append({"name": md["Name"], "version": d.version, "license": lic or None})
print(json.dumps(sorted(out, key=lambda p: p["name"].lower())))
"""


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def in_image(image, *cmd):
    r = subprocess.run([RUNTIME, "exec", "--no-home", str(image), *cmd], capture_output=True, text=True, timeout=600)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd[:2])} failed in {Path(image).name}: {r.stderr.strip()[-300:]}")
    return r.stdout


def python_packages(image, env):
    return json.loads(in_image(image, f"{ENV_ROOT}/{env}/bin/python", "-I", "-c", PROBE))


def parse_dpkg(text):
    out = []
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[0]:
            out.append({"name": parts[0], "version": parts[1], "arch": parts[2]})
    return sorted(out, key=lambda p: p["name"])


def parse_os_release(text):
    pairs = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
    return {k.lower(): v.strip().strip('"') for k, v in pairs.items()}


def pypi_purl(name, version):
    return f"pkg:pypi/{name.lower().replace('_', '-')}@{quote(version, safe='.-_~')}"


def deb_purl(distro, name, version, arch):
    return f"pkg:deb/{distro}/{name}@{quote(version, safe='.-_~')}?arch={arch}"


def image_bom(image_name, digest, envs, debs, os_info, when):
    """A CycloneDX 1.7 document for one image. envs maps an environment name to its package list."""
    distro = os_info.get("id", "linux")
    components = [{"type": "operating-system", "bom-ref": "os", "name": distro,
                   "version": os_info.get("version_id", "unknown")}]
    for p in debs:
        components.append({"type": "library", "bom-ref": f"deb:{p['name']}:{p['arch']}", "name": p["name"],
                           "version": p["version"], "purl": deb_purl(distro, p["name"], p["version"], p["arch"])})
    for env, packages in sorted(envs.items()):
        inner = []
        for p in packages:
            c = {"type": "library", "bom-ref": f"env:{env}:{p['name'].lower()}", "name": p["name"],
                 "version": p["version"], "purl": pypi_purl(p["name"], p["version"])}
            if p.get("license"):
                c["licenses"] = [{"license": {"name": p["license"]}}]
            inner.append(c)
        components.append({"type": "application", "bom-ref": f"env:{env}", "name": f"{env} environment",
                           "description": f"Python virtual environment at {ENV_ROOT}/{env}, installed from "
                                          f"envs/{env}.lock.txt", "components": inner})
    return {
        "bomFormat": "CycloneDX", "specVersion": "1.7",
        "serialNumber": f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, 'sha256:' + digest)}", "version": 1,
        "metadata": {
            "timestamp": when,
            "component": {"type": "container", "bom-ref": "image", "name": image_name,
                          "hashes": [{"alg": "SHA-256", "content": digest}]},
        },
        "components": components,
    }


def update_index(directory, entry, host):
    """Add or replace one image in images.json and return the index."""
    path = Path(directory) / "images.json"
    index = json.loads(path.read_text()) if path.exists() else {"images": []}
    index["images"] = sorted([i for i in index["images"] if i["file"] != entry["file"]] + [entry],
                             key=lambda i: i["file"])
    index["built_on"] = host
    path.write_text(json.dumps(index, indent=2) + "\n")
    return index


def tool_output(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = r.stdout.strip().splitlines()
    return lines[0].strip() if r.returncode == 0 and lines else None


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    directory, name, envs = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    image = directory / name
    digest = sha256_file(image)
    when = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    packages = {env: python_packages(image, env) for env in envs}
    debs = parse_dpkg(in_image(image, "dpkg-query", "-W", "-f", "${Package}\\t${Version}\\t${Architecture}\\n"))
    os_info = parse_os_release(in_image(image, "cat", "/etc/os-release"))
    bom = image_bom(name, digest, packages, debs, os_info, when)
    bom_file = f"{name}.cdx.json"
    (directory / bom_file).write_text(json.dumps(bom, indent=1) + "\n")
    entry = {"file": name, "environments": envs, "bytes": image.stat().st_size, "sha256": digest,
             "base": os.environ.get("BASE", "ubuntu:24.04"), "built_utc": when, "bill_of_materials": bom_file,
             "python_packages": {env: len(p) for env, p in packages.items()}, "os_packages": len(debs)}
    host = {"container_runtime": tool_output([RUNTIME, "--version"]),
            "nvidia_driver": tool_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])}
    update_index(directory, entry, host)
    print(f"{name}: {entry['bytes'] / 1e9:.2f} GB, sha256 {digest[:16]}, "
          f"{sum(entry['python_packages'].values())} Python packages in {len(envs)} environments, "
          f"{len(debs)} operating system packages")
    print(f"bill of materials: {directory / bom_file}")


if __name__ == "__main__":
    main()
