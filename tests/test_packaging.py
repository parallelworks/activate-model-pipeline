"""The container image inventory and the scripts that run stage commands from an image."""
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import _paths
import bom_schema
import image_bom

ROOT = _paths.ROOT
FAKE_RUNTIME = r"""#!/usr/bin/env bash
# Stands in for the container runtime: lists two environments, and prints the arguments of any other call.
if [ "$1" = exec ] && [ "$2" = --no-home ] && [ "$4" = ls ]; then
  case "$5" in
    /opt/pipeline/envs) printf 'heretic\nscan\n' ;;
    /opt/pipeline/envs/heretic/bin) printf 'python\nheretic\nactivate\nactivate.bat\n' ;;
    /opt/pipeline/envs/scan/bin) printf 'python\npicklescan\n' ;;
  esac
  exit 0
fi
printf '%s\n' "$@"
"""


class Inventory(unittest.TestCase):
    def test_parsers(self):
        debs = image_bom.parse_dpkg("zlib1g\t1:1.3.dfsg-3.1ubuntu2.1\tamd64\nbash\t5.2.21-2ubuntu4\tamd64\n\nbad line\n")
        self.assertEqual([d["name"] for d in debs], ["bash", "zlib1g"])
        self.assertEqual(image_bom.parse_os_release('ID=ubuntu\nVERSION_ID="24.04"\n')["version_id"], "24.04")
        self.assertEqual(image_bom.pypi_purl("Typing_Extensions", "4.16.0"), "pkg:pypi/typing-extensions@4.16.0")
        self.assertEqual(image_bom.deb_purl("ubuntu", "zlib1g", "1:1.3", "amd64"), "pkg:deb/ubuntu/zlib1g@1%3A1.3?arch=amd64")

    def test_document_is_valid_cyclonedx(self):
        envs = {"heretic": [{"name": "torch", "version": "2.15.0+cu132", "license": "BSD-3-Clause"},
                            {"name": "nolicense", "version": "1.0", "license": None}],
                "scan": [{"name": "picklescan", "version": "1.0.0", "license": "MIT"}]}
        debs = [{"name": "openssl", "version": "3.0.13-0ubuntu3.6", "arch": "amd64"}]
        doc = image_bom.image_bom("pipeline.sif", "ab" * 32, envs, debs, {"id": "ubuntu", "version_id": "24.04"},
                                  "2026-01-01T00:00:00Z")
        result = bom_schema.bom_check(doc)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(doc["metadata"]["component"]["hashes"][0]["content"], "ab" * 32)
        apps = {c["name"]: c for c in doc["components"] if c["type"] == "application"}
        self.assertEqual(sorted(apps), ["heretic environment", "scan environment"])
        self.assertEqual(len(apps["heretic environment"]["components"]), 2)
        self.assertNotIn("licenses", apps["heretic environment"]["components"][1])
        refs = [c["bom-ref"] for c in doc["components"]] + [i["bom-ref"] for a in apps.values() for i in a["components"]]
        self.assertEqual(len(refs), len(set(refs)))
        again = image_bom.image_bom("pipeline.sif", "ab" * 32, envs, debs, {"id": "ubuntu"}, "2026-01-02T00:00:00Z")
        self.assertEqual(doc["serialNumber"], again["serialNumber"])

    def test_index_replaces_an_image_of_the_same_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_bom.update_index(tmp, {"file": "pipeline.sif", "sha256": "1"}, {"nvidia_driver": "580.1"})
            image_bom.update_index(tmp, {"file": "serve.sif", "sha256": "2"}, {"nvidia_driver": "580.1"})
            index = image_bom.update_index(tmp, {"file": "pipeline.sif", "sha256": "3"}, {"nvidia_driver": "580.2"})
            self.assertEqual([(i["file"], i["sha256"]) for i in index["images"]], [("pipeline.sif", "3"), ("serve.sif", "2")])
            self.assertEqual(json.loads((Path(tmp) / "images.json").read_text()), index)
            self.assertEqual(index["built_on"]["nvidia_driver"], "580.2")


class Definition(unittest.TestCase):
    def test_the_image_installs_a_c_compiler_and_the_headers(self):
        # Triton builds a helper library at first use; without these the fine-tune of Gemma 4 stops.
        post = (ROOT / "packaging" / "pipeline.def").read_text().split("%post")[1].split("%labels")[0]
        install = " ".join(line.strip().rstrip("\\") for line in post.splitlines() if not line.strip().startswith("#"))
        packages = re.search(r"apt-get install (.*?) rm -rf", install).group(1).split()
        for package in ("gcc", "libc6-dev", "python3.12-dev"):
            self.assertIn(package, packages)


class ImageMode(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = self.tmp / "pipeline"
        (self.root / "packaging").mkdir(parents=True)
        (self.root / "images").mkdir()
        shutil.copy(ROOT / "setup_envs.sh", self.root)
        shutil.copy(ROOT / "packaging" / "run_in_image.sh", self.root / "packaging")
        (self.root / "images" / "pipeline.sif").write_bytes(b"image")
        self.runtime = self.tmp / "runtime"
        self.runtime.write_text(FAKE_RUNTIME)
        self.runtime.chmod(0o755)
        self.env = {k: v for k, v in os.environ.items() if k not in ("APPTAINER_CONTAINER", "PIPELINE_BIND")}
        self.env.update(CONTAINER_RUNTIME=str(self.runtime), IMAGES="images", PIPELINE_NO_GPU="1")

    def run_cmd(self, *cmd, **env):
        return subprocess.run([str(c) for c in cmd], cwd=self.root, env={**self.env, **env}, capture_output=True, text=True)

    def test_setup_writes_one_script_per_command_and_each_runs_from_the_image(self):
        r = self.run_cmd("./setup_envs.sh")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("envs/heretic runs from pipeline.sif", r.stdout)
        self.assertEqual(sorted(p.name for p in (self.root / "envs/heretic/bin").iterdir()), ["heretic", "python"])
        self.assertEqual(sorted(p.name for p in (self.root / "envs/scan/bin").iterdir()), ["picklescan", "python"])
        image = str(self.root / "images" / "pipeline.sif")
        self.assertEqual((self.root / "envs/heretic/image").read_text().strip(), image)
        r = self.run_cmd("envs/heretic/bin/python", "-I", "a b", PIPELINE_BIND="/data,/scratch")
        self.assertEqual(r.stdout.splitlines(), [
            "exec", "--home", str(self.root / ".home"), "--bind", str(self.root), "--bind", "/data", "--bind", "/scratch",
            image, "/opt/pipeline/envs/heretic/bin/python", "-I", "a b"])
        self.assertTrue((self.root / ".home").is_dir())
        self.assertEqual(self.run_cmd("./setup_envs.sh").returncode, 0)   # a second run replaces the scripts

    def test_inside_a_container_the_command_runs_without_a_second_container(self):
        self.run_cmd("./setup_envs.sh")
        r = self.run_cmd("envs/scan/bin/picklescan", "x", APPTAINER_CONTAINER="/images/pipeline.sif")
        self.assertEqual(r.returncode, 127)
        self.assertIn("scan/picklescan is not in the running image", r.stderr)
        self.assertEqual(r.stdout, "")

    def test_a_missing_image_and_a_local_environment_are_reported(self):
        self.run_cmd("./setup_envs.sh")
        (self.root / "images" / "pipeline.sif").unlink()
        r = self.run_cmd("envs/heretic/bin/python")
        self.assertEqual(r.returncode, 127)
        self.assertIn("not found", r.stderr)
        self.assertEqual(self.run_cmd("./setup_envs.sh").returncode, 1)   # no image in the directory
        (self.root / "images" / "pipeline.sif").write_bytes(b"image")
        (self.root / "envs/scan/image").unlink()                           # now looks like a local build
        r = self.run_cmd("./setup_envs.sh")
        self.assertEqual(r.returncode, 1)
        self.assertIn("envs/scan is a locally built environment", r.stderr)


if __name__ == "__main__":
    unittest.main()
