"""The handoff kit: parts, manifests, signature, assembly and the checks on an assembled directory."""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import _kit_fixture as fx
import _paths
import kit

TOOLS = all(shutil.which(t) for t in ("git", "openssl"))
QUIET = {"log": lambda *a: None}


class Small(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(kit.parse_size("4G"), 4 << 30)
        self.assertEqual(kit.parse_size("500m"), 500 << 20)
        self.assertEqual(kit.parse_size("1024"), 1024)
        for bad in ("", "0", "4GB", "-1", "1.5G"):
            with self.assertRaises(kit.KitError):
                kit.parse_size(bad)

    def test_store_cuts_a_file_into_parts_that_join_to_the_same_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for size, expected in ((0, 1), (10, 1), (1000, 1), (1001, 2), (2000, 2), (2500, 3)):
                data = os.urandom(size)
                src = fx.write(tmp / "src.bin", data)
                out = tmp / f"out{size}"
                total, digest, parts = kit.store(src, out / "f.bin", 1000)
                self.assertEqual((total, digest, len(parts)), (size, fx.digest(src), expected))
                self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(n for n, _, _ in parts))
                self.assertEqual(parts[0][0], "f.bin" if expected == 1 else "f.bin.part-0000")
                self.assertEqual(b"".join((out / n).read_bytes() for n, _, _ in parts), data)
                self.assertTrue(all(n <= 1000 for _, n, _ in parts))

    def test_manifest_lines_round_trip_and_reject_other_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m"
            path.write_text(kit.manifest_lines([("b/x y.txt", "1" * 64), ("a", "0" * 64)]))
            self.assertEqual(kit.read_manifest(path), {"a": "0" * 64, "b/x y.txt": "1" * 64})
            path.write_text("not a hash line\n")
            with self.assertRaises(kit.KitError):
                kit.read_manifest(path)

    def test_paths_that_leave_the_directory_are_refused(self):
        for bad in ("../x", "/etc/passwd", "a/../../b", "a\nb", ""):
            self.assertFalse(kit.safe_relative(bad), bad)
        self.assertTrue(kit.safe_relative("models/tiny/stock/model.safetensors"))

    def test_host_driver_check(self):
        record = {"host": {"min_nvidia_driver": "580"}}
        self.assertEqual(kit.host_problems(record, "580.178.04"), [])
        self.assertEqual(kit.host_problems(record, "600.1"), [])
        self.assertEqual(len(kit.host_problems(record, "535.230.02")), 1)
        self.assertEqual(len(kit.host_problems(record, None)), 1)
        self.assertEqual(kit.host_problems({"host": {"min_nvidia_driver": ""}}, None), [])


@unittest.skipUnless(TOOLS, "needs git and openssl")
class Kit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.repo, cls.images = fx.make_source(cls.tmp)
        cls.key = cls.tmp / "keys" / "kit.key"
        cls.pub = cls.tmp / "keys" / "kit.pub"
        cls.kit = cls.tmp / "kit"
        cls.record = kit.build(cls.repo / "configs/tiny.json", cls.kit, cls.images, repo=cls.repo, part_bytes=1000,
                               key=cls.key, **QUIET)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def copy(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        shutil.copytree(self.kit, d / "kit")
        return d / "kit"

    def build(self, repo=None, **kw):
        out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, out, True)
        repo = repo or self.repo
        return kit.build(repo / "configs/tiny.json", out / "kit", self.images, repo=repo, part_bytes=1000,
                         key=self.key, **QUIET, **kw)

    def source_copy(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        shutil.copytree(self.repo, d / "repo")
        return d / "repo"

    def test_kit_holds_the_accepted_files_in_parts_and_verifies(self):
        r = self.record
        by_path = {f["path"]: f for f in r["files"]}
        self.assertEqual(r["pipeline"]["commit"], subprocess.run(
            ["git", "-C", str(self.repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
        self.assertEqual(r["model"], {"repo_id": "acme/tiny", "revision": fx.REV})
        self.assertEqual(r["host"]["images_built_on"]["nvidia_driver"], "580.10")
        self.assertEqual({f["group"] for f in r["files"]}, {"repository", "weights", "guard model", "datasets", "images", "records"})
        self.assertEqual(len(by_path["models/tiny/stock/model.safetensors"]["parts"]), 3)
        self.assertEqual(len(by_path["images/pipeline.sif"]["parts"]), 3)
        self.assertNotIn("parts", by_path["models/tiny/stock/config.json"])
        self.assertTrue(by_path["run.sh"]["executable"])
        self.assertNotIn("runs/tiny/intake.json", by_path)
        self.assertIn(kit.CONNECTED_INTAKE, by_path)
        self.assertTrue((self.kit / "payload/models/tiny/stock/model.safetensors.part-0002").is_file())
        self.assertFalse((self.kit / "payload/models/tiny/stock/model.safetensors").exists())
        self.assertFalse(list(self.kit.rglob("*.key")) + list(self.kit.rglob("*.pub")))
        self.assertEqual(kit.verify(self.kit, self.pub), ([], True))
        self.assertEqual(kit.verify(self.kit), ([], None))
        self.assertEqual(r["signature"]["public_key_sha256"], kit.fingerprint(self.pub))
        self.assertIn(r["signature"]["public_key_sha256"], (self.kit / "README.txt").read_text())

    def test_standard_tools_check_the_kit(self):
        if shutil.which("sha256sum"):
            r = subprocess.run(["sha256sum", "-c", "--quiet", kit.MANIFEST], cwd=self.kit, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r = subprocess.run(["openssl", "dgst", "-sha256", "-verify", str(self.pub), "-signature",
                            str(self.kit / kit.SIGNATURE), str(self.kit / kit.MANIFEST)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_build_refuses_a_record_that_is_not_an_accept(self):
        repo = self.source_copy()
        path = repo / "runs/tiny/intake.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "decision": "REVIEW"}))
        with self.assertRaisesRegex(kit.KitError, "REVIEW"):
            self.build(repo)

    def test_build_refuses_weights_that_differ_from_the_intake_record(self):
        repo = self.source_copy()
        with open(repo / "models/tiny/stock/model.safetensors", "r+b") as f:
            f.write(b"\x00\x01\x02")
        with self.assertRaisesRegex(kit.KitError, "model.safetensors: SHA-256 differs"):
            self.build(repo)

    def test_build_refuses_a_missing_dataset_file_and_a_changed_checkout(self):
        repo = self.source_copy()
        (repo / "data/raw/prompts/p.parquet").unlink()
        with self.assertRaisesRegex(kit.KitError, "p.parquet"):
            self.build(repo)
        repo = self.source_copy()
        (repo / "README.md").write_text("changed\n")
        with self.assertRaisesRegex(kit.KitError, "uncommitted"):
            self.build(repo)
        self.assertTrue(self.build(repo, allow_dirty=True)["pipeline"]["uncommitted_changes"])

    def test_verify_finds_a_changed_an_added_and_a_missing_file(self):
        k = self.copy()
        part = k / "payload/models/tiny/stock/model.safetensors.part-0001"
        part.write_bytes(part.read_bytes()[:-1] + b"\x00" if part.read_bytes()[-1:] != b"\x00" else part.read_bytes()[:-1] + b"\x01")
        (k / "payload/extra.py").write_text("x")
        (k / "payload/README.md").unlink()
        problems, signed = kit.verify(k, self.pub)
        self.assertTrue(signed)
        self.assertEqual(len(problems), 3, problems)
        for text in ("part-0001: SHA-256 differs", "extra.py: in the kit and not listed", "README.md: listed in the manifest and missing"):
            self.assertTrue(any(text in p for p in problems), text)

    def test_a_changed_manifest_or_another_key_fails_the_signature(self):
        k = self.copy()
        with open(k / kit.MANIFEST, "a") as f:
            f.write("0" * 64 + "  payload/added\n")
        self.assertEqual(kit.verify(k, self.pub)[1], False)
        _, other = kit.ensure_key(self.tmp / "other" / "kit.key")
        self.assertEqual(kit.verify(self.kit, other)[1], False)
        with self.assertRaisesRegex(kit.KitError, "does not verify"):
            kit.assemble(self.kit, self.tmp / "never", other, **QUIET)
        self.assertFalse((self.tmp / "never").exists())

    def assembled(self, pubkey=True):
        dest = Path(tempfile.mkdtemp()) / "pipeline"
        self.addCleanup(shutil.rmtree, dest.parent, True)
        kit.assemble(self.kit, dest, self.pub if pubkey else None, **QUIET)
        return dest

    def test_assembled_directory_equals_the_source(self):
        dest = self.assembled()
        for f in self.record["files"]:
            src = self.repo / ("runs/tiny/intake.json" if f["path"] == kit.CONNECTED_INTAKE else f["path"])
            if f["group"] == "images":
                src = self.images / Path(f["path"]).name
            self.assertEqual((dest / f["path"]).read_bytes(), src.read_bytes(), f["path"])
        self.assertTrue(os.access(dest / "run.sh", os.X_OK))
        self.assertFalse(os.access(dest / "README.md", os.X_OK))
        self.assertFalse(list(dest.rglob("*.part-*")))
        self.assertEqual(sorted(p.name for p in (dest / "kit").iterdir()),
                         sorted([kit.RECORD, kit.FILES, kit.MANIFEST, kit.SIGNATURE, "assembly.json", kit.PUBLIC_KEY,
                                 "intake.connected.json"]))
        assembly = json.loads((dest / "kit/assembly.json").read_text())
        self.assertTrue(assembly["signature_verified"])
        self.assertEqual(assembly["public_key_sha256"], kit.fingerprint(self.pub))
        self.assertEqual(kit.check(dest, pubkey=self.pub)["problems"], [])
        self.assertEqual(kit.kit_record(dest)["name"], "tiny")
        if shutil.which("sha256sum"):
            r = subprocess.run(["sha256sum", "-c", "--quiet", "kit/" + kit.FILES], cwd=dest, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_assembly_without_a_key_records_that_the_signature_was_not_checked(self):
        dest = self.assembled(pubkey=False)
        self.assertIsNone(json.loads((dest / "kit/assembly.json").read_text())["signature_verified"])
        self.assertFalse((dest / "kit" / kit.PUBLIC_KEY).exists())

    def test_assembly_stops_on_a_changed_part_and_leaves_nothing(self):
        k = self.copy()
        part = k / "payload/images/pipeline.sif.part-0002"
        part.write_bytes(bytes(len(part.read_bytes())))
        dest = k.parent / "pipeline"
        with self.assertRaisesRegex(kit.KitError, "pipeline.sif.part-0002: SHA-256 differs"):
            kit.assemble(k, dest, **QUIET)
        self.assertFalse(dest.exists())

    def test_assembly_refuses_an_added_file_and_a_path_outside_the_directory(self):
        k = self.copy()
        (k / "payload/scripts/added.py").write_text("x")
        with self.assertRaisesRegex(kit.KitError, "added.py: in the kit and not listed"):
            kit.assemble(k, k.parent / "pipeline", **QUIET)
        # A kit whose own record points outside the destination, with manifests rewritten to match.
        k = self.copy()
        record = json.loads((k / kit.RECORD).read_text())
        target = next(f for f in record["files"] if f["path"] == "README.md")
        target["path"] = "../escaped.md"
        (k / kit.RECORD).write_text(json.dumps(record))
        (k / kit.FILES).write_text(kit.manifest_lines((f["path"], f["sha256"]) for f in record["files"]))
        listed = kit.read_manifest(k / kit.MANIFEST)
        listed.update({n: kit.sha256_file(k / n) for n in (kit.RECORD, kit.FILES)})
        (k / kit.MANIFEST).write_text(kit.manifest_lines(listed.items()))
        with self.assertRaisesRegex(kit.KitError, "not a path inside"):
            kit.assemble(k, k.parent / "pipeline", **QUIET)
        self.assertFalse((k.parent / "escaped.md").exists())

    def test_check_finds_a_file_changed_after_assembly(self):
        dest = self.assembled()
        (dest / "scripts/stage.py").write_text("print('changed')\n")
        (dest / "models/tiny/stock/config.json").unlink()
        result = kit.check(dest, pubkey=self.pub)
        self.assertEqual(len(result["problems"]), 2, result["problems"])
        self.assertEqual(len(kit.check(dest, groups={"repository"})["problems"]), 1)
        self.assertEqual(kit.check(dest, groups={"images"})["problems"], [])
        (dest / "kit" / kit.FILES).write_text("")
        self.assertTrue(any("FILES.sha256: SHA-256 differs from the kit manifest" in p for p in kit.check(dest)["problems"]))

    def test_release_reads_the_commit_from_the_kit_record(self):
        release = _paths.load_script("07_release.py")
        dest = self.assembled()
        version = release.pipeline_version(dest)
        self.assertEqual(version["commit"], self.record["pipeline"]["commit"])
        self.assertIs(version["uncommitted_changes"], False)
        with tempfile.TemporaryDirectory() as empty:
            self.assertEqual(release.pipeline_version(empty)["commit"], "unknown")


if __name__ == "__main__":
    unittest.main()
