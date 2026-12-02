"""Intake in a directory assembled from a handoff kit: rules, file comparison and the record."""
import copy
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _kit_fixture as fx
import _paths  # noqa: F401  puts scripts/ on the path
import kit
import kit_intake

TOOLS = all(shutil.which(t) for t in ("git", "openssl"))


def no_checks(datasets):
    return copy.deepcopy(fx.NO_CHECKS)


class Rules(unittest.TestCase):
    def connected(self):
        def ds(role, repo, name):
            return {"role": role, "repo_id": repo, "revision": fx.DATA_REV, "file": name, "sha256": "0" * 64}
        return {"repo_id": "acme/tiny", "revision": fx.REV, "decision": "ACCEPT",
                "guard": {"repo_id": "acme/guardian", "revision": fx.GUARD_REV,
                          "clean_tool_outputs": ds("guard_clean_tool_outputs", "pub/ds1", "clean.json")},
                "datasets": [ds("domain", "pub/ds1", "a.jsonl"), ds("domain", "pub/ds1", "sub/b.parquet")],
                "heretic_prompt_datasets": [ds("heretic_prompts_harmful", "pub/prompts", "p.parquet")]}

    def test_matching_config_and_record_pass(self):
        self.assertEqual(kit_intake.rule_rejections(fx.CONFIG, self.connected()), [])

    def test_each_rule_rejects(self):
        def cfg(**change):
            return {**copy.deepcopy(fx.CONFIG), **change}
        guard = {**fx.CONFIG["guard"], "revision": "d" * 40}
        datasets = {"domain": {**fx.CONFIG["datasets"]["domain"], "files": ["a.jsonl", "other.jsonl"]}}
        cases = [(cfg(approved_publishers=["other"]), "publisher acme is not on the approved list"),
                 (cfg(revision="main"), "full 40-character commit hash"),
                 (cfg(revision="e" * 40), "the connected intake accepted acme/tiny"),
                 (cfg(guard=guard), "guard model: the config names acme/guardian"),
                 (cfg(datasets=datasets), "other.jsonl at cccccccccccc (domain) is not in the connected intake record"),
                 (cfg(datasets=datasets), "sub/b.parquet (domain) is in the connected intake record and not in the config")]
        for changed, text in cases:
            found = kit_intake.rule_rejections(changed, self.connected())
            self.assertTrue(any(text in f for f in found), (text, found))
        no_guard = {k: v for k, v in fx.CONFIG.items() if k != "guard"}
        self.assertTrue(any("guard model" in f for f in kit_intake.rule_rejections(no_guard, self.connected())))
        review = {**self.connected(), "decision": "REVIEW"}
        self.assertTrue(any("decision REVIEW" in f for f in kit_intake.rule_rejections(fx.CONFIG, review)))


@unittest.skipUnless(TOOLS, "needs git and openssl")
class Intake(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        repo, images = fx.make_source(cls.tmp)
        cls.pub = cls.tmp / "keys" / "kit.pub"
        kit.build(repo / "configs/tiny.json", cls.tmp / "kit", images, repo=repo, part_bytes=1000,
                  key=cls.tmp / "keys" / "kit.key", log=lambda *a: None)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def assembled(self, pubkey=True):
        dest = Path(tempfile.mkdtemp()) / "pipeline"
        self.addCleanup(shutil.rmtree, dest.parent, True)
        kit.assemble(self.tmp / "kit", dest, self.pub if pubkey else None, log=lambda *a: None)
        return dest

    def run_intake(self, root, cfg=fx.CONFIG, checks=no_checks, env=None):
        with mock.patch.dict(os.environ, env or {}, clear=False):
            if env is None:
                os.environ.pop("PIPELINE_KIT_PUBKEY", None)
            return kit_intake.intake(cfg, root, checks)

    def test_a_checkout_is_not_a_kit(self):
        self.assertFalse(kit_intake.active(self.tmp / "repo"))
        self.assertTrue(kit_intake.active(self.assembled()))

    def test_accept_with_the_stored_key(self):
        root = self.assembled()
        record, rejections = self.run_intake(root)
        self.assertEqual(rejections, [])
        self.assertEqual((record["decision"], record["problems"], record["kit"]["findings"]), ("ACCEPT", [], []))
        k = record["kit"]
        self.assertTrue(k["kit_signature_verified"])
        self.assertEqual(k["public_key_sha256"], kit.fingerprint(self.pub))
        self.assertIn("kit/kit.pub", k["public_key_source"])
        self.assertEqual(k["files_hashed_on_this_host"], 2 + 1 + 4)
        self.assertEqual(k["connected_intake"]["decision"], "ACCEPT")
        connected = json.loads((root / kit.CONNECTED_INTAKE).read_text())
        for key in ("repo_id", "revision", "publisher", "license", "signature_verified", "files", "datasets",
                    "heretic_prompt_datasets"):
            self.assertEqual(record[key], connected[key], key)
        self.assertEqual(record["guard"]["files"], connected["guard"]["files"])
        self.assertEqual(record["guard"]["clean_tool_outputs"], connected["guard"]["clean_tool_outputs"])
        self.assertTrue(record["guard"]["signature_verified"])
        self.assertEqual(record["stage"], "intake")
        self.assertNotEqual(record["timestamp_utc"], connected["timestamp_utc"])

    def test_no_key_goes_to_review_and_a_named_key_is_used(self):
        root = self.assembled(pubkey=False)
        record, _ = self.run_intake(root)
        self.assertEqual(record["decision"], "REVIEW")
        self.assertIsNone(record["kit"]["kit_signature_verified"])
        self.assertTrue(any("no public key" in p for p in record["problems"]))
        record, _ = self.run_intake(root, env={"PIPELINE_KIT_PUBKEY": str(self.pub)})
        self.assertEqual((record["decision"], record["kit"]["public_key_source"]), ("ACCEPT", "PIPELINE_KIT_PUBKEY"))
        _, other = kit.ensure_key(self.tmp / "other" / "kit.key")
        record, _ = self.run_intake(root, env={"PIPELINE_KIT_PUBKEY": str(other)})
        self.assertEqual(record["decision"], "REJECT")
        self.assertTrue(any("signature does not verify" in f for f in record["kit"]["findings"]))

    def test_changed_added_and_missing_files_reject(self):
        root = self.assembled()
        with open(root / "models/tiny/stock/model.safetensors", "r+b") as f:
            f.write(b"\xff\xfe\xfd\xfc")
        fx.write(root / fx.GUARD_DIR / "extra.bin", b"x")
        (root / "data/raw/ds1/sub/b.parquet").unlink()
        (root / "scripts/stage.py").write_text("print('changed')\n")
        record, rejections = self.run_intake(root)
        self.assertEqual(rejections, [])
        self.assertEqual(record["decision"], "REJECT")
        found = record["kit"]["findings"]
        for text in ("models/tiny/stock/model.safetensors: SHA-256 differs from the connected intake record",
                     "models/tiny/stock/model.safetensors: SHA-256 differs from the file list of the kit",
                     "extra.bin: on disk and not in the connected intake record",
                     "data/raw/ds1/sub/b.parquet: in the connected intake record and missing on disk",
                     "kit: scripts/stage.py: SHA-256 differs from the kit file list"):
            self.assertTrue(any(text in f for f in found), (text, found))
        self.assertEqual(len(found), 5, found)

    def test_scanner_results_decide_with_the_file_comparison(self):
        root = self.assembled()
        record, _ = self.run_intake(root, checks=lambda d: {**fx.NO_CHECKS, "findings": ["weights: a.bin: pickle"]})
        self.assertEqual(record["decision"], "REJECT")
        self.assertIn("weights: a.bin: pickle", record["kit"]["findings"])
        record, _ = self.run_intake(root, checks=lambda d: {**fx.NO_CHECKS, "problems": ["modelscan: not installed"]})
        self.assertEqual((record["decision"], record["problems"]), ("REVIEW", ["file checks: modelscan: not installed"]))
        seen = []
        self.run_intake(root, checks=lambda d: seen.extend(d) or copy.deepcopy(fx.NO_CHECKS))
        self.assertEqual(sorted(r["file"] for r in seen), ["a.jsonl", "clean.json", "p.parquet", "sub/b.parquet"])

    def test_a_config_for_another_revision_is_rejected_before_any_file_is_read(self):
        root = self.assembled()
        record, rejections = self.run_intake(root, cfg={**fx.CONFIG, "revision": "e" * 40})
        self.assertIsNone(record)
        self.assertTrue(rejections)
        (root / kit.CONNECTED_INTAKE).unlink()
        self.assertEqual(self.run_intake(root)[1], [f"{kit.CONNECTED_INTAKE} is missing"])


if __name__ == "__main__":
    unittest.main()
