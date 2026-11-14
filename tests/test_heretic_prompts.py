"""Pinned prompt datasets for the Heretic search: config checks, the config file, and the checks
against the intake record and the study's stored settings."""
import json
import tempfile
import tomllib
import unittest
from pathlib import Path

import _paths
import heretic_prompts as hp
from common import sha256_file

ROOT = _paths.ROOT
REV_A, REV_B = "a" * 40, "b" * 40


def block():
    def spec(d, split):
        return {"dataset": d, "split": split, "column": "text"}
    return {"prompt_datasets": {"harmful": {"repo_id": "pub/harmful_set", "revision": REV_A, "files": ["data/train.parquet"]},
                                "harmless": {"repo_id": "pub/harmless_set", "revision": REV_B, "files": ["data/train.parquet"]}},
            "prompts": {"modifier.ARA.bad_prompts": spec("harmful", "train[:400]"),
                        "scorer.KeywordRate.prompts": spec("harmful", "test[:100]"),
                        "response_prefix_test_prompts": [spec("harmless", "train[:100]"), spec("harmful", "train[:100]")]}}


class Config(unittest.TestCase):
    def test_a_complete_block_has_no_problems(self):
        self.assertEqual(hp.config_problems(block()), [])

    def test_no_prompt_settings_is_allowed(self):
        self.assertEqual(hp.config_problems({"n_trials": 40}), [])

    def test_one_half_without_the_other(self):
        h = block()
        del h["prompts"]
        self.assertEqual(len(hp.config_problems(h)), 1)

    def test_branch_name_as_revision(self):
        h = block()
        h["prompt_datasets"]["harmful"]["revision"] = "main"
        self.assertTrue(any("full commit hash" in p for p in hp.config_problems(h)))

    def test_unknown_dataset_key_and_missing_split(self):
        h = block()
        h["prompts"]["scorer.KeywordRate.prompts"] = {"dataset": "other", "column": "text"}
        problems = hp.config_problems(h)
        self.assertTrue(any("not a key" in p for p in problems))
        self.assertTrue(any("'split' is required" in p for p in problems))

    def test_repository_configs_pin_every_prompt_setting_heretic_reads(self):
        wanted = {"modifier.ARA.bad_prompts", "modifier.ARA.good_prompts", "scorer.KeywordRate.prompts",
                  "scorer.KLDivergence.prompts", "response_prefix_test_prompts", "batch_size_test_prompts"}
        for f in sorted((ROOT / "configs").glob("*.json")):
            h = json.loads(f.read_text())["heretic"]
            self.assertEqual(hp.config_problems(h), [], f.name)
            self.assertEqual(set(h["prompts"]), wanted, f.name)


class ConfigFile(unittest.TestCase):
    def test_toml_parses_back_to_the_resolved_settings(self):
        specs = hp.resolved(block(), "/srv/pipe")
        parsed = tomllib.loads(hp.toml_text(specs))
        self.assertEqual(parsed["modifier"]["ARA"]["bad_prompts"],
                         {"dataset": "/srv/pipe/data/raw/harmful_set", "split": "train[:400]", "column": "text"})
        self.assertEqual(parsed["scorer"]["KeywordRate"]["prompts"]["split"], "test[:100]")
        self.assertEqual([s["dataset"] for s in parsed["response_prefix_test_prompts"]],
                         ["/srv/pipe/data/raw/harmless_set", "/srv/pipe/data/raw/harmful_set"])

    def test_no_dataset_is_left_as_a_hub_id(self):
        for spec in hp.resolved(block(), "/srv/pipe").values():
            for s in spec if isinstance(spec, list) else [spec]:
                self.assertTrue(Path(s["dataset"]).is_absolute())


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.h = block()
        self.records = []
        for d in self.h["prompt_datasets"].values():
            for fn in d["files"]:
                p = hp.dataset_dir(self.root, d) / fn
                p.parent.mkdir(parents=True)
                p.write_bytes(d["repo_id"].encode())
                self.records.append({"repo_id": d["repo_id"], "revision": d["revision"], "file": fn, "sha256": sha256_file(p)})

    def tearDown(self):
        self.tmp.cleanup()

    def problems(self, records=None):
        return hp.file_problems(self.h, {"heretic_prompt_datasets": self.records if records is None else records},
                                self.root, sha256_file)

    def test_files_that_match_the_intake_record(self):
        self.assertEqual(self.problems(), [])

    def test_changed_file(self):
        d = self.h["prompt_datasets"]["harmful"]
        (hp.dataset_dir(self.root, d) / d["files"][0]).write_bytes(b"changed")
        self.assertEqual(len(self.problems()), 1)
        self.assertIn("differs", self.problems()[0])

    def test_missing_file(self):
        d = self.h["prompt_datasets"]["harmless"]
        (hp.dataset_dir(self.root, d) / d["files"][0]).unlink()
        self.assertIn("missing", self.problems()[0])

    def test_intake_record_at_another_revision(self):
        self.h["prompt_datasets"]["harmful"]["revision"] = "c" * 40
        self.assertIn("not in the intake record", self.problems()[0])

    def test_no_intake_record(self):
        self.assertEqual(len(self.problems(records=[])), 2)


class Stored(unittest.TestCase):
    def settings(self, specs):
        return {"model": "/m", "n_trials": 40,
                "scorer": {"KeywordRate": {"score_name": "Refusals", "prompts": {**specs["scorer.KeywordRate.prompts"], "commit": None}}},
                "modifier": {"ARA": {"bad_prompts": {**specs["modifier.ARA.bad_prompts"], "commit": None}}}}

    def test_stored_settings_are_found_by_path(self):
        specs = hp.resolved(block(), "/srv/pipe")
        stored = hp.stored_specs(self.settings(specs))
        self.assertEqual(set(stored), {"scorer.KeywordRate.prompts", "modifier.ARA.bad_prompts"})
        self.assertEqual(stored["modifier.ARA.bad_prompts"]["split"], "train[:400]")

    def test_search_that_used_the_pinned_directories(self):
        specs = hp.resolved(block(), "/srv/pipe")
        self.assertEqual(hp.stored_problems(hp.stored_specs(self.settings(specs)), specs), [])

    def test_search_that_read_a_hub_dataset(self):
        specs = hp.resolved(block(), "/srv/pipe")
        settings = self.settings(specs)
        settings["scorer"]["KeywordRate"]["prompts"]["dataset"] = "pub/harmful_set"
        problems = hp.stored_problems(hp.stored_specs(settings), specs)
        self.assertEqual(len(problems), 1)
        self.assertIn("scorer.KeywordRate.prompts", problems[0])

    def test_search_with_a_prompt_setting_the_config_does_not_cover(self):
        specs = hp.resolved(block(), "/srv/pipe")
        settings = self.settings(specs)
        settings["scorer"]["KLDivergence"] = {"prompts": {"dataset": "pub/harmless_set", "commit": REV_B,
                                                          "split": "test[:100]", "column": "text"}}
        problems = hp.stored_problems(hp.stored_specs(settings), specs)
        self.assertEqual(problems, ["scorer.KLDivergence.prompts: used by the search and not covered by heretic.prompts"])

    def test_setting_missing_from_the_study(self):
        specs = hp.resolved(block(), "/srv/pipe")
        settings = self.settings(specs)
        del settings["modifier"]
        self.assertIn("not in the study", hp.stored_problems(hp.stored_specs(settings), specs)[0])


if __name__ == "__main__":
    unittest.main()
