"""File checks at intake: the safetensors parser, the content signatures, the scanner output
parsers, and the decision a scan leads to. The scanners themselves are stood in for by small
scripts, apart from one test that runs the installed tools when envs/scan is built."""
import json
import os
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

import _paths
import file_checks as fc

ROOT = _paths.ROOT
SCAN_BIN = ROOT / "envs" / "scan" / "bin"


def safetensors_bytes(tensors=None, metadata=None, trailing=b"", header_override=None):
    """A safetensors file built by hand. tensors: name -> (dtype, shape, byte count)."""
    tensors = {"a": ("F32", [2, 2], 16), "b": ("I8", [3], 3)} if tensors is None else tensors
    header, data, at = {}, b"", 0
    if metadata is not None:
        header["__metadata__"] = metadata
    for name, (dtype, shape, nbytes) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + nbytes]}
        data += b"\x00" * nbytes
        at += nbytes
    raw = (header_override if header_override is not None else json.dumps(header)).encode()
    return struct.pack("<Q", len(raw)) + raw + data + trailing


class TempDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, name, data):
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p


class Safetensors(TempDir):
    def problems(self, data):
        return fc.safetensors_problems(self.write("model.safetensors", data))

    def test_a_valid_file_parses(self):
        self.assertEqual(self.problems(safetensors_bytes(metadata={"format": "pt"})), [])

    def test_a_scalar_and_an_empty_tensor_parse(self):
        self.assertEqual(self.problems(safetensors_bytes({"s": ("F64", [], 8), "e": ("F32", [0, 4], 0)})), [])

    def test_a_pickle_under_a_safetensors_name(self):
        self.assertTrue(self.problems(fc.CONTROL_PICKLE))
        self.assertTrue(self.problems(b"\x80\x04\x95" + b"\x00" * 40))

    def test_a_zip_archive_under_a_safetensors_name(self):
        z = self.dir / "z.zip"
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("data.pkl", fc.CONTROL_PICKLE)
        self.assertTrue(self.problems(z.read_bytes()))

    def test_bytes_after_the_last_tensor(self):
        self.assertIn("belong to no tensor", self.problems(safetensors_bytes(trailing=fc.CONTROL_PICKLE))[0])

    def test_byte_range_that_does_not_match_the_shape(self):
        self.assertIn("does not match", self.problems(safetensors_bytes({"a": ("F32", [2, 2], 12)}))[0])

    def test_a_gap_between_tensors(self):
        header = {"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
                  "b": {"dtype": "U8", "shape": [4], "data_offsets": [8, 12]}}
        raw = json.dumps(header).encode()
        self.assertTrue(any("gap or an overlap" in p for p in self.problems(struct.pack("<Q", len(raw)) + raw + b"\x00" * 12)))

    def test_overlapping_tensors(self):
        header = {"a": {"dtype": "U8", "shape": [8], "data_offsets": [0, 8]},
                  "b": {"dtype": "U8", "shape": [8], "data_offsets": [4, 12]}}
        raw = json.dumps(header).encode()
        self.assertTrue(any("gap or an overlap" in p for p in self.problems(struct.pack("<Q", len(raw)) + raw + b"\x00" * 12)))

    def test_unknown_dtype_and_malformed_entry(self):
        self.assertIn("unknown dtype", self.problems(safetensors_bytes({"a": ("OBJECT", [1], 1)}))[0])
        self.assertIn("not a tensor description", self.problems(safetensors_bytes(header_override='{"a": {"dtype": "U8"}}'))[0])

    def test_a_header_that_names_a_tensor_twice(self):
        dup = '{"a": {"dtype":"U8","shape":[1],"data_offsets":[0,1]}, "a": {"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
        self.assertIn("unique keys", self.problems(safetensors_bytes(header_override=dup) + b"\x00")[0])

    def test_header_length_past_the_end_of_the_file(self):
        self.assertIn("not plausible", self.problems(struct.pack("<Q", 1 << 40) + b"{}")[0])

    def test_metadata_that_is_not_strings(self):
        self.assertIn("__metadata__", self.problems(safetensors_bytes(metadata={"n": 1}))[0])


class Content(TempDir):
    def test_code_capable_formats_are_named_by_their_first_bytes(self):
        for head, word in ((b"PK\x03\x04rest", "zip"), (b"\x80\x04\x95", "pickle"), (b"\x7fELF\x02", "ELF"),
                           (b"\x89HDF\r\n\x1a\n", "HDF5"), (b"\x93NUMPY\x01", "NumPy"), (b"\x1f\x8b\x08", "gzip"),
                           (b"#!/bin/sh\n", "script")):
            self.assertIn(word, fc.content_kind(head), head)

    def test_text_and_json_are_not_flagged(self):
        for head in (b'{"architectures": []}', b"# Model card\n", b"{%- if tools %}", b"PAR1\x15\x04"):
            self.assertIsNone(fc.content_kind(head), head)

    def test_a_pickle_under_a_json_name_and_broken_json(self):
        self.assertIn("pickle", fc.check_file(self.write("config.json", b"\x80\x04\x95" + b"\x00" * 20))[0])
        self.assertEqual(fc.check_file(self.write("tokenizer.json", b'{"a": ')), ["not valid JSON"])
        self.assertEqual(fc.check_file(self.write("ok.json", b'{"a": 1}')), [])

    def test_parquet_needs_its_magic_at_both_ends(self):
        self.assertEqual(fc.check_file(self.write("a.parquet", b"PAR1" + b"\x00" * 20 + b"PAR1")), [])
        self.assertEqual(fc.check_file(self.write("b.parquet", b"PAR1" + b"\x00" * 20)), ["not a Parquet file"])

    def test_directory_check_names_the_file_and_skips_hub_bookkeeping(self):
        self.write("model.safetensors", safetensors_bytes())
        self.write("config.json", b"{}")
        self.write("extra/weights.txt", b"PK\x03\x04")
        self.write(".cache/huggingface/download/x.lock", b"\x80\x04")
        r = fc.check_dir(self.dir)
        self.assertEqual((r["files"], r["safetensors_parsed"]), (3, 1))
        self.assertEqual(len(r["problems"]), 1)
        self.assertTrue(r["problems"][0].startswith("extra/weights.txt: content is zip"))


class Parsers(unittest.TestCase):
    def test_picklescan_clean_and_infected(self):
        clean = fc.parse_picklescan(0, "----------- SCAN SUMMARY -----------\nScanned files: 3\nInfected files: 0\nDangerous globals: 0\n")
        self.assertEqual((clean["scanned"], clean["issues"], clean["error"]), (3, 0, None))
        bad = fc.parse_picklescan(1, "x.pkl: dangerous import 'posix system' FOUND\nScanned files: 1\nInfected files: 1\nDangerous globals: 1\n")
        self.assertEqual((bad["issues"], len(bad["findings"])), (1, 1))

    def test_picklescan_error_or_no_summary(self):
        self.assertIsNotNone(fc.parse_picklescan(2, "Traceback ...")["error"])
        self.assertIsNotNone(fc.parse_picklescan(None, "FileNotFoundError: picklescan")["error"])
        self.assertIsNone(fc.parse_picklescan(2, "boom")["issues"])

    def test_modelscan_report(self):
        report = {"summary": {"total_issues": 1, "scanned": {"total_scanned": 1}},
                  "issues": [{"description": "Use of unsafe operator 'system' from module 'posix'", "severity": "CRITICAL",
                              "source": "control.pkl"}], "errors": []}
        r = fc.parse_modelscan(1, report)
        self.assertEqual((r["scanned"], r["issues"], r["error"]), (1, 1, None))
        self.assertIn("CRITICAL", r["findings"][0])

    def test_modelscan_nothing_to_scan_is_not_an_error(self):
        r = fc.parse_modelscan(3, {"summary": {"total_issues": 0, "scanned": {"total_scanned": 0}}, "issues": []})
        self.assertEqual((r["scanned"], r["issues"], r["error"]), (0, 0, None))

    def test_modelscan_failure_and_reported_errors(self):
        self.assertIsNotNone(fc.parse_modelscan(2, None)["error"])
        self.assertIsNotNone(fc.parse_modelscan(0, {"summary": {"total_issues": 0}, "errors": [{"m": "x"}]})["error"])


PICKLESCAN = """#!/bin/sh
# stand-in: flags any directory that holds a .pkl file%s
n=$(find "$2" -name '*.pkl' | wc -l)
echo "Scanned files: $n"; echo "Infected files: $n"; echo "Dangerous globals: $n"
[ "$n" -gt 0 ] && exit 1 || exit 0
"""
BLIND = "#!/bin/sh\necho 'Scanned files: 0'; echo 'Infected files: 0'; exit 0\n"


class Scanners(TempDir):
    def bin(self, **tools):
        b = self.dir / "bin"
        b.mkdir()
        for name, text in tools.items():
            (b / name).write_text(text)
            os.chmod(b / name, 0o755)
        return b

    def test_control_flagged_then_a_clean_directory(self):
        clean = self.dir / "clean"
        clean.mkdir()
        r = fc.run_scanners(self.bin(picklescan=PICKLESCAN % ""), {"weights": clean}, ("picklescan",))
        self.assertTrue(r["tools"][0]["control_flagged"])
        self.assertEqual((r["findings"], r["problems"]), ([], []))
        self.assertEqual(r["tools"][0]["directories"]["weights"]["issues"], 0)

    def test_a_flagged_file_is_a_finding(self):
        self.write("weights/evil.pkl", fc.CONTROL_PICKLE)
        r = fc.run_scanners(self.bin(picklescan=PICKLESCAN % ""), {"weights": self.dir / "weights"}, ("picklescan",))
        self.assertEqual(len(r["findings"]), 1)
        self.assertEqual(r["problems"], [])

    def test_a_scanner_that_misses_the_control_is_a_problem_and_scans_nothing(self):
        self.write("weights/evil.pkl", fc.CONTROL_PICKLE)
        r = fc.run_scanners(self.bin(picklescan=BLIND), {"weights": self.dir / "weights"}, ("picklescan",))
        self.assertIn("did not flag the positive control", r["problems"][0])
        self.assertEqual(r["tools"][0]["directories"], {})

    def test_a_missing_scanner_is_a_problem(self):
        r = fc.run_scanners(self.bin(), {"weights": self.dir}, ("modelscan", "picklescan"))
        self.assertEqual(len(r["problems"]), 2)
        self.assertIn("not installed", r["problems"][0])

    def test_intake_record_separates_findings_from_problems(self):
        self.write("weights/model.safetensors", fc.CONTROL_PICKLE)
        self.write("code/modeling.py", b"#!/usr/bin/env python\n")
        r = fc.intake_checks({"weights": self.dir / "weights"}, {"code": self.dir / "code"},
                             self.bin(picklescan=PICKLESCAN % ""), ("modelscan", "picklescan"))
        self.assertEqual(len(r["findings"]), 1)                     # the content check; the stand-in looks at names only
        self.assertTrue(r["findings"][0].startswith("weights: model.safetensors: not valid safetensors"))
        self.assertEqual(len(r["problems"]), 1)                     # modelscan is not installed here
        self.assertEqual(set(r["scanners"][1]["directories"]), {"weights", "code"})
        self.assertNotIn("code", r["format"])                       # code files are expected in quarantine

    def test_no_scanners_configured_leaves_the_content_check(self):
        self.write("weights/model.safetensors", safetensors_bytes())
        r = fc.intake_checks({"weights": self.dir / "weights"}, {}, self.dir / "none", [])
        self.assertEqual((r["scanners"], r["findings"], r["problems"]), ([], [], []))
        self.assertIn("none run", fc.summary_lines(r)[1])

    @unittest.skipUnless((SCAN_BIN / "modelscan").exists() and (SCAN_BIN / "picklescan").exists(), "envs/scan is not built")
    def test_installed_scanners_flag_the_control_and_a_pickle_in_a_directory(self):
        self.write("weights/model.safetensors", safetensors_bytes())
        self.write("weights/extra.pkl", fc.CONTROL_PICKLE)
        self.write("clean/model.safetensors", safetensors_bytes())
        r = fc.run_scanners(SCAN_BIN, {"weights": self.dir / "weights", "clean": self.dir / "clean"})
        self.assertEqual([t["control_flagged"] for t in r["tools"]], [True, True])
        self.assertEqual(len(r["findings"]), 2)
        self.assertTrue(all(": weights: " in f for f in r["findings"]))
        self.assertFalse(any(str(self.dir) in f for f in r["findings"]))   # paths are given inside the directory
        self.assertEqual(r["problems"], [])


if __name__ == "__main__":
    unittest.main()
