"""Check of a served file and its engine build against the served block of a config."""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _paths  # noqa: F401
import check_served as cs


class Check(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.file = root / "model-Q4.gguf"
        self.file.write_bytes(b"weights")
        (root / "build").mkdir()
        self.engine = root / "build" / "llama-server"
        self.engine.write_bytes(b"executable")
        (root / "build" / "libllama.so").write_bytes(b"library")
        self.served = {"file": "model-Q4.gguf", "sha256": hashlib.sha256(b"weights").hexdigest()}

    def results(self, served, engine=None):
        return [ok for _, ok, _ in cs.check(served, self.file, engine)]

    def test_a_file_with_the_configs_name_and_hash_passes(self):
        self.assertEqual(self.results(self.served), [True, True])

    def test_a_changed_file_and_another_name_fail(self):
        self.assertEqual(self.results({**self.served, "sha256": "0" * 64}), [True, False])
        self.assertEqual(self.results({**self.served, "file": "model-Q8.gguf"}), [False, True])

    def test_an_engine_without_a_pin_is_a_note_with_its_digest(self):
        name, ok, detail = cs.check(self.served, self.file, self.engine)[-1]
        self.assertIsNone(ok)
        self.assertEqual(detail, cs.engine_digest(self.engine))

    def test_the_engine_digest_covers_the_libraries_beside_the_executable(self):
        pinned = {**self.served, "engine_sha256": cs.engine_digest(self.engine)}
        self.assertEqual(self.results(pinned, self.engine), [True, True, True])
        (self.engine.parent / "libllama.so").write_bytes(b"another library")
        self.assertEqual(self.results(pinned, self.engine), [True, True, False])


class Command(unittest.TestCase):
    def run_main(self, served, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            file, config = Path(tmp) / "model.gguf", Path(tmp) / "cfg.json"
            file.write_bytes(b"weights")
            config.write_text(json.dumps({"name": "m", **({"served": served} if served else {})}))
            printed = io.StringIO()
            with mock.patch("sys.argv", ["check_served.py", str(config), "--file", str(file), *extra]), \
                    contextlib.redirect_stdout(printed):
                try:
                    cs.main()
                    code = 0
                except SystemExit as stop:
                    code = stop.code
        return code, printed.getvalue()

    def test_a_matching_file_exits_0_and_a_changed_one_exits_6(self):
        good = {"file": "model.gguf", "sha256": hashlib.sha256(b"weights").hexdigest()}
        self.assertEqual(self.run_main(good)[0], 0)
        code, printed = self.run_main({**good, "sha256": "1" * 64})
        self.assertEqual(code, 6)
        self.assertIn("FAIL  file hash equals the config's", printed)

    def test_a_config_without_a_served_block_and_a_missing_engine_exit_2(self):
        self.assertEqual(self.run_main(None)[0], 2)
        good = {"file": "model.gguf", "sha256": hashlib.sha256(b"weights").hexdigest()}
        code, printed = self.run_main(good, "--engine", "/no/such/llama-server")
        self.assertEqual((code, printed.strip()), (2, "not a file: /no/such/llama-server"))


if __name__ == "__main__":
    unittest.main()
