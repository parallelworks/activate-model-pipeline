"""Tensor-by-tensor LoRA merge (scripts/merge_adapter.py) on small synthetic weights."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

import _paths  # noqa: F401
import merge_adapter as ma

Q = "model.layers.0.self_attn.q_proj"
D = "model.layers.1.mlp.down_proj"


def weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"model.embed_tokens.weight": torch.randn(10, 4, generator=g).to(torch.bfloat16),
            Q + ".weight": torch.randn(4, 4, generator=g).to(torch.bfloat16),
            D + ".weight": torch.randn(4, 6, generator=g).to(torch.bfloat16),
            "model.norm.weight": torch.ones(4, dtype=torch.bfloat16)}


def adapter(rank=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    return {f"base_model.model.{Q}.lora_A.weight": torch.randn(rank, 4, generator=g),
            f"base_model.model.{Q}.lora_B.weight": torch.randn(4, rank, generator=g),
            f"base_model.model.{D}.lora_A.weight": torch.randn(rank, 6, generator=g),
            f"base_model.model.{D}.lora_B.weight": torch.randn(4, rank, generator=g)}


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base, self.lora, self.out = self.root / "base", self.root / "lora", self.root / "out"

    def write_base(self, w=None, sharded=True):
        self.base.mkdir()
        w = w or weights()
        keys = sorted(w)
        files = ({"model-00001-of-00002.safetensors": keys[:2], "model-00002-of-00002.safetensors": keys[2:]}
                 if sharded else {"model.safetensors": keys})
        for name, ks in files.items():
            save_file({k: w[k] for k in ks}, str(self.base / name), metadata={"format": "pt"})
        if sharded:
            index = {"metadata": {}, "weight_map": {k: n for n, ks in files.items() for k in ks}}
            (self.base / "model.safetensors.index.json").write_text(json.dumps(index))
        (self.base / "config.json").write_text("{}")
        (self.base / "chat_template.jinja").write_text("template")
        (self.base / "tokenizer.json").write_text("{}")
        (self.base / "model.sig").write_text("signature of the base")
        (self.base / "parser.py").write_text("print('code')")
        return w

    def write_adapter(self, tensors=None, **config):
        self.lora.mkdir()
        tensors = tensors or adapter()
        save_file(tensors, str(self.lora / "adapter_model.safetensors"))
        (self.lora / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "lora_alpha": 2, "r": 2, **config}))
        return tensors

    def merged(self):
        out = {}
        for f in sorted(self.out.glob("*.safetensors")):
            out.update(load_file(str(f)))
        return out

    def expected(self, w, t, module, scale):
        a, b = t[f"base_model.model.{module}.lora_A.weight"], t[f"base_model.model.{module}.lora_B.weight"]
        return (w[module + ".weight"].float() + scale * (b @ a)).to(torch.bfloat16)


class Merge(Case):
    def test_adapted_matrices_get_the_update_and_the_rest_are_unchanged(self):
        w, t = self.write_base(), self.write_adapter()
        record = ma.merge(self.base, self.lora, self.out)
        got = self.merged()
        self.assertEqual(set(got), set(w))
        for module in (Q, D):
            self.assertTrue(torch.equal(got[module + ".weight"], self.expected(w, t, module, 1.0)))
            self.assertFalse(torch.equal(got[module + ".weight"], w[module + ".weight"]))
        for key in ("model.embed_tokens.weight", "model.norm.weight"):
            self.assertTrue(torch.equal(got[key], w[key]))
        self.assertEqual((record["matrices_merged"], record["tensors"], record["shards"], record["scales"]), (2, 4, 2, [1.0]))

    def test_shard_names_and_dtype_are_kept(self):
        self.write_base()
        self.write_adapter()
        ma.merge(self.base, self.lora, self.out)
        self.assertEqual(sorted(p.name for p in self.out.glob("*.safetensors")),
                         sorted(p.name for p in self.base.glob("*.safetensors")))
        self.assertEqual({v.dtype for v in self.merged().values()}, {torch.bfloat16})

    def test_the_header_and_the_size_of_each_shard_are_kept(self):
        self.write_base()
        self.write_adapter()
        ma.merge(self.base, self.lora, self.out)
        for source in self.base.glob("*.safetensors"):
            a, b = source.read_bytes(), (self.out / source.name).read_bytes()
            n = 8 + int.from_bytes(a[:8], "little")
            self.assertEqual((a[:n], len(a)), (b[:n], len(b)))
            self.assertNotEqual(a, b)

    def test_tensors_larger_than_the_copy_chunk_are_copied_whole(self):
        w = weights()
        w["model.empty.weight"] = torch.zeros(0, 4, dtype=torch.bfloat16)
        self.write_base(w)
        t = self.write_adapter()
        chunk = ma.CHUNK
        self.addCleanup(setattr, ma, "CHUNK", chunk)
        ma.CHUNK = 7   # the embedding below is 80 bytes
        ma.merge(self.base, self.lora, self.out)
        got = self.merged()
        self.assertEqual(set(got), set(w))
        for key in ("model.embed_tokens.weight", "model.norm.weight"):
            self.assertTrue(torch.equal(got[key], w[key]))
        self.assertEqual(tuple(got["model.empty.weight"].shape), (0, 4))
        self.assertTrue(torch.equal(got[Q + ".weight"], self.expected(w, t, Q, 1.0)))

    def test_a_single_file_model_without_an_index_is_merged(self):
        w, t = self.write_base(sharded=False), self.write_adapter()
        record = ma.merge(self.base, self.lora, self.out)
        self.assertEqual(record["shards"], 1)
        self.assertTrue(torch.equal(self.merged()[Q + ".weight"], self.expected(w, t, Q, 1.0)))

    def test_scale_is_alpha_over_the_rank_of_the_matrices(self):
        w = self.write_base()
        t = self.write_adapter(adapter(rank=4), lora_alpha=2, r=16)   # r in the config is not what is read
        record = ma.merge(self.base, self.lora, self.out)
        self.assertEqual(record["scales"], [0.5])
        self.assertTrue(torch.equal(self.merged()[Q + ".weight"], self.expected(w, t, Q, 0.5)))

    def test_a_rank_stabilized_adapter_uses_the_square_root(self):
        w = self.write_base()
        t = self.write_adapter(adapter(rank=4), lora_alpha=4, use_rslora=True)
        record = ma.merge(self.base, self.lora, self.out)
        self.assertEqual((record["scales"], record["rank_stabilized"]), ([4 / math.sqrt(4)], True))
        self.assertTrue(torch.equal(self.merged()[D + ".weight"], self.expected(w, t, D, 2.0)))

    def test_alpha_pattern_applies_to_the_modules_it_names(self):
        w = self.write_base()
        t = self.write_adapter(alpha_pattern={"down_proj": 6})
        record = ma.merge(self.base, self.lora, self.out)
        self.assertEqual(record["scales"], [1.0, 3.0])
        got = self.merged()
        self.assertTrue(torch.equal(got[Q + ".weight"], self.expected(w, t, Q, 1.0)))
        self.assertTrue(torch.equal(got[D + ".weight"], self.expected(w, t, D, 3.0)))

    def test_keys_without_the_peft_prefix_are_accepted(self):
        w = self.write_base()
        t = adapter()
        self.write_adapter({k[len(ma.PREFIX):]: v for k, v in t.items()})
        ma.merge(self.base, self.lora, self.out)
        self.assertTrue(torch.equal(self.merged()[Q + ".weight"], self.expected(w, t, Q, 1.0)))

    def test_an_existing_output_directory_is_replaced(self):
        self.write_base()
        self.write_adapter()
        self.out.mkdir()
        (self.out / "stale.safetensors").write_text("old")
        ma.merge(self.base, self.lora, self.out)
        self.assertFalse((self.out / "stale.safetensors").exists())


class CopiedFiles(Case):
    def test_only_the_listed_files_are_copied(self):
        self.write_base()
        self.write_adapter()
        record = ma.merge(self.base, self.lora, self.out)
        names = sorted(p.name for p in self.out.iterdir() if p.suffix != ".safetensors")
        self.assertEqual(names, ["chat_template.jinja", "config.json", "model.safetensors.index.json", "tokenizer.json"])
        self.assertEqual(sorted(record["files_copied_from_base"]), names)
        self.assertEqual((self.out / "chat_template.jinja").read_text(), "template")


class Refusals(Case):
    def refuse(self, text):
        with self.assertRaises(ma.MergeError) as e:
            ma.merge(self.base, self.lora, self.out)
        self.assertIn(text, str(e.exception))

    def test_settings_the_merge_does_not_implement(self):
        for config, text in (({"use_dora": True}, "use_dora"), ({"fan_in_fan_out": True}, "fan_in_fan_out"),
                             ({"bias": "all"}, "bias is all"), ({"modules_to_save": ["lm_head"]}, "modules_to_save"),
                             ({"peft_type": "LOHA"}, "peft_type is LOHA")):
            self.assertEqual(ma.config_problems({"lora_alpha": 2}), [])
            self.assertTrue(any(text in p for p in ma.config_problems({"lora_alpha": 2, **config})), config)
        self.write_base()
        self.write_adapter(use_dora=True)
        self.refuse("use_dora is set")
        self.assertFalse(self.out.exists())

    def test_an_adapter_module_with_no_base_weight(self):
        self.write_base()
        t = adapter()
        t["base_model.model.model.layers.9.self_attn.q_proj.lora_A.weight"] = torch.zeros(2, 4)
        t["base_model.model.model.layers.9.self_attn.q_proj.lora_B.weight"] = torch.zeros(4, 2)
        self.write_adapter(t)
        self.refuse("match no base weight")
        self.assertFalse(self.out.exists())

    def test_a_shape_that_does_not_fit_the_base_weight(self):
        self.write_base()
        t = adapter()
        t[f"base_model.model.{Q}.lora_A.weight"] = torch.zeros(2, 5)
        self.write_adapter(t)
        self.refuse("its update is (4, 5)")
        self.assertFalse(self.out.exists())

    def test_a_matrix_in_a_dtype_the_merge_does_not_update(self):
        w = weights()
        w[Q + ".weight"] = torch.ones(4, 4, dtype=torch.int32)
        self.write_base(w)
        self.write_adapter()
        self.refuse("has dtype I32")
        self.assertFalse(self.out.exists())

    def raw_shard(self, entries, data):
        """A single-file base whose header is written by hand."""
        self.write_base(sharded=False)
        header = json.dumps(entries).encode()
        (self.base / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + data)
        self.write_adapter()

    def test_a_shard_with_a_gap_in_its_data(self):
        self.raw_shard({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                        "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]}}, bytes(12))
        self.refuse("the data of b does not start where the tensor before it ends")
        self.assertFalse(self.out.exists())

    def test_a_shard_that_is_cut_off(self):
        self.raw_shard({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}, bytes(5))
        self.refuse("the header describes 8 bytes of data and the file holds 5")

    def test_a_file_that_is_not_safetensors(self):
        self.write_base(sharded=False)
        (self.base / "model.safetensors").write_bytes(b"\xff" * 16)
        self.write_adapter()
        self.refuse("is not a safetensors file")

    def test_half_of_a_pair(self):
        self.write_base()
        t = adapter()
        del t[f"base_model.model.{Q}.lora_B.weight"]
        self.write_adapter(t)
        self.refuse("only one of its two matrices")

    def test_a_tensor_that_is_not_a_lora_matrix(self):
        self.write_base()
        self.write_adapter({**adapter(), "base_model.model.lm_head.weight": torch.zeros(10, 4)})
        self.refuse("is not a LoRA A or B matrix")

    def test_a_shard_named_by_the_index_is_missing(self):
        self.write_base()
        self.write_adapter()
        (self.base / "model-00002-of-00002.safetensors").unlink()
        self.refuse("is missing model-00002-of-00002.safetensors")

    def test_the_output_must_not_be_the_base(self):
        self.write_base()
        self.write_adapter()
        with self.assertRaises(ma.MergeError):
            ma.merge(self.base, self.lora, self.base)
        self.assertTrue((self.base / "config.json").exists())


if __name__ == "__main__":
    unittest.main()
