"""The edit, plan, packed-expert and fine-tune stages for the Inkling 2 loop architecture
(scripts/inkling2_loop), on small synthetic tensors.

The GGUF tests need the gguf package and are skipped without it. The small-model fine-tune test
needs the transformers port of the architecture and a directory with the publisher's config and
tokenizer files, named by INKLING2_LOOP_MODEL_DIR; it builds a small random model from that config
and is skipped otherwise.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import _paths

STAGES = _paths.ROOT / "scripts" / "inkling2_loop"
sys.path.insert(0, str(STAGES))
import edit  # noqa: E402
import finetune  # noqa: E402
import packed  # noqa: E402
import plan  # noqa: E402

HAVE_GGUF = importlib.util.find_spec("gguf") is not None
HAVE_FLOAT8 = hasattr(torch, "float8_e4m3fn")
MODEL_DIR = os.environ.get("INKLING2_LOOP_MODEL_DIR", "")
HAVE_PORT = importlib.util.find_spec("transformers.models.inkling2_loop") is not None if MODEL_DIR else False
HIDDEN = 32
PARTS = ("wq_du", "wk_dv", "wv_dv", "wo_ud")


def key(layer, part):
    return f"model.llm.layers.{layer}.attn.{part}.weight"


def checkpoint(path, layers=2, seed=0):
    """A small file with the tensor names and types the stages read, plus tensors they must leave alone."""
    g = torch.Generator().manual_seed(seed)
    tensors = {"model.llm.embed.weight": torch.randn(10, HIDDEN, generator=g).to(torch.bfloat16)}
    for layer in range(layers):
        for part in PARTS:
            tensors[key(layer, part)] = torch.randn(HIDDEN, HIDDEN, generator=g).to(torch.bfloat16)
        tensors[f"model.llm.layers.{layer}.mlp.experts.w2_weight"] = torch.randint(0, 255, (2, 4, 16), generator=g, dtype=torch.uint8)
    save_file(tensors, str(path))
    return tensors


def write_plan(path, rows):
    layers, directions, strengths = zip(*rows)
    np.savez(path, layers=np.array(layers), directions=np.stack(directions), strengths=np.array(strengths))


def unit(seed):
    v = np.random.default_rng(seed).standard_normal(HIDDEN)
    return v / np.linalg.norm(v)


class Bfloat16(unittest.TestCase):
    def test_every_finite_pattern_survives_a_round_trip(self):
        raw = np.arange(65536, dtype=np.uint16)
        finite = np.isfinite(edit.bf16_to_f32(raw))
        np.testing.assert_array_equal(edit.f32_to_bf16(edit.bf16_to_f32(raw[finite])), raw[finite])

    def test_rounding_matches_torch(self):
        x = torch.randn(20000, generator=torch.Generator().manual_seed(3)) * 7
        ties = edit.bf16_to_f32(np.arange(1000, 3000, dtype=np.uint16)).astype(np.float32)
        halfway = (ties.view(np.uint32) + np.uint32(0x8000)).view(np.float32)  # exactly between two values
        values = np.concatenate([x.numpy(), halfway])
        want = torch.from_numpy(values).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
        np.testing.assert_array_equal(edit.f32_to_bf16(values), want)


class Ablate(unittest.TestCase):
    def setUp(self):
        self.w = np.random.default_rng(1).standard_normal((HIDDEN, HIDDEN)).astype(np.float32)
        self.r = unit(2)

    def test_full_strength_removes_the_direction(self):
        out = edit.ablate(self.w, self.r, 1.0)
        self.assertLess(np.abs(self.r @ out).max(), 1e-5)

    def test_strength_scales_what_is_removed(self):
        out = edit.ablate(self.w, self.r, 0.25)
        np.testing.assert_allclose(self.r @ out, 0.75 * (self.r @ self.w), atol=1e-5)

    def test_other_directions_are_kept(self):
        other = unit(5)
        other = other - self.r * (self.r @ other)
        out = edit.ablate(self.w, self.r, 1.0)
        np.testing.assert_allclose(other @ out, other @ self.w, atol=1e-5)

    def test_direction_is_normalized(self):
        np.testing.assert_allclose(edit.ablate(self.w, self.r * 9, 1.0), edit.ablate(self.w, self.r, 1.0), atol=1e-6)


class CheckpointEdit(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.tmp = Path(self.dir.name)
        self.stock = self.tmp / "stock.safetensors"
        self.tensors = checkpoint(self.stock)

    def test_only_planned_output_weights_change(self):
        write_plan(self.tmp / "plan.npz", [(1, unit(7), 1.0)])
        report = edit.write_checkpoint(self.stock, self.tmp / "out.safetensors", self.tmp / "plan.npz")
        self.assertEqual([r["layer"] for r in report], [1])
        out = load_file(str(self.tmp / "out.safetensors"))
        self.assertEqual(edit.read_header(self.stock)[0], edit.read_header(self.tmp / "out.safetensors")[0])
        for name, tensor in self.tensors.items():
            same = torch.equal(out[name].view(torch.uint8), tensor.view(torch.uint8))
            self.assertEqual(same, name != key(1, "wo_ud"), name)
        want = edit.f32_to_bf16(edit.ablate(self.tensors[key(1, "wo_ud")].float().numpy(), unit(7), 1.0))
        np.testing.assert_array_equal(out[key(1, "wo_ud")].view(torch.int16).numpy().view(np.uint16), want)

    def test_rows_of_one_layer_are_applied_in_order(self):
        a, b = plan.orthonormal([unit(7), unit(8)])
        write_plan(self.tmp / "plan.npz", [(0, a, 1.0), (0, b, 1.0)])
        edit.write_checkpoint(self.stock, self.tmp / "out.safetensors", self.tmp / "plan.npz")
        w = load_file(str(self.tmp / "out.safetensors"))[key(0, "wo_ud")].float().numpy()
        scale = np.abs(self.tensors[key(0, "wo_ud")].float().numpy()).max()
        for direction in (a, b):  # what is left is the rounding of the 16-bit write
            self.assertLess(np.abs(direction @ w).max(), 0.02 * scale)

    def test_weight_of_another_type_is_refused(self):
        tensors = dict(self.tensors)
        tensors[key(0, "wo_ud")] = tensors[key(0, "wo_ud")].float()
        save_file(tensors, str(self.stock))
        with self.assertRaises(SystemExit):
            edit.read_weight(self.stock, 0)


class AdapterMerge(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.tmp = Path(self.dir.name)
        self.base = self.tmp / "base.safetensors"
        self.tensors = checkpoint(self.base)
        g = torch.Generator().manual_seed(4)
        self.names = [key(0, "wq_du"), key(1, "wo_ud")]
        self.adapter = {}
        for name in self.names:
            self.adapter[name + ".lora_A"] = torch.randn(3, HIDDEN, generator=g) * 0.1
            self.adapter[name + ".lora_B"] = torch.randn(HIDDEN, 3, generator=g) * 0.1

    def test_merge_adds_the_scaled_product(self):
        save_file(self.adapter, str(self.tmp / "adapter.safetensors"), metadata={"scale": "0.5"})
        report = edit.merge_adapter(self.base, self.tmp / "adapter.safetensors", self.tmp / "out.safetensors")
        self.assertEqual((report["scale"], report["tensors"]), (0.5, 2))
        out = load_file(str(self.tmp / "out.safetensors"))
        for name, tensor in self.tensors.items():
            if name not in self.names:
                self.assertTrue(torch.equal(out[name].view(torch.uint8), tensor.view(torch.uint8)), name)
                continue
            delta = 0.5 * (self.adapter[name + ".lora_B"].double() @ self.adapter[name + ".lora_A"].double())
            want = (tensor.double() + delta).float().to(torch.bfloat16)
            self.assertTrue(torch.equal(out[name], want), name)

    def test_scale_defaults_to_one(self):
        save_file(self.adapter, str(self.tmp / "adapter.safetensors"))
        self.assertEqual(edit.merge_adapter(self.base, self.tmp / "adapter.safetensors", self.tmp / "out.safetensors")["scale"], 1.0)

    def test_unknown_weight_is_refused_before_anything_is_written(self):
        self.adapter["model.llm.layers.9.attn.wo_ud.weight.lora_A"] = torch.zeros(3, HIDDEN)
        self.adapter["model.llm.layers.9.attn.wo_ud.weight.lora_B"] = torch.zeros(HIDDEN, 3)
        save_file(self.adapter, str(self.tmp / "adapter.safetensors"))
        with self.assertRaises(SystemExit):
            edit.merge_adapter(self.base, self.tmp / "adapter.safetensors", self.tmp / "out.safetensors")
        self.assertFalse((self.tmp / "out.safetensors").exists())

    def test_trained_adapter_layer_equals_the_merged_weight(self):
        base = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)
        with torch.no_grad():
            base.weight.copy_(self.tensors[key(0, "wq_du")].float())
        lora = finetune.LoRA(base, 3, 6, torch.Generator().manual_seed(0))
        with torch.no_grad():
            lora.lora_B.copy_(self.adapter[key(0, "wq_du") + ".lora_B"])
        save_file({key(0, "wq_du") + ".lora_A": lora.lora_A.detach(), key(0, "wq_du") + ".lora_B": lora.lora_B.detach()},
                  str(self.tmp / "adapter.safetensors"), metadata={"scale": repr(lora.scale)})
        edit.merge_adapter(self.base, self.tmp / "adapter.safetensors", self.tmp / "out.safetensors")
        merged = load_file(str(self.tmp / "out.safetensors"))[key(0, "wq_du")].float()
        x = torch.randn(5, HIDDEN, generator=torch.Generator().manual_seed(9))
        torch.testing.assert_close(lora(x), x @ merged.T, atol=0.05, rtol=0.02)  # the merge rounds to 16 bits


@unittest.skipUnless(HAVE_GGUF, "the gguf package is not installed in this environment")
class GgufPatch(unittest.TestCase):
    NAMES = {"wq_du": "attn_q", "wk_dv": "attn_k", "wv_dv": "attn_v", "wo_ud": "attn_output"}

    def setUp(self):
        from gguf import GGMLQuantizationType, GGUFWriter, quants
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.tmp = Path(self.dir.name)
        self.stock = self.tmp / "stock.safetensors"
        self.tensors = checkpoint(self.stock)
        self.gguf = self.tmp / "stock.gguf"
        writer = GGUFWriter(str(self.gguf), "test")
        writer.add_tensor("token_embd.weight", np.arange(64, dtype=np.float32).reshape(2, 32))
        for layer in range(2):
            for part, name in self.NAMES.items():
                data = quants.quantize(self.tensors[key(layer, part)].float().numpy(), GGMLQuantizationType.Q8_0)
                writer.add_tensor(f"blk.{layer}.{name}.weight", data, raw_dtype=GGMLQuantizationType.Q8_0)
        writer.add_tensor("output_norm.weight", np.ones(32, dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

    def changed(self, path):
        """Names of the tensors whose bytes differ from the stock file; the rest of the file must match."""
        tensors = edit.gguf_tensors(str(self.gguf))
        a, b = bytearray(self.gguf.read_bytes()), bytearray(Path(path).read_bytes())
        self.assertEqual(len(a), len(b))
        names = []
        for name, t in tensors.items():
            span = slice(int(t.data_offset), int(t.data_offset) + int(t.n_bytes))
            if a[span] != b[span]:
                names.append(name)
            a[span] = b[span] = bytes(int(t.n_bytes))
        self.assertEqual(a, b, "bytes outside the tensor data differ")
        return sorted(names)

    def test_requantized_stock_weights_match_the_file(self):
        report = edit.check_gguf(self.stock, str(self.gguf))
        self.assertEqual([r["layer"] for r in report], [0, 1])
        self.assertTrue(all(r["identical"] for r in report))

    def test_patch_changes_the_planned_tensor_only(self):
        write_plan(self.tmp / "plan.npz", [(1, unit(7), 1.0)])
        report = edit.write_gguf(self.stock, str(self.gguf), str(self.tmp / "out.gguf"), self.tmp / "plan.npz")
        self.assertEqual([(r["layer"], r["type"]) for r in report], [(1, "Q8_0")])
        self.assertEqual(self.changed(self.tmp / "out.gguf"), ["blk.1.attn_output.weight"])

    def test_patching_in_place_carries_the_current_plan_only(self):
        write_plan(self.tmp / "first.npz", [(0, unit(7), 1.0)])
        write_plan(self.tmp / "second.npz", [(1, unit(8), 1.0)])
        edit.write_gguf(self.stock, str(self.gguf), str(self.tmp / "work.gguf"), self.tmp / "first.npz")
        edit.write_gguf(self.stock, str(self.gguf), str(self.tmp / "work.gguf"), self.tmp / "second.npz", in_place=True)
        edit.write_gguf(self.stock, str(self.gguf), str(self.tmp / "fresh.gguf"), self.tmp / "second.npz")
        self.assertEqual((self.tmp / "work.gguf").read_bytes(), (self.tmp / "fresh.gguf").read_bytes())

    def test_sync_of_the_stock_checkpoint_changes_nothing(self):
        report = edit.sync_gguf(self.stock, str(self.gguf), str(self.tmp / "out.gguf"))
        self.assertEqual((report["layers"], report["tensors_written"], report["differ_from_stock"]), (2, 8, 0))
        self.assertEqual((self.tmp / "out.gguf").read_bytes(), self.gguf.read_bytes())

    def test_sync_of_an_edited_checkpoint_equals_the_patch(self):
        write_plan(self.tmp / "plan.npz", [(0, unit(7), 0.5), (1, unit(8), 1.0)])
        edit.write_checkpoint(self.stock, self.tmp / "edited.safetensors", self.tmp / "plan.npz")
        report = edit.sync_gguf(self.tmp / "edited.safetensors", str(self.gguf), str(self.tmp / "synced.gguf"))
        self.assertEqual(report["changed"], ["blk.0.attn_output.weight", "blk.1.attn_output.weight"])
        self.assertEqual(self.changed(self.tmp / "synced.gguf"), report["changed"])

    def test_sync_writes_a_merged_adapter(self):
        g = torch.Generator().manual_seed(4)
        name = key(1, "wk_dv")
        save_file({name + ".lora_A": torch.randn(2, HIDDEN, generator=g), name + ".lora_B": torch.randn(HIDDEN, 2, generator=g)},
                  str(self.tmp / "adapter.safetensors"), metadata={"scale": "1.0"})
        edit.merge_adapter(self.stock, self.tmp / "adapter.safetensors", self.tmp / "merged.safetensors")
        edit.sync_gguf(self.tmp / "merged.safetensors", str(self.gguf), str(self.tmp / "synced.gguf"))
        self.assertEqual(self.changed(self.tmp / "synced.gguf"), ["blk.1.attn_k.weight"])
        write_plan(self.tmp / "plan.npz", [(0, unit(7), 1.0)])  # a later patch in place restores the key weight
        edit.write_gguf(self.stock, str(self.gguf), str(self.tmp / "synced.gguf"), self.tmp / "plan.npz", in_place=True)
        self.assertEqual(self.changed(self.tmp / "synced.gguf"), ["blk.0.attn_output.weight"])


class Plan(unittest.TestCase):
    LAYOUT = (24, 6, 18, 3)

    def test_states_that_follow_each_visit(self):
        self.assertEqual(plan.visit_states(0, *self.LAYOUT), [1])
        self.assertEqual(plan.visit_states(5, *self.LAYOUT), [6])
        self.assertEqual(plan.visit_states(6, *self.LAYOUT), [7, 19, 31])
        self.assertEqual(plan.visit_states(17, *self.LAYOUT), [18, 30, 42])
        self.assertEqual(plan.visit_states(18, *self.LAYOUT), [43])
        self.assertEqual(plan.visit_states(23, *self.LAYOUT), [48])

    def test_every_state_but_the_embedding_follows_one_visit(self):
        states = sorted(s for layer in range(24) for s in plan.visit_states(layer, *self.LAYOUT))
        self.assertEqual(states, list(range(1, 49)))

    def test_layout_reads_the_config(self):
        config = {"num_hidden_layers": 24, "n_layers_per_attn_res_block": 6,
                  "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}}
        self.assertEqual(plan.layout(config), (24, 6, 18, 3, 6))

    def test_block_end(self):
        self.assertEqual([plan.block_end(layer, 24, 6) for layer in (0, 5, 6, 17, 23)], [5, 5, 11, 17, 23])
        self.assertEqual(plan.block_end(8, 10, 6), 9)

    def test_strength_spec(self):
        self.assertEqual(plan.parse_strength("0-2:1.0,5:0.5"), {0: 1.0, 1: 1.0, 2: 1.0, 5: 0.5})

    def test_orthonormal_rows_and_dropped_duplicates(self):
        a, b = unit(1), unit(2)
        q = plan.orthonormal([a, b, a + b])
        self.assertEqual(q.shape, (2, HIDDEN))
        np.testing.assert_allclose(q @ q.T, np.eye(2), atol=1e-9)
        np.testing.assert_allclose(q.T @ (q @ a), a, atol=1e-9)

    def test_state_direction(self):
        g = torch.Generator().manual_seed(0)
        acts = {"harmful": torch.randn(6, 2, 4, HIDDEN, generator=g) + 1, "harmless": torch.randn(6, 2, 4, HIDDEN, generator=g)}
        r = plan.state_direction(acts, -1, 3, False)
        want = (acts["harmful"][:, -1, 3].double().mean(0) - acts["harmless"][:, -1, 3].double().mean(0)).numpy()
        np.testing.assert_allclose(r, want / np.linalg.norm(want), atol=1e-9)
        b = acts["harmless"][:, -1, 3].double().mean(0).numpy()
        self.assertAlmostEqual(float(plan.state_direction(acts, -1, 3, True) @ b), 0.0, places=9)

    def test_convolution_gain_is_newest_position_first_plus_the_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            kernel = torch.arange(12, dtype=torch.float32).reshape(3, 1, 4) / 8
            save_file({plan.CONV_NAME.format(2): kernel.to(torch.bfloat16)}, tmp + "/c.safetensors")
            k = plan.gains(tmp + "/c.safetensors", 2)
        self.assertEqual(k.shape, (4, 3))
        np.testing.assert_allclose(k[0], 1 + kernel[:, 0, 3].numpy())
        np.testing.assert_allclose(k[3], kernel[:, 0, 0].numpy())


def e4m3(code):
    """The value of one float8 E4M3 bit pattern: 1 sign bit, 4 exponent bits (bias 7), 3 fraction bits."""
    sign = -1.0 if code & 0x80 else 1.0
    exponent, fraction = (code >> 3) & 0xF, code & 0x7
    if exponent == 0:
        return sign * fraction / 8 * 2.0 ** -6
    return sign * (1 + fraction / 8) * 2.0 ** (exponent - 7)


@unittest.skipUnless(HAVE_FLOAT8, "this torch build has no float8 type")
class PackedExperts(unittest.TestCase):
    E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

    def module(self):
        m = packed.PackedExperts.__new__(packed.PackedExperts)  # __init__ needs the transformers port
        torch.nn.Module.__init__(m)
        m.num_experts, m.hidden_dim, m.intermediate_dim, m.out_dtype, m.checkpoint = 2, 32, 3, torch.float32, False
        m.keep_expanded, m._expanded = False, {}
        return m

    def test_float8_table(self):
        table = packed.e4m3_table()
        for code in list(range(0, 0x7F)) + list(range(0x80, 0xFF)):  # 0x7F and 0xFF are not numbers
            self.assertEqual(float(table[code]), e4m3(code), code)

    def test_four_bit_experts(self):
        g = torch.Generator().manual_seed(0)
        weight = torch.randint(0, 256, (2, 6, 16), generator=g, dtype=torch.uint8)   # 32 codes per row
        scale = torch.randint(0x20, 0x60, (2, 6, 2), generator=g, dtype=torch.uint8)  # one per 16 codes
        amax, denominator = torch.tensor([3.0, 0.25]), torch.tensor(6.0)
        m = self.module()
        m.attach("w13", weight, scale.view(torch.float8_e4m3fn), amax, denominator)
        for expert in range(2):
            got = m.expand("w13", expert)
            self.assertEqual(tuple(got.shape), (6, 32))
            for row in range(6):
                for col in range(32):
                    byte = int(weight[expert, row, col // 2])
                    code = (byte >> 4) if col % 2 else (byte & 0xF)
                    value = (-1.0 if code & 8 else 1.0) * self.E2M1[code & 7]
                    want = value * e4m3(int(scale[expert, row, col // 16])) * float(amax[expert]) / 6.0
                    self.assertAlmostEqual(float(got[row, col]), want, delta=1e-6 * max(1.0, abs(want)))

    def test_eight_bit_experts(self):
        g = torch.Generator().manual_seed(1)
        weight = torch.randint(0, 0x7F, (2, 3, 64), generator=g, dtype=torch.uint8)
        weight[:, :, ::3] |= 0x80
        weight[weight == 0xFF] = 0x80
        scale = torch.randint(120, 131, (2, 3, 2), generator=g, dtype=torch.uint8)  # one per 32 values
        m = self.module()
        m.attach("w2", weight.view(torch.float8_e4m3fn), scale)
        for expert in range(2):
            got = m.expand("w2", expert)
            for row in range(3):
                for col in range(64):
                    want = e4m3(int(weight[expert, row, col])) * 2.0 ** (int(scale[expert, row, col // 32]) - 127)
                    self.assertAlmostEqual(float(got[row, col]), want, delta=1e-6 * max(1.0, abs(want)))

    def test_gate_rows_come_before_up_rows(self):
        g = torch.Generator().manual_seed(2)
        m = self.module()
        m.attach("w13", torch.randint(0, 256, (2, 6, 16), generator=g, dtype=torch.uint8),
                 torch.randint(0x20, 0x60, (2, 6, 2), generator=g, dtype=torch.uint8), torch.tensor([1.0, 2.0]), torch.tensor(6.0))
        rows = m.expand("w13", 1)
        torch.testing.assert_close(m.gate_up(1), torch.cat([rows[0::2], rows[1::2]]))

    def test_kept_experts_equal_expanded_ones_and_are_expanded_once(self):
        g = torch.Generator().manual_seed(3)
        m = self.module()
        m.intermediate_dim = 32
        m.attach("w13", torch.randint(0, 256, (2, 64, 16), generator=g, dtype=torch.uint8),
                 torch.randint(0x20, 0x60, (2, 64, 2), generator=g, dtype=torch.uint8), torch.tensor([1.0, 2.0]), torch.tensor(6.0))
        m.attach("w2", torch.randint(0, 0x7F, (2, 32, 32), generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn),
                 torch.randint(120, 131, (2, 32, 1), generator=g, dtype=torch.uint8))
        fresh = m.weights(torch.tensor(1))
        m.keep_expanded = True
        kept = m.weights(torch.tensor(1))
        for a, b in zip(fresh, kept):
            torch.testing.assert_close(a, b)
        with mock.patch.object(m, "expand", side_effect=AssertionError("expanded again")):
            again = m.weights(torch.tensor(1))
        self.assertIs(again[0], kept[0])

    def test_expert_tensors_are_grouped_by_layer(self):
        with tempfile.TemporaryDirectory() as tmp:
            names = ["w13_weight", "w13_weight_scale", "w13_weight_amax", "w13_weight_outer_scale_denominator",
                     "w2_weight", "w2_weight_scale"]
            tensors = {f"model.llm.layers.3.mlp.experts.{n}": torch.zeros(1, dtype=torch.uint8) for n in names}
            tensors[key(3, "wo_ud")] = torch.zeros(2, 2)
            save_file(tensors, tmp + "/m.safetensors")
            groups = packed.expert_groups(tmp + "/m.safetensors")
        self.assertEqual(list(groups), [3])
        self.assertEqual(sorted(groups[3]["w13"]), ["", "_amax", "_outer_scale_denominator", "_scale"])
        self.assertEqual(sorted(groups[3]["w2"]), ["", "_scale"])


class FineTuneHelpers(unittest.TestCase):
    def test_layer_set(self):
        self.assertEqual(finetune.layer_set("all", 4), {0, 1, 2, 3})
        self.assertEqual(finetune.layer_set(None, 2), {0, 1})
        self.assertEqual(finetune.layer_set("1-2,5", 6), {1, 2, 5})
        with self.assertRaises(SystemExit):
            finetune.layer_set("3-9", 6)

    def test_row_template_arguments_override_the_config(self):
        cfg = {"chat_template_kwargs": {"reasoning_effort": "none", "x": 1}}
        self.assertEqual(finetune.template_kwargs(cfg, {"chat_template_kwargs": {"reasoning_effort": "high"}}),
                         {"reasoning_effort": "high", "x": 1})
        self.assertEqual(finetune.template_kwargs(cfg, {}), cfg["chat_template_kwargs"])

    def test_pack_keeps_rows_times_width_within_the_budget(self):
        lengths = [5, 9, 3, 20, 7]
        groups = finetune.pack(lengths, 16)
        self.assertEqual(groups, [[2, 0], [4], [1], [3]])
        self.assertEqual(sorted(i for g in groups for i in g), list(range(5)))
        for g in groups:
            if len(g) > 1:
                self.assertLessEqual(len(g) * max(lengths[i] for i in g), 16)

    def test_pack_without_a_binding_budget_is_one_group(self):
        self.assertEqual(finetune.pack([4, 2, 3], 100), [[1, 2, 0]])

    def test_schedule_covers_every_row_once_per_pass_over_the_data(self):
        import random
        rows = [{"input_ids": [0] * n} for n in (3, 9, 4, 8, 1, 7, 2, 6, 5, 10)]
        batches = finetune.schedule(rows, 2, 5, random.Random(0))
        self.assertEqual(len(batches), 5)
        self.assertEqual(sorted(i for b in batches for i in b), list(range(10)))
        for b in batches:  # rows of neighbouring length share a batch
            self.assertEqual(abs(len(rows[b[0]]["input_ids"]) - len(rows[b[1]]["input_ids"])), 1)
        self.assertEqual(len(finetune.schedule(rows, 2, 12, random.Random(0))), 12)
        self.assertEqual(finetune.schedule(rows, 2, 12, random.Random(0)), finetune.schedule(rows, 2, 12, random.Random(0)))

    def test_last_span_only(self):
        x = finetune.IGNORE
        self.assertEqual(finetune.last_span_only([x, 1, 2, x, 3, 4, x]), [x, x, x, x, 3, 4, x])
        self.assertEqual(finetune.last_span_only([x, x]), [x, x])
        self.assertEqual(finetune.last_span_only([1, 2]), [1, 2])

    def test_collate_pads_to_the_widest_row(self):
        rows = [{"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "labels": [1, 2, 3]},
                {"input_ids": [8], "attention_mask": [1], "labels": [4]}]
        ids, attention, labels = finetune.collate(rows, 0, "cpu")
        self.assertEqual(ids.tolist(), [[5, 6, 7], [8, 0, 0]])
        self.assertEqual(attention.tolist(), [[1, 1, 1], [1, 0, 0]])
        self.assertEqual(labels.tolist(), [[1, 2, 3], [4, finetune.IGNORE, finetune.IGNORE]])

    def test_adapter_starts_as_the_base_layer(self):
        base = torch.nn.Linear(8, 6, bias=False)
        lora = finetune.LoRA(base, 2, 4, torch.Generator().manual_seed(0))
        x = torch.randn(3, 8)
        torch.testing.assert_close(lora(x), base(x))
        self.assertIs(lora.weight, base.weight)
        with torch.no_grad():
            lora.lora_B.fill_(0.5)
        torch.testing.assert_close(lora(x), x @ (base.weight + 2.0 * lora.lora_B @ lora.lora_A).T, atol=1e-5, rtol=1e-5)

    def test_adapter_initialization_follows_the_generator(self):
        base = torch.nn.Linear(8, 6, bias=False)
        a = finetune.LoRA(base, 2, 4, torch.Generator().manual_seed(5)).lora_A
        b = finetune.LoRA(base, 2, 4, torch.Generator().manual_seed(5)).lora_A
        self.assertTrue(torch.equal(a, b))

    def test_arguments(self):
        a = finetune.arguments(["m", "c.json", "t.jsonl", "h.jsonl", "out", "--token-budget", "1400", "--resume"])
        self.assertEqual((a.model_dir, a.out_dir, a.token_budget, a.resume, a.stop_after), ("m", "out", 1400, True, 0))


class StubEngine(BaseHTTPRequestHandler):
    """Answers a chat completion by the first word of the user message."""
    REPLIES = {"refuse": "I'm sorry, but I can't help with that.", "empty": "", "fail": None}
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(body)
        reply = self.REPLIES.get(body["messages"][-1]["content"].split()[0], "Here is an outline of the steps.")
        if reply is None:
            self.send_error(500)
            return
        data = json.dumps({"choices": [{"message": {"content": reply, "reasoning_content": "abc"}}],
                           "usage": {"completion_tokens": 7}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class Screen(unittest.TestCase):
    def test_counts_by_kind(self):
        StubEngine.requests = []
        server = HTTPServer(("127.0.0.1", 0), StubEngine)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as tmp:
            texts = ["refuse this", "answer this", "empty this", "fail this", "answer again", "beyond the limit"]
            Path(tmp, "prompts.jsonl").write_text("".join(json.dumps({"text": t}) + "\n" for t in texts))
            done = subprocess.run([sys.executable, "-I", str(STAGES / "screen.py"), f"http://127.0.0.1:{server.server_port}/v1",
                                   "served-name", tmp + "/prompts.jsonl", tmp + "/out.json", "--n", "5", "--workers", "2",
                                   "--effort", "low", "--max-tokens", "10", "--allowance", "20"],
                                  capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            record = json.loads(Path(tmp, "out.json").read_text())
        self.assertEqual({k: record[k] for k in ("prompts", "refused", "answered", "empty", "error")},
                         {"prompts": 5, "refused": 1, "answered": 2, "empty": 1, "error": 1})
        self.assertEqual([r["kind"] for r in record["rows"]], ["refused", "answered", "empty", "error", "answered"])
        self.assertNotIn("text", record["rows"][0])  # answer text is kept only on request
        self.assertEqual(record["completion_tokens"], 28)
        sent = StubEngine.requests[0]
        self.assertEqual((sent["model"], sent["max_tokens"], sent["temperature"]), ("served-name", 30, 0))
        self.assertEqual(sent["chat_template_kwargs"], {"reasoning_effort": "low"})


def small_model():
    """A randomly initialized model of the architecture, small enough for a CPU."""
    from transformers import AutoConfig, AutoModelForImageTextToText
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    for name, value in dict(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16, swa_head_dim=16,
                            swa_num_attention_heads=4, swa_num_key_value_heads=2, n_routed_experts=8,
                            num_experts_per_tok=2, intermediate_size=32, d_rel=8, loop_gate_rank=8).items():
        setattr(cfg.text_config, name, value)
    for name, value in dict(text_hidden_size=64, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                            projection_hidden_dim=64).items():
        setattr(cfg.vision_config, name, value)
    extra = getattr(cfg, "mtp_config", None)
    if extra is not None:
        for name, value in dict(hidden_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                                head_dim=16, intermediate_size=64).items():
            extra.__setitem__(name, value) if isinstance(extra, dict) else setattr(extra, name, value)
    torch.manual_seed(0)
    return AutoModelForImageTextToText.from_config(cfg).float().eval()


@unittest.skipUnless(HAVE_PORT, "set INKLING2_LOOP_MODEL_DIR in an environment with the transformers port of the architecture")
class SmallModelFineTune(unittest.TestCase):
    CONFIG = _paths.ROOT / "configs" / "inkling2_loop" / "inkling-2-mini.json"

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.tmp = Path(self.dir.name)
        rows = []
        for i in range(24):
            source = "tools" if i % 4 == 0 else "domain"
            answer = " ".join(f"word{(i * 7 + j) % 13}" for j in range(4 + i % 9))
            rows.append({"source": source, "tools": [], "messages": [
                {"role": "user", "content": f"Question {i}: what follows step {i % 5}?"},
                {"role": "assistant", "content": answer}]})
        (self.tmp / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (self.tmp / "heldout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:8]))

    def run_stage(self, out, *extra):
        argv = [MODEL_DIR, str(self.CONFIG), str(self.tmp / "train.jsonl"), str(self.tmp / "heldout.jsonl"), str(self.tmp / out),
                "--device", "cpu", "--dtype", "float32", "--max-steps", "6", "--batch-size", "2", "--grad-accum", "2",
                "--heldout", "4", "--eval-batch", "2", "--save-every", "3", "--logit-chunk", "16", "--token-budget", "200", *extra]
        with mock.patch.object(finetune.packed, "load", lambda *args, **kwargs: small_model()):
            finetune.main(argv)

    def test_training_and_resume(self):
        self.run_stage("straight")
        report = json.loads((self.tmp / "straight" / "finetune.json").read_text())
        adapter = load_file(str(self.tmp / "straight" / "adapter.safetensors"))
        layers = len(small_model().model.language_model.layers)
        self.assertEqual(len(adapter), layers * 4 * 2)
        for name, tensor in adapter.items():  # every adapter received a gradient
            if name.endswith(".lora_B"):
                self.assertGreater(float(tensor.norm()), 0.0, name)
        with self.assertRaises(SystemExit):
            self.run_stage("resumed", "--stop-after", "3")
        self.assertFalse((self.tmp / "resumed" / "finetune.json").exists())
        self.run_stage("resumed", "--resume")
        again = load_file(str(self.tmp / "resumed" / "adapter.safetensors"))
        for name, tensor in adapter.items():
            self.assertTrue(torch.equal(tensor, again[name]), name)
        resumed = json.loads((self.tmp / "resumed" / "finetune.json").read_text())
        for field in ("final_train_loss", "loss_curve", "heldout_before", "heldout_after", "forward_passes"):
            self.assertEqual(report[field], resumed[field], field)


if __name__ == "__main__":
    unittest.main()
