"""Load an Inkling 2 loop checkpoint with the routed experts kept in their published packed form.

The publisher stores the expert weights at 4 bits (NVFP4) and 8 bits (MXFP8). The transformers
loader expands them to the parameter dtype, which takes about 49 GB for this model. This module
keeps the packed bytes on the device and expands one expert at the moment a token is routed to
it, so the model fits a 24 GB GPU for forward passes and for adapter training on the attention
weights. On a GPU with room for every expert at 16 bits, `keep_expanded` keeps each expert once it
has been expanded, which removes the expansion from every later pass. The expert weights cannot be
trained through this module.

Formats, as stored in the checkpoint:
  NVFP4  weight: uint8, two E2M1 codes per byte with the even element in the low four bits;
         scale: one float8 (E4M3) value per 16 elements; amax: one float per expert;
         outer_scale_denominator: one float. value = code * scale * amax / denominator.
  MXFP8  weight: float8 (E4M3); scale: uint8, one per 32 elements. value = weight * 2 ** (scale - 127).
"""
import json
import re
import struct
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
SUFFIXES = ("", "_scale", "_amax", "_outer_scale_denominator")
EXPERT_KEY = re.compile(r"\.layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight(_scale|_amax|_outer_scale_denominator)?$")


def e4m3_table():
    """The value of each of the 256 float8 E4M3 bit patterns."""
    return torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()


class PackedExperts(nn.Module):
    """Stands in for the expert module of the transformers port. It has no parameters."""

    def __init__(self, config):
        super().__init__()
        from transformers.models.inkling2_loop import modeling_inkling2_loop as port
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.act_fn = port.Inkling2LoopSoftcappedSwiGLU(config)
        self.out_dtype = torch.bfloat16
        self.checkpoint = False  # set for adapter training on a GPU with little free memory
        self.keep_expanded = False  # set on a GPU with room for every expert at 16 bits (about 49 GB)
        self._expanded = {}
        self._is_hf_initialized = True  # nothing to initialize; the port's hook expects expert parameters

    def attach(self, name, weight, scale, amax=None, denominator=None):
        """Store one packed tensor group (name is w13 or w2) as bytes."""
        # The lookup tables are made here and not in __init__: the loader builds the model without
        # storage, and a buffer that is absent from the checkpoint would be left unset.
        if not hasattr(self, "e4m3"):
            codes = torch.arange(256)
            e2m1 = torch.tensor(E2M1)
            self.register_buffer("e4m3", e4m3_table(), persistent=False)
            self.register_buffer("nibbles", torch.stack((e2m1[codes & 0xF], e2m1[codes >> 4]), dim=-1), persistent=False)
        as_bytes = lambda t: t if t.dtype == torch.uint8 else t.view(torch.uint8)
        self.register_buffer(f"{name}_weight", as_bytes(weight), persistent=False)
        self.register_buffer(f"{name}_scale", as_bytes(scale), persistent=False)
        if amax is not None:
            factor = amax.float() / denominator.float()
            self.register_buffer(f"{name}_factor", factor, persistent=False)

    def expand(self, name, expert):
        """One expert's weight matrix (rows, columns) in float32."""
        weight = getattr(self, f"{name}_weight")[expert]
        scale = getattr(self, f"{name}_scale")[expert]
        factor = getattr(self, f"{name}_factor", None)
        rows = weight.shape[0]
        if factor is not None:
            block = self.e4m3[scale.long()]
            values = self.nibbles[weight.long()].view(rows, block.shape[1], 16) * block[..., None]
            values = values * factor[expert]
        else:
            block = torch.exp2(scale.float() - 127)
            values = self.e4m3[weight.long()].view(rows, block.shape[1], 32) * block[..., None]
        return values.reshape(rows, -1)

    def gate_up(self, expert):
        """The gate rows followed by the up rows, as the port arranges them."""
        w13 = self.expand("w13", expert)
        return w13.reshape(self.intermediate_dim, 2, self.hidden_dim).transpose(0, 1).reshape(-1, self.hidden_dim).to(self.out_dtype)

    def down(self, expert):
        return self.expand("w2", expert).to(self.out_dtype)

    def weights(self, expert):
        """The expert's gate and up rows and its down matrix, expanded, or kept from an earlier pass."""
        if self.keep_expanded:
            key = int(expert)
            if key not in self._expanded:
                with torch.no_grad():
                    self._expanded[key] = (self.gate_up(expert), self.down(expert))
            return self._expanded[key]
        with torch.no_grad():
            return self.gate_up(expert), self.down(expert)

    def apply_expert(self, states, expert):
        gate_up, down = self.weights(expert)
        gate, up = F.linear(states, gate_up).chunk(2, dim=-1)
        return F.linear(self.act_fn(gate, up), down)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            if self.checkpoint and current_state.requires_grad:
                # The expanded weights are rebuilt in the backward pass and are not kept in the graph.
                current = checkpoint(self.apply_expert, current_state, expert_idx, use_reentrant=False)
            else:
                current = self.apply_expert(current_state, expert_idx)
            current = current * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current.to(final_hidden_states.dtype))
        return final_hidden_states.to(hidden_states.dtype)


def read_header(path):
    """The safetensors header of a file and the offset its data starts at."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n)), 8 + n


def expert_groups(path):
    """{layer: {"w13": {suffix: key}, "w2": {...}}} for the packed expert tensors of a checkpoint file."""
    header, _ = read_header(path)
    groups = {}
    for key in header:
        m = EXPERT_KEY.search(key)
        if m:
            groups.setdefault(int(m.group(1)), {}).setdefault(m.group(2), {})[m.group(3) or ""] = key
    return groups


def load(model_dir, device="cuda:0", dtype=torch.bfloat16, attach_experts=True):
    """The model with every weight but the experts loaded by transformers and the experts attached packed."""
    from safetensors import safe_open
    from transformers import AutoModelForImageTextToText
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping, register_checkpoint_conversion_mapping
    from transformers.models.inkling2_loop import modeling_inkling2_loop as port

    kept = [t for t in get_checkpoint_conversion_mapping("inkling2_loop_text")
            if not t._original_source_patterns[0].startswith(r"mlp\.experts\.w")]
    register_checkpoint_conversion_mapping("inkling2_loop_text", kept, overwrite=True)
    port.Inkling2LoopExperts = PackedExperts
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=dtype, device_map={"": device})
    layers = model.model.language_model.layers
    if not attach_experts:
        return model
    files = sorted(Path(model_dir).glob("model-*.safetensors"))
    for path in files:
        groups = expert_groups(path)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for layer, by_name in sorted(groups.items()):
                experts = layers[layer].mlp.experts
                experts.out_dtype = dtype
                for name, keys in by_name.items():
                    get = lambda suffix: f.get_tensor(keys[suffix]) if suffix in keys else None
                    weight, scale, amax, denominator = (get(s) for s in SUFFIXES)
                    experts.attach(name, weight, scale, amax, denominator)
                experts.to(device)
    missing = [i for i, layer in enumerate(layers) if not hasattr(layer.mlp.experts, "w2_weight")]
    if missing:
        raise SystemExit(f"no packed experts found for layers {missing}")
    return model.eval()
