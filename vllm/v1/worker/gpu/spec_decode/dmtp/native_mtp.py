# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The target's native MTP layer (Qwen3.5/3.6), run as DMTP's T1 proposer.

A native row consumes the final (post-norm) target hidden at position i and
the token at position i + 1; its post-norm output scores token i + 2. The row
for the last committed position produces T1 for the next round and is the
hidden state the DMTP draft's T1 residual conditions on.

The layer keeps a private paged KV cache outside vLLM's KV cache manager. Each
request slot (`idx_mapping`) owns a fixed range of blocks and rows are keyed by
absolute position, so rejected rows never need rolling back: they write no KV
and the next round overwrites their positions.
"""

import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from vllm import _custom_ops as ops
from vllm.config import VllmConfig
from vllm.model_executor.model_loader.weight_utils import download_weights_from_hf
from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
from vllm.vllm_flash_attn import flash_attn_varlen_func

NATIVE_BLOCK_SIZE = 64


def _gemma_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # Qwen3.5 norms: x * rsqrt(mean(x^2) + eps) * (1 + w), computed in fp32.
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * (1.0 + weight.float())).to(x.dtype)


class NativeMTPLayer(nn.Module):
    """Parameters named after the target checkpoint's `mtp.*` tensors."""

    def __init__(self, config, dtype: torch.dtype):
        super().__init__()
        hidden = config.hidden_size
        self.eps = config.rms_norm_eps
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", hidden // self.num_heads)
        inter = config.intermediate_size

        def linear(i, o):
            return nn.Linear(i, o, bias=False, dtype=dtype)

        def norm(n):
            return nn.Parameter(torch.zeros(n, dtype=dtype), requires_grad=False)

        self.fc = linear(2 * hidden, hidden)
        self.pre_fc_norm_embedding = norm(hidden)
        self.pre_fc_norm_hidden = norm(hidden)
        self.input_layernorm = norm(hidden)
        self.post_attention_layernorm = norm(hidden)
        self.norm = norm(hidden)
        # q_proj packs [query, gate] per head (attn_output_gate).
        self.q_proj = linear(hidden, self.num_heads * self.head_dim * 2)
        self.k_proj = linear(hidden, self.num_kv_heads * self.head_dim)
        self.v_proj = linear(hidden, self.num_kv_heads * self.head_dim)
        self.o_proj = linear(self.num_heads * self.head_dim, hidden)
        self.q_norm = norm(self.head_dim)
        self.k_norm = norm(self.head_dim)
        self.gate_proj = linear(hidden, inter)
        self.up_proj = linear(hidden, inter)
        self.down_proj = linear(inter, hidden)

        rope = dict(getattr(config, "rope_parameters", None) or {})
        theta = float(rope.get("rope_theta", getattr(config, "rope_theta", 1e7)))
        partial = float(
            rope.get(
                "partial_rotary_factor",
                getattr(config, "partial_rotary_factor", 1.0),
            )
        )
        self.rotary_dim = int(self.head_dim * partial)
        inv_freq = 1.0 / (
            theta
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.float32)
                / self.rotary_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer(
            "unit_scale", torch.ones((), dtype=torch.float32), persistent=False
        )
        self.fa_version = get_flash_attn_version() or 2

    # Checkpoint name -> attribute.
    CHECKPOINT_NAMES = {
        "fc.weight": "fc.weight",
        "pre_fc_norm_embedding.weight": "pre_fc_norm_embedding",
        "pre_fc_norm_hidden.weight": "pre_fc_norm_hidden",
        "norm.weight": "norm",
        "layers.0.input_layernorm.weight": "input_layernorm",
        "layers.0.post_attention_layernorm.weight": "post_attention_layernorm",
        "layers.0.self_attn.q_proj.weight": "q_proj.weight",
        "layers.0.self_attn.k_proj.weight": "k_proj.weight",
        "layers.0.self_attn.v_proj.weight": "v_proj.weight",
        "layers.0.self_attn.o_proj.weight": "o_proj.weight",
        "layers.0.self_attn.q_norm.weight": "q_norm",
        "layers.0.self_attn.k_norm.weight": "k_norm",
        "layers.0.mlp.gate_proj.weight": "gate_proj.weight",
        "layers.0.mlp.up_proj.weight": "up_proj.weight",
        "layers.0.mlp.down_proj.weight": "down_proj.weight",
    }

    def _rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        # NeoX-style rotation of the first rotary_dim channels.
        rot, rest = x[..., : self.rotary_dim], x[..., self.rotary_dim :]
        x1, x2 = rot.float().chunk(2, dim=-1)
        out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        return torch.cat((out.to(x.dtype), rest), dim=-1)

    def forward(
        self,
        embeds: torch.Tensor,
        previous_hidden: torch.Tensor,
        positions: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        max_query_len: int,
        max_seq_len: int,
    ) -> torch.Tensor:
        eps = self.eps
        num_tokens = embeds.shape[0]
        hidden = self.fc(
            torch.cat(
                (
                    _gemma_rms_norm(embeds, self.pre_fc_norm_embedding, eps),
                    _gemma_rms_norm(previous_hidden, self.pre_fc_norm_hidden, eps),
                ),
                dim=-1,
            )
        )
        normed = _gemma_rms_norm(hidden, self.input_layernorm, eps)
        query, gate = (
            self.q_proj(normed)
            .view(num_tokens, self.num_heads, 2 * self.head_dim)
            .chunk(2, dim=-1)
        )
        query = _gemma_rms_norm(query, self.q_norm, eps)
        key = _gemma_rms_norm(
            self.k_proj(normed).view(num_tokens, self.num_kv_heads, self.head_dim),
            self.k_norm,
            eps,
        )
        value = self.v_proj(normed).view(num_tokens, self.num_kv_heads, self.head_dim)

        freqs = positions.float()[:, None] * self.inv_freq[None, :]
        cos, sin = freqs.cos()[:, None, :], freqs.sin()[:, None, :]
        query = self._rope(query, cos, sin).contiguous()
        key = self._rope(key, cos, sin).contiguous()

        ops.reshape_and_cache_flash(
            key,
            value.contiguous(),
            key_cache,
            value_cache,
            slot_mapping,
            "auto",
            self.unit_scale,
            self.unit_scale,
        )
        attn = flash_attn_varlen_func(
            q=query,
            k=key_cache,
            v=value_cache,
            max_seqlen_q=max_query_len,
            cu_seqlens_q=query_start_loc,
            max_seqlen_k=max_seq_len,
            seqused_k=seq_lens,
            softmax_scale=self.head_dim**-0.5,
            causal=True,
            block_table=block_table,
            fa_version=self.fa_version,
        )
        attn = attn.reshape(num_tokens, -1) * torch.sigmoid(
            gate.reshape(num_tokens, -1)
        )
        hidden = hidden + self.o_proj(attn)
        normed = _gemma_rms_norm(hidden, self.post_attention_layernorm, eps)
        hidden = hidden + self.down_proj(
            F.silu(self.gate_proj(normed)) * self.up_proj(normed)
        )
        return _gemma_rms_norm(hidden, self.norm, eps)


def _load_native_weights(vllm_config: VllmConfig, layer: NativeMTPLayer) -> None:
    model_config = vllm_config.model_config
    root = Path(model_config.model)
    if not root.is_dir():
        # Already downloaded with the target; this resolves the cached snapshot.
        root = Path(
            download_weights_from_hf(
                model_config.model,
                vllm_config.load_config.download_dir,
                ["*.safetensors", "model.safetensors.index.json"],
                model_config.revision,
            )
        )
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        raise ValueError(f"DMTP reads the native MTP weights via {index}.")
    weight_map = json.loads(index.read_text())["weight_map"]
    by_shard: dict[str, list[str]] = defaultdict(list)
    for name in layer.CHECKPOINT_NAMES:
        full = f"mtp.{name}"
        if full not in weight_map:
            raise ValueError(f"Target checkpoint has no native MTP weight {full}.")
        by_shard[weight_map[full]].append(name)
    params = dict(layer.named_parameters())
    for shard, names in by_shard.items():
        with safe_open(str(root / shard), framework="pt", device="cpu") as f:
            for name in names:
                tensor = f.get_tensor(f"mtp.{name}")
                param = params[layer.CHECKPOINT_NAMES[name]]
                if tensor.shape != param.shape:
                    raise ValueError(
                        f"mtp.{name}: expected {tuple(param.shape)}, "
                        f"got {tuple(tensor.shape)}"
                    )
                param.data.copy_(tensor.to(param.dtype))


class NativeMTP:
    """The native layer plus its private KV pool and per-step batch buffers."""

    def __init__(
        self,
        layer: NativeMTPLayer,
        max_num_reqs: int,
        max_num_tokens: int,
        max_model_len: int,
    ):
        self.layer = layer
        device = layer.fc.weight.device
        dtype = layer.fc.weight.dtype
        self.max_num_reqs = max_num_reqs
        # One spare block bounds reads of discarded rows near max_model_len;
        # slot max_num_reqs is private scratch for padded / dummy rows.
        self.blocks_per_req = -(-max_model_len // NATIVE_BLOCK_SIZE) + 1
        self.max_seq_len = self.blocks_per_req * NATIVE_BLOCK_SIZE
        num_blocks = (max_num_reqs + 1) * self.blocks_per_req
        kv_shape = (num_blocks, NATIVE_BLOCK_SIZE, layer.num_kv_heads, layer.head_dim)
        self.key_cache = torch.zeros(kv_shape, dtype=dtype, device=device)
        self.value_cache = torch.zeros(kv_shape, dtype=dtype, device=device)

        hidden = layer.fc.out_features
        self.input_ids = torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
        self.positions = torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
        self.hidden = torch.zeros(max_num_tokens, hidden, dtype=dtype, device=device)
        self.slot_mapping = torch.full(
            (max_num_tokens,), -1, dtype=torch.int64, device=device
        )
        self.query_start_loc = torch.zeros(
            max_num_reqs + 1, dtype=torch.int32, device=device
        )
        self.seq_lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.last_indices = torch.zeros(max_num_reqs, dtype=torch.int64, device=device)
        self.block_table = torch.zeros(
            max_num_reqs, self.blocks_per_req, dtype=torch.int32, device=device
        )
        self.block_offsets = torch.arange(
            self.blocks_per_req, dtype=torch.int32, device=device
        )
        self.token_indices = torch.arange(max_num_tokens, device=device)

    @classmethod
    def from_target(
        cls,
        vllm_config: VllmConfig,
        device: torch.device,
        max_num_reqs: int,
        max_num_tokens: int,
    ) -> "NativeMTP":
        """Build the layer from the target checkpoint's `mtp.*` weights."""
        model_config = vllm_config.model_config
        with torch.device(device):
            layer = NativeMTPLayer(
                model_config.hf_text_config, model_config.dtype
            ).eval()
        if vllm_config.load_config.load_format == "dummy":
            for p in layer.parameters():
                p.data.normal_(0, 0.02)
        else:
            _load_native_weights(vllm_config, layer)
        return cls(layer, max_num_reqs, max_num_tokens, model_config.max_model_len)

    @property
    def kv_bytes(self) -> int:
        return 2 * self.key_cache.numel() * self.key_cache.element_size()

    def prepare(
        self,
        target_input_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden: torch.Tensor,
        query_start_loc: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_reqs: int,
        num_tokens: int,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
    ) -> None:
        """Device-only bookkeeping for one round (no host sync).

        Target row j of a request (at position i) pairs with the token at
        i + 1: the next target input row, or for the last accepted row the
        verifier's bonus / correction token (the next prompt token during a
        chunked prefill). Rows past the accepted prefix still run as queries so
        the causal diagonal stays aligned, but they write no KV.
        """
        n, t = num_reqs, num_tokens
        offsets = query_start_loc[: n + 1].long()
        ends = offsets[1:] - num_rejected[:n].long()
        slots = idx_mapping[:n].long()
        anchors = torch.where(
            num_sampled[:n] > 0,
            last_sampled.view(-1)[slots],
            next_prefill_tokens.view(-1)[slots],
        )
        indices = self.token_indices[:t]
        rows = torch.searchsorted(offsets[1:].contiguous(), indices, right=True)
        successors = target_input_ids[(indices + 1).clamp(max=t - 1)]
        self.input_ids[:t] = torch.where(
            indices == ends[rows] - 1, anchors[rows], successors
        )
        self.hidden[:t] = target_hidden[:t]
        positions = target_positions[:t]
        # Matches the reference runtime: the row (h_i, x_{i+1}) has RoPE i + 1.
        self.positions[:t] = positions + 1
        stride = self.blocks_per_req * NATIVE_BLOCK_SIZE
        self.slot_mapping[:t] = torch.where(
            indices < ends[rows], slots[rows] * stride + positions, -1
        )
        self.last_indices[:n] = ends - 1
        self.query_start_loc[: n + 1] = offsets
        self.seq_lens[:n] = positions[offsets[:-1]] + (offsets[1:] - offsets[:-1])
        self.block_table[:n] = slots[:, None] * self.blocks_per_req + self.block_offsets

    def prepare_dummy(self, num_tokens: int) -> tuple[int, int]:
        """Lay out num_tokens dummy rows as sequences that all read the scratch
        slot and write no KV. Returns the dummy (num_reqs, num_tokens)."""
        device = self.positions.device
        seq_len = min(self.max_seq_len, num_tokens)
        num_reqs = min(-(-num_tokens // seq_len), self.max_num_reqs)
        num_tokens = min(num_tokens, num_reqs * seq_len)
        starts = torch.arange(num_reqs + 1, device=device) * seq_len
        starts = starts.clamp(max=num_tokens)
        self.input_ids[:num_tokens] = 0
        self.positions[:num_tokens] = (
            torch.arange(num_tokens, device=device) % seq_len + 1
        )
        self.hidden[:num_tokens] = 0
        self.slot_mapping[:num_tokens] = -1
        self.query_start_loc[: num_reqs + 1] = starts
        self.seq_lens[:num_reqs] = starts[1:] - starts[:-1]
        self.last_indices[:num_reqs] = starts[1:] - 1
        self.block_table[:num_reqs] = (
            self.max_num_reqs * self.blocks_per_req + self.block_offsets
        )
        return num_reqs, num_tokens

    def forward(
        self,
        num_reqs: int,
        num_tokens: int,
        max_query_len: int,
        embed: nn.Module,
    ) -> torch.Tensor:
        """Run the prepared rows; returns the hidden of each request's last
        accepted row, [num_reqs, hidden]."""
        out = self.layer(
            embed(self.input_ids[:num_tokens]),
            self.hidden[:num_tokens],
            self.positions[:num_tokens],
            self.key_cache,
            self.value_cache,
            self.slot_mapping[:num_tokens],
            self.query_start_loc[: num_reqs + 1],
            self.seq_lens[:num_reqs],
            self.block_table[:num_reqs],
            max_query_len,
            self.max_seq_len,
        )
        return out[self.last_indices[:num_reqs]]
