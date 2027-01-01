# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""River-1 Engram: n-gram memory rows gated into the residual streams."""

from typing import Any

import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig
from vllm.distributed import get_engram_dp_group
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.models.deepseek_v41.common.engram import engram_gated_update
from vllm.models.inkling.nvidia.ops.sconv import update_conv_window
from vllm.models.inkling.nvidia.sconv_swa_attn import PagedConvState
from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLEDeviceEmbedding,
    Qwen4ExpPLEEmbedding,
    Qwen4ExpPLEPinnedHostEmbedding,
    Qwen4ExpPLESharedHostEmbedding,
    Qwen4ExpPLEUnquantizedEmbeddingMethod,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.river1 import River1Config
from vllm.triton_utils import HAS_TRITON

HASH_ALGORITHM = "splitmix64-multiplicative-xor-v1"
# Bf16 channels that hold one int32 token id in a conv-state stream.
TOKEN_STREAM_WIDTH = 2
SMOOTH_GATE_CLAMP = 1e-6


class River1NgramHash(nn.Module):
    """Maps each token to the table rows of the n-grams ending at it.

    The preceding tokens of each request are a stream of `conv_state`, so they
    follow its KV blocks through prefix caching, preemption and KV transfer.
    """

    def __init__(
        self, spec: dict[str, Any], conv_state: PagedConvState, stream_idx: int
    ) -> None:
        super().__init__()
        if spec["hash_algorithm"] != HASH_ALGORITHM:
            raise ValueError(f"Unsupported Engram hash {spec['hash_algorithm']!r}")
        self.conv_state = conv_state
        self.stream_idx = stream_idx
        self.max_ngram: int = spec["max_ngram"]
        self.heads: int = spec["heads"]
        self.pad_id: int = spec["pad_compressed_id"]
        layers = spec["layers"]
        for name, values, dtype in (
            ("token_map", spec["token_map"], torch.int32),
            ("multipliers", [layer["multipliers"] for layer in layers], torch.int64),
            ("primes", [layer["primes"] for layer in layers], torch.int64),
            ("offsets", [layer["offsets"] for layer in layers], torch.int64),
        ):
            self.register_buffer(
                name, torch.tensor(values, dtype=dtype), persistent=False
            )

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Return `[layers, T, (max_ngram - 1) * heads]` table rows."""
        grams = self.multipliers.new_empty(input_ids.shape[0], self.max_ngram)
        self._write_grams(self.token_map[input_ids], positions, grams)
        products = grams * self.multipliers[:, None]
        rolling = products[..., 0]
        hashes = []
        # Products of a hash stay below 2**63, so signed int64 is exact.
        for shift in range(1, self.max_ngram):
            rolling = rolling ^ products[..., shift]
            hashes.append(rolling)
        keys = torch.stack(hashes, dim=-1).repeat_interleave(self.heads, dim=-1)
        return keys % self.primes[:, None] + self.offsets[:, None]

    @eager_break_during_capture
    def _write_grams(
        self, tokens: torch.Tensor, positions: torch.Tensor, output: torch.Tensor
    ) -> None:
        """Fill `[T, max_ngram]` with the tokens ending at each one, newest first.

        Runs eagerly in piecewise CUDA graphs: torch indexing bounds the block
        table by the number of requests in the captured batch.
        """
        m = self.conv_state.get_metadata()
        if m is None:
            output.fill_(self.pad_id)
            return
        # Stored off by one: the window is zero before the start of a sequence.
        window = update_conv_window(
            (tokens + 1)[:, None].view(torch.int16),
            self.conv_state.kv_cache.view(torch.int16),
            positions,
            m.block_table,
            m.seq_idx,
            m.slot_mapping,
            m.query_start,
            *self.conv_state.stream_ranges[self.stream_idx],
            self.max_ngram,
        )
        grams = window.contiguous().view(torch.int32).squeeze(-1).flip(1) - 1
        output.copy_(torch.where(grams < 0, self.pad_id, grams))


def _table_cls(vllm_config: VllmConfig) -> type[Qwen4ExpPLEEmbedding]:
    engram_config = vllm_config.engram_config
    assert engram_config is not None
    if current_platform.is_cpu() or not engram_config.cpu_offload:
        return Qwen4ExpPLEDeviceEmbedding
    if engram_config.dp_shared_memory and get_engram_dp_group() is not None:
        return Qwen4ExpPLESharedHostEmbedding
    return Qwen4ExpPLEPinnedHostEmbedding


class River1Engram(nn.Module):
    def __init__(
        self, vllm_config: VllmConfig, spec: dict[str, Any], num_rows: int, prefix: str
    ) -> None:
        super().__init__()
        config: River1Config = vllm_config.model_config.hf_config
        assert config.engram_config is not None
        dim = config.engram_config["dim"]
        num_lookups = (spec["max_ngram"] - 1) * spec["heads"]
        self.streams, self.hidden_size = config.mhc_streams, config.hidden_size
        self.eps = config.qk_norm_eps
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.table = _table_cls(vllm_config)(
            num_rows,
            dim,
            params_dtype=torch.bfloat16,
            padding_size=64,
            prefix=f"{prefix}.table",
            embedding_method=Qwen4ExpPLEUnquantizedEmbeddingMethod(),
            num_ngram_heads=num_lookups,
            max_total_tokens=max_tokens,
            data_parallel_rank=vllm_config.parallel_config.data_parallel_rank,
        )
        if self.table.supports_prefetch:
            # The lookup on the side stream outlives the hash output's storage.
            self.register_buffer(
                "prefetch_rows",
                torch.empty(max_tokens, num_lookups, dtype=torch.long),
                persistent=False,
            )
        self.wkv = ColumnParallelLinear(
            num_lookups * dim,
            (self.streams + 1) * self.hidden_size,
            bias=False,
            gather_output=True,
            quant_config=vllm_config.quant_config,
            return_bias=False,
            prefix=f"{prefix}.wkv",
        )
        for name in ("q", "k"):
            gains = torch.empty(self.streams, self.hidden_size)
            self.register_parameter(name, nn.Parameter(gains, requires_grad=False))

    def prefetch(self, rows: torch.Tensor) -> None:
        """Start reading a host table's rows while earlier layers run."""
        if self.table.supports_prefetch:
            buffer = self.prefetch_rows[: rows.shape[0]]
            self.table.start_prefetch(buffer.copy_(rows))

    def forward(self, x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        if self.table.supports_prefetch:
            values = self.table.finalize_prefetch(rows.shape[0])
        else:
            values = self.table(rows).flatten(1)
        return self._gated_update(x, self.wkv(values))

    def _gated_update(self, x: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        if HAS_TRITON:
            return engram_gated_update(
                x, kv, self.q, self.k, self.eps, SMOOTH_GATE_CLAMP, smooth=True
            )
        kv = kv.float().view(-1, self.streams + 1, self.hidden_size)
        key, value, stream = kv[:, :-1], kv[:, -1:], x.float()
        dot = (stream * self.q.float() * self.k.float() * key).sum(-1)
        for t in (stream, key):
            dot = dot * torch.rsqrt(t.square().mean(-1) + self.eps)
        dot = dot * self.hidden_size**-0.5
        gate = torch.sigmoid(dot * (dot.square() + SMOOTH_GATE_CLAMP).pow(-0.25))
        return (stream + gate[..., None] * value).to(x.dtype)
