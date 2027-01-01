# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""River-1 Engram: n-gram memory rows gated into the residual streams."""

from typing import Any

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_engram_dp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata
from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLEDeviceEmbedding,
    Qwen4ExpPLEEmbedding,
    Qwen4ExpPLEPinnedHostEmbedding,
    Qwen4ExpPLESharedHostEmbedding,
    Qwen4ExpPLEUnquantizedEmbeddingMethod,
)
from vllm.transformers_utils.configs.river1 import River1Config


class River1NgramHash(nn.Module):
    """Maps each token to the table rows of the n-grams ending at it."""

    def __init__(self, spec: dict[str, Any], conv_state_name: str) -> None:
        super().__init__()
        self.conv_state_name = conv_state_name
        self.max_ngram: int = spec["max_ngram"]
        self.heads: int = spec["heads"]
        self.pad_id: int = spec["pad_compressed_id"]
        self.register_buffer(
            "token_map", torch.tensor(spec["token_map"]), persistent=False
        )
        for name in ("multipliers", "primes", "offsets"):
            values = torch.tensor([layer[name] for layer in spec["layers"]])
            self.register_buffer(name, values, persistent=False)

    def forward(
        self, input_ids: torch.Tensor, lookback_token_ids: torch.Tensor
    ) -> torch.Tensor:
        """Return `[layers, T, (max_ngram - 1) * heads]` table rows."""
        num_tokens = input_ids.shape[0]
        attn_metadata = get_forward_context().attn_metadata
        m = None
        if isinstance(attn_metadata, dict):
            m = attn_metadata.get(self.conv_state_name)
        if m is None:  # memory profiling
            return self.offsets[:, None].expand(-1, num_tokens, -1)
        assert isinstance(m, InklingSconvMetadata)

        # Tokens ending at each row, newest first, from the batch or the lookback.
        rows = torch.arange(num_tokens, device=input_ids.device)[:, None]
        rows = rows - torch.arange(self.max_ngram, device=input_ids.device)
        missing = m.query_start[:, None] - rows
        col = (missing - 1).clamp(0, self.max_ngram - 2)
        history = lookback_token_ids[m.seq_idx[:, None], col]
        tokens = torch.where(missing > 0, history, input_ids[rows.clamp_min(0)])
        grams = self.token_map[tokens.clamp_min(0)]
        grams = torch.where(tokens < 0, self.pad_id, grams)

        products = grams * self.multipliers[:, None]
        rolling = products[..., 0]
        hashes = []
        for shift in range(1, self.max_ngram):
            rolling = rolling ^ products[..., shift]
            hashes.append(rolling)
        keys = torch.stack(hashes, dim=-1).repeat_interleave(self.heads, dim=-1)
        return keys % self.primes[:, None] + self.offsets[:, None]


class River1Engram(nn.Module):
    def __init__(self, vllm_config: VllmConfig, layer_idx: int, prefix: str) -> None:
        super().__init__()
        config: River1Config = vllm_config.model_config.hf_config
        engram_config = vllm_config.engram_config
        assert config.engram_config is not None and engram_config is not None
        dim = config.engram_config["dim"]
        num_lookups = (config.engram_config["max_ngram"] - 1) * (
            config.engram_config["heads"]
        )
        self.eps = config.qk_norm_eps
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens

        table_cls: type[Qwen4ExpPLEEmbedding] = Qwen4ExpPLEPinnedHostEmbedding
        if not engram_config.cpu_offload:
            table_cls = Qwen4ExpPLEDeviceEmbedding
        elif engram_config.dp_shared_memory and get_engram_dp_group() is not None:
            table_cls = Qwen4ExpPLESharedHostEmbedding
        self.table = table_cls(
            config.engram_config["table_rows"][str(layer_idx)],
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
            # The side-stream lookup outlives the storage of the hash output.
            self.register_buffer(
                "prefetch_rows",
                torch.empty(max_tokens, num_lookups, dtype=torch.long),
                persistent=False,
            )
        streams, hidden_size = config.mhc_streams, config.hidden_size
        self.wkv = ColumnParallelLinear(
            num_lookups * dim,
            (streams + 1) * hidden_size,
            bias=False,
            gather_output=True,
            quant_config=vllm_config.quant_config,
            return_bias=False,
            prefix=f"{prefix}.wkv",
        )
        self.q = nn.Parameter(torch.empty(streams, hidden_size), requires_grad=False)
        self.k = nn.Parameter(torch.empty(streams, hidden_size), requires_grad=False)

    def prefetch(self, rows: torch.Tensor) -> None:
        """Start reading a host table's rows while earlier layers run."""
        if self.table.supports_prefetch:
            buffer = self.prefetch_rows[: rows.shape[0]]
            self.table.start_prefetch(buffer.copy_(rows))

    def forward(self, x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """Add the gated value to each of the `[T, streams, hidden]` streams."""
        if self.table.supports_prefetch:
            values = self.table.finalize_prefetch(rows.shape[0])
        else:
            values = self.table(rows).flatten(1)
        _, streams, hidden_size = x.shape
        stream = x.float()
        kv = self.wkv(values).float().view(-1, streams + 1, hidden_size)
        key, value = kv[:, :-1], kv[:, -1:]
        dot = (stream * self.q.float() * self.k.float() * key).sum(-1)
        for t in (stream, key):
            dot = dot * torch.rsqrt(t.square().mean(-1) + self.eps)
        dot = dot * hidden_size**-0.5
        gate = torch.sigmoid(dot * (dot.square() + 1e-6).pow(-0.25))
        return (stream + gate[..., None] * value).to(x.dtype)
