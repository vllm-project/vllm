# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The sparse MQA stage with its DSA indexer."""

from typing import Any

import torch

from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
    FlashInferCutedslMxfp8LinearKernel,
)

from . import stages
from .attention_front import GROUP, MAX_ROWS, AttentionFront, Weight
from .stock import unreduced


class FusedAttention(stages.AttentionStage):
    """One launch for all projections and cache writes, then the stock selection,
    sparse MQA and o_proj."""

    @classmethod
    def unsupported(cls, modules):
        if not all(
            attn.indexer is not None
            and attn.indexer.use_fused_fp8
            and attn.attn.impl.is_fp8
            for attn in modules
        ):
            return "a DSA indexer in every layer, with fp8 caches"
        linears = [
            linear for attn in modules for linear in (attn.qkv_proj, attn.indexer.wq_b)
        ]
        # `Weight.of` reads the layout of these.
        if not (
            all(linear.weight.dtype == torch.bfloat16 for linear in linears)
            or all(
                isinstance(
                    getattr(linear.quant_method, "kernel", None),
                    FlashInferCutedslMxfp8LinearKernel,
                )
                for linear in linears
            )
        ):
            return "BF16 linears or the flashinfer_cutedsl linear_backend for MXFP8"
        return None

    def supports(self, rows: int) -> bool:
        return rows <= MAX_ROWS

    def prepare(self, rows) -> None:
        for attn in self.modules:
            # A submodule, so that a weight reload also refreshes its scales.
            attn.specialized_front = _front(attn)
        self.modules[0].specialized_front.prepare()
        indexer = self.modules[0].indexer
        # The padded heads stay zero.
        shape = (max(rows), indexer.n_heads_padded)
        device = indexer.topk_indices_buffer.device
        self.index_q = torch.zeros(
            *shape, GROUP, dtype=torch.float8_e4m3fn, device=device
        )
        self.index_weights = torch.zeros(shape, dtype=torch.bfloat16, device=device)

    def __call__(self, step, attn, read):
        layer, index = attn.attn, attn.indexer
        cache = index.k_cache
        metadata = step.metadata[layer.layer_name]
        x = read.normed
        rows = x.shape[0]
        query = x.new_empty(rows, attn.num_heads, attn.head_dim)
        index_q, index_weights = self.index_q[:rows], self.index_weights[:rows]
        attn.specialized_front(
            x, metadata.slot_mapping, query, layer.kv_cache[:, 0],
            step.metadata[cache.prefix].slot_mapping, index_q, index_weights,
            cache.kv_cache, index.topk_indices_buffer[:rows],
        )  # fmt: skip
        index.indexer_op(x, index_q, None, index_weights)
        output = torch.empty_like(query)
        layer.impl.forward(layer, query, None, None, layer.kv_cache, metadata, output)
        with unreduced(attn.o_proj):
            return attn.o_proj(output.flatten(1))[0]


def _front(attn: Any) -> AttentionFront:
    indexer = attn.indexer
    q_norm, k_norm = indexer.q_input_norm, indexer.k_norm
    return AttentionFront(
        Weight.of(attn.qkv_proj),
        Weight.of(indexer.wq_b),
        indexer.wk_weights_proj.weight.data,
        (q_norm.weight.data, q_norm.bias.data, q_norm.eps),
        (k_norm.weight.data, k_norm.bias.data, k_norm.eps),
        padded_heads=indexer.n_heads_padded,
        weight_scale=indexer.weights_scale,
        q_floor=indexer.q_amax_floor,
        k_floor=indexer.k_amax_floor,
        kv_floor=attn.attn.impl.fp8_kv_cache_scale_floor,
    )
