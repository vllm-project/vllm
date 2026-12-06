# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo attention: GQA with per-head QK RMSNorm; sliding-window layers use
interleaved RoPE, global layers use no position encoding."""

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.config import CacheConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter

from ..configs import ErgoConfig

# Below this many rows GEMM-RS is no faster than `wo` + reduce-scatter.
_GEMM_RS_MIN_ROWS = 768


class ErgoAttention(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        layer_id: int,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
        sequence_parallel: bool = False,
        gemm_rs: bool = False,
    ) -> None:
        """With `gemm_rs`, `wo` runs fused with the sequence-parallel
        reduce-scatter when the GEMM-RS kernel can run it."""
        super().__init__()
        self.head_dim = config.head_dim
        self.sequence_parallel = sequence_parallel
        self.eps = config.rms_norm_eps
        is_local = config.is_local_layer(layer_id)
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wqkv",
        )
        self.wo = RowParallelLinear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=False,
            reduce_results=not sequence_parallel,
            quant_config=quant_config,
            prefix=f"{prefix}.wo",
        )
        self.gemm_rs = None
        if gemm_rs:
            from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
                get_gemm_rs_ar,
            )

            kernel = get_gemm_rs_ar()
            if kernel.can_run(self.wo):
                self.gemm_rs = kernel
            else:
                kernel.warn_incompatible_projection()
        self.q_size = self.wqkv.num_heads * self.head_dim
        self.kv_size = self.wqkv.num_kv_heads * self.head_dim
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps, dtype=torch.float32)
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps, dtype=torch.float32)
        self.rotary_emb = (
            get_rope(
                config.head_dim,
                max_position=config.max_position_embeddings,
                is_neox_style=False,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": config.rope_theta,
                },
                # fp32 cos/sin and rotation, as in the reference implementation.
                dtype=torch.float32,
            )
            if is_local
            else None
        )
        scale = config.head_dim**-0.5
        if not is_local and config.global_attention_scale is not None:
            scale *= config.global_attention_scale
        self.attn = Attention(
            self.wqkv.num_heads,
            config.head_dim,
            scale,
            num_kv_heads=self.wqkv.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            # vLLM's window counts the current token.
            per_layer_sliding_window=config.local_attention_window
            if is_local
            else None,
            prefix=f"{prefix}.attn",
        )

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Under sequence parallelism `x` and the output are token shards."""
        if self.sequence_parallel:
            x = sp_all_gather(x)[: positions.shape[0]]
        qkv, _ = self.wqkv(x)
        rope = self.rotary_emb
        ops.fused_qk_norm_rope(
            qkv,
            self.wqkv.num_heads,
            self.wqkv.num_kv_heads,
            self.wqkv.num_kv_heads,
            self.head_dim,
            self.eps,
            self.q_norm.weight,
            self.k_norm.weight,
            None if rope is None else rope.cos_sin_cache,
            False,
            None if rope is None else positions,
        )
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        output = self.attn(q, k, v)
        if (
            self.gemm_rs is not None
            and output.shape[0] >= _GEMM_RS_MIN_ROWS
            and self.gemm_rs.should_run(output)
        ):
            return self.gemm_rs.apply(output, self.wo)
        output, _ = self.wo(output)
        return sp_reduce_scatter(output) if self.sequence_parallel else output
