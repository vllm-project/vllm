# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo attention: GQA with per-head QK RMSNorm; sliding-window layers use
interleaved RoPE, global layers use no position encoding."""

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.config import CacheConfig, get_current_vllm_config
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope

from ..configs import ErgoConfig


class ErgoAttention(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        layer_id: int,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.head_dim = config.head_dim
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
            quant_config=quant_config,
            prefix=f"{prefix}.wo",
        )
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
        vllm_config = get_current_vllm_config()
        backend = self.attn.attn_backend
        # The QK-norm/RoPE kernel can also write K/V to the cache. Off under
        # `--monokernel`, whose launches write K/V themselves and whose stock
        # steps keep the separate insert. Its own flag: `--monokernel` sets
        # kv_cache_update_bypass for cache dtypes this kernel cannot write.
        self.fuse_kv_insert = (
            not vllm_config.kernel_config.monokernel
            and backend.supports_kv_cache_update_bypass
            and not backend.forward_includes_kv_cache_update
            and self.attn.kv_cache_dtype in ("auto", "bfloat16", "fp8", "fp8_e4m3")
            and vllm_config.parallel_config.decode_context_parallel_size == 1
        )
        self.attn.kv_cache_update_bypass = self.fuse_kv_insert
        # `--monokernel`: the launch of the MoE layer before this one writes
        # this layer's k / v to the cache and runs attention with key=None
        # (`mono.runtime`), where the backend supports a model-written cache.
        if vllm_config.kernel_config.monokernel:
            from .mono.runtime import launch_writes_kv

            self.attn.kv_cache_update_bypass = (
                launch_writes_kv(config, layer_id)
                and backend.supports_kv_cache_update_bypass
                and not backend.forward_includes_kv_cache_update
            )

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.wo(self.core(positions, x))
        return output

    def core(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """The attention output before `wo` (its input)."""
        qkv, _ = self.wqkv(x)
        if self.fuse_kv_insert:
            self._qk_norm_rope_kv_insert(qkv, positions)
            return self.attn(qkv[:, : self.q_size], None, None)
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
        return self.attn(q, k, v)

    def _qk_norm_rope_kv_insert(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> None:
        """Norm and rotate q/k in place and write k/v to the cache."""
        attn, rope = self.attn, self.rotary_emb
        _, _, kv_cache, slot_mapping = get_attention_context(attn.layer_name)
        # No slots during profiling: norm and rotate only.
        insert = slot_mapping is not None and kv_cache.numel() > 0
        ops.fused_muse_spark_qknorm_rope_kv_insert(
            qkv,
            positions,
            self.wqkv.num_heads,
            self.wqkv.num_kv_heads,
            self.head_dim,
            self.eps,
            cos_sin_cache=None if rope is None else rope.cos_sin_cache,
            rotary_dim=0 if rope is None else self.head_dim,
            slot_mapping=slot_mapping if insert else None,
            kv_cache=kv_cache if insert else None,
            block_size=kv_cache.shape[2] if insert else 0,
            kv_cache_dtype=attn.kv_cache_dtype,
            k_scale=attn._k_scale,
            v_scale=attn._v_scale,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
        )
