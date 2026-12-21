# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo attention: GQA with per-head QK RMSNorm; sliding-window layers use
interleaved RoPE, global layers use no position encoding."""

import os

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
        gemm_rs: bool = False,
    ) -> None:
        """With `gemm_rs`, `wo` runs fused with the sequence-parallel
        reduce-scatter when the GEMM-RS kernel can run it."""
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
            # Reduced at the block boundary, or reduce-scattered.
            reduce_results=False,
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
        # The QK-norm/RoPE kernel can also write K/V to the cache and, for an
        # FP8 KV cache, emit the FP8 query the attention layer would otherwise
        # quantize separately.
        backend = self.attn.attn_backend
        self.fuse_kv_insert = (
            backend.supports_kv_cache_update_bypass
            and not backend.forward_includes_kv_cache_update
            and self.attn.kv_cache_dtype
            in ("auto", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2")
            and get_current_vllm_config().parallel_config.decode_context_parallel_size
            == 1
        )
        self.attn.kv_cache_update_bypass = self.fuse_kv_insert
        query_quant = self.attn.query_quant
        self.fp8_query = (
            self.fuse_kv_insert
            and query_quant is not None
            and query_quant.group_shape.is_per_tensor()
        )
        if not is_local and os.getenv("ERGO_SM90_GLOBAL_ATTN") == "1":
            from .ops.sm90.attention_dispatch import attach as attach_sm90_global

            attach_sm90_global(self)
        if is_local and os.getenv("ERGO_SM90_FA3_BF16_SWA_PREFILL") == "1":
            from .ops.sm90.attention_dispatch import (
                attach_swa_prefill as attach_sm90_swa_prefill,
            )

            attach_sm90_swa_prefill(self)
        if os.getenv("ERGO_SM90_QKV_FRONT") == "1":
            from .ops.sm90.qkv_front import prepare_sm90_qkv_front

            prepare_sm90_qkv_front()

    def forward(
        self, positions: torch.Tensor, x: torch.Tensor, sequence_parallel: bool
    ) -> torch.Tensor:
        """Under sequence parallelism `x` and the output are token shards;
        otherwise the output is TP-partial."""
        if sequence_parallel:
            x = sp_all_gather(x)[: positions.shape[0]]
        q_fused = None
        if (
            self.fuse_kv_insert
            and not self.fp8_query
            and os.getenv("ERGO_SM90_QKV_FRONT") == "1"
        ):
            from .ops.sm90.qkv_front import try_sm90_qkv_front

            q_fused = try_sm90_qkv_front(self, x, positions)
        if q_fused is not None:
            output = None
            if os.getenv("ERGO_SM90_SWA_ATTN") == "1":
                from .ops.sm90.swa_attention import try_sm90_swa_attn

                output = try_sm90_swa_attn(self, q_fused)
            if output is None:
                output = self.attn(q_fused, None, None, output_dtype=x.dtype)
        else:
            qkv, _ = self.wqkv(x)
            if self.fuse_kv_insert:
                q = self._qk_norm_rope_kv_insert(qkv, positions)
                output = None
                if os.getenv("ERGO_SM90_SWA_ATTN") == "1":
                    from .ops.sm90.swa_attention import try_sm90_swa_attn

                    output = try_sm90_swa_attn(self, q)
                if output is None:
                    output = self.attn(q, None, None, output_dtype=x.dtype)
            else:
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
            sequence_parallel
            and self.gemm_rs is not None
            and output.shape[0] >= _GEMM_RS_MIN_ROWS
            and self.gemm_rs.should_run(output)
        ):
            return self.gemm_rs.apply(output, self.wo)
        if not sequence_parallel and getattr(self, "_sm90_wo_publish", False):
            wo_up = getattr(self, "_sm90_wo_unpooler", None)
            wo_sc = getattr(self, "_sm90_wo_scratch", None)
            if (
                wo_up is not None
                and wo_sc is not None
                and getattr(wo_up, "min_m", 1) <= output.shape[0] <= wo_up.max_m
                and output.dtype == torch.bfloat16
            ):
                out = wo_up.run(
                    output if output.is_contiguous() else output.contiguous(),
                    wo_sc[: output.shape[0]],
                )
                self._sm90_wo_was_published = True
                return out
        output, _ = self.wo(output)
        return sp_reduce_scatter(output) if sequence_parallel else output

    def _qk_norm_rope_kv_insert(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Norm and rotate q/k in place, write k/v to the cache, and return the
        query: FP8 when the attention backend takes one."""
        attn, rope = self.attn, self.rotary_emb
        _, _, kv_cache, slot_mapping = get_attention_context(attn.layer_name)
        # No slots during profiling: norm and rotate only.
        insert = slot_mapping is not None and kv_cache.numel() > 0
        q_fp8 = (
            qkv.new_empty((qkv.shape[0], self.q_size), dtype=torch.float8_e4m3fn)
            if self.fp8_query
            else None
        )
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
            q_fp8_out=q_fp8,
            q_scale=None if q_fp8 is None else attn._q_scale,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
        )
        return qkv[:, : self.q_size] if q_fp8 is None else q_fp8
