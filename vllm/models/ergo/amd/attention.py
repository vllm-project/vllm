# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo attention: GQA with per-head QK RMSNorm; sliding-window layers use
interleaved RoPE, global layers use no position encoding."""

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm import envs
from vllm.config import CacheConfig, get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import (
    get_attention_context,
    unified_kv_cache_update,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.common.ops.sequence_parallel import sp_all_gather

from ..configs import ErgoConfig
from .akr_attention import ErgoAttentionKernels, decode_only
from .ops.sequence_parallel import sp_reduce_scatter_fp32
from .ops.ulysses_exchange import KVCacheRows, UlyssesExchange
from .sampled_rows import SampledRows

# Smaller token-sharded steps all-gather and reduce-scatter around attention:
# over RCCL, Ulysses only gets ahead from about 3k tokens at TP8 on MI355X.
ULYSSES_MIN_TOKENS = 4096
# The same on the peer pull by TP size, for eager steps with prompt tokens.
ULYSSES_PULL_MIN_TOKENS = {8: 1280}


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
        # `--monokernel`: the launch of the MoE layer before this one writes
        # this layer's k / v to the cache and runs attention with key=None
        # (`mono.runtime`), where the backend supports a model-written cache.
        if get_current_vllm_config().kernel_config.monokernel:
            from .mono.runtime import launch_writes_kv

            backend = self.attn.attn_backend
            self.attn.kv_cache_update_bypass = (
                launch_writes_kv(config, layer_id)
                and backend.supports_kv_cache_update_bypass
                and not backend.forward_includes_kv_cache_update
            )
        self.akr = ErgoAttentionKernels(self, is_local)
        # Set by `ErgoModel` for `ulysses_prefill`.
        self.ulysses = False
        self.ulysses_min_tokens = ULYSSES_MIN_TOKENS
        self.ulysses_weights: tuple[torch.Tensor, torch.Tensor] | None = None
        self.ulysses_exchange: UlyssesExchange | None = None

    def process_weights_after_loading(self) -> None:
        if self.ulysses:
            self._gather_ulysses_weights()
        self.akr.load(self)

    def _gather_ulysses_weights(self) -> None:
        """Gather the full QKV (per rank `[q|k|v]`, in rank order) and O weights,
        before `akr.load` packs them. A reload refills them in place."""
        if {self.wqkv.weight.dtype, self.wo.weight.dtype} != {torch.bfloat16}:
            raise ValueError("Ergo ulysses_prefill needs BF16 attention weights.")
        qkv = tensor_model_parallel_all_gather(self.wqkv.weight.data.contiguous(), 0)
        o = tensor_model_parallel_all_gather(self.wo.weight.data.contiguous(), 1)
        if self.ulysses_weights is None:
            self.ulysses_weights = (qkv, o)
        else:
            for held, new in zip(self.ulysses_weights, (qkv, o)):
                held.copy_(new)

    def forward(
        self,
        positions: torch.Tensor,
        x: torch.Tensor,
        sequence_parallel: bool = False,
    ) -> torch.Tensor:
        """With `sequence_parallel`, `x` and the output hold the current rank's
        `sp_shard` rows."""
        num_tokens = positions.shape[0]
        if (
            sequence_parallel
            and self.ulysses_weights is not None
            and num_tokens >= self.ulysses_min_tokens
        ):
            qkv_weight, o_weight = self.ulysses_weights
            rows = x.shape[0]
            if exchange := self.exchange_for(num_tokens):
                q, k, v, stored = self._pull_qkv(exchange, positions, x)
                self.attn(
                    q,
                    k,
                    v,
                    output=exchange.o_buffer[:num_tokens],
                    kv_stored=stored,
                )
                x = exchange.pull_tokens(num_tokens, rows)
            else:
                qkv = _to_heads(torch.ops.vllm.rocm_unquantized_gemm(x, qkv_weight))
                qkv = qkv[:num_tokens]
                self.qk_norm_rope(qkv, positions)
                q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
                x = _to_tokens(self.attn(q, k, v), rows)
            return torch.ops.vllm.rocm_unquantized_gemm(x, o_weight)
        if sequence_parallel:
            x = sp_all_gather(x)[:num_tokens]
        output = self.akr.wo_proj(self, self.core(positions, x))
        return sp_reduce_scatter_fp32(output) if sequence_parallel else output

    def _pull_qkv(
        self, exchange: UlyssesExchange, positions: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """This rank's heads of Q, K and V of every row, from its `sp_shard` rows
        `x`, and whether K and V are in the cache already."""
        assert self.ulysses_weights is not None
        rows = x.shape[0]
        gemm_into(x, self.ulysses_weights[0], exchange.q_buffer[:rows])
        cache = self._bf16_cache_rows(positions.shape[0])
        q, k, v = exchange.pull_heads_normed(
            rows,
            self.q_norm.weight,
            self.k_norm.weight,
            self.eps,
            positions,
            None if self.rotary_emb is None else self.rotary_emb.cos_sin_cache,
            cache,
        )
        return q, k, v, cache is not None

    def store_kv(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Store K and V of every row of a step on the peer pull, and return Q for
        `attend_sampled`."""
        exchange = self.exchange_for(positions.shape[0])
        assert exchange is not None
        q, k, v, stored = self._pull_qkv(exchange, positions, x)
        # No O exchange follows, and the next exchange stages the same region.
        exchange.handle.barrier()
        if not stored:
            heads = self.wqkv.num_kv_heads, self.head_dim
            unified_kv_cache_update(
                k.view(-1, *heads), v.view(-1, *heads), self.attn.layer_name
            )
        return q

    def attend_sampled(self, q: torch.Tensor, sampled: SampledRows) -> torch.Tensor:
        """The output of the sampled rows, as of a decode step's, under their
        forward context."""
        output = self.attn(q[sampled.query_rows], None, None)
        return self.akr.wo_proj(self, output[sampled.query_index])

    def exchange_for(self, num_tokens: int) -> UlyssesExchange | None:
        """The peer pull, where a token-sharded step of `num_tokens` tokens runs
        on it. The same on every rank, as its barriers pair up."""
        exchange = self.ulysses_exchange
        if num_tokens < self.ulysses_min_tokens or exchange is None:
            return None
        return exchange if exchange.applies(num_tokens) else None

    def _bf16_cache_rows(self, num_tokens: int) -> KVCacheRows | None:
        """This layer's KV cache where the pull can write it: BF16, one KV head, a
        slot for each of the `num_tokens` rows."""
        _, layer, cache, slots = get_attention_context(self.attn.layer_name)
        if (
            slots is None
            or slots.shape[0] < num_tokens
            or cache.dtype != torch.bfloat16
            or layer.num_kv_heads != 1
            or not layer.attn_backend.supports_kv_cache_update_bypass
        ):
            return None
        # [blocks, block size, 1 head, D]
        k, v = layer.impl._split_kv_cache(cache, use_typed=True)
        return k, v, slots, k.shape[1], k.stride(0), k.stride(1)

    def core(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """The attention output before `wo` (its input)."""
        qkv, kv_inserted = self.akr.qkv_proj(self, positions, x)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if kv_inserted and decode_only(self.attn.layer_name):
            k = v = None
        return self.attn(q, k, v)

    def qk_norm_rope(self, qkv: torch.Tensor, positions: torch.Tensor) -> None:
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


def gemm_into(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    """`out = rocm_unquantized_gemm(x, weight)`, written in place by AITER's GEMM."""
    from vllm._aiter_ops import rocm_aiter_ops

    if rocm_aiter_ops.is_tgemm_enabled() and not envs.VLLM_BATCH_INVARIANT:
        from aiter.tuned_gemm import tgemm

        tgemm.mm(x, weight, out=out)
    else:
        out.copy_(torch.ops.vllm.rocm_unquantized_gemm(x, weight))


def _to_heads(x: torch.Tensor) -> torch.Tensor:
    """`[rows, tp * cols]` `sp_shard` rows, columns grouped by owning rank ->
    `[tp * rows, cols]`: every token's columns of the current rank, padding last."""
    tp = get_tensor_model_parallel_world_size()
    send = x.view(x.shape[0], tp, -1).transpose(0, 1).contiguous()
    return _all_to_all(send).flatten(0, 1)


def _to_tokens(x: torch.Tensor, rows: int) -> torch.Tensor:
    """`[num_tokens, cols]` -> `[rows, tp * cols]`: the current rank's `sp_shard`
    rows with every rank's columns, in rank order."""
    tp = get_tensor_model_parallel_world_size()
    x = torch.nn.functional.pad(x, (0, 0, 0, rows * tp - x.shape[0]))
    send = x.view(tp, rows, -1).contiguous()
    recv = _all_to_all(send)
    return recv.transpose(0, 1).reshape(rows, -1)


def _all_to_all(x: torch.Tensor) -> torch.Tensor:
    comm = get_tp_group().device_communicator
    assert comm is not None
    return comm.all_to_all_single(x)
