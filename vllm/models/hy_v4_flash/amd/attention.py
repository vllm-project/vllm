# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer MLA projections with Flash's SWA/IndexPool selection (ROCm)."""

from copy import deepcopy

import torch
from torch import nn

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_sigmoid_gate_mul
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.models.hy_v4.amd.attention import HYV4MLAAttention
from vllm.models.hy_v4.common.mrope import fused_mrope_norm, rope_into
from vllm.models.hy_v4_flash.configs import SLIDING_ATTENTION

from .compressed_indexer import FlashCompressedIndexer
from .mla_heads import absorb_q_cat, v_up_gate
from .swa import FlashSparseBackend, FlashSWABackend, FlashWindowIndexer

# Decode batches up to this many tokens take the fused head projections.
_FUSED_HEADS_MAX_TOKENS = 64


class HYV4FlashMLAAttention(MLAAttention):
    # Window rows index only live slots, which fp8_ds_mla reads paged.
    supports_fp8_ds_mla_sliding_window = True
    # Set by HYV4FlashAttention around the attention call: the elementwise
    # output gate, which `_v_up_proj` applies when it can fuse it.
    output_gate: torch.Tensor | None = None
    # Leading output rows `_v_up_proj` has gated; the caller gates the rest.
    output_gate_rows: int = 0

    def _fused_heads(self, num_tokens: int) -> bool:
        return (
            0 < num_tokens <= _FUSED_HEADS_MAX_TOKENS
            and self.W_UK_T.dtype == torch.bfloat16
            and self.W_UV.dtype == torch.bfloat16
            and self.kv_cache_dtype in ("auto", "bfloat16", "fp8_ds_mla")
            and not self.is_aiter_triton_fp8_bmm_enabled
            and not self.is_aiter_triton_fp4_bmm_enabled
            and self.q_pad_num_heads is None
            and not self.dcp_q_replicate
            and not hasattr(self.kv_b_proj, "apply_mla_absorbed_kv_b_lora")
        )

    def _prepare_mqa_query(self, mqa_q, qrep_decode, fused_q_heads=None):
        # W_UK absorption and the [q_nope @ W_UK | q_pe] concat the sparse
        # backend needs, in one launch instead of a bmm plus a concat.
        if (
            fused_q_heads is None
            and not qrep_decode
            and self._fused_heads(mqa_q.shape[0])
        ):
            q_nope, q_pe = mqa_q.split(
                [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
            )
            return absorb_q_cat(q_nope, self.W_UK_T, q_pe)
        return super()._prepare_mqa_query(mqa_q, qrep_decode, fused_q_heads)

    def _v_up_proj(self, x: torch.Tensor, out: torch.Tensor):
        num_tokens = x.shape[0]
        gate = self.output_gate
        if self._fused_heads(num_tokens) and (
            gate is None or gate.shape[0] >= num_tokens
        ):
            # W_UV up-projection (and the output gate) in one launch.
            v_up_gate(
                x.view(num_tokens, self.num_heads, self.kv_lora_rank),
                self.W_UV,
                out,
                None if gate is None else gate[:num_tokens],
            )
            self.output_gate_rows = num_tokens if gate is not None else 0
            return
        super()._v_up_proj(x, out)

    # Set when the Q/KV prep already wrote this step's latent cache rows.
    _kv_cache_written: bool = False

    def take_kv_cache_write(
        self, num_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        """The BF16 cache and slot mapping for the Q/KV prep to write this
        step's latent rows into, after which `update_kv_cache` skips them;
        (None, None) when the layer must write them itself."""
        self._kv_cache_written = False
        if (
            self.kv_cache_dtype not in ("auto", "bfloat16")
            or not self.writes_kv_cache
            or self.hisparse_cache is not None
            or self.use_pcp
        ):
            return None, None
        slot_mapping = get_forward_context().slot_mapping
        if not isinstance(slot_mapping, dict):
            return None, None
        slots = slot_mapping.get(self.layer_name)
        if slots is None or slots.shape[0] < num_tokens or self.kv_cache.ndim != 3:
            return None, None
        self._kv_cache_written = True
        return self.kv_cache, slots[:num_tokens]

    def update_kv_cache(self, *args, **kwargs) -> None:
        if self._kv_cache_written:
            self._kv_cache_written = False
            return
        super().update_kv_cache(*args, **kwargs)


class HYV4FlashAttention(HYV4MLAAttention):
    q_a_layernorm: RMSNorm
    q_b_proj: ColumnParallelLinear
    kv_a_proj_with_mqa: ReplicatedLinear
    linear_gate: ColumnParallelLinear

    def __init__(self, vllm_config, config, layer_idx, topk_indices_buffer, prefix):
        nn.Module.__init__(self)
        self.is_window_layer = config.layer_types[layer_idx] == SLIDING_ATTENTION
        self.config = deepcopy(config)
        self.config.rope_parameters = config.rope_for_layer(layer_idx)
        self.hidden_size = config.hidden_size
        self.layer_idx = self.layer_id = layer_idx
        self.prefix = prefix
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.max_position_embeddings = vllm_config.model_config.max_model_len
        self.num_heads = (
            config.swa_num_attention_heads
            if self.is_window_layer
            else config.num_attention_heads
        )
        self.num_local_heads = self.num_heads // get_tensor_model_parallel_world_size()
        self.qk_nope_head_dim = (
            config.swa_qk_nope_head_dim
            if self.is_window_layer
            else config.qk_nope_head_dim
        )
        self.qk_rope_head_dim = (
            config.swa_qk_rope_head_dim
            if self.is_window_layer
            else config.qk_rope_head_dim
        )
        self.v_head_dim = (
            config.swa_v_head_dim if self.is_window_layer else config.v_head_dim
        )
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.scaling = self.qk_head_dim**-0.5
        self.is_sparse = self.create_indexer = True
        self.skip_topk = self.external_topk = False
        self.topk_snapshot = None
        self.gated_mla = config.gated_mla
        self.learnable_sink = config.learnable_sink
        from vllm.platforms.rocm import on_gfx942, on_gfx950

        if not (on_gfx942() or on_gfx950()):
            raise NotImplementedError(
                "Flash sparse MLA on ROCm requires gfx942 or gfx950"
            )
        # Per-tensor fp8 KV is not validated for Flash on ROCm.
        cache_dtype = vllm_config.cache_config.cache_dtype
        if cache_dtype not in ("auto", "bfloat16", "fp8_ds_mla"):
            raise ValueError("HYV4 Flash on ROCm requires BF16 or fp8_ds_mla KV cache")
        if self.kv_lora_rank != 512 or self.qk_rope_head_dim != 64:
            raise ValueError("Flash sparse MLA requires latent512 + rotary64 KV")
        if (
            not config.learnable_sink
            or not config.gated_mla
            or config.gating_type != "elementwise"
        ):
            raise ValueError("Flash requires learnable sinks and elementwise gated MLA")
        if any(
            getattr(config, name, None) is not None
            for name in ("gate_lora_rank", "o_lora_rank")
        ):
            raise ValueError("Flash requires direct gate/output projections")
        if (
            getattr(config, "gate_groups", 1) != 1
            or getattr(config, "o_groups", 1) != 1
            or getattr(config, "full_nope", False)
            or not getattr(config, "qk_norm", True)
        ):
            raise ValueError("Flash requires normalized ungrouped RoPE MLA")
        quant = vllm_config.quant_config
        self.fused_qkv_a_proj = None
        self.q_a_proj = ReplicatedLinear(
            config.hidden_size,
            self.q_lora_rank,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_a_proj",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_a_proj_with_mqa",
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, config.rms_norm_eps)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.linear_gate = ColumnParallelLinear(
            config.hidden_size,
            self.num_heads * self.v_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.linear_gate",
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            self.qk_rope_head_dim,
            max_position=self.max_position_embeddings,
            rope_parameters=self.config.rope_parameters,
            is_neox_style=False,
        )
        self.indexer_rope_emb = self.rotary_emb
        self.indexer = (
            FlashWindowIndexer(
                config.sliding_window, topk_indices_buffer, f"{prefix}.attn"
            )
            if self.is_window_layer
            else FlashCompressedIndexer(
                vllm_config, self.config, topk_indices_buffer, f"{prefix}.indexer"
            )
        )
        self.learnable_sink_param = make_attention_sink(
            self.num_local_heads, torch.float32
        )
        self._force_sparse_mqa()
        self.mla_attn = HYV4FlashMLAAttention(
            num_heads=self.num_local_heads,
            scale=self.scaling,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            cache_config=vllm_config.cache_config,
            quant_config=quant,
            prefix=f"{prefix}.attn",
            kv_b_proj=self.kv_b_proj,
            use_sparse=True,
            indexer=self.indexer,
            topk_indices_buffer=self.indexer.topk_indices_buffer,
            attn_backend=FlashSWABackend
            if self.is_window_layer
            else FlashSparseBackend,
            sliding_window=config.sliding_window if self.is_window_layer else None,
            sinks=self.learnable_sink_param,
        )
        self.post_proj_norm = (
            RMSNorm(config.hidden_size, config.rms_norm_eps)
            if config.sandwich_norm
            and (self.is_window_layer or not config.dsa_skip_attn_post_norm)
            else None
        )

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        q_c = self.q_a_proj(hidden_states)[0]
        kv = self.kv_a_proj_with_mqa(hidden_states)[0]
        q_shape = (-1, self.num_local_heads, self.qk_head_dim)
        if positions.ndim == 2:
            kv_cache, slots = self.mla_attn.take_kv_cache_write(q_c.shape[0])
            q_c, kv_c, k_pe, rope_pos, cos_sin = fused_mrope_norm(
                self.rotary_emb,
                positions,
                q_c,
                kv,
                self.q_a_layernorm,
                self.kv_a_layernorm,
                kv_cache=kv_cache,
                slot_mapping=slots,
                k_scale=self.mla_attn._k_scale,
            )
            q = self.q_b_proj(q_c)[0].reshape(q_shape)
            q_pe = q[..., self.qk_nope_head_dim :]
            rope_into(rope_pos, q_pe, cos_sin, q_pe)
        else:
            q_c = self.q_a_layernorm(q_c)
            q = self.q_b_proj(q_c)[0].reshape(q_shape)
            kv_c, k_pe = kv.split((self.kv_lora_rank, self.qk_rope_head_dim), -1)
            kv_c = self.kv_a_layernorm(kv_c)
            q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
                positions,
                q[..., self.qk_nope_head_dim :],
                k_pe.unsqueeze(1),
            )
        if llama_4_scaling is not None:
            q *= llama_4_scaling
        out = torch.empty(
            (hidden_states.shape[0], self.num_local_heads * self.v_head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        gate = self.linear_gate(hidden_states)[0]
        self.mla_attn.output_gate = gate
        self.mla_attn.output_gate_rows = 0
        try:
            self._indexer_and_attn(hidden_states, q_c, positions, q, kv_c, k_pe, out)
        finally:
            self.mla_attn.output_gate = None
        # The fused W_UV projection gates the leading (MQA) rows it wrote.
        gated = self.mla_attn.output_gate_rows
        if gated == 0:
            out, _ = fused_sigmoid_gate_mul(out, gate)
        elif gated < out.shape[0]:
            out[gated:] = fused_sigmoid_gate_mul(out[gated:], gate[gated:])[0]
        out = self.o_proj(out)[0]
        return self.post_proj_norm(out) if self.post_proj_norm is not None else out
