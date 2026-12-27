# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bailing V3 multi-head latent attention."""

import copy

import torch
import torch.nn as nn
from transformers.configuration_utils import PreTrainedConfig

from vllm.config import CacheConfig, get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mla import (
    MLAModules,
    MultiHeadLatentAttentionWrapper,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding.common import yarn_get_mscale

from ..csa import get_ling_csa_indexer_cls
from .quantization import _is_block_fp8_config, _is_fp8_module_excluded


def _build_rope_parameters(config: PreTrainedConfig) -> dict | None:
    rope_parameters = copy.deepcopy(getattr(config, "rope_parameters", None)) or {}
    # BailingMoeV3 stores the MLA rotary width explicitly in qk_rope_head_dim.
    # Some checkpoints also carry partial_rotary_factor=0.5, but applying it
    # here would shrink the rotary cache to half of the qk_rope_head_dim.
    rope_parameters.pop("partial_rotary_factor", None)

    return rope_parameters or None


def _get_mla_attention_scale(config: PreTrainedConfig, head_dim: int) -> float:
    scaling = head_dim**-0.5
    rope_parameters = _build_rope_parameters(config) or {}
    mscale_all_dim = rope_parameters.get("mscale_all_dim", 0)
    if mscale_all_dim:
        scaling *= (
            yarn_get_mscale(rope_parameters.get("factor", 1.0), mscale_all_dim) ** 2
        )
    return scaling


def _build_mla_rotary_embedding(
    config: PreTrainedConfig,
    head_size: int,
) -> nn.Module:
    rope_parameters = _build_rope_parameters(config)
    if rope_parameters is not None and "mrope_section" in rope_parameters:
        rope_type = rope_parameters.get("rope_type", "default")
        if rope_type not in ("default", "yarn"):
            raise ValueError(
                "Bailing M-RoPE only supports rope_type='default' or 'yarn', "
                f"got {rope_type!r}"
            )
        rope_parameters["rope_type"] = (
            "bailing_mrope_yarn" if rope_type == "yarn" else "bailing_mrope"
        )

    max_position = getattr(config, "max_position_embeddings", 8192)
    if (
        getattr(config, "index_compress_ratio", 1) > 1
        and rope_parameters
        and rope_parameters.get("rope_type") == "bailing_mrope"
    ):
        max_position = 4 * max_position + 1

    return get_rope(
        head_size=head_size,
        max_position=max_position,
        is_neox_style=False,
        rope_parameters=rope_parameters,
    )


class BailingMoeV3MLAAttention(nn.Module):
    mla_attention_cls: type[MLAAttention] = MLAAttention

    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        layer_id: int = 0,
        prefix: str = "attention",
        cache_config: CacheConfig | None = None,
        topk_indices_buffer: torch.Tensor | None = None,
        index_group_builder=None,
        is_dspark_draft: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.layer_id = layer_id

        self.qk_nope_head_dim = getattr(config, "qk_nope_head_dim", 128)
        self.qk_rope_head_dim = getattr(config, "qk_rope_head_dim", 64)
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = getattr(config, "v_head_dim", 128)
        self.q_lora_rank = getattr(config, "q_lora_rank", None)
        self.kv_lora_rank = getattr(config, "kv_lora_rank", 512)

        tp_size = get_tensor_model_parallel_world_size()
        assert self.num_heads % tp_size == 0
        self.num_local_heads = self.num_heads // tp_size
        self.scaling = _get_mla_attention_scale(config, self.qk_head_dim)

        self.q_proj: ColumnParallelLinear | None
        self.kv_a_proj_with_mqa: ReplicatedLinear | None
        if self.q_lora_rank is None:
            self.q_proj = ColumnParallelLinear(
                self.hidden_size,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_proj",
            )
            self.fused_qkv_a_proj = None
            self.q_a_layernorm = None
            self.q_b_proj = None
            self.kv_a_proj_with_mqa = ReplicatedLinear(
                self.hidden_size,
                self.kv_lora_rank + self.qk_rope_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.kv_a_proj_with_mqa",
            )
        else:
            self.fused_qkv_a_proj = MergedColumnParallelLinear(
                self.hidden_size,
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.fused_qkv_a_proj",
                disable_tp=True,
            )
            self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
            self.q_b_proj = ColumnParallelLinear(
                self.q_lora_rank,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_b_proj",
            )
            self.q_proj = None
            self.kv_a_proj_with_mqa = None

        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.gated_attention_proj_granularity_type = (
            "head_wise"
            if is_dspark_draft
            else getattr(config, "gated_attention_proj_granularity_type", None)
        )
        if self.gated_attention_proj_granularity_type == "head_wise":
            g_out = self.num_heads
        elif self.gated_attention_proj_granularity_type == "element_wise":
            g_out = self.num_heads * self.v_head_dim
        else:
            g_out = 0
        block_size = (
            quant_config.weight_block_size
            if _is_block_fp8_config(quant_config)
            else None
        )
        self.replicate_g_proj = (
            self.gated_attention_proj_granularity_type == "head_wise"
            and tp_size > 1
            and block_size is not None
            and g_out <= block_size[0]
            and not _is_fp8_module_excluded(quant_config, f"{prefix}.g_proj")
            and self.num_local_heads % block_size[0] != 0
        )
        # A gate spanning at most one FP8 row block cannot split its scales
        # across TP ranks. Replicate it and select each rank's heads instead.
        self.g_proj_start = (
            get_tensor_model_parallel_rank() * self.num_local_heads
            if self.replicate_g_proj
            else 0
        )
        self.g_proj = (
            ColumnParallelLinear(
                self.hidden_size,
                g_out,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.g_proj",
                disable_tp=self.replicate_g_proj,
            )
            if g_out > 0
            else None
        )
        self.dense = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.dense",
        )

        self.rotary_emb = _build_mla_rotary_embedding(
            config,
            head_size=self.qk_rope_head_dim,
        )
        self.indexer = None
        if not is_dspark_draft and getattr(config, "index_topk", None) is not None:
            if getattr(config, "index_compress_ratio", 1) <= 1:
                raise NotImplementedError(
                    "Bailing sparse bring-up currently requires CSA"
                )
            if topk_indices_buffer is None or self.q_lora_rank is None:
                raise ValueError(
                    "Ling CSA requires shared top-k storage and q_lora_rank"
                )
            indexer_cls = get_ling_csa_indexer_cls()
            self.indexer = indexer_cls(
                get_current_vllm_config(),
                config,
                topk_indices_buffer,
                f"{prefix}.indexer",
                quant_config,
            )
        mla_modules = MLAModules(
            mla_attention_cls=self.mla_attention_cls,
            kv_a_layernorm=self.kv_a_layernorm,
            kv_b_proj=self.kv_b_proj,
            rotary_emb=self.rotary_emb,
            o_proj=nn.Identity(),
            fused_qkv_a_proj=self.fused_qkv_a_proj,
            kv_a_proj_with_mqa=self.kv_a_proj_with_mqa,
            q_a_layernorm=self.q_a_layernorm,
            q_b_proj=self.q_b_proj,
            q_proj=self.q_proj,
            indexer=self.indexer,
            is_sparse=self.indexer is not None,
            topk_indices_buffer=topk_indices_buffer,
            index_group_builder=index_group_builder,
        )
        self.mla_attn = MultiHeadLatentAttentionWrapper(
            self.hidden_size,
            self.num_local_heads,
            self.scaling,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.q_lora_rank,
            self.kv_lora_rank,
            mla_modules,
            cache_config,
            quant_config,
            prefix,
            non_causal_multi_token_decode=is_dspark_draft,
        )
        self.layer_name = self.mla_attn.mla_attn.layer_name

    def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor):
        attn_out = self.mla_attn(positions, hidden_states, skip_o_proj=True)
        if self.g_proj is not None:
            gate = self.g_proj(hidden_states)[0]
            if self.replicate_g_proj:
                gate = gate[
                    ..., self.g_proj_start : self.g_proj_start + self.num_local_heads
                ]
            gate = torch.sigmoid(gate.float()).to(hidden_states.dtype)
            if self.gated_attention_proj_granularity_type == "head_wise":
                attn_out = attn_out.view(-1, self.num_local_heads, self.v_head_dim)
                attn_out = attn_out * gate.unsqueeze(-1)
                attn_out = attn_out.reshape(hidden_states.shape[0], -1)
            else:
                attn_out = attn_out * gate

        return self.dense(attn_out)[0]
