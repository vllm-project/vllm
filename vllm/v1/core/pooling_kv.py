# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared paged KV storage for single-step Qwen3 embeddings."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from vllm.exceptions import VLLMValidationError
from vllm.pooling_params import PoolingParams
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from torch.nn import Module

    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup


def enabled(c: VllmConfig) -> bool:
    """Use shared storage only when explicitly requested."""
    extra = c.additional_config
    if not isinstance(extra, dict):
        return False
    flag = extra.get("single_pass_pooling", False)
    if not isinstance(flag, bool):
        raise ValueError("single_pass_pooling expects a boolean")
    return flag


def page_count(max_tokens: int, seqs: int, block: int, max_len: int) -> int:
    """Maximum pages if each row has at least one token. Include the null page."""
    if min(max_tokens, seqs, block, max_len) < 1:
        raise ValueError("positive limits required")
    n = min(max_tokens, seqs)
    # Each extra page needs another full block of tokens in the same row.
    return 1 + min(n + (max_tokens - n) // block, n * cdiv(max_len, block))


def require_single_pass(c: VllmConfig) -> int:
    """Validate the resolved configuration and return the step token budget."""
    m, k, s, p = c.model_config, c.cache_config, c.scheduler_config, c.parallel_config
    budget = k.kv_cache_memory_bytes
    if type(budget) is not int or budget <= 0:
        raise ValueError("single_pass_pooling requires kv_cache_memory_bytes > 0")
    if k.enable_extensible_kv_cache is not False:
        raise ValueError("single_pass_pooling requires a static KV cache")
    if (
        m.original_max_model_len is not None and m.original_max_model_len <= 0
    ) or m.max_model_len <= 0:
        raise ValueError("single_pass_pooling requires a fixed positive max_model_len")
    tokens = s.max_unchunked_prompt_len()
    if tokens is None or tokens < m.max_model_len:
        raise ValueError("max_model_len must fit in one scheduling step")
    if m.pooler_config is not None:
        if m.pooler_config.enable_chunked_processing:
            raise ValueError(
                "single_pass_pooling requires enable_chunked_processing=False"
            )
        limit = m.pooler_config.max_embed_len
        if limit is not None and limit > m.max_model_len:
            raise ValueError("max_embed_len exceeds the single-pass max_model_len")
    if (
        m.runner_type != "pooling"
        or m.hf_config.model_type != "qwen3"
        or m.attn_type != "decoder"
        or m.pooler_config is None
        or m.pooler_config.seq_pooling_type != "LAST"
        or m.pooler_config.task not in (None, "embed")
        or str(m.dtype) != "torch.bfloat16"
        or m.quantization is not None
        or m.is_encoder_decoder
        or m.is_multimodal_model
        or m.enable_prompt_embeds
        or s.async_scheduling
        or s.scheduler_cls is not None
        or s.watermark != 0.0
        or k.enable_prefix_caching
        or k.kv_sharing_fast_prefill
        or k.cache_dtype != "auto"
        or k.kv_cache_host_pinned
        or k.kv_offloading_size is not None
        or k.num_gpu_blocks_override is not None
        or c.kv_transfer_config is not None
        or c.speculative_config is not None
        or c.lora_config is not None
        or c.attention_config.hisparse_config is not None
        or p.pipeline_parallel_size != 1
        or p.data_parallel_size != 1
        or p.prefill_context_parallel_size != 1
        or p.max_dcp_size != 1
        or p.tensor_parallel_size != 1
        or p.use_ubatching
    ):
        raise ValueError("unsupported single-pass configuration")
    return tokens


def bounded_memory(
    c: VllmConfig, group: KVCacheGroup, page_bytes: int, available: int
) -> int:
    """Check the final pool, not the builder's one-block pricing probe."""
    budget = c.cache_config.kv_cache_memory_bytes
    assert budget is not None  # Checked by require_single_pass.
    available = min(available, budget)
    blocks = 1 + cdiv(c.model_config.max_model_len, group.block_size)
    if available < blocks * page_bytes:
        raise ValueError(
            f"single_pass_pooling needs {blocks * page_bytes} bytes including "
            f"the null block, got {available}"
        )
    return available


def cap_blocks(c: VllmConfig, group: KVCacheGroup, num_blocks: int, tokens: int) -> int:
    """Cap one stage after capacity checks, before scheduler and worker placement."""
    s = c.scheduler_config
    rows = s.max_num_active_seqs or s.max_num_seqs
    return min(
        num_blocks,
        page_count(tokens, rows, group.block_size, c.model_config.max_model_len),
    )


def check_layers(model: Module, c: VllmConfig) -> None:
    """Inspect all attention modules before the planner drops read-only layers."""
    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.model_executor.models.qwen3 import (
        Qwen3Attention,
        Qwen3DecoderLayer,
        Qwen3ForCausalLM,
        Qwen3Model,
    )
    from vllm.platforms import current_platform
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.flash_attn import (
        FlashAttentionBackend,
        FlashAttentionImpl,
    )

    require_single_pass(c)
    modules = get_layers_from_vllm_config(c, AttentionLayerBase)
    if (
        not current_platform.is_cuda()
        or not isinstance(model, Qwen3ForCausalLM)
        or type(model.model) is not Qwen3Model
        or not modules
        or len(modules) != c.model_config.hf_config.num_hidden_layers
        or len(model.model.layers) != len(modules)
        or any(
            type(block) is not Qwen3DecoderLayer
            or type(block.self_attn) is not Qwen3Attention
            for block in model.model.layers
        )
        or {id(block.self_attn.attn) for block in model.model.layers}
        != {id(layer) for layer in modules.values()}
    ):
        raise ValueError(
            f"expected the native single-pass Qwen3 implementation, got {type(model)}"
        )
    if any(
        type(layer) is not Attention
        or layer.kv_sharing_target_layer_name
        or layer.kv_cache_update_bypass
        or layer.sliding_window is not None
        or layer.is_draft_layer
        or layer.kv_cache_torch_dtype != c.model_config.dtype
        or layer.attn_type != AttentionType.DECODER
        or layer.get_attn_backend() is not FlashAttentionBackend
        or type(layer.impl) is not FlashAttentionImpl
        or layer.impl.vllm_flash_attn_version != 2
        for layer in modules.values()
    ):
        raise ValueError("all layers must read only their own causal pages")


def place(c: VllmConfig, config: KVCacheConfig) -> KVCacheConfig:
    """Describe a shared device region for one logical full-attention group."""
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec

    if len(config.kv_cache_groups) != 1 or len(config.kv_cache_tensors) != 1:
        raise ValueError("one full-attention group required")
    (group,) = config.kv_cache_groups
    (t,) = config.kv_cache_tensors
    specs = list(group.kv_cache_specs.values())
    if (
        not specs
        or group.block_size != 64
        or group.host_resident
        or group.manager_config.manager_cls != FullAttentionManager
        or len(specs) != c.model_config.hf_config.num_hidden_layers
        or type(specs[0]) is not AttentionSpec
        or any(spec != specs[0] for spec in specs)
        # A sharding-capable layer is still local when max_dcp_size == 1.
        or group.dcp_sharded != specs[0].dcp_sharded
        or c.cache_config.get_resolved_kv_cache_layout().name != "LBNHC"
        or t.host_resident
        or t.offset != 0
        or t.layers != group.layer_names
        or t.layer_stride != t.block_stride * config.num_blocks
        or t.size != t.layer_stride * len(t.layers)
    ):
        raise ValueError("expected a uniform layer-outermost attention group")
    # Keep logical page allocation, slot mapping, causal mask, and attention
    # execution unchanged. Each layer overwrites every slot that it will read.
    views = [replace(t, layers=[name], size=t.layer_stride) for name in t.layers]
    return replace(config, kv_cache_tensors=views)


def validate_request(c: VllmConfig, request: EngineCoreRequest) -> None:
    if (
        request.resumable
        or request.session_id is not None
        or request.sampling_params is not None
        or not isinstance(request.pooling_params, PoolingParams)
        or request.pooling_params.task != "embed"
        or request.mm_features
        or request.lora_request is not None
        or request.prompt_embeds is not None
        or request.prompt_token_ids is None
        or len(request.prompt_token_ids) == 0
        or len(request.prompt_token_ids) > c.model_config.max_model_len
    ):
        raise VLLMValidationError(
            "single_pass_pooling accepts only independent embedding inputs"
        )


def guard_step(out: SchedulerOutput) -> None:
    """Stop before any layer runs if cross-step state could be needed."""
    scheduled = out.num_scheduled_tokens
    if (
        len(out.scheduled_new_reqs) != len(scheduled)
        or {r.req_id for r in out.scheduled_new_reqs} != scheduled.keys()
        or out.scheduled_cached_reqs.req_ids
        or any(
            r.num_computed_tokens
            or r.replay_start
            or r.pooling_params is None
            or r.pooling_params.task != "embed"
            or r.mm_features
            or r.prompt_embeds is not None
            or r.prompt_token_ids is None
            or len(r.prompt_token_ids) == 0
            or len(r.prompt_token_ids) != scheduled.get(r.req_id)
            or len(r.prefill_token_ids) != len(r.prompt_token_ids)
            for r in out.scheduled_new_reqs
        )
    ):
        raise ValueError("partial input or state continuation")
