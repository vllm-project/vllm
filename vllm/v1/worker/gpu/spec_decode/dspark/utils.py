# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch.nn as nn

from vllm.config import ModelConfig, ParallelConfig, VllmConfig, replace
from vllm.logger import init_logger
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.gpu.spec_decode.dspark.config import dspark_draft_supports_eplb

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

logger = init_logger(__name__)


def _resolve_dspark_attention_backend(
    draft_model_config: ModelConfig,
    draft_backend: AttentionBackendEnum | None,
    target_backend: AttentionBackendEnum | None,
) -> AttentionBackendEnum | None:
    if draft_backend is not None:
        return draft_backend
    # DeepSeek-V4(.1) draft layers share the target's KV-cache layout. Other
    # DSpark architectures may use a different attention kind.
    if draft_model_config.hf_config.model_type in ("deepseek_v4", "deepseek_v41"):
        if target_backend is not None:
            logger.info_once(
                "Using the target model's %s attention backend for the "
                "DeepSeek-V4 DSpark drafter.",
                target_backend.name,
            )
        return target_backend
    return None


def _get_dspark_parallel_config(
    parallel_config: ParallelConfig,
    tensor_parallel_size: int,
    draft_model_config: ModelConfig,
    draft_enable_eplb: bool = True,
) -> ParallelConfig:
    supports_eplb = dspark_draft_supports_eplb(draft_model_config)
    enable_draft_eplb = (
        parallel_config.enable_eplb and draft_enable_eplb and supports_eplb
    )
    if parallel_config.enable_eplb and draft_enable_eplb and not supports_eplb:
        logger.warning_once(
            "EPLB is disabled for the DSpark draft model (%s). EPLB remains "
            "enabled for the target model.",
            draft_model_config.hf_config.model_type,
        )
    elif parallel_config.enable_eplb and not draft_enable_eplb:
        logger.info_once(
            "EPLB is disabled for the DSpark draft model by "
            "speculative_config.draft_enable_eplb."
        )

    if enable_draft_eplb:
        eplb_config = parallel_config.eplb_config
        # The target's EPLB initial placement never applies to the draft.
        if eplb_config.initial_placement is not None:
            eplb_config = replace(eplb_config, initial_placement=None)
        return replace(
            parallel_config,
            pipeline_parallel_size=1,
            tensor_parallel_size=tensor_parallel_size,
            eplb_config=eplb_config,
            enable_elastic_ep=False,
        )

    return replace(
        parallel_config,
        pipeline_parallel_size=1,
        tensor_parallel_size=tensor_parallel_size,
        enable_eplb=False,
        eplb_config=replace(
            parallel_config.eplb_config,
            num_redundant_experts=0,
            initial_placement=None,
        ),
        enable_elastic_ep=False,
    )


def _resolve_dspark_quant_config(
    vllm_config: VllmConfig,
) -> "QuantizationConfig | None":
    from vllm.model_executor.models.utils import get_draft_quant_config

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config
    target_model_config = vllm_config.model_config

    target_model_path = getattr(target_model_config, "model", None)
    draft_model_path = getattr(draft_model_config, "model", None)
    draft_architectures = getattr(draft_model_config, "architectures", None) or ()
    # Same-checkpoint DSpark drafts (except Mistral Large 4, whose draft weights
    # ship in BF16) share the target's quantization even when resolved after
    # SpeculativeConfig initialization (e.g. via Platform.check_and_update_config).
    inherits_target_quant = (
        getattr(speculative_config, "quantization", None) is None
        and target_model_path is not None
        and draft_model_path == target_model_path
        and "MistralLarge4DSparkModel" not in draft_architectures
    )
    target_quantization = getattr(target_model_config, "quantization", None)
    if (
        inherits_target_quant
        and getattr(draft_model_config, "quantization", None) is None
        and target_quantization is not None
    ):
        draft_model_config.quantization = target_quantization

    draft_quant_config = get_draft_quant_config(vllm_config)
    if draft_quant_config is None and inherits_target_quant:
        return getattr(vllm_config, "quant_config", None)
    return draft_quant_config


def load_dspark_model(target_model: nn.Module, vllm_config: VllmConfig) -> nn.Module:
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config

    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.model_loader import get_model
    from vllm.model_executor.models.qwen3_dflash import dflash_has_any_non_causal
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
        get_target_lm_head,
        maybe_share_target_embed,
        share_target_lm_head,
    )

    draft_attention_backend = _resolve_dspark_attention_backend(
        draft_model_config,
        speculative_config.attention_backend,
        vllm_config.attention_config.backend,
    )

    draft_vllm_config = speculative_config.apply_draft_overrides(
        replace(
            vllm_config,
            parallel_config=_get_dspark_parallel_config(
                vllm_config.parallel_config,
                speculative_config.draft_parallel_config.tensor_parallel_size,
                draft_model_config,
                speculative_config.draft_enable_eplb,
            ),
            attention_config=replace(
                vllm_config.attention_config,
                use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),
                backend=draft_attention_backend,
            ),
            cache_config=(
                replace(
                    vllm_config.cache_config,
                    cache_dtype=speculative_config.kv_cache_dtype,
                )
                if speculative_config.kv_cache_dtype is not None
                else vllm_config.cache_config
            ),
            load_config=get_draft_load_config(vllm_config),
        )
    )
    # VllmConfig post-init restores the target's quant config because the target
    # config is retained for DSpark's target-layer metadata, so we must override it.
    draft_vllm_config.quant_config = _resolve_dspark_quant_config(vllm_config)

    with set_model_tag("dspark_head"):
        draft_model = get_model(
            vllm_config=draft_vllm_config, model_config=draft_model_config
        )

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    target_inner = target_language_model.model
    draft_inner = draft_model.model
    target_vocab_size = vllm_config.model_config.get_vocab_size()

    if draft_model_config.get_vocab_size() <= target_vocab_size:
        maybe_share_target_embed(draft_model, draft_inner, target_inner)

    draft_output_vocab_size = (
        getattr(draft_model_config.hf_config, "draft_vocab_size", None)
        or draft_model_config.get_vocab_size()
    )
    share_target_lm_head(
        draft_model,
        get_target_lm_head(target_model, target_language_model),
        speculative_config.draft_lm_head_quantization,
        can_share=draft_output_vocab_size == target_vocab_size,
    )

    return draft_model
