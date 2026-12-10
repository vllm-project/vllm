# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch.nn as nn

from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import ModelConfig, ParallelConfig, VllmConfig, replace
from vllm.logger import init_logger
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.platforms.rocm import on_gfx9
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.gpu.spec_decode.dspark.config import dspark_draft_supports_eplb

logger = init_logger(__name__)


def _shares_target_kv(draft_model_config: ModelConfig) -> bool:
    """DeepSeek-V4 drafts read the target KV layout. Qwen drafts do not."""
    return draft_model_config.hf_config.model_type in ("deepseek_v4", "deepseek_v41")


def _resolve_draft_kv_cache_dtype(
    explicit_kv_cache_dtype: str | None,
    target_cache_dtype: str | None,
    shares_target_kv: bool,
) -> str | None:
    """Cache dtype for the DSpark draft model's own KV cache.

    An explicit speculative `kv_cache_dtype` always wins. A Qwen-style draft
    behind an UltraQuant target gets an unquantized (`auto`) cache. That is
    the measured UltraQuant DSpark config. Any other case keeps the target's
    cache dtype.
    """
    if explicit_kv_cache_dtype is not None:
        return explicit_kv_cache_dtype
    if target_cache_dtype == "ultraquant_4bit" and not shares_target_kv:
        return "auto"
    return None


def _resolve_dspark_attention_backend(
    draft_model_config: ModelConfig,
    draft_backend: AttentionBackendEnum | None,
    target_backend: AttentionBackendEnum | None,
    target_kv_cache_dtype: str | None = None,
) -> AttentionBackendEnum | None:
    if draft_backend is not None:
        return draft_backend
    # DeepSeek-V4(.1) draft layers share the target's KV-cache layout. Other
    # DSpark architectures may use a different attention kind.
    if _shares_target_kv(draft_model_config):
        if target_backend is not None:
            logger.info_once(
                "Using the target model's %s attention backend for the "
                "DeepSeek-V4 DSpark drafter.",
                target_backend.name,
            )
        return target_backend
    # UltraQuant pages are LBNHC, which shipping AITER FA does not allocate.
    # The DSpark draft reads its first KV page plus the last
    # ``dspark_draft_window`` tokens (2048 by default) through that layout.
    if target_kv_cache_dtype == "ultraquant_4bit":
        # AITER FA only runs on CDNA (gfx9). Elsewhere keep the platform default.
        if not on_gfx9():
            logger.info_once(
                "DSpark draft attention keeps the platform default: "
                "ROCM_AITER_FA_DSPARK needs a gfx9 (CDNA) GPU."
            )
            return None
        if not rocm_aiter_ops.is_mha_enabled():
            logger.info_once(
                "DSpark draft attention keeps the platform default: the target "
                "KV cache is ultraquant_4bit, but AITER MHA is not enabled, so "
                "ROCM_AITER_FA_DSPARK is not selected and the draft attends to "
                "the full context."
            )
            return None
        logger.info_once(
            "DSpark draft attention is ROCM_AITER_FA_DSPARK because the "
            "target KV cache is ultraquant_4bit."
        )
        return AttentionBackendEnum.ROCM_AITER_FA_DSPARK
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


def validate_dspark_draft_window(
    dspark_draft_window: int | None, target_kv_cache_dtype: str | None
) -> None:
    """Refuse a full-context draft behind an UltraQuant target.

    A full-context draft page is 3136 tokens of bf16 and does not fit the
    UltraQuant hybrid page, so it corrupts the target's KV cache.
    """
    if dspark_draft_window == 0 and target_kv_cache_dtype == "ultraquant_4bit":
        raise ValueError(
            "dspark_draft_window=0 is not supported with an ultraquant_4bit "
            "target. Leave dspark_draft_window unset (2048) or set a positive "
            "window."
        )


def load_dspark_model(target_model: nn.Module, vllm_config: VllmConfig) -> nn.Module:
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config
    validate_dspark_draft_window(
        getattr(speculative_config, "dspark_draft_window", None),
        vllm_config.cache_config.cache_dtype,
    )

    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.model_loader import get_model
    from vllm.model_executor.models.qwen3_dflash import dflash_has_any_non_causal
    from vllm.model_executor.models.utils import get_draft_quant_config
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
        get_target_lm_head,
        maybe_share_target_embed,
        share_target_lm_head,
    )

    draft_attention_backend = _resolve_dspark_attention_backend(
        draft_model_config,
        speculative_config.attention_backend,
        vllm_config.attention_config.backend,
        vllm_config.cache_config.cache_dtype,
    )
    # The draft does not share UltraQuant slots, so it takes its own cache
    # dtype. Behind an UltraQuant target the default is auto, the measured
    # UltraQuant DSpark config.
    draft_kv_cache_dtype = _resolve_draft_kv_cache_dtype(
        speculative_config.kv_cache_dtype,
        vllm_config.cache_config.cache_dtype,
        _shares_target_kv(draft_model_config),
    )
    if speculative_config.kv_cache_dtype is None and draft_kv_cache_dtype == "auto":
        logger.info_once(
            "DSpark draft KV cache is auto (unquantized) because the target "
            "KV cache is ultraquant_4bit."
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
                    cache_dtype=draft_kv_cache_dtype,
                )
                if draft_kv_cache_dtype is not None
                else vllm_config.cache_config
            ),
            load_config=get_draft_load_config(vllm_config),
        )
    )
    # VllmConfig post-init restores the target's quant config because the target
    # config is retained for DSpark's target-layer metadata, so we must override it.
    draft_vllm_config.quant_config = get_draft_quant_config(vllm_config)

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
