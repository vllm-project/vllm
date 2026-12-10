# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense MLA draft support for Kimi K3.1 (DSA target).

Dense EAGLE3 and DSpark drafts keep their own fp8 MLA cache and decode with
FLASHINFER_MLA, or ROCM_AITER_MLA on ROCm (`configure_dense_draft`). Under DCP
with a KV interleave other than 1 (set, or raised to the KV block by a NIXL P/D
instance) the CUDA draft decodes with KIMI_K3_KV_BALANCED_MLA instead: FlashInfer's
MLA DCP decode masks the causal draft block with interleave-1 global positions
(`flashinfer_mla.py` refuses that combination), while the KV-balanced kernel takes
the interleave per call.
"""

from typing import Any

from vllm.config import SpeculativeConfig
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum


def configure_dense_draft(
    spec_config: SpeculativeConfig, text_config: Any, vllm_config: Any = None
) -> None:
    """Default an EAGLE3/DSpark draft's attention backend and KV dtype on a
    KDA-hybrid DSA target: dense MLA + fp8 for MLA drafts, FLASH_ATTN +
    model dtype for GQA drafts. MTP is unchanged. `vllm_config`: picks the
    KV-balanced MLA draft decode under DCP at an interleave other than 1."""
    if (
        spec_config.method not in ("eagle3", "dspark")
        or getattr(text_config, "linear_attn_config", None) is None
    ):
        return
    draft_text_config = spec_config.draft_model_config.hf_text_config
    is_mla_draft = getattr(draft_text_config, "kv_lora_rank", None) is not None
    if is_mla_draft:
        # MLA draft: no dense MLA kernel reads the target's fp8_ds_mla, so the
        # draft gets its own plain fp8 cache on the platform's dense MLA backend.
        if current_platform.is_rocm():
            backend = AttentionBackendEnum.ROCM_AITER_MLA
        elif draft_needs_interleaved_dcp(vllm_config):
            backend = AttentionBackendEnum.KIMI_K3_KV_BALANCED_MLA
        else:
            backend = AttentionBackendEnum.FLASHINFER_MLA
        kv_cache_dtype = "fp8"
    else:
        # GQA draft: its own cache, not the target's sparse backend or fp8_ds_mla.
        backend, kv_cache_dtype = AttentionBackendEnum.FLASH_ATTN, "auto"
    spec_config.attention_backend = spec_config.attention_backend or backend
    spec_config.kv_cache_dtype = spec_config.kv_cache_dtype or kv_cache_dtype


def draft_needs_interleaved_dcp(vllm_config: Any) -> bool:
    """Whether the draft decodes under DCP at a KV interleave other than 1, now or
    once the engine resolves it (`dcp_interleave.interleave_stays_one`: the
    backend is chosen before a NIXL P/D instance's interleave is final)."""
    # (a config without a parallel config: no DCP)
    parallel = getattr(vllm_config, "parallel_config", None)
    if parallel is None or getattr(parallel, "decode_context_parallel_size", 1) <= 1:
        return False
    from vllm.models.kimi_k3.nvidia.dcp_interleave import interleave_stays_one

    return not interleave_stays_one(vllm_config)
