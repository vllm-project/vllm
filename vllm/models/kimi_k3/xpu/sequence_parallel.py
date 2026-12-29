# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Residual sequence parallelism guards for Kimi-K3 on XPU."""

from vllm.config import VllmConfig
from vllm.models.common.ops.sequence_parallel import residual_sp_enabled


def kimi_residual_sp_enabled(vllm_config: VllmConfig) -> bool:
    """Residual SP on top of the common guards: attn-res stream, KDA layers
    with the full-rank gate, and no DSA layer."""
    config = vllm_config.model_config.hf_text_config
    linear_attn_config = config.linear_attn_config or {}
    return (
        residual_sp_enabled(vllm_config)
        and config.attn_res_block_size is not None
        and config.dsa_config is None
        and linear_attn_config.get("use_full_rank_gate", False)
    )
