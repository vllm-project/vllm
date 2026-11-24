# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense-page Triton draft attention for UltraQuant + DFlash/DSpark (experiment).

``TRITON_ATTN_UQ_COMPAT`` caps the draft page at 256 tokens. Against the UQ
hybrid manager block (3136 tokens, 1088 B/token/layer) a 256-token bf16 draft
page is 1 MiB, which does not divide the 3.4 MB UQ page, so the unifier pads
it: draft page util is ~31% and a full-attention draft (DSpark) burns ~75% of
the shared block pool, and the scheduler LCM is 12544.

This backend picks the largest draft block that divides the manager block and
whose page still fits in the UQ page: 784 for a bf16 draft, 1568 for an fp8
draft (~94% util, scheduler LCM = manager block). Triton accepts any multiple
of 16 as a kernel block, and keeps acceptance where the AITER dense variant
(``ROCM_AITER_FA_UQ_DENSE``) does not.

Selected only via speculative config ``attention_backend:
TRITON_ATTN_UQ_DENSE``.
"""

from __future__ import annotations

from dataclasses import replace

from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.attention.backends.triton_attn_uq_compat import (
    _MAX_DRAFT_BLOCK,
    TritonAttentionUQCompatBackend,
)
from vllm.v1.kv_cache_interface import AttentionSpec

logger = init_logger(__name__)

_KERNEL_ALIGN = 16


def dense_draft_block(
    manager_block: int, draft_bytes_per_token: int, target_page_bytes: int
) -> int | None:
    """Largest 16-aligned divisor of ``manager_block`` whose draft page fits
    in ``target_page_bytes``."""
    best = None
    for b in range(_KERNEL_ALIGN, manager_block + 1, _KERNEL_ALIGN):
        if manager_block % b == 0 and b * draft_bytes_per_token <= target_page_bytes:
            best = b
    return best


class TritonAttentionUQDenseBackend(TritonAttentionUQCompatBackend):
    """Triton draft attention with dense (manager-block divisor) pages."""

    @staticmethod
    def get_name() -> str:
        return "TRITON_ATTN_UQ_DENSE"

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        spec = TritonAttentionBackend.customize_spec(spec)
        if spec.block_size <= _MAX_DRAFT_BLOCK:
            return spec
        config = get_current_vllm_config_or_none()
        target_page = (
            config.cache_config.mamba_page_size_padded if config is not None else None
        )
        block = None
        if target_page:
            per_token = spec.page_size_bytes // spec.block_size
            block = dense_draft_block(spec.block_size, per_token, target_page)
        if block is None:
            logger.warning_once(
                "TRITON_ATTN_UQ_DENSE: no UQ target page in the current config; "
                "falling back to the %d-token draft cap.",
                _MAX_DRAFT_BLOCK,
            )
            block = _MAX_DRAFT_BLOCK
        else:
            logger.info_once(
                "TRITON_ATTN_UQ_DENSE: draft block %d (manager block %d, "
                "target page %d B, draft page %d B)",
                block,
                spec.block_size,
                target_page,
                block * (spec.page_size_bytes // spec.block_size),
            )
        return replace(spec, block_size=block)
