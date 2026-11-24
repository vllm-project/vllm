# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton draft attention for UltraQuant + DFlash/DSpark (experiment).

The FP8 DFlash/DSpark lanes that keep acceptance use a ``TRITON_ATTN`` draft.
Against an UltraQuant target, plain ``TRITON_ATTN`` inherits the ~3k-token
hybrid manager block, so its bf16 draft page exceeds the UQ page, the unifier
pads the UQ page, and FlyDSL's dense 64-token split of the manager block fails
at startup. This backend caps the draft page like
``ROCM_AITER_FA_UQ_COMPAT`` does, so the draft page stays below the UQ page
and the unifier pads the draft group instead.

Selected only via speculative config ``attention_backend:
TRITON_ATTN_UQ_COMPAT``.
"""

from __future__ import annotations

from dataclasses import replace

from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.kv_cache_interface import AttentionSpec

# Same cap as ROCM_AITER_FA_UQ_COMPAT (its largest kernel block).
_MAX_DRAFT_BLOCK = 256


class TritonAttentionUQCompatBackend(TritonAttentionBackend):
    """Triton draft attention with a capped page for UQ hybrid KV pools."""

    @staticmethod
    def get_name() -> str:
        return "TRITON_ATTN_UQ_COMPAT"

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        return 64

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        spec = super().customize_spec(spec)
        if spec.block_size > _MAX_DRAFT_BLOCK:
            return replace(spec, block_size=_MAX_DRAFT_BLOCK)
        return spec
