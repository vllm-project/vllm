# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense-page draft FA for UltraQuant + DFlash/DSpark (experiment).

Shipping ``ROCM_AITER_FA_UQ_COMPAT`` caps the draft page at the max aiter
kernel block (256). Against a UQ hybrid manager block of 3136 that leaves
draft util ~31% and scheduler LCM 12544.

This backend keeps the same LBNHC / 64-prefer layout rules but pads the draft
page to 784 (= 3136/4), the lcm-padded dense size from
``kv_geometry_calc.py`` (≈94% util, LCM 3136). Selected only via speculative
config ``attention_backend: ROCM_AITER_FA_UQ_DENSE`` — default stays on
``ROCM_AITER_FA_UQ_COMPAT``.

``VLLM_DSPARK_DRAFT_WINDOW`` (tokens, 0 = off) limits the draft decode read to
the first ``VLLM_DSPARK_DRAFT_SINK`` tokens plus the last ``WINDOW`` tokens,
rounded out to whole pages. The UltraQuant target verify is a separate
backend and still reads the full context.
"""

from __future__ import annotations

import os
from dataclasses import replace

import torch

from vllm.logger import init_logger
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.rocm_aiter_fa import AiterFlashAttentionImpl
from vllm.v1.attention.backends.rocm_aiter_fa_dflash_swa import swap_decode_tables
from vllm.v1.attention.backends.rocm_aiter_fa_uq_compat import (
    AiterFlashAttentionUQCompatBackend,
)
from vllm.v1.attention.ops.dflash_swa_window_table import (
    build_draft_window_sink_tables,
)
from vllm.v1.kv_cache_interface import AttentionSpec

logger = init_logger(__name__)
_WINDOW_LOGGED = False


def _draft_window_env() -> tuple[int, int]:
    window = int(os.environ.get("VLLM_DSPARK_DRAFT_WINDOW", "0") or "0")
    sink = int(os.environ.get("VLLM_DSPARK_DRAFT_SINK", "4") or "4")
    return window, max(0, sink)


# LCM-padded draft page vs UQ target 3136 (see kv_geometry_calc dense row).
_DENSE_DRAFT_BLOCK = 784


class AiterFlashAttentionUQDenseWindowImpl(AiterFlashAttentionImpl):
    """Draft FA that reads only the sink pages and the recent window."""

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: torch.Tensor,
        attn_metadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        window, sink = _draft_window_env()
        num_decodes = int(getattr(attn_metadata, "num_decodes", 0) or 0)
        if attn_metadata is not None and window > 0 and num_decodes > 0:
            # kv_cache: [num_blocks, 2, block_size, ...]
            block_size = int(kv_cache.shape[2])
            page_win, seq_win = build_draft_window_sink_tables(
                attn_metadata.block_table[:num_decodes],
                attn_metadata.seq_lens[:num_decodes],
                block_size=block_size,
                window=window,
                sink=sink,
            )
            global _WINDOW_LOGGED
            if not _WINDOW_LOGGED:
                logger.info(
                    "ROCM_AITER_FA_UQ_DENSE draft attention is windowed: last %d "
                    "tokens plus a %d-token sink, page %d, %d pages per request. "
                    "Target verification is unchanged.",
                    window,
                    sink,
                    block_size,
                    page_win.shape[1],
                )
                _WINDOW_LOGGED = True
            attn_metadata = swap_decode_tables(
                attn_metadata, num_decodes, page_win, seq_win
            )
        return super().forward(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale=output_scale,
            output_block_scale=output_block_scale,
        )


class AiterFlashAttentionUQDenseBackend(AiterFlashAttentionUQCompatBackend):
    """Draft FA with dense (lcm-padded) pages for UQ hybrid KV pools."""

    @staticmethod
    def get_name() -> str:
        return "ROCM_AITER_FA_UQ_DENSE"

    @staticmethod
    def get_impl_cls():
        if _draft_window_env()[0] > 0:
            return AiterFlashAttentionUQDenseWindowImpl
        return AiterFlashAttentionUQCompatBackend.get_impl_cls()

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec=None,
    ) -> list[int | MultipleOf]:
        # Keep FlyDSL-legal small sizes; add dense page size for allocator.
        return [16, 32, 64, 128, 256, _DENSE_DRAFT_BLOCK]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if spec.block_size != 1 and spec.block_size % 16 != 0:
            raise ValueError("Block size must be a multiple of 16.")
        # Cap large hybrid manager blocks to the dense draft page (not 256).
        if spec.block_size > _DENSE_DRAFT_BLOCK:
            return replace(spec, block_size=_DENSE_DRAFT_BLOCK)
        return spec
