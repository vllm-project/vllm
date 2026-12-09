# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-uniform per-step routing and cache identity tracking."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm.config import CUDAGraphMode
from vllm.models.minimax_m3.common.sparse_attention import MiniMaxM3SparseBackend

from .spec import DecodeConfig


@dataclass(frozen=True, slots=True)
class StepDecision:
    use_mono: bool
    reason: str = ""


def decide_step(
    spec: DecodeConfig,
    rows: int,
    graph_mode: CUDAGraphMode,
    backend: object,
) -> StepDecision:
    if rows not in spec.widths:
        return StepDecision(False, f"unsupported physical row count {rows}")
    # PIECEWISE is keyed by token count alone and replays
    # mixed steps, so it stays stock.
    if graph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
        return StepDecision(False, f"{graph_mode.name} graph step")
    if not isinstance(backend, MiniMaxM3SparseBackend):
        return StepDecision(False, "sparse attention backend missing")
    if backend.decode is None or backend.num_decodes == 0:
        return StepDecision(False, "not a decode step")
    if backend.num_prefills != 0 or backend.num_prefill_tokens != 0:
        return StepDecision(False, "mixed prefill/decode step")
    # the launch is per row: an EAGLE3 verify step's decode_query_len rows of
    # a request are rows like any other
    if not 0 < backend.num_decode_tokens <= rows:
        return StepDecision(False, "decode token count exceeds physical rows")
    if (
        backend.decode.seq_lens.numel() < backend.num_decodes
        or backend.decode.block_table.shape[0] < backend.num_decodes
    ):
        return StepDecision(False, "decode tables do not cover every request")
    if backend.slot_mapping.dtype != torch.int64 or backend.slot_mapping.numel() < rows:
        return StepDecision(False, "slot mapping does not cover physical rows")
    return StepDecision(True)
