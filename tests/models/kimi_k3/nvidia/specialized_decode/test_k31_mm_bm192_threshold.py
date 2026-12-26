# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU test of the opt-in per-launch NVFP4 MegaMoE BLOCK_M 192 threshold of DEP decode
pools (K31_MM_BM192_FROM, deep_gemm_mega_moe._k31_dep_decode_block_m): the tile
follows a DP-agreed token count, never a per-rank one."""

import os

import pytest
import torch


def test_bm192_threshold(monkeypatch):
    M = pytest.importorskip("vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe")
    monkeypatch.setenv("DG_NVFP4_MOE_BLOCK_M", "128")
    monkeypatch.setattr(M, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(M, "_DEP_DECODE_BM192_FROM", 0)
    M._k31_dep_decode_block_m(200)
    assert os.environ["DG_NVFP4_MOE_BLOCK_M"] == "128"  # off: untouched
    monkeypatch.setattr(M, "_DEP_DECODE_BM192_FROM", 84)
    M._k31_dep_decode_block_m(84)
    assert os.environ["DG_NVFP4_MOE_BLOCK_M"] == "192"
    M._k31_dep_decode_block_m(83)
    assert os.environ["DG_NVFP4_MOE_BLOCK_M"] == "128"

    class _Ctx:
        class dp_metadata:  # noqa: N801
            num_tokens_across_dp_cpu = torch.tensor([30, 90, 12, 60])

    monkeypatch.setattr(M, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(M, "get_forward_context", lambda: _Ctx)
    M._k31_dep_decode_block_m(30)  # eager step: the DP-agreed max (90), not this rank's 30
    assert os.environ["DG_NVFP4_MOE_BLOCK_M"] == "192"
    monkeypatch.setenv("K31_MM_BM192_FROM", "off")
    assert M._k31_bm192_from() == 0
    monkeypatch.setenv("K31_MM_BM192_FROM", "84")
    assert M._k31_bm192_from() == 84
