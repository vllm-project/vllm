# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused EP MXFP8 MoE is one cross-rank launch: every rank must take the
same fused/staged decision for a call, from the DP sizes all ranks share,
never from its local row count."""

import sys
import types
from dataclasses import dataclass

import pytest
import torch

from vllm.forward_context import DPMetadata, ForwardContext, override_forward_context
from vllm.model_executor.layers.fused_moe.experts import fused_ep_mxfp8_moe as fep
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
)

_PKG = "amd_kernels.moe.fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8"


@dataclass
class _ExpertWeights:
    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor


class _ExpertParallel:
    """Stands in for `amd_kernels.moe.mxfp8_expert_parallel` (a ROCm gfx950
    cross-rank kernel): records the calls."""

    def __init__(self):
        self.calls: list[tuple[int, int]] = []

    def __call__(self, x, x_scales, w, topk_weights, topk_ids, rows_hint=None):
        self.calls.append((x.shape[0], rows_hint))
        return torch.zeros_like(x)


class _FusedEpPackage(types.ModuleType):
    ExpertWeights = _ExpertWeights


@pytest.fixture
def fused(monkeypatch):
    for name in ("amd_kernels", "amd_kernels.moe"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, _PKG, _FusedEpPackage(_PKG))
    ep = _ExpertParallel()
    monkeypatch.setattr(fep._Shared, "state", "active")
    monkeypatch.setattr(fep._Shared, "ep", ep)
    monkeypatch.setattr(fep._Shared, "rank", 1)
    monkeypatch.setattr(fep._Shared, "max_rows", 16)
    monkeypatch.setattr(fep._Shared, "staged", {})
    mk_impl = types.SimpleNamespace(
        prepare_finalize=MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=8),
        fused_experts=types.SimpleNamespace(w2_scale_val=torch.empty(0)),
    )
    return ep, mk_impl


def _apply(mk_impl, sizes: list[int], m: int):
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        dp_metadata=DPMetadata(num_tokens_across_dp_cpu=torch.tensor(sizes)),
    )
    with override_forward_context(ctx):
        return fep.FusedEpMxfp8Layer(torch.empty(0)).maybe_apply(
            mk_impl,
            torch.zeros(m, 6144, dtype=torch.bfloat16),
            torch.empty(0),
            torch.empty(0),
            torch.zeros(m, 8),
            torch.zeros(m, 8, dtype=torch.int32),
            None,
            False,
        )


def test_decision_follows_dp_max_not_local_rows(fused):
    ep, mk_impl = fused
    # Rank 1 has 2 rows; the DP max (16) is within the bound: fused, with
    # tiles sized for the max on every rank.
    out = _apply(mk_impl, [16, 2, 0, 0, 0, 0, 0, 0], m=2)
    assert out is not None and out.shape == (2, 6144)
    assert ep.calls == [(2, 16)]
    # Same local rows, but another rank exceeds the bound: staged everywhere.
    assert _apply(mk_impl, [17, 2, 0, 0, 0, 0, 0, 0], m=2) is None
    assert ep.calls == [(2, 16)]


def test_local_rows_disagreeing_with_dp_sizes_raise(fused):
    _, mk_impl = fused
    with pytest.raises(RuntimeError, match="local rows"):
        _apply(mk_impl, [4, 4, 4, 4, 4, 4, 4, 4], m=3)
