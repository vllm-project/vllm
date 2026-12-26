# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused EP MoE is one launch across all ranks: every rank must decide the
same for a call. Stand-ins replace the ROCm kernels."""

import sys
import types

import pytest
import torch

from vllm.forward_context import DPMetadata, ForwardContext, override_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts import fused_ep_mxfp8_moe as fep

_PKG = "amd_kernels.moe.fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8"


class _Launch:
    def __init__(self):
        self.calls: list[tuple[int, int]] = []

    def warm_up(self, weights):
        pass

    def __call__(self, x, x_scales, w, topk_weights, topk_ids, rows_hint):
        self.calls.append((x.shape[0], rows_hint))
        self.topk_ids = topk_ids
        return x


@pytest.fixture
def launch(monkeypatch):
    """amd_kernels with the launch, seen from EP rank 1 whose peers agree."""
    launch = _Launch()
    moe = types.ModuleType("amd_kernels.moe")
    package = types.ModuleType(_PKG)
    vars(moe).update(
        mxfp8_expert_parallel_blocker=lambda *args, **kwargs: None,
        mxfp8_expert_parallel=lambda *args, **kwargs: launch,
    )
    vars(package).update(ExpertWeights=lambda *weights: weights)
    monkeypatch.setitem(sys.modules, "amd_kernels", types.ModuleType("amd_kernels"))
    monkeypatch.setitem(sys.modules, "amd_kernels.moe", moe)
    monkeypatch.setitem(sys.modules, _PKG, package)
    group = types.SimpleNamespace(rank_in_group=1, cpu_group=None)
    monkeypatch.setattr(fep, "get_ep_group", lambda: group)
    monkeypatch.setattr(fep, "in_the_same_node_as", lambda group: [True] * 8)
    monkeypatch.setattr(fep.dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(fep, "_agreed", None)
    monkeypatch.setattr(fep, "_launch", None)
    return launch


def _make(top_k: int = 8, num_local_experts: int = 32, **config):
    parallel = dict(
        dp_size=8,
        ep_size=8,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )
    weight = types.SimpleNamespace(data=torch.empty(0))
    return fep.make_fused_ep(
        types.SimpleNamespace(
            moe_parallel_config=types.SimpleNamespace(**(parallel | config)),
            hidden_dim=6144,
            intermediate_size_per_partition=2048,
            num_local_experts=num_local_experts,
            experts_per_token=top_k,
            activation=MoEActivation.SILU,
        ),
        types.SimpleNamespace(
            expert_placement_strategy="linear",
            apply_router_weight_on_input=False,
            w13_weight=weight,
            w2_weight=weight,
        ),
        types.SimpleNamespace(w1_scale_val=weight.data, w2_scale_val=weight.data),
    )


def _dp_context(sizes: list[int]):
    return override_forward_context(
        ForwardContext(
            no_compile_layers={},
            attn_metadata={},
            slot_mapping={},
            dp_metadata=DPMetadata(num_tokens_across_dp_cpu=torch.tensor(sizes)),
        )
    )


def _apply(layer, sizes: list[int]):
    m = sizes[1]
    with _dp_context(sizes):
        return layer.maybe_apply(torch.zeros(m, 6144), torch.zeros(m, 8), None)


def test_decision_follows_the_largest_dp_rank(launch):
    layer = _make()
    assert _apply(layer, [256, 2, 1, 1, 1, 1, 1, 1]) is not None
    assert launch.calls == [(2, 256)]
    # Same local rows, but another rank exceeds the bound.
    assert _apply(layer, [257, 2, 1, 1, 1, 1, 1, 1]) is None


def test_padding_rows_go_to_no_expert(launch):
    layer = _make()
    ids = torch.arange(8, dtype=torch.int32).repeat(4, 1)
    with _dp_context([4] * 8):
        fep.get_forward_context().is_padding = torch.tensor([False, False, True, True])
        layer.maybe_apply(torch.zeros(4, 6144), torch.zeros(4, 8), ids)
    assert torch.equal(launch.topk_ids[:2], ids[:2])
    assert (launch.topk_ids[2:] == -1).all()
    assert torch.equal(ids, torch.arange(8, dtype=torch.int32).repeat(4, 1))


def test_call_without_dp_sizes_stays_staged(launch):
    layer = _make()
    _apply(layer, [2] * 8)
    with override_forward_context(
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    ):
        assert layer.maybe_apply(torch.zeros(2, 6144), None, None) is None
    assert len(launch.calls) == 1


@pytest.mark.parametrize("problem", ["package", "blocker", "peer", "node"])
def test_one_rank_without_the_launch_turns_it_off(launch, monkeypatch, problem):
    moe = sys.modules["amd_kernels.moe"]
    votes = []

    def all_reduce(ok, **kwargs):
        votes.append(bool(ok))
        ok.zero_()

    monkeypatch.setattr(fep.dist, "all_reduce", all_reduce)
    if problem == "package":
        monkeypatch.delattr(moe, "mxfp8_expert_parallel_blocker")
    elif problem == "blocker":
        monkeypatch.setattr(moe, "mxfp8_expert_parallel_blocker", lambda: None)
    elif problem == "node":
        monkeypatch.setattr(fep, "in_the_same_node_as", lambda group: [True, False])
    # A rank with a problem still votes: its peers wait for it.
    assert _make() is None
    assert _make() is None
    assert votes == [problem == "peer"]


@pytest.mark.parametrize(
    "config",
    [{"ep_size": 16}, {"enable_eplb": True}, {"top_k": 4}, {"num_local_experts": 33}],
)
def test_other_deployments_keep_the_staged_path(launch, config):
    assert _make(**config) is None


def test_amd_kernels_off_keeps_the_staged_path(launch, monkeypatch):
    akr = types.SimpleNamespace(enabled=False)
    cfg = types.SimpleNamespace(kernel_config=types.SimpleNamespace(amd_kernels=akr))
    monkeypatch.setattr(fep, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(fep, "_agree", lambda: pytest.fail("probed"))
    assert _make() is None


def test_aiter_layout_is_the_launch_layout():
    """The launch reads the AITER MXFP8 experts' preshuffled tensors as they are."""
    pytest.importorskip("aiter.ops.shuffle")
    reference = pytest.importorskip(f"{_PKG}.reference")
    from vllm._aiter_ops import rocm_aiter_ops

    g = torch.Generator().manual_seed(0)
    shapes = ((1, 4096, 6144), (1, 6144, 2048), (1, 4096, 192), (1, 6144, 64))
    w13, w2, w13_s, w2_s = (
        torch.randint(0, 256, s, dtype=torch.uint8, generator=g) for s in shapes
    )
    aiter = rocm_aiter_ops.shuffle_mxfp8_moe_weights(
        w13.view(torch.float8_e4m3fn), w2.view(torch.float8_e4m3fn), w13_s, w2_s
    )
    launch = (
        reference.w13_layout(w13),
        reference.w2_layout(w2),
        reference.w13_scale_layout(w13_s),
        reference.w2_scale_layout(w2_s),
    )
    for a, b in zip(aiter, launch):
        assert torch.equal(a.contiguous().view(torch.uint8).view(-1), b.view(-1))
