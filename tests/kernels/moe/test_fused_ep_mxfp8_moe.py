# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused EP MoE is one launch across all ranks: every rank must decide the
same for a call. Stand-ins replace the ROCm kernels."""

import sys
import types

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.forward_context import (
    DPMetadata,
    ForwardContext,
    get_forward_context,
    override_forward_context,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts import fused_ep_mxfp8_moe as fep
from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp8_moe import (
    AiterMxfp8Experts,
)

# Rows per rank up to which the stand-in blocker takes a call.
_BOUND = 256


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

    def blocker(*args, max_tokens, **kwargs):
        return None if max_tokens <= _BOUND else "too many rows"

    def expert_weights(*weights, world, top_k, shuffled):
        assert (world, top_k, shuffled) == (8, 8, True)
        return weights

    launch = _Launch()
    moe = types.ModuleType("amd_kernels.moe")
    vars(moe).update(
        mxfp8_expert_parallel_blocker=blocker,
        mxfp8_expert_parallel=lambda *args, **kwargs: launch,
        mxfp8_fused_ep_expert_weights=expert_weights,
    )
    monkeypatch.setitem(sys.modules, "amd_kernels", types.ModuleType("amd_kernels"))
    monkeypatch.setitem(sys.modules, "amd_kernels.moe", moe)
    group = types.SimpleNamespace(rank_in_group=1, cpu_group=None)
    monkeypatch.setattr(fep, "get_ep_group", lambda: group)
    monkeypatch.setattr(fep, "in_the_same_node_as", lambda group: [True] * 8)
    monkeypatch.setattr(fep.dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(fep.ROUTES, "on", lambda route: True)
    monkeypatch.setattr(fep, "_agreed", None)
    monkeypatch.setattr(fep, "_launch", None)
    fep._takes.cache_clear()
    return launch


def _parts(
    top_k=8, num_local_experts=32, clamp=None, in_dtype=torch.bfloat16, **config
):
    """The MoE config, layer and AITER experts `make_fused_ep` reads."""
    parallel = dict(
        dp_size=8,
        ep_size=8,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )
    weight = types.SimpleNamespace(data=torch.empty(0))
    moe = types.SimpleNamespace(
        moe_parallel_config=types.SimpleNamespace(**(parallel | config)),
        hidden_dim=6144,
        intermediate_size_per_partition=2048,
        num_local_experts=num_local_experts,
        experts_per_token=top_k,
        activation=MoEActivation.SILU,
        in_dtype=in_dtype,
    )
    layer = types.SimpleNamespace(
        expert_placement_strategy="linear",
        apply_router_weight_on_input=False,
        w13_weight=weight,
        w2_weight=weight,
    )
    experts = types.SimpleNamespace(
        w1_scale_val=weight.data,
        w2_scale_val=weight.data,
        quant_config=types.SimpleNamespace(gemm1_clamp_limit=clamp),
    )
    return moe, layer, experts


def _make(**config):
    return fep.make_fused_ep(*_parts(**config))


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
    assert _apply(layer, [_BOUND, 2, 1, 1, 1, 1, 1, 1]) is not None
    assert launch.calls == [(2, _BOUND)]
    # Same local rows, but another rank exceeds the bound.
    assert _apply(layer, [_BOUND + 1, 2, 1, 1, 1, 1, 1, 1]) is None


def test_padding_rows_go_to_no_expert(launch):
    layer = _make()
    ids = torch.arange(8, dtype=torch.int32).repeat(4, 1)
    with _dp_context([4] * 8):
        get_forward_context().is_padding = torch.tensor([False, False, True, True])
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


@pytest.mark.parametrize(
    "problem", ["package", "blocker", "peer", "node", "unavailable"]
)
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
    elif problem == "unavailable":
        monkeypatch.setattr(fep.ROUTES, "on", lambda route: False)
    # A rank with a problem still votes: its peers wait for it.
    assert _make() is None
    assert _make() is None
    assert votes == [problem == "peer"]


@pytest.mark.parametrize(
    "config",
    [
        {"ep_size": 16},
        {"enable_eplb": True},
        {"top_k": 4},
        {"num_local_experts": 33},
        # The launch has no SwiGLU clamp.
        {"clamp": 7.0},
        # The launch returns bf16: a float16 model would get mixed dtypes.
        {"in_dtype": torch.float16},
    ],
)
def test_other_deployments_keep_the_staged_path(launch, config):
    assert _make(**config) is None


@pytest.mark.parametrize(
    "akr",
    [
        {"enabled": False, "disabled_routes": []},
        {"enabled": True, "disabled_routes": ["fused_ep_mxfp8"]},
    ],
    ids=["amd_kernels_off", "route_disabled"],
)
def test_switched_off_keeps_the_staged_path(launch, monkeypatch, akr):
    akr = types.SimpleNamespace(**akr)
    cfg = types.SimpleNamespace(kernel_config=types.SimpleNamespace(amd_kernels=akr))
    monkeypatch.setattr(fep, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(fep, "_agree", lambda: pytest.fail("probed"))
    assert _make() is None


def test_aiter_experts_prepare_the_fused_path(launch):
    """Loading the AITER MXFP8 experts sets up the fused path."""
    moe, layer, parts = _parts()
    experts = object.__new__(AiterMxfp8Experts)
    vars(experts).update(vars(parts), moe_config=moe)
    experts.process_weights_after_loading(layer)
    assert isinstance(experts.fused_ep, fep.FusedEpMxfp8Moe)
    assert experts.fused_ep.experts is experts


class _Staged(Exception):
    pass


@pytest.mark.parametrize("fused", [True, False])
def test_modular_kernel_tries_the_fused_path_first(fused):
    out = torch.ones(2, 4)

    def maybe_apply(hidden_states, topk_weights, topk_ids):
        assert hidden_states is x and topk_weights is w and topk_ids is ids
        return out if fused else None

    def staged(hidden_size):
        raise _Staged

    kernel = object.__new__(mk.FusedMoEKernelModularImpl)
    kernel.fused_experts = types.SimpleNamespace(
        fused_ep=types.SimpleNamespace(maybe_apply=maybe_apply),
        output_hidden_dim=staged,
    )
    x, w, ids = torch.zeros(2, 4), torch.zeros(2, 8), torch.zeros(2, 8)
    if fused:
        assert kernel.apply(x, None, None, ids, w) is out
    else:
        with pytest.raises(_Staged):
            kernel.apply(x, None, None, ids, w)


def test_aiter_weights_are_the_launch_weights():
    """The launch reads the AITER MXFP8 experts' preshuffled tensors as they are:
    the same bytes as from the checkpoint layout, without a copy."""
    pytest.importorskip("aiter.ops.shuffle")
    moe = pytest.importorskip("amd_kernels.moe")
    if not hasattr(moe, "mxfp8_fused_ep_expert_weights"):
        pytest.skip("amd_kernels without the fused EP MXFP8 MoE")
    entry = moe.mxfp8_fused_ep_expert_weights
    from vllm._aiter_ops import rocm_aiter_ops

    g = torch.Generator().manual_seed(0)
    shapes = ((1, 4096, 6144), (1, 6144, 2048), (1, 4096, 192), (1, 6144, 64))
    w13, w2, w13_s, w2_s = (
        torch.randint(0, 256, s, dtype=torch.uint8, generator=g) for s in shapes
    )
    a13, a2, a13_s, a2_s = rocm_aiter_ops.shuffle_mxfp8_moe_weights(
        w13.view(torch.float8_e4m3fn), w2.view(torch.float8_e4m3fn), w13_s, w2_s
    )
    aiter = (a13, a13_s, a2, a2_s)
    launch = entry(*aiter, world=8, top_k=8, shuffled=True)
    checkpoint = entry(w13, w13_s, w2, w2_s, world=8, top_k=8)
    for name, src in zip(("w13", "w13_scale", "w2", "w2_scale"), aiter):
        got = getattr(launch, name)
        assert got.data_ptr() == src.data_ptr()
        assert torch.equal(got.reshape(-1), getattr(checkpoint, name).reshape(-1))
