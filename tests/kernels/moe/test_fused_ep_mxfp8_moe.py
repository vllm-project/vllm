# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused EP MoE is one launch across all ranks: every rank must decide the
same for a call. Stand-ins replace the ROCm kernels."""

import sys
import types
from dataclasses import dataclass, replace

import pytest
import torch

from vllm.forward_context import DPMetadata, ForwardContext, override_forward_context
from vllm.model_executor.kernels.linear.mxfp8.aiter import AiterFlyDSLMxfp8LinearKernel
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts import fused_ep_mxfp8_moe as fep
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    GroupedTopKRouter,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

_PKG = "amd_kernels.moe.fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8"


@dataclass
class _Weights:
    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    shared_expert: bool = False

    def with_shared_expert(self, *shared):
        experts = (self.w13, self.w13_scale, self.w2, self.w2_scale)
        return _Weights(
            *(torch.cat([a.view(-1), b.view(-1)]) for a, b in zip(experts, shared)),
            shared_expert=True,
        )

    def routed(self):
        return replace(self, shared_expert=False)


class _Launch:
    def __init__(self):
        self.calls: list[tuple[int, int, bool]] = []

    def create(self, *args, shared_expert, **kwargs):
        self.shared_expert = shared_expert
        return self

    def warm_up(self, weights):
        assert weights.shared_expert == self.shared_expert

    def __call__(self, x, x_scales, w, topk_weights, topk_ids, rows_hint):
        self.calls.append((x.shape[0], rows_hint, w.shared_expert))
        self.topk_ids = topk_ids
        self.x = x
        return x


@pytest.fixture
def launch(monkeypatch):
    """amd_kernels with the launch, seen from EP rank 1 whose peers agree."""
    launch = _Launch()
    moe = types.ModuleType("amd_kernels.moe")
    package = types.ModuleType(_PKG)
    vars(moe).update(
        mxfp8_expert_parallel_blocker=lambda *args, **kwargs: None,
        mxfp8_expert_parallel=launch.create,
    )
    vars(package).update(
        ExpertWeights=_Weights,
        reference=types.SimpleNamespace(w13_scale_layout=lambda scale: scale),
    )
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
    monkeypatch.setattr(fep, "mxfp8_e4m3_quantize", lambda x: (x, x))
    return launch


def _make(top_k: int = 8, **config):
    parallel = dict(
        dp_size=8,
        ep_size=8,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )

    def weight():
        return torch.nn.Parameter(torch.rand(2, 3), requires_grad=False)

    return fep.make_fused_ep(
        types.SimpleNamespace(
            moe_parallel_config=types.SimpleNamespace(**(parallel | config)),
            experts_per_token=top_k,
            activation=MoEActivation.SILU,
        ),
        types.SimpleNamespace(
            expert_placement_strategy="linear",
            apply_router_weight_on_input=False,
            w13_weight=weight(),
            w13_weight_scale=weight(),
            w2_weight=weight(),
            w2_weight_scale=weight(),
        ),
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
        layer.takes_shared_expert()  # the MoE runner asks before every call
        return layer.maybe_apply(torch.zeros(m, 6144), torch.zeros(m, 8), None)


def test_decision_follows_the_largest_dp_rank(launch):
    layer = _make()
    assert _apply(layer, [256, 2, 1, 1, 1, 1, 1, 1]) is not None
    assert launch.calls == [(2, 256, False)]
    # Same local rows, but another rank exceeds the bound.
    assert _apply(layer, [257, 2, 1, 1, 1, 1, 1, 1]) is None


def test_padding_rows_go_to_no_expert(launch):
    layer = _make()
    ids = torch.arange(8, dtype=torch.int32).repeat(4, 1)
    with _dp_context([4] * 8):
        fep.get_forward_context().is_padding = torch.tensor([False, False, True, True])
        layer.takes_shared_expert()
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
    "config", [{"ep_size": 16}, {"enable_eplb": True}, {"top_k": 4}]
)
def test_other_deployments_keep_the_staged_path(launch, config):
    assert _make(**config) is None


def _runner(scale_cols: int = 192, groups: int = 1):
    """The parts of a MoE runner that `bind_runner` reads."""

    def linear(n, k, cols):
        return types.SimpleNamespace(
            weight=torch.rand(n, k), weight_scale=torch.rand(n, cols)
        )

    mlp = types.SimpleNamespace(
        gate_up_proj=linear(4096, 6144, scale_cols), down_proj=linear(6144, 2048, 64)
    )
    router = GroupedTopKRouter(
        top_k=8,
        global_num_experts=256,
        num_expert_group=groups,
        topk_group=1,
        scoring_func="sigmoid",
        e_score_correction_bias=torch.zeros(256),
    )
    return types.SimpleNamespace(
        shared_experts=types.SimpleNamespace(_layer=mlp),
        routed_scaling_factor=1.0,
        gate=types.SimpleNamespace(weight=torch.ones(256, 6144, dtype=torch.bfloat16)),
        router=router,
    )


def test_shared_expert_joins_small_calls(launch):
    layer = _make()
    before = layer.layer.w13_weight.clone()
    layer.bind_runner(_runner())
    # The staged path reads the same values from the launch's tensor.
    assert torch.equal(layer.layer.w13_weight, before)
    assert layer.layer.w13_weight.data_ptr() == layer.weights.w13.data_ptr()

    _apply(layer, [2] * 8)  # creates the launch: the runner ran the shared expert
    _apply(layer, [48, 2, 1, 1, 1, 1, 1, 1])
    _apply(layer, [49, 2, 1, 1, 1, 1, 1, 1])
    assert launch.calls == [(2, 2, False), (2, 48, True), (2, 49, False)]


def test_shared_expert_of_a_preshuffled_linear(launch):
    runner = _runner()
    down = runner.shared_experts._layer.down_proj
    weight = down.weight
    # As AITER's linear keeps it: the same shape, in (16, 16) blocks.
    blocks = weight.view(384, 16, 64, 2, 16).permute(0, 2, 3, 1, 4)
    down.weight = blocks.reshape(weight.shape)
    down.quant_method = types.SimpleNamespace(
        kernel=object.__new__(AiterFlyDSLMxfp8LinearKernel)
    )
    layer = _make()
    layer.bind_runner(runner)
    assert torch.equal(layer.weights.w2[-weight.numel() :], weight.view(-1))


def test_shared_expert_in_another_layout_stays_out(launch):
    layer = _make()
    layer.bind_runner(_runner(scale_cols=1))
    _apply(layer, [2] * 8)
    _apply(layer, [2] * 8)
    assert launch.calls == [(2, 2, False)] * 2


class _Routing:
    codes = torch.empty(2, 6144)

    def blocker(self, x):
        return None if x.shape[0] <= 64 else "too many rows"

    def __call__(self, x):
        return types.SimpleNamespace(
            topk_weights="weights", topk_ids="ids", codes=self.codes, scales=None
        )


def _route(layer, sizes: list[int]):
    with _dp_context(sizes):
        return layer.route(torch.zeros(sizes[1], 6144))


def test_routing_launch_serves_fused_calls(launch, monkeypatch):
    monkeypatch.setattr(
        sys.modules["amd_kernels.moe"],
        "prepare_expert_routing",
        lambda *args, sort: _Routing(),
        raising=False,
    )
    layer = _make()
    layer.bind_runner(_runner())
    assert _route(layer, [2] * 8) is None  # no launch yet
    _apply(layer, [2] * 8)
    assert _route(layer, [2] * 8) == ("weights", "ids")
    _apply(layer, [2] * 8)
    assert launch.x is _Routing.codes
    # Too many rows here, a staged call, and routed-experts capture.
    assert _route(layer, [65] * 8) is None
    assert _route(layer, [257, 2, 1, 1, 1, 1, 1, 1]) is None
    layer.router.capture_fn = lambda ids: None
    assert _route(layer, [2] * 8) is None
    _apply(layer, [2] * 8)
    assert launch.x is not _Routing.codes  # rows of an earlier call


@pytest.mark.parametrize("prepare", [None, lambda *args: _Routing(), "reason"])
def test_vllm_routes_without_the_routing_launch(launch, monkeypatch, prepare):
    if prepare is not None:  # else amd_kernels has no such entry
        monkeypatch.setattr(
            sys.modules["amd_kernels.moe"],
            "prepare_expert_routing",
            prepare if callable(prepare) else lambda *args, sort: prepare,
            raising=False,
        )
    layer = _make()
    layer.bind_runner(_runner())
    assert layer.router is None


def test_grouped_routing_stays_in_vllm(launch, monkeypatch):
    monkeypatch.setattr(
        sys.modules["amd_kernels.moe"],
        "prepare_expert_routing",
        lambda *args, sort: _Routing(),
        raising=False,
    )
    layer = _make()
    layer.bind_runner(_runner(groups=8))
    assert layer.router is None


@pytest.fixture
def runner(monkeypatch):
    """A `MoERunner` whose experts return 10 x, plus x (the shared expert) if
    the launch takes it."""
    runner = MoERunner.__new__(MoERunner)
    torch.nn.Module.__init__(runner)
    gate_calls: list[torch.Tensor] = []
    fused_ep = types.SimpleNamespace(
        takes_shared_expert=lambda: fused_ep.shared, route=lambda x: fused_ep.routed
    )
    fused_ep.shared, fused_ep.routed = False, None

    def forward_modular(x, topk_weights, topk_ids, **kwargs):
        fused_ep.topk = topk_weights, topk_ids
        return 11 * x if fused_ep.shared else 10 * x

    class SharedExperts:
        maybe_forward_async = staticmethod(lambda x: False)

        def __call__(self, x, order):
            self.output = x

    vars(runner).update(
        moe_config=types.SimpleNamespace(
            dp_size=8,
            ep_size=8,
            pcp_size=1,
            tp_size=1,
            sp_size=1,
            is_sequence_parallel=False,
            use_ep=True,
            hidden_dim=4,
            hidden_dim_unpadded=4,
            skip_final_all_reduce=False,
        ),
        router=types.SimpleNamespace(select_experts=lambda **kwargs: ("vLLM",) * 2),
        routed_input_transform=None,
        routed_output_transform=None,
        routed_scaling_factor=1.0,
        gate=lambda x: gate_calls.append(x) or (x, None),
        gate_calls=gate_calls,
        shared_expert_gate=None,
        routed_experts=types.SimpleNamespace(
            quant_method=types.SimpleNamespace(
                is_monolithic=False,
                supports_internal_mk=True,
                skip_forward_padding=True,
                has_unpadded_output=False,
                topk_indices_dtype=None,
                moe_kernel=types.SimpleNamespace(output_is_reduced=lambda: True),
            ),
            _ensure_moe_quant_config_init=lambda: None,
            forward_modular=forward_modular,
        ),
        _fse_fuse_gate=False,
        _shared_experts=SharedExperts(),
        _fused_ep=fused_ep,
        _forward_entry=lambda h, logits, shared, ids, *_: runner._forward_impl(
            h, logits, shared, ids
        ),
    )
    monkeypatch.setattr(MoERunner, "_encode_layer_name", lambda self: "")
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.runner.moe_runner."
        "tensor_model_parallel_all_reduce",
        lambda x: x,
    )
    return runner


def test_runner_adds_the_shared_expert_once(runner):
    x = torch.ones(3, 4)
    with _dp_context([3] * 8):
        for shared in (True, False):
            runner._fused_ep.shared = shared
            assert torch.equal(runner(x, x), 11 * x)


def test_runner_skips_the_gate_of_a_routed_call(runner):
    x = torch.ones(3, 4)
    with _dp_context([3] * 8):
        for routed, gate_calls in ((("launch",) * 2, 0), (None, 1)):
            runner._fused_ep.routed = routed
            runner(x, x)
            assert runner._fused_ep.topk == (routed or ("vLLM",) * 2)
            assert len(runner.gate_calls) == gate_calls
