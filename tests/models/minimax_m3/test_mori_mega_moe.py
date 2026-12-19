# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 on MoRI MegaMoE: gating, expert loading, what runs on MoRI
builds with and without the small path and the fused shared expert, the shared
expert's weight hand-off and the fused / routed choice per step. CPU only: MoRI
and the GPU are faked."""

import sys
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest
import torch

import vllm.config.parallel as parallel_config_module
from vllm.model_executor.kernels.linear.mxfp8.aiter import (
    AiterFlyDSLMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
    RocmDotScaledMxfp8LinearKernel,
)
from vllm.models.minimax_m3.amd import mori_mega_moe
from vllm.platforms import current_platform

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


class _FakeSharedWeights(SimpleNamespace):
    @classmethod
    def from_preshuffled(cls, w1, w1_scale, w2, w2_scale):
        return cls(kind="as_is", tensors=(w1, w1_scale, w2, w2_scale))


def _preshuffle_shared(w1, w1_scale, w2, w2_scale):
    return _FakeSharedWeights(kind="shuffled", tensors=(w1, w1_scale, w2, w2_scale))


class _FakeWeights(NamedTuple):
    w1: torch.Tensor
    w1_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    shared: Any = None


class _FakeRoutedWeights(NamedTuple):
    """`MegaMoeWeights` of a build without the fused shared expert."""

    w1: torch.Tensor
    w1_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor


def _preshuffle(w1, w1_scale, w2, w2_scale):
    e = w1.shape[0]
    return _FakeWeights(
        w1 + 1, w1_scale.reshape(e, -1), w2 + 1, w2_scale.reshape(e, -1)
    )


# MegaMoeOp constructors of three MoRI builds; only their signatures are read.
class _FakeOp:
    def __init__(
        self,
        comm,
        *,
        experts,
        topk,
        hidden,
        inter,
        m_max,
        act="silu",
        small=None,
        shared_inter=None,
    ):
        raise AssertionError("not built on CPU")


class _FakeRoutedOnlyOp:
    def __init__(
        self, comm, *, experts, topk, hidden, inter, m_max, act="silu", small=None
    ):
        raise AssertionError("not built on CPU")


class _FakeSiluOnlyOp:
    def __init__(self, comm, *, experts, topk, hidden, inter, m_max):
        raise AssertionError("not built on CPU")


@pytest.fixture
def fake_mori(monkeypatch):
    """A MoRI build with SwiGLU-OAI and the fused shared expert."""
    mega_moe = SimpleNamespace(
        MegaMoeOp=_FakeOp,
        MegaMoeWeights=_FakeWeights,
        preshuffle_weights=_preshuffle,
        MegaMoeSharedWeights=_FakeSharedWeights,
        preshuffle_shared_weights=_preshuffle_shared,
    )
    ops = SimpleNamespace(mega_moe=mega_moe)
    for name, module in (
        ("mori", SimpleNamespace(ops=ops)),
        ("mori.ops", ops),
        ("mori.ops.mega_moe", mega_moe),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return mega_moe


def _routed_only_build(mega_moe, monkeypatch):
    """A MoRI build with SwiGLU-OAI and no fused shared expert."""
    monkeypatch.delattr(mega_moe, "MegaMoeSharedWeights")
    monkeypatch.delattr(mega_moe, "preshuffle_shared_weights")
    monkeypatch.setattr(mega_moe, "MegaMoeOp", _FakeRoutedOnlyOp)
    monkeypatch.setattr(mega_moe, "MegaMoeWeights", _FakeRoutedWeights)


@pytest.fixture
def gfx950(monkeypatch, fake_mori):
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    rocm = SimpleNamespace(on_gfx950=lambda: True)
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", rocm)
    monkeypatch.setattr(parallel_config_module, "_ep_spans_hosts", lambda *_: False)


def _vllm_config(moe_backend="mori_mega_moe", max_rows=8192, **parallel):
    parallel = {
        "enable_expert_parallel": True,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 4,
        "prefill_context_parallel_size": 1,
        "enable_eplb": False,
        "use_ubatching": False,
        **parallel,
    }
    return SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend=moe_backend),
        parallel_config=SimpleNamespace(**parallel),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_rows),
    )


def test_other_backends_do_not_use_mori():
    assert not mori_mega_moe.use_mori_mega_moe(_vllm_config(moe_backend="auto"))


@pytest.mark.usefixtures("gfx950")
@pytest.mark.parametrize("data_parallel_size", [4, 8])
def test_dp_ep_in_one_node_uses_mori(data_parallel_size):
    config = _vllm_config(data_parallel_size=data_parallel_size)
    assert mori_mega_moe.use_mori_mega_moe(config)


@pytest.mark.usefixtures("gfx950")
@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"enable_expert_parallel": False}, "expert parallel"),
        ({"tensor_parallel_size": 2, "data_parallel_size": 2}, "DP attention"),
        ({"pipeline_parallel_size": 2}, "DP attention"),
        ({"enable_eplb": True}, "EPLB"),
        ({"use_ubatching": True}, "micro-batches"),
        ({"data_parallel_size": 2}, "EP sizes"),
    ],
)
def test_unsupported_layouts_are_refused(change, match):
    with pytest.raises(NotImplementedError, match=match):
        mori_mega_moe.use_mori_mega_moe(_vllm_config(**change))


@pytest.mark.usefixtures("gfx950")
def test_too_many_batched_tokens_are_refused():
    with pytest.raises(NotImplementedError, match="max_num_batched_tokens"):
        mori_mega_moe.use_mori_mega_moe(_vllm_config(max_rows=65536))


@pytest.mark.usefixtures("gfx950")
def test_mori_without_swigluoai_is_refused(fake_mori, monkeypatch):
    monkeypatch.setattr(fake_mori, "MegaMoeOp", _FakeSiluOnlyOp)
    with pytest.raises(ImportError, match="swigluoai"):
        mori_mega_moe.use_mori_mega_moe(_vllm_config())


@pytest.mark.usefixtures("gfx950")
def test_mori_without_fused_shared_expert_is_used(fake_mori, monkeypatch):
    _routed_only_build(fake_mori, monkeypatch)
    assert mori_mega_moe.use_mori_mega_moe(_vllm_config())
    assert not mori_mega_moe._has_fused_shared_expert()


def test_fused_shared_expert_is_found(fake_mori):
    assert mori_mega_moe._has_fused_shared_expert()


def test_small_path_follows_moris_rule(monkeypatch, fake_mori):
    seen = {}

    def small_supported(**kwargs):
        seen.update(kwargs)
        return kwargs["world"] == 8

    cco = SimpleNamespace(window_uncached=lambda: True)
    monkeypatch.setitem(sys.modules, "mori.cco", SimpleNamespace(cco=cco))
    monkeypatch.setitem(
        sys.modules,
        "mori.ops.mega_moe.small",
        SimpleNamespace(small_supported=small_supported),
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    props = SimpleNamespace(
        gcnArchName="gfx950:sramecc+:xnack-", multi_processor_count=256
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)

    assert mori_mega_moe._small_rows(8, 128, 4, 6144, 3072) == 512
    assert seen == dict(
        world=8,
        epr=16,
        hidden=6144,
        inter=3072,
        topk=4,
        arch="gfx950",
        num_cu=256,
        uncached=True,
    )
    assert mori_mega_moe._small_rows(4, 128, 4, 6144, 3072) == 0


def test_small_path_is_off_on_a_build_without_it(fake_mori):
    # The fake build has no mori.cco / mori.ops.mega_moe.small.
    assert mori_mega_moe._small_rows(8, 128, 4, 6144, 3072) == 0


HIDDEN, INTER, EXPERTS, TOP_K = 64, 64, 4, 2


@pytest.fixture
def experts(monkeypatch):
    """Rank 1 of EP2: local experts 2 and 3."""
    monkeypatch.setattr(
        mori_mega_moe,
        "get_ep_group",
        lambda: SimpleNamespace(rank_in_group=1, world_size=2),
    )
    return mori_mega_moe.MiniMaxM3MoriMegaMoEExperts(
        _vllm_config(),
        num_experts=EXPERTS,
        top_k=TOP_K,
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        swiglu_limit=7.0,
        swiglu_alpha=1.702,
        prefix="model.layers.3.block_sparse_moe.experts",
    )


def _checkpoint():
    """Every tensor filled with a value that names its expert and shard."""
    shapes = {
        "w1": ((INTER, HIDDEN // 2), (INTER, HIDDEN // 32)),
        "w3": ((INTER, HIDDEN // 2), (INTER, HIDDEN // 32)),
        "w2": ((HIDDEN, INTER // 2), (HIDDEN, INTER // 32)),
    }
    for e in range(EXPERTS):
        for s, shard in enumerate(("w1", "w2", "w3")):
            weight_shape, scale_shape = shapes[shard]
            value = 10 * e + s
            yield (
                f"{e}.{shard}.weight",
                torch.full(weight_shape, value, dtype=torch.uint8),
            )
            yield (
                f"{e}.{shard}.weight_scale",
                torch.full(scale_shape, 100 + value, dtype=torch.uint8),
            )


def test_expert_loading_keeps_local_experts(experts):
    loaded = set(experts.load_weights(_checkpoint()))
    assert loaded == {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"}
    for local, e in enumerate((2, 3)):
        # w13 rows: [gate (w1); up (w3)]
        assert (experts.w13_weight[local, :INTER] == 10 * e).all()
        assert (experts.w13_weight[local, INTER:] == 10 * e + 2).all()
        assert (experts.w13_weight_scale[local, :INTER] == 100 + 10 * e).all()
        assert (experts.w13_weight_scale[local, INTER:] == 102 + 10 * e).all()
        assert (experts.w2_weight[local] == 10 * e + 1).all()
        assert (experts.w2_weight_scale[local] == 101 + 10 * e).all()


@pytest.mark.parametrize(
    ("name", "tensor", "match"),
    [
        ("2.w1.input_scale", torch.ones(()), "MXFP4 routed experts"),
        (
            "2.w1.weight",
            torch.zeros(INTER, HIDDEN, dtype=torch.bfloat16),
            "MXFP4 bytes",
        ),
    ],
)
def test_expert_loading_refuses_other_formats(experts, name, tensor, match):
    with pytest.raises(ValueError, match=match):
        list(experts.load_weights([(name, tensor)]))


def _linear(kernel_cls, n, k, weight_dtype=torch.float8_e4m3fn):
    kernel = object.__new__(kernel_cls)
    return SimpleNamespace(
        scheme=SimpleNamespace(ocp_mx_linear=kernel),
        weight=torch.zeros(n, k, dtype=weight_dtype),
        weight_scale=torch.zeros(n, k // 32, dtype=torch.uint8),
    )


def _shared(kernel_cls, weight_dtype=torch.float8_e4m3fn):
    return SimpleNamespace(
        gate_up_proj=_linear(kernel_cls, 2 * INTER, HIDDEN, weight_dtype),
        down_proj=_linear(kernel_cls, HIDDEN, INTER, weight_dtype),
    )


@pytest.mark.parametrize(
    ("small_rows", "routed_only", "fused"),
    [(512, False, True), (0, False, False), (512, True, False)],
    ids=["fused", "no-small-path", "no-fused-shared-expert"],
)
def test_shared_expert_is_fused_only_where_mori_can(
    experts, fake_mori, monkeypatch, small_rows, routed_only, fused
):
    if routed_only:
        _routed_only_build(fake_mori, monkeypatch)
    monkeypatch.setattr(mori_mega_moe, "_small_rows", lambda *_: small_rows)
    list(experts.load_weights(_checkpoint()))

    experts.finalize_weights(_shared(AiterFlyDSLMxfp8LinearKernel))

    assert experts.small_rows == small_rows
    assert experts.fuse_shared is fused
    assert (getattr(experts.weights, "shared", None) is not None) is fused
    # The parameters hold the shuffled routed experts.
    assert experts.w13_weight.data_ptr() == experts.weights.w1.data_ptr()
    assert (experts.w13_weight[0, :INTER] == 21).all()


@pytest.mark.usefixtures("fake_mori")
def test_flydsl_shared_expert_is_wrapped_without_a_copy():
    shared = _shared(AiterFlyDSLMxfp8LinearKernel)
    weights, why = mori_mega_moe._shared_expert_weights(shared, HIDDEN, INTER)
    assert why is None and weights.kind == "as_is"
    assert weights.tensors[0] is shared.gate_up_proj.weight
    assert weights.tensors[2] is shared.down_proj.weight


@pytest.mark.usefixtures("fake_mori")
def test_row_major_shared_expert_is_shuffled():
    shared = _shared(RocmDotScaledMxfp8LinearKernel)
    weights, why = mori_mega_moe._shared_expert_weights(shared, HIDDEN, INTER)
    assert why is None and weights.kind == "shuffled"


@pytest.mark.usefixtures("fake_mori")
def test_shared_expert_outside_mxfp8_stays_separate():
    weights, why = mori_mega_moe._shared_expert_weights(
        _shared(RocmDotScaledMxfp8LinearKernel, torch.bfloat16), HIDDEN, INTER
    )
    assert weights is None and why is not None and "weight" in why
    unknown = _shared(RocmDotScaledMxfp8LinearKernel)
    unknown.down_proj.scheme.ocp_mx_linear = None
    weights, why = mori_mega_moe._shared_expert_weights(unknown, HIDDEN, INTER)
    assert weights is None and why is not None and "down_proj" in why


class _FakeCall:
    """Writes `value` into `out`, like MegaMoeOp with an `out=` buffer."""

    def __init__(self, value: float):
        self.value = value
        self.max_tokens: list[int] = []

    def __call__(self, x, w, ids, *, expert_weights, out, max_tokens):
        self.max_tokens.append(max_tokens)
        return out.fill_(self.value)


class _FakeSharedMLP:
    def __init__(self):
        self.prequant = None
        self.calls = 0

    def set_prequant(self, src, qa):
        self.prequant = qa

    def __call__(self, x):
        self.calls += 1
        return torch.full_like(x, 2.0)


@pytest.mark.parametrize(
    ("num_tokens", "fused_expected"), [(1, True), (512, True), (513, False)]
)
def test_steps_up_to_the_small_path_run_the_fused_op(
    experts, num_tokens, fused_expected
):
    routed, fused = _FakeCall(1.0), _FakeCall(5.0)
    experts.weights = object()
    experts._runtime = lambda _: mori_mega_moe._Runtime(None, routed, fused)
    shared = _FakeSharedMLP()
    x = torch.zeros(num_tokens, HIDDEN, dtype=torch.bfloat16)
    ids = torch.zeros(num_tokens, TOP_K, dtype=torch.int32)
    w = torch.ones(num_tokens, TOP_K)

    out = experts(x, w, ids, shared, shared_prequant="prequant")

    if fused_expected:
        assert fused.max_tokens == [num_tokens] and not routed.max_tokens
        assert shared.calls == 0 and shared.prequant is None
        assert (out == 5.0).all()
    else:
        assert routed.max_tokens == [num_tokens] and not fused.max_tokens
        assert shared.calls == 1 and shared.prequant == "prequant"
        assert (out == 3.0).all()  # routed 1.0 + shared 2.0


def test_without_fused_op_every_step_runs_the_shared_mlp(experts):
    routed = _FakeCall(1.0)
    experts.weights = object()
    experts._runtime = lambda _: mori_mega_moe._Runtime(None, routed, None)
    shared = _FakeSharedMLP()
    x = torch.zeros(4, HIDDEN, dtype=torch.bfloat16)
    out = experts(x, torch.ones(4, TOP_K), torch.zeros(4, TOP_K), shared)
    assert routed.max_tokens == [4] and shared.calls == 1
    assert (out == 3.0).all()
