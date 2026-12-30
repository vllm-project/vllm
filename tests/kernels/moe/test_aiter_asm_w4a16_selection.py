# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When DeepSeek-V4's experts run on aiter's kernels, with stand-ins for its modules."""

import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import vllm.config
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config.load import LoadConfig
from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig
from vllm.model_executor.kernels.linear.mxfp8 import aiter as mxfp8_aiter
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    backend_to_kernel_cls,
    map_mxfp4_backend,
    select_deepseek_v4_mxfp4_moe_backend,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    FusedTopKBiasRouter,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsOrder,
)
from vllm.model_executor.model_loader.sharded_state_loader import ShardedStateLoader
from vllm.platforms import current_platform

MODULE, ENV = "aiter.ops.asm.moe_w4a16", "VLLM_ROCM_USE_AITER_MOE_W4A16_ASM"
ASM, DEFAULT = Mxfp4MoeBackend.AITER_ASM_MXFP4_BF16, Mxfp4MoeBackend.TRITON_UNFUSED
NO_PARALLEL = FusedMoEParallelConfig.make_no_parallel()


def _set_device(monkeypatch, name):
    def get_device_name(device_id=0):
        if isinstance(name, Exception):
            raise name
        return name

    monkeypatch.setattr(
        type(current_platform), "get_device_name", staticmethod(get_device_name)
    )


@pytest.fixture(autouse=True)
def mi300x(monkeypatch):
    def supports(hidden, inter, topk, experts, act_limit):
        inters = {7168: (384, 768, 3072), 5120: (2304,)}.get(hidden, ())
        return (topk, experts, act_limit) == (6, 384, 10.0) and inter in inters

    module = SimpleNamespace(
        moe_w4a16_supports=supports,
        moe_w4a16_prepare=lambda *weights: True,
        moe_w4a16_takes_logits=lambda hidden, inter, rows: inter == 2304 and rows <= 16,
        moe_w4a16_from_logits=lambda x, *args: args,
    )
    monkeypatch.setitem(sys.modules, MODULE, module)
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(type(current_platform), "is_rocm", lambda self: True)
    _set_device(monkeypatch, "AMD_Instinct_MI300X")
    for backend in (*map_mxfp4_backend("aiter"), ASM, DEFAULT):
        available = staticmethod(lambda on=backend in (ASM, DEFAULT): on)
        for cls in backend_to_kernel_cls(backend):
            monkeypatch.setattr(cls, "_supports_current_device", available)


def _selected(name="auto", **overrides):
    config = {
        "num_experts": 384,
        "experts_per_token": 6,
        "hidden_dim": 7168,
        "intermediate_size": 3072,
        "num_local_experts": 384,
        "num_logical_experts": 384,
        "moe_parallel_config": NO_PARALLEL,
        "activation": MoEActivation.SILU,
        "in_dtype": torch.bfloat16,
        "device": "cpu",
        "routing_method": RoutingMethodType.DeepseekV4,
        "swiglu_limit": 10.0,
        "moe_backend": name,
    }
    return select_deepseek_v4_mxfp4_moe_backend(FusedMoEConfig(**config | overrides))[0]


@pytest.mark.parametrize("env, expected", [(None, ASM), ("1", ASM), ("0", DEFAULT)])
def test_switch(monkeypatch, env, expected):
    if env is not None:
        monkeypatch.setenv(ENV, env)
    assert _selected() == expected
    assert _selected("aiter") == ASM


def test_v41_flash(monkeypatch):
    flash = {"hidden_dim": 5120, "intermediate_size": 2304}
    assert _selected(**flash) == ASM
    monkeypatch.setenv(ENV, "0")
    assert _selected(**flash) == DEFAULT


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_local_experts": 48},
        {"moe_parallel_config": replace(NO_PARALLEL, tp_size=8)},
        {"moe_parallel_config": replace(NO_PARALLEL, tp_size=4)},
    ],
)
def test_sharded_experts_are_opt_in(overrides):
    assert _selected(**overrides) == DEFAULT
    assert _selected("aiter", **overrides) == ASM


@pytest.mark.parametrize(
    "overrides",
    [
        {"hidden_dim": 5120},
        {"intermediate_size": 2304},
        {"experts_per_token": 8},
        {"swiglu_limit": None},
        {"moe_parallel_config": replace(NO_PARALLEL, enable_eplb=True)},
    ],
)
def test_unsupported_configs_stay_on_triton(overrides):
    assert _selected(**overrides) == DEFAULT
    with pytest.raises(ValueError):
        _selected("aiter", **overrides)


@pytest.mark.parametrize(
    "device",
    ["AMD_Instinct_MI325X", "AMD_Instinct_MI300X_HF", "", RuntimeError("amdsmi")],
)
def test_other_devices_are_opt_in(monkeypatch, device):
    _set_device(monkeypatch, device)
    assert _selected() == DEFAULT
    assert _selected("aiter") == ASM


def test_aiter_without_the_kernels(monkeypatch):
    monkeypatch.setitem(sys.modules, MODULE, None)
    assert _selected() == DEFAULT
    with pytest.raises(ValueError):
        _selected("aiter")


@pytest.mark.parametrize("converted", [True, False])
def test_converted_weights_do_not_load_again(monkeypatch, tmp_path, converted):
    monkeypatch.setattr(
        sys.modules[MODULE], "moe_w4a16_prepare", lambda *weights: converted
    )
    monkeypatch.setattr(
        ShardedStateLoader,
        "_render_default_pattern",
        staticmethod(lambda pattern=None, *, part: f"model-{part}.safetensors"),
    )

    def layer():
        module = torch.nn.Module()
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            value = torch.zeros(4, 4, dtype=torch.uint8)
            module.register_parameter(name, torch.nn.Parameter(value, False))
        return module

    saved = layer()
    weights = [p.data for p in saved.parameters()]
    prepare = backend_to_kernel_cls(ASM)[0].prepare_mxfp4_weights
    prepare(saved, *weights, None, None, None)
    ShardedStateLoader.save_model(saved, str(tmp_path))
    loader = ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    config = SimpleNamespace(model=str(tmp_path), model_weights=None, revision=None)
    if converted:
        with pytest.raises(KeyError, match="moe_w4a16_layout"):
            loader.load_weights(layer(), config)
    else:
        loader.load_weights(layer(), config)


EXPERTS = backend_to_kernel_cls(ASM)[0]


def _experts(inter=2304, local=384, ready=True):
    config = SimpleNamespace(
        intermediate_size_per_partition=inter, num_experts=384, num_local_experts=local
    )
    return SimpleNamespace(
        moe_config=config, moe_w4a16_ready=ready, w1_scale=None, w2_scale=None
    )


def _from_logits(experts=None, rows=16, dtype=torch.float32, router=(), attrs=()):
    kwargs = {"scoring_func": "sqrtsoftplus", "routed_scaling_factor": 1.5}
    bias = torch.zeros(384)
    router = FusedTopKBiasRouter(6, 384, bias, **kwargs | dict(router))
    for name, value in dict(attrs).items():
        setattr(router, name, value)
    x, logits = torch.zeros(rows, 5120), torch.zeros(rows, 384, dtype=dtype)
    return EXPERTS.apply_from_logits(
        experts or _experts(), x, None, None, logits, router
    )


def test_small_batches_leave_routing_to_the_kernel():
    assert _from_logits()[-1] == 1.5


@pytest.mark.parametrize(
    "case",
    [
        {"rows": 17},
        {"dtype": torch.bfloat16},
        {"experts": _experts(inter=3072)},
        {"experts": _experts(ready=False)},
        {"router": {"scoring_func": "sigmoid"}},
        {"router": {"renormalize": False}},
        {"router": {"hash_indices_table": torch.zeros(8, 6)}},
        {"router": {"num_fused_shared_experts": 1}},
        {"attrs": {"bias_vl": torch.zeros(384)}},
        {"attrs": {"capture_fn": print}},
        {"attrs": {"eplb_state": object()}},
        {"attrs": {"_routing_replay_out": torch.zeros(16, 6)}},
    ],
)
def test_other_routing_runs_before_the_kernel(case):
    assert _from_logits(**case) is None


def test_padding_rows_are_routed_before_the_kernel(monkeypatch):
    module = sys.modules[EXPERTS.__module__]
    mask = torch.zeros(16, dtype=torch.bool)
    monkeypatch.setattr(module, "get_moe_padding_mask", lambda rows: mask)
    assert _from_logits() is None


@pytest.mark.parametrize(
    "experts, tokens",
    [
        (_experts(), 4096),
        (_experts(inter=3072), 0),
        (_experts(local=48), 0),
        (_experts(ready=False), 0),
    ],
)
def test_shared_experts_stream_tokens(experts, tokens):
    assert EXPERTS.shared_experts_stream_tokens.fget(experts) == tokens


@pytest.mark.parametrize(
    "env, tokens, rows, overlapped",
    [
        (None, 0, 256, True),
        (None, 0, 257, False),
        (None, 4096, 4096, True),
        (None, 4096, 4097, False),
        ("128", 4096, 129, False),
    ],
)
def test_shared_experts_stream_threshold(monkeypatch, env, tokens, rows, overlapped):
    name = "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD"
    monkeypatch.delenv(name, raising=False)
    if env is not None:
        monkeypatch.setenv(name, env)
    monkeypatch.setattr(type(current_platform), "is_cuda_alike", lambda self: True)
    shared = SimpleNamespace(
        _disable_shared_experts_overlap=False,
        _mk_can_overlap_shared_experts=lambda: False,
        _stream_tokens=lambda: tokens,
        _stream=object(),
    )
    x = torch.zeros(rows, 1)
    order = SharedExperts._determine_shared_experts_order(shared, x)
    assert (order == SharedExpertsOrder.MULTI_STREAM_OVERLAPPED) == overlapped


LINEAR = mxfp8_aiter.AiterAsmMxfp8LinearKernel


@pytest.fixture
def gemm(monkeypatch):
    module = SimpleNamespace(
        gemm_w8a16_supports=lambda n, k: (n, k) in ((4608, 5120), (5120, 2304)),
        gemm_w8a16=lambda x, w, scale: x.new_full((x.shape[0], w.shape[0]), 7),
    )
    monkeypatch.setitem(sys.modules, "aiter.ops.asm.gemm_w8a16", module)
    monkeypatch.setattr(rocm_aiter_ops, "is_linear_enabled", lambda: True)
    monkeypatch.setattr(mxfp8_aiter, "_aiter_backend_forced", lambda: False)
    monkeypatch.setattr(mxfp8_aiter, "_monokernel_enabled", lambda: False)


def _linear(n=5120, k=2304):
    return LINEAR.can_implement(Mxfp8LinearLayerConfig(weight_shape=(n, k)))[0]


def test_shared_expert_linear_selection(monkeypatch, gemm):
    assert LINEAR.is_supported()[0]
    assert _linear() and _linear(4608, 5120) and not _linear(4608, 7168)
    _set_device(monkeypatch, "AMD_Instinct_MI325X")
    assert not _linear()
    monkeypatch.setattr(mxfp8_aiter, "_aiter_backend_forced", lambda: True)
    assert _linear()
    monkeypatch.setattr(mxfp8_aiter, "_monokernel_enabled", lambda: True)
    assert not _linear()


@pytest.mark.parametrize("sharding", [None, "data", "prefill_context", "tensor"])
def test_shared_expert_linear_needs_unsharded_experts(monkeypatch, gemm, sharding):
    sizes = {
        f"{name}_parallel_size": 2 if name == sharding else 1
        for name in ("data", "prefill_context", "tensor")
    }
    parallel = SimpleNamespace(**sizes)
    config = SimpleNamespace(parallel_config=parallel)
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    assert _linear() == (sharding is None)
    monkeypatch.setattr(mxfp8_aiter, "_aiter_backend_forced", lambda: True)
    assert _linear()


@pytest.mark.parametrize(
    "broken, converted",
    [(None, False), ("nan", True), ("row scale", True), ("large scale", True)],
)
def test_shared_expert_weights_out_of_range(gemm, broken, converted):
    n, k = 5120, 2304
    layer = torch.nn.Module()
    weight = torch.full((n, k), 0x38, dtype=torch.uint8)
    scale = torch.full((n, k // 32), 127, dtype=torch.uint8)
    if broken == "nan":
        weight[-1, -1] = 0xFF
    elif broken == "row scale":
        scale[1, 0] = 126
    elif broken == "large scale":
        scale[:32, 0] = 135
    weight = weight.view(torch.float8_e4m3fn)
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
    kernel = LINEAR(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    kernel.process_weights_after_loading(layer)
    assert (layer.weight.dtype == torch.bfloat16) == converted
    x = torch.zeros(2, 3, k, dtype=torch.bfloat16)
    out = kernel.apply_weights(layer, x)
    assert out.shape == (2, 3, n) and (out[..., :-1] == (0 if converted else 7)).all()
