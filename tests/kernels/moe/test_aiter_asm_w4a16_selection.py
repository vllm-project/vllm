# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When DeepSeek-V4's MXFP4 experts run on aiter's `moe_w4a16`, with a stand-in for
that module: needs neither the device nor an aiter that has the kernels."""

import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm.config.load import LoadConfig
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
        shape = (hidden, topk, experts, act_limit)
        return shape == (7168, 6, 384, 10.0) and inter in (384, 768, 3072)

    module = SimpleNamespace(
        moe_w4a16_supports=supports, moe_w4a16_prepare=lambda *weights: True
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
