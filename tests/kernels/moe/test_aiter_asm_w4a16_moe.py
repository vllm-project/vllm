# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from dataclasses import replace

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig
from vllm.model_executor.kernels.linear.mxfp8.aiter import AiterAsmMxfp8LinearKernel
from vllm.model_executor.kernels.linear.mxfp8.emulation import (
    EmulationMxfp8LinearKernel,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    backend_to_kernel_cls,
    convert_weight_to_mxfp4_moe_kernel_format,
    make_mxfp4_moe_kernel,
    make_mxfp4_moe_quant_config,
    select_deepseek_v4_mxfp4_moe_backend,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    FusedTopKBiasRouter,
)
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

moe_w4a16 = pytest.importorskip("aiter.ops.asm.moe_w4a16")

HIDDEN, TOPK, EXPERTS, LIMIT = 7168, 6, 384, 10.0
ASM, DEFAULT = Mxfp4MoeBackend.AITER_ASM_MXFP4_BF16, Mxfp4MoeBackend.TRITON_UNFUSED

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not moe_w4a16.moe_w4a16_supports(HIDDEN, 384, TOPK, EXPERTS, LIMIT),
    reason="aiter's moe_w4a16 needs an MI300X",
)


def _config(inter: int, experts: int = EXPERTS, **overrides) -> FusedMoEConfig:
    config = FusedMoEConfig(
        num_experts=EXPERTS,
        experts_per_token=TOPK,
        hidden_dim=HIDDEN,
        intermediate_size=inter,
        num_local_experts=experts,
        num_logical_experts=EXPERTS,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.DeepseekV4,
        swiglu_limit=LIMIT,
    )
    return replace(config, **overrides)


def _selected(config: FusedMoEConfig, name: str) -> Mxfp4MoeBackend | None:
    try:
        backend, _ = select_deepseek_v4_mxfp4_moe_backend(
            replace(config, moe_backend=name)
        )
    except ValueError:
        return None
    return backend


@pytest.mark.parametrize(
    "overrides, supported",
    [
        ({}, True),
        ({"hidden_dim": 5120}, False),
        ({"swiglu_limit": None}, False),
        ({"is_lora_enabled": True}, False),
        (
            {
                "moe_parallel_config": replace(
                    FusedMoEParallelConfig.make_no_parallel(), enable_eplb=True
                )
            },
            False,
        ),
    ],
)
def test_selected_on_request_for_deepseek_v4_pro_only(overrides, supported):
    config = _config(384, **overrides)
    assert (_selected(config, "aiter") == ASM) == supported


def _weights(experts: int, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    kw = {"dtype": torch.uint8, "device": "cuda"}
    codes = torch.randint(0, 256, (experts, rows, cols // 2), **kw)
    return codes, torch.randint(118, 124, (experts, rows, cols // 32), **kw)


def _experts(backend: Mxfp4MoeBackend, config: FusedMoEConfig, weights):
    layer = torch.nn.Module()
    for name, value in zip(("w13", "w13_scale", "w2", "w2_scale"), weights):
        name = name.replace("_", "_weight_") if "_" in name else f"{name}_weight"
        layer.register_parameter(name, torch.nn.Parameter(value.clone(), False))
    experts_cls = backend_to_kernel_cls(backend)[0]
    w13, w2, w13_scale, w2_scale, *_ = convert_weight_to_mxfp4_moe_kernel_format(
        backend,
        experts_cls,
        layer,
        layer.w13_weight.data,
        layer.w2_weight.data,
        layer.w13_weight_scale.data,
        layer.w2_weight_scale.data,
    )
    kernel = make_mxfp4_moe_kernel(
        make_mxfp4_moe_quant_config(backend, w13_scale, w2_scale, swiglu_limit=LIMIT),
        config,
        experts_cls,
        backend,
    )
    kernel.fused_experts.process_weights_after_loading(layer)

    def apply(hidden_states, topk_weights, topk_ids, expert_map=None):
        return kernel.apply(
            hidden_states=hidden_states,
            w1=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=config.activation,
            global_num_experts=EXPERTS,
            expert_map=expert_map,
            apply_router_weight_on_input=False,
        ).clone()

    apply.args = (kernel.fused_experts, w13, w2)
    return apply


def _inputs(tokens: int):
    hidden_states = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    weights, ids = torch.rand(tokens, EXPERTS, device="cuda").topk(TOPK, dim=-1)
    return hidden_states / 4, weights, ids.int()


@pytest.fixture(autouse=True)
def _vllm_config():
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    torch.manual_seed(0)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLLM_ROCM_USE_AITER", "1")
        rocm_aiter_ops.refresh_env_variables()
        with set_current_vllm_config(VllmConfig()):
            yield
    rocm_aiter_ops.refresh_env_variables()


def _sum_by_slot(apply, hidden_states, weights, ids, expert_map):
    """One slot per call, because `index_add_` adds a token's experts in any order."""
    slots = torch.arange(TOPK, device="cuda")
    out = torch.zeros(hidden_states.shape, device="cuda")
    for slot in slots:
        one = ids.masked_fill(slots != slot, -1)
        out += apply(hidden_states, weights, one, expert_map)
    return out.bfloat16()


def _assert_equal_up_to_sum_order(got, want):
    assert (got != want).count_nonzero() <= 4


@pytest.mark.parametrize("inter, experts", [(384, 384), (768, 96), (3072, 48)])
@torch.inference_mode()
def test_output_equals_the_default_experts(inter: int, experts: int):
    config = _config(inter, experts)
    weights = (*_weights(experts, 2 * inter, HIDDEN), *_weights(experts, HIDDEN, inter))
    default, asm = (_experts(b, config, weights) for b in (DEFAULT, ASM))
    expert_map = None
    if experts != EXPERTS:
        expert_map = torch.full((EXPERTS,), -1, dtype=torch.int32, device="cuda")
        expert_map[experts : 2 * experts] = torch.arange(experts, device="cuda").int()
    for tokens in (1, 7, 128, 1024, 2048):
        args = _inputs(tokens)
        args[2][tokens // 2 + 1 :: 5] = -1
        want = _sum_by_slot(default, *args, expert_map)
        assert torch.equal(_sum_by_slot(asm, *args, expert_map), want), tokens
        _assert_equal_up_to_sum_order(asm(*args, expert_map), want)
    args = _inputs(16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = asm(*args, expert_map)
    for static, value in zip(args, _inputs(16)):
        static.copy_(value)
    graph.replay()
    _assert_equal_up_to_sum_order(out, _sum_by_slot(default, *args, expert_map))


def _one_hot(experts: int, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    codes = torch.zeros(experts, rows, cols // 2, dtype=torch.uint8, device="cuda")
    i = torch.arange(min(rows, cols), device="cuda")
    codes[:, i, i // 2] = (2 << (4 * (i % 2))).to(torch.uint8)
    return codes, torch.full_like(codes[:, :, : cols // 32], 127)


@torch.inference_mode()
def test_activation_over_every_finite_bf16_gate():
    config = _config(3072, 48)
    weights = (*_one_hot(48, 6144, HIDDEN), *_one_hot(48, HIDDEN, 3072))
    default, asm = (_experts(b, config, weights) for b in (DEFAULT, ASM))
    bits = torch.arange(65536, device="cuda")
    finite = bits[(bits & 0x7F80) != 0x7F80].to(torch.int16)
    tokens = 4096
    hidden_states = finite[
        torch.randint(0, finite.numel(), (tokens, HIDDEN), device="cuda")
    ]
    gates = torch.arange(tokens * 3072, device="cuda") % finite.numel()
    hidden_states[:, :3072] = finite[gates].view(tokens, 3072)
    ids = torch.full((tokens, TOPK), -1, dtype=torch.int32, device="cuda")
    ids[:, 0] = torch.arange(tokens, device="cuda") % 48
    expert_map = torch.arange(EXPERTS, dtype=torch.int32, device="cuda")
    expert_map[48:] = -1
    args = (hidden_states.view(torch.bfloat16), torch.ones(tokens, TOPK).cuda(), ids)
    out = asm(*args, expert_map)
    assert out[:, :3072].count_nonzero() > out[:, :3072].numel() // 4
    assert torch.equal(out, default(*args, expert_map))


@pytest.mark.parametrize(
    "scale, requested, backend",
    [(2, "auto", ASM), (1, "auto", DEFAULT), (1, "aiter", ASM)],
)
@torch.inference_mode()
def test_layer_the_kernel_cannot_hold(scale, requested, backend):
    config = _config(3072, 48, moe_backend="aiter")
    weights = (*_weights(48, 6144, HIDDEN), *_weights(48, HIDDEN, 3072))
    weights[1][3, 5, 7] = scale
    method, layer = Mxfp4MoEMethod(config), torch.nn.Module()
    method.num_experts, method.intermediate_size, method.hidden_size = 48, 3072, HIDDEN
    expert_map = torch.full((EXPERTS,), -1, dtype=torch.int32, device="cuda")
    expert_map[:48] = torch.arange(48, device="cuda").int()
    layer.activation, layer.swiglu_limit = MoEActivation.SILU, LIMIT
    layer.global_num_experts, layer.expert_map = EXPERTS, expert_map
    layer.apply_router_weight_on_input = False
    layer._expert_routing_tables = lambda: None
    for name, value in zip(("w13", "w13_scale", "w2", "w2_scale"), weights):
        name = name.replace("_", "_weight_") if "_" in name else f"{name}_weight"
        layer.register_parameter(name, torch.nn.Parameter(value.clone(), False))
    assert method.mxfp4_backend == ASM
    method.moe.moe_backend = requested
    method.process_weights_after_loading(layer)
    experts = method.moe_kernel.fused_experts
    assert method.mxfp4_backend == backend
    assert type(experts) is backend_to_kernel_cls(backend)[0]
    assert ("moe_w4a16_layout" in layer.state_dict()) == (scale == 2)
    if requested == "aiter":
        assert not experts.moe_w4a16_ready
        return

    def apply(hidden_states, topk_weights, ids, _):
        return method.apply(layer, hidden_states, topk_weights, ids, None, None)

    args = (*_inputs(64), expert_map)
    want = _sum_by_slot(_experts(DEFAULT, config, weights), *args)
    _assert_equal_up_to_sum_order(_sum_by_slot(apply, *args), want)


@torch.inference_mode()
def test_scales_outside_the_kernel_range():
    w13, w13_scale, w2, w2_scale = (
        *_weights(48, 6144, HIDDEN),
        *_weights(48, HIDDEN, 3072),
    )
    w13_scale[3, 5, 7] = 1
    expert_map = torch.full((EXPERTS,), -1, dtype=torch.int32, device="cuda")
    expert_map[:48] = torch.arange(48, device="cuda").int()
    config, weights = _config(3072, 48), (w13, w13_scale, w2, w2_scale)
    args = _inputs(64)
    want = _experts(DEFAULT, config, weights)(*args, expert_map).float()
    got = _experts(ASM, config, weights)(*args, expert_map).float()
    assert (got - want).norm() < 5e-3 * want.norm()


@torch.inference_mode()
def test_deepseek_v41_flash_experts(monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "HIDDEN", 5120)
    config = _config(2304)
    assert _selected(config, "auto") == ASM
    weights = (*_weights(384, 4608, 5120), *_weights(384, 5120, 2304))
    default, asm = (_experts(b, config, weights) for b in (DEFAULT, ASM))
    for tokens in (1, 7, 16, 128, 1024, 2048):
        args = _inputs(tokens)
        _assert_equal_up_to_sum_order(asm(*args), default(*args))
    router = FusedTopKBiasRouter(
        TOPK,
        EXPERTS,
        torch.randn(EXPERTS, device="cuda") / 8,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
    )
    experts, w13, w2 = asm.args
    for tokens in (1, 7, 16):
        x, logits = _inputs(tokens)[0], torch.randn(tokens, EXPERTS, device="cuda")
        routed = router.select_experts(x, logits, topk_indices_dtype=torch.int32)
        want = asm(x, *routed)
        assert torch.equal(experts.apply_from_logits(x, w13, w2, logits, router), want)
    logits = torch.randn(17, EXPERTS, device="cuda")
    assert experts.apply_from_logits(_inputs(17)[0], w13, w2, logits, router) is None


@pytest.mark.parametrize("n, k", [(4608, 5120), (5120, 2304)])
@torch.inference_mode()
def test_deepseek_v41_flash_shared_expert_linears(n: int, k: int):
    config = Mxfp8LinearLayerConfig(weight_shape=(n, k))
    assert AiterAsmMxfp8LinearKernel.can_implement(config)[0]
    kw = {"dtype": torch.uint8, "device": "cuda"}
    sign = torch.randint(0, 2, (n, k), **kw) * 128
    weight = (torch.randint(0, 127, (n, k), **kw) + sign).view(torch.float8_e4m3fn)
    scale = torch.randint(118, 124, (n // 32, k // 32), **kw).repeat_interleave(32, 0)
    outs = []
    for cls in (EmulationMxfp8LinearKernel, AiterAsmMxfp8LinearKernel):
        torch.manual_seed(0)
        kernel, layer = cls(config), torch.nn.Module()
        layer.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(scale.clone(), requires_grad=False)
        kernel.process_weights_after_loading(layer)
        dtype = torch.bfloat16
        rows = (1, 7, 64, 256, 768, 1024, 1500, 4096)
        xs = [torch.randn(m, k, dtype=dtype, device="cuda") for m in rows]
        outs.append([kernel.apply_weights(layer, x) for x in xs])
    assert layer.weight.element_size() == 1
    for want, got in zip(*outs):
        assert torch.equal(got, want), len(got)
