# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.kernels.allclose_default import get_default_atol, get_default_rtol
from vllm._cpu_ops import (
    cpu_fused_moe,
    cpu_fused_moe_int8,
    cpu_prepack_moe_weight,
    cpu_prepack_moe_weight_int8,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
    biased_moe_quant_config,
    int8_w8a8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
    ArmCPUUnquantizedExperts,
    CPUExpertsInt4,
    CPUExpertsInt8,
    CPUUnquantizedExperts,
    PowerCPUUnquantizedExperts,
    X86CPUUnquantizedExperts,
    ZenCPUExpertsInt8,
)
from vllm.model_executor.layers.fused_moe.router.cpu_router import (
    _softmax_topk,
    select_experts,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kInt8DynamicTokenSym,
    kInt8StaticChannelSym,
)
from vllm.platforms import CpuArchEnum, current_platform
from vllm.utils.torch_utils import set_random_seed

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

EXPERT_NUM = [
    8,
]
HIDDEN_DIM = [128, 2880]
INTERMEDIATE_DIM = [128, 2880]
BATCH_SIZE = [1, 64, 256]
ACT = [
    MoEActivation.SILU,
    MoEActivation.SWIGLUOAI,
    MoEActivation.GELU,
    MoEActivation.GELU_TANH,
]
USE_BIAS = [False, True]
ISA = ["vec"]
if current_platform.get_cpu_architecture() == CpuArchEnum.ARM:
    ISA.append("neon")
if torch.cpu._is_amx_tile_supported():
    ISA.append("amx")
if current_platform.get_cpu_architecture() == CpuArchEnum.POWERPC:
    ISA.append("vsx")

DTYPE = [torch.bfloat16]


def _ref_moe_activation(
    input: torch.Tensor,
    activation: MoEActivation,
) -> torch.Tensor:
    if activation == MoEActivation.SWIGLUOAI:
        gate = input[..., ::2].clamp(max=7.0)
        up = input[..., 1::2].clamp(min=-7.0, max=7.0)
        glu = gate * torch.sigmoid(gate * 1.702)
        return (up + 1) * glu

    d = input.shape[-1] // 2
    gate, up = input[..., :d], input[..., d:]
    if activation == MoEActivation.SILU:
        return torch.nn.functional.silu(gate) * up
    if activation == MoEActivation.GELU:
        return torch.nn.functional.gelu(gate, approximate="none") * up
    if activation == MoEActivation.GELU_TANH:
        return torch.nn.functional.gelu(gate, approximate="tanh") * up
    raise ValueError(f"Unsupported activation: {activation}")


def ref_fused_moe(
    input: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: MoEActivation,
) -> torch.Tensor:
    len_experts = w13.size(0)

    cnts = topk_ids.new_zeros((topk_ids.shape[0], len_experts))
    cnts.scatter_(1, topk_ids.to(torch.int64), 1)
    tokens_per_expert = cnts.sum(dim=0)
    idxs = topk_ids.view(-1).argsort()

    sorted_tokens = input[idxs // topk_ids.shape[1]]
    tokens_per_expert = tokens_per_expert.cpu().numpy()

    outputs = []
    start_idx = 0

    for i, num_tokens in enumerate(tokens_per_expert):
        end_idx = start_idx + num_tokens
        if num_tokens == 0:
            continue
        tokens_for_this_expert = sorted_tokens[start_idx:end_idx].float()
        curr_w13 = w13[i].float()
        curr_w2 = w2[i].float()

        curr_w13_bias = None
        if w13_bias is not None:
            curr_w13_bias = w13_bias[i].float()

        curr_w2_bias = None
        if w2_bias is not None:
            curr_w2_bias = w2_bias[i].float()

        gate_up = torch.nn.functional.linear(
            tokens_for_this_expert, curr_w13, curr_w13_bias
        )
        # Note: to simulate the kernel implementation
        gate_up = _ref_moe_activation(gate_up, activation)
        gate_up = gate_up.to(dtype=input.dtype).float()
        expert_out = torch.nn.functional.linear(gate_up, curr_w2, curr_w2_bias)

        outputs.append(expert_out)
        start_idx = end_idx

    outs = torch.cat(outputs, dim=0) if len(outputs) else sorted_tokens.new_empty(0)
    new_x = torch.empty_like(outs)

    new_x[idxs] = outs
    final_out = (
        new_x.view(*topk_ids.shape, -1)
        .mul_(topk_weights.unsqueeze(dim=-1))
        .sum(dim=1)
        .type(input.dtype)
    )
    return final_out


def quantize_per_channel(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetrically quantize each weight output channel."""
    weight_fp32 = weight.float()
    scale = weight_fp32.abs().amax(dim=-1).clamp_min(1e-12) / 127.0
    quantized = (
        (weight_fp32 / scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    )
    return quantized, scale


def quantize_per_token(
    input: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetrically quantize each input token."""
    input_fp32 = input.float()
    scale = input_fp32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7) / 127.0
    quantized = (input_fp32 / scale).round().clamp(-127, 127).to(torch.int8)
    return quantized, scale


def ref_fused_moe_int8(
    input: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w13_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: MoEActivation,
) -> torch.Tensor:
    """Reference the two dynamically quantized INT8 GEMMs."""
    input_int8, input_scale = quantize_per_token(input)
    expert_num = w13.size(0)

    counts = topk_ids.new_zeros((topk_ids.size(0), expert_num))
    counts.scatter_(1, topk_ids.to(torch.int64), 1)
    tokens_per_expert = counts.sum(dim=0).tolist()
    sorted_route_ids = topk_ids.view(-1).argsort()
    sorted_token_ids = sorted_route_ids // topk_ids.size(1)

    outputs = []
    start_idx = 0
    for expert_idx, token_count in enumerate(tokens_per_expert):
        end_idx = start_idx + token_count
        if token_count == 0:
            continue

        token_ids = sorted_token_ids[start_idx:end_idx]
        gate_up = torch.matmul(
            input_int8[token_ids].float(),
            w13[expert_idx].float().T,
        )
        gate_up *= input_scale[token_ids] * w13_scale[expert_idx]
        if w13_bias is not None:
            gate_up += w13_bias[expert_idx].float()

        intermediate = _ref_moe_activation(gate_up, activation).to(input.dtype)
        intermediate_int8, intermediate_scale = quantize_per_token(intermediate)
        output = torch.matmul(
            intermediate_int8.float(),
            w2[expert_idx].float().T,
        )
        output *= intermediate_scale * w2_scale[expert_idx]
        if w2_bias is not None:
            output += w2_bias[expert_idx].float()

        outputs.append(output)
        start_idx = end_idx

    sorted_output = torch.cat(outputs, dim=0)
    routed_output = torch.empty_like(sorted_output)
    routed_output[sorted_route_ids] = sorted_output
    return (
        routed_output.view(*topk_ids.shape, -1)
        .mul_(topk_weights.unsqueeze(-1))
        .sum(dim=1)
        .to(input.dtype)
    )


@pytest.mark.parametrize("batch_size", BATCH_SIZE)
@pytest.mark.parametrize("expert_num", EXPERT_NUM)
@pytest.mark.parametrize("hidden_size", HIDDEN_DIM)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_DIM)
@pytest.mark.parametrize("use_bias", USE_BIAS)
@pytest.mark.parametrize("dtype", DTYPE)
@pytest.mark.parametrize("act", ACT)
@pytest.mark.parametrize("isa", ISA)
def test_cpu_fused_moe(
    default_vllm_config,
    batch_size: int,
    expert_num: int,
    hidden_size: int,
    intermediate_size: int,
    use_bias: bool,
    dtype: torch.dtype,
    act: MoEActivation,
    isa: str,
):
    set_random_seed(0)

    topk_num = max(expert_num // 2, 1)
    up_dim = 2 * intermediate_size

    input = torch.randn((batch_size, hidden_size), dtype=dtype) / (
        0.5 * hidden_size**0.5
    )
    w13 = torch.randn((expert_num, up_dim, hidden_size), dtype=dtype) / (
        0.5 * hidden_size**0.5
    )
    w2 = torch.randn((expert_num, hidden_size, intermediate_size), dtype=dtype) / (
        0.5 * intermediate_size**0.5
    )
    router_logits = torch.randn((batch_size, expert_num), dtype=dtype)
    w13_bias = None
    w2_bias = None
    if use_bias:
        w13_bias = torch.randn((expert_num, up_dim), dtype=dtype) / (0.5 * up_dim**0.5)
        w2_bias = torch.randn((expert_num, hidden_size), dtype=dtype) / (
            0.5 * hidden_size**0.5
        )
    score = torch.softmax(router_logits, dim=-1, dtype=torch.float32)
    topk_weight, topk_ids = torch.topk(score, topk_num)
    topk_ids = topk_ids.to(torch.int32)

    ref_output = ref_fused_moe(
        input,
        w13,
        w2,
        w13_bias,
        w2_bias,
        topk_weight,
        topk_ids,
        act,
    )

    packed_w13 = cpu_prepack_moe_weight(w13, isa)
    packed_w2 = cpu_prepack_moe_weight(w2, isa)
    output = torch.empty_like(input)
    cpu_fused_moe(
        output,
        input,
        packed_w13,
        packed_w2,
        w13_bias,
        w2_bias,
        topk_weight,
        topk_ids,
        act.value,
        isa,
    )

    atol, rtol = get_default_atol(output), get_default_rtol(output)
    (
        torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol),
        f"{torch.max(torch.abs(output - ref_output))}",
    )


@pytest.mark.skipif(
    current_platform.get_cpu_architecture()
    not in (CpuArchEnum.ARM, CpuArchEnum.POWERPC),
    reason="Requires Arm or POWER CPU",
)
@pytest.mark.parametrize("batch_size", BATCH_SIZE)
@pytest.mark.parametrize("expert_num", EXPERT_NUM)
@pytest.mark.parametrize("hidden_size", HIDDEN_DIM)
@pytest.mark.parametrize("intermediate_size", INTERMEDIATE_DIM)
@pytest.mark.parametrize("use_bias", USE_BIAS)
@pytest.mark.parametrize(
    "dtype",
    (
        [torch.float32, torch.float16, torch.bfloat16]
        if current_platform.get_cpu_architecture() == CpuArchEnum.ARM
        else [torch.float32, torch.bfloat16]
    ),
)
@pytest.mark.parametrize("act", ACT)
@pytest.mark.parametrize(
    "isa",
    ["neon"] if current_platform.get_cpu_architecture() == CpuArchEnum.ARM else ["vsx"],
)
def test_cpu_fused_moe_int8(
    batch_size: int,
    expert_num: int,
    hidden_size: int,
    intermediate_size: int,
    use_bias: bool,
    dtype: torch.dtype,
    act: MoEActivation,
    isa: str,
):
    set_random_seed(0)
    topk_num = max(expert_num // 2, 1)
    up_dim = 2 * intermediate_size

    input = torch.randn((batch_size, hidden_size), dtype=dtype) / (
        0.5 * hidden_size**0.5
    )
    w13_fp = torch.randn((expert_num, up_dim, hidden_size), dtype=dtype) / (
        0.5 * hidden_size**0.5
    )
    w2_fp = torch.randn((expert_num, hidden_size, intermediate_size), dtype=dtype) / (
        0.5 * intermediate_size**0.5
    )
    w13, w13_scale = quantize_per_channel(w13_fp)
    w2, w2_scale = quantize_per_channel(w2_fp)

    w13_bias = None
    w2_bias = None
    if use_bias:
        w13_bias = torch.randn((expert_num, up_dim), dtype=dtype) / (0.5 * up_dim**0.5)
        w2_bias = torch.randn((expert_num, hidden_size), dtype=dtype) / (
            0.5 * hidden_size**0.5
        )

    router_logits = torch.randn((batch_size, expert_num), dtype=dtype)
    score = torch.softmax(router_logits, dim=-1, dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(score, topk_num)
    topk_ids = topk_ids.to(torch.int32)

    ref_output = ref_fused_moe_int8(
        input,
        w13,
        w2,
        w13_scale,
        w2_scale,
        w13_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        act,
    )
    packed_w13 = cpu_prepack_moe_weight_int8(w13, isa)
    packed_w2 = cpu_prepack_moe_weight_int8(w2, isa)
    output = torch.empty_like(input)
    cpu_fused_moe_int8(
        output,
        input,
        packed_w13,
        packed_w2,
        w13_scale,
        w2_scale,
        w13_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        act.value,
        isa,
    )

    atol = rtol = 1e-1 if isa == "vsx" else 2e-2
    torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol)


# moe_intermediate_size not a multiple of 32, e.g. what tensor-parallel
# sharding of moe_intermediate_size=704 at tp=4 produces (704 // 4 == 176).
UNALIGNED_INTERMEDIATE_DIM = 176


class _StubMoELayer(torch.nn.Module):
    """Minimal stand-in for the real MoE layer module, exposing just what
    the unquantized CPU experts read/replace (w13_weight, w2_weight, the
    router configuration, and optionally w13_bias/w2_bias)."""

    def __init__(
        self,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        activation: MoEActivation,
        w13_bias: torch.Tensor | None = None,
        w2_bias: torch.Tensor | None = None,
    ):
        super().__init__()
        self.w13_weight = torch.nn.Parameter(w13_weight, requires_grad=False)
        self.w2_weight = torch.nn.Parameter(w2_weight, requires_grad=False)
        self.activation = activation
        if w13_bias is not None:
            self.w13_bias = torch.nn.Parameter(w13_bias, requires_grad=False)
        if w2_bias is not None:
            self.w2_bias = torch.nn.Parameter(w2_bias, requires_grad=False)
        self.use_grouped_topk = False
        self.renormalize = False
        self.scoring_func = "softmax"
        self.custom_routing_function = None


def _make_moe_config(
    expert_num: int,
    hidden_size: int,
    intermediate_size: int,
    topk_num: int,
    dtype: torch.dtype,
    act: MoEActivation,
    has_bias: bool = False,
) -> FusedMoEConfig:
    return FusedMoEConfig(
        num_experts=expert_num,
        experts_per_token=topk_num,
        hidden_dim=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=expert_num,
        num_logical_experts=expert_num,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=act,
        in_dtype=dtype,
        device="cpu",
        routing_method=RoutingMethodType.Default,
        has_bias=has_bias,
    )


@pytest.mark.parametrize(
    ("hidden_size", "intermediate_size", "act", "expected"),
    [
        (128, 128, MoEActivation.SILU, True),
        # Hidden size is not 32-aligned.
        (112, 128, MoEActivation.SILU, False),
        (128, 176, MoEActivation.SILU, True),
        # SwiGLUOAI's interleaved gate/up layout cannot be padded.
        (128, 176, MoEActivation.SWIGLUOAI, False),
    ],
)
def test_cpu_vec_fused_moe_shape_support(
    hidden_size: int,
    intermediate_size: int,
    act: MoEActivation,
    expected: bool,
):
    moe_config = _make_moe_config(
        expert_num=8,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        topk_num=4,
        dtype=torch.bfloat16,
        act=act,
    )
    supported, _ = CPUUnquantizedExperts.is_supported_config(
        CPUUnquantizedExperts,
        moe_config,
        None,
        None,
        mk.FusedMoEActivationFormat.Standard,
    )
    assert supported is expected


@pytest.mark.parametrize("expert_num", EXPERT_NUM)
@pytest.mark.parametrize("hidden_size", HIDDEN_DIM)
@pytest.mark.parametrize("use_bias", USE_BIAS)
@pytest.mark.parametrize("dtype", DTYPE)
@pytest.mark.parametrize("isa", ISA)
@pytest.mark.parametrize(
    "act",
    [MoEActivation.SILU, MoEActivation.GELU, MoEActivation.GELU_TANH],
)
def test_cpu_fused_moe_unaligned_intermediate_size(
    default_vllm_config,
    expert_num: int,
    hidden_size: int,
    use_bias: bool,
    dtype: torch.dtype,
    isa: str,
    act: MoEActivation,
):
    """CPU kernels handle unaligned intermediate sizes by zero-padding the
    weights before prepacking."""
    set_random_seed(0)
    batch_size = 64
    intermediate_size = UNALIGNED_INTERMEDIATE_DIM
    topk_num = max(expert_num // 2, 1)
    up_dim = 2 * intermediate_size

    input = torch.randn((batch_size, hidden_size), dtype=dtype) / (
        0.5 * hidden_size**0.5
    )
    w13 = torch.randn((expert_num, up_dim, hidden_size), dtype=dtype) / (
        0.5 * hidden_size**0.5
    )
    w2 = torch.randn((expert_num, hidden_size, intermediate_size), dtype=dtype) / (
        0.5 * intermediate_size**0.5
    )
    router_logits = torch.randn((batch_size, expert_num), dtype=dtype)
    w13_bias = None
    w2_bias = None
    if use_bias:
        w13_bias = torch.randn((expert_num, up_dim), dtype=dtype) / (0.5 * up_dim**0.5)
        w2_bias = torch.randn((expert_num, hidden_size), dtype=dtype) / (
            0.5 * hidden_size**0.5
        )
    # Route with the same helper the router uses internally, so the
    # reference only differs from the kernel in how the experts are
    # evaluated.
    topk_weight, topk_ids = _softmax_topk(router_logits, topk_num, False)

    ref_output = ref_fused_moe(
        input, w13, w2, w13_bias, w2_bias, topk_weight, topk_ids, act
    )

    layer = _StubMoELayer(
        w13.clone(),
        w2.clone(),
        act,
        w13_bias.clone() if w13_bias is not None else None,
        w2_bias.clone() if w2_bias is not None else None,
    )

    moe_config = _make_moe_config(
        expert_num, hidden_size, intermediate_size, topk_num, dtype, act, use_bias
    )
    experts_cls = {
        "vec": CPUUnquantizedExperts,
        "amx": X86CPUUnquantizedExperts,
        "neon": ArmCPUUnquantizedExperts,
        "vsx": PowerCPUUnquantizedExperts,
    }[isa]
    supported, reason = experts_cls.is_supported_config(
        experts_cls,
        moe_config,
        None,
        None,
        mk.FusedMoEActivationFormat.Standard,
    )
    assert supported, (
        f"expected the padded intermediate size to be supported, got {reason}"
    )

    # Mirror UnquantizedFusedMoEMethod._setup_kernel: the quant config is
    # built from the layer first, then the experts shuffle the layer into the
    # kernel's runtime format.
    quant_config = (
        biased_moe_quant_config(layer.w13_bias, layer.w2_bias)
        if use_bias
        else FusedMoEQuantConfig.make()
    )
    experts = experts_cls(moe_config, quant_config)
    assert experts.isa == isa
    experts.process_weights_after_loading(layer)

    output = torch.empty_like(input)
    experts.apply(
        output=output,
        hidden_states=input,
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        topk_weights=topk_weight,
        topk_ids=topk_ids,
        activation=act,
        global_num_experts=expert_num,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=torch.empty(0),
        workspace2=torch.empty(0),
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )

    atol, rtol = get_default_atol(output), get_default_rtol(output)
    torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol)


@pytest.mark.skipif(
    current_platform.get_cpu_architecture() != CpuArchEnum.X86
    or not torch.cpu._is_amx_tile_supported(),
    reason="CPUExpertsInt8 requires x86 AMX",
)
@pytest.mark.parametrize("act", [MoEActivation.SILU, MoEActivation.GELU_TANH])
def test_cpu_experts_int8_unaligned_intermediate_size(
    default_vllm_config, act: MoEActivation
):
    """INT8 experts zero-pad the intermediate dim (weights and w13 scale)
    before prepacking."""
    set_random_seed(0)
    dtype = torch.bfloat16
    expert_num, hidden_size, batch_size = 8, 128, 64
    intermediate_size = UNALIGNED_INTERMEDIATE_DIM
    topk_num = expert_num // 2

    input = torch.randn((batch_size, hidden_size), dtype=dtype) / (
        0.5 * hidden_size**0.5
    )
    w13, w13_scale = quantize_per_channel(
        torch.randn((expert_num, 2 * intermediate_size, hidden_size), dtype=dtype)
        / (0.5 * hidden_size**0.5)
    )
    w2, w2_scale = quantize_per_channel(
        torch.randn((expert_num, hidden_size, intermediate_size), dtype=dtype)
        / (0.5 * intermediate_size**0.5)
    )
    router_logits = torch.randn((batch_size, expert_num), dtype=dtype)
    topk_weight, topk_ids = _softmax_topk(router_logits, topk_num, False)

    ref_output = ref_fused_moe_int8(
        input, w13, w2, w13_scale, w2_scale, None, None, topk_weight, topk_ids, act
    )

    # The compressed-tensors method stores the per-channel scales as [E, N, 1].
    layer = _StubMoELayer(w13.clone(), w2.clone(), act)
    layer.w13_weight_scale = torch.nn.Parameter(
        w13_scale.unsqueeze(-1).clone(), requires_grad=False
    )
    layer.w2_weight_scale = torch.nn.Parameter(
        w2_scale.unsqueeze(-1).clone(), requires_grad=False
    )

    moe_config = _make_moe_config(
        expert_num, hidden_size, intermediate_size, topk_num, dtype, act
    )
    supported, reason = CPUExpertsInt8.is_supported_config(
        CPUExpertsInt8,
        moe_config,
        kInt8StaticChannelSym,
        kInt8DynamicTokenSym,
        mk.FusedMoEActivationFormat.Standard,
    )
    assert supported, (
        f"expected the padded intermediate size to be supported, got {reason}"
    )

    # Mirror the quantization method: the quant config holds the scale
    # Parameters before the experts pad and prepack the layer.
    quant_config = int8_w8a8_moe_quant_config(
        w1_scale=layer.w13_weight_scale,
        w2_scale=layer.w2_weight_scale,
        a1_scale=None,
        a2_scale=None,
        per_act_token_quant=True,
        per_out_ch_quant=True,
    )
    experts = CPUExpertsInt8(moe_config, quant_config)
    experts.process_weights_after_loading(layer)

    output = torch.empty_like(input)
    experts.apply(
        output=output,
        hidden_states=input,
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        topk_weights=topk_weight,
        topk_ids=topk_ids,
        activation=act,
        global_num_experts=expert_num,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=torch.empty(0),
        workspace2=torch.empty(0),
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )

    torch.testing.assert_close(output, ref_output, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("with_bias", [False, True])
def test_select_experts_sigmoid_scoring(with_bias):
    """Ungrouped sigmoid routing, as MiniMax2 uses. A correction bias orders
    the selection only; the weights come from the unbiased scores."""
    set_random_seed(0)
    num_tokens, expert_num, topk = 7, 16, 4
    router_logits = torch.randn(num_tokens, expert_num)
    bias = torch.randn(expert_num) if with_bias else None

    topk_weights, topk_ids = select_experts(
        hidden_states=torch.empty(num_tokens, 0),
        router_logits=router_logits,
        top_k=topk,
        use_grouped_topk=False,
        renormalize=True,
        scoring_func="sigmoid",
        e_score_correction_bias=bias,
    )

    scores = router_logits.float().sigmoid()
    selection_scores = scores if bias is None else scores + bias
    expected_ids = torch.topk(selection_scores, k=topk, dim=-1, sorted=False)[1]
    expected_weights = scores.gather(1, expected_ids)
    expected_weights = expected_weights / expected_weights.sum(dim=-1, keepdim=True)

    assert topk_ids.dtype == torch.int32
    order = topk_ids.argsort(dim=-1)
    expected_order = expected_ids.argsort(dim=-1)
    torch.testing.assert_close(
        topk_ids.gather(1, order).to(torch.int64),
        expected_ids.gather(1, expected_order),
    )
    torch.testing.assert_close(
        topk_weights.gather(1, order), expected_weights.gather(1, expected_order)
    )


@pytest.mark.parametrize(
    "experts_cls", [CPUExpertsInt4, CPUExpertsInt8, ZenCPUExpertsInt8]
)
def test_cpu_quantized_experts_accept_deepseekv3_routing(experts_cls):
    """Sigmoid + bias + grouped top-k routing (e.g. LFM2.5) is handled by the
    router, so these experts should accept it."""
    assert experts_cls._supports_routing_method(
        RoutingMethodType.DeepSeekV3, None, None
    )


@pytest.mark.parametrize("batch_size", [1, 7, 32])
@pytest.mark.parametrize("isa", ISA)
def test_cpu_fused_moe_hybrid_expert_map_split(
    default_vllm_config,
    batch_size: int,
    isa: str,
):
    """Splitting experts via expert_map (-1 for GPU subset) + summing partial
    outputs must match full unsplit MoE when router weights are pre-normalized."""
    set_random_seed(42)
    expert_num, gpu_experts, topk_num = 8, 3, 4
    hidden_size, intermediate_size = 128, 128
    dtype = torch.bfloat16
    act = MoEActivation.SILU

    x = torch.randn((batch_size, hidden_size), dtype=dtype) / (0.5 * hidden_size**0.5)
    w13 = torch.randn((expert_num, 2 * intermediate_size, hidden_size), dtype=dtype) / (
        0.5 * hidden_size**0.5
    )
    w2 = torch.randn((expert_num, hidden_size, intermediate_size), dtype=dtype) / (
        0.5 * intermediate_size**0.5
    )
    router_logits = torch.randn((batch_size, expert_num), dtype=dtype)
    topk_weights, topk_ids = _softmax_topk(router_logits, topk_num, True)

    full_ref = ref_fused_moe(x, w13, w2, None, None, topk_weights, topk_ids, act)

    gpu_map = torch.tensor(
        [i if i < gpu_experts else -1 for i in range(expert_num)], dtype=torch.int32
    )
    cpu_map = torch.tensor(
        [-1 if i < gpu_experts else i - gpu_experts for i in range(expert_num)],
        dtype=torch.int32,
    )

    packed_gpu_w13 = cpu_prepack_moe_weight(w13[:gpu_experts].contiguous(), isa)
    packed_gpu_w2 = cpu_prepack_moe_weight(w2[:gpu_experts].contiguous(), isa)
    packed_cpu_w13 = cpu_prepack_moe_weight(w13[gpu_experts:].contiguous(), isa)
    packed_cpu_w2 = cpu_prepack_moe_weight(w2[gpu_experts:].contiguous(), isa)

    out_gpu = torch.empty_like(x)
    out_cpu = torch.empty_like(x)
    cpu_fused_moe(
        out_gpu,
        x,
        packed_gpu_w13,
        packed_gpu_w2,
        None,
        None,
        topk_weights,
        gpu_map[topk_ids.long()],
        act.value,
        isa,
    )
    cpu_fused_moe(
        out_cpu,
        x,
        packed_cpu_w13,
        packed_cpu_w2,
        None,
        None,
        topk_weights,
        cpu_map[topk_ids.long()],
        act.value,
        isa,
    )

    atol, rtol = get_default_atol(full_ref), get_default_rtol(full_ref)
    torch.testing.assert_close(
        out_gpu + out_cpu, full_ref, atol=2 * atol, rtol=2 * rtol
    )

    all_neg_one = torch.full_like(topk_ids, -1)
    out_zero = torch.ones_like(x)
    cpu_fused_moe(
        out_zero,
        x,
        packed_cpu_w13,
        packed_cpu_w2,
        None,
        None,
        topk_weights,
        all_neg_one,
        act.value,
        isa,
    )
    assert torch.count_nonzero(out_zero) == 0


@pytest.mark.skipif(
    not getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)(),
    reason="CPUExpertsMxfp4 requires AVX-512_BF16",
)
@pytest.mark.parametrize("batch_size", [2, 16])
def test_sgl_mxfp4_masked_topk_and_non_amx(batch_size: int):
    from vllm._cpu_ops import CPUActMethod, CPUQuantMethod, fused_experts_cpu
    from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
        CPUExpertsMxfp4,
        prepare_mxfp4_moe_layer_for_cpu,
    )

    assert CPUExpertsMxfp4.supports_host_cpu()
    set_random_seed(0)
    E, H, N, topk = 6, 128, 128, 4
    x = torch.randn((batch_size, H), dtype=torch.bfloat16) * 0.1
    w13_raw = torch.randint(0, 256, (E, 2 * N, H // 2), dtype=torch.uint8)
    w2_raw = torch.randint(0, 256, (E, H, N // 2), dtype=torch.uint8)
    w13_s = torch.full((E, 2 * N, H // 32), 127, dtype=torch.uint8)
    w2_s = torch.full((E, H, N // 32), 127, dtype=torch.uint8)

    pw13, pw2, pw13_s, pw2_s = prepare_mxfp4_moe_layer_for_cpu(
        w13_raw, w2_raw, w13_s, w2_s
    )
    pw13_sub, pw2_sub, pw13_s_sub, pw2_s_sub = prepare_mxfp4_moe_layer_for_cpu(
        w13_raw[2:].contiguous(),
        w2_raw[2:].contiguous(),
        w13_s[2:].contiguous(),
        w2_s[2:].contiguous(),
    )

    logits = torch.randn((batch_size, E), dtype=torch.bfloat16)
    topk_w, topk_ids = _softmax_topk(logits, topk, True)

    full_out = torch.empty_like(x)
    fused_experts_cpu(
        full_out,
        x,
        pw13,
        pw2,
        topk_w,
        topk_ids,
        CPUQuantMethod.MXFP4,
        pw13_s,
        pw2_s,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        True,
        None,
        CPUActMethod.SILU_AND_MUL,
    )

    ids_a = torch.where(topk_ids < 2, topk_ids, -1).to(torch.int32)
    ids_b = torch.where(topk_ids >= 2, topk_ids - 2, -1).to(torch.int32)
    pw13_a, pw2_a, pw13_sa, pw2_sa = prepare_mxfp4_moe_layer_for_cpu(
        w13_raw[:2].contiguous(),
        w2_raw[:2].contiguous(),
        w13_s[:2].contiguous(),
        w2_s[:2].contiguous(),
    )
    out_a = torch.empty_like(x)
    fused_experts_cpu(
        out_a,
        x,
        pw13_a,
        pw2_a,
        topk_w,
        ids_a,
        CPUQuantMethod.MXFP4,
        pw13_sa,
        pw2_sa,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        True,
        None,
        CPUActMethod.SILU_AND_MUL,
    )
    out_b = torch.empty_like(x)
    fused_experts_cpu(
        out_b,
        x,
        pw13_sub,
        pw2_sub,
        topk_w,
        ids_b,
        CPUQuantMethod.MXFP4,
        pw13_s_sub,
        pw2_s_sub,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        True,
        None,
        CPUActMethod.SILU_AND_MUL,
    )
    torch.testing.assert_close(out_a + out_b, full_out, atol=2e-2, rtol=2e-2)

    zero_out = torch.ones_like(x)
    fused_experts_cpu(
        zero_out,
        x,
        pw13_sub,
        pw2_sub,
        topk_w,
        torch.full_like(topk_ids, -1),
        CPUQuantMethod.MXFP4,
        pw13_s_sub,
        pw2_s_sub,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        True,
        None,
        CPUActMethod.SILU_AND_MUL,
    )
    assert torch.count_nonzero(zero_out) == 0
