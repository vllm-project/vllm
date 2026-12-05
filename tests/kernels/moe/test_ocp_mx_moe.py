# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import types
from dataclasses import dataclass, replace
from typing import Any, NotRequired, TypedDict

import pytest
import torch

from tests.kernels.moe.utils import (
    check_accuracy,
    check_deferred_moe_finalize,
    make_dummy_moe_config,
)
from tests.kernels.utils import torch_moe
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm._aiter_ops import (
    is_aiter_found,
    is_aiter_found_and_supported,
    rocm_aiter_ops,
)
from vllm.config import get_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.config import (
    mxfp4_w4a8_moe_quant_config,
    mxfp4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts import (
    aiter_mxfp4_w4a4_moe,
    aiter_mxfp4_w4a16_moe,
)
from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a8_moe import (
    aiter_triton_kernel_w4a8_moe_forward,
)
from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
    aiter_triton_kernel_w4a16_moe_forward,
)
from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
    activation_quant_dtype,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    convert_gpt_oss_weight_to_mxfp4_moe_kernel_format,
)
from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import OCP_MX_Scheme
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.torch_utils import set_random_seed

TRTLLM_GEN_MXFP4_AVAILABLE = (
    current_platform.is_cuda() and current_platform.is_device_capability_family(100)
)

TRTLLM_GEN_MXFP8_AVAILABLE = TRTLLM_GEN_MXFP4_AVAILABLE

HOPPER_MXFP4_BF16_AVAILABLE = (
    current_platform.is_cuda()
    and current_platform.is_device_capability(90)
    and has_flashinfer()
)

# ROCm platform and dependencies
ROCM_AVAILABLE = current_platform.is_rocm()
ROCM_TRITON_KERNELS_AVAILABLE = False
ROCM_AITER_AVAILABLE = is_aiter_found()
ROCM_GFX942 = False
ROCM_GFX950 = False
ROCM_GFX1250 = False

if ROCM_AVAILABLE:
    from vllm.platforms.rocm import on_gfx942, on_gfx950, on_gfx1250
    from vllm.utils.import_utils import has_triton_kernels

    ROCM_TRITON_KERNELS_AVAILABLE = has_triton_kernels()
    ROCM_GFX942 = on_gfx942()
    ROCM_GFX950 = on_gfx950()
    ROCM_GFX1250 = on_gfx1250()

    if ROCM_AITER_AVAILABLE:
        from aiter.ops.triton.quant import dynamic_mxfp4_quant

if TRTLLM_GEN_MXFP4_AVAILABLE:
    from flashinfer import (
        fp4_quantize,
        mxfp8_quantize,
        reorder_rows_for_gated_act_gemm,
        shuffle_matrix_a,
        shuffle_matrix_sf_a,
        trtllm_fp4_block_scale_moe,
        trtllm_fp8_block_scale_moe,
    )
    from flashinfer.fp4_quantization import nvfp4_block_scale_interleave

if TRTLLM_GEN_MXFP8_AVAILABLE:
    from flashinfer.fused_moe.core import (
        Fp8QuantizationType,
        get_w2_permute_indices_with_cache,
    )


@dataclass(slots=True)
class ModelCase:
    model_id: str
    tp: int


@pytest.fixture(scope="function", autouse=True)
def enable_pickle(monkeypatch):
    """`LLM.apply_model` requires pickling a function."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")


@pytest.mark.parametrize(
    "model_case",
    [
        ModelCase("vllm/qwen_1.5-moe-a2.7b-mxfp4", tp=2),
        ModelCase("vllm/deepseek_r1_3_layers_mxfp4", tp=8),
        ModelCase("vllm/Llama-4-Scout-17B-16E-Instruct-2-layers-mxfp4", tp=1),
        ModelCase("vllm/Llama-3.1-70B-Instruct-2-layers-mxfp6", tp=1),
        ModelCase("vllm/Llama-3.1-70B-Instruct-2-layers-mxfp6", tp=4),
    ],
)
@pytest.mark.skipif(
    not ROCM_AVAILABLE,
    reason="This test is only enabled on platforms that support amd-quark",
)
def test_mxfp4_loading_and_execution_moe(vllm_runner, model_case: ModelCase):
    if torch.accelerator.device_count() < model_case.tp:
        pytest.skip(
            f"This test requires >={model_case.tp} gpus, got only "
            f"{torch.accelerator.device_count()}"
        )

    # `cudagraph_capture_sizes=[16]` to reduce load time.
    with vllm_runner(
        model_case.model_id,
        tensor_parallel_size=model_case.tp,
        load_format="dummy",
        compilation_config={"cudagraph_capture_sizes": [16]},
        gpu_memory_utilization=0.8,  # mxfp6 models use more scratch space
    ) as llm:
        # Disabled as check_model is broken: https://github.com/vllm-project/vllm/pull/18465#issuecomment-3329880562
        # def check_model(model):
        #     from vllm.model_executor.layers.quantization.quark.quark import (
        #         QuarkLinearMethod)
        #     from vllm.model_executor.layers.quantization.quark.schemes.quark_ocp_mx import QuarkOCP_MX  # noqa: E501
        #     from vllm.model_executor.layers.quantization.quark.quark_moe import (
        #         QuarkOCP_MX_MoEMethod)

        #     layer = model.model.layers[0]

        #     qkv_proj = layer.self_attn.qkv_proj

        #     assert isinstance(qkv_proj.quant_method, QuarkLinearMethod)
        #     assert isinstance(qkv_proj.scheme, QuarkOCP_MX)

        #     assert isinstance(layer.mlp.experts.quant_method,
        #                       QuarkOCP_MX_MoEMethod)

        # if model_case.model_id == "vllm/qwen_1.5-moe-a2.7b-mxfp4":
        #     llm.apply_model(check_model)
        output = llm.generate_greedy("Today I am in the French Alps and", max_tokens=20)
        assert output


def swiglu(
    x,
    alpha: float = 1.702,
    beta: float = 1.0,
    limit: float | None = None,
    interleaved: bool = False,
):
    if interleaved:
        x_glu, x_linear = x[..., ::2], x[..., 1::2]
    else:
        x_glu, x_linear = torch.chunk(x, 2, dim=-1)
    if limit is not None:
        x_glu = x_glu.clamp(max=limit)
        x_linear = x_linear.clamp(min=-limit, max=limit)
    out_glu = x_glu * torch.sigmoid(alpha * x_glu)
    return out_glu * (x_linear + beta)


fp4_lookup_table = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]


def mxfp4_dequantize(x, scale):
    assert x.dtype == torch.uint8
    x = x.view(torch.uint8).to(torch.int32)
    x_unpacked = torch.zeros(
        *x.shape[:-1], x.shape[-1] * 2, dtype=torch.int32, device=x.device
    )
    x_unpacked[..., 0::2].copy_(x & 0xF)
    x_unpacked[..., 1::2].copy_((x >> 4) & 0xF)

    x_float = torch.zeros(x_unpacked.shape, dtype=torch.float32, device=x.device)
    for i, val in enumerate(fp4_lookup_table):
        x_float[x_unpacked == i] = val

    scale = scale.view(torch.uint8).to(torch.int32)
    scale = (scale << 23).view(torch.float32)
    scale = scale.reshape(*x.shape[:-1], -1)
    scale = torch.stack([scale] * 32, dim=-1).reshape(*x_float.shape)

    return x_float * scale


def mxfp8_dequantize(x, scale):
    assert x.dtype == torch.float8_e4m3fn
    x_float = x.to(torch.float32)

    scale = scale.view(torch.uint8).to(torch.int32)
    scale = (scale << 23).view(torch.float32)
    scale = scale.reshape(*x.shape[:-1], -1)
    scale = torch.stack([scale] * 32, dim=-1).reshape(*x_float.shape)

    return x_float * scale


def _ref_mxfp8_quantize(x: torch.Tensor):
    """Reference MXFP8 quantize: flashinfer's kernel where it exists (CUDA),
    vLLM's helper otherwise (ROCm), so CUDA reference results are unchanged."""
    if TRTLLM_GEN_MXFP8_AVAILABLE:
        return mxfp8_quantize(x, is_sf_swizzled_layout=False)
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    return mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=False)


def mxfp4_quant_dequant(x: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    quantized, scale = dynamic_mxfp4_quant(x.to(torch.bfloat16).flatten(0, -2))
    return mxfp4_dequantize(quantized.view(torch.uint8), scale).reshape(shape)


def reference_moe(
    roouting_logits,
    topk,
    num_experts,
    hidden_states,
    w13,
    bias13,
    w2,
    bias2,
    alpha,
    beta,
    limit,
    act_type,
    activation: str = "swiglu",
    use_interleaved_layout: bool = False,
):
    """Reference MoE implementation for accuracy testing.

    Args:
        activation: One of "swiglu", "silu", "relu2". Controls the activation
            function used after the first MLP.
        use_interleaved_layout: If True, uses interleaved gate/up layout
            (gate=x[..., ::2], up=x[..., 1::2]) as used by SWIGLUOAI.
            If False, uses chunked layout (gate, up = chunk(x, 2)) as used
            by standard swiglu/silu.

    """
    # renormalize routing
    experts = torch.topk(roouting_logits, k=topk, dim=-1, sorted=True)
    expert_weights = torch.nn.functional.softmax(experts.values, dim=1)
    expert_indices = experts.indices
    t = hidden_states.clone()
    if act_type == "mxfp4":
        t = mxfp4_quant_dequant(t)
    # MLP #1
    mlp1_weight = w13[expert_indices, ...]
    mlp1_bias = bias13[expert_indices, ...]
    t = torch.einsum("beck,bk->bec", mlp1_weight, t) + mlp1_bias

    # Apply activation
    if activation in ("swiglu", "silu"):
        t = swiglu(
            t, alpha=alpha, beta=beta, limit=limit, interleaved=use_interleaved_layout
        )
    elif activation == "relu2":
        # RELU2_NO_MUL: relu(x)^2
        t = torch.relu(t)
        t = t * t
    else:
        raise ValueError(f"Unknown activation: {activation}")

    if act_type == "mxfp8":
        t_quantized, t_scale = _ref_mxfp8_quantize(t.to(torch.bfloat16))
        t = mxfp8_dequantize(t_quantized, t_scale)
    elif act_type == "mxfp4":
        t = mxfp4_quant_dequant(t)
    # MLP #2
    mlp2_weight = w2[expert_indices, ...]
    mlp2_bias = bias2[expert_indices, ...]
    t = torch.einsum("beck,bek->bec", mlp2_weight, t) + mlp2_bias
    # Weighted sum of experts
    t = torch.einsum("bec,be->bc", t, expert_weights)
    assert t.shape == hidden_states.shape
    return t.to(torch.bfloat16)


def tg_mxfp4_moe(
    router_logits,
    topk,
    num_experts,
    intermediate_size,
    hidden_size,
    hidden_states,
    hidden_states_scale,
    w13_weight,
    w13_weight_scale,
    w13_bias,
    w2_weight,
    w2_weight_scale,
    w2_bias,
    act_type,
    alpha,
    beta,
    limit,
    transpose_optimized: bool = False,
) -> torch.Tensor:
    sf_block_size = 32
    assert (
        w13_weight.dim() == 3
        and w13_weight.shape[0] == num_experts
        and w13_weight.shape[1] == intermediate_size * 2
        and w13_weight.shape[2] == hidden_size // 2
    )
    assert (
        w13_weight_scale.dim() == 3
        and w13_weight_scale.shape[0] == num_experts
        and w13_weight_scale.shape[1] == intermediate_size * 2
        and w13_weight_scale.shape[2] == hidden_size // sf_block_size
    )
    assert (
        w2_weight.dim() == 3
        and w2_weight.shape[0] == num_experts
        and w2_weight.shape[1] == hidden_size
        and w2_weight.shape[2] == intermediate_size // 2
    )
    assert (
        w2_weight_scale.dim() == 3
        and w2_weight_scale.shape[1] == hidden_size
        and w2_weight_scale.shape[2] == intermediate_size // sf_block_size
    )
    assert (
        w13_bias.dim() == 2
        and w13_bias.shape[0] == num_experts
        and w13_bias.shape[1] == intermediate_size * 2
    )
    assert (
        w2_bias.dim() == 2
        and w2_bias.shape[0] == num_experts
        and w2_bias.shape[1] == hidden_size
    )

    # Swap w1 and w3 as the definition of
    # swiglu is different in the trtllm-gen
    w13_weight_scale_ = w13_weight_scale.clone()
    w13_weight_ = w13_weight.clone()
    w13_bias_ = w13_bias.clone()
    w13_weight[:, :intermediate_size, :].copy_(w13_weight_[:, intermediate_size:, :])
    w13_weight[:, intermediate_size:, :].copy_(w13_weight_[:, :intermediate_size, :])
    w13_weight_scale[:, :intermediate_size, :].copy_(
        w13_weight_scale_[:, intermediate_size:, :]
    )
    w13_weight_scale[:, intermediate_size:, :].copy_(
        w13_weight_scale_[:, :intermediate_size, :]
    )
    w13_bias[:, :intermediate_size].copy_(w13_bias_[:, intermediate_size:])
    w13_bias[:, intermediate_size:].copy_(w13_bias_[:, :intermediate_size])

    # Interleave the weights and scaling factors for activation
    w13_weight_interleaved = []
    w13_weight_scale_interleaved = []
    w13_bias_interleaved = []
    for i in range(num_experts):
        w13_weight_interleaved.append(
            reorder_rows_for_gated_act_gemm(w13_weight[i].clone())
        )
        w13_weight_scale_interleaved.append(
            reorder_rows_for_gated_act_gemm(w13_weight_scale[i].clone())
        )
        w13_bias_interleaved.append(
            reorder_rows_for_gated_act_gemm(w13_bias[i].clone().reshape(-1, 1))
        )
    w13_weight = torch.stack(w13_weight_interleaved).reshape(
        num_experts, 2 * intermediate_size, hidden_size // 2
    )
    w13_weight_scale = torch.stack(w13_weight_scale_interleaved).reshape(
        num_experts, 2 * intermediate_size, hidden_size // 32
    )
    w13_bias = torch.stack(w13_bias_interleaved).reshape(
        num_experts, 2 * intermediate_size
    )

    # Shuffle weights and scaling factors for transposed mma output
    gemm1_weights_shuffled = []
    gemm1_scales_shuffled = []
    gemm2_weights_shuffled = []
    gemm2_scales_shuffled = []
    gemm1_bias_shuffled = []
    gemm2_bias_shuffled = []
    epilogue_tile_m = 128  # FIXME: this depends on the kernel internals
    _cache_permute_indices: dict[torch.Size, torch.Tensor] = {}
    if transpose_optimized:
        for i in range(num_experts):
            # w13 weight shuffling
            permute_indices = get_w2_permute_indices_with_cache(
                _cache_permute_indices,
                w13_weight[i].view(torch.uint8),
                epilogue_tile_m,
            )
            gemm1_weights_shuffled.append(
                w13_weight[i]
                .view(torch.uint8)[permute_indices.to(w13_weight.device)]
                .contiguous()
            )
            # w13 scale shuffling
            permute_sf_indices = get_w2_permute_indices_with_cache(
                _cache_permute_indices,
                w13_weight_scale[i].view(torch.uint8),
                epilogue_tile_m,
                num_elts_per_sf=16,
            )
            gemm1_scales_shuffled.append(
                nvfp4_block_scale_interleave(
                    w13_weight_scale[i]
                    .view(torch.uint8)[permute_sf_indices.to(w13_weight_scale.device)]
                    .contiguous()
                )
            )
            # w13 bias shuffling
            permute_bias_indices = get_w2_permute_indices_with_cache(
                _cache_permute_indices,
                w13_bias[i].clone().reshape(-1, 1),
                epilogue_tile_m,
            )
            gemm1_bias_shuffled.append(
                w13_bias[i]
                .clone()
                .reshape(-1, 1)[permute_bias_indices.to(w13_bias.device)]
                .contiguous()
            )
            # w2 weight shuffling
            permute_indices = get_w2_permute_indices_with_cache(
                _cache_permute_indices,
                w2_weight[i].view(torch.uint8),
                epilogue_tile_m,
            )
            gemm2_weights_shuffled.append(
                w2_weight[i]
                .view(torch.uint8)[permute_indices.to(w2_weight.device)]
                .contiguous()
            )
            # w2 scale shuffling
            permute_sf_indices = get_w2_permute_indices_with_cache(
                _cache_permute_indices,
                w2_weight_scale[i].view(torch.uint8),
                epilogue_tile_m,
                num_elts_per_sf=16,
            )
            gemm2_scales_shuffled.append(
                nvfp4_block_scale_interleave(
                    w2_weight_scale[i]
                    .view(torch.uint8)[permute_sf_indices.to(w2_weight_scale.device)]
                    .contiguous()
                )
            )
            # w2 bias shuffling
            permute_indices = get_w2_permute_indices_with_cache(
                _cache_permute_indices,
                w2_bias[i].clone().reshape(-1, 1),
                epilogue_tile_m,
            )
            gemm2_bias_shuffled.append(
                w2_bias[i]
                .clone()
                .reshape(-1, 1)[permute_indices.to(w2_bias.device)]
                .contiguous()
            )

    else:
        for i in range(num_experts):
            gemm1_weights_shuffled.append(
                shuffle_matrix_a(w13_weight[i].view(torch.uint8), epilogue_tile_m)
            )
            gemm1_scales_shuffled.append(
                shuffle_matrix_sf_a(
                    w13_weight_scale[i].view(torch.uint8), epilogue_tile_m
                )
            )

            gemm2_weights_shuffled.append(
                shuffle_matrix_a(w2_weight[i].view(torch.uint8), epilogue_tile_m)
            )
            gemm2_scales_shuffled.append(
                shuffle_matrix_sf_a(
                    w2_weight_scale[i].view(torch.uint8), epilogue_tile_m
                )
            )
            gemm1_bias_shuffled.append(
                shuffle_matrix_a(w13_bias[i].reshape(-1, 1), epilogue_tile_m)
            )
            gemm2_bias_shuffled.append(
                shuffle_matrix_a(w2_bias[i].reshape(-1, 1), epilogue_tile_m)
            )

    w13_weight = torch.stack(gemm1_weights_shuffled)
    w13_weight_scale = (
        torch.stack(gemm1_scales_shuffled)
        .reshape(num_experts, 2 * intermediate_size, hidden_size // sf_block_size)
        .view(torch.float8_e4m3fn)
    )
    w13_bias = torch.stack(gemm1_bias_shuffled).reshape(num_experts, -1)

    w2_weight = torch.stack(gemm2_weights_shuffled)
    w2_weight_scale = (
        torch.stack(gemm2_scales_shuffled)
        .reshape(num_experts, hidden_size, intermediate_size // sf_block_size)
        .view(torch.float8_e4m3fn)
    )
    w2_bias = torch.stack(gemm2_bias_shuffled).reshape(num_experts, -1)

    tg_result = trtllm_fp4_block_scale_moe(
        routing_logits=router_logits.to(torch.bfloat16),
        routing_bias=None,
        hidden_states=hidden_states,
        hidden_states_scale=hidden_states_scale,
        gemm1_weights=w13_weight,
        gemm1_weights_scale=w13_weight_scale,
        gemm1_bias=w13_bias,
        gemm1_alpha=alpha,
        gemm1_beta=beta,
        gemm1_clamp_limit=limit,
        gemm2_weights=w2_weight,
        gemm2_weights_scale=w2_weight_scale,
        gemm2_bias=w2_bias,
        output1_scale_scalar=None,
        output1_scale_gate_scalar=None,
        output2_scale_scalar=None,
        num_experts=num_experts,
        top_k=topk,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=None,
        routing_method_type=1,  # renormalize
        do_finalize=True,
    )[0]
    return tg_result


@pytest.mark.parametrize("topk", [1, 4])
@pytest.mark.parametrize("num_experts", [32, 128])
@pytest.mark.parametrize("num_tokens", [1, 128, 1024])
@pytest.mark.parametrize("intermediate_size,hidden_size", [(3072, 3072)])
@pytest.mark.parametrize("alpha,beta,limit", [(1.0, 1.0, None), (1.702, 1.0, 7.0)])
@pytest.mark.parametrize("act_type", ["mxfp8", "bf16"])
@pytest.mark.parametrize("transpose_optimized", [False, True])
@pytest.mark.skipif(
    not TRTLLM_GEN_MXFP4_AVAILABLE,
    reason="nvidia gpu and compute capability sm100 is required for this test",
)
def test_trtllm_gen_mxfp4_fused_moe(
    topk: int,
    num_experts: int,
    num_tokens: int,
    intermediate_size: int,
    hidden_size: int,
    alpha: float,
    beta: float,
    limit: float | None,
    act_type: str,
    transpose_optimized: bool,
):
    seed = 42
    torch.manual_seed(seed)
    hidden_states = torch.randn(
        num_tokens, hidden_size, device="cuda:0", dtype=torch.bfloat16
    )
    w13 = torch.randn(
        num_experts,
        intermediate_size * 2,
        hidden_size,
        device="cuda:0",
        dtype=torch.bfloat16,
    )
    w2 = torch.randn(
        num_experts,
        hidden_size,
        intermediate_size,
        device="cuda:0",
        dtype=torch.bfloat16,
    )
    bias13 = torch.randn(num_experts, intermediate_size * 2, device="cuda:0") * 10
    bias2 = torch.randn(num_experts, hidden_size, device="cuda:0") * 10
    router_logits = torch.rand(num_tokens, num_experts, dtype=torch.float32).cuda()

    w13, w13_scale = fp4_quantize(
        w13,
        torch.tensor(1.0, device="cuda:0"),
        32,
        sf_use_ue8m0=True,
        is_sf_swizzled_layout=False,
    )
    w13_scale = w13_scale.view(torch.float8_e4m3fn).reshape(
        num_experts, intermediate_size * 2, hidden_size // 32
    )
    w2, w2_scale = fp4_quantize(
        w2,
        torch.tensor(1.0, device="cuda:0"),
        32,
        sf_use_ue8m0=True,
        is_sf_swizzled_layout=False,
    )
    w2_scale = w2_scale.view(torch.float8_e4m3fn).reshape(
        num_experts, hidden_size, intermediate_size // 32
    )
    if act_type == "mxfp8":
        hidden_states, hidden_states_scale = mxfp8_quantize(
            hidden_states, is_sf_swizzled_layout=False
        )
        hidden_states_scale = hidden_states_scale.view(torch.float8_e4m3fn).reshape(
            *hidden_states.shape[:-1], -1
        )
    else:
        hidden_states_scale = None

    # reference result
    ref_result = torch.empty_like(hidden_states, dtype=torch.bfloat16)
    w13_ref = mxfp4_dequantize(w13.clone(), w13_scale.clone())
    w2_ref = mxfp4_dequantize(w2.clone(), w2_scale.clone())
    bias13_ref = bias13
    bias2_ref = bias2
    if act_type == "mxfp8":
        hidden_states_ref = mxfp8_dequantize(hidden_states, hidden_states_scale).to(
            torch.float32
        )
    else:
        hidden_states_ref = hidden_states.to(torch.float32)
    # Process tokens in chunks of 32 to reduce memory usage
    chunk_size = 32
    num_chunks = (num_tokens + chunk_size - 1) // chunk_size
    for i in range(num_chunks):
        start_idx = i * chunk_size
        end_idx = min(start_idx + chunk_size, num_tokens)
        chunk_result = reference_moe(
            router_logits[start_idx:end_idx].to(torch.float32),
            topk,
            num_experts,
            hidden_states_ref[start_idx:end_idx],
            w13_ref,
            bias13_ref,
            w2_ref,
            bias2_ref,
            alpha,
            beta,
            limit,
            act_type,
            activation="swiglu",
            use_interleaved_layout=False,
        )
        ref_result[start_idx:end_idx].copy_(chunk_result)

    # trtllm-gen result
    if alpha is not None:
        alpha = torch.full((num_experts,), alpha, device=hidden_states.device)
    if limit is not None:
        limit = torch.full((num_experts,), limit, device=hidden_states.device)
    if beta is not None:
        beta = torch.full((num_experts,), beta, device=hidden_states.device)
    tg_result = tg_mxfp4_moe(
        router_logits=router_logits,
        topk=topk,
        num_experts=num_experts,
        intermediate_size=intermediate_size,
        hidden_size=hidden_size,
        hidden_states=hidden_states,
        hidden_states_scale=hidden_states_scale,
        w13_weight=w13,
        w13_weight_scale=w13_scale,
        w13_bias=bias13,
        w2_weight=w2,
        w2_weight_scale=w2_scale,
        w2_bias=bias2,
        act_type=act_type,
        alpha=alpha,
        beta=beta,
        limit=limit,
        transpose_optimized=transpose_optimized,
    )
    # relatively loose check since the mxfp4 quantization is less accurate
    check_accuracy(ref_result, tg_result, atol=0, rtol=0.3, percent=0.8)


@pytest.mark.parametrize(
    "monolithic,num_tokens,chunk_size",
    [(False, 1, None), (False, 16, None), (False, 16, 5), (True, 16, None)],
)
@pytest.mark.skipif(
    not TRTLLM_GEN_MXFP4_AVAILABLE,
    reason="nvidia gpu and compute capability sm100 is required for this test",
)
def test_trtllm_mxfp4_deferred_finalize(
    monolithic: bool,
    num_tokens: int,
    chunk_size: int | None,
    monkeypatch: pytest.MonkeyPatch,
    workspace_init,
):
    """TRTLLM-Gen MXFP4 experts can leave the top-k finalize to the caller."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
        TrtLlmMxfp4ExpertsModular,
        TrtLlmMxfp4ExpertsMonolithic,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_weight_to_mxfp4_moe_kernel_format,
        make_mxfp4_moe_kernel,
        make_mxfp4_moe_quant_config,
    )

    num_experts, topk, hidden_size, intermediate_size = 32, 4, 1024, 512
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    if chunk_size is not None:
        monkeypatch.setattr(
            TrtLlmMxfp4ExpertsModular,
            "_max_supported_tokens",
            lambda self, top_k, global_num_experts: chunk_size,
        )

    def quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w_q, w_scale = fp4_quantize(
            w,
            torch.tensor(1.0, device=device),
            32,
            sf_use_ue8m0=True,
            is_sf_swizzled_layout=False,
        )
        return (
            w_q.reshape(*w.shape[:-1], -1),
            w_scale.view(torch.uint8).reshape(*w.shape[:-1], -1),
        )

    w13, w13_scale = quantize(
        torch.randn(
            num_experts,
            2 * intermediate_size,
            hidden_size,
            device=device,
            dtype=torch.bfloat16,
        )
    )
    w2, w2_scale = quantize(
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            device=device,
            dtype=torch.bfloat16,
        )
    )
    backend = Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8
    w13, w2, w13_scale, w2_scale, _, _ = convert_weight_to_mxfp4_moe_kernel_format(
        backend,
        torch.nn.Module(),
        w13,
        w2,
        w13_scale,
        w2_scale,
        _cache_permute_indices={},
    )
    # One rank of a TP group, which deferral needs.
    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden_size,
        intermediate_size=2 * intermediate_size,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=device,
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=replace(
            FusedMoEParallelConfig.make_no_parallel(), tp_size=2
        ),
        in_dtype=torch.bfloat16,
    )
    kernel = make_mxfp4_moe_kernel(
        make_mxfp4_moe_quant_config(backend, w1_scale=w13_scale, w2_scale=w2_scale),
        moe_config,
        TrtLlmMxfp4ExpertsMonolithic if monolithic else TrtLlmMxfp4ExpertsModular,
        backend,
    )

    hidden_states = torch.randn(
        num_tokens, hidden_size, device=device, dtype=torch.bfloat16
    )
    if monolithic:
        router_logits = torch.randn(num_tokens, num_experts, device=device)
        check_deferred_moe_finalize(
            moe_config,
            lambda: kernel.apply_monolithic(
                hidden_states,
                w13,
                w2,
                router_logits,
                activation=MoEActivation.SILU,
                global_num_experts=num_experts,
                expert_map=None,
                apply_router_weight_on_input=False,
                routing_sink=None,
            ),
        )
        return

    topk_ids = torch.rand(num_tokens, num_experts, device=device).argsort(dim=-1)
    topk_ids = topk_ids[:, :topk].to(torch.int32)
    topk_weights = torch.rand(num_tokens, topk, device=device).softmax(dim=-1)
    check_deferred_moe_finalize(
        moe_config,
        lambda: kernel.apply(
            hidden_states=hidden_states,
            w1=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            expert_map=None,
            apply_router_weight_on_input=False,
        ),
        router_weights=topk_weights,
        chunked=chunk_size is not None,
    )


@pytest.mark.parametrize("activation_key", ["bf16", "mxfp8"])
@pytest.mark.skipif(
    not TRTLLM_GEN_MXFP4_AVAILABLE,
    reason="nvidia gpu and compute capability sm100 is required for this test",
)
@torch.inference_mode()
def test_trtllm_mxfp4_modular_padding_robust(
    activation_key: str, workspace_init, default_vllm_config
):
    """Padding rows (topk_ids == -1) must be skipped, never fed into results.

    DeepEP v2 hands the modular MXFP4 experts a PaddedStandard buffer whose
    tail rows are inactive. Construct that layout directly, poison the padding
    rows with NaN, and check the valid outputs are finite, bit-identical to a
    zero-padding run, and bit-identical to the unpadded kernel run, which also
    matches a float32 reference.
    """
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
        TrtLlmMxfp4ExpertsModular,
        TrtLlmMxfp4Mxfp8ExpertsModular,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_weight_to_mxfp4_moe_kernel_format,
        make_mxfp4_moe_quant_config,
    )

    if activation_key == "bf16":
        backend = Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_BF16
        experts_cls = TrtLlmMxfp4ExpertsModular
    else:
        backend = Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8
        experts_cls = TrtLlmMxfp4Mxfp8ExpertsModular

    m, n, k, e, topk, pad = 64, 1024, 1024, 128, 8, 64
    device = torch.device("cuda:0")
    torch.manual_seed(0)

    def quantize_weights(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w_q, w_scale = fp4_quantize(
            w,
            torch.tensor(1.0, device=device),
            32,
            sf_use_ue8m0=True,
            is_sf_swizzled_layout=False,
        )
        return (
            w_q.reshape(*w.shape[:-1], -1),
            w_scale.view(torch.uint8).reshape(*w.shape[:-1], -1),
        )

    def quantize_activations(
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if activation_key == "bf16":
            return x, None
        x_q, x_scale = mxfp8_quantize(x, is_sf_swizzled_layout=False)
        return x_q, x_scale.view(x.shape[0], k // 32)

    def dequantize_activations(
        x: torch.Tensor, x_scale: torch.Tensor | None
    ) -> torch.Tensor:
        return x.float() if x_scale is None else mxfp8_dequantize(x, x_scale)

    w13 = torch.randn(e, 2 * n, k, device=device, dtype=torch.bfloat16) / 10
    w2 = torch.randn(e, k, n, device=device, dtype=torch.bfloat16) / 10
    w13_q, w13_scale = quantize_weights(w13)
    w2_q, w2_scale = quantize_weights(w2)
    # Preserve the checkpoint layout for the independent torch reference.
    w13_q_ref, w13_scale_ref = w13_q.clone(), w13_scale.clone()
    w2_q_ref, w2_scale_ref = w2_q.clone(), w2_scale.clone()
    w13, w2, w13_scale, w2_scale, _, _ = convert_weight_to_mxfp4_moe_kernel_format(
        backend,
        torch.nn.Module(),
        w13_q,
        w2_q,
        w13_scale,
        w2_scale,
        None,
        None,
        _cache_permute_indices={},
    )
    quant_config = make_mxfp4_moe_quant_config(
        backend, w1_scale=w13_scale, w2_scale=w2_scale
    )
    assert quant_config is not None
    moe_config = FusedMoEConfig(
        num_experts=e,
        experts_per_token=topk,
        hidden_dim=k,
        intermediate_size=n,
        num_local_experts=e,
        num_logical_experts=e,
        activation=MoEActivation.SILU,
        device=device,
        routing_method=RoutingMethodType.TopK,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        max_num_tokens=next_power_of_2(m + pad),
    )
    experts = experts_cls(moe_config=moe_config, quant_config=quant_config)

    def run(
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor | None,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.empty(
            (hidden_states.shape[0], experts.hidden_dim_unpadded),
            device=device,
            dtype=torch.bfloat16,
        )
        empty_ws = torch.empty((0,), device=device, dtype=torch.bfloat16)
        experts.apply(
            output=output,
            hidden_states=hidden_states,
            w1=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=e,
            expert_map=None,
            a1q_scale=hidden_states_scale,
            a2_scale=None,
            workspace13=empty_ws,
            workspace2=empty_ws,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
        return output

    a = torch.randn((m, k), device=device, dtype=torch.bfloat16) / 10
    score = torch.randn((m, e), device=device, dtype=torch.bfloat16)
    scores = torch.softmax(score, dim=-1, dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(scores, topk)
    topk_ids = topk_ids.to(torch.int32)

    topk_ids_padded = torch.full((m + pad, topk), -1, device=device, dtype=torch.int32)
    topk_ids_padded[:m] = topk_ids
    topk_weights_padded = torch.zeros(
        (m + pad, topk), device=device, dtype=topk_weights.dtype
    )
    topk_weights_padded[:m] = topk_weights

    a_clean = torch.zeros((m + pad, k), device=device, dtype=torch.bfloat16)
    a_clean[:m] = a
    a_poison = a_clean.clone()
    a_poison[m:] = float("nan")

    hs_clean, scale_clean = quantize_activations(a_clean)
    hs_poison, scale_poison = quantize_activations(a_poison)
    hs_unpadded, scale_unpadded = quantize_activations(a)

    out_clean = run(hs_clean, scale_clean, topk_weights_padded, topk_ids_padded)
    out_poison = run(hs_poison, scale_poison, topk_weights_padded, topk_ids_padded)
    out_unpadded = run(hs_unpadded, scale_unpadded, topk_weights, topk_ids)

    assert torch.isfinite(out_poison[:m]).all(), (
        "padding garbage leaked into valid outputs"
    )
    torch.testing.assert_close(out_poison[:m], out_clean[:m], rtol=0, atol=0)
    torch.testing.assert_close(out_clean[:m], out_unpadded, rtol=0, atol=0)

    reference = torch_moe(
        dequantize_activations(hs_unpadded, scale_unpadded),
        mxfp4_dequantize(w13_q_ref, w13_scale_ref),
        mxfp4_dequantize(w2_q_ref, w2_scale_ref),
        score.float(),
        topk,
        activation=MoEActivation.SILU,
    )
    # mxfp8 activations add their own accumulation error on top of the bf16
    # path's, so use the looser tolerance for both.
    torch.testing.assert_close(out_unpadded.float(), reference, atol=2e-2, rtol=2e-1)


@pytest.mark.parametrize("topk", [1, 4])
@pytest.mark.parametrize("num_experts", [32])
@pytest.mark.parametrize("num_tokens", [1, 128])
@pytest.mark.parametrize("intermediate_size,hidden_size", [(3072, 3072)])
@pytest.mark.parametrize("alpha,beta,limit", [(1.0, 1.0, None), (1.702, 1.0, 7.0)])
@pytest.mark.skipif(
    not HOPPER_MXFP4_BF16_AVAILABLE,
    reason="nvidia gpu sm90 and flashinfer are required for this test",
)
def test_flashinfer_cutlass_mxfp4_fused_moe(
    topk: int,
    num_experts: int,
    num_tokens: int,
    intermediate_size: int,
    hidden_size: int,
    alpha: float,
    beta: float,
    limit: float | None,
):
    torch.manual_seed(42)
    device = "cuda:0"

    # Inputs
    hidden_states = torch.randn(
        num_tokens, hidden_size, device=device, dtype=torch.bfloat16
    )
    # Random MXFP4 weights and scales (uint8), contiguous [w1; w3]
    w13_q = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        device=device,
        dtype=torch.uint8,
    )
    w13_scale = torch.randint(
        118,
        123,
        (num_experts, 2 * intermediate_size, hidden_size // 32),
        device=device,
        dtype=torch.uint8,
    )

    w2_q = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        device=device,
        dtype=torch.uint8,
    )
    w2_scale = torch.randint(
        118,
        123,
        (num_experts, hidden_size, intermediate_size // 32),
        device=device,
        dtype=torch.uint8,
    )
    # Bias contiguous [b1; b3]
    bias13 = (
        torch.randn(
            num_experts, 2 * intermediate_size, device=device, dtype=torch.bfloat16
        )
        * 10
    )
    bias2 = (
        torch.randn(num_experts, hidden_size, device=device, dtype=torch.bfloat16) * 10
    )
    router_logits = torch.rand(
        num_tokens, num_experts, dtype=torch.float32, device=device
    )

    w13_ref = mxfp4_dequantize(w13_q.clone(), w13_scale.clone()).reshape(
        num_experts, 2 * intermediate_size, hidden_size
    )
    w2_ref = mxfp4_dequantize(w2_q.clone(), w2_scale.clone()).reshape(
        num_experts, hidden_size, intermediate_size
    )
    ref = reference_moe(
        router_logits.to(torch.float32),
        topk,
        num_experts,
        hidden_states.to(torch.float32),
        w13_ref,
        bias13.to(torch.float32),
        w2_ref,
        bias2.to(torch.float32),
        alpha,
        beta,
        limit,
        "bf16",
        activation="swiglu",
        use_interleaved_layout=False,
    )

    from vllm.utils.flashinfer import flashinfer_cutlass_fused_moe

    # Swap halves to arrange as [w3; w1] (kernel expectation)
    w1_w, w3_w = torch.chunk(w13_q, 2, dim=1)
    w13_q_swapped = torch.cat([w3_w, w1_w], dim=1)

    # SM90 mixed-input GEMM expects weights/scales in an interleaved layout;
    # without it the FP4->BF16 LUT reads bytes from wrong positions for K>128.
    from flashinfer.fused_moe import (
        interleave_moe_scales_for_sm90_mixed_gemm,
        interleave_moe_weights_for_sm90_mixed_gemm,
    )

    w13_q_swapped = interleave_moe_weights_for_sm90_mixed_gemm(
        w13_q_swapped, quant_type="fp4"
    )
    w2_q = interleave_moe_weights_for_sm90_mixed_gemm(w2_q, quant_type="fp4")

    b1, b3 = torch.chunk(bias13.to(torch.float32), 2, dim=-1)
    w13_b = torch.cat([b3, b1], dim=-1).to(torch.bfloat16)

    w1_s, w3_s = torch.chunk(w13_scale, 2, dim=1)
    w13_s = torch.cat([w3_s, w1_s], dim=1)
    w13_s_inter = interleave_moe_scales_for_sm90_mixed_gemm(w13_s)
    w2_s_inter = interleave_moe_scales_for_sm90_mixed_gemm(w2_scale)

    routing_weights = torch.nn.functional.softmax(
        router_logits, dim=1, dtype=torch.float32
    )
    token_final_scales, token_selected_experts = torch.topk(
        routing_weights, topk, dim=-1
    )
    token_final_scales = token_final_scales / token_final_scales.sum(
        dim=-1, keepdim=True
    )
    token_selected_experts = token_selected_experts.to(torch.int).contiguous()

    out = torch.empty_like(hidden_states, dtype=torch.bfloat16)
    if alpha is not None:
        alpha = torch.full((num_experts,), alpha, device=hidden_states.device)
    if beta is not None:
        beta = torch.full((num_experts,), beta, device=hidden_states.device)
    if limit is not None:
        limit = torch.full((num_experts,), limit, device=hidden_states.device)

    _ = flashinfer_cutlass_fused_moe(
        input=hidden_states,
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        fc1_expert_weights=w13_q_swapped,
        fc2_expert_weights=w2_q,
        output_dtype=torch.bfloat16,
        output=out,
        quant_scales=[w13_s_inter.to(torch.uint8), w2_s_inter.to(torch.uint8)],
        fc1_expert_biases=w13_b,
        fc2_expert_biases=bias2.to(torch.bfloat16),
        swiglu_alpha=alpha,
        swiglu_beta=beta,
        swiglu_limit=limit,
        tp_size=1,
        tp_rank=0,
        ep_size=1,
        ep_rank=0,
        use_w4_group_scaling=True,
    )

    # Allow some mismatch due to MXFP4 quantization
    check_accuracy(ref, out, atol=0, rtol=0.3, percent=0.8)


@pytest.mark.parametrize("topk", [1, 4])
@pytest.mark.parametrize("num_experts", [32])
@pytest.mark.parametrize("num_tokens", [1, 128])
@pytest.mark.parametrize("intermediate_size,hidden_size", [(3072, 3072)])
@pytest.mark.parametrize("alpha,beta,limit", [(1.0, 1.0, None), (1.702, 1.0, 7.0)])
@pytest.mark.skipif(
    not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
        and has_flashinfer()
    ),
    reason="NVIDIA GPU sm100 and flashinfer are required for this test",
)
def test_flashinfer_cutlass_mxfp4_mxfp8_fused_moe(
    topk: int,
    num_experts: int,
    num_tokens: int,
    intermediate_size: int,
    hidden_size: int,
    alpha: float | None,
    beta: float | None,
    limit: float | None,
):
    torch.manual_seed(42)
    device = "cuda:0"

    # Inputs
    hidden_states = torch.randn(
        num_tokens, hidden_size, device=device, dtype=torch.bfloat16
    )
    # Float weights in w13 format [w1; w3]
    w13 = (
        torch.randn(
            num_experts,
            2 * intermediate_size,
            hidden_size,
            device=device,
            dtype=torch.bfloat16,
        )
        / 10
    )
    w2 = (
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            device=device,
            dtype=torch.bfloat16,
        )
        / 10
    )
    # Bias contiguous [b1; b3]
    bias13 = (
        torch.randn(
            num_experts, 2 * intermediate_size, device=device, dtype=torch.bfloat16
        )
        * 10
    )
    bias2 = (
        torch.randn(num_experts, hidden_size, device=device, dtype=torch.bfloat16) * 10
    )
    router_logits = torch.rand(
        num_tokens, num_experts, dtype=torch.float32, device=device
    )

    # Quantize weights to MXFP4 per expert (SM100 path)
    from flashinfer import mxfp4_quantize

    def quant_mxfp4_batches(a: torch.Tensor, e: int):
        qs, sfs = [], []
        for i in range(e):
            q, sf = mxfp4_quantize(a[i].cuda())
            qs.append(q)
            sfs.append(sf)
        return torch.stack(qs), torch.stack(sfs)

    def dequant_mxfp4_batches(mat_fp4: torch.Tensor, scale_tensor: torch.Tensor):
        num_batches = mat_fp4.size(0)
        scale_tensor = scale_tensor.view(num_batches, -1)
        from flashinfer import mxfp4_dequantize

        return torch.stack(
            [
                mxfp4_dequantize(mat_fp4[b, :, :], scale_tensor[b, :])
                for b in range(num_batches)
            ]
        )

    w13_q, w13_scale = quant_mxfp4_batches(w13, num_experts)
    w2_q, w2_scale = quant_mxfp4_batches(w2, num_experts)

    # Reference result using dequantized tensors and reference_moe
    w13_ref = (
        dequant_mxfp4_batches(
            w13_q.view(torch.uint8), w13_scale.view(torch.uint8).reshape(-1)
        )
        .to(torch.float32)
        .reshape(num_experts, 2 * intermediate_size, hidden_size)
        .to(device)
    )
    w2_ref = (
        dequant_mxfp4_batches(
            w2_q.view(torch.uint8), w2_scale.view(torch.uint8).reshape(-1)
        )
        .to(torch.float32)
        .reshape(num_experts, hidden_size, intermediate_size)
        .to(device)
    )

    # Quantize activations for SM100 path and dequantize for reference
    hidden_states_q, hidden_states_sf = mxfp8_quantize(hidden_states, True, 32)
    # Reference uses BF16 input but quantizes intermediate activation to MXFP8
    ref = reference_moe(
        router_logits.to(torch.float32),
        topk,
        num_experts,
        hidden_states.to(torch.float32),
        w13_ref,
        bias13.to(torch.float32),
        w2_ref,
        bias2.to(torch.float32),
        alpha,
        beta,
        limit,
        "mxfp8",
        activation="swiglu",
        use_interleaved_layout=False,
    )

    # Prepare inputs for FlashInfer CUTLASS fused MoE
    from vllm.utils.flashinfer import flashinfer_cutlass_fused_moe

    # Swap halves to arrange as [w3; w1] (kernel expectation)
    w1_w, w3_w = torch.chunk(w13_q, 2, dim=1)
    w13_q_swapped = torch.cat([w3_w, w1_w], dim=1)

    # Swap scales halves to match swapped weights
    s1, s3 = torch.chunk(w13_scale, 2, dim=1)
    w13_scale_swapped = torch.cat([s3, s1], dim=1)

    b1, b3 = torch.chunk(bias13.to(torch.float32), 2, dim=-1)
    w13_b = torch.cat([b3, b1], dim=-1).to(torch.bfloat16)

    # Build routing for kernel
    routing_weights = torch.nn.functional.softmax(
        router_logits, dim=1, dtype=torch.float32
    )
    token_final_scales, token_selected_experts = torch.topk(
        routing_weights, topk, dim=-1
    )
    token_final_scales = token_final_scales / token_final_scales.sum(
        dim=-1, keepdim=True
    )
    token_selected_experts = token_selected_experts.to(torch.int).contiguous()

    out = torch.empty_like(hidden_states, dtype=torch.bfloat16)
    if alpha is not None:
        alpha_t = torch.full((num_experts,), alpha, device=hidden_states.device)
    else:
        alpha_t = None
    if beta is not None:
        beta_t = torch.full((num_experts,), beta, device=hidden_states.device)
    else:
        beta_t = None
    if limit is not None:
        limit_t = torch.full((num_experts,), limit, device=hidden_states.device)
    else:
        limit_t = None

    # Quant scales for SM100 MXFP8+MXFP4 path
    fake_input_scale = torch.ones(num_experts, device=device)
    quant_scales = [
        w13_scale_swapped.view(torch.int32),
        fake_input_scale,
        w2_scale.view(torch.int32),
        fake_input_scale,
    ]

    _ = flashinfer_cutlass_fused_moe(
        input=hidden_states_q,
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        fc1_expert_weights=w13_q_swapped.contiguous().view(torch.long),
        fc2_expert_weights=w2_q.contiguous().view(torch.long),
        output_dtype=torch.bfloat16,
        output=out,
        quant_scales=quant_scales,
        fc1_expert_biases=w13_b,
        fc2_expert_biases=bias2.to(torch.bfloat16),
        swiglu_alpha=alpha_t,
        swiglu_beta=beta_t,
        swiglu_limit=limit_t,
        tp_size=1,
        tp_rank=0,
        ep_size=1,
        ep_rank=0,
        use_mxfp8_act_scaling=True,
        input_sf=hidden_states_sf,
    )

    # Allow some mismatch due to MXFP4 quantization
    check_accuracy(ref, out, atol=0, rtol=0.3, percent=0.8)


@pytest.mark.parametrize(
    ("backend_name", "interleaves_weights"),
    [
        ("FLASHINFER_CUTLASS_MXFP4_MXFP8", False),
        ("FLASHINFER_CUTLASS_MXFP4_BF16", True),
    ],
)
@pytest.mark.skipif(not has_flashinfer(), reason="flashinfer is required")
def test_convert_standard_mxfp4_weights_for_flashinfer_cutlass(
    monkeypatch, backend_name, interleaves_weights
):
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_weight_to_mxfp4_moe_kernel_format,
    )

    w13 = torch.arange(16, dtype=torch.uint8).reshape(1, 4, 4)
    w2 = torch.arange(8, dtype=torch.uint8).reshape(1, 4, 2)
    w13_scale = torch.arange(8, dtype=torch.uint8).reshape(1, 4, 2)
    w2_scale = torch.arange(4, dtype=torch.uint8).reshape(1, 4, 1)
    w13_bias = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    w2_bias = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    interleaved_weights = []
    interleaved_scales = []

    def record_weight_interleave(weight, quant_type):
        assert quant_type == "fp4"
        interleaved_weights.append(weight.clone())
        return weight

    def record_scale_interleave(scale):
        interleaved_scales.append(scale.clone())
        return scale

    monkeypatch.setattr("flashinfer.block_scale_interleave", record_scale_interleave)
    monkeypatch.setattr(
        "flashinfer.fused_moe.interleave_moe_weights_for_sm90_mixed_gemm",
        record_weight_interleave,
    )
    monkeypatch.setattr(
        "flashinfer.fused_moe.interleave_moe_scales_for_sm90_mixed_gemm",
        record_scale_interleave,
    )
    converted = convert_weight_to_mxfp4_moe_kernel_format(
        getattr(Mxfp4MoeBackend, backend_name),
        types.SimpleNamespace(),
        w13,
        w2,
        w13_scale,
        w2_scale,
        w13_bias,
        w2_bias,
    )

    expected_w13 = torch.cat([w13[:, 2:], w13[:, :2]], dim=1)
    expected_w13_scale = torch.cat([w13_scale[:, 2:], w13_scale[:, :2]], dim=1)
    torch.testing.assert_close(converted[0], expected_w13)
    torch.testing.assert_close(converted[1], w2)
    torch.testing.assert_close(converted[2], expected_w13_scale)
    torch.testing.assert_close(converted[3], w2_scale)
    expected_w13_bias = torch.cat([w13_bias[:, 2:], w13_bias[:, :2]], dim=1).to(
        torch.bfloat16
    )
    torch.testing.assert_close(converted[4], expected_w13_bias)
    torch.testing.assert_close(converted[5], w2_bias.to(torch.bfloat16))

    if interleaves_weights:
        assert len(interleaved_weights) == 2
        torch.testing.assert_close(interleaved_weights[0], expected_w13)
        torch.testing.assert_close(interleaved_weights[1], w2)
    else:
        assert not interleaved_weights
    assert len(interleaved_scales) == 2
    torch.testing.assert_close(interleaved_scales[0], expected_w13_scale)
    torch.testing.assert_close(interleaved_scales[1], w2_scale)


def test_gpt_oss_quant_config_supplies_clamped_swiglu_params():
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
    from vllm.model_executor.layers.quantization.mxfp4 import GptOssMxfp4MoEMethod

    fake_method = types.SimpleNamespace(
        moe=None,
        mxfp4_backend=Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
        w13_precision_config=None,
        w2_precision_config=None,
    )
    fake_layer = types.SimpleNamespace(
        w13_weight_scale=torch.zeros(2, 4, 2, dtype=torch.uint8),
        w2_weight_scale=torch.zeros(2, 4, 2, dtype=torch.uint8),
    )

    quant_config = GptOssMxfp4MoEMethod.get_fused_moe_quant_config(
        fake_method, fake_layer
    )

    assert quant_config is not None
    assert quant_config.gemm1_alpha == 1.702
    assert quant_config.gemm1_beta == 1.0
    assert quant_config.gemm1_clamp_limit == 7.0


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="CUDA is required for FlashInferExperts parameter storage",
)
@pytest.mark.parametrize("supplied", [False, True])
def test_flashinfer_experts_swiglu_params_follow_quant_config(supplied: bool):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
        mxfp4_w4a16_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (
        FlashInferExperts,
    )

    num_experts, intermediate_size, hidden_size = 2, 128, 256
    w1_scale = torch.zeros(
        (num_experts, 2 * intermediate_size, hidden_size // 32),
        dtype=torch.uint8,
        device="cuda",
    )
    w2_scale = torch.zeros(
        (num_experts, hidden_size, intermediate_size // 32),
        dtype=torch.uint8,
        device="cuda",
    )
    extra = (
        {"gemm1_alpha": 0.5, "gemm1_beta": 0.25, "gemm1_clamp_limit": 3.0}
        if supplied
        else {}
    )
    quant_config = mxfp4_w4a16_moe_quant_config(
        w1_scale=w1_scale, w2_scale=w2_scale, **extra
    )
    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=1,
        hidden_dim=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device="cuda",
        routing_method=RoutingMethodType.TopK,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
    )
    experts = FlashInferExperts(moe_config=moe_config, quant_config=quant_config)

    if supplied:
        for name, value in (
            ("gemm1_alpha", 0.5),
            ("gemm1_beta", 0.25),
            ("gemm1_clamp_limit", 3.0),
        ):
            parameter = getattr(experts, name)
            assert isinstance(parameter, torch.Tensor)
            assert parameter.dtype == torch.float32
            assert parameter.shape == (num_experts,)
            torch.testing.assert_close(
                parameter.cpu(),
                torch.full((num_experts,), value, dtype=torch.float32),
            )
    else:
        assert experts.gemm1_alpha is None
        assert experts.gemm1_beta is None
        assert experts.gemm1_clamp_limit is None


@pytest.mark.parametrize("topk", [1, 4])
@pytest.mark.parametrize("num_experts", [32])
@pytest.mark.parametrize("num_tokens", [1, 128])
@pytest.mark.parametrize("intermediate_size,hidden_size", [(3072, 3072)])
@pytest.mark.parametrize("is_gated", [True], ids=["gated"])
@pytest.mark.skipif(
    not TRTLLM_GEN_MXFP8_AVAILABLE,
    reason="nvidia gpu and compute capability sm100 is required for this test",
)
def test_trtllm_gen_mxfp8_block_scale_moe(
    topk: int,
    num_experts: int,
    num_tokens: int,
    intermediate_size: int,
    hidden_size: int,
    is_gated: bool,
):
    torch.manual_seed(42)
    device = "cuda:0"

    inter_size = intermediate_size * (2 if is_gated else 1)

    hidden_states = (
        torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16) / 20
    )
    w13 = (
        torch.randn(
            num_experts,
            inter_size,
            hidden_size,
            device=device,
            dtype=torch.bfloat16,
        )
        / 20
    )
    w2 = (
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            device=device,
            dtype=torch.bfloat16,
        )
        / 20
    )
    router_logits = torch.rand(
        num_tokens, num_experts, dtype=torch.float32, device=device
    )
    router_logits_kernel = router_logits.to(torch.bfloat16)

    # Quantize weights to MXFP8 and normalize scales to [E, M, K//32].
    w13_q, w13_scale = mxfp8_quantize(w13, is_sf_swizzled_layout=False)
    w2_q, w2_scale = mxfp8_quantize(w2, is_sf_swizzled_layout=False)
    if w13_scale.ndim == 1:
        w13_scale = w13_scale.view(
            num_experts,
            inter_size,
            hidden_size // 32,
        )
    if w2_scale.ndim == 1:
        w2_scale = w2_scale.view(num_experts, hidden_size, intermediate_size // 32)

    # Quantize activations to MXFP8.
    hidden_states_q, hidden_states_scale = mxfp8_quantize(
        hidden_states, is_sf_swizzled_layout=False
    )
    if hidden_states_scale.ndim == 1:
        hidden_states_scale = hidden_states_scale.view(num_tokens, hidden_size // 32)

    # Reference output using dequantized tensors + MXFP8 intermediate quantization.
    w13_ref = mxfp8_dequantize(w13_q, w13_scale).to(torch.float32)
    w2_ref = mxfp8_dequantize(w2_q, w2_scale).to(torch.float32)
    hidden_states_ref = mxfp8_dequantize(hidden_states_q, hidden_states_scale).to(
        torch.float32
    )
    bias13 = torch.zeros(
        num_experts,
        intermediate_size * (2 if is_gated else 1),
        device=device,
    )
    bias2 = torch.zeros(num_experts, hidden_size, device=device)
    ref = reference_moe(
        router_logits_kernel.to(torch.float32),
        topk,
        num_experts,
        hidden_states_ref,
        w13_ref,
        bias13,
        w2_ref,
        bias2,
        alpha=1.0,
        beta=0.0,
        limit=None,
        act_type="mxfp8",
        activation="swiglu" if is_gated else "relu2",
        use_interleaved_layout=False,
    )

    # Shuffle weights/scales with the same indexed layout used by TRTLLM kernels.
    epilogue_tile_m = 128
    gemm1_weights_shuffled = []
    gemm1_scales_shuffled = []
    gemm2_weights_shuffled = []
    gemm2_scales_shuffled = []
    for i in range(num_experts):
        w13_rows = intermediate_size * (2 if is_gated else 1)
        w13_interleaved = w13_q[i].clone().reshape(w13_rows, -1)
        w13_scale_interleaved = w13_scale[i].clone().reshape(w13_rows, -1)
        if is_gated:
            w13_interleaved = reorder_rows_for_gated_act_gemm(w13_interleaved)
            w13_scale_interleaved = reorder_rows_for_gated_act_gemm(
                w13_scale_interleaved
            )
        gemm1_weights_shuffled.append(
            shuffle_matrix_a(w13_interleaved.view(torch.uint8), epilogue_tile_m)
            .contiguous()
            .view(w13_q.dtype)
        )
        gemm2_weights_shuffled.append(
            shuffle_matrix_a(w2_q[i].view(torch.uint8), epilogue_tile_m)
            .contiguous()
            .view(w2_q.dtype)
        )

        gemm1_scales_shuffled.append(
            shuffle_matrix_sf_a(
                w13_scale_interleaved.view(torch.uint8).reshape(w13_rows, -1),
                epilogue_tile_m,
            )
            .contiguous()
            .view(w13_scale.dtype)
        )
        gemm2_scales_shuffled.append(
            shuffle_matrix_sf_a(
                w2_scale[i].view(torch.uint8).reshape(hidden_size, -1), epilogue_tile_m
            )
            .contiguous()
            .view(w2_scale.dtype)
        )

    out = trtllm_fp8_block_scale_moe(
        routing_logits=router_logits_kernel,
        routing_bias=None,
        hidden_states=hidden_states_q,
        hidden_states_scale=hidden_states_scale,
        gemm1_weights=torch.stack(gemm1_weights_shuffled),
        gemm1_weights_scale=torch.stack(gemm1_scales_shuffled),
        gemm2_weights=torch.stack(gemm2_weights_shuffled),
        gemm2_weights_scale=torch.stack(gemm2_scales_shuffled),
        num_experts=num_experts,
        top_k=topk,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate_size,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=None,
        routing_method_type=1,  # renormalize routing
        use_shuffled_weight=True,
        weight_layout=0,  # MajorK
        fp8_quantization_type=Fp8QuantizationType.MxFp8,
    )

    # Block-scale MXFP8 kernels are approximate; require majority close.
    check_accuracy(ref, out, atol=0.1, rtol=0.85, percent=0.8)


# -----------------------------------------------------------------------------
# ROCm Oracle-based kernel execution tests
# -----------------------------------------------------------------------------
class RocmBackendConfig(TypedDict):
    activation: str
    rtol: float
    percent: float
    requires_aiter: bool
    requires_gfx950: bool
    requires_gfx1250: NotRequired[bool]
    requires_gfx942: NotRequired[bool]
    interleaved_layout: NotRequired[bool]
    act_type: NotRequired[str]


# TODO: Further tighten the accuracy threshold.
# - More accurate ref moe to include activation quantization
# - Check aiter kernel accuracy. E.g., quant / dequant details.
ROCM_BACKEND_CONFIGS: dict[str, RocmBackendConfig] = {
    "TRITON": {
        "activation": "SWIGLUOAI",
        "rtol": 0.3,
        "percent": 0.95,
        "requires_aiter": False,
        "requires_gfx950": False,
    },
    "TRITON_UNFUSED": {
        "activation": "SWIGLUOAI",
        "rtol": 0.3,
        "percent": 0.95,
        "requires_aiter": False,
        "requires_gfx950": False,
    },
    "AITER_MXFP4_BF16": {
        "activation": "SWIGLUOAI",
        "rtol": 0.1,
        "percent": 0.7,
        "requires_aiter": True,
        "requires_gfx950": True,
    },
    "AITER_TRITON_MXFP4_BF16": {
        "activation": "SILU",
        "rtol": 0.3,
        "percent": 0.95,
        "requires_aiter": True,
        "requires_gfx950": False,
        "interleaved_layout": True,
    },
    "AITER_MXFP4_FP8": {
        "activation": "SWIGLUOAI",
        "rtol": 0.5,
        "percent": 0.9,
        "requires_aiter": True,
        "requires_gfx950": True,
    },
    "AITER_MXFP4_MXFP8": {
        "activation": "SWIGLUOAI",
        "act_type": "mxfp8",
        "rtol": 0.1,
        "percent": 0.9,
        "requires_aiter": True,
        "requires_gfx950": True,
    },
    "AITER_MXFP4_MXFP4": {
        "activation": "SILU",
        "act_type": "mxfp4",
        "rtol": 1.0,
        "percent": 0.8,
        "requires_aiter": True,
        "requires_gfx950": True,
    },
    "AITER_TRITON_MXFP4_MXFP4": {
        "activation": "SILU",
        "act_type": "mxfp4",
        "rtol": 1.0,
        "percent": 0.8,
        "requires_aiter": True,
        "requires_gfx950": False,
        "requires_gfx1250": True,
    },
}


@pytest.mark.parametrize("backend_name", list(ROCM_BACKEND_CONFIGS.keys()))
@pytest.mark.parametrize("topk", [4])
@pytest.mark.parametrize("num_experts", [8])
@pytest.mark.parametrize("num_tokens,hidden_size,intermediate_size", [(16, 256, 256)])
@pytest.mark.parametrize("ep_size", [1, 2])
@pytest.mark.skipif(
    not ROCM_AVAILABLE,
    reason="ROCm is required for this test",
)
@torch.inference_mode()
def test_rocm_mxfp4_moe_oracle(
    backend_name: str,
    topk: int,
    num_experts: int,
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    ep_size: int,
    monkeypatch: pytest.MonkeyPatch,
):
    """Test ROCm MXFP4 MoE using oracle functions.

    This test validates that the oracle functions work end-to-end:
    - select_mxfp4_moe_backend() selects a valid backend
    - convert_gpt_oss_weight_to_mxfp4_moe_kernel_format() converts weights without error
    - make_mxfp4_moe_quant_config() builds a valid quant config
    - make_mxfp4_moe_kernel() creates a kernel that runs without error
    - The kernel output is within accuracy tolerance of reference

    With ep_size > 1 the kernel holds rank 0's experts only and gets an expert
    map; this checks routed-experts capture under expert parallelism.
    """
    config = ROCM_BACKEND_CONFIGS[backend_name]

    # Check platform requirements
    if not ROCM_TRITON_KERNELS_AVAILABLE:
        pytest.skip("triton_kernels required for quantization")
    if config["requires_aiter"] and not ROCM_AITER_AVAILABLE:
        pytest.skip(f"Backend {backend_name} requires AITER")
    if config["requires_gfx950"] and not ROCM_GFX950:
        pytest.skip(f"Backend {backend_name} requires GFX950")
    if config.get("requires_gfx1250") and not ROCM_GFX1250:
        pytest.skip(f"Backend {backend_name} requires GFX1250")

    import vllm.distributed.parallel_state as ps
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEExpertsMonolithic,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        backend_to_kernel_cls,
        convert_gpt_oss_weight_to_mxfp4_moe_kernel_format,
        make_mxfp4_moe_kernel,
        make_mxfp4_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
        RoutedExpertsSink,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    # Initialize workspace manager (needed for modular kernels)
    init_workspace_manager(torch.accelerator.current_device_index())

    # Set up the TP Group to prevent failure on should_use_cdna4_mx_scale_swizzle check
    monkeypatch.setattr(ps, "_TP", types.SimpleNamespace(world_size=1))

    # AITER must be enabled or aiter_mxfp4_w4a8_moe asserts before dispatch.
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)

    # Map string to enum
    backend = Mxfp4MoeBackend[backend_name]

    # Get experts class from oracle
    experts_cls_list = backend_to_kernel_cls(backend)
    if experts_cls_list is None or len(experts_cls_list) == 0:
        pytest.skip(f"Backend {backend_name} not available")

    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    # Use first experts class
    experts_cls = experts_cls_list[0]

    # Under EP this rank holds the first num_experts / ep_size experts.
    num_local_experts = num_experts // ep_size
    parallel_config = FusedMoEParallelConfig.make_no_parallel()
    expert_map = None
    if ep_size > 1:
        parallel_config = replace(parallel_config, ep_size=ep_size, use_ep=True)
        if not (
            issubclass(experts_cls, FusedMoEExpertsMonolithic)
            and experts_cls._supports_parallel_config(parallel_config)
        ):
            pytest.skip(f"Backend {backend_name} has no monolithic EP path")
        expert_map = torch.full((num_experts,), -1, dtype=torch.int32, device="cuda:0")
        expert_map[:num_local_experts] = torch.arange(
            num_local_experts, dtype=torch.int32
        )

    torch.manual_seed(42)
    dtype = torch.bfloat16
    device = "cuda:0"

    # Create MoE config with Renormalize routing (required by monolithic kernels)
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig

    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=num_local_experts,
        num_logical_experts=num_experts,
        moe_parallel_config=parallel_config,
        activation=MoEActivation[config["activation"]],
        in_dtype=dtype,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
    )

    # Create float weights in checkpoint format:
    # w13: [num_local_experts, 2*intermediate_size, hidden_size]
    # w2: [num_local_experts, hidden_size, intermediate_size]
    w13_float = torch.randn(
        num_local_experts,
        2 * intermediate_size,
        hidden_size,
        dtype=dtype,
        device=device,
    )
    w2_float = torch.randn(
        num_local_experts, hidden_size, intermediate_size, dtype=dtype, device=device
    )

    # dynamic_mxfp4_quant expects 2D input, so reshape 3D weights
    # w13: [E, 2*I, H] -> [E*2*I, H] -> quantize -> [E, 2*I, H//2]
    # w2: [E, H, I] -> [E*H, I] -> quantize -> [E, H, I//2]
    w13_2d = w13_float.reshape(-1, hidden_size)
    w13_quant_2d, w13_scale_2d = dynamic_mxfp4_quant(w13_2d)
    w13_quant = w13_quant_2d.reshape(num_local_experts, 2 * intermediate_size, -1)
    w13_scale = w13_scale_2d.reshape(num_local_experts, 2 * intermediate_size, -1)

    w2_2d = w2_float.reshape(-1, intermediate_size)
    w2_quant_2d, w2_scale_2d = dynamic_mxfp4_quant(w2_2d)
    w2_quant = w2_quant_2d.reshape(num_local_experts, hidden_size, -1)
    w2_scale = w2_scale_2d.reshape(num_local_experts, hidden_size, -1)

    # AITER conversion mutates checkpoint-format weights and scales in place.
    # Preserve their original layout for the reference calculation below.
    w13_quant_ref = w13_quant.clone()
    w13_scale_ref = w13_scale.clone()
    w2_quant_ref = w2_quant.clone()
    w2_scale_ref = w2_scale.clone()

    w13_bias = torch.randn(
        num_local_experts, 2 * intermediate_size, dtype=dtype, device=device
    )
    w2_bias = torch.randn(num_local_experts, hidden_size, dtype=dtype, device=device)

    # Create static input scales for W4A8 backend (AITER_MXFP4_FP8)
    w13_input_scale: torch.Tensor | None = None
    w2_input_scale: torch.Tensor | None = None
    if backend_name == "AITER_MXFP4_FP8":
        # Static FP8 scales: one scale per expert
        w13_input_scale = torch.ones(
            num_local_experts, dtype=torch.float32, device=device
        )
        w2_input_scale = torch.ones(
            num_local_experts, dtype=torch.float32, device=device
        )

    # Create mock layer for oracle functions
    class MockLayer:
        w13_weight: torch.Tensor
        w2_weight: torch.Tensor
        w13_weight_scale: torch.Tensor
        w2_weight_scale: torch.Tensor
        w13_input_scale: torch.Tensor | None
        w2_input_scale: torch.Tensor | None

    layer = MockLayer()
    layer.w13_weight = w13_quant
    layer.w2_weight = w2_quant
    layer.w13_weight_scale = w13_scale
    layer.w2_weight_scale = w2_scale
    layer.w13_input_scale = w13_input_scale
    layer.w2_input_scale = w2_input_scale

    # Convert weights using oracle
    w13_conv, w2_conv, w13_scale_conv, w2_scale_conv, w13_bias_conv, w2_bias_conv = (
        convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
            mxfp4_backend=backend,
            layer=layer,
            w13_weight=w13_quant,
            w2_weight=w2_quant,
            w13_weight_scale=w13_scale,
            w2_weight_scale=w2_scale,
            w13_bias=w13_bias,
            w2_bias=w2_bias,
        )
    )

    # Build quant config using oracle
    quant_config = make_mxfp4_moe_quant_config(
        mxfp4_backend=backend,
        w1_scale=w13_scale_conv,
        w2_scale=w2_scale_conv,
        w1_bias=w13_bias_conv,
        w2_bias=w2_bias_conv,
        a1_scale=w13_input_scale,
        a2_scale=w2_input_scale,
    )

    # Select activation based on backend
    activation_name = str(config["activation"])
    activation = MoEActivation[activation_name]

    # Build kernel using oracle
    assert quant_config is not None, "Failed to create quant config"
    with set_current_vllm_config(VllmConfig()):
        kernel = make_mxfp4_moe_kernel(
            moe_quant_config=quant_config,
            moe_config=moe_config,
            mxfp4_backend=backend,
            experts_cls=experts_cls,
            routing_tables=None,
        )

        # Create inputs
        x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
        router_logits = torch.randn(
            num_tokens, num_experts, dtype=torch.float32, device=device
        )
        topk_weights, topk_ids = torch.topk(router_logits, k=topk, dim=-1, sorted=True)
        topk_weights = torch.nn.functional.softmax(topk_weights, dim=-1)

        # Run kernel - use appropriate method based on impl type
        if kernel.is_monolithic:
            # Kernels that support routed-experts capture must report the
            # experts they routed each token to.
            captured: list[torch.Tensor] = []
            sink = None
            fused_experts = kernel.impl.fused_experts
            assert isinstance(fused_experts, FusedMoEExpertsMonolithic)
            if fused_experts.supports_routing_replay_capture():
                sink = RoutedExpertsSink(
                    moe_config, lambda ids: captured.append(ids.clone())
                )
            # Monolithic impl uses router_logits
            out = kernel.apply_monolithic(
                hidden_states=x,
                w1=w13_conv,
                w2=w2_conv,
                router_logits=router_logits,
                activation=activation,
                global_num_experts=num_experts,
                expert_map=expert_map,
                apply_router_weight_on_input=False,
                routing_sink=sink,
            )
            # Capture is the reason for the EP case, so it must not skip there.
            assert sink is not None or ep_size == 1
            if sink is not None:
                assert len(captured) == 1
                torch.testing.assert_close(
                    captured[0].sort(dim=-1).values.long(),
                    topk_ids.sort(dim=-1).values,
                )
        else:
            # Modular impl uses topk_weights and topk_ids
            out = kernel.apply(
                hidden_states=x,
                w1=w13_conv,
                w2=w2_conv,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=activation,
                global_num_experts=num_experts,
                expert_map=None,
                apply_router_weight_on_input=False,
            )

    assert isinstance(out, torch.Tensor)
    # Verify output is valid (no NaN/Inf) and has expected shape
    assert out.shape == (num_tokens, hidden_size), f"Unexpected shape: {out.shape}"
    assert not torch.any(torch.isnan(out)), "Output contains NaN"
    assert not torch.any(torch.isinf(out)), "Output contains Inf"

    # Verify output has reasonable magnitude (not all zeros)
    assert out.abs().max() > 0.01, "Output is effectively zero"

    if ep_size > 1:
        # One rank's partial sum has no single-rank reference.
        return

    # Dequantize weights for reference computation
    w13_dq = mxfp4_dequantize(w13_quant_ref.view(torch.uint8), w13_scale_ref)
    w2_dq = mxfp4_dequantize(w2_quant_ref.view(torch.uint8), w2_scale_ref)

    # Determine activation type and layout
    # SWIGLUOAI uses interleaved layout (gate/up alternating)
    # SILU uses chunked layout (first half gate, second half up)
    use_interleaved = bool(
        config.get("interleaved_layout", activation == MoEActivation.SWIGLUOAI)
    )
    if activation in [MoEActivation.SWIGLUOAI, MoEActivation.SILU]:
        act_name = "swiglu"
    else:
        act_name = "relu2"

    act_type = str(config.get("act_type", "bf16"))
    x_ref = x.to(torch.float32)
    if act_type == "mxfp8":
        # Dynamic MXFP8 activations: the kernel quantizes the input, so the
        # reference must see the same rounding.
        x_ref = mxfp8_dequantize(*_ref_mxfp8_quantize(x)).float()

    ref = reference_moe(
        router_logits,
        topk,
        num_experts,
        x_ref,
        w13_dq.to(torch.float32),
        w13_bias.to(torch.float32),
        w2_dq.to(torch.float32),
        w2_bias.to(torch.float32),
        alpha=1.702 if activation == MoEActivation.SWIGLUOAI else 1.0,
        beta=1.0 if activation == MoEActivation.SWIGLUOAI else 0.0,
        limit=7.0 if activation == MoEActivation.SWIGLUOAI else None,
        act_type=act_type,
        activation=act_name,
        use_interleaved_layout=use_interleaved,
    )

    # Compute and print accuracy statistics
    diff = (ref.float() - out.float()).abs()
    rel_diff = diff / (ref.float().abs() + 1e-6)

    print(f"\n[{backend_name}] Accuracy statistics:")
    print(
        f"  Reference: min={ref.min():.4f}, max={ref.max():.4f}, mean={ref.mean():.4f}"
    )
    print(
        f"  Output:    min={out.min():.4f}, max={out.max():.4f}, mean={out.mean():.4f}"
    )
    print(
        f"  Abs diff:  min={diff.min():.4f}, max={diff.max():.4f}, "
        f"mean={diff.mean():.4f}"
    )
    print(
        f"  Rel diff:  min={rel_diff.min():.4f}, max={rel_diff.max():.4f}, "
        f"mean={rel_diff.mean():.4f}"
    )

    # Check what percentage of values are within various tolerances
    for rtol in [0.1, 0.5, 1.0, 2.0]:
        within_tol = (diff <= rtol * out.float().abs()).float().mean()
        print(f"  Within rtol={rtol}: {within_tol * 100:.1f}%")

    # Check accuracy using per-backend thresholds
    check_accuracy(ref, out, atol=0.1, rtol=config["rtol"], percent=config["percent"])


_UNSET_SWIGLU = (None, None, None)


def _minimax_aiter_triton_mxfp4_bf16_layer(
    monkeypatch: pytest.MonkeyPatch,
    activation_name: str,
    quant_swiglu: tuple[float | None, float | None, float | None],
    model_swiglu: tuple[float | None, float | None, float | None],
    expected_swiglu: tuple[float, float, float | None],
) -> tuple[torch.Tensor, torch.Tensor]:
    """A MiniMax layer on `AITER_TRITON_MXFP4_BF16`, and the same layer in fp32
    from the dequantized weights, routed by vLLM's top-k.

    MiniMax-M2 and MiniMax-M3 route with an ungrouped sigmoid router and a
    correction bias (`RoutingMethodType.MiniMax2`), and MiniMax-M3 stores
    gate/up packed ([all gates; all ups], `SWIGLUOAI_UNINTERLEAVE`). Each
    `*_swiglu` is (alpha, beta, clamp limit): what the quantization method
    forwards, what the model declares, and what the layer must use.
    """
    import vllm.distributed.parallel_state as ps
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        RoutingMethodType,
        get_routing_method_type,
    )
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
        AiterW4A16ExpertsMonolithic,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_weight_to_mxfp4_moe_kernel_format,
        make_mxfp4_moe_kernel,
        make_mxfp4_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
        grouped_topk,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    monkeypatch.setattr(ps, "_TP", types.SimpleNamespace(world_size=1))
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)

    num_experts, topk, num_tokens = 32, 4, 37
    # w13 is [E, 768, 512] and w2 is [E, 512, 384]: non-square on purpose.
    hidden_size, intermediate_size = 512, 384
    activation = MoEActivation[activation_name]
    backend = Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16
    routing_method = get_routing_method_type("sigmoid", topk, True, None, True)
    assert routing_method == RoutingMethodType.MiniMax2
    torch.manual_seed(0)
    device, dtype = "cuda", torch.bfloat16

    def quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        packed, scale = dynamic_mxfp4_quant(w.view(-1, w.shape[-1]))
        shape = (*w.shape[:-1], -1)
        return (
            packed.view(torch.uint8).view(shape),
            scale.view(torch.uint8).view(shape),
        )

    w13 = torch.randn(
        num_experts, 2 * intermediate_size, hidden_size, dtype=dtype, device=device
    )
    w13 *= 0.05
    # The up half is three times the gate half, so a gate/up mix-up shows.
    w13[:, intermediate_size:] *= 3.0
    w2 = torch.randn(
        num_experts, hidden_size, intermediate_size, dtype=dtype, device=device
    )
    w2 *= 0.05
    w13_q, w13_s = quantize(w13)
    w2_q, w2_s = quantize(w2)
    # The conversion rewrites the weights in place; dequantize them first.
    w13_dq = mxfp4_dequantize(w13_q, w13_s)
    w2_dq = mxfp4_dequantize(w2_q, w2_s)

    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    router_logits = 2.0 * torch.randn(num_tokens, num_experts, device=device)
    routing_kwargs: dict = dict(
        e_score_correction_bias=0.5 * torch.randn(num_experts, device=device),
        routed_scaling_factor=2.0,
    )
    topk_weights, topk_ids = grouped_topk(
        x,
        router_logits,
        topk,
        True,
        num_expert_group=1,
        topk_group=1,
        scoring_func="sigmoid",
        **routing_kwargs,
    )
    ids = topk_ids.long()
    alpha, beta, limit = expected_swiglu
    gate_up = torch.einsum("bsnk,bk->bsn", w13_dq[ids], x.float())
    act = swiglu(gate_up, alpha=alpha, beta=beta, limit=limit)
    ref = torch.einsum("bshn,bsn,bs->bh", w2_dq[ids], act, topk_weights.float())

    w13_conv, w2_conv, w13_scale, w2_scale, _, _ = (
        convert_weight_to_mxfp4_moe_kernel_format(
            mxfp4_backend=backend,
            layer=types.SimpleNamespace(activation=activation),
            w13_weight=w13_q,
            w2_weight=w2_q,
            w13_weight_scale=w13_s,
            w2_weight_scale=w2_s,
            activation=activation,
        )
    )
    quant_config = make_mxfp4_moe_quant_config(
        mxfp4_backend=backend,
        w1_scale=w13_scale,
        w2_scale=w2_scale,
        gemm1_alpha=quant_swiglu[0],
        gemm1_beta=quant_swiglu[1],
        swiglu_limit=quant_swiglu[2],
    )
    assert quant_config is not None
    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=activation,
        in_dtype=dtype,
        device=torch.device("cuda"),
        routing_method=routing_method,
        router_logits_dtype=torch.float32,
        swiglu_alpha=model_swiglu[0],
        swiglu_beta=model_swiglu[1],
        swiglu_limit=model_swiglu[2],
    )
    with set_current_vllm_config(VllmConfig()):
        kernel = make_mxfp4_moe_kernel(
            moe_quant_config=quant_config,
            moe_config=moe_config,
            experts_cls=AiterW4A16ExpertsMonolithic,
            mxfp4_backend=backend,
        )
        out = kernel.apply_monolithic(
            hidden_states=x,
            w1=w13_conv,
            w2=w2_conv,
            router_logits=router_logits,
            activation=activation,
            global_num_experts=num_experts,
            expert_map=None,
            apply_router_weight_on_input=False,
            routing_sink=None,
            **routing_kwargs,
        )
    assert isinstance(out, torch.Tensor)
    return out.float(), ref


@pytest.mark.parametrize(
    "activation_name,quant_swiglu,model_swiglu,expected_swiglu",
    [
        pytest.param(
            "SWIGLUOAI_UNINTERLEAVE",
            (1.702, 1.0, 7.0),
            _UNSET_SWIGLU,
            (1.702, 1.0, 7.0),
            id="minimax_m3",
        ),
        # A quantization method that forwards only the clamp limit.
        pytest.param(
            "SWIGLUOAI_UNINTERLEAVE",
            (None, None, 7.0),
            (1.702, 1.0, None),
            (1.702, 1.0, 7.0),
            id="swiglu_from_model_config",
        ),
        pytest.param(
            "SWIGLUOAI_UNINTERLEAVE",
            (1.702, None, 7.0),
            _UNSET_SWIGLU,
            (1.702, 0.0, 7.0),
            id="swiglu_without_residual",
        ),
        pytest.param(
            "SILU", _UNSET_SWIGLU, _UNSET_SWIGLU, (1.0, 0.0, None), id="minimax_m2"
        ),
    ],
)
@pytest.mark.skipif(
    not is_aiter_found_and_supported(),
    reason="Requires ROCm with a supported AITER install",
)
@torch.inference_mode()
def test_aiter_triton_mxfp4_bf16_minimax(
    activation_name: str,
    quant_swiglu: tuple[float | None, float | None, float | None],
    model_swiglu: tuple[float | None, float | None, float | None],
    expected_swiglu: tuple[float, float, float | None],
    monkeypatch: pytest.MonkeyPatch,
):
    out, ref = _minimax_aiter_triton_mxfp4_bf16_layer(
        monkeypatch, activation_name, quant_swiglu, model_swiglu, expected_swiglu
    )
    # bf16 kernel against fp32 reference: 0.0029 over 20 seeds per case. A
    # wrong alpha, residual, clamp, gate/up layout, router, correction bias or
    # scaling factor gives 0.086 or more; 0.015 is the log midpoint.
    relative_error = (out - ref).norm() / ref.norm()
    assert relative_error < 0.015, f"relative L2 error {relative_error:.4f}"


@pytest.mark.skipif(
    not is_aiter_found_and_supported(),
    reason="Requires ROCm with a supported AITER install",
)
@torch.inference_mode()
def test_aiter_triton_mxfp4_bf16_swigluoai_uninterleave_requires_clamp_limit(
    monkeypatch: pytest.MonkeyPatch,
):
    with pytest.raises(AssertionError, match="requires gemm1_clamp_limit"):
        _minimax_aiter_triton_mxfp4_bf16_layer(
            monkeypatch,
            "SWIGLUOAI_UNINTERLEAVE",
            (1.702, 1.0, None),
            _UNSET_SWIGLU,
            (1.702, 1.0, None),
        )


@pytest.mark.parametrize("intermediate_size_unpadded", [640, 704])
@pytest.mark.parametrize(
    ("backend_name", "activation_name"),
    [("AITER_MXFP4_MXFP4", "SILU"), ("AITER_MXFP4_BF16", "SWIGLUOAI")],
)
@pytest.mark.skipif(not ROCM_GFX950, reason="Requires GFX950")
@pytest.mark.skipif(not ROCM_AITER_AVAILABLE, reason="Requires AITER")
@torch.inference_mode()
def test_aiter_mxfp4_moe_pad_masks_only_padding(
    intermediate_size_unpadded: int,
    backend_name: str,
    activation_name: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """At MoE tp_size == 1 the MXFP4 MoE masks the padding and nothing else.

    The experts are stored 768 wide with zeros past the real width, so the
    layer computes the same function whether the kernel is told that the tail
    is padding or not. A pad that is doubled twice (once by vLLM, once inside
    AITER for the fused gate/up weight) masks live intermediate rows as well.
    640 stored at 768 is Qwen3.8 Flash Next's W4A4 shape at TP1 and under
    expert parallelism before the W4A4 intermediate was aligned to 128. The
    W4A16 case uses gpt-oss's interleaved, biased layout.
    """
    import vllm.distributed.parallel_state as ps
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        backend_to_kernel_cls,
        convert_gpt_oss_weight_to_mxfp4_moe_kernel_format,
        make_mxfp4_moe_kernel,
        make_mxfp4_moe_quant_config,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())
    monkeypatch.setattr(ps, "_TP", types.SimpleNamespace(world_size=1))
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)

    backend = Mxfp4MoeBackend[backend_name]
    activation = MoEActivation[activation_name]
    gpt_oss = backend == Mxfp4MoeBackend.AITER_MXFP4_BF16
    experts_cls = backend_to_kernel_cls(backend)[0]
    num_experts, topk, num_tokens = 8, 2, 64
    hidden_size, intermediate_size = 512, 768
    dtype, device = torch.bfloat16, "cuda:0"

    torch.manual_seed(0)
    w13 = torch.randn(
        num_experts, 2 * intermediate_size, hidden_size, dtype=dtype, device=device
    )
    w2 = torch.randn(
        num_experts, hidden_size, intermediate_size, dtype=dtype, device=device
    )
    w2[..., intermediate_size_unpadded:] = 0
    w13_bias = w2_bias = None
    if gpt_oss:
        # Checkpoint layout: gate/up rows interleaved, padding at the end.
        w13[:, 2 * intermediate_size_unpadded :] = 0
        w13_bias = torch.randn(
            num_experts, 2 * intermediate_size, dtype=torch.float32, device=device
        )
        w13_bias[:, 2 * intermediate_size_unpadded :] = 0
        w2_bias = torch.randn(
            num_experts, hidden_size, dtype=torch.float32, device=device
        )
    else:
        w13[:, intermediate_size_unpadded:intermediate_size] = 0
        w13[:, intermediate_size + intermediate_size_unpadded :] = 0
    w13_q, w13_scale = dynamic_mxfp4_quant(w13.reshape(-1, hidden_size))
    w2_q, w2_scale = dynamic_mxfp4_quant(w2.reshape(-1, intermediate_size))
    w13_q = w13_q.reshape(num_experts, 2 * intermediate_size, -1)
    w13_scale = w13_scale.reshape(num_experts, 2 * intermediate_size, -1)
    w2_q = w2_q.reshape(num_experts, hidden_size, -1)
    w2_scale = w2_scale.reshape(num_experts, hidden_size, -1)

    layer = types.SimpleNamespace(w13_input_scale=None, w2_input_scale=None)
    w13_q, w2_q, w13_scale, w2_scale, w13_bias, w2_bias = (
        convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
            mxfp4_backend=backend,
            layer=layer,
            w13_weight=w13_q,
            w2_weight=w2_q,
            w13_weight_scale=w13_scale,
            w2_weight_scale=w2_scale,
            w13_bias=w13_bias,
            w2_bias=w2_bias,
        )
    )
    weights = (w13_q, w2_q, w13_scale, w2_scale)
    weights_before = [w.clone() for w in weights]

    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    topk_weights, topk_ids = torch.topk(
        torch.randn(num_tokens, num_experts, dtype=torch.float32, device=device),
        k=topk,
        dim=-1,
    )
    topk_weights = torch.softmax(topk_weights, dim=-1)

    def run(unpadded: int) -> torch.Tensor:
        moe_config = FusedMoEConfig(
            num_experts=num_experts,
            experts_per_token=topk,
            hidden_dim=hidden_size,
            intermediate_size=intermediate_size,
            num_local_experts=num_experts,
            num_logical_experts=num_experts,
            moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
            activation=activation,
            in_dtype=dtype,
            device=device,
            routing_method=RoutingMethodType.Renormalize,
            intermediate_size_per_partition_unpadded=unpadded,
        )
        quant_config = make_mxfp4_moe_quant_config(
            mxfp4_backend=backend,
            w1_scale=w13_scale,
            w2_scale=w2_scale,
            w1_bias=w13_bias,
            w2_bias=w2_bias,
        )
        with set_current_vllm_config(VllmConfig()):
            kernel = make_mxfp4_moe_kernel(
                moe_quant_config=quant_config,
                moe_config=moe_config,
                mxfp4_backend=backend,
                experts_cls=experts_cls,
                routing_tables=None,
            )
            return kernel.apply(
                hidden_states=x,
                w1=w13_q,
                w2=w2_q,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=activation,
                global_num_experts=num_experts,
                expert_map=None,
                apply_router_weight_on_input=False,
            )

    padded = run(intermediate_size_unpadded)
    unpadded = run(intermediate_size)

    for before, after in zip(weights_before, weights):
        assert torch.equal(before, after), "the MoE op modified its weights"
    torch.testing.assert_close(padded, unpadded, atol=1e-2, rtol=1e-2)


ROCM_MXFP8_BACKEND_CONFIGS: dict[str, RocmBackendConfig] = {
    "AITER_TRITON_MXFP8_MXFP8": {
        "activation": "SILU",
        "rtol": 1e-2,
        "percent": 0.99,
        "requires_aiter": True,
        "requires_gfx950": False,
        "requires_gfx942": True,
    },
}


def _mxfp8_moe_reference(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    apply_router_weight_on_input: bool,
    activation,
) -> torch.Tensor:
    """`torch_experts` on dequantized weights, except the intermediate
    activation is rounded to MXFP8 before the second GEMM, like the kernel."""
    from vllm.model_executor.layers.fused_moe.activation import apply_moe_activation
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    out = torch.zeros(x.shape[0], w2.shape[1], dtype=torch.float32, device=x.device)
    for k in range(topk_ids.shape[1]):
        for e in topk_ids[:, k].unique().tolist():
            rows = (topk_ids[:, k] == e).nonzero().flatten()
            gate = topk_weights[rows, k].float().unsqueeze(1)
            xe = x[rows].float() * gate if apply_router_weight_on_input else x[rows]
            h = (xe.float() @ w13[e].float().T).to(torch.bfloat16)
            act = h.new_empty(h.shape[0], h.shape[1] // 2)
            apply_moe_activation(activation, act, h)
            act = mxfp8_dequantize(*mxfp8_e4m3_quantize(act)).float()
            y = act @ w2[e].float().T
            out[rows] += y if apply_router_weight_on_input else y * gate
    return out.to(x.dtype)


@pytest.mark.parametrize("backend_name", list(ROCM_MXFP8_BACKEND_CONFIGS.keys()))
@pytest.mark.parametrize(
    "routing_method_name,activation_name,topk,apply_router_weight_on_input",
    [
        ("Renormalize", "SILU", 4, False),
        ("RenormalizeNaive", "SILU", 4, False),
        ("MiniMax2", "SILU", 4, False),
        ("DeepSeekV3", "SILU", 4, False),
        ("Renormalize", "SWIGLUOAI", 4, False),
        ("MiniMax2", "SILU", 1, True),
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 37, 300])
@pytest.mark.skipif(not ROCM_AVAILABLE, reason="ROCm is required for this test")
@torch.inference_mode()
def test_rocm_mxfp8_moe_oracle(
    backend_name: str,
    routing_method_name: str,
    activation_name: str,
    topk: int,
    apply_router_weight_on_input: bool,
    num_tokens: int,
    monkeypatch: pytest.MonkeyPatch,
):
    """MXFP8 counterpart of `test_rocm_mxfp4_moe_oracle`: the oracle picks the
    backend and the assembled kernel matches `_mxfp8_moe_reference` on the
    dequantized weights, routed by vLLM's top-k functions."""
    config = ROCM_MXFP8_BACKEND_CONFIGS[backend_name]
    if config["requires_aiter"] and not ROCM_AITER_AVAILABLE:
        pytest.skip(f"Backend {backend_name} requires AITER")
    if config.get("requires_gfx942") and not ROCM_GFX942:
        pytest.skip(f"Backend {backend_name} requires GFX942")

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
        Fp8MoeBackend,
        convert_to_fp8_moe_kernel_format,
        make_fp8_moe_kernel,
        make_fp8_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp8 import (
        select_mxfp8_moe_backend,
    )
    from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
        RoutedExpertsSink,
    )
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        fused_topk,
    )
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
        grouped_topk,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    monkeypatch.setattr(rocm_aiter_ops, "_FMOE_ENABLED", True)

    # w13 is [E, 768, 512] and w2 is [E, 512, 384]: non-square on purpose.
    num_experts, hidden_size, intermediate_size = 16, 512, 384
    routing_method = RoutingMethodType[routing_method_name]
    activation = MoEActivation[activation_name]
    torch.manual_seed(42)
    device = "cuda:0"

    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=activation,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=routing_method,
        max_num_tokens=512,
    )
    backend, experts_cls = select_mxfp8_moe_backend(moe_config)
    assert backend == Fp8MoeBackend[backend_name]

    def quantize(*shape: int) -> tuple[torch.Tensor, torch.Tensor]:
        w = torch.randn(*shape, dtype=torch.bfloat16, device=device) / shape[-1] ** 0.5
        w_q, w_s = mxfp8_e4m3_quantize(w.view(-1, shape[-1]))
        return w_q.view(shape), w_s.view(torch.uint8).view(*shape[:-1], -1)

    w13_q, w13_s = quantize(num_experts, 2 * intermediate_size, hidden_size)
    w2_q, w2_s = quantize(num_experts, hidden_size, intermediate_size)
    # The conversion rewrites the weights in place; dequantize them first.
    w13_dq = mxfp8_dequantize(w13_q.clone(), w13_s).to(torch.bfloat16)
    w2_dq = mxfp8_dequantize(w2_q.clone(), w2_s).to(torch.bfloat16)
    w13, w2, w13_scale, w2_scale = convert_to_fp8_moe_kernel_format(
        experts_cls, torch.nn.Module(), w13_q, w2_q, w13_s, w2_s, None, None
    )
    quant_config = make_fp8_moe_quant_config(
        fp8_backend=backend,
        w1_scale=w13_scale,
        w2_scale=w2_scale,
        a1_scale=None,
        a2_scale=None,
        block_shape=[1, 32],
    )

    # MXFP8-representable input, so the kernel's input quantization is exact.
    x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    x = mxfp8_dequantize(*mxfp8_e4m3_quantize(x)).to(torch.bfloat16)
    router_logits = torch.randn(
        num_tokens, num_experts, dtype=torch.float32, device=device
    )
    routing_kwargs: dict = {}
    if routing_method in (RoutingMethodType.DeepSeekV3, RoutingMethodType.MiniMax2):
        groups = 4 if routing_method == RoutingMethodType.DeepSeekV3 else 1
        routing_kwargs = dict(
            num_expert_group=groups,
            topk_group=min(groups, 2),
            e_score_correction_bias=0.1 * torch.randn(num_experts, device=device),
            routed_scaling_factor=2.5,
        )
        topk_weights, topk_ids = grouped_topk(
            x, router_logits, topk, True, scoring_func="sigmoid", **routing_kwargs
        )
    else:
        topk_weights, topk_ids, _ = fused_topk(x, router_logits, topk, True)

    captured: list[torch.Tensor] = []
    sink = RoutedExpertsSink(moe_config, lambda ids: captured.append(ids.clone()))
    with set_current_vllm_config(VllmConfig()):
        kernel = make_fp8_moe_kernel(
            moe_quant_config=quant_config,
            moe_config=moe_config,
            experts_cls=experts_cls,
            fp8_backend=backend,
        )
        assert kernel.is_monolithic
        out = kernel.apply_monolithic(
            hidden_states=x,
            w1=w13,
            w2=w2,
            router_logits=router_logits,
            activation=activation,
            global_num_experts=num_experts,
            expert_map=None,
            apply_router_weight_on_input=apply_router_weight_on_input,
            routing_sink=sink,
            **routing_kwargs,
        )
        ref = _mxfp8_moe_reference(
            x,
            w13_dq,
            w2_dq,
            topk_weights,
            topk_ids,
            apply_router_weight_on_input,
            activation,
        )

    check_accuracy(ref, out, atol=1e-2, rtol=config["rtol"], percent=config["percent"])
    # Routed-experts capture reports the experts the reference routed to.
    assert len(captured) == 1
    torch.testing.assert_close(
        captured[0].long().sort(-1).values, topk_ids.long().sort(-1).values
    )


def test_mxfp8_e4m3fn_to_e4m3fnuz_keeps_values():
    """The fn -> fnuz weight conversion of gfx942 MXFP8 MoE is value-exact."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
        mxfp8_e4m3fn_to_e4m3fnuz,
    )

    gen = torch.Generator().manual_seed(0)
    bits = torch.randint(-128, 128, (4, 64, 64), dtype=torch.int8, generator=gen)
    bits[(bits & 0x7F) == 0x7F] = 0  # drop e4m3fn NaN encodings
    bits[0, 0, :8] = -128  # 0x80 is -0 in fn, NaN in fnuz
    w = bits.view(torch.float8_e4m3fn)
    scale = torch.randint(100, 150, (4, 64, 2), dtype=torch.uint8, generator=gen)
    scale[0, 0, 0], scale[0, 0, 1], scale[1, 0, 0] = 253, 254, 255

    ref = dequant_mxfp8_to_bf16(w.clone(), scale).float()
    w_fnuz, s_fnuz = mxfp8_e4m3fn_to_e4m3fnuz(w.clone(), scale)
    assert w_fnuz.dtype == torch.float8_e4m3fnuz
    assert not (w_fnuz.view(torch.int8) == -128).any()

    got = (
        w_fnuz.float().view(4, 64, 2, 32)
        * torch.exp2(s_fnuz.float() - 127).unsqueeze(-1)
    ).view(4, 64, 64)
    finite = (s_fnuz != 255).repeat_interleave(32, dim=-1)
    torch.testing.assert_close(got[finite], ref[finite], atol=0, rtol=0)
    # 253 -> 254 stays finite; 254 and 255 cannot be bumped and become NaN.
    assert s_fnuz[0, 0, 0] == 254
    assert s_fnuz[0, 0, 1] == 255 and s_fnuz[1, 0, 0] == 255


# -----------------------------------------------------------------------------
# MXFP4 size-rounding tests
# -----------------------------------------------------------------------------


@pytest.mark.skipif(not ROCM_AVAILABLE, reason="ROCm-specific test")
@pytest.mark.skipif(
    not is_aiter_found_and_supported(), reason="AITER is not installed or supported"
)
def test_aiter_mxfp4_bf16_silu_preserves_native_tp_shard():
    """Keep 128-aligned SiLU shards at their native widths."""
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
    )
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

    moe_parallel_config = replace(
        FusedMoEParallelConfig.make_no_parallel(),
        tp_size=8,
    )
    moe_config = FusedMoEConfig(
        num_experts=384,
        experts_per_token=6,
        hidden_dim=7168,
        intermediate_size=3072,
        num_local_experts=384,
        num_logical_experts=384,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=moe_parallel_config,
        in_dtype=torch.bfloat16,
    )
    method = object.__new__(Mxfp4MoEMethod)
    method.moe = moe_config
    method.mxfp4_backend = Mxfp4MoeBackend.AITER_MXFP4_BF16

    rounded_shape = method.maybe_roundup_sizes(
        hidden_size=7168,
        intermediate_size_per_partition=moe_config.intermediate_size_per_partition,
        act_dtype=torch.bfloat16,
        moe_parallel_config=moe_config.moe_parallel_config,
    )

    assert rounded_shape == (7168, 384)


# Emulation needs each per-partition dim rounded up to OCP_MX_BLOCK_SIZE (32);
# a non-block-aligned shard (e.g. GPT-OSS 2880 // 4 = 720) otherwise truncates
# the scale buffer and fails weight loading.
# NOTE: gated to ROCm since it is the emulation backend's current target;
# remove this skip if the backend is enabled on non-ROCm platforms.
@pytest.mark.skipif(not ROCM_AVAILABLE, reason="emulation backend targets ROCm")
@pytest.mark.parametrize(
    "hidden_size,intermediate_size,expected_hidden,expected_intermediate",
    [
        (2880, 720, 2880, 736),  # GPT-OSS TP=4 shard: 720 -> round_up(720, 32)
        (2880, 360, 2880, 384),  # GPT-OSS TP=8 shard: 360 -> 384
        (2880, 2880, 2880, 2880),  # already block-aligned: unchanged
        (90, 90, 96, 96),  # both dims unaligned
    ],
)
def test_mxfp4_emulation_rounds_up_to_block_size(
    hidden_size: int,
    intermediate_size: int,
    expected_hidden: int,
    expected_intermediate: int,
):
    """Emulation must block-align per-partition dims to OCP_MX_BLOCK_SIZE."""
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        mxfp4_round_up_hidden_size_and_intermediate_size,
    )
    from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import (
        OCP_MX_BLOCK_SIZE,
    )

    rounded_hidden, rounded_intermediate = (
        mxfp4_round_up_hidden_size_and_intermediate_size(
            Mxfp4MoeBackend.EMULATION, hidden_size, intermediate_size
        )
    )

    assert rounded_hidden == expected_hidden
    assert rounded_intermediate == expected_intermediate
    # The block-scale buffer (dim // OCP_MX_BLOCK_SIZE) must not floor-truncate.
    assert rounded_hidden % OCP_MX_BLOCK_SIZE == 0
    assert rounded_intermediate % OCP_MX_BLOCK_SIZE == 0


def test_select_mxfp4_moe_backend_raises_with_unsupported_reasons(
    monkeypatch: pytest.MonkeyPatch,
):
    """select_mxfp4_moe_backend() must raise NotImplementedError, with the
    collected per-backend unsupported reasons in the message, when no
    backend supports the requested deployment configuration.
    """
    import vllm.model_executor.layers.fused_moe.oracle.mxfp4 as mxfp4_oracle
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    class UnsupportedExperts:
        @staticmethod
        def is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        ):
            return False, f"unsupported reason for {cls.__name__}"

    monkeypatch.setattr(
        mxfp4_oracle, "backend_to_kernel_cls", lambda backend: [UnsupportedExperts]
    )
    monkeypatch.setattr(mxfp4_oracle, "_user_moe_activation_override", lambda: None)
    monkeypatch.setattr(current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)

    moe_config = FusedMoEConfig(
        num_experts=8,
        experts_per_token=2,
        hidden_dim=256,
        intermediate_size=256,
        num_local_experts=8,
        num_logical_experts=8,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device="cpu",
        routing_method=RoutingMethodType.Renormalize,
    )

    with pytest.raises(NotImplementedError, match="Unsupported reasons"):
        mxfp4_oracle.select_mxfp4_moe_backend(moe_config)


@pytest.mark.parametrize("override", [None, "mxfp8"])
def test_moe_activation_override_wins_over_checkpoint(monkeypatch, override):
    """An explicit `moe.activation`, `null` (BF16) included, overrides the
    checkpoint's activation."""
    import vllm.model_executor.layers.fused_moe.oracle.mxfp4 as mxfp4_oracle
    from vllm.config.quantization import QUANT_KEY_NAMES
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8StaticTensorSym,
    )

    key = None if override is None else QUANT_KEY_NAMES[override]
    monkeypatch.setattr(mxfp4_oracle, "_user_moe_activation_override", lambda: key)
    monkeypatch.setattr(
        mxfp4_oracle, "_user_moe_activation_override_is_set", lambda: True
    )
    assert mxfp4_oracle._resolve_activation_key(kFp8StaticTensorSym) == key


@pytest.mark.parametrize(
    "moe_backend,w4a4,supported,expected",
    [
        # The checkpoint's activation wins over BF16 backends listed first.
        ("auto", True, {"CUTLASS_MXFP4_MXFP4", "MARLIN"}, "CUTLASS_MXFP4_MXFP4"),
        # No W4A4 kernel: run at BF16 rather than another quantized activation.
        ("auto", True, {"FLASHINFER_TRTLLM_MXFP4_MXFP8", "MARLIN"}, "MARLIN"),
        ("marlin", True, {"MARLIN"}, "MARLIN"),
        # A BF16 checkpoint never gets its activations quantized.
        ("auto", False, {"CUTLASS_MXFP4_MXFP4", "MARLIN"}, "MARLIN"),
    ],
)
def test_select_mxfp4_moe_backend_respects_checkpoint_activation(
    monkeypatch: pytest.MonkeyPatch,
    moe_backend: str,
    w4a4: bool,
    supported: set[str],
    expected: str,
):
    """Activations run at the checkpoint's precision when a backend supports
    it and fall back to BF16 otherwise, never to a lower precision."""
    import vllm.model_executor.layers.fused_moe.oracle.mxfp4 as mxfp4_oracle
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp4Dynamic,
    )

    def backend_to_kernel_cls(backend):
        class Experts:
            @staticmethod
            def is_supported_config(*args):
                return backend.name in supported, None

        return [Experts]

    monkeypatch.setattr(mxfp4_oracle, "backend_to_kernel_cls", backend_to_kernel_cls)
    monkeypatch.setattr(mxfp4_oracle, "_user_moe_activation_override", lambda: None)
    moe_config = make_dummy_moe_config()
    moe_config.moe_backend = moe_backend

    backend, _ = mxfp4_oracle.select_mxfp4_moe_backend(
        moe_config, activation_key=kMxfp4Dynamic if w4a4 else None
    )

    assert backend.name == expected


def _dsv4_moe_config(monkeypatch, default_vllm_config, has_hash_routing, backend):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
    from vllm.platforms import rocm

    # Exercise both native MX and monolithic AITER selection on any ROCm device.
    monkeypatch.setattr(rocm, "on_gfx950", lambda: True)
    monkeypatch.setattr(rocm, "on_gfx1250", lambda: False)
    monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: True)
    monkeypatch.setattr(rocm_aiter_ops, "is_fused_moe_enabled", lambda: True)
    default_vllm_config.kernel_config.moe_backend = "triton"
    layer = FusedMoEFactory(
        num_experts=8,
        top_k=2,
        hidden_size=256,
        intermediate_size=256,
        params_dtype=torch.bfloat16,
        scoring_func="sqrtsoftplus",
        e_score_correction_bias=torch.zeros(8),
        hash_indices_table=(
            torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
            if has_hash_routing
            else None
        ),
        prefix="hash_routing_selection",
    )
    return layer, replace(layer.routed_experts.moe_config, moe_backend=backend)


@pytest.mark.skipif(not ROCM_AVAILABLE, reason="ROCm backend selection")
@pytest.mark.parametrize("has_hash_routing", [False, True])
@pytest.mark.parametrize(
    "backend,expected_experts",
    [
        ("aiter_triton_mxfp4_bf16", "AiterW4A16ExpertsMonolithic"),
        ("aiter", "AiterMxfp4Experts"),
        ("triton_unfused", "UnfusedOAITritonExperts"),
    ],
)
@override_parallel_groups(SingleRankGroup())
def test_hash_routing_backend_selection(
    default_vllm_config,
    monkeypatch,
    has_hash_routing,
    backend,
    expected_experts,
):
    """Hash tables reach backend selection and hash-capable kernels."""
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        select_deepseek_v4_mxfp4_moe_backend,
    )

    layer, config = _dsv4_moe_config(
        monkeypatch, default_vllm_config, has_hash_routing, backend
    )
    _, experts_cls = select_deepseek_v4_mxfp4_moe_backend(config)
    assert experts_cls is not None
    assert experts_cls.__name__ == expected_experts
    # Monolithic kernels route internally, so they read the table from the layer.
    assert (layer.routed_experts.hash_indices_table is not None) == has_hash_routing


@pytest.mark.skipif(not ROCM_AVAILABLE, reason="ROCm backend selection")
@override_parallel_groups(SingleRankGroup())
def test_hash_routing_rejects_monolithic_without_support(
    default_vllm_config, monkeypatch
):
    """A monolithic kernel that does not implement hash routing is rejected."""
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
        AiterW4A16ExpertsMonolithic,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        select_deepseek_v4_mxfp4_moe_backend,
    )

    monkeypatch.setattr(
        AiterW4A16ExpertsMonolithic,
        "_supports_hash_routing",
        staticmethod(lambda: False),
    )
    _, config = _dsv4_moe_config(
        monkeypatch, default_vllm_config, True, "aiter_triton_mxfp4_bf16"
    )
    with pytest.raises(ValueError, match="hash routing"):
        select_deepseek_v4_mxfp4_moe_backend(config)


@pytest.mark.skipif(not ROCM_AVAILABLE, reason="ROCm backend selection")
@pytest.mark.parametrize(
    "ep_config,has_hash_routing,rejection",
    [
        ({"use_ep": True, "ep_size": 8}, True, None),
        ({"use_ep": True, "ep_size": 8, "enable_eplb": True}, True, "parallel config"),
        ({"use_ep": True, "ep_size": 8, "dp_size": 2}, False, None),
        ({"use_ep": True, "ep_size": 8, "dp_size": 2}, True, "hash routing"),
        (
            {
                "use_ep": True,
                "ep_size": 8,
                "dp_size": 2,
                "all2all_backend": "deepep_high_throughput",
            },
            False,
            "parallel config",
        ),
    ],
    ids=["naive_ep", "eplb", "dp_ep_ag_rs", "dp_ep_hash_routing", "dp_ep_deepep"],
)
@override_parallel_groups(SingleRankGroup())
def test_aiter_w4a16_expert_parallel_selection(
    default_vllm_config, monkeypatch, ep_config, has_hash_routing, rejection
):
    """EP selects the AITER W4A16 monolithic kernel, on its own and under DP.

    DP + EP rides the naive allgather/reduce-scatter prepare/finalize, so it
    stays on this kernel; EPLB and a dispatching all2all do not. Hash routing
    stays rejected under DP, whose all-gather does not carry `input_ids`.
    """
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        select_deepseek_v4_mxfp4_moe_backend,
    )

    _, config = _dsv4_moe_config(
        monkeypatch, default_vllm_config, has_hash_routing, "aiter_triton_mxfp4_bf16"
    )
    config = replace(
        config, moe_parallel_config=replace(config.moe_parallel_config, **ep_config)
    )
    if rejection is None:
        _, experts_cls = select_deepseek_v4_mxfp4_moe_backend(config)
        assert experts_cls is not None
        assert experts_cls.__name__ == "AiterW4A16ExpertsMonolithic"
    else:
        with pytest.raises(ValueError, match=rejection):
            select_deepseek_v4_mxfp4_moe_backend(config)


@pytest.mark.parametrize(
    "backend_name",
    ["AITER_TRITON_MXFP4_BF16", "AITER_TRITON_MXFP4_MXFP4", "AITER_MXFP4_FP8"],
)
@pytest.mark.parametrize("use_ep", [False, True])
def test_aiter_mxfp4_monolithic_expert_parallel_support(
    monkeypatch: pytest.MonkeyPatch, backend_name: str, use_ep: bool
):
    """Naive EP (no all-to-all) is supported by W4A16 and W4A4, which route over
    local experts; W4A8's global routing cannot index local expert weights."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEActivationFormat,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        backend_to_kernel_cls,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8StaticTensorSym,
        kMxfp4Dynamic,
        kMxfp4Static,
    )

    experts_cls = backend_to_kernel_cls(Mxfp4MoeBackend[backend_name])[0]
    monkeypatch.setattr(experts_cls, "_supports_current_device", lambda: True)
    config = make_dummy_moe_config(
        num_experts=256,
        num_local_experts=64 if use_ep else 256,
        experts_per_token=6,
        hidden_dim=4096,
        intermediate_size=2048,
        activation=MoEActivation.SWIGLUOAI,
    )
    config = replace(
        config,
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=replace(
            config.moe_parallel_config,
            tp_size=1 if use_ep else 4,
            ep_size=4 if use_ep else 1,
            use_ep=use_ep,
        ),
    )
    assert not config.moe_parallel_config.use_all2all_kernels
    supported, reason = experts_cls.is_supported_config(
        experts_cls,
        config,
        kMxfp4Static,
        {
            "AITER_MXFP4_FP8": kFp8StaticTensorSym,
            "AITER_TRITON_MXFP4_MXFP4": kMxfp4Dynamic,
        }.get(backend_name),
        FusedMoEActivationFormat.Standard,
    )

    expect_supported = not use_ep or backend_name != "AITER_MXFP4_FP8"
    assert supported is expect_supported
    if not expect_supported:
        assert reason is not None
        assert "parallel config" in reason


_DP = {"tp_size": 2, "dp_size": 2}
_DP_EP = {"dp_size": 2, "ep_size": 2, "use_ep": True}


@pytest.mark.parametrize(
    "parallel,activation,has_hash_routing,gfx1250,rejection",
    [
        (_DP, "SWIGLUOAI", False, False, None),
        (_DP_EP, "SWIGLUOAI", False, False, None),
        (
            {**_DP_EP, "all2all_backend": "deepep_high_throughput"},
            "SWIGLUOAI",
            False,
            False,
            "parallel config",
        ),
        (_DP, "SWIGLUOAI", True, False, "hash routing"),
        (_DP_EP, "SILU", False, True, "gfx1250"),
    ],
    ids=["dp", "dp_ep_ag_rs", "dp_ep_deepep", "dp_hash_routing", "ep_silu_gfx1250"],
)
def test_aiter_w4a16_monolithic_data_parallel_support(
    monkeypatch: pytest.MonkeyPatch,
    parallel: dict,
    activation: str,
    has_hash_routing: bool,
    gfx1250: bool,
    rejection: str | None,
):
    """DP attention reaches W4A16 through the naive allgather/reduce-scatter
    prepare/finalize, so it is supported with and without EP. A dispatching
    all2all, hash routing under DP (`input_ids` are not gathered) and EP with
    SILU on gfx1250 (the a8w4 fallback takes no `expert_map`) are rejected."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
        AiterW4A16ExpertsMonolithic,
    )
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEActivationFormat,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp4Static,
    )

    experts_cls = AiterW4A16ExpertsMonolithic
    monkeypatch.setattr(experts_cls, "_supports_current_device", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1250", lambda: gfx1250)
    config = make_dummy_moe_config(
        num_experts=256,
        experts_per_token=6,
        hidden_dim=4096,
        intermediate_size=2048,
        activation=MoEActivation[activation],
    )
    config = replace(
        config,
        routing_method=RoutingMethodType.Renormalize,
        has_hash_routing=has_hash_routing,
        moe_parallel_config=replace(config.moe_parallel_config, **parallel),
    )
    supported, reason = experts_cls.is_supported_config(
        experts_cls,
        config,
        kMxfp4Static,
        None,
        FusedMoEActivationFormat.Standard,
    )

    assert supported is (rejection is None), reason
    if rejection is not None:
        assert reason is not None and rejection in reason


@pytest.mark.parametrize(
    "all2all_backend",
    [
        "deepep_high_throughput",
        "flashinfer_nvlink_two_sided",
        "flashinfer_nvlink_one_sided",
    ],
)
def test_make_mxfp4_moe_kernel_rejects_cutlass_unsupported_expert_parallel(
    monkeypatch: pytest.MonkeyPatch,
    all2all_backend: str,
):
    """Compressed-tensors CUTLASS W4A4 bypasses the oracle; guard at assembly."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        mxfp4_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
        CutlassExpertsMxfp4,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        make_mxfp4_moe_kernel,
    )

    monkeypatch.setattr(
        CutlassExpertsMxfp4, "_supports_current_device", staticmethod(lambda: True)
    )

    moe_config = replace(
        make_dummy_moe_config(
            num_experts=256,
            num_local_experts=32,
            hidden_dim=4096,
            intermediate_size=2048,
        ),
        moe_parallel_config=FusedMoEParallelConfig(
            tp_size=1,
            tp_rank=0,
            pcp_size=1,
            pcp_rank=0,
            dp_size=8,
            dp_rank=0,
            ep_size=8,
            ep_rank=0,
            sp_size=1,
            use_ep=True,
            all2all_backend=all2all_backend,
            enable_eplb=False,
        ),
    )
    w1_scale = torch.empty(32, 64, 128, dtype=torch.uint8)
    w2_scale = torch.empty(32, 4096, 64, dtype=torch.uint8)
    quant_config = mxfp4_moe_quant_config(w1_scale=w1_scale, w2_scale=w2_scale)

    with pytest.raises(ValueError, match="parallel config"):
        make_mxfp4_moe_kernel(
            quant_config,
            moe_config,
            CutlassExpertsMxfp4,
            Mxfp4MoeBackend.MARLIN,
        )


def test_make_mxfp4_moe_kernel_validates_cutlass_expert_parallel(
    monkeypatch: pytest.MonkeyPatch,
):
    """CUTLASS MXFP4 supports EP with allgather_reducescatter after expert_map."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
    from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
        CutlassExpertsMxfp4,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        _validate_mxfp4_experts_config,
    )

    monkeypatch.setattr(
        CutlassExpertsMxfp4, "_supports_current_device", staticmethod(lambda: True)
    )

    moe_config = replace(
        make_dummy_moe_config(
            num_experts=256,
            num_local_experts=32,
            hidden_dim=4096,
            intermediate_size=2048,
        ),
        moe_parallel_config=FusedMoEParallelConfig(
            tp_size=1,
            tp_rank=0,
            pcp_size=1,
            pcp_rank=0,
            dp_size=8,
            dp_rank=0,
            ep_size=8,
            ep_rank=0,
            sp_size=1,
            use_ep=True,
            all2all_backend="allgather_reducescatter",
            enable_eplb=False,
        ),
    )

    _validate_mxfp4_experts_config(
        CutlassExpertsMxfp4, moe_config, Mxfp4MoeBackend.MARLIN
    )


# Every activation-quantizing OCP MX scheme must map to a `quant_dtype` that
# `moe_kernel_quantize_input` actually dispatches on. Its final `else` returns
# the activation untouched, so a name it does not know (e.g. "mxfp6" instead of
# "mxfp6_e3m2") silently skips the fake-quantization the emulation exists for.
@pytest.mark.skipif(not ROCM_AVAILABLE, reason="emulation backend targets ROCm")
@pytest.mark.parametrize("ocp_mx_scheme", list(OCP_MX_Scheme))
def test_emulation_activation_quant_dtype_is_dispatchable(ocp_mx_scheme):
    quant_dtype = activation_quant_dtype(ocp_mx_scheme)

    if "_a_" not in ocp_mx_scheme.value:
        assert quant_dtype is None, "weight-only schemes must not quantize activations"
        return

    a = torch.randn(64, 128, dtype=torch.bfloat16, device="cuda")
    a_scale = torch.ones(1, dtype=torch.float32, device="cuda")
    out, _ = moe_kernel_quantize_input(
        a, a_scale, quant_dtype, False, None, quantization_emulation=True
    )
    assert not torch.equal(out, a), (
        f"{ocp_mx_scheme.value} -> quant_dtype={quant_dtype!r} left the activation"
        " unquantized; moe_kernel_quantize_input does not dispatch on it"
    )


@pytest.mark.skipif(not ROCM_AVAILABLE, reason="emulation backend targets ROCm")
@pytest.mark.parametrize(
    "quant_dtype,scheme,max_rel",
    [
        ("mxfp6_e3m2", OCP_MX_Scheme.w_mxfp4_a_mxfp6_e3m2, None),
        # Group-32 E4M3 is far finer than MXFP4. 0.04 was measured on this shape.
        ("mxfp8_e4m3", OCP_MX_Scheme.w_mxfp4_a_mxfp8, 0.12),
    ],
)
@torch.inference_mode()
def test_emulation_a_mx_moe_forward_quantizes_activations(
    quant_dtype: str, scheme: OCP_MX_Scheme, max_rel: float | None
):
    """The same property observed through a full MoE forward.

    An OCP MX activation scheme and the weight-only `w_mxfp4` differ only in
    whether activations are fake-quantized, so with identical weights,
    activations and routing their layer outputs must differ. When the emulation
    selects a `quant_dtype` `moe_kernel_quantize_input` does not dispatch on,
    the QDQ is skipped and the two outputs come out bit-identical.

    With `max_rel`, the gap to weight-only must also stay under it and below
    the gap MXFP4 activations leave.
    """
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        RoutingMethodType,
        mxfp4_w4a16_moe_quant_config,
        ocp_mx_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
        OCP_MXQuantizationEmulationTritonExperts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        make_mxfp4_moe_kernel,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        mxfp4_quantize,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())

    num_experts, topk = 8, 2
    hidden_size, intermediate_size, num_tokens = 256, 256, 64
    dtype, device = torch.bfloat16, "cuda:0"

    torch.manual_seed(0)
    w13, w13_scale = mxfp4_quantize(
        torch.randn(
            num_experts, 2 * intermediate_size, hidden_size, dtype=dtype, device=device
        )
        / 8
    )
    w2, w2_scale = mxfp4_quantize(
        torch.randn(
            num_experts, hidden_size, intermediate_size, dtype=dtype, device=device
        )
        / 8
    )
    w13, w2 = w13.contiguous(), w2.contiguous()
    w13_scale, w2_scale = w13_scale.contiguous(), w2_scale.contiguous()

    torch.manual_seed(1)
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    topk_weights, topk_ids = torch.topk(
        torch.randn(num_tokens, num_experts, dtype=torch.float32, device=device),
        k=topk,
        dim=-1,
    )
    topk_weights = torch.softmax(topk_weights, dim=-1).to(dtype)
    topk_ids = topk_ids.to(torch.int32)

    def run(quant_config):
        moe_config = FusedMoEConfig(
            num_experts=num_experts,
            experts_per_token=topk,
            hidden_dim=hidden_size,
            intermediate_size=intermediate_size,
            num_local_experts=num_experts,
            num_logical_experts=num_experts,
            moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
            activation=MoEActivation.SILU,
            in_dtype=dtype,
            device=device,
            routing_method=RoutingMethodType.Renormalize,
        )
        with set_current_vllm_config(VllmConfig()):
            kernel = make_mxfp4_moe_kernel(
                moe_quant_config=quant_config,
                moe_config=moe_config,
                mxfp4_backend=Mxfp4MoeBackend.EMULATION,
                experts_cls=OCP_MXQuantizationEmulationTritonExperts,
                routing_tables=None,
            )
            return kernel.apply(
                hidden_states=hidden_states,
                w1=w13,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=MoEActivation.SILU,
                global_num_experts=num_experts,
                expert_map=None,
                apply_router_weight_on_input=False,
            )

    def a_quant(dtype: str):
        # A fresh quant config per run: the experts nulls the weight scales on it.
        return ocp_mx_moe_quant_config(
            quant_dtype=dtype,
            weight_dtype="mxfp4",
            w1_scale=w13_scale,
            w2_scale=w2_scale,
        )

    a_config = a_quant(quant_dtype)
    assert a_config.ocp_mx_scheme == scheme
    out_a = run(a_config)

    weight_only = mxfp4_w4a16_moe_quant_config(w1_scale=w13_scale, w2_scale=w2_scale)
    assert weight_only.ocp_mx_scheme == OCP_MX_Scheme.w_mxfp4
    out_weight_only = run(weight_only)

    max_diff = (out_a.float() - out_weight_only.float()).abs().max().item()
    assert max_diff > 0.0, (
        f"{scheme.value} output is bit-identical to weight-only w_mxfp4:"
        " the emulation never fake-quantized the activations"
    )

    if max_rel is not None:

        def rel(a, b):
            return ((a.float() - b.float()).norm() / b.float().norm()).item()

        out_a_mxfp4 = run(a_quant("mxfp4"))
        assert torch.isfinite(out_a).all()
        rel_a = rel(out_a, out_weight_only)
        rel_mxfp4 = rel(out_a_mxfp4, out_weight_only)
        assert rel_a < max_rel, rel_a
        assert rel_a < rel_mxfp4, (rel_a, rel_mxfp4)


# The emulation dequantizes only the batch's distinct experts, one per slot:
# with the fused MXFP4 kernel (bf16) for any batch, else by gathering them when
# the batch has at most a quarter as many top-k slots as experts. It must give
# the same output as the full dequantization, never read an unused slot, sync
# with the host on no path, and stay correct when a CUDA graph captured on one
# routing replays another.
@pytest.mark.skipif(not ROCM_AVAILABLE, reason="emulation backend targets ROCm")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "topk_ids",
    [
        # 5 distinct experts of 32 in 8 slots.
        [[30, 2], [2, 17], [9, 30], [17, 4]],
        # 10 slots, past a quarter of the experts.
        [[0, 1], [2, 3], [4, 5], [6, 7], [8, 0]],
        # One token.
        [[30, 2]],
    ],
)
@torch.inference_mode()
def test_emulation_routed_dequant_moe_forward_is_bit_identical(
    monkeypatch: pytest.MonkeyPatch, topk_ids: list[list[int]], dtype: torch.dtype
):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        RoutingMethodType,
        mxfp4_w4a16_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.experts import ocp_mx_emulation_moe
    from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
        OCP_MXQuantizationEmulationTritonExperts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        make_mxfp4_moe_kernel,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        mxfp4_quantize,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())

    num_experts, topk = 32, 2
    hidden_size, intermediate_size = 256, 256
    device = "cuda:0"

    torch.manual_seed(0)
    w13, w13_scale = mxfp4_quantize(
        torch.randn(
            num_experts,
            2 * intermediate_size,
            hidden_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / 8
    )
    w2, w2_scale = mxfp4_quantize(
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / 8
    )
    w13, w2 = w13.contiguous(), w2.contiguous()
    w13_scale, w2_scale = w13_scale.contiguous(), w2_scale.contiguous()

    topk_ids_t = torch.tensor(topk_ids, dtype=torch.int32, device=device)
    num_tokens = topk_ids_t.size(0)
    num_slots = min(topk_ids_t.numel(), num_experts)
    fused = dtype == torch.bfloat16
    routed_path = fused or num_slots <= num_experts // 4
    num_routed = num_slots if routed_path else num_experts
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    topk_weights = torch.softmax(
        torch.randn(num_tokens, topk, device=device), dim=-1
    ).to(dtype)

    dequantized: list[int] = []
    dequantize = OCP_MXQuantizationEmulationTritonExperts._dequantize_weights

    def recording_dequantize(self, w, w_scale, dtype):
        dequantized.append(w.size(0))
        return dequantize(self, w, w_scale, dtype)

    monkeypatch.setattr(
        OCP_MXQuantizationEmulationTritonExperts,
        "_dequantize_weights",
        recording_dequantize,
    )
    dequant_routed = ocp_mx_emulation_moe.dequant_routed_mxfp4

    def poisoning_dequant_routed(w, w_scale, used):
        out = dequant_routed(w, w_scale, used)
        dequantized.append(used.numel())
        unused = (used < 0).view(-1, *[1] * (out.dim() - 1))
        return out.masked_fill_(unused, float("nan"))

    monkeypatch.setattr(
        ocp_mx_emulation_moe, "dequant_routed_mxfp4", poisoning_dequant_routed
    )

    def make_kernel():
        moe_config = FusedMoEConfig(
            num_experts=num_experts,
            experts_per_token=topk,
            hidden_dim=hidden_size,
            intermediate_size=intermediate_size,
            num_local_experts=num_experts,
            num_logical_experts=num_experts,
            moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
            activation=MoEActivation.SILU,
            in_dtype=dtype,
            device=device,
            routing_method=RoutingMethodType.Renormalize,
        )
        # A fresh quant config per run: the experts null the weight scales on it.
        quant_config = mxfp4_w4a16_moe_quant_config(
            w1_scale=w13_scale, w2_scale=w2_scale
        )
        with set_current_vllm_config(VllmConfig()):
            return make_mxfp4_moe_kernel(
                moe_quant_config=quant_config,
                moe_config=moe_config,
                mxfp4_backend=Mxfp4MoeBackend.EMULATION,
                experts_cls=OCP_MXQuantizationEmulationTritonExperts,
                routing_tables=None,
            )

    def apply(kernel, ids):
        return kernel.apply(
            hidden_states=hidden_states,
            w1=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=ids,
            activation=MoEActivation.SILU,
            global_num_experts=num_experts,
            expert_map=None,
            apply_router_weight_on_input=False,
        )

    def run(ids=topk_ids_t):
        kernel = make_kernel()
        torch.cuda.set_sync_debug_mode("error")
        try:
            return apply(kernel, ids)
        finally:
            torch.cuda.set_sync_debug_mode(0)

    # Importing quark copies lookup tables to the GPU once; warm up outside the
    # sync check.
    import quark.torch.kernel.mx  # noqa: F401

    apply(make_kernel(), topk_ids_t)
    dequantized.clear()
    routed = run()
    assert dequantized == [num_routed, num_routed]

    # Capture on the parametrized routing and replay another one: a bijection
    # moves every slot, and the last token repeats the first token's experts.
    replay_ids = (topk_ids_t * 7 + 3) % num_experts
    replay_ids[-1] = replay_ids[0]
    kernel = make_kernel()
    static_ids = topk_ids_t.clone()
    apply(kernel, static_ids)
    dequantized.clear()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = apply(kernel, static_ids)
    assert dequantized == [num_routed, num_routed]
    static_ids.copy_(replay_ids)
    graph.replay()
    replayed = graph_out.clone()

    # Full-dequant references.
    monkeypatch.setattr(
        OCP_MXQuantizationEmulationTritonExperts,
        "_dequantize_routed",
        lambda *args: None,
    )
    dequantized.clear()
    full = run()
    assert dequantized == [num_experts, num_experts]
    assert torch.equal(routed, full)
    assert torch.equal(replayed, run(replay_ids))


@pytest.mark.skipif(not ROCM_AVAILABLE, reason="emulation backend targets ROCm")
def test_dequant_routed_mxfp4_matches_quark_on_every_code_and_scale():
    """Every packed byte under every e8m0 scale, incl. 0 (subnormal) and 255."""
    from quark.torch.kernel import mx

    from vllm.model_executor.layers.fused_moe.experts.ocp_mx_routed_dequant import (
        dequant_routed_mxfp4,
    )

    # Row r holds all 256 packed bytes under scale r (16 bytes per scale).
    codes = torch.arange(256, dtype=torch.uint8, device="cuda").repeat(256, 1)
    scales = codes[0].view(-1, 1).expand(256, 16).contiguous()
    w = torch.stack([codes, codes.flip(0)])
    scale = torch.stack([scales, scales.flip(0)])
    used = torch.tensor([1, -1, 0], dtype=torch.int32, device="cuda")
    out = dequant_routed_mxfp4(w, scale, used)
    ref = mx.dq_mxfp4(w, scale, torch.bfloat16)
    for got, want in ((out[0], ref[1]), (out[2], ref[0])):
        # NaN payloads (0 * inf under scale 255) differ by GPU; bits elsewhere.
        nan = want.isnan()
        assert torch.equal(got.isnan(), nan)
        assert torch.equal(got.view(torch.int16)[~nan], want.view(torch.int16)[~nan])


@pytest.mark.skipif(not ROCM_AVAILABLE, reason="emulation backend targets ROCm")
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "topk_ids, num_experts, used, local_ids",
    [
        # One top-1 token.
        ([[5]], 8, [5], [[0]]),
        # Repeats and a -1 padding row.
        (
            [[7, 0], [0, 2], [-1, -1]],
            8,
            [0, 2, 7, -1, -1, -1],
            [[2, 0], [0, 1], [-1, -1]],
        ),
        # An id past the experts is dropped like -1.
        ([[1, 2, 3, 4]], 4, [1, 2, 3, -1], [[0, 1, 2, -1]]),
    ],
)
def test_dedup_routed_experts(topk_ids, num_experts, used, local_ids, ids_dtype):
    from vllm.model_executor.layers.fused_moe.experts.ocp_mx_routed_dequant import (
        dedup_routed_experts,
    )

    got_used, got_local = dedup_routed_experts(
        torch.tensor(topk_ids, dtype=ids_dtype, device="cuda"), num_experts
    )
    assert got_used.tolist() == used
    assert got_local.tolist() == local_ids and got_local.dtype == ids_dtype


def test_mxfp8_e4m3_is_ocp_scheme_and_bare_mxfp8_is_not():
    """Quark's MXFP8 activation spelling must not collide with bare "mxfp8".

    Quark records dynamic MXFP8 activations as "mxfp8_e4m3". The non-OCP MXFP8
    backends (b12x, flashinfer) already use bare "mxfp8" and require
    `ocp_mx_scheme is None`; mapping that name would make their batched
    experts assert.
    """
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEQuantConfig,
        ocp_mx_moe_quant_config,
    )

    assert (
        OCP_MX_Scheme.from_quant_dtype("mxfp8_e4m3", "mxfp4")
        == OCP_MX_Scheme.w_mxfp4_a_mxfp8
    )
    assert OCP_MX_Scheme.from_quant_dtype("mxfp8", "mxfp4") is None

    scale = torch.empty(1, dtype=torch.uint8)
    quark = ocp_mx_moe_quant_config(
        quant_dtype="mxfp8_e4m3",
        weight_dtype="mxfp4",
        w1_scale=scale,
        w2_scale=scale,
    )
    assert quark.quant_dtype == "mxfp8_e4m3"
    assert quark.ocp_mx_scheme == OCP_MX_Scheme.w_mxfp4_a_mxfp8

    bare = FusedMoEQuantConfig.make(
        quant_dtype="mxfp8",
        weight_dtype="mxfp4",
        w1_scale=scale,
        w2_scale=scale,
    )
    assert bare.quant_dtype == "mxfp8"
    assert bare.ocp_mx_scheme is None


def _mxfp8_moe_config(
    activation,
    num_experts=4,
    topk=1,
    hidden=256,
    intermediate=256,
    swiglu_beta=None,
    routing_method=None,
):
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    return FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden,
        intermediate_size=intermediate,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=activation,
        in_dtype=torch.bfloat16,
        device="cuda:0",
        routing_method=routing_method or RoutingMethodType.Renormalize,
        swiglu_beta=swiglu_beta,
    )


def _rocm_aiter(enabled: bool):
    import importlib
    import os
    from contextlib import contextmanager

    import vllm.envs as envs
    from vllm._aiter_ops import rocm_aiter_ops

    @contextmanager
    def _enabled():
        previous = os.environ.get("VLLM_ROCM_USE_AITER")
        os.environ["VLLM_ROCM_USE_AITER"] = "1" if enabled else "0"
        importlib.reload(envs)
        rocm_aiter_ops.refresh_env_variables()
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("VLLM_ROCM_USE_AITER", None)
            else:
                os.environ["VLLM_ROCM_USE_AITER"] = previous
            importlib.reload(envs)
            rocm_aiter_ops.refresh_env_variables()

    return _enabled()


def _select_mxfp8_backend(
    activation, use_aiter: bool, swiglu_beta=None, routing_method=None
):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.model import ModelConfig
    from vllm.model_executor.layers.quantization.quark.quark_moe import (
        QuarkOCP_MX_MoEMethod,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp4Static,
        kMxfp8Dynamic,
    )

    with _rocm_aiter(use_aiter):
        vllm_config = VllmConfig()
        vllm_config.model_config = ModelConfig()
        with set_current_vllm_config(vllm_config):
            return QuarkOCP_MX_MoEMethod(
                _mxfp8_moe_config(
                    activation,
                    swiglu_beta=swiglu_beta,
                    routing_method=routing_method,
                ),
                kMxfp4Static,
                kMxfp8Dynamic,
            )


@pytest.mark.skipif(not ROCM_AVAILABLE, reason="MXFP8 activation backends target ROCm")
@pytest.mark.parametrize(
    "activation,use_aiter,swiglu_beta,minimax2,expect_aiter",
    [
        # Without AITER there is no fused backend.
        ("silu", False, None, False, False),
        # The fused kernel only implements SwiGLU-OAI.
        ("silu", True, None, False, False),
        ("swigluoai", True, None, False, True),
        ("swigluoai_uninterleave", True, None, False, True),
        # MiniMax routes with sigmoid + correction bias; that must not fall back.
        ("swigluoai_uninterleave", True, 1.0, True, True),
        # The fused SwiGLU can add 0 or 1. Any other beta stays on emulation.
        ("swigluoai_uninterleave", True, 0.5, False, False),
    ],
)
def test_quark_mxfp4_mxfp8_backend_selection(
    activation: str,
    use_aiter: bool,
    swiglu_beta: float | None,
    minimax2: bool,
    expect_aiter: bool,
):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_mxfp8_moe import (
        AiterMxfp4Mxfp8ExpertsMonolithic,
    )
    from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
        OCP_MXQuantizationEmulationTritonExperts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend

    method = _select_mxfp8_backend(
        MoEActivation(activation),
        use_aiter=use_aiter,
        swiglu_beta=swiglu_beta,
        routing_method=RoutingMethodType.MiniMax2 if minimax2 else None,
    )
    assert method.ocp_mx_scheme == OCP_MX_Scheme.w_mxfp4_a_mxfp8
    assert method.input_dtype == "mxfp8_e4m3"
    if expect_aiter:
        assert method.mxfp4_backend is Mxfp4MoeBackend.AITER_MXFP4_MXFP8
        assert method.experts_cls is AiterMxfp4Mxfp8ExpertsMonolithic
    else:
        assert method.mxfp4_backend is Mxfp4MoeBackend.EMULATION
        assert method.experts_cls is OCP_MXQuantizationEmulationTritonExperts


@pytest.mark.skipif(not ROCM_AVAILABLE, reason="AITER MXFP8 backend targets ROCm")
@pytest.mark.parametrize(
    "activation,beta,minimax2",
    [
        ("swigluoai", 1.0, False),
        ("swigluoai_uninterleave", 1.0, False),
        ("swigluoai_uninterleave", 0.0, False),
        # MiniMax: sigmoid scores, correction bias, routed scaling factor.
        ("swigluoai_uninterleave", 1.0, True),
    ],
)
@torch.inference_mode()
def test_aiter_mxfp4_mxfp8_matches_emulation(
    activation: str, beta: float, minimax2: bool
):
    """The fused GEMMs consume the checkpoint MXFP4 bytes, layout only."""
    from aiter.ops.triton.moe.moe_routing.routing import routing

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        RoutingMethodType,
        ocp_mx_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_mxfp8_moe import (
        AiterMxfp4Mxfp8ExpertsMonolithic,
        aiter_mxfp4_mxfp8_moe_forward,
    )
    from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
        OCP_MXQuantizationEmulationTritonExperts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_gpt_oss_weight_to_mxfp4_moe_kernel_format,
        make_mxfp4_moe_kernel,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        mxfp4_quantize,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.accelerator.current_device_index())

    activation_enum = MoEActivation(activation)
    num_experts, topk = 8, 2
    hidden_size, intermediate_size, num_tokens = 256, 256, 32
    alpha, limit = 1.702, 7.0
    dtype, device = torch.bfloat16, "cuda:0"

    torch.manual_seed(0)
    w13, w13_scale = mxfp4_quantize(
        torch.randn(
            num_experts, 2 * intermediate_size, hidden_size, dtype=dtype, device=device
        )
        / 8
    )
    w2, w2_scale = mxfp4_quantize(
        torch.randn(
            num_experts, hidden_size, intermediate_size, dtype=dtype, device=device
        )
        / 8
    )
    w13, w2 = w13.contiguous(), w2.contiguous()
    w13_scale, w2_scale = w13_scale.contiguous(), w2_scale.contiguous()

    class _Layer:
        pass

    layer = _Layer()
    layer.activation = activation_enum
    w1_k, w2_k, w1_s, w2_s, _, _ = convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
        mxfp4_backend=Mxfp4MoeBackend.AITER_MXFP4_MXFP8,
        layer=layer,
        w13_weight=w13,
        w2_weight=w2,
        w13_weight_scale=w13_scale,
        w2_weight_scale=w2_scale,
        w13_bias=None,
        w2_bias=None,
    )
    assert w1_k.stride(-2) == 1
    assert w1_s.stride(1) == 1

    torch.manual_seed(1)
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    logits = torch.randn(num_tokens, num_experts, dtype=torch.float16, device=device)
    if minimax2:
        # Older AITER wheels only accept softmax/sqrtsoftplus in routing().
        try:
            routing(
                torch.randn(2, num_experts, dtype=torch.float16, device=device),
                topk,
                score_mode="sigmoid",
                bias=torch.zeros(num_experts, dtype=torch.float32, device=device),
            )
        except AssertionError:
            pytest.skip("installed AITER routing() lacks score_mode='sigmoid'")
        routing_method = RoutingMethodType.MiniMax2
        score_mode = "sigmoid"
        bias = torch.randn(num_experts, dtype=torch.float32, device=device)
        scaling = 2.0
    else:
        routing_method = RoutingMethodType.Renormalize
        score_mode = None
        bias = None
        scaling = None
    quant = ocp_mx_moe_quant_config(
        quant_dtype="mxfp8_e4m3",
        weight_dtype="mxfp4",
        w1_scale=w1_s,
        w2_scale=w2_s,
        gemm1_alpha=alpha,
        gemm1_beta=beta,
        gemm1_clamp_limit=limit,
    )
    aiter_out = aiter_mxfp4_mxfp8_moe_forward(
        hidden_states=hidden_states,
        w1=w1_k,
        w2=w2_k,
        gating_output=logits,
        topk=topk,
        renormalize=True,
        quant_config=quant,
        apply_router_weight_on_input=False,
        activation=activation_enum,
        score_mode=score_mode,
        e_score_correction_bias=bias,
        routed_scaling_factor=scaling,
    )

    if minimax2:
        routing_data, gather_idx, _ = routing(
            logits,
            topk,
            score_mode=score_mode,
            bias=bias,
            renorm=True,
            routed_scaling_factor=scaling,
        )
    else:
        routing_data, gather_idx, _ = routing(logits, topk, sm_first=False)
    ids = torch.full((num_tokens, topk), -1, dtype=torch.int32, device=device)
    weights = torch.zeros(num_tokens, topk, dtype=dtype, device=device)
    slot = torch.zeros(num_tokens, dtype=torch.int64, device=device)
    offset = 0
    for expert, count in enumerate(routing_data.expt_hist.tolist()):
        if count == 0:
            continue
        rows = gather_idx[offset : offset + count].to(torch.int64) // topk
        pos = slot[rows]
        ids[rows, pos] = expert
        weights[rows, pos] = routing_data.gate_scal[offset : offset + count].to(dtype)
        slot[rows] = pos + 1
        offset += count
    assert torch.equal(slot, torch.full_like(slot, topk))

    emu_quant = ocp_mx_moe_quant_config(
        quant_dtype="mxfp8_e4m3",
        weight_dtype="mxfp4",
        w1_scale=w13_scale,
        w2_scale=w2_scale,
        gemm1_alpha=alpha,
        gemm1_beta=beta,
        gemm1_clamp_limit=limit,
    )
    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=activation_enum,
        in_dtype=dtype,
        device=device,
        routing_method=routing_method,
        swiglu_limit=limit,
        swiglu_alpha=alpha,
        swiglu_beta=beta,
    )
    with set_current_vllm_config(VllmConfig()):
        kernel = make_mxfp4_moe_kernel(
            emu_quant,
            moe_config,
            OCP_MXQuantizationEmulationTritonExperts,
            Mxfp4MoeBackend.EMULATION,
        )
        emu_out = kernel.apply(
            hidden_states=hidden_states,
            w1=w13,
            w2=w2,
            topk_weights=weights,
            topk_ids=ids,
            activation=activation_enum,
            global_num_experts=num_experts,
            expert_map=None,
            apply_router_weight_on_input=False,
        )

    with _rocm_aiter(True), set_current_vllm_config(VllmConfig()):
        aiter_kernel = make_mxfp4_moe_kernel(
            quant,
            moe_config,
            AiterMxfp4Mxfp8ExpertsMonolithic,
            Mxfp4MoeBackend.AITER_MXFP4_MXFP8,
        )
        assert aiter_kernel.is_monolithic
        mono_out = aiter_kernel.apply_monolithic(
            hidden_states=hidden_states,
            w1=w1_k,
            w2=w2_k,
            router_logits=logits,
            activation=activation_enum,
            global_num_experts=num_experts,
            expert_map=None,
            apply_router_weight_on_input=False,
            e_score_correction_bias=bias,
            routed_scaling_factor=scaling,
            routing_sink=None,
        )
    mono_rel = (mono_out.float() - aiter_out.float()).norm() / aiter_out.float().norm()
    assert mono_rel.item() < 1e-5, mono_rel.item()

    assert torch.isfinite(aiter_out).all()
    rel = (aiter_out.float() - emu_out.float()).norm() / emu_out.float().norm()
    # Emulation's own fake-quant sits near 0.015 on this shape. The fused
    # kernel on the same MXFP4 bytes lands in that band.
    assert rel.item() < 0.05, rel.item()


# (backend, activation, hidden_in, inter_in, hidden_out, inter_out)
#
# The AITER_MXFP4_MXFP4 (W4A4) rows are the ones this table exists for: the
# per-partition intermediate is aligned to 128, not 256, so a model whose native
# shard is already 128-aligned is allocated at its real width instead of being
# padded up. `hidden_size` deliberately stays on 256 -- the gfx950 stage-1 mxfp4
# kernels are generated with tile_k 256 only, and stage-1 reduces over model_dim.
#
# The remaining rows pin the neighbouring branches so a future edit to this
# function cannot silently move a backend between them.
ROCM_MXFP4_ROUNDUP_CASES = [
    # W4A4: 3072 / TP8 = 384 stays 384. This is the case the alignment change is
    # for; the generic 256 round-up would allocate 512.
    ("AITER_MXFP4_MXFP4", "SILU", 6144, 384, 6144, 384),
    # W4A4, already 256-aligned (e.g. moe_intermediate 2048 at TP8): identity in
    # both the old and the new form, so such models are provably untouched.
    ("AITER_MXFP4_MXFP4", "SILU", 6144, 256, 6144, 256),
    # W4A4, 1024 / TP8 = 128: the most aggressive case, halved rather than trimmed.
    ("AITER_MXFP4_MXFP4", "SILU", 4096, 128, 4096, 128),
    # W4A4 ignores the activation -- the branch does not read it.
    ("AITER_MXFP4_MXFP4", None, 6144, 384, 6144, 384),
    ("AITER_MXFP4_MXFP4", "SWIGLUOAI", 6144, 384, 6144, 384),
    # W4A4 hidden_size is still rounded to 256, unlike the intermediate.
    ("AITER_MXFP4_MXFP4", "SILU", 384, 384, 512, 384),
    # W4A16 CK + SiTU/SILU keeps its own 128/128 carve-out.
    ("AITER_MXFP4_BF16", "SITU", 384, 384, 384, 384),
    ("AITER_MXFP4_BF16", "SILU", 384, 384, 384, 384),
    # ... but only for those activations; anything else takes the generic ROCm arm.
    ("AITER_MXFP4_BF16", "SWIGLUOAI", 384, 384, 512, 512),
    # Backends that stay on the generic ROCm 256/256 round-up.
    ("AITER_MXFP4_FP8", "SILU", 384, 384, 512, 512),
    # Dynamic MXFP8 only needs the MX block, so 384 stays 384.
    ("AITER_MXFP4_MXFP8", "SWIGLUOAI", 384, 384, 384, 384),
    ("AITER_MXFP4_MXFP8", "SWIGLUOAI", 100, 100, 128, 128),
    ("AITER_TRITON_MXFP4_BF16", "SILU", 384, 384, 512, 512),
    ("TRITON", "SWIGLUOAI", 384, 384, 512, 512),
]


@pytest.mark.parametrize(
    "backend_name,activation_name,hidden_in,inter_in,hidden_out,inter_out",
    ROCM_MXFP4_ROUNDUP_CASES,
)
@pytest.mark.skipif(not ROCM_AVAILABLE, reason="ROCm is required for this test")
def test_rocm_mxfp4_round_up_hidden_and_intermediate(
    backend_name: str,
    activation_name: str | None,
    hidden_in: int,
    inter_in: int,
    hidden_out: int,
    inter_out: int,
):
    """Pin the ROCm arm of mxfp4_round_up_hidden_size_and_intermediate_size.

    The allocation this function returns is what every MXFP4 MoE weight buffer,
    scale buffer and aiter tuned-config lookup is sized from, so a change here is
    invisible locally and expensive everywhere else. Asserting the table keeps
    each backend on the alignment its kernels actually require.
    """
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        mxfp4_round_up_hidden_size_and_intermediate_size,
    )

    backend = Mxfp4MoeBackend[backend_name]
    activation = MoEActivation[activation_name] if activation_name else None

    hidden, intermediate = mxfp4_round_up_hidden_size_and_intermediate_size(
        backend, hidden_in, inter_in, activation
    )

    assert (hidden, intermediate) == (hidden_out, inter_out), (
        f"{backend_name} / {activation_name}: "
        f"hidden {hidden_in}->{hidden} (expected {hidden_out}), "
        f"intermediate {inter_in}->{intermediate} (expected {inter_out})"
    )


def _random_mxfp4_moe_layer(
    num_experts: int, hidden_size: int, intermediate_size: int, device: torch.device
) -> torch.nn.Module:
    layer = torch.nn.Module()
    layer.w13_weight = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        dtype=torch.uint8,
        device=device,
    )
    layer.w2_weight = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        dtype=torch.uint8,
        device=device,
    )

    # Keep the exponents near 127 (2**0) so the dequantized weights stay in a sane
    # range and 255 (e8m0 NaN) is never hit.
    layer.w13_weight_scale = torch.randint(
        124,
        131,
        (num_experts, 2 * intermediate_size, hidden_size // 32),
        dtype=torch.uint8,
        device=device,
    )
    layer.w2_weight_scale = torch.randint(
        124,
        131,
        (num_experts, hidden_size, intermediate_size // 32),
        dtype=torch.uint8,
        device=device,
    )
    layer.w13_bias = torch.randn(
        (num_experts, 2 * intermediate_size), dtype=torch.float32, device=device
    )
    layer.w2_bias = torch.randn(
        (num_experts, hidden_size), dtype=torch.float32, device=device
    )
    # Read off `layer`, not off the arguments, by the AITER_MXFP4_FP8 branch.
    layer.w13_input_scale = torch.full(
        (num_experts,), 0.1, dtype=torch.float32, device=device
    )
    layer.w2_input_scale = torch.full(
        (num_experts,), 0.1, dtype=torch.float32, device=device
    )
    return layer


def _mxfp4_moe_kernel_weights(
    weight_backend: Mxfp4MoeBackend,
    is_w4a8: bool,
    layer: torch.nn.Module,
    experts: slice | None = None,
):
    # The converter consumes the parameters it is given, so convert a copy.
    experts = experts or slice(None)
    sub = torch.nn.Module()
    for name, value in vars(layer).items():
        if isinstance(value, torch.Tensor):
            setattr(sub, name, value[experts])
    (
        w13_weight,
        w2_weight,
        w13_scale,
        w2_scale,
        w13_bias,
        w2_bias,
    ) = convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
        weight_backend,
        sub,
        sub.w13_weight,
        sub.w2_weight,
        sub.w13_weight_scale,
        sub.w2_weight_scale,
        w13_bias=sub.w13_bias,
        w2_bias=sub.w2_bias,
    )

    quant_config_factory = (
        mxfp4_w4a8_moe_quant_config if is_w4a8 else mxfp4_w4a16_moe_quant_config
    )
    quant_config = quant_config_factory(
        w1_scale=w13_scale,
        w2_scale=w2_scale,
        w1_bias=w13_bias,
        w2_bias=w2_bias,
    )
    return w13_weight, w2_weight, quant_config


@pytest.mark.skipif(
    not (ROCM_GFX950 or ROCM_GFX1250),
    reason="AITER MXFP4 MoE requires gfx950 or gfx1250",
)
@pytest.mark.skipif(not is_aiter_found_and_supported(), reason="aiter is not installed")
@pytest.mark.skipif(torch.accelerator.device_count() == 0, reason="no gpu available")
@pytest.mark.parametrize(
    "mxfp4_backend",
    [Mxfp4MoeBackend.AITER_MXFP4_FP8, Mxfp4MoeBackend.AITER_MXFP4_BF16],
    ids=["w4a8", "w4a16"],
)
@pytest.mark.parametrize("num_experts", [32, 64, 128])
def test_aiter_mxfp4_moe_ignores_padded_rows(
    mxfp4_backend: Mxfp4MoeBackend,
    num_experts: int,
    monkeypatch: pytest.MonkeyPatch,
    dist_init,
) -> None:
    """Garbage in cudagraph padding rows must not reach the unpadded outputs.

    A cudagraph replay of a size-`TOKENS_PADDED` graph driven by
    `TOKENS_UNPADDED` real tokens leaves the trailing padding row containing
    -inf/inf/nan.
    """
    TOKENS_PADDED = 8
    TOKENS_UNPADDED = 7

    # `rocm_aiter_ops` snapshots the environment at import time, so setting the
    # env var alone is not enough.
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    rocm_aiter_ops.refresh_env_variables()

    set_random_seed(0)
    device = torch.device("cuda")
    hidden_size = 2048
    intermediate_size = 512

    num_experts = 32
    topk = 4
    is_w4a8 = mxfp4_backend is Mxfp4MoeBackend.AITER_MXFP4_FP8

    # TODO: clean this in oracle/mxfp4.
    # `convert_gpt_oss_weight_to_mxfp4_moe_kernel_format` maps
    # AITER_MXFP4_BF16 onto the CK layout (`shuffle_weight_a16w4`), which the
    # triton monolithic cannot consume -- it wants the `_swizzle_mxfp4`
    # PrecisionConfig that the TRITON branch of the same converter produces.
    weight_backend = (
        Mxfp4MoeBackend.AITER_MXFP4_FP8 if is_w4a8 else Mxfp4MoeBackend.TRITON
    )

    layer = _random_mxfp4_moe_layer(num_experts, hidden_size, intermediate_size, device)
    w13_weight, w2_weight, quant_config = _mxfp4_moe_kernel_weights(
        weight_backend, is_w4a8, layer
    )

    hidden_states = torch.randn(
        (TOKENS_PADDED, hidden_size), dtype=torch.bfloat16, device=device
    )
    gating_output = torch.randn(
        (TOKENS_PADDED, num_experts), dtype=torch.bfloat16, device=device
    )

    hidden_states[TOKENS_UNPADDED:, 0] = float("inf")
    hidden_states[TOKENS_UNPADDED:, 1] = float("-inf")
    hidden_states[TOKENS_UNPADDED:, 2] = float("nan")

    gating_output[TOKENS_UNPADDED:, :] = float("-inf")
    gating_output[TOKENS_UNPADDED:, 0] = float("inf")
    gating_output[TOKENS_UNPADDED:, 1] = float("nan")
    gating_output[TOKENS_UNPADDED:, 2] = -float("nan")

    is_padding = torch.zeros(TOKENS_PADDED, dtype=torch.bool, device=device)
    is_padding[TOKENS_UNPADDED:] = True

    # Poison memory: after `del blocks`, further `torch.empty` in routing with wrongful
    # expert ids may read into these memory sections resulting in
    # potential memory access fault.
    blocks = []
    for numel in (16, 32, 64, 128, 256, 512, 1024, 4096, 1 << 14, 1 << 16, 1 << 20):
        blocks.append(torch.full((numel,), 100e7, dtype=torch.int32, device=device))
    # return blocks
    del blocks
    torch.accelerator.synchronize()

    with set_forward_context(None, get_current_vllm_config(), is_padding=is_padding):
        if is_w4a8:
            # AITER_MXFP4_FP8 routes through the triton monolithic expert, which
            # does its own top-k inside `aiter.ops.triton.moe.moe_routing`.
            output = aiter_triton_kernel_w4a8_moe_forward(
                hidden_states=hidden_states,
                w1=w13_weight,
                w2=w2_weight,
                gating_output=gating_output,
                topk=topk,
                renormalize=True,
                quant_config=quant_config,
                global_num_experts=num_experts,
                unpadded_N_w1=2 * intermediate_size,
                unpadded_K_w1=hidden_size,
                unpadded_N_w2=hidden_size,
                unpadded_K_w2=intermediate_size,
            )
        else:
            output = aiter_triton_kernel_w4a16_moe_forward(
                hidden_states=hidden_states,
                w1=w13_weight,
                w2=w2_weight,
                gating_output=gating_output,
                topk=topk,
                renormalize=True,
                quant_config=quant_config,
                global_num_experts=num_experts,
                unpadded_N_w1=2 * intermediate_size,
                unpadded_K_w1=hidden_size,
                unpadded_N_w2=hidden_size,
                unpadded_K_w2=intermediate_size,
            )

    assert torch.isfinite(output[:TOKENS_UNPADDED]).all()


# One case per routing branch of the AITER Triton MXFP4 experts.
AITER_ROUTING_CASES: dict[str, dict[str, Any]] = {
    "renormalize": dict(renormalize=True),
    "softmax": dict(renormalize=False),
    "sqrtsoftplus": dict(score_mode="sqrtsoftplus", bias=True),
    "grouped_sigmoid": dict(
        score_mode="sigmoid", bias=True, num_expert_group=4, topk_group=2
    ),
    "hash": dict(score_mode="sqrtsoftplus", hash=True),
}


def _aiter_routing_kwargs(
    case: str, num_tokens: int, num_experts: int, topk: int, device: torch.device
) -> dict[str, Any]:
    spec = AITER_ROUTING_CASES[case]
    kwargs: dict[str, Any] = dict(
        renormalize=spec.get("renormalize", True),
        score_mode=spec.get("score_mode"),
        num_expert_group=spec.get("num_expert_group"),
        topk_group=spec.get("topk_group"),
        e_score_correction_bias=None,
        routed_scaling_factor=None,
        input_ids=None,
        hash_indices_table=None,
    )
    if kwargs["score_mode"] is not None:
        kwargs["routed_scaling_factor"] = 2.5
    if spec.get("bias"):
        kwargs["e_score_correction_bias"] = torch.randn(num_experts, device=device)
    if spec.get("hash"):
        vocab_size = 64
        kwargs["hash_indices_table"] = torch.stack(
            [
                torch.randperm(num_experts, device=device)[:topk]
                for _ in range(vocab_size)
            ]
        ).to(torch.int32)
        kwargs["input_ids"] = torch.randint(
            0, vocab_size, (num_tokens,), dtype=torch.int32, device=device
        )
    return kwargs


@pytest.mark.skipif(not ROCM_AVAILABLE, reason="AITER is ROCm-only")
@pytest.mark.skipif(not is_aiter_found_and_supported(), reason="aiter is not installed")
@pytest.mark.skipif(torch.accelerator.device_count() == 0, reason="no gpu available")
@pytest.mark.parametrize("routing", list(AITER_ROUTING_CASES))
@pytest.mark.parametrize("ep_size", [2, 4])
def test_aiter_w4a16_moe_expert_parallel_matches_full(
    ep_size: int,
    routing: str,
    monkeypatch: pytest.MonkeyPatch,
    dist_init,
) -> None:
    """Summing per-rank expert-parallel outputs must reproduce the full MoE.

    Each rank holds a contiguous slice of experts and an `expert_map`; gates
    routed to other ranks must contribute nothing (no bias, no stale rows).
    """
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    rocm_aiter_ops.refresh_env_variables()

    set_random_seed(0)
    device = torch.device("cuda")
    num_tokens, hidden_size, intermediate_size = 64, 2048, 512
    num_experts, topk = 32, 4
    local_experts = num_experts // ep_size

    layer = _random_mxfp4_moe_layer(num_experts, hidden_size, intermediate_size, device)
    hidden_states = torch.randn(
        (num_tokens, hidden_size), dtype=torch.bfloat16, device=device
    )
    gating_output = torch.randn(
        (num_tokens, num_experts), dtype=torch.bfloat16, device=device
    )
    routing_kwargs = _aiter_routing_kwargs(
        routing, num_tokens, num_experts, topk, device
    )

    def forward(experts: slice | None, expert_map: torch.Tensor | None) -> torch.Tensor:
        w13, w2, quant_config = _mxfp4_moe_kernel_weights(
            Mxfp4MoeBackend.TRITON, False, layer, experts
        )
        return aiter_triton_kernel_w4a16_moe_forward(
            hidden_states=hidden_states,
            w1=w13,
            w2=w2,
            gating_output=gating_output,
            topk=topk,
            quant_config=quant_config,
            global_num_experts=num_experts,
            expert_map=expert_map,
            unpadded_N_w1=2 * intermediate_size,
            unpadded_K_w1=hidden_size,
            unpadded_N_w2=hidden_size,
            unpadded_K_w2=intermediate_size,
            **routing_kwargs,
        )

    is_padding = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    with set_forward_context(None, get_current_vllm_config(), is_padding=is_padding):
        full = forward(None, None).float()
        summed = torch.zeros_like(full)
        for rank in range(ep_size):
            start = rank * local_experts
            expert_map = torch.full(
                (num_experts,), -1, dtype=torch.int32, device=device
            )
            expert_map[start : start + local_experts] = torch.arange(
                local_experts, dtype=torch.int32, device=device
            )
            summed += forward(slice(start, start + local_experts), expert_map).float()

    # Per-rank partials are rounded to bf16 before the sum.
    torch.testing.assert_close(summed, full, atol=2e-2 * full.abs().max(), rtol=0)


def _aiter_gate_experts(
    hist: torch.Tensor, gather_idx: torch.Tensor, gate_scal: torch.Tensor, n_gates: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expert id and weight of each flat gate (-1 / 0 if not scheduled)."""
    n_live = int(hist.sum())
    experts = torch.repeat_interleave(
        torch.arange(hist.numel(), dtype=torch.int32, device=hist.device), hist
    )
    gates = gather_idx[:n_live].long()
    expert = torch.full((n_gates,), -1, dtype=torch.int32, device=hist.device)
    weight = torch.zeros(n_gates, dtype=torch.float32, device=hist.device)
    expert[gates] = experts
    weight[gates] = gate_scal[:n_live].float()
    return expert, weight


@pytest.mark.skipif(not ROCM_AVAILABLE, reason="AITER is ROCm-only")
@pytest.mark.skipif(not is_aiter_found_and_supported(), reason="aiter is not installed")
@pytest.mark.skipif(torch.accelerator.device_count() == 0, reason="no gpu available")
@pytest.mark.parametrize("routing", list(AITER_ROUTING_CASES))
@pytest.mark.parametrize(
    "module", [aiter_mxfp4_w4a16_moe, aiter_mxfp4_w4a4_moe], ids=["w4a16", "w4a4"]
)
def test_aiter_ep_local_routing_matches_global(module, routing: str) -> None:
    """Each rank's local routing schedules exactly its share of the global gates,
    with the same weights, and marks only those gates valid."""
    from aiter.ops.triton.moe.moe_routing import routing as aiter_routing

    set_random_seed(0)
    device = torch.device("cuda")
    num_tokens, num_experts, topk, ep_size = 64, 32, 4, 4
    local_experts = num_experts // ep_size
    n_gates = num_tokens * topk
    gating_output = torch.randn(
        (num_tokens, num_experts), dtype=torch.bfloat16, device=device
    )
    kw = _aiter_routing_kwargs(routing, num_tokens, num_experts, topk, device)
    scale = kw["routed_scaling_factor"] or 1.0
    bias = kw["e_score_correction_bias"]

    if kw["hash_indices_table"] is not None:
        global_rd, global_gather, _ = aiter_routing.routing_from_hash(
            gating_output,
            kw["hash_indices_table"],
            kw["input_ids"],
            topk,
            16,
            score_mode=kw["score_mode"],
            renorm=kw["renormalize"],
            routed_scaling_factor=scale,
        )
    elif kw["score_mode"] is not None:
        global_rd, global_gather, _ = aiter_routing.routing(
            gating_output,
            topk,
            score_mode=kw["score_mode"],
            bias=bias.float() if bias is not None else None,
            renorm=kw["renormalize"],
            routed_scaling_factor=scale,
            use_grouped_topk=kw["num_expert_group"] is not None,
            num_expert_group=kw["num_expert_group"],
            topk_group=kw["topk_group"],
        )
    else:
        global_rd, global_gather, _ = aiter_routing.routing(
            gating_output, topk, sm_first=not kw["renormalize"]
        )
    global_expert, global_weight = _aiter_gate_experts(
        global_rd.expt_hist, global_gather, global_rd.gate_scal, n_gates
    )
    assert (global_expert >= 0).all()

    for rank in range(ep_size):
        start = rank * local_experts
        expert_map = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
        expert_map[start : start + local_experts] = torch.arange(
            local_experts, dtype=torch.int32, device=device
        )
        rd, gather_idx, _, gate_valid = module._aiter_ep_local_routing(
            gating_output,
            topk,
            kw["renormalize"],
            expert_map,
            local_experts,
            score_mode=kw["score_mode"],
            bias=bias,
            routed_scaling_factor=scale,
            num_expert_group=kw["num_expert_group"],
            topk_group=kw["topk_group"],
            input_ids=kw["input_ids"],
            hash_indices_table=kw["hash_indices_table"],
        )
        local_expert, local_weight = _aiter_gate_experts(
            rd.expt_hist, gather_idx, rd.gate_scal, n_gates
        )
        owned = (global_expert >= start) & (global_expert < start + local_experts)
        torch.testing.assert_close(
            local_expert, torch.where(owned, global_expert - start, -1)
        )
        torch.testing.assert_close(local_weight, torch.where(owned, global_weight, 0))
        torch.testing.assert_close(gate_valid.bool(), owned)
