# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import dataclasses
from collections.abc import Callable
from math import prod

import pytest
import torch

import vllm.model_executor.layers.fused_moe.experts.cutlass_moe as cutlass_moe_mod
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.kernels.moe.utils import make_dummy_moe_config, make_test_quant_config
from vllm import _custom_ops as ops
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import (
    ApplyMoEActivationConfig,
    fused_experts,
    fused_topk,
)
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    fp8_w8a8_moe_quant_config,
    mxfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
    CutlassExpertsFp4,
    CutlassExpertsFp8,
    CutlassExpertsMxfp4,
    CutlassExpertsW4A8Fp8,
    run_cutlass_moe_fp4,
    run_cutlass_moe_fp8,
    run_cutlass_moe_mxfp4,
    swizzle_mxfp4_scales,
)
from vllm.model_executor.layers.fused_moe.oracle import mxfp4 as mxfp4_oracle
from vllm.model_executor.layers.fused_moe.oracle import nvfp4 as nvfp4_oracle
from vllm.model_executor.layers.fused_moe.utils import (
    moe_kernel_quantize_input,
    remap_topk_to_local,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

NUM_EXPERTS = [40, 64]
TOP_KS = [6, 8]

MNK_FACTORS = [
    (2, 1024, 1024),
    (2, 3072, 1024),
    (2, 3072, 1536),
    (7, 3072, 1536),
    (64, 1024, 1024),
    (64, 1024, 1536),
    (64, 3072, 1024),
    (224, 1024, 1024),
    (224, 3072, 1024),
    (224, 3072, 1536),
    (32768, 1024, 1024),
    # These sizes trigger wrong answers.
    # (7232, 2048, 5120),
    # (40000, 2048, 5120),
]

vllm_config = VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))


@pytest.mark.parametrize(
    "experts_cls",
    [
        CutlassExpertsFp8,
        CutlassExpertsFp4,
        CutlassExpertsMxfp4,
        CutlassExpertsW4A8Fp8,
    ],
)
@pytest.mark.parametrize("activation", list(MoEActivation))
def test_cutlass_moe_activation_metadata_tracks_shared_apply(
    experts_cls: type[mk.FusedMoEExperts], activation: MoEActivation
):
    supports_shape = experts_cls._supports_no_act_and_mul() or activation.is_gated
    expected = supports_shape and apply_moe_activation_supported(activation)

    assert experts_cls._supports_activation(activation) == expected


def test_cutlass_moe_forwards_shared_activation_parameters():
    moe_config = make_dummy_moe_config()
    moe_config.swiglu_limit = 7.0
    moe_config.swiglu_alpha = 1.5
    moe_config.swiglu_beta = 0.25
    moe_config.activation_situ_beta = 2.0
    moe_config.activation_situ_linear_beta = 3.0
    quant_config = FusedMoEQuantConfig.make(gemm1_alpha=1.75)

    assert ApplyMoEActivationConfig.from_configs(
        moe_config, quant_config
    ) == ApplyMoEActivationConfig(
        clamp_limit=7.0,
        alpha=1.75,
        beta=0.25,
        activation_situ_beta=2.0,
        activation_situ_linear_beta=3.0,
    )


@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        ("cutlass", nvfp4_oracle.NvFp4MoeBackend.VLLM_CUTLASS),
        ("humming", nvfp4_oracle.NvFp4MoeBackend.HUMMING),
    ],
)
def test_nvfp4_clamp_allows_shared_activation_backends(
    monkeypatch, backend: str, expected: nvfp4_oracle.NvFp4MoeBackend
):
    class SupportedExperts:
        @staticmethod
        def is_supported_config(*args, **kwargs):
            return True, None

    monkeypatch.setattr(
        nvfp4_oracle, "backend_to_kernel_cls", lambda backend: [SupportedExperts]
    )
    moe_config = make_dummy_moe_config()
    moe_config.moe_backend = backend
    moe_config.swiglu_limit = 7.0

    selected, _ = nvfp4_oracle.select_nvfp4_moe_backend(
        moe_config, weight_key=None, activation_key=None
    )

    assert selected == expected


@pytest.mark.skipif(
    (lambda x: x is None or not ops.cutlass_group_gemm_supported(x.to_int()))(
        current_platform.get_device_capability()
    ),
    reason="Grouped gemm is not supported on this GPU type.",
)
def test_cutlass_moe_permutation_maps_padding_to_zero():
    """Invalid top-k routes must not leave unsafe permutation-map entries."""
    num_experts = 2
    topk_ids = torch.tensor(
        [[0, -1], [1, num_experts]], device="cuda", dtype=torch.int32
    )
    num_routes = topk_ids.numel()

    expert_offsets = torch.empty(num_experts + 1, device="cuda", dtype=torch.int32)
    blockscale_offsets = torch.empty_like(expert_offsets)
    problem_sizes1 = torch.empty(num_experts, 3, device="cuda", dtype=torch.int32)
    problem_sizes2 = torch.empty_like(problem_sizes1)
    input_permutation = torch.empty(num_routes, device="cuda", dtype=torch.int32)
    output_permutation = torch.empty_like(input_permutation)

    ops.get_cutlass_moe_mm_data(
        topk_ids,
        expert_offsets,
        problem_sizes1,
        problem_sizes2,
        input_permutation,
        output_permutation,
        num_experts,
        128,
        128,
        blockscale_offsets,
    )

    input_tensor = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
    permuted = ops.shuffle_rows(input_tensor, input_permutation)
    restored = ops.shuffle_rows(permuted, output_permutation)

    torch.testing.assert_close(permuted[:2], input_tensor)
    torch.testing.assert_close(permuted[2:], torch.zeros_like(permuted[2:]))
    torch.testing.assert_close(restored[0], input_tensor[0])
    torch.testing.assert_close(restored[1], torch.zeros_like(restored[1]))
    torch.testing.assert_close(restored[2], input_tensor[1])
    torch.testing.assert_close(restored[3], torch.zeros_like(restored[3]))


def test_remap_topk_ids_to_local():
    device = "cuda"
    expert_map = torch.tensor([-1, 0, -1, 1, -1, 2], dtype=torch.int32, device=device)
    topk_ids = torch.tensor([[1, 3], [0, 5], [-1, 4]], dtype=torch.int32, device=device)
    expected = torch.tensor(
        [[0, 1], [-1, 2], [-1, -1]], dtype=torch.int32, device=device
    )
    actual = remap_topk_to_local(topk_ids, expert_map, out_dtype=torch.int32)
    torch.testing.assert_close(actual, expected)


def test_remap_topk_ids_to_local_requires_contiguous_topk_ids():
    expert_map = torch.tensor([0, 1], dtype=torch.int32)
    topk_ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32).t()
    assert not topk_ids.is_contiguous()
    with pytest.raises(AssertionError):
        remap_topk_to_local(topk_ids, expert_map)


def test_cutlass_fp4_moe_supports_expert_parallel_config():
    ep_config = FusedMoEParallelConfig(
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
    )
    assert CutlassExpertsMxfp4._supports_parallel_config(ep_config)
    assert CutlassExpertsFp4._supports_parallel_config(ep_config)


def _slice_moe_quant_config(
    quant_config: FusedMoEQuantConfig, start: int, end: int
) -> FusedMoEQuantConfig:
    assert quant_config.w1_scale is not None
    num_experts = quant_config.w1_scale.shape[0]
    sliced_config = copy.deepcopy(quant_config)
    for desc_name in ("_a1", "_a2", "_w1", "_w2"):
        desc = getattr(sliced_config, desc_name)
        for field_name in ("scale", "alpha_or_gscale", "bias", "zp"):
            tensor = getattr(desc, field_name)
            if (
                isinstance(tensor, torch.Tensor)
                and tensor.ndim > 0
                and tensor.shape[0] == num_experts
            ):
                setattr(desc, field_name, tensor[start:end])
    return sliced_config


def _swizzle_mxfp4_moe_scales(
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    e, w1_n, w1_scale_k = w1_scale.shape
    w1_k = w1_scale_k * 32
    w2_m, w2_scale_n = w2_scale.shape[1], w2_scale.shape[2]
    w2_n = w2_scale_n * 32

    swizzled_w1 = []
    swizzled_w2 = []
    for expert in range(e):
        swizzled_w1.append(
            swizzle_mxfp4_scales(w1_scale[expert], w1_n, w1_k).reshape(w1_n, w1_scale_k)
        )
        swizzled_w2.append(
            swizzle_mxfp4_scales(w2_scale[expert], w2_m, w2_n).reshape(w2_m, w2_scale_n)
        )
    return torch.stack(swizzled_w1), torch.stack(swizzled_w2)


def _make_cutlass_fp4_moe_weights(
    quantization: str,
    num_experts: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, FusedMoEQuantConfig]:
    if quantization == "nvfp4":
        return make_test_quant_config(
            num_experts,
            n,
            k,
            in_dtype=dtype,
            quant_dtype="nvfp4",
            block_shape=None,
            per_act_token_quant=False,
            make_gate=True,
        )

    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        mxfp4_quantize,
    )

    w1, w1_scale = mxfp4_quantize(
        torch.randn((num_experts, 2 * n, k), device=device, dtype=dtype) / 8
    )
    w2, w2_scale = mxfp4_quantize(
        torch.randn((num_experts, k, n), device=device, dtype=dtype) / 8
    )
    w1_scale, w2_scale = _swizzle_mxfp4_moe_scales(w1_scale, w2_scale)
    return (
        w1.contiguous(),
        w2.contiguous(),
        mxfp4_moe_quant_config(w1_scale=w1_scale, w2_scale=w2_scale),
    )


@pytest.mark.parametrize("quantization", ["nvfp4", "mxfp4"])
@torch.inference_mode()
def test_cutlass_fp4_moe_EP(
    quantization: str,
    workspace_init,
):
    """Sharded CUTLASS FP4/MXFP4 MoE with expert_map must match full weights."""
    experts_cls = CutlassExpertsFp4 if quantization == "nvfp4" else CutlassExpertsMxfp4
    if not experts_cls._supports_current_device():
        pytest.skip(f"CUTLASS {quantization} MoE is not supported on this GPU")

    set_random_seed(7)
    m, n, k = 8, 128, 128
    num_experts, num_local_experts, topk = 8, 2, 2
    dtype = torch.bfloat16
    device = torch.device("cuda")

    w1, w2, quant_config = _make_cutlass_fp4_moe_weights(
        quantization, num_experts, n, k, dtype, device
    )
    hidden_states = torch.randn((m, k), device=device, dtype=dtype) / 10
    score = torch.randn((m, num_experts), device=device, dtype=dtype)
    topk_weights, topk_ids, _ = fused_topk(
        hidden_states, score, topk, renormalize=False
    )

    moe_config = make_dummy_moe_config(
        num_experts=num_experts,
        num_local_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=k,
        intermediate_size=n,
        in_dtype=dtype,
        max_num_tokens=m,
    )
    kernel = mk.FusedMoEKernel(
        maybe_make_prepare_finalize(
            moe=moe_config,
            quant_config=quant_config,
            allow_new_interface=True,
            use_monolithic=False,
        ),
        experts_cls(moe_config=moe_config, quant_config=quant_config),
    )
    apply_kwargs = {
        "hidden_states": hidden_states,
        "w1": w1,
        "w2": w2,
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
        "global_num_experts": num_experts,
        "activation": MoEActivation.SILU,
        "expert_map": None,
        "apply_router_weight_on_input": False,
    }
    reference = kernel.apply(**apply_kwargs)
    assert isinstance(reference, torch.Tensor)
    sharded = run_with_expert_maps(
        num_experts,
        num_local_experts,
        quant_config,
        experts_cls,
        **apply_kwargs,
    )

    assert reference.abs().max() > 0
    torch.testing.assert_close(sharded, reference, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("quantization", ["nvfp4", "mxfp4"])
@torch.inference_mode()
def test_cutlass_fp4_moe_padded_routes_do_not_change_valid_output(quantization: str):
    """Padded routes must not participate in either activation quantization."""
    experts_cls = CutlassExpertsFp4 if quantization == "nvfp4" else CutlassExpertsMxfp4
    if not experts_cls._supports_current_device():
        pytest.skip(f"CUTLASS {quantization} MoE is not supported on this GPU")

    set_random_seed(7)
    num_experts, n, k = 4, 128, 128
    dtype = torch.bfloat16
    device = torch.device("cuda")
    w1 = torch.full(
        (num_experts, 2 * n, k // 2), 0x11, device=device, dtype=torch.uint8
    )
    w2 = torch.full((num_experts, k, n // 2), 0x11, device=device, dtype=torch.uint8)

    runner: Callable[..., None]
    quant_args: tuple[torch.Tensor, ...]
    if quantization == "nvfp4":
        scale_kwargs = {
            "device": device,
            "dtype": torch.float8_e4m3fn,
        }
        w1_scale = torch.full((num_experts, 2 * n, k // 16), 1 / 16, **scale_kwargs)
        w2_scale = torch.full((num_experts, k, n // 16), 1 / 16, **scale_kwargs)
        gscale = torch.ones(num_experts, device=device, dtype=torch.float32)
        runner = run_cutlass_moe_fp4
        quant_args = (
            gscale,
            w1,
            w1_scale,
            gscale,
            gscale,
            w2,
            w2_scale,
            gscale,
        )
    else:
        scale_exponent = 127 - 4
        w1_scale = torch.full(
            (num_experts, 2 * n, k // 32),
            scale_exponent,
            device=device,
            dtype=torch.uint8,
        )
        w2_scale = torch.full(
            (num_experts, k, n // 32),
            scale_exponent,
            device=device,
            dtype=torch.uint8,
        )
        runner = run_cutlass_moe_mxfp4
        quant_args = (w1, w1_scale, w2, w2_scale)

    def run_moe(
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        workspace_value: float,
    ) -> torch.Tensor:
        m, topk = topk_ids.shape
        output = torch.empty((m, k), device=device, dtype=dtype)
        workspace13 = torch.full(
            (m * topk, max(2 * n, k)),
            workspace_value,
            device=device,
            dtype=dtype,
        )
        workspace2 = torch.full(
            (m * topk, n), workspace_value, device=device, dtype=dtype
        )

        # mypy maps the variable-length *quant_args onto every remaining
        # positional parameter, so the trailing positionals look like extras.
        runner(  # type: ignore[call-arg, misc]
            output,
            hidden_states,
            *quant_args,
            topk_weights,
            topk_ids,
            MoEActivation.SILU,
            workspace13,
            workspace2,
            m,
            n,
            k,
            num_experts,
            device,
        )
        return output

    valid_input = torch.randn((1, k), device=device, dtype=dtype)
    expected = run_moe(
        valid_input,
        torch.zeros((1, 1), device=device, dtype=torch.int32),
        torch.ones((1, 1), device=device, dtype=torch.float32),
        workspace_value=0,
    )
    assert expected.abs().max() > 0

    # Force the quantizers' grid-stride loops to revisit padded tail rows.
    num_tokens = 4096
    padded_input = torch.zeros((num_tokens, k), device=device, dtype=dtype)
    padded_input[0] = valid_input[0]
    padded_ids = torch.full((num_tokens, 2), -1, device=device, dtype=torch.int32)
    padded_ids[0, 0] = 0
    padded_weights = torch.zeros((num_tokens, 2), device=device, dtype=torch.float32)
    padded_weights[0, 0] = 1

    for workspace_value in (0, 64):
        actual = run_moe(padded_input, padded_ids, padded_weights, workspace_value)
        torch.testing.assert_close(actual[0], expected[0], atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(actual[1:], torch.zeros_like(actual[1:]))


def test_cutlass_fp4_c3_selection_avoids_output_overlap():
    m, topk, k = 4, 2, 16
    dtype = torch.bfloat16
    workspace13 = torch.empty((m * topk, k), dtype=dtype)
    workspace2 = torch.empty((m * topk, k), dtype=dtype)
    separate_output = torch.empty((m, k), dtype=dtype)

    c3 = cutlass_moe_mod._select_cutlass_fp4_c3(
        separate_output, workspace13, workspace2, m, topk, k
    )
    assert not cutlass_moe_mod._tensors_overlap(separate_output, c3)
    assert c3.data_ptr() == workspace13.data_ptr()

    aliased_output = workspace13.flatten()[: m * k].view(m, k)
    c3_from_ws2 = cutlass_moe_mod._select_cutlass_fp4_c3(
        aliased_output, workspace13, workspace2, m, topk, k
    )
    assert not cutlass_moe_mod._tensors_overlap(aliased_output, c3_from_ws2)
    assert c3_from_ws2.data_ptr() == workspace2.data_ptr()

    small_ws2 = torch.empty((m * topk, k // 2), dtype=dtype)
    c3_fallback = cutlass_moe_mod._select_cutlass_fp4_c3(
        aliased_output, workspace13, small_ws2, m, topk, k
    )
    assert c3_fallback.data_ptr() == workspace13.data_ptr()

    c3_none_ws2 = cutlass_moe_mod._select_cutlass_fp4_c3(
        aliased_output, workspace13, None, m, topk, k
    )
    assert c3_none_ws2.data_ptr() == workspace13.data_ptr()


def _cutlass_fp4_runner_and_args(
    quantization: str,
    w1: torch.Tensor,
    w2: torch.Tensor,
    quant_config: FusedMoEQuantConfig,
) -> tuple[Callable[..., None], tuple[torch.Tensor, ...]]:
    if quantization == "nvfp4":
        assert quant_config.a1_gscale is not None
        assert quant_config.w1_scale is not None
        assert quant_config.g1_alphas is not None
        assert quant_config.a2_gscale is not None
        assert quant_config.w2_scale is not None
        assert quant_config.g2_alphas is not None
        return (
            run_cutlass_moe_fp4,
            (
                quant_config.a1_gscale,
                w1,
                quant_config.w1_scale,
                quant_config.g1_alphas,
                quant_config.a2_gscale,
                w2,
                quant_config.w2_scale,
                quant_config.g2_alphas,
            ),
        )
    assert quant_config.w1_scale is not None
    assert quant_config.w2_scale is not None
    return (
        run_cutlass_moe_mxfp4,
        (w1, quant_config.w1_scale, w2, quant_config.w2_scale),
    )


@pytest.mark.parametrize("quantization", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("apply_router_weight_on_input", [False, True])
@pytest.mark.parametrize("small_workspace2", [False, True])
@pytest.mark.parametrize("activation", [MoEActivation.SILU, MoEActivation.SWIGLUSTEP])
@torch.inference_mode()
def test_cutlass_fp4_moe_aliased_output_matches_separate_output(
    quantization: str,
    apply_router_weight_on_input: bool,
    small_workspace2: bool,
    activation: MoEActivation,
):
    """Aliased output sharing workspace13 storage must match separate output."""
    if activation != MoEActivation.SILU and (
        apply_router_weight_on_input or small_workspace2
    ):
        pytest.skip("Non-SILU check targets workspace2 c2->c3 reuse path")
    experts_cls = CutlassExpertsFp4 if quantization == "nvfp4" else CutlassExpertsMxfp4
    if not experts_cls._supports_current_device():
        pytest.skip(f"CUTLASS {quantization} MoE is not supported on this GPU")

    set_random_seed(7)
    m = 16
    topk = 1 if apply_router_weight_on_input else 4
    num_experts = 8
    n, k = (128, 256) if small_workspace2 else (256, 128)
    dtype = torch.bfloat16
    device = torch.device("cuda")

    w1, w2, quant_config = _make_cutlass_fp4_moe_weights(
        quantization, num_experts, n, k, dtype, device
    )
    hidden_states = torch.randn((m, k), device=device, dtype=dtype)
    score = torch.randn((m, num_experts), device=device, dtype=dtype)
    topk_weights, topk_ids, _ = fused_topk(
        hidden_states, score, topk, renormalize=False
    )
    # Include both partially invalid and fully invalid tokens to exercise EP masking.
    # For non-input-weighted routes, also verify NaN weights on invalid slots are
    # skipped rather than producing 0 * NaN = NaN.
    topk_ids = topk_ids.to(torch.int32).clone()
    topk_weights = topk_weights.clone()
    topk_ids[0, :] = -1
    topk_ids[1, 0] = num_experts
    if not apply_router_weight_on_input:
        topk_weights[0, :] = float("nan")
        topk_weights[1, 0] = float("nan")

    runner, quant_args = _cutlass_fp4_runner_and_args(
        quantization, w1, w2, quant_config
    )

    def run_once(alias_output: bool) -> torch.Tensor:
        workspace13 = torch.full(
            (m * topk, max(2 * n, k)), float("nan"), device=device, dtype=dtype
        )
        workspace2 = torch.full((m * topk, n), float("nan"), device=device, dtype=dtype)
        if alias_output:
            output = workspace13.flatten()[: m * k].view(m, k)
        else:
            output = torch.full((m, k), float("nan"), device=device, dtype=dtype)
        runner(  # type: ignore[call-arg, misc]
            output,
            hidden_states.clone(),
            *quant_args,
            topk_weights,
            topk_ids,
            activation,
            workspace13,
            workspace2,
            m,
            n,
            k,
            num_experts,
            device,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )
        return output.clone()

    separate = run_once(alias_output=False)
    aliased = run_once(alias_output=True)

    assert torch.isfinite(separate).all()
    assert separate[2:].abs().max() > 0
    torch.testing.assert_close(separate[0], torch.zeros_like(separate[0]))
    torch.testing.assert_close(aliased, separate, atol=0, rtol=0)


@pytest.mark.parametrize("quantization", ["nvfp4", "mxfp4"])
@torch.inference_mode()
def test_cutlass_fp4_moe_cuda_graph_dynamic_valid_tokens(quantization: str):
    """CUDA Graph replay must track changing valid-route counts down to zero."""
    experts_cls = CutlassExpertsFp4 if quantization == "nvfp4" else CutlassExpertsMxfp4
    if not experts_cls._supports_current_device():
        pytest.skip(f"CUTLASS {quantization} MoE is not supported on this GPU")

    set_random_seed(7)
    m, topk, num_experts, n, k = 16, 4, 8, 128, 256
    dtype = torch.bfloat16
    device = torch.device("cuda")

    w1, w2, quant_config = _make_cutlass_fp4_moe_weights(
        quantization, num_experts, n, k, dtype, device
    )
    hidden_states = torch.randn((m, k), device=device, dtype=dtype)
    score = torch.randn((m, num_experts), device=device, dtype=dtype)
    topk_weights, base_topk_ids, _ = fused_topk(
        hidden_states, score, topk, renormalize=False
    )
    base_topk_ids = base_topk_ids.to(torch.int32).contiguous()
    runner, quant_args = _cutlass_fp4_runner_and_args(
        quantization, w1, w2, quant_config
    )

    workspace13 = torch.empty((m * topk, max(2 * n, k)), device=device, dtype=dtype)
    workspace2 = torch.empty((m * topk, n), device=device, dtype=dtype)
    graph_out = torch.empty((m, k), device=device, dtype=dtype)
    graph_topk_ids = base_topk_ids.clone()

    def run_graph_step() -> None:
        runner(  # type: ignore[call-arg, misc]
            graph_out,
            hidden_states,
            *quant_args,
            topk_weights,
            graph_topk_ids,
            MoEActivation.SILU,
            workspace13,
            workspace2,
            m,
            n,
            k,
            num_experts,
            device,
        )

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        run_graph_step()
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run_graph_step()
    torch.accelerator.synchronize()

    partial_ids = base_topk_ids.clone()
    partial_ids[m // 2 :, :] = -1
    all_invalid_ids = torch.full_like(base_topk_ids, -1)

    for ids in (base_topk_ids, partial_ids, all_invalid_ids):
        graph_topk_ids.copy_(ids)
        graph.replay()
        torch.accelerator.synchronize()

        eager_out = torch.full((m, k), float("nan"), device=device, dtype=dtype)
        runner(  # type: ignore[call-arg, misc]
            eager_out,
            hidden_states,
            *quant_args,
            topk_weights,
            ids,
            MoEActivation.SILU,
            torch.full_like(workspace13, float("nan")),
            torch.full_like(workspace2, float("nan")),
            m,
            n,
            k,
            num_experts,
            device,
        )
        torch.testing.assert_close(graph_out, eager_out, atol=0, rtol=0)
        if ids is base_topk_ids:
            assert torch.isfinite(graph_out).all()
            assert graph_out.abs().max() > 0

    torch.testing.assert_close(graph_out, torch.zeros_like(graph_out))


@pytest.mark.parametrize("quantization", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_cutlass_fp4_moe_strided_topk_weights_matches_contiguous(
    quantization: str,
    weights_dtype: torch.dtype,
):
    """Strided topk_weights must pack contiguously before moe_unpermute."""
    experts_cls = CutlassExpertsFp4 if quantization == "nvfp4" else CutlassExpertsMxfp4
    if not experts_cls._supports_current_device():
        pytest.skip(f"CUTLASS {quantization} MoE is not supported on this GPU")

    set_random_seed(7)
    m, topk, num_experts, n, k = 17, 4, 8, 128, 256
    dtype = torch.bfloat16
    device = torch.device("cuda")

    w1, w2, quant_config = _make_cutlass_fp4_moe_weights(
        quantization, num_experts, n, k, dtype, device
    )
    hidden_states = torch.randn((m, k), device=device, dtype=dtype)
    score = torch.randn((m, num_experts), device=device, dtype=dtype)
    topk_weights, topk_ids, _ = fused_topk(
        hidden_states, score, topk, renormalize=False
    )
    topk_ids = topk_ids.to(torch.int32).contiguous()
    contig_weights = topk_weights.to(weights_dtype).contiguous()
    strided_weights = torch.stack(
        (contig_weights, torch.zeros_like(contig_weights)), dim=-1
    )[..., 0]
    assert not strided_weights.is_contiguous()

    runner, quant_args = _cutlass_fp4_runner_and_args(
        quantization, w1, w2, quant_config
    )

    def run_once(weights: torch.Tensor) -> torch.Tensor:
        workspace13 = torch.empty((m * topk, max(2 * n, k)), device=device, dtype=dtype)
        workspace2 = torch.empty((m * topk, n), device=device, dtype=dtype)
        output = torch.empty((m, k), device=device, dtype=dtype)
        runner(  # type: ignore[call-arg, misc]
            output,
            hidden_states.clone(),
            *quant_args,
            weights,
            topk_ids,
            MoEActivation.SILU,
            workspace13,
            workspace2,
            m,
            n,
            k,
            num_experts,
            device,
        )
        return output

    contig_out = run_once(contig_weights)
    strided_out = run_once(strided_weights)

    assert torch.isfinite(contig_out).all()
    assert contig_out.abs().max() > 0
    torch.testing.assert_close(strided_out, contig_out, atol=0, rtol=0)


@torch.inference_mode()
def test_cutlass_mxfp4_oracle_matches_direct_kernel(monkeypatch, workspace_init):
    """The MXFP4 oracle selects CUTLASS for W4A4 and swizzles checkpoint
    scales into the layout the kernel expects."""
    if not CutlassExpertsMxfp4._supports_current_device():
        pytest.skip("CUTLASS mxfp4 MoE is not supported on this GPU")
    monkeypatch.setattr(mxfp4_oracle, "_user_moe_activation_override", lambda: None)

    set_random_seed(7)
    e, m, n, k, topk = 8, 33, 256, 512, 2
    device = torch.device("cuda")
    w1 = torch.randint(0, 256, (e, 2 * n, k // 2), device=device, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (e, k, n // 2), device=device, dtype=torch.uint8)
    w1_scale = torch.randint(118, 124, (e, 2 * n, k // 32), device=device).byte()
    w2_scale = torch.randint(118, 124, (e, k, n // 32), device=device).byte()
    a = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    score = torch.randn((m, e), device=device, dtype=torch.bfloat16)
    topk_weights, topk_ids, _ = fused_topk(a, score, topk, renormalize=False)

    def swizzle(scale: torch.Tensor) -> torch.Tensor:
        rows, cols = scale.shape[1:]
        return torch.stack(
            [swizzle_mxfp4_scales(s, rows, cols * 32).view(rows, cols) for s in scale]
        )

    expected = torch.empty_like(a)
    run_cutlass_moe_mxfp4(
        output=expected,
        a=a,
        w1_fp4=w1,
        w1_blockscale=swizzle(w1_scale),
        w2_fp4=w2,
        w2_blockscale=swizzle(w2_scale),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        workspace13=torch.empty((m * topk, max(2 * n, k)), device=device).to(a),
        workspace2=torch.empty((m * topk, n), device=device).to(a),
        m=m,
        n=n,
        k=k,
        e=e,
        device=device,
        apply_router_weight_on_input=False,
    )

    moe_config = make_dummy_moe_config(
        num_experts=e, experts_per_token=topk, hidden_dim=k, intermediate_size=n
    )
    with set_current_vllm_config(vllm_config):
        backend, experts_cls = mxfp4_oracle.select_mxfp4_moe_backend(
            moe_config, activation_key=kMxfp4Dynamic
        )
        assert backend == mxfp4_oracle.Mxfp4MoeBackend.CUTLASS_MXFP4_MXFP4

        w13, w2, w13_scale, w2_scale, _, _ = (
            mxfp4_oracle.convert_weight_to_mxfp4_moe_kernel_format(
                backend, experts_cls, torch.nn.Module(), w1, w2, w1_scale, w2_scale
            )
        )
        kernel = mxfp4_oracle.make_mxfp4_moe_kernel(
            mxfp4_oracle.make_mxfp4_moe_quant_config(backend, w13_scale, w2_scale),
            moe_config,
            experts_cls,
            backend,
        )
        actual = kernel.apply(
            a,
            w13,
            w2,
            topk_weights,
            topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=False,
        )

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@dataclasses.dataclass(slots=True)
class MOETensors:
    a: torch.Tensor
    w1: torch.Tensor
    w2: torch.Tensor
    ab_strides1: torch.Tensor
    c_strides1: torch.Tensor
    ab_strides2: torch.Tensor
    c_strides2: torch.Tensor

    @staticmethod
    def make_moe_tensors(
        m: int, k: int, n: int, e: int, dtype: torch.dtype
    ) -> "MOETensors":
        a = torch.randn((m, k), device="cuda", dtype=dtype) / 10
        w1 = torch.randn((e, 2 * n, k), device="cuda", dtype=dtype) / 10
        w2 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 10
        ab_strides1 = torch.full((e,), k, device="cuda", dtype=torch.int64)
        c_strides1 = torch.full((e,), 2 * n, device="cuda", dtype=torch.int64)
        ab_strides2 = torch.full((e,), n, device="cuda", dtype=torch.int64)
        c_strides2 = torch.full((e,), k, device="cuda", dtype=torch.int64)
        return MOETensors(
            a=a,
            w1=w1,
            w2=w2,
            ab_strides1=ab_strides1,
            c_strides1=c_strides1,
            ab_strides2=ab_strides2,
            c_strides2=c_strides2,
        )


@dataclasses.dataclass(slots=True)
class MOETensors8Bit(MOETensors):
    # quantized
    a_q: torch.Tensor | None = None  # a -> a_q
    w1_q: torch.Tensor | None = None  # w1 -> w1_q
    w2_q: torch.Tensor | None = None  # w2 -> w2_q
    a_scale: torch.Tensor | None = None
    w1_scale: torch.Tensor | None = None
    w2_scale: torch.Tensor | None = None
    # dequantized
    a_d: torch.Tensor | None = None  # a -> a_q -> a_d
    w1_d: torch.Tensor | None = None  # w1 -> w1_q -> w1_d
    w2_d: torch.Tensor | None = None  # w2 -> w2_q -> w2_d

    @staticmethod
    def make_moe_tensors_8bit(
        m: int, k: int, n: int, e: int, per_act_token: bool, per_out_channel: bool
    ) -> "MOETensors8Bit":
        dtype = torch.half
        q_dtype = torch.float8_e4m3fn

        moe_tensors_fp16 = MOETensors.make_moe_tensors(m, k, n, e, dtype)

        # a -> a_q, w1 -> w1_q, w2 -> w2_q
        n_b_scales = 2 * n if per_out_channel else 1
        k_b_scales = k if per_out_channel else 1
        # Get the right scale for tests.
        a_q, a_scale = ops.scaled_fp8_quant(
            moe_tensors_fp16.a, None, use_per_token_if_dynamic=per_act_token
        )

        w1_q = torch.empty((e, 2 * n, k), device="cuda", dtype=q_dtype)
        w2_q = torch.empty((e, k, n), device="cuda", dtype=q_dtype)

        w1_scale = torch.empty((e, n_b_scales, 1), device="cuda", dtype=torch.float32)
        w2_scale = torch.empty((e, k_b_scales, 1), device="cuda", dtype=torch.float32)
        for expert in range(e):
            w1_q[expert], w1_scale[expert] = ops.scaled_fp8_quant(
                moe_tensors_fp16.w1[expert], use_per_token_if_dynamic=per_out_channel
            )
            w2_q[expert], w2_scale[expert] = ops.scaled_fp8_quant(
                moe_tensors_fp16.w2[expert], use_per_token_if_dynamic=per_out_channel
            )

        # a_q -> a_d, w1_q -> w1_d, w2_q -> w2_d
        a_d = a_q.float().mul(a_scale).to(dtype)
        w1_d = torch.empty_like(moe_tensors_fp16.w1)
        w2_d = torch.empty_like(moe_tensors_fp16.w2)
        for expert in range(e):
            w1_d[expert] = (w1_q[expert].float() * w1_scale[expert]).half()
            w2_d[expert] = (w2_q[expert].float() * w2_scale[expert]).half()

        return MOETensors8Bit(
            a=moe_tensors_fp16.a,
            w1=moe_tensors_fp16.w1,
            w2=moe_tensors_fp16.w2,
            ab_strides1=moe_tensors_fp16.ab_strides1,
            c_strides1=moe_tensors_fp16.c_strides1,
            ab_strides2=moe_tensors_fp16.ab_strides2,
            c_strides2=moe_tensors_fp16.c_strides2,
            a_q=a_q,
            w1_q=w1_q,
            w2_q=w2_q,
            a_scale=a_scale,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            a_d=a_d,
            w1_d=w1_d,
            w2_d=w2_d,
        )


def run_with_expert_maps(
    num_experts: int,
    num_local_experts: int,
    quant_config: FusedMoEQuantConfig,
    experts_cls: type[mk.FusedMoEExperts],
    **cutlass_moe_kwargs,
):
    def slice_experts():
        slice_params = [
            "w1",
            "w2",
        ]
        full_tensors = {
            k: v
            for k, v in cutlass_moe_kwargs.items()
            if k in slice_params and k in cutlass_moe_kwargs
        }

        for i in range(0, num_experts, num_local_experts):
            s, e = i, i + num_local_experts

            # make expert map
            expert_map = [-1] * num_experts
            expert_map[s:e] = list(range(num_local_experts))
            expert_map = torch.tensor(expert_map, dtype=torch.int32, device="cuda")

            # update cutlass moe arg with expert_map
            cutlass_moe_kwargs["expert_map"] = expert_map
            # update cutlass moe arg tensors
            for k, t in full_tensors.items():
                cutlass_moe_kwargs[k] = t[s:e]

            new_quant_config = _slice_moe_quant_config(quant_config, s, e)

            yield cutlass_moe_kwargs, new_quant_config

    out_tensor = torch.zeros_like(cutlass_moe_kwargs["hidden_states"])
    for kwargs, new_quant_config in slice_experts():
        w2 = kwargs["w2"]
        a = kwargs["hidden_states"]
        w1 = kwargs["w1"]
        moe_config = make_dummy_moe_config(
            max_num_tokens=kwargs.get("hidden_states").shape[0],
            experts_per_token=kwargs.get("topk_ids").shape[1],
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            hidden_dim=w2.shape[1],
            intermediate_size=w1.shape[1] // 2,
            in_dtype=a.dtype,
        )
        kernel = mk.FusedMoEKernel(
            maybe_make_prepare_finalize(
                moe=moe_config,
                quant_config=new_quant_config,
                allow_new_interface=True,
                use_monolithic=False,
            ),
            experts_cls(
                moe_config=moe_config,
                quant_config=new_quant_config,
            ),
        )
        out_tensor = out_tensor + kernel.apply(**kwargs)

    return out_tensor


def run_8_bit(
    moe_tensors: MOETensors8Bit,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    per_act_token: bool,
    per_out_ch: bool,
    num_local_experts: int | None = None,
) -> torch.Tensor:
    assert moe_tensors.w1_q is not None
    assert moe_tensors.w2_q is not None
    assert moe_tensors.w1_scale is not None
    assert moe_tensors.w2_scale is not None
    assert moe_tensors.a_scale is not None

    quant_config = fp8_w8a8_moe_quant_config(
        w1_scale=moe_tensors.w1_scale,
        w2_scale=moe_tensors.w2_scale,
        per_act_token_quant=per_act_token,
        per_out_ch_quant=per_out_ch,
        # Set to moe_tensors.a_scale iff static scales + per tensor.
        # This is not currently being tested.
        a1_scale=None,
    )

    num_experts = moe_tensors.w1.size(0)
    with_ep = num_local_experts is not None or num_local_experts == num_experts

    kwargs = {
        "hidden_states": moe_tensors.a,
        "w1": moe_tensors.w1_q,
        "w2": moe_tensors.w2_q,
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
        "global_num_experts": num_experts,
        "activation": MoEActivation.SILU,
        "expert_map": None,
        "apply_router_weight_on_input": False,
    }

    if not with_ep:
        moe_config = make_dummy_moe_config(
            max_num_tokens=moe_tensors.a.shape[0],
            experts_per_token=topk_ids.shape[1],
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            hidden_dim=moe_tensors.w2_q.shape[1],
            intermediate_size=moe_tensors.w2_q.shape[2],
            in_dtype=moe_tensors.a.dtype,
        )
        kernel = mk.FusedMoEKernel(
            maybe_make_prepare_finalize(
                moe=moe_config,
                quant_config=quant_config,
                allow_new_interface=True,
                use_monolithic=False,
            ),
            CutlassExpertsFp8(
                moe_config=moe_config,
                quant_config=quant_config,
            ),
        )
        return kernel.apply(**kwargs)

    assert num_local_experts is not None
    return run_with_expert_maps(
        num_experts,
        num_local_experts,
        quant_config,
        CutlassExpertsFp8,
        **kwargs,
    )


@pytest.mark.parametrize("m,n,k", MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("per_act_token", [True, False])
@pytest.mark.parametrize("per_out_ch", [True, False])
@pytest.mark.skipif(
    (lambda x: x is None or not ops.cutlass_group_gemm_supported(x.to_int()))(
        current_platform.get_device_capability()
    ),
    reason="Grouped gemm is not supported on this GPU type.",
)
def test_cutlass_moe_8_bit_no_graph(
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    per_act_token: bool,
    per_out_ch: bool,
    monkeypatch,
    workspace_init,
    ep_size: int | None = None,
):
    set_random_seed(7)
    with set_current_vllm_config(vllm_config):
        mt = MOETensors8Bit.make_moe_tensors_8bit(m, k, n, e, per_act_token, per_out_ch)

        score = torch.randn((m, e), device="cuda", dtype=torch.half)
        topk_weights, topk_ids, _ = fused_topk(mt.a, score, topk, renormalize=False)

        # Note that we are using the dequantized versions of the tensors.
        # Using a, w1 and w2 directly results in minor output differences.

        quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
        triton_output = fused_experts(
            mt.a_d, mt.w1_d, mt.w2_d, topk_weights, topk_ids, quant_config=quant_config
        )

        if ep_size is not None:
            assert e % ep_size == 0, "Cannot distribute experts evenly"
            number_local_experts = e // ep_size
        else:
            number_local_experts = None

        cutlass_output = run_8_bit(
            mt, topk_weights, topk_ids, per_act_token, per_out_ch, number_local_experts
        )

        # Note 5.5 only needed for larger problem sizes, 5 works ok for
        # the rest.
        torch.testing.assert_close(
            triton_output, cutlass_output, atol=5.5e-2, rtol=1e-2
        )


@pytest.mark.parametrize("m,n,k", MNK_FACTORS)
@pytest.mark.parametrize("e", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("per_act_token", [True, False])
@pytest.mark.parametrize("per_out_ch", [True, False])
@pytest.mark.skipif(
    (lambda x: x is None or not ops.cutlass_group_gemm_supported(x.to_int()))(
        current_platform.get_device_capability()
    ),
    reason="Grouped gemm is not supported on this GPU type.",
)
def test_cutlass_moe_8_bit_cuda_graph(
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    per_act_token: bool,
    per_out_ch: bool,
    monkeypatch,
    workspace_init,
):
    set_random_seed(7)
    with set_current_vllm_config(vllm_config):
        dtype = torch.half

        mt = MOETensors8Bit.make_moe_tensors_8bit(m, k, n, e, per_act_token, per_out_ch)

        score = torch.randn((m, e), device="cuda", dtype=dtype)
        topk_weights, topk_ids, _ = fused_topk(mt.a, score, topk, renormalize=False)

        # Note that we are using the dequantized versions of the tensors.
        # Using a, w1 and w2 directly results in minor output differences.
        quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
        triton_output = fused_experts(
            mt.a_d, mt.w1_d, mt.w2_d, topk_weights, topk_ids, quant_config=quant_config
        )

        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            cutlass_output = run_8_bit(
                mt, topk_weights, topk_ids, per_act_token, per_out_ch
            )

        torch.accelerator.synchronize()
        graph.replay()
        torch.accelerator.synchronize()

        torch.testing.assert_close(triton_output, cutlass_output, atol=9e-2, rtol=1e-2)


@pytest.mark.parametrize("m", [64])
@pytest.mark.parametrize("n", [1024])
@pytest.mark.parametrize("k", [4096])
@pytest.mark.parametrize("e", [16])
@pytest.mark.parametrize("topk", [1, 8])
@pytest.mark.parametrize("per_act_token", [True])
@pytest.mark.parametrize("per_out_channel", [True])
@pytest.mark.parametrize("ep_size", [1, 2, 4, 8, 16])
@pytest.mark.skipif(
    (lambda x: x is None or not ops.cutlass_group_gemm_supported(x.to_int()))(
        current_platform.get_device_capability()
    ),
    reason="Grouped gemm is not supported on this GPU type.",
)
def test_cutlass_moe_8_bit_EP(
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    per_act_token: bool,
    per_out_channel: bool,
    ep_size: int,
    monkeypatch,
    workspace_init,
):
    test_cutlass_moe_8_bit_no_graph(
        m,
        n,
        k,
        e,
        topk,
        per_act_token,
        per_out_channel,
        monkeypatch,
        workspace_init,
        ep_size,
    )


LARGE_MNK_FACTORS = [
    (1, 8192, 5120, 31),
    (32768, 1024, 1024, 16),
    (65536, 512, 1024, 16),
]


@pytest.mark.parametrize("m,n,k,topk", LARGE_MNK_FACTORS)
@pytest.mark.parametrize("e", [128])
@pytest.mark.parametrize("per_act_token", [False])
@pytest.mark.parametrize("per_out_channel", [True])
@pytest.mark.parametrize("ep_size", [8])
@pytest.mark.skipif(
    (lambda x: x is None or not ops.cutlass_group_gemm_supported(x.to_int()))(
        current_platform.get_device_capability()
    ),
    reason="Grouped gemm is not supported on this GPU type.",
)
def test_cutlass_moe_8_bit_EP_large(
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    per_act_token: bool,
    per_out_channel: bool,
    ep_size: int,
    monkeypatch,
    workspace_init,
):
    test_cutlass_moe_8_bit_no_graph(
        m,
        n,
        k,
        e,
        topk,
        per_act_token,
        per_out_channel,
        monkeypatch,
        workspace_init,
        ep_size,
    )


@pytest.mark.parametrize("m,n,k,topk", [(1, 8192, 5120, 31)])
@pytest.mark.parametrize("e", [128])
@pytest.mark.parametrize("per_act_token", [False])
@pytest.mark.parametrize("per_out_channel", [True])
@pytest.mark.parametrize("ep_size", [8])
@pytest.mark.skipif(
    (lambda x: x is None or not ops.cutlass_group_gemm_supported(x.to_int()))(
        current_platform.get_device_capability()
    ),
    reason="Grouped gemm is not supported on this GPU type.",
)
def test_run_cutlass_moe_fp8(
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    per_act_token: bool,
    per_out_channel: bool,
    ep_size: int,
    workspace_init,
):
    set_random_seed(7)
    with set_current_vllm_config(vllm_config):
        mt = MOETensors8Bit.make_moe_tensors_8bit(
            m, k, n, e, per_act_token, per_out_channel
        )

        score = torch.randn((m, e), device="cuda", dtype=torch.half)
        topk_weights, topk_ids, _ = fused_topk(mt.a, score, topk, renormalize=False)
        # we want to make sure there is at least one token that's generated in
        # this expert shard and at least one token that's NOT generated in this
        # expert shard
        topk_ids[0][0] = -1
        topk_ids[0][1] = 1

        workspace13_shape = (m * topk, max(2 * n, k))
        workspace2_shape = (m * topk, max(n, k))
        output_shape = (m, k)

        workspace13 = torch.empty(
            prod(workspace13_shape), device="cuda", dtype=mt.a.dtype
        )
        workspace2 = torch.empty(
            prod(workspace2_shape), device="cuda", dtype=mt.a.dtype
        )

        num_local_experts = e // ep_size
        start, end = 0, num_local_experts
        expert_map = [-1] * e
        expert_map[start:end] = list(range(num_local_experts))
        expert_map = torch.tensor(expert_map, dtype=torch.int32, device="cuda")

        ab_strides1 = torch.full((e,), k, device="cuda", dtype=torch.int64)
        ab_strides2 = torch.full((e,), n, device="cuda", dtype=torch.int64)
        c_strides1 = torch.full((e,), 2 * n, device="cuda", dtype=torch.int64)
        c_strides2 = torch.full((e,), k, device="cuda", dtype=torch.int64)

        activation = MoEActivation.SILU
        a1q, a1q_scale = moe_kernel_quantize_input(
            mt.a, mt.a_scale, torch.float8_e4m3fn, per_act_token
        )
        global_num_experts = -1 if mt.w1_q is None else mt.w1_q.size(0)
        func = lambda output: run_cutlass_moe_fp8(
            output,
            a1q,
            mt.w1_q,
            mt.w2_q,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            mt.w1_scale,
            mt.w2_scale,
            a1q_scale,
            None,
            ab_strides1,
            ab_strides2,
            c_strides1,
            c_strides2,
            workspace13,
            workspace2,
            None,
            mt.a.dtype,
            per_act_token,
            per_out_channel,
            False,
            topk_weights,
            None,
        )

        workspace13.random_()
        output_random_workspace = torch.empty(
            output_shape, device="cuda", dtype=mt.a.dtype
        )
        func(output_random_workspace)

        workspace13.fill_(0)
        output_zero_workspace = torch.zeros(
            output_shape, device="cuda", dtype=mt.a.dtype
        )
        func(output_zero_workspace)

        torch.testing.assert_close(
            output_random_workspace, output_zero_workspace, atol=5e-3, rtol=1e-3
        )


@pytest.mark.parametrize("per_out_channel", [True, False])
@pytest.mark.skipif(
    (lambda x: x is None or not ops.cutlass_group_gemm_supported(x.to_int()))(
        current_platform.get_device_capability()
    ),
    reason="Grouped gemm is not supported on this GPU type.",
)
def test_run_cutlass_moe_fp8_padded_routes_per_tensor(
    per_out_channel: bool,
    workspace_init,
):
    """Invalid routes without an expert_map must not skew the dynamic
    per-tensor activation scale.

    The -1 routes of padding tokens sort past the valid rows, so their mm1_out
    rows are never written by the grouped GEMM. Stale workspace data there must
    not leak into the per-tensor scale used to quantize act_out.
    """
    set_random_seed(7)
    per_act_token = False
    num_valid, num_tokens, topk = 16, 32, 2
    n, k, e = 256, 512, 8
    with set_current_vllm_config(vllm_config):
        mt = MOETensors8Bit.make_moe_tensors_8bit(
            num_tokens, k, n, e, per_act_token, per_out_channel
        )
        # Zero the padding tokens so the input's per-tensor scale is the same
        # with and without them; only the intermediate scale is under test.
        hidden_states = mt.a.clone()
        hidden_states[num_valid:] = 0

        score = torch.randn((num_tokens, e), device="cuda", dtype=torch.half)
        topk_weights, topk_ids, _ = fused_topk(
            hidden_states, score, topk, renormalize=False
        )
        topk_ids[num_valid:] = -1
        topk_weights[num_valid:] = 0

        ab_strides1 = torch.full((e,), k, device="cuda", dtype=torch.int64)
        ab_strides2 = torch.full((e,), n, device="cuda", dtype=torch.int64)
        c_strides1 = torch.full((e,), 2 * n, device="cuda", dtype=torch.int64)
        c_strides2 = torch.full((e,), k, device="cuda", dtype=torch.int64)

        def run(m: int, randomize_workspace: bool) -> torch.Tensor:
            a1q, a1q_scale = moe_kernel_quantize_input(
                hidden_states[:m], None, torch.float8_e4m3fn, per_act_token
            )
            workspace13 = torch.zeros(
                m * topk * max(2 * n, k), device="cuda", dtype=mt.a.dtype
            )
            workspace2 = torch.zeros(
                m * topk * max(n, k), device="cuda", dtype=mt.a.dtype
            )
            if randomize_workspace:
                workspace13.random_()
                workspace2.random_()
            output = torch.zeros((m, k), device="cuda", dtype=mt.a.dtype)
            run_cutlass_moe_fp8(
                output,
                a1q,
                mt.w1_q,
                mt.w2_q,
                topk_ids[:m],
                MoEActivation.SILU,
                e,
                None,  # no expert_map
                mt.w1_scale,
                mt.w2_scale,
                a1q_scale,
                None,  # dynamic a2 scale
                ab_strides1,
                ab_strides2,
                c_strides1,
                c_strides2,
                workspace13,
                workspace2,
                None,
                mt.a.dtype,
                per_act_token,
                per_out_channel,
                False,
                topk_weights[:m],
                None,
            )
            return output

        expected = run(num_valid, randomize_workspace=False)
        assert expected.abs().max() > 0
        actual = run(num_tokens, randomize_workspace=True)
        torch.testing.assert_close(actual[:num_valid], expected, atol=5e-3, rtol=1e-3)
