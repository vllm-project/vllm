# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for MoE with non-gated activations (*_no_mul).

These tests verify that MoE layers work correctly with activations like
silu_no_mul, gelu_no_mul, relu2_no_mul where the activation output dimension
equals N (not N // 2 like gated activations).
"""

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    apply_moe_activation,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.platforms import current_platform

DEVICE = current_platform.device_type

pytestmark = [
    pytest.mark.skipif(
        not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
        reason="Triton MoE kernels require a CUDA-alike or XPU device.",
    ),
    pytest.mark.skipif(
        current_platform.is_cuda_alike()
        and not current_platform.has_device_capability(80),
        reason="Triton MoE kernels require compute capability >= 8.0 on CUDA/ROCm.",
    ),
]

# Test parameters
M_SIZES = [1, 16, 64]
N_SIZES = [128, 256]
K_SIZES = [64, 128]
TOPK_VALUES = [1, 2]
NUM_EXPERTS = 8
NO_MUL_ACTIVATIONS = [
    MoEActivation.SILU_NO_MUL,
    MoEActivation.GELU_NO_MUL,
    MoEActivation.RELU2_NO_MUL,
    MoEActivation.CLAMPED_RELU2_NO_MUL,
]


def test_apply_moe_activation_supported_contract():
    supported = {
        activation
        for activation in MoEActivation
        if apply_moe_activation_supported(activation)
    }

    assert supported == set(MoEActivation) - {MoEActivation.RELU2}


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA or ROCm"
)
@pytest.mark.parametrize(
    "activation",
    [
        activation
        for activation in MoEActivation
        if apply_moe_activation_supported(activation)
    ],
)
@torch.inference_mode()
def test_supported_apply_moe_activation_executes(activation: MoEActivation):
    output_width = 64
    input_width = output_width * 2 if activation.is_gated else output_width
    input = torch.randn(2, input_width, device="cuda", dtype=torch.bfloat16)
    output = torch.empty(2, output_width, device="cuda", dtype=torch.bfloat16)
    activation_config = ApplyMoEActivationConfig()
    if activation == MoEActivation.SITU:
        activation_config = ApplyMoEActivationConfig(activation_situ_beta=1.0)
    elif activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE:
        activation_config = ApplyMoEActivationConfig(clamp_limit=7.0)
    elif activation == MoEActivation.CLAMPED_RELU2_NO_MUL:
        activation_config = ApplyMoEActivationConfig(
            activation_clamped_relu2_limit=16.0
        )

    apply_moe_activation(activation, output, input, activation_config=activation_config)

    assert torch.isfinite(output).all()


@pytest.mark.parametrize("activation", list(MoEActivation))
def test_triton_activation_metadata_tracks_shared_apply(activation: MoEActivation):
    assert TritonExperts._supports_activation(
        activation
    ) == apply_moe_activation_supported(activation)


def make_test_tensors(
    m: int,
    n: int,
    k: int,
    num_experts: int,
    topk: int,
    dtype: torch.dtype = torch.bfloat16,
    device: str = DEVICE,
):
    """Create test tensors for MoE with non-gated activation.

    For non-gated activations (*_no_mul):
    - w1: (E, N, K) - projects from K to N
    - w2: (E, K, N) - projects from N back to K (note: N, not N//2)
    """
    hidden_states = torch.randn(m, k, dtype=dtype, device=device)

    # For non-gated: w1 projects K -> N, w2 projects N -> K
    w1 = torch.randn(num_experts, n, k, dtype=dtype, device=device) * 0.1
    w2 = torch.randn(num_experts, k, n, dtype=dtype, device=device) * 0.1

    topk_weights = torch.ones(m, topk, dtype=torch.float32, device=device) / topk
    topk_ids = torch.randint(0, num_experts, (m, topk), device=device)

    return hidden_states, w1, w2, topk_weights, topk_ids


@pytest.mark.parametrize("m", M_SIZES)
@pytest.mark.parametrize("n", N_SIZES)
@pytest.mark.parametrize("k", K_SIZES)
@pytest.mark.parametrize("topk", TOPK_VALUES)
@pytest.mark.parametrize("activation", NO_MUL_ACTIVATIONS)
@torch.inference_mode()
def test_triton_experts_no_mul_activation(
    m: int,
    n: int,
    k: int,
    topk: int,
    activation: MoEActivation,
):
    hidden_states, w1, w2, topk_weights, topk_ids = make_test_tensors(
        m, n, k, NUM_EXPERTS, topk
    )

    moe_config = make_dummy_moe_config()
    moe_config.activation_clamped_relu2_limit = 16.0
    experts = TritonExperts(
        moe_config=moe_config,
        quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
    )

    ws1_shape, ws2_shape, out_shape = experts.workspace_shapes(
        M=m,
        N=n,
        K=k,
        topk=topk,
        global_num_experts=NUM_EXPERTS,
        local_num_experts=NUM_EXPERTS,
        expert_tokens_meta=None,
        activation=activation,
    )

    # Verify workspace shapes are correct for no_mul activation
    # workspace1 should handle activation_out_dim = N (not N//2)
    assert ws1_shape == (m, topk, n), (
        f"workspace1 shape mismatch: expected {(m, topk, n)}, got {ws1_shape}"
    )
    # workspace2 should handle max(N, K) for intermediate_cache1/cache3
    assert ws2_shape == (m, topk, max(n, k)), (
        f"workspace2 shape mismatch: expected {(m, topk, max(n, k))}, got {ws2_shape}"
    )
    assert out_shape == (m, k), (
        f"output shape mismatch: expected {(m, k)}, got {out_shape}"
    )

    workspace1 = torch.empty(
        ws1_shape[0] * ws1_shape[1] * ws1_shape[2],
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    workspace2 = torch.empty(
        ws2_shape[0] * ws2_shape[1] * ws2_shape[2],
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    output = torch.zeros(m, k, dtype=hidden_states.dtype, device=hidden_states.device)

    experts.apply(
        output=output,
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=activation,
        global_num_experts=NUM_EXPERTS,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=workspace1,
        workspace2=workspace2,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )

    assert output.shape == (m, k), f"Expected shape {(m, k)}, got {output.shape}"
    assert not torch.isnan(output).any(), "Output contains NaN"
    assert not torch.isinf(output).any(), "Output contains Inf"
    assert output.abs().sum() > 0, "Output is all zeros"


@torch.inference_mode()
def test_workspace_shapes_no_mul_vs_gated():
    """Test that workspace shapes differ correctly between gated and non-gated."""
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts

    M, N, K, topk = 64, 256, 128, 2

    experts = TritonExperts(
        moe_config=make_dummy_moe_config(),
        quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
    )

    ws1_no_mul, _, out_no_mul = experts.workspace_shapes(
        M, N, K, topk, 8, 8, None, MoEActivation.SILU_NO_MUL
    )

    ws1_gated, _, out_gated = experts.workspace_shapes(
        M, N, K, topk, 8, 8, None, MoEActivation.SILU
    )

    # For no_mul: activation_out_dim = N
    # For gated: activation_out_dim = N // 2
    # workspace1 only holds intermediate_cache2 (activation_out_dim);
    # FusedMoEKernelModularImpl sizes common_workspace to max(ws1, output).
    activation_out_dim_no_mul = N
    activation_out_dim_gated = N // 2

    assert ws1_no_mul[2] == activation_out_dim_no_mul, (
        f"no_mul workspace1 last dim should be {activation_out_dim_no_mul}"
    )
    assert ws1_gated[2] == activation_out_dim_gated, (
        f"gated workspace1 last dim should be {activation_out_dim_gated}"
    )

    # Output shapes should be the same
    assert out_no_mul == out_gated == (M, K)


@torch.inference_mode()
def test_adjust_n_for_activation():
    """Test the adjust_N_for_activation method."""
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts

    experts = TritonExperts(
        moe_config=make_dummy_moe_config(),
        quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
    )

    N = 256

    # Gated activations should return N // 2
    assert experts.adjust_N_for_activation(N, MoEActivation.SILU) == N // 2
    assert experts.adjust_N_for_activation(N, MoEActivation.GELU) == N // 2

    # Non-gated activations should return N
    assert experts.adjust_N_for_activation(N, MoEActivation.SILU_NO_MUL) == N
    assert experts.adjust_N_for_activation(N, MoEActivation.GELU_NO_MUL) == N
    assert experts.adjust_N_for_activation(N, MoEActivation.RELU2_NO_MUL) == N


@torch.inference_mode()
def test_modular_moe_workspace_shapes_and_allocate_buffers():
    """Verify modular MoE workspace sizing via WorkspaceManager."""
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEQuantConfig,
        int4_w4a16_moe_quant_config,
        nvfp4_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import (
        CutlassExpertsFp4,
        CutlassExpertsMxfp4,
    )
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEKernelModularImpl,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        init_workspace_manager,
    )

    device = torch.device(DEVICE)
    dtype = torch.bfloat16
    elem_bytes = torch.tensor([], dtype=dtype).element_size()
    moe = make_dummy_moe_config(
        num_experts=16, experts_per_token=8, hidden_dim=7168, intermediate_size=256
    )
    d = torch.empty(1, device=device)

    def alloc(exp, m: int, n: int, k: int, topk: int, act: MoEActivation):
        init_workspace_manager(device)
        impl = FusedMoEKernelModularImpl(MoEPrepareAndFinalizeNoDPEPModular(), exp)
        ws13, ws2, out, _ = impl._allocate_buffers(
            M_full=m,
            M_chunk=m,
            N=n,
            K=k,
            top_k=topk,
            global_num_experts=16,
            local_num_experts=16,
            expert_tokens_meta=None,
            activation=act,
            out_dtype=dtype,
            device=device,
        )
        wm = sum(
            t.nbytes
            for t in current_workspace_manager()._current_workspaces
            if t is not None
        )
        return ws13.shape, ws2.shape, out.shape, wm

    silu, no_mul = MoEActivation.SILU, MoEActivation.SILU_NO_MUL
    triton = TritonExperts(moe_config=moe, quant_config=FUSED_MOE_UNQUANTIZED_CONFIG)
    expected_wm = (max(1024 * 8 * 256, 1024 * 7168) + 1024 * 8 * 7168) * elem_bytes
    assert alloc(triton, 1024, 512, 7168, 8, silu) == (
        (1024, 8, 256),
        (1024, 8, 7168),
        (1024, 7168),
        expected_wm,
    )
    assert alloc(triton, 64, 512, 7168, 8, no_mul)[0] == (64, 8, 512)
    assert alloc(triton, 0, 512, 7168, 8, silu)[:3] == (
        (0, 8, 256),
        (0, 8, 7168),
        (0, 7168),
    )

    marlin = MarlinExperts(
        moe_config=moe,
        quant_config=int4_w4a16_moe_quant_config(w1_scale=d, w2_scale=d),
    )
    assert alloc(marlin, 1024, 256, 7168, 8, silu) == (
        (1024 * 8, 256),
        (1024 * 8 * 7168,),
        (1024, 7168),
        expected_wm,
    )
    assert alloc(marlin, 64, 512, 256, 4, no_mul)[:2] == (
        (64 * 4, 512),
        (64 * 4 * 512,),
    )
    assert alloc(marlin, 0, 256, 7168, 8, silu)[:3] == ((0, 256), (0,), (0, 7168))

    def fp4(c: float | None = None) -> FusedMoEQuantConfig:
        return nvfp4_moe_quant_config(d, d, d, d, d, d, gemm1_clamp_limit=c)

    def mxfp4(c: float | None = None) -> FusedMoEQuantConfig:
        return FusedMoEQuantConfig.make(
            "mxfp4", w1_scale=d, w2_scale=d, gemm1_clamp_limit=c
        )

    for cls, cfg in ((CutlassExpertsFp4, fp4), (CutlassExpertsMxfp4, mxfp4)):
        exp = cls(moe_config=moe, quant_config=cfg(None))
        clamped = cls(moe_config=moe, quant_config=cfg(7.0))
        assert alloc(exp, 64, 3072, 4096, 8, silu) == (
            (64 * 8, 4096),
            (0,),
            (64, 4096),
            64 * 8 * 4096 * elem_bytes,
        )
        assert alloc(exp, 64, 1536, 4096, 8, no_mul)[1] == (64 * 8, 1536)
        assert alloc(clamped, 64, 3072, 4096, 8, silu)[1] == (64 * 8, 1536)
        assert alloc(exp, 0, 3072, 4096, 8, silu)[:3] == ((0, 4096), (0,), (0, 4096))


@torch.inference_mode()
def test_triton_no_mul_apply_shared_output_larger_than_ws13():
    """Verify Triton no-mul apply when shared output exceeds activation scratch."""
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEKernelModularImpl,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    torch.manual_seed(0)
    m, n, k, num_experts, topk = 7, 128, 512, 8, 2
    hidden_states, w1, w2, topk_weights, topk_ids = make_test_tensors(
        m, n, k, num_experts, topk
    )
    experts = TritonExperts(
        moe_config=make_dummy_moe_config(
            num_experts=num_experts,
            experts_per_token=topk,
            hidden_dim=k,
            intermediate_size=n,
        ),
        quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
    )
    init_workspace_manager(hidden_states.device)
    impl = FusedMoEKernelModularImpl(MoEPrepareAndFinalizeNoDPEPModular(), experts)
    ws13, ws2, fused_out, _ = impl._allocate_buffers(
        M_full=m,
        M_chunk=m,
        N=n,
        K=k,
        top_k=topk,
        global_num_experts=num_experts,
        local_num_experts=num_experts,
        expert_tokens_meta=None,
        activation=MoEActivation.SILU_NO_MUL,
        out_dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    assert ws13.shape == (m, topk, n)
    assert fused_out.shape == (m, k)
    assert fused_out.data_ptr() == ws13.data_ptr()

    fused_out.fill_(float("nan"))
    ws2.fill_(float("nan"))

    ref_ws13 = torch.empty(
        (m, topk, k), dtype=hidden_states.dtype, device=hidden_states.device
    )
    ref_ws2 = torch.empty_like(ws2)
    ref_out = torch.empty(
        (m, k), dtype=hidden_states.dtype, device=hidden_states.device
    )

    def _run(
        ws13_buf: torch.Tensor, ws2_buf: torch.Tensor, out_buf: torch.Tensor
    ) -> None:
        experts.apply(
            output=out_buf,
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU_NO_MUL,
            global_num_experts=num_experts,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=ws13_buf,
            workspace2=ws2_buf,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )

    _run(ws13, ws2, fused_out)
    _run(ref_ws13, ref_ws2, ref_out)

    assert torch.isfinite(fused_out).all()
    assert torch.equal(fused_out, ref_out)
