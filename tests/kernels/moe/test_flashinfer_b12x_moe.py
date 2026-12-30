# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_device_capability_family(120):
    pytest.skip(
        reason="FlashInfer B12x MoE requires SM120 (RTX Pro 6000 / DGX Spark).",
        allow_module_level=True,
    )

from vllm.utils.flashinfer import has_flashinfer_b12x_moe

if not has_flashinfer_b12x_moe():
    pytest.skip(
        reason=(
            "FlashInfer B12xMoEWrapper not available in installed "
            "FlashInfer (needs PR #3080)."
        ),
        allow_module_level=True,
    )

# Import fp4_quantize after the skip guard — FlashInfer must be installed.
from flashinfer.fp4_quantization import fp4_quantize

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.kernels.moe.utils import make_dummy_moe_config, make_test_quant_config
from tests.kernels.utils import torch_moe
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import fused_topk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import nvfp4_moe_quant_config
from vllm.model_executor.layers.fused_moe.experts.flashinfer_b12x_moe import (
    FlashInferB12xExperts,
    _b12x_supports_shared_workspaces,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
    reorder_w1w3_to_w3w1,
)
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.workspace import current_workspace_manager, reset_workspace_manager

# Dimensions chosen to satisfy FP4 alignment requirements (k multiple of 256,
# n multiple of 128) while keeping tests fast.
MNK_FACTORS = [
    (2, 128, 256),
    (2, 256, 512),
    (16, 128, 256),
    (64, 256, 512),
]


def _process_b12x_weights(
    experts: FlashInferB12xExperts,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w1_scale_2: torch.Tensor,
    w2_scale_2: torch.Tensor,
) -> None:
    layer = SimpleNamespace(
        w13_weight_scale=w1_scale,
        w13_weight_scale_2=w1_scale_2,
        w2_weight_scale=w2_scale,
        w2_weight_scale_2=w2_scale_2,
    )
    experts.process_weights_after_loading(layer)


@pytest.mark.parametrize("m,n,k", MNK_FACTORS)
@pytest.mark.parametrize("e", [8, 16])
@pytest.mark.parametrize("topk", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@torch.inference_mode()
def test_flashinfer_b12x_moe(
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    dtype: torch.dtype,
    workspace_init,
):
    """Test FlashInferB12xExperts against a BF16 torch reference.

    The SM12x kernel takes BF16 hidden states directly and fuses token
    dispatch, W1 GEMM, SwiGLU, and W2 GEMM into one call.  We verify
    correctness against `torch_moe` using generous tolerances to account
    for the internal FP4 quantization of activations and weights.

    Scale convention
    ----------------
    The SM12x kernel uses `w1_alpha` as *both* the activation-quantisation
    global scale and the weight dequantisation factor.  These two roles are
    conflated into a single parameter in `launch_sm120_moe`, so they must
    equal the same value.  We use `global_scale = 1.0` for
    `fp4_quantize` so that `w1_alpha = ones` satisfies both roles
    simultaneously.  The alternative — vLLM's convention of baking a large
    `w_gs` into block-scale values and compensating with
    `g1_alphas = 1/w_gs` — is incompatible with this kernel.
    """
    set_random_seed(7)
    with set_current_vllm_config(
        VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))
    ):
        a = torch.randn((m, k), device="cuda", dtype=dtype) / 10

        # Generate BF16 reference weights in [gate, up] order.
        # Shape: w1=(e, 2n, k), w2=(e, k, n).
        w1_bf16 = torch.randn((e, 2 * n, k), device="cuda", dtype=dtype) / 15
        w2_bf16 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 15

        # ------------------------------------------------------------------ #
        # Quantise weights for the SM12x kernel using FlashInfer's convention:
        #   global_scale = 1.0   →   block_scale = max_abs_block / fp4_max
        #   w1_alpha = 1.0       (no extra global factor to compensate)
        #
        # The scale factors returned by fp4_quantize(..., is_sf_swizzled_layout=True)
        # are already in the swizzled 2D layout expected by convert_sf_to_mma_layout.
        # No additional swizzle_blockscale() call is needed.
        # ------------------------------------------------------------------ #
        gs = torch.ones(1, device="cuda", dtype=torch.float32)
        sf_vec_size = 16

        # W1: reorder BF16 from [gate, up] → [up, gate], then quantise.
        # Note: in reorder_w1w3_to_w3w1, "w1" refers to the gate projection
        # and "w3" refers to the up projection.
        # A dummy scale is passed and discarded; real scales come from
        # fp4_quantize after reordering.
        w1_reordered, _ = reorder_w1w3_to_w3w1(
            w1_bf16.clone(),
            torch.ones((e, 2 * n, 1), device="cuda", dtype=torch.float32),
        )
        w1_flat = w1_reordered.reshape(e * 2 * n, k)
        w1_q_flat, w1_sf_flat = fp4_quantize(
            w1_flat,
            global_scale=gs,
            sf_vec_size=sf_vec_size,
            is_sf_swizzled_layout=True,
        )
        w1_q = w1_q_flat.view(e, 2 * n, k // 2)  # uint8, packed FP4
        w1_blockscale = w1_sf_flat.view(e, 2 * n, w1_sf_flat.shape[1])  # float8

        # W2: no row reordering needed for the down-projection.
        w2_flat = w2_bf16.reshape(e * k, n)
        w2_q_flat, w2_sf_flat = fp4_quantize(
            w2_flat,
            global_scale=gs,
            sf_vec_size=sf_vec_size,
            is_sf_swizzled_layout=True,
        )
        w2_q = w2_q_flat.view(e, k, n // 2)  # uint8, packed FP4
        w2_blockscale = w2_sf_flat.view(e, k, w2_sf_flat.shape[1])  # float8

        # All per-expert alphas are 1.0 (global_scale = 1.0, no compensation).
        ones_e = torch.ones(e, device="cuda", dtype=torch.float32)

        quant_config = nvfp4_moe_quant_config(
            g1_alphas=ones_e,
            g2_alphas=ones_e,
            a1_gscale=ones_e,
            a2_gscale=ones_e,
            w1_scale=w1_blockscale,
            w2_scale=w2_blockscale,
        )

        moe_config = make_dummy_moe_config(
            num_experts=e,
            experts_per_token=topk,
            hidden_dim=k,
            intermediate_size=n,
            in_dtype=dtype,
        )

        experts = FlashInferB12xExperts(
            moe_config=moe_config,
            quant_config=quant_config,
        )

        _process_b12x_weights(
            experts,
            w1_blockscale,
            w2_blockscale,
            ones_e,
            ones_e,
        )

        kernel = mk.FusedMoEKernel(
            maybe_make_prepare_finalize(
                moe=moe_config,
                quant_config=quant_config,
                allow_new_interface=True,
                use_monolithic=False,
            ),
            experts,
        )

        score = torch.randn((m, e), device="cuda", dtype=dtype)
        topk_weights, topk_ids, _ = fused_topk(a, score, topk, renormalize=False)

        sm12x_output = kernel.apply(
            hidden_states=a,
            w1=w1_q,
            w2=w2_q,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            global_num_experts=e,
            activation=MoEActivation.SILU,
            apply_router_weight_on_input=False,
            expert_map=None,
        )

        # Reference: BF16 torch MoE using original [gate, up] BF16 weights.
        # torch_moe's SiluAndMul expects [gate, up] order, matching w1_bf16.
        torch_output = torch_moe(a, w1_bf16, w2_bf16, score, topk)

        torch.testing.assert_close(sm12x_output, torch_output, atol=2e-1, rtol=2e-1)


@pytest.mark.parametrize("m,n,k", MNK_FACTORS)
@pytest.mark.parametrize("e", [8, 16])
@pytest.mark.parametrize("topk", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@torch.inference_mode()
def test_flashinfer_b12x_moe_relu2(
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    dtype: torch.dtype,
    workspace_init,
):
    """Test FlashInferB12xExperts with ReLU2 (non-gated) activation.

    ReLU2 is used by Nemotron-H style models.  Unlike the gated SiLU
    path, w1 has shape [E, N, K] (not [E, 2N, K]) and the activation
    is relu(x)^2 without a gate/up split.
    """
    set_random_seed(7)
    with set_current_vllm_config(
        VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))
    ):
        a = torch.randn((m, k), device="cuda", dtype=dtype) / 10

        # Non-gated: w1 shape is (e, n, k), not (e, 2n, k).
        w1_bf16 = torch.randn((e, n, k), device="cuda", dtype=dtype) / 15
        w2_bf16 = torch.randn((e, k, n), device="cuda", dtype=dtype) / 15

        gs = torch.ones(1, device="cuda", dtype=torch.float32)
        sf_vec_size = 16

        # W1: no gate/up reordering for non-gated.
        w1_flat = w1_bf16.reshape(e * n, k)
        w1_q_flat, w1_sf_flat = fp4_quantize(
            w1_flat,
            global_scale=gs,
            sf_vec_size=sf_vec_size,
            is_sf_swizzled_layout=True,
        )
        w1_q = w1_q_flat.view(e, n, k // 2)
        w1_blockscale = w1_sf_flat.view(e, n, w1_sf_flat.shape[1])

        w2_flat = w2_bf16.reshape(e * k, n)
        w2_q_flat, w2_sf_flat = fp4_quantize(
            w2_flat,
            global_scale=gs,
            sf_vec_size=sf_vec_size,
            is_sf_swizzled_layout=True,
        )
        w2_q = w2_q_flat.view(e, k, n // 2)
        w2_blockscale = w2_sf_flat.view(e, k, w2_sf_flat.shape[1])

        ones_e = torch.ones(e, device="cuda", dtype=torch.float32)

        quant_config = nvfp4_moe_quant_config(
            g1_alphas=ones_e,
            g2_alphas=ones_e,
            a1_gscale=ones_e,
            a2_gscale=ones_e,
            w1_scale=w1_blockscale,
            w2_scale=w2_blockscale,
        )

        moe_config = make_dummy_moe_config(
            num_experts=e,
            experts_per_token=topk,
            hidden_dim=k,
            intermediate_size=n,
            in_dtype=dtype,
            activation=MoEActivation.RELU2_NO_MUL,
        )

        experts = FlashInferB12xExperts(
            moe_config=moe_config,
            quant_config=quant_config,
        )
        _process_b12x_weights(
            experts,
            w1_blockscale,
            w2_blockscale,
            ones_e,
            ones_e,
        )

        kernel = mk.FusedMoEKernel(
            maybe_make_prepare_finalize(
                moe=moe_config,
                quant_config=quant_config,
                allow_new_interface=True,
                use_monolithic=False,
            ),
            experts,
        )

        score = torch.randn((m, e), device="cuda", dtype=dtype)
        topk_weights, topk_ids, _ = fused_topk(a, score, topk, renormalize=False)

        b12x_output = kernel.apply(
            hidden_states=a,
            w1=w1_q,
            w2=w2_q,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            global_num_experts=e,
            activation=MoEActivation.RELU2_NO_MUL,
            apply_router_weight_on_input=False,
            expert_map=None,
        )

        torch_output = torch_moe(
            a,
            w1_bf16,
            w2_bf16,
            score,
            topk,
            activation=MoEActivation.RELU2_NO_MUL,
        )

        torch.testing.assert_close(
            b12x_output,
            torch_output,
            atol=2e-1,
            rtol=2e-1,
        )


@pytest.fixture
def b12x_device(workspace_init, default_vllm_config):
    if not _b12x_supports_shared_workspaces():
        pytest.skip("Installed FlashInfer B12xMoEWrapper lacks shared workspace args")

    set_random_seed(7)
    return torch.device("cuda", torch.accelerator.current_device_index())


def _make_b12x_layer(
    intermediate_size: int = 128,
) -> tuple[FlashInferB12xExperts, torch.Tensor, torch.Tensor]:
    config = make_dummy_moe_config(
        num_experts=8,
        experts_per_token=2,
        hidden_dim=256,
        intermediate_size=intermediate_size,
        max_num_tokens=4096,  # Exceed the static/dynamic cutover.
    )
    w1, w2, quant = make_test_quant_config(
        config.num_experts,
        intermediate_size,
        config.hidden_dim,
        config.in_dtype,
        quant_dtype="nvfp4",
    )
    experts = FlashInferB12xExperts(config, quant)
    assert quant.w1_scale is not None and quant.w2_scale is not None
    assert quant.g1_alphas is not None and quant.g2_alphas is not None
    _process_b12x_weights(
        experts, quant.w1_scale, quant.w2_scale, quant.g1_alphas, quant.g2_alphas
    )
    return experts, w1, w2


def test_flashinfer_b12x_moe_shared_workspace(b12x_device):
    first, _, _ = _make_b12x_layer()
    second, _, _ = _make_b12x_layer()
    other, _, _ = _make_b12x_layer(intermediate_size=256)
    w0 = first._get_wrapper(b12x_device)
    w1 = second._get_wrapper(b12x_device)
    different = other._get_wrapper(b12x_device)

    assert w0 is not w1
    for attr in ("_static_workspace", "_dynamic_workspace", "_moe_output"):
        buffer = getattr(w0, attr)
        assert buffer is not None
        assert getattr(w1, attr) is buffer
        assert getattr(different, attr) is not buffer

    layer_ref, wrapper_ref = weakref.ref(first), weakref.ref(w0)
    del first, w0
    gc.collect()
    assert layer_ref() is None
    assert wrapper_ref() is None
    assert second._get_wrapper(b12x_device) is w1


@torch.inference_mode()
def test_flashinfer_b12x_moe_shared_workspace_capture(b12x_device):
    """Both layer outputs must survive reuse during replay and locked eager runs."""
    layers = [_make_b12x_layer(), _make_b12x_layer()]
    config = layers[0][0].moe_config
    num_tokens = 16
    x = torch.randn(
        num_tokens, config.hidden_dim, device=b12x_device, dtype=config.in_dtype
    )
    routes = []
    for _layer in layers:
        scores = torch.randn(num_tokens, config.num_experts, device=b12x_device)
        weights, ids, _ = fused_topk(
            x, scores, config.experts_per_token, renormalize=False
        )
        routes.append((weights, ids))
    assert not torch.equal(routes[0][1], routes[1][1])

    def get_wrappers():
        return [layer._get_wrapper(b12x_device) for layer, _, _ in layers]

    def run_layers(outputs: torch.Tensor) -> None:
        for (experts, w1, w2), (weights, ids), output in zip(layers, routes, outputs):
            experts.apply(
                output=output,
                hidden_states=x,
                w1=w1,
                w2=w2,
                topk_weights=weights,
                topk_ids=ids,
                activation=config.activation,
                global_num_experts=config.num_experts,
                expert_map=None,
                a1q_scale=None,
                a2_scale=None,
                workspace13=None,
                workspace2=None,
                expert_tokens_meta=None,
                apply_router_weight_on_input=False,
            )

    captured = x.new_empty((len(layers), *x.shape))
    eager = torch.empty_like(captured)
    graph = torch.cuda.CUDAGraph()
    capture_stream = torch.cuda.Stream(device=b12x_device)
    capture_stream.wait_stream(torch.cuda.current_stream(b12x_device))
    with torch.cuda.stream(capture_stream):
        run_layers(eager)
        w0, w1 = get_wrappers()
        assert w0._moe_output is w1._moe_output
        with torch.cuda.graph(graph, stream=capture_stream):
            run_layers(captured)

    current_workspace_manager().lock()
    default_stream = torch.cuda.default_stream(b12x_device)
    default_stream.wait_stream(capture_stream)
    with torch.cuda.stream(default_stream):
        x.normal_()
        allocated = torch.accelerator.memory_allocated()
        graph.replay()
        run_layers(eager)
        assert torch.accelerator.memory_allocated() == allocated
        eager0, eager1 = get_wrappers()
        assert eager0 is w0 and eager1 is w1

        reset_workspace_manager()
        private = torch.empty_like(captured)
        run_layers(private)
        private0, private1 = get_wrappers()
        assert private0._moe_output is not private1._moe_output
        assert not torch.equal(private[0], private[1])
        torch.testing.assert_close(captured, private, atol=0, rtol=0)
        torch.testing.assert_close(eager, private, atol=0, rtol=0)


def test_flashinfer_b12x_moe_shared_workspace_reset(b12x_device):
    """Reset must release the entire bundle even with both layers still alive."""
    layers = [_make_b12x_layer()[0], _make_b12x_layer()[0]]
    before = torch.accelerator.memory_allocated()
    wrappers = [weakref.ref(layer._get_wrapper(b12x_device)) for layer in layers]
    assert torch.accelerator.memory_allocated() > before

    reset_workspace_manager()
    gc.collect()
    torch.accelerator.empty_cache()
    assert all(ref() is None for ref in wrappers)
    assert torch.accelerator.memory_allocated() <= before


if __name__ == "__main__":
    test_flashinfer_b12x_moe(16, 128, 256, 8, 2, torch.bfloat16)
