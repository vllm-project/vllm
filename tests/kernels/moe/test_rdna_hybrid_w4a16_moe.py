# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for RDNAHybridW4A16Experts (HIP decode + Triton prefill).

Compares both paths against torch_experts on dequantized symmetric int4
weights, loaded through the same repack as compressed-tensors checkpoints.
"""

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.kernels.moe.utils import make_dummy_moe_config
from tests.kernels.utils import torch_experts
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import fused_topk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import int4_w4a16_moe_quant_config
from vllm.model_executor.layers.fused_moe.experts.rdna_hybrid_w4a16_moe import (
    RDNAHybridW4A16Experts,
    _process_weights_rdna_hybrid,
    rdna_hybrid_w4a16_moe_kernel_available,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    pack_quantized_values_into_int32,
)
from vllm.scalar_type import scalar_types


def _make_weights(
    E: int, K: int, N: int, group_size: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns compressed-tensors packed [E, N, K//8] int32 weights,
    [E, N, K//G] scales and the dequantized [E, N, K] reference."""
    w = torch.randn(E, N, K // group_size, group_size, device="cuda") / 10
    scales = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 7
    w_q = torch.round(w / scales).clamp(-7, 7).to(torch.int32) + 8
    w_ref = ((w_q - 8) * scales).reshape(E, N, K).to(dtype)
    w_packed = torch.stack(
        [
            pack_quantized_values_into_int32(
                w_q[e].reshape(N, K), scalar_types.uint4, packed_dim=1
            )
            for e in range(E)
        ]
    )
    return w_packed, scales.squeeze(-1).to(dtype), w_ref


def _run(
    m: int,
    n: int,
    k: int,
    e: int,
    topk: int,
    group_size: int,
    dtype: torch.dtype = torch.float16,
    apply_router_weight_on_input: bool = False,
    graph_decode: bool = False,
):
    torch.manual_seed(1)
    w1, w1_scale, w1_ref = _make_weights(e, k, 2 * n, group_size, dtype)
    w2, w2_scale, w2_ref = _make_weights(e, n, k, group_size, dtype)
    w1, w2, w1_scale, w2_scale, *_ = _process_weights_rdna_hybrid(
        w1, w2, w1_scale, w2_scale
    )

    hidden = torch.randn(m, k, device="cuda", dtype=dtype) / 10
    scores = torch.randn(m, e, device="cuda", dtype=dtype)
    topk_weights, topk_ids, _ = fused_topk(hidden, scores, topk, False)

    quant_config = int4_w4a16_moe_quant_config(
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_zp=None,
        w2_zp=None,
        block_shape=[0, group_size],
    )
    moe_config = make_dummy_moe_config(
        num_experts=e,
        experts_per_token=topk,
        hidden_dim=k,
        intermediate_size=n,
        in_dtype=dtype,
    )
    experts = RDNAHybridW4A16Experts(moe_config=moe_config, quant_config=quant_config)
    experts.process_weights_after_loading(torch.nn.Module())
    kernel = mk.FusedMoEKernel(MoEPrepareAndFinalizeNoDPEPModular(), experts)

    with set_current_vllm_config(VllmConfig()):
        ref = torch_experts(
            hidden,
            w1_ref,
            w2_ref,
            topk_weight=topk_weights,
            topk_ids=topk_ids,
            global_num_experts=e,
            apply_router_weights_on_input=apply_router_weight_on_input,
        )

        def apply(hidden, topk_weights, topk_ids):
            return kernel.apply(
                hidden_states=hidden,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=MoEActivation.SILU,
                global_num_experts=e,
                expert_map=None,
                apply_router_weight_on_input=apply_router_weight_on_input,
            )

        if graph_decode:
            # Capture m=2 then m=1, as vLLM does, and replay only m=1.
            for x, w, i in [
                (hidden.repeat(2, 1), topk_weights.repeat(2, 1), topk_ids.repeat(2, 1)),
                (hidden, topk_weights, topk_ids),
            ]:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = apply(x, w, i)
            graph.replay()
        else:
            out = apply(hidden, topk_weights, topk_ids)
    atol = 2e-2 if dtype == torch.float16 else 4e-2
    torch.testing.assert_close(out, ref, atol=atol, rtol=0)
    # Outputs are small, so atol alone misses scale errors (e.g. a router
    # weight applied twice).
    assert (out - ref).float().norm() <= 0.02 * ref.float().norm()


@pytest.mark.skipif(
    not rdna_hybrid_w4a16_moe_kernel_available(),
    reason="RDNA hybrid W4A16 MoE kernel is not available",
)
@pytest.mark.parametrize("m", [1, 4, 16, 64])
@pytest.mark.parametrize(
    "n,k",
    [
        (256, 256),
        (512, 256),
        # Qwen3.5-A3B gate_up (K=2048) and down (K=512): tuned decode paths.
        (1024, 2048),
        (2048, 512),
    ],
)
@pytest.mark.parametrize("e,topk", [(8, 1), (8, 2), (16, 4)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rdna_hybrid_w4a16_moe(m, n, k, e, topk, dtype, workspace_init):
    """HIP for decode (m <= 5), Triton for prefill."""
    _run(m, n, k, e, topk, 128, dtype)


@pytest.mark.skipif(
    not rdna_hybrid_w4a16_moe_kernel_available(),
    reason="RDNA hybrid W4A16 MoE kernel is not available",
)
@pytest.mark.parametrize("m", [1, 4, 16, 64])
def test_rdna_hybrid_w4a16_moe_router_weight_on_input(m, workspace_init):
    """Router weight is applied once (topk == 1 only): HIP and Triton."""
    _run(m, 256, 256, 8, 1, 128, apply_router_weight_on_input=True)


@pytest.mark.skipif(
    not rdna_hybrid_w4a16_moe_kernel_available(),
    reason="RDNA hybrid W4A16 MoE kernel is not available",
)
@pytest.mark.parametrize(
    "m,k",
    [
        (1, 256),
        # block_size_m 2 and 4.
        (8, 256),
        (16, 256),
        (64, 256),
        # K * block_size_m exceeds the MoE LDS budget: the non-sml kernel.
        (16, 4096),
    ],
)
def test_rdna_hybrid_w4a16_moe_force_hip(m, k, monkeypatch, workspace_init):
    monkeypatch.setattr(RDNAHybridW4A16Experts, "MAX_SKINNY_BATCH_SIZE", 10000)
    _run(m, 256, k, 8, 2, 128)


@pytest.mark.skipif(
    not rdna_hybrid_w4a16_moe_kernel_available(),
    reason="RDNA hybrid W4A16 MoE kernel is not available",
)
def test_rdna_hybrid_w4a16_moe_decode_graphs(workspace_init):
    """Decode slot ids are filled outside CUDA graph capture, so a graph
    replayed without the one captured before it reads valid ids."""
    _run(1, 256, 256, 16, 2, 128, graph_decode=True)
