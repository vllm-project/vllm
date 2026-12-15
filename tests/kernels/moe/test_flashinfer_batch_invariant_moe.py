# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the FlashInfer batch-invariant bf16 MoE experts on SM10x."""

import pytest
import torch

from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.flashinfer_batch_invariant_moe import (  # noqa: E501
    FlashInferBatchInvariantExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
    convert_to_unquantized_kernel_format,
    make_unquantized_moe_kernel,
    select_unquantized_moe_backend,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.utils.torch_utils import set_random_seed

if not FlashInferBatchInvariantExperts._supports_current_device():
    pytest.skip(
        "Requires FlashInfer batch-invariant MoE on SM10x", allow_module_level=True
    )

pytestmark = pytest.mark.usefixtures("vllm_config", "workspace_init")

# The GEMM1 output is O(0.5) at these tensor scales, so this limit clamps.
_SWIGLU_LIMIT = 0.3


@pytest.fixture
def vllm_config(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with set_current_vllm_config(
        VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))
    ):
        yield


def _make_moe_config(
    e: int,
    topk: int,
    k: int,
    n: int,
    activation: MoEActivation = MoEActivation.SILU,
    swiglu_limit: float | None = None,
    moe_backend: str = "flashinfer_batch_invariant",
) -> FusedMoEConfig:
    return FusedMoEConfig(
        num_experts=e,
        experts_per_token=topk,
        hidden_dim=k,
        intermediate_size=n,
        num_local_experts=e,
        num_logical_experts=e,
        activation=activation,
        device="cuda",
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=512,
        swiglu_limit=swiglu_limit,
        moe_backend=moe_backend,
    )


def _random_moe_inputs(m, n, k, e, topk, activation):
    """`(hidden_states, w13, w2, topk_weights, topk_ids)`, weights in the
    checkpoint layout."""
    hidden_states = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) / 10
    hidden_states *= (512 / k) ** 0.5
    w13_rows = 2 * n if activation.is_gated else n
    w13 = torch.randn((e, w13_rows, k), device="cuda", dtype=torch.bfloat16) / 15
    w2 = torch.randn((e, k, n), device="cuda", dtype=torch.bfloat16) / 15
    score = torch.randn((m, e), device="cuda", dtype=torch.bfloat16)
    topk_weights, topk_ids, _ = fused_topk(hidden_states, score, topk, renormalize=True)
    return hidden_states, w13, w2, topk_weights, topk_ids


def _reference(moe_config, a, w13, w2, topk_weights, topk_ids):
    """fp32 MoE with vLLM's `apply_moe_activation` and a bf16 hand-off of the
    activated intermediate."""
    activation_config = ApplyMoEActivationConfig.from_configs(
        moe_config, FusedMoEQuantConfig.make()
    )
    m, topk = topk_ids.shape
    x = a.view(m, 1, -1).repeat(1, topk, 1).reshape(m * topk, -1)
    flat_ids = topk_ids.reshape(-1)
    out = torch.zeros(m * topk, w2.shape[1], dtype=torch.float32, device=a.device)
    for expert in range(w13.shape[0]):
        mask = flat_ids == expert
        if mask.any():
            gemm1 = x[mask].float() @ w13[expert].float().T
            h = gemm1.new_empty(gemm1.shape[0], w2.shape[2])
            apply_moe_activation(
                moe_config.activation, h, gemm1, activation_config=activation_config
            )
            out[mask] = h.to(a.dtype).float() @ w2[expert].float().T
    return (out.view(m, topk, -1) * topk_weights.view(m, topk, 1).float()).sum(dim=1)


class _Kernel:
    """The oracle-built kernel on converted copies of checkpoint weights."""

    def __init__(self, moe_config, w13, w2):
        backend = UnquantizedMoeBackend.FLASHINFER_BATCH_INVARIANT
        self.moe_config = moe_config
        self.w13, self.w2 = convert_to_unquantized_kernel_format(
            backend, moe_config, w13.clone(), w2.clone()
        )
        self.kernel = make_unquantized_moe_kernel(
            FusedMoEQuantConfig.make(),
            moe_config,
            backend,
            FlashInferBatchInvariantExperts,
        )

    def __call__(self, a, topk_weights, topk_ids, apply_router_weight_on_input=False):
        output = self.kernel.apply(
            hidden_states=a,
            w1=self.w13,
            w2=self.w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=self.moe_config.activation,
            global_num_experts=self.moe_config.num_experts,
            expert_map=None,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )
        assert isinstance(output, torch.Tensor)
        return output


@pytest.mark.parametrize(
    "m,n,k,e,topk",
    [
        (16, 128, 512, 8, 2),
        (3, 768, 2048, 128, 8),  # Qwen3-30B-A3B, decode
        (300, 768, 2048, 128, 8),
        (16, 1792, 4096, 8, 2),  # Mixtral-8x7B TP8 shard
    ],
)
@pytest.mark.parametrize(
    "activation,limit",
    [
        (MoEActivation.SILU, None),
        (MoEActivation.SILU, _SWIGLU_LIMIT),
        (MoEActivation.RELU2_NO_MUL, None),
    ],
)
@torch.inference_mode()
def test_flashinfer_batch_invariant_moe(m, n, k, e, topk, activation, limit):
    set_random_seed(7)
    a, w13, w2, topk_weights, topk_ids = _random_moe_inputs(
        m, n, k, e, topk, activation
    )
    moe_config = _make_moe_config(e, topk, k, n, activation, swiglu_limit=limit)
    torch.testing.assert_close(
        _Kernel(moe_config, w13, w2)(a, topk_weights, topk_ids).float(),
        _reference(moe_config, a, w13, w2, topk_weights, topk_ids),
        atol=2e-2,
        rtol=2e-2,
    )


@pytest.mark.parametrize(
    "activation,limit",
    [
        (MoEActivation.SILU, None),
        (MoEActivation.SILU, _SWIGLU_LIMIT),
        (MoEActivation.RELU2_NO_MUL, None),
    ],
)
@torch.inference_mode()
def test_flashinfer_batch_invariant_moe_is_batch_invariant(activation, limit):
    """A token's output row is bitwise the same whatever the batch it is in:
    alone, in prefixes and suffixes that cross the kernel's tile and record
    boundaries up to M=8192, and in a permuted batch."""
    set_random_seed(11)
    m, n, k, e, topk = 8192, 768, 2048, 128, 8
    a, w13, w2, topk_weights, topk_ids = _random_moe_inputs(
        m, n, k, e, topk, activation
    )
    kernel = _Kernel(
        _make_moe_config(e, topk, k, n, activation, swiglu_limit=limit), w13, w2
    )
    full = kernel(a, topk_weights, topk_ids)
    for rows in (1, 7, 16, 64, 65, 128, 257, 1024, 4097):
        assert torch.equal(
            kernel(a[:rows], topk_weights[:rows], topk_ids[:rows]), full[:rows]
        ), rows
    tail = m - 257
    assert torch.equal(
        kernel(a[tail:], topk_weights[tail:], topk_ids[tail:]), full[tail:]
    )
    perm = torch.randperm(m, device="cuda")
    assert torch.equal(kernel(a[perm], topk_weights[perm], topk_ids[perm]), full[perm])


@torch.inference_mode()
def test_flashinfer_batch_invariant_moe_cuda_graph_and_weight_update():
    """A captured call replays the eager result, and an in-place update of
    the weight storage (as a layerwise reload does) reaches both the eager
    path and the captured graph."""
    set_random_seed(13)
    m, n, k, e, topk = 32, 256, 1024, 16, 4
    a, w13, w2, topk_weights, topk_ids = _random_moe_inputs(
        m, n, k, e, topk, MoEActivation.SILU
    )
    moe_config = _make_moe_config(e, topk, k, n)
    kernel = _Kernel(moe_config, w13, w2)
    eager = kernel(a, topk_weights, topk_ids).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel(a, topk_weights, topk_ids)
    graph.replay()
    assert torch.equal(captured, eager)

    _, new_w13, new_w2, _, _ = _random_moe_inputs(m, n, k, e, topk, MoEActivation.SILU)
    fresh = _Kernel(moe_config, new_w13, new_w2)
    kernel.w13.copy_(fresh.w13)
    kernel.w2.copy_(fresh.w2)
    expected = fresh(a, topk_weights, topk_ids)
    assert torch.equal(kernel(a, topk_weights, topk_ids), expected)
    graph.replay()
    assert torch.equal(captured, expected)


@torch.inference_mode()
def test_flashinfer_batch_invariant_moe_router_weight_on_input():
    """With the router weights applied to the input (top-1, e.g. Llama 4),
    the kernel combines with unit scales."""
    set_random_seed(5)
    m, n, k, e, topk = 16, 128, 512, 8, 1
    a, w13, w2, topk_weights, topk_ids = _random_moe_inputs(
        m, n, k, e, topk, MoEActivation.SILU
    )
    moe_config = _make_moe_config(e, topk, k, n)
    output = _Kernel(moe_config, w13, w2)(
        a, topk_weights, topk_ids, apply_router_weight_on_input=True
    )
    weighted_a = (a * topk_weights).to(a.dtype)
    reference = _reference(
        moe_config, weighted_a, w13, w2, torch.ones_like(topk_weights), topk_ids
    )
    torch.testing.assert_close(output.float(), reference, atol=2e-2, rtol=2e-2)


def test_flashinfer_batch_invariant_backend_selection(monkeypatch):
    """The backend is opt-in: `auto` never picks it, and an explicit request
    needs `VLLM_BATCH_INVARIANT=1` and refuses what the kernel does not
    support."""
    moe_config = _make_moe_config(8, 2, 512, 128)
    backend, experts_cls = select_unquantized_moe_backend(moe_config)
    assert backend == UnquantizedMoeBackend.FLASHINFER_BATCH_INVARIANT
    assert experts_cls is FlashInferBatchInvariantExperts

    auto = _make_moe_config(8, 2, 512, 128, moe_backend="auto")
    assert select_unquantized_moe_backend(auto)[0] != (
        UnquantizedMoeBackend.FLASHINFER_BATCH_INVARIANT
    )

    biased = _make_moe_config(8, 2, 512, 128)
    biased.has_bias = True
    with pytest.raises(ValueError, match="expert bias"):
        select_unquantized_moe_backend(biased)

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    with pytest.raises(ValueError, match="VLLM_BATCH_INVARIANT"):
        select_unquantized_moe_backend(moe_config)

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    assert not FlashInferBatchInvariantExperts._supports_current_device()
