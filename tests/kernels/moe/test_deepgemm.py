# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit-test DeepGEMM FP8 and FP4 kernels (no DeepEP).
Compare DeepGEMM path against the Triton fallback inside vLLM's fused_experts.
"""

import dataclasses
import importlib
import math
from types import SimpleNamespace

import pytest
import torch

# vLLM fused-expert reference (Triton fallback + DeepGEMM option)
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEQuantConfig,
    FusedMoEQuantDesc,
    fp8_w8a8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
    deepgemm_moe_permute,
    ep_gather,
)
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
    _fp8_workspace_shape,
)
from vllm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe import (
    TritonOrDeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.utils.deep_gemm import (
    calc_diff,
    is_deep_gemm_supported,
    per_block_cast_to_fp8,
)
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    lock_workspace,
    unlock_workspace,
)

BLOCK_SIZE = [128, 128]


def test_ep_gather_uses_64_bit_row_offsets():
    hidden_size = 4096
    source_row = 1 << 18
    input_tensor = torch.empty(
        (source_row + 1, hidden_size),
        device="cuda",
        dtype=torch.bfloat16,
    )
    input_tensor[source_row].fill_(1)
    output = torch.empty((1, hidden_size), device="cuda", dtype=torch.bfloat16)

    ep_gather(
        input_tensor=input_tensor,
        recv_topk_ids=torch.zeros((1, 1), device="cuda", dtype=torch.int64),
        recv_topk_weight=torch.ones((1, 1), device="cuda", dtype=torch.float32),
        input_index=torch.full((1, 1), source_row, device="cuda", dtype=torch.int32),
        expert_map=None,
        output_tensor=output,
    )

    torch.testing.assert_close(output, torch.ones_like(output), rtol=0, atol=0)


def test_ep_gather_uses_64_bit_output_row_offsets():
    hidden_size = 6144
    output_row = (1 << 31) // hidden_size + 1
    num_rows = output_row + 1
    output = torch.empty(
        (num_rows, hidden_size),
        device="cuda",
        dtype=torch.bfloat16,
    )

    ep_gather(
        input_tensor=torch.ones((1, hidden_size), device="cuda", dtype=torch.bfloat16),
        recv_topk_ids=torch.zeros((num_rows, 1), device="cuda", dtype=torch.int64),
        recv_topk_weight=torch.ones((num_rows, 1), device="cuda", dtype=torch.float32),
        input_index=torch.zeros((num_rows, 1), device="cuda", dtype=torch.int32),
        expert_map=None,
        output_tensor=output,
    )

    torch.testing.assert_close(output, torch.ones_like(output), rtol=0, atol=0)


@pytest.mark.parametrize("workspace_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_columns", [2048, 6144, 6145])
def test_fp8_workspace_shape(workspace_dtype, num_columns):
    num_rows = 17
    shape = _fp8_workspace_shape(num_rows, num_columns, workspace_dtype)

    allocated_bytes = math.prod(shape) * workspace_dtype.itemsize
    required_bytes = num_rows * num_columns * torch.float8_e4m3fn.itemsize

    assert allocated_bytes >= required_bytes
    assert allocated_bytes - required_bytes < num_rows * workspace_dtype.itemsize


@pytest.mark.skipif(not is_deep_gemm_supported(), reason="Requires deep_gemm kernels")
def test_deepgemm_moe_permute_initializes_padding_scales(workspace_init):
    hidden_states = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
    activations, scales = per_token_group_quant_fp8(
        hidden_states,
        group_size=128,
        use_ue8m0=True,
    )
    topk_ids = torch.tensor([[0], [1]], device="cuda", dtype=torch.int64)

    _, permuted_scales, expert_ids, _, _ = deepgemm_moe_permute(
        aq=activations,
        aq_scale=scales,
        topk_ids=topk_ids,
        local_num_experts=2,
        expert_map=None,
        expert_tokens_meta=None,
    )

    padding = expert_ids < 0
    assert padding.any()
    torch.testing.assert_close(
        permuted_scales[padding],
        torch.zeros_like(permuted_scales[padding]),
        rtol=0,
        atol=0,
    )


def make_block_quant_fp8_weights(
    e: int,
    n: int,
    k: int,
    block_size: list[int],
):
    """Generate (w1, w2) expert weights and their per-block scale tensors
    in FP8 block-quantized format.

      w1 shape: (E, 2N, K)
      w2 shape: (E, K, N)
    """
    dtype = torch.bfloat16
    fp8_max, fp8_min = (
        torch.finfo(torch.float8_e4m3fn).max,
        torch.finfo(torch.float8_e4m3fn).min,
    )

    # bf16 reference weights
    w1_bf16 = torch.randn(e, 2 * n, k, device="cuda", dtype=dtype) / 10
    w2_bf16 = torch.randn(e, k, n, device="cuda", dtype=dtype) / 10
    w1_bf16.clamp_(fp8_min, fp8_max)
    w2_bf16.clamp_(fp8_min, fp8_max)

    block_n, block_k = block_size
    n_tiles_w1 = math.ceil((2 * n) / block_n)
    k_tiles_w1 = math.ceil(k / block_k)
    n_tiles_w2 = math.ceil(k / block_n)
    k_tiles_w2 = math.ceil(n / block_k)

    w1 = torch.empty_like(w1_bf16, dtype=torch.float8_e4m3fn)
    w2 = torch.empty_like(w2_bf16, dtype=torch.float8_e4m3fn)
    w1_s = torch.empty(e, n_tiles_w1, k_tiles_w1, device="cuda", dtype=torch.float32)
    w2_s = torch.empty(e, n_tiles_w2, k_tiles_w2, device="cuda", dtype=torch.float32)

    for i in range(e):
        w1[i], w1_s[i] = per_block_cast_to_fp8(
            w1_bf16[i], block_size=block_size, use_ue8m0=True
        )
        w2[i], w2_s[i] = per_block_cast_to_fp8(
            w2_bf16[i], block_size=block_size, use_ue8m0=True
        )

    return w1, w2, w1_s, w2_s


@pytest.mark.parametrize("num_tokens", [16, 129, 512])
@pytest.mark.parametrize("with_metadata", [False, True])
@pytest.mark.skipif(not is_deep_gemm_supported(), reason="Requires deep_gemm kernels")
def test_block_fp8_padding_on_graph_replay(num_tokens, with_metadata, monkeypatch):
    """Both FP8 GEMMs consume only live rows as routing changes on replay."""
    from unittest.mock import Mock

    import vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe as impl
    from vllm.utils.deep_gemm import DeepGemmQuantScaleFMT

    if not (
        impl.current_platform.is_device_capability_family(90)
        or (
            impl.current_platform.is_device_capability_family(100)
            and DeepGemmQuantScaleFMT.from_oracle() == DeepGemmQuantScaleFMT.UE8M0
        )
    ):
        pytest.skip("Prefix-sum FP8 dispatch requires SM90 or SM10.x")

    torch.manual_seed(0)
    e, n, k, topk = 8, 1024, 512, 2
    x = torch.randn(num_tokens, k, device="cuda", dtype=torch.bfloat16) / 10
    aq, scales = per_token_group_quant_fp8(x, 128, use_ue8m0=True)
    w1, w2, s1, s2 = make_block_quant_fp8_weights(e, n, k, BLOCK_SIZE)
    quant = fp8_w8a8_moe_quant_config(w1_scale=s1, w2_scale=s2, block_shape=BLOCK_SIZE)
    experts = impl.DeepGemmExperts(make_dummy_moe_config(), quant)
    ids = torch.zeros(num_tokens, topk, device="cuda", dtype=torch.int64)
    weights = torch.full((num_tokens, topk), 0.5, device="cuda")
    counts = torch.zeros(e, device="cuda", dtype=torch.int32)
    metadata = mk.ExpertTokensMetadata(counts, None) if with_metadata else None
    shapes = experts.workspace_shapes(
        num_tokens, 2 * n, k, topk, e, e, metadata, MoEActivation.SILU
    )

    def route(mode):
        ids[:, 0] = torch.arange(num_tokens, device="cuda") % e
        ids[:, 1] = (ids[:, 0] + 1) % e
        if mode == 1:
            ids.fill_(-1)
            ids[:1, 0] = e - 1
        elif mode == 2:
            ids.fill_(-1)
        counts.copy_(torch.bincount(ids[ids >= 0], minlength=e).int())

    route(0)
    variants = []
    for dense in (True, False):
        ws1, ws2, output = [
            torch.empty(shape, device="cuda", dtype=torch.bfloat16) for shape in shapes
        ]

        def invoke(output=output, ws1=ws1, ws2=ws2):
            experts.apply(
                output,
                aq,
                w1,
                w2,
                weights,
                ids,
                MoEActivation.SILU,
                e,
                None,
                scales,
                None,
                ws1,
                ws2,
                metadata,
                False,
            )

        with monkeypatch.context() as mp:
            if dense:
                platform = Mock(wraps=impl.current_platform)
                platform.is_device_capability_family.return_value = False
                mp.setattr(impl, "current_platform", platform)
            gemm = impl.m_grouped_fp8_gemm_nt_contiguous
            calls: list[int] = []

            def check_layout(*args, dense=dense, calls=calls, gemm=gemm, **kwargs):
                assert kwargs.get("use_psum_layout", False) == (not dense)
                calls.append(args[3].numel())
                return gemm(*args, **kwargs)

            mp.setattr(impl, "m_grouped_fp8_gemm_nt_contiguous", check_layout)
            invoke()
            assert len(calls) == 2
            if not dense:
                assert calls == [e, e]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                invoke()
        variants.append((graph, output, ws1, ws2))

    for mode in (0, 1, 2, 0):
        route(mode)
        for graph, _, ws1, ws2 in variants:
            ws1.fill_(float("nan"))
            ws2.fill_(float("nan"))
            graph.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(variants[0][1], variants[1][1], rtol=0, atol=0)
        assert torch.isfinite(variants[1][1]).all()


@pytest.mark.parametrize(("n", "k"), [(2048, 512), (512, 1024)])
@pytest.mark.skipif(not is_deep_gemm_supported(), reason="Requires deep_gemm kernels")
def test_deepgemm_prefix_sum_leaves_unused_capacity_untouched(n, k):
    """Both projection shapes skip unused tiles as counts change on replay."""
    from vllm.platforms import current_platform
    from vllm.utils.deep_gemm import (
        m_grouped_fp8_gemm_nt_contiguous,
        mk_alignment_scope,
    )

    if not (
        current_platform.is_device_capability_family(90)
        or current_platform.is_device_capability_family(100)
    ):
        pytest.skip("Requires SM90 or SM10.x")

    capacity, experts, alignment = 512, 4, 128
    x = torch.randn(capacity, k, device="cuda", dtype=torch.bfloat16) / 10
    aq, scales = per_token_group_quant_fp8(x, 128, use_ue8m0=True)
    w, _, ws, _ = make_block_quant_fp8_weights(experts, n // 2, k, BLOCK_SIZE)
    ends = torch.tensor([0, 1, 128, 129], device="cuda", dtype=torch.int32)
    output = torch.empty(capacity, n, device="cuda", dtype=torch.bfloat16)

    def invoke():
        with mk_alignment_scope(alignment):
            m_grouped_fp8_gemm_nt_contiguous(
                (aq, scales), (w, ws), output, ends, use_psum_layout=True
            )

    invoke()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        invoke()
    for bounds, allocated_end in (([0, 1, 128, 129], 256), ([0] * 4, 0)):
        ends.copy_(torch.tensor(bounds, device="cuda", dtype=torch.int32))
        output.fill_(91)
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.all(output[allocated_end:] == 91)
        if allocated_end:
            assert torch.all(output[[0, 128]] != 91)


def run_single_case(m, n, k, topk, num_experts, block_size):
    """Run one (M,N,K) configuration on a single GPU and assert DeepGEMM ==
    Triton baseline within tolerance.
    """
    tokens_bf16 = (
        torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        .clamp_min_(-1)
        .clamp_max_(1)
    )
    _, a1_scale = per_token_group_quant_fp8(tokens_bf16, block_size[1])

    # expert weight tensors
    w1, w2, w1_s, w2_s = make_block_quant_fp8_weights(num_experts, n, k, block_size)

    router_logits = torch.randn(m, num_experts, device="cuda", dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(router_logits, k=topk, dim=-1)
    topk_weights = torch.nn.functional.softmax(topk_weights, dim=-1)

    quant_config = fp8_w8a8_moe_quant_config(
        w1_scale=w1_s,
        w2_scale=w2_s,
        a1_scale=a1_scale,
        block_shape=block_size,
    )
    moe_config = make_dummy_moe_config()

    deep_gemm_experts = mk.FusedMoEKernel(
        prepare_finalize=maybe_make_prepare_finalize(
            moe=moe_config,
            quant_config=quant_config,
            allow_new_interface=True,
            use_monolithic=False,
        ),
        fused_experts=TritonOrDeepGemmExperts(
            moe_config=moe_config,
            quant_config=quant_config,
        ),
    )

    # triton reference
    out_triton = fused_experts(
        hidden_states=tokens_bf16,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        quant_config=quant_config,
    )

    # DeepGemm
    out_deepgemm = deep_gemm_experts.apply(
        hidden_states=tokens_bf16,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        global_num_experts=num_experts,
        activation=MoEActivation.SILU,
        apply_router_weight_on_input=False,
        expert_map=None,
    )
    diff = calc_diff(out_deepgemm, out_triton)
    assert diff < 0.001, f"Diff exceeded 1%: {diff}"


# Note: N <= 512 will disable the deepgemm path due to performance issues.
MNKs = [
    (1024, 768, 128),
    (2048, 768, 512),
    (512, 1024, 1024),
    (4096, 4096, 1024),
]

TOPKS = [2, 6]
NUM_EXPERTS = [32]


@pytest.mark.parametrize(("m", "n", "k"), MNKs)
@pytest.mark.parametrize("topk", TOPKS)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.skipif(not is_deep_gemm_supported(), reason="Requires deep_gemm kernels")
def test_deepgemm_vs_triton(m, n, k, topk, num_experts, monkeypatch, workspace_init):
    with monkeypatch.context() as mp:
        mp.setenv("VLLM_USE_DEEP_GEMM", "1")

        _DeepGemmExperts = importlib.import_module(
            "vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe"
        ).DeepGemmExperts

        call_counter = {"cnt": 0}

        orig_fn = _DeepGemmExperts.apply

        def _spy_apply(*args, **kwargs):
            call_counter["cnt"] += 1
            return orig_fn(*args, **kwargs)

        monkeypatch.setattr(_DeepGemmExperts, "apply", _spy_apply)
        if topk > num_experts:
            pytest.skip(f"topk={topk} > num_experts={num_experts}")

        run_single_case(
            m=m,
            n=n,
            k=k,
            topk=topk,
            num_experts=num_experts,
            block_size=BLOCK_SIZE,
        )

        # ensure that the DeepGEMM path was indeed taken.
        assert call_counter["cnt"] == 1, (
            f"DeepGEMM path was not executed during the test. "
            f"Call counter: {call_counter['cnt']}"
        )


# ---------------------------------------------------------------------------
# FP4 weight tests (DeepGEMM m_grouped_fp8_fp4_gemm_nt_contiguous)
# ---------------------------------------------------------------------------


def make_mxfp4_weights(
    e: int,
    n: int,
    k: int,
):
    """Generate (w1, w2) expert weights in MXFP4 packed format with float32 scales,
    plus BF16 reference weights for validation.

      w1 shape: (E, 2N, K//2) uint8    — packed FP4
      w2 shape: (E, K, N//2)  uint8    — packed FP4
      w1_s shape: (E, 2N, K//32) float32  — per-row block-32 scales
      w2_s shape: (E, K, N//32)  float32  — per-row block-32 scales
      w1_bf16: (E, 2N, K)   — original BF16 for reference
      w2_bf16: (E, K, N)    — original BF16 for reference
    """
    from deep_gemm.utils.math import per_token_cast_to_fp4

    dtype = torch.bfloat16
    gran_k = 32  # MXFP4 block size

    # bf16 reference weights — scale by 1/sqrt(dim) for numerical stability
    w1_bf16 = torch.randn(e, 2 * n, k, device="cuda", dtype=dtype) * (k**-0.5)
    w2_bf16 = torch.randn(e, k, n, device="cuda", dtype=dtype) * (n**-0.5)

    # Quantize per-expert to FP4
    w1 = torch.empty(e, 2 * n, k // 2, device="cuda", dtype=torch.uint8)
    w2 = torch.empty(e, k, n // 2, device="cuda", dtype=torch.uint8)
    w1_s = torch.empty(
        e, 2 * n, math.ceil(k / gran_k), device="cuda", dtype=torch.float32
    )
    w2_s = torch.empty(e, k, math.ceil(n / gran_k), device="cuda", dtype=torch.float32)

    for i in range(e):
        w1[i], w1_s[i] = per_token_cast_to_fp4(
            w1_bf16[i].float(), use_ue8m0=True, gran_k=gran_k
        )
        w2[i], w2_s[i] = per_token_cast_to_fp4(
            w2_bf16[i].float(), use_ue8m0=True, gran_k=gran_k
        )

    return w1, w2, w1_s, w2_s, w1_bf16, w2_bf16


def _fp4_supported() -> bool:
    from vllm.platforms import current_platform

    return is_deep_gemm_supported() and (
        current_platform.is_device_capability_family(100)
        or current_platform.is_device_capability_family(120)
    )


def _bf16_moe_reference(x, w1, w2, topk_weights, topk_ids):
    """BF16 token-loop MoE reference for correctness testing."""
    import torch.nn.functional as F

    num_tokens, hidden_size = x.shape
    intermediate = w1.shape[1] // 2
    top_k = topk_ids.shape[1]

    output = torch.zeros(num_tokens, hidden_size, dtype=torch.float32, device=x.device)
    for t in range(num_tokens):
        for kk in range(top_k):
            e = topk_ids[t, kk].item()
            w = topk_weights[t, kk].item()
            fc1 = x[t : t + 1].float() @ w1[e].float().T
            linear = fc1[:, :intermediate]
            gate = fc1[:, intermediate:]
            act = F.silu(gate) * linear
            fc2 = act @ w2[e].float().T
            output[t] += w * fc2[0]
    return output.to(torch.bfloat16)


def run_single_fp4_case(m, n, k, topk, num_experts):
    """Run one (M,N,K) configuration with FP4 weights on DeepGEMM and assert
    DeepGEMM FP4 == BF16 reference within tolerance.
    """
    tokens_bf16 = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * (k**-0.5)

    # FP4 expert weight tensors + BF16 originals for reference
    w1, w2, w1_s, w2_s, w1_bf16, w2_bf16 = make_mxfp4_weights(num_experts, n, k)

    router_logits = torch.randn(m, num_experts, device="cuda", dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(router_logits, k=topk, dim=-1)
    topk_weights = torch.nn.functional.softmax(topk_weights, dim=-1)

    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        GroupShape,
    )
    from vllm.platforms import current_platform

    _fp8_dtype = current_platform.fp8_dtype()
    _block_shape = GroupShape(128, 128)
    quant_config = FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(_fp8_dtype, _block_shape, None, None, None, None),
        _a2=FusedMoEQuantDesc(_fp8_dtype, _block_shape, None, None, None, None),
        _w1=FusedMoEQuantDesc("mxfp4", None, w1_s, None, None, None),
        _w2=FusedMoEQuantDesc("mxfp4", None, w2_s, None, None, None),
    )
    moe_config = make_dummy_moe_config()

    from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
        DeepGemmFP4Experts,
    )

    deep_gemm_fp4_experts = mk.FusedMoEKernel(
        prepare_finalize=maybe_make_prepare_finalize(
            moe=moe_config,
            quant_config=quant_config,
            allow_new_interface=True,
            use_monolithic=False,
        ),
        fused_experts=DeepGemmFP4Experts(
            moe_config=moe_config,
            quant_config=quant_config,
        ),
    )

    # DeepGEMM FP4 path
    out_deepgemm_fp4 = deep_gemm_fp4_experts.apply(
        hidden_states=tokens_bf16,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        global_num_experts=num_experts,
        activation=MoEActivation.SILU,
        apply_router_weight_on_input=False,
        expert_map=None,
    )

    # BF16 reference using the same original weights
    out_ref = _bf16_moe_reference(tokens_bf16, w1_bf16, w2_bf16, topk_weights, topk_ids)

    # FP4 vs BF16 reference: quantization error from FP4 weights + FP8 activations
    diff = calc_diff(out_deepgemm_fp4, out_ref)
    assert diff < 0.05, f"FP4 diff exceeded 5%: {diff}"


# DeepSeek V4 dims: H=4096, I=2048, so N=2*I=4096, K=H=4096.
# FP4 quantization with block_k=32 needs large K for good accuracy.
FP4_MNKs = [
    (128, 4096, 4096),  # DeepSeek V4 shape
    (256, 2048, 2048),  # Half-size variant
    (128, 384, 3584),  # Kimi-K3 TP8 latent-MoE shape
]

FP4_TOPKS = [2]
FP4_NUM_EXPERTS = [8]


@pytest.mark.parametrize(("m", "n", "k"), FP4_MNKs)
@pytest.mark.parametrize("topk", FP4_TOPKS)
@pytest.mark.parametrize("num_experts", FP4_NUM_EXPERTS)
@pytest.mark.skipif(not is_deep_gemm_supported(), reason="Requires deep_gemm kernels")
def test_deepgemm_fp4_vs_triton(
    m, n, k, topk, num_experts, monkeypatch, workspace_init
):
    pytest.importorskip("deep_gemm.utils.math")
    with monkeypatch.context() as mp:
        mp.setenv("VLLM_USE_DEEP_GEMM", "1")

        _DeepGemmFP4Experts = importlib.import_module(
            "vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe"
        ).DeepGemmFP4Experts

        call_counter = {"cnt": 0}

        orig_fn = _DeepGemmFP4Experts.apply

        def _spy_apply(*args, **kwargs):
            call_counter["cnt"] += 1
            return orig_fn(*args, **kwargs)

        monkeypatch.setattr(_DeepGemmFP4Experts, "apply", _spy_apply)
        if topk > num_experts:
            pytest.skip(f"topk={topk} > num_experts={num_experts}")

        run_single_fp4_case(
            m=m,
            n=n,
            k=k,
            topk=topk,
            num_experts=num_experts,
        )

        # ensure that the DeepGEMM FP4 path was indeed taken.
        assert call_counter["cnt"] == 1, (
            f"DeepGEMM FP4 path was not executed during the test. "
            f"Call counter: {call_counter['cnt']}"
        )


@pytest.mark.skipif(not _fp4_supported(), reason="Requires DeepGEMM FP4 kernels")
def test_compressed_tensors_mxfp4_uses_deepgemm_weight_format():
    """Compressed-tensors MXFP4 weights reach DeepGEMM without Marlin repacking."""
    from types import SimpleNamespace

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        ExpertMapManager,
    )
    from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
        DeepGemmFP4Experts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_weight_to_mxfp4_moe_kernel_format,
    )
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsConfig,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_mxfp4 import (  # noqa: E501
        CompressedTensorsW4A4Mxfp4MoEMethod,
    )

    weights = {
        "num_bits": 4,
        "type": "float",
        "strategy": "group",
        "group_size": 32,
        "symmetric": True,
        "dynamic": False,
    }
    activations = {
        "num_bits": 4,
        "type": "float",
        "strategy": "group",
        "group_size": 32,
        "symmetric": True,
        "dynamic": True,
    }
    quant_config = CompressedTensorsConfig.from_config(
        {
            "format": "mxfp4-pack-quantized",
            "config_groups": {
                "group_0": {
                    "targets": [r"re:.*experts\.\d+\.w\d+$"],
                    "weights": weights,
                    "input_activations": activations,
                }
            },
        }
    )
    moe_config = make_dummy_moe_config(
        num_experts=2,
        hidden_dim=128,
        intermediate_size=128,
    )
    moe_config.moe_backend = "deep_gemm"
    expert_map_manager = ExpertMapManager(
        max_num_batched_tokens=moe_config.max_num_tokens,
        top_k=moe_config.experts_per_token,
        global_num_experts=moe_config.num_experts,
        num_redundant_experts=0,
        num_expert_group=None,
        moe_parallel_config=moe_config.moe_parallel_config,
        placement_strategy="linear",
        enable_eplb=False,
    )

    vllm_config = VllmConfig()
    vllm_config.model_config = SimpleNamespace(quantization_config=None)
    with torch.device("cuda"), set_current_vllm_config(vllm_config):
        layer = RoutedExperts(
            "model.layers.0.ffn.experts",
            torch.bfloat16,
            moe_config,
            quant_config,
            expert_map_manager,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
        )
        method = layer.quant_method
        assert isinstance(method, CompressedTensorsW4A4Mxfp4MoEMethod)
        assert method.mxfp4_backend is Mxfp4MoeBackend.DEEPGEMM_MXFP4

        with torch.no_grad():
            layer.w13_weight_packed.zero_()
            layer.w2_weight_packed.zero_()
            layer.w13_weight_scale.fill_(127)
            layer.w2_weight_scale.fill_(127)

        expected = convert_weight_to_mxfp4_moe_kernel_format(
            mxfp4_backend=Mxfp4MoeBackend.DEEPGEMM_MXFP4,
            layer=layer,
            w13_weight=layer.w13_weight_packed,
            w2_weight=layer.w2_weight_packed,
            w13_weight_scale=layer.w13_weight_scale,
            w2_weight_scale=layer.w2_weight_scale,
        )

        method.process_weights_after_loading(layer)

    assert method.moe_kernel is not None and isinstance(
        method.moe_kernel.fused_experts, DeepGemmFP4Experts
    )
    torch.testing.assert_close(layer.w13_weight_scale, expected[2], rtol=0, atol=0)
    torch.testing.assert_close(layer.w2_weight_scale, expected[3], rtol=0, atol=0)


# ---------------------------------------------------------------------------
# FP4 padded-decode tests (DeepEP v2 decode/cudagraph path)
# ---------------------------------------------------------------------------
#
# In its cudagraph/decode dispatch DeepEP v2 hands DeepGemmFP4Experts a
# worst-case-sized recv buffer with no exact per-expert counts, so the permuted
# activation buffer is padded far beyond the real tokens and the grouped GEMM
# has to rely on the `-1` m_indices convention to keep that padding out of the
# result. The standalone (non-EP) harness never produces that metadata, so
# these tests drive the kernel with a crafted decode-style carrier.


def _fp4_decode_supported() -> bool:
    from vllm.platforms import current_platform

    # SM100 is the only SM the nvfp4 grouped GEMM runs on in practice.
    return _fp4_supported() and current_platform.is_device_capability_family(100)


def _make_decode_meta(m: int, device: torch.device) -> mk.ExpertTokensMetadata:
    """A DeepEP v2 cudagraph/decode carrier.

    Exact per-expert counts are not synced in that mode, so both
    expert_num_tokens fields are None and M_sum falls back to the worst-case
    bound — which is what makes the padding this suite poisons appear.
    psum_recv_per_rank is unread by the DeepGEMM path but is populated here to
    match what the real dispatch emits.
    """
    return mk.ExpertTokensMetadata(
        expert_num_tokens=None,
        expert_num_tokens_cpu=None,
        psum_recv_per_rank=torch.tensor([m], dtype=torch.int32, device=device),
    )


def _build_fp4_kernel(m, n, k, topk, num_experts):
    """Build a DeepGemmFP4Experts kernel plus quantized-ready inputs."""
    from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
        DeepGemmFP4Experts,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
    from vllm.platforms import current_platform

    tokens_bf16 = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * (k**-0.5)
    w1, w2, w1_s, w2_s, w1_bf16, w2_bf16 = make_mxfp4_weights(num_experts, n, k)

    router_logits = torch.randn(m, num_experts, device="cuda", dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(router_logits, k=topk, dim=-1)
    topk_weights = torch.nn.functional.softmax(topk_weights, dim=-1)

    _fp8_dtype = current_platform.fp8_dtype()
    _block_shape = GroupShape(128, 128)
    quant_config = FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(_fp8_dtype, _block_shape, None, None, None, None),
        _a2=FusedMoEQuantDesc(_fp8_dtype, _block_shape, None, None, None, None),
        _w1=FusedMoEQuantDesc("mxfp4", None, w1_s, None, None, None),
        _w2=FusedMoEQuantDesc("mxfp4", None, w2_s, None, None, None),
    )
    moe_config = make_dummy_moe_config()
    kernel = mk.FusedMoEKernel(
        prepare_finalize=maybe_make_prepare_finalize(
            moe=moe_config,
            quant_config=quant_config,
            allow_new_interface=True,
            use_monolithic=False,
        ),
        fused_experts=DeepGemmFP4Experts(
            moe_config=moe_config,
            quant_config=quant_config,
        ),
    )
    return kernel, tokens_bf16, topk_weights, topk_ids, (w1, w2), (w1_bf16, w2_bf16)


def _force_decode_meta(mp, kernel, m):
    """Make prepare() hand back a DeepEP v2 decode-style carrier.

    The standalone (non-EP) prepare/finalize always syncs exact per-expert
    counts, so the worst-case padded sizing never appears and has to be
    injected. Patching the prepare result is the smallest seam that produces it
    while leaving the production apply path -- shape derivation, buffer
    allocation, finalize -- running exactly as it does in deployment.
    """
    pf = kernel.prepare_finalize
    assert not pf.supports_async(), "async prepare would bypass this patch"
    orig_prepare = pf.prepare

    def prepare_with_decode_meta(*args, **kwargs):
        a1q, a1q_scale, _real_meta, tk_ids, tk_w = orig_prepare(*args, **kwargs)
        return a1q, a1q_scale, _make_decode_meta(m, a1q.device), tk_ids, tk_w

    mp.setattr(pf, "prepare", prepare_with_decode_meta)


def _fill_workspace_arena(byte: int) -> None:
    """Byte-fill every allocated workspace buffer.

    The modular kernel carves its workspaces out of this arena and does not
    zero them, so whatever is left here is exactly what a padding row the
    scatter never writes will contain at kernel time. 0xFF is a NaN bit pattern
    in every float dtype the workspaces can take (bf16/fp16/fp32/fp8-e4m3), so
    it poisons without the test having to know the workspace dtype.

    Reaches into the manager's buffer list because poisoning uninitialized
    memory is inherently white-box; there is no public accessor.
    """
    for ws in current_workspace_manager()._current_workspaces:
        if ws is not None:
            ws.fill_(byte)


@pytest.mark.parametrize(("m", "n", "k"), [(128, 4096, 4096)])
@pytest.mark.parametrize("topk", FP4_TOPKS)
@pytest.mark.parametrize("num_experts", FP4_NUM_EXPERTS)
@pytest.mark.skipif(
    not _fp4_decode_supported(), reason="Requires SM100 deep_gemm kernels"
)
def test_deepgemm_fp4_padded_decode_padding_robust(
    m, n, k, topk, num_experts, monkeypatch, workspace_init
):
    """Output must be unaffected by garbage in the padding rows.

    In decode mode the permuted activation buffer is sized to the worst-case
    M_sum and only the real-token prefix of each expert slot is written by the
    scatter; the alignment gaps and worst-case tail are left uninitialized.
    Keeping them out of the result rests entirely on the `-1` m_indices
    convention (pre-filled by deepgemm_moe_permute, left untouched by
    ep_scatter) plus the unpermute reading only real rows back. Poisoning the
    workspace arena with NaN reproduces that condition deterministically, and
    the reduced output must stay finite and match the zero-padding run
    bit-for-bit.
    """
    pytest.importorskip("deep_gemm.utils.math")
    with monkeypatch.context() as mp:
        mp.setenv("VLLM_USE_DEEP_GEMM", "1")

        kernel, tokens, tw, ti, (w1, w2), _ = _build_fp4_kernel(
            m, n, k, topk, num_experts
        )
        _force_decode_meta(mp, kernel, m)

        def run():
            return kernel.apply(
                hidden_states=tokens,
                w1=w1,
                w2=w2,
                topk_weights=tw,
                topk_ids=ti,
                activation=MoEActivation.SILU,
                global_num_experts=num_experts,
                expert_map=None,
                apply_router_weight_on_input=False,
            ).clone()

        run()  # size the arena so the fills below are not dropped by a resize
        lock_workspace()  # a resize now raises rather than silently un-poisoning
        try:
            _fill_workspace_arena(0x00)
            out_clean = run()
            _fill_workspace_arena(0xFF)
            out_poison = run()
        finally:
            unlock_workspace()

        assert torch.isfinite(out_poison).all(), "padding garbage leaked into output"
        torch.testing.assert_close(out_poison, out_clean, rtol=0, atol=0)


def _mx_quant_dequant(x: torch.Tensor) -> torch.Tensor:
    """MXFP8 round trip along the last dim: 1x32 blocks, UE8M0 scale =
    amax / 448 rounded up to a power of two."""
    blocks = x.float().reshape(*x.shape[:-1], -1, 32)
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-10)
    bits = (amax * (1.0 / 448.0)).view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()
    scale = (exponent << 23).view(torch.float32)
    q = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
    return q.reshape(x.shape)


def _relu2_mxfp8_hooked_reference(
    x, w13, w2, topk_weights, topk_ids, expert_map, norm_scales, eps
):
    """Token loop over the dequantized MXFP8 experts with emulated MXFP8
    activations: per route `bf16(rms_norm(bf16(gemm2), scale[e]))`, then the
    weighted fp32 sum over the local routes."""
    x_q = _mx_quant_dequant(x)
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for t in range(x.shape[0]):
        for k in range(topk_ids.shape[1]):
            e = int(topk_ids[t, k])
            local = e if expert_map is None else int(expert_map[e])
            if local < 0:
                continue
            h = (x_q[t : t + 1] @ w13[local].float().t()).to(torch.bfloat16)
            h = torch.relu(h.float()).square().to(torch.bfloat16)
            y = (_mx_quant_dequant(h) @ w2[local].float().t()).to(torch.bfloat16)
            y = torch.nn.functional.rms_norm(
                y.float(), (y.shape[-1],), norm_scales[e], eps
            ).to(torch.bfloat16)
            out[t] += topk_weights[t, k].float() * y[0].float()
    return out.to(torch.bfloat16)


def _relu2_case(m, hidden, inter, ep, keep_local=False) -> SimpleNamespace:
    """One Ergo ReLU² MXFP8 MoE call: per-expert quantized `weights`
    `(w13_q, w13_s, w2_q, w2_s)`, the hook's per-local-slot norm scales, the
    `kernel.apply` `inputs` and the token-loop reference `ref`. With `ep` this
    rank owns experts 16..31 of 64; `keep_local` routes every token to 16."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
        mxfp8_e4m3_quantize,
    )

    def quantize(w):
        qs = [
            mxfp8_e4m3_quantize(w[e], is_sf_swizzled_layout=False)
            for e in range(w.shape[0])
        ]
        return torch.stack([q for q, _ in qs]), torch.stack([s for _, s in qs])

    torch.manual_seed(0)
    top_k, num_local, eps = 8, 16, 1e-12
    num_experts = 64 if ep else num_local
    w13 = torch.randn(num_local, inter, hidden, device="cuda", dtype=torch.bfloat16)
    w2 = torch.randn(num_local, hidden, inter, device="cuda", dtype=torch.bfloat16)
    weights = (*quantize(w13 * hidden**-0.5), *quantize(w2 * inter**-0.5))
    norm_scales = torch.rand(num_experts, hidden, device="cuda") + 0.5
    expert_map = None
    if ep:
        expert_map = torch.full((num_experts,), -1, device="cuda", dtype=torch.int32)
        expert_map[16:32] = torch.arange(num_local, device="cuda", dtype=torch.int32)
    x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16)
    scores = torch.rand(m, num_experts, device="cuda")
    if keep_local and ep:
        scores[:, 16] += 1
    topk_weights, topk_ids = torch.topk(scores, top_k, dim=-1)
    topk_ids = topk_ids.to(torch.int32)

    w13_q, w13_s, w2_q, w2_s = weights
    ref = _relu2_mxfp8_hooked_reference(
        x,
        dequant_mxfp8_to_bf16(w13_q, w13_s.view(torch.uint8)),
        dequant_mxfp8_to_bf16(w2_q, w2_s.view(torch.uint8)),
        topk_weights,
        topk_ids,
        expert_map,
        norm_scales,
        eps,
    )
    moe_config = make_dummy_moe_config(
        num_experts=num_experts,
        num_local_experts=num_local,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=inter,
        activation=MoEActivation.RELU2_NO_MUL,
    )
    return SimpleNamespace(
        moe_config=moe_config,
        weights=weights,
        local_norm_scales=norm_scales[16:32] if ep else norm_scales,
        expert_map=expert_map,
        inputs=(x, topk_weights, topk_ids, num_experts, expert_map),
        ref=ref,
    )


def _hooked_relu2_kernel(experts, case, quant_config):
    """Ergo's finalize as the hook."""
    from tests.models.ergo.test_ops import expert_rmsnorm_weighted_sum_reference

    experts.post_gemm2_hook = lambda unfinalized, output: (
        expert_rmsnorm_weighted_sum_reference(
            unfinalized, case.local_norm_scales, case.expert_map, 1e-12, output
        )
    )
    return mk.FusedMoEKernel(
        prepare_finalize=maybe_make_prepare_finalize(
            moe=case.moe_config,
            quant_config=quant_config,
            allow_new_interface=True,
            use_monolithic=False,
        ),
        fused_experts=experts,
    )


def _deepgemm_mxfp8_relu2_kernel(case):
    from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
        DeepGemmExperts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
        Fp8MoeBackend,
        make_fp8_moe_quant_config,
    )
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        prepare_fp8_moe_layer_for_deepgemm,
    )

    w13_q, w13_s, w2_q, w2_s = (w.clone() for w in case.weights)
    w13, w2, w13_s, w2_s = prepare_fp8_moe_layer_for_deepgemm(
        w13_q, w2_q, w13_s, w2_s, (1, 32)
    )
    quant_config = make_fp8_moe_quant_config(
        fp8_backend=Fp8MoeBackend.DEEPGEMM,
        w1_scale=w13_s,
        w2_scale=w2_s,
        a1_scale=None,
        a2_scale=None,
        block_shape=[1, 32],
    )
    experts = DeepGemmExperts(moe_config=case.moe_config, quant_config=quant_config)
    return _hooked_relu2_kernel(experts, case, quant_config), w13, w2


def _apply_relu2(kernel, w13, w2, x, topk_weights, topk_ids, num_experts, expert_map):
    out = kernel.apply(
        hidden_states=x,
        w1=w13,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        global_num_experts=num_experts,
        activation=MoEActivation.RELU2_NO_MUL,
        apply_router_weight_on_input=False,
        expert_map=expert_map,
    )
    assert isinstance(out, torch.Tensor)
    return out


@pytest.mark.parametrize(
    ("m", "hidden", "inter"), [(1, 2048, 1024), (64, 2048, 1024), (8, 8192, 4096)]
)
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.skipif(
    not (is_deep_gemm_supported() and _fp4_supported()),
    reason="Requires DeepGEMM MXFP8 kernels (SM100)",
)
def test_deepgemm_mxfp8_relu2_post_gemm2_hook(m, hidden, inter, ep, workspace_init):
    """Non-gated ReLU² MXFP8 experts hand unweighted GEMM2 rows, routing
    weights and global expert ids to `post_gemm2_hook`; with a per-expert
    RMSNorm hook they match the MXFP8 reference, remote routes adding nothing."""
    case = _relu2_case(m, hidden, inter, ep)
    kernel, w13, w2 = _deepgemm_mxfp8_relu2_kernel(case)

    out = _apply_relu2(kernel, w13, w2, *case.inputs)

    if case.expert_map is not None:
        topk_ids = case.inputs[2]
        no_local = (case.expert_map[topk_ids.long()] < 0).all(-1)
        assert (out[no_local] == 0).all()
    # Only accumulation order differs, flipping an occasional FP8 rounding.
    diff = calc_diff(out, case.ref)
    assert diff < 1e-4, f"MXFP8 ReLU² hooked experts diverged: {diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_mxfp8_activation_emulation_matches_reference_round_trip():
    """`moe_kernel_quantize_input` MXFP8 emulation returns exactly the BF16
    values of the UE8M0 round trip."""
    from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input

    torch.manual_seed(0)
    magnitudes = torch.logspace(-6, 6, 256, device="cuda")
    x = (torch.randn(37, 256, device="cuda") * magnitudes).to(torch.bfloat16)
    x[3, :32] = 0
    ref = _mx_quant_dequant(x)

    out, scale = moe_kernel_quantize_input(
        x, None, "mxfp8", per_act_token_quant=False, quantization_emulation=True
    )
    assert scale is None and out.dtype == torch.bfloat16
    assert torch.equal(out.float(), ref)


@pytest.mark.parametrize("order", ["amax", "shuffled"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_mxfp8_quant_dequant_bit_identical_to_torch_quantize(order):
    """The fused QDQ (also in place) equals the torch MXFP8 quantize and
    dequantize bit for bit, over every finite BF16 value as a block amax
    ("amax") or as an element under a large amax ("shuffled").

    Scale byte 0 blocks are checked against exact power-of-two scales instead:
    CUDA `torch.exp2(-127.0)` is not exactly 2**-127."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        MXFP8_BLOCK_SIZE,
        _mxfp8_e4m3_quantize_torch,
        _mxfp8_e4m3_quantize_triton,
        mxfp8_e4m3_quant_dequant,
    )

    gen = torch.Generator().manual_seed(0)
    bits = torch.arange(-(2**15), 2**15, dtype=torch.int32).to(torch.int16)
    values = bits.view(torch.bfloat16)
    values = values[torch.isfinite(values)]
    if order == "amax":
        amax = values[values > 0].float()
        frac = torch.rand(amax.numel(), MXFP8_BLOCK_SIZE, generator=gen) * 2 - 1
        x = (amax[:, None] * frac).to(torch.bfloat16)
        x[:, 0] = amax.to(torch.bfloat16)
        x = x[torch.randperm(x.shape[0], generator=gen)]
    else:
        x = values[torch.randperm(values.numel(), generator=gen)]
    x = x.flatten()
    # Pad to whole kernel rows by repeating leading blocks.
    x = torch.cat([x, x[: -x.numel() % 512]]).view(-1, 512).cuda()
    blocks_shape = (x.shape[0], -1, MXFP8_BLOCK_SIZE)

    q, scales = _mxfp8_e4m3_quantize_torch(x)
    assert torch.equal(_mxfp8_e4m3_quantize_triton(x)[1], scales)
    torch_ref = q.float().view(blocks_shape)
    torch_ref = torch_ref * torch.exp2(scales.float() - 127.0).unsqueeze(-1)
    torch_ref = torch_ref.view(x.shape).to(torch.bfloat16)

    sb = scales.int().unsqueeze(-1)
    rescale = ((254 - sb) << 23).view(torch.float32)
    descale = torch.where(sb > 0, sb << 23, 1 << 22).view(torch.float32)
    exact = x.float().view(blocks_shape) * rescale
    exact = exact.to(torch.float8_e4m3fn).float() * descale
    exact = exact.view(x.shape).to(torch.bfloat16)
    normal = (scales > 0).repeat_interleave(MXFP8_BLOCK_SIZE, dim=1)

    for out in (mxfp8_e4m3_quant_dequant(x), mxfp8_e4m3_quant_dequant(x, out=x)):
        assert torch.equal(out.view(torch.int16), exact.view(torch.int16))
        assert torch.equal(
            out[normal].view(torch.int16), torch_ref[normal].view(torch.int16)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_mxfp8_quant_dequant_compiles_once_for_all_row_counts(monkeypatch):
    """The QDQ runs on every MoE call; a new row count must not recompile."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quant_dequant,
    )
    from vllm.triton_utils import triton

    for k in (4096, 8192):
        mxfp8_e4m3_quant_dequant(
            torch.randn(16, k, dtype=torch.bfloat16, device="cuda")
        )

    def fail_compile(**kwargs):
        pytest.fail(f"QDQ recompiled for a new row count: {kwargs.get('fn')}")

    monkeypatch.setattr(triton.knobs.runtime, "jit_post_compile_hook", fail_compile)
    for k in (4096, 8192):
        for m in (1, 2, 7, 17, 33, 255, 4097):
            x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            mxfp8_e4m3_quant_dequant(x, out=x)
    torch.accelerator.synchronize()


@pytest.mark.parametrize("m", [1, 64])
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA for Marlin")
def test_marlin_mxfp8_activation_emulation(m, ep, workspace_init):
    """Ergo's H200 path: Marlin MXFP8 weights with MXFP8 QAT activations
    follow the MXFP8 reference.

    Emulation leaves only summation-order flips (`< 2e-5`); BF16 activations
    land near 4e-4, at least 5x off. On SM100 Marlin also matches DeepGEMM."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
        MarlinExperts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
        Fp8MoeBackend,
        make_fp8_moe_quant_config,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
        is_fp8_marlin_supported,
        prepare_mxfp8_moe_layer_for_marlin,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    if not is_fp8_marlin_supported():
        pytest.skip("FP8 Marlin is not supported on this GPU.")
    case = _relu2_case(m, 2048, 1024, ep, keep_local=True)
    with set_current_vllm_config(VllmConfig()):
        w13_q, w13_s, w2_q, w2_s = (w.clone() for w in case.weights)
        w13, w2, w13_ms, w2_ms = prepare_mxfp8_moe_layer_for_marlin(
            torch.nn.Module(), w13_q, w2_q, w13_s, w2_s
        )
    quant_config = make_fp8_moe_quant_config(
        fp8_backend=Fp8MoeBackend.MARLIN,
        w1_scale=w13_ms,
        w2_scale=w2_ms,
        a1_scale=None,
        a2_scale=None,
        block_shape=[1, 32],
    )

    def run(qat_activation_key):
        moe_config = dataclasses.replace(
            case.moe_config, qat_activation_key=qat_activation_key
        )
        experts = MarlinExperts(moe_config=moe_config, quant_config=quant_config)
        kernel = _hooked_relu2_kernel(experts, case, quant_config)
        return _apply_relu2(kernel, w13, w2, *case.inputs)

    out = run(kMxfp8Dynamic)
    diff = calc_diff(out, case.ref)
    diff_bf16_act = calc_diff(run(None), case.ref)
    assert diff < 2e-5, f"Marlin MXFP8 emulation diverged: {diff}"
    assert diff_bf16_act > 5 * 2e-5, f"BF16 activations too close: {diff_bf16_act}"

    if is_deep_gemm_supported() and _fp4_supported():
        kernel, w13, w2 = _deepgemm_mxfp8_relu2_kernel(case)
        diff_deepgemm = calc_diff(out, _apply_relu2(kernel, w13, w2, *case.inputs))
        assert diff_deepgemm < 1e-4, f"Marlin vs DeepGEMM MXFP8: {diff_deepgemm}"
