# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for fused on-the-fly MXFP4 (W4A16) Triton MoE kernels."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.mxfp4_fused_triton_moe import (
    fused_mxfp4_moe_align,
    invoke_fused_mxfp4_moe_gemm,
    invoke_fused_mxfp4_moe_gemv,
)
from vllm.model_executor.layers.fused_moe.experts.ocp_mx_routed_dequant import (
    dequant_routed_mxfp4,
)
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import set_random_seed

pytestmark = [
    pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available"),
    pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA/ROCm GPU is not available",
    ),
]

GLOBAL_NUM_EXPERTS = 8
LOCAL_NUM_EXPERTS = 4
TOP_K = 2
DEFAULT_N = 256
DEFAULT_K = 256
BLOCK_SIZE_M = 16


def _make_mxfp4_weights(
    num_experts: int,
    n: int,
    k: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create random packed MXFP4 weights [E, N, K//2] and E8M0 scales [E, N, K//32]."""
    assert k % 32 == 0
    b = torch.randint(
        0, 256, (num_experts, n, k // 2), dtype=torch.uint8, device=device
    )
    # E8M0 exponents in [122, 128) -> scales in [2^-5, 2^0], avoiding overflow.
    b_scale = torch.randint(
        122, 128, (num_experts, n, k // 32), dtype=torch.uint8, device=device
    )
    return b, b_scale


def _make_routing(
    num_tokens: int,
    top_k: int,
    num_experts: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create non-uniform top-k routing indices (int32) and weights (float32)."""
    logits = torch.randn((num_tokens, num_experts), dtype=torch.float32, device=device)
    vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(vals, dim=-1).to(torch.float32)
    return topk_ids.to(torch.int32).contiguous(), topk_weights.contiguous()


def _make_expert_map(
    global_num_experts: int,
    local_num_experts: int,
    device: torch.device,
) -> torch.Tensor:
    """Map even global expert IDs to local [0, local_num_experts) and odd to -1."""
    assert global_num_experts == 2 * local_num_experts
    expert_map = torch.full((global_num_experts,), -1, dtype=torch.int32, device=device)
    expert_map[0::2] = torch.arange(local_num_experts, dtype=torch.int32, device=device)
    return expert_map


def _reference_mxfp4_moe(
    a: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    a_is_expanded: bool,
    mul_routed_weight: bool,
    expert_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact FP32 reference MoE output using dequant_routed_mxfp4 weights."""
    num_tokens, top_k = topk_ids.shape
    local_num_experts, n, half_k = b.shape
    k = half_k * 2
    device = a.device

    used = torch.arange(local_num_experts, dtype=torch.int32, device=device)
    b_scale_3d = b_scale.view(local_num_experts, n, k // 32)
    w_dequant = dequant_routed_mxfp4(b, b_scale_3d, used).float()

    a_f32 = a.reshape(-1, k).float()
    flat_ids = topk_ids.reshape(-1).long()
    if expert_map is not None:
        mapped_ids = torch.where(
            flat_ids >= 0,
            expert_map[flat_ids.clamp(min=0)].long(),
            torch.full_like(flat_ids, -1),
        )
    else:
        mapped_ids = flat_ids
    flat_w = topk_weights.reshape(-1).float()

    out = torch.zeros((num_tokens * top_k, n), dtype=torch.float32, device=device)
    for slot in range(num_tokens * top_k):
        eid = int(mapped_ids[slot].item())
        if eid < 0:
            continue
        a_row = slot if a_is_expanded else (slot // top_k)
        y = a_f32[a_row] @ w_dequant[eid].T
        if mul_routed_weight:
            y = y * flat_w[slot]
        out[slot] = y
    return out.view(num_tokens, top_k, n).to(a.dtype)


def _unmapped_slot_mask(
    topk_ids: torch.Tensor, expert_map: torch.Tensor | None
) -> torch.Tensor:
    flat_ids = topk_ids.reshape(-1).long()
    if expert_map is None:
        return flat_ids < 0
    return (flat_ids < 0) | (expert_map[flat_ids.clamp(min=0)] < 0)


@pytest.mark.parametrize("num_tokens", [1, 4, 16])
@pytest.mark.parametrize("a_is_expanded", [False, True])
@pytest.mark.parametrize("mul_routed_weight", [False, True])
@pytest.mark.parametrize("use_expert_map", [False, True])
@torch.inference_mode()
def test_fused_mxfp4_moe_gemv(
    num_tokens: int,
    a_is_expanded: bool,
    mul_routed_weight: bool,
    use_expert_map: bool,
) -> None:
    """Verify fused MXFP4 MoE GEMV matches dequant_routed_mxfp4 + FP32 reference."""
    set_random_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    n, k = DEFAULT_N, DEFAULT_K

    expert_map = (
        _make_expert_map(GLOBAL_NUM_EXPERTS, LOCAL_NUM_EXPERTS, device)
        if use_expert_map
        else None
    )
    num_local_experts = LOCAL_NUM_EXPERTS if use_expert_map else GLOBAL_NUM_EXPERTS

    b, b_scale = _make_mxfp4_weights(num_local_experts, n, k, device)
    topk_ids, topk_weights = _make_routing(
        num_tokens, TOP_K, GLOBAL_NUM_EXPERTS, device
    )
    if use_expert_map:
        # Ensure at least one local and one remote expert even at M=1.
        topk_ids[0, 0] = 0
        topk_ids[0, 1] = 1

    a_rows = num_tokens * TOP_K if a_is_expanded else num_tokens
    a = torch.randn((a_rows, k), dtype=dtype, device=device) / (k**0.5)
    c = torch.full((num_tokens, TOP_K, n), float("nan"), dtype=dtype, device=device)

    invoke_fused_mxfp4_moe_gemv(
        a,
        b,
        b_scale,
        c,
        topk_ids,
        topk_weights,
        a_is_expanded=a_is_expanded,
        mul_routed_weight=mul_routed_weight,
        expert_map=expert_map,
    )

    ref = _reference_mxfp4_moe(
        a,
        b,
        b_scale,
        topk_ids,
        topk_weights,
        a_is_expanded=a_is_expanded,
        mul_routed_weight=mul_routed_weight,
        expert_map=expert_map,
    )

    assert torch.isfinite(c).all()
    assert ref.abs().max() > 0
    torch.testing.assert_close(c, ref, rtol=2e-2, atol=2e-2)

    unmapped = _unmapped_slot_mask(topk_ids, expert_map)
    if unmapped.any():
        assert torch.all(c.view(-1, n)[unmapped] == 0)


@pytest.mark.parametrize(
    "num_tokens,n,k,a_is_expanded,dtype,flat_scale",
    [
        # Decode down-proj fast path (a_is_expanded=True, M=1, K>=1024, N<=1024).
        (1, 512, 1024, True, torch.bfloat16, False),
        # Non-tile-aligned N and K (still K % 32 == 0) + FP16 + 2D scale view.
        (3, 160, 160, False, torch.float16, True),
    ],
)
@torch.inference_mode()
def test_fused_mxfp4_moe_gemv_variants(
    num_tokens: int,
    n: int,
    k: int,
    a_is_expanded: bool,
    dtype: torch.dtype,
    flat_scale: bool,
) -> None:
    """Exercise GEMV tile specialization, tail masks, FP16, and 2D scale views."""
    set_random_seed(1)
    device = torch.device("cuda")

    b, b_scale = _make_mxfp4_weights(GLOBAL_NUM_EXPERTS, n, k, device)
    b_scale_in = (
        b_scale.view(GLOBAL_NUM_EXPERTS * n, k // 32) if flat_scale else b_scale
    )
    topk_ids, topk_weights = _make_routing(
        num_tokens, TOP_K, GLOBAL_NUM_EXPERTS, device
    )
    a_rows = num_tokens * TOP_K if a_is_expanded else num_tokens
    a = torch.randn((a_rows, k), dtype=dtype, device=device) / (k**0.5)
    c = torch.full((num_tokens, TOP_K, n), float("nan"), dtype=dtype, device=device)

    invoke_fused_mxfp4_moe_gemv(
        a,
        b,
        b_scale_in,
        c,
        topk_ids,
        topk_weights,
        a_is_expanded=a_is_expanded,
        mul_routed_weight=True,
    )

    ref = _reference_mxfp4_moe(
        a,
        b,
        b_scale,
        topk_ids,
        topk_weights,
        a_is_expanded=a_is_expanded,
        mul_routed_weight=True,
    )
    tol = 1e-2 if dtype == torch.float16 else 2e-2
    assert torch.isfinite(c).all()
    torch.testing.assert_close(c, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("num_tokens", [17, 32, 64])
@pytest.mark.parametrize("top_k_div", [TOP_K, 1])
@pytest.mark.parametrize("mul_routed_weight", [False, True])
@pytest.mark.parametrize("use_expert_map", [False, True])
@torch.inference_mode()
def test_fused_mxfp4_moe_gemm(
    num_tokens: int,
    top_k_div: int,
    mul_routed_weight: bool,
    use_expert_map: bool,
) -> None:
    """Verify fused MXFP4 MoE GEMM matches dequant_routed_mxfp4 + FP32 reference."""
    set_random_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    n, k = DEFAULT_N, DEFAULT_K
    a_is_expanded = top_k_div == 1

    expert_map = (
        _make_expert_map(GLOBAL_NUM_EXPERTS, LOCAL_NUM_EXPERTS, device)
        if use_expert_map
        else None
    )
    num_local_experts = LOCAL_NUM_EXPERTS if use_expert_map else GLOBAL_NUM_EXPERTS

    b, b_scale = _make_mxfp4_weights(num_local_experts, n, k, device)
    topk_ids, topk_weights = _make_routing(
        num_tokens, TOP_K, GLOBAL_NUM_EXPERTS, device
    )
    a_rows = num_tokens * TOP_K if a_is_expanded else num_tokens
    a = torch.randn((a_rows, k), dtype=dtype, device=device) / (k**0.5)
    c = torch.full((num_tokens, TOP_K, n), float("nan"), dtype=dtype, device=device)

    sorted_token_ids, expert_ids, num_tokens_post_padded = fused_mxfp4_moe_align(
        topk_ids, BLOCK_SIZE_M, GLOBAL_NUM_EXPERTS, expert_map
    )
    invoke_fused_mxfp4_moe_gemm(
        a,
        b,
        b_scale,
        c,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k_div=top_k_div,
        num_valid_tokens=num_tokens * TOP_K,
        mul_routed_weight=mul_routed_weight,
        block_size_m=BLOCK_SIZE_M,
    )

    ref = _reference_mxfp4_moe(
        a,
        b,
        b_scale,
        topk_ids,
        topk_weights,
        a_is_expanded=a_is_expanded,
        mul_routed_weight=mul_routed_weight,
        expert_map=expert_map,
    )

    assert torch.isfinite(c).all()
    assert ref.abs().max() > 0
    torch.testing.assert_close(c, ref, rtol=2e-2, atol=2e-2)

    unmapped = _unmapped_slot_mask(topk_ids, expert_map)
    if unmapped.any():
        assert torch.all(c.view(-1, n)[unmapped] == 0)


@torch.inference_mode()
def test_fused_mxfp4_moe_gemm_fp16_tail_and_2d_scale() -> None:
    """Exercise GEMM N/K tail masking, FP16 inputs, and 2D flattened scales."""
    set_random_seed(2)
    device = torch.device("cuda")
    dtype = torch.float16
    num_tokens, n, k = 20, 160, 160

    b, b_scale = _make_mxfp4_weights(GLOBAL_NUM_EXPERTS, n, k, device)
    b_scale_2d = b_scale.view(GLOBAL_NUM_EXPERTS * n, k // 32)
    topk_ids, topk_weights = _make_routing(
        num_tokens, TOP_K, GLOBAL_NUM_EXPERTS, device
    )
    a = torch.randn((num_tokens, k), dtype=dtype, device=device) / (k**0.5)
    c = torch.full((num_tokens, TOP_K, n), float("nan"), dtype=dtype, device=device)

    sorted_token_ids, expert_ids, num_tokens_post_padded = fused_mxfp4_moe_align(
        topk_ids, BLOCK_SIZE_M, GLOBAL_NUM_EXPERTS
    )
    invoke_fused_mxfp4_moe_gemm(
        a,
        b,
        b_scale_2d,
        c,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k_div=TOP_K,
        num_valid_tokens=num_tokens * TOP_K,
        mul_routed_weight=True,
        block_size_m=BLOCK_SIZE_M,
    )

    ref = _reference_mxfp4_moe(
        a,
        b,
        b_scale,
        topk_ids,
        topk_weights,
        a_is_expanded=False,
        mul_routed_weight=True,
    )
    assert torch.isfinite(c).all()
    torch.testing.assert_close(c, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("a_is_expanded", [False, True])
@torch.inference_mode()
def test_fused_mxfp4_moe_gemv_cuda_graph(a_is_expanded: bool) -> None:
    """Capture and replay fused MXFP4 MoE GEMV (M=1) with zero host sync."""
    set_random_seed(3)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_tokens, n, k = 1, DEFAULT_N, DEFAULT_K

    b, b_scale = _make_mxfp4_weights(GLOBAL_NUM_EXPERTS, n, k, device)
    a_rows = num_tokens * TOP_K if a_is_expanded else num_tokens
    static_a = torch.randn((a_rows, k), dtype=dtype, device=device) / (k**0.5)
    static_topk_ids, static_topk_weights = _make_routing(
        num_tokens, TOP_K, GLOBAL_NUM_EXPERTS, device
    )
    static_c = torch.empty((num_tokens, TOP_K, n), dtype=dtype, device=device)

    def run_gemv() -> None:
        invoke_fused_mxfp4_moe_gemv(
            static_a,
            b,
            b_scale,
            static_c,
            static_topk_ids,
            static_topk_weights,
            a_is_expanded=a_is_expanded,
            mul_routed_weight=True,
        )

    # Warm up Triton JIT compilation before sync check and graph capture.
    run_gemv()
    torch.accelerator.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        run_gemv()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    eager_initial = static_c.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_gemv()

    # Replay on initial inputs.
    static_c.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(static_c, eager_initial, atol=0, rtol=0)

    # Mutate static inputs and routing, replay, and compare with eager.
    new_a = torch.randn_like(static_a) / (k**0.5)
    new_topk_ids = (static_topk_ids + 3) % GLOBAL_NUM_EXPERTS
    new_topk_weights = torch.softmax(torch.randn_like(static_topk_weights), dim=-1).to(
        torch.float32
    )

    static_a.copy_(new_a)
    static_topk_ids.copy_(new_topk_ids)
    static_topk_weights.copy_(new_topk_weights)
    static_c.fill_(float("nan"))
    graph.replay()
    graph_replayed = static_c.clone()

    eager_new = torch.empty_like(static_c)
    invoke_fused_mxfp4_moe_gemv(
        new_a,
        b,
        b_scale,
        eager_new,
        new_topk_ids,
        new_topk_weights,
        a_is_expanded=a_is_expanded,
        mul_routed_weight=True,
    )
    assert not torch.equal(eager_initial, eager_new)
    torch.testing.assert_close(graph_replayed, eager_new, atol=0, rtol=0)


@pytest.mark.parametrize("top_k_div", [TOP_K, 1])
@torch.inference_mode()
def test_fused_mxfp4_moe_gemm_cuda_graph(top_k_div: int) -> None:
    """Capture and replay fused MXFP4 MoE align + GEMM (M=32) with zero host sync."""
    set_random_seed(4)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_tokens, n, k = 32, DEFAULT_N, DEFAULT_K
    a_is_expanded = top_k_div == 1

    b, b_scale = _make_mxfp4_weights(GLOBAL_NUM_EXPERTS, n, k, device)
    a_rows = num_tokens * TOP_K if a_is_expanded else num_tokens
    static_a = torch.randn((a_rows, k), dtype=dtype, device=device) / (k**0.5)
    static_topk_ids, static_topk_weights = _make_routing(
        num_tokens, TOP_K, GLOBAL_NUM_EXPERTS, device
    )
    static_c = torch.empty((num_tokens, TOP_K, n), dtype=dtype, device=device)

    def run_gemm(
        a: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        c: torch.Tensor,
    ) -> None:
        sorted_token_ids, expert_ids, num_tokens_post_padded = fused_mxfp4_moe_align(
            topk_ids, BLOCK_SIZE_M, GLOBAL_NUM_EXPERTS
        )
        invoke_fused_mxfp4_moe_gemm(
            a,
            b,
            b_scale,
            c,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            top_k_div=top_k_div,
            num_valid_tokens=num_tokens * TOP_K,
            mul_routed_weight=True,
            block_size_m=BLOCK_SIZE_M,
        )

    # Warm up Triton JIT compilation before sync check and graph capture.
    run_gemm(static_a, static_topk_ids, static_topk_weights, static_c)
    torch.accelerator.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        run_gemm(static_a, static_topk_ids, static_topk_weights, static_c)
    finally:
        torch.cuda.set_sync_debug_mode(0)
    eager_initial = static_c.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_gemm(static_a, static_topk_ids, static_topk_weights, static_c)

    # Replay on initial inputs.
    static_c.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(static_c, eager_initial, atol=0, rtol=0)

    # Mutate static inputs and routing, replay, and compare with eager.
    new_a = torch.randn_like(static_a) / (k**0.5)
    new_topk_ids = (static_topk_ids * 3 + 1) % GLOBAL_NUM_EXPERTS
    new_topk_weights = torch.softmax(torch.randn_like(static_topk_weights), dim=-1).to(
        torch.float32
    )

    static_a.copy_(new_a)
    static_topk_ids.copy_(new_topk_ids)
    static_topk_weights.copy_(new_topk_weights)
    static_c.fill_(float("nan"))
    graph.replay()
    graph_replayed = static_c.clone()

    eager_new = torch.empty_like(static_c)
    run_gemm(new_a, new_topk_ids, new_topk_weights, eager_new)
    assert not torch.equal(eager_initial, eager_new)
    torch.testing.assert_close(graph_replayed, eager_new, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_e8m0_reserved_0xff_decodes_to_nan(dtype):
    """Per OCP MX / float8_e8m0fnu, scale byte 0xFF decodes to NaN (not +inf)."""
    from vllm.model_executor.layers.fused_moe.experts.mxfp4_fused_triton_moe import (
        _e2m1_to_f32,
        _e8m0_to_f32,
    )
    from vllm.triton_utils import tl, triton

    device = torch.device("cuda")

    @triton.jit
    def _decode_all_pairs_kernel(codes_ptr, scales_ptr, out_s_ptr, out_p_ptr):
        pid = tl.program_id(0)
        c = tl.load(codes_ptr + pid).to(tl.int32)
        s = tl.load(scales_ptr + pid)
        sv = _e8m0_to_f32(s)
        ev = _e2m1_to_f32(c)
        tl.store(out_s_ptr + pid, sv)
        tl.store(out_p_ptr + pid, ev * sv)

    codes = torch.arange(16, dtype=torch.uint8, device=device).repeat_interleave(256)
    scales = torch.arange(256, dtype=torch.uint8, device=device).repeat(16)
    out_s = torch.empty(4096, dtype=torch.float32, device=device)
    out_p = torch.empty(4096, dtype=torch.float32, device=device)
    _decode_all_pairs_kernel[(4096,)](codes, scales, out_s, out_p)

    ref_s = scales.view(torch.float8_e8m0fnu).to(torch.float32)
    # 0xFF must be NaN; all 0x00..0xFE must match exact float32 bit pattern.
    nan_mask = scales == 255
    assert torch.isnan(out_s[nan_mask]).all()
    assert torch.isnan(out_p[nan_mask]).all()
    assert torch.equal(out_s[~nan_mask], ref_s[~nan_mask])

    # End-to-end GEMV & GEMM propagation: a 0xFF scale block yields NaN, not inf.
    n, k = 32, 64
    a = torch.ones((1, k), dtype=dtype, device=device)
    b = torch.full((1, n, k // 2), 0x22, dtype=torch.uint8, device=device)  # E2M1 = 1.0
    b_scale = torch.full((1, n, k // 32), 127, dtype=torch.uint8, device=device)
    b_scale[0, 0, 0] = 255  # Reserved NaN scale for output row 0
    topk_ids = torch.zeros((1, 1), dtype=torch.int32, device=device)
    topk_w = torch.ones((1, 1), dtype=torch.float32, device=device)

    c_gemv = torch.empty((1, 1, n), dtype=dtype, device=device)
    invoke_fused_mxfp4_moe_gemv(
        a,
        b,
        b_scale,
        c_gemv,
        topk_ids,
        topk_w,
        a_is_expanded=False,
        mul_routed_weight=False,
    )
    assert torch.isnan(c_gemv[0, 0, 0])
    assert torch.isfinite(c_gemv[0, 0, 1:]).all()

    sorted_ids, expert_ids, num_post = fused_mxfp4_moe_align(topk_ids, BLOCK_SIZE_M, 1)
    c_gemm = torch.empty((1, 1, n), dtype=dtype, device=device)
    invoke_fused_mxfp4_moe_gemm(
        a,
        b,
        b_scale,
        c_gemm,
        topk_w,
        sorted_ids,
        expert_ids,
        num_post,
        top_k_div=1,
        num_valid_tokens=1,
        mul_routed_weight=False,
        block_size_m=BLOCK_SIZE_M,
    )
    assert torch.isnan(c_gemm[0, 0, 0])
    assert torch.isfinite(c_gemm[0, 0, 1:]).all()
