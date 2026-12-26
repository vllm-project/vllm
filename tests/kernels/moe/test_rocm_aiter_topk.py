# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# This is a test for the AITER ops.
# It tests if the AITER ops are
# 1. correctly registered as custom ops
# 2. correctly defined the relationship between
#    implementation and fake function
# 3. can be used with torch.compile
# This file will be skipped if AITER is not installed
# and the platform is not ROCm.

import importlib.util

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

if not current_platform.is_rocm():
    pytest.skip("This test can only run on ROCm.", allow_module_level=True)

# this import statement is needed to ensure the ops are registered
import vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe  # noqa: F401
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe
from vllm.model_executor.layers.fused_moe.router.aiter_shared_routed_fused_moe_router import (  # noqa: E501
    AiterSharedRoutedFusedMoERouter,
)
from vllm.model_executor.layers.fused_moe.router.router_factory import (
    create_fused_moe_router,
)

# need to import once to ensure the ops are registered
# Check if aiter package is installed
aiter_available = importlib.util.find_spec("aiter") is not None

if not aiter_available:
    pytest.skip("These tests require AITER to run.", allow_module_level=True)


def test_rocm_aiter_biased_grouped_topk_custom_op_registration():
    """Test that the custom op is correctly registered."""
    # Check if the op exists in torch.ops.vllm
    assert hasattr(torch.ops.vllm, "rocm_aiter_biased_grouped_topk")

    # Check if the op is callable
    assert callable(torch.ops.vllm.rocm_aiter_biased_grouped_topk)


def test_rocm_aiter_grouped_topk_custom_op_registration():
    """Test that the custom op is correctly registered."""
    # Check if the op exists in torch.ops.vllm
    assert hasattr(torch.ops.vllm, "rocm_aiter_grouped_topk")

    # Check if the op is callable
    assert callable(torch.ops.vllm.rocm_aiter_grouped_topk)


def test_rocm_aiter_biased_grouped_topk_torch_compile_compatibility():
    """Test that the op can be used with torch.compile."""
    # Create test tensors
    token = 64
    expert = 256
    num_expert_group = 8
    topk = 8
    topk_group = 4
    renormalize = True
    scale_factor = 1.0

    gating_output = torch.randn((token, expert), dtype=torch.bfloat16, device="cuda")
    e_score_correction_bias = torch.randn(
        (expert,), dtype=torch.bfloat16, device="cuda"
    )

    device = gating_output.device
    topk_ids = torch.empty((token, topk), dtype=torch.int32, device=device)
    topk_weights = torch.empty((token, topk), dtype=torch.float32, device=device)

    # Define a function that uses the op
    def biased_grouped_topk_fn(
        gating_output, e_score_correction_bias, topk_weights, topk_ids
    ):
        return torch.ops.vllm.rocm_aiter_biased_grouped_topk(
            gating_output,
            e_score_correction_bias,
            topk_weights,
            topk_ids,
            num_expert_group,
            topk_group,
            renormalize,
            scale_factor,
        )

    # Verify the op's fake implementation
    torch.library.opcheck(
        torch.ops.vllm.rocm_aiter_biased_grouped_topk,
        (gating_output, e_score_correction_bias, topk_weights, topk_ids),
        kwargs={
            "num_expert_group": num_expert_group,
            "topk_group": topk_group,
            "need_renorm": renormalize,
            "routed_scaling_factor": scale_factor,
        },
        test_utils=("test_faketensor"),
    )

    # Compile the function with appropriate settings
    compiled_fn = torch.compile(
        biased_grouped_topk_fn,
        fullgraph=True,
        backend="inductor",
        mode="reduce-overhead",
        dynamic=False,
    )

    topk_weights_original = torch.empty(
        (token, topk), dtype=torch.float32, device=device
    )
    topk_ids_original = torch.empty((token, topk), dtype=torch.int32, device=device)

    topk_weights_compiled = torch.empty(
        (token, topk), dtype=torch.float32, device=device
    )
    topk_ids_compiled = torch.empty((token, topk), dtype=torch.int32, device=device)

    # Run both compiled (V1 graph mode) and uncompiled versions (V1 eager mode)
    biased_grouped_topk_fn(
        gating_output, e_score_correction_bias, topk_weights_original, topk_ids_original
    )
    compiled_fn(
        gating_output, e_score_correction_bias, topk_weights_compiled, topk_ids_compiled
    )

    # Sort the results for comparison since the order might not be deterministic
    topk_ids_original, indices_original = torch.sort(topk_ids_original)
    topk_weights_original = torch.gather(topk_weights_original, 1, indices_original)

    topk_ids_compiled, indices_compiled = torch.sort(topk_ids_compiled)
    topk_weights_compiled = torch.gather(topk_weights_compiled, 1, indices_compiled)

    # Verify results match
    assert torch.allclose(
        topk_weights_original, topk_weights_compiled, rtol=1e-2, atol=1e-2
    )
    assert torch.allclose(topk_ids_original, topk_ids_compiled)


def test_rocm_aiter_grouped_topk_torch_compile_compatibility():
    """Test that the op can be used with torch.compile."""
    # Create test tensors
    token = 64
    expert = 256
    num_expert_group = 8
    topk = 8
    topk_group = 4
    renormalize = True
    scoring_func = "softmax"
    scale_factor = 1.0

    gating_output = torch.randn((token, expert), dtype=torch.bfloat16, device="cuda")

    device = gating_output.device
    topk_ids = torch.empty((token, topk), dtype=torch.int32, device=device)
    topk_weights = torch.empty((token, topk), dtype=torch.float32, device=device)

    # Define a function that uses the op
    def grouped_topk_fn(gating_output, topk_weights, topk_ids, scoring_func):
        return torch.ops.vllm.rocm_aiter_grouped_topk(
            gating_output,
            topk_weights,
            topk_ids,
            num_expert_group,
            topk_group,
            renormalize,
            scoring_func,
            scale_factor,
        )

    # Verify the op's fake implementation
    torch.library.opcheck(
        torch.ops.vllm.rocm_aiter_grouped_topk,
        (gating_output, topk_weights, topk_ids),
        kwargs={
            "num_expert_group": num_expert_group,
            "topk_group": topk_group,
            "need_renorm": renormalize,
            "scoring_func": scoring_func,
            "routed_scaling_factor": scale_factor,
        },
        test_utils=("test_faketensor"),
    )

    # Compile the function with appropriate settings
    compiled_fn = torch.compile(
        grouped_topk_fn,
        fullgraph=True,
        backend="inductor",
        mode="reduce-overhead",
        dynamic=False,
    )

    topk_weights_original = torch.empty(
        (token, topk), dtype=torch.float32, device=device
    )
    topk_ids_original = torch.empty((token, topk), dtype=torch.int32, device=device)

    topk_weights_compiled = torch.empty(
        (token, topk), dtype=torch.float32, device=device
    )
    topk_ids_compiled = torch.empty((token, topk), dtype=torch.int32, device=device)

    # Run both compiled (V1 graph mode) and uncompiled versions (V1 eager mode)
    grouped_topk_fn(
        gating_output, topk_weights_original, topk_ids_original, scoring_func
    )
    compiled_fn(gating_output, topk_weights_compiled, topk_ids_compiled, scoring_func)

    # Sort the results for comparison since the order might not be deterministic
    topk_ids_original, indices_original = torch.sort(topk_ids_original)
    topk_weights_original = torch.gather(topk_weights_original, 1, indices_original)

    topk_ids_compiled, indices_compiled = torch.sort(topk_ids_compiled)
    topk_weights_compiled = torch.gather(topk_weights_compiled, 1, indices_compiled)

    # Verify results match
    assert torch.allclose(
        topk_weights_original, topk_weights_compiled, rtol=1e-2, atol=1e-2
    )
    assert torch.allclose(topk_ids_original, topk_ids_compiled)


def test_rocm_aiter_topk_gating_custom_op_registration():
    assert callable(torch.ops.vllm.rocm_aiter_topk_gating)


def _sort_routing(weights: torch.Tensor, ids: torch.Tensor):
    ids_sorted, order = torch.sort(ids, dim=-1)
    weights_sorted = torch.gather(weights, 1, order)
    return weights_sorted, ids_sorted


@pytest.mark.parametrize("num_tokens", [1, 4, 16, 64])
@pytest.mark.parametrize("num_experts", [256, 512])
@pytest.mark.parametrize("topk", [8, 10])
@pytest.mark.parametrize("renormalize", [True, False])
def test_rocm_aiter_topk_gating_matches_softmax_reference(
    num_tokens: int,
    num_experts: int,
    topk: int,
    renormalize: bool,
):
    """Numerical check vs softmax + topk, including Qwen3.8 (E=512, k=10)."""
    torch.manual_seed(0)
    gating_output = torch.randn(
        (num_tokens, num_experts), dtype=torch.bfloat16, device="cuda"
    )
    scores = torch.softmax(gating_output.float(), dim=-1)
    cutoff = torch.topk(scores, k=topk, dim=-1).values[:, -1:]

    topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device="cuda")
    topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")
    token_expert_indices = torch.empty(
        (num_tokens, topk), dtype=torch.int32, device="cuda"
    )
    torch.ops.vllm.rocm_aiter_topk_gating(
        topk_weights,
        topk_ids,
        token_expert_indices,
        gating_output,
        renormalize,
        0,
        "",
    )

    # BF16 logits can tie at the top-k boundary, so a different tied expert is
    # valid. Check selection against the cutoff and weights against the scores
    # of the experts the kernel actually selected.
    assert ((topk_ids >= 0) & (topk_ids < num_experts)).all()
    sorted_ids = torch.sort(topk_ids, dim=-1).values
    assert (sorted_ids[:, 1:] != sorted_ids[:, :-1]).all()
    selected_scores = torch.gather(scores, 1, topk_ids.long())
    assert (selected_scores >= cutoff).all()
    expected_weights = selected_scores
    if renormalize:
        expected_weights = expected_weights / expected_weights.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(topk_weights, expected_weights, atol=2e-2, rtol=2e-2)


def test_rocm_aiter_topk_gating_shared_expert_suffix():
    """Fused shared expert: softmax top-k on the prefix, sigmoid appended.

    Matches the Qwen3.8 FSE launch: 512 routed experts, top-10, one shared
    column, weights wide enough for the suffix, and the shared id prefilled.
    """
    torch.manual_seed(0)
    num_tokens, num_experts, topk, num_shared = 4, 512, 10, 1
    routed = torch.randn((num_tokens, num_experts), dtype=torch.bfloat16, device="cuda")
    shared = torch.randn((num_tokens, num_shared), dtype=torch.bfloat16, device="cuda")
    shared[0, 0] = 40
    gating_output = torch.cat([routed, shared], dim=-1).contiguous()
    width = topk + num_shared
    shared_ids = torch.arange(
        num_experts, num_experts + num_shared, device="cuda", dtype=torch.int32
    )
    topk_ids = torch.full((num_tokens, width), -1, dtype=torch.int32, device="cuda")
    topk_ids[:, topk:] = shared_ids
    topk_weights = torch.empty((num_tokens, width), dtype=torch.float32, device="cuda")
    token_expert_indices = torch.empty(
        (num_tokens, topk), dtype=torch.int32, device="cuda"
    )

    torch.ops.vllm.rocm_aiter_topk_gating(
        topk_weights,
        topk_ids[:, :topk],
        token_expert_indices,
        gating_output,
        True,
        num_shared,
        "sigmoid",
    )

    scores = torch.softmax(routed.float(), dim=-1)
    cutoff = torch.topk(scores, k=topk, dim=-1).values[:, -1:]
    routed_ids = topk_ids[:, :topk]
    assert ((routed_ids >= 0) & (routed_ids < num_experts)).all()
    sorted_ids = torch.sort(routed_ids, dim=-1).values
    assert (sorted_ids[:, 1:] != sorted_ids[:, :-1]).all()
    selected = torch.gather(scores, 1, routed_ids.long())
    assert (selected >= cutoff).all()
    expected = selected / selected.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(topk_weights[:, :topk], expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        topk_weights[:, topk:],
        torch.sigmoid(shared.float()),
        atol=2e-2,
        rtol=2e-2,
    )
    assert torch.equal(topk_ids[:, topk:], shared_ids.expand_as(topk_ids[:, topk:]))


def _assert_softmax_topk(
    weights: torch.Tensor,
    ids: torch.Tensor,
    logits: torch.Tensor,
    renormalize: bool,
):
    # BF16 logits can tie at the top-k boundary, so check the selection against
    # the cutoff and the weights against the scores of the selected experts.
    ids = ids.long()
    sorted_ids = ids.sort(dim=-1).values
    assert (sorted_ids[:, 1:] != sorted_ids[:, :-1]).all()
    scores = torch.softmax(logits.float(), dim=-1)
    cutoff = scores.topk(ids.shape[-1], dim=-1).values[:, -1:]
    selected = scores.gather(1, ids)
    assert (selected >= cutoff).all()
    if renormalize:
        selected = selected / selected.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(weights, selected)


@pytest.fixture
def aiter_shared_expert_fusion(monkeypatch: pytest.MonkeyPatch):
    for name in (
        "VLLM_ROCM_USE_AITER",
        "VLLM_ROCM_USE_AITER_MOE",
        "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS",
    ):
        monkeypatch.setenv(name, "1")
    rocm_aiter_ops.refresh_env_variables()
    monkeypatch.setattr(rocm_aiter_moe, "aiter_topK_meta_data", None)
    rocm_aiter_moe.init_aiter_topK_meta_data.cache_clear()
    yield
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()
    rocm_aiter_moe.init_aiter_topK_meta_data.cache_clear()


@pytest.mark.parametrize(
    ("num_experts", "topk", "num_shared", "renormalize", "has_gate"),
    [
        pytest.param(128, 4, 1, True, False, id="mistral_large_4"),
        pytest.param(64, 6, 2, False, False, id="deepseek_v2_lite"),
        pytest.param(512, 10, 1, True, True, id="qwen3_next_gated"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_rocm_aiter_shared_routed_router(
    aiter_shared_expert_fusion,
    num_experts: int,
    topk: int,
    num_shared: int,
    renormalize: bool,
    has_gate: bool,
    dtype: torch.dtype,
):
    """Every routed expert stays selectable, and the shared slots keep their
    ids with weight sigmoid(gate logit) when gated, 1.0 otherwise."""
    rocm_aiter_moe.init_aiter_topK_meta_data(
        n_routed_experts=num_experts,
        n_shared_experts=num_shared,
        top_k=topk,
        tp_rank=0,
        tp_size=1,
        max_num_tokens=64,
    )
    router = create_fused_moe_router(
        top_k=topk,
        global_num_experts=num_experts,
        renormalize=renormalize,
        num_fused_shared_experts=num_shared,
        has_shared_expert_gate=has_gate,
    )
    assert isinstance(router, AiterSharedRoutedFusedMoERouter)

    set_random_seed(0)
    num_tokens = 33
    num_cols = num_experts + (num_shared if has_gate else 0)
    logits = (torch.randn((num_tokens, num_cols), device="cuda") * 3).to(dtype)
    last_experts = range(num_experts - num_shared, num_experts)
    logits[0, last_experts.start : last_experts.stop] = 20.0
    hidden_states = torch.empty((num_tokens, 16), dtype=dtype, device="cuda")
    weights, ids = router.select_experts(hidden_states, logits)

    assert set(last_experts) <= set(ids[0, :topk].tolist())
    _assert_softmax_topk(
        weights[:, :topk], ids[:, :topk], logits[:, :num_experts], renormalize
    )
    shared_ids = torch.arange(
        num_experts, num_experts + num_shared, device="cuda", dtype=torch.int32
    )
    assert torch.equal(ids[:, topk:], shared_ids.expand(num_tokens, -1))
    if has_gate:
        expected_shared = torch.sigmoid(logits[:, num_experts:].float())
    else:
        expected_shared = torch.ones_like(weights[:, topk:])
    torch.testing.assert_close(weights[:, topk:], expected_shared)


def test_rocm_aiter_topk_gating_torch_compile_compatibility():
    token, expert, topk, renormalize = 4, 512, 10, True
    gating_output = torch.randn((token, expert), dtype=torch.bfloat16, device="cuda")
    device = gating_output.device

    def gating_fn(gating_output, topk_weights, topk_ids, token_expert_indices):
        return torch.ops.vllm.rocm_aiter_topk_gating(
            topk_weights,
            topk_ids,
            token_expert_indices,
            gating_output,
            renormalize,
            0,
            "",
        )

    torch.library.opcheck(
        torch.ops.vllm.rocm_aiter_topk_gating,
        (
            torch.empty((token, topk), dtype=torch.float32, device=device),
            torch.empty((token, topk), dtype=torch.int32, device=device),
            torch.empty((token, topk), dtype=torch.int32, device=device),
            gating_output,
        ),
        kwargs={
            "renormalize": renormalize,
            "num_shared_experts": 0,
            "shared_expert_scoring_func": "",
        },
        test_utils=("test_faketensor"),
    )

    compiled_fn = torch.compile(
        gating_fn,
        fullgraph=True,
        backend="inductor",
        mode="reduce-overhead",
        dynamic=False,
    )

    def alloc():
        return (
            torch.empty((token, topk), dtype=torch.float32, device=device),
            torch.empty((token, topk), dtype=torch.int32, device=device),
            torch.empty((token, topk), dtype=torch.int32, device=device),
        )

    w0, i0, t0 = alloc()
    w1, i1, t1 = alloc()
    gating_fn(gating_output, w0, i0, t0)
    compiled_fn(gating_output, w1, i1, t1)
    w0, i0 = _sort_routing(w0, i0)
    w1, i1 = _sort_routing(w1, i1)
    assert torch.allclose(w0, w1, rtol=1e-2, atol=1e-2)
    assert torch.equal(i0, i1)


# ---------------------------------------------------------------------------
# Triton sigmoid+bias top-k for the case where the grouping stage eliminates
# nothing (topk_group >= num_expert_group). The kernel documents itself as an
# in-place equivalent of aiter.biased_grouped_topk for that case, so every
# test below compares it against exactly that, through the same wrapper
# production uses.
# ---------------------------------------------------------------------------

from vllm.model_executor.layers.fused_moe.router.rocm_sigmoid_bias_flat_topk import (  # noqa: E402, E501
    _MAX_MASKED_TOKENS,
    sigmoid_bias_flat_topk,
)


def _routing_inputs(token, expert, topk, gating_dtype, bias_dtype, seed=0):
    set_random_seed(seed)
    gating = torch.randn(token, expert, device="cuda", dtype=torch.float32).to(
        gating_dtype
    )
    bias = (
        torch.randn(expert, device="cuda", dtype=torch.float32)
        .to(bias_dtype)
        .contiguous()
    )
    weights = torch.empty(token, topk, dtype=torch.float32, device="cuda")
    ids = torch.empty(token, topk, dtype=torch.int32, device="cuda")
    return gating, bias, weights, ids


def _aiter_reference(gating, bias, topk, renormalize, scale_factor, groups=1):
    weights = torch.empty(
        gating.shape[0], topk, dtype=torch.float32, device=gating.device
    )
    ids = torch.empty(gating.shape[0], topk, dtype=torch.int32, device=gating.device)
    rocm_aiter_ops.biased_grouped_topk(
        gating,
        bias,
        weights,
        ids,
        groups,
        groups,
        renormalize,
        routed_scaling_factor=scale_factor,
    )
    return weights, ids


def _assert_matches_aiter(
    token,
    expert,
    topk,
    gating_dtype,
    bias_dtype,
    renormalize,
    scale_factor=1.0,
    seed=0,
    groups=1,
):
    gating, bias, weights, ids = _routing_inputs(
        token, expert, topk, gating_dtype, bias_dtype, seed=seed
    )
    ref_weights, ref_ids = _aiter_reference(
        gating, bias, topk, renormalize, scale_factor, groups=groups
    )
    sigmoid_bias_flat_topk(gating, bias, weights, ids, renormalize, scale_factor)
    torch.accelerator.synchronize()

    assert torch.equal(
        torch.sort(ref_ids, dim=-1).values, torch.sort(ids, dim=-1).values
    )
    torch.testing.assert_close(ref_weights, weights, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize(
    "token,expert,topk",
    [
        (1, 256, 8),
        (8, 384, 8),
        (32, 256, 8),
        (128, 384, 8),
        (6, 64, 6),  # Moonlight-16B-A3B / Kimi-VL-A3B
        (3, 257, 8),  # prime expert count, one past a power of two
        (7, 131, 5),  # prime experts, prime topk, odd token count
        (13, 509, 7),  # largest prime under the expert bound, odd topk
        (1, 2, 1),  # degenerate minimum
        (5, 65, 3),  # one past a power of two, odd topk
    ],
)
@pytest.mark.parametrize("gating_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("renormalize", [True, False])
def test_flat_topk_matches_aiter(token, expert, topk, gating_dtype, renormalize):
    """Single declared group: the plain degenerate case."""
    _assert_matches_aiter(
        token,
        expert,
        topk,
        gating_dtype,
        gating_dtype,
        renormalize,
        seed=token + expert,
    )


@pytest.mark.parametrize("groups", [1, 2, 4, 8])
@pytest.mark.parametrize("renormalize", [True, False])
def test_flat_topk_matches_aiter_with_uneliminating_groups(groups, renormalize):
    """topk_group == num_expert_group > 1 selects every group, so the masked
    top-k degenerates to a plain top-k. FusedTopKBiasRouter reaches AITER this
    way: it synthesises a divisor that fits an AITER kernel rather than using
    the model's own group count, so this is a real production shape, not a
    synthetic one."""
    _assert_matches_aiter(
        64,
        64,
        6,
        torch.bfloat16,
        torch.float32,
        renormalize,
        seed=groups * 17,
        groups=groups,
    )


@pytest.mark.parametrize("token,expert,topk", [(8, 384, 8), (128, 384, 8), (7, 131, 5)])
@pytest.mark.parametrize("renormalize", [True, False])
def test_flat_topk_scores_mixed_dtypes_like_aiter(token, expert, topk, renormalize):
    """A bf16 gating output next to an fp32 correction bias is the common
    router layout; rocm_aiter_ops.biased_grouped_topk promotes both to fp32
    before dispatching, and the flat kernel scores in fp32."""
    _assert_matches_aiter(
        token,
        expert,
        topk,
        torch.bfloat16,
        torch.float32,
        renormalize,
        seed=token * 3,
    )


@pytest.mark.parametrize("scale_factor", [1.0, 2.446, 2.827])
def test_flat_topk_honours_routed_scaling(scale_factor):
    """Moonlight-16B-A3B uses 2.446 and Kimi-K2 2.827."""
    _assert_matches_aiter(
        8,
        64,
        6,
        torch.bfloat16,
        torch.float32,
        True,
        scale_factor=scale_factor,
        seed=11,
    )


@pytest.mark.parametrize("path", ["aiter", "graph", "flat"])
@pytest.mark.parametrize(
    "token",
    sorted(
        {1, 7, 14, 28, 56, 112, 224, 448, _MAX_MASKED_TOKENS, _MAX_MASKED_TOKENS + 1}
    ),
)
def test_biased_topk_padding_routes_only_live_rows(path, token):
    """Padded rows get expert id -1 (the flat kernel also zeroes their weight);
    live rows are the unmasked call's, which selects the fp32 reference's
    experts with its renormalized, scaled weights. "graph" routes under CUDA
    graph capture, where the dispatch depends on the mask and the row count."""
    gating, bias, weights, ids = _routing_inputs(
        token, 256, 8, torch.bfloat16, torch.float32, seed=token
    )
    # Trailing padding in an unaligned view; a single row is fully padded.
    padding = torch.zeros(token + 1, dtype=torch.bool, device="cuda")[1:]
    padding[(3 * token) // 4 :] = True
    live = ~padding

    def route(is_padding):
        w, i = torch.empty_like(weights), torch.empty_like(ids)
        if path == "flat":
            sigmoid_bias_flat_topk(gating, bias, w, i, True, 2.827, is_padding)
            return w, i

        def call():
            rocm_aiter_ops.biased_grouped_topk(
                gating, bias, w, i, 8, 8, True, 2.827, is_padding
            )

        if path == "graph":
            # Compile both kernels outside the graph.
            sigmoid_bias_flat_topk(gating, bias, w, i, True, 2.827, is_padding)
            call()
            torch.accelerator.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                call()
            graph.replay()
        else:
            call()
        return w, i

    w, i = route(padding)
    w0, i0 = route(None)
    torch.accelerator.synchronize()

    assert (i[padding] == -1).all()
    if path == "flat":
        assert (w[padding] == 0).all()
    assert torch.equal(i[live], i0[live])
    torch.testing.assert_close(w[live], w0[live])

    scores = gating.float().sigmoid()
    ref_ids = (scores + bias).topk(8, dim=-1).indices
    ref_weights = scores.gather(1, ref_ids)
    ref_weights = 2.827 * ref_weights / ref_weights.sum(-1, keepdim=True)
    i0, order = i0.long().sort(-1)
    ref_ids, ref_order = ref_ids.sort(-1)
    assert torch.equal(i0, ref_ids)
    torch.testing.assert_close(
        w0.gather(1, order), ref_weights.gather(1, ref_order), atol=1e-6, rtol=1e-6
    )


@pytest.mark.parametrize("path", ["aiter", "flat"])
@pytest.mark.parametrize("expert", [8, 256])
@pytest.mark.parametrize("winner", [3, 4])
def test_biased_topk_keeps_the_fp32_bias_on_bf16_logits(path, expert, winner):
    """Experts 3 and 4 tie on their bf16 logits and differ only by an fp32
    bias step below bf16's resolution: the fourth pick must be the one with
    the larger bias."""
    bias = torch.full((expert,), -1.0, dtype=torch.float32, device="cuda")
    bias[:3] = 1.0
    bias[3], bias[4] = (0.1003, 0.1) if winner == 3 else (0.1, 0.1003)
    gating = torch.zeros(2, expert, dtype=torch.bfloat16, device="cuda")
    weights = torch.empty(2, 4, dtype=torch.float32, device="cuda")
    ids = torch.empty(2, 4, dtype=torch.int32, device="cuda")
    if path == "aiter":
        rocm_aiter_ops.biased_grouped_topk(gating, bias, weights, ids, 1, 1, True)
    else:
        sigmoid_bias_flat_topk(gating, bias, weights, ids, True)
    assert torch.equal(
        ids.sort(-1).values.cpu(),
        torch.tensor([[0, 1, 2, winner]] * 2, dtype=torch.int32),
    )


@pytest.fixture
def aiter_moe(monkeypatch: pytest.MonkeyPatch):
    for name in ("VLLM_ROCM_USE_AITER", "VLLM_ROCM_USE_AITER_MOE"):
        monkeypatch.setenv(name, "1")
    rocm_aiter_ops.refresh_env_variables()
    yield
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


@pytest.mark.parametrize("expert,topk", [(6, 4), (256, 8)])
def test_fused_topk_bias_with_aiter_moe_matches_fp32_routing(aiter_moe, expert, topk):
    """`fused_topk_bias` with AITER's MoE on, bf16 logits, an fp32 bias and a
    routed scaling factor: the fp32 reference's experts, its renormalized
    unbiased scores times the factor."""
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        fused_topk_bias,
    )

    set_random_seed(0)
    hidden = torch.randn(33, 1024, dtype=torch.bfloat16, device="cuda")
    logits = torch.randn(33, expert, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(expert, dtype=torch.float32, device="cuda")
    weights, ids = fused_topk_bias(
        hidden, logits, "sigmoid", bias, topk, True, routed_scaling_factor=2.5
    )
    scores = logits.float().sigmoid()
    ref_ids = (scores + bias).topk(topk, dim=-1).indices
    ref_weights = scores.gather(1, ref_ids)
    ref_weights = 2.5 * ref_weights / ref_weights.sum(-1, keepdim=True)
    torch.testing.assert_close(ids.long(), ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(weights, ref_weights, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "groups,topk_group,captured,substituted",
    [
        (1, 1, True, True),
        (2, 2, True, True),
        (8, 4, True, False),  # a group is eliminated -> AITER
        (1, 1, False, False),  # eager -> AITER
    ],
)
def test_biased_grouped_topk_substitutes_only_when_expected(
    monkeypatch, groups, topk_group, captured, substituted
):
    """End of the wiring: rocm_aiter_ops.biased_grouped_topk is the single
    call site both routers reach, so this asserts the substitution happens
    there and only for the intended shapes, and only while a CUDA graph is
    being captured."""
    from vllm.model_executor.layers.fused_moe.router import (
        rocm_sigmoid_bias_flat_topk as K,
    )

    gating, bias, weights, ids = _routing_inputs(
        1, 64, 6, torch.bfloat16, torch.float32
    )
    # Compile the Triton kernel outside the graph.
    K.sigmoid_bias_flat_topk(
        gating, bias, torch.empty_like(weights), torch.empty_like(ids), True
    )
    torch.accelerator.synchronize()

    calls: list[int] = []
    orig = K.sigmoid_bias_flat_topk

    def counted(*args, **kwargs):
        calls.append(1)
        return orig(*args, **kwargs)

    monkeypatch.setattr(K, "sigmoid_bias_flat_topk", counted)

    def route():
        rocm_aiter_ops.biased_grouped_topk(
            gating,
            bias,
            weights,
            ids,
            groups,
            topk_group,
            True,
            routed_scaling_factor=1.0,
        )

    if captured:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            route()
        graph.replay()
    else:
        route()
    torch.accelerator.synchronize()
    assert bool(calls) is substituted
    assert torch.isfinite(weights).all()


@pytest.mark.parametrize("ep_size", [2, 4])
def test_fused_shared_expert_rows_owned_once_after_ep_dispatch(
    aiter_shared_expert_fusion, monkeypatch: pytest.MonkeyPatch, ep_size: int
):
    """An all-gather dispatch carries each source rank's shared-expert marking;
    localized, every gathered token's shared expert runs on exactly one rank."""
    num_experts, topk, num_shared = 16, 2, 1
    sentinel = num_experts + num_shared
    tokens_per_rank = [5, 3, 7, 4][:ep_size]

    def init_rank(rank: int) -> torch.Tensor:
        monkeypatch.setattr(rocm_aiter_moe, "aiter_topK_meta_data", None)
        monkeypatch.setattr(rocm_aiter_moe, "aiter_topK_ep_shared_cols", 0)
        rocm_aiter_moe.init_aiter_topK_meta_data.cache_clear()
        rocm_aiter_moe.init_aiter_topK_meta_data(
            n_routed_experts=num_experts,
            n_shared_experts=num_shared,
            top_k=topk,
            tp_rank=rank,
            tp_size=ep_size,
            max_num_tokens=64,
            is_EP=True,
        )
        meta = rocm_aiter_moe.aiter_topK_meta_data
        assert meta is not None
        return meta[1]

    # Each source rank dispatches its combined ids for its own tokens.
    gathered = torch.cat(
        [init_rank(r)[:n].clone() for r, n in enumerate(tokens_per_rank)]
    )

    def owners(localize: bool) -> torch.Tensor:
        count = torch.zeros(gathered.shape[0], dtype=torch.int32, device="cuda")
        for rank in range(ep_size):
            init_rank(rank)
            ids = gathered.clone()
            if localize:
                ids = rocm_aiter_moe.localize_fused_shared_expert_ids(ids)
            count += (ids[:, topk] != sentinel).int()
        return count

    assert not owners(localize=False).eq(1).all()
    assert owners(localize=True).eq(1).all()
