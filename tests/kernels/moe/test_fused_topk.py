# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the MoE fused topk kernel.

Run `pytest tests/kernels/moe/test_fused_topk.py`.
"""

import pytest
import torch

import vllm._custom_ops as ops
from vllm.model_executor.layers.fused_moe.router import fused_topk_bias_router
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    fused_topk_bias,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.model_executor.layers.fused_moe.router.muse_spark_routing import (
    muse_spark_routing,
)
from vllm.platforms import current_platform


def torch_topk(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    e_score_correction_bias: torch.Tensor = None,
    scoring_func: str = "softmax",
):
    if scoring_func == "softmax":
        scores = torch.softmax(gating_output.float(), dim=-1)
    else:
        assert scoring_func == "sigmoid"
        scores = torch.sigmoid(gating_output.float())

    if e_score_correction_bias is not None:
        num_experts = gating_output.shape[-1]
        scores_for_choice = scores.view(
            -1, num_experts
        ) + e_score_correction_bias.unsqueeze(0)
        _, topk_ids = torch.topk(scores_for_choice, k=topk, dim=-1)
        topk_weights = scores.gather(1, topk_ids)
    else:
        topk_weights, topk_ids = torch.topk(scores, k=topk, dim=-1)

    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    return topk_weights, topk_ids


@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("indices_type", [torch.int32, torch.int64])
def test_fused_topk_empty_input(scoring_func: str, indices_type: torch.dtype):
    """Idle ranks return empty routing tensors before participating in dispatch."""
    device = current_platform.device_type
    hidden_states = torch.empty((0, 128), dtype=torch.bfloat16, device=device)
    gating_output = torch.empty((0, 2), dtype=torch.bfloat16, device=device)

    topk_weights, topk_ids, token_expert_indices = fused_topk(
        hidden_states,
        gating_output,
        topk=1,
        renormalize=True,
        indices_type=indices_type,
        scoring_func=scoring_func,
    )

    for tensor, dtype in (
        (topk_weights, torch.float32),
        (topk_ids, indices_type),
        (token_expert_indices, torch.int32),
    ):
        assert tensor.shape == (0, 1)
        assert tensor.numel() == 0
        assert tensor.dtype == dtype
        assert tensor.device == hidden_states.device


def test_fused_topk_empty_input_rejects_unsupported_scoring():
    device = current_platform.device_type
    hidden_states = torch.empty((0, 128), device=device)
    gating_output = torch.empty((0, 2), device=device)
    with pytest.raises(ValueError, match="Unsupported scoring function"):
        fused_topk(
            hidden_states,
            gating_output,
            topk=1,
            renormalize=True,
            scoring_func="unsupported",
        )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="This test is skipped on non-CUDA platform.",
)
@pytest.mark.parametrize("num_tokens", [1, 33, 56])
@pytest.mark.parametrize("hidden_size", [1024, 2048])
# 6 and 109 run a larger fused kernel with the extra experts masked (e.g. an
# expert-pruned model).
@pytest.mark.parametrize("num_experts", [6, 16, 109])
@pytest.mark.parametrize("topk", [3, 4])
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half, torch.float32])
def test_fused_topk(
    num_tokens: int,
    hidden_size: int,
    num_experts: int,
    topk: int,
    renormalize: bool,
    scoring_func: str,
    dtype: torch.dtype,
):
    torch.manual_seed(0)
    hidden_states = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")
    gating_output = torch.randn((num_tokens, num_experts), dtype=dtype, device="cuda")

    topk_weights_ref, topk_ids_ref = torch_topk(
        gating_output=gating_output,
        topk=topk,
        renormalize=renormalize,
        scoring_func=scoring_func,
    )

    topk_weights, topk_ids, _ = fused_topk(
        hidden_states=hidden_states,
        gating_output=gating_output,
        topk=topk,
        renormalize=renormalize,
        scoring_func=scoring_func,
    )

    torch.testing.assert_close(
        topk_weights_ref.to(torch.float32), topk_weights, atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(topk_ids_ref.to(torch.int32), topk_ids, atol=0, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="This test is skipped on non-CUDA platform.",
)
@pytest.mark.parametrize("num_experts,padded_num_experts", [(60, 64), (64, 72)])
@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
def test_fused_topk_padded_row_stride(
    num_experts: int,
    padded_num_experts: int,
    scoring_func: str,
):
    """Regression test for row-padded router logits produced by Inductor."""
    torch.manual_seed(0)
    num_tokens = 33
    hidden_size = 128
    topk = 4
    dtype = torch.bfloat16

    hidden_states = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")
    storage = torch.full(
        (num_tokens, padded_num_experts),
        1e4,
        dtype=dtype,
        device="cuda",
    )
    gating_output = storage[:, :num_experts]
    gating_output.copy_(
        torch.linspace(-4, 4, num_experts, dtype=dtype, device="cuda").expand(
            num_tokens, -1
        )
    )
    assert gating_output.stride() == (padded_num_experts, 1)
    assert not gating_output.is_contiguous()

    topk_weights_ref, topk_ids_ref = torch_topk(
        gating_output=gating_output,
        topk=topk,
        renormalize=True,
        scoring_func=scoring_func,
    )
    topk_weights, topk_ids, _ = fused_topk(
        hidden_states=hidden_states,
        gating_output=gating_output,
        topk=topk,
        renormalize=True,
        scoring_func=scoring_func,
    )

    torch.testing.assert_close(
        topk_weights_ref.to(torch.float32), topk_weights, atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(topk_ids_ref.to(torch.int32), topk_ids, atol=0, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="This test is skipped on non-CUDA platform.",
)
@pytest.mark.parametrize("num_tokens", [1, 33, 56])
@pytest.mark.parametrize("hidden_size", [1024, 2048])
# With negative biases a masked expert must still never win (e.g. 230).
@pytest.mark.parametrize("num_experts", [6, 16, 230, 352])
@pytest.mark.parametrize("topk", [3, 4])
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half, torch.float32])
def test_fused_topk_bias(
    num_tokens: int,
    hidden_size: int,
    num_experts: int,
    topk: int,
    renormalize: bool,
    scoring_func: str,
    dtype: torch.dtype,
):
    torch.manual_seed(0)
    hidden_states = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")
    gating_output = torch.randn((num_tokens, num_experts), dtype=dtype, device="cuda")
    e_score_correction_bias = torch.randn(
        (num_experts,), dtype=torch.float32, device="cuda"
    )

    topk_weights_ref, topk_ids_ref = torch_topk(
        gating_output=gating_output,
        topk=topk,
        renormalize=renormalize,
        e_score_correction_bias=e_score_correction_bias,
        scoring_func=scoring_func,
    )

    topk_weights, topk_ids = fused_topk_bias(
        hidden_states=hidden_states,
        gating_output=gating_output,
        e_score_correction_bias=e_score_correction_bias,
        topk=topk,
        renormalize=renormalize,
        scoring_func=scoring_func,
    )

    torch.testing.assert_close(
        topk_weights_ref.to(torch.float32), topk_weights, atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(topk_ids_ref.to(torch.int32), topk_ids, atol=0, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="This test is skipped on non-CUDA platform.",
)
@pytest.mark.parametrize("num_experts", [6, 8, 16])
@pytest.mark.parametrize("topk", [3, 4])
@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half, torch.float32])
def test_fused_topk_nan_inf_clamp(
    num_experts: int,
    topk: int,
    scoring_func: str,
    bad_value: float,
    dtype: torch.dtype,
):
    """Regression test for the NaN/Inf clamp in topk_softmax_kernels.cu.

    Degenerate hidden states (e.g., from CUDA graph padding) can produce
    NaN/Inf gating logits. Without the clamp, softmax/sigmoid outputs are
    NaN and the argmax loop picks expert 0 for every top-k slot (since
    "NaN > NaN" is false per IEEE 754), yielding duplicate expert IDs that
    crash downstream MoE sort kernels. The fix clamps NaN/Inf to 0 before
    argmax so index tie-breaking selects unique experts [0, 1, ..., k-1].
    """
    torch.manual_seed(0)
    num_tokens = 4
    hidden_size = 1024
    hidden_states = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")

    # Row 0: all normal. Rows 1-3: fully poisoned with NaN or Inf.
    gating_output = torch.randn((num_tokens, num_experts), dtype=dtype, device="cuda")
    gating_output[1:, :] = bad_value

    topk_weights, topk_ids, _ = fused_topk(
        hidden_states=hidden_states,
        gating_output=gating_output,
        topk=topk,
        renormalize=False,
        scoring_func=scoring_func,
    )

    # Normal row must still match the torch reference.
    ref_weights, ref_ids = torch_topk(
        gating_output=gating_output[:1],
        topk=topk,
        renormalize=False,
        scoring_func=scoring_func,
    )
    torch.testing.assert_close(
        ref_weights.to(torch.float32), topk_weights[:1], atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(ref_ids.to(torch.int32), topk_ids[:1], atol=0, rtol=0)

    # Poisoned rows: IDs must be unique (no duplicates) and weights must be
    # finite (no NaN/Inf propagation into downstream MoE kernels).
    for row in range(1, num_tokens):
        row_ids = topk_ids[row]
        assert row_ids.unique().numel() == topk, (
            f"Row {row} has duplicate expert IDs {row_ids.tolist()} "
            f"(bad_value={bad_value}, scoring_func={scoring_func})"
        )
        assert torch.isfinite(topk_weights[row]).all(), (
            f"Row {row} has non-finite weights {topk_weights[row].tolist()} "
            f"(bad_value={bad_value}, scoring_func={scoring_func})"
        )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="This test is skipped on non-CUDA platform.",
)
@pytest.mark.parametrize("num_experts", [6, 8, 16])
@pytest.mark.parametrize("topk", [3, 4])
@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half, torch.float32])
def test_fused_topk_bias_nan_inf_clamp(
    num_experts: int,
    topk: int,
    scoring_func: str,
    bad_value: float,
    dtype: torch.dtype,
):
    """Regression test: NaN/Inf in gating logits must not produce duplicate
    expert IDs or non-finite weights when e_score_correction_bias is present.

    Same scenario as test_fused_topk_nan_inf_clamp but exercising the bias
    path (fused_topk_bias) so the fix in topk_softmax_kernels.cu is covered
    for that entry point as well.
    """
    torch.manual_seed(0)
    num_tokens = 4
    hidden_size = 1024
    hidden_states = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")
    e_score_correction_bias = torch.randn(
        (num_experts,), dtype=torch.float32, device="cuda"
    )

    gating_output = torch.randn((num_tokens, num_experts), dtype=dtype, device="cuda")
    gating_output[1:, :] = bad_value

    topk_weights, topk_ids = fused_topk_bias(
        hidden_states=hidden_states,
        gating_output=gating_output,
        e_score_correction_bias=e_score_correction_bias,
        topk=topk,
        renormalize=False,
        scoring_func=scoring_func,
    )

    # Normal row must still match the torch reference.
    ref_weights, ref_ids = torch_topk(
        gating_output=gating_output[:1],
        topk=topk,
        renormalize=False,
        e_score_correction_bias=e_score_correction_bias,
        scoring_func=scoring_func,
    )
    torch.testing.assert_close(
        ref_weights.to(torch.float32), topk_weights[:1], atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(ref_ids.to(torch.int32), topk_ids[:1], atol=0, rtol=0)

    # Poisoned rows: IDs must be unique (no duplicates) and weights must be
    # finite (no NaN/Inf propagation into downstream MoE kernels).
    for row in range(1, num_tokens):
        row_ids = topk_ids[row]
        assert row_ids.unique().numel() == topk, (
            f"Row {row} has duplicate expert IDs {row_ids.tolist()} "
            f"(bad_value={bad_value}, scoring_func={scoring_func})"
        )
        assert torch.isfinite(topk_weights[row]).all(), (
            f"Row {row} has non-finite weights {topk_weights[row].tolist()} "
            f"(bad_value={bad_value}, scoring_func={scoring_func})"
        )


def _topk_sigmoid_256x8(logits, bias, indices_type, is_padding=None):
    """`topk_sigmoid` on contiguous copies of the inputs."""
    shape = (logits.shape[0], 8)
    weights = torch.empty(shape, device="cuda")
    ids = torch.empty(shape, dtype=indices_type, device="cuda")
    token_expert_indices = torch.empty(shape, dtype=torch.int32, device="cuda")
    ops.topk_sigmoid(
        weights,
        ids,
        token_expert_indices,
        logits.clone(memory_format=torch.contiguous_format),
        True,
        bias.clone(),
        2.5,
        is_padding,
    )
    return weights, ids


@pytest.fixture
def muse_spark_routing_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls = []

    def spy(*args, **kwargs):
        calls.append(1)
        return muse_spark_routing(*args, **kwargs)

    monkeypatch.setattr(fused_topk_bias_router, "muse_spark_routing", spy)
    return calls


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="This test is skipped on non-CUDA platform.",
)
@pytest.mark.parametrize("indices_type", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "num_tokens,use_padding", [(1, False), (2048, True), (2049, True)]
)
def test_fused_topk_bias_256_experts_top8(
    monkeypatch: pytest.MonkeyPatch,
    muse_spark_routing_calls: list[int],
    num_tokens: int,
    use_padding: bool,
    indices_type: torch.dtype,
):
    """FP32 sigmoid routing of 256 experts, top-8, matches `topk_sigmoid`."""
    torch.manual_seed(0)
    logits = torch.randn((num_tokens, 256), device="cuda")
    bias = torch.randn(256, device="cuda")
    is_padding = torch.arange(num_tokens, device="cuda") % 5 == 4
    mask = is_padding if use_padding else None
    monkeypatch.setattr(fused_topk_bias_router, "get_moe_padding_mask", lambda _: mask)

    weights, ids = fused_topk_bias(
        logits, logits, "sigmoid", bias, 8, True, indices_type, None, None, 2.5
    )

    ref_weights, ref_ids = _topk_sigmoid_256x8(logits, bias, indices_type, mask)
    if use_padding:
        ref_weights[is_padding] = 0
    assert muse_spark_routing_calls
    torch.testing.assert_close(ids, ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(weights, ref_weights, atol=0, rtol=2e-6)


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="This test is skipped on non-CUDA platform.",
)
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("num_bad", [1, 200, 256])
def test_fused_topk_bias_256_experts_top8_bad_logits(
    muse_spark_routing_calls: list[int], bad_value: float, num_bad: int
):
    """NaN/Inf logits must still select distinct, in-range experts."""
    torch.manual_seed(0)
    logits = torch.randn((64, 256), device="cuda")
    logits[:, torch.randperm(256, device="cuda")[:num_bad]] = bad_value

    _, ids = fused_topk_bias(
        logits, logits, "sigmoid", torch.randn(256, device="cuda"), 8, True
    )

    assert muse_spark_routing_calls
    assert ((ids >= 0) & (ids < 256)).all()
    assert (ids.sort(dim=1).values.diff(dim=1) > 0).all()


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="This test is skipped on non-CUDA platform.",
)
@pytest.mark.parametrize("misaligned", ["logits", "bias"])
def test_fused_topk_bias_256_experts_top8_misaligned(
    muse_spark_routing_calls: list[int], misaligned: str
):
    """`muse_spark_routing` rejects misaligned inputs, so they must not reach it."""
    torch.manual_seed(0)
    logits = torch.randn((16, 260), device="cuda")
    logits = logits[:, 1:257] if misaligned == "logits" else logits[:, :256].clone()
    bias = torch.randn(257, device="cuda")
    bias = bias[1:] if misaligned == "bias" else bias[:256]

    weights, ids = fused_topk_bias(
        logits, logits, "sigmoid", bias, 8, True, routed_scaling_factor=2.5
    )

    ref_weights, ref_ids = _topk_sigmoid_256x8(logits, bias, torch.int32)
    assert not muse_spark_routing_calls
    torch.testing.assert_close(ids, ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(weights, ref_weights, atol=0, rtol=2e-6)


def _tie_heavy_logits(
    num_tokens: int, num_experts: int, dtype: torch.dtype
) -> torch.Tensor:
    """Small integer logits, so most scores tie exactly with other experts.

    Row 0 is constant (every expert ties). With enough rows, row 1 is NaN and
    row 2 is +Inf, so the NaN/Inf clamp or a constant sigmoid makes every
    score tie.
    """
    logits = torch.randint(-2, 3, (num_tokens, num_experts), device="cuda").to(dtype)
    logits[0] = 1.0
    if num_tokens > 2:
        logits[1] = float("nan")
        logits[2] = float("inf")
    return logits


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA full-warp selection")
@pytest.mark.parametrize("num_experts", [60, 100, 160, 200, 256, 300, 384, 400, 512])
@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize(
    "dtype,indices_type,renormalize",
    [
        (torch.float16, torch.int32, False),
        (torch.bfloat16, torch.int64, True),
        (torch.float32, torch.int32, True),
    ],
)
def test_topk_full_warp_matches_butterfly(
    num_experts, scoring_func, dtype, indices_type, renormalize
):
    """k=33 forces the butterfly for the same scores and expert layout."""
    torch.manual_seed(0)
    logits = _tie_heavy_logits(9, num_experts, dtype)
    mask = torch.arange(9, device="cuda") % 5 == 4
    bias = torch.full((num_experts,), -3.0, device="cuda")
    bias[::3] = -2.0
    bias[-2:] = float("inf")
    scale = 2.5 if scoring_func == "sigmoid" else 1.0

    def run(k, correction, normalize=False, factor=1.0):
        weights = torch.empty((9, k), device="cuda")
        ids = torch.empty_like(weights, dtype=indices_type)
        rows = torch.empty_like(weights, dtype=torch.int32)
        args = (weights, ids, rows, logits, normalize, correction)
        if scoring_func == "sigmoid":
            ops.topk_sigmoid(*args, factor, mask)
        else:
            ops.topk_softmax(*args, mask)
        return weights, ids, rows

    for correction in (None, bias):
        expected, ids, rows = (t[:, :8] for t in run(33, correction))
        if renormalize:
            total = sum(expected.unbind(1))
            denom = torch.where(total > 0, total, 1.0)
            expected = expected * (torch.full_like(total, scale) / denom)[:, None]
        else:
            expected = expected * scale
        actual = run(8, correction, renormalize, scale)
        if num_experts in (160, 256) and correction is not None:
            torch.accelerator.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = run(8, correction, renormalize, scale)
            for tensor in actual:
                tensor.fill_(-2)
            graph.replay()
        for out, ref in zip(actual, (expected, ids, rows)):
            torch.testing.assert_close(out, ref, atol=0, rtol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA full-warp selection")
@pytest.mark.parametrize(
    "experts,k,value",
    [(17, 20, None), (60, 8, -10000.0), (256, 8, -1e30), (160, 8, torch.nan)],
)
def test_topk_full_warp_fallback(experts, k, value):
    """Oversized k and exceptional choices must match the butterfly prefix."""
    # Zero sigmoid scores exercise the exact -10000 clearing threshold.
    logits = torch.full((1, experts), -torch.inf, device="cuda")
    bias = None if value is None else torch.full_like(logits[0], value)

    def run(width):
        weights = torch.empty((1, width), device="cuda")
        ids = torch.empty_like(weights, dtype=torch.int32)
        rows = torch.empty_like(ids)
        ops.topk_sigmoid(weights, ids, rows, logits, False, bias)
        return weights, ids, rows

    for actual, ref in zip(run(k), run(33)):
        torch.testing.assert_close(actual, ref[:, :k], atol=0, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="SM80+ full-warp selection",
)
def test_topk_full_warp_excludes_padded_columns():
    """A masked -FLT_MAX column must lose even to real -inf logits or bias."""
    logits = torch.full((1, 60), -torch.inf, device="cuda")
    weights = torch.empty((1, 1), device="cuda")
    ids = torch.empty_like(weights, dtype=torch.int32)
    rows = torch.empty_like(ids)
    for bias in (None, logits[0]):
        ops.topk_softmax(weights, ids, rows, logits, False, bias)
        assert ids.item() == 0
        assert weights.item() == 0
    ops.topk_sigmoid(weights, ids, rows, torch.zeros_like(logits), False, logits[0])
    assert ids.item() == 0
    assert weights.item() == 0.5


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="This test is skipped on non-CUDA platform.",
)
@pytest.mark.parametrize("num_tokens", [1, 2047])
@pytest.mark.parametrize("num_experts", [128, 352, 384, 512, 576])
@pytest.mark.parametrize("topk", [1, 10, 32])
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half, torch.float32])
@pytest.mark.parametrize("ties", [False, True])
def test_topk_without_bias_matches_zero_bias(
    num_tokens: int,
    num_experts: int,
    topk: int,
    renormalize: bool,
    scoring_func: str,
    dtype: torch.dtype,
    ties: bool,
):
    """Zero bias must match the packed unbiased specialization bit for bit."""
    torch.manual_seed(0)
    if ties:
        gating_output = _tie_heavy_logits(num_tokens, num_experts, dtype)
    else:
        gating_output = torch.randn(
            (num_tokens, num_experts), dtype=dtype, device="cuda"
        )
    is_padding = torch.arange(num_tokens, device="cuda") % 5 == 4
    zero_bias = torch.zeros(num_experts, dtype=torch.float32, device="cuda")
    extra_args = {"routed_scaling_factor": 2.5} if scoring_func == "sigmoid" else {}
    topk_func = ops.topk_softmax if scoring_func == "softmax" else ops.topk_sigmoid

    outputs = []
    for bias in (None, zero_bias):
        topk_weights = torch.empty(
            (num_tokens, topk), dtype=torch.float32, device="cuda"
        )
        topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device="cuda")
        token_expert_indices = torch.empty_like(topk_ids)
        topk_func(
            topk_weights,
            topk_ids,
            token_expert_indices,
            gating_output,
            renormalize=renormalize,
            e_score_correction_bias=bias,
            is_padding=is_padding,
            **extra_args,
        )
        outputs.append((topk_weights.view(torch.int32), topk_ids, token_expert_indices))

    for out, ref in zip(*outputs):
        torch.testing.assert_close(out, ref, atol=0, rtol=0)

    if ties:
        # Equal logits give equal scores, so a stable sort fixes the tie order.
        scores = (
            torch.softmax(gating_output.float(), dim=-1)
            if scoring_func == "softmax"
            else torch.sigmoid(gating_output.float())
        )
        scores = torch.nan_to_num(scores, nan=0.0, posinf=0.0)
        expected_ids = torch.sort(scores, dim=-1, descending=True, stable=True)[1]
        topk_ids = outputs[0][1]
        torch.testing.assert_close(
            topk_ids[~is_padding],
            expected_ids[~is_padding, :topk].to(torch.int32),
            atol=0,
            rtol=0,
        )
