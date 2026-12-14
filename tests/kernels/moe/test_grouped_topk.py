# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the MoE grouped topk kernel.

Run `pytest tests/kernels/moe/test_grouped_topk.py`.
"""

import pytest
import torch

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import (
    CompilationConfig,
    VllmConfig,
    get_cached_compilation_config,
    set_current_vllm_config,
)
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    GroupedTopk,
    GroupedTopKRouter,
    fused_grouped_topk,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed


def _run_single_group_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    *,
    scoring_func: str,
    renormalize: bool,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return fused_grouped_topk(
        hidden_states=torch.empty(
            (logits.shape[0], 0), dtype=logits.dtype, device=logits.device
        ),
        gating_output=logits,
        topk=topk,
        renormalize=renormalize,
        e_score_correction_bias=bias,
        num_expert_group=1,
        topk_group=1,
        scoring_func=scoring_func,
        routed_scaling_factor=routed_scaling_factor,
    )


def _single_group_reference(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    *,
    scoring_func: str,
    renormalize: bool,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if scoring_func == "sigmoid":
        scores = 0.5 * torch.tanh(0.5 * logits.float()) + 0.5
    else:
        scores = torch.softmax(logits, dim=-1).float()
    indices = torch.argsort(
        scores + bias.float(), dim=-1, descending=True, stable=True
    )[:, :topk]
    values = scores.gather(1, indices)
    if renormalize:
        values /= values.sum(dim=-1, keepdim=True) + 1e-20
    values *= routed_scaling_factor
    return values, indices.to(torch.int32)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="This test is skipped on non-CUDA/ROCm platform.",
)
@pytest.mark.parametrize("skip_env", ["0", "1"])
@pytest.mark.parametrize("skip_padding", [False, True])
@pytest.mark.parametrize("use_fused", [False, True])
def test_grouped_topk_masks_padding(
    skip_env: str, skip_padding: bool, use_fused: bool, monkeypatch
):
    """Grouped top-k gives padding rows expert id -1 whenever
    VLLM_MOE_SKIP_PADDING is on, like fused top-k; on ROCm AITER only when the
    model opts in."""
    set_random_seed(0)
    monkeypatch.setenv("VLLM_USE_FUSED_MOE_GROUPED_TOPK", str(int(use_fused)))
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", skip_env)
    hidden_states = torch.randn((2, 16), device="cuda")
    gating_output = torch.randn((2, 896), device="cuda")
    is_padding = torch.tensor([False, True], device="cuda")
    router = GroupedTopKRouter(
        top_k=16,
        global_num_experts=896,
        num_expert_group=1,
        topk_group=1,
        skip_padding=skip_padding,
        e_score_correction_bias=torch.randn((896,), device="cuda"),
    )

    baseline_weights, baseline_ids = router._compute_routing(
        hidden_states, gating_output, torch.int32
    )
    with set_forward_context(None, VllmConfig(), is_padding=is_padding):
        topk_weights, topk_ids = router._compute_routing(
            hidden_states, gating_output, torch.int32
        )

    ids, order = topk_ids[0].sort()
    baseline_ids_sorted, baseline_order = baseline_ids[0].sort()
    assert torch.equal(ids, baseline_ids_sorted)
    torch.testing.assert_close(
        topk_weights[0][order], baseline_weights[0][baseline_order]
    )
    masks = skip_padding or not rocm_aiter_ops.is_fused_moe_enabled()
    assert router.masks_padding is masks
    if masks and skip_env == "1":
        assert torch.all(topk_ids[1] == -1)
        assert torch.all(topk_weights[1] == 0)
    else:
        assert torch.all(topk_ids[1] >= 0)
        assert torch.all(topk_weights[1] > 0)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="This test is skipped on non-CUDA/ROCm platform.",
)
@pytest.mark.parametrize("use_fused", [False, True])
def test_grouped_topk_skips_mask_for_rows_gathered_before_routing(
    use_fused: bool, monkeypatch
):
    """Under naive DP dispatch the router sees every rank's rows, which the
    local padding mask does not describe; route them all instead of failing
    the kernel's mask size check."""
    monkeypatch.setenv("VLLM_USE_FUSED_MOE_GROUPED_TOPK", str(int(use_fused)))
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    router = GroupedTopKRouter(
        top_k=16,
        global_num_experts=896,
        num_expert_group=1,
        topk_group=1,
        skip_padding=True,
        e_score_correction_bias=torch.randn((896,), device="cuda"),
    )
    is_padding = torch.tensor([False, True], device="cuda")
    with set_forward_context(None, VllmConfig(), is_padding=is_padding):
        _, topk_ids = router._compute_routing(
            torch.randn((4, 16), device="cuda"),
            torch.randn((4, 896), device="cuda"),
            torch.int32,
        )
    assert torch.all(topk_ids >= 0)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="This test is skipped on non-CUDA platform."
)
@pytest.mark.parametrize(
    "num_experts,num_groups,topk_group,topk",
    [(128, 1, 1, 8), (896, 1, 1, 16), (256, 8, 4, 8), (512, 8, 4, 8)],
)
@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
def test_grouped_topk_padding_changes_on_graph_replay(
    num_experts: int, num_groups: int, topk_group: int, topk: int, scoring_func: str
):
    """Every kernel family must read the current mask on each graph replay."""
    set_random_seed(0)
    logits = torch.randn((33, num_experts), device="cuda")
    bias = torch.randn((num_experts,), device="cuda")
    hidden = torch.empty((33, 0), device="cuda")
    padding = torch.zeros(33, dtype=torch.bool, device="cuda")

    def route(mask):
        return fused_grouped_topk(
            hidden,
            logits,
            topk,
            True,
            bias,
            num_groups,
            topk_group,
            scoring_func,
            2.5,
            is_padding=mask,
        )

    baseline_weights, baseline_ids = route(None)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        route(padding)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        weights, ids = route(padding)
    for pattern in (
        torch.arange(33, device="cuda") % 2 == 0,
        torch.ones_like(padding),
        torch.zeros_like(padding),
    ):
        padding.copy_(pattern)
        graph.replay()
        torch.testing.assert_close(
            weights, baseline_weights.masked_fill(pattern[:, None], 0), rtol=0, atol=0
        )
        assert torch.equal(ids, baseline_ids.masked_fill(pattern[:, None], -1))


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="This test is skipped on non-CUDA platform."
)
def test_grouped_topk_padding_opcheck():
    torch.library.opcheck(
        torch.ops._moe_C.grouped_topk,
        (
            torch.randn((4, 256), device="cuda"),
            8,
            4,
            8,
            True,
            2.5,
            torch.randn(256, device="cuda"),
            1,
            torch.tensor([False, True, False, True], device="cuda"),
        ),
    )


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="This test is skipped on non-CUDA platform."
)
@pytest.mark.parametrize("n_token", [1, 33, 64])
@pytest.mark.parametrize("n_hidden", [1024, 2048])
@pytest.mark.parametrize(
    "n_expert,topk,num_expert_group,topk_group",
    [
        (16, 2, 8, 2),
        (128, 2, 8, 2),
        (256, 8, 8, 4),
        (384, 8, 1, 1),
        (512, 22, 1, 1),
    ],
)
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("scoring_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("routed_scaling_factor", [1.0, 2.5])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bias_dtype", [torch.float32])
def test_grouped_topk(
    monkeypatch: pytest.MonkeyPatch,
    n_token: int,
    n_hidden: int,
    n_expert: int,
    topk: int,
    num_expert_group: int,
    topk_group: int,
    renormalize: bool,
    scoring_func: str,
    routed_scaling_factor: float,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype,
):
    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(custom_ops=["all", "+grouped_topk"])
    )
    get_cached_compilation_config.cache_clear()

    set_random_seed(0)
    hidden_states = torch.randn((n_token, n_hidden), dtype=input_dtype, device="cuda")
    gating_output = torch.randn((n_token, n_expert), dtype=input_dtype, device="cuda")
    e_score_correction_bias = torch.randn((n_expert,), dtype=bias_dtype, device="cuda")

    with set_current_vllm_config(vllm_config), monkeypatch.context() as m:
        m.setenv("VLLM_USE_FUSED_MOE_GROUPED_TOPK", "0")
        m.setattr(envs, "VLLM_BATCH_INVARIANT", True)
        grouped_topk = GroupedTopk(
            topk=topk,
            renormalize=renormalize,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor,
        )
        assert grouped_topk._forward_method.__name__ == "forward_cuda"
        baseline_topk_weights, baseline_topk_ids = grouped_topk(
            hidden_states=hidden_states,
            gating_output=gating_output,
            e_score_correction_bias=e_score_correction_bias,
        )

        test_topk_weights, test_topk_ids = fused_grouped_topk(
            hidden_states=hidden_states,
            gating_output=gating_output,
            topk=topk,
            renormalize=renormalize,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor,
            e_score_correction_bias=e_score_correction_bias,
        )

        torch.testing.assert_close(
            baseline_topk_weights, test_topk_weights, atol=2e-2, rtol=0
        )
        torch.testing.assert_close(baseline_topk_ids, test_topk_ids, atol=0, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="This test is skipped on non-CUDA platform."
)
def test_grouped_topk_single_group_large_batch():
    set_random_seed(0)
    logits = torch.randn((1536, 896), dtype=torch.bfloat16, device="cuda")
    bias = torch.randn((896,), dtype=torch.float32, device="cuda")

    expected_values, expected_ids = _single_group_reference(
        logits, bias, 16, scoring_func="sigmoid", renormalize=True
    )
    actual_values, actual_ids = _run_single_group_topk(
        logits, bias, 16, scoring_func="sigmoid", renormalize=True
    )

    torch.testing.assert_close(actual_ids, expected_ids)
    torch.testing.assert_close(actual_values, expected_values, atol=2e-5, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="This test is skipped on non-CUDA platform."
)
@pytest.mark.parametrize(
    "num_experts,topk,input_dtype,bias_dtype",
    [
        (512, 9, torch.bfloat16, torch.float32),
        (512, 16, torch.float16, torch.float16),
        (513, 9, torch.float32, torch.bfloat16),
        (513, 16, torch.bfloat16, torch.float32),
        (895, 9, torch.float16, torch.bfloat16),
        (896, 16, torch.float32, torch.float16),
        (897, 9, torch.bfloat16, torch.bfloat16),
        (897, 16, torch.float16, torch.float32),
        (1024, 9, torch.float32, torch.bfloat16),
        (1024, 16, torch.bfloat16, torch.float16),
    ],
)
@pytest.mark.parametrize(
    "scoring_func,renormalize,routed_scaling_factor",
    [
        ("sigmoid", True, 1.0),
        ("sigmoid", False, 2.5),
        ("softmax", True, 2.5),
        ("softmax", False, 1.0),
    ],
)
def test_grouped_topk_single_group_tiers(
    num_experts: int,
    topk: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype,
    scoring_func: str,
    renormalize: bool,
    routed_scaling_factor: float,
):
    set_random_seed(7)
    logits = torch.randn((17, num_experts), dtype=input_dtype, device="cuda")
    bias = torch.randn((num_experts,), dtype=bias_dtype, device="cuda")

    expected_values, expected_ids = _single_group_reference(
        logits,
        bias,
        topk,
        scoring_func=scoring_func,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
    )
    actual_values, actual_ids = _run_single_group_topk(
        logits,
        bias,
        topk,
        scoring_func=scoring_func,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
    )

    torch.testing.assert_close(actual_ids, expected_ids)
    torch.testing.assert_close(actual_values, expected_values, atol=2e-5, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="This test is skipped on non-CUDA platform."
)
@pytest.mark.parametrize(
    "num_experts,topk,scoring_func",
    [
        (128, 8, "sigmoid"),
        (129, 8, "sigmoid"),
        (257, 8, "sigmoid"),
        (385, 8, "sigmoid"),
        (512, 9, "sigmoid"),
        (513, 9, "sigmoid"),
        (769, 9, "sigmoid"),
        (897, 16, "sigmoid"),
        (1024, 16, "sigmoid"),
        (128, 4, "softmax"),
        (128, 5, "softmax"),
        (129, 8, "softmax"),
        (161, 8, "softmax"),
        (256, 9, "softmax"),
        (257, 8, "softmax"),
        (512, 9, "softmax"),
        (512, 17, "softmax"),
        (512, 23, "softmax"),
        (513, 8, "softmax"),
        (577, 9, "softmax"),
        (769, 9, "softmax"),
        (897, 9, "softmax"),
        (1024, 16, "softmax"),
    ],
)
def test_grouped_topk_single_group_capacity_tiers(
    num_experts: int,
    topk: int,
    scoring_func: str,
):
    set_random_seed(11)
    logits = torch.randn((3, num_experts), dtype=torch.bfloat16, device="cuda")
    bias = torch.randn((num_experts,), dtype=torch.float32, device="cuda")
    expected_values, expected_ids = _single_group_reference(
        logits,
        bias,
        topk,
        scoring_func=scoring_func,
        renormalize=True,
        routed_scaling_factor=2.5,
    )
    actual_values, actual_ids = _run_single_group_topk(
        logits,
        bias,
        topk,
        scoring_func=scoring_func,
        renormalize=True,
        routed_scaling_factor=2.5,
    )

    torch.testing.assert_close(actual_ids, expected_ids)
    torch.testing.assert_close(actual_values, expected_values, atol=2e-5, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="This test is skipped on non-CUDA platform."
)
@pytest.mark.parametrize("num_experts", [512, 896, 1024])
def test_grouped_topk_single_group_stable_ties(num_experts: int):
    logits = torch.zeros((1, num_experts), dtype=torch.bfloat16, device="cuda")
    bias = torch.zeros((num_experts,), dtype=torch.float32, device="cuda")

    actual_values, actual_ids = _run_single_group_topk(
        logits,
        bias,
        16,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=2.5,
    )

    expected_ids = torch.arange(16, dtype=torch.int32, device="cuda")[None]
    expected_values = torch.full((1, 16), 2.5 / 16, dtype=torch.float32, device="cuda")
    torch.testing.assert_close(actual_ids, expected_ids)
    torch.testing.assert_close(actual_values, expected_values, atol=2e-5, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="This test is skipped on non-CUDA platform."
)
@pytest.mark.parametrize("num_experts", [512, 896, 1024])
@pytest.mark.parametrize("num_finite", [0, 15])
@pytest.mark.parametrize("renormalize", [False, True])
def test_grouped_topk_single_group_nonfinite_scores(
    num_experts: int, num_finite: int, renormalize: bool
):
    logits = torch.full(
        (1, num_experts), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    if num_finite:
        logits[0, :num_finite] = torch.arange(
            num_finite, dtype=torch.bfloat16, device="cuda"
        )
    logits[0, num_finite] = torch.inf
    logits[0, num_finite + 1] = -torch.inf
    bias = torch.zeros((num_experts,), dtype=torch.float32, device="cuda")

    actual_values, actual_ids = _run_single_group_topk(
        logits,
        bias,
        16,
        scoring_func="sigmoid",
        renormalize=renormalize,
        routed_scaling_factor=2.5,
    )

    if num_finite == 0:
        expected_ids = torch.arange(16, dtype=torch.int32, device="cuda")[None]
        if renormalize:
            expected_values = torch.full(
                (1, 16), 1 / 16, dtype=torch.float32, device="cuda"
            )
        else:
            expected_values = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    else:
        expected_ids = torch.cat(
            (
                torch.arange(num_finite - 1, -1, -1, dtype=torch.int32, device="cuda"),
                torch.tensor([num_finite], dtype=torch.int32, device="cuda"),
            )
        )[None]
        finite_values = logits[0, :num_finite].float().sigmoid().flip(0)
        if renormalize:
            finite_values /= finite_values.sum()
        finite_values *= 2.5
        expected_values = torch.cat(
            (finite_values, torch.zeros(1, dtype=torch.float32, device="cuda"))
        )[None]

    torch.testing.assert_close(actual_ids, expected_ids)
    torch.testing.assert_close(actual_values, expected_values, atol=2e-5, rtol=0)


def _multi_group_reference(
    logits: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    topk_group: int,
    topk: int,
    *,
    scoring_func: str = "sigmoid",
    renormalize: bool = True,
    scale: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 multi-group top-k reference with stable lowest-index ties."""
    num_tokens, num_experts = logits.shape
    epg = num_experts // num_groups
    logits_f, bias_f = logits.float(), bias.float()
    scores = (
        0.5 * torch.tanh(0.5 * logits_f) + 0.5
        if scoring_func == "sigmoid"
        else torch.softmax(logits, dim=-1).float()
    )
    biased = scores + bias_f
    valid = torch.isfinite(logits_f) & torch.isfinite(bias_f) & torch.isfinite(biased)
    sel = torch.where(valid, biased, float("-inf"))
    sel = torch.where(sel == 0.0, 0.0, sel)

    group_scores = sel.view(num_tokens, num_groups, epg).topk(2, dim=-1).values.sum(-1)
    top_groups = torch.argsort(group_scores, dim=-1, descending=True, stable=True)[
        :, :topk_group
    ]
    gmask = torch.zeros(
        (num_tokens, num_groups), dtype=torch.bool, device=logits.device
    )
    emask = (
        gmask.scatter_(1, top_groups, True)
        .unsqueeze(-1)
        .expand(-1, -1, epg)
        .reshape(num_tokens, -1)
    )
    out_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device=logits.device)
    out_vals = torch.empty(
        (num_tokens, topk), dtype=torch.float32, device=logits.device
    )
    for t in range(num_tokens):
        active = torch.nonzero(emask[t], as_tuple=False).squeeze(-1)
        picked = active[
            torch.argsort(sel[t, active], descending=True, stable=True)[:topk]
        ]
        pvalid = valid[t, picked]
        if not pvalid.any():
            vals = torch.full(
                (topk,), 1.0 / topk if renormalize else 0.0, device=logits.device
            )
        else:
            vals = torch.where(pvalid, scores[t, picked], 0.0)
            if renormalize:
                vals = vals / (vals.sum() + 1e-20)
            vals = vals * scale
        out_ids[t], out_vals[t] = picked.to(torch.int32), vals
    return out_vals, out_ids


def _assert_multi_group_matches(
    logits: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int = 8,
    topk_group: int = 4,
    topk: int = 8,
    *,
    scoring_func: str = "sigmoid",
    renormalize: bool = True,
) -> None:
    expected_vals, expected_ids = _multi_group_reference(
        logits,
        bias,
        num_groups,
        topk_group,
        topk,
        scoring_func=scoring_func,
        renormalize=renormalize,
    )
    actual_vals, actual_ids = fused_grouped_topk(
        hidden_states=torch.empty(
            (logits.shape[0], 0), dtype=logits.dtype, device=logits.device
        ),
        gating_output=logits,
        topk=topk,
        renormalize=renormalize,
        e_score_correction_bias=bias,
        num_expert_group=num_groups,
        topk_group=topk_group,
        scoring_func=scoring_func,
        routed_scaling_factor=2.5,
    )
    assert torch.equal(actual_ids, expected_ids)
    torch.testing.assert_close(actual_vals, expected_vals, atol=2e-5, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="This test is skipped on non-CUDA platform."
)
@pytest.mark.parametrize(
    "num_experts,num_groups,topk_group,topk",
    [
        # Covers all 5 multi_group_topk (NumGroups, EPT) template arms plus
        # epg=2, non-pow2 epg=20, and 512-expert shapes.
        (16, 8, 2, 2),
        (160, 8, 3, 6),
        (256, 8, 4, 8),
        (512, 8, 4, 8),
        (256, 4, 2, 8),
        (256, 16, 4, 8),
        (512, 16, 4, 8),
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 129])
@pytest.mark.parametrize(
    "scoring_func,input_dtype",
    [("sigmoid", torch.bfloat16), ("softmax", torch.float32)],
)
def test_grouped_topk_multi_group_all_arms(
    num_experts, num_groups, topk_group, topk, num_tokens, scoring_func, input_dtype
):
    set_random_seed(13)
    logits = torch.randn((num_tokens, num_experts), dtype=input_dtype, device="cuda")
    bias = torch.randn((num_experts,), dtype=torch.float32, device="cuda")
    _assert_multi_group_matches(
        logits, bias, num_groups, topk_group, topk, scoring_func=scoring_func
    )


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="This test is skipped on non-CUDA platform."
)
def test_grouped_topk_multi_group_precision_and_alignment():
    """Verify E=512 BF16+FP32 bias precision, empty batch, and unaligned inputs."""
    logits = torch.ones((8, 512), dtype=torch.bfloat16, device="cuda")
    bias = torch.arange(512, dtype=torch.float32, device="cuda") * 1e-3
    _assert_multi_group_matches(logits, bias)
    empty_vals, empty_ids = fused_grouped_topk(
        torch.empty((0, 0), dtype=torch.bfloat16, device="cuda"),
        logits[:0],
        8,
        True,
        bias,
        8,
        4,
        "sigmoid",
        2.5,
    )
    assert empty_vals.shape == (0, 8) and empty_ids.shape == (0, 8)

    set_random_seed(19)
    for num_experts, dtype in ((256, torch.bfloat16), (512, torch.float32)):
        s_raw = torch.randn((4 * num_experts + 1,), dtype=dtype, device="cuda")
        b_raw = torch.randn((num_experts + 1,), dtype=torch.float32, device="cuda")
        for unalign_s, unalign_b in ((True, False), (False, True), (True, True)):
            s = (s_raw[1:] if unalign_s else s_raw[:-1]).view(4, num_experts)
            b = b_raw[1:] if unalign_b else b_raw[:-1]
            assert (not unalign_s or s.data_ptr() % 16 != 0) and (
                not unalign_b or b.data_ptr() % 16 != 0
            )
            _assert_multi_group_matches(s, b)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="This test is skipped on non-CUDA platform."
)
@pytest.mark.parametrize("num_experts", [160, 256, 512])
@pytest.mark.parametrize("renormalize", [False, True])
def test_grouped_topk_multi_group_ties_negzero_nonfinite(
    num_experts: int, renormalize: bool
):
    """Verify exact ties, -0.0f normalization, and all-NaN / +/-Inf handling."""
    logits = torch.zeros((4, num_experts), dtype=torch.float32, device="cuda")
    logits[1].fill_(-0.0)
    logits[1, 1::2] = 0.0
    logits[2].fill_(float("nan"))
    logits[2, :2] = torch.tensor([float("inf"), float("-inf")], device="cuda")
    logits[3].fill_(float("nan"))
    logits[3, :7] = torch.tensor(
        [0.5, 2.0, -1.0, 2.0, 0.0, float("inf"), float("-inf")], device="cuda"
    )
    bias = torch.zeros((num_experts,), dtype=torch.float32, device="cuda")
    _assert_multi_group_matches(logits, bias, renormalize=renormalize)
