# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 naive DP dispatch for ROCm AITER MoE
(VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH).

The CPU tests mock the collective and the AITER quantization; the GPU test
checks on gfx950 that quantizing each rank's rows before the gather gives the
bytes of quantizing the gathered rows.
"""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe
from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep
from vllm.platforms import current_platform

HIDDEN = 512
TOPK = 4
NUM_RANKS = 2


def _fake_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic stand-in for AITER's per-1x32 MXFP4 quantization."""
    m, k = x.shape
    q = (x.float().abs() * 7).to(torch.uint8)[:, : k // 2].contiguous()
    s = torch.arange(m * (k // 32), dtype=torch.int32).remainder(251)
    s = s.to(torch.uint8).view(m, k // 32)
    return q.view(torch.float4_e2m1fn_x2), s.view(torch.float8_e8m0fnu)


def _gather(hidden, weights, ids, extra_tensors=None, **kwargs):
    out = tuple(torch.cat([t] * NUM_RANKS) for t in (hidden, weights, ids))
    if extra_tensors is None:
        return out
    return (*out, [torch.cat([t] * NUM_RANKS) for t in extra_tensors])


def _run_prepare(num_tokens: int | None, enabled: bool = True, **prepare_kwargs):
    m = 3
    a1 = torch.randn(m, HIDDEN, dtype=torch.bfloat16)
    weights = torch.rand(m, TOPK)
    ids = torch.randint(0, 16, (m, TOPK), dtype=torch.int32)
    ep_group = MagicMock()
    ep_group.dispatch.side_effect = _gather
    # The fields the non-FP4 path reads; quant_dtype=None leaves activations BF16.
    quant_config = SimpleNamespace(
        use_mxfp4_w4a4=prepare_kwargs.pop("use_mxfp4_w4a4", True),
        use_nvfp4_w4a4=False,
        a1_scale=None,
        a1_gscale=None,
        quant_dtype=None,
        per_act_token_quant=False,
        block_shape=None,
        mx_alignment=None,
    )
    pf = naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular()
    pf.mxfp4_dispatch = prepare_kwargs.pop("aiter_experts", True)
    if prepare_kwargs.pop("lora", False):
        mapping = torch.zeros(8, dtype=torch.int32)
        meta = SimpleNamespace(token_lora_mapping=mapping)
        pf.set_lora_context(
            SimpleNamespace(punica_wrapper=SimpleNamespace(token_mapping_meta=meta))
        )
    with ExitStack() as stack:
        for target, attr, value in (
            (naive_dp_ep, "get_ep_group", lambda: ep_group),
            (naive_dp_ep, "_num_dispatched_tokens", lambda: num_tokens),
            (naive_dp_ep, "current_platform", SimpleNamespace(is_rocm=lambda: True)),
            (rocm_aiter_moe, "quantize_mxfp4_for_dispatch", _fake_quant),
        ):
            stack.enter_context(patch.object(target, attr, value))
        stack.enter_context(
            patch.object(
                rocm_aiter_moe.rocm_aiter_ops,
                "is_fused_moe_fp4_dispatch_enabled",
                return_value=enabled,
            )
        )
        result = pf.prepare(
            a1,
            weights,
            ids,
            num_experts=16,
            expert_map=None,
            apply_router_weight_on_input=False,
            quant_config=quant_config,
            defer_input_quant=prepare_kwargs.pop("defer_input_quant", True),
        )
    return a1, weights, ids, ep_group, result


def test_mxfp4_dispatch_gathers_packed_values_and_scales():
    a1, weights, ids, ep_group, result = _run_prepare(num_tokens=512)
    a1q, a1q_scale, _, out_ids, out_weights = result

    (sent, *_), kwargs = ep_group.dispatch.call_args
    assert sent.dtype == torch.bfloat16 and sent.shape == (3, HIDDEN // 4)
    (sent_scale,) = kwargs["extra_tensors"]
    assert sent_scale.dtype == torch.bfloat16
    assert sent_scale.shape == (3, HIDDEN // 64)

    q, s = _fake_quant(a1)
    assert a1q.dtype == torch.float4_e2m1fn_x2
    assert a1q.shape == (3 * NUM_RANKS, HIDDEN // 2)
    assert torch.equal(a1q.view(torch.uint8), torch.cat([q.view(torch.uint8)] * 2))
    assert a1q_scale.dtype == torch.float8_e8m0fnu
    assert torch.equal(
        a1q_scale.view(torch.uint8), torch.cat([s.view(torch.uint8)] * 2)
    )
    torch.testing.assert_close(out_ids, torch.cat([ids, ids]))
    torch.testing.assert_close(out_weights, torch.cat([weights, weights]))


@pytest.mark.parametrize(
    "num_tokens, kwargs",
    [
        (128, {}),  # AITER's block_m 16 kernels read BF16
        (4096, {}),
        (None, {}),  # no DP metadata
        (512, {"enabled": False}),
        (512, {"defer_input_quant": False}),
        (512, {"use_mxfp4_w4a4": False}),
        (512, {"lora": True}),
        (512, {"aiter_experts": False}),  # other experts quantize BF16 rows
    ],
)
def test_mxfp4_dispatch_falls_back_to_bf16(num_tokens, kwargs):
    a1, _, _, ep_group, result = _run_prepare(num_tokens, **kwargs)
    (sent, *_), _ = ep_group.dispatch.call_args
    assert sent is a1
    assert result[0].dtype == torch.bfloat16
    assert result[1] is None


@pytest.mark.parametrize("allowed", [True, False])
@pytest.mark.parametrize("aiter", [True, False])
def test_modular_kernel_enables_mxfp4_dispatch_for_aiter_experts_only(aiter, allowed):
    """Only AITER's fused MoE takes the MXFP4 dispatch's pre-quantized rows,
    and only for models that allow it."""
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk

    pf = naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular()
    experts = MagicMock(
        spec=rocm_aiter_moe.AiterExperts if aiter else mk.FusedMoEExpertsModular
    )
    experts.moe_config = SimpleNamespace(
        moe_parallel_config=None, allow_mxfp4_dispatch=allowed
    )
    rocm = SimpleNamespace(is_rocm=lambda: True, is_cuda=lambda: False)
    with patch.object(mk, "current_platform", rocm):
        mk.FusedMoEKernelModularImpl(pf, experts)
    assert pf.mxfp4_dispatch is (aiter and allowed)


@pytest.mark.parametrize(
    "num_tokens, hidden, expected",
    [
        (128, 6144, False),
        (129, 6144, True),
        (2048, 6144, True),
        (2049, 6144, False),
        (512, 6176, False),  # K / 32 scale bytes not BF16-viewable
    ],
)
def test_use_mxfp4_dispatch_window(num_tokens, hidden, expected):
    with patch.object(
        rocm_aiter_moe.rocm_aiter_ops,
        "is_fused_moe_fp4_dispatch_enabled",
        return_value=True,
    ):
        assert rocm_aiter_moe.use_mxfp4_dispatch(num_tokens, hidden) is expected


def test_num_dispatched_tokens_without_forward_context():
    with patch.object(naive_dp_ep, "is_forward_context_available", return_value=False):
        assert naive_dp_ep._num_dispatched_tokens() is None
    context = SimpleNamespace(dp_metadata=SimpleNamespace(local_sizes=[100, 60, 3]))
    with (
        patch.object(naive_dp_ep, "is_forward_context_available", return_value=True),
        patch.object(naive_dp_ep, "get_forward_context", return_value=context),
    ):
        assert naive_dp_ep._num_dispatched_tokens() == 163


@pytest.mark.parametrize("allowed", [True, False])
@pytest.mark.parametrize("enabled", [True, False])
def test_workspace_output_width_with_packed_input(enabled, allowed):
    experts = SimpleNamespace(
        moe_config=SimpleNamespace(
            use_mori_epv1_kernels=False,
            hidden_dim=6144,
            allow_mxfp4_dispatch=allowed,
        ),
        quant_config=SimpleNamespace(use_mxfp4_w4a4=True),
    )

    def output(k: int) -> tuple[int, ...]:
        return rocm_aiter_moe.AiterExperts.workspace_shapes(
            experts, 256, 1024, k, 9, 257, 257, None, None
        )[2]

    with patch.object(
        rocm_aiter_moe.rocm_aiter_ops,
        "is_fused_moe_fp4_dispatch_enabled",
        return_value=enabled,
    ):
        assert output(6144) == (256, 6144)
        packed = enabled and allowed
        assert output(3072) == ((256, 6144) if packed else (256, 3072))
        experts.quant_config.use_mxfp4_w4a4 = False
        assert output(3072) == (256, 3072)


def _on_gfx950_with_aiter() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm._aiter_ops import IS_AITER_FOUND
    from vllm.platforms.rocm import on_gfx950

    return IS_AITER_FOUND and on_gfx950()


@pytest.mark.skipif(not _on_gfx950_with_aiter(), reason="needs gfx950 and AITER")
@pytest.mark.parametrize("rows", [[1, 7, 64, 3], [64, 64, 64, 64], [300, 1, 5, 211]])
@pytest.mark.parametrize("hidden", [2048, 6144, 7168])
@torch.inference_mode()
def test_quantize_before_gather_matches_after(rows, hidden):
    torch.manual_seed(0)
    parts = [
        torch.randn(m, hidden, dtype=torch.bfloat16, device="cuda") * 3 for m in rows
    ]
    gathered_q, gathered_s = rocm_aiter_moe.quantize_mxfp4_for_dispatch(
        torch.cat(parts)
    )
    assert gathered_q.dtype == torch.float4_e2m1fn_x2
    assert gathered_s.shape == (sum(rows), hidden // 32)

    per_rank = [rocm_aiter_moe.quantize_mxfp4_for_dispatch(p) for p in parts]
    # What the all-gather moves and the prepare views back.
    q = torch.cat([q.view(torch.bfloat16) for q, _ in per_rank])
    s = torch.cat([s.view(torch.bfloat16) for _, s in per_rank])
    assert torch.equal(
        q.view(gathered_q.dtype).view(torch.uint8), gathered_q.view(torch.uint8)
    )
    assert torch.equal(
        s.view(gathered_s.dtype).view(torch.uint8), gathered_s.view(torch.uint8)
    )


@pytest.mark.skipif(not _on_gfx950_with_aiter(), reason="needs gfx950 and AITER")
# 160 is below AITER's fused quant + sort cut-over for topk 9 (227 rows), 256 and
# 512 above it; all three are in the MXFP4 dispatch window.
@pytest.mark.parametrize("num_tokens", [160, 256, 512])
@pytest.mark.parametrize("block_m", [32, 64, 128])
@torch.inference_mode()
def test_pre_quantized_values_match_aiter_quant(num_tokens, block_m):
    """The MXFP4 values the dispatch sends are the bytes AITER's fused MoE
    computes from the BF16 input itself (`fused_dynamic_mxfp4_quant_moe_sort`,
    stage 1), on both sides of its fused / split cut-over."""
    from aiter.fused_moe import fused_dynamic_mxfp4_quant_moe_sort, moe_sorting

    num_experts, topk, hidden = 257, 9, 6144
    torch.manual_seed(num_tokens)
    x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device="cuda") * 3
    ids = torch.stack(
        [torch.randperm(num_experts, device="cuda")[:topk] for _ in range(num_tokens)]
    ).to(torch.int32)
    weights = torch.rand(num_tokens, topk, device="cuda")
    sorted_ids, _, _, num_valid_ids, _ = moe_sorting(
        ids, weights, num_experts, hidden, torch.bfloat16, block_m
    )
    aiter_q, _ = fused_dynamic_mxfp4_quant_moe_sort(
        x,
        sorted_ids=sorted_ids,
        num_valid_ids=num_valid_ids,
        token_num=num_tokens,
        topk=topk,
        block_size=block_m,
    )
    q, _ = rocm_aiter_moe.quantize_mxfp4_for_dispatch(x)
    assert torch.equal(q.view(torch.uint8), aiter_q.view(torch.uint8))


@pytest.mark.skipif(not _on_gfx950_with_aiter(), reason="needs gfx950 and AITER")
@pytest.mark.parametrize("num_tokens", [160, 256, 512])
@torch.inference_mode()
def test_fused_experts_same_output_for_pre_quantized_input(
    num_tokens, monkeypatch: pytest.MonkeyPatch
):
    """AITER's MXFP4 W4A4 fused MoE gives the same output for BF16 input, which
    it quantizes itself, and for the MXFP4 values and scales the dispatch sends
    (`quantize_mxfp4_for_dispatch`). The fused MoE is not bit-reproducible (its
    accumulation order varies from run to run, about one BF16 ulp), so the
    pre-quantized run is held to the spread of two BF16 runs."""
    from aiter.ops.triton.quant import dynamic_mxfp4_quant

    import vllm.distributed.parallel_state as ps
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_gpt_oss_weight_to_mxfp4_moe_kernel_format,
        make_mxfp4_moe_quant_config,
    )

    monkeypatch.setattr(ps, "_TP", SimpleNamespace(world_size=1))
    monkeypatch.setattr(rocm_aiter_moe.rocm_aiter_ops, "_AITER_ENABLED", True)
    backend = Mxfp4MoeBackend.AITER_MXFP4_MXFP4
    # GLM-5.2's routing: 256 routed experts plus the fused shared expert, top 8 + 1.
    num_experts, topk, hidden, inter = 257, 9, 6144, 512
    dtype, device = torch.bfloat16, "cuda"

    torch.manual_seed(0)
    w13_q, w13_s = dynamic_mxfp4_quant(
        torch.randn(num_experts * 2 * inter, hidden, dtype=dtype, device=device) / 8
    )
    w2_q, w2_s = dynamic_mxfp4_quant(
        torch.randn(num_experts * hidden, inter, dtype=dtype, device=device) / 8
    )
    w13_q, w2_q, w13_s, w2_s, _, _ = convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
        mxfp4_backend=backend,
        layer=SimpleNamespace(w13_input_scale=None, w2_input_scale=None),
        w13_weight=w13_q.view(num_experts, 2 * inter, -1),
        w2_weight=w2_q.view(num_experts, hidden, -1),
        w13_weight_scale=w13_s.view(num_experts, 2 * inter, -1),
        w2_weight_scale=w2_s.view(num_experts, hidden, -1),
        w13_bias=None,
        w2_bias=None,
    )
    quant_config = make_mxfp4_moe_quant_config(
        mxfp4_backend=backend, w1_scale=w13_s, w2_scale=w2_s
    )
    assert quant_config is not None and quant_config.use_mxfp4_w4a4
    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden,
        intermediate_size=inter,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=dtype,
        device=device,
        routing_method=RoutingMethodType.Renormalize,
    )

    x = torch.randn(num_tokens, hidden, dtype=dtype, device=device) * 3
    scores = torch.randn(num_tokens, num_experts - 1, device=device)
    topk_weights, topk_ids = torch.topk(scores.softmax(-1), topk - 1, dim=-1)
    shared = torch.full((num_tokens, 1), num_experts - 1, device=device)
    topk_ids = torch.cat([topk_ids, shared], dim=1).to(torch.int32)
    topk_weights = torch.cat(
        [topk_weights, torch.ones(num_tokens, 1, device=device)], dim=1
    )

    def run(hidden_states, a1q_scale):
        return rocm_aiter_moe.rocm_aiter_fused_experts(
            hidden_states=hidden_states,
            w1=w13_q,
            w2=w2_q,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            moe_config=moe_config,
            quant_type=rocm_aiter_moe.AiterMxfp4Experts._AITER_QUANT_TYPE,
            quant_config=quant_config,
            a1q_scale=a1q_scale,
            output_dtype=dtype,
        ).float()

    def rel_l2(a, b):
        return ((a - b).norm() / b.norm()).item()

    from_bf16 = run(x, None)
    q, scale = rocm_aiter_moe.quantize_mxfp4_for_dispatch(x)
    from_fp4 = run(q, scale)
    spread = rel_l2(run(x, None), from_bf16)
    assert from_bf16.abs().sum() > 0
    # The run-to-run spread is about 1e-3; a wrong value or scale moves the
    # output by orders of magnitude more.
    assert rel_l2(from_fp4, from_bf16) <= max(2 * spread, 5e-3)
