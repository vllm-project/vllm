# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 naive DP dispatch for ROCm AITER MoE
(VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH), for MXFP4 W4A4 experts and the
DeepSeek-V4.1 a4w4 override.

The prepare tests mock the collective and the AITER quantization; the GPU
tests check on gfx950 that quantizing each rank's rows before the gather gives
the bytes of quantizing the gathered rows, and that AITER's DeepSeek-V4.1 a4w4
experts take those rows as is.
"""

from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.config import (
    mxfp4_w4a16_moe_quant_config,
    ocp_mx_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe
from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm AITER MoE only"
)

HIDDEN = 512
TOPK = 4
NUM_RANKS = 2
DSV4_A4W4_TOKENS = rocm_aiter_moe._DSV4_A4W4_DISPATCH_TOKENS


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


def _run_prepare(num_tokens: int, window: tuple[int, int] | None):
    """prepare() of 3 local rows when `num_tokens` rows are gathered, for
    experts taking MXFP4 rows in `window`."""
    m = 3
    a1 = torch.randn(m, HIDDEN, dtype=torch.bfloat16)
    weights = torch.rand(m, TOPK)
    ids = torch.randint(0, 16, (m, TOPK), dtype=torch.int32)
    ep_group = MagicMock()
    ep_group.dispatch.side_effect = _gather
    pf = naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular()
    pf.mxfp4_dispatch_tokens = window
    with ExitStack() as stack:
        for target, attr, value in (
            (naive_dp_ep, "get_ep_group", lambda: ep_group),
            (naive_dp_ep, "_num_dispatched_tokens", lambda: num_tokens),
            (rocm_aiter_moe, "quantize_mxfp4_for_dispatch", _fake_quant),
        ):
            stack.enter_context(patch.object(target, attr, value))
        stack.enter_context(
            patch.object(
                rocm_aiter_moe.rocm_aiter_ops,
                "is_fused_moe_fp4_dispatch_enabled",
                return_value=True,
            )
        )
        result = pf.prepare(
            a1,
            weights,
            ids,
            num_experts=16,
            expert_map=None,
            apply_router_weight_on_input=False,
            quant_config=mxfp4_w4a16_moe_quant_config(w1_scale=None, w2_scale=None),
            defer_input_quant=True,
        )
    return a1, ep_group, result


def test_mxfp4_dispatch_gathers_packed_values_and_scales():
    """Just above the DeepSeek-V4.1 a4w4 cut-over, the all-gather moves packed
    MXFP4 values and e8m0 scales, which prepare() returns as such."""
    a1, ep_group, result = _run_prepare(DSV4_A4W4_TOKENS[0] + 1, DSV4_A4W4_TOKENS)
    a1q, a1q_scale = result[:2]

    (sent, *_), kwargs = ep_group.dispatch.call_args
    assert sent.dtype == torch.bfloat16 and sent.shape == (3, HIDDEN // 4)
    (sent_scale,) = kwargs["extra_tensors"]
    assert sent_scale.shape == (3, HIDDEN // 64)

    q, s = _fake_quant(a1)
    assert a1q.dtype == torch.float4_e2m1fn_x2
    assert torch.equal(a1q.view(torch.uint8), torch.cat([q.view(torch.uint8)] * 2))
    assert a1q_scale.dtype == torch.float8_e8m0fnu
    assert torch.equal(
        a1q_scale.view(torch.uint8), torch.cat([s.view(torch.uint8)] * 2)
    )


@pytest.mark.parametrize(
    "window",
    [
        DSV4_A4W4_TOKENS,  # AITER's block_m 16 kernels read BF16 up to 512 rows
        None,  # experts that do not take MXFP4 rows
    ],
)
def test_mxfp4_dispatch_falls_back_to_bf16(window):
    a1, ep_group, result = _run_prepare(DSV4_A4W4_TOKENS[0], window)
    (sent, *_), _ = ep_group.dispatch.call_args
    assert sent is a1
    assert result[0].dtype == torch.bfloat16 and result[1] is None


def _dsv4_a4w4(moe_config):
    moe_config.use_mxfp4_w4a4_dsv4 = True
    return moe_config


def _moe(num_experts, topk, hidden, intermediate, **kwargs):
    return make_dummy_moe_config(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden,
        intermediate_size=intermediate,
        **kwargs,
    )


W4A16 = mxfp4_w4a16_moe_quant_config(w1_scale=None, w2_scale=None)


@pytest.mark.parametrize(
    "make_configs, window",
    [
        (
            lambda: (
                ocp_mx_moe_quant_config("mxfp4", None, None, weight_dtype="mxfp4"),
                _moe(256, 8, 6144, 2048),
            ),
            rocm_aiter_moe._MXFP4_W4A4_DISPATCH_TOKENS,
        ),
        # DeepSeek-V4.1 target and DSpark draft MoE, tuned in AITER.
        (lambda: (W4A16, _dsv4_a4w4(_moe(384, 6, 5120, 1152))), DSV4_A4W4_TOKENS),
        (lambda: (W4A16, _dsv4_a4w4(_moe(128, 3, 5120, 1152))), DSV4_A4W4_TOKENS),
        # Untuned split (expert parallel): AITER's heuristics, BF16 dispatch.
        (
            lambda: (
                W4A16,
                _dsv4_a4w4(_moe(384, 6, 5120, 2304, num_local_experts=192)),
            ),
            None,
        ),
        # W4A16 without the a4w4 override computes with BF16 or MXFP8.
        (lambda: (W4A16, _moe(384, 6, 5120, 1152)), None),
    ],
    ids=["w4a4", "dsv41-target", "dsv41-draft", "dsv41-untuned", "w4a16"],
)
def test_naive_dp_dispatch_takes_window_of_its_experts(make_configs, window):
    """The modular kernel hands the naive DP dispatch the token window of
    AITER experts that take pre-quantized MXFP4 rows, else None."""
    quant_config, moe_config = make_configs()
    pf = naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular()
    experts = rocm_aiter_moe.AiterMxfp4Experts(moe_config, quant_config)
    mk.FusedMoEKernelModularImpl(pf, experts)
    assert pf.mxfp4_dispatch_tokens == window


@pytest.mark.parametrize("a4w4", [True, False])
def test_workspace_output_width_with_packed_input(a4w4):
    """Experts that quantize to MXFP4 size their output for the hidden size
    when handed packed rows (K = hidden / 2)."""
    moe_config = _moe(384, 6, 5120, 1152)
    if a4w4:
        _dsv4_a4w4(moe_config)
    experts = rocm_aiter_moe.AiterMxfp4Experts(moe_config, W4A16)

    def output(k: int) -> tuple[int, ...]:
        return experts.workspace_shapes(256, 1152, k, 6, 384, 384, None, None)[2]

    assert output(5120) == (256, 5120)
    assert output(2560) == ((256, 5120) if a4w4 else (256, 2560))


def _on_gfx950_with_aiter() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm._aiter_ops import IS_AITER_FOUND
    from vllm.platforms.rocm import on_gfx950

    return IS_AITER_FOUND and on_gfx950()


@pytest.mark.skipif(not _on_gfx950_with_aiter(), reason="needs gfx950 and AITER")
@pytest.mark.parametrize("hidden", [2048, 5120, 6144, 7168])
@torch.inference_mode()
def test_quantize_before_gather_matches_after(hidden):
    rows = [300, 1, 5, 211]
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


@pytest.fixture
def aiter_moe_env(monkeypatch):
    """Enable AITER MoE; rocm_aiter_ops caches the env on the class."""
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "0")
    rocm_aiter_ops.refresh_env_variables()
    yield
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


def _dsv41_a4w4_experts(num_experts: int, topk: int, hidden: int, intermediate: int):
    """Random MXFP4 experts in the layout DeepSeek-V4.1's a4w4 override loads
    (SEPARATED gate/up), with the configs `AiterMxfp4Experts` would hold."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        convert_weight_to_mxfp4_moe_kernel_format,
    )

    def weight(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Any E2M1 codes; e8m0 scales 2^-6..2^-4 keep the outputs finite.
        w = torch.randint(0, 256, (num_experts, rows, cols // 2), dtype=torch.uint8)
        s = torch.randint(121, 124, (num_experts, rows, cols // 32), dtype=torch.uint8)
        return w.cuda(), s.cuda()

    w13, w13_scale = weight(2 * intermediate, hidden)
    w2, w2_scale = weight(hidden, intermediate)
    w13, w2, w13_scale, w2_scale, _, _ = convert_weight_to_mxfp4_moe_kernel_format(
        mxfp4_backend=Mxfp4MoeBackend.AITER,
        layer=torch.nn.Module(),
        w13_weight=w13,
        w2_weight=w2,
        w13_weight_scale=w13_scale,
        w2_weight_scale=w2_scale,
        activation=MoEActivation.SILU,
        use_separated_a4w4=True,
    )
    moe_config = make_dummy_moe_config(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden,
        intermediate_size=intermediate,
    )
    moe_config.use_mxfp4_w4a4_dsv4 = True
    quant_config = mxfp4_w4a16_moe_quant_config(w1_scale=w13_scale, w2_scale=w2_scale)
    return w13, w2, moe_config, quant_config


@pytest.mark.skipif(not _on_gfx950_with_aiter(), reason="needs gfx950 and AITER")
@pytest.mark.parametrize("num_experts, topk", [(384, 6), (128, 3)])
@pytest.mark.parametrize("num_tokens", [513, 16384])
@torch.inference_mode()
def test_dsv41_a4w4_experts_take_prequantized_rows(
    aiter_moe_env, num_experts, topk, num_tokens
):
    """In the DeepSeek-V4.1 window, AITER's a4w4 experts (the tuned target and
    DSpark draft shapes) take the dispatch's MXFP4 rows without quantizing them
    again, and compute what they compute from the BF16 rows."""
    import aiter.fused_moe as aiter_fused_moe

    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterQuantType,
        mxfp4_w4a16_extra_kwargs,
        rocm_aiter_fused_experts,
    )

    if not rocm_aiter_moe.rocm_aiter_ops.fused_moe_supports_quant_dtype_a():
        pytest.skip("AITER build without fused_moe(quant_dtype_a=...)")
    torch.manual_seed(0)
    hidden, intermediate = 5120, 1152
    w13, w2, moe_config, quant_config = _dsv41_a4w4_experts(
        num_experts, topk, hidden, intermediate
    )
    window = rocm_aiter_moe.mxfp4_dispatch_token_window(quant_config, moe_config)
    assert window == DSV4_A4W4_TOKENS
    assert window[0] < num_tokens <= window[1]

    hidden_states = torch.randn(num_tokens, hidden, dtype=torch.bfloat16).cuda()
    topk_weights = torch.rand(num_tokens, topk).cuda()
    topk_ids = torch.stack(
        [torch.randperm(num_experts)[:topk] for _ in range(num_tokens)]
    ).to(device="cuda", dtype=torch.int32)

    def run(
        x: torch.Tensor, x_scale: torch.Tensor | None
    ) -> tuple[torch.Tensor, list[int]]:
        """Output and the widths of the rows AITER quantized to MXFP4."""
        quantized_widths: list[int] = []
        quant = aiter_fused_moe.fused_dynamic_mxfp4_quant_moe_sort

        def spy(a, *args, **kwargs):
            quantized_widths.append(a.shape[-1])
            return quant(a, *args, **kwargs)

        with patch.object(aiter_fused_moe, "fused_dynamic_mxfp4_quant_moe_sort", spy):
            out = rocm_aiter_fused_experts(
                hidden_states=x,
                w1=w13,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                moe_config=moe_config,
                quant_type=AiterQuantType.BLOCK_1X32,
                quant_config=quant_config,
                a1q_scale=x_scale,
                output_dtype=torch.bfloat16,
                **mxfp4_w4a16_extra_kwargs(quant_config, moe_config),
            )
        torch.accelerator.synchronize()
        return out, quantized_widths

    ref, ref_widths = run(hidden_states, None)
    q, scale = rocm_aiter_moe.quantize_mxfp4_for_dispatch(hidden_states)
    out, widths = run(q, scale)

    # From BF16 rows AITER quantizes the hidden states (and the GEMM2 input);
    # from the dispatched MXFP4 rows only the GEMM2 input.
    assert hidden in ref_widths
    assert hidden not in widths
    assert out.shape == ref.shape == (num_tokens, hidden)
    assert torch.isfinite(ref).all()
    # Same GEMM1 input bytes; GEMM2 accumulates with atomics, so the two runs
    # differ only by summation order.
    diff = (out.float() - ref.float()).norm() / ref.float().norm()
    assert diff < 5e-3, diff
