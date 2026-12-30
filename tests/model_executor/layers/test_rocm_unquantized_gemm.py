# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock

import pytest
import torch

from vllm.platforms import current_platform

if current_platform.is_cuda():
    pytest.skip(
        "ROCm skinny GEMM tests are not supported on CUDA.",
        allow_module_level=True,
    )

from vllm.model_executor.kernels.linear import gfx1201_prefill_gemm
from vllm.model_executor.layers import utils


def _on_gfx11() -> bool:
    """gfx11 check that is safe to evaluate at collection time on any platform."""
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx11

    return on_gfx11()


def _on_gfx1201() -> bool:
    """gfx1201 check that is safe to evaluate at collection time on any platform."""
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx1201

    return on_gfx1201()


@pytest.mark.parametrize("m", [1, 128])
def test_rocm_unquantized_gemm_gfx1x_wvsplitk_path(monkeypatch, m):
    x = torch.randn(1, 64, dtype=torch.float16)
    weight = torch.randn(m, 64, dtype=torch.float16)

    monkeypatch.setattr(utils, "use_aiter_triton_gemm", lambda *args: False)
    monkeypatch.setattr(utils.envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1x", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx9", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1250", lambda: False)
    monkeypatch.setattr(utils, "num_compute_units", lambda: 120)

    wvsplitk_mock = MagicMock(side_effect=lambda w, x_view, _, __: x_view @ w.t())
    monkeypatch.setattr(utils.ops, "wvSplitK", wvsplitk_mock)
    llmm1_mock = MagicMock(side_effect=lambda w, x_view, _: x_view @ w.t())
    monkeypatch.setattr(utils.ops, "LLMM1", llmm1_mock)

    out = utils.rocm_unquantized_gemm_impl(x, weight, None)
    ref = torch.nn.functional.linear(x, weight, None)

    wvsplitk_mock.assert_called_once()
    llmm1_mock.assert_not_called()
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm-only kernel test")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n", range(1, 6))
def test_rocm_unquantized_gemm_single_output_real_kernel(dtype, n):
    torch.manual_seed(0)
    x = torch.randn(n, 2048, device="cuda", dtype=dtype)
    weight = torch.randn(1, 2048, device="cuda", dtype=dtype)

    out = utils.rocm_unquantized_gemm_impl(x, weight, None)
    ref = torch.nn.functional.linear(x, weight, None)

    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


def test_rocm_unquantized_gemm_makes_skinny_activation_contiguous(monkeypatch):
    x = torch.randn(64, 4, dtype=torch.float16).t()
    weight = torch.randn(128, 64, dtype=torch.float16)
    assert x.shape == (4, 64)
    assert x.stride() == (1, 4)

    monkeypatch.setattr(utils, "use_aiter_triton_gemm", lambda *args: False)
    monkeypatch.setattr(utils.envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1x", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx9", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1250", lambda: False)
    monkeypatch.setattr(utils, "num_compute_units", lambda: 120)

    wvsplitk_mock = MagicMock(side_effect=lambda w, x_view, _, __: x_view @ w.t())
    monkeypatch.setattr(utils.ops, "wvSplitK", wvsplitk_mock)

    out = utils.rocm_unquantized_gemm_impl(x, weight, None)
    ref = torch.nn.functional.linear(x, weight, None)

    wvsplitk_mock.assert_called_once()
    x_view = wvsplitk_mock.call_args.args[1]
    assert x_view.is_contiguous()
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


def test_rocm_unquantized_gemm_makes_llmm1_activation_contiguous(monkeypatch):
    x = torch.randn(1, 128, dtype=torch.float16)[:, ::2]
    weight = torch.randn(4, 64, dtype=torch.float16)
    assert x.shape == (1, 64)
    assert x.stride() == (128, 2)

    monkeypatch.setattr(utils, "use_aiter_triton_gemm", lambda *args: False)
    monkeypatch.setattr(utils.envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1x", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx9", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1250", lambda: False)
    monkeypatch.setattr(utils, "num_compute_units", lambda: 120)

    llmm1_mock = MagicMock(side_effect=lambda w, x_view, _: x_view @ w.t())
    monkeypatch.setattr(utils.ops, "LLMM1", llmm1_mock)

    out = utils.rocm_unquantized_gemm_impl(x, weight, None)
    ref = torch.nn.functional.linear(x, weight, None)

    llmm1_mock.assert_called_once()
    x_view = llmm1_mock.call_args.args[1]
    assert x_view.is_contiguous()
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("noncontiguous_operand", ["weight", "bias"])
def test_rocm_unquantized_gemm_rejects_unsupported_skinny_layouts(
    monkeypatch, noncontiguous_operand
):
    x = torch.randn(4, 64, dtype=torch.float16)
    weight = torch.randn(128, 64, dtype=torch.float16)
    bias = torch.randn(128, dtype=torch.float16)
    if noncontiguous_operand == "weight":
        weight = torch.randn(64, 128, dtype=torch.float16).t()
        assert not weight.is_contiguous()
    else:
        bias = torch.randn(256, dtype=torch.float16)[::2]
        assert not bias.is_contiguous()

    monkeypatch.setattr(utils, "use_aiter_triton_gemm", lambda *args: False)
    monkeypatch.setattr(utils.rocm_aiter_ops, "is_tgemm_enabled", lambda: False)
    monkeypatch.setattr(utils.envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1x", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx9", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1250", lambda: False)
    monkeypatch.setattr(utils, "num_compute_units", lambda: 120)

    wvsplitk_mock = MagicMock()
    monkeypatch.setattr(utils.ops, "wvSplitK", wvsplitk_mock)
    llmm1_mock = MagicMock()
    monkeypatch.setattr(utils.ops, "LLMM1", llmm1_mock)

    out = utils.rocm_unquantized_gemm_impl(x, weight, bias)
    ref = torch.nn.functional.linear(x, weight, bias)

    wvsplitk_mock.assert_not_called()
    llmm1_mock.assert_not_called()
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


def _row_stride_padded(weight: torch.Tensor, pad: int) -> torch.Tensor:
    """A weight whose row stride is offset by `pad` elements, as produced by
    `maybe_pad_weight_avoid_cache_aliasing`."""
    padded = torch.nn.functional.pad(weight, (0, pad))[..., :-pad]
    assert padded.shape == weight.shape
    assert padded.stride() == (weight.shape[1] + pad, 1)
    return padded


def test_rocm_unquantized_gemm_wvsplitk_accepts_row_stride_padded_weight(monkeypatch):
    # wvSplitK reads the weight row stride, so a row-stride-padded weight must
    # still reach it instead of falling back to torch.nn.functional.linear.
    x = torch.randn(4, 1024, dtype=torch.float16)
    weight = _row_stride_padded(torch.randn(128, 1024, dtype=torch.float16), 64)

    monkeypatch.setattr(utils, "use_aiter_triton_gemm", lambda *args: False)
    monkeypatch.setattr(utils.rocm_aiter_ops, "is_tgemm_enabled", lambda: False)
    monkeypatch.setattr(utils.envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx11", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1x", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx9", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1250", lambda: False)
    monkeypatch.setattr(utils, "num_compute_units", lambda: 120)

    wvsplitk_mock = MagicMock(side_effect=lambda w, x_view, _, __: x_view @ w.t())
    monkeypatch.setattr(utils.ops, "wvSplitK", wvsplitk_mock)

    out = utils.rocm_unquantized_gemm_impl(x, weight, None)
    ref = torch.nn.functional.linear(x, weight, None)

    wvsplitk_mock.assert_called_once()
    assert wvsplitk_mock.call_args.args[0].stride() == weight.stride()
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    "k,element_size,expected",
    [
        (4096, 2, 64),  # 8192 B row stride, aliases
        (12288, 2, 64),  # 24576 B row stride, aliases
        (1024, 2, 64),  # smallest aliasing bf16/fp16 K
        (2560, 2, 0),  # 5120 B, no aliasing
        (11008, 2, 0),  # 22016 B, no aliasing
        (2048, 1, 128),  # fp8: 2048 B, aliases, twice the pad
        (512, 4, 32),  # fp32: 2048 B, aliases, half the pad
    ],
)
def test_cache_aliasing_pad_elems(k, element_size, expected):
    assert utils.cache_aliasing_pad_elems(k, element_size) == expected


def test_maybe_pad_weight_avoid_cache_aliasing_skips_non_gfx11(monkeypatch):
    # Padding is gfx11-only, even for a K whose row stride would alias there.
    monkeypatch.setattr(utils.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx11", lambda: False)

    weight = torch.randn(128, 4096, dtype=torch.bfloat16)
    assert utils.maybe_pad_weight_avoid_cache_aliasing(weight) is weight


def test_maybe_pad_weight_avoid_cache_aliasing(monkeypatch):
    monkeypatch.setattr(utils.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx11", lambda: True)

    weight = torch.randn(128, 4096, dtype=torch.bfloat16)
    padded = utils.maybe_pad_weight_avoid_cache_aliasing(weight)

    assert padded.shape == weight.shape
    assert padded.stride() == (4096 + 64, 1)
    assert torch.equal(padded, weight)
    # Idempotent: the padded stride no longer aliases, so a second call is a no-op
    # and preserves the pointer captured by any graph.
    repadded = utils.maybe_pad_weight_avoid_cache_aliasing(padded)
    assert repadded.data_ptr() == padded.data_ptr()


@pytest.mark.parametrize(
    "weight",
    [
        torch.randn(128, 2560, dtype=torch.bfloat16),  # no aliasing
        torch.randn(2560, 128, dtype=torch.bfloat16).t(),  # not contiguous
        torch.randn(2, 128, 4096, dtype=torch.bfloat16),  # not 2D
    ],
)
def test_maybe_pad_weight_avoid_cache_aliasing_skips(monkeypatch, weight):
    monkeypatch.setattr(utils.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx11", lambda: True)

    assert (
        utils.maybe_pad_weight_avoid_cache_aliasing(weight).data_ptr()
        == weight.data_ptr()
    )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm-only kernel test")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rocm_unquantized_gemm_noncontiguous_activation_real_kernel(monkeypatch, dtype):
    x = torch.randn(64, 4, device="cuda", dtype=dtype).t()
    weight = torch.randn(128, 64, device="cuda", dtype=dtype)
    assert x.stride() == (1, 4)

    monkeypatch.setattr(utils.envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    original_wvsplitk = utils.ops.wvSplitK
    wvsplitk_mock = MagicMock(side_effect=original_wvsplitk)
    monkeypatch.setattr(utils.ops, "wvSplitK", wvsplitk_mock)

    out = utils.rocm_unquantized_gemm_impl(x, weight, None)
    ref = torch.nn.functional.linear(x, weight, None)

    wvsplitk_mock.assert_called_once()
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not _on_gfx11(), reason="cache-aliasing padding only applies on gfx11"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rocm_unquantized_gemm_padded_weight_real_kernel(monkeypatch, dtype):
    x = torch.randn(4, 4096, device="cuda", dtype=dtype)
    weight = _row_stride_padded(torch.randn(128, 4096, device="cuda", dtype=dtype), 64)

    monkeypatch.setattr(utils.envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    original_wvsplitk = utils.ops.wvSplitK
    wvsplitk_mock = MagicMock(side_effect=original_wvsplitk)
    monkeypatch.setattr(utils.ops, "wvSplitK", wvsplitk_mock)

    out = utils.rocm_unquantized_gemm_impl(x, weight, None)
    ref = torch.nn.functional.linear(x, weight, None)

    wvsplitk_mock.assert_called_once()
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


def _check_rocm_unquantized_gemm_falls_back(monkeypatch, is_rdna4, n, m):
    x = torch.randn(n, 64, dtype=torch.float16)
    weight = torch.randn(m, 64, dtype=torch.float16)

    monkeypatch.setattr(utils, "use_aiter_triton_gemm", lambda *args: False)
    monkeypatch.setattr(utils.rocm_aiter_ops, "is_tgemm_enabled", lambda: False)
    monkeypatch.setattr(utils.envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1x", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx9", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_rdna4", lambda: is_rdna4)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1250", lambda: False)
    monkeypatch.setattr(utils, "num_compute_units", lambda: 120)

    wvsplitk_mock = MagicMock(side_effect=lambda w, x_view, _, __: x_view @ w.t())
    monkeypatch.setattr(utils.ops, "wvSplitK", wvsplitk_mock)
    llmm1_mock = MagicMock(side_effect=lambda w, x_view, _: x_view @ w.t())
    monkeypatch.setattr(utils.ops, "LLMM1", llmm1_mock)
    swmmac_mock = MagicMock(
        side_effect=lambda x_view, w, _m, _cu_count, _bias: x_view @ w.t()
    )
    monkeypatch.setattr(utils.ops, "swmmac_gemm", swmmac_mock)

    out = utils.rocm_unquantized_gemm_impl(x, weight, None)
    ref = torch.nn.functional.linear(x, weight, None)

    wvsplitk_mock.assert_not_called()
    llmm1_mock.assert_not_called()
    swmmac_mock.assert_not_called()
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("m", [1, 128])
def test_rocm_unquantized_gemm_gfx1x_n_gt_5_falls_back(monkeypatch, m):
    # wvSplitK skinny GEMM handles n in [1, 5] (see PR #40687); n > 5 must
    # fall back to torch.nn.functional.linear.
    _check_rocm_unquantized_gemm_falls_back(monkeypatch, is_rdna4=False, n=6, m=m)


@pytest.mark.parametrize("m", [1, 128])
def test_rocm_unquantized_gemm_gfx120x_n_gt_8_falls_back(monkeypatch, m):
    # SWMMAC skinny GEMM handles n in [5, 8] on gfx120x (see PR #45559);
    # n > 8 must fall back to torch.nn.functional.linear.
    _check_rocm_unquantized_gemm_falls_back(monkeypatch, is_rdna4=True, n=9, m=m)


@pytest.mark.parametrize("noncontiguous_operand", ["weight", "bias"])
def test_rocm_unquantized_gemm_gfx120x_swmmac_rejects_unsupported_layouts(
    monkeypatch, noncontiguous_operand
):
    x = torch.randn(6, 64, dtype=torch.float16)
    weight = torch.randn(128, 64, dtype=torch.float16)
    bias = torch.randn(128, dtype=torch.float16)
    if noncontiguous_operand == "weight":
        weight = torch.randn(64, 128, dtype=torch.float16).t()
        assert not weight.is_contiguous()
    else:
        bias = torch.randn(256, dtype=torch.float16)[::2]
        assert not bias.is_contiguous()

    monkeypatch.setattr(utils, "use_aiter_triton_gemm", lambda *args: False)
    monkeypatch.setattr(utils.rocm_aiter_ops, "is_tgemm_enabled", lambda: False)
    monkeypatch.setattr(utils.envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1x", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx9", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_rdna4", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx11", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1250", lambda: False)
    monkeypatch.setattr(utils, "num_compute_units", lambda: 120)

    swmmac_mock = MagicMock(
        side_effect=lambda x_view, w, _m, _cu_count, _bias: x_view @ w.t()
    )
    monkeypatch.setattr(utils.ops, "swmmac_gemm", swmmac_mock)
    wvsplitk_mock = MagicMock()
    monkeypatch.setattr(utils.ops, "wvSplitK", wvsplitk_mock)
    llmm1_mock = MagicMock()
    monkeypatch.setattr(utils.ops, "LLMM1", llmm1_mock)

    out = utils.rocm_unquantized_gemm_impl(x, weight, bias)
    ref = torch.nn.functional.linear(x, weight, bias)

    swmmac_mock.assert_not_called()
    wvsplitk_mock.assert_not_called()
    llmm1_mock.assert_not_called()
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


def test_rocm_unquantized_gemm_gfx950_wvsplitkrc_path(monkeypatch):
    x = torch.randn(1024, 16, dtype=torch.float16).t()
    weight = torch.randn(256, 1024, dtype=torch.float16)
    assert x.stride() == (1, 16)

    monkeypatch.setattr(utils, "use_aiter_triton_gemm", lambda *args: False)
    monkeypatch.setattr(utils.envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1x", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx9", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1250", lambda: True)
    monkeypatch.setattr(utils, "num_compute_units", lambda: 120)

    wvsplitkrc_mock = MagicMock(side_effect=lambda x_view, w, _, __: x_view @ w.t())
    monkeypatch.setattr(utils.ops, "wvSplitKrc", wvsplitkrc_mock)
    wvsplitk_mock = MagicMock(side_effect=lambda w, x_view, _, __: x_view @ w.t())
    monkeypatch.setattr(utils.ops, "wvSplitK", wvsplitk_mock)

    out = utils.rocm_unquantized_gemm_impl(x, weight, None)
    ref = torch.nn.functional.linear(x, weight, None)

    wvsplitkrc_mock.assert_called_once()
    wvsplitk_mock.assert_not_called()
    x_view = wvsplitkrc_mock.call_args.args[0]
    assert x_view.is_contiguous()
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("cu_count,takes_wvsplitkrc", [(256, True), (128, False)])
def test_rocm_unquantized_gemm_gfx950_wvsplitkrc_fits_reported_cus(
    monkeypatch, cu_count, takes_wvsplitkrc
):
    """Measured on a real 128-CU partition, a full-device grid there is slower."""
    # Needs 192 CUs: the full MI355X has 256, a DPX partition reports 128.
    x = torch.randn(16, 2048, dtype=torch.float16)
    weight = torch.randn(3072, 2048, dtype=torch.float16)

    monkeypatch.setattr(utils, "use_aiter_triton_gemm", lambda *args: False)
    monkeypatch.setattr(utils.rocm_aiter_ops, "is_tgemm_enabled", lambda: False)
    monkeypatch.setattr(utils.envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1x", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx9", lambda: False)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: True)
    monkeypatch.setattr(utils, "num_compute_units", lambda: cu_count)

    wvsplitkrc_mock = MagicMock(
        side_effect=lambda x_view, w, _, bias: torch.nn.functional.linear(
            x_view, w, bias
        )
    )
    monkeypatch.setattr(utils.ops, "wvSplitKrc", wvsplitkrc_mock)

    out = utils.rocm_unquantized_gemm_impl(x, weight, None)
    ref = torch.nn.functional.linear(x, weight, None)

    grids = [call.args[2] for call in wvsplitkrc_mock.call_args_list]
    assert grids == ([cu_count] if takes_wvsplitkrc else [])
    assert torch.equal(out, ref)


@pytest.mark.skipif(not _on_gfx1201(), reason="the prefill GEMM is for gfx1201")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (257, 5120, 3584),
        (384, 6144, 4096),
        (320, 5200, 3648),  # partial M and N tiles
    ],
)
def test_gfx1201_prefill_gemm(monkeypatch, dtype, m, n, k) -> None:
    monkeypatch.setattr(utils.envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    spy = MagicMock(side_effect=gfx1201_prefill_gemm.gfx1201_prefill_gemm)
    monkeypatch.setattr(gfx1201_prefill_gemm, "gfx1201_prefill_gemm", spy)

    torch.manual_seed(0)
    x = torch.randn((m, k), device="cuda", dtype=dtype) * 0.25
    w = torch.randn((n, k), device="cuda", dtype=dtype) * 0.05
    out = utils.rocm_unquantized_gemm_impl(x, w, None)

    spy.assert_called_once()
    # The kernel accumulates in fp32, so only the output rounding differs.
    ref = x.float() @ w.float().t()
    torch.testing.assert_close(out.float(), ref, atol=1e-4, rtol=torch.finfo(dtype).eps)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm dispatch only")
def test_gfx1201_prefill_gemm_not_used_on_other_gpus(monkeypatch) -> None:
    monkeypatch.setattr(utils.envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1201", lambda: False)
    kernel = MagicMock()
    monkeypatch.setattr(gfx1201_prefill_gemm, "gfx1201_prefill_gemm", kernel)

    x = torch.zeros((257, 3584), device="cuda", dtype=torch.bfloat16)
    w = torch.zeros((5120, 3584), device="cuda", dtype=torch.bfloat16)
    assert gfx1201_prefill_gemm.use_gfx1201_prefill_gemm(x, w, None)
    utils.rocm_unquantized_gemm_impl(x, w, None)
    kernel.assert_not_called()


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm dispatch only")
def test_gfx1201_prefill_gemm_window(monkeypatch) -> None:
    monkeypatch.setattr(utils.envs, "VLLM_ROCM_USE_SKINNY_GEMM", True)

    def takes(m, n, k, *, x_k=None, bias=None) -> bool:
        x = torch.empty((m, x_k or k), dtype=torch.bfloat16, device="meta")
        w = torch.empty((n, k), dtype=torch.bfloat16, device="meta")
        return gfx1201_prefill_gemm.use_gfx1201_prefill_gemm(x, w, bias)

    assert takes(257, 5120, 3584)
    assert takes(384, 32768, 4096)
    assert not takes(256, 6144, 4096)
    assert not takes(385, 6144, 4096)
    assert not takes(384, 5119, 4096)
    assert not takes(384, 32769, 4096)
    assert not takes(384, 6144, 3520)
    assert not takes(384, 6144, 4100)
    assert not takes(384, 6144, 8192)
    assert not takes(384, 6144, 4096, x_k=2048)
    assert not takes(384, 6144, 4096, bias=torch.empty(6144, device="meta"))

    monkeypatch.setattr(utils.envs, "VLLM_ROCM_USE_SKINNY_GEMM", False)
    assert not takes(384, 6144, 4096)
