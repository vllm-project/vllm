# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for quantization-aware weight comparison."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.model_executor.model_loader import weight_comparator
from vllm.model_executor.model_loader.weight_comparator import (
    ComparableWeight,
    Fp8BlockComparable,
    RawComparable,
    build_check_entries,
    build_quantized_plan,
    compare_weights,
    select_comparable_weight,
)

pytestmark = pytest.mark.cpu_test


def _quantize_block_fp8(
    weight: torch.Tensor, scale_margin: float = 1.0, block_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blockwise FP8 quantization supporting partial trailing blocks."""
    n, k = weight.shape
    s_n, s_k = -(-n // block_size), -(-k // block_size)
    q = torch.empty(n, k, dtype=torch.float8_e4m3fn, device=weight.device)
    scale = torch.empty(s_n, s_k, dtype=torch.float32, device=weight.device)
    for i in range(s_n):
        for j in range(s_k):
            blk = weight[
                i * block_size : (i + 1) * block_size,
                j * block_size : (j + 1) * block_size,
            ].float()
            s = blk.abs().amax() / 448.0 * scale_margin
            s = s if s > 0 else weight.new_ones(())
            scale[i, j] = s
            q[
                i * block_size : (i + 1) * block_size,
                j * block_size : (j + 1) * block_size,
            ] = (blk / s).to(torch.float8_e4m3fn)
    return q, scale


def _pack_ue8m0_int32(
    scale_fp32: torch.Tensor,
    *,
    repeat_rows_to: int | None = None,
    block_n: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Round positive fp32 scales to power-of-two UE8M0 and pack 4 per int32."""
    exp = torch.ceil(torch.log2(scale_fp32.clamp_min(2.0**-126))).to(torch.int32)
    biased = (exp + 127).clamp(1, 254).to(torch.uint8)
    fp32_exact = (biased.to(torch.int32) << 23).view(torch.float32)

    if repeat_rows_to is not None:
        biased_rows = biased.repeat_interleave(block_n, dim=-2)[..., :repeat_rows_to, :]
    else:
        biased_rows = biased

    s_k = biased_rows.shape[-1]
    padded_k = ((s_k + 3) // 4) * 4
    if padded_k != s_k:
        pad = torch.zeros(
            *biased_rows.shape[:-1],
            padded_k - s_k,
            dtype=torch.uint8,
            device=biased_rows.device,
        )
        biased_rows = torch.cat([biased_rows, pad], dim=-1)
    packed = biased_rows.contiguous().view(torch.int32)
    return fp32_exact, packed


def test_quant_ulp_matches_bruteforce_fp8_spacing():
    for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        all_bits = torch.arange(256, dtype=torch.uint8).view(dtype)
        vals = all_bits.to(torch.float32)
        magnitudes = torch.unique(vals[torch.isfinite(vals) & (vals >= 0)])
        spacing = magnitudes[1:] - magnitudes[:-1]
        expected = torch.cat([spacing, spacing[-1:]])
        got = ComparableWeight._quant_ulp(magnitudes.to(dtype))
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_fp8_block_identical_and_ue8m0_encodings_compare_equal():
    torch.manual_seed(0)
    weight = torch.randn(256, 256) * 0.02
    q, s_raw = _quantize_block_fp8(weight)
    s_fp32, s_packed = _pack_ue8m0_int32(s_raw)
    _, s_packed_repeated = _pack_ue8m0_int32(s_raw, repeat_rows_to=256)
    s_e8m0 = (
        ((s_fp32.view(torch.int32) >> 23) & 0xFF)
        .to(torch.uint8)
        .view(torch.float8_e8m0fnu)
    )

    ref = Fp8BlockComparable(q, s_fp32, block_size=(128, 128))
    for alt_scale in (s_fp32.clone(), s_e8m0, s_packed, s_packed_repeated):
        res = compare_weights(
            ref, Fp8BlockComparable(q.clone(), alt_scale, block_size=(128, 128))
        )
        assert res.equal
        assert (res.max_abs_err, res.mean_abs_err, res.num_exceed) == (0.0, 0.0, 0)


def test_fp8_block_ulp_tolerance_accepts_requant_and_rejects_corruption_or_nan():
    torch.manual_seed(0)
    weight = torch.randn(256, 256) * 0.02
    e_q, e_s = _quantize_block_fp8(weight, scale_margin=1.0)
    a_q, a_s = _quantize_block_fp8(weight, scale_margin=1.001)

    res = compare_weights(Fp8BlockComparable(e_q, e_s), Fp8BlockComparable(a_q, a_s))
    assert not res.equal
    assert res.max_abs_err > 0.0
    assert res.num_exceed == 0

    bad_q = a_q.clone().view(torch.uint8)
    bad_q[::50] += 8  # jumps a binade and introduces FP8 NaNs
    bad_res = compare_weights(
        Fp8BlockComparable(e_q, e_s),
        Fp8BlockComparable(bad_q.view(torch.float8_e4m3fn), a_s),
    )
    assert not bad_res.equal
    assert bad_res.num_exceed > 0


def test_fp8_block_partial_trailing_block_and_3d_experts(monkeypatch):
    torch.manual_seed(1)
    # 3 * 128 + 64 rows: partial last row-block (like fused_qkv_a_proj_with_mqa).
    weight = torch.randn(3 * 128 + 64, 256) * 0.02
    e_q, e_s = _quantize_block_fp8(weight, scale_margin=1.0)
    a_q, a_s = _quantize_block_fp8(weight, scale_margin=1.001)
    s_fp32, s_packed = _pack_ue8m0_int32(e_s, repeat_rows_to=3 * 128 + 64)

    res_packed = compare_weights(
        Fp8BlockComparable(e_q, s_fp32),
        Fp8BlockComparable(e_q.clone(), s_packed, block_size=(128, 128)),
    )
    assert res_packed.equal

    reference = compare_weights(
        Fp8BlockComparable(e_q, e_s), Fp8BlockComparable(a_q, a_s)
    )
    assert not reference.equal
    assert reference.num_exceed == 0

    monkeypatch.setattr(weight_comparator, "CHUNK_NUMEL", 128 * 128)
    chunked = compare_weights(
        Fp8BlockComparable(e_q, e_s), Fp8BlockComparable(a_q, a_s)
    )
    assert (chunked.equal, chunked.max_abs_err, chunked.num_exceed) == (
        reference.equal,
        reference.max_abs_err,
        reference.num_exceed,
    )
    assert chunked.mean_abs_err == pytest.approx(reference.mean_abs_err, abs=1e-7)

    # 3D MoE expert tensor shape [E, N, K].
    w3 = torch.randn(256, 256) * 0.02
    q2, s2 = _quantize_block_fp8(w3)
    q3 = q2.reshape(2, 128, 256).contiguous()
    s3 = s2.reshape(2, 1, 2).contiguous()
    res3 = compare_weights(
        Fp8BlockComparable(q3, s3, block_size=(128, 128)),
        Fp8BlockComparable(q3.clone(), s3.clone(), block_size=(128, 128)),
    )
    assert res3.equal


def test_raw_comparable_chunked_matches_unchunked(monkeypatch):
    expect = RawComparable(torch.zeros(10))
    actual = RawComparable(torch.arange(10.0))
    monkeypatch.setattr(weight_comparator, "CHUNK_NUMEL", 3)
    res = compare_weights(expect, actual)
    assert not res.equal
    assert res.max_abs_err == 9.0
    assert res.mean_abs_err == 4.5
    assert res.num_exceed == 9


def test_select_comparable_weight_and_build_plan():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.fp8 import (
        Fp8LinearMethod,
        Fp8MoEMethod,
    )
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptLinearMethod,
        ModelOptNvFp4FusedMoE,
    )

    assert select_comparable_weight(None) == (None, None)
    assert select_comparable_weight(UnquantizedLinearMethod()) == (None, None)

    fp8_linear = Fp8LinearMethod.__new__(Fp8LinearMethod)
    fp8_linear.block_quant = True
    fp8_linear.use_marlin = False
    fp8_linear.weight_block_size = [128, 128]
    assert select_comparable_weight(fp8_linear) == (Fp8BlockComparable, (128, 128))

    fp8_marlin = Fp8LinearMethod.__new__(Fp8LinearMethod)
    fp8_marlin.block_quant = True
    fp8_marlin.use_marlin = True
    fp8_marlin.weight_block_size = [128, 128]
    with pytest.raises(NotImplementedError):
        select_comparable_weight(fp8_marlin)

    fp8_moe = Fp8MoEMethod.__new__(Fp8MoEMethod)
    fp8_moe.block_quant = True
    fp8_moe.weight_scale_refine = None
    fp8_moe.moe_block_shape = [128, 128]
    fp8_moe.weight_block_size = [128, 128]
    assert select_comparable_weight(fp8_moe) == (Fp8BlockComparable, (128, 128))

    fp8_moe.weight_scale_refine = (64, 128)
    with pytest.raises(NotImplementedError):
        select_comparable_weight(fp8_moe)

    with pytest.raises(NotImplementedError):
        select_comparable_weight(ModelOptNvFp4FusedMoE.__new__(ModelOptNvFp4FusedMoE))

    fp4_linear = ModelOptLinearMethod.__new__(ModelOptLinearMethod)
    fp4_linear.spec = SimpleNamespace(weight=SimpleNamespace(dtype="nvfp4"))
    with pytest.raises(NotImplementedError):
        select_comparable_weight(fp4_linear)

    model = nn.Module()
    model.proj = nn.Module()
    model.proj.quant_method = fp8_linear
    model.proj.register_parameter(
        "weight",
        nn.Parameter(
            torch.zeros(128, 128, dtype=torch.float8_e4m3fn), requires_grad=False
        ),
    )
    model.proj.register_parameter(
        "weight_scale_inv",
        nn.Parameter(torch.ones(1, 1, dtype=torch.float32), requires_grad=False),
    )
    model.proj.register_parameter(
        "bias", nn.Parameter(torch.zeros(128), requires_grad=False)
    )
    plan = build_quantized_plan(model)
    assert set(plan) == {"proj.weight"}
    entries = list(build_check_entries(dict(model.named_parameters()), plan))
    assert [e.name for e in entries] == ["proj.weight", "proj.bias"]
    assert isinstance(entries[0].comparable, Fp8BlockComparable)
    assert isinstance(entries[1].comparable, RawComparable)
