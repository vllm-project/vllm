# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for quantization-aware canonical weight dequantization."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.model_executor.model_loader import weight_comparator
from vllm.model_executor.model_loader.weight_comparator import (
    Fp8BlockComparable,
    RawComparable,
    build_check_entries,
    build_quantized_plan,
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


def _materialize_canonical(comp: weight_comparator.ComparableWeight) -> torch.Tensor:
    chunks = [chunk.reshape(-1) for chunk in comp.iter_canonical_chunks(comp.device)]
    return torch.cat(chunks)


def test_fp8_block_canonical_chunks_match_across_scale_encodings():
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

    ref = _materialize_canonical(Fp8BlockComparable(q, s_fp32, block_size=(128, 128)))
    for alt_scale in (s_fp32.clone(), s_e8m0, s_packed, s_packed_repeated):
        got = _materialize_canonical(
            Fp8BlockComparable(q.clone(), alt_scale, block_size=(128, 128))
        )
        assert torch.equal(got, ref)


def test_unpack_deepgemm_ue8m0_rejects_non_uniform_rows():
    torch.manual_seed(0)
    weight = torch.randn(256, 256) * 0.02
    q, s_raw = _quantize_block_fp8(weight)
    _, s_packed_repeated = _pack_ue8m0_int32(s_raw, repeat_rows_to=256)

    corrupted = s_packed_repeated.clone().view(torch.uint8)
    corrupted[1, 0] ^= 1  # differs from row 0 within the same 128-row block
    comp = Fp8BlockComparable(q, corrupted.view(torch.int32), block_size=(128, 128))
    with pytest.raises(ValueError, match="not constant within 128-row blocks"):
        list(comp.iter_canonical_chunks(q.device))


def test_fp8_block_partial_trailing_block_chunked_and_3d_experts(monkeypatch):
    torch.manual_seed(1)
    # 3 * 128 + 64 rows: partial last row-block (like fused_qkv_a_proj_with_mqa).
    weight = torch.randn(3 * 128 + 64, 256) * 0.02
    q, s_raw = _quantize_block_fp8(weight)
    s_fp32, s_packed = _pack_ue8m0_int32(s_raw, repeat_rows_to=3 * 128 + 64)

    ref = _materialize_canonical(Fp8BlockComparable(q, s_fp32))
    packed_got = _materialize_canonical(
        Fp8BlockComparable(q.clone(), s_packed, block_size=(128, 128))
    )
    assert torch.equal(packed_got, ref)

    monkeypatch.setattr(weight_comparator, "CHUNK_NUMEL", 128 * 128)
    chunked_got = _materialize_canonical(Fp8BlockComparable(q, s_fp32))
    assert torch.equal(chunked_got, ref)

    # 3D MoE expert tensor shape [E, N, K].
    w3 = torch.randn(256, 256) * 0.02
    q2, s2 = _quantize_block_fp8(w3)
    q3 = q2.reshape(2, 128, 256).contiguous()
    s3_fp32, s3_packed = _pack_ue8m0_int32(s2.reshape(2, 1, 2).contiguous())
    moe_fp32 = _materialize_canonical(
        Fp8BlockComparable(q3, s3_fp32, block_size=(128, 128))
    )
    moe_packed = _materialize_canonical(
        Fp8BlockComparable(q3.clone(), s3_packed, block_size=(128, 128))
    )
    assert torch.equal(moe_fp32, moe_packed)


def test_raw_comparable_chunked_matches_tensor(monkeypatch):
    tensor = torch.arange(10.0)
    monkeypatch.setattr(weight_comparator, "CHUNK_NUMEL", 3)
    got = _materialize_canonical(RawComparable(tensor))
    assert torch.equal(got, tensor)

    empty = torch.empty((0, 4), dtype=torch.bfloat16)
    got_empty = _materialize_canonical(RawComparable(empty))
    assert got_empty.numel() == 0
    assert got_empty.dtype == torch.bfloat16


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
