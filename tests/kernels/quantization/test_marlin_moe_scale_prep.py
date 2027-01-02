# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exact parity and memory tests for batched Marlin MoE scale/bias prep."""

from types import SimpleNamespace

import pytest
import torch

import vllm._custom_ops as ops
from vllm.model_executor.layers.quantization.utils import (
    marlin_utils_fp4,
    marlin_utils_fp8,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_permute_bias,
    marlin_permute_scales,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    _nvfp4_compute_scale_factor,
    mxfp4_marlin_process_scales,
    nvfp4_marlin_process_global_scale,
    nvfp4_marlin_process_scales,
    prepare_moe_mxfp4_layer_for_marlin,
    prepare_nvfp4_moe_layer_for_marlin,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    fp8_fused_exponent_bias_into_scales,
    mxfp8_marlin_process_scales,
    prepare_fp8_moe_layer_for_marlin,
    prepare_mxfp8_moe_layer_for_marlin,
)

DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _stub_repack(monkeypatch):
    """Stub weight repack so scale/bias prep tests run identically on CPU and GPU."""

    def _fake_repack(
        b_q_weight: torch.Tensor,
        size_k: int,
        size_n: int,
        num_bits: int,
    ) -> torch.Tensor:
        pack_factor = 32 // num_bits
        return torch.empty(
            (size_k // 16, size_n * 16 // pack_factor),
            dtype=b_q_weight.dtype,
            device=b_q_weight.device,
        )

    monkeypatch.setattr(ops, "gptq_marlin_repack", _fake_repack)


def _ref_mxfp4_scales(
    scales: torch.Tensor,
    size_n: int,
    size_k: int,
    param_dtype: torch.dtype,
) -> torch.Tensor:
    scales = scales.view(torch.float8_e8m0fnu).to(param_dtype)
    out = []
    for i in range(scales.shape[0]):
        s = marlin_permute_scales(
            s=scales[i].T, size_k=size_k, size_n=size_n, group_size=32
        )
        out.append(mxfp4_marlin_process_scales(s))
    return torch.cat([x.unsqueeze(0) for x in out], 0)


def _ref_mxfp4_bias(bias: torch.Tensor, param_dtype: torch.dtype) -> torch.Tensor:
    bias = bias.to(param_dtype)
    return torch.cat(
        [marlin_permute_bias(bias[i]).unsqueeze(0) for i in range(bias.shape[0])], 0
    )


def _ref_nvfp4_scales(
    scales: torch.Tensor,
    g_scales: torch.Tensor,
    size_n: int,
    size_k: int,
    param_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    scales = scales.to(param_dtype)
    sf = _nvfp4_compute_scale_factor(scales, param_dtype)
    out = []
    for i in range(scales.shape[0]):
        s = marlin_permute_scales(
            s=scales[i].T, size_k=size_k, size_n=size_n, group_size=16
        )
        s, _ = nvfp4_marlin_process_scales(s, scale_factor=sf, a_dtype=param_dtype)
        out.append(s)
    res = torch.cat([x.unsqueeze(0) for x in out], 0)
    g = nvfp4_marlin_process_global_scale(g_scales, param_dtype) / sf
    return res, g


def _ref_mxfp8_scales(
    scales: torch.Tensor,
    size_n: int,
    size_k: int,
    param_dtype: torch.dtype,
) -> torch.Tensor:
    out = []
    for i in range(scales.shape[0]):
        s = scales[i][:size_n, : size_k // 32].contiguous()
        s = s.view(torch.float8_e8m0fnu).to(param_dtype).T.contiguous()
        s = marlin_permute_scales(s=s, size_k=size_k, size_n=size_n, group_size=32)
        out.append(mxfp8_marlin_process_scales(s))
    return torch.cat([x.unsqueeze(0) for x in out], 0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_shards", [1, 2])
@pytest.mark.parametrize("num_experts", [1, 8, 32])
@pytest.mark.parametrize("with_bias", [False, True])
def test_prepare_moe_mxfp4_scales_and_bias_bit_exact(
    monkeypatch,
    device: str,
    param_dtype: torch.dtype,
    num_shards: int,
    num_experts: int,
    with_bias: bool,
):
    _stub_repack(monkeypatch)
    torch.manual_seed(0)
    n, k = 128, 256
    w13_n = num_shards * n

    w13 = torch.randint(
        0, 256, (num_experts, w13_n, k // 2), dtype=torch.uint8, device=device
    )
    w2 = torch.randint(
        0, 256, (num_experts, k, n // 2), dtype=torch.uint8, device=device
    )
    # Include all 256 uint8 byte values to exercise edge exponents (0, 255, FP16 clamp).
    w13_scale = (
        torch.arange(num_experts * w13_n * (k // 32), device=device, dtype=torch.int64)
        .remainder(256)
        .to(torch.uint8)
        .reshape(num_experts, w13_n, k // 32)
    )
    w2_scale = (
        torch.arange(num_experts * k * (n // 32), device=device, dtype=torch.int64)
        .mul(7)
        .remainder(256)
        .to(torch.uint8)
        .reshape(num_experts, k, n // 32)
    )
    w13_bias = (
        torch.randn((num_experts, w13_n), dtype=torch.float32, device=device)
        if with_bias
        else None
    )
    w2_bias = (
        torch.randn((num_experts, k), dtype=torch.float32, device=device)
        if with_bias
        else None
    )

    layer = SimpleNamespace(params_dtype=param_dtype)
    _, _, s13, s2, b13, b2 = prepare_moe_mxfp4_layer_for_marlin(
        layer, w13, w2, w13_scale, w2_scale, w13_bias, w2_bias
    )

    ref_s13 = _ref_mxfp4_scales(w13_scale, w13_n, k, param_dtype)
    ref_s2 = _ref_mxfp4_scales(w2_scale, k, n, param_dtype)
    assert torch.equal(s13.view(torch.uint8), ref_s13.view(torch.uint8))
    assert torch.equal(s2.view(torch.uint8), ref_s2.view(torch.uint8))

    if with_bias:
        assert b13 is not None and b2 is not None
        assert torch.equal(b13, _ref_mxfp4_bias(w13_bias, param_dtype))
        assert torch.equal(b2, _ref_mxfp4_bias(w2_bias, param_dtype))
    else:
        assert b13 is None and b2 is None


@pytest.mark.parametrize("device", DEVICES)
def test_prepare_moe_mxfp4_single_group_scale_perm(monkeypatch, device: str):
    """Exercise group_size == size_k (scale_perm_single path)."""
    _stub_repack(monkeypatch)
    e, n, k = 4, 32, 64
    w13 = torch.zeros((e, 2 * n, k // 2), dtype=torch.uint8, device=device)
    w2 = torch.zeros((e, k, n // 2), dtype=torch.uint8, device=device)
    w13_scale = torch.randint(
        1, 250, (e, 2 * n, k // 32), dtype=torch.uint8, device=device
    )
    w2_scale = torch.randint(1, 250, (e, k, n // 32), dtype=torch.uint8, device=device)
    layer = SimpleNamespace(params_dtype=torch.bfloat16)

    _, _, s13, s2, _, _ = prepare_moe_mxfp4_layer_for_marlin(
        layer, w13, w2, w13_scale, w2_scale, None, None
    )
    assert torch.equal(
        s13.view(torch.uint8),
        _ref_mxfp4_scales(w13_scale, 2 * n, k, torch.bfloat16).view(torch.uint8),
    )
    assert torch.equal(
        s2.view(torch.uint8),
        _ref_mxfp4_scales(w2_scale, k, n, torch.bfloat16).view(torch.uint8),
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_act_and_mul", [True, False])
@pytest.mark.parametrize("n", [96, 128])
@pytest.mark.parametrize("small_scales", [False, True])
def test_prepare_nvfp4_moe_scales_bit_exact_and_chunked(
    monkeypatch,
    device: str,
    param_dtype: torch.dtype,
    is_act_and_mul: bool,
    n: int,
    small_scales: bool,
):
    _stub_repack(monkeypatch)
    # Force multiple chunks with a ragged tail chunk (e=7, chunk=3 -> 3+3+1).
    monkeypatch.setattr(marlin_utils_fp4, "_NVFP4_SCALE_CHUNK_ELEMS", 3 * 128 * 16)
    torch.manual_seed(1)
    e, k = 7, 256
    num_shards = 2 if is_act_and_mul else 1
    padded_n = ((n + 63) // 64) * 64

    w13 = torch.randint(
        0, 256, (e, num_shards * n, k // 2), dtype=torch.uint8, device=device
    )
    w2 = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8, device=device)
    scale_mul = 0.01 if small_scales else 10.0
    w13_scale = (
        torch.rand((e, num_shards * n, k // 16), device=device) * scale_mul
    ).to(torch.float8_e4m3fn)
    w2_scale = (torch.rand((e, k, n // 16), device=device) * scale_mul).to(
        torch.float8_e4m3fn
    )
    w13_scale_2 = torch.full((e,), 0.5, dtype=torch.float32, device=device)
    w2_scale_2 = torch.full((e,), 0.25, dtype=torch.float32, device=device)

    layer = SimpleNamespace(
        num_experts=e,
        hidden_size=k,
        intermediate_size_per_partition=n,
        params_dtype=param_dtype,
    )
    _, s13, g13, _, s2, g2 = prepare_nvfp4_moe_layer_for_marlin(
        layer,
        w13,
        w13_scale,
        w13_scale_2.clone(),
        w2,
        w2_scale,
        w2_scale_2.clone(),
        is_act_and_mul=is_act_and_mul,
    )

    if padded_n != n:
        w13_s_pad = torch.nn.functional.pad(
            w13_scale.view(e, num_shards, n, -1), (0, 0, 0, padded_n - n)
        ).reshape(e, num_shards * padded_n, -1)
        w2_s_pad = torch.nn.functional.pad(w2_scale, (0, (padded_n - n) // 16))
    else:
        w13_s_pad, w2_s_pad = w13_scale, w2_scale

    ref_s13, ref_g13 = _ref_nvfp4_scales(
        w13_s_pad, w13_scale_2, num_shards * padded_n, k, param_dtype
    )
    ref_s2, ref_g2 = _ref_nvfp4_scales(w2_s_pad, w2_scale_2, k, padded_n, param_dtype)
    assert torch.equal(s13.view(torch.uint8), ref_s13.view(torch.uint8))
    assert torch.equal(s2.view(torch.uint8), ref_s2.view(torch.uint8))
    assert torch.equal(g13, ref_g13)
    assert torch.equal(g2, ref_g2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("orig_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("quant", "n"),
    [
        ("tensor", 96),
        ("tensor", 128),
        ("channel", 96),
        ("channel", 128),
        ("block", 128),
    ],
)
def test_prepare_fp8_moe_scales_bit_exact(
    monkeypatch,
    device: str,
    orig_dtype: torch.dtype,
    quant: str,
    n: int,
):
    _stub_repack(monkeypatch)
    torch.manual_seed(2)
    e, k = 8, 256
    w13 = torch.zeros((e, 2 * n, k), dtype=torch.float8_e4m3fn, device=device)
    w2 = torch.zeros((e, k, n), dtype=torch.float8_e4m3fn, device=device)

    weight_block_size = [128, 128] if quant == "block" else None
    if quant == "tensor":
        s13_in = torch.rand((e, 1), dtype=torch.float32, device=device) + 0.1
        s2_in = torch.rand((e, 1), dtype=torch.float32, device=device) + 0.1
    elif quant == "channel":
        s13_in = torch.rand((e, 2 * n), dtype=torch.float32, device=device) + 0.1
        s2_in = torch.rand((e, k), dtype=torch.float32, device=device) + 0.1
    else:
        s13_in = (
            torch.rand(
                (e, (2 * n) // 128, k // 128), dtype=torch.float32, device=device
            )
            + 0.1
        )
        s2_in = (
            torch.rand((e, k // 128, n // 128), dtype=torch.float32, device=device)
            + 0.1
        )

    layer = SimpleNamespace(
        num_experts=e,
        hidden_size=k,
        intermediate_size_per_partition=n,
        orig_dtype=orig_dtype,
        weight_block_size=weight_block_size,
    )
    _, _, s13, s2 = prepare_fp8_moe_layer_for_marlin(layer, w13, w2, s13_in, s2_in)

    # Reference per-expert loop matching prior implementation.
    padded_n = ((n + 63) // 64) * 64 if quant != "block" else n
    group_size = -1 if weight_block_size is None else weight_block_size[1]

    def _ref(scales: torch.Tensor, size_n: int, size_k: int, is_w13: bool):
        scales = scales.to(orig_dtype)
        if weight_block_size is None:
            if scales.nelement() == e:
                scales = scales.view(e, 1, 1).repeat_interleave(size_n, 2)
            else:
                scales = scales.view(e, 1, size_n)
        else:
            scales = scales.permute(0, 2, 1).repeat_interleave(128, 2)[..., :size_n]
        if padded_n != n:
            if is_w13:
                scales = torch.nn.functional.pad(
                    scales.view(e, scales.size(1), 2, n), (0, padded_n - n)
                ).reshape(e, scales.size(1), 2 * padded_n)
                size_n = 2 * padded_n
            else:
                size_k = padded_n
        out = [
            marlin_permute_scales(
                s=scales[i], size_k=size_k, size_n=size_n, group_size=group_size
            )
            for i in range(e)
        ]
        return fp8_fused_exponent_bias_into_scales(
            torch.cat([x.unsqueeze(0) for x in out], 0)
        )

    assert torch.equal(s13, _ref(s13_in, 2 * n, k, True))
    assert torch.equal(s2, _ref(s2_in, k, n, False))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "default_dtype", [torch.float32, torch.bfloat16, torch.float16]
)
@pytest.mark.parametrize("n", [96, 128])
def test_prepare_mxfp8_moe_scales_bit_exact(
    monkeypatch,
    device: str,
    default_dtype: torch.dtype,
    n: int,
):
    _stub_repack(monkeypatch)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(default_dtype)
    try:
        e, k = 8, 256
        padded_n = ((n + 63) // 64) * 64
        w13 = torch.zeros((e, 2 * n, k), dtype=torch.float8_e4m3fn, device=device)
        w2 = torch.zeros((e, k, n), dtype=torch.float8_e4m3fn, device=device)
        s13_in = (
            torch.arange(e * 2 * n * (k // 32), device=device, dtype=torch.int64)
            .remainder(256)
            .to(torch.uint8)
            .reshape(e, 2 * n, k // 32)
        )
        s2_in = (
            torch.arange(e * k * (n // 32), device=device, dtype=torch.int64)
            .mul(5)
            .remainder(256)
            .to(torch.uint8)
            .reshape(e, k, n // 32)
        )
        layer = SimpleNamespace(
            num_experts=e, hidden_size=k, intermediate_size_per_partition=n
        )
        _, _, s13, s2 = prepare_mxfp8_moe_layer_for_marlin(
            layer, w13, w2, s13_in, s2_in
        )

        if padded_n != n:
            s13_pad = marlin_utils_fp8._moe_pad_shard_rows(s13_in, n, padded_n)
            s2_pad = marlin_utils_fp8._moe_pad_last(s2_in, n // 32, padded_n // 32)
        else:
            s13_pad, s2_pad = s13_in, s2_in

        ref_s13 = _ref_mxfp8_scales(s13_pad, 2 * padded_n, k, default_dtype)
        ref_s2 = _ref_mxfp8_scales(s2_pad, k, padded_n, default_dtype)
        assert torch.equal(s13.view(torch.uint8), ref_s13.view(torch.uint8))
        assert torch.equal(s2.view(torch.uint8), ref_s2.view(torch.uint8))
    finally:
        torch.set_default_dtype(prev_dtype)


@pytest.mark.parametrize("device", DEVICES)
def test_process_scales_3d_matches_2d(device: str):
    e, g, n = 4, 8, 64
    s = torch.rand((e, g, n), dtype=torch.bfloat16, device=device) * 2.0 + 0.1
    assert torch.equal(
        mxfp4_marlin_process_scales(s).view(torch.uint8),
        torch.stack([mxfp4_marlin_process_scales(s[i]) for i in range(e)]).view(
            torch.uint8
        ),
    )
    assert torch.equal(
        mxfp8_marlin_process_scales(s).view(torch.uint8),
        torch.stack([mxfp8_marlin_process_scales(s[i]) for i in range(e)]).view(
            torch.uint8
        ),
    )
    nv3, sf3 = nvfp4_marlin_process_scales(s, scale_factor=1.0, a_dtype=torch.bfloat16)
    nv2 = torch.stack(
        [
            nvfp4_marlin_process_scales(s[i], scale_factor=1.0, a_dtype=torch.bfloat16)[
                0
            ]
            for i in range(e)
        ]
    )
    assert sf3 == 1.0
    assert torch.equal(nv3.view(torch.uint8), nv2.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_nvfp4_moe_scale_prep_bounded_transient_memory(monkeypatch):
    _stub_repack(monkeypatch)
    e, n, k = 128, 512, 2048
    device = torch.device("cuda")
    w13 = torch.zeros((e, 2 * n, k // 2), dtype=torch.uint8, device=device)
    w2 = torch.zeros((e, k, n // 2), dtype=torch.uint8, device=device)
    w13_s = (torch.rand((e, 2 * n, k // 16), device=device) * 0.01).to(
        torch.float8_e4m3fn
    )
    w2_s = (torch.rand((e, k, n // 16), device=device) * 0.01).to(torch.float8_e4m3fn)
    g13 = torch.ones((e,), dtype=torch.float32, device=device)
    g2 = torch.ones((e,), dtype=torch.float32, device=device)
    layer = SimpleNamespace(
        num_experts=e,
        hidden_size=k,
        intermediate_size_per_partition=n,
        params_dtype=torch.bfloat16,
    )

    # Isolate batched scale permutation/processing memory from weight repack
    # and _nvfp4_compute_scale_factor (which allocates full-tensor float32 on main).
    monkeypatch.setattr(
        marlin_utils_fp4,
        "_repack_marlin_experts",
        lambda w, sn, sk: torch.empty(0, dtype=torch.int32, device=w.device),
    )
    monkeypatch.setattr(
        marlin_utils_fp4,
        "_nvfp4_compute_scale_factor",
        lambda s, a_dtype=None: 8.0,
    )
    torch.accelerator.synchronize(device)
    torch.accelerator.reset_peak_memory_stats(device)
    base = torch.accelerator.memory_allocated(device)
    _, s13, _, _, s2, _ = prepare_nvfp4_moe_layer_for_marlin(
        layer, w13, w13_s, g13, w2, w2_s, g2, is_act_and_mul=True
    )
    torch.accelerator.synchronize(device)
    peak_extra = torch.accelerator.max_memory_allocated(device) - base
    # Input bf16 copy for w13 is 32 MiB, outputs are 24 MiB, and chunked
    # float32 rescaling stays bounded by _NVFP4_SCALE_CHUNK_ELEMS (~16 MiB)
    # rather than scaling linearly with num_experts.
    assert s13.shape == (e, k // 16, 2 * n)
    assert s2.shape == (e, n // 16, k)
    assert peak_extra < 110 << 20


@pytest.mark.parametrize("device", DEVICES)
def test_zero_experts_edge_case(monkeypatch, device: str):
    _stub_repack(monkeypatch)
    n, k = 128, 256
    layer = SimpleNamespace(
        num_experts=0,
        hidden_size=k,
        intermediate_size_per_partition=n,
        params_dtype=torch.bfloat16,
        orig_dtype=torch.bfloat16,
        weight_block_size=None,
    )
    w13_u8 = torch.empty((0, 2 * n, k // 2), dtype=torch.uint8, device=device)
    w2_u8 = torch.empty((0, k, n // 2), dtype=torch.uint8, device=device)
    s13_u8 = torch.empty((0, 2 * n, k // 32), dtype=torch.uint8, device=device)
    s2_u8 = torch.empty((0, k, n // 32), dtype=torch.uint8, device=device)
    b13 = torch.empty((0, 2 * n), dtype=torch.bfloat16, device=device)
    b2 = torch.empty((0, k), dtype=torch.bfloat16, device=device)
    # Stub _repack_marlin_experts for E=0 (pre-existing loop asserts out is not None).
    monkeypatch.setattr(
        marlin_utils_fp4,
        "_repack_marlin_experts",
        lambda w, sn, sk: torch.empty(
            (0, sk // 16, sn * 2), dtype=torch.int32, device=w.device
        ),
    )
    _, _, s13_o, s2_o, b13_o, b2_o = prepare_moe_mxfp4_layer_for_marlin(
        layer, w13_u8, w2_u8, s13_u8, s2_u8, b13, b2
    )
    assert s13_o.shape == (0, k // 32, 2 * n)
    assert s2_o.shape == (0, n // 32, k)
    assert b13_o is not None and b13_o.shape == (0, 2 * n)
    assert b2_o is not None and b2_o.shape == (0, k)

    nv_s13 = torch.empty((0, 2 * n, k // 16), dtype=torch.float8_e4m3fn, device=device)
    nv_s2 = torch.empty((0, k, n // 16), dtype=torch.float8_e4m3fn, device=device)
    nv_g13 = torch.empty((0,), dtype=torch.float32, device=device)
    nv_g2 = torch.empty((0,), dtype=torch.float32, device=device)
    _, o_s13, o_g13, _, o_s2, o_g2 = prepare_nvfp4_moe_layer_for_marlin(
        layer, w13_u8, nv_s13, nv_g13, w2_u8, nv_s2, nv_g2, is_act_and_mul=True
    )
    assert o_s13.shape == (0, k // 16, 2 * n)
    assert o_s2.shape == (0, n // 16, k)
    assert o_g13.shape == (0,) and o_g2.shape == (0,)
