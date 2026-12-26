# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for hybrid Marlin prefill dequantization + cuBLAS GEMM."""

import pytest
import torch
import torch.nn.functional as F

import vllm._custom_ops as ops
from vllm.model_executor.layers.quantization.utils import (
    marlin_dequant as marlin_dequant_mod,
)
from vllm.model_executor.layers.quantization.utils.marlin_dequant import (
    marlin_dequant_gemm,
    should_use_marlin_dequant_gemm,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    apply_gptq_marlin_linear,
    marlin_make_empty,
    marlin_make_workspace_new,
    marlin_pad_dim,
    marlin_pad_qweight,
    marlin_padded_nk,
    marlin_permute_bias,
    marlin_permute_scales,
    marlin_zero_points,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    apply_fp8_marlin_linear,
    fp8_fused_exponent_bias_into_scales,
    pack_fp8_to_int32,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.scalar_type import scalar_types
from vllm.v1.worker.workspace import current_workspace_manager, init_workspace_manager

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Marlin dequant requires CUDA"
)


def _build_marlin_inputs(
    qname: str,
    dtype: torch.dtype,
    K: int,
    N: int,
    group_size: int,
    use_bias: bool,
    device: str = "cuda",
):
    qtype_map = {
        "fp8": (scalar_types.float8_e4m3fn, 8, False),
        "u8b128": (scalar_types.uint8b128, 8, False),
        "u4b8": (scalar_types.uint4b8, 4, False),
        "u4_zp": (scalar_types.uint4, 4, True),
    }
    qtype, bits, has_zp = qtype_map[qname]
    padded_n, padded_k = marlin_padded_nk(N, K, group_size)
    ng = 1 if group_size == -1 else padded_k // group_size
    sc_raw = torch.rand(ng, padded_n, device=device, dtype=dtype) * 0.1 + 0.05
    sc = marlin_permute_scales(
        sc_raw, size_k=padded_k, size_n=padded_n, group_size=group_size
    )
    if qname == "fp8":
        w_fp8 = (torch.randn(K, N, device=device, dtype=dtype) * 2.0).to(
            torch.float8_e4m3fn
        )
        qw = pack_fp8_to_int32(w_fp8, size_k_first=True)
        sc = fp8_fused_exponent_bias_into_scales(sc)
    elif bits == 8:
        qw = torch.randint(
            -(2**31), 2**31 - 1, (K // 4, N), device=device, dtype=torch.int32
        )
    else:
        qw = torch.randint(
            -(2**31), 2**31 - 1, (K // 8, N), device=device, dtype=torch.int32
        )
    qw = marlin_pad_qweight(qw, N, K, padded_n, padded_k)
    mw = ops.gptq_marlin_repack(qw, size_k=padded_k, size_n=padded_n, num_bits=bits)

    zp = None
    if has_zp:
        zp_raw = torch.randint(0, 16, (ng, padded_n), device=device, dtype=torch.int32)
        zp = marlin_zero_points(zp_raw, size_k=ng, size_n=padded_n, num_bits=4)

    bias = None
    if use_bias:
        bias_raw = torch.randn(N, device=device, dtype=dtype) * 0.5
        bias = marlin_permute_bias(marlin_pad_dim(bias_raw, N, padded_n))

    return qtype, mw, sc, zp, bias, padded_k, padded_n


@pytest.mark.parametrize(
    ("qname", "group_size", "dtype", "use_bias"),
    [
        # Full quant-type & group-size matrix in BF16 (plus representative bias cases)
        ("fp8", -1, torch.bfloat16, False),
        ("fp8", 128, torch.bfloat16, True),
        ("u8b128", -1, torch.bfloat16, False),
        ("u8b128", 128, torch.bfloat16, True),
        ("u4b8", -1, torch.bfloat16, False),
        ("u4b8", 32, torch.bfloat16, False),
        ("u4b8", 64, torch.bfloat16, False),
        ("u4b8", 128, torch.bfloat16, True),
        ("u4_zp", -1, torch.bfloat16, True),
        ("u4_zp", 32, torch.bfloat16, False),
        ("u4_zp", 64, torch.bfloat16, False),
        ("u4_zp", 128, torch.bfloat16, False),
        # FP16 coverage across all 4 quant types + bias/no-bias
        ("fp8", -1, torch.float16, True),
        ("fp8", 128, torch.float16, False),
        ("u8b128", 128, torch.float16, True),
        ("u4b8", 32, torch.float16, False),
        ("u4b8", 128, torch.float16, True),
        ("u4_zp", 128, torch.float16, True),
    ],
)
def test_marlin_dequant_gemm_matches_marlin_cuda(qname, group_size, dtype, use_bias):
    torch.manual_seed(42)
    M, K, N = 512, 256, 256
    qtype, mw, sc, zp, bias, pk, pn = _build_marlin_inputs(
        qname, dtype, K, N, group_size, use_bias
    )
    x = torch.randn(M, pk, device="cuda", dtype=dtype) * 0.25
    ws = marlin_make_workspace_new(x.device)

    ref = torch.ops._C.marlin_gemm(
        x, None, mw, bias, sc, None, zp, ws, qtype.id, M, pn, pk, False, True, False
    )
    got = marlin_dequant_gemm(x, mw, bias, sc, zp, qtype.id, M, pn, pk)
    assert got is not None

    cos = F.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0)
    rel = (ref.float() - got.float()).norm() / (ref.float().norm() + 1e-8)
    assert cos.item() > 0.9999
    assert rel.item() < (0.01 if dtype == torch.bfloat16 else 0.002)


@pytest.mark.parametrize(("qname", "gs"), [("fp8", -1), ("u4b8", 64), ("u4_zp", 64)])
@pytest.mark.parametrize(("K", "N"), [(64, 128), (192, 256)])
def test_marlin_dequant_k_multiple_of_64_not_128(qname, gs, K, N):
    """Verify Marlin (N%128, K%64) shapes where K is not divisible by 128."""
    torch.manual_seed(11)
    M = 64
    dtype = torch.bfloat16
    qtype, mw, sc, zp, bias, pk, pn = _build_marlin_inputs(qname, dtype, K, N, gs, True)
    assert pk == K and pn == N
    x = torch.randn(M, pk, device="cuda", dtype=dtype) * 0.25
    ws = marlin_make_workspace_new(x.device)

    ref = torch.ops._C.marlin_gemm(
        x, None, mw, bias, sc, None, zp, ws, qtype.id, M, pn, pk, False, True, False
    )
    got = marlin_dequant_gemm(x, mw, bias, sc, zp, qtype.id, M, pn, pk)
    assert got is not None
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("qname", ["fp8", "u4b8", "u4_zp"])
@pytest.mark.parametrize("use_bias", [False, True])
def test_marlin_dequant_gemm_n_chunked_matches_marlin_cuda(
    monkeypatch, qname, use_bias
):
    """Force N-chunking with both full and remainder chunks (128 + 128 + 64 = 320)."""
    torch.manual_seed(19)
    M, K, N = 128, 256, 320
    dtype = torch.bfloat16
    qtype, mw, sc, zp, bias, pk, pn = _build_marlin_inputs(
        qname, dtype, K, N, 128, use_bias
    )
    # Force chunk_n == 128 so N=320 runs 3 chunks (128, 128, 64).
    monkeypatch.setattr(marlin_dequant_mod, "_MAX_DEQUANT_SCRATCH_BYTES", pk * 128 * 2)
    x = torch.randn(M, pk, device="cuda", dtype=dtype) * 0.25
    ws = marlin_make_workspace_new(x.device)

    ref = torch.ops._C.marlin_gemm(
        x, None, mw, bias, sc, None, zp, ws, qtype.id, M, pn, pk, False, True, False
    )
    got = marlin_dequant_gemm(x, mw, bias, sc, zp, qtype.id, M, pn, pk)
    assert got is not None
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_marlin_dequant_fp8_subnormals_and_extremes(dtype):
    """Verify FP8 subnormals (0x01..0x07), +/-0, and max finite (+/-448) parity."""
    K, N = 128, 128
    # Build all 240 valid finite FP8 E4M3 codes (excluding NaNs 0x7F / 0xFF).
    valid_bytes = torch.tensor(
        [b for b in range(256) if (b & 0x7F) != 0x7F], dtype=torch.uint8, device="cuda"
    )
    grid_bytes = valid_bytes[
        (torch.arange(K * N, device="cuda") % valid_bytes.numel())
    ].view(K, N)
    w_fp8 = grid_bytes.view(torch.float8_e4m3fn)
    qw = pack_fp8_to_int32(w_fp8, size_k_first=True)
    mw = ops.gptq_marlin_repack(qw, size_k=K, size_n=N, num_bits=8)

    sc_raw = torch.full((1, N), 0.01, device="cuda", dtype=dtype)
    sc = fp8_fused_exponent_bias_into_scales(
        marlin_permute_scales(sc_raw, size_k=K, size_n=N, group_size=-1)
    )
    x = torch.eye(K, device="cuda", dtype=dtype)
    ws = marlin_make_workspace_new(x.device)

    ref = torch.ops._C.marlin_gemm(
        x,
        None,
        mw,
        None,
        sc,
        None,
        None,
        ws,
        scalar_types.float8_e4m3fn.id,
        K,
        N,
        K,
        False,
        True,
        False,
    )
    got = marlin_dequant_gemm(
        x, mw, None, sc, None, scalar_types.float8_e4m3fn.id, K, N, K
    )
    assert got is not None
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-4)


def test_should_use_marlin_dequant_gemm_gating(monkeypatch):
    """Pin architecture gating, M thresholds, and invalid-input guards on any GPU."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    K, N = 256, 256
    qtype8, mw8, sc8, _, bias8, pk, pn = _build_marlin_inputs(
        "fp8", dtype, K, N, 128, True
    )
    qtype4, mw4, sc4, _, _, _, _ = _build_marlin_inputs("u4b8", dtype, K, N, 128, False)
    empty_zp = marlin_make_empty(device)

    def _call(M, qtype, mw, sc, zp=None, bias=None, global_scale=None, zp_float=False):
        a = torch.empty((M, pk), device=device, dtype=dtype)
        return should_use_marlin_dequant_gemm(
            a=a,
            b_q_weight=mw,
            b_bias=bias,
            b_scales=sc,
            global_scale=global_scale,
            b_zeros=zp,
            b_q_type_id=qtype.id,
            size_m=M,
            size_n=pn,
            size_k=pk,
            is_zp_float=zp_float,
        )

    # Non-HBM GPUs (T4/A10/L4/L40S) must stay disabled.
    for cc in ((7, 5), (8, 6), (8, 9)):
        monkeypatch.setattr(
            current_platform,
            "get_device_capability",
            lambda _idx=0, c=cc: DeviceCapability(*c),
        )
        assert not _call(4096, qtype8, mw8, sc8, bias=bias8)
        assert not _call(4096, qtype4, mw4, sc4, zp=empty_zp)

    # SM80 (A100): 8-bit >= 1280, 4-bit >= 1536.
    monkeypatch.setattr(
        current_platform,
        "get_device_capability",
        lambda _idx=0: DeviceCapability(8, 0),
    )
    assert not _call(1279, qtype8, mw8, sc8, bias=bias8)
    assert _call(1280, qtype8, mw8, sc8, bias=bias8)
    assert not _call(1535, qtype4, mw4, sc4, zp=empty_zp)
    assert _call(1536, qtype4, mw4, sc4, zp=empty_zp)

    # SM90 / SM100 (H100 / B200): both 8-bit and 4-bit >= 768.
    for cc in ((9, 0), (10, 0)):
        monkeypatch.setattr(
            current_platform,
            "get_device_capability",
            lambda _idx=0, c=cc: DeviceCapability(*c),
        )
        assert not _call(767, qtype4, mw4, sc4, zp=empty_zp)
        assert _call(768, qtype4, mw4, sc4, zp=empty_zp)

    # Guard invalid bias, global_scale, float zero points, and wrong weight dtype.
    assert not _call(
        1024, qtype8, mw8, sc8, bias=torch.empty(0, device=device, dtype=dtype)
    )
    assert not _call(
        1024,
        qtype8,
        mw8,
        sc8,
        global_scale=torch.ones(1, device=device, dtype=torch.float32),
    )
    assert not _call(1024, qtype4, mw4, sc4, zp=empty_zp, zp_float=True)
    assert not _call(1024, qtype8, mw8.to(torch.int16), sc8)


def test_marlin_hybrid_dispatch_workspace_lock_and_cudagraph():
    torch.manual_seed(7)
    device = torch.device("cuda")
    init_workspace_manager(device)

    # Non-tile-aligned K/N padded dimensions + FP8 & U4B8 end-to-end dispatch.
    K, N = 384, 320
    qtype8, mw8, sc8, _, bias8, pk8, pn8 = _build_marlin_inputs(
        "fp8", torch.bfloat16, K, N, 128, True
    )
    qtype4, mw4, sc4, _, bias4, pk4, pn4 = _build_marlin_inputs(
        "u4b8", torch.bfloat16, K, N, 128, False
    )
    empty_zp = marlin_make_empty(device)

    cc = torch.cuda.get_device_capability(device)
    expect_hybrid = cc == (8, 0) or cc[0] >= 9
    assert not should_use_marlin_dequant_gemm(
        torch.empty((16, pk8), device=device, dtype=torch.bfloat16),
        mw8,
        bias8,
        sc8,
        None,
        None,
        qtype8.id,
        16,
        pn8,
        pk8,
        False,
    )
    assert (
        should_use_marlin_dequant_gemm(
            torch.empty((1280, pk8), device=device, dtype=torch.bfloat16),
            mw8,
            bias8,
            sc8,
            None,
            None,
            qtype8.id,
            1280,
            pn8,
            pk8,
            False,
        )
        == expect_hybrid
    )
    assert (
        should_use_marlin_dequant_gemm(
            torch.empty((1536, pk4), device=device, dtype=torch.bfloat16),
            mw4,
            bias4,
            sc4,
            None,
            empty_zp,
            qtype4.id,
            1536,
            pn4,
            pk4,
            False,
        )
        == expect_hybrid
    )

    # Simulate profile_run (prefill M=1536) on both default and capture streams
    # -> lock() -> decode (M=4) -> prefill -> CUDA graph capture & replay.
    x_pref = torch.randn(1536, K, device=device, dtype=torch.bfloat16) * 0.2
    x_dec = torch.randn(4, K, device=device, dtype=torch.bfloat16) * 0.2
    out_pref8 = apply_fp8_marlin_linear(x_pref, mw8, sc8, None, N, K, bias8)
    out_pref4 = apply_gptq_marlin_linear(
        x_pref, mw4, sc4, empty_zp, None, qtype4, N, K, bias4
    )

    capture_stream = torch.cuda.Stream(device=device)
    x_cg = x_pref.clone()
    out_cg = torch.empty_like(out_pref8)
    with torch.cuda.stream(capture_stream):
        _ = apply_fp8_marlin_linear(x_cg, mw8, sc8, None, N, K, bias8)
    torch.accelerator.synchronize()

    ws_mgr = current_workspace_manager()
    ws_mgr.lock()
    try:
        # Decode after lock must succeed (marlin_locks registered during profile_run).
        out_dec8 = apply_fp8_marlin_linear(x_dec, mw8, sc8, None, N, K, bias8)
        out_dec4 = apply_gptq_marlin_linear(
            x_dec, mw4, sc4, empty_zp, None, qtype4, N, K, bias4
        )
        assert out_dec8.shape == (4, N) and out_dec4.shape == (4, N)
        assert not out_dec8.isnan().any() and not out_dec4.isnan().any()

        # CUDA graph capture & replay on the warmed capture stream.
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=capture_stream):
            out_cg.copy_(apply_fp8_marlin_linear(x_cg, mw8, sc8, None, N, K, bias8))
        x_cg.copy_(x_pref)
        g.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(out_cg, out_pref8, rtol=1e-3, atol=1e-3)
        assert out_pref4.shape == (1536, N)
    finally:
        ws_mgr.unlock()


def test_marlin_locked_smaller_workspace_falls_back_cleanly(monkeypatch):
    """If WorkspaceManager is locked with too little space, fall back to marlin_gemm."""
    torch.manual_seed(23)
    device = torch.device("cuda")
    init_workspace_manager(device)
    monkeypatch.setattr(
        current_platform,
        "get_device_capability",
        lambda _idx=0: DeviceCapability(9, 0),
    )

    K, N = 256, 256
    qtype8, mw8, sc8, _, bias8, _, _ = _build_marlin_inputs(
        "fp8", torch.bfloat16, K, N, 128, True
    )
    # Warm up only decode (M=4) so WorkspaceManager stays tiny and never allocates
    # the [256, 256] dequant scratch before lock().
    x_dec = torch.randn(4, K, device=device, dtype=torch.bfloat16) * 0.2
    _ = apply_fp8_marlin_linear(x_dec, mw8, sc8, None, N, K, bias8)

    ws_mgr = current_workspace_manager()
    ws_mgr.lock()
    try:
        x_pref = torch.randn(1024, K, device=device, dtype=torch.bfloat16) * 0.2
        out = apply_fp8_marlin_linear(x_pref, mw8, sc8, None, N, K, bias8)
        assert out.shape == (1024, N)
        assert not out.isnan().any()
    finally:
        ws_mgr.unlock()
