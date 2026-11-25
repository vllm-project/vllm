# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4 ROCm sequence parallelism: row split, fp8 seam kernel exactness,
and the route-fold capture contract."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

H = 7168

gpu = pytest.mark.skipif(
    not (current_platform.is_rocm() and torch.cuda.is_available()),
    reason="needs a ROCm GPU",
)


def _seam():
    from vllm.models.deepseek_v4.amd import seq_parallel_seam

    return seq_parallel_seam


@pytest.mark.parametrize("m", [1024, 1025, 1039, 4097, 16384])
def test_step_rows_cover_and_pad(m):
    """The 8 ranks' slices tile [0, M), zero-padded to the row alignment, and
    every rank owns a real row."""
    seam = _seam()
    align = seam.SeqParallelSeamComm.row_alignment(H)
    steps = [
        seam.SeqParallelStep(SimpleNamespace(rank=r, row_align=align), m)
        for r in range(8)
    ]
    t = torch.arange(m, dtype=torch.float32)[:, None].repeat(1, 3)
    rows = torch.cat([st.rows(t) for st in steps])
    mp = steps[0].mp
    assert mp % align == 0 and m <= mp < m + align and rows.shape[0] == mp
    assert torch.equal(rows[:m], t) and (rows[m:] == 0).all()
    assert all(min(st.start + st.s, m) > st.start for st in steps)


def _rows(m: int, seed: int, edge: bool) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, H, device="cuda", generator=g)
    if edge:
        x[:, 0:128] = 0.0  # an all-zero group
        x[:, 130] = 3e4  # one outlier in a group
        x[:, 256:384] = 1e-35  # tiny values
        x[:, 384:512] = 3.0e38  # near the bf16 maximum
    return x.to(torch.bfloat16).contiguous()


def _torch_pack_ref(x: torch.Tensor):
    xf = x.float().view(x.shape[0], -1, 128)
    s = torch.clamp(xf.abs().amax(dim=-1), min=1e-12) * (1.0 / 448.0)
    return (xf / s[..., None]).to(torch.float8_e4m3fn).view(x.shape[0], -1), s


@gpu
@pytest.mark.parametrize("edge", [False, True])
@pytest.mark.parametrize("m", [1, 1001, 2048])
def test_fp8_pack_and_handoff(m, edge):
    """Pack == torch's 1x128 quant, and AITER's requant of the dequantized rows
    reproduces it (groups above AITER's amax floor)."""
    from vllm._aiter_ops import rocm_aiter_ops

    seam = _seam()
    x = _rows(m, m * 31 + edge, edge)
    p = seam.fp8_1x128_quant_pack(x)
    assert p.shape == (m, seam.packed_row_bytes(H)) and p.dtype == torch.uint8
    q = p[:, :H].contiguous()
    s = p[:, H:].contiguous().view(torch.float32)
    qr, sr = _torch_pack_ref(x)
    assert torch.equal(s.view(torch.int32), sr.view(torch.int32))
    assert torch.equal(q, qr.view(torch.uint8))

    d = seam.fp8_1x128_dequant(p, H)
    q2, s2 = rocm_aiter_ops.group_fp8_quant(d, transpose_scale=True)
    # transpose_scale=True: logical [m, H/128], memory [H/128, m].
    s2 = s2.contiguous().view(-1).view(H // 128, m).t()
    assert torch.equal(q2.contiguous().view(torch.uint8), q)
    big = d.float().view(m, -1, 128).abs().amax(-1) >= 1e-10
    assert torch.equal(s2[big].contiguous().view(torch.int32), s[big].view(torch.int32))


@gpu
@pytest.mark.parametrize("edge", [False, True])
@pytest.mark.parametrize("m", [1, 1001, 2048])
def test_moe_codes_match_aiter_mxfp8(m, edge):
    """MXFP8 codes from the packed rows == AITER's per-1x32 quant of the
    dequantized rows."""
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_mx_quant_hip

    seam = _seam()
    x = _rows(m, m * 13 + edge, edge)
    gat = seam.fp8_1x128_quant_pack(x)
    st = torch.empty(H // 128, m, dtype=torch.float32, device="cuda")
    y = torch.empty(m, H, dtype=torch.float8_e4m3fn, device="cuda")
    e = torch.empty(m, H // 32, dtype=torch.uint8, device="cuda")
    seam._fp8_1x128_codes_mx[(m, H // 128 // seam._GB)](
        gat, st, y, e, m, H, gat.shape[1], seam._GB, num_warps=2
    )
    y2, e2 = per_1x32_mx_quant_hip(
        seam.fp8_1x128_dequant(gat, H),
        quant_dtype=dtypes.fp8,
        scale_type=dtypes.fp8_e8m0,
        shuffle=False,
    )
    assert torch.equal(e, e2.contiguous().view(torch.uint8)[:m, : H // 32])
    assert torch.equal(y.view(torch.uint8), y2.contiguous().view(torch.uint8))


def test_route_capture_hands_over_opus_rows():
    """The capture takes OPUS per-slot rows of the step's row count via
    scatter_intermediate and refuses anything else."""
    seam = _seam()
    rows = object()
    handed: dict = {"route_out": rows, "topk": 6, "M": 4096, "model_dim": H}

    def run(x, a1_scale, stage2_extra=None):
        assert stage2_extra is not None
        stage2_extra["scatter_intermediate"].update(handed)
        return x

    with seam.sp_route_capture(4096, enabled=True) as cap:
        seam.sp_fused_moe_input_hook(torch.empty(0), run)
    assert cap.route == (rows, 6)

    with seam.sp_route_capture(4096, enabled=True) as cap:
        pass  # stage 2 reduced as usual
    assert cap.route is None

    for bad in ({"route_out": rows, "topk": 6, "M": 2048}, {"out": rows}):
        handed.clear()
        handed.update(bad)
        with (
            pytest.raises(RuntimeError),
            seam.sp_route_capture(4096, enabled=True),
        ):
            seam.sp_fused_moe_input_hook(torch.empty(0), run)
    # The capture is disarmed after an error.
    assert seam.sp_fused_moe_input_hook(torch.empty(0), lambda *a: None) is None
