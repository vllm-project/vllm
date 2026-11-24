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
