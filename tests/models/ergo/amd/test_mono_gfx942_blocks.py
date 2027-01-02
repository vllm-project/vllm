# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx942 building blocks of the Ergo mono launch's routed experts, one
wave each, against float64: the MXFP4 x MXFP8 block on the FP8 MFMA with
the checkpoint's weight rows in place and the activation rows' step order,
the MXFP8 conversion of an activation, and the MXFP8 -> bf16 dequant."""

import pytest
import torch

from vllm.platforms import current_platform


def _on_gfx942() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx942

    return on_gfx942()


if not _on_gfx942():
    pytest.skip("the gfx942 mono kernels need a gfx942 GPU", allow_module_level=True)

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

import flydsl.compiler as flyc  # noqa: E402
import flydsl.expr as fx  # noqa: E402
from aiter.ops.flydsl.kernels import buffer_ops as bo  # noqa: E402
from flydsl.expr import range_constexpr  # noqa: E402
from flydsl.expr.typing import Int64, T  # noqa: E402

from tests.models.common.specialized_decode import reference as R  # noqa: E402
from vllm.models.ergo.amd.mono import layout as L  # noqa: E402
from vllm.models.ergo.amd.mono import weights942 as W  # noqa: E402
from vllm.models.ergo.amd.mono.common import gfx942 as G  # noqa: E402
from vllm.models.ergo.amd.mono.ops import rsrc  # noqa: E402

STEPS = 2  # 128-K steps of the GEMV
K = 128 * STEPS
TOKENS = 16


def _ld(ptr, i, n=1, f32=False):
    v = bo.buffer_load(rsrc(ptr), i, vec_width=n, dtype=T.f32 if f32 else T.i32)
    return fx.Vector(v) if n > 1 else v


def _gemv_launch():
    @flyc.kernel(name="ergo_fp4_block_gfx942", known_block_size=[64, 1, 1])
    def kern(w: Int64, ws: Int64, x: Int64, xs: Int64, out: Int64):
        lane = fx.thread_idx.x
        g, t = lane // 16, lane % 16
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        # rows 4 g + q: a dword a step, a byte a block
        codes = [_ld(ws, (4 * g + q) * (K // 128), STEPS) for q in range(4)]
        for st in range_constexpr(STEPS):
            tile = [_ld(w, L.fp4_row_dword(t, K, st, b, g)) for b in range(4)]
            at = (t * K + st * 128 + 32 * g) // 4
            lo, hi = _ld(x, at, 4), _ld(x, at + 4, 4)
            xw = fx.Int32(_ld(xs, t * (K // 128) + st))
            for b in range_constexpr(4):
                xv = lo if b < 2 else hi
                bx = G.pair_i64(xv[2 * (b % 2)], xv[2 * (b % 2) + 1])
                fa = [G.code_f32(codes[q][st], b) for q in range(4)]
                acc = G.fp4_block(acc, tile[b], bx, fa, G.code_f32(xw, b))
            acc = G.pin_acc(acc)
        acc = acc * fx.Float32(G.BLOCK_GAIN)
        bo.buffer_store(acc.bitcast(fx.Int32), rsrc(out), 4 * lane)

    @flyc.jit
    def launch(w: Int64, ws: Int64, x: Int64, xs: Int64, out: Int64):
        kern(w, ws, x, xs, out).launch(grid=(1,), block=(64,))

    return launch


def _mxfp8(x: torch.Tensor):
    """`[rows, K]` float -> (OCP e4m3 values as float64, e8m0 codes `[rows, K /
    32]`): the launch's rule (`boundary.e8m0`, then RNE)."""
    amax = x.abs().view(x.shape[0], -1, 32).amax(-1)
    codes = R.ceil_code(R.f32_rne(amax.double() * R.f32_rne(torch.tensor(1 / 448))))
    codes = codes.clamp(min=1)
    scale = R.e8m0(codes).repeat_interleave(32, -1)
    return R.to_e4m3_rne(x.double() / scale, fnuz=False), codes


def _ocp_bytes(values: torch.Tensor) -> torch.Tensor:
    """Exact OCP e4m3 values -> their bytes."""
    return values.float().to(torch.float8_e4m3fn).view(torch.uint8)


def test_fp4_block_matches_float64():
    torch.manual_seed(0)
    dev = "cuda"
    w = torch.randint(0, 256, (1, 16, K // 2), dtype=torch.uint8, device=dev)
    ws = torch.randint(110, 125, (1, 16, K // 32), dtype=torch.uint8, device=dev)
    x = torch.randn(TOKENS, K, device=dev) * torch.exp2(
        torch.randint(-12, 6, (TOKENS, K // 32), device=dev).repeat_interleave(32, -1)
    )
    x[0, :32] = 0  # a zero block
    x[1, 5] = -1e-30  # rounds to zero from below
    xq, xcodes = _mxfp8(x)
    xbytes = _ocp_bytes(xq)
    assert (xbytes.view(torch.float8_e4m3fn).double() == xq).all()
    # the launch's activation rows hold no -0
    xbytes = torch.where(xbytes == 0x80, torch.zeros_like(xbytes), xbytes)
    xrow = xbytes[:, W.step_index(K, dev)].contiguous()
    assert (W.activations_in_k_order(xrow) == xbytes).all()
    xs = xcodes.to(torch.uint8).contiguous()
    w[0, 0, :4] = 0x88  # -0 nibbles: the FNUZ NaN unless rewritten
    w[0, 3, 7] = 0x08
    before = R.dequant_mxfp4(w[0], ws[0])
    wc = W.fp4_in_place(w)
    assert wc.data_ptr() == w.data_ptr()
    assert not ((w & 0x0F == 0x08) | (w & 0xF0 == 0x80)).any()
    assert (R.dequant_mxfp4(w[0], ws[0]) == before).all()
    out = torch.zeros(64 * 4, dtype=torch.int32, device=dev)
    _gemv_launch()(
        wc.data_ptr(), ws.data_ptr(), xrow.data_ptr(), xs.data_ptr(), out.data_ptr()
    )
    torch.accelerator.synchronize()
    # lane (g, t) holds rows 4 g + q of column t
    got = out.view(torch.float32).view(4, 16, 4).permute(0, 2, 1).reshape(16, 16)
    wd = R.dequant_mxfp4(w[0], ws[0])
    xd = xq * R.e8m0(xcodes).repeat_interleave(32, -1)
    want = wd @ xd.t()
    scale = wd.abs() @ xd.abs().t()
    err = ((got.double() - want).abs() / scale.clamp(min=1e-30)).max().item()
    assert err < 1e-6, err


def _quant_launch():
    @flyc.kernel(name="ergo_fp8x2_ocp_gfx942", known_block_size=[64, 1, 1])
    def kern(x: Int64, codes: Int64, out: Int64):
        lane = fx.thread_idx.x
        v = _ld(x, 2 * lane, 2, f32=True)
        code = fx.Int32(_ld(codes, lane))
        word = G.fp8x2_ocp(v[0], v[1], code)
        bf = G.ocp2_bf16(word, G.code_f32(code, 0), False)
        bo.buffer_store(word, rsrc(out), lane)
        bo.buffer_store(bf, rsrc(out), 64 + lane)

    @flyc.jit
    def launch(x: Int64, codes: Int64, out: Int64):
        kern(x, codes, out).launch(grid=(1,), block=(64,))

    return launch


def test_fp8x2_ocp_matches_the_ocp_rounding():
    torch.manual_seed(1)
    dev = "cuda"
    codes = torch.randint(100, 140, (64,), dtype=torch.int32, device=dev)
    scale = R.e8m0(codes)
    x = (torch.randn(64, 2, device=dev).double() * 200 * scale[:, None]).float()
    # zeros of both signs, values that round to zero, ties, and saturation
    edge = [
        (0.0, -0.0),
        (2.0**-10, -(2.0**-10)),
        (448.0, -448.0),
        (470.0, -1e6),
        (449.0, -464.0),
        (2.0**-9, -(2.0**-9)),
        (1.5 * 2.0**-9, -2.5 * 2.0**-9),
        (0.49 * 2.0**-9, -0.51 * 2.0**-9),
        (-0.49 * 2.0**-9, -(2.0**-40)),
    ]
    for i, pair in enumerate(edge):
        x[i] = (torch.tensor(pair, device=dev).double() * scale[i]).float()
    out = torch.zeros(128, dtype=torch.int32, device=dev)
    _quant_launch()(x.data_ptr(), codes.data_ptr(), out.data_ptr())
    torch.accelerator.synchronize()
    got = out[:64].view(torch.uint8).view(64, 4)[:, :2]
    assert (out[:64] >> 16 == 0).all()
    # no -0 (the FNUZ NaN) and no OCP NaN
    assert not ((got == 0x80) | (got & 0x7F == 0x7F)).any(), got
    want = R.to_e4m3_rne(x.double() / scale[:, None], fnuz=False)
    have = got.contiguous().view(torch.float8_e4m3fn).double()
    assert (have == want).all(), (have - want).abs().max()
    # the bf16 dequant is exact (an e4m3 value times a power of two)
    bf = out[64:].view(torch.bfloat16).view(64, 2).double()
    assert (bf == want * scale[:, None]).all()
