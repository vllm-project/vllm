# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx942 bf16 MFMA the Ergo mono kernels call, against a float64 product.

Lane layout matches `deepseek_v41.amd.mono.common.gfx942.mfma_bf16_k32`: lane l
holds A row l % 16 and B column l % 16, K 8 (l // 16) .. + 8. The four
accumulator values are C rows 4 (l // 16) .. + 3 of that column.
"""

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
from flydsl.expr.typing import Int64, T  # noqa: E402

from vllm.models.deepseek_v41.amd.mono.attention.device import rsrc  # noqa: E402
from vllm.models.ergo.amd.mono.ops import mfma_bf16  # noqa: E402


def _ld(ptr, i, n=1):
    v = bo.buffer_load(rsrc(ptr), i, vec_width=n, dtype=T.i32)
    return fx.Int32(v) if n == 1 else fx.Vector(v)


def _st(v, ptr, i):
    bo.buffer_store(v, rsrc(ptr), i)


def _launch():
    @flyc.kernel(name="ergo_mfma_bf16_gfx942", known_block_size=[64, 1, 1])
    def kern(ab: Int64, out: Int64):
        lane = fx.thread_idx.x
        a = _ld(ab, 4 * lane, 4).bitcast(fx.BFloat16)
        b = _ld(ab, 256 + 4 * lane, 4).bitcast(fx.BFloat16)
        cc = mfma_bf16(a, b, fx.Vector.filled(4, 0.0, fx.Float32))
        _st(cc.bitcast(fx.Int32), out, 4 * lane)

    @flyc.jit
    def launch(ab: Int64, out: Int64):
        kern(ab, out).launch(grid=(1,), block=(64,))

    return launch


def test_mfma_bf16_matches_float64():
    torch.manual_seed(0)
    a = torch.randn(16, 32, device="cuda").bfloat16()
    b = torch.randn(16, 32, device="cuda").bfloat16()
    a_l = a.view(16, 4, 8).permute(1, 0, 2).reshape(64, 8)
    b_l = b.view(16, 4, 8).permute(1, 0, 2).reshape(64, 8)
    ab = torch.cat([a_l.reshape(-1), b_l.reshape(-1)]).contiguous()
    out = torch.zeros(256, device="cuda", dtype=torch.int32)
    _launch()(ab.data_ptr(), out.data_ptr())
    torch.accelerator.synchronize()
    cc = out.view(torch.float32).view(4, 16, 4)
    got = cc.permute(0, 2, 1).reshape(16, 16).double()
    err = (got - a.double() @ b.double().t()).abs().max().item()
    assert err < 1e-4
