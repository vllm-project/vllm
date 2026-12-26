# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""T1 primitive tests for Qwen3.8-Flash-Next's FlyDSL device helpers against
the pure-torch float64 definitions in `common/specialized_decode/reference.py`
and `qwen4_exp/amd_specialized_decode/reference.py`."""

import math
from typing import Any

import pytest
import torch

from tests.models.common.specialized_decode import reference as R
from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("the wide kernels need ROCm", allow_module_level=True)

from vllm.platforms.rocm import on_gfx950  # noqa: E402

if not on_gfx950():
    pytest.skip("the wide kernels need gfx950 (MI355X)", allow_module_level=True)

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from tests.models.common.specialized_decode import bounds as B  # noqa: E402
from tests.models.common.specialized_decode import harness as H  # noqa: E402
from tests.models.common.specialized_decode import inputs as I  # noqa: E402
from tests.models.qwen4_exp.amd_specialized_decode import reference as ref  # noqa: E402
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common import ops  # noqa: E402
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import mx  # noqa: E402

_PKG = "vllm.models.qwen4_exp.amd.specialized_decode"
DEV, F32, I32 = I.DEV, I.F32, I.I32


def _run(key: str, fn: H.DeviceFn, n_out: int, *cols: torch.Tensor) -> torch.Tensor:
    return H.run(key, fn, n_out, *cols, package=_PKG)


def test_bf16_round() -> None:
    """`ops.bf16_round` on ties, carries, overflow to inf, subnormals, and
    random words: RNE, bit for bit."""
    hi = torch.arange(1 << 16, dtype=torch.int64)[:, None] << 16
    lo = torch.tensor([0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF])
    g = torch.Generator().manual_seed(0)
    rnd = torch.randint(-(1 << 31), 1 << 31, (1 << 20,), generator=g)
    a = torch.cat([(hi | lo).flatten(), rnd]).to(I32).view(F32).to(DEV)
    a = torch.where(torch.isnan(a), torch.zeros_like(a), a)
    got = _run("q4_bf16_round", lambda w: [H.i32(ops.bf16_round(H.f32(w)))], 1, a)
    want = I.bits(R.bf16_rne(a))
    I.assert_bit_exact(got[:, 0], want, "ops.bf16_round", a)


def test_mx_scale_code() -> None:
    """`mx.scale_code` on edge floats, zero, subnormals, and log-uniform
    magnitudes: bit-exact against `ref.mxfp4_scale_code`."""
    edges = I.edge_floats()
    edges = edges[torch.isfinite(edges) & (edges >= 0)]
    rnd = I.log_uniform(1 << 16, -126, 120, seed=1, signed=False)
    extra = torch.tensor([0.0, 1e-40, 2.0**-126], device=DEV, dtype=F32)
    amax = torch.cat([edges, rnd, extra])
    got = _run("q4_mx_scale_code", lambda w: [mx.scale_code(H.f32(w))], 1, amax)
    want = ref.mxfp4_scale_code(amax).to(I32).to(DEV)
    I.assert_bit_exact(got[:, 0], want, "mx.scale_code", amax)


def test_mx_quant_group() -> None:
    """`mx.quant_bf16_group` and `mx.quant_f32_group` on random groups and
    zero groups: bit-exact against pure-torch `ref.mxfp4_quant`."""
    rows = 1024
    g = torch.Generator(device=DEV).manual_seed(2)
    x_bf16 = (torch.randn(rows, 32, device=DEV, generator=g) * 4.0).to(torch.bfloat16)
    x_bf16[0] = 0.0
    x_f32 = x_bf16.float()

    want_bf_q, want_bf_s = ref.mxfp4_quant(x_bf16)
    codes = want_bf_s.view(-1).to(I32).to(DEV)
    bf_words = x_bf16.view(I32)
    got_bf = _run(
        "q4_mx_quant_bf16",
        lambda *args: mx.quant_bf16_group(args[:16], args[16]),
        4,
        bf_words,
        codes,
    )
    I.assert_bit_exact(
        got_bf.view(torch.uint8),
        want_bf_q.to(DEV),
        "mx.quant_bf16_group",
        x_bf16.float(),
    )

    got_f32 = _run(
        "q4_mx_quant_f32",
        lambda *args: mx.quant_f32_group([H.f32(w) for w in args[:32]], args[32]),
        4,
        x_f32,
        codes,
    )
    I.assert_bit_exact(
        got_f32.view(torch.uint8),
        want_bf_q.to(DEV),
        "mx.quant_f32_group",
        x_f32,
    )


def _sigmoid_rounding(rounding: B.RoundingModel, x: torch.Tensor) -> torch.Tensor:
    exponent = rounding(x * -math.log2(math.e), 2 * B.F32_ROUNDOFF)
    denom = rounding(1 + rounding.transcendental(torch.exp2(exponent)))
    return rounding.transcendental(1 / denom)


def _silu_rounding(rounding: B.RoundingModel, x: torch.Tensor) -> torch.Tensor:
    return rounding(x * _sigmoid_rounding(rounding, x))


def _softplus_rounding(rounding: B.RoundingModel, x: torch.Tensor) -> torch.Tensor:
    exponent = rounding(x * math.log2(math.e), 2 * B.F32_ROUNDOFF)
    grown = rounding.transcendental(torch.exp2(exponent))
    log2_val = rounding(torch.log2(rounding(1 + grown)), B.TRANSCENDENTAL_RELATIVE)
    sp = rounding(log2_val * math.log(2), 2 * B.F32_ROUNDOFF)
    return torch.where(x > 20.0, x, sp)


@pytest.mark.parametrize(
    "name, dev_fn, ref_fn, slack",
    [
        ("sigmoid", ops.sigmoid, _sigmoid_rounding, 1.0),
        ("silu", ops.silu, _silu_rounding, 1.0),
        ("softplus", ops.softplus, _softplus_rounding, 1.5),
    ],
)
def test_transcendental_ops(name: str, dev_fn: Any, ref_fn: Any, slack: float) -> None:
    """`ops.sigmoid`, `ops.silu`, and `ops.softplus` within `RoundingModel`
    bounds against float64."""
    x = I.mixed_floats(1 << 16, -25.0, 25.0, (-20, 4), seed=3)
    got = _run(
        f"q4_op_{name}",
        lambda w: [H.i32(dev_fn(H.f32(w)))],
        1,
        x,
    )[:, 0].view(F32)

    rounding = B.RoundingModel()
    x_f64 = x.double()
    expected = ref_fn(rounding, x_f64)
    bound = slack * rounding.bound(expected) + B.transcendental_bound(expected)
    err = (got.double() - expected).abs()
    assert bool((err <= bound).all()), (
        f"ops.{name}: max err {(err / bound.clamp(min=1e-30)).max().item():.2f}x bound"
    )
