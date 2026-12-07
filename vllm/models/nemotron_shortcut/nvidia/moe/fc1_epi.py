# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact rewrites of FlashInfer's pre-FC2 GEMM1 epilogue.

The NVFP4 experts (NemotronShortcutCuteDslNvFp4Experts) run FlashInfer's
CuTe-DSL gather grouped GEMM with the pre-FC2 epilogue: per element
    v = bf16(acc * alpha); y = L * tanh.approx(div.full(v, L)); v = bf16(y);
    v = max(v, 0); v = bf16(v * v); out = bf16(v * w_route)
then the E4M3 block scale and the NVFP4 quantization. On full 128-row tiles
the epilogue's instruction stream, not the weight stream, sets the tile time,
and the tile is fixed (FlashInfer's pre-FC2 path takes the single-CTA 128x128
tile only), so the lever is the epilogue's instructions:
  p2div  div.full(v, L) as mul.rn(v, div.full(1, L)) for a power-of-two clamp
         L: 1 / L is exact, so the product is the quotient's bits (every
         non-NaN FP32 v, checked exhaustively in the unit test).
  afold  (implies p2div) the full-tile path folds 1 / L into alpha:
         bf16(acc * (alpha / L)) == bf16(acc * alpha) / L exactly, because a
         power-of-two scale commutes with both roundings away from the
         subnormal and overflow ends (checked for 2^-124 L <= |acc * alpha| <
         2^127 min(1, L); accumulators of FP4 x E4M3 products times the
         experts' alphas stay far inside).
  pk     the FP32 multiplies as packed mul.f32x2 pairs (two IEEE round-to-
         nearest products per instruction: the same bits).
  bfch   bf16(y) -> max(., 0) -> bf16(v * v) on packed BF16 pairs
         (cvt.rn.bf16x2, max.bf16x2, mul.rn.bf16x2): the square of a BF16 value
         is exact in FP32, so one BF16 rounding of the exact product is the
         same as FP32-then-BF16 (for |v| >= 2^-60; checked exhaustively).
Every other operation, its order and its rounding stay FlashInfer's. `install`
replaces the epilogue method of FlashInfer's kernel class in this process,
before any GEMM1 is compiled, and only when the kernel module's source is the
one the rewrites were written against (KERNEL_FILE_SHA256); otherwise
FlashInfer's epilogue runs unchanged.
"""

import functools
import hashlib
import importlib
import inspect
import math
from typing import cast

from vllm.logger import init_logger

logger = init_logger(__name__)

OPTIONS = ("p2div", "afold", "pk", "bfch")
# sha256[:16] of the source file of the FlashInfer kernel module the rewrites
# were written and checked against.
KERNEL_FILE_SHA256 = "a088d75c6284ab8b"
_KERNEL_MODULE = (
    "flashinfer.fused_moe.cute_dsl.blackwell."
    "blockscaled_contiguous_gather_grouped_gemm_act_fusion"
)
_WRAPPER_MODULE = (
    "flashinfer.fused_moe.cute_dsl."
    "blockscaled_contiguous_gather_grouped_gemm_act_fusion"
)
# PTX of the packed BF16 step (bfch): round a pair to BF16, relu, square with one
# BF16 rounding, widen both halves back to FP32 (low half = first value).
BFCH_ASM = (
    "{ .reg .b32 p, z; cvt.rn.bf16x2.f32 p, $3, $2; mov.b32 z, 0; "
    "max.bf16x2 p, p, z; mul.rn.bf16x2 p, p, p; "
    "shl.b32 $0, p, 16; and.b32 $1, p, 0xffff0000; }"
)
MUL_RN_ASM = "mul.rn.f32 $0, $1, $2;"


def _is_power_of_two(x: float) -> bool:
    return x > 0 and math.isfinite(x) and math.frexp(x)[0] == 0.5


@functools.cache
def kernel_modules():
    """FlashInfer's GEMM1 kernel module and its wrapper module, or None when
    the kernel module is missing or not the one the rewrites were written
    against."""
    try:
        kernel = importlib.import_module(_KERNEL_MODULE)
        wrapper = importlib.import_module(_WRAPPER_MODULE)
        # A module without a source file (None) fails in open() and is
        # reported below like a missing module.
        with open(cast(str, inspect.getsourcefile(kernel)), "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()[:16]
        kernel.BlockScaledContiguousGatherGroupedGemmKernel._pre_fc2_act  # noqa: B018
        wrapper._gather_kernel_cache  # noqa: B018
    except Exception as e:
        logger.info(
            "Nemotron Shortcut MoE: FlashInfer's GEMM1 epilogue is used as is "
            "(kernel module unavailable: %r)",
            e,
        )
        return None
    if sha != KERNEL_FILE_SHA256:
        logger.info(
            "Nemotron Shortcut MoE: FlashInfer's GEMM1 epilogue is used as is "
            "(kernel module sha256 %s, the rewrites were checked against %s)",
            sha,
            KERNEL_FILE_SHA256,
        )
        return None
    return kernel, wrapper


def install(clamp: float) -> tuple[str, ...]:
    """Rewrite FlashInfer's pre-FC2 epilogue for experts whose soft clamp is
    `clamp`, for the whole process. Returns the rewrites in effect: none
    without the expected kernel module, no p2div / afold for a clamp that is
    not a power of two."""
    modules = kernel_modules()
    if modules is None:
        return ()
    kernel, wrapper = modules
    cls = kernel.BlockScaledContiguousGatherGroupedGemmKernel
    exact = OPTIONS if _is_power_of_two(clamp) else ("pk", "bfch")
    current = getattr(cls._pre_fc2_act, "rewrites", None)
    if current is not None:
        if not set(current) <= set(exact):
            raise ValueError(
                f"FlashInfer's pre-FC2 epilogue was rewritten with {current} for "
                f"another clamp; they are not exact for clamp {clamp}"
            )
        return current
    patched = make_pre_fc2_act(kernel, **dict.fromkeys(exact, True))
    patched.__wrapped__ = cls._pre_fc2_act  # type: ignore[attr-defined]
    patched.rewrites = exact  # type: ignore[attr-defined]
    cls._pre_fc2_act = patched
    # Kernels compiled before the patch (none in a normal start: the experts are
    # built before any forward) would keep the old epilogue: recompile them.
    wrapper._gather_kernel_cache.clear()
    logger.info(
        "Nemotron Shortcut MoE: FlashInfer's pre-FC2 GEMM1 epilogue rewritten (%s)",
        ", ".join(exact),
    )
    return exact


def make_pre_fc2_act(K, p2div=False, afold=False, pk=False, bfch=False):
    """FlashInfer's _pre_fc2_act (kernel module K) with the selected rewrites."""
    import cutlass
    import cutlass.cute as cute

    p2div = p2div or afold

    @K.dsl_user_op
    def _mul_rn_f32(a, b, *, loc=None, ip=None):
        # One IEEE round-to-nearest product, pinned as PTX (no ftz, no contraction).
        return K._f32_asm(MUL_RN_ASM, a, b, loc=loc, ip=ip)

    @K.dsl_user_op
    def _bf16_relu_sq_x2(a, b, *, loc=None, ip=None):
        return K._f32x2_asm(BFCH_ASM, a, b, loc=loc, ip=ip)

    def _pre_fc2_act(self, xs, alpha_val, clamp_limit, route_weight, staged=False):
        """FlashInfer's _pre_fc2_act with the selected rewrites."""
        assert len(xs) % 2 == 0
        n = len(xs)

        def mul(a, b):
            if not pk:
                return [x * y for x, y in zip(a, b)]
            out = []
            for j in range(0, n, 2):
                out.extend(
                    cute.arch.mul_packed_f32x2((a[j], a[j + 1]), (b[j], b[j + 1]))
                )
            return out

        def rnd(vs):
            out = []
            for j in range(0, len(vs), 2):
                out.extend(K._round_to_bf16x2(vs[j], vs[j + 1]))
            return out

        if p2div:
            # 1 / L is exact for a power of two (checked on the host).
            inv = K._div_full_f32(cutlass.Float32(1.0), clamp_limit)
        if afold and not staged:
            # bf16(acc * alpha / L): the same bits as bf16(acc * alpha) / L.
            d = rnd(mul(xs, [cutlass.Float32(alpha_val) * inv] * n))
        else:
            v = list(xs) if staged else rnd(mul(xs, [cutlass.Float32(alpha_val)] * n))
            if p2div:
                d = mul(v, [inv] * n) if pk else [_mul_rn_f32(x, inv) for x in v]
            else:
                d = [K._div_full_f32(x, clamp_limit) for x in v]
        y = mul([clamp_limit] * n, [K._tanh_approx_f32(x) for x in d])
        if bfch:
            v = []
            for j in range(0, n, 2):
                v.extend(_bf16_relu_sq_x2(y[j], y[j + 1]))
        else:
            v = rnd(y)
            v = [cute.arch.fmax(x, cutlass.Float32(0.0)) for x in v]
            v = rnd(mul(v, v))
        return rnd(mul(v, [route_weight] * n))

    return _pre_fc2_act
