# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K7: the DEP decode step's dense GEMMs at decode row counts (swap-AB: the weight is
the MMA-M operand, all of the step's rows one MMA-N tile, split-K over a cluster of up
to 8 CTAs), and the per-shape engine tables that route them.

BF16 (`k7_bf.K7SplitKGemm`): a `PreparedProjection` prepared while the DEP decode step
builds its layers (inside `dep_gemms()`) looks up its weight shape and each row count
in `BF_TABLE` and runs that engine instead of its own split-K tactic.

MXFP8 (W8A8: the NVFP4 checkpoint's KDA and shared-expert linears):
`k7_mx_kernel.K7MxSplitKGemmKernel`, adapted from FlashInfer 0.7.4's block-scaled
split-K kernel. Inputs are FlashInfer's MXFP8 linear operands: E4M3 activations [M, K]
with 128x4-swizzled UE8M0 scales (mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True))
and the weight as FlashInferCutedslMxfp8LinearKernel stores it ([K, N] column-major
view of an [N, K] row-major E4M3 tensor, swizzled [N, K/32] scales). Each CTA
accumulates an exact K range in FP32 with the same tcgen05 block-scaled MMA as
FlashInfer's kernels; the subtile owner sums the peers' FP32 partials in cluster-rank
order and rounds once. The MXFP8 linears the DEP decode build tags (`dep_decode`)
look up `MX_TABLE` in FlashInferCutedslMxfp8LinearKernel.apply_weights.

Every engine accumulates in FP32 and rounds once; only the split-K summation order
differs. `VLLM_KIMI_K3_DEP_SPLITK_GEMMS=0` leaves every table unused.
"""

import contextlib
import os
from functools import cache

import torch

import vllm.envs as envs

_DEP_SCOPE = False


@contextlib.contextmanager
def dep_gemms():
    """The scope of the DEP decode build: GEMMs prepared inside it take this
    module's engine tables (unless VLLM_KIMI_K3_DEP_SPLITK_GEMMS=0)."""
    global _DEP_SCOPE
    prev, _DEP_SCOPE = _DEP_SCOPE, envs.VLLM_KIMI_K3_DEP_SPLITK_GEMMS
    try:
        yield
    finally:
        _DEP_SCOPE = prev


# ---------------------------------------------------------------- MXFP8 (k7_mx_kernel)

_MX_CACHE: dict = {}
_MX_ALPHA: dict = {}


def _mx_compiled(tile_n, split, out_dtype, sf_m, sf_n, sf_k):
    import cutlass
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import _compile_block_scaled_gemm

    from .k7_mx_kernel import K7MxSplitKGemmKernel

    key = ("k7mx", 32, (128, tile_n), split, out_dtype)
    c_dtype = {torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16}[
        out_dtype
    ]
    compiled, _ = _compile_block_scaled_gemm(
        _MX_CACHE,
        key,
        lambda: K7MxSplitKGemmKernel(32, (128, tile_n), split, True),
        ab_cutlass_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        c_cutlass_dtype=c_dtype,
        ab_assumed_align=16,
        cluster_shape_mn=(1, 1),
        swap_ab=True,
        sf_m=sf_m,
        sf_n=sf_n,
        sf_k=sf_k,
        batch_size=1,
        cluster_shape_k=split,
    )
    return compiled


def mx_tile(m):
    return next(t for t in (8, 16, 32, 64, 128, 192, 256) if t >= m)


def mx_mm(
    a,
    b,
    a_descale,
    b_descale,
    out_dtype=torch.bfloat16,
    *,
    split,
    tile_n=None,
    out=None,
):
    """`a` [M, K] E4M3 (row-major), `b` [K, N] E4M3 (column-major view), FlashInfer
    swizzled scales; returns [M, N] in `out_dtype` (M <= 256)."""
    m, k = a.shape
    n = b.shape[1]
    tile_n = tile_n or mx_tile(m)
    sf_m, sf_n, sf_k = (n + 127) // 128, (m + 127) // 128, (k // 32 + 3) // 4
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=out_dtype)
    fn = _mx_compiled(tile_n, split, out_dtype, sf_m, sf_n, sf_k)
    alpha = _MX_ALPHA.get(a.device)
    if alpha is None:
        alpha = _MX_ALPHA[a.device] = torch.ones(
            1, dtype=torch.float32, device=a.device
        )
    fn(
        b.T,
        a,
        out.as_strided(out.shape, (1, out.shape[0])),
        sf_m,
        sf_n,
        sf_k,
        b_descale.data_ptr(),
        a_descale.data_ptr(),
        alpha,
    )
    return out


# MXFP8 engine per (N, K) weight shape: [(max rows, engine, split), ...] as BF_TABLE.
# Engines: "k7" (K7MxSplitKGemmKernel at that split, the token tile rounded up from the
# row count), "cublaslt" (torch._scaled_mm with the same block-scaled operands, FP32
# accumulation: bitwise equal to FlashInfer's cute-dsl kernel at most shapes, else
# within 1 BF16 ulp) and "stock" (FlashInfer's kernel). cuDNN is not used: FlashInfer
# builds its plans lazily and refuses to during CUDA-graph capture. Picked from
# cold-weight timings on one GB300 GPU at the DEP decode row counts (5% margin). Shapes
# at TP1: KDA o_proj (7168 x 12288) and in_proj (49376 x 7168), shared expert gate_up
# (12288 x 7168) and down (7168 x 6144).
MX_TABLE: dict = {
    (7168, 6144): [(78, "stock", 0), (120, "k7", 2), (318, "cublaslt", 0)],
    (7168, 12288): [(78, "stock", 0), (120, "k7", 2), (318, "cublaslt", 0)],
    (12288, 7168): [(120, "stock", 0), (192, "k7", 1), (318, "cublaslt", 0)],
    (49376, 7168): [(120, "stock", 0), (318, "cublaslt", 0)],
}


def mx_policy(n, k, m):
    plan = MX_TABLE.get((n, k))
    if not plan:
        return None
    return next(((e, s) for hi, e, s in plan if m <= hi), None)


def mx_linear(a, b, a_descale, b_descale, out_dtype):
    """The MX_TABLE engine's output for an MXFP8 linear call of a DEP decode linear
    (FlashInfer operands), else None (FlashInfer's kernel)."""
    if not envs.VLLM_KIMI_K3_DEP_SPLITK_GEMMS or out_dtype not in (
        torch.bfloat16,
        torch.float16,
    ):
        return None
    m = a.shape[0]
    pol = mx_policy(b.shape[1], b.shape[0], m)
    if pol is None:
        return None
    engine, split = pol
    if engine == "k7" and m <= 256:
        return mx_mm(a, b, a_descale, b_descale, out_dtype, split=split)
    if engine == "cublaslt":
        e8 = torch.float8_e8m0fnu
        return torch._scaled_mm(
            a, b, a_descale.view(e8), b_descale.view(e8), out_dtype=out_dtype
        )
    return None


# ------------------------------------------------------ BF16 (k7_bf.K7SplitKGemm)


@cache
def compile_bf(tactic, output_dtype, arch):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    from .k7_bf import K7SplitKGemm

    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.Float32 if output_dtype == torch.float32 else cutlass.BFloat16)
    kernel = K7SplitKGemm(tactic=tactic)
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), make_fake_stream())
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")


# Opt-in (MOE-FRONT2 f74524cfa2), at split > 1 and token tiles wider than
# K31_K7_ALIAS_MIN (default 128, i.e. rows 129-256: the DEP B22-32 front):
#   K31_K7_ALIAS=1   the split-K reduce mailbox aliases the A / B stages (deeper
#                    pipeline: 3 -> 5 stages at 192 rows split 4);
#   K31_K7_DYNEPI=1  the split-K epilogue's subtile loop at run time (one code copy).
# Both bitwise vs off (same K slices, partials and reduction order).
_K7_ALIAS = os.environ.get("K31_K7_ALIAS", "0") == "1"
_K7_DYNEPI = os.environ.get("K31_K7_DYNEPI", "0") == "1"
_K7_ALIAS_MIN = int(os.environ.get("K31_K7_ALIAS_MIN", "128") or 128)


def bf_tactic(m, split):
    """The K7 tactic of `m` rows (128-row weight tiles, K tile 64): one token tile
    covers every row."""
    from .k7_bf import K7Tactic, k7_stages

    # tcgen05 kind::f16 at M 128: N % 16; subtiles of 32 columns above 32 rows
    mma_n = min(-(-m // 16) * 16 if m <= 32 else -(-m // 32) * 32, 256)
    wide = split > 1 and mma_n > _K7_ALIAS_MIN
    alias, dyn = _K7_ALIAS and wide, _K7_DYNEPI and wide
    stages = k7_stages(128, mma_n, split, 64, alias=alias)
    return K7Tactic(128, mma_n, split, stages, 64, alias=alias, dyn_epi=dyn)


# BF16 engine per (N, K) weight shape: [(max rows, engine, split), ...]; the first
# entry whose max rows covers the row count applies, rows past the last entry keep
# the caller's kernel. Engines: "k7" (K7SplitKGemm, 128-row weight tiles, K tile 64,
# that split), "cublas" (torch.mm; BF16 output only) and "stock" (the caller's
# kernel). Picked from cold-weight timings of every engine on one GB300 GPU at the
# DEP decode row counts (an engine replaces the caller's kernel when it is at least
# 5% faster). Shapes at TP1: the DSA input projection (14560 x 7168), q_b
# (18432 x 1536), the indexer query projection (4096 x 1536), o_proj (7168 x 12288),
# the MoE router (896 x 7168, FP32 output) and latent down projection (3584 x 7168).
# The router's widest timed bin (120 rows: K7 split 8 8.1 us vs cuBLAS 13.3) also
# serves DepMoeMx's 121-192-row front.
BF_TABLE: dict = {
    # TP1 KDA input on GB300. Beyond 160 rows the old 160-column tile
    # visits the 675 MiB weight twice. One 192-column K7 tile covers the
    # tail without splitting K. At 193 rows the caller goes back to cuBLAS.
    (49376, 7168): [(160, "stock", 0), (192, "k7", 1)],
    (896, 7168): [(24, "stock", 0), (48, "k7", 4), (78, "k7", 6), (192, "k7", 8)],
    (3584, 7168): [(6, "stock", 0), (12, "k7", 4), (24, "stock", 0), (192, "k7", 4),
                   (318, "stock", 0)],
    (4096, 1536): [(6, "stock", 0), (24, "k7", 3), (48, "k7", 2), (384, "cublas", 0)],
    (7168, 12288): [(192, "k7", 2), (318, "stock", 0)],
    (14560, 7168): [(192, "k7", 1), (318, "stock", 0)],
    (18432, 1536): [(78, "k7", 1), (120, "stock", 0), (318, "cublas", 0)],
}  # fmt: skip


def bf_entry(n, k, rows):
    """The non-stock BF_TABLE entry of an [N, K] weight at `rows`, else None (also
    outside the DEP decode build)."""
    if not _DEP_SCOPE:
        return None
    plan = BF_TABLE.get((n, k))
    if not plan:
        return None
    hit = next((e for e in plan if rows <= e[0]), None)
    return None if hit is None or hit[1] == "stock" else hit


def bf_policy(n, k, rows):
    """The K7 split-K tactic of an [N, K] BF16 weight at `rows`, else None."""
    hit = bf_entry(n, k, rows)
    if hit is None or hit[1] != "k7" or rows > 256:
        return None
    return bf_tactic(rows, hit[2])


def bf_vendor(weight, rows, output_dtype):
    """A cuBLAS `run(x, out)` for an [N, K] BF16 weight at `rows` when the table
    says so, else None."""
    n, k = weight.shape
    hit = bf_entry(n, k, rows)
    # torch.mm: CUDA-graph safe; BF16 output only
    if hit is None or hit[1] != "cublas" or output_dtype != torch.bfloat16:
        return None
    return lambda x, out: torch.mm(x, weight.t(), out=out)
