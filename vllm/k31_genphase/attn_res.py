# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 decode attention-residual mix + RMSNorm (+ residual add) with a PDL prologue.

The launchers are :func:`k31_attn_res_rmsnorm`, :func:`k31_attn_res_add_rmsnorm`,
:func:`k31_attn_res_moe_add_rmsnorm` (the two-addend MoE residual update),
:func:`k31_attn_res_mailbox_add_rmsnorm` (the addend polled from the fused latent-MoE tail's
mailbox) and :func:`k31_attn_res_lamport_add_rmsnorm` (the addend read from an MNNVL Lamport
all-reduce workspace, optionally finishing a pushed all-reduce), all on the vectorized kernel at
:func:`fast_cluster_size` CTAs per token. The Lamport helpers are the family's
``kernels/comm/lamport_ar``.

Runs on SM100 and SM103: the kernels use no tensor-core instructions, at most five named
barriers per CTA and portable cluster sizes.

For ``M`` tokens of hidden size 7168, ``N - 1`` snapshot rows ``block[n]`` and the layer row
``x``, one launch computes, per token,

* ``rsigma_n = rsqrt(mean(v_n^2) + eps)``, ``logit_n = rsigma_n * <v_n, res_w * rms_w>``,
* ``p = softmax(logit)``, ``mixed = bf16(sum_n p_n v_n)``,
* ``out = bf16(bf16(mixed * rsqrt(mean(mixed^2) + out_eps)) * out_w)``,

where ``x`` is the given row, ``bf16(prefix + addend)`` (``trtllm::attn_res_add_rmsnorm_fwd``'s
fused add), or ``bf16(residual + bf16(routed + shared))`` (the MoE residual update of the
previous layer, ``k31_moe_residual_add``); the updated prefix ``x`` is
stored as well in the last two cases, bit-identical to those adds.

The kernels are launched with programmatic dependent launch and do everything that does not
depend on the previous kernel before ``griddepcontrol.wait``: they load the weights and the
snapshot rows (and the prefix sum, which is older than the previous kernel) and reduce the
snapshots' statistics over the cluster. After the wait they only load the dependent
row, reduce its two statistics, finish the softmax and the mix, reduce the output sum of squares
and store. Cluster partials travel by ``st.async`` into every peer's shared memory and are
counted by a per-round mbarrier (one one-way message per round).

:class:`AttnResFastKernel` runs that schedule with a cluster of ``c`` CTAs per token (see
:func:`fast_cluster_size`), one 16-byte vector per thread. It sums the statistics in another
order than the C++ kernels, so the normalized output can differ from theirs by one BF16
rounding step in a small fraction of the elements; the snapshots' share of the softmax and of
the mixture is also folded before the wait.

Snapshot rows and the prefix sum may be read before the wait because they are older than the
previous kernel: the bank rows are written by plain copy kernels (no early trigger) at least one
layer earlier, and the prefix sum before the previous kernel's own predecessor, which waits for
its predecessor before it triggers its dependents.

The fast kernel can take the addend from an MNNVL Lamport workspace (``lamport_addend``): the
result of the two-shot all-reduce that completed last, or (``lamport_finish``) the one-shot
all-reduce whose input every rank pushed, which the kernel then finishes itself (rank-order sum
of the slots, rotation state, re-arm of the previous buffer; :mod:`lamport_ar`) before its
``griddepcontrol.wait``, computing the mix there too, and only stores after it (see
:func:`run_attn_res`).
"""

from __future__ import annotations

import functools
import os
from vllm.k31_genphase import _environment

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

def get_env_enable_pdl(): return False

from . import lamport_ar as _lam
from .col_mx import _bf16x2_inv_scale, _quant_bf16x8_to_e4m3, _ue8m0_of_amax

#: Hidden size the kernel is specialized for.
HIDDEN_SIZE = 7168
#: Candidate counts (snapshots + the layer row) the kernel is instantiated for.
MIN_CANDIDATES, MAX_CANDIDATES = 2, 12
#: Inputs of the layer row: the row itself; ``bf16(prefix + addend)`` (the C++ fused add);
#: ``bf16(residual + bf16(routed + shared))`` (the MoE residual update).
ADD_NONE, ADD_PREFIX, ADD_MOE = 0, 1, 2

#: Programmatic dependent launch unless TRTLLM_ENABLE_PDL=0 (the stack-wide switch).
_USE_PDL = get_env_enable_pdl()
#: Early trigger row limit (0: never; the Kimi K3.1 attention-TP decode servers set it at model build): calls
#: of at most that many rows release the dependent grid right after ``griddepcontrol.wait`` instead
#: of after the last store, so the next kernel (a decode projection or the MoE head) can become resident and stream
#: its weights while this one finishes.
#:
#: Why it is safe in the Kimi-K3 decode graph. Since the trigger follows this kernel's own wait,
#: every grid upstream of it has completed when a dependent starts; only this grid may still run.
#: The grids that can start before it completes are its programmatic dependents (under stream
#: capture that includes cross-stream event joins) and, through dependents that trigger before their
#: own wait, theirs: the decode projections (qkvg, q_a / kv_a, latent down, shared gate-up: the
#: family / FlashInfer TGV, chunked TGV and split-K dense GEMMs, or cuBLAS), the MoE front kernel or
#: the MoE head GEMM, the router GEMM, ``k3_kda_fab`` (warp 0) and behind them the KDA MTP decode and
#: the MoE routing / sort / expert kernels. Before their wait these read only weights, weight scales,
#: routing metadata and (KDA decode) the layer's state pool, conv windows and replay rows, and write
#: no global memory: they neither read this kernel's outputs (normed row, updated prefix) nor write
#: what it still reads after its wait (the dependent row, addend, mailbox or Lamport rows). The next
#: attn_res launch, which reads the prefix this kernel stores (and snapshot rows) before its wait, is
#: separated from this one on every path by an MNNVL all-reduce (the o_proj all-reduce between A_pre
#: and A_mid; the latent and shared-expert all-reduces of the MoE block between A_mid and the next
#: layer's A_pre). Those kernels call ``cudaGridDependencySynchronize`` before they trigger, so the
#: next attn_res starts only after this grid completed.
#:
#: The release point does not change any result. With more rows the grid has more CTAs, and a
#: dependent resident beside it early takes SM slots; the register-capped builds (``reg_cap``) keep
#: every cluster of up to 184 tokens resident.
_EARLY_TRIGGER_MAX_M = 0
#: Maximum decode rows for pre-poll / pre-snapshot PDL dependent release on Lamport-finish and
#: post-MoE mailbox calls (at M <= 32, 4-CTA clusters use <= 128 CTAs on 152 SMs).
_PRE_POLL_TRIGGER_MAX_M = 32
#: Opt-out environment toggle for firing ``griddepcontrol.launch_dependents`` before NVLink
#: polling on PDL Lamport-finish calls (default enabled).
_ENV_PRE_POLL_TRIGGER = "TRTLLM_K31_ATTN_RES_PRE_POLL_TRIGGER"
#: Opt-out environment toggle for firing ``griddepcontrol.launch_dependents`` before snapshot
#: reduction and mailbox polling on PDL post-MoE mailbox calls (default enabled).
_ENV_POST_MOE_PRE_POLL = "TRTLLM_K31_ATTN_RES_POST_MOE_PRE_POLL"
#: Opt-out environment toggle for multi-group overlapped dirty-stage clear and parallel rank-slice
#: Lamport polling on PDL Lamport-finish calls (default enabled).
_ENV_LAMPORT_MULTIGROUP = "TRTLLM_K31_ATTN_RES_LAMPORT_MULTIGROUP"
#: Opt-in environment toggle for single-post-exchange quad identity (eliminates Exchange #3 outsq).
_ENV_QUAD = "TRTLLM_K31_ATTN_RES_QUAD"
#: Opt-in environment toggle for overlapping next-layer AttnRes saved-block statistics in helper warps.
_ENV_AHEAD = "TRTLLM_K31_ATTN_RES_AHEAD"


def attn_res_quad_enabled() -> bool:
    """Whether AttnResFastKernel eliminates the third cluster exchange via the algebraic quad identity."""
    return _environment.get(_ENV_QUAD, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def attn_res_ahead_enabled() -> bool:
    """Whether Lamport-finish AttnResFastKernel precomputes next-layer saved-block statistics in helper warps."""
    return _environment.get(_ENV_AHEAD, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def attn_res_pre_poll_trigger_enabled() -> bool:
    """Whether PDL Lamport-finish calls release dependent grids before NVLink polling."""
    return _environment.get(_ENV_PRE_POLL_TRIGGER, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def attn_res_post_moe_pre_poll_enabled() -> bool:
    """Whether PDL post-MoE mailbox calls release dependent grids ahead of mailbox polling."""
    return _environment.get(_ENV_POST_MOE_PRE_POLL, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def attn_res_lamport_multigroup_enabled() -> bool:
    """Whether PDL Lamport-finish calls overlap dirty-buffer clear and parallel polling in helper warps."""
    return _environment.get(_ENV_LAMPORT_MULTIGROUP, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def lamport_finish_groups(
    cluster: int, finish_world: int, finish_two_shot: bool
) -> tuple[int, bool]:
    """``(poll_groups, helper_clear)`` for a Lamport-finish call.

    - One-shot 8-CTA clusters (``M <= 8``): 2 groups at ``W = 16`` (256 threads, co-resident with
      ``moe_front``) and 4 groups at ``W = 8`` (512 threads, 2 ranks per group), overlapping
      dirty-buffer re-arm and rank-slice polling with Group 0's snapshot reduction.
    - Two-shot 4-CTA clusters (``M = 9..32``) at ``W = 16``: one 128-thread helper group overlaps
      dirty-buffer re-arm with Group 0's snapshot reduction without extra shared memory.
    """
    if finish_world <= 0 or not attn_res_lamport_multigroup_enabled():
        return 1, False
    if cluster == 8 and not finish_two_shot:
        if finish_world == 32:
            return 4, True
        if finish_world == 16:
            return 2, True
        if finish_world == 8:
            return 4, True
    if cluster == 4 and finish_two_shot and finish_world == 16:
        return 1, True
    if finish_two_shot and finish_world in (4, 16, 32) and cluster in (4, 8):
        if (
            _environment.get("TRTLLM_K31_ATTN_RES_2SHOT_SPLIT2", "0").strip().lower() in ("1", "true", "yes", "on")
            or _environment.get("TRTLLM_K31_ATTN_RES_2SHOT_SPLIT4", "0").strip().lower() in ("1", "true", "yes", "on")
            or _environment.get("TRTLLM_K31_ATTN_RES_2SHOT_SPLIT8", "0").strip().lower() in ("1", "true", "yes", "on")
        ):
            return 1, True
    if finish_two_shot and finish_world == 32 and cluster in (4, 8):
        if _environment.get("TRTLLM_K31_ATTN_RES_TP32_OPT", "0").strip().lower() in ("1", "full", "hclear_nocap", "hclear_only", "true", "yes", "on"):
            return 1, True
    return 1, False


_LOG2E = "0f3FB8AA3B"
_NEG_FLT_MAX = "0fFF7FFFFF"
_HIDDEN_F32 = "0f45E00000"  # 7168.0

# ---------------------------------------------------------------------------
# Inline PTX helpers (fixed instructions: the C++ kernels are built with --use_fast_math)
# ---------------------------------------------------------------------------


def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _asm_se(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _p1_l2_policy_evict_normal(*, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            Int64.mlir_type,
            [],
            "createpolicy.fractional.L2::evict_normal.b64 $0, 1.0;",
            "=l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _p1_ublkpf_l2_hint(gmem_addr: Int64, nbytes: Int32, policy: Int64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(nbytes).ir_value(loc=loc, ip=ip),
            Int64(policy).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.prefetch.L2.global.L2::cache_hint [$0], $1, $2;",
        "l,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _iv(value, *, loc=None, ip=None):
    return Int32(value).ir_value(loc=loc, ip=ip)


def _lv(value, *, loc=None, ip=None):
    return Int64(value).ir_value(loc=loc, ip=ip)


def _fv(value, *, loc=None, ip=None):
    return Float32(value).ir_value(loc=loc, ip=ip)


def _f32_op(text, *args, loc=None, ip=None):
    constraints = "=f," + ",".join("f" for _ in args)
    return Float32(
        _asm(T.f32(), [_fv(a, loc=loc, ip=ip) for a in args], text, constraints, loc=loc, ip=ip)
    )


@dsl_user_op
def _fma(a, b, c, *, loc=None, ip=None):
    return _f32_op("fma.rn.f32 $0, $1, $2, $3;", a, b, c, loc=loc, ip=ip)


@dsl_user_op
def _add(a, b, *, loc=None, ip=None):
    return _f32_op("add.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _add_ftz(a, b, *, loc=None, ip=None):
    return _f32_op("add.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _mul_ftz(a, b, *, loc=None, ip=None):
    return _f32_op("mul.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _zero_f32(*, loc=None, ip=None):
    return Float32(_asm(T.f32(), [], "mov.b32 $0, 0f00000000;", "=f", loc=loc, ip=ip))


@dsl_user_op
def _rsigma(sum_sq, eps, *, loc=None, ip=None):
    """``rsqrtf(sum_sq / 7168 + eps)`` as nvcc --use_fast_math emits it."""
    return _f32_op(
        "{\n.reg .f32 t;\n"
        f"div.approx.ftz.f32 t, $1, {_HIDDEN_F32};\n"
        "add.ftz.f32 t, t, $2;\nrsqrt.approx.ftz.f32 $0, t;\n}",
        sum_sq,
        eps,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _rsigma_den(quad, eps, den, *, loc=None, ip=None):
    """``rsqrtf(quad / 7168 + eps * den * den)`` for single-exchange quad RMSNorm."""
    return _f32_op(
        "{\n.reg .f32 t, d2, ed2;\n"
        f"div.approx.ftz.f32 t, $1, {_HIDDEN_F32};\n"
        "mul.ftz.f32 d2, $3, $3;\n"
        "mul.ftz.f32 ed2, $2, d2;\n"
        "add.ftz.f32 t, t, ed2;\n"
        "rsqrt.approx.ftz.f32 $0, t;\n}",
        quad,
        eps,
        den,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _max_ftz(a, b, *, loc=None, ip=None):
    return _f32_op("max.ftz.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _neg_flt_max(*, loc=None, ip=None):
    return Float32(_asm(T.f32(), [], f"mov.b32 $0, {_NEG_FLT_MAX};", "=f", loc=loc, ip=ip))


@dsl_user_op
def _rcp_ftz(a, *, loc=None, ip=None):
    return _f32_op("rcp.approx.ftz.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def _round_bf16(a, *, loc=None, ip=None):
    """``float(bf16_rn(a))``."""
    return _f32_op(
        "{\n.reg .b16 t;\ncvt.rn.bf16.f32 t, $1;\ncvt.f32.bf16 $0, t;\n}", a, loc=loc, ip=ip
    )


@dsl_user_op
def _shfl_idx(value, lane: int, *, loc=None, ip=None):
    return Float32(
        _asm_se(
            T.f32(),
            [_fv(value, loc=loc, ip=ip)],
            f"shfl.sync.idx.b32 $0, $1, {lane}, 0x1f, 0xffffffff;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _lds_f32(addr, *, loc=None, ip=None):
    return Float32(
        _asm_se(
            T.f32(), [_iv(addr, loc=loc, ip=ip)], "ld.shared.f32 $0, [$1];", "=f,r", loc=loc, ip=ip
        )
    )


@dsl_user_op
def _partial28(base, lane, *, loc=None, ip=None):
    """After WAIT3, clamp inactive lanes to the final arrived word and select +0."""
    return Float32(
        _asm_se(
            T.f32(),
            [_iv(base, loc=loc, ip=ip), _iv(lane, loc=loc, ip=ip)],
            "{\n.reg .u32 idx, addr;\n.reg .f32 data;\n.reg .pred valid;\n"
            "min.u32 idx, $2, 27;\nmad.lo.u32 addr, idx, 4, $1;\n"
            "setp.lt.u32 valid, $2, 28;\nld.shared.f32 data, [addr];\n"
            "selp.f32 $0, data, 0f00000000, valid;\n}",
            "=f,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bar_sync(barrier_id: int, num_threads: int, *, loc=None, ip=None):
    _asm_se(None, [], f"bar.sync {barrier_id}, {num_threads};", "", loc=loc, ip=ip)


@dsl_user_op
def _bar_arrive(barrier_id: int, num_threads: int, *, loc=None, ip=None):
    _asm_se(None, [], f"bar.arrive {barrier_id}, {num_threads};", "", loc=loc, ip=ip)


@dsl_user_op
def _sts_v4_b32(smem_addr, w0, w1, w2, w3, *, loc=None, ip=None):
    _asm_se(
        None,
        [
            _iv(smem_addr, loc=loc, ip=ip),
            _iv(w0, loc=loc, ip=ip),
            _iv(w1, loc=loc, ip=ip),
            _iv(w2, loc=loc, ip=ip),
            _iv(w3, loc=loc, ip=ip),
        ],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_v4_b32(smem_addr, *, loc=None, ip=None):
    res = _asm_se(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(smem_addr, loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _mbar_init(addr, count: int, *, loc=None, ip=None):
    _asm_se(
        None,
        [_iv(addr, loc=loc, ip=ip)],
        f"mbarrier.init.shared::cta.b64 [$0], {count};",
        "r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_mbar_init(*, loc=None, ip=None):
    _asm_se(None, [], "fence.mbarrier_init.release.cluster;", "", loc=loc, ip=ip)


@dsl_user_op
def _mbar_arrive_expect_tx(addr, nbytes: int, *, loc=None, ip=None):
    _asm_se(
        None,
        [_iv(addr, loc=loc, ip=ip)],
        f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], {nbytes};",
        "r",
        loc=loc,
        ip=ip,
    )


_WAIT_LABEL = [0]


@dsl_user_op
def _mbar_wait_cluster(addr, *, loc=None, ip=None):
    """Spin on ``mbarrier.test_wait`` for phase 0 completed by peers' ``st.async`` (cluster acquire)."""
    _WAIT_LABEL[0] += 1
    lab = f"K3AR_WAIT{_WAIT_LABEL[0]}"
    _asm_se(
        None,
        [_iv(addr, loc=loc, ip=ip)],
        "{\n.reg .pred p;\n"
        f"{lab}:\n"
        "mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], 0;\n"
        f"@!p bra {lab};\n}}",
        "r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_async_b32(local_addr, rank, local_mbar, a, *, loc=None, ip=None):
    _asm_se(
        None,
        [
            _iv(local_addr, loc=loc, ip=ip),
            _iv(rank, loc=loc, ip=ip),
            _iv(local_mbar, loc=loc, ip=ip),
            _fv(a, loc=loc, ip=ip),
        ],
        "{\n.reg .b32 ra, rm;\nmapa.shared::cluster.u32 ra, $0, $1;\n"
        "mapa.shared::cluster.u32 rm, $2, $1;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [ra], $3, [rm];\n}",
        "r,r,r,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_async_v2_f32(local_addr, rank, local_mbar, a, b, *, loc=None, ip=None):
    _asm_se(
        None,
        [
            _iv(local_addr, loc=loc, ip=ip),
            _iv(rank, loc=loc, ip=ip),
            _iv(local_mbar, loc=loc, ip=ip),
            _fv(a, loc=loc, ip=ip),
            _fv(b, loc=loc, ip=ip),
        ],
        "{\n.reg .b32 ra, rm;\nmapa.shared::cluster.u32 ra, $0, $1;\n"
        "mapa.shared::cluster.u32 rm, $2, $1;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [ra], {$3, $4}, [rm];\n}",
        "r,r,r,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_async_v4_f32(local_addr, rank, local_mbar, a, b, c, d, *, loc=None, ip=None):
    _asm_se(
        None,
        [
            _iv(local_addr, loc=loc, ip=ip),
            _iv(rank, loc=loc, ip=ip),
            _iv(local_mbar, loc=loc, ip=ip),
            _fv(a, loc=loc, ip=ip),
            _fv(b, loc=loc, ip=ip),
            _fv(c, loc=loc, ip=ip),
            _fv(d, loc=loc, ip=ip),
        ],
        "{\n.reg .b32 ra, rm;\nmapa.shared::cluster.u32 ra, $0, $1;\n"
        "mapa.shared::cluster.u32 rm, $2, $1;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [ra], {$3, $4, $5, $6}, [rm];\n}",
        "r,r,r,f,f,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_v4_f32(smem_addr, *, loc=None, ip=None):
    res = _asm_se(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_iv(smem_addr, loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _sts_v4_f32(smem_addr, a, b, c, d, *, loc=None, ip=None):
    _asm_se(
        None,
        [
            _iv(smem_addr, loc=loc, ip=ip),
            _fv(a, loc=loc, ip=ip),
            _fv(b, loc=loc, ip=ip),
            _fv(c, loc=loc, ip=ip),
            _fv(d, loc=loc, ip=ip),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_v4_f32(addr, *, loc=None, ip=None):
    res = _asm_se(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc=loc,
        ip=ip,
    )
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _ldg_v4_f32_if(valid, addr, *, loc=None, ip=None):
    res = _asm_se(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_iv(valid, loc=loc, ip=ip), _lv(addr, loc=loc, ip=ip)],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $4, 0;\n"
        "mov.b32 $0, 0f00000000;\nmov.b32 $1, 0f00000000;\n"
        "mov.b32 $2, 0f00000000;\nmov.b32 $3, 0f00000000;\n"
        "@p ld.global.v4.f32 {$0, $1, $2, $3}, [$5];\n}",
        "=&f,=&f,=&f,=&f,r,l",
        loc=loc,
        ip=ip,
    )
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _ldg_v2_f32(addr, *, loc=None, ip=None):
    res = _asm_se(
        llvm.StructType.get_literal([T.f32()] * 2),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.global.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _stg_v4_f32_if(valid, addr, a, b, c, d, *, loc=None, ip=None):
    _asm_se(
        None,
        [
            _iv(valid, loc=loc, ip=ip),
            _lv(addr, loc=loc, ip=ip),
            _fv(a, loc=loc, ip=ip),
            _fv(b, loc=loc, ip=ip),
            _fv(c, loc=loc, ip=ip),
            _fv(d, loc=loc, ip=ip),
        ],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $0, 0;\n"
        "@p st.global.v4.f32 [$1], {$2, $3, $4, $5};\n}",
        "r,l,f,f,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_v2_f32(addr, a, b, *, loc=None, ip=None):
    _asm_se(
        None,
        [_lv(addr, loc=loc, ip=ip), _fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
        "st.global.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cluster_arrive_relaxed(*, loc=None, ip=None):
    _asm_se(None, [], "barrier.cluster.arrive.relaxed.aligned;", "", loc=loc, ip=ip)


@dsl_user_op
def _cluster_wait(*, loc=None, ip=None):
    _asm_se(None, [], "barrier.cluster.wait.acquire.aligned;", "", loc=loc, ip=ip)


@dsl_user_op
def _griddepcontrol_wait(*, loc=None, ip=None):
    _asm_se(None, [], "griddepcontrol.wait;", "", loc=loc, ip=ip)


@dsl_user_op
def _griddepcontrol_launch_dependents(*, loc=None, ip=None):
    _asm_se(None, [], "griddepcontrol.launch_dependents;", "", loc=loc, ip=ip)


@dsl_user_op
def _ldg_v4(addr, nc: bool, *, loc=None, ip=None):
    """16-byte global load of four packed bf16x2 words."""
    space = "global.nc" if nc else "global"
    res = _asm_se(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_lv(addr, loc=loc, ip=ip)],
        f"ld.{space}.v4.b32 {{$0, $1, $2, $3}}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _ldg_v4_if(valid, addr, nc: bool, *, loc=None, ip=None):
    """:func:`_ldg_v4` predicated on ``valid != 0`` (zeros otherwise)."""
    space = "global.nc" if nc else "global"
    res = _asm_se(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(valid, loc=loc, ip=ip), _lv(addr, loc=loc, ip=ip)],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $4, 0;\n"
        "mov.b32 $0, 0;\nmov.b32 $1, 0;\nmov.b32 $2, 0;\nmov.b32 $3, 0;\n"
        f"@p ld.{space}.v4.b32 {{$0, $1, $2, $3}}, [$5];\n}}",
        "=&r,=&r,=&r,=&r,r,l",
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _stg_v4_if(valid, addr, words, *, loc=None, ip=None):
    _asm_se(
        None,
        [_iv(valid, loc=loc, ip=ip), _lv(addr, loc=loc, ip=ip)]
        + [_iv(w, loc=loc, ip=ip) for w in words],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $0, 0;\n@p st.global.v4.b32 [$1], {$2, $3, $4, $5};\n}",
        "r,l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _unpack_bf16x2(word, *, loc=None, ip=None):
    """``(float(lo), float(hi))`` of a packed bf16x2 word."""
    res = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [_iv(word, loc=loc, ip=ip)],
        "{\n.reg .b32 t;\nshl.b32 t, $2, 16;\nmov.b32 $0, t;\n"
        "and.b32 t, $2, 0xffff0000;\nmov.b32 $1, t;\n}",
        "=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _snap_selectors(cur, clear0, *, loc=None, ip=None):
    # The low two selector bits only choose between zero bytes 4..7.
    # Both state vectors must be available before we expand any packed snapshot.
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [_iv(cur, loc=loc, ip=ip), _iv(clear0, loc=loc, ip=ip)],
        "{\n.reg .b32 tag;\nxor.b32 tag, $2, $3;\nand.b32 tag, tag, 3;\n"
        "or.b32 $0, tag, 0x1044;\nor.b32 $1, tag, 0x3244;\n}",
        "=r,=r,r,r",
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _late_bf16x2(word, selectors, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [_iv(x, loc=loc, ip=ip) for x in (word, *selectors)],
        "{\n.reg .b32 lo, hi;\nprmt.b32 lo, $2, 0, $3;\nprmt.b32 hi, $2, 0, $4;\n"
        "mov.b32 $0, lo;\nmov.b32 $1, hi;\n}",
        "=f,=f,r,r,r",
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _pack_bf16x2(lo, hi, *, loc=None, ip=None):
    """bf16x2 word ``{bf16_rn(hi), bf16_rn(lo)}``."""
    return Int32(
        _asm(
            T.i32(),
            [_fv(hi, loc=loc, ip=ip), _fv(lo, loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor(value, offset: int, *, loc=None, ip=None):
    return Float32(
        _asm_se(
            T.f32(),
            [_fv(value, loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {offset}, 0x1f, 0xffffffff;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp_b32(cond, a, b, *, loc=None, ip=None):
    """32-bit ``a if cond != 0 else b``."""
    return Int32(
        _asm_se(
            T.i32(),
            [_iv(cond, loc=loc, ip=ip), _iv(a, loc=loc, ip=ip), _iv(b, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nselp.b32 $0, $2, $3, p;\n}",
            "=r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_b32(value, offset: int, *, loc=None, ip=None):
    return Int32(
        _asm_se(
            T.i32(),
            [_iv(value, loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {offset}, 0x1f, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mx_absmax_bf16x8(w0, w1, w2, w3, *, loc=None, ip=None):
    """|x| max of eight BF16 values (four packed words) as two packed BF16 magnitudes, with the
    ``max.xorsign.abs.bf16x2`` of the MXFP8 quantizer (``mxfp8_lowm_gemm._abs_max_bf16x32``)."""
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
            "{\n.reg .b32 m0, m1;\n"
            "max.xorsign.abs.bf16x2 m0, $1, $2;\n"
            "max.xorsign.abs.bf16x2 m1, $3, $4;\n"
            "max.xorsign.abs.bf16x2 $0, m0, m1;\n}",
            "=r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mx_absmax_bf16x2(a, b, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(a, loc=loc, ip=ip), _iv(b, loc=loc, ip=ip)],
            "max.xorsign.abs.bf16x2 $0, $1, $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _stg_v2_if(valid, addr, w0, w1, *, loc=None, ip=None):
    _asm_se(
        None,
        [
            _iv(valid, loc=loc, ip=ip),
            _lv(addr, loc=loc, ip=ip),
            _iv(w0, loc=loc, ip=ip),
            _iv(w1, loc=loc, ip=ip),
        ],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $0, 0;\n@p st.global.v2.b32 [$1], {$2, $3};\n}",
        "r,l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_u8(addr, value, *, loc=None, ip=None):
    _asm_se(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
        "st.global.u8 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


def _mx_sf_offset(r, g, sf_blocks):
    """Byte offset of the UE8M0 scale of row ``r``, 32-element group ``g`` in the mid-M MXFP8 GEMM's
    ``[K/128][sf_blocks][512 B]`` layout (``mxfp8_lowm_gemm.Mxfp8MidQuantKernel``)."""
    rr = r & 127
    return ((g >> 2) * sf_blocks + (r >> 7)) * 512 + (rr & 31) * 16 + (rr >> 5) * 4 + (g & 3)


@dsl_user_op
def _poll_mailbox_v4(valid, addr, *, loc=None, ip=None):
    """16 bytes of a fused latent-MoE tail mailbox (the local copy of the up-projection's multicast
    all-gather, every empty BF16 lane holds ``-0``), polled until no lane is empty; zeros (no
    access) where ``valid`` is 0.

    The producer stores ``+0`` for a ``-0`` result, so a filled lane never reads as empty; each
    16-byte vector has one writer (the rank that owns its columns). The caller re-arms the vector
    to ``-0`` after ``griddepcontrol.wait`` via :func:`_rearm_mailbox_v4`."""
    res = _asm_se(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(valid, loc=loc, ip=ip), _lv(addr, loc=loc, ip=ip)],
        "{\n.reg .pred pv, pe;\n.reg .b32 t;\n"
        "mov.b32 $0, 0;\nmov.b32 $1, 0;\nmov.b32 $2, 0;\nmov.b32 $3, 0;\n"
        "setp.ne.u32 pv, $4, 0;\n@!pv bra MBX_DONE;\n"
        "MBX_POLL:\n"
        "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$5];\n"
        "and.b32 t, $0, 0xffff;\nsetp.eq.b32 pe, t, 0x8000;\n"
        "and.b32 t, $0, 0xffff0000;\nsetp.eq.or.b32 pe, t, 0x80000000, pe;\n"
        "and.b32 t, $1, 0xffff;\nsetp.eq.or.b32 pe, t, 0x8000, pe;\n"
        "and.b32 t, $1, 0xffff0000;\nsetp.eq.or.b32 pe, t, 0x80000000, pe;\n"
        "and.b32 t, $2, 0xffff;\nsetp.eq.or.b32 pe, t, 0x8000, pe;\n"
        "and.b32 t, $2, 0xffff0000;\nsetp.eq.or.b32 pe, t, 0x80000000, pe;\n"
        "and.b32 t, $3, 0xffff;\nsetp.eq.or.b32 pe, t, 0x8000, pe;\n"
        "and.b32 t, $3, 0xffff0000;\nsetp.eq.or.b32 pe, t, 0x80000000, pe;\n"
        "@pe bra MBX_POLL;\n"
        "MBX_DONE:\n}",
        "=&r,=&r,=&r,=&r,r,l",
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _rearm_mailbox_v4(valid, addr, *, loc=None, ip=None):
    """Re-arm a 16-byte mailbox vector to ``-0`` in every BF16 lane where ``valid != 0``."""
    _asm_se(
        None,
        [_iv(valid, loc=loc, ip=ip), _lv(addr, loc=loc, ip=ip)],
        "{\n.reg .pred p;\n.reg .b32 s;\n"
        "setp.ne.u32 p, $0, 0;\nmov.b32 s, 0x80008000;\n"
        "@p st.global.v4.b32 [$1], {s, s, s, s};\n}",
        "r,l",
        loc=loc,
        ip=ip,
    )


def _lamport_ops():
    """The family's Lamport all-reduce helpers (:mod:`..comm.lamport_ar`)."""
    return _lam


@dsl_user_op
def _selp(cond, a, b, *, loc=None, ip=None):
    """``a if cond != 0 else b``."""
    return Float32(
        _asm(
            T.f32(),
            [_iv(cond, loc=loc, ip=ip), _fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nselp.f32 $0, $2, $3, p;\n}",
            "=f,r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ex2_scaled(x, *, loc=None, ip=None):
    """``exp(x)`` as ``ex2.approx.ftz(x * log2(e))``."""
    return _f32_op(
        f"{{\n.reg .f32 t;\nmul.ftz.f32 t, $1, {_LOG2E};\nex2.approx.ftz.f32 $0, t;\n}}",
        x,
        loc=loc,
        ip=ip,
    )


def _warp_transpose_sum(values, lane):
    """Sums every value over the warp in ``len(values) - 1 + 5 - log2(len)`` shuffles.

    ``len(values)`` must be a power of two <= 32. Afterwards lane ``l`` holds the warp total of
    ``values[l >> (5 - log2(len(values)))]``.
    """
    offset = 16
    while len(values) > 1:
        half = len(values) // 2
        upper = Int32((lane & offset) != 0)
        reduced = []
        for i in range(half):
            mine = _selp(upper, values[i + half], values[i])
            send = _selp(upper, values[i], values[i + half])
            reduced.append(_add(mine, _shfl_xor(send, offset)))
        values = reduced
        offset //= 2
    total = values[0]
    while offset >= 1:
        total = _add(total, _shfl_xor(total, offset))
        offset //= 2
    return total


def _warp_sum(value):
    for offset in (16, 8, 4, 2, 1):
        value = _add(value, _shfl_xor(value, offset))
    return value


def _warp_max(value):
    for offset in (16, 8, 4, 2, 1):
        value = _max_ftz(value, _shfl_xor(value, offset))
    return value


# Attempts, not nanoseconds. Both retry paths must fail before publishing or
# consuming a missing vector. The engine owns exactly nine uint32 state words.
_KDA_POLLS = 1 << 24


@dsl_user_op
def _require_kda_payload(left, *, loc=None, ip=None):
    """Fail the CUDA work on exhaustion; never return a plausible partial sum."""
    _asm_se(
        None,
        [_iv(left, loc=loc, ip=ip)],
        "{ .reg .pred expired; setp.eq.u32 expired, $0, 0; @expired trap; }",
        "r",
        loc=loc,
        ip=ip,
    )


@cute.jit
def _kda_scatter_sum(tries: int, base: Int64, slot_bytes: int, world: int, chunk: int):
    """Poll the ``world`` 16-byte slots at ``base + r * slot_bytes`` until no word holds the
    sentinel, then sum them in FP32 in rank order, ``chunk`` ranks per partial sum (the order of
    :meth:`LamportFinishKernel.reduce_slots`); returns eight FP32 values (four BF16 pairs)."""
    words = cute.make_rmem_tensor((world * 4,), Int32)
    # A ready last sample returns -1; only exhaustion returns zero.
    left = Int32(tries)
    while left > 0:
        ready = Int32(1)
        for r in cutlass.range_constexpr(world):
            w = _lam.ld_volatile_v4(base + Int64(r * slot_bytes))
            for e in cutlass.range_constexpr(4):
                words[r * 4 + e] = w[e]
            ready = ready & _lam.clean4(*w)
        left = (left - Int32(1)) | (Int32(0) - ready)
    _require_kda_payload(left)
    acc = [cutlass.Float32(0.0)] * 8
    for c0 in cutlass.range_constexpr(0, world, chunk):
        part = [cutlass.Float32(0.0)] * 8
        for r in cutlass.range_constexpr(c0, min(c0 + chunk, world)):
            for q in cutlass.range_constexpr(4):
                part[2 * q], part[2 * q + 1] = _lam.acc_bf16x2(
                    words[r * 4 + q], part[2 * q], part[2 * q + 1]
                )
        for i in cutlass.range_constexpr(8):
            acc[i] = _lam.add_f32(acc[i], part[i])
    return acc


@cute.jit
def _kda_finish_row(
    tries: int,
    uc_local: Int64,
    mc_base: Int64,
    cur: Int32,
    nbytes: Int32,
    tok: Int32,
    byte_off: Int32,
    rank: Int32,
    store: Int32,
    world: int,
    chunk: int,
    hidden: int,
):
    """16 bytes at ``byte_off`` of row ``tok`` of the two-shot call in buffer ``cur``, finished by
    the caller: on the row's owner (``tok % world == rank``) the rank-order sum of its scatter
    slots (``chunk`` ranks per partial sum), rounded, ``-0`` replaced by ``+0`` and multicast into
    every rank's broadcast stage (where ``store != 0``); elsewhere the broadcast row polled until it
    arrived. Both give the bits :class:`LamportFinishKernel` broadcasts."""
    w0 = Int32(0)
    w1 = Int32(0)
    w2 = Int32(0)
    w3 = Int32(0)
    if tok % world == rank:
        scatter = _lam.stage_addr(uc_local, cur, Int32(0), 2, nbytes)
        acc = _kda_scatter_sum(
            tries,
            scatter + Int64((tok // world) * world * hidden) * 2 + Int64(byte_off),
            hidden * 2,
            world,
            chunk,
        )
        w0 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[0], acc[1]))
        w1 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[2], acc[3]))
        w2 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[4], acc[5]))
        w3 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[6], acc[7]))
        if store != 0:
            bcast_mc = _lam.stage_addr(mc_base, cur, Int32(1), 2, nbytes)
            _lam.multimem_st_v4(bcast_mc + Int64(tok * hidden) * 2 + Int64(byte_off), w0, w1, w2, w3)
    else:
        src = _lam.stage_addr(uc_local, cur, Int32(1), 2, nbytes) + Int64(tok * hidden) * 2
        w = _lam.ld_volatile_v4(src + Int64(byte_off))
        left = Int32(tries - 1) | (Int32(0) - _lam.clean4(*w))
        while left > 0:
            w = _lam.ld_volatile_v4(src + Int64(byte_off))
            left = (left - Int32(1)) | (Int32(0) - _lam.clean4(*w))
        _require_kda_payload(left)
        w0 = w[0]
        w1 = w[1]
        w2 = w[2]
        w3 = w[3]
    return w0, w1, w2, w3


@cute.jit
def _poll_raw_fast_v4(base: Int64, slot_bytes: int, n_ranks: int):
    """Straight-line Lamport poll of ``n_ranks`` 16-byte slots."""
    words = cute.make_rmem_tensor((n_ranks, 4), Int32)
    ready = Int32(0)
    while ready == 0:
        ready = Int32(1)
        for r in cutlass.range_constexpr(n_ranks):
            w = _lam.ld_volatile_v4(base + Int64(r * slot_bytes))
            words[r, 0], words[r, 1], words[r, 2], words[r, 3] = w[0], w[1], w[2], w[3]
            ready = ready & _lam.clean4(*w)
    return words


@cute.jit
def _store_helper_slots_v4(
    base_g: Int64,
    raw_smem: Int32,
    g_other: Int32,
    ltid: Int32,
    g_threads: int,
    slots_per_group: int,
):
    """Poll one helper group's ``slots_per_group`` rank slots and publish raw words to SMEM."""
    w_g = _poll_raw_fast_v4(base_g, HIDDEN_SIZE * 2, slots_per_group)
    for s in cutlass.range_constexpr(slots_per_group):
        slot_idx = g_other * Int32(slots_per_group) + Int32(s)
        off_b = (slot_idx * Int32(g_threads) + ltid) * Int32(16)
        _sts_v4_b32(raw_smem + off_b, w_g[s, 0], w_g[s, 1], w_g[s, 2], w_g[s, 3])


@cute.jit
def _reduce_multigroup_v4(
    w_g0,
    raw_smem: Int32,
    tidx: Int32,
    g_threads: int,
    world: int,
    slots_g0: int,
    chunk: int,
):
    """Rank-order FP32 sum matching ``lamport_ar.poll_reduce_v4`` from Group 0 registers + SMEM."""
    acc = [cutlass.Float32(0.0)] * 8
    for c0 in cutlass.range_constexpr(0, world, chunk):
        part = [cutlass.Float32(0.0)] * 8
        for r in cutlass.range_constexpr(c0, min(c0 + chunk, world)):
            if cutlass.const_expr(r < slots_g0):
                for q in cutlass.range_constexpr(4):
                    part[2 * q], part[2 * q + 1] = _lam.acc_bf16x2(
                        w_g0[r, q], part[2 * q], part[2 * q + 1]
                    )
            else:
                off_b = (Int32(r - slots_g0) * Int32(g_threads) + tidx) * Int32(16)
                sw = _lds_v4_b32(raw_smem + off_b)
                for q in cutlass.range_constexpr(4):
                    part[2 * q], part[2 * q + 1] = _lam.acc_bf16x2(
                        sw[q], part[2 * q], part[2 * q + 1]
                    )
        for i in cutlass.range_constexpr(8):
            acc[i] = _lam.add_f32(acc[i], part[i])
    return acc


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------


class AttnResFastKernel:
    """Vectorized variant: a cluster of ``c`` CTAs per token, one 16-byte vector per thread.

    Each CTA owns ``7168 / c`` contiguous elements and each thread eight of them (one 16-byte
    load per row), so a token's rows are read with ``8 x`` fewer instructions than by the
    per-element layout of the C++ kernels, and the statistics are summed in a different order:
    the results are not bit-identical to the C++ kernels (the updated prefix sum, an elementwise
    add, is). Before ``griddepcontrol.wait`` the snapshots' statistics, logits and their part of
    the softmax and of the mixture (``sum_n exp(logit_n - m) v_n``) are complete; after it the
    kernel reduces two numbers of the layer row (one cluster round), rescales the mixture and
    reduces its sum of squares (a second round).
    """

    def __init__(
        self,
        num_candidates: int,
        add_mode: int,
        use_pdl: bool,
        cluster: int = 4,
        lamport: bool = False,
        finish_world: int = 0,
        finish_chunk: int = 0,
        add_rn: bool = False,
        finish_two_shot: bool = False,
        mailbox: bool = False,
        early_trigger: bool = False,
        two_shot_bits: bool = False,
        write_pre_norm: bool = False,
        pre_poll_trigger: bool = False,
        poll_groups: int = 1,
        helper_clear: bool = False,
        mx_out: bool = False,
        quad: bool = False,
        ahead: bool = False,
        precomputed: bool = False,
        pf_chunk_bytes: int = 0,
    ):
        if not MIN_CANDIDATES <= num_candidates <= MAX_CANDIDATES:
            raise ValueError(f"num_candidates={num_candidates} not in [2, 12]")
        if two_shot_bits and (not finish_world or finish_two_shot):
            raise ValueError("two_shot_bits applies to the one-shot finish")
        # One-shot finish with the two-shot transport's addend: the owner's broadcast word, whose
        # -0 halves are +0 (lamport_ar.finish_two_shot_v4).
        self.two_shot_bits = two_shot_bits
        self.pf_chunk_bytes = int(pf_chunk_bytes)
        if mailbox and (add_mode != ADD_PREFIX or lamport or not add_rn):
            raise ValueError("the mailbox addend is an ADD_PREFIX variant with add_rn, no Lamport")
        # The addend is the fused latent-MoE tail's output in its symmetric mailbox: polled
        # until every BF16 lane has arrived, then re-armed (see _poll_mailbox_v4).
        self.mailbox = mailbox
        if add_mode not in (ADD_NONE, ADD_PREFIX, ADD_MOE) or cluster not in (4, 8):
            raise ValueError(f"add_mode={add_mode} cluster={cluster}")
        if lamport and add_mode != ADD_PREFIX:
            raise ValueError("the Lamport addend is an ADD_PREFIX variant")
        if finish_world and (not lamport or finish_world < 2 or finish_chunk < 1):
            raise ValueError(
                f"the finish needs the Lamport addend, finish_world={finish_world} >= 2 "
                f"and finish_chunk={finish_chunk} >= 1"
            )
        if finish_two_shot and not finish_world:
            raise ValueError("finish_two_shot needs finish_world")
        if add_rn and add_mode != ADD_PREFIX:
            raise ValueError("add_rn selects the rounding of the ADD_PREFIX add")
        if poll_groups not in (1, 2, 4):
            raise ValueError(f"poll_groups={poll_groups} not in (1, 2, 4)")
        self.split2_twoshot = False
        self.split4_twoshot = False
        self.split8_twoshot = False
        self.split_2s_groups = 1
        if poll_groups > 1:
            if (
                finish_world <= 0
                or finish_two_shot
                or cluster != 8
                or finish_world % poll_groups != 0
            ):
                raise ValueError(
                    f"poll_groups={poll_groups} requires one-shot cluster=8 with finish_world "
                    f"divisible by poll_groups (got finish_world={finish_world}, "
                    f"finish_two_shot={finish_two_shot}, cluster={cluster})"
                )
            helper_clear = True
        if helper_clear and finish_world <= 0:
            raise ValueError("helper_clear requires finish_world > 0")
        self.lamport = lamport
        # Finish: the addend is the pushed all-reduce over ``finish_world`` ranks, which this
        # kernel completes with the one-shot or (``finish_two_shot``) the two-shot transport (0:
        # the result of a finished two-shot all-reduce, polled from its broadcast stage).
        self.finish_world = finish_world
        self.finish_chunk = finish_chunk
        self.finish_two_shot = finish_two_shot
        self.poll_groups = poll_groups
        self.helper_clear = helper_clear
        # bf16(prefix + addend) with a round-to-nearest add (the MoE residual update's
        # arithmetic) instead of the C++ kernels' fast-math add.
        self.add_rn = add_rn
        # A Lamport finish or mailbox consumer polls its self-validating addend and computes the
        # mix before ``griddepcontrol.wait``, holding all global stores (and re-arms / state
        # rotation) until after the wait; without PDL the grid starts after its predecessor anyway.
        self.early_poll = finish_world > 0 or mailbox
        # Release the dependent grid early: before snapshot reduction on mailbox calls and
        # one-shot cluster=8 Lamport-finish calls (``pre_snap_trigger``), before dirty-buffer
        # clear and NVLink polling on other Lamport-finish calls (``pre_poll_trigger``), or right
        # after the self-validating poll otherwise.
        self.pre_poll_trigger = pre_poll_trigger and use_pdl and (finish_world > 0 or mailbox)
        _tp32_opt = _environment.get("TRTLLM_K31_ATTN_RES_TP32_OPT", "0").strip().lower() in ("1", "full", "regonly", "hclear_nocap", "presnap_nocap", "true", "yes", "on")
        self.pre_snap_trigger = self.pre_poll_trigger and (
            mailbox
            or (finish_world > 0 and not finish_two_shot and cluster == 8)
            or (_tp32_opt and finish_world == 32 and finish_two_shot and cluster == 8)
        )
        self.early_trigger = (early_trigger or self.pre_poll_trigger) and use_pdl
        self.write_pre_norm = write_pre_norm
        # MXFP8 copy of the output (E4M3 codes + UE8M0 scales of every 32 elements, the mid-M MXFP8
        # GEMM's activation layout, the bits of its Mxfp8MidQuantKernel). Its three addresses travel in
        # the Lamport / pre-norm arguments, which this variant does not use.
        if mx_out and (
            lamport or write_pre_norm or finish_world or poll_groups > 1 or helper_clear
        ):
            raise ValueError("mx_out excludes the Lamport addend and the pre-norm output")
        if ahead and (not helper_clear or precomputed or mx_out):
            raise ValueError("ahead requires helper_clear=True and excludes precomputed/mx_out")
        if precomputed and (ahead or finish_world > 0):
            raise ValueError("precomputed excludes ahead and lamport_finish")
        self.mx_out = mx_out
        self.quad = quad
        self.ahead = ahead
        self.precomputed = precomputed
        self.packed_snapshots = 0
        self.kda_polls = 0
        self.post_operands = False
        self.n = num_candidates
        self.k = num_candidates - 1
        self.c = cluster
        self.add_mode = add_mode
        self.use_pdl = use_pdl
        self.vecs = HIDDEN_SIZE // 8 // cluster  # 16-byte vectors per CTA, one per thread
        self.g_threads = (self.vecs + 31) // 32 * 32
        self.warps = self.g_threads // 32
        self.parts = cluster * self.warps  # warp partials per token
        assert self.parts <= 32
        if poll_groups > 1:
            self.helper_threads = (poll_groups - 1) * self.g_threads
            self.threads = poll_groups * self.g_threads
            self.slots_per_group = finish_world // poll_groups
            self.raw_smem_words = (poll_groups - 1) * self.slots_per_group * self.g_threads * 4
        elif helper_clear:
            _s8_env = _environment.get("TRTLLM_K31_ATTN_RES_2SHOT_SPLIT8", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            _s4_env = _environment.get("TRTLLM_K31_ATTN_RES_2SHOT_SPLIT4", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            _s2_env = _environment.get("TRTLLM_K31_ATTN_RES_2SHOT_SPLIT2", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            _no_col = not _lam.lamport_col_twoshot_enabled(finish_world, HIDDEN_SIZE)
            self.split8_twoshot = (
                _s8_env
                and finish_two_shot
                and finish_world in (16, 32)
                and cluster == 8
                and _no_col
            )
            self.split4_twoshot = (
                not self.split8_twoshot
                and _s4_env
                and finish_two_shot
                and finish_world in (4, 16, 32)
                and cluster == 8
                and _no_col
            )
            self.split2_twoshot = (
                not self.split8_twoshot
                and not self.split4_twoshot
                and _s2_env
                and finish_two_shot
                and finish_world in (4, 16, 32)
                and _no_col
            )
            self.split_2s_groups = (
                8 if self.split8_twoshot else (4 if self.split4_twoshot else (2 if self.split2_twoshot else 1))
            )
            if self.split_2s_groups > 1:
                self.helper_threads = (self.split_2s_groups - 1) * self.g_threads
                self.raw_smem_words = (self.split_2s_groups - 1) * self.g_threads * 8
            else:
                self.helper_threads = self.g_threads if ahead else 128
                self.raw_smem_words = 0
            self.threads = self.g_threads + self.helper_threads
            self.slots_per_group = finish_world
        else:
            self.helper_threads = 0
            self.threads = self.g_threads
            self.slots_per_group = finish_world
            self.raw_smem_words = 0
        # Snapshot statistics (sq, dot) per warp, padded to a power of two for the transpose sum.
        self.nvals = 2 * self.k
        self.width = 1 << (self.nvals - 1).bit_length()
        self.shift = 5 - (self.width.bit_length() - 1)

    @cute.jit
    def __call__(
        self,
        layer_addr: Int64,
        add_addr: Int64,
        add2_addr: Int64,
        block_addr: Int64,
        res_addr: Int64,
        rms_addr: Int64,
        out_w_addr: Int64,
        out_addr: Int64,
        upd_addr: Int64,
        lam_mc: Int64,
        lam_rank: Int32,
        m: Int32,
        eps: Float32,
        out_eps: Float32,
        pre_norm_addr: Int64,
        pre_norm_row_bytes: Int64,
        ahead_res_addr: Int64,
        ahead_rms_addr: Int64,
        ahead_premix_addr: Int64,
        ahead_scal_addr: Int64,
        ahead_eps: Float32,
        pf_ptr: Int64,
        pf_bytes: Int32,
        stream: cuda.CUstream,
    ):
        parts, nvals = self.parts, self.nvals
        snap_elems = 1 if self.precomputed else parts * nvals
        last_elems = parts * (4 if self.quad else 2)
        outsq_elems = 1 if self.quad else parts
        ahead_elems = parts * nvals if self.ahead else 1
        if cutlass.const_expr(self.poll_groups > 1 or self.split_2s_groups > 1):
            raw_words = self.raw_smem_words

            @cute.struct
            class SharedStorageMG:
                snap: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, snap_elems], 16]
                last: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, last_elems], 16]
                outsq: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, outsq_elems], 16]
                ahead_snap: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, ahead_elems], 16]
                mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 4], 16]
                raw: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, raw_words], 16]

            self.shared_storage = SharedStorageMG
        else:

            @cute.struct
            class SharedStorage:
                snap: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, snap_elems], 16]
                last: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, last_elems], 16]
                outsq: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, outsq_elems], 16]
                ahead_snap: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, ahead_elems], 16]
                mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 4], 16]

            self.shared_storage = SharedStorage
        kernel = self.kernel(
            layer_addr,
            add_addr,
            add2_addr,
            block_addr,
            res_addr,
            rms_addr,
            out_w_addr,
            out_addr,
            upd_addr,
            lam_mc,
            lam_rank,
            m,
            eps,
            out_eps,
            pre_norm_addr,
            pre_norm_row_bytes,
            ahead_res_addr,
            ahead_rms_addr,
            ahead_premix_addr,
            ahead_scal_addr,
            ahead_eps,
            pf_ptr,
            pf_bytes,
        )
        kernel.launch(
            grid=(m * self.c, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(self.c, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        layer_addr: Int64,
        add_addr: Int64,
        add2_addr: Int64,
        block_addr: Int64,
        res_addr: Int64,
        rms_addr: Int64,
        out_w_addr: Int64,
        out_addr: Int64,
        upd_addr: Int64,
        lam_mc: Int64,
        lam_rank: Int32,
        m: Int32,
        eps: Float32,
        out_eps: Float32,
        pre_norm_addr: Int64,
        pre_norm_row_bytes: Int64,
        ahead_res_addr: Int64,
        ahead_rms_addr: Int64,
        ahead_premix_addr: Int64,
        ahead_scal_addr: Int64,
        ahead_eps: Float32,
        pf_ptr: Int64,
        pf_bytes: Int32,
    ):
        c, parts, nvals = self.c, self.parts, self.nvals
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        snap_smem = storage.snap.data_ptr().toint()
        last_smem = storage.last.data_ptr().toint()
        outsq_smem = storage.outsq.data_ptr().toint()
        ahead_snap_smem = storage.ahead_snap.data_ptr().toint()
        mbar_smem = storage.mbar.data_ptr().toint()
        raw_smem = Int32(0)
        if cutlass.const_expr(self.poll_groups > 1 or self.split_2s_groups > 1):
            raw_smem = storage.raw.data_ptr().toint()

        token = bidx // c
        rank = bidx - token * c
        if cutlass.const_expr(
            self.finish_two_shot
            and not _lam.lamport_col_twoshot_enabled(self.finish_world, HIDDEN_SIZE)
        ):
            # The rows this rank owns in the two-shot call go to the first CTA groups.
            token = _lam.two_shot_token(token, m, lam_rank, self.finish_world)
        if tidx == 0:
            if cutlass.const_expr(not self.precomputed):
                _mbar_init(mbar_smem, 1)
                _mbar_arrive_expect_tx(mbar_smem, parts * nvals * 4)
            _mbar_init(mbar_smem + 8, 1)
            _mbar_arrive_expect_tx(mbar_smem + 8, parts * (4 if self.quad else 2) * 4)
            if cutlass.const_expr(not self.quad):
                _mbar_init(mbar_smem + 16, 1)
                _mbar_arrive_expect_tx(mbar_smem + 16, parts * 4)
            if cutlass.const_expr(self.ahead):
                _mbar_init(mbar_smem + 24, 1)
                _mbar_arrive_expect_tx(mbar_smem + 24, parts * nvals * 4)
            _fence_mbar_init()
        _cluster_arrive_relaxed()
        if cutlass.const_expr(self.pf_chunk_bytes > 0):
            if warp == Int32(0) and pf_bytes > Int32(0):
                n_ctas = m * Int32(c)
                chunk = Int32(self.pf_chunk_bytes)
                n_chunks = (pf_bytes + chunk - Int32(1)) // chunk
                pol = _p1_l2_policy_evict_normal()
                with cute.arch.elect_one():
                    for ci in cutlass.range(bidx, n_chunks, n_ctas, unroll=1):
                        off = Int64(ci) * Int64(self.pf_chunk_bytes)
                        rem = pf_bytes - Int32(off)
                        sz = rem if rem < chunk else chunk
                        sz = (sz >> Int32(4)) << Int32(4)
                        if sz > Int32(0):
                            _p1_ublkpf_l2_hint(pf_ptr + off, sz, pol)
        if cutlass.const_expr(self.pre_snap_trigger):
            # Release the dependent grid ahead of snapshot reduction and polling so it can
            # preload static read-only weights in parallel; its own ``griddepcontrol.wait`` still
            # waits for the upstream producer and this grid.
            _griddepcontrol_launch_dependents()

        if cutlass.const_expr(self.helper_clear):
            if tidx >= self.g_threads:
                h_tid = tidx - Int32(self.g_threads)
                cur_h, dirty_h, nbytes_h, dstages_h, c0_h, c1_h, c2_h, c3_h = _lam.lamport_state(
                    add2_addr
                )
                _s4_post_clr = (
                    self.split_2s_groups > 1
                    and _environment.get("TRTLLM_K31_SPLIT4_POST_CLEAR", "0").strip().lower()
                    in ("1", "true", "yes", "on")
                )
                if cutlass.const_expr(not _s4_post_clr):
                    _lam.clear_dirty_stages(
                        add_addr,
                        dirty_h,
                        nbytes_h,
                        dstages_h,
                        c0_h,
                        c1_h,
                        c2_h,
                        c3_h,
                        Int32(bidx * self.helper_threads + h_tid),
                        m * (c * self.helper_threads),
                    )
                if cutlass.const_expr(self.split_2s_groups > 1):
                    W_s2 = self.finish_world
                    G_s2 = self.split_2s_groups
                    sub_w = W_s2 // G_s2
                    sub_chunk = min(self.finish_chunk, sub_w)
                    g_h = h_tid // Int32(self.g_threads)  # 0..G_s2-2
                    l_h = h_tid - g_h * Int32(self.g_threads)
                    if token % Int32(W_s2) == lam_rank:
                        if l_h < Int32(self.vecs):
                            scatter_h = _lam.stage_addr(add_addr, cur_h, Int32(0), 2, nbytes_h)
                            byte_off_h = Int32(rank * self.vecs + l_h) * 16
                            r_start = (g_h + Int32(1)) * Int32(sub_w)
                            p1 = _lam.poll_reduce_v4(
                                scatter_h
                                + Int64((token // Int32(W_s2)) * W_s2 + r_start)
                                * Int64(HIDDEN_SIZE * 2)
                                + Int64(byte_off_h),
                                HIDDEN_SIZE * 2,
                                sub_w,
                                sub_chunk,
                            )
                            slot_b = (g_h * Int32(self.g_threads) + l_h) * Int32(32)
                            _sts_v4_f32(raw_smem + slot_b, p1[0], p1[1], p1[2], p1[3])
                            _sts_v4_f32(
                                raw_smem + slot_b + Int32(16), p1[4], p1[5], p1[6], p1[7]
                            )
                    _bar_arrive(2, self.threads)
                if cutlass.const_expr(_s4_post_clr):
                    _lam.clear_dirty_stages(
                        add_addr,
                        dirty_h,
                        nbytes_h,
                        dstages_h,
                        c0_h,
                        c1_h,
                        c2_h,
                        c3_h,
                        Int32(bidx * self.helper_threads + h_tid),
                        m * (c * self.helper_threads),
                    )
                _ahead_async = (
                    self.split_2s_groups == 1
                    and self.ahead
                    and self.poll_groups == 1
                    and _environment.get("TRTLLM_K31_ATTN_RES_AHEAD_ASYNC", "0").strip().lower()
                    in ("1", "true", "yes", "on")
                )
                if cutlass.const_expr(_ahead_async):
                    _bar_arrive(2, self.threads)
                if cutlass.const_expr(self.ahead):
                    if h_tid < self.g_threads:
                        self._ahead_body(
                            h_tid,
                            rank,
                            token,
                            ahead_snap_smem,
                            mbar_smem + 24,
                            block_addr,
                            ahead_res_addr,
                            ahead_rms_addr,
                            ahead_premix_addr,
                            ahead_scal_addr,
                            m,
                            ahead_eps,
                        )
                if cutlass.const_expr(self.poll_groups > 1):
                    W = self.finish_world
                    g_other = h_tid // Int32(self.g_threads)
                    ltid = h_tid - g_other * Int32(self.g_threads)
                    first_rank = (g_other + Int32(1)) * Int32(self.slots_per_group)
                    if ltid < self.vecs:
                        base_g = (
                            _lam.stage_addr(add_addr, cur_h, Int32(0), 1, nbytes_h)
                            + Int64(token * W + first_rank) * (HIDDEN_SIZE * 2)
                            + Int64(rank * self.vecs + ltid) * 16
                        )
                        _store_helper_slots_v4(
                            base_g,
                            raw_smem,
                            g_other,
                            ltid,
                            self.g_threads,
                            self.slots_per_group,
                        )
                if cutlass.const_expr(not _ahead_async and self.split_2s_groups == 1):
                    _bar_arrive(2, self.threads)
            else:
                self._group0_body(
                    bidx,
                    tidx,
                    warp,
                    lane,
                    rank,
                    token,
                    snap_smem,
                    last_smem,
                    outsq_smem,
                    mbar_smem,
                    raw_smem,
                    layer_addr,
                    add_addr,
                    add2_addr,
                    block_addr,
                    res_addr,
                    rms_addr,
                    out_w_addr,
                    out_addr,
                    upd_addr,
                    lam_mc,
                    lam_rank,
                    m,
                    eps,
                    out_eps,
                    pre_norm_addr,
                    pre_norm_row_bytes,
                    ahead_premix_addr,
                    ahead_scal_addr,
                )
        else:
            self._group0_body(
                bidx,
                tidx,
                warp,
                lane,
                rank,
                token,
                snap_smem,
                last_smem,
                outsq_smem,
                mbar_smem,
                raw_smem,
                layer_addr,
                add_addr,
                add2_addr,
                block_addr,
                res_addr,
                rms_addr,
                out_w_addr,
                out_addr,
                upd_addr,
                lam_mc,
                lam_rank,
                m,
                eps,
                out_eps,
                pre_norm_addr,
                pre_norm_row_bytes,
                ahead_premix_addr,
                ahead_scal_addr,
            )

    @cute.jit
    def _ahead_body(
        self,
        h_tid: Int32,
        rank: Int32,
        token: Int32,
        ahead_snap_smem: Int32,
        ahead_mbar_smem: Int32,
        block_addr: Int64,
        ahead_res_addr: Int64,
        ahead_rms_addr: Int64,
        ahead_premix_addr: Int64,
        ahead_scal_addr: Int64,
        m: Int32,
        ahead_eps: Float32,
    ):
        c, k, parts, nvals = self.c, self.k, self.parts, self.nvals
        warps, shift = self.warps, self.shift
        h_warp = h_tid >> Int32(5)
        h_lane = h_tid & Int32(31)
        valid = Int32(1)
        if cutlass.const_expr(self.vecs != self.g_threads):
            valid = Int32(h_tid < self.vecs)
        col = Int64(rank * self.vecs + h_tid) * 16
        row = Int64(token) * (HIDDEN_SIZE * 2)

        def load(addr, nc):
            if cutlass.const_expr(self.vecs != self.g_threads):
                return _ldg_v4_if(valid, addr, nc)
            return _ldg_v4(addr, nc)

        def unpack(words):
            out = []
            for w in words:
                lo, hi = _unpack_bf16x2(w)
                out.append(lo)
                out.append(hi)
            return out

        res_w = unpack(load(ahead_res_addr + col, True))
        rms_w = unpack(load(ahead_rms_addr + col, True))
        plane = Int64(m) * (HIDDEN_SIZE * 2)
        snaps = [load(block_addr + plane * n + row + col, True) for n in range(k)]
        q = [_mul_ftz(res_w[e], rms_w[e]) for e in range(8)]

        stats = []
        for n in cutlass.range_constexpr(k):
            s_f = unpack(snaps[n])
            sq = _zero_f32()
            dot = _zero_f32()
            for e in cutlass.range_constexpr(8):
                sq = _fma(s_f[e], s_f[e], sq)
                dot = _fma(s_f[e], q[e], dot)
            stats.append(sq)
            stats.append(dot)
        for _ in cutlass.range_constexpr(self.width - nvals):
            stats.append(_zero_f32())
        warp_stat = _warp_transpose_sum(stats, h_lane)
        pair_lanes = 1 << (shift + 1)
        pair_idx = h_lane >> (shift + 1)
        sub2 = h_lane & (pair_lanes - 1)
        is_odd = (h_lane >> shift) & 1
        partner = _shfl_xor(warp_stat, 1 << shift)
        pair_sq = _selp(is_odd, partner, warp_stat)
        pair_dot = _selp(is_odd, warp_stat, partner)
        _cluster_wait()
        slot = ahead_snap_smem + ((rank * warps + h_warp) * k + pair_idx) * 8
        if cutlass.const_expr(pair_lanes >= c):
            if pair_idx < k:
                if sub2 < c:
                    _st_async_v2_f32(slot, sub2, ahead_mbar_smem, pair_sq, pair_dot)
        else:
            if pair_idx < k:
                for step in cutlass.range_constexpr(c // pair_lanes):
                    _st_async_v2_f32(slot, sub2 + step * pair_lanes, ahead_mbar_smem, pair_sq, pair_dot)
        _mbar_wait_cluster(ahead_mbar_smem)

        logit = _neg_flt_max()
        if h_lane < k:
            tot_sq = _zero_f32()
            tot_dot = _zero_f32()
            for j in cutlass.range_constexpr(parts):
                tot_sq = _add(tot_sq, _lds_f32(ahead_snap_smem + (j * nvals + 2 * h_lane) * 4))
                tot_dot = _add(tot_dot, _lds_f32(ahead_snap_smem + (j * nvals + 2 * h_lane + 1) * 4))
            logit = _mul_ftz(tot_dot, _rsigma(tot_sq, ahead_eps))
        snap_max = _warp_max(logit)
        weight = _zero_f32()
        if h_lane < k:
            weight = _ex2_scaled(_add(logit, -snap_max))
        snap_sum = _warp_sum(weight)
        premix = [_zero_f32() for _ in range(8)]
        for n in cutlass.range_constexpr(k):
            w_n = _shfl_idx(weight, n)
            s_f = unpack(snaps[n])
            for e in cutlass.range_constexpr(8):
                premix[e] = _fma(w_n, s_f[e], premix[e])
        col_f32 = Int64(rank * self.vecs + h_tid) * 32
        row_f32 = Int64(token) * (HIDDEN_SIZE * 4)
        _stg_v4_f32_if(
            valid,
            ahead_premix_addr + row_f32 + col_f32,
            premix[0],
            premix[1],
            premix[2],
            premix[3],
        )
        _stg_v4_f32_if(
            valid,
            ahead_premix_addr + row_f32 + col_f32 + Int64(16),
            premix[4],
            premix[5],
            premix[6],
            premix[7],
        )
        if rank == 0:
            if h_tid == 0:
                _stg_v2_f32(ahead_scal_addr + Int64(token) * 8, snap_max, snap_sum)

    @cute.jit
    def _group0_body(
        self,
        bidx: Int32,
        tidx: Int32,
        warp: Int32,
        lane: Int32,
        rank: Int32,
        token: Int32,
        snap_smem: Int32,
        last_smem: Int32,
        outsq_smem: Int32,
        mbar_smem: Int32,
        raw_smem: Int32,
        layer_addr: Int64,
        add_addr: Int64,
        add2_addr: Int64,
        block_addr: Int64,
        res_addr: Int64,
        rms_addr: Int64,
        out_w_addr: Int64,
        out_addr: Int64,
        upd_addr: Int64,
        lam_mc: Int64,
        lam_rank: Int32,
        m: Int32,
        eps: Float32,
        out_eps: Float32,
        pre_norm_addr: Int64,
        pre_norm_row_bytes: Int64,
        ahead_premix_addr: Int64,
        ahead_scal_addr: Int64,
    ):
        c, k, parts, nvals = self.c, self.k, self.parts, self.nvals
        warps, shift = self.warps, self.shift
        valid = Int32(1)
        if cutlass.const_expr(self.vecs != self.g_threads):
            valid = Int32(tidx < self.vecs)
        col = Int64(rank * self.vecs + tidx) * 16
        row = Int64(token) * (HIDDEN_SIZE * 2)

        def load(addr, nc):
            if cutlass.const_expr(self.vecs != self.g_threads):
                return _ldg_v4_if(valid, addr, nc)
            return _ldg_v4(addr, nc)

        def unpack(words):
            out = []
            for w in words:
                lo, hi = _unpack_bf16x2(w)
                out.append(lo)
                out.append(hi)
            return out

        # ---- prologue: everything that does not depend on the previous grid ----
        res_w = unpack(load(res_addr + col, True))
        rms_w = unpack(load(rms_addr + col, True))
        # The R72 OPUSH two-shot mix uses these only after the finish.
        # Keep the stage-1 live set small; do not reload a snapshot or state.
        out_w = []
        prefix = []
        if cutlass.const_expr(not self.post_operands):
            out_w = load(out_w_addr + col, True)
            if cutlass.const_expr(self.add_mode != ADD_NONE):
                prefix = load(layer_addr + row + col, True)
        q = [_mul_ftz(res_w[e], rms_w[e]) for e in range(8)]

        if cutlass.const_expr(self.precomputed):
            col_f32 = Int64(rank * self.vecs + tidx) * 32
            row_f32 = Int64(token) * (HIDDEN_SIZE * 4)
            if cutlass.const_expr(self.vecs != self.g_threads):
                pm0 = _ldg_v4_f32_if(valid, ahead_premix_addr + row_f32 + col_f32)
                pm1 = _ldg_v4_f32_if(valid, ahead_premix_addr + row_f32 + col_f32 + Int64(16))
            else:
                pm0 = _ldg_v4_f32(ahead_premix_addr + row_f32 + col_f32)
                pm1 = _ldg_v4_f32(ahead_premix_addr + row_f32 + col_f32 + Int64(16))
            premix = [pm0[0], pm0[1], pm0[2], pm0[3], pm1[0], pm1[1], pm1[2], pm1[3]]
            snap_max, snap_sum = _ldg_v2_f32(ahead_scal_addr + Int64(token) * 8)
            _cluster_wait()
        else:
            plane = Int64(m) * (HIDDEN_SIZE * 2)
            snaps = [load(block_addr + plane * n + row + col, True) for n in range(k)]
            stats = []
            for n in cutlass.range_constexpr(k):
                s_f = unpack(snaps[n])
                sq = _zero_f32()
                dot = _zero_f32()
                for e in cutlass.range_constexpr(8):
                    sq = _fma(s_f[e], s_f[e], sq)
                    dot = _fma(s_f[e], q[e], dot)
                stats.append(sq)
                stats.append(dot)
            for _ in cutlass.range_constexpr(self.width - nvals):
                stats.append(_zero_f32())
            warp_stat = _warp_transpose_sum(stats, lane)
            pair_lanes = 1 << (shift + 1)
            pair_idx = lane >> (shift + 1)
            sub2 = lane & (pair_lanes - 1)
            is_odd = (lane >> shift) & 1
            partner = _shfl_xor(warp_stat, 1 << shift)
            pair_sq = _selp(is_odd, partner, warp_stat)
            pair_dot = _selp(is_odd, warp_stat, partner)
            _cluster_wait()
            slot = snap_smem + ((rank * warps + warp) * k + pair_idx) * 8
            if cutlass.const_expr(pair_lanes >= c):
                if pair_idx < k:
                    if sub2 < c:
                        _st_async_v2_f32(slot, sub2, mbar_smem, pair_sq, pair_dot)
            else:
                if pair_idx < k:
                    for step in cutlass.range_constexpr(c // pair_lanes):
                        _st_async_v2_f32(slot, sub2 + step * pair_lanes, mbar_smem, pair_sq, pair_dot)
            _mbar_wait_cluster(mbar_smem)

            post_meta = self.packed_snapshots == 8
            if cutlass.const_expr(self.packed_snapshots > 0 and not post_meta):
                # OPUSH issued its own wait before triggering this grid. Rotation
                # state is stable. Do not hoist any dirty clear or payload load.
                snap_flags = _lam.lamport_state(add2_addr)

            # Snapshot totals (lane n < k), logits and the snapshot part of the softmax.
            logit = _neg_flt_max()
            if lane < k:
                tot_sq = _zero_f32()
                tot_dot = _zero_f32()
                for j in cutlass.range_constexpr(parts):
                    tot_sq = _add(tot_sq, _lds_f32(snap_smem + (j * nvals + 2 * lane) * 4))
                    tot_dot = _add(tot_dot, _lds_f32(snap_smem + (j * nvals + 2 * lane + 1) * 4))
                logit = _mul_ftz(tot_dot, _rsigma(tot_sq, eps))
            snap_max = _warp_max(logit)
            weight = _zero_f32()
            if lane < k:
                weight = _ex2_scaled(_add(logit, -snap_max))
            snap_sum = _warp_sum(weight)
            # With eight packed snapshots do not keep flags/clear state or
            # their address across the parallel 28-pair shared reduction.
            if cutlass.const_expr(post_meta):
                # Join all seven warps after reducing snapshot statistics.
                # The N=9 specialization has no helper warps or partial CTAs.
                _bar_sync(3, self.g_threads)
                snap_flags = _lam.lamport_state(add2_addr)
            premix = [_zero_f32() for _ in range(8)]
            if cutlass.const_expr(self.packed_snapshots > 0):
                selectors = _snap_selectors(snap_flags[0], snap_flags[4])
            for n in cutlass.range_constexpr(k):
                w_n = _shfl_idx(weight, n)
                if cutlass.const_expr(n < self.packed_snapshots):
                    s_f = []
                    for word in snaps[n]:
                        lo, hi = _late_bf16x2(word, selectors)
                        s_f.append(lo)
                        s_f.append(hi)
                else:
                    s_f = unpack(snaps[n])
                for e in cutlass.range_constexpr(8):
                    premix[e] = _fma(w_n, s_f[e], premix[e])

        premix_sq = _zero_f32()
        if cutlass.const_expr(self.quad):
            for e in cutlass.range_constexpr(8):
                premix_sq = _fma(premix[e], premix[e], premix_sq)

        # ---- wait for the previous grid (early_poll: after the mix, before the first store) ----
        if cutlass.const_expr(self.use_pdl and not self.early_poll):
            _griddepcontrol_wait()
            if cutlass.const_expr(self.early_trigger):
                _griddepcontrol_launch_dependents()

        upd_words = []
        arr_old = Int32(0)  # early_poll: thread 0's arrival count (arrive_count / arrive_rotate)
        if cutlass.const_expr(self.add_mode == ADD_PREFIX):
            if cutlass.const_expr(self.lamport and self.finish_world > 0):
                # The addend is the all-reduce whose input every rank pushed into the next call on a
                # Lamport workspace (add_addr: its local unicast base, add2_addr: its state flags,
                # lam_mc: its multicast base, lam_rank: this rank), and this kernel is the call's
                # finish: it reads the rotation state, counts its CTA (the last one advances the
                # state) and re-arms the previous call's buffer. One-shot transport: it sums the
                # token's slot of every rank in rank order like lamport_ar.run_lamport_finish.
                # Two-shot transport: on the token's owner it sums the scatter slots and
                # multicasts the row, elsewhere it polls the broadcast row. Padding threads past
                # the row (valid == 0, e.g. 112..127 at c=8) skip polling and contribute zeros.
                # All of it runs before the wait (the producer released this grid after its own
                # wait, so the state is final and the dirty buffer's readers are done), except
                # the state advance, which follows the wait (below).
                W = self.finish_world
                if cutlass.const_expr(self.helper_clear):
                    cur, _d, nbytes, _s = _lam.ld_volatile_v4(add2_addr)
                    if cutlass.const_expr(self.pre_poll_trigger and not self.pre_snap_trigger):
                        _griddepcontrol_launch_dependents()
                else:
                    if cutlass.const_expr(self.packed_snapshots > 0):
                        cur, dirty, nbytes, dstages, c0, c1, c2, c3 = snap_flags
                    else:
                        cur, dirty, nbytes, dstages, c0, c1, c2, c3 = _lam.lamport_state(add2_addr)
                    if cutlass.const_expr(self.pre_poll_trigger and not self.pre_snap_trigger):
                        # Release the dependent grid (e.g. MoE front) before dirty-buffer re-arm
                        # and NVLink polling so it can preload static read-only weights in parallel
                        # with both; its own ``griddepcontrol.wait`` still waits for the push
                        # producer and this grid.
                        _griddepcontrol_launch_dependents()
                    _lam.clear_dirty_stages(
                        add_addr,
                        dirty,
                        nbytes,
                        dstages,
                        c0,
                        c1,
                        c2,
                        c3,
                        Int32(bidx * self.g_threads + tidx),
                        m * (c * self.g_threads),
                    )
                # Every valid thread polls its slots from the start, while the producer still runs.
                if cutlass.const_expr(self.finish_two_shot and self.split_2s_groups > 1):
                    G_s2 = self.split_2s_groups
                    sub_w = W // G_s2
                    sub_chunk = min(self.finish_chunk, sub_w)
                    byte_off = Int32(rank * self.vecs + tidx) * 16
                    w0, w1, w2, w3 = Int32(0), Int32(0), Int32(0), Int32(0)
                    if token % Int32(W) == lam_rank:
                        p0_0 = _zero_f32()
                        p0_1 = _zero_f32()
                        p0_2 = _zero_f32()
                        p0_3 = _zero_f32()
                        p0_4 = _zero_f32()
                        p0_5 = _zero_f32()
                        p0_6 = _zero_f32()
                        p0_7 = _zero_f32()
                        if valid != 0:
                            scatter = _lam.stage_addr(add_addr, cur, Int32(0), 2, nbytes)
                            p0 = _lam.poll_reduce_v4(
                                scatter
                                + Int64((token // Int32(W)) * W) * Int64(HIDDEN_SIZE * 2)
                                + Int64(byte_off),
                                HIDDEN_SIZE * 2,
                                sub_w,
                                sub_chunk,
                            )
                            p0_0, p0_1, p0_2, p0_3 = p0[0], p0[1], p0[2], p0[3]
                            p0_4, p0_5, p0_6, p0_7 = p0[4], p0[5], p0[6], p0[7]
                        _bar_sync(2, self.threads)
                        if valid != 0:
                            p1a = _lds_v4_f32(raw_smem + tidx * Int32(32))
                            p1b = _lds_v4_f32(raw_smem + tidx * Int32(32) + Int32(16))
                            s0 = _lam.add_f32(p0_0, p1a[0])
                            s1 = _lam.add_f32(p0_1, p1a[1])
                            s2 = _lam.add_f32(p0_2, p1a[2])
                            s3 = _lam.add_f32(p0_3, p1a[3])
                            s4 = _lam.add_f32(p0_4, p1b[0])
                            s5 = _lam.add_f32(p0_5, p1b[1])
                            s6 = _lam.add_f32(p0_6, p1b[2])
                            s7 = _lam.add_f32(p0_7, p1b[3])
                            if cutlass.const_expr(G_s2 >= 4):
                                for pair_g in cutlass.range_constexpr(1, G_s2 // 2):
                                    ga = pair_g * 2 - 1
                                    gb = pair_g * 2
                                    p2a = _lds_v4_f32(raw_smem + (Int32(ga * self.g_threads) + tidx) * Int32(32))
                                    p2b = _lds_v4_f32(raw_smem + (Int32(ga * self.g_threads) + tidx) * Int32(32) + Int32(16))
                                    p3a = _lds_v4_f32(raw_smem + (Int32(gb * self.g_threads) + tidx) * Int32(32))
                                    p3b = _lds_v4_f32(raw_smem + (Int32(gb * self.g_threads) + tidx) * Int32(32) + Int32(16))
                                    s0 = _lam.add_f32(s0, _lam.add_f32(p2a[0], p3a[0]))
                                    s1 = _lam.add_f32(s1, _lam.add_f32(p2a[1], p3a[1]))
                                    s2 = _lam.add_f32(s2, _lam.add_f32(p2a[2], p3a[2]))
                                    s3 = _lam.add_f32(s3, _lam.add_f32(p2a[3], p3a[3]))
                                    s4 = _lam.add_f32(s4, _lam.add_f32(p2b[0], p3b[0]))
                                    s5 = _lam.add_f32(s5, _lam.add_f32(p2b[1], p3b[1]))
                                    s6 = _lam.add_f32(s6, _lam.add_f32(p2b[2], p3b[2]))
                                    s7 = _lam.add_f32(s7, _lam.add_f32(p2b[3], p3b[3]))
                            w0 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(s0, s1))
                            w1 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(s2, s3))
                            w2 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(s4, s5))
                            w3 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(s6, s7))
                            bcast_mc = _lam.stage_addr(lam_mc, cur, Int32(1), 2, nbytes)
                            _lam.multimem_st_v4(
                                bcast_mc + Int64(token * HIDDEN_SIZE) * 2 + Int64(byte_off),
                                w0,
                                w1,
                                w2,
                                w3,
                            )
                    else:
                        if valid != 0:
                            src = (
                                _lam.stage_addr(add_addr, cur, Int32(1), 2, nbytes)
                                + Int64(token * HIDDEN_SIZE) * 2
                            )
                            wb = _lam.ld_volatile_v4(src + Int64(byte_off))
                            while _lam.clean4(*wb) == 0:
                                wb = _lam.ld_volatile_v4(src + Int64(byte_off))
                            w0, w1, w2, w3 = wb[0], wb[1], wb[2], wb[3]
                        _bar_sync(2, self.threads)
                    addend = unpack([w0, w1, w2, w3])
                    if tidx == 0:
                        arr_old = _lam.arrive_count(add2_addr)
                elif cutlass.const_expr(self.finish_two_shot):
                    if cutlass.const_expr(self.vecs != self.g_threads):
                        w0, w1, w2, w3 = Int32(0), Int32(0), Int32(0), Int32(0)
                        if valid != 0:
                            w0, w1, w2, w3 = _lam.finish_two_shot_v4(
                                add_addr,
                                lam_mc,
                                cur,
                                nbytes,
                                token,
                                Int32(rank * self.vecs + tidx) * 16,
                                lam_rank,
                                Int32(1),
                                W,
                                self.finish_chunk,
                                HIDDEN_SIZE,
                            )
                        addend = unpack([w0, w1, w2, w3])
                    else:
                        if cutlass.const_expr(self.kda_polls > 0):
                            words = _kda_finish_row(
                                self.kda_polls,
                                add_addr,
                                lam_mc,
                                cur,
                                nbytes,
                                token,
                                Int32(rank * self.vecs + tidx) * 16,
                                lam_rank,
                                Int32(1),
                                W,
                                self.finish_chunk,
                                HIDDEN_SIZE,
                            )
                        else:
                            words = _lam.finish_two_shot_v4(
                                add_addr,
                                lam_mc,
                                cur,
                                nbytes,
                                token,
                                Int32(rank * self.vecs + tidx) * 16,
                                lam_rank,
                                Int32(1),
                                W,
                                self.finish_chunk,
                                HIDDEN_SIZE,
                            )
                        addend = unpack(words)
                    if cutlass.const_expr(self.helper_clear):
                        _bar_sync(2, self.threads)
                    else:
                        _bar_sync(1, self.g_threads)
                    if cutlass.const_expr(self.post_operands):
                        # Only read immutable operands here. No UC, flags, or history reload.
                        out_w = load(out_w_addr + col, True)
                        prefix = load(layer_addr + row + col, True)
                    if tidx == 0:
                        arr_old = _lam.arrive_count(add2_addr)
                elif cutlass.const_expr(self.poll_groups > 1):
                    S = self.slots_per_group
                    w_g0 = cute.make_rmem_tensor((S, 4), Int32)
                    for s_i in cutlass.range_constexpr(S):
                        for q_i in cutlass.range_constexpr(4):
                            w_g0[s_i, q_i] = Int32(0)
                    if valid != 0:
                        base_0 = (
                            _lam.stage_addr(add_addr, cur, Int32(0), 1, nbytes)
                            + Int64(token * W) * (HIDDEN_SIZE * 2)
                            + Int64(rank * self.vecs + tidx) * 16
                        )
                        polled_0 = _poll_raw_fast_v4(base_0, HIDDEN_SIZE * 2, S)
                        for s_i in cutlass.range_constexpr(S):
                            for q_i in cutlass.range_constexpr(4):
                                w_g0[s_i, q_i] = polled_0[s_i, q_i]
                    _bar_sync(2, self.threads)
                    if tidx == 0:
                        arr_old = _lam.arrive_count(add2_addr)
                    a0 = _zero_f32()
                    a1 = _zero_f32()
                    a2 = _zero_f32()
                    a3 = _zero_f32()
                    a4 = _zero_f32()
                    a5 = _zero_f32()
                    a6 = _zero_f32()
                    a7 = _zero_f32()
                    if valid != 0:
                        acc_v = _reduce_multigroup_v4(
                            w_g0, raw_smem, tidx, self.g_threads, W, S, self.finish_chunk
                        )
                        a0, a1, a2, a3 = acc_v[0], acc_v[1], acc_v[2], acc_v[3]
                        a4, a5, a6, a7 = acc_v[4], acc_v[5], acc_v[6], acc_v[7]
                    acc = [a0, a1, a2, a3, a4, a5, a6, a7]
                    if cutlass.const_expr(self.two_shot_bits):
                        words = [
                            _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[2 * i], acc[2 * i + 1]))
                            for i in range(4)
                        ]
                        addend = unpack([_selp_b32(valid, w, Int32(0)) for w in words])
                    else:
                        addend = [_selp(valid, _round_bf16(a), _zero_f32()) for a in acc]
                else:
                    if cutlass.const_expr(self.vecs != self.g_threads):
                        a0 = _zero_f32()
                        a1 = _zero_f32()
                        a2 = _zero_f32()
                        a3 = _zero_f32()
                        a4 = _zero_f32()
                        a5 = _zero_f32()
                        a6 = _zero_f32()
                        a7 = _zero_f32()
                        if valid != 0:
                            acc_v = _lam.poll_reduce_v4(
                                _lam.stage_addr(add_addr, cur, Int32(0), 1, nbytes)
                                + Int64(token * W) * (HIDDEN_SIZE * 2)
                                + Int64(rank * self.vecs + tidx) * 16,
                                HIDDEN_SIZE * 2,
                                W,
                                self.finish_chunk,
                            )
                            a0, a1, a2, a3 = acc_v[0], acc_v[1], acc_v[2], acc_v[3]
                            a4, a5, a6, a7 = acc_v[4], acc_v[5], acc_v[6], acc_v[7]
                        acc = [a0, a1, a2, a3, a4, a5, a6, a7]
                    else:
                        acc = _lam.poll_reduce_v4(
                            _lam.stage_addr(add_addr, cur, Int32(0), 1, nbytes)
                            + Int64(token * W) * (HIDDEN_SIZE * 2)
                            + Int64(rank * self.vecs + tidx) * 16,
                            HIDDEN_SIZE * 2,
                            W,
                            self.finish_chunk,
                        )
                    if cutlass.const_expr(self.two_shot_bits):
                        words = [
                            _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[2 * i], acc[2 * i + 1]))
                            for i in range(4)
                        ]
                        addend = unpack([_selp_b32(valid, w, Int32(0)) for w in words])
                    else:
                        addend = [_selp(valid, _round_bf16(a), _zero_f32()) for a in acc]
                    # Every thread of this CTA has seen its vectors of every rank, so every
                    # producer CTA that pushed them has read the rotation state (the push address
                    # depends on it); once every CTA of this grid has counted itself, the last one
                    # may advance it. The count is a relaxed atomic issued here whose result thread
                    # 0 reads only after its stores (arrive_rotate below): its round trip overlaps
                    # the mix instead of delaying warp 0 into the cluster rounds.
                    if cutlass.const_expr(self.helper_clear):
                        _bar_sync(2, self.threads)
                    else:
                        _bar_sync(1, self.g_threads)
                    if tidx == 0:
                        arr_old = _lam.arrive_count(add2_addr)
                if cutlass.const_expr(self.early_trigger and not self.pre_poll_trigger):
                    _griddepcontrol_launch_dependents()
            elif cutlass.const_expr(self.mailbox):
                # The addend is the fused MoE tail's [M, 7168] output in the local copy of its
                # multicast mailbox (add_addr), written by every rank's up-projection shard:
                # polled per vector before ``griddepcontrol.wait`` (every empty lane holds ``-0``)
                # and re-armed after the wait alongside the output stores. Threads past the row
                # neither poll nor store (their vector is another thread's).
                addend = unpack(_poll_mailbox_v4(valid, add_addr + row + col))
                if cutlass.const_expr(self.early_trigger and not self.pre_poll_trigger):
                    _griddepcontrol_launch_dependents()
            elif cutlass.const_expr(self.lamport):
                # The addend is the result of the MNNVL all-reduce that completed last on a Lamport
                # workspace (add_addr: its local unicast base, add2_addr: its state flags), finished
                # without the gather: polled from the broadcast stage of the call's buffer (see
                # lamport_ar.poll_result_v4). Threads past the row poll the row's first vector
                # and use zeros.
                off = _selp_b32(valid, Int32(rank * self.vecs + tidx) * 16, Int32(0))
                polled = _lamport_ops().poll_result_v4(
                    add_addr, add2_addr, Int32(token), off, HIDDEN_SIZE
                )
                addend = unpack([_selp_b32(valid, w, Int32(0)) for w in polled])
            else:
                addend = unpack(load(add_addr + row + col, False))
            pre = unpack(prefix)
            if cutlass.const_expr(self.add_rn):
                x = [_round_bf16(_add(pre[e], addend[e])) for e in range(8)]
            else:
                x = [_round_bf16(_add_ftz(pre[e], addend[e])) for e in range(8)]
        elif cutlass.const_expr(self.add_mode == ADD_MOE):
            routed = unpack(load(add_addr + row + col, False))
            shared = unpack(load(add2_addr + row + col, False))
            pre = unpack(prefix)
            x = [
                _round_bf16(_add(pre[e], _round_bf16(_add(routed[e], shared[e])))) for e in range(8)
            ]
        else:
            x = unpack(load(layer_addr + row + col, False))
        if cutlass.const_expr(self.add_mode != ADD_NONE):
            upd_words = [_pack_bf16x2(x[2 * i], x[2 * i + 1]) for i in range(4)]
            if cutlass.const_expr(not self.early_poll):
                _stg_v4_if(valid, upd_addr + row + col, upd_words)

        w_out = unpack(out_w)
        mixed_words = []
        if cutlass.const_expr(self.quad):
            sq = _zero_f32()
            dot = _zero_f32()
            cross = _zero_f32()
            for e in cutlass.range_constexpr(8):
                sq = _fma(x[e], x[e], sq)
                dot = _fma(x[e], q[e], dot)
                cross = _fma(premix[e], x[e], cross)
            # Lanes 0..7: sq, 8..15: dot, 16..23: cross, 24..31: premix_sq (c in {4, 8} <= 8).
            qv = _warp_transpose_sum([sq, dot, cross, premix_sq], lane)
            q_dot = _shfl_xor(qv, 8)
            q_cross = _shfl_xor(qv, 16)
            q_psq = _shfl_xor(qv, 24)
            if lane < c:
                _st_async_v4_f32(
                    last_smem + (rank * warps + warp) * 16,
                    lane,
                    mbar_smem + 8,
                    qv,
                    q_dot,
                    q_cross,
                    q_psq,
                )
            _mbar_wait_cluster(mbar_smem + 8)
            part_sq = _zero_f32()
            part_dot = _zero_f32()
            part_cross = _zero_f32()
            part_psq = _zero_f32()
            if lane < parts:
                part_sq, part_dot, part_cross, part_psq = _lds_v4_f32(last_smem + lane * 16)
            tot = _warp_transpose_sum([part_sq, part_dot, part_cross, part_psq], lane)
            tot_sq = _shfl_idx(tot, 0)
            tot_dot = _shfl_idx(tot, 8)
            tot_cross = _shfl_idx(tot, 16)
            tot_psq = _shfl_idx(tot, 24)
            last_logit = _mul_ftz(tot_dot, _rsigma(tot_sq, eps))

            new_max = _max_ftz(snap_max, last_logit)
            a = _ex2_scaled(_add(snap_max, -new_max))
            b = _ex2_scaled(_add(last_logit, -new_max))
            den = _fma(snap_sum, a, b)
            a2 = _mul_ftz(a, a)
            b2 = _mul_ftz(b, b)
            ab2 = _mul_ftz(_mul_ftz(Float32(2.0), a), b)
            quad_ss = _fma(a2, tot_psq, _fma(ab2, tot_cross, _mul_ftz(b2, tot_sq)))
            out_rs_s = _rsigma_den(quad_ss, out_eps, den)
            ca = _mul_ftz(a, out_rs_s)
            cp = _mul_ftz(b, out_rs_s)
            y = [
                _mul_ftz(_round_bf16(_fma(cp, x[e], _mul_ftz(ca, premix[e]))), w_out[e])
                for e in range(8)
            ]
            words = [_pack_bf16x2(y[2 * i], y[2 * i + 1]) for i in range(4)]
            if cutlass.const_expr(self.write_pre_norm):
                inv = _rcp_ftz(den)
                scale = _mul_ftz(a, inv)
                p_last = _mul_ftz(b, inv)
                mixed = [
                    _round_bf16(_fma(p_last, x[e], _mul_ftz(scale, premix[e]))) for e in range(8)
                ]
                mixed_words = [_pack_bf16x2(mixed[2 * i], mixed[2 * i + 1]) for i in range(4)]
        else:
            sq = _zero_f32()
            dot = _zero_f32()
            for e in cutlass.range_constexpr(8):
                sq = _fma(x[e], x[e], sq)
                dot = _fma(x[e], q[e], dot)
            # Lanes 0-15 hold the warp's sum of squares, lanes 16-31 its dot product.
            pair = _warp_transpose_sum([sq, dot], lane)
            pair_dot = _shfl_xor(pair, 16)
            if lane < c:
                _st_async_v2_f32(
                    last_smem + (rank * warps + warp) * 8,
                    lane,
                    mbar_smem + 8,
                    pair,
                    pair_dot,
                )
            _mbar_wait_cluster(mbar_smem + 8)
            part_sq = _zero_f32()
            part_dot = _zero_f32()
            if lane < parts:
                part_sq = _lds_f32(last_smem + lane * 8)
                part_dot = _lds_f32(last_smem + lane * 8 + 4)
            tot = _warp_transpose_sum([part_sq, part_dot], lane)
            tot_sq = _shfl_idx(tot, 0)
            tot_dot = _shfl_idx(tot, 16)
            last_logit = _mul_ftz(tot_dot, _rsigma(tot_sq, eps))

            # Softmax over all candidates: p_n = exp(logit_n - m_s) * a / den, p_last = b / den.
            new_max = _max_ftz(snap_max, last_logit)
            a = _ex2_scaled(_add(snap_max, -new_max))
            b = _ex2_scaled(_add(last_logit, -new_max))
            inv = _rcp_ftz(_fma(snap_sum, a, b))
            scale = _mul_ftz(a, inv)
            p_last = _mul_ftz(b, inv)
            mixed = [_round_bf16(_fma(p_last, x[e], _mul_ftz(scale, premix[e]))) for e in range(8)]
            out_sq = _zero_f32()
            for e in cutlass.range_constexpr(8):
                out_sq = _fma(mixed[e], mixed[e], out_sq)
            out_sq = _warp_sum(out_sq)
            if lane < c:
                _st_async_b32(outsq_smem + (rank * warps + warp) * 4, lane, mbar_smem + 16, out_sq)
            _mbar_wait_cluster(mbar_smem + 16)
            if cutlass.const_expr(self.packed_snapshots == 7 and parts == 28):
                part = _partial28(outsq_smem, lane)
            else:
                part = _zero_f32()
                if lane < parts:
                    part = _lds_f32(outsq_smem + lane * 4)
            out_rs = _rsigma(_warp_sum(part), out_eps)

            y = [_mul_ftz(_round_bf16(_mul_ftz(mixed[e], out_rs)), w_out[e]) for e in range(8)]
            words = [_pack_bf16x2(y[2 * i], y[2 * i + 1]) for i in range(4)]
            if cutlass.const_expr(self.write_pre_norm):
                mixed_words = [_pack_bf16x2(mixed[2 * i], mixed[2 * i + 1]) for i in range(4)]
        if cutlass.const_expr(self.early_poll):
            # Every store of this grid follows the wait: its output buffers may reuse memory that
            # the producer, or a grid between it and this one, still reads.
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()
            _stg_v4_if(valid, upd_addr + row + col, upd_words)
        _stg_v4_if(valid, out_addr + row + col, words)
        if cutlass.const_expr(self.mx_out):
            # (pre_norm_addr, lam_mc, lam_rank) = (codes, scales, scale atoms of 128 rows)
            self._store_mx(valid, tidx, rank, token, m, words, pre_norm_addr, lam_mc, lam_rank)
        if cutlass.const_expr(self.write_pre_norm):
            pre_norm_row = Int64(token) * pre_norm_row_bytes
            _stg_v4_if(valid, pre_norm_addr + pre_norm_row + col, mixed_words)
        if cutlass.const_expr(self.mailbox):
            _rearm_mailbox_v4(valid, add_addr + row + col)
        if cutlass.const_expr(self.finish_world > 0):
            # The last CTA to count advances the workspace (its count was issued after the poll).
            if tidx == 0:
                _lam.arrive_rotate(
                    add2_addr,
                    arr_old,
                    m * c,
                    cur,
                    nbytes,
                    m,
                    self.finish_world,
                    HIDDEN_SIZE,
                    not self.finish_two_shot,
                    0,
                )

        # Release at the end unless released early (``early_trigger``).
        if cutlass.const_expr(self.use_pdl and not self.early_trigger):
            _bar_sync(4, self.g_threads)
            _griddepcontrol_launch_dependents()

    @cute.jit
    def _store_mx(
        self,
        valid: Int32,
        tidx: Int32,
        rank: Int32,
        token: Int32,
        m: Int32,
        words,
        q_addr: Int64,
        s_addr: Int64,
        sf_blocks: Int32,
    ):
        """E4M3 codes of this thread's eight BF16 outputs and, from the first of the four lanes of its
        32-element group, the group's UE8M0 scale (padding rows of the scale atoms get 127), exactly as
        ``Mxfp8MidQuantKernel`` quantizes the stored row: the group's |x| max (order-free), the same
        ``_ue8m0_of_amax`` / ``_bf16x2_inv_scale`` / ``_quant_bf16x8_to_e4m3`` instructions."""
        amax = _mx_absmax_bf16x8(words[0], words[1], words[2], words[3])
        amax = _mx_absmax_bf16x2(amax, _shfl_xor_b32(amax, 1))
        amax = _mx_absmax_bf16x2(amax, _shfl_xor_b32(amax, 2))
        e_a = _ue8m0_of_amax(amax)
        inv = _bf16x2_inv_scale(e_a)
        p0, p1 = _quant_bf16x8_to_e4m3(words[0], words[1], words[2], words[3], inv)
        vec = rank * self.vecs + tidx
        _stg_v2_if(valid, q_addr + Int64(token) * HIDDEN_SIZE + Int64(vec) * 8, p0, p1)
        if (tidx & 3) == 0:
            if valid != 0:
                g = vec >> 2
                _stg_u8(s_addr + Int64(_mx_sf_offset(token, g, sf_blocks)), e_a)
                pad = m + token
                while pad < sf_blocks * 128:
                    _stg_u8(s_addr + Int64(_mx_sf_offset(pad, g, sf_blocks)), Int32(127))
                    pad = pad + m


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------




@dsl_user_op
def _sts_f32_s1(smem_addr, val, *, loc=None, ip=None):
    _asm_se(None, [_iv(smem_addr, loc=loc, ip=ip), _fv(val, loc=loc, ip=ip)],
            "st.shared.f32 [$0], $1;", "r,f", loc=loc, ip=ip)


@dsl_user_op
def _sts_v2_f32_s1(smem_addr, a, b, *, loc=None, ip=None):
    _asm_se(None, [_iv(smem_addr, loc=loc, ip=ip), _fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "st.shared.v2.f32 [$0], {$1, $2};", "r,f,f", loc=loc, ip=ip)


@dsl_user_op
def _sts_v4_f32_s1(smem_addr, a, b, c, d, *, loc=None, ip=None):
    _asm_se(None, [_iv(smem_addr, loc=loc, ip=ip), _fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip),
                   _fv(c, loc=loc, ip=ip), _fv(d, loc=loc, ip=ip)],
            "st.shared.v4.f32 [$0], {$1, $2, $3, $4};", "r,f,f,f,f", loc=loc, ip=ip)


class AttnResSingleCtaKernel:
    """Single-CTA (cluster=1) AttnRes+RMSNorm for M>=32.

    14 warps (448 threads) x 2 16B vectors (16 BF16 elements) = 7168 elements per CTA.
    Grid = (M, 1, 1). No cluster barrier and no DSMEM traffic;
    uses only 2 intra-CTA bar.sync reductions via the exact quad identity.
    """

    _WARPS = 14
    _THREADS = 448

    def __init__(self, num_candidates: int, use_pdl: bool, mailbox: bool, add_rn: bool):
        if not MIN_CANDIDATES <= num_candidates <= MAX_CANDIDATES:
            raise ValueError(f"num_candidates={num_candidates} not in [2, 12]")
        self.num_candidates = num_candidates
        self.use_pdl = use_pdl
        self.mailbox = mailbox
        self.add_rn = add_rn

    @cute.jit
    def __call__(
        self,
        layer_addr: Int64,
        add_addr: Int64,
        block_addr: Int64,
        res_w_addr: Int64,
        rms_w_addr: Int64,
        out_w_addr: Int64,
        out_addr: Int64,
        upd_addr: Int64,
        m: Int32,
        rms_eps: Float32,
        out_eps: Float32,
        stream: cuda.CUstream,
    ):
        k = self.num_candidates - 1
        # snap_smem: 14 warps x k x 2 f32 + last_smem: 14 warps x 2 f32 + outsq_smem: 14 f32 (<= 1.2 KB!)
        smem_floats = self._WARPS * k * 2 + self._WARPS * 2 + self._WARPS

        @cute.struct
        class SharedStorage:
            buf: cute.struct.Align[cute.struct.MemRange[Float32, smem_floats], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            layer_addr, add_addr, block_addr, res_w_addr, rms_w_addr, out_w_addr,
            out_addr, upd_addr, m, rms_eps, out_eps,
        ).launch(
            grid=(m, 1, 1),
            block=(self._THREADS, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        layer_addr: Int64,
        add_addr: Int64,
        block_addr: Int64,
        res_w_addr: Int64,
        rms_w_addr: Int64,
        out_w_addr: Int64,
        out_addr: Int64,
        upd_addr: Int64,
        m: Int32,
        rms_eps: Float32,
        out_eps: Float32,
    ):
        token, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        k = self.num_candidates - 1

        storage = utils.SmemAllocator().allocate(self.shared_storage)
        snap_smem = storage.buf.data_ptr().toint()
        last_smem = snap_smem + self._WARPS * k * 8
        outsq_smem = last_smem + self._WARPS * 8

        row = Int64(token) * (HIDDEN_SIZE * 2)
        c0 = Int64(tidx) * 16
        c1 = Int64(tidx + self._THREADS) * 16

        def unpack8(w4):
            out = []
            for w in w4:
                lo, hi = _unpack_bf16x2(w)
                out.append(lo)
                out.append(hi)
            return out

        # Pre-wait immutable loads: weights & prefix (2 vectors/thread = 16 BF16 elements)
        rw0 = unpack8(_ldg_v4(res_w_addr + c0, True))
        rw1 = unpack8(_ldg_v4(res_w_addr + c1, True))
        rm0 = unpack8(_ldg_v4(rms_w_addr + c0, True))
        rm1 = unpack8(_ldg_v4(rms_w_addr + c1, True))
        q0 = [_mul_ftz(rw0[e], rm0[e]) for e in range(8)]
        q1 = [_mul_ftz(rw1[e], rm1[e]) for e in range(8)]
        pre0_w = _ldg_v4(layer_addr + row + c0, True)
        pre1_w = _ldg_v4(layer_addr + row + c1, True)

        # Pass 1: snapshot stats (stream 1 snapshot at a time to keep 0 register spills!)
        plane = Int64(m) * (HIDDEN_SIZE * 2)
        for n in cutlass.range_constexpr(k):
            s0 = unpack8(_ldg_v4(block_addr + plane * n + row + c0, True))
            s1 = unpack8(_ldg_v4(block_addr + plane * n + row + c1, True))
            sq = _zero_f32()
            dot = _zero_f32()
            for e in cutlass.range_constexpr(8):
                sq = _fma(s0[e], s0[e], sq)
                dot = _fma(s0[e], q0[e], dot)
                sq = _fma(s1[e], s1[e], sq)
                dot = _fma(s1[e], q1[e], dot)
            w_sq = _warp_sum(sq)
            w_dot = _warp_sum(dot)
            if lane == 0:
                _sts_v2_f32_s1(snap_smem + (warp * k + n) * 8, w_sq, w_dot)

        _bar_sync(1, self._THREADS)

        # Snapshot logits & softmax weights (14-warp sum across lanes 0..k-1)
        logit = _neg_flt_max()
        if lane < k:
            tot_sq = _zero_f32()
            tot_dot = _zero_f32()
            for j in cutlass.range_constexpr(self._WARPS):
                tot_sq = _add(tot_sq, _lds_f32(snap_smem + (j * k + lane) * 8))
                tot_dot = _add(tot_dot, _lds_f32(snap_smem + (j * k + lane) * 8 + 4))
            logit = _mul_ftz(tot_dot, _rsigma(tot_sq, rms_eps))
        snap_max = _warp_max(logit)
        weight = _zero_f32()
        if lane < k:
            weight = _ex2_scaled(_add(logit, -snap_max))
        snap_sum = _warp_sum(weight)

        # Pass 2: premix from L2-hot snapshots (16 float regs total -> 0 spill!)
        pm0 = [_zero_f32() for _ in range(8)]
        pm1 = [_zero_f32() for _ in range(8)]
        for n in cutlass.range_constexpr(k):
            w_n = _shfl_idx(weight, n)
            s0 = unpack8(_ldg_v4(block_addr + plane * n + row + c0, True))
            s1 = unpack8(_ldg_v4(block_addr + plane * n + row + c1, True))
            for e in cutlass.range_constexpr(8):
                pm0[e] = _fma(w_n, s0[e], pm0[e])
                pm1[e] = _fma(w_n, s1[e], pm1[e])

        # Dependent addend (mailbox polls before wait; non-mailbox waits first)
        if cutlass.const_expr(self.mailbox):
            a0 = unpack8(_poll_mailbox_v4(Int32(1), add_addr + row + c0))
            a1 = unpack8(_poll_mailbox_v4(Int32(1), add_addr + row + c1))
        else:
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()
            a0 = unpack8(_ldg_v4(add_addr + row + c0, False))
            a1 = unpack8(_ldg_v4(add_addr + row + c1, False))

        p0 = unpack8(pre0_w)
        p1 = unpack8(pre1_w)
        if cutlass.const_expr(self.add_rn):
            x0 = [_round_bf16(_add(p0[e], a0[e])) for e in range(8)]
            x1 = [_round_bf16(_add(p1[e], a1[e])) for e in range(8)]
        else:
            x0 = [_round_bf16(_add_ftz(p0[e], a0[e])) for e in range(8)]
            x1 = [_round_bf16(_add_ftz(p1[e], a1[e])) for e in range(8)]
        upd0 = [_pack_bf16x2(x0[2 * i], x0[2 * i + 1]) for i in range(4)]
        upd1 = [_pack_bf16x2(x1[2 * i], x1[2 * i + 1]) for i in range(4)]
        if cutlass.const_expr(not self.mailbox):
            _stg_v4_if(Int32(1), upd_addr + row + c0, upd0)
            _stg_v4_if(Int32(1), upd_addr + row + c1, upd1)

        # Reduce layer (sq, dot) across 14 warps (exact quad=False arithmetic matching stock AttnResFastKernel!)
        sq = _zero_f32()
        dot = _zero_f32()
        for e in cutlass.range_constexpr(8):
            sq = _fma(x0[e], x0[e], sq)
            dot = _fma(x0[e], q0[e], dot)
            sq = _fma(x1[e], x1[e], sq)
            dot = _fma(x1[e], q1[e], dot)
        w_sq = _warp_sum(sq)
        w_dot = _warp_sum(dot)
        if lane == 0:
            _sts_v2_f32_s1(last_smem + warp * 8, w_sq, w_dot)

        _bar_sync(2, self._THREADS)

        part_sq = _zero_f32()
        part_dot = _zero_f32()
        if lane < self._WARPS:
            part_sq = _lds_f32(last_smem + lane * 8)
            part_dot = _lds_f32(last_smem + lane * 8 + 4)
        tot_sq = _warp_sum(part_sq)
        tot_dot = _warp_sum(part_dot)

        last_logit = _mul_ftz(tot_dot, _rsigma(tot_sq, rms_eps))
        new_max = _max_ftz(snap_max, last_logit)
        a = _ex2_scaled(_add(snap_max, -new_max))
        b = _ex2_scaled(_add(last_logit, -new_max))
        inv = _rcp_ftz(_fma(snap_sum, a, b))
        scale = _mul_ftz(a, inv)
        p_last = _mul_ftz(b, inv)

        mix0 = [_round_bf16(_fma(p_last, x0[e], _mul_ftz(scale, pm0[e]))) for e in range(8)]
        mix1 = [_round_bf16(_fma(p_last, x1[e], _mul_ftz(scale, pm1[e]))) for e in range(8)]
        out_sq = _zero_f32()
        for e in cutlass.range_constexpr(8):
            out_sq = _fma(mix0[e], mix0[e], out_sq)
            out_sq = _fma(mix1[e], mix1[e], out_sq)
        w_osq = _warp_sum(out_sq)
        if lane == 0:
            _sts_f32_s1(outsq_smem + warp * 4, w_osq)

        _bar_sync(3, self._THREADS)

        part_osq = _zero_f32()
        if lane < self._WARPS:
            part_osq = _lds_f32(outsq_smem + lane * 4)
        out_rs = _rsigma(_warp_sum(part_osq), out_eps)

        ow0 = unpack8(_ldg_v4(out_w_addr + c0, True))
        ow1 = unpack8(_ldg_v4(out_w_addr + c1, True))
        y0 = [_mul_ftz(_round_bf16(_mul_ftz(mix0[e], out_rs)), ow0[e]) for e in range(8)]
        y1 = [_mul_ftz(_round_bf16(_mul_ftz(mix1[e], out_rs)), ow1[e]) for e in range(8)]
        out0 = [_pack_bf16x2(y0[2 * i], y0[2 * i + 1]) for i in range(4)]
        out1 = [_pack_bf16x2(y1[2 * i], y1[2 * i + 1]) for i in range(4)]

        if cutlass.const_expr(self.mailbox):
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()
            _stg_v4_if(Int32(1), upd_addr + row + c0, upd0)
            _stg_v4_if(Int32(1), upd_addr + row + c1, upd1)
            _rearm_mailbox_v4(Int32(1), add_addr + row + c0)
            _rearm_mailbox_v4(Int32(1), add_addr + row + c1)
        _stg_v4_if(Int32(1), out_addr + row + c0, out0)
        _stg_v4_if(Int32(1), out_addr + row + c1, out1)
        # P0-3 Gate #3: Match stock AttnResFastKernel at M>=64 (_EARLY_TRIGGER_MAX_M=0):
        # release dependent grid ONLY AFTER all stores complete (0% RAW race risk on any caller!).
        if cutlass.const_expr(self.use_pdl):
            _griddepcontrol_launch_dependents()


@functools.cache
def _compiled_single_cta(
    device_index: int, num_candidates: int, use_pdl: bool, mailbox: bool, add_rn: bool
):
    kernel = AttnResSingleCtaKernel(num_candidates, use_pdl, mailbox, add_rn)
    a = Int64(1 << 20)
    with torch.cuda.device(device_index):
        return cute.compile(
            kernel, a, a, a, a, a, a, a, a, Int32(128), Float32(1e-6), Float32(1e-6),
            cuda.CUstream(torch.cuda.current_stream(device_index).cuda_stream),
            options="--opt-level 3",
        )


def fast_cluster_size(
    num_tokens: int,
    num_candidates: int,
    *,
    lamport_finish: bool = False,
    mailbox: bool = False,
) -> int:
    """CTAs per token of :class:`AttnResFastKernel`.

    Lamport-finish and mailbox calls use eight CTAs per token for ``M <= 8`` (at most 64 CTAs,
    leaving SM headroom for pre-poll PDL dependents) and four from 9 tokens on (at ``M = 16``,
    64 CTAs instead of 128 so dependent grids co-reside during polling). Other calls use eight
    CTAs per token for up to 16 tokens across all candidate counts and four from 17 tokens on
    where eight-CTA clusters would exceed one SM wave.
    """
    del num_candidates
    max_c8 = 8 if (lamport_finish or mailbox) else 16
    return 8 if num_tokens <= max_c8 else 4


#: Register cap of the vectorized kernel's four-CTA build from ``REG_CAP_MIN_TOKENS`` tokens on (0: never; the Kimi
#: K3.1 attention-TP decode servers set it at model build), for five or more candidates: 56 registers keep five
#: 224-thread CTAs per SM, so up to 184 tokens' clusters are resident at once. Uncapped, those builds take 66-128
#: registers (74-148 resident tokens) and a larger grid runs a second wave whose whole prologue follows the wait. The
#: cap changes the register allocation only (the same instructions, so the same results).
REG_CAP = 56
REG_CAP_MIN_CANDIDATES = 5
REG_CAP_MIN_TOKENS = 0
#: Zero-spill register cap for 8-CTA-cluster Lamport-finish builds (``finish_world <= 16``, ``N <= 9``):
#: 104 regs x 128 threads = 13,312 regs, leaving 52,224 regs on an SM so a 448-thread ``moe_front`` CTA
#: can co-reside on the same SM when released early.
_FINISH_C8_REG_CAP = 104
#: Zero-spill register cap for multi-group 8-CTA-cluster one-shot Lamport-finish builds
#: (``poll_groups > 1``, ``finish_world <= 16``, ``N <= 9``): 96 regs keeps 0 spills while fitting
#: 256-thread (W=16, 24,576 regs) and 512-thread (W=8, 49,152 regs) CTAs with full SM headroom.
_FINISH_C8_MG_REG_CAP = 96
#: Zero-spill register cap for 4-CTA-cluster Lamport-finish builds at ``finish_world <= 8`` and ``N <= 9``
#: from ``REG_CAP_MIN_TOKENS`` rows on: 96 regs x 224 threads = 21,504 regs (3 CTAs/SM, 111 tokens in one wave).
_FINISH_C4_W8_REG_CAP = 96


def reg_cap(
    num_tokens: int,
    num_candidates: int,
    cluster: int,
    early_poll: bool,
    finish_world: int = 0,
    poll_groups: int = 1,
) -> int:
    """``maxrregcount`` of the vectorized kernel for this call (0: uncapped)."""
    if (
        early_poll
        and poll_groups > 1
        and cluster == 8
        and 0 < finish_world <= 16
        and num_candidates <= 9
    ):
        return _FINISH_C8_MG_REG_CAP
    _kj12_ar = _environment.get("TLLM_K31_KJ12_ATTN_RES_OPT", "0").strip().lower()
    # The register cap measured faster in A/B from M=128 (mailbox: 64, add_rmsnorm: 72) and slower at M=64. Same bits.
    if cluster == 4 and num_candidates >= REG_CAP_MIN_CANDIDATES and num_tokens >= 128 and finish_world == 0:
        if _kj12_ar in ("regcap64", "1", "c1", "single"):
            return 64
        if _kj12_ar == "regcap72":
            return 72
    if REG_CAP_MIN_TOKENS <= 0:
        return 0
    if (
        early_poll
        and cluster == 8
        and finish_world == 32
        and num_candidates <= 9
        and _environment.get("TRTLLM_K31_ATTN_RES_TP32_OPT", "0").strip().lower() in ("1", "full", "regonly", "true", "yes", "on")
    ):
        _tp32_mode = _environment.get("TRTLLM_K31_ATTN_RES_TP32_OPT", "0").strip().lower()
        return _FINISH_C8_MG_REG_CAP if _tp32_mode in ("1", "full", "true", "yes", "on") else _FINISH_C8_REG_CAP
    if early_poll:
        if cluster == 8 and 0 < finish_world <= 16 and num_candidates <= 9:
            return _FINISH_C8_REG_CAP
        if (
            cluster == 4
            and 0 < finish_world <= 8
            and num_candidates <= 9
            and num_tokens >= REG_CAP_MIN_TOKENS
        ):
            return _FINISH_C4_W8_REG_CAP
        return 0
    if cluster != 4 or num_candidates < REG_CAP_MIN_CANDIDATES or num_tokens < REG_CAP_MIN_TOKENS:
        return 0
    return REG_CAP


@functools.cache
def _compiled(
    num_candidates: int,
    add_mode: int,
    use_pdl: bool,
    cluster: int,
    lamport: bool = False,
    finish_world: int = 0,
    finish_chunk: int = 0,
    add_rn: bool = False,
    finish_two_shot: bool = False,
    mailbox: bool = False,
    early_trigger: bool = False,
    max_regs: int = 0,
    two_shot_bits: bool = False,
    write_pre_norm: bool = False,
    pre_poll_trigger: bool = False,
    poll_groups: int = 1,
    helper_clear: bool = False,
    mx_out: bool = False,
    quad: bool = False,
    ahead: bool = False,
    precomputed: bool = False,
    opush_r72: bool = False,
    r72_pack: bool = False,
    pf_chunk_bytes: int = 0,
):
    kernel = AttnResFastKernel(
        num_candidates,
        add_mode,
        use_pdl,
        cluster,
        lamport,
        finish_world,
        finish_chunk,
        add_rn,
        finish_two_shot,
        mailbox,
        early_trigger,
        two_shot_bits,
        write_pre_norm,
        pre_poll_trigger,
        poll_groups,
        helper_clear,
        mx_out,
        quad,
        ahead,
        precomputed,
        pf_chunk_bytes,
    )
    if opush_r72:
        if (
            not (kernel.lamport and kernel.finish_two_shot and kernel.add_rn and kernel.early_trigger)
            or not (kernel.early_poll and kernel.use_pdl and 2 <= num_candidates <= 9)
            or kernel.poll_groups != 1 or kernel.split_2s_groups != 1 or kernel.helper_clear
            or kernel.quad or kernel.ahead or kernel.precomputed or kernel.pre_poll_trigger
            or kernel.finish_world != 8 or kernel.finish_chunk != 8 or kernel.c != 4
            or kernel.g_threads != 224 or kernel.threads != 224 or max_regs != 72
            or _lam.lamport_col_twoshot_enabled(8, HIDDEN_SIZE)
        ):
            raise ValueError("invalid OPUSH128 receiver specialization")
        kernel.packed_snapshots = num_candidates - 1 if num_candidates >= 7 else 0
        kernel.kda_polls = _KDA_POLLS
        kernel.post_operands = True
    elif r72_pack:
        if (
            not (kernel.lamport and kernel.finish_two_shot and kernel.add_rn and kernel.early_trigger)
            or not (kernel.early_poll and kernel.use_pdl and 2 <= num_candidates <= 9)
            or kernel.poll_groups != 1 or kernel.split_2s_groups != 1 or kernel.helper_clear
            or kernel.quad or kernel.ahead or kernel.precomputed or kernel.pre_poll_trigger
            or kernel.finish_world != 8 or kernel.finish_chunk != 8 or kernel.c != 4
            or kernel.g_threads != 224 or kernel.threads != 224 or max_regs != 72
            or _lam.lamport_col_twoshot_enabled(8, HIDDEN_SIZE)
        ):
            raise ValueError("invalid R72_PACK receiver specialization")
        kernel.packed_snapshots = num_candidates - 1 if num_candidates >= 7 else 0
        kernel.post_operands = True
    addr = Int64(1 << 20)
    return cute.compile(
        kernel,
        addr,
        addr,
        addr,
        addr,
        addr,
        addr,
        addr,
        addr,
        addr,
        addr,
        Int32(0),
        Int32(1),
        Float32(1e-6),
        Float32(1e-6),
        addr,
        Int64(HIDDEN_SIZE * 2),
        addr,
        addr,
        addr,
        addr,
        Float32(1e-6),
        Int64(0),
        Int32(0),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        **(
            dict(options=f"--ptxas-options '--maxrregcount={max_regs} --override-directive-values'")
            if max_regs
            else {}
        ),
    )


def _opush_receiver(key, rows, enabled):
    # Explicit caller opt-in, not a global cap or a generic Lamport optimization.
    n = key[0]
    if not enabled or rows != 128 or not 2 <= n <= 9:
        return key
    if key != (n, 1, True, 4, True, 8, 8, True, True, False, True, 96,
               False, False, False, 1, False, False, False, False, False):
        return key
    # Keep the specialization distinct from any ordinary R72 key.
    return (*key[:11], 72, *key[12:], True, False)


def _mla_mix_r72_receiver(key, rows):
    """Opt-in KJ24 1-wave R72 receiver for TP8 two-shot Lamport-finish AttnRes (M >= 112).

    Default-OFF (TLLM_K31_L6_MLA_MIX_RX72=0). Leaves M=64 untouched (< 112).
    Modes:
      - 1 / pack / all: max_regs=72 + packed_snapshots + post_operands (kda_polls=0, 0-bit-diff)
      - plain: max_regs=72 only (spill diagnostic)
    """
    mode = _environment.get("TLLM_K31_L6_MLA_MIX_RX72", "0").strip().lower()
    if mode in ("", "0", "false", "no", "off"):
        return key, None
    n = key[0]
    if rows < 112 or not 2 <= n <= 9:
        return key, None
    if _lam.lamport_col_twoshot_enabled(8, HIDDEN_SIZE):
        return key, None
    if key != (n, 1, True, 4, True, 8, 8, True, True, False, True, 96,
               False, False, False, 1, False, False, False, False, False):
        return key, None
    if mode == "plain":
        return (*key[:11], 72, *key[12:], False, False), "plain"
    if mode in ("1", "true", "yes", "on", "pack", "all"):
        return (*key[:11], 72, *key[12:], False, True), "r72_pack"
    return key, None


def prewarm_tp8_r72_receivers(
    *,
    opush_r72: bool = False,
    r72_pack: bool = False,
    r72_plain: bool = False,
    pf_chunk_bytes: int | None = None,
) -> None:
    """Precompile N=2..9 TP8 C4 R72 receivers at weight-load time to prevent mid-serve JIT spikes."""
    if _lam.lamport_col_twoshot_enabled(8, HIDDEN_SIZE):
        return
    _eff_pf = (
        int(_environment.get("TRTLLM_K31_P1_ATTNRES_PF_CHUNK_BYTES", "0").strip() or "0")
        if pf_chunk_bytes is None
        else int(pf_chunk_bytes)
    )
    kw = {"pf_chunk_bytes": _eff_pf} if _eff_pf > 0 else {}
    for n in range(2, 10):
        base = (n, 1, True, 4, True, 8, 8, True, True, False, True, 72,
                False, False, False, 1, False, False, False, False, False)
        if opush_r72:
            _compiled(*base, True, False, **kw)
        if r72_pack:
            _compiled(*base, False, True, **kw)
        if r72_plain:
            _compiled(*base, False, False, **kw)


def run_attn_res(
    layer: torch.Tensor,
    addends: tuple[torch.Tensor, ...],
    block: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    out_weight: torch.Tensor,
    rms_eps: float,
    out_eps: float,
    output: torch.Tensor,
    updated: torch.Tensor | None,
    *,
    use_pdl: bool = _USE_PDL,
    lamport_addend: tuple[int, int] | None = None,
    lamport_finish: tuple[int, int, bool, int, int] | None = None,
    add_rn: bool = False,
    mailbox_addend: int | None = None,
    two_shot_bits: bool = False,
    pre_norm_out: torch.Tensor | None = None,
    mx_out: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    quad: bool | None = None,
    ahead: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float] | None = None,
    precomputed: tuple[torch.Tensor, torch.Tensor] | None = None,
    kda_opush128: bool = False,
    pf_ptr: int = 0,
    pf_bytes: int = 0,
    pf_chunk_bytes: int | None = None,
) -> None:
    """Launch on the current stream (inputs are not validated).

    Args:
        layer: ``bf16 [M, 7168]``: the layer row without addends, else the prefix sum.
        addends: ``()``; ``(addend,)`` for ``bf16(layer + addend)``; ``(routed, shared)`` for
            ``bf16(layer + bf16(routed + shared))`` (all ``bf16 [M, 7168]``).
        block: ``bf16 [N - 1, M, 7168]`` snapshot rows, ``2 <= N <= 12``.
        res_weight, rms_weight: Score projection and its RMSNorm weight, ``bf16 [7168]``.
        out_weight: Weight of the trailing RMSNorm, ``bf16 [7168]``.
        rms_eps, out_eps: Epsilons of the two norms.
        output: ``bf16 [M, 7168]`` normalized mixture.
        updated: ``bf16 [M, 7168]`` updated prefix sum; required with addends.
        use_pdl: Launch with programmatic dependent launch.
        lamport_addend: ``(uc_local, flags)`` device addresses of an MNNVL Lamport workspace
            (``lamport_ar.LamportWorkspace``) instead of ``addends`` (which must be ``()``):
            ``bf16(layer + addend)`` with the ``[M, 7168]`` result of the all-reduce that
            completed last on the workspace, finished without its gather
            (``run_lamport_finish_in_place``), polled from its broadcast stage after
            ``griddepcontrol.wait``; the same bits as the gathered tensor, so the same results.
            The next all-reduce on the workspace re-arms that buffer: it must not start before
            this kernel completed (its producer must trigger only after its own
            ``griddepcontrol.wait``, as the push producers and the C++ kernels do).
        lamport_finish: ``(world, chunk, two_shot, mc_base, rank)`` with ``lamport_addend``: the
            addend is the all-reduce whose input every rank pushed into the next call on the
            workspace (``mc_base``: its multicast base, ``rank``: this rank of ``world``) with
            the one-shot or (``two_shot``) the two-shot transport, and this kernel finishes that
            call as ``lamport_ar.run_lamport_finish`` does (rank-order sums, ``chunk`` ranks per
            partial sum; two-shot: the owner of each row reduces and multicasts it, the others
            poll it), advances the rotation state and re-arms the previous call's buffer, so that
            no finish kernel runs in front of it. The addend has the bits of the finished
            all-reduce. The finish runs before ``griddepcontrol.wait``: as soon as it is resident
            the kernel reads the rotation state, re-arms the previous buffer, polls its slots,
            counts its CTA (a relaxed atomic: every producer CTA that pushed those slots has read
            the state) and computes the mix and the norm; then it waits for the previous grid,
            stores its outputs (which may reuse memory that grids still running read) and the
            last CTA advances the state; it releases its dependents after its stores.
            This is the post-projection half of a collective "sandwich" as two PDL grids: the
            producer (the push GEMM) releases this grid after its own wait, every rank's slots
            are polled while the producer runs, and the kernel boundary leaves the critical path.
            Requires that this grid is launched (programmatically or not) after the producer
            and that the producer triggers only after its own ``griddepcontrol.wait`` (the push
            variants do), so every earlier call on the workspace has completed at launch; with
            the two-shot transport every rank's CTAs must become co-resident (the grid is small:
            ``M * cluster`` CTAs, the owned rows first).
        add_rn: ``bf16(layer + addend)`` with a round-to-nearest FP32 add (the MoE residual
            update's arithmetic) instead of the C++ kernels' fast-math add (one addend).
        mailbox_addend: device address of the fused latent-MoE tail's mailbox rows (the local
            copy of its multicast all-gather, ``bf16 [M, 7168]``, ``-0`` marks an empty lane)
            instead of ``addends`` (which must be ``()``): ``bf16(layer + addend)`` with a
            round-to-nearest add (``add_rn`` is implied: the BF16 add of the tail output to the
            residual), each vector polled after ``griddepcontrol.wait`` and re-armed once read,
            as the tail's copy kernel does. The next tail call on the mailbox must not start
            before this kernel completed (its producers wait before they trigger).
        two_shot_bits: (with a one-shot ``lamport_finish``) round the summed addend as the
            two-shot transport's owner does before it broadcasts the row (``-0`` halves become
            ``+0``), so the results are those of the two-shot transport with the same ``chunk``;
            the transport then follows the latency, not the bits.
        mx_out: ``(codes, scales, sf_blocks)``: also store the MXFP8 activation of ``output`` for
            the mid-M MXFP8 GEMM (``float8_e4m3fn [M, 7168]`` codes and its ``[56][sf_blocks][512]``
            byte scale layout, rows ``M .. 128 * sf_blocks`` scaled 127), the bits of
            ``mxfp8_lowm_gemm.Mxfp8MidQuantKernel`` on ``output``. Not with a Lamport addend or
            ``pre_norm_out``.
    """
    if two_shot_bits and (lamport_finish is None or lamport_finish[2]):
        raise ValueError("two_shot_bits needs a one-shot lamport_finish")
    mailbox = mailbox_addend is not None
    if mailbox:
        if addends or lamport_addend is not None:
            raise ValueError("the mailbox addend replaces addends")
        add_rn = True
    lamport = lamport_addend is not None
    if lamport and addends:
        raise ValueError("pass either addends or lamport_addend")
    if lamport_finish is not None and not lamport:
        raise ValueError("lamport_finish needs lamport_addend")
    add_mode = ADD_PREFIX if lamport or mailbox else len(addends)
    if add_rn and add_mode != ADD_PREFIX:
        raise ValueError("add_rn needs exactly one addend")
    _kj12_ar = _environment.get("TLLM_K31_KJ12_ATTN_RES_OPT", "0").strip().lower()
    # The single-CTA kernel measured faster in A/B for non-mailbox add_rmsnorm at M>=128;
    # the mailbox form at M>=128 keeps the bit-identical register cap of 64.
    if (
        _kj12_ar in ("1", "c1", "single")
        and add_mode == ADD_PREFIX
        and not lamport
        and not mailbox
        and pre_norm_out is None
        and mx_out is None
        and ahead is None
        and precomputed is None
        and layer.shape[0] >= 128
        and MIN_CANDIDATES <= block.shape[0] + 1 <= MAX_CANDIDATES
    ):
        _dev_idx = layer.device.index if layer.device.index is not None else torch.cuda.current_device()
        _compiled_single_cta(_dev_idx, block.shape[0] + 1, use_pdl, False, add_rn)(
            Int64(layer.data_ptr()),
            Int64(addends[0].data_ptr()),
            Int64(block.data_ptr()),
            Int64(res_weight.data_ptr()),
            Int64(rms_weight.data_ptr()),
            Int64(out_weight.data_ptr()),
            Int64(output.data_ptr()),
            Int64(updated.data_ptr()),
            Int32(layer.shape[0]),
            Float32(rms_eps),
            Float32(out_eps),
            cuda.CUstream(torch.cuda.current_stream(layer.device).cuda_stream),
        )
        return
    cluster = fast_cluster_size(
        layer.shape[0],
        block.shape[0] + 1,
        lamport_finish=lamport_finish is not None,
        mailbox=mailbox,
    )
    finish_world, finish_chunk, finish_two_shot, lam_mc, lam_rank = (
        lamport_finish if lamport_finish is not None else (0, 0, False, 0, 0)
    )
    write_pre_norm = pre_norm_out is not None
    if mx_out is not None and (lamport or write_pre_norm):
        raise ValueError("mx_out excludes the Lamport addend and pre_norm_out")
    pre_poll_trigger = (
        use_pdl
        and layer.shape[0] <= _PRE_POLL_TRIGGER_MAX_M
        and (
            (finish_world > 0 and attn_res_pre_poll_trigger_enabled())
            or (mailbox and attn_res_post_moe_pre_poll_enabled())
        )
    )
    early_trigger = (use_pdl and layer.shape[0] <= _EARLY_TRIGGER_MAX_M) or pre_poll_trigger
    poll_groups, helper_clear = (
        lamport_finish_groups(cluster, finish_world, finish_two_shot)
        if finish_world > 0 and use_pdl
        else (1, False)
    )
    use_quad = attn_res_quad_enabled() if quad is None else bool(quad)
    use_ahead = (
        ahead is not None
        and helper_clear
        and precomputed is None
        and mx_out is None
    )
    use_precomputed = precomputed is not None and not use_ahead and finish_world == 0
    compiled_n = 2 if use_precomputed else (block.shape[0] + 1)
    key = (
        compiled_n,
        add_mode,
        use_pdl,
        cluster,
        lamport,
        finish_world,
        finish_chunk,
        add_rn,
        finish_two_shot,
        mailbox,
        early_trigger,
        reg_cap(
            layer.shape[0],
            compiled_n,
            cluster,
            finish_world > 0,
            finish_world,
            poll_groups,
        ),
        two_shot_bits,
        write_pre_norm,
        pre_poll_trigger,
        poll_groups,
        helper_clear,
        mx_out is not None,
        use_quad,
        use_ahead,
        use_precomputed,
    )
    _eff_pf_chunk = int(int(_environment.get("TRTLLM_K31_P1_ATTNRES_PF_CHUNK_BYTES", "0").strip() or "0") if pf_chunk_bytes is None else pf_chunk_bytes)
    selected = _opush_receiver(key, layer.shape[0], kda_opush128 and ahead is None)
    _l6_r72_mode = None
    if selected is key:
        selected, _l6_r72_mode = _mla_mix_r72_receiver(key, layer.shape[0])
    compiled = _compiled(*selected, pf_chunk_bytes=_eff_pf_chunk) if _eff_pf_chunk > 0 else _compiled(*selected)
    if lamport:
        add_addr, add2_addr = lamport_addend
    elif mailbox:
        add_addr, add2_addr = mailbox_addend, 0
    else:
        add_addr = addends[0].data_ptr() if add_mode >= 1 else 0
        add2_addr = addends[1].data_ptr() if add_mode == 2 else 0
    if use_ahead:
        ahead_res_addr = ahead[0].data_ptr()
        ahead_rms_addr = ahead[1].data_ptr()
        ahead_premix_addr = ahead[2].data_ptr()
        ahead_scal_addr = ahead[3].data_ptr()
        ahead_eps = float(ahead[4])
    elif use_precomputed:
        ahead_res_addr = 0
        ahead_rms_addr = 0
        ahead_premix_addr = precomputed[0].data_ptr()
        ahead_scal_addr = precomputed[1].data_ptr()
        ahead_eps = 0.0
    else:
        ahead_res_addr = 0
        ahead_rms_addr = 0
        ahead_premix_addr = 0
        ahead_scal_addr = 0
        ahead_eps = 0.0
    compiled(
        Int64(layer.data_ptr()),
        Int64(add_addr),
        Int64(add2_addr),
        Int64(block.data_ptr()),
        Int64(res_weight.data_ptr()),
        Int64(rms_weight.data_ptr()),
        Int64(out_weight.data_ptr()),
        Int64(output.data_ptr()),
        Int64(updated.data_ptr() if add_mode else 0),
        Int64(mx_out[1].data_ptr() if mx_out is not None else lam_mc),
        Int32(mx_out[2] if mx_out is not None else lam_rank),
        Int32(layer.shape[0]),
        Float32(rms_eps),
        Float32(out_eps),
        Int64(
            mx_out[0].data_ptr()
            if mx_out is not None
            else (pre_norm_out.data_ptr() if write_pre_norm else 0)
        ),
        Int64(pre_norm_out.stride(0) * 2 if write_pre_norm else 0),
        Int64(ahead_res_addr),
        Int64(ahead_rms_addr),
        Int64(ahead_premix_addr),
        Int64(ahead_scal_addr),
        Float32(ahead_eps),
        Int64(int(pf_ptr)),
        Int32(int(pf_bytes)),
        cuda.CUstream(torch.cuda.current_stream(layer.device).cuda_stream),
    )
    if selected is not key:
        from vllm.k31_genphase.mailbox_consumer_log import logger

        if _l6_r72_mode is not None:
            logger.info_once(
                f"[K31-L6] KJ24 MLA_MIX_RX72 engaged (mode={_l6_r72_mode} TP8 M={layer.shape[0]} C4 N={compiled_n})",
                key=f"k31_l6_kj24_mla_rx72_{_l6_r72_mode}_{compiled_n}",
            )
        else:
            logger.info_once(
                f"[K31-B2-KDA] RX72 engaged (OPUSH128 TP8 M128 C4 N={compiled_n})",
                key=f"k31_b2_kda_rx72_{compiled_n}",
            )


def k31_attn_res_rmsnorm(
    layer: torch.Tensor,
    block: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    out_weight: torch.Tensor,
    rms_eps: float,
    out_eps: float,
    *,
    pre_norm_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attention-residual mix of ``block`` and ``layer`` followed by RMSNorm.

    ``layer [M, 7168]``, ``block [N - 1, M, 7168]``. The statistics are summed in another order than
    ``trtllm::attn_res_rmsnorm_fwd``'s, so the output can differ from it by one BF16 rounding step in a
    small fraction of the elements. When ``pre_norm_out`` is provided (``bf16 [M, 7168]``, unit
    last-dim stride, 16-byte aligned base and row stride), the pre-RMSNorm mixed residual is stored
    into it alongside the normalized output.
    """
    output = torch.empty_like(layer)
    run_attn_res(
        layer,
        (),
        block,
        res_weight,
        rms_weight,
        out_weight,
        rms_eps,
        out_eps,
        output,
        None,
        pre_norm_out=pre_norm_out,
    )
    return output


def k31_attn_res_add_rmsnorm(
    prefix: torch.Tensor,
    addend: torch.Tensor,
    block: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    out_weight: torch.Tensor,
    rms_eps: float,
    out_eps: float,
    *,
    updated_out: torch.Tensor | None = None,
    pre_norm_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(bf16(prefix + addend), output)``: the residual add, then the mix and RMSNorm.

    The updated prefix is bit-identical to ``trtllm::attn_res_add_rmsnorm_fwd``'s; the output can
    differ from it by one BF16 rounding step in a small fraction of the elements (see
    :func:`k31_attn_res_rmsnorm`).
    """
    output = torch.empty_like(prefix)
    updated = updated_out if updated_out is not None else torch.empty_like(prefix)
    run_attn_res(
        prefix,
        (addend,),
        block,
        res_weight,
        rms_weight,
        out_weight,
        rms_eps,
        out_eps,
        output,
        updated,
        pre_norm_out=pre_norm_out,
    )
    return updated, output


def k31_attn_res_moe_add_rmsnorm(
    prefix: torch.Tensor,
    routed: torch.Tensor,
    shared: torch.Tensor,
    block: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    out_weight: torch.Tensor,
    rms_eps: float,
    out_eps: float,
    *,
    mx_out: tuple[torch.Tensor, torch.Tensor, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(bf16(prefix + bf16(routed + shared)), output)``: the MoE residual update of the previous
    layer (two round-to-nearest BF16 adds, the bits of ``prefix + (routed + shared)`` in torch),
    then the mix and RMSNorm (see :func:`k31_attn_res_rmsnorm`). ``mx_out``: see
    :func:`run_attn_res`."""
    output = torch.empty_like(prefix)
    updated = torch.empty_like(prefix)
    run_attn_res(
        prefix,
        (routed, shared),
        block,
        res_weight,
        rms_weight,
        out_weight,
        rms_eps,
        out_eps,
        output,
        updated,
        mx_out=mx_out,
    )
    return updated, output


def k31_attn_res_mailbox_add_rmsnorm(
    prefix: torch.Tensor,
    mailbox: torch.Tensor,
    block: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    out_weight: torch.Tensor,
    rms_eps: float,
    out_eps: float,
    *,
    updated_out: torch.Tensor | None = None,
    pre_norm_out: torch.Tensor | None = None,
    precomputed: tuple[torch.Tensor, torch.Tensor] | None = None,
    mx_out: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    pf_ptr: int = 0,
    pf_bytes: int = 0,
    pf_chunk_bytes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(bf16(prefix + moe), output)`` with ``moe`` polled from the fused latent-MoE tail's mailbox.

    ``mailbox``: the tail's mailbox (``KimiK3LatentMoETail.forward_to_mailbox``, ``bf16 [1,
    capacity, 7168]``) whose first ``M`` rows the last tail call is filling; every vector is polled
    until all its lanes arrived (an empty lane holds ``-0``) after ``griddepcontrol.wait`` and
    re-armed to ``-0`` once read, which is what the tail's copy kernel does, so the copy, the
    residual add (round-to-nearest, the bits of ``prefix + moe`` in torch) and the mix are one
    launch. The next tail call on the mailbox must not start before this kernel completed.
    Optional ``updated_out`` receives the updated prefix directly (e.g. a snapshot bank slot);
    optional ``pre_norm_out`` receives the pre-RMSNorm mixed residual alongside the normalized
    output.
    """
    output = torch.empty_like(prefix)
    updated = updated_out if updated_out is not None else torch.empty_like(prefix)
    run_attn_res(
        prefix,
        (),
        block,
        res_weight,
        rms_weight,
        out_weight,
        rms_eps,
        out_eps,
        output,
        updated,
        mailbox_addend=mailbox.data_ptr(),
        pre_norm_out=pre_norm_out,
        precomputed=precomputed,
        mx_out=mx_out,
        pf_ptr=pf_ptr,
        pf_bytes=pf_bytes,
        pf_chunk_bytes=pf_chunk_bytes,
    )
    return updated, output


def k31_attn_res_lamport_add_rmsnorm(
    prefix: torch.Tensor,
    uc_local: int,
    flags: int,
    block: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    out_weight: torch.Tensor,
    rms_eps: float,
    out_eps: float,
    finish_world: int,
    finish_chunk: int,
    finish_two_shot: bool,
    mc_base: int,
    rank: int,
    add_rn: bool,
    two_shot_bits: bool = False,
    ahead: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float] | None = None,
    ahead_ran: list[bool] | None = None,
    *,
    kda_opush128: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(bf16(prefix + addend), output)``: the mix and RMSNorm of
    :func:`k31_attn_res_add_rmsnorm` with the ``[M, 7168]`` addend read from the MNNVL Lamport
    workspace ``(uc_local, flags)`` (``lamport_ar.LamportWorkspace``: local buffer address and
    rotation-state address).

    ``finish_world == 0``: the addend is the result of the two-shot all-reduce that completed last
    on the workspace, finished without its gather (``lamport_ar.run_lamport_finish_in_place``).
    Otherwise the addend is the all-reduce whose input every rank of ``finish_world`` pushed for
    the next call on the workspace (``bf16_ar_push_gemm``), and this kernel finishes it as
    ``lamport_ar.run_lamport_finish`` does (``finish_chunk`` ranks per partial sum, one-shot or
    ``finish_two_shot`` transport, ``mc_base`` the workspace's multicast base, ``rank`` this rank),
    so the finish kernel does not run; the addend has the bits of the finished all-reduce. The
    finish and the mix run before ``griddepcontrol.wait``, the stores after it.
    ``add_rn``: round-to-nearest add (the bits of the torch add) instead of the engine attn_res
    ops' flush-to-zero add; ``two_shot_bits`` (with a one-shot finish): the addend has the
    two-shot transport's bits. See :func:`run_attn_res` for the producer
    ordering rules."""
    output = torch.empty_like(prefix)
    updated = torch.empty_like(prefix)
    run_attn_res(
        prefix,
        (),
        block,
        res_weight,
        rms_weight,
        out_weight,
        rms_eps,
        out_eps,
        output,
        updated,
        lamport_addend=(uc_local, flags),
        lamport_finish=(
            (finish_world, finish_chunk, finish_two_shot, mc_base, rank) if finish_world else None
        ),
        add_rn=add_rn,
        two_shot_bits=two_shot_bits and bool(finish_world),
        ahead=ahead,
        kda_opush128=kda_opush128,
    )
    if ahead is not None and ahead_ran is not None and finish_world > 0 and _USE_PDL:
        _c = fast_cluster_size(
            prefix.shape[0], block.shape[0] + 1, lamport_finish=True, mailbox=False
        )
        _, _hclear = lamport_finish_groups(_c, finish_world, finish_two_shot)
        if _hclear:
            ahead_ran[0] = True
    return updated, output


__all__ = [
    "ADD_NONE",
    "ADD_PREFIX",
    "HIDDEN_SIZE",
    "MAX_CANDIDATES",
    "MIN_CANDIDATES",
    "AttnResFastKernel",
    "attn_res_ahead_enabled",
    "attn_res_lamport_multigroup_enabled",
    "attn_res_post_moe_pre_poll_enabled",
    "attn_res_pre_poll_trigger_enabled",
    "attn_res_quad_enabled",
    "fast_cluster_size",
    "k31_attn_res_add_rmsnorm",
    "k31_attn_res_lamport_add_rmsnorm",
    "k31_attn_res_mailbox_add_rmsnorm",
    "k31_attn_res_moe_add_rmsnorm",
    "k31_attn_res_rmsnorm",
    "lamport_finish_groups",
    "run_attn_res",
]
