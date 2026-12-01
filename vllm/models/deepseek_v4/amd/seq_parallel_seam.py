# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-parallel mHC seams for DeepSeek-V4 on ROCm TP8: INT4 reduce-scatter,
mHC on each rank's rows, fp8 1x128 all-gather of the next sublayer's input."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_WS = 8
_GROUP = 128
_GB = 8  # 128-element groups per program

SEQ_PARALLEL_LABEL = "dsv4_seq_parallel"
# Smaller (decode-only) steps stay on the TP path.
SEQ_PARALLEL_MIN_ROWS = 1024

_SELF_CHECK = False
_ROUTE_FOLD_LOGGED = False


def set_sp_self_check(enabled: bool) -> None:
    global _SELF_CHECK
    _SELF_CHECK = enabled


def sp_self_check_enabled() -> bool:
    return _SELF_CHECK


@triton.jit
def _fp8_1x128_quant_pack(
    x_ptr, o_ptr, H: tl.constexpr, ROWB: tl.constexpr, GB: tl.constexpr
):
    # Row: [H fp8 e4m3 | H/128 fp32 scales]; s = amax / 448, q = (x / s).to(fp8).
    row = tl.program_id(0)
    gb = tl.program_id(1)
    g = gb * GB + tl.arange(0, GB)
    c = tl.arange(0, 128)
    x = tl.load(x_ptr + row.to(tl.int64) * H + g[:, None] * 128 + c[None, :]).to(
        tl.float32
    )
    s = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12) * (1.0 / 448.0)
    q = tl.div_rn(x, s[:, None]).to(tl.float8e4nv)
    base = o_ptr + row.to(tl.int64) * ROWB
    tl.store(
        base.to(tl.pointer_type(tl.float8e4nv), bitcast=True)
        + g[:, None] * 128
        + c[None, :],
        q,
    )
    tl.store((base + H).to(tl.pointer_type(tl.float32), bitcast=True) + g, s)


@triton.jit
def _fp8_1x128_dequant(
    p_ptr, o_ptr, H: tl.constexpr, ROWB: tl.constexpr, GB: tl.constexpr
):
    row = tl.program_id(0)
    gb = tl.program_id(1)
    g = gb * GB + tl.arange(0, GB)
    c = tl.arange(0, 128)
    base = p_ptr + row.to(tl.int64) * ROWB
    q = tl.load(
        base.to(tl.pointer_type(tl.float8e4nv), bitcast=True)
        + g[:, None] * 128
        + c[None, :]
    ).to(tl.float32)
    s = tl.load((base + H).to(tl.pointer_type(tl.float32), bitcast=True) + g)
    tl.store(
        o_ptr + row.to(tl.int64) * H + g[:, None] * 128 + c[None, :],
        (q * s[:, None]).to(tl.bfloat16),
    )


@triton.jit(do_not_specialize=["M"])
def _fp8_1x128_dequant_ts(
    p_ptr, o_ptr, st_ptr, M, H: tl.constexpr, ROWB: tl.constexpr, GB: tl.constexpr
):
    # Also writes scales to st[g * M + row], AITER's transpose_scale=True layout.
    row = tl.program_id(0)
    gb = tl.program_id(1)
    g = gb * GB + tl.arange(0, GB)
    c = tl.arange(0, 128)
    base = p_ptr + row.to(tl.int64) * ROWB
    q = tl.load(
        base.to(tl.pointer_type(tl.float8e4nv), bitcast=True)
        + g[:, None] * 128
        + c[None, :]
    ).to(tl.float32)
    s = tl.load((base + H).to(tl.pointer_type(tl.float32), bitcast=True) + g)
    tl.store(
        o_ptr + row.to(tl.int64) * H + g[:, None] * 128 + c[None, :],
        (q * s[:, None]).to(tl.bfloat16),
    )
    tl.store(st_ptr + g.to(tl.int64) * M + row, s, mask=(g * 0 + row) < M)


def packed_row_bytes(hidden: int) -> int:
    return hidden + (hidden // _GROUP) * 4


def fp8_1x128_quant_pack(
    x: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """bf16 [m, H] -> uint8 [m, H + H/128*4] (fp8 codes, then fp32 scales). Bytes
    of a wider `out` past packed_row_bytes(H) are left untouched."""
    m, h = x.shape
    if not x.is_contiguous() or h % (_GROUP * _GB) != 0:
        raise ValueError(f"fp8_1x128_quant_pack: bad input {tuple(x.shape)}")
    if out is None:
        out = torch.empty(m, packed_row_bytes(h), dtype=torch.uint8, device=x.device)
    elif (
        out.dtype != torch.uint8
        or not out.is_contiguous()
        or out.shape[0] != m
        or out.shape[1] < packed_row_bytes(h)
    ):
        raise ValueError(f"fp8_1x128_quant_pack: bad output {tuple(out.shape)}")
    if m:
        _fp8_1x128_quant_pack[(m, h // _GROUP // _GB)](
            x, out, h, out.shape[1], _GB, num_warps=4
        )
    return out


def fp8_1x128_dequant(
    p: torch.Tensor, hidden: int, out: torch.Tensor | None = None
) -> torch.Tensor:
    m, rowb = p.shape
    if rowb < packed_row_bytes(hidden) or not p.is_contiguous():
        raise ValueError(f"fp8_1x128_dequant: bad input {tuple(p.shape)}")
    if out is None:
        out = torch.empty(m, hidden, dtype=torch.bfloat16, device=p.device)
    if m:
        _fp8_1x128_dequant[(m, hidden // _GROUP // _GB)](
            p, out, hidden, rowb, _GB, num_warps=4
        )
    return out


# fp8 handoff: the fp8 GEMMs take the gathered codes and scales directly; their
# own per-1x128 requant of the dequantized rows would give the same bytes.

SP_FP8_HANDOFF_LABEL = "sp_fp8_handoff"


def _form_key(x: torch.Tensor) -> tuple:
    ver = None if x.is_inference() else x._version
    return (x.data_ptr(), tuple(x.shape), x.stride(), ver)


class _Fp8Form:
    """The fp8 form of the current sublayer's gathered input, matched by tensor
    identity and valid until cleared after the sublayer."""

    x: torch.Tensor | None = None
    key: tuple | None = None
    codes: torch.Tensor | None = None
    scales_t: torch.Tensor | None = None
    checked: set[str] = set()
    used: bool = False

    @classmethod
    def set(cls, x: torch.Tensor, codes: torch.Tensor, scales_t: torch.Tensor) -> None:
        cls.x = x
        cls.key = _form_key(x)
        cls.codes = codes
        cls.scales_t = scales_t
        cls.used = False

    @classmethod
    def clear(cls) -> None:
        cls.x = cls.key = cls.codes = cls.scales_t = None


def sp_fp8_handoff_clear() -> None:
    _Fp8Form.clear()
    _MoeForm.clear()


def sp_fp8_form(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(fp8 codes [M, H], transposed scales [M, H/128]) if x is the registered
    gathered input, else None."""
    if _Fp8Form.key is None or _form_key(x) != _Fp8Form.key:
        return None
    assert _Fp8Form.codes is not None and _Fp8Form.scales_t is not None
    _Fp8Form.used = True
    return _Fp8Form.codes, _Fp8Form.scales_t


def sp_fp8_handoff_check(kind: str, x: torch.Tensor, out: torch.Tensor, served) -> None:
    """With dsv4_sp_self_check, once per consumer kind per rank: the handoff GEMM
    output must equal the requant + GEMM path bitwise. Raises on a mismatch."""
    if not _SELF_CHECK or kind in _Fp8Form.checked:
        return
    _Fp8Form.checked.add(kind)
    same = bool(torch.equal(out, served(x)))
    rank = dist.get_rank() if dist.is_initialized() else 0
    logger.info(
        "%s: fp8 gather codes handed to %s on rank %d (%d rows, no requant); "
        "bitwise equal to the requant path: %s",
        SP_FP8_HANDOFF_LABEL,
        kind,
        rank,
        x.shape[0],
        same,
    )
    if not same:
        raise RuntimeError(
            f"{SP_FP8_HANDOFF_LABEL}: {kind} output differs from the requant path"
        )


# MoE on sequence-parallel steps (sp_moe): routing rides in the gather's row
# tail; routed experts take MXFP8 codes written from the packed rows; their
# slots are summed in the reduce-scatter.

SP_MOE_LABEL = "sp_moe"
SP_ROUTER_SHARD_LABEL = "sp_router_shard"
SP_MOE_CODES_LABEL = "sp_moe_codes"
SP_ROUTE_FOLD_LABEL = "sp_route_fold"
SP_SHARED_ROWLOCAL_LABEL = "sp_shared_rowlocal"

# From here AITER's tuned stage 2 is non-atomic, so the codes path is deterministic.
SP_MOE_CODES_MIN_ROWS = 2048

GATHER_TAIL_BYTES = 64


def routing_tail_bytes(topk: int) -> int:
    """Per-row routing tail bytes (fp32 weights, int32 ids), 16-byte padded."""
    return (8 * topk + 15) // 16 * 16


@triton.jit(do_not_specialize=["M"])
def _fp8_1x128_codes_mx(
    p_ptr,
    st_ptr,
    q_ptr,
    e_ptr,
    M,
    H: tl.constexpr,
    ROWB: tl.constexpr,
    GB: tl.constexpr,
):
    # Packed row -> transposed 1x128 scales, MXFP8 codes and e8m0 of the bf16
    # dequant, matching AITER per_1x32 (amax / 448 rounded up; zero group: 85).
    row = tl.program_id(0)
    gb = tl.program_id(1)
    k = gb * GB * 4 + tl.arange(0, GB * 4)
    j = tl.arange(0, 32)
    base = p_ptr + row.to(tl.int64) * ROWB
    q = tl.load(
        base.to(tl.pointer_type(tl.float8e4nv), bitcast=True)
        + k[:, None] * 32
        + j[None, :]
    ).to(tl.float32)
    s = tl.load((base + H).to(tl.pointer_type(tl.float32), bitcast=True) + k // 4)
    x32 = (q * s[:, None]).to(tl.bfloat16).to(tl.float32)
    g = gb * GB + tl.arange(0, GB)
    s1 = tl.load((base + H).to(tl.pointer_type(tl.float32), bitcast=True) + g)
    tl.store(st_ptr + g.to(tl.int64) * M + row, s1)
    amax = tl.max(tl.abs(x32), axis=1)
    u = (amax * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
    e = (u >> 23) & 0xFF
    e = tl.where((e < 0xFF) & ((u & 0x7FFFFF) != 0), e + 1, e)
    e = tl.where(amax == 0.0, 85, e)
    sc = (e << 23).to(tl.float32, bitcast=True)
    codes = tl.div_rn(x32, sc[:, None]).to(tl.float8e4nv)
    qrow = q_ptr + row.to(tl.int64) * H
    tl.store(
        qrow.to(tl.pointer_type(tl.float8e4nv), bitcast=True)
        + k[:, None] * 32
        + j[None, :],
        codes,
    )
    tl.store(e_ptr + row.to(tl.int64) * (H // 32) + k, e.to(tl.uint8))


class _MoeForm:
    """MXFP8 codes of the current FFN sublayer's gathered input (like _Fp8Form)."""

    key: tuple | None = None
    x: torch.Tensor | None = None
    codes: torch.Tensor | None = None
    e8m0: torch.Tensor | None = None
    used: bool = False
    checked: bool = False
    moe_checked: bool = False
    logged: bool = False

    @classmethod
    def set(cls, x: torch.Tensor, codes: torch.Tensor, e8m0: torch.Tensor) -> None:
        cls.x, cls.key, cls.codes, cls.e8m0 = x, _form_key(x), codes, e8m0
        cls.used = False

    @classmethod
    def clear(cls) -> None:
        cls.x = cls.key = cls.codes = cls.e8m0 = None
        cls.used = False


def sp_moe_codes_wanted(m: int) -> bool:
    return m >= SP_MOE_CODES_MIN_ROWS


def sp_moe_codes_form(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
    """(MXFP8 codes [M, H], e8m0 [M, H/32], first self-checked call) for the
    registered FFN input x, else None."""
    if _MoeForm.key is None or _form_key(x) != _MoeForm.key:
        return None
    assert _MoeForm.codes is not None and _MoeForm.e8m0 is not None
    _MoeForm.used = True
    first = _SELF_CHECK and not _MoeForm.moe_checked
    _MoeForm.moe_checked = True
    return _MoeForm.codes, _MoeForm.e8m0, first


def _bytes(t: torch.Tensor) -> torch.Tensor:
    # Compare bits: a NaN in a dummy step must not read as a mismatch.
    return t.contiguous().view(torch.uint8)


def sp_moe_codes_check(out: torch.Tensor, ref: torch.Tensor, m: int) -> None:
    same = bool(torch.equal(_bytes(out), _bytes(ref)))
    logger.info(
        "%s: routed-MoE input codes-only on rank %d (%d rows, AITER fused_moe "
        "fp8 passthrough); MoE output bitwise equal to the bf16 path: %s",
        SP_MOE_CODES_LABEL,
        dist.get_rank() if dist.is_initialized() else 0,
        m,
        same,
    )
    if not same:
        raise RuntimeError(
            f"{SP_MOE_CODES_LABEL}: routed-MoE output differs from the bf16 path"
        )


def sp_moe_codes_done(shared_reads_rows: bool) -> None:
    """Raise if a consumer of a codes-only step read the unwritten bf16 rows."""
    if _MoeForm.key is None:
        return
    if not (_MoeForm.used and (_Fp8Form.used or not shared_reads_rows)):
        raise RuntimeError(
            f"{SP_MOE_CODES_LABEL}: a consumer read the placeholder rows (routed "
            f"MoE took codes: {_MoeForm.used}, shared expert took codes: "
            f"{_Fp8Form.used})"
        )


def sp_fused_moe_input_hook(hidden_states: torch.Tensor, run) -> torch.Tensor | None:
    """fused_moe input hook: feeds registered MXFP8 codes and the armed route
    capture's scatter_intermediate dict."""
    scatter = _ROUTE_SCATTER[0]
    extra = None if scatter is None else {"scatter_intermediate": scatter}
    form = sp_moe_codes_form(hidden_states)
    if form is None:
        return None if extra is None else run(hidden_states, None, extra)
    codes, e8m0, first = form
    if not first:
        return run(codes, e8m0, extra)
    # Self-check on reduced outputs, then rerun to hand over the slot rows.
    out = run(codes, e8m0)
    sp_moe_codes_check(out, run(hidden_states, None), hidden_states.shape[0])
    if extra is not None:
        out = run(codes, e8m0, extra)
    return out


_ROUTE_SCATTER: list[dict | None] = [None]


class sp_route_capture:
    """Asks the routed MoE's stage 2 for its per-slot rows; on exit `route` is
    (slots, topk) or None if stage 2 reduced as usual."""

    def __init__(self, m: int, enabled: bool):
        self.m = m
        self.enabled = enabled
        self.route: tuple[torch.Tensor, int] | None = None

    def __enter__(self):
        if self.enabled:
            if _ROUTE_SCATTER[0] is not None:
                raise RuntimeError(f"{SP_ROUTE_FOLD_LABEL}: capture already armed")
            _ROUTE_SCATTER[0] = {}
        return self

    def __exit__(self, *exc):
        if self.enabled:
            d = _ROUTE_SCATTER[0]
            _ROUTE_SCATTER[0] = None
            if d and exc[0] is None:
                # Any other deferred combine would leave the routed output unwritten.
                if "route_out" not in d:
                    raise RuntimeError(
                        f"{SP_ROUTE_FOLD_LABEL}: stage 2 handed over "
                        f"{sorted(d)}, not OPUS per-slot rows"
                    )
                if d["M"] != self.m:
                    raise RuntimeError(
                        f"{SP_ROUTE_FOLD_LABEL}: captured {d['M']} rows, the "
                        f"step has {self.m}"
                    )
                self.route = (d["route_out"], d["topk"])
        return False


def _sp_route_fold_check(folded: torch.Tensor, ref: torch.Tensor, m: int) -> None:
    rank = dist.get_rank() if dist.is_initialized() else 0
    same = bool(torch.equal(_bytes(folded), _bytes(ref)))
    logger.info(
        "%s self-check on rank %d (%d rows): slot-folded reduce-scatter bitwise "
        "equal to the slot reduce + reduce-scatter: %s",
        SP_ROUTE_FOLD_LABEL,
        rank,
        m,
        same,
    )
    if not same:
        raise RuntimeError(
            f"{SP_ROUTE_FOLD_LABEL}: slot-folded reduce-scatter differs on rank {rank}"
        )


class SeqParallelSeamComm:
    """Per-TP-group AITER QuickReduce reduce-scatter and fp8 gather. Calls must
    be issued in the same order on every rank."""

    def __init__(
        self,
        tp_group,
        max_rows: int,
        hidden: int,
        gather_tail_bytes: int = 0,
        route_fold: bool = False,
    ):
        """gather_tail_bytes: per-row tail room in the gather (the routing)."""
        import aiter as aiter_ops
        from aiter.dist.device_communicators.quick_all_reduce import (
            qr_exchange_handles,
        )
        from aiter.ops.quick_reduce_scatter import qr_reduce_scatter

        self.tp = tp_group
        self.world = tp_group.world_size
        if self.world != _WS:
            raise ValueError(f"SeqParallelSeamComm needs TP{_WS}, got {self.world}")
        self.rank = tp_group.rank_in_group
        self.hidden = hidden
        self.max_rows = max_rows
        self.gather_tail_bytes = gather_tail_bytes
        self.row_align = self.row_alignment(hidden)
        self._qr_rs = qr_reduce_scatter
        ca = getattr(tp_group.device_communicator, "aiter_ar_comm", None)
        if ca is None or ca.disabled:
            raise RuntimeError(
                "SeqParallelSeamComm needs an enabled AITER custom all-reduce"
            )
        self._ca = self._gather_ca(tp_group, ca, max_rows, hidden)
        # Sized for the largest reduce-scatter input (bf16 rows).
        self._aiter = aiter_ops
        self._qr = aiter_ops.init_custom_qr(
            self.rank, self.world, max_rows * hidden * 2
        )
        qr_exchange_handles(self._qr, self.world, tp_group.cpu_group)
        dist.barrier(group=tp_group.cpu_group)
        # Fail at startup on an AITER without 8-rank support (ROCm/aiter#8973).
        empty = torch.empty(0, dtype=torch.bfloat16, device=tp_group.device)
        try:
            qr_reduce_scatter(self._qr, empty, empty, True)
        except Exception as e:
            raise RuntimeError(
                "dsv4_seq_parallel needs an AITER qr_reduce_scatter with "
                f"{self.world}-rank, ragged-input support (ROCm/aiter#8973): {e}"
            ) from e
        logger.info(
            "SeqParallelSeamComm rank %d: AITER QuickReduce INT4 reduce-scatter, "
            "max_rows %d, fp8 1x128 gather via %s",
            self.rank,
            max_rows,
            type(self._ca).__name__,
        )
        self._qr_rs_route = self._route_fold_kernel() if route_fold else None

    def _route_fold_kernel(self):
        """qr_reduce_scatter_route if AITER supports the route fold, else None.
        Decided the same way on every rank."""
        reason = None
        try:
            import inspect

            from aiter.ops.opus.moe_stage2_a8w4 import opus_a8w4_stage2_wrapper
            from aiter.ops.quick_reduce_scatter import qr_reduce_scatter_route

            from vllm._aiter_ops import rocm_aiter_fused_moe_supports_stage2_extra

            params = inspect.signature(opus_a8w4_stage2_wrapper).parameters
            if "scatter_intermediate" not in params:
                raise ImportError("OPUS stage 2 lacks scatter_intermediate")
            if not rocm_aiter_fused_moe_supports_stage2_extra():
                raise ImportError("AITER fused MoE lacks _stage2_extra_args")
            # A zero-row call loads the module now rather than mid-serve.
            h = self.hidden
            dev = self.tp.device
            qr_reduce_scatter_route(
                self._qr,
                torch.empty(0, h + h // 8, dtype=torch.uint8, device=dev),
                torch.empty(0, dtype=torch.bfloat16, device=dev),
                0,
                1,
                h,
            )
        except Exception as e:  # any failure: fall back to the slot reduce
            reason = f"{type(e).__name__}: {e}"
        ok = torch.tensor([reason is None], dtype=torch.int32)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=self.tp.cpu_group)
        if ok.item():
            logger.info(
                "%s on rank %d: routed MoE slot reduce folded into the "
                "reduce-scatter (AITER qr_reduce_scatter_route)",
                SP_ROUTE_FOLD_LABEL,
                self.rank,
            )
            return qr_reduce_scatter_route
        logger.warning(
            "%s off on rank %d: %s; the routed MoE reduces its slots itself",
            SP_ROUTE_FOLD_LABEL,
            self.rank,
            reason or "unavailable on another rank",
        )
        return None

    @property
    def route_fold(self) -> bool:
        return self._qr_rs_route is not None

    def _gather_ca(self, tp_group, ca, max_rows: int, hidden: int):
        """The TP group's AITER custom all-reduce if it fits the gather, else a
        gather-only instance sized for max_rows (SP steps run eager)."""
        need = (max_rows // _WS) * (packed_row_bytes(hidden) + self.gather_tail_bytes)
        # AITER's own size cutoff decides, the same on every rank.
        probe = torch.empty(need // 2, dtype=torch.bfloat16, device=tp_group.device)
        if ca.should_custom_ag(probe):
            return ca
        from vllm.distributed.device_communicators.aiter_custom_all_reduce import (
            AiterCustomAllreduce,
        )

        mib = 1 << 20
        max_size = (need * self.world * 2 + mib - 1) // mib * mib
        own = AiterCustomAllreduce(
            group=tp_group.cpu_group,
            device=tp_group.device,
            max_size=max_size,
            register_graph_buffers=False,
        )
        if own.disabled or not own.should_custom_ag(probe):
            raise RuntimeError(
                "SeqParallelSeamComm: AITER custom all-gather cannot take "
                f"{need} bytes per rank (instance disabled, or capped by "
                "AITER_CUSTOM_AG_MAX_SIZE)"
            )
        logger.info(
            "SeqParallelSeamComm rank %d: own AITER custom all-gather buffer of "
            "%d MiB for %d-row steps",
            self.rank,
            max_size // mib,
            max_rows,
        )
        return own

    @staticmethod
    def row_alignment(hidden: int) -> int:
        # Each rank's segment numel (Mp/8 * hidden) must be a multiple of 2048.
        return _WS * (2048 // math.gcd(hidden, 2048))

    def reduce_scatter(
        self,
        x: torch.Tensor,
        mp: int,
        route: tuple[torch.Tensor, int] | None = None,
    ) -> torch.Tensor:
        """Partial sum bf16 [M, H] -> reduced rows [Mp/8, H]; rows [M, Mp) read as
        zero. route: OPUS per-slot rows that replace x and are summed on load."""
        m, h = x.shape
        dense_ok = route is not None or x.is_contiguous()
        if h != self.hidden or x.dtype != torch.bfloat16 or not dense_ok:
            raise ValueError(
                f"reduce_scatter: bad input {tuple(x.shape)} {x.dtype} "
                f"contiguous={x.is_contiguous()}"
            )
        if not (0 < m <= mp and mp % self.row_align == 0 and mp <= self.max_rows):
            raise ValueError(
                f"reduce_scatter: rows {m} -> {mp} (align {self.row_align}, "
                f"max {self.max_rows})"
            )
        out = torch.empty(mp // _WS, h, dtype=x.dtype, device=x.device)
        if route is None:
            self._qr_rs(self._qr, x, out, True)
            return out
        slots, topk = route
        if self._qr_rs_route is None:
            raise RuntimeError("reduce_scatter: no route-fold kernel")
        if (
            slots.dtype != torch.uint8
            or not slots.is_contiguous()
            or slots.device != x.device
            or tuple(slots.shape) != (m * topk, h + h // 8)
        ):
            raise ValueError(
                f"reduce_scatter: bad route slots {tuple(slots.shape)} "
                f"{slots.dtype} for {m} rows, topk {topk}"
            )
        self._qr_rs_route(self._qr, slots, out, m, int(topk), h)
        return out

    def _all_gather_packed(self, packed: torch.Tensor) -> torch.Tensor:
        pk = packed.view(torch.bfloat16)
        if not self._ca.should_custom_ag(pk):
            raise RuntimeError(f"AITER custom all-gather refuses {tuple(pk.shape)}")
        gat = self._ca.custom_all_gather(pk)
        return gat.view(torch.uint8).view(-1, packed.shape[1])

    def _dequant(self, gat: torch.Tensor, m: int) -> torch.Tensor:
        """Gathered packed rows [Mp, rowb] -> bf16 rows [m, H]; registers their
        fp8 form for the fp8 GEMMs."""
        h = self.hidden
        mp, rowb = gat.shape
        assert 0 < m <= mp
        out = torch.empty(mp, h, dtype=torch.bfloat16, device=gat.device)
        st = torch.empty(h // _GROUP, m, dtype=torch.float32, device=gat.device)
        _fp8_1x128_dequant_ts[(mp, h // _GROUP // _GB)](
            gat, out, st, m, h, rowb, _GB, num_warps=4
        )
        rows = out[:m]
        _Fp8Form.set(
            rows, gat[:m, :h].view(torch.float8_e4m3fn), st.view(m, h // _GROUP)
        )
        return rows

    def _codes_only(self, gat: torch.Tensor, m: int) -> torch.Tensor:
        """Packed rows -> unwritten bf16 [m, H] placeholder with its fp8 and
        MXFP8 forms registered."""
        h = self.hidden
        mp, rowb = gat.shape
        assert 0 < m <= mp
        rows = torch.empty(m, h, dtype=torch.bfloat16, device=gat.device)
        st = torch.empty(h // _GROUP, m, dtype=torch.float32, device=gat.device)
        y = torch.empty(m, h, dtype=torch.float8_e4m3fn, device=gat.device)
        e = torch.empty(m, h // 32, dtype=torch.uint8, device=gat.device)
        _fp8_1x128_codes_mx[(m, h // _GROUP // _GB)](
            gat, st, y, e, m, h, rowb, _GB, num_warps=2
        )
        if not _MoeForm.logged:
            _MoeForm.logged = True
            logger.info(
                "%s: routed experts take the gathered fp8 rows as MXFP8 codes on "
                "rank %d (%d rows, no bf16 rows written)",
                SP_MOE_CODES_LABEL,
                self.rank,
                m,
            )
        if _SELF_CHECK and not _MoeForm.checked:
            # Self-check: write real rows and compare the codes with AITER's quant.
            _MoeForm.checked = True
            from aiter import dtypes
            from aiter.ops.quant import per_1x32_mx_quant_hip

            st2 = torch.empty_like(st)
            _fp8_1x128_dequant_ts[(m, h // _GROUP // _GB)](
                gat, rows, st2, m, h, rowb, _GB, num_warps=4
            )
            y2, e2 = per_1x32_mx_quant_hip(
                rows, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0, shuffle=False
            )
            same = (
                torch.equal(_bytes(st), _bytes(st2))
                and torch.equal(_bytes(y), _bytes(y2))
                and torch.equal(e, _bytes(e2))
            )
            logger.info(
                "%s: codes-only MoE input on rank %d (%d rows): 1x128 scales, "
                "MXFP8 codes and e8m0 bitwise equal to the dequant + per_1x32 "
                "quant: %s",
                SP_MOE_CODES_LABEL,
                self.rank,
                m,
                same,
            )
            if not same:
                raise RuntimeError(f"{SP_MOE_CODES_LABEL}: codes-only input differs")
        _Fp8Form.set(
            rows, gat[:m, :h].view(torch.float8_e4m3fn), st.view(m, h // _GROUP)
        )
        _MoeForm.set(rows, y, e.view(torch.float8_e8m0fnu))
        return rows

    def gather_fp8(self, x: torch.Tensor, m: int) -> torch.Tensor:
        """x: this rank's rows [Mp/8, H] bf16 -> [m, H] bf16, fp8 e4m3 1x128 on
        the wire. Registers the rows' fp8 form for the fp8 GEMMs."""
        return self._dequant(self._all_gather_packed(fp8_1x128_quant_pack(x)), m)

    def gather_fp8_with_tail(
        self, x: torch.Tensor, tail: torch.Tensor, m: int, codes_only: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """gather_fp8 plus an exact per-row uint8 tail [S, E] -> ([m, H], [Mp, E])."""
        s, e = tail.shape
        if tail.dtype != torch.uint8 or x.shape[0] != s or e > self.gather_tail_bytes:
            raise ValueError(
                f"gather_fp8_with_tail: bad tail {tuple(tail.shape)} {tail.dtype} "
                f"(room {self.gather_tail_bytes} bytes)"
            )
        rowb = packed_row_bytes(self.hidden)
        packed = torch.empty(s, rowb + e, dtype=torch.uint8, device=x.device)
        fp8_1x128_quant_pack(x, packed)
        packed[:, rowb:].copy_(tail)
        gat = self._all_gather_packed(packed)
        rows = self._codes_only(gat, m) if codes_only else self._dequant(gat, m)
        return rows, gat[:, rowb:]

    def close(self):
        if getattr(self, "_qr", None):
            self._aiter.qr_destroy(self._qr)
            self._qr = None


def sp_config_disable_reasons(vllm_config) -> list[str]:
    """Deployment-level reasons sequence parallelism cannot engage."""
    import vllm.envs as envs
    from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
    from vllm.platforms.rocm import on_gfx950

    spec = vllm_config.speculative_config
    pc = vllm_config.parallel_config
    reasons = []
    if get_tensor_model_parallel_world_size() != _WS:
        reasons.append(f"TP != {_WS}")
    if pc.pipeline_parallel_size != 1:
        reasons.append("pipeline parallel")
    if spec is not None and spec.method != "dspark":
        # MTP reads a hidden buffer SP steps do not write.
        reasons.append(f"speculative method {spec.method}")
    # The only shape tuned and tested.
    if vllm_config.model_config.hf_config.hidden_size != 7168:
        reasons.append("hidden size")
    # The fp8 seams use OCP e4m3.
    if not on_gfx950():
        reasons.append("the device is not gfx950")
    # Engage only on the INT4 quick-reduce wire the all-reduces already use.
    if envs.VLLM_ROCM_QUICK_REDUCE_QUANTIZATION != "INT4":
        reasons.append("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION is not INT4")
    if not envs.VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16:
        reasons.append("VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16=0")
    ca = getattr(get_tp_group().device_communicator, "aiter_ar_comm", None)
    if ca is None or ca.disabled:
        reasons.append("no enabled AITER custom all-reduce")
    if pc.enable_dbo:
        reasons.append("dual-batch overlap")
    if pc.decode_context_parallel_size != 1:
        reasons.append("decode context parallel")
    if pc.enable_expert_parallel:
        reasons.append("expert parallel")
    return reasons


class SeqParallelStep:
    """One step's row split: rank r owns rows [r * Mp/8, (r+1) * Mp/8) of M rows
    padded to Mp; padding rows are zero and dropped by the gathers."""

    def __init__(self, comm: SeqParallelSeamComm, m: int):
        self.comm = comm
        self.m = m
        a = comm.row_align
        self.mp = (m + a - 1) // a * a
        self.s = self.mp // _WS
        self.start = comm.rank * self.s

    def rows(self, t: torch.Tensor) -> torch.Tensor:
        """Full-row tensor [M, ...] -> this rank's [Mp/8, ...] rows (zero tail)."""
        end = min(self.start + self.s, self.m)
        n = max(end - self.start, 0)
        if n == self.s:
            return t[self.start : end].contiguous()
        out = t.new_zeros((self.s,) + tuple(t.shape[1:]))
        if n:
            out[:n].copy_(t[self.start : end])
        return out

    def reduce_scatter(
        self, x: torch.Tensor, route: tuple[torch.Tensor, int] | None = None
    ) -> torch.Tensor:
        """Partial sum [M, H] -> reduced rows [Mp/8, H]; route: see
        SeqParallelSeamComm.reduce_scatter."""
        assert x.shape[0] == self.m, (x.shape, self.m)
        if route is None:
            return self.comm.reduce_scatter(x.contiguous(), self.mp)
        global _ROUTE_FOLD_LOGGED
        first = not _ROUTE_FOLD_LOGGED
        if first:
            _ROUTE_FOLD_LOGGED = True
            logger.info(
                "%s: routed MoE slot reduce folded into the INT4 reduce-scatter "
                "on rank %d (%d rows x %d MXFP8 slots)",
                SP_ROUTE_FOLD_LABEL,
                self.comm.rank,
                self.m,
                route[1],
            )
        out = self.comm.reduce_scatter(x, self.mp, route=route)
        if first and _SELF_CHECK:
            from aiter.ops.opus.moe_stage2_a8w4 import (
                opus_moe_stage2_reduce_token_slot_route_output_fwd,
            )

            slots, topk = route
            ref = opus_moe_stage2_reduce_token_slot_route_output_fwd(slots, topk=topk)
            _sp_route_fold_check(out, self.comm.reduce_scatter(ref, self.mp), self.m)
        return out

    def gather(self, xs: torch.Tensor) -> torch.Tensor:
        """Layer input rows [Mp/8, H] -> [M, H] on every rank (fp8 1x128 wire)."""
        return self.comm.gather_fp8(xs.contiguous(), self.m)

    def gather_with_routing(
        self,
        xs: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
        codes_only: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Rows [Mp/8, H] and their routing [Mp/8, K] -> [M, H] and exact [M, K]
        weights and ids, in one gather."""
        s, k = weights.shape
        if ids.shape != (s, k) or xs.shape[0] != s:
            raise ValueError(
                f"gather_with_routing: rows {tuple(xs.shape)}, weights "
                f"{tuple(weights.shape)}, ids {tuple(ids.shape)}"
            )
        e = routing_tail_bytes(k)
        tail = torch.zeros(s, e // 4, dtype=torch.int32, device=xs.device)
        tail[:, :k] = weights.to(torch.float32).view(torch.int32)
        tail[:, k : 2 * k] = ids.to(torch.int32)
        x, t = self.comm.gather_fp8_with_tail(
            xs.contiguous(), tail.view(torch.uint8), self.m, codes_only
        )
        t = t[: self.m].contiguous().view(torch.int32)
        # The MoE kernels read the routing as dense [M, K] tensors.
        w = t[:, :k].contiguous().view(torch.float32).to(weights.dtype)
        i = t[:, k : 2 * k].contiguous().to(ids.dtype)
        return x, w, i

    def gather_exact(self, xs: torch.Tensor) -> torch.Tensor:
        """[Mp/8, H] -> [M, H], exact bf16 (DSpark aux means and the head output)."""
        return self.comm.tp.all_gather(xs.contiguous(), dim=0)[: self.m]


# dsv4_rowlocal_input: each prefill window is compressed on one owner rank; rows a
# later step reads (chunk tails, C4 pre-hit states, decode rows) stay replicated.
SP_COMPRESSOR_SHARD_LABEL = "sp_compressor_shard"


@triton.jit(do_not_specialize=["nmax", "rank", "kvm_bs", "kvm_sw", "kvi_bs", "kvi_sw"])
def _comp_rows_xfer(
    buf_ptr,
    tok_tab_ptr,
    nmax,
    rank,
    slot_m_ptr,
    kvm_ptr,
    kvm_bs,
    kvm_sw,
    slot_i_ptr,
    kvi_ptr,
    kvi_bs,
    kvi_sw,
    ROW_W: tl.constexpr,
    DM: tl.constexpr,
    SM: tl.constexpr,
    DI: tl.constexpr,
    SI: tl.constexpr,
    HAS_I: tl.constexpr,
    PACK: tl.constexpr,
    BLK: tl.constexpr,
):
    """Copy compressed cache rows (int32 words) between the paged caches and a
    [world * nmax, ROW_W] buffer: PACK own rows -> buf, else peers' rows -> cache."""
    pid = tl.program_id(0)
    if PACK:
        j = rank
        k = pid
        brow = pid
    else:
        j = pid // nmax
        k = pid % nmax
        brow = pid
        if j == rank:
            return
    tok = tl.load(tok_tab_ptr + j * nmax + k)
    if tok < 0:
        return
    o = tl.arange(0, BLK)
    b = buf_ptr + brow.to(tl.int64) * ROW_W
    slot = tl.load(slot_m_ptr + tok)
    if slot >= 0:
        blk = (slot // kvm_bs).to(tl.int64)
        pos = slot % kvm_bs
        cd = kvm_ptr + blk * kvm_sw + pos * DM + o
        cs = kvm_ptr + blk * kvm_sw + kvm_bs * DM + pos * SM + o
        if PACK:
            tl.store(b + o, tl.load(cd, mask=o < DM), mask=o < DM)
            tl.store(b + DM + o, tl.load(cs, mask=o < SM), mask=o < SM)
        else:
            tl.store(cd, tl.load(b + o, mask=o < DM), mask=o < DM)
            tl.store(cs, tl.load(b + DM + o, mask=o < SM), mask=o < SM)
    if HAS_I:
        si = tl.load(slot_i_ptr + tok)
        if si >= 0:
            bi = (si // kvi_bs).to(tl.int64)
            pi = si % kvi_bs
            ci = kvi_ptr + bi * kvi_sw + pi * DI + o
            cj = kvi_ptr + bi * kvi_sw + kvi_bs * DI + pi * SI + o
            if PACK:
                tl.store(b + DM + SM + o, tl.load(ci, mask=o < DI), mask=o < DI)
                tl.store(b + DM + SM + DI + o, tl.load(cj, mask=o < SI), mask=o < SI)
            else:
                tl.store(ci, tl.load(b + DM + SM + o, mask=o < DI), mask=o < DI)
                tl.store(cj, tl.load(b + DM + SM + DI + o, mask=o < SI), mask=o < SI)


class CacheRows:
    """A compressed paged KV cache viewed as int32 words."""

    def __init__(self, kv_cache: torch.Tensor, token_stride: int, scale_dim: int):
        if not (
            kv_cache.dtype == torch.uint8
            and kv_cache.stride(-1) == 1
            and kv_cache.stride(0) % 4 == 0
            and token_stride % 4 == 0
            and scale_dim % 4 == 0
        ):
            raise ValueError("CacheRows: needs a word-aligned uint8 paged cache")
        self.base = kv_cache
        self.bs = kv_cache.shape[1]
        self.sw = kv_cache.stride(0) // 4
        self.d = token_stride // 4
        self.s = scale_dim // 4

    def words(self) -> torch.Tensor:
        """A flat int32 alias of the cache storage from the first element."""
        t = self.base
        n = (t.untyped_storage().nbytes() - t.storage_offset() * t.element_size()) // 4
        return torch.as_strided(t.view(torch.uint8), (n * 4,), (1,)).view(torch.int32)


def plan_compressor_shard(
    ratio: int,
    qsl,
    seq_ub,
    num_tokens: int,
    max_decode_q: int,
    align: int,
    world: int,
    s: int,
    sp_aligned: bool = False,
):
    """Host part of CompressorShardPlan -> (r_mask, c_mask, bnd, bt0, cuts).
    With sp_aligned, rank q owns the boundaries inside its SP slice."""
    import numpy as np

    coff = 2 if ratio == 4 else 1
    m = num_tokens
    r_mask = np.zeros(m, dtype=bool)
    c_mask = np.zeros(m, dtype=bool)
    bnds, seg_t0 = [], []
    for i in range(len(qsl) - 1):
        t0, t1 = int(qsl[i]), min(int(qsl[i + 1]), m)
        if t1 <= t0:
            continue
        ln = t1 - t0
        if ln <= max_decode_q:
            # Decode rows (host length is an upper bound) and short chunks.
            r_mask[t0:t1] = True
            c_mask[t0:t1] = True
            continue
        start = int(seq_ub[i]) - ln  # exact for a prefill chunk (no drafts)
        pos = np.arange(start, start + ln, dtype=np.int64)
        b = np.nonzero((pos + 1) % ratio == 0)[0]
        lb = int(pos[b[-1]]) if len(b) else start - 1
        r_mask[t0:t1] |= pos > lb - (coff - 1) * ratio
        if coff == 2:
            r_mask[t0:t1] |= (pos % align) >= align - (coff - 1) * ratio
        bnds.append(b + t0)
        seg_t0.append(np.full(len(b), t0, dtype=np.int64))
    bnd = np.concatenate(bnds) if bnds else np.zeros(0, dtype=np.int64)
    bt0 = np.concatenate(seg_t0) if seg_t0 else np.zeros(0, dtype=np.int64)
    nb = len(bnd)
    if sp_aligned:
        cuts = [int(np.searchsorted(bnd, q * s)) for q in range(world)] + [nb]
    else:
        cuts = [(q * nb) // world for q in range(world + 1)]
    return r_mask, c_mask, bnd, bt0, cuts


class CompressorShardPlan:
    """Row split of one compress ratio on one SP step (host-built, rank-symmetric)."""

    def __init__(
        self,
        sp: SeqParallelStep,
        ratio: int,
        qsl,
        seq_ub,
        num_tokens: int,
        max_decode_q: int,
        align: int,
        device,
        sp_aligned: bool = False,
    ):
        """sp_aligned (row-local input) also lists the hidden rows each rank
        needs from the others."""
        import numpy as np

        world, rank = _WS, sp.comm.rank
        coff = 2 if ratio == 4 else 1
        w = coff * ratio - 1
        m = num_tokens
        r_mask, c_mask, bnd, bt0, cuts = plan_compressor_shard(
            ratio, qsl, seq_ub, m, max_decode_q, align, world, sp.s, sp_aligned
        )
        nb = len(bnd)
        nmax = max(1, max(cuts[q + 1] - cuts[q] for q in range(world)))
        tok_tab = np.full((world, nmax), -1, dtype=np.int64)
        for q in range(world):
            tok_tab[q, : cuts[q + 1] - cuts[q]] = bnd[cuts[q] : cuts[q + 1]]
        own = bnd[cuts[rank] : cuts[rank + 1]]
        if len(own):
            self.s_lo = int(max(bt0[cuts[rank]], own[0] - w))
            # Even start keeps int64 slices 16-byte aligned (the warmed-up kernel
            # specialization); the extra row re-saves its own state.
            self.s_lo -= self.s_lo % 2
            self.s_hi = int(own[-1]) + 1
            c_mask[own] = True
        else:
            self.s_lo = self.s_hi = 0
        r_idx = np.nonzero(r_mask)[0].astype(np.int64)
        c_idx = np.nonzero(c_mask)[0].astype(np.int64)
        self.n_r, self.n_c, self.nmax, self.n_bnd, self.n_own = (
            len(r_idx),
            len(c_idx),
            nmax,
            nb,
            len(own),
        )
        self.c_idx_np = c_idx
        self.sp_aligned = sp_aligned
        self.n_send = self.n_recv = self.kmax = self.n_need_rows = 0
        extra = []
        if sp_aligned:
            # Rows some rank reads but doesn't own: R and each slice's window halo.
            s = sp.s
            u = r_mask.copy()
            for q in range(world):
                o = bnd[cuts[q] : cuts[q + 1]]
                if not len(o):
                    continue
                lo = int(max(bt0[cuts[q]], o[0] - w))
                lo -= lo % 2
                hi = int(o[-1]) + 1
                u[lo : min(hi, q * s)] = True
                u[max(lo, (q + 1) * s) : hi] = True
            sends = [
                np.nonzero(u[j * s : min((j + 1) * s, m)])[0].astype(np.int64) + j * s
                if j * s < m
                else np.zeros(0, dtype=np.int64)
                for j in range(world)
            ]
            kmax = max(1, max(len(x) for x in sends))
            send_idx = sends[rank] - rank * s
            src = [
                j * kmax + np.arange(len(sends[j]), dtype=np.int64)
                for j in range(world)
                if j != rank
            ]
            dst = [sends[j] for j in range(world) if j != rank]
            recv_src = np.concatenate(src) if src else np.zeros(0, dtype=np.int64)
            recv_dst = np.concatenate(dst) if dst else np.zeros(0, dtype=np.int64)
            self.n_send, self.n_recv, self.kmax = len(send_idx), len(recv_src), kmax
            self.n_need_rows = int(u.sum())
            extra = [send_idx, recv_src, recv_dst]
        host = torch.from_numpy(
            np.concatenate([r_idx, c_idx, tok_tab.reshape(-1)] + extra)
        )
        dev = (
            host
            if torch.device(device).type == "cpu"
            else host.pin_memory().to(device, non_blocking=True)
        )
        self.r_idx = dev[: self.n_r]
        self.c_idx = dev[self.n_r : self.n_r + self.n_c]
        o = self.n_r + self.n_c + tok_tab.size
        self.tok_tab = dev[self.n_r + self.n_c : o]
        if sp_aligned:
            self.send_idx = dev[o : o + self.n_send]
            self.recv_src = dev[o + self.n_send : o + self.n_send + self.n_recv]
            self.recv_dst = dev[o + self.n_send + self.n_recv :]
        self._sub: dict = {}

    def gather_needed(
        self, comm: SeqParallelSeamComm, packed: torch.Tensor, x_full: torch.Tensor
    ) -> None:
        """Exchange the listed rows (fp8 1x128, bitwise the SP gather's rows)
        into x_full."""
        assert self.sp_aligned
        rowb = packed.shape[1]
        buf = packed.new_zeros((self.kmax, rowb))
        if self.n_send:
            torch.index_select(packed, 0, self.send_idx, out=buf[: self.n_send])
        gat = sp_all_gather_rows(comm, buf)
        if self.n_recv:
            rows = gat.index_select(0, self.recv_src)
            x_full.index_copy_(0, self.recv_dst, fp8_1x128_dequant(rows, comm.hidden))

    def sub(self, t: torch.Tensor, which: str) -> torch.Tensor:
        """Rows of t in R ('r'), the compress list ('c') or the slice S ('s')."""
        if which == "s":
            return t[self.s_lo : self.s_hi]
        key = (which, id(t))
        v = self._sub.get(key)
        if v is None:
            v = t.index_select(0, self.r_idx if which == "r" else self.c_idx)
            self._sub[key] = (v, t)  # keeps t alive, so its id stays unique
            return v
        return v[0]

    def exchange(
        self,
        comm: SeqParallelSeamComm,
        main: tuple[CacheRows, torch.Tensor],
        idx: tuple[CacheRows, torch.Tensor] | None,
    ) -> None:
        """Owned compressed rows -> every rank's caches; main / idx are
        (CacheRows, slot mapping)."""
        if self.n_bnd == 0:
            return
        cm, sm = main
        has_i = idx is not None
        ci, si = idx if idx is not None else (cm, sm)
        row_w = cm.d + cm.s + ((ci.d + ci.s) if has_i else 0)
        row_w = (row_w + 3) // 4 * 4  # 16-byte rows
        blk = triton.next_power_of_2(max(cm.d, ci.d if has_i else 1))
        wm, wi = cm.words(), ci.words()
        buf = torch.empty(self.nmax, row_w, dtype=torch.int32, device=sm.device)
        args = (
            self.tok_tab,
            self.nmax,
            comm.rank,
            sm,
            wm,
            cm.bs,
            cm.sw,
            si,
            wi,
            ci.bs,
            ci.sw,
        )
        kw = dict(
            ROW_W=row_w,
            DM=cm.d,
            SM=cm.s,
            DI=ci.d if has_i else 0,
            SI=ci.s if has_i else 0,
            HAS_I=has_i,
            BLK=blk,
            num_warps=4,
        )
        _comp_rows_xfer[(self.nmax,)](buf, *args, PACK=True, **kw)
        gat = sp_all_gather_rows(comm, buf.view(torch.uint8)).view(torch.int32)
        _comp_rows_xfer[(_WS * self.nmax,)](gat, *args, PACK=False, **kw)


def sp_all_gather_rows(comm: SeqParallelSeamComm, rows: torch.Tensor) -> torch.Tensor:
    """uint8 [k, w] per rank -> [world * k, w], rank-major."""
    k, w = rows.shape
    pk = rows.contiguous().view(torch.bfloat16)
    if comm._ca.should_custom_ag(pk):
        gat = comm._ca.custom_all_gather(pk)
    else:
        gat = comm.tp.all_gather(pk, dim=0)
    return gat.view(torch.uint8).view(-1, w)


def sp_compressor_shard_warmup(worker) -> None:
    """Compile the shard's kernels before serving: generic warmups never reach
    sequence-parallel steps, so run two mixed prefill + decode steps."""
    model = worker.get_model()
    modules = list(model.modules())
    if not any(getattr(m, "_sp_enabled", False) for m in modules) or not any(
        getattr(m, "_sp_rowlocal_input", False) for m in modules
    ):
        return
    from vllm.v1.worker.gpu.warmup import run_mixed_prefill_decode_warmup

    runner = worker.model_runner
    mbt = worker.scheduler_config.max_num_batched_tokens
    sizes = sorted({mbt, max(SEQ_PARALLEL_MIN_ROWS + 3, mbt // 2 + 3)}, reverse=True)
    for n in sizes:
        if n < SEQ_PARALLEL_MIN_ROWS or n > mbt:
            continue
        ran = run_mixed_prefill_decode_warmup(
            runner,
            worker.execute_model,
            worker.sample_tokens,
            n,
            req_id_prefix=f"_dsv4_sp_rowlocal_input_warmup_{n}",
        )
        logger.info(
            "%s: compressor shard warmup step of %d rows %s",
            SP_COMPRESSOR_SHARD_LABEL,
            n,
            "ran" if ran else "skipped",
        )
