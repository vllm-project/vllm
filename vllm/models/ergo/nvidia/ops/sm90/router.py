# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Env-gated SM90a fused MoE router hook (`ERGO_SM90_FUSED_ROUTER=1`).

Replaces `ErgoMoE.gate` cuBLAS GEMM (`[M, 8192] x [256, 8192]^T`) + `topkGating`
with a single 128-CTA SM90a PDL CuTeDSL launch for decode batches `1 <= M <= 64`,
then dispatches directly to `routed_experts.forward_modular` (avoiding 63 cuBLAS
GEMM + 63 topk launches per step on BOTH Pure TP8 and EP8).

- `1 <= M <= 16`: uses stock `specialized_decode/routing.py` (`compiled_router`).
- `17 <= M <= 64`: uses `_WideRouterKernel` (same 128 CTAs, loads the 4.19 MB
  router weight matrix 1.0x into registers, tiles `ceil(M/16)` MMA passes over
  the already-resident weights, then routes all `M` tokens in the last CTA with
  bit-exact `route_row` — zero TRT-LLM metadata writes).
"""

import functools
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

from vllm.logger import init_logger

from ...specialized_decode.routing import (
    EXPERTS,
    EXPERTS_PER_LANE,
    HIDDEN,
    MAX_TOKENS,
    ROUTER_CHUNK,
    ROUTER_CHUNKS,
    ROUTER_CTAS,
    ROUTER_EXPERTS,
    ROUTER_GROUPS,
    ROUTER_SPLITS,
    ROUTER_WARP_COLUMNS,
    THREADS,
    TOP_K,
    WARP,
    WARPS,
    _RoutingKernel,
    add_rn,
    assert_not_capturing,
    atomic_add1_acq_rel_u32_address,
    atomic_exch_zero_u32_address,
    compiled_router,
    fp32,
    load_global_nc_u32x4_address,
    load_global_u32x4,
    mma_m16n8k16_bf16,
    muse,
    store_global_f32_address,
)

logger = init_logger(__name__)

WIDE_MAX_TOKENS = 64

_ROUTERS: dict[int, tuple] = {}
_COMPILED_ROWS: dict[int, set[int]] = {}
_FAILED_DEVICES: set[int] = set()

_DEFAULT_PRECOMPILE_ROWS = (1, 2, 4, 8, 9, 16, 18, 24, 32, 36, 48, 64)


def sm90_fused_router_enabled() -> bool:
    return os.environ.get("ERGO_SM90_FUSED_ROUTER", "0") == "1"


def _max_router_tokens() -> int:
    try:
        return max(
            1,
            min(
                WIDE_MAX_TOKENS,
                int(os.environ.get("ERGO_SM90_FUSED_ROUTER_MAX_M", "64")),
            ),
        )
    except ValueError:
        return WIDE_MAX_TOKENS


def _precompile_rows() -> tuple[int, ...]:
    cap = _max_router_tokens()
    raw = os.environ.get("ERGO_SM90_FUSED_ROUTER_ROWS", "").strip()
    if not raw:
        return tuple(r for r in _DEFAULT_PRECOMPILE_ROWS if r <= cap) or (1,)
    rows = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            val = int(part)
            if 1 <= val <= cap:
                rows.append(val)
    return tuple(sorted(set(rows))) or tuple(
        r for r in _DEFAULT_PRECOMPILE_ROWS if r <= cap
    )


class _WideRouterKernel(_RoutingKernel):
    """Single-launch 128-CTA SM90a router for 17 <= rows <= 64.

    Loads router weights once per CTA (1.0x HBM read across all `m_tiles`),
    computes `m_tiles` 16-row MMA passes in exact warp/split FP32 order, and
    routes all `rows` tokens in the last CTA via `_RoutingKernel.route_row`.
    """

    def __init__(self, rows: int) -> None:
        self.rows = rows
        self.m_tiles = (rows + MAX_TOKENS - 1) // MAX_TOKENS

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        gate: cute.Tensor,
        logits: cute.Tensor,
        ticket: cute.Tensor,
        bias: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.router(x, gate, logits, ticket, bias, ids, weights, scale).launch(
            grid=(ROUTER_CTAS, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def router(
        self,
        x: cute.Tensor,
        gate: cute.Tensor,
        logits: cute.Tensor,
        ticket: cute.Tensor,
        bias: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        scale: Float32,
    ) -> None:
        rows: cutlass.Constexpr = self.rows
        m_tiles: cutlass.Constexpr = self.m_tiles
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        g, k = lane // 4, lane % 4
        smem = cutlass.utils.SmemAllocator()
        parts = smem.allocate_tensor(Float32, cute.make_layout(WARPS * WARP * 4), 16)
        last = smem.allocate_tensor(Int32, cute.make_layout(1), 4)

        group, split = cta % ROUTER_GROUPS, cta // ROUTER_GROUPS
        column = (split * WARPS + warp) * ROUTER_WARP_COLUMNS + k * 8
        expert_row = gate.iterator + ((group * ROUTER_EXPERTS + g) * HIDDEN + column)
        w = [
            load_global_nc_u32x4_address(
                Int64((expert_row + chunk * ROUTER_CHUNK).toint())
            )
            for chunk in range(ROUTER_CHUNKS)
        ]
        bias_row = muse._load_row(
            Int64((bias.iterator + lane * EXPERTS_PER_LANE).toint())
        )
        cute.arch.griddepcontrol_wait()

        for mt in cutlass.range_constexpr(m_tiles):
            row_base = mt * MAX_TOKENS
            low = x.iterator + ((row_base + g) * HIDDEN + column)
            high = low + 8 * HIDDEN
            acc = (Float32(0.0),) * 4
            for chunk in cutlass.range_constexpr(ROUTER_CHUNKS):
                a = load_global_u32x4(
                    low + chunk * ROUTER_CHUNK, Int32(row_base + g < rows)
                )
                b = load_global_u32x4(
                    high + chunk * ROUTER_CHUNK, Int32(row_base + g + 8 < rows)
                )
                for half in cutlass.range_constexpr(2):
                    acc = mma_m16n8k16_bf16(
                        (
                            a[2 * half],
                            b[2 * half],
                            a[2 * half + 1],
                            b[2 * half + 1],
                        ),
                        Uint32(w[chunk][2 * half]),
                        Uint32(w[chunk][2 * half + 1]),
                        acc,
                    )
            for j in cutlass.range_constexpr(4):
                parts[(warp * WARP + lane) * 4 + j] = acc[j]
            cute.arch.sync_threads()
            if tidx < MAX_TOKENS * ROUTER_EXPERTS:
                token, n = tidx // ROUTER_EXPERTS, tidx % ROUTER_EXPERTS
                at = ((token % 8) * 4 + n // 2) * 4 + (token // 8) * 2 + n % 2
                total = parts[at]
                for s in cutlass.range_constexpr(1, WARPS):
                    total = add_rn(total, parts[s * WARP * 4 + at])
                out_tok = row_base + token
                out = logits.iterator + (
                    (split * WIDE_MAX_TOKENS + out_tok) * EXPERTS
                    + group * ROUTER_EXPERTS
                    + n
                )
                store_global_f32_address(
                    Int64(out.toint()), total, Int32(out_tok < rows)
                )
            cute.arch.sync_threads()

        if tidx == 0:
            arrived = atomic_add1_acq_rel_u32_address(Int64(ticket.iterator.toint()))
            last[0] = Int32(arrived == Uint32(ROUTER_CTAS - 1))
            if arrived == Uint32(ROUTER_CTAS - 1):
                atomic_exch_zero_u32_address(Int64(ticket.iterator.toint()))
        cute.arch.sync_threads()
        if last[0] != Int32(0):
            for mt in cutlass.range_constexpr(m_tiles):
                tok = Int32(mt * MAX_TOKENS) + warp
                if tok < Int32(rows):
                    self.route_row(logits, bias_row, ids, weights, scale, tok, lane)

    @cute.jit
    def load_logits(self, logits: cute.Tensor, warp: Int32, lane: Int32):
        rows = [
            muse._load_row(
                Int64(
                    (
                        logits.iterator
                        + (
                            (split * WIDE_MAX_TOKENS + warp) * EXPERTS
                            + lane * EXPERTS_PER_LANE
                        )
                    ).toint()
                )
            )
            for split in range(ROUTER_SPLITS)
        ]
        total = [rows[0][j] for j in range(EXPERTS_PER_LANE)]
        for split in cutlass.range_constexpr(1, ROUTER_SPLITS):
            total = [add_rn(total[j], rows[split][j]) for j in range(EXPERTS_PER_LANE)]
        return total


@functools.cache
def compiled_wide_router(rows: int):
    assert_not_capturing("the SM90 wide Ergo router")
    return cute.compile(
        _WideRouterKernel(rows),
        make_fake_tensor(BFloat16, (rows, HIDDEN), (HIDDEN, 1), assumed_align=16),
        make_fake_tensor(BFloat16, (EXPERTS, HIDDEN), (HIDDEN, 1), assumed_align=16),
        make_fake_tensor(
            Float32,
            (ROUTER_SPLITS * WIDE_MAX_TOKENS, EXPERTS),
            (EXPERTS, 1),
            assumed_align=16,
        ),
        make_fake_tensor(Int32, (1,), (1,), assumed_align=4),
        make_fake_tensor(Float32, (EXPERTS,), (1,), assumed_align=16),
        make_fake_tensor(Int32, (rows, TOP_K), (TOP_K, 1), assumed_align=4),
        make_fake_tensor(Float32, (rows, TOP_K), (TOP_K, 1), assumed_align=4),
        Float32(1.0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def _compile_for_row(r: int) -> None:
    if r <= 16:
        compiled_router(r)
    else:
        compiled_wide_router(r)


def _ensure_router(device: torch.device, extra_row: int | None = None):
    idx = device.index
    if idx in _FAILED_DEVICES:
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    cap = _max_router_tokens()
    entry = _ROUTERS.get(idx)
    if entry is None:
        if capturing:
            return None
        major, _ = torch.cuda.get_device_capability(idx)
        if major < 9:
            _FAILED_DEVICES.add(idx)
            return None
        try:
            from ...specialized_decode.routing import (
                EXPERTS,
                ROUTER_SPLITS,
                TOP_K,
                ErgoRouting,
            )

            # num_local=0 skips unused TRT-LLM routing metadata writes while
            # producing bitwise-identical topk_ids [M, 8] and topk_weights [M, 8].
            routing = ErgoRouting(0, 0, 1, device)
            ids_buf = torch.empty(
                (WIDE_MAX_TOKENS, TOP_K), dtype=torch.int32, device=device
            )
            weights_buf = torch.empty(
                (WIDE_MAX_TOKENS, TOP_K), dtype=torch.float32, device=device
            )
            wide_logits = torch.zeros(
                (ROUTER_SPLITS * WIDE_MAX_TOKENS, EXPERTS),
                dtype=torch.float32,
                device=device,
            )
            wide_ticket = torch.zeros((1,), dtype=torch.int32, device=device)
            compiled: set[int] = set()
            for r in _precompile_rows():
                try:
                    _compile_for_row(r)
                    compiled.add(r)
                except Exception as row_exc:
                    logger.warning_once(
                        "ERGO_SM90_FUSED_ROUTER skipped precompile M=%d: %s",
                        r,
                        repr(row_exc),
                    )
            if not compiled:
                raise RuntimeError("No fused router row variants compiled")
            _ROUTERS[idx] = (routing, ids_buf, weights_buf, wide_logits, wide_ticket)
            _COMPILED_ROWS[idx] = compiled
            logger.info_once(
                "ERGO_SM90_FUSED_ROUTER LIVE on SM%d (max_m=%d, precompiled M=%s)",
                major * 10,
                cap,
                repr(sorted(compiled)),
            )
            entry = _ROUTERS[idx]
        except Exception as exc:
            _FAILED_DEVICES.add(idx)
            logger.warning_once(
                "ERGO_SM90_FUSED_ROUTER disabled after init failure: %s",
                repr(exc),
            )
            return None
    if extra_row is not None and 1 <= extra_row <= cap:
        compiled = _COMPILED_ROWS[idx]
        if extra_row not in compiled:
            if capturing:
                return None
            try:
                _compile_for_row(extra_row)
                compiled.add(extra_row)
            except Exception as exc:
                logger.warning_once(
                    "ERGO_SM90_FUSED_ROUTER failed compiling M=%d: %s",
                    extra_row,
                    repr(exc),
                )
                return None
    return entry


def try_sm90_fused_routed(ergo_moe, x: torch.Tensor) -> torch.Tensor | None:
    """Run fused router + modular experts when eligible; returns output or None."""
    if not sm90_fused_router_enabled():
        return None
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.dim() != 2:
        return None

    m, hidden = int(x.shape[0]), int(x.shape[1])
    if hidden != 8192 or ergo_moe.is_sequence_parallel:
        return None

    cap = _max_router_tokens()
    # Pre-compile during eager profile_run (m > cap) BEFORE CUDA graph capture.
    if not torch.cuda.is_current_stream_capturing():
        _ensure_router(x.device, m if 1 <= m <= cap else None)

    if m <= 0 or m > cap:
        return None

    gate_w = ergo_moe.gate.weight
    if (
        gate_w.dtype != torch.bfloat16
        or tuple(gate_w.shape) != (256, 8192)
        or not gate_w.is_contiguous()
        or ergo_moe.top_k != 8
        or ergo_moe.n_redundant_experts != 0
    ):
        return None
    if ergo_moe.gate._forward_hooks or ergo_moe.gate._forward_pre_hooks:
        return None

    runner = ergo_moe.experts
    routed_experts = runner.routed_experts
    moe_cfg = runner.moe_config
    if (
        routed_experts.quant_method.is_monolithic
        or getattr(runner, "do_naive_dispatch_combine", False)
        or getattr(runner, "_shared_experts", None) is not None
        or getattr(runner, "gate", None) is not None
        or moe_cfg.dp_size != 1
        or moe_cfg.pcp_size != 1
    ):
        return None

    entry = _ensure_router(x.device, m)
    if entry is None:
        return None
    routing, ids_buf, weights_buf, wide_logits, wide_ticket = entry

    x_contig = x if x.is_contiguous() else x.contiguous()
    ids = ids_buf[:m]
    weights = weights_buf[:m]
    if m <= 16:
        routing.route(
            x_contig,
            gate_w,
            ergo_moe.router_bias,
            float(ergo_moe.routed_scaling_factor),
            ids,
            weights,
        )
    else:
        compiled_wide_router(m)(
            x_contig,
            gate_w,
            wide_logits,
            wide_ticket,
            ergo_moe.router_bias,
            ids,
            weights,
            fp32(float(ergo_moe.routed_scaling_factor)),
        )

    routed_experts._ensure_moe_quant_config_init()
    topk_dtype = routed_experts.quant_method.topk_indices_dtype
    if topk_dtype is not None and topk_dtype != torch.int32:
        ids = ids.to(topk_dtype)
    return routed_experts.forward_modular(
        x=x_contig,
        topk_weights=weights,
        topk_ids=ids,
    )
