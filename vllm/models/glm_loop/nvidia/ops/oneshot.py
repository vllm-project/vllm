# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-shot NVLink all-gather and reduce-scatter for few-token DP + EP steps.

At decode the DP + EP MoE gathers a few rows per rank and reduce-scatters
them back; NCCL's ring LL kernels take ~11 us each for these tens of KB.
Here every rank stores its rows straight into its peers' symmetric-memory
buffers over NVLink in NCCL's LL format: each 16-byte store carries 8 data
bytes, each 4 followed by the call's epoch, so a receiver polls the lines
themselves and needs no fence or separate flag. The epoch is a per-CTA
counter kept on the device (every rank makes the same calls), so the kernels
replay in CUDA graphs.

Buffers are reused without double buffering: a rank only writes a peer's
gather buffer for the next layer after the reduce-scatter of this layer,
which needs every rank's expert output (so every rank has finished reading
the gathered rows), and likewise for the reduce-scatter buffer.
"""

from typing import Any, cast

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
from cutlass import Float32, Int32, Int64, Uint32

from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
from vllm.logger import init_logger
from vllm.models.glm_loop.nvidia.ops.cutedsl.host import stream
from vllm.models.glm_loop.nvidia.ops.cutedsl.primitives import (
    asm,
    float_bits,
    pack_fp8,
)

from .gemv import _ue8m0_scale

logger = init_logger(__name__)

CTAS = 16
THREADS = 256
# Per-rank payload limit (bytes); larger steps take NCCL. LL lines double it.
MAX_BYTES = 1 << 20


@asm((Uint32, Uint32))
def _load8(address):
    return "ld.global.v2.b32 {$0,$1},[$2];", "=r,=r,l", (address,)


@asm()
def _store8(address, a, b):
    return "st.global.v2.b32 [$0],{$1,$2};", "l,r,r", (address, a, b)


@asm()
def _store_line(address, a, b, epoch):
    """An LL line: data words `a`, `b`, each followed by `epoch`."""
    code = "st.volatile.global.v4.b32 [$0],{$1,$3,$2,$3};"
    return code, "l,r,r,r", (address, a, b, epoch)


@asm((Uint32,) * 4)
def _load_line(address):
    return "ld.volatile.global.v4.b32 {$0,$1,$2,$3},[$4];", "=r,=r,=r,=r,l", (address,)


@asm(Int64)
def _load_u64(address):
    return "ld.global.b64 $0,[$1];", "=l,l", (address,)


@asm(Uint32)
def _load_u32(address):
    return "ld.global.b32 $0,[$1];", "=r,l", (address,)


@asm()
def _store_u32(address, value):
    return "st.global.b32 [$0],$1;", "l,r", (address, value)


@asm((Float32, Float32))
def _bf16x2_to_f32(word):
    code = "{ .reg .b16 lo,hi; mov.b32 {lo,hi},$2; "
    code += "cvt.f32.bf16 $0,lo; cvt.f32.bf16 $1,hi; }"
    return code, "=f,=f,r", (word,)


@asm(Uint32)
def _f32x2_to_bf16(a, b):
    return "cvt.rn.bf16x2.f32 $0,$2,$1;", "=r,f,f", (a, b)


@cute.jit
def _wait_line(address, epoch):
    """The two data words of the LL line at `address` once it carries
    `epoch`."""
    a, f, b, g = _load_line(address)
    while (f != epoch) | (g != epoch):
        a, f, b, g = _load_line(address)
    return a, b


@cute.jit
def _next_epoch(counters):
    cta, _, _ = cute.arch.block_idx()
    return _load_u32(counters + Int64(cta) * 4) + Uint32(1)


@cute.jit
def _store_epoch(counters, epoch):
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    cute.arch.sync_threads()
    if tid == 0:
        _store_u32(counters + Int64(cta) * 4, epoch)


class _Gather:
    """Up to three tensors, in 8-byte units: each rank pushes its units as LL
    lines to every peer (line `rank * lines + offset + unit`) and copies
    them to its own output, then unpacks every peer's lines."""

    def __init__(self, world, count):
        self.world, self.count = world, count

    @cute.jit
    def __call__(
        self, src: tuple, out: tuple, units: tuple, offsets: tuple, lines: Int32,
        buf: Int64, peer_bufs: Int64, counters: Int64, rank: Int32,
        st: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(
            src, out, units, offsets, lines, buf, peer_bufs, counters, rank
        ).launch(grid=(CTAS, 1, 1), block=(THREADS, 1, 1), stream=st, use_pdl=True)

    @cute.kernel
    def kernel(
        self, src: tuple, out: tuple, units: tuple, offsets: tuple, lines: Int32,
        buf: Int64, peer_bufs: Int64, counters: Int64, rank: Int32,
    ):  # fmt: skip
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        first, stride = cta * THREADS + tid, CTAS * THREADS
        bases = [_load_u64(peer_bufs + p * 8) for p in range(self.world)]
        # After the wait: a PDL primary may be the previous call of this
        # channel, still to store its epoch.
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        epoch = _next_epoch(counters)
        for t in cutlass.range_constexpr(self.count):
            for u in cutlass.range(first, units[t], stride, unroll=1):
                a, b = _load8(src[t] + Int64(u) * 8)
                line = (Int64(rank) * lines + offsets[t] + u) * 16
                for p in cutlass.range_constexpr(self.world):
                    if p != rank:
                        _store_line(bases[p] + line, a, b, epoch)
                _store8(out[t] + (Int64(rank) * units[t] + u) * 8, a, b)
        for t in cutlass.range_constexpr(self.count):
            for s in cutlass.range_constexpr(self.world):
                if s != rank:
                    for u in cutlass.range(first, units[t], stride, unroll=1):
                        line = (Int64(s) * lines + offsets[t] + u) * 16
                        a, b = _wait_line(buf + line, epoch)
                        _store8(out[t] + (Int64(s) * units[t] + u) * 8, a, b)
        _store_epoch(counters, epoch)


class _ReduceScatter:
    """BF16 rows in 8-byte units: each rank pushes row block `p` to peer
    `p` as LL lines (line `rank * units + unit`), then sums its own block
    with every peer's lines (and `add`, if given) in FP32."""

    def __init__(self, world, add):
        self.world, self.add = world, add

    @cute.jit
    def __call__(
        self, src: Int64, out: Int64, add: Int64, units: Int32, buf: Int64,
        peer_bufs: Int64, counters: Int64, rank: Int32, st: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(src, out, add, units, buf, peer_bufs, counters, rank).launch(
            grid=(CTAS, 1, 1), block=(THREADS, 1, 1), stream=st
        )

    @cute.kernel
    def kernel(
        self, src: Int64, out: Int64, add: Int64, units: Int32, buf: Int64,
        peer_bufs: Int64, counters: Int64, rank: Int32,
    ):  # fmt: skip
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        first, stride = cta * THREADS + tid, CTAS * THREADS
        world = self.world
        epoch = _next_epoch(counters)
        bases = [_load_u64(peer_bufs + p * 8) for p in range(world)]
        for p in cutlass.range_constexpr(world):
            if p != rank:
                for u in cutlass.range(first, units, stride, unroll=1):
                    a, b = _load8(src + (Int64(p) * units + u) * 8)
                    _store_line(bases[p] + (Int64(rank) * units + u) * 16, a, b, epoch)
        for u in cutlass.range(first, units, stride, unroll=1):
            a, b = _load8(src + (Int64(rank) * units + u) * 8)
            x0, x1 = _bf16x2_to_f32(a)
            x2, x3 = _bf16x2_to_f32(b)
            if cutlass.const_expr(self.add):
                e, f = _load8(add + Int64(u) * 8)
                z0, z1 = _bf16x2_to_f32(e)
                z2, z3 = _bf16x2_to_f32(f)
                x0, x1, x2, x3 = x0 + z0, x1 + z1, x2 + z2, x3 + z3
            for s in cutlass.range_constexpr(world):
                if s != rank:
                    c, d = _wait_line(buf + (Int64(s) * units + u) * 16, epoch)
                    y0, y1 = _bf16x2_to_f32(c)
                    y2, y3 = _bf16x2_to_f32(d)
                    x0, x1, x2, x3 = x0 + y0, x1 + y1, x2 + y2, x3 + y3
            _store8(out + Int64(u) * 8, _f32x2_to_bf16(x0, x1), _f32x2_to_bf16(x2, x3))
        _store_epoch(counters, epoch)


NORM_THREADS = 384  # 16 values per thread over a 6144-wide row
NORM_VALUES = 16


@asm()
def _store_u8(address, value):
    return "st.global.u8 [$0],$1;", "l,r", (address, value)


@asm(Uint32, pure=True)
def _add_bf16x2(a, b):
    """`a + b` of two BF16 pairs, each sum rounded once."""
    code = "{ .reg .b32 al,ah,bl,bh; .reg .f32 x,y,u,v; "
    code += "shl.b32 al,$1,16; and.b32 ah,$1,0xFFFF0000; "
    code += "shl.b32 bl,$2,16; and.b32 bh,$2,0xFFFF0000; "
    code += "mov.b32 x,al; mov.b32 y,ah; mov.b32 u,bl; mov.b32 v,bh; "
    code += "add.f32 x,x,u; add.f32 y,y,v; cvt.rn.bf16x2.f32 $0,y,x; }"
    return code, "=r,r,r", (a, b)


@asm(Float32, pure=True)
def _rsqrt(value):
    return "rsqrt.approx.f32 $0,$1;", "=f,f", (value,)


class _ReduceScatterNorm:
    """`_ReduceScatter` (with `add`) whose receivers also apply the next
    layer's fused add + RMSNorm and DeepGEMM's activation quantization:
    CTA `r` takes row `r`, `NORM_VALUES` values per thread, and writes
    the new residual `z = bf16(bf16(sum + add) + residual)` (as the stock
    fused add + RMSNorm), `x = bf16(z * rsqrt(mean(z^2) + eps) * gamma)`
    and `x`'s FP8 codes and packed UE8M0 per-128 scales (the stock rule;
    eight threads per group)."""

    def __init__(self, world, rows, hidden, eps, mn):
        assert hidden == NORM_THREADS * NORM_VALUES and rows <= CTAS
        self.world, self.rows, self.hidden, self.eps, self.mn = (
            world,
            rows,
            hidden,
            eps,
            mn,
        )

    @cute.jit
    def __call__(
        self, src: Int64, add: Int64, residual: Int64, gamma: Int64, z_out: Int64,
        x_out: Int64, codes: Int64, scales: Int64, buf: Int64, peer_bufs: Int64,
        counters: Int64, rank: Int32, st: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(
            src, add, residual, gamma, z_out, x_out, codes, scales, buf, peer_bufs,
            counters, rank,
        ).launch(
            grid=(CTAS, 1, 1), block=(NORM_THREADS, 1, 1), stream=st, use_pdl=True
        )  # fmt: skip

    @cute.kernel
    def kernel(
        self, src: Int64, add: Int64, residual: Int64, gamma: Int64, z_out: Int64,
        x_out: Int64, codes: Int64, scales: Int64, buf: Int64, peer_bufs: Int64,
        counters: Int64, rank: Int32,
    ):  # fmt: skip
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        world, hidden = self.world, self.hidden
        units = self.rows * hidden // 4  # 8-byte units of a rank's block
        smem = cutlass.utils.SmemAllocator()
        partial = smem.allocate_array(Float32, NORM_THREADS // 32, byte_alignment=16)
        bases = [_load_u64(peer_bufs + p * 8) for p in range(world)]
        # The next layer's GEMV loads its weights while this kernel waits; the
        # epoch is read after the wait, as in ``_Gather``.
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        epoch = _next_epoch(counters)
        first, stride = cta * NORM_THREADS + tid, CTAS * NORM_THREADS
        for p in cutlass.range_constexpr(world):
            if p != rank:
                for u in cutlass.range(first, units, stride, unroll=1):
                    a, b = _load8(src + (Int64(p) * units + u) * 8)
                    line = bases[p] + (Int64(rank) * units + u) * 16
                    _store_line(line, a, b, epoch)
        if cta < self.rows:
            row_unit = cta * (hidden // 4) + tid * (NORM_VALUES // 4)
            z = []
            for i in cutlass.range_constexpr(NORM_VALUES // 4):
                u = row_unit + i
                a, b = _load8(src + (Int64(rank) * units + u) * 8)
                x0, x1 = _bf16x2_to_f32(a)
                x2, x3 = _bf16x2_to_f32(b)
                for s in cutlass.range_constexpr(world):
                    if s != rank:
                        c, d = _wait_line(buf + (Int64(s) * units + u) * 16, epoch)
                        y0, y1 = _bf16x2_to_f32(c)
                        y2, y3 = _bf16x2_to_f32(d)
                        x0, x1, x2, x3 = x0 + y0, x1 + y1, x2 + y2, x3 + y3
                e, f = _load8(add + Int64(u) * 8)
                w0, w1 = _bf16x2_to_f32(e)
                w2, w3 = _bf16x2_to_f32(f)
                moe = [
                    _f32x2_to_bf16(x0 + w0, x1 + w1),
                    _f32x2_to_bf16(x2 + w2, x3 + w3),
                ]
                r0, r1 = _load8(residual + Int64(u) * 8)
                zw = [_add_bf16x2(moe[0], r0), _add_bf16x2(moe[1], r1)]
                _store8(z_out + Int64(u) * 8, zw[0], zw[1])
                z += zw
            squares = Float32(0.0)
            for word in z:
                lo, hi = _bf16x2_to_f32(word)
                squares = squares + lo * lo + hi * hi
            for shift in cutlass.range_constexpr(5):
                squares = squares + cute.arch.shuffle_sync_bfly(
                    squares, offset=16 >> shift
                )
            if lane == 0:
                cute.arch.store((partial + warp).llvm_ptr, squares)
            cute.arch.sync_threads()
            total = Float32(0.0)
            for i in cutlass.range_constexpr(NORM_THREADS // 32):
                total = total + cute.arch.load((partial + i).llvm_ptr, Float32)
            scale = _rsqrt(total / Float32(hidden) + Float32(self.eps))
            values = []
            for i in cutlass.range_constexpr(NORM_VALUES // 4):
                g0, g1 = _load8(gamma + Int64(tid * NORM_VALUES + 4 * i) * 2)
                xs = []
                for word, gw in ((z[2 * i], g0), (z[2 * i + 1], g1)):
                    lo, hi = _bf16x2_to_f32(word)
                    gl, gh = _bf16x2_to_f32(gw)
                    xs.append(_f32x2_to_bf16(lo * scale * gl, hi * scale * gh))
                _store8(x_out + Int64(row_unit + i) * 8, xs[0], xs[1])
                for word in xs:
                    lo, hi = _bf16x2_to_f32(word)
                    values += [lo, hi]
            amax = Float32(0.0)
            for v in values:
                amax = cute.arch.fmax(amax, cute.arch.fmax(v, -v))
            for shift in cutlass.range_constexpr(3):
                amax = cute.arch.fmax(
                    amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift)
                )
            group_scale, inverse = _ue8m0_scale(amax)
            words = [
                pack_fp8(tuple(values[4 * j + v] * inverse for v in range(4)))
                for j in range(NORM_VALUES // 4)
            ]
            code_base = codes + Int64(cta) * hidden + tid * NORM_VALUES
            _store8(code_base, words[0], words[1])
            _store8(code_base + 8, words[2], words[3])
            if tid % 8 == 0:
                group = tid // 8
                exponent = Uint32(float_bits(group_scale)) >> Uint32(23)
                word = Int64(cta) + Int64(group // 4) * self.mn
                _store_u8(scales + word * 4 + group % 4, exponent)
        _store_epoch(counters, epoch)


class _Channel:
    """A symmetric LL buffer over `group` for one collective."""

    def __init__(self, group: dist.ProcessGroup, nbytes: int, device: torch.device):
        import torch.distributed._symmetric_memory as symm_mem

        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.buf = symm_mem.empty(nbytes, dtype=torch.uint8, device=device)
        self.buf.zero_()
        handle = symm_mem.rendezvous(self.buf, group.group_name)
        self.peer_bufs = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=device
        )
        self.counters = torch.zeros(CTAS, dtype=torch.int32, device=device)
        torch.accelerator.synchronize(device)
        dist.barrier(group)

    def args(self):
        return (
            Int64(self.buf.data_ptr()), Int64(self.peer_bufs.data_ptr()),
            Int64(self.counters.data_ptr()), Int32(self.rank),
        )  # fmt: skip


class OneShot:
    def __init__(self, group: dist.ProcessGroup, device: torch.device):
        self.world = dist.get_world_size(group)
        # LL lines: 16 bytes per 8 data bytes from each of ``world`` ranks.
        self.gather = _Channel(group, 2 * self.world * MAX_BYTES, device)
        self.scatter = _Channel(group, 2 * self.world * MAX_BYTES, device)
        self._compiled: dict = {}

    def _run(self, key, make, args):
        compiled = self._compiled.get(key)
        if compiled is None:
            compiled = self._compiled[key] = cute.compile(make(), *args)
        compiled(*args)

    def all_gather(self, tensors: list[torch.Tensor]) -> list[torch.Tensor] | None:
        """`tensors` (contiguous, rows first, byte sizes multiples of 8)
        gathered along dim 0 from every rank; None when they do not fit."""
        if (
            len(tensors) > 3
            or any(not t.is_contiguous() or t.nbytes % 8 for t in tensors)
            or sum(t.nbytes for t in tensors) > MAX_BYTES
        ):
            return None
        ch, world = self.gather, self.world
        outs = [
            torch.empty(
                world * t.shape[0], *t.shape[1:], dtype=t.dtype, device=t.device
            )
            for t in tensors
        ]
        units = [t.nbytes // 8 for t in tensors]
        offsets = [sum(units[:i]) for i in range(len(units))]
        args = (
            tuple(Int64(t.data_ptr()) for t in tensors),
            tuple(Int64(o.data_ptr()) for o in outs),
            tuple(Int32(u) for u in units), tuple(Int32(o) for o in offsets),
            Int32(sum(units)), *ch.args(), stream(tensors[0].device),
        )  # fmt: skip
        self._run(("ag", len(tensors)), lambda: _Gather(world, len(tensors)), args)
        return outs

    def reduce_scatter(
        self, x: torch.Tensor, add: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Sum over ranks of row block `rank` of BF16 `x` [world * rows, ...]
        (plus BF16 `add`, rounded once)."""
        if (
            x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.shape[0] % self.world
            or (x.nbytes // self.world) % 8
            or x.nbytes > self.world * MAX_BYTES
        ):
            return None
        ch, world = self.scatter, self.world
        out = torch.empty(
            x.shape[0] // world, *x.shape[1:], dtype=x.dtype, device=x.device
        )
        if add is not None:
            assert (
                add.shape == out.shape and add.dtype == x.dtype and add.is_contiguous()
            )
        args = (
            Int64(x.data_ptr()), Int64(out.data_ptr()),
            Int64(0 if add is None else add.data_ptr()), Int32(out.nbytes // 8),
            *ch.args(), stream(x.device),
        )  # fmt: skip
        self._run(
            ("rs", add is not None),
            lambda: _ReduceScatter(world, add is not None),
            args,
        )
        return out

    def reduce_scatter_norm(
        self,
        x: torch.Tensor,
        add: torch.Tensor,
        residual: torch.Tensor,
        gamma: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, ...] | None:
        """`reduce_scatter(x, add)` followed by the stock fused add + RMSNorm
        with `residual` and DeepGEMM's activation quantization: `(normed x,
        new residual, FP8 codes, packed UE8M0 scales [rows, hidden / 512] at
        strides (1, mn))`; None when the shapes do not fit."""
        world = self.world
        rows, hidden = add.shape
        if (
            x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.shape != (world * rows, hidden)
            or hidden != NORM_THREADS * NORM_VALUES
            or rows > CTAS
            or x.nbytes > world * MAX_BYTES
            or not (add.is_contiguous() and residual.is_contiguous())
        ):
            return None
        ch = self.scatter
        device = x.device
        z = torch.empty_like(add)
        normed = torch.empty_like(add)
        codes = torch.empty(rows, hidden, dtype=torch.float8_e4m3fn, device=device)
        mn = (rows + 3) // 4 * 4
        scales = torch.empty(hidden // 512 * mn, dtype=torch.int32, device=device)
        scales = scales.as_strided((rows, hidden // 512), (1, mn))
        tensors = (x, add, residual, gamma, z, normed, codes, scales)
        args = (
            *(Int64(t.data_ptr()) for t in tensors), *ch.args(), stream(device),
        )  # fmt: skip
        self._run(
            ("rs_norm", rows, eps),
            lambda: _ReduceScatterNorm(world, rows, hidden, eps, mn),
            args,
        )
        return normed, z, codes, scales


def install(manager: AgRsAll2AllManager, group: dist.ProcessGroup) -> None:
    """Route `manager`'s uniform few-token gathers and reduce-scatters
    (decode steps) through `OneShot`; other steps keep NCCL."""
    if getattr(manager, "_glm_loop_oneshot", None) is not None:
        return
    device = torch.device("cuda", torch.accelerator.current_device_index())
    oneshot = OneShot(group, device)
    cast(Any, manager)._glm_loop_oneshot = oneshot
    dispatch_router_logits, combine = manager.dispatch_router_logits, manager.combine

    def uniform(sizes: list[int]) -> bool:
        return all(s == sizes[0] for s in sizes)

    def dispatch(hidden_states, router_logits, is_sequence_parallel=False,
                 extra_tensors=None):  # fmt: skip
        group_ = manager._get_comm_group(is_sequence_parallel)
        sizes = manager._get_sizes(hidden_states.shape[0], group_)
        if uniform(sizes):
            tensors = [hidden_states, router_logits, *(extra_tensors or [])]
            out = oneshot.all_gather(tensors)
            if out is not None:
                if extra_tensors is None:
                    return out[0], out[1]
                return out[0], out[1], out[2:]
        return dispatch_router_logits(
            hidden_states, router_logits, is_sequence_parallel, extra_tensors
        )

    def combine_(hidden_states, is_sequence_parallel=False):
        group_ = manager._get_comm_group(is_sequence_parallel)
        sizes = manager._get_sizes(hidden_states.shape[0] // group_.world_size, group_)
        if uniform(sizes):
            out = oneshot.reduce_scatter(hidden_states)
            if out is not None:
                return out
        return combine(hidden_states, is_sequence_parallel)

    cast(Any, manager).dispatch_router_logits = dispatch
    cast(Any, manager).combine = combine_
    logger.info("GLM Loop: one-shot NVLink all-gather / reduce-scatter for DP + EP")
