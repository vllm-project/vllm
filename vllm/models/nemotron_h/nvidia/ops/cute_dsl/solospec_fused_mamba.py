# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Mamba-2 mixer of a SoloSpec draft block between its input and its
output projection, in one launch.

For each request: the causal convolution (width 4, bias, SiLU) over the
committed window and the ROWS new rows, the ROWS-step selective scan from the
committed SSM state, the D skip, and the gated RMSNorm (norm(y * silu(z)) over
groups of HPG heads x 64 channels, then the weight), up to the BF16 output.
The kernel writes only that output. It reads the SSM state block
`ssm_rows[i, max(na_i - 1, 0)]` (the null block 0 gives a zero state) and the
convolution window of block `conv_rows[i, 0]` at token `na_i - 1` (the null
block gives a zero window).

grid = (heads, requests), cluster = the HPG heads of one norm group (16 is a
non-portable size, which SM100 allows). A thread block has 320 threads, one
for each convolution channel of its head, or 256 threads (two blocks fit an
SM). The blocks of a cluster exchange the group's partial sums of squares of
each row through distributed shared memory and sum them in a fixed rank
order, so the result does not depend on timing.

The scan is in the SSD (chunked) form, because a draft pass needs y only,
never the new state:

    y_r = exp(A cum_r) (C_r . s0)
          + sum_{s <= r} (C_r . B_s) exp(A (cum_r - cum_s)) dt_s x_s + D x_r
    cum_r = dt_0 + ... + dt_r (a sequential fp32 sum)
    dt = softplus(dt_raw + dt_bias) (the identity above 20)

All arithmetic is fp32 up to the output, and every sum has a fixed order.

Programmatic dependent launch: a block reads the weights, the window and the
state while the kernel before it (the input projection) runs, and the
projection only after that kernel completes.
"""

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_tensor
from cutlass.cutlass_dsl import dsl_user_op

from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
)

# The layer shape that the thread layout holds: heads of 64 channels, state
# size 128, convolution width 4.
_HEAD_DIM = 64
_STATE_SIZE = 128
_CONV_WIDTH = 4
_LOG2_E = 1.4426950408889634
_DTYPES = {torch.bfloat16: BFloat16, torch.float32: Float32}


def _exp(x: Float32) -> Float32:
    """Exp with the approximate base-2 exponential (CUDA's `__expf`)."""
    return cute.math.exp2(x * _LOG2_E, fastmath=True)


def _silu(x: Float32) -> Float32:
    """SiLU, x / (1 + exp(-x)), with the approximate exp and division."""
    return cute.math.div(x, 1.0 + _exp(-x), full=True)


@dsl_user_op
def _store_cluster(ptr: Any, value: Float32, *, loc=None, ip=None) -> None:
    """Store to the shared memory of a block of the cluster (`map_dsmem_ptr`)."""
    llvm.inline_asm(
        None,
        [
            Int32(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.shared::cluster.f32 [$0], $1;",
        "r,f",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


class SoloSpecFusedMambaKernel(
    VllmCuTeDSLJitKernel["SoloSpecFusedMambaKernel.CompileKey"]
):
    """Convolution, scan and gated norm of a Mamba-2 mixer for draft blocks of
    ROWS rows; `__call__` has the operands. Compute capability 10.x."""

    # Thread block sizes. The larger is faster when all the clusters of a
    # launch fit on the device at once.
    threads = (320, 256)

    @dataclass(frozen=True)
    class CompileKey:
        num_heads: int
        num_groups: int
        block_len: int
        threads: int
        d_dtype: torch.dtype
        dt_bias_dtype: torch.dtype
        eps: float

    @staticmethod
    def kernel(compile_key: CompileKey) -> Any:
        num_heads = compile_key.num_heads
        num_groups = compile_key.num_groups
        rows = compile_key.block_len
        threads = compile_key.threads
        heads_per_group = num_heads // num_groups
        if (
            num_heads % num_groups
            or heads_per_group not in (8, 16)
            or threads not in (256, 320)
            or rows % 4
            or not 4 <= rows <= 16
        ):
            raise ValueError(
                "SoloSpecFusedMambaKernel requires 8 or 16 heads in a group, "
                f"256 or 320 threads and blocks of 4, 8, 12 or 16 rows, got "
                f"{compile_key}"
            )
        p, ns, history = _HEAD_DIM, _STATE_SIZE, _CONV_WIDTH - 1
        inner = num_heads * p
        conv_dim = inner + 2 * num_groups * ns
        dt_column = inner + conv_dim  # the projection is [z | xBC | dt]
        # The rows of B and C in shared memory are padded to 16-byte aligned,
        # bank-conflict-free strides.
        bc_stride = ns + 4
        # Rows of each thread in the output phase (threads 0..255: channel
        # tid % 64 of the head, rows tid // 64 + 4 k).
        out_rows = rows // 4
        # The 192 + 128 convolution tasks of a block: 0..63 the head's x
        # channels, 64..191 the group's B channels, 192..319 its C channels.
        # Thread t runs task t; with 256 threads, threads 128..191 also run
        # task t + 128.
        tasks = 1 if threads == 320 else 2
        warps = threads // 32
        eps = compile_key.eps

        @cute.kernel
        def device_kernel(
            proj: cute.Tensor,
            conv_state: cute.Tensor,
            conv_w: cute.Tensor,
            conv_b: cute.Tensor,
            a: cute.Tensor,
            d: cute.Tensor,
            dt_bias: cute.Tensor,
            ssm: cute.Tensor,
            conv_rows: cute.Tensor,
            ssm_rows: cute.Tensor,
            num_accepted: cute.Tensor,
            norm_w: cute.Tensor,
            y: cute.Tensor,
        ):
            tid, _, _ = cute.arch.thread_idx()
            head, req, _ = cute.arch.block_idx()
            group = head // heads_per_group
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane = cute.arch.lane_idx()
            # Cluster barrier phase 0: this block has started, so its shared
            # memory is open to the cluster after the wait.
            cute.arch.cluster_arrive_relaxed(aligned=True)

            smem = cutlass.utils.SmemAllocator()
            s_b = smem.allocate_tensor(
                Float32, cute.make_layout((rows, bc_stride), stride=(bc_stride, 1)), 16
            )
            s_c = smem.allocate_tensor(
                Float32, cute.make_layout((rows, bc_stride), stride=(bc_stride, 1)), 16
            )
            s_x = smem.allocate_tensor(
                Float32, cute.make_layout((rows, p), stride=(p, 1)), 16
            )
            # C_r . s0[p]
            s_init = smem.allocate_tensor(
                Float32, cute.make_layout((rows, p), stride=(p, 1)), 16
            )
            s_m = smem.allocate_tensor(
                Float32, cute.make_layout((rows, rows), stride=(rows, 1)), 16
            )
            s_dt = smem.allocate_tensor(Float32, cute.make_layout(rows), 16)
            s_cum = smem.allocate_tensor(Float32, cute.make_layout(rows), 16)
            s_decay = smem.allocate_tensor(Float32, cute.make_layout(rows), 16)
            s_sq = smem.allocate_tensor(
                Float32, cute.make_layout((rows, 2), stride=(2, 1)), 16
            )
            # The partial sums of squares of each row from every block of the
            # cluster, pushed by those blocks.
            s_all = smem.allocate_tensor(
                Float32,
                cute.make_layout((heads_per_group, rows), stride=(rows, 1)),
                16,
            )
            # Rows of B and C, and the SSM state, in 16-byte chunks.
            s_b4 = cute.logical_divide(s_b, (None, 4))
            s_c4 = cute.logical_divide(s_c, (None, 4))
            ssm4 = cute.logical_divide(ssm, (None, None, None, 4))
            copy_w = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=64
            )
            copy_f4 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
            )

            channel = cute.make_rmem_tensor((tasks,), Int32)
            weight = cute.make_rmem_tensor((_CONV_WIDTH, tasks), Float32)
            weight_bf16 = cute.make_rmem_tensor((_CONV_WIDTH,), BFloat16)
            bias = cute.make_rmem_tensor((tasks,), Float32)
            window = cute.make_rmem_tensor((history, tasks), Float32)
            xr = cute.make_rmem_tensor((rows, tasks), Float32)
            zv = cute.make_rmem_tensor((out_rows,), Float32)
            v = cute.make_rmem_tensor((out_rows,), Float32)
            # s0[8 warp + j][4 lane .. 4 lane + 3] in column j (warps 0..7).
            state = cute.make_rmem_tensor((4, 8), Float32)
            partial = cute.make_rmem_tensor((32,), Float32)

            # ---------------------------------------- (1) every load that does
            # not depend on the projection, issued first
            row0 = req * rows
            na = num_accepted[req]
            my_ssm_row = Int32(0)
            if lane < rows:
                my_ssm_row = ssm_rows[req, lane]
            conv_block = Int64(conv_rows[req, 0])
            second = tid // 64 == 2  # threads 128..191 run a second task
            for u in cutlass.range_constexpr(tasks):
                task = tid + 128 * u
                channel[u] = (
                    head * p + task
                    if task < p
                    else (
                        inner + group * ns + task - p
                        if task < p + ns
                        else inner + (num_groups + group) * ns + task - p - ns
                    )
                )
            for u in cutlass.range_constexpr(tasks):
                if u == 0 or second:
                    cute.copy(copy_w, conv_w[channel[u], None], weight_bf16)
                    weight[None, u].store(weight_bf16.load().to(Float32))
                    bias[u] = conv_b[channel[u]].to(Float32)
            out_ch = tid % p
            out_row = tid // p
            a_h = a[head]
            d_h = d[head].to(Float32)
            nw = norm_w[head * p + out_ch].to(Float32)
            dt_lane = warp == warps - 1 and lane < rows
            dtb = dt_bias[head].to(Float32)
            dtr = Float32(0.0)

            # ---------------------------------------- (2) the SSM state
            # (coalesced) and the convolution window
            col = cutlass.min(cutlass.max(na - 1, 0), rows - 1)
            ssm_block = Int64(cute.arch.shuffle_sync(my_ssm_row, col))
            state.fill(0.0)
            if ssm_block != 0 and warp < 8:
                for j in cutlass.range_constexpr(8):
                    cute.copy(
                        copy_f4,
                        ssm4[ssm_block, head, 8 * warp + j, (None, lane)],
                        state[None, j],
                    )
            token = cutlass.min(cutlass.max(na - 1, 0), conv_state.shape[1] - history)
            for u in cutlass.range_constexpr(tasks):
                if u == 0 or second:
                    for t in cutlass.range_constexpr(history):
                        window[t, u] = conv_state[conv_block, token + t, channel[u]].to(
                            Float32
                        )

            # Programmatic dependent launch: everything above may run while the
            # input projection still runs; its output is read from here on.
            cute.arch.griddepcontrol_wait()
            for u in cutlass.range_constexpr(tasks):
                if u == 0 or second:
                    for r in cutlass.range_constexpr(rows):
                        xr[r, u] = proj[row0 + r, inner + channel[u]].to(Float32)
            if tid < 256:
                for k in cutlass.range_constexpr(out_rows):
                    zv[k] = proj[row0 + out_row + 4 * k, head * p + out_ch].to(Float32)
            if dt_lane:
                dtr = proj[row0 + lane, dt_column + head].to(Float32) + dtb

            # ---------------------------------------- (3) convolution + SiLU
            # to shared memory; dt and its prefix sums
            conv_ok = conv_block != 0
            for u in cutlass.range_constexpr(tasks):
                if u == 0 or second:
                    task = tid + 128 * u
                    s0 = window[0, u] if conv_ok else Float32(0.0)
                    s1 = window[1, u] if conv_ok else Float32(0.0)
                    s2 = window[2, u] if conv_ok else Float32(0.0)
                    for r in cutlass.range_constexpr(rows):
                        acc = cute.math.fma(s0, weight[0, u], bias[u])
                        acc = cute.math.fma(s1, weight[1, u], acc)
                        acc = cute.math.fma(s2, weight[2, u], acc)
                        acc = cute.math.fma(xr[r, u], weight[3, u], acc)
                        out = _silu(acc)
                        if task < p:
                            s_x[r, task] = out
                        elif task < p + ns:
                            s_b[r, task - p] = out
                        else:
                            s_c[r, task - p - ns] = out
                        s0 = s1
                        s1 = s2
                        s2 = xr[r, u]
            if dt_lane:
                dt_soft = cute.math.log1p(cute.math.exp(dtr))
                dt_row = dt_soft if dtr <= 20.0 else dtr
                s_dt[lane] = dt_row
                # Every lane runs the same additions: cum_r = ((dt_0 + dt_1) + ...
                run = Float32(0.0)
                mine = Float32(0.0)
                for j in cutlass.range_constexpr(rows):
                    run = run + cute.arch.shuffle_sync(dt_row, j, mask=(1 << rows) - 1)
                    mine = run if lane == j else mine
                s_cum[lane] = mine
                s_decay[lane] = _exp(a_h * mine)
            cute.arch.sync_threads()

            if cutlass.const_expr(threads == 320):
                # ------------------------------------ (4a) M[r][s] = (C_r .
                # B_s) exp(A (cum_r - cum_s)) dt_s, s <= r: 4 lanes per pair
                # (32 state entries each, 4 accumulators), quarters combined by
                # xor-shuffles in a fixed order
                pairs = threads // 4
                quarter = tid % 4
                for first in cutlass.range_constexpr(0, rows * rows, pairs):
                    pair = first + tid // 4
                    r = pair // rows
                    s = pair % rows
                    d0 = Float32(0.0)
                    d1 = Float32(0.0)
                    d2 = Float32(0.0)
                    d3 = Float32(0.0)
                    if pair < rows * rows and s <= r:
                        for n in cutlass.range_constexpr(8):
                            cv = s_c4[r, (None, 8 * quarter + n)].load()
                            bv = s_b4[s, (None, 8 * quarter + n)].load()
                            d0 = cute.math.fma(cv[0], bv[0], d0)
                            d1 = cute.math.fma(cv[1], bv[1], d1)
                            d2 = cute.math.fma(cv[2], bv[2], d2)
                            d3 = cute.math.fma(cv[3], bv[3], d3)
                    dot = (d0 + d1) + (d2 + d3)
                    dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=1)
                    dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=2)
                    if pair < rows * rows and quarter == 0:
                        decay = _exp(a_h * (s_cum[r] - s_cum[s]))
                        s_m[r, s] = dot * decay * s_dt[s] if s <= r else Float32(0.0)

            # ---------------------------------------- (4b) C_r . s0[p] (warps
            # 0..7): per lane 4 state entries of the warp's 8 rows p, 4 rows r
            # at a time (32 partial sums), a butterfly reduce-scatter, then
            # lane l holds p = 8 warp + l / 4, r = 4 c + l % 4
            if warp < 8:
                for rc in cutlass.range_constexpr(rows // 4):
                    for rr in cutlass.range_constexpr(4):
                        cv = s_c4[4 * rc + rr, (None, lane)].load()
                        for j in cutlass.range_constexpr(8):
                            sv = state[None, j].load()
                            partial[4 * j + rr] = cute.math.fma(
                                sv[3],
                                cv[3],
                                cute.math.fma(
                                    sv[2],
                                    cv[2],
                                    cute.math.fma(sv[1], cv[1], sv[0] * cv[0]),
                                ),
                            )
                    # Afterwards partial[0] of lane l is the sum over the lanes
                    # of their partial[l] (fixed order).
                    for level in cutlass.range_constexpr(5):
                        offset = 16 >> level
                        half = 16 >> level
                        upper = (lane & offset) != 0
                        for k in cutlass.range_constexpr(half):
                            send = partial[k] if upper else partial[k + half]
                            keep = partial[k + half] if upper else partial[k]
                            partial[k] = keep + cute.arch.shuffle_sync_bfly(
                                send, offset=offset
                            )
                    s_init[4 * rc + lane % 4, 8 * warp + lane // 4] = partial[0]
            if cutlass.const_expr(threads == 256):
                # M as in (4a), one pair per thread
                r = tid // rows
                s = tid % rows
                d0 = Float32(0.0)
                d1 = Float32(0.0)
                d2 = Float32(0.0)
                d3 = Float32(0.0)
                if tid < rows * rows and s <= r:
                    for n in cutlass.range_constexpr(ns // 4):
                        cv = s_c4[r, (None, n)].load()
                        bv = s_b4[s, (None, n)].load()
                        d0 = cute.math.fma(cv[0], bv[0], d0)
                        d1 = cute.math.fma(cv[1], bv[1], d1)
                        d2 = cute.math.fma(cv[2], bv[2], d2)
                        d3 = cute.math.fma(cv[3], bv[3], d3)
                if tid < rows * rows:
                    s_m[r, s] = (
                        ((d0 + d1) + (d2 + d3))
                        * _exp(a_h * (s_cum[r] - s_cum[s]))
                        * s_dt[s]
                        if s <= r
                        else Float32(0.0)
                    )
            cute.arch.sync_threads()

            # ---------------------------------------- (5) y, the gate, the
            # partial sum of squares of each row of this head
            if tid < 256:
                for k in cutlass.range_constexpr(out_rows):
                    r = out_row + 4 * k
                    yv = s_decay[r] * s_init[r, out_ch]
                    for s in cutlass.range_constexpr(rows):
                        if s <= r:
                            yv = cute.math.fma(s_m[r, s], s_x[s, out_ch], yv)
                    yv = cute.math.fma(d_h, s_x[r, out_ch], yv)
                    v[k] = yv * _silu(zv[k])
                    sq = v[k] * v[k]
                    for level in cutlass.range_constexpr(5):
                        sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=16 >> level)
                    if lane == 0:
                        s_sq[r, warp % 2] = sq
            cute.arch.sync_threads()

            # ---------------------------------------- (6) the group's sum
            # through the cluster: every block pushes its partial sums to every
            # block, which adds them in rank order
            cute.arch.cluster_wait()
            rank = head % heads_per_group
            if tid < heads_per_group * rows:
                dst = tid // rows
                r = tid % rows
                _store_cluster(
                    cute.arch.map_dsmem_ptr(s_all.iterator + rank * rows + r, dst),
                    s_sq[r, 0] + s_sq[r, 1],
                )
            cute.arch.cluster_arrive(aligned=True)
            cute.arch.cluster_wait()

            # ---------------------------------------- (7) normalize, BF16 output
            if tid < 256:
                for k in cutlass.range_constexpr(out_rows):
                    r = out_row + 4 * k
                    total = Float32(0.0)
                    for src in cutlass.range_constexpr(heads_per_group):
                        total = total + s_all[src, r]
                    rstd = 1.0 / cute.math.sqrt(
                        total / float(heads_per_group * p) + eps
                    )
                    y[row0 + r, head * p + out_ch] = (v[k] * rstd * nw).to(BFloat16)

        @cute.jit
        def host_entrypoint(
            proj: cute.Tensor,
            conv_state: cute.Tensor,
            conv_w: cute.Tensor,
            conv_b: cute.Tensor,
            a: cute.Tensor,
            d: cute.Tensor,
            dt_bias: cute.Tensor,
            ssm: cute.Tensor,
            conv_rows: cute.Tensor,
            ssm_rows: cute.Tensor,
            num_accepted: cute.Tensor,
            norm_w: cute.Tensor,
            y: cute.Tensor,
            stream: CUstream,
        ):
            device_kernel(
                proj,
                conv_state,
                conv_w,
                conv_b,
                a,
                d,
                dt_bias,
                ssm,
                conv_rows,
                ssm_rows,
                num_accepted,
                norm_w,
                y,
            ).launch(
                grid=(num_heads, proj.shape[0] // rows, 1),
                block=(threads, 1, 1),
                cluster=(heads_per_group, 1, 1),
                # 256 threads: two blocks fit an SM (at most 128 registers).
                min_blocks_per_mp=2 if threads == 256 else 1,
                stream=stream,
                use_pdl=True,
            )

        return host_entrypoint

    def dispatch(  # type: ignore[override]
        self,
        *,
        num_heads: int,
        num_groups: int,
        block_len: int,
        threads: int,
        d_dtype: torch.dtype,
        dt_bias_dtype: torch.dtype,
        eps: float,
    ) -> CompileKey:
        return self.CompileKey(
            num_heads=num_heads,
            num_groups=num_groups,
            block_len=block_len,
            threads=threads,
            d_dtype=d_dtype,
            dt_bias_dtype=dt_bias_dtype,
            eps=eps,
        )

    def get_warmup_keys(
        self,
        *,
        num_heads: int,
        num_groups: int,
        block_len: int,
        d_dtype: torch.dtype,
        dt_bias_dtype: torch.dtype,
        eps: float,
    ) -> list[CompileKey]:
        """The keys of one mixer for blocks of `block_len` rows: both thread
        block sizes."""
        return self._trace_dispatch(self.dispatch)(
            num_heads=num_heads,
            num_groups=num_groups,
            block_len=block_len,
            threads=self.threads,
            d_dtype=d_dtype,
            dt_bias_dtype=dt_bias_dtype,
            eps=eps,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> tuple[Any, ...]:
        num_heads = compile_key.num_heads
        p, ns = _HEAD_DIM, _STATE_SIZE
        inner = num_heads * p
        conv_dim = inner + 2 * compile_key.num_groups * ns

        def per_head(dtype: Any) -> Any:
            return make_fake_tensor(dtype, (num_heads,), (1,))

        def table(cols: Any) -> Any:
            # A request's row in any strides (the SSM rows can be expanded).
            return make_fake_tensor(
                Int32, (cute.sym_int(), cols), (cute.sym_int(), cute.sym_int())
            )

        return (
            # proj: [z | xBC | dt] rows in any row stride
            make_fake_tensor(
                BFloat16,
                (cute.sym_int(), inner + conv_dim + num_heads),
                (cute.sym_int64(), 1),
            ),
            # conv_state: (blocks, tokens, channels) in any strides
            make_fake_tensor(
                BFloat16,
                (cute.sym_int(), cute.sym_int(), conv_dim),
                (cute.sym_int64(), cute.sym_int(), cute.sym_int()),
            ),
            # conv weights, read in 8-byte rows, and bias
            make_fake_tensor(
                BFloat16,
                (conv_dim, _CONV_WIDTH),
                (_CONV_WIDTH, 1),
                assumed_align=8,
            ),
            make_fake_tensor(BFloat16, (conv_dim,), (1,)),
            # A, D, dt_bias
            per_head(Float32),
            per_head(_DTYPES[compile_key.d_dtype]),
            per_head(_DTYPES[compile_key.dt_bias_dtype]),
            # ssm: (blocks, heads, head_dim, state_size), read in 16-byte chunks
            make_fake_tensor(
                Float32,
                (cute.sym_int(), num_heads, p, ns),
                (
                    cute.sym_int64(divisibility=4),
                    cute.sym_int(divisibility=4),
                    cute.sym_int(divisibility=4),
                    1,
                ),
                assumed_align=16,
            ),
            # conv_rows (column 0), ssm_rows, num_accepted
            table(cute.sym_int()),
            table(compile_key.block_len),
            make_fake_tensor(Int32, (cute.sym_int(),), (1,)),
            # norm weight, output
            make_fake_tensor(BFloat16, (inner,), (1,)),
            make_fake_tensor(BFloat16, (cute.sym_int(), inner), (cute.sym_int64(), 1)),
        )

    @kernel_launcher
    def __call__(
        self,
        *,
        projected_states: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_bias: torch.Tensor,
        A: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        output: torch.Tensor,
        num_groups: int,
        block_len: int,
        threads: int,
        ssm_state_indices: torch.Tensor | None = None,
    ) -> CuTeDSLLaunchSpec["SoloSpecFusedMambaKernel.CompileKey"]:
        """Write the output of the gated norm of `b = rows / block_len` draft
        blocks to `output`, one block for each request.

        Args:
            projected_states: bf16 `[b * block_len, z | xBC | dt]`, unit
                stride along the columns: the output of the input projection.
            conv_state: bf16 `[blocks, tokens, channels]` in any strides
                (`tokens >= 3`).
            conv_weights: bf16 `[channels, 4]`, contiguous.
            conv_bias: bf16 `[channels]`.
            A: float32 `[heads]`.
            D: bf16 or float32 `[heads]`.
            dt_bias: bf16 or float32 `[heads]`.
            ssm_state: float32 `[blocks, heads, 64, 128]`, 16-byte aligned,
                strides a multiple of 4.
            state_indices: int32 `[>= b, block_len]`: the state blocks of each
                request; the kernel reads the convolution window of column 0
                and the SSM state of column `max(num_accepted_tokens - 1, 0)`.
            num_accepted_tokens: int32 `[>= b]`.
            norm_weight: bf16 `[heads * 64]`.
            norm_eps: the epsilon of the norm.
            output: bf16 `[>= b * block_len, heads * 64]`, unit stride along
                the columns.
            num_groups: the groups of B, C and the norm.
            block_len: rows of a draft block (4, 8, 12 or 16).
            threads: 320 or 256 (`threads`).
            ssm_state_indices: when given, int32 `[>= b, block_len]` in any
                strides: the SSM state blocks in place of `state_indices`
                (same column); then only column 0 of `state_indices` is read.

        """
        # The compiled entry checks dtypes and fixed sizes, not these extents.
        rows = projected_states.shape[0]
        ssm_rows = state_indices if ssm_state_indices is None else ssm_state_indices
        num_reqs = rows // block_len
        if (
            rows % block_len
            or output.shape[0] < rows
            or min(len(state_indices), len(ssm_rows), len(num_accepted_tokens))
            < num_reqs
            or state_indices.shape[1] < 1
            or conv_state.shape[1] < _CONV_WIDTH - 1
        ):
            raise ValueError(
                f"SoloSpecFusedMambaKernel: {rows} rows in blocks of {block_len} "
                "need as many output rows, an index row and an accepted count "
                f"for each block and {_CONV_WIDTH - 1} window tokens"
            )
        compile_key = self.dispatch(
            num_heads=ssm_state.shape[1],
            num_groups=num_groups,
            block_len=block_len,
            threads=threads,
            d_dtype=D.dtype,
            dt_bias_dtype=dt_bias.dtype,
            eps=norm_eps,
        )
        launch_args = (
            projected_states,
            conv_state,
            conv_weights,
            conv_bias,
            A,
            D,
            dt_bias,
            ssm_state,
            state_indices,
            ssm_rows,
            num_accepted_tokens,
            norm_weight,
            output,
        )
        return compile_key, launch_args


SOLOSPEC_FUSED_MAMBA_KERNEL = SoloSpecFusedMambaKernel()
