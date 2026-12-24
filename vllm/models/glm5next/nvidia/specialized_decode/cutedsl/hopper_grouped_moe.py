# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 block-FP8 expert groups, including the shared expert."""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint64
from cutlass.cute.nvgpu import OperandMajorMode, warpgroup

from vllm.cute_utils import warp_scan_inclusive_i32
from vllm.models.common.ops.moe_tail_fusion.primitives import to_cute_dynamic_m

from ..shared_expert import GROUP, _group_scale, _round_bf16
from .host import expert_unit_capacity, fake, stream, tensor_maps, to_cute
from .primitives import (
    acquire_tensormap_asm,
    asm,
    copy_g2s,
    div_rn,
    load_words,
    pack_fp8,
    store_words,
    unpack_bf16,
    warp_max_abs,
)

HIDDEN, INTER = 4096, 512
UNIT = 32
TILE = 64
SPLIT_K = 4
GATE_UP_STAGE_GROUPS = 2
GRID_WAVES = 4
PLAN_THREADS = 256
MAX_TOKENS = 64


@asm()
def _load_weight(dst, descriptor, barrier, group, row, expert):
    code = "{ .reg .b64 p; createpolicy.fractional.L2::evict_first.b64 p,1.0; "
    code += "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier"
    code += "::complete_tx::bytes.L2::cache_hint [$0],[$1,{0,0,$3,$4,$5}],[$2],p; }"
    return code, "r,l,r,r,r,r", (dst, descriptor, barrier, group, row, expert)


@cute.jit
def _stage_weights(
    dst, desc, bar, group, row, expert, tile_bytes: cutlass.Constexpr[int],
    matrices: cutlass.Constexpr[int],
):  # fmt: skip
    cute.arch.mbarrier_arrive_and_expect_tx(bar, matrices * tile_bytes)
    for mat in cutlass.range_constexpr(matrices):
        _load_weight(
            dst + mat * tile_bytes, desc, bar, group, (row + mat * INTER) // 8, expert
        )


@cute.jit
def _quantize_row(x, q, scale, tid, cols: cutlass.Constexpr[int], ue8m0):
    lane = tid % 32
    for group in cutlass.range(tid // 32, cols // GROUP, 4, unroll=1):
        col = group * GROUP + lane * 4
        words = load_words(x + col, count=2, mutable=True)
        vals = unpack_bf16(words[0]) + unpack_bf16(words[1])
        largest = Float32(0)
        for v in vals:
            largest = cute.arch.fmax(largest, abs(v))
        s, inv = _group_scale(warp_max_abs(largest), ue8m0)
        store_words(q + col, (pack_fp8(tuple(v * inv for v in vals)),))
        if lane == 0:
            cute.arch.store((scale + group).llvm_ptr, s)


class _GroupedMoe:
    # if multiple tokens choose same expert, we can make these tokens together,
    # calculating them in one batch

    def __init__(self, experts, top_k, limit, routed_ue8m0, shared_ue8m0, sms):
        self.experts, self.top_k, self.limit = experts, top_k, limit
        self.routed_ue8m0, self.shared_ue8m0 = routed_ue8m0, shared_ue8m0
        self.dual_input = routed_ue8m0 != shared_ue8m0
        self.max_units = expert_unit_capacity(experts, top_k, MAX_TOKENS, UNIT)
        self.grid = sms * GRID_WAVES

    @cute.kernel
    def plan(self, x, ids, route_order, jobs, q, qs):
        # generate task list and quantize input to fp8
        tid, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        tokens = x.shape[0]
        cute.arch.griddepcontrol_wait()
        if bx == 0:
            self.group(ids, route_order, jobs, tokens, tid)
        elif tid < 128:
            token = bx - 1
            for shared in cutlass.range_constexpr(1 + int(self.dual_input)):
                row = token + shared * tokens
                _quantize_row(
                    x.iterator + token * HIDDEN,
                    q.iterator + row * HIDDEN,
                    qs.iterator + row * (HIDDEN // GROUP),
                    tid,
                    HIDDEN,
                    self.shared_ue8m0 if shared else self.routed_ue8m0,
                )

    @cute.jit
    def group(self, ids, route_order, jobs, tokens, tid):
        # note: one bit per token in each expert's mask.
        smem = cutlass.memory.SmemAllocator()
        masks = smem.allocate_tensor(Uint64, cute.make_layout(self.experts))
        starts = smem.allocate_tensor(Int32, cute.make_layout(self.experts))
        routes = tokens * self.top_k
        for i in cutlass.range(tid, self.experts, PLAN_THREADS, unroll=1):
            masks[i] = Uint64(0)
        cute.arch.sync_threads()
        for route in cutlass.range(tid, routes, PLAN_THREADS, unroll=1):
            token, slot = route // self.top_k, route % self.top_k
            expert = ids[token, slot]
            route_order[token, slot] = route if expert >= 0 else Int32(-1)
            if expert >= 0:
                cute.arch.atomic_or(masks.iterator + expert, Uint64(1) << token)
        cute.arch.sync_threads()
        shared_units = cute.ceil_div(tokens, UNIT)
        if tid < 32:
            per_lane = cute.ceil_div(self.experts, 32)
            counts = cute.make_rmem_tensor((per_lane,), Int32)
            count = Int32(0)
            for j in cutlass.range_constexpr(per_lane):
                e = tid * per_lane + j
                n = Int32(0)
                if e < self.experts:
                    n = Int32(cute.arch.popc(masks[e]))
                counts[j] = n
                count += cute.ceil_div(n, UNIT)
            end = warp_scan_inclusive_i32(count, tid)
            start = end - count + shared_units
            for j in cutlass.range_constexpr(per_lane):
                e = tid * per_lane + j
                if e < self.experts:
                    starts[e] = start
                    for u in cutlass.range(cute.ceil_div(counts[j], UNIT), unroll=1):
                        size = cutlass.min(counts[j] - u * UNIT, UNIT)
                        jobs[1 + start + u] = e * (UNIT + 1) + size
                    start += cute.ceil_div(counts[j], UNIT)
            if tid == 31:
                jobs[0] = end + shared_units
        if tid < shared_units:
            jobs[1 + tid] = self.experts * (UNIT + 1) + cutlass.min(
                tokens - tid * UNIT, UNIT
            )
        if tid < tokens:
            jobs[1 + self.max_units + tid] = routes + tid
        cute.arch.sync_threads()
        for route in cutlass.range(tid, routes, PLAN_THREADS, unroll=1):
            token, slot = route // self.top_k, route % self.top_k
            e = ids[token, slot]
            if e >= 0:
                mask = masks[e] & ((Uint64(1) << token) - Uint64(1))
                rank = Int32(cute.arch.popc(mask))
                jobs[1 + self.max_units + starts[e] * UNIT + rank] = route

    @cute.kernel
    def quant_hidden(self, hidden, route_order, q, qs, tokens: Int32):
        # merge 4 partial sums, clamped SwiGLU and quantize
        tid, _, _ = cute.arch.thread_idx()
        route, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        shared = route >= tokens * self.top_k
        valid = shared
        if not shared:
            valid = route_order[route // self.top_k, route % self.top_k] >= 0
        if valid:
            lane, group = tid % 32, tid // 32
            limit = Float32(self.limit)
            vals = cute.make_rmem_tensor((4,), Float32)
            largest = Float32(0)
            for i in cutlass.range_constexpr(4):
                col = tid * 4 + i
                gate, up = Float32(0), Float32(0)
                for k in cutlass.range_constexpr(SPLIT_K):
                    gate += hidden[route, k * 2 * INTER + col]
                    up += hidden[route, k * 2 * INTER + INTER + col]
                gate = _round_bf16(cute.arch.fmin(_round_bf16(gate), limit))
                up = cute.arch.fmax(-limit, cute.arch.fmin(_round_bf16(up), limit))
                silu = _round_bf16(
                    div_rn(gate, Float32(1) + cute.math.exp(-gate, fastmath=False))
                )
                val = _round_bf16(silu * up)
                vals[i] = val
                largest = cute.arch.fmax(largest, abs(val))
            amax = warp_max_abs(largest)
            scale, inv = _group_scale(amax, self.routed_ue8m0)
            if cutlass.const_expr(self.dual_input) and shared:
                scale, inv = _group_scale(amax, self.shared_ue8m0)
            store_words(
                q.iterator + route * INTER + tid * 4,
                (pack_fp8(tuple(vals[i] * inv for i in range(4))),),
            )
            if lane == 0:
                qs[route, group] = scale

    @cute.jit
    def input_row(self, route, tokens, gate_up: cutlass.Constexpr[bool]):
        row = route
        if cutlass.const_expr(gate_up):
            if route < tokens * self.top_k:
                row = route // self.top_k
            else:
                row = route - tokens * self.top_k
                if cutlass.const_expr(self.dual_input):
                    row += tokens
        return row

    @cute.kernel
    def project(
        self, maps, s, shared_s, q, qs, jobs, out, tokens: Int32,
        mma8: cute.TiledMma, mma32: cute.TiledMma, gate_up: cutlass.Constexpr[bool],
    ):  # fmt: skip
        # TMA to move weights async, WGMMA to calculate
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        grid, _, _ = cute.arch.grid_dim()
        if cutlass.const_expr(gate_up):
            cols, rows, matrices, map_index = HIDDEN, INTER, 2, 0
            split = SPLIT_K
        else:
            cols, rows, matrices, map_index = INTER, HIDDEN, 1, 1
            split = 1
        chunk = cols // split
        groups, tiles = chunk // GROUP, rows // TILE
        tiles_per_unit = tiles * split
        # double-buffer gate/up weights while keeping the input tile resident.
        stage_groups = GATE_UP_STAGE_GROUPS if gate_up else groups
        stages = 2 if gate_up else 1
        steps = groups // stage_groups
        weight_bytes = TILE * GROUP * stage_groups
        smem = cutlass.memory.SmemAllocator()
        a = smem.allocate_array(
            Uint8, stages * matrices * weight_bytes, byte_alignment=1024
        )
        b = smem.allocate_array(Uint8, UNIT * chunk, byte_alignment=1024)
        bars = smem.allocate_array(Int64, stages, byte_alignment=8)
        if tid == 0:
            for slot in cutlass.range_constexpr(stages):
                cute.arch.mbarrier_init(bars + slot, 1)
            cute.arch.mbarrier_init_fence()
            acquire_tensormap_asm(maps.iterator + map_index * 128)
            acquire_tensormap_asm(maps.iterator + (2 + map_index) * 128)
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_wait()
        for job in cutlass.range(cta, jobs[0] * tiles_per_unit, grid, unroll=1):
            unit = job // tiles_per_unit
            tile = job // split % tiles
            slice_id = job % split
            k_base = slice_id * groups
            info = jobs[1 + unit]
            expert, size = info // (UNIT + 1), info % (UNIT + 1)
            is_shared = expert == self.experts
            desc = maps.iterator + (map_index + (2 if is_shared else 0)) * 128
            picks = cute.make_tensor(
                jobs.iterator + 1 + self.max_units + unit * UNIT, cute.make_layout(UNIT)
            )
            weight_expert = Int32(0) if is_shared else expert
            if tid == 0:
                for slot in cutlass.range_constexpr(stages):
                    _stage_weights(
                        a + slot * matrices * weight_bytes, desc, bars + slot,
                        k_base + slot * stage_groups, tile * TILE,
                        weight_expert, weight_bytes, matrices,
                    )  # fmt: skip
            # each persistent job advances all its mbarriers equally.
            phase = (job // grid) * (steps // stages)
            args = (
                a, b, bars, desc, picks, size, expert, s, shared_s, q, qs, out,
                tokens, tile, slice_id, phase,
            )  # fmt: skip
            if size <= 8:
                self.project_unit(*args, mma8, 8, gate_up, chunk, stage_groups)
            else:
                self.project_unit(*args, mma32, UNIT, gate_up, chunk, stage_groups)

    @cute.jit
    def project_unit(
        self, a, b, bars, desc, picks, size, expert, s, shared_s, q, qs, out, tokens,
        tile, slice_id, phase, mma, width: cutlass.Constexpr[int],
        gate_up: cutlass.Constexpr[bool],
        chunk: cutlass.Constexpr[int], stage_groups: cutlass.Constexpr[int],
    ):  # fmt: skip
        tid, _, _ = cute.arch.thread_idx()
        wg = cute.arch.make_warp_uniform(tid // 128)
        cols = HIDDEN if gate_up else INTER
        groups = chunk // GROUP
        k_base = slice_id * groups
        stage_k = GROUP * stage_groups
        weight_bytes = TILE * stage_k
        stages = 2 if gate_up else 1
        steps = groups // stage_groups
        swizzle = cute.make_swizzle(3, 4, 3)
        a_layout = cute.make_layout(
            ((8, TILE // 8), (GROUP, stage_groups)),
            stride=((GROUP, 8 * stage_k), (1, 8 * GROUP)),
        )
        b_layout = cute.make_layout(
            (width, (GROUP, groups)), stride=(GROUP, (1, width * GROUP))
        )
        partition = mma.get_slice(0)
        coords = mma.get_slice(tid % 128).partition_C(
            cute.make_identity_tensor((TILE, width))
        )
        elems = cute.size(coords)
        is_shared = expert == self.experts
        if wg == 0:
            for i in cutlass.range_constexpr(width * chunk // (128 * 16)):
                off = (tid + i * 128) * 16
                slot = off // GROUP % width
                route = picks[slot if slot < size else 0]
                index = self.input_row(route, tokens, gate_up)
                dst = b + (off ^ ((off >> 3) & 0x70))
                src = slice_id * chunk + off // (width * GROUP) * GROUP + off % GROUP
                copy_g2s(dst, q.iterator + index * cols + src)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        cute.arch.fence_proxy("async.shared", space="cta")
        sb = cute.make_tensor(
            cute.recast_ptr(b, swizzle, cutlass.Float8E4M3FN), b_layout
        )
        frag_b = mma.make_fragment_B(partition.partition_B(sb))
        row_start = tile * TILE + wg * INTER
        row_group = row_start // GROUP
        scale_base = shared_s.iterator + row_group * (cols // GROUP)
        if not is_shared:
            scale_base = s.iterator + (expert * s.shape[1] + row_group) * (
                cols // GROUP
            )
        route_ids = cute.make_rmem_tensor((elems,), Int32)
        input_rows = cute.make_rmem_tensor((elems,), Int32)
        for i in cutlass.range_constexpr(elems):
            slot = coords[i][1]
            route = picks[slot] if slot < size else Int32(-1)
            route_ids[i] = route
            input_rows[i] = self.input_row(
                route if route >= 0 else picks[0], tokens, gate_up
            )
        total = cute.make_rmem_tensor((elems,), Float32)
        total.fill(0)
        for step in cutlass.range(steps, unroll=1):
            slot = step % stages
            slot_a = a
            if cutlass.const_expr(gate_up):
                slot_a += slot * 2 * weight_bytes
            cute.arch.mbarrier_wait(bars + slot, (phase + step // stages) % 2)
            sa = cute.make_tensor(
                cute.recast_ptr(
                    slot_a + wg * weight_bytes, swizzle, cutlass.Float8E4M3FN
                ),
                a_layout,
            )
            frag_a = mma.make_fragment_A(partition.partition_A(sa))
            for g in cutlass.range_constexpr(stage_groups):
                kg = step * stage_groups + g
                acc = cute.make_rmem_tensor(coords.shape, Float32)
                acc.fill(0)
                warpgroup.fence()
                for k in cutlass.range_constexpr(GROUP // 32):
                    mma.set(warpgroup.Field.ACCUMULATE, k != 0)
                    a_k = g * (GROUP // 32) + k
                    b_k = kg * (GROUP // 32) + k
                    cute.gemm(
                        mma, acc, frag_a[None, None, a_k], frag_b[None, None, b_k], acc
                    )
                warpgroup.commit_group()
                warpgroup.wait_group(0)
                wscale = cute.arch.load((scale_base + k_base + kg).llvm_ptr, Float32)
                for i in cutlass.range_constexpr(elems):
                    total[i] += acc[i] * (wscale * qs[input_rows[i], k_base + kg])
            if cutlass.const_expr(gate_up) and step + stages < steps:
                # Both warpgroups must finish consuming this slot before
                # the next TMA transfer overwrites it.
                cute.arch.sync_threads()
                if tid == 0:
                    _stage_weights(
                        slot_a, desc, bars + slot,
                        k_base + (step + stages) * stage_groups,
                        tile * TILE, Int32(0) if is_shared else expert,
                        weight_bytes, 2,
                    )  # fmt: skip
        for i in cutlass.range_constexpr(elems):
            route = route_ids[i]
            if route >= 0:
                row = row_start + coords[i][0]
                if cutlass.const_expr(gate_up):
                    out[route, slice_id * 2 * INTER + row] = total[i]
                else:
                    out[route, row] = BFloat16(total[i])
        cute.arch.sync_threads()

    @cute.jit
    def __call__(
        self, x, ids, route_order, jobs, maps, s13, s2, ss13, ss2,
        q1, qs1, hidden, q2, qs2, out, st: cuda.CUstream,
    ):  # fmt: skip
        m = x.shape[0]
        grid = self.grid // 2 if m <= 2 else self.grid
        mma8, mma32 = (
            cute.make_tiled_mma(
                warpgroup.MmaF8Op(
                    cutlass.Float8E4M3FN,
                    cutlass.Float8E4M3FN,
                    Float32,
                    (TILE, width, 32),
                    warpgroup.OperandSource.SMEM,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                )
            )
            for width in (8, UNIT)
        )
        self.plan(x, ids, route_order, jobs, q1, qs1).launch(
            grid=(m + 1, 1, 1), block=(PLAN_THREADS, 1, 1), stream=st, use_pdl=True
        )
        self.project(
            maps, s13, ss13, q1, qs1, jobs, hidden, m, mma8, mma32, True
        ).launch(grid=(grid, 1, 1), block=(256, 1, 1), stream=st, use_pdl=True)
        self.quant_hidden(hidden, route_order, q2, qs2, m).launch(
            grid=(m * (self.top_k + 1), 1, 1),
            block=(128, 1, 1),
            stream=st,
            use_pdl=True,
        )
        self.project(maps, s2, ss2, q2, qs2, jobs, out, m, mma8, mma32, False).launch(
            grid=(grid, 1, 1), block=(128, 1, 1), stream=st, use_pdl=True
        )


def _weight_map(weight):
    n, k = weight.shape[-2:]
    groups = k // GROUP
    stage_groups = GATE_UP_STAGE_GROUPS if k == HIDDEN else groups
    # the two inner TMA modes keep eight rows of each K group together in smem.
    return (
        weight.data_ptr(),
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
        (GROUP, 8, groups, n // 8, weight.numel() // (n * k)),
        (k, GROUP, 8 * k, k * n),
        (GROUP, 8, stage_groups, TILE // 8, 1),
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
    )


@cache
def _compile(device, experts, top_k, limit, ue8m0, shared_ue8m0):
    with torch.accelerator.device_index(device.index):
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        kernel = _GroupedMoe(experts, top_k, limit, ue8m0, shared_ue8m0, sms)

        def dynamic(cols, dtype):
            return fake((cute.sym_int32(), cols), dtype=dtype)

        args = (
            dynamic(HIDDEN, cutlass.BFloat16),
            dynamic(top_k, cutlass.Int32),
            dynamic(top_k, cutlass.Int32),
            fake((1 + kernel.max_units * (UNIT + 1),), dtype=torch.int32),
            fake((4 * 128,), dtype=torch.uint8),
            fake((experts, 2 * INTER // GROUP, HIDDEN // GROUP), dtype=torch.float32),
            fake((experts, HIDDEN // GROUP, INTER // GROUP), dtype=torch.float32),
            fake((2 * INTER // GROUP, HIDDEN // GROUP), dtype=torch.float32),
            fake((HIDDEN // GROUP, INTER // GROUP), dtype=torch.float32),
            dynamic(HIDDEN, cutlass.Uint8),
            dynamic(HIDDEN // GROUP, cutlass.Float32),
            dynamic(SPLIT_K * 2 * INTER, cutlass.Float32),
            dynamic(INTER, cutlass.Uint8),
            dynamic(INTER // GROUP, cutlass.Float32),
            dynamic(HIDDEN, cutlass.BFloat16),
        )
        compiled = cute.compile(kernel, *args, cuda.CUstream(0))
    return compiled, kernel.max_units


class GroupedExperts:
    """Return the routed rows and shared output for the fused decode boundary."""

    def __init__(self, routed, shared, top_k, limit, ue8m0, shared_small, shared_large):
        w13, s13, w2, s2 = routed
        sw13, ss13, sw2, ss2 = shared
        self.weights = (w13, w2, sw13, sw2)
        self.scales = (s13, s2, ss13, ss2)
        self.maps = tensor_maps([_weight_map(w) for w in self.weights], w13.device)
        self.ue8m0 = ue8m0
        self.shared_modes = (shared_small, shared_large)
        self.kernels = tuple(
            _compile(w13.device, w13.shape[0], top_k, limit, ue8m0, mode)
            for mode in self.shared_modes
        )

    def __call__(self, x, ids):
        m, routes = x.size(0), ids.numel()
        rows = m + routes
        mode = self.shared_modes[m >= 32]
        compiled, capacity = self.kernels[m >= 32]
        inputs = m * (1 + (self.ue8m0 != mode))
        route_order = torch.empty_like(ids)
        jobs = ids.new_empty((1 + capacity * (UNIT + 1),))
        q1 = x.new_empty((inputs, HIDDEN), dtype=torch.uint8)
        qs1 = x.new_empty((inputs, HIDDEN // GROUP), dtype=torch.float32)
        h = x.new_empty((rows, SPLIT_K * 2 * INTER), dtype=torch.float32)
        q2 = x.new_empty((rows, INTER), dtype=torch.uint8)
        qs2 = x.new_empty((rows, INTER // GROUP), dtype=torch.float32)
        y = x.new_empty((rows, HIDDEN))
        compiled(
            *(to_cute_dynamic_m(t, mode=0) for t in (x, ids, route_order)),
            *(to_cute(t) for t in (jobs, self.maps, *self.scales)),
            *(to_cute_dynamic_m(t, mode=0) for t in (q1, qs1, h, q2, qs2, y)),
            stream(x.device),
        )
        return y[:routes], route_order, y[routes:]
