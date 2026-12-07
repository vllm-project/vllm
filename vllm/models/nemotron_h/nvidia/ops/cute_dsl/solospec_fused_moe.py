# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MoE layer of a SoloSpec draft block in two launches, for shared expert
routing: every row of a block uses the block's `top_k` routed experts, each row
with its own weight, and the layer's shared expert. The kernels return the
routed and the shared sum as two outputs and leave the routed scale to the
caller.

The layer has hidden size H, routed experts of width W and one shared expert of
width 2 W, ReLU^2 without a gate projection. The comments name the shape
(2688, 6, 1856). The kernels read the layer's Marlin NVFP4 weights in place:

- weight int32 `[E][K/16][2N]`: 512 contiguous bytes for each (k-tile kt, n-tile
  nt of 64 columns). Lane L of a warp owns int4 number L. Its int j holds the
  16 x 16 block of columns 16 j + {g, g + 8} (g = L / 4) and rows k = 16 kt +
  2 t + {0, 1, 8, 9} (t = L % 4) as nibbles {0: (g, 2t), 4: (g, 2t+1), 1: (g,
  2t+8), 5: (g, 2t+9), 2: (g+8, 2t), 6: (g+8, 2t+1), 3: (g+8, 2t+8), 7: (g+8,
  2t+9)}.
- scales fp8 S0E5M3 `[E][K/16][N]`: 64 bytes for each (group kt, n-tile nt).
  Bytes 8 g .. 8 g + 7 are the scales of columns g + {0, 16, 8, 24, 32, 48,
  40, 56}.
- global scale fp32 `[E]` (routed) or `[1]` (shared).

Arithmetic:

- up: for each (block, item = 64 output features of a routed slot or of the
  shared expert) 8 chains c = 0..7. Chain c holds the k-tiles {c, c + 8, ..,
  c + 160} in k order, each by mma.sync m16n8k16 (bf16 A = the dequantized
  weight x scale, B = activations, fp32 accumulator). V = ((c0 + c1) + ..) +
  c7, act = bf16(r * r), r = max(V * global, 0).
- down: for each (block, 64 output columns, part p) the 116 k-tiles in S
  splits of 116 / S, each over 8 / S interleaved chains. V_s is the sum of the
  chains of split s in order, P_{p,s} = V_s * mult (routed parts p < 6: mult =
  w * global of the expert; parts 6, 7, the two K halves of the shared expert:
  its global). The routed output is the bf16 of the fp32 sum of P over the
  routed (p, s) in order, the shared output the same over the shared (p, s).
  Blocks of up to 8 rows: S = 1; of 9 to 16 rows: S = 2.

Schedule: each launch is a static stream-K over chains. The chain list is cut
into one contiguous range for each CTA (one CTA for each SM), one chain for
each warp at a time. Chain partials (fp32) go to scratch. A CTA owns every
item fully inside its range. An item that spans CTAs is owned by the last of
its CTAs to arrive (release / acquire counter, which the owner resets). The
owner sums the 8 partials in chain order and applies the epilogue. No CTA waits
for another CTA: the up -> down dependency is the kernel boundary (PDL: the
down kernel waits between its weight prologue and its first activation load).
Every sum has a fixed order, so the result does not depend on timing.
"""

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_tensor
from cutlass.cutlass_dsl import T, dsl_user_op

from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
)

# Chains of an item, in both launches.
_CHAINS = 8
# Items that overlap the chain range of one CTA. `max_num_blocks` keeps the
# chains of a CTA at most _CHAINS * (_MAX_ITEMS - 2).
_MAX_ITEMS = 64
# Warps of a CTA of the up and of the down launch.
_UP_WARPS = 16
_DOWN_WARPS = 18


def _block_chains(hidden: int, top_k: int, width: int) -> tuple[int, int]:
    """The chains of one draft block in the up and in the down launch."""
    return _CHAINS * (top_k + 2) * width // 64, _CHAINS * (top_k + 2) * hidden // 64


def max_num_blocks(hidden: int, top_k: int, width: int, grid: int) -> int:
    """The draft blocks that a launch on `grid` CTAs holds: each launch cuts
    its chains into one range for each CTA, of at most `_MAX_ITEMS - 2` whole
    items."""
    return _CHAINS * (_MAX_ITEMS - 2) * grid // max(_block_chains(hidden, top_k, width))


def scratch_sizes(
    hidden: int, top_k: int, width: int, block_len: int
) -> tuple[tuple[torch.dtype, int], ...]:
    """The dtype and the elements for each draft block of the `scratch`
    buffers of `SoloSpecFusedMoEKernel.__call__`, in its order."""
    groups = (block_len + 7) // 8
    rows = 8 * groups
    up_chains, down_chains = _block_chains(hidden, top_k, width)
    return (
        # The activations between the up and the down launch.
        (torch.bfloat16, (top_k + 2) * width * rows),
        # The partial sums of the chains of the up and of the down launch.
        (torch.float32, up_chains * 512 * groups),
        (torch.float32, down_chains * 512 * groups),
        # The partial sums of the parts of the down launch.
        (torch.float32, down_chains // _CHAINS * groups * rows * 64),
        # Counters, which each launch leaves at zero.
        (torch.int32, (up_chains + down_chains) // _CHAINS + hidden // 64),
    )


@dsl_user_op
def _load(addr: Int64, op: str, words: int, *, loc=None, ip=None) -> list[Uint32]:
    """`words` 32-bit words at `addr` by `ld.global<op>`, in program order."""
    regs = ", ".join(f"${i}" for i in range(words))
    if words > 1:
        op, regs = f"{op}.v{words}", f"{{{regs}}}"
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * words) if words > 1 else T.i32(),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        f"ld.global{op}.u32 {regs}, [${words}];",
        "=r," * words + "l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    if words == 1:
        return [Uint32(out)]
    return [
        Uint32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip))
        for i in range(words)
    ]


@dsl_user_op
def _load_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """An fp32 value that another CTA wrote in this kernel (through L2)."""
    out = llvm.inline_asm(
        T.f32(),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.f32 $0, [$1];",
        "=f,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(out)


@dsl_user_op
def _store_f32x4(addr: Int64, values: list, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in values],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mul_bcast(a: Uint32, s: Uint32, high: bool, *, loc=None, ip=None) -> Uint32:
    """bf16x2 a times the low (or high) bf16 of s in both halves."""
    out = llvm.inline_asm(
        T.i32(),
        [a.ir_value(loc=loc, ip=ip), s.ir_value(loc=loc, ip=ip)],
        # ptxas folds the broadcast into the multiply's operand.
        "{\n.reg .b16 lo, hi;\n.reg .b32 t;\nmov.b32 {lo, hi}, $2;\n"
        f"mov.b32 t, {{{'hi, hi' if high else 'lo, lo'}}};\nmul.bf16x2 $0, $1, t;\n}}",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Uint32(out)


@dsl_user_op
def _mma(acc: list, a: list, b: list, *, loc=None, ip=None) -> list[Float32]:
    """The sum acc + A B by mma.sync m16n8k16, bf16 A and B, fp32 accumulator."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [v.ir_value(loc=loc, ip=ip) for v in (*a, *b, *acc)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, "
        "{$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(4)
    ]


def _ktile(wq: list, sq: list, xq: list, acc: list, groups: int) -> list:
    """The accumulators acc plus one k-tile of one lane: 64 columns (4 x 16)
    for `groups` groups of 8 rows; acc[(cg * 4 + j) * 4 + i] is the mma
    accumulator i of column block j and row group cg.

    The weight nibbles become bf16 e2m1 x 2^-126 exactly as Marlin's dequant
    does: (nibble x 0x1040) & 0x81C0 per 16-bit half puts the sign at bit 15
    and e e m at bits 8..6. The scale bytes become bf16 (b + 7 (b & 0x80)) << 4
    (bytes 0, 2 in the low word, 1, 3 in the high one)."""
    # The scales of the column blocks j = 0..3: bytes (0, 2), (1, 3) of each word.
    scales = [
        ((q & 0x00FF00FF) + (q & 0x00800080) * 7) << 4
        for word in sq
        for q in (word, word >> 8)
    ]
    acc = list(acc)
    for j in range(4):
        q = wq[j]
        qb = q >> 8
        n04 = ((q & 0x000F000F) * 0x1040) & 0x81C081C0
        n15 = ((q & 0x00F000F0) * 0x104) & 0x81C081C0
        n26 = ((qb & 0x000F000F) * 0x1040) & 0x81C081C0
        n37 = ((qb & 0x00F000F0) * 0x104) & 0x81C081C0
        s = scales[j]
        a = [
            _mul_bcast(n04, s, False),
            _mul_bcast(n26, s, True),
            _mul_bcast(n15, s, False),
            _mul_bcast(n37, s, True),
        ]
        for cg in range(groups):
            k = (cg * 4 + j) * 4
            acc[k : k + 4] = _mma(acc[k : k + 4], a, xq[cg])
    return acc


class SoloSpecFusedMoEKernel(VllmCuTeDSLJitKernel["SoloSpecFusedMoEKernel.CompileKey"]):
    """The up and the down launch of a SoloSpec draft MoE layer; `__call__` has
    the arguments."""

    @dataclass(frozen=True)
    class CompileKey:
        hidden: int
        top_k: int
        width: int
        # Groups of 8 rows of a block: 1 for up to 8 rows, 2 for 9 to 16.
        groups: int

    @staticmethod
    def kernel(compile_key: CompileKey) -> Any:
        hidden, top_k = compile_key.hidden, compile_key.top_k
        width, groups = compile_key.width, compile_key.groups
        if hidden % (16 * _CHAINS) or width % 64 or top_k + 2 != 8 or groups > 2:
            raise ValueError(f"SoloSpecFusedMoEKernel cannot hold {compile_key}")
        rows_padded = 8 * groups
        part_floats = 512 * groups  # chain partial: 32 lanes x 16 groups floats
        up_tiles = hidden // 16 // _CHAINS  # 21 k-tiles of an up chain
        up_ntiles = width // 64  # 29 n-tiles of a routed up product
        up_routed = top_k * up_ntiles  # 174 routed up items of a block
        up_items = up_routed + 2 * up_ntiles  # and 58 shared: 232
        down_ktiles = width // 16  # 116 k-tiles of a down part
        down_ntiles = hidden // 64  # 42 n-tiles of a down product
        parts = top_k + 2  # 6 routed slots, 2 K halves of the shared expert
        act_ktiles = parts * down_ktiles  # k-tiles of an activation row
        splits = groups  # K splits of a down part
        split_chains = _CHAINS // splits
        split_ktiles = down_ktiles // splits
        down_long = -(-split_ktiles // split_chains)  # tiles of the long chains
        # Register ring depths (k-tiles in flight for each warp).
        up_depth = 8 if groups == 1 else 4
        down_depth = 6 if groups == 1 else 3
        # Byte strides of a k-tile row of each weight and scale matrix, and of
        # an expert.
        w13_kt, s13_kt = 8 * width, width
        wsu_kt, ssu_kt = 16 * width, 2 * width
        w2_kt, s2_kt = 8 * hidden, hidden
        w13_e, s13_e = hidden // 16 * w13_kt, hidden // 16 * s13_kt
        w2_e, s2_e = down_ktiles * w2_kt, down_ktiles * s2_kt
        up_threads, down_threads = 32 * _UP_WARPS, 32 * _DOWN_WARPS

        # Byte strides of the k-tiles of a chain (weights, scales) by its kind.
        steps = {
            "routed": (_CHAINS * w13_kt, _CHAINS * s13_kt),
            "shared": (_CHAINS * wsu_kt, _CHAINS * ssu_kt),
            "down": (split_chains * w2_kt, split_chains * s2_kt),
        }

        def chain(dst, w, s, xs, kind: str, tiles: int = up_tiles) -> None:
            """Store at dst a lane's partial (16 groups floats) of a chain of
            `tiles` k-tiles of the routed or shared up product or of the down
            product: tile i at w + i w_step, s + i s_step and xs[cg] + i x_step
            bytes. A register ring holds `depth` tiles. The weights of the first
            ones are loaded before griddepcontrol.wait, which the activations
            follow (a routed up chain waited before it read its expert)."""
            (w_step, s_step), down = steps[kind], kind == "down"
            depth = down_depth if down else up_depth
            x_step = split_chains * rows_padded * 32 if down else 256

            def weights(i: int) -> tuple[list, list]:
                return (
                    _load(w + i * w_step, ".nc.L1::no_allocate", 4),
                    _load(s + i * s_step, ".nc.L1::no_allocate", 2),
                )

            def activations(i: int) -> list:
                if down:
                    return [_load(x + i * x_step, ".cg", 2) for x in xs]
                return [
                    _load(x + i * x_step, ".nc", 1)
                    + _load(x + i * x_step + 16, ".nc", 1)
                    for x in xs
                ]

            ring = [weights(i) for i in range(depth)]
            if kind != "routed":
                cute.arch.griddepcontrol_wait()
            x_ring = [activations(i) for i in range(depth)]
            acc = [Float32(0.0)] * (16 * groups)
            for i in range(tiles):
                slot = i % depth
                acc = _ktile(*ring[slot], x_ring[slot], acc, groups)
                if i + depth < tiles:
                    ring[slot] = weights(i + depth)
                    x_ring[slot] = activations(i + depth)
            for i in range(4 * groups):
                _store_f32x4(dst + 16 * i, acc[4 * i : 4 * i + 4])

        def slot_position(e: Int32) -> tuple[Int32, Int32]:
            """Column n (0..63) and block row m of element e of an item's
            partial (lane * 16 groups + (cg * 4 + j) * 4 + i)."""
            lane = e // (16 * groups)
            idx = e - lane * (16 * groups)
            cg, j, i = idx >> 4, (idx >> 2) & 3, idx & 3
            n = 16 * j + (lane >> 2) + ((i >> 1) << 3)
            m = cg * 8 + 2 * (lane & 3) + (i & 1)
            return n, m

        def expert(ids: cute.Tensor, blk: Int32, rows: Int32, slot, ne: Int32):
            # An id outside [0, ne) never reads out of bounds.
            e = ids[blk * rows, slot]
            return cutlass.max(cutlass.min(e, ne - 1), 0)

        @cute.jit
        def own_items(
            k0: Int32,
            k1: Int32,
            nchains: Int32,
            cnt: cute.Tensor,
            base: Int32,
            s_own: cute.Tensor,
            s_n: cute.Tensor,
            threads: cutlass.Constexpr[int],
        ) -> Int32:
            """Collect in s_own the items (8 consecutive chains) of the chain
            range [k0, k1) that this CTA owns, and return their count. An item
            that spans CTAs is owned by the last of its CTAs to arrive, on the
            counter cnt[base + item]; a CTA without chains inside an item
            arrives too."""
            tid, _, _ = cute.arch.thread_idx()
            grid, _, _ = cute.arch.grid_dim()
            i0, i1 = k0 >> 3, (k1 - 1) >> 3
            if tid == 0:
                s_n[0] = 0
            # Also orders the CTA's chain partials before the releases below.
            cute.arch.sync_threads()
            for q in range(tid, i1 - i0 + 1, threads):
                it = i0 + q
                a = it * _CHAINS
                b = a + _CHAINS
                own = Boolean(True)
                if a < k0 or b > k1:
                    # The CTAs of the item's first and last chain, and those
                    # between them, arrive.
                    first = ((a + 1) * grid - 1) // nchains
                    last = (b * grid - 1) // nchains
                    old = cute.arch.atomic_add(
                        cnt.iterator + (base + it), Int32(1), sem="acq_rel", scope="gpu"
                    )
                    own = old == last - first
                    if own:
                        cnt[base + it] = 0
                if own:
                    s_own[cute.arch.atomic_add(s_n.iterator, Int32(1))] = it
            cute.arch.sync_threads()
            return s_n[0]

        @cute.kernel
        def up_kernel(
            x: cute.Tensor,
            ids: cute.Tensor,
            w13: cute.Tensor,
            s13: cute.Tensor,
            g13: cute.Tensor,
            wsu: cute.Tensor,
            ssu: cute.Tensor,
            gsu: cute.Tensor,
            act: cute.Tensor,
            pu: cute.Tensor,
            cnt: cute.Tensor,
            rows: Int32,
            nb: Int32,
        ):
            tid, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            grid, _, _ = cute.arch.grid_dim()
            lane, warp = tid % 32, tid // 32
            g, t = lane >> 2, lane & 3
            smem = cutlass.utils.SmemAllocator()
            s_own = smem.allocate_tensor(Int32, cute.make_layout(_MAX_ITEMS))
            s_n = smem.allocate_tensor(Int32, cute.make_layout(1))
            # The down kernel may launch now. It reads ids, which come from
            # the kernels before this one, before its own griddepcontrol.wait,
            # which only waits for this kernel. So warp 0 waits for them, then
            # triggers for the CTA.
            if warp == 0:
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            ne = w13.shape[0]
            nch = nb * up_items * _CHAINS
            k0, k1 = bid * nch // grid, (bid + 1) * nch // grid
            x_base = x.iterator.toint()
            for k in range(k0 + warp, k1, _UP_WARPS):
                c = k & 7
                item = k >> 3
                blk = item // up_items
                it = item - blk * up_items
                # Rows past the block's end read its last row; their columns of
                # the products are never stored.
                rows_g = [cutlass.min(cg * 8 + g, rows - 1) for cg in range(groups)]
                x0 = x_base + (c * 16 + 2 * t) * 2
                xs = [x0 + Int64(blk * rows + m) * (2 * hidden) for m in rows_g]
                partial = pu.iterator.toint() + (Int64(k) * 32 + lane) * (64 * groups)
                if it < up_routed:
                    slot = it // up_ntiles
                    nt = it - slot * up_ntiles
                    # ids and x come from the kernel before.
                    cute.arch.griddepcontrol_wait()
                    e = Int64(expert(ids, blk, rows, slot, ne))
                    w_addr = w13.iterator.toint() + e * w13_e + c * w13_kt
                    s_addr = s13.iterator.toint() + e * s13_e + c * s13_kt
                    w_addr = w_addr + nt * 512 + 16 * lane
                    s_addr = s_addr + nt * 64 + 8 * g
                    chain(partial, w_addr, s_addr, xs, "routed")
                else:
                    nt = it - up_routed
                    w_addr = wsu.iterator.toint() + c * wsu_kt + nt * 512 + 16 * lane
                    s_addr = ssu.iterator.toint() + c * ssu_kt + nt * 64 + 8 * g
                    chain(partial, w_addr, s_addr, xs, "shared")
            # A CTA without chains must not read ids or write act early either.
            cute.arch.griddepcontrol_wait()
            n_own = own_items(k0, k1, nch, cnt, 0, s_own, s_n, up_threads)
            # Owned items: V = c0 + .. + c7 (fp32, chain order), act =
            # bf16(r * r), r = max(V * global, 0) (NaN stays NaN).
            pu_base = pu.iterator.toint()
            for q in range(tid, n_own * part_floats, up_threads):
                item = s_own[q // part_floats]
                e = q % part_floats
                src = pu_base + (Int64(item) * (_CHAINS * part_floats) + e) * 4
                partials = [
                    _load_f32(src + c * part_floats * 4) for c in range(_CHAINS)
                ]
                v = partials[0]
                for c in cutlass.range_constexpr(1, _CHAINS):
                    v = v + partials[c]
                n, m = slot_position(e)
                if m < rows:
                    blk = item // up_items
                    it = item - blk * up_items
                    scale = gsu[0]
                    if it < up_routed:
                        scale = g13[expert(ids, blk, rows, it // up_ntiles, ne)]
                    r = v * scale
                    if r < 0.0:
                        r = Float32(0.0)
                    # The activations in the order a lane of the down kernel
                    # reads them: k (0..15) at 4 ((k & 7) >> 1) + 2 (k >> 3) +
                    # (k & 1).
                    kin = n & 15
                    pos = 4 * ((kin & 7) >> 1) + 2 * (kin >> 3) + (kin & 1)
                    row = (blk * act_ktiles + 4 * it + (n >> 4)) * rows_padded + m
                    act[row * 16 + pos] = (r * r).to(BFloat16)

        @cute.kernel
        def down_kernel(
            ids: cute.Tensor,
            w: cute.Tensor,
            w2: cute.Tensor,
            s2: cute.Tensor,
            g2: cute.Tensor,
            wsd: cute.Tensor,
            ssd: cute.Tensor,
            gsd: cute.Tensor,
            act: cute.Tensor,
            pd: cute.Tensor,
            pp: cute.Tensor,
            cnt: cute.Tensor,
            out: cute.Tensor,
            out_shared: cute.Tensor,
            rows: Int32,
            nb: Int32,
        ):
            tid, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            grid, _, _ = cute.arch.grid_dim()
            lane, warp = tid % 32, tid // 32
            g, t = lane >> 2, lane & 3
            smem = cutlass.utils.SmemAllocator()
            s_own = smem.allocate_tensor(Int32, cute.make_layout(_MAX_ITEMS))
            s_n = smem.allocate_tensor(Int32, cute.make_layout(1))
            s_fin = smem.allocate_tensor(Int32, cute.make_layout(_MAX_ITEMS))
            s_nf = smem.allocate_tensor(Int32, cute.make_layout(1))
            ne = w2.shape[0]
            # Chains k = 8 (8 (42 blk + nt) + part) + c.
            nch = nb * down_ntiles * parts * _CHAINS
            k0, k1 = bid * nch // grid, (bid + 1) * nch // grid
            act_base = act.iterator.toint()
            for k in range(k0 + warp, k1, _DOWN_WARPS):
                c = k & 7
                pi = k >> 3
                part = pi & 7
                o = pi >> 3
                blk = o // down_ntiles
                nt = o - blk * down_ntiles
                sp = c // split_chains
                wc = c - sp * split_chains
                kt0 = sp * split_ktiles + wc
                w_addr = Int64(0)
                s_addr = Int64(0)
                if part < top_k:
                    e = Int64(expert(ids, blk, rows, part, ne))
                    w_addr = w2.iterator.toint() + e * w2_e + Int64(kt0) * w2_kt
                    s_addr = s2.iterator.toint() + e * s2_e + Int64(kt0) * s2_kt
                else:
                    ktg = Int64((part - top_k) * down_ktiles + kt0)
                    w_addr = wsd.iterator.toint() + ktg * w2_kt
                    s_addr = ssd.iterator.toint() + ktg * s2_kt
                w_addr = w_addr + nt * 512 + 16 * lane
                s_addr = s_addr + nt * 64 + 8 * g
                ktile = Int64(blk * act_ktiles + part * down_ktiles + kt0)
                x0 = act_base + (ktile * rows_padded * 16 + g * 16 + 4 * t) * 2
                # Rows past the block's end are never stored either.
                xs = [x0 + 256 * cg for cg in range(groups)]
                partial = pd.iterator.toint() + (Int64(k) * 32 + lane) * (64 * groups)
                if wc < split_ktiles % split_chains:
                    chain(partial, w_addr, s_addr, xs, "down", down_long)
                else:
                    chain(partial, w_addr, s_addr, xs, "down", down_long - 1)
            # A CTA without chains must not read act or write early either.
            cute.arch.griddepcontrol_wait()
            n_own = own_items(k0, k1, nch, cnt, nb * up_items, s_own, s_n, down_threads)
            # Owned part items: per split, V = its chains in order; P = V *
            # mult -> pp [pi][split][rows_padded][64].
            pd_base = pd.iterator.toint()
            for q in range(tid, n_own * part_floats, down_threads):
                pi = s_own[q // part_floats]
                e = q % part_floats
                part = pi & 7
                blk = (pi >> 3) // down_ntiles
                n, m = slot_position(e)
                mult = gsd[0]
                if part < top_k:
                    weight = Float32(0.0)
                    if m < rows:
                        weight = w[blk * rows + m, part]
                    mult = weight * g2[expert(ids, blk, rows, part, ne)]
                src = pd_base + (Int64(pi) * (_CHAINS * part_floats) + e) * 4
                for sp in cutlass.range_constexpr(splits):
                    partials = [
                        _load_f32(src + (sp * split_chains + i) * part_floats * 4)
                        for i in range(split_chains)
                    ]
                    v = partials[0]
                    for i in cutlass.range_constexpr(1, split_chains):
                        v = v + partials[i]
                    pp[((pi * splits + sp) * rows_padded + m) * 64 + n] = v * mult
            # Each completed part item arrives once on its n-tile; the last of
            # the 8 arrivals owns the final sum.
            if tid == 0:
                s_nf[0] = 0
            cute.arch.sync_threads()  # orders the P stores before the releases
            tiles_done = nb * (up_items + down_ntiles * parts)
            for q in range(tid, n_own, down_threads):
                o = s_own[q] >> 3
                old = cute.arch.atomic_add(
                    cnt.iterator + (tiles_done + o),
                    Int32(1),
                    sem="acq_rel",
                    scope="gpu",
                )
                if old == parts - 1:
                    cnt[tiles_done + o] = 0
                    s_fin[cute.arch.atomic_add(s_nf.iterator, Int32(1))] = o
            cute.arch.sync_threads()
            tile_size = rows * 64
            pp_base = pp.iterator.toint()
            for q in range(tid, s_nf[0] * tile_size, down_threads):
                o = s_fin[q // tile_size]
                e = q % tile_size
                blk = o // down_ntiles
                nt = o - blk * down_ntiles
                base = (
                    pp_base + (Int64(o) * (parts * splits * rows_padded * 64) + e) * 4
                )
                values = [
                    _load_f32(base + i * rows_padded * 256)
                    for i in range(parts * splits)
                ]
                routed = values[0]
                for i in cutlass.range_constexpr(1, top_k * splits):
                    routed = routed + values[i]
                shared = values[top_k * splits]
                for i in cutlass.range_constexpr(top_k * splits + 1, parts * splits):
                    shared = shared + values[i]
                row = blk * rows + (e >> 6)
                col = nt * 64 + (e & 63)
                out[row, col] = routed.to(BFloat16)
                out_shared[row, col] = shared.to(BFloat16)

        @cute.jit
        def host_entrypoint(
            x: cute.Tensor,
            ids: cute.Tensor,
            w: cute.Tensor,
            w13: cute.Tensor,
            s13: cute.Tensor,
            g13: cute.Tensor,
            wsu: cute.Tensor,
            ssu: cute.Tensor,
            gsu: cute.Tensor,
            w2: cute.Tensor,
            s2: cute.Tensor,
            g2: cute.Tensor,
            wsd: cute.Tensor,
            ssd: cute.Tensor,
            gsd: cute.Tensor,
            act: cute.Tensor,
            pu: cute.Tensor,
            pd: cute.Tensor,
            pp: cute.Tensor,
            cnt: cute.Tensor,
            out: cute.Tensor,
            out_shared: cute.Tensor,
            rows: Int32,
            grid: Int32,
            stream: CUstream,
        ):
            nb = x.shape[0] // rows
            # Both launches allow programmatic stream serialization: a kernel
            # streams its weights while the kernel before it ends.
            up_kernel(
                x, ids, w13, s13, g13, wsu, ssu, gsu, act, pu, cnt, rows, nb
            ).launch(
                grid=(grid, 1, 1),
                block=(up_threads, 1, 1),
                stream=stream,
                use_pdl=True,
                min_blocks_per_mp=1,
            )
            down_kernel(
                ids,
                w,
                w2,
                s2,
                g2,
                wsd,
                ssd,
                gsd,
                act,
                pd,
                pp,
                cnt,
                out,
                out_shared,
                rows,
                nb,
            ).launch(
                grid=(grid, 1, 1),
                block=(down_threads, 1, 1),
                stream=stream,
                use_pdl=True,
                min_blocks_per_mp=1,
            )

        return host_entrypoint

    def dispatch(  # type: ignore[override]
        self, *, hidden: int, top_k: int, width: int, block_len: int
    ) -> CompileKey:
        return self.CompileKey(
            hidden=hidden, top_k=top_k, width=width, groups=(block_len + 7) // 8
        )

    def get_warmup_keys(
        self, *, hidden: int, top_k: int, width: int, block_len: int
    ) -> list[CompileKey]:
        """The key of a layer of this shape for blocks of `block_len` rows."""
        return self._trace_dispatch(self.dispatch)(
            hidden=hidden, top_k=top_k, width=width, block_len=block_len
        )

    def warmup_inputs(self, compile_key: CompileKey) -> tuple[Any, ...]:
        hidden, top_k, width = compile_key.hidden, compile_key.top_k, compile_key.width
        num_rows, num_experts = cute.sym_int(), cute.sym_int()

        # The base alignments are those of the kernels' widest accesses.
        def dense(dtype, *shape, align: int | None = None) -> Any:
            strides = [1]
            for size in reversed(shape[1:]):
                strides.insert(0, strides[0] * size)
            return make_fake_tensor(dtype, shape, tuple(strides), assumed_align=align)

        def flat(dtype) -> Any:
            return make_fake_tensor(dtype, (cute.sym_int(),), (1,), assumed_align=16)

        def projection(k: int, n: int, *experts) -> tuple[Any, ...]:
            return (
                dense(Int32, *experts, k // 16, 2 * n, align=16),
                dense(Uint8, *experts, k // 16, n, align=8),
                dense(Float32, *(experts or (1,))),
            )

        return (
            dense(BFloat16, num_rows, hidden, align=4),
            dense(Int32, num_rows, top_k),
            dense(Float32, num_rows, top_k),
            *projection(hidden, width, num_experts),
            *projection(hidden, 2 * width),
            *projection(width, hidden, num_experts),
            *projection(2 * width, hidden),
            flat(BFloat16),
            flat(Float32),
            flat(Float32),
            flat(Float32),
            flat(Int32),
            dense(BFloat16, num_rows, hidden),
            dense(BFloat16, num_rows, hidden),
            Int32(1),
            Int32(1),
        )

    @kernel_launcher
    def __call__(
        self,
        *,
        x: torch.Tensor,
        ids: torch.Tensor,
        w: torch.Tensor,
        block_len: int,
        weights: tuple[torch.Tensor, ...],
        scratch: tuple[torch.Tensor, ...],
        out: torch.Tensor,
        out_shared: torch.Tensor,
        grid: int,
    ) -> CuTeDSLLaunchSpec["SoloSpecFusedMoEKernel.CompileKey"]:
        """The MoE layer of draft blocks of `block_len` rows with shared expert
        routing, in an up and a down launch on `grid` CTAs.

        x is bf16 [num_blocks * block_len, hidden], ids int32 and w fp32
        [num_blocks * block_len, top_k], all contiguous. Every row of a block
        uses the experts of the block's first row in `ids`, each row with its
        own weight in `w`. `weights` are the layer's Marlin NVFP4 tensors
        (weight, block scales as uint8, global scale) of the routed up, the
        shared up, the routed down and the shared down projection. `scratch`
        are the activations between the launches, the chain partials of the up
        and of the down launch, the part partials of the down launch and the
        counters, which are zero at rest. `out` (bf16 like x) receives the
        weighted sum of the routed experts, without the routed scale, and
        `out_shared` the shared expert's output.
        """
        w13 = weights[0]
        compile_key = self.dispatch(
            hidden=x.shape[1],
            top_k=ids.shape[1],
            width=w13.shape[2] // 2,
            block_len=block_len,
        )
        launch_args = (
            x, ids, w, *weights, *scratch, out, out_shared, block_len, grid,
        )  # fmt: skip
        return compile_key, launch_args


_SOLOSPEC_FUSED_MOE_KERNEL = SoloSpecFusedMoEKernel()
