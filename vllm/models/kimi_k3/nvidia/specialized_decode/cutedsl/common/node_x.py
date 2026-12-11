# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Node-local row exchanges for a column-parallel KDA input projection at DEP.

At DEP every rank holds the whole KDA input projection (in_proj_qkvgfab). The P DP
ranks of one node (sharing NVLink) split it by columns instead: each member projects
every member's rows against its column shard, and each row's columns go back to the
row's owner. The KDA core, its state and the KV cache stay local to each rank.

Per KDA layer, on every member of the node group, all at the same row count S (DP
pads every rank to the same token count):
  1. `PublishRows`      its S normalized rows x [S, 7168] BF16 -> rows
                        (member * cap + i) of every member's x mailbox (peer stores).
  2. `GatherQuantRows`  polls rows [0, P * S) of its own x mailbox, writes them as
                        MXFP8 codes [P * S, 7168] with FlashInfer's 128x4-swizzled
                        E8M0 scales (the stock activation quantizer's arithmetic, as
                        kda.outquant) and re-arms the mailbox.
  3. (host)             FlashInfer's CuTe DSL MXFP8 GEMM against the member's column
                        shard [q_g k_g v_g g_g | f_a | b_g | pad] (vLLM's TP-P
                        layout, 12448 columns at P = 4) -> Y [P * S, shard].
  4. `ScatterShard`     row j of Y (owner j // S, row j % S) goes segment by segment
                        to that row of the owner's projection mailbox [cap, 49376] at
                        the TP1 fused layout's columns (q | k | v | g | f_a | b); the
                        replicated f_a only from the owner's own shard.
  5. `GatherOwner`      the owner polls its [S, 49376] rows, copies them to the
                        projection buffer and re-arms.

Every output element comes from one GEMM over the full K, as at TP1 (no cross-rank
sum). The mailboxes are Lamport ones (the data is the flag): an empty 32-bit word
holds the sentinel 0x80000000 (a BF16 pair whose high half is -0.0). Producers store
every -0.0 as +0.0, so no published word equals the sentinel; a reader polls each
16-byte fragment with volatile loads until none of its words is the sentinel, then
re-arms it with relaxed system-scope stores. Storing -0.0 as +0.0 can only flip the
sign of an exact-zero output.

Ordering: the publishing kernels (PublishRows, ScatterShard) call griddepcontrol.wait
before their first mailbox store, so a reader's re-arm of a slot completes before the
same rank publishes into any slot again; the gathers' polls are their barrier, they
wait only before exiting. Consecutive calls use different mailbox slots
(NodeShardedInProj).
"""

import functools

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, Uint32

from .mailbox import poll, rearm
from .primitives import asm, at, load_vector, no_neg_zero, store_relaxed, store_words

H = 7168  # hidden (x) width
HEADS_COLS = 12288  # q, k, v, g width each at TP1 (96 heads x 128)
FA, BETA = 128, 96  # f_a (replicated) and beta (per head) widths at TP1
OUT = 4 * HEADS_COLS + FA + BETA  # 49376: TP1 fused in_proj_qkvgfab pitch
THREADS = 128


def shard_cols(p):
    """Columns of one member's in_proj shard (vLLM TP-p layout incl. its 16-alignment
    padding)."""
    local = 4 * HEADS_COLS // p + FA + BETA // p
    return local + (-local % 16)


class PublishRows:
    """x [S, W] -> every member's mailbox slot at rows (row_base + i). One CTA per
    (row, 128-fragment chunk)."""

    def __init__(self, width, members):
        self.width, self.members = width, members
        self.frags = width // 8
        self.chunks = -(-self.frags // THREADS)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        peers: cute.Tensor,
        row_base: Int32,
        stream: _cuda.CUstream,
    ):
        self.kernel(x, peers, row_base).launch(
            grid=(x.shape[0], self.chunks, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, x: cute.Tensor, peers: cute.Tensor, row_base: Int32):
        tid, _, _ = cute.arch.thread_idx()
        row, chunk, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()  # readers poll while we store
        f = chunk * THREADS + tid
        if f < self.frags:
            got = load_vector(at(x, row, f * 8))
            words = tuple(no_neg_zero(got[k]) for k in range(4))
            offset = (Int64(row_base + row) * self.width + f * 8) * 2
            for p in cutlass.range_constexpr(self.members):
                store_relaxed(Int64(peers[p]) + offset, words)


class ScatterShard:
    """Y [members * S, shard] -> row i of owner (j // S)'s projection mailbox [cap,
    OUT] at the TP1 columns."""

    def __init__(self, members):
        self.members = members
        # fragments per q/k/v/g segment of the shard (384 at P=4)
        self.seg = HEADS_COLS // members // 8
        self.fa = FA // 8  # 16
        self.beta = BETA // members // 8  # 3
        self.frags = 4 * self.seg + self.fa + self.beta
        self.chunks = -(-self.frags // THREADS)

    @cute.jit
    def __call__(
        self,
        y: cute.Tensor,
        peers: cute.Tensor,
        rows: Int32,
        member: Int32,
        stream: _cuda.CUstream,
    ):
        self.kernel(y, peers, rows, member).launch(
            grid=(y.shape[0], self.chunks, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.jit
    def send(self, y, peers, j, f, owner, i, dest):
        got = load_vector(at(y, j, f * 8))
        words = tuple(no_neg_zero(got[k]) for k in range(4))
        store_relaxed(Int64(peers[owner]) + (Int64(i) * OUT + dest) * 2, words)

    @cute.kernel
    def kernel(self, y: cute.Tensor, peers: cute.Tensor, rows: Int32, member: Int32):
        tid, _, _ = cute.arch.thread_idx()
        j, chunk, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()  # readers poll while we store
        f = chunk * THREADS + tid
        owner, i = j // rows, j % rows
        if f < 4 * self.seg:
            seg = f // self.seg
            dest = (
                seg * HEADS_COLS
                + member * (HEADS_COLS // self.members)
                + (f % self.seg) * 8
            )
            self.send(y, peers, j, f, owner, i, dest)
        if (f >= 4 * self.seg) & (f < 4 * self.seg + self.fa):  # noqa: SIM102
            if owner == member:  # replicated f_a: the owner's own copy only
                dest = 4 * HEADS_COLS + (f - 4 * self.seg) * 8
                self.send(y, peers, j, f, owner, i, dest)
        if (f >= 4 * self.seg + self.fa) & (f < self.frags):
            dest = (
                4 * HEADS_COLS
                + FA
                + member * (BETA // self.members)
                + (f - 4 * self.seg - self.fa) * 8
            )
            self.send(y, peers, j, f, owner, i, dest)


class GatherOwner:
    """Projection mailbox slot [cap, OUT] -> projected [S, OUT], re-armed."""

    def __init__(self):
        self.frags = OUT // 8
        self.chunks = -(-self.frags // THREADS)

    @cute.jit
    def __call__(self, box: cute.Tensor, out: cute.Tensor, stream: _cuda.CUstream):
        self.kernel(box, out).launch(
            grid=(out.shape[0], self.chunks, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, box: cute.Tensor, out: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        i, chunk, _ = cute.arch.block_idx()
        f = chunk * THREADS + tid
        if f < self.frags:
            base = box.iterator + i * OUT + f * 8
            got = poll(base, 0, 1)
            store_words(at(out, i, f * 8), tuple(got[0, k] for k in range(4)))
            rearm(base)
        # Lamport: the poll is the barrier; order the exit only
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()


@asm(Uint32, pure=True)
def _mag8(w0, w1, w2, w3):
    """Max over the 8 BF16 halves of 4 words of |v|'s FP32 bits (NaN magnitudes ->
    0), as fmaxf-skips-NaN."""
    code = "{ .reg .b32 m, t; .reg .pred p; mov.b32 m, 0; "
    for i in range(4):
        for half in ("lo", "hi"):
            if half == "lo":
                code += f"shl.b32 t, ${i + 1}, 16; "
            else:
                code += f"and.b32 t, ${i + 1}, 0xFFFF0000; "
            code += (
                "and.b32 t, t, 0x7FFFFFFF; setp.gt.u32 p, t, 0x7F800000; "
                "selp.b32 t, 0, t, p; max.u32 m, m, t; "
            )
    code += "mov.b32 $0, m; }"
    return code, "=r,r,r,r,r", (Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3))


@asm(Uint32, pure=True)
def _umax(a, b):
    return "max.u32 $0, $1, $2;", "=r,r,r", (Uint32(a), Uint32(b))


@asm()
def _store_u8(address, value):
    return "st.global.u8 [$0], $1;", "l,r,~{memory}", (address, Uint32(value))


class GatherQuantRows:
    """Mailbox slot [members * cap, W] -> MXFP8 codes [members * S, W] + FlashInfer
    128x4-swizzled E8M0 scales of X [members * S, W] (8 values per thread, 4 threads
    per 32-value block), re-armed. The scale buffer's padding rows are never written
    (zeroed once by the owner, as the stock quantizer's)."""

    def __init__(self, width, cap):
        self.width, self.cap = width, cap
        self.frags = width // 8
        self.chunks = -(-self.frags // THREADS)
        assert self.frags % THREADS == 0, (
            "full warps only (the block amax shuffles need every lane)"
        )
        self.scols = (width // 32 + 3) // 4 * 4

    @cute.jit
    def __call__(
        self,
        box: cute.Tensor,
        codes: cute.Tensor,
        scales: cute.Tensor,
        rows: Int32,
        stream: _cuda.CUstream,
    ):
        self.kernel(box, codes, scales, rows).launch(
            grid=(codes.shape[0], self.chunks, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self, box: cute.Tensor, codes: cute.Tensor, scales: cute.Tensor, rows: Int32
    ):
        from ..kda.outquant import bf16x2_e4m3x2, mx_scale, store_global_u32x2
        from .primitives import bits_float

        tid, _, _ = cute.arch.thread_idx()
        j, chunk, _ = cute.arch.block_idx()
        f = chunk * THREADS + tid
        if f < self.frags:
            src = (j // rows) * self.cap + j % rows
            base = box.iterator + src * self.width + f * 8
            got = poll(base, 0, 1)
            w = tuple(got[0, k] for k in range(4))
            m = _mag8(w[0], w[1], w[2], w[3])
            m = _umax(m, cute.arch.shuffle_sync_bfly(m, 1))
            m = _umax(m, cute.arch.shuffle_sync_bfly(m, 2))
            e, inv = mx_scale(bits_float(m))
            c0 = bf16x2_e4m3x2(w[0], inv) | (bf16x2_e4m3x2(w[1], inv) << 16)
            c1 = bf16x2_e4m3x2(w[2], inv) | (bf16x2_e4m3x2(w[3], inv) << 16)
            store_global_u32x2(at(codes, j, f * 8), c0, c1)
            if tid % 4 == 0:
                col = f // 4
                off = (
                    (col % 4)
                    + (col // 4) * 512
                    + (j % 32) * 16
                    + ((j % 128) // 32) * 4
                    + (j // 128) * (128 * self.scols)
                )
                _store_u8(scales.iterator + off, e)
            rearm(base)
        # Lamport: the poll is the barrier; order the exit only
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()


def _rows(width, dtype=torch.bfloat16):
    from .host import fake

    return fake((cute.sym_int(), width), (width, 1), dtype)


def _view(t):
    from vllm.models.common.ops.moe_tail_fusion.primitives import to_cute_dynamic_m

    return to_cute_dynamic_m(t, mode=0)


def _arch(device_index):
    from .host import architecture

    return architecture(torch.device("cuda", device_index))


@functools.cache
def compile_publish(device_index, width, members):
    from .host import fake

    with torch.cuda.device(device_index):
        s = _cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return cute.compile(
            PublishRows(width, members),
            _rows(width),
            fake((members,), None, torch.int64),
            Int32(0),
            s,
            options=f"--gpu-arch={_arch(device_index)}",
        )


@functools.cache
def compile_scatter(device_index, members):
    from .host import fake

    with torch.cuda.device(device_index):
        s = _cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return cute.compile(
            ScatterShard(members),
            _rows(shard_cols(members)),
            fake((members,), None, torch.int64),
            Int32(1),
            Int32(0),
            s,
            options=f"--gpu-arch={_arch(device_index)}",
        )


@functools.cache
def compile_gather_owner(device_index, cap):
    from .host import fake

    with torch.cuda.device(device_index):
        s = _cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return cute.compile(
            GatherOwner(),
            fake((cap, OUT)),
            _rows(OUT),
            s,
            options=f"--gpu-arch={_arch(device_index)}",
        )


@functools.cache
def compile_gather_quant(device_index, width, cap, members):
    from .host import fake

    with torch.cuda.device(device_index):
        s = _cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return cute.compile(
            GatherQuantRows(width, cap),
            fake((members * cap, width)),
            fake((cute.sym_int(), width), (width, 1), torch.uint8),
            fake((cute.sym_int(),), (1,), torch.uint8),
            Int32(1),
            s,
            options=f"--gpu-arch={_arch(device_index)}",
        )


class NodeShardedInProj:
    """The mailboxes and launches of one node group (collective: every member builds
    it in the same order). `group`: the node-local process group (P members),
    `member`: this rank's index in it, `cap`: the most rows per member and call."""

    def __init__(self, group, device, members, member, cap=128, slots=2):
        import torch.distributed._symmetric_memory as symm_mem

        from ...symm import peer_rendezvous
        from .host import to_cute

        # `slots` mailbox parities: consecutive calls must use different slots (a
        # member's call n + 1 into slot q can only land after every reader re-armed
        # slot q of call n - 1 or earlier); an odd number of call sites per step
        # needs a third slot for its last site.
        self.p, self.member, self.cap, self.slots = members, member, cap, slots
        self.xbox = symm_mem.empty(
            (slots, members * cap, H), dtype=torch.bfloat16, device=device
        )
        hx = peer_rendezvous(self.xbox, group)
        self.obox = symm_mem.empty(
            (slots, cap, OUT), dtype=torch.bfloat16, device=device
        )
        ho = peer_rendezvous(self.obox, group)
        xs, os_ = self.xbox[0].numel() * 2, self.obox[0].numel() * 2
        self.xpeers = torch.tensor(
            [[int(b) + q * xs for b in hx.buffer_ptrs] for q in range(slots)],
            dtype=torch.int64,
            device=device,
        )
        self.opeers = torch.tensor(
            [[int(b) + q * os_ for b in ho.buffer_ptrs] for q in range(slots)],
            dtype=torch.int64,
            device=device,
        )
        self.xbox.view(torch.int32).fill_(-0x80000000)
        self.obox.view(torch.int32).fill_(-0x80000000)
        torch.accelerator.synchronize(device)
        torch.distributed.barrier(group=group)
        index = torch.device(device).index
        self.c_pub = compile_publish(index, H, members)
        self.c_gq = compile_gather_quant(index, H, cap, members)
        self.c_sc = compile_scatter(index, members)
        self.c_go = compile_gather_owner(index, cap)
        self.views = {
            q: dict(
                xbox=to_cute(self.xbox[q]),
                obox=to_cute(self.obox[q]),
                xpeers=to_cute(self.xpeers[q]),
                opeers=to_cute(self.opeers[q]),
            )
            for q in range(slots)
        }

    def _s(self, t):
        return _cuda.CUstream(torch.cuda.current_stream(t.device).cuda_stream)

    def all_gather_quant(self, parity, x, codes, scales):
        """Rows x [S, 7168] -> (codes [P * S, 7168] uint8, swizzled scales) of every
        member's rows, without a BF16 copy."""
        from vllm.models.common.ops.moe_tail_fusion.primitives import to_cute_dynamic

        v = self.views[parity]
        s = self._s(x)
        rows = x.shape[0]
        self.c_pub(_view(x), v["xpeers"], Int32(self.member * self.cap), s)
        self.c_gq(
            v["xbox"],
            _view(codes),
            to_cute_dynamic(scales, 16, divisibility=1),
            Int32(rows),
            s,
        )
        return codes, scales

    def scatter(self, parity, y, rows, projected):
        """Rows y [P * S, shard] -> projected [S, 49376] (this member's rows, TP1
        layout)."""
        v = self.views[parity]
        s = self._s(y)
        self.c_sc(_view(y), v["opeers"], Int32(rows), Int32(self.member), s)
        self.c_go(v["obox"], _view(projected), s)
        return projected
