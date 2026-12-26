# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import functools,torch,cutlass
import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass import Int32, Int64, Float32
from cutlass.cutlass_dsl import T, dsl_user_op
from . import push_lamport_ar as lamport
PEERS, HIDDEN, ROW_BYTES, THREADS, CTAS = 8,7168,14336,128,56
@dsl_user_op
def _load_size(address, *, loc=None, ip=None):
    return Int64(lamport._asm(
        T.i64(), [lamport._lv(address, loc=loc, ip=ip)],
        "ld.volatile.global.u64 $0, [$1];", "=l,l", loc=loc, ip=ip,
    ))

@dsl_user_op
def _store_size(address, value, *, loc=None, ip=None):
    lamport._asm(
        None, [lamport._lv(arg, loc=loc, ip=ip) for arg in (address, value)],
        "st.global.u64 [$0], $1;", "l,l", loc=loc, ip=ip,
    )

@cute.jit
def _state(workspace, rank, peers: cutlass.Constexpr[int] = PEERS):
    counters = lamport.ld_nc_u64(workspace + peers * 3 * 8)
    layout = lamport.ld_nc_u64(workspace + (peers * 3 + 1) * 8)
    phase = lamport.ld_acquire_u32(counters + 8)
    clear_elements = _load_size(layout)
    slot_bytes = _load_size(layout + 8)
    own = lamport.ld_nc_u64(workspace + Int64(2 * peers + rank) * 8)
    active = Int64(phase) * slot_bytes
    dirty = own + Int64((phase + 2) % 3) * slot_bytes
    return counters, layout, phase, own + active, active, dirty, clear_elements
@cute.jit
def _shared_finish(tid, counters, layout, phase, blocks: Int32, full_rows: Int32):
    if tid == 0:
        ticket = lamport.atom_add_acq_rel_u32(counters, 1)
        if ticket == blocks - 1:
            lamport.st_u32(counters + 8, (phase + 1) % 3)
            _store_size(layout, Int64(full_rows) * Int64(HIDDEN))
            lamport.st_u32(counters, Int32(0))

class SharedColReduceKernel:
    """Poll W peers' AR_PUSH_COL_SP column-sharded Lamport slots [m_group, 896] and FP32-sum directly into
    a stride-7168 BF16 buffer [max_m, 7168] (cols 0..895) for zero-copy consumption by SplitKDenseGemm(shard_dim=896)."""

    def __init__(self, peers: int = 8, use_pdl: bool = True, ctas: int = CTAS):
        self.peers = peers
        self.col_shard = HIDDEN // peers  # 896
        self.col_vecs = self.col_shard // 8  # 112 16B vectors per row
        self.use_pdl = use_pdl
        self.ctas = ctas

    @cute.jit
    def __call__(
        self,
        workspace: Int64,
        out_addr: Int64,
        m_group: Int32,
        rank: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(workspace, out_addr, m_group, rank).launch(
            grid=(self.ctas, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        workspace: Int64,
        out_addr: Int64,
        m_group: Int32,
        rank: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        counters, layout, phase, local, _, dirty, clear_elements = _state(
            workspace, rank, self.peers
        )
        gtid = bid * THREADS + tid
        nthr = self.ctas * THREADS

        for idx in cutlass.range(gtid, Int32(clear_elements // 8), nthr, unroll=1):
            lamport.st_sentinel_v4(dirty + Int64(idx) * Int64(16))

        col_bytes = Int64(m_group) * Int64(self.col_shard * 2)
        tot_vecs = m_group * Int32(self.col_vecs)

        for v in cutlass.range(gtid, tot_vecs, nthr, unroll=1):
            row = v // Int32(self.col_vecs)
            cv = v - row * Int32(self.col_vecs)
            off = Int64(v) * Int64(16)
            sums = [Float32(-0.0)] * 8
            for sender in cutlass.range_constexpr(self.peers):
                w0, w1, w2, w3 = lamport.poll_v4(local + Int64(sender) * col_bytes + off)
                words = (w0, w1, w2, w3)
                for pair in cutlass.range_constexpr(4):
                    sums[2 * pair], sums[2 * pair + 1] = lamport.acc_bf16x2(
                        words[pair], sums[2 * pair], sums[2 * pair + 1]
                    )
            p0 = lamport.pack_bf16x2(sums[0], sums[1])
            p1 = lamport.pack_bf16x2(sums[2], sums[3])
            p2 = lamport.pack_bf16x2(sums[4], sums[5])
            p3 = lamport.pack_bf16x2(sums[6], sums[7])
            dst = out_addr + Int64(row) * Int64(ROW_BYTES) + Int64(cv) * Int64(16)
            lamport.st_v4(dst, p0, p1, p2, p3)

        cute.arch.barrier()
        _shared_finish(
            tid, counters, layout, phase, Int32(self.ctas), m_group
        )

@functools.cache
def _compiled_shared_col_reduce(peers: int, use_pdl: bool, device_idx: int, ctas: int = CTAS):
    k = SharedColReduceKernel(peers=peers, use_pdl=use_pdl, ctas=ctas)
    a = Int64(1 << 20)
    with torch.accelerator.device_index(device_idx):
        return cute.compile(k, a, a, Int32(128), Int32(0), cuda.CUstream(0))
