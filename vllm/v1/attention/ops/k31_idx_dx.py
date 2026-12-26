# SPDX-License-Identifier: Apache-2.0
"""IDX-DX (IDX-DEV): device-side exchange for IDX-RS (row-split DSA indexer offload, k31_idx_rs.py).

v1.6 moved the donor request's keys and donated rows with one NCCL broadcast per donor per DSA layer (every DP rank
joins, issued through c10d on the host launch path) and returned the indices with batched P2P. In-server that cost
~0.5 ms per donor per layer against a ~0.12 ms GPU-side floor. Here, instead, "pull data, push flags":

- Symmetric memory over the DP group (peer mappings, no multicast object), per rank:
    SEND  [Kmax x 128 fp8 keys | Kmax fp32 scales | donated rows' q / weights / ends]  written only by its owner
    IDX   [Rmax, top-k] int32  the donor's returned indices, written remotely by its helpers
    FLAGS int64, monotonic epochs: KEYS[src] (donor src -> this helper), IDX[src] (helper src -> this donor)
- Donor, main stream: fill SEND (key gather + row pack), write KEYS = e into each helper's FLAGS (a stream memop
  through the peer mapping), score its kept rows, wait IDX >= e from each helper (local memop), copy the IDX rows
  into its top-k buffer.
- Helper: the main stream scores its own rows; a side stream waits KEYS >= e (local), then pulls SEND_d into local
  buffers with the copy engine (no SMs; overlaps the own-row call); the main stream waits for the pull, scores the
  donated rows with the output pointed at the donor's IDX rows (remote stores from the kernel), then writes IDX = e
  into the donor's FLAGS.
- Bystander ranks do nothing (no rendezvous). No c10d call anywhere on the per-layer path.

Safety by causality (no reliance on the MoE lockstep): SEND_d is rewritten only after d waited for every helper's IDX
of the previous layer it donated in, and each pull precedes that helper's IDX signal; IDX_d rows of epoch e+1 are
written only after the helper consumed d's epoch-e+1 SEND, which d wrote after reading IDX_d of epoch e; helper
receive buffers are local and stream-ordered. Epochs are agreed because every rank derives the same plan.
"""

from __future__ import annotations

import functools
import inspect
import os
import threading

import torch

H, D = 32, 128
QB = H * D  # fp8 q bytes per row
WB = H * 4  # fp32 weights per row
EB = 4  # int32 end per row
ROWB = QB + WB + EB
ALIGN = 256
NFLAG = 64  # flag slots per kind (>= DP world size)


def _al(x: int) -> int:
    return (x + ALIGN - 1) // ALIGN * ALIGN


def layout(K: int, parts):
    """SEND byte offsets for a donor request of K keys and its donated parts [(helper, t0, t1)] (rows t0..t1 of the
    request, in plan order). Returns (scales_off, {t0: (q_off, w_off, e_off, m)}, total)."""
    s_off = _al(K * D)
    off = _al(s_off + K * 4)
    po = {}
    for _, t0, t1 in parts:
        m = t1 - t0
        po[t0] = (off, off + m * QB, off + m * (QB + WB), m)
        off = _al(off + m * ROWB)
    return s_off, po, off


# ------------------------------------------------------------------ stream memops (cuda-python driver API)
class _MemOps:
    def __init__(self):
        try:
            from cuda.bindings import driver as d
        except ImportError:  # older cuda-python
            from cuda import cuda as d  # type: ignore[no-redef]
        self.d = d
        self.write_flags = d.CUstreamWriteValue_flags.CU_STREAM_WRITE_VALUE_DEFAULT
        self.wait_geq = d.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ
        self._streams: dict[int, object] = {}

    def _s(self, stream: torch.cuda.Stream):
        p = stream.cuda_stream
        s = self._streams.get(p)
        if s is None:
            s = self._streams[p] = self.d.CUstream(p)
        return s

    def write(self, stream, addr: int, val: int) -> None:
        (err,) = self.d.cuStreamWriteValue64(self._s(stream), self.d.CUdeviceptr(addr), val, self.write_flags)
        if int(err) != 0:
            raise RuntimeError(f"cuStreamWriteValue64 failed: {err}")

    def wait(self, stream, addr: int, val: int) -> None:
        (err,) = self.d.cuStreamWaitValue64(self._s(stream), self.d.CUdeviceptr(addr), val, self.wait_geq)
        if int(err) != 0:
            raise RuntimeError(f"cuStreamWaitValue64 failed: {err}")


_SIGNAL = None


def _signal_kernel():
    """A one-thread release store at system scope (Triton), for flags in a peer's memory: cuStreamWriteValue64 rejects
    fabric (cross-node NVLink) addresses with CUDA_ERROR_INVALID_VALUE (dx1 rig 14:28), while SM stores through the
    fabric mapping work. Release at .sys orders every write that happens-before it (the stream's earlier kernels and
    copies) ahead of the flag."""
    global _SIGNAL
    if _SIGNAL is None:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=["val"])
        def _dx_signal(ptr, val):
            tl.atomic_xchg(ptr, tl.zeros([], tl.int64) + val, sem="release", scope="sys")

        _SIGNAL = _dx_signal
    return _SIGNAL


class DX:
    """Per-process IDX-DX state over one DP group (collective construction: every rank of the group)."""

    def __init__(self, group, kmax: int, rmax: int, topk: int, device: torch.device):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        from vllm.models.kimi_k3.nvidia.specialized_decode.symm import peer_rendezvous

        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        assert self.world <= NFLAG
        self.kmax, self.rmax, self.topk, self.device = kmax, rmax, topk, device
        self.send_bytes = _al(_al(kmax * D) + kmax * 4) + rmax * (ROWB + ALIGN)
        self.send = symm_mem.empty(self.send_bytes, dtype=torch.uint8, device=device)
        self.idx = symm_mem.empty((rmax, topk), dtype=torch.int32, device=device)
        self.flags = symm_mem.empty(2 * NFLAG, dtype=torch.int64, device=device)
        self.flags.zero_()
        torch.cuda.synchronize(device)
        gname = group.group_name
        self.h_send = peer_rendezvous(self.send, gname)
        self.h_idx = peer_rendezvous(self.idx, gname)
        self.h_flags = peer_rendezvous(self.flags, gname)
        self.h_flags.barrier()
        W = self.world
        self.p_send = [self.h_send.get_buffer(r, [self.send_bytes], torch.uint8, 0) for r in range(W)]
        self.p_idx = [self.h_idx.get_buffer(r, [rmax, topk], torch.int32, 0) for r in range(W)]
        self.flag_ptr = [int(self.h_flags.buffer_ptrs[r]) for r in range(W)]
        # peer views of every rank's FLAGS (int64), for the remote release stores
        self.p_flags = [self.h_flags.get_buffer(r, [2 * NFLAG], torch.int64, 0) for r in range(W)]
        self.remote_write = os.environ.get("VLLM_K31_IDX_DX_SIGNAL", "kernel")  # kernel | memop (same node only)
        # compile the signal kernel now (its first launch JITs for ~0.3 s), on a slot nothing reads
        self._remote_write(torch.cuda.current_stream(device), self.rank, 2 * NFLAG - 1, 0)
        torch.cuda.synchronize(device)
        self.ops = _MemOps()
        self.side = torch.cuda.Stream(device=device)
        self.lock = threading.Lock()

    def _remote_write(self, stream, r: int, slot: int, val: int) -> None:
        """FLAGS[slot] = val in rank r's memory, ordered after this stream's earlier work."""
        if self.remote_write == "memop":
            self.ops.write(stream, self.flag_ptr[r] + 8 * slot, val)
            return
        with torch.cuda.stream(stream):
            _signal_kernel()[(1,)](self.p_flags[r][slot:], val)

    # flag addresses: KEYS[src] at src, IDX[src] at NFLAG + src, in rank r's FLAGS
    def _keys_flag(self, r: int, src: int) -> int:
        return self.flag_ptr[r] + 8 * src

    def _idx_flag(self, r: int, src: int) -> int:
        return self.flag_ptr[r] + 8 * (NFLAG + src)

    # ---------------------------------------------------------------- donor
    def send_views(self, K: int, parts):
        """This rank's SEND as (keys [K, 128] fp8, scales [K] fp32, {t0: (q [m, 32, 128], w [m, 32], ends [m])})."""
        s_off, po, total = layout(K, parts)
        assert K <= self.kmax and total <= self.send_bytes, (K, total, self.send_bytes)
        b = self.send
        keys = b[: K * D].view(torch.float8_e4m3fn).view(K, D)
        scales = b[s_off : s_off + K * 4].view(torch.float32)
        rows = {}
        for t0, (qo, wo, eo, m) in po.items():
            rows[t0] = (b[qo : qo + m * QB].view(torch.float8_e4m3fn).view(m, H, D),
                        b[wo : wo + m * WB].view(torch.float32).view(m, H),
                        b[eo : eo + m * EB].view(torch.int32))
        return keys, scales, rows

    def donor_signal(self, epoch: int, parts, stream=None) -> None:
        """After SEND is filled (stream order): KEYS = epoch into every helper of this donation."""
        s = stream or torch.cuda.current_stream(self.device)
        for h in sorted({p[0] for p in parts}):
            self._remote_write(s, h, self.rank, epoch)

    def donor_collect(self, epoch: int, parts, dst: torch.Tensor | None, stream=None) -> None:
        """Wait for every helper's indices (IDX >= epoch), then copy IDX[0:m] (donated rows in order) into dst
        ([m, top-k] view of the donor's top-k buffer rows; None: local fallback, the returns are dropped)."""
        s = stream or torch.cuda.current_stream(self.device)
        for h in sorted({p[0] for p in parts}):
            self.ops.wait(s, self._idx_flag(self.rank, h), epoch)
        if dst is not None:
            m = dst.shape[0]
            with torch.cuda.stream(s):
                dst.copy_(self.idx[:m, : dst.shape[1]])

    # ---------------------------------------------------------------- helper
    def helper_pull(self, epoch: int, donations, stream=None):
        """Side-stream pull of every donation that has a part on this rank. donations: [(donor, K, parts, t_first)].
        Returns (event, {donor: (keys, scales, {t0: (q, w, ends)})}) with local buffers (allocated on `stream`, the
        main stream, before the side stream is ordered after it)."""
        s = stream or torch.cuda.current_stream(self.device)
        out = {}
        jobs = []
        for d, K, parts, _ in donations:
            mine = [p for p in parts if p[0] == self.rank]
            if not mine:
                continue
            s_off, po, _ = layout(K, parts)
            # one local slab per donation laid out like SEND's head ([keys | scales]) and one per part ([q | w | ends]),
            # so each is a single copy-engine pull (copies have a ~15-20 us fixed cost each)
            kb = torch.empty(s_off + K * 4, dtype=torch.uint8, device=self.device)
            keys = kb[: K * D].view(torch.float8_e4m3fn).view(K, D)
            scales = kb[s_off : s_off + K * 4].view(torch.float32)
            rows, pulls = {}, [(kb, 0, s_off + K * 4)]
            for _, t0, t1 in mine:
                m = t1 - t0
                qo = po[t0][0]
                rb = torch.empty(m * ROWB, dtype=torch.uint8, device=self.device)
                rows[t0] = (rb[: m * QB].view(torch.float8_e4m3fn).view(m, H, D),
                            rb[m * QB : m * (QB + WB)].view(torch.float32).view(m, H),
                            rb[m * (QB + WB) :].view(torch.int32))
                pulls.append((rb, qo, m * ROWB))
            out[d] = (keys, scales, rows)
            jobs.append((d, pulls))
        ev = torch.cuda.Event()
        if not jobs:
            return None, out
        x = self.side
        x.wait_stream(s)  # the local buffers were allocated on s
        for d, pulls in jobs:
            self.ops.wait(x, self._keys_flag(self.rank, d), epoch)
            src = self.p_send[d]
            with torch.cuda.stream(x):
                for dst, off, nb in pulls:
                    dst.copy_(src[off : off + nb])
        ev.record(x)
        return ev, out

    def helper_out(self, donor: int, row_off: int, m: int) -> torch.Tensor:
        """Peer view of the donor's IDX rows [row_off, row_off + m) (the fused op's output: remote stores)."""
        return self.p_idx[donor][row_off : row_off + m]

    def helper_signal(self, epoch: int, donors, stream=None) -> None:
        s = stream or torch.cuda.current_stream(self.device)
        for d in sorted(set(donors)):
            self._remote_write(s, d, NFLAG + self.rank, epoch)


# ------------------------------------------------------------------ fused calls with a visible-key bound
@functools.lru_cache(maxsize=None)
def _takes_min_visible(fn) -> bool:
    try:
        return "min_visible_keys" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def fused_call(fn, *args, min_visible: int | None = None) -> None:
    """fn(*args) (fused_mqa_topk_prefill's positional contract), passing the TOPK-RACE split guard's host lower bound
    on every row's visible keys when the build's op takes it (TOPK-RACE; without the bound the guard drops the
    kernel's tail split whenever it could split). 0 / None = unknown."""
    if min_visible and _takes_min_visible(fn):
        fn(*args, min_visible_keys=int(min_visible))
    else:
        fn(*args)


# ------------------------------------------------------------------ DX-M: the helper's merged fused call
MAX_KEYS = 1 << 24  # = fused_mqa_topk.FUSED_MQA_TOPK_MAX_KEYS (24-bit key indices in the candidate records)
MAX_ROWS = 16384  # = fused_mqa_topk.FUSED_MQA_TOPK_MAX_ROWS (validated rows per call)


def dxm_min_rows() -> int:
    """DX-M: helpers score [donated | own] rows in ONE fused call. VLLM_K31_IDX_RS_DXM = 0 (default: IDX-DX's
    separate donated call) | 1 (always merge) | N > 1 (merge only when this helper's donated rows >= N: the merge's
    exposed pull, ~0.4-0.55 ms per layer in the bench, loses to the separate call on small donations). Returns 0 when
    off. Helper-local: the donor's protocol is unchanged, so ranks need not agree on it."""
    v = os.environ.get("VLLM_K31_IDX_RS_DXM", "0")
    try:
        from vllm import k31_toggles

        v = k31_toggles.get("VLLM_K31_IDX_RS_DXM", v)
    except Exception:  # noqa: BLE001
        pass
    try:
        return max(0, int(v))
    except ValueError:
        return 0


def dxm_on() -> bool:
    return dxm_min_rows() > 0


_SIDE_JOIN = os.environ.get("VLLM_K31_IDX_DX_SIDE_JOIN", "1") not in ("0", "")


def side_join() -> bool:
    """Whether a DX-M helper's main stream joins the side stream (donated-row push + the IDX = epoch signal
    kernel) at the end of the layer's IDX-DX phase B. Default on; VLLM_K31_IDX_DX_SIDE_JOIN=0 restores the old order
    (repro / A-B only: it can deadlock against the next persistent MoE kernel, see sparse_attn_indexer._k31_dx_end).
    Helper-local stream order: ranks need not agree on it."""
    return _SIDE_JOIN


def merge_fits(Kc: int, Rc: int, donations, rank: int) -> bool:
    """Whether helper `rank`'s merged call stays inside the fused kernel's key / row limits."""
    K = Kc + sum(K_d for _, K_d, parts, _ in donations if any(h == rank for h, _, _ in parts))
    R = Rc + sum(t1 - t0 for _, _, parts, _ in donations for h, t0, t1 in parts if h == rank)
    return K <= MAX_KEYS and R <= MAX_ROWS


class Merge:
    """DX-M: one helper's donated rows merged into its own fused call, for one DSA layer.

    Layout: keys [own Kc | donor d0 K0 | donor d1 K1 | ...]; rows [donated parts in plan order | own Rc]. Donated rows
    go first: they are the deepest rows, and the persistent kernel claims its 8-row blocks in order, so the long
    blocks start first (rows-last cost +0.5 ms of tail in PF-IDX2's K1).
    - begin (host, at the layer's IDX-RS phase A): allocate the merged buffers on the main stream; the side stream
      waits KEYS[d] >= epoch, then copy-engine pulls straight into them: keys + scales (2 per donation) and q, weights,
      ends (3 per part). No SMs; overlaps the main stream's earlier chunks and own-row staging.
    - own(): the main stream copies the merge chunk's own keys / scales / q / weights / starts / ends into the head /
      tail, sets the donated rows' starts to their donor's key offset, waits for the pull, adds the offset to their
      ends, runs ONE fused call, and copies the own rows into the top-k buffer. The side stream then pushes the
      donated rows into each donor's IDX rows (copy engine) and writes IDX = epoch at each donor.
    - finish(): if the layer never reached the merge chunk (an early return), score the donated rows alone over the
      same buffers and signal: a donor never waits on a flag that does not come.
    Exactness: the same fused op on the same per-row inputs; rows see only their own key range [start, end), so only
    the call grouping (the gate's sample grid) changes: sets equal up to the kernel's tie order (Q2, as IDX-RS)."""

    def __init__(self, dx: "DX", epoch: int, donations, Kc: int, Rc: int, chunk=None, own_min: int | None = None,
                 don_min: int | None = None):
        self.dx, self.epoch, self.Kc, self.Rc, self.chunk = dx, epoch, Kc, Rc, chunk
        # host lower bounds on the own / donated rows' visible keys (TOPK-RACE split guard; None = unknown)
        self.own_min, self.don_min = own_min, don_min
        self.done = False
        dev = dx.device
        me = dx.rank
        self.parts = []  # (donor, t0, t1, r0, koff, t_first)
        self.pulls = []  # (donor, K, s_off, [(t0, r0, m, qo, wo, eo)], koff)
        koff, r = Kc, 0
        for d, K, parts, t_first in donations:
            s_off, po, _ = layout(K, parts)
            mine = []
            for h, t0, t1 in parts:
                if h != me:
                    continue
                qo, wo, eo, m = po[t0]
                mine.append((t0, r, m, qo, wo, eo))
                self.parts.append((d, t0, t1, r, koff, t_first))
                r += m
            if mine:
                self.pulls.append((d, K, s_off, mine, koff))
                koff += K
        self.M, self.K = r, koff
        R = self.M + Rc
        self.vals = torch.empty(self.K, D, dtype=torch.float8_e4m3fn, device=dev)
        self.sc = torch.empty(self.K, dtype=torch.float32, device=dev)
        self.q = torch.empty(R, H, D, dtype=torch.float8_e4m3fn, device=dev)
        self.w = torch.empty(R, H, dtype=torch.float32, device=dev)
        self.ks = torch.empty(R, dtype=torch.int32, device=dev)
        self.ke = torch.empty(R, dtype=torch.int32, device=dev)
        self.out = torch.empty(R, dx.topk, dtype=torch.int32, device=dev)
        s = torch.cuda.current_stream(dev)
        x = dx.side
        x.wait_stream(s)  # the merged buffers were allocated on s
        u8 = lambda t: t.view(torch.uint8).view(-1)  # noqa: E731
        for d, K, s_off, mine, ko in self.pulls:
            dx.ops.wait(x, dx._keys_flag(me, d), epoch)
            src = dx.p_send[d]
            with torch.cuda.stream(x):
                u8(self.vals[ko : ko + K]).copy_(src[: K * D])
                u8(self.sc[ko : ko + K]).copy_(src[s_off : s_off + K * 4])
                for t0, r0, m, qo, wo, eo in mine:
                    u8(self.q[r0 : r0 + m]).copy_(src[qo : qo + m * QB])
                    u8(self.w[r0 : r0 + m]).copy_(src[wo : wo + m * WB])
                    u8(self.ke[r0 : r0 + m]).copy_(src[eo : eo + m * EB])
        self.ev = torch.cuda.Event()
        self.ev.record(x)

    def _donated_ranges(self) -> None:
        """Main stream: donated rows' starts = their donor's key offset; after the pull, ends += that offset."""
        for _, t0, t1, r0, koff, _ in self.parts:
            self.ks[r0 : r0 + (t1 - t0)].fill_(koff)
        torch.cuda.current_stream(self.dx.device).wait_event(self.ev)
        for _, t0, t1, r0, koff, _ in self.parts:
            self.ke[r0 : r0 + (t1 - t0)].add_(koff)

    def _push_signal(self, rows: int) -> None:
        """Side stream, after the fused call: donated rows -> each donor's IDX rows, then IDX = epoch at each donor."""
        dx = self.dx
        x = dx.side
        x.wait_stream(torch.cuda.current_stream(dx.device))
        self.out.record_stream(x)
        with torch.cuda.stream(x):
            for d, t0, t1, r0, _, t_first in self.parts:
                dx.helper_out(d, t0 - t_first, t1 - t0).copy_(self.out[r0 : r0 + (t1 - t0)])
        dx.helper_signal(self.epoch, [p[0] for p in self.parts], stream=x)
        self.done = True

    def own(self, fused_op, k_quant, k_scale_fp32, q, w, ks, ke, topk_out) -> None:
        """The merge chunk's own rows (k_quant [Kc, 128] fp8, k_scale_fp32 [Kc], q [Rc, 32, 128], w [Rc, 32], ks / ke
        [Rc] relative to the chunk's keys, topk_out [Rc, top-k] view of the top-k buffer)."""
        M, Kc = self.M, self.Kc
        assert k_quant.shape[0] == Kc and q.shape[0] == self.Rc, (k_quant.shape, Kc, q.shape, self.Rc)
        self.vals[:Kc].copy_(k_quant)
        self.sc[:Kc].copy_(k_scale_fp32)
        self.q[M:].copy_(q.reshape(self.Rc, H, D))
        self.w[M:].copy_(w.reshape(self.Rc, H))
        self.ks[M:].copy_(ks)
        self.ke[M:].copy_(ke)
        self._donated_ranges()
        self.out[:, 0].fill_(-1)  # slot 0 = -1 until written: the TOPK-RACE census counts unwritten rows exactly
        mv = min(self.own_min, self.don_min) if (self.own_min and self.don_min) else None
        fused_call(fused_op, self.q, self.vals, self.sc, self.w, self.ks, self.ke, self.out, min_visible=mv)
        topk_out.copy_(self.out[M:])
        self._push_signal(M)

    def finish(self, fused_op) -> bool:
        """Donated rows alone (the layer did not reach the merge chunk). Returns True when it had to run."""
        if self.done:
            return False
        M = self.M
        self._donated_ranges()
        self.out[:M, 0].fill_(-1)
        fused_call(fused_op, self.q[:M], self.vals, self.sc, self.w[:M], self.ks[:M], self.ke[:M], self.out[:M],
                   min_visible=self.don_min)
        self._push_signal(M)
        return True
