# Copyright (c) 2025, Tri Dao.

from dataclasses import dataclass
from typing import Union, Tuple

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync


from quack import layout_utils
from . import utils as utils


def pack_gqa_layout(T, qhead_per_kvhead, nheads_kv, head_idx, seqlen_idx=0):
    """Reshape a tensor to fold qhead_per_kvhead into the seqlen dimension (mode ``seqlen_idx``,
    0 by default).

    The head dimension is at mode ``head_idx``. All other modes are kept as-is (e.g. headdim
    for Q/O tensors, batch).

    For Q/O tensors (head_idx=2):
        (seqlen_q, headdim, nheads, batch, ...) -> ((qhead_per_kvhead, seqlen_q), headdim, nheads_kv, batch, ...)
    For LSE tensors (head_idx=1):
        (seqlen_q, nheads, batch, ...) -> ((qhead_per_kvhead, seqlen_q), nheads_kv, batch, ...)
    For a (batch, seqlen_q, nheads, headdim) tensor (head_idx=2, seqlen_idx=1):
        -> (batch, (qhead_per_kvhead, seqlen_q), nheads_kv, headdim)
    """
    head_stride = T.stride[head_idx]
    shape_packed, stride_packed = list(T.shape), list(T.stride)
    shape_packed[seqlen_idx] = (qhead_per_kvhead, T.shape[seqlen_idx])
    stride_packed[seqlen_idx] = (head_stride, T.stride[seqlen_idx])
    shape_packed[head_idx] = nheads_kv
    stride_packed[head_idx] = head_stride * qhead_per_kvhead
    return cute.make_tensor(
        T.iterator, cute.make_layout(tuple(shape_packed), stride=tuple(stride_packed))
    )


# NOTE [bwd pack_gqa]: the SM100 backward packs GQA the way the forward does. The
# qhead_per_kvhead query heads of a KV head are folded into the rows of the Q tile through
# pack_gqa_layout (row r of the packed sequence = head r % qh at token r // qh); one tile
# iterates over the packed rows per KV head, and dK / dV stay in TMEM across the group (no
# fp32 accumulate, no dK / dV postprocess). Q / dO / LSE (and dQ in the postprocess) are packed
# views of the per-head tensors. The per-KV-head scratch buffers (LSE_log2, dPsum, dQaccum,
# dQ_semaphore) are allocated directly in packed row order, qhead_per_kvhead rows per token;
# their varlen offsets come from seqlen_info.sequence_row_offset.


def select_modes(T, order):
    """``T`` with its modes permuted to ``order`` (a full permutation), same data."""
    assert sorted(order) == list(range(cute.rank(T))), f"{order} is not a permutation of modes"
    return cute.make_tensor(T.iterator, cute.select(T.layout, mode=order))


def _heads_first_order(T, head_idx):
    """Mode permutation swapping the seqlen mode (0) with the head mode; its own inverse."""
    return [head_idx, *range(1, head_idx), 0, *range(head_idx + 1, cute.rank(T))]


def qheads_first_tma_view(T, qhead_per_kvhead_valid, head_idx):
    """Return a heads-first TMA source with a dynamic extent equal to the real head count.

    .. note:: In-kernel Q-head padding (MLA).
        MQA only. Each tile (CTA) covers one token, its heads padded to 64 or 128 rows: sparse
        and the kb64 mainloop (``config.sparse_mla_qhead_tile``), and the dense 2CTA kernel
        (``config.mla_2cta_pads_dense_qheads``). The heads-first view
        ``(nheads, ..., seqlen, ...)`` has a dynamic head extent so CuTe can tile it
        without requiring divisibility. TMA zero-fills out-of-bounds loads and drops
        out-of-bounds stores, avoiding padded operand copies in global memory.
        ``regroup_padded_qheads`` folds the TMA coordinate tensor into the packed
        ``(qhead, seqlen)`` layout. Non-TMA LSE, row_max, and learnable-sink accesses
        need head guards: the hierarchical packed layout wraps padded heads into
        the next token. The caller allocates dPsum/scaleP at tile width with finite
        padding. TMA loads zero padded Q rows in forward and dO/P rows in backward.
        These rows produce dS = 0 and contribute nothing to dK/dV.
    """
    T = select_modes(T, _heads_first_order(T, head_idx))
    shape = (cutlass.Int32(qhead_per_kvhead_valid), *T.shape[1:])
    return cute.make_tensor(T.iterator, cute.make_layout(shape, stride=T.stride))


def regroup_padded_qheads(tma_tensor, qhead_per_kvhead, head_idx):
    """Fold a ``qheads_first_tma_view`` coordinate tensor into the pack-GQA layout
    ``((qhead_per_kvhead, seqlen), ..., 1, ...)``: ``pack_gqa_layout`` with the tile's head
    count, after undoing the heads-first permutation.

    Not ``pack_gqa_layout`` itself: its KV-head stride ``head_stride * qhead_per_kvhead``
    scales a TMA basis stride, which the DSL fails to lower (ICE). The size-1 KV-head mode
    reuses the head basis instead.
    """
    T = tma_tensor
    order = _heads_first_order(T, head_idx)
    shape = [T.shape[i] for i in order]
    stride = [T.stride[i] for i in order]
    shape[0], stride[0] = (qhead_per_kvhead, shape[0]), (stride[head_idx], stride[0])
    shape[head_idx] = 1
    return cute.make_tensor(T.iterator, cute.make_layout(tuple(shape), stride=tuple(stride)))


def make_packgqa_tiled_tma_atom(
    op: cute.atom.CopyOp,
    gmem_tensor: cute.Tensor,
    smem_layout: Union[cute.Layout, cute.ComposedLayout],
    cta_tiler: Tuple[int, int],
    qhead_per_kvhead: int,
    head_idx: int,
):
    # This packing and unpacking of the layout is so that we keep the same TMA dimension as usual.
    # e.g. for (seqlen, d, nheads, b) layout, we still have 4D TMA after packing to
    # ((nheads, seqlen), d, b).
    # If we instead pack directly to ((qhead_per_kvhead, seqlen), d, nheads_kv, b) we'd have 5D TMA.
    # Pack headdim and seqlen dim into 1: (seqlen, d, nheads, b) -> ((nheads, seqlen), d, b)
    gmem_tensor = layout_utils.select(
        gmem_tensor, [head_idx, *range(head_idx), *range(head_idx + 1, cute.rank(gmem_tensor))]
    )
    gmem_tensor = cute.group_modes(gmem_tensor, 0, 2)
    assert cta_tiler[0] % qhead_per_kvhead == 0, (
        "CTA tile size in the seqlen dimension must be divisible by qhead_per_kvhead"
    )
    tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
        op,
        gmem_tensor,
        smem_layout,
        ((qhead_per_kvhead, cta_tiler[0] // qhead_per_kvhead), cta_tiler[1]),  # No mcast
    )
    # Unpack from ((nheads, seqlen), d, b) -> ((qhead_per_kvhead, seqlen), d, nheads_kv, b)
    T = tma_tensor
    shape_packed = (
        (qhead_per_kvhead, T.shape[0][1]),
        *[T.shape[i] for i in range(1, head_idx)],
        T.shape[0][0] // qhead_per_kvhead,
        *[T.shape[i] for i in range(head_idx, len(T.shape))],
    )
    stride_packed = (
        *[T.stride[i] for i in range(head_idx)],
        T.stride[0][0] * qhead_per_kvhead,
        *[T.stride[i] for i in range(head_idx, len(T.shape))],
    )
    tma_tensor = cute.make_tensor(T.iterator, cute.make_layout(shape_packed, stride=stride_packed))
    return tma_atom, tma_tensor


def unpack_gqa_layout(T, qhead_per_kvhead, head_idx):
    """Reverse of pack_gqa_layout: unfold qhead_per_kvhead from the seqlen dimension (mode 0).

    The head dimension is at mode ``head_idx``.  Modes before it (1..head_idx-1)
    are kept as-is (e.g. headdim for Q/O tensors), and modes after it are kept
    as-is (e.g. batch).

    For Q/O tensors (head_idx=2):
        ((qhead_per_kvhead, seqlen_q), headdim, nheads_kv, batch, ...) -> (seqlen_q, headdim, nheads, batch, ...)
    For LSE tensors (head_idx=1):
        ((qhead_per_kvhead, seqlen_q), nheads_kv, batch, ...) -> (seqlen_q, nheads, batch, ...)
    """
    seqlen_stride = T.stride[0][1]
    head_stride = T.stride[0][0]
    shape_unpacked = (
        T.shape[0][1],
        *[T.shape[i] for i in range(1, head_idx)],
        T.shape[head_idx] * qhead_per_kvhead,
        *[T.shape[i] for i in range(head_idx + 1, len(T.shape))],
    )
    stride_unpacked = (
        seqlen_stride,
        *[T.stride[i] for i in range(1, head_idx)],
        head_stride,
        *[T.stride[i] for i in range(head_idx + 1, len(T.shape))],
    )
    return cute.make_tensor(T.iterator, cute.make_layout(shape_unpacked, stride=stride_unpacked))


@dataclass
class PackGQA:
    m_block_size: cutlass.Constexpr[int]
    head_dim_padded: cutlass.Constexpr[int]
    check_hdim_oob: cutlass.Constexpr[bool]
    qhead_per_kvhead: cutlass.Constexpr[bool]

    @cute.jit
    def compute_ptr(
        self,
        tensor: cute.Tensor,
        cRows: cute.Tensor,
        tidx: cutlass.Int32,
        block: cutlass.Int32,
        threads_per_row: cutlass.Constexpr[int],
        num_threads: cutlass.Constexpr[int],
    ):
        num_ptr_per_thread = cute.ceil_div(cute.size(cRows), threads_per_row)
        tPrPtr = cute.make_rmem_tensor(num_ptr_per_thread, cutlass.Int64)
        for i in cutlass.range_constexpr(num_ptr_per_thread):
            row = i * num_threads + cRows[tidx % threads_per_row][0]
            idx = block * self.m_block_size + row
            m_idx = idx // self.qhead_per_kvhead
            h_idx = idx - m_idx * self.qhead_per_kvhead
            tPrPtr[i] = utils.elem_pointer(tensor, ((h_idx, m_idx),)).toint()
        return tPrPtr

    @cute.jit
    def load_Q(
        self,
        mQ: cute.Tensor,  # ((qhead_per_kvhead, seqlen_q), headdim)
        sQ: cute.Tensor,  # (m_block_size, head_dim_padded)
        gmem_tiled_copy: cute.TiledCopy,
        tidx: cutlass.Int32,
        block: cutlass.Int32,
        seqlen: cutlass.Int32,
    ):
        gmem_thr_copy = gmem_tiled_copy.get_slice(tidx)
        cQ = cute.make_identity_tensor((self.m_block_size, self.head_dim_padded))
        tQsQ = gmem_thr_copy.partition_D(sQ)
        tQcQ = gmem_thr_copy.partition_S(cQ)
        t0QcQ = gmem_thr_copy.get_slice(0).partition_S(cQ)
        tQpQ = utils.predicate_k(tQcQ, limit=mQ.shape[1])
        tQcQ_row = tQcQ[0, None, 0]
        threads_per_row = gmem_tiled_copy.layout_tv_tiled.shape[0][0]
        assert cute.arch.WARP_SIZE % threads_per_row == 0, "threads_per_row must divide WARP_SIZE"
        num_threads = gmem_tiled_copy.size
        tPrQPtr = self.compute_ptr(mQ[None, 0], tQcQ_row, tidx, block, threads_per_row, num_threads)
        for m in cutlass.range_constexpr(cute.size(tQsQ.shape[1])):
            q_ptr_i64 = utils.shuffle_sync(
                tPrQPtr[m // threads_per_row], m % threads_per_row, width=threads_per_row
            )
            q_gmem_ptr = cute.make_ptr(
                mQ.element_type, q_ptr_i64, cute.AddressSpace.gmem, assumed_align=16
            )
            if (
                t0QcQ[0, m, 0][0]
                < seqlen * self.qhead_per_kvhead - block * self.m_block_size - tQcQ_row[0][0]
            ):
                mQ_cur = cute.make_tensor(q_gmem_ptr, (self.head_dim_padded,))
                elems_per_load = cute.size(tQsQ.shape[0][0])
                mQ_cur_copy = cute.tiled_divide(mQ_cur, (elems_per_load,))
                for k in cutlass.range_constexpr(cute.size(tQsQ.shape[2])):
                    ki = tQcQ[0, 0, k][1] // elems_per_load
                    pred = None
                    if cutlass.const_expr(self.check_hdim_oob):
                        # Slicing one K group drops tiled-copy predicate broadcasting,
                        # so expand its transaction predicate to the copy operand.
                        pred = cute.make_fragment_like(tQsQ[None, m, k], cutlass.Boolean)
                        pred.fill(tQpQ[0, m, k])
                    cute.copy(
                        gmem_thr_copy,
                        mQ_cur_copy[None, ki],
                        tQsQ[None, m, k],
                        pred=pred,
                    )
            # We don't need to clear the sQ smem tiles since we'll only write out the valid outputs

    @cute.jit
    def store_LSE(
        self,
        mLSE: cute.Tensor,  # (qhead_per_kvhead, seqlen_q)
        tLSErLSE: cute.Tensor,  # (m_block_size, head_dim_padded)
        tiled_mma: cute.TiledMma,
        tidx: cutlass.Int32,
        block: cutlass.Int32,
        seqlen: cutlass.Int32,
    ):
        thr_mma = tiled_mma.get_slice(tidx)
        caccO = cute.make_identity_tensor((self.m_block_size, self.head_dim_padded))
        taccOcO = thr_mma.partition_C(caccO)
        taccOcO_row = layout_utils.reshape_acc_to_mn(taccOcO)[None, 0]
        assert cute.size(tLSErLSE) == cute.size(taccOcO_row)
        threads_per_row = tiled_mma.tv_layout_C.shape[0][0]
        assert cute.arch.WARP_SIZE % threads_per_row == 0, "threads_per_row must divide WARP_SIZE"
        assert cute.size(tLSErLSE) <= threads_per_row
        num_threads = tiled_mma.size
        tPrLSEPtr = self.compute_ptr(mLSE, taccOcO_row, tidx, block, threads_per_row, num_threads)
        for m in cutlass.range_constexpr(cute.size(tLSErLSE)):
            lse_ptr_i64 = utils.shuffle_sync(
                tPrLSEPtr[m // threads_per_row],
                m % threads_per_row,
                width=threads_per_row,
            )
            lse_gmem_ptr = cute.make_ptr(
                mLSE.element_type, lse_ptr_i64, cute.AddressSpace.gmem, assumed_align=4
            )
            row = block * self.m_block_size + taccOcO_row[m][0]
            # Only the thread corresponding to column 0 writes out the lse to gmem
            if taccOcO[0][1] == 0 and row < seqlen * self.qhead_per_kvhead:
                mLSE_copy = cute.make_tensor(lse_gmem_ptr, (1,))
                mLSE_copy[0] = tLSErLSE[m]

    @cute.jit
    def store_O(
        self,
        mO: cute.Tensor,  # ((qhead_per_kvhead, seqlen_q), headdim)
        tOrO: cute.Tensor,  # (m_block_size, head_dim_padded) split across threads according to gmem_tiled_copy
        gmem_tiled_copy: cute.TiledCopy,
        tidx: cutlass.Int32,
        block: cutlass.Int32,
        seqlen: cutlass.Int32,
    ):
        gmem_thr_copy = gmem_tiled_copy.get_slice(tidx)
        cO = cute.make_identity_tensor((self.m_block_size, self.head_dim_padded))
        tOcO = gmem_thr_copy.partition_S(cO)
        t0OcO = gmem_thr_copy.get_slice(0).partition_S(cO)
        tOpO = utils.predicate_k(tOcO, limit=mO.shape[1])
        tOcO_row = tOcO[0, None, 0]
        threads_per_row = gmem_tiled_copy.layout_tv_tiled.shape[0][0]
        assert cute.arch.WARP_SIZE % threads_per_row == 0, "threads_per_row must divide WARP_SIZE"
        num_threads = gmem_tiled_copy.size
        tPrOPtr = self.compute_ptr(mO[None, 0], tOcO_row, tidx, block, threads_per_row, num_threads)
        for m in cutlass.range_constexpr(cute.size(tOrO.shape[1])):
            o_ptr_i64 = utils.shuffle_sync(
                tPrOPtr[m // threads_per_row], m % threads_per_row, width=threads_per_row
            )
            o_gmem_ptr = cute.make_ptr(
                mO.element_type, o_ptr_i64, cute.AddressSpace.gmem, assumed_align=16
            )
            if (
                t0OcO[0, m, 0][0]
                < seqlen * self.qhead_per_kvhead - block * self.m_block_size - tOcO_row[0][0]
            ):
                mO_cur = cute.make_tensor(o_gmem_ptr, (self.head_dim_padded,))
                elems_per_load = cute.size(tOrO.shape[0][0])
                mO_cur_copy = cute.tiled_divide(mO_cur, (elems_per_load,))
                for k in cutlass.range_constexpr(cute.size(tOrO.shape[2])):
                    ki = tOcO[0, 0, k][1] // elems_per_load
                    pred = None
                    if cutlass.const_expr(self.check_hdim_oob):
                        pred = cute.make_fragment_like(tOrO[None, m, k], cutlass.Boolean)
                        pred.fill(tOpO[0, m, k])
                    cute.copy(
                        gmem_thr_copy,
                        tOrO[None, m, k],
                        mO_cur_copy[None, ki],
                        pred=pred,
                    )
