# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels of the request-owner MLA (runtime.mla_owner). One rank of the TP group runs
a request's attention over all heads, projects the latents and stores the BF16 value
rows into the mailboxes of the ranks that hold the heads; those gate the rows as they
land."""

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32

from ...symm import peer_rendezvous
from ..common.primitives import (
    alloc,
    at,
    bf16x2,
    copy_g2s,
    launch,
    load_volatile,
    load_words,
    mma_into,
    no_neg_zero,
    published,
    sigmoid,
    store_relaxed,
    store_words,
    unpack_bf16,
    zeros,
)
from ..dsa.index import insert_key
from .query import MlaQuery

EMPTY = 0x80000000  # two BF16 halves no value row holds (no_neg_zero)
# An indexer cache page: tokens, and the bytes a token takes there and in the KV cache.
UNIT, KEY, KV = 64, 132, 576


class OwnedRows:
    """The rows of this rank's seats: `seats` holds each seat's batch request (-1:
    idle), `pages` its pages of `page` tokens. Per seat its length, per seat token its
    batch row (-1: idle; `take`: 0), key count and slot in the owner cache."""

    def __init__(self, seats: int, q: int, page: int):
        self.seats, self.q, self.page = seats, q, page

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, 1, (self.seats * self.q + 31) // 32 * 32)

    @cute.kernel
    def kernel(self, args):
        seats, pages, seq_lens, lengths, rows, take, ends, slots = args
        tid, _, _ = cute.arch.thread_idx()
        cute.arch.griddepcontrol_wait()
        if tid < self.seats * self.q:
            seat, j = tid // self.q, tid % self.q
            request, length, last = seats[seat], Int32(0), Int32(0)
            row, slot = Int64(-1), Int64(-1)
            if request >= 0:
                length = seq_lens[request]
                last = length - self.q + j + 1
                row = Int64(request * self.q + j)
                page = pages[seat, (last - 1) // self.page]
                slot = Int64(page) * self.page + (last - 1) % self.page
            if j == 0:
                lengths[seat] = length
            rows[tid], ends[tid], slots[tid] = row, last, slot
            take[tid] = max(row, Int64(0))


class RowTake:
    """`out` = x[take]: `rows` BF16 rows of `width`. The next kernel launches at once
    (it loads weights before its PDL wait)."""

    def __init__(self, rows: int, width: int):
        self.grid = rows, 4, 1
        self.threads = width // 32
        assert width % 1024 == 0

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, self.threads)

    @cute.kernel
    def kernel(self, args):
        x, take, out = args
        tid, _, _ = cute.arch.thread_idx()
        row, part, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        column = (part * self.threads + tid) * 8
        words = load_words(at(x, Int32(take[row]), column), count=4, mutable=True)
        store_words(at(out, row, column), words)


class ValuePush:
    """W_UV over the owner's latents [B, H, 512] into the head ranks' mailboxes (`per`
    heads each), at batch row `rows` past `first`. MlaValue's tiles and precision."""

    def __init__(self, heads: int, batch: int, per: int):
        self.heads, self.batch, self.per = heads, batch, per
        self.grid = (4, heads, (batch + 15) // 16)

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, 128)

    @cute.kernel
    def kernel(self, args):
        latent, w_uv, rows, peers, first = args
        smem = cutlass.utils.SmemAllocator()
        staged = alloc(smem, BFloat16, (16, 544), 128)
        values = alloc(smem, BFloat16, (16, 40), 16)
        tid, _, _ = cute.arch.thread_idx()
        chunk, head, tile = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        t0, v = tile * 16, chunk * 32 + warp * 8 + group
        weights = [
            load_words(at(w_uv, head, 32 * c + 8 * quarter, v), count=4)
            for c in range(16)
        ]
        cute.arch.griddepcontrol_wait()
        for c in range(tid, 16 * 64, 128):
            r, j = c // 64, c % 64
            if t0 + r < self.batch:
                dst = staged.iterator + r * 544 + j * 8
                copy_g2s(dst, at(latent, t0 + r, head, j * 8))
        cute.arch.cp_async_commit_group()
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        parts = zeros((2, 4), Float32)
        for c in cutlass.range_constexpr(16):
            x, y = (
                load_words(
                    staged.iterator + r * 544 + 32 * c + 8 * quarter,
                    count=4,
                    shared=True,
                )
                for r in (group, group + 8)
            )
            for s in cutlass.range_constexpr(2):
                a = (x[2 * s], y[2 * s], x[2 * s + 1], y[2 * s + 1])
                b = (weights[c][2 * s], weights[c][2 * s + 1])
                mma_into(parts[s, None], a, b, bf16=True)
        for r in cutlass.range_constexpr(2):
            low = parts[0, 2 * r] + parts[1, 2 * r]
            high = parts[0, 2 * r + 1] + parts[1, 2 * r + 1]
            spot = values.iterator + (group + 8 * r) * 40 + warp * 8 + 2 * quarter
            store_words(spot, (no_neg_zero(bf16x2(low, high)),), shared=True)
        cute.arch.sync_threads()
        if tid < 64:
            r, k = tid // 4, tid % 4
            if t0 + r < self.batch:
                row = rows[t0 + r]
                if row >= 0:
                    words = load_words(
                        values.iterator + r * 40 + 8 * k, count=4, shared=True
                    )
                    slot = (first + row) * self.per + head % self.per
                    col = chunk * 32 + 8 * k
                    box = peers[head // self.per]
                    store_relaxed(box + (slot * 128 + col) * 2, words)


class ValueGather:
    """Polls this rank's heads of every owned request's rows, empties the mailbox and
    gates: `output` [B, H * 128]. Requests nobody owns (padding) are zero."""

    def __init__(self, heads: int, batch: int, q: int):
        self.heads, self.batch, self.q = heads, batch, q
        self.grid = ((batch + 15) // 16, heads, 1)

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, 256)

    @cute.kernel
    def kernel(self, args):
        box, gate, owned, output = args
        tid, _, _ = cute.arch.thread_idx()
        tile, head, _ = cute.arch.block_idx()
        t, chunk = tile * 16 + tid // 16, tid % 16
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if t < self.batch:
            col = head * 128 + chunk * 8
            out = [Uint32(0) for _ in range(4)]
            if owned[t // self.q] != 0:
                gates = load_words(at(gate, t, col), count=4, mutable=True)
                source = at(box, t, head, chunk * 8)
                words = load_volatile(source, count=4)
                while not published(words):
                    words = load_volatile(source, count=4)
                store_relaxed(source, (Uint32(EMPTY),) * 4)
                for e in cutlass.range_constexpr(4):
                    v, g = unpack_bf16(words[e]), unpack_bf16(gates[e])
                    low, high = (v[k] * sigmoid(g[k], False) for k in range(2))
                    out[e] = bf16x2(low, high)
            store_words(at(output, t, col), tuple(out))


class CacheInsert(MlaQuery):
    """The KV and indexer key rows of the tokens this rank's cache shard holds (slot >=
    0), as MlaQuery and DsaIndex write them. `key`: the wk column."""

    def __init__(self, heads: int, batch: int, key: int, mx: bool):
        super().__init__(heads, batch, dsa=True, fp8=True)
        self.key, self.mx = key, mx

    @cute.jit
    def __call__(self, *args):
        launch(self.write, args, self.batch, 128)

    @cute.kernel
    def write(self, args):
        x, kv_norm, cache, slots, k_scale, eps = args[:6]
        norm_w, norm_b, keys, key_slots, key_eps = args[6:]
        ss = alloc(cutlass.utils.SmemAllocator(), Float32, (8, 2))
        tid, _, _ = cute.arch.thread_idx()
        token, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        row = (x, kv_norm, kv_norm, kv_norm, kv_norm, cache, slots, k_scale)
        self.insert((*row, k_scale, eps), ss, token, 0, True, tid)
        if tid // 32 == 3:
            key = x, self.key, norm_w, norm_b, keys, key_slots, token, key_eps
            insert_key(*key, self.mx, tid % 32)


def word(address, i):
    return Int32(load_words(address + Int64(i) * 4, count=1, mutable=True)[0])


class CacheCopy:
    """This rank's shard of requests' cached tokens, for every layer, into the copies of
    their owners. An item is an index page of the shard: the owner, the request's row in
    the block tables, the page's position there, and the owner's `size` pages that take
    its tokens (every `size`-th one of each; -1: past the copy). `page`: index pages a
    KV block, `span`: of a layer's copies. `grid` blocks share the items. `sources`
    [layers, 4]: the KV and index caches, the bytes from a block and a page to the
    next."""

    def __init__(self, layers, size, rank, page, span, grid):
        self.layers, self.size, self.rank = layers, size, rank
        self.page, self.span, self.grid = page, span, grid

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, 4 * KV // 16)

    @cute.kernel
    def kernel(self, args):
        items, sources, copies, blocks, block_stride, pages, page_stride, count = args
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane, column = tid // (KV // 16), tid % (KV // 16)
        turn = UNIT // self.size  # tokens an owner page takes
        cute.arch.griddepcontrol_wait()
        for n in range(cta, count * self.layers, self.grid):
            layer = n % self.layers
            item = items + Int64(n // self.layers) * (4 * (3 + self.size))
            owner, row, shard = (word(item, i) for i in range(3))
            block = word(blocks + Int64(row) * block_stride, shard // self.page)
            kv = sources[layer, 0] + Int64(block) * sources[layer, 2]
            kv += shard % self.page * (UNIT * KV) + column * 16
            unit = Int64(word(pages + Int64(row) * page_stride, shard))
            key = sources[layer, 1] + unit * sources[layer, 3]
            unit = Int64(layer) * self.span
            kv_copy = copies[owner, 0] + unit * (UNIT * KV) + column * 16
            key_copy = copies[owner, 1] + unit * (UNIT * KEY)
            for part in cutlass.range_constexpr(4):
                first = lane * 16 + part * 4
                target = Int64(word(item, 3 + first // turn))
                if target >= 0:
                    tokens = [first + j for j in range(4)]
                    places = [t % turn * self.size + self.rank for t in tokens]
                    kv_to = kv_copy + target * (UNIT * KV)
                    key_to = key_copy + target * (UNIT * KEY)
                    latents = [
                        load_words(kv + t * KV, count=4, mutable=True) for t in tokens
                    ]
                    for j in cutlass.range_constexpr(4):
                        store_words(kv_to + places[j] * KV, latents[j])
                    if column < 8:
                        for j in cutlass.range_constexpr(4):
                            source = key + tokens[j] * 128 + column * 16
                            store_words(
                                key_to + places[j] * 128 + column * 16,
                                load_words(source, count=4, mutable=True),
                            )
                    if column == 8:
                        for j in cutlass.range_constexpr(4):
                            scale = load_words(
                                key + UNIT * 128 + tokens[j] * 4, count=1, mutable=True
                            )
                            store_words(key_to + UNIT * 128 + places[j] * 4, scale)


class ValueBox:
    """[2, rows, H, 128] BF16 value rows of this rank's heads (two parities of layers),
    `EMPTY` until their owner stores them."""

    def __init__(self, group, device, rows, heads):
        import torch.distributed._symmetric_memory as symm_mem

        shape = 2, rows, heads, 128
        self.rows = symm_mem.empty(shape, dtype=torch.bfloat16, device=device)
        handle = peer_rendezvous(self.rows, group)
        self.peers = torch.tensor(handle.buffer_ptrs, dtype=torch.int64, device=device)
        self.rows.view(torch.int32).fill_(EMPTY - (1 << 32))
