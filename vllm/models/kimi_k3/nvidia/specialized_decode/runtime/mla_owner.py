# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_K31_MLA_REQ_OWNER: the hybrid decode's DSA layers (TP = DCP = G) run each
request's attention on one GPU of the group.

The stock split gives every rank 96 / G heads and 1 / G of every request's tokens, so
each layer gathers the queries, merges the top-k and merges the partial softmaxes over
the group. Here a request's owner holds a copy of its whole MLA and indexer cache and
runs the TP1 core (all 96 heads) over it. The W_UV rows go to the ranks that hold the
heads, which gate them and run the unchanged o_proj partial and all-reduce.

The engine's DCP cache stays the source of truth: every step still writes its shard,
and a request's copy is filled from it over NVLink before the request's first owner
step, and after a step outside this path from where it fell behind. A request keeps its
owner until it leaves; a new one goes to the rank with the fewest pages in use. Every
rank runs the same page allocator for all ranks' pools from the scheduler's counts. A
step whose requests do not fit in the pools replays the stock DCP graph instead.
The full blocks of a request that a KV transfer brought are copied beside the running
step, the rest before the request's first one. The former keep the shards' order: of the
G pages for a block of every shard, page r holds rank r's. Attention does not see the
order of its keys: only the end of a request, which its rows see to different depths,
needs the tokens in order.

With VLLM_K31_MLA_REQ_MOVE a transferred request also moves to another rank when that
evens out the pages: its full blocks are copied to a second seat beside a few steps,
then it changes owner.

Precision is the DCP path's: BF16 projections with FP32 accumulation, the FP8 caches,
BF16 value rows on the wire. The softmax runs over all selected keys at once instead of
per shard, and the indexer logits follow `indexer_logits_dtype` as at TP1."""

import weakref
from operator import itemgetter
from types import SimpleNamespace

import cuda.bindings.driver as cuda
import numpy as np
import torch
import torch.distributed as dist
from cutlass import Float32, Int32, Int64
from cutlass.cute import compile as compile_kernel
from cutlass.cute.runtime import make_fake_stream

import vllm.envs as envs
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.utils.deep_gemm import mqa_logits_use_mx_scales
from vllm.v1.worker.gpu.drs import keep_graph

from ..cutedsl.common.host import layout, stream, to_cute
from ..cutedsl.dsa.attn_fi import dsa_on_flashinfer
from ..cutedsl.dsa.prepared import PreparedDsa
from ..cutedsl.gemm.decode import DecodeProjection
from ..cutedsl.mla.owner import (
    CacheCopy,
    CacheInsert,
    OwnedRows,
    RowTake,
    ValueBox,
    ValueGather,
    ValuePush,
)
from ..symm import peer_rendezvous
from .providers import dsa_scratch, pack_dsa_projection, projection_policies

logger = init_logger(__name__)

HEADS, PAGE, INDEX_PAGE = 96, 1408, 64
SPLIT = PAGE // INDEX_PAGE  # index pages per page
KV_BYTES, INDEX_BYTES = 576, 132  # per token
# The packed projection row: q_a 1536 | kv_a 576 | gate 1536 | wk 128 | wv 32 (TP8).
# The owner reads all but the gate, the cache shard and the gate the middle.
Q_A, KV_A, INDEX = 1536, 576, 160
TABLES = 32  # staged tables in flight
MOVE_STEPS = 3  # steps beside which a moving request's blocks are copied


class View:
    """`base` with some attributes replaced."""

    def __init__(self, base, **fields):
        self.__dict__.update(fields, _base=base)

    def __getattr__(self, name):
        return getattr(self._base, name)


def supported(runtime) -> str | None:
    """Why the layout keeps the DCP path (None: it can run on owners)."""
    layers = [a.layer.self_attn for a in runtime.attention.values() if a.kind == "dsa"]
    if not layers or runtime.q == 1:
        return "no DSA verify steps"
    if keep_graph():
        return "K31_DRS steps skip `prepare`"
    if runtime.tp != runtime.dcp or HEADS % runtime.tp:
        return f"TP {runtime.tp} DCP {runtime.dcp}"
    for attention in layers:
        layer, indexer = attention.mla_attn.mla_attn, attention.dsa_indexer
        if not dsa_on_flashinfer(attention) or layer.kv_cache_dtype == "nvfp4_ds_mla":
            return f"KV cache {layer.kv_cache_dtype}"
        if indexer.use_fp4_cache or indexer.dcp_rank != runtime.rank:
            return "indexer cache"
        if indexer._parallel_config.cp_kv_cache_interleave_size != 1:
            return "DCP interleave"
    return None


class MlaOwner:
    """The seats of one rank group, their cache copies and the owner cores."""

    def __init__(self, runtime, gib):
        self.runtime, self.q = runtime, runtime.q
        self.size = size = runtime.tp
        self.rank = runtime.rank
        self.group, self.device = runtime.group, runtime.device
        attention = [a for a in runtime.attention.values() if a.kind == "dsa"]
        self.batches = attention[0].wide
        self.requests = requests = max(self.batches) // self.q
        # Two seats above an even split: placement dodges ranks with long contexts.
        self.seats = seats = -(-requests // size) + 2
        self.rows = seats * self.q
        self.span = span = -(-runtime.max_context // PAGE)
        count = len(attention)
        page_bytes = PAGE * (KV_BYTES + INDEX_BYTES)
        self.pages = pages = int(gib * 2**30) // (count * page_bytes)

        # The allocator, for every rank's pool.
        self.seat_of: dict[str, tuple[int, int]] = {}
        self.behind: dict[str, int] = {}  # the first token a copy lacks
        # The engine's KV and index blocks copied as whole blocks (`admit`).
        self.whole: dict[str, np.ndarray] = {}
        self.moving: tuple[str, tuple[int, int], int] | None = None  # `balance`
        self.balanced: list[list[int]] = []  # `held` when last looked at
        self.free = [list(range(pages))[::-1] for _ in range(size)]
        self.retired: list[tuple[int, list[int]]] = []  # free after the next join
        self.held = [[0] * seats for _ in range(size)]
        self.map = np.zeros((size, seats, span), dtype=np.int32)

        # This rank's table: the batch request of each seat (-1: idle), whether a batch
        # request has a seat, and each seat's pages.
        width = seats + requests + seats * span
        self.table = torch.zeros(width, dtype=torch.int32, device=self.device)
        self.staged = torch.zeros((TABLES, width), dtype=torch.int32).pin_memory()
        self.placed: list | None = None
        self.turn = 0
        self.flag = torch.zeros(1, device=self.device)
        self.ahead = torch.cuda.Stream(device=self.device)
        self.passed: torch.cuda.Event | None = None  # the last prepare
        self.blocks: tuple[int, ...] | None = None  # bind
        self.engine: np.ndarray | None = None  # the engine's caches (`caches`)
        self.graphs: set[tuple[int, int]] = set()
        self.active = True  # False while capturing the DCP twins
        self.manager = lambda: None  # of the graphs with twins

        self.kv, self.peer_kv = self.shared(
            (count, pages * PAGE, KV_BYTES // 8), torch.int64
        )
        self.index, self.peer_index = self.shared(
            (count, pages * PAGE, INDEX_BYTES // 4), torch.int32
        )
        copies = [
            [kv.data_ptr(), index.data_ptr()]
            for kv, index in zip(self.peer_kv, self.peer_index)
        ]
        self.peers = np.array(copies)
        self.copies = torch.tensor(copies, dtype=torch.int64, device=self.device)
        ints = {"device": self.device, "dtype": torch.int32}
        longs = {"device": self.device, "dtype": torch.int64}
        self.lengths = torch.zeros(seats, **ints)
        self.ends = torch.zeros(self.rows, **ints)
        self.batch_rows = torch.full((self.rows,), -1, **longs)
        self.take = torch.zeros(self.rows, **longs)
        self.slots = torch.zeros(self.rows, **longs)
        self.parts = torch.arange(SPLIT, **ints)
        index = torch.zeros((seats, span * SPLIT), **ints)
        self.metadata = SimpleNamespace(
            block_table=self.table[seats + requests :].view(seats, span),
            block_size=PAGE,
            seq_lens=self.lengths,
            index_decode=SimpleNamespace(block_table=index, seq_lens=self.ends),
        )
        self.place([])

        self.box = ValueBox(self.group, self.device, max(self.batches), HEADS // size)
        # The owner cores' own shared rows (their batch differs from the DCP cores').
        self.scratch = SimpleNamespace(buffers={}, device=self.device)
        rows, dtype = self.rows, torch.bfloat16
        self.inputs = torch.empty((rows, 7168), dtype=dtype, device=self.device)
        self.head = torch.empty(
            (rows, Q_A + KV_A + INDEX), dtype=dtype, device=self.device
        )
        self.width = KV_A + HEADS // size * 128 + 128  # kv_a | gate | wk
        cells = Q_A + max(self.batches) * self.width
        self.tail = torch.empty(cells, dtype=dtype, device=self.device)
        self.side = torch.cuda.Stream(device=self.device)
        self.kernels: dict = {}
        self.layers = [OwnerLayer(self, a, i) for i, a in enumerate(attention)]
        for provider, layer in zip(attention, self.layers):
            provider.owner = layer
        first = self.layers[0].attention
        self.names = (
            first.mla_attn.mla_attn.layer_name,
            first.dsa_indexer.k_cache.prefix,
        )

    def shared(self, shape, dtype):
        """An allocation every rank of the group can store into, and its peers."""
        import torch.distributed._symmetric_memory as symm_mem

        local = symm_mem.empty(shape, dtype=dtype, device=self.device)
        handle = peer_rendezvous(local, self.group)
        return local, [handle.get_buffer(r, shape, dtype) for r in range(self.size)]

    def kernel(self, name, build, *args):
        if name not in self.kernels:
            fake = *args[:-1], make_fake_stream()
            self.kernels[name] = compile_kernel(build(), *fake)
        self.kernels[name](*args)

    # ---- in the captured graph --------------------------------------------------
    def start(self, batch, metadata):
        """The step's seat rows from the live sequence lengths."""
        self.graphs.add((batch, batch // self.q))
        self.kernel(
            ("rows", batch),
            lambda: OwnedRows(self.seats, self.q, PAGE),
            to_cute(self.table[: self.seats], 4),
            to_cute(self.metadata.block_table, 4),
            to_cute(metadata.seq_lens[: batch // self.q], 4),
            to_cute(self.lengths, 4),
            to_cute(self.batch_rows, 8),
            to_cute(self.take, 8),
            to_cute(self.ends, 4),
            to_cute(self.slots, 8),
            stream(self.device),
        )

    def capture_alternates(self, manager, full, capture):
        """The owner graphs exist: their DCP twins, into the same buffers and pool."""
        graphs, plan = manager.graphs, manager._capture_descs
        shapes = self.graphs
        descs = [d for d in plan.get(full, ()) if (d.num_tokens, d.num_reqs) in shapes]
        if manager._capture_mem_samples is not None:  # profiling only counts them
            manager._extra_stem_graph_count = len(descs)
            self.blocks = None  # the profiling caches go away
            return
        try:
            self.active = False
            manager.graphs, manager._capture_descs = {}, {full: descs}
            capture()
            twins = manager.graphs
        finally:
            self.active = True
            manager.graphs, manager._capture_descs = graphs, plan
        manager._owner_pair = twins, {d: graphs[d] for d in descs}
        self.manager = weakref.ref(manager)

    # ---- before the graph -------------------------------------------------------
    def bind(self, attn_groups):
        """The KV cache groups of the MLA and indexer caches, and the index pages from
        one block to the next (empty: `admit` cannot address them)."""
        groups = {n: g for by_id in attn_groups for g in by_id for n in g.layer_names}
        kv, index = (groups[name] for name in self.names)
        ids = kv.kv_cache_group_id, index.kv_cache_group_id
        stride = index.kernel_block_stride or SPLIT
        whole = (self.addresses()[:, 3] == INDEX_PAGE * INDEX_BYTES).all()
        self.blocks = (*ids, stride) if whole and kv.kernel_block_size is None else ()

    def release(self, request):
        self.behind.pop(request, None)
        self.whole.pop(request, None)
        if self.moving is not None and self.moving[0] == request:
            self.vacate(*self.moving[1])
            self.moving = None
        if request in self.seat_of:
            self.vacate(*self.seat_of.pop(request))

    def vacate(self, rank, seat):
        held, self.held[rank][seat] = self.held[rank][seat], 0
        self.retired.append((rank, self.map[rank, seat, :held].tolist()))

    def lightest(self):
        ranks = [r for r in range(self.size) if 0 in self.held[r]]
        rank = min(ranks, key=lambda r: sum(self.held[r]))
        return rank, self.held[rank].index(0)

    def hold(self, request, pages):
        """Grows the request's copy to `pages`, seating a new one; whether it fits."""
        rank, seat = self.seat_of.get(request) or self.lightest()
        held, free = self.held[rank][seat], self.free[rank]
        if pages <= held:
            return True
        if pages - held > len(free) and self.retired:
            self.join()
        if pages - held > len(free):
            return False
        if held == 0:
            self.seat_of[request] = rank, seat
            self.behind[request] = 0
        self.grow(rank, seat, pages)
        return True

    def grow(self, rank, seat, pages):
        held, free = self.held[rank][seat], self.free[rank]
        self.map[rank, seat, held:pages] = [free.pop() for _ in range(pages - held)]
        self.held[rank][seat] = pages
        self.placed = None

    def join(self):
        """Every rank's earlier steps and copies are done: retired pages are free."""
        torch.cuda.current_stream().wait_stream(self.ahead)
        dist.all_reduce(self.flag, group=self.group)
        for rank, pages in self.retired:
            self.free[rank] += pages
        self.retired.clear()

    def admit(self, request):
        """Copies the full blocks of a new request beside the running step. Only for a
        request prefilled elsewhere: no step in flight writes its blocks."""
        args = getattr(request.sampling_params, "extra_args", None) or {}
        transfer = args.get("kv_transfer_params") or {}
        full = request.num_computed_tokens // (PAGE * self.size)
        if not (transfer.get("remote_request_id") and full and self.passed):
            return
        if not self.blocks or full * self.size > len(self.free[self.lightest()[0]]):
            return
        self.hold(request.req_id, full * self.size)
        blocks = [request.block_ids[group][:full] for group in self.blocks[:2]]
        self.whole[request.req_id] = np.array(blocks)
        self.behind[request.req_id] = full * PAGE * self.size
        self.send(request.req_id, *self.seat_of[request.req_id])
        logger.info_once(
            "Request-owner MLA: copying the full blocks of transferred requests "
            "beside the step"
        )

    def send(self, request, rank, seat):
        """This rank's shard of the request's whole blocks to a seat, beside a step."""
        blocks = self.whole[request]
        pages = self.map[rank, seat, self.rank :: self.size][: blocks.shape[1]]
        pages = pages + np.arange(len(self.layers))[:, None] * self.pages
        self.ahead.wait_event(self.passed)
        stream = cuda.CUstream(self.ahead.cuda_stream)
        engine = self.addresses()
        for cache, units, size in (
            (0, 1, PAGE * KV_BYTES),
            (1, self.blocks[2], PAGE * INDEX_BYTES),
        ):
            source = blocks[cache] * (engine[:, 2 + cache, None] * units)
            source = engine[:, cache, None] + source
            target = self.peers[rank, cache] + pages * size
            for to, at in zip(target.ravel().tolist(), source.ravel().tolist()):
                if cuda.cuMemcpyDtoDAsync(to, at, size, stream)[0]:
                    raise RuntimeError("VLLM_K31_MLA_REQ_OWNER: copy failed")

    def balance(self):
        """Moves a request off the rank with the most pages, one at a time, if that
        lowers the most by a twentieth. It keeps its seat for MOVE_STEPS steps, while
        its whole blocks are copied; `copy` brings the rest."""
        if self.moving is not None:
            request, place, left = self.moving
            self.moving = request, place, left - 1
            if left == 0:
                self.vacate(*self.seat_of[request])
                self.seat_of[request] = place
                self.behind[request] = self.whole[request].shape[1] * PAGE * self.size
                self.moving = None
            return
        if self.held == self.balanced:
            return
        self.balanced = [list(seats) for seats in self.held]
        loads = [sum(seats) for seats in self.held]
        top = loads.index(max(loads))
        best = loads[top] * 0.95, None, 0, 0
        for request, (rank, seat) in self.seat_of.items():
            if rank != top or request not in self.whole:
                continue
            pages = self.held[rank][seat]
            for to in range(self.size):
                if 0 in self.held[to] and pages + self.size <= len(self.free[to]):
                    after = list(loads)
                    after[top] -= pages
                    after[to] += pages
                    best = min(
                        best, (max(after), request, to, pages), key=itemgetter(0)
                    )
        _, request, to, pages = best
        if request is not None:
            place = to, self.held[to].index(0)
            self.grow(*place, pages)
            self.send(request, *place)
            self.moving = request, place, MOVE_STEPS

    def prepare(self, batch, attn_metadata, attn_groups, graph, dummy):
        """Every rank, before each forward: seats and current copies for the batch if
        the step replays an owner graph; else its requests' copies fall behind."""
        if self.names[0] not in attn_metadata:  # the drafter's
            return
        if self.blocks is None:
            self.bind(attn_groups)
        requests = [] if dummy else batch.req_ids
        shape = batch.num_tokens_after_padding, batch.num_reqs_after_padding
        owned = graph and shape in self.graphs
        if owned:
            if envs.VLLM_K31_MLA_REQ_MOVE:
                self.balance()
            lengths = batch.seq_lens_cpu_upper_bound.tolist()
            owned = all(self.hold(r, -(-n // PAGE)) for r, n in zip(requests, lengths))
            self.select(owned)
        if owned:
            placed = [self.seat_of[r] for r in requests]
            if placed != self.placed:
                self.place(placed)
            self.copy(requests, lengths, attn_metadata)
        else:
            for request, computed in zip(requests, batch.num_computed_tokens_np):
                if request in self.seat_of:
                    self.behind.setdefault(request, int(computed))
        self.passed = torch.cuda.current_stream().record_event()

    def select(self, owned):
        """Has the step replay the owner graphs, or their DCP twins."""
        manager = self.manager()
        pair = getattr(manager, "_owner_pair", None)
        if pair is not None:
            manager.graphs.update(pair[owned])
        elif not owned:
            raise RuntimeError("VLLM_K31_MLA_REQ_OWNER: too few GiB for the requests")
        if not owned:
            logger.warning_once(
                "VLLM_K31_MLA_REQ_OWNER: the requests need more than %d pages of %d "
                "tokens on a GPU; such steps keep the DCP path",
                self.pages,
                PAGE,
            )

    def upload(self, array):
        array = torch.from_numpy(array.astype(np.int32))
        return array.pin_memory().to(self.device, non_blocking=True)

    def place(self, placed):
        self.placed, self.turn = placed, (self.turn + 1) % TABLES
        staged, seats = self.staged[self.turn], self.seats
        table = staged.numpy()
        table[:seats], table[seats : seats + self.requests] = -1, 0
        table[seats : seats + len(placed)] = 1
        for request, (rank, seat) in enumerate(placed):
            if rank == self.rank:
                table[seat] = request
        table[seats + self.requests :] = self.map[self.rank].ravel()
        self.table.copy_(staged, non_blocking=True)
        pages = self.metadata.block_table.unsqueeze(-1) * SPLIT + self.parts
        self.metadata.index_decode.block_table.copy_(pages.flatten(1))

    def copy(self, requests, lengths, attn_metadata):
        """The rest of the batch's copies that are behind, then the join."""
        stale = [i for i, r in enumerate(requests) if r in self.behind]
        if not stale:
            return
        blocks, index = (attn_metadata[name] for name in self.names)
        blocks, index = blocks.block_table, index.decode.block_table
        if index.shape[0] == blocks.shape[0] * self.q:
            index = index[:: self.q]  # expanded per token
        items, tokens = [], INDEX_PAGE * self.size
        for i in stale:
            # Host counts lead the accepted tokens by the drafts in flight.
            low = max(self.behind.pop(requests[i]) // tokens - 1, 0)
            if requests[i] in self.whole:
                low = max(low, self.whole[requests[i]].shape[1] * SPLIT)
            items.append(self.items(requests[i], i, low, -(-lengths[i] // tokens)))
        self.fill(items, blocks, index)
        self.join()

    def items(self, request, row, low, high):
        """CacheCopy's items of the request's index pages `low` to `high` of a shard."""
        rank, seat = self.seat_of[request]
        pages = np.arange(low * self.size, high * self.size)
        held = np.append(self.map[rank, seat, : self.held[rank][seat]], -1)
        pages = held[np.minimum(pages // SPLIT, len(held) - 1)] * SPLIT + pages % SPLIT
        shard = np.arange(low, high)
        head = np.full_like(shard, rank), np.full_like(shard, row), shard
        pages = np.where(pages < 0, -1, pages).reshape(-1, self.size)
        return np.column_stack([*head, pages])

    def addresses(self):
        """Every layer's `caches`, here and on the device (`sources`)."""
        engine = np.array([layer.caches() for layer in self.layers])
        if self.engine is None or (engine != self.engine).any():
            self.engine, self.sources = engine, torch.from_numpy(engine).to(self.device)
        return engine

    def fill(self, items, blocks, pages):
        """This rank's shard of requests into their owners' copies, for every layer.
        `blocks`, `pages`: the KV and index block tables the items' rows point into."""
        self.addresses()
        count, span = len(self.layers), self.pages * SPLIT
        items = self.upload(np.concatenate(items))
        self.kernel(
            "copy",
            lambda: CacheCopy(count, self.size, self.rank, SPLIT, span, 512),
            Int64(items.data_ptr()),
            to_cute(self.sources, 8),
            to_cute(self.copies, 8),
            Int64(blocks.data_ptr()),
            Int64(blocks.stride(0) * 4),
            Int64(pages.data_ptr()),
            Int64(pages.stride(0) * 4),
            Int32(len(items)),
            stream(self.device),
        )


class OwnerLayer:
    """One DSA layer on its owners (`run`: HybridAttention.run_core's place)."""

    def __init__(self, state, provider, number):
        self.state, self.number, self.parity = state, number, number % 2
        self.attention = attention = provider.layer.self_attn
        wrapper, indexer = attention.mla_attn, attention.dsa_indexer
        layer, size, rows = wrapper.mla_attn, state.size, state.rows
        self.kv = state.kv[number].view(torch.uint8).view(-1, PAGE, KV_BYTES)
        keys = state.index[number].view(torch.uint8).view(-1, INDEX_PAGE, INDEX_BYTES)

        packed = pack_dsa_projection(attention)
        split = Q_A + KV_A, packed.shape[0] - INDEX
        weight = torch.cat([packed[: split[0]], packed[split[1] :]])
        policies = projection_policies(size, weight.shape[0], (rows,))
        self.head = DecodeProjection(weight, (rows,), policies)
        weight = packed[Q_A : Q_A + state.width]
        policies = projection_policies(size, state.width, state.batches)
        self.tail = DecodeProjection(weight, state.batches, policies)

        q_b = self.gather(wrapper.q_b_proj.weight)
        uk = self.gather(layer.W_UK_T)
        uv = self.gather(layer.W_UV).transpose(1, 2).contiguous().transpose(1, 2)
        whole = View(
            attention,
            mla_attn=View(
                wrapper,
                mla_attn=View(layer, W_UK_T=uk, W_UV=uv),
                q_b_proj=SimpleNamespace(weight=q_b),
            ),
            dsa_indexer=View(
                indexer,
                dcp_rank=0,
                dcp_world_size=1,
                dcp_local_topk=0,
                k_cache=View(indexer.k_cache, kv_cache=keys),
            ),
        )
        runtime = state.runtime
        self.core = core = PreparedDsa(
            whole,
            {rows: self.head.weight.shape[0]},
            dsa_scratch(state.scratch, rows, whole),
            queries=(state.q,),
            kernels=runtime.fi_kernels or None,
            prims_ts_rows=runtime.prims_ts_rows or None,
        )
        core.prepare_cache(self.kv)

    def gather(self, weight):
        weight = weight.detach().contiguous()
        parts = [torch.empty_like(weight) for _ in range(self.state.size)]
        dist.all_gather(parts, weight, group=self.state.group)
        return torch.cat(parts)

    def caches(self):
        """The addresses of the engine's KV and indexer caches, then the bytes from a KV
        block and an index page to the next."""
        attention = self.attention
        kv = attention.mla_attn.mla_attn.kv_cache
        keys = attention.dsa_indexer.k_cache.kv_cache
        kv, keys = (c if isinstance(c, torch.Tensor) else c[0] for c in (kv, keys))
        assert kv[0].is_contiguous() and keys[0].is_contiguous()
        strides = (c.stride(0) * c.itemsize for c in (kv, keys))
        return kv.data_ptr(), keys.data_ptr(), *strides

    def run(self, x, local, caches, metadata, slot_mapping, q):
        state, batch = self.state, x.shape[0]
        if self.number == 0:
            state.start(batch, metadata)
        main, side = torch.cuda.current_stream(state.device), state.side
        tail = state.tail[Q_A : Q_A + batch * state.width].view(batch, -1)

        def beside(event):
            """From `event` on: the gate rows of the whole batch and this rank's shard
            of the engine's cache."""
            side.wait_event(event)
            with torch.cuda.stream(side):
                self.tail.run(x, tail)
                self.insert(caches[0], slot_mapping, batch)

        # Beside the owner core, or only from its top-k on, which leaves them the HBM.
        late = envs.VLLM_K31_DSA_SPLIT_SELECT
        if late:
            state.kernel(
                ("take", batch),
                lambda: RowTake(state.rows, x.shape[1]),
                to_cute(x),
                to_cute(state.take, 8),
                to_cute(state.inputs),
                stream(state.device),
            )
        else:
            beside(main.record_event())
            torch.index_select(x, 0, state.take, out=state.inputs)
        latent = self.core.run_latent(
            self.head.run(state.inputs, state.head),
            cache=self.kv,
            slots=state.slots,
            index_slots=state.slots,
            metadata=state.metadata,
            q=q,
            beside=beside if late else None,
        )
        state.kernel(
            "push",
            lambda: ValuePush(HEADS, state.rows, HEADS // state.size),
            to_cute(latent[:, :HEADS]),
            self.core.query_stage.views[4],
            to_cute(state.batch_rows, 8),
            to_cute(state.box.peers, 8),
            Int64(self.parity * state.box.rows.shape[1]),
            stream(state.device),
        )
        main.wait_stream(side)
        owned = state.table[state.seats :][: batch // q]
        gate = tail[:, KV_A : state.width - 128]
        heads = HEADS // state.size
        state.kernel(
            ("gather", batch),
            lambda: ValueGather(heads, batch, q),
            to_cute(state.box.rows[self.parity]),
            to_cute(gate),
            to_cute(owned, 4),
            to_cute(local),
            stream(state.device),
        )

    def insert(self, cache, slot_mapping, batch):
        state, wrapper = self.state, self.attention.mla_attn
        layer, indexer = wrapper.mla_attn, self.attention.dsa_indexer
        prefix, norm = indexer.k_cache.prefix, indexer.k_index_norm
        index_slots = get_forward_context().attn_metadata[prefix].slot_mapping
        keys = indexer.k_cache.kv_cache
        # Columns count from q_a's, which the tail leaves out.
        shape, strides = (batch, Q_A + state.width), (state.width, 1)
        rows = state.tail.as_strided(shape, strides)
        gate_end = Q_A + state.width - 128
        state.kernel(
            ("insert", batch, layout(cache), layout(keys)),
            lambda: CacheInsert(
                HEADS // state.size, batch, gate_end, mqa_logits_use_mx_scales()
            ),
            to_cute(rows),
            to_cute(wrapper.kv_a_layernorm.weight),
            to_cute(cache.view(torch.uint8)),
            to_cute(slot_mapping[layer.layer_name][:batch], 8),
            to_cute(self.core.query_stage.scales[1], 4),
            Float32(wrapper.q_a_layernorm.variance_epsilon),
            to_cute(norm.weight, 4),
            to_cute(norm.bias, 4),
            to_cute(keys),
            to_cute(index_slots[:batch], 8),
            Float32(norm.eps),
            stream(state.device),
        )


def build(runtime, gib):
    """The owner state of a hybrid step, or None (every rank decides alike)."""
    reason = supported(runtime)
    if reason is not None:
        logger.warning_once("VLLM_K31_MLA_REQ_OWNER: off, %s", reason)
        return None
    owner = MlaOwner(runtime, gib)
    logger.info_once(
        "Request-owner MLA: %d layers, rows %s, %d seats and %.2fM tokens a GPU",
        len(owner.layers),
        owner.batches,
        owner.seats,
        owner.pages * PAGE / 1e6,
    )
    return owner
