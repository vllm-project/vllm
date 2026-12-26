# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA under decode context parallelism (sdsa/dcp.py) on one GPU: W ranks run
as threads, in lockstep, with emulated collectives (each rank deposits its
input and reads every rank's; the combine merges as vLLM's DCP combine does).
Rank r's caches hold the positions p with p % W == r, at local position
p // W. tests/models/nemotron_shortcut/test_sdsa_engine.py runs the real
collectives, with BF16 and NVFP4 K/V, MTP and CUDA graphs."""

import threading

import pytest
import torch

import vllm.forward_context as forward_context
from tests.models.nemotron_shortcut.sdsa.test_sdsa_backend import (
    SdsaFixture,
    grid_keys,
    worker_config,
)
from tests.v1.attention.utils import BatchSpec
from vllm.config import set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.forward_context import set_forward_context
from vllm.models.nemotron_shortcut.nvidia import sdsa
from vllm.models.nemotron_shortcut.nvidia.sdsa import backend, dcp
from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import (
    PAGE,
    RANK_AND_CAPACITY,
    SdsaConfig,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1.worker import workspace

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100)
    or bool(sdsa.flashinfer_ops.missing_requirements()),
    reason="SDSA needs SM10x and its FlashInfer and FlashAttention 4 kernels",
)
HEAD = backend.SDSA_CORE_HEAD_SIZE
TOP_K = SdsaConfig().top_k  # the default K
INF = float("inf")


@pytest.fixture(autouse=True)
def tp_group(dist_init) -> None:
    """A TP group of one rank: the emulated ranks are DCP's alone."""


class Ranks:
    """`world` ranks as threads on one GPU. A lock lets one rank run at a time;
    a collective releases it while it waits for every rank. The ranks share the
    GPU's stream, so a collective reads every rank's input after all of them
    queued their writes, and before any queues a later one. The forward
    context, a process global, is put back for each rank as it resumes."""

    def __init__(self, world: int) -> None:
        self.world = world
        self.lock = threading.Lock()
        self.barrier = threading.Barrier(world, timeout=300)
        self.inputs: list = [None] * world
        self.local = threading.local()

    def _wait(self) -> None:
        context = forward_context._forward_context
        self.lock.release()
        try:
            self.barrier.wait()
        finally:
            self.lock.acquire()
            forward_context._forward_context = context

    def collective(self, rank: int, value, read):
        """read(every rank's value, in rank order), on every rank."""
        if self.world == 1:
            return read([value])
        self.inputs[rank] = value
        self._wait()
        result = read(list(self.inputs))
        self._wait()
        return result

    def run(self, fn) -> list:
        """fn(rank) on every rank, in its workspace lane; results by rank."""
        results: list = [None] * self.world
        errors: list[BaseException] = []
        stream = torch.cuda.current_stream()

        def body(rank: int) -> None:
            self.local.rank = rank
            # Bind the device's context to this worker thread.
            current_platform.set_device(torch.device("cuda", 0))
            with self.lock:
                try:
                    with (
                        torch.cuda.stream(stream),
                        torch.inference_mode(),
                        workspace.use_workspace_lane(rank),
                    ):
                        results[rank] = fn(rank)
                except BaseException as error:
                    errors.append(error)
                    self.barrier.abort()
                finally:
                    forward_context._forward_context = None

        threads = [threading.Thread(target=body, args=(r,)) for r in range(self.world)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        return results


def lse_merge(parts, heads: slice) -> torch.Tensor:
    """The DCP combine of (partial output, base-2 LSE) pairs, for `heads`:
    FP32 weights exp2(lse - max) / sum; a source of weight 0 is not read."""
    lse = torch.stack([part[1][:, heads] for part in parts])
    lse = lse.masked_fill(lse.isnan() | (lse == INF), -INF)
    top = lse.amax(0)
    weights = torch.exp2(lse - top.masked_fill(top == -INF, 0))
    weights = torch.nan_to_num(weights / weights.sum(0), nan=0.0)
    merged = torch.zeros_like(parts[0][0][:, heads], dtype=torch.float32)
    for (partial, _), weight in zip(parts, weights):
        values = partial[:, heads].float().masked_fill(weight[..., None] == 0, 0)
        merged += values * weight[..., None]
    return merged.to(parts[0][0].dtype)


class Comm:
    """SdsaDcpComm's collectives over emulated ranks."""

    def __init__(self, ranks: Ranks, rank: int) -> None:
        self.ranks, self.rank, self.world = ranks, rank, ranks.world

    def all_gather_rows(self, x: torch.Tensor) -> torch.Tensor:
        return self.ranks.collective(self.rank, x, torch.stack)

    def all_gather_into(self, out: torch.Tensor, x: torch.Tensor) -> None:
        self.ranks.collective(self.rank, x, lambda xs: out.copy_(torch.cat(xs)))

    def gather_query(self, query: torch.Tensor) -> torch.Tensor:
        dtype = query.dtype  # BF16, or FP8: gathered as bytes
        query = query.contiguous().view(torch.uint8)
        gathered = self.ranks.collective(self.rank, query, lambda q: torch.cat(q, 1))
        return gathered.view(dtype)

    def combine(self, partial: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
        heads = partial.shape[1] // self.world
        mine = slice(self.rank * heads, (self.rank + 1) * heads)
        parts = (partial, lse)
        return self.ranks.collective(self.rank, parts, lambda p: lse_merge(p, mine))


def test_dcp_local_lengths() -> None:
    """A rank holds the positions below a length that it owns."""
    for world in (2, 4, 8):
        for rank in range(world):
            expected = [sum(p % world == rank for p in range(n)) for n in range(200)]
            local = dcp.dcp_local_lengths(torch.arange(200), rank, world)
            assert local.tolist() == expected


def topk_rows(scores: torch.Tensor, lengths: torch.Tensor, top_k: int) -> torch.Tensor:
    """Each row's Top-K positions among its first lengths[r] scores, -1 after."""
    valid = torch.arange(scores.shape[1], device=scores.device) < lengths[:, None]
    values, positions = scores.masked_fill(~valid, -INF).topk(top_k, dim=1)
    return positions.masked_fill(values == -INF, -1).to(torch.int32)


def keep(comm, scores: torch.Tensor, local_top: torch.Tensor):
    """dcp.keep_global_top_k on fresh scratch: (kept positions, counts)."""
    rows, top_k = local_top.shape
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device="cuda")
    counts = torch.empty(rows, dtype=torch.int32, device="cuda")
    hist = torch.empty(rows, dcp.RADIX_BINS, dtype=torch.float16, device="cuda")
    state = torch.empty(rows, 2, dtype=torch.int32, device="cuda")
    keys = torch.empty_like(out)
    dcp.keep_global_top_k(comm, scores, local_top, keys, hist, state, out, counts)
    return out, counts


@pytest.mark.parametrize("pattern", ["random", "ties", "short"])
@pytest.mark.parametrize("top_k", list(RANK_AND_CAPACITY))
@pytest.mark.parametrize("world", [2, 4])
@torch.inference_mode()
def test_keep_global_top_k(world, top_k, pattern) -> None:
    """The ranks' kept keys are each row's exact global Top-K up to ties, -1
    after them, and the ties split between the ranks as evenly as the ties in
    their local Top-K allow (a rank short of the most kept has none left)."""
    torch.manual_seed(world * top_k + len(pattern))
    rows, width = 40, 3 * top_k * world
    lengths = torch.randint(0, width + 1, (rows,), device="cuda")
    lengths[:6] = torch.tensor([0, 1, top_k - 1, top_k, top_k + 1, width])
    if pattern == "short":
        lengths %= top_k
    scores = torch.randn(rows, width, device="cuda")
    if pattern == "ties":  # few distinct values; +0.0 and -0.0 tie
        levels = torch.tensor([-1.0, -0.0, 0.0, 0.5, 2.0], device="cuda")
        scores = levels[torch.randint(0, 5, (rows, width), device="cuda")]
    ranks = Ranks(world)

    def rank_fn(rank: int):
        local_scores = scores[:, rank::world].contiguous()
        local_lengths = dcp.dcp_local_lengths(lengths, rank, world)
        local_top = topk_rows(local_scores, local_lengths, top_k)
        return *keep(Comm(ranks, rank), local_scores, local_top), local_top

    results = ranks.run(rank_fn)
    for row in range(rows):
        n = int(lengths[row])
        want = scores[row, :n].topk(min(top_k, n)).values
        kept, ties = [], []
        for rank, (out, counts, local_top) in enumerate(results):
            count = int(counts[row])
            assert (out[row, count:] == -1).all() and (out[row, :count] >= 0).all()
            kept.append(out[row, :count].long() * world + rank)
            listed = local_top[row][local_top[row] >= 0].long() * world + rank
            if n:
                tied = [(scores[row, k] == want[-1]).sum() for k in (kept[-1], listed)]
                ties.append([int(t) for t in tied])
        kept = torch.cat(kept)
        assert len(kept.unique()) == len(kept) and (kept < n).all()
        assert torch.equal(scores[row, kept].sort(descending=True).values, want)
        most = max((taken for taken, _ in ties), default=0)
        assert all(t <= a and (t >= most - 1 or t == a) for t, a in ties)


@torch.inference_mode()
def test_keep_global_top_k_cudagraph() -> None:
    """The selection exchange replays in a CUDA graph to the bit of its eager
    run (one rank: the kernels are those of every W)."""
    torch.manual_seed(0)
    scores = torch.randn(24, 3 * TOP_K, device="cuda")
    lengths = torch.randint(0, 3 * TOP_K + 1, (24,), device="cuda")
    local_top = topk_rows(scores, lengths, TOP_K)
    comm = Comm(Ranks(1), 0)
    eager = keep(comm, scores, local_top)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        replayed = keep(comm, scores, local_top)
    torch.cuda.current_stream().wait_stream(stream)
    for tensor in replayed:
        tensor.fill_(-1)
    graph.replay()
    torch.accelerator.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(replayed, eager))


def paged(rows: torch.Tensor, table: torch.Tensor, rank: int, world: int):
    """A rank's paged cache of `rows` ([requests, positions, ...]): local
    position j of request i at slot table[i, j // PAGE] * PAGE + j % PAGE."""
    local = rows[:, rank::world]
    pages = torch.zeros(table.numel(), PAGE, *rows.shape[2:], dtype=rows.dtype)
    pages = pages.to(rows.device)
    j = torch.arange(local.shape[1], device=rows.device)
    for i in range(len(rows)):
        pages[table[i, j // PAGE].long(), j % PAGE] = local[i]
    return pages


@pytest.mark.parametrize(
    "token_bytes",
    [(2 * HEAD * 2,), (256,), (64, 8)],
    ids=["core_kv", "indexer_bf16", "indexer_nvfp4"],
)
@pytest.mark.parametrize("world", [2, 4])
@torch.inference_mode()
def test_gather_prefill_pages_byte_exact(world, token_bytes) -> None:
    """Every rank's gathered workspace holds each prefill request's positions
    in TP's pages byte for byte, in every block of a page (an NVFP4 indexer
    page: its keys, then their scales); a step past the capacity has no
    plan."""
    torch.manual_seed(world)
    contexts = [130, 64, 1000, 1, 2051]
    requests, longest = len(contexts), max(contexts)
    data = [
        torch.randint(-128, 128, (requests, longest, b), dtype=torch.int8)
        .view(torch.uint8)
        .cuda()
        for b in token_bytes
    ]
    width = cdiv(longest, PAGE * world) + 1
    table = torch.randperm(requests * width, dtype=torch.int32, device="cuda")
    table = table.view(requests, width)
    page_bytes = PAGE * sum(token_bytes)
    local_pages = sum(cdiv(cdiv(n, PAGE), world) for n in contexts)
    capacity = dcp.prefill_gather_capacity(longest * requests, page_bytes, world)
    assert capacity >= local_pages
    over = dcp.build_prefill_gather(contexts, table, world, local_pages - 1, "cuda")
    assert over is None
    ranks = Ranks(world)
    blocks = () if len(token_bytes) == 1 else (token_bytes,)  # default: one block

    def rank_fn(rank: int):
        cache = torch.cat([paged(d, table, rank, world).flatten(1) for d in data], 1)
        plan = dcp.build_prefill_gather(contexts, table, world, capacity, "cuda")
        assert plan is not None and plan.num_local == local_pages
        buffer = torch.empty(
            (2 * world + 1) * capacity * page_bytes, dtype=torch.uint8, device="cuda"
        )
        pages = dcp.gather_prefill_pages(
            Comm(ranks, rank), cache, plan, buffer, *blocks
        )
        return pages.clone(), plan.table

    for pages, table_of_pages in ranks.run(rank_fn):
        offset = 0
        for d, b in zip(data, token_bytes):
            block = pages[:, offset : offset + PAGE * b].reshape(-1, PAGE, b)
            offset += PAGE * b
            for i, n in enumerate(contexts):
                position = torch.arange(n, device="cuda")
                page = table_of_pages[i, position // PAGE].long()
                rows = block[page, position % PAGE]
                assert torch.equal(rows, d[i, :n]), f"request {i}, {b}-byte rows"


def page_offsets(token_bytes, swizzled_last) -> list[torch.Tensor]:
    """Each block's [PAGE, row_bytes] byte offsets in a page: token rows in
    order, or (the last block, `swizzled_last`) NVFP4 V scales in TRT-LLM's
    swizzle, as FlashInfer's NVFP4 conversion reads them (4 x 4 tiles of
    tokens and scale groups)."""
    token = torch.arange(PAGE, device="cuda")[:, None]
    offsets, offset = [], 0
    for i, row_bytes in enumerate(token_bytes):
        byte = torch.arange(row_bytes, device="cuda")[None, :]
        if swizzled_last and i == len(token_bytes) - 1:
            group = row_bytes // 4
            at = (token // 4 * 4 + byte // group) * row_bytes + byte % group * 4
            offsets.append(offset + at + token % 4)
        else:
            offsets.append(offset + token * row_bytes + byte)
        offset += PAGE * row_bytes
    return offsets


@pytest.mark.parametrize("world", [2, 4])
@torch.inference_mode()
def test_gather_prefill_pages_nvfp4_kv_byte_exact(world) -> None:
    """An NVFP4 K/V page (K's and V's packed values and block scales, V's
    swizzled) gathers byte for byte: every block of each position lands where
    TP's page holds it (test_gather_prefill_pages_byte_exact covers the
    indexer pages)."""
    torch.manual_seed(world)
    contexts = [130, 64, 1000, 1, 2051]
    requests, longest = len(contexts), max(contexts)
    blocks = dcp.nvfp4_core_token_bytes(HEAD)
    offsets = page_offsets(blocks, swizzled_last=True)
    page_bytes = max(int(at.max()) for at in offsets) + 1
    assert page_bytes == PAGE * sum(blocks)
    data = torch.randint(0, 256, (requests, longest, sum(blocks)), dtype=torch.uint8)
    data = data.cuda()
    width = cdiv(longest, PAGE * world) + 1
    table = torch.randperm(requests * width, dtype=torch.int32, device="cuda")
    table = table.view(requests, width)
    capacity = dcp.prefill_gather_capacity(longest * requests, page_bytes, world)
    ranks = Ranks(world)

    def rank_fn(rank: int):
        rows = paged(data, table, rank, world)  # [pages, PAGE, token bytes]
        cache = rows.new_zeros(len(rows), page_bytes)
        for at, block in zip(offsets, rows.split(blocks, -1)):
            cache[:, at.flatten()] = block.flatten(1)
        plan = dcp.build_prefill_gather(contexts, table, world, capacity, "cuda")
        assert plan is not None
        buffer = torch.empty(
            (2 * world + 1) * capacity * page_bytes, dtype=torch.uint8, device="cuda"
        )
        comm = Comm(ranks, rank)
        pages = dcp.gather_prefill_pages(
            comm, cache, plan, buffer, blocks, swizzled_last=True
        )
        return torch.cat([pages[:, at] for at in offsets], -1), plan.table

    for rows, table_of_pages in ranks.run(rank_fn):
        for i, n in enumerate(contexts):
            position = torch.arange(n, device="cuda")
            page = table_of_pages[i, position // PAGE].long()
            gathered = rows[page, position % PAGE]
            assert torch.equal(gathered, data[i, :n]), f"request {i}"


@torch.inference_mode()
def test_dcp_union_warm_up_covers_its_keys(monkeypatch) -> None:
    """Under DCP a rank's block table covers its own positions, a W-th of the
    context, but the union core reads a step's context gathered into TP's
    paging: the indexer builder registers the core's JIT warm-up with a table
    that covers every key count the warm-up compiles, and the largest one
    compiles."""
    world, max_model_len = 4, 65536
    kernel = sdsa.prefill.GROUP_UNION_MASKS_KERNEL
    registered: list[dict] = []
    monkeypatch.setattr(kernel, "register_warmup", lambda **s: registered.append(s))
    monkeypatch.setattr(
        backend,
        "get_dcp_world_size_and_rank",
        lambda enabled=True: (world, 0) if enabled else (1, 0),
    )
    config = worker_config(8, max_model_len, 64)
    config.parallel_config.decode_context_parallel_size = world
    prefix = "test.sdsa.indexer.cache"
    with set_current_vllm_config(config):
        cache = sdsa.attention.SdsaIndexerCache(
            SdsaConfig(indexer_dtype="bf16"), prefix, config.cache_config
        )
    spec = cache.get_kv_cache_config(config).spec
    local_pages = cdiv(max_model_len, PAGE * world)  # a rank's block table
    backend.SdsaIndexerMetadataBuilder(
        spec, [prefix], config, torch.device("cuda"), block_table_width=local_pages
    )
    (shapes,) = registered
    keys = kernel.get_warmup_keys(**shapes)
    assert all(key.num_keys <= PAGE * key.table_pages for key in keys)
    kernel.compile(max(keys, key=lambda key: key.num_keys))


class DcpRankFixture(SdsaFixture):
    """One rank of W of an SDSA layer under DCP: its caches hold the positions
    p with p % W == rank at local position p // W, its heads are its share of
    the global query's, and its step selection comes from `select_all`."""

    def __init__(self, config, sdsa_config, world: int, rank: int) -> None:
        self.world, self.selection = world, None
        super().__init__(config, sdsa_config, lock=False)
        position = torch.arange(self.length, device="cuda")
        self.owned = position % world == rank
        local = position // world
        slot = self.table[:, local // PAGE].long() * PAGE + local % PAGE
        self.slot = slot.masked_fill(~self.owned, -1)
        core_slot = self.core_table[:, local // PAGE].long() * PAGE + local % PAGE
        self.core_slot = core_slot.masked_fill(~self.owned, -1)

    def write_cached_keys(self, cached: torch.Tensor) -> None:
        super().write_cached_keys(cached & self.owned)

    def selected_positions(self, rows: int) -> torch.Tensor:
        return self.selection

    def prefill_positions(self, decodes: int) -> torch.Tensor:
        """The prefill rows' selected keys as positions, -1 last, a gather
        round at a time: their unions of gathered workspace slots, filtered by
        their mask rows. With TP of one rank each rank selects them itself, so
        ties are its own."""
        selected = []
        for round_ in self.metadata[self.names[0]].dcp_rounds:
            plan, gather = round_.plan, round_.gather
            position_of_slot = torch.full(
                (gather.num_pages * PAGE,), 2**40, dtype=torch.long, device="cuda"
            )
            for i, context in enumerate(plan.context_lens):
                for g in range(cdiv(context, PAGE)):
                    start = int(gather.table[i, g]) * PAGE
                    position_of_slot[start : start + PAGE] = torch.arange(
                        g * PAGE, (g + 1) * PAGE, device="cuda"
                    )
            tile_rows = (plan.query_rows >= 0).nonzero()[:, 0]
            query = plan.query_rows[tile_rows].long()
            batch = plan.group_batches[tile_rows // plan.group].long()
            columns = torch.arange(plan.unions.shape[1], device="cuda")
            sizes = self.layer.valid_counts[decodes + round_.first_token :]
            chosen = columns < sizes[batch, None]
            if plan.core == "union":
                chosen &= (plan.mask[query][:, columns // 32] >> columns % 32 & 1) > 0
            positions = plan.unions[batch].long().clamp(0, len(position_of_slot) - 1)
            if self.layer.core.kv_cache_dtype != "nvfp4":  # workspace slots
                positions = position_of_slot[positions]
            positions = positions.masked_fill(~chosen, 2**40)
            positions = positions.sort(1).values[:, : self.sdsa.top_k]
            rows = torch.empty_like(positions)
            rows[query] = positions.masked_fill(positions == 2**40, -1)
            selected.append(rows)
        return torch.cat(selected)


def select_all(fixtures: list[DcpRankFixture]) -> None:
    """Each rank's step selection as positions, valid first: the decode rows'
    kept keys of every rank together, then its own prefill rows'. The
    selection buffers are then poisoned: a later step must not read them."""
    first = fixtures[0]
    world, top_k = first.world, first.sdsa.top_k
    indexer = first.metadata[first.names[0]]
    decodes = indexer.num_decodes * indexer.decode_rows
    columns = torch.arange(top_k, device="cuda")
    kept = []
    for rank, fixture in enumerate(fixtures):
        local = fixture.layer.topk_indices[:decodes]
        counts = fixture.layer.valid_counts[:decodes, None]
        assert torch.equal(local >= 0, columns < counts)
        kept.append((local.long() * world + rank).masked_fill(local < 0, -1))
    decoded = torch.cat(kept, 1).sort(1, descending=True).values[:, :top_k]
    for fixture in fixtures:
        rows = [decoded]
        if indexer.prefill is not None:
            rows.append(fixture.prefill_positions(decodes))
        fixture.selection = torch.cat(rows).sort(1, descending=True).values
    for fixture in fixtures:
        layer, mask = fixture.layer, fixture.builders[0].mask
        for buffer in (layer.topk_indices, layer.valid_counts, mask):
            buffer.fill_(-0x5A5A5A5B)


@pytest.fixture
def dcp_ranks(request, monkeypatch):
    """W emulated ranks (the parameter) as the SDSA modules see them: DCP of W,
    with each thread's rank and collectives, and a workspace lane per rank."""
    ranks = Ranks(request.param)
    comms = [Comm(ranks, rank) for rank in range(ranks.world)]

    def world_and_rank(enabled: bool = True):
        return (ranks.world, ranks.local.rank) if enabled else (1, 0)

    for module in (parallel_state, backend, sdsa.attention):
        monkeypatch.setattr(module, "get_dcp_world_size_and_rank", world_and_rank)
    for module in (backend, sdsa.attention):
        monkeypatch.setattr(
            module, "get_sdsa_dcp_comm", lambda *_: comms[ranks.local.rank]
        )
    workspace.init_workspace_manager(torch.device(0), num_lanes=ranks.world)
    yield ranks
    workspace.reset_workspace_manager()


def run_layer(
    ranks: Ranks,
    heads: int,
    drafts: int,
    steps: list,
    indexer: str = "bf16",
    kv_cache_dtype: str = "auto",
) -> tuple:
    """A whole SDSA layer per rank (BF16 or NVFP4 indexer keys; BF16 K/V, or
    NVFP4 K/V with `kv_cache_dtype` "nvfp4"; heads split over the ranks)
    through `steps`, each rank checked against the reference: each step's
    gather rounds, and the steps that took the one-row path. The workspace
    locks once every rank has profiled, so a buffer not requested then
    fails."""
    world, mine = ranks.world, heads // ranks.world
    config = SdsaConfig(indexer_dtype=indexer, decode_fused=False)

    def setup(rank: int) -> DcpRankFixture:
        tokens = 3 * (1 + drafts) + 600
        worker = worker_config(mine, 20480, tokens, kv_cache_dtype, drafts=drafts)
        worker.parallel_config.decode_context_parallel_size = world
        return DcpRankFixture(worker, config, world, rank)

    fixtures = ranks.run(setup)
    workspace.lock_workspace()
    rounds = []
    for spec in steps:
        tokens = sum(spec.query_lens)
        index_query = grid_keys(tokens, 128).bfloat16().cuda()
        query = torch.randn(tokens, heads, HEAD, device="cuda").bfloat16()

        def run_step(rank, spec=spec, tokens=tokens, q=query, iq=index_query):
            fixture = fixtures[rank]
            inputs = fixture.step(spec)
            fixture.inputs[:tokens, 0, :128] = iq  # every rank's, as served
            fixture.inputs[:tokens, 1:-2] = q[:, rank * mine : (rank + 1) * mine]
            mapping = fixture.slot_mapping
            with set_forward_context(
                fixture.metadata, fixture.config, slot_mapping=mapping
            ):
                return inputs, fixture.layer(*inputs).clone()

        results = ranks.run(run_step)
        rounds.append(len(fixtures[0].metadata[fixtures[0].names[0]].dcp_rounds or []))
        select_all(fixtures)
        for fixture, (inputs, output) in zip(fixtures, results):
            fixture.check(inputs, output)
    fallbacks = {f.builders[0].dcp_gather_fallbacks for f in fixtures}
    assert len(fallbacks) == 1
    return rounds, fallbacks.pop()


@pytest.mark.parametrize(
    ("heads", "drafts"), [(16, 0), (16, 3), (128, 3)], ids=["h16", "h16_mtp", "h128"]
)
@pytest.mark.parametrize("dcp_ranks", [2, 4], indirect=True, ids=["w2", "w4"])
@pytest.mark.parametrize("indexer", ["bf16", "nvfp4"])
@torch.inference_mode()
def test_dcp_layer_matches_reference(dcp_ranks, heads, drafts, indexer) -> None:
    """Decode steps (MTP rows, unequal decodes as one-row groups, CUDA graph
    padding), decodes with prefill over the gathered context, and prefill
    requests whose context passes the gather's capacity together (one round
    each) match the reference."""
    rows = 1 + drafts
    steps = [
        BatchSpec([4097, 8193, 20000], [rows, rows, rows]),
        BatchSpec([4097, 8193, 20000], [rows, rows, 129]),
        BatchSpec([16384, 7, 9000], [rows, 7, 300]),
        BatchSpec([9000, 5000, 20000], [rows, 1, rows]),
        BatchSpec([2 * 5120, 3, 0], [rows, rows, rows]),
        BatchSpec([20000, 20000, 9000], [129, 300, 5]),
    ]
    assert run_layer(dcp_ranks, heads, drafts, steps, indexer) == (
        [0, 1, 1, 0, 0, 3],
        0,
    )


@pytest.mark.parametrize(
    ("heads", "drafts"), [(16, 3), (128, 3)], ids=["from_cache", "converted"]
)
@pytest.mark.parametrize("dcp_ranks", [2, 4], indirect=True, ids=["w2", "w4"])
@torch.inference_mode()
def test_dcp_layer_nvfp4_matches_reference(dcp_ranks, heads, drafts) -> None:
    """NVFP4 indexer keys and K/V: the steps above match the reference over the
    values the cache holds. Decode rows attend over their kept keys straight
    from the cache (16 heads in all), or over them converted to FP8 (128: two
    attention requests a row); prefill rows over their context's NVFP4 pages
    (V's block scales swizzled) gathered into TP's paging."""
    rows = 1 + drafts
    steps = [
        BatchSpec([4097, 8193, 20000], [rows, rows, rows]),
        BatchSpec([4097, 8193, 20000], [rows, rows, 129]),
        BatchSpec([16384, 7, 9000], [rows, 7, 300]),
        BatchSpec([9000, 5000, 20000], [rows, 1, rows]),
        BatchSpec([2 * 5120, 3, 0], [rows, rows, rows]),
        BatchSpec([20000, 20000, 9000], [129, 300, 5]),
    ]
    rounds = run_layer(
        dcp_ranks, heads, drafts, steps, indexer="nvfp4", kv_cache_dtype="nvfp4"
    )
    assert rounds == ([0, 1, 1, 0, 0, 3], 0)


@pytest.mark.parametrize(
    ("dcp_ranks", "heads"),
    [(2, 16), (2, 128), (4, 16)],
    indirect=["dcp_ranks"],
    ids=["w2-union", "w2-token", "w4-union"],
)
@pytest.mark.parametrize("indexer", ["bf16", "nvfp4"])
@torch.inference_mode()
def test_dcp_layer_gathers_prefill_in_rounds(
    dcp_ranks, heads, indexer, monkeypatch
) -> None:
    """With a prefill gather of 80 local pages at W = 2 (44 at W = 4), prefill
    requests whose context passes it are gathered in rounds of consecutive
    requests, each with its own plan, unions, union sizes and mask rows (the
    union core with few heads per rank; the token core with many, and for
    short rows), and match the reference; a request past it alone takes the
    one-row path."""
    monkeypatch.setattr(dcp, "_PREFILL_GATHER_BYTES", 80 * 5 * (64 << 10))
    steps = [
        BatchSpec([5000, 4000, 9000], [129, 300, 5]),
        BatchSpec([4097, 5000, 9000], [4, 300, 129]),
        BatchSpec([9000, 8193, 9000], [300, 129, 5]),
        BatchSpec([20000, 7, 9000], [129, 7, 5]),
    ]
    assert run_layer(dcp_ranks, heads, 3, steps, indexer) == ([2, 2, 3, 0], 1)
