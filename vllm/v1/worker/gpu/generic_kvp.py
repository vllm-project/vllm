# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generic KV parallelism (KVP): attention over a KV cache sharded across
ranks, for attention backends without native DCP support.

Rank `r` of `N` stores page `r` of every block (native DCP's layout with a
block-sized interleave). Attention runs unsharded on a scratch cache holding all
pages (kernel block `b * N + r`). A side stream pulls a layer's pages from the
other ranks' symmetric-memory caches while the previous layer finishes; the
layer acquires its cache before its first KV access and releases it after its
last, which persists its new pages and starts pulling the next layer.

A single-module MTP draft layer has the highest layer index, so it is gathered
last and released by the draft prefill, which writes the same slots as the
target. The draft decode steps then reuse its scratch cache; their writes are
speculative and recomputed by the next draft prefill, so they are not persisted.
"""

import functools
import itertools
from collections import defaultdict
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed._symmetric_memory as symm_mem

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.parallel import ParallelGroup
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheSpec
from vllm.v1.worker.gpu.buffer_utils import _load_ptr

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.model_runner import BatchReqState, GPUModelRunner

logger = init_logger(__name__)

# Copy CTAs per rank. The copies are bandwidth-bound, and a persistent kernel
# overlapped with them (e.g. DeepGEMM MegaMoE) waits for every SM a copy holds,
# so more CTAs finish sooner and stall it less. Past 64 they slow the overlapped
# compute instead.
_COPY_CTAS = 64

_active: "GenericKVP | None" = None
_built = False


@functools.cache
def _layer_index(name: str) -> int:
    """The decoder layer of a layer or KV cache name."""
    return int(next(part for part in name.split(".") if part.isdigit()))


# Draft (MTP) layers run after the target forward, but their names can reuse a
# target layer index (e.g. `model.layers.78.mtp_block` next to the target's
# `layers.78`), so they sort after every target layer.
_DRAFT_LAYER_OFFSET = 1 << 16


def get_generic_kvp_rank(size: int) -> int:
    """The page of each KV cache block, sharded across `size` ranks, that this
    rank stores."""
    return torch.distributed.get_rank() % size


def maybe_enter_generic_kvp_mode(vllm_config: VllmConfig) -> None:
    """With `--dcp-gather`, shard the KV cache across the DCP group but run
    attention unsharded. Call on every rank before distributed init."""
    parallel_config = vllm_config.parallel_config
    size = parallel_config.max_dcp_size
    if size == 1 or not parallel_config.dcp_gather:
        parallel_config.dcp_gather = False
        return
    if 1 in parallel_config.decode_context_parallel_group_sizes.values():
        raise NotImplementedError(
            "DCP gather shards every attention KV cache; -dcp.<group>=1 "
            "(a replicated cache) is not supported."
        )
    if (
        (
            (spec := vllm_config.speculative_config) is not None
            and not spec.prefill_context_kv_only
            and (spec.method != "mtp" or spec.use_multi_module_mtp())
        )
        or parallel_config.use_ubatching
        or parallel_config.enable_elastic_ep
        or parallel_config.distributed_executor_backend in ("uni", "external_launcher")
        or vllm_config.model_config.enable_sleep_mode
    ):
        # Other drafts and microbatches would bypass acquire/release, in-process
        # executors would leak DCP=1 to the engine, and sleep mode uses its own
        # KV cache pool.
        raise NotImplementedError(
            "DCP gather needs Model Runner V2, without spec decode other than "
            "single-module MTP, ubatching, "
            "elastic EP, in-process executors or sleep mode."
        )
    # MTP decode corrupts the gathered KV cache, so MTP needs a PD prefill: a
    # KV producer (a MultiConnector may add a kv_both store) and no
    # consumer-only connector.
    kv_transfer_config = vllm_config.kv_transfer_config
    roles = [] if kv_transfer_config is None else kv_transfer_config._connector_roles()
    if vllm_config.speculative_config is not None and (
        "kv_producer" not in roles or "kv_consumer" in roles
    ):
        raise NotImplementedError(
            "DCP gather supports MTP only on PD prefill (KV producer) instances."
        )
    # Keep the sharded KV cache layout, but run every layer as with DCP = 1 on
    # the original TP: no DCP groups, and no queries replicated across them.
    parallel_config.dcp_gather_size = size
    parallel_config.decode_context_parallel_size = 1
    parallel_config.decode_context_parallel_group_sizes = {}
    tp_groups = parallel_config.tensor_parallel_group_sizes
    if (
        parallel_config.prefill_context_parallel_size == 1
        and tp_groups.get(ParallelGroup.Q_PROJ)
        == parallel_config.tensor_parallel_size // size
    ):
        del tp_groups[ParallelGroup.Q_PROJ]
    if vllm_config.speculative_config is not None:
        # The MTP draft reads the same gathered KV cache.
        vllm_config.speculative_config.draft_decode_context_parallel_size = 1
    compilation_config = vllm_config.compilation_config
    if compilation_config.cudagraph_mode.has_full_cudagraphs():
        # Acquire and release run eagerly, between graph pieces.
        compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
    logger.info_once("Running DCP=%d by gathering the KV cache per layer.", size)


def symmetric_kv_cache_allocation(device: torch.device) -> AbstractContextManager:
    """Allocate the KV cache so that peers can read it."""
    return torch.cuda.use_mem_pool(symm_mem.get_mem_pool(device))


def generic_kvp_scratch_bytes_per_block(
    kv_cache_groups: list[KVCacheGroup], size: int
) -> int:
    """Scratch bytes the gather needs per KV cache block: `size` pages of each
    sharded cache shape, which layers of that shape share."""
    strides = {
        _page_stride(spec)
        for group in kv_cache_groups
        if group.dcp_sharded
        for spec in group.kv_cache_specs.values()
        if spec.dcp_sharded
    }
    return size * sum(strides)


def _page_stride(spec: KVCacheSpec) -> int:
    """Bytes between pages that attention kernels accept for `spec`."""
    return round_up(spec.page_size_bytes, spec.get_block_stride_alignment())


def maybe_build_generic_kvp(
    runner: "GPUModelRunner", kv_caches: dict[str, torch.Tensor]
) -> "GenericKVP | None":
    """Build the runtime once the KV caches exist."""
    size = runner.parallel_config.dcp_gather_size
    if size == 1:
        return None
    speculative_config = runner.speculative_config
    if (
        runner.speculator is not None
        and speculative_config is not None
        and speculative_config.prefill_context_kv_only
    ):
        draft_layers = runner.speculator.draft_attn_layer_names
        if any(
            g.dcp_sharded and draft_layers.intersection(g.layer_names)
            for g in runner.kv_cache_config.kv_cache_groups
        ):
            raise NotImplementedError(
                "DCP gather needs a prefill_context_kv_only drafter's KV cache to "
                "stay unsharded (e.g. a sliding window): it bypasses acquire/release."
            )
    layers = runner.compilation_config.static_forward_context
    return GenericKVP(
        runner.kv_cache_config,
        kv_caches,
        layers,
        runner.block_tables,
        runner.num_speculative_steps,
        getattr(runner.speculator, "draft_attn_layer_names", set()),
        size,
    )


def is_generic_kvp_built() -> bool:
    """Whether this process gathers KV caches, also outside a forward."""
    return _built


def get_generic_kvp() -> "GenericKVP | None":
    """The runtime, while the current forward gathers KV cache blocks."""
    return _active


class GenericKVP:
    def __init__(
        self,
        config: KVCacheConfig,
        kv_caches: dict[str, torch.Tensor],
        layers: dict[str, Any],
        block_tables: "BlockTables",
        num_spec_tokens: int,
        draft_layer_names: set[str],
        size: int,
    ):
        global _built
        _built = True
        # Ranks each KV cache block is sharded across.
        self.size = size
        self.draft_layer_names = frozenset(draft_layer_names)
        first = torch.distributed.get_rank() // size * size
        # TP and PCP are the innermost rank dimensions: these ranks run the
        # same requests.
        group = torch.distributed.new_group(
            list(range(first, first + size)), use_local_synchronization=True
        )
        # The KV caches are views into one allocation, at the same offsets on
        # every rank.
        self.handle = symm_mem.rendezvous(next(iter(kv_caches.values())), group)
        bases = torch.tensor(self.handle.buffer_ptrs, dtype=torch.int64)
        scratch: dict[tuple[Any, ...], torch.Tensor] = {}
        # Bound on first use, after KV-block zeroing captured the KV caches.
        self.unbound: list[tuple[Any, torch.Tensor]] = []
        # Per decoder layer, its caches (e.g. MLA and indexer): KV cache group,
        # scratch rows, every rank's address of the cache, and its row stride
        # (in 8-byte words).
        self.layers: defaultdict[Any, list[Any]] = defaultdict(list)
        device = next(iter(kv_caches.values())).device
        for g, group_config in enumerate(config.kv_cache_groups):
            if not group_config.dcp_sharded:
                continue
            assert block_tables.blocks_per_kv_block[g] == size, (
                f"GenericKVP requires blocks_per_kv_block[{g}] == {size}, "
                f"got {block_tables.blocks_per_kv_block[g]}"
            )
            for name in group_config.layer_names:
                cache = kv_caches[name]
                if cache.shape[0] != config.num_blocks:
                    raise NotImplementedError(
                        f"DCP gather copies one page per block, but {name} splits "
                        f"{config.num_blocks} blocks into {cache.shape[0]} pages."
                    )
                device = cache.device
                spec = group_config.kv_cache_specs[name]
                page = _page_stride(spec) // cache.element_size()
                strides = (page, *cache.stride()[1:])
                key = (cache.shape, strides, cache.dtype)
                if key not in scratch:
                    shape = (cache.shape[0] * size, *cache.shape[1:])
                    scratch[key] = torch.empty_strided(
                        shape, strides, dtype=cache.dtype, device=device
                    )
                self.unbound.append((layers[name], scratch[key]))
                row_bytes = scratch[key].view(torch.uint8).flatten(1)
                assert row_bytes.shape[1] % 8 == 0
                assert (cache.stride(0) * cache.element_size()) % 8 == 0
                rows = row_bytes.view(torch.int64)
                offset = cache.data_ptr() - self.handle.buffer_ptrs[self.handle.rank]
                assert 0 <= offset < self.handle.buffer_size
                stride = cache.stride(0) * cache.element_size() // 8
                peers = (bases + offset).to(device)
                self.layers[self._index(name)].append((g, rows, peers, stride))

        # Layers run in index order; None is before the first and after the last.
        self.next = dict(itertools.pairwise([None, *sorted(self.layers), None]))
        self.index: int | None = None
        self._event = torch.Event()
        self._event_pending = False
        self.block_tables = block_tables
        self.num_spec_tokens = num_spec_tokens
        # Per group: the block table, and the positions in it of the blocks the
        # forward writes ("w") and of the blocks it reads ("r").
        self.blocks: dict[int, Any] = {
            g: None for caches in self.layers.values() for g, *_ in caches
        }
        # Preallocate max-capacity pinned CPU + GPU position buffers at startup
        # so prepare() slices without runtime allocations.
        self._pos_bufs: dict[int, dict[Any, tuple[torch.Tensor, torch.Tensor]]] = {}
        for g in self.blocks:
            max_pos = block_tables.block_tables[g].gpu.numel() // size
            self._pos_bufs[g] = {
                k: (
                    torch.empty(max_pos, dtype=torch.int64, pin_memory=PIN_MEMORY),
                    torch.empty(max_pos, dtype=torch.int64, device=device),
                )
                for k in ("w", "r")
            }
        # Async scheduling can reach the next prepare() before the GPU has run
        # the last step's H2D copies out of the pinned buffers.
        self._pos_copied = torch.Event()
        # Copies claim the scratch rows they fill, so blocks requests share are
        # copied once.
        self.claims = torch.zeros(
            config.num_blocks * size, dtype=torch.int64, device=device
        )
        self.epoch = 0
        self.stream = torch.Stream(device=device)

    def prepare(self, batch: "BatchReqState | None", num_computed: np.ndarray) -> None:
        """Start pulling the KV cache blocks of `batch`'s requests."""
        global _active
        # A step without a draft prefill leaves the draft layer gathered.
        while self.index is not None:
            self._advance()
        _active = None
        for layer, cache in self.unbound:
            layer.bind_kv_cache(cache)
        self.unbound = []
        if batch is None:
            return
        reqs: np.ndarray = batch.idx_mapping_np.astype(np.int64)
        assert (reqs >= 0).all()
        end = num_computed[reqs] + batch.num_scheduled_tokens
        # Under async scheduling, the CPU count misses the last step's
        # rejected drafts, so the forward may write up to that many earlier.
        start = np.maximum(num_computed[reqs] - self.num_spec_tokens, 0)

        def positions(
            table: torch.Tensor,
            lo: np.ndarray,
            hi: np.ndarray,
            cpu_buf: torch.Tensor,
            gpu_buf: torch.Tensor,
        ) -> torch.Tensor:
            """Block-table positions of each request's blocks `lo..hi-1`."""
            n = np.maximum(hi - lo, 0)
            total = int(n.sum())
            if total == 0:
                return gpu_buf[:0]
            if total > cpu_buf.numel():
                raise RuntimeError(
                    f"GenericKVP position buffer overflow: need {total}, "
                    f"reserved {cpu_buf.numel()}"
                )
            j = np.arange(total) - np.repeat(np.cumsum(n) - n - lo, n)
            pos = np.repeat(reqs * table.stride(0), n) + j * self.size
            cpu_buf[:total].numpy()[:] = pos
            gpu_buf[:total].copy_(cpu_buf[:total], non_blocking=True)
            return gpu_buf[:total]

        self._pos_copied.synchronize()
        computed = num_computed[reqs]
        zeros = np.zeros_like(computed)
        for g in self.blocks:
            table = self.block_tables.block_tables[g].gpu
            tokens = self.block_tables.block_sizes[g]
            num_blocks = self.block_tables.num_blocks.np[g, reqs] // self.size
            bufs = self._pos_bufs[g]
            w_hi = np.minimum((end - 1) // tokens + 1, num_blocks)
            # Own caches only need blocks holding previously computed tokens;
            # slots >= num_computed are written by this step before attention.
            r_hi = np.minimum((computed + tokens - 1) // tokens, num_blocks)
            pos_map: dict[Any, torch.Tensor] = {
                "w": positions(table, start // tokens, w_hi, *bufs["w"]),
                "r": positions(table, zeros, r_hi, *bufs["r"]),
            }
            self.blocks[g] = (table, pos_map)
        self._pos_copied.record()
        _active = self
        self._advance()

    def wait_peer_copies(self) -> None:
        """Order this step's pulls after every rank's block copies (e.g. a
        partial prefix hit's copy-on-write): peers read the copied pages."""
        self.handle.barrier()

    def wait_writes(self) -> None:
        """Order the compute stream after every page written back so far, e.g.
        before a connector saves this rank's KV cache."""
        torch.accelerator.current_stream().wait_stream(self.stream)

    def _index(self, name: str) -> int:
        index = _layer_index(name)
        if name in self.draft_layer_names:
            index += _DRAFT_LAYER_OFFSET
        return index

    def acquire(self, layer_name: str) -> None:
        """Wait for the layer's KV cache. Call before the layer's first access."""
        index = self._index(layer_name)
        if index == self.index and self._event_pending:
            torch.accelerator.current_stream().wait_event(self._event)
            self._event_pending = False
        assert index == self.index or index not in self.layers, (
            f"{layer_name} accessed its KV cache before it was gathered."
        )

    def release(self, layer_name: str) -> None:
        """Persist the layer's writes and gather the next layer. Call after the
        layer's last KV cache access."""
        if self._index(layer_name) == self.index:
            self._advance()

    def _advance(self) -> None:
        """After the compute stream's work so far: on the side stream, copy the
        current layer's new pages back and pull every rank's pages of the next.
        """
        global _active
        compute = torch.accelerator.current_stream()
        self.stream.wait_stream(compute)
        with self.stream:
            done, self.index = self.index, self.next[self.index]
            for index, pull in ((done, False), (self.index, True)):
                for g, rows, peers, row_stride in self.layers.get(index, []):
                    table, pos_map = self.blocks[g]
                    pos = pos_map["r" if pull else "w"]
                    if (n := pos.numel()) == 0:
                        continue
                    self.epoch += 1
                    _copy_pages[(min(n, _COPY_CTAS), self.size if pull else 1)](
                        rows, rows.stride(0), rows.shape[1], peers, row_stride,
                        0 if pull else self.handle.rank, self.size, table,
                        pos, n, self.claims, self.epoch, PULL=pull,
                        BLOCK=1024, num_warps=8,
                    )  # fmt: skip
            self._event.record(self.stream)
            self._event_pending = True
        if self.index is None:
            # The forward is done. Peers read its write-backs, and blocks it
            # freed may be zeroed next.
            _active = None
            compute.wait_stream(self.stream)
            self.handle.barrier()


@triton.jit(do_not_specialize=["epoch", "num_positions"])
def _copy_pages(
    scratch_ptr, scratch_stride, row_len, peers_ptr, row_stride,
    first_rank, size, table_ptr, positions_ptr, num_positions, claims_ptr, epoch,
    PULL: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # Rank r's page of block b is row b of its cache (at peers_ptr[r]) and row
    # b * size + r of the scratch cache.
    rank = first_rank + tl.program_id(1)
    base = _load_ptr(peers_ptr + rank, tl.int64)
    for i in range(tl.program_id(0), num_positions, tl.num_programs(0)):
        position = tl.load(positions_ptr + i)
        block = (tl.load(table_ptr + position) // size).to(tl.int64)
        row = block * size + rank
        if tl.atomic_xchg(claims_ptr + row, epoch) != epoch:
            scratch_row = scratch_ptr + row * scratch_stride
            page_row = base + block * row_stride
            src_row = page_row if PULL else scratch_row
            dst_row = scratch_row if PULL else page_row
            for col in range(0, row_len, BLOCK):
                offs = col + tl.arange(0, BLOCK)
                mask = offs < row_len
                tl.store(dst_row + offs, tl.load(src_row + offs, mask=mask), mask=mask)
