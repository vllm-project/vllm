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

from vllm.config import ParallelConfig, VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.worker.gpu.buffer_utils import _load_ptr

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.model_runner import BatchReqState, GPUModelRunner

logger = init_logger(__name__)

# Copy CTAs per rank; more starve the overlapped GEMMs of SMs.
_COPY_CTAS = 32

# Ranks each KV cache block is sharded across (1: off).
_size = 1
_active: "GenericKVP | None" = None


@functools.cache
def _layer_index(name: str) -> int:
    """The decoder layer of a layer or KV cache name."""
    return int(next(part for part in name.split(".") if part.isdigit()))


# Draft (MTP) layers run after the target forward, but their names can reuse a
# target layer index (e.g. `model.layers.78.mtp_block` next to the target's
# `layers.78`), so they sort after every target layer.
_DRAFT_LAYER_OFFSET = 1 << 16


def get_generic_kvp_size() -> int:
    return _size


def get_kv_cache_dcp_size(parallel_config: ParallelConfig) -> int:
    """DCP size of the KV cache layout, which DCP gather keeps while workers run
    with DCP 1."""
    return max(parallel_config.decode_context_parallel_size, _size)


def get_generic_kvp_rank() -> int:
    """The page of each KV cache block this rank stores."""
    return torch.distributed.get_rank() % _size if _size > 1 else 0


def maybe_enter_generic_kvp_mode(vllm_config: VllmConfig) -> None:
    """With `dcp_gather`, shard the KV cache across the DCP group but run
    attention unsharded. Call on every rank before distributed init."""
    global _size
    parallel_config = vllm_config.parallel_config
    model_config = vllm_config.model_config
    size, _size = parallel_config.decode_context_parallel_size, 1
    if size == 1 or not parallel_config.dcp_gather:
        parallel_config.dcp_gather = False
        return
    assert model_config is not None and model_config.use_mla, "MLA models only."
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
    # pure KV producer (a MultiConnector may add a kv_both store, as in prod)
    # and no consumer-only connector.
    kv_transfer_config = vllm_config.kv_transfer_config
    roles = [] if kv_transfer_config is None else kv_transfer_config._connector_roles()
    if vllm_config.speculative_config is not None and (
        "kv_producer" not in roles or "kv_consumer" in roles
    ):
        raise NotImplementedError(
            "DCP gather supports MTP only on PD prefill (KV producer) instances."
        )
    _size, parallel_config.decode_context_parallel_size = size, 1
    if vllm_config.speculative_config is not None:
        # The MTP draft reads the same gathered KV cache.
        vllm_config.speculative_config.draft_decode_context_parallel_size = 1
    compilation_config = vllm_config.compilation_config
    if compilation_config.cudagraph_mode.has_full_cudagraphs():
        # Acquire and release run eagerly, between graph pieces.
        compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
    logger.info_once("Running DCP=%d by gathering the KV cache per layer.", _size)


def symmetric_kv_cache_allocation(device: torch.device) -> AbstractContextManager:
    """Allocate the KV cache so that peers can read it."""
    return torch.cuda.use_mem_pool(symm_mem.get_mem_pool(device))


def generic_kvp_kv_cache_fraction(
    kv_cache_spec: dict[str, KVCacheSpec], layers: dict[str, Any]
) -> float:
    """Share of the KV cache budget left once the scratch caches (`N` pages
    per block and cache shape, plus the dual-bank anchor caches) are set aside."""
    # KV cache groups share each block from byte 0, so unsharded layers (e.g. a
    # draft's window) alias the sharded ones: a block holds the larger of the two.
    sharded = sum(s.page_size_bytes for s in kv_cache_spec.values() if _is_sharded(s))
    pages = max(
        sharded, sum(s.page_size_bytes for s in kv_cache_spec.values()) - sharded
    )
    scratch = {
        _page_stride(spec) for spec in kv_cache_spec.values() if _is_sharded(spec)
    }
    # Mirrors GenericKVP: one anchor scratch per anchor (source) cache shape.
    sources = {
        getattr(layer, "loop_source_layer_name", None) for layer in layers.values()
    }
    anchor = {
        _page_stride(kv_cache_spec[name])
        for name in sources
        if name in kv_cache_spec and _is_sharded(kv_cache_spec[name])
    }
    return pages / (pages + _size * (sum(scratch) + sum(anchor)))


def _page_stride(spec: KVCacheSpec) -> int:
    """Bytes between pages that attention kernels accept for `spec`."""
    align = getattr(spec, "block_stride_alignment", None) or 1
    if hasattr(align, "base"):
        align = align.base
    return round_up(spec.page_size_bytes, int(align))


def _is_sharded(spec: Any) -> bool:
    return _size > 1 and bool(getattr(spec, "dcp_sharded", False))


def maybe_build_generic_kvp(
    runner: "GPUModelRunner", kv_caches: dict[str, torch.Tensor]
) -> "GenericKVP | None":
    """Build the runtime once the KV caches exist."""
    if _size == 1:
        return None
    if runner.speculator is not None and getattr(
        runner.speculator, "context_kv_only", False
    ):
        draft_layers = runner.speculator.draft_attn_layer_names
        if any(
            _is_sharded(g) and draft_layers.intersection(g.layer_names)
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
    )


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
    ):
        self.draft_layer_names = frozenset(draft_layer_names)
        first = torch.distributed.get_rank() // _size * _size
        # TP and PCP are the innermost rank dimensions: these ranks run the
        # same requests.
        group = torch.distributed.new_group(
            list(range(first, first + _size)), use_local_synchronization=True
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
        self.anchor_pulls: defaultdict[Any, list[Any]] = defaultdict(list)
        self.anchor_caches: dict[str, torch.Tensor] = {}
        device = next(iter(kv_caches.values())).device
        layer_sharded_info: dict[
            str, tuple[int, tuple[Any, ...], torch.Tensor, int, torch.device]
        ] = {}
        for g, group_config in enumerate(config.kv_cache_groups):
            if not _is_sharded(group_config):
                continue
            assert block_tables.blocks_per_kv_block[g] == _size, (
                f"GenericKVP requires blocks_per_kv_block[{g}] == {_size}, "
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
                    shape = (cache.shape[0] * _size, *cache.shape[1:])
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
                layer_sharded_info[name] = (g, key, peers, stride, device)

        # Dual-bank layers (e.g. GlmLoopLaterCycleAttention) also read an anchor
        # layer KV cache; prefetch it into a dedicated read-only scratch buffer.
        anchor_scratch: dict[tuple[Any, ...], torch.Tensor] = {}
        self._anchor_sources: set[int] = set()
        self._anchor_pull_sources: defaultdict[int, set[int]] = defaultdict(set)
        for name in layer_sharded_info:
            src_name = getattr(layers.get(name), "loop_source_layer_name", None)
            if src_name is None or src_name not in layer_sharded_info:
                continue
            src_g, src_key, src_peers, src_stride, src_dev = layer_sharded_info[
                src_name
            ]
            if src_key not in anchor_scratch:
                src_shape, src_strides, src_dtype = src_key
                anchor_scratch[src_key] = torch.empty_strided(
                    (src_shape[0] * _size, *src_shape[1:]),
                    src_strides,
                    dtype=src_dtype,
                    device=src_dev,
                )
            acache = anchor_scratch[src_key]
            self.anchor_caches[name] = acache
            arows = acache.view(torch.uint8).flatten(1).view(torch.int64)
            dst_idx = self._index(name)
            src_idx = self._index(src_name)
            self._anchor_sources.add(src_idx)
            self._anchor_pull_sources[dst_idx].add(src_idx)
            self.anchor_pulls[dst_idx].append((src_g, arows, src_peers, src_stride))
        # Later-cycle layers read only the trailing `window` tokens from their
        # own KV cache (prefix comes from the anchor); record their window width
        # so prepare() skips pulling older prefix blocks for those caches.
        self._layer_windows: dict[int, int] = {}
        for name in layer_sharded_info:
            idx = self._index(name)
            if idx in self._anchor_sources or idx not in self.anchor_pulls:
                continue
            offsets = getattr(layers.get(name), "loop_window_offsets", None)
            if offsets is not None and offsets.numel() > 0:
                self._layer_windows[idx] = int(offsets.numel())
        self._windows = sorted(set(self._layer_windows.values()))
        # Layers run in index order; None is before the first and after the last.
        self.next = dict(itertools.pairwise([None, *sorted(self.layers), None]))
        self.index: int | None = None
        self._event = torch.Event()
        self._event_pending = False
        self._written_anchors: set[int] = set()
        self.block_tables = block_tables
        self.num_spec_tokens = num_spec_tokens
        # Per group: the block table, writeback positions, own-cache pull
        # positions, optional anchor pull positions, and optional window-pull
        # positions keyed by window width.
        self.blocks: dict[int, Any] = {
            g: None for caches in self.layers.values() for g, *_ in caches
        }
        # Preallocate max-capacity pinned CPU + GPU position buffers at startup
        # so prepare() slices without runtime allocations.
        self._pos_bufs: dict[int, dict[Any, tuple[torch.Tensor, torch.Tensor]]] = {}
        has_anchors = bool(self.anchor_pulls)
        for g in self.blocks:
            max_pos = block_tables.block_tables[g].gpu.numel() // _size
            keys: list[Any] = ["w", "r"]
            if has_anchors:
                keys.append("a")
            keys.extend(self._windows)
            self._pos_bufs[g] = {
                k: (
                    torch.empty(max_pos, dtype=torch.int64, pin_memory=PIN_MEMORY),
                    torch.empty(max_pos, dtype=torch.int64, device=device),
                )
                for k in keys
            }
        # Async scheduling can reach the next prepare() before the GPU has run
        # the last step's H2D copies out of the pinned buffers.
        self._pos_copied = torch.Event()
        # Copies claim the scratch rows they fill, so blocks requests share are
        # copied once.
        self.claims = torch.zeros(
            config.num_blocks * _size, dtype=torch.int64, device=device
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
            pos = np.repeat(reqs * table.stride(0), n) + j * _size
            cpu_buf[:total].numpy()[:] = pos
            gpu_buf[:total].copy_(cpu_buf[:total], non_blocking=True)
            return gpu_buf[:total]

        self._pos_copied.synchronize()
        computed = num_computed[reqs]
        zeros = np.zeros_like(computed)
        for g in self.blocks:
            table = self.block_tables.block_tables[g].gpu
            tokens = self.block_tables.block_sizes[g]
            num_blocks = self.block_tables.num_blocks.np[g, reqs] // _size
            bufs = self._pos_bufs[g]
            w_hi = np.minimum((end - 1) // tokens + 1, num_blocks)
            # Own caches only need blocks holding previously computed tokens;
            # slots >= num_computed are written by this step before attention.
            r_hi = np.minimum((computed + tokens - 1) // tokens, num_blocks)
            pos_map: dict[Any, torch.Tensor] = {
                "w": positions(table, start // tokens, w_hi, *bufs["w"]),
                "r": positions(table, zeros, r_hi, *bufs["r"]),
            }
            if "a" in bufs:
                # Anchor caches also include blocks written by the anchor layer
                # earlier in this same step.
                pos_map["a"] = positions(table, zeros, w_hi, *bufs["a"])
            for win in self._windows:
                win_lo = np.maximum(start - win + 1, 0) // tokens
                pos_map[win] = positions(table, win_lo, r_hi, *bufs[win])
            self.blocks[g] = (table, pos_map)
        self._pos_copied.record()
        self._written_anchors.clear()
        _active = self
        self._advance()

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
                if (
                    pull
                    and index is not None
                    and (
                        self._anchor_pull_sources.get(index, set())
                        & self._written_anchors
                    )
                ):
                    # Ensure every peer's anchor writeback on self.stream is
                    # visible before pulling peer anchor pages.
                    self.handle.barrier()
                    self._written_anchors.clear()
                own_key: Any = self._layer_windows.get(index, "r") if pull else "w"
                entries = [(*e, own_key) for e in self.layers.get(index, [])]
                if pull:
                    entries.extend((*e, "a") for e in self.anchor_pulls.get(index, []))
                for g, rows, peers, row_stride, pos_key in entries:
                    table, pos_map = self.blocks[g]
                    pos = pos_map[pos_key]
                    if (n := pos.numel()) == 0:
                        continue
                    self.epoch += 1
                    _copy_pages[(min(n, _COPY_CTAS), _size if pull else 1)](
                        rows, rows.stride(0), rows.shape[1], peers, row_stride,
                        0 if pull else self.handle.rank, _size, table,
                        pos, n, self.claims, self.epoch, PULL=pull,
                        BLOCK=1024, num_warps=8,
                    )  # fmt: skip
                if not pull and index in self._anchor_sources:
                    self._written_anchors.add(index)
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
