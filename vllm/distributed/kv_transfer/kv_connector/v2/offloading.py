# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native V2 OffloadingConnector (CPU tier, `store_trigger='on_compute'`).

Built directly on the shared `vllm/v1/kv_offload/` infrastructure
(`CPUOffloadingSpec`, `CPUOffloadingManager`, `OffloadingWorker`,
`CanonicalKVCaches`) without inheriting from `KVConnectorBase_V1` or wrapping
the V1 `OffloadingConnector` facade.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import lcm
from typing import TYPE_CHECKING

import msgspec
import torch

from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_events import MEDIUM_CPU, BlockRemoved, BlockStored
from vllm.distributed.kv_transfer.kv_connector.utils import get_max_offload_tokens
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
    get_offloading_group_ids,
    validate_extra_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    build_canonical_kv_caches,
    is_direct_store_writer,
)
from vllm.distributed.kv_transfer.kv_connector.v2.base import (
    BoundaryStateOffload,
    FinishedJob,
    JobSpec,
    KVConnectorCapabilities,
    KVConnectorWorker,
    KVStoreConnector,
    LookupOutcome,
    RequestInfo,
    SaveReason,
)
from vllm.distributed.kv_transfer.kv_connector.v2.messages import (
    ConnectorEnd,
    GPUBlocks,
    GroupBlocks,
    JobResult,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v2.worker import EventWaiter
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    maybe_convert_block_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    GPULoadStoreSpec,
    LookupResult,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    get_offload_block_hash,
    get_offload_group_idx,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers
from vllm.v1.metrics.cache_hit_source import CacheHitSource

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, VllmConfig
    from vllm.distributed.kv_events import KVCacheEvent
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews

# Abandon a permanently declined finished-request drain after this many retries.
_MAX_DRAIN_DECLINES = 64


class _CPUEnd(msgspec.Struct, array_like=True, frozen=True):
    """The CPU end of a V2 offloading job."""

    op_id: int
    chunk_ids: list[int]


_encode = msgspec.msgpack.Encoder().encode
_decode_cpu_end = msgspec.msgpack.Decoder(_CPUEnd).decode


@dataclass(frozen=True, slots=True)
class _GroupLayout:
    group_id: int
    tokens_per_block: int
    blocks_per_chunk: int
    tokens_per_chunk: int
    hashes_per_chunk: int
    sw_chunks: int | None


@dataclass(slots=True)
class _PendingOp:
    keys: tuple[OffloadKey, ...]
    ctx: ReqContext
    trigger: StoreTrigger | None


@dataclass(slots=True)
class _LoadPlan:
    end_tokens: int
    keys: list[OffloadKey]
    ctx: ReqContext
    hit_sources: dict[CacheHitSource, int]


def offloading_capabilities(  # unref: ignore[unused-function]
    kv_transfer_config: "KVTransferConfig",
    vllm_config: "VllmConfig | None" = None,
) -> KVConnectorCapabilities:
    extra = kv_transfer_config.kv_connector_extra_config
    spec_cls = OffloadingSpecFactory.get_spec_cls(extra)
    if (
        vllm_config is not None
        and vllm_config.attention_config.hisparse_config is not None
    ):
        layout = "BLHNC" if vllm_config.model_config.use_mla else "BLNHC"
    else:
        layout = "LBHNC"
    return KVConnectorCapabilities(
        kv_cache_access=KVCacheAccess[spec_cls.kv_cache_access(extra).name],
        supports_sleep_mode=True,
        requires_piecewise_for_cudagraph=False,
        supports_hma=True,
        required_kvcache_layout=layout,
        only_restores_canonical_kv=True,
        supports_checkpointing=False,
        requires_block_hashes=True,
    )


def _create_validated_cpu_spec(
    vllm_config: "VllmConfig",
    kv_cache_config: "KVCacheConfig",
) -> CPUOffloadingSpec:
    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    extra = kv_transfer_config.kv_connector_extra_config
    if extra.get("async_init", False):
        raise ValueError("KV connector API V2 OffloadingConnector rejects async_init")
    if extra.get("sync_load_budget_bytes", 0):
        raise ValueError(
            "KV connector API V2 OffloadingConnector rejects sync_load_budget_bytes"
        )
    offload_config = build_offloading_config(vllm_config, kv_cache_config)
    validate_extra_config(offload_config)
    spec = OffloadingSpecFactory.create_spec(offload_config)
    if not isinstance(spec, CPUOffloadingSpec):
        raise ValueError(
            "KV connector API V2 OffloadingConnector supports only CPUOffloadingSpec "
            f"(got {type(spec).__name__})"
        )
    if spec.async_init:
        raise ValueError("KV connector API V2 OffloadingConnector rejects async_init")
    if spec.store_triggers != (StoreTrigger.ON_COMPUTE,):
        raise ValueError(
            "KV connector API V2 OffloadingConnector supports only "
            "store_trigger='on_compute'"
        )
    return spec


def _make_req_context(
    request: RequestInfo,
    key_positions: dict[OffloadKey, int] | None = None,
) -> ReqContext:
    return ReqContext(
        req_id=request.request_id,
        kv_transfer_params=request.kv_transfer_params,
        kv_hints=request.kv_hints,
        session_id=request.session_id,
        num_computed_tokens=request.num_computed_tokens,
        num_in_flight_tokens=request.num_in_flight_tokens,
        num_prompt_tokens=request.num_prompt_tokens,
        num_tokens=request.num_tokens,
        _offload_key_positions={} if key_positions is None else key_positions,
    )


def _chunk_key(
    group: _GroupLayout,
    block_hashes: Sequence[BlockHash],
    chunk_idx: int,
) -> OffloadKey:
    hash_idx = (chunk_idx + 1) * group.hashes_per_chunk - 1
    return make_offload_key(block_hashes[hash_idx], group.group_id)


# Loaded by name from the V2 connector registry.
class OffloadingStoreConnector(KVStoreConnector):
    """Native V2 scheduler half of OffloadingConnector (CPU tier)."""

    def __init__(
        self,
        name: str,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
    ):
        self.name = name
        self._vllm_config = vllm_config
        self._kv_cache_config = kv_cache_config
        self._spec = _create_validated_cpu_spec(vllm_config, kv_cache_config)
        self._manager = self._spec.get_manager(offloading_parent=None)
        self._blocks_per_chunk = self._spec.blocks_per_chunk
        _, self._tokens_per_hash = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )

        self._groups: tuple[_GroupLayout, ...] = tuple(
            _GroupLayout(
                group_id=g.group_id,
                tokens_per_block=g.tokens_per_block,
                blocks_per_chunk=self._blocks_per_chunk,
                tokens_per_chunk=g.tokens_per_block * self._blocks_per_chunk,
                hashes_per_chunk=(g.tokens_per_block * self._blocks_per_chunk)
                // self._tokens_per_hash,
                sw_chunks=g.sliding_window_size_in_chunks,
            )
            for g in self._spec.config.groups
        )
        self._group_by_id: dict[int, int] = {
            g.group_id: idx for idx, g in enumerate(self._groups)
        }
        self.supported_group_ids = tuple(g.group_id for g in self._groups)
        self._hit_alignment = lcm(*(g.tokens_per_chunk for g in self._groups))
        self._has_sw_groups = any(g.sw_chunks is not None for g in self._groups)
        # Non-offloaded prefix-cacheable groups bound external hits to local hit.
        self._has_unoffloaded_groups = set(
            kv_cache_config.prefix_cacheable_group_ids
        ) != set(self.supported_group_ids)

        self._next_op_id = 0
        self._in_flight: dict[int, _PendingOp] = {}
        self._pending_loads: dict[str, _LoadPlan] = {}
        # req_id -> next chunk index to offer per group.
        self._next_chunk_idx: dict[str, list[int]] = {}
        # Finished requests held due to declined drains.
        self._held: set[str] = set()
        self._released: set[str] = set()
        self._drain_declines: dict[str, int] = {}
        self._retry_drains = False
        self._events: list[KVCacheEvent] = []
        self._stats: KVConnectorStats | None = None

    def _alloc_op_id(self) -> int:
        self._next_op_id += 1
        return self._next_op_id

    def on_new_request(self, request: RequestInfo) -> None:
        ctx = _make_req_context(request)
        with self._manager.lock:
            self._manager.on_new_request(ctx)

    def lookup(
        self,
        request: RequestInfo,
        block_hashes: Sequence[BlockHash],
        local_hit_tokens: int,
        max_hit_tokens: int,
    ) -> LookupOutcome | None:
        if self._has_unoffloaded_groups:
            return None
        effective_max = max_hit_tokens
        if self._has_sw_groups and effective_max >= request.num_tokens:
            # Sliding-window suffix hits must still cover the recomputed last token.
            effective_max = request.num_tokens - 1
        usable_tokens = min(effective_max, len(block_hashes) * self._tokens_per_hash)
        max_aligned = (usable_tokens // self._hit_alignment) * self._hit_alignment
        if max_aligned <= local_hit_tokens:
            return None

        with self._manager.lock:
            ctx = _make_req_context(request)
            # First bound by full-attention groups (every chunk from local hit
            # through candidate end must be HIT).
            full_limit = max_aligned
            for g in self._groups:
                if g.sw_chunks is not None:
                    continue
                start_chunk = local_hit_tokens // g.tokens_per_chunk
                end_chunk = full_limit // g.tokens_per_chunk
                hit_end_chunk = start_chunk
                for chunk_idx in range(start_chunk, end_chunk):
                    key = _chunk_key(g, block_hashes, chunk_idx)
                    if self._manager.lookup(key, ctx) is not LookupResult.HIT:
                        break
                    hit_end_chunk = chunk_idx + 1
                full_limit = min(
                    full_limit,
                    (hit_end_chunk * g.tokens_per_chunk // self._hit_alignment)
                    * self._hit_alignment,
                )
                if full_limit <= local_hit_tokens:
                    return None

            # Find highest aligned boundary where every windowed/recurrent
            # group also has all required tail chunks ready as HIT.
            chosen_end = 0
            chosen_keys: list[OffloadKey] = []
            chosen_positions: dict[OffloadKey, int] = {}
            candidate = full_limit
            while candidate > local_hit_tokens:
                keys: list[OffloadKey] = []
                positions: dict[OffloadKey, int] = {}
                ok = True
                for g in self._groups:
                    end_chunk = candidate // g.tokens_per_chunk
                    local_chunk = local_hit_tokens // g.tokens_per_chunk
                    if g.sw_chunks is None:
                        start_chunk = local_chunk
                    else:
                        start_chunk = max(local_chunk, end_chunk - g.sw_chunks)
                    for chunk_idx in range(start_chunk, end_chunk):
                        key = _chunk_key(g, block_hashes, chunk_idx)
                        if (
                            g.sw_chunks is not None
                            and self._manager.lookup(key, ctx) is not LookupResult.HIT
                        ):
                            ok = False
                            break
                        keys.append(key)
                        positions[key] = (chunk_idx + 1) * g.tokens_per_chunk
                    if not ok:
                        break
                if ok and keys:
                    commit_ctx = _make_req_context(request, positions)
                    committed = self._manager.commit_hits(keys, commit_ctx)
                    if committed is not None:
                        chosen_end = candidate
                        chosen_keys = keys
                        chosen_positions = positions
                        break
                candidate -= self._hit_alignment

            if chosen_end <= local_hit_tokens or not chosen_keys:
                return None

            matched = chosen_end - local_hit_tokens
            hit_sources = {CacheHitSource.HOST: matched}
            self._pending_loads[request.request_id] = _LoadPlan(
                end_tokens=chosen_end,
                keys=chosen_keys,
                ctx=_make_req_context(request, chosen_positions),
                hit_sources=hit_sources,
            )
            return LookupOutcome(
                num_matched_tokens=matched,
                load_async=True,
                loaded_group_ids=self.supported_group_ids,
                hit_sources=hit_sources,
            )

    def cancel_load_plan(self, request_id: str) -> None:
        self._pending_loads.pop(request_id, None)

    def prepare_load(
        self,
        request_id: str,
        gpu_blocks: GPUBlocks,
        num_local_tokens: int,
        num_external_tokens: int,
    ) -> list[JobSpec]:
        plan = self._pending_loads.pop(request_id, None)
        if plan is None or num_external_tokens <= 0:
            return []

        target_end = num_local_tokens + num_external_tokens
        # If an external cap (e.g. aux_output_connector) shortened the hit,
        # filter the planned keys to those covering [num_local_tokens, target_end).
        if target_end < plan.end_tokens:
            keys = [
                k
                for k in plan.keys
                if (pos := plan.ctx.get_offload_key_position(k)) is not None
                and pos <= target_end
            ]
        else:
            keys = plan.keys
        if not keys:
            return []

        # Skip prefix-hit chunks on subsequent save offers.
        self._next_chunk_idx[request_id] = [
            target_end // g.tokens_per_chunk for g in self._groups
        ]

        blocks_by_gid = {g.group_id: g for g in gpu_blocks.groups}
        selected_groups: list[GroupBlocks] = []
        for g in self._groups:
            full = blocks_by_gid[g.group_id]
            start_block = num_local_tokens // g.tokens_per_block
            end_block = target_end // g.tokens_per_block
            if g.sw_chunks is not None:
                # Only copy the loaded window chunks.
                end_chunk = target_end // g.tokens_per_chunk
                start_chunk = max(
                    num_local_tokens // g.tokens_per_chunk,
                    end_chunk - g.sw_chunks,
                )
                start_block = max(start_block, start_chunk * g.blocks_per_chunk)
            rel_start = start_block - full.first_block
            rel_end = end_block - full.first_block
            selected_groups.append(
                GroupBlocks(
                    g.group_id,
                    start_block,
                    full.block_ids[rel_start:rel_end],
                )
            )

        with self._manager.lock:
            cpu_spec = self._manager.prepare_load(keys, plan.ctx)
        assert isinstance(cpu_spec, CPULoadStoreSpec)

        op_id = self._alloc_op_id()
        self._in_flight[op_id] = _PendingOp(
            keys=tuple(keys), ctx=plan.ctx, trigger=None
        )
        return [
            JobSpec(
                connector=self.name,
                request_id=request_id,
                src=ConnectorEnd(_encode(_CPUEnd(op_id, cpu_spec.block_ids.tolist()))),
                dst=GPUBlocks(selected_groups),
            )
        ]

    def _offer_saves(
        self,
        request: RequestInfo,
        block_hashes: Sequence[BlockHash],
        gpu_blocks: GPUBlocks,
        num_computed_tokens: int,
        boundary_states: Sequence[BoundaryStateOffload],
        *,
        drain: bool,
    ) -> tuple[list[JobSpec], bool]:
        """Offer computed chunks to `CPUOffloadingManager`. Returns `(jobs,
        needs_retry)` where `needs_retry` is True if a drain had unaccepted
        chunks to retry later."""
        req_id = request.request_id
        limit = num_computed_tokens
        max_offload_tokens = get_max_offload_tokens(request.kv_transfer_params)
        if max_offload_tokens is not None:
            limit = min(limit, max_offload_tokens)
        limit = min(limit, len(block_hashes) * self._tokens_per_hash)

        next_idxs = self._next_chunk_idx.setdefault(req_id, [0] * len(self._groups))
        blocks_by_gid = {g.group_id: g for g in gpu_blocks.groups}

        # Map Mamba boundary state snapshots by (group_id, chunk_idx) -> block_id.
        boundary_by_chunk: dict[tuple[int, int], int] = {}
        for group_id, block_id, num_tokens in boundary_states:
            g_pos = self._group_by_id.get(group_id)
            if g_pos is None:
                continue
            g = self._groups[g_pos]
            if num_tokens % g.tokens_per_chunk == 0:
                c_idx = num_tokens // g.tokens_per_chunk - 1
                boundary_by_chunk[(group_id, c_idx)] = block_id

        candidates: list[OffloadKey] = []
        key_positions: dict[OffloadKey, int] = {}
        # key -> (group_pos, chunk_idx, block_ids_for_chunk)
        key_meta: dict[OffloadKey, tuple[int, int, list[int]]] = {}
        offered_ends: list[int] = list(next_idxs)

        for g_pos, g in enumerate(self._groups):
            full = blocks_by_gid.get(g.group_id)
            if full is None:
                continue
            start_chunk = next_idxs[g_pos]
            end_chunk = limit // g.tokens_per_chunk
            if end_chunk <= start_chunk:
                continue
            for chunk_idx in range(start_chunk, end_chunk):
                b_start = chunk_idx * g.blocks_per_chunk - full.first_block
                b_end = b_start + g.blocks_per_chunk
                if b_start < 0 or b_end > len(full.block_ids):
                    break
                if (
                    snap_bid := boundary_by_chunk.get((g.group_id, chunk_idx))
                ) is not None:
                    chunk_bids = [snap_bid]
                else:
                    chunk_bids = full.block_ids[b_start:b_end]
                key = _chunk_key(g, block_hashes, chunk_idx)
                candidates.append(key)
                key_positions[key] = (chunk_idx + 1) * g.tokens_per_chunk
                key_meta[key] = (g_pos, chunk_idx, chunk_bids)
                offered_ends[g_pos] = chunk_idx + 1

        if not candidates:
            return [], False

        ctx = _make_req_context(request, key_positions)
        with self._manager.lock:
            out = self._manager.prepare_store(
                candidates,
                ctx,
                trigger=StoreTrigger.ON_COMPUTE,
                drain=drain,
            )

        if out is None:
            return [], True

        # Advance each group's cursor up to the earliest retry chunk (or end).
        retry_min: dict[int, int] = {}
        for retry_key in out.keys_to_retry:
            if (meta := key_meta.get(retry_key)) is not None:
                g_pos, c_idx, _ = meta
                prev = retry_min.get(g_pos)
                if prev is None or c_idx < prev:
                    retry_min[g_pos] = c_idx

        for g_pos in range(len(self._groups)):
            if g_pos in retry_min:
                next_idxs[g_pos] = min(offered_ends[g_pos], retry_min[g_pos])
            else:
                next_idxs[g_pos] = offered_ends[g_pos]

        needs_retry = bool(retry_min)
        if not out.keys_to_store:
            return [], needs_retry

        assert isinstance(out.store_spec, CPULoadStoreSpec)
        cpu_chunk_ids = out.store_spec.block_ids.tolist()
        assert len(cpu_chunk_ids) == len(out.keys_to_store)

        # Group accepted keys into contiguous runs per group so GroupBlocks'
        # logical-contiguity invariant holds even on partial acceptance.
        runs_by_group: list[list[tuple[int, list[int], list[int]]]] = [
            [] for _ in self._groups
        ]
        for key, cpu_id in zip(out.keys_to_store, cpu_chunk_ids):
            g_pos, c_idx, bids = key_meta[key]
            g = self._groups[g_pos]
            first_blk = c_idx * g.blocks_per_chunk
            group_runs = runs_by_group[g_pos]
            if group_runs and group_runs[-1][0] + len(group_runs[-1][1]) == first_blk:
                group_runs[-1][1].extend(bids)
                group_runs[-1][2].append(cpu_id)
            else:
                group_runs.append((first_blk, list(bids), [cpu_id]))

        # Usually there is at most one contiguous run per group -> one job.
        max_runs = max((len(r) for r in runs_by_group), default=0)
        specs: list[JobSpec] = []
        # Pair each run slice into a JobSpec, keeping exact key->chunk order.
        key_idx_by_cpu = {cid: k for k, cid in zip(out.keys_to_store, cpu_chunk_ids)}
        for run_idx in range(max_runs):
            job_groups: list[GroupBlocks] = []
            job_cpu_ids: list[int] = []
            job_keys: list[OffloadKey] = []
            for g_pos, g in enumerate(self._groups):
                group_runs = runs_by_group[g_pos]
                if run_idx < len(group_runs):
                    first_blk, bids, cids = group_runs[run_idx]
                    job_groups.append(GroupBlocks(g.group_id, first_blk, bids))
                    job_cpu_ids.extend(cids)
                    job_keys.extend(key_idx_by_cpu[cid] for cid in cids)
                else:
                    job_groups.append(GroupBlocks(g.group_id, 0, []))
            op_id = self._alloc_op_id()
            self._in_flight[op_id] = _PendingOp(
                keys=tuple(job_keys),
                ctx=ctx,
                trigger=StoreTrigger.ON_COMPUTE,
            )
            specs.append(
                JobSpec(
                    connector=self.name,
                    request_id=req_id,
                    src=GPUBlocks(job_groups),
                    dst=ConnectorEnd(_encode(_CPUEnd(op_id, job_cpu_ids))),
                )
            )
        return specs, needs_retry

    def prepare_save(
        self,
        request: RequestInfo,
        block_hashes: Sequence[BlockHash],
        gpu_blocks: GPUBlocks,
        num_computed_tokens: int,
        boundary_states: Sequence[BoundaryStateOffload],
        reason: SaveReason,
    ) -> list[JobSpec]:
        specs, _ = self._offer_saves(
            request,
            block_hashes,
            gpu_blocks,
            num_computed_tokens,
            boundary_states,
            drain=(reason is SaveReason.FINISHED),
        )
        return specs

    def on_request_finished(
        self,
        request: RequestInfo,
        block_hashes: Sequence[BlockHash],
        gpu_blocks: GPUBlocks,
        num_computed_tokens: int,
        boundary_states: Sequence[BoundaryStateOffload],
        finished_partial_tails: Sequence[tuple[int, int, int]] = (),
    ) -> tuple[bool, list[JobSpec]]:
        req_id = request.request_id
        self._pending_loads.pop(req_id, None)
        specs, needs_retry = self._offer_saves(
            request,
            block_hashes,
            gpu_blocks,
            num_computed_tokens,
            boundary_states,
            drain=True,
        )
        if needs_retry:
            self._held.add(req_id)
            self._drain_declines[req_id] = 0
            return True, specs
        self._finalize_request(request)
        return False, specs

    def _finalize_request(self, request: RequestInfo) -> None:
        req_id = request.request_id
        self._next_chunk_idx.pop(req_id, None)
        self._drain_declines.pop(req_id, None)
        self._held.discard(req_id)
        ctx = _make_req_context(request)
        with self._manager.lock:
            self._manager.on_request_finished(ctx)

    def has_held_requests(self) -> bool:
        return bool(self._held)

    def take_released_requests(self) -> set[str]:
        released, self._released = self._released, set()
        return released

    def retry_held_saves(
        self,
        resolve_request: Callable[
            [str], tuple[RequestInfo, Sequence[BlockHash], GPUBlocks] | None
        ],
    ) -> list[JobSpec]:
        if not self._held or not self._retry_drains:
            return []
        self._retry_drains = False
        specs: list[JobSpec] = []
        for req_id in list(self._held):
            resolved = resolve_request(req_id)
            if resolved is None:
                self._held.discard(req_id)
                self._drain_declines.pop(req_id, None)
                continue
            info, hashes, gpu_blocks = resolved
            req_specs, needs_retry = self._offer_saves(
                info,
                hashes,
                gpu_blocks,
                info.num_computed_tokens,
                (),
                drain=True,
            )
            specs.extend(req_specs)
            if not needs_retry:
                self._finalize_request(info)
                self._released.add(req_id)
            elif not req_specs:
                declines = self._drain_declines.get(req_id, 0) + 1
                if declines >= _MAX_DRAIN_DECLINES:
                    self._finalize_request(info)
                    self._released.add(req_id)
                else:
                    self._drain_declines[req_id] = declines
            else:
                self._drain_declines[req_id] = 0
        return specs

    def on_transfers_done(self, finished: Sequence[FinishedJob]) -> None:
        transfers: list[CompletedTransfer] = []
        for done in finished:
            end = _decode_cpu_end(done.job.connector_end.metadata)
            op = self._in_flight.pop(end.op_id, None)
            if op is None:
                continue
            transfers.append(
                CompletedTransfer(
                    keys=op.keys,
                    req_context=op.ctx,
                    trigger=op.trigger,
                    success=done.ok,
                    fatal=False,
                )
            )
        if not transfers:
            return
        if self._held:
            self._retry_drains = True
        with self._manager.lock:
            result = self._manager.on_step_end(StepEndContext(transfers=transfers))
        self._record_manager_events(result.events)
        if result.stats is not None:
            if self._stats is None:
                self._stats = result.stats
            else:
                self._stats.aggregate(result.stats)

    def _record_manager_events(self, events) -> None:
        for ev in events:
            if ev.metadata_only:
                continue
            hashes = [
                maybe_convert_block_hash(BlockHash(get_offload_block_hash(k)))
                for k in ev.keys
            ]
            if not hashes:
                continue
            medium = MEDIUM_CPU
            if ev.removed:
                self._events.append(BlockRemoved(block_hashes=hashes, medium=medium))
            else:
                first_gid = get_offload_group_idx(ev.keys[0])
                g_pos = self._group_by_id.get(first_gid, 0)
                block_size = self._groups[g_pos].tokens_per_chunk
                self._events.append(
                    BlockStored(
                        block_hashes=hashes,
                        parent_block_hash=None,
                        token_ids=[],
                        block_size=block_size,
                        lora_id=None,
                        medium=medium,
                    )
                )

    def on_schedule_end(self) -> None:
        with self._manager.lock:
            self._manager.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=(),
                    preempted_req_ids=(),
                    live_plan_req_ids=(),
                )
            )

    def reset_cache(self) -> bool:
        if self._in_flight or self._held:
            return False
        with self._manager.lock:
            self._manager.reset_cache()
        self._pending_loads.clear()
        self._next_chunk_idx.clear()
        self._drain_declines.clear()
        self._released.clear()
        self._retry_drains = False
        return True

    def take_events(self) -> Sequence["KVCacheEvent"]:
        events, self._events = self._events, []
        return events

    def get_stats(self) -> "KVConnectorStats | None":
        stats, self._stats = self._stats, None
        return stats

    def shutdown(self) -> None:
        self._manager.shutdown()


# Loaded by name from the V2 connector registry.
class OffloadingConnectorWorker(KVConnectorWorker):
    """Native V2 worker half of OffloadingConnector (CPU tier)."""

    def __init__(
        self,
        name: str,
        rank: int,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        kv_caches: "KVCacheViews",
        complete: Callable[[Sequence[JobResult]], None],
        send: Callable[[bytes], None],
        request_poll: Callable[[], None],
        on_error: Callable[[Exception], None],
    ):
        super().__init__(
            name,
            rank,
            vllm_config,
            kv_cache_config,
            kv_caches,
            complete,
            send,
            request_poll,
            on_error,
        )
        self._spec = _create_validated_cpu_spec(vllm_config, kv_cache_config)
        self._group_ids = get_offloading_group_ids(kv_cache_config)
        self._group_index = {gid: idx for idx, gid in enumerate(self._group_ids)}
        self._is_store_writer = is_direct_store_writer(self._spec)
        self._kv_caches = build_canonical_kv_caches(
            vllm_config, kv_cache_config, kv_caches
        )
        self._worker = self._spec.get_worker(self._kv_caches)
        self._worker.start_deferred_setup()
        # Transfers of one direction run in order: a waiter per direction asks
        # for a poll as each completes and forwards any CUDA error to runtime.
        self._waiters = {
            is_load: EventWaiter(
                "KVOffloadCompletions", self._on_copy_done, self.on_error
            )
            for is_load in (True, False)
        }

    def _on_copy_done(self, event: torch.Event, value: None) -> None:
        self.request_poll()

    def _to_gpu_spec(self, gpu_blocks: GPUBlocks) -> GPULoadStoreSpec:
        """Normalize incoming `GroupBlocks` by `group_id` into the worker's
        exact registered group order, filling omitted groups as empty and
        rejecting unknown or duplicate group IDs."""
        ordered: list[GroupBlocks | None] = [None] * len(self._group_ids)
        for g in gpu_blocks.groups:
            pos = self._group_index.get(g.group_id)
            if pos is None:
                raise ValueError(
                    f"Unknown KV cache group_id {g.group_id} for "
                    f"OffloadingConnector (registered: {self._group_ids})"
                )
            if ordered[pos] is not None:
                raise ValueError(f"Duplicate KV cache group_id {g.group_id} in job")
            ordered[pos] = g

        block_ids: list[int] = []
        group_sizes: list[int] = []
        block_indices: list[int] = []
        for g in ordered:
            if g is None or not g.block_ids:
                group_sizes.append(0)
                block_indices.append(0)
            else:
                block_ids.extend(g.block_ids)
                group_sizes.append(len(g.block_ids))
                block_indices.append(g.first_block)
        return GPULoadStoreSpec(
            block_ids,
            group_sizes=group_sizes,
            block_indices=block_indices,
        )

    def submit(self, jobs: Sequence[TransferJob]) -> None:
        results: list[JobResult] = []
        for job in jobs:
            gpu_spec = self._to_gpu_spec(job.gpu_blocks)
            cpu_spec = CPULoadStoreSpec(
                _decode_cpu_end(job.connector_end.metadata).chunk_ids
            )
            device_ptrs = resolve_device_pointers(gpu_spec, self._kv_caches)
            if job.is_load:
                submitted = self._worker.submit_load(job.job_id, cpu_spec, device_ptrs)
            elif self._is_store_writer:
                submitted = self._worker.submit_store(job.job_id, device_ptrs, cpu_spec)
            else:
                results.append(JobResult(job.job_id, True))
                continue
            if submitted:
                event = self._worker.completion_event(job.job_id)
                assert event is not None, (
                    "V2 OffloadingConnectorWorker requires completion_event()"
                )
                self._waiters[job.is_load].put(event, None)
            else:
                results.append(JobResult(job.job_id, False))
        if results:
            self.complete(results)

    def poll(self) -> None:
        results: list[JobResult] = []
        for transfer in self._worker.get_finished():
            if transfer.fatal:
                # A fatal load or store may still touch GPU or CPU memory;
                # fail the worker rather than releasing pins or reusing chunks.
                raise RuntimeError(f"KV offload job {transfer.job_id} failed fatally")
            results.append(JobResult(transfer.job_id, transfer.success))
        if results:
            self.complete(results)

    def shutdown(self) -> None:
        for waiter in self._waiters.values():
            waiter.close()
        self._worker.shutdown()
