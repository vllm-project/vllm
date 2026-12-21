# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native V2 OffloadingConnector (CPU tier, full-attention, `on_compute`).

Built directly on the shared `vllm/v1/kv_offload/` infrastructure
(`CPUOffloadingSpec`, `CPUOffloadingManager`, `OffloadingWorker`,
`CanonicalKVCaches`) without inheriting from `KVConnectorBase_V1` or wrapping
the V1 `OffloadingConnector` facade.

The internal layout models groups via `GroupBlocks(group_id, ...)` so hybrid
KV caches (HMA / SWA / Mamba) can be added later without changing V2 core,
while startup validation currently restricts this connector to single-group
full-attention CPU offloading.
"""

import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import lcm
from typing import TYPE_CHECKING

import msgspec
import torch

from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_transfer.kv_connector.utils import (
    get_max_load_tokens,
    get_max_offload_tokens,
)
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
    FinishedJob,
    JobSpec,
    KVConnectorCapabilities,
    KVConnectorWorker,
    KVStoreConnector,
    LookupOutcome,
    RequestInfo,
)
from vllm.distributed.kv_transfer.kv_connector.v2.messages import (
    ConnectorEnd,
    GPUBlocks,
    GroupBlocks,
    JobResult,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v2.worker import EventWaiter
from vllm.v1.core.kv_cache_utils import BlockHash, resolve_kv_cache_block_sizes
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    GPULoadStoreSpec,
    LookupResult,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers
from vllm.v1.metrics.cache_hit_source import CacheHitSource

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews

# Abandon a permanently declined finished-request drain after this many retries.
_MAX_DRAIN_DECLINES = 64
_EMPTY_SPECS: list[JobSpec] = []
_EMPTY_SET: set[str] = set()
_EMPTY_SCHEDULE_END_CONTEXT = ScheduleEndContext(
    new_req_ids=(),
    preempted_req_ids=(),
    live_plan_req_ids=(),
)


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


def offloading_capabilities(  # unref: ignore[unused-function]
    kv_transfer_config: "KVTransferConfig",
    vllm_config: "VllmConfig | None" = None,
) -> KVConnectorCapabilities:
    extra = kv_transfer_config.kv_connector_extra_config
    spec_cls = OffloadingSpecFactory.get_spec_cls(extra)
    return KVConnectorCapabilities(
        kv_cache_access=KVCacheAccess[spec_cls.kv_cache_access(extra).name],
        supports_sleep_mode=False,
        requires_piecewise_for_cudagraph=False,
        supports_hma=False,
        required_kvcache_layout="LBHNC",
        only_restores_canonical_kv=True,
    )


def validate_offloading_config(
    vllm_config: "VllmConfig",
) -> None:
    """Validate config-known V2 OffloadingConnector restrictions early."""
    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    extra = kv_transfer_config.kv_connector_extra_config
    if extra.get("async_init", False):
        raise ValueError("KV connector API V2 OffloadingConnector rejects async_init")
    if extra.get("sync_load_budget_bytes", 0):
        raise ValueError(
            "KV connector API V2 OffloadingConnector rejects sync_load_budget_bytes"
        )
    if (
        vllm_config.kv_events_config is not None
        and vllm_config.kv_events_config.enable_kv_cache_events
    ) or extra.get("self_describing_kv_events", False):
        raise ValueError(
            "KV connector API V2 OffloadingConnector does not support "
            "KV cache events yet"
        )
    spec_cls = OffloadingSpecFactory.get_spec_cls(extra)
    if spec_cls is not CPUOffloadingSpec:
        raise ValueError(
            "KV connector API V2 OffloadingConnector supports only CPUOffloadingSpec "
            f"(got {spec_cls.__name__})"
        )
    trigger = extra.get("store_trigger", "on_compute")
    if trigger != "on_compute":
        raise ValueError(
            "KV connector API V2 OffloadingConnector supports only "
            "store_trigger='on_compute'"
        )


def _create_validated_cpu_spec(
    vllm_config: "VllmConfig",
    kv_cache_config: "KVCacheConfig",
) -> CPUOffloadingSpec:
    validate_offloading_config(vllm_config)
    if len(kv_cache_config.kv_cache_groups) != 1:
        raise ValueError(
            "KV connector API V2 OffloadingConnector does not support "
            "hybrid KV cache (HMA) yet"
        )
    only_group = kv_cache_config.kv_cache_groups[0]
    if only_group.manager_cls is not FullAttentionManager:
        raise ValueError(
            "KV connector API V2 OffloadingConnector supports only "
            f"FullAttentionManager groups (got {only_group.manager_cls.__name__})"
        )

    offload_config = build_offloading_config(vllm_config, kv_cache_config)
    validate_extra_config(offload_config)
    spec = OffloadingSpecFactory.create_spec(offload_config)
    # Exact type check: TieringOffloadingSpec subclasses CPUOffloadingSpec.
    if type(spec) is not CPUOffloadingSpec:
        raise ValueError(
            "KV connector API V2 OffloadingConnector supports only CPUOffloadingSpec "
            f"(got {type(spec).__name__})"
        )
    if spec.store_triggers != (StoreTrigger.ON_COMPUTE,):
        raise ValueError(
            "KV connector API V2 OffloadingConnector supports only "
            "store_trigger='on_compute'"
        )
    if any(g.sliding_window_size_in_chunks is not None for g in spec.config.groups):
        raise ValueError(
            "KV connector API V2 OffloadingConnector does not support "
            "sliding-window KV cache groups yet"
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
        self._spec = _create_validated_cpu_spec(vllm_config, kv_cache_config)
        self._manager = self._spec.get_manager(offloading_parent=None)
        self._blocks_per_chunk = self._spec.blocks_per_chunk
        self._access_mode = self._spec.access_mode
        self._offload_prompt_only = self._spec.offload_prompt_only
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
            )
            for g in self._spec.config.groups
        )
        self._supported_group_ids = tuple(g.group_id for g in self._groups)
        self._hit_alignment = lcm(*(g.tokens_per_chunk for g in self._groups))

        self._next_op_id = 0
        # Keyed by the encoded ConnectorEnd bytes to avoid msgpack decoding on
        # the engine thread when jobs complete.
        self._in_flight: dict[bytes, _PendingOp] = {}
        self._pending_loads: dict[str, _LoadPlan] = {}
        # When GPU prefix caching is enabled, count in-flight CPU->GPU loads
        # per chunk key so concurrent requests sharing a prefix wait and reuse
        # the loaded GPU blocks instead of duplicating the copy and memory.
        self._chunks_being_loaded: Counter[OffloadKey] | None = (
            Counter() if vllm_config.cache_config.enable_prefix_caching else None
        )
        # req_id -> next chunk index to offer per group.
        self._next_chunk_idx: dict[str, list[int]] = {}
        # req_id -> minimum computed tokens before the next save chunk becomes
        # eligible (`sys.maxsize` when permanently capped by prompt-only or
        # `max_offload_tokens`). Enables 0-allocation decode fast paths.
        self._next_save_token: dict[str, int] = {}
        self._max_offload_tokens: dict[str, int | None] = {}
        # Finished requests held due to declined drains while transfers run.
        self._held: set[str] = set()
        self._released: set[str] = set()
        self._drain_declines: dict[str, int] = {}
        self._retry_drains = False
        self._stats: KVConnectorStats | None = None

    def _alloc_op_id(self) -> int:
        self._next_op_id += 1
        return self._next_op_id

    def on_new_request(self, request: RequestInfo) -> None:
        self._max_offload_tokens[request.request_id] = get_max_offload_tokens(
            request.kv_transfer_params
        )
        ctx = _make_req_context(request)
        with self._manager.lock:
            self._manager.on_new_request(ctx)

    def on_request_restarted(self, request_id: str) -> None:
        self._next_chunk_idx[request_id] = [0] * len(self._groups)
        self._next_save_token.pop(request_id, None)

    def wants_save(self, request_id: str, num_computed_tokens: int) -> bool:
        if not self._access_mode.can_write:
            return False
        next_tok = self._next_save_token.get(request_id)
        return next_tok is None or num_computed_tokens >= next_tok

    def lookup(
        self,
        request: RequestInfo,
        block_hashes: Sequence[BlockHash],
        local_hit_tokens: int,
        max_hit_tokens: int,
    ) -> LookupOutcome | None:
        # Fresh admission or post-preemption restart: reset save cursors so
        # recomputed chunks whose CPU copies were evicted can be offered again.
        self.on_request_restarted(request.request_id)
        if not self._access_mode.can_read:
            return None
        usable_tokens = min(max_hit_tokens, len(block_hashes) * self._tokens_per_hash)
        max_load_tokens = get_max_load_tokens(request.kv_transfer_params)
        if max_load_tokens is not None:
            usable_tokens = min(usable_tokens, local_hit_tokens + max_load_tokens)
        max_aligned = (usable_tokens // self._hit_alignment) * self._hit_alignment
        if max_aligned <= local_hit_tokens:
            return None

        with self._manager.lock:
            ctx = _make_req_context(request)
            full_limit = max_aligned
            group_hits: list[list[tuple[OffloadKey, int]]] = []
            for g in self._groups:
                start_chunk = local_hit_tokens // g.tokens_per_chunk
                end_chunk = full_limit // g.tokens_per_chunk
                hits: list[tuple[OffloadKey, int]] = []
                for chunk_idx in range(start_chunk, end_chunk):
                    key = _chunk_key(g, block_hashes, chunk_idx)
                    if self._manager.lookup(key, ctx) is not LookupResult.HIT:
                        break
                    hits.append((key, (chunk_idx + 1) * g.tokens_per_chunk))
                hit_end_chunk = start_chunk + len(hits)
                full_limit = min(
                    full_limit,
                    (hit_end_chunk * g.tokens_per_chunk // self._hit_alignment)
                    * self._hit_alignment,
                )
                if full_limit <= local_hit_tokens:
                    return None
                group_hits.append(hits)

            trimmed = [
                [(k, pos) for k, pos in hits if pos <= full_limit]
                for hits in group_hits
            ]
            if self._chunks_being_loaded and any(
                key in self._chunks_being_loaded for hits in trimmed for key, _ in hits
            ):
                return LookupOutcome(num_matched_tokens=None)

            chosen_end = 0
            chosen_keys: list[OffloadKey] = []
            chosen_ctx: ReqContext | None = None
            candidate = full_limit
            while candidate > local_hit_tokens:
                keys: list[OffloadKey] = []
                positions: dict[OffloadKey, int] = {}
                for hits in trimmed:
                    for key, pos in hits:
                        if pos > candidate:
                            break
                        keys.append(key)
                        positions[key] = pos
                if keys:
                    commit_ctx = _make_req_context(request, positions)
                    if self._manager.commit_hits(keys, commit_ctx) is not None:
                        chosen_end = candidate
                        chosen_keys = keys
                        chosen_ctx = commit_ctx
                        break
                candidate -= self._hit_alignment

            if chosen_end <= local_hit_tokens or not chosen_keys or chosen_ctx is None:
                return None

            matched = chosen_end - local_hit_tokens
            hit_sources = {CacheHitSource.HOST: matched}
            self._pending_loads[request.request_id] = _LoadPlan(
                end_tokens=chosen_end,
                keys=chosen_keys,
                ctx=chosen_ctx,
            )
            return LookupOutcome(
                num_matched_tokens=matched,
                loaded_group_ids=self._supported_group_ids,
                hit_sources=hit_sources,
            )

    def cancel_load_plan(self, request_id: str) -> None:
        plan = self._pending_loads.pop(request_id, None)
        if plan is not None:
            with self._manager.lock:
                self._manager.commit_hits((), plan.ctx)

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
        if target_end < plan.end_tokens:
            keys = [
                k
                for k in plan.keys
                if (pos := plan.ctx.get_offload_key_position(k)) is not None
                and pos <= target_end
            ]
            if not keys:
                return []
            # Align target_end to the last kept chunk boundary so GPU block
            # counts always match the selected CPU chunks.
            aligned_end = max(
                pos
                for k in keys
                if (pos := plan.ctx.get_offload_key_position(k)) is not None
            )
            target_end = min(target_end, aligned_end)
        else:
            keys = plan.keys
            if not keys:
                return []

        # Skip prefix-hit chunks on subsequent save offers.
        self._next_chunk_idx[request_id] = [
            target_end // g.tokens_per_chunk for g in self._groups
        ]
        self._next_save_token.pop(request_id, None)

        blocks_by_gid = {g.group_id: g for g in gpu_blocks.groups}
        selected_groups: list[GroupBlocks] = []
        for g in self._groups:
            full = blocks_by_gid[g.group_id]
            start_block = num_local_tokens // g.tokens_per_block
            end_block = target_end // g.tokens_per_block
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
        meta = _encode(_CPUEnd(op_id, cpu_spec.block_ids.tolist()))
        self._in_flight[meta] = _PendingOp(keys=tuple(keys), ctx=plan.ctx, trigger=None)
        if self._chunks_being_loaded is not None:
            self._chunks_being_loaded.update(keys)
        return [
            JobSpec(
                connector=self.name,
                request_id=request_id,
                src=ConnectorEnd(meta),
                dst=GPUBlocks(selected_groups),
            )
        ]

    def _update_next_save_token(
        self,
        req_id: str,
        request: RequestInfo,
        next_idxs: list[int],
        max_offload_tokens: int | None,
        has_retry: bool,
    ) -> None:
        if has_retry:
            self._next_save_token[req_id] = 0
            return
        needed = min(
            (next_idxs[g_pos] + 1) * g.tokens_per_chunk
            for g_pos, g in enumerate(self._groups)
        )
        cap = sys.maxsize
        if self._offload_prompt_only:
            cap = min(cap, request.num_prompt_tokens)
        if max_offload_tokens is not None:
            cap = min(cap, max_offload_tokens)
        self._next_save_token[req_id] = sys.maxsize if needed > cap else needed

    def _offer_saves(
        self,
        request: RequestInfo,
        block_hashes: Sequence[BlockHash],
        resolve_blocks: Callable[[], GPUBlocks],
        num_computed_tokens: int,
        *,
        drain: bool,
    ) -> tuple[list[JobSpec], bool]:
        """Offer computed chunks to `CPUOffloadingManager`. Returns `(jobs,
        needs_retry)` where `needs_retry` is True if a drain had unaccepted
        chunks to retry later."""
        if not self._access_mode.can_write:
            return _EMPTY_SPECS, False

        req_id = request.request_id
        limit = min(
            num_computed_tokens,
            request.num_tokens,
            len(block_hashes) * self._tokens_per_hash,
        )
        if self._offload_prompt_only:
            limit = min(limit, request.num_prompt_tokens)
        if req_id in self._max_offload_tokens:
            max_offload_tokens = self._max_offload_tokens[req_id]
        else:
            max_offload_tokens = get_max_offload_tokens(request.kv_transfer_params)
            self._max_offload_tokens[req_id] = max_offload_tokens
        if max_offload_tokens is not None:
            limit = min(limit, max_offload_tokens)

        next_idxs = self._next_chunk_idx.get(req_id)
        if next_idxs is None:
            next_idxs = [0] * len(self._groups)
            self._next_chunk_idx[req_id] = next_idxs
        # Fast path before resolving block IDs: skip decode steps with no new
        # eligible chunk without copying the request's block table.
        has_eligible = False
        for g_pos, g in enumerate(self._groups):
            if limit // g.tokens_per_chunk > next_idxs[g_pos]:
                has_eligible = True
                break
        if not has_eligible:
            self._update_next_save_token(
                req_id, request, next_idxs, max_offload_tokens, False
            )
            return _EMPTY_SPECS, False

        gpu_blocks = resolve_blocks()
        blocks_by_gid = {g.group_id: g for g in gpu_blocks.groups}

        candidates: list[OffloadKey] = []
        key_positions: dict[OffloadKey, int] = {}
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
            self._update_next_save_token(
                req_id, request, next_idxs, max_offload_tokens, True
            )
            return _EMPTY_SPECS, True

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
        self._update_next_save_token(
            req_id, request, next_idxs, max_offload_tokens, needs_retry
        )
        if not out.keys_to_store:
            return _EMPTY_SPECS, needs_retry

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

        max_runs = max((len(r) for r in runs_by_group), default=0)
        specs: list[JobSpec] = []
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
            meta = _encode(_CPUEnd(op_id, job_cpu_ids))
            self._in_flight[meta] = _PendingOp(
                keys=tuple(job_keys),
                ctx=ctx,
                trigger=StoreTrigger.ON_COMPUTE,
            )
            specs.append(
                JobSpec(
                    connector=self.name,
                    request_id=req_id,
                    src=GPUBlocks(job_groups),
                    dst=ConnectorEnd(meta),
                )
            )
        return specs, needs_retry

    def prepare_save(
        self,
        request: RequestInfo,
        block_hashes: Sequence[BlockHash],
        resolve_blocks: Callable[[], GPUBlocks],
        num_computed_tokens: int,
    ) -> list[JobSpec]:
        specs, _ = self._offer_saves(
            request,
            block_hashes,
            resolve_blocks,
            num_computed_tokens,
            drain=False,
        )
        return specs

    def on_request_finished(
        self,
        request: RequestInfo,
        block_hashes: Sequence[BlockHash],
        resolve_blocks: Callable[[], GPUBlocks],
        num_computed_tokens: int,
    ) -> tuple[bool, list[JobSpec]]:
        req_id = request.request_id
        self.cancel_load_plan(req_id)
        specs, needs_retry = self._offer_saves(
            request,
            block_hashes,
            resolve_blocks,
            num_computed_tokens,
            drain=True,
        )
        # Hold only if an in-flight transfer (including any just created) can
        # still free CPU space for a retry; otherwise release immediately.
        if needs_retry and (specs or self._in_flight):
            self._held.add(req_id)
            self._drain_declines[req_id] = 0
            return True, specs
        self._finalize_request(request)
        return False, specs

    def _finalize_request(self, request: RequestInfo) -> None:
        req_id = request.request_id
        self._next_chunk_idx.pop(req_id, None)
        self._next_save_token.pop(req_id, None)
        self._max_offload_tokens.pop(req_id, None)
        self._drain_declines.pop(req_id, None)
        self._held.discard(req_id)
        ctx = _make_req_context(request)
        with self._manager.lock:
            self._manager.on_request_finished(ctx)

    def has_held_requests(self) -> bool:
        return bool(self._held)

    def take_released_requests(self) -> set[str]:
        if not self._released:
            return _EMPTY_SET
        released, self._released = self._released, set()
        return released

    def retry_held_saves(
        self,
        resolve_request: Callable[
            [str],
            tuple[RequestInfo, Sequence[BlockHash], Callable[[], GPUBlocks]] | None,
        ],
    ) -> list[JobSpec]:
        if not self._held or not self._retry_drains:
            return _EMPTY_SPECS
        self._retry_drains = False
        specs: list[JobSpec] = []
        for req_id in list(self._held):
            resolved = resolve_request(req_id)
            if resolved is None:
                self._held.discard(req_id)
                self._drain_declines.pop(req_id, None)
                self._next_chunk_idx.pop(req_id, None)
                self._next_save_token.pop(req_id, None)
                self._max_offload_tokens.pop(req_id, None)
                self._released.add(req_id)
                continue
            info, hashes, resolve_blocks = resolved
            req_specs, needs_retry = self._offer_saves(
                info,
                hashes,
                resolve_blocks,
                info.num_computed_tokens,
                drain=True,
            )
            specs.extend(req_specs)
            if not needs_retry:
                self._finalize_request(info)
                self._released.add(req_id)
            elif not req_specs:
                declines = self._drain_declines.get(req_id, 0) + 1
                if not self._in_flight or declines >= _MAX_DRAIN_DECLINES:
                    # Nothing in flight can restore CPU capacity, or the retry
                    # cap was reached: stop holding this request's GPU blocks.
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
            op = self._in_flight.pop(done.job.connector_end.metadata, None)
            if op is None:
                continue
            if op.trigger is None and self._chunks_being_loaded is not None:
                for key in op.keys:
                    count = self._chunks_being_loaded.get(key, 0)
                    if count <= 1:
                        self._chunks_being_loaded.pop(key, None)
                    else:
                        self._chunks_being_loaded[key] = count - 1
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
        if result.stats is not None:
            if self._stats is None:
                self._stats = result.stats
            else:
                self._stats.aggregate(result.stats)

    def on_schedule_end(self) -> None:
        with self._manager.lock:
            self._manager.on_schedule_end(_EMPTY_SCHEDULE_END_CONTEXT)

    def reset_cache(self) -> bool:
        if self._in_flight or self._held:
            return False
        with self._manager.lock:
            self._manager.reset_cache()
        self._pending_loads.clear()
        if self._chunks_being_loaded is not None:
            self._chunks_being_loaded.clear()
        self._next_chunk_idx.clear()
        self._next_save_token.clear()
        self._max_offload_tokens.clear()
        self._drain_declines.clear()
        self._released.clear()
        self._retry_drains = False
        return True

    def get_stats(self) -> "KVConnectorStats | None":
        stats, self._stats = self._stats, None
        return stats

    def shutdown(self) -> None:
        self._manager.shutdown()


# Loaded by name from the V2 connector registry.
class OffloadingConnectorWorker(KVConnectorWorker):  # unref: ignore[unused-class]
    """Native V2 worker half of OffloadingConnector (CPU tier)."""

    def __init__(
        self,
        name: str,
        rank: int,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        kv_caches: "KVCacheViews",
        complete: Callable[[Sequence[JobResult]], None],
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
        if isinstance(self._worker, CPUOffloadingWorker):
            # V2's connector thread already enforces `after_step` GPU ordering
            # and runs on its own dummy stream; waiting on `current_stream()`
            # would create and destroy a redundant CUDA event per transfer.
            self._worker.disable_compute_stream_wait()
        self._worker.start_deferred_setup()
        self._free_events: list[torch.Event] = []
        # Transfers of one direction run in order: a waiter per direction asks
        # for a poll as each completes and forwards any CUDA error to runtime.
        self._waiters = {
            is_load: EventWaiter(
                "KVOffloadCompletions", self._on_copy_done, self.on_error
            )
            for is_load in (True, False)
        }

    def _on_copy_done(self, event: torch.Event, value: None) -> None:
        self._free_events.append(event)
        self.request_poll()

    def _to_gpu_spec(self, gpu_blocks: GPUBlocks) -> GPULoadStoreSpec:
        """Normalize incoming `GroupBlocks` by `group_id` into the worker's
        exact registered group order, filling omitted groups as empty and
        rejecting unknown or duplicate group IDs."""
        groups = gpu_blocks.groups
        if (
            len(self._group_ids) == 1
            and len(groups) == 1
            and groups[0].group_id == self._group_ids[0]
        ):
            g = groups[0]
            return GPULoadStoreSpec(
                g.block_ids,
                group_sizes=[len(g.block_ids)],
                block_indices=[g.first_block],
            )
        ordered: list[GroupBlocks | None] = [None] * len(self._group_ids)
        for g in groups:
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

    def _record_completion(self, job_id: int, is_load: bool) -> None:
        pooled = (
            self._free_events.pop() if self._free_events else torch.Event(blocking=True)
        )
        event = self._worker.completion_event(job_id, pooled)
        assert event is not None, (
            "V2 OffloadingConnectorWorker requires completion_event()"
        )
        self._waiters[is_load].put(event, None)

    def submit(self, jobs: Sequence[TransferJob]) -> None:
        results: list[JobResult] = []
        last_store_job_id: int | None = None
        for job in jobs:
            if not job.is_load and not self._is_store_writer:
                results.append(JobResult(job.job_id, True))
                continue
            gpu_spec = self._to_gpu_spec(job.gpu_blocks)
            cpu_spec = CPULoadStoreSpec(
                _decode_cpu_end(job.connector_end.metadata).chunk_ids
            )
            device_ptrs = resolve_device_pointers(gpu_spec, self._kv_caches)
            if job.is_load:
                submitted = self._worker.submit_load(job.job_id, cpu_spec, device_ptrs)
            else:
                submitted = self._worker.submit_store(job.job_id, device_ptrs, cpu_spec)
            if submitted:
                if job.is_load:
                    self._record_completion(job.job_id, is_load=True)
                else:
                    # Stores execute in strict FIFO order on one handler; one
                    # completion event on the last store drains the whole batch.
                    last_store_job_id = job.job_id
            else:
                results.append(JobResult(job.job_id, False))
        if last_store_job_id is not None:
            self._record_completion(last_store_job_id, is_load=False)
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
        stopped = [waiter.close() for waiter in self._waiters.values()]
        if not all(stopped):
            raise RuntimeError(
                "KV offload completion waiter thread did not stop before shutdown"
            )
        self._worker.shutdown()
