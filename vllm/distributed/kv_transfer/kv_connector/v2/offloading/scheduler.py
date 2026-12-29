# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native V2 scheduler half of OffloadingConnector (CPU tier, `on_compute`)."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import lcm
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.utils import (
    get_max_load_tokens,
    get_max_offload_tokens,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v2.base import (
    FinishedJob,
    JobSpec,
    KVStoreConnector,
    LookupOutcome,
    RequestInfo,
)
from vllm.distributed.kv_transfer.kv_connector.v2.messages import (
    ConnectorEnd,
    GPUBlocks,
    GroupBlocks,
)
from vllm.distributed.kv_transfer.kv_connector.v2.offloading.config import (
    CPUEnd,
    create_validated_cpu_spec,
    decode_cpu_end,
    encode_cpu_end,
)
from vllm.v1.core.kv_cache_utils import BlockHash, resolve_kv_cache_block_sizes
from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    LookupResult,
    OffloadKey,
    ReqContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.metrics.cache_hit_source import CacheHitSource

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
    from vllm.v1.kv_cache_interface import KVCacheConfig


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
    positions: tuple[int, ...]
    ctx: ReqContext
    trigger: StoreTrigger | None


@dataclass(slots=True)
class _LoadPlan:
    end_tokens: int
    num_preemptions: int
    keys: list[OffloadKey]
    positions: list[int]
    ctx: ReqContext


def _make_req_context(request: RequestInfo) -> ReqContext:
    return ReqContext(
        req_id=request.request_id,
        kv_transfer_params=request.kv_transfer_params,
        kv_hints=request.kv_hints,
        session_id=request.session_id,
        num_computed_tokens=request.num_computed_tokens,
        num_in_flight_tokens=request.num_in_flight_tokens,
        num_prompt_tokens=request.num_prompt_tokens,
        num_tokens=request.num_tokens,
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
        self._spec = create_validated_cpu_spec(vllm_config, kv_cache_config)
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
        self._in_flight: dict[int, _PendingOp] = {}
        self._pending_loads: dict[str, _LoadPlan] = {}
        # When GPU prefix caching is enabled, count in-flight CPU->GPU loads
        # per chunk key so concurrent requests sharing a prefix wait and reuse
        # the loaded GPU blocks instead of duplicating the copy and memory.
        self._chunks_being_loaded: Counter[OffloadKey] | None = (
            Counter() if vllm_config.cache_config.enable_prefix_caching else None
        )
        # req_id -> (num_preemptions, next chunk index to offer per group).
        # Tracking `num_preemptions` resets save cursors on preemption even
        # when lookup() is skipped (e.g. skip_reading_external_kv=True).
        self._save_cursors: dict[str, tuple[int, list[int]]] = {}
        # req_id -> (num_reported_hashes, last_reported_hash) for on_request_keys().
        self._reported_hashes: dict[str, tuple[int, BlockHash]] = {}
        self._stats: OffloadingConnectorStats | None = None

    def _alloc_op_id(self) -> int:
        self._next_op_id += 1
        return self._next_op_id

    def _report_request_keys(
        self,
        request: RequestInfo,
        block_hashes: Sequence[BlockHash],
        ctx: ReqContext,
    ) -> None:
        """Report newly completed chunk keys under `self._manager.lock`."""
        stop = len(block_hashes)
        if stop == 0:
            return
        prev = self._reported_hashes.get(request.request_id)
        if (
            prev is not None
            and prev[0] <= stop
            and block_hashes[prev[0] - 1] == prev[1]
        ):
            start = prev[0]
        else:
            start = 0
        if start >= stop:
            return
        self._reported_hashes[request.request_id] = (stop, block_hashes[stop - 1])
        for g in self._groups:
            first = start // g.hashes_per_chunk
            last = stop // g.hashes_per_chunk
            if first < last:
                keys = [_chunk_key(g, block_hashes, idx) for idx in range(first, last)]
                stride = g.tokens_per_chunk
                positions = range((first + 1) * stride, (last + 1) * stride, stride)
                self._manager.on_request_keys(keys, positions, ctx)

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
                group_keys = [
                    _chunk_key(g, block_hashes, chunk_idx)
                    for chunk_idx in range(start_chunk, end_chunk)
                ]
                results = self._manager.lookup(group_keys, ctx)
                assert len(results) == len(group_keys)
                hits: list[tuple[OffloadKey, int]] = []
                for offset, (key, res) in enumerate(zip(group_keys, results)):
                    if res is not LookupResult.HIT:
                        break
                    hits.append((key, (start_chunk + offset + 1) * g.tokens_per_chunk))
                hit_end_chunk = start_chunk + len(hits)
                full_limit = min(
                    full_limit,
                    (hit_end_chunk * g.tokens_per_chunk // self._hit_alignment)
                    * self._hit_alignment,
                )
                if full_limit <= local_hit_tokens:
                    return None
                group_hits.append(hits)

            keys: list[OffloadKey] = []
            positions: list[int] = []
            for hits in group_hits:
                for key, pos in hits:
                    if pos > full_limit:
                        break
                    keys.append(key)
                    positions.append(pos)
            if not keys:
                return None
            if self._chunks_being_loaded and any(
                key in self._chunks_being_loaded for key in keys
            ):
                return LookupOutcome(num_matched_tokens=None)

            self._report_request_keys(request, block_hashes, ctx)
            committed = self._manager.commit_hits(keys, positions, ctx)
            if committed is None or not committed.readable:
                if committed is not None:
                    self._manager.commit_hits((), (), ctx)
                return None

            matched = full_limit - local_hit_tokens
            hit_sources = {CacheHitSource.HOST: matched}
            self._pending_loads[request.request_id] = _LoadPlan(
                end_tokens=full_limit,
                num_preemptions=request.num_preemptions,
                keys=keys,
                positions=positions,
                ctx=ctx,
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
                self._manager.commit_hits((), (), plan.ctx)

    def prepare_load(
        self,
        request_id: str,
        gpu_blocks: GPUBlocks,
        num_local_tokens: int,
        num_external_tokens: int,
    ) -> list[JobSpec]:
        plan = self._pending_loads.pop(request_id, None)
        if plan is None:
            return []
        if num_external_tokens <= 0:
            with self._manager.lock:
                self._manager.commit_hits((), (), plan.ctx)
            return []

        target_end = num_local_tokens + num_external_tokens
        trimmed = False
        if target_end < plan.end_tokens:
            kept = [
                (k, pos)
                for k, pos in zip(plan.keys, plan.positions, strict=True)
                if pos <= target_end
            ]
            if not kept or max(pos for _, pos in kept) != target_end:
                with self._manager.lock:
                    self._manager.commit_hits((), (), plan.ctx)
                raise ValueError(
                    f"V2 OffloadingStoreConnector load for request {request_id} "
                    f"trimmed to unaligned end token {target_end} "
                    f"(plan end {plan.end_tokens})"
                )
            keys = [k for k, _ in kept]
            positions = [pos for _, pos in kept]
            trimmed = True
        else:
            keys = plan.keys
            positions = plan.positions
            if not keys:
                with self._manager.lock:
                    self._manager.commit_hits((), (), plan.ctx)
                return []

        # Advance the save cursor past confirmed offload hits only when there is
        # no local GPU prefix before them: lookup() starts at num_local_tokens
        # and cannot certify that earlier local prefix chunks are still in CPU.
        if num_local_tokens == 0:
            self._save_cursors[request_id] = (
                plan.num_preemptions,
                [target_end // g.tokens_per_chunk for g in self._groups],
            )
        else:
            self._save_cursors.pop(request_id, None)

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
            if trimmed:
                committed = self._manager.commit_hits(keys, positions, plan.ctx)
                if committed is None or not committed.readable:
                    self._manager.commit_hits((), (), plan.ctx)
                    return []
            cpu_spec = self._manager.prepare_load(keys, positions, plan.ctx)
        assert isinstance(cpu_spec, CPULoadStoreSpec)

        op_id = self._alloc_op_id()
        self._in_flight[op_id] = _PendingOp(
            keys=tuple(keys), positions=tuple(positions), ctx=plan.ctx, trigger=None
        )
        if self._chunks_being_loaded is not None:
            self._chunks_being_loaded.update(keys)
        return [
            JobSpec(
                connector=self.name,
                request_id=request_id,
                src=ConnectorEnd(
                    encode_cpu_end(CPUEnd(op_id, cpu_spec.block_ids.tolist()))
                ),
                dst=GPUBlocks(selected_groups),
            )
        ]

    def _offer_saves(
        self,
        request: RequestInfo,
        block_hashes: Sequence[BlockHash],
        resolve_blocks: Callable[[], GPUBlocks],
        *,
        drain: bool,
    ) -> list[JobSpec]:
        """Offer computed chunks to `CPUOffloadingManager` and return save jobs."""
        if not self._access_mode.can_write:
            return []

        req_id = request.request_id
        limit = min(
            request.num_computed_tokens,
            request.num_tokens,
            len(block_hashes) * self._tokens_per_hash,
        )
        if self._offload_prompt_only:
            limit = min(limit, request.num_prompt_tokens)
        max_offload_tokens = get_max_offload_tokens(request.kv_transfer_params)
        if max_offload_tokens is not None:
            limit = min(limit, max_offload_tokens)

        cursor = self._save_cursors.get(req_id)
        if cursor is None or cursor[0] != request.num_preemptions:
            next_idxs = [0] * len(self._groups)
            self._save_cursors[req_id] = (request.num_preemptions, next_idxs)
        else:
            next_idxs = cursor[1]
        # Fast path before resolving block IDs: skip decode steps with no new
        # eligible chunk without copying the request's block table.
        if not any(
            limit // g.tokens_per_chunk > next_idxs[g_pos]
            for g_pos, g in enumerate(self._groups)
        ):
            return []

        gpu_blocks = resolve_blocks()
        blocks_by_gid = {g.group_id: g for g in gpu_blocks.groups}

        candidates: list[OffloadKey] = []
        candidate_positions: list[int] = []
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
                pos = (chunk_idx + 1) * g.tokens_per_chunk
                candidates.append(key)
                candidate_positions.append(pos)
                key_positions[key] = pos
                key_meta[key] = (g_pos, chunk_idx, chunk_bids)
                offered_ends[g_pos] = chunk_idx + 1

        if not candidates:
            return []

        ctx = _make_req_context(request)
        with self._manager.lock:
            self._report_request_keys(request, block_hashes, ctx)
            out = self._manager.prepare_store(
                candidates,
                candidate_positions,
                ctx,
                trigger=StoreTrigger.ON_COMPUTE,
                drain=drain,
            )

        if out is None:
            return []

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

        if not out.keys_to_store:
            return []

        assert isinstance(out.store_spec, CPULoadStoreSpec)
        cpu_chunk_ids = out.store_spec.block_ids.tolist()
        assert len(cpu_chunk_ids) == len(out.keys_to_store)

        # Group accepted keys into contiguous runs per group so GroupBlocks'
        # logical-contiguity invariant holds even on partial acceptance.
        runs_by_group: list[
            list[tuple[int, list[int], list[int], list[OffloadKey]]]
        ] = [[] for _ in self._groups]
        for key, cpu_id in zip(out.keys_to_store, cpu_chunk_ids):
            g_pos, c_idx, bids = key_meta[key]
            g = self._groups[g_pos]
            first_blk = c_idx * g.blocks_per_chunk
            group_runs = runs_by_group[g_pos]
            if group_runs and group_runs[-1][0] + len(group_runs[-1][1]) == first_blk:
                group_runs[-1][1].extend(bids)
                group_runs[-1][2].append(cpu_id)
                group_runs[-1][3].append(key)
            else:
                group_runs.append((first_blk, list(bids), [cpu_id], [key]))

        max_runs = max((len(r) for r in runs_by_group), default=0)
        specs: list[JobSpec] = []
        for run_idx in range(max_runs):
            job_groups: list[GroupBlocks] = []
            job_cpu_ids: list[int] = []
            job_keys: list[OffloadKey] = []
            for g_pos, g in enumerate(self._groups):
                group_runs = runs_by_group[g_pos]
                if run_idx < len(group_runs):
                    first_blk, bids, cids, keys = group_runs[run_idx]
                    job_groups.append(GroupBlocks(g.group_id, first_blk, bids))
                    job_cpu_ids.extend(cids)
                    job_keys.extend(keys)
                else:
                    job_groups.append(GroupBlocks(g.group_id, 0, []))
            op_id = self._alloc_op_id()
            self._in_flight[op_id] = _PendingOp(
                keys=tuple(job_keys),
                positions=tuple(key_positions[k] for k in job_keys),
                ctx=ctx,
                trigger=StoreTrigger.ON_COMPUTE,
            )
            specs.append(
                JobSpec(
                    connector=self.name,
                    request_id=req_id,
                    src=GPUBlocks(job_groups),
                    dst=ConnectorEnd(encode_cpu_end(CPUEnd(op_id, job_cpu_ids))),
                )
            )
        return specs

    def prepare_save(
        self,
        request: RequestInfo,
        block_hashes: Sequence[BlockHash],
        resolve_blocks: Callable[[], GPUBlocks],
    ) -> list[JobSpec]:
        return self._offer_saves(
            request,
            block_hashes,
            resolve_blocks,
            drain=False,
        )

    def on_request_finished(
        self,
        request: RequestInfo,
        block_hashes: Sequence[BlockHash],
        resolve_blocks: Callable[[], GPUBlocks],
    ) -> list[JobSpec]:
        req_id = request.request_id
        self.cancel_load_plan(req_id)
        specs = self._offer_saves(
            request,
            block_hashes,
            resolve_blocks,
            drain=True,
        )
        self._save_cursors.pop(req_id, None)
        ctx = _make_req_context(request)
        with self._manager.lock:
            self._report_request_keys(request, block_hashes, ctx)
            self._reported_hashes.pop(req_id, None)
            self._manager.on_request_finished(ctx)
        return specs

    def on_transfers_done(self, finished: Sequence[FinishedJob]) -> None:
        transfers: list[CompletedTransfer] = []
        for done in finished:
            end = decode_cpu_end(done.job.connector_end.metadata)
            op = self._in_flight.pop(end.op_id, None)
            if op is None:
                continue
            if op.trigger is None:
                if not done.ok and done.job.request_id is not None:
                    # Failed load may recompute without another lookup; reset
                    # the cursor advanced optimistically in prepare_load().
                    self._save_cursors.pop(done.job.request_id, None)
                if self._chunks_being_loaded is not None:
                    for key in op.keys:
                        count = self._chunks_being_loaded.get(key, 0)
                        if count <= 1:
                            self._chunks_being_loaded.pop(key, None)
                        else:
                            self._chunks_being_loaded[key] = count - 1
            transfers.append(
                CompletedTransfer(
                    keys=op.keys,
                    positions=op.positions,
                    req_context=op.ctx,
                    trigger=op.trigger,
                    success=done.ok,
                    fatal=False,
                )
            )
        if not transfers:
            return
        with self._manager.lock:
            result = self._manager.on_step_end(StepEndContext(transfers=transfers))
        if result.stats is not None:
            if self._stats is None:
                self._stats = OffloadingConnectorStats(data=result.stats.data)
            else:
                self._stats.aggregate(result.stats)

    def reset_cache(self) -> bool:
        if self._in_flight:
            return False
        with self._manager.lock:
            self._manager.reset_cache()
        self._pending_loads.clear()
        if self._chunks_being_loaded is not None:
            self._chunks_being_loaded.clear()
        self._save_cursors.clear()
        self._reported_hashes.clear()
        return True

    def get_stats(self) -> "KVConnectorStats | None":
        stats, self._stats = self._stats, None
        return stats

    def shutdown(self) -> None:
        self._manager.shutdown()
