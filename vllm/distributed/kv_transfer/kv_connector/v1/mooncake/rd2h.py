# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RD2H: remote device-to-host KV transfer for MooncakeConnector.

Stage 1 pulls missing full blocks from a prefiller GPU straight into the host
DRAM pool managed by `vllm.v1.kv_offload` (`CPUOffloadingSpec`). Stage 2 loads
those blocks asynchronously from host DRAM into decode GPU blocks via H2D DMA.
Completed blocks stay warm in host DRAM for prefix reuse and preemption reloads
with zero extra GPU-to-host copy.
"""

import math
import secrets
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineId,
    TransferTopology,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import (
    MooncakeRD2HMetadata,
    PullReqMeta,
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.protocol import (
    PROTOCOL_VERSION_RD2H,
    MooncakeXferMetadata,
    MooncakeXferResponse,
    TransferRegion,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.backend import (
    MemoryRegion,
    TransferBackend,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
    get_offloading_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    build_canonical_kv_caches,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import round_down
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SinkFullAttentionManager,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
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
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

if TYPE_CHECKING:
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)

_FULL_RETENTION_MANAGERS = (FullAttentionManager, SinkFullAttentionManager)


@dataclass(frozen=True, slots=True)
class RD2HHostLayout:
    """Registered host KV layout sent on stage-1 RD2H Mooncake pulls."""

    layout_id: int
    regions: list[TransferRegion]
    rd2h_block_sizes: list[int] = field(default_factory=list)
    expected_layers: frozenset[str] = field(default_factory=frozenset)


def select_rd2h_source_blocks(
    local_blocks: list[list[int]],
    host_chunks: list[list[int]],
    src_indices: list[list[int]] | None,
) -> list[list[int]]:
    """Select the exact producer blocks for the missing host chunks."""
    if src_indices is None:
        raise ValueError("RD2H pull missing req_src_block_indices")
    if not len(local_blocks) == len(src_indices) == len(host_chunks):
        raise ValueError("RD2H KV group count mismatch")
    remapped = []
    for blocks, indices, chunks in zip(local_blocks, src_indices, host_chunks):
        if len(indices) != len(chunks):
            raise ValueError("RD2H source index and host chunk count mismatch")
        if any(chunk < 0 for chunk in chunks):
            raise ValueError("RD2H host chunk id out of range")
        if any(not 0 <= idx < len(blocks) for idx in indices):
            raise ValueError("RD2H source block index out of range")
        selected = [blocks[idx] for idx in indices]
        if NULL_BLOCK_ID in selected:
            raise ValueError("RD2H cannot address a skipped producer block")
        remapped.append(selected)
    return remapped


def _reject_split_blocks(splits: Sequence[int]) -> None:
    if any(ratio != 1 for ratio in splits):
        raise ValueError(
            "Mooncake RD2H does not support logical blocks split into "
            f"kernel blocks (ratios={list(splits)})."
        )


def _reject_context_parallel(parallel: Any) -> None:
    if (
        parallel.decode_context_parallel_size > 1
        or parallel.prefill_context_parallel_size > 1
    ):
        raise ValueError(
            "Mooncake RD2H does not support decode or prefill context parallelism "
            f"(dcp={parallel.decode_context_parallel_size}, "
            f"pcp={parallel.prefill_context_parallel_size})."
        )


def validate_rd2h_push_layout(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    splits: Sequence[int],
    meta: MooncakeXferMetadata,
) -> None:
    """Validate producer-side invariants once when caching an RD2H peer layout."""
    _reject_split_blocks(splits)
    _reject_context_parallel(vllm_config.parallel_config)
    # Host chunk zero is data, not a Mamba placeholder; every transfer group
    # must retain full prefix blocks without skipping or windowing.
    if kv_cache_config.has_mamba_layers or not all(
        g.manager_cls in _FULL_RETENTION_MANAGERS
        for g in kv_cache_config.transfer_groups
    ):
        raise ValueError("RD2H requires full-retention KV groups")
    local_block_sizes = [g.block_size for g in kv_cache_config.transfer_groups]
    if meta.rd2h_block_sizes != local_block_sizes:
        raise ValueError(
            "RD2H block size mismatch between producer "
            f"{local_block_sizes} and consumer {meta.rd2h_block_sizes}"
        )


def build_rd2h_spec(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> CPUOffloadingSpec | None:
    """Validate RD2H config and build its host pool spec, or None when off."""
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None or kv_transfer_config.kv_role not in (
        "kv_consumer",
        "kv_both",
    ):
        return None
    extra_config = kv_transfer_config.kv_connector_extra_config
    raw = extra_config.get("rd2h")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise ValueError(
            "Mooncake RD2H expects 'rd2h' in kv_connector_extra_config to be a "
            "dict with at least 'cpu_bytes_to_use'."
        )

    cpu_bytes = raw.get("cpu_bytes_to_use")
    if isinstance(cpu_bytes, bool) or not isinstance(cpu_bytes, int) or cpu_bytes <= 0:
        raise ValueError(
            "Mooncake RD2H requires a positive integer 'cpu_bytes_to_use' in 'rd2h'."
        )
    bpc = raw.get("blocks_per_chunk", extra_config.get("blocks_per_chunk", 1))
    if isinstance(bpc, bool) or not isinstance(bpc, int) or bpc != 1:
        raise ValueError(
            f"Mooncake RD2H supports blocks_per_chunk=1 only, got {bpc!r}."
        )

    _reject_context_parallel(vllm_config.parallel_config)
    if extra_config.get("transfer_mode") == "layerwise":
        raise ValueError("Mooncake RD2H does not support transfer_mode='layerwise'.")
    if extra_config.get("canonical_layout") is True:
        raise ValueError("Mooncake RD2H does not support canonical_layout=True.")
    if kv_transfer_config.enable_kv_checksum:
        raise ValueError("Mooncake RD2H does not support enable_kv_checksum=True.")
    if kv_cache_config.hisparse_host_num_blocks is not None:
        raise ValueError("Mooncake RD2H does not support HiSparse host pools.")
    # Stage-1 pulls fail while requests are still in WAITING (before
    # WAITING_FOR_REMOTE_KVS), so without scheduler changes they can only
    # recover by local recompute.
    if kv_transfer_config.kv_load_failure_policy != "recompute":
        raise ValueError(
            "Mooncake RD2H requires kv_load_failure_policy='recompute'; a failed "
            "stage-1 RD2H pull cannot fail a request without scheduler changes."
        )
    if tuple(get_offloading_group_ids(kv_cache_config)) != tuple(
        kv_cache_config.transfer_group_ids
    ):
        raise ValueError(
            "Mooncake RD2H requires every KV transfer group to be prefix "
            f"cacheable; found transfer groups {kv_cache_config.transfer_group_ids}."
        )
    if not all(
        g.manager_cls in _FULL_RETENTION_MANAGERS
        for g in kv_cache_config.transfer_groups
    ):
        raise ValueError(
            "Mooncake RD2H requires full-retention transfer groups that do not "
            "skip or window blocks."
        )

    base = build_offloading_config(vllm_config, kv_cache_config)
    if base.cache.blocks_per_chunk != 1:
        raise ValueError(
            "Mooncake RD2H requires blocks_per_chunk=1; remove 'block_size' "
            "from kv_connector_extra_config."
        )
    spec = CPUOffloadingSpec(
        replace(
            base,
            # Namespace /dev/shm regions so RD2H never aliases an OffloadingConnector
            # sharing the same engine_id under MultiConnector.
            engine_id=f"{base.engine_id}_rd2h",
            enable_kv_cache_events=False,
            canonical_layout=False,
            extra_config={
                **base.extra_config,
                "spec_name": "CPUOffloadingSpec",
                "cpu_bytes_to_use": cpu_bytes,
                "eviction_policy": str(raw.get("eviction_policy", "lru")),
                "store_threshold": 0,
                "blocks_per_chunk": 1,
                "async_init": False,
            },
        )
    )
    if spec.replicated_layout and not spec.config.replicated_layout:
        raise ValueError(
            "Mooncake RD2H does not support mixed replicated and sharded KV groups."
        )
    if spec.num_chunks <= 0:
        raise ValueError(
            f"Mooncake RD2H cpu_bytes_to_use={int(cpu_bytes)} is too small to "
            f"allocate a single host chunk ({spec.kv_bytes_per_chunk} B)."
        )
    return spec


class _GroupInfo(NamedTuple):
    group_id: int
    tokens_per_block: int
    hashes_per_block: int


@dataclass(slots=True)
class _Job:
    req_id: str
    is_rd2h: bool
    keys: tuple[OffloadKey, ...]
    positions: tuple[int, ...]
    req_context: ReqContext
    pending_workers: int
    all_ok: bool = True
    any_fatal: bool = False


@dataclass(frozen=True, slots=True)
class _Stage2Plan:
    """Immutable stage-2 H2D load plan."""

    keys: tuple[OffloadKey, ...]
    counts: tuple[int, ...]
    hit_tokens: int
    start_tokens: int

    def resolve(
        self,
        num_external_tokens: int,
        groups: tuple[_GroupInfo, ...],
        tokens_per_aligned_block: int,
    ) -> tuple[list[OffloadKey], list[int]] | str:
        """Resolve allocated external tokens to aligned keys/counts, or error."""
        if num_external_tokens >= self.hit_tokens:
            return list(self.keys), list(self.counts)
        if num_external_tokens % tokens_per_aligned_block != 0:
            return (
                f"trimmed num_external_tokens={num_external_tokens} is not "
                "aligned to offload chunks"
            )
        trimmed_keys: list[OffloadKey] = []
        trimmed_counts: list[int] = []
        offset = 0
        for orig_count, group in zip(self.counts, groups):
            keep = min(orig_count, num_external_tokens // group.tokens_per_block)
            trimmed_keys.extend(self.keys[offset : offset + keep])
            trimmed_counts.append(keep)
            offset += orig_count
        if not trimmed_keys:
            return "no complete chunks remain after trimming"
        return trimmed_keys, trimmed_counts


@dataclass(slots=True)
class _ReqState:
    req: "Request"
    req_context: ReqContext
    positions: dict[OffloadKey, int]
    active_job: _Job | None = None
    # Sole owner of every host chunk pinned by this request (key -> host chunk ID).
    pins: dict[OffloadKey, int] = field(default_factory=dict)
    plan: _Stage2Plan | None = None
    load_failed: bool = False
    finished: bool = False


class MooncakeRD2HScheduler:
    """Scheduler-side RD2H state machine: pull to host, then load to GPU."""

    def __init__(
        self,
        spec: CPUOffloadingSpec,
        vllm_config: VllmConfig,
        *,
        get_remote_prefill_token_count: Callable[["Request"], int],
        release_remote_kv: Callable[["Request"], None],
        drop_kv_lease: Callable[[str], None],
    ):
        self.spec = spec
        manager = spec.get_manager(None)
        assert isinstance(manager, CPUOffloadingManager)
        self.manager = manager
        self.world_size = vllm_config.parallel_config.world_size
        self._get_remote_prefill_token_count = get_remote_prefill_token_count
        self._release_remote_kv = release_remote_kv
        self._drop_kv_lease = drop_kv_lease

        self._groups = tuple(
            _GroupInfo(
                g.group_id,
                g.tokens_per_block,
                g.tokens_per_block // spec.tokens_per_hash,
            )
            for g in spec.config.groups
        )
        self._tokens_per_aligned_block = math.lcm(
            *(g.tokens_per_block for g in self._groups)
        )
        self._states: dict[str, _ReqState] = {}
        self._jobs: dict[int, _Job] = {}
        self._pending = MooncakeRD2HMetadata()
        self._job_counter = 0

    @staticmethod
    def _positions_for(state: _ReqState, keys: Sequence[OffloadKey]) -> tuple[int, ...]:
        return tuple(state.positions[key] for key in keys)

    def _next_job_id(self) -> int:
        job_id = self._job_counter
        self._job_counter += 1
        return job_id

    def _chunk_key(
        self, state: _ReqState, group: _GroupInfo, block_idx: int
    ) -> OffloadKey:
        hash_idx = (block_idx + 1) * group.hashes_per_block - 1
        key = make_offload_key(state.req.block_hashes[hash_idx], group.group_id)
        state.positions[key] = (block_idx + 1) * group.tokens_per_block
        return key

    def _block_limit(
        self, request: "Request", group: _GroupInfo, max_tokens: int
    ) -> int:
        return min(
            len(request.block_hashes) // group.hashes_per_block,
            max_tokens // group.tokens_per_block,
        )

    def _pin_keys_locked(self, state: _ReqState, keys: Sequence[OffloadKey]) -> None:
        """Pin any unpinned keys and record their host chunk IDs in state.pins."""
        to_add = list(dict.fromkeys(k for k in keys if k not in state.pins))
        if not to_add:
            return
        spec = self.manager.prepare_load(
            to_add, self._positions_for(state, to_add), state.req_context
        )
        assert isinstance(spec, CPULoadStoreSpec)
        for key, chunk_id in zip(to_add, spec.block_ids, strict=True):
            state.pins[key] = int(chunk_id)

    def _sync_pins_locked(self, state: _ReqState, wanted: Sequence[OffloadKey]) -> None:
        """Acquire new pins before releasing old ones so chunks stay protected."""
        self._pin_keys_locked(state, wanted)
        wanted_set = set(wanted)
        to_drop = [k for k in state.pins if k not in wanted_set]
        if to_drop:
            self.manager.complete_load(to_drop, state.req_context)
            for key in to_drop:
                del state.pins[key]

    def _release_pins_locked(self, state: _ReqState) -> None:
        if state.pins:
            self.manager.complete_load(list(state.pins), state.req_context)
            state.pins.clear()

    def _reset_plan_locked(self, state: _ReqState) -> None:
        self._release_pins_locked(state)
        state.plan = None

    def _get_or_create_state(self, request: "Request") -> _ReqState | None:
        state = self._states.get(request.request_id)
        if state is not None:
            return state
        if not (request.kv_transfer_params or {}).get("do_remote_prefill"):
            return None
        req_context = ReqContext(
            req_id=request.request_id,
            kv_transfer_params=request.kv_transfer_params,
            kv_hints=request.kv_hints,
            session_id=request.session_id,
        )
        self.manager.on_new_request(req_context)
        state = _ReqState(req=request, req_context=req_context, positions={})
        self._states[request.request_id] = state
        return state

    def _drop_for_d2d(self, state: _ReqState) -> None:
        """Abandon RD2H ownership cleanly so Mooncake D2D handles the request."""
        self._reset_plan_locked(state)
        self.manager.on_request_finished(state.req_context)
        self._states.pop(state.req.request_id, None)

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool] | None:
        """Return None to fall through to Mooncake's direct D2D pull path."""
        with self.manager.lock:
            state = self._get_or_create_state(request)
            if state is None:
                return None
            if state.active_job is not None:
                return None, False

            params = request.kv_transfer_params or {}
            do_remote_prefill = bool(params.get("do_remote_prefill"))
            skip_external = getattr(request, "skip_reading_external_kv", False)
            misaligned = num_computed_tokens % self._tokens_per_aligned_block != 0
            if (
                skip_external
                or state.load_failed
                or (misaligned and not do_remote_prefill)
            ):
                self._reset_plan_locked(state)
                if do_remote_prefill:
                    self._release_remote_kv(request)
                return 0, False
            if misaligned and do_remote_prefill:
                self._drop_for_d2d(state)
                return None

            ready_prefix: list[list[OffloadKey]] | None = None
            if do_remote_prefill:
                stage1 = self._plan_stage1(state, num_computed_tokens)
                if not isinstance(stage1, list):
                    return stage1
                ready_prefix = stage1
            return self._plan_stage2(
                state,
                num_computed_tokens,
                do_remote_prefill,
                ready_prefix_by_group=ready_prefix,
            )

    def _stage1_target_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> int | None:
        """Return aligned remote token count for Stage 1, or None to fall back D2D."""
        params = request.kv_transfer_params or {}
        if not all(
            params.get(p)
            for p in ("remote_engine_id", "remote_bootstrap_addr", "transfer_id")
        ):
            return None
        remote_tokens = self._get_remote_prefill_token_count(request)
        # With only a partial block left, there is nothing to stage on host.
        # Keep the prefiller's KV instead of recomputing the suffix on D.
        if 0 < remote_tokens - num_computed_tokens < self._tokens_per_aligned_block:
            return None
        remote_full_tokens = round_down(
            min(
                self._block_limit(request, g, remote_tokens) * g.tokens_per_block
                for g in self._groups
            ),
            self._tokens_per_aligned_block,
        )
        # Requests larger than usable host capacity (excluding permanently
        # quarantined chunks) can never fit even after shared pending pulls
        # settle; fall back to D2D before waiting on HIT_PENDING.
        total_chunks = sum(
            remote_full_tokens // g.tokens_per_block for g in self._groups
        )
        if (
            remote_full_tokens > num_computed_tokens
            and total_chunks > self.manager.get_num_usable_chunks()
        ):
            return None
        return remote_full_tokens

    def _scan_stage1_chunks(
        self,
        state: _ReqState,
        num_computed_tokens: int,
        remote_full_tokens: int,
    ) -> (
        tuple[list[list[OffloadKey]], list[list[OffloadKey]], list[list[int]]]
        | Literal["pending", "d2d"]
    ):
        """Classify [0, start) GPU prefixes and [start, remote_end) remote suffix."""
        # Check all groups' [0, start) GPU-cached prefixes first so a GPU-only
        # prefix MISS falls back to D2D immediately even if an earlier block
        # is HIT_PENDING or remote_full_tokens <= num_computed_tokens.
        prefix_pending = False
        warm_by_group: list[list[OffloadKey]] = []
        for group in self._groups:
            start = num_computed_tokens // group.tokens_per_block
            group_warm: list[OffloadKey] = []
            for idx in range(start):
                key = self._chunk_key(state, group, idx)
                result = self.manager.lookup((key,), state.req_context)[0]
                if result is LookupResult.MISS:
                    return "d2d"
                if result is LookupResult.HIT_PENDING:
                    if remote_full_tokens <= num_computed_tokens:
                        return "d2d"
                    prefix_pending = True
                else:
                    group_warm.append(key)
            warm_by_group.append(group_warm)
        if prefix_pending:
            return "pending"
        if remote_full_tokens <= num_computed_tokens:
            return warm_by_group, [], []

        missing_by_group: list[list[OffloadKey]] = []
        src_indices_by_group: list[list[int]] = []
        for group, group_warm in zip(self._groups, warm_by_group):
            start = num_computed_tokens // group.tokens_per_block
            remote_end = remote_full_tokens // group.tokens_per_block
            group_missing: list[OffloadKey] = []
            group_src_indices: list[int] = []
            for idx in range(start, remote_end):
                key = self._chunk_key(state, group, idx)
                result = self.manager.lookup((key,), state.req_context)[0]
                if result is LookupResult.HIT_PENDING:
                    return "pending"
                if result is LookupResult.HIT:
                    group_warm.append(key)
                else:
                    group_missing.append(key)
                    group_src_indices.append(idx)
            missing_by_group.append(group_missing)
            src_indices_by_group.append(group_src_indices)
        return warm_by_group, missing_by_group, src_indices_by_group

    def _submit_stage1_pull(
        self,
        state: _ReqState,
        warm_by_group: list[list[OffloadKey]],
        missing_by_group: list[list[OffloadKey]],
        src_indices_by_group: list[list[int]],
    ) -> bool:
        """Pin warm hits, allocate host chunks, and queue the Stage-1 pull."""
        missing = [k for group_keys in missing_by_group for k in group_keys]
        # Pin warm hits BEFORE prepare_store so LRU/ARC cannot evict this
        # request's own warm chunks while allocating or pulling the holes.
        warm_hits = [k for group_keys in warm_by_group for k in group_keys]
        self._sync_pins_locked(state, warm_hits)
        prep = (
            self.manager.prepare_store(
                missing,
                self._positions_for(state, missing),
                state.req_context,
                trigger=StoreTrigger.ON_COMPUTE,
            )
            if len(missing) <= self.manager.get_num_available_chunks()
            else None
        )
        if (
            prep is None
            or prep.keys_to_retry
            or len(prep.keys_to_store) != len(missing)
        ):
            if prep is not None and prep.keys_to_store:
                self.manager.complete_store(
                    prep.keys_to_store,
                    self._positions_for(state, prep.keys_to_store),
                    state.req_context,
                    trigger=StoreTrigger.ON_COMPUTE,
                    success=False,
                )
            return False

        assert isinstance(prep.store_spec, CPULoadStoreSpec)
        chunk_ids = [int(cid) for cid in prep.store_spec.block_ids]
        host_block_ids: list[list[int]] = []
        offset = 0
        for group_keys in missing_by_group:
            host_block_ids.append(chunk_ids[offset : offset + len(group_keys)])
            offset += len(group_keys)

        request = state.req
        params = request.kv_transfer_params
        assert params is not None
        job_id = self._next_job_id()
        job = _Job(
            req_id=request.request_id,
            is_rd2h=True,
            keys=tuple(missing),
            positions=self._positions_for(state, missing),
            req_context=state.req_context,
            pending_workers=self.world_size,
        )
        self._jobs[job_id] = job
        state.active_job = job
        params["do_remote_prefill"] = False
        remote_engine_id = params["remote_engine_id"]
        self._pending.pulls.setdefault(remote_engine_id, {})[request.request_id] = (
            PullReqMeta(
                d_req_id=request.request_id,
                transfer_id=params["transfer_id"],
                local_block_ids=host_block_ids,
                remote_engine_id=remote_engine_id,
                remote_bootstrap_addr=params["remote_bootstrap_addr"],
                rd2h_job_id=job_id,
                src_block_indices=src_indices_by_group,
            )
        )
        return True

    def _plan_stage1(
        self, state: _ReqState, num_computed_tokens: int
    ) -> list[list[OffloadKey]] | tuple[int | None, bool] | None:
        """Scan [start, remote_end) without stopping at MISS; pull exact holes."""
        remote_full_tokens = self._stage1_target_tokens(state.req, num_computed_tokens)
        if remote_full_tokens is None:
            self._drop_for_d2d(state)
            return None
        scan = self._scan_stage1_chunks(state, num_computed_tokens, remote_full_tokens)
        if scan == "d2d":
            self._drop_for_d2d(state)
            return None
        if scan == "pending":
            return None, False
        warm_by_group, missing_by_group, src_indices_by_group = scan
        if not any(missing_by_group):
            return warm_by_group
        if not self._submit_stage1_pull(
            state, warm_by_group, missing_by_group, src_indices_by_group
        ):
            self._drop_for_d2d(state)
            return None
        return None, False

    def _plan_stage2(
        self,
        state: _ReqState,
        num_computed_tokens: int,
        release_remote_after_pin: bool,
        *,
        ready_prefix_by_group: list[list[OffloadKey]] | None = None,
    ) -> tuple[int, bool]:
        """Plan a host->GPU prefix load and pin the planned chunks."""
        request = state.req
        prefix_keys: list[OffloadKey] = []
        hit_keys_by_group: list[list[OffloadKey]] = []
        for g_idx, group in enumerate(self._groups):
            start = num_computed_tokens // group.tokens_per_block
            limit = self._block_limit(request, group, request.num_tokens)
            group_hits: list[OffloadKey] = []
            scan_start = start
            ready = (
                ready_prefix_by_group[g_idx]
                if ready_prefix_by_group is not None
                else None
            )
            if ready is not None and len(ready) >= start:
                prefix_keys.extend(ready[:start])
                group_hits = ready[start:limit]
                scan_start = start + len(group_hits)
            elif start > 0:
                p_keys = [self._chunk_key(state, group, idx) for idx in range(start)]
                p_results = self.manager.lookup(p_keys, state.req_context)
                prefix_keys.extend(
                    k
                    for k, res in zip(p_keys, p_results, strict=True)
                    if res is LookupResult.HIT
                )
            if scan_start < limit:
                group_keys = [
                    self._chunk_key(state, group, idx)
                    for idx in range(scan_start, limit)
                ]
                results = self.manager.lookup(group_keys, state.req_context)
                for key, result in zip(group_keys, results, strict=True):
                    if result is LookupResult.HIT:
                        group_hits.append(key)
                    else:
                        break
            hit_keys_by_group.append(group_hits)

        hit_tokens = round_down(
            min(
                len(hits) * g.tokens_per_block
                for hits, g in zip(hit_keys_by_group, self._groups)
            ),
            self._tokens_per_aligned_block,
        )
        planned_keys: list[OffloadKey] = []
        planned_counts: list[int] = []
        for hits, group in zip(hit_keys_by_group, self._groups):
            count = hit_tokens // group.tokens_per_block
            planned_keys.extend(hits[:count])
            planned_counts.append(count)

        # Keep [0, start) warm prefix and planned chunks continuously pinned
        # until GPU allocation commits, reusing pins already held in state.pins.
        self._sync_pins_locked(state, prefix_keys + planned_keys)
        if release_remote_after_pin:
            self._release_remote_kv(request)

        if hit_tokens == 0:
            state.plan = None
            return 0, False

        state.plan = _Stage2Plan(
            keys=tuple(planned_keys),
            counts=tuple(planned_counts),
            hit_tokens=hit_tokens,
            start_tokens=num_computed_tokens,
        )
        return hit_tokens, True

    def update_state_after_alloc(
        self, request: "Request", blocks: Any, num_external_tokens: int
    ) -> bool:
        """Return True when RD2H exclusively owns this allocation."""
        state = self._states.get(request.request_id)
        if state is None:
            return False
        owns_exclusively = not bool(
            (request.kv_transfer_params or {}).get("do_remote_decode")
        )

        with self.manager.lock:
            plan = state.plan
            if plan is None or num_external_tokens <= 0:
                self._reset_plan_locked(state)
                return owns_exclusively

            resolved = plan.resolve(
                num_external_tokens, self._groups, self._tokens_per_aligned_block
            )
            if isinstance(resolved, str):
                self._fail_alloc_locked(state, resolved)
                return owns_exclusively
            planned_keys, planned_counts = resolved

            if any(
                result is not LookupResult.HIT
                for result in self.manager.lookup(planned_keys, state.req_context)
            ):
                self._fail_alloc_locked(state, "planned chunk is no longer resident")
                return owns_exclusively

            group_block_ids = blocks.get_block_ids(
                group_ids=[g.group_id for g in self._groups]
            )
            dst_block_ids: list[int] = []
            block_indices: list[int] = []
            for group_pos, group in enumerate(self._groups):
                start = plan.start_tokens // group.tokens_per_block
                count = planned_counts[group_pos]
                dst_block_ids.extend(group_block_ids[group_pos][start : start + count])
                block_indices.append(start)
            dst_spec = GPULoadStoreSpec(dst_block_ids, planned_counts, block_indices)

            # Commit pin transfer only after dst_spec construction succeeds so
            # an unexpected allocation error never leaks host pins.
            src_spec = CPULoadStoreSpec([state.pins.pop(k) for k in planned_keys])
            self._release_pins_locked(state)
            state.plan = None

        job_id = self._next_job_id()
        job = _Job(
            req_id=request.request_id,
            is_rd2h=False,
            keys=tuple(planned_keys),
            positions=self._positions_for(state, planned_keys),
            req_context=state.req_context,
            pending_workers=self.world_size,
        )
        self._jobs[job_id] = job
        state.active_job = job
        self._pending.h2d_jobs[job_id] = TransferJob(
            req_id=request.request_id,
            src_spec=src_spec,
            dst_spec=dst_spec,
            sync=False,
        )
        return owns_exclusively

    def _fail_alloc_locked(self, state: _ReqState, reason: str) -> None:
        self._reset_plan_locked(state)
        state.load_failed = True
        logger.warning(
            "Mooncake RD2H allocation failed for request %s (%s); "
            "falling back to local recompute.",
            state.req.request_id,
            reason,
        )
        self._pending.failed_loads.add(state.req.request_id)

    def request_finished(self, request: "Request") -> bool:
        """Return True when RD2H exclusively owns teardown."""
        state = self._states.get(request.request_id)
        if state is None:
            return False
        params = request.kv_transfer_params or {}
        with self.manager.lock:
            self._reset_plan_locked(state)
            if state.active_job is None and params.get("do_remote_prefill"):
                self._release_remote_kv(request)
            state.finished = True
            self._finalize_locked(state)
        return not bool(params.get("do_remote_decode"))

    def _finalize_locked(self, state: _ReqState) -> None:
        if not state.finished or state.active_job is not None:
            return
        self._reset_plan_locked(state)
        self.manager.on_request_finished(state.req_context)
        self._states.pop(state.req.request_id, None)

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        meta = connector_output.kv_connector_worker_meta
        if not isinstance(meta, OffloadingWorkerMetadata):
            return
        transfers: list[CompletedTransfer] = []
        settled: list[tuple[_Job, _ReqState | None]] = []
        with self.manager.lock:
            for job_id, count in meta.completed_jobs.items():
                job = self._jobs.get(job_id)
                if job is None:
                    continue
                job.pending_workers -= count
                if job_id in meta.failed_jobs:
                    job.all_ok = False
                if job_id in meta.fatal_jobs:
                    job.all_ok = False
                    job.any_fatal = True
                if job.pending_workers > 0:
                    continue
                del self._jobs[job_id]
                transfers.append(
                    CompletedTransfer(
                        keys=job.keys,
                        req_context=job.req_context,
                        trigger=StoreTrigger.ON_COMPUTE if job.is_rd2h else None,
                        success=job.all_ok,
                        fatal=job.is_rd2h and job.any_fatal,
                        positions=job.positions,
                    )
                )
                settled.append((job, self._states.get(job.req_id)))
            if transfers:
                self.manager.on_step_end(StepEndContext(transfers=transfers))
            for job, state in settled:
                self._finish_settled_locked(job, state)

    def _finish_settled_locked(self, job: _Job, state: _ReqState | None) -> None:
        if state is None:
            return
        state.active_job = None
        if job.is_rd2h:
            self._drop_kv_lease(job.req_id)
            if job.all_ok and not state.finished:
                # Pin only keys that survived on_step_end (chunks invalidated
                # while write-pending are removed on completion).
                results = self.manager.lookup(job.keys, state.req_context)
                ready = [
                    k
                    for k, result in zip(job.keys, results, strict=True)
                    if result is LookupResult.HIT
                ]
                self._pin_keys_locked(state, ready)
            else:
                self._release_pins_locked(state)
                if not job.all_ok:
                    logger.warning_once(
                        "Mooncake RD2H stage-1 pull failed for request %s; "
                        "recomputing locally. Ensure prefillers support RD2H "
                        "(protocol_version=2) and use matching block_size.",
                        job.req_id,
                    )
        elif not job.all_ok:
            state.load_failed = True
        self._finalize_locked(state)

    def build_metadata(self) -> MooncakeRD2HMetadata:
        meta, self._pending = self._pending, MooncakeRD2HMetadata()
        with self.manager.lock:
            self.manager.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
                )
            )
        return meta

    def has_pending_push_work(self) -> bool:
        return bool(self._jobs) or not self._pending.is_empty()

    def reset_cache(self) -> bool:
        if self.has_pending_push_work():
            return False
        with self.manager.lock:
            for state in self._states.values():
                state.pins.clear()
                state.plan = None
            self.manager.reset_cache()
        return True


@dataclass(slots=True)
class _PullCoverage:
    """Per-job producer coverage across PP layers and authoritative TP ranks."""

    producer_tp_size: int = 0
    tp_mismatch: bool = False
    layer_tp_ranks: dict[str, set[int]] = field(default_factory=dict)


class MooncakeRD2HWorker:
    """Worker-side RD2H data plane: host registration, pulls, and H2D loads."""

    def __init__(
        self,
        spec: CPUOffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        transfer_backend: TransferBackend,
        *,
        transfer_topo: TransferTopology,
        record_failed_recv: Callable[[], None] | None = None,
    ):
        self.spec = spec
        self._vllm_config = vllm_config
        self._kv_cache_config = kv_cache_config
        self._transfer_backend = transfer_backend
        self._transfer_topo = transfer_topo
        self._record_failed_recv = record_failed_recv
        self._offload_worker: CPUOffloadingWorker | None = None
        self._kv_caches: CanonicalKVCaches | None = None
        self._registered_host_regions: list[MemoryRegion] = []
        self._is_host_writer = True
        self.host_layout: RD2HHostLayout | None = None
        self.acked_layout_peers: set[str] = set()

        # _meta_lock synchronizes stage-1 completions from receiver_loop with
        # H2D completions and metadata reads on the worker thread.
        self._meta_lock = threading.Lock()
        self._meta = OffloadingWorkerMetadata()
        self._pull_coverage: dict[int, _PullCoverage] = {}
        self._active_h2d: dict[int, ReqId] = {}
        self._pending_results = KVConnectorTransferResults()

    def register_kv_caches(
        self,
        kv_caches: KVCacheViews,
        *,
        physical_blocks_per_logical_kv_block: Sequence[int] | int,
        gpu_regions: Mapping[str, TransferRegion],
    ) -> None:
        ratios = (
            (physical_blocks_per_logical_kv_block,)
            if isinstance(physical_blocks_per_logical_kv_block, int)
            else tuple(physical_blocks_per_logical_kv_block)
        )
        _reject_split_blocks(ratios)
        if self.host_layout is not None or self._offload_worker is not None:
            raise RuntimeError("Mooncake RD2H does not support replacing KV storage")

        selected_group_ids = get_offloading_group_ids(self._kv_cache_config)
        transfer_group_ids = tuple(self._kv_cache_config.transfer_group_ids)
        if set(selected_group_ids) != set(transfer_group_ids):
            raise ValueError(
                "Mooncake RD2H requires offloading and transfer groups to match."
            )
        memory = kv_caches.memory
        selected_layers = [
            layer_name
            for gid in selected_group_ids
            for layer_name in self._kv_cache_config.kv_cache_groups[gid].layer_names
        ]
        pages = {s for n in selected_layers for s in memory.layer_spans[n]}
        if len(memory.segments) == 1 and len(pages) > 1:
            raise ValueError(
                "Mooncake RD2H does not support packed KV layouts that collapse "
                "multiple layers into a single offload region."
            )
        seen_layers: set[str] = set()
        for layer_name in selected_layers:
            if layer_name in seen_layers or len(memory.layer_spans[layer_name]) != 1:
                raise ValueError(
                    "Mooncake RD2H requires a single contiguous span per layer "
                    f"({layer_name})."
                )
            seen_layers.add(layer_name)
            gpu_region = gpu_regions.get(layer_name)
            if gpu_region is None:
                raise ValueError(
                    f"Mooncake RD2H missing registered GPU region for {layer_name}."
                )
            if not gpu_region.contiguous:
                raise ValueError(
                    "Mooncake RD2H requires a single contiguous span per layer "
                    f"({layer_name})."
                )

        canonical_kv_caches = build_canonical_kv_caches(
            self._vllm_config,
            self._kv_cache_config,
            kv_caches,
            selected_group_ids,
        )
        layer_bindings: list[tuple[int, str, int]] = []
        for group_id, group_refs in zip(
            selected_group_ids, canonical_kv_caches.group_data_refs, strict=True
        ):
            layer_names = self._kv_cache_config.kv_cache_groups[group_id].layer_names
            if len(group_refs) != len(layer_names):
                raise ValueError(
                    "Mooncake RD2H requires a one-to-one mapping between layers "
                    f"and offload refs for group {group_id}."
                )
            group_index = transfer_group_ids.index(group_id)
            for layer_name, ref in zip(layer_names, group_refs, strict=True):
                layer_bindings.append((group_index, layer_name, ref.tensor_idx))

        offload_worker = self.spec.get_worker(canonical_kv_caches)
        assert isinstance(offload_worker, CPUOffloadingWorker)
        # Track the worker as soon as the spec creates it so shutdown() releases
        # its host pool even if subsequent validation or registration fails.
        self._offload_worker = offload_worker

        rows = offload_worker.cpu_rows
        host_regions: list[TransferRegion] = []
        for group_index, layer_name, tensor_idx in layer_bindings:
            row = rows[tensor_idx]
            gpu_region = gpu_regions[layer_name]
            if row.size != gpu_region.page_size:
                raise ValueError(
                    f"Mooncake RD2H host row size ({row.size}) does not match "
                    f"GPU page size ({gpu_region.page_size}) for {layer_name}."
                )

            # row_offset=0 keeps each host layer in its own row bucket so
            # coalescing never merges across layers or promotes partial rows.
            region = TransferRegion(
                layer_name=layer_name,
                base_addr=row.base,
                block_stride=row.stride,
                page_size=row.size,
                group_index=group_index,
                row_offset=0,
                span_offsets=(),
                views=gpu_region.views,
            )
            region.validate_views()
            host_regions.append(region)

        parallel = self.spec.config.parallel
        self._is_host_writer = not (
            self.spec.replicated_layout
            and parallel.rank % parallel.local_world_size != 0
        )
        if self._is_host_writer and not self._registered_host_regions:
            regions = [
                MemoryRegion(base_addr=r.base_addr, length=r.nbytes)
                for r in offload_worker.host_buffer_regions()
            ]
            self._transfer_backend.register_regions(regions)
            self._registered_host_regions = regions

        self._kv_caches = canonical_kv_caches
        self.acked_layout_peers.clear()
        self.host_layout = RD2HHostLayout(
            layout_id=secrets.randbits(63) | 1,
            regions=host_regions,
            rd2h_block_sizes=[
                g.block_size for g in self._kv_cache_config.transfer_groups
            ],
            expected_layers=frozenset(seen_layers),
        )

    def pull_req_blocks(
        self, pull_metas: dict[ReqId, PullReqMeta]
    ) -> dict[ReqId, tuple[str, list[list[int]]]]:
        """Build wire req_blocks for RD2H pulls (non-writers send empty lists)."""
        req_blocks: dict[ReqId, tuple[str, list[list[int]]]] = {}
        for req_id, pull_meta in pull_metas.items():
            block_ids = pull_meta.local_block_ids
            if not self._is_host_writer:
                block_ids = [[] for _ in block_ids]
            req_blocks[req_id] = (pull_meta.transfer_id, block_ids)
        return req_blocks

    def populate_pull_metadata(
        self,
        meta: MooncakeXferMetadata,
        pull_metas: dict[ReqId, PullReqMeta],
        *,
        include_layout: bool,
        requires_draft_context_kv: bool,
    ) -> MooncakeXferMetadata:
        """Attach RD2H host layout, protocol version, and source block indices."""
        assert self.host_layout is not None
        layout = self.host_layout
        req_src_block_indices: dict[ReqId, list[list[int]]] = {}
        for req_id, pull_meta in pull_metas.items():
            src_indices = pull_meta.src_block_indices
            if src_indices is not None:
                req_src_block_indices[req_id] = (
                    src_indices if self._is_host_writer else [[] for _ in src_indices]
                )
        meta.layout_id = layout.layout_id
        meta.protocol_version = PROTOCOL_VERSION_RD2H
        meta.req_src_block_indices = req_src_block_indices
        if include_layout:
            meta.requires_draft_context_kv = requires_draft_context_kv
            meta.regions = layout.regions
            meta.physical_blocks_per_group = [1] * len(layout.rd2h_block_sizes)
            meta.rd2h_block_sizes = layout.rd2h_block_sizes
        return meta

    def _expected_producer_tp(self, producer_tp_size: int) -> set[int] | None:
        if producer_tp_size <= 0:
            return None
        try:
            return set(self._transfer_topo.handshake_target_ranks(producer_tp_size))
        except (AssertionError, NotImplementedError, ValueError):
            return None

    def _coverage_complete(self, cov: _PullCoverage) -> bool:
        assert self.host_layout is not None
        if cov.tp_mismatch:
            return False
        expected_tp = self._expected_producer_tp(cov.producer_tp_size)
        if expected_tp is None:
            return False
        return all(
            expected_tp.issubset(cov.layer_tp_ranks.get(layer, ()))
            for layer in self.host_layout.expected_layers
        )

    def is_stale_producer_tp(self, response: MooncakeXferResponse) -> bool:
        """Whether `response` reports a producer TP rank incompatible with D."""
        if response.producer_tp_size <= 0:
            return False
        expected_tp = self._expected_producer_tp(response.producer_tp_size)
        return expected_tp is None or response.producer_tp_rank not in expected_tp

    def check_pull_coverage(
        self,
        response: MooncakeXferResponse,
        pull_metas: Mapping[ReqId, PullReqMeta],
    ) -> tuple[list[ReqId], set[EngineId]]:
        """Verify that producer stages and TP shards covered every host layer."""
        missing_reqs: list[ReqId] = []
        stale_engines: set[EngineId] = set()
        if response.err_reqs and self.is_stale_producer_tp(response):
            for req_id in response.err_reqs:
                pull = pull_metas.get(req_id)
                if pull is not None and pull.rd2h_job_id is not None:
                    stale_engines.add(pull.remote_engine_id)
        if not self._is_host_writer or self.host_layout is None:
            return [], stale_engines
        for req_id in response.ok_reqs or ():
            pull = pull_metas.get(req_id)
            if pull is None or pull.rd2h_job_id is None:
                continue
            cov = self._pull_coverage.setdefault(pull.rd2h_job_id, _PullCoverage())
            if response.producer_tp_size > 0:
                if (
                    cov.producer_tp_size > 0
                    and cov.producer_tp_size != response.producer_tp_size
                ):
                    cov.tp_mismatch = True
                else:
                    cov.producer_tp_size = response.producer_tp_size
            else:
                cov.tp_mismatch = True
            for layer in response.covered_layers:
                cov.layer_tp_ranks.setdefault(layer, set()).add(
                    response.producer_tp_rank
                )
            if (
                pull.pull_tasks_count == 1
                and not pull.failed
                and not self._coverage_complete(cov)
            ):
                missing_reqs.append(req_id)
                stale_engines.add(pull.remote_engine_id)
        return missing_reqs, stale_engines

    def on_pull_settled(self, job_id: int, ok: bool, *, fatal: bool = False) -> None:
        self._pull_coverage.pop(job_id, None)
        with self._meta_lock:
            self._meta.mark_completed(
                job_id,
                success=ok and not fatal,
                fatal=fatal and self._is_host_writer,
            )

    def _record_h2d_done(self, job_id: int, req_id: ReqId, *, ok: bool) -> None:
        with self._meta_lock:
            self._meta.mark_completed(job_id, success=ok)
        self._pending_results.finished_recving.add(req_id)
        if not ok:
            self._pending_results.failed_recving.add(req_id)
            if self._record_failed_recv is not None:
                self._record_failed_recv()

    def _submit_h2d(self, job_id: int, job: TransferJob) -> bool:
        assert self._offload_worker is not None and self._kv_caches is not None
        assert isinstance(job.dst_spec, GPULoadStoreSpec)
        device_ptrs = resolve_device_pointers(job.dst_spec, self._kv_caches)
        ok = self._offload_worker.submit_load(job_id, job.src_spec, device_ptrs)
        if ok:
            self._active_h2d[job_id] = job.req_id
        else:
            self._record_h2d_done(job_id, job.req_id, ok=False)
        return ok

    def _drain_finished_h2d(self) -> None:
        if self._offload_worker is None or not self._active_h2d:
            return
        for result in self._offload_worker.get_finished():
            req_id = self._active_h2d.pop(result.job_id, None)
            if req_id is not None:
                self._record_h2d_done(result.job_id, req_id, ok=result.success)

    def start_h2d_and_failures(self, meta: MooncakeRD2HMetadata) -> None:
        for req_id in meta.failed_loads:
            self._pending_results.finished_recving.add(req_id)
            self._pending_results.failed_recving.add(req_id)
            if self._record_failed_recv is not None:
                self._record_failed_recv()
        if not meta.h2d_jobs:
            return
        assert self._offload_worker is not None
        jobs = list(meta.h2d_jobs.items())
        submitted = 0
        try:
            for job_id, job in jobs:
                self._submit_h2d(job_id, job)
                submitted += 1
        except Exception:
            for job_id, job in jobs[submitted:]:
                self._record_h2d_done(job_id, job.req_id, ok=False)
            raise

    def collect_h2d_results(self, results: KVConnectorTransferResults) -> None:
        """Poll completed H2D loads and merge them into transfer results."""
        self._drain_finished_h2d()
        pending = self._pending_results
        self._pending_results = KVConnectorTransferResults()
        results.finished_recving |= pending.finished_recving
        results.failed_recving |= pending.failed_recving

    def build_connector_worker_meta(self) -> OffloadingWorkerMetadata | None:
        with self._meta_lock:
            if not self._meta.completed_jobs:
                return None
            meta, self._meta = self._meta, OffloadingWorkerMetadata()
            return meta

    def shutdown(self) -> None:
        self._active_h2d.clear()
        self._pending_results = KVConnectorTransferResults()
        if self._registered_host_regions:
            # Unregister before the host pool is unmapped.
            self._transfer_backend.unregister_regions(self._registered_host_regions)
            self._registered_host_regions = []
        self._kv_caches = None
        if self._offload_worker is not None:
            self._offload_worker.shutdown()
            self._offload_worker = None


__all__ = [
    "MooncakeRD2HMetadata",
    "MooncakeRD2HScheduler",
    "MooncakeRD2HWorker",
    "RD2HHostLayout",
    "build_rd2h_spec",
    "select_rd2h_source_blocks",
    "validate_rd2h_push_layout",
]
