# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage-grouped layerwise KV transfer via Mooncake Store Session API."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

from .data import ChunkedTokenDatabase, MooncakeStoreConnectorMetadata, ReqMeta
from .layout import RankLocalStoreLayout, StoreShardId

if TYPE_CHECKING:
    from .worker import (
        KVCacheStoreRecvingThread,
        KVCacheStoreSendingThread,
        MooncakeStoreWorker,
    )

logger = init_logger(__name__)


def parse_layerwise_config(extra_config: Mapping[str, Any]) -> tuple[bool, int, int]:
    """Parse and validate layerwise options from `kv_connector_extra_config`."""
    use_layerwise = extra_config.get("use_layerwise", False)
    if type(use_layerwise) is not bool:
        raise ValueError("MooncakeStoreConnector use_layerwise must be a boolean.")
    vals: list[int] = []
    for key, default in (
        ("layerwise_transfer_interval", 1),
        ("layerwise_prefetch_stages", 2),
    ):
        val = extra_config.get(key, default)
        if type(val) is not int or val < 1:
            raise ValueError(
                f"MooncakeStoreConnector {key} must be a positive integer."
            )
        vals.append(val)
    return use_layerwise, vals[0], vals[1]


def validate_layerwise_config(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> None:
    """Validate model, parallel, and cache invariants when `use_layerwise=True`."""
    assert vllm_config.kv_transfer_config is not None
    extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
    if not parse_layerwise_config(extra_config)[0]:
        return
    if kv_cache_config.hisparse_host_num_blocks is not None:
        raise ValueError(
            "MooncakeStoreConnector layerwise mode does not support HiSparse."
        )
    if (
        bool(extra_config.get("enable_store_tp_lcm"))
        or extra_config.get("store_tp_size") is not None
    ):
        raise ValueError(
            "MooncakeStoreConnector layerwise mode requires rank-local Store layout."
        )
    cudagraph_mode = getattr(
        getattr(vllm_config, "compilation_config", None), "cudagraph_mode", None
    )
    if (
        isinstance(cudagraph_mode, CUDAGraphMode)
        and cudagraph_mode.has_full_cudagraphs()
    ):
        raise ValueError(
            "MooncakeStoreConnector layerwise mode requires PIECEWISE or NONE "
            f"CUDA graph mode, got {cudagraph_mode.name}."
        )


def _call_store_rpc(
    fn: Callable[..., list[int]], *args: Any, label: str, warn: bool = False
) -> tuple[float, list[int] | None]:
    t0 = time.perf_counter()
    try:
        res = fn(*args)
    except Exception as exc:
        (logger.warning if warn else logger.error)("Mooncake %s failed: %s", label, exc)
        return time.perf_counter() - t0, None
    return time.perf_counter() - t0, res


def _record_session_metric(
    cb: Callable[..., None] | None,
    op: str,
    dt: float,
    n_keys: int,
    n_bytes: int,
    n_failed: int,
) -> None:
    if cb is not None and n_keys:
        status = (
            "ok"
            if not n_failed
            else "error"
            if n_failed >= n_keys
            else "partial_failure"
        )
        cb(
            operation=op,
            duration_seconds=dt,
            num_keys=n_keys,
            num_bytes=n_bytes,
            status=status,
            num_failed_keys=n_failed,
        )


def _prepare_stage_ranges(
    token_databases: Sequence[ChunkedTokenDatabase],
    items: Iterable[tuple[str, int, StoreShardId, int, int]],
    stage_layers: tuple[str, ...],
) -> tuple[list[str], list[list[int]], list[list[int]], list[list[int]]]:
    by_group: dict[int, list[tuple[str, StoreShardId, int, int]]] = {}
    for key, g_idx, shard_id, span, block_id in items:
        by_group.setdefault(g_idx, []).append((key, shard_id, span, block_id))
    keys: list[str] = []
    addrs: list[list[int]] = []
    sizes: list[list[int]] = []
    offsets: list[list[int]] = []
    for g_idx, grp in by_group.items():
        layout = token_databases[g_idx].store_layout
        assert isinstance(layout, RankLocalStoreLayout)
        bs = layout.block_size
        g_addrs, g_sizes, g_offsets, _ = layout.prepare_layer_values(
            [(i * bs, i * bs + span) for i, (_, _, span, _) in enumerate(grp)],
            [bid for _, _, _, bid in grp],
            [sid for _, sid, _, _ in grp],
            stage_layers,
        )
        for (key, _, _, _), r_a, r_s, r_o in zip(
            grp, g_addrs, g_sizes, g_offsets, strict=True
        ):
            if r_a:
                keys.append(key)
                addrs.append(r_a)
                sizes.append(r_s)
                offsets.append(r_o)
    return keys, addrs, sizes, offsets


class LayerwiseTask:
    """Callable task executed on a Mooncake transfer thread."""

    __slots__ = ("args", "fn", "req_id")

    def __init__(
        self, fn: Callable[..., None], *args: Any, req_id: str = "<layerwise>"
    ) -> None:
        self.fn, self.args, self.req_id = fn, args, req_id

    def execute(self, thread: Any) -> None:
        self.fn(thread, *self.args)


_StagePutEntry = tuple[int, StoreShardId, int, int, int, set[str]]
_StageGetDest = tuple[str, int, StoreShardId, int, int]


@dataclass(slots=True)
class _ReqSaveState:
    req_meta: ReqMeta
    checkpoint_len: int = 0
    save_start: int = 0
    missing_source_blocks: bool = False
    skipped_for_pressure: bool = False
    stage_keys: list[str] = field(default_factory=list)
    non_stage_items: list[tuple[int, int, int, StoreShardId, str]] = field(
        default_factory=list
    )
    event_specs: list[tuple[int, int, int, BlockHash, str]] | None = None
    event_token_ids: list[int] | None = None
    token_ids_start: int = 0
    save_completed: bool = False


@dataclass(slots=True)
class _LayerwiseSaveContext:
    requests: list[ReqMeta]
    stages: tuple[tuple[str, ...], ...]
    stage_group_indices: frozenset[int]
    step_loaded_tokens: dict[str, int]
    req_id: str = field(init=False)
    stage_submitted: list[bool] = field(init=False)
    closed: bool = False
    aborted: bool = False
    open_failed: bool = False
    req_states: list[_ReqSaveState] = field(default_factory=list)
    active_entries: dict[str, _StagePutEntry] = field(default_factory=dict)
    opened_keys: list[str] = field(default_factory=list)
    already_existing_keys: set[str] = field(default_factory=set)
    failed_keys: set[str] = field(default_factory=set)
    tainted_req_ids: set[str] = field(default_factory=set)
    transferred_bytes: int = 0
    put_rpc_seconds: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.req_id = self.requests[0].req_id if self.requests else "<empty>"
        self.stage_submitted = [False] * len(self.stages)

    def task(self, fn: Callable[..., None], *args: Any) -> LayerwiseTask:
        return LayerwiseTask(fn, *args, req_id=self.req_id)

    def _fail_keys(self, keys: Iterable[str]) -> None:
        for key in keys:
            self.failed_keys.add(key)
            self.active_entries.pop(key, None)

    def mark_tainted_requests(self, req_ids: set[str]) -> None:
        with self._lock:
            self.tainted_req_ids |= req_ids

    def open_put(self, send_thread: KVCacheStoreSendingThread) -> None:
        if self.aborted:
            return
        unique_entries: dict[str, _StagePutEntry] = {}

        for req_meta in self.requests:
            s = _ReqSaveState(req_meta=req_meta)
            self.req_states.append(s)
            if not send_thread.is_live_store_job(req_meta):
                continue
            s.token_ids_start, s.event_token_ids = send_thread._resolve_event_token_ids(
                req_meta
            )
            if send_thread.enable_kv_event:
                s.event_specs = []
            if send_thread._should_skip_request(req_meta.req_id):
                s.skipped_for_pressure = True
                continue

            s.save_start, s.checkpoint_len, s.missing_source_blocks, shards = (
                send_thread.collect_save_shards(
                    req_meta,
                    min_save_start=self.step_loaded_tokens.get(req_meta.req_id, 0),
                )
            )
            for g_idx, start, end, block_id, shard_id, block_hash, key in shards:
                if s.event_specs is not None:
                    s.event_specs.append((start, end, g_idx, block_hash, key))
                if g_idx in self.stage_group_indices:
                    layout = send_thread.token_databases[g_idx].store_layout
                    assert isinstance(layout, RankLocalStoreLayout)
                    s.stage_keys.append(key)
                    obj_sz = layout.shard_object_size(shard_id)
                    entry = unique_entries.setdefault(
                        key, (g_idx, shard_id, end - start, block_id, obj_sz, set())
                    )
                    entry[5].add(req_meta.req_id)
                else:
                    s.non_stage_items.append((g_idx, start, end, shard_id, key))

        if not unique_entries:
            return
        cand_items = list(unique_entries.items())
        exists_states = send_thread._check_keys_exist(
            self.req_id, [k for k, _ in cand_items]
        )
        if exists_states is None:
            self.open_failed = True
            return

        self.already_existing_keys.update(
            k for (k, _), ex in zip(cand_items, exists_states, strict=True) if ex == 1
        )
        to_open = [
            item for item, ex in zip(cand_items, exists_states, strict=True) if ex != 1
        ]
        if not to_open:
            return

        group_ids = send_thread.build_mooncake_group_ids(
            [(e[0], k) for k, e in to_open]
        )
        if group_ids is not None:
            send_thread.replicate_config.group_ids = group_ids

        dt, res = _call_store_rpc(
            send_thread.store_service.put_session_start,
            [k for k, _ in to_open],
            [e[4] for _, e in to_open],
            send_thread.replicate_config,
            label="put_session_start",
        )
        self.put_rpc_seconds += dt
        if res is None:
            self.open_failed = True
            return

        failed_codes: set[int] = set()
        for (key, entry), rc in zip(to_open, res, strict=True):
            if rc == 0:
                self.opened_keys.append(key)
                self.active_entries[key] = entry
            else:
                self.failed_keys.add(key)
                failed_codes.add(rc)
        if failed_codes:
            send_thread.handle_put_failure_codes(self.requests, failed_codes)

    def put_stage(
        self,
        send_thread: KVCacheStoreSendingThread,
        stage_idx: int,
        event: torch.cuda.Event | None,
    ) -> None:
        if self.aborted or self.open_failed or not self.active_entries:
            return
        if not any(send_thread.is_live_store_job(s.req_meta) for s in self.req_states):
            self._fail_keys(list(self.active_entries))
            return
        if event is not None:
            event.synchronize()

        stage_keys, stage_addrs, stage_sizes, stage_offsets = _prepare_stage_ranges(
            send_thread.token_databases,
            ((k, e[0], e[1], e[2], e[3]) for k, e in self.active_entries.items()),
            self.stages[stage_idx],
        )
        if not stage_keys:
            return

        dt, res = _call_store_rpc(
            send_thread.store_service.put_ranges,
            stage_keys,
            stage_addrs,
            stage_sizes,
            stage_offsets,
            label=f"put_ranges(stage={stage_idx})",
        )
        self.put_rpc_seconds += dt
        if res is None:
            self._fail_keys(stage_keys)
            return

        failed_codes: set[int] = set()
        for key, r_sizes, rc in zip(stage_keys, stage_sizes, res, strict=True):
            if rc < 0:
                self._fail_keys((key,))
                failed_codes.add(rc)
            else:
                self.transferred_bytes += sum(r_sizes)
        if failed_codes:
            logger.warning(
                "Mooncake put_ranges failed at stage %d: %d/%d keys failed (codes=%s)",
                stage_idx,
                sum(rc < 0 for rc in res),
                len(stage_keys),
                failed_codes,
            )
            send_thread.handle_put_failure_codes(self.requests, failed_codes)

    def close_put(
        self,
        send_thread: KVCacheStoreSendingThread,
        final_event: torch.cuda.Event | None,
    ) -> None:
        def _revoke(keys: list[str]) -> None:
            if keys:
                _call_store_rpc(
                    send_thread.store_service.put_session_revoke,
                    keys,
                    label="put_session_revoke",
                    warn=True,
                )

        try:
            if self.aborted:
                _revoke(list(self.opened_keys))
                self.active_entries.clear()
                return

            with self._lock:
                tainted_reqs = set(self.tainted_req_ids)
            live_untainted = {
                s.req_meta.req_id
                for s in self.req_states
                if send_thread.is_live_store_job(s.req_meta)
                and s.req_meta.req_id not in tainted_reqs
            }
            self._fail_keys(
                [
                    k
                    for k, e in self.active_entries.items()
                    if not (e[5] & live_untainted)
                ]
            )

            commit_keys = list(self.active_entries)
            if commit_keys:
                dt, end_res = _call_store_rpc(
                    send_thread.store_service.put_session_end,
                    commit_keys,
                    label="put_session_end",
                )
                self.put_rpc_seconds += dt
                if end_res is None:
                    self._fail_keys(commit_keys)
                else:
                    self._fail_keys(
                        k for k, rc in zip(commit_keys, end_res, strict=True) if rc < 0
                    )

            _revoke([k for k in self.opened_keys if k in self.failed_keys])
            if self.opened_keys:
                n_fail = len(self.failed_keys)
                _record_session_metric(
                    send_thread._record_operation_cb,
                    "save_put",
                    self.put_rpc_seconds,
                    len(self.opened_keys),
                    self.transferred_bytes,
                    n_fail,
                )
                if n_fail == 0 and send_thread._clear_store_pressure():
                    logger.info(
                        "Mooncake CPU/disk offloading pressure cleared after "
                        "successful layerwise store batch"
                    )

            succeeded_keys = set(self.active_entries) | self.already_existing_keys
            for state in self.req_states:
                req_meta = state.req_meta
                if (
                    not send_thread.is_live_store_job(req_meta)
                    or state.skipped_for_pressure
                    or req_meta.req_id in tainted_reqs
                ):
                    continue
                req_meta.current_event = final_event
                b_ok = send_thread._maybe_offload_boundary_states(req_meta)
                ns = send_thread.put_missing_shards(
                    req_meta, state.non_stage_items, final_event
                )
                ns_ok, ns_exist, ns_ok_keys = ns or (False, set(), set())
                all_ok = succeeded_keys | ns_ok_keys
                existed = self.already_existing_keys | ns_exist
                stage_ok = not self.open_failed and all(
                    k in succeeded_keys for k in state.stage_keys
                )
                state.save_completed = (
                    b_ok and ns_ok and stage_ok and not state.missing_source_blocks
                )
                if send_thread.enable_kv_event and state.event_specs:
                    send_thread._emit_stored_kv_events(
                        req_meta,
                        (
                            (s, e, g, h, k in all_ok)
                            for s, e, g, h, k in state.event_specs
                            if k not in existed
                        ),
                        state.token_ids_start,
                        state.event_token_ids,
                    )
        finally:
            for state in self.req_states:
                req_meta = state.req_meta
                if state.save_completed and state.checkpoint_len > state.save_start:
                    send_thread._record_saved_offset(req_meta, state.checkpoint_len)
                if send_thread.enable_kv_event and req_meta.token_len_chunk:
                    send_thread._update_retry_token_ids(
                        req_meta,
                        state.save_completed,
                        state.token_ids_start,
                        state.event_token_ids,
                    )
                send_thread.finish_store_job(req_meta)
            if not self.req_states:
                for req_meta in self.requests:
                    send_thread.finish_store_job(req_meta)


@dataclass(slots=True)
class _LayerwiseLoadContext:
    stages: tuple[tuple[str, ...], ...]
    unique_keys: list[str]
    destinations_by_key: dict[str, list[_StageGetDest]]
    non_stage_batches: list[
        tuple[str, list[str], list[list[int]], list[list[int]], list[int]]
    ]
    non_stage_done: threading.Event = field(default_factory=threading.Event)
    stage_done_events: tuple[threading.Event, ...] = field(init=False)
    stage_waited: list[bool] = field(init=False)
    next_stage_to_submit: int = 0
    aborted: bool = False
    session_closed: bool = False
    opened_keys: list[str] = field(default_factory=list)
    active_keys: set[str] = field(default_factory=set)
    failed_keys: set[str] = field(default_factory=set)
    transferred_bytes: int = 0
    get_rpc_seconds: float = 0.0
    _pending_errors: dict[str, set[int]] = field(default_factory=dict)
    failed_req_ids: set[str] = field(default_factory=set)
    _error_lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.stage_done_events = tuple(threading.Event() for _ in self.stages)
        self.stage_waited = [False] * len(self.stages)
        if not self.non_stage_batches:
            self.non_stage_done.set()

    def _add_errors(self, req_id: str, block_ids: Iterable[int]) -> None:
        self.failed_req_ids.add(req_id)
        self._pending_errors.setdefault(req_id, set()).update(block_ids)

    def _fail_keys(self, keys: Iterable[str]) -> None:
        with self._error_lock:
            for key in keys:
                self.active_keys.discard(key)
                self.failed_keys.add(key)
                for req_id, _, _, _, bid in self.destinations_by_key.get(key, ()):
                    self._add_errors(req_id, (bid,))

    def record_all_failures(self) -> None:
        with self._error_lock:
            for dsts in self.destinations_by_key.values():
                for req_id, _, _, _, bid in dsts:
                    self._add_errors(req_id, (bid,))
            for req_id, _, _, _, block_ids in self.non_stage_batches:
                self._add_errors(req_id, block_ids)

    def flush_errors(self, recv_thread: KVCacheStoreRecvingThread) -> set[str]:
        with self._error_lock:
            pending = {r: list(blks) for r, blks in self._pending_errors.items()}
            self._pending_errors.clear()
            failed_reqs = set(self.failed_req_ids)
        for req_id, block_ids in pending.items():
            recv_thread._report_load_error(req_id, block_ids)
        return failed_reqs

    def open_get(self, recv_thread: KVCacheStoreRecvingThread) -> None:
        try:
            for req_id, b_keys, b_addrs, b_sizes, b_bids in self.non_stage_batches:
                if self.aborted:
                    break
                failed = recv_thread.get_non_stage_batch(
                    b_keys, b_addrs, b_sizes, b_bids
                )
                if failed:
                    with self._error_lock:
                        self._add_errors(req_id, failed)
        finally:
            self.non_stage_done.set()

        if self.aborted or not self.unique_keys:
            self.session_closed = True
            return

        dt, res = _call_store_rpc(
            recv_thread.store_service.get_session_start,
            self.unique_keys,
            label="get_session_start",
            warn=True,
        )
        self.get_rpc_seconds += dt
        if res is None:
            self._fail_keys(self.unique_keys)
            self.session_closed = True
            return

        for key, rc in zip(self.unique_keys, res, strict=True):
            if rc == 0:
                self.opened_keys.append(key)
                self.active_keys.add(key)
            else:
                self._fail_keys((key,))
        if not self.opened_keys:
            self.session_closed = True

    def get_stage(self, recv_thread: KVCacheStoreRecvingThread, stage_idx: int) -> None:
        try:
            max_passes = max(
                (len(self.destinations_by_key[k]) for k in self.active_keys), default=0
            )
            for pass_idx in range(max_passes):
                if self.aborted or not self.active_keys:
                    break
                s_keys, s_addrs, s_sizes, s_offsets = _prepare_stage_ranges(
                    recv_thread.token_databases,
                    (
                        (k, g_idx, sid, span, bid)
                        for k in self.unique_keys
                        if k in self.active_keys
                        and pass_idx < len(self.destinations_by_key[k])
                        for _, g_idx, sid, span, bid in (
                            self.destinations_by_key[k][pass_idx],
                        )
                    ),
                    self.stages[stage_idx],
                )
                if not s_keys:
                    continue
                for b_keys, b_addrs, b_sizes, b_offsets in self._split_stage_batches(
                    recv_thread, s_keys, s_addrs, s_sizes, s_offsets
                ):
                    if self.aborted:
                        break
                    dt, res = _call_store_rpc(
                        recv_thread.store_service.get_ranges,
                        b_keys,
                        b_addrs,
                        b_sizes,
                        b_offsets,
                        label=f"get_ranges(stage={stage_idx})",
                        warn=True,
                    )
                    self.get_rpc_seconds += dt
                    if res is None:
                        self._fail_keys(b_keys)
                        continue
                    for key, r_sizes, rc in zip(b_keys, b_sizes, res, strict=True):
                        if rc < 0:
                            self._fail_keys((key,))
                        else:
                            self.transferred_bytes += sum(r_sizes)
            if stage_idx == len(self.stages) - 1:
                self.close_get(recv_thread)
        finally:
            self.stage_done_events[stage_idx].set()

    def _split_stage_batches(
        self,
        recv_thread: KVCacheStoreRecvingThread,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        offsets: list[list[int]],
    ) -> list[tuple[list[str], list[list[int]], list[list[int]], list[list[int]]]]:
        from .worker import (
            _estimate_disk_offload_staging_bytes as _est,
        )
        from .worker import (
            _split_disk_offload_load_batches as _split,
        )

        usable = recv_thread.usable_disk_offload_buffer_budget_bytes
        raw = recv_thread.disk_offload_buffer_budget_bytes
        if usable is None or raw is None or sum(_est(s) for s in sizes) <= usable:
            return [(keys, addrs, sizes, offsets)]

        valid: list[tuple[str, list[int], list[int], list[int]]] = []
        for k, a, s, o in zip(keys, addrs, sizes, offsets, strict=True):
            if _est(s) > raw:
                self._fail_keys((k,))
            else:
                valid.append((k, a, s, o))
        if not valid:
            return []
        v_keys, v_addrs, v_sizes, v_offsets = (
            list(col) for col in zip(*valid, strict=True)
        )
        split, _ = _split(v_keys, v_addrs, v_sizes, usable, raw)
        out = []
        pos = 0
        for b_keys, b_addrs, b_sizes in split:
            nxt = pos + len(b_keys)
            out.append((b_keys, b_addrs, b_sizes, v_offsets[pos:nxt]))
            pos = nxt
        return out

    def close_get(self, recv_thread: KVCacheStoreRecvingThread) -> None:
        if self.session_closed:
            return
        self.session_closed = True
        if not self.opened_keys:
            return
        dt, res = _call_store_rpc(
            recv_thread.store_service.get_session_end,
            self.opened_keys,
            label="get_session_end",
            warn=True,
        )
        self.get_rpc_seconds += dt
        if res is not None:
            for key, rc in zip(self.opened_keys, res, strict=True):
                if rc < 0:
                    logger.warning(
                        "Mooncake get_session_end returned %d for %s", rc, key
                    )

        _record_session_metric(
            recv_thread._record_operation_cb,
            "load_get",
            self.get_rpc_seconds,
            len(self.opened_keys),
            self.transferred_bytes,
            len(self.failed_keys),
        )


class MooncakeStoreLayerwiseCoordinator:
    """Coordinate stage-grouped Session-API transfers for `MooncakeStoreWorker`."""

    def __init__(
        self,
        worker: MooncakeStoreWorker,
        kv_caches: Mapping[str, torch.Tensor | list[torch.Tensor]],
        draft_layers: frozenset[str],
    ) -> None:
        from .worker import _decoder_layer_index

        self._worker = worker
        self.interval = worker.layerwise_transfer_interval
        self.prefetch_stages = worker.layerwise_prefetch_stages
        self._use_cuda_events = any(
            t.is_cuda
            for v in kv_caches.values()
            for t in ([v] if isinstance(v, torch.Tensor) else v)
        )

        cache_pos = {name: idx for idx, name in enumerate(kv_caches)}
        stage_groups: set[int] = set()
        hooked: dict[str, None] = {}
        for g_idx, (group, db) in enumerate(
            zip(worker._kv_cache_groups, worker.token_dbs, strict=True)
        ):
            if not (
                group.prefix_cacheable
                and not group.host_resident
                and isinstance(db.store_layout, RankLocalStoreLayout)
                and all(
                    isinstance(spec, AttentionSpec)
                    for spec in group.kv_cache_specs.values()
                )
            ):
                continue
            names = [
                n
                for n in group.layer_names
                if n in cache_pos and db.store_layout.has_layer(n)
            ]
            if names:
                stage_groups.add(g_idx)
                hooked.update(dict.fromkeys(names))

        def _sort_key(name: str) -> tuple[bool, int, int, int]:
            try:
                return (
                    name in draft_layers,
                    0,
                    _decoder_layer_index(name),
                    cache_pos[name],
                )
            except (AssertionError, ValueError, IndexError):
                return (name in draft_layers, 1, cache_pos[name], 0)

        ordered = sorted(hooked, key=_sort_key)
        self.stages: tuple[tuple[str, ...], ...] = tuple(
            tuple(ordered[i : i + self.interval])
            for i in range(0, len(ordered), self.interval)
        )
        self.stage_group_indices = frozenset(stage_groups)
        self._stage_of_layer = {
            name: idx for idx, stage in enumerate(self.stages) for name in stage
        }
        self._stage_end_layer = {
            stage[-1]: idx for idx, stage in enumerate(self.stages)
        }
        self._active_save_ctx: _LayerwiseSaveContext | None = None
        self._active_load_ctx: _LayerwiseLoadContext | None = None

        logger.info(
            "MooncakeStore layerwise coordinator initialized: "
            "num_layers=%d, interval=%d, num_stages=%d, prefetch_stages=%d",
            len(ordered),
            self.interval,
            len(self.stages),
            self.prefetch_stages,
        )

    def _record_event(self) -> torch.cuda.Event | None:
        if not self._use_cuda_events:
            return None
        event = torch.cuda.Event()
        event.record()
        return event

    def _flush_load_errors(
        self, ctx: _LayerwiseLoadContext, recv_thread: KVCacheStoreRecvingThread
    ) -> None:
        failed_reqs = ctx.flush_errors(recv_thread)
        if failed_reqs and self._active_save_ctx is not None:
            self._active_save_ctx.mark_tainted_requests(failed_reqs)

    @staticmethod
    def _enqueue_load_stages(
        recv_thread: KVCacheStoreRecvingThread,
        ctx: _LayerwiseLoadContext,
        limit: int,
    ) -> None:
        end = min(limit, len(ctx.stages))
        while ctx.next_stage_to_submit < end:
            recv_thread.request_queue.put(
                LayerwiseTask(ctx.get_stage, ctx.next_stage_to_submit)
            )
            ctx.next_stage_to_submit += 1

    def bind_connector_metadata(self, metadata: MooncakeStoreConnectorMetadata) -> None:
        self.clear_connector_metadata()
        worker = self._worker
        if not worker.can_put:
            return
        send_thread = worker.kv_send_thread
        assert send_thread is not None
        for req_id in metadata.preempted_req_ids:
            send_thread.delete_finished_stored_request(req_id)

        save_reqs = [req for req in metadata.requests if req.can_save]
        if not save_reqs:
            return
        with send_thread.done_task_lock:
            for req in save_reqs:
                assert req.store_job_id is not None
                send_thread.stored_requests.setdefault(req.req_id, set()).add(
                    req.store_job_id
                )

        ctx = _LayerwiseSaveContext(
            requests=save_reqs,
            stages=self.stages,
            stage_group_indices=self.stage_group_indices,
            step_loaded_tokens={
                req.req_id: req.load_spec.kvpool_cached_tokens
                for req in metadata.requests
                if req.load_spec is not None and req.load_spec.can_load
            },
        )
        self._active_save_ctx = ctx
        send_thread.request_queue.put(ctx.task(ctx.open_put))

    def start_load_kv(self, metadata: MooncakeStoreConnectorMetadata) -> None:
        load_reqs = [
            req
            for req in metadata.requests
            if req.load_spec is not None and req.load_spec.can_load
        ]
        if not load_reqs:
            return
        worker = self._worker
        assert worker.kv_recv_threads, "Mooncake layerwise mode requires a recv thread"
        recv_thread = worker.kv_recv_threads[0]

        destinations_by_key: dict[str, list[_StageGetDest]] = {}
        seen_key_blocks: set[tuple[str, int]] = set()
        ordered_keys: list[str] = []
        non_stage_batches: list[
            tuple[str, list[str], list[list[int]], list[list[int]], list[int]]
        ] = []

        for req_meta in load_reqs:
            assert req_meta.load_spec is not None
            token_len = req_meta.load_spec.kvpool_cached_tokens
            req_meta.load_spec.token_len = token_len
            ns_keys: list[str] = []
            ns_addrs: list[list[int]] = []
            ns_sizes: list[list[int]] = []
            ns_bids: list[int] = []

            for g_idx, db, items in recv_thread.iter_load_group_shards(
                req_meta, token_len
            ):
                group_blocks = req_meta.block_ids[g_idx]
                bs = db.store_layout.block_size
                valid = [
                    (s, e, sid, k, group_blocks[s // bs])
                    for s, e, sid, k in items
                    if (b_idx := s // bs) < len(group_blocks)
                    and group_blocks[b_idx] != NULL_BLOCK_ID
                ]
                if not valid:
                    continue
                if g_idx in self.stage_group_indices:
                    for s, e, sid, k, bid in valid:
                        if k not in destinations_by_key:
                            ordered_keys.append(k)
                            destinations_by_key[k] = []
                        if (k, bid) not in seen_key_blocks:
                            seen_key_blocks.add((k, bid))
                            destinations_by_key[k].append(
                                (req_meta.req_id, g_idx, sid, e - s, bid)
                            )
                else:
                    g_addrs, g_sizes, g_bids = db.store_layout.prepare_values(
                        [(s, e) for s, e, _, _, _ in valid],
                        group_blocks,
                        [sid for _, _, sid, _, _ in valid],
                    )
                    ns_keys.extend(k for _, _, _, k, _ in valid)
                    ns_addrs.extend(g_addrs)
                    ns_sizes.extend(g_sizes)
                    ns_bids.extend(g_bids)
            if ns_keys:
                non_stage_batches.append(
                    (req_meta.req_id, ns_keys, ns_addrs, ns_sizes, ns_bids)
                )

        if not ordered_keys and not non_stage_batches:
            return
        if ordered_keys:
            rot = worker.tp_rank % len(ordered_keys)
            ordered_keys = ordered_keys[rot:] + ordered_keys[:rot]

        ctx = _LayerwiseLoadContext(
            stages=self.stages,
            unique_keys=ordered_keys,
            destinations_by_key=destinations_by_key,
            non_stage_batches=non_stage_batches,
        )
        self._active_load_ctx = ctx
        recv_thread.request_queue.put(LayerwiseTask(ctx.open_get))
        if ordered_keys:
            self._enqueue_load_stages(recv_thread, ctx, self.prefetch_stages)
        else:
            recv_thread.request_queue.put(LayerwiseTask(ctx.close_get))

        if non_stage_batches and not ctx.non_stage_done.wait(
            timeout=envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT
        ):
            self._handle_load_timeout(ctx, stage_idx=0, layer_name="<non-stage>")

    def wait_for_layer_load(self, layer_name: str) -> None:
        ctx = self._active_load_ctx
        if ctx is None or not ctx.unique_keys:
            return
        stage_idx = self._stage_of_layer.get(layer_name)
        if stage_idx is None or ctx.stage_waited[stage_idx]:
            return

        recv_thread = self._worker.kv_recv_threads[0]
        timeout = envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT
        for target_stage in range(stage_idx + 1):
            if ctx.stage_waited[target_stage]:
                continue
            self._enqueue_load_stages(recv_thread, ctx, target_stage + 1)
            if not ctx.stage_done_events[target_stage].wait(timeout=timeout):
                self._handle_load_timeout(ctx, target_stage, layer_name)
            ctx.stage_waited[target_stage] = True

        self._enqueue_load_stages(
            recv_thread, ctx, stage_idx + 1 + self.prefetch_stages
        )
        if stage_idx == len(ctx.stages) - 1:
            self._finalize_active_load()
        else:
            self._flush_load_errors(ctx, recv_thread)

    def _handle_load_timeout(
        self, ctx: _LayerwiseLoadContext, stage_idx: int, layer_name: str
    ) -> None:
        ctx.aborted = True
        ctx.record_all_failures()
        self._finalize_active_load()
        raise RuntimeError(
            f"Timed out waiting for Mooncake layerwise KV load at stage "
            f"{stage_idx} ({layer_name})"
        )

    def save_kv_layer(self, layer_name: str) -> None:
        ctx = self._active_save_ctx
        if ctx is None or ctx.closed:
            return
        stage_idx = self._stage_end_layer.get(layer_name)
        if stage_idx is None or ctx.stage_submitted[stage_idx]:
            return
        send_thread = self._worker.kv_send_thread
        assert send_thread is not None
        ctx.stage_submitted[stage_idx] = True
        send_thread.request_queue.put(
            ctx.task(ctx.put_stage, stage_idx, self._record_event())
        )

    def wait_for_save(self, metadata: MooncakeStoreConnectorMetadata) -> None:
        if self._active_load_ctx is not None:
            self._finalize_active_load()
        if not self._worker.can_put:
            return
        if self._active_save_ctx is None:
            if any(req.can_save for req in metadata.requests):
                self.bind_connector_metadata(metadata)
            else:
                assert self._worker.kv_send_thread is not None
                for req_id in metadata.preempted_req_ids:
                    self._worker.kv_send_thread.delete_finished_stored_request(req_id)
                return

        ctx = self._active_save_ctx
        if ctx is None or ctx.closed:
            return
        ctx.closed = True
        self._active_save_ctx = None

        send_thread = self._worker.kv_send_thread
        assert send_thread is not None
        final_event = self._record_event()
        for stage_idx, submitted in enumerate(ctx.stage_submitted):
            if not submitted:
                ctx.stage_submitted[stage_idx] = True
                send_thread.request_queue.put(
                    ctx.task(ctx.put_stage, stage_idx, final_event)
                )
        send_thread.request_queue.put(ctx.task(ctx.close_put, final_event))

    def _finalize_active_load(self) -> None:
        ctx = self._active_load_ctx
        self._active_load_ctx = None
        if ctx is None or not self._worker.kv_recv_threads:
            return
        recv_thread = self._worker.kv_recv_threads[0]
        self._flush_load_errors(ctx, recv_thread)
        if not ctx.session_closed:
            ctx.aborted = True
            recv_thread.request_queue.put(LayerwiseTask(ctx.close_get))

    def clear_connector_metadata(self) -> None:
        if self._active_load_ctx is not None:
            self._finalize_active_load()
        ctx = self._active_save_ctx
        self._active_save_ctx = None
        if ctx is not None and not ctx.closed:
            ctx.closed = True
            ctx.aborted = True
            if self._worker.kv_send_thread is not None:
                self._worker.kv_send_thread.request_queue.put(
                    ctx.task(ctx.close_put, None)
                )
