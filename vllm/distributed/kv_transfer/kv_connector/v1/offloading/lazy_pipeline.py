# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-driven staging for a small primary (CPU) tier.

With a primary tier of a few chunks, scheduler-driven staging cannot keep up:
a primary chunk is held from the schedule of a store until the engine steps
that follow have consumed its completion, and a request's whole load must fit
in the primary tier at once. This pipeline moves both off the engine step.

lazy_store: the GPU->primary copies of a store job run from a thread, and each
    piece takes its primary chunks only once the forward pass that computed the
    data has finished and the copy is about to run.
lazy_load: the secondary-tier hits of a load are fetched by the thread in waves
    through a few recycled primary chunks and copied to the GPU as they land.
    A block that cannot be fetched is reported as a load error, so the core
    keeps the prefix before it and recomputes only the rest.

The thread calls the TieringOffloadingManager directly, so the scheduler and
the worker must share a process (the uniproc executor).
"""

import threading
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import GPULoadStoreSpec, TransferResult
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.engines.torch import COMPUTE_WAIT_EVENT
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

logger = init_logger(__name__)

# Chunks of one store job copied by one transfer.
_MAX_STORE_PIECE = 16
# Poll period of the thread while it has no live job, and while it has some.
_IDLE_POLL_S = 0.005
_BUSY_POLL_S = 0.0005
# A load that makes no progress this long is reported slow, and one whose copy
# never reports back is given up so the request recomputes.
_SLOW_LOAD_S = 5.0
_COPY_LOST_S = 60.0
_NEVER = 1 << 30


@dataclass(frozen=True)
class LazyPipelineConfig:
    """Tuning of the pipeline, from kv_connector_extra_config."""

    # Primary chunks one load may hold at a time.
    load_max_slots: int = 8
    # Chunks per slot-to-GPU copy of a load.
    load_copy_batch: int = 8
    # Retries of a block that could not be fetched, before it is a load error.
    load_retries: int = 3
    # A store that cannot get a primary chunk for this long drops its rest.
    store_stall_timeout_s: float = 3.0


@dataclass
class _StoreParent:
    job_id: int
    spec: object
    block_ids: np.ndarray
    block_index0: int
    # Everything the forward pass enqueued before the job was added.
    event: torch.Event
    keys: tuple = ()
    index: dict = field(default_factory=dict)
    blocks_per_key: int = 1
    next_key: int = 0
    inflight: int = 0
    failed: bool = False
    last_progress: float = field(default_factory=time.monotonic)


@dataclass
class _LoadParent:
    job_id: int
    spec: object
    block_ids: np.ndarray
    block_index0: int
    # Per key: todo | started | ready | inflight | done.
    state: list = field(default_factory=list)
    chunk_id: list = field(default_factory=list)
    inflight: int = 0
    failed: bool = False
    last_progress: float = field(default_factory=time.monotonic)
    last_slow_log: float = 0.0
    tries: dict = field(default_factory=dict)
    retry_at: float = 0.0
    # First key that could not be fetched: later keys are recomputed anyway.
    cut: int = _NEVER


class LazyPipeline:
    def __init__(self, worker, kv_caches, worker_lock, manager, config):
        self._worker = worker
        self._kv = kv_caches
        self._worker_lock = worker_lock
        self._mgr = manager
        self._cfg = config
        self._stores: dict[int, _StoreParent] = {}
        self._loads: dict[int, _LoadParent] = {}
        self._load_error_blocks: set[int] = set()
        # Sub-transfer id -> (parent, indices of its keys). Negative ids do not
        # clash with the connector's job ids.
        self._store_subs: dict[int, tuple[_StoreParent, list[int]]] = {}
        self._load_subs: dict[int, tuple[_LoadParent, list[int]]] = {}
        self._next_sub_id = 0
        self._results: list[TransferResult] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._device = torch.accelerator.current_device_index()
        self._thread = threading.Thread(
            target=self._run, name="kv-lazy-pipeline", daemon=True
        )
        self._thread.start()

    # -- called from the connector worker's thread --

    def add_store(self, job_id: int, src_spec: GPULoadStoreSpec, spec) -> None:
        assert len(src_spec.group_sizes) == 1, "lazy_store supports one KV group"
        event = torch.Event()
        event.record()
        keys = tuple(spec.keys)
        parent = _StoreParent(
            job_id=job_id,
            spec=spec,
            block_ids=np.asarray(src_spec.block_ids),
            block_index0=int(src_spec.block_indices[0])
            if src_spec.block_indices
            else 0,
            event=event,
            keys=keys,
            index={key: i for i, key in enumerate(keys)},
        )
        parent.blocks_per_key = max(1, len(parent.block_ids) // max(1, len(keys)))
        with self._lock:
            self._stores[job_id] = parent

    def add_load(self, job_id: int, src_spec, dst_spec: GPULoadStoreSpec) -> None:
        assert len(dst_spec.group_sizes or [len(dst_spec.block_ids)]) == 1, (
            "lazy_load supports one KV group"
        )
        n = len(src_spec.keys)
        parent = _LoadParent(
            job_id=job_id,
            spec=src_spec,
            block_ids=np.asarray(dst_spec.block_ids),
            block_index0=int(dst_spec.block_indices[0])
            if dst_spec.block_indices
            else 0,
        )
        if len(parent.block_ids) != n:
            logger.warning("lazy load: %d blocks for %d keys", len(parent.block_ids), n)
            parent.failed = True
        parent.chunk_id = list(src_spec.chunk_ids)
        # A key with a chunk id is already resident and pinned.
        parent.state = ["ready" if c >= 0 else "todo" for c in parent.chunk_id]
        with self._lock:
            self._loads[job_id] = parent

    def take_load_errors(self) -> set[int]:
        """Drain the device blocks whose offloaded data could not be loaded."""
        with self._lock:
            out, self._load_error_blocks = self._load_error_blocks, set()
        return out

    def drain(self) -> list[TransferResult]:
        """Drain the finished jobs."""
        with self._lock:
            out, self._results = self._results, []
        return out

    def pending(self, job_ids) -> bool:
        with self._lock:
            return any(j in self._stores or j in self._loads for j in job_ids)

    def flush(self, job_ids, timeout: float = 30.0) -> None:
        """Wait until the given jobs have finished."""
        end = time.monotonic() + timeout
        while self.pending(job_ids):
            if time.monotonic() > end:
                logger.warning("lazy pipeline flush timed out for %s", job_ids)
                return
            time.sleep(0.0005)

    def shutdown(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)

    # -- the pipeline thread --

    def _run(self) -> None:
        torch.accelerator.set_device_index(self._device)
        while not self._stop.is_set():
            try:
                did = self._poll()
                did |= self._advance_stores()
                did |= self._advance_loads()
            except Exception:
                logger.exception("lazy pipeline error")
                time.sleep(0.05)
                continue
            if not did:
                # Poll fast only while jobs are live: an idle spin steals the
                # GIL from the engine's main thread.
                live = self._stores or self._loads or self._store_subs
                live = live or self._load_subs
                time.sleep(_BUSY_POLL_S if live else _IDLE_POLL_S)

    def _new_sub_id(self) -> int:
        self._next_sub_id -= 1
        return self._next_sub_id

    def _poll(self) -> bool:
        with self._worker_lock:
            results = self._worker.get_finished()
        for r in results:
            load_sub = self._load_subs.pop(r.job_id, None)
            if load_sub is not None:
                parent, idxs = load_sub
                fetched = [
                    parent.spec.keys[i] for i in idxs if parent.spec.tier_idx[i] >= 0
                ]
                if fetched:
                    with self._mgr.lock:
                        self._mgr.lazy_release(fetched, parent.spec.req_context)
                for i in idxs:
                    parent.state[i] = "done"
                parent.inflight -= 1
                parent.failed |= not r.success
                continue
            store_sub = self._store_subs.pop(r.job_id, None)
            if store_sub is None:
                with self._lock:
                    self._results.append(r)
                continue
            parent, idxs = store_sub
            with self._mgr.lock:
                self._mgr.complete_lazy_sub(
                    parent.spec,
                    [parent.keys[i] for i in idxs],
                    r.success,
                    r.fatal,
                )
            parent.inflight -= 1
            parent.failed |= not r.success
        return bool(results)

    def _advance_stores(self) -> bool:
        did = False
        with self._lock:
            parents = list(self._stores.values())
        for p in parents:
            n = len(p.keys)
            if p.next_key < n and p.event.query():
                did |= self._store_next_piece(p)
            if p.next_key >= n and p.inflight == 0:
                with self._lock:
                    self._stores.pop(p.job_id, None)
                    self._results.append(
                        TransferResult(job_id=p.job_id, success=not p.failed)
                    )
                did = True
        return did

    def _store_next_piece(self, p: _StoreParent) -> bool:
        n = len(p.keys)
        take = p.keys[p.next_key : p.next_key + _MAX_STORE_PIECE]
        with self._mgr.lock:
            out = self._mgr.allocate_lazy(p.spec, take)
        stored = out.keys_to_store if out is not None else []
        if out is None or not stored:
            if out is not None and not out.keys_to_retry:
                # Every offered key is already resident.
                p.next_key += len(take)
                p.last_progress = time.monotonic()
                return True
            if time.monotonic() - p.last_progress > self._cfg.store_stall_timeout_s:
                # No primary chunk for too long: drop the rest, which the
                # request may offer again.
                rest = p.keys[p.next_key :]
                with self._mgr.lock:
                    self._mgr.drop_lazy(rest)
                p.next_key = n
                p.failed = True
                return True
            return False
        retry = set(out.keys_to_retry)
        consumed = next((i for i, k in enumerate(take) if k in retry), len(take))
        idxs = [p.index[k] for k in stored]
        block_ids = np.concatenate(
            [
                p.block_ids[i * p.blocks_per_key : (i + 1) * p.blocks_per_key]
                for i in idxs
            ]
        )
        src = GPULoadStoreSpec(
            block_ids.tolist(),
            group_sizes=[len(block_ids)],
            block_indices=[p.block_index0],
        )
        ptrs = resolve_device_pointers(src, self._kv)
        sub_id = self._new_sub_id()
        self._store_subs[sub_id] = (p, idxs)
        p.inflight += 1
        # The copy waits for the data's forward pass, not for this thread's stream.
        COMPUTE_WAIT_EVENT.event = p.event
        try:
            with self._worker_lock:
                ok = self._worker.submit_store(sub_id, ptrs, out.store_spec)
        finally:
            COMPUTE_WAIT_EVENT.event = None
        if not ok:
            self._store_subs.pop(sub_id)
            p.inflight -= 1
            p.failed = True
            with self._mgr.lock:
                self._mgr.complete_lazy_sub(
                    p.spec, [p.keys[i] for i in idxs], success=False
                )
        p.next_key += consumed
        p.last_progress = time.monotonic()
        return True

    def _advance_loads(self) -> bool:
        did = False
        with self._lock:
            loads = list(self._loads.values())
        for p in loads:
            did |= self._start_fetches(p)
            did |= self._collect_fetches(p)
            did |= self._copy_ready(p)
            did |= self._finish_load(p)
        return did

    def _start_fetches(self, p: _LoadParent) -> bool:
        if p.failed:
            return False
        keys, tiers = p.spec.keys, p.spec.tier_idx
        n = len(keys)
        held = sum(
            1
            for i in range(n)
            if tiers[i] >= 0 and p.state[i] in ("started", "ready", "inflight")
        )
        for i in range(n):
            if p.state[i] == "todo" and i > p.cut:
                p.state[i] = "done"  # recomputed anyway
        if time.monotonic() < p.retry_at:
            return False
        did = False
        for i in [i for i in range(n) if p.state[i] == "todo"]:
            if held >= self._cfg.load_max_slots:
                break
            with self._mgr.lock:
                res = self._mgr.lazy_start(keys[i], tiers[i], p.spec.req_context)
            if res not in ("started", "ready"):
                break  # no slot yet, or another load is fetching it
            p.state[i] = "started"
            held += 1
            p.last_progress = time.monotonic()
            did = True
        return did

    def _collect_fetches(self, p: _LoadParent) -> bool:
        did = False
        keys = p.spec.keys
        for i in range(len(keys)):
            if p.state[i] != "started":
                continue
            with self._mgr.lock:
                res, chunk_id = self._mgr.lazy_take(keys[i])
            if res == "ready":
                p.chunk_id[i] = chunk_id
                p.state[i] = "ready"
                p.last_progress = time.monotonic()
                did = True
            elif res == "failed":
                self._on_fetch_failed(p, i)
                did = True
        return did

    def _on_fetch_failed(self, p: _LoadParent, i: int) -> None:
        # A peer source may still be writing the block: retry shortly.
        p.tries[i] = p.tries.get(i, 0) + 1
        if p.tries[i] <= self._cfg.load_retries and not p.failed:
            p.state[i] = "todo"
            p.retry_at = time.monotonic() + 0.05 * p.tries[i]
            return
        # Report the block as invalid: the core keeps the prefix before it and
        # recomputes the rest; the load still ends.
        p.state[i] = "done"
        p.cut = min(p.cut, i)
        with self._lock:
            self._load_error_blocks.add(int(p.block_ids[i]))

    def _copy_ready(self, p: _LoadParent) -> bool:
        keys, tiers = p.spec.keys, p.spec.tier_idx
        ready = [i for i in range(len(keys)) if p.state[i] == "ready"]
        if p.failed:
            fetched = [keys[i] for i in ready if tiers[i] >= 0]
            if fetched:
                with self._mgr.lock:
                    self._mgr.lazy_release(fetched, p.spec.req_context)
            for i in ready:
                p.state[i] = "done"
            return False
        did = False
        batch = self._cfg.load_copy_batch
        for j in range(0, len(ready), batch):
            idxs = ready[j : j + batch]
            dst = GPULoadStoreSpec(
                [int(p.block_ids[i]) for i in idxs],
                group_sizes=[len(idxs)],
                block_indices=[p.block_index0],
            )
            ptrs = resolve_device_pointers(dst, self._kv)
            sub_id = self._new_sub_id()
            self._load_subs[sub_id] = (p, idxs)
            for i in idxs:
                p.state[i] = "inflight"
            p.inflight += 1
            with self._worker_lock:
                ok = self._worker.submit_load(
                    sub_id, CPULoadStoreSpec([p.chunk_id[i] for i in idxs]), ptrs
                )
            if not ok:
                # Not submitted: nothing will report back for it.
                self._load_subs.pop(sub_id)
                p.inflight -= 1
                p.failed = True
                fetched = [keys[i] for i in idxs if tiers[i] >= 0]
                if fetched:
                    with self._mgr.lock:
                        self._mgr.lazy_release(fetched, p.spec.req_context)
                for i in idxs:
                    p.state[i] = "done"
                break
            p.last_progress = time.monotonic()
            did = True
        return did

    def _finish_load(self, p: _LoadParent) -> bool:
        age = time.monotonic() - p.last_progress
        if age > _SLOW_LOAD_S and time.monotonic() - p.last_slow_log > _SLOW_LOAD_S:
            p.last_slow_log = time.monotonic()
            logger.warning(
                "lazy load job %d slow: age=%.0fs inflight=%d failed=%s %s",
                p.job_id,
                age,
                p.inflight,
                p.failed,
                {x: p.state.count(x) for x in set(p.state)},
            )
        if age > _COPY_LOST_S and p.inflight > 0:
            # A copy never reported back: give up so the request recomputes.
            p.failed = True
            p.inflight = 0
        if (
            not p.failed
            and p.inflight == 0
            and age > 3 * self._cfg.store_stall_timeout_s
            and not all(s == "done" for s in p.state)
        ):
            logger.warning("lazy load job %d stalled", p.job_id)
            p.failed = True
        if (
            p.failed
            and p.inflight == 0
            and not any(s in ("started", "ready") for s in p.state)
        ):
            self._end_load(p, success=False)
            return True
        if not p.failed and p.inflight == 0 and all(s == "done" for s in p.state):
            self._end_load(p, success=True)
            return True
        return False

    def _end_load(self, p: _LoadParent, success: bool) -> None:
        with self._lock:
            self._loads.pop(p.job_id, None)
            self._results.append(TransferResult(job_id=p.job_id, success=success))
