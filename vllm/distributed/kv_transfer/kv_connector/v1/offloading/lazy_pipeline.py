# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-driven staging for a small primary (CPU) tier.

With a primary tier of a few chunks, scheduler-driven staging cannot keep up: a
primary chunk is held from the schedule of a store until the engine steps that
follow have consumed its completion, and a request's whole load must fit in the
primary tier at once. This pipeline moves both off the engine step.

lazy_store: the GPU->primary copies of a store job run from a thread, and each
    piece takes its primary chunks only once the forward pass that computed the
    data has finished and the copy is about to run.
lazy_load: the secondary-tier hits of a load are fetched by the thread in waves
    through a few recycled primary chunks and copied to the GPU as they land.
    A block that cannot be fetched is reported as a load error, so the core
    keeps the prefix before it and recomputes only the rest.

The thread calls the manager's LazyStaging directly, so the scheduler and the
worker must share a process (the uniproc executor).
"""

import threading
import time
from dataclasses import dataclass, field, fields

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
# A copy that never reports back is given up, so the request recomputes.
_COPY_LOST_S = 60.0
_NEVER = 1 << 30


@dataclass(frozen=True)
class LazyPipelineConfig:
    """Tuning of the pipeline: kv_connector_extra_config keys of these names."""

    # Primary chunks one load may hold at a time.
    lazy_load_max_slots: int = 8
    # Chunks per slot-to-GPU copy of a load.
    lazy_load_copy_batch: int = 8
    # Retries of a block that could not be fetched, before it is a load error.
    lazy_load_retries: int = 3
    # A store that cannot get a primary chunk for this long drops its rest.
    lazy_store_stall_timeout_s: float = 3.0

    @classmethod
    def from_extra(cls, extra: dict) -> "LazyPipelineConfig":
        return cls(**{f.name: extra[f.name] for f in fields(cls) if f.name in extra})


class LockedWorker:
    """An offloading worker whose every call holds one lock, so that the
    connector worker and the pipeline thread can share it."""

    def __init__(self, worker):
        self._worker = worker
        self._lock = threading.RLock()

    def __getattr__(self, name):
        attr = getattr(self._worker, name)
        if not callable(attr):
            return attr

        def locked(*args, **kwargs):
            with self._lock:
                return attr(*args, **kwargs)

        return locked


@dataclass
class _Job:
    job_id: int
    spec: object
    block_ids: np.ndarray
    block_index0: int
    inflight: int = 0
    failed: bool = False
    last_progress: float = field(default_factory=time.monotonic)


@dataclass
class _Store(_Job):
    # Everything the forward pass enqueued before the job was added.
    event: torch.Event = None
    index: dict = field(default_factory=dict)  # key -> position in the spec
    blocks_per_key: int = 1
    next_key: int = 0


@dataclass
class _Load(_Job):
    # Per key: todo | started | ready | inflight | done.
    state: list = field(default_factory=list)
    chunk_id: list = field(default_factory=list)
    tries: dict = field(default_factory=dict)
    retry_at: float = 0.0
    # First key that could not be fetched: later keys are recomputed anyway.
    cut: int = _NEVER


class LazyPipeline:
    def __init__(self, worker, kv_caches, staging, config: LazyPipelineConfig):
        self._worker = worker  # a LockedWorker
        self._kv = kv_caches
        self._staging = staging
        self._cfg = config
        self._jobs: dict[int, _Job] = {}
        self._load_error_blocks: set[int] = set()
        # Sub-transfer id -> (job, indices of its keys). Negative ids do not
        # clash with the connector's job ids.
        self._subs: dict[int, tuple[_Job, list[int]]] = {}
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

    @staticmethod
    def _job_args(job_id, spec, gpu_spec: GPULoadStoreSpec) -> dict:
        assert len(gpu_spec.block_indices) == 1, "lazy staging supports one KV group"
        return dict(
            job_id=job_id,
            spec=spec,
            block_ids=np.asarray(gpu_spec.block_ids),
            block_index0=int(gpu_spec.block_indices[0]),
        )

    def add_store(self, job_id: int, src_spec: GPULoadStoreSpec, spec) -> None:
        event = torch.Event()
        event.record()
        job = _Store(**self._job_args(job_id, spec, src_spec), event=event)
        job.index = {key: i for i, key in enumerate(spec.keys)}
        job.blocks_per_key = max(1, len(job.block_ids) // max(1, len(spec.keys)))
        with self._lock:
            self._jobs[job_id] = job

    def add_load(self, job_id: int, src_spec, dst_spec: GPULoadStoreSpec) -> None:
        job = _Load(**self._job_args(job_id, src_spec, dst_spec))
        job.failed = len(job.block_ids) != len(src_spec.keys)
        job.chunk_id = list(src_spec.chunk_ids)
        # A key with a chunk id is already resident and pinned.
        job.state = ["ready" if c >= 0 else "todo" for c in job.chunk_id]
        with self._lock:
            self._jobs[job_id] = job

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

    def pending(self, job_id: int) -> bool:
        with self._lock:
            return job_id in self._jobs

    def flush(self, job_ids, timeout: float = 30.0) -> None:
        """Wait until the given jobs have finished."""
        end = time.monotonic() + timeout
        while any(self.pending(j) for j in job_ids) and time.monotonic() < end:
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
                with self._lock:
                    jobs = list(self._jobs.values())
                for job in jobs:
                    if isinstance(job, _Store):
                        did |= self._advance_store(job)
                    else:
                        did |= self._advance_load(job)
            except Exception:
                logger.exception("lazy pipeline error")
                time.sleep(0.05)
                continue
            if not did:
                # Poll fast only while jobs are live: an idle spin steals the
                # GIL from the engine's main thread.
                time.sleep(_BUSY_POLL_S if self._jobs or self._subs else _IDLE_POLL_S)

    def _new_sub(self, job: _Job, idxs: list[int]) -> int:
        self._next_sub_id -= 1
        self._subs[self._next_sub_id] = (job, idxs)
        job.inflight += 1
        return self._next_sub_id

    def _end(self, job: _Job, success: bool) -> None:
        with self._lock:
            self._jobs.pop(job.job_id, None)
            self._results.append(TransferResult(job_id=job.job_id, success=success))

    def _poll(self) -> bool:
        results = self._worker.get_finished()
        for r in results:
            sub = self._subs.pop(r.job_id, None)
            if sub is None:
                with self._lock:
                    self._results.append(r)  # not the pipeline's: hand it back
                continue
            job, idxs = sub
            keys = [job.spec.keys[i] for i in idxs]
            job.inflight -= 1
            job.failed |= not r.success
            with self._staging.lock:
                if isinstance(job, _Store):
                    self._staging.complete_sub(job.spec, keys, r.success, r.fatal)
                else:
                    self._release(job, idxs)
                    for i in idxs:
                        job.state[i] = "done"
        return bool(results)

    def _release(self, job: _Load, idxs: list[int]) -> None:
        """Unpin the fetched chunks of `idxs`. Holds the staging lock."""
        fetched = [job.spec.keys[i] for i in idxs if job.spec.tier_idx[i] >= 0]
        if fetched:
            self._staging.release(fetched, job.spec.req_context)

    # stores

    def _advance_store(self, p: _Store) -> bool:
        n = len(p.spec.keys)
        did = p.next_key < n and p.event.query() and self._store_piece(p)
        if p.next_key >= n and p.inflight == 0:
            self._end(p, success=not p.failed)
            return True
        return did

    def _store_piece(self, p: _Store) -> bool:
        keys = p.spec.keys
        take = keys[p.next_key : p.next_key + _MAX_STORE_PIECE]
        with self._staging.lock:
            out = self._staging.allocate(p.spec, take)
        stored = out.keys_to_store if out is not None else []
        if not stored:
            if out is not None and not out.keys_to_retry:
                p.next_key += len(take)  # every offered key is already resident
            elif (
                time.monotonic() - p.last_progress
                > self._cfg.lazy_store_stall_timeout_s
            ):
                # No primary chunk for too long: drop the rest, which the
                # request may offer again.
                with self._staging.lock:
                    self._staging.drop(keys[p.next_key :])
                p.next_key = len(keys)
                p.failed = True
            else:
                return False
            p.last_progress = time.monotonic()
            return True
        retry = set(out.keys_to_retry)
        consumed = next((i for i, k in enumerate(take) if k in retry), len(take))
        idxs = [p.index[k] for k in stored]
        bpk = p.blocks_per_key
        block_ids = np.concatenate([p.block_ids[i * bpk : (i + 1) * bpk] for i in idxs])
        src = GPULoadStoreSpec(
            block_ids.tolist(),
            group_sizes=[len(block_ids)],
            block_indices=[p.block_index0],
        )
        sub_id = self._new_sub(p, idxs)
        # The copy waits for the data's forward pass, not for this thread's stream.
        COMPUTE_WAIT_EVENT.event = p.event
        try:
            ok = self._worker.submit_store(
                sub_id, resolve_device_pointers(src, self._kv), out.store_spec
            )
        finally:
            COMPUTE_WAIT_EVENT.event = None
        if not ok:
            self._subs.pop(sub_id)
            p.inflight -= 1
            p.failed = True
            with self._staging.lock:
                self._staging.complete_sub(p.spec, [keys[i] for i in idxs], False)
        p.next_key += consumed
        p.last_progress = time.monotonic()
        return True

    # loads

    def _advance_load(self, p: _Load) -> bool:
        did = False if p.failed else self._start_fetches(p)
        did |= self._collect_fetches(p)
        did |= self._copy_ready(p)
        age = time.monotonic() - p.last_progress
        if age > _COPY_LOST_S and p.inflight > 0:
            p.failed, p.inflight = True, 0  # a copy never reported back
        stalled = age > 3 * self._cfg.lazy_store_stall_timeout_s
        if stalled and not p.failed and p.inflight == 0:
            p.failed = not all(s == "done" for s in p.state)
        busy = p.inflight > 0 or any(s in ("started", "ready") for s in p.state)
        if p.failed and not busy:
            self._end(p, success=False)
            return True
        if not p.failed and p.inflight == 0 and all(s == "done" for s in p.state):
            self._end(p, success=True)
            return True
        return did

    def _start_fetches(self, p: _Load) -> bool:
        keys, tiers = p.spec.keys, p.spec.tier_idx
        n = len(keys)
        held = sum(
            1
            for i in range(n)
            if tiers[i] >= 0 and p.state[i] in ("started", "ready", "inflight")
        )
        for i in range(p.cut + 1, n):
            if p.state[i] == "todo":
                p.state[i] = "done"  # recomputed anyway
        did = False
        for i in range(n):
            if time.monotonic() < p.retry_at or held >= self._cfg.lazy_load_max_slots:
                break
            if p.state[i] != "todo":
                continue
            with self._staging.lock:
                res = self._staging.start(keys[i], tiers[i], p.spec.req_context)
            if res not in ("started", "ready"):
                break  # no slot yet, or another load is fetching it
            p.state[i] = "started"
            held += 1
            p.last_progress = time.monotonic()
            did = True
        return did

    def _collect_fetches(self, p: _Load) -> bool:
        did = False
        for i, key in enumerate(p.spec.keys):
            if p.state[i] != "started":
                continue
            with self._staging.lock:
                res, chunk_id = self._staging.take(key)
            if res == "ready":
                p.chunk_id[i], p.state[i] = chunk_id, "ready"
                p.last_progress = time.monotonic()
            elif res == "failed":
                self._on_fetch_failed(p, i)
            else:
                continue
            did = True
        return did

    def _on_fetch_failed(self, p: _Load, i: int) -> None:
        # A peer source may still be writing the block: retry shortly.
        p.tries[i] = p.tries.get(i, 0) + 1
        if p.tries[i] <= self._cfg.lazy_load_retries and not p.failed:
            p.state[i] = "todo"
            p.retry_at = time.monotonic() + 0.05 * p.tries[i]
            return
        # Report the block as invalid: the core keeps the prefix before it and
        # recomputes the rest; the load still ends.
        p.state[i] = "done"
        p.cut = min(p.cut, i)
        with self._lock:
            self._load_error_blocks.add(int(p.block_ids[i]))

    def _copy_ready(self, p: _Load) -> bool:
        ready = [i for i, s in enumerate(p.state) if s == "ready"]
        if p.failed:
            with self._staging.lock:
                self._release(p, ready)
            for i in ready:
                p.state[i] = "done"
            return False
        batch = self._cfg.lazy_load_copy_batch
        for j in range(0, len(ready), batch):
            idxs = ready[j : j + batch]
            dst = GPULoadStoreSpec(
                [int(p.block_ids[i]) for i in idxs],
                group_sizes=[len(idxs)],
                block_indices=[p.block_index0],
            )
            sub_id = self._new_sub(p, idxs)
            for i in idxs:
                p.state[i] = "inflight"
            ok = self._worker.submit_load(
                sub_id,
                CPULoadStoreSpec([p.chunk_id[i] for i in idxs]),
                resolve_device_pointers(dst, self._kv),
            )
            if not ok:
                # Nothing will report back for it: give the batch up.
                self._subs.pop(sub_id)
                p.inflight -= 1
                p.failed = True
                with self._staging.lock:
                    self._release(p, idxs)
                for i in idxs:
                    p.state[i] = "done"
                break
            p.last_progress = time.monotonic()
        return bool(ready) and not p.failed
