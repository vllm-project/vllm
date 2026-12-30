# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared fixtures for UMBP connector tests.

Configs, request and scheduler-output builders, fake runtime handles, a CPU
byte-copy runtime, and a `umbp_standalone_server` launcher.
"""

import contextlib
import ctypes
import math
import multiprocessing as mp
import os
import signal
import subprocess
import threading
import traceback
from collections.abc import Callable, Generator, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockTransferPlan,
    KVLayoutDescriptor,
    RankTopology,
    StoreEventResult,
    TransferJobState,
    TransferJobStatus,
    UMBPConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.base import (
    IUMBPRuntime,
    UMBPSchedulerHandle,
    UMBPWorkerHandle,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.runtime.factory import (
    UMBPRuntimeFactory,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheTensor,
    MambaSpec,
)
from vllm.v1.outputs import KVConnectorOutput


class _EmbeddedStore:
    def __init__(self) -> None:
        self._objects: dict[str, bytes] = {}
        self._staged: dict[int, dict[str, bytes]] = {}
        self._lock = threading.RLock()

    def contains(self, key: str) -> bool:
        with self._lock:
            return key in self._objects

    def stage(self, job_id: int, key: str, value: bytes) -> None:
        with self._lock:
            self._staged.setdefault(job_id, {})[key] = value

    def publish(self, job_id: int) -> None:
        with self._lock:
            staged = self._staged.pop(job_id, {})
            self._objects.update(staged)

    def get(self, key: str) -> bytes | None:
        with self._lock:
            return self._objects.get(key)

    def clear(self) -> None:
        with self._lock:
            self._objects.clear()
            self._staged.clear()


class _MemorySchedulerHandle(UMBPSchedulerHandle):
    def __init__(self, store: _EmbeddedStore) -> None:
        self._store = store

    def lookup(self, keys: Sequence[str]) -> Sequence[bool]:
        return [self._store.contains(key) for key in keys]

    def clear(self) -> bool:
        self._store.clear()
        return True

    def close(self) -> None:
        return


class _MemoryWorkerHandle(UMBPWorkerHandle):
    def __init__(
        self,
        store: _EmbeddedStore,
        topology: RankTopology,
        layout: KVLayoutDescriptor,
    ) -> None:
        self._store = store
        self.topology = topology
        self.layout = layout
        self._registered = False

    def register_buffers(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if any(cache.device.type != "cpu" for cache in kv_caches.values()):
            raise RuntimeError(
                "The validation embedded runtime supports CPU tensors only"
            )
        self._registered = True

    @staticmethod
    def _object_size(plan: BlockTransferPlan) -> int:
        return max(
            (item.object_offset + item.length for item in plan.ranges),
            default=0,
        )

    @staticmethod
    def _read_range(base_address: int, length: int) -> bytes:
        return ctypes.string_at(base_address, length)

    @staticmethod
    def _write_range(base_address: int, payload: bytes) -> None:
        ctypes.memmove(base_address, payload, len(payload))

    def _read_object(self, plan: BlockTransferPlan) -> bytes:
        if not self._registered:
            raise RuntimeError("register_buffers must be called before store")
        payload = bytearray(self._object_size(plan))
        for item in plan.ranges:
            end = item.object_offset + item.length
            payload[item.object_offset : end] = self._read_range(
                item.base_address, item.length
            )
        return bytes(payload)

    def _write_object(self, plan: BlockTransferPlan, payload: bytes) -> None:
        if not self._registered:
            raise RuntimeError("register_buffers must be called before load")
        for item in plan.ranges:
            end = item.object_offset + item.length
            if end > len(payload):
                raise ValueError(f"stored object is too small for key {plan.key}")
            self._write_range(
                item.base_address,
                payload[item.object_offset : end],
            )

    def load(self, plans: Sequence[BlockTransferPlan]) -> TransferJobState:
        job = TransferJobState(tuple(plans))
        job.start()
        completed: list[str] = []
        failed: list[str] = []
        for plan in plans:
            payload = self._store.get(plan.key)
            if payload is None:
                failed.append(plan.key)
                continue
            try:
                self._write_object(plan, payload)
                completed.append(plan.key)
            except Exception:
                failed.append(plan.key)
        if completed:
            job.complete(completed)
        if failed:
            job.fail(failed, "embedded object load failed")
        return job

    def store(self, plans: Sequence[BlockTransferPlan]) -> TransferJobState:
        job = TransferJobState(tuple(plans))
        job.start()
        completed: list[str] = []
        failed: list[str] = []
        for plan in plans:
            try:
                self._store.stage(id(job), plan.key, self._read_object(plan))
                completed.append(plan.key)
            except Exception:
                failed.append(plan.key)
        if completed:
            job.complete(completed)
        if failed:
            job.fail(failed, "embedded object store failed")
        return job

    def wait(self, job: TransferJobState) -> TransferJobState:
        return job

    def poll(self, job: TransferJobState) -> TransferJobState | None:
        if job.status in (
            TransferJobStatus.COMPLETED,
            TransferJobStatus.FAILED,
            TransferJobStatus.CANCELLED,
        ):
            return job
        return None

    def publish(self, job: TransferJobState) -> None:
        if job.status.value != "completed":
            raise RuntimeError("cannot publish an incomplete embedded job")
        self._store.publish(id(job))

    def cancel(self, job: TransferJobState) -> TransferJobState:
        if job.status.value not in ("completed", "failed"):
            job.cancel("preempted")
        return job

    def take_evicted_keys(self) -> Sequence[str]:
        return ()

    def close(self) -> None:
        return


class MemoryRuntime(IUMBPRuntime):
    """CPU validation runtime sharing one store across connector handles."""

    def __init__(self) -> None:
        self._store = _EmbeddedStore()

    def create_scheduler_handle(
        self,
        namespace: str,
        topology: RankTopology,
        layout: KVLayoutDescriptor,
    ) -> UMBPSchedulerHandle:
        del namespace, topology, layout
        return _MemorySchedulerHandle(self._store)

    def create_worker_handle(
        self,
        namespace: str,
        topology: RankTopology,
        layout: KVLayoutDescriptor,
    ) -> UMBPWorkerHandle:
        del namespace
        return _MemoryWorkerHandle(self._store, topology, layout)

    def evict_all(self) -> None:
        self._store.clear()


def mori_has_umbp() -> bool:
    try:
        from mori.cpp import UMBPClient  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass(slots=True)
class StandaloneServer:
    address: str
    process: subprocess.Popen

    def kill(self) -> None:
        self.process.kill()
        self.process.wait(10)


@contextlib.contextmanager
def standalone_server(
    log_dir: Path, socket_dir: str, capacity_bytes: int
) -> Generator[StandaloneServer]:
    """Run a `umbp_standalone_server` with a DRAM pool of `capacity_bytes`."""
    import mori

    binary = Path(mori.__file__).with_name("umbp_standalone_server")
    assert binary.is_file(), f"MORI was built without UMBP: no {binary}"
    address = f"unix://{socket_dir}/umbp.grpc.sock"
    env = dict(
        os.environ,
        UMBP_STANDALONE_ADDRESS=address,
        UMBP_DRAM_CAPACITY=str(capacity_bytes),
    )
    with open(log_dir / "server.log", "w") as log:
        process = subprocess.Popen(
            [binary], env=env, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            yield StandaloneServer(address, process)
        finally:
            process.send_signal(signal.SIGCONT)
            process.terminate()
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(10)


def _report(errors, target: Callable, *args) -> None:
    try:
        target(*args)
    except BaseException:
        errors.put(traceback.format_exc())
        raise
    errors.put(None)


def run_in_new_process(target: Callable, *args, timeout: float = 120) -> None:
    """Run target in a fresh interpreter that must finish and exit cleanly."""
    context = mp.get_context("spawn")
    errors = context.Queue()
    process = context.Process(target=_report, args=(errors, target, *args))
    process.start()
    try:
        error = errors.get(timeout=timeout)
        assert error is None, error
        process.join(30)
        assert process.exitcode == 0, "process did not exit after its work"
    finally:
        if process.is_alive():
            process.kill()
            process.join(10)
        errors.close()
        errors.join_thread()


def install_memory_runtime(monkeypatch):
    """Share one isolated store across the connectors created by a test."""
    runtime = MemoryRuntime()
    monkeypatch.setitem(UMBPRuntimeFactory._builders, "embedded", lambda _: runtime)
    return runtime


def handshake(scheduler_connector, worker_connector) -> None:
    """Deliver one worker's handshake to the scheduler as every rank's report.

    The namespace does not depend on the worker rank, so one worker stands in
    for the engine core collecting a report from each rank.
    """
    metadata = worker_connector.get_handshake_metadata()
    rank_count = scheduler_connector.connector_scheduler.topology.rank_count
    scheduler_connector.set_xfer_handshake_metadata(
        {rank: metadata for rank in range(rank_count)}
    )


def _kv_cache_config() -> KVCacheConfig:
    spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    return KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[
            KVCacheTensor(
                size=8192,
                layers=["layer1", "layer2"],
                layer_stride=4096,
                block_stride=1024,
            )
        ],
        kv_cache_groups=[new_kv_cache_group(["layer1", "layer2"], spec)],
    )


def _hybrid_kv_cache_config() -> KVCacheConfig:
    full = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    mamba = MambaManager.layer_config(
        MambaSpec(block_size=16, shapes=((4,),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
    )
    return KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["attention"], full),
            new_kv_cache_group(["mamba"], mamba),
        ],
    )


def make_kv_cache_manager(
    kv_cache_config: KVCacheConfig | None = None,
    *,
    num_gpu_blocks: int | None = None,
    hash_block_size: int = 16,
    scheduler_block_size: int | None = None,
    enable_kv_cache_events: bool = False,
) -> KVCacheManager:
    cfg = kv_cache_config or _kv_cache_config()
    if num_gpu_blocks is not None and cfg.num_blocks != num_gpu_blocks:
        cfg = replace(cfg, num_blocks=num_gpu_blocks)
    if scheduler_block_size is None:
        scheduler_block_size = math.lcm(*(g.block_size for g in cfg.kv_cache_groups))
    return KVCacheManager(
        kv_cache_config=cfg,
        max_model_len=max(1024, scheduler_block_size * cfg.num_blocks),
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        enable_caching=True,
        enable_kv_cache_events=enable_kv_cache_events,
    )


def _vllm_config(
    extra: dict, prefix_match_unit: int | None = None, **parallel_overrides
) -> SimpleNamespace:
    parallel = {
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "world_size": 1,
    }
    parallel.update(parallel_overrides)
    parallel.setdefault("max_dcp_size", parallel["decode_context_parallel_size"])
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="UMBPStoreConnector",
            kv_connector_module_path=None,
            kv_connector_extra_config=extra,
        ),
        cache_config=SimpleNamespace(
            block_size=16,
            enable_prefix_caching=True,
            prefix_match_unit=prefix_match_unit,
        ),
        model_config=SimpleNamespace(
            model="test-model",
            revision="r1",
            max_model_len=128,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
        speculative_config=None,
        kv_events_config=None,
        max_in_flight_tokens=64,
        num_prefill_lookahead_tokens=0,
        num_hash_lookahead_tokens=0,
        parallel_config=SimpleNamespace(**parallel),
    )


def make_request(request_id: str = "req", **overrides) -> SimpleNamespace:
    """Build the common scheduler-side request shape used by UMBP tests."""
    num_tokens = overrides.pop("num_tokens", 32)
    num_prompt_tokens = overrides.pop("num_prompt_tokens", num_tokens)
    values = {
        "request_id": request_id,
        "req_id": request_id,
        "num_tokens": num_tokens,
        "num_prompt_tokens": num_prompt_tokens,
        "num_computed_tokens": 0,
        "num_in_flight_tokens": 0,
        "block_hashes": [b"a", b"b"],
        "block_ids": ([1, 2],),
        "prompt_token_ids": list(range(num_prompt_tokens)),
        "all_token_ids": list(range(num_tokens)),
        "kv_transfer_params": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def make_scheduler_output(
    *,
    new_reqs=(),
    cached_reqs=None,
    scheduled_tokens=None,
    finished=(),
    preempted=(),
    block_state=None,
) -> SimpleNamespace:
    """Build a scheduler output with empty defaults for unrelated fields."""
    return SimpleNamespace(
        finished_req_ids=set(finished),
        preempted_req_ids=set(preempted),
        scheduled_new_reqs=list(new_reqs),
        scheduled_cached_reqs=(
            SimpleNamespace(req_ids=[]) if cached_reqs is None else cached_reqs
        ),
        num_scheduled_tokens=dict(scheduled_tokens or {}),
        kv_connector_block_state=block_state,
        new_block_ids_to_zero=None,
    )


def complete_store(
    scheduler,
    event_id: int,
    workers: int = 1,
    failed: Iterable[tuple[int, bytes]] = (),
) -> None:
    """Report store event `event_id` done by `workers` workers.

    Args:
        scheduler: The `UMBPStoreConnectorScheduler` that planned the store.
        event_id: The `store_event` of the step's connector metadata.
        workers: How many workers report the event in this output.
        failed: `(group_id, block_hash)` objects that failed to store.

    """
    scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=UMBPConnectorWorkerMetadata(
                store_events={event_id: StoreEventResult(workers, set(failed))}
            )
        )
    )


def make_kv_caches(*, fill: bool = False) -> dict[str, torch.Tensor]:
    """Build the standard two-layer CPU KV cache used by connector tests."""
    caches = {
        name: torch.empty_strided(
            (8, 2, 16, 8),
            (512, 256, 8, 1),
            dtype=torch.float16,
        )
        for name in ("layer1", "layer2")
    }
    for index, cache in enumerate(caches.values()):
        if fill:
            cache.copy_(
                torch.arange(cache.numel(), dtype=torch.float16).reshape(cache.shape)
                + index
            )
        else:
            cache.zero_()
    return caches


class _SchedulerHandle:
    def __init__(self, hits):
        self.hits = hits
        self.queries = []

    def lookup(self, keys):
        self.queries.append(list(keys))
        if isinstance(self.hits, dict):
            return [self.hits.get(key, False) for key in keys]
        return self.hits or [False] * len(keys)

    def close(self):
        pass

    def clear(self):
        self.hits = []
        return True


class _WorkerHandle:
    def register_buffers(self, kv_caches):
        self.kv_caches = kv_caches

    def load(self, plans):
        self.loaded_plans = list(plans)
        job = TransferJobState(tuple(plans))
        job.start()
        job.complete()
        return job

    def store(self, plans):
        self.stored_plans = list(plans)
        job = TransferJobState(tuple(plans))
        job.start()
        job.complete()
        return job

    def wait(self, job):
        return job

    def poll(self, job):
        if job.status in (
            TransferJobStatus.COMPLETED,
            TransferJobStatus.FAILED,
            TransferJobStatus.CANCELLED,
        ):
            return job
        return None

    def publish(self, job):
        self.published = job

    def close(self):
        pass


class _LayerRecordingWorkerHandle(_WorkerHandle):
    def __init__(self, fail_first_load=False):
        self.load_calls = []
        self.wait_calls = []
        self.fail_first_load = fail_first_load

    def load(self, plans):
        self.load_calls.append(list(plans))
        job = super().load(plans)
        if self.fail_first_load and len(self.load_calls) == 1:
            job.completed_keys.clear()
            job.fail([plan.key for plan in plans], "first layer failed")
        return job

    def wait(self, job):
        self.wait_calls.append(job)
        return super().wait(job)

    def poll(self, job):
        return None


class _StoreRecordingWorkerHandle(_LayerRecordingWorkerHandle):
    def __init__(self):
        super().__init__()
        self.store_calls = []

    def store(self, plans):
        self.store_calls.append(list(plans))
        return super().store(plans)

    def poll(self, job):
        return _WorkerHandle.poll(self, job)


class _DelayedLoadWorkerHandle(_WorkerHandle):
    def load(self, plans):
        self.load_job = TransferJobState(tuple(plans))
        self.load_job.start()
        return self.load_job


class _WaitRecordingDelayedLoadHandle(_DelayedLoadWorkerHandle):
    def __init__(self):
        self.waited = []

    def wait(self, job):
        self.waited.append(job)
        job.complete()
        return job


class _CancellableWorkerHandle(_WorkerHandle):
    def __init__(self):
        self.cancelled = []

    def cancel(self, job):
        self.cancelled.append(job)
        job.cancel("preempted")
        return job


class _DelayedStoreWorkerHandle(_CancellableWorkerHandle):
    def __init__(self):
        super().__init__()
        self.jobs = []
        self.waited = []
        self.publications = []

    def store(self, plans):
        job = TransferJobState(tuple(plans))
        job.start()
        self.jobs.append(job)
        return job

    def wait(self, job):
        self.waited.append(job)
        job.complete()
        return job

    def publish(self, job):
        self.publications.append(job)


class _EmbeddedSchedulerHandle:
    def __init__(self, store):
        self.store = store

    def lookup(self, keys):
        return [key in self.store for key in keys]

    def close(self):
        pass


class _EmbeddedWorkerHandle(_WorkerHandle):
    def __init__(self, store):
        self.keys = store

    def load(self, plans):
        job = TransferJobState(tuple(plans))
        job.start()
        present = [plan.key for plan in plans if plan.key in self.keys]
        missing = [plan.key for plan in plans if plan.key not in self.keys]
        job.complete(present)
        if missing:
            job.fail(missing, "embedded key missing")
        return job

    def store(self, plans):
        job = TransferJobState(tuple(plans))
        job.start()
        self.keys.update(plan.key for plan in plans)
        job.complete()
        return job


class _EmbeddedRuntime:
    def __init__(self):
        self.store = set()
        self.scheduler_args = None
        self.worker_args = None

    def create_scheduler_handle(self, namespace, topology, layout):
        self.scheduler_args = (namespace, topology, layout)
        return _EmbeddedSchedulerHandle(self.store)

    def create_worker_handle(self, namespace, topology, layout):
        self.worker_args = (namespace, topology, layout)
        return _EmbeddedWorkerHandle(self.store)
