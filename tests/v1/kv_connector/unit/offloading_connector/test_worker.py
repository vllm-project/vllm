# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
from contextlib import contextmanager
from dataclasses import replace
from typing import cast
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    make_kv_cache_group_from_specs,
)
from tests.v1.kv_offload.conftest import TEST_HASH_ALGO
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayout,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
    StoreTrigger,
    TransferResult,
)
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)

NUM_BLOCKS = 10
BLOCK_SIZE = 16
NUM_KV_HEADS = 4
HEAD_SIZE = 64
DTYPE = torch.float16
DEVICE_TYPE = current_platform.device_type

# Attention backends to test
ATTN_BACKENDS: list[str] = []
if current_platform.is_cuda():
    ATTN_BACKENDS = [
        "FLASH_ATTN",
        "FLEX_ATTENTION",
        "FLASHINFER",
        "TRITON_ATTN",
    ]
elif current_platform.is_rocm():
    ATTN_BACKENDS = ["TRITON_ATTN"]
elif current_platform.is_xpu():
    ATTN_BACKENDS = ["TRITON_ATTN", "FLASH_ATTN"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _allocate_kv_caches(
    kv_cache_config: KVCacheConfig,
    attn_groups: list[list],
    device: torch.device,
):
    """Allocate kv_caches exactly as the model runner does at startup."""
    from vllm.v1.worker.utils import allocate_kv_cache

    kernel_block_sizes = [BLOCK_SIZE] * len(kv_cache_config.kv_cache_groups)
    return allocate_kv_cache(
        kv_cache_config, device, KVCacheLayout.LBNHC, kernel_block_sizes
    )


def _single_rank_vllm_config(total_kv_heads: int):
    """A one-rank (TP=1) parallel config, as canonical mappings are derived
    from it."""
    vllm_config = MagicMock()
    parallel_config = vllm_config.parallel_config
    parallel_config.tensor_parallel_size = 1
    parallel_config.max_dcp_size = 1
    parallel_config.prefill_context_parallel_size = 1
    parallel_config.cp_kv_cache_interleave_size = 1
    parallel_config.world_size = 1
    parallel_config.rank = 0
    vllm_config.model_config.get_total_num_kv_heads.return_value = total_kv_heads
    return vllm_config


def _make_worker(
    kv_cache_config: KVCacheConfig,
    replicated_layout: bool = False,
    rank: int = 0,
    canonical_layout: bool = False,
    config_replicated_layout: bool = True,
    store_triggers: tuple[StoreTrigger, ...] = (StoreTrigger.ON_COMPUTE,),
):
    """Create an OffloadingConnectorWorker with mocked dependencies."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        OffloadingConnectorWorker,
    )

    spec = MagicMock(spec=OffloadingSpec)
    spec.replicated_layout = replicated_layout
    spec.async_init = False
    spec.store_triggers = store_triggers
    spec.config = MagicMock()
    spec.config.replicated_layout = replicated_layout and config_replicated_layout
    spec.config.canonical_layout = canonical_layout
    spec.config.parallel.rank = rank
    spec.config.parallel.local_world_size = 4
    spec.get_worker.return_value = MagicMock()

    worker = OffloadingConnectorWorker(
        spec=spec,
        vllm_config=_single_rank_vllm_config(NUM_KV_HEADS),
        kv_cache_config=kv_cache_config,
    )
    worker.worker = MagicMock()
    worker.worker.get_finished_loads.return_value = []
    worker.worker.get_finished_stores.return_value = []

    page_size = 128
    tensor = torch.zeros(NUM_BLOCKS, page_size, dtype=torch.int8, device=DEVICE_TYPE)
    worker._kv_caches = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=tensor, page_size_bytes=page_size)],
        group_data_refs=[
            [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_size)]
        ],
    )

    return worker, spec


def _wait_for_load_submit(worker) -> None:
    submitter = worker._load_submitter
    assert submitter is not None
    assert submitter.idle.wait(timeout=5)


def _store_metadata(
    job_id: int,
    *,
    src_block_id: int = 0,
    dst_spec: LoadStoreSpec | None = None,
    jobs_to_flush: set[int] | None = None,
) -> OffloadingConnectorMetadata:
    return OffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={
            job_id: TransferJob(
                req_id="req",
                src_spec=GPULoadStoreSpec(
                    [src_block_id], group_sizes=(1,), block_indices=(0,)
                ),
                dst_spec=dst_spec if dst_spec is not None else LoadStoreSpec(),
            )
        },
        jobs_to_flush=jobs_to_flush,
    )


def _load_metadata(job_id: int, sync: bool = False) -> OffloadingConnectorMetadata:
    return OffloadingConnectorMetadata(
        load_jobs={
            job_id: TransferJob(
                req_id="req",
                src_spec=LoadStoreSpec(),
                dst_spec=GPULoadStoreSpec([0], group_sizes=(1,), block_indices=(0,)),
                sync=sync,
            )
        },
        store_jobs={},
    )


def _empty_metadata() -> OffloadingConnectorMetadata:
    return OffloadingConnectorMetadata(load_jobs={}, store_jobs={})


def _offloading_config(rank: int = 0) -> OffloadingConfig:
    return OffloadingConfig(
        groups=(),
        worker_kv_bytes_per_block=0,
        enable_kv_cache_events=False,
        extra_config={},
        engine_id="test-engine",
        model=OffloadingModelConfig(name="test-model", dtype="float16"),
        cache=OffloadingCacheConfig(
            tokens_per_hash=16, blocks_per_chunk=1, hash_algo=TEST_HASH_ALGO
        ),
        parallel=OffloadingParallelConfig(
            rank=rank,
            world_size=2,
            local_world_size=2,
            tp_size=2,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=False,
        ),
    )


class BareExternalOffloadingSpec(OffloadingSpec):
    def get_manager(self, offloading_parent) -> OffloadingManager:
        raise NotImplementedError

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("rank", "config_replicated"), [(1, True), (4, False)])
def test_prepare_store_kv_non_writer_marks_completed_without_submit(
    rank, config_replicated
):
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
        replicated_layout=True,
        config_replicated_layout=config_replicated,
        rank=rank,
    )

    worker.prepare_store_kv(_store_metadata(7))
    worker.submit_deferred_stores()

    assert worker._unsubmitted_store_jobs == []
    assert worker.worker is not None
    worker.worker.submit_store.assert_not_called()
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {7: 1}


@pytest.mark.parametrize(
    "rank,canonical_layout", [(0, False), (4, False), (0, True), (1, True)]
)
def test_prepare_store_kv_writer_submits_store(rank, canonical_layout):
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
        replicated_layout=True,
        rank=rank,
        canonical_layout=canonical_layout,
    )

    worker.prepare_store_kv(_store_metadata(8))
    assert worker.build_connector_worker_meta() is None
    worker.submit_deferred_stores()

    assert worker.worker is not None
    worker.worker.submit_store.assert_called_once()


def test_prepare_store_kv_non_replicated_rank_gt_zero_queues_store():
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
        replicated_layout=False,
        rank=1,
    )

    worker.prepare_store_kv(_store_metadata(9))
    assert worker.build_connector_worker_meta() is None
    assert len(worker._unsubmitted_store_jobs) == 1

    worker.submit_deferred_stores()

    assert worker.worker is not None
    worker.worker.submit_store.assert_called_once()
    assert worker._unsubmitted_store_jobs == []


def test_handle_preemptions_non_writer_acks_flushed_store():
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
        replicated_layout=True,
        rank=1,
    )
    metadata = _store_metadata(10)
    metadata.jobs_to_flush = {10}

    worker.handle_preemptions(metadata)

    assert worker.worker is not None
    worker.worker.submit_store.assert_not_called()
    worker.worker.make_compute_wait_stores.assert_called_once_with({10})
    worker.worker.wait_stores.assert_not_called()
    assert metadata.store_jobs == {}
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {10: 1}


def test_non_writer_still_submits_load():
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
        replicated_layout=True,
        rank=1,
    )

    worker.submit_loads_in_background(_load_metadata(10))
    _wait_for_load_submit(worker)

    assert worker.worker is not None
    worker.worker.submit_load.assert_called_once()
    assert worker.build_connector_worker_meta() is None


@pytest.mark.parametrize("sync", [False, True])
def test_load_completion(sync: bool):
    """Sync loads are submitted expedited and waited on, skip
    finished_recving, and count as loads."""
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )

    worker.submit_loads_in_background(_load_metadata(11, sync=sync))
    if not sync:
        _wait_for_load_submit(worker)

    assert worker.worker is not None
    worker.worker.submit_load.assert_called_once()
    expedited = worker.worker.submit_load.call_args.kwargs.get("expedited", False)
    assert expedited == sync
    if sync:
        worker.worker.wait_loads.assert_called_once_with({11})
    else:
        worker.worker.wait_loads.assert_not_called()

    worker.worker.get_finished_loads.return_value = [
        TransferResult(job_id=11, success=True, transfer_size=64, transfer_time=0.5)
    ]
    assert worker.get_finished(set()) == (set(), set() if sync else {"req"})
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {11: 1}
    assert meta.transfer_stats.load.bytes == 64
    assert meta.transfer_stats.store.is_empty()


def test_bind_submits_loads_and_start_load_kv_does_not():
    """Loads go out in bind. start_load_kv only flushes stores."""
    connector = OffloadingConnector.__new__(OffloadingConnector)
    worker = MagicMock()
    connector.connector_worker = worker
    metadata = _load_metadata(11)

    connector.bind_connector_metadata(metadata)
    worker.submit_loads_in_background.assert_called_once_with(metadata)
    connector.start_load_kv(MagicMock())

    worker.submit_loads_in_background.assert_called_once_with(metadata)
    worker.submit_deferred_stores.assert_called_once_with()


def test_shutdown_closes_worker_if_background_submit_fails():
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )
    started = threading.Event()

    def _fail_submit(*_args, **_kwargs):
        started.set()
        raise RuntimeError("submit failed")

    assert worker.worker is not None
    worker.worker.submit_load.side_effect = _fail_submit
    worker.submit_loads_in_background(_load_metadata(11))
    assert started.wait(timeout=5)

    with pytest.raises(RuntimeError, match="submit failed"):
        worker.shutdown()
    worker.worker.shutdown.assert_called_once()


def test_async_load_submit_get_finished_does_not_join():
    """get_finished must return while a background submit_load is still running."""
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )
    started = threading.Event()
    release = threading.Event()

    def _blocked_submit(*_args, **_kwargs):
        started.set()
        assert release.wait(timeout=5)
        return True

    assert worker.worker is not None
    worker.worker.submit_load.side_effect = _blocked_submit

    worker.submit_loads_in_background(_load_metadata(11))
    assert started.wait(timeout=5)
    worker.worker.submit_load.assert_called_once()
    worker.worker.get_finished_loads.assert_not_called()

    assert worker.get_finished(set()) == (set(), set())
    assert worker.take_failed_recving() == set()
    worker.worker.get_finished_loads.assert_not_called()

    pending = [
        TransferResult(job_id=11, success=True, transfer_size=64, transfer_time=0.5)
    ]

    def _get_finished_loads():
        results = list(pending)
        pending.clear()
        return results

    release.set()
    worker.worker.get_finished_loads.side_effect = _get_finished_loads
    deadline = threading.Event()
    for _ in range(50):
        finished = worker.get_finished(set())
        if finished == (set(), {"req"}):
            break
        deadline.wait(0.05)
    else:
        raise AssertionError("load did not finish after submit completed")
    worker.worker.get_finished_loads.assert_called()


def test_get_finished_reports_load_reaped_before_later_submit():
    """A finished load must be reported while the next submit_load is blocked.

    The submit thread polls after each job. get_finished returns that earlier
    completion without waiting for the in-flight submit.
    """
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )
    second_started = threading.Event()
    release_second = threading.Event()
    pending = [
        TransferResult(job_id=11, success=True, transfer_size=64, transfer_time=0.5)
    ]

    def _submit(job_id, *_args, **_kwargs):
        if job_id == 12:
            second_started.set()
            assert release_second.wait(timeout=5)
        return True

    def _get_finished_loads():
        results = list(pending)
        pending.clear()
        return results

    assert worker.worker is not None
    worker.worker.submit_load.side_effect = _submit
    worker.worker.get_finished_loads.side_effect = _get_finished_loads

    worker.submit_loads_in_background(_load_metadata(11))
    _wait_for_load_submit(worker)

    worker.submit_loads_in_background(_load_metadata(12))
    assert second_started.wait(timeout=5)
    assert worker.get_finished(set()) == (set(), {"req"})
    assert not release_second.is_set()
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {11: 1}

    release_second.set()
    _wait_for_load_submit(worker)


def test_get_finished_reports_store_while_load_submit_is_blocked():
    """A finished store must be reported while a background submit_load runs."""
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )
    started = threading.Event()
    release = threading.Event()

    def _blocked_submit(*_args, **_kwargs):
        started.set()
        assert release.wait(timeout=5)
        return True

    assert worker.worker is not None
    worker.prepare_store_kv(_store_metadata(17))
    worker.submit_deferred_stores()
    worker.worker.submit_load.side_effect = _blocked_submit
    worker.submit_loads_in_background(_load_metadata(18))
    assert started.wait(timeout=5)

    worker.worker.get_finished_stores.return_value = [
        TransferResult(job_id=17, success=True, transfer_size=64, transfer_time=0.5)
    ]
    worker.get_finished(set())
    assert not release.is_set()
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {17: 1}

    release.set()
    _wait_for_load_submit(worker)


def test_background_submit_does_not_block_the_next_enqueue():
    """A later load step must return while the previous submit is still running."""
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )
    started = threading.Event()
    release = threading.Event()
    submitted: list[int] = []

    def _blocked_submit(job_id, *_args, **_kwargs):
        submitted.append(job_id)
        if job_id == 11:
            started.set()
            assert release.wait(timeout=5)
        return True

    assert worker.worker is not None
    worker.worker.submit_load.side_effect = _blocked_submit

    worker.submit_loads_in_background(_load_metadata(11))
    assert started.wait(timeout=5)
    worker.submit_loads_in_background(_load_metadata(12))
    assert submitted == [11]

    release.set()
    worker.shutdown()
    assert submitted == [11, 12]


def test_handle_preemptions_without_flush_does_not_wait_for_submit():
    """An empty preemption step must not join a background load submit."""
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )
    started = threading.Event()
    release = threading.Event()

    def _blocked_submit(*_args, **_kwargs):
        started.set()
        assert release.wait(timeout=5)
        return True

    assert worker.worker is not None
    worker.worker.submit_load.side_effect = _blocked_submit
    worker.submit_loads_in_background(_load_metadata(11))
    assert started.wait(timeout=5)

    finished = threading.Event()

    def _preempt() -> None:
        worker.handle_preemptions(_empty_metadata())
        finished.set()

    thread = threading.Thread(target=_preempt)
    thread.start()
    assert finished.wait(timeout=1)
    thread.join()

    release.set()
    worker.shutdown()


def test_load_submit_thread_uses_the_runner_device():
    """The submit thread must bind the runner's device, not the thread default."""
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )
    runner_ident = threading.get_ident()
    bound: list[int] = []
    submitted = threading.Event()

    def _current_device() -> int:
        # A new thread starts on the default device when every GPU is visible.
        return 1 if threading.get_ident() == runner_ident else 0

    def _set_device(index: int) -> None:
        bound.append(index)

    def _submit(*_args, **_kwargs):
        submitted.set()
        return True

    assert worker.worker is not None
    worker.worker.submit_load.side_effect = _submit
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.accelerator.is_available", return_value=False),
        patch("torch.accelerator.current_device_index", side_effect=_current_device),
        patch("torch.accelerator.set_device_index", side_effect=_set_device),
    ):
        worker.submit_loads_in_background(_load_metadata(11))
        assert submitted.wait(timeout=5)
        worker.shutdown()

    assert bound == [1]


def test_load_submit_thread_uses_the_runner_stream():
    """The submit thread must wait on the runner's stream, not its default."""
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )
    runner_ident = threading.get_ident()
    default_stream = object()
    runner_stream = object()
    thread_streams: dict[int, object] = {runner_ident: runner_stream}
    submitted = threading.Event()
    seen: list[object] = []

    def _current_stream() -> object:
        return thread_streams.get(threading.get_ident(), default_stream)

    def _set_stream(stream: object) -> None:
        thread_streams[threading.get_ident()] = stream

    def _submit(*_args, **_kwargs):
        seen.append(_current_stream())
        submitted.set()
        return True

    assert worker.worker is not None
    worker.worker.submit_load.side_effect = _submit
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.accelerator.is_available", return_value=True),
        patch("torch.accelerator.current_stream", side_effect=_current_stream),
        patch("torch.accelerator.set_stream", side_effect=_set_stream),
    ):
        worker.submit_loads_in_background(_load_metadata(11))
        assert submitted.wait(timeout=5)
        worker.shutdown()

    assert seen == [runner_stream]


def test_load_submit_setup_failure_does_not_block_the_next_flush():
    """A setup failure before the first batch must not leave a later wait stuck."""
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )

    def _fail_setup(_index: int) -> None:
        raise RuntimeError("device setup failed")

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.accelerator.current_device_index", return_value=1),
        patch("torch.accelerator.set_device_index", side_effect=_fail_setup),
    ):
        submit_error: BaseException | None = None
        try:
            worker.submit_loads_in_background(_load_metadata(11))
        except RuntimeError as error:
            submit_error = error

        finished = threading.Event()
        errors: list[BaseException] = []

        def _flush() -> None:
            metadata = _empty_metadata()
            metadata.jobs_to_flush = {11}
            try:
                worker.handle_preemptions(metadata)
            except BaseException as error:
                errors.append(error)
            finally:
                finished.set()

        thread = threading.Thread(target=_flush, daemon=True)
        thread.start()
        assert finished.wait(timeout=1)
        thread.join(timeout=1)

    raised = submit_error or (errors[0] if errors else None)
    assert isinstance(raised, RuntimeError)
    assert "device setup failed" in str(raised)
    stopped = threading.Event()

    def _shutdown() -> None:
        try:
            worker.shutdown()
        except RuntimeError:
            pass
        finally:
            stopped.set()

    threading.Thread(target=_shutdown, daemon=True).start()
    assert stopped.wait(timeout=1)


def test_deferred_store_does_not_wait_for_a_slow_load_submit():
    """An empty flush must submit a deferred store without joining submit_load."""
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )
    started = threading.Event()
    release = threading.Event()

    def _blocked_submit(*_args, **_kwargs):
        started.set()
        assert release.wait(timeout=5)
        return True

    assert worker.worker is not None
    worker.worker.submit_load.side_effect = _blocked_submit
    worker.prepare_store_kv(_store_metadata(14))
    worker.submit_loads_in_background(_load_metadata(11))
    assert started.wait(timeout=5)

    finished = threading.Event()

    def _flush_stores() -> None:
        worker.handle_preemptions(_empty_metadata())
        finished.set()

    thread = threading.Thread(target=_flush_stores, daemon=True)
    thread.start()
    try:
        assert finished.wait(timeout=1)
        thread.join(timeout=1)
        worker.worker.submit_store.assert_called_once()
    finally:
        release.set()
        worker.shutdown()


def test_store_flush_does_not_wait_for_an_unrelated_load_submit():
    """A store-only flush must fence that store without joining submit_load."""
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )
    started = threading.Event()
    release = threading.Event()

    def _blocked_submit(*_args, **_kwargs):
        started.set()
        assert release.wait(timeout=5)
        return True

    assert worker.worker is not None
    worker.worker.submit_load.side_effect = _blocked_submit
    worker.submit_loads_in_background(_load_metadata(11))
    assert started.wait(timeout=5)

    finished = threading.Event()

    def _flush_store() -> None:
        worker.handle_preemptions(_store_metadata(51, jobs_to_flush={51}))
        finished.set()

    thread = threading.Thread(target=_flush_store, daemon=True)
    thread.start()
    try:
        assert finished.wait(timeout=1)
        thread.join(timeout=1)
        worker.worker.submit_store.assert_called_once()
        worker.worker.make_compute_wait_stores.assert_called_once_with({51})
    finally:
        release.set()
        worker.shutdown()


def test_load_flush_waits_until_that_load_is_submitted():
    """A flush that names a load must wait until that load is submitted."""
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )
    started = threading.Event()
    release = threading.Event()

    def _blocked_submit(*_args, **_kwargs):
        started.set()
        assert release.wait(timeout=5)
        return True

    assert worker.worker is not None
    worker.worker.submit_load.side_effect = _blocked_submit
    worker.submit_loads_in_background(_load_metadata(11))
    assert started.wait(timeout=5)

    finished = threading.Event()

    def _flush_load() -> None:
        metadata = _empty_metadata()
        metadata.jobs_to_flush = {11}
        worker.handle_preemptions(metadata)
        finished.set()

    thread = threading.Thread(target=_flush_load, daemon=True)
    thread.start()
    try:
        assert not finished.wait(timeout=0.3)
        release.set()
        assert finished.wait(timeout=2)
        thread.join(timeout=1)
        worker.worker.make_compute_wait_loads.assert_called_once_with({11})
    finally:
        release.set()
        worker.shutdown()


def test_shutdown_stops_the_submit_thread_if_the_submit_wait_fails():
    """Shutdown must stop the submit thread and rethrow a submit failure."""
    worker, _ = _make_worker(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )
    started = threading.Event()

    def _fail_submit(*_args, **_kwargs):
        started.set()
        raise RuntimeError("submit failed")

    assert worker.worker is not None
    worker.worker.submit_load.side_effect = _fail_submit
    before = {thread.ident for thread in threading.enumerate()}
    worker.submit_loads_in_background(_load_metadata(11))
    assert started.wait(timeout=5)
    submit_thread = next(
        thread
        for thread in threading.enumerate()
        if thread.name == "kv-load-submit" and thread.ident not in before
    )

    with pytest.raises(RuntimeError, match="submit failed"):
        worker.shutdown()

    submit_thread.join(timeout=1)
    assert not submit_thread.is_alive()


def test_start_load_kv_flushes_stores_when_there_are_no_loads():
    connector = OffloadingConnector.__new__(OffloadingConnector)
    worker = MagicMock()
    connector.connector_worker = worker
    metadata = _empty_metadata()

    connector.bind_connector_metadata(metadata)
    connector.start_load_kv(MagicMock())

    worker.submit_deferred_stores.assert_called_once_with()


def _kv_cache_config(num_groups: int) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[MagicMock() for _ in range(num_groups)],
    )


def _failed(job_id: int) -> list[TransferResult]:
    return [TransferResult(job_id=job_id, success=False)]


def test_failed_store_is_dropped_and_still_completes():
    """A failed store is a future cache miss, not an error.

    It must still be marked completed, or the scheduler's per-job pending
    count never reaches zero, and marked failed so it is not published.
    """
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.prepare_store_kv(_store_metadata(11))
    worker.submit_deferred_stores()
    worker.worker.get_finished_stores.return_value = _failed(11)

    finished_sending, finished_recving = worker.get_finished(set())

    assert finished_sending == set()
    assert finished_recving == set()
    assert worker.take_failed_recving() == set()
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {11: 1}
    assert meta.failed_jobs == {11}


def test_failed_load_fails_its_request():
    """A failed load leaves undefined KV in its destination blocks.

    The request is reported as finished, per the base contract, and as failed,
    which the scheduler handles for any number of KV cache groups.
    """
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.submit_loads_in_background(_load_metadata(12))
    _wait_for_load_submit(worker)
    worker.worker.get_finished_loads.return_value = _failed(12)

    _, finished_recving = worker.get_finished(set())

    assert finished_recving == {"req"}
    assert worker.take_failed_recving() == set()
    assert worker.get_block_ids_with_load_errors() == {0}
    assert worker.get_block_ids_with_load_errors() == set()
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {12: 1}
    assert meta.failed_jobs == {12}


def test_failed_sync_load_raises():
    """A sync load's request already ran on the KV it was meant to load."""
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.submit_loads_in_background(_load_metadata(13, sync=True))
    worker.worker.get_finished_loads.return_value = _failed(13)

    with pytest.raises(RuntimeError, match="sync load job 13 failed"):
        worker.get_finished(set())


def test_store_submit_rejected_marks_it_failed():
    """A direction that stopped taking work must not trip the connector's assert."""
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.prepare_store_kv(_store_metadata(14))
    worker.worker.submit_store.return_value = False

    worker.submit_deferred_stores()

    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {14: 1}
    assert meta.failed_jobs == {14}


def test_rejected_load_stays_failed_if_drained_before_the_next_poll():
    """Draining load errors before get_finished must not hide the rejection."""
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.worker.submit_load.return_value = False
    worker.worker.get_finished_loads.return_value = []

    worker.submit_loads_in_background(_load_metadata(15))
    _wait_for_load_submit(worker)
    assert worker.get_block_ids_with_load_errors() == {0}

    _, finished_recving = worker.get_finished(set())
    assert finished_recving == {"req"}
    assert worker.get_block_ids_with_load_errors() == {0}


def test_async_load_submit_rejected_fails_its_request():
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.worker.submit_load.return_value = False
    worker.worker.get_finished_loads.return_value = []

    worker.submit_loads_in_background(_load_metadata(15))
    _wait_for_load_submit(worker)

    _, finished_recving = worker.get_finished(set())
    assert finished_recving == {"req"}
    assert worker.take_failed_recving() == set()
    assert worker.get_block_ids_with_load_errors() == {0}
    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {15: 1}
    assert meta.failed_jobs == {15}


def test_sync_load_submit_rejected_raises():
    """A sync load's request runs this step, so a rejection must fail loudly."""
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.worker.submit_load.return_value = False

    with pytest.raises(RuntimeError, match="sync load job 16 failed"):
        worker.submit_loads_in_background(_load_metadata(16, sync=True))


def test_fatal_store_is_reported_as_fatal():
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.prepare_store_kv(_store_metadata(17))
    worker.submit_deferred_stores()
    worker.worker.get_finished_stores.return_value = [
        TransferResult(job_id=17, success=False, fatal=True)
    ]

    worker.get_finished(set())

    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.failed_jobs == {17}
    assert meta.fatal_jobs == {17}


def test_fatal_load_is_terminal():
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.submit_loads_in_background(_load_metadata(18))
    _wait_for_load_submit(worker)
    worker.worker.get_finished_loads.return_value = [
        TransferResult(job_id=18, success=False, fatal=True)
    ]

    with pytest.raises(RuntimeError, match="load job 18 failed fatally"):
        worker.get_finished(set())


def test_async_load_failure_with_multiple_groups_uses_failed_recving():
    worker, _ = _make_worker(_kv_cache_config(2))
    worker.submit_loads_in_background(_load_metadata(20))
    _wait_for_load_submit(worker)
    worker.worker.get_finished_loads.return_value = _failed(20)

    _, finished_recving = worker.get_finished(set())

    assert finished_recving == {"req"}
    assert worker.take_failed_recving() == {"req"}
    assert worker.get_block_ids_with_load_errors() == set()


def test_get_finished_skips_the_poll_when_no_load_is_outstanding():
    """A step with nothing left to reap must not wait for the submit thread."""
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.worker.get_finished_loads.return_value = [
        TransferResult(job_id=11, success=True, transfer_size=64, transfer_time=0.5)
    ]
    worker.submit_loads_in_background(_load_metadata(11))
    _wait_for_load_submit(worker)
    assert worker.get_finished(set()) == (set(), {"req"})
    polls = worker.worker.get_finished_loads.call_count

    assert worker.get_finished(set()) == (set(), set())

    assert worker.worker.get_finished_loads.call_count == polls


def test_load_failure_is_not_drained_before_its_completion():
    """A failure must reach the scheduler together with its finished_recving."""
    worker, _ = _make_worker(_kv_cache_config(2))
    results: list[list[TransferResult]] = [[], [], _failed(20)]
    worker.worker.get_finished_loads.side_effect = lambda: (
        results.pop(0) if results else []
    )
    worker.submit_loads_in_background(_load_metadata(20))
    _wait_for_load_submit(worker)

    # Nothing reported yet, so draining failures finds nothing.
    assert worker.get_finished(set()) == (set(), set())
    assert worker.take_failed_recving() == set()

    # The failure lands with the completion in one output, not a later one.
    _, finished_recving = worker.get_finished(set())

    assert finished_recving == {"req"}
    assert worker.take_failed_recving() == {"req"}


def test_load_failure_drained_early_still_rides_its_completion():
    """Draining the failure first must not make the next poll a success."""
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.worker.get_finished_loads.return_value = _failed(21)
    worker.submit_loads_in_background(_load_metadata(21))
    _wait_for_load_submit(worker)

    # Another call drains the report, and its failure, before get_finished.
    assert worker.get_block_ids_with_load_errors() == {0}

    _, finished_recving = worker.get_finished(set())

    assert finished_recving == {"req"}
    assert worker.get_block_ids_with_load_errors() == {0}


def test_offloading_connector_worker_accepts_plugin_spec_default_layout():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        OffloadingConnectorWorker,
    )

    spec = BareExternalOffloadingSpec(_offloading_config(rank=1))

    OffloadingConnectorWorker(
        spec=spec,
        vllm_config=_single_rank_vllm_config(NUM_KV_HEADS),
        kv_cache_config=KVCacheConfig(
            num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
        ),
    )

    assert spec.replicated_layout is False


@pytest.mark.parametrize("backend", ATTN_BACKENDS)
def test_register_kv_caches(backend):
    """Test register_kv_caches with multiple groups covering all layer types.

    Creates one FullAttention group, one MLA group, one Mamba group, and
    one Mamba-padded group. Each group has GROUP_SIZE layers.

    KVCacheTensors mirror the real allocation in kv_cache_utils.py: each group is one
    run of the shared allocation starting at offset 0, so layer i of every group
    aliases the same bytes.

    Verifies that the canonicalized CanonicalKVCaches has the correct
    block tensors, tensor_idx references, and page sizes across all groups.
    """
    from vllm.v1.attention.backend import AttentionBackend
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerBackend,
    )
    from vllm.v1.worker.utils import AttentionGroup

    MLA_HEAD_SIZE = NUM_KV_HEADS * HEAD_SIZE * 2

    # padded mamba (missing HEAD_SIZE)
    CONV_STATE_SHAPE = (BLOCK_SIZE * NUM_KV_HEADS, HEAD_SIZE)
    UNALIGNED_SSM_STATE_SHAPE = (BLOCK_SIZE * NUM_KV_HEADS - 1, HEAD_SIZE)

    PAGE_SIZE_BYTES = 2 * BLOCK_SIZE * NUM_KV_HEADS * HEAD_SIZE * get_dtype_size(DTYPE)
    unaligned_mamba_page_size = PAGE_SIZE_BYTES - HEAD_SIZE * get_dtype_size(DTYPE)

    # unpadded mamba (fills page exactly)
    ALIGNED_SSM_STATE_SHAPE = (BLOCK_SIZE * NUM_KV_HEADS, HEAD_SIZE)

    backend_cls = AttentionBackendEnum[backend].get_class()
    indexer_backend_cls = cast(type[AttentionBackend], DeepseekV32IndexerBackend)

    attn_spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    mla_spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=MLA_HEAD_SIZE,
        dtype=DTYPE,
    )
    unaligned_mamba_spec = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=(CONV_STATE_SHAPE, UNALIGNED_SSM_STATE_SHAPE),
        dtypes=(DTYPE, DTYPE),
        page_size_padded=PAGE_SIZE_BYTES,
    )
    aligned_mamba_spec = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=(CONV_STATE_SHAPE, ALIGNED_SSM_STATE_SHAPE),
        dtypes=(DTYPE, DTYPE),
        page_size_padded=PAGE_SIZE_BYTES,
    )

    assert attn_spec.page_size_bytes == PAGE_SIZE_BYTES
    assert mla_spec.page_size_bytes == PAGE_SIZE_BYTES
    assert unaligned_mamba_spec.page_size_bytes == PAGE_SIZE_BYTES
    assert aligned_mamba_spec.page_size_bytes == PAGE_SIZE_BYTES

    GROUP_SIZE = 3

    # -- Build per-group layer info ----------------------------------------
    layer_idx = 0

    attn_layer_names = []
    for _ in range(GROUP_SIZE):
        attn_layer_names.append(f"model.layers.{layer_idx}.self_attn")
        layer_idx += 1

    mla_layer_names = []
    for _ in range(GROUP_SIZE):
        mla_layer_names.append(f"model.layers.{layer_idx}.self_attn")
        layer_idx += 1

    unaligned_mamba_layer_names = []
    for _ in range(GROUP_SIZE):
        unaligned_mamba_layer_names.append(f"model.layers.{layer_idx}.mamba_unpadded")
        layer_idx += 1

    aligned_mamba_layer_names = []
    for _ in range(GROUP_SIZE - 1):
        aligned_mamba_layer_names.append(f"model.layers.{layer_idx}.mamba_padded")
        layer_idx += 1

    layer_groups = [
        attn_layer_names,
        mla_layer_names,
        unaligned_mamba_layer_names,
        aligned_mamba_layer_names,
    ]

    kv_cache_tensors: list[KVCacheTensor] = [
        KVCacheTensor(
            size=PAGE_SIZE_BYTES * NUM_BLOCKS * GROUP_SIZE,
            layers=group_layer_names,
            layer_stride=PAGE_SIZE_BYTES * NUM_BLOCKS,
            block_stride=PAGE_SIZE_BYTES,
        )
        for group_layer_names in layer_groups
    ]

    kv_cache_groups = [
        make_kv_cache_group(attn_layer_names, attn_spec),
        make_kv_cache_group(mla_layer_names, mla_spec),
        make_kv_cache_group(unaligned_mamba_layer_names, unaligned_mamba_spec),
        make_kv_cache_group(aligned_mamba_layer_names, aligned_mamba_spec),
    ]

    attn_groups = [
        [
            AttentionGroup(
                backend=backend_cls,
                layer_names=attn_layer_names,
                kv_cache_spec=attn_spec,
                kv_cache_group_id=0,
            ),
            AttentionGroup(
                backend=indexer_backend_cls,
                layer_names=mla_layer_names,
                kv_cache_spec=mla_spec,
                kv_cache_group_id=1,
            ),
            AttentionGroup(
                backend=indexer_backend_cls,  # unused for mamba
                layer_names=unaligned_mamba_layer_names,
                kv_cache_spec=unaligned_mamba_spec,
                kv_cache_group_id=2,
            ),
            AttentionGroup(
                backend=indexer_backend_cls,  # unused for mamba
                layer_names=aligned_mamba_layer_names,
                kv_cache_spec=aligned_mamba_spec,
                kv_cache_group_id=3,
            ),
        ]
    ]

    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=kv_cache_groups,
    )

    kv_caches = _allocate_kv_caches(
        kv_cache_config,
        attn_groups,
        device=torch.device(f"{DEVICE_TYPE}:0"),
    )

    worker, spec = _make_worker(kv_cache_config)
    worker.register_kv_caches(kv_caches)

    canonical = spec.get_worker.call_args[0][0]
    assert isinstance(canonical, CanonicalKVCaches)

    # -- Expected block tensors ----------------------------------------------
    # All tensors have the same padded page size (PAGE_SIZE_BYTES).
    # Tensor 0: shared by attn[0], mla[0], mamba_unaligned[0], mamba_aligned[0]
    # Tensor 1: shared by attn[1], mla[1], mamba_unaligned[1], mamba_aligned[1]
    # Tensor 2: shared by attn[2], mla[2], mamba_unaligned[2]
    #           (mamba_aligned has only GROUP_SIZE-1 = 2 layers)
    expected_tensors = [
        (NUM_BLOCKS, PAGE_SIZE_BYTES),
        (NUM_BLOCKS, PAGE_SIZE_BYTES),
        (NUM_BLOCKS, PAGE_SIZE_BYTES),
    ]

    # -- Expected group data refs (order matches kv_cache_groups) -------------
    ref = CanonicalKVCacheRef
    expected_group_refs = [
        # attn group: layers attn[0..2] → tensors 0,1,2 with full page size
        [
            ref(tensor_idx=0, page_size_bytes=PAGE_SIZE_BYTES),
            ref(tensor_idx=1, page_size_bytes=PAGE_SIZE_BYTES),
            ref(tensor_idx=2, page_size_bytes=PAGE_SIZE_BYTES),
        ],
        # mla group: layers mla[0..2] → tensors 0,1,2 with full page size
        [
            ref(tensor_idx=0, page_size_bytes=PAGE_SIZE_BYTES),
            ref(tensor_idx=1, page_size_bytes=PAGE_SIZE_BYTES),
            ref(tensor_idx=2, page_size_bytes=PAGE_SIZE_BYTES),
        ],
        # unaligned mamba group: layers [0..2] → tensors 0,1,2 with unaligned page
        [
            ref(tensor_idx=0, page_size_bytes=unaligned_mamba_page_size),
            ref(tensor_idx=1, page_size_bytes=unaligned_mamba_page_size),
            ref(tensor_idx=2, page_size_bytes=unaligned_mamba_page_size),
        ],
        # aligned mamba group: layers [0..1] → tensors 0,1 with full page size
        [
            ref(tensor_idx=0, page_size_bytes=PAGE_SIZE_BYTES),
            ref(tensor_idx=1, page_size_bytes=PAGE_SIZE_BYTES),
        ],
    ]

    # Verify block tensors
    assert len(canonical.tensors) == len(expected_tensors)
    for block_tensor, (exp_num_blocks, exp_page_size) in zip(
        canonical.tensors, expected_tensors
    ):
        tensor = block_tensor.tensor
        assert tensor.dtype == torch.int8
        assert tensor.shape == (exp_num_blocks, exp_page_size)
        assert block_tensor.page_size_bytes == exp_page_size

    # Verify group data refs
    assert len(canonical.group_data_refs) == len(expected_group_refs)
    for actual_refs, exp_refs in zip(canonical.group_data_refs, expected_group_refs):
        assert len(actual_refs) == len(exp_refs)
        for actual, expected in zip(actual_refs, exp_refs):
            assert actual.tensor_idx == expected.tensor_idx
            assert actual.page_size_bytes == expected.page_size_bytes
            # Every layer gets a canonical mapping, certified or opaque
            assert actual.mapping is not None


def test_register_packed_kv_caches_skips_scratch_group():
    attn_spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    page = attn_spec.page_size_bytes
    layers = ["layer0", "layer1"]
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[
            KVCacheTensor(
                size=2 * page * NUM_BLOCKS,
                layers=layers,
                layer_stride=page,
                block_stride=2 * page,
            )
        ],
        kv_cache_groups=[
            make_kv_cache_group(layers, attn_spec),
            make_kv_cache_group(
                ["scratch"],
                AttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=DTYPE),
                CircularBufferManager,
            ),
        ],
    )
    kv_caches = _allocate_kv_caches(
        kv_cache_config, [], device=torch.device(f"{DEVICE_TYPE}:0")
    )
    worker, spec = _make_worker(kv_cache_config)
    worker.register_kv_caches(kv_caches)

    canonical = spec.get_worker.call_args[0][0]
    assert len(canonical.tensors) == 1
    assert canonical.tensors[0].tensor.shape == (NUM_BLOCKS, 2 * page)
    assert canonical.group_data_refs == [[CanonicalKVCacheRef(0, 2 * page)]]


def test_register_split_padded_pages_raises():
    """Offloading reads each page's payload from its start, which a padded page
    split into kernel blocks does not keep: its padding sits after every
    kernel block."""
    from vllm.v1.worker.utils import allocate_kv_cache

    unpadded = AttentionSpec(
        block_size=4 * BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    ).page_size_bytes
    spec = AttentionSpec(
        block_size=4 * BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
        page_size_padded=unpadded + 4 * 64,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[
            KVCacheTensor(
                size=spec.page_size_bytes * NUM_BLOCKS,
                layers=["layer0"],
                layer_stride=spec.page_size_bytes * NUM_BLOCKS,
                block_stride=spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[make_kv_cache_group(["layer0"], spec)],
    )
    kv_caches = allocate_kv_cache(
        kv_cache_config,
        torch.device(f"{DEVICE_TYPE}:0"),
        KVCacheLayout.LBNHC,
        [BLOCK_SIZE],
    )
    worker, _ = _make_worker(kv_cache_config)
    with pytest.raises(NotImplementedError, match="split into kernel blocks"):
        worker.register_kv_caches(kv_caches)


def _assert_registers_whole_blocks(
    kv_cache_config: KVCacheConfig, layout: KVCacheLayout
) -> None:
    """Row b of the registered tensors holds every byte of block b of every
    layer and nothing else."""
    from vllm.v1.worker.utils import allocate_kv_cache

    kv_caches = allocate_kv_cache(
        kv_cache_config, torch.device(f"{DEVICE_TYPE}:0"), layout, [BLOCK_SIZE]
    )
    worker, offloading_spec = _make_worker(kv_cache_config)
    worker.register_kv_caches(kv_caches)

    canonical = offloading_spec.get_worker.call_args[0][0]
    for canonical_tensor in canonical.tensors:
        canonical_tensor.tensor[3] = 1
    for cache in kv_caches.values():
        assert (cache[3] != 0).all()
        assert not cache[:3].any() and not cache[4:].any()


@pytest.mark.parametrize("layout", list(KVCacheLayout))
def test_register_kv_caches_covers_whole_page(layout):
    """Registration covers whole blocks whichever dim order the layout uses."""
    from vllm.v1.kv_cache_interface import compute_layout_strides

    spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    layers = ["layer0", "layer1"]
    layer_stride, block_stride, *_ = compute_layout_strides(
        spec, NUM_BLOCKS, len(layers), layout
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[
            KVCacheTensor(
                size=len(layers) * spec.page_size_bytes * NUM_BLOCKS,
                layers=layers,
                layer_stride=layer_stride,
                block_stride=block_stride,
            )
        ],
        kv_cache_groups=[make_kv_cache_group(layers, spec)],
    )
    _assert_registers_whole_blocks(kv_cache_config, layout)


def test_register_kv_caches_with_block_stride_past_page():
    """Layers whose block stride is aligned past their page still each own
    their block slots, so every layer is offloaded, not the first one's slots
    as if the layers were packed into them."""
    spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    stride = 3 * spec.page_size_bytes // 2
    spec = replace(spec, block_stride_alignment=stride)
    layers = ["layer0", "layer1"]
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[
            KVCacheTensor(
                size=len(layers) * stride * NUM_BLOCKS,
                layers=layers,
                layer_stride=stride * NUM_BLOCKS,
                block_stride=stride,
            )
        ],
        kv_cache_groups=[make_kv_cache_group(layers, spec)],
    )
    _assert_registers_whole_blocks(kv_cache_config, KVCacheLayout.LBNHC)


@pytest.mark.parametrize("backend", ATTN_BACKENDS)
def test_register_kv_caches_uniform_type(backend):
    """Test register_kv_caches with a group whose layer layouts differ.

    Two attention layers use the same backend but different num_kv_heads,
    giving them different per-layer page sizes. Each has its own
    KVCacheTensor and they share one KV cache group.
    Verifies that each layer gets the correct tensor_idx and
    page_size_bytes in its block data ref.
    """
    from vllm.v1.worker.utils import AttentionGroup

    backend_cls = AttentionBackendEnum[backend].get_class()

    layer_a = "model.layers.0.self_attn"
    layer_b = "model.layers.1.self_attn"
    spec_a = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    spec_b = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS * 2,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    assert spec_a.page_size_bytes != spec_b.page_size_bytes

    # The group packs its two layers densely, one run each as their pages differ:
    # layer_a occupies the first page of every block, layer_b the rest.
    window = spec_a.page_size_bytes + spec_b.page_size_bytes
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[
            KVCacheTensor(
                size=window * NUM_BLOCKS,
                layers=[layer_a],
                layer_stride=spec_a.page_size_bytes * NUM_BLOCKS,
                block_stride=spec_a.page_size_bytes,
            ),
            KVCacheTensor(
                size=window * NUM_BLOCKS,
                layers=[layer_b],
                layer_stride=spec_b.page_size_bytes * NUM_BLOCKS,
                block_stride=spec_b.page_size_bytes,
                offset=spec_a.page_size_bytes * NUM_BLOCKS,
            ),
        ],
        kv_cache_groups=[
            make_kv_cache_group_from_specs({layer_a: spec_a, layer_b: spec_b})
        ],
    )

    attn_groups = [
        [
            AttentionGroup(
                backend=backend_cls,
                layer_names=[layer_a],
                kv_cache_spec=spec_a,
                kv_cache_group_id=0,
            ),
            AttentionGroup(
                backend=backend_cls,
                layer_names=[layer_b],
                kv_cache_spec=spec_b,
                kv_cache_group_id=0,
            ),
        ]
    ]

    kv_caches = _allocate_kv_caches(
        kv_cache_config,
        attn_groups,
        device=torch.device(f"{DEVICE_TYPE}:0"),
    )

    worker, spec = _make_worker(kv_cache_config)
    worker.register_kv_caches(kv_caches)

    canonical = spec.get_worker.call_args[0][0]
    assert isinstance(canonical, CanonicalKVCaches)

    for block_tensor in canonical.tensors:
        assert block_tensor.tensor.dtype == torch.int8

    # Single group with refs from both layers
    assert len(canonical.group_data_refs) == 1
    group_refs = canonical.group_data_refs[0]
    assert len(group_refs) == 2

    assert len(canonical.tensors) == 2
    assert canonical.tensors[0].page_size_bytes == spec_a.page_size_bytes
    assert canonical.tensors[1].page_size_bytes == spec_b.page_size_bytes
    assert canonical.tensors[0].tensor.shape == (NUM_BLOCKS, spec_a.page_size_bytes)
    assert canonical.tensors[1].tensor.shape == (NUM_BLOCKS, spec_b.page_size_bytes)

    for ref, expected_tensor_idx, expected_spec in (
        (group_refs[0], 0, spec_a),
        (group_refs[1], 1, spec_b),
    ):
        assert ref.tensor_idx == expected_tensor_idx
        assert ref.page_size_bytes == expected_spec.page_size_bytes
        assert ref.mapping is not None

    # Only layer_a matches the model's total KV head count, so layer_b gets an
    # opaque mapping rather than a certified, parallelism-agnostic one
    layer_a_mapping = group_refs[0].mapping
    layer_b_mapping = group_refs[1].mapping
    assert layer_a_mapping is not None
    assert layer_b_mapping is not None
    assert layer_a_mapping.parallelism_agnostic
    assert not layer_b_mapping.parallelism_agnostic


def _cpu_worker(worker, runtime=None):
    from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint
    from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker

    endpoint = LocalCPUEndpoint(
        kv_caches=worker._kv_caches,
        blocks_per_chunk=1,
        num_cpu_chunks=NUM_BLOCKS,
        runtime=runtime,
    )
    return CPUOffloadingWorker(endpoint=endpoint)


def test_make_compute_wait_stays_on_its_own_direction():
    """Store and load fences must not enter the other direction's handlers."""
    from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime

    connector_worker, _ = _make_worker(_kv_cache_config(1))
    worker = _cpu_worker(connector_worker, runtime=MagicMock(spec=DeviceRuntime))
    worker._store_handler.make_compute_wait = MagicMock()
    worker._load_handler.make_compute_wait = MagicMock()
    worker._expedited_load_handler.make_compute_wait = MagicMock()

    worker.make_compute_wait_stores({3})
    worker._store_handler.make_compute_wait.assert_called_once_with({3})
    worker._load_handler.make_compute_wait.assert_not_called()
    worker._expedited_load_handler.make_compute_wait.assert_not_called()

    worker.make_compute_wait_loads({4})
    worker._load_handler.make_compute_wait.assert_called_once_with({4})
    worker._expedited_load_handler.make_compute_wait.assert_called_once_with({4})
    worker._store_handler.make_compute_wait.assert_called_once_with({3})


def test_a_flush_makes_compute_wait_on_the_device_and_not_the_host():
    worker, _ = _make_worker(_kv_cache_config(1))
    metadata = _store_metadata(25)
    metadata.jobs_to_flush = {25}

    worker.handle_preemptions(metadata)

    assert worker.worker is not None
    worker.worker.make_compute_wait_stores.assert_called_once_with({25})
    worker.worker.wait_stores.assert_not_called()


def test_the_flush_copy_goes_out_before_the_background_ones():
    """A flush copy must not queue behind work submitted earlier."""
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.prepare_store_kv(_store_metadata(60))
    metadata = _store_metadata(61)
    metadata.jobs_to_flush = {61}

    worker.handle_preemptions(metadata)

    assert worker.worker is not None
    submitted = [c.args[0] for c in worker.worker.submit_store.call_args_list]
    assert submitted == [61, 60]


def test_no_flush_submits_the_deferred_stores_without_a_wait():
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.prepare_store_kv(_store_metadata(70))
    meta = _store_metadata(71)

    worker.handle_preemptions(meta)

    assert worker.worker is not None
    assert [c.args[0] for c in worker.worker.submit_store.call_args_list] == [70]
    assert list(meta.store_jobs) == [71]
    worker.worker.make_compute_wait_stores.assert_not_called()
    worker.worker.make_compute_wait_loads.assert_not_called()

    worker.prepare_store_kv(meta)
    worker.handle_preemptions(_empty_metadata())
    assert [c.args[0] for c in worker.worker.submit_store.call_args_list] == [70, 71]


def test_a_flushed_load_job_makes_compute_wait():
    """A cache reset and a preempted sync load put load ids in jobs_to_flush."""
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.submit_loads_in_background(_load_metadata(77))
    _wait_for_load_submit(worker)
    metadata = _empty_metadata()
    metadata.jobs_to_flush = {77}

    worker.handle_preemptions(metadata)

    assert worker.worker is not None
    worker.worker.make_compute_wait_loads.assert_called_once_with({77})
    worker.worker.wait_loads.assert_not_called()


def test_make_compute_wait_covers_only_the_flush_jobs():
    worker, _ = _make_worker(_kv_cache_config(1))
    worker.prepare_store_kv(_store_metadata(50))
    metadata = _store_metadata(51)
    metadata.jobs_to_flush = {51}

    worker.handle_preemptions(metadata)

    assert worker.worker is not None
    worker.worker.make_compute_wait_stores.assert_called_once_with({51})


@pytest.mark.parametrize(
    ("jobs_to_flush", "expected"),
    [
        ({59, 60, 62}, [("wait", {59}), ("submit", 62), ("wait", {60, 62})]),
        ({60, 62}, [("submit", 62), ("wait", {60, 62})]),
        ({58, 60, 62}, [("wait", {58}), ("submit", 62), ("wait", {60, 62})]),
    ],
    ids=["async-load", "stores-only", "sync-load"],
)
def test_flushed_loads_are_fenced_before_current_stores(
    jobs_to_flush: set[int], expected: list[tuple[str, object]]
):
    """Submit flushed stores in order and leave background stores until last."""
    worker, _ = _make_worker(_kv_cache_config(1))
    events: list[tuple[str, object]] = []
    assert worker.worker is not None
    worker.worker.submit_store.side_effect = lambda job_id, *_: (
        events.append(("submit", job_id)) or True
    )

    def record_wait(job_ids: set[int]) -> None:
        events.append(("wait", set(job_ids)))

    worker.worker.make_compute_wait_loads.side_effect = record_wait
    worker.worker.make_compute_wait_stores.side_effect = record_wait

    worker.submit_loads_in_background(_load_metadata(58, sync=True))
    worker.submit_loads_in_background(_load_metadata(59, sync=False))
    _wait_for_load_submit(worker)
    worker.prepare_store_kv(_store_metadata(60))
    worker.prepare_store_kv(_store_metadata(61))
    worker.handle_preemptions(_store_metadata(62, jobs_to_flush=jobs_to_flush))

    assert events == [("submit", 60), *expected, ("submit", 61)]


@pytest.mark.parametrize(
    ("jobs_to_flush", "expected_events"),
    [
        ({62}, [("submit_store", 62), ("compute_wait", {62}), ("submit_store", 63)]),
        (None, [("submit_store", 62), ("submit_store", 63)]),
    ],
)
def test_preemption_stores_submit_in_handle_preemptions(
    jobs_to_flush: set[int] | None,
    expected_events: list[tuple[str, object]],
):
    worker, _ = _make_worker(
        _kv_cache_config(1), store_triggers=(StoreTrigger.ON_PREEMPTION,)
    )
    events: list[tuple[str, object]] = []
    assert worker.worker is not None
    worker.worker.submit_store.side_effect = lambda job_id, *_: (
        events.append(("submit_store", job_id)) or True
    )
    worker.worker.make_compute_wait_stores.side_effect = lambda job_ids: events.append(
        ("compute_wait", set(job_ids))
    )

    meta = _store_metadata(62, jobs_to_flush=jobs_to_flush)
    meta.store_jobs.update(_store_metadata(63, src_block_id=1).store_jobs)

    worker.handle_preemptions(meta)
    assert events == expected_events
    assert meta.store_jobs == {}
    worker.prepare_store_kv(meta)
    assert worker._unsubmitted_store_jobs == []

    # Later reuse fences background store 63 once without resubmitting it.
    events.clear()
    later = _empty_metadata()
    later.jobs_to_flush = {63}
    worker.handle_preemptions(later)
    assert events == [("compute_wait", {63})]


def test_preemption_non_writer_acks_in_handle_preemptions():
    non_writer, _ = _make_worker(
        _kv_cache_config(1),
        replicated_layout=True,
        rank=1,
        store_triggers=(StoreTrigger.ON_PREEMPTION,),
    )
    meta = _store_metadata(80)
    non_writer.handle_preemptions(meta)
    assert non_writer.worker is not None
    non_writer.worker.submit_store.assert_not_called()
    assert meta.store_jobs == {}
    wmeta = non_writer.build_connector_worker_meta()
    assert wmeta is not None and wmeta.completed_jobs == {80: 1}


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_preemption_store_runs_async_and_fences_on_later_reuse():
    """Flushed urgent stores fence compute before overwrite, and background
    preemption stores submitted in handle_preemptions() preserve source bytes
    when fenced on a later step's reuse."""
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

    connector_worker, _ = _make_worker(
        _kv_cache_config(1), store_triggers=(StoreTrigger.ON_PREEMPTION,)
    )
    worker = _cpu_worker(connector_worker)
    connector_worker.worker = worker
    try:
        kv_tensor = connector_worker._kv_caches.tensors[0].tensor
        kv_tensor[1].fill_(33)  # urgent reused block
        kv_tensor[2].fill_(44)  # background block reused on a later step
        kv_tensor[3].zero_()
        kv_tensor[4].zero_()

        metadata = _store_metadata(
            1, src_block_id=1, dst_spec=CPULoadStoreSpec([0]), jobs_to_flush={1}
        )
        metadata.store_jobs.update(
            _store_metadata(
                2, src_block_id=2, dst_spec=CPULoadStoreSpec([1])
            ).store_jobs
        )
        connector_worker.handle_preemptions(metadata)
        assert metadata.store_jobs == {}

        # Overwriting urgent block 1 must wait for job 1 via make_compute_wait.
        kv_tensor[1].fill_(99)

        # Next step reuses background block 2: handle_preemptions() fences job 2.
        later = _empty_metadata()
        later.jobs_to_flush = {2}
        connector_worker.handle_preemptions(later)
        kv_tensor[2].fill_(88)
        torch.accelerator.current_stream().synchronize()
        worker.wait_stores({1, 2})
        finished = worker.get_finished_stores()
        assert {(r.job_id, r.success) for r in finished} == {(1, True), (2, True)}

        load_ptrs = resolve_device_pointers(
            GPULoadStoreSpec([3, 4], group_sizes=(2,), block_indices=(0,)),
            connector_worker._kv_caches,
        )
        assert worker.submit_load(3, CPULoadStoreSpec([0, 1]), load_ptrs)
        worker.wait_loads({3})
        assert torch.equal(kv_tensor[3], torch.full_like(kv_tensor[3], 33))
        assert torch.equal(kv_tensor[4], torch.full_like(kv_tensor[4], 44))
    finally:
        worker.shutdown()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_reset_flushed_store_is_not_overwritten_by_stale_deferred_store():
    """A pre-reset deferred store must not overwrite a post-reset flushed store
    that reuses the same CPU chunk."""
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

    connector_worker, _ = _make_worker(_kv_cache_config(1))
    worker = _cpu_worker(connector_worker)
    connector_worker.worker = worker
    try:
        kv_tensor = connector_worker._kv_caches.tensors[0].tensor
        kv_tensor[1].fill_(11)  # stale pre-reset KV
        kv_tensor[2].fill_(22)  # fresh post-reset KV
        kv_tensor[3].zero_()

        connector_worker.prepare_store_kv(
            _store_metadata(1, src_block_id=1, dst_spec=CPULoadStoreSpec([0]))
        )
        connector_worker.handle_preemptions(
            _store_metadata(
                2,
                src_block_id=2,
                dst_spec=CPULoadStoreSpec([0]),
                jobs_to_flush={1, 2},
            )
        )
        torch.accelerator.current_stream().synchronize()

        finished = worker.get_finished_stores()
        assert {(r.job_id, r.success) for r in finished} == {(1, True), (2, True)}

        load_ptrs = resolve_device_pointers(
            GPULoadStoreSpec([3], group_sizes=(1,), block_indices=(0,)),
            connector_worker._kv_caches,
        )
        assert worker.submit_load(3, CPULoadStoreSpec([0]), load_ptrs)
        worker.wait_loads({3})
        assert torch.equal(kv_tensor[3], torch.full_like(kv_tensor[3], 22))
    finally:
        worker.shutdown()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_make_compute_wait_orders_the_compute_stream_after_a_flushed_copy():
    """A fresh store makes compute wait without blocking the host."""
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

    connector_worker, _ = _make_worker(_kv_cache_config(1))
    worker = _cpu_worker(connector_worker)
    device_ptrs = resolve_device_pointers(
        GPULoadStoreSpec([0], group_sizes=(1,), block_indices=(0,)),
        connector_worker._kv_caches,
    )
    assert worker.submit_store(1, device_ptrs, CPULoadStoreSpec([0]))

    worker.make_compute_wait_stores({1})
    torch.accelerator.current_stream().synchronize()

    finished = worker.get_finished_stores()
    assert [(r.job_id, r.success) for r in finished] == [(1, True)]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@torch.inference_mode()
def test_background_load_waits_for_zeroing_on_runner_stream():
    """A background load must wait for pending zeroing on the runner's stream."""
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec

    connector_worker, _ = _make_worker(_kv_cache_config(1))
    worker = _cpu_worker(connector_worker)
    connector_worker.worker = worker
    runner_stream = torch.cuda.Stream()
    block_id = 1
    sentinel = 0x5A

    try:
        cpu_tensor = worker._endpoint._cpu_tensors[0]
        gpu_tensor = connector_worker._kv_caches.tensors[0].tensor
        cpu_tensor.fill_(sentinel)
        expected = torch.full_like(gpu_tensor[block_id], sentinel)
        loaded_block_ids = torch.tensor(
            [block_id], dtype=torch.long, device=gpu_tensor.device
        )

        for job_id in range(1, 4):
            gpu_tensor.fill_(0x11)
            torch.accelerator.synchronize()
            metadata = OffloadingConnectorMetadata(
                load_jobs={
                    job_id: TransferJob(
                        req_id="req",
                        src_spec=CPULoadStoreSpec([0]),
                        dst_spec=GPULoadStoreSpec(
                            [block_id], group_sizes=(1,), block_indices=(0,)
                        ),
                    )
                },
                store_jobs={},
            )
            with torch.cuda.stream(runner_stream):
                # Model a delayed zero of the loader's destination block on a
                # non-default runner stream. A submit thread that waits on its
                # own default stream lets the load finish before this zero and
                # the zero overwrites the loaded KV.
                torch.cuda._sleep(50_000_000)
                gpu_tensor.index_fill_(0, loaded_block_ids, 0)
                connector_worker.submit_loads_in_background(metadata)
                _wait_for_load_submit(connector_worker)

            torch.accelerator.synchronize()
            deadline = threading.Event()
            for _ in range(100):
                if connector_worker.get_finished(set())[1] == {"req"}:
                    break
                deadline.wait(0.05)
            else:
                raise AssertionError("load did not finish")
            assert torch.equal(gpu_tensor[block_id], expected)
    finally:
        connector_worker.shutdown()


def test_block_error_recovery_requires_one_full_attention_group():
    from types import SimpleNamespace

    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        _supports_block_error_recovery,
    )
    from vllm.v1.core.single_type_kv_cache_manager import (
        MambaManager,
        SingleTypeKVCacheManager,
        SlidingWindowManager,
    )

    def config(params, count: int = 1):
        group = SimpleNamespace(
            manager_config=SimpleNamespace(params=params),
        )
        return SimpleNamespace(kv_cache_groups=[group] * count)

    assert _supports_block_error_recovery(config(SingleTypeKVCacheManager.Params()))
    assert not _supports_block_error_recovery(
        config(SlidingWindowManager.Params(sliding_window=32))
    )
    assert not _supports_block_error_recovery(
        config(MambaManager.Params(enable_prefix_caching=True))
    )
    assert not _supports_block_error_recovery(
        config(SingleTypeKVCacheManager.Params(), count=2)
    )


def test_register_mamba_cache_block_stride_exceeds_page():
    """Row b of the registered tensors is block b of a Mamba layer whose block
    stride exceeds its page (e.g. the HiSparse HMA slab rounds its block stride
    up to whole hot-cache rows), so offloading must address Mamba blocks by
    stride(0), not by page size."""
    spec = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((BLOCK_SIZE * NUM_KV_HEADS, HEAD_SIZE),),
        dtypes=(DTYPE,),
    )
    from vllm.v1.worker.utils import allocate_kv_cache

    page = spec.page_size_bytes
    block_stride = page + 192
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[
            KVCacheTensor(
                size=NUM_BLOCKS * block_stride,
                layers=["mamba0"],
                layer_stride=page,
                block_stride=block_stride,
            )
        ],
        kv_cache_groups=[make_kv_cache_group(["mamba0"], spec)],
    )
    kv_caches = allocate_kv_cache(
        kv_cache_config,
        torch.device(f"{DEVICE_TYPE}:0"),
        KVCacheLayout.LBNHC,
        [BLOCK_SIZE],
    )
    cache = kv_caches["mamba0"]
    worker, offloading_spec = _make_worker(kv_cache_config)
    worker.register_kv_caches(kv_caches)

    canonical = offloading_spec.get_worker.call_args[0][0]
    assert canonical.tensors
    for canonical_tensor in canonical.tensors:
        assert canonical_tensor.tensor.stride(0) == block_stride
        canonical_tensor.tensor[3] = 1
    assert (cache[3] != 0).all()
    assert not cache[:3].any() and not cache[4:].any()


def _packed_kv_cache_config(
    spec: AttentionSpec,
    layers: list[str],
    layout: KVCacheLayout,
    *,
    num_blocks: int = NUM_BLOCKS,
) -> KVCacheConfig:
    from vllm.v1.kv_cache_interface import compute_layout_strides

    layer_stride, block_stride, *_ = compute_layout_strides(
        spec, num_blocks, len(layers), layout
    )
    tensor = KVCacheTensor(
        size=len(layers) * spec.page_size_bytes * num_blocks,
        layers=layers,
        layer_stride=layer_stride,
        block_stride=block_stride,
    )
    return KVCacheConfig(num_blocks, [tensor], [make_kv_cache_group(layers, spec)])


def _register_packed_canonical(
    kv_cache_config: KVCacheConfig,
    layout: KVCacheLayout,
    *,
    tp_size: int = 1,
    rank: int = 0,
    total_kv_heads: int = NUM_KV_HEADS,
    kernel_block_sizes: list[int] | None = None,
    canonical_layout: bool = True,
    device: torch.device | None = None,
):
    from vllm.v1.worker.utils import allocate_kv_cache

    kv_caches = allocate_kv_cache(
        kv_cache_config,
        device or torch.device(f"{DEVICE_TYPE}:0"),
        layout,
        kernel_block_sizes,
    )
    worker, spec = _make_worker(
        kv_cache_config, rank=rank, canonical_layout=canonical_layout
    )
    cfg = _single_rank_vllm_config(total_kv_heads)
    cfg.parallel_config.tensor_parallel_size = cfg.parallel_config.world_size = tp_size
    cfg.parallel_config.rank = rank
    worker.vllm_config = cfg
    worker.register_kv_caches(kv_caches)
    return kv_caches, spec.get_worker.call_args[0][0]


def _run_copy_planner(
    kv_caches: CanonicalKVCaches, cpu_rows: list, num_blocks: int, device_to_cpu: bool
) -> None:
    import ctypes

    import numpy as np

    from vllm.v1.kv_offload.base import GPULoadStoreSpec
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.cpu.worker import CopyPlanner
    from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

    assert all(t.tensor.is_cpu for t in kv_caches.tensors)
    planner = CopyPlanner(
        cpu_rows, 1, kv_caches.group_data_refs, device_to_cpu, canonical_layout=True
    )
    block_ids = list(range(num_blocks))
    ptrs = resolve_device_pointers(
        GPULoadStoreSpec(block_ids, (num_blocks,), (0,)), kv_caches
    )
    n = planner._estimate_max_copy_ops([num_blocks])
    src, dst, sizes = (np.empty(n, dtype=np.uint64) for _ in range(3))
    filled, _ = planner._fill_ops(ptrs, CPULoadStoreSpec(block_ids), src, dst, sizes)
    for s, d, sz in zip(src[:filled], dst[:filled], sizes[:filled]):
        ctypes.memmove(int(d), int(s), int(sz))


@contextmanager
def _canonical_endpoint(canonical: CanonicalKVCaches, row_bytes: int, mmap_path):
    from tests.v1.kv_offload.cpu.helpers import _cleanup_file, _make_region
    from vllm.utils.math_utils import round_up
    from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint
    from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime
    from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

    num_chunks = canonical.tensors[0].tensor.shape[0]
    row_stride = round_up(row_bytes, SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT)
    region = _make_region(
        "packed-canonical-test",
        num_chunks=num_chunks,
        cpu_page_size=row_stride,
        populate=False,
        mmap_path=str(mmap_path),
    )
    endpoint = None
    try:
        endpoint = LocalCPUEndpoint(
            kv_caches=canonical,
            blocks_per_chunk=1,
            num_cpu_chunks=num_chunks,
            mmap_region=region,
            canonical_layout=True,
            runtime=MagicMock(spec=DeviceRuntime),
        )
        yield region, endpoint
    finally:
        if endpoint is not None:
            endpoint.cleanup()
        else:
            region.abort_startup_cleanup()
        _cleanup_file(str(mmap_path))


def _validate_tiering_canonical(
    canonical: CanonicalKVCaches, *, is_parallelism_agnostic: bool = True
) -> bool:
    from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

    cfg = _offloading_config(rank=0)
    tiering = TieringOffloadingSpec(
        replace(
            cfg,
            extra_config={"cpu_bytes_to_use": 1 << 20},
            canonical_layout=True,
            parallel=replace(
                cfg.parallel, is_parallelism_agnostic=is_parallelism_agnostic
            ),
        )
    )
    tiering._validate_canonical_refs(canonical)
    assert tiering.all_layers_portable is not None
    return tiering.all_layers_portable


@pytest.mark.parametrize("layout", [KVCacheLayout.BLHNC, KVCacheLayout.BLNHC])
def test_register_packed_canonical_cross_tp_roundtrip(layout: KVCacheLayout, tmp_path):
    """Packed BLHNC/BLNHC caches roundtrip bit-exact across TP=1 and TP=2 via
    CopyPlanner and LocalCPUEndpoint; direct mode keeps whole-slot offload."""
    layers = ["layer0", "layer1"]
    tp1_spec = AttentionSpec(
        block_size=4, num_kv_heads=4, head_size=16, dtype=torch.int8
    )
    tp2_spec = replace(tp1_spec, num_kv_heads=2)
    slot_bytes, num_blocks = 2 * tp1_spec.page_size_bytes, 3

    cpu = torch.device("cpu")
    _, direct = _register_packed_canonical(
        _packed_kv_cache_config(tp1_spec, layers, layout, num_blocks=num_blocks),
        layout,
        total_kv_heads=4,
        canonical_layout=False,
        device=cpu,
    )
    assert len(direct.tensors) == 1
    assert direct.group_data_refs == [[CanonicalKVCacheRef(0, slot_bytes)]]

    tp1_views, tp1_canon = _register_packed_canonical(
        _packed_kv_cache_config(tp1_spec, layers, layout, num_blocks=num_blocks),
        layout,
        total_kv_heads=4,
        device=cpu,
    )
    assert len(tp1_canon.tensors) == 2
    assert _validate_tiering_canonical(tp1_canon) is True
    gen = torch.Generator().manual_seed(7)
    for layer in layers:
        tp1_views[layer].copy_(
            torch.randint(
                -128, 128, tp1_views[layer].shape, dtype=torch.int8, generator=gen
            )
        )
    tp2_ranks = [
        _register_packed_canonical(
            _packed_kv_cache_config(tp2_spec, layers, layout, num_blocks=num_blocks),
            layout,
            tp_size=2,
            rank=r,
            total_kv_heads=4,
            device=cpu,
        )
        for r in range(2)
    ]
    with (
        _canonical_endpoint(tp1_canon, slot_bytes, tmp_path / "w.mmap") as (rw, ew),
        _canonical_endpoint(tp2_ranks[0][1], slot_bytes, tmp_path / "r.mmap") as (
            rr,
            er,
        ),
    ):
        _run_copy_planner(tp1_canon, ew.cpu_rows, num_blocks, True)
        for r, (views2, canon2) in enumerate(tp2_ranks):
            _run_copy_planner(canon2, ew.cpu_rows, num_blocks, False)
            for layer in layers:
                assert torch.equal(
                    views2[layer], tp1_views[layer][:, r * 2 : (r + 1) * 2]
                )
            _run_copy_planner(canon2, er.cpu_rows, num_blocks, True)
        assert torch.equal(
            rw.base_tensor.view(num_blocks, -1)[:, :slot_bytes],
            rr.base_tensor.view(num_blocks, -1)[:, :slot_bytes],
        )


def test_register_packed_canonical_mixed_groups(tmp_path):
    """Mixed-page-size packed groups certify portable mappings and lay out from
    byte 0 in LocalCPUEndpoint."""
    spec_a = AttentionSpec(block_size=4, num_kv_heads=2, head_size=64, dtype=torch.int8)
    spec_b = AttentionSpec(
        block_size=4, num_kv_heads=2, head_size=128, dtype=torch.int8
    )
    page_a, page_b = spec_a.page_size_bytes, spec_b.page_size_bytes
    cfg = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[
            KVCacheTensor(page_b * 2, ["g0_l0", "g0_l1"], page_a, page_b),
            KVCacheTensor(page_b * 2, ["g1_l0"], page_b, page_b),
        ],
        kv_cache_groups=[
            make_kv_cache_group(["g0_l0", "g0_l1"], spec_a),
            make_kv_cache_group(["g1_l0"], spec_b),
        ],
    )
    _, canonical = _register_packed_canonical(
        cfg, KVCacheLayout.BLHNC, total_kv_heads=2
    )
    assert _validate_tiering_canonical(canonical) is True
    with _canonical_endpoint(canonical, page_b, tmp_path / "m.mmap") as (region, ep):
        base = region.base_tensor.data_ptr()
        assert [row.base - base for row in ep.cpu_rows] == [0, page_a, 0]


def test_register_packed_canonical_mla():
    """Packed MLA (2 layers, TP=2) certifies per layer with writer rotation."""
    mla = MLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=64, dtype=torch.int8)
    _, canon = _register_packed_canonical(
        _packed_kv_cache_config(
            mla, ["mla0", "mla1"], KVCacheLayout.BLHNC, num_blocks=2
        ),
        KVCacheLayout.BLHNC,
        tp_size=2,
        rank=1,
        total_kv_heads=1,
    )
    assert _validate_tiering_canonical(canon) is True
    assert all(
        r.mapping and r.mapping.num_writers == 2 for r in canon.group_data_refs[0]
    )


@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.LBHNC])
@pytest.mark.parametrize("use_mla", [False, True])
def test_canonical_lbnhc_preserves_legacy_aliased_row_offsets(
    layout: KVCacheLayout, use_mla: bool, tmp_path
):
    """Overlaid LBNHC/LBHNC groups with equal physical pages, including
    interleaved specs grouped into permuted tensor_idx order, keep aliased
    tensors and ascending row offsets."""
    if use_mla:
        spec_full = MLAAttentionSpec(
            block_size=4, num_kv_heads=1, head_size=64, dtype=torch.int8
        )
        page = spec_full.page_size_bytes
        spec_pad = MLAAttentionSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=48,
            dtype=torch.int8,
            page_size_padded=page,
        )
        total_heads = 1
    else:
        spec_full = AttentionSpec(
            block_size=4, num_kv_heads=2, head_size=64, dtype=torch.int8
        )
        page = spec_full.page_size_bytes
        spec_pad = AttentionSpec(
            block_size=4,
            num_kv_heads=2,
            head_size=48,
            dtype=torch.int8,
            page_size_padded=page,
        )
        total_heads = 2
    cfg = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[
            KVCacheTensor(6 * page, ["g0_l0", "g0_l1", "g0_l2"], 2 * page, page),
            # Physical grouping by spec splits g1 into separate tensors and
            # places g1_l1 (spec_pad) last while logical layer_names stay
            # [g1_l0, g1_l1, g1_l2] -> [0, 2, 1].
            KVCacheTensor(6 * page, ["g1_l0", "g1_l2"], 2 * page, page, offset=0),
            KVCacheTensor(6 * page, ["g1_l1"], 2 * page, page, offset=4 * page),
        ],
        kv_cache_groups=[
            make_kv_cache_group_from_specs(
                {"g0_l0": spec_full, "g0_l1": spec_full, "g0_l2": spec_full}
            ),
            make_kv_cache_group_from_specs(
                {"g1_l0": spec_full, "g1_l1": spec_pad, "g1_l2": spec_full}
            ),
        ],
    )
    _, canonical = _register_packed_canonical(cfg, layout, total_kv_heads=total_heads)
    assert len(canonical.tensors) == 3
    assert [r.tensor_idx for r in canonical.group_data_refs[0]] == [0, 1, 2]
    assert [r.tensor_idx for r in canonical.group_data_refs[1]] == [0, 2, 1]
    assert _validate_tiering_canonical(canonical) is True
    with _canonical_endpoint(canonical, 3 * page, tmp_path / "l.mmap") as (region, ep):
        base = region.base_tensor.data_ptr()
        assert [row.base - base for row in ep.cpu_rows] == [0, page, 2 * page]


def test_canonical_lbnhc_disjoint_groups_keep_consecutive_offsets(tmp_path):
    """Disjoint LBNHC groups keep consecutive v2-nhd row offsets."""
    spec = AttentionSpec(block_size=4, num_kv_heads=2, head_size=16, dtype=torch.int8)
    page = spec.page_size_bytes
    cfg = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[
            KVCacheTensor(4 * page, ["g0"], 2 * page, page),
            KVCacheTensor(4 * page, ["g1"], 2 * page, page, offset=2 * page),
        ],
        kv_cache_groups=[
            make_kv_cache_group(["g0"], spec),
            make_kv_cache_group(["g1"], spec),
        ],
    )
    _, canonical = _register_packed_canonical(
        cfg, KVCacheLayout.LBNHC, total_kv_heads=2
    )
    with _canonical_endpoint(canonical, 2 * page, tmp_path / "d.mmap") as (region, ep):
        base = region.base_tensor.data_ptr()
        assert [row.base - base for row in ep.cpu_rows] == [0, page]


def test_register_packed_canonical_layout_boundaries():
    """Multi-head BHLNC fails certification; non-MLA single-head BHLNC and
    split non-MLA pages fall back to opaque storage; single-head BHLNC MLA and
    kernel-block-split unpadded MLA certify portable."""
    layers = ["layer0", "layer1"]
    spec = AttentionSpec(block_size=4, num_kv_heads=2, head_size=16, dtype=torch.int8)
    mla = MLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=64, dtype=torch.int8)

    def register(layout, s, total_heads, kernel_bs=None):
        _, canon = _register_packed_canonical(
            _packed_kv_cache_config(s, layers, layout, num_blocks=2),
            layout,
            total_kv_heads=total_heads,
            kernel_block_sizes=kernel_bs,
        )
        return canon

    with pytest.raises(RuntimeError, match="could not be certified"):
        _validate_tiering_canonical(register(KVCacheLayout.BHLNC, spec, 2))

    single_bhlnc = register(KVCacheLayout.BHLNC, replace(spec, num_kv_heads=1), 1)
    assert (
        _validate_tiering_canonical(single_bhlnc, is_parallelism_agnostic=False)
        is False
    )
    with pytest.raises(RuntimeError, match="parallelism-agnostic"):
        _validate_tiering_canonical(single_bhlnc, is_parallelism_agnostic=True)

    assert _validate_tiering_canonical(register(KVCacheLayout.BHLNC, mla, 1)) is True

    split_attn = register(KVCacheLayout.LBNHC, spec, 2, [2])
    assert (
        _validate_tiering_canonical(split_attn, is_parallelism_agnostic=False) is False
    )
    with pytest.raises(RuntimeError, match="parallelism-agnostic"):
        _validate_tiering_canonical(split_attn, is_parallelism_agnostic=True)

    assert (
        _validate_tiering_canonical(register(KVCacheLayout.LBNHC, mla, 1, [2])) is True
    )
