# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import time
from types import SimpleNamespace

import pytest

from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
from vllm.config import MultiModalConfig
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler.embedding_cache import (
    EmbeddingCache,
)
from vllm.distributed.ec_transfer.ec_connector.tiering.filesystem import (
    ECReadResult,
    ECWriteResult,
)
from vllm.distributed.ec_transfer.ec_connector.tiering.layout import (
    build_ec_cache_key,
)
from vllm.distributed.ec_transfer.ec_connector.tiering.manager import (
    ECTieringManager,
)

_NAMESPACE_DIGEST = "a" * 64
pytestmark = pytest.mark.cpu_test


class _FakeSecondary:
    def __init__(self, *, accept: bool = True) -> None:
        self.accept = accept
        self.entries: set[str] = set()
        self.write_submissions: list[tuple[str, int]] = []
        self.read_submissions: list[str] = []
        self.write_completions: list[ECWriteResult] = []
        self.read_completions: list[ECReadResult] = []
        self.shutdown_called = False
        self.lookup_pending = False
        self.lookups: list[str] = []

    def contains(self, cache_key: str) -> bool:
        return cache_key in self.entries

    def lookup(self, cache_key, file_size_bytes, request_id):
        self.lookups.append(cache_key)
        if self.lookup_pending:
            return None
        return self.contains(cache_key)

    def release_request(self, request_id):
        pass

    def submit_write(self, cache_key, sources, file_size_bytes):
        self.write_submissions.append((cache_key, file_size_bytes))
        return self.accept

    def submit_read(self, cache_key, destinations):
        self.read_submissions.append(cache_key)
        return self.accept

    def poll_completed_reads(self):
        completions, self.read_completions = self.read_completions, []
        return completions

    def poll_completed_writes(self):
        completions, self.write_completions = self.write_completions, []
        return completions

    def shutdown(self) -> None:
        self.shutdown_called = True


@pytest.mark.parametrize("store_state", ["accepted", "existing", "rejected"])
def test_write_through_releases_blocks_after_completion_or_skip(store_state) -> None:
    primary, secondary, manager = _bounded_promotion_manager()
    primary.alloc("item", 2, (2, 1))
    primary.mark_ready("item")
    cache_key = build_ec_cache_key(_NAMESPACE_DIGEST, "item", "image", 2, 8)
    if store_state == "existing":
        secondary.entries.add(cache_key)
    secondary.accept = store_state != "rejected"
    manager.register_cpu_save("item", "image", 2)
    manager.on_cpu_save_completed("item")

    assert secondary.write_submissions == (
        [] if store_state == "existing" else [(cache_key, 8)]
    )
    if store_state == "accepted":
        assert primary.alloc("other", 2) is None
        secondary.write_completions.append(
            ECWriteResult(cache_key=cache_key, success=True, file_size_bytes=8)
        )
        assert manager.ensure_primary_entry(
            "item", "image", 2, (2, 1), 4, request_id="consumer"
        )
        assert primary.alloc("other", 2) is None
        manager.request_finished("consumer")
    assert not manager.has_pending()
    assert primary.alloc("other", 2) is not None


def test_secondary_miss_allows_recomputation_without_cpu_allocation() -> None:
    primary, secondary, manager = _bounded_promotion_manager()

    assert manager.ensure_primary_entry("missing", "image", 2, (2, 1), 4)
    assert primary.get("missing") is None
    assert secondary.read_submissions == []


@pytest.mark.parametrize("raise_error", [False, True])
def test_rejected_promotion_can_be_retried_without_stale_pending_state(
    raise_error, monkeypatch
) -> None:
    primary, secondary, manager = _bounded_promotion_manager()
    secondary.accept = False
    cache_key = build_ec_cache_key(_NAMESPACE_DIGEST, "loaded", "image", 2, 8)
    original_submit = secondary.submit_read
    if raise_error:

        def failed_submit(cache_key, destinations):
            raise OSError("read submission failed")

        monkeypatch.setattr(secondary, "submit_read", failed_submit)

    assert manager.ensure_primary_entry("loaded", "image", 2, (2, 1), 4)
    assert primary.get("loaded") is None
    assert not manager.has_pending()

    monkeypatch.setattr(secondary, "submit_read", original_submit)
    secondary.accept = True
    assert not manager.ensure_primary_entry("loaded", "image", 2, (2, 1), 4)
    assert not manager.ensure_primary_entry("loaded", "image", 2, (2, 1), 4)
    assert secondary.read_submissions.count(cache_key) == (1 if raise_error else 2)
    secondary.read_completions.append(
        ECReadResult(cache_key=cache_key, success=True, file_size_bytes=8)
    )
    assert manager.ensure_primary_entry("loaded", "image", 2, (2, 1), 4)
    assert not manager.has_pending()


def _bounded_promotion_manager():
    from vllm.distributed.ec_transfer.ec_connector.tiering.primary import (
        ECCPUPrimaryAdapter,
    )

    storage = bytearray(8)
    region = SimpleNamespace(
        num_blocks=2,
        block_size_bytes=4,
        blocks=SimpleNamespace(numpy=lambda: storage),
    )
    primary = ECCPUPrimaryAdapter(region, EmbeddingCache(region.num_blocks))
    secondary = _FakeSecondary()
    for identifier in ("loaded", "other"):
        secondary.entries.add(
            build_ec_cache_key(_NAMESPACE_DIGEST, identifier, "image", 2, 8)
        )
    return primary, secondary, ECTieringManager(primary, secondary, _NAMESPACE_DIGEST)


def _complete_promotion(secondary, *, success=True):
    secondary.read_completions.append(
        ECReadResult(
            cache_key=secondary.read_submissions[-1], success=success, file_size_bytes=8
        )
    )


@pytest.mark.parametrize("arrival_prefetch", [False, True])
@pytest.mark.parametrize("load_reports", [1, 2])
def test_scheduler_admission_publishes_completion_and_preserves_h2d_pin(
    monkeypatch,
    load_reports,
    arrival_prefetch,
):
    from vllm.distributed.ec_transfer.ec_connector.tiering import scheduler as module

    primary, secondary, manager = _bounded_promotion_manager()
    scheduler = object.__new__(module.ECTieringScheduler)
    scheduler._tiering_manager = manager
    scheduler._primary = primary
    scheduler._region = primary._region
    scheduler._cache = primary._cache
    scheduler._is_consumer = True
    scheduler._is_producer = True
    scheduler._nixl_enabled = False
    scheduler._vllm_config = create_ec_vllm_config()
    scheduler._dtype = SimpleNamespace(itemsize=4)
    scheduler._pending_loads = {}
    scheduler._pending_saves = {}
    scheduler._fallback_inputs = {}
    scheduler._load_acks = {}
    scheduler._next_transfer_id = 0
    scheduler._expected_load_reports = load_reports
    scheduler.bind_encoder_cache_query(lambda request, input_id: None)
    monkeypatch.setattr(module, "get_encoder_output_width", lambda *args: 1)
    request = image_request("loaded", request_id="r1")

    if arrival_prefetch:
        scheduler.on_new_request(request)
        assert len(secondary.read_submissions) == 1
    assert not scheduler.ensure_cache_available(request, 0)
    assert not scheduler.ensure_cache_available(request, 0)
    assert len(secondary.read_submissions) == 1
    _complete_promotion(secondary)
    assert scheduler.ensure_cache_available(request, 0)
    assert primary.get("loaded").ready
    scheduler.update_state_after_alloc(request, 0)
    assert "loaded" in scheduler._pending_loads
    assert primary.alloc("other", 2) is None
    metadata = module.ECCPUWorkerMetadata(completed_loads=[0])
    output = SimpleNamespace(ec_connector_worker_meta=metadata)
    for _ in range(load_reports - 1):
        scheduler.update_connector_output(output)
        assert primary.alloc("other", 2) is None
    scheduler.update_connector_output(output)
    scheduler.update_connector_output(output)  # A stale ack must not unpin twice.
    assert primary.alloc("other", 2) is not None


@pytest.mark.parametrize("source", ["arrival", "admission_pending", "admission_ready"])
def test_prefetch_deduplicates_waiters_and_holds_until_last_release(source):
    primary, secondary, manager = _bounded_promotion_manager()
    if source == "admission_ready":
        primary.alloc("loaded", 2, (2, 1))
        primary.mark_ready("loaded")
    for request_id in ("r1", "r1", "r2"):
        if source == "arrival":
            manager.prefetch_entry(request_id, "loaded", "image", 2, (2, 1), 4)
        else:
            manager.ensure_primary_entry(
                "loaded", "image", 2, (2, 1), 4, request_id=request_id
            )
    assert len(secondary.read_submissions) == (source != "admission_ready")
    if source != "admission_ready":
        _complete_promotion(secondary)
        manager.poll()
    assert primary.get("loaded").ready
    assert primary.alloc("other", 2) is None
    manager.request_finished("r1")
    assert primary.alloc("other", 2) is None
    manager.request_finished("r2")
    assert primary.alloc("other", 2) is not None


@pytest.mark.parametrize("save_started_first", [False, True])
def test_cpu_save_during_lookup_keeps_shared_prefetch_protection(save_started_first):
    primary, secondary, manager = _bounded_promotion_manager()
    secondary.lookup_pending = True
    if save_started_first:
        primary.alloc("loaded", 2, (2, 1))
    for request_id in ("first", "second"):
        manager.prefetch_entry(request_id, "loaded", "image", 2, (2, 1), 4)
    if not save_started_first:
        primary.alloc("loaded", 2, (2, 1))
    manager.poll()
    primary.mark_ready("loaded")
    manager.poll()
    assert secondary.read_submissions == []
    assert primary.alloc("other", 2) is None
    manager.request_finished("first")
    assert primary.alloc("other", 2) is None
    manager.request_finished("second")
    assert primary.alloc("other", 2) is not None


def test_cancelled_prefetch_keeps_blocks_until_io_completes():
    primary, secondary, manager = _bounded_promotion_manager()
    manager.prefetch_entry("r1", "loaded", "image", 2, (2, 1), 4)
    manager.release_prefetch("r1")
    assert primary.alloc("other", 2) is None
    _complete_promotion(secondary)
    manager.poll()
    assert primary.alloc("other", 2) is not None


def test_demand_allocation_miss_preserves_other_requests_prefetch():
    primary, secondary, manager = _bounded_promotion_manager()
    manager.prefetch_entry("r1", "loaded", "image", 2, (2, 1), 4)
    _complete_promotion(secondary)
    manager.poll()
    manager.prefetch_entry("r2", "other", "image", 2, (2, 1), 4)
    assert len(secondary.read_submissions) == 1  # Early prefetch cannot steal holds.
    assert manager.ensure_primary_entry("other", "image", 2, (2, 1), 4)
    assert len(secondary.read_submissions) == 1
    assert primary.get("other") is None
    assert primary.get("loaded").ready
    assert primary.alloc("other", 2) is None
    manager.release_prefetch("r1")
    assert not manager.ensure_primary_entry("other", "image", 2, (2, 1), 4)
    assert len(secondary.read_submissions) == 2
    _complete_promotion(secondary)
    assert manager.ensure_primary_entry("other", "image", 2, (2, 1), 4)
    assert primary.get("loaded") is None


def test_failed_prefetch_releases_waiters_and_allows_a_new_read():
    primary, secondary, manager = _bounded_promotion_manager()
    manager.prefetch_entry("r1", "loaded", "image", 2, (2, 1), 4)
    _complete_promotion(secondary, success=False)
    manager.poll()
    assert primary.get("loaded") is None
    manager.release_prefetch("r1")
    manager.prefetch_entry("r1", "loaded", "image", 2, (2, 1), 4)
    assert len(secondary.read_submissions) == 2
    _complete_promotion(secondary)
    manager.poll()
    manager.release_prefetch("r1")
    assert primary.alloc("other", 2) is not None


def test_shutdown_drains_prefetch_and_releases_ready_reservations():
    primary, secondary, manager = _bounded_promotion_manager()
    manager.prefetch_entry("r1", "loaded", "image", 2, (2, 1), 4)
    _complete_promotion(secondary)
    manager.shutdown()
    assert secondary.shutdown_called
    assert primary.alloc("other", 2) is not None


@pytest.fixture
def full_filesystem():
    return False


@pytest.fixture
def indexed_scheduler(tmp_path, request, full_filesystem):
    """Real local config, mmap, index, executor and scheduler."""
    from transformers import LlamaConfig

    from vllm.config import ModelConfig, VllmConfig
    from vllm.config.ec_transfer import ECTransferConfig
    from vllm.distributed.ec_transfer.ec_connector.tiering.io import store_entry
    from vllm.distributed.ec_transfer.ec_connector.tiering.layout import (
        get_ec_entry_path,
        get_ec_temporary_path,
    )
    from vllm.distributed.ec_transfer.ec_connector.tiering.scheduler import (
        ECTieringScheduler,
    )

    model_path = tmp_path / "model"
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=4,
    ).save_pretrained(model_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(model_path),
            dtype="float16",
            skip_tokenizer_init=True,
            enforce_eager=True,
            max_model_len=128,
        ),
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECTieringConnector",
            ec_role="ec_both",
            ec_connector_extra_config={"ec_cpu_bytes": 1 << 20},
        ),
    )
    ec_config = config.ec_transfer_config
    assert ec_config is not None
    ec_config.mm_encoder_output_widths = getattr(request, "param", None) or {
        "image": 32
    }
    file_size = 2 * ec_config.mm_encoder_output_widths["image"] * 2
    ec_config.ec_connector_extra_config = {
        "ec_cpu_bytes": 1 << 20,
        "secondary_tiers": [
            {
                "type": "fs",
                "root_dir": str(tmp_path),
                "capacity_bytes": file_size if full_filesystem else 2 << 20,
                "n_read_threads": 1,
                "n_write_threads": 1,
            }
        ],
    }
    digest = ECTieringScheduler._build_namespace(config).digest()
    identifiers = ("A",) if full_filesystem else ("A", "B")
    for mtime, identifier in enumerate(identifiers, start=1):
        key = build_ec_cache_key(digest, identifier, "image", 2, file_size)
        path = get_ec_entry_path(tmp_path, digest, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        store_entry(
            path,
            get_ec_temporary_path(path, "seed", "0" * 32),
            [memoryview(bytes(file_size))],
            file_size,
        )
        # Index recovery orders entries by mtime, so make A older than B.
        os.utime(path, (mtime, mtime))
    scheduler = ECTieringScheduler(config)
    try:
        yield scheduler
    finally:
        scheduler.shutdown()


def image_request(*identifiers, request_id="gpu-hint", num_embeds=2, modalities=None):
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    return Request(
        request_id=request_id,
        prompt_token_ids=[0] * (num_embeds * len(identifiers)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        mm_features=[
            MultiModalFeatureSpec(
                data=None,
                modality=modalities[i] if modalities is not None else "image",
                identifier=identifier,
                mm_position=PlaceholderRange(offset=num_embeds * i, length=num_embeds),
            )
            for i, identifier in enumerate(identifiers)
        ],
    )


def _collect_idle_stats(scheduler, max_steps: int = 200):
    import time

    collected = []
    for _ in range(max_steps):
        if not scheduler.has_pending_push_work():
            return collected
        stats = scheduler.get_ec_connector_stats()
        if stats is not None:
            collected.append(stats)
        time.sleep(0.001)
    raise AssertionError("scheduler failed to quiesce")


def test_filesystem_metrics_idle_keepalive_read_and_write(
    indexed_scheduler, monkeypatch
):
    from threading import Event

    from vllm.distributed.ec_transfer.ec_connector.cpu.metrics import (
        _StatsKey,
    )
    from vllm.distributed.ec_transfer.ec_connector.tiering import executor

    scheduler = indexed_scheduler
    release = Event()

    def failed_read(*args, **kwargs):
        assert release.wait(timeout=10)
        raise FileNotFoundError("read failed")

    monkeypatch.setattr(executor, "load_entry", failed_read)
    scheduler.on_new_request(image_request("A"))
    try:
        queued = scheduler.get_ec_connector_stats()
        assert queued is not None
        assert queued.data[_StatsKey.DATA]["vllm:ec_fs_pending_read_jobs"] == 1
        assert queued.data[_StatsKey.DATA]["vllm:ec_fs_pending_read_bytes"] == 128
        # FS gauges are exported via Prometheus only, not periodic log reduce().
        assert queued.reduce() == {}
    finally:
        release.set()

    # Let the worker finish before polling so the last read completes inside
    # has_pending_push_work(); the engine must still step once to deliver the
    # zero snapshot and failure counter.
    scheduler._filesystem._executor._pool.wait_idle()
    assert scheduler.has_pending_push_work()
    drained = scheduler.get_ec_connector_stats()
    assert drained is not None
    assert drained.data[_StatsKey.DATA]["vllm:ec_fs_pending_read_jobs"] == 0
    assert drained.data[_StatsKey.DATA]["vllm:ec_fs_pending_read_bytes"] == 0
    assert drained.reduce() == {"vllm:ec_fs_read_failures": 1}
    assert not scheduler.has_pending_push_work()
    assert scheduler.get_ec_connector_stats() is None

    # Repeat for an asynchronous write failure on the idle keepalive path.
    write_release = Event()

    def failed_write(*args, **kwargs):
        assert write_release.wait(timeout=10)
        raise OSError("write failed")

    monkeypatch.setattr(executor, "store_entry", failed_write)
    entry = scheduler._primary.alloc("W", 2, (2, 32))
    assert entry is not None
    scheduler._primary.mark_ready("W")
    scheduler._tiering_manager.register_cpu_save("W", "image", 2)
    scheduler._tiering_manager.on_cpu_save_completed("W")
    try:
        queued_write = scheduler.get_ec_connector_stats()
        assert queued_write is not None
        assert queued_write.data[_StatsKey.DATA]["vllm:ec_fs_pending_write_jobs"] == 1
    finally:
        write_release.set()

    scheduler._filesystem._executor._pool.wait_idle()
    idle_stats = _collect_idle_stats(scheduler)
    assert idle_stats
    assert idle_stats[-1].data[_StatsKey.DATA]["vllm:ec_fs_pending_write_jobs"] == 0
    assert idle_stats[-1].data[_StatsKey.DATA]["vllm:ec_fs_pending_delete_jobs"] == 0
    write_failures = sum(
        s.reduce().get("vllm:ec_fs_write_failures", 0) for s in idle_stats
    )
    assert write_failures == 1
    assert not scheduler.has_pending_push_work()
    assert scheduler.get_ec_connector_stats() is None


def test_filesystem_metrics_idle_keepalive_delete_and_temp_cleanup(
    indexed_scheduler, monkeypatch, tmp_path
):
    from threading import Event

    from vllm.distributed.ec_transfer.ec_connector.cpu.metrics import _StatsKey
    from vllm.distributed.ec_transfer.ec_connector.tiering import executor

    scheduler = indexed_scheduler
    fs = scheduler._filesystem
    assert fs is not None

    # 1. Eviction delete-only job (no pending reads/writes in manager).
    delete_release = Event()

    def failed_delete(*args, **kwargs):
        assert delete_release.wait(timeout=10)
        raise OSError("delete failed")

    monkeypatch.setattr(executor, "remove_entry", failed_delete)
    fs._capacity_bytes = 128
    fs._evict_to_capacity()
    try:
        assert not scheduler._tiering_manager.has_pending()
        assert scheduler.has_pending_push_work()
        queued = scheduler.get_ec_connector_stats()
        assert queued is not None
        assert queued.data[_StatsKey.DATA]["vllm:ec_fs_pending_delete_jobs"] == 1
        assert queued.data[_StatsKey.DATA]["vllm:ec_fs_pending_delete_bytes"] == 128
    finally:
        delete_release.set()

    fs._executor._pool.wait_idle()
    assert scheduler.has_pending_push_work()
    drained = scheduler.get_ec_connector_stats()
    assert drained is not None
    assert drained.data[_StatsKey.DATA]["vllm:ec_fs_pending_delete_jobs"] == 0
    assert drained.reduce() == {"vllm:ec_fs_delete_failures": 1}
    assert not scheduler.has_pending_push_work()

    # 2. Temporary-file cleanup delete-only job.
    temp_release = Event()

    def failed_temp_delete(*args, **kwargs):
        assert temp_release.wait(timeout=10)
        raise OSError("temp cleanup failed")

    monkeypatch.setattr(executor, "remove_entry", failed_temp_delete)
    temp_path = tmp_path / "orphan.tmp"
    temp_path.write_bytes(b"x" * 64)
    fs._temporary_cleanup[temp_path] = 64
    fs._temporary_cleanup_bytes += 64
    fs._retry_temporary_cleanup()
    try:
        assert scheduler.has_pending_push_work()
        queued_temp = scheduler.get_ec_connector_stats()
        assert queued_temp is not None
        assert queued_temp.data[_StatsKey.DATA]["vllm:ec_fs_pending_delete_jobs"] == 1
    finally:
        temp_release.set()

    fs._executor._pool.wait_idle()
    assert scheduler.has_pending_push_work()
    drained_temp = scheduler.get_ec_connector_stats()
    assert drained_temp is not None
    assert drained_temp.data[_StatsKey.DATA]["vllm:ec_fs_pending_delete_jobs"] == 0
    assert drained_temp.reduce() == {"vllm:ec_fs_delete_failures": 1}
    assert not scheduler.has_pending_push_work()
    assert scheduler.get_ec_connector_stats() is None


def test_collect_stats_false_skips_fs_sampling_and_metrics_keepalive(
    indexed_scheduler, monkeypatch
):
    from threading import Event

    from vllm.distributed.ec_transfer.ec_connector.tiering import executor

    scheduler = indexed_scheduler
    fs = scheduler._filesystem
    assert fs is not None
    scheduler.set_collect_stats(False)

    def fail_if_sampled():
        raise AssertionError("io_stats() must not be called when collect_stats=False")

    monkeypatch.setattr(fs, "io_stats", fail_if_sampled)

    # 1. Delete-only work must not keep stepping or sample FS stats.
    delete_release = Event()

    def blocked_delete(*args, **kwargs):
        assert delete_release.wait(timeout=10)

    monkeypatch.setattr(executor, "remove_entry", blocked_delete)
    fs._capacity_bytes = 128
    fs._evict_to_capacity()
    try:
        assert not scheduler.has_pending_push_work()
        assert scheduler.get_ec_connector_stats() is None
    finally:
        delete_release.set()
    fs.drain()

    # 2. Transfer completion polling still works, with no extra metrics step.
    read_release = Event()

    def failed_read(*args, **kwargs):
        assert read_release.wait(timeout=10)
        raise FileNotFoundError("read failed")

    monkeypatch.setattr(executor, "load_entry", failed_read)
    scheduler.on_new_request(image_request("B"))
    try:
        assert scheduler.has_pending_push_work()
        assert scheduler.get_ec_connector_stats() is None
    finally:
        read_release.set()

    fs._executor._pool.wait_idle()
    assert not scheduler.has_pending_push_work()
    assert scheduler.get_ec_connector_stats() is None


def test_embeds_of_unloaded_encoder_skip_secondary_lookup(indexed_scheduler):
    """Items of a modality limited to 0 are embeddings, with no measured width."""
    config = indexed_scheduler._vllm_config
    config.model_config.multimodal_config = MultiModalConfig(
        limit_per_prompt={"image": 0}
    )
    config.ec_transfer_config.mm_encoder_output_widths = {}
    request = image_request("embeds")
    indexed_scheduler.on_new_request(request)
    assert indexed_scheduler.ensure_cache_available(request, 0)


@pytest.mark.parametrize("deleted_before_open", [False, True])
def test_restart_restores_exact_bytes_or_recomputes_after_deletion(
    indexed_scheduler, monkeypatch, deleted_before_open
):
    """Exercise write-through and restart promotion with real mmap and file I/O."""
    from threading import Event

    from vllm.distributed.ec_transfer.ec_connector.tiering import executor
    from vllm.distributed.ec_transfer.ec_connector.tiering.scheduler import (
        ECTieringScheduler,
    )

    first = indexed_scheduler
    config = first._vllm_config
    entry = first._primary.alloc("persisted", 2, (2, 32))
    expected = bytes(range(128))
    views = first._primary.block_views(entry.block_ids)
    offset = 0
    for view in views:
        view[:] = expected[offset : offset + len(view)]
        offset += len(view)
    first._primary.mark_ready("persisted")
    first._tiering_manager.register_cpu_save("persisted", "image", 2)
    first._tiering_manager.on_cpu_save_completed("persisted")
    first._filesystem.drain()
    first._tiering_manager.poll()
    del views, view
    first.shutdown()

    started, release = Event(), Event()
    reads = []
    load = executor.load_entry

    def blocked_load(*args, **kwargs):
        reads.append(args[0])
        started.set()
        assert release.wait(timeout=10)
        return load(*args, **kwargs)

    monkeypatch.setattr(executor, "load_entry", blocked_load)
    restored = ECTieringScheduler(config)
    requests = [image_request("persisted", request_id=str(i)) for i in range(2)]
    try:
        restored.on_new_request(requests[0])
        assert started.wait(timeout=10)
        restored.on_new_request(requests[1])
        for request in requests:
            assert not restored.ensure_cache_available(request, 0, set())
        if deleted_before_open:
            reads[0].unlink()
        release.set()
        assert restored._filesystem is not None
        restored._filesystem.drain()
        # Retry each owner twice to guard against reloading the missing file.
        for request in requests * 2:
            assert restored.ensure_cache_available(request, 0, set())
            assert restored.has_cache_item("persisted") == (not deleted_before_open)
        entry = restored._primary.get("persisted")
        if deleted_before_open:
            assert entry is None
        else:
            assert entry is not None
            assert entry.shape == (2, 32)
            assert b"".join(restored._primary.block_views(entry.block_ids)) == expected
        for request in requests:
            restored.update_state_after_alloc(request, 0)
        assert len(reads) == 1
        assert set(restored._pending_loads) == (
            set() if deleted_before_open else {"persisted"}
        )
        assert set(restored._pending_saves) == (
            {"persisted"} if deleted_before_open else set()
        )
    finally:
        release.set()
        for request in requests:
            restored.request_finished(request)
        restored.shutdown()


@pytest.mark.parametrize("cpu_bytes", [127, 128])
@pytest.mark.parametrize("arrival_prefetch", [False, True])
def test_restart_with_smaller_cpu_budget_recomputes_oversized_entry(
    indexed_scheduler, cpu_bytes, arrival_prefetch
):
    """Retain full-block files across restarts, even when promotion cannot fit."""
    from vllm.distributed.ec_transfer.ec_connector.tiering.layout import (
        get_ec_entry_path,
    )
    from vllm.distributed.ec_transfer.ec_connector.tiering.scheduler import (
        ECTieringScheduler,
    )
    from vllm.v1.core.sched.output import SchedulerOutput

    first = indexed_scheduler
    config = first._vllm_config
    entry = first._primary.alloc("persisted", 2, (2, 32))
    expected = bytes(range(128))
    views = first._primary.block_views(entry.block_ids)
    offset = 0
    for view in views:
        view[:] = expected[offset : offset + len(view)]
        offset += len(view)
    first._primary.mark_ready("persisted")
    first._tiering_manager.register_cpu_save("persisted", "image", 2)
    first._tiering_manager.on_cpu_save_completed("persisted")
    first._filesystem.drain()
    first._tiering_manager.poll()
    digest = first._tiering_manager._namespace_digest
    key = build_ec_cache_key(digest, "persisted", "image", 2, 128)
    path = get_ec_entry_path(first._filesystem._root_dir, digest, key)
    assert path.read_bytes() == expected
    del views, view
    first.shutdown()

    config.ec_transfer_config.ec_connector_extra_config["ec_cpu_bytes"] = cpu_bytes
    restored = ECTieringScheduler(config)
    manager = restored._tiering_manager
    filesystem = restored._filesystem
    assert manager is not None
    assert filesystem is not None
    request = image_request("persisted")
    fits = cpu_bytes == 128
    try:
        assert manager._namespace_digest == digest
        assert restored._region.num_blocks == cpu_bytes // 64
        if arrival_prefetch:
            restored.on_new_request(request)
        available = restored.ensure_cache_available(request, 0, set())
        if fits:
            if not available:
                filesystem.drain()
            assert restored.ensure_cache_available(request, 0, set())
            entry = restored._primary.get("persisted")
            assert entry is not None
            assert b"".join(restored._primary.block_views(entry.block_ids)) == expected
        else:
            assert available  # Admission proceeds with an encoder cache miss.
            assert not restored.has_cache_item("persisted")
            assert not manager.has_pending()
            assert not restored._cache.has_held_entries()
        restored.update_state_after_alloc(request, 0)
        metadata = restored.build_connector_meta(SchedulerOutput.make_empty())
        assert set(metadata.loads) == ({"persisted"} if fits else set())
        assert not metadata.saves  # Recomputed oversized results bypass CPU saving.
        if not fits:
            assert restored._primary.get("persisted") is None
            assert not manager.has_pending()
            assert not restored._cache.has_held_entries()
        assert path.read_bytes() == expected
    finally:
        restored.request_finished(request)
        restored.shutdown()


@pytest.mark.parametrize("filesystem_enabled", [False, True])
@pytest.mark.parametrize("arrival_prefetch", [False, True])
def test_prompt_embeds_bypass_tiering_while_image_transfers_remain_enabled(
    indexed_scheduler, filesystem_enabled, arrival_prefetch
):
    from vllm.distributed.ec_transfer.ec_connector.tiering.scheduler import (
        ECTieringScheduler,
    )
    from vllm.v1.core.sched.output import SchedulerOutput

    request = image_request("A", "supplied-text", modalities=("image", "prompt_embeds"))
    scheduler = indexed_scheduler
    if not filesystem_enabled:
        config = scheduler._vllm_config
        config.ec_transfer_config.ec_connector_extra_config["secondary_tiers"] = []
        scheduler = ECTieringScheduler(config)
    try:
        if arrival_prefetch:
            scheduler.on_new_request(request)
        if filesystem_enabled:
            assert not scheduler.ensure_cache_available(request, 0)
            scheduler._filesystem.drain()
        assert scheduler.ensure_cache_available(request, 0)
        for index in range(2):
            scheduler.update_state_after_alloc(request, index)
        metadata = scheduler.build_connector_meta(SchedulerOutput.make_empty())
        assert set(metadata.loads) == ({"A"} if filesystem_enabled else set())
        assert set(metadata.saves) == (set() if filesystem_enabled else {"A"})
        assert scheduler._cache.get("supplied-text") is None
    finally:
        scheduler.request_finished(request)
        scheduler.shutdown()


@pytest.fixture
def pending_probe_scheduler(monkeypatch, request):
    from vllm.distributed.ec_transfer.ec_connector.tiering import scheduler as module

    secondary = _FakeSecondary()
    secondary.lookup_pending = True
    monkeypatch.setattr(module, "ECFileSystemTierManager", lambda **kwargs: secondary)
    return request.getfixturevalue("indexed_scheduler"), secondary


def test_arrival_promotes_pending_hit_before_pinning_cpu_hit(pending_probe_scheduler):
    scheduler, secondary = pending_probe_scheduler
    primary = scheduler._primary
    primary.alloc("busy", primary.num_blocks - 2)
    primary.alloc("A", 2, (2, 32))
    primary.mark_ready("A")
    digest = scheduler._tiering_manager._namespace_digest
    key_b = build_ec_cache_key(digest, "B", "image", 2, 128)
    first = image_request("B", request_id="first")
    scheduler.on_new_request(first)
    assert secondary.lookups == [key_b]
    assert not secondary.read_submissions

    secondary.entries.add(key_b)
    secondary.lookup_pending = False
    scheduler.on_new_request(image_request("A", request_id="second"))
    assert secondary.read_submissions == [key_b]
    assert primary.get("A") is None
    _complete_promotion(secondary)
    assert scheduler.ensure_cache_available(first, 0)
    assert scheduler.has_cache_item("B")


def test_prefetch_probes_polled_once_per_request_pass(pending_probe_scheduler):
    """Each pass scans pending probes at most once and keeps shared waiters."""
    scheduler, secondary = pending_probe_scheduler
    scheduler._primary.alloc("ready", 2, (2, 32))
    scheduler._primary.mark_ready("ready")
    identifiers = ("A", "B", "C", "D")
    digest = scheduler._tiering_manager._namespace_digest
    keys = [build_ec_cache_key(digest, key, "image", 2, 128) for key in identifiers]
    hit, miss = keys[:2]
    first = image_request("ready", *identifiers, request_id="first")
    second = image_request("A", "B", request_id="second")

    scheduler.on_new_request(first)
    assert secondary.lookups == keys
    secondary.lookups.clear()
    assert scheduler.ensure_cache_available(first, 0, set(identifiers))
    assert not secondary.lookups
    assert not scheduler.ensure_cache_available(first, 0)
    assert secondary.lookups == keys * 2

    secondary.lookups.clear()
    scheduler.on_new_request(second)
    assert secondary.lookups == keys + [hit, miss]
    scheduler.request_finished(first)
    secondary.lookups.clear()
    secondary.entries.add(hit)
    secondary.lookup_pending = False
    scheduler._tiering_manager.poll()
    assert secondary.lookups == [hit, miss]
    assert secondary.read_submissions == [hit]
    _complete_promotion(secondary)
    assert scheduler.ensure_cache_available(second, 0)
    assert scheduler.has_cache_item("A")
    assert not scheduler.has_cache_item("B")
    assert not scheduler._primary.get("A").evictable
    scheduler.request_finished(second)
    assert scheduler._primary.get("A").evictable


def test_mixed_images_prefetch_both_and_gpu_hits_bypass_file_waits(
    indexed_scheduler,
):
    scheduler = indexed_scheduler
    request = image_request("A", "B")
    scheduler.on_new_request(request)
    # A concurrent request may have populated B on GPU while its prefetch runs.
    assert scheduler.ensure_cache_available(request, 0, {"A", "B"})
    assert scheduler._primary.get("A") is not None
    assert scheduler._primary.get("B") is not None


def test_cpu_ready_gpu_miss_loads_without_filesystem_read(indexed_scheduler):
    scheduler = indexed_scheduler
    request = image_request("A")
    scheduler._primary.alloc("A", 2, (2, 32))
    scheduler._primary.mark_ready("A")
    scheduler.on_new_request(request)
    assert scheduler.ensure_cache_available(request, 0, set())
    assert not scheduler._tiering_manager._pending_reads
    scheduler.update_state_after_alloc(request, 0)
    assert "A" in scheduler._pending_loads


@pytest.mark.parametrize("indexed_scheduler", [{"image": 128}], indirect=True)
def test_deepstack_promotion_sizes_blocks_like_eccpu(indexed_scheduler):
    scheduler = indexed_scheduler
    scheduler.on_new_request(image_request("A"))
    entry = scheduler._primary.get("A")
    assert entry is not None
    assert entry.shape == (2, 128)
    assert len(entry.block_ids) == scheduler._num_blocks(entry.shape) == 8
    assert len(entry.block_ids) * scheduler._primary.block_size_bytes == 512


@pytest.mark.parametrize("copies", [1, 2])
def test_arrival_holds_ready_cpu_copy_even_with_gpu_hit(indexed_scheduler, copies):
    scheduler = indexed_scheduler
    primary = scheduler._primary
    primary.alloc("A", 2, (2, 32))
    primary.mark_ready("A")
    primary.alloc("busy", primary._region.num_blocks - 2)
    request = image_request(*(["A"] * copies))
    scheduler.on_new_request(request)
    scheduler.on_new_request(request)
    assert primary.alloc("B", 2) is None
    assert not scheduler._tiering_manager._pending_reads
    assert scheduler.ensure_cache_available(request, 0, {"A"})
    assert primary.alloc("B", 2) is None
    if copies == 2:
        assert scheduler.ensure_cache_available(request, 2, {"A"})
        assert primary.alloc("B", 2) is None
    assert scheduler.ensure_cache_available(request, 2 * copies, set())
    scheduler._tiering_manager.release_prefetch(request.request_id)
    assert primary.alloc("B", 2) is not None


@pytest.mark.parametrize("at_admission", ["gpu_hit", "space_freed", "still_full"])
def test_failed_arrival_prefetch_is_retried_on_gpu_miss(
    indexed_scheduler, at_admission
):
    scheduler = indexed_scheduler
    primary = scheduler._primary
    request = image_request("A")
    primary.alloc("busy", primary._region.num_blocks)
    primary.mark_ready("busy")
    primary.pin("busy")
    scheduler.on_new_request(request)
    assert primary.get("A") is None
    assert not scheduler._tiering_manager._pending_reads

    if at_admission != "still_full":
        primary.unpin("busy")
    if at_admission == "space_freed":
        scheduler.ensure_cache_available(request, 0, set())
        scheduler._filesystem.drain()
        scheduler._tiering_manager.poll()
        assert scheduler.ensure_cache_available(request, 0, set())
        scheduler.update_state_after_alloc(request, 0)
        assert "A" in scheduler._pending_loads
    else:
        gpu_hits = {"A"} if at_admission == "gpu_hit" else set()
        assert scheduler.ensure_cache_available(request, 0, gpu_hits)
        assert not scheduler.has_cache_item("A")
        assert not scheduler._tiering_manager._pending_reads
        assert primary.get("busy").evictable == (at_admission == "gpu_hit")


@pytest.mark.parametrize("indexed_scheduler", [{"image": 196608}], indirect=True)
def test_admission_retry_holds_one_image_and_recomputes_the_other(indexed_scheduler):
    """Two images fit individually; failed arrival must not cause eviction loops."""
    scheduler = indexed_scheduler
    primary = scheduler._primary
    # Each image occupies 768 KiB; together they exceed the 1 MiB CPU tier.
    primary.alloc("busy", primary._region.num_blocks)
    request = image_request("A", "B")
    scheduler.on_new_request(request)
    primary.discard("busy")
    assert not scheduler.ensure_cache_available(request, 0, set())
    scheduler._filesystem.drain()
    assert scheduler.ensure_cache_available(request, 0, set())
    assert scheduler.has_cache_item("A")
    assert not scheduler.has_cache_item("B")
    assert not scheduler._tiering_manager.has_pending()
    scheduler.request_finished(request)
    assert primary.alloc("pressure", primary._region.num_blocks) is not None


def _wait_for_admission(scheduler, request):
    deadline = time.monotonic() + 10
    while not scheduler.ensure_cache_available(request, 0):
        if time.monotonic() >= deadline:
            pytest.fail(f"Cache admission timed out for request {request.request_id!r}")
        time.sleep(0.001)


@pytest.mark.parametrize("pending", [False, True], ids=["stored", "write-in-flight"])
def test_reset_prevents_promotion_of_old_writes(indexed_scheduler, pending):
    scheduler = indexed_scheduler
    manager = scheduler._tiering_manager
    primary = scheduler._primary

    def save(value):
        entry = primary.alloc("saved", 2, (2, 32))
        for view in primary.block_views(entry.block_ids):
            view[:] = bytes([value]) * len(view)
        primary.mark_ready("saved")
        manager.register_cpu_save("saved", "image", 2)
        manager.on_cpu_save_completed("saved")

    old_key = build_ec_cache_key(manager._namespace_digest, "saved", "image", 2, 128)
    save(1)
    if not pending:
        scheduler._filesystem.drain()
        manager.poll()
    scheduler.reset()
    scheduler._filesystem.drain()
    manager.poll()

    request = image_request("saved")
    scheduler.on_new_request(request)
    _wait_for_admission(scheduler, request)
    assert scheduler._filesystem.contains(old_key)
    assert not scheduler.has_cache_item("saved")
    scheduler.request_finished(request)

    # A new save under the same identifier must still survive CPU eviction.
    save(2)
    scheduler._filesystem.drain()
    manager.poll()
    scheduler._cache.reset()
    request = image_request("saved")
    scheduler.on_new_request(request)
    _wait_for_admission(scheduler, request)
    assert scheduler.has_cache_item("saved")
    entry = primary.get("saved")
    assert b"".join(primary.block_views(entry.block_ids)) == bytes([2]) * 128
    scheduler.request_finished(request)


@pytest.mark.parametrize(
    "completed", [False, True], ids=["read-in-flight", "prefetched"]
)
def test_cache_reset_during_filesystem_read_keeps_admission_working(
    indexed_scheduler, completed
):
    scheduler = indexed_scheduler
    primary = scheduler._primary
    request = image_request("A")
    scheduler.on_new_request(request)
    assert scheduler._tiering_manager._pending_reads
    if completed:
        scheduler._filesystem.drain()
        scheduler._tiering_manager.poll()
        assert scheduler.has_cache_item("A")
    scheduler.reset()
    scheduler._filesystem.drain()
    _wait_for_admission(scheduler, request)
    assert primary.get("A") is None
    scheduler.request_finished(request)
    assert primary.alloc("pressure", primary._region.num_blocks) is not None


def test_waiting_request_hold_does_not_keep_engine_stepping(indexed_scheduler):
    scheduler = indexed_scheduler
    scheduler._primary.alloc("C", 2, (2, 32))
    scheduler._primary.mark_ready("C")
    scheduler.on_new_request(image_request("C", request_id="waiting"))
    assert not scheduler._primary.get("C").evictable
    assert not scheduler.has_pending_push_work()


def test_cpu_full_is_feature_miss_but_submitted_read_stays_pending(
    indexed_scheduler, monkeypatch
):
    from threading import Event

    from vllm.distributed.ec_transfer.ec_connector.tiering import executor

    scheduler = indexed_scheduler
    primary = scheduler._primary
    release = Event()
    load_entry = executor.load_entry

    def blocked_load(*args, **kwargs):
        assert release.wait(timeout=10)
        return load_entry(*args, **kwargs)

    monkeypatch.setattr(executor, "load_entry", blocked_load)
    try:
        scheduler.on_new_request(image_request("A"))
        primary.alloc("busy", primary._region.num_blocks - 2)
        assert not scheduler.ensure_cache_available(image_request("A"), 0, set())
        scheduler.on_new_request(image_request("B"))
        assert scheduler.ensure_cache_available(image_request("B"), 0, set())
        assert not scheduler.has_cache_item("B")
        assert primary.get("A") is not None
        assert primary.get("B") is None
        assert len(scheduler._tiering_manager._pending_reads) == 1
    finally:
        release.set()


def test_async_arrival_prefetch_survives_one_of_two_request_cancellations(
    indexed_scheduler,
):
    from threading import Event
    from time import monotonic

    from vllm.distributed.ec_transfer.ec_connector.tiering.io import store_entry
    from vllm.distributed.ec_transfer.ec_connector.tiering.layout import (
        get_ec_entry_path,
        get_ec_temporary_path,
    )

    scheduler = indexed_scheduler
    manager = scheduler._tiering_manager
    filesystem = scheduler._filesystem
    key = build_ec_cache_key(manager._namespace_digest, "late", "image", 2, 128)
    path = get_ec_entry_path(filesystem._root_dir, manager._namespace_digest, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    store_entry(
        path,
        get_ec_temporary_path(path, "late", "0" * 32),
        [memoryview(bytes(128))],
        128,
    )
    first = image_request("late", request_id="first")
    second = image_request("late", request_id="second")
    scheduler.on_new_request(first)
    scheduler.on_new_request(second)
    manager.request_finished(first.request_id)
    deadline = monotonic() + 5
    while not ((entry := scheduler._primary.get("late")) is not None and entry.ready):
        assert monotonic() < deadline
        manager.poll()
        Event().wait(0.001)
    assert not entry.evictable
    assert scheduler.ensure_cache_available(second, 0, set())
    scheduler.update_state_after_alloc(second, 0)
    assert "late" in scheduler._pending_loads
    manager.request_finished(second.request_id)


@pytest.mark.parametrize("cpu_ready", [False, True])
@pytest.mark.parametrize("cached_count", [2, 3])
def test_connector_original_interface_uses_fresh_gpu_query(
    indexed_scheduler, cpu_ready, cached_count
):
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
    from vllm.distributed.ec_transfer.ec_connector.tiering.connector import (
        ECTieringConnector,
    )
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

    connector = ECTieringConnector(
        indexed_scheduler._vllm_config, ECConnectorRole.SCHEDULER
    )
    cache = EncoderCacheManager(cache_size=4)
    resident = image_request("A", request_id="resident", num_embeds=cached_count)
    cache.allocate(resident, 0)
    cache.free(resident)
    connector.bind_encoder_cache_query(cache.get_cached_num_encoder_embeds)
    request = image_request("A")
    scheduler = connector.connector_scheduler
    assert scheduler is not None
    assert scheduler._tiering_manager is not None
    try:
        if cpu_ready:
            scheduler._primary.alloc("A", 2, (2, 32))
            scheduler._primary.mark_ready("A")
        elif cached_count == 2:
            scheduler._primary.alloc("busy", scheduler._primary._region.num_blocks)
        references = {key: set(refs) for key, refs in cache.cached.items()}
        reclaimable = cache.num_freeable_slots
        if cached_count != 2 and not cpu_ready:
            assert not connector.ensure_cache_available(request, 0)
            assert scheduler._tiering_manager._pending_reads
            return
        assert connector.ensure_cache_available(request, 0)
        assert cache.cached == references
        assert cache.num_freeable_slots == reclaimable
        assert not scheduler._tiering_manager._pending_reads
        assert "A" not in scheduler._pending_loads
        # The callback is evaluated again, rather than retaining an arrival snapshot.
        other = image_request("B", num_embeds=4)
        assert cache.can_allocate(other, 0, 4, 0)
        cache.allocate(other, 0)
        assert cache.get_cached_num_encoder_embeds(request, 0) is None
        if cpu_ready:
            assert connector.ensure_cache_available(request, 0)
        else:
            scheduler._primary.discard("busy")
            assert not connector.ensure_cache_available(request, 0)
            assert scheduler._tiering_manager._pending_reads
    finally:
        connector.shutdown()


def test_default_connector_hooks_preserve_cpu_cache(indexed_scheduler):
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
    from vllm.distributed.ec_transfer.ec_connector.cpu.connector import ECCPUConnector

    connector = ECCPUConnector(
        indexed_scheduler._vllm_config, ECConnectorRole.SCHEDULER
    )
    try:
        scheduler = connector.connector_scheduler
        assert scheduler is not None
        cache = scheduler._cache
        entry = cache.alloc("A", 1, (2, 32))
        cache.mark_ready("A")

        def unexpected_query(request, input_id):
            raise AssertionError("CPU-only connector must not query GPU cache")

        connector.bind_encoder_cache_query(unexpected_query)
        connector.on_new_request(image_request("A"))
        assert connector.has_cache_item("A")
        assert cache.get("A") is entry
        assert entry.ready and entry.evictable
    finally:
        connector.shutdown()


@pytest.mark.parametrize("full_filesystem", [False, True], ids=["room", "full"])
def test_gpu_republish_writes_through_to_filesystem(
    indexed_scheduler, tmp_path, full_filesystem
):
    from vllm.distributed.ec_transfer.ec_connector.cpu.common import ECCPUWorkerMetadata
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ECConnectorOutput

    scheduler = indexed_scheduler
    request = image_request("hot")
    scheduler.bind_encoder_cache_query(lambda req, i: req.get_num_encoder_embeds(i))
    scheduler.on_new_request(request)
    assert scheduler.ensure_cache_available(request, 0, {"hot"})
    step = SchedulerOutput.make_empty()
    step.num_scheduled_tokens[request.request_id] = 2
    meta = scheduler.build_connector_meta(step)
    assert set(meta.saves) == {"hot"}
    before = set(tmp_path.rglob("*.ec"))
    worker = ECCPUWorkerMetadata(completed_saves=["hot"])
    scheduler.update_connector_output(
        ECConnectorOutput(ec_connector_worker_meta=worker)
    )
    filesystem = scheduler._filesystem
    assert filesystem is not None
    filesystem.drain()
    scheduler._tiering_manager.poll()
    assert scheduler.has_cache_item("hot")
    after = set(tmp_path.rglob("*.ec"))
    assert len(after - before) == 1
    assert len(before - after) == int(full_filesystem)
    scheduler.request_finished(request)
    assert scheduler._cache.get("hot").evictable
