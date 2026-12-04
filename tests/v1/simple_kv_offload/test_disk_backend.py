# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-runnable end-to-end tests for the zero-GIL Rust DiskBackend FFI."""

from __future__ import annotations

import time
from unittest.mock import MagicMock

import pytest
import torch

from vllm.v1.simple_kv_offload.disk_backend import DiskBackend
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker


def _stub_pinning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "vllm.v1.simple_kv_offload.disk_backend.pin_tensor", lambda t: None
    )
    monkeypatch.setattr(
        "vllm.v1.simple_kv_offload.disk_backend.unpin_tensor", lambda t: None
    )


@pytest.mark.parametrize("use_page_cache", [False, True])
def test_rust_disk_backend_round_trip_and_stats(
    tmp_path, monkeypatch: pytest.MonkeyPatch, use_page_cache: bool
) -> None:
    _stub_pinning(monkeypatch)
    bpb = 8192
    num_gpu_blocks = 160
    num_disk_slots = 200
    gpu = torch.zeros((num_gpu_blocks, bpb), dtype=torch.int8)
    for blk in range(100):
        gpu[blk] = (
            torch.arange(bpb, dtype=torch.int64)
            .add(blk * 13)
            .remainder(127)
            .to(torch.int8)
        )
    expected = gpu[:100].clone()

    disk_path = tmp_path / "kv.bin"
    backend = DiskBackend()
    backend.init(
        {"kv": gpu},
        gpu.device,
        load_stream=None,
        store_stream=None,
        disk_path=str(disk_path),
        num_disk_slots=num_disk_slots,
        total_block_bytes=bpb,
        num_buffer_slots=2,
        use_page_cache=use_page_cache,
        io_workers_load=4,
        io_workers_store=4,
        use_mock_dma=True,
    )
    try:
        assert disk_path.stat().st_size == num_disk_slots * bpb
        src = list(range(100))
        slots = [i if i < 50 else 199 - (i - 50) for i in range(100)]
        backend.launch_store(src, slots, event_idx=10, compute_stream=0)
        backend.flush_and_sync_all()
        assert backend.poll_hwm(is_store=True) == 10

        gpu.zero_()
        dst = list(range(60, 160))
        backend.launch_load(slots, dst, event_idx=20)
        backend.flush_and_sync_all()
        assert backend.poll_hwm(is_store=False) == 20
        assert torch.equal(gpu[60:160], expected)

        stats = backend.drain_stats()
        assert len(stats) == 2
        assert stats[0][0] is True and stats[0][1] == 100
        assert stats[1][0] is False and stats[1][1] == 100
    finally:
        backend.shutdown()
    assert not disk_path.exists()


@pytest.mark.parametrize(
    ("block_bytes", "use_page_cache", "expect_ok"),
    [
        (4096, False, True),
        (1536, True, True),
        (1536, False, False),
    ],
)
def test_rust_disk_backend_alignment_gate(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    block_bytes: int,
    use_page_cache: bool,
    expect_ok: bool,
) -> None:
    _stub_pinning(monkeypatch)
    gpu = {"k": torch.zeros((4, block_bytes), dtype=torch.int8)}
    disk_path = tmp_path / "align.bin"
    backend = DiskBackend()

    def _init() -> None:
        backend.init(
            gpu,
            gpu["k"].device,
            load_stream=None,
            store_stream=None,
            disk_path=str(disk_path),
            num_disk_slots=4,
            total_block_bytes=block_bytes,
            use_page_cache=use_page_cache,
            use_mock_dma=True,
        )

    if not expect_ok:
        with pytest.raises(AssertionError, match="not aligned"):
            _init()
        return

    _init()
    try:
        assert disk_path.stat().st_size == 4 * block_bytes
    finally:
        backend.shutdown()


def test_worker_integration_with_rust_disk_backend(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_pinning(monkeypatch)
    # Stub torch.cuda.current_stream() for CPU-only test environment.
    fake_stream = MagicMock()
    fake_stream.cuda_stream = 0
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: fake_stream)

    bpb = 4096
    gpu = torch.zeros((16, bpb), dtype=torch.int8)
    gpu[:4] = 42
    disk_path = tmp_path / "worker.bin"

    backend = DiskBackend()
    backend.init(
        {"kv": gpu},
        gpu.device,
        load_stream=None,
        store_stream=None,
        disk_path=str(disk_path),
        num_disk_slots=16,
        total_block_bytes=bpb,
        use_page_cache=False,
        use_mock_dma=True,
    )

    worker = SimpleCPUOffloadWorker(
        vllm_config=MagicMock(),
        kv_cache_config=None,
        cpu_capacity_bytes=0,
        kv_offload_backend="disk",
        disk_path=str(disk_path),
        disk_capacity_bytes=16 * bpb,
    )
    worker._backend = backend

    try:
        # 1. Store GPU blocks 0..4 -> disk slots 4..8
        store_meta = SimpleCPUOffloadMetadata(
            store_event=3,
            store_gpu_blocks=[0, 1, 2, 3],
            store_cpu_blocks=[4, 5, 6, 7],
        )
        worker.bind_connector_metadata(store_meta)
        worker.wait_for_save()

        meta_out = None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            worker.get_finished(set())
            meta_out = worker.build_connector_worker_meta()
            if meta_out is not None:
                break
            time.sleep(0.005)
        assert meta_out is not None
        assert meta_out.completed_store_events == {3: 1}
        worker.clear_connector_metadata()

        # 2. Zero GPU and load disk slots 4..8 -> GPU blocks 8..12
        gpu.zero_()
        load_meta = SimpleCPUOffloadMetadata(
            load_event=7,
            load_cpu_blocks=[4, 5, 6, 7],
            load_gpu_blocks=[8, 9, 10, 11],
            load_event_to_reqs={7: ["req-1"]},
        )
        worker.bind_connector_metadata(load_meta)
        worker.start_load_kv()

        recved: set[str] | None = None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            _, recved = worker.get_finished(set())
            if recved:
                break
            time.sleep(0.005)
        assert recved == {"req-1"}
        assert torch.all(gpu[8:12] == 42)

        # 3. Preemption flush
        worker.handle_preemptions(SimpleCPUOffloadMetadata(need_flush=True))
    finally:
        backend.shutdown()
