# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for CPU offload memory backend selection in offloading specs."""

import mmap
from typing import Any
from unittest.mock import MagicMock

import pytest

import vllm.v1.kv_offload.tiering.spec as tiering_spec_module
from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.v1.kv_offload.config import OffloadAccessMode, OffloadingConfig
from vllm.v1.kv_offload.cpu.memory import (
    HUGEPAGE_2MB,
    CPUOffloadMemoryBackend,
)
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

PAGE_SIZE = mmap.PAGESIZE


def _make_offloading_config(
    extra_config: dict[str, Any], *, world_size: int = 1, rank: int = 0
) -> OffloadingConfig:
    return make_offloading_config(
        spec_name=None,
        cpu_bytes_to_use=None,
        worker_kv_bytes_per_block=PAGE_SIZE,
        world_size=world_size,
        rank=rank,
        extra_config=extra_config,
    )


def _recording_shared_region(created: list[Any]) -> type:
    class RecordingSharedOffloadRegion:
        def __init__(
            self,
            engine_id: str,
            num_chunks: int,
            rank: int | None,
            kv_bytes_per_chunk: int,
            cpu_page_size: int,
            memory_config: Any = None,
            **kwargs: Any,
        ) -> None:
            self.engine_id = engine_id
            self.num_chunks = num_chunks
            self.rank = rank
            self.kv_bytes_per_chunk = kv_bytes_per_chunk
            self.cpu_page_size = cpu_page_size
            self.memory_config = memory_config
            self.mmap_path = memory_config.mmap_path(engine_id)
            self.kv_view = memoryview(bytearray(num_chunks * kv_bytes_per_chunk))
            created.append(self)

        def create_kv_memoryview(self) -> memoryview:
            return self.kv_view

        def cleanup(self) -> None:
            self.kv_view.release()

    return RecordingSharedOffloadRegion


def test_cpu_offloading_spec_keeps_default_backend() -> None:
    extra_config = {"cpu_bytes_to_use": 4 * PAGE_SIZE}
    spec = CPUOffloadingSpec(_make_offloading_config(extra_config))

    assert spec.cpu_memory_config.backend == CPUOffloadMemoryBackend.DEFAULT
    assert spec.cpu_memory_config.effective_backend == CPUOffloadMemoryBackend.SHM
    assert spec.num_chunks == 4


@pytest.mark.parametrize("backend", ["shm", "hugetlbfs"])
def test_cpu_offloading_spec_rejects_explicit_shared_backend(
    backend: str,
) -> None:
    extra_config: dict[str, Any] = {
        "cpu_bytes_to_use": 4 * PAGE_SIZE,
        "cpu_memory_backend": backend,
    }

    with pytest.raises(ValueError, match="only supported by TieringOffloadingSpec"):
        CPUOffloadingSpec(_make_offloading_config(extra_config))


def test_tiering_offloading_spec_default_keeps_shared_shm_backend() -> None:
    extra_config = {
        "cpu_bytes_to_use": 4 * PAGE_SIZE,
        "spec_name": "TieringOffloadingSpec",
    }
    spec = TieringOffloadingSpec(_make_offloading_config(extra_config))

    assert spec.cpu_memory_config.backend == CPUOffloadMemoryBackend.DEFAULT
    assert spec.cpu_memory_config.effective_backend == CPUOffloadMemoryBackend.SHM
    assert spec.num_chunks == 4


def test_tiering_spec_threads_memory_config_to_scheduler_and_worker(
    monkeypatch, tmp_path
) -> None:
    created_regions: list[Any] = []
    secondary_views: list[memoryview] = []
    worker_regions: list[Any] = []

    class FakeEndpoint:
        def __init__(self, *args: Any, mmap_region: Any, **kwargs: Any) -> None:
            worker_regions.append(mmap_region)

    class FakeSecondaryTier:
        tier_type = "fake"
        tolerates_off_thread_polling = False
        access_mode = OffloadAccessMode.READWRITE

    def create_secondary_tier(
        tier_config: dict[str, Any],
        parent_ctx: tiering_spec_module.ParentContext,
        offloading_spec: TieringOffloadingSpec,
    ) -> FakeSecondaryTier:
        secondary_views.append(parent_ctx.kv_view)
        return FakeSecondaryTier()

    monkeypatch.setattr(
        tiering_spec_module,
        "SharedOffloadRegion",
        _recording_shared_region(created_regions),
    )
    monkeypatch.setattr(
        tiering_spec_module,
        "_reject_workers_across_nodes",
        lambda: None,
    )
    monkeypatch.setattr(
        tiering_spec_module,
        "LocalCPUEndpoint",
        FakeEndpoint,
    )
    monkeypatch.setattr(tiering_spec_module, "CPUOffloadingWorker", MagicMock())
    monkeypatch.setattr(
        tiering_spec_module.SecondaryTierFactory,
        "create_secondary_tier",
        staticmethod(create_secondary_tier),
    )

    extra_config = {
        "cpu_bytes_to_use": 8 * PAGE_SIZE,
        "spec_name": "TieringOffloadingSpec",
        "cpu_memory_backend": "hugetlbfs",
        "cpu_memory_path": str(tmp_path),
        "secondary_tiers": [{"type": "fake"}],
    }
    spec = TieringOffloadingSpec(
        _make_offloading_config(extra_config, world_size=2, rank=1)
    )

    spec.get_manager(None)
    spec.create_worker(MagicMock())

    scheduler_region = created_regions[0]
    worker_region = created_regions[1]
    assert scheduler_region.rank is None
    assert worker_region.rank == 1
    assert scheduler_region.memory_config is spec.cpu_memory_config
    assert worker_region.memory_config is spec.cpu_memory_config
    assert scheduler_region.mmap_path.startswith(str(tmp_path))
    assert worker_region.mmap_path.startswith(str(tmp_path))
    assert worker_regions == [worker_region]
    assert secondary_views == [scheduler_region.kv_view]


def test_tiering_num_chunks_uses_logical_cpu_bytes_not_hugepage_padding(
    tmp_path,
) -> None:
    extra_config = {
        "cpu_bytes_to_use": PAGE_SIZE + 1,
        "spec_name": "TieringOffloadingSpec",
        "cpu_memory_backend": "hugetlbfs",
        "cpu_memory_path": str(tmp_path),
    }
    spec = TieringOffloadingSpec(_make_offloading_config(extra_config))

    logical_size = spec.num_chunks * spec.kv_bytes_per_chunk
    assert spec.num_chunks == 1
    assert logical_size == PAGE_SIZE
    assert spec.cpu_memory_config.mapped_size(logical_size) == HUGEPAGE_2MB
