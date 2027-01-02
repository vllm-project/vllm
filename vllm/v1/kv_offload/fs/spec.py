# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Spec for direct device <-> filesystem offloading."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from typing_extensions import override

from vllm.utils.math_utils import round_up
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    KVCacheAccess,
    Locality,
    OffloadingManager,
    OffloadingParent,
    OffloadingSpec,
    OffloadingWorker,
    StoreTrigger,
)
from vllm.v1.kv_offload.config import (
    OffloadingConfig,
    check_path_option,
    get_bool_option,
    get_int_option,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.factory import resolve_enable_kv_events
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.factory import FSWorkerFactory
from vllm.v1.kv_offload.fs.manager import DEFAULT_INDEX_SIZE, FSOffloadingManager


class FSOffloadingSpec(OffloadingSpec):
    """Offloads KV directly between device memory and files, with the worker
    backend picked by the fs_backend key (see FSWorkerFactory)."""

    STORE_TRIGGERS_ALLOWED = (
        StoreTrigger.ON_COMPUTE,
        StoreTrigger.ON_PREEMPTION,
    )
    extra_config_keys = OffloadingSpec.extra_config_keys | {
        "root_dir",
        "fs_index_size",
        "enable_kv_events",
        "locality",
    }

    @classmethod
    @override
    def get_extra_config_keys(cls, extra_config: Mapping[str, Any]) -> frozenset[str]:
        worker_cls = FSWorkerFactory.get_worker_cls(extra_config)
        return (
            cls.extra_config_keys
            | FSWorkerFactory.extra_config_keys
            | worker_cls.extra_config_keys
        )

    @classmethod
    @override
    def kv_cache_access(cls, extra_config: Mapping[str, Any]) -> KVCacheAccess:
        return FSWorkerFactory.kv_cache_access(extra_config)

    def __init__(self, config: OffloadingConfig):
        super().__init__(config)
        self.kv_events_config = replace(
            self.kv_events_config, primary_removal_expected=False
        )
        # Fail at startup, on the scheduler too, if the backend is unknown or
        # misconfigured.
        worker_cls = FSWorkerFactory.get_worker_cls(self.extra_config)
        worker_cls.validate_extra_config(self.extra_config)
        self.root_dir: str = check_path_option(
            "root_dir", self.extra_config.get("root_dir")
        )
        if get_int_option(self.extra_config, "sync_load_budget_bytes", 0):
            raise ValueError(
                "sync_load_budget_bytes is not supported by FSOffloadingSpec. "
                "Remove sync_load_budget_bytes from kv_connector_extra_config or use "
                "a spec that supports it."
            )
        index_size = self.extra_config.get("fs_index_size", DEFAULT_INDEX_SIZE)
        # bool is an int subclass, so compare the exact type.
        if type(index_size) is not int:
            raise ValueError(f"fs_index_size must be an integer, got {index_size!r}")
        if index_size <= 0:
            raise ValueError(f"fs_index_size must be > 0, got {index_size}")
        self.index_size = index_size
        locality = self.extra_config.get("locality")
        self.locality = Locality(locality) if locality is not None else None
        self.enable_kv_events = get_bool_option(
            self.extra_config, "enable_kv_events", False
        )
        # The `fs` secondary tier reads whole CPU rows and deletes shorter files.
        # Only a file with all KV of a chunk is padded to the row: the tier must
        # not load a file with one rank's part.
        self.min_file_size = 0
        if config.replicated_layout or config.parallel.world_size == 1:
            self.min_file_size = round_up(
                config.worker_kv_bytes_per_block * self.blocks_per_chunk,
                SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
            )
        # Same naming as the `fs` secondary tier, so either can read the other's
        # files (with one rank, or KV replicated across ranks).
        self.file_mapper = FileMapper.from_offloading_spec(
            root_dir=self.root_dir,
            offloading_spec=self,
            blocks_per_file=self.blocks_per_chunk,
            parallel_agnostic=True,
        )
        # Replicated ranks share one file.
        self.replicated_layout = self.file_mapper.ranks_share_one_file

        self._manager: OffloadingManager | None = None
        self._worker: OffloadingWorker | None = None

    @override
    def get_manager(
        self, offloading_parent: OffloadingParent | None
    ) -> OffloadingManager:
        if self._manager is None:
            self._manager = FSOffloadingManager(
                file_mapper=self.file_mapper,
                index_size=self.index_size,
                enable_events=resolve_enable_kv_events(
                    self.kv_events_config,
                    self.enable_kv_events,
                    "FSOffloadingSpec",
                ),
                locality=self.locality,
            )
        return self._manager

    @override
    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            self._worker = FSWorkerFactory.create_worker(
                self.extra_config,
                file_mapper=self.file_mapper,
                blocks_per_file=self.blocks_per_chunk,
                min_file_size=self.min_file_size,
                device=kv_caches.tensors[0].tensor.device,
                kv_caches=kv_caches,
                root_dir=self.root_dir,
            )
        return self._worker
