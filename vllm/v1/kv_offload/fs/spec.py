# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Spec for direct device <-> filesystem offloading."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from typing_extensions import override

from vllm.logger import init_logger
from vllm.utils.math_utils import round_up
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    KVCacheAccess,
    Locality,
    OffloadingManager,
    OffloadingParent,
    OffloadingSpec,
    OffloadingWorker,
)
from vllm.v1.kv_offload.config import OffloadingConfig, get_bool_option
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.factory import resolve_enable_kv_events
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.common import FileLayout
from vllm.v1.kv_offload.fs.factory import FSWorkerFactory
from vllm.v1.kv_offload.fs.manager import DEFAULT_INDEX_SIZE, FSOffloadingManager

logger = init_logger(__name__)


class FSOffloadingSpec(OffloadingSpec):
    """Offloads KV directly between device memory and files, with the worker
    backend picked by the fs_backend key (see FSWorkerFactory)."""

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
        # Fail at startup, on the scheduler too, if the backend is unknown.
        FSWorkerFactory.get_worker_cls(self.extra_config)
        root_dir = self.extra_config.get("root_dir")
        if not root_dir:
            raise ValueError("root_dir must be specified in kv_connector_extra_config")
        self.root_dir: str = root_dir
        self.index_size = int(
            self.extra_config.get("fs_index_size", DEFAULT_INDEX_SIZE)
        )
        locality = self.extra_config.get("locality")
        self.locality = Locality(locality) if locality is not None else None
        self.enable_kv_events = get_bool_option(
            self.extra_config, "enable_kv_events", False
        )
        # The FS tier reads whole CPU rows, which have a slot for each rank, and
        # deletes shorter files. Ranks that can write a file together write such a
        # row. Otherwise, each rank has its own file, under another name.
        parallel = config.parallel
        num_slots = 1 if config.replicated_layout else parallel.world_size
        slot_size = config.worker_kv_bytes_per_block * self.blocks_per_chunk
        self.per_rank_files = num_slots > 1 and not (
            parallel.single_host
            # Direct I/O rewrites whole 4 KiB sectors: ranks must not share one.
            and slot_size % 4096 == 0
            # Pipeline stages name their files differently. A name for all of them
            # would also have to tell two layer splits apart.
            and parallel.pp_size == 1
        )
        row_size = round_up(
            num_slots * slot_size, SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
        )
        num_ranks = 1 if self.per_rank_files else num_slots
        rank_index = parallel.rank if num_ranks > 1 else 0
        self.file_layout = FileLayout(
            min_size=0 if self.per_rank_files else row_size,
            slot_offset=rank_index * slot_size,
            num_ranks=num_ranks,
            rank_index=rank_index,
        )
        # Same naming as the FS secondary tier for whole rows, so either can read the
        # other's files.
        self.file_mapper = FileMapper.from_offloading_spec(
            root_dir=root_dir,
            offloading_spec=self,
            blocks_per_file=self.blocks_per_chunk,
            parallel_agnostic=True,
            # Ranks that write a file together use the name that the scheduler looks up.
            rank=0 if num_ranks > 1 else parallel.rank,
            per_rank_files=self.per_rank_files,
        )

        self._manager: OffloadingManager | None = None
        self._worker: OffloadingWorker | None = None

    @override
    def get_manager(
        self, offloading_parent: OffloadingParent | None
    ) -> OffloadingManager:
        if self._manager is None:
            if self.per_rank_files:
                logger.info(
                    "FSOffloadingSpec writes one file per worker, which the 'fs' "
                    "secondary tier of TieringOffloadingSpec cannot load."
                )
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
            if self.file_layout.num_ranks > 1:
                needed = sum(t.page_size_bytes for t in kv_caches.tensors)
                slot = self.config.worker_kv_bytes_per_block
                if needed > slot:
                    raise ValueError(
                        "FSOffloadingSpec stores the KV of all workers in one file. "
                        f"This worker needs {needed} bytes per block, but its slot has "
                        f"{slot}: cache groups with different block strides overlay "
                        "each other."
                    )
            self._worker = FSWorkerFactory.create_worker(
                self.extra_config,
                file_mapper=self.file_mapper,
                blocks_per_file=self.blocks_per_chunk,
                file_layout=self.file_layout,
                device=kv_caches.tensors[0].tensor.device,
                kv_caches=kv_caches,
                root_dir=self.root_dir,
            )
        return self._worker
