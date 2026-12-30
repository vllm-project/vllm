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
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalPageMapping,
    CopyRun,
    KVCacheAccess,
    Locality,
    OffloadingManager,
    OffloadingParent,
    OffloadingSpec,
    OffloadingWorker,
)
from vllm.v1.kv_offload.canonical_layout import (
    canonical_tensor_layout,
    page_fragments,
    validate_canonical_refs,
)
from vllm.v1.kv_offload.config import OffloadingConfig, get_bool_option, get_int_option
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

    supports_canonical_layout = True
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
        if get_int_option(self.extra_config, "sync_load_budget_bytes", 0):
            raise ValueError(
                "sync_load_budget_bytes is not supported by FSOffloadingSpec. "
                "Remove sync_load_budget_bytes from kv_connector_extra_config or use "
                "a spec that supports it."
            )
        self.index_size = int(
            self.extra_config.get("fs_index_size", DEFAULT_INDEX_SIZE)
        )
        locality = self.extra_config.get("locality")
        self.locality = Locality(locality) if locality is not None else None
        self.enable_kv_events = get_bool_option(
            self.extra_config, "enable_kv_events", False
        )
        # The FS tier reads whole CPU rows, which have a slot for each rank, or fewer if
        # ranks hold the same KV, and deletes shorter files. Ranks that can write a file
        # together write such a row. Otherwise, each rank has its own file, under
        # another name.
        parallel = config.parallel
        num_slots = 1 if config.replicated_layout else parallel.world_size
        num_slots //= config.canonical_kv_replicas
        slot_size = config.worker_kv_bytes_per_block * self.blocks_per_chunk
        row_size = round_up(
            num_slots * slot_size, SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
        )
        # Room for a block's pages in a file, which get_worker() checks.
        self._room_per_block = config.worker_kv_bytes_per_block
        self.per_rank_files = False
        if config.canonical_layout and parallel.world_size > 1:
            if not parallel.single_host:
                raise ValueError(
                    "FSOffloadingSpec supports canonical_layout with several workers "
                    "only if the 'mp' executor runs all of them on one host. With "
                    "Ray on one host, use TieringOffloadingSpec with an 'fs' "
                    "secondary tier. Otherwise, remove canonical_layout."
                )
            # The canonical pages fill all slots, and every rank writes parts of them.
            self._room_per_block *= num_slots
            self.file_layout = FileLayout(
                row_size, num_ranks=parallel.world_size, rank_index=parallel.rank
            )
        elif num_slots == 1:
            self.file_layout = FileLayout(row_size)
        # Direct I/O rewrites whole 4 KiB sectors: ranks must not share one.
        elif parallel.single_host and slot_size % 4096 == 0:
            self.file_layout = FileLayout(
                row_size,
                slot_offset=parallel.rank * slot_size,
                num_ranks=parallel.world_size,
                rank_index=parallel.rank,
            )
        else:
            self.per_rank_files = True
            self.file_layout = FileLayout()
        self.shared_files = self.file_layout.num_ranks > 1
        # Same naming as the FS secondary tier for whole rows, so either can read the
        # other's files.
        self.file_mapper = FileMapper.from_offloading_spec(
            root_dir=root_dir,
            offloading_spec=self,
            blocks_per_file=self.blocks_per_chunk,
            parallel_agnostic=True,
            # Ranks that write a file together use the name that the scheduler looks up.
            rank=0 if self.shared_files else parallel.rank,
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
                    "secondary tier of TieringOffloadingSpec cannot load: %s.",
                    "one worker's part of a chunk is not a multiple of 4 KiB, which "
                    "another blocks_per_chunk can change"
                    if self.config.parallel.single_host
                    else "only the 'mp' executor on one host can share a file",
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
                shared_files=self.shared_files,
            )
        return self._manager

    @override
    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            if self.config.canonical_layout:
                mappings = validate_canonical_refs(self.config, kv_caches)
                _reject_shared_sectors(mappings, self.file_layout.num_ranks)
            else:
                kv_caches = map_pages_as_is(kv_caches)
            if self.shared_files:
                needed = max(
                    offset + size
                    for offset, size in canonical_tensor_layout(
                        kv_caches.group_data_refs,
                        len(kv_caches.tensors),
                        packed=kv_caches.packed,
                    )
                )
                if needed > self._room_per_block:
                    raise ValueError(
                        "FSOffloadingSpec stores the KV of all workers in one file. "
                        f"The pages of a block need {needed} bytes in it, but there is "
                        f"room for {self._room_per_block}: cache groups with different "
                        "block strides overlay each other. With the 'ray' executor and "
                        "without canonical_layout, each worker writes its own file."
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


def map_pages_as_is(kv_caches: CanonicalKVCaches) -> CanonicalKVCaches:
    """The same KV caches, with mappings that keep this worker's padded pages."""

    def map_as_is(ref: CanonicalKVCacheRef) -> CanonicalKVCacheRef:
        size = ref.page_size_bytes
        padded_size = kv_caches.tensors[ref.tensor_idx].page_size_bytes
        run = CopyRun(
            local_offset=0,
            canonical_offset=0,
            fragment_size=size,
            num_fragments=1,
            local_stride=size,
            canonical_stride=size,
        )
        mapping = CanonicalPageMapping(
            canonical_page_size_bytes=padded_size,
            local_page_size_bytes=size,
            runs=(run,),
            num_writers=1,
            writer_index=0,
            parallelism_agnostic=False,
        )
        return replace(ref, mapping=mapping)

    return replace(
        kv_caches,
        group_data_refs=[
            [map_as_is(ref) for ref in refs] for refs in kv_caches.group_data_refs
        ],
    )


def _reject_shared_sectors(
    mappings: list[CanonicalPageMapping], num_ranks: int
) -> None:
    """Reject canonical pages with a sector that two workers write parts of.

    Direct I/O rewrites whole 4 KiB sectors, so one of them could lose its bytes. Two
    workers share a sector only if a part of each starts or ends inside it, so
    each worker checks its own parts.
    """
    if all(mapping.num_writers == num_ranks for mapping in mappings):
        return  # One worker writes the whole file.
    for mapping in mappings:
        for _, offset, size in page_fragments(mapping):
            if offset % 4096 or size % 4096:
                raise ValueError(
                    "FSOffloadingSpec cannot use canonical_layout with this model, "
                    "KV cache layout and number of workers: this worker's part of a "
                    f"KV page has {size} bytes at offset {offset}, so two workers "
                    "would write into one 4096-byte disk sector. Use "
                    "TieringOffloadingSpec with an 'fs' secondary tier, or remove "
                    "canonical_layout."
                )
