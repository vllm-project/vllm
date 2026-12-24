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
    canonical_block_sizes,
    page_fragments,
    validate_canonical_refs,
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
        self.index_size = int(
            self.extra_config.get("fs_index_size", DEFAULT_INDEX_SIZE)
        )
        locality = self.extra_config.get("locality")
        self.locality = Locality(locality) if locality is not None else None
        self.enable_kv_events = get_bool_option(
            self.extra_config, "enable_kv_events", False
        )
        # The FS tier reads whole CPU rows, which have a slot for each rank, or one for
        # ranks that hold the same KV, and deletes shorter files. Ranks that can write a
        # file together write such a row. Otherwise, each rank has its own file, under
        # another name.
        parallel = config.parallel
        self.num_slots = 1 if config.replicated_layout else parallel.world_size
        self.num_slots //= config.canonical_kv_replicas
        slot_size = config.worker_kv_bytes_per_block * self.blocks_per_chunk
        row_size = round_up(
            self.num_slots * slot_size, SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
        )
        self.per_rank_files = False
        if config.canonical_layout and parallel.world_size > 1:
            if not parallel.single_host:
                raise ValueError(
                    "FSOffloadingSpec supports canonical_layout with several workers "
                    "only if the 'mp' executor runs all of them on one host. With "
                    "another executor on one host, use TieringOffloadingSpec with an "
                    "'fs' secondary tier."
                )
            # The canonical pages fill all slots, and every rank writes parts of them.
            self.file_layout = FileLayout(
                row_size, num_ranks=parallel.world_size, rank_index=parallel.rank
            )
        elif self.num_slots == 1:
            self.file_layout = FileLayout(row_size)
        elif (
            parallel.single_host
            # Direct I/O rewrites whole 4 KiB sectors: ranks must not share one.
            and slot_size % 4096 == 0
            # Pipeline stages name their files differently. A name for all of them
            # would also have to tell two layer splits apart.
            and parallel.pp_size == 1
        ):
            self.file_layout = FileLayout(
                row_size,
                slot_offset=parallel.rank * slot_size,
                num_ranks=parallel.world_size,
                rank_index=parallel.rank,
            )
        else:
            self.per_rank_files = True
            self.file_layout = FileLayout()
        # Same naming as the FS secondary tier for whole rows, so either can read the
        # other's files.
        self.file_mapper = FileMapper.from_offloading_spec(
            root_dir=root_dir,
            offloading_spec=self,
            blocks_per_file=self.blocks_per_chunk,
            parallel_agnostic=True,
            # Ranks that write a file together use the name that the scheduler looks up.
            rank=0 if self.file_layout.num_ranks > 1 else parallel.rank,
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
            room = self.config.worker_kv_bytes_per_block
            if self.config.canonical_layout:
                mappings = validate_canonical_refs(self.config, kv_caches)
                _reject_shared_sectors(mappings, self.file_layout.num_ranks)
                room *= self.num_slots
            else:
                kv_caches = map_pages_as_is(kv_caches)
            if self.file_layout.num_ranks > 1:
                block_sizes = canonical_block_sizes(
                    kv_caches.group_data_refs, len(kv_caches.tensors)
                )
                needed = sum(block_sizes)
                if needed > room:
                    raise ValueError(
                        "FSOffloadingSpec stores the KV of all workers in one file. "
                        f"The pages of a block need {needed} bytes in it, but there is "
                        f"room for {room}: cache groups with different block strides "
                        "overlay each other."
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
                    f"KV page has {size} bytes at offset {offset}, but direct I/O "
                    "needs multiples of 4096. With the LBHNC layout, a larger "
                    "--block-size can help. Otherwise, use TieringOffloadingSpec with "
                    "an 'fs' secondary tier."
                )
