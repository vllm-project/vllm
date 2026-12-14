# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Spec for direct device <-> filesystem offloading."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    KVCacheAccess,
    Locality,
    OffloadingManager,
    OffloadingParent,
    OffloadingSpec,
    OffloadingWorker,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.kv_offload.file_mapper import FileMapper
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

    @classmethod
    @override
    def supports_sleep_mode(cls, extra_config: Mapping[str, Any]) -> bool:
        return FSWorkerFactory.get_worker_cls(extra_config).supports_sleep_mode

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
        # Same naming as the FS secondary tier, so either can read the other's
        # files.
        self.file_mapper = FileMapper.from_offloading_spec(
            root_dir=root_dir,
            offloading_spec=self,
            blocks_per_file=self.blocks_per_chunk,
            parallel_agnostic=True,
        )

        self._manager: OffloadingManager | None = None
        self._worker: OffloadingWorker | None = None

    @override
    def get_manager(
        self, offloading_parent: OffloadingParent | None
    ) -> OffloadingManager:
        if self._manager is None:
            enable_events = bool(self.extra_config.get("enable_kv_events", False))
            if enable_events and not self.kv_events_config.enable_kv_cache_events:
                logger.warning(
                    "enable_kv_events is set on FSOffloadingSpec but KV cache "
                    "events are disabled globally; it will not emit events."
                )
                enable_events = False
            self._manager = FSOffloadingManager(
                file_mapper=self.file_mapper,
                index_size=self.index_size,
                enable_events=enable_events,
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
                device=kv_caches.tensors[0].tensor.device,
                kv_caches=kv_caches,
                root_dir=self.root_dir,
            )
        return self._worker
