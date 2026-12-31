# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Scheduler orchestration for CPU-primary encoder-cache tiering."""

from __future__ import annotations

from collections.abc import Collection
from copy import copy
from typing import TYPE_CHECKING

from vllm.config.quantization import resolve_quantization_config
from vllm.config.utils import (
    get_compile_factors,
    hash_config,
    hash_factors,
    normalize_value,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUConnectorMetadata,
    ECCPUWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.metrics import ECCPUConnectorStats
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import (
    ECCPUScheduler,
)
from vllm.distributed.ec_transfer.ec_connector.encoder_output_width import (
    bypasses_encoder,
    get_encoder_output_width,
)
from vllm.distributed.ec_transfer.ec_connector.tiering.config import (
    ECTieringConfig,
)
from vllm.distributed.ec_transfer.ec_connector.tiering.filesystem import (
    ECFileSystemTierManager,
)
from vllm.distributed.ec_transfer.ec_connector.tiering.layout import (
    ECCacheNamespace,
)
from vllm.distributed.ec_transfer.ec_connector.tiering.manager import (
    ECTieringManager,
)
from vllm.distributed.ec_transfer.ec_connector.tiering.primary import (
    ECCPUPrimaryAdapter,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ECConnectorOutput
    from vllm.v1.request import Request


class ECTieringScheduler(ECCPUScheduler):
    """Extend the CPU scheduler with asynchronous secondary-tier transfers."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        self._tiering_manager: ECTieringManager | None = None
        self._filesystem: ECFileSystemTierManager | None = None
        tiering_config = ECTieringConfig.from_vllm_config(vllm_config)
        fs_config = tiering_config.filesystem_tier
        # Filesystem prefetch already pins CPU entries on behalf of waiting
        # requests. Combining its holds with P2P reservations could deadlock.
        super().__init__(vllm_config, enable_admission_reservations=fs_config is None)
        self._primary = ECCPUPrimaryAdapter(self._region, self._cache)
        if fs_config is None:
            return

        filesystem: ECFileSystemTierManager | None = None
        try:
            namespace = self._build_namespace(vllm_config)
            namespace_digest = namespace.digest()
            filesystem = ECFileSystemTierManager(
                root_dir=fs_config.root_dir,
                namespace_digest=namespace_digest,
                capacity_bytes=fs_config.capacity_bytes,
                n_read_threads=fs_config.n_read_threads,
                n_write_threads=fs_config.n_write_threads,
                fsync=fs_config.fsync,
                backpressure=fs_config.backpressure,
            )
            self._tiering_manager = ECTieringManager(
                self._primary,
                filesystem,
                namespace_digest,
            )
            self._filesystem = filesystem
        except Exception:
            if filesystem is not None:
                filesystem.shutdown()
            super().shutdown()
            raise

    def get_ec_connector_stats(self) -> ECCPUConnectorStats | None:
        if self._filesystem is not None and self._collect_stats:
            snapshot, failures = self._filesystem.take_io_metrics()
            if snapshot is not None:
                for field, value in vars(snapshot).items():
                    suffix = "_seconds" if field.endswith("_age") else ""
                    self._stats.set_gauge(f"vllm:ec_fs_{field}{suffix}", value)
            for operation, count in failures.items():
                self._stats.increase_counter(f"vllm:ec_fs_{operation}_failures", count)
        return super().get_ec_connector_stats()

    def on_new_request(self, request: Request) -> None:
        super().on_new_request(request)
        if self._tiering_manager is None or not self._is_consumer:
            return
        for feature in request.mm_features:
            if bypasses_encoder(self._vllm_config, feature.modality):
                continue
            # A GPU hit at arrival can be evicted before admission.
            num_tokens = feature.mm_position.get_num_embeds()
            shape = (
                num_tokens,
                get_encoder_output_width(self._vllm_config, feature.modality),
            )
            self._tiering_manager.prefetch_entry(
                request.request_id,
                feature.identifier,
                feature.modality,
                num_tokens,
                shape,
                self._dtype.itemsize,
            )

    def request_finished(self, request: Request):
        try:
            return super().request_finished(request)
        finally:
            if self._tiering_manager is not None:
                self._tiering_manager.request_finished(request.request_id)

    @staticmethod
    def _build_namespace(vllm_config: VllmConfig) -> ECCacheNamespace:
        model_config = vllm_config.model_config
        model_identity = copy(model_config)
        model_identity.quantization_config = resolve_quantization_config(
            model_config.quantization, model_config.quantization_config
        )
        encoder_config = {
            "model_config": hash_config(model_identity),
            # Encoder cache identity also covers preprocessing, which is
            # intentionally excluded from the compilation hash.
            "multimodal_config": (
                get_compile_factors(
                    model_config.multimodal_config, {"mm_shm_cache_buffer_name"}
                )
                if model_config.multimodal_config is not None
                else None
            ),
            "kernel_config": hash_config(vllm_config.kernel_config),
        }
        lora_config = vllm_config.lora_config
        if lora_config is not None and lora_config.enable_tower_connector_lora:
            encoder_config["lora_config"] = hash_config(lora_config)
        return ECCacheNamespace(
            encoder_config_hash=hash_factors(
                {"encoder_config": normalize_value(encoder_config)}
            ),
        )

    def reserve_load(self, request: Request, index: int) -> None:
        feature = request.mm_features[index]
        # Caller-supplied text embeddings use the runner's passthrough path.
        if feature.modality == "prompt_embeds":
            return
        super().reserve_load(request, index)
        if self._tiering_manager is not None:
            # The CPU scheduler acquired the H2D pin before we release ours.
            self._tiering_manager.release_prefetch(
                request.request_id, feature.identifier
            )

    def prepare_local_save(self, request: Request, index: int) -> None:
        feature = request.mm_features[index]
        if feature.modality == "prompt_embeds":
            return
        super().prepare_local_save(request, index)
        if self._tiering_manager is not None:
            self._tiering_manager.release_prefetch(
                request.request_id, feature.identifier
            )

    def _prepare_save(self, feature: MultiModalFeatureSpec) -> None:
        super()._prepare_save(feature)
        if (
            self._tiering_manager is None
            or feature.identifier not in self._pending_saves
        ):
            return
        self._tiering_manager.register_cpu_save(
            feature.identifier,
            feature.modality,
            feature.mm_position.get_num_embeds(),
        )

    def update_connector_output(self, connector_output: ECConnectorOutput) -> None:
        metadata = connector_output.ec_connector_worker_meta
        completed_saves = (
            tuple(dict.fromkeys(metadata.completed_saves))
            if isinstance(metadata, ECCPUWorkerMetadata)
            else ()
        )
        super().update_connector_output(connector_output)
        if self._tiering_manager is not None:
            for identifier in completed_saves:
                self._tiering_manager.on_cpu_save_completed(identifier)
            self._tiering_manager.poll()

    def _ensure_secondary_entries(
        self,
        request: Request,
        num_computed_tokens: int,
        local_cache_hashes: Collection[str] | None,
        *,
        unannounced_only: bool,
    ) -> bool:
        assert self._tiering_manager is not None
        all_ready = True
        for input_id, feature in enumerate(request.mm_features):
            if bypasses_encoder(self._vllm_config, feature.modality):
                continue
            position = feature.mm_position
            if position.offset + position.length <= num_computed_tokens:
                continue
            mm_hash = feature.identifier
            if local_cache_hashes is not None and mm_hash in local_cache_hashes:
                continue
            if unannounced_only and (
                self._remote_announcement(request, mm_hash) is not None
                or self._metadata_resolver.has_encoder_input(feature)
                or self._runner_has_encoding(request, input_id)
                or (
                    mm_hash in self._in_flight
                    and self._in_flight_readers.get(mm_hash)
                    and ((entry := self._cache.get(mm_hash)) is None or not entry.stale)
                )
            ):
                continue
            num_tokens = position.get_num_embeds()
            shape = (
                num_tokens,
                get_encoder_output_width(self._vllm_config, feature.modality),
            )
            if not self._tiering_manager.ensure_primary_entry(
                mm_hash,
                feature.modality,
                num_tokens,
                shape,
                self._dtype.itemsize,
                request_id=request.request_id,
            ):
                all_ready = False
        return all_ready

    def ensure_cache_available(
        self,
        request: Request,
        num_computed_tokens: int,
        local_cache_hashes: Collection[str] | None = None,
    ) -> bool:
        if self._tiering_manager is not None and self._is_consumer:
            needed = {
                f.identifier
                for f in request.mm_features
                if f.mm_position.offset + f.mm_position.length > num_computed_tokens
            }
            for f in request.mm_features:
                if (
                    not bypasses_encoder(self._vllm_config, f.modality)
                    and f.mm_position.offset + f.mm_position.length
                    <= num_computed_tokens
                    and f.identifier not in needed
                ):
                    self._tiering_manager.release_prefetch(
                        request.request_id, f.identifier
                    )
            if self._nixl_enabled:
                self._poll_once_per_batch()
                if not self._ensure_secondary_entries(
                    request,
                    num_computed_tokens,
                    local_cache_hashes,
                    unannounced_only=True,
                ):
                    return False
        if not super().ensure_cache_available(request, num_computed_tokens):
            return False
        if self._tiering_manager is None or not self._is_consumer:
            return True
        return self._ensure_secondary_entries(
            request,
            num_computed_tokens,
            local_cache_hashes,
            unannounced_only=False,
        )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> ECCPUConnectorMetadata:
        if self._tiering_manager is not None:
            self._tiering_manager.poll()
        return super().build_connector_meta(scheduler_output)

    def has_pending_push_work(self) -> bool:
        secondary_pending = (
            self._tiering_manager is not None and self._tiering_manager.has_pending()
        )
        filesystem_pending = (
            self._collect_stats
            and self._filesystem is not None
            and self._filesystem.has_pending_metrics()
        )
        return (
            secondary_pending or filesystem_pending or super().has_pending_push_work()
        )

    def reset(self) -> None:
        if self._tiering_manager is not None:
            self._tiering_manager.reset()
        super().reset()

    def shutdown(self) -> None:
        try:
            if self._tiering_manager is not None:
                self._tiering_manager.shutdown()
                self._tiering_manager = None
                self._filesystem = None
        finally:
            super().shutdown()
