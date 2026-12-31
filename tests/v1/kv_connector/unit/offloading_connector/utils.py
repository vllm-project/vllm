# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.core.utils import uniform_spec
from tests.v1.kv_connector.unit.utils import (
    EOS_TOKEN_ID,
    as_single_stage,
    create_model_runner_output,
    create_vllm_config,
)
from vllm import SamplingParams
from vllm.config import (
    KVEventsConfig,
    KVTransferConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.forward_context import ForwardContext
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    ManagerConfig,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    CommittedHits,
    DevicePointers,
    GPULoadStoreSpec,
    LoadStoreSpec,
    LookupResult,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
    OffloadKey,
    PrepareStoreOutput,
    RequestOffloadingContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
    TransferResult,
    make_offload_key,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    REGION_SEGMENTS,
    SharedOffloadRegion,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker.utils import allocate_kv_cache


def make_kv_cache_group_from_specs(
    specs: dict[str, KVCacheSpec],
    manager_cls: type[SingleTypeKVCacheManager] | None = None,
    manager_config: ManagerConfig | None = None,
    **kwargs,
) -> KVCacheGroup:
    """Group of the given per-layer specs under one manager, defaulting to
    full attention (or Mamba, for `MambaSpec` layers)."""
    if manager_cls is None:
        first = next(iter(specs.values()))
        manager_cls = (
            MambaManager if isinstance(first, MambaSpec) else FullAttentionManager
        )
    config = manager_config or manager_cls.config()
    return KVCacheGroup.from_layers(
        {name: KVCacheLayerConfig(config, spec) for name, spec in specs.items()},
        **kwargs,
    )


def make_kv_cache_group(
    layer_names: list[str],
    layer: KVCacheSpec | KVCacheLayerConfig,
    manager_cls: type[SingleTypeKVCacheManager] | None = None,
    manager_config: ManagerConfig | None = None,
    **kwargs,
) -> KVCacheGroup:
    """Group of layers sharing one spec (or layer config)."""
    if isinstance(layer, KVCacheLayerConfig):
        assert manager_cls is None and manager_config is None
        return KVCacheGroup.from_layers(dict.fromkeys(layer_names, layer), **kwargs)
    return make_kv_cache_group_from_specs(
        dict.fromkeys(layer_names, layer), manager_cls, manager_config, **kwargs
    )


def sliding_window_layer(
    *, sliding_window: int, extra_retained_tokens: int = 0, **spec_kwargs
) -> KVCacheLayerConfig:
    """Sliding-window attention layer with a `AttentionSpec` layout."""
    return SlidingWindowManager.layer_config(
        AttentionSpec(**spec_kwargs),
        sliding_window=sliding_window,
        extra_retained_tokens=extra_retained_tokens,
    )


def mamba_layer(
    *,
    spec_cls: Callable[..., MambaSpec] = MambaSpec,
    enable_prefix_caching: bool = False,
    num_speculative_blocks: int = 0,
    **spec_kwargs,
) -> KVCacheLayerConfig:
    return MambaManager.layer_config(
        spec_cls(**spec_kwargs),
        enable_prefix_caching=enable_prefix_caching,
        num_speculative_blocks=num_speculative_blocks,
    )


def circular_buffer_layer(**spec_kwargs) -> KVCacheLayerConfig:
    """Per-request ring (scratch) layer with a `AttentionSpec` layout."""
    return CircularBufferManager.layer_config(AttentionSpec(**spec_kwargs))


def to_key(int_hash: int) -> OffloadKey:
    return make_offload_key(str(int_hash).encode(), 0)


def to_keys(int_hashes: Iterable[int]) -> list[OffloadKey]:
    return [to_key(i) for i in int_hashes]


class MockLoadStoreSpec(LoadStoreSpec):
    def __init__(self, offload_keys: Iterable[OffloadKey]):
        self.offload_keys: list[OffloadKey] = list(offload_keys)

    def select_chunks(self, indices: Sequence[int]) -> "MockLoadStoreSpec":
        return MockLoadStoreSpec([self.offload_keys[i] for i in indices])

    def __repr__(self) -> str:
        return repr(self.offload_keys)


class MockOffloadingWorker(OffloadingWorker):
    def __init__(self, gpu_spec_map: dict[int, "GPULoadStoreSpec"]):
        self._gpu_spec_map = gpu_spec_map
        self.transfer_specs: dict[int, tuple[LoadStoreSpec, LoadStoreSpec]] = {}
        self.completed_transfers: list[TransferResult] = []
        self.waiting_jobs: set[int] = set()
        # When set, loads submitted from now on complete as failed.
        self.fail_loads = False
        self._failing_jobs: set[int] = set()
        self.completed_jobs: list[int] = []
        self.flushed_jobs: set[int] = set()
        self._load_job_ids: set[int] = set()

    def get_finished_loads(self) -> list[TransferResult]:
        return self._drain_finished(loads=True)

    def get_finished_stores(self) -> list[TransferResult]:
        return self._drain_finished(loads=False)

    def _drain_finished(self, loads: bool) -> list[TransferResult]:
        finished: list[TransferResult] = []
        kept: list[TransferResult] = []
        for result in self.completed_transfers:
            if (result.job_id in self._load_job_ids) == loads:
                finished.append(result)
            else:
                kept.append(result)
        self.completed_transfers = kept
        return finished

    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        gpu_spec = self._gpu_spec_map.pop(id(device_ptrs))
        self.transfer_specs[job_id] = (gpu_spec, dst_spec)
        self.waiting_jobs.add(job_id)
        return True

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers,
        expedited: bool = False,
    ) -> bool:
        gpu_spec = self._gpu_spec_map.pop(id(device_ptrs))
        self.transfer_specs[job_id] = (src_spec, gpu_spec)
        self.waiting_jobs.add(job_id)
        self._load_job_ids.add(job_id)
        if self.fail_loads:
            self._failing_jobs.add(job_id)
        return True

    def complete_jobs(self, job_ids: set[int]) -> None:
        for job_id in job_ids:
            if job_id in self.waiting_jobs:
                self.waiting_jobs.remove(job_id)
                self.completed_jobs.append(job_id)
                result = TransferResult(
                    job_id=job_id,
                    success=job_id not in self._failing_jobs,
                    transfer_size=None,
                    transfer_time=None,
                )
                self.completed_transfers.append(result)

    def wait_loads(self, job_ids: set[int]) -> None:
        self._wait(job_ids)

    def wait_stores(self, job_ids: set[int]) -> None:
        self._wait(job_ids)

    def make_compute_wait_loads(self, job_ids: set[int]) -> None:
        self._wait(job_ids)

    def make_compute_wait_stores(self, job_ids: set[int]) -> None:
        self._wait(job_ids)

    def _wait(self, job_ids: set[int]) -> None:
        self.flushed_jobs |= job_ids
        self.complete_jobs(job_ids)


def record_transfers(manager: MagicMock, context: StepEndContext) -> StepResult:
    """Record each completed transfer as a complete_load() or complete_store()
    call on the mocked manager, so tests can assert on single jobs."""
    for transfer in context.transfers:
        if transfer.trigger is None:
            manager.complete_load(transfer.keys, transfer.req_context)
        else:
            manager.complete_store(
                transfer.keys,
                transfer.positions,
                transfer.req_context,
                trigger=transfer.trigger,
                success=transfer.success,
            )
    return StepResult()


class MockOffloadingSpec(OffloadingSpec):
    STORE_TRIGGERS_ALLOWED = (
        StoreTrigger.ON_COMPUTE,
        StoreTrigger.ON_PREEMPTION,
    )
    extra_config_keys = OffloadingSpec.extra_config_keys | {"async_init"}

    def __init__(self, config: OffloadingConfig):
        super().__init__(config)
        self.async_init = bool(self.extra_config.get("async_init", False))

        self.manager = MagicMock(spec=OffloadingManager)
        self.manager.prepare_load = lambda keys, positions, req_context: (
            MockLoadStoreSpec(keys)
        )
        self.manager.lookup.side_effect = lambda keys, req_context, **_: (
            [LookupResult.MISS] * len(keys)
        )
        self.manager.commit_hits.return_value = CommittedHits({}, readable=True)
        self.manager.prepare_store.return_value.keys_to_retry = []
        self.manager.on_schedule_end.return_value = False
        self.manager.complete_load = MagicMock()
        self.manager.complete_store = MagicMock()
        self.manager.on_step_end.side_effect = partial(record_transfers, self.manager)
        self.manager.config_info.return_value = [{}]
        self.manager.on_new_request.return_value = RequestOffloadingContext()

        self._gpu_spec_map: dict[int, GPULoadStoreSpec] = {}
        self.handler = MockOffloadingWorker(self._gpu_spec_map)

        import vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker as _cm
        from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers as _orig

        def _tracking_resolve(
            device_spec: GPULoadStoreSpec, kv_caches: CanonicalKVCaches
        ) -> DevicePointers:
            result = _orig(device_spec, kv_caches)
            self._gpu_spec_map[id(result)] = device_spec
            return result

        _cm.resolve_device_pointers = _tracking_resolve

    def get_manager(self, offloading_parent) -> OffloadingManager:
        return self.manager

    def get_worker(self, _: CanonicalKVCaches) -> OffloadingWorker:
        return self.handler

    def complete_transfers(self):
        self.handler.complete_jobs(self.handler.waiting_jobs.copy())

    def get_completed_transfers(self) -> list[tuple[LoadStoreSpec, LoadStoreSpec]]:
        specs = [
            self.handler.transfer_specs[job_id]
            for job_id in self.handler.completed_jobs
        ]
        self.handler.completed_jobs.clear()
        return specs

    def get_flushed_transfers(self) -> list[tuple[LoadStoreSpec, LoadStoreSpec]]:
        specs = [
            self.handler.transfer_specs[job_id] for job_id in self.handler.flushed_jobs
        ]
        self.handler.flushed_jobs.clear()
        return specs


@dataclass(frozen=True, slots=True)
class GPUBlock:
    group_idx: int
    request_block_offset: int


@dataclass(slots=True)
class TransferSummary:
    gpu_blocks: list[GPUBlock]
    offload_addresses: list[Any]


class RequestRunner:
    def __init__(
        self,
        block_size: int,
        num_gpu_blocks: int,
        blocks_per_chunk: int = 1,
        async_scheduling: bool = True,
        kv_cache_groups: list[KVCacheGroup] | None = None,
        extra_config_overrides: dict[str, Any] | None = None,
        worker_count: int = 1,
        retention_interval: int | None = None,
        speculative_config: Any | None = None,
        enable_prefix_caching: bool = True,
    ):
        assert blocks_per_chunk == 1 or all(
            group.block_size == block_size for group in kv_cache_groups or ()
        ), "blocks_per_chunk > 1 requires every group to use block_size"

        self.blocks_per_chunk: int = blocks_per_chunk
        self.block_size: int = block_size
        self.num_gpu_blocks: int = num_gpu_blocks
        self.async_scheduling: bool = async_scheduling

        self.req_id: int = -1

        vllm_config = create_vllm_config(
            block_size=block_size,
            max_num_batched_tokens=1000,
            disable_hybrid_kv_cache_manager=False,
        )
        vllm_config.scheduler_config.async_scheduling = async_scheduling
        vllm_config.parallel_config.world_size = worker_count
        vllm_config.cache_config.prefix_cache_retention_interval = retention_interval
        vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
        if speculative_config is not None:
            vllm_config.speculative_config = speculative_config

        extra_config: dict[str, Any] = {
            "spec_name": "MockOffloadingSpec",
            "spec_module_path": "tests.v1.kv_connector.unit.offloading_connector.utils",  # noqa: E501
            # Preserve legacy behavior for tests; new opt-in tests override.
            "offload_prompt_only": False,
            # Exercise the self-describing KV events path by default;
            # opt-out tests override this to cover the legacy placeholders.
            "self_describing_kv_events": True,
        }
        if blocks_per_chunk > 1:
            extra_config["block_size"] = block_size * blocks_per_chunk
        if extra_config_overrides:
            if (
                extra_config_overrides.get("store_trigger") == "on_preemption"
                and "offload_prompt_only" not in extra_config_overrides
            ):
                extra_config.pop("offload_prompt_only", None)
            extra_config.update(extra_config_overrides)

        vllm_config.kv_transfer_config = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config=extra_config,
        )
        vllm_config.num_hash_lookahead_tokens = (
            vllm_config._resolve_num_hash_lookahead_tokens()
        )
        vllm_config.kv_events_config = KVEventsConfig(
            # Enable so the offloading events tracker is active, but use the
            # null publisher: these tests drain take_events directly and a
            # real ZMQ publisher would bind a port per test.
            enable_kv_cache_events=True,
            publisher="null",
        )

        if kv_cache_groups is None:
            kv_cache_groups = [
                make_kv_cache_group(
                    ["layer"],
                    AttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                )
            ]

        # Groups overlay one allocation, sized by the largest group.
        block_stride = max(group.page_size_bytes for group in kv_cache_groups)
        kv_cache_tensors = [
            KVCacheTensor(
                size=block_stride * num_gpu_blocks,
                layers=list(group.layer_names),
                layer_stride=uniform_spec(group).page_size_bytes * num_gpu_blocks,
                block_stride=uniform_spec(group).page_size_bytes,
            )
            for group in kv_cache_groups
        ]

        kv_cache_config = as_single_stage(
            KVCacheConfig(
                num_blocks=num_gpu_blocks,
                kv_cache_tensors=kv_cache_tensors,
                kv_cache_groups=kv_cache_groups,
                prefix_cache_retention_interval=retention_interval,
            )
        )
        vllm_config.cache_config.num_gpu_blocks = num_gpu_blocks
        self.num_kv_groups = len(kv_cache_config.kv_cache_groups)

        scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )

        scheduler_cls = AsyncScheduler if async_scheduling else Scheduler
        self.scheduler = scheduler_cls(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            collect_stats=True,
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
        )

        self.worker_connector = OffloadingConnector(
            vllm_config, KVConnectorRole.WORKER, kv_cache_config
        )

        # register worker kv_caches to enable OffloadingWorker creations
        kv_caches = allocate_kv_cache(
            kv_cache_config,
            torch.device("cpu"),
            vllm_config.cache_config.get_resolved_kv_cache_layout(),
        )

        with set_current_vllm_config(vllm_config):
            self.worker_connector.register_kv_caches(kv_caches)

        # extract connector of scheduler
        scheduler_connector = self.scheduler.connector
        assert scheduler_connector is not None
        assert isinstance(scheduler_connector, OffloadingConnector)
        self.scheduler_connector: OffloadingConnector = scheduler_connector

        # extract mocked OffloadingManager of scheduler connector
        connector_scheduler = scheduler_connector.connector_scheduler
        assert connector_scheduler is not None
        self.connector_scheduler = connector_scheduler
        manager = connector_scheduler.manager
        assert isinstance(manager, MagicMock)
        self.manager: MagicMock = manager

        num_kv_groups = len(kv_cache_config.kv_cache_groups)
        assert len(self.connector_scheduler.config.kv_group_configs) == num_kv_groups
        for group_config, kv_cache_group in zip(
            self.connector_scheduler.config.kv_group_configs,
            kv_cache_config.kv_cache_groups,
        ):
            tokens_per_block = kv_cache_group.block_size
            assert group_config.tokens_per_block == tokens_per_block
            assert group_config.tokens_per_chunk == tokens_per_block * blocks_per_chunk

        # extract OffloadingSpec of worker_connector
        connector_worker = self.worker_connector.connector_worker
        assert connector_worker is not None
        offloading_spec = connector_worker.spec
        assert isinstance(offloading_spec, MockOffloadingSpec)
        self.offloading_spec: MockOffloadingSpec = offloading_spec

        # mapping (offloading address) -> GPUBlock
        self.offloaded: dict[Any, GPUBlock] = {}

        self.completed_loads: list[TransferSummary] = []
        self.completed_stores: list[TransferSummary] = []
        self.flushed_gpu_blocks: set[GPUBlock] = set()
        self.kv_connector_stats: list[Any] = []

        # block_id -> GPUBlock
        self.gpu_blocks: dict[int, GPUBlock] = {}

        init_none_hash(sha256)
        # Mirror EngineCore's choice of hash protocol.
        self._block_hasher = get_request_block_hasher(
            block_size, sha256, self.scheduler.num_hash_lookahead_tokens
        )

        self._dummy_ctx: ForwardContext = ForwardContext(
            no_compile_layers={},
            attn_metadata={},
            slot_mapping={},
        )

    def _record_kv_connector_stats(self, engine_outputs: dict[int, Any]) -> None:
        for output in engine_outputs.values():
            scheduler_stats = output.scheduler_stats
            if scheduler_stats is not None and scheduler_stats.kv_connector_stats:
                self.kv_connector_stats.append(scheduler_stats.kv_connector_stats)

    def new_request(
        self,
        token_ids: list[int],
        kv_transfer_params: dict | None = None,
        skip_reading_prefix_cache: bool = False,
        req_id: str | None = None,
        resumable: bool = False,
    ):
        if req_id is None:
            self.req_id += 1
            req_id = str(self.req_id)

        sampling_params = SamplingParams(
            max_tokens=1000,
            skip_reading_prefix_cache=skip_reading_prefix_cache or None,
        )
        sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)

        req = Request(
            request_id=req_id,
            prompt_token_ids=token_ids,
            sampling_params=sampling_params,
            pooling_params=None,
            block_hasher=self._block_hasher,
            resumable=resumable,
        )
        if kv_transfer_params is not None:
            req.kv_transfer_params = kv_transfer_params

        self.scheduler.add_request(req)

    def _parse_transfers(self):
        for src_spec, dst_spec in self.offloading_spec.get_flushed_transfers():
            if isinstance(src_spec, GPULoadStoreSpec):
                # store flush
                for block_id in src_spec.block_ids:
                    self.flushed_gpu_blocks.add(self.gpu_blocks[block_id.item()])
            else:
                # load flush
                assert isinstance(dst_spec, GPULoadStoreSpec)
                for block_id in dst_spec.block_ids:
                    self.flushed_gpu_blocks.add(self.gpu_blocks[block_id.item()])

        blocks_per_chunk = self.blocks_per_chunk

        for src_spec, dst_spec in self.offloading_spec.get_completed_transfers():
            if isinstance(src_spec, GPULoadStoreSpec):
                store = True
                gpu_spec = src_spec
                offload_spec = dst_spec
            else:
                store = False
                assert isinstance(dst_spec, GPULoadStoreSpec)
                gpu_spec = dst_spec
                offload_spec = src_spec

            assert isinstance(offload_spec, MockLoadStoreSpec)
            assert isinstance(gpu_spec, GPULoadStoreSpec)
            assert len(gpu_spec.group_sizes) == self.num_kv_groups

            gpu_blocks: list[GPUBlock] = []
            for block_id in gpu_spec.block_ids:
                gpu_blocks.append(self.gpu_blocks[block_id.item()])

            # list of (offload_key, sub_block_offset)
            offload_addresses: list[Any] = []
            for offload_key in offload_spec.offload_keys:
                for sub_block_idx in range(blocks_per_chunk):
                    offload_addresses.append((offload_key, sub_block_idx))

            assert gpu_spec.block_indices is not None
            assert len(gpu_spec.block_indices) == self.num_kv_groups

            gpu_block_offset = 0
            offload_address_offset = 0
            for group_size, logical_offset in zip(
                gpu_spec.group_sizes, gpu_spec.block_indices
            ):
                gpu_block_end_offset = gpu_block_offset + group_size
                assert gpu_block_end_offset <= len(gpu_blocks)

                offload_addresses_to_skip = logical_offset % blocks_per_chunk
                offload_addresses_end_offset = (
                    offload_address_offset + offload_addresses_to_skip + group_size
                )
                assert offload_addresses_end_offset <= len(offload_addresses)

                offload_addresses = (
                    offload_addresses[:offload_address_offset]
                    + offload_addresses[
                        offload_address_offset + offload_addresses_to_skip :
                    ]
                )

                gpu_block_offset += group_size
                offload_address_offset += group_size

            assert gpu_block_offset == len(gpu_blocks)
            assert offload_address_offset == len(offload_addresses)

            transfer_summary = TransferSummary(gpu_blocks, offload_addresses)
            if store:
                self.completed_stores.append(transfer_summary)
            else:
                self.completed_loads.append(transfer_summary)

    def _update_gpu_blocks(self):
        manager = self.scheduler.kv_cache_manager
        for request_id in self.scheduler.requests:
            for group_idx, ids in enumerate(manager.get_block_ids(request_id)):
                for block_idx, block_id in enumerate(ids):
                    self.gpu_blocks[block_id] = GPUBlock(group_idx, block_idx)

    def _run(
        self,
        decoded_tokens: list[int],
        complete_transfers: bool,
        post_step_fn: Callable[[], None] | None = None,
    ):
        """Runs multiple engine (scheduler + worker) steps.
        Assumes a single request is running.

        Args:
            decoded_tokens: the tokens to yield at each step.
            complete_transfers: complete transfers immediately
            post_step_fn: optional callback invoked after each step's
                update_from_output(), before the next schedule().

        """
        tokens_iter = iter(decoded_tokens)
        token_id = next(tokens_iter, None)
        prev_scheduler_output = None
        prev_model_runner_output = None
        empty_steps = 0
        while True:
            # Strict-always-False frees the request immediately on EOS, but
            # the worker may still have a deferred store queued. In production
            # the next request's step drains it; in single-request tests we
            # must keep stepping until build_connector_meta has seen the
            # finished requests and the connector has no pending push work.
            idle = not self.scheduler.requests
            if (
                idle
                and not self.scheduler.finished_req_ids
                and not self.connector_scheduler.has_pending_push_work()
            ):
                break

            scheduler_output = self.scheduler.schedule()
            self._update_gpu_blocks()

            kv_connector_metadata = scheduler_output.kv_connector_metadata
            assert kv_connector_metadata is not None
            assert isinstance(kv_connector_metadata, OffloadingConnectorMetadata)
            if idle and not kv_connector_metadata.store_jobs:
                empty_steps += 1
                assert empty_steps <= 100, "Offloading connector did not go idle"
            else:
                empty_steps = 0

            self.worker_connector.handle_preemptions(kv_connector_metadata)

            self.worker_connector.bind_connector_metadata(kv_connector_metadata)
            self.worker_connector.start_load_kv(self._dummy_ctx)

            if complete_transfers:
                self.offloading_spec.complete_transfers()

            self.worker_connector.wait_for_save()
            transfer_results = self.worker_connector.get_transfer_results(
                scheduler_output.finished_req_ids
            )
            worker_meta = (
                self.worker_connector.build_connector_worker_meta()
                or OffloadingWorkerMetadata()
            )

            self.worker_connector.clear_connector_metadata()

            model_runner_output = create_model_runner_output(
                reqs=self.scheduler.running,
                finished_sending=transfer_results.finished_sending,
                finished_recving=transfer_results.finished_recving,
                invalid_block_ids=self.worker_connector.get_block_ids_with_load_errors(),
                token_id=token_id or 0,
                kv_connector_worker_meta=worker_meta,
                failed_recving=transfer_results.failed_recving,
            )

            prev_token_id = token_id
            if self.scheduler.running:
                token_id = next(tokens_iter, None)

            if self.async_scheduling:
                # in async scheduling we update the output of the previous step
                if prev_model_runner_output is not None:
                    assert prev_scheduler_output is not None
                    engine_outputs = self.scheduler.update_from_output(
                        prev_scheduler_output, prev_model_runner_output
                    )
                    self._record_kv_connector_stats(engine_outputs)
                prev_scheduler_output = scheduler_output
                prev_model_runner_output = model_runner_output
            else:
                engine_outputs = self.scheduler.update_from_output(
                    scheduler_output, model_runner_output
                )
                self._record_kv_connector_stats(engine_outputs)

            if post_step_fn is not None:
                post_step_fn()

            if (
                prev_token_id == EOS_TOKEN_ID
                and prev_token_id != token_id
                and (
                    self.scheduler.requests
                    or self.connector_scheduler._job_statuses
                    or self.scheduler.finished_req_ids
                )
            ):
                # continue for one more step to allow offloading to kick off
                continue

            if token_id is None:
                if self.async_scheduling:
                    # Flush the previous step's output.
                    assert prev_scheduler_output is not None
                    assert prev_model_runner_output is not None
                    engine_outputs = self.scheduler.update_from_output(
                        prev_scheduler_output, prev_model_runner_output
                    )
                    self._record_kv_connector_stats(engine_outputs)
                    prev_model_runner_output = None
                if self.scheduler.requests:
                    # Request still running, just exhausted decoded_tokens.
                    break
                if not self.scheduler.finished_req_ids and (
                    not complete_transfers
                    or not self.connector_scheduler.has_pending_push_work()
                ):
                    break

        self._parse_transfers()

        if EOS_TOKEN_ID in decoded_tokens:
            assert not self.scheduler.running

    def _to_gpu_blocks(
        self, blocks: tuple[int | tuple[int, int], ...]
    ) -> list[GPUBlock]:
        gpu_blocks: list[GPUBlock] = []
        for block in blocks:
            if isinstance(block, int):
                for group_idx in range(self.num_kv_groups):
                    gpu_blocks.append(
                        GPUBlock(group_idx=group_idx, request_block_offset=block)
                    )
            else:
                group_idx, offset = block
                gpu_blocks.append(
                    GPUBlock(group_idx=group_idx, request_block_offset=offset)
                )
        return gpu_blocks

    def run(
        self,
        decoded_tokens: list[int],
        complete_transfers: bool = True,
        expected_stored: tuple[int | tuple[int, int], ...] = (),
        expected_loaded: tuple[int | tuple[int, int], ...] = (),
        expected_flushed: tuple[int | tuple[int, int], ...] = (),
        post_step_fn: Callable[[], None] | None = None,
    ):
        """Runs multiple engine (scheduler + worker) steps.
        Assumes a single request is running.

        Args:
            decoded_tokens: the tokens to yield at each step.
            complete_transfers: complete transfers immediately
            expected_stored: GPU blocks
                that are expected to be written during the run.
            expected_loaded: GPU blocks
                that are expected to be loaded during the run.
            expected_flushed: GPU blocks
                that are expected to be flushed during the run.

            A GPU block is either a (group_idx: int, request_block_offset: int)
            or just request_block_offset: int.
            The latter case is a convenience for representing all groups.

        """
        expected_stored_gpu_blocks = self._to_gpu_blocks(expected_stored)
        expected_loaded_gpu_blocks = self._to_gpu_blocks(expected_loaded)
        expected_flushed_gpu_blocks = self._to_gpu_blocks(expected_flushed)

        self.manager.reset_mock()
        self._run(decoded_tokens, complete_transfers, post_step_fn=post_step_fn)

        loaded_gpu_blocks: set[GPUBlock] = set()
        for transfer in self.completed_loads:
            for gpu_block, offloaded_address in zip(
                transfer.gpu_blocks, transfer.offload_addresses
            ):
                loaded_gpu_blocks.add(gpu_block)
                assert gpu_block == self.offloaded[offloaded_address]

        assert set(expected_loaded_gpu_blocks) == loaded_gpu_blocks
        self.completed_loads.clear()

        stored_gpu_blocks: set[GPUBlock] = set()
        for transfer in self.completed_stores:
            for gpu_block, offloaded_address in zip(
                transfer.gpu_blocks, transfer.offload_addresses
            ):
                stored_gpu_blocks.add(gpu_block)
                self.offloaded[offloaded_address] = gpu_block

        assert set(expected_stored_gpu_blocks) == stored_gpu_blocks
        self.completed_stores.clear()

        assert set(expected_flushed_gpu_blocks) == self.flushed_gpu_blocks
        self.flushed_gpu_blocks.clear()


@pytest.fixture
def request_runner():
    runners = []

    def runner_factory(
        block_size,
        num_gpu_blocks,
        async_scheduling,
        blocks_per_chunk=1,
        kv_cache_groups=None,
        extra_config_overrides=None,
        worker_count=1,
        retention_interval=None,
        speculative_config=None,
        enable_prefix_caching=True,
    ):
        runner = RequestRunner(
            block_size=block_size,
            num_gpu_blocks=num_gpu_blocks,
            blocks_per_chunk=blocks_per_chunk,
            async_scheduling=async_scheduling,
            kv_cache_groups=kv_cache_groups,
            extra_config_overrides=extra_config_overrides,
            worker_count=worker_count,
            retention_interval=retention_interval,
            speculative_config=speculative_config,
            enable_prefix_caching=enable_prefix_caching,
        )
        runners.append(runner)
        return runner

    yield runner_factory  # pass factory to the test


def create_worker_offload_region(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
) -> SharedOffloadRegion:
    """Map the shared file a join-only tiering scheduler opens.

    The scheduler refuses to create that file. A test that builds no worker
    maps it first. `unlink_owner` stays false: the scheduler joins the file
    and unlinks it.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
        build_offloading_config,
    )

    spec = TieringOffloadingSpec(
        build_offloading_config(vllm_config, as_single_stage(kv_cache_config))
    )
    assert spec._scheduler_maps_region
    # Rank 0 is this process's only worker. No barrier: nothing else joins.
    return SharedOffloadRegion(
        engine_id=spec.config.engine_id,
        num_chunks=spec.num_chunks,
        rank=0,
        kv_bytes_per_chunk=spec.kv_bytes_per_chunk,
        cpu_page_size=spec.cpu_page_size_per_worker,
        unlink_owner=False,
        num_segments=REGION_SEGMENTS,
        populate=False,
    )


def release_worker_region_on_shutdown(scheduler, region: SharedOffloadRegion) -> None:
    """Release `region` when `scheduler.shutdown` runs."""
    close_scheduler = scheduler.shutdown

    def shutdown() -> None:
        try:
            close_scheduler()
        finally:
            region.cleanup()

    scheduler.shutdown = shutdown  # type: ignore[method-assign]


def generate_store_output(keys: Iterable[OffloadKey]):
    keys = list(keys)
    return PrepareStoreOutput(
        keys_to_store=list(keys),
        store_spec=MockLoadStoreSpec(keys),
        evicted_keys=[],
    )


def store_missing(
    held: Iterable[OffloadKey] = (),
) -> Callable[..., PrepareStoreOutput]:
    """A prepare_store side effect that stores each key once, as a manager that
    keeps what it stored. `held` are the keys it starts with."""
    held_keys = set(held)

    def prepare_store(keys, positions, req_context, **_):
        missing = [key for key in keys if key not in held_keys]
        held_keys.update(missing)
        return generate_store_output(missing)

    return prepare_store
