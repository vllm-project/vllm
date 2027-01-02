# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache registration and layout lifecycle for Mooncake P2P connectors."""

import os
import secrets
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, TypeVar

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import (
    byte_view,
    serialize_layer_meta_tensors,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import (
    PeermemEnvObservation,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.protocol import (
    TransferRegion,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.backend import (
    MemoryRegion,
    TransferBackend,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_plan import (
    TransferLayout,
)
from vllm.logger import init_logger
from vllm.utils.vmm_driver import CudaVmmDriver, get_vmm_driver
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.hisparse.runtime import get_hisparse_host_leader_rank
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, KVCacheViews

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

_PreparedT = TypeVar("_PreparedT")


def classify_kv_group(group: Any) -> tuple[str, int]:
    """Classify a KV transfer group into (kind, num_speculative_blocks).

    Single source of truth shared by layout registration and layerwise staging.
    """
    if issubclass(group.manager_cls, (MambaManager, CircularBufferManager)):
        kind = "state"
    elif issubclass(group.manager_cls, SlidingWindowManager):
        kind = "window"
    else:
        kind = "attention"
    params = group.manager_config.params
    num_spec = (
        params.num_speculative_blocks if isinstance(params, MambaManager.Params) else 0
    )
    return kind, num_spec


def memory_regions(base_addrs: list[int], lengths: list[int]) -> list[MemoryRegion]:
    return [
        MemoryRegion(base_addr=base_addr, length=length)
        for base_addr, length in zip(base_addrs, lengths, strict=True)
    ]


def validate_vmm_registration(
    vllm_config: VllmConfig,
    *,
    device_id: int,
    mooncake_protocol: str,
) -> PeermemEnvObservation | None:
    """Default extensible KV caches to DMA-BUF and guard nvidia-peermem."""
    if not vllm_config.cache_config.enable_extensible_kv_cache:
        return None
    name = "WITH_NVIDIA_PEERMEM"
    preexisting = name in os.environ
    value = os.environ.setdefault(name, "0")
    observation = PeermemEnvObservation(
        source="preexisting" if preexisting else "adapter_default",
        enabled=value != "0",
    )
    if mooncake_protocol == "rdma" and observation.enabled:
        driver = get_vmm_driver()
        if not (
            isinstance(driver, CudaVmmDriver)
            and driver.supports_gpudirect_rdma_with_vmm(device_id)
        ):
            raise RuntimeError(
                "Mooncake's nvidia-peermem registration with the "
                "extensible KV cache requires GPUDirect RDMA support "
                f"for CUDA VMM on device {device_id}. "
                "Unset WITH_NVIDIA_PEERMEM to use DMA-BUF, or disable "
                "the extensible KV cache."
            )
    return observation


class RegisteredKVLayout:
    """Encapsulates registered KV pools, per-layer regions, and layout id.

    Registration is transactional: candidate regions, layout validation, and
    backend registration must all succeed before mutating published layout state.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: "KVCacheConfig",
        *,
        tp: tuple[int, int],
        pp_size: int,
        backend: TransferBackend,
    ) -> None:
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.tp_size, self.tp_rank = tp
        self.pp_size = pp_size
        self._backend = backend

        spec = vllm_config.speculative_config
        self.layout = TransferLayout(
            (self.tp_size, self.tp_rank),
            self.pp_size,
            requires_draft_context_kv=(
                spec is not None and spec.speculator_config.projects_context_kv
            ),
        )
        self.layout_id: int = 0
        self.seen_base_addresses: list[int] = []
        self._kv_data_lens: list[int] = []
        self._kv_unregistered: bool = False
        self._pending_unregister: list[MemoryRegion] = []
        self._rollback_pending: bool = False
        self.device_kv_caches: KVCacheViews | dict[str, torch.Tensor] = {}
        self.layer_specs: dict[str, KVCacheSpec] = {
            name: layer_spec
            for group in kv_cache_config.transfer_groups
            for name, layer_spec in group.kv_cache_specs.items()
        }
        self.mamba_groups: frozenset[int] = frozenset(
            i
            for i, group in enumerate(kv_cache_config.transfer_groups)
            if issubclass(group.manager_cls, MambaManager)
        )

    @property
    def regions(self) -> list[TransferRegion]:
        return list(self.layout.layers.values())

    @property
    def has_pending_unregister(self) -> bool:
        return bool(self._pending_unregister) or self._rollback_pending

    @property
    def memory_regions(self) -> list[MemoryRegion]:
        return memory_regions(self.seen_base_addresses, self._kv_data_lens)

    def resolve_physical_blocks_per_group(self, kv_caches: KVCacheViews) -> list[int]:
        """Resolve each transfer group's logical-to-kernel block split.

        Core selects a kernel block size per cache group and allocates the views
        with it, so the split is `group.block_size // kernel_block_sizes[gid]`.
        """
        config = self.kv_cache_config
        kernel_sizes = kv_caches.kernel_block_sizes
        ratios: list[int] = []
        for group_id, group in zip(
            config.transfer_group_ids, config.transfer_groups, strict=True
        ):
            kernel_size = kernel_sizes[group_id]
            assert group.block_size % kernel_size == 0, (
                f"Kernel block size {kernel_size} does not divide the block "
                f"size {group.block_size} of KV cache group {group_id}."
            )
            ratio = group.block_size // kernel_size
            if ratio > 1 and any(
                isinstance(spec, AttentionSpec) and spec.tokens_per_state > 1
                for spec in group.kv_cache_specs.values()
            ):
                raise NotImplementedError(
                    "Compressed KV caches cannot be split into kernel blocks."
                )
            ratios.append(ratio)
        return ratios

    def register(
        self,
        kv_caches: KVCacheViews,
        *,
        prepare: Callable[[TransferLayout], _PreparedT] | None = None,
        commit: Callable[[_PreparedT | None], None] | None = None,
    ) -> None:
        """Build TransferRegions, validate, register with backend, then commit."""
        config = self.kv_cache_config
        memory = kv_caches.memory
        registered_pools: list[int] = []
        # Odd, so never 0 (the "layout on every pull" marker).
        candidate_layout_id = secrets.randbits(63) | 1

        splits = self.resolve_physical_blocks_per_group(kv_caches)
        layers: dict[str, TransferRegion] = {}
        layer_views: dict[str, dict[str, torch.Tensor]] = {}
        # Packed rows start at pool offset zero. Other spans start their own segment.
        segment_starts = {(s.pool, s.offset) for s in memory.segments}
        skip_host = config.hisparse_shared_host_pool and (
            self.tp_rank != get_hisparse_host_leader_rank(self.vllm_config)
        )
        for layer_name in kv_caches:
            layer_spec = self.layer_specs.get(layer_name)
            if layer_spec is None:
                logger.debug(
                    "Skipping layer %s because no KV cache spec is present.",
                    layer_name,
                )
                continue
            group_index = config.transfer_group_index_by_layer[layer_name]
            group = config.transfer_groups[group_index]
            page_spans = memory.layer_spans[layer_name]
            span = page_spans[0]
            pool = span.pool
            if not (skip_host and group.host_resident) and pool not in registered_pools:
                registered_pools.append(pool)
            kernel_blocks = splits[group_index]
            length = sum(s.length for s in page_spans)
            assert span.block_stride % kernel_blocks == 0
            assert length % kernel_blocks == 0
            block = byte_view(kv_caches[layer_name][:1])
            views = layer_spec.slice_for_tp_transfer(block)
            layer_views[layer_name] = views
            # Singleton strides do not affect which bytes a view addresses.
            serialized = serialize_layer_meta_tensors(views)
            for name, (offset, shape, strides) in serialized.items():
                strides = tuple(0 if n == 1 else s for n, s in zip(shape, strides))
                serialized[name] = offset, shape, strides
            region = TransferRegion(
                layer_name=layer_name,
                base_addr=memory.address(span),
                block_stride=span.block_stride // kernel_blocks,
                page_size=length // kernel_blocks,
                group_index=group_index,
                row_offset=0 if (pool, span.offset) in segment_starts else span.offset,
                span_offsets=tuple(s.offset - span.offset for s in page_spans)
                if len(page_spans) > 1
                else (),
                views=serialized,
            )
            region.validate_views()
            layers[layer_name] = region

        registered = {
            tensor.data_ptr(): tensor
            for pool in registered_pools
            for tensor in memory.registration_tensors[pool]
        }
        candidate_addrs = list(registered)
        candidate_lens = [tensor.nbytes for tensor in registered.values()]

        if not registered:
            raise RuntimeError("No KV cache tensors were registered with Mooncake.")

        candidate_layout = replace(
            self.layout, splits=splits, layers=layers, layer_views=layer_views
        )
        candidate_regions = memory_regions(candidate_addrs, candidate_lens)
        prepared = prepare(candidate_layout) if prepare is not None else None
        self._backend.register_regions(candidate_regions)

        # Unregister regions owned exclusively by a replaced layout so old
        # buffers never stay pinned in the backend after their tensors free.
        stale_regions: list[MemoryRegion] = []
        if self.seen_base_addresses and not self._kv_unregistered:
            new_keys = set(zip(candidate_addrs, candidate_lens, strict=True))
            stale_regions = [
                region
                for region in self.memory_regions
                if (region.base_addr, region.length) not in new_keys
            ]

        # Commit published state only after validation and backend registration.
        self.layout_id = candidate_layout_id
        self.seen_base_addresses = candidate_addrs
        self._kv_data_lens = candidate_lens
        self.layout = candidate_layout
        self._kv_unregistered = False
        self._rollback_pending = False
        self.device_kv_caches = kv_caches
        if commit is not None:
            commit(prepared)
        if stale_regions:
            try:
                self._backend.unregister_regions(stale_regions)
            except Exception:
                self._pending_unregister.extend(stale_regions)
                raise
        logger.debug("Registered %d layer regions", len(layers))

    def rollback_registration(self) -> None:
        """Undo a committed registration (e.g. if listener startup fails).

        Ownership state is cleared only after backend unregistration succeeds so
        a failed unregister leaves regions tracked for retry/shutdown.
        """
        if self.seen_base_addresses and not self._kv_unregistered:
            self._rollback_pending = True
            self._backend.unregister_regions(self.memory_regions)
            self._rollback_pending = False
        self.layout_id = 0
        self.seen_base_addresses = []
        self._kv_data_lens = []
        self._kv_unregistered = False
        self.device_kv_caches = {}
        self.layout = replace(self.layout, splits=[], layers={}, layer_views={})

    def drain_pending_unregisters(self) -> None:
        """Retry any unregistrations deferred by an earlier failure."""
        if self._pending_unregister:
            self._backend.unregister_regions(self._pending_unregister)
            self._pending_unregister.clear()
        if self._rollback_pending:
            self.rollback_registration()

    def unregister(self) -> None:
        if self._pending_unregister:
            self._backend.unregister_regions(self._pending_unregister)
            self._pending_unregister.clear()
        if self._kv_unregistered or not self.seen_base_addresses:
            return
        self._backend.unregister_regions(self.memory_regions)
        self._kv_unregistered = True
        self._rollback_pending = False

    def restore(self) -> None:
        if not self._kv_unregistered:
            return
        self._backend.register_regions(self.memory_regions)
        self._kv_unregistered = False

    def filter_host_block_ids(self, block_ids: list[list[int]]) -> list[list[int]]:
        """Empty the host-resident groups a non-leader rank does not own."""
        if not self.kv_cache_config.hisparse_shared_host_pool:
            return block_ids
        if self.tp_rank == get_hisparse_host_leader_rank(self.vllm_config):
            return block_ids
        return [
            [] if group.host_resident else ids
            for group, ids in zip(self.kv_cache_config.transfer_groups, block_ids)
        ]
