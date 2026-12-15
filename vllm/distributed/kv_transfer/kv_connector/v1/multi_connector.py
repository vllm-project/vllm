# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from math import lcm
from typing import TYPE_CHECKING, Any, TypeVar, cast

import torch

from vllm.config import VllmConfig
from vllm.config.kv_transfer import KVCacheAccess, KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBaseType
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    CopyBlocksOp,
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    KVConnectorWorkerMetadata,
    KVLoadRange,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput

if TYPE_CHECKING:
    from vllm.distributed.kv_events import KVCacheEvent
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

_K = TypeVar("_K")


@dataclass(frozen=True)
class ConnectorLoad:
    connector_index: int
    load_range: KVLoadRange
    use_range_api: bool


@dataclass(frozen=True)
class RequestLoadPlan:
    assignments: tuple[ConnectorLoad, ...]
    is_async: bool
    fallback_index: int
    load_modes: tuple[bool, ...]
    loaded_group_ids: tuple[int, ...] = ()

    @property
    def num_tokens(self) -> int:
        return sum(a.load_range.num_tokens for a in self.assignments)

    @property
    def connector_indices(self) -> tuple[int, ...]:
        return tuple(a.connector_index for a in self.assignments)


@dataclass
class AsyncLoadProgress:
    unfinished_connector_indices: set[int]
    has_error: bool = False
    request_finished: bool = False


@dataclass
class MultiKVConnectorMetadata(KVConnectorMetadata):
    metadata: tuple[KVConnectorMetadata, ...]
    extra_async_saves: dict[str, int] | None = None
    pending_async_loads: dict[str, tuple[int, ...]] | None = None


@dataclass
class MultiKVConnectorWorkerMetadata(KVConnectorWorkerMetadata):
    metadata: tuple[KVConnectorWorkerMetadata | None, ...]

    def aggregate(self, other: KVConnectorWorkerMetadata) -> KVConnectorWorkerMetadata:
        assert isinstance(other, MultiKVConnectorWorkerMetadata)

        assert len(self.metadata) == len(other.metadata)
        metadata_list = []
        for metadata1, metadata2 in zip(self.metadata, other.metadata):
            if metadata1 is None:
                metadata_list.append(metadata2)
            elif metadata2 is None:
                metadata_list.append(metadata1)
            else:
                metadata_list.append(metadata1.aggregate(metadata2))

        return MultiKVConnectorWorkerMetadata(metadata=tuple(metadata_list))


@dataclass
class MultiKVConnectorHandshakeMetadata(KVConnectorHandshakeMetadata):
    """One worker's handshake metadata, an entry per sub-connector."""

    metadata: tuple[KVConnectorHandshakeMetadata | None, ...]


@dataclass
class MultiKVConnectorStats(KVConnectorStats):
    """Maintain a dict of KVConnectorStats objects, one for each connector.
    This is used to aggregate the stats from all connectors separately.
    """

    def to_dict(self) -> dict[str, Any]:
        return {
            connector_id: stats.to_dict() for connector_id, stats in self.data.items()
        }

    def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
        for connector_id, stats in other.data.items():
            if connector_id not in self.data:
                self[connector_id] = stats
            else:
                assert isinstance(stats, type(self.data[connector_id]))
                self[connector_id] = self[connector_id].aggregate(stats)
        return self

    def reset(self):
        for stats in self.data.values():
            stats.reset()

    def reduce(self) -> dict[str, Any]:
        # TODO (NickLucche) Adjust for logging on separate lines
        return {
            connector_id: stats.reduce() for connector_id, stats in self.data.items()
        }

    def is_empty(self) -> bool:
        return all(stats.is_empty() for stats in self.data.values())

    def __getitem__(self, connector_id: str) -> KVConnectorStats:
        return self.data[connector_id]

    def __setitem__(self, connector_id: str, stats: KVConnectorStats):
        self.data[connector_id] = stats


class MultiKVConnectorPromMetrics(KVConnectorPromMetrics):
    def __init__(
        self,
        vllm_config: "VllmConfig",
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
        prom_metrics: dict[str, KVConnectorPromMetrics],
    ):
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)
        self._prom_metrics = prom_metrics

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0):
        for connector_id, stats_data in transfer_stats_data.items():
            prom_metrics = self._prom_metrics.get(connector_id)
            if prom_metrics is not None:
                prom_metrics.observe(stats_data, engine_idx)


class MultiConnector(KVConnectorBase_V1, SupportsHMA):
    """A wrapper for using multiple KVConnectors at the same time.

    The default logic is:
    - Load KV from the first connector that advertises available tokens.
    - Save to all connectors.

    With `load_policy=range_aware`, ordered connectors may load contiguous,
    non-overlapping ranges of the same prefix.
    """

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        """MultiConnector requires PIECEWISE CUDA graph mode if any of its
        child connectors require it.
        """
        connectors_config = extra_config.get("connectors", [])
        for conn_config in connectors_config:
            temp_ktc = KVTransferConfig(**conn_config)
            connector_cls = KVConnectorFactory.get_connector_class(temp_ktc)
            child_extra_config = conn_config.get("kv_connector_extra_config", {})
            if connector_cls.requires_piecewise_for_cudagraph(child_extra_config):
                return True
        return False

    @classmethod
    def requires_split_kv_write_ops(cls, extra_config: dict[str, Any]) -> bool:
        connectors_config = extra_config.get("connectors", [])
        for conn_config in connectors_config:
            temp_ktc = KVTransferConfig(**{"kv_role": "kv_producer", **conn_config})
            connector_cls = KVConnectorFactory.get_connector_class(temp_ktc)
            child_extra = conn_config.get("kv_connector_extra_config", {})
            if getattr(connector_cls, "requires_split_kv_write_ops", lambda _e: False)(
                child_extra
            ):
                return True
        return False

    @classmethod
    def all_children_support_hma(cls, kv_transfer_config: "KVTransferConfig") -> bool:
        """Return True only if every configured child connector supports HMA."""
        connectors_config = kv_transfer_config.kv_connector_extra_config.get(
            "connectors", []
        )
        if not connectors_config:
            return False
        for conn_config in connectors_config:
            child_config = KVTransferConfig(
                **{"engine_id": kv_transfer_config.engine_id, **conn_config}
            )
            if not KVConnectorFactory.supports_hma_config(child_config):
                return False
        return True

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(
            vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config
        )

        assert vllm_config.kv_transfer_config is not None
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        load_policy = extra_config.get("load_policy")
        if load_policy not in (None, "range_aware"):
            raise ValueError(f"Unknown MultiConnector load_policy: {load_policy!r}")

        self._early_gpu_release_reqs: set[str] = set()
        self._dram_export_provider: Any | None = None
        self._dram_export_nixl_peer: Any | None = None
        cls_and_cfgs = self._get_connector_classes_and_configs(vllm_config)
        self._connectors = self._instantiate_sub_connectors(
            cls_and_cfgs, role, kv_cache_config
        )
        self._ktc_kv_transfer_config = [
            temp_config.kv_transfer_config for _, temp_config in cls_and_cfgs
        ]

        self._range_load = load_policy == "range_aware"
        self._scheduler_block_size = None
        if self._range_load:
            self._scheduler_block_size, _ = resolve_kv_cache_block_sizes(
                kv_cache_config, vllm_config
            )
        self._all_support_hma = MultiConnector.all_children_support_hma(
            vllm_config.kv_transfer_config
        )
        assert (
            vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            or self._all_support_hma
        ), "HMA should not be enabled unless all sub-connectors support it"

        # A mapping from request id to the index of the connector chosen to
        # load the request from (if any).
        self._requests_to_connector: dict[str, int] = {}
        self._load_plans: dict[str, RequestLoadPlan] = {}
        self._async_load_connectors_to_send: dict[str, tuple[int, ...]] = {}
        self._async_load_progress: dict[str, AsyncLoadProgress] = {}

        # Keeps track of *additional* remaining async saves (beyond 1) to be
        # finished per request. Propagated from scheduler to worker side via
        # the connector metadata.
        self._extra_async_saves: dict[str, int] = {}

    def _instantiate_sub_connectors(
        self,
        cls_and_cfgs: list[tuple[type[KVConnectorBaseType], "VllmConfig"]],
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ) -> list[KVConnectorBase_V1]:
        def _is_lw_cls(c_cls: type) -> bool:
            return any(b.__name__ == "LayerwiseOffloadConnector" for b in c_cls.__mro__)

        lw_indices = [
            i for i, (c_cls, _) in enumerate(cls_and_cfgs) if _is_lw_cls(c_cls)
        ]
        if not lw_indices:
            conns = [
                cast(KVConnectorBase_V1, c_cls(t_cfg, role, kv_cache_config))
                for c_cls, t_cfg in cls_and_cfgs
            ]
            if any(
                isinstance(c, MultiConnector) and c._dram_export_provider is not None
                for c in conns
            ):
                raise ValueError("Nested MultiConnector is not supported.")
            return conns

        if any(issubclass(c_cls, MultiConnector) for c_cls, _ in cls_and_cfgs):
            raise ValueError("Nested MultiConnector is not supported.")
        if len(lw_indices) > 1:
            raise ValueError(
                "MultiConnector cannot have multiple LayerwiseOffloadConnectors."
            )
        lw_idx = lw_indices[0]
        lw_cls, lw_cfg = cls_and_cfgs[lw_idx]
        provider = cast(Any, lw_cls(lw_cfg, role, kv_cache_config))
        if len(cls_and_cfgs) == 1:
            return [provider]

        from vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.config import (  # noqa: E501
            DEFAULT_ALLOWED_P2P_SIBLINGS,
        )
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            NixlPullConnector,
        )

        if len(cls_and_cfgs) > 2:
            raise ValueError(
                "LayerwiseOffloadConnector supports at most one NixlPullConnector "
                "sibling."
            )
        peer_idx = 1 - lw_idx
        peer_cls, peer_cfg = cls_and_cfgs[peer_idx]
        if (
            not issubclass(peer_cls, NixlPullConnector)
            or peer_cls.__name__ not in DEFAULT_ALLOWED_P2P_SIBLINGS
        ):
            raise ValueError(
                f"Unsupported MultiConnector sibling {peer_cls.__name__!r}; only "
                "pull-mode NixlPullConnector / NixlConnector DRAM export is supported."
            )
        peer_ktc = peer_cfg.kv_transfer_config
        if peer_ktc is not None:
            if peer_ktc.get_from_extra_config(
                "bidirectional_kv_xfer", False
            ) or peer_ktc.get_from_extra_config("enable_bidirectional_kv_xfer", False):
                raise ValueError(
                    "DRAM export does not support bidirectional_kv_xfer=True."
                )
            if not peer_ktc.is_kv_producer or peer_ktc.is_kv_consumer:
                raise ValueError(
                    "DRAM export requires kv_role='kv_producer' on the NIXL sibling "
                    f"(got {peer_ktc.kv_role!r})."
                )
        provider.bind_nixl_dram_export_peer()
        peer_kv_cfg = replace(kv_cache_config, num_blocks=provider.num_export_blocks)
        peer = cast(KVConnectorBase_V1, peer_cls(peer_cfg, role, peer_kv_cfg))
        peer_w = getattr(peer, "connector_worker", None)
        if peer_w is not None:
            if bool(getattr(peer_w, "use_host_buffer", False)):
                raise ValueError(
                    "DRAM export registers DDRArena directly; do not enable "
                    "NIXL use_host_buffer (kv_buffer_device='cpu')."
                )
            if (
                int(getattr(peer_w, "_physical_blocks_per_logical_kv_block", 1) or 1)
                > 1
            ):
                raise ValueError(
                    "DRAM export does not support sub-block GPU kernel splitting."
                )
        self._dram_export_provider = provider
        self._dram_export_nixl_peer = peer
        out: list[KVConnectorBase_V1] = [provider, provider]
        out[lw_idx] = provider
        out[peer_idx] = peer
        return out

    @property
    def sub_connectors(self) -> list[KVConnectorBase_V1]:
        return list(self._connectors)

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        return bool(self._connectors) and all(
            c.supports_divergent_local_hybrid_hits for c in self._connectors
        )

    @property
    def supports_transfer_polling(self) -> bool:
        return bool(self._connectors) and all(
            c.supports_transfer_polling for c in self._connectors
        )

    @classmethod
    def supports_lookahead_block_hashes(
        cls, kv_transfer_config: "KVTransferConfig"
    ) -> bool:
        connectors_config = kv_transfer_config.kv_connector_extra_config.get(
            "connectors", []
        )
        if not connectors_config:
            return False
        for conn_config in connectors_config:
            child_config = KVTransferConfig(
                **{"engine_id": kv_transfer_config.engine_id, **conn_config}
            )
            connector_cls = KVConnectorFactory.get_connector_class(child_config)
            if not connector_cls.supports_lookahead_block_hashes(child_config):
                return False
        return True

    @staticmethod
    def _build_child_config(
        parent: "KVTransferConfig", child: dict[str, Any]
    ) -> "KVTransferConfig":
        cfg: dict[str, Any] = {
            "engine_id": parent.engine_id,
            "kv_role": child.get("kv_role", parent.kv_role),
            "enable_kv_checksum": child.get(
                "enable_kv_checksum", parent.enable_kv_checksum
            ),
            **child,
        }
        return KVTransferConfig(**cfg)

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: "KVTransferConfig") -> KVCacheAccess:
        access = KVCacheAccess.IN_PROCESS
        connectors = kv_transfer_config.kv_connector_extra_config.get("connectors", [])

        def _is_pull_nixl(c: Any) -> bool:
            return (
                isinstance(c, dict)
                and not c.get("kv_connector_module_path")
                and c.get("kv_connector") in ("NixlConnector", "NixlPullConnector")
                and str(
                    (c.get("kv_connector_extra_config") or {}).get(
                        "transfer_mode", "pull"
                    )
                ).lower()
                != "push"
            )

        has_lw = False
        if any(_is_pull_nixl(c) for c in connectors) and any(
            isinstance(c, dict)
            and (
                c.get("kv_connector") == "LayerwiseOffloadConnector"
                or bool(c.get("kv_connector_module_path"))
            )
            for c in connectors
        ):
            from vllm.distributed.kv_transfer.kv_connector.v1.layerwise_offload.config import (  # noqa: E501
                _is_connector_kind,
            )

            has_lw = any(
                isinstance(c, dict)
                and _is_connector_kind(
                    c.get("kv_connector"),
                    c.get("kv_connector_module_path"),
                    "LayerwiseOffloadConnector",
                )
                for c in connectors
            )
        for conn_config in connectors:
            if has_lw and _is_pull_nixl(conn_config):
                continue
            child_config = cls._build_child_config(kv_transfer_config, conn_config)
            access |= KVConnectorFactory.kv_cache_access(child_config)
        return access

    @property
    def requires_kv_delivery(self) -> bool:
        return any(c.requires_kv_delivery for c in self._connectors)

    @property
    def has_unordered_loads(self) -> bool:
        return any(c.has_unordered_loads for c in self._connectors)

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: "KVTransferConfig") -> bool:
        children = [
            cls._build_child_config(kv_transfer_config, c)
            for c in kv_transfer_config.kv_connector_extra_config.get("connectors", [])
        ]
        return bool(children) and all(
            KVConnectorFactory.get_connector_class(c).supports_sleep_mode(c)
            for c in children
        )

    @classmethod
    def only_restores_canonical_kv(cls, kv_transfer_config: "KVTransferConfig") -> bool:
        children = [
            cls._build_child_config(kv_transfer_config, c)
            for c in kv_transfer_config.kv_connector_extra_config.get("connectors", [])
        ]
        return bool(children) and all(
            KVConnectorFactory.get_connector_class(c).only_restores_canonical_kv(c)
            for c in children
        )

    @classmethod
    def requests_sliding_window_replay(
        cls, kv_transfer_config: "KVTransferConfig"
    ) -> bool:
        children = [
            cls._build_child_config(kv_transfer_config, c)
            for c in kv_transfer_config.kv_connector_extra_config.get("connectors", [])
        ]
        return bool(children) and all(
            KVConnectorFactory.get_connector_class(c).requests_sliding_window_replay(c)
            for c in children
        )

    @classmethod
    def _get_connector_classes_and_configs(
        cls, vllm_config: "VllmConfig"
    ) -> list[tuple[type[KVConnectorBaseType], "VllmConfig"]]:
        assert vllm_config.kv_transfer_config is not None
        ktcs = vllm_config.kv_transfer_config.kv_connector_extra_config.get(
            "connectors"
        )
        assert ktcs is not None
        ret: list[tuple[type[KVConnectorBaseType], VllmConfig]] = []
        for ktc in ktcs:
            temp_config = copy.copy(vllm_config)
            temp_config._parent_kv_transfer_config = (  # type: ignore[attr-defined]
                getattr(vllm_config, "_parent_kv_transfer_config", None)
                or vllm_config.kv_transfer_config
            )
            temp_config.kv_transfer_config = cls._build_child_config(
                vllm_config.kv_transfer_config, ktc
            )
            ret.append(
                (
                    KVConnectorFactory.get_connector_class(
                        temp_config.kv_transfer_config
                    ),
                    temp_config,
                )
            )
        return ret

    @staticmethod
    def _peer_has_live_registrations(peer: Any) -> bool:
        if hasattr(peer, "has_live_memory_registrations"):
            return bool(peer.has_live_memory_registrations)
        pw = getattr(peer, "connector_worker", None)
        return bool(
            pw is not None
            and getattr(pw, "_registered_descs", None)
            and not getattr(pw, "_kv_unregistered", False)
        )

    @staticmethod
    def _reset_nixl_peer_for_reregister(peer: Any, export_num_blocks: int) -> None:
        if hasattr(peer, "kv_cache_config") and peer.kv_cache_config is not None:
            peer.kv_cache_config = replace(
                peer.kv_cache_config, num_blocks=export_num_blocks
            )
        pw = getattr(peer, "connector_worker", None)
        if pw is None:
            return
        if hasattr(pw, "kv_cache_config") and pw.kv_cache_config is not None:
            pw.kv_cache_config = replace(
                pw.kv_cache_config, num_blocks=export_num_blocks
            )
        pw.num_blocks = export_num_blocks
        if hasattr(pw, "_logical_num_blocks"):
            pw._logical_num_blocks = export_num_blocks
        pw.device_kv_caches = {}
        for attr in (
            "_registered_descs",
            "block_len_per_layer",
            "block_stride_per_layer",
            "region_group_ids",
            "region_num_blocks",
            "region_mem_types",
            "region_members",
            "_region_by_layer",
            "_layer_views",
        ):
            obj = getattr(pw, attr, None)
            if isinstance(obj, list | dict):
                obj.clear()
        pw._kv_unregistered = False

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        provider = self._dram_export_provider
        peer = self._dram_export_nixl_peer
        if provider is not None and peer is not None:
            retained = bool(
                getattr(
                    getattr(provider, "worker_handler", None),
                    "_retained_for_peer_registration",
                    False,
                )
            )
            if retained or self._peer_has_live_registrations(peer):
                unreg_failed = False
                try:
                    peer.unregister_kv_caches()
                except Exception:
                    unreg_failed = True
                    raise
                finally:
                    if unreg_failed or self._peer_has_live_registrations(peer):
                        provider.suspend_for_retained_peer_registration()
            provider.clear_retained_peer_registration()
            provider.register_kv_caches(kv_caches)
            if not kv_caches:
                return
            dram_caches = provider.get_dram_export_kv_caches()
            if not dram_caches:
                return
            self._reset_nixl_peer_for_reregister(peer, provider.num_export_blocks)
            try:
                peer.register_kv_caches(dram_caches)
            except Exception:
                if self._peer_has_live_registrations(peer):
                    provider.suspend_for_retained_peer_registration()
                raise
            return
        for c in self._connectors:
            c.register_kv_caches(kv_caches)

    def _iter_teardown_order(self) -> list[KVConnectorBase_V1]:
        p = self._dram_export_provider
        if p is None or p not in self._connectors:
            return list(self._connectors)
        return [*(c for c in self._connectors if c is not p), p]

    def _iter_restore_order(self) -> list[KVConnectorBase_V1]:
        p = self._dram_export_provider
        if p is None or p not in self._connectors:
            return list(self._connectors)
        return [p, *(c for c in self._connectors if c is not p)]

    def unregister_kv_caches(self) -> None:
        provider = self._dram_export_provider
        peer = self._dram_export_nixl_peer
        for c in self._iter_teardown_order():
            unreg_failed = False
            try:
                c.unregister_kv_caches()
            except Exception:
                unreg_failed = True
                raise
            finally:
                if (
                    c is peer
                    and provider is not None
                    and (unreg_failed or self._peer_has_live_registrations(peer))
                ):
                    provider.suspend_for_retained_peer_registration()

    def restore_kv_caches(self) -> None:
        provider = self._dram_export_provider
        peer = self._dram_export_nixl_peer
        for c in self._iter_restore_order():
            try:
                c.restore_kv_caches()
            except Exception:
                if (
                    c is peer
                    and provider is not None
                    and self._peer_has_live_registrations(peer)
                ):
                    provider.suspend_for_retained_peer_registration()
                raise

    def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
        for connector in self._connectors:
            connector.bind_kv_cache_manager(kv_cache_manager)

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        for c in self._connectors:
            c.bind_gpu_block_pool(gpu_block_pool)

    # We must override the base class method here because we need to bind
    # the metadata to each connector in the order of the connectors in the
    # MultiKVConnectorMetadata.
    #
    # Note: Call the base class method to ensure metadata is also set on the
    # MultiConnector instance itself; otherwise, `has_connector_metadata()` will
    # always return False.
    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        assert isinstance(connector_metadata, MultiKVConnectorMetadata)
        if connector_metadata.extra_async_saves:
            self._extra_async_saves.update(connector_metadata.extra_async_saves)
        if self._range_load and connector_metadata.pending_async_loads:
            self._async_load_progress.update(
                {
                    req_id: AsyncLoadProgress(set(connector_ids))
                    for req_id, connector_ids in (
                        connector_metadata.pending_async_loads.items()
                    )
                }
            )
        for c, cm in zip(self._connectors, connector_metadata.metadata):
            c.bind_connector_metadata(cm)
        super().bind_connector_metadata(connector_metadata)

    def clear_connector_metadata(self) -> None:
        for c in self._connectors:
            c.clear_connector_metadata()
        super().clear_connector_metadata()

    def shutdown(self):
        exception: Exception | None = None
        peer = self._dram_export_nixl_peer
        provider = self._dram_export_provider
        peer_failed = False
        for c in self._iter_teardown_order():
            if (
                c is provider
                and peer is not None
                and (peer_failed or self._peer_has_live_registrations(peer))
            ):
                try:
                    provider.suspend_for_retained_peer_registration()
                except Exception as e:
                    logger.exception("Exception suspending %s.", c.__class__.__name__)
                    exception = exception or e
                continue
            if c is provider and peer is not None:
                provider.clear_retained_peer_registration()
            try:
                c.shutdown()
            except Exception as e:
                if c is peer:
                    peer_failed = True
                logger.exception(
                    "Exception during connector %s shutdown.", c.__class__.__name__
                )
                exception = e
        if exception:
            raise exception

    # ==============================
    # Worker-side methods
    # ==============================
    def get_mem_pool_context(self) -> AbstractContextManager | None:
        """Forward a custom KV cache memory pool from a child connector.

        KV cache is allocated once and can only live in one pool, so at
        most one child may provide a context.
        """
        found: list[tuple[str, AbstractContextManager]] = []
        for connector in self._connectors:
            if (ctx := connector.get_mem_pool_context()) is not None:
                found.append((type(connector).__name__, ctx))

        if len(found) > 1:
            names = [name for name, _ in found]
            raise ValueError(
                f"Multiple connectors provide a KV cache memory pool {names}; "
                "KV cache is allocated once and can only live in one pool. "
                "Configure custom_mem_pool on at most one connector."
            )
        return found[0][1] if found else None

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        for c in self._connectors:
            c.start_load_kv(forward_context, **kwargs)

    def finish_forward(self) -> None:
        for c in self._connectors:
            c.finish_forward()

    def reset_capture_state(self) -> None:
        for c in self._connectors:
            c.reset_capture_state()

    def on_kv_cache_ready(self) -> None:
        for c in self._connectors:
            c.on_kv_cache_ready()

    @property
    def supports_split_kv_write_hook(self) -> bool:
        return any(c.supports_split_kv_write_hook for c in self._connectors)

    @property
    def supports_indexer_kv_hooks(self) -> bool:
        return any(c.supports_indexer_kv_hooks for c in self._connectors)

    def wait_for_layer_write(self, layer_name: str) -> None:
        for c in self._connectors:
            if c.supports_split_kv_write_hook:
                c.wait_for_layer_write(layer_name)

    def save_kv_layer_write(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ) -> None:
        for c in self._connectors:
            if c.supports_split_kv_write_hook:
                c.save_kv_layer_write(layer_name, kv_layer, attn_metadata, **kwargs)

    def on_indexer_topk_ready(
        self,
        indexer_layer_name: str,
        topk_indices: torch.Tensor,
        attn_metadata: AttentionMetadata | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        for c in self._connectors:
            if c.supports_indexer_kv_hooks:
                c.on_indexer_topk_ready(
                    indexer_layer_name, topk_indices, attn_metadata, **kwargs
                )

    def wait_for_layer_load(self, layer_name: str) -> None:
        for c in self._connectors:
            c.wait_for_layer_load(layer_name)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ) -> None:
        for c in self._connectors:
            c.save_kv_layer(layer_name, kv_layer, attn_metadata, **kwargs)

    def wait_for_save(self):
        for c in self._connectors:
            c.wait_for_save()

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        results = self.get_transfer_results(finished_req_ids)
        return (
            results.finished_sending or None,
            results.finished_recving or None,
        )

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        results = KVConnectorTransferResults()
        completed_loads: list[str] = []
        if self._range_load:
            for req_id in finished_req_ids:
                progress = self._async_load_progress.get(req_id)
                if progress is not None:
                    # Request cancellation does not stop in-flight KV writes.
                    progress.request_finished = True
                    if not progress.unfinished_connector_indices:
                        completed_loads.append(req_id)

        for i, c in enumerate(self._connectors):
            child_results = c.get_transfer_results(finished_req_ids)
            results.kv_checksums.update(child_results.kv_checksums)
            if not self._range_load:
                results.finished_recving.update(child_results.finished_recving)
                results.failed_recving.update(child_results.failed_recving)
            else:
                for req_id in child_results.failed_recving:
                    progress = self._async_load_progress.get(req_id)
                    if (
                        progress is not None
                        and i in progress.unfinished_connector_indices
                    ):
                        progress.has_error = True
                for req_id in child_results.finished_recving:
                    progress = self._async_load_progress.get(req_id)
                    if progress is not None:
                        if i not in progress.unfinished_connector_indices:
                            continue
                        progress.unfinished_connector_indices.remove(i)
                        if progress.unfinished_connector_indices:
                            continue
                        if progress.has_error:
                            results.failed_recving.add(req_id)
                        if progress.request_finished:
                            completed_loads.append(req_id)
                    elif req_id in child_results.failed_recving:
                        results.failed_recving.add(req_id)
                    results.finished_recving.add(req_id)
            # Aggregate finished sending request ids - only include
            # once we've drained the "extra" count (for cases where
            # more than one connector is async-saving the same request).
            for req_id in child_results.finished_sending:
                extra_pending = self._extra_async_saves.get(req_id)
                if extra_pending is None:
                    results.finished_sending.add(req_id)
                else:
                    assert extra_pending > 0
                    if extra_pending == 1:
                        del self._extra_async_saves[req_id]
                    else:
                        self._extra_async_saves[req_id] = extra_pending - 1
        # Keep completed entries through this poll to suppress duplicate notices.
        for req_id in completed_loads:
            del self._async_load_progress[req_id]
        return results

    def get_block_ids_with_load_errors(self) -> set[int]:
        agg_block_ids: set[int] = set()
        for c in self._connectors:
            agg_block_ids |= c.get_block_ids_with_load_errors()
        return agg_block_ids

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp):
        """Set xPU-specific copy ops for all sub-connectors."""
        for c in self._connectors:
            c.set_host_xfer_buffer_ops(copy_operation)

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata):
        """Handle preempted requests for all sub-connectors."""
        assert isinstance(kv_connector_metadata, MultiKVConnectorMetadata)
        for c, cm in zip(self._connectors, kv_connector_metadata.metadata):
            c.handle_preemptions(cm)

    def get_finished_count(self) -> int | None:
        child_counts = [
            connector.get_finished_count() for connector in self._connectors
        ]
        if any(count is None for count in child_counts):
            return None
        counts = {count for count in child_counts if count is not None}
        if len(counts) > 1:
            raise ValueError(
                "MultiConnector children returned incompatible finished counts: "
                f"{sorted(counts)}"
            )
        return next(iter(counts), None)

    def build_connector_worker_meta(self) -> KVConnectorWorkerMetadata | None:
        metadata_list: list[KVConnectorWorkerMetadata | None] | None = None
        for i, c in enumerate(self._connectors):
            kv_connector_worker_meta = c.build_connector_worker_meta()
            if metadata_list is None and kv_connector_worker_meta is not None:
                metadata_list = [None] * i
            if metadata_list is not None:
                metadata_list.append(kv_connector_worker_meta)
        if metadata_list is None:
            return None
        return MultiKVConnectorWorkerMetadata(metadata=tuple(metadata_list))

    # TODO: Add a generic implementation of 'get_kv_connector_kv_cache_events'
    # method for the MultiConnector. It should be able to get events from
    # multiple connectors, handling the case where only a subset of the
    # requested connectors implements the 'get_kv_connector_kv_cache_events'
    # WIP: https://github.com/vllm-project/vllm/pull/31811

    # ==============================
    # Scheduler-side methods
    # ==============================
    def get_loaded_kv_cache_group_ids(self, request: "Request") -> tuple[int, ...]:
        if self._range_load:
            return self._load_plans[request.request_id].loaded_group_ids
        else:
            connector_index = self._requests_to_connector[request.request_id]
        connector = self._connectors[connector_index]
        return connector.get_loaded_kv_cache_group_ids(request)

    def get_loaded_kv_cache_group_ids_for_prefix(
        self, request: "Request", end_token: int
    ) -> tuple[int, ...]:
        if not self._range_load:
            child = self._connectors[self._requests_to_connector[request.request_id]]
            return child.get_loaded_kv_cache_group_ids_for_prefix(request, end_token)
        return self._resolve_plan_for_prefix(request, end_token).loaded_group_ids

    def _resolve_plan_for_prefix(
        self, request: "Request", end_token: int
    ) -> RequestLoadPlan:
        plan = self._load_plans[request.request_id]
        start = plan.assignments[0].load_range.start_token
        if end_token != start + plan.num_tokens:
            assignments = tuple(
                replace(
                    a,
                    load_range=KVLoadRange(
                        a.load_range.start_token,
                        min(a.load_range.end_token, end_token),
                    ),
                )
                for a in plan.assignments
                if a.load_range.num_tokens and a.load_range.start_token < end_token
            )
            plan = replace(plan, assignments=assignments)
            plan = self._assign_windows(request, plan) or self._single_load_plan(
                request,
                plan.fallback_index,
                start,
                end_token,
                plan.load_modes,
                validate_windows=True,
            )
        return plan

    def _assign_windows(
        self, request: "Request", plan: RequestLoadPlan
    ) -> RequestLoadPlan | None:
        groups = self._kv_cache_config.kv_cache_groups
        full = {
            i
            for i, g in enumerate(groups)
            if issubclass(g.manager_cls, FullAttentionManager)
        }
        windows = set(range(len(groups))) - full
        if any(
            not issubclass(groups[i].manager_cls, SlidingWindowManager) for i in windows
        ):
            return None
        if any(
            not full.issubset(
                self._connectors[a.connector_index].get_loaded_kv_cache_group_ids(
                    request
                )
            )
            or (windows and not a.use_range_api)
            for a in plan.assignments
        ):
            return None
        if not windows:
            return replace(plan, loaded_group_ids=tuple(sorted(full)))

        end = plan.assignments[0].load_range.start_token + plan.num_tokens
        assignments = {a.connector_index: a for a in plan.assignments}
        for i, child in enumerate(self._connectors):
            if not child.supports_load_range or plan.load_modes[i] != plan.is_async:
                continue
            owned = windows.intersection(
                child.get_loadable_window_group_ids(request, end)
            )
            if not owned:
                continue
            assignment = assignments.get(
                i, ConnectorLoad(i, KVLoadRange(end, end), True)
            )
            assignments[i] = replace(
                assignment,
                load_range=replace(
                    assignment.load_range,
                    window_group_ids=tuple(sorted(owned)),
                    window_end_token=end,
                ),
            )
            windows -= owned
            if not windows:
                return replace(
                    plan,
                    assignments=tuple(assignments.values()),
                    loaded_group_ids=tuple(range(len(groups))),
                )
        return None

    def _single_load_plan(
        self,
        request: "Request",
        index: int,
        start: int,
        end: int,
        load_modes: tuple[bool, ...],
        *,
        validate_windows: bool = False,
    ) -> RequestLoadPlan:
        child = self._connectors[index]
        loaded_groups = child.get_loaded_kv_cache_group_ids_for_prefix(request, end)
        if validate_windows:
            windows = child.get_loadable_window_group_ids(request, end)
            loaded_groups = tuple(
                group_id
                for group_id in loaded_groups
                if group_id in windows
                or not issubclass(
                    self._kv_cache_config.kv_cache_groups[group_id].manager_cls,
                    SlidingWindowManager,
                )
            )
        return RequestLoadPlan(
            assignments=(ConnectorLoad(index, KVLoadRange(start, end), False),),
            is_async=load_modes[index],
            fallback_index=index,
            load_modes=load_modes,
            loaded_group_ids=loaded_groups,
        )

    def _effective_load_range_alignment(self, connector: KVConnectorBase_V1) -> int:
        assert self._scheduler_block_size is not None
        connector_alignment = connector.load_range_alignment
        if connector_alignment is None:
            return self._scheduler_block_size
        if connector_alignment <= 0:
            raise ValueError(
                "Connector load_range_alignment must be positive, got "
                f"{connector_alignment} for {connector.__class__.__name__}"
            )
        return lcm(self._scheduler_block_size, connector_alignment)

    def _sanitize_dram_export_request_params(self, request: "Request") -> None:
        if self._dram_export_nixl_peer is None or not request.kv_transfer_params:
            return
        params = request.kv_transfer_params
        if params.get("do_remote_prefill"):
            params["do_remote_prefill"] = False
            params.pop("remote_block_ids", None)
            params.pop("remote_num_tokens", None)
        elif params.get("do_remote_decode") and params.get("remote_block_ids"):
            params.pop("remote_block_ids", None)
            params.pop("remote_num_tokens", None)

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        self._sanitize_dram_export_request_params(request)
        if not self._range_load:
            to_return = (0, False)
            for i, c in enumerate(self._connectors):
                if c is self._dram_export_nixl_peer:
                    continue
                toks, load_async = c.get_num_new_matched_tokens(
                    request, num_computed_tokens
                )
                if toks is None:
                    return (None, False)
                if to_return[0] == 0 and toks > 0:
                    self._requests_to_connector[request.request_id] = i
                    to_return = (toks, load_async)
            return to_return

        req_id = request.request_id
        self._load_plans.pop(req_id, None)
        raw_matches = [
            (0, False)
            if c is self._dram_export_nixl_peer
            else c.get_num_new_matched_tokens(request, num_computed_tokens)
            for c in self._connectors
        ]
        if any(toks is None for toks, _ in raw_matches):
            return (None, False)
        matches = [
            (toks, load_async) for toks, load_async in raw_matches if toks is not None
        ]

        covered = num_computed_tokens
        ranges: dict[int, KVLoadRange] = {}
        for i, ((toks, _), connector) in enumerate(zip(matches, self._connectors)):
            endpoint = num_computed_tokens + toks
            if endpoint <= covered or not connector.supports_load_range:
                continue
            alignment = self._effective_load_range_alignment(connector)
            if ranges:
                previous_connector = next(reversed(ranges))
                alignment = lcm(
                    alignment,
                    self._effective_load_range_alignment(
                        self._connectors[previous_connector]
                    ),
                )
                if covered % alignment:
                    aligned_covered = covered // alignment * alignment
                    previous_range = ranges[previous_connector]
                    if aligned_covered <= previous_range.start_token:
                        continue
                    ranges[previous_connector] = KVLoadRange(
                        previous_range.start_token,
                        aligned_covered,
                    )
                    covered = aligned_covered
            elif covered % alignment:
                continue
            ranges[i] = KVLoadRange(covered, endpoint)
            covered = endpoint

        if not ranges:
            return self._select_single_load(request, matches, num_computed_tokens)

        terminal_connector = next(reversed(ranges))

        if len(ranges) == 1 and all(
            issubclass(g.manager_cls, FullAttentionManager)
            for g in self._kv_cache_config.kv_cache_groups
        ):
            return self._select_single_load(request, matches, num_computed_tokens)

        async_loads = tuple(i for i in ranges if matches[i][1])
        if async_loads and len(async_loads) != len(ranges):
            # A range request has one scheduler-level completion state. Mixing
            # sync and async children can acknowledge tokens that a sync child
            # has not loaded in the step where the request is parked.
            return self._select_single_load(request, matches, num_computed_tokens)

        longest_single = max(matches, key=lambda match: match[0])
        if longest_single[0] > covered - num_computed_tokens:
            return self._select_single_load(request, matches, num_computed_tokens)

        prefix_plan = RequestLoadPlan(
            assignments=tuple(
                ConnectorLoad(i, load_range, True) for i, load_range in ranges.items()
            ),
            is_async=bool(async_loads),
            fallback_index=terminal_connector,
            load_modes=tuple(is_async for _, is_async in matches),
        )
        plan = self._assign_windows(request, prefix_plan)
        if plan is None:
            return self._select_single_load(request, matches, num_computed_tokens)
        self._load_plans[req_id] = plan
        return plan.num_tokens, plan.is_async

    def _select_single_load(
        self,
        request: "Request",
        matches: list[tuple[int, bool]],
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        """Fall back to the connector with the longest complete prefix."""
        chosen = max(range(len(matches)), key=lambda i: matches[i][0])
        toks, load_async = matches[chosen]
        if toks > 0:
            self._load_plans[request.request_id] = self._single_load_plan(
                request,
                chosen,
                num_computed_tokens,
                num_computed_tokens + toks,
                tuple(is_async for _, is_async in matches),
            )
        return (toks, load_async) if toks > 0 else (0, False)

    def get_external_cache_hit_sources(
        self,
        request: "Request",
        num_external_tokens: int,
    ) -> dict[CacheHitSource, int]:
        if self._range_load and num_external_tokens:
            sources: dict[CacheHitSource, int] = {}
            for assignment in self._load_plans[request.request_id].assignments:
                if not assignment.load_range.num_tokens:
                    continue
                child = self._connectors[assignment.connector_index]
                for source, count in child.get_external_cache_hit_sources(
                    request, assignment.load_range.num_tokens
                ).items():
                    sources[source] = sources.get(source, 0) + count
            return sources
        chosen_connector = self._requests_to_connector.get(request.request_id)
        if chosen_connector is None:
            return super().get_external_cache_hit_sources(request, num_external_tokens)
        return self._connectors[chosen_connector].get_external_cache_hit_sources(
            request, num_external_tokens
        )

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        req_id = request.request_id
        if self._range_load:
            if num_external_tokens > 0:
                start = self._load_plans[req_id].assignments[0].load_range.start_token
                plan = self._resolve_plan_for_prefix(
                    request, start + num_external_tokens
                )
                self._load_plans[req_id] = plan
                if plan.is_async:
                    self._async_load_connectors_to_send[req_id] = plan.connector_indices
                assignments = {a.connector_index: a for a in plan.assignments}
            else:
                assignments = {}
            for i, c in enumerate(self._connectors):
                assignment = assignments.get(i)
                if assignment is None:
                    c.update_state_after_alloc(request, blocks, 0)
                elif assignment.use_range_api:
                    c.update_state_after_alloc_for_range(
                        request, blocks, assignment.load_range
                    )
                else:
                    c.update_state_after_alloc(
                        request, blocks, assignment.load_range.num_tokens
                    )
            return

        chosen_connector = self._requests_to_connector.get(req_id, -1)
        for i, c in enumerate(self._connectors):
            if i == chosen_connector:
                # Forward call to the chosen connector (if any).
                c.update_state_after_alloc(request, blocks, num_external_tokens)
            else:
                # Other connectors still receive the request's real blocks
                c.update_state_after_alloc(request, blocks, 0)

    def on_new_request(self, request: "Request") -> None:
        self._sanitize_dram_export_request_params(request)
        for c in self._iter_teardown_order():
            c.on_new_request(request)

    def may_load_async(self, request: "Request") -> bool:
        return any(
            c is not self._dram_export_nixl_peer and c.may_load_async(request)
            for c in self._connectors
        )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> MultiKVConnectorMetadata:
        metadata = MultiKVConnectorMetadata(
            metadata=tuple(
                c.build_connector_meta(scheduler_output) for c in self._connectors
            )
        )
        if self._extra_async_saves:
            metadata.extra_async_saves = self._extra_async_saves
            self._extra_async_saves = {}
        if self._range_load and self._async_load_connectors_to_send:
            metadata.pending_async_loads = self._async_load_connectors_to_send
            self._async_load_connectors_to_send = {}
        return metadata

    def update_connector_output(self, connector_output: KVConnectorOutput):
        if self._early_gpu_release_reqs and connector_output.finished_sending:
            self._early_gpu_release_reqs.difference_update(
                connector_output.finished_sending
            )
        multi_connector_worker_meta: MultiKVConnectorWorkerMetadata | None = None
        if connector_output.kv_connector_worker_meta is not None:
            assert isinstance(
                connector_output.kv_connector_worker_meta,
                MultiKVConnectorWorkerMetadata,
            )
            multi_connector_worker_meta = connector_output.kv_connector_worker_meta

        try:
            for i, c in enumerate(self._connectors):
                if multi_connector_worker_meta is not None:
                    # set the connector-specific worker metadata
                    connector_output.kv_connector_worker_meta = (
                        multi_connector_worker_meta.metadata[i]
                    )
                c.update_connector_output(connector_output)
        finally:
            # restore kv_connector_worker_meta
            connector_output.kv_connector_worker_meta = multi_connector_worker_meta

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        """Collect every sub-connector's handshake metadata, so that the
        scheduler side can give each one only its own."""
        metadata = tuple(c.get_handshake_metadata() for c in self._connectors)
        if all(m is None for m in metadata):
            return None
        return MultiKVConnectorHandshakeMetadata(metadata=metadata)

    def _sub_connector_handshake_metadata(
        self, metadata: dict[_K, KVConnectorHandshakeMetadata], index: int
    ) -> dict[_K, KVConnectorHandshakeMetadata]:
        """Return the entries of `metadata` that sub-connector `index` reported.

        If a subclass overrides `get_handshake_metadata` to report a single
        sub-connector's metadata (e.g. Dynamo's `PdConnector`), every
        sub-connector receives `metadata` unchanged.
        """
        selected: dict[_K, KVConnectorHandshakeMetadata] = {}
        for key, multi_metadata in metadata.items():
            if not isinstance(multi_metadata, MultiKVConnectorHandshakeMetadata):
                return metadata
            if (sub_metadata := multi_metadata.metadata[index]) is not None:
                selected[key] = sub_metadata
        return selected

    def set_xfer_handshake_metadata(
        self, metadata: dict[int, KVConnectorHandshakeMetadata]
    ) -> None:
        for i, c in enumerate(self._connectors):
            c.set_xfer_handshake_metadata(
                self._sub_connector_handshake_metadata(metadata, i)
            )

    def set_xfer_handshake_metadata_pp_aware(
        self, metadata: dict[tuple[int, int], KVConnectorHandshakeMetadata]
    ) -> None:
        for i, c in enumerate(self._connectors):
            c.set_xfer_handshake_metadata_pp_aware(
                self._sub_connector_handshake_metadata(metadata, i)
            )

    def _aggregate_request_finished(
        self,
        request: "Request",
        per_connector_fn: Callable[
            [KVConnectorBase_V1], tuple[bool, dict[str, Any] | None]
        ],
        *,
        connectors: Sequence[KVConnectorBase_V1] | None = None,
        early_release_peer: KVConnectorBase_V1 | None = None,
    ) -> tuple[bool, dict[str, Any] | None]:
        async_saves = 0
        async_children: list[KVConnectorBase_V1] = []
        kv_txfer_params = None
        for c in connectors or self._connectors:
            async_save, txfer_params = per_connector_fn(c)
            if async_save:
                async_saves += 1
                async_children.append(c)
            if txfer_params is not None:
                if kv_txfer_params is not None:
                    clashes = set(kv_txfer_params) & set(txfer_params)
                    if clashes:
                        raise RuntimeError(
                            "Key clash in kv_transfer_params from multiple "
                            f"connectors: {clashes}"
                        )
                    kv_txfer_params.update(txfer_params)
                else:
                    kv_txfer_params = txfer_params
        if async_saves > 1:
            self._extra_async_saves[request.request_id] = async_saves - 1
        if async_children and all(
            c is early_release_peer or c.can_release_kv_blocks_early(request.request_id)
            for c in async_children
        ):
            self._early_gpu_release_reqs.add(request.request_id)
        else:
            self._early_gpu_release_reqs.discard(request.request_id)

        self._requests_to_connector.pop(request.request_id, None)
        self._load_plans.pop(request.request_id, None)
        self._async_load_connectors_to_send.pop(request.request_id, None)

        return async_saves > 0, kv_txfer_params

    def can_release_kv_blocks_early(self, request_id: str) -> bool:
        return request_id in self._early_gpu_release_reqs

    def _finish_with_optional_dram_export(
        self,
        request: "Request",
        grouped_block_ids: tuple[list[int], ...],
        *,
        single_group_api: bool,
    ) -> tuple[bool, dict[str, Any] | None]:
        provider = self._dram_export_provider
        nixl_peer = self._dram_export_nixl_peer
        ddr_grouped = (
            provider.prepare_dram_export_blocks(request, grouped_block_ids)
            if provider is not None and nixl_peer is not None
            else None
        )
        lease_adopted = False
        try:

            def _invoke(
                c: KVConnectorBase_V1,
            ) -> tuple[bool, dict[str, Any] | None]:
                nonlocal lease_adopted
                if c is nixl_peer:
                    if ddr_grouped is not None:
                        res = (
                            c.request_finished(request, ddr_grouped[0])
                            if single_group_api
                            else cast(SupportsHMA, c).request_finished_all_groups(
                                request, ddr_grouped
                            )
                        )
                        if res[0]:
                            lease_adopted = True
                            if (
                                isinstance(res[1], dict)
                                and "remote_num_tokens" in res[1]
                            ):
                                from .layerwise_offload.scheduler import (
                                    compute_confirmed_kv_frontier,
                                )

                                res = (
                                    res[0],
                                    {
                                        **res[1],
                                        "remote_num_tokens": (
                                            compute_confirmed_kv_frontier(request)
                                        ),
                                    },
                                )
                        elif provider is not None:
                            provider.release_dram_export_lease(request.request_id)
                        return res
                    params = request.kv_transfer_params
                    if params and (
                        params.get("do_remote_prefill")
                        or (
                            params.get("do_remote_decode")
                            and params.get("remote_block_ids")
                        )
                    ):
                        return False, None
                if single_group_api:
                    return c.request_finished(request, grouped_block_ids[0])
                return cast(SupportsHMA, c).request_finished_all_groups(
                    request, grouped_block_ids
                )

            ordered = (
                [*(c for c in self._connectors if c is not provider), provider]
                if provider is not None and nixl_peer is not None
                else None
            )
            out = self._aggregate_request_finished(
                request,
                _invoke,
                connectors=ordered,
                early_release_peer=nixl_peer if ddr_grouped is not None else None,
            )
            if nixl_peer is not None and not lease_adopted:
                self._early_gpu_release_reqs.discard(request.request_id)
            return out
        finally:
            if ddr_grouped is not None and not lease_adopted and provider is not None:
                provider.release_dram_export_lease(request.request_id)

    def request_finished(
        self,
        request: "Request",
        blocks: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        return self._finish_with_optional_dram_export(
            request, (blocks,), single_group_api=True
        )

    def register_finished_partial_tail(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        accepted = [
            c.register_finished_partial_tail(request, block_ids, partial_tail_offloads)
            for c in self._connectors
        ]
        return any(accepted)

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        if not self._all_support_hma:
            assert len(block_ids) == 1, (
                "HMA with multiple kv_cache_groups requires all "
                "sub-connectors to support HMA"
            )
            return self.request_finished(request, block_ids[0])

        return self._finish_with_optional_dram_export(
            request, block_ids, single_group_api=False
        )

    def take_events(self) -> Iterable["KVCacheEvent"]:
        for c in self._connectors:
            yield from c.take_events()

    def has_pending_block_frees(self) -> bool:
        return any(c.has_pending_block_frees() for c in self._connectors)

    def has_pending_push_work(self) -> bool:
        return any(c.has_pending_push_work() for c in self._connectors)

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: "VllmConfig") -> str | None:
        """Get the required KV cache layout for this connector.

        Args:
            vllm_config (VllmConfig): the vllm config.

        Returns:
            str: the required KV cache layout. e.g. HND, or NHD.
            None if the connector does not require a specific layout.

        """
        assert vllm_config.kv_transfer_config is not None
        layouts: set[str] = set()
        for connector_cls, temp_config in cls._get_connector_classes_and_configs(
            vllm_config
        ):
            required_kvcache_layout = connector_cls.get_required_kvcache_layout(
                temp_config
            )
            if required_kvcache_layout is not None:
                layouts.add(required_kvcache_layout)

        if len(layouts) > 1:
            raise ValueError(
                f"KV cache layout mismatch: "
                f"found {len(layouts)} different layouts "
                f"({', '.join(layouts)})."
                f"All connectors must use the same layout."
            )
        return next(iter(layouts), None)

    @classmethod
    def get_kv_cache_config_builder_cls(cls, vllm_config: "VllmConfig") -> str | None:
        assert vllm_config.kv_transfer_config is not None
        builders: set[str] = set()
        for connector_cls, temp_config in cls._get_connector_classes_and_configs(
            vllm_config
        ):
            builder_cls = connector_cls.get_kv_cache_config_builder_cls(temp_config)
            if builder_cls is not None:
                builders.add(builder_cls)
        if len(builders) > 1:
            raise ValueError(
                "Conflicting KVCacheConfigBuilder classes in MultiConnector: "
                f"{sorted(builders)}"
            )
        return next(iter(builders), None)

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        if data is None:
            return MultiKVConnectorStats()

        # data is a dict mapping connector name to their stats data.
        # The stats data can be either:
        # 1. Already-instantiated KVConnectorStats objects (same process)
        # 2. Serialized dicts (cross-process after serialization)
        # We need to reconstruct proper KVConnectorStats objects from dicts
        reconstructed_data = {}
        for connector_name, stats_value in data.items():
            # If already a KVConnectorStats object, use it directly
            if isinstance(stats_value, KVConnectorStats):
                reconstructed_data[connector_name] = stats_value
                continue

            # Otherwise, reconstruct from serialized dict
            # Get the connector class to reconstruct its stats
            connector_cls = KVConnectorFactory.get_connector_class_by_name(
                connector_name
            )

            # Use the connector's build_kv_connector_stats to reconstruct
            if reconstructed_stats := connector_cls.build_kv_connector_stats(
                data=stats_value
            ):
                reconstructed_data[connector_name] = reconstructed_stats

        return MultiKVConnectorStats(data=reconstructed_data)

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        # Group connector stats by connector type.
        stats_by_connector: MultiKVConnectorStats | None = None
        for c in self._connectors:
            stats = c.get_kv_connector_stats()
            if stats is None:
                continue
            if stats_by_connector is None:
                # Lazy init to allow optional return value.
                stats_by_connector = MultiKVConnectorStats()
            connector_id = c.__class__.__name__
            if connector_id in stats_by_connector.data:
                stats_by_connector[connector_id] = stats_by_connector[
                    connector_id
                ].aggregate(stats)
            else:
                stats_by_connector[connector_id] = stats
        return stats_by_connector

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: "VllmConfig",
        metric_types: dict[type["PromMetric"], type["PromMetricT"]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        prom_metrics: dict[str, KVConnectorPromMetrics] = {}
        seen_classes: set[type] = set()
        for connector_cls, temp_config in cls._get_connector_classes_and_configs(
            vllm_config
        ):
            if connector_cls in seen_classes:
                continue
            seen_classes.add(connector_cls)
            connector_prom = connector_cls.build_prom_metrics(
                temp_config, metric_types, labelnames, per_engine_labelvalues
            )
            if connector_prom is not None:
                prom_metrics[connector_cls.__name__] = connector_prom
        return MultiKVConnectorPromMetrics(
            vllm_config,
            metric_types,
            labelnames,
            per_engine_labelvalues,
            prom_metrics,
        )

    def reset_cache(self) -> bool:
        results = [c.reset_cache() is not False for c in self._connectors]
        return all(results)
