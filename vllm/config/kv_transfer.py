# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import enum
import math
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

from vllm.config.utils import CompileFactors, config

KVProducer = Literal["kv_producer", "kv_both"]
KVConsumer = Literal["kv_consumer", "kv_both"]
KVRole = Literal[KVProducer, KVConsumer]


def _hisparse_extra_config(
    kv_transfer_config: "KVTransferConfig | None",
) -> dict[str, Any] | None:
    if kv_transfer_config is None:
        return None
    if kv_transfer_config.kv_connector == "HiSparseConnector":
        return kv_transfer_config.kv_connector_extra_config
    if kv_transfer_config.kv_connector != "MultiConnector":
        return None

    connectors = kv_transfer_config.kv_connector_extra_config.get("connectors", [])
    entries = [
        connector.get("kv_connector_extra_config", {})
        for connector in connectors
        if connector.get("kv_connector") == "HiSparseConnector"
    ]
    if len(entries) > 1:
        raise ValueError("Only one HiSparseConnector may be configured")
    return entries[0] if entries else None


def hisparse_host_pool_gib(
    kv_transfer_config: "KVTransferConfig | None",
) -> float | None:
    """Return the host KV budget in GiB for one replica or the DP group."""
    extra = _hisparse_extra_config(kv_transfer_config)
    if extra is None:
        return None

    key = "host_pool_gib"
    if "dp_shared_host_pool_gib" in extra:
        if key in extra:
            raise ValueError(
                "Set only one of host_pool_gib and dp_shared_host_pool_gib"
            )
        assert kv_transfer_config is not None
        if not kv_transfer_config.uses_dp_shared_host_pool():
            raise ValueError(
                "dp_shared_host_pool_gib requires a standalone HiSparseConnector"
            )
        key = "dp_shared_host_pool_gib"
    if key not in extra:
        raise ValueError(
            "HiSparseConnector requires host_pool_gib or dp_shared_host_pool_gib"
        )
    value = extra[key]
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"HiSparseConnector {key} must be a number")
    try:
        size = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"HiSparseConnector {key} must be a finite number") from exc
    if not math.isfinite(size) or size <= 0:
        raise ValueError(f"HiSparseConnector {key} must be finite and positive")
    return size


class KVCacheAccess(enum.IntFlag):
    """How a KV connector accesses the device KV cache, as flags of what it
    requires from the allocation; MultiConnector combines its children's."""

    IN_PROCESS = 0
    """In-process only (torch ops, copy kernels): any allocation works."""

    REGISTERS = enum.auto()
    """Registers it with UCX or RDMA: one physical allocation per segment."""

    EXPORTS_FD = enum.auto()
    """Another process imports it through POSIX file descriptors, or FABRIC
    handles alongside `EXPORTS_FABRIC`: the extensible KV cache, exportable,
    with one physical allocation per segment."""

    EXPORTS_FABRIC = enum.auto()
    """Another process on the host imports it through FABRIC handles (UCX
    cuda_ipc): one physical allocation per segment, and an IMEX channel."""

    LEGACY_IPC = enum.auto()
    """Shares it through legacy CUDA IPC: the extensible KV cache is unsupported."""

    def needs_single_chunk(self) -> bool:
        """Whether each segment must be backed by one physical allocation."""
        exports = KVCacheAccess.EXPORTS_FD | KVCacheAccess.EXPORTS_FABRIC
        return bool(self & (KVCacheAccess.REGISTERS | exports))


def kv_buffer_device_default_factory() -> str:
    from vllm.platforms import current_platform

    return current_platform.device_type


@dataclass(frozen=True, slots=True)
class HiSparseHostPoolSession:
    """Original node-local DP coordinates, before independent ranks become DP=1."""

    directory: str
    dp_rank: int
    dp_size: int

    def __post_init__(self) -> None:
        if (
            not self.directory
            or self.dp_size < 2
            or not 0 <= self.dp_rank < self.dp_size
        ):
            raise ValueError("Invalid HiSparse DP host pool session")


@config
class KVTransferConfig:
    """Configuration for distributed KV cache transfer."""

    kv_connector: str | None = None
    """The KV connector for vLLM to transmit KV caches between vLLM instances.
    """

    engine_id: str | None = None
    """The engine id for KV transfers."""

    kv_buffer_device: str = field(default_factory=kv_buffer_device_default_factory)
    """The device used by kv connector to buffer the KV cache. Choices are
    'cuda', 'cpu' and 'xpu'."""

    kv_role: KVRole | None = None
    """Whether this vLLM instance produces, consumes KV cache, or both. Choices
    are 'kv_producer', 'kv_consumer', and 'kv_both'. With MultiConnector, the
    roles of its connectors decide this instead."""

    kv_port: int = 14579
    """The KV connector port, used to build distributed connection."""

    kv_connector_extra_config: dict[str, Any] = field(default_factory=dict)
    """any extra config that the connector may need."""

    kv_connector_module_path: str | None = None
    """The Python module path to dynamically load the KV connector from.
    Only supported in V1."""

    enable_permute_local_kv: bool = False
    """Experiment feature flag to enable HND to NHD KV Transfer"""

    kv_load_failure_policy: Literal["recompute", "fail"] = "fail"
    """Policy for handling KV cache load failures.
    'recompute': reschedule the request to recompute failed blocks
    'fail': immediately fail the request with an error finish reason (default)"""

    enable_kv_checksum: bool = False
    """Checksum transferred KV blocks on the producer and verify them on the
    consumer once loaded. Must be set on both sides; applies to requests with
    do_remote_decode (producer) or do_remote_prefill (consumer) set."""

    def compile_factors(self) -> CompileFactors:
        """This config does not affect the compiled graph.

        If a field starts affecting it, return
        `get_compile_factors(self, ignored_factors)` with every other field in
        `ignored_factors`.
        """
        return {}

    def __post_init__(self) -> None:
        # EngineCore binds this process-local state after config validation.
        # Keep it out of dataclass fields and user-facing config dumps.
        self._hisparse_host_pool_session: HiSparseHostPoolSession | None = None
        if self.engine_id is None:
            self.engine_id = str(uuid.uuid4())

        if self.kv_role is not None and self.kv_role not in get_args(KVRole):
            raise ValueError(
                f"Unsupported kv_role: {self.kv_role}. "
                f"Supported roles are {get_args(KVRole)}"
            )

        if self.kv_connector is not None and self.kv_role is None:
            raise ValueError(
                "Please specify kv_role when kv_connector "
                f"is set, supported roles are {get_args(KVRole)}"
            )

    @property
    def is_kv_transfer_instance(self) -> bool:
        return self.kv_connector is not None and self.kv_role in get_args(KVRole)

    @property
    def is_kv_producer(self) -> bool:
        return any(role in get_args(KVProducer) for role in self._connector_roles())

    @property
    def is_kv_consumer(self) -> bool:
        return any(role in get_args(KVConsumer) for role in self._connector_roles())

    def _connector_roles(self) -> list[str | None]:
        """The kv_role of each connector. MultiConnector does not pass its own
        kv_role to its connectors, so only theirs count."""
        if self.kv_connector is None:
            return []
        if self.kv_connector == "MultiConnector":
            return [
                child.get("kv_role")
                for child in self.kv_connector_extra_config.get("connectors", [])
            ]
        return [self.kv_role]

    def get_from_extra_config(self, key, default) -> Any:
        return self.kv_connector_extra_config.get(key, default)

    def uses_custom_mem_pool(self) -> bool:
        """Whether a connector allocates the KV cache from its own memory pool
        (custom_mem_pool), directly or in MultiConnector."""
        configs = [self.kv_connector_extra_config]
        if self.kv_connector == "MultiConnector":
            configs += [
                child.get("kv_connector_extra_config", {})
                for child in self.kv_connector_extra_config.get("connectors", [])
            ]
        return any(config.get("custom_mem_pool") for config in configs)

    def set_hisparse_host_pool_session(
        self, directory: str, dp_rank: int, dp_size: int
    ) -> None:
        """Save the original DP coordinates before independent ranks become DP=1."""
        self._hisparse_host_pool_session = HiSparseHostPoolSession(
            directory, dp_rank, dp_size
        )

    def uses_dp_shared_host_pool(self) -> bool:
        """Whether the standalone HiSparse connector shares capacity across DP."""
        return (
            self.kv_connector == "HiSparseConnector"
            and "dp_shared_host_pool_gib" in self.kv_connector_extra_config
        )

    def _connector_children(self) -> list[dict[str, Any]]:
        if self.kv_connector == "MultiConnector":
            return self.kv_connector_extra_config.get("connectors", [])
        return [{"kv_connector": self.kv_connector}]

    def connector_names(self) -> list[str]:
        """The `kv_connector` of each configured connector, with a
        MultiConnector's children in its place."""
        return [
            name
            for child in self._connector_children()
            if (name := child.get("kv_connector")) is not None
        ]

    def kv_cache_access(self) -> KVCacheAccess:
        """How the configured connectors reach the device KV cache, directly or
        in MultiConnector. Imports the connector class to ask it, through
        `KVConnectorBase_V1.kv_cache_access`."""
        if self.kv_connector is None:
            return KVCacheAccess.IN_PROCESS
        from vllm.distributed.kv_transfer.kv_connector.factory import (
            KVConnectorFactory,
        )

        return KVConnectorFactory.kv_cache_access(self)

    def registers_kv_cache_memory(self) -> bool:
        """Whether a connector registers the device KV cache with UCX or RDMA,
        or another process imports it, directly or in MultiConnector: each
        segment must then be backed by one physical allocation."""
        return self.kv_cache_access().needs_single_chunk()

    def has_connector(self, connector_name: str) -> bool:
        """Whether `connector_name` is configured, directly or in MultiConnector."""
        nixl_pull_names = ("NixlConnector", "NixlPullConnector")
        connector_names = (
            nixl_pull_names if connector_name in nixl_pull_names else (connector_name,)
        )
        if self.kv_connector in connector_names:
            return True
        return self.kv_connector == "MultiConnector" and any(
            child.get("kv_connector") in connector_names
            for child in self.kv_connector_extra_config.get("connectors", [])
        )
