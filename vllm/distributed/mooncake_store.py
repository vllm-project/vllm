# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared configuration and setup for EC and KV Mooncake Store clients."""

import json
import os
from dataclasses import dataclass
from typing import Any, Literal, Self

import regex as re

DEFAULT_GLOBAL_SEGMENT_SIZE = 4 * 1024 * 1024 * 1024  # 4 GiB
DEFAULT_LOCAL_BUFFER_SIZE = 4 * 1024 * 1024 * 1024  # 4 GiB
DEFAULT_DISK_STAGING_BUFFER_SIZE = 1280 * 1024 * 1024  # 1.25 GiB
DEFAULT_TENANT_ID = "default"


MooncakeMode = Literal["embedded", "standalone-store"]


@dataclass(slots=True)
class MooncakeStoreConfig:
    """Configuration for MooncakeDistributedStore.

    `mode` selects the topology: `embedded` (each rank contributes
    `global_segment_size` in-process) or `standalone-store` (rank
    contributes 0; an external `mooncake_client` process owns the pool
    and the SSD tier).
    """

    metadata_server: str
    master_server_address: str
    protocol: str
    device_name: str
    mode: MooncakeMode = "embedded"
    global_segment_size: int = DEFAULT_GLOBAL_SEGMENT_SIZE
    local_buffer_size: int = DEFAULT_LOCAL_BUFFER_SIZE
    disk_staging_buffer_size: int = DEFAULT_DISK_STAGING_BUFFER_SIZE
    enable_offload: bool = False
    tenant_id: str = DEFAULT_TENANT_ID
    # ``device_name`` of each physical GPU's store client, indexed by
    # physical GPU ID. Replaces ``device_name`` when set.
    device_name_per_gpu: list[str] | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("embedded", "standalone-store"):
            raise ValueError(f"unknown Mooncake mode: {self.mode!r}")
        names = self.device_name_per_gpu
        if names is not None:
            if self.device_name:
                raise ValueError("set device_name or device_name_per_gpu, not both")
            if not (
                isinstance(names, list)
                and names
                and all(isinstance(name, str) and name.strip() for name in names)
            ):
                raise ValueError(
                    "device_name_per_gpu must be a non-empty list of device names"
                )
        if self.local_buffer_size <= 0:
            raise ValueError("local_buffer_size must be > 0")
        if self.disk_staging_buffer_size <= 0:
            raise ValueError("disk_staging_buffer_size must be > 0")
        if self.mode == "embedded" and self.global_segment_size == 0:
            raise ValueError("embedded mode requires global_segment_size > 0")
        if self.mode == "standalone-store" and self.global_segment_size != 0:
            raise ValueError("standalone-store mode requires global_segment_size == 0")

    @classmethod
    def from_file(cls, file_path: str) -> Self:
        with open(file_path) as file:
            config = json.load(file)
        raw_staging_size = config.get("disk_staging_buffer_size")
        if raw_staging_size is None:
            env_staging_size = os.getenv("MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES")
            raw_staging_size = (
                env_staging_size.strip()
                if env_staging_size and env_staging_size.strip()
                else DEFAULT_DISK_STAGING_BUFFER_SIZE
            )
        return cls(
            metadata_server=config.get("metadata_server", ""),
            master_server_address=os.getenv(
                "MOONCAKE_MASTER", config.get("master_server_address", "")
            ),
            protocol=config.get("protocol", "rdma"),
            device_name=config.get("device_name", ""),
            mode=config.get("mode", "embedded"),
            global_segment_size=_parse_size(
                os.getenv(
                    "MOONCAKE_GLOBAL_SEGMENT_SIZE",
                    config.get("global_segment_size", DEFAULT_GLOBAL_SEGMENT_SIZE),
                )
            ),
            local_buffer_size=_parse_size(
                config.get("local_buffer_size", DEFAULT_LOCAL_BUFFER_SIZE)
            ),
            disk_staging_buffer_size=_parse_size(raw_staging_size),
            enable_offload=bool(config.get("enable_offload", False)),
            tenant_id=_normalize_tenant_id(config.get("tenant_id", DEFAULT_TENANT_ID)),
            device_name_per_gpu=config.get("device_name_per_gpu"),
        )

    @classmethod
    def load_from_config(cls) -> Self:
        config_path = os.getenv("MOONCAKE_CONFIG_PATH")
        if not config_path:
            raise ValueError(
                "The environment variable 'MOONCAKE_CONFIG_PATH' is not set."
            )
        return cls.from_file(config_path)


def _normalize_tenant_id(value: Any) -> str:
    if value is None:
        return DEFAULT_TENANT_ID
    if not isinstance(value, str):
        raise TypeError(
            f"tenant_id must be a string or null, got {type(value).__name__}: {value!r}"
        )
    tenant_id = value.strip()
    return tenant_id if tenant_id else DEFAULT_TENANT_ID


def _parse_size(value: Any) -> int:
    """Parse storage size strings with units: GB, MB, KB, B."""
    if isinstance(value, int):
        return value
    if not isinstance(value, str):
        try:
            return int(value)
        except (TypeError, ValueError) as e:
            raise TypeError(f"Unsupported type for size: {type(value)}") from e

    cleaned = value.strip().lower()
    if not cleaned:
        raise ValueError("Size cannot be empty.")

    unit_multipliers = {
        "gb": 1024**3,
        "mb": 1024**2,
        "kb": 1024,
        "b": 1,
    }
    match = re.match(r"^\s*([\d.]+)\s*(gb|mb|kb|b)?\s*$", cleaned)
    if not match:
        raise ValueError(f"Invalid format: '{value}'")

    number_str = match.group(1)
    unit = match.group(2) or "b"
    multiplier = unit_multipliers[unit]

    try:
        numeric_value = float(number_str)
    except ValueError as exc:
        raise ValueError(f"Invalid numeric value '{number_str}' in: '{value}'") from exc
    return int(numeric_value * multiplier)


def _device_name_for_current_gpu(config: MooncakeStoreConfig) -> str:
    if config.device_name_per_gpu is None:
        return config.device_name
    import torch

    from vllm.platforms import current_platform

    gpu = current_platform.visible_device_id_to_physical_device_id(
        torch.accelerator.current_device_index()
    )
    if gpu >= len(config.device_name_per_gpu):
        raise ValueError(f"device_name_per_gpu has no entry for physical GPU {gpu}")
    return config.device_name_per_gpu[gpu]


def setup_mooncake_store(
    store: Any,
    config: MooncakeStoreConfig,
    local_hostname: str,
    engine: Any | None = None,
) -> None:
    """Initialize a native Store, preserving explicit tenant configuration.

    `engine` is an existing Mooncake `TransferEngine` (the object returned
    by `TransferEngine.get_engine()`). When it is set, the store client uses
    that engine instead of creating its own.

    Args:
        store: Native `MooncakeDistributedStore`.
        config: Store topology and connection settings.
        local_hostname: Hostname, or `host:port`, advertised for this client.
        engine: Inner TransferEngine to reuse. `None` creates one inside setup.

    Raises:
        RuntimeError: Store setup failed, or this Mooncake build cannot reuse
            an existing TransferEngine.

    """
    setup_kwargs: dict[str, Any] = {}
    if config.tenant_id != DEFAULT_TENANT_ID:
        setup_kwargs["tenant_id"] = config.tenant_id
    if engine is not None:
        setup_kwargs["engine"] = engine
    rdma_devices = "" if engine is not None else _device_name_for_current_gpu(config)
    try:
        ret = store.setup(
            local_hostname,
            config.metadata_server,
            config.global_segment_size,
            config.local_buffer_size,
            config.protocol,
            rdma_devices,
            config.master_server_address,
            **setup_kwargs,
        )
    except TypeError as exc:
        if engine is None:
            raise
        raise RuntimeError(
            "Reusing an existing TransferEngine requires a mooncake-transfer-engine "
            "build whose MooncakeDistributedStore.setup accepts engine=."
        ) from exc
    if ret != 0:
        raise RuntimeError("Initialize MooncakeDistributedStore failed.")
