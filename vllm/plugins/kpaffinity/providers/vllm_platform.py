# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM platform adapter for logical-device to PCI-BDF mapping."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from vllm.plugins.kpaffinity.core.errors import DeviceMappingError
from vllm.plugins.kpaffinity.core.models import DeviceContext, DeviceMapping
from vllm.plugins.kpaffinity.providers.base import (
    CachedDeviceMapper,
    MappingBatch,
)


class VllmPlatformProvider(CachedDeviceMapper):
    """Use vLLM's platform identity APIs without importing vLLM in core code.

    vLLM 0.23 platforms expose ``get_all_gpu_pci_bus_ids`` for physical GPU
    indices and ``device_id_to_physical_device_id`` for visible-device
    translation. A platform that does not implement either contract is not
    silently mapped by logical index.
    """

    name = "vllm-platform-pci"
    supports_shared_bdf = False

    def __init__(self, platform: Any) -> None:
        super().__init__()
        self.platform = platform

    def _map_all(
        self, contexts: tuple[DeviceContext, ...]
    ) -> tuple[DeviceMapping, ...]:
        bus_ids = self._bus_ids()
        batch = MappingBatch()
        for context in contexts:
            physical_id = self._physical_id(context)
            try:
                raw_bdf = bus_ids[physical_id]
            except (KeyError, TypeError) as exc:
                raise DeviceMappingError(
                    f"vLLM platform has no PCI BDF for physical device {physical_id}",
                    code="DEVICE_MAPPING_MISSING",
                ) from exc
            batch.add(
                context,
                raw_bdf,
                source=self.name,
                physical_device_id=physical_id,
                evidence=(
                    "platform.get_all_gpu_pci_bus_ids",
                    f"physical_device_id={physical_id}",
                ),
            )
        return batch.finish()

    def _bus_ids(self) -> Mapping[int, str]:
        method = getattr(self.platform, "get_all_gpu_pci_bus_ids", None)
        if not callable(method):
            raise DeviceMappingError(
                "vLLM platform does not expose get_all_gpu_pci_bus_ids",
                code="PROVIDER_UNAVAILABLE",
            )
        try:
            bus_ids = method()
        except (NotImplementedError, RuntimeError, OSError) as exc:
            raise DeviceMappingError(
                f"vLLM platform PCI BDF query failed: {exc}",
                code="PROVIDER_UNAVAILABLE",
            ) from exc
        if not isinstance(bus_ids, Mapping) or not bus_ids:
            raise DeviceMappingError(
                "vLLM platform returned no PCI BDF mapping",
                code="DEVICE_MAPPING_MISSING",
            )
        return bus_ids

    def _physical_id(self, context: DeviceContext) -> int:
        method = getattr(self.platform, "device_id_to_physical_device_id", None)
        if not callable(method):
            raise DeviceMappingError(
                "vLLM platform does not expose visible-to-physical device mapping",
                code="PROVIDER_UNAVAILABLE",
            )
        try:
            physical_id = method(context.logical_device_id)
        except (IndexError, TypeError, ValueError, RuntimeError) as exc:
            raise DeviceMappingError(
                f"vLLM platform could not map logical device "
                f"{context.logical_device_id} to a physical device: {exc}",
                code="DEVICE_MAPPING_UNAVAILABLE",
            ) from exc
        if not isinstance(physical_id, int) or physical_id < 0:
            raise DeviceMappingError(
                f"vLLM platform returned invalid physical device ID {physical_id!r}",
                code="DEVICE_MAPPING_INVALID",
            )
        return physical_id
