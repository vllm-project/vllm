# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Provider SPI for framework-visible device identity."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from vllm.plugins.kpaffinity.core.errors import DeviceMappingError
from vllm.plugins.kpaffinity.core.models import (
    DeviceContext,
    DeviceMapping,
    ProbeResult,
)
from vllm.plugins.kpaffinity.topology.analyzer import normalize_bdf


class MappingBatch:
    """Collect one ordered, validated, duplicate-free BDF mapping per device."""

    def __init__(self) -> None:
        self._mappings: list[DeviceMapping] = []
        self._seen_bdfs: set[str] = set()

    def add(
        self,
        context: DeviceContext,
        raw_bdf: str,
        *,
        source: str,
        physical_device_id: Any = None,
        evidence: tuple[str, ...] = (),
    ) -> None:
        try:
            bdf = normalize_bdf(raw_bdf)
        except (TypeError, ValueError) as exc:
            raise DeviceMappingError(
                f"invalid BDF for logical device {context.logical_device_id}: "
                f"{raw_bdf!r}",
                code="BDF_INVALID",
            ) from exc
        if bdf in self._seen_bdfs:
            raise DeviceMappingError(
                f"BDF {bdf} is mapped more than once",
                code="DEVICE_MAPPING_CONFLICT",
            )
        self._seen_bdfs.add(bdf)
        self._mappings.append(
            DeviceMapping(
                logical_device_id=context.logical_device_id,
                pci_bdf=bdf,
                source=source,
                physical_device_id=physical_device_id,
                evidence=evidence,
            )
        )

    def finish(self) -> tuple[DeviceMapping, ...]:
        return tuple(self._mappings)


class DeviceMapper(Protocol):
    """Map framework logical devices to verified PCI functions."""

    name: str
    supports_shared_bdf: bool

    def probe(self, contexts: Sequence[DeviceContext]) -> ProbeResult:
        """Report capability without modifying system state."""

    def map_all(self, contexts: Sequence[DeviceContext]) -> Sequence[DeviceMapping]:
        """Return one mapping per context, in exactly the input order."""


class CachedDeviceMapper:
    """Reuse the complete mapping produced by a successful capability probe."""

    name: str
    supports_shared_bdf: bool

    def __init__(self) -> None:
        self._probe_cache = None

    def probe(self, contexts: Sequence[DeviceContext]) -> ProbeResult:
        ordered_contexts = tuple(contexts)
        cached = self._probe_cache
        if cached is not None and cached[0] == ordered_contexts:
            return ProbeResult(provider=self.name, supported=True)
        try:
            mappings = self._map_all(ordered_contexts)
        except DeviceMappingError as exc:
            self._probe_cache = None
            return ProbeResult(provider=self.name, supported=False, reason=str(exc))
        self._probe_cache = (ordered_contexts, mappings)
        return ProbeResult(provider=self.name, supported=True)

    def map_all(self, contexts: Sequence[DeviceContext]) -> tuple[DeviceMapping, ...]:
        ordered_contexts = tuple(contexts)
        cached = self._probe_cache
        self._probe_cache = None
        if cached is not None and cached[0] == ordered_contexts:
            return cached[1]
        return self._map_all(ordered_contexts)
