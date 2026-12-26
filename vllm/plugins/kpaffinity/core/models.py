# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stable, framework-neutral models used by providers and adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from vllm.plugins.kpaffinity.topology.models import AffinityResult


class NativeStatus(StrEnum):
    """Classification of a framework-native NUMA query."""

    VALID = "valid"
    FALLBACK_ALLOWED = "fallback_allowed"
    INVALID = "invalid"
    ERROR = "error"


@dataclass(frozen=True)
class NativeOutcome:
    """Immutable native-query result used by framework adapters."""

    status: NativeStatus
    nodes: tuple[int, ...] = ()
    failure_code: str | None = None
    original_error: Exception | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))


class BatchStatus(StrEnum):
    """Terminal status of one complete generic-affinity resolution."""

    COMMITTABLE = "committable"
    UNSUPPORTED_PROVIDER = "unsupported_provider"
    PROVIDER_PROBE_FAILED = "provider_probe_failed"
    MAPPING_FAILED = "mapping_failed"
    TOPOLOGY_FAILED = "topology_failed"
    CPUSET_FAILED = "cpuset_failed"


@dataclass(frozen=True)
class DeviceContext:
    """Identity and process context for one framework-visible device."""

    framework: str
    logical_device_id: int
    process_kind: str = "worker"
    local_rank: int | None = None
    dp_local_rank: int | None = None
    allowed_cpus: frozenset[int] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed_cpus", frozenset(self.allowed_cpus))


@dataclass(frozen=True)
class DeviceMapping:
    """A provider-proven mapping from one logical device to one PCI function."""

    logical_device_id: int
    pci_bdf: str
    source: str
    physical_device_id: str | int | None = None
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence", tuple(self.evidence))


@dataclass(frozen=True)
class ProbeResult:
    """Read-only provider capability probe result."""

    provider: str
    supported: bool
    reason: str | None = None


@dataclass(frozen=True)
class DeviceResolution:
    """The complete result for one input context."""

    context: DeviceContext
    mapping: DeviceMapping
    affinity: AffinityResult


@dataclass(frozen=True)
class BatchAffinityResult:
    """Ordered multi-device result with an explicit commit decision."""

    ordered_results: tuple[DeviceResolution, ...]
    expected_device_count: int
    visibility_fingerprint: str | None
    committable: bool
    status: BatchStatus = BatchStatus.COMMITTABLE
    failure_summary: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "ordered_results", tuple(self.ordered_results))
        object.__setattr__(self, "failure_summary", tuple(self.failure_summary))
