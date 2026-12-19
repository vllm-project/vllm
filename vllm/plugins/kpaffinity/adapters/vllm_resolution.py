# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve vLLM native or generic NUMA affinity candidates."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vllm.plugins.kpaffinity.adapters.vllm_devices import (
    build_vllm_device_contexts,
    create_vllm_provider_registry,
)
from vllm.plugins.kpaffinity.adapters.vllm_native import (
    classify_vllm_native_result,
)
from vllm.plugins.kpaffinity.core.errors import (
    AffinityDiscoveryError,
    NativeContractError,
)
from vllm.plugins.kpaffinity.core.models import BatchAffinityResult, NativeStatus
from vllm.plugins.kpaffinity.policy import GenericAffinityProvider
from vllm.plugins.kpaffinity.providers import ProviderRegistry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AutomaticAffinityResolution:
    """Complete NUMA result produced before vLLM configuration is changed."""

    nodes: tuple[int, ...]
    source: str
    visibility_fingerprint: str | None
    registry: Any | None
    requested_provider: str | None = None


def _nodes_from_generic_batch(batch: Any) -> list[int]:
    nodes: list[int] = []
    for resolution in batch.ordered_results:
        node = resolution.affinity.numa_node
        if node is None:
            raise AffinityDiscoveryError(
                "generic NUMA resolution produced a result without a node",
                code="NUMA_UNKNOWN",
            )
        nodes.append(node)
    return nodes


def check_vllm_generic_eligibility(
    numa_utils: Any,
    *,
    sysfs_root: Path | str = Path("/sys"),
) -> None:
    """Check framework execution prerequisites before candidate generation."""
    node_root = Path(sysfs_root) / "devices/system/node"
    nodes = tuple(path for path in node_root.glob("node[0-9]*") if path.is_dir())
    if len(nodes) < 2:
        raise AffinityDiscoveryError(
            "automatic NUMA binding requires more than one NUMA node",
            code="NUMA_NOT_AVAILABLE",
        )
    read_mempolicy = getattr(numa_utils, "_get_mempolicy", None)
    if not callable(read_mempolicy) or read_mempolicy() is None:
        raise AffinityDiscoveryError(
            "NUMA memory policy is unavailable in the current process",
            code="MEMPOLICY_UNAVAILABLE",
        )
    if shutil.which("numactl") is None:
        raise AffinityDiscoveryError(
            "numactl is not available on PATH",
            code="BIND_EXECUTOR_MISSING",
        )


def resolve_vllm_visibility_fingerprint(
    platform: Any,
    *,
    registry: ProviderRegistry | None = None,
    requested_provider: str | None = None,
    process_kind: str = "worker",
    local_rank: int | None = None,
    dp_local_rank: int | None = None,
    allowed_cpus: frozenset[int] | set[int] | None = None,
    include_topology: bool = False,
    sysfs_root: Path | str = Path("/sys"),
) -> str:
    """Capture the ordered visibility, optionally including Linux evidence."""
    # Mapping-only mode is useful for framework identity checks. Commit paths
    # request the full topology fingerprint through the same resolver.
    contexts = build_vllm_device_contexts(
        platform,
        process_kind=process_kind,
        local_rank=local_rank,
        dp_local_rank=dp_local_rank,
        allowed_cpus=allowed_cpus,
    )
    active_registry = registry or create_vllm_provider_registry(
        platform,
        requested_provider=requested_provider,
        sysfs_root=sysfs_root,
    )
    mapper = active_registry.select(contexts, requested=requested_provider)
    resolver = GenericAffinityProvider(
        mapper,
        sysfs_root=sysfs_root,
        allowed_cpus=allowed_cpus,
    )
    if not include_topology:
        _, fingerprint = resolver.mapping_snapshot(contexts)
        return fingerprint
    batch = resolver.resolve_all(contexts)
    if not batch.committable or batch.visibility_fingerprint is None:
        summary = "; ".join(batch.failure_summary) or "snapshot is not committable"
        raise AffinityDiscoveryError(
            f"cannot revalidate vLLM affinity snapshot: {summary}",
            code="SNAPSHOT_CHANGED",
        )
    return batch.visibility_fingerprint


def resolve_vllm_generic_affinity(
    platform: Any,
    *,
    sysfs_root: Path | str = Path("/sys"),
    allowed_cpus: frozenset[int] | set[int] | None = None,
    registry: ProviderRegistry | None = None,
    requested_provider: str | None = None,
    process_kind: str = "worker",
    local_rank: int | None = None,
    dp_local_rank: int | None = None,
) -> BatchAffinityResult:
    """Resolve every vLLM-visible device through BDF and Linux sysfs."""
    # Build contexts, select one complete Provider mapping, and run the shared
    # batch resolver. No framework configuration is mutated in this function.
    contexts = build_vllm_device_contexts(
        platform,
        process_kind=process_kind,
        local_rank=local_rank,
        dp_local_rank=dp_local_rank,
        allowed_cpus=allowed_cpus,
    )
    active_registry = registry or create_vllm_provider_registry(
        platform,
        requested_provider=requested_provider,
        sysfs_root=sysfs_root,
    )
    batch = GenericAffinityProvider(
        registry=active_registry,
        requested_provider=requested_provider,
        sysfs_root=sysfs_root,
        allowed_cpus=allowed_cpus,
    ).resolve_all(contexts)
    return batch


def resolve_generic_nodes(
    numa_utils: Any,
    platform: Any,
    registry: Any,
    *,
    requested_provider: str | None,
    process_kind: str,
    local_rank: int | None,
    dp_local_rank: int | None,
    sysfs_root: Path | str = Path("/sys"),
) -> AutomaticAffinityResolution:
    """Resolve a complete generic NUMA result through the provider pipeline."""
    check_vllm_generic_eligibility(numa_utils, sysfs_root=sysfs_root)

    # Resolve every visible device as one batch so a partial result cannot be used.
    batch = resolve_vllm_generic_affinity(
        platform,
        registry=registry,
        requested_provider=requested_provider,
        process_kind=process_kind,
        local_rank=local_rank,
        dp_local_rank=dp_local_rank,
        sysfs_root=sysfs_root,
    )
    if not batch.committable:
        summary = "; ".join(batch.failure_summary) or "incomplete topology result"
        raise AffinityDiscoveryError(
            f"generic vLLM affinity resolution is not committable: {summary}",
            code=batch.status.value.upper(),
        )
    if batch.visibility_fingerprint is None:
        raise AffinityDiscoveryError(
            "generic NUMA resolution did not produce a visibility fingerprint",
            code="VISIBILITY_UNAVAILABLE",
        )
    return AutomaticAffinityResolution(
        nodes=tuple(_nodes_from_generic_batch(batch)),
        source="generic",
        visibility_fingerprint=batch.visibility_fingerprint,
        registry=registry,
        requested_provider=requested_provider,
    )


def resolve_automatic_nodes(
    numa_utils: Any,
    platform: Any,
    *,
    force_generic: bool,
    requested_provider: str | None = None,
    process_kind: str = "worker",
    local_rank: int | None = None,
    dp_local_rank: int | None = None,
    sysfs_root: Path | str = Path("/sys"),
) -> AutomaticAffinityResolution:
    """Select native NUMA results or resolve a complete generic candidate."""
    if not force_generic:
        # Classify the native result before deciding whether fallback is legal.
        outcome = classify_vllm_native_result(numa_utils, platform)
        if outcome.status is NativeStatus.ERROR:
            assert outcome.original_error is not None
            raise outcome.original_error
        if outcome.status is NativeStatus.INVALID:
            raise NativeContractError(
                "vLLM native NUMA result violates its return contract: "
                + (outcome.failure_code or "NATIVE_RESULT_INVALID"),
                code=outcome.failure_code or "NATIVE_RESULT_INVALID",
            )
        if outcome.status is NativeStatus.VALID:
            return AutomaticAffinityResolution(
                nodes=tuple(outcome.nodes),
                source="native",
                visibility_fingerprint=None,
                registry=None,
                requested_provider=requested_provider,
            )
        logger.warning(
            "[kpaffinity] native NUMA result unavailable code=%s; "
            "trying generic Linux topology",
            outcome.failure_code,
        )

    # Native discovery was unavailable or explicitly bypassed; only now build
    # the provider registry and inspect device identity.
    registry = create_vllm_provider_registry(
        platform,
        requested_provider=requested_provider,
        sysfs_root=sysfs_root,
    )
    return resolve_generic_nodes(
        numa_utils,
        platform,
        registry,
        requested_provider=requested_provider,
        process_kind=process_kind,
        local_rank=local_rank,
        dp_local_rank=dp_local_rank,
        sysfs_root=sysfs_root,
    )


def revalidate_visibility(
    resolution: AutomaticAffinityResolution,
    platform: Any,
    *,
    process_kind: str,
    local_rank: int | None,
    dp_local_rank: int | None,
) -> None:
    """Ensure device identity and topology stayed stable before commit."""
    if resolution.visibility_fingerprint is None:
        return

    current = resolve_vllm_visibility_fingerprint(
        platform,
        registry=resolution.registry,
        requested_provider=resolution.requested_provider,
        process_kind=process_kind,
        local_rank=local_rank,
        dp_local_rank=dp_local_rank,
        include_topology=True,
    )
    if current != resolution.visibility_fingerprint:
        raise AffinityDiscoveryError(
            "vLLM device visibility changed between resolution and commit",
            code="VISIBILITY_CHANGED",
        )
