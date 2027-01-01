# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build vLLM-visible device contexts and identity providers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from vllm.plugins.kpaffinity.core.errors import AffinityDiscoveryError
from vllm.plugins.kpaffinity.core.models import DeviceContext
from vllm.plugins.kpaffinity.providers import (
    IluvatarRuntimeProvider,
    ProviderRegistry,
    VllmPlatformProvider,
)

VLLM_PROVIDER_NAMES = frozenset(
    {
        IluvatarRuntimeProvider.name,
        VllmPlatformProvider.name,
    }
)


def vllm_device_count(platform: Any) -> int:
    """Read and validate the framework-visible accelerator count."""
    method = getattr(platform, "device_count", None)
    if not callable(method):
        raise AffinityDiscoveryError(
            "vLLM platform does not expose device_count",
            code="PROVIDER_UNAVAILABLE",
        )
    try:
        count = method()
    except (NotImplementedError, RuntimeError, OSError, ValueError) as exc:
        raise AffinityDiscoveryError(
            f"vLLM platform device count query failed: {exc}",
            code="PROVIDER_UNAVAILABLE",
        ) from exc
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise AffinityDiscoveryError(
            f"vLLM platform returned invalid device count {count!r}",
            code="DEVICE_COUNT_INVALID",
        )
    return count


def create_vllm_provider_registry(
    platform: Any,
    *,
    requested_provider: str | None = None,
    sysfs_root: Path | str = Path("/sys"),
) -> ProviderRegistry:
    """Build identity providers, preferring direct platform BDF support."""
    registry = ProviderRegistry()
    if requested_provider == IluvatarRuntimeProvider.name:
        provider = _iluvatar_provider(platform)
    elif requested_provider == VllmPlatformProvider.name:
        provider = VllmPlatformProvider(platform)
    elif requested_provider not in {None, "auto"}:
        raise AffinityDiscoveryError(
            f"provider {requested_provider!r} is not registered for vLLM",
            code="PROVIDER_NOT_FOUND",
        )
    else:
        platform_provider = VllmPlatformProvider(platform)
        if _has_direct_bdf(platform, platform_provider):
            provider = platform_provider
        else:
            provider = _iluvatar_provider(platform)
    registry.register(provider)
    return registry


def _iluvatar_provider(platform: Any) -> IluvatarRuntimeProvider:
    return IluvatarRuntimeProvider(
        platform,
        ixsmi=os.environ.get("KPAFFINITY_IXSMI", "ixsmi"),
    )


def _has_direct_bdf(platform: Any, provider: VllmPlatformProvider) -> bool:
    try:
        contexts = build_vllm_device_contexts(platform)
    except AffinityDiscoveryError:
        return False
    return bool(provider.probe(contexts).supported)


def build_vllm_device_contexts(
    platform: Any,
    *,
    process_kind: str = "worker",
    local_rank: int | None = None,
    dp_local_rank: int | None = None,
    allowed_cpus: frozenset[int] | set[int] | None = None,
) -> tuple[DeviceContext, ...]:
    """Build one ordered context for every framework-visible device."""
    count = vllm_device_count(platform)
    if allowed_cpus is not None:
        effective_allowed = frozenset(allowed_cpus)
    else:
        try:
            effective_allowed = frozenset(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            effective_allowed = frozenset()
    return tuple(
        DeviceContext(
            framework="vllm",
            logical_device_id=device_id,
            process_kind=process_kind,
            local_rank=local_rank,
            dp_local_rank=dp_local_rank,
            allowed_cpus=effective_allowed,
        )
        for device_id in range(count)
    )
