# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic provider selection."""

from __future__ import annotations

from collections.abc import Sequence

from vllm.plugins.kpaffinity.core.errors import (
    PluginContractError,
    ProviderSelectionError,
)
from vllm.plugins.kpaffinity.core.models import DeviceContext, ProbeResult
from vllm.plugins.kpaffinity.providers.base import DeviceMapper


class ProviderRegistry:
    """Select the mapper registered for the visible device batch."""

    def __init__(self, providers: Sequence[DeviceMapper] = ()) -> None:
        self._providers: dict[str, DeviceMapper] = {}
        for provider in providers:
            self.register(provider)

    def register(self, provider: DeviceMapper) -> None:
        if provider.name in self._providers:
            raise ProviderSelectionError(
                f"provider {provider.name!r} is registered more than once",
                code="PROVIDER_AMBIGUOUS",
            )
        self._providers[provider.name] = provider

    def select(
        self,
        contexts: Sequence[DeviceContext],
        requested: str | None = None,
    ) -> DeviceMapper:
        if not contexts:
            raise PluginContractError(
                "provider selection requires a non-empty device batch",
                code="EMPTY_DEVICE_BATCH",
            )
        if requested is not None:
            provider = self._providers.get(requested)
            if provider is None:
                raise ProviderSelectionError(
                    f"provider {requested!r} is not registered",
                    code="PROVIDER_NOT_FOUND",
                )
        elif self._providers:
            provider = next(iter(self._providers.values()))
        else:
            raise ProviderSelectionError(
                "no provider is registered",
                code="PROVIDER_NOT_FOUND",
            )

        try:
            result = provider.probe(contexts)
        except Exception as exc:
            raise ProviderSelectionError(
                f"provider {provider.name!r} probe failed: {exc}",
                code="PROVIDER_PROBE_FAILED",
            ) from exc
        if not isinstance(result, ProbeResult):
            raise PluginContractError(
                f"provider {provider.name!r} returned an invalid probe result",
                code="PROVIDER_CONTRACT_VIOLATION",
            )
        if not result.supported:
            raise ProviderSelectionError(
                result.reason or f"provider {provider.name!r} is not supported",
                code="PROVIDER_NOT_FOUND",
            )
        return provider
