# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import unittest

from vllm.plugins.kpaffinity.adapters.vllm_devices import (
    build_vllm_device_contexts,
    create_vllm_provider_registry,
    vllm_device_count,
)
from vllm.plugins.kpaffinity.core.errors import AffinityDiscoveryError
from vllm.plugins.kpaffinity.providers.iluvatar_runtime import (
    IluvatarRuntimeProvider,
)
from vllm.plugins.kpaffinity.providers.vllm_platform import VllmPlatformProvider


class _Platform:
    @staticmethod
    def device_count() -> int:
        return 2


class _NoCountPlatform:
    pass


class _FailingCountPlatform:
    @staticmethod
    def device_count() -> int:
        raise RuntimeError("count failed")


class DeviceQueryTest(unittest.TestCase):
    def test_platform_without_device_count_is_rejected(self) -> None:
        with self.assertRaises(AffinityDiscoveryError) as captured:
            vllm_device_count(_NoCountPlatform())

        self.assertEqual(captured.exception.code, "PROVIDER_UNAVAILABLE")

    def test_contexts_fall_back_to_empty_allowed_cpu_set(self) -> None:
        contexts = build_vllm_device_contexts(_Platform(), allowed_cpus=set())

        self.assertEqual(len(contexts), 2)
        self.assertEqual(contexts[0].allowed_cpus, frozenset())


class ProviderRegistryCreationTest(unittest.TestCase):
    def test_explicit_platform_provider_is_registered(self) -> None:
        registry = create_vllm_provider_registry(
            _Platform(), requested_provider=VllmPlatformProvider.name
        )

        self.assertEqual(set(registry._providers), {VllmPlatformProvider.name})

    def test_failed_direct_bdf_probe_falls_back_to_runtime_provider(self) -> None:
        registry = create_vllm_provider_registry(_FailingCountPlatform())

        self.assertEqual(set(registry._providers), {IluvatarRuntimeProvider.name})


if __name__ == "__main__":
    unittest.main()
