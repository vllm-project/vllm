# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from vllm.plugins.kpaffinity.adapters.vllm_commit import commit_vllm_nodes
from vllm.plugins.kpaffinity.adapters.vllm_devices import (
    build_vllm_device_contexts,
    create_vllm_provider_registry,
)
from vllm.plugins.kpaffinity.adapters.vllm_native import (
    classify_vllm_native_result,
)
from vllm.plugins.kpaffinity.adapters.vllm_resolution import (
    check_vllm_generic_eligibility,
    resolve_vllm_generic_affinity,
    resolve_vllm_visibility_fingerprint,
)
from vllm.plugins.kpaffinity.core.errors import AffinityDiscoveryError
from vllm.plugins.kpaffinity.core.models import (
    DeviceMapping,
    NativeStatus,
    ProbeResult,
)
from vllm.plugins.kpaffinity.providers import ProviderRegistry


class StaticMappingProvider:
    name = "static"
    supports_shared_bdf = False

    def __init__(self, mapping: dict[int, str]) -> None:
        self._mapping = dict(mapping)

    def probe(self, contexts):
        missing = [
            context.logical_device_id
            for context in contexts
            if context.logical_device_id not in self._mapping
        ]
        return ProbeResult(
            provider=self.name,
            supported=not missing,
            reason=(f"missing logical device mappings: {missing}" if missing else None),
        )

    def map_all(self, contexts):
        return tuple(
            DeviceMapping(
                logical_device_id=context.logical_device_id,
                pci_bdf=self._mapping[context.logical_device_id],
                source="explicit-config",
            )
            for context in contexts
        )


class FakePlatform:
    @classmethod
    def device_count(cls):
        return 1

    @classmethod
    def get_all_gpu_pci_bus_ids(cls):
        return {0: "00000000:AB:00.0"}

    @classmethod
    def device_id_to_physical_device_id(cls, device_id):
        return device_id


class VllmGenericAdapterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        endpoint = self.root / "devices/pci0000:aa/0000:aa:00.0/0000:ab:00.0"
        endpoint.mkdir(parents=True)
        (endpoint / "class").write_text("0x030200", encoding="ascii")
        (endpoint / "numa_node").write_text("3", encoding="ascii")
        bridge = endpoint.parent
        (bridge / "class").write_text("0x060400", encoding="ascii")
        (bridge / "numa_node").write_text("3", encoding="ascii")
        device_links = self.root / "bus/pci/devices"
        device_links.mkdir(parents=True)
        (device_links / "0000:ab:00.0").symlink_to(endpoint)
        node = self.root / "devices/system/node/node3"
        node.mkdir(parents=True)
        (node / "cpulist").write_text("8-11", encoding="ascii")
        node1 = self.root / "devices/system/node/node1"
        node1.mkdir(parents=True)
        (node1 / "cpulist").write_text("0-3", encoding="ascii")
        cpu = self.root / "devices/system/cpu"
        cpu.mkdir(parents=True)
        (cpu / "online").write_text("0-11", encoding="ascii")

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_resolves_vllm_visible_device_to_linux_affinity(self) -> None:
        batch = resolve_vllm_generic_affinity(
            FakePlatform,
            sysfs_root=self.root,
            allowed_cpus={9, 10, 11},
        )

        self.assertTrue(batch.committable)
        result = batch.ordered_results[0]
        self.assertEqual(result.mapping.pci_bdf, "0000:ab:00.0")
        self.assertEqual(result.affinity.numa_node, 3)
        self.assertEqual(result.affinity.target_cpus, {9, 10, 11})
        self.assertIsNotNone(batch.visibility_fingerprint)

    def test_generic_path_uses_injected_provider_registry(self) -> None:
        registry = ProviderRegistry((StaticMappingProvider({0: "0000:ab:00.0"}),))

        batch = resolve_vllm_generic_affinity(
            FakePlatform,
            sysfs_root=self.root,
            allowed_cpus={9, 10, 11},
            registry=registry,
            requested_provider="static",
        )

        self.assertTrue(batch.committable)
        self.assertEqual(batch.ordered_results[0].mapping.source, "explicit-config")

    def test_iluvatar_provider_uses_configured_runtime_utility(self) -> None:
        with (
            patch.dict(
                os.environ,
                {"KPAFFINITY_IXSMI": "/tmp/test-ixsmi"},
                clear=False,
            ),
            patch(
                "vllm.plugins.kpaffinity.adapters.vllm_devices.IluvatarRuntimeProvider"
            ) as provider_type,
        ):
            provider_type.name = "iluvatar-runtime-pci"
            provider_type.return_value.name = "iluvatar-runtime-pci"
            create_vllm_provider_registry(
                FakePlatform,
                requested_provider="iluvatar-runtime-pci",
            )

        provider_type.assert_called_once_with(FakePlatform, ixsmi="/tmp/test-ixsmi")

    def test_explicit_unknown_provider_is_rejected(self) -> None:
        with self.assertRaisesRegex(AffinityDiscoveryError, "not registered for vLLM"):
            create_vllm_provider_registry(
                FakePlatform,
                requested_provider="not-registered-provider",
                sysfs_root=self.root,
            )

    def test_incomplete_platform_bdf_mapping_uses_runtime_fallback(self) -> None:
        class IncompletePlatform(FakePlatform):
            @classmethod
            def device_count(cls):
                return 2

            @classmethod
            def get_all_gpu_pci_bus_ids(cls):
                return {0: "0000:ab:00.0"}

        class FakeRuntimeProvider(StaticMappingProvider):
            name = "iluvatar-runtime-pci"

            def __init__(self, platform, *, ixsmi):
                super().__init__({0: "0000:ab:00.0", 1: "0000:ac:00.0"})

        environment = dict(os.environ)
        environment.pop("KPAFFINITY_IXSMI", None)
        with (
            patch.dict(os.environ, environment, clear=True),
            patch(
                "vllm.plugins.kpaffinity.adapters.vllm_devices.IluvatarRuntimeProvider",
                FakeRuntimeProvider,
            ),
        ):
            registry = create_vllm_provider_registry(IncompletePlatform)

        self.assertEqual(tuple(registry._providers), ("iluvatar-runtime-pci",))

    def test_generic_resolution_rejects_unknown_provider(self) -> None:
        with self.assertRaisesRegex(AffinityDiscoveryError, "not registered for vLLM"):
            resolve_vllm_generic_affinity(
                FakePlatform,
                sysfs_root=self.root,
                allowed_cpus={9, 10, 11},
                requested_provider="not-registered-provider",
            )

    def test_explicit_runtime_provider_survives_implicit_registry_creation(
        self,
    ) -> None:
        class FakeRuntimeProvider(StaticMappingProvider):
            name = "iluvatar-runtime-pci"

            def __init__(self, platform, *, ixsmi):
                super().__init__({0: "0000:ab:00.0"})

        with (
            patch(
                "vllm.plugins.kpaffinity.adapters.vllm_devices.IluvatarRuntimeProvider",
                FakeRuntimeProvider,
            ),
            patch(
                "vllm.plugins.kpaffinity.adapters.vllm_devices.os.sched_getaffinity",
                return_value={9, 10, 11},
                create=True,
            ),
        ):
            batch = resolve_vllm_generic_affinity(
                FakePlatform,
                sysfs_root=self.root,
                allowed_cpus={9, 10, 11},
                requested_provider=FakeRuntimeProvider.name,
            )
            config = types.SimpleNamespace(numa_bind_nodes=None)
            commit_vllm_nodes(config, [3])

        self.assertTrue(batch.committable)
        self.assertEqual(batch.ordered_results[0].mapping.source, "explicit-config")

    def test_visibility_fingerprint_changes_with_visible_order(self) -> None:
        class ReorderedPlatform:
            visible = (0, 1)

            @classmethod
            def device_count(cls):
                return 2

            @classmethod
            def get_all_gpu_pci_bus_ids(cls):
                return {0: "01:00.0", 1: "02:00.0"}

            @classmethod
            def device_id_to_physical_device_id(cls, device_id):
                return cls.visible[device_id]

        first = resolve_vllm_visibility_fingerprint(ReorderedPlatform)
        ReorderedPlatform.visible = (1, 0)
        second = resolve_vllm_visibility_fingerprint(ReorderedPlatform)

        self.assertNotEqual(first, second)

    def test_context_builder_preserves_process_context(self) -> None:
        contexts = build_vllm_device_contexts(
            FakePlatform,
            process_kind="EngineCore",
            local_rank=4,
            dp_local_rank=2,
            allowed_cpus={9, 10},
        )

        self.assertEqual(len(contexts), 1)
        self.assertEqual(contexts[0].process_kind, "EngineCore")
        self.assertEqual(contexts[0].local_rank, 4)
        self.assertEqual(contexts[0].dp_local_rank, 2)
        self.assertEqual(contexts[0].allowed_cpus, frozenset({9, 10}))

    def test_context_builder_marks_unavailable_cpu_affinity_as_unknown(self) -> None:
        with patch.object(
            os,
            "sched_getaffinity",
            side_effect=AttributeError,
            create=True,
        ):
            contexts = build_vllm_device_contexts(FakePlatform)

        self.assertEqual(contexts[0].allowed_cpus, frozenset())

    def test_rejects_invalid_device_count(self) -> None:
        class EmptyPlatform(FakePlatform):
            @classmethod
            def device_count(cls):
                return 0

        with self.assertRaisesRegex(AffinityDiscoveryError, "device count"):
            resolve_vllm_generic_affinity(EmptyPlatform, sysfs_root=self.root)

    def test_empty_native_result_falls_back_even_when_platform_exposes_bdfs(
        self,
    ) -> None:
        query = types.SimpleNamespace(get_auto_numa_nodes=lambda: [])
        covered = types.SimpleNamespace(
            get_all_gpu_pci_bus_ids=lambda: {0: "0000:ab:00.0"},
        )

        self.assertEqual(
            classify_vllm_native_result(query, object()).status,
            NativeStatus.FALLBACK_ALLOWED,
        )
        self.assertEqual(
            classify_vllm_native_result(query, covered).status,
            NativeStatus.FALLBACK_ALLOWED,
        )

    def test_complete_native_result_never_enters_generic_pipeline(self) -> None:
        class FourDevicePlatform:
            @classmethod
            def device_count(cls):
                return 4

        query = types.SimpleNamespace(get_auto_numa_nodes=lambda: [1, 1, 3, 3])

        def poison(*args, **kwargs):
            raise AssertionError("lower-priority generic path entered")

        from vllm.plugins.kpaffinity.adapters.vllm_resolution import (
            resolve_automatic_nodes,
        )

        with (
            patch(
                "vllm.plugins.kpaffinity.adapters.vllm_resolution."
                "create_vllm_provider_registry",
                side_effect=poison,
            ),
            patch(
                "vllm.plugins.kpaffinity.adapters.vllm_resolution.resolve_generic_nodes",
                side_effect=poison,
            ),
        ):
            resolution = resolve_automatic_nodes(
                query,
                FourDevicePlatform,
                force_generic=False,
            )

        self.assertEqual(resolution.source, "native")
        self.assertEqual(resolution.nodes, (1, 1, 3, 3))
        self.assertIsNone(resolution.registry)

    def test_generic_eligibility_uses_vendor_neutral_gates(self) -> None:
        numa_utils = types.SimpleNamespace(_get_mempolicy=lambda: 0)
        with patch(
            "vllm.plugins.kpaffinity.adapters.vllm_resolution.shutil.which",
            return_value="/usr/bin/numactl",
        ):
            check_vllm_generic_eligibility(
                numa_utils,
                sysfs_root=self.root,
            )

    def test_generic_eligibility_allows_inherited_cpu_restriction(self) -> None:
        numa_utils = types.SimpleNamespace(_get_mempolicy=lambda: 0)
        with (
            patch.object(
                os,
                "sched_getaffinity",
                side_effect=AssertionError(
                    "generic eligibility must not reject cpuset"
                ),
                create=True,
            ),
            patch(
                "vllm.plugins.kpaffinity.adapters.vllm_resolution.shutil.which",
                return_value="/usr/bin/numactl",
            ),
        ):
            check_vllm_generic_eligibility(numa_utils, sysfs_root=self.root)

    def test_generic_eligibility_rejects_missing_mempolicy(self) -> None:
        numa_utils = types.SimpleNamespace(_get_mempolicy=lambda: None)
        with self.assertRaisesRegex(AffinityDiscoveryError, "memory policy"):
            check_vllm_generic_eligibility(
                numa_utils,
                sysfs_root=self.root,
            )


if __name__ == "__main__":
    unittest.main()
