# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from vllm.plugins.kpaffinity.core.errors import (
    AffinityDiscoveryError,
    DeviceMappingError,
    PluginContractError,
    ProviderSelectionError,
)
from vllm.plugins.kpaffinity.core.models import (
    BatchAffinityResult,
    BatchStatus,
    DeviceContext,
    DeviceMapping,
    ProbeResult,
)
from vllm.plugins.kpaffinity.policy import GenericAffinityProvider
from vllm.plugins.kpaffinity.providers import (
    ProviderRegistry,
    VllmPlatformProvider,
)
from vllm.plugins.kpaffinity.providers.base import MappingBatch
from vllm.plugins.kpaffinity.topology.models import ResultStatus


class StaticMappingProvider:
    name = "static"
    supports_shared_bdf = False

    def __init__(self, mapping: dict[int, str]) -> None:
        self._mapping = dict(mapping)

    def probe(self, contexts) -> ProbeResult:
        missing = [
            context.logical_device_id
            for context in contexts
            if context.logical_device_id not in self._mapping
        ]
        if missing:
            return ProbeResult(
                provider=self.name,
                supported=False,
                reason=f"missing logical device mappings: {missing}",
            )
        return ProbeResult(provider=self.name, supported=True)

    def map_all(self, contexts) -> tuple[DeviceMapping, ...]:
        batch = MappingBatch()
        for context in contexts:
            raw_bdf = self._mapping.get(context.logical_device_id)
            if raw_bdf is None:
                raise DeviceMappingError(
                    f"no PCI BDF mapping for logical device "
                    f"{context.logical_device_id}",
                    code="DEVICE_MAPPING_MISSING",
                )
            batch.add(
                context,
                raw_bdf,
                source="explicit-config",
                evidence=("deployment mapping",),
            )
        return batch.finish()


class SysfsFixture:
    def __init__(self, root: Path, node_cpus: dict[int, str], online: str):
        self.root = root
        (root / "bus/pci/devices").mkdir(parents=True)
        (root / "devices/system/cpu").mkdir(parents=True)
        (root / "devices/system/cpu/online").write_text(online, encoding="ascii")
        for node, cpus in node_cpus.items():
            node_dir = root / "devices/system/node" / f"node{node}"
            node_dir.mkdir(parents=True)
            (node_dir / "cpulist").write_text(cpus, encoding="ascii")

    def add_path(self, bdfs: list[str], numa_nodes: list[int]) -> None:
        root_bus = self.root / "devices" / f"pci{bdfs[-1][:7]}"
        root_bus.mkdir(parents=True, exist_ok=True)
        parent = root_bus
        real_paths: dict[str, Path] = {}
        for reverse_index, bdf in enumerate(reversed(bdfs)):
            path = parent / bdf
            path.mkdir()
            original_index = len(bdfs) - reverse_index - 1
            (path / "class").write_text(
                "0x030200" if original_index == 0 else "0x060400",
                encoding="ascii",
            )
            (path / "numa_node").write_text(
                str(numa_nodes[original_index]), encoding="ascii"
            )
            real_paths[bdf] = path
            parent = path
        (self.root / "bus/pci/devices" / bdfs[0]).symlink_to(real_paths[bdfs[0]])


def context(device_id: int) -> DeviceContext:
    return DeviceContext(framework="test", logical_device_id=device_id)


class DeviceContextTest(unittest.TestCase):
    def test_allowed_cpus_are_frozen_at_construction(self) -> None:
        allowed = {1, 2}
        device = DeviceContext(
            framework="test",
            logical_device_id=0,
            allowed_cpus=allowed,
        )

        allowed.add(3)

        self.assertEqual(device.allowed_cpus, frozenset({1, 2}))


class CoreResultModelsTest(unittest.TestCase):
    def test_batch_result_keeps_ordered_results(self) -> None:
        result = BatchAffinityResult(
            ordered_results=[],
            expected_device_count=0,
            visibility_fingerprint=None,
            committable=False,
        )

        self.assertEqual(result.ordered_results, ())


class ProviderRegistryTest(unittest.TestCase):
    def test_registry_rejects_no_supported_provider(self) -> None:
        registry = ProviderRegistry((StaticMappingProvider({0: "01:00.0"}),))
        with self.assertRaisesRegex(ProviderSelectionError, "missing logical"):
            registry.select((context(1),))

    def test_registry_honors_requested_provider(self) -> None:
        first = StaticMappingProvider({0: "01:00.0"})
        second = StaticMappingProvider({0: "02:00.0"})
        second.name = "second"
        registry = ProviderRegistry((first, second))

        selected = registry.select((context(0),), requested="second")

        self.assertIs(selected, second)

    def test_registry_selection_failure_is_returned_as_batch_status(self) -> None:
        registry = ProviderRegistry((StaticMappingProvider({0: "01:00.0"}),))
        resolver = GenericAffinityProvider(
            registry=registry,
            requested_provider=None,
            allowed_cpus=set(range(8)),
        )

        result = resolver.resolve_all((context(1),))

        self.assertFalse(result.committable)
        self.assertEqual(result.status, BatchStatus.UNSUPPORTED_PROVIDER)

    def test_invalid_probe_return_is_a_contract_error(self) -> None:
        provider = StaticMappingProvider({0: "01:00.0"})
        provider.probe = lambda contexts: True
        registry = ProviderRegistry((provider,))

        with self.assertRaisesRegex(PluginContractError, "invalid probe result"):
            registry.select((context(0),))

    def test_requested_provider_probe_failure_is_fatal(self) -> None:
        broken = StaticMappingProvider({0: "01:00.0"})
        broken.name = "broken"
        broken.probe = Mock(side_effect=RuntimeError("driver unavailable"))
        registry = ProviderRegistry((broken,))

        with self.assertRaisesRegex(ProviderSelectionError, "probe failed"):
            registry.select((context(0),), requested="broken")

    def test_registry_rejects_duplicate_registration(self) -> None:
        registry = ProviderRegistry((StaticMappingProvider({0: "01:00.0"}),))

        with self.assertRaises(ProviderSelectionError) as captured:
            registry.register(StaticMappingProvider({0: "01:00.0"}))

        self.assertEqual(captured.exception.code, "PROVIDER_AMBIGUOUS")

    def test_registry_rejects_empty_device_batch(self) -> None:
        registry = ProviderRegistry((StaticMappingProvider({0: "01:00.0"}),))

        with self.assertRaises(PluginContractError) as captured:
            registry.select(())

        self.assertEqual(captured.exception.code, "EMPTY_DEVICE_BATCH")

    def test_registry_rejects_unknown_requested_provider(self) -> None:
        registry = ProviderRegistry((StaticMappingProvider({0: "01:00.0"}),))

        with self.assertRaises(ProviderSelectionError) as captured:
            registry.select((context(0),), requested="missing")

        self.assertEqual(captured.exception.code, "PROVIDER_NOT_FOUND")

    def test_registry_requires_a_registered_provider(self) -> None:
        registry = ProviderRegistry()

        with self.assertRaises(ProviderSelectionError) as captured:
            registry.select((context(0),))

        self.assertEqual(captured.exception.code, "PROVIDER_NOT_FOUND")


class VllmPlatformProviderTest(unittest.TestCase):
    class FakePlatform:
        @classmethod
        def get_all_gpu_pci_bus_ids(cls):
            return {0: "0000:ab:00.0", 1: "00000000:cd:00.0"}

        @classmethod
        def device_id_to_physical_device_id(cls, device_id: int) -> int:
            return {0: 1, 1: 0}[device_id]

    def test_maps_visible_ids_through_physical_ids(self) -> None:
        provider = VllmPlatformProvider(self.FakePlatform)
        mappings = provider.map_all(
            (
                context(0),
                context(1),
            )
        )

        self.assertEqual(
            [mapping.pci_bdf for mapping in mappings],
            ["0000:cd:00.0", "0000:ab:00.0"],
        )
        self.assertEqual([mapping.physical_device_id for mapping in mappings], [1, 0])
        self.assertEqual(mappings[0].source, "vllm-platform-pci")

    def test_probe_rejects_platform_without_identity_api(self) -> None:
        provider = VllmPlatformProvider(object())

        result = provider.probe((context(0),))

        self.assertFalse(result.supported)
        self.assertIn("get_all_gpu_pci_bus_ids", result.reason or "")

    def test_rejects_invalid_platform_bdf(self) -> None:
        class InvalidPlatform(self.FakePlatform):  # type: ignore[name-defined]
            @classmethod
            def get_all_gpu_pci_bus_ids(cls):
                return {0: "not-a-bdf"}

        provider = VllmPlatformProvider(InvalidPlatform)

        with self.assertRaisesRegex(RuntimeError, "invalid BDF"):
            provider.map_all((context(1),))

    def test_selected_mapping_reuses_the_probe_sample_once(self) -> None:
        calls = {"bdf": 0, "physical": 0}

        class CountingPlatform(self.FakePlatform):  # type: ignore[name-defined]
            @classmethod
            def get_all_gpu_pci_bus_ids(cls):
                calls["bdf"] += 1
                return super().get_all_gpu_pci_bus_ids()

            @classmethod
            def device_id_to_physical_device_id(cls, device_id):
                calls["physical"] += 1
                return super().device_id_to_physical_device_id(device_id)

        devices = (context(0), context(1))
        registry = ProviderRegistry((VllmPlatformProvider(CountingPlatform),))
        for _ in range(2):
            provider = registry.select(devices)
            provider.map_all(devices)

        self.assertEqual(calls, {"bdf": 2, "physical": 4})

    def test_platform_query_exception_disables_the_provider(self) -> None:
        class FailingPlatform:
            @classmethod
            def get_all_gpu_pci_bus_ids(cls):
                raise RuntimeError("pci query failed")

        result = VllmPlatformProvider(FailingPlatform).probe((context(0),))

        self.assertFalse(result.supported)
        self.assertIn("pci query failed", result.reason or "")

    def test_platform_without_bdf_mapping_disables_the_provider(self) -> None:
        class EmptyPlatform:
            @classmethod
            def get_all_gpu_pci_bus_ids(cls):
                return {}

            @classmethod
            def device_id_to_physical_device_id(cls, device_id: int) -> int:
                return device_id

        result = VllmPlatformProvider(EmptyPlatform).probe((context(0),))

        self.assertFalse(result.supported)
        self.assertIn("no PCI BDF mapping", result.reason or "")

    def test_platform_without_physical_mapping_disables_the_provider(self) -> None:
        class NoPhysicalMapping:
            @classmethod
            def get_all_gpu_pci_bus_ids(cls):
                return {0: "0000:ab:00.0"}

        result = VllmPlatformProvider(NoPhysicalMapping).probe((context(0),))

        self.assertFalse(result.supported)
        self.assertIn("visible-to-physical", result.reason or "")

    def test_physical_mapping_exception_disables_the_provider(self) -> None:
        class FailingPhysicalMapping:
            @classmethod
            def get_all_gpu_pci_bus_ids(cls):
                return {0: "0000:ab:00.0"}

            @classmethod
            def device_id_to_physical_device_id(cls, device_id: int) -> int:
                raise ValueError("unknown device")

        result = VllmPlatformProvider(FailingPhysicalMapping).probe((context(0),))

        self.assertFalse(result.supported)
        self.assertIn("unknown device", result.reason or "")

    def test_invalid_physical_id_disables_the_provider(self) -> None:
        class NegativePhysicalId:
            @classmethod
            def get_all_gpu_pci_bus_ids(cls):
                return {0: "0000:ab:00.0"}

            @classmethod
            def device_id_to_physical_device_id(cls, device_id: int) -> int:
                return -1

        result = VllmPlatformProvider(NegativePhysicalId).probe((context(0),))

        self.assertFalse(result.supported)
        self.assertIn("invalid physical device ID", result.reason or "")


class GenericAffinityProviderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.fixture = SysfsFixture(self.root, {0: "0-3", 1: "4-7"}, online="0-7")
        self.fixture.add_path(["0000:01:00.0", "0000:00:01.0"], [0, 0])
        self.fixture.add_path(["0000:02:00.0", "0000:00:02.0"], [1, 1])

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_constructor_requires_a_mapper_source(self) -> None:
        with self.assertRaises(PluginContractError) as captured:
            GenericAffinityProvider()

        self.assertEqual(captured.exception.code, "MAPPER_UNAVAILABLE")

    def test_constructor_rejects_mapper_and_registry_together(self) -> None:
        with self.assertRaises(PluginContractError) as captured:
            GenericAffinityProvider(
                StaticMappingProvider({0: "01:00.0"}),
                registry=ProviderRegistry(),
            )

        self.assertEqual(captured.exception.code, "MAPPER_AMBIGUOUS")

    def test_empty_batch_is_rejected(self) -> None:
        resolver = GenericAffinityProvider(
            StaticMappingProvider({0: "01:00.0"}),
            sysfs_root=self.root,
        )

        with self.assertRaises(PluginContractError) as captured:
            resolver.resolve_all(())

        self.assertEqual(captured.exception.code, "EMPTY_DEVICE_BATCH")

    def test_snapshot_without_selected_mapper_is_rejected(self) -> None:
        resolver = GenericAffinityProvider(
            registry=ProviderRegistry(),
            sysfs_root=self.root,
        )

        with self.assertRaises(PluginContractError) as captured:
            resolver.mapping_snapshot((context(0),))

        self.assertEqual(captured.exception.code, "MAPPER_UNAVAILABLE")

    def test_snapshot_rejects_non_mapping_values(self) -> None:
        class BadProvider(StaticMappingProvider):
            def map_all(self, contexts):
                return (object(),)

        resolver = GenericAffinityProvider(
            BadProvider({0: "01:00.0"}), sysfs_root=self.root
        )

        with self.assertRaises(PluginContractError) as captured:
            resolver.mapping_snapshot((context(0),))

        self.assertEqual(captured.exception.code, "PROVIDER_CONTRACT_VIOLATION")

    def test_snapshot_rejects_invalid_bdf(self) -> None:
        class BadBdfProvider(StaticMappingProvider):
            def map_all(self, contexts):
                mapping = DeviceMapping(
                    logical_device_id=0, pci_bdf="bad", source="test"
                )
                return (mapping,)

        resolver = GenericAffinityProvider(
            BadBdfProvider({0: "01:00.0"}), sysfs_root=self.root
        )

        with self.assertRaises(DeviceMappingError) as captured:
            resolver.mapping_snapshot((context(0),))

        self.assertEqual(captured.exception.code, "BDF_INVALID")

    def test_snapshot_rejects_mapping_count_mismatch(self) -> None:
        class ShortProvider(StaticMappingProvider):
            def map_all(self, contexts):
                return ()

        resolver = GenericAffinityProvider(
            ShortProvider({0: "01:00.0"}), sysfs_root=self.root
        )

        with self.assertRaises(DeviceMappingError) as captured:
            resolver.mapping_snapshot((context(0),))

        self.assertEqual(captured.exception.code, "DEVICE_COUNT_MISMATCH")

    def test_snapshot_rejects_mapping_order_mismatch(self) -> None:
        class ReorderedProvider(StaticMappingProvider):
            def map_all(self, contexts):
                batch = MappingBatch()
                batch.add(contexts[1], "01:00.0", source="test")
                batch.add(contexts[0], "02:00.0", source="test")
                return batch.finish()

        resolver = GenericAffinityProvider(ReorderedProvider({}), sysfs_root=self.root)

        with self.assertRaises(DeviceMappingError) as captured:
            resolver.mapping_snapshot((context(0), context(1)))

        self.assertEqual(captured.exception.code, "DEVICE_ORDER_MISMATCH")

    def test_snapshot_rejects_duplicate_bdf_without_shared_support(self) -> None:
        dispatch = {
            0: "01:00.0",
            1: "01:00.0",
        }
        resolver = GenericAffinityProvider(
            StaticMappingProvider(dispatch),
            sysfs_root=self.root,
        )

        with self.assertRaises(DeviceMappingError) as captured:
            resolver.mapping_snapshot((context(0), context(1)))

        self.assertEqual(captured.exception.code, "DEVICE_MAPPING_CONFLICT")

    def test_snapshot_rejects_raw_duplicate_bdf_mappings(self) -> None:
        class DuplicateProvider(StaticMappingProvider):
            supports_shared_bdf = False

            def map_all(self, contexts):
                first = DeviceMapping(
                    logical_device_id=0, pci_bdf="0000:01:00.0", source="t"
                )
                second = DeviceMapping(
                    logical_device_id=1, pci_bdf="0000:01:00.0", source="t"
                )
                return (first, second)

        resolver = GenericAffinityProvider(DuplicateProvider({}), sysfs_root=self.root)

        with self.assertRaises(DeviceMappingError) as captured:
            resolver.mapping_snapshot((context(0), context(1)))

        self.assertEqual(captured.exception.code, "DEVICE_MAPPING_CONFLICT")

    def test_validation_requires_a_selected_mapper(self) -> None:
        resolver = GenericAffinityProvider(
            registry=ProviderRegistry(),
            sysfs_root=self.root,
        )
        mappings = (
            DeviceMapping(logical_device_id=0, pci_bdf="0000:01:00.0", source="test"),
        )

        with self.assertRaises(PluginContractError) as captured:
            resolver._validate_mappings((context(0),), mappings, mapper=None)

        self.assertEqual(captured.exception.code, "MAPPER_UNAVAILABLE")

    def test_resolves_all_devices_in_input_order(self) -> None:
        resolver = GenericAffinityProvider(
            StaticMappingProvider({0: "01:00.0", 1: "02:00.0"}),
            sysfs_root=self.root,
            allowed_cpus=set(range(8)),
        )
        result = resolver.resolve_all((context(1), context(0)))
        self.assertTrue(result.committable)
        self.assertEqual(
            [item.context.logical_device_id for item in result.ordered_results], [1, 0]
        )
        self.assertEqual(
            [item.affinity.numa_node for item in result.ordered_results], [1, 0]
        )
        self.assertEqual(
            [item.affinity.status for item in result.ordered_results],
            [ResultStatus.SUCCESS, ResultStatus.SUCCESS],
        )

    def test_any_topology_failure_blocks_the_whole_batch(self) -> None:
        resolver = GenericAffinityProvider(
            StaticMappingProvider({0: "01:00.0", 1: "03:00.0"}),
            sysfs_root=self.root,
            allowed_cpus=set(range(8)),
        )
        result = resolver.resolve_all((context(0), context(1)))
        self.assertFalse(result.committable)
        self.assertEqual(len(result.ordered_results), 2)
        self.assertTrue(result.failure_summary)
        self.assertEqual(result.status, BatchStatus.TOPOLOGY_FAILED)

    def test_empty_cpu_intersection_has_cpuset_batch_status(self) -> None:
        resolver = GenericAffinityProvider(
            StaticMappingProvider({0: "01:00.0"}),
            sysfs_root=self.root,
            allowed_cpus={4, 5},
        )

        result = resolver.resolve_all((context(0),))

        self.assertFalse(result.committable)
        self.assertEqual(result.status, BatchStatus.CPUSET_FAILED)
        self.assertIn("CPUSET_INVALID", result.failure_summary[0])

    def test_missing_mapping_does_not_produce_partial_results(self) -> None:
        resolver = GenericAffinityProvider(
            StaticMappingProvider({0: "01:00.0"}),
            sysfs_root=self.root,
            allowed_cpus=set(range(8)),
        )
        result = resolver.resolve_all((context(0), context(1)))
        self.assertFalse(result.committable)
        self.assertEqual(result.ordered_results, ())
        self.assertIn("DEVICE_MAPPING_MISSING", result.failure_summary[0])

    def test_malformed_mapping_does_not_reach_sysfs(self) -> None:
        resolver = GenericAffinityProvider(
            StaticMappingProvider({0: "not-a-bdf"}),
            sysfs_root=self.root,
            allowed_cpus=set(range(8)),
        )
        result = resolver.resolve_all((context(0),))
        self.assertFalse(result.committable)
        self.assertEqual(result.ordered_results, ())
        self.assertIn("BDF_INVALID", result.failure_summary[0])

    def test_duplicate_mapping_is_not_committable(self) -> None:
        resolver = GenericAffinityProvider(
            StaticMappingProvider({0: "01:00.0", 1: "01:00.0"}),
            sysfs_root=self.root,
            allowed_cpus=set(range(8)),
        )
        result = resolver.resolve_all((context(0), context(1)))
        self.assertFalse(result.committable)
        self.assertEqual(result.ordered_results, ())
        self.assertIn("DEVICE_MAPPING_CONFLICT", result.failure_summary[0])

    def test_provider_bdf_is_canonicalized_before_analysis(self) -> None:
        class UppercaseProvider(StaticMappingProvider):
            def map_all(self, contexts):
                return tuple(
                    DeviceMapping(
                        logical_device_id=context.logical_device_id,
                        pci_bdf="00000000:01:00.0",
                        source="test",
                    )
                    for context in contexts
                )

        resolver = GenericAffinityProvider(
            UppercaseProvider({}),
            sysfs_root=self.root,
            allowed_cpus=set(range(8)),
        )
        result = resolver.resolve_all((context(0),))
        self.assertTrue(result.committable)
        self.assertEqual(result.ordered_results[0].mapping.pci_bdf, "0000:01:00.0")

    def test_generates_fingerprint_for_provider_mapping(self) -> None:
        resolver = GenericAffinityProvider(
            StaticMappingProvider({0: "01:00.0"}),
            sysfs_root=self.root,
            allowed_cpus=set(range(8)),
        )

        result = resolver.resolve_all(
            (DeviceContext(framework="test", logical_device_id=0),)
        )

        self.assertTrue(result.committable)
        self.assertIsNotNone(result.visibility_fingerprint)
        self.assertEqual(len(result.visibility_fingerprint), 64)

    def test_full_fingerprint_includes_cpu_and_topology_evidence(self) -> None:
        first = GenericAffinityProvider(
            StaticMappingProvider({0: "01:00.0"}),
            sysfs_root=self.root,
            allowed_cpus={0, 1, 2, 3},
        ).resolve_all((context(0),))
        second = GenericAffinityProvider(
            StaticMappingProvider({0: "01:00.0"}),
            sysfs_root=self.root,
            allowed_cpus={0, 1},
        ).resolve_all((context(0),))

        self.assertNotEqual(
            first.visibility_fingerprint,
            second.visibility_fingerprint,
        )

    def test_undeclared_mapper_failure_is_a_contract_error(self) -> None:
        class BrokenMapper(StaticMappingProvider):
            def map_all(self, contexts):
                raise RuntimeError("mapper implementation failure")

        resolver = GenericAffinityProvider(
            BrokenMapper({0: "01:00.0"}),
            sysfs_root=self.root,
            allowed_cpus=set(range(8)),
        )

        with self.assertRaisesRegex(PluginContractError, "violated its contract"):
            resolver.resolve_all((context(0),))

    def test_topology_discovery_failure_is_aggregated(self) -> None:
        resolver = GenericAffinityProvider(
            StaticMappingProvider({0: "01:00.0", 1: "02:00.0"}),
            sysfs_root=self.root,
            allowed_cpus=set(range(8)),
        )

        with patch(
            "vllm.plugins.kpaffinity.policy.batch.analyze_bdf",
            side_effect=AffinityDiscoveryError(
                "sysfs disappeared",
                code="SYSFS_UNAVAILABLE",
            ),
        ):
            batch = resolver.resolve_all((context(0), context(1)))

        self.assertFalse(batch.committable)
        self.assertEqual(batch.status, BatchStatus.TOPOLOGY_FAILED)
        self.assertEqual(len(batch.failure_summary), 2)
        self.assertIn("SYSFS_UNAVAILABLE", batch.failure_summary[0])


if __name__ == "__main__":
    unittest.main()
