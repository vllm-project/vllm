# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from vllm.plugins.kpaffinity.topology.analyzer import analyze_bdf, normalize_bdf
from vllm.plugins.kpaffinity.topology.cli import main
from vllm.plugins.kpaffinity.topology.cpulist import (
    CpuListError,
    format_cpulist,
    parse_cpulist,
)
from vllm.plugins.kpaffinity.topology.models import ResultStatus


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

    def add_path(
        self,
        bdfs: list[str],
        *,
        numa_nodes: list[int | None],
        local_cpulist: str | None = None,
    ) -> None:
        if len(bdfs) != len(numa_nodes):
            raise ValueError("one NUMA value is required for each BDF")
        root_bus = self.root / "devices" / f"pci{bdfs[-1][:7]}"
        root_bus.mkdir(parents=True, exist_ok=True)
        parent = root_bus
        real_paths: dict[str, Path] = {}
        for reverse_index, bdf in enumerate(reversed(bdfs)):
            path = parent / bdf
            path.mkdir()
            original_index = len(bdfs) - reverse_index - 1
            pci_class = "0x030200" if original_index == 0 else "0x060400"
            (path / "class").write_text(pci_class, encoding="ascii")
            numa = numa_nodes[original_index]
            if numa is not None:
                (path / "numa_node").write_text(str(numa), encoding="ascii")
            real_paths[bdf] = path
            parent = path
        endpoint = real_paths[bdfs[0]]
        if local_cpulist is not None:
            (endpoint / "local_cpulist").write_text(local_cpulist, encoding="ascii")
        (self.root / "bus/pci/devices" / bdfs[0]).symlink_to(endpoint)


class CpuListTest(unittest.TestCase):
    def test_parse_and_format(self) -> None:
        cpus = parse_cpulist("0-3,7,9-10")
        self.assertEqual(cpus, frozenset({0, 1, 2, 3, 7, 9, 10}))
        self.assertEqual(format_cpulist(cpus), "0-3,7,9-10")

    def test_invalid_range(self) -> None:
        with self.assertRaises(CpuListError):
            parse_cpulist("4-2")

    def test_rejects_oversized_range(self) -> None:
        with self.assertRaises(CpuListError):
            parse_cpulist("0-100000")

    def test_rejects_empty_cpu_list_item(self) -> None:
        with self.assertRaises(CpuListError):
            parse_cpulist("1,,2")

    def test_rejects_non_numeric_cpu(self) -> None:
        with self.assertRaises(CpuListError):
            parse_cpulist("cpu")

    def test_rejects_cpu_above_supported_maximum(self) -> None:
        with self.assertRaises(CpuListError):
            parse_cpulist("999999999")

    def test_rejects_malformed_cpu_range(self) -> None:
        with self.assertRaises(CpuListError):
            parse_cpulist("1-2-3")

    def test_rejects_non_numeric_cpu_range(self) -> None:
        with self.assertRaises(CpuListError):
            parse_cpulist("a-b")

    def test_formats_empty_cpu_set_as_empty_string(self) -> None:
        self.assertEqual(format_cpulist(set()), "")


class BdfTest(unittest.TestCase):
    def test_normalizes_vendor_style_domain(self) -> None:
        self.assertEqual(normalize_bdf("00000000:AB:00.0"), "0000:ab:00.0")
        self.assertEqual(normalize_bdf("AB:00.0"), "0000:ab:00.0")

    def test_rejects_nonzero_high_domain(self) -> None:
        with self.assertRaises(ValueError):
            normalize_bdf("00010000:ab:00.0")


class TopologyAnalyzerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_direct_path_and_cpu_intersection(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3", 1: "4-7"}, online="0-7")
        fixture.add_path(
            ["0000:01:00.0", "0000:00:01.0"],
            numa_nodes=[0, 0],
            local_cpulist="0-3",
        )

        result = analyze_bdf(
            "00000000:01:00.0", sysfs_root=self.root, allowed_cpus={2, 3, 4}
        )

        self.assertEqual(result.status, ResultStatus.SUCCESS)
        self.assertEqual(result.numa_node, 0)
        self.assertEqual(result.numa_source, "endpoint")
        self.assertEqual(result.target_cpus, frozenset({2, 3}))
        self.assertIn("caller-provided allowed CPU set", result.cpu_source or "")
        self.assertEqual(
            [node.role for node in result.pci_path], ["endpoint", "pci-bridge"]
        )

    def test_cli_emits_structured_result(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        fixture.add_path(
            ["0000:01:00.0", "0000:00:01.0"],
            numa_nodes=[0, 0],
        )
        output = io.StringIO()

        with redirect_stdout(output):
            exit_code = main(
                [
                    "--bdf",
                    "0000:01:00.0",
                    "--sysfs-root",
                    str(self.root),
                    "--allowed-cpus",
                    "1-2",
                    "--json",
                ]
            )

        self.assertEqual(exit_code, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload[0]["status"], "success")
        self.assertEqual(payload[0]["target_cpus"], "1-2")

    def test_single_switch_uses_nearest_ancestor(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3", 1: "4-7"}, online="0-7")
        fixture.add_path(
            [
                "0000:04:00.0",
                "0000:03:00.0",
                "0000:02:00.0",
                "0000:00:01.0",
            ],
            numa_nodes=[-1, 1, 1, 1],
            local_cpulist="4-7",
        )

        result = analyze_bdf(
            "0000:04:00.0", sysfs_root=self.root, allowed_cpus=set(range(8))
        )

        self.assertEqual(result.status, ResultStatus.SUCCESS)
        self.assertEqual(result.numa_node, 1)
        self.assertEqual(result.numa_source, "ancestor:0000:03:00.0")
        self.assertEqual(len(result.pci_path), 4)

    def test_multi_level_switch_has_no_depth_limit(self) -> None:
        fixture = SysfsFixture(self.root, {2: "8-15"}, online="8-15")
        path = [
            "0000:08:00.0",
            "0000:07:00.0",
            "0000:06:00.0",
            "0000:05:00.0",
            "0000:04:00.0",
            "0000:00:02.0",
        ]
        fixture.add_path(path, numa_nodes=[-1, 2, 2, 2, 2, 2])

        result = analyze_bdf(
            "0000:08:00.0", sysfs_root=self.root, allowed_cpus=set(range(16))
        )

        self.assertEqual(result.status, ResultStatus.SUCCESS)
        self.assertEqual(result.numa_node, 2)
        self.assertEqual(len(result.pci_path), len(path))

    def test_conflicting_numa_evidence_fails(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3", 1: "4-7"}, online="0-7")
        fixture.add_path(
            ["0000:01:00.0", "0000:00:01.0"],
            numa_nodes=[0, 1],
        )

        result = analyze_bdf(
            "0000:01:00.0", sysfs_root=self.root, allowed_cpus=set(range(8))
        )

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("conflicting NUMA evidence", result.diagnostics[0])

    def test_unknown_numa_fails_and_is_not_bindable(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        fixture.add_path(
            ["0000:01:00.0", "0000:00:01.0"],
            numa_nodes=[-1, -1],
        )

        result = analyze_bdf(
            "0000:01:00.0", sysfs_root=self.root, allowed_cpus=set(range(4))
        )

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertEqual(result.failure_code, "NUMA_UNKNOWN")
        self.assertFalse(result.bindable)

    def _analyze(self, bdf: str = "0000:01:00.0", **kwargs):
        return analyze_bdf(bdf, sysfs_root=self.root, **kwargs)

    def test_invalid_numa_node_value_fails(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        fixture.add_path(["0000:01:00.0", "0000:00:01.0"], numa_nodes=[0, 0])
        node_path = (
            fixture.root / "devices/pci0000:00/0000:00:01.0/0000:01:00.0/numa_node"
        )
        node_path.write_text("bad", encoding="ascii")

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("invalid NUMA node", result.diagnostics[0])

    def test_negative_numa_node_value_fails(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        fixture.add_path(["0000:01:00.0", "0000:00:01.0"], numa_nodes=[0, 0])
        node_path = (
            fixture.root / "devices/pci0000:00/0000:00:01.0/0000:01:00.0/numa_node"
        )
        node_path.write_text("-2", encoding="ascii")

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("invalid NUMA node", result.diagnostics[0])

    def test_missing_numa_cpu_list_fails(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        fixture.add_path(["0000:01:00.0", "0000:00:01.0"], numa_nodes=[1, 1])
        (self.root / "devices/system/node/node1").mkdir(parents=True)

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("required CPU list is missing", result.diagnostics[0])

    def test_invalid_numa_cpu_list_fails(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        fixture.add_path(["0000:01:00.0", "0000:00:01.0"], numa_nodes=[1, 1])
        node = self.root / "devices/system/node/node1"
        node.mkdir(parents=True)
        (node / "cpulist").write_text("bad", encoding="ascii")

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("invalid CPU list", result.diagnostics[0])

    def test_numa_node_missing_from_inventory_fails(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        fixture.add_path(["0000:01:00.0", "0000:00:01.0"], numa_nodes=[5, 5])

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("references NUMA node 5", result.diagnostics[0])

    def test_node_with_empty_cpu_list_fails(self) -> None:
        fixture = SysfsFixture(self.root, {0: ""}, online="0-3")
        fixture.add_path(["0000:01:00.0", "0000:00:01.0"], numa_nodes=[0, 0])

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("empty CPU list", result.diagnostics[0])

    def test_empty_online_cpu_list_fails(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="")
        fixture.add_path(["0000:01:00.0", "0000:00:01.0"], numa_nodes=[0, 0])

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("online CPU list is empty", result.diagnostics[0])

    def test_empty_allowed_cpu_set_fails(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        fixture.add_path(["0000:01:00.0", "0000:00:01.0"], numa_nodes=[0, 0])

        result = self._analyze(allowed_cpus=set())

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("CPU affinity is empty", result.diagnostics[0])

    def test_local_cpulist_outside_every_node_fails(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        fixture.add_path(
            ["0000:01:00.0", "0000:00:01.0"],
            numa_nodes=[0, 0],
            local_cpulist="8-9",
        )

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("not contained in any single NUMA node", result.diagnostics[0])

    def test_ambiguous_local_cpulist_is_diagnostic_only(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-7", 1: "0-7"}, online="0-7")
        fixture.add_path(
            ["0000:01:00.0", "0000:00:01.0"],
            numa_nodes=[0, 0],
            local_cpulist="0-3",
        )

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.SUCCESS)
        self.assertTrue(
            any("multiple NUMA nodes" in item for item in result.diagnostics)
        )

    def test_endpoint_link_outside_devices_tree_fails(self) -> None:
        (self.root / "devices").mkdir()
        (self.root / "bus/pci/devices").mkdir(parents=True)
        endpoint = self.root / "outside/0000:01:00.0"
        endpoint.mkdir(parents=True)
        (endpoint / "class").write_text("0x030200", encoding="ascii")
        (self.root / "bus/pci/devices/0000:01:00.0").symlink_to(endpoint)

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("resolves outside", result.diagnostics[0])

    def test_link_target_must_be_a_function_path(self) -> None:
        (self.root / "devices").mkdir()
        (self.root / "bus/pci/devices").mkdir(parents=True)
        endpoint = self.root / "devices/not-a-function"
        endpoint.mkdir()
        (endpoint / "class").write_text("0x030200", encoding="ascii")
        (self.root / "bus/pci/devices/0000:01:00.0").symlink_to(endpoint)

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("not a function path", result.diagnostics[0])

    def test_link_target_must_match_requested_bdf(self) -> None:
        (self.root / "devices").mkdir()
        (self.root / "bus/pci/devices").mkdir(parents=True)
        endpoint = self.root / "devices/0000:02:00.0"
        endpoint.mkdir()
        (endpoint / "class").write_text("0x030200", encoding="ascii")
        (self.root / "bus/pci/devices/0000:01:00.0").symlink_to(endpoint)

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("mismatched function", result.diagnostics[0])

    def test_unknown_numa_evidence_is_reported(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        fixture.add_path(["0000:01:00.0", "0000:00:01.0"], numa_nodes=[None, None])

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("could not be proven", result.diagnostics[0])

    def test_cli_rejects_invalid_allowed_cpu_list(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        fixture.add_path(["0000:01:00.0", "0000:00:01.0"], numa_nodes=[0, 0])

        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            main(
                [
                    "--bdf",
                    "0000:01:00.0",
                    "--sysfs-root",
                    str(self.root),
                    "--allowed-cpus",
                    "bad",
                ]
            )

    def test_non_function_parent_chain_role(self) -> None:
        (self.root / "devices/pci0000:00").mkdir(parents=True)
        bridge = self.root / "devices/pci0000:00/0000:00:01.0"
        bridge.mkdir()
        (bridge / "class").write_text("0x020000", encoding="ascii")
        (bridge / "numa_node").write_text("0", encoding="ascii")
        endpoint = bridge / "0000:01:00.0"
        endpoint.mkdir()
        (endpoint / "class").write_text("0x030200", encoding="ascii")
        (endpoint / "numa_node").write_text("0", encoding="ascii")
        node = self.root / "devices/system/node/node0"
        node.mkdir(parents=True)
        (node / "cpulist").write_text("0-3", encoding="ascii")
        cpu_root = self.root / "devices/system/cpu"
        cpu_root.mkdir(parents=True)
        (cpu_root / "online").write_text("0-3", encoding="ascii")
        (self.root / "bus/pci/devices").mkdir(parents=True)
        (self.root / "bus/pci/devices/0000:01:00.0").symlink_to(endpoint)

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.SUCCESS)
        self.assertIn("pci-function", [node.role for node in result.pci_path])

    def test_extra_node_directory_without_numeric_suffix_is_ignored(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3", 1: "4-7"}, online="0-7")
        fixture.add_path(["0000:01:00.0", "0000:00:01.0"], numa_nodes=[0, 0])
        (self.root / "devices/system/node/node0abc").mkdir()

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.SUCCESS)

    def test_unreadable_evidence_is_a_structured_failure(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        fixture.add_path(["0000:01:00.0", "0000:00:01.0"], numa_nodes=[0, 0])

        with patch("pathlib.Path.read_text", side_effect=OSError("denied")):
            result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("cannot read", result.diagnostics[0])

    def test_numa_inventory_enumeration_failure(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        fixture.add_path(["0000:01:00.0", "0000:00:01.0"], numa_nodes=[0, 0])

        with patch(
            "vllm.plugins.kpaffinity.topology.analyzer.Path.glob",
            side_effect=OSError("denied"),
        ):
            result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("cannot enumerate NUMA nodes", result.diagnostics[0])

    def test_incomplete_parent_chain_fails(self) -> None:
        (self.root / "devices").mkdir()
        endpoint = self.root / "devices/0000:01:00.0"
        endpoint.mkdir()
        (endpoint / "class").write_text("0x030200", encoding="ascii")
        (endpoint / "numa_node").write_text("0", encoding="ascii")
        (self.root / "bus/pci/devices").mkdir(parents=True)
        (self.root / "bus/pci/devices/0000:01:00.0").symlink_to(endpoint)

        result = self._analyze(allowed_cpus={0, 1})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("incomplete before root bus", result.diagnostics[0])

    def test_unavailable_process_affinity_fails(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        fixture.add_path(["0000:01:00.0", "0000:00:01.0"], numa_nodes=[0, 0])

        with patch("os.sched_getaffinity", side_effect=OSError("denied"), create=True):
            result = self._analyze()

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("affinity is unavailable", result.diagnostics[0])

    def test_cli_prints_multiple_results_and_diagnostics(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        fixture.add_path(["0000:01:00.0", "0000:00:01.0"], numa_nodes=[0, 0])
        fixture.add_path(["0000:02:00.0", "0000:00:02.0"], numa_nodes=[None, None])
        output = io.StringIO()

        with redirect_stdout(output):
            exit_code = main(
                [
                    "--bdf",
                    "0000:01:00.0",
                    "--bdf",
                    "0000:02:00.0",
                    "--sysfs-root",
                    str(self.root),
                    "--allowed-cpus",
                    "0-1",
                ]
            )

        self.assertEqual(exit_code, 2)
        self.assertIn("diagnostic:", output.getvalue())
        self.assertIn("numa_node:", output.getvalue())

    def test_missing_devices_tree_is_a_structured_failure(self) -> None:
        devices = self.root / "bus/pci/devices"
        devices.mkdir(parents=True)
        endpoint = self.root / "external/0000:01:00.0"
        endpoint.mkdir(parents=True)
        (devices / "0000:01:00.0").symlink_to(endpoint)

        result = analyze_bdf(
            "0000:01:00.0", sysfs_root=self.root, allowed_cpus=set(range(4))
        )

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("not resolvable", result.diagnostics[0])

    def test_broken_parent_chain_fails(self) -> None:
        SysfsFixture(self.root, {0: "0-3"}, online="0-3")
        endpoint = self.root / "devices" / "0000:01:00.0"
        endpoint.mkdir()
        (endpoint / "numa_node").write_text("0", encoding="ascii")
        (self.root / "bus/pci/devices/0000:01:00.0").symlink_to(endpoint)

        result = analyze_bdf(
            "0000:01:00.0", sysfs_root=self.root, allowed_cpus=set(range(4))
        )

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("incomplete", result.diagnostics[0])

    def test_empty_effective_cpu_set_fails(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3", 1: "4-7"}, online="0-7")
        fixture.add_path(
            ["0000:01:00.0", "0000:00:01.0"],
            numa_nodes=[0, 0],
        )

        result = analyze_bdf("0000:01:00.0", sysfs_root=self.root, allowed_cpus={4, 5})

        self.assertEqual(result.status, ResultStatus.FAILED)
        self.assertIn("no CPUs", result.diagnostics[0])
        self.assertEqual(result.numa_node, 0)
        self.assertEqual(result.node_cpus, frozenset({0, 1, 2, 3}))
        self.assertEqual(result.allowed_cpus, frozenset({4, 5}))

    def test_unrelated_memory_only_node_does_not_fail(self) -> None:
        fixture = SysfsFixture(self.root, {0: "0-3", 1: ""}, online="0-3")
        fixture.add_path(
            ["0000:01:00.0", "0000:00:01.0"],
            numa_nodes=[0, 0],
        )

        result = analyze_bdf(
            "0000:01:00.0", sysfs_root=self.root, allowed_cpus=set(range(4))
        )

        self.assertEqual(result.status, ResultStatus.SUCCESS)
        self.assertEqual(result.numa_node, 0)


if __name__ == "__main__":
    unittest.main()
