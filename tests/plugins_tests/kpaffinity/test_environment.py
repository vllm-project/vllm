# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from vllm.plugins.kpaffinity.topology.environment import (
    discover_pci_candidates,
    main,
)


class EnvironmentProbeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        (self.root / "bus/pci/devices").mkdir(parents=True)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _device(
        self,
        bdf: str,
        pci_class: str,
        *,
        vendor: str = "0x1234",
        device: str = "0x5678",
        numa_node: str = "0",
    ) -> None:
        path = self.root / "bus/pci/devices" / bdf
        path.mkdir()
        for name, value in {
            "class": pci_class,
            "vendor": vendor,
            "device": device,
            "numa_node": numa_node,
        }.items():
            (path / name).write_text(value, encoding="ascii")

    def test_discovers_display_and_processing_accelerator_classes(self) -> None:
        self._device("0000:01:00.0", "0x030200", vendor="0x10de")
        self._device("0000:02:00.0", "0x120000", vendor="0x1abc")
        self._device("0000:03:00.0", "0x020000")

        candidates = discover_pci_candidates(self.root)

        self.assertEqual(
            [candidate.bdf for candidate in candidates],
            ["0000:01:00.0", "0000:02:00.0"],
        )
        self.assertEqual(candidates[0].vendor, "0x10de")
        self.assertEqual(candidates[1].pci_class, "0x120000")

    def test_no_candidate_is_an_explicit_probe_failure(self) -> None:
        self._device("0000:03:00.0", "0x020000")
        output = io.StringIO()

        with redirect_stdout(output):
            exit_code = main(["--sysfs-root", str(self.root)])

        self.assertEqual(exit_code, 3)
        self.assertRegex(output.getvalue(), r"probe_status:\s+failed")
        self.assertIn("set AFFINITY_BDFS", output.getvalue())

    def test_missing_pci_devices_tree_yields_no_candidates(self) -> None:
        empty = self.root / "empty"
        empty.mkdir()

        self.assertEqual(discover_pci_candidates(empty), ())

    def test_invalid_pci_entry_name_is_skipped(self) -> None:
        self._device("gpu0", "0x030200")

        self.assertEqual(discover_pci_candidates(self.root), ())

    def test_discovered_candidate_prints_details_and_failure_exit(self) -> None:
        self._device("0000:01:00.0", "0x030200")
        output = io.StringIO()

        with (
            patch.dict("os.environ", {"AFFINITY_BDFS": ""}),
            redirect_stdout(output),
        ):
            exit_code = main(["--sysfs-root", str(self.root)])

        self.assertEqual(exit_code, 2)
        self.assertIn("class=0x030200", output.getvalue())
        self.assertRegex(output.getvalue(), r"probe_status:\s+failed")

    def test_numa_inventory_error_is_reported_as_none(self) -> None:
        output = io.StringIO()

        with (
            patch("pathlib.Path.glob", side_effect=OSError("denied")),
            patch.dict("os.environ", {"AFFINITY_BDFS": ""}),
            redirect_stdout(output),
        ):
            main(["--sysfs-root", str(self.root), "--bdf", "0000:01:00.0"])

        self.assertIn("numa_nodes:    none", output.getvalue())

    def test_explicit_bdf_probe_succeeds(self) -> None:
        root_bus = self.root / "devices/pci0000:00"
        bridge = root_bus / "0000:00:01.0"
        endpoint = bridge / "0000:01:00.0"
        endpoint.mkdir(parents=True)
        (endpoint / "class").write_text("0x030200", encoding="ascii")
        (endpoint / "numa_node").write_text("0", encoding="ascii")
        (bridge / "class").write_text("0x060400", encoding="ascii")
        (bridge / "numa_node").write_text("0", encoding="ascii")
        (self.root / "bus/pci/devices/0000:01:00.0").symlink_to(endpoint)
        node = self.root / "devices/system/node/node0"
        node.mkdir(parents=True)
        (node / "cpulist").write_text("0-3", encoding="ascii")
        cpu_root = self.root / "devices/system/cpu"
        cpu_root.mkdir(parents=True)
        (cpu_root / "online").write_text("0-3", encoding="ascii")
        output = io.StringIO()

        with (
            patch("os.sched_getaffinity", return_value={0, 1, 2, 3}, create=True),
            redirect_stdout(output),
        ):
            exit_code = main(["--sysfs-root", str(self.root), "--bdf", "0000:01:00.0"])

        self.assertEqual(exit_code, 0)
        self.assertRegex(output.getvalue(), r"probe_status:\s+success")
        candidates = [
            line.split("bdf=", 1)[1].split()[0]
            for line in output.getvalue().splitlines()
            if line.startswith("candidate:") and "bdf=" in line
        ]
        self.assertEqual(candidates, ["0000:01:00.0"])


if __name__ == "__main__":
    unittest.main()
