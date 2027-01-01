# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real acceptance test for the vLLM affinity plugin.

Set ``KPAFFINITY_E2E=1`` to enable it. The test starts a real
``vllm serve`` process on a supported accelerator, lets the plugin resolve the
device's NUMA node through the runtime inventory and host ``sysfs``, and verifies
that vLLM's EngineCore process is actually restricted to that node's CPUs.

Required environment:
    KPAFFINITY_E2E=1
    KPAFFINITY_E2E_MODEL=<model directory>
    KPAFFINITY_IXSMI=<path to the runtime inventory utility>

Optional environment:
    KPAFFINITY_E2E_GPU=<physical GPU index> (default: 7)
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import IO
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

_E2E_ENV = "KPAFFINITY_E2E"
_MODEL_ENV = "KPAFFINITY_E2E_MODEL"
_GPU_ENV = "KPAFFINITY_E2E_GPU"
_IXSMI_ENV = "KPAFFINITY_IXSMI"
_STARTUP_TIMEOUT_SECONDS = 240.0
_ENGINE_TIMEOUT_SECONDS = 60.0


def _skip_reason() -> str | None:
    if not sys.platform.startswith("linux"):
        return "the real Iluvatar acceptance test requires Linux"
    if os.environ.get(_E2E_ENV) != "1":
        return f"set {_E2E_ENV}=1 to run the real Iluvatar acceptance test"
    return None


def _expand_cpulist(value: str) -> frozenset[int]:
    cpus: set[int] = set()
    for part in value.strip().split(","):
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-", 1)
            cpus.update(range(int(first), int(last) + 1))
        else:
            cpus.add(int(part))
    return frozenset(cpus)


def _normalize_bdf(value: str) -> str:
    domain, bus, rest = value.strip().split(":")
    slot, function = rest.split(".")
    return f"{int(domain, 16):04x}:{bus.lower()}:{slot.lower()}.{function}"


def _gpu_bdf(ixsmi: str, gpu_index: int) -> str:
    completed = subprocess.run(
        [
            ixsmi,
            "--query-gpu=index,uuid,pci.bus_id",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"ixsmi failed with status {completed.returncode}: {completed.stderr}"
        )
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 3 and fields[0].isdigit() and int(fields[0]) == gpu_index:
            return _normalize_bdf(fields[-1])
    raise AssertionError(f"ixsmi did not report physical GPU {gpu_index}")


def _process_tree(root: int) -> list[int]:
    found: list[int] = []
    pending = [root]
    while pending:
        pid = pending.pop()
        found.append(pid)
        try:
            children = Path(f"/proc/{pid}/task/{pid}/children").read_text()
        except OSError:
            continue
        pending.extend(int(child) for child in children.split() if child.isdigit())
    return found


def _allowed_cpus(pid: int) -> frozenset[int] | None:
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="ascii")
    except OSError:
        return None
    for line in status.splitlines():
        if line.startswith("Cpus_allowed_list:"):
            return _expand_cpulist(line.split(":", 1)[1])
    return None


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@unittest.skipIf(_skip_reason() is not None, _skip_reason() or "")
class RealIluvatarServeTest(unittest.TestCase):
    def setUp(self) -> None:
        model = os.environ.get(_MODEL_ENV)
        if not model or not Path(model).is_dir():
            self.skipTest(f"set {_MODEL_ENV} to a local model directory")
        ixsmi = os.environ.get(_IXSMI_ENV) or shutil.which("ixsmi")
        if not ixsmi or not os.access(ixsmi, os.X_OK):
            self.skipTest(f"set {_IXSMI_ENV} to the real ixsmi executable")
        gpu = os.environ.get(_GPU_ENV, "7")
        if not gpu.isdigit():
            self.skipTest(f"{_GPU_ENV} must be a physical GPU index")

        self.model = model
        self.ixsmi = ixsmi
        self.gpu = int(gpu)
        self.repo_root = Path(__file__).resolve().parents[3]
        self.tempdir = tempfile.TemporaryDirectory(prefix="kpaffinity-e2e-")
        self.addCleanup(self.tempdir.cleanup)
        self.addCleanup(self._close_log)
        self.addCleanup(self._stop_server)

        self.site_dir = Path(self.tempdir.name) / "site"
        dist_info = self.site_dir / "kpaffinity_e2e-0.1.0.dist-info"
        dist_info.mkdir(parents=True)
        (dist_info / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: kpaffinity-e2e\nVersion: 0.1.0\n",
            encoding="ascii",
        )
        entry_point = "kpaffinity_e2e = vllm.plugins.kpaffinity.vllm_plugin:register\n"
        (dist_info / "entry_points.txt").write_text(
            "[vllm.general_plugins]\n" + entry_point,
            encoding="ascii",
        )

        self.log_path = Path(self.tempdir.name) / "serve.log"
        self.log: IO[str] = self.log_path.open("w", encoding="utf-8")
        self.proc: subprocess.Popen[str] | None = None
        self.opener = build_opener(ProxyHandler({}))

    def _close_log(self) -> None:
        if not self.log.closed:
            self.log.close()

    def _stop_server(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait(timeout=10)

    def _log_text(self) -> str:
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def _start_server(self, port: int) -> None:
        env = os.environ.copy()
        python_path = os.pathsep.join(
            [str(self.repo_root), str(self.site_dir), env.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep)
        library_path = os.pathsep.join(
            [str(Path(self.ixsmi).parent), env.get("LD_LIBRARY_PATH", "")]
        ).rstrip(os.pathsep)
        env.update(
            {
                "CUDA_VISIBLE_DEVICES": str(self.gpu),
                "KPAFFINITY_MODE": "strict",
                "KPAFFINITY_PROVIDER": "iluvatar-runtime-pci",
                "KPAFFINITY_VLLM_FORCE_GENERIC": "1",
                "KPAFFINITY_IXSMI": self.ixsmi,
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "PYTHONPATH": python_path,
                "LD_LIBRARY_PATH": library_path,
            }
        )
        vllm = shutil.which("vllm")
        if vllm is not None:
            command = [vllm, "serve", self.model]
        else:
            command = [
                sys.executable,
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                self.model,
            ]
        command.extend(
            [
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--numa-bind",
                "--enforce-eager",
                "--max-model-len",
                "512",
                "--gpu-memory-utilization",
                "0.2",
                "--max-num-seqs",
                "1",
                "--trust-remote-code",
            ]
        )
        self.proc = subprocess.Popen(
            command,
            env=env,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )

    def _wait_for_health(self, port: int) -> None:
        assert self.proc is not None
        url = f"http://127.0.0.1:{port}/health"
        deadline = time.monotonic() + _STARTUP_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self.fail(
                    f"vllm serve exited with {self.proc.returncode}:\n"
                    f"{self._log_text()[-4000:]}"
                )
            try:
                with self.opener.open(url, timeout=2) as response:
                    if response.status == 200:
                        return
            except (URLError, OSError):
                pass
            time.sleep(0.5)
        self.fail(f"vllm serve did not become healthy:\n{self._log_text()[-4000:]}")

    def _wait_for_enginecore(self, expected_cpus: frozenset[int]) -> None:
        assert self.proc is not None
        deadline = time.monotonic() + _ENGINE_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            for pid in _process_tree(self.proc.pid):
                try:
                    command = Path(f"/proc/{pid}/cmdline").read_bytes()
                except OSError:
                    continue
                if b"EngineCore" not in command:
                    continue
                allowed = _allowed_cpus(pid)
                if allowed is not None and allowed and allowed <= expected_cpus:
                    return
            time.sleep(0.5)
        self.fail(
            "EngineCore was not pinned to the expected NUMA node CPUs "
            f"{sorted(expected_cpus)}:\n{self._log_text()[-4000:]}"
        )

    def test_iluvatar_serve_pins_enginecore_to_gpu_numa_node(self) -> None:
        bdf = _gpu_bdf(self.ixsmi, self.gpu)
        node_path = Path(f"/sys/bus/pci/devices/{bdf}/numa_node")
        node = int(node_path.read_text(encoding="ascii").strip())
        self.assertGreaterEqual(node, 0, f"GPU {self.gpu} has no NUMA node")
        expected_cpus = _expand_cpulist(
            Path(f"/sys/devices/system/node/node{node}/cpulist").read_text(
                encoding="ascii"
            )
        )

        port = _free_port()
        self._start_server(port)
        self._wait_for_health(port)
        self._wait_for_enginecore(expected_cpus)

        log = self._log_text()
        self.assertIn("installed vLLM subprocess hook", log)
        self.assertIn("source=generic", log)
        self.assertIn(f"nodes=[{node}]", log)
        self.assertNotIn("decision=fail", log)

        payload = json.dumps(
            {
                "model": self.model,
                "prompt": "Hello",
                "max_tokens": 1,
                "temperature": 0,
            }
        ).encode()
        request = Request(
            f"http://127.0.0.1:{port}/v1/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with self.opener.open(request, timeout=120) as response:
            body = json.loads(response.read())
        self.assertTrue(body["choices"])


if __name__ == "__main__":
    unittest.main()
