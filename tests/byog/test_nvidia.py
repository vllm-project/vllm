# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for NVIDIA launcher (`tools/byog/executor/nvidia.py`)."""

from __future__ import annotations

import http.server
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from tools.byog.executor.nvidia import (
    NvidiaServerLauncher,
    _build_env,
    _filter_visible_gpus,
    _normalize_gpu_id,
    _pgid_alive,
    build_vllm_serve_command,
)
from tools.byog.interfaces import ServerHandle, ServerTransportError


def test_build_env_whole_token_secret_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setenv("VLLM_APIKEY", "api_secret")
    monkeypatch.setenv("VLLM_API_KEY", "api_secret_2")
    monkeypatch.setenv("VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE", "1024")
    monkeypatch.setenv("VLLM_MAX_TOKENIZE_TOKENS", "2048")
    env = _build_env({"VLLM_LOGGING_LEVEL": "INFO"}, enable_dev_mode=False)
    assert "HF_TOKEN" not in env
    assert "VLLM_APIKEY" not in env
    assert "VLLM_API_KEY" not in env
    assert env["VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE"] == "1024"
    assert env["VLLM_MAX_TOKENIZE_TOKENS"] == "2048"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_command_builder_gpu_ids_and_cuda_visible_devices(tmp_path: Path) -> None:
    cmd = build_vllm_serve_command(
        {
            "model": "org/m",
            "enable-prefix-caching": False,
            "enforce-eager": True,
            "served-model-name": ["a", "b"],
            "empty-list": [],
        }
    )
    assert "--no-enable-prefix-caching" in cmd
    assert "--enforce-eager" in cmd
    idx = cmd.index("--served-model-name")
    assert cmd[idx : idx + 3] == ["--served-model-name", "a", "b"]
    assert "--empty-list" not in cmd

    cfg_path = tmp_path / "serve.yaml"
    cfg_cmd = build_vllm_serve_command(
        {"model": "org/m", "disable_log_stats": False, "served_model_name": ["a", "b"]},
        config_path=cfg_path,
    )
    assert "--config" in cfg_cmd and str(cfg_path) in cfg_cmd
    assert yaml.safe_load(cfg_path.read_text(encoding="utf-8")) == {
        "disable-log-stats": False,
        "served-model-name": ["a", "b"],
    }

    rows = [
        {"index": 0, "uuid": "GPU-1111", "name": "NVIDIA H200"},
        {"index": 1, "uuid": "GPU-2222", "name": "NVIDIA H200"},
    ]
    assert _filter_visible_gpus(rows, "") == []
    assert _filter_visible_gpus(rows, "-1") == []
    assert [r["index"] for r in _filter_visible_gpus(rows, "1,0")] == [1, 0]
    assert [r["index"] for r in _filter_visible_gpus(rows, "GPU-2222")] == [1]
    assert [
        r["index"]
        for r in _filter_visible_gpus(
            rows, "MIG-abc", mig_parents={"MIG-abc": "GPU-1111"}
        )
    ] == [0]
    with pytest.raises(RuntimeError):
        _filter_visible_gpus(rows, "0,bad")

    assert _normalize_gpu_id("NVIDIA GH200 480GB") == "gh200"
    assert _normalize_gpu_id("NVIDIA H200") == "h200"
    assert _normalize_gpu_id("NVIDIA L40") == "l40"
    assert _normalize_gpu_id("NVIDIA L40S") == "l40s"
    assert _normalize_gpu_id("NVIDIA L4") == "l4"


def test_loopback_bypasses_http_proxy_and_retries_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, Any] = {"reset": 0, "query": ""}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self) -> None:
            calls["reset"] += 1
            calls["query"] = self.path
            ok = calls["reset"] >= 2
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"success": ok}).encode())

    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Broken ambient proxy must NOT break loopback _ready() or reset_cache().
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        base_url = f"http://127.0.0.1:{port}"
        launcher = NvidiaServerLauncher(reset_retries=2, reset_backoff_s=0.0)
        assert launcher._ready(base_url) is True
        h = ServerHandle(base_url=base_url, command=["fake"], log_path=tmp_path)
        launcher.reset_cache(h)
        assert calls["reset"] == 2
        assert "reset_external=true" in calls["query"]

        # Exhausted retries raise ServerTransportError.
        calls["reset"] = -10
        with pytest.raises(ServerTransportError):
            launcher.reset_cache(h)
    finally:
        srv.shutdown()
        srv.server_close()


def test_stop_retains_entry_on_interrupt_and_direct_pgid_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = NvidiaServerLauncher()
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    import os

    pgid = os.getpgid(proc.pid)
    log_p = tmp_path / "srv.log"
    cfg_p = tmp_path / "cfg.yaml"
    cfg_p.write_text("a: 1\n", encoding="utf-8")
    fh = log_p.open("w", encoding="utf-8")
    h = ServerHandle(
        base_url="http://127.0.0.1:19999",
        command=["fake"],
        log_path=log_p,
        pid=proc.pid,
        metadata={"pgid": pgid},
    )
    launcher._procs[h.base_url] = (proc, pgid, fh, cfg_p)

    # Simulate KeyboardInterrupt during _kill_pgid: entry must stay tracked.
    from tools.byog.executor import nvidia as nv_mod

    orig_kill = nv_mod._kill_pgid

    def _boom(_pgid: int, _proc: Any) -> bool:
        raise KeyboardInterrupt("second signal")

    monkeypatch.setattr(nv_mod, "_kill_pgid", _boom)
    with pytest.raises(KeyboardInterrupt):
        launcher.stop(h)
    assert h.base_url in launcher._procs
    assert cfg_p.exists()

    # Retry succeeds and removes entry + unlinks cfg.
    monkeypatch.setattr(nv_mod, "_kill_pgid", orig_kill)
    rep = launcher.stop(h)
    assert rep.terminated_pgid is True
    assert h.base_url not in launcher._procs
    assert not cfg_p.exists()

    # run_direct registers PGID so cleanup_direct() terminates it cleanly.
    res_box: dict[str, Any] = {}

    def _run() -> None:
        res_box["res"] = launcher.run_direct(
            [sys.executable, "-c", "import time; time.sleep(30)"], {}, 30
        )

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    deadline = time.monotonic() + 5.0
    while not launcher._direct_procs and time.monotonic() < deadline:
        time.sleep(0.05)
    assert launcher._direct_procs
    d_pgid = next(iter(launcher._direct_procs.values()))[1]
    launcher.cleanup_direct()
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert not _pgid_alive(d_pgid)
    assert not launcher._direct_procs
