# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for NVIDIA launcher (`tools/byog/executor/nvidia.py`)."""

from __future__ import annotations

import argparse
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
    _parse_negated_flags,
    _pgid_alive,
    build_vllm_serve_command,
)
from tools.byog.interfaces import ServerHandle, ServerTransportError


def test_build_env_whole_token_secret_filter(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setenv("VLLM_APIKEY", "api_secret")
    monkeypatch.setenv("VLLM_API_KEY", "api_secret_2")
    monkeypatch.setenv("VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE", "1024")
    monkeypatch.setenv("VLLM_MAX_TOKENIZE_TOKENS", "2048")
    env = _build_env(
        {"VLLM_LOGGING_LEVEL": "INFO", "HF_TOKEN": "leaked_in_serve_env"},
        enable_dev_mode=False,
    )
    assert "HF_TOKEN" not in env
    assert "VLLM_APIKEY" not in env
    assert "VLLM_API_KEY" not in env
    assert env["VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE"] == "1024"
    assert env["VLLM_MAX_TOKENIZE_TOKENS"] == "2048"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"

    # Unknown GPU emits a warning without blocking local testing.
    with caplog.at_level("WARNING"):
        assert _normalize_gpu_id("NVIDIA RTX 4090") == "nvidia rtx 4090"
    assert "Unrecognized GPU model" in caplog.text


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

    # Subparser regression: explicit False for BooleanOptionalAction must survive
    # parsing as False (not None), while store_true flags without --no-* are omitted.
    root_p = argparse.ArgumentParser(prog="vllm")
    sub = root_p.add_subparsers(dest="cmd", required=True)
    serve_p = sub.add_parser("serve")
    serve_p.add_argument("model")
    serve_p.add_argument("--host")
    serve_p.add_argument("--port", type=int)
    serve_p.add_argument("--served-model-name", nargs="+")
    serve_p.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    serve_p.add_argument("--disable-log-stats", action="store_true", default=False)

    negations = _parse_negated_flags(serve_p.format_help())
    assert "--no-enable-prefix-caching" in negations
    assert "--no-disable-log-stats" not in negations

    cfg_path = tmp_path / "serve.yaml"
    cfg_cmd = build_vllm_serve_command(
        {
            "model": "org/m",
            "enable_prefix_caching": False,
            "disable_log_stats": False,
            "served_model_name": ["a", "b"],
        },
        config_path=cfg_path,
        supported_negations=negations,
    )
    assert "--config" in cfg_cmd and str(cfg_path) in cfg_cmd
    assert "--no-enable-prefix-caching" in cfg_cmd
    assert "--no-disable-log-stats" not in cfg_cmd
    loaded_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert loaded_cfg == {"served-model-name": ["a", "b"]}

    # Simulate vLLM root FlexibleArgumentParser expanding --config before subparser.
    argv = list(cfg_cmd[1:])
    c_idx = argv.index("--config")
    cfg_file = argv[c_idx + 1]
    expanded: list[str] = []
    for k, v in yaml.safe_load(Path(cfg_file).read_text(encoding="utf-8")).items():
        if isinstance(v, list):
            expanded.extend([f"--{k}", *(str(x) for x in v)])
        elif isinstance(v, bool):
            if v:
                expanded.append(f"--{k}")
            elif f"--no-{k}" in root_p._option_string_actions:
                expanded.append(f"--no-{k}")
        else:
            expanded.extend([f"--{k}", str(v)])
    argv = [*argv[:c_idx], *expanded, *argv[c_idx + 2 :]]
    parsed = root_p.parse_args(argv)
    assert parsed.enable_prefix_caching is False
    assert parsed.disable_log_stats is False
    assert parsed.served_model_name == ["a", "b"]

    # vLLM's EnableDisableAction hides --no-enable-* and prints --disable-* instead.
    ed_flags = _parse_negated_flags(
        "  --enable-prefix-caching, --disable-prefix-caching\n"
        "  --disable-sliding-window, --enable-sliding-window\n"
        "  --trust-remote-code, --no-trust-remote-code\n"
        "  --disable-log-stats\n"
    )
    ed_cfg = tmp_path / "ed_serve.yaml"
    ed_cmd = build_vllm_serve_command(
        {
            "model": "org/m",
            "enable-prefix-caching": False,
            "disable-sliding-window": False,
            "trust-remote-code": False,
            "disable-log-stats": False,
        },
        config_path=ed_cfg,
        supported_negations=ed_flags,
    )
    assert "--disable-prefix-caching" in ed_cmd
    assert "--enable-sliding-window" in ed_cmd
    assert "--no-trust-remote-code" in ed_cmd
    assert "--no-disable-log-stats" not in ed_cmd
    assert "--enable-log-stats" not in ed_cmd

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


def test_probe_vllm_serve_sanitizes_env_and_does_not_cache_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.byog.executor import nvidia as nv_mod

    monkeypatch.setattr(nv_mod, "_CACHED_SERVE_FLAGS", None)
    monkeypatch.setenv("HF_TOKEN", "must_not_leak")
    seen_envs: list[dict[str, str]] = []
    seen_cmds: list[list[str]] = []
    calls = {"n": 0}

    def _fake_run(cmd: list[str], **kwargs: Any) -> Any:
        calls["n"] += 1
        seen_cmds.append(cmd)
        seen_envs.append(dict(kwargs["env"]))
        if calls["n"] == 1:
            raise subprocess.TimeoutExpired(cmd, 1.0)
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="  --enable-prefix-caching, --disable-prefix-caching\n",
            stderr="",
        )

    monkeypatch.setattr(nv_mod.subprocess, "run", _fake_run)
    # Transient timeout returns None and is NOT cached.
    assert nv_mod._probe_vllm_serve_negations(timeout_s=5.0) is None
    assert nv_mod._CACHED_SERVE_FLAGS is None
    # Subsequent call succeeds, caches, uses --help=all, and strips HF_TOKEN.
    flags = nv_mod._probe_vllm_serve_negations(timeout_s=5.0)
    assert flags is not None and "--disable-prefix-caching" in flags
    assert seen_cmds[-1] == ["vllm", "serve", "--help=all"]
    assert all("HF_TOKEN" not in e and e.get("NO_COLOR") == "1" for e in seen_envs)
    # Third call hits cache.
    assert nv_mod._probe_vllm_serve_negations(timeout_s=5.0) == flags
    assert calls["n"] == 2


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
