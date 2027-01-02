# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVIDIA platform adapter (C4): subprocess launcher with PGID and VRAM cleanup."""

from __future__ import annotations

import atexit
import contextlib
import http.client
import json
import logging
import os
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from tools.byog.interfaces import (
    CacheResetUnsupportedError,
    CleanupResult,
    DetectedHardware,
    DirectCommandResult,
    PlatformAdapter,
    ServerHandle,
    ServerTransportError,
)

_HOST_ALLOWLIST = frozenset(
    {
        "PATH",
        "HOME",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "PYTHONPATH",
        "LD_LIBRARY_PATH",
        "HF_HUB_CACHE",
        "HF_HOME",
    }
)
_HOST_PREFIXES = ("CUDA_", "NCCL_", "TORCH_", "VLLM_")
_SECRET_SUBSTRS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "APIKEY",
    "KEYFILE",
)
_SECRET_WORDS = frozenset(
    {"TOKEN", "AUTH", "AUTHORIZATION", "OAUTH", "KEY", "PAT", "SIGNATURE", "SIG"}
)
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_CACHED_SERVE_FLAGS: frozenset[str] | None = None
logger = logging.getLogger(__name__)
# Checked against whitespace/punctuation-delimited tokens so GH200 != H200, L40 != L4.
_GPU_TOKENS = (
    "gb300",
    "gb200",
    "gh200",
    "b300",
    "b200",
    "h200",
    "h100",
    "a100",
    "l40s",
    "l40",
    "l4",
)


def _normalize_gpu_id(name: str) -> str:
    cleaned = name.lower().replace("-", " ").replace("/", " ").replace("_", " ")
    tokens = set(cleaned.split())
    for gid in _GPU_TOKENS:
        if gid in tokens:
            return gid
    lowered = name.lower()
    logger.warning(
        "Unrecognized GPU model %r (not in %s); using raw id %r.",
        name,
        _GPU_TOKENS,
        lowered,
    )
    return lowered


def _is_secret_env_key(name: str) -> bool:
    up = name.upper()
    return any(s in up for s in _SECRET_SUBSTRS) or bool(
        set(up.replace("-", "_").split("_")) & _SECRET_WORDS
    )


def _build_env(
    serve_env: dict[str, str], *, enable_dev_mode: bool = False
) -> dict[str, str]:
    """Build sanitized env for candidate subprocesses (`HF_TOKEN` always stripped)."""
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        if _is_secret_env_key(k):
            continue
        if k in _HOST_ALLOWLIST or k.startswith(_HOST_PREFIXES):
            env[k] = v
    # Align CUDA ordinals with `nvidia-smi` PCI bus indices unless overridden.
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    for k, v in serve_env.items():
        if _is_secret_env_key(k):
            logger.warning("Stripping secret env var %r from serve_env.", k)
            continue
        env[k] = v
    if enable_dev_mode:
        env["VLLM_SERVER_DEV_MODE"] = "1"
    else:
        env.pop("VLLM_SERVER_DEV_MODE", None)
    return env


def _canonical_config_options(serve_config: dict[str, Any]) -> dict[str, Any]:
    return {
        k.replace("_", "-"): v
        for k, v in sorted(serve_config.items())
        if k not in ("model", "host", "port") and v is not None
    }


def _parse_negated_flags(help_text: str) -> frozenset[str]:
    """Extract `--<flag>` option strings shown in `vllm serve --help=all`."""
    out: set[str] = set()
    for raw in help_text.split():
        tok = raw.lstrip("[(").rstrip(",;])")
        if tok.startswith("--") and len(tok) > 2 and "=" not in tok:
            out.add(tok)
    return frozenset(out)


def _resolve_false_flag(opt: str, supported_flags: frozenset[str] | None) -> str | None:
    """Resolve CLI inverse flag for an explicit `False` boolean option.

    Handles both `BooleanOptionalAction` (`--no-<opt>`) and vLLM's
    `EnableDisableAction` (`--disable-<x>` for `enable-<x>`, `--enable-<x>` for
    `disable-<x>`). Returns `None` for `store_true` flags with no inverse.
    """
    if supported_flags is None:
        return f"--no-{opt}"
    candidates: list[str] = []
    if opt.startswith("enable-"):
        candidates.append(f"--disable-{opt.removeprefix('enable-')}")
    elif opt.startswith("disable-"):
        candidates.append(f"--enable-{opt.removeprefix('disable-')}")
    candidates.append(f"--no-{opt}")
    for cand in candidates:
        if cand in supported_flags:
            return cand
    return None


def _probe_vllm_serve_negations(timeout_s: float = 30.0) -> frozenset[str] | None:
    """Probe `vllm serve --help=all` with sanitized env; never caches failures."""
    global _CACHED_SERVE_FLAGS
    if _CACHED_SERVE_FLAGS is not None:
        return _CACHED_SERVE_FLAGS
    probe_env = {**_build_env({}), "NO_COLOR": "1"}
    try:
        proc = subprocess.run(
            ["vllm", "serve", "--help=all"],
            env=probe_env,
            capture_output=True,
            text=True,
            timeout=min(30.0, max(1.0, float(timeout_s))),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    parsed = _parse_negated_flags(proc.stdout)
    if not parsed:
        return None
    _CACHED_SERVE_FLAGS = parsed
    return parsed


def build_vllm_serve_command(
    serve_config: dict[str, Any],
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    config_path: Path | None = None,
    supported_negations: frozenset[str] | None = None,
) -> list[str]:
    """Build `vllm serve` argv; uses native `--config` YAML when `config_path` is set.

    vLLM's `FlexibleArgumentParser.load_config_file` inspects `--no-<key>` on the
    root parser rather than the `serve` subparser, so explicit `False` booleans are
    emitted on CLI using the matched inverse flag and omitted when `store_true`-only.
    """
    cmd = ["vllm", "serve", str(serve_config["model"])]
    options = _canonical_config_options(serve_config)
    if config_path is not None:
        yaml_opts = {k: v for k, v in options.items() if v is not False}
        false_opts = [k for k, v in options.items() if v is False]
        if yaml_opts:
            config_path.write_text(
                yaml.safe_dump(yaml_opts, sort_keys=True), encoding="utf-8"
            )
            cmd.extend(["--config", str(config_path)])
        for opt in false_opts:
            if (inv := _resolve_false_flag(opt, supported_negations)) is not None:
                cmd.append(inv)
        cmd.extend(["--host", host, "--port", str(port)])
        return cmd

    cmd.extend(["--host", host, "--port", str(port)])
    for opt, v in options.items():
        flag = f"--{opt}"
        if isinstance(v, bool):
            if v:
                cmd.append(flag)
            elif (inv := _resolve_false_flag(opt, supported_negations)) is not None:
                cmd.append(inv)
        elif isinstance(v, list):
            if v:
                cmd.extend([flag, *(str(item) for item in v)])
        elif isinstance(v, dict):
            cmd.extend([flag, json.dumps(v, separators=(",", ":"))])
        else:
            cmd.extend([flag, str(v)])
    return cmd


def _query_mig_parent_map() -> dict[str, str]:
    """Map MIG UUIDs to parent GPU UUIDs via `nvidia-smi -L`."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if proc.returncode != 0:
        return {}
    mapping: dict[str, str] = {}
    current_gpu_uuid: str | None = None
    for line in proc.stdout.splitlines():
        s = line.strip()
        if s.startswith("GPU ") and "(UUID:" in s:
            current_gpu_uuid = s.split("(UUID:", 1)[1].split(")", 1)[0].strip()
        elif s.startswith("MIG ") and "(UUID:" in s and current_gpu_uuid:
            mig_uuid = s.split("(UUID:", 1)[1].split(")", 1)[0].strip()
            mapping[mig_uuid] = current_gpu_uuid
    return mapping


def _filter_visible_gpus(
    rows: list[dict[str, Any]],
    raw_vis: str | None,
    *,
    mig_parents: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Filter `nvidia-smi` rows by `CUDA_VISIBLE_DEVICES` (fail-closed on bad input)."""
    if raw_vis is None:
        return list(rows)
    stripped = raw_vis.strip()
    if not stripped or stripped in ("-1", "NoDevFiles"):
        return []

    by_index = {int(r["index"]): r for r in rows}
    by_uuid = {str(r["uuid"]): r for r in rows if r.get("uuid")}
    selected: list[dict[str, Any]] = []
    seen_indices: set[int] = set()

    for token in (t.strip() for t in stripped.split(",")):
        if not token:
            raise RuntimeError(f"Invalid CUDA_VISIBLE_DEVICES entry in {raw_vis!r}.")
        match: dict[str, Any] | None = None
        if token.isdigit():
            match = by_index.get(int(token))
        elif token.startswith("GPU-"):
            if token in by_uuid:
                match = by_uuid[token]
            else:
                hits = [r for u, r in by_uuid.items() if u.startswith(token)]
                if len(hits) == 1:
                    match = hits[0]
        elif token.startswith("MIG-"):
            parents = (
                mig_parents if mig_parents is not None else _query_mig_parent_map()
            )
            parent_uuid = parents.get(token)
            if parent_uuid is None:
                hits = [u for m, u in parents.items() if m.startswith(token)]
                if len(hits) == 1:
                    parent_uuid = hits[0]
            if parent_uuid:
                match = by_uuid.get(parent_uuid)
        else:
            raise RuntimeError(
                f"Unsupported CUDA_VISIBLE_DEVICES token {token!r} in {raw_vis!r}."
            )
        if match is None:
            raise RuntimeError(
                f"CUDA_VISIBLE_DEVICES token {token!r} matched no visible GPU."
            )
        idx = int(match["index"])
        if idx not in seen_indices:
            seen_indices.add(idx)
            selected.append(match)
    return selected


def _query_nvidia_smi() -> list[dict[str, Any]] | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,driver_version,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    rows: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6 or not parts[0].isdigit():
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "uuid": parts[1],
                "name": parts[2],
                "driver_version": parts[3],
                "memory_total_mib": int(parts[4]) if parts[4].isdigit() else None,
                "memory_used_mib": int(parts[5]) if parts[5].isdigit() else None,
            }
        )
    if not rows:
        return None
    return _filter_visible_gpus(rows, os.environ.get("CUDA_VISIBLE_DEVICES"))


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _kill_pgid(pgid: int, proc: subprocess.Popen[Any] | None) -> bool:
    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(pgid, signal.SIGTERM)
    if proc is not None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=10)
    if _pgid_alive(pgid):
        with contextlib.suppress(ProcessLookupError, OSError):
            os.killpg(pgid, signal.SIGKILL)
        if proc is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=5)
        deadline = time.monotonic() + 5.0
        while _pgid_alive(pgid) and time.monotonic() < deadline:
            time.sleep(0.1)
    return not _pgid_alive(pgid)


class NvidiaServerLauncher(PlatformAdapter):
    """Launches `vllm serve` on NVIDIA GPUs with PGID and VRAM cleanup checks."""

    def __init__(
        self,
        *,
        ready_poll_s: float = 1.0,
        reset_retries: int = 4,
        reset_backoff_s: float = 0.5,
    ):
        self._ready_poll_s = ready_poll_s
        self._reset_retries = max(0, reset_retries)
        self._reset_backoff_s = max(0.0, reset_backoff_s)
        self._lock = threading.Lock()
        self._procs: dict[str, tuple[subprocess.Popen[Any], int, Any, Path | None]] = {}
        self._direct_procs: dict[int, tuple[subprocess.Popen[Any], int]] = {}
        atexit.register(self._cleanup_all)

    def cleanup_direct(self) -> None:
        with self._lock:
            items = list(self._direct_procs.items())
        for pid, (proc, pgid) in items:
            done = False
            try:
                _kill_pgid(pgid, proc)
                done = True
            finally:
                if done or not _pgid_alive(pgid):
                    with self._lock:
                        self._direct_procs.pop(pid, None)

    def _cleanup_all(self) -> None:
        with self._lock:
            items = list(self._procs.items())
        for key, (proc, pgid, fh, cfg_path) in items:
            done = False
            try:
                _kill_pgid(pgid, proc)
                done = True
            finally:
                if done or not _pgid_alive(pgid):
                    with self._lock:
                        self._procs.pop(key, None)
                    with contextlib.suppress(OSError):
                        fh.close()
                    if cfg_path is not None:
                        cfg_path.unlink(missing_ok=True)
        self.cleanup_direct()

    def detect_hardware(self) -> DetectedHardware:
        rows = _query_nvidia_smi()
        if not rows:
            return DetectedHardware(
                platform="nvidia",
                gpu_id="unknown",
                gpu_count=0,
            )
        gpu_ids = {_normalize_gpu_id(str(r["name"])) for r in rows}
        if len(gpu_ids) > 1:
            raise RuntimeError(
                f"Mixed GPU models are not supported for a single job: "
                f"{sorted(gpu_ids)}."
            )
        name = str(rows[0]["name"])
        used = (
            [int(r["memory_used_mib"]) for r in rows]
            if all(isinstance(r["memory_used_mib"], int) for r in rows)
            else None
        )
        return DetectedHardware(
            platform="nvidia",
            gpu_id=_normalize_gpu_id(name),
            gpu_count=len(rows),
            gpu_name=name,
            driver_version=str(rows[0]["driver_version"]),
            device_memory_used_mib=used,
        )

    def start(
        self,
        serve_config: dict[str, Any],
        serve_env: dict[str, str],
        log_dir: Path,
        timeout_s: int,
        *,
        enable_dev_mode: bool = False,
    ) -> ServerHandle:
        log_dir.mkdir(parents=True, exist_ok=True)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])

        deadline = time.monotonic() + max(1, timeout_s)
        fd, tmp_cfg = tempfile.mkstemp(prefix=f"byog-serve-{port}-", suffix=".yaml")
        os.close(fd)
        cfg_path = Path(tmp_cfg)
        negations = (
            _probe_vllm_serve_negations(timeout_s=deadline - time.monotonic())
            if any(v is False for v in serve_config.values())
            else None
        )
        cmd = build_vllm_serve_command(
            serve_config,
            port=port,
            config_path=cfg_path,
            supported_negations=negations,
        )
        if "--config" not in cmd:
            cfg_path.unlink(missing_ok=True)
            cfg_path_ref: Path | None = None
        else:
            cfg_path_ref = cfg_path

        env = _build_env(serve_env, enable_dev_mode=enable_dev_mode)
        log_path = log_dir / f"vllm_server_{port}.log"
        log_fh = log_path.open("w", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except BaseException:
            log_fh.close()
            if cfg_path_ref is not None:
                cfg_path_ref.unlink(missing_ok=True)
            raise

        pgid = os.getpgid(proc.pid)
        base_url = f"http://127.0.0.1:{port}"
        with self._lock:
            self._procs[base_url] = (proc, pgid, log_fh, cfg_path_ref)
        handle = ServerHandle(
            base_url=base_url,
            command=cmd,
            log_path=log_path,
            pid=proc.pid,
            metadata={"pgid": pgid},
        )

        try:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    tail = "\n".join(
                        log_path.read_text(errors="replace").splitlines()[-30:]
                    )
                    raise RuntimeError(
                        f"vLLM exited early (code {proc.returncode}):\n{tail}"
                    )
                if self._ready(base_url):
                    return handle
                time.sleep(
                    min(self._ready_poll_s, max(0.05, deadline - time.monotonic()))
                )
            raise TimeoutError(f"vLLM server not ready within {timeout_s}s.")
        except BaseException:
            self.stop(handle)
            raise

    @staticmethod
    def _ready(base_url: str) -> bool:
        for path in ("/health", "/v1/models"):
            try:
                with _LOOPBACK_OPENER.open(f"{base_url}{path}", timeout=2) as r:
                    if r.status != 200:
                        return False
            except (urllib.error.URLError, http.client.HTTPException, OSError):
                return False
        return True

    def reset_cache(self, handle: ServerHandle) -> None:
        url = f"{handle.base_url}/reset_prefix_cache?reset_external=true"
        for attempt in range(self._reset_retries + 1):
            req = urllib.request.Request(url, data=b"", method="POST")
            try:
                with _LOOPBACK_OPENER.open(req, timeout=30) as r:
                    if not (200 <= r.status < 300):
                        raise ServerTransportError(f"Unexpected HTTP {r.status}.")
                    raw = r.read().decode("utf-8", errors="replace").strip()
            except urllib.error.HTTPError as err:
                if err.code in (404, 405, 501):
                    raise CacheResetUnsupportedError(f"HTTP {err.code}") from err
                raise ServerTransportError(f"HTTP {err.code}: {err.reason}") from err
            except (urllib.error.URLError, http.client.HTTPException, OSError) as err:
                raise ServerTransportError(str(err)) from err

            if not raw:
                return
            try:
                parsed = json.loads(raw)
            except ValueError:
                return
            if not isinstance(parsed, dict) or parsed.get("success") is not False:
                return
            if attempt < self._reset_retries:
                time.sleep(self._reset_backoff_s * (2**attempt))

        raise ServerTransportError(
            "POST /reset_prefix_cache returned success=false after retries."
        )

    def stop(
        self,
        handle: ServerHandle,
        *,
        baseline_memory_mib: list[int] | None = None,
    ) -> CleanupResult:
        with self._lock:
            entry = self._procs.get(handle.base_url)
        terminated = False
        if entry is not None:
            proc, pgid, fh, cfg_path = entry
            done = False
            try:
                terminated = _kill_pgid(pgid, proc)
                done = True
            finally:
                if done or not _pgid_alive(pgid):
                    with self._lock:
                        self._procs.pop(handle.base_url, None)
                    with contextlib.suppress(OSError):
                        fh.close()
                    if cfg_path is not None:
                        cfg_path.unlink(missing_ok=True)
        elif "pgid" in handle.metadata:
            terminated = _kill_pgid(int(handle.metadata["pgid"]), None)

        vram_reclaimed: bool | None = None
        after_mem: list[int] | None = None
        if baseline_memory_mib is not None:
            deadline = time.monotonic() + 5.0
            while True:
                rows = _query_nvidia_smi()
                if (
                    rows is None
                    or len(rows) != len(baseline_memory_mib)
                    or not all(isinstance(r["memory_used_mib"], int) for r in rows)
                ):
                    vram_reclaimed = False
                    break
                after_mem = [int(r["memory_used_mib"]) for r in rows]
                if all(c <= b + 256 for c, b in zip(after_mem, baseline_memory_mib)):
                    vram_reclaimed = True
                    break
                if time.monotonic() >= deadline:
                    vram_reclaimed = False
                    break
                time.sleep(0.5)
        return CleanupResult(
            terminated_pgid=terminated,
            vram_reclaimed=vram_reclaimed,
            baseline_memory_mib=baseline_memory_mib,
            after_memory_mib=after_mem,
        )

    def run_direct(
        self, cmd: list[str], serve_env: dict[str, str], timeout_s: int
    ) -> DirectCommandResult:
        env = _build_env(serve_env, enable_dev_mode=False)
        t0 = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        pgid = os.getpgid(proc.pid)
        with self._lock:
            self._direct_procs[proc.pid] = (proc, pgid)
        try:
            out, err = proc.communicate(timeout=max(1, timeout_s))
            return DirectCommandResult(proc.returncode, out, err, time.monotonic() - t0)
        except subprocess.TimeoutExpired:
            _kill_pgid(pgid, proc)
            out, err = proc.communicate()
            return DirectCommandResult(
                -9, out or "", err or "", time.monotonic() - t0, timed_out=True
            )
        except BaseException:
            _kill_pgid(pgid, proc)
            raise
        finally:
            if not _pgid_alive(pgid):
                with self._lock:
                    self._direct_procs.pop(proc.pid, None)
