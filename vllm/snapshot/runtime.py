# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host runtime operations for local snapshots."""

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import select
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn

import regex as re
from pydantic import ValidationError

from vllm.logger import init_logger
from vllm.snapshot.attachments import (
    _CACHE_LOCKED,
    _CACHE_UNREADABLE,
    GeneratedFile,
    SnapshotAttachment,
    cache_fingerprint,
    capture_attachments,
    collect_generated_files,
    fd_targets,
    materialize_attachments,
    rollback_attachments,
    sha256_file,
)
from vllm.snapshot.device_map import (
    CRIU_PLUGIN_OPTION,
    DeviceMap,
    normalize_gpu_uuid,
)
from vllm.snapshot.manifest import (
    ReadyMarker,
    SnapshotManifest,
    SnapshotRuntimeIdentity,
    SnapshotSecurityError,
    _fsync_directory,
    _validation_path,
    _write_bytes_atomic,
    _write_json_atomic,
    validate_artifact_root,
    write_manifest_atomic,
)
from vllm.snapshot.pidns import (
    PidnsError,
    PortablePidns,
    choose_namespace_pid,
)
from vllm.snapshot.types import Oracle

logger = init_logger(__name__)


class SnapshotCreateError(RuntimeError):
    """Snapshot creation did not produce a complete artifact."""


class SnapshotRestoreError(RuntimeError):
    """Snapshot restore failed."""


_COMMON_CRIU_OPTIONS = (
    "--shell-job",
    "--ext-unix-sk",
    "--tcp-established",
    "--link-remap",
    "--file-locks",
)
_CRIU_DIAGNOSTIC_LIMIT = 8192
_TCP_TABLES = (
    ("AF_INET", Path("/proc/net/tcp")),
    ("AF_INET6", Path("/proc/net/tcp6")),
)

# Temporary-directory prefix for the scratch directory a portable create
# keeps its control files and logs in. The path is frozen into the captured
# argv and recorded in the manifest, so every host restoring the artifact
# sees the same path while holding its own private copy.
_WORK_DIR_PREFIX = "vllm-snapshot-work-"


_CACHE_REMEDY = "recreate the snapshot or restore with the same cache state"


def _generated_cache_prefixes() -> tuple[str, ...]:
    """Path prefixes of the generated caches an engine process keeps open.

    vLLM redirects Inductor and Triton under `VLLM_COMPILE_CACHE_ROOT` when
    it compiles, but a process can still hold their upstream defaults open.
    A cache root is resolved and separator-terminated so that it still matches
    the kernel-canonical descriptor targets under a symlinked root, and so that
    a sibling directory sharing its name does not. Inductor's default location
    is a bare prefix instead, because its directory carries a per-user suffix.
    """
    import vllm.envs as envs

    inductor_root = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    roots = tuple(
        f"{os.path.realpath(os.path.expanduser(root)).rstrip(os.sep)}{os.sep}"
        for root in (
            envs.VLLM_CACHE_ROOT,
            envs.VLLM_COMPILE_CACHE_ROOT,
            os.environ.get("TRITON_CACHE_DIR") or "~/.triton/cache",
            os.environ.get("FLASHINFER_CACHE_DIR") or "~/.cache/flashinfer",
            # torch's hummingbird launcher cache: the compiled launcher is
            # mmap'd by the engine, so CRIU reopens it on restore.
            "~/.humming",
            *((inductor_root,) if inductor_root else ()),
        )
    )
    if inductor_root:
        return roots
    return roots + (
        os.path.join(os.path.realpath(tempfile.gettempdir()), "torchinductor_"),
    )


def _error_detail(error: BaseException) -> str:
    message = str(error)
    return f"{type(error).__name__}: {message}" if message else type(error).__name__


def _close_pidfds(handles: Iterable[tuple[int, int]]) -> None:
    for _pid, pidfd in handles:
        with suppress(OSError):
            os.close(pidfd)


@dataclass(frozen=True, slots=True)
class ProcessInventory:
    root_pid: int
    process_tree: tuple[int, ...]
    cuda_holders: tuple[int, ...]
    gpu_uuid: str
    external_cache_files: tuple[tuple[str, str], ...] = ()
    generated_files: tuple[GeneratedFile, ...] = ()


@dataclass(frozen=True, slots=True)
class _TcpSocketRecord:
    family: str
    local_raw: str
    remote_raw: str
    inode: int


def _process_comm(pid: int) -> str:
    try:
        return (Path("/proc") / str(pid) / "comm").read_text().strip()
    except OSError:
        return "unknown"


def _decode_endpoint(family: str, raw: str) -> str:
    """Render a `/proc/net/tcp` `HEXADDR:HEXPORT` field as `ip:port`.

    The kernel prints the address as little-endian 32-bit words: one for IPv4,
    four in order for IPv6.
    """
    hex_address, _, hex_port = raw.partition(":")
    port = int(hex_port, 16)
    if family == "AF_INET":
        packed = struct.pack("<I", int(hex_address, 16))
        return f"{socket.inet_ntop(socket.AF_INET, packed)}:{port}"
    packed = struct.pack(
        "<4I", *(int(hex_address[index : index + 8], 16) for index in (0, 8, 16, 24))
    )
    return f"[{socket.inet_ntop(socket.AF_INET6, packed)}]:{port}"


def _validate_tcp_connections(
    records: tuple[_TcpSocketRecord, ...], socket_owners: dict[int, int]
) -> None:
    owned = tuple(record for record in records if record.inode in socket_owners)
    endpoints = {
        (record.family, record.local_raw, record.remote_raw) for record in owned
    }
    offenders = tuple(
        record
        for record in owned
        if (record.family, record.remote_raw, record.local_raw) not in endpoints
    )
    if not offenders:
        return
    named = "; ".join(
        f"pid {socket_owners[record.inode]} "
        f"({_process_comm(socket_owners[record.inode])}) "
        f"{_decode_endpoint(record.family, record.local_raw)} -> "
        f"{_decode_endpoint(record.family, record.remote_raw)}"
        for record in offenders[:5]
    )
    remaining = f" (+{len(offenders) - 5} more)" if len(offenders) > 5 else ""
    raise SnapshotCreateError(
        f"snapshot tree has an external established TCP connection: {named}{remaining}"
    )


def _resolve_command_path(command: str) -> str:
    if resolved := shutil.which(command):
        return os.path.abspath(resolved)
    return os.path.abspath(command) if os.sep in command else command


class LocalSnapshotTools:
    """Host-owned CRIU and cuda-checkpoint implementation."""

    def __init__(self) -> None:
        self.criu = shutil.which("criu") or "criu"
        self.cuda_checkpoint = shutil.which("cuda-checkpoint") or "cuda-checkpoint"
        self.nvidia_smi = shutil.which("nvidia-smi") or "nvidia-smi"
        plugin_dir = os.environ.get("CRIU_CUDA_PLUGIN_DIR", "")
        self.plugin_dir = Path(plugin_dir) if plugin_dir else None
        self.shm_dir = Path("/dev/shm")
        self.timeout_s = float(os.environ.get("VLLM_SNAPSHOT_TIMEOUT_S", "900"))
        if not 0 < self.timeout_s < float("inf"):
            raise ValueError("VLLM_SNAPSHOT_TIMEOUT_S must be a positive finite number")
        self._children: dict[int, subprocess.Popen[bytes]] = {}
        self._restored_processes: dict[int, tuple[tuple[int, int], ...]] = {}
        self._restored_namespaces: dict[int, PortablePidns] = {}

    def _privileged(self) -> list[str]:
        return [] if os.geteuid() == 0 else ["sudo", "-n"]

    def _run(
        self,
        command: list[str],
        *,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout or self.timeout_s,
        )

    def preflight(self, action: str, artifact: Path) -> None:
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise RuntimeError("snapshot requires Linux x86_64")
        if action == "restore" and (
            not callable(getattr(os, "pidfd_open", None))
            or not callable(getattr(signal, "pidfd_send_signal", None))
        ):
            raise RuntimeError("snapshot requires Linux pidfd support")
        for command in (self.criu, self.cuda_checkpoint, self.nvidia_smi):
            if shutil.which(command) is None:
                raise RuntimeError(f"snapshot dependency not found: {command}")
        if self.plugin_dir is None:
            raise RuntimeError("CRIU_CUDA_PLUGIN_DIR is required")
        if not (self.plugin_dir / "cuda_plugin.so").is_file():
            raise RuntimeError(f"CRIU CUDA plugin not found in {self.plugin_dir}")
        if os.geteuid() != 0:
            self._run(["sudo", "-n", "true"], timeout=5)
        if action == "restore":
            validate_artifact_root(artifact, creating=False)
        else:
            validate_artifact_root(artifact, creating=True)

    def require_device_map_support(self) -> None:
        """Reject a CRIU that cannot pass the CUDA plugin its device map."""
        help_text = self._run([self.criu, "--help"], timeout=10).stdout
        if "--plugin-option" not in help_text:
            raise SnapshotRestoreError(
                "snapshot restore --device-map requires CRIU 4.3 or newer"
            )

    def create_work_dir(
        self, requested: str | None, artifact: Path, *, portable: bool
    ) -> tuple[Path, bool]:
        """Return the work directory and whether to remove it after create/restore.
        Explicitly requested directories and in-place artifact directories are kept.
        """
        if not portable:
            return artifact, False
        if requested is None:
            work_dir = Path(tempfile.mkdtemp(prefix=_WORK_DIR_PREFIX))
            return work_dir, True
        requested = os.path.abspath(requested)
        if requested == os.path.abspath(artifact) or requested.startswith(
            f"{os.path.abspath(artifact)}{os.sep}"
        ):
            raise SnapshotCreateError("--work-dir must stay outside --snapshot-dir")
        work_dir = Path(requested)
        if work_dir.exists() or work_dir.is_symlink():
            raise SnapshotCreateError(f"snapshot work dir already exists: {work_dir}")
        validate_artifact_root(work_dir, creating=True)
        work_dir.mkdir(mode=0o700)
        return work_dir, False

    def launch_child(
        self,
        workdir: Path,
        engine_argv: tuple[str, ...],
    ) -> int:
        command = [
            sys.executable,
            "-m",
            "vllm.snapshot.server",
            "--ready-file",
            str(workdir / "ready.json"),
            "--release-file",
            str(workdir / "release.json"),
            "--release-timeout-s",
            str(self.timeout_s),
            "--",
            *engine_argv,
        ]
        child_environment = os.environ.copy()
        child_environment.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        child_environment.setdefault("NCCL_IB_DISABLE", "1")
        with (workdir / "child.log").open("wb") as log_file:
            process = subprocess.Popen(
                command,
                env=child_environment,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self._children[process.pid] = process
        return process.pid

    def wait_ready(self, workdir: Path, root_pid: int) -> Oracle:
        ready_file = workdir / "ready.json"
        deadline = time.monotonic() + self.timeout_s
        waitid = os.waitid  # type: ignore[attr-defined]
        while time.monotonic() < deadline:
            if ready_file.is_file() and ready_file.stat().st_size:
                try:
                    marker = ReadyMarker.model_validate_json(ready_file.read_text())
                except ValidationError as error:
                    raise SnapshotCreateError(
                        f"snapshot ready marker invalid: {_validation_path(error)}"
                    ) from error
                return Oracle(
                    token_ids=marker.token_ids,
                    text=marker.text,
                    sampled_token_logprob=marker.sampled_token_logprob,
                )
            process = self._children.get(root_pid)
            if process is not None and waitid(
                os.P_PID,
                root_pid,
                os.WEXITED | os.WNOHANG | os.WNOWAIT,
            ):
                log = (workdir / "child.log").read_text(errors="replace")
                raise SnapshotCreateError(f"snapshot child exited before ready:\n{log}")
            try:
                os.kill(root_pid, 0)
            except ProcessLookupError as error:
                log = (workdir / "child.log").read_text(errors="replace")
                raise SnapshotCreateError(
                    f"snapshot child exited before ready:\n{log}"
                ) from error
            time.sleep(0.05)
        raise SnapshotCreateError("snapshot child did not become ready before timeout")

    def _tree_pids(self, root_pid: int) -> tuple[int, ...]:
        rows = self._run(["ps", "-eo", "pid=,ppid="]).stdout.splitlines()
        children: dict[int, list[int]] = {}
        for row in rows:
            pid, parent_pid = map(int, row.split())
            children.setdefault(parent_pid, []).append(pid)
        stack = [root_pid]
        found: list[int] = []
        while stack:
            pid = stack.pop()
            if pid in found:
                continue
            found.append(pid)
            stack.extend(children.get(pid, []))
        return tuple(found)

    def _cuda_process_rows(self) -> tuple[str, ...]:
        output = self._run(
            [
                self.nvidia_smi,
                "--query-compute-apps=pid,gpu_uuid",
                "--format=csv,noheader,nounits",
            ]
        ).stdout
        return tuple(line for line in output.splitlines() if line.strip())

    def _cuda_pids(self, rows: tuple[str, ...]) -> tuple[int, ...]:
        return tuple(sorted({int(line.split(",", 1)[0].strip()) for line in rows}))

    def _descriptor_inventory(
        self, process_tree: tuple[int, ...]
    ) -> tuple[tuple[int, ...], dict[int, int]]:
        """Collect io_uring holders and each socket inode's owning pid."""
        io_uring_pids: list[int] = []
        socket_owners: dict[int, int] = {}
        for pid in process_tree:
            targets = fd_targets(pid)
            if "anon_inode:[io_uring]" in targets:
                io_uring_pids.append(pid)
            for target in targets:
                if target.startswith("/dev/infiniband/"):
                    raise SnapshotCreateError(
                        "snapshot process has open InfiniBand/RDMA state that "
                        f"CRIU cannot capture: pid {pid}, {target}. If NCCL owns "
                        "it, use NCCL_IB_DISABLE=1. Close other RDMA clients "
                        "before snapshot creation."
                    )
                if target.startswith("socket:[") and target.endswith("]"):
                    # Shared descriptors name one holder; any of them locates
                    # the connection for the operator.
                    socket_owners.setdefault(int(target[len("socket:[") : -1]), pid)
        return tuple(io_uring_pids), socket_owners

    def _tcp_records(self) -> tuple[_TcpSocketRecord, ...]:
        records: list[_TcpSocketRecord] = []
        for family, table in _TCP_TABLES:
            if not table.exists():
                continue
            for row in table.read_text().splitlines()[1:]:
                fields = row.split()
                if fields[3] != "01":
                    continue
                records.append(
                    _TcpSocketRecord(
                        family=family,
                        local_raw=fields[1],
                        remote_raw=fields[2],
                        inode=int(fields[9]),
                    )
                )
        return tuple(records)

    def _external_cache_files(
        self, process_tree: tuple[int, ...], artifact: Path
    ) -> tuple[tuple[str, str], ...]:
        """Fingerprint the generated-cache files the captured tree holds open.

        CRIU reopens these by path on restore, so a JIT cache that rotates
        between capture and restore fails the restore permanently. Recording
        them lets restore fail early and name the file that changed. Files
        inside the artifact are excluded: they belong to the snapshot itself.
        Deleted targets are excluded too, because CRIU remaps those links.
        """
        prefixes = _generated_cache_prefixes()
        artifact_prefix = f"{os.path.abspath(artifact)}{os.sep}"
        candidates: set[str] = set()
        for pid in process_tree:
            for target in fd_targets(pid):
                if target.endswith(" (deleted)") or target.startswith(artifact_prefix):
                    continue
                if target.endswith(".lock") or target.startswith(prefixes):
                    candidates.add(target)
        recorded = (
            (
                path,
                _CACHE_LOCKED
                if path.endswith(".lock")
                else cache_fingerprint(Path(path)),
            )
            for path in sorted(candidates)
        )
        return tuple(
            (path, fingerprint)
            for path, fingerprint in recorded
            if fingerprint is not None
        )

    def inventory(
        self, root_pid: int, artifact: Path, work_dir: Path, *, portable: bool = False
    ) -> ProcessInventory:
        process_tree = self._tree_pids(root_pid)
        cuda_rows = self._cuda_process_rows()
        cuda_holders = tuple(
            pid for pid in self._cuda_pids(cuda_rows) if pid in process_tree
        )
        if not cuda_holders:
            raise SnapshotCreateError("snapshot tree has no CUDA-holding process")
        io_uring_pids, socket_owners = self._descriptor_inventory(process_tree)
        if io_uring_pids:
            raise SnapshotCreateError(
                "snapshot tree owns io_uring state that CRIU cannot dump; set "
                "kernel.io_uring_disabled=1 before starting an unprivileged "
                "vLLM process, or use =2 to disable it host-wide "
                f"(pids: {', '.join(map(str, io_uring_pids))})"
            )
        _validate_tcp_connections(self._tcp_records(), socket_owners)
        gpu_uuid = self._gpu_uuid_for_pids(cuda_holders, cuda_rows)
        generated_files: tuple[GeneratedFile, ...]
        external_cache_files: tuple[tuple[str, str], ...]
        if portable:
            # A portable artifact carries every file itself, so restore
            # verifies the copies it materializes and needs no fingerprints
            # of what the host happens to hold.
            generated_files = collect_generated_files(
                process_tree,
                artifact,
                work_dir,
                _generated_cache_prefixes(),
            )
            external_cache_files = ()
        else:
            generated_files = ()
            external_cache_files = self._external_cache_files(process_tree, artifact)
        return ProcessInventory(
            root_pid=root_pid,
            process_tree=process_tree,
            cuda_holders=cuda_holders,
            gpu_uuid=gpu_uuid,
            external_cache_files=external_cache_files,
            generated_files=generated_files,
        )

    def _gpu_uuid_for_pids(self, pids: tuple[int, ...], rows: tuple[str, ...]) -> str:
        wanted = set(pids)
        matches: set[str] = set()
        try:
            for line in rows:
                pid, gpu_uuid = (item.strip() for item in line.split(",", 1))
                if int(pid) in wanted:
                    matches.add(gpu_uuid)
        except (TypeError, ValueError) as error:
            raise SnapshotCreateError(
                "could not identify the GPU used by the snapshot process tree"
            ) from error
        if len(matches) != 1:
            raise SnapshotCreateError(
                "snapshot process tree must use exactly one identifiable GPU"
            )
        return matches.pop()

    def _criu(
        self,
        action: str,
        artifact: Path,
        arguments: list[str],
        work_dir: Path,
        *,
        ns_last_pid: int | None = None,
    ) -> PortablePidns | None:
        if self.plugin_dir is None:
            raise RuntimeError("CRIU_CUDA_PLUGIN_DIR is required")
        cuda_checkpoint_dir = Path(_resolve_command_path(self.cuda_checkpoint)).parent
        base_path = os.environ.get("PATH", "")
        fd_map = str(artifact.absolute() / "ignored-nvidia-fds.tsv")
        env_args = [
            "-u",
            "CUDA_VISIBLE_DEVICES",
            f"PATH={cuda_checkpoint_dir}:{base_path}"
            if base_path
            else f"PATH={cuda_checkpoint_dir}",
            f"VLLM_SNAPSHOT_IGNORED_FD_MAP={fd_map}",
            f"RIG_CRIU_IGNORED_FD_MAP={fd_map}",
        ]
        privileged = self._privileged()
        criu_command = [
            _resolve_command_path(self.criu),
            action,
            "-L",
            os.path.abspath(self.plugin_dir),
            *arguments,
        ]
        try:
            if ns_last_pid is not None:
                return PortablePidns.restore(
                    criu_command,
                    env_args=env_args,
                    privileged=privileged,
                    ns_last_pid=ns_last_pid,
                    timeout_s=self.timeout_s,
                )
            self._run([*privileged, "env", *env_args, *criu_command])
            return None
        except PidnsError as error:
            raise SnapshotRestoreError(str(error)) from error
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            self._log_criu_diagnostics(error, action, work_dir)
            raise

    def _log_criu_diagnostics(
        self,
        error: subprocess.CalledProcessError | subprocess.TimeoutExpired,
        action: str,
        work_dir: Path,
    ) -> None:
        def bounded(value: str | bytes) -> str:
            if isinstance(value, bytes):
                return value[-_CRIU_DIAGNOSTIC_LIMIT:].decode(errors="replace")
            return value[-_CRIU_DIAGNOSTIC_LIMIT:]

        for name in ("stdout", "stderr"):
            value = getattr(error, name, None)
            if value:
                logger.error("CRIU %s (tail):\n%s", name, bounded(value))

        # CRIU resolves the relative --log-file against --work-dir.
        log_path = work_dir / f"{action}.log"
        try:
            result = self._run(
                [
                    *self._privileged(),
                    "tail",
                    "-c",
                    str(_CRIU_DIAGNOSTIC_LIMIT),
                    "--",
                    str(log_path),
                ],
                timeout=5,
            )
            if result.stdout:
                logger.error("CRIU %s.log (tail):\n%s", action, bounded(result.stdout))
        except BaseException as diagnostic_error:
            logger.error(
                "CRIU %s.log unavailable: %s",
                action,
                bounded(_error_detail(diagnostic_error)),
            )

    def _record_child_log_size(self, artifact: Path, work_dir: Path) -> None:
        child_log = work_dir / "child.log"
        size_path = artifact / "child.log.snapshot-size"
        payload = f"{child_log.stat().st_size}\n".encode()
        descriptor = os.open(
            size_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())

    def _link_remap_names(self) -> set[str]:
        try:
            entries = tuple(self.shm_dir.iterdir())
        except OSError as error:
            raise SnapshotCreateError(
                f"could not inventory CRIU link remaps in {self.shm_dir}: "
                f"{_error_detail(error)}"
            ) from error
        return {
            path.name
            for path in entries
            if path.name.startswith("link_remap.")
            and path.name.removeprefix("link_remap.").isdigit()
        }

    def _capture_link_remaps(self, artifact: Path, names: set[str]) -> None:
        if not names:
            return
        destination_dir = artifact / "link-remaps"
        destination_dir.mkdir(mode=0o700)
        for name in sorted(names):
            source = self.shm_dir / name
            source_fd = os.open(
                source,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            )
            try:
                metadata = os.fstat(source_fd)
                if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid():
                    raise SnapshotCreateError(f"invalid CRIU link remap: {source}")
                destination_fd = os.open(
                    destination_dir / name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                )
                with os.fdopen(destination_fd, "wb") as destination:
                    with os.fdopen(os.dup(source_fd), "rb") as contents:
                        shutil.copyfileobj(contents, destination)
                    destination.flush()
                    os.fsync(destination.fileno())
            finally:
                os.close(source_fd)
            source.unlink()

    def _rollback_link_remaps(self, created: dict[str, tuple[int, int]]) -> None:
        for name, identity in created.items():
            target = self.shm_dir / name
            try:
                metadata = target.lstat()
            except FileNotFoundError:
                continue
            if (metadata.st_dev, metadata.st_ino) == identity:
                target.unlink()

    def _restore_link_remaps(self, artifact: Path) -> dict[str, tuple[int, int]]:
        source_dir = artifact / "link-remaps"
        if not source_dir.exists():
            return {}
        created: dict[str, tuple[int, int]] = {}
        try:
            for source in sorted(source_dir.iterdir()):
                if (
                    not source.name.startswith("link_remap.")
                    or not source.name.removeprefix("link_remap.").isdigit()
                    or source.is_symlink()
                    or not source.is_file()
                ):
                    raise SnapshotRestoreError(f"invalid saved link remap: {source}")
                payload = source.read_bytes()
                target = self.shm_dir / source.name
                try:
                    descriptor = os.open(
                        target,
                        os.O_WRONLY
                        | os.O_CREAT
                        | os.O_EXCL
                        | getattr(os, "O_NOFOLLOW", 0),
                        0o600,
                    )
                except FileExistsError as error:
                    try:
                        descriptor = os.open(
                            target,
                            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
                        )
                    except OSError:
                        raise SnapshotRestoreError(
                            f"conflicting CRIU link remap exists: {target}"
                        ) from error
                    with os.fdopen(descriptor, "rb") as existing:
                        metadata = os.fstat(existing.fileno())
                        if (
                            not stat.S_ISREG(metadata.st_mode)
                            or metadata.st_uid != os.getuid()
                            or existing.read() != payload
                        ):
                            raise SnapshotRestoreError(
                                f"conflicting CRIU link remap exists: {target}"
                            ) from error
                    continue
                metadata = os.fstat(descriptor)
                created[source.name] = (metadata.st_dev, metadata.st_ino)
                with os.fdopen(descriptor, "wb") as output:
                    output.write(payload)
                    output.flush()
                    os.fsync(output.fileno())
        except BaseException:
            self._rollback_link_remaps(created)
            raise
        return created

    def _reset_child_log(self, work_dir: Path, artifact: Path) -> None:
        size_path = artifact / "child.log.snapshot-size"
        descriptor = os.open(
            size_path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
        with os.fdopen(descriptor, "r") as source:
            size = int(source.read().strip())
        if size < 0:
            raise SnapshotRestoreError("captured child log size is invalid")

        child_log = work_dir / "child.log"
        descriptor = os.open(
            child_log,
            os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0),
        )
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size < size:
                raise SnapshotRestoreError("captured child log is invalid")
            os.ftruncate(descriptor, size)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def dump(
        self,
        artifact: Path,
        work_dir: Path,
        inventory: ProcessInventory,
        *,
        portable: bool = False,
    ) -> tuple[SnapshotAttachment, ...]:
        images = artifact / "images"
        images.mkdir(mode=0o700)
        fd_map = artifact / "ignored-nvidia-fds.tsv"
        fd_map.touch(mode=0o600)
        remaps_before = self._link_remap_names()
        try:
            self._criu(
                "dump",
                artifact,
                [
                    "--tree",
                    str(inventory.root_pid),
                    "--images-dir",
                    str(images),
                    "--work-dir",
                    str(work_dir),
                    "--log-file",
                    "dump.log",
                    *_COMMON_CRIU_OPTIONS,
                ],
                work_dir,
            )
            self._capture_link_remaps(
                artifact,
                self._link_remap_names() - remaps_before,
            )
            if portable:
                attachments = capture_attachments(artifact, inventory.generated_files)
            else:
                attachments = []
        except BaseException as primary:
            try:
                remaps_after = self._link_remap_names()
            except BaseException as cleanup_error:
                raise SnapshotCreateError(
                    f"snapshot dump failed: {_error_detail(primary)}; "
                    "remap cleanup inventory failed: "
                    f"{_error_detail(cleanup_error)}"
                ) from primary
            for name in remaps_after - remaps_before:
                (self.shm_dir / name).unlink(missing_ok=True)
            raise
        self._record_child_log_size(artifact, work_dir)
        return tuple(attachments)

    def verify_dead(self, inventory: ProcessInventory) -> None:
        process = self._children.get(inventory.root_pid)
        if process is not None:
            process.wait(timeout=10)
        for pid in inventory.process_tree:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue
            raise SnapshotCreateError(f"process survived CRIU dump: {pid}")
        self._children.pop(inventory.root_pid, None)

    def _version(self, command: list[str]) -> str:
        try:
            result = self._run(command, timeout=10)
        except subprocess.CalledProcessError as error:
            return (error.stdout or error.stderr).splitlines()[0]
        return result.stdout.splitlines()[0] if result.stdout else "unknown"

    def _plugin_identity(self) -> tuple[tuple[str, str], ...]:
        if self.plugin_dir is None:
            return ()
        return tuple(
            (f"snapshot_plugin_sha256:{path.name}", sha256_file(path))
            for path in sorted(self.plugin_dir.glob("*.so"))
        )

    def _torch_identity(self) -> tuple[str, str]:
        torch_version = importlib.metadata.version("torch")
        torch_spec = importlib.util.find_spec("torch")
        locations = torch_spec.submodule_search_locations if torch_spec else None
        if not locations:
            raise RuntimeError("installed torch package could not be located")
        version_path = Path(next(iter(locations))) / "version.py"
        # Parse the version file rather than importing torch: snapshot create's
        # CLI path stays import-light (vllm/entrypoints/cli/snapshot.py).
        syntax = ast.parse(version_path.read_text(), filename=str(version_path))
        cuda_runtime = ""
        for statement in syntax.body:
            target = None
            value = None
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                target = statement.targets[0]
                value = statement.value
            elif isinstance(statement, ast.AnnAssign):
                target = statement.target
                value = statement.value
            if isinstance(target, ast.Name) and target.id == "cuda" and value:
                parsed = ast.literal_eval(value)
                cuda_runtime = str(parsed or "")
                break
        return torch_version, cuda_runtime

    def _gpu_identity(self, gpu_uuid: str) -> tuple[str, str, str]:
        output = self._run(
            [
                self.nvidia_smi,
                "--query-gpu=name,uuid,driver_version",
                "--format=csv,noheader,nounits",
                f"--id={gpu_uuid}",
            ]
        ).stdout.strip()
        name, uuid, driver = (item.strip() for item in output.split(",", 2))
        return name, normalize_gpu_uuid(uuid), driver

    def visible_gpu_uuids(self) -> tuple[str, ...]:
        """Return visible GPU UUIDs sorted by PCI bus ID."""
        output = self._run(
            [
                self.nvidia_smi,
                "--query-gpu=pci.bus_id,uuid",
                "--format=csv,noheader",
            ]
        ).stdout
        entries: list[tuple[str, str]] = []
        for line in output.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            bus_id, separator, raw_uuid = stripped.partition(",")
            bus_id = bus_id.strip()
            raw_uuid = raw_uuid.strip()
            if not separator or not bus_id or not raw_uuid:
                raise RuntimeError(
                    f"unexpected nvidia-smi GPU inventory line: {stripped}"
                )
            entries.append((bus_id.lower(), normalize_gpu_uuid(raw_uuid)))
        entries.sort(key=lambda item: item[0])
        return tuple(uuid for _bus_id, uuid in entries)

    def gpu_index(self, gpu_uuid: str) -> int:
        """Return the NVML device index for a visible GPU UUID."""
        output = self._run(
            [
                self.nvidia_smi,
                "--query-gpu=index",
                "--format=csv,noheader",
                f"--id={gpu_uuid}",
            ]
        ).stdout.strip()
        try:
            index = int(output)
        except ValueError as error:
            raise RuntimeError(
                f"unexpected nvidia-smi GPU index for {gpu_uuid}: {output!r}"
            ) from error
        if index < 0:
            raise RuntimeError(
                f"unexpected nvidia-smi GPU index for {gpu_uuid}: {output!r}"
            )
        return index

    def _artifact_bytes(self, workdir: Path) -> int:
        return sum(path.stat().st_size for path in workdir.rglob("*") if path.is_file())

    def _environment_identity(self) -> tuple[tuple[str, str], ...]:
        prefixes = ("VLLM_", "CUDA_", "NCCL_", "TORCH_", "TRITON_")
        environment = os.environ.copy()
        environment.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        environment.setdefault("NCCL_IB_DISABLE", "1")
        selected = tuple(
            sorted(
                (key, hashlib.sha256(key.encode() + b"\0" + value.encode()).hexdigest())
                for key, value in environment.items()
                if key.startswith(prefixes)
                and key not in {"VLLM_API_KEY", "VLLM_SNAPSHOT_TIMEOUT_S"}
            )
        )
        return selected + self._plugin_identity()

    def make_manifest(
        self,
        args: argparse.Namespace,
        engine_argv: tuple[str, ...],
        inventory: ProcessInventory,
        oracle: Oracle,
        artifact: Path,
        attachments: tuple[SnapshotAttachment, ...] = (),
        *,
        work_dir: Path | None = None,
        cleanup_work_dir: bool = False,
    ) -> SnapshotManifest:
        if work_dir is None:
            work_dir = Path(os.path.abspath(artifact))
        identity = self.current_identity(inventory.gpu_uuid)
        gpu_inventory = self.visible_gpu_uuids()
        redacted_argv = list(engine_argv)
        redact_api_keys = False
        for index, argument in enumerate(redacted_argv):
            option, separator, _ = argument.partition("=")
            normalized_option = option.replace("_", "-")
            # Parsed argv can contain unambiguous long-option abbreviations.
            if len(normalized_option) > 2 and "--api-key".startswith(normalized_option):
                redact_api_keys = not separator
                if separator:
                    redacted_argv[index] = f"{option}=***"
            elif len(normalized_option) > 2 and "--hf-token".startswith(
                normalized_option
            ):
                if separator:
                    redacted_argv[index] = f"{option}=***"
                elif index + 1 < len(redacted_argv):
                    redacted_argv[index + 1] = "***"
                redact_api_keys = False
            elif argument.startswith("-"):
                redact_api_keys = False
            elif redact_api_keys:
                redacted_argv[index] = "***"
        engine_argv = tuple(redacted_argv)
        revision = str(getattr(args, "revision", None) or "")
        tokenizer_revision = str(getattr(args, "tokenizer_revision", None) or revision)
        source_model = str(getattr(args, "model_tag", None) or args.model)
        from vllm.config.model import get_served_model_name

        served_model_name = get_served_model_name(
            source_model, getattr(args, "served_model_name", None)
        )
        return SnapshotManifest(
            schema_version=1,
            boundary="post-engine-init-reloadable-state-released",
            created_at=datetime.now(UTC).isoformat(),
            artifact_bytes=self._artifact_bytes(artifact),
            portable=bool(getattr(args, "portable", False)),
            work_dir=str(work_dir),
            cleanup_work_dir=cleanup_work_dir,
            **identity.model_dump(),
            model=source_model,
            served_model_name=str(served_model_name),
            model_revision=revision,
            tokenizer_revision=tokenizer_revision,
            engine_argv=engine_argv,
            gpu_inventory=gpu_inventory,
            process_tree=inventory.process_tree,
            cuda_holders=inventory.cuda_holders,
            external_cache_files=inventory.external_cache_files,
            attachments=attachments,
            oracle_token_ids=oracle.token_ids,
            oracle_text=oracle.text,
            oracle_sampled_token_logprob=oracle.sampled_token_logprob,
        )

    def publish(self, artifact: Path, manifest: SnapshotManifest) -> None:
        write_manifest_atomic(artifact, manifest)
        _fsync_directory(artifact.parent)

    def current_identity(self, gpu_uuid: str) -> SnapshotRuntimeIdentity:
        gpu_name, gpu_uuid, driver_version = self._gpu_identity(gpu_uuid)
        torch_version, cuda_runtime = self._torch_identity()
        host_id = Path("/etc/machine-id").read_text().strip()
        return SnapshotRuntimeIdentity(
            vllm_version=importlib.metadata.version("vllm"),
            python_version=platform.python_version(),
            torch_version=torch_version,
            cuda_runtime=cuda_runtime,
            driver_version=driver_version,
            criu_version=self._version([self.criu, "--version"]),
            cuda_checkpoint_sha256=sha256_file(Path(self.cuda_checkpoint)),
            kernel_release=platform.release(),
            host_id=host_id,
            gpu_name=gpu_name,
            gpu_uuid=gpu_uuid,
            environment=self._environment_identity(),
        )

    def _read_restored_pid(self, pidfile: Path) -> int:
        try:
            payload = self._run([*self._privileged(), "cat", str(pidfile)]).stdout
        except Exception as error:
            raise SnapshotRestoreError("restored PID file is missing") from error
        match = re.fullmatch(r"([1-9][0-9]{0,9})\n?", payload)
        if match is None:
            raise SnapshotRestoreError("restored PID file is invalid")
        restored_pid = int(match.group(1))
        if restored_pid > 2**31 - 1:
            raise SnapshotRestoreError("restored PID file is invalid")
        return restored_pid

    def _process_state(self, pid: int) -> tuple[int, int, int, int]:
        payload = (Path("/proc") / str(pid) / "stat").read_text()
        command_end = payload.rfind(")")
        fields = payload[command_end + 2 :].split()
        if command_end < 0 or len(fields) < 20:
            raise ValueError(f"invalid process state for PID {pid}")
        return (int(fields[1]), int(fields[2]), int(fields[3]), int(fields[19]))

    def _process_states(self) -> dict[int, tuple[int, int, int, int]]:
        states: dict[int, tuple[int, int, int, int]] = {}
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                states[pid] = self._process_state(pid)
            except (OSError, ValueError):
                continue
        return states

    def _process_command(self, pid: int) -> tuple[str, ...]:
        payload = (Path("/proc") / str(pid) / "cmdline").read_bytes()
        return tuple(
            os.fsdecode(argument) for argument in payload.split(b"\0") if argument
        )

    def _pidfd_open(self, pid: int) -> int:
        pidfd_open = getattr(os, "pidfd_open", None)
        if not callable(pidfd_open):
            raise SnapshotRestoreError("snapshot requires Linux pidfd support")
        return pidfd_open(pid)

    def _pidfd_exited(self, pidfd: int) -> bool:
        poller = select.poll()
        poller.register(pidfd, select.POLLIN | select.POLLHUP | select.POLLERR)
        return any(self._pidfd_event_is_exit(event) for _fd, event in poller.poll(0))

    def _pidfd_event_is_exit(self, event: int) -> bool:
        if event & (select.POLLERR | select.POLLNVAL):
            raise SnapshotRestoreError("restored process pidfd poll failed")
        return bool(event & (select.POLLIN | select.POLLHUP))

    def _reserved_restore_pids(
        self, artifact: Path, process_tree: tuple[int, ...]
    ) -> set[int]:
        """Collect captured PIDs and CRIU thread TIDs (`core-<tid>.img`)."""
        images_dir = artifact / "images"
        if images_dir.is_symlink():
            raise SnapshotRestoreError(
                f"snapshot images directory is a symlink: {images_dir}"
            )
        reserved = set(process_tree)
        if not images_dir.exists():
            return reserved
        try:
            for entry in images_dir.iterdir():
                name = entry.name
                if (
                    name.startswith("core-")
                    and name.endswith(".img")
                    and (tid := name[5:-4]).isascii()
                    and tid.isdigit()
                ):
                    reserved.add(int(tid))
        except OSError as error:
            raise SnapshotRestoreError(
                f"could not read snapshot images directory: {error}"
            ) from error
        return reserved

    def _pin_restored_tree(
        self,
        work_dir: Path,
        process_tree: tuple[int, ...],
        cuda_holders: tuple[int, ...],
        *,
        pidns: PortablePidns | None = None,
    ) -> int:
        if not cuda_holders or not set(cuda_holders).issubset(process_tree):
            raise SnapshotRestoreError(
                "captured CUDA holders are outside the captured process tree"
            )
        mapped: dict[int, int] = {}
        if pidns is not None:
            try:
                process_tree, cuda_holders, mapped = pidns.resolve_tree(
                    process_tree, cuda_holders
                )
            except PidnsError as error:
                raise SnapshotRestoreError(str(error)) from error
        root_pid = process_tree[0]
        expected_pids = set(process_tree)
        expected_cuda_holders = set(cuda_holders)
        if root_pid in self._restored_processes:
            raise SnapshotRestoreError("restored PID already has a pinned transaction")
        handles: list[tuple[int, int]] = []
        try:
            for pid in process_tree:
                handles.append((pid, self._pidfd_open(pid)))
            handles_by_pid = dict(handles)
            if any(self._pidfd_exited(pidfd) for _pid, pidfd in handles):
                raise SnapshotRestoreError(
                    "restored process exited during verification"
                )

            root_state = self._process_state(root_pid)
            if root_state[1:3] != (root_pid, root_pid):
                raise SnapshotRestoreError(
                    "restored root is not the session and process-group leader"
                )
            command = self._process_command(root_pid)
            release_file = str(work_dir / "release.json")
            if not any(
                command[index : index + 2] == ("-m", "vllm.snapshot.server")
                for index in range(len(command) - 1)
            ) or not any(
                # The argv froze the create-side spelling, which may carry
                # ".." segments the manifest backfill resolves away.
                command[index : index + 2] == ("--release-file", release_file)
                or (
                    command[index : index + 1] == ("--release-file",)
                    and os.path.normpath(command[index + 1])
                    == os.path.normpath(release_file)
                )
                for index in range(len(command) - 1)
            ):
                raise SnapshotRestoreError(
                    "restored root command does not match the snapshot barrier"
                )
            if self._process_state(root_pid) != root_state:
                raise SnapshotRestoreError("restored PID changed during verification")
            if self._pidfd_exited(handles[0][1]):
                raise SnapshotRestoreError("restored root exited during verification")

            first_states = (
                {pid: self._process_state(pid) for pid in process_tree}
                if pidns is not None
                else self._process_states()
            )
            live_session = {
                pid for pid, state in first_states.items() if state[2] == root_pid
            }
            if not expected_cuda_holders.issubset(live_session):
                raise SnapshotRestoreError(
                    "restored session is missing captured CUDA holders"
                )
            if live_session != expected_pids:
                raise SnapshotRestoreError(
                    "restored session does not match the captured process tree"
                )
            if first_states[root_pid] != root_state:
                raise SnapshotRestoreError("restored PID changed during verification")
            for pid in process_tree[1:]:
                state = first_states[pid]
                pidfd = handles_by_pid[pid]
                if self._process_state(pid) != state or self._pidfd_exited(pidfd):
                    raise SnapshotRestoreError(
                        "restored process tree changed during verification"
                    )

            if pidns is not None:
                pidns.verify_stable(mapped)
            else:
                second_states = self._process_states()
                second_session = {
                    pid for pid, state in second_states.items() if state[2] == root_pid
                }
                if second_session != expected_pids or any(
                    second_states[pid] != first_states[pid] for pid in process_tree
                ):
                    raise SnapshotRestoreError(
                        "restored process tree changed during verification"
                    )
            if any(self._pidfd_exited(pidfd) for _pid, pidfd in handles):
                raise SnapshotRestoreError(
                    "restored process exited during verification"
                )
        except BaseException as error:
            _close_pidfds(handles)
            if isinstance(error, PidnsError):
                raise SnapshotRestoreError(str(error)) from error
            if isinstance(error, SnapshotRestoreError) or not isinstance(
                error, Exception
            ):
                raise
            raise SnapshotRestoreError(
                "restored process tree could not be pinned"
            ) from error
        self._restored_processes[root_pid] = tuple(handles)
        if pidns is not None:
            self._restored_namespaces[root_pid] = pidns
        return root_pid

    def _abort_failed_restore(
        self,
        work_dir: Path,
        root_pid: int | None,
        staged_remaps: dict[str, tuple[int, int]],
        materialized: list[Path],
        primary: BaseException,
        *,
        pidns: PortablePidns | None = None,
    ) -> NoReturn:
        secondary: list[str] = []
        try:
            _write_json_atomic(
                work_dir / "release.json", {"release": False}, overwrite=True
            )
        except BaseException as error:
            secondary.append(f"abort marker failed: {_error_detail(error)}")
        # The marker above is only a request. Terminate and wait for the tree we
        # own, before releasing the shared state it may still be using. A tree
        # that could not be pinned is not ours to signal unless it lives in our
        # private restore PID namespace.
        if root_pid is not None and root_pid in self._restored_processes:
            try:
                self.cleanup(root_pid)
            except BaseException as error:
                secondary.append(f"restore cleanup failed: {_error_detail(error)}")
        elif pidns is not None:
            try:
                pidns.terminate(self.timeout_s)
            except BaseException as error:
                secondary.append(
                    f"restore PID namespace cleanup failed: {_error_detail(error)}"
                )
        if pidns is not None:
            with suppress(OSError):
                (work_dir / "restored.pid").unlink(missing_ok=True)
        try:
            self._rollback_link_remaps(staged_remaps)
        except BaseException as error:
            secondary.append(f"remap rollback failed: {_error_detail(error)}")
        try:
            secondary.extend(
                f"attachment rollback failed: {detail}"
                for detail in rollback_attachments(materialized)
            )
        except BaseException as error:
            secondary.append(f"attachment rollback failed: {_error_detail(error)}")
        if not isinstance(primary, Exception):
            raise primary
        if secondary:
            raise SnapshotRestoreError(
                f"snapshot restore failed: {_error_detail(primary)}; "
                + "; ".join(secondary)
            ) from primary
        raise primary

    def _verify_external_cache_files(self, manifest: SnapshotManifest) -> None:
        """Reject a rotated generated cache before CRIU reopens it by path.

        Like the PID probe above this reports a stale host early rather than
        guarding it: CRIU stays authoritative for a cache replaced afterwards.
        """
        for path, fingerprint in manifest.external_cache_files:
            target = Path(path)
            if not target.is_file():
                raise SnapshotRestoreError(
                    f"external cache file vanished since capture: {path}; "
                    f"{_CACHE_REMEDY}"
                )
            if fingerprint in (_CACHE_LOCKED, _CACHE_UNREADABLE):
                continue
            try:
                current = sha256_file(target)
            except OSError as error:
                raise SnapshotRestoreError(
                    f"external cache file is unreadable since capture: {path}; "
                    f"{_CACHE_REMEDY}"
                ) from error
            if current != fingerprint:
                raise SnapshotRestoreError(
                    f"external cache file changed since capture: {path}; "
                    f"{_CACHE_REMEDY}"
                )

    def _prepare_restore_work_dir(self, manifest: SnapshotManifest) -> Path:
        """The directory a restore's control files and logs live in.

        The manifest is the only source for the path. An existing directory
        must be private, and this restore's transaction files replace
        whatever an earlier run left in them, so the work directory can be
        reused once its previous restored tree stops.
        """
        work_dir = Path(manifest.work_dir)
        if work_dir.is_symlink():
            raise SnapshotRestoreError(f"snapshot work dir is a symlink: {work_dir}")
        if not work_dir.exists():
            try:
                # Like create_work_dir: no directory under an ancestor
                # another user can replace.
                validate_artifact_root(work_dir, creating=True)
                work_dir.mkdir(mode=0o700)
            except SnapshotSecurityError as error:
                raise SnapshotRestoreError(str(error)) from error
            except OSError as error:
                raise SnapshotRestoreError(
                    f"snapshot work dir cannot be created: {work_dir}: {error}"
                ) from error
        else:
            try:
                validate_artifact_root(work_dir, creating=False)
            except SnapshotSecurityError as error:
                raise SnapshotRestoreError(
                    f"snapshot work dir is not a private directory: {work_dir}"
                ) from error
        return work_dir

    def restore(
        self,
        artifact: Path,
        manifest: SnapshotManifest,
        *,
        device_map: DeviceMap | None = None,
    ) -> int:
        if not manifest.portable:
            # This is necessarily a best-effort TOCTOU check. CRIU restore and the
            # rollback below remain authoritative if a PID is claimed after it.
            for pid in manifest.process_tree:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    continue
                except PermissionError:
                    pass
                except Exception as error:
                    raise SnapshotRestoreError(
                        f"captured PID availability probe failed: {pid}"
                    ) from error
                raise SnapshotRestoreError(f"captured PID is already occupied: {pid}")
        expected_root_pid = manifest.process_tree[0]
        staged_remaps: dict[str, tuple[int, int]] = {}
        work_dir = self._prepare_restore_work_dir(manifest)
        ns_last_pid: int | None = None
        if manifest.portable:
            try:
                ns_last_pid = choose_namespace_pid(
                    self._reserved_restore_pids(artifact, manifest.process_tree)
                )
            except (OSError, ValueError) as error:
                raise SnapshotRestoreError(str(error)) from error
        (work_dir / "release.json").unlink(missing_ok=True)
        (work_dir / "restored.pid").unlink(missing_ok=True)
        pidfile = work_dir / "restored.pid"
        # Before any state changes: a failure here rolls back only the
        # files materialization wrote, with no abort marker.
        try:
            materialized = materialize_attachments(artifact, manifest.attachments)
        except BaseException as error:
            raise SnapshotRestoreError(str(error)) from error
        try:
            self._verify_external_cache_files(manifest)
            self._reset_child_log(work_dir, artifact)
        except BaseException as error:
            leftovers = rollback_attachments(materialized)
            if leftovers:
                raise SnapshotRestoreError(
                    f"{error}; attachments left behind: {', '.join(leftovers)}"
                ) from error
            raise
        device_map_options = (
            ["--plugin-option", f"{CRIU_PLUGIN_OPTION}={device_map.option}"]
            if device_map is not None
            else []
        )
        pidns: PortablePidns | None = None
        pinned_root_pid: int | None = None
        try:
            (work_dir / "restore.log").unlink(missing_ok=True)
            staged_remaps = self._restore_link_remaps(artifact)
            restore_args = [
                "--images-dir",
                str(artifact.absolute() / "images"),
                "--work-dir",
                str(work_dir),
                "--log-file",
                "restore.log",
                *_COMMON_CRIU_OPTIONS,
                *device_map_options,
                "--restore-detached",
                "--pidfile",
                str(pidfile),
            ]
            pidns = (
                self._criu(
                    "restore", artifact, restore_args, work_dir, ns_last_pid=ns_last_pid
                )
                if ns_last_pid is not None
                else self._criu("restore", artifact, restore_args, work_dir)
            )
            if manifest.portable and pidns is None:
                raise SnapshotRestoreError(
                    "portable restore did not create a PID namespace"
                )
            # Pin before reading the PID file so a failure cannot orphan the tree.
            if pidns is not None:
                pinned_root_pid = self._pin_restored_tree(
                    work_dir, manifest.process_tree, manifest.cuda_holders, pidns=pidns
                )
            else:
                self._pin_restored_tree(
                    work_dir, manifest.process_tree, manifest.cuda_holders
                )
                pinned_root_pid = expected_root_pid
            if self._read_restored_pid(pidfile) != expected_root_pid:
                raise SnapshotRestoreError(
                    "restored PID does not match the captured process tree"
                )
            if pidns is not None:
                _write_bytes_atomic(
                    pidfile, f"{pinned_root_pid}\n".encode(), overwrite=True
                )
            restored_pid = pinned_root_pid
        except BaseException as error:
            self._abort_failed_restore(
                work_dir,
                pinned_root_pid,
                staged_remaps,
                materialized,
                error,
                pidns=pidns,
            )
        return restored_pid

    def release(
        self,
        work_dir: Path,
        host: str | None,
        port: int,
        *,
        target_gpu_index: int | None = None,
    ) -> None:
        if not 1 <= port <= 65535:
            raise SnapshotRestoreError(f"snapshot restore port is invalid: {port}")
        family = socket.AF_INET6 if host and ":" in host else socket.AF_INET
        with socket.socket(family=family, type=socket.SOCK_STREAM) as listener_probe:
            listener_probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                listener_probe.bind((host or "", port))
            except OSError as error:
                address = f"{host or '0.0.0.0'}:{port}"
                raise SnapshotRestoreError(
                    f"snapshot restore address is already in use: {address}"
                ) from error

        marker: dict[str, object] = {"release": True, "host": host, "port": port}
        if target_gpu_index is not None:
            marker["target_gpu_index"] = target_gpu_index
        _write_json_atomic(work_dir / "release.json", marker, overwrite=True)

    def _connect_host(self, host: str | None) -> str:
        if not host or host == "0.0.0.0":
            return "127.0.0.1"
        if host == "::":
            return "::1"
        return host

    def wait_listener(self, root_pid: int, host: str | None, port: int) -> None:
        deadline = time.monotonic() + self.timeout_s
        connect_host = self._connect_host(host)
        while time.monotonic() < deadline:
            try:
                with socket.create_connection((connect_host, port), timeout=1):
                    return
            except OSError as error:
                handles = self._restored_processes.get(root_pid)
                if handles is None or self._pidfd_exited(handles[0][1]):
                    raise SnapshotRestoreError(
                        "restored process exited before binding HTTP"
                    ) from error
                time.sleep(0.1)
        raise SnapshotRestoreError("restored HTTP listener did not become ready")

    def request_oracle(
        self, host: str | None, port: int, manifest: SnapshotManifest
    ) -> Oracle:
        connect_host = self._connect_host(host)
        url_host = f"[{connect_host}]" if ":" in connect_host else connect_host
        payload = json.dumps(
            {
                "model": manifest.served_model_name,
                "prompt": "The capital of France is",
                "min_tokens": 1,
                "max_tokens": 1,
                "temperature": 0,
                "seed": 0,
                "logprobs": 0,
                "return_token_ids": True,
            }
        ).encode()
        request = urllib.request.Request(
            f"http://{url_host}:{port}/v1/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.load(response)
        choice = body["choices"][0]
        try:
            return Oracle(
                token_ids=tuple(choice["token_ids"]),
                text=choice["text"],
                sampled_token_logprob=choice["logprobs"]["token_logprobs"][0],
            )
        except ValueError as error:
            raise SnapshotRestoreError(
                "snapshot HTTP canary must return exactly one finite token logprob"
            ) from error
        except (IndexError, KeyError, TypeError) as error:
            raise SnapshotRestoreError(
                "snapshot HTTP canary response is missing sampled token logprob"
            ) from error

    def cleanup(self, root_pid: int) -> None:
        handles = self._restored_processes.get(root_pid)
        if handles is None:
            raise SnapshotRestoreError("no pinned restore transaction for cleanup")
        pidns = self._restored_namespaces.get(root_pid)
        pidfd_send_signal = getattr(signal, "pidfd_send_signal", None)
        if not callable(pidfd_send_signal):
            raise SnapshotRestoreError("restored process cleanup is incomplete")
        try:
            for _pid, pidfd in handles:
                with suppress(ProcessLookupError):
                    pidfd_send_signal(pidfd, signal.SIGTERM, None, 0)
            time.sleep(min(0.5, self.timeout_s))
            if pidns is not None:
                pidns.close_arm_channel()
            for pidfd in (
                *(fd for _pid, fd in handles),
                *((pidns.stub_pidfd,) if pidns is not None else ()),
            ):
                with suppress(ProcessLookupError):
                    pidfd_send_signal(pidfd, signal.SIGKILL, None, 0)
        except BaseException as error:
            if pidns is not None:
                pidns.close_arm_channel()
                with suppress(OSError):
                    pidfd_send_signal(pidns.stub_pidfd, signal.SIGKILL, None, 0)
            if not isinstance(error, Exception):
                raise
            raise SnapshotRestoreError(
                f"restored process cleanup is incomplete: {_error_detail(error)}"
            ) from error

        poller = select.poll()
        pending = {pidfd for _pid, pidfd in handles}
        if pidns is not None:
            pending.add(pidns.stub_pidfd)
        for pidfd in pending:
            poller.register(pidfd, select.POLLIN | select.POLLHUP | select.POLLERR)
        deadline = time.monotonic() + self.timeout_s
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SnapshotRestoreError("restored process cleanup is incomplete")
            for pidfd, event in poller.poll(max(1, int(remaining * 1000))):
                if not self._pidfd_event_is_exit(event):
                    continue
                pending.discard(pidfd)
                with suppress(KeyError, OSError):
                    poller.unregister(pidfd)
        self._restored_processes.pop(root_pid)
        self._restored_namespaces.pop(root_pid, None)
        _close_pidfds(handles)
        if pidns is not None:
            pidns.close()

    def complete_restore(self, root_pid: int) -> None:
        handles = self._restored_processes.get(root_pid)
        if handles is None:
            raise SnapshotRestoreError("no pinned restore transaction to complete")
        pidns = self._restored_namespaces.get(root_pid)
        if pidns is not None:
            try:
                pidns.arm()
            except PidnsError as error:
                raise SnapshotRestoreError(str(error)) from error
        self._restored_processes.pop(root_pid, None)
        self._restored_namespaces.pop(root_pid, None)
        _close_pidfds(handles)
        if pidns is not None:
            pidns.close()

    def abort_create(self, root_pid: int) -> None:
        process = self._children.get(root_pid)
        if process is None:
            return
        with suppress(ProcessLookupError):
            os.killpg(root_pid, signal.SIGKILL)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired as error:
            raise SnapshotCreateError(
                f"snapshot child process group {root_pid} survived SIGKILL"
            ) from error
        self._children.pop(root_pid, None)
