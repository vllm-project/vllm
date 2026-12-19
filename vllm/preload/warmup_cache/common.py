# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared compiled-cache bundling and installation helpers."""

import fcntl
import io
import json
import os
import tarfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from vllm.preload.artifact_store import atomic_write_bytes

BUNDLE_LIMIT = 8 << 30


def _safe_path(value: str) -> PurePosixPath:
    if "\x00" in value:
        raise ValueError(f"unsafe cache path: {value!r}")
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe cache path: {value!r}")
    return path


def _ensure_no_symlink_escape(resolved_root: Path, destination: Path) -> None:
    current = resolved_root
    for part in destination.relative_to(resolved_root).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"symlinked cache path: {current}")
    resolved_dest = destination.resolve()
    if resolved_dest == resolved_root or not resolved_dest.is_relative_to(
        resolved_root
    ):
        raise ValueError(f"unsafe cache path: {destination}")


@contextmanager
def _file_lock(lock_path: Path | None) -> Generator[None]:
    if lock_path is None:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _relocate_group(data: bytes, directory: Path) -> bytes:
    """Point a Triton group's files at the directory it is installed in."""
    group = json.loads(data)
    if not isinstance(group, dict) or not isinstance(group.get("child_paths"), dict):
        raise ValueError("invalid Triton group metadata")
    relocated: dict[str, str] = {}
    for name, path in group["child_paths"].items():
        if not isinstance(name, str) or not isinstance(path, str):
            raise ValueError("invalid Triton group child path")
        relocated[name] = str(directory / _safe_path(PurePosixPath(path).name))
    group["child_paths"] = relocated
    return json.dumps(group).encode()


def _bundle(roots: dict[str, Path]) -> bytes | None:
    resolved_roots = {name: root.resolve() for name, root in roots.items()}
    output = io.BytesIO()
    total = 0
    count = 0
    with tarfile.open(fileobj=output, mode="w:") as archive:
        for root_name, root in resolved_roots.items():
            if not root.is_dir():
                continue
            nested_roots = tuple(
                other
                for other in resolved_roots.values()
                if other != root and root in other.parents
            )
            for path in sorted(root.rglob("*")):
                relative_path = path.relative_to(root)
                if (
                    path.is_symlink()
                    or not path.is_file()
                    or path.name.endswith((".lock", ".tmp"))
                    or any(
                        part.startswith("tmp.pid_") for part in relative_path.parts[:-1]
                    )
                    or any(other in path.parents for other in nested_roots)
                ):
                    continue
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    continue
                if total + stat.st_size > BUNDLE_LIMIT:
                    raise ValueError("compiled cache is too large")
                try:
                    data = path.read_bytes()
                except FileNotFoundError:
                    continue
                total += len(data)
                if total > BUNDLE_LIMIT:
                    raise ValueError("compiled cache is too large")
                relative = relative_path.as_posix()
                info = tarfile.TarInfo(f"{root_name}/{relative}")
                info.size, info.mode = len(data), 0o600
                info.mtime = stat.st_mtime_ns / 1e9
                archive.addfile(info, io.BytesIO(data))
                count += 1
    if not count:
        return None
    bundle = output.getvalue()
    if len(bundle) > BUNDLE_LIMIT:
        raise ValueError("compiled cache is too large")
    return bundle


def _install(
    bundle: bytes,
    roots: dict[str, Path],
    *,
    overwrite: bool = True,
    lock_path: Path | None = None,
) -> int:
    if len(bundle) > BUNDLE_LIMIT:
        raise ValueError("compiled cache bundle is too large")
    resolved_roots = {name: root.resolve() for name, root in roots.items()}
    with _file_lock(lock_path):
        verified: list[tuple[tarfile.TarInfo, Path]] = []
        total_size = 0
        with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:") as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    raise ValueError(f"unexpected compiled cache member: {member.name}")
                if member.size < 0:
                    raise ValueError(f"invalid compiled cache size: {member.name}")
                total_size += member.size
                if total_size > BUNDLE_LIMIT:
                    raise ValueError("compiled cache bundle is too large")
                root_name, sep, rel = member.name.partition("/")
                if not sep or root_name not in resolved_roots or not rel:
                    raise ValueError(f"unexpected compiled cache member: {member.name}")
                resolved_root = resolved_roots[root_name]
                destination = resolved_root / _safe_path(rel)
                _ensure_no_symlink_escape(resolved_root, destination)
                verified.append((member, destination))
            installed = 0
            for member, destination in verified:
                if not overwrite and destination.exists():
                    continue
                extracted = archive.extractfile(member)
                assert extracted is not None
                data = extracted.read()
                if destination.name.startswith("__grp__") and (
                    member.name.startswith("triton-cache/")
                    or (
                        member.name.startswith(("vllm-cache/", "inductor-cache/"))
                        and destination.suffix == ".json"
                    )
                ):
                    data = _relocate_group(data, destination.parent)
                atomic_write_bytes(
                    destination,
                    data,
                    mtime_ns=int(member.mtime * 1e9) if member.mtime > 0 else None,
                )
                installed += 1
            return installed
