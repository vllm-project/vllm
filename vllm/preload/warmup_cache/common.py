# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared compiled-cache bundling and installation helpers."""

import io
import os
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

from vllm.preload.artifact_store import atomic_write_bytes

BUNDLE_LIMIT = 8 << 30

RootSpecs = Mapping[str, Path | str] | Sequence[tuple[str, Path | str]]


def _normalize_roots(roots: RootSpecs) -> list[tuple[str, Path]]:
    items = roots.items() if isinstance(roots, Mapping) else roots
    return [(name, Path(root)) for name, root in items]


def _safe_path(value: str) -> PurePosixPath:
    normalized = value.replace("\\", "/")
    parts = normalized.split("/")
    if normalized.startswith("/") or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"unsafe cache path: {value!r}")
    return PurePosixPath(*parts)


def _padded_tar_size(offset: int) -> int:
    end = offset + 2 * tarfile.BLOCKSIZE
    rem = end % tarfile.RECORDSIZE
    return end + (tarfile.RECORDSIZE - rem if rem else 0)


def _bundle_with_count(
    roots: RootSpecs,
    *,
    max_file_bytes: int | None = None,
    max_bundle_bytes: int = BUNDLE_LIMIT,
    skip_oversized: bool = False,
    ignore_os_errors: bool = False,
    preserve_modes: bool = False,
) -> tuple[bytes, int]:
    """Pack regular files under named `(prefix, root_dir)` pairs into a PAX tar."""
    root_pairs = _normalize_roots(roots)
    output = io.BytesIO()
    total = 0
    count = 0
    with tarfile.open(fileobj=output, mode="w:", format=tarfile.PAX_FORMAT) as archive:
        for root_name, root in root_pairs:
            if not root.is_dir():
                continue
            nested_roots = tuple(
                other
                for _, other in root_pairs
                if other != root and root in other.parents
            )
            for path in sorted(root.rglob("*")):
                if (
                    path.is_symlink()
                    or not path.is_file()
                    or path.name.endswith((".lock", ".tmp"))
                    or any(other in path.parents for other in nested_roots)
                ):
                    continue
                try:
                    stat = path.lstat()
                    if max_file_bytes is not None and stat.st_size > max_file_bytes:
                        continue
                    if total + stat.st_size > max_bundle_bytes:
                        if skip_oversized:
                            continue
                        raise ValueError("compiled cache is too large")
                    data = path.read_bytes()
                except OSError:
                    if ignore_os_errors:
                        continue
                    raise
                if max_file_bytes is not None and len(data) > max_file_bytes:
                    continue
                relative = path.relative_to(root).as_posix()
                info = tarfile.TarInfo(f"{root_name}/{relative}")
                info.size = len(data)
                info.mode = (stat.st_mode & 0o777) or 0o644 if preserve_modes else 0o600
                info.mtime = stat.st_mtime_ns / 1e9
                padded_payload = (
                    (len(data) + tarfile.BLOCKSIZE - 1) // tarfile.BLOCKSIZE
                ) * tarfile.BLOCKSIZE
                entry_bytes = len(info.tobuf(tarfile.PAX_FORMAT)) + padded_payload
                if (
                    total + len(data) > max_bundle_bytes
                    or _padded_tar_size(output.tell() + entry_bytes) > max_bundle_bytes
                ):
                    if skip_oversized:
                        continue
                    raise ValueError("compiled cache is too large")
                total += len(data)
                archive.addfile(info, io.BytesIO(data))
                count += 1
    bundle = output.getvalue()
    if not skip_oversized and len(bundle) > max_bundle_bytes:
        raise ValueError("compiled cache is too large")
    return bundle, count


def _bundle(
    roots: RootSpecs,
    *,
    max_file_bytes: int | None = None,
    max_bundle_bytes: int = BUNDLE_LIMIT,
    skip_oversized: bool = False,
    ignore_os_errors: bool = False,
    preserve_modes: bool = False,
) -> bytes | None:
    bundle, count = _bundle_with_count(
        roots,
        max_file_bytes=max_file_bytes,
        max_bundle_bytes=max_bundle_bytes,
        skip_oversized=skip_oversized,
        ignore_os_errors=ignore_os_errors,
        preserve_modes=preserve_modes,
    )
    return bundle if count else None


def _install(
    bundle: bytes | memoryview,
    roots: RootSpecs,
    *,
    max_file_bytes: int | None = None,
    max_bundle_bytes: int | None = None,
    overwrite: bool = True,
    preserve_mtimes: bool = True,
    preserve_modes: bool = False,
    strict: bool = True,
) -> tuple[int, int]:
    """Validate and atomically extract a cache bundle; return `(files, bytes)`."""
    root_map = dict(_normalize_roots(roots))
    real_roots = {name: os.path.realpath(root) for name, root in root_map.items()}
    verified: list[tuple[tarfile.TarInfo, Path, str]] = []
    planned_bytes = 0
    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                if strict:
                    raise ValueError(f"unexpected compiled cache member: {member.name}")
                continue
            if member.size < 0 or (
                max_file_bytes is not None and member.size > max_file_bytes
            ):
                if strict:
                    raise ValueError(
                        f"compiled cache member too large: {member.name} "
                        f"({member.size} B)"
                    )
                continue
            if member.name.startswith(("/", "\\")):
                if strict:
                    raise ValueError(f"unexpected compiled cache member: {member.name}")
                continue
            root_name, sep, rel = member.name.partition("/")
            if not sep or root_name not in root_map or not rel:
                if strict:
                    raise ValueError(f"unexpected compiled cache member: {member.name}")
                continue
            try:
                safe_rel = _safe_path(rel)
            except ValueError:
                if strict:
                    raise
                continue
            real_root = real_roots[root_name]
            destination = Path(os.path.realpath(root_map[root_name] / safe_rel))
            if not str(destination).startswith(real_root + os.sep):
                if strict:
                    raise ValueError(f"unsafe cache path: {member.name!r}")
                continue
            if not overwrite and os.path.lexists(destination):
                continue
            if (
                max_bundle_bytes is not None
                and planned_bytes + member.size > max_bundle_bytes
            ):
                if strict:
                    raise ValueError("compiled cache is too large")
                continue
            planned_bytes += member.size
            verified.append((member, destination, real_root))

        files_written = 0
        bytes_written = 0
        for member, destination, real_root in verified:
            if not overwrite and os.path.lexists(destination):
                continue
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            real_parent = os.path.realpath(destination.parent)
            if real_parent != real_root and not real_parent.startswith(
                real_root + os.sep
            ):
                if strict:
                    raise ValueError(f"unsafe cache path: {member.name!r}")
                continue
            data = extracted.read()
            atomic_write_bytes(
                destination,
                data,
                mtime_ns=int(member.mtime * 1e9) if preserve_mtimes else None,
            )
            if preserve_modes:
                os.chmod(destination, (member.mode & 0o777) or 0o644)
            files_written += 1
            bytes_written += len(data)
    return files_written, bytes_written
