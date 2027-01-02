# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared compiled-cache bundling and installation helpers."""

import errno
import io
import json
import os
import shutil
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

from vllm.preload.artifact_store import atomic_write_bytes

BUNDLE_LIMIT = 8 << 30


def _safe_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe cache path: {value!r}")
    return path


def _relocate_group(data: bytes, directory: Path) -> bytes:
    """Point a Triton group's files at the directory it is installed in."""
    group = json.loads(data)
    group["child_paths"] = {
        name: str(directory / _safe_path(PurePosixPath(path).name))
        for name, path in group["child_paths"].items()
    }
    return json.dumps(group).encode()


def _is_transient_cache_path(root_name: str, relative_parts: tuple[str, ...]) -> bool:
    """Return True for in-progress staging/temp directories inside a cache root."""
    dir_parts = relative_parts[:-1]
    if any(part.endswith(".tmp") for part in dir_parts):
        return True
    if root_name == "deepgemm-cache":
        return bool(dir_parts) and dir_parts[0] == "tmp"
    if root_name == "tilelang-cache":
        return any(part in (".staging", "tmp") for part in dir_parts)
    return False


def _atomic_entry_dir(
    root_name: str, rel: PurePosixPath, root: Path
) -> tuple[Path, PurePosixPath] | None:
    """Return `(entry_dir, inner_rel)` for directory-atomic cache entries."""
    parts = rel.parts
    if root_name == "deepgemm-cache":
        if len(parts) >= 3 and parts[0] == "cache":
            return root / "cache" / parts[1], PurePosixPath(*parts[2:])
        return None
    if root_name == "tilelang-cache":
        for idx, part in enumerate(parts):
            if part in ("kernels", "cuda-binaries") and idx + 2 < len(parts):
                entry_dir = root / PurePosixPath(*parts[: idx + 2])
                return entry_dir, PurePosixPath(*parts[idx + 2 :])
    return None


def _install_entry_dir(
    entry_dir: Path,
    files: list[tuple[PurePosixPath, bytes, int]],
) -> None:
    """Atomically publish a directory cache entry via sibling staging + rename."""
    if os.path.lexists(entry_dir):
        return
    entry_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(
            dir=entry_dir.parent,
            prefix=f".{entry_dir.name}.",
            suffix=".tmp",
        )
    )
    renamed = False
    try:
        for inner_rel, data, mtime_ns in files:
            dest = staging_dir / inner_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            os.utime(dest, ns=(mtime_ns, mtime_ns))
        try:
            os.rename(staging_dir, entry_dir)
            renamed = True
        except OSError as exc:
            # Another local rank published the complete entry first.
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
    finally:
        if not renamed:
            shutil.rmtree(staging_dir, ignore_errors=True)


def _bundle(roots: dict[str, Path]) -> bytes | None:
    output = io.BytesIO()
    total = 0
    count = 0
    with tarfile.open(fileobj=output, mode="w:") as archive:
        for root_name, root in roots.items():
            if not root.is_dir():
                continue
            nested_roots = tuple(
                other
                for other in roots.values()
                if other != root and root in other.parents
            )
            for path in sorted(root.rglob("*")):
                if (
                    not path.is_file()
                    or path.is_symlink()
                    or path.name.endswith((".lock", ".tmp"))
                    or path.parent.name.startswith("tmp.pid_")
                    or any(other in path.parents for other in nested_roots)
                ):
                    continue
                relative_path = path.relative_to(root)
                if _is_transient_cache_path(root_name, relative_path.parts):
                    continue
                stat = path.stat()
                if total + stat.st_size > BUNDLE_LIMIT:
                    raise ValueError("compiled cache is too large")
                data = path.read_bytes()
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


def _install(bundle: bytes, roots: dict[str, Path]) -> None:
    dir_entries: dict[Path, list[tuple[tarfile.TarInfo, PurePosixPath]]] = defaultdict(
        list
    )
    regular_files: list[tuple[tarfile.TarInfo, Path]] = []
    triton_groups: list[tuple[tarfile.TarInfo, Path]] = []
    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                raise ValueError(f"unexpected compiled cache member: {member.name}")
            root_name, sep, rel = member.name.partition("/")
            if not sep or root_name not in roots or not rel:
                raise ValueError(f"unexpected compiled cache member: {member.name}")
            safe_rel = _safe_path(rel)
            atomic_entry = _atomic_entry_dir(root_name, safe_rel, roots[root_name])
            if atomic_entry is not None:
                entry_dir, inner_rel = atomic_entry
                dir_entries[entry_dir].append((member, inner_rel))
                continue
            destination = roots[root_name] / safe_rel
            if root_name == "triton-cache" and destination.name.startswith("__grp__"):
                triton_groups.append((member, destination))
            else:
                regular_files.append((member, destination))

        for entry_dir, members in dir_entries.items():
            if os.path.lexists(entry_dir):
                continue
            files: list[tuple[PurePosixPath, bytes, int]] = []
            for member, inner_rel in members:
                extracted = archive.extractfile(member)
                assert extracted is not None
                files.append((inner_rel, extracted.read(), int(member.mtime * 1e9)))
            _install_entry_dir(entry_dir, files)

        for member, destination in regular_files:
            extracted = archive.extractfile(member)
            assert extracted is not None
            atomic_write_bytes(
                destination,
                extracted.read(),
                mtime_ns=int(member.mtime * 1e9),
            )

        # Write Triton group manifests after payload files (.cubin/.hsaco) so
        # concurrent readers never observe a manifest pointing to missing files.
        for member, destination in triton_groups:
            extracted = archive.extractfile(member)
            assert extracted is not None
            data = _relocate_group(extracted.read(), destination.parent)
            atomic_write_bytes(
                destination,
                data,
                mtime_ns=int(member.mtime * 1e9),
            )
