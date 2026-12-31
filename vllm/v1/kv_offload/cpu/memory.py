# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
import mmap
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from vllm.distributed.device_communicators.shm_broadcast import SHM_PATH
from vllm.logger import init_logger
from vllm.utils.math_utils import round_up

logger = init_logger(__name__)

HUGEPAGE_2MB = 2 << 20
HUGEPAGE_1GB = 1 << 30
_HUGETLBFS_MAGIC = 0x958458F6
HUGEPAGE_SIZES = {"2MB": HUGEPAGE_2MB, "1GB": HUGEPAGE_1GB}


def parse_hugepage_size(value: object) -> int | None:
    """Parse `cpu_hugepage_block_size`; `None` or `"none"` disables it."""
    key = str(value or "none").upper()
    if key == "NONE":
        return None
    if key not in HUGEPAGE_SIZES:
        raise ValueError(
            f"Unsupported cpu_hugepage_block_size {value!r}; "
            f"expected one of {sorted(HUGEPAGE_SIZES)} or none"
        )
    return HUGEPAGE_SIZES[key]


class CPUOffloadMemoryBackend(StrEnum):
    DEFAULT = "default"
    THP = "thp"
    HUGETLBFS = "hugetlbfs"


@dataclass(frozen=True)
class MountInfo:
    mount_point: str
    fs_type: str
    options: tuple[str, ...]


@dataclass(frozen=True)
class CPUOffloadMemoryConfig:
    backend: CPUOffloadMemoryBackend = CPUOffloadMemoryBackend.DEFAULT
    path: str | None = None
    hugepage_size: int = HUGEPAGE_2MB

    @classmethod
    def from_extra_config(
        cls, extra_config: Mapping[str, Any] | None
    ) -> "CPUOffloadMemoryConfig":
        extra_config = extra_config or {}
        backend = _parse_backend(extra_config.get("cpu_memory_backend", "default"))
        path = _parse_memory_path(extra_config.get("cpu_memory_path"))
        hugepage_size = _parse_hugepage_size(
            extra_config.get("cpu_hugepage_block_size", "2MB")
        )

        if backend is CPUOffloadMemoryBackend.THP:
            if not sys.platform.startswith("linux"):
                raise ValueError("cpu_memory_backend='thp' is only supported on Linux")
            if getattr(mmap, "MADV_HUGEPAGE", None) is None:
                raise ValueError(
                    "cpu_memory_backend='thp' requires mmap.MADV_HUGEPAGE support"
                )
        if backend is CPUOffloadMemoryBackend.HUGETLBFS and path is None:
            raise ValueError(
                "cpu_memory_path is required when cpu_memory_backend='hugetlbfs'"
            )

        return cls(backend=backend, path=path, hugepage_size=hugepage_size)

    @property
    def use_thp(self) -> bool:
        return self.backend is CPUOffloadMemoryBackend.THP

    @property
    def use_hugetlbfs(self) -> bool:
        return self.backend is CPUOffloadMemoryBackend.HUGETLBFS

    def mmap_path(self, engine_id: str) -> str:
        directory = self.path or SHM_PATH
        return os.path.join(directory, f"vllm_offload_{engine_id}.mmap")

    def mapped_size(self, logical_size_bytes: int) -> int:
        if self.use_hugetlbfs:
            return round_up(logical_size_bytes, self.hugepage_size)
        return logical_size_bytes

    def validate(self, *, shared_region: bool = True) -> None:
        if not shared_region and (self.use_thp or self.use_hugetlbfs or self.path):
            raise ValueError(
                "THP, hugetlbfs and cpu_memory_path require a "
                "shared CPU KV offload region"
            )
        directory = self.path or SHM_PATH
        if self.path is not None or self.use_hugetlbfs:
            _validate_directory(directory)
        if self.use_hugetlbfs:
            _validate_hugetlbfs_directory(directory, self.hugepage_size)


def _parse_backend(value: Any) -> CPUOffloadMemoryBackend:
    if isinstance(value, CPUOffloadMemoryBackend):
        return value
    try:
        return CPUOffloadMemoryBackend(str(value).strip().lower())
    except ValueError as exc:
        supported = ", ".join(backend.value for backend in CPUOffloadMemoryBackend)
        raise ValueError(
            f"Invalid cpu_memory_backend {value!r}; supported values are: {supported}"
        ) from exc


def _parse_memory_path(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError("cpu_memory_path must be a non-empty string")
    return value


def _parse_hugepage_size(value: Any) -> int:
    if isinstance(value, int) and value in HUGEPAGE_SIZES.values():
        return value
    key = str(value).strip().upper()
    size = parse_hugepage_size(key + "B" if key in ("2M", "1G") else key)
    if size is None:
        raise ValueError("cpu_hugepage_block_size must be either '2MB' or '1GB'")
    return size


def _validate_directory(directory: str) -> None:
    if not os.path.isdir(directory):
        raise ValueError(f"cpu_memory_path {directory!r} must be an existing directory")
    if not os.access(directory, os.W_OK):
        raise ValueError(f"cpu_memory_path {directory!r} must be writable")


def _path_is_under(path: str, parent: str) -> bool:
    try:
        real_parent = os.path.realpath(parent)
        return os.path.commonpath([os.path.realpath(path), real_parent]) == real_parent
    except ValueError:
        return False


def _validate_hugetlbfs_directory(directory: str, expected_page_size: int) -> None:
    real_path = os.path.realpath(directory)
    if _path_is_under(real_path, SHM_PATH):
        raise ValueError(
            "cpu_memory_path for cpu_memory_backend='hugetlbfs' must not be "
            f"under {SHM_PATH}"
        )

    statfs_info = _get_statfs_info(real_path)
    if statfs_info is not None:
        # statfs sees the visible mount even when mountinfo has stacked
        # entries for the same mount point.
        fs_type, mount_page_size = statfs_info
        if fs_type != _HUGETLBFS_MAGIC:
            raise ValueError(
                "cpu_memory_path for cpu_memory_backend='hugetlbfs' must be backed "
                f"by hugetlbfs; found filesystem type 0x{fs_type:x} at "
                f"{real_path!r}"
            )
    elif (mount_info := _get_mount_info(real_path)) is not None:
        if mount_info.fs_type != "hugetlbfs":
            raise ValueError(
                "cpu_memory_path for cpu_memory_backend='hugetlbfs' must be backed "
                f"by hugetlbfs; found filesystem type {mount_info.fs_type!r} at "
                f"{mount_info.mount_point!r}"
            )
        mount_page_size = _get_hugetlbfs_page_size(mount_info)
        if mount_page_size is None:
            raise ValueError(
                "Could not determine hugetlbfs page size for cpu_memory_path "
                f"{directory!r}; mountinfo has no pagesize option and statfs failed"
            )
    else:
        raise ValueError(
            "Could not determine filesystem type and page size for "
            f"cpu_memory_path {directory!r}; /proc/self/mountinfo is "
            "unavailable or incomplete and statfs failed"
        )
    if mount_page_size != expected_page_size:
        raise ValueError(
            "cpu_hugepage_block_size does not match hugetlbfs mount page size: "
            f"expected {expected_page_size} bytes, mount uses "
            f"{mount_page_size} bytes"
        )


class _StatFSHeader(ctypes.Structure):
    _fields_ = [
        ("f_type", ctypes.c_long),
        ("f_bsize", ctypes.c_long),
    ]


def _get_statfs_info(path: str) -> tuple[int, int] | None:
    """Return ``(f_type, f_bsize)`` from statfs, or None when unavailable."""
    try:
        statfs_fn = ctypes.CDLL(None, use_errno=True).statfs
    except (AttributeError, OSError):
        return None
    statfs_fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
    statfs_fn.restype = ctypes.c_int
    buf = ctypes.create_string_buffer(256)
    if statfs_fn(os.fsencode(path), ctypes.cast(buf, ctypes.c_void_p)) != 0:
        err = ctypes.get_errno()
        logger.warning("statfs(%s) failed: %s", path, os.strerror(err))
        return None
    header = _StatFSHeader.from_buffer(buf)
    return int(header.f_type), int(header.f_bsize)


def _decode_mountinfo_path(value: str) -> str:
    return (
        value.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def _get_mount_info(path: str) -> MountInfo | None:
    try:
        with open("/proc/self/mountinfo", encoding="utf-8") as f:
            mount_lines = f.readlines()
    except OSError:
        return None

    best_match: MountInfo | None = None
    best_match_len = -1
    real_path = os.path.realpath(path)
    for line in mount_lines:
        fields = line.split()
        try:
            separator = fields.index("-")
        except ValueError:
            continue
        if separator + 3 >= len(fields) or separator < 6:
            continue

        mount_point = os.path.realpath(_decode_mountinfo_path(fields[4]))
        if not _path_is_under(real_path, mount_point):
            continue
        if len(mount_point) < best_match_len:
            continue

        options: list[str] = []
        options.extend(fields[5].split(","))
        options.extend(fields[separator + 3].split(","))
        best_match = MountInfo(
            mount_point=mount_point,
            fs_type=fields[separator + 1],
            options=tuple(options),
        )
        best_match_len = len(mount_point)
    return best_match


def _get_hugetlbfs_page_size(mount_info: MountInfo) -> int | None:
    for option in mount_info.options:
        key, separator, value = option.partition("=")
        if key == "pagesize" and separator:
            try:
                if value.upper() == "1024M":
                    return HUGEPAGE_1GB
                return _parse_hugepage_size(value)
            except ValueError:
                logger.warning(
                    "Could not parse hugetlbfs pagesize mount option %r",
                    value,
                )
                return None
    return None
