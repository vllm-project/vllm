# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for CPU offload memory backend configuration."""

import mmap
import sys

import pytest

from vllm.v1.kv_offload.cpu import memory as memory_module
from vllm.v1.kv_offload.cpu.memory import (
    HUGEPAGE_1GB,
    HUGEPAGE_2MB,
    CPUOffloadMemoryBackend,
    CPUOffloadMemoryConfig,
    MountInfo,
)


def test_default_config_uses_default_backend():
    config = CPUOffloadMemoryConfig.from_extra_config({})

    assert config.backend is CPUOffloadMemoryBackend.DEFAULT
    assert config.path is None
    assert config.hugepage_size == HUGEPAGE_2MB
    assert not config.use_thp
    assert not config.use_hugetlbfs


@pytest.mark.parametrize(
    ("backend", "use_thp", "use_hugetlbfs"),
    [
        ("default", False, False),
        pytest.param(
            "thp",
            True,
            False,
            marks=pytest.mark.skipif(
                not sys.platform.startswith("linux")
                or getattr(mmap, "MADV_HUGEPAGE", None) is None,
                reason="THP requires Linux mmap.MADV_HUGEPAGE",
            ),
        ),
    ],
)
def test_parse_cpu_memory_backend(backend, use_thp, use_hugetlbfs):
    config = CPUOffloadMemoryConfig.from_extra_config({"cpu_memory_backend": backend})

    assert config.use_thp is use_thp
    assert config.use_hugetlbfs is use_hugetlbfs


def test_invalid_cpu_memory_backend_raises():
    with pytest.raises(ValueError, match="Invalid cpu_memory_backend"):
        CPUOffloadMemoryConfig.from_extra_config({"cpu_memory_backend": "hugepages"})


def test_hugetlbfs_requires_memory_path():
    with pytest.raises(ValueError, match="cpu_memory_path is required"):
        CPUOffloadMemoryConfig.from_extra_config({"cpu_memory_backend": "hugetlbfs"})


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2MB", HUGEPAGE_2MB),
        ("2M", HUGEPAGE_2MB),
        ("1GB", HUGEPAGE_1GB),
        ("1G", HUGEPAGE_1GB),
    ],
)
def test_parse_hugetlbfs_page_size(value, expected):
    config = CPUOffloadMemoryConfig.from_extra_config(
        {
            "cpu_memory_backend": "hugetlbfs",
            "cpu_memory_path": "/dev/hugepages/vllm",
            "cpu_hugepage_block_size": value,
        }
    )

    assert config.hugepage_size == expected


def test_invalid_hugetlbfs_page_size_raises():
    with pytest.raises(ValueError, match="cpu_hugepage_block_size"):
        CPUOffloadMemoryConfig.from_extra_config(
            {
                "cpu_memory_backend": "hugetlbfs",
                "cpu_memory_path": "/dev/hugepages/vllm",
                "cpu_hugepage_block_size": "4MB",
            }
        )


def test_hugetlbfs_mapped_size_rounds_up_logical_capacity():
    config = CPUOffloadMemoryConfig.from_extra_config(
        {
            "cpu_memory_backend": "hugetlbfs",
            "cpu_memory_path": "/dev/hugepages/vllm",
            "cpu_hugepage_block_size": "2MB",
        }
    )

    assert config.mapped_size(4096) == HUGEPAGE_2MB
    assert config.mapped_size(HUGEPAGE_2MB) == HUGEPAGE_2MB
    assert config.mapped_size(HUGEPAGE_2MB + 4096) == 2 * HUGEPAGE_2MB


def test_hugetlbfs_mmap_path_uses_memory_path():
    config = CPUOffloadMemoryConfig.from_extra_config(
        {"cpu_memory_backend": "hugetlbfs", "cpu_memory_path": "/dev/hugepages/vllm"}
    )

    assert config.mmap_path("engine-1") == (
        "/dev/hugepages/vllm/vllm_offload_engine-1.mmap"
    )


def test_validate_rejects_non_hugetlbfs_mount(tmp_path, monkeypatch):
    config = CPUOffloadMemoryConfig.from_extra_config(
        {"cpu_memory_backend": "hugetlbfs", "cpu_memory_path": str(tmp_path)}
    )
    monkeypatch.setattr(
        memory_module,
        "_get_mount_info",
        lambda _: MountInfo(str(tmp_path), "tmpfs", ()),
    )
    monkeypatch.setattr(memory_module, "_get_statfs_info", lambda _: None)

    with pytest.raises(ValueError, match="must be backed by hugetlbfs"):
        config.validate()


def test_validate_rejects_mount_page_size_mismatch(tmp_path, monkeypatch):
    config = CPUOffloadMemoryConfig.from_extra_config(
        {
            "cpu_memory_backend": "hugetlbfs",
            "cpu_memory_path": str(tmp_path),
            "cpu_hugepage_block_size": "1GB",
        }
    )
    monkeypatch.setattr(
        memory_module,
        "_get_mount_info",
        lambda _: MountInfo(str(tmp_path), "hugetlbfs", ("pagesize=2M",)),
    )
    monkeypatch.setattr(
        memory_module,
        "_get_statfs_info",
        lambda _: (memory_module._HUGETLBFS_MAGIC, HUGEPAGE_2MB),
    )

    with pytest.raises(ValueError, match="does not match hugetlbfs mount"):
        config.validate()


def test_validate_accepts_matching_hugetlbfs_mount(tmp_path, monkeypatch):
    config = CPUOffloadMemoryConfig.from_extra_config(
        {
            "cpu_memory_backend": "hugetlbfs",
            "cpu_memory_path": str(tmp_path),
            "cpu_hugepage_block_size": "2MB",
        }
    )
    monkeypatch.setattr(
        memory_module,
        "_get_mount_info",
        lambda _: MountInfo(str(tmp_path), "hugetlbfs", ("pagesize=2M",)),
    )
    monkeypatch.setattr(
        memory_module,
        "_get_statfs_info",
        lambda _: (memory_module._HUGETLBFS_MAGIC, HUGEPAGE_2MB),
    )

    config.validate()


def test_validate_rejects_hugetlbfs_path_under_dev_shm(tmp_path, monkeypatch):
    monkeypatch.setattr(memory_module, "_validate_directory", lambda _: None)
    config = CPUOffloadMemoryConfig.from_extra_config(
        {
            "cpu_memory_backend": "hugetlbfs",
            "cpu_memory_path": "/dev/shm/vllm",
        }
    )

    with pytest.raises(ValueError, match="must not be under /dev/shm"):
        config.validate()


def test_validate_uses_statfs_when_mount_info_missing(tmp_path, monkeypatch):
    config = CPUOffloadMemoryConfig.from_extra_config(
        {
            "cpu_memory_backend": "hugetlbfs",
            "cpu_memory_path": str(tmp_path),
            "cpu_hugepage_block_size": "2MB",
        }
    )
    monkeypatch.setattr(memory_module, "_get_mount_info", lambda _: None)
    monkeypatch.setattr(
        memory_module,
        "_get_statfs_info",
        lambda _: (memory_module._HUGETLBFS_MAGIC, HUGEPAGE_2MB),
    )

    config.validate()


def test_validate_rejects_regular_dir_via_statfs_when_mount_info_missing(
    tmp_path, monkeypatch
):
    config = CPUOffloadMemoryConfig.from_extra_config(
        {
            "cpu_memory_backend": "hugetlbfs",
            "cpu_memory_path": str(tmp_path),
            "cpu_hugepage_block_size": "2MB",
        }
    )
    monkeypatch.setattr(memory_module, "_get_mount_info", lambda _: None)
    monkeypatch.setattr(memory_module, "_get_statfs_info", lambda _: (0xEF53, 4096))

    with pytest.raises(ValueError, match="must be backed by hugetlbfs"):
        config.validate()


def test_validate_rejects_statfs_page_size_mismatch(tmp_path, monkeypatch):
    config = CPUOffloadMemoryConfig.from_extra_config(
        {
            "cpu_memory_backend": "hugetlbfs",
            "cpu_memory_path": str(tmp_path),
            "cpu_hugepage_block_size": "1GB",
        }
    )
    monkeypatch.setattr(memory_module, "_get_mount_info", lambda _: None)
    monkeypatch.setattr(
        memory_module,
        "_get_statfs_info",
        lambda _: (memory_module._HUGETLBFS_MAGIC, HUGEPAGE_2MB),
    )

    with pytest.raises(ValueError, match="does not match hugetlbfs mount"):
        config.validate()


def test_validate_uses_statfs_over_conflicting_pagesize(tmp_path, monkeypatch):
    config = CPUOffloadMemoryConfig.from_extra_config(
        {
            "cpu_memory_backend": "hugetlbfs",
            "cpu_memory_path": str(tmp_path),
            "cpu_hugepage_block_size": "1GB",
        }
    )
    monkeypatch.setattr(
        memory_module,
        "_get_mount_info",
        lambda _: MountInfo(str(tmp_path), "hugetlbfs", ("pagesize=1024M",)),
    )
    monkeypatch.setattr(
        memory_module,
        "_get_statfs_info",
        lambda _: (memory_module._HUGETLBFS_MAGIC, HUGEPAGE_2MB),
    )

    with pytest.raises(ValueError, match="does not match hugetlbfs mount"):
        config.validate()


def test_validate_rejects_when_mount_info_and_statfs_unavailable(tmp_path, monkeypatch):
    config = CPUOffloadMemoryConfig.from_extra_config(
        {
            "cpu_memory_backend": "hugetlbfs",
            "cpu_memory_path": str(tmp_path),
            "cpu_hugepage_block_size": "2MB",
        }
    )
    monkeypatch.setattr(memory_module, "_get_mount_info", lambda _: None)
    monkeypatch.setattr(memory_module, "_get_statfs_info", lambda _: None)

    with pytest.raises(ValueError, match="Could not determine filesystem type"):
        config.validate()


def test_cpu_offloading_spec_accepts_memory_config_keys():
    from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

    assert {
        "cpu_memory_backend",
        "cpu_memory_path",
        "cpu_hugepage_block_size",
    } <= CPUOffloadingSpec.extra_config_keys


def test_validate_prefers_statfs_over_hidden_mountinfo_entry(tmp_path, monkeypatch):
    config = CPUOffloadMemoryConfig.from_extra_config(
        {
            "cpu_memory_backend": "hugetlbfs",
            "cpu_memory_path": str(tmp_path),
            "cpu_hugepage_block_size": "2MB",
        }
    )
    monkeypatch.setattr(
        memory_module,
        "_get_mount_info",
        lambda _: MountInfo(str(tmp_path), "hugetlbfs", ("pagesize=2M",)),
    )
    monkeypatch.setattr(memory_module, "_get_statfs_info", lambda _: (0xEF53, 4096))

    with pytest.raises(ValueError, match="must be backed by hugetlbfs"):
        config.validate()


def test_mountinfo_1024m_fallback(tmp_path, monkeypatch):
    config = CPUOffloadMemoryConfig.from_extra_config(
        {
            "cpu_memory_backend": "hugetlbfs",
            "cpu_memory_path": str(tmp_path),
            "cpu_hugepage_block_size": "1GB",
        }
    )
    monkeypatch.setattr(memory_module, "_get_statfs_info", lambda _: None)
    monkeypatch.setattr(
        memory_module,
        "_get_mount_info",
        lambda _: MountInfo(str(tmp_path), "hugetlbfs", ("pagesize=1024M",)),
    )
    config.validate()


@pytest.mark.parametrize(
    "config",
    [
        CPUOffloadMemoryConfig(backend=CPUOffloadMemoryBackend.THP),
        CPUOffloadMemoryConfig(
            backend=CPUOffloadMemoryBackend.HUGETLBFS, path="/mnt/huge"
        ),
        CPUOffloadMemoryConfig(path="/custom"),
    ],
)
def test_shared_memory_options_rejected_without_shared_region(config):
    with pytest.raises(ValueError, match="shared CPU KV offload region"):
        config.validate(shared_region=False)
