# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io

import pytest

from vllm import env_override

GiB = 1024**3


def _patch_jobs_inputs(
    monkeypatch: pytest.MonkeyPatch,
    cpus: int,
    quota: int | None,
    available_bytes: int,
) -> None:
    monkeypatch.setattr(env_override, "_get_cgroup_cpu_quota", lambda: quota)
    monkeypatch.setattr(
        env_override.os,
        "sched_getaffinity",
        lambda _pid: set(range(cpus)),
        raising=False,
    )
    monkeypatch.setattr(env_override.os, "cpu_count", lambda: cpus)
    monkeypatch.setattr(
        env_override, "_get_available_memory_bytes", lambda: available_bytes
    )


def test_default_jobs_uses_half_of_effective_cpus(monkeypatch):
    _patch_jobs_inputs(monkeypatch, cpus=8, quota=None, available_bytes=64 * GiB)
    assert env_override._default_flashinfer_jit_max_jobs() == 4


def test_default_jobs_respects_cgroup_cpu_quota(monkeypatch):
    _patch_jobs_inputs(monkeypatch, cpus=32, quota=4, available_bytes=64 * GiB)
    assert env_override._default_flashinfer_jit_max_jobs() == 2


def test_default_jobs_limited_by_available_memory(monkeypatch):
    _patch_jobs_inputs(monkeypatch, cpus=32, quota=None, available_bytes=16 * GiB)
    assert env_override._default_flashinfer_jit_max_jobs() == 2


def test_default_jobs_is_capped(monkeypatch):
    _patch_jobs_inputs(monkeypatch, cpus=128, quota=None, available_bytes=1024 * GiB)
    assert env_override._default_flashinfer_jit_max_jobs() == 8


def test_default_jobs_is_at_least_one(monkeypatch):
    _patch_jobs_inputs(monkeypatch, cpus=1, quota=1, available_bytes=GiB)
    assert env_override._default_flashinfer_jit_max_jobs() == 1


def test_cgroup_available_memory_subtracts_usage(monkeypatch):
    files = {
        "/sys/fs/cgroup/memory.max": "1073741824\n",
        "/sys/fs/cgroup/memory.current": "268435456\n",
    }

    def fake_open(path, *args, **kwargs):
        if path in files:
            return io.StringIO(files[path])
        raise FileNotFoundError(path)

    monkeypatch.setattr("builtins.open", fake_open)
    assert env_override._get_cgroup_memory_available_bytes() == 805306368


def test_cgroup_available_memory_ignores_unlimited(monkeypatch):
    files = {"/sys/fs/cgroup/memory.max": "max\n"}

    def fake_open(path, *args, **kwargs):
        if path in files:
            return io.StringIO(files[path])
        raise FileNotFoundError(path)

    monkeypatch.setattr("builtins.open", fake_open)
    assert env_override._get_cgroup_memory_available_bytes() is None


def test_meminfo_available_memory(monkeypatch):
    content = "MemTotal:       65536 kB\nMemAvailable:   32768 kB\n"

    def fake_open(path, *args, **kwargs):
        if path == "/proc/meminfo":
            return io.StringIO(content)
        raise FileNotFoundError(path)

    monkeypatch.setattr("builtins.open", fake_open)
    assert env_override._get_meminfo_available_bytes() == 32768 * 1024
