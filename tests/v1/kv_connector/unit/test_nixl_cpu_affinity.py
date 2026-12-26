# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from unittest.mock import patch

import pytest

from tests.v1.kv_connector.unit.utils import (
    create_vllm_config,
    make_kv_cache_config,
    maybe_update_block_size,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    _NIXL_SUPPORTED_DEVICE,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
    NixlConnectorWorker,
)
from vllm.platforms.cpu import CpuPlatform


class _FakeNixlWrapper:
    def __init__(self, *args, **kwargs):
        pass

    def create_backend(self, backend, params):
        pass


class _TestCpuPlatform(CpuPlatform):
    @classmethod
    def discover_numa_topology(cls) -> list[list[int]]:
        return [[0, 1, 2, 3], [4, 5, 6, 7]]


class _OotAcceleratorPlatform(CpuPlatform):
    @classmethod
    def reserve_nixl_kv_transfer_cores(cls) -> bool:
        return False

    @classmethod
    def get_nixl_memory_type(cls) -> str | None:
        return "DRAM"

    @classmethod
    def discover_numa_topology(cls) -> list[list[int]]:
        raise AssertionError("out-of-tree accelerators must not use CPU NUMA affinity")


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("platform", "kv_buffer_device", "expected_affinity"),
    [
        pytest.param(_TestCpuPlatform(), "cpu", [(0, {3, 7})], id="cpu"),
        pytest.param(_OotAcceleratorPlatform(), "oot", [], id="oot-accelerator"),
    ],
)
def test_nixl_cpu_affinity_follows_platform_policy(
    platform, kv_buffer_device, expected_affinity, dist_init, monkeypatch
):
    affinity_calls = []
    monkeypatch.setattr(
        os,
        "sched_setaffinity",
        lambda pid, cpus: affinity_calls.append((pid, set(cpus))),
        raising=False,
    )
    monkeypatch.setitem(_NIXL_SUPPORTED_DEVICE, "cpu", ("cpu", "oot"))
    config = create_vllm_config(block_size=maybe_update_block_size(16))
    assert config.kv_transfer_config is not None
    config.kv_transfer_config.kv_buffer_device = kv_buffer_device

    with (
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
            _FakeNixlWrapper,
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.current_platform",
            platform,
        ),
    ):
        worker = NixlConnectorWorker(
            config,
            "local",
            make_kv_cache_config(block_size=config.cache_config.block_size),
        )
        try:
            assert affinity_calls == expected_affinity
        finally:
            worker.shutdown()
