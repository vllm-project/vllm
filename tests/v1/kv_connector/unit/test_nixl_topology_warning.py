# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
from types import SimpleNamespace
from unittest.mock import patch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.topology_warning import (
    query_same_host_gpu_p2p,
)


class FakeNvml:
    NVML_P2P_STATUS_OK = 0

    def __init__(self, status=0, unknown_uuid: str | None = None):
        self.status = status
        self.unknown_uuid = unknown_uuid
        self.queries: list[tuple[str, str, int]] = []

    def nvmlDeviceGetHandleByUUID(self, uuid: str):
        if uuid == self.unknown_uuid:
            raise RuntimeError("device not found")
        return f"handle-{uuid}"

    def nvmlDeviceGetP2PStatus(self, local, remote, cap_index):
        self.queries.append((local, remote, cap_index))
        return self.status


def test_query_read_p2p_status_uses_numeric_read_cap_index():
    nvml = FakeNvml(status=1)

    result = query_same_host_gpu_p2p(
        "GPU-local",
        "GPU-remote",
        "read",
        nvml=nvml,
    )

    assert result is False
    assert nvml.queries == [("handle-GPU-local", "handle-GPU-remote", 0)]


def test_query_write_p2p_status_uses_write_cap_index():
    nvml = FakeNvml(status=0)

    result = query_same_host_gpu_p2p(
        "GPU-local",
        "GPU-remote",
        "write",
        nvml=nvml,
    )

    assert result is True
    assert nvml.queries == [("handle-GPU-local", "handle-GPU-remote", 1)]


def test_unknown_remote_uuid_is_not_a_negative_p2p_result():
    nvml = FakeNvml(unknown_uuid="GPU-remote")

    result = query_same_host_gpu_p2p(
        "GPU-local",
        "GPU-remote",
        "read",
        nvml=nvml,
    )

    assert result is None
    assert nvml.queries == []


def test_same_gpu_uuid_is_skipped():
    nvml = FakeNvml()

    assert (
        query_same_host_gpu_p2p(
            "same-uuid",
            "same-uuid",
            "read",
            nvml=nvml,
        )
        is None
    )
    assert nvml.queries == []


def test_worker_warns_once_per_peer_and_operation(caplog):
    worker = object.__new__(NixlBaseConnectorWorker)
    worker.use_host_buffer = False
    worker.nixl_memory_type = "VRAM"
    worker.device_id = 0
    worker._TRANSFER_MODE = "pull"
    worker._warned_no_gpu_p2p_peers = set()

    metadata = SimpleNamespace(
        device_id=1,
        device_uuid="GPU-remote",
        engine_id="remote-engine",
    )

    with (
        patch.object(
            worker,
            "_get_local_gpu_uuid_for_topology",
            return_value="GPU-local",
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker."
            "query_same_host_gpu_p2p",
            return_value=False,
        ) as query,
        caplog.at_level(logging.WARNING),
    ):
        worker._warn_about_missing_gpu_p2p(metadata)
        worker._warn_about_missing_gpu_p2p(metadata)

    assert query.call_count == 1
    assert "NVML P2P read capability" in caplog.text
    assert "remote-engine" in caplog.text


def test_worker_skips_warning_for_host_buffers_and_unknown_uuid():
    worker = object.__new__(NixlBaseConnectorWorker)
    worker.use_host_buffer = True
    worker.nixl_memory_type = "DRAM"
    worker._warned_no_gpu_p2p_peers = set()

    metadata = SimpleNamespace(
        device_id=1,
        device_uuid="GPU-remote",
        engine_id="remote-engine",
    )

    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker."
        "query_same_host_gpu_p2p"
    ) as query:
        worker._warn_about_missing_gpu_p2p(metadata)

    query.assert_not_called()
