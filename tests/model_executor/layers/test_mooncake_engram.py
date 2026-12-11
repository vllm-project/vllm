# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.mooncake_engram import (
    MooncakeEngramStorage,
    _head_shard,
    _load_mooncake_config,
    _lookup_capacity,
    _node_identity,
    _remote_runtime,
    close_mooncake_engram_storages,
    collect_mooncake_engram_storages,
    pack_mooncake_rows,
)


def _uninitialized_group():
    raise AssertionError("group is not initialized")


def _config(tmp_path, **updates):
    options = {
        "backend": "deepep_rdma",
        "assignment": "manual",
        "group_size": 3,
        "group_id": "engram-test",
        "shard_id": 1,
    }
    options.update(updates)
    options = {key: value for key, value in options.items() if value is not None}
    path = tmp_path / "engram.json"
    path.write_text(json.dumps(options), encoding="utf-8")
    return path


def _runtime():
    return {
        "node_id": "node",
        "model_key": '["model",""]',
        "caller_id": 2,
        "num_callers": 4,
        "max_lookup_rows": 128,
    }


def _install_store(monkeypatch, calls, shard_id=None):
    class FakeConfig:
        def __init__(self, **kwargs):
            calls["config"] = kwargs
            self.__dict__.update(kwargs)

    class FakeStore:
        def __init__(self, *, tables, namespace, config):
            calls["init"] = {
                "tables": tables,
                "namespace": namespace,
                "config": config,
            }
            self.config = config
            self.shard_id = shard_id if shard_id is not None else config.shard_id
            self.group_size = config.group_size
            self.group_id = getattr(config, "group_id", None) or "assigned"
            calls["instance"] = self

        def populate_and_sync(self, local, *, table_owners):
            calls["local"] = local
            calls["owners"] = table_owners
            calls["store"] = self

        def close(self):
            calls["closed"] = calls.get("closed", 0) + 1

    package = ModuleType("mooncake")
    module = ModuleType("mooncake.engram")
    module.EngramStore = FakeStore
    module.EngramStoreConfig = FakeConfig
    monkeypatch.setitem(sys.modules, "mooncake", package)
    monkeypatch.setitem(sys.modules, "mooncake.engram", module)
    monkeypatch.setattr(
        "vllm.model_executor.layers.mooncake_engram._remote_runtime",
        lambda num_heads: _runtime(),
    )


def test_mooncake_config_and_head_shard_validation(tmp_path):
    path = _config(tmp_path)
    assert _load_mooncake_config(str(path))["group_size"] == 3
    assert _head_shard((2, 3, 5, 7, 11, 13, 17, 19, 23, 29), 3, 2) == (
        6,
        10,
        41,
        129,
    )
    with pytest.raises(ValueError, match="More Mooncake node shards"):
        _head_shard((2, 3), 3, 0)
    with pytest.raises(ValueError, match="timeout must be finite and positive"):
        _load_mooncake_config(str(_config(tmp_path, timeout=0)))
    with pytest.raises(ValueError, match="rdma_device"):
        _load_mooncake_config(str(_config(tmp_path, rdma_device="mlx5_0")))
    with pytest.raises(ValueError, match="does not accept group_id"):
        _load_mooncake_config(
            str(
                _config(
                    tmp_path,
                    assignment="auto",
                    group_id="engram-test",
                    shard_id=1,
                )
            )
        )


def test_pack_mooncake_rows_preserves_plane_bytes():
    values = torch.tensor([[1, 2], [3, 4]], dtype=torch.uint8)
    assert pack_mooncake_rows(values).data_ptr() == values.data_ptr()
    scales = torch.tensor([[5], [6]], dtype=torch.uint8)
    packed = pack_mooncake_rows(values, scales)
    assert torch.equal(
        packed,
        torch.tensor([[1, 2, 5], [3, 4, 6]], dtype=torch.uint8),
    )


def test_initialize_publishes_store_assigned_heads(tmp_path, monkeypatch):
    calls = {}
    _install_store(monkeypatch, calls)
    storage = MooncakeEngramStorage(
        str(_config(tmp_path)),
        namespace="model.layers.1.engram",
        head_sizes=(2, 3, 5, 7, 11, 13),
        row_bytes=2,
    )
    rows = torch.arange(storage.local_rows * 2, dtype=torch.uint8).reshape(-1, 2)
    storage.initialize(rows)

    assert calls["config"]["backend"] == "deepep_rdma"
    assert calls["config"]["caller_id"] == 2
    assert "rdma_device" not in calls["config"]
    assert calls["store"] is calls["instance"]
    assert tuple(calls["local"]) == ("head2", "head3")
    assert torch.equal(calls["local"]["head2"], rows[:5])
    assert torch.equal(calls["local"]["head3"], rows[5:])
    assert calls["owners"] == {
        "head0": 0,
        "head1": 0,
        "head2": 1,
        "head3": 1,
        "head4": 2,
        "head5": 2,
    }


def test_auto_placement_uses_store_shard_not_json(tmp_path, monkeypatch):
    calls = {}
    _install_store(monkeypatch, calls, shard_id=2)
    storage = MooncakeEngramStorage(
        str(
            _config(
                tmp_path,
                assignment="auto",
                group_id=None,
                shard_id=None,
            )
        ),
        namespace="model.layers.1.engram",
        head_sizes=(2, 3, 5, 7, 11, 13),
        row_bytes=2,
    )

    assert storage.head_begin == 4
    assert storage.head_end == 6
    assert "shard_id" not in calls["config"]
    assert calls["config"]["assignment"] == "auto"


def test_remote_runtime_uses_local_rank_not_cuda_ordinal(monkeypatch):
    monkeypatch.setenv("NCCL_CUMEM_ENABLE", "1")
    monkeypatch.setenv("MOONCAKE_HOST_ID", "host-a")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    monkeypatch.setattr(
        "vllm.distributed.get_etp_group",
        _uninitialized_group,
    )
    parallel = SimpleNamespace(
        pipeline_parallel_size=1,
        world_size=4,
        nnodes_within_dp=1,
        local_world_size=4,
        node_rank=0,
        data_parallel_rank=0,
        data_parallel_size_local=1,
        tensor_parallel_size=4,
        assigned_physical_gpu_ids=[0, 1, 2, 3],
    )
    config = SimpleNamespace(
        parallel_config=parallel,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32, max_num_seqs=8),
        compilation_config=SimpleNamespace(
            max_cudagraph_capture_size=16,
            max_decode_cudagraph_capture_tokens=None,
            max_prefill_cudagraph_capture_tokens=24,
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        model_config=SimpleNamespace(model="org/model", revision="rev"),
    )
    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: config)
    monkeypatch.setattr(
        "vllm.distributed.get_world_group",
        lambda: SimpleNamespace(local_rank=2),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 7)

    runtime = _remote_runtime(6)

    assert runtime["caller_id"] == 2
    assert runtime["num_callers"] == 4
    assert runtime["model_key"] == '["org/model","rev"]'
    assert runtime["max_lookup_rows"] == 32 * 1 * 6
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert _node_identity(parallel) == runtime["node_id"]
    parallel.assigned_physical_gpu_ids = None
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    shared = _node_identity(parallel)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert _node_identity(parallel) == shared


def test_lookup_capacity_includes_gather_and_draft(monkeypatch):
    monkeypatch.setattr(
        "vllm.distributed.get_etp_group",
        _uninitialized_group,
    )
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8, max_num_seqs=4),
        compilation_config=SimpleNamespace(
            max_cudagraph_capture_size=0,
            max_decode_cudagraph_capture_tokens=0,
            max_prefill_cudagraph_capture_tokens=0,
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        parallel_config=SimpleNamespace(data_parallel_size_local=2),
    )
    assert _lookup_capacity(config, 5) == 16 * 2 * 5


def test_runtime_rejects_caller_outside_local_workers(monkeypatch):
    monkeypatch.setenv("NCCL_CUMEM_ENABLE", "1")
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            world_size=2,
            nnodes_within_dp=1,
            local_world_size=2,
        ),
    )
    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: config)
    monkeypatch.setattr(
        "vllm.distributed.get_world_group",
        lambda: SimpleNamespace(local_rank=2),
    )

    with pytest.raises(ValueError, match=r"\[0,2\), got 2"):
        _remote_runtime(4)


def test_collect_and_close_storages_in_namespace_order(tmp_path, monkeypatch):
    calls = {}
    _install_store(monkeypatch, calls)

    def make_storage(namespace):
        storage = MooncakeEngramStorage(
            str(_config(tmp_path)),
            namespace=namespace,
            head_sizes=(2, 3, 5),
            row_bytes=1,
        )
        rows = torch.zeros((storage.local_rows, 1), dtype=torch.uint8)
        storage.initialize(rows)
        return storage

    storage_b = make_storage("model.layers.2.engram")
    storage_a = make_storage("model.layers.1.engram")
    model = torch.nn.Module()
    model.first = torch.nn.Module()
    model.first.mooncake_storage = storage_b
    model.second = torch.nn.Module()
    model.second.mooncake_storage = storage_a
    model.alias = torch.nn.Module()
    model.alias.mooncake_storage = storage_b

    storages = collect_mooncake_engram_storages(model)
    assert storages == (storage_a, storage_b)

    close_mooncake_engram_storages(storages)
    assert calls["closed"] == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mooncake_lookup_selects_compute_head_slice_cuda():
    calls = {}

    class FakeStore:
        @staticmethod
        def lookup(names, ids, output, **kwargs):
            calls.update(names=names, ids=ids.clone(), kwargs=kwargs)
            output.fill_(7)

    storage = MooncakeEngramStorage.__new__(MooncakeEngramStorage)
    storage._store = FakeStore()
    storage._published = True
    storage.names = ("head0", "head1", "head2", "head3")
    storage.offsets = (0, 11, 24, 41)
    storage.row_bytes = 3
    ids = torch.arange(8, dtype=torch.int64, device="cuda").reshape(2, 4)
    output = torch.zeros((2, 2, 3), dtype=torch.uint8, device="cuda")

    storage.lookup(ids, output, head_start=1)

    assert calls["names"] == ("head1", "head2")
    torch.testing.assert_close(calls["ids"], ids[:, 1:3])
    assert calls["kwargs"]["offsets"] == (11, 24)
    assert torch.all(output == 7)
