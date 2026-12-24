# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import torch

import vllm.config
import vllm.distributed.parallel_state as parallel_state
from vllm.config.parallel import ParallelConfig
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    init_distributed_environment,
)


def _file_store_worker(rank, init_method, result_queue):
    try:
        init_distributed_environment(
            world_size=2,
            rank=rank,
            local_rank=rank,
            backend="gloo",
            distributed_init_method=init_method,
        )
        result = torch.tensor(rank)
        torch.distributed.all_reduce(result)
        result_queue.put(result.item())
    finally:
        destroy_distributed_environment()


def test_file_store_preserves_raw_path(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_DISTRIBUTED_USE_SPLIT_GROUP", "0")
    store_path = tmp_path / "store#?"

    try:
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            backend="gloo",
            distributed_init_method=f"file://{store_path}",
        )
        assert store_path.exists()
    finally:
        destroy_distributed_environment()


def test_file_store_rendezvouses_local_processes(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_DISTRIBUTED_USE_SPLIT_GROUP", "0")
    context = torch.multiprocessing.get_context("spawn")
    result_queue = context.SimpleQueue()

    torch.multiprocessing.spawn(
        _file_store_worker,
        args=(f"file://{tmp_path / 'store#?'}", result_queue),
        nprocs=2,
        join=True,
    )

    assert sorted(result_queue.get() for _ in range(2)) == [1, 1]


def test_multinode_overrides_file_store_rendezvous(monkeypatch):
    monkeypatch.setenv("VLLM_DISTRIBUTED_USE_SPLIT_GROUP", "0")
    parallel_config = SimpleNamespace(
        distributed_executor_backend="mp",
        nnodes=2,
        data_parallel_size=1,
        enable_elastic_ep=False,
        data_parallel_rank=0,
        world_size_across_dp=2,
        master_addr="192.0.2.1",
        master_port=29500,
        nnodes_within_dp=2,
    )
    config = SimpleNamespace(parallel_config=parallel_config)
    calls = []
    original_world = parallel_state._WORLD
    original_node_count = parallel_state._NODE_COUNT

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.distributed, "is_backend_available", lambda _: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        torch.distributed, "init_process_group", lambda **kwargs: calls.append(kwargs)
    )
    monkeypatch.setattr(
        parallel_state,
        "init_world_group",
        lambda *_: SimpleNamespace(world_size=2, cpu_group=None),
    )

    try:
        init_distributed_environment(
            world_size=2,
            rank=0,
            local_rank=0,
            backend="gloo",
            distributed_init_method="file:///tmp/vllm_dist_test",
        )
    finally:
        parallel_state._WORLD = original_world
        parallel_state._NODE_COUNT = original_node_count

    assert calls == [
        {
            "backend": "gloo",
            "init_method": "tcp://192.0.2.1:29500",
            "store": None,
            "world_size": 2,
            "rank": 0,
            "timeout": None,
        }
    ]


def test_external_launcher_multinode_single_dp_sets_inner_dp_world(monkeypatch):
    monkeypatch.setenv("VLLM_DISTRIBUTED_USE_SPLIT_GROUP", "0")
    parallel_config = ParallelConfig(
        distributed_executor_backend="external_launcher",
        nnodes=2,
        data_parallel_size=1,
        tensor_parallel_size=2,
    )
    assert parallel_config.nnodes_within_dp == 2
    config = SimpleNamespace(parallel_config=parallel_config)
    fake_world = SimpleNamespace(world_size=2, local_rank=0, cpu_group=None)

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(parallel_state, "_WORLD", fake_world)
    monkeypatch.setattr(parallel_state, "_INNER_DP_WORLD", None)

    init_distributed_environment(world_size=2, rank=0, local_rank=0, backend="gloo")

    assert parallel_state._INNER_DP_WORLD is fake_world


def test_external_launcher_multinode_multi_dp_creates_inner_dp_group(monkeypatch):
    monkeypatch.setenv("VLLM_DISTRIBUTED_USE_SPLIT_GROUP", "0")
    monkeypatch.setenv("RANK", "1")
    parallel_config = ParallelConfig(
        distributed_executor_backend="external_launcher",
        nnodes=4,
        data_parallel_size=2,
        data_parallel_size_local=1,
        tensor_parallel_size=2,
    )
    assert parallel_config.nnodes_within_dp == 2
    config = SimpleNamespace(parallel_config=parallel_config)
    fake_world = SimpleNamespace(world_size=4, local_rank=1, cpu_group=None)
    fake_inner_dp = SimpleNamespace(group_name="inner_dp_world")
    group_calls = []

    def _fake_init_mp_group(group_ranks, local_rank, backend, **kwargs):
        group_calls.append((group_ranks, local_rank, backend, kwargs))
        return fake_inner_dp

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(parallel_state, "_WORLD", fake_world)
    monkeypatch.setattr(parallel_state, "_INNER_DP_WORLD", None)
    monkeypatch.setattr(
        parallel_state, "init_model_parallel_group", _fake_init_mp_group
    )

    init_distributed_environment(world_size=4, rank=1, local_rank=1, backend="gloo")

    assert parallel_state._INNER_DP_WORLD is fake_inner_dp
    assert group_calls == [
        (
            [[0, 1], [2, 3]],
            1,
            "gloo",
            {
                "use_message_queue_broadcaster": True,
                "group_name": "inner_dp_world",
                "use_device_communicator": False,
            },
        )
    ]
