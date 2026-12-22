# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident EPLB placement, logical windows and packed migration on CPU."""

import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tests.distributed import test_eplb_utils as eplb_utils
from tests.distributed.test_eplb_extension_hooks import _wait_for
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.parallel import EPLBConfig
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.distributed.eplb.async_worker import transfer_run_periodically
from vllm.distributed.eplb.policy.resident import solve_resident
from vllm.v1.worker.gpu.eplb_utils import EPLBController


@pytest.mark.parametrize("m", [128, 240])
def test_resident_reuses_copies_and_protects_tail(m):
    prev = np.array([[0, 1, 2, 2, 3, 0]] * 2)
    active = np.array([[True, True, False] * 2] * 2)
    history = np.zeros((1, 2, 4), dtype=np.int32)
    history[:, :, 0] = 20 * m
    out, live = solve_resident(history, prev, active, (m, 32), (False, True), 2)
    np.testing.assert_array_equal(out, prev)
    active[0, 5] = True  # reuse the dormant copy of expert 0
    np.testing.assert_array_equal(live, active)


@pytest.mark.parametrize("experts, extra", [(256, 8), (384, 16)])
def test_active_replicas_have_distinct_hosts(experts, extra):
    primary = np.arange(experts).reshape(8, -1)
    spare = np.roll(primary[:, : extra // 8], -1, 0)
    old = np.column_stack((primary, spare)).reshape(1, -1)
    active = np.zeros_like(old, dtype=bool)
    active.reshape(8, -1)[:, : experts // 8] = True
    rng = np.random.default_rng(17)
    for _ in range(3):
        history = rng.integers(0, 400, (16, 1, experts), dtype=np.int32)
        history[:, :, primary[:, : extra // 8]] *= 20
        old, active = solve_resident(history, old, active, (240,), (False,), 8)
        counts = np.bincount(old[active], minlength=experts)
        assert np.all((counts == 1) | (counts == 2))
        assert np.count_nonzero(counts == 2) == extra
        for ids, mask in zip(old.reshape(8, -1), active.reshape(8, -1)):
            assert np.unique(ids[mask]).size == mask.sum()


def _check_window(rank, parallel):
    initial = torch.tensor([[0, 1, 2, 2, 3, 0]] * 2)
    model = eplb_utils._PlannedEplbTestModel(initial, num_redundant=2)
    model.num_expert_groups = 1
    for i, layer in enumerate(model.moe_layers):
        layer.eplb_protect_tail = i == 1
        layer.max_num_tokens = 8192
        layer.get_block_m = lambda tokens, **kw: 240 if tokens == 8192 else 32
        row = initial[i].view(2, 3)[rank]
        model.expert_weights[i] = [row.clone(), row.byte()]

    class Config(eplb_utils._EplbTestModelConfig):
        hf_text_config = SimpleNamespace(sliding_window=128)

    controller = EPLBController(parallel, torch.device("cpu"))
    controller.prepare_load()
    state = controller.state
    assert state is not None
    state.add_model(model, Config("resident"))
    (ms,) = state.model_states.values()
    assert ms.resident.plan_m == (240, 32)
    ms.resident.warmup(state.policy.rebalance_experts)
    load = ms.expert_load_pass
    load[:, 1] = 2400
    state.step()
    worker = threading.Thread(target=transfer_run_periodically, args=(state, None))
    state.async_worker = worker
    worker.start()
    try:
        _wait_for(lambda: ms.pending_result is not None)
        assert ms.pending_result.layer_idx == 1
        assert ms.logical_replica_count.eq(1).all()
        # Expert 1 moves to rank 1's spare slot at commit, except on the tail.
        assert model.expert_weights[0][0][2] == initial[0, rank * 3 + 2]
        state.step()
        assert ms.num_committed_layers == 2 and not ms.rebalanced
        assert ms.logical_to_physical_map[:, 1].tolist() == [[1, 5], [1, -1]]
        assert ms.last_expert_load[:, 1].tolist() == [4800, 4800]
        for weight in model.expert_weights[0]:
            assert weight.tolist() == ([2, 3, 1] if rank else [0, 1, 2])
        load[0, 1], load[0, 5] = 9, 13
        state.step()
        assert ms.expert_load_window[:3, 0, 1].tolist() == [2400, 0, 22]
        assert ms.window_layers == () and not load.any()
    finally:
        state.stop_async_loop()

    ms.resident.split_route_cfg = torch.empty((2, 8), dtype=torch.int32)
    load[0, 5] = 7
    with controller.suppress():
        load.add_(10)
    state.step(is_dummy=True, eplb_idle_receiver=True)
    assert ms.expert_load_window[3, 0, 1] == 7
    state.expert_rearrangement_step_interval = 20
    load.fill_(9)
    state.step(is_dummy=True, eplb_idle_receiver=True)
    assert ms.window_steps == 4 and not load.any()


def _run_gloo(rank, path):
    config = VllmConfig()
    parallel = config.parallel_config
    parallel.tensor_parallel_size = 2
    parallel.enable_eplb = True
    parallel.eplb_config = EPLBConfig(
        initial_placement="covariance",
        policy="covariance",
        num_redundant_experts=2,
        communicator="torch_gloo",
        window_size=8,
        step_interval=4,
    )
    with set_current_vllm_config(config), patch.object(torch, "Event", torch.cpu.Event):
        init_distributed_environment(2, rank, f"file://{path}", rank, backend="gloo")
        try:
            initialize_model_parallel(tensor_model_parallel_size=2, backend="gloo")
            _check_window(rank, parallel)
        finally:
            cleanup_dist_env_and_memory()


def test_packed_resident_gloo(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "cpu")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch.multiprocessing.spawn(_run_gloo, args=(tmp_path / "store",), nprocs=2)


def test_split_config_publication():
    from vllm.distributed.eplb.resident_state import ResidentState
    from vllm.utils.deep_gemm import _import_deep_gemm

    pack = getattr(_import_deep_gemm(), "pack_split_route_cfg", None)
    if pack is None:
        pytest.skip()  # Requires DeepGEMM split dispatch.
    primary = torch.arange(384).view(8, 48)
    host = torch.cat((primary, primary[:, :2].roll(-1, 0)), 1).flatten().repeat(2, 1)
    resident = ResidentState(host, 384, 8)
    resident.pack = pack
    resident.ep_rank = 1
    resident.split_layers = (True, False)
    cfg = resident.split_route_cfg = torch.zeros((2, 402), dtype=torch.int32)
    inverse = torch.full((2, 384, 2), -1)
    inverse[:, :, 0] = torch.arange(400).view(8, 50)[:, :48].flatten()
    inverse[0, 48, 1] = 48
    publish = resident.prepare_lag0(0, inverse)
    assert not cfg.any()
    publish()
    assert torch.equal(cfg[0], pack(inverse[0], 8, 1, 16))
    assert not cfg[1].any()
