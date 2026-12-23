# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident EPLB placement, logical windows and packed migration on CPU."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.distributed.test_eplb_utils import _EplbTestModel, _EplbTestModelConfig
from tests.single_rank_group import SingleRankGroup
from vllm.config import ParallelConfig
from vllm.config.parallel import EPLBConfig
from vllm.distributed.eplb import eplb_state
from vllm.distributed.eplb.eplb_utils import CpuGpuEvent
from vllm.distributed.eplb.policy.resident import solve_resident
from vllm.distributed.eplb.rebalance_execute import (
    AsyncEplbLayerResult,
    plan_packed_transfer,
)
from vllm.model_executor.layers.fused_moe import deep_gemm_mega_moe as mega
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.eplb_utils import EPLBController, step_eplb_after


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


class _Layer:
    max_num_tokens = 8192

    def __init__(self, tail):
        self.eplb_protect_tail = tail
        self.eplb_state = eplb_state.EplbLayerState()

    def get_block_m(self, tokens, *, for_planning):
        return 240 if tokens == 8192 else 32

    def supports_split_route(self):
        return True


class _Model(_EplbTestModel):
    def __init__(self):
        super().__init__(384, 16)
        self.num_expert_groups = 1
        self.num_moe_layers = 2
        self.num_local_physical_experts = 50
        self.moe_layers = [_Layer(False), _Layer(True)]
        primary = torch.arange(384).view(8, 48)
        self.slots = (
            torch.cat((primary, primary[:, :2].roll(-1, 0)), 1)
            .reshape(1, -1)
            .repeat(2, 1)
        )
        self.expert_weights = [
            [row[:50].clone(), row[:50].byte()] for row in self.slots
        ]

    def initial_physical_to_logical_map(self):
        return self.slots

    def set_eplb_state(
        self, expert_load_view, logical_to_physical_map, logical_replica_count
    ):
        for i, layer in enumerate(self.moe_layers):
            layer.eplb_state.set_layer_state(
                i, expert_load_view, logical_to_physical_map, logical_replica_count
            )

    def update_physical_experts_metadata(self, *args):
        raise AssertionError("fixed topology")


def _register(monkeypatch, *, native=True):
    class Config(_EplbTestModelConfig):
        class hf_text_config:
            sliding_window = 128

    class Group(SingleRankGroup):
        world_size = 8

        def size(self):
            return self.world_size

        def cpu_all_reduce_(self, tensor):
            tensor.mul_(self.world_size)

    group = Group()
    monkeypatch.setattr(torch, "Event", torch.cpu.Event)
    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: group)
    monkeypatch.setattr(eplb_state, "get_eplb_group", lambda: group)
    monkeypatch.setattr(eplb_state, "get_node_count", lambda: 1)
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, group: group.cpu_all_reduce_(tensor),
    )
    if native:
        # A CPU descriptor exposes the number of active second hosts.
        def pack(inverse, ranks, rank, max_splits):
            return torch.full(
                (402,), int((inverse[:, 1] >= 0).sum()), dtype=torch.int32
            )

        monkeypatch.setattr(mega, "get_split_route_packer", lambda: pack)
    parallel = ParallelConfig(
        data_parallel_size=8,
        data_parallel_size_local=8,
        _data_parallel_master_port_list=[12345],
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            initial_placement="covariance",
            policy="covariance",
            num_redundant_experts=16,
            communicator="torch_gloo",
            window_size=64,
            step_interval=32,
        ),
    )
    controller = EPLBController(parallel, torch.device("cpu"))
    controller.prepare_load()
    assert controller.maybe_register_model(_Model(), Config("resident"))
    (ms,) = controller.state.model_states.values()
    return controller, ms


def test_packed_commit_folds_old_slots_and_publishes_mask_only_changes(monkeypatch):
    controller, ms = _register(monkeypatch)
    resident = ms.resident
    assert resident.plan_m == (240, 32)
    front, tail = (layer.eplb_state for layer in ms.model.moe_layers)
    assert tail.split_route_cfg is None and tail.split_recv_stats is None
    cfg = front.split_route_cfg
    assert not cfg.any()
    assert ms.logical_to_physical_map[0, 48].tolist() == [50, -1]

    def stage(new, active):
        plan = plan_packed_transfer(resident.host_map, new, 0, 0, 50, resident=True)
        plan.publish = resident.prepare(ms, 0, plan.physical_to_logical, active)
        ms.rebalanced = True
        ms.pending_result = AsyncEplbLayerResult(1, new[1], plan, CpuGpuEvent())
        return plan

    active = resident.active_slot_mask.clone()
    active[0, 48] = True
    new = resident.host_map.clone()
    assert not stage(new, active).packed_layers
    assert not cfg.any() and ms.logical_replica_count.eq(1).all()
    controller.step()
    assert cfg.eq(1).all()
    assert ms.logical_to_physical_map[:, 48].tolist() == [[48, 50], [50, -1]]
    assert ms.logical_replica_count[:, 48].tolist() == [2, 1]

    new[0, 48] = 51
    plan = stage(new, active)
    assert plan.receives == [(1, 0)]
    for tensor in ms.expert_buffer:
        tensor[0] = 51
    ms.expert_load_pass[0, 48] = 9
    ms.expert_load_pass[0, 50] = 13
    assert ms.model.slots[0, 48] == 48
    controller.step()
    assert ms.model.slots[0, 48] == 51
    assert all(t[48] == 51 for t in ms.model.expert_weights[0])
    assert ms.logical_to_physical_map[0, 51].tolist() == [48, 53]
    ms.expert_load_pass[0, 48] = 7
    controller.step()
    assert ms.expert_load_window[:3, 0, 48].tolist() == [0, 22, 0]
    assert ms.expert_load_window[:3, 0, 51].tolist() == [0, 0, 7]
    assert not ms.expert_load_pass.any()


def test_missing_deepgemm_packer_uses_mapped_replicas(monkeypatch):
    from vllm.utils import deep_gemm

    monkeypatch.setattr(deep_gemm, "_import_deep_gemm", lambda: object())
    controller, ms = _register(monkeypatch, native=False)
    assert controller.state.split_load is None
    layer = ms.model.moe_layers[0].eplb_state
    assert layer.split_route_cfg is None and layer.split_recv_stats is None
    assert layer.logical_to_physical_map[48].tolist() == [50, -1]
    layer.expert_load_view[50] = 11
    controller.step()
    assert ms.expert_load_window[0, 0, 48] == 11

    class Runner:
        eplb = controller

        @step_eplb_after(is_dummy=True)
        def dummy(self, **kwargs):
            layer.expert_load_view[50] = 11

    Runner().dummy(allow_skip_drafts=True)
    assert not ms.expert_load_window[1].any()


def test_megamoe_dispatch_counts_at_only_one_end(monkeypatch):
    from vllm.utils import deep_gemm

    _, ms = _register(monkeypatch)
    front, tail = (layer.eplb_state for layer in ms.model.moe_layers)
    stage, dg = Mock(), Mock()
    monkeypatch.setattr(mega, "prepare_megamoe_inputs", stage)
    monkeypatch.setattr(deep_gemm, "_import_deep_gemm", lambda: dg)
    x = torch.zeros(1, 1)
    buffer = Mock(x=x, x_sf=x, topk_idx=x, topk_weights=x)
    layer = Mock(
        max_num_tokens=8192,
        num_experts=400,
        num_logical_experts=384,
        weight_format=mega.MEGA_MOE_MXFP4,
        shared_spec=mega._MXFP8_WEIGHT,
        _block_m_from_mean_tokens=True,
        capture_fn=None,
        _kernel_kwargs={},
        _shared_takes_x_bf16=False,
    )
    layer.get_symm_buffer.return_value = buffer
    layer._post_expert_norm_kwargs.return_value = {}

    def launch(state, *, masked=True, tokens=8192, tile=240, capacity=9600):
        layer.eplb_state = state
        layer._padding_mask.return_value = x.bool() if masked else None
        layer._mean_num_tokens.return_value = tokens
        layer._block_m.return_value = tile
        buffer.num_max_tokens_per_rank = capacity
        mega.DeepGemmMegaMoEExperts.forward(layer, x, x, x)
        source = stage.call_args.kwargs["eplb_state"]
        return source, dg.fp8_fp4_mega_moe.call_args.kwargs

    source, kwargs = launch(front)
    assert source is None
    assert kwargs["split_route_cfg"] is front.split_route_cfg
    assert kwargs["max_splits"] == 16
    assert kwargs["cumulative_local_expert_recv_stats"] is front.split_recv_stats
    for source, kwargs in (
        launch(tail),
        launch(front, masked=False),
        launch(front, tokens=4096),
        launch(front, tile=128),
        launch(front, capacity=8192),
    ):
        assert source is not None
        assert "split_route_cfg" not in kwargs
        assert "cumulative_local_expert_recv_stats" not in kwargs


def test_live_idle_vs_probe_profile_and_suppressed_dummy(
    monkeypatch, default_vllm_config
):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

    controller, ms = _register(monkeypatch)
    state = controller.state
    recv = ms.model.moe_layers[0].eplb_state.split_recv_stats

    class Runner:
        eplb = controller
        decode_query_len = max_num_tokens = 1
        vllm_config = default_vllm_config
        supports_mm_inputs = is_last_pp_rank = False

        @step_eplb_after(is_dummy=True)
        def _dummy_run(self, num_tokens, **kwargs):
            recv[0] += 7  # Native receives bypass the router recording flag.
            return None, None

        def reset_encoder_cache(self):
            pass

    class IdleWorker:
        model_runner = Runner()
        iteration_timer = None
        randomize_dummy_inputs = False

        def synchronize_device(self):
            pass

    worker = IdleWorker()
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    Worker.execute_dummy_batch(worker)
    assert ms.expert_load_window[0, 0, 0] == 7
    assert Worker.probe_forward(worker) is None
    assert not ms.expert_load_window[1].any()
    GPUModelRunner.profile_run(worker.model_runner)
    assert state.expert_load_window_step == 2 and not recv.any()
    recv[0] = 3
    with pytest.raises(RuntimeError, match="warmup"), controller.suppress():
        Worker.execute_dummy_batch(worker)
        with controller.suppress():
            worker.model_runner._dummy_run(1, skip_eplb=True)
        assert recv[0] == 17
        raise RuntimeError("warmup")
    assert recv[0] == 3 and state.should_record_tensor.item()
    assert state.expert_load_window_step == 2
    worker.model_runner._dummy_run(1, skip_eplb=True)
    assert recv[0] == 3 and state.expert_load_window_step == 2
    state.expert_rearrangement_step_interval = 128
    Worker.execute_dummy_batch(worker)
    assert not recv.any() and state.expert_load_window_step == 2
