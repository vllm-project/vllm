# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident placement, single-layer transfers and split dispatch on CPU."""

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.distributed as dist

from tests.distributed.test_eplb_utils import _EplbTestModel, _EplbTestModelConfig
from tests.single_rank_group import SingleRankGroup
from vllm.config import ParallelConfig
from vllm.config.parallel import EPLBConfig
from vllm.distributed.eplb import async_worker, eplb_state
from vllm.distributed.eplb.eplb_communicator import TorchDistGlooStagedEplbCommunicator
from vllm.distributed.eplb.eplb_utils import CpuGpuEvent
from vllm.distributed.eplb.policy.resident import solve_resident
from vllm.distributed.eplb.rebalance_execute import (
    AsyncEplbLayerResult,
    move_from_buffer,
    transfer_layer,
)
from vllm.model_executor.layers.fused_moe import deep_gemm_mega_moe as mega
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.eplb_utils import EPLBController, step_eplb_after


@pytest.mark.parametrize("m", [128, 240])
def test_resident_reuses_copies_and_protects_tail(m):
    prev = np.array([[0, 1, 2, 3, 0, 1]] * 2)
    active = np.array([[True] * 4 + [False] * 2] * 2)
    history = np.zeros((1, 2, 4), dtype=np.int32)
    history[:, :, 0] = 20 * m
    out, live = solve_resident(history, prev, active, (m, 32), (False, True), 2)
    np.testing.assert_array_equal(out, prev)
    active[0, 4] = True
    np.testing.assert_array_equal(live, active)

    # A single tile does not pay for a second host. Keep its weights dormant.
    history[:, :, 0] = m
    out, live = solve_resident(history, out, live, (m, 32), (False, True), 2)
    np.testing.assert_array_equal(out, prev)
    assert not live[:, 4:].any()


def test_hot_expert_on_rank_with_all_the_spares():
    prev = np.array([[0, 1, 2, 3, 0, 1]])
    active = np.array([[True] * 4 + [False] * 2])
    history = np.array([[[0, 0, 0, 4800]]], dtype=np.int32)
    out, live = solve_resident(history, prev, active, (240,), (False,), 2)
    np.testing.assert_array_equal(np.sort(out[live]), [0, 1, 2, 3, 3])
    assert ((out == 3) & live).reshape(2, -1).any(1).all()


@pytest.mark.parametrize("experts, extra", [(256, 8), (384, 16)])
def test_active_replicas_have_distinct_hosts(experts, extra):
    slots = np.arange(experts + extra)[None, :]
    old = slots % experts
    active = slots < experts
    rng = np.random.default_rng(17)
    for _ in range(3):
        history = rng.integers(0, 400, (16, 1, experts), dtype=np.int32)
        history[:, :, :: experts // extra] *= 20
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
        local = torch.arange(350, 400) % 384
        self.expert_weights = [[local.clone(), local.byte()] for _ in self.moe_layers]

    def set_eplb_state(
        self, expert_load_view, logical_to_physical_map, logical_replica_count
    ):
        for i, layer in enumerate(self.moe_layers):
            layer.eplb_state.set_layer_state(
                i, expert_load_view, logical_to_physical_map, logical_replica_count
            )

    def update_physical_experts_metadata(self, *args):
        raise AssertionError("fixed topology")


def _parallel(monkeypatch, *, tp=1, dp=8, extra=16, backend="auto", **options):
    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    return ParallelConfig(
        data_parallel_size=dp,
        data_parallel_size_local=dp,
        tensor_parallel_size=tp,
        all2all_backend=backend,
        _data_parallel_master_port_list=[12345],
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            policy="resident",
            num_redundant_experts=extra,
            window_size=64,
            step_interval=32,
            **options,
        ),
    )


@pytest.mark.parametrize(
    "options",
    [
        {"tp": 2},
        {"extra": 0},
        {"use_async": False},
        {"rebalance": False},
        {"initial_placement": "plan.npz"},
        {"enable_migration_batching": True},
        {"communicator": "nixl"},
    ],
)
def test_invalid_resident_config(monkeypatch, options):
    with pytest.raises(ValueError, match="Resident EPLB"):
        _parallel(monkeypatch, **options)


@pytest.mark.parametrize("extra", [0, 8, 16])
def test_resident_tp8_placement(monkeypatch, extra):
    from vllm.distributed.eplb.local_dispatch import pack_local_split_descriptor
    from vllm.distributed.eplb.resident_state import ResidentState

    parallel = _parallel(
        monkeypatch,
        dp=1,
        tp=8,
        extra=extra,
        communicator="symm_mem",
        backend="allgather_reducescatter",
    )
    model = _EplbTestModel(256, parallel.eplb_config.num_redundant_experts)
    layer = torch.nn.Module()
    layer.eplb_plan_m = 128
    model.moe_layers = [layer]
    initial = eplb_state.EplbState.build_initial_global_physical_to_logical_map(
        256, extra
    )
    resident = ResidentState(
        model, initial, 8, 7, _EplbTestModelConfig("inkling"), local_dispatch=True
    )
    prev, active = resident.host_map, resident.active_slot_mask
    assert active.equal((torch.arange(256 + extra) < 256).unsqueeze(0))
    # Concentrate hot primaries on rank 0, including when there are no spares.
    history = np.zeros((1, 1, 256), dtype=np.int32)
    history[:, :, :16] = 4096
    new, live = solve_resident(
        history, prev.numpy(), active.numpy(), resident.plan_m, resident.protect, 8
    )
    slots = torch.from_numpy(new[0])
    mask = torch.from_numpy(live[0])
    inverse, counts = resident.maps(slots, mask)
    assert inverse.shape == (256, 2 if extra else 1) and inverse.dtype == torch.int64
    assert slots[inverse[:, 0]].equal(torch.arange(256))
    assert counts.sum() == 256 + extra
    if extra:
        desc = pack_local_split_descriptor(inverse, 32 + extra // 8)
        assert desc.shape == (801,) and desc.dtype == torch.int32
        assert desc[:512].view(2, 256).equal(inverse.T)
        assert desc[-1] == extra
        split = desc[768 : 768 + extra]
        assert split.equal(torch.where(counts == 2)[0])
        assert desc[512 + split].equal(torch.arange(extra))
    else:
        assert mask.all() and (slots.view(8, -1) < 16).sum(1).max() < 16


@pytest.mark.parametrize(
    "invalid",
    [{"extra": 4}, {"communicator": "torch_gloo"}, {"dp": 2}, {"backend": "deepep_v2"}],
)
def test_invalid_resident_tp8_config(monkeypatch, invalid):
    options = dict(
        tp=8, dp=1, communicator="symm_mem", backend="allgather_reducescatter"
    )
    with pytest.raises(ValueError, match="Resident EPLB"):
        _parallel(monkeypatch, **(options | invalid))


def _register(monkeypatch, *, native=True):
    class Config(_EplbTestModelConfig):
        class hf_text_config:
            sliding_window = 128

    class Group(SingleRankGroup):
        world_size = 8
        rank_in_group = 7

        def rank(self):
            return self.rank_in_group

        def size(self):
            return self.world_size

        def cpu_all_reduce_(self, tensor):
            tensor.mul_(self.world_size)

    group = Group()
    monkeypatch.setattr(torch, "Event", torch.cpu.Event)
    monkeypatch.setattr(eplb_state, "get_ep_group", lambda: group)
    monkeypatch.setattr(eplb_state, "get_eplb_group", lambda: group)
    monkeypatch.setattr(async_worker, "get_eplb_group", lambda: group)
    monkeypatch.setattr(eplb_state, "get_node_count", lambda: 1)

    def reduce(tensor, group):
        group.cpu_all_reduce_(tensor)

    monkeypatch.setattr(eplb_state, "all_reduce", reduce)
    monkeypatch.setattr(dist, "all_reduce", reduce)
    if native:
        # A CPU descriptor exposes the number of active second hosts.
        def pack(inverse, ranks, rank, max_splits):
            assert (ranks, rank, max_splits) == (8, 7, 16)
            assert inverse.shape == (384, 2) and inverse.is_cpu
            return torch.full(
                (402,), int((inverse[:, 1] >= 0).sum()), dtype=torch.int32
            )

        monkeypatch.setattr(mega, "get_split_route_packer", lambda: pack)
    controller = EPLBController(_parallel(monkeypatch), torch.device("cpu"))
    controller.prepare_load()
    assert controller.maybe_register_model(_Model(), Config("resident"))
    (ms,) = controller.state.model_states.values()
    return controller, ms


def test_async_mask_only_commit_keeps_local_history(monkeypatch):
    controller, ms = _register(monkeypatch)
    state = controller.state
    assert ms.resident.plan_m == (240, 32)
    front, tail = (layer.eplb_state for layer in ms.model.moe_layers)
    assert tail.split_route_cfg is None and tail.split_recv_stats is None
    cfg = front.split_route_cfg
    assert not cfg.any() and ms.logical_replica_count.eq(1).all()
    before = ms.physical_to_logical_map.clone()
    ms.expert_load_pass[0, 0] = 600
    controller.step()
    state.rearrange()
    assert ms.last_expert_load[0, 0] == 4800
    assert ms.expert_load_window[0, 0, 0] == 600

    group = eplb_state.get_eplb_group()
    with ThreadPoolExecutor(max_workers=1) as executor:
        work = executor.submit(
            async_worker._transfer_cycle, state, None, False, 0, group
        )
        try:
            for i in range(2):
                deadline = time.monotonic() + 60
                while ms.pending_result is None and not work.done():
                    assert time.monotonic() < deadline
                    time.sleep(0.01)
                if work.done():
                    work.result()
                assert ms.pending_result.layer_idx == i
                assert ms.pending_result.transfer_metadata.is_unchanged.all()
                if i == 0:
                    assert not cfg.any()
                controller.step()
                assert cfg.eq(1).all()
            work.result(timeout=5)
        finally:
            state.async_worker_stop.set()
    assert not ms.rebalanced and state.expert_rearrangement_step == 0
    assert torch.equal(ms.physical_to_logical_map, before)
    assert front.logical_to_physical_map[0].tolist() == [0, 384]
    assert tail.logical_to_physical_map[0].tolist() == [0, -1]
    assert ms.logical_replica_count[:, 0].tolist() == [2, 1]


def test_commit_folds_old_slots_before_moving_weights_and_scales(monkeypatch):
    controller, ms = _register(monkeypatch)
    resident = ms.resident
    old = resident.host_map[0]
    new = old.clone()
    new[350:352] = torch.tensor([351, 350])
    active = resident.active_slot_mask[0].clone()
    active[384] = True
    meta = transfer_layer(
        old,
        new,
        ms.model.expert_weights[0],
        ms.expert_buffer,
        eplb_state.get_ep_group(),
        ms.communicator,
    )
    ms.rebalanced = True
    ms.pending_result = AsyncEplbLayerResult(
        0, new, meta, CpuGpuEvent(), resident.prepare(ms, 0, new, active)
    )
    layer = ms.model.moe_layers[0]
    assert layer.resident_local_experts[:2].tolist() == [350, 351]
    ms.expert_load_pass[0, 350] = 9
    controller.step()
    expected = new[350:]
    assert torch.equal(layer.resident_local_experts, expected)
    weights, scales = ms.model.expert_weights[0]
    assert torch.equal(weights, expected) and torch.equal(scales, expected.byte())
    assert ms.logical_to_physical_map[0, 0].tolist() == [0, 384]
    ms.expert_load_pass[0, 350] = 7
    ms.expert_load_pass[0, 0] = 13
    ms.expert_load_pass[0, 384] = 9
    controller.step()
    assert ms.expert_load_window[:2, 0, 350:352].tolist() == [[9, 0], [0, 7]]
    assert ms.expert_load_window[1, 0, 0] == 22
    assert not ms.expert_load_pass.any()


def _migrate_gloo(rank, init_method):
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        group = dist.group.WORLD
        communicator = TorchDistGlooStagedEplbCommunicator(group)
        old = torch.tensor([0, 1, 2, 3, 0, 1])
        new = torch.tensor([3, 3, 2, 1, 0, 2])
        local = old.chunk(2)[rank]
        weights = [local.clone(), local.byte() + 10]
        buffers = [torch.empty_like(w) for w in weights]
        meta = transfer_layer(old, new, weights, buffers, group, communicator)
        assert meta.recv_count == 1
        move_from_buffer(weights, buffers, meta, new.numpy(), rank)
        expected = new.chunk(2)[rank]
        assert torch.equal(weights[0], expected)
        assert torch.equal(weights[1], expected.byte() + 10)
    finally:
        dist.destroy_process_group()


def test_gloo_migration_reuses_dormant_rows_and_duplicates_remote_weights(tmp_path):
    torch.multiprocessing.spawn(
        _migrate_gloo, args=(f"file://{tmp_path / 'init'}",), nprocs=2
    )


def test_missing_deepgemm_packer_uses_mapped_replicas(monkeypatch):
    from vllm.utils import deep_gemm

    monkeypatch.setattr(deep_gemm, "_import_deep_gemm", lambda: object())
    controller, ms = _register(monkeypatch, native=False)
    assert controller.state.split_load is None
    layer = ms.model.moe_layers[0].eplb_state
    assert layer.split_route_cfg is None and layer.split_recv_stats is None
    assert layer.logical_to_physical_map[50].tolist() == [50, -1]
    layer.expert_load_view[50] = 11
    controller.step()
    assert ms.expert_load_window[0, 0, 50] == 11

    class Runner:
        eplb = controller

        @step_eplb_after(is_dummy=True)
        def dummy(self, **kwargs):
            layer.expert_load_view[50] = 11

    Runner().dummy(allow_skip_drafts=True)
    assert controller.state.expert_load_window_step == 2
    assert not ms.expert_load_window[1].any()


def _sm100(monkeypatch, device="cpu"):
    from vllm.platforms.cpu import CpuPlatform
    from vllm.platforms.interface import DeviceCapability

    class SM100(CpuPlatform):
        device_type = device

        @classmethod
        def get_device_capability(cls, device_id=0):
            return DeviceCapability(10, 0)

    monkeypatch.setattr(mega, "current_platform", SM100)


def test_megamoe_reload_uses_committed_slots(monkeypatch, default_vllm_config):
    from vllm.utils import deep_gemm

    _sm100(monkeypatch)
    monkeypatch.setattr(deep_gemm, "_import_deep_gemm", lambda: None)
    layer = mega.DeepGemmMegaMoEExperts(
        default_vllm_config,
        num_experts=6,
        num_local_experts=3,
        experts_start_idx=3,
        num_logical_experts=4,
        top_k=1,
        hidden_size=128,
        intermediate_size=128,
        activation=mega.MegaMoEActivation(),
        weight_format=mega.MEGA_MOE_MXFP4,
    )
    # The initial modulo layout includes two dormant rows on the last rank.
    shards = {
        f"{i}.{proj}.{name}": torch.full((128, k), i + offset, dtype=torch.uint8)
        for name, k, offset in (("weight", 64, 1), ("weight_scale", 4, 10))
        for proj in ("w1", "w2", "w3")
        for i in range(4)
    }
    for slots in (None, torch.tensor([2, 3, 0])):
        layer.resident_local_experts = slots
        loaded = set(layer.load_weights(shards.items()))
        expected = [3, 0, 1] if slots is None else slots.tolist()
        for proj in ("w13", "w2"):
            assert {f"{proj}_weight", f"{proj}_weight_scale"} <= loaded
            weight = layer.get_parameter(f"{proj}_weight")
            scale = layer.get_parameter(f"{proj}_weight_scale")
            for slot, i in enumerate(expected):
                assert weight[slot].eq(i + 1).all()
                assert scale[slot].T.view(torch.uint8).eq(i + 10).all()


def test_megamoe_dispatch_counts_at_only_one_end(monkeypatch, default_vllm_config):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.utils import deep_gemm

    _, ms = _register(monkeypatch)
    front, tail = (layer.eplb_state for layer in ms.model.moe_layers)
    _sm100(monkeypatch, "meta")
    monkeypatch.setattr(mega.envs, "VLLM_MOE_SKIP_PADDING", True)
    monkeypatch.setattr(mega, "get_ep_group", eplb_state.get_ep_group)
    stage = Mock()
    monkeypatch.setattr(mega, "prepare_megamoe_inputs", stage)

    class DeepGemm:
        def get_symm_buffer_for_mega_moe(self, num_shared_experts):
            return buffer

        def fp8_fp4_mega_moe(
            self,
            *args,
            shared_l1_weights,
            shared_l2_weights,
            num_tokens_for_block_m,
            **kwargs,
        ):
            self.kwargs = kwargs

        bf16_mega_moe = fp8_fp4_mega_moe
        get_block_m_for_mega_moe = Mock()

    dg = DeepGemm()
    monkeypatch.setattr(deep_gemm, "_import_deep_gemm", lambda: dg)
    x = torch.zeros(8192, 1)
    buffer = Mock(x=x, x_sf=x, topk_idx=x, topk_weights=x)

    class Experts(mega.DeepGemmMegaMoEExperts):
        def _synchronize_first_launch(self):
            pass

        def get_symm_buffer(self):
            return buffer

    def linear(n, k):
        op = torch.nn.Linear(k, n, bias=False, dtype=torch.float8_e4m3fn)
        op.weight_scale = torch.empty(n, k // 32, dtype=torch.uint8)
        return op

    # Exercise the real shape checks without allocating model weights.
    with torch.device("meta"):
        shared = torch.nn.Module()
        shared.gate_up_proj = linear(4608, 5120)
        shared.down_proj = linear(5120, 2304)
        layer = Experts(
            default_vllm_config,
            num_experts=400,
            num_logical_experts=384,
            num_local_experts=50,
            experts_start_idx=350,
            top_k=6,
            hidden_size=5120,
            intermediate_size=2304,
            max_num_tokens=8192,
            weight_format=mega.MEGA_MOE_MXFP4,
            activation=mega.MegaMoEActivation(),
            shared_experts=shared,
        )
    assert layer.supports_split_route()

    def launch(state, *, masked=True, tokens=8192, tile=240, capacity=9600):
        layer.eplb_state = state
        padding = torch.zeros(tokens, dtype=torch.bool) if masked else None
        dg.get_block_m_for_mega_moe.return_value = tile
        buffer.num_max_tokens_per_rank = capacity
        with override_forward_context(ForwardContext({}, {}, {}, is_padding=padding)):
            layer(x[:tokens], x, x)
        return stage.call_args.kwargs["eplb_state"], dg.kwargs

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
    assert ms.expert_load_window[0, 0, 350] == 7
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
