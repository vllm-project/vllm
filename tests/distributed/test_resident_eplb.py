# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch.overrides import TorchFunctionMode

from tests.distributed.test_eplb_utils import _EplbTestModel, _EplbTestModelConfig
from tests.models.inkling.test_eplb import make_moe as make_moe
from tests.models.inkling.test_eplb import make_tp8_moe
from tests.single_rank_group import SingleRankGroup
from tests.v1.spec_decode.utils import fake_speculative_config
from vllm.config import ParallelConfig
from vllm.config.parallel import EPLBConfig
from vllm.distributed.eplb import async_worker, eplb_state, symm_dispatch
from vllm.distributed.eplb.eplb_communicator import SymmMemEplbCommunicator
from vllm.distributed.eplb.policy.resident import ResidentEplbPolicy, solve_resident
from vllm.distributed.eplb.policy_process import EplbPolicyProcessError
from vllm.distributed.eplb.resident_state import (
    ResidentState,
    init_resident_weights,
    plan_resident_transfer,
)
from vllm.distributed.eplb.symm_dispatch import SymmSplitDispatch
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.model_executor.layers.fused_moe import deep_gemm_mega_moe as mega
from vllm.platforms import current_platform
from vllm.platforms.cpu import CpuPlatform
from vllm.platforms.interface import DeviceCapability
from vllm.utils import deep_gemm
from vllm.v1.worker.gpu.eplb_utils import EPLBController, step_eplb_after


def test_primary_placement_reuses_dormant_weights_and_protects_tail():
    old = np.array([[0, 1, 2, 2, 3, 0]] * 3)
    primary = np.array([[True, True, False] * 2] * 3)
    history = np.array([[[320, 0, 0, 0], [320, 0, 0, 0], [32, 32, 0, 0]]], np.int32)
    args = (16,) * 3, (False, True, False), 2
    slots, live = solve_resident(history, old, primary, *args)
    np.testing.assert_array_equal(slots[:2], old[:2])
    np.testing.assert_array_equal(slots[2], [2, 1, 0, 0, 3, 2])
    primary[0, 5] = True
    np.testing.assert_array_equal(live, primary)
    for row in slots.reshape(-1, 3):
        assert len(set(row)) == 3
    history[0, 0, 0] = 16
    cold, active = solve_resident(history, slots, live, *args)
    assert not active[0, 5] and cold[0, 5] == 0
    history[0, 0, 0] = 320
    warm, active = solve_resident(history, cold, active, *args)
    np.testing.assert_array_equal(warm[0], old[0])
    assert active[0, 5]


def test_marginal_spare_and_overflow_fallback():
    old = np.array([[0, 1, 2, 2, 3, 0]])
    primary = np.array([[True, True, False] * 2])
    history = np.array([[[48, 16, 16, 16]]] * 32, np.int32)
    args = history, old, primary, (16,), (False,), 2
    _, ordinary = solve_resident(*args)
    slots, live = solve_resident(*args, (True,), 96)
    np.testing.assert_array_equal(slots, old)
    assert live[0, 5] and not ordinary[0, 5]
    # One sample with 8192 tiles forces the whole layer onto the fallback.
    history[0] = 2048 * 16
    fallback = solve_resident(*args)
    for result, expected in zip(solve_resident(*args, (True,), 96), fallback):
        np.testing.assert_array_equal(result, expected)


def test_install_reserves_matches_and_repairs_dormant_duplicates():
    from vllm.distributed.eplb.policy.resident import _kernels

    old = np.array([0, 1, 4, 5, 2, 3, 0, 1, 4, 5, 2, 3])
    slots = old.copy()
    slots[0], slots[4] = 2, 0
    live = np.array([True, True, False, False] * 3)
    install = _kernels()[-1]
    install(old, slots, live, np.array([3, 4]), np.array([0, 0]), 3)
    np.testing.assert_array_equal(slots, [2, 1, 4, 3, 0, 3, 2, 1, 4, 5, 2, 3])
    assert live[:4].all() and not live[6:8].any()


class _Config(_EplbTestModelConfig):
    class hf_text_config:
        sliding_window = 128


class _Layer:
    resident_local_experts: torch.Tensor
    weight_format = mega.MEGA_MOE_MXFP4
    activation = mega.MegaMoEActivation()
    shared_spec = mega._MXFP8_WEIGHT
    num_shared_experts = 1
    post_expert_norm_eps = None
    _block_m_from_mean_tokens = True
    hidden_size, intermediate_size = 5120, 2304
    top_k, max_num_tokens = 6, 8192
    eplb_protect_tail = False

    def __init__(self, layer_id, start, experts):
        self.layer_id = layer_id
        self.experts_start_idx = start
        self.num_experts = experts
        self.eplb_state = eplb_state.EplbLayerState()

    def get_block_m(self, tokens):
        return 240 if tokens == 8192 else 32


class _Model(_EplbTestModel):
    class model:
        use_native_mega_moe = True
        decoder_replay_start = 1

    def __init__(self, config):
        super().__init__(384, config.parallel_config.eplb_config.num_redundant_experts)
        width = self.num_physical_experts // 8
        self.num_local_physical_experts = width
        self.num_moe_layers = 2
        self.moe_layers = [
            _Layer(i, 7 * width, self.num_physical_experts) for i in range(2)
        ]
        self.resident_initial = init_resident_weights(self, config)
        self.expert_weights = [
            [layer.resident_local_experts.clone()] for layer in self.moe_layers
        ]

    def set_eplb_state(
        self, expert_load_view, logical_to_physical_map, logical_replica_count
    ):
        for i, layer in enumerate(self.moe_layers):
            layer.eplb_state.set_layer_state(
                i, expert_load_view, logical_to_physical_map, logical_replica_count
            )

    def update_physical_experts_metadata(self, *args):
        raise AssertionError("fixed topology")


def _parallel(monkeypatch, extra=16, *, tp=1, communicator=None):
    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    return ParallelConfig(
        tensor_parallel_size=tp,
        data_parallel_size=8 // tp,
        data_parallel_size_local=8 // tp,
        all2all_backend="allgather_reducescatter",
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_ep_weight_filter=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            policy="resident",
            num_redundant_experts=extra,
            communicator=communicator,
            window_size=64,
            step_interval=32,
        ),
    )


@pytest.mark.parametrize("extra", [8, 16])
def test_resident_loads_all_primaries_and_protects_replay(
    monkeypatch, default_vllm_config, extra
):
    config = default_vllm_config
    pc = _parallel(monkeypatch, extra)
    config.parallel_config = pc
    assert not pc.enable_ep_weight_filter
    assert pc.eplb_config.communicator == "torch_gloo"
    model = _Model(config)
    front, tail = model.moe_layers
    expected = torch.arange(336, 384 + extra // 8) % 384
    assert torch.equal(front.resident_local_experts, expected)
    assert not front.eplb_protect_tail and tail.eplb_protect_tail
    config.speculative_config = fake_speculative_config(
        method="dspark", draft_enable_eplb=False
    )
    with pytest.raises(ValueError, match="without a draft"):
        init_resident_weights(model, config)


@pytest.mark.parametrize("extra", [0, 8, 16])
def test_inkling_tp8_resident_dispatch(make_moe, monkeypatch, extra):
    model, config = make_tp8_moe(make_moe, monkeypatch, extra)
    config.parallel_config = _parallel(
        monkeypatch, extra, tp=8, communicator="symm_mem"
    )
    model._init_moe(config, model.mlps)
    res = ResidentState(model, 8, 7, config.model_config)
    assert res.active_slot_mask[0].equal(torch.arange(256 + extra) < 256)
    topology = 256 + extra, 1, 1, 8

    def plan(history):
        stats = res.stats(history, topology)
        return ResidentEplbPolicy().rebalance_experts(stats, res.host_map).chunk(2, 1)

    history = torch.zeros(32, 1, 256, dtype=torch.int32)
    history[:, :, :6] = 8192
    slots, active = plan(history[:1])
    inverse, counts = res.maps(slots, active.bool())
    load = torch.zeros_like(slots, dtype=torch.int32)
    model.set_eplb_state(load, inverse, counts)
    monkeypatch.setattr(
        torch.ops._moe_C, "eplb_local_split_dispatch", object(), raising=False
    )
    res.bind_split_routes(model, inverse, load)
    desc = model.moe_layers[0].eplb_state.split_route_cfg
    if extra:
        assert desc[:512].view(2, 256).equal(inverse[0].T)
        assert desc[-1] == 6 and desc[768:774].equal(torch.arange(6))
        assert res.lag0 == (True,) and res.full_routes == 8192 * 6
        # Six equal peaks cannot be reduced by adding one more copy.
        assert plan(history[:31])[1].sum() == 262
        assert plan(history)[1].sum() == 256
    else:
        assert desc is None and inverse.shape == (1, 256, 1)
        history.fill_(1)
        history[:, :, :8] = 128
        assert plan(history)[0].equal(res.host_map)


@pytest.mark.parametrize("extra,comm", [(4, "symm_mem"), (16, "torch_gloo")])
def test_invalid_resident_tp8_config(monkeypatch, extra, comm):
    with pytest.raises(ValueError, match="Resident EPLB"):
        _parallel(monkeypatch, extra, tp=8, communicator=comm)


def test_resident_prefix_prefers_local_dormant_weights():
    old = torch.tensor([[0, 1, 2, 2, 3, 0]] * 3)
    new = old.clone()
    new[0] = torch.tensor([2, 1, 0, 0, 3, 2])
    new[1, 2] = 3
    new[2, 1] = 3
    left, right = (plan_resident_transfer(old, new, 0, r, 3) for r in range(2))
    assert left.end == right.end == 2
    assert left.sends == [(0, 2, 0, 0), (0, 0, 0, 1)]
    assert right.sends == [(0, 2, 1, 0), (0, 0, 1, 1), (1, 1, 0, 2)]
    assert left.rows[1] == ([2], [2])


class _SharedBuffers(SymmMemEplbCommunicator):
    def __init__(self, buffers, rank, group):
        self._peer_buffers = buffers
        self._buffer = buffers[rank]
        self.group = group

    def _barrier(self):
        dist.barrier(group=self.group)


def _resident_cycle(rank, path, buffers, mode):
    dist.init_process_group(
        "gloo", init_method=path, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        ep = GroupCoordinator([[0, 1]], rank, "gloo", use_device_communicator=False)
        group = GroupCoordinator([[0, 1]], rank, "gloo", use_device_communicator=False)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(torch, "Event", torch.cpu.Event)
            mp.setattr(current_platform, "supports_eplb", lambda: True)
            mp.setattr(eplb_state, "get_ep_group", lambda: ep)
            mp.setattr(eplb_state, "get_eplb_group", lambda: group)
            mp.setattr(async_worker, "get_eplb_group", lambda: group)
            mp.setattr(eplb_state, "get_node_count", lambda: 1)
            if mode != "gloo":
                mp.setattr(
                    eplb_state,
                    "create_eplb_communicator",
                    lambda *a, **kw: _SharedBuffers(buffers, rank, group.cpu_group),
                )
            _run_resident_cycle(rank, group.cpu_group, mode)
    finally:
        dist.destroy_process_group()


def _run_resident_cycle(rank, group, mode):
    config = ParallelConfig(
        enable_eplb=True,
        enable_expert_parallel=True,
        data_parallel_size=2,
        data_parallel_size_local=2,
        distributed_executor_backend="mp",
        eplb_config=EPLBConfig(
            policy="resident",
            num_redundant_experts=2,
            communicator="torch_gloo" if mode == "gloo" else "symm_mem",
            window_size=32,
            step_interval=32,
        ),
    )
    state = eplb_state.EplbState(config, torch.device("cpu"))

    class CycleModel(_EplbTestModel):
        resident_initial = torch.tensor([0, 1, 2, 2, 3, 0])

    model = CycleModel(4, 2)
    model.num_moe_layers = 2
    model.moe_layers = [_Layer(i, 3 * rank, 6) for i in range(2)]
    local = slice(3 * rank, 3 * rank + 3)
    ids = model.resident_initial[local]
    model.expert_weights = [[ids.clone(), ids.byte() + 10] for _ in model.moe_layers]
    state.add_model(model, _EplbTestModelConfig("resident"))
    (ms,) = state.model_states.values()
    target = ms.physical_to_logical_map.clone()
    active = ms.resident.active_slot_mask.clone()

    class Placement(ResidentEplbPolicy):
        def rebalance_experts(self, stats, old_global_expert_indices=None):
            return torch.cat((target, active), 1)

    state.policy = Placement()
    cycle = (state, None, False, 0, group)
    ms.expert_load_pass[0, 0] = rank + 1
    state.step()
    if mode == "cancel":
        state.rearrange()
        if rank == 1:
            target[0, 0] = 4
        with pytest.raises(EplbPolicyProcessError):
            async_worker._transfer_cycle(*cycle)
        target[0, 0] = 0
        if rank == 1:
            state.async_worker_stop.set()
        async_worker._transfer_cycle(*cycle)
        assert not ms.rebalanced and ms.pending_result is None
        return

    class CheckPublication(TorchFunctionMode):
        def __torch_function__(self, func, types, args: tuple = (), kwargs=None):
            if func is torch.Tensor.copy_ and args[0].data_ptr() in route_ptrs:
                route_ptrs.remove(args[0].data_ptr())
                for i in range(start, end):
                    weights, scales = model.expert_weights[i]
                    assert torch.equal(weights, target[i, local])
                    assert torch.equal(scales, target[i, local].byte() + 10)
            return func(*args, **(kwargs or {}))

    active[0, 5] = True
    for move in (False, True):
        before = ms.physical_to_logical_map.clone()
        if move:
            target[0] = torch.tensor([2, 1, 0, 0, 3, 2])
            target[1, 2] = 3
            active[1, 2] = True
        state.rearrange()
        state.rearrange_event.wait()
        assert ms.last_expert_load[0, 0] == 3
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(async_worker._transfer_cycle, *cycle)
            try:
                for end in [1, 2] if mode == "gloo" else [2]:
                    start = ms.num_committed_layers
                    deadline = time.monotonic() + 20
                    while ms.pending_result is None:
                        if task.done():
                            task.result()
                        assert time.monotonic() < deadline
                        time.sleep(0.001)
                    assert ms.pending_result.layer_idx == end - 1
                    assert torch.equal(
                        ms.physical_to_logical_map[start:], before[start:]
                    )
                    route_ptrs = {
                        ms.physical_to_logical_map[start].data_ptr(),
                        ms.logical_to_physical_map[start].data_ptr(),
                    }
                    with CheckPublication():
                        state.step()
                    assert not route_ptrs
                    assert ms.num_committed_layers == end
                task.result(timeout=5)
            finally:
                if not task.done():
                    state.async_worker_stop.set()
        assert not ms.rebalanced and state.expert_rearrangement_step == 0
        assert ms.expert_load_window[0, 0, 0] == rank + 1
        assert torch.equal(ms.physical_to_logical_map, target)
        assert torch.equal(ms.resident.active_slot_mask, active)
        inverse, counts = ms.resident.maps(target, active)
        assert torch.equal(ms.logical_to_physical_map, inverse)
        assert torch.equal(ms.logical_replica_count, counts)


@pytest.mark.parametrize("mode", ["gloo", "packed", "cancel"])
def test_resident_async_transfers(tmp_path, mode):
    buffers = [
        [
            torch.empty(3, dtype=dtype).share_memory_()
            for dtype in (torch.int64, torch.uint8)
        ]
        for _ in range(2)
    ]
    torch.multiprocessing.spawn(
        _resident_cycle, args=(f"file://{tmp_path / 'group'}", buffers, mode), nprocs=2
    )


class _Peers(SingleRankGroup):
    world_size = 8
    rank_in_group = 7

    supported = 0

    def cpu_all_reduce_(self, votes):
        self.supported = votes.add_(7).item()


@pytest.fixture
def resident_model(monkeypatch, default_vllm_config):
    default_vllm_config.parallel_config = _parallel(monkeypatch)
    return _Model(default_vllm_config)


def test_primary_first_routes_and_peer_fallback(monkeypatch, resident_model):
    res = ResidentState(resident_model, 8, 7, _Config("resident"))
    active = res.active_slot_mask[0].clone()
    active[[48, 398]] = True
    inverse, _ = res.maps(res.host_map[0], active)
    cfg = res._split_cfg(inverse)
    assert inverse[48].tolist() == [48, 50]
    assert cfg[48] == 48 | (50 << 9) | (2 << 18)
    assert cfg[384] == (398 << 9) | (1 << 24)
    assert cfg[385] == 48 | (50 << 9) | (1 << 18)
    assert (cfg[386:] >> 9).eq(511).all()

    peers = _Peers()
    monkeypatch.setattr(symm_dispatch, "get_ep_group", lambda: peers)
    load = torch.zeros_like(res.host_map)
    routes, _ = res.maps(res.host_map, res.active_slot_mask)
    assert (res._split_cfg(routes[0])[384].item() >> 24) & 255 == 255
    assert res.bind_split_routes(resident_model, routes, load) is None
    assert peers.supported == 7
    assert resident_model.moe_layers[0].eplb_state.split_route_cfg is None


def test_idle_receives_vs_probes(monkeypatch, resident_model, default_vllm_config):
    monkeypatch.setattr(torch, "Event", torch.cpu.Event)
    monkeypatch.setattr(eplb_state, "get_ep_group", _Peers)
    monkeypatch.setattr(eplb_state, "get_eplb_group", _Peers)
    monkeypatch.setattr(SymmSplitDispatch, "create", lambda *_: object())
    ctl = EPLBController(default_vllm_config.parallel_config, torch.device("cpu"))
    ctl.prepare_load()
    assert ctl.maybe_register_model(resident_model, _Config("resident"))
    (ms,) = ctl.state.model_states.values()
    recv = ms.model.moe_layers[0].eplb_state.split_recv_stats

    class Runner:
        eplb = ctl

        @step_eplb_after(is_dummy=True)
        def dummy(self, **kwargs):
            recv[0] += 7

    dummy = Runner().dummy
    dummy(allow_skip_drafts=True)
    dummy()
    dummy(is_profile=True, allow_skip_drafts=True)
    assert ms.expert_load_window[0, 0, 336] == 7
    assert not ms.expert_load_window[1].any() and not recv.any()
    recv[0] = 3
    with pytest.raises(RuntimeError), ctl.suppress():
        dummy(skip_eplb=True)
        assert recv[0] == 10
        raise RuntimeError
    assert recv[0] == 3 and ctl.state.should_record_tensor.item()
    assert ctl.state.expert_load_window_step == 2


def _experts(monkeypatch, config, backend=None):
    monkeypatch.setattr(mega, "current_platform", CpuPlatform)
    monkeypatch.setattr(
        CpuPlatform, "get_device_capability", lambda **kw: DeviceCapability(10, 0)
    )
    monkeypatch.setattr(deep_gemm, "_import_deep_gemm", lambda: backend)

    class Experts(mega.DeepGemmMegaMoEExperts):
        def _synchronize_first_launch(self):
            pass

        def get_symm_buffer(self):
            return backend

    shared = torch.nn.Module()
    for name, n in (("gate_up_proj", 256), ("down_proj", 128)):
        op = torch.nn.Module()
        op.weight = torch.empty(n, 128, dtype=torch.float8_e4m3fn)
        op.weight_scale = torch.empty(n, 4, dtype=torch.uint8)
        setattr(shared, name, op)
    return Experts(
        config,
        num_experts=6,
        num_local_experts=3,
        experts_start_idx=3,
        num_logical_experts=4,
        top_k=1,
        hidden_size=128,
        intermediate_size=128,
        max_num_tokens=8192,
        activation=mega.MegaMoEActivation(),
        weight_format=mega.MEGA_MOE_MXFP4,
        shared_experts=shared if backend else None,
    )


def test_megamoe_reload_uses_committed_slots(monkeypatch, default_vllm_config):
    layer = _experts(monkeypatch, default_vllm_config)
    shards = {
        f"{i}.{proj}.{name}": torch.full((128, k), i + offset, dtype=torch.uint8)
        for name, k, offset in (("weight", 64, 1), ("weight_scale", 4, 10))
        for proj in ("w1", "w2", "w3")
        for i in range(4)
    }
    for slots in (None, torch.tensor([2, 3, 0])):
        layer.resident_local_experts = slots
        assert len(set(layer.load_weights(shards.items()))) == 4
        expected = [3, 0, 1] if slots is None else slots.tolist()
        for proj in ("w13", "w2"):
            weight = layer.get_parameter(f"{proj}_weight")
            scale = layer.get_parameter(f"{proj}_weight_scale")
            for slot, i in enumerate(expected):
                assert weight[slot].eq(i + 1).all()
                assert scale[slot].T.view(torch.uint8).eq(i + 10).all()


def test_split_dispatch_accounts_once(monkeypatch, default_vllm_config):
    from vllm.forward_context import ForwardContext, override_forward_context

    class Runtime:
        num_max_tokens_per_rank = 9600
        x = x_sf = topk_weights = shared_l1_acts_sf = torch.zeros(8192, 1)
        topk_idx = torch.zeros_like(x, dtype=torch.long)

        def get_block_m_for_mega_moe(self, *args):
            return 240

        done = object()
        private_ids = torch.zeros_like(topk_idx)

        def dispatch(self, ids, padding, cfg, out_ids):
            self.physical = out_ids
            return self

        def wait_event(self, event):
            assert event is self.done and self.private_ids[0, 0] == 1
            self.physical.fill_(2)

        def fp8_fp4_mega_moe(
            self,
            *args,
            num_shared_experts=1,
            shared_l1_weights,
            shared_l2_weights,
            num_tokens_for_block_m,
            **kw,
        ):
            assert "split_route_cfg" not in kw and "max_splits" not in kw
            assert self.topk_idx[0, 0] == (2 if split else 1)
            if split:
                kw["cumulative_local_expert_recv_stats"][0] += 1
            else:
                assert "cumulative_local_expert_recv_stats" not in kw

        bf16_mega_moe = get_symm_buffer_for_mega_moe = fp8_fp4_mega_moe

    buf = Runtime()

    def stage(x, w, ids, y, sf, out_ids, out_weights, *, eplb_state, **kw):
        out_ids.copy_(ids)
        if eplb_state is not None:
            eplb_state.expert_load_view[0] += 1

    monkeypatch.setattr(mega, "get_ep_group", _Peers)
    monkeypatch.setattr(mega.envs, "VLLM_MOE_SKIP_PADDING", True)
    monkeypatch.setattr(mega, "prepare_megamoe_inputs", stage)
    layer = _experts(monkeypatch, default_vllm_config, buf)
    state = layer.eplb_state
    state.split_recv_stats = state.expert_load_view = torch.zeros(3)
    state.split_route_cfg = torch.zeros(6)
    state.symm_split_dispatch = buf
    for split in (True, False):
        padding = torch.zeros(8192, dtype=torch.bool) if split else None
        with override_forward_context(ForwardContext({}, {}, {}, is_padding=padding)):
            layer(buf.x, buf.x, torch.ones_like(buf.topk_idx))
        assert state.split_recv_stats[0] == 1
        state.split_recv_stats.zero_()
