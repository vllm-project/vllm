# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.v1.worker.sentinel.expert_reload import _placement_weight_loader


def test_reload_every_local_replica_before_deferred_processing():
    """Reload recovered placement and every local replica using physical IDs."""
    weights = torch.full((3,), -1.0)
    pending = []

    def buffer(param, loaded_weight, expert_id, return_success=False):
        pending.append((param, loaded_weight, expert_id))
        return True if return_success else None

    load = _placement_weight_loader(buffer, {2: [4, 5], 0: [6]}, 4, 8)
    assert load(weights, torch.tensor(20.0), 2, True)
    assert load(weights, torch.tensor(10.0), 0, True)
    assert not load(weights, torch.tensor(99.0), 6, True)
    assert not load(weights, torch.tensor(99.0), 1, True)
    assert torch.equal(weights, torch.full((3,), -1.0))
    for param, value, physical_id in pending:
        param[physical_id - 4].copy_(value)
    assert torch.equal(weights, torch.tensor([20.0, 20.0, 10.0]))


def test_preserve_global_activation_scales_for_nonlocal_experts():
    """Preserve global activation scales even when no weight slots are local."""
    scales = torch.zeros(8)

    def load_scale(param, loaded_weight, weight_name, expert_id, return_success=False):
        param[expert_id].copy_(loaded_weight)
        return True if return_success else None

    load = _placement_weight_loader(load_scale, {}, 4, 8, use_global_sf=True)
    for expert_id in range(8):
        assert load(
            scales, torch.tensor(float(expert_id)), "input_scale", expert_id, True
        )
    assert torch.equal(scales, torch.arange(8, dtype=scales.dtype))


def test_amax_activation_quant_avoids_dead_ep_group_after_scale_down(monkeypatch):
    """During FT scale_down reload, amax reduction must use surviving CPU groups
    rather than the dead ep_group.device_group."""
    from types import SimpleNamespace

    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        amax_for_moe_activation_quant,
    )

    class _FakeWork:
        def wait(self):
            return True

    class _SurvivingCpuGroup:
        def __init__(self, remote_max: float):
            self.remote_max = remote_max
            self.calls = 0

        def allreduce(self, tensors, opts):
            assert opts.reduceOp == torch.distributed.ReduceOp.MAX
            self.calls += 1
            tensors[0].fill_(max(float(tensors[0].item()), self.remote_max))
            return _FakeWork()

    surv_dp_cpu = _SurvivingCpuGroup(remote_max=9.5)
    surv_tp_cpu = _SurvivingCpuGroup(remote_max=12.0)

    def _fail_dead_ep(*args, **kwargs):
        raise AssertionError("Must not call all_reduce on dead ep_group.device_group")

    monkeypatch.setattr(torch.distributed, "all_reduce", _fail_dead_ep)
    monkeypatch.setattr(
        parallel_state,
        "get_dp_group",
        lambda: SimpleNamespace(dead_dp_ranks={5}, world_size=8, cpu_group=surv_dp_cpu),
    )
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=2, cpu_group=surv_tp_cpu),
    )
    monkeypatch.setattr(
        parallel_state,
        "get_ep_group",
        lambda: SimpleNamespace(device_group="DEAD_EP_GROUP"),
    )

    out = amax_for_moe_activation_quant(torch.tensor([1.0, 3.5]), enable_eplb=True)
    assert float(out.item()) == 12.0
    assert surv_dp_cpu.calls == 1
    assert surv_tp_cpu.calls == 1
