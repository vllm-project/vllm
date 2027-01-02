# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import atexit
import functools
import os
import random
import threading
import time
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp
from transformers import Qwen3MoeConfig

from tests.config_utils import create_test_model_config
from vllm.config import (
    EPLBConfig,
    ModelConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.eplb import async_worker
from vllm.distributed.eplb import eplb_state as eplb_state_module
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.distributed.eplb.policy import AbstractEplbPolicy
from vllm.distributed.eplb.policy_process import EplbPolicyProcess
from vllm.distributed.eplb.rebalance_execute import move_from_buffer, transfer_layer
from vllm.distributed.parallel_state import init_distributed_environment
from vllm.model_executor.models.interfaces import MixtureOfExperts
from vllm.platforms import current_platform
from vllm.utils.system_utils import update_environment_variables

mp.set_start_method("spawn", force=True)


def _distributed_worker_wrapper(fn, env, world_size, args, rank, skip_queue):
    try:
        fn(env, world_size, *args)
    except BaseException as exc:
        if isinstance(exc, pytest.skip.Exception):
            skip_queue.put((rank, str(exc)))
            return
        raise


def distributed_run(fn, world_size, *args):
    number_of_processes = world_size
    processes: list[mp.Process] = []
    skip_queue: mp.SimpleQueue = mp.SimpleQueue()
    for i in range(number_of_processes):
        env: dict[str, str] = {}
        env["RANK"] = str(i)
        env["LOCAL_RANK"] = str(i)
        env["WORLD_SIZE"] = str(number_of_processes)
        env["LOCAL_WORLD_SIZE"] = str(number_of_processes)
        env["MASTER_ADDR"] = "localhost"
        env["MASTER_PORT"] = "12345"
        p = mp.Process(
            target=_distributed_worker_wrapper,
            args=(fn, env, world_size, args, i, skip_queue),
        )
        processes.append(p)
        p.start()

    for p in processes:
        p.join()

    skipped: list[tuple[int, str]] = []
    while not skip_queue.empty():
        rank, reason = skip_queue.get()
        skipped.append((rank, reason))

    if len(skipped) == number_of_processes:
        reason = skipped[0][1]
        pytest.skip(reason)
    if 0 < len(skipped) < number_of_processes:
        skipped_ranks = sorted(rank for rank, _ in skipped)
        raise AssertionError(
            "Distributed test had partial skips; expected either all ranks "
            f"to skip or none. Skipped ranks: {skipped_ranks}, "
            f"total ranks: {number_of_processes}"
        )

    for p in processes:
        assert p.exitcode == 0


def set_env_vars_and_device(
    env: dict[str, str], timeout: timedelta | None = None
) -> None:
    update_environment_variables(env)
    local_rank = os.environ["LOCAL_RANK"]
    accelerator_type = torch.accelerator.current_accelerator().type
    device = torch.device(f"{accelerator_type}:{local_rank}")
    torch.accelerator.set_device_index(device)

    backend = "xccl" if current_platform.is_xpu() else "nccl"

    # Create a minimal vllm config for init_distributed_environment
    vllm_config = VllmConfig()
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(backend=backend, timeout=timeout)
    atexit.register(_destroy_process_group_if_initialized)
    # Ensure each worker process has the same random seed
    random.seed(42)
    torch.manual_seed(42)


def _destroy_process_group_if_initialized() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


# Long enough to catch only a deadlock. A healthy job takes milliseconds.
ASYNC_JOB_TIMEOUT_S = 60


class ExpertModel(MixtureOfExperts):
    """An MoE model with expert weights only. EPLB never runs its layers."""

    moe_layers = ()
    num_shared_experts = 0

    def __init__(
        self,
        expert_weights: list[list[torch.Tensor]],
        num_logical_experts: int,
        num_physical_experts: int,
    ) -> None:
        self.expert_weights = expert_weights
        self.num_moe_layers = len(expert_weights)
        self.num_logical_experts = num_logical_experts
        self.num_routed_experts = num_logical_experts
        self.num_expert_groups = num_logical_experts
        self.num_physical_experts = num_physical_experts
        self.num_redundant_experts = num_physical_experts - num_logical_experts
        self.num_local_physical_experts = len(expert_weights[0][0])

    def set_eplb_state(
        self, expert_load_view, logical_to_physical_map, logical_replica_count
    ) -> None:
        pass

    def update_physical_experts_metadata(
        self, num_physical_experts, num_local_physical_experts
    ) -> None:
        raise NotImplementedError


@functools.cache
def moe_model_config(index: int) -> ModelConfig:
    """The config of the model with this index."""
    # EPLB keys models by config hash, so each index needs its own config.
    return create_test_model_config(
        Qwen3MoeConfig(
            architectures=["Qwen3MoeForCausalLM"], num_hidden_layers=index + 1
        )
    )


def make_eplb_state(
    models: list[ExpertModel],
    device: torch.device,
    communicator: str = "torch_gloo",
    shift: int = 1,
) -> EplbState:
    """Set up async EPLB with a policy that moves every expert `shift` slots to
    the right.
    """

    # Defined here, so that the policy process does not import this module.
    class RollPolicy(AbstractEplbPolicy):
        def rebalance_experts(self, stats, old_global_expert_indices=None):
            return torch.roll(old_global_expert_indices, shift, dims=1)

    class RollEplbState(EplbState):
        def create_policy(self) -> AbstractEplbPolicy:
            return RollPolicy()

    # Too long to start a cycle by itself. Tests call
    # start_async_rearrangement() instead.
    eplb_config = EPLBConfig(
        window_size=2, step_interval=1000, use_async=True, communicator=communicator
    )
    state = RollEplbState(ParallelConfig(eplb_config=eplb_config), device)
    if state.device_index is None:
        pytest.skip("Async EPLB needs a CUDA or XPU device")
    for index, model in enumerate(models):
        state.add_model(model, moe_model_config(index), f"model{index}")
    state.start_async_loop()
    return state


def make_async_eplb_state(
    monkeypatch: pytest.MonkeyPatch, device: torch.device, num_models: int = 1
) -> SimpleNamespace:
    """Build async EPLB for models of two layers and four experts. The weight row
    of an expert is `(model, layer, expert)`.

    The returned `run` identifies a layer as `(model, layer)`:
        num_plans, transfers, applied: What ran so far.
        fail_apply: The apply of these layers raises.
        fail_transfer: The transfer of these layers raises once, at its end.
        gated: The transfer of these layers sets `at_gate` at its end, and then
            waits for `gate`.
    """
    run = SimpleNamespace(
        transfers=[],
        applied=[],
        fail_transfer=set(),
        fail_apply=set(),
        gated=set(),
        num_plans=0,
        gate=threading.Event(),
        at_gate=threading.Event(),
    )
    rebalance_experts = EplbPolicyProcess.rebalance_experts

    def counted_rebalance_experts(*args):
        run.num_plans += 1
        return rebalance_experts(*args)

    def gated_transfer_layer(*, expert_weights, **kwargs):
        layer = tuple(expert_weights[0][0, :2].tolist())
        metadata = transfer_layer(expert_weights=expert_weights, **kwargs)
        run.transfers.append(layer)
        # Block after the transfer, because the peer needs this rank in it.
        if layer in run.gated:
            run.at_gate.set()
            assert run.gate.wait(ASYNC_JOB_TIMEOUT_S)
        if layer in run.fail_transfer:
            run.fail_transfer.remove(layer)
            raise RuntimeError(f"injected transfer failure at {layer}")
        return metadata

    def recorded_move_from_buffer(*, expert_weights, **kwargs):
        layer = tuple(expert_weights[0][0, :2].tolist())
        if layer in run.fail_apply:
            raise RuntimeError(f"injected apply failure at {layer}")
        move_from_buffer(expert_weights=expert_weights, **kwargs)
        run.applied.append(layer)

    monkeypatch.setattr(async_worker, "transfer_layer", gated_transfer_layer)
    monkeypatch.setattr(
        eplb_state_module, "move_from_buffer", recorded_move_from_buffer
    )
    monkeypatch.setattr(
        EplbPolicyProcess, "rebalance_experts", counted_rebalance_experts
    )

    group = async_worker.get_eplb_group()
    models = []
    for m in range(num_models):
        rows = torch.cartesian_prod(torch.tensor([m]), torch.arange(2), torch.arange(4))
        weights = [
            [layer.chunk(group.world_size)[group.rank_in_group].to(device)]
            for layer in rows.int().chunk(2)
        ]
        models.append(ExpertModel(weights, 4, 4))
    run.state = make_eplb_state(models, device)
    return run


def assert_placements_match_applied(run) -> None:
    """Each apply moved the weights and the map entries of a layer by one slot."""
    group = async_worker.get_eplb_group()
    for m, model_state in enumerate(run.state.model_states.values()):
        for layer, (weight,) in enumerate(model_state.model.expert_weights):
            placement = torch.arange(4).roll(run.applied.count((m, layer)))
            assert torch.equal(
                model_state.physical_to_logical_map[layer].cpu(), placement
            )
            assert torch.equal(
                model_state.logical_to_physical_map[layer, :, 0].cpu(),
                placement.argsort(),
            )
            local = placement.chunk(group.world_size)[group.rank_in_group]
            assert weight.tolist() == [[m, layer, expert] for expert in local.tolist()]


def run_forward(state) -> None:
    """What the model runner calls before a forward."""
    state.prepare_forward(moe_model_config(0), 0)


def start_async_rearrangement(state) -> None:
    """Run the step that starts a rearrangement."""
    state.expert_rearrangement_step = state.expert_rearrangement_step_interval - 1
    state.step()


def async_layers_pending(state) -> bool:
    return state.async_runner.layers_pending


def step_until(state, condition) -> None:
    """Run forwards and steps until the condition holds."""
    deadline = time.monotonic() + ASYNC_JOB_TIMEOUT_S
    while not condition():
        assert time.monotonic() < deadline, "async EPLB job hung"
        run_forward(state)
        state.step()
        time.sleep(0.001)


def finish_async_cycle(state) -> None:
    """Step until the running cycle has applied every layer."""
    step_until(state, lambda: not async_layers_pending(state))
    run_forward(state)
