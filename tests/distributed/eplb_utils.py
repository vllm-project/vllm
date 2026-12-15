# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import atexit
import os
import random
import threading
import time
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed.eplb import async_worker
from vllm.distributed.eplb import eplb_state as eplb_state_module
from vllm.distributed.eplb.eplb_communicator import TorchDistGlooStagedEplbCommunicator
from vllm.distributed.eplb.rebalance_execute import move_from_buffer, transfer_layer
from vllm.distributed.parallel_state import init_distributed_environment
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


def set_env_vars_and_device(env: dict[str, str]) -> None:
    update_environment_variables(env)
    local_rank = os.environ["LOCAL_RANK"]
    accelerator_type = torch.accelerator.current_accelerator().type
    device = torch.device(f"{accelerator_type}:{local_rank}")
    torch.accelerator.set_device_index(device)

    backend = "xccl" if current_platform.is_xpu() else "nccl"

    # Create a minimal vllm config for init_distributed_environment
    vllm_config = VllmConfig()
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(backend=backend)
    atexit.register(_destroy_process_group_if_initialized)
    # Ensure each worker process has the same random seed
    random.seed(42)
    torch.manual_seed(42)


def _destroy_process_group_if_initialized() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


# Only turns a deadlock into a failure; a healthy job finishes in milliseconds.
ASYNC_JOB_TIMEOUT_S = 60


class _RollPolicy:
    """Moves every physical expert one slot to the right."""

    calls = 0

    def rebalance_experts(self, stats, old_map):
        self.calls += 1
        return torch.roll(old_map, 1, dims=1)

    def close(self):
        pass


def make_async_eplb_state(
    monkeypatch: pytest.MonkeyPatch, device: torch.device, num_models: int = 1
) -> SimpleNamespace:
    """Build async EPLB over the current EP group for models of two layers and
    four experts. The weight row of an expert is `(model, layer, expert)`.

    Records the `(model, layer)` of every transfer and apply. One that is in
    `run.fail_transfer` or `run.fail_apply` raises instead. A transfer sets
    `run.at_gate` and waits for `run.gate`.
    """
    run = SimpleNamespace(
        transfers=[],
        applied=[],
        fail_transfer=set(),
        fail_apply=set(),
        gate=threading.Event(),
        at_gate=threading.Event(),
        policy=_RollPolicy(),
    )
    run.gate.set()

    def gated_transfer_layer(*, expert_weights, **kwargs):
        layer = tuple(expert_weights[0][0, :2].tolist())
        run.at_gate.set()
        assert run.gate.wait(ASYNC_JOB_TIMEOUT_S)
        metadata = transfer_layer(expert_weights=expert_weights, **kwargs)
        # Only now, because a peer would wait for this rank in the transfer.
        if layer in run.fail_transfer:
            raise RuntimeError(f"injected transfer failure at {layer}")
        run.transfers.append(layer)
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
    # Plan in the worker thread, so tests can count policy calls.
    monkeypatch.setattr(eplb_state_module, "EplbPolicyProcess", lambda policy: policy)

    state = run.state = eplb_state_module.EplbState(ParallelConfig(), device)
    if state.device_index is None:
        pytest.skip("Async EPLB needs a CUDA or XPU device")
    state.is_async = True
    state.policy = run.policy
    state.expert_load_window_size = 2
    # Large enough that finishing a cycle never triggers another one; tests
    # start each rearrangement with start_async_rearrangement().
    state.expert_rearrangement_step_interval = 1000
    eplb_group = async_worker.get_eplb_group()
    for m in range(num_models):
        rows = torch.cartesian_prod(torch.tensor([m]), torch.arange(2), torch.arange(4))
        weights = [
            layer.chunk(eplb_group.world_size)[eplb_group.rank_in_group].to(device)
            for layer in rows.int().chunk(2)
        ]
        mapping = torch.arange(4, device=device).repeat(2, 1)
        loads = torch.zeros(2, 4, dtype=torch.int32, device=device)
        state.model_states[f"model{m}"] = eplb_state_module.EplbModelState(
            physical_to_logical_map=mapping,
            physical_to_logical_map_buffer=mapping,
            logical_to_physical_map=mapping.clone().unsqueeze(-1),
            logical_replica_count=torch.ones_like(mapping),
            expert_load_pass=loads,
            expert_load_pass_buffer=loads,
            expert_load_window=torch.zeros_like(loads).repeat(2, 1, 1),
            last_expert_load=torch.ones_like(loads),
            model_name=f"model{m}",
            model=SimpleNamespace(
                num_moe_layers=2,
                num_logical_experts=4,
                num_physical_experts=4,
                num_expert_groups=1,
                expert_weights=[[layer] for layer in weights],
            ),
            expert_buffer=[torch.empty_like(weights[0])],
            eplb_stats=None,
            device_index=None,
            communicator=TorchDistGlooStagedEplbCommunicator(eplb_group.cpu_group),
        )
    state.start_async_loop()
    return run


def assert_placements_match_applied(run) -> None:
    """Every apply moved each expert, its weights and map entries, one slot on."""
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
    state.prepare_forward(SimpleNamespace(compile_factors=dict), 0)


def start_async_rearrangement(state) -> None:
    """Run the step that reaches the rearrangement interval."""
    state.expert_rearrangement_step = state.expert_rearrangement_step_interval - 1
    state.step()


def async_cycle_running(state) -> bool:
    return state.async_runner.cycle_running


def finish_async_cycle(state) -> None:
    """Step until the running async cycle has applied every layer."""
    deadline = time.monotonic() + ASYNC_JOB_TIMEOUT_S
    while async_cycle_running(state):
        assert time.monotonic() < deadline, "async EPLB job hung"
        run_forward(state)
        state.step()
        time.sleep(0.001)
    run_forward(state)
