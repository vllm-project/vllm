# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for starting from an expert placement checkpoint.

`EPLBConfig.init_placement_path` names a placement for experts that were loaded
in the default one, so starting from it means moving their weights. The moves
here run between two real ranks, on CPU over Gloo.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import vllm.config.parallel as parallel_config_module
import vllm.distributed.eplb.eplb_state as eplb_state_module
from vllm.config import ParallelConfig
from vllm.config.parallel import EPLBConfig
from vllm.config.utils import hash_config_cached
from vllm.distributed.eplb.eplb_state import EplbLayerState, EplbState

NUM_RANKS = 2
SLOTS_PER_RANK = 3
# 4 experts in 6 slots. Layer 0 replicates experts 1 and 3, layer 1 expert 0
# twice.
DEFAULT_PLACEMENT = [0, 1, 2, 3, 0, 1]
CHECKPOINT = [[3, 0, 1, 2, 3, 1], [0, 2, 0, 1, 3, 0]]


def _held_by(rank: int, placement: list[int], layer: int) -> list[float]:
    """What the slots of `rank` hold: an expert's weight is 10 * layer + expert."""
    start = rank * SLOTS_PER_RANK
    return [10.0 * layer + e for e in placement[start : start + SLOTS_PER_RANK]]


class _Model:
    """Two MoE layers whose experts were loaded in the default placement."""

    num_moe_layers = len(CHECKPOINT)
    num_routed_experts = num_logical_experts = 4
    num_redundant_experts = 2
    num_physical_experts = NUM_RANKS * SLOTS_PER_RANK
    num_local_physical_experts = SLOTS_PER_RANK
    num_expert_groups = 1
    num_shared_experts = 0

    def __init__(self, rank: int):
        self.expert_weights = [
            [torch.tensor(_held_by(rank, DEFAULT_PLACEMENT, layer)).unsqueeze(1)]
            for layer in range(self.num_moe_layers)
        ]
        self.moe_layers = [
            SimpleNamespace(eplb_state=EplbLayerState())
            for _ in range(self.num_moe_layers)
        ]

    def set_eplb_state(self, *args) -> None:
        pass


class _ModelConfig:
    model = "placement-checkpoint"

    def compile_factors(self) -> dict[str, object]:
        return {"model": self.model}


def _no_eplb_group():
    raise AssertionError("rebalance=False creates no EPLB group")


def _start_from_checkpoint(
    rank: int, init_method: str, path: str, rebalance: bool
) -> None:
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=NUM_RANKS
    )
    group = SimpleNamespace(
        device_group=dist.group.WORLD,
        cpu_group=dist.group.WORLD,
        world_size=NUM_RANKS,
        rank_in_group=rank,
    )
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                parallel_config_module.current_platform, "supports_eplb", lambda: True
            )
            patch.setattr(eplb_state_module, "CpuGpuEvent", MagicMock)
            patch.setattr(eplb_state_module, "PIN_MEMORY", False)
            patch.setattr(eplb_state_module, "get_ep_group", lambda: group)
            patch.setattr(
                eplb_state_module,
                "get_eplb_group",
                (lambda: group) if rebalance else _no_eplb_group,
            )
            state = EplbState(
                ParallelConfig(
                    tensor_parallel_size=NUM_RANKS,
                    distributed_executor_backend="mp",
                    enable_expert_parallel=True,
                    enable_eplb=True,
                    eplb_config=EPLBConfig(
                        window_size=4,
                        step_interval=8,
                        use_async=False,
                        communicator="torch_gloo",
                        init_placement_path=path,
                        rebalance=rebalance,
                    ),
                ),
                torch.device("cpu"),
            )
            model, model_config = _Model(rank), _ModelConfig()
            state.add_model(model, model_config)
        model_state = state.model_states[hash_config_cached(model_config)]

        # The map is the checkpoint's, and every slot holds the expert it names.
        assert model_state.physical_to_logical_map.tolist() == CHECKPOINT
        for layer, placement in enumerate(CHECKPOINT):
            held = model.expert_weights[layer][0].flatten().tolist()
            assert held == _held_by(rank, placement, layer)

        if rebalance:
            assert model_state.communicator is not None
            assert len(model_state.expert_buffer) == 1
        else:
            # That was the only move: nothing is kept for another one, and no
            # load is recorded.
            assert model_state.communicator is None
            assert model_state.expert_buffer == []
            assert model_state.expert_load_window.shape[0] == 1
            assert state.should_record_tensor is not None
            assert not bool(state.should_record_tensor)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("rebalance", [True, False])
def test_experts_are_moved_into_the_checkpoint_placement(tmp_path, rebalance):
    """The loaded weights follow the map, with and without later rebalancing.

    Installing the map alone would leave every slot claiming an expert it does
    not hold, at full speed and with wrong output.
    """
    path = tmp_path / "placement.pt"
    torch.save(torch.tensor(CHECKPOINT), path)
    mp.spawn(
        _start_from_checkpoint,
        args=(f"file://{tmp_path / 'gloo_init'}", str(path), rebalance),
        nprocs=NUM_RANKS,
        join=True,
    )


def test_one_source_for_the_starting_placement():
    with pytest.raises(ValueError, match="set only one"):
        EPLBConfig(initial_placement="plan.npz", init_placement_path="placement.pt")


def test_saving_a_placement_needs_rearrangements():
    with pytest.raises(ValueError, match="never rearranges"):
        EPLBConfig(save_placement_path="placement.pt", rebalance=False)
