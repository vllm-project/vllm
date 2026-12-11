# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 NVFP4 routed experts on Hopper as one DeepGEMM MegaMoE launch."""

import functools

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size, get_world_group
from vllm.distributed.parallel_state import GroupCoordinator, init_model_parallel_group
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_NVFP4_SM90,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
)
from vllm.model_executor.utils import refill_derived
from vllm.utils.deep_gemm import (
    NVFP4Weights,
    transform_nvfp4_weights_for_sm90_mega_moe,
)
from vllm.utils.math_utils import cdiv


@functools.lru_cache(maxsize=1)
def _singleton_group(world: GroupCoordinator) -> GroupCoordinator:
    return init_model_parallel_group(
        [[rank] for rank in range(world.world_size)],
        world.local_rank,
        torch.distributed.get_backend(world.device_group),
        group_name="inkling2_mega_moe",
        use_device_communicator=False,
    )


def mega_rank_group() -> GroupCoordinator:
    """This rank alone, from one collective call on every rank."""
    world = get_world_group()
    return world if world.world_size == 1 else _singleton_group(world)


class Inkling2MegaMoEExperts(DeepGemmMegaMoEExperts):
    """Single-rank MegaMoE experts over this TP rank's NVFP4 `w13` and `w2`."""

    # `Inkling2MoE` captures the routed experts of each layer visit itself.
    capture_fn = property(lambda self: None, lambda self, fn: None)

    def __init__(
        self,
        vllm_config: VllmConfig,
        config,
        l1: NVFP4Weights,
        l2: NVFP4Weights,
        prefix: str,
    ):
        num_local_experts, gate_up_size, packed_hidden_size = l1[0].shape
        super().__init__(
            vllm_config,
            num_experts=num_local_experts,
            num_local_experts=num_local_experts,
            experts_start_idx=0,
            top_k=config.num_experts_per_tok,
            hidden_size=2 * packed_hidden_size,
            intermediate_size=gate_up_size // 2,
            activation=MegaMoEActivation(
                "situ", alpha=config.mlp_gate_softcap, beta=config.mlp_up_softcap
            ),
            weight_format=MEGA_MOE_NVFP4_SM90,
            prefix=prefix,
        )
        self.update_weights(l1, l2)

    @staticmethod
    def _group() -> GroupCoordinator:
        return mega_rank_group()

    def _create_weights(self) -> None:
        pass

    def process_weights_after_loading(self) -> None:
        # Skip the inherited SM100 scale check; Inkling2Experts repacks in place.
        pass

    def update_weights(self, l1: NVFP4Weights, l2: NVFP4Weights) -> None:
        l1, l2 = transform_nvfp4_weights_for_sm90_mega_moe(l1, l2)
        self.w13_weight, self.w13_weight_scale, l1_scale_2 = l1
        self.w2_weight, self.w2_weight_scale, l2_scale_2 = l2
        self.w13_weight_scale_2 = refill_derived(self, "w13_weight_scale_2", l1_scale_2)
        self.w2_weight_scale_2 = refill_derived(self, "w2_weight_scale_2", l2_scale_2)

    def _mean_num_tokens(self, num_tokens: int) -> int:
        # About 1 / tp of the tokens' slots land on this rank's experts.
        return cdiv(num_tokens, get_tensor_model_parallel_world_size())

    def get_block_m(self, num_tokens: int) -> int:
        # `forward` picks BLOCK_M from `_mean_num_tokens` on SM90.
        return super().get_block_m(self._mean_num_tokens(num_tokens))
