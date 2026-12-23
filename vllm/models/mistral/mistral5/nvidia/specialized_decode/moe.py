# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The stock MoE with its routed branch on a side stream, beside the block's GDP or
attention, whose output it does not read."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import NamedTuple

import torch

from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.platforms import current_platform

from ..moe import MistralLatentMoE
from .stages import MoeStage, Read, SublayerOutput
from .stock import unreduced


def _kernel(mlp: MistralLatentMoE):
    return mlp.experts.routed_experts.quant_method.moe_kernel.fused_experts


@contextmanager
def _branch_experts(
    mlp: MistralLatentMoE, memset: torch.cuda.Stream
) -> Generator[None]:
    """Leave the experts' output TP-partial, and clear it on `memset` first."""
    config, kernel = mlp.experts.moe_config, _kernel(mlp)
    stock = config.skip_final_all_reduce, kernel._aux_stream
    config.skip_final_all_reduce, kernel._aux_stream = True, memset
    try:
        yield
    finally:
        config.skip_final_all_reduce, kernel._aux_stream = stock


class Started(NamedTuple):
    routed: torch.Tensor  # the stage's routed output; at TP > 1 the TP-partial latent
    shortcut: Read  # held until the join: the allocator must not reuse it before


class OverlappedMoe(MoeStage):
    def __init__(self, modules, config):
        super().__init__(modules, config)
        # flashinfer#10950: some tactics can hang if other kernels delay them. The
        # tables leave them out, the autotuner (None) does not.
        tactics = getattr(_kernel(modules[0]), "_tactics", None)
        if tactics is None or not current_platform.is_device_capability(100):
            raise ValueError(
                "The overlapped MoE needs an SM100 GPU, FlashInfer's CuTe DSL experts "
                "and no FlashInfer autotuning."
            )

    def prepare(self, rows):
        # The priority has its own pool: a default stream can be the one that captures.
        self.side, self.memset = (torch.cuda.Stream(priority=-1) for _ in range(2))
        # The residual that the fused all-reduce and norm would add: none.
        weight = self.modules[0].routed_expert_norm.weight
        self.zeros = weight.new_zeros(max(rows), len(weight))

    def start(self, mlp, shortcut):
        self.side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.side), _branch_experts(mlp, self.memset):
            logits, _ = mlp.gate(shortcut.normed)
            latent, _ = mlp.routed_expert_down_proj(shortcut.linear_input)
            routed = mlp.experts(latent, logits)
            if self.config.tp_size == 1:
                routed = mlp.routed_expert_norm(routed)
                routed, _ = mlp.routed_expert_up_proj(routed)
        return Started(routed, shortcut)

    def __call__(self, mlp, ffn, started):
        with unreduced(mlp.shared_experts.w2):
            shared = mlp.shared_experts(ffn.linear_input)
        torch.cuda.current_stream().wait_stream(self.side)
        routed = started.routed
        if self.config.tp_size > 1:
            # On the main stream, like every collective: all ranks need one order.
            norm = mlp.routed_expert_norm
            if mlp.fuse_routed_ar_norm:
                routed = torch.ops.vllm.mistral5_allreduce_rms_norm(
                    routed,
                    self.zeros[: len(routed)],
                    norm.weight,
                    norm.variance_epsilon,
                )
            else:
                routed = norm(tensor_model_parallel_all_reduce(routed))
            routed, _ = mlp.routed_expert_up_proj(routed)
        return SublayerOutput(shared, routed)
