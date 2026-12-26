# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 MoE layers on AITER MegaMoE (ROCm gfx950).

MegaMoE runs the dispatch, the MXFP4 routed experts and the combine, plus the
MXFP8 shared expert in steps that fit its small-input kernel.
"""

from collections.abc import Iterable
from typing import Any

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig
from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mxfp8.aiter import (
    AiterFlyDSLMxfp8LinearKernel,
    get_mxfp8_linear_kernel,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.utils.math_utils import next_power_of_2

logger = init_logger(__name__)


def use_aiter_mega_moe(vllm_config: VllmConfig) -> bool:
    """Validate the opt-in deployment once, before constructing any layers."""
    if vllm_config.kernel_config.moe_backend != "aiter_mega_moe":
        return False
    pc = vllm_config.parallel_config
    if (
        not pc.enable_expert_parallel
        or pc.data_parallel_size == 1
        or pc.tensor_parallel_size != 1
        or pc.pipeline_parallel_size != 1
        or pc.prefill_context_parallel_size != 1
        # MegaMoE keeps contiguous experts on a rank; with another placement the
        # EP weight filter would drop most of them at load without an error.
        or pc.expert_placement_strategy != "linear"
        or pc.enable_eplb
    ):
        raise NotImplementedError(
            "MiniMax M3 moe_backend=aiter_mega_moe runs DP attention with expert "
            "parallel MoE: set --data-parallel-size N --enable-expert-parallel with "
            "TP, PP and PCP 1, linear expert placement and no EPLB."
        )
    # Without the MoRI EPv1 manager no shmem heap exists for its buffers.
    if pc.all2all_backend not in (
        "mori",
        "mori_high_throughput",
        "mori_low_latency",
    ) or (pc.all2all_backend == "mori" and pc.mori_ep_v2):
        raise NotImplementedError(
            "MiniMax M3 moe_backend=aiter_mega_moe keeps its buffers on MoRI EPv1 "
            "shmem: set --all2all-backend mori (without VLLM_MORI_EP_V2=1)."
        )
    logger.info_once(
        "MiniMax M3: MoE layers run AITER MegaMoE on EP%d", pc.data_parallel_size
    )
    return True


def _dp_max_tokens(capacity: int) -> int:
    # Without DP metadata, all ranks must still take the same route.
    if is_forward_context_available():
        meta = get_forward_context().dp_metadata
        if meta is not None:
            return int(meta.num_tokens_across_dp_cpu.max())
    return capacity


def _shared_expert_weights(
    shared_experts: nn.Module,
) -> tuple[torch.Tensor, ...] | None:
    """gate_up_proj's and down_proj's MXFP8 weights and scales as MegaMoE's
    shared tiles read them; None if another kernel laid the weights out."""
    from aiter.ops.flydsl.kernels.mega_moe.weights import block_major_shared_scales

    packed: list[torch.Tensor] = []
    for linear in (shared_experts.gate_up_proj, shared_experts.down_proj):
        if not isinstance(
            get_mxfp8_linear_kernel(linear), AiterFlyDSLMxfp8LinearKernel
        ):
            return None
        packed += [
            linear.weight.data,
            block_major_shared_scales(linear.weight_scale.data),
        ]
    return tuple(packed)


class AiterMegaMoERuntime:
    """One MegaMoEV2 per model: it owns large MoRI shmem buffers, so all MoE
    layers share it and bind their weights per call."""

    def __init__(self, config: PreTrainedConfig, max_rows: int) -> None:
        self.config = config
        ep_group = get_ep_group()
        self.ep_rank = ep_group.rank_in_group
        self.ep_size = ep_group.world_size
        self.max_num_tokens = next_power_of_2(max_rows)
        self.num_layers = 0
        self.op: Any = None

    def initialize(self, layer: "MiniMaxM3AiterMegaMoEExperts") -> None:
        """Build the op in the first forward, once every layer has its slot:
        during memory profiling, before CUDA graph capture."""
        from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2

        config = self.config
        self.op = MegaMoEV2(
            rank=self.ep_rank,
            world_size=self.ep_size,
            model_dim=config.hidden_size,
            inter_dim=config.intermediate_size,
            experts=config.num_local_experts,
            topk=config.num_experts_per_tok,
            quant="a8w4",
            w1=layer.w13_weight,
            w1_scale=layer.w13_weight_scale,
            w2=layer.w2_weight,
            w2_scale=layer.w2_weight_scale,
            max_tok_per_rank=self.max_num_tokens,
            act="swigluoai",
            swiglu_limit=config.swiglu_limit,
            large_m_state_slots=self.num_layers,
            device=torch.accelerator.current_device_index(),
        )
        fused = (
            layer.shared_weights is not None and self.op.shared_in_violation(1) is None
        )
        if fused:
            self.op.prepare_shared_in()
        logger.info(
            "AITER MegaMoE: EP%d, %d rows per rank, fused shared expert: %s",
            self.ep_size,
            self.max_num_tokens,
            fused,
        )


class MiniMaxM3AiterMegaMoEExperts(nn.Module, WeightReloadValidator):
    """The local MXFP4 routed experts of one MiniMax-M3 layer."""

    def __init__(self, runtime: AiterMegaMoERuntime, prefix: str = "") -> None:
        super().__init__()
        self.runtime = runtime
        self.prefix = prefix
        self.layer_slot = runtime.num_layers
        runtime.num_layers += 1
        config = runtime.config
        e = config.num_local_experts // runtime.ep_size
        self.experts_start_idx = runtime.ep_rank * e
        self.num_local_experts = e
        h, i = config.hidden_size, config.intermediate_size

        def make_param(*shape: int) -> nn.Parameter:
            return nn.Parameter(
                torch.zeros(e, *shape, dtype=torch.uint8), requires_grad=False
            )

        # MXFP4 codes (two a byte) and E8M0 1x32 scales; w13 rows are [gate; up].
        self.w13_weight = make_param(2 * i, h // 2)
        self.w13_weight_scale = make_param(2 * i, h // 32)
        self.w2_weight = make_param(h, i // 2)
        self.w2_weight_scale = make_param(h, i // 32)
        self.shared_weights: tuple[torch.Tensor, ...] | None = None
        self.finalized = False

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        """Per-expert `{e}.{w1,w2,w3}.{weight,weight_scale}` MXFP4 tensors."""
        i = self.runtime.config.intermediate_size
        for name, loaded_weight in weights:
            expert, _, rest = name.partition(".")
            shard_id, _, suffix = rest.partition(".")
            if shard_id not in ("w1", "w2", "w3") or suffix not in (
                "weight",
                "weight_scale",
            ):
                raise ValueError(
                    f"{self.prefix}: AITER MegaMoE reads MXFP4 routed experts "
                    f"(weight + weight_scale), got {name!r}"
                )
            param_name = ("w2_" if shard_id == "w2" else "w13_") + suffix
            local_expert = int(expert) - self.experts_start_idx
            if 0 <= local_expert < self.num_local_experts:
                dst = getattr(self, param_name).data[local_expert]
                if shard_id == "w1":
                    dst = dst[:i]
                elif shard_id == "w3":
                    dst = dst[i:]
                src = loaded_weight.view(torch.uint8)
                if src.shape != dst.shape:
                    raise ValueError(
                        f"{self.prefix}: {name} is {tuple(loaded_weight.shape)} "
                        f"{loaded_weight.dtype}; AITER MegaMoE reads MXFP4 bytes "
                        f"of shape {tuple(dst.shape)}"
                    )
                dst.copy_(src)
            yield param_name

    def validate_weight_reload(self) -> None:
        raise NotImplementedError(
            "Weight updates are unsupported with moe_backend=aiter_mega_moe: the "
            "shuffled experts and the packed shared-expert scales are built once."
        )

    def finalize_weights(self, shared_experts: nn.Module) -> None:
        """Shuffle the routed weights in place and pack the shared expert's,
        once its linears reached their runtime layout."""
        if self.finalized:
            # Sparse weight transfer finalizes again without asking the validator;
            # a second shuffle would scramble the experts.
            self.validate_weight_reload()
        self.finalized = True
        n = self.num_local_experts
        for name, gate_up in (("w13", True), ("w2", False)):
            weight = getattr(self, f"{name}_weight").data
            scale = getattr(self, f"{name}_weight_scale").data
            shuffled = rocm_aiter_ops.shuffle_weight_a16w4(weight, 16, gate_up)
            weight.copy_(shuffled.view_as(weight))
            shuffled = rocm_aiter_ops.shuffle_scale_a16w4(
                scale.view(-1, scale.shape[-1]), n, gate_up
            )
            scale.copy_(shuffled.view_as(scale))
        self.shared_weights = _shared_expert_weights(shared_experts)

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: nn.Module,
        shared_prequant: QuantizedActivation | None = None,
    ) -> torch.Tensor:
        """Routed + shared rows. `shared_prequant`: `hidden_states` already
        MXFP8-quantized, for the shared expert."""
        runtime = self.runtime
        if runtime.op is None:
            runtime.initialize(self)
        op = runtime.op
        # The call is collective: every EP rank derives the same route from this.
        max_tokens = _dp_max_tokens(runtime.max_num_tokens)
        hidden_states = hidden_states.contiguous()
        shared_in = None
        if (
            self.shared_weights is not None
            and op.shared_in_violation(max_tokens) is None
        ):
            from aiter.ops.flydsl.kernels.mega_moe.weights import SharedExpertInput

            if shared_prequant is not None:
                x_q, x_scale = shared_prequant.data, shared_prequant.scale
            else:
                x_q, x_scale = mxfp8_e4m3_quantize(hidden_states)
            shared_in = SharedExpertInput(x_q, x_scale, *self.shared_weights)
        op.bind_layer(
            self.layer_slot,
            self.w13_weight,
            self.w13_weight_scale,
            self.w2_weight,
            self.w2_weight_scale,
        )
        out = op.forward(
            hidden_states,
            topk_weights,
            topk_ids,
            max_tokens=max_tokens,
            shared_in=shared_in,
        )
        if shared_in is not None:
            return out
        if shared_prequant is not None:
            shared_experts.set_prequant(hidden_states, shared_prequant)
        return out + shared_experts(hidden_states)
