# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SoloSpec: a Nemotron-H draft block's MoE layer in two kernel launches.

With shared expert routing, every row of a draft block uses the block's set of
routed experts. The layer's own path still runs that as separate kernels for
the two products of the routed experts, the two products of the shared expert,
and the bookkeeping between them. The kernels of `csrc/solospec/fused_moe_nvfp4_*`
compute each product for all the experts of the block, routed and shared, in
one launch. They read the layer's Marlin NVFP4 weights in place.

The build has the kernels for the SM100 family and for one layer shape.
`marlin_weights` names what a layer lacks; such a layer keeps its own path.

On SM100 the shared expert's projections use a FlashInfer kernel, which keeps
their weights in the checkpoint's packing. The draft pass then holds a copy of
those weights in the Marlin layout.

The Nemotron-H draft forward runs such a layer as a `FusedMoEBlock`, which
calls the kernels through a custom op of its own. The target's layer is not
changed, and its own passes keep its own path.
"""

import copy
from collections.abc import Collection
from typing import cast

import torch
import torch.nn as nn

from vllm import _custom_ops as ops
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import (
    FlashInferCuteDslNvFp4W4A16LinearKernel,
    MarlinNvFp4LinearKernel,
)
from vllm.model_executor.layers.activation import ReLUSquaredActivation
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    prepare_fp4_layer_for_marlin,
)
from vllm.model_executor.models.nemotron_h import NemotronHMoEDecoderLayer
from vllm.scalar_type import scalar_types
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

# The layer shape that the build has kernels for: the variants of
# csrc/solospec/fused_moe_nvfp4_entry.h.
_HIDDEN = 2688
_TOP_K = 6
_ROUTED_WIDTH = 1856
_SHARED_WIDTH = 2 * _ROUTED_WIDTH
_MAX_BLOCK_LEN = 16
# A launch cuts its chains into one range for each SM. A block has this many
# chains in the up and in the down launch, and a range holds at most
# `_MAX_CHAINS` of them.
_UP_CHAINS = 8 * (_TOP_K * _ROUTED_WIDTH + _SHARED_WIDTH) // 64
_DOWN_CHAINS = 8 * (_TOP_K + 2) * _HIDDEN // 64
_MAX_CHAINS = 8 * 62
# Most warps of a thread block of the up and of the down launch.
_MAX_UP_WARPS = 16
_MAX_DOWN_WARPS = 18


@torch.no_grad()
def _marlin_layer(layer: nn.Module | None) -> nn.Module | None:
    """An NVFP4 linear layer with its weight in the Marlin layout: the layer
    itself, or a copy made from the packing that the layer's kernel keeps.
    None if the layer has no such form of its weight."""
    kernel = getattr(getattr(layer, "quant_method", None), "kernel", None)
    if isinstance(kernel, MarlinNvFp4LinearKernel):
        return layer
    if not isinstance(kernel, FlashInferCuteDslNvFp4W4A16LinearKernel):
        return None
    assert layer is not None
    # The FlashInfer kernel of SM100 keeps the checkpoint's packed weight,
    # padded, and its block scales as a view of 128 x 4 tiles:
    # (row % 32, row % 128 // 32, row // 128, column % 4, column // 4, 1).
    tiles = layer.weight_scale
    if layer.weight.dtype != torch.uint8 or tiles.dim() != 6 or tiles.shape[5] != 1:
        return None
    size_n, size_k = layer.output_size_per_partition, layer.input_size_per_partition
    scale = tiles.permute(5, 2, 1, 0, 4, 3).reshape(
        tiles.shape[2] * 128, tiles.shape[4] * 4
    )
    # The copy owns its tensors: the Marlin layout is written into them.
    marlin = copy.copy(layer)
    marlin._parameters = {
        "weight": nn.Parameter(
            layer.weight[:size_n, : size_k // 2].clone(), requires_grad=False
        ),
        "weight_scale": nn.Parameter(
            scale[:size_n, : size_k // 16].clone(), requires_grad=False
        ),
        "weight_global_scale": nn.Parameter(
            layer.weight_global_scale.clone(), requires_grad=False
        ),
    }
    prepare_fp4_layer_for_marlin(marlin)
    return marlin


def _marlin_weights(
    runner: MoERunner, up_proj: nn.Module, down_proj: nn.Module
) -> dict[str, torch.Tensor]:
    """The weights of the routed experts, as the layer's Marlin kernel holds
    them, and of the shared expert's projections in the Marlin layout."""
    experts = runner.routed_experts
    kernel = experts.quant_method.moe_kernel
    assert kernel is not None
    marlin = kernel.fused_experts
    return {
        "w13": experts.w13_weight,
        "s13": marlin.w1_scale,
        "g13": marlin.g1_alphas,
        "wsu": up_proj.weight,
        "ssu": up_proj.weight_scale,
        "gsu": up_proj.weight_global_scale.reshape(1),
        "w2": experts.w2_weight,
        "s2": marlin.w2_scale,
        "g2": marlin.g2_alphas,
        "wsd": down_proj.weight,
        "ssd": down_proj.weight_scale,
        "gsd": down_proj.weight_global_scale.reshape(1),
    }


def marlin_weights(
    runner: MoERunner,
    top_k: int,
    block_len: int,
    replaced_layers: Collection[nn.Module],
) -> dict[str, torch.Tensor] | str:
    """The weights that the kernels read for this layer, or why the kernels
    cannot run the layer for blocks of `block_len` rows that each use `top_k`
    experts. `replaced_layers` are the layers with a draft weight of their own,
    which the kernels do not read."""
    if not ops.solospec_fused_kernels_available():
        return "this build of vLLM has no fused MoE kernels"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (
        10,
        11,
    ):
        return "the kernels are built for the SM100 family"
    if block_len > _MAX_BLOCK_LEN:
        return f"a draft block has more than {_MAX_BLOCK_LEN} rows"
    if top_k != _TOP_K:
        return f"a draft block uses {top_k} experts, not {_TOP_K}"
    config = runner.moe_config
    if (
        config.tp_size * config.dp_size * config.ep_size * config.pcp_size != 1
        or config.is_sequence_parallel
    ):
        return "the layer runs on more than one device"
    if (
        runner.gate is not None
        or runner.shared_expert_gate is not None
        or runner.routed_input_transform is not None
        or runner.routed_output_transform is not None
        or runner.enable_dbo
    ):
        return "the layer has a gate or a transform of its own, or runs micro-batches"
    experts = runner.routed_experts
    # The layer makes its kernel's quantization settings before its first pass.
    experts._ensure_moe_quant_config_init()
    kernel = getattr(experts.quant_method, "moe_kernel", None)
    marlin = getattr(kernel, "fused_experts", None)
    if not isinstance(marlin, MarlinExperts):
        return "the routed experts do not use the Marlin kernel"
    if marlin.quant_type_id != scalar_types.float4_e2m1f.id:
        return "the routed experts are not NVFP4"
    if experts.activation != MoEActivation.RELU2_NO_MUL:
        return f"the activation is {experts.activation}"
    if experts.params_dtype != torch.bfloat16:
        return f"the layer's activations are {experts.params_dtype}, not BF16"
    if (
        marlin.w1_bias is not None
        or marlin.w2_bias is not None
        or marlin.w1_zp is not None
        or marlin.w2_zp is not None
        or marlin.a1_gscale is not None
        or marlin._lora_context is not None
        or experts.apply_router_weight_on_input
        or experts.expert_map is not None
    ):
        return "the routed experts have a bias, an expert map or a LoRA adapter"
    shared = None if runner.shared_experts is None else runner.shared_experts._layer
    if not isinstance(getattr(shared, "act_fn", None), ReLUSquaredActivation):
        return "the shared expert's activation is not ReLU^2"
    projections = []
    for name in ("up_proj", "down_proj"):
        proj = getattr(shared, name, None)
        if getattr(proj, "bias", None) is not None:
            return f"the shared expert's {name} has a bias"
        if any(proj is layer for layer in replaced_layers):
            return f"the shared expert's {name} has a draft weight of its own"
        proj = _marlin_layer(proj)
        if proj is None:
            return f"the shared expert's {name} has no weight in an NVFP4 packing"
        projections.append(proj)
    num_experts = experts.w13_weight.shape[0]
    shapes = {
        "w13": ((num_experts, _HIDDEN // 16, 2 * _ROUTED_WIDTH), torch.int32),
        "s13": ((num_experts, _HIDDEN // 16, _ROUTED_WIDTH), torch.float8_e4m3fn),
        "g13": ((num_experts,), torch.float32),
        "wsu": ((_HIDDEN // 16, 2 * _SHARED_WIDTH), torch.int32),
        "ssu": ((_HIDDEN // 16, _SHARED_WIDTH), torch.float8_e4m3fn),
        "gsu": ((1,), torch.float32),
        "w2": ((num_experts, _ROUTED_WIDTH // 16, 2 * _HIDDEN), torch.int32),
        "s2": ((num_experts, _ROUTED_WIDTH // 16, _HIDDEN), torch.float8_e4m3fn),
        "g2": ((num_experts,), torch.float32),
        "wsd": ((_SHARED_WIDTH // 16, 2 * _HIDDEN), torch.int32),
        "ssd": ((_SHARED_WIDTH // 16, _HIDDEN), torch.float8_e4m3fn),
        "gsd": ((1,), torch.float32),
    }
    weights = _marlin_weights(runner, *projections)
    for name, weight in weights.items():
        shape, dtype = shapes[name]
        if (
            weight is None
            or tuple(weight.shape) != shape
            or weight.dtype != dtype
            or not weight.is_contiguous()
        ):
            found = None if weight is None else (tuple(weight.shape), weight.dtype)
            return f"weight {name} is {found}, and the kernels take {shape}, {dtype}"
    return weights


class FusedMoEScratch:
    """The buffers that the two launches of a layer use between them. The MoE
    layers of a model run one after the other, so they share one set."""

    def __init__(self, block_len: int, max_num_blocks: int, device: torch.device):
        self.num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.max_num_blocks = min(
            max_num_blocks, _MAX_CHAINS * self.num_sms // _DOWN_CHAINS
        )
        num_blocks = self.max_num_blocks
        # The kernels take the rows of a block in groups of 8, and split the
        # down product in two for more than one group.
        groups = 1 if block_len <= 8 else 2
        rows = 8 * groups
        width = _TOP_K * _ROUTED_WIDTH + _SHARED_WIDTH

        def zeros(size: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(num_blocks * size, dtype=dtype, device=device)

        self.buffers = (
            # The activations between the up and the down launch.
            zeros(width * rows, torch.bfloat16),
            # The partial sums of the chains of the up and of the down launch.
            zeros(_UP_CHAINS * 512 * groups, torch.float32),
            zeros(_DOWN_CHAINS * 512 * groups, torch.float32),
            # The partial sums of the parts of the down launch.
            zeros(_DOWN_CHAINS // 8 * groups * rows * 64, torch.float32),
            # Counters, which each launch leaves at zero.
            zeros((_UP_CHAINS + _DOWN_CHAINS) // 8 + _HIDDEN // 64, torch.int32),
        )


class FusedSharedMoE:
    """A MoE layer of a draft pass in two launches: the block's experts from
    the layer's draft router, then the kernels."""

    def __init__(
        self,
        runner: MoERunner,
        block_len: int,
        weights: dict[str, torch.Tensor],
        scratch: FusedMoEScratch,
    ) -> None:
        self.runner = runner
        self.block_len = block_len
        self.weights = tuple(weights.values())
        self.scratch = scratch
        # The custom op finds this layer by `name` in the forward context of
        # the engine, which holds it as long as the engine's layers.
        self.name = f"{runner.layer_name}.solospec_fused_moe"
        context = get_current_vllm_config().compilation_config.static_forward_context
        context[self.name] = self

    def __call__(
        self, hidden_states: torch.Tensor, router_logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The shared expert's output and the routed experts' output, before
        the routed scale, as `MoERunner._forward_impl` gives them."""
        runner = self.runner
        num_blocks = hidden_states.shape[0] // self.block_len
        if num_blocks > self.scratch.max_num_blocks:
            own = runner._forward_impl(
                hidden_states, router_logits, hidden_states, None
            )
            return cast(tuple[torch.Tensor, torch.Tensor], own)
        # Inside a draft pass the layer's router applies the draft rule.
        topk_weights, topk_ids = runner.router.select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            topk_indices_dtype=torch.int32,
        )
        hidden_states = hidden_states.contiguous()
        routed = torch.empty_like(hidden_states)
        shared = torch.empty_like(hidden_states)
        num_sms = self.scratch.num_sms
        ops.solospec_fused_moe(
            hidden_states,
            topk_ids,
            topk_weights,
            self.block_len,
            num_blocks,
            self.weights,
            self.scratch.buffers,
            routed,
            shared,
            num_sms,
            min(_MAX_UP_WARPS, -(-num_blocks * _UP_CHAINS // num_sms)),
            min(_MAX_DOWN_WARPS, -(-num_blocks * _DOWN_CHAINS // num_sms)),
        )
        return shared, routed


def _fused_moe(
    hidden_states: torch.Tensor, router_logits: torch.Tensor, layer_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    fused = get_forward_context().no_compile_layers[layer_name]
    return fused(hidden_states, router_logits)


def _fused_moe_fake(
    hidden_states: torch.Tensor, router_logits: torch.Tensor, layer_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(hidden_states), torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="solospec_nemotron_h_fused_moe",
    op_func=_fused_moe,
    fake_impl=_fused_moe_fake,
)


class FusedMoEBlock(nn.Module):
    """A MoE decoder layer of the Nemotron-H draft forward: the layer's norm
    and gate, then the fused kernels in place of the layer's MoE runner."""

    def __init__(self, layer: NemotronHMoEDecoderLayer, fused: FusedSharedMoE):
        super().__init__()
        self.layer = layer
        self.layer_name = fused.name

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # NemotronHMoEDecoderLayer.forward and NemotronHMoE.forward, on one
        # device.
        layer = self.layer
        if residual is None:
            residual = hidden_states
            hidden_states = layer.norm(hidden_states)
        else:
            hidden_states, residual = layer.norm(hidden_states, residual)
        router_logits, _ = layer.mixer.gate(hidden_states)
        shared, routed = torch.ops.vllm.solospec_nemotron_h_fused_moe(
            hidden_states, router_logits, self.layer_name
        )
        # Scale and add outside the custom op, as `MoERunner.forward` does, so
        # that the compiler fuses them into the next layer's norm.
        shared, routed = layer.mixer.experts._maybe_apply_routed_scale_to_output(
            shared, routed
        )
        assert shared is not None
        return shared + routed, residual


def fused_moe_blocks(
    layers: dict[int, nn.Module],
    block_len: int,
    max_num_blocks: int,
    replaced_layers: Collection[nn.Module],
) -> dict[int, nn.Module]:
    """The fused draft blocks of the MoE decoder layers in `layers` (by index),
    or none if the kernels do not support one of them. A layer whose router is
    not a draft router keeps the target's routing and its own path."""
    from vllm.v1.worker.gpu.spec_decode.solospec.routing import DraftAwareRouter

    blocks: dict[int, nn.Module] = {}
    scratch = None
    for i, layer in layers.items():
        if not isinstance(layer, NemotronHMoEDecoderLayer):
            continue
        runner = layer.mixer.experts
        router = runner.router
        if not isinstance(router, DraftAwareRouter):
            return {}
        weights = marlin_weights(runner, router.draft.top_k, block_len, replaced_layers)
        if isinstance(weights, str):
            logger.info("SoloSpec drafts without the fused MoE kernels: %s.", weights)
            return {}
        if scratch is None:
            device = next(runner.parameters()).device
            scratch = FusedMoEScratch(block_len, max_num_blocks, device)
        blocks[i] = FusedMoEBlock(
            layer, FusedSharedMoE(runner, block_len, weights, scratch)
        )
    if blocks:
        logger.info(
            "SoloSpec drafts %d MoE layers with the fused kernels.", len(blocks)
        )
    return blocks
