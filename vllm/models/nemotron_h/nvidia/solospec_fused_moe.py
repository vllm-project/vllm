# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The experts of a SoloSpec draft block's MoE layer in two launches.

With shared routing, every row of a draft block uses the block's set of routed
experts. The layer's own kernels still run that as separate launches for the
two products of the routed experts, the two products of the shared expert, and
the bookkeeping between them. The CuTe DSL kernels of
`ops/cute_dsl/solospec_fused_moe.py` compute each product for all the experts
of the block, routed and shared, in one launch. They read the layer's Marlin
NVFP4 weights in place.

The kernels run on the SM100 family and hold one layer shape (that of
Nemotron-3.5-Lightning). `marlin_weights` names what a layer lacks; such a
layer keeps the layer's own kernels in the draft pass. Two costs remain:

- On SM100 the shared expert's projections use a FlashInfer kernel, which
  keeps their weights in the checkpoint's packing. The draft pass then holds
  a copy of those weights in the Marlin layout (0.26 GB for
  Nemotron-3.5-Lightning).
- The scratch between the launches grows with the number of draft blocks
  that the kernels run at once: 10 MB for each block of up to 8 rows, 22 MB
  for each block of 9 to 16 rows, for up to `max_num_seqs` blocks and at most
  what the GPU's SMs hold (27 blocks on a GB200, 0.59 GB). A larger batch
  runs the layer's own kernels.
"""

import copy
from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import (
    FlashInferCuteDslNvFp4W4A16LinearKernel,
    MarlinNvFp4LinearKernel,
)
from vllm.model_executor.layers.activation import ReLUSquaredActivation
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    prepare_fp4_layer_for_marlin,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types
from vllm.utils.import_utils import has_cutedsl

if TYPE_CHECKING:
    from ..common.model import NemotronHMoE

logger = init_logger(__name__)

# The layer shape that the kernels hold.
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


@torch.no_grad()
def _marlin_layer(layer: nn.Module) -> nn.Module | None:
    """An NVFP4 linear layer with its weight in the Marlin layout: the layer
    itself, or a copy made from the packing that the layer's kernel keeps.
    None if the layer has no such form of its weight."""
    kernel = getattr(getattr(layer, "quant_method", None), "kernel", None)
    if isinstance(kernel, MarlinNvFp4LinearKernel):
        return layer
    if not isinstance(kernel, FlashInferCuteDslNvFp4W4A16LinearKernel):
        return None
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


def marlin_weights(
    mixer: "NemotronHMoE", top_k: int, block_len: int
) -> dict[str, torch.Tensor] | str:
    """The weights that the kernels read for this layer, or why the kernels
    cannot run the layer for blocks of `block_len` rows that each use `top_k`
    experts."""
    if not has_cutedsl():
        return "CuTe DSL (nvidia-cutlass-dsl) is not installed"
    if not current_platform.is_device_capability_family(100):
        return "the kernels run on the SM100 family"
    if block_len > _MAX_BLOCK_LEN:
        return f"a draft block has more than {_MAX_BLOCK_LEN} rows"
    if top_k != _TOP_K:
        return f"a draft block uses {top_k} experts, not {_TOP_K}"
    runner = mixer.experts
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
    kernel = experts.quant_method.moe_kernel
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
    shared = mixer.shared_experts
    if not isinstance(getattr(shared, "act_fn", None), ReLUSquaredActivation):
        return "the shared expert's activation is not ReLU^2"
    assert shared is not None
    num_experts = experts.w13_weight.shape[0]
    routed: dict[str, tuple[torch.Tensor | None, tuple[int, ...]]] = {
        "w13": (experts.w13_weight, (num_experts, _HIDDEN // 16, 2 * _ROUTED_WIDTH)),
        "s13": (marlin.w1_scale, (num_experts, _HIDDEN // 16, _ROUTED_WIDTH)),
        "g13": (marlin.g1_alphas, (num_experts,)),
        "w2": (experts.w2_weight, (num_experts, _ROUTED_WIDTH // 16, 2 * _HIDDEN)),
        "s2": (marlin.w2_scale, (num_experts, _ROUTED_WIDTH // 16, _HIDDEN)),
        "g2": (marlin.g2_alphas, (num_experts,)),
    }
    if reason := _wrong_weight(routed):
        return reason
    # The shared expert's sizes, checked before its weights are repacked.
    sizes = {"up_proj": (_HIDDEN, _SHARED_WIDTH), "down_proj": (_SHARED_WIDTH, _HIDDEN)}
    projections = []
    for name, size in sizes.items():
        proj = getattr(shared, name)
        if proj.bias is not None:
            return f"the shared expert's {name} has a bias"
        if (proj.input_size_per_partition, proj.output_size_per_partition) != size:
            return f"the shared expert's {name} does not map {size[0]} to {size[1]}"
        proj = _marlin_layer(proj)
        if proj is None:
            return f"the shared expert's {name} has no weight in an NVFP4 packing"
        projections.append(proj)
    up, down = projections
    shared_weights: dict[str, tuple[torch.Tensor | None, tuple[int, ...]]] = {
        "wsu": (up.weight, (_HIDDEN // 16, 2 * _SHARED_WIDTH)),
        "ssu": (up.weight_scale, (_HIDDEN // 16, _SHARED_WIDTH)),
        "gsu": (up.weight_global_scale.reshape(1), (1,)),
        "wsd": (down.weight, (_SHARED_WIDTH // 16, 2 * _HIDDEN)),
        "ssd": (down.weight_scale, (_SHARED_WIDTH // 16, _HIDDEN)),
        "gsd": (down.weight_global_scale.reshape(1), (1,)),
    }
    if reason := _wrong_weight(shared_weights):
        return reason
    # The order of the kernels' arguments: the up, then the down products.
    up_names = ("w13", "s13", "g13", "wsu", "ssu", "gsu")
    down_names = ("w2", "s2", "g2", "wsd", "ssd", "gsd")
    weights = routed | shared_weights
    return {
        name: cast(torch.Tensor, weights[name][0]) for name in up_names + down_names
    }


def _wrong_weight(
    weights: dict[str, tuple[torch.Tensor | None, tuple[int, ...]]],
) -> str | None:
    """Which of these (tensor, shape) pairs the kernels cannot read, or
    None. Weights are int32, block scales FP8 and global scales FP32."""
    dtypes = {"w": torch.int32, "s": torch.float8_e4m3fn, "g": torch.float32}
    for name, (weight, shape) in weights.items():
        dtype = dtypes[name[0]]
        if (
            weight is None
            or tuple(weight.shape) != shape
            or weight.dtype != dtype
            or not weight.is_contiguous()
        ):
            found = None if weight is None else (tuple(weight.shape), weight.dtype)
            return f"weight {name} is {found}, and the kernels take {shape}, {dtype}"
    return None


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


def _kernel_args(weights: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """The weights as the kernels take them: the FP8 block scales as bytes."""
    return tuple(
        t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t
        for t in weights.values()
    )


class FusedMoEKernels:
    """The routed experts and the shared expert of one MoE layer for a draft
    pass with shared routing, in two launches."""

    def __init__(
        self,
        mixer: "NemotronHMoE",
        block_len: int,
        weights: dict[str, torch.Tensor],
        scratch: FusedMoEScratch,
    ) -> None:
        # Imported here: the module needs CuTe DSL.
        from .ops.cute_dsl.solospec_fused_moe import _SOLOSPEC_FUSED_MOE_KERNEL

        self.mixer = mixer
        self.block_len = block_len
        self.weights = _kernel_args(weights)
        self.scratch = scratch
        # Compiled now, never in a draft pass (it runs as one CUDA graph).
        self.kernel = _SOLOSPEC_FUSED_MOE_KERNEL
        self.kernel.warmup(
            hidden=_HIDDEN, top_k=_TOP_K, width=_ROUTED_WIDTH, block_len=block_len
        )

    def refresh(self) -> None:
        """Repacks the Marlin copy of the shared expert's weights in place
        after the target's weights are replaced, so that captured CUDA graphs
        keep their addresses. The other weights are the layer's own."""
        weights = marlin_weights(self.mixer, _TOP_K, self.block_len)
        assert not isinstance(weights, str), weights
        for old, new in zip(self.weights, _kernel_args(weights)):
            if old.data_ptr() != new.data_ptr():
                old.copy_(new)

    def fits(self, num_rows: int) -> bool:
        """Whether the scratch holds the draft blocks of `num_rows` rows."""
        return num_rows // self.block_len <= self.scratch.max_num_blocks

    def __call__(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The shared expert's output and the routed experts' output before
        the routed scale. Every row of a block uses the experts of the
        block's first row in `topk_ids`."""
        hidden_states = hidden_states.contiguous()
        routed = torch.empty_like(hidden_states)
        shared = torch.empty_like(hidden_states)
        self.kernel(
            x=hidden_states,
            ids=topk_ids,
            w=topk_weights,
            block_len=self.block_len,
            weights=self.weights,
            scratch=self.scratch.buffers,
            out=routed,
            out_shared=shared,
            grid=self.scratch.num_sms,
        )
        return shared, routed


class FusedMoEDraft:
    """The fused kernels of the MoE layers of one draft model, which share
    one scratch."""

    def __init__(self, block_len: int, max_num_blocks: int) -> None:
        self.block_len = block_len
        self.max_num_blocks = max_num_blocks
        self.scratch: FusedMoEScratch | None = None

    def kernels(self, mixer: "NemotronHMoE", top_k: int) -> FusedMoEKernels | None:
        """The fused kernels of this layer, or None (with the reason in the
        log) if they cannot run it."""
        weights = marlin_weights(mixer, top_k, self.block_len)
        if isinstance(weights, str):
            logger.info_once(
                "SoloSpec drafts without the fused MoE kernels: %s.", weights
            )
            return None
        if self.scratch is None:
            device = mixer.gate.weight.device
            self.scratch = FusedMoEScratch(self.block_len, self.max_num_blocks, device)
        return FusedMoEKernels(mixer, self.block_len, weights, self.scratch)
