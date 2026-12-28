# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import torch.nn as nn

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    _MXFP8_WEIGHT,
    DeepGemmMegaMoEExperts,
    _matches_weight_spec,
)
from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep import (
    FlashInferMoeEpWeights,
    is_sm107_device,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    FLASHINFER_MOE_EP_MXFP4_BACKENDS,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.utils import copy_weight_

logger = init_logger(__name__)


def _megakernel_fuses(routed_experts: RoutedExperts, shared_experts: nn.Module) -> bool:
    """Whether the layer's megakernel runs `shared_experts` in its launch."""
    backend = getattr(routed_experts.quant_method, "mxfp4_backend", None)
    if not is_sm107_device() or backend not in FLASHINFER_MOE_EP_MXFP4_BACKENDS:
        return False
    gate_up, down = shared_experts.gate_up_proj, shared_experts.down_proj
    hidden, inter = down.weight.shape
    if (
        tuple(gate_up.weight.shape) != (2 * inter, hidden)
        or hidden % 128
        or inter % 128
    ):
        reason = (
            "needs a shared MLP with hidden and intermediate sizes in multiples of "
            f"128; got {tuple(gate_up.weight.shape)} and {tuple(down.weight.shape)}"
        )
    elif not all(_matches_weight_spec(lin, _MXFP8_WEIGHT) for lin in (gate_up, down)):
        reason = (
            "needs E4M3 shared-expert weights with UE8M0 block scales; got weight "
            f"{gate_up.weight.dtype}"
        )
    else:
        return True
    logger.warning_once("Disabling MegaMoE shared-expert fusion: %s.", reason)
    return False


class SharedExpertFusionMoERunner(MoERunner):
    """MoE runner whose FlashInfer megakernel also runs the shared expert.

    The SM107 MXFP4 megakernel takes an MXFP8 shared expert and adds its output
    to the routed output in the same launch. Whether it does is decided here,
    before any weight loads; a fused layer owns the shared-expert weights and
    the caller drops its shared MLP. The weights stay out of `routed_experts`,
    whose parameters EPLB rearranges per expert.
    """

    def __init__(
        self,
        *args,
        routed_experts: RoutedExperts,
        shared_experts: nn.Module | None = None,
        **kwargs,
    ) -> None:
        fused = shared_experts is not None and _megakernel_fuses(
            routed_experts, shared_experts
        )
        super().__init__(
            *args,
            routed_experts=routed_experts,
            shared_experts=None if fused else shared_experts,
            **kwargs,
        )
        self.has_fused_shared_experts = fused
        if not fused:
            return
        assert shared_experts is not None
        hidden, inter = shared_experts.down_proj.weight.shape
        # One row per output and one scale per 32 inputs; w13 holds the gate
        # rows, then the up rows.
        for name, rows, cols in (("w13", 2 * inter, hidden), ("w2", hidden, inter)):
            weight = torch.zeros(1, rows, cols, dtype=torch.float8_e4m3fn)
            scale = torch.zeros(1, rows, cols // 32, dtype=torch.float8_e8m0fnu)
            self.register_parameter(
                f"shared_{name}_weight", nn.Parameter(weight, requires_grad=False)
            )
            self.register_parameter(
                f"shared_{name}_weight_scale", nn.Parameter(scale, requires_grad=False)
            )
        # The megakernel is built from the routed experts, after loading.
        routed_experts.shared_expert_weights = FlashInferMoeEpWeights(
            w13=self.shared_w13_weight,
            w2=self.shared_w2_weight,
            w13_scale=self.shared_w13_weight_scale,
            w2_scale=self.shared_w2_weight_scale,
        )

    def load_shared_expert_weight(self, name: str, loaded_weight: torch.Tensor) -> str:
        """Load one shared-expert checkpoint tensor; return the parameter name."""
        if ".w2." in name or ".down_proj." in name:
            param_name = "shared_w2_weight"
        elif ".w1." in name or ".w3." in name:
            param_name = "shared_w13_weight"
        else:
            raise ValueError(f"Unexpected shared-expert tensor: {name}")
        is_scale = "weight_scale" in name
        if is_scale:
            param_name += "_scale"
        dst = getattr(self, param_name).data[0]
        if "w13" in param_name:
            gate, up = dst.chunk(2)
            dst = up if ".w3." in name else gate
        if is_scale:
            # Checkpoints may hold one scale per 128x128 block.
            loaded_weight = DeepGemmMegaMoEExperts._expand_scale(
                loaded_weight, *dst.shape
            )
        copy_weight_(dst, loaded_weight)
        return f"{name.partition('shared_experts.')[0]}experts.{param_name}"
