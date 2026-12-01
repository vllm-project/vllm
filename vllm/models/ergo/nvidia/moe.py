# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo feed-forward layers: the dense ReLU² MLP and the MoE with a per-expert
output RMSNorm before the top-k sum, plus a shared expert."""

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed.communication_op import tensor_model_parallel_all_gather
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    MoERunner,
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
    DeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.models.utils import sequence_parallel_chunk

from ..configs import ErgoConfig
from .norm import ErgoNormScale
from .ops.moe import expert_rmsnorm_weighted_sum


def _relu2(x: torch.Tensor) -> torch.Tensor:
    return F.relu(x.float()).square().to(x.dtype)


def non_expert_linear_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Pre-quantized Ergo MXFP8 checkpoints only quantize routed experts;
    attention, dense FFN and shared-expert linears stay BF16 even though
    `config.json` omits `ignored_layers`."""
    if isinstance(quant_config, ModelOptMxFp8Config):
        return None
    return quant_config


class ErgoMLP(nn.Module):
    """Dense ReLU² FFN of the leading layers of MoE models."""

    def __init__(
        self,
        config: ErgoConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        assert config.first_dense_intermediate_size is not None
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up, _ = self.up(x)
        output, _ = self.down(_relu2(up))
        return output


class ErgoMoE(nn.Module):
    """Sigmoid-routed ReLU² experts plus a tensor-parallel shared expert.
    Each expert's output is RMS-normalized with its own scale before the
    weighted sum."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: ErgoConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        num_experts = config.num_experts
        assert config.moe_intermediate_size is not None
        assert config.shared_intermediate_size is not None
        if not config.moe_expert_output_rms_norm:
            raise ValueError("Ergo requires moe_expert_output_rms_norm=true")
        self.eps = config.rms_norm_eps
        parallel_config = vllm_config.parallel_config
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe
        enable_eplb = parallel_config.enable_eplb
        if parallel_config.enable_elastic_ep:
            # A reconfigured experts kernel would drop the per-expert norm hook.
            raise NotImplementedError("Ergo does not support elastic EP yet.")
        self.n_logical_experts = num_experts
        self.n_redundant_experts = (
            parallel_config.eplb_config.num_redundant_experts if enable_eplb else 0
        )
        self.n_physical_experts = num_experts + self.n_redundant_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor or 1.0

        # bf16-rounded router weights (rounded at load); the logits accumulate
        # in fp32, which is exact for bf16 x bf16 products.
        self.gate_kernel = nn.Parameter(
            torch.empty(num_experts, hidden_size, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.router_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )
        self.experts: MoERunner = FusedMoEFactory(
            num_experts=num_experts,
            top_k=self.top_k,
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=True,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.experts",
            scoring_func="sigmoid",
            e_score_correction_bias=self.router_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_scale_mode=RoutedScaleMode.ROUTER,
            activation="relu2_no_mul",
            is_sequence_parallel=self.is_sequence_parallel,
            ckpt_names=("up_proj", "down_proj", None),
            router_logits_dtype=torch.float32,
            enable_eplb=enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            # The reference runs its MXFP8 and MXFP4 experts on MXFP8
            # activations.
            qat_activation_key=kMxfp8Dynamic
            if isinstance(vllm_config.quant_config, (Mxfp4Config, ModelOptMxFp8Config))
            else None,
        )
        routed_experts = self.experts.routed_experts
        if routed_experts.moe_config.moe_parallel_config.tp_size > 1:
            raise NotImplementedError(
                "Ergo applies per-expert output RMSNorm before the top-k "
                "sum, which requires full expert outputs on one rank. "
                "Enable expert parallelism with --enable-expert-parallel "
                "when using TP > 1."
            )
        self.n_local_physical_experts = routed_experts.local_num_experts
        # One row per local expert slot, on the routed experts so that EPLB
        # moves it with the expert weights.
        routed_experts.register_parameter(
            "expert_output_norm_scale",
            nn.Parameter(
                torch.empty(
                    self.n_local_physical_experts,
                    hidden_size,
                    dtype=torch.float32,
                ),
                requires_grad=False,
            ),
        )
        # TP-sharded: its output is reduced before the norm, which needs
        # whole rows.
        linear_quant_config = non_expert_linear_quant_config(vllm_config.quant_config)
        self.shared_up_proj = ColumnParallelLinear(
            hidden_size,
            config.shared_intermediate_size,
            bias=False,
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_up_proj",
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            hidden_size,
            bias=False,
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_down_proj",
        )
        self.shared_expert_output_norm = ErgoNormScale(hidden_size)

    def physical_to_local_slot(self) -> list[int]:
        """Local slot of each physical expert in the initial arrangement, -1
        when it is on another rank."""
        expert_map = self.experts.routed_experts.expert_map
        if expert_map is None:
            return list(range(self.n_physical_experts))
        return expert_map.tolist()

    def process_weights_after_loading(self) -> None:
        quant_method = self.experts.routed_experts.quant_method
        moe_kernel = getattr(quant_method, "moe_kernel", None)
        experts = None if moe_kernel is None else moe_kernel.fused_experts
        if not isinstance(experts, (DeepGemmExperts, MarlinExperts, TritonExperts)):
            raise NotImplementedError(
                "Ergo normalizes every route before the top-k sum, which needs "
                "DeepGEMM, Marlin or Triton experts; got "
                f"{type(experts).__name__} from {type(quant_method).__name__}."
            )
        experts.post_gemm2_hook = self._finalize_routes

    def _finalize_routes(
        self, unfinalized: UnfinalizedMoEOutput, output: torch.Tensor
    ) -> None:
        routed_experts = self.experts.routed_experts
        expert_rmsnorm_weighted_sum(
            unfinalized,
            routed_experts.expert_output_norm_scale,
            routed_experts.expert_map,
            self.eps,
            output,
        )

    def _shared_expert(self, x: torch.Tensor) -> torch.Tensor:
        """The TP-sharded shared expert before its norm, on the rows of `x`."""
        up, _ = self.shared_up_proj(x)
        shared, _ = self.shared_down_proj(_relu2(up))
        return shared

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The routed output and the shared expert's output before its norm,
        which the block boundary applies."""
        shared = self._shared_expert(x)
        num_tokens = x.shape[0]
        routed_input = sequence_parallel_chunk(x) if self.is_sequence_parallel else x
        router_logits = torch.mm(
            routed_input, self.gate_kernel.t(), out_dtype=torch.float32
        )
        routed = self.experts(hidden_states=routed_input, router_logits=router_logits)
        if self.is_sequence_parallel:
            routed = tensor_model_parallel_all_gather(routed, 0)[:num_tokens]
        return routed, shared
