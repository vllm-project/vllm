# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's MoE on one DeepGEMM MegaMoE launch (`--moe-backend
deep_gemm_mega_moe`): the routed ReLU² experts, the BF16 shared expert and
every per-expert output RMSNorm."""

from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_BF16,
    MEGA_MOE_MXFP4,
    MEGA_MOE_MXFP8,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
    MegaMoEWeightFormat,
    MegaMoEWeightSpec,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    fused_topk_bias,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Static
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.utils.math_utils import cdiv

from ..configs import ErgoConfig


def _check_online_mxfp8(vllm_config: VllmConfig, prefix: str) -> None:
    """MegaMoE quantizes BF16 checkpoint experts to MXFP8 as they load;
    require the online config that asks for it on the FusedMoE path.

    Raises:
        NotImplementedError: If the experts at `prefix` are not set to online
            MXFP8.

    """
    quant_config = vllm_config.quant_config
    online_config = (
        quant_config
        if isinstance(quant_config, OnlineQuantizationConfig)
        else getattr(quant_config, "online_quantization_config", None)
    )
    if (
        online_config is None
        or (resolved := online_config.resolve_quant_method_cls(RoutedExperts, prefix))
        is None
        or resolved[3].weight != kMxfp8Static
    ):
        raise NotImplementedError(
            "Ergo MegaMoE runs MXFP8 routed experts; pass --quantization online "
            """--quantization-config '{"moe": "mxfp8"}'."""
        )
    source, quant_key_str, target_pattern, _, _ = resolved
    # Counted in the online quantization summary like a FusedMoE layer.
    online_config.quantized_layers[prefix] = (
        source.value,
        quant_key_str,
        target_pattern,
    )


def _weight_format(vllm_config: VllmConfig, prefix: str) -> MegaMoEWeightFormat:
    quant_config = vllm_config.quant_config
    if isinstance(quant_config, Mxfp4Config):
        return MEGA_MOE_MXFP4
    if not isinstance(quant_config, ModelOptMxFp8Config):
        _check_online_mxfp8(vllm_config, prefix)
    return MEGA_MOE_MXFP8


class ErgoMegaMoEExperts(DeepGemmMegaMoEExperts):
    """MegaMoE experts loaded from an Ergo checkpoint, fusing its BF16 shared
    expert, whose unsharded weights they own.

    Pre-quantized experts are stored `[E, out, in]` with `<name>_scale`
    scales. BF16 experts are stored `[E, in, out]` and quantized to MXFP8 as
    they load, once per local logical expert.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        shared_intermediate_size: int,
        prequantized: bool,
        **kwargs,
    ):
        self._shared_intermediate_size = shared_intermediate_size
        self._prequantized = prequantized
        super().__init__(vllm_config, **kwargs)

    def _fusable_shared_experts(
        self, shared_experts: nn.Module | None
    ) -> tuple[int, MegaMoEWeightSpec | None]:
        """Ergo's shared expert, fused unconditionally.

        Raises:
            NotImplementedError: If the kernel cannot fuse it.

        """
        size, spec = self._shared_intermediate_size, MEGA_MOE_BF16.routed
        if size % self.intermediate_size:
            raise NotImplementedError(
                f"Ergo's shared expert width {size} is not a multiple of the "
                f"routed {self.intermediate_size}."
            )
        if not self._kernel_fuses_shared_experts(spec):
            raise NotImplementedError(
                "The installed DeepGEMM cannot fuse Ergo's BF16 shared expert; "
                "install the build pinned in cmake/external_projects/deepgemm.cmake."
            )
        return size // self.intermediate_size, spec

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        """Load the stacked `up_proj` / `down_proj` experts and their scales,
        and `shared_experts.*` tensors."""
        for name, weight in weights:
            leaf = name.removesuffix("_scale")
            if leaf not in ("up_proj", "down_proj"):
                yield from super().load_weights([(name, weight)])
            elif self._prequantized:
                suffix = "weight_scale" if leaf != name else "weight"
                yield from super().load_weights([(f"{leaf}.{suffix}", weight)])
            else:
                yield from self._load_bf16_experts(leaf, weight)

    def _load_bf16_experts(self, leaf: str, experts: torch.Tensor) -> Iterable[str]:
        shard_id, prefix = ("w1", "w13") if leaf == "up_proj" else ("w2", "w2")
        names = (f"{prefix}_weight", f"{prefix}_weight_scale")
        params = [getattr(self, n) for n in names]
        local_logicals = {
            p % self.num_logical_experts
            for p in range(self.experts_start_idx, self.experts_end_idx)
        }
        for logical in sorted(local_logicals):
            weight = experts[logical].t().to(params[0].device, torch.bfloat16)
            for name, param, tensor in zip(
                names, params, mxfp8_e4m3_quantize(weight.contiguous())
            ):
                self.weight_loader(
                    param, tensor, name, shard_id=shard_id, expert_id=logical
                )
        yield from names


class ErgoMegaMoE(nn.Module):
    """`ErgoMoE` as one MegaMoE launch, which applies every norm and sums the
    shared expert in. The shared expert is replicated on every rank (about
    12.7 GB more per GPU than TP4 on the released model). Under TP the layer
    routes this rank's token shard of the batch."""

    # Checkpoint tensors (after the model's mapper) the experts own.
    _SHARED_TENSORS = {
        "shared_up_proj.weight": "shared_experts.w1.weight",
        "shared_down_proj.weight": "shared_experts.w2.weight",
    }
    _NORM_SCALES = {
        "experts.routed_experts.expert_output_norm_scale": "post_expert_norm_scale",
        "shared_expert_output_norm.scale": "shared_post_expert_norm_scale",
    }

    def __init__(self, vllm_config: VllmConfig, config: ErgoConfig, prefix: str):
        super().__init__()
        assert config.moe_intermediate_size is not None
        assert config.shared_intermediate_size is not None
        if not config.moe_expert_output_rms_norm:
            raise ValueError("Ergo requires moe_expert_output_rms_norm=true")
        parallel_config = vllm_config.parallel_config
        if not parallel_config.enable_expert_parallel:
            raise NotImplementedError(
                "Ergo MegaMoE requires expert parallel. Enable it with "
                "--enable-expert-parallel."
            )
        if parallel_config.enable_elastic_ep:
            raise NotImplementedError("Ergo does not support elastic EP yet.")
        num_experts = config.num_experts
        self.n_logical_experts = num_experts
        self.n_redundant_experts = (
            parallel_config.eplb_config.num_redundant_experts
            if parallel_config.enable_eplb
            else 0
        )
        self.n_physical_experts = num_experts + self.n_redundant_experts
        ep_group = get_ep_group()
        if self.n_physical_experts % ep_group.world_size:
            raise ValueError(
                f"{self.n_physical_experts} experts do not divide evenly over "
                f"{ep_group.world_size} EP ranks."
            )
        self.n_local_physical_experts = self.n_physical_experts // ep_group.world_size
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor or 1.0

        self.gate = GateLinear(
            config.hidden_size,
            num_experts,
            out_dtype=torch.float32,
            params_dtype=torch.bfloat16,
            prefix=f"{prefix}.gate",
        )
        self.router_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )
        experts_prefix = f"{prefix}.experts"
        weight_format = _weight_format(vllm_config, experts_prefix)
        self.experts = ErgoMegaMoEExperts(
            vllm_config,
            shared_intermediate_size=config.shared_intermediate_size,
            prequantized=weight_format == MEGA_MOE_MXFP4
            or isinstance(vllm_config.quant_config, ModelOptMxFp8Config),
            num_experts=self.n_physical_experts,
            num_local_experts=self.n_local_physical_experts,
            experts_start_idx=ep_group.rank_in_group * self.n_local_physical_experts,
            num_logical_experts=num_experts,
            top_k=self.top_k,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            activation=MegaMoEActivation("relu2"),
            weight_format=weight_format,
            # Each TP rank routes only its shard of the batch.
            max_num_tokens=cdiv(
                vllm_config.scheduler_config.max_num_batched_tokens,
                get_tensor_model_parallel_world_size(),
            ),
            post_expert_norm_eps=config.rms_norm_eps,
            prefix=experts_prefix,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, weight in weights:
            if name in self._SHARED_TENSORS:
                name, weight = self._SHARED_TENSORS[name], weight.to(torch.bfloat16)
            if name in self._NORM_SCALES:
                name = f"experts.{self._NORM_SCALES[name]}"
            elif name.startswith(("up_proj", "down_proj", "shared_experts.")):
                loaded.update(
                    f"experts.{n}" for n in self.experts.load_weights([(name, weight)])
                )
                continue
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)
        return loaded

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The routed plus normed shared output of the rows of `x`."""
        router_logits, _ = self.gate(x)
        topk_weights, topk_ids = fused_topk_bias(
            hidden_states=x,
            gating_output=router_logits,
            scoring_func="sigmoid",
            e_score_correction_bias=self.router_bias,
            topk=self.top_k,
            renormalize=True,
            routed_scaling_factor=self.routed_scaling_factor,
        )
        return self.experts(x, topk_weights, topk_ids)
