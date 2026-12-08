# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo MXFP4 MoE on one copy of the routed weights: TRT-LLM experts for small
replicated batches, one DeepGEMM MegaMoE launch for sequence shards."""

from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_MXFP4,
    MegaMoEActivation,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    fused_topk_bias,
)
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.utils.math_utils import cdiv

from ..configs import ErgoConfig
from .mega_moe import ErgoMegaMoEExperts
from .moe import ErgoMoE

# Total tokens of a step up to which TRT-LLM beats MegaMoE: on B300 at TEP4 and
# TEP8 with DSpark k=8, TRT-LLM wins at 32 requests (288 tokens) and MegaMoE at
# 40 (360 tokens).
_TRTLLM_MAX_TOKENS = 288


def trtllm_max_tokens(vllm_config: VllmConfig) -> int:
    """Tokens up to which the hybrid MoE runs TRT-LLM on replicated tokens;
    0 when Ergo's MoE is not the hybrid."""
    parallel_config = vllm_config.parallel_config
    if not (
        vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        and isinstance(vllm_config.quant_config, Mxfp4Config)
        and parallel_config.enable_expert_parallel
        and not parallel_config.enable_eplb
        and parallel_config.data_parallel_size == 1
        and parallel_config.tensor_parallel_size in (4, 8)
    ):
        return 0
    return _TRTLLM_MAX_TOKENS


class _TrtllmMegaMoEExperts(ErgoMegaMoEExperts):
    """MegaMoE over the TRT-LLM MXFP4 weights of `ErgoHybridMoE.experts`
    (`weight_layout="trtllm"`). It owns the fused BF16 shared expert only;
    the post-expert norm table belongs to the hybrid layer."""

    def __init__(self, *args, norm_table: torch.Tensor, **kwargs):
        self._norm_table = norm_table
        super().__init__(*args, **kwargs)
        self._kernel_kwargs["weight_layout"] = "trtllm"
        self.routed_layer: nn.Module | None = None

    def _create_weights(self) -> None:
        s, h = self.intermediate_size * self.num_shared_experts, self.hidden_size
        assert self.shared_spec is not None
        self._register_weight("shared_l1", (s, h), self.shared_spec)
        self._register_weight("shared_l2", (h, s), self.shared_spec)

    def _trtllm_weights(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        layer = self.routed_layer
        weight, scale = (getattr(layer, f"{name}_weight{s}") for s in ("", "_scale"))
        return weight.view(torch.int8), scale.view(torch.uint8)

    @property
    def l1_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._trtllm_weights("w13")

    @property
    def l2_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._trtllm_weights("w2")

    def _post_expert_norm_kwargs(self) -> dict:
        return {
            "post_expert_norm_scales": self._norm_table,
            "post_expert_norm_eps": self.post_expert_norm_eps,
        }


class ErgoHybridMoE(ErgoMoE):
    """`ErgoMoE` whose sequence-sharded steps run MegaMoE on the same routed
    weights, with the shared expert and every norm fused in. The shared expert
    is stored whole: MegaMoE reads all of it, TRT-LLM steps this rank's slice."""

    _SHARED_TENSORS = {
        "shared_up_proj.weight": "shared_experts.w1.weight",
        "shared_down_proj.weight": "shared_experts.w2.weight",
    }

    def __init__(self, vllm_config: VllmConfig, config: ErgoConfig, prefix: str):
        kernel_config = vllm_config.kernel_config
        moe_backend, kernel_config.moe_backend = kernel_config.moe_backend, "auto"
        # The routed experts run TRT-LLM; MegaMoE launches on their weights.
        try:
            super().__init__(vllm_config, config, prefix)
        finally:
            kernel_config.moe_backend = moe_backend
        del self.shared_up_proj, self.shared_down_proj
        routed_experts = self.experts.routed_experts
        hidden_size, e = config.hidden_size, self.n_local_physical_experts
        assert config.shared_intermediate_size is not None
        # The MegaMoE norm table: local expert rows, then the shared row.
        norm_table = torch.empty(e + 1, hidden_size, dtype=torch.float32)
        routed_experts.expert_output_norm_scale.data = norm_table[:e]
        self.shared_expert_output_norm.scale.data = norm_table[e]
        ep_group = get_ep_group()
        tp_size = get_tensor_model_parallel_world_size()
        self.mega_moe = _TrtllmMegaMoEExperts(
            vllm_config,
            norm_table=norm_table,
            shared_intermediate_size=config.shared_intermediate_size,
            prequantized=True,
            num_experts=self.n_physical_experts,
            num_local_experts=e,
            experts_start_idx=ep_group.rank_in_group * e,
            num_logical_experts=self.n_logical_experts,
            top_k=self.top_k,
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size,
            activation=MegaMoEActivation("relu2"),
            weight_format=MEGA_MOE_MXFP4,
            max_num_tokens=cdiv(
                vllm_config.scheduler_config.max_num_batched_tokens, tp_size
            ),
            post_expert_norm_eps=config.rms_norm_eps,
            prefix=f"{prefix}.mega_moe",
        )
        self.mega_moe.routed_layer = routed_experts
        shard = config.shared_intermediate_size // tp_size
        rank = get_tensor_model_parallel_rank()
        self._shared_slice = slice(rank * shard, (rank + 1) * shard)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        shared, others = [], []
        for name, weight in weights:
            if name in self._SHARED_TENSORS:
                shared.append((self._SHARED_TENSORS[name], weight.to(torch.bfloat16)))
            else:
                others.append((name, weight))
        loaded = super().load_weights(others)
        loaded.update(f"mega_moe.{n}" for n in self.mega_moe.load_weights(shared))
        return loaded

    def _shared_expert(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's slice of the shared expert before its norm, reduced."""
        up = self.mega_moe.shared_l1_weight[self._shared_slice]
        down = self.mega_moe.shared_l2_weight[:, self._shared_slice]
        hidden = self.shared_act_fn(nn.functional.linear(x, up))
        return tensor_model_parallel_all_reduce(nn.functional.linear(hidden, down))

    def forward(
        self, x: torch.Tensor, sequence_parallel: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """TRT-LLM on replicated tokens: the routed output and the shared
        expert's before its norm. MegaMoE on this rank's token shard: the
        whole output, the shared expert's normed and added."""
        if not sequence_parallel:
            return super().forward(x)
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
        return self.mega_moe(x, topk_weights, topk_ids), None
