# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AITER MegaMoE TP for Qwen4Exp prefill under TP (`--moe-backend aiter_mega_moe`).

Every TP rank holds all experts with the intermediate dimension sharded. From
`MEGA_MOE_MIN_TOKENS` rows, AITER's `MegaMoeTP` (comm_mode "ar") runs the
routed and fused shared experts and the all-reduce of their output as one
persistent launch. Smaller batches run the AITER MXFP4 experts selected as
under `auto`, then the all-reduce: both branches return reduced outputs.

MegaMoeTP reads the AITER A4W4 experts' weights in place (`shuffle_weight(16,
16)` + `e8m0_shuffle`, gate rows then up rows, the shared expert last). One
instance serves every layer of a shape (`set_weights` per call).
"""

from dataclasses import dataclass
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    MoERunner,
    RoutedExperts,
    SharedExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.quantization.quark.quark_moe import (
    QuarkOCP_MX_MoEMethod,
)
from vllm.utils.math_utils import cdiv

from ..common.hyperconnection import is_hc_sequence_parallel_enabled

logger = init_logger(__name__)

MEGA_MOE_BACKEND = "aiter_mega_moe"
# MegaMoeTP's big-M kernel is faster than the AITER experts + INT4 QuickReduce
# from 8192 tokens at the Qwen3.8-Flash-Next shape (MI355X, TP2).
MEGA_MOE_MIN_TOKENS = 8192

_RUNTIMES: dict[tuple, Any] = {}


def mega_moe_overrides(
    vllm_config: VllmConfig, fused_shared_expert: bool
) -> dict[str, Any]:
    """`FusedMoEFactory` class arguments of a Qwen4Exp MoE layer."""
    if vllm_config.kernel_config.moe_backend != MEGA_MOE_BACKEND:
        return {}
    _validate(vllm_config)
    if not fused_shared_expert:
        # (the MTP layer: the checkpoint keeps its shared expert unquantized)
        logger.info_once(
            "Qwen4Exp MegaMoeTP: MoE layers whose shared expert is not fused "
            "run the AITER experts at every batch size"
        )
        return {"moe_config_cls": Qwen4ExpRocmMoEConfig}
    return {
        "moe_config_cls": Qwen4ExpRocmMoEConfig,
        "routed_experts_cls": Qwen4ExpMegaMoEExperts,
        "runner_cls": Qwen4ExpMegaMoERunner,
    }


def _validate(vllm_config: VllmConfig) -> None:
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.platforms.rocm import get_cdna_version

    flag = f"Qwen4Exp --moe-backend {MEGA_MOE_BACKEND}"
    parallel = vllm_config.parallel_config
    if get_cdna_version() != 4 or not rocm_aiter_ops.is_fused_moe_enabled():
        raise ValueError(
            f"{flag} requires gfx950, VLLM_ROCM_USE_AITER=1 and "
            "VLLM_ROCM_USE_AITER_MOE=1."
        )
    if (
        parallel.tensor_parallel_size < 2
        or parallel.data_parallel_size > 1
        or parallel.prefill_context_parallel_size > 1
        or parallel.enable_expert_parallel
        or parallel.enable_dbo
        or is_hc_sequence_parallel_enabled(vllm_config)
    ):
        raise NotImplementedError(
            f"{flag} requires TP > 1 without data, expert or prefill context "
            "parallelism, DBO, or sequence-parallel MoE / HC."
        )
    if not rocm_aiter_ops.is_fusion_moe_shared_experts_enabled():
        raise NotImplementedError(
            f"{flag} requires the fused shared expert "
            "(VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1)."
        )
    if vllm_config.model_config.dtype != torch.bfloat16:
        raise ValueError(f"{flag} requires --dtype bfloat16.")
    if vllm_config.scheduler_config.max_num_batched_tokens < MEGA_MOE_MIN_TOKENS:
        raise ValueError(
            f"{flag} runs batches of {MEGA_MOE_MIN_TOKENS} tokens or more: "
            f"set --max-num-batched-tokens to at least {MEGA_MOE_MIN_TOKENS}."
        )
    capture = vllm_config.compilation_config.max_cudagraph_capture_size or 0
    if capture >= MEGA_MOE_MIN_TOKENS:
        raise ValueError(
            f"{flag}: MegaMoE batches cannot be captured in CUDA graphs; keep "
            f"max_cudagraph_capture_size below {MEGA_MOE_MIN_TOKENS}."
        )


@dataclass
class Qwen4ExpRocmMoEConfig(FusedMoEConfig):
    """The batches MegaMoE does not take pick their experts as under `auto`."""

    def __post_init__(self) -> None:
        if self.moe_backend == MEGA_MOE_BACKEND:
            self.moe_backend = "auto"
        super().__post_init__()


def _weights(layer: RoutedExperts) -> dict[str, torch.Tensor]:
    return {
        "w1": layer.w13_weight,
        "w1_scale": layer.w13_weight_scale,
        "w2": layer.w2_weight,
        "w2_scale": layer.w2_weight_scale,
    }


def _runtime(layer: RoutedExperts, moe: FusedMoEConfig) -> Any:
    from aiter import ActivationType
    from aiter.ops.flydsl.mega_moe_tp import MegaMoeTP, MegaMoeTPConfig

    n_shared = layer.expert_map_manager.num_fused_shared_experts
    if n_shared != 1:
        raise NotImplementedError(
            f"MegaMoeTP runs one fused shared expert, not {n_shared}"
        )
    tp = get_tp_group()
    w = _weights(layer)
    experts, hidden = w["w1"].shape[0], moe.hidden_dim
    # w2: [experts, hidden, inter / 2] packed FP4 (inter padded for AITER)
    inter = w["w2"].shape[-1] * 2
    topk = moe.experts_per_token + n_shared
    key = (tp.unique_name, w["w1"].device, hidden, inter, experts, topk)
    rt = _RUNTIMES.get(key)
    if rt is None:
        cfg = MegaMoeTPConfig(
            rank=tp.rank_in_group,
            world_size=tp.world_size,
            model_dim=hidden,
            inter_dim=inter,
            experts=experts,
            topk=topk,
            max_local_tokens=cdiv(moe.max_num_tokens, tp.world_size),
            activation=ActivationType.Silu,
            comm_mode="ar",
            comm_dtype="int8",
            bigm_min_tokens=MEGA_MOE_MIN_TOKENS,
        )
        rt = MegaMoeTP(cfg, group=tp.device_group, device=w["w1"].device, **w)
        # Collective: compiles and runs every big-M kernel a batch can launch.
        rt.prepare(cdiv(MEGA_MOE_MIN_TOKENS, tp.world_size))
        _RUNTIMES[key] = rt
        logger.info_once(
            "Qwen4Exp MegaMoeTP: %d tokens and up, H=%d I=%d E=%d top-%d, "
            "max %d tokens",
            MEGA_MOE_MIN_TOKENS,
            hidden,
            inter,
            experts,
            topk,
            moe.max_num_tokens,
        )
    return rt


class Qwen4ExpMegaMoEMethod(QuarkOCP_MX_MoEMethod):
    runtime: Any = None

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        super().process_weights_after_loading(layer)
        if self.mxfp4_backend != Mxfp4MoeBackend.AITER_MXFP4_MXFP4:
            raise NotImplementedError(
                "MegaMoeTP reads the AITER MXFP4 W4A4 experts' weights, not "
                f"{self.mxfp4_backend.value}'s"
            )
        self.runtime = _runtime(layer, self.moe)

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if x.shape[0] < MEGA_MOE_MIN_TOKENS:
            out = super().apply(
                layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
            )
            assert isinstance(out, torch.Tensor)
            return tensor_model_parallel_all_reduce(out)
        rt = self.runtime
        rt.set_weights(**_weights(layer))
        out = torch.empty_like(x)
        rt(x, topk_weights, topk_ids, out=out)
        torch._assert_async(
            rt.error_flag().eq(0), "MegaMoeTP: a wait on a peer rank timed out"
        )
        return out


class Qwen4ExpMegaMoEExperts(RoutedExperts):
    def _get_quant_method(self, prefix, quant_config, moe_config):
        method = super()._get_quant_method(prefix, quant_config, moe_config)
        if type(method) is not QuarkOCP_MX_MoEMethod:
            raise NotImplementedError(
                f"Qwen4Exp --moe-backend {MEGA_MOE_BACKEND} runs Quark MXFP4 "
                f"experts, not {type(method).__name__}"
            )
        return Qwen4ExpMegaMoEMethod(
            moe_config, method.weight_quant_key, method.activation_quant_key
        )


class Qwen4ExpMegaMoERunner(MoERunner):
    @property
    def _fused_output_is_reduced(self) -> bool:
        return True
