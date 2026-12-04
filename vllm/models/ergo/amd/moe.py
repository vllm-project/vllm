# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_dp_group, get_ep_group, get_node_count
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterMxfp4Experts,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEExperts
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.platforms import current_platform

from ..configs import ErgoConfig
from ..nvidia.moe import ErgoMoE as _ErgoMoE
from .flat_router import MAX_ROWS, flat_routes_from_logits
from .fused_ep import amd_kernels_fused_ep, get_fused_ep_workspace

logger = init_logger(__name__)


class ErgoMoE(_ErgoMoE):
    def __init__(
        self, vllm_config: VllmConfig, config: ErgoConfig, prefix: str
    ) -> None:
        super().__init__(vllm_config, config, prefix)
        self.use_fused_ep = envs.VLLM_ROCM_ERGO_FUSED_EP
        self._ergo_flat_router_enabled = (
            self.use_fused_ep
            and envs.VLLM_ROCM_ERGO_ROUTER_V2
            and config.num_experts == 256
            and vllm_config.lora_config is None
        )
        if self.use_fused_ep:
            self._check_fused_ep_config(vllm_config, config)
            self.prefix = prefix
            vllm_config.compilation_config.static_forward_context[prefix] = self

    def _check_fused_ep_config(
        self, vllm_config: VllmConfig, config: ErgoConfig
    ) -> None:
        error = "VLLM_ROCM_ERGO_FUSED_EP=1 requires "
        if not current_platform.is_rocm():
            raise ValueError(error + "ROCm gfx950.")
        from vllm.platforms.rocm import on_gfx950

        if not on_gfx950():
            raise ValueError(error + "ROCm gfx950.")
        parallel = vllm_config.parallel_config
        moe_parallel = self.experts.routed_experts.moe_config.moe_parallel_config
        if (
            get_node_count() != 1
            or not moe_parallel.use_ep
            or moe_parallel.ep_size != 8
            or moe_parallel.dp_size != 8
            or parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or get_ep_group().ranks != get_dp_group().ranks
        ):
            raise ValueError(error + "single-node TP1/DP8/EP8.")
        if (
            self.is_sequence_parallel
            or parallel.enable_eplb
            or parallel.use_ubatching
            or parallel.enable_fault_tolerance
            or parallel.expert_placement_strategy != "linear"
            or parallel.all2all_backend != "allgather_reducescatter"
        ):
            raise ValueError(
                error + "linear expert placement and allgather_reducescatter, "
                "with sequence parallelism, EPLB, microbatching and fault "
                "tolerance disabled."
            )
        if (
            not isinstance(vllm_config.quant_config, Mxfp4Config)
            or vllm_config.model_config.dtype != torch.bfloat16
            or (
                config.hidden_size,
                config.moe_intermediate_size,
                self.top_k,
                self.n_local_physical_experts,
            )
            != (8192, 4096, 8, 32)
        ):
            raise ValueError(
                error + "Ergo MXFP4 with BF16 inputs, H=8192, I=4096, "
                "top-k=8 and 32 experts per rank."
            )
        self._fused_ep_max_tokens = amd_kernels_fused_ep().host.MAX_TOKENS

    def _supports_experts(self, experts: FusedMoEExperts) -> bool:
        if isinstance(experts, AiterMxfp4Experts):
            if self.tp_experts:
                raise NotImplementedError(
                    "Ergo's AITER MXFP4 experts must use expert parallelism "
                    "when serving on multiple ranks."
                )
            return True
        return super()._supports_experts(experts)

    @property
    def _expert_slot_map(self) -> torch.Tensor | None:
        # AITER's kernel consumes a mask. The norm takes rank-local slot IDs.
        return self.experts.routed_experts._expert_map

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        if not self.use_fused_ep:
            return

        routed_experts = self.experts.routed_experts
        moe_kernel = getattr(routed_experts.quant_method, "moe_kernel", None)
        experts = None if moe_kernel is None else moe_kernel.fused_experts
        if not isinstance(experts, AiterMxfp4Experts):
            raise ValueError("VLLM_ROCM_ERGO_FUSED_EP=1 requires AITER MXFP4 experts.")
        w1_scale = experts.quant_config.w1_scale
        w2_scale = experts.quant_config.w2_scale
        if w1_scale is None or w2_scale is None:
            raise ValueError("VLLM_ROCM_ERGO_FUSED_EP=1 requires AITER MXFP4 scales.")
        self._fused_ep_weights = amd_kernels_fused_ep().ExpertWeights.from_shuffled(
            routed_experts.w13_weight,
            w1_scale,
            routed_experts.w2_weight,
            w2_scale,
        )
        self._fused_ep_norm_scale = get_ep_group().all_gather(
            routed_experts.expert_output_norm_scale.detach().contiguous(), dim=0
        )
        self._fused_ep = get_fused_ep_workspace(self._fused_ep_weights)
        logger.info_once("Using amd-kernels fused expert parallelism for Ergo.")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_fused_ep:
            return super().forward(x)

        shared = self._shared_expert(x)
        router_logits, _ = self.gate(x)
        routed = torch.ops.vllm.ergo_fused_ep_moe(x, router_logits, self.prefix)
        return routed, shared

    def fused_ep_forward(
        self, hidden_states: torch.Tensor, router_logits: torch.Tensor
    ) -> torch.Tensor:
        dp_metadata = get_forward_context().dp_metadata
        assert dp_metadata is not None, "Ergo fused EP requires DP batch metadata"
        counts = dp_metadata.num_tokens_across_dp_cpu.tolist()
        # Every rank must choose the same dispatch, including when idle.
        max_tokens = max(counts)
        if max_tokens > self._fused_ep_max_tokens:
            return self.experts(
                hidden_states=hidden_states, router_logits=router_logits
            )

        router = self.experts.router
        num_tokens = hidden_states.shape[0]
        if num_tokens:
            is_padding = get_moe_padding_mask(num_tokens)
            if (
                self._ergo_flat_router_enabled
                and get_forward_context().additional_kwargs.get("ergo_decode_capture")
                and num_tokens <= MAX_ROWS
                and max_tokens <= MAX_ROWS
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.is_contiguous()
                and self.gate.weight.is_contiguous()
                and router_logits.is_contiguous()
                and getattr(router, "capture_fn", None) is None
            ):
                topk_weights, topk_ids = flat_routes_from_logits(
                    router_logits,
                    self.router_bias,
                    self.routed_scaling_factor,
                    is_padding,
                )
                logger.info_once("Using Ergo's flat router for fused EP decode graphs.")
            else:
                topk_weights, topk_ids = router.select_experts(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    topk_indices_dtype=torch.int32,
                )
                if is_padding is not None and not router.masks_padding:
                    topk_ids = topk_ids.masked_fill(is_padding.unsqueeze(1), -1)
        else:
            topk_weights = hidden_states.new_empty((0, self.top_k), dtype=torch.float32)
            topk_ids = hidden_states.new_empty((0, self.top_k), dtype=torch.int32)

        # Idle ranks still process routes dispatched by their peers.
        mean_tokens = -(-sum(counts) // len(counts))
        return self._fused_ep(
            hidden_states.contiguous(),
            None,
            self._fused_ep_weights,
            topk_weights,
            topk_ids,
            self._fused_ep_norm_scale,
            self.eps,
            rows_hint=mean_tokens,
        )
