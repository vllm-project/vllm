# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 x MXFP8 experts on FlashInfer CuTe-DSL."""

import inspect
from typing import TYPE_CHECKING

import torch
from packaging.version import Version

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_tactics import (
    pick_tactic,
    select_tactics,
    sm_count_kwargs,
    tactics_file_name,
    warm_up_cute_moe,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    activation_to_flashinfer_int,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_cutedsl_moe_nvfp4
from vllm.utils.import_utils import resolve_obj_by_qualname

if TYPE_CHECKING:
    from collections.abc import Callable

logger = init_logger(__name__)


def swap_ab_pdl_is_safe(flashinfer_version: str) -> bool:
    """Whether the swap-AB CuTe-DSL MoE may launch with PDL. FlashInfer < 0.7.7
    lacks the memory clobber on its PDL waits, so a load can be hoisted above
    the wait and read the previous kernel's output early."""
    return Version(flashinfer_version) >= Version("0.7.7")


def _flashinfer_version() -> str:
    from flashinfer.version import __version__

    return __version__


def _mma_scales(scales: torch.Tensor) -> torch.Tensor:
    """Block scales (E, N, K/32) as (32, 4, N/128, 4, K/128, E) over contiguous
    per-expert 128x4 tiles, the layout CuTe-DSL reads."""
    experts, rows, blocks = scales.shape
    tiles = scales.reshape(experts, rows // 128, 4, 32, blocks // 4, 4)
    return tiles.permute(0, 1, 4, 3, 2, 5).contiguous().permute(3, 4, 1, 5, 2, 0)


class FlashInferCuteDSLMxfp4Experts(mk.FusedMoEExpertsModular):
    """Non-gated experts with the tanh-clamped squared ReLU. The kernel owns the
    activation and the top-k reduction."""

    def __init__(
        self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig
    ) -> None:
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        self._run_moe: Callable[..., torch.Tensor] | None = None
        self._supports_sm_count = False
        self._aux_stream: torch.cuda.Stream | None = None
        self._use_unfused_finalize = False
        self._tactics: dict[int, tuple] | None = None
        self.clamped_relu2_limit: torch.Tensor | None = None
        self.alpha: torch.Tensor | None = None

    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        return (
            w13_weight.data,
            w2_weight.data,
            _mma_scales(w13_weight_scale.data),
            _mma_scales(w2_weight_scale.data),
            w13_bias,
            w2_bias,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self._run_moe is not None:
            return
        assert self.moe_config.hidden_dim == self.moe_config.hidden_dim_unpadded, (
            "CuTe MXFP4 experts require an unpadded hidden dimension: "
            f"hidden_dim={self.moe_config.hidden_dim}, "
            f"hidden_dim_unpadded={self.moe_config.hidden_dim_unpadded}"
        )
        # CuTe's scalar offset requires equal, contiguous expert partitions.
        ep_size = self.moe_config.moe_parallel_config.ep_size
        if self.moe_config.num_experts % ep_size != 0:
            raise ValueError(
                "CuTe MXFP4 experts require evenly divided expert placement: "
                f"num_experts={self.moe_config.num_experts}, {ep_size=}"
            )
        if layer.expert_placement_strategy != "linear":
            raise ValueError(
                "CuTe MXFP4 experts require linear expert placement, "
                f"got {layer.expert_placement_strategy!r}"
            )
        limit = self.moe_config.activation_clamped_relu2_limit
        assert limit is not None and limit > 0, (
            "CuTe MXFP4 experts need a positive ClampedRelu2 limit"
        )
        weight = layer.w13_weight
        assert isinstance(weight, torch.Tensor), (
            "CuTe MXFP4 experts require packed weights"
        )
        down_weight = layer.w2_weight
        assert isinstance(down_weight, torch.Tensor), (
            "CuTe MXFP4 experts require packed GEMM2 weights, "
            f"got {type(down_weight).__name__}"
        )
        self.clamped_relu2_limit = torch.tensor(
            [limit], dtype=torch.float32, device=weight.device
        )
        self.alpha = torch.ones(
            self.moe_config.num_local_experts,
            dtype=torch.float32,
            device=weight.device,
        )
        self._run_moe = resolve_obj_by_qualname(
            "flashinfer.fused_moe.cute_dsl_fused_moe"
        )
        self._supports_sm_count = (
            "sm_count" in inspect.signature(self._run_moe).parameters
        )
        self._enable_pdl = swap_ab_pdl_is_safe(_flashinfer_version())
        self._aux_stream = torch.cuda.Stream(device=weight.device)
        # Deterministic finalize above 1024 tokens avoids atomic contention
        # (tuned on SM103 with Mistral 5).
        self._use_unfused_finalize = (
            current_platform.is_device_capability(103)
            and self.moe_config.num_local_experts == self.moe_config.num_experts
            and self.moe_config.max_num_tokens > 1024
        )
        self._tactics = self._select_tactics()
        self._warm_up(weight, down_weight)

    def _select_tactics(self) -> dict[int, tuple] | None:
        config = self.moe_config
        shape = (
            config.num_experts,
            config.experts_per_token,
            config.hidden_dim,
            config.intermediate_size_per_partition,
        )
        tactics = select_tactics("w4a8", *shape)
        # The tables are tuned without expert parallelism.
        expert_parallel = config.num_local_experts != config.num_experts
        if tactics is not None and expert_parallel:
            tactics = {}
        if tactics == {}:
            logger.info_once(
                "CuTe-DSL W4A8 MoE runs FlashInfer's default tactic: FlashInfer "
                "autotune is off and there is no tactic table %s%s.",
                tactics_file_name("w4a8", *shape),
                " without expert parallelism" if expert_parallel else "",
            )
        return tactics

    def _warm_up(self, w1: torch.Tensor, w2: torch.Tensor) -> None:
        config = self.moe_config

        def run(num_tokens: int) -> None:
            ids = (
                torch.arange(num_tokens * config.experts_per_token, device=w1.device)
                % config.num_experts
            )
            self._run(
                torch.empty(
                    num_tokens,
                    config.hidden_dim,
                    device=w1.device,
                    dtype=torch.bfloat16,
                ),
                torch.zeros(num_tokens, config.hidden_dim, device=w1.device).to(
                    torch.float8_e4m3fn
                ),
                # UE8M0 code 127 is a unit scale.
                torch.full(
                    (num_tokens, config.hidden_dim // 32),
                    127,
                    dtype=torch.uint8,
                    device=w1.device,
                ),
                ids.to(torch.int32).view(num_tokens, config.experts_per_token),
                torch.full(
                    (num_tokens, config.experts_per_token),
                    1.0 / config.experts_per_token,
                    dtype=torch.float32,
                    device=w1.device,
                ),
                w1,
                w2,
            )

        warm_up_cute_moe(
            "w4a8",
            (
                config.num_experts,
                config.num_local_experts,
                config.experts_per_token,
                config.hidden_dim,
                config.intermediate_size_per_partition,
                config.moe_parallel_config.ep_rank,
            ),
            run,
            config.max_num_tokens,
            self._tactics,
            boundaries=(1024,) if self._use_unfused_finalize else (),
            clc_off_max_tokens=128,
            supports_sm_count=self._supports_sm_count,
        )

    def _run(
        self,
        output: torch.Tensor,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        ids: torch.Tensor,
        routing_weights: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
    ) -> None:
        assert self._run_moe is not None and self._aux_stream is not None, (
            "CuTe W4A8 requires initialized kernel and stream resources"
        )
        self._run_moe(
            x,
            x_sf,
            ids,
            routing_weights,
            w1,
            self.w1_scale,
            self.alpha,
            None,
            w2,
            self.w2_scale,
            self.alpha,
            num_experts=self.moe_config.num_experts,
            top_k=self.moe_config.experts_per_token,
            num_local_experts=self.moe_config.num_local_experts,
            local_expert_offset=(
                self.moe_config.moe_parallel_config.ep_rank
                * self.moe_config.num_local_experts
            ),
            output_dtype=torch.bfloat16,
            # Deterministic finalize avoids atomic contention in larger batches.
            use_fused_finalize=(not self._use_unfused_finalize or x.shape[0] <= 1024),
            moe_output=output,
            aux_stream=self._aux_stream,
            activation_type=activation_to_flashinfer_int(
                MoEActivation.CLAMPED_RELU2_NO_MUL
            ),
            quant_mode="w4a8",
            clamped_relu2_limit=self.clamped_relu2_limit,
            swap_ab=True,
            tactic=pick_tactic(self._tactics, x.shape[0]),
            enable_pdl=self._enable_pdl,
            **(sm_count_kwargs() if self._supports_sm_count else {}),
        )

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return (
            current_platform.is_cuda()
            and (
                current_platform.is_device_capability(100)
                or current_platform.is_device_capability(103)
            )
            and has_flashinfer_cutedsl_moe_nvfp4()
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp4Static, kMxfp8Dynamic)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.CLAMPED_RELU2_NO_MUL

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not moe_parallel_config.enable_eplb

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return (0,), (0,), (M, K)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor | None,
        workspace2: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool | None,
    ) -> None:
        assert hidden_states.shape[0] > 0, (
            "CuTe MXFP4 experts got an empty batch; "
            "the modular kernel should return early for M == 0"
        )
        assert self._run_moe is not None and self.alpha is not None, (
            "CuTe MXFP4 experts must be initialized before graph capture"
        )
        assert activation == MoEActivation.CLAMPED_RELU2_NO_MUL, (
            "CuTe MXFP4 experts only implement non-gated ClampedRelu2"
        )
        assert not apply_router_weight_on_input, (
            "CuTe MXFP4 experts apply routing weights after GEMM2"
        )
        assert hidden_states.dtype == torch.float8_e4m3fn, (
            "CuTe MXFP4 experts require MXFP8-quantized inputs"
        )
        assert a1q_scale is not None, "MXFP8 input block scales are required"
        assert isinstance(self.w1_scale, torch.Tensor), "Missing GEMM1 MXFP4 scales"
        assert isinstance(self.w2_scale, torch.Tensor), "Missing GEMM2 MXFP4 scales"
        self._run(
            output,
            hidden_states,
            a1q_scale.view(torch.uint8).reshape(hidden_states.shape[0], -1),
            topk_ids.to(torch.int32),
            topk_weights.float(),
            w1,
            w2,
        )
