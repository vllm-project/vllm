# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA sparse MoE block: MegaMoE or FusedMoE experts, low-row CuTe (SM100) or
Triton (SM90) experts, FP8 inputs, HIP FP8 experts on gfx950."""

from typing import Any

import torch
from torch import nn
from transformers.models.zaya.configuration_zaya import ZayaConfig

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used
from vllm.utils.torch_utils import direct_register_custom_op

from .megamoe import ZayaMegaMoE, _moe_config_with_backend
from .router import ZayaRouter
from .routing import _precomputed_routing
from .small_batch_moe import SmallBatchExperts
from .trtllm_moe import ZayaTrtllmMxFp8MoE


class ZayaLowRowMoE(nn.Module):
    """Calls of at most `max_rows` rows as one persistent CuTe launch on SM100
    (`specialized_decode.cutedsl.lowrow_moe`), on the block's FusedMoE weights in
    place: its E4M3 experts and power-of-two 128x128 block scales, plus derived
    E8M0 scale pages (6.3 MB per layer). The input is the post-attention norm's
    FP8 rows. Larger calls take the block's own path (`ZayaSparseMoeBlock.routed`).

    It is faster than the grouped FusedMoE at 24 rows (a single-forward
    decode step of one request) and slower from 48. The hidden
    activation is quantized per 32 columns (MXFP8) where the FusedMoE quantizes
    per 128, so the expert numerics depend on the batch size, as with MegaMoE.
    One rank only.
    On SM90 the calls of at most `SmallBatchExperts.MAX_ROWS` rows run the
    Triton GEMVs and per-expert tiles of `small_batch_moe.py` instead.
    `additional_config={"zaya_lowrow_moe_rows": N}` sets `max_rows` (default 24,
    at most 32; on SM90 1280 for both; 0 turns it off).
    """

    DEFAULT_MAX_ROWS = 24
    MAX_ROWS = 32  # lowrow_moe.MAX_ROWS (that module needs the CuTe DSL)

    def __init__(self, block: "ZayaSparseMoeBlock", max_rows: int, prefix: str):
        super().__init__()
        # A tuple keeps the block out of this module's children
        self._block = (block,)
        self.max_rows = max_rows
        self.kernel: object = None  # built at the first call, after weight loading
        self.layer_name = f"{prefix}.lowrow"
        static = get_current_vllm_config().compilation_config.static_forward_context
        if self.layer_name in static:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static[self.layer_name] = self

    @classmethod
    def rows_for(cls, config: ZayaConfig, vllm_config: VllmConfig) -> int:
        """`max_rows` if this configuration can run the kernel, else 0."""
        import importlib.util

        from vllm import envs
        from vllm.distributed import (
            get_ep_group,
            get_tensor_model_parallel_world_size,
        )

        sm90 = current_platform.is_cuda() and current_platform.is_device_capability(90)
        max_rows = SmallBatchExperts.MAX_ROWS if sm90 else cls.MAX_ROWS
        extra = vllm_config.additional_config
        rows = max_rows if sm90 else cls.DEFAULT_MAX_ROWS
        if isinstance(extra, dict) and "zaya_lowrow_moe_rows" in extra:
            rows = int(extra["zaya_lowrow_moe_rows"])
        if rows > max_rows:
            raise ValueError(f"zaya_lowrow_moe_rows is at most {max_rows}")
        backend = vllm_config.kernel_config.moe_backend
        supported = (
            rows > 0
            and (
                (sm90 and backend == "deep_gemm")
                or (
                    current_platform.is_cuda()
                    and current_platform.is_device_capability_family(100)
                    and backend in ("deep_gemm", "deep_gemm_mega_moe")
                    and is_deep_gemm_e8m0_used()  # power-of-two input scales
                    and importlib.util.find_spec("cutlass") is not None
                )
            )
            and vllm_config.model_config.dtype == torch.bfloat16  # BF16 output
            and (config.num_experts, config.num_experts_per_tok) == (16, 1)
            and config.hidden_size == config.moe_intermediate_size == 2048
            and get_tensor_model_parallel_world_size() == 1
            and get_ep_group().world_size == 1
            and not envs.VLLM_BATCH_INVARIANT
        )
        return rows if supported else 0

    def forward(
        self,
        hidden_states: torch.Tensor,
        routing: torch.Tensor,
        hidden_states_q: torch.Tensor | None,
        hidden_states_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        # An opaque op, so that the row test runs per batch rather than once
        # per compiled range
        return torch.ops.vllm.zaya_lowrow_moe(
            hidden_states,
            routing,
            self.layer_name,
            hidden_states_q,
            hidden_states_scale,
        )

    def _experts(self):
        """The kernel over the FusedMoE's weights, or None where they do not fit it."""
        if self.kernel is None and not torch.cuda.is_current_stream_capturing():
            if current_platform.is_device_capability(90):
                experts_cls: Any = SmallBatchExperts
            else:
                from vllm.models.zaya.nvidia.specialized_decode.cutedsl.lowrow_moe_runtime import (  # noqa: E501
                    LowRowExperts,
                )

                experts_cls = LowRowExperts
            fused = self._block[0].experts
            routed = getattr(fused, "routed_experts", fused)
            weights = [getattr(routed, f"{w}_weight", None) for w in ("w13", "w2")]
            scales = [
                getattr(routed, f"{w}_weight_scale_inv", None)
                if hasattr(routed, f"{w}_weight_scale_inv")
                else getattr(routed, f"{w}_weight_scale", None)
                for w in ("w13", "w2")
            ]
            self.kernel = False
            if None not in weights + scales and experts_cls.supports(
                weights[0], scales[0], weights[1], scales[1]
            ):
                self.kernel = experts_cls(weights[0], scales[0], weights[1], scales[1])
        return self.kernel or None

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        routing: torch.Tensor,
        hidden_states_q: torch.Tensor | None,
        hidden_states_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        if (
            hidden_states_q is not None
            and hidden_states_scale is not None
            and hidden_states.shape[0] <= self.max_rows
        ):
            experts = self._experts()
            quantized = (hidden_states_q, hidden_states_scale)
            if experts is not None and experts.accepts(*quantized, routing):
                return experts(*quantized, routing)
        return self._block[0].routed(hidden_states, routing)


def _zaya_lowrow_moe(
    hidden_states: torch.Tensor,
    routing: torch.Tensor,
    layer_name: str,
    hidden_states_q: torch.Tensor | None = None,
    hidden_states_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    layer = get_forward_context().no_compile_layers[layer_name]
    return layer.dispatch(hidden_states, routing, hidden_states_q, hidden_states_scale)


def _zaya_lowrow_moe_fake(
    hidden_states: torch.Tensor,
    routing: torch.Tensor,
    layer_name: str,
    hidden_states_q: torch.Tensor | None = None,
    hidden_states_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="zaya_lowrow_moe",
    op_func=_zaya_lowrow_moe,
    fake_impl=_zaya_lowrow_moe_fake,
)


class ZayaHipMoE(nn.Module):
    """The routed experts on gfx950 (MI350X / MI355X) as HIP kernels over FP8
    copies of the block's BF16 FusedMoE weights (`amd/moe_fp8.py`: E4M3 with
    per-column scales, MXFP8 activations), built at the first call outside CUDA
    graph capture; steps of at most `amd/moe_skinny.MAX_ROWS` rows run BF16
    GEMVs over the preshuffled weights instead (`amd/moe_skinny.py`).
    `additional_config={"zaya_hip_moe": False}` turns both off."""

    def __init__(self, block: "ZayaSparseMoeBlock", prefix: str):
        super().__init__()
        # A tuple keeps the block out of this module's children
        self._block = (block,)
        self.kernel: object = None
        self.skinny: object = None
        self.layer_name = f"{prefix}.hip_moe"
        static = get_current_vllm_config().compilation_config.static_forward_context
        if self.layer_name in static:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static[self.layer_name] = self

    @staticmethod
    def enabled(
        config: ZayaConfig,
        vllm_config: VllmConfig,
        quant_config: QuantizationConfig | None,
    ) -> bool:
        from vllm.distributed import (
            get_ep_group,
            get_tensor_model_parallel_world_size,
        )

        if not current_platform.is_rocm():
            return False
        from vllm.platforms.rocm import on_gfx950

        extra = vllm_config.additional_config
        return (
            on_gfx950()
            and not (isinstance(extra, dict) and extra.get("zaya_hip_moe") is False)
            and quant_config is None
            and vllm_config.model_config.dtype == torch.bfloat16
            and (config.num_experts, config.num_experts_per_tok) == (16, 1)
            and config.hidden_size == config.moe_intermediate_size == 2048
            and not vllm_config.parallel_config.use_sequence_parallel_moe
            and get_tensor_model_parallel_world_size() == 1
            and get_ep_group().world_size == 1
        )

    def forward(self, hidden_states: torch.Tensor, routing: torch.Tensor):
        return torch.ops.vllm.zaya_hip_moe(hidden_states, routing, self.layer_name)

    def _experts(self, num_rows: int):
        """The kernels over the FusedMoE's weights for `num_rows` rows, or None
        where its weights do not fit them."""
        if self.kernel is None and not torch.cuda.is_current_stream_capturing():
            from vllm.models.zaya.amd.moe_fp8 import Fp8Experts
            from vllm.models.zaya.amd.moe_skinny import SkinnyExperts

            fused = self._block[0].experts
            routed = getattr(fused, "routed_experts", fused)
            w13 = getattr(routed, "w13_weight", None)
            w2 = getattr(routed, "w2_weight", None)
            self.kernel = self.skinny = False
            if w13 is not None and w2 is not None:
                if SkinnyExperts.supports(w13, w2):
                    self.skinny = SkinnyExperts(w13, w2)
                if Fp8Experts.supports(w13, w2):
                    self.kernel = Fp8Experts(w13, w2)
        from vllm.models.zaya.amd.moe_skinny import MAX_ROWS

        if self.skinny and num_rows <= MAX_ROWS:
            return self.skinny
        return self.kernel or None

    def defers_router_head(self, num_rows: int) -> bool:
        """Whether a step of `num_rows` rows runs the router's head inside the
        skinny experts' stage 1 instead of its own launch: the router (its
        `zaya_router_top1` op) and `dispatch` both ask this, so they agree."""
        from vllm.models.zaya.amd import router_tail
        from vllm.models.zaya.amd.moe_skinny import MAX_ROWS

        return (
            bool(self.skinny)
            and 0 < num_rows <= min(router_tail.SPLIT_ROWS, MAX_ROWS)
            and self._block[0].gate.head_layer == self.layer_name
        )

    def dispatch(
        self, hidden_states: torch.Tensor, routing: torch.Tensor
    ) -> torch.Tensor:
        num_rows = hidden_states.shape[0]
        experts = self._experts(num_rows)
        if experts is not None and self.defers_router_head(num_rows):
            from vllm.models.zaya.amd import router_tail

            mlp = self._block[0].gate.router_mlp
            head = (
                router_tail.split_partials(hidden_states.device),
                mlp.fc2.bias,
                mlp.out_proj.weight,
                self._block[0].gate.balancing_biases,
            )
            return experts(hidden_states, routing, head)
        if experts is not None:
            return experts(hidden_states, routing)
        return self._block[0].routed(hidden_states, routing)


def _zaya_hip_moe(
    hidden_states: torch.Tensor, routing: torch.Tensor, layer_name: str
) -> torch.Tensor:
    layer = get_forward_context().no_compile_layers[layer_name]
    return layer.dispatch(hidden_states, routing)


def _zaya_hip_moe_fake(
    hidden_states: torch.Tensor, routing: torch.Tensor, layer_name: str
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="zaya_hip_moe",
    op_func=_zaya_hip_moe,
    fake_impl=_zaya_hip_moe_fake,
)


class ZayaSparseMoeBlock(nn.Module):
    def __init__(
        self,
        config: ZayaConfig,
        layer_idx: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ):
        super().__init__()
        self.gate = ZayaRouter(config, layer_idx, f"{prefix}.gate")
        vllm_config = get_current_vllm_config()
        self.is_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        use_trtllm_mxfp8 = ZayaTrtllmMxFp8MoE.enabled(config, vllm_config)
        use_megamoe = (
            not use_trtllm_mxfp8
            and vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        )
        if use_megamoe and self.is_sequence_parallel:
            raise ValueError("ZAYA MegaMoE does not support sequence-parallel MoE")
        self.experts = FusedMoEFactory(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=False,
            custom_routing_function=_precomputed_routing,
            router_logits_dtype=torch.float32,
            quant_config=quant_config,
            is_sequence_parallel=self.is_sequence_parallel,
            prefix=f"{prefix}.experts",
            # Fallback below MegaMoE / TRTLLM-MXFP8 row thresholds
            moe_config_cls=_moe_config_with_backend("deep_gemm")
            if (use_megamoe or use_trtllm_mxfp8)
            else None,
        )
        if use_trtllm_mxfp8:
            self.megamoe: ZayaMegaMoE | ZayaTrtllmMxFp8MoE | None = ZayaTrtllmMxFp8MoE(
                config, vllm_config, self.experts, f"{prefix}.megamoe"
            )
        elif use_megamoe:
            self.megamoe = ZayaMegaMoE(
                config, vllm_config, self.experts, f"{prefix}.megamoe"
            )
        else:
            self.megamoe = None
        # The post-attention norm and the fused top-1 router tail (16-bit
        # router) stage MegaMoE / TRTLLM-MXFP8 inputs
        self.megamoe_layer = ""
        if self.megamoe is not None and vllm_config.model_config.dtype in (
            torch.bfloat16,
            torch.float16,
        ):
            self.megamoe.stage_inputs = True
            self.megamoe_layer = self.megamoe.layer_name
        self.gate.megamoe_layer = self.megamoe_layer
        # The low-row kernel runs FP8 128x128 block experts on the post-attention
        # norm's FP8 rows (not under SP)
        routed = getattr(self.experts, "routed_experts", None)
        block = getattr(quant_config, "weight_block_size", None) or getattr(
            getattr(routed, "quant_method", None), "weight_block_size", None
        )
        lowrow_rows = (
            0
            if self.is_sequence_parallel
            or block != [128, 128]
            or (
                isinstance(self.megamoe, ZayaTrtllmMxFp8MoE)
                and self.megamoe.min_tokens == 1
            )
            else ZayaLowRowMoE.rows_for(config, vllm_config)
        )
        # Batches of up to this many rows get FP8 rows from the norm (0: none)
        self.quantized_input_rows = lowrow_rows
        # Register a 0-row ZayaLowRowMoE stub when TRTLLM-MXFP8 handles M=1..4096
        # so reusing an existing AOT torch.compile cache never hits KeyError.
        self.lowrow = (
            ZayaLowRowMoE(self, lowrow_rows, prefix)
            if (lowrow_rows or use_trtllm_mxfp8)
            else None
        )
        self.hip_moe = (
            ZayaHipMoE(self, prefix)
            if self.megamoe is None
            and ZayaHipMoE.enabled(config, vllm_config, quant_config)
            else None
        )
        if self.hip_moe is not None:
            # Its skinny experts may run the router's head (`defers_router_head`)
            self.gate.head_layer = self.hip_moe.layer_name

    def routed(self, hidden_states: torch.Tensor, routing: torch.Tensor):
        """The experts by MegaMoE or the FusedMoE (not under SP)."""
        if self.megamoe is not None:
            return self.megamoe(hidden_states, routing)
        return self.experts(hidden_states, routing)

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_states: torch.Tensor | None,
        router_hidden: torch.Tensor | None = None,
        quantized_hidden_states: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_sequence_parallel:
            routing, router_states = self.gate(
                hidden_states, router_states, router_hidden
            )
            if self.lowrow is not None and quantized_hidden_states:
                hidden_states = self.lowrow(
                    hidden_states, routing, *quantized_hidden_states
                )
            elif self.hip_moe is not None:
                hidden_states = self.hip_moe(hidden_states, routing)
            else:
                hidden_states = self.routed(hidden_states, routing)
            return hidden_states, router_states
        assert router_hidden is None, "the router fold is off under SP"

        # Under SP, router_states stays chunked from one MoE block to the next
        num_tokens = hidden_states.shape[0]
        hidden_states = sequence_parallel_chunk(hidden_states)
        routing, router_states = self.gate(hidden_states, router_states)
        hidden_states = self.experts(hidden_states, routing)
        hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
        return hidden_states[:num_tokens], router_states
