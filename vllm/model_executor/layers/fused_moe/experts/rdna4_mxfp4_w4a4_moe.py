# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A4 MXFP4 MoE experts for RDNA4 (gfx1200, gfx1201).

`RDNA4Mxfp4W4A4Experts` are the OCP MX emulation experts with native kernels for
W4A4 MXFP4 layers (`w_mxfp4_a_mxfp4`): a batch of at most
`RDNA4_MXFP4_DECODE_MAX_TOKENS` tokens runs the `moe_mxfp4_decode_rdna4` HIP
kernel, a larger one the FlyDSL grouped GEMMs of `rdna4_mxfp4_w4a4_moe_flydsl`.
Both read only the routed experts' E2M1 codes and E8M0 scales, in the
checkpoint layout, instead of dequantizing them to bf16 for the Triton GEMMs.
They apply the emulation's MXFP4 quantize-dequantize to the activations and
round where the emulation rounds. Other configurations run the emulation.

Selected by the oracle for `Mxfp4MoeBackend.EMULATION` on RDNA4.
"""

from math import prod

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
    OCP_MXQuantizationEmulationTritonExperts,
)
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import (
    OCP_MX_Scheme,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_flydsl
from vllm.utils.math_utils import cdiv

logger = init_logger(__name__)

RDNA4_MXFP4_DECODE_MAX_TOKENS = 64


class RDNA4Mxfp4W4A4Experts(OCP_MXQuantizationEmulationTritonExperts):
    """OCP MX emulation experts with W4A4 MXFP4 kernels (RDNA4)."""

    kept_constants = ("_w13_fold_ref", "_w2_fold_ref")

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config, quant_config)
        H = moe_config.hidden_dim
        inter = moe_config.intermediate_size_per_partition
        top_k = moe_config.experts_per_token
        w4a4 = (
            self.ocp_mx_scheme == OCP_MX_Scheme.w_mxfp4_a_mxfp4
            and moe_config.in_dtype == torch.bfloat16
            and moe_config.activation == MoEActivation.SILU
            and self.activation_config.clamp_limit is None
            and self.w1_bias is None
            and self.w2_bias is None
            and not moe_config.is_lora_enabled
        )
        # The decode kernel covers H and top_k * inter with 64-value slices, at
        # most two per lane, and sums a top-k slot's slices within one wave.
        decode = (
            w4a4
            and H % 64 == 0
            and H <= 4096
            and inter % 64 == 0
            and top_k * inter <= 4096
            and 32 % (inter // 64) == 0
            and moe_config.num_local_experts <= 1024
        )
        self.decode_max_tokens = RDNA4_MXFP4_DECODE_MAX_TOKENS if decode else 0
        # The prefill kernels tile H by 256 and inter by 128 columns, address
        # weights and the top-k slot rows with 32-bit offsets, and sum each
        # token's top-k rows, all of which must be on this rank.
        self.prefill_max_tokens = 0
        self._w13_fold_ref = self._w2_fold_ref = None
        if (
            w4a4
            and H % 256 == 0
            and inter % 128 == 0
            and moe_config.num_local_experts * inter * H < 2**32
            and not moe_config.moe_parallel_config.use_ep
        ):
            if not has_flydsl():
                logger.warning_once(
                    "FlyDSL is not installed: W4A4 MXFP4 MoE batches of more than "
                    "%d tokens run the OCP MX emulation.",
                    RDNA4_MXFP4_DECODE_MAX_TOKENS,
                )
            else:
                from vllm.model_executor.layers.fused_moe.experts import (
                    rdna4_mxfp4_w4a4_moe_flydsl as flydsl_moe,
                )

                self._flydsl_moe = flydsl_moe
                self._w13_fold_ref = flydsl_moe.w_fold_ref(self.w1_scale_val)
                self._w2_fold_ref = flydsl_moe.w_fold_ref(self.w2_scale_val)
                self.prefill_max_tokens = (2**31 - 1) // (top_k * H * 2)
                logger.info_once(
                    "W4A4 MXFP4 MoE batches of more than %d tokens run FlyDSL "
                    "grouped GEMMs.",
                    RDNA4_MXFP4_DECODE_MAX_TOKENS,
                )

    @staticmethod
    def _supports_current_device() -> bool:
        if not current_platform.is_rocm():
            return False
        from vllm.platforms.rocm import on_rdna4

        return on_rdna4()

    @staticmethod
    def _supports_batch_invariance() -> bool:
        # apply() picks a kernel by token count.
        return False

    def _runs_prefill(self, M: int) -> bool:
        return RDNA4_MXFP4_DECODE_MAX_TOKENS < M <= self.prefill_max_tokens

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
        workspace13, workspace2, output = super().workspace_shapes(
            M,
            N,
            K,
            topk,
            global_num_experts,
            local_num_experts,
            expert_tokens_meta,
            activation,
        )
        if self.prefill_max_tokens and M > RDNA4_MXFP4_DECODE_MAX_TOKENS:
            # The prefill kernels keep their scratch in workspace2 (bf16):
            # workspace13 shares its storage with the output they write. Sized
            # for every M above the decode range, so the size grows with M.
            nbytes = self._flydsl_moe.workspace_bytes(M, topk, K, N // 2)
            workspace2 = (max(prod(workspace2), cdiv(nbytes, 2)),)
        return workspace13, workspace2, output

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
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        M = hidden_states.size(0)
        prefill = expert_map is None and self._runs_prefill(M)
        if (
            not (0 < M <= self.decode_max_tokens or prefill)
            or apply_router_weight_on_input
            # The kernels weight and sum the top-k rows themselves.
            or self.post_gemm2_hook is not None
        ):
            return super().apply(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            )
        if prefill:
            self._flydsl_moe.mxfp4_moe(
                hidden_states,
                w1,
                self.w1_scale_val,
                w2,
                self.w2_scale_val,
                topk_weights.float().contiguous(),
                topk_ids,
                output,
                workspace2,
                self._w13_fold_ref,
                self._w2_fold_ref,
            )
            return
        # workspace2 holds the fp32 SiLU-and-mul output: at least
        # M * topk * max(N, K) bf16 values with N = 2 * inter. The kernel maps
        # topk_ids through expert_map and skips slots of other ranks' experts.
        torch.ops._rocm_C.moe_mxfp4_decode_rdna4(
            output,
            hidden_states,
            topk_ids.contiguous(),
            topk_weights.float().contiguous(),
            expert_map,
            workspace2,
            w1,
            self.w1_scale_val,
            w2,
            self.w2_scale_val,
        )
