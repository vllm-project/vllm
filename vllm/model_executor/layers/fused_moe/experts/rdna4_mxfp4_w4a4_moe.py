# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A4 MXFP4 MoE experts for RDNA4 (gfx1200, gfx1201).

`RDNA4Mxfp4W4A4Experts` are the OCP MX emulation experts with a decode path: on
W4A4 MXFP4 layers (`w_mxfp4_a_mxfp4`) a batch of at most
`RDNA4_MXFP4_DECODE_MAX_TOKENS` tokens runs the `moe_mxfp4_decode_rdna4` HIP
kernel, which reads only the routed experts' E2M1 codes and E8M0 scales, in
the checkpoint layout, instead of dequantizing them to bf16 for the Triton
GEMMs. The kernel applies the emulation's MXFP4 quantize-dequantize to the
activations and rounds where the emulation rounds. Larger batches and other
configurations run the emulation.

Selected by the oracle for W4A4 MXFP4 layers on RDNA4 (`Mxfp4MoeBackend.EMULATION`).
"""

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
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

RDNA4_MXFP4_DECODE_MAX_TOKENS = 64
# Largest E8M0 weight scale the kernel takes. From 253 on, the emulation's
# bf16 weights (up to 6 x scale) overflow to infinity, which the kernel, as it
# scales exact dot products, does not reproduce.
RDNA4_MXFP4_MAX_W_SCALE = 252


def _worker_on_rdna4() -> bool:
    """Whether this worker's GPU is RDNA4. The oracle reads the platform's
    architecture, which is the first GPU's, and a worker may run on another."""
    props = torch.cuda.get_device_properties(torch.accelerator.current_device_index())
    return props.gcnArchName.split(":")[0] in ("gfx1200", "gfx1201")


def _kernel_layout(*tensors: torch.Tensor) -> bool:
    """Whether the tensors are contiguous and 16-byte aligned, as the kernel
    reads them."""
    return all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in tensors)


class RDNA4Mxfp4W4A4Experts(OCP_MXQuantizationEmulationTritonExperts):
    """OCP MX emulation experts with a W4A4 MXFP4 decode kernel (RDNA4)."""

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config, quant_config)
        H = moe_config.hidden_dim
        inter = moe_config.intermediate_size_per_partition
        w1_scale, w2_scale = self.w1_scale_val, self.w2_scale_val
        # The kernel covers H and top_k * inter with 64-value slices, at most
        # two per lane, and sums a top-k slot's slices (a power of two of them)
        # within one wave.
        supported = (
            current_platform.is_rocm()
            and _worker_on_rdna4()
            and self.ocp_mx_scheme == OCP_MX_Scheme.w_mxfp4_a_mxfp4
            and moe_config.in_dtype == torch.bfloat16
            and moe_config.activation == MoEActivation.SILU
            and self.activation_config.clamp_limit is None
            and self.w1_bias is None
            and self.w2_bias is None
            and not moe_config.is_lora_enabled
            and H % 64 == 0
            and 0 < H <= 4096
            and inter in (64, 128, 256, 512, 1024, 2048)
            and moe_config.experts_per_token * inter <= 4096
            and moe_config.num_local_experts <= 1024
            and w1_scale is not None
            and w2_scale is not None
            # Syncs with the host, once, when the layer's weights are loaded.
            and max(int(w1_scale.max()), int(w2_scale.max())) <= RDNA4_MXFP4_MAX_W_SCALE
        )
        self.decode_max_tokens = RDNA4_MXFP4_DECODE_MAX_TOKENS if supported else 0

    def keep_constants(self, layer: torch.nn.Module, prefix: str = "_experts_") -> None:
        # CUDA graphs captured after the first build replay its kernel through
        # weight reloads, which rebuild the experts: keep the first build's
        # choice, and refuse weights the kernel cannot take.
        name = prefix + "decode_max_tokens"
        first = getattr(layer, name, self.decode_max_tokens)
        if first and not self.decode_max_tokens:
            raise ValueError(
                "These W4A4 MXFP4 MoE weights need other kernels than the "
                "captured ones; restart vLLM to load them."
            )
        self.decode_max_tokens = first
        setattr(layer, name, first)
        super().keep_constants(layer, prefix)

    @staticmethod
    def _supports_current_device() -> bool:
        if not current_platform.is_rocm():
            return False
        from vllm.platforms.rocm import on_rdna4

        return on_rdna4()

    @staticmethod
    def _supports_batch_invariance() -> bool:
        # apply() picks this kernel or the emulation by token count.
        return False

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
        if (
            not 0 < hidden_states.size(0) <= self.decode_max_tokens
            or apply_router_weight_on_input
            # The kernel weights and sums the top-k rows itself.
            or self.post_gemm2_hook is not None
            or not _kernel_layout(
                output,
                hidden_states,
                w1,
                w2,
                workspace2,
                self.w1_scale_val,
                self.w2_scale_val,
            )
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
        w1_scale, w2_scale = self.w1_scale_val, self.w2_scale_val
        assert w1_scale is not None and w2_scale is not None
        # workspace2 holds the fp32 SiLU-and-mul output: at least
        # M * topk * max(N, K) bf16 values with N = 2 * inter. The kernel maps
        # topk_ids through expert_map and skips slots of other ranks' experts.
        torch.ops._rocm_C.moe_mxfp4_decode_rdna4(
            output,
            hidden_states,
            topk_ids.contiguous(),
            topk_weights.float().contiguous(),
            None if expert_map is None else expert_map.contiguous(),
            workspace2,
            w1,
            # Scales flattened per expert, as the emulation also reads them.
            w1_scale.view(*w1.shape[:2], -1),
            w2,
            w2_scale.view(*w2.shape[:2], -1),
        )
