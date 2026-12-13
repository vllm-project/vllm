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

Selected by the oracle for W4A4 MXFP4 layers on RDNA4 (`Mxfp4MoeBackend.EMULATION`).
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
    """Whether the tensors are contiguous and 16-byte aligned, as the kernels
    read them."""
    return all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in tensors)


class RDNA4Mxfp4W4A4Experts(OCP_MXQuantizationEmulationTritonExperts):
    """OCP MX emulation experts with W4A4 MXFP4 kernels (RDNA4)."""

    kept_constants = ("_w13_fold_ref", "_w2_fold_ref")

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config, quant_config)
        H = moe_config.hidden_dim
        inter = moe_config.intermediate_size_per_partition
        top_k = moe_config.experts_per_token
        w4a4 = (
            current_platform.is_rocm()
            and _worker_on_rdna4()
            and self.ocp_mx_scheme == OCP_MX_Scheme.w_mxfp4_a_mxfp4
            and moe_config.in_dtype == torch.bfloat16
            and moe_config.activation == MoEActivation.SILU
            and self.activation_config.clamp_limit is None
            and self.w1_bias is None
            and self.w2_bias is None
            and not moe_config.is_lora_enabled
        )
        # The decode kernel covers H and top_k * inter with 64-value slices, at
        # most two per lane, and sums a top-k slot's slices (a power of two of
        # them) within one wave.
        self._decode_shapes = (
            w4a4
            and H % 64 == 0
            and 0 < H <= 4096
            and inter in (64, 128, 256, 512, 1024, 2048)
            and top_k * inter <= 4096
            and moe_config.num_local_experts <= 1024
        )
        # The prefill kernels tile H by 256 and inter by 128 columns, address
        # weights, the top-k slot rows (bf16) and their MXFP4 SiLU-and-mul
        # codes with 32-bit offsets, and sum each token's top-k rows, all of
        # which must be on this rank.
        self._flydsl_moe = None
        self._prefill_limit = 0
        if (
            w4a4
            and H > 0
            and H % 256 == 0
            and inter > 0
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
                self._prefill_limit = (2**31 - 1) // (top_k * max(2 * H, inter // 2))
                logger.info_once(
                    "W4A4 MXFP4 MoE batches of more than %d tokens run FlyDSL "
                    "grouped GEMMs on the FP4 weights: the emulation, and its "
                    "dequantization on the fly, runs only the calls neither these "
                    "nor the decode kernel take.",
                    RDNA4_MXFP4_DECODE_MAX_TOKENS,
                )
        self._choose_kernels()

    def _choose_kernels(self) -> None:
        """Choose the kernels the weight scales allow. Syncs with the host:
        call it when the weights are loaded."""
        w1_scale, w2_scale = self.w1_scale_val, self.w2_scale_val
        assert w1_scale is not None and w2_scale is not None
        decode = self._decode_shapes and (
            max(int(w1_scale.max()), int(w2_scale.max())) <= RDNA4_MXFP4_MAX_W_SCALE
        )
        self.decode_max_tokens = RDNA4_MXFP4_DECODE_MAX_TOKENS if decode else 0
        self.prefill_max_tokens = 0
        self._w13_fold_ref = self._w2_fold_ref = None
        fly = self._flydsl_moe
        if fly is not None and fly.supports_w_scales(w1_scale, w2_scale):
            # Scales may come flattened per expert; the references are per row.
            cfg = self.moe_config
            E, H = cfg.num_local_experts, cfg.hidden_dim
            rows13 = 2 * cfg.intermediate_size_per_partition
            self._w13_fold_ref = fly.w_fold_ref(w1_scale.view(E, rows13, -1))
            self._w2_fold_ref = fly.w_fold_ref(w2_scale.view(E, H, -1))
            self.prefill_max_tokens = self._prefill_limit

    def refresh_constants(self, layer: torch.nn.Module) -> None:
        self._choose_kernels()
        self.keep_constants(layer)

    def keep_constants(self, layer: torch.nn.Module, prefix: str = "_experts_") -> None:
        # CUDA graphs captured after the first build replay its kernels through
        # weight reloads, which rebuild the experts: keep the first build's
        # decode choice, and refuse weights its kernels cannot take.
        name = prefix + "decode_max_tokens"
        first = getattr(layer, name, self.decode_max_tokens)
        if first and not self.decode_max_tokens:
            raise ValueError(
                "These W4A4 MXFP4 MoE weights need other kernels than the "
                "captured ones; restart vLLM to load them."
            )
        self.decode_max_tokens = first
        setattr(layer, name, first)
        name = prefix + "prefill_folds"
        folds = (
            (self._w13_fold_ref is not None, self._w2_fold_ref is not None)
            if self.prefill_max_tokens
            else None
        )
        first = getattr(layer, name, folds)
        if first is None:
            # The first build ran the emulation above the decode range, and
            # the locked workspace is sized for it.
            self.prefill_max_tokens = 0
            self._w13_fold_ref = self._w2_fold_ref = None
        elif folds is None or any(f and not g for f, g in zip(first, folds)):
            raise ValueError(
                "These W4A4 MXFP4 MoE weights need other prefill kernels than "
                f"the captured ones (W scales folded: {folds}, captured: "
                f"{first}); restart vLLM to load them."
            )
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
        fly = self._flydsl_moe
        if (
            fly is not None
            and self.prefill_max_tokens
            and M > RDNA4_MXFP4_DECODE_MAX_TOKENS
        ):
            # The prefill kernels keep their scratch in workspace2 (bf16):
            # workspace13 shares its storage with the output they write. Sized
            # for every M above the decode range, so the size grows with M.
            nbytes = fly.workspace_bytes(M, topk, K, N // 2)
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
        if prefill:
            fly = self._flydsl_moe
            assert fly is not None
            fly.mxfp4_moe(
                hidden_states,
                w1,
                self.w1_scale_val,
                w2,
                self.w2_scale_val,
                topk_weights.float().contiguous(),
                topk_ids.contiguous(),
                output,
                workspace2,
                self._w13_fold_ref,
                self._w2_fold_ref,
            )
            return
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
