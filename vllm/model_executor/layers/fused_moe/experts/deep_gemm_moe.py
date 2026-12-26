# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
    compute_aligned_M_and_alignment,
    deepgemm_moe_permute,
    deepgemm_unpermute_and_reduce,
    ep_gather,
    prepare_expanded_deepgemm_input,
)
from vllm.model_executor.layers.fused_moe.moe_output import permuted_moe_output
from vllm.model_executor.layers.fused_moe.sm120_quant_scatter import (
    is_tiny_scatter_layout,
    quantize_and_scatter,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
    per_token_group_quant_fp8_packed_for_deepgemm,
    silu_mul_per_token_group_quant_fp8_colmajor,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    silu_mul_quant_fp8_packed_triton as fused_silu_mul_fp8_quant_packed,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    kMxfp4Static,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    DeepGemmQuantScaleFMT,
    get_mk_alignment_for_contiguous_layout,
    is_deep_gemm_supported,
    m_grouped_fp8_fp4_gemm_nt_contiguous,
    m_grouped_fp8_gemm_nt_contiguous,
    mk_alignment_scope,
)
from vllm.utils.import_utils import has_deep_gemm

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

logger = init_logger(__name__)


def _fp8_workspace_shape(
    num_rows: int, num_columns: int, workspace_dtype: torch.dtype
) -> tuple[int, int]:
    """Size an FP8 byte buffer stored in a workspace of another dtype."""
    bytes_per_workspace_element = workspace_dtype.itemsize
    fp8_columns_per_workspace_element = (
        bytes_per_workspace_element // torch.float8_e4m3fn.itemsize
    )
    assert bytes_per_workspace_element % torch.float8_e4m3fn.itemsize == 0
    return (
        num_rows,
        -(-num_columns // fp8_columns_per_workspace_element),
    )


def _valid_deep_gemm_shape(M: int, N: int, K: int) -> bool:
    align = get_mk_alignment_for_contiguous_layout()[0]
    return align <= M and N % align == 0 and K % align == 0


def _use_deep_gemm_for_shape(M: int, N: int, K: int) -> bool:
    """N is the intermediate width after applying the activation."""
    if not _valid_deep_gemm_shape(M, N, K):
        align = get_mk_alignment_for_contiguous_layout()[0]
        logger.debug_once(
            "DeepGemm disabled due to unaligned problem size. "
            "M: %s, N: %s, K: %s. M should >= %s "
            "and N and K must be multiples of %s. "
            "This is not an error and we will fall back to triton.",
            M,
            N,
            K,
            align,
            align,
        )
        return False
    if N <= 512:
        logger.debug_once(
            "DeepGemm disabled for N <= 512. M: %s, N: %s, K: %s. "
            "This means we will fallback to triton "
            "for this specific shape for further speed up.",
            M,
            N,
            K,
        )
        return False
    return True


def _valid_deep_gemm(
    hidden_states: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> bool:
    """Check if the given problem size is supported by the DeepGemm grouped
    gemm kernel.  All of M, N, K and the quantization block_shape must be
    aligned by `dg.get_m_alignment_for_contiguous_layout()`.
    """
    if not has_deep_gemm():
        logger.debug_once("DeepGemm disabled: deep_gemm not available.")
        return False

    M = hidden_states.size(0)
    _, K, N = w2.size()
    if not _use_deep_gemm_for_shape(M, N, K):
        return False

    if w1.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
        logger.debug_once(
            "DeepGemm disabled: invalid weight dtype(s). w1.dtype: %s, w2.dtype: %s",
            w1.dtype,
            w2.dtype,
        )
        return False

    if (
        not hidden_states.is_contiguous()
        or not w1.is_contiguous()
        or not w2.is_contiguous()
    ):
        logger.debug_once(
            "DeepGemm disabled: weights or activations not contiguous. "
            "hidden_states.is_contiguous(): %s, w1.is_contiguous(): %s, "
            "w2.is_contiguous(): %s",
            hidden_states.is_contiguous(),
            w1.is_contiguous(),
            w2.is_contiguous(),
        )
        return False

    return True


class DeepGemmExperts(mk.FusedMoEExpertsModular):
    """DeepGemm-based fused MoE expert implementation."""

    @staticmethod
    def prepare_fp8_weights(
        layer: "RoutedExperts",
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            prepare_fp8_moe_layer_for_deepgemm,
        )

        assert hasattr(layer, "weight_block_size")
        return prepare_fp8_moe_layer_for_deepgemm(
            w13, w2, w13_scale, w2_scale, tuple(layer.weight_block_size)
        )

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        # MXFP8: FP8 e4m3 values + UE8M0 1x32 block scales (Blackwell). Reuses
        # the same grouped GEMM (aliased to fp8_fp4) with recipe (1, 32).
        self.mxfp8 = quant_config.block_shape == [1, 32]
        if self.mxfp8:
            assert quant_config.quant_dtype == "mxfp8"
        else:
            assert quant_config.block_shape == get_mk_alignment_for_contiguous_layout()
            assert quant_config.quant_dtype == torch.float8_e4m3fn
        assert not quant_config.per_act_token_quant
        assert not quant_config.per_out_ch_quant

        self.gemm1_clamp_limit = quant_config.gemm1_clamp_limit
        # Gated-activation params: silu == swigluoai with alpha=1, beta=0.
        # FP8 (silu) configs leave these None, reproducing plain silu.
        self.gemm1_alpha = (
            quant_config.gemm1_alpha if quant_config.gemm1_alpha is not None else 1.0
        )
        self.gemm1_beta = (
            quant_config.gemm1_beta if quant_config.gemm1_beta is not None else 0.0
        )

    @property
    def _sm100_ue8m0(self) -> bool:
        return (
            current_platform.is_device_capability_family(100)
            and DeepGemmQuantScaleFMT.from_oracle() == DeepGemmQuantScaleFMT.UE8M0
        )

    @property
    def expects_unquantized_inputs(self) -> bool:
        # Mirror the NoDPEP branch of maybe_make_prepare_finalize.
        par = self.moe_config.moe_parallel_config
        return (
            self._sm100_ue8m0
            and not self.mxfp8
            and self.block_shape == [128, 128]
            and self.moe_config.in_dtype in (torch.bfloat16, torch.float16)
            and self.a1_scale is None
            and par.dp_size == 1
            and par.pcp_size == 1
            and not par.use_all2all_kernels
            and not par.use_passthrough_all2all
        )

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    @staticmethod
    def _supports_current_device() -> bool:
        return is_deep_gemm_supported()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        if (weight_key, activation_key) == (kFp8Static128BlockSym, kFp8Dynamic128Sym):
            return True
        # MXFP8 1x32 uses the fp8_fp4 grouped GEMM with recipe (1, 32) — only
        # available on Blackwell (SM100).
        if (weight_key, activation_key) == (kMxfp8Static, kMxfp8Dynamic):
            return current_platform.is_device_capability_family(100)
        return False

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        # silu/swigluoai go through the fused alpha/beta kernel; swiglustep
        # uses the unfused activation path. The fused kernel reads packed w13
        # (gate = first half, up = second half), so it implements the
        # *uninterleaved* SwiGLU-OAI variant.
        return activation in [
            MoEActivation.SILU,
            MoEActivation.SWIGLUSTEP,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            MoEActivation.RELU2_NO_MUL,
        ]

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def _grouped_input_alignment(
        self, metadata: mk.ExpertTokensMetadata | None
    ) -> int | None:
        if self.mxfp8 or metadata is None or self.post_gemm2_hook is not None:
            return None
        alignment = metadata.expert_input_alignment
        if alignment is None or alignment % get_mk_alignment_for_contiguous_layout()[0]:
            return None
        return alignment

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
        assert self.block_shape is not None
        # Use the contiguous-layout M alignment (matches apply()); block_shape[0]
        # is the quant block (1 for MXFP8) and would under-size the workspace.
        block_m = get_mk_alignment_for_contiguous_layout()[0]
        align_used = self._grouped_input_alignment(expert_tokens_meta)
        if align_used is not None:
            M_sum = M
        else:
            M_sum, align_used = compute_aligned_M_and_alignment(
                M, topk, local_num_experts, block_m, expert_tokens_meta
            )
        assert M_sum % align_used == 0

        activation_out_dim = self.adjust_N_for_activation(N, activation)
        # workspace1 is allocated in the activation dtype by the workspace
        # manager, but is only ever viewed and used as FP8 in apply(). Size it
        # by bytes instead of reserving one BF16/FP16 element per FP8 element.
        workspace1 = _fp8_workspace_shape(
            M_sum,
            max(activation_out_dim, K),
            self.workspace_dtype(self.moe_config.in_dtype),
        )
        workspace2 = (M_sum, max(N, K))
        output = (M, K)
        return (workspace1, workspace2, output)

    def _act_mul_quant(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        activation: MoEActivation,
        expert_ends: torch.Tensor | None = None,
        expert_alignment: int = 0,
        expert_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.block_shape is not None
        block_k = self.block_shape[1]
        scale_fmt = DeepGemmQuantScaleFMT.from_oracle()

        M_sum, N = input.size()
        activation_out_dim = self.adjust_N_for_activation(N, activation)

        # silu and swigluoai are both expressible by the fused gated kernel via
        # (alpha, beta): silu uses alpha=1, beta=0; swigluoai uses config values.
        # The fused kernel reads packed w13, hence SWIGLUOAI_UNINTERLEAVE.
        fused_gated = activation in (
            MoEActivation.SILU,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        )
        fused_relu2 = activation == MoEActivation.RELU2_NO_MUL

        if expert_ids is not None and (
            scale_fmt != DeepGemmQuantScaleFMT.UE8M0 or not (fused_gated or fused_relu2)
        ):
            input.masked_fill_((expert_ids < 0)[:, None], 0)

        # 1. DeepGemm UE8M0: fused gate+mul+clamp+quant+pack
        if scale_fmt == DeepGemmQuantScaleFMT.UE8M0:
            if fused_gated:
                return fused_silu_mul_fp8_quant_packed(
                    input=input,
                    output_q=output,
                    group_size=block_k,
                    clamp_limit=self.gemm1_clamp_limit,
                    alpha=self.gemm1_alpha,
                    beta=self.gemm1_beta,
                    expert_ends=expert_ends,
                    expert_alignment=expert_alignment,
                    expert_ids=expert_ids,
                )
            if fused_relu2:
                return fused_silu_mul_fp8_quant_packed(
                    input=input,
                    output_q=output,
                    group_size=block_k,
                    expert_ends=expert_ends,
                    expert_alignment=expert_alignment,
                    expert_ids=expert_ids,
                    relu2=True,
                )
            act_out = torch.empty(
                (M_sum, activation_out_dim), dtype=input.dtype, device=input.device
            )
            self.activation(activation, act_out, input)
            a2q, a2q_scale = per_token_group_quant_fp8_packed_for_deepgemm(
                act_out,
                block_k,
                out_q=output,
            )
            return a2q, a2q_scale

        # 2. Hopper / non‑E8M0: prefer the fused gate+mul+quant kernel
        if fused_gated:
            use_ue8m0 = scale_fmt == DeepGemmQuantScaleFMT.FLOAT32_CEIL_UE8M0
            return silu_mul_per_token_group_quant_fp8_colmajor(
                input=input,
                output=output,
                use_ue8m0=use_ue8m0,
                clamp_limit=self.gemm1_clamp_limit,
                group_size=block_k,
                alpha=self.gemm1_alpha,
                beta=self.gemm1_beta,
                expert_ends=expert_ends,
                expert_alignment=expert_alignment,
            )

        # 3. fallback path for non-SiLU activations in non‑UE8M0 cases.
        act_out = torch.empty(
            (M_sum, activation_out_dim), dtype=input.dtype, device=input.device
        )
        self.activation(activation, act_out, input)
        return per_token_group_quant_fp8(
            act_out, block_k, column_major_scales=True, out_q=output
        )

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
        assert a2_scale is None
        assert self.block_shape is not None
        assert self.w1_scale is not None
        assert self.w2_scale is not None

        a1q = hidden_states
        _, N, K = w1.size()

        local_num_experts = w1.size(0)
        if global_num_experts == -1:
            global_num_experts = local_num_experts

        assert w2.size(1) == K

        # Both GEMMs and quantization must agree on the live expert ranges.
        # The prefix-sum layout needs the activation quant to skip padding,
        # which the fused SM100 UE8M0 kernels do; MXFP8 is only tested there
        # with ReLU².
        sm100_ue8m0 = self._sm100_ue8m0
        gated = activation in (
            MoEActivation.SILU,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
        )
        if activation == MoEActivation.RELU2_NO_MUL:
            use_psum_layout = sm100_ue8m0
        else:
            use_psum_layout = (
                not self.mxfp8
                and gated
                and (current_platform.is_device_capability_family(90) or sm100_ue8m0)
            )
        align_used = self._grouped_input_alignment(expert_tokens_meta)
        grouped_input = align_used is not None
        inv_perm = None
        expert_ids = None
        if grouped_input:
            assert a1q_scale is not None
            assert align_used is not None
            assert topk_ids.size(1) == 1
            assert expert_tokens_meta is not None
            assert expert_tokens_meta.expert_num_tokens is not None
            M_sum = a1q.size(0)
            a1q_scale, expert_ids, expert_ends = prepare_expanded_deepgemm_input(
                topk_ids,
                a1q_scale,
                expert_tokens_meta.expert_num_tokens,
                expert_map,
                align_used,
            )
            grouped_layout = expert_ends if use_psum_layout else expert_ids
        else:
            M_sum, _ = compute_aligned_M_and_alignment(
                M=topk_ids.size(0),
                num_topk=topk_ids.size(1),
                local_num_experts=local_num_experts,
                alignment=get_mk_alignment_for_contiguous_layout()[0],
                expert_tokens_meta=expert_tokens_meta,
            )
            a1q_perm = _resize_cache(
                workspace13.view(dtype=torch.float8_e4m3fn), (M_sum, K)
            )
            if a1q_scale is None and not a1q.is_contiguous():
                # Strided inputs use the Triton quantizer, with a different epsilon.
                a1q, a1q_scale = per_token_group_quant_fp8(a1q, 128)
            a1q, a1q_scale, grouped_layout, inv_perm, align_used = deepgemm_moe_permute(
                aq=a1q,
                aq_scale=a1q_scale,
                topk_ids=topk_ids,
                local_num_experts=local_num_experts,
                expert_map=expert_map,
                expert_tokens_meta=expert_tokens_meta,
                aq_out=a1q_perm,
                # MXFP8 uses a 32-element activation-scale group (block_shape[1]);
                # FP8-block keeps the default (128) alignment.
                block_size=self.block_shape[1] if self.mxfp8 else None,
                use_psum_layout=use_psum_layout,
                pack_fp32_ue8m0=sm100_ue8m0
                and not self.mxfp8
                and self.block_shape == [128, 128]
                and (a1q_scale is None or a1q_scale.dtype == torch.float32),
            )
        assert a1q.size(0) == M_sum

        # MXFP8 (1x32) drives the fp8_fp4-aliased grouped GEMM with recipe
        # (1, 32); the FP8 block path keeps the default (128) recipe.
        gemm_kwargs: dict = (
            {"recipe_a": (1, self.block_shape[1]), "recipe_b": (1, self.block_shape[1])}
            if self.mxfp8
            else {}
        )

        if use_psum_layout:
            gemm_kwargs["use_psum_layout"] = True

        # Cap DG's BLOCK_M heuristic at the workspace's per-expert alignment;
        # otherwise the scheduler can pick the wrong expert id from m_indices
        # under cudagraph replay.
        assert align_used is not None
        with mk_alignment_scope(align_used):
            mm1_out = _resize_cache(workspace2, (M_sum, N))
            m_grouped_fp8_gemm_nt_contiguous(
                (a1q, a1q_scale),
                (w1, self.w1_scale),
                mm1_out,
                grouped_layout,
                **gemm_kwargs,
            )

            activation_out_dim = self.adjust_N_for_activation(N, activation)
            quant_out = _resize_cache(
                workspace13.view(dtype=torch.float8_e4m3fn), (M_sum, activation_out_dim)
            )
            a2q, a2q_scale = self._act_mul_quant(
                input=mm1_out.view(-1, N),
                output=quant_out,
                activation=activation,
                expert_ids=expert_ids
                if grouped_input and not use_psum_layout
                else None,
                expert_ends=grouped_layout if use_psum_layout else None,
                expert_alignment=align_used if use_psum_layout else 0,
            )

            mm2_out = _resize_cache(workspace2, (M_sum, K))
            m_grouped_fp8_gemm_nt_contiguous(
                (a2q, a2q_scale),
                (w2, self.w2_scale),
                mm2_out,
                grouped_layout,
                **gemm_kwargs,
            )

        if self._uses_post_gemm2_hook(topk_ids.size(0)):
            assert inv_perm is not None
            if apply_router_weight_on_input:
                raise NotImplementedError(
                    "post_gemm2_hook needs unweighted GEMM2 rows; it does not "
                    "support router weights on the input."
                )
            # ep_scatter leaves the slots of remote and padding routes unset.
            self._run_post_gemm2_hook(
                permuted_moe_output(
                    mm2_out, topk_weights, topk_ids, expert_map, inv_perm
                ),
                output,
            )
            return

        if apply_router_weight_on_input:
            topk_weights = torch.ones_like(topk_weights)

        if grouped_input:
            assert expert_ids is not None
            ep_gather(
                input_tensor=mm2_out,
                recv_topk_ids=expert_ids[:, None],
                recv_topk_weight=topk_weights,
                input_index=None,
                expert_map=None,
                output_tensor=output,
            )
        else:
            assert inv_perm is not None
            deepgemm_unpermute_and_reduce(
                a=mm2_out,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                inv_perm=inv_perm,
                expert_map=expert_map,
                output=output,
            )


def pack_deepgemm_mxfp4_scales(
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        deepgemm_post_process_weight_scale_block,
    )

    num_experts = w13_weight.shape[0]
    intermediate_size_2 = w13_weight.shape[1]  # = intermediate*2
    hidden_size = w13_weight.shape[2] * 2  # weight is FP4-packed
    intermediate_size = w2_weight.shape[2] * 2  # weight is FP4-packed
    block_shape = (1, 32)  # MXFP4 block (per-row, K=32)

    return (
        deepgemm_post_process_weight_scale_block(
            ws=w13_weight_scale.data,
            mn=intermediate_size_2,
            k=hidden_size,
            quant_block_shape=block_shape,
            num_groups=num_experts,
        ),
        deepgemm_post_process_weight_scale_block(
            ws=w2_weight_scale.data,
            mn=hidden_size,
            k=intermediate_size,
            quant_block_shape=block_shape,
            num_groups=num_experts,
        ),
    )


_SM120_FUSED_INPUT_SHAPES = {(4096, 256), (5120, 384), (7168, 384)}


class DeepGemmFP4Experts(mk.FusedMoEExpertsModular):
    """DeepGemm-based fused MoE expert implementation for FP4 weights.

    Uses m_grouped_fp8_fp4_gemm_nt_contiguous with FP8 activations and
    MXFP4 (FP4 E2M1 packed as uint8) weights. Requires Blackwell-family
    GPUs (SM100 datacenter or SM120 consumer).
    """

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
        w13_weight_scale, w2_weight_scale = pack_deepgemm_mxfp4_scales(
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
        )

        return (
            w13_weight.data,
            w2_weight.data,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    # FP8 activation block size (hardcoded since mxfp4_w4a8 quant config
    # does not set a block_shape on the activation descriptor).
    _ACT_BLOCK_K = 128
    # FP4 weight block size
    _WEIGHT_BLOCK_K = 32

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        assert quant_config.weight_quant_dtype == "mxfp4"
        assert not quant_config.per_act_token_quant
        assert not quant_config.per_out_ch_quant

        self.gemm1_clamp_limit = quant_config.gemm1_clamp_limit

    @property
    def _supports_sm120_fused_input_quant(self) -> bool:
        cfg = self.moe_config
        return (
            current_platform.is_device_capability_family(120)
            and cfg.tp_size
            == cfg.dp_size
            == cfg.ep_size
            == cfg.pcp_size
            == cfg.sp_size
            == 1
            and cfg.in_dtype == torch.bfloat16
            and cfg.activation == MoEActivation.SILU
            and cfg.num_local_experts == cfg.num_experts
            and (cfg.hidden_dim, cfg.num_experts) in _SM120_FUSED_INPUT_SHAPES
            and cfg.experts_per_token == 6
            and DeepGemmQuantScaleFMT.from_oracle() == DeepGemmQuantScaleFMT.UE8M0
        )

    def should_defer_input_quant(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> bool:
        m = hidden_states.size(0)
        if not (
            0 < m <= 16
            and expert_map is None
            and self._supports_sm120_fused_input_quant
            and hidden_states.shape == (m, self.moe_config.hidden_dim)
            and hidden_states.dtype == torch.bfloat16
            and topk_ids.shape == (m, 6)
            and hidden_states.is_contiguous()
            and topk_ids.is_contiguous()
        ):
            return False
        capacity, alignment = compute_aligned_M_and_alignment(
            m,
            6,
            self.moe_config.num_local_experts,
            get_mk_alignment_for_contiguous_layout()[0],
            None,
        )
        return is_tiny_scatter_layout(m, topk_ids.numel(), capacity, alignment)

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.PaddedStandard

    @staticmethod
    def _supports_current_device() -> bool:
        from vllm.platforms import current_platform

        return is_deep_gemm_supported() and (
            current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability_family(120)
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (kMxfp4Static, kFp8Dynamic128Sym),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        # SILU has fused gate+mul+quant kernels; SWIGLUSTEP/SITU take the
        # general path (activation applied via self.activation, which forwards
        # the situ betas, then FP8 requant).
        return activation in [
            MoEActivation.SILU,
            MoEActivation.SWIGLUSTEP,
            MoEActivation.SITU,
        ]

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def _grouped_input_alignment(
        self, metadata: mk.ExpertTokensMetadata | None
    ) -> int | None:
        if (
            metadata is None
            or not current_platform.is_device_capability_family(100)
            or DeepGemmQuantScaleFMT.from_oracle() != DeepGemmQuantScaleFMT.UE8M0
        ):
            return None
        alignment = metadata.expert_input_alignment
        if alignment is None or alignment % get_mk_alignment_for_contiguous_layout()[0]:
            return None
        return alignment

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
        block_m = get_mk_alignment_for_contiguous_layout()[0]
        align_used = self._grouped_input_alignment(expert_tokens_meta)
        if align_used is not None:
            M_sum = M
        else:
            M_sum, align_used = compute_aligned_M_and_alignment(
                M, topk, local_num_experts, block_m, expert_tokens_meta
            )
        assert M_sum % align_used == 0

        activation_out_dim = self.adjust_N_for_activation(N, activation)
        # workspace1 holds the permuted and requantized FP8 activations. The
        # workspace manager allocates it in the model activation dtype, so
        # account for the dtype sizes rather than overallocating BF16/FP16.
        workspace1 = _fp8_workspace_shape(
            M_sum,
            max(activation_out_dim, K),
            self.workspace_dtype(self.moe_config.in_dtype),
        )
        workspace2 = (M_sum, max(N, K))
        output = (M, K)
        return (workspace1, workspace2, output)

    def _act_mul_quant(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        activation: MoEActivation,
        expert_ends: torch.Tensor | None = None,
        expert_alignment: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        block_k = self._ACT_BLOCK_K
        scale_fmt = DeepGemmQuantScaleFMT.from_oracle()

        M_sum, N = input.size()
        activation_out_dim = self.adjust_N_for_activation(N, activation)

        if activation == MoEActivation.SILU:
            # Fused gate+mul+quant kernels for the common SILU case.
            if scale_fmt == DeepGemmQuantScaleFMT.UE8M0:
                return fused_silu_mul_fp8_quant_packed(
                    input=input,
                    output_q=output,
                    group_size=block_k,
                    clamp_limit=self.gemm1_clamp_limit,
                    expert_ends=expert_ends,
                    expert_alignment=expert_alignment,
                )
            use_ue8m0 = scale_fmt == DeepGemmQuantScaleFMT.FLOAT32_CEIL_UE8M0
            return silu_mul_per_token_group_quant_fp8_colmajor(
                input=input,
                output=output,
                use_ue8m0=use_ue8m0,
                clamp_limit=self.gemm1_clamp_limit,
            )

        # General gated activations (SWIGLUSTEP, SITU): apply the activation
        # (self.activation forwards the situ betas from moe_config) then
        # FP8-requant into the layout DeepGEMM expects for this scale format.
        act_out = torch.empty(
            (M_sum, activation_out_dim), dtype=input.dtype, device=input.device
        )
        self.activation(activation, act_out, input)
        if scale_fmt == DeepGemmQuantScaleFMT.UE8M0:
            return per_token_group_quant_fp8_packed_for_deepgemm(
                act_out, block_k, use_ue8m0=True, out_q=output
            )
        use_ue8m0 = scale_fmt == DeepGemmQuantScaleFMT.FLOAT32_CEIL_UE8M0
        return per_token_group_quant_fp8(
            act_out,
            block_k,
            column_major_scales=True,
            out_q=output,
            use_ue8m0=use_ue8m0,
        )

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
        assert a1q_scale is not None or self._supports_sm120_fused_input_quant
        assert a2_scale is None
        assert self.w1_scale is not None
        assert self.w2_scale is not None

        a1q = hidden_states
        _, N, _ = w1.size()
        # K comes from activations (full hidden dim), not from w1 which is
        # packed FP4 (E, N, K//2).
        K = a1q.size(1)

        local_num_experts = w1.size(0)
        if global_num_experts == -1:
            global_num_experts = local_num_experts

        use_psum_layout = current_platform.is_device_capability_family(100)
        align_used = self._grouped_input_alignment(expert_tokens_meta)
        grouped_input = align_used is not None and use_psum_layout
        inv_perm = None
        if grouped_input:
            assert align_used is not None
            assert a1q_scale is not None
            assert topk_ids.size(1) == 1
            M_sum = a1q.size(0)
            assert expert_tokens_meta is not None
            assert expert_tokens_meta.expert_num_tokens is not None
            a1q_scale, expert_ids, grouped_layout = prepare_expanded_deepgemm_input(
                topk_ids,
                a1q_scale,
                expert_tokens_meta.expert_num_tokens,
                expert_map,
                align_used,
            )
        else:
            M_sum, align_used = compute_aligned_M_and_alignment(
                M=topk_ids.size(0),
                num_topk=topk_ids.size(1),
                local_num_experts=local_num_experts,
                alignment=get_mk_alignment_for_contiguous_layout()[0],
                expert_tokens_meta=expert_tokens_meta,
            )
            a1q_perm = _resize_cache(
                workspace13.view(dtype=torch.float8_e4m3fn), (M_sum, K)
            )
            if (
                a1q_scale is None
                and expert_tokens_meta is None
                and expert_map is None
                and a1q.dtype == torch.bfloat16
                and a1q.ndim == 2
                and (K, local_num_experts) in _SM120_FUSED_INPUT_SHAPES
                and is_tiny_scatter_layout(
                    a1q.size(0), topk_ids.numel(), M_sum, align_used
                )
                and topk_ids.shape == (a1q.size(0), 6)
                and a1q.is_contiguous()
                and topk_ids.is_contiguous()
            ):
                a1q_scale, grouped_layout, inv_perm = quantize_and_scatter(
                    a1q, topk_ids, a1q_perm, local_num_experts, align_used
                )
                a1q = a1q_perm
            else:
                if a1q_scale is None:
                    a1q, a1q_scale = per_token_group_quant_fp8(
                        a1q.contiguous(),
                        self._ACT_BLOCK_K,
                        column_major_scales=self.quant_config.is_scale_transposed,
                    )
                a1q, a1q_scale, grouped_layout, inv_perm, align_used = (
                    deepgemm_moe_permute(
                        aq=a1q,
                        aq_scale=a1q_scale,
                        topk_ids=topk_ids,
                        local_num_experts=local_num_experts,
                        expert_map=expert_map,
                        expert_tokens_meta=expert_tokens_meta,
                        aq_out=a1q_perm,
                        use_psum_layout=use_psum_layout,
                    )
                )
        assert a1q.size(0) == M_sum

        # Cap DG's BLOCK_M heuristic at the workspace's per-expert alignment;
        # see DeepGemmExperts.apply for rationale.
        assert align_used is not None
        with mk_alignment_scope(align_used):
            # FC1: FP8 activations x FP4 weights
            # DeepGEMM 2.4.2 requires FP4-packed weights as int8 (kPackedFP4).
            mm1_out = _resize_cache(workspace2, (M_sum, N))
            m_grouped_fp8_fp4_gemm_nt_contiguous(
                (a1q, a1q_scale),
                (w1.view(torch.int8), self.w1_scale),
                mm1_out,
                grouped_layout,
                use_psum_layout=use_psum_layout,
                recipe_a=(1, self._ACT_BLOCK_K),
                recipe_b=(1, self._WEIGHT_BLOCK_K),
            )

            # SiLU+mul and FP8 requant use the same live expert ranges as GEMM.
            activation_out_dim = self.adjust_N_for_activation(N, activation)
            quant_out = _resize_cache(
                workspace13.view(dtype=torch.float8_e4m3fn), (M_sum, activation_out_dim)
            )
            a2q, a2q_scale = self._act_mul_quant(
                input=mm1_out.view(-1, N),
                output=quant_out,
                activation=activation,
                expert_ends=grouped_layout if use_psum_layout else None,
                expert_alignment=align_used if use_psum_layout else 0,
            )

            # FC2: FP8 activations x FP4 weights
            mm2_out = _resize_cache(workspace2, (M_sum, K))
            m_grouped_fp8_fp4_gemm_nt_contiguous(
                (a2q, a2q_scale),
                (w2.view(torch.int8), self.w2_scale),
                mm2_out,
                grouped_layout,
                use_psum_layout=use_psum_layout,
                recipe_a=(1, self._ACT_BLOCK_K),
                recipe_b=(1, self._WEIGHT_BLOCK_K),
            )

        if apply_router_weight_on_input:
            topk_weights = torch.ones_like(topk_weights)

        if grouped_input:
            ep_gather(
                input_tensor=mm2_out,
                recv_topk_ids=expert_ids[:, None],
                recv_topk_weight=topk_weights,
                input_index=None,
                expert_map=None,
                output_tensor=output,
            )
        else:
            assert inv_perm is not None
            deepgemm_unpermute_and_reduce(
                a=mm2_out,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                inv_perm=inv_perm,
                expert_map=expert_map,
                output=output,
            )
