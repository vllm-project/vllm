# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 quantization emulation for MoE.

This file implements NVFP4 emulation for NVFP4 MOE in case the hardware used does not
natively support NVFP4 MOE.

The Triton GEMMs dequantize packed weights on the fly. Fake NVFP4
quantize-dequantize is applied to the inputs of both GEMMs.
"""

from typing import Any

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.fused_moe import (
    get_moe_configs,
    try_get_optimal_moe_config,
    write_zeros_to_output,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.utils import (
    _resize_cache,
    moe_kernel_quantize_input,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    _e2m1_inline,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit
def fused_moe_nvfp4_emulation_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    w_global_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    # Strides — A [M, K]
    stride_am,
    stride_ak,
    # Strides — B [E, N, K//2], passed as (expert, K-packed, N)
    stride_be,
    stride_bk,
    stride_bn,
    # Strides — C [M, topk, N]
    stride_cm,
    stride_cn,
    # Strides — B_scale [E, N, K//BLOCK], passed as (expert, K-scale, N)
    stride_bse,
    stride_bsk,
    stride_bsn,
    block_k_diviable: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    group_size: tl.constexpr,
    USE_GFX950_FP4_CVT: tl.constexpr = False,
    COMPACT_SCALE_LOAD: tl.constexpr = False,
):
    """Fused MoE kernel for emulated NVFP4 weight-only dequantization + GEMM.

    Activations A are BF16 (already QDQ'd externally).
    Weights B are packed uint8 NVFP4 [E, N, K//2] — two FP4 values per byte
    along the K dimension.
    B_scale holds per-block FP8-E4M3 scales [E, N, K // group_size].
    w_global_scale is a per-expert scalar global scale.

    The dequantization formula per element is:
        w_float = e2m1_decode(nibble) * (block_scale_fp8 * global_scale)

    Weight loading optimization: each packed byte is loaded exactly once as
    a [BLOCK_SIZE_N, BLOCK_SIZE_K // 2] tile (N-major), both nibbles are
    extracted, decoded and scaled, then tl.interleave produces the
    [BLOCK_SIZE_N, BLOCK_SIZE_K] dequantized tile which is transposed to
    [BLOCK_SIZE_K, BLOCK_SIZE_N] for tl.dot.
    """
    BLOCK_SIZE_K_PACKED: tl.constexpr = BLOCK_SIZE_K // 2

    # Map program ids to the block of C it should compute.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Token / expert setup
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
        )
        return

    # Pointer setup
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_k_packed = tl.arange(0, BLOCK_SIZE_K_PACKED)

    # A pointers: [BLOCK_SIZE_M, BLOCK_SIZE_K]
    a_ptrs = a_ptr + (
        offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
    )

    # B pointers: [BLOCK_SIZE_N, BLOCK_SIZE_K_PACKED] — N-major so that
    # tl.interleave (which operates on the last dim) produces a
    # [BLOCK_SIZE_N, BLOCK_SIZE_K] tile that we transpose for tl.dot.
    # Each unique byte is loaded exactly once.
    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + offs_bn[:, None] * stride_bn
        + offs_k_packed[None, :] * stride_bk
    )

    # B_scale pointers: [BLOCK_SIZE_N, BLOCK_SIZE_K_PACKED] — same
    # N-major layout.  Each packed byte index covers 2 K elements that
    # always fall within the same group (group_size=16, so each group
    # spans 8 packed bytes).  We can therefore index the scale using
    # offs_k_packed directly.
    # Note: group_size_packed = group_size // 2 maps packed indices to
    # scale indices the same way unpacked indices map via group_size.
    group_size_packed: tl.constexpr = group_size // 2

    # Load per-expert global scale (scalar).
    w_global_scale = tl.load(w_global_scale_ptr + off_experts).to(tl.float32)

    # K-loop with FP32 accumulation
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # Load A tile [BLOCK_SIZE_M, BLOCK_SIZE_K].
        if block_k_diviable:
            a = tl.load(
                a_ptrs,
                mask=token_mask[:, None],
                other=0.0,
            )
        else:
            a = tl.load(
                a_ptrs,
                mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
                other=0.0,
            )

        # Load packed weight tile [BLOCK_SIZE_N, BLOCK_SIZE_K_PACKED].
        if block_k_diviable:
            raw_bytes = tl.load(b_ptrs)
        else:
            kp_mask = offs_k_packed[None, :] < (K // 2) - k * BLOCK_SIZE_K_PACKED
            raw_bytes = tl.load(b_ptrs, mask=kp_mask, other=0)

        if USE_GFX950_FP4_CVT:
            # Decode at unity scale. Apply the real scales in FP32 below,
            # before the single rounding to the GEMM input dtype.
            decoded = tl.inline_asm_elementwise(
                "v_cvt_scalef32_pk_bf16_fp4 $0, $1, 1.0 op_sel:[0,0,0]",
                constraints="=v,v",
                args=[raw_bytes.to(tl.uint32)],
                dtype=tl.uint32,
                is_pure=True,
                pack=1,
            )
            lo = decoded.to(tl.uint16).to(tl.bfloat16, bitcast=True)
            hi = (decoded >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
            low_decoded = lo.to(tl.float32)
            high_decoded = hi.to(tl.float32)
        else:
            low_decoded = _e2m1_inline(raw_bytes & 0x0F)
            high_decoded = _e2m1_inline((raw_bytes >> 4) & 0x0F)

        # Load per-block FP8 scales and combine with the global scale in FP32.
        if COMPACT_SCALE_LOAD:
            # Decode one scale per group, then broadcast across its bytes.
            groups_per_tile: tl.constexpr = BLOCK_SIZE_K // group_size
            groups = k * groups_per_tile + tl.arange(0, groups_per_tile)
            scale_ptrs = (
                b_scale_ptr
                + off_experts * stride_bse
                + offs_bn[:, None] * stride_bsn
                + groups[None, :] * stride_bsk
            )
            if block_k_diviable:
                scale_raw = tl.load(scale_ptrs)
            else:
                scale_raw = tl.load(
                    scale_ptrs, mask=groups[None, :] < K // group_size, other=0.0
                )
            scale = tl.cast(scale_raw, tl.float8e4nv, bitcast=True).to(tl.float32)
            scale = scale * w_global_scale
            scale = tl.broadcast_to(
                scale[:, :, None],
                (BLOCK_SIZE_N, groups_per_tile, group_size_packed),
            )
            b_scale = tl.reshape(scale, (BLOCK_SIZE_N, BLOCK_SIZE_K_PACKED))
        else:
            b_scale_ptrs = (
                b_scale_ptr
                + off_experts * stride_bse
                + offs_bn[:, None] * stride_bsn
                + (
                    (offs_k_packed[None, :] + BLOCK_SIZE_K_PACKED * k)
                    // group_size_packed
                )
                * stride_bsk
            )
            if block_k_diviable:
                b_scale_raw = tl.load(b_scale_ptrs)
            else:
                b_scale_raw = tl.load(b_scale_ptrs, mask=kp_mask, other=0.0)

            b_scale = tl.cast(b_scale_raw, tl.float8e4nv, bitcast=True).to(tl.float32)
            b_scale = b_scale * w_global_scale

        # Scale both halves with the same per-block scale (the two
        # elements packed in one byte always belong to the same group).
        low_scaled = low_decoded * b_scale
        high_scaled = high_decoded * b_scale

        # Interleave along last dim: [N, K_packed] x2 -> [N, K],
        # then transpose to [K, N] for tl.dot.
        b = tl.trans(tl.interleave(low_scaled, high_scaled)).to(compute_type)

        accumulator = tl.dot(a, b, acc=accumulator)

        # Advance pointers along K.
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K_PACKED * stride_bk

    # Router weight multiplication (in float32 for stability)
    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]

    accumulator = accumulator.to(compute_type)

    # Write output
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


def invoke_fused_moe_nvfp4_emulation_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    B_scale: torch.Tensor,
    act_global_scale: torch.Tensor,
    w_global_scale: torch.Tensor,
    topk_weights: torch.Tensor | None,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict[str, Any],
    compute_type: tl.dtype,
):
    """Launch the fused NVFP4 emulation MoE kernel.

    B has shape [E, N, K_packed] where K_packed = K // 2 (two FP4 per byte).
    B_scale has shape [E, N, K // group_size] in FP8-E4M3 (stored as uint8).
    w_global_scale has shape [E] (per-expert scalar).
    """
    assert B_scale is not None and B_scale.ndim == 3

    N = B.size(1)
    K = A.size(1)

    M = A.size(0)
    num_tokens = M * top_k

    EM = sorted_token_ids.size(0)
    if A.size(0) < config["BLOCK_SIZE_M"]:
        EM = min(
            sorted_token_ids.size(0),
            A.size(0) * top_k * config["BLOCK_SIZE_M"],
        )

    grid = lambda META: (
        triton.cdiv(EM, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )

    fused_moe_nvfp4_emulation_kernel[grid](
        A,
        B,
        C,
        B_scale,
        w_global_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        N,
        K,
        EM,
        num_tokens,
        A.stride(0),
        A.stride(1),
        # B is [E, N, K//2]: swap N and K strides so kernel indexes [K, N].
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(1),
        C.stride(2),
        # B_scale is [E, N, K//group]: swap N and K strides likewise.
        B_scale.stride(0),
        B_scale.stride(2),
        B_scale.stride(1),
        block_k_diviable=K % config["BLOCK_SIZE_K"] == 0,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        group_size=16,
        BLOCK_SIZE_M=config["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=config["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=config["BLOCK_SIZE_K"],
        GROUP_SIZE_M=config["GROUP_SIZE_M"],
        USE_GFX950_FP4_CVT=config.get("USE_GFX950_FP4_CVT", False),
        COMPACT_SCALE_LOAD=config.get("COMPACT_SCALE_LOAD", False),
        **{
            key: config[key]
            for key in (
                "num_warps",
                "num_stages",
                "waves_per_eu",
                "matrix_instr_nonkdim",
                "kpack",
            )
            if key in config
        },
    )


class Nvfp4QuantizationEmulationTritonExperts(TritonExperts):
    """Extension of TritonExperts to support emulated NVFP4 MoE experts.

    It may be used for NVFP4 models when the device does not have
    native support for this dtype.
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        per_token_activation: bool = False,
    ):
        super().__init__(moe_config, quant_config)
        self.per_token_activation = per_token_activation
        # W-NVFP4-A-BF16 experiment: keep activations in BF16, no activation QDQ.
        self.quantize_activations = not envs.VLLM_NVFP4_MOE_EMULATION_A16
        if not self.quantize_activations:
            logger.warning_once(
                "VLLM_NVFP4_MOE_EMULATION_A16=1: NVFP4 MoE emulation runs"
                " W-NVFP4-A-BF16 (no activation quantization). This is an experiment"
                " and does not reproduce the checkpoint's NVFP4-activation numerics."
            )
        self.use_gfx950_fp4_cvt = False
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx950

            self.use_gfx950_fp4_cvt = on_gfx950()
        logger.warning_once(
            "Using Nvfp4QuantizationEmulationTritonExperts MOE backend. This will"
            " dequantize weights on the fly and may be slower than native"
            " quantized MOE. Consider using a device with native quantization"
            " support (e.g. Nvidia Blackwell) for better performance."
        )

        # `TritonExperts.apply` expects pre-dequantized weights,
        # which we handle in `apply` below.
        self.w1_scale_val = self.quant_config.w1_scale
        self.w2_scale_val = self.quant_config.w2_scale

        self.quant_config._w1.scale = None
        self.quant_config._w2.scale = None

        self.quantization_emulation = True

    @property
    def quant_dtype(self) -> torch.dtype | str | None:
        return "nvfp4"

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @property
    def a1_scale(self) -> torch.Tensor:
        # Used in experts/triton_moe.py and passed to moe_kernel_quantize_input.
        return self.a1_gscale

    @staticmethod
    def supports_lora() -> bool:
        return False

    @staticmethod
    def _supports_expert_bias() -> bool:
        return False

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        if moe_config.is_lora_enabled:
            return False, "kernel does not support LoRA"
        return TritonExperts.is_supported_config(
            cls,
            moe_config,
            weight_key,
            activation_key,
            activation_format,
        )

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return weight_key == kNvfp4Static and activation_key in (
            kNvfp4Dynamic,
            kNvfp4DynamicToken,
        )

    def _get_gemm_configs(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        dtype: torch.dtype,
        num_tokens: int,
        top_k: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        from vllm.model_executor.layers.fused_moe import get_config

        use_hw_decode = self.use_gfx950_fp4_cvt and dtype == torch.bfloat16
        if use_hw_decode and not get_config():
            # Match the usual MoE config naming convention: N is the
            # uncompressed, TP-sharded intermediate width.
            configs = get_moe_configs(w2.size(0), w2.size(2) * 2, "nvfp4_emulation")
            if configs:
                config = configs[min(configs, key=lambda m: abs(m - num_tokens))]
                config1 = {**config["fc1"], "USE_GFX950_FP4_CVT": True}
                config2 = {**config["fc2"], "USE_GFX950_FP4_CVT": True}
                assert config1["BLOCK_SIZE_M"] == config2["BLOCK_SIZE_M"], (
                    "NVFP4 emulation GEMMs share one routing alignment"
                )
                return config1, config2

        config = try_get_optimal_moe_config(
            w1.size(),
            w2.size(),
            top_k,
            self.quant_config.config_name(dtype),
            num_tokens,
            block_shape=None,
        )
        # Non-NVFP4 configs only supply tiles. Keep this launcher's original
        # Triton defaults for compiler options when no dedicated config exists.
        fallback = {
            key: config[key]
            for key in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M")
        }
        fallback["USE_GFX950_FP4_CVT"] = use_hw_decode
        return fallback, fallback

    def _quantize_activation(
        self, x: torch.Tensor, a_gscale: torch.Tensor
    ) -> torch.Tensor:
        """Activation NVFP4 QDQ; identity in W-NVFP4-A-BF16 mode."""
        if not self.quantize_activations:
            return x
        x_qdq, _ = moe_kernel_quantize_input(
            A=x,
            A_scale=a_gscale,
            quant_dtype=self.quant_dtype,
            per_act_token_quant=self.per_token_activation,
            quantization_emulation=self.quantization_emulation,
        )
        return x_qdq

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
        """Apply QDQ to activations and dequantize weights inside each GEMM."""
        # NVFP4 weights are packed in uint8 format.
        # w1 shape: [num_experts, 2*intermediate_size, hidden_size//2]
        # w2 shape: [num_experts, hidden_size, intermediate_size//2]
        assert w1.dtype == torch.uint8
        assert w2.dtype == torch.uint8
        assert hidden_states.is_contiguous()
        assert hidden_states.dim() == 2

        K = hidden_states.size(-1)
        assert w1.size(2) * 2 == K, f"Hidden size mismatch: {K} != {w1.size(2) * 2}"

        E, num_tokens, N, _, top_k_num = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )

        if global_num_experts == -1:
            global_num_experts = E

        config1, config2 = self._get_gemm_configs(
            w1, w2, hidden_states.dtype, num_tokens, top_k_num
        )

        if hidden_states.dtype == torch.bfloat16:
            compute_type = tl.bfloat16
        elif hidden_states.dtype == torch.float16:
            compute_type = tl.float16
        elif hidden_states.dtype == torch.float32:
            compute_type = tl.float32
        else:
            raise ValueError(f"Unsupported compute_type: {hidden_states.dtype}")

        intermediate_cache1 = _resize_cache(workspace2, (num_tokens, top_k_num, N))
        activation_out_dim = self.adjust_N_for_activation(N, activation)
        intermediate_cache2 = _resize_cache(
            workspace13, (num_tokens * top_k_num, activation_out_dim)
        )
        intermediate_cache3 = _resize_cache(workspace2, (num_tokens, top_k_num, K))

        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids,
            config1["BLOCK_SIZE_M"],
            global_num_experts,
            expert_map,
        )

        hidden_states_qdq = self._quantize_activation(
            hidden_states, self.quant_config.a1_gscale
        )

        # w13: fused weight dequant + GEMM.
        invoke_fused_moe_nvfp4_emulation_kernel(
            hidden_states_qdq,
            w1,
            intermediate_cache1,
            self.w1_scale_val,
            self.quant_config.a1_gscale,
            self.quant_config.g1_alphas,
            None,  # topk_weights — applied after w2
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            False,  # mul_routed_weight
            top_k_num,
            config1,
            compute_type=compute_type,
        )

        self.activation(
            activation, intermediate_cache2, intermediate_cache1.view(-1, N)
        )

        # FC2 gets a fresh scale per (token, expert) row in per-token mode.
        intermediate_cache2_qdq = self._quantize_activation(
            intermediate_cache2, self.quant_config.a2_gscale
        )

        # w2: fused weight dequant + GEMM.
        invoke_fused_moe_nvfp4_emulation_kernel(
            intermediate_cache2_qdq,
            w2,
            intermediate_cache3,
            self.w2_scale_val,
            self.quant_config.a2_gscale,
            self.quant_config.g2_alphas,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            not apply_router_weight_on_input,
            1,
            config2,
            compute_type=compute_type,
        )

        self.moe_sum(intermediate_cache3, output)
