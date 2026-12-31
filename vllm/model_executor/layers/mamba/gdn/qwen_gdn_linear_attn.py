# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen3-Next/Qwen3.5 model."""

import functools
import itertools
import os
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Literal, Self

import torch
from einops import rearrange
from torch import nn
from transformers import Qwen3NextConfig

from vllm import _custom_ops as ops
from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import (
    VllmConfig,
    get_current_vllm_config,
)
from vllm.config.mamba import MambaBackendEnum
from vllm.distributed import (
    divide,
)
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp, PluggableLayer
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.mamba.abstract import (
    ReplaySSMPlan,
    get_mamba_prefill_checkpoint_alignment,
    get_mamba_prefill_checkpoint_grid,
)
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointExporter,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_mixer2 import mamba_v2_sharded_weight_loader
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.mamba.ops.gather_initial_states import (
    gather_initial_states,
)
from vllm.model_executor.layers.mamba.ops.gdn_prefill_conv import (
    gdn_prefill_conv,
    gdn_prefill_conv_supported,
)
from vllm.model_executor.layers.mamba.ops.gdn_replayssm import (
    gdn_replayssm_materialize,
    gdn_replayssm_verify,
)
from vllm.model_executor.layers.mamba.ops.hip_gdn_chunk import (
    chunk_gdn_hip_fwd,
    is_hip_gdn_available,
    is_hip_gdn_supported,
)
from vllm.model_executor.layers.mamba.ops.replayssm_config import GDN_MAX_BUFFER_LEN
from vllm.model_executor.layers.mamba.ops.replayssm_plan import maybe_plan_replay_decode
from vllm.model_executor.layers.mamba.ops.scatter_states import (
    scatter_states,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig
from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig
from vllm.model_executor.layers.quantization.inc import INCConfig
from vllm.model_executor.layers.utils import cuda_unquantized_gemm
from vllm.model_executor.model_loader.weight_utils import (
    sharded_weight_loader,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import (
    chunk_gated_delta_rule as fla_chunk_gated_delta_rule,
)
from vllm.third_party.flash_linear_attention.ops import (
    fused_post_conv_gating,
    fused_post_conv_prep,
    fused_recurrent_gated_delta_rule_packed_decode,
    fused_recurrent_gated_delta_rule_replayssm,
    fused_sigmoid_gating_delta_rule_update,
)
from vllm.third_party.flash_linear_attention.ops.chunk import l2norm_fwd
from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import (
    fused_gdn_decode_post_conv_mtp_triton,
)
from vllm.third_party.flash_linear_attention.ops.utils import (
    FLA_CHUNK_SIZE,
    use_cdna3_launchers,
)
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.multi_stream_utils import execute_in_parallel
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    aux_stream,
    direct_register_custom_op,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
)
from vllm.v1.attention.backends.gdn_attn import (
    FLASHINFER_GDN_CHECKPOINT_ALIGNMENT,
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec
from vllm.v1.worker.replayssm_utils import _cuda_i64_ptrs, _cuda_i64_slot_strides
from vllm.v1.worker.workspace import current_workspace_manager

# Optional ROCm AITER Triton kernels for the GDN decode path.
# Availability is checked centrally via rocm_aiter_ops; the actual function
# references are imported here so that they can be called without per-call
# import overhead.
GDN_AITER_TRITON_AVAILABLE = (
    rocm_aiter_ops.are_gdn_triton_kernels_available()
    or rocm_aiter_ops.are_rdna_gdn_triton_kernels_available()
)

if GDN_AITER_TRITON_AVAILABLE:
    from aiter.ops.triton.causal_conv1d_update_single_token import (
        fused_reshape_causal_conv1d_update_single_token as gdn_aiter_fused_reshape_causal_conv1d_update_single_token,  # noqa: E501
    )
    from aiter.ops.triton.gated_delta_net.fused_rearrange_sigmoid_gdr import (
        fused_rearrange_sigmoid_gated_delta_rule as gdn_aiter_fused_rearrange_sigmoid_gated_delta_rule,  # noqa: E501
    )

# Fused conv1d + delta-rule + gated-RMSNorm decode kernel (one launch per layer).
GDN_AITER_FUSED_DECODE_AVAILABLE = (
    GDN_AITER_TRITON_AVAILABLE and rocm_aiter_ops.is_fused_gdn_decode_enabled()
)

if GDN_AITER_FUSED_DECODE_AVAILABLE:
    from aiter.ops.triton.gated_delta_net.fused_gdn_decode_qkvz import (
        fused_gdn_decode_qkvz as gdn_aiter_fused_gdn_decode_qkvz,
    )

logger = init_logger(__name__)


@functools.cache
def _aiter_gdn_fused_prefill_fn() -> ModuleType | None:
    if not (current_platform.is_rocm() and rocm_aiter_ops.is_enabled()):
        return None
    try:
        from aiter.ops.flydsl import gdn_fused_prefill
    except ImportError:
        return None
    return gdn_fused_prefill


# AITER finds its fused prefill slower than the staged kernels unless
# H * T >= 24 * max_seqlen (or max_seqlen <= 1024); 24 value heads per rank
# meet that for every batch.
_FUSED_PREFILL_MIN_V_HEADS = 24


def _aiter_gdn_fused_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    pool: torch.Tensor,
) -> Callable | None:
    """AITER's single-kernel FlyDSL GDN chunked prefill (gfx950, bf16 q/k/v,
    fp32 g/beta, a bf16 [*, H, 128, 128] state `pool`, at least 24 value
    heads) when it serves these operands, else None."""
    module = _aiter_gdn_fused_prefill_fn()
    if module is None or v.shape[2] < _FUSED_PREFILL_MIN_V_HEADS:
        return None
    if not module.gdn_fused_prefill_supported(q, k, v, g, beta, pool):
        logger.info_once(
            "AITER fused GDN prefill does not take q %s %s, g %s, beta %s; "
            "using the multi-kernel path.",
            q.dtype,
            tuple(q.shape),
            g.dtype,
            beta.dtype,
        )
        return None
    return module.gdn_fused_prefill_fwd


def _unit_stride(t: torch.Tensor | None) -> torch.Tensor | None:
    """`t` with a unit stride (a one-element column of a 2-D tensor has none,
    and the FlyDSL convolution specializes on its unit-stride axis)."""
    if t is None or 1 in t.stride():
        return t
    return t.clone(memory_format=torch.contiguous_format)


@functools.cache
def _flydsl_causal_conv1d_prefill() -> Callable | None:
    """AITER's FlyDSL depthwise causal prefill convolution (the
    `causal_conv1d_fn` contract) on gfx950, or None."""
    if not (current_platform.is_rocm() and rocm_aiter_ops.is_enabled()):
        return None
    from vllm.platforms.rocm import get_cdna_version

    if get_cdna_version() != 4:
        return None
    try:
        from aiter.ops.flydsl.causal_conv1d_flydsl import (
            causal_conv1d_prefill_flydsl_fn,
        )
    except ImportError:
        return None
    return causal_conv1d_prefill_flydsl_fn


def _run_gdn_fused_prefill(
    fused_prefill: Callable,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    pool: torch.Tensor,
    cu_seqlens: torch.Tensor,
    track_state: torch.Tensor | None = None,
    track_chunk_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run AITER's fused prefill over the bf16 `pool` (one slot per sequence).

    With `track_state`, row `i` receives sequence `i`'s state before its chunk
    `track_chunk_idx[i]` (negative: none).
    """
    slots = _identity_slots(pool.shape[0], pool.device)
    return fused_prefill(
        q,
        k,
        v,
        g,
        beta,
        ssm_states=pool,
        cache_indices=slots,
        cu_seqlens=cu_seqlens,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
    )


_NUM_IDENTITY_SLOTS = 1024


@functools.cache
def _identity_slot_table(device: torch.device) -> torch.Tensor:
    return torch.arange(_NUM_IDENTITY_SLOTS, dtype=torch.int32, device=device)


def _identity_slots(n: int, device: torch.device) -> torch.Tensor:
    """`arange(n)` as int32, without a launch per call for small n."""
    if n > _NUM_IDENTITY_SLOTS:
        return torch.arange(n, dtype=torch.int32, device=device)
    return _identity_slot_table(device)[:n]


# Compile keys of the FlyDSL prefill kernels already warmed in this process.
_FLYDSL_PREFILL_WARMED: set[tuple] = set()
MAX_FUSED_GDN_MTP_TOKENS = 16  # kMaxMtpTokens in csrc/gdn/fused_gdn_decode.h
# Below this conservative threshold, overlap in_proj_ba with in_proj_qkvz on the aux
# stream. On GB300, across Qwen3.5/3.8 shapes, quant formats and TP 1-8, the first
# regression was at 272 tokens (27B BF16 TP8).
_BA_PROJ_OVERLAP_MAX_TOKENS = 256
# FlashInfer's chunk-parallel (CP) route has a fixed ~175 us cost per call.
# Up to ~4k tokens the regular route is 1.4-5.7x faster per call.
_FI_GDN_PREFILL_CP_MIN_TOKENS = 8192
FUSED_GDN_STATE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
# AITER's fused_gdn_decode_qkvz rejects FP16 state.
AITER_GDN_STATE_DTYPES = (torch.float32, torch.bfloat16)


def supports_fused_mtp_decode() -> bool:
    """ROCm runs the Triton port; elsewhere the CUDA op must be built."""
    return current_platform.is_rocm() or hasattr(
        torch.ops._C, "fused_gdn_decode_post_conv_mtp"
    )


def fused_mtp_decode_impl() -> Callable[..., torch.Tensor]:
    if current_platform.is_rocm():
        return fused_gdn_decode_post_conv_mtp_triton
    return ops.fused_gdn_decode_post_conv_mtp


def xpu_gdn_kernel_available() -> bool:
    """Whether vllm-xpu-kernels was built with the fused SYCL GDN op."""
    return hasattr(torch.ops._xpu_C, "gdn_attention")


def _aiter_flydsl_unsupported_reasons(
    vllm_config: VllmConfig, head_k_dim: int | None, head_v_dim: int | None
) -> list[str]:
    """Every reason the AITER FlyDSL GDN prefill kernels cannot serve this
    model, or an empty list if they can."""
    reasons = []
    if head_k_dim != 128 or head_v_dim != 128:
        reasons.append(
            f"linear head dims are K={head_k_dim} V={head_v_dim}; "
            "FlyDSL requires 128/128"
        )
    dtype = vllm_config.model_config.dtype
    if dtype != torch.bfloat16:
        reasons.append(f"model dtype is {dtype}; FlyDSL requires bfloat16")
    return reasons


def _hip_gdn_unsupported_reasons(
    vllm_config: VllmConfig, head_k_dim: int | None, head_v_dim: int | None
) -> list[str]:
    """Every reason the HIP GDN prefill kernel cannot serve this model, or an
    empty list if it can."""
    reasons = []
    if head_k_dim != 128 or head_v_dim != 128:
        reasons.append(
            f"linear head dims are K={head_k_dim} V={head_v_dim}; "
            "the HIP kernel requires 128/128"
        )
    dtype = vllm_config.model_config.dtype
    if dtype not in (torch.bfloat16, torch.float16):
        reasons.append(
            f"model dtype is {dtype}; the HIP kernel requires bfloat16 or float16"
        )
    return reasons


def _resolve_gdn_prefill_backend(
    vllm_config: VllmConfig,
) -> tuple[
    str, Literal["triton", "flashinfer", "cutedsl", "aiter_flydsl", "sycl", "hip"]
]:
    """Resolve GDN prefill backend.

    The SYCL kernel is chosen when `requested in ["sycl", "auto"]`, the
    platform is XPU and `_xpu_C::gdn_attention` is built. Unlike the other
    backends it is a fused whole-layer op, so selecting it also replaces the
    conv1d and decode kernels, not just prefill.

    FlashInfer's GDN prefill kernel is chosen when:
    * `requested in ["flashinfer", "auto"]`;
    * `platform == cuda`;
    * `head_k_dim == head_v_dim == 128`;
    * one of the following:
      - Hopper (SM90);
      - Blackwell (SM10.x) with `head_k_dim == 128`, `cuda_runtime >= 13`;
      - Blackwell (SM12.x) with `head_k_dim == 128`, `cuda_runtime >= 13`;
      - SM8.x.

    In-tree CuteDSL GDN prefill kernel is chosen when:
    * "cutedsl" is requested; (opt-in only)
    * Blackwell (SM10.x or SM11.x) with `head_k_dim == 128`,
      `cuda_runtime >= 13`;

    AITER FlyDSL GDN prefill kernels are chosen when:
    * "aiter_flydsl" is requested, or "auto" is requested on gfx942/gfx950;
    * ROCm AITER exposes the optimized VK prefill API and FlyDSL kernels;
    * the model uses BF16 activations with `head_k_dim == head_v_dim == 128`.

    The HIP GDN prefill kernel is chosen when:
    * "hip" is requested on RDNA3.5 (gfx1150-gfx1153), or "auto" on gfx1151;
    * the build includes `_rocm_C.rdna35_gdn_chunked`;
    * the model uses BF16 or FP16 activations with
      `head_k_dim == head_v_dim == 128`.
    """
    additional_config = vllm_config.additional_config
    backend_cfg = (
        additional_config.get("gdn_prefill_backend", "auto")
        if isinstance(additional_config, dict)
        else "auto"
    )
    backend = str(backend_cfg).strip().lower()

    if backend == "sycl" and not current_platform.is_xpu():
        raise ValueError("GDN prefill backend 'sycl' is only supported on XPU.")

    if current_platform.is_xpu():
        if getattr(
            vllm_config.model_config.hf_text_config, "linear_allow_neg_eigval", False
        ):
            if backend == "sycl":
                raise ValueError("The SYCL GDN kernel does not support scaled beta.")
            return backend, "triton"
        if backend in ("auto", "sycl") and xpu_gdn_kernel_available():
            return backend, "sycl"
        if backend == "sycl":
            raise ValueError(
                "GDN prefill backend 'sycl' was requested but "
                "torch.ops._xpu_C.gdn_attention is not available. Rebuild "
                "vllm-xpu-kernels with VLLM_GDN_ENABLED."
            )
        return backend, "triton"

    head_k_dim = getattr(
        vllm_config.model_config.hf_text_config, "linear_key_head_dim", None
    )
    head_v_dim = getattr(
        vllm_config.model_config.hf_text_config, "linear_value_head_dim", None
    )

    if current_platform.is_rocm():
        if backend == "aiter_flydsl":
            if not rocm_aiter_ops.is_gdn_flydsl_prefill_available():
                raise RuntimeError(
                    "GDN prefill backend 'aiter_flydsl' was requested but the "
                    "AITER FlyDSL prefill kernels are not importable. Check "
                    "that VLLM_ROCM_USE_AITER=1, that this is a CDNA 3 or "
                    "newer GPU, and that the installed AITER exports them."
                )
            reasons = _aiter_flydsl_unsupported_reasons(
                vllm_config, head_k_dim, head_v_dim
            )
            if reasons:
                logger.warning_once(
                    "GDN prefill backend 'aiter_flydsl' was requested but %s. "
                    "Falling back to Triton/FLA.",
                    "; ".join(reasons),
                )
                return backend, "triton"
            return backend, "aiter_flydsl"
        if backend == "hip":
            if not is_hip_gdn_available():
                raise RuntimeError(
                    "GDN prefill backend 'hip' was requested but "
                    "_rocm_C.rdna35_gdn_chunked is unavailable. It is built "
                    "and registered only for RDNA3.5 (gfx1150-gfx1153)."
                )
            reasons = _hip_gdn_unsupported_reasons(vllm_config, head_k_dim, head_v_dim)
            if reasons:
                logger.warning_once(
                    "GDN prefill backend 'hip' was requested but %s. "
                    "Falling back to Triton/FLA.",
                    "; ".join(reasons),
                )
                return backend, "triton"
            return backend, "hip"
        if backend == "auto":
            from vllm.platforms.rocm import on_gfx1151, on_mi3xx

            if (
                on_mi3xx()
                and not _aiter_flydsl_unsupported_reasons(
                    vllm_config, head_k_dim, head_v_dim
                )
                and rocm_aiter_ops.is_gdn_flydsl_prefill_available()
            ):
                return backend, "aiter_flydsl"
            if (
                on_gfx1151()
                and not _hip_gdn_unsupported_reasons(
                    vllm_config, head_k_dim, head_v_dim
                )
                and is_hip_gdn_available()
            ):
                return backend, "hip"
        return backend, "triton"

    if backend in ("aiter_flydsl", "hip"):
        raise RuntimeError(
            f"GDN prefill backend '{backend}' was requested but it is a ROCm "
            f"backend and the current platform is {current_platform.device_name}."
        )

    if not current_platform.is_cuda():
        return backend, "triton"

    if envs.VLLM_BATCH_INVARIANT and backend not in ("auto", "triton", "flashinfer"):
        # FLA and FlashInfer (without context parallelism) chunk each request on
        # its own; CuteDSL is not covered.
        logger.warning_once(
            "VLLM_BATCH_INVARIANT=1 replaces the requested GDN prefill backend "
            "'%s' with 'triton'.",
            backend,
        )
        return backend, "triton"

    supports_flashinfer = False
    supports_cutedsl = False

    if current_platform.is_device_capability(90):
        supports_flashinfer = head_k_dim == head_v_dim == 128
    elif (
        current_platform.is_device_capability_family(100)
        and head_k_dim == 128
        and current_platform.get_cuda_runtime_major() >= 13
    ):
        supports_flashinfer = head_v_dim == 128
        supports_cutedsl = True
    elif (
        current_platform.is_device_capability_family(110)
        and head_k_dim == 128
        and current_platform.get_cuda_runtime_major() >= 13
    ):
        supports_cutedsl = True
    elif (
        current_platform.is_device_capability_family(120)
        and head_k_dim == 128
        and current_platform.get_cuda_runtime_major() >= 13
    ):
        # The in-tree CuteDSL kernel targets SM100/SM110 only, so it stays off here.
        supports_flashinfer = head_v_dim == 128
    elif current_platform.is_device_capability_family(80) and head_k_dim == 128:
        supports_flashinfer = head_v_dim == 128

    if backend in ["flashinfer", "auto"] and supports_flashinfer:
        return backend, "flashinfer"
    if backend == "cutedsl" and supports_cutedsl:
        return backend, "cutedsl"
    return backend, "triton"


def _log_gdn_backend_decision(
    vllm_config: VllmConfig,
    requested_backend: str,
    active_backend: str,
) -> None:
    """Log the GDN prefill backend choice in the attention-selector style."""
    head_k_dim = getattr(
        vllm_config.model_config.hf_text_config, "linear_key_head_dim", None
    )

    if current_platform.is_cpu():
        logger.info_once(
            "Using %s GDN prefill kernel (head_k_dim=%s).",
            "CPU",
            head_k_dim,
        )
        return
    elif current_platform.is_xpu():
        return

    chosen = {
        "flashinfer": "FlashInfer",
        "cutedsl": "CuteDSL",
        "aiter_flydsl": "AITER FlyDSL",
        "hip": "HIP",
        "triton": "Triton/FLA",
        "sycl": "SYCL",
    }[active_backend]
    logger.info_once(
        "Using %s GDN prefill kernel (requested=%s, head_k_dim=%s).",
        chosen,
        requested_backend,
        head_k_dim,
    )
    if active_backend == "flashinfer" and current_platform.is_device_capability(90):
        logger.warning_once(
            "FlashInfer GDN prefill is JIT-compiled; first run may take a "
            "while. Set --gdn-prefill-backend triton to skip JIT.",
        )


if HAS_TRITON:

    @triton.jit
    def _zero_varlen_qkv_tail_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        cu_seqlens_ptr,
        num_seqs,
        num_tokens,
        q_row_elems: tl.constexpr,
        v_row_elems: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
    ):
        row = tl.program_id(0)
        valid_tokens = tl.load(cu_seqlens_ptr + num_seqs)
        if row < valid_tokens or row >= num_tokens:
            return
        col = tl.program_id(1) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        col_in_q = col < q_row_elems
        zeros_q = tl.zeros((BLOCK_COLS,), dtype=q_ptr.dtype.element_ty)
        tl.store(q_ptr + row * q_row_elems + col, zeros_q, mask=col_in_q)
        tl.store(k_ptr + row * q_row_elems + col, zeros_q, mask=col_in_q)
        col_in_v = col < v_row_elems
        zeros_v = tl.zeros((BLOCK_COLS,), dtype=v_ptr.dtype.element_ty)
        tl.store(v_ptr + row * v_row_elems + col, zeros_v, mask=col_in_v)

    @triton.jit
    def _zero_varlen_tensor_tail_kernel(
        out_ptr,
        cu_seqlens_ptr,
        num_seqs,
        num_tokens,
        row_elems: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
    ):
        row = tl.program_id(0)
        valid_tokens = tl.load(cu_seqlens_ptr + num_seqs)
        if row < valid_tokens or row >= num_tokens:
            return
        col = tl.program_id(1) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        mask = col < row_elems
        zeros = tl.zeros((BLOCK_COLS,), dtype=out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * row_elems + col, zeros, mask=mask)


def _zero_varlen_qkv_tail(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> None:
    """Zero unwritten bucket-tail rows `[cu_seqlens[-1]:]` of q, k, v in place."""
    num_tokens = q.size(0)
    num_seqs = cu_seqlens.size(0) - 1
    if num_tokens == 0 or num_seqs < 0:
        return
    if (
        HAS_TRITON
        and q.is_cuda
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
    ):
        q_row_elems = q.stride(0)
        v_row_elems = v.stride(0)
        block_cols = 512
        grid = (num_tokens, triton.cdiv(max(q_row_elems, v_row_elems), block_cols))
        _zero_varlen_qkv_tail_kernel[grid](
            q,
            k,
            v,
            cu_seqlens,
            num_seqs,
            num_tokens,
            q_row_elems=q_row_elems,
            v_row_elems=v_row_elems,
            BLOCK_COLS=block_cols,
        )
        return
    padding = (
        torch.arange(num_tokens, device=q.device, dtype=cu_seqlens.dtype)
        >= cu_seqlens[-1]
    ).view(-1, 1, 1)
    q.masked_fill_(padding, 0)
    k.masked_fill_(padding, 0)
    v.masked_fill_(padding, 0)


def _zero_varlen_output_tail(
    output: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> None:
    """Zero unwritten bucket-tail rows `[cu_seqlens[-1]:]` of output in place."""
    num_tokens = output.size(0)
    num_seqs = cu_seqlens.size(0) - 1
    if num_tokens == 0 or num_seqs < 0:
        return
    if HAS_TRITON and output.is_cuda and output.is_contiguous():
        row_elems = output.stride(0)
        block_cols = 512
        grid = (num_tokens, triton.cdiv(row_elems, block_cols))
        _zero_varlen_tensor_tail_kernel[grid](
            output,
            cu_seqlens,
            num_seqs,
            num_tokens,
            row_elems=row_elems,
            BLOCK_COLS=block_cols,
        )
        return
    padding = (
        torch.arange(num_tokens, device=output.device, dtype=cu_seqlens.dtype)
        >= cu_seqlens[-1]
    ).view(-1, 1, 1)
    output.masked_fill_(padding, 0)


def fi_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    state_checkpoints: torch.Tensor | None = None,
    checkpoint_cu_starts: torch.Tensor | None = None,
    checkpoint_every_n_tokens: int = 0,
    use_cp: Literal["auto"] | bool = "auto",
    output: torch.Tensor | None = None,
    checkpoint_state_indices: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    output_state_indices: torch.Tensor | None = None,
    padded_varlen: bool = False,
):
    """With `state_indices`, `initial_state` is the state pool: sequence `i`
    reads row `state_indices[i]` and writes its final state in place, to row
    `output_state_indices[i]` when given (then a read row of -1 is the zero
    state). Set `padded_varlen` when the QKV buffers span a graph bucket
    and unused rows may be uninitialized; on SM90 this zeroes `q`, `k`, `v`
    tail rows in place before calling FlashInfer and zeroes `output` tail
    rows afterwards.
    """
    from flashinfer.gdn_prefill import (
        chunk_gated_delta_rule as chunk_gated_delta_rule_fi,
    )

    if use_qk_l2norm_in_kernel:
        q = l2norm_fwd(q)
        k = l2norm_fwd(k)

    # use flashinfer implementation
    q = q.squeeze(0).contiguous()
    k = k.squeeze(0).contiguous()
    v = v.squeeze(0).contiguous()

    if padded_varlen and current_platform.is_device_capability(90):
        assert cu_seqlens is not None
        # SM90 loads whole QKV tiles, including rows the fused conv did not
        # write. A NaN in those rows can contaminate live outputs and state.
        # TODO(flashinfer#10900): remove once the upstream SM90 kernel fix is
        # in the supported FlashInfer version and verified against padded tails.
        _zero_varlen_qkv_tail(q, k, v, cu_seqlens)

    g = g.squeeze(0).contiguous()
    beta = beta.squeeze(0).contiguous()
    if state_indices is None:
        fi_state, output_state = initial_state.to(torch.float32), None
    else:
        fi_state = output_state = initial_state
    # Like FlashInfer's own API, g is the already-exponentiated gate;
    # fused_post_conv_prep emits it directly (output_g_exp=True).
    fi_g = g.to(torch.float32)
    fi_beta = beta.to(torch.float32)
    # cu_seqlens goes through as is: FlashInfer accepts int32 and int64.
    result = chunk_gated_delta_rule_fi(
        q=q,
        k=k,
        v=v,
        g=fi_g,
        beta=fi_beta,
        initial_state=fi_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        output=output,
        output_state=output_state,
        state_checkpoints=state_checkpoints,
        checkpoint_cu_starts=checkpoint_cu_starts,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        use_cp=use_cp,
        state_indices=state_indices,
        backend="flashinfer",
        output_state_indices=output_state_indices,
        checkpoint_state_indices=checkpoint_state_indices,
    )
    # FlashInfer returns (output, state) when output_final_state=True,
    # or just output when output_final_state=False.
    # Unsqueeze back to 4D (1, L, H, D) to match fla output format
    output, final_state = result if output_final_state else (result, None)
    if padded_varlen:
        assert cu_seqlens is not None
        # Zero only unwritten bucket-tail rows [cu_seqlens[-1]:] so SM90's
        # TMA store past cu_seqlens[-1] and SM100's uninitialized tail rows
        # never contaminate downstream reductions (e.g. dynamic FP8 scales).
        _zero_varlen_output_tail(output, cu_seqlens)
    return output.unsqueeze(0), final_state


def _register_fla_prefill_warmup(vllm_config: VllmConfig) -> None:
    # Keeps the CDNA3-only module off other platforms.
    from vllm.third_party.flash_linear_attention.ops.cdna3 import (
        register_gdn_prefill_warmup,
    )

    text_config = vllm_config.model_config.hf_text_config
    num_v_heads = getattr(text_config, "linear_num_value_heads", None)
    num_k_heads = getattr(text_config, "linear_num_key_heads", None)
    head_k_dim = getattr(text_config, "linear_key_head_dim", None)
    head_v_dim = getattr(text_config, "linear_value_head_dim", None)
    if (
        num_v_heads is None
        or num_k_heads is None
        or head_k_dim is None
        or head_v_dim is None
    ):
        return
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    register_gdn_prefill_warmup(
        dtype=vllm_config.model_config.dtype,
        H=num_v_heads // tp_size,
        Hg=num_k_heads // tp_size,
        K=head_k_dim,
        V=head_v_dim,
    )


@CustomOp.register("chunk_gated_delta_rule")
class ChunkGatedDeltaRule(CustomOp):
    def __init__(self) -> None:
        super().__init__()
        vllm_config = get_current_vllm_config()
        backend, active_backend = _resolve_gdn_prefill_backend(vllm_config)
        self.gdn_prefill_backend = active_backend

        if backend in ("flashinfer", "cutedsl") and active_backend != backend:
            logger.warning_once(
                "GDN prefill backend '%s' is selected but cannot use this "
                "kernel on the current platform. Falling back to Triton/FLA.",
                backend,
            )
        _log_gdn_backend_decision(vllm_config, backend, active_backend)

        # On XPU "sycl" bypasses this module entirely (fused whole-layer op),
        # so the chunked prefill path stays on Triton/FLA.

        # FlyDSL runs the Triton/FLA prefill on steps that carry a checkpoint.
        if use_cdna3_launchers and (
            active_backend == "triton"
            or (
                active_backend == "aiter_flydsl"
                and vllm_config.cache_config.enable_prefix_caching
            )
        ):
            _register_fla_prefill_warmup(vllm_config)

        if active_backend == "flashinfer":
            self._forward_method = self.forward_cuda
        elif active_backend == "cutedsl":
            self._forward_method = self.forward_cutedsl
        elif active_backend == "aiter_flydsl":
            self._forward_method = self.forward_aiter_flydsl
        elif active_backend == "hip":
            self._forward_method = self.forward_hip
        else:
            self._forward_method = self.forward_native

    def forward_cuda(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        core_attn_out: torch.Tensor | None = None,
        aiter_prefill_metadata: object | None = None,
    ):
        # g is in log space in this dispatch layer (shared with the Triton/FLA
        # backends); FlashInfer takes exp(g), so exp here.
        g = torch.exp(g.to(torch.float32))
        o, final_state = fi_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        if core_attn_out is not None:
            o_flat = o.squeeze(0).reshape(-1)
            co_flat = core_attn_out.reshape(-1)
            co_flat[: o_flat.numel()].copy_(o_flat)
        return o, final_state

    def forward_native(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        core_attn_out: torch.Tensor | None = None,
        aiter_prefill_metadata: object | None = None,
    ):
        return fla_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            core_attn_out=core_attn_out,
        )

    def forward_cutedsl(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        core_attn_out: torch.Tensor | None = None,
        aiter_prefill_metadata: object | None = None,
    ):
        from vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl import (
            chunk_gated_delta_rule_cutedsl,
        )

        if use_qk_l2norm_in_kernel:
            q = l2norm_fwd(q)
            k = l2norm_fwd(k)

        assert cu_seqlens is not None
        assert chunk_indices is not None
        assert chunk_offsets is not None

        o, final_state = chunk_gated_delta_rule_cutedsl(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            core_attn_out=core_attn_out,
        )
        if not output_final_state:
            final_state = None
        return o, final_state

    def forward_aiter_flydsl(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        core_attn_out: torch.Tensor | None = None,
        aiter_prefill_metadata: object | None = None,
    ):
        o = None
        if core_attn_out is not None:
            # AITER writes its output stage straight into the buffer.
            assert core_attn_out.is_contiguous()
            o = core_attn_out.view(-1)[: v.numel()].view(v.shape)
        return rocm_aiter_ops.gdn_flydsl_prefill(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            aiter_prefill_metadata=aiter_prefill_metadata,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            o=o,
        )

    def forward_hip(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
        chunk_offsets: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        core_attn_out: torch.Tensor | None = None,
        aiter_prefill_metadata: object | None = None,
    ):
        if not is_hip_gdn_supported(q, v, cu_seqlens):
            return self.forward_native(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=initial_state,
                output_final_state=output_final_state,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                core_attn_out=core_attn_out,
            )

        if use_qk_l2norm_in_kernel:
            q = l2norm_fwd(q)
            k = l2norm_fwd(k)

        assert cu_seqlens is not None
        o, final_state = chunk_gdn_hip_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=k.shape[-1] ** -0.5,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
            core_attn_out=core_attn_out,
        )
        if not output_final_state:
            final_state = None
        return o, final_state


class QwenGDNAttentionMetadataBuilder(GDNAttentionMetadataBuilder):
    """Metadata builder for Qwen GDN supporting 1D varlen CUDAGraphMode.FULL."""

    @classmethod
    def _supports_update_block_table(cls) -> bool:
        return cls is QwenGDNAttentionMetadataBuilder

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> AttentionCGSupport:
        hf_text_config = vllm_config.model_config.hf_text_config
        if (
            cls is QwenGDNAttentionMetadataBuilder
            and current_platform.is_cuda()
            and (
                current_platform.is_device_capability(90)
                or current_platform.is_device_capability_family(100)
            )
            and hasattr(torch.ops._C, "gdn_prefill_conv")
            and _resolve_gdn_prefill_backend(vllm_config)[1] == "flashinfer"
            and vllm_config.model_config.dtype == torch.bfloat16
            and isinstance(kv_cache_spec, MambaSpec)
            and kv_cache_spec.dtypes[0] == torch.bfloat16
            and getattr(hf_text_config, "linear_key_head_dim", None) == 128
            and getattr(hf_text_config, "linear_value_head_dim", None) == 128
            and getattr(hf_text_config, "linear_conv_kernel_dim", None) == 4
            and getattr(hf_text_config, "hidden_act", None) in ("silu", "swish")
            and not envs.VLLM_BATCH_INVARIANT
            and vllm_config.speculative_config is None
            and not vllm_config.cache_config.use_replayssm
            and not vllm_config.cache_config.use_kda_recoverssm
        ):
            return AttentionCGSupport.ALWAYS
        return AttentionCGSupport.UNIFORM_BATCH


class QwenGDNAttentionBackend(GDNAttentionBackend):
    """GDN_ATTN for the Qwen layer, the only one made batch-invariant."""

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return current_platform.is_cuda()

    @classmethod
    def get_builder_cls(cls) -> type[GDNAttentionMetadataBuilder]:
        return QwenGDNAttentionMetadataBuilder


@PluggableLayer.register("qwen_gated_delta_net_attention")
class QwenGatedDeltaNetAttention(GatedDeltaNetAttention):
    def get_attn_backend(self) -> type[AttentionBackend]:
        return QwenGDNAttentionBackend

    def get_state_shape(
        self,
    ) -> tuple[tuple[int, ...], ...]:
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            self.tp_size,
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            self.conv_kernel_size,
            self.num_spec,
            self.cache_config.replayssm_buffer_len
            if self.cache_config.use_replayssm
            else None,
        )

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
            self.cache_config.use_replayssm,
        )

    def __init__(
        self,
        config: Qwen3NextConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
        gqa_interleaved_layout=False,
        reduce_results: bool = True,
        overlap_ba_proj: bool = False,
        fused_gdn_gated_rms_norm: (
            Callable[..., torch.Tensor | QuantizedActivation] | None
        ) = None,
        norm_eps: float | None = None,
        a_log_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(config, vllm_config, prefix)

        self.beta_scale = (
            2.0 if getattr(config, "linear_allow_neg_eigval", False) else 1.0
        )
        if self.beta_scale != 1.0 and current_platform.is_cpu():
            raise NotImplementedError("Scaled GDN beta requires the Triton kernels.")
        if norm_eps is not None:
            self.layer_norm_epsilon = norm_eps

        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.gqa_interleaved_layout = gqa_interleaved_layout
        self.gdn_xpu_backend: str | None = None
        self.qkvz_layout = "interleaved" if gqa_interleaved_layout else "flat"
        if current_platform.is_xpu():
            requested, gdn_xpu_backend = _resolve_gdn_prefill_backend(vllm_config)
            _log_gdn_backend_decision(vllm_config, requested, gdn_xpu_backend)
            self.gdn_xpu_backend = gdn_xpu_backend
            self._forward_method = self.forward_xpu
        elif current_platform.is_cpu():
            from vllm.model_executor.layers.mamba.ops.cpu.gdn_attention import (
                register_cpu_gdn_attention_ops,
            )

            register_cpu_gdn_attention_ops()
            self._forward_method = self.forward_cpu
        elif current_platform.is_rocm():
            self._forward_method = self.forward_hip
        else:
            self._forward_method = self.forward_cuda

        # QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = self.create_conv_proj(prefix)

        # projection of the input hidden states
        # Qwen3-Next and Qwen3.5 has a different qkv_proj layout,
        # we need to create qkvz_proj adaptively here.
        # When create_in_proj_qkvz is False (e.g. LoRA enabled in Qwen3.5),
        # in_proj_qkv and in_proj_z are created separately instead.
        self.in_proj_qkvz = self.create_qkvz_proj(
            hidden_size=self.hidden_size,
            key_dim=self.key_dim,
            value_dim=self.value_dim,
            quant_config=self.quant_config,
            prefix=f"{prefix}.in_proj_qkvz",
        )

        # ba_proj doesn't support blockwise fp8 quantization.
        # Qwen3-Next and Qwen3.5 have different in_proj_ba checkpoint
        # layouts, so we use a factory method to create the projection.
        self.in_proj_ba = self.create_ba_proj(
            hidden_size=self.hidden_size,
            num_v_heads=self.num_v_heads,
            quant_config=self.quant_config,
            prefix=f"{prefix}.in_proj_ba",
        )
        self.disable_tp_for_ba_proj = self.maybe_disable_tp(self.quant_config)
        # Opt-in, for callers outside torch.compile (compiled callers would need a
        # custom op or Dynamo stream tracing; not validated). Plain cuBLAS ba GEMM only:
        # FlashInfer GEMMs share a process-wide workspace. Off with ubatching and LoRA.
        self._ba_stream = None
        ba_method = getattr(self.in_proj_ba, "quant_method", None)
        if (
            overlap_ba_proj
            and current_platform.is_cuda()
            and isinstance(ba_method, UnquantizedLinearMethod)
            and ba_method._gemm_impl is cuda_unquantized_gemm
            and not vllm_config.parallel_config.use_ubatching
            and vllm_config.lora_config is None
        ):
            self._ba_stream = aux_stream()
            self._ba_events = (torch.cuda.Event(), torch.cuda.Event())

        # selective projection used to make dt, B and C input dependent

        # time step projection (discretization)
        # instantiate once and copy inv_dt in init_weights of PretrainedModel
        self.dt_bias = nn.Parameter(
            torch.ones(self.num_v_heads // self.tp_size),
        )
        self.A_log = nn.Parameter(
            torch.empty(
                divide(self.num_v_heads, self.tp_size),
                dtype=a_log_dtype,
            )
        )

        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(0)})
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        output_gate_type = getattr(config, "output_gate_type", "silu")
        if output_gate_type == "swish":
            output_gate_type = "silu"
        assert output_gate_type in ["silu", "swish", "sigmoid"], (
            f"unsupported {output_gate_type=}"
        )

        self.norm = RMSNormGated(
            self.head_v_dim,
            eps=self.layer_norm_epsilon,
            group_size=None,
            norm_before_gate=True,
            activation=output_gate_type,
            device=current_platform.current_device(),
        )

        self.out_proj = RowParallelLinear(
            self.value_dim,
            self.hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=reduce_results,
            quant_config=self.quant_config,
            prefix=f"{prefix}.out_proj",
        )

        self.chunk_gated_delta_rule = ChunkGatedDeltaRule()
        self.gdn_prefill_backend = self.chunk_gated_delta_rule.gdn_prefill_backend
        self._prefill_kernels_warmed_up = False
        self.use_aiter_fused_gdn_decode = False
        if GDN_AITER_FUSED_DECODE_AVAILABLE:
            reason = self._aiter_fused_gdn_decode_unsupported_reason(vllm_config)
            if reason is None:
                self.use_aiter_fused_gdn_decode = True
            else:
                logger.info_once(
                    "Not using the AITER fused GDN decode kernel: %s", reason
                )
        if self.use_aiter_fused_gdn_decode and self.conv1d.bias is None:
            # The fused kernel requires a conv bias.
            self.register_buffer(
                "_aiter_fused_conv_bias",
                self.conv1d.weight.new_zeros(self.conv1d.weight.shape[0]),
                persistent=False,
            )
        self.vllm_config = vllm_config
        # The FlashInfer, Triton/FLA and SYCL prefills emit mid-prefill states,
        # so a prefix-cache checkpoint needs no split prefill. SYCL writes them
        # straight into the cache, without the exporter. AITER FlyDSL's fused
        # prefill emits them too with an fp32 state; otherwise AITER FlyDSL
        # runs the Triton/FLA prefill for steps that carry a checkpoint.
        self._checkpoint_alignment: int | None = None
        if vllm_config.cache_config.enable_prefix_caching:
            if self.gdn_prefill_backend == "flashinfer":
                self._checkpoint_alignment = FLASHINFER_GDN_CHECKPOINT_ALIGNMENT
                # FlashInfer emits states at one stride for the whole batch,
                # the gcd of the offsets; keeping every offset on the
                # prefix-cache grid bounds the states emitted.
                self.requires_grid_checkpoint_alignment = True
            elif (
                self.gdn_prefill_backend in ("triton", "aiter_flydsl")
                and current_platform.is_cuda_alike()
            ):
                self._checkpoint_alignment = FLA_CHUNK_SIZE
            elif (
                current_platform.is_cpu()
                and vllm_config.model_config.dtype == torch.bfloat16
                and not self.num_spec
                and not self.cache_config.use_replayssm
            ):
                # The native kernel saves states on its chunk boundaries.
                self._checkpoint_alignment = FLA_CHUNK_SIZE
            elif self.gdn_prefill_backend == "sycl":
                from vllm._xpu_ops import SYCL_GDN_CHECKPOINT_ALIGNMENT

                self._checkpoint_alignment = SYCL_GDN_CHECKPOINT_ALIGNMENT
        if (
            self._checkpoint_alignment is not None
            and self.gdn_prefill_backend != "sycl"
            and not current_platform.is_cpu()
        ):
            self._max_num_batched_tokens = (
                vllm_config.scheduler_config.max_num_batched_tokens
            )
            self._checkpoint_exporter = MambaPrefillCheckpointExporter(
                state_len=self.conv_kernel_size - 1
            )
        # Decodes must take the same kernels with or without prefills alongside.
        self.enable_packed_recurrent_decode = (
            envs.VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE
            and self.beta_scale == 1.0
            and not envs.VLLM_BATCH_INVARIANT
        )
        # Off by default; the Qwen3.5 NVIDIA variant passes a fused gated RMS
        # norm that reads z strided from the packed qkvz projection and
        # returns the out_proj input: `out`, or a pre-quantized activation.
        self._fused_gdn_gated_rms_norm = fused_gdn_gated_rms_norm
        self.gdn_decode_kernel = envs.VLLM_GDN_DECODE_KERNEL.strip().lower()
        if self.gdn_decode_kernel == "cuda" and current_platform.is_cuda_alike():
            reason = self._fused_gdn_decode_unsupported_reason(vllm_config)
            if reason is not None:
                if "VLLM_GDN_DECODE_KERNEL" in os.environ:
                    raise ValueError(
                        f"VLLM_GDN_DECODE_KERNEL=cuda is not supported: {reason}"
                    )
                if self.speculative_config is not None:
                    logger.info_once(
                        "Falling back to the Triton GDN spec decode path: %s",
                        reason,
                    )
                self.gdn_decode_kernel = "triton"
        elif current_platform.is_cpu():
            self.gdn_decode_kernel = "CPU"
        elif current_platform.is_xpu():
            self.gdn_decode_kernel = "XPU"

        self.enable_fused_gdn_spec_decode = (
            self.gdn_decode_kernel == "cuda" and self.speculative_config is not None
        )
        if self.speculative_config is not None:
            logger.info_once("GDN spec decode kernel: %s", self.gdn_decode_kernel)
        # Cached-decode kernel (reuses the engine-level mamba_* flags). When
        # enabled, the GDN page adds the d/k/g rings and the int32 ring trackers
        # (ring_start, num_committed), and the non-spec decode branch decodes
        # through fused_recurrent_gated_delta_rule_replayssm. With speculative
        # decoding the verify window instead replays through
        # gdn_replayssm_verify, and the runner commits the ring trackers.
        self.use_replayssm = self.cache_config.use_replayssm
        self.use_replayssm_trackers = vllm_config.use_replayssm_trackers
        if envs.VLLM_BATCH_INVARIANT and (self.num_spec > 0 or self.use_replayssm):
            raise ValueError(
                "VLLM_BATCH_INVARIANT=1 does not support speculative decoding or "
                "ReplaySSM with GDN_ATTN layers."
            )
        if self.use_replayssm and (
            reason := self._replayssm_unsupported_reason(vllm_config, self.beta_scale)
        ):
            raise ValueError(f"GDN ReplaySSM {reason}")
        self.replayssm_buffer_len = (
            self.cache_config.replayssm_buffer_len if self.use_replayssm else None
        )

        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    @staticmethod
    def _replayssm_unsupported_reason(
        vllm_config: VllmConfig, beta_scale: float = 1.0
    ) -> str | None:
        if beta_scale != 1.0:
            return "does not support scaled beta (linear_allow_neg_eigval)"
        if vllm_config.num_speculative_tokens + 1 > 8:
            return "verifies at most 8 tokens per step (num_speculative_tokens <= 7)"
        if vllm_config.mamba_config.backend != MambaBackendEnum.TRITON:
            return "requires --mamba-backend triton"
        if vllm_config.mamba_config.enable_stochastic_rounding:
            return "does not support --enable-mamba-cache-stochastic-rounding"
        if vllm_config.cache_config.replayssm_buffer_len > GDN_MAX_BUFFER_LEN:
            return f"requires --replayssm-buffer-len <= {GDN_MAX_BUFFER_LEN}"
        return None

    def make_replayssm_materializer(
        self, layers: Sequence[Self], plan: ReplaySSMPlan
    ) -> Callable[[int], None]:
        # Per layer: the state's and the d, k and g rings' base pointers and
        # slot strides.
        tables: list[torch.Tensor] = []
        for idx in range(1, 5):
            states = [layer.kv_cache[idx] for layer in layers]
            tables += [_cuda_i64_ptrs(states), _cuda_i64_slot_strides(states)]
        state, d_ring, k_ring = self.kv_cache[1:4]
        state_dtype, ring_dtype = state.dtype, d_ring.dtype
        num_v_heads, head_v_dim, head_k_dim = state.shape[1:]
        num_k_heads, ring_buffer_len = k_ring.size(1), d_ring.size(2)
        logical_window = self.replayssm_buffer_len
        assert logical_window is not None

        def materialize(num_reqs: int) -> None:
            gdn_replayssm_materialize(
                *tables,
                *plan,
                num_reqs=num_reqs,
                state_dtype=state_dtype,
                ring_dtype=ring_dtype,
                num_k_heads=num_k_heads,
                num_v_heads=num_v_heads,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
                ring_buffer_len=ring_buffer_len,
                logical_window=logical_window,
            )

        return materialize

    def replayssm_prefilling_rows(
        self, attn_metadata: object, num_reqs: int
    ) -> torch.Tensor:
        assert isinstance(attn_metadata, GDNAttentionMetadata)
        # Speculative verify rows replay the rings; every other row ran the
        # prefill kernels, which rewrite the live checkpoint.
        masks = attn_metadata.spec_sequence_masks_cpu
        if masks is None:
            return torch.ones(num_reqs, dtype=torch.bool, device="cpu")
        return ~masks[:num_reqs]

    def _aiter_fused_gdn_decode_unsupported_reason(
        self, vllm_config: VllmConfig
    ) -> str | None:
        if self.cache_config.use_replayssm:
            return "ReplaySSM decodes through its own kernel"
        conv_state_dtype, recurrent_state_dtype = self.get_state_dtype()[:2]
        if (
            self.beta_scale != 1.0
            or self.head_k_dim != 128
            or self.head_v_dim != 128
            or self.num_v_heads % self.num_k_heads != 0
            or self.num_v_heads // self.num_k_heads not in (2, 3)
            or self.conv_kernel_size != 4
            or self.activation != "silu"
            or self.norm.activation != "silu"
            or vllm_config.model_config.dtype != torch.bfloat16
            or conv_state_dtype != torch.bfloat16
            or recurrent_state_dtype not in AITER_GDN_STATE_DTYPES
            # The kernel emits the normed output, so out_proj cannot quantize it.
            or not isinstance(self.out_proj.quant_method, UnquantizedLinearMethod)
            or self.speculative_config is not None
        ):
            return (
                "the fused AITER kernel requires a BF16 GDN model with K=V=128, "
                "unscaled beta, 2 or 3 value heads per key head, conv width 4, "
                "SiLU conv and gate "
                "activations, a BF16 convolution cache, a BF16 or FP32 recurrent "
                "state, an unquantized out_proj and no speculative decoding"
            )
        return None

    def get_cache_checkpoint_alignment(self) -> int | None:
        return self._checkpoint_alignment

    def get_prefill_chunk_alignment(self) -> int:
        # The FLA chunks start at each prefill chunk's first token.
        return FLA_CHUNK_SIZE if envs.VLLM_BATCH_INVARIANT else 1

    @functools.cached_property
    def _exports_checkpoints(self) -> bool:
        # Known only once every layer is built: a Mamba layer that cannot
        # checkpoint keeps the scheduler splitting the prefill instead.
        return get_mamba_prefill_checkpoint_alignment(self.vllm_config) is not None

    @functools.cached_property
    def _checkpoint_buffer_spec(self) -> tuple[tuple[int, ...], torch.dtype]:
        state_shape = (
            self.num_v_heads // self.tp_size,
            self.head_v_dim,
            self.head_k_dim,
        )
        if self.gdn_prefill_backend != "flashinfer":
            # One state per sequence, in the cache dtype.
            return (
                (self.vllm_config.scheduler_config.max_num_seqs, *state_shape),
                self.get_state_dtype()[1],
            )
        # Offsets on the grid emit at most one state per grid step of a batch.
        # Read lazily: the block size is final only after the model is built.
        # FlashInfer stores them in the dtype of the cache it updates.
        return (
            (
                cdiv(
                    self._max_num_batched_tokens,
                    get_mamba_prefill_checkpoint_grid(self.vllm_config),
                ),
                *state_shape,
            ),
            self.get_state_dtype()[1],
        )

    def _fused_gdn_decode_unsupported_reason(
        self, vllm_config: VllmConfig
    ) -> str | None:
        if self.cache_config.use_replayssm and self.speculative_config is not None:
            return "ReplaySSM verifies speculative tokens through its own kernel"
        conv_state_dtype, recurrent_state_dtype = self.get_state_dtype()[:2]
        if (
            self.beta_scale != 1.0
            or self.A_log.dtype != torch.float32
            or self.gqa_interleaved_layout
            or self.head_k_dim != 128
            or self.head_v_dim != 128
            or self.norm.activation not in ("silu", "sigmoid")
            or vllm_config.model_config.dtype != torch.bfloat16
            or conv_state_dtype != torch.bfloat16
            or recurrent_state_dtype not in FUSED_GDN_STATE_DTYPES
            or not current_platform.has_device_capability(80)
        ):
            return (
                "the fused CUDA kernel requires a BF16 GDN model with "
                "K=V=128, SiLU or sigmoid gating, non-interleaved GQA "
                "layout, unscaled beta, FP32 A_log, BF16 convolution cache, "
                "FP16, BF16 or FP32 recurrent "
                "state, and a GPU with compute capability 8.0+"
            )
        if not supports_fused_mtp_decode():
            return "torch.ops._C.fused_gdn_decode_post_conv_mtp is not built"
        return None

    def create_conv_proj(self, prefix: str) -> ColumnParallelLinear:
        conv = ColumnParallelLinear(
            input_size=self.conv_kernel_size,
            output_size=self.conv_dim,
            bias=False,
            prefix=f"{prefix}.conv1d",
        )
        conv.weight.data = conv.weight.data.unsqueeze(1)
        query_key_settings = (self.key_dim, 0, False)
        value_settings = (self.value_dim, 0, False)

        conv.weight.weight_loader = mamba_v2_sharded_weight_loader(
            [
                query_key_settings,
                query_key_settings,
                value_settings,
            ],
            self.tp_size,
            self.tp_rank,
        )

        return conv

    def create_qkvz_proj(
        self,
        hidden_size: int,
        key_dim: int,
        value_dim: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> MergedColumnParallelLinear:
        # When gqa_interleaved_layout=True (Qwen3-Next), qkvz weights are
        # stored as a single fused tensor with interleaved GQA layout, so we
        # use one output shard to preserve the interleaving across TP ranks.
        # When gqa_interleaved_layout=False (Qwen3.5), the checkpoint has
        # separate q, k, v, z weights, so we use 4 independent output sizes.
        output_sizes = (
            [sum((key_dim, key_dim, value_dim, value_dim))]
            if self.gqa_interleaved_layout
            else [key_dim, key_dim, value_dim, value_dim]
        )
        return MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=output_sizes,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
        )

    def create_ba_proj(
        self,
        hidden_size: int,
        num_v_heads: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> nn.Module:
        # When gqa_interleaved_layout=True (Qwen3-Next), in_proj_ba is stored
        # as a single fused weight [b_g0, a_g0, b_g1, a_g1, ...] interleaved
        # by key-head group; a single output shard preserves this across TP.
        # When gqa_interleaved_layout=False (Qwen3.5), in_proj_b and in_proj_a
        # are separate checkpoint weights, so we use 2 independent output sizes.
        output_sizes = (
            [num_v_heads * 2] if self.gqa_interleaved_layout else [num_v_heads] * 2
        )
        return MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=output_sizes,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
            disable_tp=self.maybe_disable_tp(quant_config),
        )

    def maybe_disable_tp(self, quant_config: QuantizationConfig | None) -> bool:
        """Whether to replicate ba_proj instead of TP-sharding it.

        Marlin requires output_size_per_partition >= MIN_THREAD_N=64, which
        the Qwen3.5 non-interleaved [num_v_heads]*2 layout violates at TP>=2
        (e.g. num_v_heads=64, TP=4 -> 16). Replicating the projection keeps
        each rank above the Marlin threshold; forward() then slices b/a to
        the local TP partition. Qwen3-Next's interleaved [num_v_heads*2]
        layout is unaffected and stays TP-sharded.

        See https://github.com/vllm-project/vllm/issues/35924
        """
        return (
            current_platform.is_cuda()
            and not self.gqa_interleaved_layout
            and isinstance(quant_config, (AutoAWQConfig, AutoGPTQConfig, INCConfig))
        )

    def split_ba(self, ba: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, a = ba.chunk(2, dim=-1)
        if self.disable_tp_for_ba_proj and self.tp_size > 1:
            # ba_proj is replicated for Marlin; slice b/a to local TP rank.
            ba_chunk = self.num_v_heads // self.tp_size
            ba_start = self.tp_rank * ba_chunk
            b = b[:, ba_start : ba_start + ba_chunk]
            a = a[:, ba_start : ba_start + ba_chunk]
        return b, a

    def fix_query_key_value_ordering(
        self,
        mixed_qkvz: torch.Tensor,
        mixed_ba: torch.Tensor,
    ):
        """Derives `query`, `key` and `value` tensors from `mixed_qkvzba`."""
        new_tensor_shape_qkvz = mixed_qkvz.size()[:-1] + (
            self.num_k_heads // self.tp_size,
            (
                self.head_k_dim
                + self.head_k_dim
                + (self.head_v_dim + self.head_v_dim)
                * self.num_v_heads
                // self.num_k_heads
            ),
        )
        new_tensor_shape_ba = mixed_ba.size()[:-1] + (
            self.num_k_heads // self.tp_size,
            2 * self.num_v_heads // self.num_k_heads,
        )

        mixed_qkvz = mixed_qkvz.view(*new_tensor_shape_qkvz)
        mixed_ba = mixed_ba.view(*new_tensor_shape_ba)

        split_arg_list_qkvz = [
            self.head_k_dim,
            self.head_k_dim,
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
        ]
        split_arg_list_ba = [
            self.num_v_heads // self.num_k_heads,
            self.num_v_heads // self.num_k_heads,
        ]

        # [b, sq, ng, (hn + hn + np/ng * hn + np/ng + np/ng)]
        # --> [b, sq, ng, hn], [b, sq, ng, hn], [b, sq, ng, np/ng * hn],
        #  [b, sq, ng, np/ng * hn], [b, sq, ng, np/ng], [b, sq, ng, np/ng]
        (query, key, value, z) = torch.split(mixed_qkvz, split_arg_list_qkvz, dim=2)
        (b, a) = torch.split(mixed_ba, split_arg_list_ba, dim=2)

        # [b, sq, ng, np/ng * hn] -> [b, sq, np, hn]
        value = value.reshape(value.size(0), -1, self.head_v_dim)
        z = z.reshape(z.size(0), -1, self.head_v_dim)
        b = b.reshape(b.size(0), self.num_v_heads // self.tp_size)
        a = a.reshape(a.size(0), self.num_v_heads // self.tp_size)

        return query, key, value, z, b, a

    @torch.compile(fullgraph=True)
    def prepare_gdn_attention_core_inputs(
        self,
        mixed_qkvz: torch.Tensor,
        mixed_ba: torch.Tensor,
        num_tokens: int,
    ):
        """Derives mixed_qkv, z, b, a from projected qkvz/ba for the GDN custom op.

        For gqa_interleaved_layout (Qwen3-Next): unpack the interleaved
        [ng, (hk + hk + np/ng*hv + np/ng*hv)] layout into contiguous qkv.
        For non-interleaved layout (Qwen3.5): simple split along last dim.
        """
        if not self.gqa_interleaved_layout:
            # Qwen3.5: weights are in [q, k, v, z] order
            assert num_tokens == mixed_qkvz.shape[0]
            qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
            z_size = self.value_dim // self.tp_size
            mixed_qkv, z_flat = mixed_qkvz.split([qkv_size, z_size], dim=-1)
            n = mixed_qkvz.shape[0]
            z_out = z_flat.reshape(n, -1, self.head_v_dim)
            b, a = mixed_ba.chunk(2, dim=-1)
            return mixed_qkv, z_out, b, a

        # Qwen3-Next: interleaved GQA layout
        base_shape_qkvz = mixed_qkvz.size()[:-1]
        base_shape_ba = mixed_ba.size()[:-1]
        ng = self.num_k_heads // self.tp_size

        new_tensor_shape_qkvz = base_shape_qkvz + (
            ng,
            (
                self.head_k_dim
                + self.head_k_dim
                + (self.head_v_dim + self.head_v_dim)
                * self.num_v_heads
                // self.num_k_heads
            ),
        )
        new_tensor_shape_ba = base_shape_ba + (
            ng,
            2 * self.num_v_heads // self.num_k_heads,
        )

        mixed_qkvz = mixed_qkvz.view(*new_tensor_shape_qkvz)
        mixed_ba = mixed_ba.view(*new_tensor_shape_ba)

        split_arg_list_qkvz = [
            self.head_k_dim,
            self.head_k_dim,
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
        ]
        split_arg_list_ba = [
            self.num_v_heads // self.num_k_heads,
            self.num_v_heads // self.num_k_heads,
        ]

        (query, key, value, z) = torch.split(mixed_qkvz, split_arg_list_qkvz, dim=-1)
        (b, a) = torch.split(mixed_ba, split_arg_list_ba, dim=-1)

        mixed_qkv_logical = torch.cat(
            [
                query.reshape(num_tokens, -1),
                key.reshape(num_tokens, -1),
                value.reshape(num_tokens, -1),
            ],
            dim=-1,
        )

        # The split above produces non-contiguous views into the interleaved
        # buffer.  Concatenating everything into a single flat tensor forces a
        # contiguous copy, then slicing back out gives contiguous q/k/v/z/b/a
        # tensors that downstream kernels require.  Doing this in one cat+slice
        # keeps torch.compile in a single Triton graph instead of emitting
        # separate copy kernels per tensor.  The original code used
        # rearrange(...).contiguous() on each tensor individually.
        fused = torch.cat(
            [
                mixed_qkv_logical.reshape(-1),
                z.reshape(-1),
                b.reshape(-1),
                a.reshape(-1),
            ],
            dim=0,
        )

        curr = 0
        qkv_numel = mixed_qkv_logical.numel()
        z_numel = z.numel()
        b_numel = b.numel()
        a_numel = a.numel()

        mixed_qkv_out = fused[curr : curr + qkv_numel].view(num_tokens, -1)
        curr += qkv_numel

        z_out = fused[curr : curr + z_numel].view(
            num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim
        )
        curr += z_numel

        b_out = fused[curr : curr + b_numel].view(
            num_tokens, self.num_v_heads // self.tp_size
        )
        curr += b_numel

        a_out = fused[curr : curr + a_numel].view(
            num_tokens, self.num_v_heads // self.tp_size
        )

        return mixed_qkv_out, z_out, b_out, a_out

    def rearrange_mixed_qkv(self, mixed_qkv):
        """Split packed qkv into contiguous (1, seq, heads, dim) tensors.

        The original code used `rearrange(x, "l (h d) -> 1 l h d", d=...)`
        followed by `.contiguous()` on each tensor.  This version flattens
        all three splits into a single buffer via `torch.cat` so that
        torch.compile emits one Triton copy kernel instead of three separate
        contiguous() calls.
        """
        if mixed_qkv is None:
            return None, None, None

        seq_len = mixed_qkv.shape[0]
        q_dim = self.key_dim // self.tp_size
        k_dim = self.key_dim // self.tp_size
        v_dim = self.value_dim // self.tp_size

        query, key, value = torch.split(mixed_qkv, [q_dim, k_dim, v_dim], dim=-1)

        fused = torch.cat(
            [query.reshape(-1), key.reshape(-1), value.reshape(-1)], dim=0
        )

        q_size = seq_len * q_dim
        k_size = seq_len * k_dim

        q_contig = fused[0:q_size]
        k_contig = fused[q_size : q_size + k_size]
        v_contig = fused[q_size + k_size :]

        query = q_contig.view(1, seq_len, -1, self.head_k_dim)
        key = k_contig.view(1, seq_len, -1, self.head_k_dim)
        value = v_contig.view(1, seq_len, -1, self.head_v_dim)

        return query, key, value

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self._forward_method(hidden_states)

    def _output_projection(
        self,
        core_attn_out: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        """Part 3: RMSNormGated + output linear projection.

        The RMSNormGated + quant sequence is eligible for fusion
        by the compilation pass when fuse_norm_quant is enabled.
        """
        core_attn_out = self.norm(core_attn_out, z)
        output, _ = self.out_proj(core_attn_out.flatten(-2))
        return output

    def forward_hip(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """ROCm forward using AITER Triton fused projection+attention when
        available, otherwise falling back to the generic CUDA path."""
        if (
            GDN_AITER_TRITON_AVAILABLE
            and self.beta_scale == 1.0
            and not self.enable_fused_gdn_spec_decode
        ):
            num_tokens = hidden_states.size(0)
            projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
            projected_states_ba, _ = self.in_proj_ba(hidden_states)
            projected_states_qkvz = projected_states_qkvz.view(num_tokens, -1)
            projected_states_ba = projected_states_ba.view(num_tokens, -1)
            core_attn_out = torch.empty(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            if self.use_aiter_fused_gdn_decode:
                torch.ops.vllm.qwen_gdn_attention_core_fused_norm_rocm(
                    projected_states_qkvz,
                    projected_states_ba,
                    core_attn_out,
                    layer_name=_encode_layer_name(self.prefix),
                )
                output, _ = self.out_proj(core_attn_out.flatten(-2))
                return output
            z_out = torch.empty(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=projected_states_qkvz.dtype,
                device=projected_states_qkvz.device,
            )

            torch.ops.vllm.qwen_gdn_attention_core(
                projected_states_qkvz,
                projected_states_ba,
                z_out,
                core_attn_out,
                layer_name=_encode_layer_name(self.prefix),
                use_aiter=True,
            )

            if self.gqa_interleaved_layout:
                z = z_out
            else:
                # Flat [q, k, v, z] layout: read z in place, so prefill does
                # not copy it into z_out.
                qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
                z = projected_states_qkvz[:, qkv_size:].view(
                    num_tokens, -1, self.head_v_dim
                )
            return self._output_projection(core_attn_out, z)
        else:
            return self.forward_cuda(hidden_states)

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        qkvz_input: QuantizedActivation | None = None,
        *,
        output_projection: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Forward pass with three parts:
        1. Input projection
        2. Core attention (custom op)
        3. Output projection

        `qkvz_input`, if given, is `hidden_states` pre-quantized for
        in_proj_qkvz; in_proj_ba still reads `hidden_states`.
        `output_projection` replaces the BF16 projection after fused gated norm.
        """
        num_tokens = hidden_states.size(0)
        # ============================================================
        # Part 1: Input Projection
        # ============================================================
        qkvz_in = hidden_states if qkvz_input is None else qkvz_input
        if self._ba_stream is None:
            mixed_qkvz, _ = self.in_proj_qkvz(qkvz_in)
            ba, _ = self.in_proj_ba(hidden_states)
        else:
            # Hide the tiny ba GEMM on the aux stream. Only under CUDA graph
            # capture: eagerly the stream switch costs more host time than it
            # saves. ba is enqueued first (aux-first order); qkvz-first
            # regressed block-FP8 qkvz from ~100 tokens.
            start, done = self._ba_events
            mixed_qkvz, (ba,) = execute_in_parallel(
                lambda: self.in_proj_qkvz(qkvz_in)[0],
                [lambda: self.in_proj_ba(hidden_states)[0]],
                start,
                [done],
                [self._ba_stream],
                enable=num_tokens <= _BA_PROJ_OVERLAP_MAX_TOKENS
                and torch.cuda.is_current_stream_capturing(),
            )

        use_fused_gdn_spec_decode = (
            self.enable_fused_gdn_spec_decode
            and hidden_states.dtype == torch.bfloat16
            and self.norm.weight.dtype in (torch.bfloat16, torch.float32)
        )
        if use_fused_gdn_spec_decode:
            # Uninitialized like the non-fused path below.
            core_attn_out = torch.empty(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(
                mixed_qkvz,
                ba,
                core_attn_out,
                layer_name=_encode_layer_name(self.prefix),
            )
            if output_projection is not None:
                return output_projection(core_attn_out.flatten(-2))
            output, _ = self.out_proj(core_attn_out.flatten(-2))
            return output

        if self.gqa_interleaved_layout:
            # Qwen3-Next: unpack the interleaved GQA layout
            query, key, value, z, b, a = self.fix_query_key_value_ordering(
                mixed_qkvz, ba
            )
            query, key, value = map(
                lambda x: rearrange(x, "l p d -> l (p d)"), (query, key, value)
            )
            mixed_qkv = torch.cat((query, key, value), dim=-1)
        else:
            # Qwen3.5: weights are already in [q, k, v, z] and [b, a] order
            qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
            z_size = self.value_dim // self.tp_size
            mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
            if self._fused_gdn_gated_rms_norm is None:
                z = z.reshape(z.size(0), -1, self.head_v_dim)
            b, a = self.split_ba(ba)

        # ============================================================
        # Part 2: Core Attention (Custom Op)
        # ============================================================
        # Uninitialized like the other attention backends: _forward_core
        # writes every row up to num_actual_tokens. Padding rows behind it
        # are only read by row-wise ops and never reach sampled outputs.
        core_attn_out = torch.empty(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        # b/a may stay strided chunk views of ba: the packed decode, prefill
        # (fused_post_conv_prep) and ROCm fallback kernels consume row strides
        # directly, and fused_sigmoid_gating_delta_rule_update contiguous()
        # internally where needed.
        torch.ops.vllm.qwen_gdn_attention_core(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            layer_name=_encode_layer_name(self.prefix),
        )

        if (
            self._fused_gdn_gated_rms_norm is not None
            and not self.gqa_interleaved_layout
        ):
            out2d = core_attn_out.view(num_tokens, -1)
            out_proj_input = self._fused_gdn_gated_rms_norm(
                x=out2d,
                z=z,
                weight=self.norm.weight,
                out=out2d,
                out_proj=self.out_proj,
                eps=self.norm.eps,
                num_v_heads=self.num_v_heads // self.tp_size,
                head_v_dim=self.head_v_dim,
                norm_before_gate=self.norm.norm_before_gate,
                activation=self.norm.activation,
            )
            if output_projection is not None:
                assert isinstance(out_proj_input, torch.Tensor)
                return output_projection(out_proj_input)
            output, _ = self.out_proj(out_proj_input)
            return output

        # ============================================================
        # Part 3: Output Projection
        # ============================================================
        assert output_projection is None
        return self._output_projection(core_attn_out, z)

    def forward_xpu(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass with three parts:
        1. Input projection
        2. Core attention (custom op, SYCL or Triton per --gdn-prefill-backend)
        3. Output projection
        """
        num_tokens = hidden_states.size(0)

        # ============================================================
        # Part 1: Input Projection
        # ============================================================
        projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
        projected_states_ba, _ = self.in_proj_ba(hidden_states)

        # ============================================================
        # Part 2: Core Attention
        # ============================================================
        core_attn_out = torch.zeros(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        if self.gdn_xpu_backend == "triton":
            # Triton consumes unpacked q/k/v/z/b/a; the SYCL op unpacks
            # internally and takes the raw projections instead.
            mixed_qkv, z, b, a = self.prepare_gdn_attention_core_inputs(
                projected_states_qkvz, projected_states_ba, num_tokens
            )
            torch.ops.vllm.qwen_gdn_attention_core(
                mixed_qkv,
                b.contiguous(),
                a.contiguous(),
                core_attn_out,
                layer_name=_encode_layer_name(self.prefix),
            )
        else:
            z = torch.empty_like(core_attn_out)
            torch.ops.vllm.gdn_attention_core_xpu(
                core_attn_out,
                z,
                projected_states_qkvz,
                projected_states_ba,
                self.prefix,
            )

        # ============================================================
        # Part 3: Output Projection
        # ============================================================
        return self._output_projection(core_attn_out, z)

    def forward_cpu(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        assert not hasattr(self, "in_proj_qkv"), "lora isn't supported on CPU."

        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)

        if self.gqa_interleaved_layout:
            # Qwen3-Next: unpack the interleaved GQA layout
            query, key, value, z, b, a = self.fix_query_key_value_ordering(
                mixed_qkvz, ba
            )
            query, key, value = map(
                lambda x: rearrange(x, "l p d -> l (p d)"), (query, key, value)
            )
            mixed_qkv = torch.cat((query, key, value), dim=-1)
        else:
            # Qwen3.5: weights are already in [q, k, v, z] and [b, a] order
            qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
            z_size = self.value_dim // self.tp_size
            mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
            z = z.reshape(z.size(0), -1, self.head_v_dim)
            b, a = ba.chunk(2, dim=-1)

        num_tokens = hidden_states.size(0)
        core_attn_out = torch.zeros(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        torch.ops.vllm.cpu_gdn_attention_core(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            _encode_layer_name(self.prefix),
        )

        return self._output_projection(core_attn_out, z)

    def _warmup_prefill_kernels(self, qkv_or_qkvz: torch.Tensor, v_dim: int) -> None:
        """Warm up GDN prefill kernels during V1 profiling.

        During V1 profile runs, `_forward_core` returns early because
        `attn_metadata` is `None`, so the autotuned kernels used by
        `chunk_gated_delta_rule` (e.g. `solve_tril`,
        `chunk_scaled_dot_kkt`) are never invoked.  After profiling,
        vLLM allocates KV cache using most of the remaining GPU memory.
        When the first real inference triggers the autotuner it OOMs
        because there is not enough memory left for benchmarking.

        This method runs minimal forward passes through
        `chunk_gated_delta_rule` with small dummy tensors to force
        autotuning while GPU memory is still plentiful.  The autotuner
        results are cached globally, so only the first layer incurs
        actual benchmarking cost.

        All kernels including `chunk_fwd_kernel_o` now use a fixed
        `BT = chunk_size` (64).  A single warmup pass with T = 64
        is sufficient to populate the autotuner cache.

        The decode path uses `gdn_aiter_fused_rearrange_sigmoid_gated_delta_rule`
        which has fixed kernel parameters (no autotuning), so only the
        prefill (chunked) path needs warming up.
        """
        if self._prefill_kernels_warmed_up:
            return
        self._prefill_kernels_warmed_up = True
        if self._exports_checkpoints:
            # Size the workspace while profiling; it is locked afterwards.
            current_workspace_manager().get_simultaneous(self._checkpoint_buffer_spec)

        device = qkv_or_qkvz.device
        dtype = qkv_or_qkvz.dtype
        num_k_heads = self.num_k_heads // self.tp_size
        num_v_heads = self.num_v_heads // self.tp_size
        # get_state_dtype() is (conv, ssm[, d, k, g]); we only need the ssm dtype.
        state_dtype = self.get_state_dtype()[1]

        # All kernels use BT = chunk_size, so a single pass with T = chunk_size
        # is sufficient to populate every autotuner cache. Mirror the real
        # prefill path here: build q/k/v/g/beta via fused_post_conv_prep and
        # then run chunk_gated_delta_rule with in-kernel L2 norm disabled.
        T = FLA_CHUNK_SIZE
        dummy_mixed_qkv = torch.randn(
            T, qkv_or_qkvz.shape[-1] - v_dim, device=device, dtype=dtype
        )
        dummy_a = torch.randn(T, num_v_heads, device=device, dtype=dtype)
        dummy_b = torch.randn(T, num_v_heads, device=device, dtype=dtype)
        q, k, v, g, beta = fused_post_conv_prep(
            conv_output=dummy_mixed_qkv,
            a=dummy_a,
            b=dummy_b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            num_k_heads=num_k_heads,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            apply_l2norm=True,
            output_g_exp=False,
            beta_scale=self.beta_scale,
        )
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)
        g = g.unsqueeze(0)
        beta = beta.unsqueeze(0)
        state = torch.zeros(
            1,
            num_v_heads,
            self.head_v_dim,
            self.head_k_dim,
            device=device,
            dtype=state_dtype,
        )
        cu_seqlens = torch.tensor([0, T], device=device, dtype=torch.int32)

        # CuteDSL kernels require metadata
        chunk_indices = None
        chunk_offsets = None
        aiter_prefill_metadata = None
        if self.gdn_prefill_backend == "cutedsl":
            from vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl import (
                prepare_metadata_cutedsl,
            )

            chunk_indices, chunk_offsets = prepare_metadata_cutedsl(cu_seqlens, T)
        elif self.gdn_prefill_backend == "aiter_flydsl":
            aiter_prefill_metadata = rocm_aiter_ops.build_gdn_flydsl_prefill_metadata(
                [T],
                cu_seqlens=cu_seqlens,
            )

        try:
            self.chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=state,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
                use_qk_l2norm_in_kernel=False,
                aiter_prefill_metadata=aiter_prefill_metadata,
            )
            if self.gdn_prefill_backend == "flashinfer":
                self._warmup_flashinfer_prefill_variants(q, k, v, g, beta, state)
            elif self._exports_checkpoints:
                # Storing checkpoints is a kernel variant of its own.
                (checkpoint_state,) = current_workspace_manager().get_simultaneous(
                    self._checkpoint_buffer_spec
                )
                fla_chunk_gated_delta_rule(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    initial_state=state,
                    output_final_state=True,
                    cu_seqlens=cu_seqlens,
                    use_qk_l2norm_in_kernel=False,
                    checkpoint_state=checkpoint_state[:1],
                    checkpoint_offsets=torch.zeros(1, device=device, dtype=torch.int32),
                )
        except Exception:
            logger.warning(
                "GDN prefill kernel warmup (T=%d) failed for "
                "layer %s. First inference may OOM due to "
                "autotuner.",
                T,
                self.prefix,
                exc_info=True,
            )
        else:
            logger.debug(
                "GDN prefill kernel warmup (T=%d) completed for layer %s",
                T,
                self.prefix,
            )
        finally:
            del (
                dummy_mixed_qkv,
                q,
                k,
                v,
                dummy_a,
                dummy_b,
                g,
                beta,
                state,
                cu_seqlens,
                chunk_indices,
                chunk_offsets,
                aiter_prefill_metadata,
            )

        torch.accelerator.empty_cache()

    def _warmup_flashinfer_prefill_variants(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
    ) -> None:
        """Compile every FlashInfer GDN prefill kernel a batch can dispatch to.

        FlashInfer builds separate kernels for its context-parallel route (few
        sequences) and its regular route, each with and without checkpoint
        output. A single sequence under `use_cp="auto"` takes the CP route
        wherever the heuristic can pick it; `use_cp=False` forces the other,
        which serving runs with and without separate write rows (see
        _forward_flashinfer_prefill).
        """
        # g arrives in log space (from _warmup_prefill_kernels); FlashInfer
        # takes exp(g).
        g = torch.exp(g.to(torch.float32))
        # Checkpoints with and without slots compile separately.
        checkpoint_configs: list[tuple[torch.Tensor | None, ...]] = [(None, None)]
        if self._exports_checkpoints:
            (state_checkpoints,) = current_workspace_manager().get_simultaneous(
                self._checkpoint_buffer_spec
            )
            buffer = state_checkpoints[:1]
            slots = torch.zeros(1, device=q.device, dtype=torch.int64)
            checkpoint_configs += [(buffer, None), (buffer, slots)]
        cu_seqlens = torch.tensor([0, q.shape[1]], device=q.device, dtype=torch.int32)
        checkpoint_cu_starts = torch.tensor([0, 1], device=q.device)
        # A one-slot pool, indexed like serving's int32 block-table slots.
        state_indices = torch.zeros(1, device=q.device, dtype=torch.int32)
        for use_cp, write_indices, (state_checkpoints, slots) in itertools.product(
            ("auto", False), (None, state_indices), checkpoint_configs
        ):
            # Write rows rule out CP, and checkpoint slots come with them.
            if (use_cp and write_indices is not None) or (
                write_indices is None and slots is not None
            ):
                continue
            has_checkpoint = state_checkpoints is not None
            fi_chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=state,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=False,
                use_cp=use_cp,
                state_checkpoints=state_checkpoints,
                checkpoint_cu_starts=checkpoint_cu_starts if has_checkpoint else None,
                checkpoint_every_n_tokens=q.shape[1] if has_checkpoint else 0,
                checkpoint_state_indices=slots,
                state_indices=state_indices,
                output_state_indices=write_indices,
            )

    def _warm_flydsl_prefill(
        self, conv_state: torch.Tensor, conv_weights: torch.Tensor
    ) -> None:
        """Compile AITER's FlyDSL prefill convolution and fused GDN prefill on
        the first eager call with metadata (a warm-up step before graph
        capture), so the first prefill does not compile them. Profile runs
        cannot: the convolution's compile key holds the cache's state strides.
        Variants: one or two channels a thread (under / from 8192 tokens), and
        a 16 / 32 wide V slice (one / several sequences)."""
        key = (
            tuple(conv_state.stride()),
            tuple(conv_weights.shape),
            tuple(conv_weights.stride()),
            conv_state.dtype,
            self.num_k_heads // self.tp_size,
            self.num_v_heads // self.tp_size,
        )
        if key in _FLYDSL_PREFILL_WARMED or torch.cuda.is_current_stream_capturing():
            return
        _FLYDSL_PREFILL_WARMED.add(key)
        device = conv_state.device
        try:
            flydsl_conv = _flydsl_causal_conv1d_prefill()
            if flydsl_conv is not None and conv_state.dtype == conv_weights.dtype:
                dim = conv_weights.shape[0]
                for tokens in (64, 8192):
                    x = torch.zeros(tokens, dim, dtype=conv_state.dtype, device=device)
                    # A padded slot (the default pad id, -1): compiles and
                    # launches, touches no state.
                    flydsl_conv(
                        x.transpose(0, 1),
                        conv_weights,
                        self.conv1d.bias,
                        conv_state,
                        torch.tensor([0, tokens], dtype=torch.int32, device=device),
                        [tokens],
                        cache_indices=torch.full(
                            (1,), -1, dtype=torch.int32, device=device
                        ),
                        has_initial_state=torch.zeros(
                            1, dtype=torch.bool, device=device
                        ),
                        activation=self.activation,
                    )
            if self.gdn_prefill_backend != "aiter_flydsl":
                return
            hk = self.num_k_heads // self.tp_size
            hv = self.num_v_heads // self.tp_size
            for seqs in (1, 2):
                tokens = FLA_CHUNK_SIZE * seqs
                q = torch.zeros(
                    1, tokens, hk, self.head_k_dim, dtype=torch.bfloat16, device=device
                )
                v = torch.zeros(
                    1, tokens, hv, self.head_v_dim, dtype=torch.bfloat16, device=device
                )
                g = torch.zeros(1, tokens, hv, dtype=torch.float32, device=device)
                pool = torch.zeros(
                    seqs,
                    hv,
                    self.head_v_dim,
                    self.head_k_dim,
                    dtype=torch.bfloat16,
                    device=device,
                )
                fused_prefill = _aiter_gdn_fused_prefill(q, q, v, g, g, pool)
                if fused_prefill is None:
                    break
                cu_seqlens = torch.arange(
                    0, tokens + 1, FLA_CHUNK_SIZE, dtype=torch.int32, device=device
                )
                _run_gdn_fused_prefill(fused_prefill, q, q, v, g, g, pool, cu_seqlens)
                if (
                    self._exports_checkpoints
                    and self.get_state_dtype()[1] == torch.float32
                ):
                    # Storing checkpoints is a kernel variant of its own.
                    (checkpoint_state,) = current_workspace_manager().get_simultaneous(
                        self._checkpoint_buffer_spec
                    )
                    _run_gdn_fused_prefill(
                        fused_prefill,
                        q,
                        q,
                        v,
                        g,
                        g,
                        pool,
                        cu_seqlens,
                        track_state=checkpoint_state[:seqs],
                        track_chunk_idx=torch.full(
                            (seqs,), -1, dtype=torch.int32, device=device
                        ),
                    )
        except Exception:
            logger.warning(
                "FlyDSL GDN prefill warm-up failed for layer %s; the first "
                "prefill compiles its kernels.",
                self.prefix,
                exc_info=True,
            )

    def _forward_core_rocm(
        self,
        qkvz: torch.Tensor,
        ba: torch.Tensor,
        z_out: torch.Tensor | None,
        core_attn_out: torch.Tensor,
    ):
        """ROCm AITER fast path: conv1d + recurrent attention from packed
        qkvz/ba layout.

        For decode-only (no spec, no prefill) batches, dispatches directly to
        `_forward_core_decode_aiter`. Otherwise unpacks the packed layout and
        falls through to `_forward_core`.

        Args:
            qkvz: packed [q, k, v, z] projection (num_tokens, qkvz_dim)
            ba:   packed [b, a] gating vectors    (num_tokens, 2*num_heads)
            z_out: **output** buffer for z        (num_tokens, num_heads,
                   head_dim); mutated in-place. `None` if and only if the layer
                   uses the fused AITER kernel (`use_aiter_fused_gdn_decode`): the gated
                   RMSNorm is then applied too and `core_attn_out` receives the
                   normed output.
            core_attn_out: Pre-allocated output buffer for attention results.

        """
        assert (z_out is None) == self.use_aiter_fused_gdn_decode
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata

        attn_metadata = None
        if isinstance(attn_metadata_raw, dict):
            attn_metadata = attn_metadata_raw.get(self.prefix)
        if attn_metadata is None:
            v_dim = core_attn_out.shape[-1] * core_attn_out.shape[-2]
            self._warmup_prefill_kernels(qkvz, v_dim)
            return

        assert isinstance(attn_metadata, GDNAttentionMetadata)

        if (
            attn_metadata.spec_sequence_masks is None
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes > 0
            and not is_conv_state_dim_first()
            and not self.use_replayssm
        ):
            if self.use_aiter_fused_gdn_decode:
                return self._forward_core_decode_aiter_fused(
                    qkvz=qkvz,
                    ba=ba,
                    normed_out=core_attn_out,
                    attn_metadata=attn_metadata,
                )
            return self._forward_core_decode_aiter(
                qkvz=qkvz,
                ba=ba,
                z_out=z_out,
                core_attn_out=core_attn_out,
                attn_metadata=attn_metadata,
            )

        if attn_metadata.num_prefills > 0:
            # The prefill paths write every actual row; only padding needs zeros.
            core_attn_out[attn_metadata.num_actual_tokens :].zero_()
        else:
            # Decode kernels skip null-block padding requests.
            core_attn_out.zero_()
        num_tokens_all = qkvz.shape[0]
        mixed_qkv, z, b, a = self.prepare_gdn_attention_core_inputs(
            qkvz, ba, num_tokens_all
        )
        # forward_hip reads a flat-layout z straight from qkvz.
        if z_out is not None and self.gqa_interleaved_layout:
            z_out[:] = z
        self._forward_core(
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            core_attn_out=core_attn_out,
        )
        if z_out is None:
            num_actual_tokens = attn_metadata.num_actual_tokens
            self._rms_norm_gated_cuda(
                core_attn_out[:num_actual_tokens],
                z[:num_actual_tokens],
                core_attn_out[:num_actual_tokens],
            )

    def _forward_core(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        *,
        skip_spec: bool = False,
    ) -> None:
        """Core conv1d + recurrent attention (standard path).

        Args:
            mixed_qkv: packed [q, k, v] projection (num_tokens, qkv_dim)
            b: beta gating vector                   (num_tokens, num_heads)
            a: alpha gating vector                  (num_tokens, num_heads)
            core_attn_out: Pre-allocated output buffer for attention results.
            skip_spec: If True, skip the contiguous spec prefix (already
                computed by the caller) and run only the non-spec tail.

        """
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata

        attn_metadata = None
        if isinstance(attn_metadata_raw, dict):
            attn_metadata = attn_metadata_raw.get(self.prefix)
        if attn_metadata is None:
            self._warmup_prefill_kernels(mixed_qkv, 0)
            return

        assert isinstance(attn_metadata, GDNAttentionMetadata)

        if attn_metadata.unified_varlen_full_cg:
            conv_state = (
                self.kv_cache[0]
                if is_conv_state_dim_first()
                else self.kv_cache[0].transpose(-1, -2)
            )
            ssm_state = self.kv_cache[1]
            num_actual_tokens = attn_metadata.num_actual_tokens
            conv_weights = self.conv1d.weight.view(
                self.conv1d.weight.size(0), self.conv1d.weight.size(2)
            )
            assert self.conv1d.bias is None
            assert self.activation in ("silu", "swish")
            assert gdn_prefill_conv_supported(
                mixed_qkv[:num_actual_tokens],
                conv_weights,
                conv_state,
                self.head_k_dim,
                self.head_v_dim,
            )
            assert attn_metadata.prefill_query_start_loc is not None
            assert attn_metadata.prefill_state_indices is not None
            assert attn_metadata.prefill_has_initial_state is not None
            raw_qkv = mixed_qkv[:num_actual_tokens]
            q, k, v, g, beta = gdn_prefill_conv(
                raw_qkv,
                conv_weights,
                conv_state,
                query_start_loc=attn_metadata.prefill_query_start_loc,
                cache_indices=attn_metadata.prefill_state_indices,
                has_initial_state=attn_metadata.prefill_has_initial_state,
                a=a[:num_actual_tokens],
                b=b[:num_actual_tokens],
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                num_k_heads=self.num_k_heads // self.tp_size,
                head_dim=self.head_k_dim,
                output_g_exp=True,
                beta_scale=self.beta_scale,
            )
            self._forward_flashinfer_prefill(
                q.unsqueeze(0),
                k.unsqueeze(0),
                v.unsqueeze(0),
                g.unsqueeze(0),
                beta.unsqueeze(0),
                attn_metadata,
                ssm_state=ssm_state,
                conv_state=conv_state,
                conv_input=raw_qkv,
                output=core_attn_out[:num_actual_tokens],
            )
            return

        if (
            (self.use_replayssm or self.enable_packed_recurrent_decode)
            and attn_metadata.spec_sequence_masks is None
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes > 0
        ):
            return self._forward_core_decode_non_spec(
                mixed_qkv=mixed_qkv,
                b=b,
                a=a,
                core_attn_out=core_attn_out,
                attn_metadata=attn_metadata,
            )

        has_initial_state = attn_metadata.has_initial_state
        spec_query_start_loc = attn_metadata.spec_query_start_loc
        non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
        spec_sequence_masks = attn_metadata.spec_sequence_masks
        spec_token_indx = attn_metadata.spec_token_indx
        non_spec_token_indx = attn_metadata.non_spec_token_indx
        spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor  # noqa: E501
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        self_kv_cache = self.kv_cache
        # conv_state must be (..., dim, width-1) for the conv kernels.
        # DS layout stores it that way directly; SD layout needs a transpose.
        conv_state = (
            self_kv_cache[0]
            if is_conv_state_dim_first()
            else self_kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self_kv_cache[1]
        num_actual_tokens = attn_metadata.num_actual_tokens
        num_accepted_tokens = attn_metadata.num_accepted_tokens

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]

        # 1. Convolution sequence transformation
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        if current_platform.is_rocm():
            self._warm_flydsl_prefill(conv_state, conv_weights)

        spec_slice: slice | None = None
        non_spec_slice: slice | None = None
        if spec_sequence_masks is None:
            non_spec_slice = slice(None, num_actual_tokens)
            mixed_qkv_spec = a_spec = b_spec = None
            mixed_qkv_non_spec, a_non_spec, b_non_spec = mixed_qkv, a, b
        elif attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
            spec_slice = slice(None, num_actual_tokens)
            mixed_qkv_spec, a_spec, b_spec = mixed_qkv, a, b
            mixed_qkv_non_spec = a_non_spec = b_non_spec = None
        elif attn_metadata.is_spec_prefix_contiguous:
            n_spec = attn_metadata.num_spec_decode_tokens
            assert n_spec + attn_metadata.num_prefill_tokens == num_actual_tokens
            spec_slice = slice(None, n_spec)
            non_spec_slice = slice(n_spec, num_actual_tokens)
            mixed_qkv_spec, mixed_qkv_non_spec = (
                mixed_qkv[spec_slice],
                mixed_qkv[non_spec_slice],
            )
            a_spec, a_non_spec = a[spec_slice], a[non_spec_slice]
            b_spec, b_non_spec = b[spec_slice], b[non_spec_slice]
        else:
            mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
            a_spec = a.index_select(0, spec_token_indx)
            b_spec = b.index_select(0, spec_token_indx)
            mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
            a_non_spec = a.index_select(0, non_spec_token_indx)
            b_non_spec = b.index_select(0, non_spec_token_indx)

        assert not skip_spec or attn_metadata.is_spec_prefix_contiguous
        run_spec = spec_sequence_masks is not None and not skip_spec

        # 1.1: Process the multi-query part
        if run_spec:
            # spec_state_indices_tensor is always set when spec_sequence_masks is set
            assert spec_state_indices_tensor is not None
            mixed_qkv_spec = causal_conv1d_update(
                mixed_qkv_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=spec_state_indices_tensor[:, 0][  # type: ignore[index]
                    : attn_metadata.num_spec_decodes  # type: ignore[attr-defined]
                ],
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=spec_query_start_loc,
                # ReplaySSM keeps one state slot per request instead of one per
                # verified token.
                max_query_len=self.num_spec + 1
                if self.use_replayssm
                else spec_state_indices_tensor.size(-1),
                validate_data=False,
            )

        # 1.2: Process the remaining part
        conv_input_non_spec = mixed_qkv_non_spec
        num_decode_tokens = attn_metadata.num_decode_tokens
        prefill_post_conv = None
        if (
            attn_metadata.num_prefills > 0
            and attn_metadata.num_decodes == 0
            and self.conv1d.bias is None
            and self.activation in ("silu", "swish")
            and gdn_prefill_conv_supported(
                mixed_qkv, conv_weights, conv_state, self.head_k_dim, self.head_v_dim
            )
            and not envs.VLLM_BATCH_INVARIANT
        ):
            # Prefill portion: conv + post-conv prep in one kernel.
            assert mixed_qkv_non_spec is not None
            assert a_non_spec is not None and b_non_spec is not None
            prefill_post_conv = gdn_prefill_conv(
                mixed_qkv_non_spec,
                conv_weights,
                conv_state,
                query_start_loc=non_spec_query_start_loc,
                cache_indices=non_spec_state_indices_tensor,
                has_initial_state=has_initial_state,
                a=a_non_spec,
                b=b_non_spec,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                num_k_heads=self.num_k_heads // self.tp_size,
                head_dim=self.head_k_dim,
                output_g_exp=self.gdn_prefill_backend == "flashinfer",
                beta_scale=self.beta_scale,
            )
        elif attn_metadata.convolve_decodes_separately:
            # Decodes use the decode conv kernel, as in a decode-only step.
            assert mixed_qkv_non_spec is not None
            assert non_spec_state_indices_tensor is not None
            decode_in = mixed_qkv_non_spec[:num_decode_tokens]
            mixed_qkv_non_spec = torch.cat(
                [
                    causal_conv1d_update(
                        decode_in,
                        conv_state,
                        conv_weights,
                        self.conv1d.bias,
                        self.activation,
                        conv_state_indices=non_spec_state_indices_tensor[
                            :num_decode_tokens
                        ],
                        out=torch.empty_like(decode_in),
                    ),
                    causal_conv1d_fn(
                        mixed_qkv_non_spec[num_decode_tokens:].transpose(0, 1),
                        conv_weights,
                        self.conv1d.bias,
                        activation=self.activation,
                        conv_states=conv_state,
                        has_initial_state=attn_metadata.prefill_has_initial_state,
                        cache_indices=attn_metadata.prefill_state_indices,
                        query_start_loc=attn_metadata.prefill_query_start_loc,
                        metadata=attn_metadata,
                    ).transpose(0, 1),
                ]
            )
        elif attn_metadata.num_prefills > 0:
            assert mixed_qkv_non_spec is not None
            mixed_qkv_non_spec_T = mixed_qkv_non_spec.transpose(0, 1)
            # - "cache_indices" updates the conv_state cache in positions
            #   pointed to by "state_indices_tensor"
            flydsl_conv = _flydsl_causal_conv1d_prefill()
            lens = attn_metadata.non_spec_query_lens_cpu
            if (
                flydsl_conv is not None
                and lens is not None
                and non_spec_query_start_loc is not None
                and non_spec_query_start_loc.shape == (len(lens) + 1,)
                and all(
                    t is None or (t.shape == (len(lens),) and t.is_contiguous())
                    for t in (non_spec_state_indices_tensor, has_initial_state)
                )
            ):
                mixed_qkv_non_spec = flydsl_conv(
                    mixed_qkv_non_spec_T,
                    conv_weights,
                    self.conv1d.bias,
                    conv_state,
                    _unit_stride(non_spec_query_start_loc),
                    lens,
                    cache_indices=_unit_stride(non_spec_state_indices_tensor),
                    has_initial_state=_unit_stride(has_initial_state),
                    activation=self.activation,
                ).transpose(0, 1)
            else:
                mixed_qkv_non_spec = causal_conv1d_fn(
                    mixed_qkv_non_spec_T,
                    conv_weights,
                    self.conv1d.bias,
                    activation=self.activation,
                    conv_states=conv_state,
                    has_initial_state=has_initial_state,
                    cache_indices=non_spec_state_indices_tensor,
                    query_start_loc=non_spec_query_start_loc,
                    metadata=attn_metadata,
                ).transpose(0, 1)
        elif attn_metadata.num_decodes > 0:
            assert mixed_qkv_non_spec is not None
            mixed_qkv_non_spec = causal_conv1d_update(
                mixed_qkv_non_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=non_spec_state_indices_tensor[  # type: ignore[index]
                    : attn_metadata.num_actual_tokens  # type: ignore[attr-defined]
                ],
                validate_data=True,
            )
        else:
            mixed_qkv_non_spec = None

        # Split mixed non-spec-decode+prefill to process independently
        split_non_spec = (
            spec_sequence_masks is None
            and attn_metadata.num_prefills > 0
            and attn_metadata.num_decodes > 0
        )
        # AITER's fused prefill when it takes the batch (q/k/v are then raw
        # conv output views).
        fused_prefill = None
        fused_prefill_pool = None

        if attn_metadata.num_prefills > 0:
            if prefill_post_conv is None:
                assert mixed_qkv_non_spec is not None, (
                    "mixed_qkv_non_spec must be provided for prefill path"
                )
                assert a_non_spec is not None and b_non_spec is not None

                if split_non_spec:
                    conv_output_prefill = mixed_qkv_non_spec[num_decode_tokens:]
                    a_prefill = a_non_spec[num_decode_tokens:]
                    b_prefill = b_non_spec[num_decode_tokens:]
                else:
                    conv_output_prefill = mixed_qkv_non_spec
                    a_prefill = a_non_spec
                    b_prefill = b_non_spec

                if (
                    self.gdn_prefill_backend == "aiter_flydsl"
                    # AITER emits checkpoint states in fp32 only.
                    and (
                        attn_metadata.checkpoint is None
                        or ssm_state.dtype == torch.float32
                    )
                    and conv_output_prefill.stride(-1) == 1
                    and ssm_state.dim() == 4
                    and self.num_v_heads // self.tp_size >= _FUSED_PREFILL_MIN_V_HEADS
                    and _aiter_gdn_fused_prefill_fn() is not None
                ):
                    # The fused kernel reads q/k/v from the conv output and
                    # normalizes q/k itself, so only g and beta are computed.
                    q_view, k_view, v_view = self._split_conv_output(
                        conv_output_prefill
                    )
                    g_gate, beta_gate = fused_post_conv_gating(
                        a_prefill,
                        b_prefill,
                        self.A_log,
                        self.dt_bias,
                        beta_scale=self.beta_scale,
                    )
                    prefill_post_conv = (q_view, k_view, v_view, g_gate, beta_gate)
                    # The fused kernel runs on a bf16 copy of the prefill
                    # sequences' states, which go back to the fp32 pool below
                    # (decode stays fp32).
                    fused_prefill_pool = gather_initial_states(
                        ssm_state,
                        attn_metadata.prefill_state_indices,
                        attn_metadata.prefill_has_initial_state,
                        dtype=torch.bfloat16,
                    )
                    fused_prefill = _aiter_gdn_fused_prefill(
                        q_view.unsqueeze(0),
                        k_view.unsqueeze(0),
                        v_view.unsqueeze(0),
                        g_gate.unsqueeze(0),
                        beta_gate.unsqueeze(0),
                        fused_prefill_pool,
                    )
                    if fused_prefill is None:
                        prefill_post_conv = None
                        fused_prefill_pool = None
                if prefill_post_conv is None:
                    prefill_post_conv = fused_post_conv_prep(
                        conv_output=conv_output_prefill,
                        a=a_prefill,
                        b=b_prefill,
                        A_log=self.A_log,
                        dt_bias=self.dt_bias,
                        num_k_heads=self.num_k_heads // self.tp_size,
                        head_k_dim=self.head_k_dim,
                        head_v_dim=self.head_v_dim,
                        apply_l2norm=True,
                        output_g_exp=self.gdn_prefill_backend == "flashinfer",
                        beta_scale=self.beta_scale,
                    )
            (
                query_non_spec,
                key_non_spec,
                value_non_spec,
                g_non_spec,
                beta_non_spec,
            ) = prefill_post_conv
            query_non_spec = query_non_spec.unsqueeze(0)
            key_non_spec = key_non_spec.unsqueeze(0)
            value_non_spec = value_non_spec.unsqueeze(0)
            g_non_spec = g_non_spec.unsqueeze(0)
            beta_non_spec = beta_non_spec.unsqueeze(0)
        else:
            query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(
                mixed_qkv_non_spec
            )
            g_non_spec = None
            beta_non_spec = None

        # 2. Recurrent attention

        # 2.1: Process the multi-query part
        if run_spec and self.use_replayssm:
            assert spec_state_indices_tensor is not None
            assert spec_query_start_loc is not None
            assert mixed_qkv_spec is not None
            assert self.replayssm_buffer_len is not None
            spec_out = (
                core_attn_out[spec_slice]
                if spec_slice is not None
                else core_attn_out.new_empty(
                    mixed_qkv_spec.size(0), *core_attn_out.shape[1:]
                )
            )
            num_spec_decodes = attn_metadata.num_spec_decodes
            kv_cache = self.kv_cache
            # Column 0 holds the live checkpoint slot. The runner advances the
            # ring trackers after rejection sampling.
            tracker = self._replayssm_tracker
            gdn_replayssm_verify(
                mixed_qkv_spec,
                a_spec,
                b_spec,
                self.A_log,
                self.dt_bias,
                kv_cache[1],
                kv_cache[2],
                kv_cache[3],
                kv_cache[4],
                tracker.ring_start,
                tracker.num_committed,
                spec_state_indices_tensor[:num_spec_decodes, 0],
                spec_query_start_loc[: num_spec_decodes + 1],
                spec_out,
                max_query_len=self.num_spec + 1,
                logical_window=self.replayssm_buffer_len,
                scale=self.head_k_dim**-0.5,
            )
            core_attn_out_spec, last_recurrent_state = (
                None if spec_slice is not None else spec_out.unsqueeze(0),
                None,
            )
        elif run_spec:
            query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(mixed_qkv_spec)
            core_attn_out_spec, last_recurrent_state = (
                fused_sigmoid_gating_delta_rule_update(
                    A_log=self.A_log,
                    a=a_spec,
                    b=b_spec,
                    dt_bias=self.dt_bias,
                    q=query_spec,
                    k=key_spec,
                    v=value_spec,
                    initial_state=ssm_state,
                    inplace_final_state=True,
                    cu_seqlens=spec_query_start_loc[  # type: ignore[index]
                        : attn_metadata.num_spec_decodes
                        + 1  # type: ignore[attr-defined]
                    ],
                    ssm_state_indices=spec_state_indices_tensor,
                    num_accepted_tokens=num_accepted_tokens,
                    use_qk_l2norm_in_kernel=True,
                    beta_scale=self.beta_scale,
                )
            )
        else:
            core_attn_out_spec, last_recurrent_state = None, None

        # 2.2: Process non-spec-decode part
        if split_non_spec:
            if self.use_replayssm:
                out_decode = torch.empty(
                    num_decode_tokens,
                    1,
                    self.num_v_heads // self.tp_size,
                    self.head_v_dim,
                    dtype=mixed_qkv_non_spec.dtype,  # type: ignore[union-attr]
                    device=mixed_qkv_non_spec.device,  # type: ignore[union-attr]
                )
                self._replayssm_decode(
                    mixed_qkv_non_spec[:num_decode_tokens].contiguous(),  # type: ignore[index]
                    a[:num_decode_tokens],
                    b[:num_decode_tokens],
                    non_spec_state_indices_tensor[: attn_metadata.num_decodes],  # type: ignore[index]
                    out_decode,
                    attn_metadata,
                )
                core_attn_out_decode = out_decode.transpose(0, 1)
            else:
                query_decode, key_decode, value_decode = self.rearrange_mixed_qkv(
                    mixed_qkv_non_spec[:num_decode_tokens]  # type: ignore[index]
                )
                core_attn_out_decode, _ = fused_sigmoid_gating_delta_rule_update(
                    A_log=self.A_log,
                    a=a[:num_decode_tokens],
                    b=b[:num_decode_tokens],
                    dt_bias=self.dt_bias,
                    q=query_decode,
                    k=key_decode,
                    v=value_decode,
                    initial_state=ssm_state,
                    inplace_final_state=True,
                    cu_seqlens=non_spec_query_start_loc[  # type: ignore[index]
                        : attn_metadata.num_decodes + 1
                    ],
                    ssm_state_indices=non_spec_state_indices_tensor,
                    use_qk_l2norm_in_kernel=True,
                    beta_scale=self.beta_scale,
                )
        else:
            core_attn_out_decode = None

        # 2.3: Process the remaining part (prefill chunk, or non-spec decode-only)
        prefill_in_place = False
        if attn_metadata.num_prefills > 0:
            # State indices, initial-state mask and cu_seqlens for the chunk
            # kernel are precomputed by the metadata builder (the prefill tail
            # when decodes are peeled off, else the full non-spec batch), so they
            # don't need to be re-derived per layer.
            prefill_state_indices = attn_metadata.prefill_state_indices
            prefill_has_initial_state = attn_metadata.prefill_has_initial_state
            assert prefill_state_indices is not None
            assert prefill_has_initial_state is not None
            # When prefills form a contiguous tail, write straight into core_attn_out.
            prefill_slice = (
                slice(num_decode_tokens, num_actual_tokens)
                if split_non_spec
                else non_spec_slice
            )
            if self.gdn_prefill_backend == "flashinfer":
                prefill_out = (
                    None if prefill_slice is None else core_attn_out[prefill_slice]
                )
                core_attn_out_non_spec = self._forward_flashinfer_prefill(
                    query_non_spec,
                    key_non_spec,
                    value_non_spec,
                    g_non_spec,
                    beta_non_spec,
                    attn_metadata,
                    ssm_state=ssm_state,
                    conv_state=conv_state,
                    conv_input=conv_input_non_spec,
                    output=prefill_out,
                )
                prefill_in_place = prefill_out is not None
            elif fused_prefill is not None and attn_metadata.checkpoint is not None:
                assert fused_prefill_pool is not None
                core_attn_out_non_spec = self._forward_fused_prefill_with_checkpoints(
                    fused_prefill,
                    query_non_spec,
                    key_non_spec,
                    value_non_spec,
                    g_non_spec,
                    beta_non_spec,
                    fused_prefill_pool,
                    attn_metadata,
                    ssm_state=ssm_state,
                    conv_state=conv_state,
                    conv_input=conv_input_non_spec,
                )
                last_recurrent_state = fused_prefill_pool
            elif attn_metadata.checkpoint is not None:
                core_attn_out_non_spec, last_recurrent_state = (
                    self._forward_triton_prefill_with_checkpoints(
                        query_non_spec,
                        key_non_spec,
                        value_non_spec,
                        g_non_spec,
                        beta_non_spec,
                        attn_metadata,
                        ssm_state=ssm_state,
                        conv_state=conv_state,
                        conv_input=conv_input_non_spec,
                    )
                )
            elif fused_prefill is not None:
                # One FlyDSL kernel for l2norm, prepare, state scan and output.
                assert fused_prefill_pool is not None
                pool = fused_prefill_pool
                core_attn_out_non_spec = _run_gdn_fused_prefill(
                    fused_prefill,
                    query_non_spec,
                    key_non_spec,
                    value_non_spec,
                    g_non_spec,
                    beta_non_spec,
                    pool,
                    attn_metadata.prefill_query_start_loc,
                )
                last_recurrent_state = pool
            else:
                initial_state = gather_initial_states(
                    ssm_state, prefill_state_indices, prefill_has_initial_state
                )
                prefill_out = (
                    core_attn_out[prefill_slice].unsqueeze(0)
                    if self.gdn_prefill_backend == "aiter_flydsl"
                    and prefill_slice is not None
                    else None
                )
                (
                    core_attn_out_non_spec,
                    last_recurrent_state,
                ) = self.chunk_gated_delta_rule(
                    q=query_non_spec,
                    k=key_non_spec,
                    v=value_non_spec,
                    g=g_non_spec,
                    beta=beta_non_spec,
                    initial_state=initial_state,
                    output_final_state=True,
                    cu_seqlens=attn_metadata.prefill_query_start_loc,
                    chunk_indices=attn_metadata.chunk_indices,
                    chunk_offsets=attn_metadata.chunk_offsets,
                    use_qk_l2norm_in_kernel=False,
                    core_attn_out=prefill_out,
                    aiter_prefill_metadata=attn_metadata.aiter_prefill_metadata,
                )
                prefill_in_place = prefill_out is not None
            # Init cache (FlashInfer updates it in place)
            if self.gdn_prefill_backend != "flashinfer":
                scatter_states(ssm_state, last_recurrent_state, prefill_state_indices)
            if (
                self.use_replayssm
                and not self.use_replayssm_trackers
                and self._plans_replayssm_decode
            ):
                # Cached decode appends to the ring that prefill leaves empty.
                self._replayssm_ring_start.index_fill_(
                    0, prefill_state_indices.long(), 0
                )

            if split_non_spec and prefill_in_place:
                core_attn_out[:num_decode_tokens] = core_attn_out_decode.squeeze(0)
            elif split_non_spec:
                # Stitch the peeled decode outputs in front of the prefill
                # outputs (decode-first order).
                core_attn_out_non_spec = torch.cat(
                    [core_attn_out_decode, core_attn_out_non_spec], dim=1
                )
        elif attn_metadata.num_decodes > 0:
            core_attn_out_non_spec, last_recurrent_state = (
                fused_sigmoid_gating_delta_rule_update(
                    A_log=self.A_log,
                    a=a,
                    b=b,
                    dt_bias=self.dt_bias,
                    q=query_non_spec,
                    k=key_non_spec,
                    v=value_non_spec,
                    initial_state=ssm_state,
                    inplace_final_state=True,
                    cu_seqlens=non_spec_query_start_loc[  # type: ignore[index]
                        : attn_metadata.num_decodes
                        + 1  # type: ignore[attr-defined]
                    ],
                    ssm_state_indices=non_spec_state_indices_tensor,
                    use_qk_l2norm_in_kernel=True,
                    beta_scale=self.beta_scale,
                )
            )
        else:
            core_attn_out_non_spec, last_recurrent_state = None, None

        # 3. Merge core attention output
        if core_attn_out_spec is not None:
            if spec_slice is not None:
                core_attn_out[spec_slice] = core_attn_out_spec.squeeze(0)
            else:
                core_attn_out.index_copy_(
                    0, spec_token_indx, core_attn_out_spec.squeeze(0)
                )
        if core_attn_out_non_spec is not None and not prefill_in_place:
            if non_spec_slice is not None:
                core_attn_out[non_spec_slice] = core_attn_out_non_spec.squeeze(0)
            else:
                core_attn_out.index_copy_(
                    0, non_spec_token_indx, core_attn_out_non_spec.squeeze(0)
                )

    def _split_conv_output(
        self, conv_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """q, k and v as `[T, heads, dim]` views of the conv output."""
        num_tokens = conv_output.shape[0]
        key_dim = self.key_dim // self.tp_size
        q, k, v = conv_output.split(
            [key_dim, key_dim, self.value_dim // self.tp_size], dim=-1
        )
        return (
            q.view(num_tokens, -1, self.head_k_dim),
            k.view(num_tokens, -1, self.head_k_dim),
            v.view(num_tokens, -1, self.head_v_dim),
        )

    def _forward_flashinfer_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
        *,
        ssm_state: torch.Tensor,
        conv_state: torch.Tensor,
        conv_input: torch.Tensor | None,
        output: torch.Tensor | None,
    ) -> torch.Tensor:
        """FlashInfer chunked prefill of the batch's prefill rows, which reads
        and writes their recurrent states in place in `ssm_state`.

        Writes the output into `output` when given and exports the
        batch's internal prefill checkpoints. Returns the output.
        """
        has_initial_state = attn_metadata.prefill_has_initial_state
        assert has_initial_state is not None
        assert attn_metadata.prefill_state_indices is not None
        # FlashInfer takes contiguous slots, not a block-table column.
        state_indices = attn_metadata.prefill_state_indices.contiguous()
        plan = attn_metadata.flashinfer_checkpoint_plan
        # The CP route takes no separate write rows, and it pays off only for
        # a few long sequences: FlashInfer takes it with fewer (sequence, head)
        # tiles than SMs on every GPU, and never with checkpoint slots. Whether
        # it runs depends on what shares the step, so batch invariance skips it.
        use_cp = (
            not envs.VLLM_BATCH_INVARIANT
            and not attn_metadata.unified_varlen_full_cg
            and attn_metadata.num_prefill_tokens >= _FI_GDN_PREFILL_CP_MIN_TOKENS
            and attn_metadata.num_prefills * v.shape[-2]
            < current_platform.num_compute_units(v.device.index)
            and (plan is None or plan.slots is None)
        )
        if use_cp:
            # A fresh sequence reads its own slot: zero it first (the others
            # zero the null slot).
            ssm_state.index_fill_(
                0,
                torch.where(has_initial_state, NULL_BLOCK_ID, state_indices).long(),
                0,
            )
            read_indices, write_indices = state_indices, None
        else:
            # A fresh sequence reads row -1, the zero state. Dummy rows point at
            # the null block, which must stay clean: they write row -1, i.e.
            # nothing.
            read_indices = torch.where(has_initial_state, state_indices, -1)
            write_indices = state_indices.masked_fill(
                state_indices == NULL_BLOCK_ID, -1
            )
        state_checkpoints = None
        direct_pool_checkpoints = (
            attn_metadata.unified_varlen_full_cg and plan is not None
        )
        if direct_pool_checkpoints:
            # In-graph unified varlen FULL graphs write checkpoints directly
            # into the `ssm_state` pool via `checkpoint_state_indices` (-1
            # skips unused boundaries), avoiding workspace allocation.
            state_checkpoints = ssm_state
        elif plan is not None:
            (state_checkpoints,) = current_workspace_manager().get_simultaneous(
                self._checkpoint_buffer_spec
            )
            state_checkpoints = state_checkpoints[: plan.num_checkpoints]
        core_out, _ = fi_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=ssm_state,
            output_final_state=True,
            cu_seqlens=attn_metadata.prefill_query_start_loc,
            use_qk_l2norm_in_kernel=False,
            use_cp="auto" if use_cp else False,
            output=output,
            state_checkpoints=state_checkpoints,
            checkpoint_cu_starts=None if plan is None else plan.cu_starts,
            checkpoint_every_n_tokens=0 if plan is None else plan.every_n_tokens,
            checkpoint_state_indices=None if plan is None else plan.slots,
            state_indices=read_indices,
            output_state_indices=write_indices,
            padded_varlen=attn_metadata.unified_varlen_full_cg,
        )
        if use_cp:
            # The CP route writes every row in place, dummy rows included.
            ssm_state[NULL_BLOCK_ID].zero_()
        if plan is None:
            return core_out
        assert attn_metadata.checkpoint is not None
        assert attn_metadata.non_spec_query_start_loc is not None
        assert conv_input is not None
        self._checkpoint_exporter.export(
            attn_metadata.checkpoint,
            raw_qkv=conv_input,
            conv_state=conv_state,
            recurrent_checkpoint=(
                None if direct_pool_checkpoints else state_checkpoints
            ),
            recurrent_state=None if direct_pool_checkpoints else ssm_state,
            cu_seqlens=attn_metadata.non_spec_query_start_loc,
            recurrent_rows=None if direct_pool_checkpoints else plan.rows,
            trackers=self.kv_cache[-1] if self.use_replayssm else None,
        )
        return core_out

    def _forward_fused_prefill_with_checkpoints(
        self,
        fused_prefill: Callable,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        pool: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
        *,
        ssm_state: torch.Tensor,
        conv_state: torch.Tensor,
        conv_input: torch.Tensor | None,
    ) -> torch.Tensor:
        """AITER's fused prefill over `pool` that exports the batch's internal
        prefill checkpoints, stored by the kernel at their chunk starts.
        Returns the output; `pool` holds the final states."""
        checkpoint = attn_metadata.checkpoint
        chunk_indices = attn_metadata.aiter_checkpoint_chunk_indices
        assert checkpoint is not None and chunk_indices is not None
        assert attn_metadata.non_spec_query_start_loc is not None
        assert conv_input is not None
        num_rows = checkpoint.checkpoint_offsets.shape[0]
        (checkpoint_state,) = current_workspace_manager().get_simultaneous(
            self._checkpoint_buffer_spec
        )
        checkpoint_state = checkpoint_state[:num_rows]
        # The prefill kernel runs the trailing checkpoint rows.
        first = num_rows - pool.shape[0]
        core_out = _run_gdn_fused_prefill(
            fused_prefill,
            q,
            k,
            v,
            g,
            beta,
            pool,
            attn_metadata.prefill_query_start_loc,
            track_state=checkpoint_state[first:],
            track_chunk_idx=chunk_indices[first:],
        )
        self._checkpoint_exporter.export(
            checkpoint,
            raw_qkv=conv_input,
            conv_state=conv_state,
            recurrent_checkpoint=checkpoint_state,
            recurrent_state=ssm_state,
            cu_seqlens=attn_metadata.non_spec_query_start_loc,
            trackers=self.kv_cache[-1] if self.use_replayssm else None,
        )
        return core_out

    def _forward_triton_prefill_with_checkpoints(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
        *,
        ssm_state: torch.Tensor,
        conv_state: torch.Tensor,
        conv_input: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Triton/FLA chunked prefill that exports the batch's internal
        prefill checkpoints.

        The kernel stores each checkpoint's recurrent state in a per-sequence
        buffer, which the exporter moves into the checkpoint block together
        with the conv window. Returns the output and the rows' final states.
        """
        assert self.gdn_prefill_backend in ("triton", "aiter_flydsl")
        checkpoint = attn_metadata.checkpoint
        assert checkpoint is not None
        assert attn_metadata.prefill_state_indices is not None
        assert attn_metadata.prefill_has_initial_state is not None
        assert attn_metadata.non_spec_query_start_loc is not None
        assert conv_input is not None
        initial_state = gather_initial_states(
            ssm_state,
            attn_metadata.prefill_state_indices,
            attn_metadata.prefill_has_initial_state,
        )
        num_rows = checkpoint.checkpoint_offsets.shape[0]
        (checkpoint_state,) = current_workspace_manager().get_simultaneous(
            self._checkpoint_buffer_spec
        )
        checkpoint_state = checkpoint_state[:num_rows]
        # The prefill kernel runs the trailing checkpoint rows.
        first = num_rows - initial_state.shape[0]
        core_out, final_state = fla_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=attn_metadata.prefill_query_start_loc,
            chunk_indices=attn_metadata.chunk_indices,
            chunk_offsets=attn_metadata.chunk_offsets,
            use_qk_l2norm_in_kernel=False,
            checkpoint_state=checkpoint_state[first:],
            checkpoint_offsets=checkpoint.checkpoint_offsets[first:],
        )
        self._checkpoint_exporter.export(
            checkpoint,
            raw_qkv=conv_input,
            conv_state=conv_state,
            recurrent_checkpoint=checkpoint_state,
            recurrent_state=ssm_state,
            cu_seqlens=attn_metadata.non_spec_query_start_loc,
            trackers=self.kv_cache[-1] if self.use_replayssm else None,
        )
        return core_out, final_state

    def _forward_core_decode_aiter(
        self,
        qkvz: torch.Tensor,
        ba: torch.Tensor,
        z_out: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ):
        non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        self_kv_cache = self.kv_cache
        # conv_state must be (..., dim, width-1) for the conv kernels.
        # DS layout stores it that way directly; SD layout needs a transpose.
        conv_state = (
            self_kv_cache[0]
            if is_conv_state_dim_first()
            else self_kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self_kv_cache[1]

        # 1. Convolution sequence transformation
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )

        mixed_qkv_non_spec, b, a = (
            gdn_aiter_fused_reshape_causal_conv1d_update_single_token(
                qkvz,
                attn_metadata.num_actual_tokens,
                self.num_k_heads // self.tp_size,
                self.num_v_heads // self.tp_size,
                self.head_k_dim,
                self.head_v_dim,
                ba,
                z_out,
                core_attn_out,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=non_spec_state_indices_tensor[  # type: ignore[index]
                    : attn_metadata.num_actual_tokens
                ],
                validate_data=True,
                qkvz_layout=self.qkvz_layout,
            )
        )

        # 2. Recurrent attention
        gdn_aiter_fused_rearrange_sigmoid_gated_delta_rule(
            A_log=self.A_log,
            a=a,
            b=b,
            dt_bias=self.dt_bias,
            qkv=mixed_qkv_non_spec,
            key_dim=self.key_dim // self.tp_size,
            value_dim=self.value_dim // self.tp_size,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            initial_state=ssm_state,
            inplace_final_state=True,
            cu_seqlens=non_spec_query_start_loc[: attn_metadata.num_decodes + 1],  # type: ignore[index]
            ssm_state_indices=non_spec_state_indices_tensor,
            use_qk_l2norm_in_kernel=True,
            core_attn_out=core_attn_out.reshape(-1),
        )

    def _forward_core_decode_aiter_fused(
        self,
        qkvz: torch.Tensor,
        ba: torch.Tensor,
        normed_out: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ):
        """Decode-only batch: conv1d + recurrence + gated RMSNorm in one kernel."""
        num_tokens = attn_metadata.num_actual_tokens
        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        conv_bias = (
            self.conv1d.bias
            if self.conv1d.bias is not None
            else self._aiter_fused_conv_bias
        )
        gdn_aiter_fused_gdn_decode_qkvz(
            qkvz[:num_tokens],
            ba[:num_tokens],
            conv_state,
            self.kv_cache[1],
            attn_metadata.non_spec_state_indices_tensor[:num_tokens],  # type: ignore[index]
            conv_weights,
            conv_bias,
            self.A_log,
            self.dt_bias,
            self.norm.weight,
            scale=self.head_k_dim**-0.5,
            norm_eps=self.norm.eps,
            quant_dtype=None,
            qkvz_layout=self.qkvz_layout,
            # Empty query segments mark padded CUDA-graph rows; the kernel skips them.
            query_start_loc=attn_metadata.non_spec_query_start_loc[  # type: ignore[index]
                : num_tokens + 1
            ],
            out=normed_out[:num_tokens],
        )

    def _forward_core_decode_non_spec(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ):
        """Non-spec decode fast path: packed recurrent or ReplaySSM kernel."""
        non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor  # noqa: E501
        assert non_spec_state_indices_tensor is not None
        self_kv_cache = self.kv_cache
        # conv_state must be (..., dim, width-1) for the conv kernels.
        # DS layout stores it that way directly; SD layout needs a transpose.
        conv_state = (
            self_kv_cache[0]
            if is_conv_state_dim_first()
            else self_kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self_kv_cache[1]
        num_actual_tokens = attn_metadata.num_actual_tokens
        state_indices = non_spec_state_indices_tensor[:num_actual_tokens]

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]

        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        mixed_qkv_non_spec = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weights,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=state_indices,
            validate_data=False,
        )
        out_buf = core_attn_out[:num_actual_tokens].unsqueeze(1)
        if self.use_replayssm:
            self._replayssm_decode(
                mixed_qkv_non_spec, a, b, state_indices, out_buf, attn_metadata
            )
            return
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed_qkv_non_spec,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            scale=self.head_k_dim**-0.5,
            initial_state=ssm_state,
            out=out_buf,
            ssm_state_indices=state_indices,
            use_qk_l2norm_in_kernel=True,
        )
        return

    def _replayssm_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        state_indices: torch.Tensor,
        out: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ) -> None:
        """One ReplaySSM decode step on post-conv `mixed_qkv` rows.

        The per-step delta-rule inputs go to the `d`/`k`/`g` rings, and the
        checkpoint state is rewritten only on flush. The group's planner layer
        first fills this step's `write_pos`/`is_flush` rows.
        """
        plan = attn_metadata.replay_decode_plan
        assert plan is not None and self.replayssm_buffer_len is not None
        maybe_plan_replay_decode(
            plan,
            self._replayssm_cursor,
            state_indices,
            logical_window=self.replayssm_buffer_len,
        )
        _, ssm_state, d_cache, k_cache, g_cache, _ = self.kv_cache
        fused_recurrent_gated_delta_rule_replayssm(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            scale=self.head_k_dim**-0.5,
            initial_state=ssm_state,
            d_cache=d_cache,
            k_cache=k_cache,
            g_cache=g_cache,
            out=out,
            ssm_state_indices=state_indices,
            write_pos=plan.write_pos,
            is_flush=plan.is_flush,
            use_qk_l2norm_in_kernel=True,
        )

    def _forward_core_decode_spec_fused_norm(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        output_gate: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ) -> None:
        state_indices = attn_metadata.spec_state_indices_tensor
        cu_seqlens = attn_metadata.spec_query_start_loc
        num_accepted_tokens = attn_metadata.num_accepted_tokens
        assert state_indices is not None
        assert cu_seqlens is not None
        assert num_accepted_tokens is not None

        num_requests = attn_metadata.num_spec_decodes
        num_actual_tokens = attn_metadata.num_actual_tokens
        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        mixed_qkv = causal_conv1d_update(
            mixed_qkv[:num_actual_tokens],
            conv_state,
            conv_weights,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=state_indices[:num_requests, 0],
            num_accepted_tokens=num_accepted_tokens[:num_requests],
            query_start_loc=cu_seqlens[: num_requests + 1],
            max_query_len=state_indices.size(1),
            validate_data=False,
            enable_pdl=True,
        )
        self._forward_core_decode_spec_post_conv_fused_norm(
            mixed_qkv=mixed_qkv,
            b=b[:num_actual_tokens],
            a=a[:num_actual_tokens],
            output_gate=output_gate[:num_actual_tokens],
            core_attn_out=core_attn_out[:num_actual_tokens],
            attn_metadata=attn_metadata,
        )

    def _forward_core_decode_spec_post_conv_fused_norm(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        output_gate: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata: GDNAttentionMetadata,
    ) -> None:
        state_indices = attn_metadata.spec_state_indices_tensor
        cu_seqlens = attn_metadata.spec_query_start_loc
        num_accepted_tokens = attn_metadata.num_accepted_tokens
        assert state_indices is not None
        assert cu_seqlens is not None
        assert num_accepted_tokens is not None

        num_requests = attn_metadata.num_spec_decodes
        pdl_kwargs = (
            {"enable_pdl": True} if current_platform.is_arch_support_pdl() else {}
        )
        fused_mtp_decode_impl()(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            state_indices=state_indices[:num_requests],
            cu_seqlens=cu_seqlens[: num_requests + 1],
            num_accepted_tokens=num_accepted_tokens[:num_requests],
            state=self.kv_cache[1],
            output_gate=output_gate,
            norm_weight=self.norm.weight,
            out=core_attn_out,
            scale=self.head_k_dim**-0.5,
            norm_eps=self.layer_norm_epsilon,
            output_gate_activation=self.norm.activation,
            **pdl_kwargs,
        )

    def _forward_core_fused_norm_packed(
        self,
        mixed_qkvz: torch.Tensor,
        ba: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
        attn_metadata = None
        if isinstance(attn_metadata_raw, dict):
            attn_metadata = attn_metadata_raw.get(self.prefix)
        if attn_metadata is None:
            core_attn_out.zero_()
            self._warmup_prefill_kernels(mixed_qkvz[:, :qkv_size], 0)
            return

        assert isinstance(attn_metadata, GDNAttentionMetadata)
        mixed_qkv, output_gate_flat = mixed_qkvz.split(
            [qkv_size, self.value_dim // self.tp_size], dim=-1
        )
        output_gate = output_gate_flat.reshape(
            output_gate_flat.size(0), -1, self.head_v_dim
        )
        b, a = self.split_ba(ba)
        self._forward_core_fused_norm(
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            output_gate=output_gate,
            core_attn_out=core_attn_out,
        )

    def _can_use_fused_gdn_mtp_decode(
        self, attn_metadata: GDNAttentionMetadata
    ) -> bool:
        state_indices = attn_metadata.spec_state_indices_tensor
        return (
            self.beta_scale == 1.0
            and attn_metadata.spec_sequence_masks is not None
            and attn_metadata.num_decodes == 0
            and attn_metadata.num_spec_decodes > 0
            and self.kv_cache[1].dtype in FUSED_GDN_STATE_DTYPES
            and self.gdn_decode_kernel == "cuda"
            and self.num_v_heads % self.num_k_heads == 0
            and self.num_v_heads // self.num_k_heads in (1, 2, 3, 4, 8)
            and state_indices is not None
            and state_indices.size(1) <= MAX_FUSED_GDN_MTP_TOKENS
            and supports_fused_mtp_decode()
        )

    def _rms_norm_gated_cuda(
        self,
        x: torch.Tensor,
        output_gate: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
            rms_norm_gated_per_head,
        )

        rms_norm_gated_per_head(
            x,
            output_gate,
            self.norm.weight,
            self.norm.eps,
            self.norm.norm_before_gate,
            self.norm.activation,
            bias=self.norm.bias,
            out=out,
        )

    def _forward_core_fused_norm(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        output_gate: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        attn_metadata = None
        if isinstance(attn_metadata_raw, dict):
            attn_metadata = attn_metadata_raw.get(self.prefix)
        if attn_metadata is None:
            self._warmup_prefill_kernels(mixed_qkv, 0)
            return

        assert isinstance(attn_metadata, GDNAttentionMetadata)
        # No zero fill in either branch: the kernels write every actual row,
        # and padding rows only feed row-wise ops (same as forward_cuda).
        if self._can_use_fused_gdn_mtp_decode(attn_metadata) and (
            attn_metadata.num_prefills == 0 or attn_metadata.is_spec_prefix_contiguous
        ):
            if attn_metadata.num_prefills == 0:
                self._forward_core_decode_spec_fused_norm(
                    mixed_qkv=mixed_qkv,
                    b=b,
                    a=a,
                    output_gate=output_gate,
                    core_attn_out=core_attn_out,
                    attn_metadata=attn_metadata,
                )
                return
            # Slice in the caller so pure-spec FULL CUDA-graph capture stays
            # untouched; running spec first keeps spec conv -> MTP PDL adjacent.
            n_spec = attn_metadata.num_spec_decode_tokens
            self._forward_core_decode_spec_fused_norm(
                mixed_qkv=mixed_qkv[:n_spec],
                b=b[:n_spec],
                a=a[:n_spec],
                output_gate=output_gate[:n_spec],
                core_attn_out=core_attn_out[:n_spec],
                attn_metadata=attn_metadata,
            )
            self._forward_core(
                mixed_qkv=mixed_qkv,
                b=b,
                a=a,
                core_attn_out=core_attn_out,
                skip_spec=True,
            )
            num_actual_tokens = attn_metadata.num_actual_tokens
            self._rms_norm_gated_cuda(
                core_attn_out[n_spec:num_actual_tokens],
                output_gate[n_spec:num_actual_tokens],
                core_attn_out[n_spec:num_actual_tokens],
            )
            return
        self._forward_core(
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            core_attn_out=core_attn_out,
        )
        num_actual_tokens = attn_metadata.num_actual_tokens
        self._rms_norm_gated_cuda(
            core_attn_out[:num_actual_tokens],
            output_gate[:num_actual_tokens],
            core_attn_out[:num_actual_tokens],
        )


@eager_break_during_capture
def qwen_gdn_attention_core(
    qkv_or_qkvz: torch.Tensor,
    b_or_ba: torch.Tensor,
    a_or_z_out: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: LayerNameType,
    use_aiter: bool = False,
) -> None:
    """Custom op dispatching to _forward_core or _forward_core_rocm.

    Handles conv1d + recurrent attention only; input/output projections
    are performed by the caller.

    When `use_aiter=False` (standard path):
        qkv_or_qkvz is [q, k, v], b_or_ba is b, a_or_z_out is a (read-only).
    When `use_aiter=True` (AITER Triton path, ROCm only):
        qkv_or_qkvz is [q, k, v, z], b_or_ba is [b, a], a_or_z_out is the
        z output buffer (mutated in-place).

    `core_attn_out` is always mutated in-place.
    """
    layer_name = _resolve_layer_name(layer_name)
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    if use_aiter:
        self._forward_core_rocm(
            qkvz=qkv_or_qkvz,
            ba=b_or_ba,
            z_out=a_or_z_out,
            core_attn_out=core_attn_out,
        )
    else:
        self._forward_core(
            mixed_qkv=qkv_or_qkvz,
            b=b_or_ba,
            a=a_or_z_out,
            core_attn_out=core_attn_out,
        )


direct_register_custom_op(
    op_name="qwen_gdn_attention_core",
    op_func=qwen_gdn_attention_core,
    mutates_args=["a_or_z_out", "core_attn_out"],
)


@eager_break_during_capture
def qwen_gdn_attention_core_fused_norm_rocm(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    normed_out: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """conv1d + recurrence + gated RMSNorm into `normed_out` (mutated in-place)."""
    layer_name = _resolve_layer_name(layer_name)
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    self._forward_core_rocm(qkvz=qkvz, ba=ba, z_out=None, core_attn_out=normed_out)


direct_register_custom_op(
    op_name="qwen_gdn_attention_core_fused_norm_rocm",
    op_func=qwen_gdn_attention_core_fused_norm_rocm,
    mutates_args=["normed_out"],
)


@eager_break_during_capture
def qwen_gdn_attention_core_fused_norm_packed(
    mixed_qkvz: torch.Tensor,
    ba: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    layer_name = _resolve_layer_name(layer_name)
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    self._forward_core_fused_norm_packed(
        mixed_qkvz=mixed_qkvz,
        ba=ba,
        core_attn_out=core_attn_out,
    )


direct_register_custom_op(
    op_name="qwen_gdn_attention_core_fused_norm_packed",
    op_func=qwen_gdn_attention_core_fused_norm_packed,
    mutates_args=["core_attn_out"],
)
