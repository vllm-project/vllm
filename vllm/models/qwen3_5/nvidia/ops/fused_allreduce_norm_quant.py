# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP all-reduce + residual add + Gemma RMSNorm + consumer input quant.

Calls FlashInfer's `kARResidualRMSNormOut{FP8,FP4,MXFP8}Quant` patterns directly
(no torch.compile custom op) for static FP8, NVFP4 and MXFP8; dynamic FP8/INT8
run FlashInfer AR+norm followed by the standalone quantizer.

Returns None when the fused kernel does not apply (FlashInfer or a supported
workspace unavailable, or a batch above the workspace budget); the caller
then runs an explicit all-reduce and the Triton norm-quant.
"""

import torch

from vllm import _custom_ops as ops
from vllm.config.compilation import PassConfig, fi_ar_backend_max_size
from vllm.distributed.device_communicators import flashinfer_all_reduce as fi_ar
from vllm.distributed.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    ScaleLayout,
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8StaticTensorSym,
    kInt8DynamicTokenSym,
    kMxfp8Dynamic,
    kNvfp4Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

logger = init_logger(__name__)

# Gemma RMSNorm scales by (1 + weight).
_GEMMA_WEIGHT_BIAS = 1.0

# Set when the quant workspace cannot be created for this TP group (e.g. the
# trtllm backend across nodes); get_fi_ar_workspace raises on every call.
_workspace_unsupported = False


def _get_workspace(hidden_states: torch.Tensor, tp_size: int):
    """The FlashInfer quant workspace if it can take `hidden_states`, else
    None."""
    global _workspace_unsupported
    if not fi_ar.fi_ar_available or _workspace_unsupported:
        return None
    if (
        not hidden_states.is_cuda
        or hidden_states.dim() != 2
        or not hidden_states.is_contiguous()
        or hidden_states.dtype not in (torch.bfloat16, torch.float16)
    ):
        return None

    # Same budget as the non-quant AR+norm workspace, which a matching backend
    # shares with this one.
    max_size_mb = PassConfig.default_fi_allreduce_fusion_max_size_mb().get(tp_size)
    if not max_size_mb:
        return None
    num_tokens, hidden_size = hidden_states.shape
    max_token_num = int(max_size_mb * 1024 * 1024) // (
        hidden_size * hidden_states.element_size()
    )
    if num_tokens > max_token_num:
        return None

    try:
        workspace = fi_ar.get_fi_ar_workspace(
            world_size=tp_size,
            rank=get_tensor_model_parallel_rank(),
            max_token_num=max_token_num,
            hidden_dim=hidden_size,
            dtype=hidden_states.dtype,
            group=get_tp_group().cpu_group,
        )
    except ValueError as e:
        logger.warning_once("FlashInfer AR+norm+quant disabled: %s", e)
        _workspace_unsupported = True
        return None
    if workspace is None:
        return None
    backend_max_size = fi_ar_backend_max_size(tp_size, workspace.backend)
    if backend_max_size is not None and hidden_states.nbytes > backend_max_size:
        return None
    # mnnvl rotates through three Lamport buffers, so less than the whole
    # budget is usable per call.
    if not workspace.is_buffer_size_sufficient(
        tp_size=tp_size,
        num_tokens=num_tokens,
        hidden_dim=hidden_size,
        dtype=hidden_states.dtype,
    ):
        return None
    return workspace


def fused_allreduce_gemma_rms_norm_quant(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    scale: torch.Tensor | None,
    key: QuantKey,
    scale_layout: ScaleLayout | None = None,
) -> tuple[QuantizedActivation, torch.Tensor, torch.Tensor] | None:
    """Fused `gemma_rms_norm(all_reduce(hidden_states) + residual)` + quant.

    `hidden_states` is the per-rank partial of a row-parallel linear;
    `scale` is the consumer's static FP8 input scale or NVFP4 global scale
    inverse, or None for dynamic FP8/INT8/MXFP8; `scale_layout` the
    consumer's NVFP4/MXFP8 block-scale layout (None: swizzled 128x4).
    Returns the quantized normed activation, the normed activation in
    `hidden_states`' dtype, and the new residual (written into the
    `hidden_states` buffer), or None when the fused kernel does not apply.
    """
    tp_size = get_tensor_model_parallel_world_size()
    swizzled = scale_layout is None
    workspace = _get_workspace(hidden_states, tp_size)
    if workspace is None:
        return None

    flashinfer_comm = fi_ar.flashinfer_comm
    patterns = flashinfer_comm.AllReduceFusionPattern
    num_tokens, hidden_size = hidden_states.shape
    norm_out = torch.empty_like(hidden_states)
    if key == kNvfp4Dynamic:
        pattern = patterns.kARResidualRMSNormOutFP4Quant
        quant_out = torch.empty(
            (num_tokens, hidden_size // 2),
            dtype=torch.uint8,
            device=hidden_states.device,
        )
        # Block scales as scaled_fp4_quant lays them out.
        sf_shape = (
            (round_up(num_tokens, 128), round_up(hidden_size // 16, 4) // 4)
            if swizzled
            else (num_tokens, hidden_size // 64)
        )
        scale_out = torch.empty(
            sf_shape, dtype=torch.int32, device=hidden_states.device
        ).view(current_platform.fp8_dtype())
    elif key == kFp8StaticTensorSym:
        pattern = patterns.kARResidualRMSNormOutFP8Quant
        quant_out = torch.empty_like(hidden_states, dtype=current_platform.fp8_dtype())
        scale_out = None
    elif key == kMxfp8Dynamic:
        pattern = patterns.kARResidualRMSNormOutMXFP8Quant
        quant_out = torch.empty_like(hidden_states, dtype=current_platform.fp8_dtype())
        num_groups = hidden_size // 32
        # Swizzled padding rows stay unwritten: they only reach unstored outputs.
        scale_out = hidden_states.new_empty(
            round_up(num_tokens, 128) * num_groups
            if swizzled
            else (num_tokens, num_groups),
            dtype=torch.uint8,
        )
    else:
        # Quantized after the AR+norm below.
        pattern = patterns.kARResidualRMSNorm
        quant_out = scale_out = None

    # use_oneshot=None leaves the one-shot/two-shot choice to FlashInfer, and
    # the default trigger_completion_at_end=True keeps the trtllm one-shot
    # kernel from signalling PDL dependents before its output is written.
    flashinfer_comm.allreduce_fusion(
        input=hidden_states,
        workspace=workspace,
        pattern=pattern,
        launch_with_pdl=True,
        residual_in=residual,
        residual_out=hidden_states,
        norm_out=norm_out,
        quant_out=quant_out,
        scale_out=scale_out,
        rms_gamma=weight,
        rms_eps=eps,
        scale_factor=scale,
        layout_code=flashinfer_comm.QuantizationSFLayout.SWIZZLED_128x4
        if swizzled
        else flashinfer_comm.QuantizationSFLayout.LINEAR,
        use_oneshot=None,
        fp32_acc=True,
        weight_bias=_GEMMA_WEIGHT_BIAS,
    )
    if key == kFp8DynamicTokenSym:
        quant_out, scale_out = ops.scaled_fp8_quant(
            norm_out, use_per_token_if_dynamic=True
        )
    elif key == kFp8Dynamic128Sym:
        # Column-major scales, the layout the CUTLASS block-FP8 kernel reads.
        quant_out, scale_out = per_token_group_quant_fp8(
            norm_out, group_size=128, column_major_scales=True, use_ue8m0=False
        )
    elif key == kInt8DynamicTokenSym:
        quant_out, scale_out, _ = ops.scaled_int8_quant(
            norm_out, None, None, symmetric=True
        )
    qa = QuantizedActivation(
        data=quant_out,
        scale=scale if scale_out is None else scale_out,
        orig_dtype=hidden_states.dtype,
        orig_shape=hidden_states.shape,
        quant_key=key,
        scale_layout=scale_layout,
    )
    return qa, norm_out, hidden_states
