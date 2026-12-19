# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import contextlib
import inspect
import math
import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.config.kernel import (
    FLASHINFER_MOE_EP_BACKENDS,
    FLASHINFER_MOE_EP_CUTEDSL,
    FLASHINFER_MOE_EP_DEEP_GEMM,
)
from vllm.distributed import get_ep_group
from vllm.forward_context import (
    _compute_sp_num_tokens,
    get_forward_context,
    is_forward_context_available,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    kMxfp4Static,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import _import_deep_gemm

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEQuantConfig,
    )
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

logger = init_logger(__name__)

FlashInferMoeEpKernel = Literal["cutedsl", "deep_gemm"]
FlashInferMoeEpWeightFormat = Literal["nvfp4", "mxfp4", "fp8_block"]
Sm90WeightFormat = Literal["fp8_block", "mxfp4"]
_WEIGHT_FORMATS: dict[QuantKey | None, FlashInferMoeEpWeightFormat] = {
    kNvfp4Static: "nvfp4",
    kMxfp4Static: "mxfp4",
    kFp8Static128BlockSym: "fp8_block",
}

# FP4 weights run on the Blackwell megakernels (SM107 included). Block FP8 and
# MXFP4 weights run on the Hopper pull-style CuTeDSL megakernels with FP8
# activations.
_SM90_CAPABILITY = (9, 0)
_BLACKWELL_CAPABILITIES = frozenset({(10, 0), (10, 3)})
_SM107_CAPABILITY = (10, 7)
_NVLINK_ONE_SIDED_CAPABILITIES = _BLACKWELL_CAPABILITIES | {_SM107_CAPABILITY}
_NVLINK_MAX_WORKSPACE_ROWS = 8192
_NVLINK_HIDDEN_ALIGN = 512
_NVLINK_INTER_ALIGN = 128
_NVLINK_MAX_TOP_K = 32
_STAGING_ROW_ALIGN_BYTES = 32
_MXFP8_BLOCK_SIZE = 32
_WARMED_NVLINK_SHARED_STAGERS: set[tuple[int, int, int, int, int, int]] = set()
_FORMAT_CAPABILITIES: dict[FlashInferMoeEpWeightFormat, frozenset[tuple[int, int]]] = {
    "nvfp4": _BLACKWELL_CAPABILITIES | {_SM107_CAPABILITY},
    "mxfp4": _BLACKWELL_CAPABILITIES | {_SM107_CAPABILITY, _SM90_CAPABILITY},
    "fp8_block": frozenset({_SM90_CAPABILITY}),
}
_SUPPORTED_CAPABILITIES = frozenset().union(*_FORMAT_CAPABILITIES.values())
_SM107_ROUTE_CHECK_ENV = "FLASHINFER_SM107_MEGA_CHECK_ROUTES"


def _current_capability() -> tuple[int, int] | None:
    capability = current_platform.get_device_capability()
    if capability is None:
        return None
    return capability.major, capability.minor


def supports_current_device() -> bool:
    return _current_capability() in _SUPPORTED_CAPABILITIES


def is_sm107_device() -> bool:
    return _current_capability() == _SM107_CAPABILITY


def _moe_ep_attr(name: str) -> Any:
    """Return an optional attribute from `flashinfer.moe_ep`, or None."""
    try:
        import flashinfer.moe_ep as moe_ep
    except ImportError:
        return None
    return getattr(moe_ep, name, None)


def uses_nvlink_one_sided(
    moe_backend: str,
    weight_format: FlashInferMoeEpWeightFormat | None,
    capability: tuple[int, int] | None = None,
    *,
    moe: FusedMoEConfig | None = None,
    hidden_dim: int | None = None,
    intermediate_size: int | None = None,
    top_k: int | None = None,
) -> bool:
    """Whether `moe_backend` + `weight_format` selects FlashInfer's
    NVLinkOneSided MXFP8xMXFP4 megakernel on Blackwell/Rubin."""
    if (
        moe_backend not in FLASHINFER_MOE_EP_BACKENDS
        or weight_format != "mxfp4"
        or flashinfer_moe_ep_backend_spec(moe_backend).kernel != "cutedsl"
    ):
        return False
    cap = _current_capability() if capability is None else capability
    if cap not in _NVLINK_ONE_SIDED_CAPABILITIES:
        return False
    cfg_name = (
        "Sm107_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig"
        if cap == _SM107_CAPABILITY
        else "Sm103_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig"
    )
    if _moe_ep_attr(cfg_name) is None:
        return False
    if moe is not None:
        if hidden_dim is None:
            hidden_dim = getattr(moe, "hidden_dim", None)
        if intermediate_size is None:
            intermediate_size = getattr(moe, "intermediate_size", None)
        if top_k is None:
            top_k = getattr(moe, "experts_per_token", None)
    return (
        (hidden_dim is None or hidden_dim % _NVLINK_HIDDEN_ALIGN == 0)
        and (intermediate_size is None or intermediate_size % _NVLINK_INTER_ALIGN == 0)
        and (top_k is None or top_k <= _NVLINK_MAX_TOP_K)
    )


def _nvlink_workspace_rows(max_num_tokens: int) -> int:
    cap = max(max_num_tokens, 1)
    return min(1 << (cap - 1).bit_length(), _NVLINK_MAX_WORKSPACE_ROWS)


def _validate_cpu_int_1d(counts: torch.Tensor) -> None:
    if (
        counts.device.type != "cpu"
        or counts.dtype not in (torch.int32, torch.int64)
        or counts.ndim != 1
    ):
        raise ValueError("FlashInfer MoE-EP requires 1D CPU integer DP token counts")


def runtime_max_tokens(
    counts: torch.Tensor | list[int] | tuple[int, ...],
    local_rows: int,
    rank: int,
    world_size: int,
    capacity: int,
) -> int:
    """Validate agreed per-rank token counts and return the EP-wide maximum."""
    if isinstance(counts, torch.Tensor):
        _validate_cpu_int_1d(counts)
        sizes = counts.tolist()
    else:
        sizes = [int(v) for v in counts]
    if len(sizes) != world_size:
        raise ValueError("FlashInfer MoE-EP requires one token count per EP rank")
    if not 0 <= rank < world_size or sizes[rank] != local_rows:
        raise ValueError(
            "FlashInfer MoE-EP DP metadata does not match the local input rows"
        )
    if min(sizes) < 0 or max(sizes) > capacity:
        raise ValueError(
            "FlashInfer MoE-EP DP token counts exceed the configured capacity"
        )
    return max(sizes)


def ep_slices(bound: int, rows: int, capacity: int) -> Iterator[tuple[slice, int]]:
    """Index local rows in synchronized EP waves of at most `capacity` tokens."""
    for start in range(0, max(bound, 1), capacity):
        size = min(bound - start, capacity)
        yield slice(min(start, rows), min(start + size, rows)), size


def _prepare_staging_inputs(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    topk_indices_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ensure 32-byte row alignment and contiguity for the CuTe DSL stager."""
    aligned = (
        hidden_states.is_contiguous()
        and hidden_states.data_ptr() % _STAGING_ROW_ALIGN_BYTES == 0
        and (hidden_states.stride(0) * hidden_states.element_size())
        % _STAGING_ROW_ALIGN_BYTES
        == 0
    )
    if not aligned:
        hidden_states = hidden_states.clone(memory_format=torch.contiguous_format)
    if topk_ids.dtype != topk_indices_dtype:
        topk_ids = topk_ids.to(topk_indices_dtype)
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(torch.float32)
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()
    return hidden_states, topk_ids, topk_weights


def sm90_weight_format(quant_config: FusedMoEQuantConfig) -> Sm90WeightFormat | None:
    """Weight format for the current Hopper device, if supported."""
    if _current_capability() != _SM90_CAPABILITY:
        return None
    if quant_config.use_fp8_w8a8 and quant_config.is_block_quantized:
        return "fp8_block"
    if quant_config.weight_quant_dtype == "mxfp4":
        return "mxfp4"
    return None


_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


@dataclass(frozen=True, slots=True)
class FlashInferMoeEpBackendSpec:
    kernel: FlashInferMoeEpKernel
    weight_formats: frozenset[FlashInferMoeEpWeightFormat]


@dataclass(frozen=True, slots=True)
class FlashInferMoeEpWeights:
    w13: torch.Tensor
    w2: torch.Tensor
    w13_scale: torch.Tensor | None = None
    w2_scale: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class FlashInferMoeEpSharedWeights:
    """Canonical MXFP8 E4M3 weights + UE8M0 scales of a single shared expert."""

    w13: torch.Tensor
    w2: torch.Tensor
    w13_scale: torch.Tensor
    w2_scale: torch.Tensor
    gate_up_clamp: float | None = None


class _FusedSharedExpertLinearMethod(QuantizeMethodBase):
    """Makes loader `process_weights_after_loading` a no-op so shared-expert
    MXFP8 weights/scales remain in canonical layout until `FlashInferMoeEp`
    ingests them."""

    supports_pre_processed_weights = False
    requires_device_loading = False

    def create_weights(self, layer: torch.nn.Module, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("_FusedSharedExpertLinearMethod wraps an existing linear")

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return

    def apply(self, layer: torch.nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("Fused shared-expert linear must not be invoked directly")


_FUSED_SHARED_EXPERT_LINEAR_METHOD = _FusedSharedExpertLinearMethod()


def _shared_mlp_gate_up_clamp(shared_experts: nn.Module) -> tuple[bool, float | None]:
    act_fn = getattr(shared_experts, "act_fn", None)
    if isinstance(act_fn, SiluAndMul):
        return True, None
    if isinstance(act_fn, SiluAndMulWithClamp) and (
        act_fn.alpha == 1.0 and act_fn.beta == 0.0
    ):
        return True, float(act_fn.swiglu_limit)
    return False, None


def _mxfp8_shared_linear_tensors(
    linear: nn.Module | None,
    rows: int | None = None,
    cols: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return `(weight, scale)` if `linear` is an unsharded unbiased MXFP8 E4M3
    linear whose 2D UE8M0 scale tiles `(rows, cols // 32)` (covering canonical
    `[1, 32]`/`[32, 32]` scales and DeepSeek-V4 `[128, 128]` `weight_scale_inv`)."""
    if (
        linear is None
        or getattr(linear, "bias", None) is not None
        or getattr(linear, "tp_size", 1) != 1
    ):
        return None
    w = getattr(linear, "weight", None)
    s = getattr(linear, "weight_scale", None)
    if s is None:
        s = getattr(linear, "weight_scale_inv", None)
    if not (isinstance(w, torch.Tensor) and isinstance(s, torch.Tensor)):
        return None
    if w.ndim != 2 or s.ndim != 2 or w.dtype != torch.float8_e4m3fn:
        return None
    if s.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        return None
    r, c = w.shape
    if (rows is not None and r != rows) or (cols is not None and c != cols):
        return None
    if c % _MXFP8_BLOCK_SIZE != 0:
        return None
    sr, sc = s.shape
    if sr <= 0 or sc <= 0 or r % sr != 0 or (c // _MXFP8_BLOCK_SIZE) % sc != 0:
        return None
    return w, s


def can_fuse_shared_experts(
    moe: FusedMoEConfig,
    shared_experts: nn.Module | None,
    *,
    weight_format: FlashInferMoeEpWeightFormat | None,
    shared_expert_gate: nn.Module | None = None,
    routed_input_transform: nn.Module | None = None,
    routed_output_transform: nn.Module | None = None,
    routed_scaling_factor: float = 1.0,
) -> bool:
    """Whether `shared_experts` is a single unsharded MXFP8 SwiGLU MLP that
    FlashInfer's NVLinkOneSided megakernel can fuse in-kernel."""
    # Reuse the existing MegaMoE shared-expert kill-switch rather than adding a new env.
    if (
        shared_experts is None
        or envs.VLLM_DISABLE_DSV4_MEGAMOE_SHARED_EXPERT_FUSION
        or not uses_nvlink_one_sided(moe.moe_backend, weight_format, moe=moe)
        or _moe_ep_attr("PrequantizedMoEWeightsWithSharedExpert") is None
        or moe.activation != MoEActivation.SILU
        or shared_expert_gate is not None
        or routed_input_transform is not None
        or routed_output_transform is not None
        or routed_scaling_factor != 1.0
        or moe.is_lora_enabled
        or not (moe.is_sequence_parallel or moe.tp_size == 1)
    ):
        return False
    # Reject MLPs with extra gates, norms, or direct parameters (e.g. Qwen3
    # gated shared experts whose `expert_gate` lives inside the MLP module).
    if {n for n, _ in shared_experts.named_children()} != {
        "gate_up_proj",
        "down_proj",
        "act_fn",
    } or any(True for _ in shared_experts.parameters(recurse=False)):
        return False
    act_ok, _ = _shared_mlp_gate_up_clamp(shared_experts)
    hidden, inter = moe.hidden_dim, moe.intermediate_size
    return (
        act_ok
        and _mxfp8_shared_linear_tensors(
            getattr(shared_experts, "gate_up_proj", None), 2 * inter, hidden
        )
        is not None
        and _mxfp8_shared_linear_tensors(
            getattr(shared_experts, "down_proj", None), hidden, inter
        )
        is not None
    )


def _expand_shared_scale(
    scale: torch.Tensor, rows: int, cols: int, device: torch.device
) -> torch.Tensor:
    s = scale.data.to(device=device).contiguous().view(torch.uint8)
    sr, sc = s.shape
    target_sc = cols // _MXFP8_BLOCK_SIZE
    if sr != rows:
        s = s.repeat_interleave(rows // sr, dim=0)
    if sc != target_sc:
        s = s.repeat_interleave(target_sc // sc, dim=1)
    return s.contiguous()


def extract_fused_shared_expert_weights(
    shared_experts: nn.Module,
    *,
    device: torch.device,
) -> FlashInferMoeEpSharedWeights:
    """Extract canonical MXFP8 weights and UE8M0 scales from a fused shared MLP."""
    w13_pair = _mxfp8_shared_linear_tensors(shared_experts.gate_up_proj)
    w2_pair = _mxfp8_shared_linear_tensors(shared_experts.down_proj)
    assert w13_pair is not None and w2_pair is not None
    act_ok, clamp = _shared_mlp_gate_up_clamp(shared_experts)
    if not act_ok:
        raise ValueError("Fused shared expert requires SwiGLU activation")
    w13, s13 = w13_pair
    w2, s2 = w2_pair
    return FlashInferMoeEpSharedWeights(
        w13=w13.data.to(device=device).contiguous(),
        w2=w2.data.to(device=device).contiguous(),
        w13_scale=_expand_shared_scale(s13, w13.shape[0], w13.shape[1], device),
        w2_scale=_expand_shared_scale(s2, w2.shape[0], w2.shape[1], device),
        gate_up_clamp=clamp,
    )


def release_fused_shared_expert_weights(shared_experts: nn.Module) -> None:
    """Release raw parameter storage after FlashInfer transforms the weights."""
    for linear in (shared_experts.gate_up_proj, shared_experts.down_proj):
        for param in linear.parameters(recurse=False):
            param.data = torch.empty(0, dtype=param.dtype, device=param.device)


def maybe_bind_fused_shared_experts(
    moe: FusedMoEConfig,
    routed_experts: RoutedExperts,
    shared_experts: nn.Module | None,
    *,
    shared_expert_gate: nn.Module | None = None,
    routed_input_transform: nn.Module | None = None,
    routed_output_transform: nn.Module | None = None,
    routed_scaling_factor: float = 1.0,
) -> bool:
    """Bind `shared_experts` onto `routed_experts` for in-kernel fusion when
    supported, returning True if fused."""
    if shared_experts is None or moe.moe_backend not in FLASHINFER_MOE_EP_BACKENDS:
        return False
    qm = getattr(routed_experts, "quant_method", None)
    qms = (qm, getattr(qm, "old_quant_method", None))
    is_mxfp4 = any(
        getattr(m, "weight_dtype", None) in ("mxfp4", "gpt_oss_mxfp4")
        or getattr(m, "mxfp4_backend", None) is not None
        for m in qms
        if m is not None
    )
    if not can_fuse_shared_experts(
        moe,
        shared_experts,
        weight_format="mxfp4" if is_mxfp4 else None,
        shared_expert_gate=shared_expert_gate,
        routed_input_transform=routed_input_transform,
        routed_output_transform=routed_output_transform,
        routed_scaling_factor=routed_scaling_factor,
    ):
        return False
    for linear in (shared_experts.gate_up_proj, shared_experts.down_proj):
        linear.quant_method = _FUSED_SHARED_EXPERT_LINEAR_METHOD
    # Keep outside routed_experts._modules so the parent MoE module retains its
    # original `load_weights`/`state_dict` parameter paths while
    # `_FusedSharedExpertLinearMethod` prevents linear post-load swizzling.
    object.__setattr__(routed_experts, "_fused_shared_experts", shared_experts)
    logger.info_once(
        "FlashInfer MoE-EP NVLinkOneSided: fusing MXFP8 shared expert into megakernel."
    )
    return True


@dataclass(frozen=True, slots=True)
class FlashInferMoeEpEpilogue:
    input_norm_const: float = 1.0
    fc1_alpha: torch.Tensor | None = None
    fc2_alpha: torch.Tensor | None = None
    fc1_norm_const: torch.Tensor | None = None


_BACKEND_SPECS = {
    FLASHINFER_MOE_EP_CUTEDSL: FlashInferMoeEpBackendSpec(
        kernel="cutedsl",
        weight_formats=frozenset({"nvfp4", "mxfp4", "fp8_block"}),
    ),
    FLASHINFER_MOE_EP_DEEP_GEMM: FlashInferMoeEpBackendSpec(
        kernel="deep_gemm",
        weight_formats=frozenset({"mxfp4"}),
    ),
}

assert frozenset(_BACKEND_SPECS) == FLASHINFER_MOE_EP_BACKENDS


def flashinfer_moe_ep_backend_spec(
    moe_backend: str,
) -> FlashInferMoeEpBackendSpec:
    try:
        return _BACKEND_SPECS[moe_backend]
    except KeyError:
        raise ValueError(
            f"{moe_backend!r} is not a FlashInfer MoE-EP backend; expected "
            f"one of {sorted(_BACKEND_SPECS)}"
        ) from None


def flashinfer_moe_ep_unsupported_reasons(
    moe: FusedMoEConfig,
    weight_key: QuantKey | None,
    activation_key: QuantKey | None,
) -> tuple[str, ...]:
    """Deployment constraints of the megakernel beyond the framework's checks.

    `activation_key` is `None` for MXFP4 checkpoints (the kernel quantizes
    bf16 activations itself) but marks a W4A16 recipe for NVFP4 weights.
    """
    spec = flashinfer_moe_ep_backend_spec(moe.moe_backend)
    capability = _current_capability()
    unsupported: list[str] = []
    weight_format = _WEIGHT_FORMATS.get(weight_key)
    if weight_format is None:
        unsupported.append(f"weight scheme {weight_key}")
    elif weight_format not in spec.weight_formats:
        unsupported.append(f"{weight_format.upper()} weights")
    elif capability not in _FORMAT_CAPABILITIES[weight_format]:
        unsupported.append(f"{weight_format.upper()} weights on this GPU")
    elif spec.kernel == "deep_gemm" and capability == _SM90_CAPABILITY:
        unsupported.append("FlashInfer DeepGEMM kernel on Hopper")
    elif spec.kernel == "deep_gemm" and capability not in _BLACKWELL_CAPABILITIES:
        unsupported.append(f"{weight_format.upper()} weights on this GPU")
    if weight_key == kNvfp4Static and activation_key is None:
        unsupported.append("A16 activations with NVFP4 weights")
    if weight_key == kFp8Static128BlockSym and activation_key != kFp8Dynamic128Sym:
        unsupported.append(f"activation scheme {activation_key} with block FP8")
    if moe.skip_final_all_reduce:
        unsupported.append("skip_final_all_reduce")
    if moe.in_dtype != torch.bfloat16:
        unsupported.append(f"activation dtype {moe.in_dtype}")
    nvlink_one_sided = uses_nvlink_one_sided(
        moe.moe_backend, weight_format, capability, moe=moe
    )
    if moe.activation == MoEActivation.SITU:
        if not nvlink_one_sided:
            unsupported.append("SiTU activation")
        else:
            betas = (moe.activation_situ_beta, moe.activation_situ_linear_beta)
            if any(b is None or not math.isfinite(b) or b <= 0 for b in betas):
                unsupported.append("SiTU activation without positive finite betas")
            if moe.swiglu_limit is not None:
                unsupported.append("SiTU activation with swiglu_limit")
    if moe.swiglu_alpha is not None or moe.swiglu_beta is not None:
        unsupported.append("custom SwiGLU alpha or beta")
    if (
        spec.kernel == "deep_gemm"
        and moe.routing_method is not RoutingMethodType.DeepseekV4
    ):
        unsupported.append(f"routing method {moe.routing_method.name}")

    vllm_config = get_current_vllm_config()
    if vllm_config.weight_transfer_config is not None:
        unsupported.append("runtime weight transfer")
    if vllm_config.parallel_config.enable_dbo:
        unsupported.append("dual batch overlap")
    # NVSHMEM bootstrap needs global ranks, which stateless EP groups lack.
    if (
        spec.kernel == "cutedsl"
        and capability == _SM107_CAPABILITY
        and vllm_config.parallel_config.enable_elastic_ep
    ):
        unsupported.append("Elastic EP on SM107")
    # FlashInfer keeps a per-expert scale of the Hopper MXFP4 weights outside
    # the layer parameters, and NVLinkOneSided uses block-major / die-local
    # weight layouts that EPLB cannot permute in place.
    if vllm_config.parallel_config.enable_eplb and (
        spec.kernel == "deep_gemm"
        or (weight_format == "mxfp4" and capability == _SM90_CAPABILITY)
        or nvlink_one_sided
    ):
        unsupported.append("EPLB")
    return tuple(unsupported)


def validate_flashinfer_moe_ep_layer(layer: RoutedExperts) -> None:
    if layer.expert_map_manager.placement_strategy != "linear":
        raise ValueError(
            f"{layer.moe_config.moe_backend} requires contiguous linear "
            "expert placement"
        )


def apply_topk_in_fc1(
    moe: FusedMoEConfig,
    *,
    apply_router_weight_on_input: bool = False,
) -> bool:
    return (
        apply_router_weight_on_input
        or moe.routing_method is RoutingMethodType.DeepseekV4
    )


def _dequant_mxfp4_ue8m0_gran32(
    packed: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    raw = packed.view(torch.uint8)
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=raw.device)
    values = torch.empty(
        raw.shape[0],
        raw.shape[1] * 2,
        dtype=torch.float32,
        device=raw.device,
    )
    values[:, ::2] = lut[(raw & 0x0F).to(torch.int64)]
    values[:, 1::2] = lut[(raw >> 4).to(torch.int64)]
    encoded_scale = (
        scale
        if scale.dtype == torch.float8_e8m0fnu
        else scale.view(torch.float8_e8m0fnu)
    )
    decoded_scale = encoded_scale.float()
    return (values * decoded_scale.repeat_interleave(32, dim=-1)).to(torch.bfloat16)


def _dequant_mxfp4_experts(
    weight: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    num_experts, output_size, packed_input_size = weight.shape
    result = torch.empty(
        num_experts,
        output_size,
        packed_input_size * 2,
        dtype=torch.bfloat16,
        device=weight.device,
    )
    for expert_id in range(num_experts):
        result[expert_id] = _dequant_mxfp4_ue8m0_gran32(
            weight[expert_id], scale[expert_id]
        )
    return result


def mxfp4_moe_ep_weights(
    moe_backend: str,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    top_k: int | None = None,
) -> FlashInferMoeEpWeights:
    spec = flashinfer_moe_ep_backend_spec(moe_backend)
    if (
        spec.kernel == "deep_gemm"
        or is_sm107_device()
        or _current_capability() == _SM90_CAPABILITY
        or uses_nvlink_one_sided(
            moe_backend,
            "mxfp4",
            hidden_dim=w13.shape[-1] * 2,
            intermediate_size=w2.shape[-1] * 2,
            top_k=top_k,
        )
    ):
        return FlashInferMoeEpWeights(w13, w2, w13_scale, w2_scale)
    return FlashInferMoeEpWeights(
        w13=_dequant_mxfp4_experts(w13, w13_scale),
        w2=_dequant_mxfp4_experts(w2, w2_scale),
    )


# The SM90 FP8 megakernel folds SwiGLU over FC1 rows ordered
# [pair, {gate, up}, _SM90_GATE_UP_INTERLEAVE].
_SM90_GATE_UP_INTERLEAVE = 8
_FP8_BLOCK = 128
# The SM90 FP8 megakernel runs its whole token buffer, with a launch geometry
# picked for that size, so small batches get small buffers of their own.
_SM90_WORKSPACE_CAPACITIES = (64, 256, 1024)


def sm90_fp8_block_moe_ep_weights(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reorder block-FP8 `w13` (gate rows, then up rows) for the SM90 kernel.

    After the gate/up interleave a 128-row scale block holds 64 gate and 64 up
    rows from two checkpoint blocks. Both take the larger of the two scales and
    the other half is rescaled. Power-of-two scales make that an exponent
    shift, so only values that drop out of the E4M3 normal range round.

    Args:
        w13: `(E, 2 * I, H)` E4M3 weights.
        w13_scale: `(E, 2 * I / 128, H / 128)` float32 dequantization scales.

    Returns:
        The `(E, 2 * I, H)` weights in kernel row order and their
        `(E, 2 * I / 128, H / 128)` scales.

    """
    num_experts, two_i, hidden = w13.shape
    intermediate = two_i // 2
    num_blocks = intermediate // _FP8_BLOCK
    assert intermediate % _FP8_BLOCK == 0 and hidden % _FP8_BLOCK == 0, w13.shape
    assert w13_scale.shape == (num_experts, 2 * num_blocks, hidden // _FP8_BLOCK)
    gate_scale, up_scale = w13_scale.split(num_blocks, dim=1)
    shared_scale = torch.maximum(gate_scale, up_scale)
    out = torch.empty_like(w13)
    # One expert at a time bounds the float32 temporaries.
    for expert in range(num_experts):
        scale = torch.stack((gate_scale[expert], up_scale[expert]))
        ratio = (scale / shared_scale[expert]).repeat_interleave(_FP8_BLOCK, 1)
        ratio = ratio.repeat_interleave(_FP8_BLOCK, 2)
        halves = w13[expert].view(2, intermediate, hidden).float() * ratio
        out[expert] = (
            halves.to(w13.dtype)
            .view(2, intermediate // _SM90_GATE_UP_INTERLEAVE, -1, hidden)
            .transpose(0, 1)
            .reshape(two_i, hidden)
        )
    return out, shared_scale.repeat_interleave(2, dim=1).contiguous()


class _FlashInferMoeEpApi:
    def __init__(self) -> None:
        try:
            from flashinfer.moe_ep import (
                BootstrapConfig,
                DeepGemmMegaMoeConfig,
                FleetParams,
                MegaConfig,
                MoEEpMegaLayer,
                MoEEpTensors,
                MoEWeightPack,
                Nvfp4CutedslMegaMoeConfig,
                PrequantizedMoEWeights,
                Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig,
                Sm90PullFp8MegaMoeConfig,
                Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig,
                Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
            )
        except ImportError as err:
            raise RuntimeError(
                "FlashInfer MoE-EP requires the public API shipped with "
                "FlashInfer 0.7.3 or newer"
            ) from err

        self.BootstrapConfig = BootstrapConfig
        self.DeepGemmMegaMoeConfig = DeepGemmMegaMoeConfig
        self.FleetParams = FleetParams
        self.MegaConfig = MegaConfig
        self.MoEEpMegaLayer = MoEEpMegaLayer
        self.MoEEpTensors = MoEEpTensors
        self.MoEWeightPack = MoEWeightPack
        self.Nvfp4CutedslMegaMoeConfig = Nvfp4CutedslMegaMoeConfig
        self.PrequantizedMoEWeights = PrequantizedMoEWeights
        self.Sm90PullFp8MegaMoeConfig = Sm90PullFp8MegaMoeConfig
        self.Sm90Mxfp4MegaMoeConfig = Sm90_Fp8_Mxfp4_Bf16_PullCutedsl_MegaMoeConfig
        self.Sm107Nvfp4MegaMoeConfig = Sm107_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
        self.Sm107Mxfp4MegaMoeConfig = Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig

        # Optional NVLinkOneSided API (FlashInfer #10057).
        self.PrequantizedMoEWeightsWithSharedExpert = _moe_ep_attr(
            "PrequantizedMoEWeightsWithSharedExpert"
        )
        self.Sm103NVLinkOneSidedMegaMoeConfig = _moe_ep_attr(
            "Sm103_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig"
        )
        self.Sm107NVLinkOneSidedMegaMoeConfig = _moe_ep_attr(
            "Sm107_Mxfp8_Mxfp4_Bf16_NVLinkOneSided_MegaMoeConfig"
        )


def _load_flashinfer_moe_ep_api() -> _FlashInferMoeEpApi:
    return _FlashInferMoeEpApi()


def _expose_deep_gemm_to_flashinfer() -> None:
    deep_gemm = _import_deep_gemm()
    if deep_gemm is None:
        raise RuntimeError(
            "FlashInfer MoE-EP DeepGEMM requires a usable DeepGEMM installation"
        )
    sys.modules.setdefault("deep_gemm", deep_gemm)


class FlashInferMoeEp:
    def __init__(
        self,
        moe: FusedMoEConfig,
        weights: FlashInferMoeEpWeights,
        epilogue: FlashInferMoeEpEpilogue | None = None,
        *,
        apply_topk_in_fc1: bool,
        weight_format: FlashInferMoeEpWeightFormat,
        shared_weights: FlashInferMoeEpSharedWeights | None = None,
    ) -> None:
        spec = flashinfer_moe_ep_backend_spec(moe.moe_backend)
        if spec.kernel == "deep_gemm":
            _expose_deep_gemm_to_flashinfer()
        api = _load_flashinfer_moe_ep_api()
        if epilogue is None:
            epilogue = FlashInferMoeEpEpilogue()
        ep_group = get_ep_group()
        capability = _current_capability()
        sm107 = capability == _SM107_CAPABILITY
        nvlink_one_sided = uses_nvlink_one_sided(
            moe.moe_backend, weight_format, capability, moe=moe
        )
        if shared_weights is not None and not nvlink_one_sided:
            raise ValueError(
                "Fused shared experts require FlashInfer NVLinkOneSided MegaMoE"
            )
        # NVSHMEM CuTeDSL megakernels broadcast the NVSHMEM unique id over the
        # CPU group once at start-up. DeepGEMM and NVLinkOneSided (PyTorch
        # symmetric memory) require the EP device group.
        process_group = (
            ep_group.cpu_group
            if spec.kernel == "cutedsl" and not nvlink_one_sided
            else ep_group.device_group
        )
        workspace_rows = (
            _nvlink_workspace_rows(moe.max_num_tokens)
            if nvlink_one_sided
            else moe.max_num_tokens
        )
        bootstrap = api.BootstrapConfig(
            world_size=ep_group.world_size,
            rank=ep_group.rank_in_group,
            process_group=process_group,
            device=torch.accelerator.current_device_index(),
        )
        fleet_params = api.FleetParams(
            num_experts=moe.num_experts,
            max_tokens_per_rank=workspace_rows,
            token_hidden_size=moe.hidden_dim,
        )
        sm90_format: Sm90WeightFormat | None = (
            "fp8_block"
            if weight_format == "fp8_block"
            else (
                "mxfp4"
                if capability == _SM90_CAPABILITY and weight_format == "mxfp4"
                else None
            )
        )
        sm107_mxfp4 = sm107 and weight_format == "mxfp4" and not nvlink_one_sided
        if (
            sm107
            and not nvlink_one_sided
            and moe.routing_method is RoutingMethodType.DeepseekV4
        ):
            # The DeepSeek-V4 router can return non-finite scores on valid routes,
            # which FlashInfer 0.7.3's SM107 route check turns into a device assert.
            os.environ.setdefault(_SM107_ROUTE_CHECK_ENV, "0")
        if sm90_format == "fp8_block":
            megakernel = api.Sm90PullFp8MegaMoeConfig(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                fp8_scale_mode="blockwise",
                gate_up_clamp=moe.swiglu_limit,
            )
        elif sm90_format == "mxfp4":
            megakernel = api.Sm90Mxfp4MegaMoeConfig(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                gate_up_clamp=moe.swiglu_limit,
            )
        elif nvlink_one_sided:
            config_cls = (
                api.Sm107NVLinkOneSidedMegaMoeConfig
                if sm107
                else api.Sm103NVLinkOneSidedMegaMoeConfig
            )
            assert config_cls is not None
            nvlink_kwargs: dict[str, Any] = (
                {
                    "activation": "situ",
                    "situ_beta": moe.activation_situ_beta,
                    "situ_linear_beta": moe.activation_situ_linear_beta,
                    "gate_up_clamp": None,
                }
                if getattr(moe, "activation", MoEActivation.SILU) == MoEActivation.SITU
                else {"gate_up_clamp": moe.swiglu_limit}
            )
            if shared_weights is not None:
                nvlink_kwargs.update(
                    shared_expert="fp8_in_kernel",
                    shared_gate_up_clamp=shared_weights.gate_up_clamp,
                    shared_bf16_rounding=False,
                )
            megakernel = config_cls(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                routing_weights_after_fc2=not apply_topk_in_fc1,
                reduce_topk_in_kernel=False,
                **nvlink_kwargs,
            )
        elif spec.kernel == "cutedsl":
            scale_kwargs: dict[str, Any] = {}
            if sm107_mxfp4:
                # MXFP4 weights with MXFP8 activations, which have no global scales.
                config_cls = api.Sm107Mxfp4MegaMoeConfig
            else:
                config_cls = (
                    api.Sm107Nvfp4MegaMoeConfig
                    if sm107
                    else api.Nvfp4CutedslMegaMoeConfig
                )
                scale_kwargs = {
                    "input_norm_const": epilogue.input_norm_const,
                    "fc1_alpha": None,
                    "fc2_alpha": None,
                    "fc1_norm_const": None,
                }
            # In-kernel fc2 reduce keeps its default (off).
            megakernel = config_cls(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                gate_up_clamp=moe.swiglu_limit,
                fast_math=True,
                apply_routing_weights_before_fc2=apply_topk_in_fc1,
                combine_dtype="bf16",
                knobs=None,
                **scale_kwargs,
            )
        else:
            megakernel = api.DeepGemmMegaMoeConfig(
                intermediate_size=moe.intermediate_size,
                top_k=moe.experts_per_token,
                activation_clamp=moe.swiglu_limit,
                fast_math=True,
            )
        if sm90_format == "fp8_block":
            # The oracle already put w13 in the kernel's row order
            # (sm90_fp8_block_moe_ep_weights); the kernel reads (E, K, N) views
            # with K contiguous.
            assert weights.w13_scale is not None and weights.w2_scale is not None
            weight_pack = None
            backend = api.MegaConfig(
                megakernel=megakernel,
                quantize_input=True,
                preprocess_weights=False,
                transformed_weights=(
                    (weights.w13.transpose(1, 2), weights.w13_scale, None, None),
                    (weights.w2.transpose(1, 2), weights.w2_scale, None, None),
                ),
            )
        else:
            if nvlink_one_sided:
                if weights.w13_scale is not None and weights.w2_scale is not None:
                    pack_kwargs: dict[str, Any] = {
                        "w13": weights.w13.view(torch.uint8),
                        "w2": weights.w2.view(torch.uint8),
                        "w13_scale": weights.w13_scale.view(torch.uint8),
                        "w2_scale": weights.w2_scale.view(torch.uint8),
                    }
                    if shared_weights is not None:
                        assert api.PrequantizedMoEWeightsWithSharedExpert is not None
                        weight_pack = api.PrequantizedMoEWeightsWithSharedExpert(
                            **pack_kwargs,
                            shared_w13=shared_weights.w13,
                            shared_w2=shared_weights.w2,
                            shared_w13_scale=shared_weights.w13_scale,
                            shared_w2_scale=shared_weights.w2_scale,
                        )
                    else:
                        weight_pack = api.PrequantizedMoEWeights(**pack_kwargs)
                else:
                    assert shared_weights is None
                    weight_pack = api.MoEWeightPack(w13=weights.w13, w2=weights.w2)
            else:
                w13_scale, w2_scale = weights.w13_scale, weights.w2_scale
                if sm107_mxfp4:
                    # FlashInfer takes the MXFP4 block scales typed as E8M0.
                    assert w13_scale is not None and w2_scale is not None
                    w13_scale = w13_scale.view(torch.float8_e8m0fnu)
                    w2_scale = w2_scale.view(torch.float8_e8m0fnu)
                # Packed SM90 MXFP4 goes in as loaded: FlashInfer folds its E8M0
                # scales into the kernel layout instead of requantizing.
                weight_pack_cls = (
                    api.PrequantizedMoEWeights
                    if sm90_format == "mxfp4"
                    else api.MoEWeightPack
                )
                weight_pack = weight_pack_cls(
                    w13=weights.w13,
                    w2=weights.w2,
                    w13_scale=w13_scale,
                    w2_scale=w2_scale,
                )
            backend = api.MegaConfig(
                megakernel=megakernel,
                quantize_input=True,
                preprocess_weights=True,
            )

        self._moe_ep_tensors_cls = api.MoEEpTensors
        tensor_params = inspect.signature(api.MoEEpTensors).parameters
        self._accepts_runtime_max_tokens = (
            "runtime_max_tokens_per_rank" in tensor_params
        )
        self._accepts_output = "output" in tensor_params
        self._mega_layer: Any | None = api.MoEEpMegaLayer(
            bootstrap,
            fleet_params,
            weight_pack,
            backend,
        )
        # Created collectively, in the same order on every EP rank.
        self._workspaces: list[tuple[int, Any]] = []
        if sm90_format is not None:
            self._workspaces = [
                (capacity, self._mega_layer.create_workspace(capacity))
                for capacity in _SM90_WORKSPACE_CAPACITIES
                if capacity < moe.max_num_tokens
            ]
        self._device = weights.w13.device
        self._hidden_size = moe.hidden_dim
        self._intermediate_size = moe.intermediate_size
        self._max_num_tokens = moe.max_num_tokens
        self._workspace_rows = workspace_rows
        self._num_experts = moe.num_experts
        self._top_k = moe.experts_per_token
        self._ep_rank = ep_group.rank_in_group
        self._ep_world_size = ep_group.world_size
        self._dp_size = getattr(moe, "dp_size", ep_group.world_size)
        self._sp_size = getattr(moe, "sp_size", 1)
        self._pcp_size = getattr(moe, "pcp_size", 1)
        self._epilogue: FlashInferMoeEpEpilogue | None = epilogue
        self._nvlink_one_sided = nvlink_one_sided
        self._has_fused_shared_experts = shared_weights is not None
        # NVLinkOneSided (SM100/SM103/SM107) and Blackwell DeepSeek-V4 support
        # zero-copy workspace output views; legacy SM107 uses owned output.
        self._return_workspace_view = nvlink_one_sided or (
            moe.routing_method is RoutingMethodType.DeepseekV4 and not sm107
        )
        self._sm90_format = sm90_format
        logger.info_once(
            "FlashInfer MoE-EP megakernel: %s (fused_shared_experts=%s)",
            type(megakernel).__name__,
            self._has_fused_shared_experts,
        )

    @property
    def has_fused_shared_experts(self) -> bool:
        return self._has_fused_shared_experts

    @property
    def can_overlap_shared_experts(self) -> bool:
        return False

    @property
    def output_is_reduced(self) -> bool:
        return True

    @property
    def topk_indices_dtype(self) -> torch.dtype:
        # The SM90 MXFP4 kernel takes int64 expert ids.
        return torch.int64 if self._sm90_format == "mxfp4" else torch.int32

    @property
    def is_monolithic(self) -> bool:
        return False

    def _tensors(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        runtime_max_tokens_per_rank: int | None = None,
        output: torch.Tensor | None = None,
    ) -> Any:
        epilogue = cast(FlashInferMoeEpEpilogue, self._epilogue)
        kwargs: dict[str, Any] = {
            "hidden_states": hidden_states,
            "topk_ids": topk_ids,
            "topk_weights": topk_weights,
            "fc1_alpha": epilogue.fc1_alpha,
            "fc2_alpha": epilogue.fc2_alpha,
            "fc1_norm_const": epilogue.fc1_norm_const,
        }
        if self._accepts_runtime_max_tokens and runtime_max_tokens_per_rank is not None:
            kwargs["runtime_max_tokens_per_rank"] = runtime_max_tokens_per_rank
        if self._accepts_output and output is not None:
            kwargs["output"] = output
        return self._moe_ep_tensors_cls(**kwargs)

    def _runtime_max_tokens(self, local_rows: int) -> int:
        """Resolve the agreed EP-wide max token count for an NVLinkOneSided call."""
        dp_metadata = (
            get_forward_context().dp_metadata
            if is_forward_context_available()
            else None
        )
        if dp_metadata is not None:
            if dp_metadata.local_sizes is not None:
                counts: torch.Tensor | list[int] | tuple[int, ...] = (
                    dp_metadata.local_sizes
                )
            elif self._sp_size > 1 or self._pcp_size > 1:
                _validate_cpu_int_1d(dp_metadata.num_tokens_across_dp_cpu)
                counts = _compute_sp_num_tokens(
                    dp_metadata.num_tokens_across_dp_cpu,
                    self._sp_size,
                    self._pcp_size,
                    use_ep=True,
                )
            else:
                counts = dp_metadata.num_tokens_across_dp_cpu
            expected = self._dp_size * self._sp_size * self._pcp_size
            if (
                self._sp_size == 1
                and expected > 0
                and self._ep_world_size > expected
                and self._ep_world_size % expected == 0
            ):
                # Non-SP MoE layers (e.g. Glm4Moe) replicate each (dp, pcp) batch
                # across TP ranks in the (dp, pcp, tp)-ordered EP group, so
                # sp_local_sizes(sp_size=1) and num_tokens_across_dp_cpu carry
                # only `dp_size * pcp_size` entries.
                tp_in_ep = self._ep_world_size // expected
                if isinstance(counts, torch.Tensor):
                    _validate_cpu_int_1d(counts)
                    if counts.numel() == expected:
                        counts = counts.repeat_interleave(tp_in_ep)
                elif len(counts) == expected:
                    counts = [v for v in counts for _ in range(tp_in_ep)]
            return runtime_max_tokens(
                counts,
                local_rows,
                self._ep_rank,
                self._ep_world_size,
                self._max_num_tokens,
            )
        if is_forward_context_available() and self._dp_size > 1:
            raise ValueError(
                "FlashInfer NVLinkOneSided MoE-EP requires synchronized "
                "DP metadata when DP > 1"
            )
        if local_rows < 0 or local_rows > self._max_num_tokens:
            raise ValueError(
                f"FlashInfer MoE-EP got {local_rows} tokens, but "
                f"the configured capacity is {self._max_num_tokens}"
            )
        return local_rows

    def __call__(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._mega_layer is None:
            raise RuntimeError("FlashInfer MoE-EP layer was destroyed")
        rows = hidden_states.shape[0]
        if rows > self._max_num_tokens:
            raise ValueError(
                f"FlashInfer MoE-EP got {rows} tokens, but "
                f"the workspace supports at most {self._max_num_tokens}"
            )
        use_workspace_view = (
            output is None
            and self._return_workspace_view
            and bool(getattr(self._mega_layer, "supports_output_view", False))
        )
        if self._nvlink_one_sided:
            bound = self._runtime_max_tokens(rows)
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                is_padding = get_forward_context().is_padding
                if is_padding is not None:
                    topk_ids = topk_ids.masked_fill(is_padding[:rows, None], -1)
            hidden_states, topk_ids, topk_weights = _prepare_staging_inputs(
                hidden_states,
                topk_ids,
                topk_weights,
                topk_indices_dtype=self.topk_indices_dtype,
            )
            if bound <= self._workspace_rows:
                tensors = self._tensors(
                    hidden_states,
                    topk_ids,
                    topk_weights,
                    runtime_max_tokens_per_rank=bound,
                    output=output,
                )
                return self._mega_layer.forward(
                    tensors,
                    workspace=None,
                    return_workspace_view=use_workspace_view,
                )
            # MoE is row-local after routing; ranks with an empty slice must
            # still enter every wave to service remote expert routes.
            out = (
                hidden_states.new_empty(rows, self._hidden_size)
                if output is None
                else output
            )
            for part, peer_max in ep_slices(bound, rows, self._workspace_rows):
                wave_out = out[part]
                wave_tensors = self._tensors(
                    hidden_states[part],
                    topk_ids[part],
                    topk_weights[part],
                    runtime_max_tokens_per_rank=peer_max,
                    output=wave_out,
                )
                wave_res = self._mega_layer.forward(
                    wave_tensors,
                    workspace=None,
                    return_workspace_view=False,
                )
                if wave_res is not wave_out:
                    wave_out.copy_(wave_res)
            return out

        tensors = self._tensors(
            hidden_states, topk_ids.to(self.topk_indices_dtype), topk_weights
        )
        return self._mega_layer.forward(
            tensors,
            workspace=self._workspace(),
            return_workspace_view=self._return_workspace_view
            and getattr(self._mega_layer, "supports_output_view", False),
        )

    def _workspace(self) -> Any | None:
        """The smallest workspace that fits the batch on every EP rank.

        All ranks must use the same buffer, so without the DP-wide token
        counts this falls back to the default workspace.
        """
        if not self._workspaces or not is_forward_context_available():
            return None
        dp_metadata = get_forward_context().dp_metadata
        if dp_metadata is None:
            return None
        num_tokens = int(dp_metadata.num_tokens_across_dp_cpu.max())
        for capacity, workspace in self._workspaces:
            if num_tokens <= capacity:
                return workspace
        return None

    @torch.inference_mode()
    def warmup(self) -> None:
        if self._mega_layer is None:
            return
        hidden_states = torch.zeros(
            1,
            self._hidden_size,
            dtype=torch.bfloat16,
            device=self._device,
        )
        topk_ids = (
            torch.arange(
                self._top_k, dtype=self.topk_indices_dtype, device=self._device
            )
            .mul_(self._num_experts // self._top_k)
            .view(1, self._top_k)
        )
        topk_weights = torch.full(
            (1, self._top_k),
            1.0 / self._top_k,
            dtype=torch.float32,
            device=self._device,
        )
        tensors = self._tensors(
            hidden_states,
            topk_ids,
            topk_weights,
            runtime_max_tokens_per_rank=1 if self._nvlink_one_sided else None,
        )
        self._mega_layer.warmup(tensors)
        if self._nvlink_one_sided and self._has_fused_shared_experts:
            # First warmup compiled all main megakernels; pre-compile only the
            # rank-local shared-expert CuTe DSL stagers across tactic capacities
            # (zero collectives/syncs) so CUDA graph capture hits warm kernels.
            stager_key = (
                self._hidden_size,
                self._intermediate_size,
                self._num_experts,
                self._top_k,
                self._ep_world_size,
                self._workspace_rows,
            )
            if stager_key not in _WARMED_NVLINK_SHARED_STAGERS:
                stage_fn = getattr(
                    self._mega_layer, "stage_inputs", self._mega_layer.warmup
                )
                for k in range(1, self._workspace_rows.bit_length()):
                    stage_fn(
                        self._tensors(
                            hidden_states,
                            topk_ids,
                            topk_weights,
                            runtime_max_tokens_per_rank=1 << k,
                        )
                    )
                _WARMED_NVLINK_SHARED_STAGERS.add(stager_key)
        for _, workspace in self._workspaces:
            self._mega_layer.warmup(tensors, workspace=workspace)

    def kernel_weights(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Kernel-resident fc1 weight, fc1 scales, fc2 weight, fc2 scales.

        Contiguous per-expert views alias the memory read by the megakernel.
        FP4 data and scales use uint8. Block-FP8 weights keep FP8.
        """
        layer = self._mega_layer
        if layer is None:
            raise RuntimeError("FlashInfer MoE-EP layer was destroyed")
        get_weights = getattr(layer, "get_transformed_weights", None)
        # FlashInfer 0.7.3–0.7.5 predate the public accessor.
        weights = get_weights() if get_weights is not None else layer._transformed
        # The SM90 legs end in two scale slots: unused by blockwise FP8, while
        # MXFP4 keeps a per-expert scale there (hence no EPLB). With a fused
        # shared expert, NVLinkOneSided appends two shared-expert legs after
        # the routed legs.
        (fc1_weight, fc1_sf, *_), (fc2_weight, fc2_sf, *_), *_ = weights
        # Block-FP8 weights keep their dtype, so the layer holds the kernel's
        # FP8 runtime layout that preprocessed-weight loading rebuilds from.
        as_bytes = self._sm90_format != "fp8_block"
        return (
            _expert_major_bytes(fc1_weight, as_bytes),
            _expert_major_bytes(fc1_sf, as_bytes),
            _expert_major_bytes(fc2_weight, as_bytes),
            _expert_major_bytes(fc2_sf, as_bytes),
        )

    def expert_weight_views(self) -> tuple[torch.Tensor, ...]:
        """Kernel weight views and per-expert epilogue tensors."""
        epilogue = cast(FlashInferMoeEpEpilogue, self._epilogue)
        vectors = (epilogue.fc1_alpha, epilogue.fc2_alpha, epilogue.fc1_norm_const)
        return (*self.kernel_weights(), *(v for v in vectors if v is not None))

    def destroy(self) -> None:
        mega_layer = self._mega_layer
        if mega_layer is None:
            return
        mega_layer.destroy()
        self._mega_layer = None
        self._workspaces = []
        self._epilogue = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.destroy()


def _expert_major_bytes(tensor: torch.Tensor, as_bytes: bool = True) -> torch.Tensor:
    """Contiguous storage of a per-expert kernel tensor, 1-byte dtypes as uint8
    unless `as_bytes` is False.

    The CuTeDSL kernel keeps (E, K, N) transpose views over (E, N, K) storage.
    """
    if not tensor.is_contiguous():
        tensor = tensor.transpose(1, 2)
    if not tensor.is_contiguous():
        raise ValueError(f"expert tensor is not expert-major: {tensor.stride()}")
    if as_bytes and tensor.element_size() == 1:
        return tensor.view(torch.uint8)
    return tensor
