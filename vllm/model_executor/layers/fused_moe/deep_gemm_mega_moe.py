# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepGEMM MegaMoE experts: fused EP dispatch, expert GEMMs and combine.

Each `MEGA_MOE_*` format is one row of the feature matrix. MX weights and
activations carry one UE8M0 scale per 1x32 block (`MEGA_MOE_MXFP4_SM90`
activations use one FP32 scale per 1x128 block). NVFP4 weights carry one
E4M3 scale per 1x16 block plus a per-expert FP32 global scale; NVFP4 dispatch
scales each token by its own FP32 scale. `MEGA_MOE_FP8_BLOCK_SM90` weights
carry one FP32 scale per 128x128 block.
"""

import contextlib
import json
import math
import os
import socket
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from inspect import signature
from typing import Any, ClassVar, Literal

import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_ep_group
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.prepare_megamoe import (
    prepare_megamoe_inputs,
    prepare_megamoe_nvfp4_inputs,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    FP8_DTYPE,
    GroupShape,
    QuantKey,
    ScaleDesc,
    kMxfp8Dynamic,
    kNvfp4DynamicToken,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, round_up

logger = init_logger(__name__)

_MEGA_MOE_CALL_SEQ = 0
_MEGA_MOE_CAPTURE_SEQ = 0
_MEGA_MOE_CAPTURED_WEIGHT_KEYS: set[tuple[Any, ...]] = set()
# Per-rank persistent JSONL handles. Opening/closing a file on every launch is
# the kind of per-call I/O that perturbs launch timing enough to hide the race,
# so each rank keeps one append handle open for the whole process.
_MEGA_MOE_CAPTURE_FILES: dict[str, Any] = {}
# Bounded ring of saved PT payload paths per rank. A hang lands at an
# unpredictable launch index, so keeping only the most recent K payloads bounds
# disk use while still preserving the inputs of the launch that deadlocked.
_MEGA_MOE_CAPTURE_PT: dict[str, "deque[str]"] = {}


def _mega_moe_tensor_metadata(value: Any) -> dict[str, Any] | list[Any] | None:
    """Return replay metadata without synchronizing or copying device data."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "stride": list(value.stride()),
            "device": str(value.device),
            "data_ptr": hex(value.data_ptr()),
            "storage_offset": value.storage_offset(),
        }
    if isinstance(value, (tuple, list)):
        return [_mega_moe_tensor_metadata(item) for item in value]
    return {"type": type(value).__name__, "repr": repr(value)}


def _mega_moe_cpu_data(value: Any) -> Any:
    """Copy a tensor tree to CPU for an exact standalone replay."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, tuple):
        return tuple(_mega_moe_cpu_data(item) for item in value)
    if isinstance(value, list):
        return [_mega_moe_cpu_data(item) for item in value]
    return value


def _capture_data_selected(layer: int, num_tokens: int) -> bool:
    """Select expensive payload capture with optional layer/token filters."""
    layers = envs.VLLM_KIMI_K3_MEGA_MOE_CAPTURE_DATA_LAYERS
    if layers:
        try:
            if layer not in {int(item) for item in layers.split(",") if item.strip()}:
                return False
        except ValueError:
            return False
    tokens = envs.VLLM_KIMI_K3_MEGA_MOE_CAPTURE_DATA_TOKENS
    if tokens:
        try:
            if num_tokens not in {
                int(item) for item in tokens.split(",") if item.strip()
            }:
                return False
        except ValueError:
            return False
    return True


def _atomic_capture_save(value: Any, path: str) -> None:
    tmp = f"{path}.{os.getpid()}.partial"
    try:
        torch.save(value, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _capture_mega_moe_launch(
    record: dict[str, Any], data: dict[str, Any] | None = None
) -> None:
    """Persist one launch description for an out-of-process DeepGEMM replay.

    JSONL metadata is appended through a persistent per-rank handle (no per-call
    open/close, which would perturb launch timing). Optional PT payloads are kept
    in a bounded ring so a long run cannot fill the disk; when the process is
    killed at a hang, the most recent payloads -- including the deadlocking
    launch, captured just before its kernel call -- are the ones left on disk.
    """
    global _MEGA_MOE_CAPTURE_SEQ
    _MEGA_MOE_CAPTURE_SEQ += 1
    record["launch_seq"] = _MEGA_MOE_CAPTURE_SEQ
    capture_dir = envs.VLLM_KIMI_K3_MEGA_MOE_CAPTURE_DIR
    if capture_dir:
        os.makedirs(capture_dir, exist_ok=True)
        stem = (
            f"mega_moe_{record.get('hostname', 'unknown')}"
            f"_rank{record.get('ep_rank', 'unknown')}"
        )
        # Persistent JSONL handle, one per rank.
        handle = _MEGA_MOE_CAPTURE_FILES.get(stem)
        if handle is None:
            handle = open(  # noqa: SIM115 - intentionally long-lived
                os.path.join(capture_dir, f"{stem}.jsonl"), "a", encoding="utf-8"
            )

            _MEGA_MOE_CAPTURE_FILES[stem] = handle
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        if data is not None:
            pt_path = os.path.join(
                capture_dir, f"{stem}_launch{record['launch_seq']}.pt"
            )
            _atomic_capture_save(data, pt_path)
            ring = _MEGA_MOE_CAPTURE_PT.setdefault(stem, deque())
            ring.append(pt_path)
            keep = envs.VLLM_KIMI_K3_MEGA_MOE_CAPTURE_KEEP
            while len(ring) > keep:
                stale = ring.popleft()
                with contextlib.suppress(OSError):
                    os.remove(stale)
    # Keep a concise copy in the worker log even when no capture directory is
    # configured; this makes a hang report self-contained.
    logger.info("MegaMoE replay shape %s", json.dumps(record, sort_keys=True))


@dataclass(frozen=True, slots=True)
class MegaMoEActivation:
    """Gated activation fused into the MegaMoE L1 epilogue.

    `swiglu` computes `gate * sigmoid(alpha * gate) * (up + beta)` after
    clamping gate from above and up symmetrically to `clamp`; this covers
    plain, DeepSeek-V4 (`clamp`) and GPT-OSS style (`alpha`/`beta`)
    experts. `situ` is Kimi K3's SiTU with gate tanh scale `alpha` and
    linear tanh scale `beta`; `beta=0` leaves the linear branch unscaled.
    """

    name: Literal["swiglu", "situ"] = "swiglu"
    clamp: float | None = None
    alpha: float = 1.0
    beta: float = 0.0

    def __post_init__(self) -> None:
        if self.name not in ("swiglu", "situ"):
            raise ValueError(f"Unsupported MegaMoE activation {self.name!r}.")
        if not (math.isfinite(self.alpha) and math.isfinite(self.beta)):
            raise ValueError(f"MegaMoE activation scales must be finite: {self}.")
        if self.clamp is not None and not self.clamp >= 0:
            raise ValueError(f"MegaMoE activation clamp must be >= 0: {self}.")
        if self.name == "situ" and (
            self.clamp is not None or self.alpha <= 0 or self.beta < 0
        ):
            raise ValueError(
                "SiTU takes no clamp, a positive alpha and a non-negative beta; "
                f"got {self}."
            )

    def kernel_kwargs(self) -> dict[str, Any]:
        # Defaults stay implicit so DeepGEMM builds without alpha/beta still work.
        kwargs: dict[str, Any] = {"activation_clamp": self.clamp}
        if self.name != "swiglu":
            kwargs["activation"] = self.name
        if self.alpha != 1.0:
            kwargs["activation_alpha"] = self.alpha
        if self.beta != 0.0:
            kwargs["activation_beta"] = self.beta
        return kwargs


@dataclass(frozen=True, slots=True)
class MegaMoEWeightSpec:
    """Storage of one MegaMoE weight in the kernel layout."""

    dtype: torch.dtype
    # Weight values packed per storage element along K (2 for FP4).
    values_per_element: int = 1
    # K values per block scale; None for unscaled weights.
    scale_group_k: int | None = None
    # Block scale dtype: UE8M0 (MX), E4M3 (NVFP4) or FP32 (block FP8, SM90).
    scale_dtype: torch.dtype | None = None

    @property
    def has_global_scale(self) -> bool:
        """E4M3 block scales pair with an FP32 per-tensor scale."""
        return self.scale_dtype == torch.float8_e4m3fn


_MXFP4_WEIGHT = MegaMoEWeightSpec(
    torch.int8,
    values_per_element=2,
    scale_group_k=32,
    scale_dtype=torch.float8_e8m0fnu,
)
_MXFP8_WEIGHT = MegaMoEWeightSpec(
    torch.float8_e4m3fn, scale_group_k=32, scale_dtype=torch.float8_e8m0fnu
)
_NVFP4_WEIGHT = MegaMoEWeightSpec(
    torch.int8,
    values_per_element=2,
    scale_group_k=16,
    scale_dtype=torch.float8_e4m3fn,
)
_BF16_WEIGHT = MegaMoEWeightSpec(torch.bfloat16)
_FP8_BLOCK_WEIGHT = MegaMoEWeightSpec(
    torch.float8_e4m3fn, scale_group_k=128, scale_dtype=torch.float32
)


@dataclass(frozen=True, slots=True)
class MegaMoEWeightFormat:
    """One routed-expert precision of the MegaMoE feature matrix."""

    name: str
    # DeepGEMM MMA tag; it also keys the symmetric-buffer layout.
    mma_type: str
    kernel: str
    routed: MegaMoEWeightSpec
    # Precisions a shared expert may have to run inside the same launch.
    shared: tuple[MegaMoEWeightSpec, ...]
    # Quantization of the dispatched hidden states; None dispatches BF16.
    hidden_quant: QuantKey | None
    activations: frozenset[str]
    # SM90 kernel: FP32 1x128 activation scales and a BLOCK_M all ranks agree on.
    sm90: bool = False

    @property
    def uses_nvfp4_api(self) -> bool:
        """`nvfp4_mega_moe` has its own symmetric buffer, BLOCK_M and scales."""
        return self.kernel == "nvfp4_mega_moe"


MEGA_MOE_MXFP4 = MegaMoEWeightFormat(
    name="mxfp4",
    mma_type="fp8xfp4",
    kernel="fp8_fp4_mega_moe",
    routed=_MXFP4_WEIGHT,
    shared=(_MXFP8_WEIGHT,),
    hidden_quant=kMxfp8Dynamic,
    activations=frozenset({"swiglu", "situ"}),
)
MEGA_MOE_MXFP8 = MegaMoEWeightFormat(
    name="mxfp8",
    mma_type="fp8xfp8",
    kernel="fp8_fp4_mega_moe",
    routed=_MXFP8_WEIGHT,
    shared=(_MXFP8_WEIGHT,),
    hidden_quant=kMxfp8Dynamic,
    activations=frozenset({"swiglu", "situ"}),
)
MEGA_MOE_NVFP4 = MegaMoEWeightFormat(
    name="nvfp4",
    mma_type="nvfp4",
    kernel="nvfp4_mega_moe",
    routed=_NVFP4_WEIGHT,
    shared=(_MXFP8_WEIGHT, _BF16_WEIGHT),
    hidden_quant=kNvfp4DynamicToken,
    activations=frozenset({"swiglu"}),
)
MEGA_MOE_BF16 = MegaMoEWeightFormat(
    name="bf16",
    mma_type="bf16xbf16",
    kernel="bf16_mega_moe",
    routed=_BF16_WEIGHT,
    shared=(_BF16_WEIGHT,),
    hidden_quant=None,
    activations=frozenset({"swiglu"}),
)
MEGA_MOE_WEIGHT_FORMATS = {
    fmt.name: fmt
    for fmt in (MEGA_MOE_MXFP4, MEGA_MOE_MXFP8, MEGA_MOE_NVFP4, MEGA_MOE_BF16)
}
MEGA_MOE_MXFP4_SM90 = replace(
    MEGA_MOE_MXFP4,
    hidden_quant=QuantKey(
        FP8_DTYPE,
        ScaleDesc(torch.float32, False, GroupShape(1, 128)),
        symmetric=True,
    ),
    activations=frozenset({"swiglu", "situ"}),
    sm90=True,
)
# Block-FP8 routed and shared experts on SM90, lossless (no MXFP8 requant).
# SwiGLU only: SM90 SiTU is validated for FP8 x FP4 experts, not this MMA type.
MEGA_MOE_FP8_BLOCK_SM90 = replace(
    MEGA_MOE_MXFP4_SM90,
    name="fp8_block_sm90",
    mma_type="fp8xfp8",
    routed=_FP8_BLOCK_WEIGHT,
    shared=(_FP8_BLOCK_WEIGHT,),
    activations=frozenset({"swiglu"}),
)


def deep_gemm_supports_sm90_situ() -> bool:
    """Whether the installed DeepGEMM runs SiTU experts on SM90.

    SM90 SiTU came with the `situ_beta` alias in DeepGEMM's Python layer
    (vllm-project/DeepGEMM#62). Older builds assert against it in the C++ host
    code, which surfaces as an opaque launch failure rather than a clear
    "unsupported" error.
    """
    from vllm.utils.deep_gemm import _import_deep_gemm

    deep_gemm = _import_deep_gemm()
    if deep_gemm is None:
        return False
    try:
        params = signature(deep_gemm.fp8_fp4_mega_moe).parameters
    except (AttributeError, TypeError, ValueError):
        return False
    return "situ_beta" in params


def check_deep_gemm_mega_moe_supported(
    device: torch.device,
    hidden_size: int,
    intermediate_size: int,
    weight_format: MegaMoEWeightFormat,
) -> None:
    """Raise unless DeepGEMM MegaMoE can run on `device` with these shapes.

    Raises:
        NotImplementedError: If the device architecture is unsupported.
        ValueError: If the shapes are unsupported.

    """
    device_id = device.index or 0
    if current_platform.is_device_capability(90, device_id=device_id):
        if not (weight_format.sm90 or weight_format == MEGA_MOE_MXFP4):
            raise NotImplementedError(
                "DeepGEMM MegaMoE on SM90 supports MXFP4 and block-FP8 experts "
                f"only, not {weight_format.name}."
            )
    elif not current_platform.is_device_capability_family(100, device_id=device_id):
        raise NotImplementedError("DeepGEMM MegaMoE requires SM90 or SM100 GPUs.")
    elif weight_format.sm90:
        raise NotImplementedError(f"{weight_format.name} requires SM90 GPUs.")
    if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
        raise ValueError(
            "DeepGEMM MegaMoE requires hidden and intermediate sizes "
            "to be multiples of 128."
        )


def _linear_weight_scale(linear: nn.Module) -> torch.Tensor | None:
    scale = getattr(linear, "weight_scale", None)
    return getattr(linear, "weight_scale_inv", None) if scale is None else scale


def _matches_weight_spec(linear: nn.Module, spec: MegaMoEWeightSpec) -> bool:
    """Whether a checkpoint linear can be written into a `spec` weight."""
    weight, scale = linear.weight, _linear_weight_scale(linear)
    if weight.dtype != spec.dtype or weight.dim() != 2:
        return False
    if spec.scale_group_k is None:
        return scale is None
    if scale is None or scale.dim() != 2:
        return False
    (rows, cols), (scale_rows, scale_cols) = weight.shape, scale.shape
    scale_dtypes = {spec.scale_dtype}
    if spec.scale_dtype == torch.float8_e8m0fnu:
        scale_dtypes.add(torch.uint8)
    return (
        scale.dtype in scale_dtypes
        and rows % scale_rows == 0
        and cols % scale_cols == 0
        and (cols // scale_cols) % spec.scale_group_k == 0
    )


class DeepGemmMegaMoEExperts(nn.Module):
    """Routed experts, and optionally the shared expert, as one MegaMoE launch.

    Parameters are registered in the kernel layout and every checkpoint shard is
    written straight into it, so the weights and block scales need no post-load
    transform, except the SM90 requantization of a fused FP8 shared expert
    and the SM90 layout of FP32 block scales.
    Whether the shared expert runs inside the launch is decided here, before
    any weight loads; a fused layer owns the shared-expert weights and the
    caller drops its shared MLP.

    NVFP4 experts also take per-expert `weight_scale_2` (`w1` and `w3`
    must match: one L1 scale per expert) and `w2` `input_scale`; the kernel
    quantizes every L2 input with the max of the latter over all experts. Each
    lands in its own checkpoint slot; `process_weights_after_loading` checks
    and combines them. Dispatch uses per-token scales, so `w1`/`w3`
    `input_scale` are not loaded.

    Args:
        num_experts: Physical experts across EP ranks, redundant included.
        activation: Activation fused into the L1 epilogue.
        weight_format: Routed-expert precision, a row of the feature matrix.
        shared_experts: Shared MLP to fuse if it is unsharded and in one of
            the `weight_format.shared` precisions; `None` never fuses.
        max_num_tokens: Most tokens one rank passes to `forward`; the
            symmetric buffer is sized for it. Defaults to
            `max_num_batched_tokens`. A caller that hands this layer only its
            sequence-parallel shard of the batch can pass the shard size.
        l2_input_scale: Fixed `w2` `input_scale` that replaces the
            checkpoint's, for QAT recipes that quantize the L2 input with a
            constant scale.

    """

    _symm_buffers: ClassVar[dict[tuple, Any]] = {}
    _synchronized_ep_groups: ClassVar[set[tuple[int, int]]] = set()

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        num_experts: int,
        num_local_experts: int,
        experts_start_idx: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        activation: MegaMoEActivation,
        weight_format: MegaMoEWeightFormat,
        shared_experts: nn.Module | None = None,
        num_logical_experts: int | None = None,
        fast_math: bool = True,
        max_num_tokens: int | None = None,
        l2_input_scale: float | None = None,
        prefix: str = "",
    ):
        super().__init__()
        device = torch.get_default_device()
        if device.type != current_platform.device_type:  # meta under ipc_cache
            device = torch.device(
                current_platform.device_type, torch.accelerator.current_device_index()
            )
        check_deep_gemm_mega_moe_supported(
            device, hidden_size, intermediate_size, weight_format
        )
        if weight_format == MEGA_MOE_MXFP4 and current_platform.is_device_capability(
            90, device_id=device.index or 0
        ):
            weight_format = MEGA_MOE_MXFP4_SM90
        if activation.name not in weight_format.activations:
            raise NotImplementedError(
                f"DeepGEMM MegaMoE {weight_format.name} experts support "
                f"{sorted(weight_format.activations)}, not {activation.name!r}."
            )
        if (
            weight_format.sm90
            and activation.name == "situ"
            and not deep_gemm_supports_sm90_situ()
        ):
            raise NotImplementedError(
                "DeepGEMM MegaMoE SiTU experts on SM90 need a DeepGEMM with "
                "`situ_beta` in `fp8_fp4_mega_moe`; the installed build only "
                "runs SwiGLU there. See vllm-project/DeepGEMM#62."
            )

        self.prefix = prefix
        self.capture_fn: Callable[[torch.Tensor], None] | None = None
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.experts_start_idx = experts_start_idx
        self.experts_end_idx = experts_start_idx + num_local_experts
        self.num_logical_experts = (
            num_logical_experts if num_logical_experts is not None else num_experts
        )
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_num_tokens = (
            max_num_tokens
            if max_num_tokens is not None
            else vllm_config.scheduler_config.max_num_batched_tokens
        )
        self.weight_format = weight_format
        self.activation = activation
        self.fast_math = fast_math
        self.l2_input_scale = l2_input_scale
        self._kernel_kwargs = activation.kernel_kwargs()
        self.eplb_state = EplbLayerState()
        # Max of w2_input_scale, set after loading.
        self.l2_activation_scale = 1.0
        # Shared-expert shards whose weight / scale loaded since the last SM90
        # requantization.
        self._new_shared_weights: set[str] = set()
        self._new_shared_scales: set[str] = set()

        self.num_shared_experts, self.shared_spec = self._fusable_shared_experts(
            shared_experts
        )
        self._create_weights()
        for name, param in self.named_parameters(recurse=False):
            shared = name.startswith("shared_")
            loader = self.shared_weight_loader if shared else self.weight_loader
            set_weight_attrs(param, {"weight_loader": loader})
            if not shared and name.endswith("weight_scale"):
                param.quant_method = "block"

        # Register in the static forward context so the custom-op wrapper
        # can look up this module by name from within a torch.compile graph.
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    @property
    def has_fused_shared_experts(self) -> bool:
        return self.num_shared_experts > 0

    def _fusable_shared_experts(
        self, shared_experts: nn.Module | None
    ) -> tuple[int, MegaMoEWeightSpec | None]:
        """How many shared experts the launch fuses, and in which precision."""
        if shared_experts is None:
            return 0, None
        gate_up, down = shared_experts.gate_up_proj, shared_experts.down_proj
        hidden, inter = self.hidden_size, self.intermediate_size
        shared_size = down.weight.shape[-1]
        spec = next(
            (
                spec
                for spec in self.weight_format.shared
                if all(_matches_weight_spec(lin, spec) for lin in (gate_up, down))
            ),
            None,
        )
        if (
            tuple(gate_up.weight.shape) != (2 * shared_size, hidden)
            or tuple(down.weight.shape) != (hidden, shared_size)
            or shared_size % inter
        ):
            reason = (
                f"needs an unsharded shared MLP over hidden size {hidden} with a "
                f"multiple of {inter} intermediate; got {tuple(gate_up.weight.shape)}"
                f" and {tuple(down.weight.shape)}"
            )
        elif spec is None:
            scale = _linear_weight_scale(gate_up)
            supported = ", ".join(
                f"{s.dtype}{' with 1x32 UE8M0 scales' if s.scale_group_k else ''}"
                for s in self.weight_format.shared
            )
            reason = (
                f"{self.weight_format.name} experts fuse {supported} shared "
                f"experts; got weight {gate_up.weight.dtype} and scale "
                f"{None if scale is None else (tuple(scale.shape), scale.dtype)}"
            )
        elif not self._kernel_fuses_shared_experts(spec):
            reason = (
                "the installed DeepGEMM Python API is older than the vLLM source. "
                "Rebuild the vendored _deep_gemm_C extension to enable it"
            )
        else:
            return shared_size // inter, spec
        logger.warning_once("Disabling MegaMoE shared-expert fusion: %s.", reason)
        return 0, None

    def _kernel_fuses_shared_experts(self, spec: MegaMoEWeightSpec) -> bool:
        from vllm.utils.deep_gemm import _import_deep_gemm

        deep_gemm = _import_deep_gemm()
        fmt = self.weight_format
        buffer_api = "get_symm_buffer_for_mega_moe"
        block_m_api = "get_block_m_for_mega_moe"
        if fmt.uses_nvfp4_api:
            buffer_api = "NVFP4SymmBuffer"
            block_m_api = "get_block_m_for_nvfp4_mega_moe"
        try:
            api = {
                *signature(getattr(deep_gemm, buffer_api)).parameters,
                *signature(getattr(deep_gemm, fmt.kernel)).parameters,
            }
        except (AttributeError, TypeError, ValueError):
            return False
        # Scaled shared inputs are laid out by the runtime BLOCK_M.
        return {
            "num_shared_experts",
            "shared_l1_weights",
            "shared_l2_weights",
        } <= api and (spec.scale_group_k is None or hasattr(deep_gemm, block_m_api))

    def _create_weights(self) -> None:
        """Register the routed and fused shared-expert parameters.

        Routed parameters are indexed by local expert on dim 0, which EPLB moves,
        except `w13_weight_scale_2`, `(2, e)` so its w1 row is the kernel's
        contiguous L1 alpha, and `w2_input_scale`, indexed by logical expert on
        every rank and not moved.
        """
        e, h, i = self.num_local_experts, self.hidden_size, self.intermediate_size
        fmt = self.weight_format
        self._register_weight("w13", (e, 2 * i, h), fmt.routed)
        self._register_weight("w2", (e, h, i), fmt.routed)
        if fmt.routed.has_global_scale:
            # Checkpoint scales: w1 and w3 per local expert, w2 per local expert,
            # and the w2 input scale of every logical expert, so all ranks agree
            # on the L2 activation scale and EPLB can move experts.
            l2_dummy = self.l2_input_scale or 1.0
            for name, shape, dummy in (
                ("w13_weight_scale_2", (2, e), 1e-3),
                ("w2_weight_scale_2", (e,), 1e-3),
                ("w2_input_scale", (self.num_logical_experts,), l2_dummy),
            ):
                scale = nn.Parameter(
                    torch.zeros(shape, dtype=torch.float32), requires_grad=False
                )
                # Dummy loads keep the scales positive, w1 and w3 equal and the
                # L2 scale at `l2_input_scale` (else 1), so graphs capture it.
                set_weight_attrs(scale, {"dummy_weight_value": dummy})
                self.register_parameter(name, scale)
            # w2 global weight scale times the L2 activation scale, per launch.
            l2_alpha = torch.zeros(e, dtype=torch.float32)
            self.register_buffer("_l2_alpha", l2_alpha, persistent=False)
        if self.shared_spec is not None:
            # The shared expert has the layout of one routed expert slice.
            s = i * self.num_shared_experts
            self._register_weight("shared_l1", (2 * s, h), self.shared_spec)
            self._register_weight("shared_l2", (h, s), self.shared_spec)

    def _register_weight(
        self, name: str, shape: tuple[int, ...], spec: MegaMoEWeightSpec
    ) -> None:
        def register(name: str, data: torch.Tensor) -> None:
            self.register_parameter(name, nn.Parameter(data, requires_grad=False))

        *outer, n, k = shape
        register(
            f"{name}_weight",
            torch.zeros(*outer, n, k // spec.values_per_element, dtype=spec.dtype),
        )
        if spec.scale_dtype == torch.float32:
            # 128x128 block scales, MN-major with a 16-byte aligned MN stride.
            scale = torch.zeros(
                *outer, k // 128, round_up(n // 128, 4), dtype=spec.scale_dtype
            )
            register(f"{name}_weight_scale", scale[..., : n // 128].transpose(-1, -2))
        elif spec.scale_group_k is not None:
            # Block scales, MN-major, four per int32 along K.
            scale_k = k // (4 * spec.scale_group_k)
            scale = torch.zeros(*outer, scale_k, n, dtype=torch.int32)
            register(f"{name}_weight_scale", scale.transpose(-1, -2))
            # Loaders copy the scales as bytes; layerwise reload counts those.
            param = getattr(self, f"{name}_weight_scale")
            param.weight_loader_numel = param.numel() * param.element_size()

    def _kernel_weights(
        self, name: str
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        weight = getattr(self, f"{name}_weight")
        scale = getattr(self, f"{name}_weight_scale", None)
        return weight if scale is None else (weight, scale)

    @property
    def l1_weights(self) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self._kernel_weights("w13")

    @property
    def l2_weights(self) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self._kernel_weights("w2")

    def _map_global_expert_id(self, expert_id: int) -> list[int]:
        """Local slots that logical expert `expert_id` occupies on this rank."""
        physical_ids: list[int] = []
        for p in range(self.experts_start_idx, self.experts_end_idx):
            if p % self.num_logical_experts == expert_id:
                physical_ids.append(p - self.experts_start_idx)
        return physical_ids

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ) -> bool | None:
        param_prefix = "w2_" if shard_id == "w2" else "w13_"
        if param_prefix not in weight_name:
            return False if return_success else None
        if weight_name.endswith("w2_input_scale"):
            # Indexed by logical expert on every rank.
            param.data[expert_id].copy_(loaded_weight.reshape(()))
            return True if return_success else None
        local_expert_ids = self._map_global_expert_id(expert_id)
        if not local_expert_ids:
            return False if return_success else None
        is_global_scale = weight_name.endswith("weight_scale_2")
        is_scale = weight_name.endswith("weight_scale")
        if self.weight_format == MEGA_MOE_MXFP4_SM90 and not param.is_meta:
            try:
                loaded_weight = self._sm90_fp4_shard(
                    loaded_weight.to(param.device), is_scale
                )
            except AssertionError as e:
                raise ValueError(
                    f"MegaMoE MXFP4 expert {expert_id} {shard_id} ({weight_name}) "
                    f"cannot run on SM90: {e}"
                ) from e
        dst = param.data
        if is_global_scale and shard_id != "w2":
            # One row per shard; row 0 (w1) is the kernel's L1 alpha.
            dst = dst[{"w1": 0, "w3": 1}[shard_id]]
        for local_expert_id in local_expert_ids:
            if is_global_scale:
                dst[local_expert_id].copy_(loaded_weight.reshape(()))
            else:
                self._load_weight(
                    dst[local_expert_id], loaded_weight, shard_id, is_scale
                )
        return True if return_success else None

    def process_weights_after_loading(self) -> None:
        """Requantize SM90 shared experts, check the NVFP4 global scales and
        set the L2 activation scale; runs after every load and reload.

        Raises:
            ValueError: If a shared-expert shard's weight or scale loaded
                without the other (SM90), or if an expert's `w1` and `w3`
                `weight_scale_2` differ; the kernel takes one L1 scale per
                expert.

        """
        self._requantize_sm90_shared_experts()
        scales = getattr(self, "w13_weight_scale_2", None)
        if scales is None or scales.is_meta:
            return
        w1_scale, w3_scale = scales
        mismatch = ~torch.isclose(w3_scale, w1_scale, rtol=1e-5, atol=0.0)
        if mismatch.any():
            # A local slot: EPLB may have moved experts since the first load.
            slot = int(mismatch.nonzero()[0])
            raise ValueError(
                f"{self.prefix}: MegaMoE NVFP4 local expert slot {slot}: "
                f"w1 weight_scale_2 "
                f"{float(w1_scale[slot])} != w3 weight_scale_2 "
                f"{float(w3_scale[slot])}; the kernel takes one L1 scale per expert."
            )
        self.l2_activation_scale = float(self.w2_input_scale.max()) or 1.0

    # Fused checkpoint tensors, [num_experts, ...] with gate rows before up rows.
    _FUSED_EXPERT_SHARDS: ClassVar[dict[str, tuple[str, ...]]] = {
        "gate_up_proj": ("w1", "w3"),
        "w13": ("w1", "w3"),
        "down_proj": ("w2",),
        "w2": ("w2",),
    }

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        """Load per-expert `{e}.{w1,w2,w3}.*`, fused `gate_up_proj`/`down_proj`
        (or `w13`/`w2`) and `shared_experts.*` tensors."""
        for name, weight in weights:
            if name.startswith("shared_experts."):
                yield from self._load_shared_expert_weights(name, weight)
                continue
            for expert_id, shard_id, suffix, shard in self._expert_shards(name, weight):
                suffix, shard = self._checkpoint_tensor(suffix, shard_id, shard)
                param_name = f"{'w2' if shard_id == 'w2' else 'w13'}_{suffix}"
                if (param := getattr(self, param_name, None)) is None:
                    continue
                param.weight_loader(
                    param, shard, param_name, shard_id=shard_id, expert_id=expert_id
                )
                yield param_name

    def _expert_shards(
        self, name: str, weight: torch.Tensor
    ) -> Iterable[tuple[int, str, str, torch.Tensor]]:
        """`(expert_id, shard_id, param suffix, tensor)` per shard in `weight`."""
        head, _, rest = name.partition(".")
        if head.isdigit():
            shard_id, _, suffix = rest.partition(".")
            yield int(head), shard_id, suffix, weight
            return
        if (shard_ids := self._FUSED_EXPERT_SHARDS.get(head)) is None:
            raise ValueError(f"Unexpected MegaMoE expert tensor: {name}")
        n = len(shard_ids)
        for expert_id, tensor in enumerate(weight):
            # Gate and up share a scalar global scale.
            shards = (tensor,) * n if tensor.numel() == 1 else tensor.chunk(n)
            for shard_id, shard in zip(shard_ids, shards):
                yield expert_id, shard_id, rest or "weight", shard

    def _checkpoint_tensor(
        self, suffix: str, shard_id: str, tensor: torch.Tensor
    ) -> tuple[str, torch.Tensor]:
        """Map compressed-tensors suffixes and quantization scales to the
        ModelOpt names and dequantization scales the parameters hold."""
        if suffix == "weight_packed":
            return "weight", tensor
        if suffix == "weight_global_scale":
            return "weight_scale_2", 1.0 / tensor.float()
        if suffix == "input_global_scale":
            suffix, tensor = "input_scale", 1.0 / tensor.float()
        fixed = self.l2_input_scale
        if suffix == "input_scale" and shard_id == "w2" and fixed is not None:
            tensor = torch.full_like(tensor, fixed, dtype=torch.float32)
        return suffix, tensor

    def _load_shared_expert_weights(
        self, name: str, weight: torch.Tensor
    ) -> Iterable[str]:
        if ".gate_up_proj." not in name:
            yield self.load_shared_expert_weight(name, weight).removeprefix("experts.")
            return
        for shard_id, shard in zip(("w1", "w3"), weight.chunk(2)):
            shard_name = name.replace(".gate_up_proj.", f".{shard_id}.")
            yield from self._load_shared_expert_weights(shard_name, shard)

    def load_shared_expert_weight(self, name: str, loaded_weight: torch.Tensor) -> str:
        """Load one shared-expert checkpoint tensor; return the parameter name."""
        if ".w2." in name or ".down_proj." in name:
            param_name = "shared_l2_weight"
        elif ".w1." in name or ".w3." in name:
            param_name = "shared_l1_weight"
        else:
            raise ValueError(f"Unexpected shared-expert tensor: {name}")
        if "weight_scale" in name:
            param_name += "_scale"
        param = getattr(self, param_name)
        param.weight_loader(param, loaded_weight, name)
        return f"{name.partition('shared_experts.')[0]}experts.{param_name}"

    def shared_weight_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, weight_name: str
    ) -> None:
        shard_id = (
            "w1" if ".w1." in weight_name else "w3" if ".w3." in weight_name else "w2"
        )
        is_scale = "weight_scale" in weight_name
        self._load_weight(param.data, loaded_weight, shard_id, is_scale)
        if self.weight_format == MEGA_MOE_MXFP4_SM90 and not loaded_weight.is_meta:
            new = self._new_shared_scales if is_scale else self._new_shared_weights
            new.add(shard_id)

    @torch.no_grad()
    def _requantize_sm90_shared_experts(self) -> None:
        """Requantize newly loaded shared-expert shards to SM90 scales.

        Requantization is row-local and leaves requantized rows unchanged, so a
        reloaded shard is exact when both its weight and scale arrived.

        Raises:
            ValueError: If a shard's weight or scale loaded without the other.

        """
        weights, scales = self._new_shared_weights, self._new_shared_scales
        if weights != scales:
            raise ValueError(
                f"{self.prefix}: shared-expert shards {sorted(weights ^ scales)} "
                "loaded without their weight or weight_scale; the SM90 "
                "requantization needs both."
            )
        from vllm.utils.deep_gemm import requantize_fp8_weights_for_sm90_mega_moe

        for name in {"shared_l2" if s == "w2" else "shared_l1" for s in weights}:
            weight, scale = self._kernel_weights(name)
            requantized = requantize_fp8_weights_for_sm90_mega_moe(
                (weight.data, scale.data), is_sf_transposed_for_utccp=True
            )
            for param, data in zip((weight, scale), requantized):
                param.data.copy_(data)
        weights.clear()
        scales.clear()

    def _load_weight(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        shard_id: str,
        is_scale: bool,
    ) -> None:
        """Write checkpoint shard `src` into `dst` in the kernel layout.

        `dst` is one routed expert's slice or a shared-expert parameter.
        """
        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"Unsupported expert shard id: {shard_id}")
        rows = dst.shape[0] // (1 if shard_id == "w2" else 2)
        if is_scale:
            # Byte views of both sides, (rows, K / 4, 4): a load plan replays a copy
            # between them, not one into an int32 reinterpretation of the scales.
            src = self._expand_scale(src, rows, dst.shape[1] * 4).unflatten(-1, (-1, 4))
            dst = dst.unsqueeze(-1).view(torch.uint8)
        else:
            src = src.view(dst.dtype)
            if tuple(src.shape) != (rows, dst.shape[1]):
                raise ValueError(
                    f"MegaMoE {shard_id} weight shape {tuple(src.shape)} does not "
                    f"match the kernel shard ({rows}, {dst.shape[1]})"
                )
        dst, src = self._kernel_layout_shard(dst, src, shard_id, is_scale)
        dst.copy_(src)

    @staticmethod
    def _sm90_fp4_shard(src: torch.Tensor, is_scale: bool) -> torch.Tensor:
        """Repack a routed FP4 shard for the SM90 kernel's dequantization.

        Raises:
            AssertionError: If a row's UE8M0 scales are out of the kernel's range.

        """
        from vllm.utils.deep_gemm import (
            relayout_fp4_weights_for_sm90_mega_moe,
            transform_fp4_sf_for_sm90_mega_moe,
        )

        if is_scale:
            # The codes load in a separate call, so rows wider than the kernel
            # range cannot be clamped here and fail the load.
            sf = src.view(torch.uint8).contiguous().view(torch.int32)
            return transform_fp4_sf_for_sm90_mega_moe(sf)
        return relayout_fp4_weights_for_sm90_mega_moe(src.view(torch.int8))

    @staticmethod
    def _expand_scale(sf: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        """Block scales as bytes at the kernel granularity, `(rows, cols)`."""
        sf = sf.view(torch.uint8)
        if rows % sf.shape[0] or cols % sf.shape[1]:
            raise ValueError(
                f"Scale shape {tuple(sf.shape)} does not tile ({rows}, {cols})"
            )
        # A view unless the scales are coarser than the kernel's.
        if sf.shape[0] != rows:
            sf = sf.repeat_interleave(rows // sf.shape[0], 0)
        if sf.shape[1] != cols:
            sf = sf.repeat_interleave(cols // sf.shape[1], 1)
        return sf

    @staticmethod
    def _kernel_layout_shard(
        dst: torch.Tensor,
        src: torch.Tensor,
        shard_id: str,
        is_scale: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pair a checkpoint shard with its destination in the MegaMoE layout.

        Only dim 0 (rows) is rearranged; the trailing dims are carried as is.
        """
        k = src.shape[1:]
        if shard_id == "w2":
            if not is_scale:
                return dst, src
            # UTCCP: scale row 128*b + 32*j + i -> 128*b + 4*i + j.
            return dst.view(-1, 32, 4, *k).transpose(1, 2), src.reshape(-1, 4, 32, *k)
        half = 0 if shard_id == "w1" else 1
        if not is_scale:
            # Interleave gate/up by 8 rows: r -> (r // 8) * 16 + 8 * half + r % 8.
            return dst.view(-1, 2, 8, *k)[:, half], src.reshape(-1, 8, *k)
        # Interleave + UTCCP: 64b + 16j + 8q + m -> 128b + 64q + 32half + 4m + j.
        dst = dst.view(-1, 2, 2, 8, 4, *k)[:, :, half]
        dst = dst.permute(0, 3, 1, 2, *range(4, dst.dim()))
        return dst, src.reshape(-1, 4, 2, 8, *k)

    def get_symm_buffer(self):
        from vllm.utils.deep_gemm import _import_deep_gemm

        deep_gemm = _import_deep_gemm()
        group = get_ep_group().device_group
        key: tuple[Any, ...] = (
            id(group),
            torch.accelerator.current_device_index(),
            self.num_experts,
            self.max_num_tokens,
            self.top_k,
            self.hidden_size,
            self.intermediate_size,
            self.num_shared_experts,
            None if self.shared_spec is None else self.shared_spec.dtype,
            self.weight_format.mma_type,
            self.activation.name,
        )
        if envs.VLLM_KIMI_K3_MEGA_MOE_PER_LAYER_BUFFER:
            # Key on the layer so each MoE layer allocates its own buffer and
            # therefore its own workspace counters. Diagnostic only: this trades
            # one buffer per layer for isolation from cross-layer state.
            key += (self.layer_id,)
        symm_buffer = self._symm_buffers.get(key)
        if symm_buffer is None:
            args = (
                group,
                self.num_experts,
                self.max_num_tokens,
                self.top_k,
                self.hidden_size,
                self.intermediate_size,
            )
            if self.weight_format.uses_nvfp4_api:
                symm_buffer = deep_gemm.NVFP4SymmBuffer(
                    *args,
                    num_shared_experts=self.num_shared_experts,
                    shared_dtype=torch.float8_e4m3fn
                    if self.shared_spec is None
                    else self.shared_spec.dtype,
                )
            else:
                symm_buffer = deep_gemm.get_symm_buffer_for_mega_moe(
                    *args,
                    num_shared_experts=self.num_shared_experts,
                    mma_type=self.weight_format.mma_type,
                    activation=self.activation.name,
                )
            self._symm_buffers[key] = symm_buffer
            # DeepGEMM measures the SM locality-domain map that MegaMoE reads through
            # an MPS helper process, which stays alive until released. vLLM
            # localizes no weights, so cache the map and stop the helper now.
            if current_platform.is_device_capability_family(100) and hasattr(
                deep_gemm, "destroy_localizer"
            ):
                deep_gemm.destroy_localizer()
        return symm_buffer

    def get_block_m(self, num_tokens: int) -> int:
        """BLOCK_M the MegaMoE scheduler runs `num_tokens` local tokens with."""
        from vllm.utils.deep_gemm import _import_deep_gemm

        deep_gemm = _import_deep_gemm()
        args = (
            get_ep_group().world_size,
            self.num_experts,
            self.get_symm_buffer().num_max_tokens_per_rank,
            num_tokens,
            self.top_k,
        )
        if self.weight_format.uses_nvfp4_api:
            return deep_gemm.get_block_m_for_nvfp4_mega_moe(*args)
        return deep_gemm.get_block_m_for_mega_moe(*args, self.weight_format.mma_type)

    def set_eplb_state(
        self,
        moe_layer_idx: int,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.eplb_state.set_layer_state(
            moe_layer_idx,
            expert_load_view,
            logical_to_physical_map,
            logical_replica_count,
        )

    def get_expert_weights(self) -> list[torch.Tensor]:
        def _to_eplb_view(name: str, t: torch.Tensor) -> torch.Tensor:
            """Return a (num_local_experts, -1) view with contiguous memory layout."""
            assert t.shape[0] == self.num_local_experts
            if t.is_contiguous():
                return t.view(self.num_local_experts, -1)
            elif (
                t.dim() == 3
                and t.stride(1) == 1
                and t.stride(2) >= t.shape[1]
                and t.stride(0) == t.shape[2] * t.stride(2)
            ):
                # Scales of shape (E, M, N) laid out as (E, N, M'), M' >= M
                # (SM90 FP32 block scales pad M to a multiple of 4).
                return t.as_strided((t.shape[0], t.stride(0)), (t.stride(0), 1))

            raise AssertionError(
                f"MegaMoE EPLB {name}: non-contiguous expert tensor with "
                f"unexpected layout shape={tuple(t.shape)} "
                f"stride={tuple(t.stride())} dtype={t.dtype}"
            )

        views = []
        for name, param in self.named_parameters(recurse=False):
            # w2_input_scale holds every logical expert on every rank.
            if name.startswith("shared_") or name == "w2_input_scale":
                continue
            # w13_weight_scale_2 has the expert dim second, so it goes by row.
            rows = param.unbind(0) if name == "w13_weight_scale_2" else (param,)
            views += [_to_eplb_view(name, t) for t in rows]
        return views

    def update_expert_map(self) -> None:
        pass

    @property
    def layer_id(self) -> int:
        return extract_layer_index(self.prefix)

    def _synchronize_first_launch(self) -> None:
        ep_group = get_ep_group()
        key = (id(ep_group.cpu_group), torch.accelerator.current_device_index())
        if key in self._synchronized_ep_groups:
            return
        torch.accelerator.synchronize()
        torch.distributed.barrier(group=ep_group.cpu_group)
        self._synchronized_ep_groups.add(key)

    def _mean_num_tokens(self, num_tokens: int) -> int:
        """Mean tokens per EP rank of this step, the same on every rank.

        CUDA graph steps pad every DP rank to one count, so it is `num_tokens`.
        """
        if is_forward_context_available():
            dp_metadata = get_forward_context().dp_metadata
            if dp_metadata is not None:
                num_dp_tokens = int(dp_metadata.num_tokens_across_dp_cpu.sum())
                return cdiv(num_dp_tokens, get_ep_group().world_size)
        # Warmup: every rank runs the same token counts.
        return num_tokens

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: nn.Module | None = None,
    ) -> torch.Tensor:
        """Run the routed and shared experts on this rank's tokens.

        Args:
            hidden_states: BF16 `[num_tokens, hidden_size]` activations.
            topk_weights: `[num_tokens, top_k]` routing weights.
            topk_ids: `[num_tokens, top_k]` logical expert ids.
            shared_experts: Unfused shared MLP, run on `hidden_states` and
                added to the output. Must be `None` when this layer fused the
                shared expert at construction.

        Returns:
            BF16 `[num_tokens, hidden_size]` routed plus shared expert output.

        """
        if shared_experts is not None and self.has_fused_shared_experts:
            raise ValueError(
                f"{self.prefix} fuses the shared expert into MegaMoE; "
                "pass shared_experts=None."
            )
        global _MEGA_MOE_CALL_SEQ
        _MEGA_MOE_CALL_SEQ += 1
        num_tokens = hidden_states.shape[0]
        if envs.VLLM_KIMI_K3_MEGA_MOE_TRACE:
            from vllm.utils.deep_gemm import _import_deep_gemm

            stream = torch.cuda.current_stream(hidden_states.device)
            buffer = self.get_symm_buffer()
            pdl = None
            with contextlib.suppress(AttributeError, RuntimeError):
                pdl = _import_deep_gemm().get_pdl()
            logger.info(
                "MegaMoE trace layer=%s device=%s stream=%s buffer=%s "
                "pdl=%s capture=%s tokens=%d",
                self.layer_id,
                hidden_states.device,
                stream.cuda_stream,
                hex(id(buffer)),
                pdl,
                torch.cuda.is_current_stream_capturing(),
                num_tokens,
            )
        if num_tokens > self.max_num_tokens:
            raise ValueError(
                f"MegaMoE got {num_tokens} tokens, but the symmetric buffer was "
                f"sized for {self.max_num_tokens}."
            )
        self._synchronize_first_launch()

        is_padding = None
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            is_padding = get_forward_context().is_padding
            if is_padding is not None:
                is_padding = is_padding[:num_tokens]

        # Capture logical ids; staging maps them to EPLB physical replicas.
        if self.capture_fn is not None:
            self.capture_fn(topk_ids)

        from vllm.utils.deep_gemm import _import_deep_gemm

        deep_gemm = _import_deep_gemm()
        fmt = self.weight_format
        symm_buffer = self.get_symm_buffer()
        kwargs = dict(self._kernel_kwargs)
        block_m_num_tokens = num_tokens
        if fmt.sm90:
            # Pick BLOCK_M from the mean tokens per rank so all ranks agree.
            block_m_num_tokens = self._mean_num_tokens(num_tokens)
            kwargs["num_tokens_for_block_m"] = block_m_num_tokens
        shared_x_sf = None
        shared_block_m = None
        if self.shared_spec is not None and self.shared_spec.scale_group_k:
            shared_x_sf = symm_buffer.shared_l1_acts_sf
            shared_block_m = self.get_block_m(block_m_num_tokens)
        if fmt.uses_nvfp4_api:
            l2_activation_scale = self.l2_activation_scale
            prepare_megamoe_nvfp4_inputs(
                hidden_states,
                topk_weights,
                topk_ids,
                symm_buffer.x[:num_tokens],
                symm_buffer.x_sf[:num_tokens],
                symm_buffer.x_scales[:num_tokens],
                symm_buffer.topk_idx[:num_tokens],
                symm_buffer.topk_weights[:num_tokens],
                is_padding=is_padding,
                shared_x=symm_buffer.shared_l1_acts[:num_tokens]
                if self.has_fused_shared_experts
                else None,
                shared_x_sf=shared_x_sf,
                shared_block_m=shared_block_m,
                w2_global_scale=self.w2_weight_scale_2,
                l2_alpha=self._l2_alpha,
                l2_activation_scale=l2_activation_scale,
                eplb_state=self.eplb_state,
            )
            kwargs.update(
                l1_alpha=self.w13_weight_scale_2[0],
                l2_alpha=self._l2_alpha,
                l2_activation_scale=l2_activation_scale,
                use_x_scales=True,
            )
        else:
            quantized = fmt.hidden_quant is not None
            prepare_megamoe_inputs(
                hidden_states,
                topk_weights,
                topk_ids,
                symm_buffer.x[:num_tokens],
                symm_buffer.x_sf[:num_tokens] if quantized else None,
                symm_buffer.topk_idx[:num_tokens],
                symm_buffer.topk_weights[:num_tokens],
                is_padding=is_padding,
                shared_x_sf=shared_x_sf,
                shared_block_m=shared_block_m,
                hidden_quant=fmt.hidden_quant,
                eplb_state=self.eplb_state,
            )

        if self.has_fused_shared_experts:
            kwargs["shared_l1_weights"] = self._kernel_weights("shared_l1")
            kwargs["shared_l2_weights"] = self._kernel_weights("shared_l2")
        y = torch.empty_like(hidden_states, dtype=torch.bfloat16)

        if envs.VLLM_KIMI_K3_MEGA_MOE_CAPTURE:
            capture_every = envs.VLLM_KIMI_K3_MEGA_MOE_CAPTURE_EVERY
            if _MEGA_MOE_CALL_SEQ % capture_every == 0:
                ep_group = get_ep_group()
                try:
                    ep_rank = ep_group.rank_in_group
                    ep_world_size = ep_group.world_size
                except AttributeError:
                    ep_rank = None
                    ep_world_size = None
                stream = torch.cuda.current_stream(hidden_states.device)
                try:
                    pdl = _import_deep_gemm().get_pdl()
                except (AttributeError, RuntimeError):
                    pdl = None
                buffer_meta = {
                    name: _mega_moe_tensor_metadata(getattr(symm_buffer, name, None))
                    for name in (
                        "buffer",
                        "x",
                        "x_sf",
                        "topk_idx",
                        "topk_weights",
                        "shared_l1_acts",
                        "shared_l1_acts_sf",
                        "l1_acts",
                        "l1_acts_sf",
                        "l2_acts",
                        "l2_acts_sf",
                    )
                }
                prepared_meta = {
                    "x": _mega_moe_tensor_metadata(symm_buffer.x[:num_tokens]),
                    "x_sf": _mega_moe_tensor_metadata(
                        symm_buffer.x_sf[:num_tokens]
                        if getattr(symm_buffer, "x_sf", None) is not None
                        else None
                    ),
                    "topk_idx": _mega_moe_tensor_metadata(
                        symm_buffer.topk_idx[:num_tokens]
                    ),
                    "topk_weights": _mega_moe_tensor_metadata(
                        symm_buffer.topk_weights[:num_tokens]
                    ),
                    "shared_l1_acts": _mega_moe_tensor_metadata(
                        symm_buffer.shared_l1_acts[:num_tokens]
                        if getattr(symm_buffer, "shared_l1_acts", None) is not None
                        else None
                    ),
                    "shared_l1_acts_sf": _mega_moe_tensor_metadata(
                        symm_buffer.shared_l1_acts_sf
                        if getattr(symm_buffer, "shared_l1_acts_sf", None) is not None
                        else None
                    ),
                }
                record = {
                    "schema": "vllm.deep_gemm_mega_moe.replay.v1",
                    "call_seq": _MEGA_MOE_CALL_SEQ,
                    "wall_time": time.time(),
                    "prefix": self.prefix,
                    "hostname": socket.gethostname(),
                    "layer": self.layer_id,
                    "device": str(hidden_states.device),
                    "stream": hex(stream.cuda_stream),
                    "capture": torch.cuda.is_current_stream_capturing(),
                    "pdl": pdl,
                    "ep_rank": ep_rank,
                    "ep_world_size": ep_world_size,
                    "num_tokens": num_tokens,
                    "num_tokens_for_block_m": block_m_num_tokens,
                    "max_num_tokens": self.max_num_tokens,
                    "num_experts": self.num_experts,
                    "num_local_experts": self.num_local_experts,
                    "experts_start_idx": self.experts_start_idx,
                    "top_k": self.top_k,
                    "hidden_size": self.hidden_size,
                    "intermediate_size": self.intermediate_size,
                    "num_shared_experts": self.num_shared_experts,
                    "activation": self.activation.name,
                    "weight_format": fmt.name,
                    "kernel": fmt.kernel,
                    "mma_type": fmt.mma_type,
                    "fast_math": self.fast_math,
                    "is_padding": _mega_moe_tensor_metadata(is_padding),
                    "hidden_states": _mega_moe_tensor_metadata(hidden_states),
                    "topk_weights": _mega_moe_tensor_metadata(topk_weights),
                    "topk_ids": _mega_moe_tensor_metadata(topk_ids),
                    "y": _mega_moe_tensor_metadata(y),
                    "l1_weights": _mega_moe_tensor_metadata(self.l1_weights),
                    "l2_weights": _mega_moe_tensor_metadata(self.l2_weights),
                    "kwargs": {
                        key: value
                        for key, value in kwargs.items()
                        if isinstance(value, (bool, int, float, str)) or value is None
                    },
                    "kwargs_tensors": {
                        key: _mega_moe_tensor_metadata(value)
                        for key, value in kwargs.items()
                        if isinstance(value, (torch.Tensor, tuple, list))
                    },
                    "symm_buffer": buffer_meta,
                    "symm_buffer_scalars": {
                        key: getattr(symm_buffer, key, None)
                        for key in (
                            "num_max_tokens_per_rank",
                            "num_experts",
                            "num_topk",
                            "hidden",
                            "intermediate_hidden",
                        )
                        if isinstance(getattr(symm_buffer, key, None), (int, float))
                    },
                    "prepared": prepared_meta,
                }
                data = None
                if (
                    envs.VLLM_KIMI_K3_MEGA_MOE_CAPTURE_DATA
                    and envs.VLLM_KIMI_K3_MEGA_MOE_CAPTURE_DIR
                    and not record["capture"]
                    and _capture_data_selected(self.layer_id, num_tokens)
                    and _MEGA_MOE_CALL_SEQ
                    % envs.VLLM_KIMI_K3_MEGA_MOE_CAPTURE_DATA_EVERY
                    == 0
                ):
                    weight_key = (
                        self.prefix,
                        ep_rank,
                        self.weight_format.name,
                        self.l1_weights[0].data_ptr()
                        if isinstance(self.l1_weights, tuple)
                        else self.l1_weights.data_ptr(),
                    )
                    weights = None
                    weights_ref = None
                    if (
                        envs.VLLM_KIMI_K3_MEGA_MOE_CAPTURE_WEIGHTS
                        and weight_key not in _MEGA_MOE_CAPTURED_WEIGHT_KEYS
                    ):
                        weights = {
                            "l1_weights": _mega_moe_cpu_data(self.l1_weights),
                            "l2_weights": _mega_moe_cpu_data(self.l2_weights),
                        }
                        if self.has_fused_shared_experts:
                            weights["shared_l1_weights"] = _mega_moe_cpu_data(
                                self._kernel_weights("shared_l1")
                            )
                            weights["shared_l2_weights"] = _mega_moe_cpu_data(
                                self._kernel_weights("shared_l2")
                            )
                    if envs.VLLM_KIMI_K3_MEGA_MOE_CAPTURE_WEIGHTS:
                        weights_ref = (
                            f"weights_{record['hostname']}_rank{ep_rank}"
                            f"_layer{self.layer_id}_{weight_key[-1]:x}.pt"
                        )
                        if weights is not None:
                            directory = envs.VLLM_KIMI_K3_MEGA_MOE_CAPTURE_DIR
                            os.makedirs(directory, exist_ok=True)
                            _atomic_capture_save(
                                weights, os.path.join(directory, weights_ref)
                            )
                            _MEGA_MOE_CAPTURED_WEIGHT_KEYS.add(weight_key)
                            del weights
                    prepared = {
                        key: _mega_moe_cpu_data(getattr(symm_buffer, key)[:num_tokens])
                        for key in ("x", "x_sf", "topk_idx", "topk_weights", "x_scales")
                        if getattr(symm_buffer, key, None) is not None
                        and (key != "x_scales" or fmt.uses_nvfp4_api)
                        and (key != "x_sf" or fmt.hidden_quant is not None)
                    }
                    if self.has_fused_shared_experts:
                        prepared["shared_l1_acts"] = _mega_moe_cpu_data(
                            symm_buffer.shared_l1_acts[:num_tokens]
                        )
                        prepared["shared_l1_acts_sf"] = _mega_moe_cpu_data(shared_x_sf)
                    data = {
                        "schema": record["schema"],
                        "record": record,
                        "hidden_states": _mega_moe_cpu_data(hidden_states),
                        "topk_ids": _mega_moe_cpu_data(topk_ids),
                        "topk_weights": _mega_moe_cpu_data(topk_weights),
                        "is_padding": _mega_moe_cpu_data(is_padding),
                        "prepared": prepared,
                        "weights_ref": weights_ref,
                    }
                # File I/O and CPU copies are illegal during CUDA graph capture.
                if not record["capture"]:
                    _capture_mega_moe_launch(record, data)
        getattr(deep_gemm, fmt.kernel)(
            y,
            self.l1_weights,
            self.l2_weights,
            symm_buffer,
            fast_math=self.fast_math,
            **kwargs,
        )
        if shared_experts is not None:
            y += shared_experts(hidden_states)
        return y


DeepGemmMegaMoEExperts.weight_loader.supports_moe_loading = True  # type: ignore[attr-defined]
