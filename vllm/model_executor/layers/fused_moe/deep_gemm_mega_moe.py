# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepGEMM MegaMoE experts: fused EP dispatch, expert GEMMs and combine.

Each `MEGA_MOE_*` format is one row of the feature matrix: a checkpoint
expert format and the kernel that runs it on SM90 or SM100.
`mega_moe_weight_format` looks up the row for this GPU. MX weights and
activations carry one UE8M0 scale per 1x32 block (SM90 activations use one FP32
scale per 1x128 block). NVFP4 weights carry one E4M3 scale per 1x16 block plus
a per-expert FP32 global scale; NVFP4 dispatch scales each token by its own
FP32 scale. Block-FP8 weights carry one FP32 scale per 128x128 block; SM100
runs them requantized to MXFP8.
"""

import math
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
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    requant_block_fp8_to_ue8m0,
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


@dataclass(frozen=True, slots=True)
class MegaMoEActivation:
    """Activation fused into the MegaMoE L1 epilogue.

    `swiglu` computes `gate * sigmoid(alpha * gate) * (up + beta)` after
    clamping gate from above and up symmetrically to `clamp`; this covers
    plain, DeepSeek-V4 (`clamp`) and GPT-OSS style (`alpha`/`beta`)
    experts. `situ` is Kimi K3's SiTU with gate tanh scale `alpha` and
    linear tanh scale `beta`; `beta=0` leaves the linear branch unscaled.
    `relu2` is the non-gated `relu(x)²`: L1 has `intermediate_size` rows.
    """

    name: Literal["swiglu", "situ", "relu2"] = "swiglu"
    clamp: float | None = None
    alpha: float = 1.0
    beta: float = 0.0

    def __post_init__(self) -> None:
        if self.name not in ("swiglu", "situ", "relu2"):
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
        if self.name == "relu2" and (
            self.clamp is not None or self.alpha != 1.0 or self.beta != 0.0
        ):
            raise ValueError(f"ReLU² takes no clamp, alpha or beta; got {self}.")

    @property
    def is_gated(self) -> bool:
        """L1 holds interleaved gate and up rows."""
        return self.name != "relu2"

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
    """One row of the MegaMoE feature matrix: how routed experts stored in
    checkpoint format `name` run on SM90 (`sm90`) or SM100."""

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
    # SM90 kernel: FP32 1x128 activation scales; it always takes
    # `num_tokens_for_block_m`.
    sm90: bool = False

    @property
    def uses_nvfp4_api(self) -> bool:
        """`nvfp4_mega_moe` has its own symmetric buffer, BLOCK_M and scales."""
        return self.kernel == "nvfp4_mega_moe"

    @property
    def stages_block_scales(self) -> bool:
        """Block-FP8 weights load into the kernel tensors as they are; their
        block scales are staged until `process_weights_after_loading`
        converts them."""
        return self.name == "fp8_block"


MEGA_MOE_MXFP4 = MegaMoEWeightFormat(
    name="mxfp4",
    mma_type="fp8xfp4",
    kernel="fp8_fp4_mega_moe",
    routed=_MXFP4_WEIGHT,
    shared=(_MXFP8_WEIGHT,),
    hidden_quant=kMxfp8Dynamic,
    activations=frozenset({"swiglu", "situ", "relu2"}),
)
MEGA_MOE_MXFP8 = MegaMoEWeightFormat(
    name="mxfp8",
    mma_type="fp8xfp8",
    kernel="fp8_fp4_mega_moe",
    routed=_MXFP8_WEIGHT,
    shared=(_MXFP8_WEIGHT,),
    hidden_quant=kMxfp8Dynamic,
    activations=frozenset({"swiglu", "situ", "relu2"}),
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
# Requantized to MXFP8 after loading, exactly for power-of-two block scales.
MEGA_MOE_FP8_BLOCK = replace(MEGA_MOE_MXFP8, name="fp8_block")
MEGA_MOE_MXFP4_SM90 = replace(
    MEGA_MOE_MXFP4,
    hidden_quant=QuantKey(
        FP8_DTYPE,
        ScaleDesc(torch.float32, False, GroupShape(1, 128)),
        symmetric=True,
    ),
    activations=frozenset({"swiglu"}),
    sm90=True,
)
# Block-FP8 routed and shared experts on SM90, as stored.
MEGA_MOE_FP8_BLOCK_SM90 = replace(
    MEGA_MOE_MXFP4_SM90,
    name="fp8_block",
    mma_type="fp8xfp8",
    routed=_FP8_BLOCK_WEIGHT,
    shared=(_FP8_BLOCK_WEIGHT,),
)
_WEIGHT_FORMATS = {
    (fmt.name, fmt.sm90): fmt
    for fmt in (
        MEGA_MOE_MXFP4,
        MEGA_MOE_MXFP8,
        MEGA_MOE_NVFP4,
        MEGA_MOE_BF16,
        MEGA_MOE_FP8_BLOCK,
        MEGA_MOE_MXFP4_SM90,
        MEGA_MOE_FP8_BLOCK_SM90,
    )
}


def mega_moe_weight_format(checkpoint_format: str) -> MegaMoEWeightFormat:
    """The feature-matrix row of routed experts stored as `checkpoint_format`
    (`bf16`, `fp8_block`, `mxfp8`, `mxfp4` or `nvfp4`) on the current GPU.

    Raises:
        NotImplementedError: If no DeepGEMM kernel runs them on this GPU.

    """
    sm90 = current_platform.is_device_capability(
        90, device_id=torch.accelerator.current_device_index()
    )
    weight_format = _WEIGHT_FORMATS.get((checkpoint_format, sm90))
    if weight_format is None:
        supported = sorted(name for name, is_sm90 in _WEIGHT_FORMATS if is_sm90 == sm90)
        raise NotImplementedError(
            f"DeepGEMM MegaMoE on {'SM90' if sm90 else 'SM100'} runs {supported} "
            f"experts, not {checkpoint_format}."
        )
    return weight_format


@dataclass(frozen=True)
class MegaMoEStagedInputs:
    """The symmetric buffer's input views for one launch, for a caller that
    writes them itself in `prepare_megamoe_inputs`' layout and then calls
    `forward(..., prestaged=True)`.

    `x`: FP8 rows; `x_sf`: their UE8M0 scales per 32 columns, four packed
    per int32 per 128 columns; `topk_idx`: int64 expert ids, -1 for rows in
    `is_padding`; `topk_weights`: fp32 weights, 0 for those rows.
    """

    x: torch.Tensor
    x_sf: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor
    is_padding: torch.Tensor | None


def check_deep_gemm_mega_moe_supported(
    device: torch.device,
    hidden_size: int,
    intermediate_size: int,
    weight_format: MegaMoEWeightFormat,
    activation: MegaMoEActivation | None = None,
) -> None:
    """Raise unless DeepGEMM MegaMoE can run `weight_format` on `device` with
    these shapes.

    Raises:
        NotImplementedError: If the device architecture is unsupported or
            `weight_format` is another architecture's row.
        ValueError: If the shapes are unsupported.

    """
    device_id = device.index or 0
    sm90 = current_platform.is_device_capability(90, device_id=device_id)
    if not (
        sm90 or current_platform.is_device_capability_family(100, device_id=device_id)
    ):
        raise NotImplementedError("DeepGEMM MegaMoE requires SM90 or SM100 GPUs.")
    if weight_format.sm90 != sm90:
        raise NotImplementedError(
            f"The {'SM90' if weight_format.sm90 else 'SM100'} DeepGEMM MegaMoE "
            f"{weight_format.name} row cannot run on this GPU; get the row from "
            "mega_moe_weight_format."
        )
    if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
        raise ValueError(
            "DeepGEMM MegaMoE requires hidden and intermediate sizes "
            "to be multiples of 128."
        )
    if (
        activation is not None
        and activation.name == "relu2"
        and (
            hidden_size % 256 != 0
            or intermediate_size % 256 != 0
            or intermediate_size > 8192
        )
    ):
        raise ValueError(
            "DeepGEMM ReLU² MegaMoE requires hidden and intermediate sizes "
            "to be multiples of 256 and the intermediate size to be at most 8192."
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
    transform, except for the shards `process_weights_after_loading` converts:
    block-FP8 shards (block scales laid out on SM90, requantized to MXFP8 on
    SM100) and, on SM90, a fused MXFP8 shared expert.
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
        weight_format: Row of the feature matrix for the checkpoint's routed
            experts on this GPU, from `mega_moe_weight_format`.
        shared_experts: Shared MLP to fuse if it is unsharded and in one of
            the `weight_format.shared` precisions; `None` never fuses.
        max_num_tokens: Most tokens one rank passes to `forward`; the
            symmetric buffer is sized for it. Defaults to
            `max_num_batched_tokens`. A caller that hands this layer only its
            sequence-parallel shard of the batch can pass the shard size.
        l2_input_scale: Fixed `w2` `input_scale` that replaces the
            checkpoint's, for QAT recipes that quantize the L2 input with a
            constant scale.
        post_expert_norm_eps: Turns on the post-expert norm
            `rms_norm(y) * post_expert_norm_scale[e]` of every route before
            the weighted top-k sum. `post_expert_norm_scale` is FP32
            `[num_local_experts, hidden_size]`, moved by EPLB and loaded from
            the `[num_logical_experts, hidden_size]` checkpoint tensor. A
            fused shared expert is normalized too, with
            `shared_post_expert_norm_scale` `[hidden_size]`: the row after the
            routed ones in the kernel's table, which EPLB does not move.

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
        post_expert_norm_eps: float | None = None,
        prefix: str = "",
    ):
        super().__init__()
        device = torch.get_default_device()
        if device.type != current_platform.device_type:  # meta under ipc_cache
            device = torch.device(
                current_platform.device_type, torch.accelerator.current_device_index()
            )
        check_deep_gemm_mega_moe_supported(
            device, hidden_size, intermediate_size, weight_format, activation
        )
        if activation.name not in weight_format.activations:
            raise NotImplementedError(
                f"DeepGEMM MegaMoE {weight_format.name} experts support "
                f"{sorted(weight_format.activations)}, not {activation.name!r}."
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
        self.post_expert_norm_eps = post_expert_norm_eps
        if post_expert_norm_eps is not None and (
            weight_format.kernel != "fp8_fp4_mega_moe" or weight_format.sm90
        ):
            raise NotImplementedError(
                "The MegaMoE post-expert norm runs in the SM100 fp8_fp4_mega_moe "
                f"kernel only, not with {weight_format.name} experts."
            )
        self._kernel_kwargs = activation.kernel_kwargs()
        self._block_m_from_mean_tokens = self._kernel_takes_block_m_hint()
        self.eplb_state = EplbLayerState()
        # Routed weights split over the GPU's locality domains (`localize_weights`)
        self.localized = False
        # Max of w2_input_scale, set after loading.
        self.l2_activation_scale = 1.0
        # Shards whose weight / scale loaded since the last
        # process_weights_after_loading, as (local expert id, shard id); the
        # fused shared expert has expert id None.
        self._new_weights: set[tuple[int | None, str]] = set()
        self._new_scales: set[tuple[int | None, str]] = set()

        self.num_shared_experts, self.shared_spec = self._fusable_shared_experts(
            shared_experts
        )
        # The FP8 kernel reads BF16 shared-expert inputs from the caller.
        self._shared_takes_x_bf16 = (
            self.shared_spec is not None
            and self.shared_spec.scale_group_k is None
            and weight_format.kernel == "fp8_fp4_mega_moe"
        )
        self._create_weights()
        for name, param in self.named_parameters(recurse=False):
            shared = name.startswith("shared_")
            if name == "post_expert_norm_scale":
                set_weight_attrs(
                    param, {"weight_loader": self.post_expert_norm_scale_loader}
                )
                continue
            if name == "shared_post_expert_norm_scale":
                continue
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
        required = {"num_shared_experts", "shared_l1_weights", "shared_l2_weights"}
        if spec.scale_group_k is None and fmt.kernel == "fp8_fp4_mega_moe":
            required |= {"shared_dtype", "x_bf16"}
        # Scaled shared inputs are laid out by the runtime BLOCK_M.
        return required <= api and (
            spec.scale_group_k is None or hasattr(deep_gemm, block_m_api)
        )

    def _kernel_takes_block_m_hint(self) -> bool:
        """Whether the kernel takes `num_tokens_for_block_m`.

        The SM90 kernel always does. In DeepGEMM builds from before the SM100
        kernels took it, `fp8_fp4_mega_moe` accepts it but asserts SM90, and
        `bf16_mega_moe` (which gained it with the SM100 kernels) lacks it, so
        check `bf16_mega_moe` as well as the format's kernel.
        """
        if self.weight_format.sm90:
            return True
        from vllm.utils.deep_gemm import _import_deep_gemm

        deep_gemm = _import_deep_gemm()
        apis = ("bf16_mega_moe", self.weight_format.kernel)
        try:
            params = [signature(getattr(deep_gemm, api)).parameters for api in apis]
        except (AttributeError, TypeError, ValueError):
            return False
        return all("num_tokens_for_block_m" in p for p in params)

    def _create_weights(self) -> None:
        """Register the routed and fused shared-expert parameters.

        Routed parameters are indexed by local expert on dim 0, which EPLB moves,
        except `w13_weight_scale_2`, `(2, e)` so its w1 row is the kernel's
        contiguous L1 alpha, and `w2_input_scale`, indexed by logical expert on
        every rank and not moved.
        """
        e, h, i = self.num_local_experts, self.hidden_size, self.intermediate_size
        fmt = self.weight_format
        l1_rows = 2 * i if self.activation.is_gated else i
        self._register_weight("w13", (e, l1_rows, h), fmt.routed)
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
        if self.post_expert_norm_eps is not None:
            # The kernel's table: local expert rows, then the fused shared row.
            rows = e + int(self.has_fused_shared_experts)
            table = torch.zeros(rows, h, dtype=torch.float32)
            self.register_parameter(
                "post_expert_norm_scale", nn.Parameter(table[:e], requires_grad=False)
            )
            if self.has_fused_shared_experts:
                shared = nn.Parameter(table[e], requires_grad=False)
                self.register_parameter("shared_post_expert_norm_scale", shared)
        if self.shared_spec is not None:
            # The shared expert has the layout of one routed expert slice.
            s = i * self.num_shared_experts
            shared_l1_rows = 2 * s if self.activation.is_gated else s
            self._register_weight("shared_l1", (shared_l1_rows, h), self.shared_spec)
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
        if self.weight_format.stages_block_scales:
            # The checkpoint's FP32 128x128 block scales, in checkpoint rows. The
            # kernel scale is derived from them and never loaded.
            scale = torch.zeros(*outer, n // 128, k // 128, dtype=torch.float32)
            register(f"{name}_weight_scale_inv", scale)
            getattr(self, f"{name}_weight_scale").weight_loader_numel = 0

    def _kernel_weights(
        self, name: str
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        weight = getattr(self, f"{name}_weight")
        scale = getattr(self, f"{name}_weight_scale", None)
        return weight if scale is None else (weight, scale)

    def localize_weights(self) -> bool:
        """Home each routed weight's N slices in the GPU's locality domains
        (B200: one per die), the domains whose SMs the MegaMoE scheduler gives
        those N clusters, so that every expert streams from die-local memory.

        Outputs are bitwise unchanged. The weights become `(domains, experts,
        N / domains, K)`, which neither reloading nor EPLB handles, so callers
        opt in once loading is done. Returns whether the weights moved.
        """
        from vllm.utils.deep_gemm import _import_deep_gemm

        deep_gemm = _import_deep_gemm()
        fmt = self.weight_format
        if (
            self.localized
            or not hasattr(deep_gemm, "localize")
            or fmt.uses_nvfp4_api
            or fmt.routed.scale_group_k is None
            or self.shared_spec is not None
            or self.eplb_state.logical_to_physical_map is not None
        ):
            return False
        domains = deep_gemm.get_num_locality_domains()
        if domains < 2 or not deep_gemm.is_localization_available():
            return False
        # The kernel splits N over the domains in whole 2-SM clusters of up to
        # 256 columns each, else runs one domain
        params = [self.w13_weight, self.w2_weight]
        if any(p.shape[-2] % (domains * 2 * 256) for p in params):
            return False
        for param in params:
            param.data = deep_gemm.localize(param.data, dim=-2)
        self.localized = True
        return True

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
        if self.localized:
            raise RuntimeError(f"{self.prefix}: localized weights cannot be reloaded")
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
        is_block_scale = weight_name.endswith("weight_scale_inv")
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
            elif is_block_scale:
                self._shard_rows(dst[local_expert_id], shard_id).copy_(loaded_weight)
            else:
                self._load_weight(
                    dst[local_expert_id], loaded_weight, shard_id, is_scale
                )
        if self.weight_format.stages_block_scales and not loaded_weight.is_meta:
            new = self._new_scales if is_block_scale else self._new_weights
            new.update(
                (local_expert_id, shard_id) for local_expert_id in local_expert_ids
            )
        return True if return_success else None

    def post_expert_norm_scale_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        """Write the rows of the local slots of a `[num_logical_experts,
        hidden_size]` norm scale."""
        expected = (self.num_logical_experts, self.hidden_size)
        if tuple(loaded_weight.shape) != expected:
            raise ValueError(
                f"{self.prefix}: post-expert norm scale shape "
                f"{tuple(loaded_weight.shape)} is not {expected}"
            )
        for expert_id in range(self.num_logical_experts):
            for local_expert_id in self._map_global_expert_id(expert_id):
                param.data[local_expert_id].copy_(loaded_weight[expert_id])

    def _post_expert_norm_kwargs(self) -> dict[str, Any]:
        """Kernel arguments of the post-expert norm; empty when it is off."""
        if self.post_expert_norm_eps is None:
            return {}
        scales = self.post_expert_norm_scale
        if self.has_fused_shared_experts:
            # The table with the shared row, which shares its storage.
            shared = self.shared_post_expert_norm_scale
            assert shared.data_ptr() == scales.data_ptr() + scales.nbytes
            scales = scales.as_strided(
                (len(scales) + 1, scales.shape[1]), scales.stride()
            )
        return {
            "post_expert_norm_scales": scales,
            "post_expert_norm_eps": self.post_expert_norm_eps,
        }

    def process_weights_after_loading(self) -> None:
        """Convert newly loaded shards to the kernel format, check the NVFP4
        global scales and set the L2 activation scale; runs after every load
        and reload.

        Raises:
            ValueError: If a shard's weight or scale loaded without the other,
                or if an expert's `w1` and `w3` `weight_scale_2` differ; the
                kernel takes one L1 scale per expert.

        """
        self._convert_new_shards()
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

    # Shards of each per-expert projection; fused ones hold gate rows, then up rows.
    _PER_EXPERT_SHARDS: ClassVar[dict[str, tuple[str, ...]]] = {
        "w1": ("w1",),
        "gate_proj": ("w1",),
        "w3": ("w3",),
        "up_proj": ("w3",),
        "w2": ("w2",),
        "down_proj": ("w2",),
        "w13": ("w1", "w3"),
        "gate_up_proj": ("w1", "w3"),
    }
    # Fused checkpoint tensors, [num_experts, ...] with gate rows before up rows;
    # `up_proj` is the L1 of non-gated experts.
    _FUSED_EXPERT_SHARDS: ClassVar[dict[str, tuple[str, ...]]] = {
        "gate_up_proj": ("w1", "w3"),
        "w13": ("w1", "w3"),
        "up_proj": ("w1",),
        "down_proj": ("w2",),
        "w2": ("w2",),
    }

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        """Load per-expert `{e}.{w1,w2,w3}.*` (or `{e}.{gate,up,down}_proj.*`),
        fused `gate_up_proj`/`down_proj` (or `w13`/`w2`) and `shared_experts.*`
        tensors."""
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
            projection, _, suffix = rest.partition(".")
            table = self._PER_EXPERT_SHARDS
            tensors: Iterable[tuple[int, torch.Tensor]] = [(int(head), weight)]
        else:  # one tensor for all experts, [num_experts, ...]
            projection, suffix = head, rest or "weight"
            table, tensors = self._FUSED_EXPERT_SHARDS, enumerate(weight)
        if (shard_ids := table.get(projection)) is None:
            raise ValueError(f"Unexpected MegaMoE expert tensor: {name}")
        n = len(shard_ids)
        for expert_id, tensor in tensors:
            # Gate and up share a scalar global scale.
            shards = (tensor,) * n if tensor.numel() == 1 else tensor.chunk(n)
            for shard_id, shard in zip(shard_ids, shards):
                yield expert_id, shard_id, suffix, shard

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

    def _shard_id(self, name: str) -> str:
        shard_ids = self._PER_EXPERT_SHARDS.get(name.split(".")[-2], ())
        if len(shard_ids) != 1:
            raise ValueError(f"Unexpected MegaMoE expert tensor: {name}")
        return shard_ids[0]

    def load_shared_expert_weight(self, name: str, loaded_weight: torch.Tensor) -> str:
        """Load one shared-expert checkpoint tensor; return the parameter name."""
        layer = "shared_l2" if self._shard_id(name) == "w2" else "shared_l1"
        suffix = "weight"
        if "weight_scale" in name:
            staged = self.weight_format.stages_block_scales
            suffix = "weight_scale_inv" if staged else "weight_scale"
        param = getattr(self, f"{layer}_{suffix}")
        param.weight_loader(param, loaded_weight, name)
        return f"{name.partition('shared_experts.')[0]}experts.{layer}_{suffix}"

    def shared_weight_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, weight_name: str
    ) -> None:
        shard_id = self._shard_id(weight_name)
        is_scale = "weight_scale" in weight_name
        fmt = self.weight_format
        if is_scale and fmt.stages_block_scales:
            self._shard_rows(param.data, shard_id).copy_(loaded_weight)
        else:
            self._load_weight(param.data, loaded_weight, shard_id, is_scale)
        if (fmt.sm90 or fmt.stages_block_scales) and not loaded_weight.is_meta:
            (self._new_scales if is_scale else self._new_weights).add((None, shard_id))

    @torch.no_grad()
    def _convert_new_shards(self) -> None:
        """Convert the shards loaded since the last call to the kernel format.

        Only shards the weight loaders wrote count: kernel-format reloads write
        the kernel tensors directly and convert nothing.

        Block-FP8 experts: on SM90 the staged block scales of every new shard
        are copied into the kernel layout; on SM100 every new shard is
        requantized to MXFP8 in place. MXFP4 experts on SM90: new shards of the
        fused MXFP8 shared expert are requantized to SM90 scales.
        Requantization is row-local and leaves requantized rows unchanged, so a
        reloaded shard is exact when both its weight and scale arrived. A
        weight update may send the two in separate `load_weights` calls, but
        both have to be in by now.

        Raises:
            ValueError: If a shard's weight or scale loaded without the other.

        """
        unpaired = self._new_weights ^ self._new_scales
        if unpaired:
            raise ValueError(
                f"{self.prefix}: shards (local expert, shard; None is the shared "
                "expert) loaded without their weight or scale: "
                f"{sorted(unpaired, key=str)}"
            )
        fmt = self.weight_format
        if fmt.stages_block_scales and fmt.sm90:
            for e, shard_id in self._new_scales:
                _, scale, block_scale = self._block_fp8_tensors(e, shard_id)
                if shard_id != "w2":
                    # The kernel's L1 block rows alternate gate and up.
                    half = int(shard_id == "w3")
                    scale = scale.view(-1, 2, scale.shape[-1])[:, half]
                scale.copy_(self._shard_rows(block_scale, shard_id))
        elif fmt.stages_block_scales:
            for shard_id in ("w1", "w3", "w2"):
                experts = sorted(
                    e for e, s in self._new_weights if s == shard_id and e is not None
                )
                # Eight experts at a time bound the FP32 requantization memory.
                for start in range(0, len(experts), 8):
                    self._requantize_to_mxfp8(
                        [
                            self._block_fp8_tensors(e, shard_id)
                            for e in experts[start : start + 8]
                        ],
                        shard_id,
                    )
                if (None, shard_id) in self._new_weights:
                    self._requantize_to_mxfp8(
                        [self._block_fp8_tensors(None, shard_id)], shard_id
                    )
        elif fmt.sm90:
            # MXFP4 on SM90: the fused MXFP8 shared expert takes SM90 scales.
            from vllm.utils.deep_gemm import requantize_fp8_weights_for_sm90_mega_moe

            for name in {self._param_prefix(e, s) for e, s in self._new_weights}:
                weight, scale = self._kernel_weights(name)
                requantized = requantize_fp8_weights_for_sm90_mega_moe(
                    (weight.data, scale.data), is_sf_transposed_for_utccp=True
                )
                for param, data in zip((weight, scale), requantized):
                    param.data.copy_(data)
        self._new_weights.clear()
        self._new_scales.clear()

    @staticmethod
    def _param_prefix(local_expert_id: int | None, shard_id: str) -> str:
        """Prefix of the parameters holding `shard_id` of the routed experts,
        or of the shared expert for `local_expert_id` None."""
        if local_expert_id is None:
            return "shared_l2" if shard_id == "w2" else "shared_l1"
        return "w2" if shard_id == "w2" else "w13"

    def _block_fp8_tensors(
        self, local_expert_id: int | None, shard_id: str
    ) -> tuple[torch.Tensor, ...]:
        """Kernel weight, kernel scale and staged block scale of one routed
        expert, or of the shared expert for `local_expert_id` None."""
        name = self._param_prefix(local_expert_id, shard_id)
        tensors = tuple(
            getattr(self, f"{name}_{suffix}").data
            for suffix in ("weight", "weight_scale", "weight_scale_inv")
        )
        if local_expert_id is None:
            return tensors
        return tuple(t[local_expert_id] for t in tensors)

    def _requantize_to_mxfp8(
        self, tensors: list[tuple[torch.Tensor, ...]], shard_id: str
    ) -> None:
        """Requantize `shard_id` of each block-FP8 weight to MXFP8 in place."""
        # A shard's layout destination is its checkpoint rows; the source is unused.
        raw = torch.stack(
            [
                self._kernel_layout_shard(w, w, shard_id, False)[0].reshape(
                    -1, w.shape[-1]
                )
                for w, _, _ in tensors
            ]
        )
        block_scale = torch.stack(
            [self._shard_rows(s, shard_id) for _, _, s in tensors]
        )
        # Power-of-two block scales requantize exactly; any other is rounded.
        if not torch.equal(block_scale, block_scale.log2().round().exp2()):
            logger.warning_once(
                "DeepGEMM MegaMoE runs block-FP8 experts as MXFP8 on SM100. The "
                "checkpoint's 128x128 block scales are not all powers of two, so "
                "requantizing them to UE8M0 scales per 1x32 changes the expert "
                "weights. Use another moe_backend to run them as they are."
            )
        weight, sf = requant_block_fp8_to_ue8m0(raw, block_scale)
        for (dst, dst_scale, _), w, s in zip(tensors, weight, sf):
            self._load_weight(dst, w, shard_id, False)
            self._load_weight(dst_scale, s, shard_id, True)

    @staticmethod
    def _shard_rows(t: torch.Tensor, shard_id: str) -> torch.Tensor:
        """Rows of `t` (gate rows, then up rows, for w13) that hold `shard_id`."""
        if shard_id == "w2":
            return t
        half = t.shape[0] // 2
        return t[:half] if shard_id == "w1" else t[half:]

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
        gated = self.activation.is_gated
        if shard_id not in ("w1", "w2", "w3") or (shard_id == "w3" and not gated):
            raise ValueError(
                f"Unsupported expert shard id {shard_id} for "
                f"{self.activation.name} experts"
            )
        rows = dst.shape[0] // (1 if shard_id == "w2" or not gated else 2)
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
        dst, src = self._kernel_layout_shard(dst, src, shard_id, is_scale, gated)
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
        gated: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pair a checkpoint shard with its destination in the MegaMoE layout.

        Only dim 0 (rows) is rearranged; the trailing dims are carried as is.
        Non-gated L1 shards take the w2 layout: no gate/up interleave.
        """
        k = src.shape[1:]
        if shard_id == "w2" or not gated:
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
        key = (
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
            self.post_expert_norm_eps is not None,
        )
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
                kwargs = (
                    {"shared_dtype": torch.bfloat16}
                    if self._shared_takes_x_bf16
                    else {}
                )
                if self.post_expert_norm_eps is not None:
                    kwargs["with_post_expert_norm"] = True
                symm_buffer = deep_gemm.get_symm_buffer_for_mega_moe(
                    *args,
                    num_shared_experts=self.num_shared_experts,
                    mma_type=self.weight_format.mma_type,
                    activation=self.activation.name,
                    **kwargs,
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
        """BLOCK_M the MegaMoE kernel picks for `num_tokens`: this rank's tokens,
        or the `num_tokens_for_block_m` passed to it."""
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
        if self.localized:
            raise RuntimeError(f"{self.prefix}: EPLB cannot move localized weights")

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

    def _padding_mask(self, num_tokens: int) -> torch.Tensor | None:
        """Rows the launch leaves unrouted (the forward context's padding)."""
        if not (envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available()):
            return None
        is_padding = get_forward_context().is_padding
        return None if is_padding is None else is_padding[:num_tokens]

    def staged_inputs(self, num_tokens: int) -> MegaMoEStagedInputs | None:
        """The input views a caller fills to skip `prepare_megamoe_inputs`
        for a launch of `num_tokens` rows, or None where only that staging
        applies: other than MXFP8 dispatch, fused shared experts, EPLB or a
        routing capture."""
        if (
            self.weight_format.hidden_quant != kMxfp8Dynamic
            or self.weight_format.uses_nvfp4_api
            or self.shared_spec is not None
            or self.eplb_state.logical_to_physical_map is not None
            or self.capture_fn is not None
            or num_tokens > self.max_num_tokens
        ):
            return None
        symm_buffer = self.get_symm_buffer()
        return MegaMoEStagedInputs(
            symm_buffer.x[:num_tokens],
            symm_buffer.x_sf[:num_tokens],
            symm_buffer.topk_idx[:num_tokens],
            symm_buffer.topk_weights[:num_tokens],
            self._padding_mask(num_tokens),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: nn.Module | None = None,
        prestaged: bool = False,
    ) -> torch.Tensor:
        """Run the routed and shared experts on this rank's tokens.

        Args:
            hidden_states: BF16 `[num_tokens, hidden_size]` activations.
            topk_weights: `[num_tokens, top_k]` routing weights.
            topk_ids: `[num_tokens, top_k]` logical expert ids.
            shared_experts: Unfused shared MLP, run on `hidden_states` and
                added to the output. Must be `None` when this layer fused the
                shared expert at construction.
            prestaged: The caller has written this launch's inputs into
                `staged_inputs(num_tokens)`; `hidden_states` then only
                gives the output's shape and is not read, and the routing
                arguments are not read either.

        Returns:
            BF16 `[num_tokens, hidden_size]` routed plus shared expert output.

        """
        if shared_experts is not None and self.has_fused_shared_experts:
            raise ValueError(
                f"{self.prefix} fuses the shared expert into MegaMoE; "
                "pass shared_experts=None."
            )
        num_tokens = hidden_states.shape[0]
        if num_tokens > self.max_num_tokens:
            raise ValueError(
                f"MegaMoE got {num_tokens} tokens, but the symmetric buffer was "
                f"sized for {self.max_num_tokens}."
            )
        self._synchronize_first_launch()
        if prestaged and self.staged_inputs(num_tokens) is None:
            raise ValueError(f"{self.prefix} cannot take prestaged inputs")

        is_padding = self._padding_mask(num_tokens)

        # Capture logical ids; staging maps them to EPLB physical replicas.
        if self.capture_fn is not None:
            self.capture_fn(topk_ids)

        from vllm.utils.deep_gemm import _import_deep_gemm

        deep_gemm = _import_deep_gemm()
        fmt = self.weight_format
        symm_buffer = self.get_symm_buffer()
        kwargs = dict(self._kernel_kwargs)
        block_m_num_tokens = num_tokens
        if self._block_m_from_mean_tokens:
            # Each rank's experts receive the tokens of every rank, so pick
            # BLOCK_M from the mean tokens per rank, the same on all ranks, not
            # from this rank's count (16-row tiles on a light or empty rank).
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
        elif not prestaged:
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
        if self._shared_takes_x_bf16:
            kwargs["x_bf16"] = hidden_states.contiguous()
        kwargs.update(self._post_expert_norm_kwargs())
        y = torch.empty_like(hidden_states, dtype=torch.bfloat16)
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
