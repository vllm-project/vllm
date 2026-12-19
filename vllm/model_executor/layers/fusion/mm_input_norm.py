# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused Normalisation on the Device.

Equivalent to::

    output = (input * rescale_factor - image_mean) / image_std

The default path uses a single per-channel affine transform::

    output = input * weight[c] + bias[c]

where::

    weight = rescale_factor / image_std
    bias = -image_mean / image_std

Processors using torchvision's normalization subtract the mean and divide by
the standard deviation in raw pixel units.
"""

from typing import Literal, get_args

import torch
from torch import nn

from vllm.config import ModelConfig
from vllm.model_executor.custom_op import CustomOp
from vllm.transformers_utils.mm_input_norm import NormParams as NormParams
from vllm.transformers_utils.mm_input_norm import resolve_image_norm_params
from vllm.transformers_utils.processor import get_processor_config
from vllm.triton_utils import tl, triton


@triton.jit
def _fused_mm_input_norm_kernel(
    x_ptr,
    y_ptr,
    weight_ptr,
    bias_ptr,
    mean_ptr,
    std_ptr,
    numel,
    L,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # 1D grid over the flattened (P, C, L) tensor. Each program processes
    # BLOCK contiguous elements; the channel index is recovered from the
    # flat offset via `(offs // L) % C`. int32 offsets: int64 division is
    # ~2x slower here (measured on GB200); the wrapper asserts
    # numel < 2**31 so the flat index never overflows.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    c = (offs // L) % C

    x = tl.load(
        x_ptr + offs,
        mask=mask,
        other=0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    if mean_ptr is not None:
        mean = tl.load(mean_ptr + c, mask=mask, other=0).to(tl.float32)
        std = tl.load(std_ptr + c, mask=mask, other=1).to(tl.float32)
        y = tl.div_rn(x - mean, std)
    else:
        weight = tl.load(weight_ptr + c, mask=mask, other=0).to(tl.float32)
        bias = tl.load(bias_ptr + c, mask=mask, other=0).to(tl.float32)
        y = x * weight + bias
    tl.store(
        y_ptr + offs,
        y,
        mask=mask,
        eviction_policy="evict_first",
    )


def fused_mm_input_norm_triton(
    inputs: torch.Tensor,
    outputs: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    pixel_mean: torch.Tensor | None = None,
    pixel_std: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused per-channel transform for normalisation.

    Args:
        inputs: Input tensor, shape `(P, C, L)`. A contiguous copy is
            materialized internally if needed.
        outputs: Output tensor, contiguous and shaped exactly `(P, C, L)`.
        weight: Per-channel scale, shape `(C,)`.
        bias: Per-channel shift, shape `(C,)`.
        pixel_mean: Per-channel mean in raw pixel units.
        pixel_std: Per-channel standard deviation in raw pixel units.
            When these are provided, the kernel subtracts before dividing.

    Returns:
        `outputs`, for chaining.

    """
    P, C, L = inputs.shape
    assert outputs.shape == (P, C, L), (
        f"outputs shape {tuple(outputs.shape)} != inputs shape {(P, C, L)}"
    )
    if pixel_mean is not None:
        assert weight is None and bias is None and pixel_std is not None
        assert pixel_mean.numel() == C and pixel_std.numel() == C
        pixel_mean, pixel_std = pixel_mean.contiguous(), pixel_std.contiguous()
    else:
        assert pixel_std is None and weight is not None and bias is not None
        assert weight.numel() == C and bias.numel() == C, (
            f"weight/bias must have {C} elements, got {weight.numel()} / {bias.numel()}"
        )
        weight, bias = weight.contiguous(), bias.contiguous()
    # The flat 1D kernel writes outputs by raw offset; a non-contiguous
    # buffer would be written at the wrong locations and cannot be
    # auto-materialized without breaking the caller's aliasing.
    assert outputs.is_contiguous(), "outputs must be contiguous"

    # Tile size along the flattened element axis. 1024 with 4 warps gives
    # 8 elements per lane and benchmarks fastest across realistic image
    # sizes; larger tiles starve the SMs on small inputs.
    BLOCK_SIZE = 1024

    numel = P * C * L
    # The kernel indexes with int32 offsets (int64 division costs ~2x
    # throughput); guard the flat index range here.
    assert numel < 2**31, f"numel={numel} exceeds the int32 index range"

    grid = (triton.cdiv(numel, BLOCK_SIZE),)

    _fused_mm_input_norm_kernel[grid](
        inputs.contiguous(),
        outputs,
        weight,
        bias,
        pixel_mean,
        pixel_std,
        numel,
        L,
        C=C,
        BLOCK=BLOCK_SIZE,
        num_warps=4,  # 8 elements per lane at BLOCK_SIZE=1024
    )
    return outputs


# Layout of the tensors (a.k.a. ``pixel_values``) passed to ``FusedMMInputNorm``.
#
# * ``"pcl"``  — ``(patches, C * L)``: flattened per-patch pixels.
# * ``"bchw"`` — ``(B, C, H, W)``: NCHW image tensors.
InputLayout = Literal["pcl", "bchw"]
_INPUT_LAYOUTS: tuple[str, ...] = get_args(InputLayout)


def _validate_layout(layout: str) -> InputLayout:
    """Runtime validation for layouts supplied via config/plumbing.

    A `Literal` is only checked statically; validating here preserves the
    fail-fast behaviour of the previous `InputLayout(layout)` call so that
    typos do not silently fall through to the `PCL` branch.
    """
    if layout not in _INPUT_LAYOUTS:
        raise ValueError(f"invalid layout {layout!r}; expected one of {_INPUT_LAYOUTS}")
    return layout  # type: ignore[return-value]


class IdentityInputNorm(nn.Module):
    """Stand-in used when the processor requires no rescale/normalise.

    Not a no-op: with `mm_device_do_normalize` enabled, raw `uint8`
    pixels travel to the device unprocessed and must be cast to
    `visual_dtype` here.
    """

    @property
    def input_dtype(self) -> torch.dtype | None:
        return None

    def forward(
        self, pixel_values: torch.Tensor, visual_dtype: torch.dtype
    ) -> torch.Tensor:
        return pixel_values.to(visual_dtype, copy=False)


@CustomOp.register("fused_mm_input_norm")
class FusedMMInputNorm(CustomOp):
    """Module that applies rescaling and normalisation to input images.
    Equivalent to: output = (input * rescale_factor - mean) / std

    Dtype semantics:

    * Input dtype — the dtype of the `pixel_values` argument to `forward_*`.
      It is `uint8` when `mm_device_do_normalize` is enabled (raw bytes
      travel to the device unprocessed) and equals `visual_dtype`
      otherwise.
    * Output dtype — the `visual_dtype` argument of `forward_*`. The
      computation itself is always fp32, independent of the output dtype
      (e.g. compute fp32, emit bf16).

    Input Layout semantics:

    * `layout="pcl"`  (default) — `pixel_values` is `(patches, C*L)`,
      output has the same shape.
    * `layout="bchw"` — `pixel_values` is `(B, C, H, W)`, output has
      the same shape.

    Platform dispatch:

    * `forward_native` — pure PyTorch eager path, used as the semantic
      reference and default fallback on all platforms.
    * `forward_cuda` — Triton kernel path for CUDA devices.
    * `forward_xpu` — custom XPU kernel path.
    * `forward_oot` — out-of-tree platform override entry point; falls back
      to `forward_native` unless a plugin overrides it.
    """

    def __init__(
        self,
        image_mean: list[float],
        image_std: list[float],
        rescale_factor: float,
        channel: int = 3,
        layout: InputLayout = "pcl",
        *,
        subtract_then_divide: bool = False,
    ):
        super().__init__()

        assert len(image_mean) == len(image_std) == channel, (
            f"image_mean/image_std must have {channel} entries, "
            f"got {len(image_mean)} / {len(image_std)}"
        )
        assert rescale_factor != 0.0, "rescale_factor must be non-zero"

        self.channel = channel
        self.layout = _validate_layout(layout)
        self.subtract_then_divide = subtract_then_divide

        # Model construction can set the accelerator as PyTorch's default
        # device; build the buffers on CPU first, then move them over.
        mean = torch.tensor(image_mean, dtype=torch.float32, device="cpu")
        std = torch.tensor(image_std, dtype=torch.float32, device="cpu")
        device = torch.get_default_device()
        # Processor-derived constants must survive dummy weight initialization.
        if subtract_then_divide:
            inv_rescale = 1.0 / rescale_factor
            self.register_buffer(
                "pixel_mean", (mean * inv_rescale).to(device), persistent=False
            )
            self.register_buffer(
                "pixel_std", (std * inv_rescale).to(device), persistent=False
            )
        else:
            self.register_buffer(
                "weight", (rescale_factor / std).to(device), persistent=False
            )
            self.register_buffer("bias", (-mean / std).to(device), persistent=False)

    @classmethod
    def enabled(cls) -> bool:
        return True

    @property
    def input_dtype(self) -> torch.dtype | None:
        return torch.uint8

    # ------------------------------------------------------------------
    # Internal helpers shared by the platform-specific forward_* methods
    # ------------------------------------------------------------------

    @staticmethod
    def _unpack_2d(pixel_values: torch.Tensor) -> tuple[int, int]:
        assert pixel_values.ndim == 2, (
            f"pixel_values must be 2D (patches, size), got {pixel_values.dim()}D "
            f"with shape {tuple(pixel_values.shape)}"
        )
        patches, size = pixel_values.shape
        return patches, size

    def _patch_size(self, size: int) -> int:
        assert size % self.channel == 0, (
            f"size={size} is not divisible by channel={self.channel}"
        )
        return size // self.channel

    def _unpack(
        self, pixel_values: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        """Normalise either layout to `(P, C, L)` plus the output shape.

        Returns a `(x3, out_shape)` pair where `x3` is a
        `(P, C, L)` view of the input and `out_shape` is the shape
        the final output must have. The `reshape` below is a pure view
        as long as the caller's tensor is contiguous; the platform
        forward_* methods call `.contiguous()` inside
        `fused_mm_input_norm_triton` when needed.
        """
        if self.layout == "bchw":
            assert pixel_values.ndim == 4, (
                f"pixel_values must be 4D (B, C, H, W) for layout='bchw', "
                f"got {pixel_values.dim()}D with shape "
                f"{tuple(pixel_values.shape)}"
            )
            B, C, H, W = pixel_values.shape
            assert self.channel == C, (
                f"input has {C} channels, module expects {self.channel}"
            )
            return pixel_values.reshape(B, C, H * W), (B, C, H, W)

        patches, size = self._unpack_2d(pixel_values)
        patch_size = self._patch_size(size)
        return (
            pixel_values.reshape(patches, self.channel, patch_size),
            (patches, size),
        )

    # ------------------------------------------------------------------
    # Platform-specific implementations
    # ------------------------------------------------------------------

    def forward_native(
        self, pixel_values: torch.Tensor, visual_dtype: torch.dtype
    ) -> torch.Tensor:
        """Pure PyTorch eager implementation.

        This is the semantic reference implementation and the fallback used
        on any platform without a specialised kernel.
        """
        x3, out_shape = self._unpack(pixel_values)

        shape = (1, self.channel, 1)
        # FP32 buffers promote raw pixels before arithmetic.
        if self.subtract_then_divide:
            x = (x3 - self.pixel_mean.view(shape)) / self.pixel_std.view(shape)
        else:
            x = x3 * self.weight.view(shape) + self.bias.view(shape)
        return x.reshape(out_shape).to(visual_dtype)

    def forward_cuda(
        self, pixel_values: torch.Tensor, visual_dtype: torch.dtype
    ) -> torch.Tensor:
        """Triton kernel path for CUDA devices."""
        x3, out_shape = self._unpack(pixel_values)
        y = torch.empty(out_shape, dtype=visual_dtype, device=pixel_values.device)
        y3 = y.view(x3.shape)

        if self.subtract_then_divide:
            fused_mm_input_norm_triton(
                x3, y3, pixel_mean=self.pixel_mean, pixel_std=self.pixel_std
            )
        else:
            fused_mm_input_norm_triton(x3, y3, self.weight, self.bias)
        return y

    def forward_xpu(
        self, pixel_values: torch.Tensor, visual_dtype: torch.dtype
    ) -> torch.Tensor:
        """XPU fused custom kernel path for uint8 and Triton kernel path
        for others.
        """
        if self.subtract_then_divide:
            return self.forward_native(pixel_values, visual_dtype)
        if pixel_values.dtype != torch.uint8 or self.layout == "bchw":
            return self.forward_cuda(pixel_values, visual_dtype)

        # For uint8 input, falls to xpu_fused_input_norm from xpu kernels
        import vllm._xpu_ops  # noqa: F401

        return torch.ops.vllm.xpu_fused_input_norm(
            pixel_values, self.weight, self.bias, visual_dtype
        )

    def forward_oot(
        self, pixel_values: torch.Tensor, visual_dtype: torch.dtype
    ) -> torch.Tensor:
        """Out-of-tree platform override entrypoint."""
        return self.forward_native(pixel_values, visual_dtype)


def build_mm_input_norm(
    model_config: ModelConfig,
    layout: InputLayout = "pcl",
) -> nn.Module:
    """Build the input normalisation module for a model.

    Returns an `IdentityInputNorm` when device-side normalisation is
    disabled or the affine path resolves to the identity transform.
    A `FusedMMInputNorm` applies the resolved processor parameters otherwise.
    """
    mm_config = getattr(model_config, "multimodal_config", None)
    if not getattr(mm_config, "mm_device_do_normalize", False):
        return IdentityInputNorm()

    config = get_processor_config(model_config.model, revision=model_config.revision)
    params = resolve_image_norm_params(
        model_config, config, getattr(mm_config, "mm_processor_kwargs", None)
    )
    if params.is_identity:
        return IdentityInputNorm()

    return FusedMMInputNorm(
        image_mean=params.image_mean,
        image_std=params.image_std,
        rescale_factor=params.rescale_factor,
        channel=len(params.image_mean),
        layout=layout,
        subtract_then_divide=params.subtract_then_divide,
    )
