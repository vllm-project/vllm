# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Conv Layer Class."""

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm import envs
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.determinism.batch_invariant import (
    bmm_batch_invariant,
    linear_batch_invariant,
)
from vllm.platforms import current_platform


class ConvLayerBase(CustomOp):
    """Conv layer base class."""

    num_dim: int

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, ...],
        stride: int | tuple[int, ...] = 1,
        padding: int | tuple[int, ...] | Literal["same", "valid"] = 0,
        dilation: int | tuple[int, ...] = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: Literal["zeros", "reflect", "replicate", "circular"] = "zeros",
        *,
        params_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()

        if params_dtype is None:
            params_dtype = torch.get_default_dtype()

        valid_padding_strings = {"same", "valid"}
        if isinstance(padding, str) and padding not in valid_padding_strings:
            raise ValueError(
                f"Invalid padding string '{padding}'. "
                f"Expected one of {valid_padding_strings}."
            )

        if padding == "same":
            padding = (
                kernel_size // 2
                if isinstance(kernel_size, int)
                else tuple(k // 2 for k in kernel_size)
            )
        elif padding == "valid":
            padding = 0

        kernel_size = (
            (kernel_size,) * self.num_dim
            if isinstance(kernel_size, int)
            else kernel_size
        )
        stride = (stride,) * self.num_dim if isinstance(stride, int) else stride
        padding = (padding,) * self.num_dim if isinstance(padding, int) else padding
        dilation = (dilation,) * self.num_dim if isinstance(dilation, int) else dilation

        if padding == "same" and any(s != 1 for s in stride):
            raise ValueError("padding='same' is not supported for strided convolutions")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.padding_mode = padding_mode

        self.enable_linear = (
            (self.kernel_size == self.stride)
            and not any(self.padding)
            and all(d == 1 for d in self.dilation)
            and self.groups == 1
        )
        self.input_size = in_channels * math.prod(self.kernel_size)

        self.weight = nn.Parameter(
            torch.empty(
                out_channels,
                in_channels // groups,
                *kernel_size,
                dtype=params_dtype,
            ),
        )

        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_channels, dtype=params_dtype))
        else:
            self.register_parameter("bias", None)

    def _use_batch_invariant(self, x: torch.Tensor) -> bool:
        return bool(
            envs.VLLM_BATCH_INVARIANT
            and x.device.type != "cpu"
            and (self.padding_mode == "zeros" or not any(self.padding))
            and (current_platform.is_cuda_alike() or current_platform.is_xpu())
        )

    def _forward_grouped_batch_invariant(
        self,
        cols: torch.Tensor,
        batch_size: int,
        spatial_shape: tuple[int, ...],
    ) -> torch.Tensor:
        group_in = self.input_size // self.groups
        group_out = self.out_channels // self.groups
        spatial_elems = math.prod(spatial_shape)
        cols_g = (
            cols.view(batch_size, self.groups, group_in, spatial_elems)
            .permute(1, 0, 3, 2)
            .reshape(self.groups, batch_size * spatial_elems, group_in)
        )
        w_g = self.weight.view(self.groups, group_out, group_in).transpose(1, 2)
        bmm_fn = torch.bmm if current_platform.is_xpu() else bmm_batch_invariant
        out = bmm_fn(cols_g, w_g)
        spatial_dims = tuple(range(2, 2 + len(spatial_shape)))
        out = (
            out.view(self.groups, batch_size, *spatial_shape, group_out)
            .permute(1, 0, -1, *spatial_dims)
            .reshape(batch_size, self.out_channels, *spatial_shape)
        )
        if self.bias is not None:
            out = out + self.bias.view(1, -1, *((1,) * len(spatial_shape)))
        return out

    def extra_repr(self) -> str:
        s = f"in_channels={self.in_channels}, "
        s += f"out_channels={self.out_channels}, "
        s += f"kernel_size={self.kernel_size}, "
        s += f"stride={self.stride}, "
        s += f"padding={self.padding}, "
        s += f"bias={self.bias is not None}"
        return s


# --8<-- [start:conv2d]
@CustomOp.register("conv2d")
class Conv2dLayer(ConvLayerBase):
    """Conv layer with Conv2d."""

    # --8<-- [end:conv2d]

    num_dim = 2

    def _forward_mulmat(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 4
        B, C, H, W = x.shape
        if B == 0:
            return self._forward_conv(x)
        K1, K2 = self.kernel_size
        H, W = H // K1, W // K2
        x = x.unfold(2, K1, K1).unfold(3, K2, K2)
        x = x.permute(0, 2, 3, 1, 4, 5).reshape(-1, self.input_size)
        linear_fn = linear_batch_invariant if self._use_batch_invariant(x) else F.linear
        x = linear_fn(
            x,
            self.weight.view(self.out_channels, self.input_size),
            self.bias,
        )
        x = x.view(B, H, W, self.out_channels).permute(0, 3, 1, 2)
        return x

    def _forward_batch_invariant_conv(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 4
        B, _, H, W = x.shape
        if B == 0:
            return self._forward_conv(x)
        k1, k2 = self.kernel_size
        s1, s2 = self.stride
        p1, p2 = self.padding
        d1, d2 = self.dilation
        h_out = (H + 2 * p1 - d1 * (k1 - 1) - 1) // s1 + 1
        w_out = (W + 2 * p2 - d2 * (k2 - 1) - 1) // s2 + 1
        cols = F.unfold(
            x,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            padding=self.padding,
            stride=self.stride,
        )
        if self.groups == 1:
            cols = cols.transpose(1, 2).reshape(B * h_out * w_out, self.input_size)
            out = linear_batch_invariant(
                cols,
                self.weight.view(self.out_channels, self.input_size),
                self.bias,
            )
            return out.view(B, h_out, w_out, self.out_channels).permute(0, 3, 1, 2)
        return self._forward_grouped_batch_invariant(cols, B, (h_out, w_out))

    def _forward_conv(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 4
        x = F.conv2d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        return x

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        """Expected input shape: (batch_size, in_channels, height, width)."""
        assert x.dim() == 4
        if self.enable_linear:
            return self._forward_mulmat(x)
        if self._use_batch_invariant(x):
            return self._forward_batch_invariant_conv(x)
        return self._forward_conv(x)

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        if self._use_batch_invariant(x):
            if self.enable_linear:
                return self._forward_mulmat(x)
            return self._forward_batch_invariant_conv(x)
        # By default, we use CUDNN's convolution ops with optimization.
        return self._forward_conv(x)


# --8<-- [start:conv3d]
@CustomOp.register("conv3d")
class Conv3dLayer(ConvLayerBase):
    """Conv layer with Conv3d."""

    # --8<-- [end:conv3d]

    num_dim = 3

    def _forward_mulmat(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 5
        B, C, T, H, W = x.shape
        if B == 0:
            return self._forward_conv(x)
        K1, K2, K3 = self.kernel_size
        T, H, W = T // K1, H // K2, W // K3
        x = x.unfold(2, K1, K1).unfold(3, K2, K2).unfold(4, K3, K3)
        x = x.permute(0, 2, 3, 4, 1, 5, 6, 7).reshape(-1, self.input_size)
        linear_fn = linear_batch_invariant if self._use_batch_invariant(x) else F.linear
        x = linear_fn(
            x,
            self.weight.view(self.out_channels, self.input_size),
            self.bias,
        )
        x = x.view(B, T, H, W, self.out_channels).permute(0, 4, 1, 2, 3)
        return x

    def _forward_batch_invariant_conv(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 5
        B = x.shape[0]
        if B == 0:
            return self._forward_conv(x)
        k1, k2, k3 = self.kernel_size
        s1, s2, s3 = self.stride
        p1, p2, p3 = self.padding
        d1, d2, d3 = self.dilation
        if any(self.padding):
            x = F.pad(x, (p3, p3, p2, p2, p1, p1))
        ek1 = (k1 - 1) * d1 + 1
        ek2 = (k2 - 1) * d2 + 1
        ek3 = (k3 - 1) * d3 + 1
        patches = x.unfold(2, ek1, s1)
        if d1 > 1:
            patches = patches[..., ::d1]
        patches = patches.unfold(3, ek2, s2)
        if d2 > 1:
            patches = patches[..., ::d2]
        patches = patches.unfold(4, ek3, s3)
        if d3 > 1:
            patches = patches[..., ::d3]
        t_out, h_out, w_out = patches.shape[2:5]
        if self.groups == 1:
            cols = patches.permute(0, 2, 3, 4, 1, 5, 6, 7).reshape(-1, self.input_size)
            out = linear_batch_invariant(
                cols,
                self.weight.view(self.out_channels, self.input_size),
                self.bias,
            )
            return out.view(B, t_out, h_out, w_out, self.out_channels).permute(
                0, 4, 1, 2, 3
            )
        cols = patches.permute(0, 1, 5, 6, 7, 2, 3, 4).reshape(
            B, self.input_size, t_out * h_out * w_out
        )
        return self._forward_grouped_batch_invariant(cols, B, (t_out, h_out, w_out))

    def _forward_conv(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 5
        x = F.conv3d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        return x

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        """Expected input shape: (batch_size, in_channels, time, height, width)."""
        if self.enable_linear:
            return self._forward_mulmat(x)
        if self._use_batch_invariant(x):
            return self._forward_batch_invariant_conv(x)
        return self._forward_conv(x)

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        # PyTorch disabled CUDNN's Conv3D, which caused a
        # significant performance regression.
        # See: https://github.com/vllm-project/vllm/issues/27406
        # and https://github.com/pytorch/pytorch/issues/166122
        # and https://github.com/huggingface/transformers/pull/45041
        # By default, we use CUDNN's convolution ops with optimization.
        if self.enable_linear:
            return self._forward_mulmat(x)
        if self._use_batch_invariant(x):
            return self._forward_batch_invariant_conv(x)
        return self._forward_conv(x)
