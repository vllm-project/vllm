# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# adapted from
# https://github.com/deepseek-ai/DeepSeek-OCR/blob/main/DeepSeek-OCR-master/DeepSeek-OCR-vllm/deepencoder/sam_vary_sdpa.py

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import math
from collections.abc import Callable, Iterable
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPVisionConfig

from vllm import envs
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.model_executor.layers.conv import Conv2dLayer
from vllm.model_executor.layers.interp_pos_embed import InterpolatedPosEmbed
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.platforms import current_platform
from vllm.triton_utils import LOG2E, tl, triton

from .clip import CLIPEncoder, CLIPVisionEmbeddings
from .utils import AutoWeightsLoader
from .vision import interpolate_cls_abs_pos

LOG2E = tl.constexpr(LOG2E)


@triton.jit
def _deepencoder_rel_pos_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rel_h_ptr,
    rel_w_ptr,
    out_ptr,
    scale,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_rhb,
    stride_rhh,
    stride_rhm,
    stride_rhk,
    stride_rwb,
    stride_rwh,
    stride_rwm,
    stride_rwk,
    stride_ob,
    stride_oh,
    stride_om,
    stride_od,
    num_tokens: tl.constexpr,
    num_heads: tl.constexpr,
    key_width: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    query_block = tl.program_id(0)
    batch_head = tl.program_id(1)
    batch = batch_head // num_heads
    head = batch_head % num_heads

    offs_m = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < num_tokens

    q_offsets = (
        batch * stride_qb
        + head * stride_qh
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptr + q_offsets, mask=mask_m[:, None], other=0.0)

    row_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    row_sum = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)
    qk_scale = scale * LOG2E

    for start_n in range(0, num_tokens, BLOCK_N):
        key_indices = start_n + offs_n
        mask_n = key_indices < num_tokens
        k_offsets = (
            batch * stride_kb
            + head * stride_kh
            + key_indices[None, :] * stride_kn
            + offs_d[:, None] * stride_kd
        )
        k = tl.load(k_ptr + k_offsets, mask=mask_n[None, :], other=0.0)
        scores = tl.dot(q, k) * qk_scale

        key_h = key_indices // key_width
        key_w = key_indices % key_width
        rel_h_offsets = (
            batch * stride_rhb
            + head * stride_rhh
            + offs_m[:, None] * stride_rhm
            + key_h[None, :] * stride_rhk
        )
        rel_w_offsets = (
            batch * stride_rwb
            + head * stride_rwh
            + offs_m[:, None] * stride_rwm
            + key_w[None, :] * stride_rwk
        )
        score_mask = mask_m[:, None] & mask_n[None, :]
        rel_h = tl.load(rel_h_ptr + rel_h_offsets, mask=score_mask, other=0.0)
        rel_w = tl.load(rel_w_ptr + rel_w_offsets, mask=score_mask, other=0.0)
        scores += (rel_h + rel_w) * LOG2E
        scores = tl.where(score_mask, scores, -float("inf"))

        next_max = tl.maximum(row_max, tl.max(scores, axis=1))
        probabilities = tl.math.exp2(scores - next_max[:, None])
        alpha = tl.math.exp2(row_max - next_max)
        next_sum = row_sum * alpha + tl.sum(probabilities, axis=1)
        accumulator *= alpha[:, None]

        v_offsets = (
            batch * stride_vb
            + head * stride_vh
            + key_indices[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )
        value = tl.load(v_ptr + v_offsets, mask=mask_n[:, None], other=0.0)
        accumulator = tl.dot(probabilities.to(value.dtype), value, accumulator)
        row_max = next_max
        row_sum = next_sum

    output = accumulator / row_sum[:, None]
    out_offsets = (
        batch * stride_ob
        + head * stride_oh
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )
    tl.store(out_ptr + out_offsets, output, mask=mask_m[:, None])


def deepencoder_rel_pos_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_h: torch.Tensor,
    rel_w: torch.Tensor,
    width: int,
    scale: float,
) -> torch.Tensor:
    """Run DeepEncoder global attention with fused relative-position bias."""
    batch, heads, num_tokens, head_dim = q.shape

    output = torch.empty_like(q)
    block_m = 64
    block_n = 64
    grid = (triton.cdiv(num_tokens, block_m), batch * heads)
    _deepencoder_rel_pos_attention_kernel[grid](
        q,
        k,
        v,
        rel_h,
        rel_w,
        output,
        scale,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *rel_h.stride(),
        *rel_w.stride(),
        *output.stride(),
        num_tokens=num_tokens,
        num_heads=heads,
        key_width=width,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=head_dim,
        num_warps=4,
        num_stages=2,
    )
    return output


class MLPBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        mlp_dim: int,
        act: type[nn.Module] = nn.GELU,
    ) -> None:
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim)
        self.act = act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(self.act(self.lin1(x)))


# From https://github.com/facebookresearch/detectron2/blob/main/detectron2/layers/batch_norm.py
# Itself from https://github.com/facebookresearch/ConvNeXt/blob/d1fa8f6fef0a165b27399986cc2bdacc92777e40/models/convnext.py#L119
class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


@triton.jit
def _pack_conv2d_windows_kernel(
    x_ptr,
    rows_ptr,
    stride_b,
    stride_c,
    stride_h,
    stride_w,
    INPUT_H: tl.constexpr,
    INPUT_W: tl.constexpr,
    OUTPUT_H: tl.constexpr,
    OUTPUT_W: tl.constexpr,
    KERNEL_H: tl.constexpr,
    KERNEL_W: tl.constexpr,
    STRIDE_H: tl.constexpr,
    STRIDE_W: tl.constexpr,
    PAD_H: tl.constexpr,
    PAD_W: tl.constexpr,
    ROW_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Pack zero-padded windows into contiguous rows for a SAM convolution."""
    batch = tl.program_id(1).to(tl.int64)
    offset = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    image_size: tl.constexpr = OUTPUT_H * OUTPUT_W * ROW_SIZE
    position = offset // ROW_SIZE
    element = offset % ROW_SIZE
    channel = element // (KERNEL_H * KERNEL_W)
    h = position // OUTPUT_W * STRIDE_H + element // KERNEL_W % KERNEL_H - PAD_H
    w = position % OUTPUT_W * STRIDE_W + element % KERNEL_W - PAD_W
    valid = offset < image_size
    value = tl.load(
        x_ptr + batch * stride_b + channel * stride_c + h * stride_h + w * stride_w,
        mask=valid & (h >= 0) & (h < INPUT_H) & (w >= 0) & (w < INPUT_W),
        other=0,
    )
    tl.store(rows_ptr + batch * image_size + offset, value, mask=valid)


def pack_conv2d_windows_kernel(
    x: torch.Tensor,
    kernel_size: tuple[int, ...],
    stride: tuple[int, ...],
    padding: tuple[int, ...],
) -> torch.Tensor:
    batch, channels, input_h, input_w = x.shape
    kernel_h, kernel_w = kernel_size
    stride_h, stride_w = stride
    pad_h, pad_w = padding
    height = (input_h + 2 * pad_h - kernel_h) // stride_h + 1
    width = (input_w + 2 * pad_w - kernel_w) // stride_w + 1
    if height <= 0 or width <= 0:
        raise ValueError(
            "DeepEncoder convolution output dimensions must be positive, "
            f"got ({height}, {width}) for input ({input_h}, {input_w}) "
            f"and kernel {kernel_size}"
        )
    row_size = channels * kernel_h * kernel_w
    rows = x.new_empty((batch * height * width, row_size))

    block_size = 512
    grid = (triton.cdiv(height * width * row_size, block_size), batch)
    _pack_conv2d_windows_kernel[grid](
        x,
        rows,
        *x.stride(),
        input_h,
        input_w,
        height,
        width,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        row_size,
        block_size,
        num_warps=4,
    )
    return rows


class DeepEncoderConv2d(Conv2dLayer):
    """Implement an ungrouped, undilated SAM convolution with GEMM."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.is_pointwise = self.kernel_size == self.stride == (
            1,
            1,
        ) and self.padding == (0, 0)

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_gemm_native(x)

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_pointwise:
            return self._forward_gemm_native(x)
        return self._forward_gemm_triton(x)

    def forward_xpu(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_cuda(x)

    def _forward_gemm_native(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_pointwise:
            rows = x.permute(0, 2, 3, 1).reshape(-1, self.input_size).contiguous()
        else:
            pad_h, pad_w = self.padding
            kernel_h, kernel_w = self.kernel_size
            stride_h, stride_w = self.stride
            _, _, input_h, input_w = x.shape
            height = (input_h + 2 * pad_h - kernel_h) // stride_h + 1
            width = (input_w + 2 * pad_w - kernel_w) // stride_w + 1
            if height <= 0 or width <= 0:
                raise ValueError(
                    "DeepEncoder convolution output dimensions must be positive, "
                    f"got ({height}, {width}) for input ({input_h}, {input_w}) "
                    f"and kernel {self.kernel_size}"
                )
            padded = F.pad(x, (pad_w, pad_w, pad_h, pad_h))
            patches = padded.unfold(2, kernel_h, stride_h).unfold(3, kernel_w, stride_w)
            rows = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, self.input_size)
        return self._gemm(x, rows)

    def _forward_gemm_triton(self, x: torch.Tensor) -> torch.Tensor:
        rows = pack_conv2d_windows_kernel(
            x, self.kernel_size, self.stride, self.padding
        )
        return self._gemm(x, rows)

    def _gemm(self, x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        pad_h, pad_w = self.padding
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride
        batch, _, input_h, input_w = x.shape
        height = (input_h + 2 * pad_h - kernel_h) // stride_h + 1
        width = (input_w + 2 * pad_w - kernel_w) // stride_w + 1

        linear = linear_batch_invariant if envs.VLLM_BATCH_INVARIANT else F.linear
        output = linear(rows, self.weight.flatten(1), self.bias)
        return (
            output.view(batch, height, width, self.out_channels)
            .permute(0, 3, 1, 2)
            .contiguous()
        )


# This class and its supporting functions below lightly adapted from the ViTDet backbone available at: https://github.com/facebookresearch/detectron2/blob/main/detectron2/modeling/backbone/vit.py # noqa
class ImageEncoderViT(nn.Module):
    def __init__(
        self,
        img_size: int = 1024,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        out_chans: int = 256,
        qkv_bias: bool = True,
        norm_layer: Callable[[int], nn.Module] = nn.LayerNorm,
        act_layer: type[nn.Module] = nn.GELU,
        use_abs_pos: bool = True,
        use_rel_pos: bool = False,
        rel_pos_zero_init: bool = True,
        window_size: int = 0,
        global_attn_indexes: tuple[int, ...] = (),
        last_conv_output: int = 1024,
    ) -> None:
        """Args:
        img_size (int): Input image size.
        patch_size (int): Patch size.
        in_chans (int): Number of input image channels.
        embed_dim (int): Patch embedding dimension.
        depth (int): Depth of ViT.
        num_heads (int): Number of attention heads in each ViT block.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool): If True, add a learnable bias to query, key, value.
        norm_layer (nn.Module): Normalization layer.
        act_layer (nn.Module): Activation layer.
        use_abs_pos (bool): If True, use absolute positional embeddings.
        use_rel_pos (bool): If True, add relative positional embeddings to the attention map.
        rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
        window_size (int): Window size for window attention blocks.
        global_attn_indexes (list): Indexes for blocks using global attention.

        """  # noqa: E501
        super().__init__()

        self.patch_embed = PatchEmbed(
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
            in_chans=in_chans,
            embed_dim=embed_dim,
        )

        self.pos_embed: nn.Parameter | None = None
        self._abs_pos_embed: InterpolatedPosEmbed | None = None
        if use_abs_pos:
            # Initialize absolute positional embedding with pretrain image size.
            self.pos_embed = nn.Parameter(
                torch.zeros(
                    1, img_size // patch_size, img_size // patch_size, embed_dim
                )
            )
            self._abs_pos_embed = InterpolatedPosEmbed()

        self.blocks = nn.ModuleList()
        for i in range(depth):
            block = Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                norm_layer=norm_layer,
                act_layer=act_layer,
                use_rel_pos=use_rel_pos,
                rel_pos_zero_init=rel_pos_zero_init,
                window_size=window_size if i not in global_attn_indexes else 0,
                input_size=(img_size // patch_size, img_size // patch_size),
            )
            self.blocks.append(block)

        self.neck = nn.Sequential(
            DeepEncoderConv2d(
                embed_dim,
                out_chans,
                kernel_size=1,
                bias=False,
            ),
            LayerNorm2d(out_chans),
            DeepEncoderConv2d(
                out_chans,
                out_chans,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            LayerNorm2d(out_chans),
        )

        self.net_2 = DeepEncoderConv2d(
            256, 512, kernel_size=3, stride=2, padding=1, bias=False
        )
        self.net_3 = DeepEncoderConv2d(
            512, last_conv_output, kernel_size=3, stride=2, padding=1, bias=False
        )

    @staticmethod
    def _interpolate_abs_pos(abs_pos: torch.Tensor, tgt_size: int) -> torch.Tensor:
        if tgt_size <= 0:
            raise ValueError(
                f"_interpolate_abs_pos requires positive tgt_size, got {tgt_size}"
            )
        dtype = abs_pos.dtype
        old_pos_embed = abs_pos.permute(0, 3, 1, 2).to(torch.float32)
        new_pos_embed = F.interpolate(
            old_pos_embed,
            size=(tgt_size, tgt_size),
            mode="bicubic",
            antialias=True,
            align_corners=False,
        ).to(dtype)
        return new_pos_embed.permute(0, 2, 3, 1)

    def get_abs_pos(self, abs_pos: torch.Tensor, tgt_size: int) -> torch.Tensor:
        if tgt_size <= 0:
            raise ValueError(f"get_abs_pos requires positive tgt_size, got {tgt_size}")
        if abs_pos is self.pos_embed and self._abs_pos_embed is not None:
            return self._abs_pos_embed(abs_pos, tgt_size)
        if abs_pos.size(1) == tgt_size:
            return abs_pos
        return self._interpolate_abs_pos(abs_pos, tgt_size)

    def process_weights_after_loading(self) -> None:
        if self.pos_embed is not None and self._abs_pos_embed is not None:
            self._abs_pos_embed.refresh(self.pos_embed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        if self.pos_embed is not None:
            x = x + self.get_abs_pos(self.pos_embed, x.size(1))

        for blk in self.blocks:
            x = blk(x)

        neck_output = self.neck(x.permute(0, 3, 1, 2))
        return self.net_3(self.net_2(neck_output))


class Block(nn.Module):
    """Transformer blocks with support of window attention and residual propagation
    blocks"""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        norm_layer: Callable[[int], nn.Module] = nn.LayerNorm,
        act_layer: type[nn.Module] = nn.GELU,
        use_rel_pos: bool = False,
        rel_pos_zero_init: bool = True,
        window_size: int = 0,
        input_size: tuple[int, int] | None = None,
    ) -> None:
        """Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads in each ViT block.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool): If True, add a learnable bias to query, key, value.
        norm_layer (nn.Module): Normalization layer.
        act_layer (nn.Module): Activation layer.
        use_rel_pos (bool): If True, add relative positional embeddings to the attention map.
        rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
        window_size (int): Window size for window attention blocks. If it equals 0, then
            use global attention.
        input_size (tuple(int, int) or None): Input resolution for calculating the relative
            positional parameter size.

        """  # noqa: E501
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = RelPosAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            use_rel_pos=use_rel_pos,
            use_triton_attention=window_size == 0,
            rel_pos_zero_init=rel_pos_zero_init,
            input_size=input_size if window_size == 0 else (window_size, window_size),
        )

        self.norm2 = norm_layer(dim)
        self.mlp = MLPBlock(
            embedding_dim=dim, mlp_dim=int(dim * mlp_ratio), act=act_layer
        )

        self.window_size = window_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        # Window partition
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)

        x = self.attn(x)
        # Reverse window partition
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))

        x = shortcut + x
        x = x + self.mlp(self.norm2(x))

        return x


# --8<-- [start:rel_pos_attention]
@PluggableLayer.register("rel_pos_attention")
class RelPosAttention(PluggableLayer):
    """Multi-head Attention block with relative position embeddings."""

    # --8<-- [end:rel_pos_attention]

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        use_rel_pos: bool = False,
        use_triton_attention: bool = False,
        rel_pos_zero_init: bool = True,
        input_size: tuple[int, int] | None = None,
    ) -> None:
        """Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        qkv_bias (bool):  If True, add a learnable bias to query, key, value.
        use_triton_attention (bool): If True, fuse relative position bias in
            a Triton attention kernel on CUDA-alike platforms.
        rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
        input_size (tuple(int, int) or None): Input resolution for calculating the relative
            positional parameter size.

        """  # noqa: E501
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        self.use_rel_pos = use_rel_pos
        self.use_triton_attention = use_triton_attention
        if self.use_rel_pos:
            assert input_size is not None, (
                "Input size must be provided if using relative positional encoding."
            )
            # initialize relative positional embeddings
            self.rel_pos_h = nn.Parameter(torch.zeros(2 * input_size[0] - 1, head_dim))
            self.rel_pos_w = nn.Parameter(torch.zeros(2 * input_size[1] - 1, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, _ = x.shape
        # qkv with shape (3, B, nHead, H * W, C)
        qkv = (
            self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        )
        # q, k, v with shape (B * nHead, H * W, C)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)

        rel_h, rel_w = None, None
        if self.use_rel_pos:
            rel_h, rel_w = add_decomposed_rel_pos(
                q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W)
            )

        q = q.view(B, self.num_heads, H * W, -1)
        k = k.view(B, self.num_heads, H * W, -1)
        v = v.view(B, self.num_heads, H * W, -1)

        if self.use_rel_pos:
            assert rel_h is not None and rel_w is not None
            rel_h = rel_h.view(
                B, self.num_heads, rel_h.size(1), rel_h.size(2), rel_h.size(3)
            )
            rel_w = rel_w.view(
                B, self.num_heads, rel_w.size(1), rel_w.size(2), rel_w.size(3)
            )
            use_triton = self.use_triton_attention and current_platform.is_cuda_alike()
            if use_triton:
                x = deepencoder_rel_pos_attention(
                    q,
                    k,
                    v,
                    rel_h.squeeze(-1),
                    rel_w.squeeze(-2),
                    W,
                    self.scale,
                )
            else:
                attn_bias = (rel_h + rel_w).view(
                    B,
                    self.num_heads,
                    rel_h.size(2),
                    rel_h.size(3) * rel_w.size(4),
                )
                x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        else:
            x = F.scaled_dot_product_attention(q, k, v)

        x = (
            x.view(B, self.num_heads, H, W, -1)
            .permute(0, 2, 3, 1, 4)
            .reshape(B, H, W, -1)
        )

        x = self.proj(x)

        return x


def window_partition(
    x: torch.Tensor, window_size: int
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Partition into non-overlapping windows with padding if needed.

    Args:
        x (tensor): input tokens with [B, H, W, C].
        window_size (int): window size.

    Returns:
        windows: windows after partition with [B * num_windows, window_size, window_size, C].
        (Hp, Wp): padded height and width before partition

    """  # noqa: E501
    B, H, W, C = x.shape

    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w

    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = (
        x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    )
    return windows, (Hp, Wp)


def window_unpartition(
    windows: torch.Tensor,
    window_size: int,
    pad_hw: tuple[int, int],
    hw: tuple[int, int],
) -> torch.Tensor:
    """Window unpartition into original sequences and removing padding.

    Args:
        windows (tensor): input tokens with [B * num_windows, window_size, window_size, C].
        window_size (int): window size.
        pad_hw (Tuple): padded height and width (Hp, Wp).
        hw (Tuple): original height and width (H, W) before padding.

    Returns:
        x: unpartitioned sequences with [B, H, W, C].

    """  # noqa: E501
    Hp, Wp = pad_hw
    H, W = hw
    if window_size <= 0 or H <= 0 or W <= 0 or Hp < window_size or Wp < window_size:
        raise ValueError(
            "window_unpartition requires positive spatial dimensions >= window_size, "
            f"got hw={hw}, pad_hw={pad_hw}, window_size={window_size}"
        )
    windows_per_item = (Hp // window_size) * (Wp // window_size)
    B = windows.shape[0] // windows_per_item
    x = windows.view(
        B, Hp // window_size, Wp // window_size, window_size, window_size, -1
    )
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)

    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


def get_rel_pos(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    """Get relative positional embeddings according to the relative positions of
        query and key sizes.

    Args:
        q_size (int): size of query q.
        k_size (int): size of key k.
        rel_pos (Tensor): relative position embeddings (L, C).

    Returns:
        Extracted positional embeddings according to relative positions.

    """
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    # Interpolate rel pos if needed.
    if rel_pos.shape[0] != max_rel_dist:
        # Interpolate rel pos.
        dtype = rel_pos.dtype
        rel_pos = rel_pos.to(torch.float32)
        rel_pos_resized = F.interpolate(
            rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode="linear",
        ).to(dtype)
        rel_pos_resized = rel_pos_resized.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos

    # Scale the coords with short length if shapes for q and k are different.
    q_coords = torch.arange(q_size, device=rel_pos.device)[:, None] * max(
        k_size / q_size, 1.0
    )
    k_coords = torch.arange(k_size, device=rel_pos.device)[None, :] * max(
        q_size / k_size, 1.0
    )
    relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)

    return rel_pos_resized[relative_coords.long()]


def add_decomposed_rel_pos(
    q: torch.Tensor,
    rel_pos_h: torch.Tensor,
    rel_pos_w: torch.Tensor,
    q_size: tuple[int, int],
    k_size: tuple[int, int],
) -> torch.Tensor:
    """Calculate decomposed Relative Positional Embeddings from MViTv2.
    https://github.com/facebookresearch/mvit/blob/19786631e330df9f3622e5402b4a419a263a2c80/mvit/models/attention.py
    Args:
        q (Tensor): query q in the attention layer with shape (B, q_h * q_w, C).
        rel_pos_h (Tensor): relative position embeddings (Lh, C) for height axis.
        rel_pos_w (Tensor): relative position embeddings (Lw, C) for width axis.
        q_size (Tuple): spatial sequence size of query q with (q_h, q_w).
        k_size (Tuple): spatial sequence size of key k with (k_h, k_w).

    Returns:
        attn (Tensor): attention map with added relative positional embeddings.

    """  # noqa: E501
    q_h, q_w = q_size
    k_h, k_w = k_size
    Rh = get_rel_pos(q_h, k_h, rel_pos_h)
    Rw = get_rel_pos(q_w, k_w, rel_pos_w)

    B, _, dim = q.shape
    r_q = q.reshape(B, q_h, q_w, dim)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)
    rel_h = rel_h.unsqueeze(-1)
    rel_w = rel_w.unsqueeze(-2)
    rel_h = rel_h.reshape(B, q_h * q_w, k_h, 1)
    rel_w = rel_w.reshape(B, q_h * q_w, 1, k_w)

    return rel_h, rel_w


class PatchEmbed(nn.Module):
    """Image to Patch Embedding."""

    def __init__(
        self,
        kernel_size: tuple[int, int] = (16, 16),
        stride: tuple[int, int] = (16, 16),
        padding: tuple[int, int] = (0, 0),
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        """Args:
        kernel_size (Tuple): kernel size of the projection layer.
        stride (Tuple): stride of the projection layer.
        padding (Tuple): padding size of the projection layer.
        in_chans (int): Number of input image channels.
        embed_dim (int): Patch embedding dimension.

        """
        super().__init__()

        self.proj = DeepEncoderConv2d(
            in_chans, embed_dim, kernel_size=kernel_size, stride=stride, padding=padding
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        # B C H W -> B H W C
        x = x.permute(0, 2, 3, 1)
        return x


# TODO(Isotr0py): use vision_config to build sam model
def build_sam_vit_b():
    return _build_sam(
        encoder_embed_dim=768,
        encoder_depth=12,
        encoder_num_heads=12,
        encoder_global_attn_indexes=[2, 5, 8, 11],
    )


def _build_sam(
    encoder_embed_dim,
    encoder_depth,
    encoder_num_heads,
    encoder_global_attn_indexes,
):
    prompt_embed_dim = 256
    image_size = 1024
    vit_patch_size = 16
    image_encoder = ImageEncoderViT(
        depth=encoder_depth,
        embed_dim=encoder_embed_dim,
        img_size=image_size,
        mlp_ratio=4,
        norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
        num_heads=encoder_num_heads,
        patch_size=vit_patch_size,
        qkv_bias=True,
        use_rel_pos=True,
        global_attn_indexes=encoder_global_attn_indexes,
        window_size=14,
        out_chans=prompt_embed_dim,
    )
    return image_encoder


class DeepCLIPVisionEmbeddings(CLIPVisionEmbeddings):
    def __init__(self, config: CLIPVisionConfig) -> None:
        super().__init__(config)
        self._abs_pos_embed = InterpolatedPosEmbed(num_prefix_tokens=1)

    def get_abs_pos(self, abs_pos: torch.Tensor, tgt_size: int) -> torch.Tensor:
        # abs_pos: L, C
        # tgt_size: M
        # return: M, C
        src_size = int(math.sqrt(abs_pos.squeeze(0).shape[0] - 1))
        tgt_grid = int(math.sqrt(tgt_size))
        if src_size != tgt_grid:
            return interpolate_cls_abs_pos(abs_pos, tgt_grid)
        return abs_pos

    def _get_pos_embed(self, tgt_size: int) -> torch.Tensor:
        return self._abs_pos_embed(
            self.position_embedding.weight, int(math.sqrt(tgt_size))
        )

    def process_weights_after_loading(self) -> None:
        self._abs_pos_embed.refresh(self.position_embedding.weight)

    def forward(
        self, pixel_values: torch.Tensor, patch_embeds: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch_size = pixel_values.shape[0]
        if patch_embeds is None:
            patch_embeds = self.patch_embedding(pixel_values)
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)

        class_embeds = self.class_embedding.expand(batch_size, 1, -1)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)
        embeddings = embeddings + self._get_pos_embed(embeddings.size(1))
        return embeddings


class DeepCLIPVisionTransformer(nn.Module):
    def __init__(
        self,
        config: CLIPVisionConfig,
        quant_config: QuantizationConfig | None = None,
        *,
        num_hidden_layers_override: int | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        self.config = config
        embed_dim = config.hidden_size

        self.embeddings = DeepCLIPVisionEmbeddings(config)

        # NOTE: This typo of "layrnorm" is not fixed on purpose to match
        # the original transformers code and name of the model weights.
        self.pre_layrnorm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)

        self.transformer = CLIPEncoder(
            config=config,
            quant_config=quant_config,
            num_hidden_layers_override=num_hidden_layers_override,
            prefix=f"{prefix}.encoder",
            attn_cls=MMEncoderAttention,
        )

        num_hidden_layers = config.num_hidden_layers
        if len(self.transformer.layers) > config.num_hidden_layers:
            raise ValueError(
                f"The original encoder only has {num_hidden_layers} "
                f"layers, but you requested {len(self.transformer.layers)} layers."
            )

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(
        self,
        pixel_values: torch.Tensor,
        patch_embeds: torch.Tensor | None = None,
        *,
        select_layers: list[int] | None = None,
    ) -> torch.Tensor:
        hidden_states = self.embeddings(pixel_values, patch_embeds)
        hidden_states = self.pre_layrnorm(hidden_states)

        # Produces either the last layer output or all of the hidden states,
        # depending on if we have select_layers or not
        encoder_outputs = self.transformer(
            inputs_embeds=hidden_states,
            return_all_hidden_states=select_layers is not None,
        )
        return encoder_outputs

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)
