# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# adapted from https://github.com/NVlabs/RADIO and
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/radio/modeling_radio.py
# --------------------------------------------------------
# RADIO
# Copyright (c) 2023-2026, NVIDIA CORPORATION.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# --------------------------------------------------------
"""RADIO vision encoder, matching the `RadioModel` in the Transformers library.

The module tree mirrors the Transformers `RadioModel` (`embeddings` and an
`encoder.layer` stack of `norm1`/`attention`/`layer_scale1`/`norm2`/
`mlp`/`layer_scale2` blocks). The vLLM-specific deviations are the fused
`attention.qkv` (a `QKVParallelLinear`
for TP/quantization, vs the split `query`/`key`/`value` in HF) and running
input normalization in the processor instead of an `input_conditioner` module;
the attention backend and MLP reuse vLLM's `MMEncoderAttention` and
`InternMLP`. `load_weights` maps
both native Transformers and legacy remote-code checkpoint keys onto this tree
via `hf_to_vllm_mapper`.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import accumulate, repeat
from typing import Any, TypeAlias

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers import PreTrainedConfig, RadioConfig

from vllm.compilation.decorators import (
    should_torch_compile_mm_encoder,
    support_torch_compile,
)
from vllm.distributed import (
    divide,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models.intern_vit import InternMLP
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.model_executor.models.vision import is_vit_use_data_parallel
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.torch_utils import async_tensor_h2d

logger = init_logger(__name__)

input_dim_t: TypeAlias = int | tuple[int, int]
norm_t: TypeAlias = tuple[float, float, float] | torch.Tensor


def _ntuple(n):
    def parse(x):
        if isinstance(x, Iterable) and not isinstance(x, str):
            return tuple(x)
        return tuple(repeat(x, n))

    return parse


to_1tuple = _ntuple(1)
to_2tuple = _ntuple(2)
to_3tuple = _ntuple(3)
to_4tuple = _ntuple(4)
to_ntuple = _ntuple


def calc_seq_len(size: tuple[int, int], patch_size: int) -> int:
    h, w = size
    return (h // patch_size) * (w // patch_size)


def calc_seq_lens(sizes: list[tuple[int, int]], patch_size: int) -> list[int]:
    return [calc_seq_len(size, patch_size) for size in sizes]


# (hidden_size, num_hidden_layers, num_attention_heads, intermediate_size)
VIT_TIMM_DIM_BY_NAME: dict[str, tuple[int, int, int, int]] = {
    "vit_small_patch16_224": (384, 12, 6, 1536),
    "vit_base_patch16_224": (768, 12, 12, 3072),
    "vit_large_patch16_224": (1024, 24, 16, 4096),
    "vit_huge_patch16_224": (1280, 32, 16, 5120),
    "vit_so400m_patch16_224": (1152, 27, 16, 4304),
}


def radio_config_from_args(
    args: dict[str, Any],
    *,
    image_size: int = 224,
    patch_size: int = 16,
    norm_mean: list[float] | None = None,
    norm_std: list[float] | None = None,
    video_temporal_patch_size: int = 1,
) -> RadioConfig:
    """Build a `RadioConfig` from the timm-style `args` of remote-code checkpoints."""
    model_name = args.get("model")
    if model_name not in VIT_TIMM_DIM_BY_NAME:
        raise ValueError(f"Unsupported vit model type: {model_name}")
    hidden_size, num_layers, num_heads, intermediate_size = VIT_TIMM_DIM_BY_NAME[
        model_name
    ]
    teachers = args.get("teachers") or []
    num_cls_tokens = (
        len({t["name"] for t in teachers}) if args.get("cls_token_per_teacher") else 1
    )
    num_registers = args.get("cpe_num_registers") or 0
    if not num_registers and (multiple := args.get("register_multiple")):
        num_registers = multiple - num_cls_tokens % multiple
    summary_idxs = (
        [i for i, t in enumerate(teachers) if t.get("use_summary", True)]
        if teachers
        else list(range(num_cls_tokens))
    )
    cpe_max_size = args.get("cpe_max_size", 2048)
    norm_kwargs = {
        k: v for k, v in (("norm_mean", norm_mean), ("norm_std", norm_std)) if v
    }
    return RadioConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        intermediate_size=intermediate_size,
        image_size=image_size,
        patch_size=patch_size,
        max_img_size=round(cpe_max_size / patch_size) * patch_size,
        num_cls_tokens=num_cls_tokens,
        num_registers=num_registers,
        summary_idxs=summary_idxs,
        video_temporal_patch_size=(
            video_temporal_patch_size if video_temporal_patch_size > 1 else None
        ),
        **norm_kwargs,
    )


class RadioPatchEmbeddings(nn.Module):
    """Cropped Position Embedding (CPE) patch generator, matching Transformers'
    `RadioPatchEmbeddings`, with additional support for dynamic multi-resolution
    packing and video temporal compression.
    """

    def __init__(self, config: PreTrainedConfig, image_size: input_dim_t | None = None):
        super().__init__()
        patch_size = config.patch_size
        embed_dim = config.hidden_size
        num_channels = config.num_channels

        max_input_dims = to_2tuple(config.max_img_size)
        max_input_dims = tuple(
            int(math.ceil(d / patch_size) * patch_size) for d in max_input_dims
        )
        input_dims = to_2tuple(image_size or config.image_size)

        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_cls_tokens = config.num_cls_tokens
        self.num_registers = config.num_registers
        self.temporal_patch_size = config.video_temporal_patch_size or 1

        self.cpe_mode = max_input_dims != input_dims
        self.num_rows = max_input_dims[0] // patch_size
        self.num_cols = max_input_dims[1] // patch_size
        self.input_dims = tuple(d // patch_size for d in input_dims)
        self.num_patches = self.num_rows * self.num_cols

        self.im_to_patches = Im2Patches(patch_size)
        self.patch_projection = ViTPatchLinear(
            patch_size, embed_dim, num_channels=num_channels, bias=False
        )

        if self.temporal_patch_size > 1:
            self.video_patch_projection = ViTPatchLinear(
                patch_size,
                embed_dim,
                num_channels=num_channels,
                bias=False,
                temporal_patch_size=self.temporal_patch_size,
            )

        scale = embed_dim**-0.5
        self.position_embedding = nn.Parameter(
            torch.randn(1, self.num_patches, embed_dim) * scale
        )
        self.cls_register_token = nn.Parameter(
            torch.randn(self.num_cls_tokens + self.num_registers, embed_dim) * scale
        )
        self.patch_normalizer = nn.Identity()

    @property
    def num_skip(self) -> int:
        return self.num_cls_tokens + self.num_registers

    def forward(
        self, x: torch.Tensor, imgs_sizes: list[tuple[int, int]] | None = None
    ) -> torch.Tensor:
        if imgs_sizes is not None:
            # Dynamic multi-resolution: ``x`` is already patchified and packed
            # to [B, total_patches, C*P*P].
            patches = self.patch_projection(x)
            patches = self._apply_pos_enc_dynamic(patches, imgs_sizes=imgs_sizes)
            patches = self._cls_token_dynamic(patches, imgs_sizes=imgs_sizes)
        else:
            patches = self.patch_projection(self.im_to_patches(x))
            patches = self._apply_pos_enc(patches, input_size=x.shape[2:])
            patches = self._prepend_cls_token(patches)
        return self.patch_normalizer(patches)

    def forward_video(self, x: torch.Tensor) -> torch.Tensor:
        """Process video frames with temporal compression.

        Groups T consecutive frames into tubelets before embedding.

        Args:
            x: [num_frames, 3, H, W] tensor of video frames

        Returns:
            Embedded patches with temporal compression applied.

        """
        assert self.temporal_patch_size > 1
        T = self.temporal_patch_size
        input_size = x.shape[2:]

        patches = self.im_to_patches(x)  # [N, num_patches, 3*P*P]
        num_frames, num_spatial, feat_dim = patches.shape

        # Pad to a multiple of T by repeating the last frame so that
        # all tubelets have exactly T frames.
        num_pad_frames = (-num_frames) % T
        if num_pad_frames > 0:
            last_frame_dup = patches[-1:].expand(num_pad_frames, -1, -1)
            patches = torch.cat([patches, last_frame_dup], dim=0)

        # Group T frames per tubelet: for each spatial position, concatenate
        #   features across T consecutive frames; order follows Megatron training
        num_frames_padded = patches.shape[0]
        num_tublets = num_frames_padded // T
        patches = rearrange(
            patches,
            "(tubelets frames) spatial feat -> tubelets spatial (frames feat)",
            tubelets=num_tublets,
            frames=T,
            spatial=num_spatial,
            feat=feat_dim,
        )

        patches = self.video_patch_projection(patches)
        patches = self._apply_pos_enc(patches, input_size=input_size)
        patches = self._prepend_cls_token(patches)
        return self.patch_normalizer(patches)

    def _prepend_cls_token(self, x: torch.Tensor) -> torch.Tensor:
        token = self.cls_register_token.unsqueeze(0).expand(x.shape[0], -1, -1)
        return torch.cat([token, x], dim=1)

    def _cls_token_dynamic(
        self, patches: torch.Tensor, imgs_sizes: list[tuple[int, int]]
    ) -> torch.Tensor:
        out = []
        current_length = 0
        for seq_len in calc_seq_lens(imgs_sizes, self.patch_size):
            class_token = self.cls_register_token.unsqueeze(0).expand(
                patches.shape[0], -1, -1
            )
            out.append(class_token)
            out.append(patches[:, current_length : current_length + seq_len, :])
            current_length += seq_len
        return torch.cat(out, dim=1)

    def _apply_pos_enc(
        self,
        patches: torch.Tensor,
        input_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        pos_enc = self._get_pos_enc(patches.shape[0], input_size=input_size)
        return patches + pos_enc

    def _apply_pos_enc_dynamic(
        self, patches: torch.Tensor, imgs_sizes: list[tuple[int, int]]
    ) -> torch.Tensor:
        current_length = 0
        for size in imgs_sizes:
            seq_length = calc_seq_len(size, self.patch_size)
            img_patches = patches[:, current_length : current_length + seq_length, :]
            pos_enc = self._get_pos_enc(patches.shape[0], input_size=size)
            img_patches_with_pos = img_patches + pos_enc
            patches = torch.cat(
                [
                    patches[:, :current_length, :],
                    img_patches_with_pos,
                    patches[:, current_length + seq_length :, :],
                ],
                dim=1,
            )
            current_length += seq_length
        return patches

    def _get_pos_enc(
        self,
        batch_size: int,
        input_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        if input_size is None:
            input_dims = self.input_dims
        else:
            input_dims = tuple(d // self.patch_size for d in input_size)
        return self._get_pos_embeddings(batch_size, input_dims)

    def _get_pos_embeddings(self, batch_size: int, input_dims: tuple[int, int]):
        if (self.num_rows, self.num_cols) == input_dims:
            return self.position_embedding

        pos_embed = self.position_embedding.reshape(
            1, self.num_rows, self.num_cols, -1
        ).permute(0, 3, 1, 2)

        def window_select(pos_embed):
            if input_dims[0] < pos_embed.shape[-2]:
                pos_embed = pos_embed[..., : input_dims[0], :]
            if input_dims[1] < pos_embed.shape[-1]:
                pos_embed = pos_embed[..., :, : input_dims[1]]
            return pos_embed

        if self.cpe_mode:
            max_dim = max(input_dims)
            pos_embed = F.interpolate(
                pos_embed.float(),
                size=(max_dim, max_dim),
                align_corners=False,
                mode="bilinear",
            ).to(pos_embed.dtype)

            pos_embed = window_select(pos_embed)
        else:
            pos_embed = window_select(pos_embed)

        if pos_embed.shape[-2:] != input_dims:
            pos_embed = F.interpolate(
                pos_embed.float(), size=input_dims, align_corners=False, mode="bilinear"
            ).to(pos_embed.dtype)

        pos_embed = pos_embed.flatten(2).permute(0, 2, 1)

        return pos_embed


class Im2Patches(nn.Module):
    def __init__(self, patch_size: int):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.patch_size == 1:
            patches = x.flatten(2)
            patches = patches.permute(0, 2, 1)
            return patches

        py = x.shape[-2] // self.patch_size
        px = x.shape[-1] // self.patch_size
        patches = rearrange(
            x,
            "b c (py yy) (px xx) -> b (py px) (c yy xx)",
            py=py,
            yy=self.patch_size,
            px=px,
            xx=self.patch_size,
        )
        return patches


class ViTPatchLinear(nn.Linear):
    def __init__(
        self,
        patch_size: int,
        embed_dim: int,
        num_channels: int = 3,
        bias: bool = False,
        temporal_patch_size: int = 1,
        **factory,
    ):
        super().__init__(
            num_channels * temporal_patch_size * (patch_size**2),
            embed_dim,
            bias=bias,
            **factory,
        )
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size


@dataclass(frozen=True, kw_only=True, slots=True)
class MaskMetadata:
    cu_seqlens: torch.Tensor
    max_seqlen: torch.Tensor


class RadioAttention(nn.Module):
    """RADIO self-attention: a fused `qkv` projection feeding the vLLM
    attention backend, with optional QK-normalization and dynamic-resolution
    packed attention (via `mask_meta`). The fused counterpart of the
    Transformers `RadioAttention` (which keeps `query`/`key`/`value` and
    `output.dense` split); `load_weights` bridges the two."""

    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        *,
        num_dummy_heads: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got embed_dim="
                f"{self.embed_dim} and num_heads={self.num_heads})."
            )

        use_data_parallel = is_vit_use_data_parallel()
        # Disable attention TP when the head count is not divisible by tp_size.
        tp_size = 1 if use_data_parallel else get_tensor_model_parallel_world_size()
        use_data_parallel = (
            use_data_parallel or (self.num_heads + num_dummy_heads) % tp_size != 0
        )
        self.tp_size = 1 if use_data_parallel else tp_size
        self.tp_rank = 0 if use_data_parallel else get_tensor_model_parallel_rank()

        # Dummy heads pad the head count so TP divides evenly on common GPU counts.
        self.dummy_dim = (num_dummy_heads + self.num_heads) * self.head_dim
        self.num_heads_per_partition = divide(
            num_dummy_heads + self.num_heads, self.tp_size
        )
        self.scale = self.head_dim**-0.5

        self.qkv = QKVParallelLinear(
            self.embed_dim,
            self.head_dim,
            num_dummy_heads + self.num_heads,
            bias=config.qkv_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv",
            disable_tp=use_data_parallel,
        )
        self.proj = RowParallelLinear(
            self.dummy_dim,
            self.embed_dim,
            quant_config=quant_config,
            prefix=f"{prefix}.proj",
            disable_tp=use_data_parallel,
        )
        self.attn = MMEncoderAttention(
            self.num_heads_per_partition,
            self.head_dim,
            self.scale,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qkv, _ = self.qkv(hidden_states)
        q, k, v = qkv.chunk(3, dim=-1)

        out = self.attn(q, k, v, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
        out, _ = self.proj(out)
        return out


class RadioLayerScale(nn.Module):
    """LayerScale matching the Transformers `RadioLayerScale`: a `lambda1`
    parameter scaling the residual branch."""

    def __init__(self, config: PreTrainedConfig) -> None:
        super().__init__()
        self.lambda1 = nn.Parameter(
            config.layerscale_value * torch.ones(config.hidden_size)
        )
        # Folded checkpoints can omit this parameter after a dummy load.
        set_weight_attrs(self.lambda1, {"dummy_weight_value": config.layerscale_value})

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states * self.lambda1


@support_torch_compile(
    # Batch is always 1 here; the packed tokens in dim 1 and cu_seqlens are what vary.
    dynamic_arg_dims={"hidden_states": 1, "cu_seqlens": 0},
    enable_if=should_torch_compile_mm_encoder,
    is_encoder=True,
)
class RadioLayer(nn.Module):
    """RADIO transformer block, mirroring the Transformers `RadioLayer`
    (`norm1` / `attention` / `layer_scale1` / `norm2` / `mlp` /
    `layer_scale2`). `drop_path` is an inference-time `Identity`; the MLP
    reuses `InternMLP` (`fc1`/`fc2`, matching `RadioMLP`)."""

    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        *,
        num_dummy_heads: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention = RadioAttention(
            config,
            quant_config=quant_config,
            num_dummy_heads=num_dummy_heads,
            prefix=f"{prefix}.attention",
        )
        self.layer_scale1 = RadioLayerScale(config)
        self.drop_path = nn.Identity()
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = InternMLP(config, quant_config=quant_config, prefix=f"{prefix}.mlp")
        self.layer_scale2 = RadioLayerScale(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_out = self.attention(
            self.norm1(hidden_states), cu_seqlens=cu_seqlens, max_seqlen=max_seqlen
        )
        hidden_states = self.drop_path(self.layer_scale1(attn_out)) + hidden_states
        mlp_out = self.mlp(self.norm2(hidden_states))
        hidden_states = self.drop_path(self.layer_scale2(mlp_out)) + hidden_states
        return hidden_states


class RadioVisionEncoder(nn.Module):
    """RADIO encoder stack, mirroring the Transformers `RadioEncoder` module
    tree (a `layer` ModuleList of `RadioLayer`)."""

    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        *,
        num_hidden_layers_override: int | None = None,
        num_dummy_heads: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if num_hidden_layers_override is None:
            num_hidden_layers = config.num_hidden_layers
        else:
            num_hidden_layers = num_hidden_layers_override
        self.layer = nn.ModuleList(
            [
                RadioLayer(
                    config,
                    quant_config=quant_config,
                    num_dummy_heads=num_dummy_heads,
                    prefix=f"{prefix}.layer.{layer_idx}",
                )
                for layer_idx in range(num_hidden_layers)
            ]
        )

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        mask_meta: MaskMetadata | None = None,
    ):
        # Metadata implies a packed batch, and the compiled graph bakes that dim 0 == 1.
        assert mask_meta is None or inputs_embeds.shape[0] == 1
        hidden_states = inputs_embeds
        cu_seqlens = mask_meta.cu_seqlens if mask_meta is not None else None
        max_seqlen = mask_meta.max_seqlen if mask_meta is not None else None
        for encoder_layer in self.layer:
            hidden_states = encoder_layer(
                hidden_states, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen
            )
        return hidden_states


class RadioModel(nn.Module):
    packed_modules_mapping = {
        "qkv": ["qkv"],
    }

    # Map both RADIO checkpoint layouts onto this module tree, which mirrors the
    # Transformers ``RadioModel`` (``embeddings.*`` and ``encoder.layer.N.*``):
    #   * native Transformers checkpoints load onto it directly; only the split
    #     attention projections fuse into ``attention.qkv`` via
    #     ``orig_to_new_stacked`` and the output projection is renamed;
    #   * legacy remote-code checkpoints nest weights under
    #     ``radio_model.model.{patch_generator,blocks}.*`` with a fused
    #     ``attn.qkv`` (renamed to ``attention.qkv`` and loaded directly).
    # ``video_patch_projection`` must precede ``embedder`` (applied in order);
    # keys mapping to ``None`` are intentionally not loaded (input normalization
    # runs in the processor and ``summary_idxs`` comes from the config).
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={
            # legacy remote-code layout onto the native module tree
            "radio_model.model.patch_generator.video_embedder": (
                "embeddings.video_patch_projection"
            ),
            "radio_model.model.patch_generator.embedder": (
                "embeddings.patch_projection"
            ),
            "radio_model.model.patch_generator.pos_embed": (
                "embeddings.position_embedding"
            ),
            "radio_model.model.patch_generator.cls_token.token": (
                "embeddings.cls_register_token"
            ),
            "radio_model.model.blocks": "encoder.layer",
            # legacy names onto the native tree: ``attn`` -> ``attention`` (its
            # fused ``qkv``/``proj`` load directly) and bare ``ls1``/``ls2`` ->
            # the ``layer_scale{1,2}`` LayerScale modules.
            ".attn.": ".attention.",
            ".ls1": ".layer_scale1.lambda1",
            ".ls2": ".layer_scale2.lambda1",
            # native attention output projection: ``attention.output.dense`` is
            # current at transformers 5.x (Dinov2 naming); ``attention.o_proj``
            # covers the post-refactor spelling on transformers main.
            "attention.output.dense": "attention.proj",
            "attention.o_proj": "attention.proj",
            # dropped in both layouts: normalization runs in the processor and
            # ``summary_idxs`` comes from the config.
            "input_conditioner": None,
            "summary_idxs": None,
        },
        orig_to_new_stacked={
            # Native split q/k/v projections fuse into the ``qkv``
            # QKVParallelLinear. ``attention.attention.{query,key,value}`` is
            # current at transformers 5.x; ``attention.{q,k,v}_proj`` covers the
            # post-refactor spelling on transformers main.
            "attention.attention.query": ("attention.qkv", "q"),
            "attention.attention.key": ("attention.qkv", "k"),
            "attention.attention.value": ("attention.qkv", "v"),
            "attention.q_proj": ("attention.qkv", "q"),
            "attention.k_proj": ("attention.qkv", "k"),
            "attention.v_proj": ("attention.qkv", "v"),
        },
    )

    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        *,
        num_hidden_layers_override: int | None = None,
        num_dummy_heads: int = 0,
        image_size: input_dim_t | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        self.config = config
        self.temporal_patch_size = config.video_temporal_patch_size or 1

        self.embeddings = RadioPatchEmbeddings(config, image_size)
        self.encoder = RadioVisionEncoder(
            config=config,
            quant_config=quant_config,
            num_hidden_layers_override=num_hidden_layers_override,
            num_dummy_heads=num_dummy_heads,
            prefix=f"{prefix}.encoder",
        )

        # Only a compiled layer needs this; TORCH_SDPA pays one call per item for it.
        self.pack_uniform_batches = bool(self.encoder.layer) and not (
            self.encoder.layer[0].do_not_compile
        )

        self.register_buffer(
            "summary_idxs", torch.tensor(config.summary_idxs, dtype=torch.long)
        )

    def forward(
        self,
        pixel_values: torch.Tensor | None = None,
        *,
        imgs_sizes: list[tuple[int, int]] | None = None,
        num_frames: int | None = None,
    ) -> tuple[torch.FloatTensor, torch.FloatTensor]:
        T = self.temporal_patch_size

        packed_batch_size = None  # Original batch size before packing.

        # A compiled layer bakes the traced cu_seqlens form and ignores the others.
        if num_frames is not None and T > 1:
            # Conv3d video: all tubelets have the same sequence length.
            hidden_states = self.embeddings.forward_video(pixel_values)
            hidden_states, mask_meta, packed_batch_size, seq_len = (
                self._pack_uniform_batch(hidden_states)
            )
        else:
            hidden_states = self.embeddings(pixel_values, imgs_sizes=imgs_sizes)
            if imgs_sizes is not None:
                # Already packed; one image gives cu_seqlens [0, n], i.e. unmasked.
                mask_meta = self._inter_image_mask_metadata(
                    imgs_sizes, device=hidden_states.device
                )
            elif self.pack_uniform_batches:
                hidden_states, mask_meta, packed_batch_size, seq_len = (
                    self._pack_uniform_batch(hidden_states)
                )
            else:
                mask_meta = None

        encoder_outputs = self.encoder(hidden_states, mask_meta=mask_meta)

        # Unpack back to the original batch shape.
        if packed_batch_size is not None:
            encoder_outputs = encoder_outputs.reshape(packed_batch_size, seq_len, -1)

        return self._extract_final(encoder_outputs, imgs_sizes=imgs_sizes)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load RADIO checkpoint weights, remapping legacy remote-code and
        native Transformers keys onto this module tree via
        `hf_to_vllm_mapper`."""
        if isinstance(weights, dict):
            weights = weights.items()
        # Keep only tensors belonging to the RADIO tower (legacy ``radio_model.*``
        # or native top-level keys); ignore any auxiliary keys a fuller checkpoint
        # may carry (an unmapped tower key still errors).
        prefixes = (
            "radio_model.",
            "embeddings.",
            "encoder.",
            "input_conditioner.",
            "summary_idxs",
        )
        weights = ((name, w) for name, w in weights if name.startswith(prefixes))
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        if not loaded:
            logger.warning(
                "RadioModel.load_weights matched no checkpoint tensors; the "
                "vision tower will keep its random initialization. Expected "
                "legacy 'radio_model.*' or native 'embeddings.*'/'encoder.*' "
                "keys."
            )
        return loaded

    def _extract_final(
        self, y: torch.Tensor, imgs_sizes: list[tuple[int, int]] | None = None
    ) -> tuple[torch.FloatTensor, torch.FloatTensor]:
        # Remove CLS + REGISTER tokens.
        num_skip = self.embeddings.num_skip
        patch_size = self.embeddings.patch_size
        num_cls_tokens = self.embeddings.num_cls_tokens
        if imgs_sizes is None:
            all_summary = y[:, :num_cls_tokens]
            all_feat = y[:, num_skip:]
        else:
            all_patches = []
            summaries = []
            current_pos = 0
            for num_patches in calc_seq_lens(imgs_sizes, patch_size):
                patches = y[
                    :, current_pos + num_skip : current_pos + num_skip + num_patches, :
                ]
                all_patches.append(patches)
                summary = y[:, current_pos : current_pos + num_cls_tokens, :]
                summaries.append(summary)
                current_pos += num_skip + num_patches
            all_summary = torch.cat(summaries, dim=1)
            all_feat = torch.cat(all_patches, dim=1)

        return all_summary[:, self.summary_idxs].flatten(1), all_feat

    def get_input_embeddings(self):
        return self.embeddings

    def _pack_uniform_batch(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, MaskMetadata, int, int]:
        """Pack [B, n, hidden] into [1, B*n, hidden] plus its varlen metadata.

        FA/Triton synthesise this cu_seqlens anyway; TORCH_SDPA splits it per item.
        """
        batch_size, seq_len, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.reshape(1, -1, hidden_dim)
        # A Python list here would be a blocking host copy on every encoder forward.
        cu_seqlens = torch.arange(
            0,
            (batch_size + 1) * seq_len,
            seq_len,
            dtype=torch.int32,
            device=hidden_states.device,
        )
        mask_meta = MaskMetadata(
            cu_seqlens=cu_seqlens,
            max_seqlen=torch.tensor(seq_len, dtype=torch.int32),
        )
        return hidden_states, mask_meta, batch_size, seq_len

    def _inter_image_mask_metadata(
        self, imgs_sizes: list[tuple[int, int]], device: torch.device
    ) -> MaskMetadata:
        """Build mask metadata from image pixel sizes. Adds `num_skip` to each
        sequence length (cls/register tokens) to match patch generator output."""
        patch_size = self.embeddings.patch_size
        num_skip = self.embeddings.num_skip
        seq_lens = calc_seq_lens(imgs_sizes, patch_size)
        adjusted = [s + num_skip for s in seq_lens]
        return self._mask_metadata_from_seq_lens(adjusted, device=device)

    def _mask_metadata_from_seq_lens(
        self, seq_lens: list[int], device: torch.device
    ) -> MaskMetadata:
        """Build mask metadata from sequence lengths (already including
        cls/register tokens, i.e. `patch_count + num_skip` per item)."""
        assert len(seq_lens) > 0
        # torch.tensor(list, device=cuda) here is a blocking host copy per forward.
        cu_seqlens = async_tensor_h2d(
            list(accumulate(seq_lens, initial=0)), device=device, dtype=torch.int32
        )
        # Keep max_seqlen on CPU to avoid .item() sync.
        # See: https://github.com/vllm-project/vllm/blob/20b6b01/vllm/v1/attention/ops/vit_attn_wrappers.py#L48
        max_seqlen = torch.tensor(max(seq_lens), dtype=torch.int32)
        return MaskMetadata(cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
