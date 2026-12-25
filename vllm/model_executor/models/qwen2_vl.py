# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from
# https://github.com/huggingface/transformers/blob/19e6e80e10118f855137b90740936c0b11ac397f/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py
# Copyright 2024 The Qwen team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inference-only Qwen2-VL model compatible with HuggingFace weights."""

import math
import weakref
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from functools import partial
from typing import Annotated, Any, Literal, TypeAlias, cast

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from PIL import Image
from transformers import BatchFeature
from transformers.models.qwen2_vl import Qwen2VLImageProcessor, Qwen2VLProcessor
from transformers.models.qwen2_vl.configuration_qwen2_vl import (
    Qwen2VLConfig,
    Qwen2VLVisionConfig,
)
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.distributed import parallel_state, tensor_model_parallel_all_gather
from vllm.distributed import utils as dist_utils
from vllm.inputs import ModalityData, MultiModalDataDict
from vllm.model_executor.layers.activation import QuickGELU
from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.model_executor.layers.conv import Conv3dLayer
from vllm.model_executor.layers.fusion.mm_input_norm import (
    IdentityInputNorm,
    build_mm_input_norm,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding.common import (
    ApplyRotaryEmb,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    ImageItem,
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalFlatField,
    MultiModalKwargsItem,
    MultiModalKwargsItems,
    VideoItem,
)
from vllm.multimodal.parse import (
    DictEmbeddingItems,
    ImageSize,
    ModalityDataItems,
    MultiModalDataItems,
    MultiModalDataParser,
    MultiModalUUIDItems,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
)
from vllm.multimodal.video_prune.evs import compute_retained_tokens_count
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .encoder_cudagraph_utils import Qwen2VLEncoderCudaGraphMixin
from .interfaces import (
    MultiModalEmbeddings,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsMultiModal,
    SupportsPP,
)
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)
from .vision import (
    get_vit_attn_backend,
    is_vit_use_data_parallel,
    run_dp_sharded_mrope_vision_model,
)

# For profile run
_MAX_FRAMES_PER_VIDEO = 14

# === Vision Inputs === #


class Qwen2VLImagePixelInputs(TensorSchema):
    """Dimensions:
        - np: The total number of patches over each image over each prompt in
              the batch
        - ni: Number of images
        - cps: Number of channels * patch_size * patch_size

    Historical context:
        - pixel_values shape: (num_patches, num_channels * patch_size *
          patch_size)
        - image_grid_thw shape: (num_images, 3) in (grid_t, grid_h, grid_w)
          format
    """

    type: Literal["pixel_values"]

    pixel_values: Annotated[
        torch.Tensor,
        TensorShape("np", "cps"),
    ]

    image_grid_thw: Annotated[
        torch.Tensor,
        TensorShape("ni", 3),
    ]


class Qwen2VLImageEmbeddingInputs(TensorSchema):
    """Dimensions:
        - nf: Number of image features
        - hs: Hidden size
        - ni: Number of images

    Historical context:
        - image_embeds shape: (num_image_features, hidden_size)
        - num_image_features varies based on the number and resolution of the
          images.
        - hidden_size must match the hidden size of language model backbone.
        - image_grid_thw shape: (num_images, 3) in (grid_t, grid_h, grid_w)
          format
    """

    type: Literal["image_embeds"]

    image_embeds: Annotated[
        torch.Tensor,
        TensorShape("nf", "hs"),
    ]

    image_grid_thw: Annotated[
        torch.Tensor,
        TensorShape("ni", 3),
    ]


Qwen2VLImageInputs: TypeAlias = Qwen2VLImagePixelInputs | Qwen2VLImageEmbeddingInputs


class Qwen2VLVideoPixelInputs(TensorSchema):
    """Dimensions:
        - np: The total number of patches over each video over each prompt in
              the batch
        - ctps: Number of channels * temporal_patch_size * patch_size *
          patch_size
        - nv: Number of videos

    Historical context:
        - pixel_values_videos shape: (num_patches, num_channels *
          temporal_patch_size * patch_size * patch_size)
        - video_grid_thw shape: (num_videos, 3) in (grid_t, grid_h, grid_w)
          format
    """

    type: Literal["pixel_values_videos"]

    pixel_values_videos: Annotated[
        torch.Tensor,
        TensorShape("np", "ctps"),
    ]

    video_grid_thw: Annotated[
        torch.Tensor,
        TensorShape("nv", 3),
    ]


class Qwen2VLVideoEmbeddingInputs(TensorSchema):
    """Dimensions:
        - nf: Number of video features
        - hs: Hidden size
        - nv: Number of videos

    Historical context:
        - video_embeds shape: (num_video_features, hidden_size)
        - num_video_features varies based on the number and resolution of the
          videos.
        - hidden_size must match the hidden size of language model backbone.
        - video_grid_thw shape: (num_videos, 3) in (grid_t, grid_h, grid_w)
          format
    """

    type: Literal["video_embeds"]

    video_embeds: Annotated[
        torch.Tensor,
        TensorShape("nf", "hs"),
    ]

    video_grid_thw: Annotated[
        torch.Tensor,
        TensorShape("nv", 3),
    ]


Qwen2VLVideoInputs: TypeAlias = Qwen2VLVideoPixelInputs | Qwen2VLVideoEmbeddingInputs

# === Vision Encoder === #


class Qwen2VisionMLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        act_layer: type[nn.Module] = QuickGELU,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        use_data_parallel = is_vit_use_data_parallel()
        self.fc1 = ColumnParallelLinear(
            in_features,
            hidden_features,
            quant_config=quant_config,
            prefix=f"{prefix}.fc1",
            disable_tp=use_data_parallel,
        )
        self.act = act_layer()
        self.fc2 = RowParallelLinear(
            hidden_features,
            in_features,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2",
            disable_tp=use_data_parallel,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_parallel, _ = self.fc1(x)
        x_parallel = self.act(x_parallel)
        x, _ = self.fc2(x_parallel)
        return x


class Qwen2VisionAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        projection_size: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        # Per attention head and per partition values.
        use_data_parallel = is_vit_use_data_parallel()
        self.tp_size = (
            1
            if use_data_parallel
            else parallel_state.get_tensor_model_parallel_world_size()
        )
        self.tp_rank = parallel_state.get_tensor_model_parallel_rank()
        self.hidden_size_per_attention_head = dist_utils.divide(
            projection_size, num_heads
        )
        self.num_attention_heads_per_partition = dist_utils.divide(
            num_heads, self.tp_size
        )

        self.qkv = ColumnParallelLinear(
            input_size=embed_dim,
            output_size=3 * projection_size,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv",
            disable_tp=use_data_parallel,
        )
        self.proj = RowParallelLinear(
            input_size=projection_size,
            output_size=embed_dim,
            quant_config=quant_config,
            prefix=f"{prefix}.proj",
            disable_tp=use_data_parallel,
        )

        self.attn = MMEncoderAttention(
            num_heads=self.num_attention_heads_per_partition,
            head_size=self.hidden_size_per_attention_head,
            scale=self.hidden_size_per_attention_head**-0.5,
            prefix=f"{prefix}.attn",
        )

        self.apply_rotary_emb = ApplyRotaryEmb(enforce_enable=True)

    def split_qkv(self, qkv: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # [s, b, 3 * head * head_dim]
        seq_len, bs, _ = qkv.shape
        if self.tp_size > 1:
            qkv = tensor_model_parallel_all_gather(qkv)

        # [s, b, 3 * head * head_dim] -> 3 * [s, b, head * head_dim]
        q, k, v = qkv.chunk(3, dim=2)

        # 3 * [s, b, head * head_dim]
        if self.tp_size > 1:
            splitter = partial(
                dist_utils.split_tensor_along_last_dim, num_partitions=self.tp_size
            )
            q = splitter(q)[self.tp_rank]
            k = splitter(k)[self.tp_rank]
            v = splitter(v)[self.tp_rank]

        # 3 * [s, b, head * head_dim] -> 3 * [s, b, head, head_dim]
        new_shape = (
            seq_len,
            bs,
            self.num_attention_heads_per_partition,
            self.hidden_size_per_attention_head,
        )
        q, k, v = (x.view(*new_shape) for x in (q, k, v))
        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb_cos: torch.Tensor,
        rotary_pos_emb_sin: torch.Tensor,
        max_seqlen: int | None = None,  # Only used for Flash Attention
    ) -> torch.Tensor:
        # [s, b, c] --> [s, b, 3 * head * head_dim]
        x, _ = self.qkv(x)

        # [s, b, 3 * head * head_dim] -> 3 * [s, b, head, head_dim]
        q, k, v = self.split_qkv(x)

        q, k, v = (rearrange(x, "s b ... -> b s ...") for x in (q, k, v))

        # [2 * b, s, heads, head_dim]
        qk_concat = torch.cat([q, k], dim=0)
        qk_rotated = self.apply_rotary_emb(
            qk_concat,
            rotary_pos_emb_cos,
            rotary_pos_emb_sin,
        )
        q, k = torch.chunk(qk_rotated, 2, dim=0)

        context_layer = self.attn(
            query=q,
            key=k,
            value=v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )

        context_layer = rearrange(context_layer, "b s h d -> s b (h d)").contiguous()

        output, _ = self.proj(context_layer)
        return output


class Qwen2VisionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        act_layer: type[nn.Module] = QuickGELU,
        norm_layer: Callable[[int], nn.Module] | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        self.attn = Qwen2VisionAttention(
            embed_dim=dim,
            num_heads=num_heads,
            projection_size=dim,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
        self.mlp = Qwen2VisionMLP(
            dim,
            mlp_hidden_dim,
            act_layer=act_layer,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb_cos: torch.Tensor,
        rotary_pos_emb_sin: torch.Tensor,
        max_seqlen: int | None = None,  # Only used for Flash Attention
    ) -> torch.Tensor:
        x = x + self.attn(
            self.norm1(x),
            cu_seqlens=cu_seqlens,
            rotary_pos_emb_cos=rotary_pos_emb_cos,
            rotary_pos_emb_sin=rotary_pos_emb_sin,
            max_seqlen=max_seqlen,
        )

        x = x + self.mlp(self.norm2(x))
        return x


class Qwen2VisionPatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        embed_dim: int = 1152,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.embed_dim = embed_dim

        kernel_size = (temporal_patch_size, patch_size, patch_size)
        self.proj = Conv3dLayer(
            in_channels,
            embed_dim,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L, C = x.shape
        x = x.view(L, -1, self.temporal_patch_size, self.patch_size, self.patch_size)
        x = self.proj(x).view(L, self.embed_dim)
        return x


class Qwen2VisionPatchMerger(nn.Module):
    def __init__(
        self,
        d_model: int,
        context_dim: int,
        norm_layer: Callable[[int], nn.Module] | None = None,
        spatial_merge_size: int = 2,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        use_data_parallel = is_vit_use_data_parallel()
        self.hidden_size = context_dim * (spatial_merge_size**2)
        if norm_layer is None:
            norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.ln_q = norm_layer(context_dim)
        self.mlp = nn.ModuleList(
            [
                ColumnParallelLinear(
                    self.hidden_size,
                    self.hidden_size,
                    bias=True,
                    quant_config=quant_config,
                    prefix=f"{prefix}.mlp.0",
                    disable_tp=use_data_parallel,
                ),
                nn.GELU(),
                RowParallelLinear(
                    self.hidden_size,
                    d_model,
                    bias=True,
                    quant_config=quant_config,
                    prefix=f"{prefix}.mlp.2",
                    disable_tp=use_data_parallel,
                ),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln_q(x)
        x = x.view(-1, self.hidden_size)

        mlp_fc1, mlp_act, mlp_fc2 = self.mlp
        x_parallel, _ = mlp_fc1(x)
        x_parallel = mlp_act(x_parallel)
        out, _ = mlp_fc2(x_parallel)
        return out


class Qwen2VisionTransformer(nn.Module):
    # Vision checkpoints store qkv pre-fused; merge separate q/k/v into qkv.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".q_proj": (".qkv", "q"),
            ".k_proj": (".qkv", "k"),
            ".v_proj": (".qkv", "v"),
        }
    )

    def __init__(
        self,
        vision_config: Qwen2VLVisionConfig,
        norm_eps: float = 1e-6,
        quant_config: QuantizationConfig | None = None,
        input_norm: nn.Module | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        patch_size = vision_config.patch_size
        temporal_patch_size = vision_config.temporal_patch_size
        spatial_merge_size = vision_config.spatial_merge_size
        in_channels = vision_config.in_channels
        hidden_size = vision_config.hidden_size
        embed_dim = vision_config.embed_dim
        depth = vision_config.depth
        num_heads = vision_config.num_heads
        mlp_ratio = vision_config.mlp_ratio

        self.use_data_parallel = is_vit_use_data_parallel()
        self.out_hidden_size = vision_config.hidden_size

        self.spatial_merge_size = spatial_merge_size
        self.num_heads = num_heads
        self.embed_dim = embed_dim

        self.patch_embed = Qwen2VisionPatchEmbed(
            patch_size=patch_size,
            temporal_patch_size=temporal_patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
        )
        self.input_norm = input_norm if input_norm is not None else IdentityInputNorm()

        norm_layer = partial(nn.LayerNorm, eps=norm_eps)
        head_dim = embed_dim // num_heads
        self.rotary_pos_emb = get_rope(
            head_size=head_dim,
            max_position=8192,
            is_neox_style=True,
            rope_parameters={"partial_rotary_factor": 0.5},
        )

        self.blocks = nn.ModuleList(
            [
                Qwen2VisionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    norm_layer=norm_layer,
                    quant_config=quant_config,
                    prefix=f"{prefix}.blocks.{layer_idx}",
                )
                for layer_idx in range(depth)
            ]
        )
        self.merger = Qwen2VisionPatchMerger(
            d_model=hidden_size,
            context_dim=embed_dim,
            norm_layer=norm_layer,
            quant_config=quant_config,
            prefix=f"{prefix}.merger",
        )
        self.attn_backend = get_vit_attn_backend(
            head_size=head_dim,
            dtype=torch.get_default_dtype(),
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_embed.proj.weight.device

    def rot_pos_emb(
        self, grid_thw: list[list[int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.device
        pos_ids = []
        max_grid_size = 0
        for t, h, w in grid_thw:
            hpos_ids = torch.arange(h, device=device).unsqueeze(1).expand(-1, w)
            wpos_ids = torch.arange(w, device=device).unsqueeze(0).expand(h, -1)
            hpos_ids = (
                hpos_ids.reshape(
                    h // self.spatial_merge_size,
                    self.spatial_merge_size,
                    w // self.spatial_merge_size,
                    self.spatial_merge_size,
                )
                .permute(0, 2, 1, 3)
                .flatten()
            )
            wpos_ids = (
                wpos_ids.reshape(
                    h // self.spatial_merge_size,
                    self.spatial_merge_size,
                    w // self.spatial_merge_size,
                    self.spatial_merge_size,
                )
                .permute(0, 2, 1, 3)
                .flatten()
            )
            pos_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
            max_grid_size = max(max_grid_size, h, w)
        pos_ids = torch.cat(pos_ids, dim=0)

        # Use pre-computed cos_sin_cache from RotaryEmbedding
        cos, sin = self.rotary_pos_emb.get_cos_sin(max_grid_size)

        cos_combined = cos[pos_ids].flatten(1)
        sin_combined = sin[pos_ids].flatten(1)
        return cos_combined, sin_combined

    def compute_attn_mask_seqlen(self, cu_seqlens: torch.Tensor) -> int | None:
        max_seqlen = None
        if self.attn_backend in {
            AttentionBackendEnum.FLASH_ATTN,
            AttentionBackendEnum.ROCM_AITER_FA,
            AttentionBackendEnum.TRITON_ATTN,
        }:
            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
        return max_seqlen

    def prepare_encoder_metadata(
        self,
        grid_thw: list[list[int]],
        *,
        max_batch_size: int | None = None,
        max_frames_per_batch: int | None = None,
        max_seqlen_override: int | None = None,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        if device is None:
            device = self.device

        # Position embeddings.
        rotary_pos_emb_cos, rotary_pos_emb_sin = self.rot_pos_emb(grid_thw)

        grid_thw_np = np.array(grid_thw, dtype=np.int32)
        cu_seqlens = np.repeat(
            grid_thw_np[:, 1] * grid_thw_np[:, 2],
            grid_thw_np[:, 0],
        ).cumsum(dtype=np.int32)
        cu_seqlens = np.concatenate([np.zeros(1, dtype=np.int32), cu_seqlens])
        cu_seqlens = torch.from_numpy(cu_seqlens)

        # Keep cu_seqlens shape stable across capture/replay.
        pad_to = (
            max_frames_per_batch if max_frames_per_batch is not None else max_batch_size
        )
        if pad_to is not None:
            num_seqs = len(cu_seqlens) - 1
            if num_seqs < pad_to:
                cu_seqlens = torch.cat(
                    (
                        cu_seqlens,
                        torch.full(
                            (pad_to - num_seqs,),
                            cu_seqlens[-1],
                            dtype=cu_seqlens.dtype,
                            device=cu_seqlens.device,
                        ),
                    )
                )

        # Compute (or override) max seqlen used by FA-style backends.
        if max_seqlen_override is None:
            max_seqlen = self.compute_attn_mask_seqlen(cu_seqlens)
        else:
            max_seqlen = torch.tensor(max_seqlen_override, dtype=torch.int32)

        return {
            "rotary_pos_emb_cos": rotary_pos_emb_cos,
            "rotary_pos_emb_sin": rotary_pos_emb_sin,
            "cu_seqlens": async_tensor_h2d(cu_seqlens, device),
            "max_seqlen": max_seqlen,
        }

    def forward(
        self,
        x: torch.Tensor,
        grid_thw: torch.Tensor | list[list[int]] | None,
        *,
        encoder_metadata: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        # patchify
        x = self.input_norm(x.to(device=self.device), self.dtype)
        x = self.patch_embed(x)

        if encoder_metadata is None:
            assert grid_thw is not None
            grid_thw_list = (
                grid_thw if isinstance(grid_thw, list) else grid_thw.tolist()
            )
            encoder_metadata = self.prepare_encoder_metadata(grid_thw_list)

        rotary_pos_emb_cos = encoder_metadata["rotary_pos_emb_cos"]
        rotary_pos_emb_sin = encoder_metadata["rotary_pos_emb_sin"]
        cu_seqlens = encoder_metadata["cu_seqlens"]
        max_seqlen = encoder_metadata["max_seqlen"]

        # transformers
        x = x.unsqueeze(1)
        for blk in self.blocks:
            x = blk(
                x,
                cu_seqlens=cu_seqlens,
                rotary_pos_emb_cos=rotary_pos_emb_cos,
                rotary_pos_emb_sin=rotary_pos_emb_sin,
                max_seqlen=max_seqlen,
            )

        # adapter
        x = self.merger(x)

        return x

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


def _create_qwen2vl_field_factory(
    spatial_merge_size: int,
) -> Callable[
    [Mapping[str, torch.Tensor]],
    Mapping[str, MultiModalFieldConfig],
]:
    def _qwen2vl_field_config(hf_inputs: Mapping[str, torch.Tensor]):
        image_grid_thw = hf_inputs.get("image_grid_thw", torch.empty((0, 3)))
        image_pixel_grid_sizes = image_grid_thw.prod(-1)
        image_embed_grid_sizes = (
            image_pixel_grid_sizes // spatial_merge_size // spatial_merge_size
        )

        video_grid_thw = hf_inputs.get("video_grid_thw", torch.empty((0, 3)))
        video_grid_sizes = video_grid_thw.prod(-1)
        video_embed_grid_sizes = (
            video_grid_sizes // spatial_merge_size // spatial_merge_size
        )

        return dict(
            pixel_values=MultiModalFieldConfig.flat_from_sizes(
                "image", image_pixel_grid_sizes
            ),
            image_embeds=MultiModalFieldConfig.flat_from_sizes(
                "image", image_embed_grid_sizes
            ),
            image_grid_thw=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
            pixel_values_videos=MultiModalFieldConfig.flat_from_sizes(
                "video", video_grid_sizes
            ),
            video_embeds=MultiModalFieldConfig.flat_from_sizes(
                "video", video_embed_grid_sizes
            ),
            video_grid_thw=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
            timestamps=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
        )

    return _qwen2vl_field_config


class Qwen2VLMultiModalDataParser(MultiModalDataParser):
    # The patch grid is what sizes the placeholder range.
    embedding_fields = {
        "image": {"image_embeds": "values", "image_grid_thw": "metadata"},
        "video": {"video_embeds": "values", "video_grid_thw": "metadata"},
    }

    def __init__(self, spatial_merge_size: int, *args, **kwargs):
        self._spatial_merge_size = spatial_merge_size
        super().__init__(*args, **kwargs)

    def _parse_image_data(
        self,
        data: dict[str, torch.Tensor] | ModalityData[ImageItem],
    ) -> ModalityDataItems[Any, Any] | None:
        if isinstance(data, dict):
            required, optional = self.embedding_field_sets("image")
            return DictEmbeddingItems(
                data,
                modality="image",
                required_fields=required,
                optional_fields=optional,
                fields_factory=_create_qwen2vl_field_factory(self._spatial_merge_size),
            )

        return super()._parse_image_data(data)

    def _parse_video_data(
        self,
        data: dict[str, torch.Tensor] | ModalityData[VideoItem],
    ) -> ModalityDataItems[Any, Any] | None:
        if isinstance(data, dict):
            required, optional = self.embedding_field_sets("video")
            return DictEmbeddingItems(
                data,
                modality="video",
                required_fields=required,
                optional_fields=optional,
                fields_factory=_create_qwen2vl_field_factory(self._spatial_merge_size),
            )

        return super()._parse_video_data(data)


class Qwen2VLProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config(Qwen2VLConfig)

    def get_hf_processor(self, **kwargs: object) -> Qwen2VLProcessor:
        return self.ctx.get_hf_processor(
            Qwen2VLProcessor,
            **kwargs,
        )

    def get_image_processor(self, **kwargs: object) -> Qwen2VLImageProcessor:
        return self.get_hf_processor(**kwargs).image_processor

    def get_data_parser(self):
        return Qwen2VLMultiModalDataParser(
            self.get_hf_config().vision_config.spatial_merge_size,
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None, "video": None}

    @staticmethod
    def _complete_mm_processor_size_aliases(
        mm_kwargs: Mapping[str, object],
    ) -> dict[str, object]:
        """Complete missing Qwen-VL size aliases.

        Qwen-VL accepts `size.shortest_edge` / `min_pixels` and
        `size.longest_edge` / `max_pixels` as equivalent controls. When
        only one representation is provided with a non-`None` value, add the
        missing equivalent representation. If both are already present, leave
        them unchanged even when their values conflict.

        Apply this independently to the flat kwargs and to each existing
        `images_kwargs` / `videos_kwargs` mapping. Values are not propagated
        between these mappings.
        """

        def add_missing_size_aliases(
            kwargs: Mapping[str, object],
        ) -> dict[str, object]:
            """Add missing size aliases within a kwargs mapping."""
            out_kwargs = dict(kwargs)
            # Copy `size` separately because `out_kwargs` is a shallow copy and
            # size edges may be added below.
            raw_size = cast(
                Mapping[str, object] | None,
                out_kwargs.get("size"),
            )
            size_kwargs = {} if raw_size is None else dict(raw_size)

            for edge_key, pixel_key in (
                ("shortest_edge", "min_pixels"),
                ("longest_edge", "max_pixels"),
            ):
                # Add the pixel alias from `size` when only the size edge is
                # present.
                if pixel_key not in out_kwargs:
                    if edge_key in size_kwargs and size_kwargs[edge_key] is not None:
                        out_kwargs[pixel_key] = size_kwargs[edge_key]
                    continue

                pixel_value = out_kwargs[pixel_key]
                # HF treats `min_pixels` / `max_pixels` set to None as no size
                # override, so do not propagate them to the equivalent size edge.
                if pixel_value is None:
                    continue

                # Add the size edge when only the pixel alias is present.
                if edge_key not in size_kwargs:
                    size_kwargs[edge_key] = pixel_value
                    out_kwargs["size"] = size_kwargs

            return out_kwargs

        prepared_mm_kwargs = add_missing_size_aliases(mm_kwargs)
        # Complete aliases independently inside existing image/video kwargs;
        # flat values are not copied into the nested mappings.
        for nested_kwargs_key in ("images_kwargs", "videos_kwargs"):
            nested_kwargs = prepared_mm_kwargs.get(nested_kwargs_key)
            if isinstance(nested_kwargs, Mapping):
                prepared_mm_kwargs[nested_kwargs_key] = add_missing_size_aliases(
                    nested_kwargs
                )

        return prepared_mm_kwargs

    def _merge_and_resolve_mm_processor_kwargs(
        self,
        mm_kwargs: Mapping[str, object],
    ) -> dict[str, Any]:
        """Merge configured and request Qwen-VL `mm_processor_kwargs`.

        Request-side `size.shortest_edge` / `min_pixels` and
        `size.longest_edge` / `max_pixels` aliases are completed before the
        merge so request precedence is preserved across equivalent
        representations.
        """
        # Complete request-side Qwen-VL size aliases before merging with
        # configured kwargs.
        prepared_mm_kwargs = self._complete_mm_processor_size_aliases(mm_kwargs)

        return super()._merge_and_resolve_mm_processor_kwargs(prepared_mm_kwargs)

    @staticmethod
    def _get_vision_size(
        mm_kwargs: Mapping[str, object],
        default_size: Mapping[str, int] | None = None,
    ) -> dict[str, int]:
        """Resolve Qwen-VL vision size kwargs with optional processor defaults.

        `size` overrides any processor defaults, then `min_pixels` and
        `max_pixels` override the corresponding size edges.
        """
        size = dict(default_size) if default_size is not None else {}

        override_size = cast(
            Mapping[str, int] | None,
            mm_kwargs.get("size"),
        )
        if override_size is not None:
            size.update(override_size)

        min_pixels = cast(int | None, mm_kwargs.get("min_pixels"))
        if min_pixels is not None:
            size["shortest_edge"] = min_pixels

        max_pixels = cast(int | None, mm_kwargs.get("max_pixels"))
        if max_pixels is not None:
            size["longest_edge"] = max_pixels

        return size

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> Mapping[str, int]:
        max_image_tokens = self.get_max_image_tokens()
        max_video_tokens = self.get_max_video_tokens(seq_len, mm_counts)
        return {"image": max_image_tokens, "video": max_video_tokens}

    def get_extra_profiled_modalities(
        self, modalities: Collection[str]
    ) -> Collection[str]:
        mm_options = self.ctx.get_mm_config().limit_per_prompt
        if not any(
            getattr(mm_options.get(modality), name, None)
            for modality in modalities
            for name in ("num_frames", "width", "height", "length")
        ):
            return ()
        seq_len = self.ctx.model_config.max_model_len
        max_tokens = self.get_mm_max_tokens_per_item(
            seq_len, dict.fromkeys(modalities, 1)
        )
        return [
            modality
            for modality in modalities
            if max_tokens.get(modality, 0) <= seq_len
        ]

    def _get_vision_info(
        self,
        *,
        image_width: int,
        image_height: int,
        num_frames: int = 1,
        do_resize: bool = True,
        image_processor: Qwen2VLImageProcessor,
        mm_kwargs: Mapping[str, object],
        modality: Literal["image", "video"] | None = None,
    ) -> tuple[ImageSize, int]:
        hf_config = self.get_hf_config()
        vision_config = hf_config.vision_config
        patch_size = vision_config.patch_size
        merge_size = vision_config.spatial_merge_size
        temporal_patch_size = vision_config.temporal_patch_size

        if modality is None:
            modality = "image"

        merged_mm_kwargs = self._merge_and_resolve_mm_processor_kwargs(mm_kwargs)
        scope = "images_kwargs" if modality == "image" else "videos_kwargs"
        scoped_mm_kwargs = merged_mm_kwargs.get(scope, {})
        size = self._get_vision_size(
            scoped_mm_kwargs,
            default_size=(
                image_processor.size
                if modality == "image"
                else self._get_video_default_size()
            ),
        )

        if do_resize:
            resized_height, resized_width = smart_resize(
                height=image_height,
                width=image_width,
                factor=patch_size * merge_size,
                min_pixels=size["shortest_edge"],
                max_pixels=size["longest_edge"],
            )
            preprocessed_size = ImageSize(width=resized_width, height=resized_height)
        else:
            preprocessed_size = ImageSize(width=image_width, height=image_height)

        # NOTE: Frames are padded to be divisible by `temporal_patch_size`
        # https://github.com/huggingface/transformers/blob/v5.13.0/src/transformers/models/qwen2_vl/video_processing_qwen2_vl.py#L249-L252
        padded_num_frames = num_frames + (-num_frames % temporal_patch_size)

        grid_t = max(padded_num_frames // temporal_patch_size, 1)
        grid_h = preprocessed_size.height // patch_size
        grid_w = preprocessed_size.width // patch_size

        num_patches = grid_t * grid_h * grid_w
        num_vision_tokens = num_patches // (merge_size**2)

        return preprocessed_size, num_vision_tokens

    def get_num_image_tokens(
        self,
        *,
        image_width: int,
        image_height: int,
        image_processor: Qwen2VLImageProcessor,
        mm_kwargs: Mapping[str, object],
    ) -> int:
        _, num_image_tokens = self._get_vision_info(
            image_width=image_width,
            image_height=image_height,
            num_frames=1,
            image_processor=image_processor,
            mm_kwargs=mm_kwargs,
            modality="image",
        )
        return num_image_tokens

    def get_num_video_tokens(
        self,
        *,
        image_width: int,
        image_height: int,
        num_frames: int,
        image_processor: Qwen2VLImageProcessor,
        mm_kwargs: Mapping[str, object],
    ) -> int:
        _, num_video_tokens = self._get_vision_info(
            image_width=image_width,
            image_height=image_height,
            num_frames=num_frames,
            image_processor=image_processor,
            mm_kwargs=mm_kwargs,
            modality="video",
        )
        return num_video_tokens

    def get_image_size_with_most_features(
        self, max_pixels: int | None = None
    ) -> ImageSize:
        # NOTE: Simply processing a huge size with _get_vision_info might not give a
        # size that maximizes the number of features, i.e., the number of (merged)
        # patches. This is because the number of patches limits the allowed aspect
        # ratios. For example, suppose the maximum number of patches is 1280. A square
        # image cannot be broken down into 1280 patches, so feeding a giant square image
        # into _get_vision_info will not yield a size that maximizes the number of
        # patches. Therefore, we directly factorize the maximum number of patches into
        # height and width. The tricky part is to avoid extreme aspect ratios (>200 for
        # qwen2-vl). If we can't find a suitable aspect ratio, we decrease the number of
        # patches and retry. This is safe because the processor does not accept extreme
        # aspect ratios, so there is no valid post-resize image with the number of
        # patches that yields extreme aspect ratios.

        hf_config = self.get_hf_config()
        vision_config = hf_config.vision_config
        patch_size = vision_config.patch_size
        merge_size = vision_config.spatial_merge_size

        if max_pixels is None:
            image_processor = self.get_image_processor()

            merged_mm_kwargs = self._merge_and_resolve_mm_processor_kwargs({})
            image_mm_kwargs = merged_mm_kwargs.get("images_kwargs", {})
            size = self._get_vision_size(
                image_mm_kwargs,
                default_size=image_processor.size,
            )

            max_pixels = size["longest_edge"]

        unit = patch_size * merge_size
        max_seq_len = max_pixels // (unit * unit)

        def closest_factor_pair(n: int) -> tuple[int, int]:
            # left <= right
            for d in range(math.isqrt(n), 0, -1):
                if n % d == 0:
                    return d, n // d
            return 1, n

        height_factor, width_factor = 1, max_seq_len
        for seq_len in range(max_seq_len, 0, -1):
            height_factor, width_factor = closest_factor_pair(seq_len)
            if width_factor / height_factor <= 200:
                break

        return ImageSize(width=unit * width_factor, height=unit * height_factor)

    def _get_video_size_with_most_features(self, use_hints: bool = True) -> ImageSize:
        video_options = self.ctx.get_mm_config().limit_per_prompt.get("video")
        if not self._get_video_do_resize() or (
            use_hints
            and video_options
            and (video_options.width or video_options.height)
            and dict(self._get_video_default_size())
            == dict(self.get_image_processor().size)
        ):
            return self.get_image_size_with_most_features()
        merged_mm_kwargs = self._merge_and_resolve_mm_processor_kwargs({})
        size = self._get_vision_size(
            merged_mm_kwargs.get("videos_kwargs", {}),
            default_size=self._get_video_default_size(),
        )
        return self.get_image_size_with_most_features(max_pixels=size["longest_edge"])

    def _get_video_default_size(self) -> Mapping[str, int]:
        video_processor = getattr(self.get_hf_processor(), "video_processor", None)
        if video_processor is None:
            return self.get_image_processor().size
        return video_processor.size

    def _get_video_do_resize(self) -> bool:
        video_processor = getattr(
            self.get_hf_processor(), "video_processor", self.get_image_processor()
        )
        videos_kwargs = self._merge_and_resolve_mm_processor_kwargs({}).get(
            "videos_kwargs", {}
        )
        return bool(videos_kwargs.get("do_resize", video_processor.do_resize))

    def get_max_image_tokens(self) -> int:
        image_processor = self.get_image_processor()
        target_width, target_height = self.get_image_size_with_most_features()

        return self.get_num_image_tokens(
            image_width=target_width,
            image_height=target_height,
            image_processor=image_processor,
            mm_kwargs={},
        )

    def _get_max_video_frames(self, max_tokens: int, start_num_frames: int = 1) -> int:
        image_processor = self.get_image_processor()
        target_width, target_height = self.get_image_size_with_most_features()

        num_frames = start_num_frames

        while True:
            next_num_frames = num_frames + 1
            next_max_tokens = self.get_num_video_tokens(
                image_width=target_width,
                image_height=target_height,
                num_frames=next_num_frames,
                image_processor=image_processor,
                mm_kwargs={},
            )

            if next_max_tokens > max_tokens:
                break

            num_frames = next_num_frames

        return num_frames

    def _get_max_video_frames_for_size(
        self, size: ImageSize, max_tokens: int, do_resize: bool = True
    ) -> int:
        image_processor = self.get_image_processor()
        target_width, target_height = size

        num_frames = 1

        while True:
            next_num_frames = num_frames + 1
            _, next_max_tokens = self._get_vision_info(
                image_width=target_width,
                image_height=target_height,
                num_frames=next_num_frames,
                do_resize=do_resize,
                image_processor=image_processor,
                mm_kwargs={},
                modality="video",
            )

            if next_max_tokens > max_tokens:
                break

            num_frames = next_num_frames

        return num_frames

    def get_num_frames_with_most_features(
        self,
        seq_len: int,
        num_videos: int,
        max_frames_per_video: int = _MAX_FRAMES_PER_VIDEO,
    ) -> int:
        max_total_frames = self._get_max_video_frames(seq_len)
        max_frames_per_video = min(
            max_total_frames // max(num_videos, 1), max_frames_per_video
        )

        return max(max_frames_per_video, 1)

    def get_video_size_and_frames_with_most_features(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        *,
        use_hints: bool = True,
        use_pruning: bool = True,
    ) -> tuple[ImageSize, int]:
        vision_config = self.get_hf_config().vision_config
        unit = vision_config.patch_size * vision_config.spatial_merge_size
        temporal_patch_size = vision_config.temporal_patch_size
        image_processor = self.get_image_processor()
        do_resize = self._get_video_do_resize()

        def num_tokens(size: ImageSize, num_frames: int) -> int:
            _, tokens = self._get_vision_info(
                image_width=size.width,
                image_height=size.height,
                num_frames=num_frames,
                do_resize=do_resize,
                image_processor=image_processor,
                mm_kwargs={},
                modality="video",
            )
            return tokens

        mm_config = self.ctx.get_mm_config()
        video_options = mm_config.limit_per_prompt.get("video")
        split_defaults = dict(self._get_video_default_size()) != dict(
            image_processor.size
        )

        def frames_on_canvas(
            frame_size: ImageSize, do_resize: bool = True
        ) -> tuple[ImageSize, int]:
            num_frames = self._get_max_video_frames_for_size(
                frame_size, seq_len, do_resize=do_resize
            )
            num_frames //= max(mm_counts.get("video", 0), 1)
            return frame_size, max(min(num_frames, _MAX_FRAMES_PER_VIDEO), 1)

        def frames_on_smaller_canvas() -> tuple[ImageSize, int]:
            return frames_on_canvas(
                min(
                    self.get_image_size_with_most_features(),
                    self._get_video_size_with_most_features(),
                    key=lambda size: (size.width // unit) * (size.height // unit),
                )
            )

        if (
            use_hints
            and video_options
            and (video_options.width or video_options.height)
        ):
            image_size = self.get_image_size_with_most_features()
            if self._get_video_do_resize():
                _, num_frames = frames_on_smaller_canvas()
            else:
                _, num_frames = frames_on_canvas(image_size, do_resize=False)
            return image_size, num_frames

        max_size = self._get_video_size_with_most_features()
        _, max_size_frames = frames_on_canvas(max_size, do_resize=do_resize)
        video_tokens = seq_len // max(mm_counts.get("video", 0), 1)
        video_processor = getattr(self.get_hf_processor(), "video_processor", None)
        videos_kwargs = self._merge_and_resolve_mm_processor_kwargs({}).get(
            "videos_kwargs", {}
        )
        cap_enabled = videos_kwargs.get(
            "cap_pixels_per_frame",
            getattr(video_processor, "cap_pixels_per_frame", None),
        )
        if cap_enabled and video_processor is not None:
            # Mirrors HF `Qwen2VLVideoProcessor.resize`: a video never exceeds 90%
            # of max_video_tokens (read from the instance), so a larger dummy
            # video would over-reserve activation memory.
            max_pixels = int(video_processor.max_video_tokens * unit * unit * 0.9)
            video_tokens = min(video_tokens, max_pixels // (unit * unit))
        if self._keeps_full_size_pruned_video():
            return max_size, max_size_frames

        pruning_rate = self.get_video_pruning_rate() if use_pruning else None

        def admitted_tokens(size: ImageSize, num_frames: int) -> int:
            if pruning_rate is None:
                return num_tokens(size, num_frames)
            return self._get_num_retained_video_tokens(size, num_frames)

        def max_step_tokens_for(num_steps: int) -> int:
            if pruning_rate is None:
                return video_tokens // num_steps
            step_tokens = min(
                video_tokens, int(video_tokens / (num_steps * (1 - pruning_rate))) + 1
            )
            while (
                compute_retained_tokens_count(step_tokens, num_steps, pruning_rate)
                > video_tokens
            ):
                step_tokens -= 1
            return step_tokens

        max_frames = _MAX_FRAMES_PER_VIDEO
        max_step_tokens = num_tokens(max_size, temporal_patch_size)
        min_step_tokens = num_tokens(ImageSize(unit, unit), temporal_patch_size)

        if split_defaults:
            merged_mm_kwargs = self._merge_and_resolve_mm_processor_kwargs({})
            image_size = self.get_image_size_with_most_features(
                max_pixels=self._get_vision_size(
                    merged_mm_kwargs.get("videos_kwargs", {}),
                    default_size=image_processor.size,
                )["longest_edge"]
            )
            image_tokens = (
                (image_size.width // unit)
                * (image_size.height // unit)
                * cdiv(_MAX_FRAMES_PER_VIDEO, temporal_patch_size)
            )
            max_frames = max(
                _MAX_FRAMES_PER_VIDEO,
                cdiv(image_tokens, max_step_tokens) * temporal_patch_size,
            )
        if pruning_rate is not None:
            main_tokens = num_tokens(
                self.get_image_size_with_most_features(),
                self.get_num_frames_with_most_features(
                    seq_len, mm_counts.get("video", 0)
                ),
            )
            max_steps = min(
                cdiv(main_tokens, min(video_tokens, max_step_tokens)),
                math.ceil(1 / (1 - pruning_rate)),
            )
            max_frames = max(max_frames, max_steps * temporal_patch_size)
        if use_hints and video_options and video_options.num_frames:
            max_frames = min(max_frames, video_options.num_frames)

        best = (max_size, max_size_frames)
        if admitted_tokens(*best) > video_tokens:
            best = frames_on_smaller_canvas()
        best_tokens = num_tokens(*best)
        if admitted_tokens(*best) > video_tokens:
            best_tokens = 0
        for num_steps in range(1, cdiv(max_frames, temporal_patch_size) + 1):
            step_tokens = min(max_step_tokens_for(num_steps), max_step_tokens)
            if step_tokens < min_step_tokens:
                break
            size = self.get_image_size_with_most_features(
                max_pixels=step_tokens * unit * unit
            )
            num_frames = num_steps * temporal_patch_size
            tokens = num_tokens(size, num_frames)
            if best_tokens < tokens and admitted_tokens(size, num_frames) <= (
                video_tokens
            ):
                best, best_tokens = (size, num_frames), tokens
        return best

    def _keeps_full_size_pruned_video(self) -> bool:
        return (
            self.ctx.get_mm_config().is_multimodal_pruning_enabled()
            and dict(self._get_video_default_size())
            == dict(self.get_image_processor().size)
            and self._get_video_size_with_most_features(use_hints=False)
            == self.get_image_size_with_most_features()
        )

    def get_video_pruning_rate(self) -> float | None:
        return None

    def _get_num_retained_video_tokens(self, size: ImageSize, num_frames: int) -> int:
        _, tokens = self._get_vision_info(
            image_width=size.width,
            image_height=size.height,
            num_frames=num_frames,
            do_resize=self._get_video_do_resize(),
            image_processor=self.get_image_processor(),
            mm_kwargs={},
            modality="video",
        )
        num_groups = max(
            cdiv(num_frames, self.get_hf_config().vision_config.temporal_patch_size), 1
        )
        pruning_rate = self.get_video_pruning_rate()
        if pruning_rate is None:
            return tokens
        return compute_retained_tokens_count(
            tokens // num_groups, num_groups, pruning_rate
        )

    def get_max_video_tokens(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> int:
        image_processor = self.get_image_processor()
        do_resize = self._get_video_do_resize()

        def num_tokens(size: ImageSize, num_frames: int) -> int:
            _, tokens = self._get_vision_info(
                image_width=size.width,
                image_height=size.height,
                num_frames=num_frames,
                do_resize=do_resize,
                image_processor=image_processor,
                mm_kwargs={},
                modality="video",
            )
            return tokens

        max_size, max_frames = self.get_video_size_and_frames_with_most_features(
            seq_len, mm_counts, use_hints=False
        )
        max_tokens = num_tokens(max_size, max_frames)
        if self.get_video_pruning_rate() is not None and not (
            self._keeps_full_size_pruned_video()
        ):
            max_tokens = max(
                num_tokens(
                    *self.get_video_size_and_frames_with_most_features(
                        seq_len, mm_counts, use_hints=False, use_pruning=False
                    )
                ),
                self._get_num_retained_video_tokens(max_size, max_frames),
            )
        video_options = self.ctx.get_mm_config().limit_per_prompt.get("video")
        if video_options and (video_options.width or video_options.height):
            size, num_frames = self.get_video_size_and_frames_with_most_features(
                seq_len, mm_counts
            )
            if dict(self._get_video_default_size()) == dict(image_processor.size):
                max_tokens = min(max_tokens, num_tokens(size, num_frames))
            dummy_size = ImageSize(
                width=min(size.width, video_options.width or size.width),
                height=min(size.height, video_options.height or size.height),
            )
            dummy_frames = min(num_frames, video_options.num_frames or num_frames)
            _, dummy_tokens = self._get_vision_info(
                image_width=dummy_size.width,
                image_height=dummy_size.height,
                num_frames=dummy_frames,
                do_resize=self._get_video_do_resize(),
                image_processor=image_processor,
                mm_kwargs={},
                modality="video",
            )
            max_tokens = max(max_tokens, dummy_tokens)
        return max_tokens


class Qwen2VLDummyInputsBuilder(BaseDummyInputsBuilder[Qwen2VLProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_images = mm_counts.get("image", 0)
        num_videos = mm_counts.get("video", 0)

        hf_processor = self.info.get_hf_processor()
        image_token: str = hf_processor.image_token
        video_token: str = hf_processor.video_token

        return image_token * num_images + video_token * num_videos

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        target_width, target_height = self.info.get_image_size_with_most_features()
        video_size, target_num_frames = (
            self.info.get_video_size_and_frames_with_most_features(seq_len, mm_counts)
        )

        return {
            "image": self._get_dummy_images(
                width=target_width,
                height=target_height,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            ),
            "video": self._get_dummy_videos(
                width=video_size.width,
                height=video_size.height,
                num_frames=target_num_frames,
                num_videos=mm_counts.get("video", 0),
                overrides=mm_options.get("video"),
            ),
        }


# Models whose image grids match the HF processor when computed from the image size.
# Other models reuse these processor classes and are not covered.
_METADATA_ONLY_MODEL_TYPES = frozenset(
    {"qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe"}
)
# `do_normalize` and `do_rescale` are set by vLLM for device normalization.
# Any other image option, including size ones, goes through the HF processor.
# Transformers versions resolve call-time size options differently.
_METADATA_ONLY_KWARGS = frozenset({"do_normalize", "do_rescale"})


# Probe results per image processor, keyed by the request's image options.
# Saved settings do not change after loading, so one probe per option set is enough.
# Concurrent first calls may both probe, which only repeats the same result.
_PROBE_RESULTS: weakref.WeakKeyDictionary[Any, dict[tuple, bool]] = (
    weakref.WeakKeyDictionary()
)


def _hf_accepts_saved_settings(
    image_processor: Any, images_kwargs: Mapping[str, object], side: int
) -> bool:
    key = (side, tuple(sorted(images_kwargs.items())))
    results = _PROBE_RESULTS.setdefault(image_processor, {})
    if key not in results:
        results[key] = _probe_saved_settings(image_processor, images_kwargs, side)
    return results[key]


def _probe_saved_settings(
    image_processor: Any, images_kwargs: Mapping[str, object], side: int
) -> bool:
    # HF checks saved settings, such as the mean and rescale factor, as it transforms.
    # A tiny image runs the same checks, so they need not be mirrored here.
    probe = Image.new("RGB", (side, side))
    try:
        image_processor(images=[probe], return_tensors="pt", **images_kwargs)
    except Exception:
        return False
    return True


def image_grids_from_sizes(
    info: Qwen2VLProcessingInfo,
    mm_items: MultiModalDataItems,
    hf_kwargs: Mapping[str, object],
    mm_uuids: MultiModalUUIDItems | None = None,
) -> BatchFeature | None:
    """Compute `image_grid_thw` from image sizes, without the pixel transform.

    Returns `None` when the full HF processor is needed: other models or
    modalities, image embeddings, array or tensor images, empty images, images
    sent only by UUID, any image option such as `max_pixels`, or an image
    processor that does not resize, patchifies differently from the vision
    config, or has a saved setting that HF would reject.
    """
    if info.get_hf_config().model_type not in _METADATA_ONLY_MODEL_TYPES:
        return None
    if set(mm_items) != {"image"}:
        return None
    items = mm_items["image"]
    images = [items.get(idx) for idx in range(len(items))]
    if not images:
        return None

    # With a cache, a UUID may be reused later without the image.
    # That needs a cache entry, which only the full path creates.
    if mm_uuids is not None and any(
        uuid is not None for uuid in mm_uuids.get("image") or ()
    ):
        return None
    # HF may read an array or tensor as CHW where vLLM reads HWC.
    # Image embeddings, and images sent only by UUID, are not PIL images either.
    if not all(isinstance(image, Image.Image) for image in images):
        return None

    try:
        merged_kwargs = info._merge_and_resolve_mm_processor_kwargs(hf_kwargs)
        mm_config = info.ctx.model_config.get_multimodal_config()
        flat_keys = {
            key
            for key, value in mm_config.merge_mm_processor_kwargs(hf_kwargs).items()
            if not isinstance(value, Mapping)
        }
        hf_call_kwargs = info.ctx.get_merged_mm_kwargs(hf_kwargs)
    except Exception:
        # Let the HF processor path report malformed options.
        return None
    # The HF call drops a flat option that any scope also sets, so its images may
    # see different options from the ones resolved above.
    if flat_keys - set(hf_call_kwargs):
        return None
    # Other scopes, such as `common_kwargs`, may also reach the image processor.
    if set(merged_kwargs) - {"images_kwargs", "videos_kwargs"}:
        return None
    # The HF processor validates every scope's values, even without videos.
    for scope_kwargs in merged_kwargs.values():
        if (
            not isinstance(scope_kwargs, Mapping)
            or set(scope_kwargs) - _METADATA_ONLY_KWARGS
            or not all(isinstance(value, bool) for value in scope_kwargs.values())
        ):
            return None

    vision_config = info.get_hf_config().vision_config
    patch_size = vision_config.patch_size
    image_processor = info.get_image_processor()
    # The grid assumes the processor resizes and patchifies like the vision config.
    # A saved channel layout can make HF read the image dimensions differently.
    # Without RGB conversion, HF rejects images that are not RGB.
    if (
        not getattr(image_processor, "do_resize", True)
        or not getattr(image_processor, "do_convert_rgb", True)
        or getattr(image_processor, "input_data_format", None) is not None
        or getattr(image_processor, "patch_size", patch_size) != patch_size
        or getattr(image_processor, "merge_size", vision_config.spatial_merge_size)
        != vision_config.spatial_merge_size
    ):
        return None
    # A saved setting that HF would reject must still reach its error.
    if not _hf_accepts_saved_settings(
        image_processor,
        merged_kwargs.get("images_kwargs") or {},
        patch_size * vision_config.spatial_merge_size,
    ):
        return None
    grids = []
    for image in images:
        # The resize math divides by the image sides, so an empty image goes to HF.
        if image.width == 0 or image.height == 0:
            return None
        try:
            resized, _ = info._get_vision_info(
                image_width=image.width,
                image_height=image.height,
                image_processor=image_processor,
                mm_kwargs=hf_kwargs,
                modality="image",
            )
        except ValueError:
            # Let the HF processor raise its own error.
            return None
        grids.append([1, resized.height // patch_size, resized.width // patch_size])

    return BatchFeature({"image_grid_thw": torch.tensor(grids, dtype=torch.long)})


class Qwen2VLMultiModalProcessor(BaseMultiModalProcessor[Qwen2VLProcessingInfo]):
    def _apply_hf_processor_metadata_only(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
        mm_uuids: MultiModalUUIDItems | None,
    ) -> BatchFeature | None:
        return image_grids_from_sizes(self.info, mm_items, hf_kwargs, mm_uuids)

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        hf_processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        image_processor = self.info.get_image_processor(**hf_processor_mm_kwargs)
        tokenizer = self.info.get_tokenizer()
        vocab = tokenizer.get_vocab()

        placeholder = {
            "image": vocab[hf_processor.image_token],
            "video": vocab[hf_processor.video_token],
        }

        merge_length = image_processor.merge_size**2

        def get_replacement_qwen2vl(item_idx: int, modality: str):
            out_item = out_mm_kwargs[modality][item_idx]
            grid_thw = out_item[f"{modality}_grid_thw"].data
            assert isinstance(grid_thw, torch.Tensor)

            num_tokens = int(grid_thw.prod()) // merge_length
            return [placeholder[modality]] * num_tokens

        return [
            PromptReplacement(
                modality=modality,
                target=[placeholder[modality]],
                replacement=partial(get_replacement_qwen2vl, modality=modality),
            )
            for modality in ("image", "video")
        ]

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return _create_qwen2vl_field_factory(
            self.info.get_hf_config().vision_config.spatial_merge_size
        )(hf_inputs)


class Qwen2VLFeatureProcessor(Qwen2VLMultiModalProcessor):
    """Validate preprocessed image geometry for Qwen2-VL and Qwen2.5-VL."""

    def validate_preprocessed_item(
        self,
        modality: str,
        item: MultiModalKwargsItem,
        *,
        placeholder_length: int,
        metadata_only: bool,
        allow_metadata_only: bool,
    ) -> None:
        super().validate_preprocessed_item(
            modality,
            item,
            placeholder_length=placeholder_length,
            metadata_only=metadata_only,
            allow_metadata_only=allow_metadata_only,
        )
        if modality != "image":
            return

        grid_elem = item.get("image_grid_thw")
        if (
            grid_elem is None
            or not isinstance(grid_elem.field, MultiModalBatchedField)
            or not isinstance(grid := grid_elem.data, torch.Tensor)
            or grid.shape != (3,)
            or grid.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "image_grid_thw must be a batched integer tensor of size 3"
            )

        config = self.info.get_hf_config()
        vision = config.vision_config
        merge_size = vision.spatial_merge_size
        t, h, w = grid.tolist()
        if t != 1 or min(h, w) <= 0 or h % merge_size or w % merge_size:
            raise ValueError("image_grid_thw has invalid patch dimensions")

        patches = t * h * w
        embeds = patches // merge_size**2
        if placeholder_length != embeds:
            raise ValueError(
                "image_grid_thw does not match the image placeholder length"
            )

        keys = item.keys()
        if keys == {"image_grid_thw"} and metadata_only and allow_metadata_only:
            return
        if keys == {"image_grid_thw", "pixel_values"}:
            pixel_width = (
                vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
            )
            key, shape = "pixel_values", (patches, pixel_width)
        elif keys == {"image_grid_thw", "image_embeds"}:
            key, shape = "image_embeds", (embeds, config.get_text_config().hidden_size)
        else:
            raise ValueError("Image features require pixel_values or image_embeds")

        elem = item[key]
        if (
            not isinstance(elem.field, MultiModalFlatField)
            or elem.field.dim != 0
            or not isinstance(elem.data, torch.Tensor)
            or elem.data.shape != shape
        ):
            raise ValueError(
                f"{key} must be a tensor of shape {shape} matching the grid"
            )


@MULTIMODAL_REGISTRY.register_processor(
    Qwen2VLFeatureProcessor,
    info=Qwen2VLProcessingInfo,
    dummy_inputs=Qwen2VLDummyInputsBuilder,
)
class Qwen2VLForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsLoRA,
    SupportsPP,
    SupportsMRoPE,
    Qwen2VLEncoderCudaGraphMixin,
):
    # To ensure correct weight loading and mapping.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            # mapping for new names in checkpoint saved after transformers v4.52
            "model.language_model.": "language_model.model.",
            "model.visual.": "visual.",
            # mapping for original checkpoint
            "lm_head.": "language_model.lm_head.",
            "model.": "language_model.model.",
        }
    )

    supports_encoder_tp_data = True
    supports_mm_device_do_normalize = True
    supports_tower_connector_lora = True

    def iter_mm_grid_thw(
        self, mm_features: list[MultiModalFeatureSpec]
    ) -> Iterator[tuple[int, int, int, int, float]]:
        """Iterate over multimodal features and yield grid information.

        Args:
            mm_features: List of multimodal feature specifications

        Yields:
            Tuple of (offset, grid_t, grid_h, grid_w, t_factor) for each frame/image

        """
        spatial_merge_size = self.config.vision_config.spatial_merge_size
        tokens_per_second = getattr(self.config.vision_config, "tokens_per_second", 1.0)
        for mm_feature in sorted(mm_features, key=lambda f: f.mm_position.offset):
            offset = mm_feature.mm_position.offset
            data = mm_feature.data
            assert data is not None
            if mm_feature.modality == "image":
                image_grid_thw = data["image_grid_thw"]
                assert isinstance(image_grid_thw.data, torch.Tensor)
                t, h, w = image_grid_thw.data.tolist()
                assert t == 1, f"Image must have 1 frame, got {t}"
                yield offset, 1, h // spatial_merge_size, w // spatial_merge_size, 1.0
            elif mm_feature.modality == "video":
                video_grid_thw = data["video_grid_thw"]
                assert isinstance(video_grid_thw.data, torch.Tensor)
                t, h, w = video_grid_thw.data.tolist()
                second_per_grid_ts = 1.0
                second_per_grid_ts_field = data.get("second_per_grid_ts")
                if second_per_grid_ts_field is not None:
                    assert isinstance(second_per_grid_ts_field.data, torch.Tensor)
                    second_per_grid_ts = second_per_grid_ts_field.data.item()
                t_factor = second_per_grid_ts * tokens_per_second
                yield (
                    offset,
                    t,
                    h // spatial_merge_size,
                    w // spatial_merge_size,
                    t_factor,
                )
            else:
                raise ValueError(f"Unsupported modality: {mm_feature.modality}")

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        llm_pos_ids_list: list = []
        st = 0

        for (
            offset,
            llm_grid_t,
            llm_grid_h,
            llm_grid_w,
            t_factor,
        ) in self.iter_mm_grid_thw(mm_features):
            text_len = offset - st
            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
            llm_pos_ids_list.append(
                np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx
            )

            grid_indices = np.indices((llm_grid_t, llm_grid_h, llm_grid_w))
            if t_factor != 1.0:
                grid_indices[0] = (grid_indices[0] * t_factor).astype(np.int64)
            llm_pos_ids_list.append(grid_indices.reshape(3, -1) + text_len + st_idx)
            st = offset + llm_grid_t * llm_grid_h * llm_grid_w

        if st < len(input_tokens):
            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
            text_len = len(input_tokens) - st
            llm_pos_ids_list.append(
                np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx
            )

        llm_positions = np.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)
        mrope_position_delta = (llm_positions.max() + 1 - len(input_tokens)).item()

        return torch.from_numpy(llm_positions), mrope_position_delta

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return "<|vision_start|><|image_pad|><|vision_end|>"
        if modality.startswith("video"):
            return "<|vision_start|><|video_pad|><|vision_end|>"

        raise ValueError("Only image or video modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config: Qwen2VLConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.get_multimodal_config()
        self.model_config = vllm_config.model_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self.config = config
        self.multimodal_config = multimodal_config

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen2VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["Qwen2ForCausalLM"],
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def _parse_and_validate_image_input(
        self, **kwargs: object
    ) -> Qwen2VLImageInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        image_embeds = kwargs.pop("image_embeds", None)
        image_grid_thw = kwargs.pop("image_grid_thw", None)

        if pixel_values is None and image_embeds is None:
            return None

        if pixel_values is not None:
            return Qwen2VLImagePixelInputs(
                type="pixel_values",
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )

        else:
            return Qwen2VLImageEmbeddingInputs(
                type="image_embeds",
                image_embeds=image_embeds,
                image_grid_thw=image_grid_thw,
            )

    def _parse_and_validate_video_input(
        self, **kwargs: object
    ) -> Qwen2VLVideoInputs | None:
        pixel_values_videos = kwargs.pop("pixel_values_videos", None)
        video_embeds = kwargs.pop("video_embeds", None)
        video_grid_thw = kwargs.pop("video_grid_thw", None)

        if pixel_values_videos is None and video_embeds is None:
            return None

        if pixel_values_videos is not None:
            return Qwen2VLVideoPixelInputs(
                type="pixel_values_videos",
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
            )

        else:
            return Qwen2VLVideoEmbeddingInputs(
                type="video_embeds",
                video_embeds=video_embeds,
                video_grid_thw=video_grid_thw,
            )

    def _process_image_input(
        self, image_input: Qwen2VLImageInputs
    ) -> tuple[torch.Tensor, ...]:
        grid_thw = image_input["image_grid_thw"]
        assert grid_thw.ndim == 2

        if image_input["type"] == "image_embeds":
            image_embeds = image_input["image_embeds"].type(self.visual.dtype)
        else:
            pixel_values = image_input["pixel_values"]

            if self.use_data_parallel:
                return run_dp_sharded_mrope_vision_model(
                    self.visual,
                    pixel_values,
                    grid_thw.tolist(),
                    rope_type="rope_3d",
                )
            else:
                image_embeds = self.visual(pixel_values, grid_thw=grid_thw)

        # Split concatenated embeddings for each image item.
        merge_size = self.visual.spatial_merge_size
        sizes = (grid_thw.prod(-1) // merge_size // merge_size).tolist()
        return image_embeds.split(sizes)

    def _process_video_input(
        self, video_input: Qwen2VLVideoInputs
    ) -> tuple[torch.Tensor, ...]:
        grid_thw = video_input["video_grid_thw"]
        assert grid_thw.ndim == 2

        if video_input["type"] == "video_embeds":
            video_embeds = video_input["video_embeds"].type(self.visual.dtype)
        else:
            pixel_values_videos = video_input["pixel_values_videos"]
            if self.use_data_parallel:
                return run_dp_sharded_mrope_vision_model(
                    self.visual,
                    pixel_values_videos,
                    grid_thw.tolist(),
                    rope_type="rope_3d",
                )
            else:
                video_embeds = self.visual(pixel_values_videos, grid_thw=grid_thw)

        # Split concatenated embeddings for each video item.
        merge_size = self.visual.spatial_merge_size
        sizes = (grid_thw.prod(-1) // merge_size // merge_size).tolist()
        return video_embeds.split(sizes)

    def _parse_and_validate_multimodal_inputs(self, **kwargs: object) -> dict:
        modalities: dict[str, Qwen2VLImageInputs | Qwen2VLVideoInputs | None] = {}

        # Preserve the order of modalities if there are multiple of them
        # from the order of kwargs.
        for input_key in kwargs:
            if (
                input_key in ("pixel_values", "image_embeds")
                and "images" not in modalities
            ):
                modalities["images"] = self._parse_and_validate_image_input(**kwargs)
            if (
                input_key in ("pixel_values_videos", "video_embeds")
                and "videos" not in modalities
            ):
                modalities["videos"] = self._parse_and_validate_video_input(**kwargs)

        return modalities

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        modalities = self._parse_and_validate_multimodal_inputs(**kwargs)
        if not modalities:
            return []

        # The result multimodal_embeddings is tuple of tensors, with each
        # tensor correspoending to a multimodal data item (image or video).
        multimodal_embeddings: tuple[torch.Tensor, ...] = ()

        # NOTE: It is important to iterate over the keys in this dictionary
        # to preserve the order of the modalities.
        for modality in modalities:
            if modality == "images":
                image_input = modalities["images"]
                image_embeddings = self._process_image_input(image_input)
                multimodal_embeddings += tuple(image_embeddings)
            if modality == "videos":
                video_input = modalities["videos"]
                video_embeddings = self._process_video_input(video_input)
                multimodal_embeddings += tuple(video_embeddings)

        return multimodal_embeddings

    # -- SupportsEncoderCudaGraph protocol methods --

    def get_encoder_cudagraph_config(self):
        from vllm.v1.worker.encoder_cudagraph_defs import (
            EncoderCudaGraphConfig,
        )

        max_frames = self.get_max_frames_per_video()
        return EncoderCudaGraphConfig(
            modalities=["image", "video"],
            buffer_keys=[
                "pixel_values",
                "rotary_pos_emb_cos",
                "rotary_pos_emb_sin",
                "cu_seqlens",
                "max_seqlen",
            ],
            out_hidden_size=self.visual.out_hidden_size,
            max_frames_per_video=max_frames,
        )

    def get_input_modality(self, mm_kwargs: dict[str, Any]) -> str:
        if "image_grid_thw" in mm_kwargs:
            return "image"
        return "video"

    def get_max_frames_per_video(self) -> int:
        mm_registry = MULTIMODAL_REGISTRY
        info = mm_registry.get_processing_info(self.model_config)
        assert isinstance(info, Qwen2VLProcessingInfo)
        max_frames_per_video = info.get_num_frames_with_most_features(
            seq_len=self.model_config.max_model_len,
            num_videos=self.multimodal_config.get_limit_per_prompt("video"),
        )
        return max_frames_per_video

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        """Run forward pass for Qwen2-VL.

        Args:
            input_ids: Flattened (concatenated) input_ids corresponding to a
                batch.
            positions: Flattened (concatenated) position ids corresponding to a
                batch.
                **NOTE**: If mrope is enabled (default setting for Qwen2-VL
                opensource models), the shape will be `(3, seq_len)`,
                otherwise it will be `(seq_len,)`.
            intermediate_tensors: Intermediate tensors from prior forward pass.
            inputs_embeds: Optional tensor of input embeddings.
            **kwargs: Multimodal inputs for this batch, forwarded to the
                multimodal embedding path.

        """
        if intermediate_tensors is not None:
            inputs_embeds = None

        hidden_states = self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def get_mm_mapping(self) -> MultiModelKeys:
        """Get the module prefix in multimodal models."""
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="visual.merger.",
            tower_model="visual.",
        )

    def get_mm_lora_token_counts(
        self,
        *,
        modality: str,
        mm_kwargs: MultiModalKwargsItem | None,
        num_mm_embeds: int,
    ) -> tuple[int, int | None]:
        del modality, mm_kwargs
        hf_config = self.config
        vision_config = hf_config.vision_config
        merge_size = vision_config.spatial_merge_size
        return num_mm_embeds * merge_size**2, num_mm_embeds
