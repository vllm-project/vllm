# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from functools import partial
from typing import Annotated, Any, Literal

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from transformers import (
    AutoModel,
    BaseImageProcessor,
    BatchFeature,
    PaddleOCRTextConfig,
    PaddleOCRTextModel,
    PreTrainedConfig,
)
from transformers.activations import GELUActivation
from transformers.image_utils import ChannelDimension
from transformers.utils import torch_int

from vllm import _custom_ops as ops
from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.distributed import parallel_state
from vllm.distributed import utils as dist_utils
from vllm.inputs import MultiModalDataDict
from vllm.model_executor.layers.attention import (
    MMEncoderAttention,
)
from vllm.model_executor.layers.conv import Conv2dLayer
from vllm.model_executor.layers.layernorm import LayerNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding.common import (
    ApplyRotaryEmb,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItem,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import (
    ImageProcessorItems,
    ImageSize,
    MultiModalDataItems,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.processor import cached_image_processor_from_config
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphReplayBuffers,
)
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.states import RequestState

from .encoder_cudagraph_utils import Qwen2VLEncoderCudaGraphMixin
from .interfaces import (
    MultiModalEmbeddings,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsMultiModal,
)
from .kimi_k25_vit import build_image_merge_gather_idx
from .module_mapping import MultiModelKeys
from .siglip import SiglipMLP
from .transformers.base import Base as TransformersBase
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)
from .vision import get_vit_attn_backend

_CUDAGRAPH_ATTN_BACKENDS = {
    AttentionBackendEnum.FLASH_ATTN,
    AttentionBackendEnum.ROCM_AITER_FA,
    AttentionBackendEnum.TRITON_ATTN,
}
# Matches the shipped PaddleOCR-VL image processor default (188 tokens at 28x28).
_DEFAULT_MIN_PIXELS = 147384


def smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = 28 * 28 * 130,
    max_pixels: int = 28 * 28 * 1280,
):
    """Rescales the image so that the following conditions are met:

    1. Both dimensions (height and width) are divisible by 'factor'.

    2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].

    3. The aspect ratio of the image is maintained as closely as possible.

    """
    if height < factor:
        width = round((width * factor) / height)
        height = factor

    if width < factor:
        height = round((height * factor) / width)
        width = factor

    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, "
            f"got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


class PaddleOCRVLProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config()

    def get_hf_processor(self, **kwargs: object):
        return self.ctx.get_hf_processor(**kwargs)

    def get_image_processor(self, **kwargs: object):
        return self.get_hf_processor(**kwargs).image_processor

    def get_supported_mm_limits(self):
        return {"image": None}

    def get_num_image_tokens(
        self,
        *,
        image_width: int,
        image_height: int,
        image_processor: BaseImageProcessor,
        mm_kwargs: Mapping[str, object],
    ) -> int:
        hf_config = self.get_hf_config()
        vision_config = hf_config.vision_config
        patch_size = vision_config.patch_size
        merge_size = vision_config.spatial_merge_size

        if self.ctx.model_config.trust_remote_code:
            # Defined in HF Hub repo
            min_pixels_key = "min_pixels"
            max_pixels_key = "max_pixels"
        else:
            # Defined in Transformers library (requires v5.0 or above)
            min_pixels_key = "shortest_edge"
            max_pixels_key = "longest_edge"

        mm_kwargs = self.ctx.get_merged_mm_kwargs(mm_kwargs)
        size = image_processor.size
        if override_size := mm_kwargs.get("size"):
            size = size | override_size
        if (override_min_pixels := mm_kwargs.get("min_pixels")) is not None:
            size = size | {min_pixels_key: override_min_pixels}
        if (override_max_pixels := mm_kwargs.get("max_pixels")) is not None:
            size = size | {max_pixels_key: override_max_pixels}

        resized_height, resized_width = smart_resize(
            height=image_height,
            width=image_width,
            factor=patch_size * merge_size,
            min_pixels=size[min_pixels_key],
            max_pixels=size[max_pixels_key],
        )
        preprocessed_size = ImageSize(width=resized_width, height=resized_height)

        grid_t = 1
        grid_h = preprocessed_size.height // patch_size
        grid_w = preprocessed_size.width // patch_size

        num_patches = grid_t * grid_h * grid_w
        num_image_tokens = num_patches // (merge_size**2)

        return num_image_tokens

    def get_image_size_with_most_features(self) -> ImageSize:
        hf_config = self.get_hf_config()
        image_processor = self.get_image_processor()

        # See `smart_resize` for the calculation of the image size.
        merge_size = hf_config.vision_config.spatial_merge_size
        patch_size = hf_config.vision_config.patch_size
        factor = merge_size * patch_size
        if self.ctx.model_config.trust_remote_code:
            # Defined in HF Hub repo
            max_pixels = image_processor.max_pixels
        else:
            # Defined in Transformers library (requires v5.0 or above)
            max_pixels = image_processor.size.longest_edge
        max_num_tokens = max_pixels // (factor**2)
        # Find factors of max_num_tokens close to its square root
        # to create a dummy image with a reasonable aspect ratio.
        h_patches = int(math.sqrt(max_num_tokens))
        max_num_tokens -= max_num_tokens % h_patches
        w_patches = max_num_tokens // h_patches
        return ImageSize(height=h_patches * factor, width=w_patches * factor)


class PaddleOCRVLDummyInputsBuilder(BaseDummyInputsBuilder[PaddleOCRVLProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_images = mm_counts.get("image", 0)

        processor = self.info.get_hf_processor()
        image_token = processor.image_token

        return image_token * num_images

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        max_image_size = self.info.get_image_size_with_most_features()

        return {
            "image": self._get_dummy_images(
                width=max_image_size.width,
                height=max_image_size.height,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            )
        }


class PaddleOCRVLMultiModalProcessor(
    BaseMultiModalProcessor[PaddleOCRVLProcessingInfo]
):
    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        final_mm_kwargs = dict(hf_kwargs or {})
        final_mm_kwargs.setdefault("images_kwargs", {})
        # vLLM use PIL.Image, always set channel_last
        final_mm_kwargs["input_data_format"] = ChannelDimension.LAST
        return self.info.ctx.call_hf_processor(
            self.info.get_hf_processor(**final_mm_kwargs),
            hf_data,
            hf_kwargs,
        )

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        image_grid_thw = hf_inputs.get("image_grid_thw", torch.empty((0, 3)))
        image_grid_sizes = image_grid_thw.prod(-1)

        return dict(
            pixel_values=MultiModalFieldConfig.flat_from_sizes(
                "image", image_grid_sizes
            ),
            image_grid_thw=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
        )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        image_processor = self.info.get_image_processor(**hf_processor_mm_kwargs)
        hf_config = self.info.get_hf_config()
        image_token_id = hf_config.image_token_id

        def get_replacement(item_idx: int, image_processor):
            images = mm_items.get_items("image", ImageProcessorItems)

            image_size = images.get_image_size(item_idx)
            num_image_tokens = self.info.get_num_image_tokens(
                image_width=image_size.width,
                image_height=image_size.height,
                image_processor=image_processor,
                mm_kwargs=hf_processor_mm_kwargs,
            )

            return [image_token_id] * num_image_tokens

        return [
            PromptReplacement(
                modality="image",
                target=[image_token_id],
                replacement=partial(get_replacement, image_processor=image_processor),
            ),
        ]


class Projector(nn.Module):
    def __init__(
        self,
        text_config: PreTrainedConfig,
        vision_config: PreTrainedConfig,
        prefix: str = "",
    ):
        super().__init__()
        self.text_config = text_config
        self.vision_config = vision_config
        # Keep in sync with get_mm_lora_token_counts / processing (not hard-coded 2).
        merge = int(getattr(vision_config, "spatial_merge_size", 2))
        self.merge_kernel_size = (merge, merge)

        self.hidden_size = (
            self.vision_config.hidden_size
            * self.merge_kernel_size[0]
            * self.merge_kernel_size[1]
        )

        self.pre_norm = torch.nn.LayerNorm(self.vision_config.hidden_size, eps=1e-05)
        self.act = GELUActivation()
        # Parallel linears (not nn.Linear) so tower/connector LoRA can attach.
        # Leave unquantized (quant_config=None) to match the previous nn.Linear
        # projector; quantized checkpoints that never listed mlp_AR in ignore
        # lists would otherwise fail or change numerics.
        self.linear_1 = ColumnParallelLinear(
            self.hidden_size,
            self.hidden_size,
            bias=True,
            quant_config=None,
            prefix=maybe_prefix(prefix, "linear_1"),
        )
        self.linear_2 = RowParallelLinear(
            self.hidden_size,
            self.text_config.hidden_size,
            bias=True,
            quant_config=None,
            prefix=maybe_prefix(prefix, "linear_2"),
        )

    def forward(
        self,
        image_features: tuple[torch.Tensor, ...],
        image_grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        grids = [(int(t), int(h), int(w)) for t, h, w in image_grid_thw.tolist()]
        m1, m2 = self.merge_kernel_size
        packed = torch.cat(image_features, dim=0)
        merge_index = async_tensor_h2d(
            torch.from_numpy(
                build_image_merge_gather_idx(grids, self.merge_kernel_size)
            ),
            dtype=torch.int64,
            device=packed.device,
        )
        hidden_states = self.forward_packed(packed, merge_index)
        out_sizes = [t * (h // m1) * (w // m2) for t, h, w in grids]
        return hidden_states.split(out_sizes)

    def forward_packed(
        self,
        image_features: torch.Tensor,
        merge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Project packed vision features using a precomputed merge order."""
        x = self.pre_norm(image_features.reshape(-1, image_features.shape[-1]))
        x = x[merge_index].reshape(-1, self.hidden_size)
        x, _ = self.linear_1(x)
        x = self.act(x)
        x, _ = self.linear_2(x)
        return x


class PaddleOCRImagePixelInputs(TensorSchema):
    type: Literal["pixel_values"]
    pixel_values: Annotated[
        torch.Tensor,
        TensorShape("np", 3, "patch_size", "patch_size"),
    ]
    image_grid_thw: Annotated[
        torch.Tensor,
        TensorShape("bn", 3),
    ]


class SiglipVisionEmbeddings(nn.Module):
    def __init__(self, config: PreTrainedConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size

        self.patch_embedding = Conv2dLayer(
            in_channels=config.num_channels,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            padding="valid",
        )

        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches
        self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)

        self.register_buffer(
            "position_ids",
            torch.arange(self.num_positions).expand((1, -1)),
            persistent=False,
        )

    def interpolate_pos_encoding(
        self,
        embeddings: torch.Tensor,
        height: int,
        width: int,
        is_after_patchify: bool = False,
    ) -> torch.Tensor:
        num_positions = self.position_embedding.weight.shape[0]

        patch_pos_embed = self.position_embedding.weight.unsqueeze(0)

        dim = embeddings.shape[-1]

        if is_after_patchify:
            new_height = height
            new_width = width
        else:
            new_height = height // self.patch_size
            new_width = width // self.patch_size

        sqrt_num_positions = torch_int(num_positions**0.5)
        patch_pos_embed = patch_pos_embed.reshape(
            1, sqrt_num_positions, sqrt_num_positions, dim
        )
        patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2)

        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed,
            size=(new_height, new_width),
            mode="bilinear",
            align_corners=False,
        )

        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return patch_pos_embed

    def forward(
        self,
        pixel_values: torch.Tensor,
        pos_embeds: torch.Tensor,
    ) -> torch.Tensor:
        if pixel_values.dim() == 5:
            pixel_values = pixel_values.flatten(0, 1)
        elif pixel_values.dim() != 4:
            raise ValueError(
                "Unsupported pixel_values dimension:"
                f" {pixel_values.dim()}. Expected 4 or 5."
            )
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))
        embeddings = patch_embeds.flatten(-2).squeeze(-1)
        return (embeddings + pos_embeds).unsqueeze(0)


class SiglipAttention(nn.Module):
    """SigLIP vision attention adapted from Qwen2.5-VisionAttention."""

    def __init__(
        self,
        *,
        embed_dim: int,
        num_heads: int,
        projection_size: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        self.tp_size = parallel_state.get_tensor_model_parallel_world_size()
        self.tp_rank = parallel_state.get_tensor_model_parallel_rank()
        self.hidden_size_per_attention_head = dist_utils.divide(
            projection_size, num_heads
        )
        self.num_attention_heads_per_partition = dist_utils.divide(
            num_heads, self.tp_size
        )

        self.qkv_proj = QKVParallelLinear(
            hidden_size=embed_dim,
            head_size=self.hidden_size_per_attention_head,
            total_num_heads=num_heads,
            total_num_kv_heads=num_heads,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.out_proj = RowParallelLinear(
            input_size=projection_size,
            output_size=embed_dim,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )
        self.attn = MMEncoderAttention(
            num_heads=self.num_attention_heads_per_partition,
            head_size=self.hidden_size_per_attention_head,
            scale=self.hidden_size_per_attention_head**-0.5,
            prefix=f"{prefix}.attn",
        )
        self.apply_rotary_emb = ApplyRotaryEmb(
            enforce_enable=True,
            enable_fp32_compute=True,
        )

    def split_qkv(self, qkv: torch.Tensor) -> tuple[torch.Tensor, ...]:
        q, k, v = qkv.split([qkv.size(-1) // 3] * 3, dim=-1)
        return q, k, v

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None,
        max_seqlen: torch.Tensor | None,
        rope_positions: torch.Tensor | None = None,
        rope_cos_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Keep (b, s, d) into qkv_proj: dual-stream LoRA treats ndim=3 as
        # (batch, seq, hidden) and uses size(1) as num_tokens. Feeding
        # (s, b, d) would allocate a 1-token LoRA buffer when b==1.
        qkv, _ = self.qkv_proj(hidden_states)
        head_dim = self.hidden_size_per_attention_head
        if (
            rope_positions is not None
            and rope_cos_sin is not None
            and qkv.is_contiguous()
            and qkv.device == rope_cos_sin.device
            and qkv.dtype in (torch.bfloat16, torch.float16, torch.float32)
        ):
            q, k, v = self.split_qkv(qkv.squeeze(0))
            ops.rotary_embedding(rope_positions, q, k, head_dim, rope_cos_sin, True)
            rotary_pos_emb = None
        else:
            q, k, v = self.split_qkv(qkv)

        heads = self.num_attention_heads_per_partition
        shape = (*hidden_states.shape[:2], heads, head_dim)
        q, k, v = (t.view(shape) for t in (q, k, v))
        if rotary_pos_emb is not None:
            qk_concat = torch.cat([q, k], dim=0)
            qk_rotated = self.apply_rotary_emb(
                qk_concat,
                rotary_pos_emb.cos(),
                rotary_pos_emb.sin(),
            )
            q, k = torch.chunk(qk_rotated, 2, dim=0)

        context_layer = self.attn(
            query=q,
            key=k,
            value=v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        context_layer = rearrange(context_layer, "b s h d -> b s (h d)")

        output, _ = self.out_proj(context_layer)
        return output


class SigLIPRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.rope_init()

    def rope_init(self):
        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, self.dim, 2, dtype=torch.float) / self.dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        seq = torch.arange(
            seqlen,
            device=self.inv_freq.device,
            dtype=self.inv_freq.dtype,
        )
        freqs = torch.outer(seq, self.inv_freq)
        return freqs


class SiglipEncoderLayer(nn.Module):
    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.layer_norm1 = LayerNorm(
            self.embed_dim, eps=config.layer_norm_eps, enforce_enable=True
        )
        self.self_attn = SiglipAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_attention_heads,
            projection_size=config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.layer_norm2 = LayerNorm(
            self.embed_dim, eps=config.layer_norm_eps, enforce_enable=True
        )
        self.mlp = SiglipMLP(
            config,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None,
        max_seqlen: torch.Tensor | None,
        rope_positions: torch.Tensor | None = None,
        rope_cos_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states

        hidden_states = self.layer_norm1(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            cu_seqlens=cu_seqlens,
            rotary_pos_emb=rotary_pos_emb,
            max_seqlen=max_seqlen,
            rope_positions=rope_positions,
            rope_cos_sin=rope_cos_sin,
        )

        hidden_states, residual = self.layer_norm2(hidden_states, residual=residual)
        hidden_states = self.mlp(hidden_states)

        hidden_states = residual + hidden_states

        return hidden_states


class SiglipEncoder(nn.Module):
    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        embed_dim = config.hidden_size
        num_heads = config.num_attention_heads
        head_dim = embed_dim // num_heads

        self.attn_backend = get_vit_attn_backend(
            head_size=head_dim,
            dtype=torch.get_default_dtype(),
        )

        self.layers = nn.ModuleList(
            [
                SiglipEncoderLayer(
                    config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{layer_idx}",
                )
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.rotary_pos_emb = SigLIPRotaryEmbedding(head_dim // 2)
        self.use_packed_rope = current_platform.is_cuda() and self.attn_backend in (
            AttentionBackendEnum.FLASH_ATTN,
            AttentionBackendEnum.TRITON_ATTN,
            AttentionBackendEnum.TORCH_SDPA,
        )

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor,
        max_seqlen: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = inputs_embeds.device
        rope_positions = rope_cos_sin = None
        if (
            self.use_packed_rope
            and not torch.is_grad_enabled()
            and inputs_embeds.is_cuda
            and inputs_embeds.device == rotary_pos_emb.device
            and inputs_embeds.size(0) == 1
            and 0 < inputs_embeds.size(1) == rotary_pos_emb.size(0)
        ):
            # Match ApplyRotaryEmb: promote to FP32 after evaluating cos/sin.
            cos, sin = rotary_pos_emb.cos(), rotary_pos_emb.sin()
            rope_cos_sin = torch.cat((cos, sin), -1).float()
            rope_positions = torch.arange(rotary_pos_emb.size(0), device=device)

        hidden_states = inputs_embeds
        for encoder_layer in self.layers:
            hidden_states = encoder_layer(
                hidden_states,
                cu_seqlens=cu_seqlens,
                rotary_pos_emb=rotary_pos_emb,
                max_seqlen=max_seqlen,
                rope_positions=rope_positions,
                rope_cos_sin=rope_cos_sin,
            )
        return hidden_states


class SiglipVisionTransformer(nn.Module):
    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        embed_dim = config.hidden_size

        self.embeddings = SiglipVisionEmbeddings(config)
        self.encoder = SiglipEncoder(
            config,
            quant_config=quant_config,
            prefix=f"{prefix}.encoder",
        )
        self.post_layernorm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)

    def prepare_encoder_metadata(
        self,
        image_grid_thw: Sequence[Sequence[int]] | torch.Tensor,
        *,
        max_batch_size: int | None = None,
        max_seqlen_override: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """Precompute vision positional, attention, and merge metadata."""
        if device is None:
            device = self.embeddings.patch_embedding.weight.device
        if dtype is None:
            dtype = self.embeddings.patch_embedding.weight.dtype

        raw_grids = (
            image_grid_thw.tolist()
            if isinstance(image_grid_thw, torch.Tensor)
            else image_grid_thw
        )
        grids = [(int(t), int(h), int(w)) for t, h, w in raw_grids]
        dummy = torch.empty(
            (1, 1, self.embeddings.embed_dim), device=device, dtype=dtype
        )
        pos_embeds = torch.cat(
            [
                self.embeddings.interpolate_pos_encoding(dummy, h, w, True)
                .squeeze(0)
                .repeat(t, 1)
                for t, h, w in grids
            ],
            dim=0,
        ).to(device=device, dtype=dtype)

        split_hids = []
        split_wids = []
        for t, h, w in grids:
            image_pids = torch.arange(t * h * w, device=device) % (h * w)
            split_hids.append(image_pids // w)
            split_wids.append(image_pids % w)
        pids = torch.stack(
            [torch.cat(split_hids, dim=0), torch.cat(split_wids, dim=0)], dim=-1
        )
        max_grid_size = max(max(h, w) for _, h, w in grids)
        rotary_pos_emb = self.encoder.rotary_pos_emb(max_grid_size)[pids].flatten(1)

        seq_lens = [t * h * w for t, h, w in grids]
        cu_seqlens_cpu = torch.from_numpy(np.cumsum([0, *seq_lens], dtype=np.int32))
        if max_batch_size is not None:
            num_seqs = cu_seqlens_cpu.numel() - 1
            if num_seqs < max_batch_size:
                pad = cu_seqlens_cpu.new_full(
                    (max_batch_size - num_seqs,), int(cu_seqlens_cpu[-1].item())
                )
                cu_seqlens_cpu = torch.cat([cu_seqlens_cpu, pad])

        # Computed on CPU before H2D: attention wrappers call `.item()` on it.
        max_seqlen = (
            torch.tensor(max_seqlen_override, dtype=torch.int32)
            if max_seqlen_override is not None
            else (cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]).max()
        )
        merge = int(getattr(self.config, "spatial_merge_size", 2))
        merge_index_cpu = torch.from_numpy(
            build_image_merge_gather_idx(grids, (merge, merge))
        )

        return {
            "pos_embeds": pos_embeds,
            "rotary_pos_emb": rotary_pos_emb,
            "cu_seqlens": async_tensor_h2d(
                cu_seqlens_cpu, dtype=torch.int32, device=device
            ),
            "max_seqlen": max_seqlen,
            "merge_index": async_tensor_h2d(
                merge_index_cpu, dtype=torch.int64, device=device
            ),
        }

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: Sequence[Sequence[int]] | torch.Tensor | None = None,
        *,
        encoder_metadata: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if encoder_metadata is None:
            if image_grid_thw is None:
                raise ValueError(
                    "image_grid_thw is required when encoder_metadata is None."
                )
            encoder_metadata = self.prepare_encoder_metadata(
                image_grid_thw,
                device=pixel_values.device,
                dtype=self.embeddings.patch_embedding.weight.dtype,
            )

        hidden_states = self.embeddings(
            pixel_values,
            encoder_metadata["pos_embeds"],
        )
        hidden_states = self.encoder(
            hidden_states,
            cu_seqlens=encoder_metadata["cu_seqlens"],
            rotary_pos_emb=encoder_metadata["rotary_pos_emb"],
            max_seqlen=encoder_metadata.get("max_seqlen"),
        )
        return self.post_layernorm(hidden_states).squeeze(0)


class SiglipVisionModel(nn.Module):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
        },
        # The SigLIP attention pooling head and packing pos embedding are
        # present in the checkpoint but absent from this vision tower.
        orig_to_new_substr={
            "head.attention": None,
            "head.layernorm": None,
            "head.mlp": None,
            "head.probe": None,
            "packing_position_embedding": None,
        },
    )

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()

        self.vision_model = SiglipVisionTransformer(
            config,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "vision_model"),
        )
        self.quant_config = quant_config

    @property
    def dtype(self) -> torch.dtype:
        return self.vision_model.embeddings.patch_embedding.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.vision_model.embeddings.patch_embedding.weight.device

    @property
    def spatial_merge_size(self) -> int:
        return int(getattr(self.vision_model.config, "spatial_merge_size", 2))

    def get_input_embeddings(self) -> nn.Module:
        return self.vision_model.embeddings.patch_embedding

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: Sequence[Sequence[int]] | torch.Tensor | None = None,
        *,
        encoder_metadata: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self.vision_model(
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            encoder_metadata=encoder_metadata,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


@MULTIMODAL_REGISTRY.register_processor(
    PaddleOCRVLMultiModalProcessor,
    info=PaddleOCRVLProcessingInfo,
    dummy_inputs=PaddleOCRVLDummyInputsBuilder,
)
class PaddleOCRVLForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsMRoPE,
    SupportsLoRA,
    Qwen2VLEncoderCudaGraphMixin,
):
    # To ensure correct weight loading and mapping.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            # PEFT adapters trained against the native transformers class
            # carry `model.language_model.` / `model.visual.` / `model.projector.`
            # prefixes; prefix rules are applied sequentially, so these must
            # precede the generic `model.` rule below.
            "model.language_model.": "language_model.model.",
            "model.visual.": "visual.",
            "model.projector.": "mlp_AR.",
            # mapping for original / HF language checkpoint prefixes
            "lm_head.": "language_model.lm_head.",
            "model.": "language_model.model.",
        }
    )

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    supports_tower_connector_lora = True

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>"

        raise ValueError("Only image modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config

        self.config = config

        with self._mark_tower_model(vllm_config, "image"):
            self.visual = SiglipVisionModel(
                config=config.vision_config,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "visual"),
            )
            self.mlp_AR = Projector(
                config.text_config,
                config.vision_config,
                prefix=maybe_prefix(prefix, "mlp_AR"),
            )

        with self._mark_language_model(vllm_config):
            # TODO: Remove this shim when PaddleOCR-VL is migrated after
            # https://github.com/huggingface/transformers/pull/50671.
            AutoModel.register(
                PaddleOCRTextConfig,
                PaddleOCRTextModel,
                exist_ok=True,
            )
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                architectures=["TransformersForCausalLM"],
                prefix=maybe_prefix(prefix, "language_model"),
            )

        if (
            current_platform.is_cuda()
            and vllm_config.parallel_config.world_size_across_dp == 1
            and vllm_config.model_config.dtype == torch.bfloat16
            and not vllm_config.is_mm_encoder_only
            and not vllm_config.model_config.enable_prompt_embeds
            and quant_config is None
            and vllm_config.lora_config is None
            and vllm_config.speculative_config is None
            and not vllm_config.offload_config.uva.cpu_offload_gb
            and not vllm_config.offload_config.prefetch.offload_group_size
        ):
            self.get_model_state_cls = _get_paddleocr_model_state_cls

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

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
            feature_data = mm_feature.data
            assert feature_data is not None
            if mm_feature.modality == "image":
                grid_data = feature_data["image_grid_thw"].data
                assert isinstance(grid_data, torch.Tensor)
                t, h, w = grid_data.tolist()
                assert t == 1, f"Image must have 1 frame, got {t}"
                yield offset, 1, h // spatial_merge_size, w // spatial_merge_size, 1.0
            elif mm_feature.modality == "video":
                grid_data = feature_data["video_grid_thw"].data
                assert isinstance(grid_data, torch.Tensor)
                t, h, w = grid_data.tolist()
                second_per_grid_ts = 1.0
                second_per_grid_item = feature_data.get("second_per_grid_ts")
                if second_per_grid_item is not None:
                    second_per_grid_data = second_per_grid_item.data
                    assert isinstance(second_per_grid_data, torch.Tensor)
                    second_per_grid_ts = second_per_grid_data.item()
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

    def _parse_and_validate_image_input(
        self, **kwargs: object
    ) -> PaddleOCRImagePixelInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        image_grid_thw = kwargs.pop("image_grid_thw", None)

        if pixel_values is None:
            return None

        return PaddleOCRImagePixelInputs(
            type="pixel_values",
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        if intermediate_tensors is not None:
            inputs_embeds = None

        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

    def encode_image(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: Sequence[Sequence[int]] | torch.Tensor,
    ) -> torch.Tensor:
        """Encode the flat patches of all images in one vision tower call."""
        return self.visual(
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )

    def _encode_and_project_packed(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: Sequence[Sequence[int]] | torch.Tensor,
    ) -> torch.Tensor:
        metadata = self.visual.vision_model.prepare_encoder_metadata(
            image_grid_thw,
            device=pixel_values.device,
            dtype=self.visual.dtype,
        )
        vision_outputs = self.visual(pixel_values, encoder_metadata=metadata)
        return self.mlp_AR.forward_packed(vision_outputs, metadata["merge_index"])

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        attn_backend = self.visual.vision_model.encoder.attn_backend
        if attn_backend not in _CUDAGRAPH_ATTN_BACKENDS:
            raise ValueError(
                "cudagraph_mm_encoder is not supported with the "
                f"{attn_backend.name} ViT attention backend for PaddleOCR-VL. "
                "Set --mm-encoder-attn-backend to one of "
                f"{sorted(b.name for b in _CUDAGRAPH_ATTN_BACKENDS)} or "
                "disable cudagraph_mm_encoder."
            )
        if any(
            getattr(layer.self_attn.attn, "_fp8_dynamic_scale", False)
            for layer in self.visual.vision_model.encoder.layers
        ):
            raise ValueError(
                "cudagraph_mm_encoder is incompatible with dynamic FP8 "
                "scaling for the PaddleOCR-VL vision encoder (the amax "
                "history is host-side state that cannot be captured). "
                "Provide a static scale file via "
                "--mm-encoder-fp8-scale-path or disable "
                "cudagraph_mm_encoder."
            )
        return EncoderCudaGraphConfig(
            modalities=["image"],
            buffer_keys=[
                "pixel_values",
                "pos_embeds",
                "rotary_pos_emb",
                "cu_seqlens",
                "max_seqlen",
                "merge_index",
            ],
            out_hidden_size=self.config.get_text_config().hidden_size,
        )

    def get_encoder_cudagraph_budget_range(
        self,
        vllm_config: VllmConfig,
    ) -> tuple[int, int]:
        model_config = vllm_config.model_config
        max_budget = min(
            vllm_config.scheduler_config.max_num_batched_tokens,
            model_config.max_model_len,
        )
        vision_cfg = self.config.vision_config
        factor = int(vision_cfg.patch_size) * self.visual.spatial_merge_size

        multimodal_config = model_config.multimodal_config
        mm_processor_kwargs = (
            multimodal_config.mm_processor_kwargs
            if multimodal_config is not None
            else None
        ) or {}
        min_pixels: Any = mm_processor_kwargs.get("min_pixels")
        size_override = mm_processor_kwargs.get("size")
        if min_pixels is None and isinstance(size_override, Mapping):
            min_pixels = size_override.get("shortest_edge")
            if min_pixels is None:
                min_pixels = size_override.get("min_pixels")
        if min_pixels is None and getattr(model_config, "model", None):
            try:
                image_processor = cached_image_processor_from_config(model_config)
                if getattr(model_config, "trust_remote_code", False):
                    min_pixels = getattr(image_processor, "min_pixels", None)
                else:
                    size = getattr(image_processor, "size", None)
                    if isinstance(size, Mapping):
                        min_pixels = size.get("shortest_edge")
                        if min_pixels is None:
                            min_pixels = size.get("min_pixels")
                    elif size is not None:
                        min_pixels = getattr(size, "shortest_edge", None)
            except Exception:
                min_pixels = None
        if min_pixels is None:
            min_pixels = _DEFAULT_MIN_PIXELS

        min_tokens = math.ceil(int(min_pixels) / (factor * factor))
        return (min(max(1, min_tokens), max_budget), max_budget)

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ) -> EncoderCudaGraphCaptureInputs:
        # PaddleOCR-VL uses 4D patch tensors (num_patches, C, P, P) and
        # interpolated 2D pos_embeds rather than flattened 2D Qwen2-VL patches.
        del max_frames_per_batch, path, axis_keys
        vision_cfg = self.config.vision_config
        m = self.visual.spatial_merge_size
        # Capture the exact token budget; cu_seqlens is padded separately.
        grid_config = [(1, m, token_budget * m)]
        total_patches = sum(t * h * w for t, h, w in grid_config)

        dummy_pixel_values = torch.zeros(
            total_patches,
            vision_cfg.num_channels,
            vision_cfg.patch_size,
            vision_cfg.patch_size,
            device=device,
            dtype=dtype,
        )
        metadata = self.visual.vision_model.prepare_encoder_metadata(
            grid_config,
            max_batch_size=max_batch_size,
            max_seqlen_override=token_budget * (m * m),
            device=device,
            dtype=dtype,
        )
        return EncoderCudaGraphCaptureInputs(
            values=metadata | {"pixel_values": dummy_pixel_values}
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        del max_frames_per_batch, path
        with gpu_sync_allowed():
            grids = self._get_grid_thw_by_modality(mm_kwargs)
        metadata = self.visual.vision_model.prepare_encoder_metadata(
            grids,
            max_batch_size=max_batch_size,
            device=self.visual.device,
            dtype=self.visual.dtype,
        )
        pixel_values = mm_kwargs["pixel_values"].type(self.visual.dtype)
        return EncoderCudaGraphReplayBuffers(
            values=metadata | {"pixel_values": pixel_values}
        )

    def encoder_cudagraph_forward(
        self,
        inputs: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        del path
        vision_outputs = self.visual(inputs["pixel_values"], encoder_metadata=inputs)
        return self.mlp_AR.forward_packed(vision_outputs, inputs["merge_index"])

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        del path
        grids = self._get_grid_thw_by_modality(mm_kwargs)
        return self._encode_and_project_packed(mm_kwargs["pixel_values"], grids)

    def _process_image_input(
        self, image_input: PaddleOCRImagePixelInputs
    ) -> MultiModalEmbeddings:
        grids = [
            (int(t), int(h), int(w)) for t, h, w in image_input.image_grid_thw.tolist()
        ]
        projected = self._encode_and_project_packed(image_input.pixel_values, grids)
        m1, m2 = self.mlp_AR.merge_kernel_size
        out_sizes = [t * (h // m1) * (w // m2) for t, h, w in grids]
        return projected.split(out_sizes)

    def embed_multimodal(self, **kwargs) -> MultiModalEmbeddings:
        image_input = self._parse_and_validate_image_input(**kwargs)
        if image_input is None:
            return ()

        multimodal_embeddings: tuple[torch.Tensor, ...] = ()
        image_embeds = self._process_image_input(image_input)
        multimodal_embeddings += tuple(image_embeds)

        return multimodal_embeddings

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        autoloaded_weights = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        return autoloaded_weights

    def get_mm_mapping(self) -> MultiModelKeys:
        """Get the module prefix in multimodal models."""
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="mlp_AR.",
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
        # Prefer the Projector's merge kernel so token counts cannot drift from
        # the connector forward when spatial_merge_size changes.
        merge_size = self.mlp_AR.merge_kernel_size[0]
        return num_mm_embeds * merge_size**2, num_mm_embeds


def _try_embed_decode(
    layer: nn.Module, batch: InputBatch, out: torch.Tensor
) -> torch.Tensor | None:
    n = batch.num_tokens
    # A one-token prompt tail can still contain an image placeholder.
    if (
        batch.has_prefill
        or batch.pcp is not None
        or batch.num_draft_tokens
        or not 0 < n == batch.num_reqs
        or batch.input_ids.dtype != torch.int32
        or not torch.is_inference_mode_enabled()
        or type(layer) is not VocabParallelEmbedding
        or type(layer.quant_method) is not UnquantizedEmbeddingMethod
        or layer.tp_size != 1
        or layer.num_added_embeddings
    ):
        return None

    # A direct lookup would bypass hooks and wrapped embedding methods.
    if (
        layer._forward_hooks
        or layer._forward_pre_hooks
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or "forward" in vars(layer)
        or "embedding" in vars(layer.quant_method)
        or layer._compiled_call_impl is not None
    ):
        return None

    weight = layer.weight
    if not isinstance(weight, torch.Tensor) or weight.device != out.device:
        return None
    if weight.dtype != out.dtype or weight.shape[1:] != out.shape[1:]:
        return None

    # Replay reads this exact buffer. Padding may contain invalid token IDs.
    torch.index_select(weight, 0, batch.input_ids[:n], out=out[:n])
    return out[: batch.num_tokens_after_padding]


class PaddleOCRModelState(DefaultModelState):
    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        model = self.model
        if (
            self.supports_mm_inputs
            and not scheduled_encoder_inputs
            and type(model) is PaddleOCRVLForConditionalGeneration
            and not model._has_oov_mm_tokens
            and isinstance(lm := model.get_language_model(), TransformersBase)
            and type(lm).embed_input_ids is TransformersBase.embed_input_ids
            and "embed_input_ids" not in vars(lm)
        ):
            out = self.encoder_runner.inputs_embeds
            layer = lm.model.get_input_embeddings()
            embeds = _try_embed_decode(layer, input_batch, out)
            if embeds is not None:
                return embeds
        return super().prepare_inputs_embeds(
            scheduled_encoder_inputs, input_batch, req_states
        )


def _get_paddleocr_model_state_cls() -> type[DefaultModelState]:
    return PaddleOCRModelState
