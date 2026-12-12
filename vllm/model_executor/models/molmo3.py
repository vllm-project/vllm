# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BatchFeature, ProcessorMixin
from transformers.video_utils import VideoMetadata
from typing_extensions import TypedDict

from vllm import envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions, VideoDummyOptions
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.exceptions import VLLMValidationError
from vllm.inputs import MultiModalDataDict, MultiModalHashes
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import MulAndSilu
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItems,
    VideoItem,
)
from vllm.multimodal.parse import (
    ImageProcessorItems,
    ImageSize,
    MultiModalDataItems,
    MultiModalDataParser,
)
from vllm.multimodal.processing import (
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.multimodal.processing.context import is_profiling_media
from vllm.multimodal.processing.dummy_inputs import BaseDummyInputsBuilder
from vllm.multimodal.processing.processor import (
    MultiModalProcessingResult,
    ProcessorInputs,
    TimingContext,
)
from vllm.multimodal.video import (
    VIDEO_LOADER_REGISTRY,
    VideoBackend,
    VideoSourceMetadata,
    VideoTargetMetadata,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.config import set_default_rope_theta
from vllm.transformers_utils.configs.molmo3 import (
    Molmo3AdapterConfig,
    Molmo3Config,
    Molmo3TextConfig,
)
from vllm.utils.tensor_schema import TensorSchema, TensorShape

from .interfaces import (
    MultiModalEmbeddings,
    SupportsLoRA,
    SupportsMultiModal,
    SupportsPP,
    SupportsQuant,
)
from .molmo2 import (
    IMAGE_PROMPT,
    VIDEO_PROMPT,
    ImageProjectorMLP,
    Molmo2VisionTransformer,
    VitConfig,
    _get_weights_with_merged_embedding,
    exif_transpose,
    get_candidate_tilings,
    get_patches_grid_size,
    select_tiling,
)
from .qwen3 import Qwen3Attention, Qwen3Model
from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    maybe_prefix,
)

logger = init_logger(__name__)

# Pointing/segmentation grounding head weights in Molmo3 checkpoints.
_GROUNDING_WEIGHT_PREFIXES = (
    "model.x_norm.",
    "model.subpatch_hidden.",
    "model.subpatch_conv.",
    "model.mask_affinity.",
    "model.patch_k.",
    "model.patch_q.",
    "model.subpatch_loc_k.",
    "model.subpatch_q.",
    "model.loc_q.",
    "model.mask_q.",
    "model.build_subpatch_embeddings.",
    "model.build_location_embeddings.",
)


class Molmo3ImageInputs(TensorSchema):
    """Dimensions:
    - nc: The total number of crops (dynamic)
    - np: The total number of patches per crop
    - cps: Number of channels * patch_size * patch_size
    - npp: Number of pooled patches (dynamic)
    - pp: pooling_size * pooling_size
    - ni: Number of images
    - nt: Number of image tokens (dynamic)
    """

    pixel_values: Annotated[torch.Tensor, TensorShape("nc", "np", "cps")]
    token_pooling: Annotated[torch.Tensor, TensorShape("npp", "pp")]
    patch_pos_ids: Annotated[torch.Tensor, TensorShape("nc", "np", 3)]
    num_pooled_patches: Annotated[torch.Tensor, TensorShape("ni")]
    image_tokens: Annotated[torch.Tensor, TensorShape("nt")]
    num_image_tokens: Annotated[torch.Tensor, TensorShape("ni")]


class Molmo3VideoInputs(TensorSchema):
    """Dimensions:
    - nc: The total number of frames (dynamic)
    - np: The total number of patches per frame
    - cps: Number of channels * patch_size * patch_size
    - npp: Number of pooled patches (dynamic)
    - pp: pooling_size * pooling_size
    - nv: Number of videos
    - nt: Number of video tokens (dynamic)
    """

    pixel_values_videos: Annotated[torch.Tensor, TensorShape("nc", "np", "cps")]
    token_pooling: Annotated[torch.Tensor, TensorShape("npp", "pp")]
    patch_pos_ids: Annotated[torch.Tensor, TensorShape("nc", "np", 3)]
    num_pooled_patches: Annotated[torch.Tensor, TensorShape("nv")]
    video_tokens: Annotated[torch.Tensor, TensorShape("nt")]
    num_video_tokens: Annotated[torch.Tensor, TensorShape("nv")]


class Molmo3MultiModalInputs(TypedDict, total=False):
    images: Molmo3ImageInputs | None
    videos: Molmo3VideoInputs | None


class Molmo3AddPosEmbed(nn.Module):
    """Learned per-slot bias added across each pooling window."""

    def __init__(self, in_features: int, num_positions: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(num_positions, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.bias[None, : x.shape[-2], :].to(x.dtype)


class Molmo3SubpatchPosEmbed(nn.Module):
    """3D (t, h, w) sinusoidal position embedding added before pooling."""

    def __init__(
        self,
        out_dim: int,
        sinusoid_dim: int = 512,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.sinusoid_dim = sinusoid_dim
        self.proj = ReplicatedLinear(
            sinusoid_dim * 3,
            out_dim,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.proj",
        )

    def forward(self, pos: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        half = torch.arange(
            0, self.sinusoid_dim, 2, device=pos.device, dtype=torch.float32
        )
        div = torch.exp(half * (-math.log(10000.0) / self.sinusoid_dim))
        angles = pos.float()[..., None] * div
        emb = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-3)
        out, _ = self.proj(emb.to(dtype=dtype))
        return out


class Molmo3PoolingAttention(nn.Module):
    """Single-query multi-head attention pooling without an output projection."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int,
        num_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        use_bias: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.total_num_heads = num_heads
        self.tp_size = get_tensor_model_parallel_world_size()

        assert self.hidden_size % self.total_num_heads == 0
        assert self.total_num_heads % self.tp_size == 0
        assert head_dim == self.hidden_size // self.total_num_heads

        self.num_heads = self.total_num_heads // self.tp_size
        self.head_dim = head_dim

        self.total_num_kv_heads = num_key_value_heads
        if self.total_num_kv_heads >= self.tp_size:
            assert self.total_num_kv_heads % self.tp_size == 0
        else:
            assert self.tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // self.tp_size)
        self.kv_size = self.num_kv_heads * self.head_dim

        self.q_proj = ColumnParallelLinear(
            self.input_dim,
            self.total_num_heads * self.head_dim,
            bias=use_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.q_proj",
        )
        self.merged_kv = MergedColumnParallelLinear(
            self.input_dim,
            [self.total_num_kv_heads * self.head_dim] * 2,
            bias=use_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.merged_kv",
        )

    def forward(
        self,
        inputs_q: torch.Tensor,
        inputs_kv: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xq, _ = self.q_proj(inputs_q)
        kv, _ = self.merged_kv(inputs_kv)
        xk, xv = kv.split([self.kv_size, self.kv_size], dim=-1)

        bsz, q_len, _ = xq.size()
        kv_len = xk.size(1)
        query = xq.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key = xk.view(bsz, kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        value = xv.view(bsz, kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        output = (
            F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attn_mask,
                is_causal=False,
                enable_gqa=self.num_heads > self.num_kv_heads,
            )
            .transpose(1, 2)
            .reshape(bsz, q_len, -1)
        )
        if self.tp_size > 1:
            output = tensor_model_parallel_all_gather(output, dim=-1)
        return output


class Molmo3VisionBackbone(nn.Module, SupportsQuant):
    packed_modules_mapping = {
        "merged_qkv": ["wq", "wk", "wv"],
        "merged_kv": ["k_proj", "v_proj"],
        "merged_linear": ["gate_proj", "up_proj"],
    }

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            "wq": ("merged_qkv", "q"),
            "wk": ("merged_qkv", "k"),
            "wv": ("merged_qkv", "v"),
            "k_proj": ("merged_kv", 0),
            "v_proj": ("merged_kv", 1),
            "gate_proj": ("merged_linear", 0),
            "up_proj": ("merged_linear", 1),
        },
    )

    def __init__(
        self,
        vit_config: VitConfig,
        adapter_config: Molmo3AdapterConfig,
        patch_pos_embed_size: int = 512,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.vit_config = vit_config
        self.adapter_config = adapter_config

        self.vit_layers = [
            layer if layer >= 0 else layer + vit_config.num_hidden_layers
            for layer in adapter_config.vision_feature_layer
        ]
        last_layer_needed = max(self.vit_layers) + 1
        if last_layer_needed < vit_config.num_hidden_layers:
            vit_config.num_hidden_layers = last_layer_needed

        self.image_vit = Molmo2VisionTransformer(
            vit_config,
            quant_config,
            prefix=f"{prefix}.image_vit",
        )
        self.num_prefix_tokens: int = self.image_vit.num_prefix_tokens

        pool_dim = vit_config.hidden_size * len(self.vit_layers)
        self.subpatch_pos_embed = Molmo3SubpatchPosEmbed(
            out_dim=pool_dim,
            sinusoid_dim=patch_pos_embed_size,
            quant_config=quant_config,
            prefix=f"{prefix}.subpatch_pos_embed",
        )
        self.positional_embeddings = Molmo3AddPosEmbed(
            pool_dim, adapter_config.num_pooling_positions
        )
        self.image_pooling_2d = Molmo3PoolingAttention(
            input_dim=pool_dim,
            hidden_size=adapter_config.hidden_size,
            num_heads=adapter_config.num_attention_heads,
            num_key_value_heads=adapter_config.num_key_value_heads,
            head_dim=adapter_config.head_dim,
            use_bias=adapter_config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.image_pooling_2d",
        )
        self.image_projector = ImageProjectorMLP(
            input_dim=adapter_config.hidden_size,
            hidden_dim=adapter_config.intermediate_size,
            output_dim=adapter_config.text_hidden_size,
            hidden_act=adapter_config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.image_projector",
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.image_vit.patch_embedding.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.image_vit.patch_embedding.weight.device

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        batch_size, num_crops, num_patches, dim = images.shape
        hidden_states = self.image_vit(
            images.reshape(batch_size * num_crops, num_patches, dim)
        )
        features = torch.cat([hidden_states[i] for i in self.vit_layers], dim=-1)
        if self.num_prefix_tokens > 0:
            features = features[:, self.num_prefix_tokens :]
        return features.reshape(batch_size, num_crops * num_patches, -1)

    def forward(
        self,
        images: torch.Tensor,
        token_pooling: torch.Tensor,
        patch_pos_ids: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, num_crops, num_patches = images.shape[:3]
        images = images.to(device=self.device)
        if images.dtype == torch.uint8:
            images = images.float() / 255.0 * 2.0 - 1.0
        images = images.to(dtype=self.dtype)

        flat_features = self.encode_image(images)
        pos = patch_pos_ids.to(device=self.device).reshape(
            batch_size, num_crops * num_patches, 3
        )
        flat_features = flat_features + self.subpatch_pos_embed(
            pos.clamp_min(0), dtype=flat_features.dtype
        )

        dim = flat_features.shape[-1]
        pool_size = token_pooling.shape[-1]
        token_pooling = token_pooling.to(device=self.device)
        valid = token_pooling >= 0

        flat_indices = token_pooling.clamp_min(0)
        if batch_size > 1:
            batch_offsets = torch.arange(
                batch_size,
                dtype=token_pooling.dtype,
                device=token_pooling.device,
            ).view(batch_size, 1, 1)
            flat_indices = flat_indices + batch_offsets * (num_crops * num_patches)

        to_pool = flat_features.reshape(-1, dim).index_select(
            0, flat_indices.reshape(-1)
        )
        to_pool = to_pool.reshape(-1, pool_size, dim)
        to_pool = to_pool * valid.reshape(-1, pool_size, 1).to(to_pool.dtype)

        # Bias is added after masking so it enters the mean of padded slots.
        to_pool = self.positional_embeddings(to_pool)
        denom = valid.reshape(-1, pool_size).sum(-1, dtype=torch.float32).clamp_min(1)
        query = to_pool.sum(-2, keepdim=True) / denom[:, None, None].to(to_pool.dtype)
        attn_mask = (
            valid.reshape(-1, 1, 1, pool_size)
            if self.adapter_config.pooling_attention_mask
            else None
        )

        pooled = self.image_pooling_2d(query, to_pool, attn_mask=attn_mask)
        projected = self.image_projector(pooled).reshape(
            -1, self.adapter_config.text_hidden_size
        )
        return projected[valid.any(-1).reshape(-1)]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


class Molmo3MLP(nn.Module):
    """Molmo3 LLM MLP with pre-packed [up, gate] projection."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.up_gate_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up_gate_proj",
        )
        if hidden_act != "silu":
            raise ValueError(f"Unsupported activation: {hidden_act}. Expected 'silu'.")
        self.act_fn = MulAndSilu()
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up_gate, _ = self.up_gate_proj(x)
        x = self.act_fn(up_gate)
        x, _ = self.down_proj(x)
        return x


class Molmo3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Molmo3TextConfig,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        set_default_rope_theta(config, default_theta=5_000_000.0)
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            rope_parameters=config.rope_parameters,
            max_position=config.max_position_embeddings,
            head_dim=config.head_dim,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=config.attention_bias,
            qk_norm=True,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = Molmo3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class Molmo3TextModel(Qwen3Model):
    decoder_layer_type = Molmo3DecoderLayer
    hf_to_vllm_mapper = WeightsMapper()


@VIDEO_LOADER_REGISTRY.register(
    "molmo3",
    video_processor="Molmo3VideoProcessor",
)
class Molmo3VideoBackend(VideoBackend):
    """Time-based frame sampling matching Molmo3's video processor."""

    _sampling_suffix = "_molmo3"
    _DEFAULT_MAX_FRAMES = 128
    _DEFAULT_MAX_FPS = 2.0

    @classmethod
    def compute_frames_index_to_sample(
        cls,
        source: VideoSourceMetadata,
        target: VideoTargetMetadata,
        **kwargs: Any,
    ) -> list[int]:
        total = int(source.total_frames_num)
        if total <= 0:
            return []
        video_fps = float(source.original_fps)
        max_frames = (
            int(target.num_frames) if target.num_frames > 0 else cls._DEFAULT_MAX_FRAMES
        )
        max_fps = float(
            kwargs.get("max_fps")
            or (target.fps if target.fps > 0 else cls._DEFAULT_MAX_FPS)
        )
        duration = float(source.duration) if source.duration > 0 else total / video_fps
        if max_frames / max_fps >= duration:
            times = np.arange(0.0, duration, 1.0 / max_fps)
        else:
            times = np.linspace(
                0.0, duration, num=max_frames, endpoint=False, dtype=np.float64
            )
        if len(times) == 0:
            times = np.zeros(1, dtype=np.float64)
        indices = np.minimum(np.round(times * video_fps).astype(int), total - 1)
        return indices.tolist()


def _build_flat_image_tokens(
    image_grids: torch.Tensor,
    hf_config: Molmo3Config,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens_list: list[torch.Tensor] = []
    lengths: list[int] = []
    for low_h, low_w, high_h, high_w in image_grids.tolist():
        low = (
            [hf_config.low_res_image_start_token_id]
            + [hf_config.image_low_res_id] * (low_h * low_w)
            + [hf_config.image_end_token_id]
        )
        high = (
            [hf_config.image_start_token_id]
            + ([hf_config.image_patch_id] * high_w + [hf_config.image_col_id]) * high_h
            + [hf_config.image_end_token_id]
        )
        toks = low + high
        tokens_list.append(torch.tensor(toks, dtype=torch.long))
        lengths.append(len(toks))
    return torch.cat(tokens_list), torch.tensor(lengths, dtype=torch.long)


def _adjust_image_pos_t_offsets(
    pos_ids: torch.Tensor,
    num_crops: torch.Tensor,
    orig_indices: list[int],
) -> None:
    """Shift patch `t` positions so cache-missed images keep prompt-order continuity."""
    offset = 0
    for local_idx, (n_crops, orig_idx) in enumerate(
        zip(num_crops.tolist(), orig_indices)
    ):
        delta_t = 2 * (orig_idx - local_idx)
        if delta_t:
            pos_ids[offset : offset + n_crops, :, 0] += delta_t
        offset += n_crops


class Molmo3ProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> Molmo3Config:
        return self.ctx.get_hf_config(Molmo3Config)

    def get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(
            video_needs_metadata=True,
            expected_hidden_size=self._get_expected_hidden_size(),
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None, "video": 1}

    def get_image_grid(
        self,
        *,
        image_width: int,
        image_height: int,
        processor: ProcessorMixin,
        max_crops: int | None = None,
    ) -> list[int]:
        images_kwargs = {"max_crops": max_crops} if max_crops is not None else None
        grid, _ = processor.image_processor.get_image_grid_and_crops(
            image_height, image_width, images_kwargs
        )
        return grid

    def get_num_image_tokens(
        self,
        *,
        image_width: int,
        image_height: int,
        processor: ProcessorMixin,
        max_crops: int | None = None,
    ) -> int:
        low_h, low_w, high_h, high_w = self.get_image_grid(
            image_width=image_width,
            image_height=image_height,
            processor=processor,
            max_crops=max_crops,
        )
        return 2 + low_h * low_w + 2 + high_h * (high_w + 1)

    def get_tokens_per_frame(self, processor: ProcessorMixin) -> int:
        vp = processor.video_processor
        nrows, ncols = get_patches_grid_size(
            image_h=vp.size["height"],
            image_w=vp.size["width"],
            patch_size=vp.patch_size,
            pool_h=vp.pooling_size[0],
            pool_w=vp.pooling_size[1],
        )
        return nrows * ncols

    def get_num_video_tokens(
        self,
        *,
        num_frames: int,
        processor: ProcessorMixin,
    ) -> int:
        # Upper bound of 6 tokens for per-frame timestamp text (e.g. `12345.6 `).
        return 2 + num_frames * (self.get_tokens_per_frame(processor) + 6)

    def get_image_size_with_most_features(self) -> ImageSize:
        processor = self.get_hf_processor()
        ip = processor.image_processor
        left_margin, right_margin = ip.overlap_margins
        patch_size = ip.patch_size
        total_margin_pixels = patch_size * (left_margin + right_margin)
        crop_patches = ip.size["height"] // patch_size
        crop_window_size = (crop_patches - (left_margin + right_margin)) * patch_size

        best_tokens, best_size = 0, None
        for hr, wr in get_candidate_tilings(ip.max_crops):
            height = hr * crop_window_size + total_margin_pixels
            width = wr * crop_window_size + total_margin_pixels
            n_tokens = self.get_num_image_tokens(
                image_width=width,
                image_height=height,
                processor=processor,
            )
            if n_tokens > best_tokens:
                best_tokens = n_tokens
                best_size = ImageSize(width=width, height=height)

        if best_size is None:
            raise ValueError("Cannot have a largest feature size of 0!")
        return best_size

    def get_num_frames_with_most_features(
        self,
        seq_len: int,
        num_videos: int,
    ) -> int:
        processor = self.get_hf_processor()
        max_frames = processor.video_processor.num_frames
        tokens_per_frame = self.get_num_video_tokens(num_frames=1, processor=processor)
        max_total_frames = max(seq_len // tokens_per_frame, 1)
        return max(min(max_total_frames // max(num_videos, 1), max_frames), 1)


class Molmo3DummyInputsBuilder(BaseDummyInputsBuilder[Molmo3ProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_images = mm_counts.get("image", 0)
        num_videos = mm_counts.get("video", 0)
        if num_images == 1:
            images = IMAGE_PROMPT
        else:
            images = "".join(f"Image {i + 1}{IMAGE_PROMPT}" for i in range(num_images))
        return images + VIDEO_PROMPT * num_videos

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        num_images = mm_counts.get("image", 0)
        num_videos = mm_counts.get("video", 0)
        dummy_images = []
        dummy_videos = []

        if num_images > 0:
            size = self.info.get_image_size_with_most_features()
            dummy_images = self._get_dummy_images(
                width=size.width,
                height=size.height,
                num_images=num_images,
                overrides=mm_options.get("image"),
            )

        if num_videos > 0:
            processor = self.info.get_hf_processor()
            video_size = processor.video_processor.size
            target_num_frames = self.info.get_num_frames_with_most_features(
                seq_len, num_videos
            )
            video_overrides = mm_options.get("video")
            if video_overrides and video_overrides.num_frames:
                num_frames_override = video_overrides.num_frames
                if num_frames_override > target_num_frames:
                    logger.warning(
                        "video.num_frames override (%d) exceeds model's "
                        "maximum number of frames (%d), will be ignored",
                        num_frames_override,
                        target_num_frames,
                    )
                if num_frames_override < 2:
                    logger.warning(
                        "video.num_frames override (%d) cannot be less "
                        "than 2, will be ignored",
                        num_frames_override,
                    )
                target_num_frames = max(min(target_num_frames, num_frames_override), 2)
            dummy_videos = self._get_dummy_videos(
                width=video_size["width"],
                height=video_size["height"],
                num_frames=target_num_frames,
                num_videos=num_videos,
            )

        return {"image": dummy_images, "video": dummy_videos}

    def _get_dummy_videos(
        self,
        *,
        width: int,
        height: int,
        num_frames: int,
        num_videos: int,
        overrides: VideoDummyOptions | None = None,
    ) -> list[VideoItem]:
        videos = super()._get_dummy_videos(
            width=width,
            height=height,
            num_frames=num_frames,
            num_videos=num_videos,
            overrides=overrides,
        )
        video_items: list[VideoItem] = []
        for video in videos:
            n_frames = video.shape[0]
            metadata: dict[str, Any] = {
                "fps": 2.0,
                "duration": n_frames / 2.0,
                "total_num_frames": n_frames,
                "frames_indices": list(range(n_frames)),
                "video_backend": "opencv",
                "do_sample_frames": False,
                "height": height,
                "width": width,
            }
            video_items.append((video.copy(), metadata))
        return video_items


class Molmo3MultiModalProcessor(BaseMultiModalProcessor[Molmo3ProcessingInfo]):
    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def _get_mm_hashes(self, inputs: ProcessorInputs) -> MultiModalHashes:
        """Key each image after the first by its index to preserve `t` offsets."""
        mm_hashes = super()._get_mm_hashes(inputs)
        images = mm_hashes.get("image")
        if images and len(images) > 1:
            return {
                **mm_hashes,
                "image": [h if i == 0 else f"{h}@{i}" for i, h in enumerate(images)],
            }
        return mm_hashes

    def _cached_apply_hf_processor(
        self,
        inputs: ProcessorInputs,
        timing_ctx: TimingContext,
    ) -> MultiModalProcessingResult:
        cache = inputs.cache
        has_passthrough_data = any(
            len(items.get_passthrough_data()) > 0
            for items in inputs.mm_data_items.values()
        )
        if cache is None or has_passthrough_data:
            return self._apply_hf_processor(inputs, timing_ctx)

        with timing_ctx.record("get_mm_hashes"):
            mm_hashes = inputs.mm_hashes_override or self._get_mm_hashes(inputs)

        with timing_ctx.record("get_cache_missing_items"):
            mm_is_cached, mm_missing_data_items = self._get_cache_missing_items(
                cache=cache,
                mm_data_items=inputs.mm_data_items,
                mm_hashes=mm_hashes,
            )

        missing_processor_kwargs = self._get_cache_missing_processor_kwargs(
            inputs, mm_is_cached
        )

        with timing_ctx.record("apply_hf_processor"):
            mm_missing_processed_data = self._apply_hf_processor_main(
                mm_items=mm_missing_data_items,
                hf_kwargs=missing_processor_kwargs,
            )
            if (
                "image" in mm_is_cached
                and "image_patch_pos_ids" in mm_missing_processed_data
            ):
                missing_idxs = [
                    i for i, hit in enumerate(mm_is_cached["image"]) if not hit
                ]
                _adjust_image_pos_t_offsets(
                    mm_missing_processed_data["image_patch_pos_ids"],
                    mm_missing_processed_data["image_num_crops"],
                    missing_idxs,
                )

        mm_missing_kwargs = MultiModalKwargsItems.from_hf_inputs(
            mm_missing_processed_data,
            self._get_mm_fields_config(
                mm_missing_processed_data, missing_processor_kwargs
            ),
        )
        mm_missing_prompt_updates = self._get_mm_prompt_updates(
            mm_missing_data_items,
            missing_processor_kwargs,
            mm_missing_kwargs,
        )

        with timing_ctx.record("merge_mm_kwargs"):
            try:
                mm_kwargs, mm_prompt_updates = self._merge_mm_kwargs(
                    cache,
                    mm_hashes=mm_hashes,
                    mm_is_cached=mm_is_cached,
                    mm_missing_kwargs=mm_missing_kwargs,
                    mm_missing_prompt_updates=mm_missing_prompt_updates,
                )
            finally:
                cache.release_sender_touches()

        return MultiModalProcessingResult(
            prompt_ids=self._postprocess_prompt(inputs.prompt),
            kwargs=mm_kwargs,
            hashes=mm_hashes,
            prompt_updates=mm_prompt_updates,
        )

    def _check_image_preprocessing_budget(
        self,
        images: Sequence[Any],
        hf_processor: ProcessorMixin,
        hf_kwargs: Mapping[str, object],
    ) -> None:
        limit = envs.VLLM_MAX_MEDIA_PREPROCESSING_BYTES
        if limit <= 0 or is_profiling_media():
            return

        image_processor = hf_processor.image_processor
        resolved_kwargs = self.info.ctx.get_merged_mm_kwargs(hf_kwargs)
        image_kwargs = resolved_kwargs.get("images_kwargs", {})
        if not isinstance(image_kwargs, Mapping):
            raise ValueError("images_kwargs must be a mapping.")

        def image_option(name: str) -> Any:
            return (
                image_kwargs.get(name)
                or resolved_kwargs.get(name)
                or getattr(image_processor, name)
            )

        size = image_kwargs.get("size", resolved_kwargs.get("size"))
        if size is None:
            size = image_processor.size
        if isinstance(size, Mapping) and {"height", "width"} <= size.keys():
            crop_height, crop_width = size["height"], size["width"]
        elif (
            getattr(size, "height", None) is not None
            and getattr(size, "width", None) is not None
        ):
            crop_height, crop_width = size.height, size.width
        else:
            raise ValueError("Image size must contain 'height' and 'width' keys.")
        crop_pixels = crop_height * crop_width
        max_crops = image_option("max_crops")
        overlap_margins = image_option("overlap_margins")
        patch_size = image_option("patch_size")
        margin = patch_size * sum(overlap_margins)
        crop_window = crop_height - margin

        output_pixels = 0
        image_items = ImageProcessorItems(images)
        for image_idx in range(len(images)):
            image_width, image_height = image_items.get_image_size(image_idx)
            tiling_h, tiling_w = select_tiling(
                height=image_height - margin,
                width=image_width - margin,
                patch_size=crop_window,
                max_num_patches=max_crops,
            )
            output_pixels += (1 + int(tiling_h * tiling_w)) * crop_pixels

        bytes_per_channel = max(4, torch.get_default_dtype().itemsize)
        if 2 * output_pixels * 3 * bytes_per_channel > limit:
            raise VLLMValidationError(
                "Image preprocessing exceeds "
                f"VLLM_MAX_MEDIA_PREPROCESSING_BYTES={limit}.",
                parameter="image",
            )

    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        hf_data, hf_kwargs, passthrough_data = self._get_hf_mm_inputs(
            mm_items, hf_kwargs
        )
        if not hf_data:
            return self._finalize_hf_mm_data(hf_data, hf_kwargs, passthrough_data)

        hf_data.pop("text", None)
        hf_config = self.info.get_hf_config()
        hf_processor = self.info.get_hf_processor(**hf_kwargs)
        processed_data: dict[str, Any] = {}

        if images := hf_data.pop("images", None):
            assert isinstance(images, Sequence)
            self._check_image_preprocessing_budget(images, hf_processor, hf_kwargs)
            images = exif_transpose(images)
            assert isinstance(images, Sequence)

            img_out = self.info.ctx.call_hf_processor(
                hf_processor,
                dict(text=IMAGE_PROMPT * len(images), images=list(images)),
                hf_kwargs,
            )
            pixel_values = img_out["pixel_values"]
            image_grids = img_out["image_grids"].long()
            image_num_crops = img_out["image_num_crops"].long()
            assert int(image_num_crops.sum()) == len(pixel_values)

            image_tokens, num_image_tokens = _build_flat_image_tokens(
                image_grids, hf_config
            )
            processed_data.update(
                pixel_values=pixel_values,
                image_token_pooling=img_out["image_token_pooling"].long(),
                image_patch_pos_ids=img_out["image_position_ids"].long(),
                image_num_crops=image_num_crops,
                image_num_pooled_patches=(
                    image_grids[:, :2].prod(dim=1) + image_grids[:, 2:].prod(dim=1)
                ),
                image_num_patches=image_num_crops * pixel_values.shape[1],
                image_tokens=image_tokens,
                num_image_tokens=num_image_tokens,
            )

        if videos := hf_data.pop("videos", None):
            assert isinstance(videos, Sequence)
            pixel_values_videos_lst = []
            video_token_pooling_lst = []
            video_patch_pos_ids_lst = []
            video_num_crops_lst = []
            video_num_pooled_patches_lst = []
            video_num_patches_lst = []
            video_tokens_lst = []
            num_video_tokens_lst = []
            video_prompt_ids = []

            for item in videos:
                assert isinstance(item, tuple) and len(item) == 2
                video_array, metadata = item
                assert isinstance(metadata, Mapping)

                video_mm_kwargs = self.info.ctx.get_merged_mm_kwargs(hf_kwargs)
                if "do_sample_frames" not in video_mm_kwargs:
                    video_mm_kwargs["do_sample_frames"] = metadata.get(
                        "do_sample_frames", False
                    )
                video_meta = VideoMetadata(
                    **{k: metadata[k] for k in metadata if k != "do_sample_frames"}
                )
                video_out = self.info.ctx.call_hf_processor(
                    hf_processor,
                    dict(
                        text=VIDEO_PROMPT,
                        videos=[video_array],
                        video_metadata=[video_meta],
                    ),
                    video_mm_kwargs,
                )

                input_ids = video_out["input_ids"][0]
                video_prompt_ids.append(input_ids)

                pixels = video_out["pixel_values"]
                pooling = video_out["image_token_pooling"].long()
                pos_ids = video_out["image_position_ids"].long()
                num_crops = video_out["image_num_crops"].long()
                num_pooled = len(pooling)

                toks = torch.tensor(
                    [hf_config.frame_start_token_id]
                    + [hf_config.image_patch_id] * num_pooled
                    + [hf_config.frame_end_token_id],
                    dtype=torch.long,
                )

                pixel_values_videos_lst.append(pixels)
                video_token_pooling_lst.append(pooling)
                video_patch_pos_ids_lst.append(pos_ids)
                video_num_crops_lst.append(num_crops)
                video_num_pooled_patches_lst.append(
                    torch.tensor([num_pooled], dtype=torch.long)
                )
                video_num_patches_lst.append(num_crops * pixels.shape[1])
                video_tokens_lst.append(toks)
                num_video_tokens_lst.append(torch.tensor([len(toks)], dtype=torch.long))

            processed_data.update(
                pixel_values_videos=torch.cat(pixel_values_videos_lst),
                video_token_pooling=torch.cat(video_token_pooling_lst),
                video_patch_pos_ids=torch.cat(video_patch_pos_ids_lst),
                video_num_crops=torch.cat(video_num_crops_lst),
                video_num_pooled_patches=torch.cat(video_num_pooled_patches_lst),
                video_num_patches=torch.cat(video_num_patches_lst),
                video_tokens=torch.cat(video_tokens_lst),
                num_video_tokens=torch.cat(num_video_tokens_lst),
                video_prompt_ids=video_prompt_ids,
            )

        return self._finalize_hf_mm_data(
            hf_data, hf_kwargs, passthrough_data, BatchFeature(processed_data)
        )

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        image_num_crops = hf_inputs.get("image_num_crops", torch.empty(0))
        image_num_pooled = hf_inputs.get("image_num_pooled_patches", torch.empty(0))
        num_image_tokens = hf_inputs.get("num_image_tokens", torch.empty(0))
        video_num_crops = hf_inputs.get("video_num_crops", torch.empty(0))
        video_num_pooled = hf_inputs.get("video_num_pooled_patches", torch.empty(0))
        num_video_tokens = hf_inputs.get("num_video_tokens", torch.empty(0))

        flat = MultiModalFieldConfig.flat_from_sizes
        batched = MultiModalFieldConfig.batched
        return dict(
            pixel_values=flat("image", image_num_crops),
            image_token_pooling=flat("image", image_num_pooled),
            image_patch_pos_ids=flat("image", image_num_crops),
            image_num_crops=batched("image", keep_on_cpu=True),
            image_num_pooled_patches=batched("image", keep_on_cpu=True),
            image_num_patches=batched("image", keep_on_cpu=True),
            image_tokens=flat("image", num_image_tokens),
            num_image_tokens=batched("image", keep_on_cpu=True),
            pixel_values_videos=flat("video", video_num_crops),
            video_token_pooling=flat("video", video_num_pooled),
            video_patch_pos_ids=flat("video", video_num_crops),
            video_num_crops=batched("video", keep_on_cpu=True),
            video_num_pooled_patches=batched("video", keep_on_cpu=True),
            video_num_patches=batched("video", keep_on_cpu=True),
            video_tokens=flat("video", num_video_tokens),
            num_video_tokens=batched("video", keep_on_cpu=True),
            video_prompt_ids=batched("video", keep_on_cpu=True),
        )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        hf_config = self.info.get_hf_config()
        emb_tok_ids = [tid for tid in hf_config.vision_token_ids if tid is not None]
        vocab = self.info.get_tokenizer().get_vocab()

        def get_image_replacement(item_idx: int) -> PromptUpdateDetails:
            image_tokens = out_mm_kwargs["image"][item_idx]["image_tokens"].data
            assert isinstance(image_tokens, torch.Tensor)
            return PromptUpdateDetails.select_token_ids(
                image_tokens.tolist(), emb_tok_ids
            )

        def get_video_replacement(item_idx: int) -> PromptUpdateDetails:
            token_ids = out_mm_kwargs["video"][item_idx]["video_prompt_ids"].data
            assert isinstance(token_ids, torch.Tensor)
            return PromptUpdateDetails.select_token_ids(token_ids.tolist(), emb_tok_ids)

        return [
            PromptReplacement(
                modality="image",
                target=[vocab[IMAGE_PROMPT]],
                replacement=get_image_replacement,
            ),
            PromptReplacement(
                modality="video",
                target=[vocab[VIDEO_PROMPT]],
                replacement=get_video_replacement,
            ),
        ]


def _offset_token_pooling(
    token_pooling: torch.Tensor,
    num_pooled_patches: torch.Tensor,
    num_patches: torch.Tensor,
) -> torch.Tensor:
    accum_patches = [0] + num_patches.cumsum(dim=0)[:-1].tolist()
    patch_offset = 0
    new_token_pooling = token_pooling.clone()
    for i, n_tensor in enumerate(num_pooled_patches):
        n = int(n_tensor)
        cur_slice = token_pooling[patch_offset : patch_offset + n]
        index_offset = int(accum_patches[i])
        new_token_pooling[patch_offset : patch_offset + n] = torch.where(
            cur_slice >= 0,
            cur_slice + index_offset,
            cur_slice,
        )
        patch_offset += n
    return new_token_pooling


@MULTIMODAL_REGISTRY.register_processor(
    Molmo3MultiModalProcessor,
    info=Molmo3ProcessingInfo,
    dummy_inputs=Molmo3DummyInputsBuilder,
)
class Molmo3ForConditionalGeneration(
    nn.Module, SupportsMultiModal, SupportsPP, SupportsLoRA, SupportsQuant
):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.vit.": "vision_backbone.image_vit.",
            "model.connector.": "vision_backbone.",
            "model.subpatch_pos_embed.": "vision_backbone.subpatch_pos_embed.",
            "model.transformer.blocks.": "model.layers.",
            "model.transformer.ln_f.": "model.norm.",
            **{prefix: None for prefix in _GROUNDING_WEIGHT_PREFIXES},
        },
        orig_to_new_substr={
            "image_pooling_2d.wq": "image_pooling_2d.q_proj",
            "image_pooling_2d.wk": "image_pooling_2d.k_proj",
            "image_pooling_2d.wv": "image_pooling_2d.v_proj",
            "image_projector.w1": "image_projector.gate_proj",
            "image_projector.w3": "image_projector.up_proj",
            "image_projector.w2": "image_projector.down_proj",
            ".att_proj.": ".self_attn.qkv_proj.",
            ".attn_out.": ".self_attn.o_proj.",
            ".q_norm.": ".self_attn.q_norm.",
            ".k_norm.": ".self_attn.k_norm.",
            ".ff_proj.": ".mlp.up_gate_proj.",
            ".ff_out.": ".mlp.down_proj.",
            ".attn_norm.": ".input_layernorm.",
            ".ff_norm.": ".post_attention_layernorm.",
        },
    )

    packed_modules_mapping = {
        "qkv_proj": ["qkv_proj"],
        "up_gate_proj": ["up_gate_proj"],
        "merged_qkv": ["wq", "wk", "wv"],
        "merged_kv": ["k_proj", "v_proj"],
        "merged_linear": ["gate_proj", "up_proj"],
    }

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return IMAGE_PROMPT
        if modality.startswith("video"):
            return VIDEO_PROMPT
        raise ValueError("Only image or video modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Molmo3Config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.multimodal_config = vllm_config.model_config.multimodal_config

        vc = config.vision_config
        vit_config = VitConfig(
            hidden_size=vc.hidden_size,
            intermediate_size=vc.intermediate_size,
            num_hidden_layers=vc.num_hidden_layers,
            num_attention_heads=vc.num_attention_heads,
            num_key_value_heads=vc.num_key_value_heads,
            head_dim=vc.head_dim,
            hidden_act=vc.hidden_act,
            layer_norm_eps=vc.layer_norm_eps,
            image_default_input_size=(vc.image_size[0], vc.image_size[1]),
            image_patch_size=vc.patch_size,
            image_num_pos=vc.num_position_embeddings,
        )

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.vision_backbone = Molmo3VisionBackbone(
                vit_config=vit_config,
                adapter_config=config.adapter_config,
                patch_pos_embed_size=config.patch_position_embedding_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "vision_backbone"),
            )

        with self._mark_language_model(vllm_config):
            self.model = Molmo3TextModel(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "model"),
            )

        self.img_patch_id = config.image_patch_id
        self.img_low_res_id = config.image_low_res_id

        hf_text_config = config.get_text_config()
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                hf_text_config.vocab_size,
                hf_text_config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            self.logits_processor = LogitsProcessor(hf_text_config.vocab_size)
        else:
            self.lm_head = PPMissingLayer()

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def _parse_and_validate_image_input(
        self, **kwargs: object
    ) -> Molmo3ImageInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        if pixel_values is None:
            return None

        token_pooling = kwargs.pop("image_token_pooling", None)
        patch_pos_ids = kwargs.pop("image_patch_pos_ids", None)
        num_pooled_patches = kwargs.pop("image_num_pooled_patches", None)
        num_patches = kwargs.pop("image_num_patches", None)
        image_tokens = kwargs.pop("image_tokens", None)
        num_image_tokens = kwargs.pop("num_image_tokens", None)

        assert isinstance(token_pooling, torch.Tensor)
        assert isinstance(patch_pos_ids, torch.Tensor)
        assert isinstance(num_pooled_patches, torch.Tensor)
        assert isinstance(num_patches, torch.Tensor)
        assert isinstance(image_tokens, torch.Tensor)
        assert isinstance(num_image_tokens, torch.Tensor)

        return Molmo3ImageInputs(
            pixel_values=pixel_values,
            token_pooling=_offset_token_pooling(
                token_pooling, num_pooled_patches, num_patches
            ),
            patch_pos_ids=patch_pos_ids,
            num_pooled_patches=num_pooled_patches,
            image_tokens=image_tokens,
            num_image_tokens=num_image_tokens,
        )

    def _parse_and_validate_video_input(
        self, **kwargs: object
    ) -> Molmo3VideoInputs | None:
        pixel_values_videos = kwargs.pop("pixel_values_videos", None)
        if pixel_values_videos is None:
            return None

        token_pooling = kwargs.pop("video_token_pooling", None)
        patch_pos_ids = kwargs.pop("video_patch_pos_ids", None)
        num_pooled_patches = kwargs.pop("video_num_pooled_patches", None)
        num_patches = kwargs.pop("video_num_patches", None)
        video_tokens = kwargs.pop("video_tokens", None)
        num_video_tokens = kwargs.pop("num_video_tokens", None)

        assert isinstance(token_pooling, torch.Tensor)
        assert isinstance(patch_pos_ids, torch.Tensor)
        assert isinstance(num_pooled_patches, torch.Tensor)
        assert isinstance(num_patches, torch.Tensor)
        assert isinstance(video_tokens, torch.Tensor)
        assert isinstance(num_video_tokens, torch.Tensor)

        return Molmo3VideoInputs(
            pixel_values_videos=pixel_values_videos,
            token_pooling=_offset_token_pooling(
                token_pooling, num_pooled_patches, num_patches
            ),
            patch_pos_ids=patch_pos_ids,
            num_pooled_patches=num_pooled_patches,
            video_tokens=video_tokens,
            num_video_tokens=num_video_tokens,
        )

    def _parse_and_validate_multimodal_inputs(
        self, **kwargs: object
    ) -> Molmo3MultiModalInputs:
        modalities: Molmo3MultiModalInputs = {}
        for input_key in kwargs:
            if input_key == "pixel_values" and "images" not in modalities:
                modalities["images"] = self._parse_and_validate_image_input(**kwargs)
            if input_key == "pixel_values_videos" and "videos" not in modalities:
                modalities["videos"] = self._parse_and_validate_video_input(**kwargs)
        return modalities

    def _embed_visual_tokens(
        self,
        features_flat: torch.Tensor,
        num_pooled_patches: torch.Tensor,
        tokens: torch.Tensor,
        num_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        assert len(features_flat) == int(num_pooled_patches.sum())
        features_list = features_flat.split(num_pooled_patches.tolist(), dim=0)
        tokens_list = tokens.split(num_tokens.tolist(), dim=0)
        out: list[torch.Tensor] = []
        for features_i, tokens_i in zip(features_list, tokens_list):
            is_feature = tokens_i == self.img_patch_id
            if self.img_low_res_id is not None:
                is_feature = is_feature | (tokens_i == self.img_low_res_id)
                embed_ids = torch.where(
                    tokens_i == self.img_low_res_id, self.img_patch_id, tokens_i
                )
            else:
                embed_ids = tokens_i
            out_features = self.get_language_model().embed_input_ids(embed_ids)
            patch_indices = is_feature.nonzero(as_tuple=True)[0]
            # Molmo3 replaces vision patch token embeddings rather than adding.
            out_features.index_copy_(
                0, patch_indices, features_i.to(out_features.dtype)
            )
            out.append(out_features)
        return tuple(out)

    def _process_image_input(
        self, image_input: Molmo3ImageInputs
    ) -> tuple[torch.Tensor, ...]:
        image_features_flat = self.vision_backbone(
            images=image_input["pixel_values"].unsqueeze(0),
            token_pooling=image_input["token_pooling"].unsqueeze(0),
            patch_pos_ids=image_input["patch_pos_ids"].unsqueeze(0),
        )
        return self._embed_visual_tokens(
            image_features_flat,
            image_input["num_pooled_patches"],
            image_input["image_tokens"],
            image_input["num_image_tokens"],
        )

    def _process_video_input(
        self, video_input: Molmo3VideoInputs
    ) -> tuple[torch.Tensor, ...]:
        video_features_flat = self.vision_backbone(
            images=video_input["pixel_values_videos"].unsqueeze(0),
            token_pooling=video_input["token_pooling"].unsqueeze(0),
            patch_pos_ids=video_input["patch_pos_ids"].unsqueeze(0),
        )
        return self._embed_visual_tokens(
            video_features_flat,
            video_input["num_pooled_patches"],
            video_input["video_tokens"],
            video_input["num_video_tokens"],
        )

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings | None:
        modalities = self._parse_and_validate_multimodal_inputs(**kwargs)
        if not modalities:
            return []

        multimodal_embeddings: tuple[torch.Tensor, ...] = ()
        for modality in modalities:
            if modality == "images":
                image_input = modalities["images"]
                assert image_input is not None
                multimodal_embeddings += self._process_image_input(image_input)
            if modality == "videos":
                video_input = modalities["videos"]
                assert video_input is not None
                multimodal_embeddings += self._process_video_input(video_input)
        return multimodal_embeddings

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.img_low_res_id is not None:
            input_ids = torch.where(
                input_ids == self.img_low_res_id, self.img_patch_id, input_ids
            )
        return super().embed_input_ids(
            input_ids,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.LongTensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None

        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        weights = _get_weights_with_merged_embedding(weights)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="model",
            connector="vision_backbone.image_projector",
            tower_model="vision_backbone",
        )
