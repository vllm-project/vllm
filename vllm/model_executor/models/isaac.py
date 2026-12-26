# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers.image_processing_utils import BatchFeature

from vllm.config import ModelConfig, VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.distributed import parallel_state
from vllm.distributed import utils as dist_utils
from vllm.inputs import MultiModalDataDict
from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsEncoderCudaGraph,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.siglip import SiglipMLP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    StageMissingLayer,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import ImageSize, MultiModalDataItems
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
    cached_encode,
)
from vllm.sequence import IntermediateTensors
from vllm.tokenizers import cached_tokenizer_from_config
from vllm.transformers_utils.config import patch_rope_parameters
from vllm.transformers_utils.configs.isaac import (
    IsaacConfig,
    PixelShuffleSiglip2VisionConfig,
)
from vllm.transformers_utils.processors.isaac import (
    IsaacImageProcessor,
    IsaacProcessor,
    get_image_size_for_max_num_patches,
)
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .vision import (
    get_fp8_padded_hidden_size,
    get_vit_attn_backend,
    is_vit_use_data_parallel,
)

if TYPE_CHECKING:
    from vllm.v1.worker.encoder_cudagraph_defs import (
        EncoderCudaGraphCaptureInputs,
        EncoderCudaGraphConfig,
        EncoderCudaGraphReplayBuffers,
        EncoderItemSpec,
    )


def create_cumulative_seq_lengths(
    seq_sizes: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create cumulative sequence lengths for variable-length attention."""
    cu_seqlens = torch.zeros(len(seq_sizes) + 1, dtype=torch.int32, device=device)
    cu_seqlens[1:] = seq_sizes.cumsum(0)
    max_seqlen = (
        seq_sizes.max()
        if len(seq_sizes) > 0
        else torch.tensor(0, dtype=torch.int32, device=device)
    )
    return cu_seqlens, max_seqlen


class Siglip2VariableSequenceEmbeddings(nn.Module):
    def __init__(self, config: PixelShuffleSiglip2VisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.patch_size = config.patch_size

        self.patch_embedding = ReplicatedLinear(
            input_size=config.num_channels * self.patch_size * self.patch_size,
            output_size=self.embed_dim,
            return_bias=False,
        )

        self.num_patches = config.num_patches
        self.position_embedding_size = int(self.num_patches**0.5)
        self.position_embedding = nn.Embedding(self.num_patches, self.embed_dim)

    def get_packed_pos_embeds(
        self,
        spatial_shapes: Sequence[tuple[int, int]],
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Compute packed bilinearly interpolated positional embeddings."""
        pos_weight = self.position_embedding.weight
        if device is not None and pos_weight.device != device:
            pos_weight = pos_weight.to(device=device, non_blocking=True)
        source_dtype = pos_weight.dtype

        total_tokens = sum(h * w for h, w in spatial_shapes)
        if total_tokens == 0:
            return torch.empty(
                (0, self.embed_dim),
                device=pos_weight.device,
                dtype=source_dtype,
            )

        pos_4d = (
            pos_weight.reshape(
                self.position_embedding_size, self.position_embedding_size, -1
            )
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        # Upcast on CPU because antialias is unsupported for bf16/fp16 on CPU.
        if pos_4d.device.type == "cpu":
            pos_4d = pos_4d.to(torch.float32)

        packed_pos_embeds = torch.empty(
            (total_tokens, self.embed_dim),
            device=pos_weight.device,
            dtype=source_dtype,
        )
        offset = 0
        for height, width in spatial_shapes:
            length = height * width
            if length <= 0:
                continue
            if height > 0 and width > 0:
                resized = F.interpolate(
                    pos_4d,
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                resized = resized.reshape(self.embed_dim, length).transpose(0, 1)
            else:
                resized = pos_4d.reshape(
                    self.embed_dim,
                    self.position_embedding_size * self.position_embedding_size,
                ).transpose(0, 1)[:length]
            packed_pos_embeds[offset : offset + length] = resized.to(source_dtype)
            offset += length
        return packed_pos_embeds

    def positional_embeddings(
        self, packed_seq_patches: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        _seq_patches, _seq_sizes, spatial_shapes = packed_seq_patches
        spatial_shapes_cpu = (
            spatial_shapes
            if spatial_shapes.device.type == "cpu"
            else spatial_shapes.cpu()
        )
        shapes_list = [(int(h), int(w)) for h, w in spatial_shapes_cpu.tolist()]
        return self.get_packed_pos_embeds(shapes_list)

    def forward(
        self,
        packed_seq_patches: tuple[
            torch.Tensor, torch.Tensor | None, torch.Tensor | None
        ],
        *,
        pos_embeds: torch.Tensor | None = None,
    ):
        seq_patches, _seq_sizes, _spatial_shapes = packed_seq_patches

        target_weight = self.patch_embedding.weight
        if (
            seq_patches.device != target_weight.device
            or seq_patches.dtype != target_weight.dtype
        ):
            seq_patches = seq_patches.to(
                device=target_weight.device,
                dtype=target_weight.dtype,
                non_blocking=True,
            )
        patch_embeds = self.patch_embedding(seq_patches)
        if pos_embeds is None:
            assert _seq_sizes is not None and _spatial_shapes is not None
            pos_embeds = self.positional_embeddings(
                (seq_patches, _seq_sizes, _spatial_shapes)
            )

        # Flatten patch embeddings to match positional embeddings format
        if patch_embeds.dim() == 3:
            patch_embeds = patch_embeds.view(-1, patch_embeds.size(-1))

        # Add positional embeddings to patch embeddings
        embeddings = patch_embeds + pos_embeds
        return embeddings


def build_pixel_shuffle_gather_idx(
    spatial_shapes: Sequence[tuple[int, int]],
    scale_factor: int,
    device: torch.device,
) -> torch.Tensor:
    """Build 1D pixel-shuffle gather indices on CPU and transfer async to GPU."""
    r = int(scale_factor)
    if r < 2:
        raise ValueError("`scale_factor` must be >= 2")
    if not spatial_shapes:
        return torch.empty(0, dtype=torch.int64, device=device)

    chunks: list[np.ndarray] = []
    tok_offset = 0
    for h, w in spatial_shapes:
        if h % r != 0 or w % r != 0:
            raise AssertionError(
                "Every (H,W) in `token_grids` must be divisible by "
                f"scale_factor={r}, got ({h}, {w})"
            )
        seq_len = h * w
        if seq_len <= 0:
            continue
        grid = (
            np.arange(tok_offset, tok_offset + seq_len, dtype=np.int64)
            .reshape(h // r, r, w // r, r)
            .transpose(0, 2, 1, 3)
            .reshape(-1)
        )
        chunks.append(grid)
        tok_offset += seq_len

    if not chunks:
        return torch.empty(0, dtype=torch.int64, device=device)
    gather_idx_np = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
    return async_tensor_h2d(gather_idx_np, device=device, dtype=torch.int64)


def create_pixel_shuffle_index_map(
    seq_sizes: torch.Tensor,
    token_grids: torch.Tensor,
    scale_factor: int = 1,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build a gather-index map that tells us, for every *output* token after
    pixel-shuffle, which `scale_factor**2` *input* tokens are being merged.

    Args:
    ----
    seq_sizes     : (num_images,)  - #patches in each image (row-major order)
    token_grids   : (num_images,2) - (height, width) for every image
    scale_factor  : spatial down-scale factor (≥2)
    device        : (optional) overrides `seq_sizes.device`

    Returns:
    -------
    gather_idx : (new_total_seq_len, scale_factor**2) int64 tensor.
                 gather_idx[i, j] is the *flat* index into the *original*
                 packed sequence for the j-th sub-patch that forms the
                 i-th output token.

    """
    if device is None:
        device = seq_sizes.device

    r = int(scale_factor)
    if r < 2:
        raise ValueError("`scale_factor` must be ≥ 2")

    # Safety: all spatial dims must be divisible by r
    if not ((token_grids[:, 0] % r == 0).all() and (token_grids[:, 1] % r == 0).all()):
        raise AssertionError(
            "Every (H,W) in `token_grids` must be divisible by "
            f"scale_factor={r}, got {token_grids.tolist()}"
        )

    gather_chunks: list[torch.Tensor] = []
    tok_offset = 0

    for seq_len, (h, w) in zip(seq_sizes.tolist(), token_grids.tolist(), strict=False):
        # Build the (H, W) grid of flat indices for this image
        grid = torch.arange(seq_len, device=device, dtype=torch.int64) + tok_offset
        grid = grid.view(h, w)  # (H, W)

        # -------- identical ordering to your fixed-res routine --------
        # Step 1: split width into blocks of r
        grid = grid.view(h, w // r, r)  # (H, W/r, r)
        # Step 2: now split height into blocks of r
        grid = grid.view(h // r, r, w // r, r)  # (H/r, r, W/r, r)
        # Step 3: final permutation to (H/r, W/r, r, r)
        grid = grid.permute(0, 2, 1, 3).contiguous()  # (H/r, W/r, r, r)
        # Step 4: each (r, r) block forms one output token
        gather_chunks.append(grid.reshape(-1, r * r))  # (H*W / r², r²)

        tok_offset += seq_len

    # Concatenate over all images in the packed batch
    gather_idx = torch.cat(gather_chunks, dim=0)  # (Σ_i HᵢWᵢ/r², r²)
    return gather_idx


def pixel_shuffle_varlen(
    x: torch.Tensor,
    token_grids: torch.Tensor,
    scale_factor: int = 1,
) -> torch.Tensor:
    r"""Apply pixel shuffle to a packed vision sequence without unpacking per image.

    Args:
        x (`torch.Tensor`):
            Concatenated vision embeddings. Accepts `(seq_len, hidden_size)` or
            `(1, seq_len, hidden_size)` shapes produced by stacking image
            patches.
        token_grids (`torch.Tensor`):
            Integer tensor of shape `(num_images, 2)` whose rows give the
            `(height, width)` patch grid sizes corresponding to each image
            segment inside `x`.
        scale_factor (`int`, *optional*, defaults to 1):
            Spatial down-sampling factor specific to pixel shuffle. Values
            greater than one merge `scale_factor**2` neighboring patches into a
            single embedding channel-group.

    Returns:
        `torch.Tensor`: Pixel-shuffled embeddings with shape matching the input
        convention: `(seq_len, hidden_size * scale_factor**2)` when the input
        was 2D, or `(1, seq_len, hidden_size * scale_factor**2)` if the
        singleton batch dimension was present.

    Raises:
        ValueError: If more than one batch item is provided.

    """
    keep_batch_dim = x.dim() == 3
    if keep_batch_dim:
        if x.size(0) != 1:
            raise AssertionError("Packed sequence is expected to have batch_size == 1")
        x_ = x.squeeze(0)  # (seq, embed)
    else:
        x_ = x  # (seq, embed)

    embed_dim = x_.size(-1)
    r = int(scale_factor)

    # Calculate seq_sizes from token_grids
    seq_sizes = torch.prod(token_grids, dim=-1)

    # Build index map and gather in one go
    gather_idx = create_pixel_shuffle_index_map(
        seq_sizes=seq_sizes,
        token_grids=token_grids,
        scale_factor=r,
        device=x_.device,
    )  # (new_seq, r²)

    # Gather → (new_seq, r², embed_dim)
    gathered = x_[gather_idx]  # fancy indexing keeps gradient

    # Merge the r² group dimension into channels to finish the shuffle
    out = gathered.reshape(gathered.size(0), embed_dim * r * r)

    # Restore batch dimension if needed
    if keep_batch_dim:
        out = out.unsqueeze(0)
    return out


# ============================================================================
# Configuration
# ============================================================================


def _get_patch_limits(model_config: ModelConfig) -> tuple[int, int]:
    """Resolve Isaac's startup patch limits from the model and mm_processor_kwargs.

    Values in images_kwargs take precedence over flat processor overrides.
    """
    config = model_config.hf_config
    mm_config = model_config.multimodal_config
    kwargs = (mm_config.mm_processor_kwargs if mm_config is not None else None) or {}
    if isinstance(images_kwargs := kwargs.get("images_kwargs"), Mapping):
        kwargs = {**kwargs, **images_kwargs}

    max_patches = kwargs.get(
        "max_num_patches", getattr(config, "vision_max_num_patches", 256)
    )
    min_patches = kwargs.get(
        "min_num_patches", getattr(config, "vision_min_num_patches", None)
    )
    if min_patches is None:
        min_patches = 256
    if not isinstance(min_patches, (int, str)) or not isinstance(
        max_patches, (int, str)
    ):
        raise ValueError("Isaac patch limits must be integers.")
    max_patches = int(max_patches)
    return min(int(min_patches), max_patches), max_patches


class IsaacProcessingInfo(BaseProcessingInfo):
    @cached_property
    def _patch_limits(self) -> tuple[int, int]:
        return _get_patch_limits(self.ctx.model_config)

    def get_hf_config(self) -> IsaacConfig:
        if hasattr(self.ctx, "get_hf_config"):
            original_config = self.ctx.get_hf_config()
            min_patches, max_patches = self._patch_limits
            # Map HF config parameters to our vLLM config parameters
            return IsaacConfig(
                # Vision parameters - map from HF names
                vision_config=getattr(original_config, "vision_config", None),
                vision_patch_size=getattr(original_config, "video_patch_size", 16),
                vision_max_num_patches=max_patches,
                vision_min_num_patches=min_patches,
                pixel_shuffle_scale=getattr(original_config, "pixel_shuffle_scale", 1),
                max_sequence_length=getattr(
                    original_config, "max_sequence_length", 16384
                ),
                vision_token=getattr(original_config, "vision_token", "<image>"),
                vision_attn_implementation=getattr(
                    original_config, "vision_attn_implementation", None
                ),
            )
        return IsaacConfig()

    def get_image_processor(self, **kwargs) -> IsaacImageProcessor:
        # IsaacProcessor forwards scoped image kwargs at call time. Rescaling
        # and normalization must stay together on the configured device.
        kwargs.pop("images_kwargs", None)
        kwargs.pop("do_rescale", None)
        kwargs["do_normalize"] = not self.ctx.get_mm_config().mm_device_do_normalize
        min_patches, max_patches = self._patch_limits
        kwargs.setdefault("vision_min_num_patches", min_patches)
        kwargs.setdefault("vision_max_num_patches", max_patches)
        return IsaacImageProcessor(**kwargs)

    def get_hf_processor(self, **kwargs) -> IsaacProcessor:
        hf_config = self.get_hf_config()

        return IsaacProcessor(
            tokenizer=self.get_tokenizer(),
            image_processor=self.get_image_processor(**kwargs),
            image_token=hf_config.vision_token,
        )

    def get_image_size_with_most_features(self) -> ImageSize:
        hf_config = self.get_hf_config()
        # Get target dimensions
        target_height, target_width = get_image_size_for_max_num_patches(
            9999999,
            9999999,
            hf_config.video_patch_size,
            hf_config.vision_max_num_patches,
            min_num_patches=hf_config.vision_min_num_patches,
            pixel_shuffle_scale=hf_config.pixel_shuffle_scale,
        )
        return ImageSize(width=target_width, height=target_height)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None}

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> Mapping[str, int]:
        hf_config = self.get_hf_config()
        num_vision_tokens = hf_config.vision_max_num_patches // (
            hf_config.pixel_shuffle_scale**2
        )
        return {"image": num_vision_tokens}


class IsaacDummyInputsBuilder(BaseDummyInputsBuilder[IsaacProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_images = mm_counts.get("image", 0)

        hf_processor = self.info.get_hf_processor()
        image_token: str = hf_processor.image_token

        return image_token * num_images

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        target_width, target_height = self.info.get_image_size_with_most_features()

        return {
            "image": self._get_dummy_images(
                width=target_width,
                height=target_height,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            ),
        }


class IsaacImagePixelInputs(TensorSchema):
    """Schema for validating Isaac image inputs.

    Dimensions:
        - np: Number of patches
        - d: Patch dimension
        - ni: Number of images

    The schema enforces:
        - pixel_values must be 2D: (num_patches, patch_dim)
        - image_grid_thw must be 2D: (num_images, 3)
          where 3 represents [T, H, W]
    """

    pixel_values: Annotated[
        torch.Tensor,
        TensorShape("np", "d"),
    ]

    image_grid_thw: Annotated[
        torch.Tensor,
        TensorShape("ni", 3),
    ]


class IsaacMultiModalProcessor(BaseMultiModalProcessor):
    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        # Configure multimodal fields for Isaac model
        image_grid_thw = hf_inputs.get("image_grid_thw", torch.empty((0, 3)))
        image_grid_sizes = image_grid_thw.prod(-1)

        return {
            "pixel_values": MultiModalFieldConfig.flat_from_sizes(
                "image", image_grid_sizes
            ),
            "image_grid_thw": MultiModalFieldConfig.batched("image", keep_on_cpu=True),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        image_processor = self.info.get_image_processor(**hf_processor_mm_kwargs)
        tokenizer = self.info.get_tokenizer()
        image_pad_token_ids = cached_encode(
            tokenizer, "<|image_pad|>", add_special_tokens=False
        )

        pixel_shuffle_scale = getattr(image_processor, "pixel_shuffle_scale", 2)
        merge_length = pixel_shuffle_scale**2

        def get_replacement_isaac(item_idx: int):
            out_item = out_mm_kwargs["image"][item_idx]
            grid_thw = out_item["image_grid_thw"].data
            assert isinstance(grid_thw, torch.Tensor)

            feature_size = int(grid_thw.prod()) // merge_length
            repl_full = image_pad_token_ids * feature_size
            return PromptUpdateDetails.select_token_ids(repl_full, image_pad_token_ids)

        return [
            PromptReplacement(
                modality="image",
                target=cached_encode(tokenizer, "<image>", add_special_tokens=False),
                replacement=get_replacement_isaac,
            )
        ]


class Siglip2VisionAttention(nn.Module):
    def __init__(
        self,
        config: PixelShuffleSiglip2VisionConfig,
        quant_config: QuantizationConfig | None = None,
        *,
        prefix: str = "",
    ) -> None:
        super().__init__()

        use_data_parallel = is_vit_use_data_parallel()
        self.tp_size = (
            1
            if use_data_parallel
            else parallel_state.get_tensor_model_parallel_world_size()
        )
        self.tp_rank = parallel_state.get_tensor_model_parallel_rank()
        self.hidden_size_per_attention_head = dist_utils.divide(
            config.hidden_size, config.num_attention_heads
        )
        self.num_attention_heads_per_partition = dist_utils.divide(
            config.num_attention_heads, self.tp_size
        )

        self.qkv_proj = QKVParallelLinear(
            hidden_size=config.hidden_size,
            head_size=self.hidden_size_per_attention_head,
            total_num_heads=config.num_attention_heads,
            total_num_kv_heads=config.num_attention_heads,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
            disable_tp=use_data_parallel,
        )
        self.out_proj = RowParallelLinear(
            input_size=config.hidden_size,
            output_size=config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
            disable_tp=use_data_parallel,
        )

        self.attn = MMEncoderAttention(
            num_heads=self.num_attention_heads_per_partition,
            head_size=self.hidden_size_per_attention_head,
            scale=self.hidden_size_per_attention_head**-0.5,
            prefix=f"{prefix}.attn",
        )

    def split_qkv(self, qkv: torch.Tensor) -> tuple[torch.Tensor, ...]:
        seq_len, bs, _ = qkv.shape
        q, k, v = qkv.chunk(3, dim=2)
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
        hidden_states: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor | None,
        sequence_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, _, _ = hidden_states.shape
        if batch_size != 1:
            raise ValueError("packed variable-length attention expects batch_size=1")
        x = rearrange(hidden_states, "b s d -> s b d")
        x, _ = self.qkv_proj(x)
        q, k, v = self.split_qkv(x)
        q, k, v = (rearrange(t, "s b h d -> b s h d") for t in (q, k, v))

        context_layer = self.attn(
            query=q,
            key=k,
            value=v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        context_layer = rearrange(context_layer, "b s h d -> s b (h d)").contiguous()

        output, _ = self.out_proj(context_layer)
        output = rearrange(output, "s b d -> b s d")
        return output


class Siglip2EncoderLayer(nn.Module):
    def __init__(
        self,
        config: PixelShuffleSiglip2VisionConfig,
        quant_config: QuantizationConfig | None = None,
        *,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.embed_dim = config.hidden_size
        self.layer_norm1 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.self_attn = Siglip2VisionAttention(
            config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.layer_norm2 = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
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
        max_seqlen: torch.Tensor | None,
        sequence_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states

        hidden_states = self.layer_norm1(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class Siglip2Encoder(nn.Module):
    def __init__(
        self,
        config: PixelShuffleSiglip2VisionConfig,
        quant_config: QuantizationConfig | None = None,
        *,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            [
                Siglip2EncoderLayer(
                    config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{layer_idx}",
                )
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: torch.Tensor | None = None,
        sequence_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = inputs_embeds
        for encoder_layer in self.layers:
            hidden_states = encoder_layer(
                hidden_states,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                sequence_lengths=sequence_lengths,
            )
        return hidden_states


class Siglip2VisionTransformer(nn.Module):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
        }
    )

    def __init__(
        self,
        config: PixelShuffleSiglip2VisionConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        embed_dim = config.hidden_size

        self.embeddings = Siglip2VariableSequenceEmbeddings(config)
        self.pixel_shuffle_scale_factor = config.pixel_shuffle_scale_factor
        self.encoder = Siglip2Encoder(
            config,
            quant_config=quant_config,
            prefix=f"{prefix}.encoder",
        )
        self.post_layernorm = nn.LayerNorm(embed_dim, eps=config.layer_norm_eps)

    def forward(
        self,
        packed_seq_patches: tuple[torch.Tensor, torch.Tensor | None],
        *,
        pos_embeds: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: torch.Tensor | None = None,
        sequence_lengths: torch.Tensor | None = None,
        gather_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""spatial_shapes (`torch.LongTensor` of shape `(batch_size, 2)`):
        Tensor containing the spatial dimensions (height, width)
        of the input images.
        """
        seq_patches, token_grids = packed_seq_patches
        seq_sizes: torch.Tensor | None = None
        if pos_embeds is None or cu_seqlens is None:
            assert token_grids is not None
            seq_sizes = torch.prod(token_grids, dim=-1)

        # Get embeddings from packed sequence
        hidden_states = self.embeddings(
            (seq_patches, seq_sizes, token_grids),
            pos_embeds=pos_embeds,
        )

        # Add a pseudo batch dimension for the encoder
        hidden_states = hidden_states.unsqueeze(0)

        if cu_seqlens is None:
            assert seq_sizes is not None
            cu_seqlens, max_seqlen = create_cumulative_seq_lengths(
                seq_sizes, hidden_states.device
            )

        hidden_states = self.encoder(
            inputs_embeds=hidden_states,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        hidden_states = self.post_layernorm(hidden_states)

        # Remove the pseudo batch dimension we added earlier
        hidden_states = hidden_states.squeeze(0)

        if self.pixel_shuffle_scale_factor > 1:
            if gather_idx is not None:
                r = self.pixel_shuffle_scale_factor
                hidden_states = hidden_states.index_select(0, gather_idx).reshape(
                    -1, hidden_states.size(-1) * r * r
                )
            else:
                assert token_grids is not None
                hidden_states = pixel_shuffle_varlen(
                    x=hidden_states,
                    token_grids=token_grids,
                    scale_factor=self.pixel_shuffle_scale_factor,
                )

        # return last_hidden_state
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


def _resolve_vision_token_id(model_config: ModelConfig, vision_token: str) -> int:
    tokenizer = cached_tokenizer_from_config(model_config)
    assert tokenizer is not None
    return tokenizer.encode(vision_token, add_special_tokens=False)[0]


class IsaacVisionEmbedding(nn.Module):
    def __init__(
        self,
        vision_cfg: PixelShuffleSiglip2VisionConfig,
        hidden_dim: int,
        output_dim: int,
        input_norm: nn.Module,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.input_norm = input_norm
        self.transformer = Siglip2VisionTransformer(
            vision_cfg,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "0"),
        )
        self.linear_fc1 = ColumnParallelLinear(
            hidden_dim,
            4 * hidden_dim,
            bias=False,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "1"),
            return_bias=False,
        )
        self.act = nn.SiLU()
        self.linear_fc2 = RowParallelLinear(
            4 * hidden_dim,
            output_dim,
            bias=False,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "3"),
            return_bias=False,
        )

    def forward(
        self,
        packed_seq_patches: tuple[torch.Tensor, torch.Tensor | None],
        *,
        pos_embeds: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: torch.Tensor | None = None,
        sequence_lengths: torch.Tensor | None = None,
        gather_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        patches, grids = packed_seq_patches
        # Isaac flattens each patch with RGB channels last.
        dtype = self.transformer.embeddings.patch_embedding.params_dtype
        pixels = self.input_norm(patches.reshape(-1, 3), dtype)
        hidden_states = self.transformer(
            (pixels.view_as(patches), grids),
            pos_embeds=pos_embeds,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
            gather_idx=gather_idx,
        )
        hidden_states = self.linear_fc1(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.linear_fc2(hidden_states)
        return hidden_states


@MULTIMODAL_REGISTRY.register_processor(
    IsaacMultiModalProcessor,
    info=IsaacProcessingInfo,
    dummy_inputs=IsaacDummyInputsBuilder,
)
class IsaacForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsEncoderCudaGraph,
    SupportsLoRA,
    SupportsPP,
    SupportsMRoPE,
):
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }

    supports_encoder_tp_data = True
    supports_mm_device_do_normalize = True

    # To ensure correct weight loading and mapping.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "lm_head.": "language_model.lm_head.",
            "model.text_model.lm_head.": "language_model.lm_head.",
            "model.text_model.": "language_model.model.",
            "model.vision_embedding.0": "vision_embedding.transformer",
            "model.vision_embedding.1": "vision_embedding.linear_fc1",
            "model.vision_embedding.2": "vision_embedding.act",
            "model.vision_embedding.3": "vision_embedding.linear_fc2",
            "model.vision_embedding.": "vision_embedding.",
            "model.lm_head.": "language_model.lm_head.",
            "model.": "language_model.model.",
        }
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return "<image>"

        raise ValueError("Only image modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        super().__init__()
        config: IsaacConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config

        head_dim = config.head_dim
        calculated_mrope_section = [
            head_dim // 4,  # 2x more for temporal dim
            head_dim // 8,
            head_dim // 8,
        ]

        self.vision_token_id = _resolve_vision_token_id(
            vllm_config.model_config, config.vision_token
        )
        config.image_token_id = self.vision_token_id

        text_cfg = getattr(config, "text_config", None)
        target_cfg = (
            text_cfg
            if text_cfg is not None and not isinstance(text_cfg, dict)
            else config
        )

        patch_rope_parameters(target_cfg)
        rope_parameters = target_cfg.rope_parameters
        rope_parameters["mrope_section"] = calculated_mrope_section
        # IsaacRotaryEmbedding._combine_axes uses contiguous T/H/W sections
        # even when the checkpoint advertises interleaved M-RoPE.
        rope_parameters.pop("mrope_interleaved", None)
        target_cfg.rope_parameters = rope_parameters

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                architectures=["Qwen3ForCausalLM"],
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

        vision_cfg = config.vision_config
        if vision_cfg is None:
            raise ValueError("IsaacConfig should always have vision_config")
        attn_impl = (
            config.vision_attn_implementation
            if config.vision_attn_implementation is not None
            else getattr(config, "_attn_implementation", None)
        )
        if attn_impl is not None:
            vision_cfg._attn_implementation = attn_impl

        hidden_dim = vision_cfg.hidden_size * (vision_cfg.pixel_shuffle_scale_factor**2)

        with self._mark_tower_model(vllm_config, "image"):
            self.vision_embedding = IsaacVisionEmbedding(
                vision_cfg=vision_cfg,
                hidden_dim=hidden_dim,
                output_dim=config.hidden_size,
                input_norm=build_mm_input_norm(vllm_config.model_config),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "vision_embedding"),
            )

        vision_head_dim = vision_cfg.hidden_size // vision_cfg.num_attention_heads
        self._vision_tp_size = (
            1
            if is_vit_use_data_parallel()
            else parallel_state.get_tensor_model_parallel_world_size()
        )
        self._vision_fp8_padded_hidden_size = get_fp8_padded_hidden_size(
            vision_cfg.num_attention_heads, vision_head_dim
        )
        if (
            not isinstance(self.vision_embedding, StageMissingLayer)
            and len(self.vision_embedding.transformer.encoder.layers) > 0
        ):
            self._vision_attn_backend = (
                self.vision_embedding.transformer.encoder.layers[
                    0
                ].self_attn.attn.attn_backend
            )
        else:
            self._vision_attn_backend = get_vit_attn_backend(
                head_size=vision_head_dim,
                dtype=torch.get_default_dtype(),
            )

    def iter_mm_grid_hw(
        self, input_tokens: list[int], mm_features: list[MultiModalFeatureSpec]
    ) -> Iterator[tuple[int, int, int]]:
        spatial_merge_size = self.config.vision_config.pixel_shuffle_scale_factor
        for mm_feature in sorted(mm_features, key=lambda f: f.mm_position.offset):
            offset = mm_feature.mm_position.offset
            if mm_feature.modality == "image":
                mm_data = mm_feature.data
                assert mm_data is not None
                grid_thw = mm_data["image_grid_thw"].data
                assert isinstance(grid_thw, torch.Tensor)
                t, h, w = grid_thw.tolist()
                assert t == 1, f"Image must have 1 frame, got {t}"
                yield offset, h // spatial_merge_size, w // spatial_merge_size
            else:
                raise ValueError(f"Unsupported modality: {mm_feature.modality}")

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        llm_pos_ids_list: list[np.ndarray] = []
        st = 0
        for offset, llm_grid_h, llm_grid_w in self.iter_mm_grid_hw(
            input_tokens, mm_features
        ):
            text_len = offset - st
            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
            llm_pos_ids_list.append(
                np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx
            )

            grid_indices = np.indices((1, llm_grid_h, llm_grid_w)).reshape(3, -1)
            grid_indices[0, :] = grid_indices[0, :] + text_len + st_idx
            llm_pos_ids_list.append(grid_indices)
            st = offset + llm_grid_h * llm_grid_w

        if st < len(input_tokens):
            st_idx = llm_pos_ids_list[-1][0, -1] + 1 if len(llm_pos_ids_list) > 0 else 0
            text_len = len(input_tokens) - st
            llm_pos_ids_list.append(
                np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx
            )

        llm_positions = np.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)
        mrope_position_delta = (llm_positions.max() + 1 - len(input_tokens)).item()

        return torch.from_numpy(llm_positions), mrope_position_delta

    def _parse_and_validate_image_input(
        self, **kwargs: object
    ) -> IsaacImagePixelInputs | None:
        pixel_values = kwargs.get("pixel_values")
        image_grid_thw = kwargs.get("image_grid_thw")
        if pixel_values is None or image_grid_thw is None:
            return None

        # TensorSchema will automatically validate shapes on initialization
        return IsaacImagePixelInputs(
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )

    @staticmethod
    def _grid_thw_to_cpu(image_grid_thw: torch.Tensor) -> torch.Tensor:
        return (
            image_grid_thw
            if image_grid_thw.device.type == "cpu"
            else image_grid_thw.cpu()
        )

    def _extract_grid_metadata(
        self,
        image_grid_thw: torch.Tensor,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Extract CPU spatial shapes and per-image input/output token counts."""
        grid_thw_cpu = self._grid_thw_to_cpu(image_grid_thw)
        r = self.config.vision_config.pixel_shuffle_scale_factor
        merge_area = r * r
        spatial_shapes: list[tuple[int, int]] = []
        input_lengths: list[int] = []
        output_lengths: list[int] = []
        for _t, h, w in grid_thw_cpu.tolist():
            h_int, w_int = int(h), int(w)
            if r > 1 and (h_int % r != 0 or w_int % r != 0):
                raise AssertionError(
                    "Every (H,W) in `image_grid_thw` must be divisible by "
                    f"scale_factor={r}, got ({h_int}, {w_int})"
                )
            in_len = h_int * w_int
            spatial_shapes.append((h_int, w_int))
            input_lengths.append(in_len)
            output_lengths.append(in_len // merge_area)
        return spatial_shapes, input_lengths, output_lengths

    def _get_execution_device(self, pixel_values: torch.Tensor) -> torch.device:
        if pixel_values.device.type != "cpu":
            return pixel_values.device
        for p in self.vision_embedding.parameters():
            if p.device.type != "cpu":
                return p.device
        return pixel_values.device

    def _prepare_vision_attn_metadata(
        self,
        seq_lens: Sequence[int],
        *,
        device: torch.device,
        pad_to_num_seqs: int | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Prepare backend-specific attention metadata for packed sequences."""
        cu_seqlens_np = np.cumsum([0, *seq_lens], dtype=np.int32)
        if pad_to_num_seqs is not None and len(seq_lens) < pad_to_num_seqs:
            cu_seqlens_np = np.concatenate(
                [
                    cu_seqlens_np,
                    np.full(
                        pad_to_num_seqs - len(seq_lens),
                        cu_seqlens_np[-1],
                        dtype=np.int32,
                    ),
                ]
            )

        attn_backend = self._vision_attn_backend
        sequence_lengths = MMEncoderAttention.maybe_compute_seq_lens(
            attn_backend, cu_seqlens_np, device
        )
        max_seqlen = torch.tensor(
            MMEncoderAttention.compute_max_seqlen(attn_backend, cu_seqlens_np),
            dtype=torch.int32,
        )

        if attn_backend == AttentionBackendEnum.TORCH_SDPA:
            # `torch_sdpa_wrapper` calls `.tolist()` on `cu_seqlens`; keeping it
            # on CPU avoids both H2D and D2H syncs on the eager SDPA path.
            cu_seqlens = torch.from_numpy(cu_seqlens_np)
        else:
            cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(
                attn_backend,
                cu_seqlens_np,
                hidden_size=self.config.vision_config.hidden_size,
                tp_size=self._vision_tp_size,
                device=device,
                fp8_padded_hidden_size=self._vision_fp8_padded_hidden_size,
            )

        return {
            "cu_seqlens": cu_seqlens,
            "max_seqlen": max_seqlen,
            "sequence_lengths": sequence_lengths,
        }

    def _encode_images(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, list[int]]:
        spatial_shapes, input_lengths, output_lengths = self._extract_grid_metadata(
            image_grid_thw
        )
        device = self._get_execution_device(pixel_values)
        embeddings = self.vision_embedding.transformer.embeddings
        if pixel_values.numel() == 0:
            empty_out = torch.empty(
                (0, int(self.config.hidden_size)),
                device=device,
                dtype=self.vision_embedding.linear_fc2.params_dtype,
            )
            return empty_out, output_lengths

        pixel_values = pixel_values.to(device=device, non_blocking=True)
        pos_embeds = embeddings.get_packed_pos_embeds(spatial_shapes, device=device)
        attn_metadata = self._prepare_vision_attn_metadata(input_lengths, device=device)
        r = self.config.vision_config.pixel_shuffle_scale_factor
        gather_idx = (
            build_pixel_shuffle_gather_idx(spatial_shapes, r, device=device)
            if r > 1
            else None
        )

        vision_embeddings = self.vision_embedding(
            (pixel_values, None),
            pos_embeds=pos_embeds,
            cu_seqlens=attn_metadata["cu_seqlens"],
            max_seqlen=attn_metadata["max_seqlen"],
            sequence_lengths=attn_metadata["sequence_lengths"],
            gather_idx=gather_idx,
        )
        return vision_embeddings, output_lengths

    def _process_image_input(
        self,
        image_input: IsaacImagePixelInputs,
    ) -> tuple[torch.Tensor, ...]:
        pixel_values = image_input["pixel_values"]
        image_grid_thw = image_input["image_grid_thw"]
        if pixel_values.numel() == 0:
            return ()

        vision_embeddings, output_lengths = self._encode_images(
            pixel_values, image_grid_thw
        )
        return tuple(vision_embeddings.split(output_lengths))

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings | None:
        image_input = self._parse_and_validate_image_input(**kwargs)
        if image_input is None:
            return ()
        return self._process_image_input(image_input)

    # -- SupportsEncoderCudaGraph protocol methods --

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphConfig

        out_hidden_size = int(self.config.hidden_size)
        if isinstance(self.vision_embedding, StageMissingLayer):
            return EncoderCudaGraphConfig(
                modalities=[],
                buffer_keys=[],
                out_hidden_size=out_hidden_size,
            )

        attn_backend = self._vision_attn_backend
        has_dynamic_fp8 = any(
            bool(getattr(layer.self_attn.attn, "_fp8_dynamic_scale", False))
            for layer in self.vision_embedding.transformer.encoder.layers
        )
        # Non-UVA CPU offloading leaves offloaded parameters on CPU outside
        # forward and stages temporary H2D copies per call.
        weights_on_accelerator = all(
            p.device.type != "cpu" for p in self.vision_embedding.parameters()
        )
        # TORCH_SDPA splits sequences using host .tolist(); dynamic FP8 scales
        # mutate host state and reduce amax across padded tail tokens.
        graph_safe = (
            weights_on_accelerator
            and attn_backend != AttentionBackendEnum.TORCH_SDPA
            and not has_dynamic_fp8
        )
        buffer_keys = [
            "pixel_values_packed",
            "pos_embeds",
            "cu_seqlens",
            "max_seqlen",
        ]
        if self.config.vision_config.pixel_shuffle_scale_factor > 1:
            buffer_keys.append("gather_idx")
        if attn_backend == AttentionBackendEnum.FLASHINFER:
            buffer_keys.append("sequence_lengths")
        padding_logics = MMEncoderAttention.get_cu_seqlens_padding_logics(
            attn_backend, "cu_seqlens"
        )
        return EncoderCudaGraphConfig(
            modalities=["image"] if graph_safe else [],
            buffer_keys=buffer_keys,
            padding_logics=padding_logics,
            out_hidden_size=out_hidden_size,
        )

    def get_max_frames_per_video(self) -> int:
        return 0

    def get_encoder_cudagraph_budget_range(
        self,
        vllm_config: VllmConfig,
    ) -> tuple[int, int]:
        model_config = vllm_config.model_config
        max_budget = min(
            vllm_config.scheduler_config.max_num_batched_tokens,
            model_config.max_model_len,
        )
        min_patches, _ = _get_patch_limits(model_config)
        r = self.config.vision_config.pixel_shuffle_scale_factor
        merge_area = r * r
        min_tokens = max(1, min_patches // merge_area)
        min_budget = min(min_tokens, max_budget)
        return min_budget, max_budget

    def get_encoder_cudagraph_item_specs(
        self,
        mm_kwargs: dict[str, Any],
    ) -> list[EncoderItemSpec]:
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

        _, input_lengths, output_lengths = self._extract_grid_metadata(
            mm_kwargs["image_grid_thw"]
        )
        return [
            EncoderItemSpec(input_size=in_len, output_tokens=out_len)
            for in_len, out_len in zip(input_lengths, output_lengths)
        ]

    def select_encoder_cudagraph_items(
        self,
        mm_kwargs: dict[str, Any],
        indices: list[int],
    ) -> dict[str, Any]:
        pixel_values = mm_kwargs["pixel_values"]
        image_grid_thw_cpu = self._grid_thw_to_cpu(mm_kwargs["image_grid_thw"])
        num_items = image_grid_thw_cpu.shape[0]

        if not indices:
            return {
                "pixel_values": pixel_values[:0],
                "image_grid_thw": image_grid_thw_cpu[:0],
            }

        if indices == list(range(num_items)):
            return {
                "pixel_values": pixel_values,
                "image_grid_thw": image_grid_thw_cpu,
            }

        _, input_lengths, _ = self._extract_grid_metadata(image_grid_thw_cpu)
        cum_patches = [0]
        for length in input_lengths:
            cum_patches.append(cum_patches[-1] + length)

        parts = [pixel_values[cum_patches[i] : cum_patches[i + 1]] for i in indices]
        selected_pv = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        return {
            "pixel_values": selected_pv,
            "image_grid_thw": image_grid_thw_cpu[indices],
        }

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
        from vllm.v1.worker.encoder_cudagraph_defs import (
            EncoderCudaGraphCaptureInputs,
        )

        del max_frames_per_batch, dtype, path, axis_keys
        r = self.config.vision_config.pixel_shuffle_scale_factor
        total_input_tokens = token_budget * (r * r)

        embeddings = self.vision_embedding.transformer.embeddings
        patch_dim = embeddings.patch_embedding.input_size
        patch_dtype = (
            self.vision_embedding.input_norm.input_dtype
            or embeddings.patch_embedding.params_dtype
        )
        embed_dim = embeddings.embed_dim
        pos_dtype = embeddings.position_embedding.weight.dtype

        attn_metadata = self._prepare_vision_attn_metadata(
            [total_input_tokens],
            device=device,
            pad_to_num_seqs=max_batch_size,
        )
        values: dict[str, torch.Tensor] = {
            "pixel_values_packed": torch.zeros(
                (total_input_tokens, patch_dim), device=device, dtype=patch_dtype
            ),
            "pos_embeds": torch.zeros(
                (total_input_tokens, embed_dim), device=device, dtype=pos_dtype
            ),
        }
        if r > 1:
            values["gather_idx"] = torch.arange(
                total_input_tokens, device=device, dtype=torch.int64
            )
        for key, val in attn_metadata.items():
            if val is not None:
                values[key] = val
        return EncoderCudaGraphCaptureInputs(values=values)

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        from vllm.v1.worker.encoder_cudagraph_defs import (
            EncoderCudaGraphReplayBuffers,
        )

        del max_batch_size, max_frames_per_batch, path
        spatial_shapes, input_lengths, _ = self._extract_grid_metadata(
            mm_kwargs["image_grid_thw"]
        )
        pixel_values = mm_kwargs["pixel_values"]
        device = self._get_execution_device(pixel_values)
        embeddings = self.vision_embedding.transformer.embeddings

        pos_embeds = embeddings.get_packed_pos_embeds(spatial_shapes, device=device)
        attn_metadata = self._prepare_vision_attn_metadata(input_lengths, device=device)
        # Keep the captured max_seqlen upper bound intact across replays.
        attn_metadata.pop("max_seqlen", None)

        values: dict[str, torch.Tensor | None] = {
            "pixel_values_packed": pixel_values.to(device=device, non_blocking=True),
            "pos_embeds": pos_embeds,
        }
        r = self.config.vision_config.pixel_shuffle_scale_factor
        if r > 1:
            values["gather_idx"] = build_pixel_shuffle_gather_idx(
                spatial_shapes, r, device=device
            )
        for key, val in attn_metadata.items():
            if val is not None:
                values[key] = val
        return EncoderCudaGraphReplayBuffers(values=values)

    def encoder_cudagraph_forward(
        self,
        values: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        del path
        return self.vision_embedding(
            (values["pixel_values_packed"], None),
            pos_embeds=values["pos_embeds"],
            cu_seqlens=values["cu_seqlens"],
            max_seqlen=values["max_seqlen"],
            sequence_lengths=values.get("sequence_lengths"),
            gather_idx=values.get("gather_idx"),
        )

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        del path
        vision_embeddings, _ = self._encode_images(
            mm_kwargs["pixel_values"],
            mm_kwargs["image_grid_thw"],
        )
        return vision_embeddings

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        return self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def get_mm_mapping(self) -> MultiModelKeys:
        """Get the module prefix in multimodal models."""
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="vision_embedding.linear_fc2",  # The final linear layer
            tower_model="vision_embedding",
        )
