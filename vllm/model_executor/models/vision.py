# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, Literal, Protocol, TypeAlias, TypeVar

import torch
import torch.nn.functional as F
from transformers import PreTrainedConfig

from vllm.config import MultiModalConfig, get_current_vllm_config_or_none
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backends.registry import AttentionBackendEnum

logger = init_logger(__name__)

_C = TypeVar("_C", bound=PreTrainedConfig)
_C_co = TypeVar("_C_co", bound=PreTrainedConfig, covariant=True)


class _RootConfig(Protocol[_C_co]):
    @property
    def vision_config(self) -> _C_co: ...


class VisionEncoderInfo(ABC, Generic[_C]):
    def __init__(self, hf_config: _RootConfig[_C]) -> None:
        super().__init__()

        self.hf_config = hf_config
        self.vision_config = hf_config.vision_config

    @abstractmethod
    def get_num_image_tokens(
        self,
        *,
        image_width: int,
        image_height: int,
    ) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_image_size(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_patch_size(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_patch_grid_length(self) -> int:
        raise NotImplementedError


class VisionLanguageConfig(Protocol):
    @property
    def vision_config(self) -> PreTrainedConfig: ...


def get_vision_encoder_info(hf_config: VisionLanguageConfig) -> VisionEncoderInfo:
    # Avoid circular imports
    from .clip import CLIPEncoderInfo, CLIPVisionConfig
    from .pixtral import PixtralHFEncoderInfo, PixtralVisionConfig
    from .siglip import SiglipEncoderInfo, SiglipVisionConfig

    if isinstance(hf_config.vision_config, CLIPVisionConfig):
        return CLIPEncoderInfo(hf_config)
    if isinstance(hf_config.vision_config, PixtralVisionConfig):
        return PixtralHFEncoderInfo(hf_config)
    if isinstance(hf_config.vision_config, SiglipVisionConfig):
        return SiglipEncoderInfo(hf_config)

    msg = f"Unsupported vision config: {type(hf_config.vision_config)}"
    raise NotImplementedError(msg)


def _get_vit_attn_backend(
    head_size: int,
    dtype: torch.dtype,
    *,
    attn_backend_override: AttentionBackendEnum | None = None,
) -> AttentionBackendEnum:
    """Get the available attention backend for Vision Transformer."""
    return current_platform.get_vit_attn_backend(
        head_size,
        dtype,
        backend=attn_backend_override,
    )


def get_vit_attn_backend(
    head_size: int,
    dtype: torch.dtype,
) -> AttentionBackendEnum:
    """Get the attention backend for Vision Transformer."""
    mm_cfg = get_multimodal_config()
    attn_backend_override = (
        mm_cfg.mm_encoder_attn_backend if mm_cfg is not None else None
    )
    return _get_vit_attn_backend(
        head_size,
        dtype,
        attn_backend_override=attn_backend_override,
    )


def get_multimodal_config() -> MultiModalConfig | None:
    """Return the current `MultiModalConfig`, or `None` when no engine
    config context is active (e.g., during unit tests) or when the current
    `model_config` does not carry a `multimodal_config` (e.g., minimal
    stubs used in tests)."""
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None or vllm_config.model_config is None:
        return None
    return getattr(vllm_config.model_config, "multimodal_config", None)


def get_fp8_padded_hidden_size(num_heads: int, head_dim: int) -> int | None:
    """Return the padded hidden size for FP8 ViT encoder attention, or
    `None` when FP8 is not enabled.

    cuDNN FP8 prefill attention requires `head_dim` to be a multiple of
    16. For non-aligned `head_dim` (e.g. 72), Q/K/V are padded to the
    nearest multiple of 16.
    """
    mm_cfg = get_multimodal_config()
    if mm_cfg is None or mm_cfg.mm_encoder_attn_dtype != "fp8":
        return None
    return num_heads * round_up(head_dim, 16)


def is_vit_use_data_parallel(num_heads: int | None = None) -> bool:
    """Get the tensor parallel type for Vision Transformer."""
    mm_cfg = get_multimodal_config()
    can_split = (
        num_heads % get_tensor_model_parallel_world_size() == 0
        if num_heads is not None
        else None
    )
    if num_heads is not None and not can_split:
        logger.warning_once(
            "The number of vision attention heads is not divisible by "
            "the tensor parallel size. Falling back to data parallelism "
            "for the vision encoder."
        )
        return True
    return mm_cfg is not None and mm_cfg.mm_encoder_tp_mode == "data"


VisionFeatureSelectStrategyStr = Literal["class", "default", "full"]

VisionFeatureSelectStrategy: TypeAlias = (
    VisionFeatureSelectStrategyStr | Callable[[torch.Tensor], torch.Tensor]
)


def _get_vision_feature_selector(
    strategy: VisionFeatureSelectStrategy | str,
) -> Callable[[torch.Tensor], torch.Tensor]:
    if callable(strategy):
        return strategy

    # https://github.com/huggingface/transformers/blob/cd74917ffc3e8f84e4a886052c5ab32b7ac623cc/src/transformers/models/clip/modeling_clip.py#L762
    if strategy == "class":
        return lambda feats: feats[:, :1, :]

    # https://github.com/huggingface/transformers/blob/4a02bc7004285bdb12cc033e87ad2578ce2fa900/src/transformers/models/llava/modeling_llava.py#L196
    if strategy == "default":
        return lambda feats: feats[:, 1:, :]

    if strategy == "full":
        return lambda feats: feats

    raise ValueError(f"Unexpected feature select strategy: {strategy!r}")


def get_num_selected_vision_tokens(
    num_vision_tokens: int,
    strategy: VisionFeatureSelectStrategy | str,
) -> int:
    if callable(strategy):
        dummy_features = torch.empty(1, num_vision_tokens, 64)  # [B, L, D]
        dummy_selected_features = strategy(dummy_features)
        return dummy_selected_features.shape[1]

    if strategy == "class":
        return 1

    if strategy == "default":
        return num_vision_tokens - 1

    if strategy == "full":
        return num_vision_tokens

    raise ValueError(f"Unexpected feature select strategy: {strategy!r}")


def resolve_visual_encoder_outputs(
    encoder_outputs: torch.Tensor | list[torch.Tensor],
    post_layer_norm: torch.nn.LayerNorm | None,
    *,
    select_layers: list[int] | None = None,
    max_possible_layers: int | None = None,
    last_hs_proc: Callable[[torch.Tensor], torch.Tensor] | None = None,
    feature_select_strategy: VisionFeatureSelectStrategy | None = None,
) -> torch.Tensor:
    """Given the outputs a visual encoder module that may correspond to the
    output of the last layer, or a list of hidden states to be stacked,
    handle post normalization and resolve it into a single output tensor.

    Args:
        encoder_outputs: Output of encoder's last layer or all hidden states.
        post_layer_norm: Post norm to apply to the output of the encoder.
        select_layers: Optional layer indices to grab from the encoder
            outputs; if provided, encoder outputs must be a list.
        max_possible_layers: Total layers in the fully loaded visual encoder.
        last_hs_proc: Optional callable to be applied to the last layer if it
            is used, e.g., pooling head for Siglip. This is done prior to
            feature selection and layer normalization. If select_layers are
            provided, the output of last_hs_proc must be able to be
            concatenated with the other select_layers along the last dimension.
        feature_select_strategy: Defines how to select the hidden states
            from each layer.

    """
    if select_layers is None:
        if not isinstance(encoder_outputs, torch.Tensor):
            raise ValueError(
                "Expected only a single encoder output when "
                "`select_layers` is not provided"
            )

        # Preprocess the encoder outputs as needed, e.g., map head
        # and layer norm for siglip, which runs before feature selection
        if last_hs_proc is not None:
            encoder_outputs = last_hs_proc(encoder_outputs)

        if feature_select_strategy is not None:
            select_features = _get_vision_feature_selector(feature_select_strategy)
            encoder_outputs = select_features(encoder_outputs)

        if post_layer_norm is not None:
            return post_layer_norm(encoder_outputs)

        return encoder_outputs

    if max_possible_layers is None:
        raise ValueError(
            "`max_possible_layers` must be provided alongside `select_layers`"
        )

    # Get the hidden states corresponding to the layer indices.
    # Negative values are relative to the full visual encoder,
    # so offset them depending on how many layers were loaded.
    # NOTE: this assumes that encoder_outputs is a list containing
    # the inputs to the visual encoder, followed by the hidden states
    # of each layer.
    num_loaded_layers = len(encoder_outputs) - 1
    offset = max_possible_layers - num_loaded_layers
    hs_pool = [
        encoder_outputs[layer_idx]
        if layer_idx >= 0
        else encoder_outputs[layer_idx + offset]
        for layer_idx in select_layers
    ]

    uses_last_layer = select_layers[-1] in (max_possible_layers - 1, -1)
    if last_hs_proc is not None and uses_last_layer:
        hs_pool[-1] = last_hs_proc(hs_pool[-1])

    if feature_select_strategy is not None:
        select_features = _get_vision_feature_selector(feature_select_strategy)
        hs_pool = [select_features(hs) for hs in hs_pool]

    # Apply post-norm on the final hidden state if we are using it
    if post_layer_norm is not None and uses_last_layer:
        hs_pool[-1] = post_layer_norm(hs_pool[-1])

    return torch.cat(hs_pool, dim=-1)


def run_dp_sharded_vision_model(
    image_input: torch.Tensor, vision_model: torch.nn.Module
) -> torch.Tensor:
    """Run a vision model with data parallelism (DP) sharding. The function
    will shard the input image tensor on the first dimension and run the vision
    model

    Args:
        image_input (torch.Tensor): Image input tensor.
        vision_model (torch.nn.Module): Vision model.

    Returns:
        torch.Tensor: Output image embeddings

    """
    num_chunks = image_input.shape[0]
    mp_world_size = get_tensor_model_parallel_world_size()
    num_chunks_per_rank = (num_chunks + mp_world_size - 1) // mp_world_size
    num_padded_chunks = num_chunks_per_rank * mp_world_size - num_chunks
    pad = (0,) * (2 * (image_input.dim() - 1)) + (0, num_padded_chunks)
    image_input_padded = torch.nn.functional.pad(image_input, pad)
    rank = get_tensor_model_parallel_rank()
    image_input_per_rank = image_input_padded[
        rank * num_chunks_per_rank : (rank + 1) * num_chunks_per_rank, ...
    ]

    vision_embeddings = vision_model(image_input_per_rank)
    # Ensure tensor is contiguous before all_gather
    vision_embeddings = vision_embeddings.contiguous()
    vision_embeddings = tensor_model_parallel_all_gather(vision_embeddings, dim=0)
    vision_embeddings = vision_embeddings[:num_chunks, ...]
    return vision_embeddings


def get_load_balance_assignment(
    sizes: list[int],
    num_gpus: int = 2,
) -> tuple[list[int], list[int], list[int]]:
    """Generate load balancing assignment and metadata
    for distributing data across GPUs.
    The load is determined by the total image sizes,
    not the number of images.

    Args:
        sizes: The size of each image
        num_gpus: Number of GPUs to balance across

    Returns:
        shuffle_indices:
            Indices to reorder data for balanced loading
        gpu_sample_counts:
            Number of samples assigned to each GPU
        grouped_sizes_per_gpu:
            Total size assigned to each GPU

    Example:
        ```
        sizes = [1000, 100, 200, 50]
        num_gpus = 2
        ```

    """
    n_samples = len(sizes)

    # Handle edge cases
    if n_samples == 0:
        return [], [0] * num_gpus, [0] * num_gpus

    # Use greedy algorithm - balance by total size, not sample count
    gpu_assignments = [list[int]() for _ in range(num_gpus)]
    gpu_loads = [0] * num_gpus  # This tracks total SIZE, not sample count

    # Sort indices by size (largest first for better load balancing)
    # sizes = [1000, 100, 200, 50]
    # large_to_small_indices = [0, 2, 1, 3]
    large_to_small_indices = sorted(
        range(n_samples), key=lambda i: sizes[i], reverse=True
    )

    for idx in large_to_small_indices:
        # Find GPU with minimum current load (by total size)
        min_gpu = min(range(num_gpus), key=lambda i: gpu_loads[i])
        gpu_assignments[min_gpu].append(idx)
        gpu_loads[min_gpu] += sizes[idx]

    # Create shuffle indices and counts
    shuffle_indices = list[int]()
    gpu_sample_counts = list[int]()
    for gpu_id in range(num_gpus):
        # GPU_0 = [1000] = [0]
        # GPU_1 = [200, 100, 50] = [2, 1, 3]
        # shuffle_indices = [0, 2, 1, 3]
        shuffle_indices.extend(gpu_assignments[gpu_id])
        # GPU_0 = [1]
        # GPU_1 = [3]
        # gpu_sample_counts = [1, 3]
        gpu_sample_counts.append(len(gpu_assignments[gpu_id]))

    return (shuffle_indices, gpu_sample_counts, gpu_loads)


def run_dp_sharded_mrope_vision_model(
    vision_model: torch.nn.Module,
    pixel_values: torch.Tensor,
    grid_thw_list: list[list[int]],
    *,
    rope_type: Literal["rope_3d", "rope_2d"],
) -> tuple[torch.Tensor, ...]:
    """Run a vision model with data parallelism (DP) sharding.
    The function will shard the input image tensor on the
    first dimension and run the vision model.
    This function is used to run the vision model with mrope.

    Args:
        vision_model (torch.nn.Module): Vision model.
        pixel_values (torch.Tensor): Image/Video input tensor.
        grid_thw_list: List of grid dimensions for each image
        rope_type: Type of rope used in the vision model.
                   Different rope types have different dimension to do ViT.
                   "rope_3d" for 3D rope (e.g., Qwen2.5-VL)
                   "rope_2d" for 2D rope (e.g., Kimi-VL)

    Returns:
        torch.Tensor: Output image embeddings

    Example:
        ```
        vision_model.out_hidden_size = 64
        vision_model.spatial_merge_size = 2
        pixel_values.shape = (1350, channel)
        grid_thw_list = [[1, 10, 100], [1, 10, 10], [1, 10, 20], [1, 50]]
        tp_size = 2
        ```

    """
    tp_size = get_tensor_model_parallel_world_size()

    # GPU_0 tp_rank_local = 0
    # GPU_1 tp_rank_local = 1
    tp_rank_local = get_tensor_model_parallel_rank()

    # patches_per_image = [1000, 100, 200, 50]
    patches_per_image = [math.prod(grid_thw) for grid_thw in grid_thw_list]
    # patches_per_image = [0, 1000, 1100, 1300, 1350]
    cum_patches_per_image = [0, *itertools.accumulate(patches_per_image)]

    # Get load balancing assignment with all metadata
    # image_to_tp_rank = [0, 2, 1, 3]
    # gpu_sample_counts = [1, 3]
    # grouped_pixel_values_len = [1000, 350]
    (image_to_tp_rank, gpu_sample_counts, grouped_pixel_values_len) = (
        get_load_balance_assignment(patches_per_image, tp_size)
    )

    # cu_gpu_sample_counts = [0, 1, 4]
    cum_gpu_sample_counts = [0, *itertools.accumulate(gpu_sample_counts)]

    # GPU_0 image_idxs_local = [0]
    # GPU_1 image_idxs_local = [2, 1, 3]
    image_idxs_local = image_to_tp_rank[
        cum_gpu_sample_counts[tp_rank_local] : cum_gpu_sample_counts[tp_rank_local + 1]
    ]

    # Get the pixel values for the local images based on the image_idxs_local
    if len(image_idxs_local) > 0:
        pixel_values_local = torch.cat(
            [
                pixel_values[cum_patches_per_image[i] : cum_patches_per_image[i + 1]]
                for i in image_idxs_local
            ]
        )
    else:
        # Handle case where this rank has no images
        pixel_values_local = torch.empty(
            (0, pixel_values.shape[1]),
            device=pixel_values.device,
            dtype=pixel_values.dtype,
        )
    # embed_dim_reduction_factor = 2 * 2
    if rope_type == "rope_2d":
        embed_dim_reduction_factor = (
            vision_model.merge_kernel_size[0] * vision_model.merge_kernel_size[1]
        )
    else:
        embed_dim_reduction_factor = (
            vision_model.spatial_merge_size * vision_model.spatial_merge_size
        )

    # rope_2d towers pool frames in the patch merger, so t adds no output rows.
    if rope_type == "rope_2d":
        patches_per_output_image = [
            math.prod(grid_thw[-2:]) // embed_dim_reduction_factor
            for grid_thw in grid_thw_list
        ]
    else:
        patches_per_output_image = [
            patch_size // embed_dim_reduction_factor for patch_size in patches_per_image
        ]
    output_len_per_rank = [
        sum(
            patches_per_output_image[i]
            for i in image_to_tp_rank[
                cum_gpu_sample_counts[rank] : cum_gpu_sample_counts[rank + 1]
            ]
        )
        for rank in range(tp_size)
    ]

    # Find the max length across all ranks
    # The output embedding of every DP rank has to be
    # padded to this length for tensor_model_parallel_all_gather
    # to work
    max_len_per_rank = max(output_len_per_rank)
    local_grid_thw_list = [grid_thw_list[i] for i in image_idxs_local]
    # Ranks without images all-gather placeholders of this dtype, so it must
    # match the output dtype of ranks with images; the first parameter's dtype
    # can differ (e.g. an fp32 patch embedding in a bf16 tower).
    embed_dtype = (
        getattr(vision_model, "dtype", None) or next(vision_model.parameters()).dtype
    )

    # Run the vision model on the local pixel_values_local
    if rope_type == "rope_2d":
        if pixel_values_local.shape[0] > 0:
            image_embeds_local = vision_model(
                pixel_values_local, torch.tensor(local_grid_thw_list)
            )
            if isinstance(image_embeds_local, list):
                image_embeds_local = torch.cat(image_embeds_local, dim=0)
        else:
            out_dim = getattr(vision_model.config, "hidden_size", None)
            image_embeds_local = torch.empty(
                (0, embed_dim_reduction_factor, out_dim),
                device=pixel_values.device,
                dtype=embed_dtype,
            )
    else:
        if pixel_values_local.shape[0] > 0:
            image_embeds_local = vision_model(pixel_values_local, local_grid_thw_list)
        else:
            # Handle empty case
            image_embeds_local = torch.empty(
                (0, vision_model.out_hidden_size),
                device=pixel_values.device,
                dtype=embed_dtype,
            )

    # Pad the output based on max_len_per_rank
    # for tensor_model_parallel_all_gather to work
    current_len = image_embeds_local.shape[0]
    if current_len < max_len_per_rank:
        padding_size = max_len_per_rank - current_len
        if rope_type == "rope_2d":
            padding = torch.empty(
                (
                    padding_size,
                    image_embeds_local.shape[1],
                    image_embeds_local.shape[2],
                ),
                dtype=image_embeds_local.dtype,
                device=image_embeds_local.device,
            )
        else:
            padding = torch.empty(
                (padding_size, image_embeds_local.shape[1]),
                dtype=image_embeds_local.dtype,
                device=image_embeds_local.device,
            )
        image_embeds_local_padded = torch.cat([image_embeds_local, padding], dim=0)
    else:
        image_embeds_local_padded = image_embeds_local

    # Do all_gather to collect embeddings from all ranks
    gathered_embeds = tensor_model_parallel_all_gather(image_embeds_local_padded, dim=0)

    # Remove padding and reconstruct per-rank embeddings
    rank_embeddings = list[torch.Tensor]()
    for rank in range(tp_size):
        start_idx = rank * max_len_per_rank
        end_idx = start_idx + output_len_per_rank[rank]
        rank_embeddings.append(gathered_embeds[start_idx:end_idx])

    # Reconstruct embeddings in the original order
    original_order_embeddings = [None] * len(grid_thw_list)
    current_idx = 0
    for rank in range(tp_size):
        count = gpu_sample_counts[rank]
        if count > 0:
            # Get images assigned to this rank in shuffled order
            # GPU_0 = image_idxs_local  [0]
            # GPU_1 = image_idxs_local  [2, 1, 3]
            rank_images = image_to_tp_rank[current_idx : current_idx + count]

            rank_embed = rank_embeddings[rank]
            # Split rank embeddings back to individual images
            embed_start = 0
            for img_idx in rank_images:
                img_patches = patches_per_output_image[img_idx]
                original_order_embeddings[img_idx] = rank_embed[
                    embed_start : embed_start + img_patches
                ]
                embed_start += img_patches
            current_idx += count
    out_embeddings = tuple(
        embed for embed in original_order_embeddings if embed is not None
    )
    assert len(out_embeddings) == len(original_order_embeddings), (
        "Found unassigned embeddings"
    )
    return out_embeddings


_MAX_POS_EMBED_CACHE_BYTES = 16 * 1024 * 1024  # 16 MiB per module instance
_POS_EMBED_CACHE_ALIGN_BYTES = 256
_TRITON_BICUBIC_AA_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


if HAS_TRITON:
    from torch.library import triton_op, wrap_triton

    @triton.jit
    def _cubic_filter_aa(x):
        """Catmull-Rom cubic filter (a = -0.5) matching PyTorch bicubic AA."""
        ax = tl.abs(x)
        w_lt1 = (1.5 * ax - 2.5) * ax * ax + 1.0
        w_lt2 = ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
        return tl.where(ax < 1.0, w_lt1, tl.where(ax < 2.0, w_lt2, 0.0))

    @triton.jit
    def _compute_bicubic_aa_bounds(out_idx, src_size, scale, support):
        """Match ATen `_compute_index_ranges` for `align_corners=False`."""
        scale_f = tl.cast(scale, tl.float32)
        support_f = tl.cast(support, tl.float32)
        center = scale_f * (out_idx.to(tl.float32) + 0.5)
        lo_f = center - support_f + 0.5
        hi_f = center + support_f + 0.5
        xmin = tl.where(lo_f > 0.0, lo_f.to(tl.int32), 0)
        xmax = tl.minimum(hi_f.to(tl.int32), src_size)
        return center, xmin, xmax

    @triton.jit(
        do_not_specialize=[
            "src_size",
            "tgt_size",
            "dim",
            "in_stride_row",
            "scale",
            "invscale",
            "support",
        ]
    )
    def _bicubic_aa_horiz_kernel(
        in_ptr,
        tmp_ptr,
        src_size,
        tgt_size,
        dim,
        in_stride_row,
        scale,
        invscale,
        support,
        HAS_CLS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Horizontal pass of separable 2-D bicubic-AA interpolation in NHWC."""
        pid_pix = tl.program_id(0).to(tl.int32)
        pid_c = tl.program_id(1).to(tl.int64)

        ih = pid_pix // tgt_size
        ow = pid_pix % tgt_size

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < dim

        cx, xmin, xmax = _compute_bicubic_aa_bounds(ow, src_size, scale, support)
        invscale_f = tl.cast(invscale, tl.float32)

        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        w_sum = 0.0
        cls_offset = 1 if HAS_CLS else 0
        src_i64 = tl.cast(src_size, tl.int64)
        stride_i64 = tl.cast(in_stride_row, tl.int64)
        base_row = cls_offset + ih.to(tl.int64) * src_i64
        for ix in range(xmin, xmax):
            dx = (tl.cast(ix, tl.float32) - cx + 0.5) * invscale_f
            w = _cubic_filter_aa(dx)
            w_sum += w
            val = tl.load(
                in_ptr + (base_row + tl.cast(ix, tl.int64)) * stride_i64 + c_offs,
                mask=c_mask,
                other=0.0,
            ).to(tl.float32)
            acc += w * val

        inv_w_sum = tl.where(w_sum != 0.0, 1.0 / w_sum, 0.0)
        out_row = pid_pix.to(tl.int64)
        dim_i64 = tl.cast(dim, tl.int64)
        tl.store(tmp_ptr + out_row * dim_i64 + c_offs, acc * inv_w_sum, mask=c_mask)

    @triton.jit(
        do_not_specialize=[
            "src_size",
            "tgt_size",
            "dim",
            "out_stride_row",
            "scale",
            "invscale",
            "support",
        ]
    )
    def _bicubic_aa_vert_kernel(
        cls_ptr,
        tmp_ptr,
        out_ptr,
        src_size,
        tgt_size,
        dim,
        out_stride_row,
        scale,
        invscale,
        support,
        HAS_CLS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Vertical pass of separable 2-D bicubic-AA interpolation (+ optional CLS)."""
        pid_tok = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < dim

        if HAS_CLS:
            if pid_tok == 0:
                cls_val = tl.load(cls_ptr + c_offs, mask=c_mask, other=0.0)
                tl.store(out_ptr + c_offs, cls_val, mask=c_mask)
                return
            patch_idx = (pid_tok - 1).to(tl.int32)
        else:
            patch_idx = pid_tok.to(tl.int32)

        oh = patch_idx // tgt_size
        ow = patch_idx % tgt_size

        cy, ymin, ymax = _compute_bicubic_aa_bounds(oh, src_size, scale, support)
        invscale_f = tl.cast(invscale, tl.float32)

        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        w_sum = 0.0
        tgt_i64 = tl.cast(tgt_size, tl.int64)
        dim_i64 = tl.cast(dim, tl.int64)
        ow_i64 = ow.to(tl.int64)
        for iy in range(ymin, ymax):
            dy = (tl.cast(iy, tl.float32) - cy + 0.5) * invscale_f
            w = _cubic_filter_aa(dy)
            w_sum += w
            tmp_row = tl.cast(iy, tl.int64) * tgt_i64 + ow_i64
            val = tl.load(tmp_ptr + tmp_row * dim_i64 + c_offs, mask=c_mask, other=0.0)
            acc += w * val

        inv_w_sum = tl.where(w_sum != 0.0, 1.0 / w_sum, 0.0)
        out_stride_i64 = tl.cast(out_stride_row, tl.int64)
        tl.store(
            out_ptr + pid_tok * out_stride_i64 + c_offs,
            (acc * inv_w_sum).to(out_ptr.dtype.element_ty),
            mask=c_mask,
        )

    def _select_bicubic_block_and_warps(dim: int, num_pixels: int) -> tuple[int, int]:
        if num_pixels < 512:
            block_c = max(64, min(256, triton.next_power_of_2(dim)))
            return block_c, 4
        block_c = max(128, min(1024, triton.next_power_of_2(dim)))
        return block_c, 8 if block_c >= 512 else 4

    def _bicubic_aa_params(src_size: int, tgt_grid: int) -> tuple[float, float, float]:
        scale = float(src_size) / float(tgt_grid)
        if scale >= 1.0:
            return scale, 1.0 / scale, 2.0 * scale
        return scale, 1.0, 2.0

    def _launch_bicubic_aa_triton(
        src_2d: torch.Tensor,
        src_size: int,
        tgt_grid: int,
        has_cls: bool,
        *,
        use_wrap_triton: bool,
    ) -> torch.Tensor:
        if src_2d.stride(-1) != 1:
            src_2d = src_2d.contiguous()
        dim = src_2d.size(-1)
        tmp = torch.empty(
            (src_size, tgt_grid, dim), dtype=torch.float32, device=src_2d.device
        )
        out_tokens = tgt_grid * tgt_grid + (1 if has_cls else 0)
        out_shape = (1, out_tokens, dim) if has_cls else (1, tgt_grid, tgt_grid, dim)
        out = torch.empty(out_shape, dtype=src_2d.dtype, device=src_2d.device)

        scale, invscale, support = _bicubic_aa_params(src_size, tgt_grid)
        block_c_h, warps_h = _select_bicubic_block_and_warps(dim, src_size * tgt_grid)
        block_c_v, warps_v = _select_bicubic_block_and_warps(dim, out_tokens)

        horiz = (
            wrap_triton(_bicubic_aa_horiz_kernel)
            if use_wrap_triton
            else _bicubic_aa_horiz_kernel
        )
        vert = (
            wrap_triton(_bicubic_aa_vert_kernel)
            if use_wrap_triton
            else _bicubic_aa_vert_kernel
        )

        horiz[(src_size * tgt_grid, triton.cdiv(dim, block_c_h))](
            src_2d,
            tmp,
            src_size,
            tgt_grid,
            dim,
            src_2d.stride(0),
            scale,
            invscale,
            support,
            HAS_CLS=has_cls,
            BLOCK_C=block_c_h,
            num_warps=warps_h,
        )
        vert[(out_tokens, triton.cdiv(dim, block_c_v))](
            src_2d,
            tmp,
            out,
            src_size,
            tgt_grid,
            dim,
            dim,
            scale,
            invscale,
            support,
            HAS_CLS=has_cls,
            BLOCK_C=block_c_v,
            num_warps=warps_v,
        )
        return out

    @triton_op("vllm::interpolate_bicubic_aa_2d", mutates_args=())
    def _interpolate_bicubic_aa_2d_triton_op(
        src_2d: torch.Tensor,
        src_size: int,
        tgt_grid: int,
        has_cls: bool,
    ) -> torch.Tensor:
        return _launch_bicubic_aa_triton(
            src_2d, src_size, tgt_grid, has_cls, use_wrap_triton=True
        )


def _can_use_triton_bicubic_aa(
    tensor: torch.Tensor, src_size: int, tgt_grid: int
) -> bool:
    return (
        HAS_TRITON
        and tensor.is_cuda
        and tensor.dtype in _TRITON_BICUBIC_AA_DTYPES
        and src_size > 0
        and tgt_grid > 0
        and tensor.size(-1) > 0
        and not (torch.is_grad_enabled() and tensor.requires_grad)
    )


def _interpolate_cls_abs_pos_native(
    abs_pos: torch.Tensor, tgt_grid: int
) -> torch.Tensor:
    dim = abs_pos.size(-1)
    abs_pos_new = abs_pos.squeeze(0)
    cls_token, old_pos_embed = abs_pos_new[:1], abs_pos_new[1:]
    src_size = int(math.sqrt(abs_pos_new.shape[0] - 1))
    old_pos_embed = (
        old_pos_embed.view(1, src_size, src_size, dim)
        .permute(0, 3, 1, 2)
        .contiguous()
        .to(torch.float32)
    )
    new_pos_embed = (
        F.interpolate(
            old_pos_embed,
            size=(tgt_grid, tgt_grid),
            mode="bicubic",
            antialias=True,
            align_corners=False,
        )
        .to(abs_pos.dtype)
        .permute(0, 2, 3, 1)
        .reshape(tgt_grid * tgt_grid, dim)
    )
    vision_pos_embed = torch.cat([cls_token, new_pos_embed], dim=0)
    return vision_pos_embed.view(1, tgt_grid * tgt_grid + 1, dim)


def interpolate_cls_abs_pos(abs_pos: torch.Tensor, tgt_grid: int) -> torch.Tensor:
    """Bicubic-interpolate 2-D patch embeddings while keeping a leading CLS token."""
    abs_pos_2d = abs_pos.squeeze(0)
    if abs_pos_2d.ndim == 2 and abs_pos_2d.shape[0] > 1:
        num_patches = abs_pos_2d.shape[0] - 1
        src_size = int(math.sqrt(num_patches))
        if src_size * src_size == num_patches and _can_use_triton_bicubic_aa(
            abs_pos_2d, src_size, tgt_grid
        ):
            if torch.compiler.is_compiling():
                return _interpolate_bicubic_aa_2d_triton_op(
                    abs_pos_2d, src_size, tgt_grid, True
                )
            return _launch_bicubic_aa_triton(
                abs_pos_2d, src_size, tgt_grid, True, use_wrap_triton=False
            )
    return _interpolate_cls_abs_pos_native(abs_pos, tgt_grid)


def _interpolate_2d_abs_pos_native(
    abs_pos: torch.Tensor, tgt_grid: int
) -> torch.Tensor:
    dtype = abs_pos.dtype
    old_pos_embed = abs_pos.permute(0, 3, 1, 2).to(torch.float32)
    new_pos_embed = F.interpolate(
        old_pos_embed,
        size=(tgt_grid, tgt_grid),
        mode="bicubic",
        antialias=True,
        align_corners=False,
    ).to(dtype)
    return new_pos_embed.permute(0, 2, 3, 1)


def interpolate_2d_abs_pos(abs_pos: torch.Tensor, tgt_grid: int) -> torch.Tensor:
    """Bicubic-interpolate NHWC `(1, H, W, C)` 2-D positional embeddings."""
    if (
        abs_pos.ndim == 4
        and abs_pos.shape[0] == 1
        and abs_pos.shape[1] == abs_pos.shape[2]
    ):
        src_size = abs_pos.shape[1]
        if _can_use_triton_bicubic_aa(abs_pos, src_size, tgt_grid):
            src_2d = abs_pos.reshape(src_size * src_size, abs_pos.shape[3])
            if torch.compiler.is_compiling():
                return _interpolate_bicubic_aa_2d_triton_op(
                    src_2d, src_size, tgt_grid, False
                )
            return _launch_bicubic_aa_triton(
                src_2d, src_size, tgt_grid, False, use_wrap_triton=False
            )
    return _interpolate_2d_abs_pos_native(abs_pos, tgt_grid)


@dataclass(slots=True)
class _PosEmbedCacheEntry:
    tensor: torch.Tensor
    weight_ptr: int
    weight_version: int


class InterpolatedPosEmbedCache(torch.nn.Module):
    """Pre-allocated per-module cache for interpolated positional embeddings.

    Allocates a fixed non-persistent byte buffer at module initialization so
    its memory footprint is accounted for during model loading and profiling
    with zero growth during inference. Safe across weight loading/reloads
    (`process_weights_after_loading`), encoder graph capture (refreshes slots
    in place and never evicts live slots), and `torch.compile` (bypasses cache).
    """

    _buffer: torch.Tensor

    def __init__(self, max_bytes: int = _MAX_POS_EMBED_CACHE_BYTES) -> None:
        super().__init__()
        if max_bytes < 0:
            raise ValueError(f"max_bytes must be non-negative, got {max_bytes}")
        self._max_bytes = max_bytes
        self._offset = 0
        self._buffer_ptr = 0
        self.register_buffer(
            "_buffer",
            torch.empty(max_bytes, dtype=torch.uint8),
            persistent=False,
        )
        # (tgt_size, dtype) -> cached tensor + source weight identity
        self._entries: dict[tuple[int, torch.dtype], _PosEmbedCacheEntry] = {}

    def _clear(self) -> None:
        self._entries.clear()
        self._offset = 0

    def _sync_buffer(self) -> torch.Tensor:
        buf = self._buffer
        buf_ptr = buf.data_ptr()
        if buf_ptr != self._buffer_ptr:
            self._clear()
            self._buffer_ptr = buf_ptr
        return buf

    def _alloc_slot(
        self, buf: torch.Tensor, tensor: torch.Tensor
    ) -> torch.Tensor | None:
        aligned_offset = round_up(self._offset, _POS_EMBED_CACHE_ALIGN_BYTES)
        nbytes = tensor.nbytes
        if aligned_offset + nbytes > buf.numel():
            return None
        slot = (
            buf[aligned_offset : aligned_offset + nbytes]
            .view(tensor.dtype)
            .view(tensor.shape)
        )
        slot.copy_(tensor)
        self._offset = aligned_offset + nbytes
        return slot

    def _update_entry(
        self,
        key: tuple[int, torch.dtype],
        entry: _PosEmbedCacheEntry,
        new_pos_embed: torch.Tensor,
        ptr: int,
        version: int,
    ) -> torch.Tensor | None:
        cached = entry.tensor
        if cached.shape == new_pos_embed.shape and cached.dtype == new_pos_embed.dtype:
            cached.copy_(new_pos_embed)
            entry.weight_ptr = ptr
            entry.weight_version = version
            return cached
        del self._entries[key]
        if not self._entries:
            self._offset = 0
        return None

    def get_or_compute(
        self,
        weight: torch.Tensor,
        tgt_size: int,
        compute_fn: Callable[[torch.Tensor, int], torch.Tensor],
    ) -> torch.Tensor:
        if torch.compiler.is_compiling() or (
            torch.is_grad_enabled() and weight.requires_grad
        ):
            return compute_fn(weight, tgt_size)

        buf = self._sync_buffer()
        if buf.device != weight.device:
            return compute_fn(weight, tgt_size)

        key = (tgt_size, weight.dtype)
        ptr = weight.data_ptr()
        version = weight._version
        entry = self._entries.get(key)
        if (
            entry is not None
            and entry.weight_ptr == ptr
            and entry.weight_version == version
        ):
            return entry.tensor

        if current_platform.is_current_stream_capturing():
            return compute_fn(weight, tgt_size)

        # Materialize slot views outside `inference_mode` so `refresh` can
        # update them in place after weight reloads, keeping graph addresses valid.
        with torch.inference_mode(False), torch.no_grad():
            new_pos_embed = compute_fn(weight, tgt_size).contiguous()
            if entry is not None:
                updated = self._update_entry(key, entry, new_pos_embed, ptr, version)
                if updated is not None:
                    return updated

            slot = self._alloc_slot(buf, new_pos_embed)
            if slot is not None:
                self._entries[key] = _PosEmbedCacheEntry(slot, ptr, version)
                return slot

        if new_pos_embed.nbytes > buf.numel():
            logger.warning_once(
                "Interpolated positional embedding for size %s (%d bytes) "
                "exceeds cache buffer size (%d bytes); skipping cache.",
                tgt_size,
                new_pos_embed.nbytes,
                buf.numel(),
            )
        return new_pos_embed

    def refresh(
        self,
        weight: torch.Tensor,
        compute_fn: Callable[[torch.Tensor, int], torch.Tensor],
    ) -> None:
        """Refresh cached entries in place after weights are loaded or updated."""
        if not self._entries or weight.device.type == "meta":
            return
        buf = self._sync_buffer()
        if buf.device != weight.device:
            self._clear()
            return
        ptr = weight.data_ptr()
        version = weight._version
        with torch.inference_mode(False), torch.no_grad():
            for key, entry in list(self._entries.items()):
                tgt_size, dtype = key
                if dtype != weight.dtype:
                    del self._entries[key]
                    continue
                new_pos_embed = compute_fn(weight, tgt_size).contiguous()
                self._update_entry(key, entry, new_pos_embed, ptr, version)
        if not self._entries:
            self._offset = 0
