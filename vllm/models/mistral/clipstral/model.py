# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Mistral Contrastive (Clipstral) multimodal embedding model.

Supports text, variable-resolution images (Pixtral-style ViT + 2D RoPE + 2x2
PatchMerger + max-pooling), and videos (per-frame vision encoding + 4-layer
temporal encoder with 3D RoPE + max-pooling) in a shared L2-normalized
contrastive embedding space.
"""

import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from functools import cached_property
from typing import Any, Literal, TypedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BatchFeature

from vllm.compilation.decorators import (
    should_torch_compile_mm_encoder,
    support_torch_compile,
)
from vllm.config import CacheConfig, VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.distributed import divide, get_tensor_model_parallel_world_size
from vllm.inputs import MultiModalDataDict, MultiModalInput
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention, MMEncoderAttention
from vllm.model_executor.layers.conv import Conv2dLayer
from vllm.model_executor.layers.fusion.mm_input_norm import (
    FusedMMInputNorm,
    IdentityInputNorm,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding.packed_qk_rope import packed_qk_rope_
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.clip import (
    dual_encoder_has_text_tokens,
    merge_dual_encoder_text_and_vision,
)
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsEncoderCudaGraph,
    SupportsMultiModal,
    SupportsQuant,
)
from vllm.model_executor.models.interfaces_base import default_pooling_type
from vllm.model_executor.models.pixtral import (
    _make_merge_indices,
    _make_packed_sequence_metadata,
    _merge_patches_by_index,
    _patch_grid_positions,
    apply_rotary_emb_vit,
    pack_image_patches,
    precompute_freqs_cis_2d,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItems,
    VideoItem,
)
from vllm.multimodal.parse import (
    ImageSize,
    ModalityData,
    ModalityDataItems,
    MultiModalDataItems,
    MultiModalDataParser,
    VideoProcessorItems,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    ProcessorInputs,
    PromptIndexTargets,
    PromptInsertion,
    PromptUpdate,
    TimingContext,
)
from vllm.multimodal.processing.processor import HFMultiModalInputs
from vllm.sequence import IntermediateTensors
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)

from .configs import MistralContrastiveConfig, MistralContrastiveTextConfig
from .processing import (
    IMAGE_MEAN,
    IMAGE_STD,
    MistralContrastiveProcessor,
    _extract_size_int,
)
from .video import MistralContrastiveVideoBackend  # noqa: F401 (registers backend)


class MistralContrastiveImageInputs(TypedDict):
    type: Literal["pixel_values"]
    data: torch.Tensor | list[torch.Tensor]


class MistralContrastiveVideoInputs(TypedDict):
    type: Literal["pixel_values_videos"]
    data: torch.Tensor | list[torch.Tensor]


def _make_packed_mm_metadata(
    sequence_lengths: list[int],
    attn: MMEncoderAttention,
    hidden_size: int,
    tp_size: int,
    device: torch.device,
    *,
    num_sequences: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Build varlen attention metadata for sequences packed into `(1, sum(L), D)`."""
    return _make_packed_sequence_metadata(
        sequence_lengths=sequence_lengths,
        attn_backend=attn.attn_backend,
        hidden_size=hidden_size,
        tp_size=tp_size,
        device=device,
        num_sequences=num_sequences,
    )


def _as_image_list(
    pixel_values: torch.Tensor | Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    """Normalize 3D/4D pixel tensors or image sequences to `list[(3, H, W)]`."""
    if isinstance(pixel_values, torch.Tensor):
        if pixel_values.ndim == 3:
            return [pixel_values]
        if pixel_values.ndim == 4:
            return list(pixel_values.unbind(0))
        raise ValueError(
            f"Expected 3D or 4D pixel_values, got {tuple(pixel_values.shape)}"
        )
    return list(pixel_values)


def _make_pool_item_ids(
    merged_grid_sizes: Sequence[tuple[int, int]],
    device: torch.device,
) -> torch.Tensor:
    """1-based image index per merged patch; bucket 0 is reserved for padding."""
    counts = [hm * wm for hm, wm in merged_grid_sizes]
    ids = np.repeat(np.arange(1, len(counts) + 1, dtype=np.int64), counts)
    return async_tensor_h2d(ids, device=device)


# ---------------------------------------------------------------------------
# 3D Rotate-Half RoPE for Temporal Encoder
# ---------------------------------------------------------------------------


def _build_3d_rope_cos_sin(
    t_size: int,
    h_size: int,
    w_size: int,
    head_dim: int,
    theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 3D rotate-half RoPE `(cos, sin)` of shape `(T*H*W, head_dim // 2)`.

    Matches HF `precompute_temporal_rope3d`:
    `n_h = half // 3`, `n_w = half // 3`, `n_t = half - n_h - n_w`,
    with inverse frequencies `theta ** (-arange(n) / max(n, 1))`.
    """
    half = head_dim // 2
    n_h = half // 3
    n_w = half // 3
    n_t = half - n_h - n_w

    inv_t = theta ** (
        -torch.arange(n_t, device=device, dtype=torch.float32) / max(n_t, 1)
    )
    inv_h = theta ** (
        -torch.arange(n_h, device=device, dtype=torch.float32) / max(n_h, 1)
    )
    inv_w = theta ** (
        -torch.arange(n_w, device=device, dtype=torch.float32) / max(n_w, 1)
    )

    t_pos, h_pos, w_pos = torch.meshgrid(
        torch.arange(t_size, device=device, dtype=torch.float32),
        torch.arange(h_size, device=device, dtype=torch.float32),
        torch.arange(w_size, device=device, dtype=torch.float32),
        indexing="ij",
    )
    phases = torch.cat(
        [
            torch.outer(t_pos.reshape(-1), inv_t),
            torch.outer(h_pos.reshape(-1), inv_h),
            torch.outer(w_pos.reshape(-1), inv_w),
        ],
        dim=-1,
    )
    return phases.cos(), phases.sin()


def _apply_3d_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 3D rotate-half RoPE to `q`/`k` of shape `(1, N, H, D)`.

    `cos` and `sin` have shape `(N, D // 2)`.
    """
    half = q.shape[-1] // 2
    cos_b = cos[None, :, None, :].to(q.dtype)
    sin_b = sin[None, :, None, :].to(q.dtype)

    q1, q2 = q[..., :half], q[..., half:]
    k1, k2 = k[..., :half], k[..., half:]
    q_rot = torch.cat([q1 * cos_b - q2 * sin_b, q1 * sin_b + q2 * cos_b], dim=-1)
    k_rot = torch.cat([k1 * cos_b - k2 * sin_b, k1 * sin_b + k2 * cos_b], dim=-1)
    return q_rot, k_rot


# ---------------------------------------------------------------------------
# Shared SwiGLU MLP
# ---------------------------------------------------------------------------


class MistralContrastiveSwiGLUMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


# ---------------------------------------------------------------------------
# Text Tower (Causal MHA + Interleaved RoPE + SwiGLU + text_projection)
# ---------------------------------------------------------------------------


class MistralContrastiveTextAttention(nn.Module):
    def __init__(
        self,
        config: MistralContrastiveTextConfig,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        tp_size = get_tensor_model_parallel_world_size()
        self.num_heads = divide(self.total_num_heads, tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            hidden_size=self.hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            input_size=self.total_num_heads * self.head_dim,
            output_size=self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=getattr(config, "rope_parameters", None),
            is_neox_style=False,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            attn_type=AttentionType.DECODER,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class MistralContrastiveTextDecoderLayer(nn.Module):
    def __init__(
        self,
        config: MistralContrastiveTextConfig,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = MistralContrastiveTextAttention(
            config=config,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = MistralContrastiveSwiGLUMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            positions, self.input_layernorm(hidden_states)
        )
        hidden_states = hidden_states + self.mlp(
            self.post_attention_layernorm(hidden_states)
        )
        return hidden_states


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
    }
)
class MistralContrastiveTextModel(nn.Module):
    def __init__(
        self,
        config: MistralContrastiveTextConfig,
        projection_dim: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = nn.ModuleList(
            [
                MistralContrastiveTextDecoderLayer(
                    config=config,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{i}",
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.text_projection = nn.Linear(
            config.hidden_size,
            projection_dim,
            bias=False,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            assert input_ids is not None
            hidden_states = self.embed_tokens(input_ids)

        for layer in self.layers:
            hidden_states = layer(positions, hidden_states)

        hidden_states = self.norm(hidden_states)
        return self.text_projection(hidden_states)


# ---------------------------------------------------------------------------
# Vision Tower (Pixtral-style ViT + 2D Interleaved RoPE + 2x2 PatchMerger)
# ---------------------------------------------------------------------------


class MistralContrastiveVisionAttention(nn.Module):
    def __init__(
        self,
        config: MistralContrastiveConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.vision_dim
        self.total_num_heads = config.vision_num_attention_heads
        self.head_dim = config.vision_head_dim
        self.tp_size = get_tensor_model_parallel_world_size()
        self.num_heads = divide(self.total_num_heads, self.tp_size)

        self.qkv_proj = QKVParallelLinear(
            hidden_size=self.hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            input_size=self.total_num_heads * self.head_dim,
            output_size=self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.attn = MMEncoderAttention(
            num_heads=self.num_heads,
            head_size=self.head_dim,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, patches, _ = x.shape
        qkv, _ = self.qkv_proj(x)
        if HAS_TRITON and qkv.is_cuda and batch == 1:
            xqkv = qkv.view(patches, 3, self.num_heads, self.head_dim)
            freqs_complex = (
                freqs_cis
                if freqs_cis.is_complex()
                else torch.view_as_complex(freqs_cis.contiguous())
            )
            packed_qk_rope_(xqkv, freqs_complex)
            q, k, v = torch.unbind(xqkv, dim=1)
            q = q.unsqueeze(0)
            k = k.unsqueeze(0)
            v = v.unsqueeze(0)
        else:
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.reshape(batch, patches, self.num_heads, self.head_dim)
            k = k.reshape(batch, patches, self.num_heads, self.head_dim)
            v = v.reshape(batch, patches, self.num_heads, self.head_dim)
            q, k = apply_rotary_emb_vit(q, k, freqs_cis=freqs_cis)

        out = self.attn(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        out = out.reshape(batch, patches, self.num_heads * self.head_dim)
        out, _ = self.o_proj(out)
        return out


@support_torch_compile(
    dynamic_arg_dims={
        "x": 1,
        "freqs_cis": 0,
        "cu_seqlens": 0,
        "sequence_lengths": 0,
    },
    enable_if=should_torch_compile_mm_encoder,
    is_encoder=True,
)
class MistralContrastiveVisionBlock(nn.Module):
    def __init__(
        self,
        config: MistralContrastiveConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.vision_dim, eps=config.vision_norm_eps)
        self.self_attn = MistralContrastiveVisionAttention(
            config=config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.post_attention_layernorm = RMSNorm(
            config.vision_dim, eps=config.vision_norm_eps
        )
        self.mlp = MistralContrastiveSwiGLUMLP(
            hidden_size=config.vision_dim,
            intermediate_size=config.vision_intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        x = x + self.self_attn(
            self.input_layernorm(x),
            freqs_cis=freqs_cis,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class MistralContrastivePatchMerger(nn.Module):
    """2x2 spatial patch merger matching HF `PatchMerger` unfold channel order."""

    def __init__(self, vision_dim: int, spatial_merge_size: int) -> None:
        super().__init__()
        self.spatial_merge_size = spatial_merge_size
        self.merging_layer = nn.Linear(
            vision_dim * (spatial_merge_size**2),
            vision_dim,
            bias=False,
        )

    def forward_packed(
        self,
        x: torch.Tensor,
        merge_indices: torch.Tensor,
    ) -> torch.Tensor:
        return self.merging_layer(_merge_patches_by_index(x, merge_indices))

    def forward(
        self,
        x: torch.Tensor,
        grid_sizes: list[tuple[int, int]],
    ) -> torch.Tensor:
        merge_indices = _make_merge_indices(
            grid_sizes, self.spatial_merge_size, x.device
        )
        return self.forward_packed(x, merge_indices)


class MistralContrastiveVisionModel(nn.Module):
    def __init__(
        self,
        config: MistralContrastiveConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        device_normalize: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        # Patches arrive as raw uint8 pixels when normalized on device.
        self.input_norm = (
            FusedMMInputNorm(list(IMAGE_MEAN), list(IMAGE_STD), rescale_factor=1 / 255)
            if device_normalize
            else IdentityInputNorm()
        )
        self.patch_size = config.patch_size
        self.spatial_merge_size = config.spatial_merge_size
        self.vision_dim = config.vision_dim
        self.head_dim = config.vision_head_dim
        self.rope_theta = config.vision_rope_theta

        self.patch_conv = Conv2dLayer(
            in_channels=config.num_channels,
            out_channels=config.vision_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=False,
        )
        self.ln_pre = (
            RMSNorm(config.vision_dim, eps=config.vision_norm_eps)
            if config.ln_pre
            else None
        )
        self.layers = nn.ModuleList(
            [
                MistralContrastiveVisionBlock(
                    config=config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{i}",
                )
                for i in range(config.vision_num_hidden_layers)
            ]
        )
        self.pre_mm_projector_norm = RMSNorm(
            config.vision_dim, eps=config.vision_norm_eps
        )
        self.patch_merger = MistralContrastivePatchMerger(
            config.vision_dim, config.spatial_merge_size
        )
        self.contrastive_pre_norm = RMSNorm(
            config.vision_dim, eps=config.vision_norm_eps
        )
        self.visual_projection = nn.Linear(
            config.vision_dim, config.projection_dim, bias=False
        )

        self._rope_cache: tuple[int, int, torch.Tensor] | None = None

    @property
    def encoder_attention(self) -> MMEncoderAttention:
        return self.layers[0].self_attn.attn

    @property
    def attn_backend(self) -> AttentionBackendEnum:
        return self.encoder_attention.attn_backend

    def ensure_rope_cache(
        self,
        min_h: int,
        min_w: int,
        device: torch.device,
    ) -> torch.Tensor:
        if (
            self._rope_cache is None
            or self._rope_cache[0] < min_h
            or self._rope_cache[1] < min_w
            or self._rope_cache[2].device != device
        ):
            default_grid = max(self.config.image_size // self.patch_size, 128)
            cache_h = max(min_h, default_grid)
            cache_w = max(min_w, default_grid)
            freqs_2d = precompute_freqs_cis_2d(
                self.head_dim, cache_h, cache_w, self.rope_theta
            ).to(device=device)
            self._rope_cache = (cache_h, cache_w, torch.view_as_real(freqs_2d))
        return self._rope_cache[2]

    def _get_2d_freqs_cis(
        self,
        grid_sizes: list[tuple[int, int]],
        device: torch.device,
    ) -> torch.Tensor:
        max_h = max(h for h, _ in grid_sizes)
        max_w = max(w for _, w in grid_sizes)
        freqs_table = self.ensure_rope_cache(max_h, max_w, device)
        chunks = [freqs_table[:h, :w].reshape(h * w, -1, 2) for h, w in grid_sizes]
        return torch.cat(chunks, dim=0)

    def packed_attention_metadata(
        self,
        seq_lens: list[int],
        device: torch.device,
        *,
        num_sequences: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        first_attn = self.layers[0].self_attn
        return _make_packed_mm_metadata(
            seq_lens,
            attn=first_attn.attn,
            hidden_size=self.vision_dim,
            tp_size=first_attn.tp_size,
            device=device,
            num_sequences=num_sequences,
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_conv.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_conv.weight.device

    @property
    def input_dtype(self) -> torch.dtype:
        return self.input_norm.input_dtype or self.dtype

    _MAX_VISION_TOKENS_PER_CHUNK = 65536

    def _run_transformer_packed(
        self,
        patches: torch.Tensor,
        freqs_cis: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        packed = F.linear(
            self.input_norm(patches, self.dtype),
            self.patch_conv.weight.flatten(1),
            self.patch_conv.bias,
        ).unsqueeze(0)  # (1, total_patches, D)
        if self.ln_pre is not None:
            packed = self.ln_pre(packed)

        hidden = packed
        for layer in self.layers:
            hidden = layer(
                hidden,
                freqs_cis=freqs_cis,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                sequence_lengths=sequence_lengths,
            )
        return self.pre_mm_projector_norm(hidden.squeeze(0))

    def forward_packed(
        self,
        patches: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
        merge_indices: torch.Tensor,
        pool_item_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Graph-safe packed vision forward returning `(max_batch_size, proj_dim)`."""
        assert self._rope_cache is not None
        freqs_table = self._rope_cache[2]
        freqs_cis = freqs_table[positions[:, 0], positions[:, 1]]
        hidden = self._run_transformer_packed(
            patches, freqs_cis, cu_seqlens, max_seqlen, sequence_lengths
        )
        merged = self.patch_merger.forward_packed(hidden, merge_indices)
        normed = self.contrastive_pre_norm(merged)

        # Bucket 0 is the padding sentinel; real images occupy 1..max_batch_size.
        num_buckets = cu_seqlens.shape[0]
        pooled = normed.new_zeros((num_buckets, normed.shape[-1]))
        pooled.scatter_reduce_(
            0,
            pool_item_ids.unsqueeze(-1).expand(-1, normed.shape[-1]),
            normed,
            reduce="amax",
            include_self=False,
        )
        return self.visual_projection(pooled[1:])

    def _encode_patches_chunk(
        self,
        images: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        device = self.device
        images_on_device = [
            img.to(device=device, dtype=self.input_dtype) for img in images
        ]
        patches, grid_sizes = pack_image_patches(
            images_on_device, (self.patch_size, self.patch_size)
        )
        freqs_cis = self._get_2d_freqs_cis(grid_sizes, device=device)
        seq_lens = [h * w for h, w in grid_sizes]
        if self.layers:
            cu_seqlens, max_seqlen, sequence_lengths = self.packed_attention_metadata(
                seq_lens, device=device
            )
        else:
            cu_seqlens = torch.zeros(
                len(seq_lens) + 1, dtype=torch.int32, device=device
            )
            max_seqlen = torch.tensor(max(seq_lens, default=0), dtype=torch.int32)
            sequence_lengths = None
        hidden = self._run_transformer_packed(
            patches, freqs_cis, cu_seqlens, max_seqlen, sequence_lengths
        )
        merged = self.patch_merger(hidden, grid_sizes)
        k = self.spatial_merge_size
        merged_grid_sizes = [(h // k, w // k) for h, w in grid_sizes]
        return merged, merged_grid_sizes

    def encode_patches(
        self,
        images: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """Encode variable-resolution RGB images into post-merger patch tokens.

        Returns `(merged_tokens, merged_grid_sizes)` where
        `merged_tokens` has shape `(sum(hm * wm), vision_dim)` and
        `merged_grid_sizes` lists `(h // k, w // k)` for each image.

        Images attend only within themselves (block-diagonal `cu_seqlens`), so
        large batches (including vLLM's encoder-cache profiling batch) are
        micro-batched by patch count to bound peak activation memory.
        """
        if not images:
            return (
                torch.empty((0, self.vision_dim), device=self.device, dtype=self.dtype),
                [],
            )

        ps = self.patch_size
        chunks: list[list[torch.Tensor]] = []
        current_chunk: list[torch.Tensor] = []
        current_tokens = 0
        for img in images:
            img_tokens = (img.shape[-2] // ps) * (img.shape[-1] // ps)
            if (
                current_chunk
                and current_tokens + img_tokens > self._MAX_VISION_TOKENS_PER_CHUNK
            ):
                chunks.append(current_chunk)
                current_chunk = [img]
                current_tokens = img_tokens
            else:
                current_chunk.append(img)
                current_tokens += img_tokens
        if current_chunk:
            chunks.append(current_chunk)

        if len(chunks) == 1:
            return self._encode_patches_chunk(chunks[0])

        merged_parts: list[torch.Tensor] = []
        merged_grid_sizes: list[tuple[int, int]] = []
        for chunk in chunks:
            part_merged, part_grids = self._encode_patches_chunk(chunk)
            merged_parts.append(part_merged)
            merged_grid_sizes.extend(part_grids)
        return torch.cat(merged_parts, dim=0), merged_grid_sizes

    def forward(self, images: list[torch.Tensor]) -> torch.Tensor:
        merged, merged_grid_sizes = self.encode_patches(images)
        normed = self.contrastive_pre_norm(merged)
        split_sizes = [hm * wm for hm, wm in merged_grid_sizes]
        pooled = torch.stack(
            [chunk.amax(dim=0) for chunk in normed.split(split_sizes, dim=0)],
            dim=0,
        )
        return self.visual_projection(pooled)


# ---------------------------------------------------------------------------
# Temporal Encoder (Video: LayerNorm + Biased Attention/GELU MLP + 3D RoPE)
# ---------------------------------------------------------------------------


class MistralContrastiveTemporalMLP(nn.Module):
    def __init__(
        self,
        dim: int,
        mlp_dim: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.c_fc = ColumnParallelLinear(
            input_size=dim,
            output_size=mlp_dim,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.c_fc",
        )
        self.gelu = nn.GELU()
        self.c_proj = RowParallelLinear(
            input_size=mlp_dim,
            output_size=dim,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.c_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.c_fc(x)
        x = self.gelu(x)
        x, _ = self.c_proj(x)
        return x


@support_torch_compile(
    dynamic_arg_dims={
        "x": 1,
        "cos": 0,
        "sin": 0,
        "cu_seqlens": 0,
        "sequence_lengths": 0,
    },
    enable_if=should_torch_compile_mm_encoder,
    is_encoder=True,
)
class MistralContrastiveTemporalBlock(nn.Module):
    """Matches HF `TemporalAttentionBlock` parameter layout directly."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.total_num_heads = num_heads
        self.head_dim = divide(dim, num_heads)
        self.tp_size = get_tensor_model_parallel_world_size()
        self.num_heads = divide(num_heads, self.tp_size)

        self.norm1 = nn.LayerNorm(dim)
        self.qkv_proj = QKVParallelLinear(
            hidden_size=dim,
            head_size=self.head_dim,
            total_num_heads=num_heads,
            total_num_kv_heads=num_heads,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.out_proj = RowParallelLinear(
            input_size=dim,
            output_size=dim,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )
        self.attn = MMEncoderAttention(
            num_heads=self.num_heads,
            head_size=self.head_dim,
            prefix=f"{prefix}.attn",
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MistralContrastiveTemporalMLP(
            dim=dim,
            mlp_dim=dim * mlp_ratio,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv, _ = self.qkv_proj(h)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(batch, seq_len, self.num_heads, self.head_dim)
        k = k.reshape(batch, seq_len, self.num_heads, self.head_dim)
        v = v.reshape(batch, seq_len, self.num_heads, self.head_dim)

        q, k = _apply_3d_rope(q, k, cos, sin)
        attn_out = self.attn(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        attn_out = attn_out.reshape(batch, seq_len, self.num_heads * self.head_dim)
        attn_out, _ = self.out_proj(attn_out)
        x = x + attn_out
        return x + self.mlp(self.norm2(x))


class MistralContrastiveTemporalEncoder(nn.Module):
    """Matches HF `TemporalTokenEncoder` (`blocks` + `norm`)."""

    def __init__(
        self,
        config: MistralContrastiveConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.dim = config.vision_dim
        self.num_heads = config.temporal_num_attention_heads
        self.head_dim = divide(self.dim, self.num_heads)
        self.rope_theta = config.temporal_rope_theta
        self.blocks = nn.ModuleList(
            [
                MistralContrastiveTemporalBlock(
                    dim=self.dim,
                    num_heads=self.num_heads,
                    mlp_ratio=config.temporal_mlp_ratio,
                    quant_config=quant_config,
                    prefix=f"{prefix}.blocks.{i}",
                )
                for i in range(config.temporal_num_hidden_layers)
            ]
        )
        self.norm = nn.LayerNorm(self.dim)

    _MAX_TEMPORAL_TOKENS_PER_CHUNK = 65536

    def _forward_chunk(
        self,
        x: torch.Tensor,
        video_grid_thw: list[tuple[int, int, int]],
    ) -> torch.Tensor:
        device = x.device
        cos_chunks: list[torch.Tensor] = []
        sin_chunks: list[torch.Tensor] = []
        seq_lens: list[int] = []
        for t, h, w in video_grid_thw:
            c, s = _build_3d_rope_cos_sin(
                t, h, w, self.head_dim, self.rope_theta, device=device
            )
            cos_chunks.append(c)
            sin_chunks.append(s)
            seq_lens.append(t * h * w)

        cos = torch.cat(cos_chunks, dim=0)
        sin = torch.cat(sin_chunks, dim=0)

        first_block = self.blocks[0]
        cu_seqlens, max_seqlen, sequence_lengths = _make_packed_mm_metadata(
            seq_lens,
            attn=first_block.attn,
            hidden_size=self.dim,
            tp_size=first_block.tp_size,
            device=device,
        )

        hidden = x.unsqueeze(0)
        for block in self.blocks:
            hidden = block(
                hidden,
                cos=cos,
                sin=sin,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                sequence_lengths=sequence_lengths,
            )
        return self.norm(hidden.squeeze(0))

    def forward(
        self,
        x: torch.Tensor,
        video_grid_thw: list[tuple[int, int, int]],
    ) -> torch.Tensor:
        """Encode packed video tokens `(sum(T*H*W), D)` with 3D RoPE."""
        if not video_grid_thw:
            return x

        chunks: list[tuple[int, int, list[tuple[int, int, int]]]] = []
        tok_start = 0
        tok_cur = 0
        cur_grids: list[tuple[int, int, int]] = []
        for thw in video_grid_thw:
            n_tok = thw[0] * thw[1] * thw[2]
            if (
                cur_grids
                and (tok_cur - tok_start) + n_tok > self._MAX_TEMPORAL_TOKENS_PER_CHUNK
            ):
                chunks.append((tok_start, tok_cur, cur_grids))
                tok_start = tok_cur
                cur_grids = [thw]
                tok_cur += n_tok
            else:
                cur_grids.append(thw)
                tok_cur += n_tok
        if cur_grids:
            chunks.append((tok_start, tok_cur, cur_grids))

        if len(chunks) == 1:
            return self._forward_chunk(x, video_grid_thw)

        return torch.cat(
            [self._forward_chunk(x[start:end], grids) for start, end, grids in chunks],
            dim=0,
        )


# ---------------------------------------------------------------------------
# Multimodal Processing / Dummy Inputs
# ---------------------------------------------------------------------------


class MistralContrastiveMultiModalDataParser(MultiModalDataParser):
    """Preserve optional `(video, metadata)` tuples across cache misses without
    rejecting bare offline video arrays.
    """

    def _parse_video_data(
        self,
        data: ModalityData[VideoItem],
    ) -> ModalityDataItems[Any, Any] | None:
        items = super()._parse_video_data(data)
        if not isinstance(items, VideoProcessorItems) or not isinstance(
            items.metadata, list
        ):
            return items

        paired_data: list[Any] = [
            (item, meta) if item is not None and meta is not None else item
            for item, meta in zip(items.data, items.metadata)
        ]
        return VideoProcessorItems(paired_data, metadata=items.metadata)


class MistralContrastiveProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> MistralContrastiveConfig:
        return self.ctx.get_hf_config(MistralContrastiveConfig)

    def get_hf_processor(self, **kwargs: object) -> MistralContrastiveProcessor:
        return self.ctx.get_hf_processor(MistralContrastiveProcessor, **kwargs)

    def get_data_parser(self) -> MultiModalDataParser:
        return MistralContrastiveMultiModalDataParser(
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        config = self.get_hf_config()
        if config.temporal_num_hidden_layers > 0:
            return {"image": 1, "video": 1}
        return {"image": 1}

    def get_image_size_with_most_features(self) -> ImageSize:
        processor = self.get_hf_processor()
        size = _extract_size_int(
            getattr(processor.image_processor, "size", None),
            default=self.get_hf_config().image_size,
        )
        return ImageSize(width=size, height=size)

    def get_video_frame_size_and_count(self) -> tuple[int, int]:
        processor = self.get_hf_processor()
        vp = processor.video_processor
        size = _extract_size_int(getattr(vp, "size", None), default=224)
        num_frames = int(getattr(vp, "num_frames", 16))
        return size, num_frames

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> Mapping[str, int]:
        # Each image or video is globally pooled to a single embedding token.
        limits = {"image": 1}
        if self.get_hf_config().temporal_num_hidden_layers > 0:
            limits["video"] = 1
        return limits


class MistralContrastiveDummyInputsBuilder(
    BaseDummyInputsBuilder[MistralContrastiveProcessingInfo]
):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return ""

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        img_size = self.info.get_image_size_with_most_features()
        data: dict[str, Any] = {
            "image": self._get_dummy_images(
                width=img_size.width,
                height=img_size.height,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            )
        }
        if self.info.get_hf_config().temporal_num_hidden_layers > 0:
            vid_size, num_frames = self.info.get_video_frame_size_and_count()
            data["video"] = self._get_dummy_videos(
                width=vid_size,
                height=vid_size,
                num_frames=num_frames,
                num_videos=mm_counts.get("video", 0),
                overrides=mm_options.get("video"),
            )
        return data


class MistralContrastiveMultiModalProcessor(
    BaseMultiModalProcessor[MistralContrastiveProcessingInfo]
):
    @cached_property
    def _dummy_mm_token_id(self) -> int:
        tokenizer = self.info.get_tokenizer()
        special_ids = set(tokenizer.all_special_ids)
        vocab_size = getattr(tokenizer, "vocab_size", 1024) or 1024
        for token_id in range(vocab_size):
            if token_id not in special_ids:
                return token_id
        return 0

    def apply(
        self,
        inputs: ProcessorInputs,
        timing_ctx: TimingContext,
    ) -> MultiModalInput:
        if inputs.mm_data_items:
            special_tokens = set(self.info.get_tokenizer().all_special_ids)
            if all(tok in special_tokens for tok in inputs.prompt):
                inputs.prompt = []
            else:
                raise ValueError(
                    "MistralContrastive accepts text-only, image-only, or "
                    "video-only inputs, not mixed prompt text with visual data. "
                    "Pass multimodal inputs with an empty prompt."
                )

        return super().apply(inputs, timing_ctx)

    def _get_hf_mm_inputs(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> HFMultiModalInputs:
        hf_inputs = super()._get_hf_mm_inputs(mm_items, hf_kwargs)
        hf_data = dict(hf_inputs.hf_data)
        if "videos" in hf_data and isinstance(hf_data["videos"], list):
            unwrapped_videos: list[Any] = []
            video_metadata: list[Mapping[str, Any] | None] = []
            has_metadata = False
            for item in hf_data["videos"]:
                if (
                    isinstance(item, tuple)
                    and len(item) == 2
                    and isinstance(item[1], Mapping)
                ):
                    unwrapped_videos.append(item[0])
                    video_metadata.append(item[1])
                    has_metadata = True
                else:
                    unwrapped_videos.append(item)
                    video_metadata.append(None)
            hf_data["videos"] = unwrapped_videos
            if has_metadata:
                hf_data["video_metadata"] = video_metadata
            else:
                raw_meta = getattr(mm_items.get("video"), "metadata", None)
                if isinstance(raw_meta, Mapping) or (
                    isinstance(raw_meta, Sequence)
                    and any(m is not None for m in raw_meta)
                ):
                    hf_data["video_metadata"] = raw_meta
        # Keep per-item variable-resolution tensors unstacked in BatchFeature.
        return hf_inputs._replace(
            hf_data=hf_data,
            hf_kwargs=dict(hf_inputs.hf_kwargs, return_tensors=None),
        )

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return {
            "pixel_values": MultiModalFieldConfig.batched("image"),
            "videos": MultiModalFieldConfig.batched("video"),
            "video_pixel_values": MultiModalFieldConfig.batched("video"),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        mm_token_id = self._dummy_mm_token_id
        updates: list[PromptUpdate] = [
            PromptInsertion(
                modality="image",
                target=PromptIndexTargets.start(),
                insertion=[mm_token_id],
            ),
        ]
        if self.info.get_hf_config().temporal_num_hidden_layers > 0:
            updates.append(
                PromptInsertion(
                    modality="video",
                    target=PromptIndexTargets.start(),
                    insertion=[mm_token_id],
                )
            )
        return updates


# ---------------------------------------------------------------------------
# Top-Level Embedding Model
# ---------------------------------------------------------------------------


@MULTIMODAL_REGISTRY.register_processor(
    MistralContrastiveMultiModalProcessor,
    info=MistralContrastiveProcessingInfo,
    dummy_inputs=MistralContrastiveDummyInputsBuilder,
)
@default_pooling_type(seq_pooling_type="LAST")
class MistralContrastiveEmbeddingModel(
    nn.Module,
    SupportsMultiModal,
    SupportsQuant,
    SupportsEncoderCudaGraph,
):
    """vLLM pooling/embedding model for Mistral Contrastive (Clipstral)."""

    is_pooling_model = True
    # Clipstral resizes float32 pixels, which the uint8 device path cannot preserve.
    supports_mm_device_do_normalize = False

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".q_proj.": (".qkv_proj.", "q"),
            ".k_proj.": (".qkv_proj.", "k"),
            ".v_proj.": (".qkv_proj.", "v"),
            ".gate_proj.": (".gate_up_proj.", 0),
            ".up_proj.": (".gate_up_proj.", 1),
        }
    )

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image") or modality.startswith("video"):
            return None
        raise ValueError(f"Unsupported modality for MistralContrastive: {modality!r}")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

        config: MistralContrastiveConfig = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.multimodal_config = vllm_config.model_config.get_multimodal_config()

        text_config = config.get_text_config()
        self.projection_dim = config.projection_dim
        self.text_embed_dim = config.text_dim
        self.inputs_embeds_size = max(self.text_embed_dim, self.projection_dim)

        with self._mark_language_model(vllm_config):
            self.text_model = MistralContrastiveTextModel(
                config=text_config,
                projection_dim=self.projection_dim,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "text_model"),
            )

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.vision_model = MistralContrastiveVisionModel(
                config=config,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "vision_model"),
                device_normalize=bool(self.multimodal_config.mm_device_do_normalize),
            )

        with self._mark_tower_model(vllm_config, "video"):
            self.temporal_encoder: MistralContrastiveTemporalEncoder | None = (
                MistralContrastiveTemporalEncoder(
                    config=config,
                    quant_config=quant_config,
                    prefix=maybe_prefix(prefix, "temporal_encoder"),
                )
                if config.temporal_num_hidden_layers > 0
                else None
            )

        pooler_config = vllm_config.model_config.pooler_config
        assert pooler_config is not None
        self.pooler_config = pooler_config
        self.pooler = DispatchPooler.for_embedding(pooler_config)

        # Populated in embed_input_ids; consumed in forward.
        self._has_text_tokens = True
        self._mm_token_mask: torch.Tensor | None = None

    def get_text_features(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.text_model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
        )

    def get_image_features(
        self,
        pixel_values: torch.Tensor | list[torch.Tensor],
    ) -> torch.Tensor:
        return self.vision_model(_as_image_list(pixel_values))

    def get_video_features(
        self,
        videos: torch.Tensor | list[torch.Tensor],
    ) -> torch.Tensor:
        if not isinstance(self.temporal_encoder, MistralContrastiveTemporalEncoder):
            raise ValueError(
                "This MistralContrastive instance has no active temporal_encoder "
                "(temporal_num_hidden_layers == 0 or video modality disabled)."
            )
        if isinstance(videos, torch.Tensor):
            if videos.ndim == 4:
                video_list = [videos]
            elif videos.ndim == 5:
                video_list = list(videos.unbind(0))
            else:
                raise ValueError(
                    f"Expected 4D or 5D video tensor, got {tuple(videos.shape)}"
                )
        else:
            video_list = list(videos)

        all_frames: list[torch.Tensor] = []
        frames_per_video: list[int] = []
        for clip in video_list:
            if clip.ndim != 4:
                raise ValueError(
                    f"Expected 4D video clip (T, 3, H, W), got {tuple(clip.shape)}"
                )
            frames_per_video.append(clip.shape[0])
            all_frames.extend(clip.unbind(0))

        merged_frames, frame_grid_sizes = self.vision_model.encode_patches(all_frames)

        video_grid_thw: list[tuple[int, int, int]] = []
        tokens_per_video: list[int] = []
        frame_offset = 0
        for num_frames in frames_per_video:
            clip_grids = frame_grid_sizes[frame_offset : frame_offset + num_frames]
            frame_offset += num_frames
            hm, wm = clip_grids[0]
            if any(g != (hm, wm) for g in clip_grids):
                raise ValueError(
                    "All frames within a single video clip must share the same "
                    f"resized grid size, got {clip_grids}"
                )
            video_grid_thw.append((num_frames, hm, wm))
            tokens_per_video.append(num_frames * hm * wm)

        temporal_hidden = self.temporal_encoder(merged_frames, video_grid_thw)
        normed = self.vision_model.contrastive_pre_norm(temporal_hidden)
        pooled = torch.stack(
            [chunk.amax(dim=0) for chunk in normed.split(tokens_per_video, dim=0)],
            dim=0,
        )
        return self.vision_model.visual_projection(pooled)

    def _pad_mm_embeddings_tensor(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Pad `(N, proj_dim)` vision embeddings to `(N, inputs_embeds_size)`."""
        if embeddings.shape[-1] < self.inputs_embeds_size:
            pad_width = self.inputs_embeds_size - embeddings.shape[-1]
            embeddings = F.pad(embeddings, (0, pad_width))
        return embeddings

    def _pad_mm_embeddings(self, embeddings: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Convert `(N, proj_dim)` into `N` items of `(1, inputs_embeds_size)`."""
        embeddings = self._pad_mm_embeddings_tensor(embeddings)
        return tuple(emb.unsqueeze(0) for emb in embeddings.unbind(0))

    # -- SupportsEncoderCudaGraph (image tower) --

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        if not isinstance(self.vision_model, MistralContrastiveVisionModel) or not (
            len(self.vision_model.layers)
        ):
            return EncoderCudaGraphConfig(
                modalities=[],
                buffer_keys=[],
                out_hidden_size=self.inputs_embeds_size,
            )
        tower = self.vision_model
        attn = tower.encoder_attention
        graph_safe = (
            tower.attn_backend != AttentionBackendEnum.TORCH_SDPA
            and not attn._fp8_dynamic_scale
        )
        pixels_only = not self.multimodal_config.is_mm_embeds_enabled("image")
        return EncoderCudaGraphConfig(
            modalities=["image"] if graph_safe and pixels_only else [],
            buffer_keys=[
                "patches",
                "positions",
                "cu_seqlens",
                "max_seqlen",
                "sequence_lengths",
                "merge_indices",
                "pool_item_ids",
            ],
            out_hidden_size=self.inputs_embeds_size,
            padding_logics=MMEncoderAttention.get_cu_seqlens_padding_logics(
                tower.attn_backend, "cu_seqlens"
            ),
        )

    def get_encoder_cudagraph_budget_range(
        self, vllm_config: VllmConfig
    ) -> tuple[int, int]:
        tower = self.vision_model
        merged_patch_size = tower.patch_size * tower.spatial_merge_size
        min_budget = math.ceil(224 / merged_patch_size) ** 2
        single_max_img = (self.config.image_size // merged_patch_size) ** 2
        max_budget = max(
            min_budget,
            single_max_img,
            min(
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.model_config.max_model_len,
            ),
        )
        return min_budget, max_budget

    def get_encoder_cudagraph_item_specs(
        self, mm_kwargs: dict[str, Any]
    ) -> list[EncoderItemSpec]:
        tower = self.vision_model
        ps = tower.patch_size
        m = tower.spatial_merge_size
        images = _as_image_list(mm_kwargs["pixel_values"])
        specs: list[EncoderItemSpec] = []
        for img in images:
            h = img.shape[-2] // ps
            w = img.shape[-1] // ps
            if h % m or w % m:
                raise ValueError(
                    f"Image patch grid {h}x{w} is not divisible by "
                    f"spatial_merge_size={m}."
                )
            merged_tokens = (h // m) * (w // m)
            specs.append(
                EncoderItemSpec(
                    input_size=h * w,
                    output_tokens=1,
                    path_output_tokens={"default": merged_tokens},
                )
            )
        return specs

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        images = _as_image_list(mm_kwargs["pixel_values"])
        return {"pixel_values": [images[i] for i in indices]}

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
        tower = self.vision_model
        m = tower.spatial_merge_size
        num_patches = token_budget * m * m
        default_grid = max(self.config.image_size // tower.patch_size, 128)
        tower.ensure_rope_cache(default_grid, default_grid, device)
        cu_seqlens, max_seqlen, sequence_lengths = tower.packed_attention_metadata(
            [num_patches], device, num_sequences=max_batch_size
        )
        values: dict[str, torch.Tensor | None] = {
            "patches": torch.zeros(
                num_patches,
                tower.patch_conv.weight[0].numel(),
                device=device,
                dtype=tower.input_dtype,
            ),
            "positions": torch.zeros(num_patches, 2, dtype=torch.long, device=device),
            "cu_seqlens": cu_seqlens,
            "max_seqlen": max_seqlen,
            "sequence_lengths": sequence_lengths,
            "merge_indices": torch.arange(
                num_patches, dtype=torch.long, device=device
            ).view(token_budget, m * m),
            # 0 is the padding sentinel; real images use 1..max_batch_size.
            "pool_item_ids": torch.zeros(token_budget, dtype=torch.long, device=device),
        }
        return EncoderCudaGraphCaptureInputs(
            values={k: v for k, v in values.items() if v is not None}
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        tower = self.vision_model
        m = tower.spatial_merge_size
        images = [
            img.to(device=tower.device, dtype=tower.input_dtype)
            for img in _as_image_list(mm_kwargs["pixel_values"])
        ]
        patches, grid_sizes = pack_image_patches(
            images, (tower.patch_size, tower.patch_size)
        )
        max_h = max(h for h, _ in grid_sizes)
        max_w = max(w for _, w in grid_sizes)
        # If an image exceeds the captured RoPE cache table, signal overflow so
        # EncoderCudaGraphManager falls back cleanly to eager execution.
        if (
            tower._rope_cache is None
            or max_h > tower._rope_cache[0]
            or max_w > tower._rope_cache[1]
        ):
            oversized = torch.empty(
                (patches.shape[0] + 10**9, 2), dtype=torch.long, device="meta"
            )
            return EncoderCudaGraphReplayBuffers(values={"positions": oversized})

        cu_seqlens, _max_seqlen, sequence_lengths = tower.packed_attention_metadata(
            [h * w for h, w in grid_sizes],
            patches.device,
            num_sequences=max_batch_size,
        )
        merged_grid_sizes = [(h // m, w // m) for h, w in grid_sizes]
        values: dict[str, torch.Tensor | None] = {
            "patches": patches,
            "positions": _patch_grid_positions(grid_sizes, patches.device),
            "cu_seqlens": cu_seqlens,
            "sequence_lengths": sequence_lengths,
            "merge_indices": _make_merge_indices(grid_sizes, m, patches.device),
            "pool_item_ids": _make_pool_item_ids(merged_grid_sizes, patches.device),
        }
        return EncoderCudaGraphReplayBuffers(values=values)

    def encoder_cudagraph_forward(
        self,
        values: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        projected = self.vision_model.forward_packed(
            patches=values["patches"],
            positions=values["positions"],
            cu_seqlens=values["cu_seqlens"],
            max_seqlen=values["max_seqlen"],
            sequence_lengths=values.get("sequence_lengths"),
            merge_indices=values["merge_indices"],
            pool_item_ids=values["pool_item_ids"],
        )
        return self._pad_mm_embeddings_tensor(projected)

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        embeddings = self.embed_multimodal(**mm_kwargs)
        if isinstance(embeddings, torch.Tensor):
            return embeddings
        return torch.cat(list(embeddings), dim=0)

    def _parse_and_validate_multimodal_inputs(
        self, **kwargs: object
    ) -> dict[str, MistralContrastiveImageInputs | MistralContrastiveVideoInputs]:
        modalities: dict[
            str, MistralContrastiveImageInputs | MistralContrastiveVideoInputs
        ] = {}
        # Preserve modality order from kwargs to match placeholder order.
        for key in kwargs:
            if key == "pixel_values" and "images" not in modalities:
                val = kwargs["pixel_values"]
                if val is not None:
                    modalities["images"] = MistralContrastiveImageInputs(
                        type="pixel_values",
                        data=val,  # type: ignore[typeddict-item]
                    )
            elif key in ("videos", "video_pixel_values") and "videos" not in modalities:
                val = kwargs[key]
                if val is not None:
                    modalities["videos"] = MistralContrastiveVideoInputs(
                        type="pixel_values_videos",
                        data=val,  # type: ignore[typeddict-item]
                    )
        return modalities

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        modalities = self._parse_and_validate_multimodal_inputs(**kwargs)
        if not modalities:
            return []

        multimodal_embeddings: tuple[torch.Tensor, ...] = ()
        for modality, mm_input in modalities.items():
            if modality == "images":
                img_feats = self.get_image_features(mm_input["data"])
                multimodal_embeddings += self._pad_mm_embeddings(img_feats)
            elif modality == "videos":
                vid_feats = self.get_video_features(mm_input["data"])
                multimodal_embeddings += self._pad_mm_embeddings(vid_feats)
        return multimodal_embeddings

    def _embed_text_input_ids(
        self,
        input_ids: torch.Tensor,
        embed_input_ids: Callable[[torch.Tensor], torch.Tensor],
        *,
        is_multimodal: torch.Tensor | None,
    ) -> torch.Tensor:
        inputs_embeds = super()._embed_text_input_ids(
            input_ids,
            embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if inputs_embeds.shape[1] < self.inputs_embeds_size:
            pad_width = self.inputs_embeds_size - inputs_embeds.shape[1]
            inputs_embeds = F.pad(inputs_embeds, (0, pad_width))
        return inputs_embeds

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        has_mm_embeddings = (
            multimodal_embeddings is not None and len(multimodal_embeddings) > 0
        )
        self._mm_token_mask = is_multimodal
        self._has_text_tokens = dual_encoder_has_text_tokens(
            has_mm_embeddings, is_multimodal
        )

        if multimodal_embeddings is None or is_multimodal is None:
            return super().embed_input_ids(input_ids)

        return super().embed_input_ids(
            input_ids,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        if intermediate_tensors is not None:
            raise RuntimeError("Pipeline parallelism is not supported for this model.")

        assert inputs_embeds is not None
        vision_embeds = inputs_embeds[:, : self.projection_dim]
        if not self._has_text_tokens:
            return vision_embeds

        text_inputs_embeds = inputs_embeds[:, : self.text_embed_dim]
        text_features = self.get_text_features(input_ids, positions, text_inputs_embeds)
        mm_mask = self._mm_token_mask
        if mm_mask is not None and mm_mask.shape[0] < vision_embeds.shape[0]:
            # PIECEWISE CUDA graphs pad inputs_embeds beyond unpadded num_tokens.
            mm_mask = F.pad(mm_mask, (0, vision_embeds.shape[0] - mm_mask.shape[0]))
        return merge_dual_encoder_text_and_vision(text_features, vision_embeds, mm_mask)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_prefixes=["logit_scale"],
        )
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
