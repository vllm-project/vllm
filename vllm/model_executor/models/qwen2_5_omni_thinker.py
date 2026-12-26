# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Inference-only Qwen2.5-Omni model (thinker part)."""

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from functools import partial
from typing import Annotated, Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from packaging.version import Version
from transformers import PreTrainedConfig
from transformers.feature_extraction_utils import BatchFeature
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
    Qwen2_5OmniAudioEncoderConfig,
    Qwen2_5OmniThinkerConfig,
)
from transformers.models.qwen2_5_omni.processing_qwen2_5_omni import (
    Qwen2_5OmniProcessor,
    Qwen2_5OmniProcessorKwargs,
)
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
from transformers.models.whisper import WhisperFeatureExtractor
from typing_extensions import TypeVar

from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions, VideoDummyOptions
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import set_forward_context
from vllm.inputs import ModalityData, MultiModalDataDict
from vllm.model_executor.layers.activation import _ACTIVATION_REGISTRY
from vllm.model_executor.layers.attention.mm_encoder_attention import (
    MMEncoderAttention,
)
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.qwen2_5_vl import (
    Qwen2_5_VisionTransformer,
    Qwen2_5_VLImageEmbeddingInputs,
    Qwen2_5_VLImageInputs,
    Qwen2_5_VLImagePixelInputs,
    Qwen2_5_VLProcessingInfo,
    Qwen2_5_VLVideoEmbeddingInputs,
    Qwen2_5_VLVideoInputs,
    Qwen2_5_VLVideoPixelInputs,
)
from vllm.model_executor.models.qwen2_audio import (
    Qwen2AudioProcessingInfo,
    _get_feat_extract_output_lengths,
)
from vllm.model_executor.models.qwen2_vl import (
    Qwen2VLMultiModalDataParser,
    Qwen2VLProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    ImageItem,
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
    VideoItem,
)
from vllm.multimodal.parse import (
    AudioProcessorItems,
    DictEmbeddingItems,
    ImageSize,
    ModalityDataItems,
    MultiModalDataItems,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseProcessingInfo,
)
from vllm.multimodal.processing.processor import (
    BaseMultiModalProcessor,
    HFMultiModalInputs,
    MultiModalProcessingResult,
    MultiModalPromptUpdates,
    PlaceholderFeaturesInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.multimodal.utils import get_mm_embedding_modality_masks
from vllm.sequence import IntermediateTensors
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.utils.torch_utils import async_tensor_h2d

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
    split_list_into_ranges,
)
from .vision import get_fp8_padded_hidden_size, get_vit_attn_backend
from .whisper import _create_fake_bias_for_k_proj


def _get_feature_tensor(feature: MultiModalFeatureSpec, key: str) -> torch.Tensor:
    data = feature.data
    assert data is not None
    tensor = data[key].data
    assert isinstance(tensor, torch.Tensor)
    return tensor


def unpad_and_flat_audio_features(
    input_audio_features: torch.Tensor | Sequence[torch.Tensor],
    audio_feature_lengths: torch.Tensor,
) -> torch.Tensor:
    """Unpad and flatten stacked or ragged per-audio features."""
    if len(audio_feature_lengths) != len(input_audio_features):
        raise ValueError(
            "Length of audio_feature_lengths must match "
            "the batch size of input_audio_features."
        )
    unpadded_features = [
        audio_feature[..., :length]
        for audio_feature, length in zip(input_audio_features, audio_feature_lengths)
    ]
    return torch.cat(unpadded_features, dim=-1)


def may_interleave_audio_video(multimodal_embeddings: Sequence[torch.Tensor]) -> bool:
    """Whether the batch may hold interleaved audio-in-video tokens.

    Judged from the modality the encoder gather sets on each embedding, so it
    needs no host read of `input_ids`. Untagged embeddings count as possibly
    interleaved.
    """
    modalities = {getattr(embed, "modality", None) for embed in multimodal_embeddings}
    return None in modalities or {"audio", "video"} <= modalities


def get_omni_modality_masks(
    input_ids: torch.Tensor,
    multimodal_embeddings: Sequence[torch.Tensor],
    is_multimodal: torch.Tensor,
    token_ids: Mapping[str, int],
) -> dict[str, torch.Tensor]:
    """Position mask per modality in `token_ids`, restricted to `is_multimodal`.

    Built from the batch placement the encoder gather attaches to each
    embedding. Without it, falls back to reading `input_ids` on the host; that
    read is deliberately not allow-listed so VLLM_GPU_SYNC_CHECK flags a lost
    placement.
    """
    masks = get_mm_embedding_modality_masks(multimodal_embeddings, is_multimodal)
    if masks is not None:
        return {
            modality: masks[modality]
            if modality in masks
            else torch.zeros_like(is_multimodal)
            for modality in token_ids
        }
    input_ids_cpu = input_ids.cpu()
    return {
        modality: is_multimodal & (input_ids_cpu == token_id)
        for modality, token_id in token_ids.items()
    }


def check_interleaved_audio_video(
    is_video: torch.Tensor,
    is_audio: torch.Tensor,
    num_video: int,
    num_audio: int,
) -> bool:
    """Check if video and audio positions are interleaved in any per-video span.

    For use_audio_in_video=True, each video placeholder is expanded into one
    local span containing only video/audio pad tokens, bounded by non-pad
    tokens such as audio_start/audio_end. Check each contiguous V/A span
    independently instead of requiring all V/A tokens in the whole sequence to
    form one global dense range; otherwise multi-video requests can be
    misclassified as non-interleaved because of the boundary tokens between
    videos.
    """
    if num_video == 0 or num_audio == 0:
        return False

    va_pos = (is_video | is_audio).nonzero(as_tuple=True)[0]
    if len(va_pos) == 0:
        return False

    span_start = 0
    for span_end in range(1, len(va_pos) + 1):
        is_last = span_end == len(va_pos)
        if not is_last and va_pos[span_end].item() == va_pos[span_end - 1].item() + 1:
            continue

        span = va_pos[span_start:span_end]
        span_is_video = is_video[span]
        span_is_audio = is_audio[span]
        if span_is_video.any() and span_is_audio.any():
            video_offsets = span_is_video.nonzero(as_tuple=True)[0]
            audio_offsets = span_is_audio.nonzero(as_tuple=True)[0]
            if (
                video_offsets[0].item() < audio_offsets[-1].item()
                and audio_offsets[0].item() < video_offsets[-1].item()
            ):
                return True

        span_start = span_end

    return False


def merge_interleaved_embeddings(
    inputs_embeds: torch.Tensor,
    multimodal_embeddings: "MultiModalEmbeddings",
    is_video: torch.Tensor,
    is_audio: torch.Tensor,
    is_multimodal: torch.Tensor,
) -> torch.Tensor:
    """Merge embeddings for interleaved audio-in-video sequences.

    When use_audio_in_video=True, video and audio tokens are interleaved in
    the token sequence, but embeddings are provided as separate contiguous
    tensors. This function scatters each modality by the `modality` attribute
    attached to each embedding tensor (set during encoder gather) and also
    supports image embeddings in the same interleaved request.

    Args:
        inputs_embeds: The input embeddings tensor to merge into.
        multimodal_embeddings: List of embedding tensors (video, audio, image).
        is_video: Boolean mask for video token positions.
        is_audio: Boolean mask for audio token positions.
        is_multimodal: Boolean mask for all multimodal token positions.

    Returns:
        The merged inputs_embeds tensor with multimodal embeddings scattered
        to their correct positions.

    """
    from vllm.multimodal.utils import get_mm_embedding_modalities

    def _merge_embedding_group(
        mask: torch.Tensor,
        embeddings: Sequence[torch.Tensor],
        modality: str,
    ) -> None:
        num_expected_tokens = mask.sum().item()
        num_actual_tokens = sum(embedding.shape[0] for embedding in embeddings)
        if num_actual_tokens != num_expected_tokens:
            raise ValueError(
                f"Attempted to assign {num_actual_tokens} {modality} tokens "
                f"to {num_expected_tokens} placeholders"
            )
        if embeddings:
            inputs_embeds[mask] = torch.cat(list(embeddings), dim=0)

    # Qwen Omni multimodal placeholders are image/video/audio; after excluding
    # video and audio positions, the remaining multimodal positions are images.
    is_image = is_multimodal & ~is_video & ~is_audio

    embedding_modalities = get_mm_embedding_modalities(multimodal_embeddings)

    video_embeds = [
        embedding
        for embedding, modality in zip(multimodal_embeddings, embedding_modalities)
        if modality == "video"
    ]
    audio_embeds = [
        embedding
        for embedding, modality in zip(multimodal_embeddings, embedding_modalities)
        if modality == "audio"
    ]
    image_embeds = [
        embedding
        for embedding, modality in zip(multimodal_embeddings, embedding_modalities)
        if modality == "image"
    ]

    _merge_embedding_group(is_video, video_embeds, "video")
    _merge_embedding_group(is_audio, audio_embeds, "audio")
    _merge_embedding_group(is_image, image_embeds, "image")

    return inputs_embeds


class SinusoidsPositionEmbedding(nn.Module):
    def __init__(self, length: int, channels: int, max_timescale: int = 10000):
        super().__init__()
        log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
        inv_timescales = torch.exp(
            -log_timescale_increment * torch.arange(channels // 2).float()
        )
        scaled_time = torch.arange(length)[:, None] * inv_timescales[None, :]
        self.register_buffer(
            "positional_embedding",
            torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1),
            persistent=False,
        )

    def forward(self, seqlen: int) -> torch.Tensor:
        return self.positional_embedding[:seqlen, :]


class Qwen2_5OmniAudioAttention(nn.Module):
    def __init__(self, config: Qwen2_5OmniAudioEncoderConfig, prefix: str = ""):
        super().__init__()
        embed_dim = config.d_model
        num_heads = config.encoder_attention_heads
        self.head_dim = embed_dim // num_heads
        if self.head_dim * num_heads != embed_dim:
            raise ValueError(
                f"d_model ({embed_dim}) must be divisible by "
                f"encoder_attention_heads ({num_heads})."
            )
        tp_size = get_tensor_model_parallel_world_size()
        disable_tp = num_heads % tp_size != 0

        self.qkv_proj = QKVParallelLinear(
            hidden_size=embed_dim,
            head_size=self.head_dim,
            total_num_heads=num_heads,
            total_num_kv_heads=num_heads,
            bias=True,
            disable_tp=disable_tp,
            prefix=f"{prefix}.qkv_proj",
        )
        self.out_proj = RowParallelLinear(
            input_size=embed_dim,
            output_size=embed_dim,
            bias=True,
            disable_tp=disable_tp,
            prefix=f"{prefix}.out_proj",
        )
        self.attn = MMEncoderAttention(
            num_heads=num_heads if disable_tp else num_heads // tp_size,
            head_size=self.head_dim,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = (
            x.view(1, seq_length, -1, self.head_dim) for x in qkv.chunk(3, dim=-1)
        )
        attn_output = self.attn(
            query=q,
            key=k,
            value=v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        output, _ = self.out_proj(attn_output.view(seq_length, -1))
        return output


class Qwen2_5OmniAudioEncoderLayer(nn.Module):
    def __init__(self, config: Qwen2_5OmniAudioEncoderConfig, prefix: str = ""):
        super().__init__()
        embed_dim = config.d_model
        self.self_attn = Qwen2_5OmniAudioAttention(config, prefix=f"{prefix}.self_attn")
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.activation_fn = _ACTIVATION_REGISTRY[config.activation_function]
        disable_tp = (
            config.encoder_attention_heads % get_tensor_model_parallel_world_size() != 0
        )
        self.fc1 = ColumnParallelLinear(
            embed_dim,
            config.encoder_ffn_dim,
            bias=True,
            disable_tp=disable_tp,
            prefix=f"{prefix}.fc1",
        )
        self.fc2 = RowParallelLinear(
            config.encoder_ffn_dim,
            embed_dim,
            bias=True,
            disable_tp=disable_tp,
            prefix=f"{prefix}.fc2",
        )
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.self_attn_layer_norm(hidden_states),
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )

        residual = hidden_states
        hidden_states, _ = self.fc1(self.final_layer_norm(hidden_states))
        hidden_states, _ = self.fc2(self.activation_fn(hidden_states))
        hidden_states = residual + hidden_states

        # Clamp for numerical stability with fp16
        if hidden_states.dtype == torch.float16:
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(
                hidden_states, min=-clamp_value, max=clamp_value
            )

        return hidden_states


class Qwen2_5OmniAudioEncoder(nn.Module):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".self_attn.q_proj.": (".self_attn.qkv_proj.", "q"),
            ".self_attn.k_proj.": (".self_attn.qkv_proj.", "k"),
            ".self_attn.v_proj.": (".self_attn.qkv_proj.", "v"),
        }
    )

    def __init__(self, config: Qwen2_5OmniAudioEncoderConfig, prefix: str = ""):
        super().__init__()
        embed_dim = config.d_model
        num_heads = config.encoder_attention_heads
        self.embed_dim = embed_dim
        self.n_window = config.n_window
        tp_size = get_tensor_model_parallel_world_size()
        self.tp_size = tp_size if num_heads % tp_size == 0 else 1

        self.conv1 = nn.Conv1d(config.num_mel_bins, embed_dim, 3, padding=1)
        self.conv2 = nn.Conv1d(embed_dim, embed_dim, 3, stride=2, padding=1)
        self.positional_embedding = SinusoidsPositionEmbedding(
            config.max_source_positions, embed_dim
        )
        # Not used in the forward pass, but present in the checkpoint.
        self.audio_bos_eos_token = nn.Embedding(2, config.output_dim)
        self.layers = nn.ModuleList(
            [
                Qwen2_5OmniAudioEncoderLayer(config, prefix=f"{prefix}.layers.{i}")
                for i in range(config.encoder_layers)
            ]
        )
        self.ln_post = nn.LayerNorm(embed_dim)
        self.proj = ReplicatedLinear(
            embed_dim,
            config.output_dim,
            bias=True,
            return_bias=False,
            prefix=f"{prefix}.proj",
        )

        head_dim = embed_dim // num_heads
        self.fp8_padded_hidden_size = get_fp8_padded_hidden_size(num_heads, head_dim)
        self.attn_backend = get_vit_attn_backend(
            head_size=head_dim, dtype=torch.get_default_dtype()
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.conv1.weight.dtype

    def forward(
        self, input_features: torch.Tensor, feature_lens: torch.Tensor
    ) -> torch.Tensor:
        """Encode a flattened batch of audio features.

        Args:
            input_features: Mel features `[num_mel_bins, total_frames]` on device.
            feature_lens: Per-item frame counts, on the host.

        """
        device = input_features.device
        # Length bookkeeping stays on the host so no step needs a device read.
        chunk_size = self.n_window * 2
        chunk_lens = []
        for length in feature_lens.tolist():
            full_chunks, remainder = divmod(length, chunk_size)
            chunk_lens.extend([chunk_size] * full_chunks)
            if remainder:
                chunk_lens.append(remainder)
        chunk_lens_np = np.asarray(chunk_lens)

        padded = nn.utils.rnn.pad_sequence(
            input_features.T.split(chunk_lens), batch_first=True
        ).transpose(1, 2)
        frame_mask = np.arange(padded.shape[-1]) < chunk_lens_np[:, None]
        hidden_states = F.gelu(self.conv1(padded))
        hidden_states = hidden_states * async_tensor_h2d(frame_mask, device)[:, None]
        hidden_states = F.gelu(self.conv2(hidden_states)).transpose(1, 2)
        hidden_states = hidden_states + self.positional_embedding(
            hidden_states.shape[1]
        ).to(hidden_states.dtype)

        # Each chunk is one attention window.
        window_lens_np = (chunk_lens_np + 1) // 2
        token_mask = np.arange(hidden_states.shape[1]) < window_lens_np[:, None]
        hidden_states = hidden_states.flatten(0, 1).index_select(
            0, async_tensor_h2d(np.flatnonzero(token_mask), device)
        )
        cu_seqlens_np = np.cumsum([0, *window_lens_np], dtype=np.int32)

        cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(
            self.attn_backend,
            cu_seqlens_np,
            self.embed_dim,
            self.tp_size,
            device,
            fp8_padded_hidden_size=self.fp8_padded_hidden_size,
        )
        # Kept on the host: the attention wrappers read it with `.item()`.
        max_seqlen = torch.tensor(
            MMEncoderAttention.compute_max_seqlen(self.attn_backend, cu_seqlens_np),
            dtype=torch.int32,
            device="cpu",
        )
        sequence_lengths = MMEncoderAttention.maybe_compute_seq_lens(
            self.attn_backend, cu_seqlens_np, device
        )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, cu_seqlens, max_seqlen, sequence_lengths
            )

        # Average adjacent token pairs within each item, dropping an odd tail.
        item_lens = ((feature_lens + 1) // 2).tolist()
        pair_starts = np.concatenate(
            [
                np.arange(offset, offset + length - 1, 2)
                for offset, length in zip(np.cumsum([0, *item_lens]), item_lens)
            ]
        )
        pair_indices = async_tensor_h2d(pair_starts, device)
        hidden_states = (
            hidden_states[pair_indices] + hidden_states[pair_indices + 1]
        ) / 2
        return self.proj(self.ln_post(hidden_states))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # The checkpoint has no k_proj bias, but the fused qkv_proj does.
        weights = _create_fake_bias_for_k_proj(weights, ".k_proj.weight")
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


class Qwen2_5OmniAudioFeatureInputs(TensorSchema):
    """Dimensions:
    - na: Number of audios
    - nmb: Number of mel bins
    - msl: Maximum sequence length
    - tsl: Total sequence length
    """

    type: Literal["audio_features"]
    input_features: Annotated[
        torch.Tensor | list[torch.Tensor],
        TensorShape("nmb", "tsl", dynamic_dims={"tsl"}),
    ]

    audio_feature_lengths: Annotated[torch.Tensor, TensorShape("na")]

    feature_attention_mask: Annotated[
        torch.Tensor | list[torch.Tensor],
        TensorShape("na", "msl", dynamic_dims={"msl"}),
    ]


def create_qwen2_5_omni_thinker_field_factory(
    spatial_merge_size: int,
) -> Callable[[Mapping[str, torch.Tensor]], Mapping[str, MultiModalFieldConfig]]:
    def _qwen2_5_omni_thinker_field_config(hf_inputs: Mapping[str, torch.Tensor]):
        audio_feature_lengths = hf_inputs.get(
            "audio_feature_lengths", torch.empty((0,))
        ).flatten()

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

        num_videos = len(video_grid_sizes)

        return dict(
            input_audio_features=MultiModalFieldConfig.flat_from_sizes(
                "audio", audio_feature_lengths, dim=1
            ),
            feature_attention_mask=MultiModalFieldConfig.batched(
                "audio", keep_on_cpu=True
            ),
            audio_feature_lengths=MultiModalFieldConfig.batched(
                "audio", keep_on_cpu=True
            ),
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
            second_per_grid_ts=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
            use_audio_in_video=MultiModalFieldConfig.shared(
                "video", num_videos, keep_on_cpu=True
            ),
        )

    return _qwen2_5_omni_thinker_field_config


class Qwen2_5OmniThinkerMultiModalDataParser(Qwen2VLMultiModalDataParser):
    embedding_fields = {
        **Qwen2VLMultiModalDataParser.embedding_fields,
        "video": {
            **Qwen2VLMultiModalDataParser.embedding_fields["video"],
            "second_per_grid_ts": "metadata",
        },
        "audio": {
            "input_audio_features": "values",
            "audio_feature_lengths": "metadata",
        },
    }

    def __init__(self, spatial_merge_size: int, *args, **kwargs):
        self._spatial_merge_size = spatial_merge_size
        super().__init__(self._spatial_merge_size, *args, **kwargs)

    def _parse_audio_data(
        self,
        data: dict[str, torch.Tensor] | ModalityData[ImageItem],
    ) -> ModalityDataItems[Any, Any] | None:
        if isinstance(data, dict):
            required, optional = self.embedding_field_sets("audio")
            data = dict(data)
            if "audio_feature_lengths" in data:
                data["audio_feature_lengths"] = data["audio_feature_lengths"].flatten()
            return DictEmbeddingItems(
                data,
                modality="audio",
                required_fields=required,
                optional_fields=optional,
                fields_factory=create_qwen2_5_omni_thinker_field_factory(
                    self._spatial_merge_size
                ),
            )

        return super()._parse_audio_data(data)

    def _parse_video_data(
        self,
        data: dict[str, torch.Tensor] | ModalityData[VideoItem],
    ) -> ModalityDataItems[Any, Any] | None:
        if isinstance(data, dict):
            required, optional = self.embedding_field_sets("video")
            # Legacy embedding inputs omit timing and use the model's default.
            required.discard("second_per_grid_ts")
            optional.add("second_per_grid_ts")
            if "second_per_grid_ts" in data:
                data = {
                    **data,
                    "second_per_grid_ts": data["second_per_grid_ts"].flatten(),
                }
            return DictEmbeddingItems(
                data,
                modality="video",
                required_fields=required,
                optional_fields=optional,
                fields_factory=create_qwen2_5_omni_thinker_field_factory(
                    self._spatial_merge_size
                ),
            )
        return super()._parse_video_data(data)


class Qwen2_5OmniThinkerProcessingInfo(
    Qwen2AudioProcessingInfo, Qwen2_5_VLProcessingInfo
):
    processor_kwargs_cls: type = Qwen2_5OmniProcessorKwargs

    def get_hf_config(self):
        return self.ctx.get_hf_config(Qwen2_5OmniThinkerConfig)

    def get_hf_processor(self, **kwargs: object) -> Qwen2_5OmniProcessor:
        return self.ctx.get_hf_processor(
            Qwen2_5OmniProcessor,
            **kwargs,
        )

    def get_feature_extractor(self, **kwargs: object):
        hf_processor = self.get_hf_processor(**kwargs)
        feature_extractor = hf_processor.feature_extractor
        assert isinstance(feature_extractor, WhisperFeatureExtractor)
        return feature_extractor

    def get_data_parser(self):
        feature_extractor = self.get_feature_extractor()

        return Qwen2_5OmniThinkerMultiModalDataParser(
            spatial_merge_size=self.get_hf_config().vision_config.spatial_merge_size,
            target_sr=feature_extractor.sampling_rate,
            target_channels=self.get_target_channels(),
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def get_target_channels(self) -> int:
        """Return target audio channels for Qwen2.5 Omni models (mono)."""
        return 1

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": None, "image": None, "video": None}

    def get_extra_profiled_modalities(
        self, modalities: Collection[str]
    ) -> Collection[str]:
        extra = super().get_extra_profiled_modalities(modalities)
        if self._get_videos_kwargs().get("use_audio_in_video"):
            return [modality for modality in extra if modality != "video"]
        return extra

    def _get_videos_kwargs(self) -> dict[str, Any]:
        processor = self.get_hf_processor()
        return processor._merge_kwargs(
            self.processor_kwargs_cls,
            tokenizer_init_kwargs=processor.tokenizer.init_kwargs,
            **self.ctx.get_merged_mm_kwargs({}),
        )["videos_kwargs"]

    def _get_video_size(self) -> dict[str, int]:
        merged_kwargs = self.ctx.get_merged_mm_kwargs({})
        if merged_kwargs.keys() & {"size", "min_pixels", "max_pixels"}:
            return self._get_vision_size(
                merged_kwargs,
                default_size=self.get_hf_processor().video_processor.size,
            )
        return self._get_videos_kwargs()["size"]

    def get_video_size_with_most_features(self) -> ImageSize:
        return self.get_image_size_with_most_features(
            max_pixels=self._get_video_size()["longest_edge"]
        )

    def get_video_frame_size(self, width: int, height: int) -> ImageSize:
        video_processor = self.get_hf_processor().video_processor
        if not self._get_videos_kwargs().get("do_resize", video_processor.do_resize):
            return ImageSize(width=width, height=height)
        vision_config = self.get_hf_config().vision_config
        video_size = self._get_video_size()
        resized_height, resized_width = smart_resize(
            height=height,
            width=width,
            factor=vision_config.patch_size * vision_config.spatial_merge_size,
            min_pixels=video_size["shortest_edge"],
            max_pixels=video_size["longest_edge"],
        )
        return ImageSize(width=resized_width, height=resized_height)

    def get_num_frames_with_most_features(
        self,
        seq_len: int,
        num_videos: int,
        max_frames_per_video: int | None = None,
    ) -> int:
        video_processor = self.get_hf_processor().video_processor
        temporal_patch_size = video_processor.temporal_patch_size
        target_size = self.get_video_size_with_most_features()
        tokens_per_step = self.get_num_video_tokens(
            image_width=target_size.width,
            image_height=target_size.height,
            num_frames=temporal_patch_size,
            image_processor=video_processor,
            mm_kwargs={},
        )
        num_videos = max(num_videos, 1)
        num_steps = max(seq_len // num_videos // tokens_per_step, 1)
        num_frames = num_steps * temporal_patch_size
        if max_frames_per_video is not None:
            num_frames = min(num_frames, max_frames_per_video)
        return num_frames

    def get_max_video_tokens(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> int:
        return seq_len

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int] | None = None,
    ) -> Mapping[str, int]:
        mm_counts = mm_counts or {}
        requested_modalities = {m for m, c in mm_counts.items() if c > 0}
        mm_max_tokens: dict[str, int] = {}

        if requested_modalities & {"image", "video"}:
            vl_tokens = Qwen2_5_VLProcessingInfo.get_mm_max_tokens_per_item(
                self,
                seq_len=seq_len,
                mm_counts=mm_counts,
            )
            mm_max_tokens.update(
                {
                    m: vl_tokens[m]
                    for m in ["image", "video"]
                    if m in requested_modalities
                }
            )

        if "audio" in requested_modalities:
            audio_tokens = Qwen2AudioProcessingInfo.get_mm_max_tokens_per_item(
                self,
                seq_len=seq_len,
                mm_counts=mm_counts,
            )
            mm_max_tokens["audio"] = audio_tokens["audio"]

        return mm_max_tokens


_I = TypeVar("_I", bound=BaseProcessingInfo, default=Qwen2_5OmniThinkerProcessingInfo)
_VI = TypeVar(
    "_VI",
    bound=Qwen2_5OmniThinkerProcessingInfo,
    default=Qwen2_5OmniThinkerProcessingInfo,
)


class Qwen2_5OmniThinkerDummyInputsBuilder(BaseDummyInputsBuilder[_VI]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_audios = mm_counts.get("audio", 0)
        num_images = mm_counts.get("image", 0)
        num_videos = mm_counts.get("video", 0)

        hf_processor = self.info.get_hf_processor()

        audio_token: str = hf_processor.audio_token
        image_token: str = hf_processor.image_token
        video_token: str = hf_processor.video_token

        return (
            audio_token * num_audios
            + image_token * num_images
            + video_token * num_videos
        )

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        feature_extractor = self.info.get_hf_processor().feature_extractor

        target_audio_length = (
            min(
                feature_extractor.chunk_length,
                30,
            )
            * feature_extractor.sampling_rate
        )

        target_width, target_height = self.info.get_image_size_with_most_features()
        video_size = self.info.get_video_size_with_most_features()
        num_frames = self.info.get_num_frames_with_most_features(
            seq_len, mm_counts.get("video", 0)
        )
        video_overrides = mm_options.get("video")
        if video_overrides and (video_overrides.width or video_overrides.height):
            video_size = self.info.get_video_frame_size(
                video_overrides.width or video_size.width,
                video_overrides.height or video_size.height,
            )
            video_overrides = VideoDummyOptions(
                count=video_overrides.count, num_frames=video_overrides.num_frames
            )
        elif (
            self.info.get_num_video_tokens(
                image_width=video_size.width,
                image_height=video_size.height,
                num_frames=num_frames,
                image_processor=self.info.get_hf_processor().video_processor,
                mm_kwargs={},
            )
            > seq_len
        ):
            video_size, num_frames = (
                self.info.get_video_size_and_frames_with_most_features(
                    seq_len, mm_counts
                )
            )

        mm_data = {
            "audio": self._get_dummy_audios(
                length=target_audio_length,
                num_audios=mm_counts.get("audio", 0),
                overrides=mm_options.get("audio"),
            ),
            "image": self._get_dummy_images(
                width=target_width,
                height=target_height,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            ),
            "video": self._get_dummy_videos(
                width=video_size.width,
                height=video_size.height,
                num_frames=num_frames,
                num_videos=mm_counts.get("video", 0),
                overrides=video_overrides,
            ),
        }

        return mm_data


# Transformers 5.23 validates audio counts unless video audio slots are marked.
_PASS_AUDIO_FROM_VIDEO_INDICES = Version(transformers.__version__) >= Version(
    "5.23.0.dev0"
)


class Qwen2_5OmniThinkerMultiModalProcessor(BaseMultiModalProcessor[_I]):
    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def _get_hf_mm_inputs(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> HFMultiModalInputs:
        hf_inputs = super()._get_hf_mm_inputs(mm_items, hf_kwargs)

        mm_counts = mm_items.get_all_counts()
        if hf_kwargs.get("use_audio_in_video"):
            num_videos = mm_counts.get("video", 0)
            if mm_counts.get("audio", 0) < num_videos:
                raise ValueError(
                    "Video doesn't have audio track with `audio_in_video=True`"
                )

            if num_videos and "text" in hf_inputs.hf_data:
                standalone_mm_counts = dict(mm_counts)
                standalone_mm_counts["audio"] -= num_videos
                hf_inputs.hf_data["text"] = self._get_hf_mm_text(standalone_mm_counts)
                if _PASS_AUDIO_FROM_VIDEO_INDICES:
                    num_standalone = standalone_mm_counts["audio"]
                    hf_inputs.hf_data["audio_from_video_indices"] = [
                        *range(num_videos),
                        *[None] * num_standalone,
                    ]

        hf_data = hf_inputs.hf_data
        normalized_kwargs = hf_inputs.hf_kwargs
        audios = hf_data.pop("audio", [])

        # NOTE: WhisperFeatureExtractor cannot handle empty list of audios
        if audios:
            hf_data["audio"] = audios
        elif (
            normalized_kwargs.get("use_audio_in_video")
            and "audio" not in hf_data
            and hf_data.get("videos")
        ):
            raise ValueError(
                "Video doesn't have audio track with `audio_in_video=True`"
            )

        merged = self.info.ctx.get_merged_mm_kwargs(normalized_kwargs)
        if hf_data.get("videos") and (
            merged.keys() & {"size", "min_pixels", "max_pixels"}
        ):
            normalized_kwargs = dict(normalized_kwargs)
            video_size = dict(self.info.get_hf_processor().video_processor.size)
            size_override = merged.get("size")
            if size_override is not None:
                video_size = video_size | size_override
            min_pixels = merged.get("min_pixels")
            if min_pixels is not None:
                video_size["shortest_edge"] = min_pixels
            max_pixels = merged.get("max_pixels")
            if max_pixels is not None:
                video_size["longest_edge"] = max_pixels
            normalized_kwargs["size"] = video_size

        return hf_inputs._replace(hf_kwargs=normalized_kwargs)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return create_qwen2_5_omni_thinker_field_factory(
            self.info.get_hf_config().vision_config.spatial_merge_size
        )(hf_inputs)

    def _derive_audio_from_video_placeholders(
        self,
        placeholders: Mapping[str, list[PlaceholderFeaturesInfo]],
        mm_prompt_updates: MultiModalPromptUpdates,
    ) -> Mapping[str, list[PlaceholderFeaturesInfo]]:
        """Helper to derive audio placeholders from video placeholders when
        use_audio_in_video=True.
        """
        if "video" not in placeholders:
            return placeholders

        # Validate audio and video counts match
        num_videos = len(placeholders["video"])
        num_audios = len(mm_prompt_updates.get("audio", []))
        if num_audios != num_videos:
            raise ValueError(
                f"use_audio_in_video requires equal number of audio and video "
                f"items, got {num_audios=}, {num_videos=}"
            )

        tokenizer = self.info.get_tokenizer()
        processor = self.info.get_hf_processor()
        audio_token_id = tokenizer.get_vocab()[processor.audio_token]
        video_token_id = tokenizer.get_vocab()[processor.video_token]

        result_placeholders = dict(placeholders)
        audio_placeholders = []
        video_placeholders = []

        # Each video is paired with one audio
        for video_idx, video_placeholder in enumerate(placeholders["video"]):
            # Create is_embed mask selecting only audio tokens
            audio_is_embed = torch.tensor(video_placeholder.tokens) == audio_token_id

            # Create is_embed mask selecting only video tokens
            video_is_embed = torch.tensor(video_placeholder.tokens) == video_token_id

            audio_placeholder = PlaceholderFeaturesInfo(
                modality="audio",
                item_idx=video_idx,
                start_idx=video_placeholder.start_idx,
                tokens=video_placeholder.tokens,
                is_embed=audio_is_embed,
            )
            audio_placeholders.append(audio_placeholder)

            # Update video placeholder with is_embed mask
            video_placeholder_with_mask = PlaceholderFeaturesInfo(
                modality="video",
                item_idx=video_idx,
                start_idx=video_placeholder.start_idx,
                tokens=video_placeholder.tokens,
                is_embed=video_is_embed,
            )
            video_placeholders.append(video_placeholder_with_mask)

        result_placeholders["audio"] = audio_placeholders
        result_placeholders["video"] = video_placeholders
        return result_placeholders

    def _maybe_apply_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        mm_res: MultiModalProcessingResult,
    ) -> tuple[list[int], Mapping[str, list[PlaceholderFeaturesInfo]]]:
        """Qwen2.5-Omni reimplements this function to handle `use_audio_in_video`."""
        mm_item_counts = mm_items.get_all_counts()
        prompt_ids = mm_res.prompt_ids
        mm_kwargs = mm_res.kwargs
        mm_prompt_updates = mm_res.prompt_updates

        self._validate_mm_kwargs(mm_kwargs, mm_item_counts)
        self._validate_mm_updates(mm_prompt_updates, mm_item_counts)

        # Detect use_audio_in_video from mm_kwargs
        use_audio_in_video = False
        if "video" in mm_kwargs:
            for item in mm_kwargs["video"]:
                if item and item.get("use_audio_in_video"):
                    use_audio_in_video_tensor = item["use_audio_in_video"].data
                    assert isinstance(use_audio_in_video_tensor, torch.Tensor)
                    if use_audio_in_video_tensor.numel() > 0:
                        use_audio_in_video = bool(use_audio_in_video_tensor.item())
                        break
            # for mutilmodality cache
            if any(item is None for item in mm_kwargs["video"]):
                video_token_id = self.info.get_hf_config().video_token_id
                audio_token_id = self.info.get_hf_config().audio_token_id
                video_audio_item_num = sum(
                    id in (video_token_id, audio_token_id) for id in prompt_ids
                )
                audio_updates_num = len(mm_prompt_updates.get("audio", []))
                video_updates_num = len(mm_prompt_updates.get("video", []))
                if video_audio_item_num != video_updates_num + audio_updates_num:
                    use_audio_in_video = True

        if use_audio_in_video and "audio" in mm_prompt_updates:
            # Filter out audio updates - they are embedded in video
            filtered_updates = {
                k: v for k, v in mm_prompt_updates.items() if k != "audio"
            }
            prompt_ids, mm_placeholders = self._apply_prompt_updates(
                prompt_ids,
                filtered_updates,
            )
            # Derive audio placeholders from video placeholders
            mm_placeholders = self._derive_audio_from_video_placeholders(
                mm_placeholders, mm_prompt_updates
            )
        else:
            prompt_ids, mm_placeholders = self._apply_prompt_updates(
                prompt_ids,
                mm_prompt_updates,
            )

        self._validate_mm_placeholders(mm_placeholders, mm_item_counts)

        return prompt_ids, mm_placeholders

    @classmethod
    def omni_get_updates_use_audio_in_video(
        cls,
        thinker_config: PreTrainedConfig,
        audio_len: int,
        video_grid_thw: list[int] | torch.Tensor,
        video_second_per_grid_t: float,
    ) -> list[int]:
        """Get video prompt updates when `use_audio_in_video` is True.

        In this case, audio and vision update ids will be split into
        chunks and interleaved (details in `_omni_get_input_positions_tensor`).

        <|video_bos|><|VIDEO|><|video_eos|> =>
        <|video_bos|><|audio_bos|>(... chunks ...)<|audio_eos|><|video_eos|>
        """
        audio_token_id = thinker_config.audio_token_index
        video_token_id = thinker_config.video_token_index
        audio_start_token_id = thinker_config.audio_start_token_id
        audio_end_token_id = thinker_config.audio_end_token_id
        seconds_per_chunk = thinker_config.seconds_per_chunk
        spatial_merge_size = thinker_config.vision_config.spatial_merge_size
        tokens_per_second = getattr(
            thinker_config.vision_config, "tokens_per_second", 25
        )

        grid_t = video_grid_thw[0]
        grid_h = video_grid_thw[1]
        grid_w = video_grid_thw[2]
        t_ntoken_per_chunk = int(tokens_per_second * seconds_per_chunk)
        t_index = (
            torch.arange(grid_t) * video_second_per_grid_t * tokens_per_second
        ).long()
        t_index_split_chunk = split_list_into_ranges(t_index, t_ntoken_per_chunk)

        updates = [audio_start_token_id]
        added_audio_len = 0
        for t_chunk in t_index_split_chunk:
            vision_ntoken_per_chunk = (
                len(t_chunk) * grid_h * grid_w // (spatial_merge_size**2)
            )
            updates.extend([video_token_id] * vision_ntoken_per_chunk)

            audio_chunk_size = min(t_ntoken_per_chunk, audio_len - added_audio_len)
            updates.extend(audio_chunk_size * [audio_token_id])
            added_audio_len += audio_chunk_size
        if added_audio_len < audio_len:
            updates.extend((audio_len - added_audio_len) * [audio_token_id])
        updates.extend([audio_end_token_id])

        return updates

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        tokenizer = self.info.get_tokenizer()
        assert isinstance(self.info, Qwen2VLProcessingInfo)
        image_processor = self.info.get_image_processor(**hf_processor_mm_kwargs)
        vocab = tokenizer.get_vocab()

        audio_token = processor.audio_token
        image_token = processor.image_token
        video_token = processor.video_token
        audio_token_id = vocab[audio_token]
        image_token_id = vocab[image_token]
        video_token_id = vocab[video_token]

        out_mm_data = out_mm_kwargs.get_data()
        audio_feature_lengths = out_mm_data.get("audio_feature_lengths")
        feature_attention_mask = out_mm_data.get("feature_attention_mask")
        if audio_feature_lengths is None and feature_attention_mask is None:
            audio_output_lengths = []
        elif audio_feature_lengths is not None:
            _, audio_output_lens = _get_feat_extract_output_lengths(
                audio_feature_lengths
            )
            audio_output_lengths = audio_output_lens.tolist()
        elif feature_attention_mask is not None:
            assert isinstance(feature_attention_mask, torch.Tensor)
            _, audio_output_lens = _get_feat_extract_output_lengths(
                feature_attention_mask.sum(-1)
            )
            audio_output_lengths = audio_output_lens.tolist()

        # number of audios read from video.
        audio_in_video_item_idx = 0

        def get_replacement_qwen2_audio(item_idx: int):
            item_idx += audio_in_video_item_idx

            num_features = audio_output_lengths[item_idx]
            if num_features == 0:
                audios = mm_items.get_items("audio", AudioProcessorItems)
                audio = audios.get(item_idx)
                assert audio is not None
                raise ValueError(
                    f"The audio {audio} (len={len(audio)}) is too short "
                    "to be represented inside the model"
                )

            return [audio_token_id] * num_features

        def get_replacement_qwen2_vision(item_idx: int, modality: str):
            grid_thw = out_mm_data[f"{modality}_grid_thw"][item_idx]
            assert isinstance(grid_thw, torch.Tensor)
            merge_length = image_processor.merge_size**2

            token_id = image_token_id if modality == "image" else video_token_id
            return [token_id] * (int(grid_thw.prod()) // merge_length)

        use_audio_in_video = hf_processor_mm_kwargs.get("use_audio_in_video", False)
        thinker_config = self.info.get_hf_config()

        def get_replacement_qwen2_use_audio_in_video(item_idx: int):
            nonlocal audio_in_video_item_idx

            audio_num_features = audio_output_lengths[audio_in_video_item_idx]
            video_grid_thw = out_mm_data["video_grid_thw"][item_idx]

            audio_in_video_item_idx += 1

            second_per_grid_ts = hf_processor_mm_kwargs.get("second_per_grid_ts", None)
            processed_second_per_grid_ts = out_mm_data.get("second_per_grid_ts")
            if isinstance(processed_second_per_grid_ts, torch.Tensor):
                video_second_per_grid_t = processed_second_per_grid_ts[item_idx].item()
            elif second_per_grid_ts:
                video_second_per_grid_t = second_per_grid_ts[item_idx]
            else:
                video_second_per_grid_t = 1.0

            updates = self.omni_get_updates_use_audio_in_video(
                thinker_config=thinker_config,
                audio_len=audio_num_features,
                video_grid_thw=video_grid_thw,
                video_second_per_grid_t=video_second_per_grid_t,
            )

            # Only video tokens should receive video embeddings
            return PromptUpdateDetails.select_token_id(
                seq=updates,
                embed_token_id=video_token_id,
            )

        video_replacement_fn = (
            get_replacement_qwen2_use_audio_in_video
            if use_audio_in_video
            else partial(get_replacement_qwen2_vision, modality="video")
        )

        return [
            PromptReplacement(
                modality="audio",
                target=[audio_token_id],
                replacement=get_replacement_qwen2_audio,
            ),
            PromptReplacement(
                modality="image",
                target=[image_token_id],
                replacement=partial(get_replacement_qwen2_vision, modality="image"),
            ),
            PromptReplacement(
                modality="video",
                target=[video_token_id],
                replacement=video_replacement_fn,
            ),
        ]

    def _postprocess_hf_mm_data(
        self,
        mm_data: Mapping[str, object],
        hf_processor_mm_kwargs: Mapping[str, object],
        processed_data: BatchFeature,
    ) -> BatchFeature:
        input_features = processed_data.pop("input_features", None)
        feature_attention_mask = processed_data.get("feature_attention_mask", None)
        if "input_audio_features" not in processed_data and input_features is not None:
            if feature_attention_mask is not None:
                input_features = input_features.permute(0, 2, 1)[
                    feature_attention_mask.bool()
                ].permute(1, 0)
            processed_data["input_audio_features"] = input_features
        if (
            "audio_feature_lengths" not in processed_data
            and feature_attention_mask is not None
        ):
            processed_data["audio_feature_lengths"] = feature_attention_mask.sum(-1)

        video_second_per_grid = processed_data.get("video_second_per_grid", None)
        if video_second_per_grid is not None:
            processed_data["second_per_grid_ts"] = video_second_per_grid

        use_audio_in_video = hf_processor_mm_kwargs.get("use_audio_in_video", False)
        processed_data["use_audio_in_video"] = torch.tensor(use_audio_in_video)
        processed_data.pop("input_ids", None)

        return processed_data


class Qwen2_5OmniConditionalGenerationMixin:
    audio_tower: nn.Module
    visual: nn.Module
    vllm_config: VllmConfig

    def _parse_and_validate_audio_input(
        self, **kwargs: object
    ) -> Qwen2_5OmniAudioFeatureInputs | None:
        input_audio_features = kwargs.pop("input_audio_features", None)
        audio_feature_lengths = kwargs.pop("audio_feature_lengths", None)
        feature_attention_mask = kwargs.pop("feature_attention_mask", None)
        if input_audio_features is None:
            return None

        # inputs features from rust frontend is batched and padded
        # with shape [batch_size, n_mels, padded_seq_len], different
        # from python's shape [n_mels, batch_size * seq_len].
        # Requests with different padded lengths are batched as a
        # list of [n_mels, padded_seq_len] tensors.
        if isinstance(input_audio_features, (list, tuple)) or (
            isinstance(input_audio_features, torch.Tensor)
            and input_audio_features.dim() == 3
        ):
            input_audio_features = unpad_and_flat_audio_features(
                input_audio_features, audio_feature_lengths
            )

        return Qwen2_5OmniAudioFeatureInputs(
            type="audio_features",
            input_features=input_audio_features,
            audio_feature_lengths=audio_feature_lengths,
            feature_attention_mask=feature_attention_mask,
        )

    def _parse_and_validate_image_input(
        self,
        **kwargs: object,
    ) -> Qwen2_5_VLImageInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        image_embeds = kwargs.pop("image_embeds", None)
        image_grid_thw = kwargs.pop("image_grid_thw", None)

        if pixel_values is None and image_embeds is None:
            return None

        if pixel_values is not None:
            return Qwen2_5_VLImagePixelInputs(
                type="pixel_values",
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )

        else:
            return Qwen2_5_VLImageEmbeddingInputs(
                type="image_embeds",
                image_embeds=image_embeds,
                image_grid_thw=image_grid_thw,
            )

    def _parse_and_validate_video_input(
        self,
        **kwargs: object,
    ) -> Qwen2_5_VLVideoInputs | None:
        pixel_values_videos = kwargs.pop("pixel_values_videos", None)
        video_embeds = kwargs.pop("video_embeds", None)
        video_grid_thw = kwargs.pop("video_grid_thw", None)

        if pixel_values_videos is None and video_embeds is None:
            return None

        if pixel_values_videos is not None:
            return Qwen2_5_VLVideoPixelInputs(
                type="pixel_values_videos",
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
            )

        else:
            if not isinstance(video_embeds, torch.Tensor):
                raise ValueError(
                    "Incorrect type of video embeddings. "
                    f"Got type: {type(video_embeds)}"
                )
            return Qwen2_5_VLVideoEmbeddingInputs(
                type="video_embeds",
                video_embeds=video_embeds,
                video_grid_thw=video_grid_thw,
            )

    def _process_audio_input(
        self,
        audio_input: Qwen2_5OmniAudioFeatureInputs,
    ) -> tuple[torch.Tensor, ...]:
        # keep_on_cpu, so the lengths below are host values.
        audio_feature_lengths = audio_input["audio_feature_lengths"]
        _, audio_output_lengths = _get_feat_extract_output_lengths(
            audio_feature_lengths
        )
        audio_features = self.audio_tower(
            audio_input["input_features"].to(self.audio_tower.dtype),
            feature_lens=audio_feature_lengths,
        )
        return audio_features.split(audio_output_lengths.tolist())

    def _process_image_input(
        self, image_input: Qwen2_5_VLImageInputs
    ) -> tuple[torch.Tensor, ...]:
        grid_thw = image_input["image_grid_thw"]
        assert grid_thw.ndim == 2

        if image_input["type"] == "image_embeds":
            image_embeds = image_input["image_embeds"].type(self.visual.dtype)
        else:
            pixel_values = image_input["pixel_values"]
            with set_forward_context(None, self.vllm_config):
                image_embeds = self.visual(pixel_values, grid_thw=grid_thw)
        # Split concatenated embeddings for each image item.
        merge_size = self.visual.spatial_merge_size
        sizes = grid_thw.prod(-1) // merge_size // merge_size

        return image_embeds.split(sizes.tolist())

    def _process_video_input(
        self,
        video_input: Qwen2_5_VLVideoInputs,
    ) -> tuple[torch.Tensor, ...]:
        grid_thw = video_input["video_grid_thw"]
        assert grid_thw.ndim == 2

        if video_input["type"] == "video_embeds":
            video_embeds = video_input["video_embeds"].type(self.visual.dtype)
        else:
            pixel_values_videos = video_input["pixel_values_videos"]
            with set_forward_context(None, self.vllm_config):
                video_embeds = self.visual(pixel_values_videos, grid_thw=grid_thw)
        # Split concatenated embeddings for each video item.
        merge_size = self.visual.spatial_merge_size
        sizes = grid_thw.prod(-1) // merge_size // merge_size

        return video_embeds.split(sizes.tolist())


@MULTIMODAL_REGISTRY.register_processor(
    Qwen2_5OmniThinkerMultiModalProcessor,
    info=Qwen2_5OmniThinkerProcessingInfo,
    dummy_inputs=Qwen2_5OmniThinkerDummyInputsBuilder,
)
class Qwen2_5OmniThinkerForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsPP,
    SupportsLoRA,
    SupportsMRoPE,
    Qwen2_5OmniConditionalGenerationMixin,
):
    supports_mm_device_do_normalize = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "thinker.lm_head.": "language_model.lm_head.",
            "thinker.model.": "language_model.model.",
            "thinker.": "",
            "talker.": None,
            "token2wav.": None,
        }
    )
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "attn.qkv": [
            "attn.q",
            "attn.k",
            "attn.v",
        ],
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return "<|vision_start|><|IMAGE|><|vision_end|>"
        if modality.startswith("video"):
            return "<|vision_start|><|VIDEO|><|vision_end|>"
        if modality.startswith("audio"):
            return f"Audio {i}: <|audio_bos|><|AUDIO|><|audio_eos|>"

        raise ValueError("Only image, video or audio modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.vllm_config = vllm_config
        thinker_config: Qwen2_5OmniThinkerConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        self.config = thinker_config
        self.multimodal_config = multimodal_config
        self.quant_config = quant_config

        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_tower = Qwen2_5OmniAudioEncoder(
                thinker_config.audio_config,
                prefix=maybe_prefix(prefix, "audio_tower"),
            )

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen2_5_VisionTransformer(
                vision_config=thinker_config.vision_config,
                norm_eps=getattr(thinker_config.text_config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                input_norm=build_mm_input_norm(vllm_config.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
                hf_config=thinker_config.text_config,
                architectures=["Qwen2ForCausalLM"],
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def _parse_and_validate_multimodal_inputs(self, **kwargs: object) -> dict:
        mm_input_by_modality: dict[
            str,
            Qwen2_5_VLImageInputs
            | Qwen2_5_VLVideoInputs
            | Qwen2_5OmniAudioFeatureInputs
            | None,
        ] = {}

        # Preserve the order of modalities if there are multiple of them
        # from the order of kwargs.
        for input_key in kwargs:
            if (
                input_key in ("pixel_values", "image_embeds")
                and "image" not in mm_input_by_modality
            ):
                mm_input_by_modality["image"] = self._parse_and_validate_image_input(
                    **kwargs
                )
            if (
                input_key in ("pixel_values_videos", "video_embeds")
                and "video" not in mm_input_by_modality
            ):
                mm_input_by_modality["video"] = self._parse_and_validate_video_input(
                    **kwargs
                )
            if (
                input_key in ("input_audio_features")
                and "audio" not in mm_input_by_modality
            ):
                mm_input_by_modality["audio"] = self._parse_and_validate_audio_input(
                    **kwargs
                )
        return mm_input_by_modality

    def _get_audio_for_video_mapping(
        self, mm_features: list[MultiModalFeatureSpec]
    ) -> tuple[dict[int, int], set[int]]:
        """Map video offset -> paired audio_feature_length for use_audio_in_video.

        When use_audio_in_video=True, audio is interleaved within video chunks.
        The pairing is based on feature order in mm_features.

        Returns:
            Tuple of (video_offset -> audio_feature_length mapping,
                      set of paired audio offsets to skip)

        """
        videos_with_audio = [
            f
            for f in mm_features
            if f.modality == "video"
            and f.data is not None
            and f.data.get("use_audio_in_video")
            and _get_feature_tensor(f, "use_audio_in_video").item()
        ]
        audios = [f for f in mm_features if f.modality == "audio"]

        # Pair videos with audio features (assumes matching order)
        mapping: dict[int, int] = {}
        paired_audio_offsets: set[int] = set()
        for i, video_f in enumerate(videos_with_audio):
            if i < len(audios):
                audio_len = int(
                    _get_feature_tensor(audios[i], "audio_feature_lengths").item()
                )
                mapping[video_f.mm_position.offset] = audio_len
                paired_audio_offsets.add(audios[i].mm_position.offset)
        return mapping, paired_audio_offsets

    def _compute_audio_token_count(self, audio_feature_length: int) -> int:
        """Compute audio tokens from feature length."""
        return ((audio_feature_length - 1) // 2 + 1 - 2) // 2 + 1

    def iter_mm_features(
        self, mm_features: list[MultiModalFeatureSpec]
    ) -> Iterator[tuple[int, str, dict[str, Any]]]:
        """Iterate over multimodal features sorted by position offset.

        Yields: (offset, modality, feature_data) where feature_data contains:
        - image: {"grid_t", "grid_h", "grid_w", "t_factor"}
        - video: {"grid_t", "grid_h", "grid_w", "t_factor",
                  "use_audio_in_video", "audio_feature_length"}
        - audio: {"audio_feature_length"}
        """
        thinker_config = self.config
        spatial_merge_size = thinker_config.vision_config.spatial_merge_size
        tokens_per_second = getattr(
            thinker_config.vision_config, "tokens_per_second", 25
        )

        # Sort features by offset first, then pair audio with video
        sorted_features = sorted(mm_features, key=lambda f: f.mm_position.offset)
        audio_for_video, paired_audio_offsets = self._get_audio_for_video_mapping(
            sorted_features
        )

        for mm_feature in sorted_features:
            offset = mm_feature.mm_position.offset
            modality = mm_feature.modality
            assert mm_feature.data is not None

            if modality == "image":
                t, h, w = _get_feature_tensor(mm_feature, "image_grid_thw").tolist()
                yield (
                    offset,
                    "image",
                    {
                        "grid_t": t,
                        "grid_h": h // spatial_merge_size,
                        "grid_w": w // spatial_merge_size,
                        "t_factor": 1.0 * tokens_per_second,
                    },
                )
            elif modality == "video":
                t, h, w = _get_feature_tensor(mm_feature, "video_grid_thw").tolist()
                second_per_grid_ts = 1.0
                if mm_feature.data.get("second_per_grid_ts"):
                    second_per_grid_ts = _get_feature_tensor(
                        mm_feature, "second_per_grid_ts"
                    ).item()
                use_audio_in_video = False
                if mm_feature.data.get("use_audio_in_video"):
                    use_audio_in_video = bool(
                        _get_feature_tensor(mm_feature, "use_audio_in_video").item()
                    )

                yield (
                    offset,
                    "video",
                    {
                        "grid_t": t,
                        "grid_h": h // spatial_merge_size,
                        "grid_w": w // spatial_merge_size,
                        "t_factor": second_per_grid_ts * tokens_per_second,
                        "use_audio_in_video": use_audio_in_video,
                        "audio_feature_length": audio_for_video.get(offset),
                    },
                )
            elif modality == "audio":
                # Skip audio that's paired with video (handled in video case)
                if offset not in paired_audio_offsets:
                    audio_len = _get_feature_tensor(
                        mm_feature, "audio_feature_lengths"
                    ).item()
                    yield offset, "audio", {"audio_feature_length": audio_len}

    def _compute_interleaved_positions(
        self, start_idx: int, data: dict[str, Any]
    ) -> tuple[np.ndarray, int]:
        """Compute positions for interleaved video+audio chunks.

        Returns: (position_ids, total_token_count)
        """
        grid_t = data["grid_t"]
        grid_h = data["grid_h"]
        grid_w = data["grid_w"]
        t_factor = data["t_factor"]
        audio_len = data["audio_feature_length"]

        thinker_config = self.config
        tokens_per_second = getattr(
            thinker_config.vision_config, "tokens_per_second", 25
        )
        seconds_per_chunk = thinker_config.seconds_per_chunk
        t_ntoken_per_chunk = int(tokens_per_second * seconds_per_chunk)

        # Temporal indices with scaling
        t_index = (np.arange(grid_t) * t_factor).astype(np.int64)

        # Split temporal indices into chunks
        t_index_split_chunk: list[list[int]] = [
            [] for _ in range((int(t_index.max()) // t_ntoken_per_chunk) + 1)
        ]
        for t_val in t_index:
            idx = int(t_val) // t_ntoken_per_chunk
            t_index_split_chunk[idx].append(int(t_val))

        pure_audio_len = self._compute_audio_token_count(audio_len)
        added_audio_len = 0
        pos_ids_list: list[np.ndarray] = []
        audio_start_idx = start_idx

        for t_chunk in t_index_split_chunk:
            if not t_chunk:
                continue

            chunk_t = len(t_chunk)

            # Build vision positions for this chunk
            h_indices = np.tile(
                np.arange(grid_h).reshape(1, -1, 1), (chunk_t, 1, grid_w)
            ).flatten()
            w_indices = np.tile(
                np.arange(grid_w).reshape(1, 1, -1), (chunk_t, grid_h, 1)
            ).flatten()
            t_indices = np.repeat(np.array(t_chunk), grid_h * grid_w)

            vision_pos = np.stack([t_indices, h_indices, w_indices]) + start_idx
            pos_ids_list.append(vision_pos)

            # Audio tokens for this chunk
            audio_chunk_size = min(t_ntoken_per_chunk, pure_audio_len - added_audio_len)
            if audio_chunk_size > 0:
                audio_pos = (
                    np.broadcast_to(np.arange(audio_chunk_size), (3, audio_chunk_size))
                    + audio_start_idx
                )
                pos_ids_list.append(audio_pos)
                audio_start_idx = audio_start_idx + audio_chunk_size
                added_audio_len += audio_chunk_size

        # Handle remaining audio that doesn't fit in chunks
        if added_audio_len < pure_audio_len:
            remaining = pure_audio_len - added_audio_len
            remaining_audio_pos = (
                np.broadcast_to(np.arange(remaining), (3, remaining)) + audio_start_idx
            )
            pos_ids_list.append(remaining_audio_pos)

        # Calculate total token count
        vision_tokens = grid_t * grid_h * grid_w
        total_tokens = vision_tokens + pure_audio_len

        return np.concatenate(pos_ids_list, axis=1), total_tokens

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        """Compute M-RoPE input positions using mm_features directly.

        Example for use_audio_in_video case:
            (V_i are vision position ids, A_i are audio position ids)

            |V_1 ...    V_n|A_1 ...   A_n|V_n+1 ... V_2n|A_n+1 ... A_2n|...
            |vision chunk 1|audio chunk 1|vision chunk 2|audio chunk 2 |...
        """
        llm_pos_ids_list: list[np.ndarray] = []
        st = 0

        for offset, modality, data in self.iter_mm_features(mm_features):
            # Add text segment before this feature
            text_len = offset - st
            st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
            if text_len > 0:
                llm_pos_ids_list.append(
                    np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx
                )
                st_idx += text_len

            if modality == "audio":
                # Standalone audio positions
                audio_tokens = self._compute_audio_token_count(
                    data["audio_feature_length"]
                )
                llm_pos_ids_list.append(
                    np.broadcast_to(np.arange(audio_tokens), (3, audio_tokens)) + st_idx
                )
                st = offset + audio_tokens

            elif modality == "image":
                # Image uses np.indices like Qwen2-VL
                grid_t = data["grid_t"]
                grid_h = data["grid_h"]
                grid_w = data["grid_w"]
                t_factor = data["t_factor"]

                grid_indices = np.indices((grid_t, grid_h, grid_w))
                if t_factor != 1.0:
                    grid_indices[0] = (grid_indices[0] * t_factor).astype(np.int64)
                llm_pos_ids_list.append(grid_indices.reshape(3, -1) + st_idx)
                st = offset + grid_t * grid_h * grid_w

            elif modality == "video":
                grid_t = data["grid_t"]
                grid_h = data["grid_h"]
                grid_w = data["grid_w"]
                t_factor = data["t_factor"]

                if not data["use_audio_in_video"]:
                    # Simple video (same as Qwen2-VL)
                    grid_indices = np.indices((grid_t, grid_h, grid_w))
                    if t_factor != 1.0:
                        grid_indices[0] = (grid_indices[0] * t_factor).astype(np.int64)
                    llm_pos_ids_list.append(grid_indices.reshape(3, -1) + st_idx)
                    st = offset + grid_t * grid_h * grid_w
                else:
                    # Interleaved video+audio
                    pos_ids, token_count = self._compute_interleaved_positions(
                        st_idx, data
                    )
                    llm_pos_ids_list.append(pos_ids)
                    st = offset + token_count

        # Add trailing text
        if st < len(input_tokens):
            st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
            text_len = len(input_tokens) - st
            llm_pos_ids_list.append(
                np.broadcast_to(np.arange(text_len), (3, text_len)) + st_idx
            )

        llm_positions = np.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)
        mrope_position_delta = int(llm_positions.max()) + 1 - len(input_tokens)

        return torch.from_numpy(llm_positions), mrope_position_delta

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        mm_input_by_modality = self._parse_and_validate_multimodal_inputs(**kwargs)
        if not mm_input_by_modality:
            return []

        # The result multimodal_embeddings is tuple of tensors, with each
        # tensor corresponding to a multimodal data item (image or video).
        multimodal_embeddings: tuple[torch.Tensor, ...] = ()

        # NOTE: It is important to iterate over the keys in this dictionary
        # to preserve the order of the modalities.
        for modality in mm_input_by_modality:
            multimodal_input = mm_input_by_modality[modality]
            if modality == "image":
                image_embeddings = self._process_image_input(multimodal_input)
                multimodal_embeddings += tuple(image_embeddings)
            if modality == "video":
                video_embeddings = self._process_video_input(multimodal_input)
                multimodal_embeddings += tuple(video_embeddings)
            if modality == "audio":
                audio_embeddings = self._process_audio_input(multimodal_input)
                multimodal_embeddings += tuple(audio_embeddings)
        return multimodal_embeddings

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if multimodal_embeddings is None or is_multimodal is None:
            return super().embed_input_ids(input_ids)

        if len(multimodal_embeddings) == 0:
            return super().embed_input_ids(
                input_ids,
                multimodal_embeddings=multimodal_embeddings,
                is_multimodal=is_multimodal,
            )

        # Check for audio-in-video: interleaved video and audio tokens
        # in the multimodal region. Only use the interleaved path when
        # needed; otherwise fall back to the default parent implementation.
        video_token_id = self.config.video_token_index
        audio_token_id = self.config.audio_token_index

        if not may_interleave_audio_video(multimodal_embeddings):
            return super().embed_input_ids(
                input_ids,
                multimodal_embeddings=multimodal_embeddings,
                is_multimodal=is_multimodal,
            )

        masks = get_omni_modality_masks(
            input_ids,
            multimodal_embeddings,
            is_multimodal,
            {"video": video_token_id, "audio": audio_token_id},
        )
        is_video, is_audio = masks["video"], masks["audio"]
        num_video = is_video.sum().item()
        num_audio = is_audio.sum().item()

        if check_interleaved_audio_video(is_video, is_audio, num_video, num_audio):
            inputs_embeds = self._embed_text_input_ids(
                input_ids,
                self.get_language_model().embed_input_ids,
                is_multimodal=is_multimodal,
            )
            return merge_interleaved_embeddings(
                inputs_embeds,
                multimodal_embeddings,
                is_video,
                is_audio,
                is_multimodal,
            )

        # Default: standard merge (no interleaving), same as parent class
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
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None

        hidden_states = self.language_model.model(
            input_ids, positions, intermediate_tensors, inputs_embeds=inputs_embeds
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
        """Get the module prefix in multimodal models"""
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="merger.",
            tower_model=["visual.", "audio_tower."],
        )
