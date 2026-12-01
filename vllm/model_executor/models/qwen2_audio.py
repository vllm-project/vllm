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
"""Inference-only Qwen2-Audio model compatible with HuggingFace weights."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal, TypeAlias

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BatchFeature
from transformers.activations import ACT2FN
from transformers.models.qwen2_audio import (
    Qwen2AudioConfig,
    Qwen2AudioProcessor,
)
from transformers.models.whisper import WhisperFeatureExtractor

from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.inputs import ModalityData, MultiModalDataDict
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    AudioItem,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import (
    AudioProcessorItems,
    DictEmbeddingItems,
    ModalityDataItems,
    MultiModalDataItems,
    MultiModalDataParser,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
)
from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.multimodal.processing.processor import HFMultiModalInputs
from vllm.sequence import IntermediateTensors
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.tensor_schema import TensorSchema, TensorShape

from .interfaces import MultiModalEmbeddings, SupportsMultiModal, SupportsPP
from .utils import AutoWeightsLoader, init_vllm_registered_model, maybe_prefix


# # === Audio Inputs === #
class Qwen2AudioFeatureInputs(TensorSchema):
    """Dimensions:
    - na: Number of audios
    - nmb: Number of mel bins
    """

    type: Literal["audio_features"]
    input_features: Annotated[
        torch.Tensor | list[torch.Tensor],
        TensorShape("na", "nmb", 3000),
    ]

    feature_attention_mask: Annotated[
        torch.Tensor,
        TensorShape("na", 3000),
    ]


class Qwen2AudioEmbeddingInputs(TensorSchema):
    """Dimensions:
    - bn: Batch size
    - naf: Number of audio features
    - hs: Hidden size (must match the hidden size of language model
      backbone)
    """

    type: Literal["audio_embeds"] = "audio_embeds"

    audio_embeds: Annotated[
        list[torch.Tensor],
        TensorShape("bn", "naf", "hs", dynamic_dims={"naf"}),
    ]


Qwen2AudioInputs: TypeAlias = Qwen2AudioFeatureInputs | Qwen2AudioEmbeddingInputs


# === Packed varlen helpers === #
# The encoder runs over exactly the audio the batch contains: valid frames are
# packed into one sequence, attention is bounded per item by `cu_seqlens`, and
# the convs see zero gaps instead of padding. These helpers are local to this
# model; extract them when another audio encoder needs the same path.


def _as_lengths(
    lengths: Sequence[int] | torch.Tensor, device: torch.device
) -> torch.Tensor:
    if isinstance(lengths, torch.Tensor):
        return lengths.to(device=device, dtype=torch.long)
    return torch.tensor(list(lengths), dtype=torch.long, device=device)


def _valid_rows(
    lengths: Sequence[int] | torch.Tensor,
    time_extent: int,
    device: torch.device,
) -> torch.Tensor:
    """Flat row indices of the valid prefix of a ``[items, time_extent]`` layout."""
    lengths = _as_lengths(lengths, device)
    mask = torch.arange(time_extent, device=device).unsqueeze(0) < lengths.unsqueeze(1)
    return mask.flatten().nonzero().squeeze(1)


def lengths_to_cu_seqlens(
    lengths: Sequence[int] | torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Return the int32 cumulative offsets of ``lengths``."""
    lengths = _as_lengths(lengths, device).to(torch.int32)
    # `cumsum` of an integer tensor returns int64, so cast the concatenation.
    return torch.cat([lengths.new_zeros(1), lengths.cumsum(0)]).to(torch.int32)


def packed_position_ids(
    lengths: Sequence[int] | torch.Tensor,
    time_extent: int,
    device: torch.device,
) -> torch.Tensor:
    """Position of every valid token, restarted at 0 for each item."""
    lengths = _as_lengths(lengths, device)
    positions = torch.arange(time_extent, device=device).unsqueeze(0)
    return positions.expand(lengths.numel(), -1).flatten()[
        _valid_rows(lengths, time_extent, device)
    ]


def pack_conv_frames(
    input_features: torch.Tensor,
    lengths: Sequence[int] | torch.Tensor,
    *,
    stride: int,
    halo: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Pack a padded batch for a strided conv front end.

    Items are concatenated with zero gaps. Each gap is at least ``halo + 1``
    frames and is widened until the next item starts on a multiple of
    ``stride``, so the strided conv grid keeps one phase per item. The frame
    right after an item is kept (the strided conv reads one position past the
    item, exactly as it does in the padded batch); every other gap frame is
    zeroed. The gaps then reproduce the per-item zero padding of the padded
    batch.

    Assumes a front end of ``kernel_size=3, padding=1`` convs whose last conv
    has ``stride``. The caller runs the first conv over the packed frames,
    multiplies its output by ``frame_mask``, then runs the strided conv.

    Returns:
        frames: ``[num_mel_bins, total_frames]`` packed frames.
        frame_mask: ``[total_frames]`` 1 for frames the first conv must keep.
        keep: indices into the strided conv output holding the valid tokens.
        token_lengths: per-item valid token count after the strided conv.
    """
    if isinstance(lengths, torch.Tensor):
        lengths = lengths.tolist()
    lengths = [int(length) for length in lengths]

    min_gap = halo + 1
    starts: list[int] = []
    cursor = 0
    for length in lengths:
        starts.append(cursor)
        cursor += length
        gap = (-cursor) % stride
        while gap < min_gap:
            gap += stride
        cursor += gap

    frames = input_features.new_zeros((input_features.size(1), cursor))
    frame_mask = torch.zeros(
        cursor, dtype=input_features.dtype, device=input_features.device
    )
    keep: list[int] = []
    token_lengths: list[int] = []
    for index, (start, length) in enumerate(zip(starts, lengths)):
        if length > 0:
            frames[:, start : start + length] = input_features[index, :, :length]
            frame_mask[start : start + length + 1] = 1.0
        tokens = (length - 1) // stride + 1 if length > 0 else 0
        token_lengths.append(tokens)
        keep.extend(range(start // stride, start // stride + tokens))

    keep_index = torch.tensor(keep, dtype=torch.long, device=input_features.device)
    return frames, frame_mask, keep_index, token_lengths


def unpack_hidden_states(
    packed: torch.Tensor,
    lengths: Sequence[int] | torch.Tensor,
    time_extent: int,
) -> torch.Tensor:
    """Scatter ``[sum(lengths), hidden]`` back to a zero-padded ``[items, time]``."""
    lengths = _as_lengths(lengths, packed.device)
    index = _valid_rows(lengths, time_extent, packed.device)
    num_items = lengths.numel()
    flat = packed.new_zeros((num_items * time_extent, packed.size(-1)))
    flat.index_copy_(0, index, packed)
    return flat.view(num_items, time_extent, packed.size(-1))


# === Audio Encoder === #


class Qwen2AudioAttention(nn.Module):
    """Self-attention over packed tokens; weights match the checkpoint layout."""

    def __init__(self, config: Qwen2AudioConfig) -> None:
        super().__init__()
        embed_dim = config.d_model
        self.num_heads = config.encoder_attention_heads
        self.head_dim = embed_dim // self.num_heads
        self.scaling = self.head_dim**-0.5
        if self.head_dim * self.num_heads != embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads "
                f"(got embed_dim={embed_dim}, num_heads={self.num_heads})"
            )
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn = MMEncoderAttention(
            num_heads=self.num_heads,
            head_size=self.head_dim,
            # The query is pre-scaled below, like the reference encoder.
            scale=1.0,
        )

    def forward(
        self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor
    ) -> torch.Tensor:
        query = self.q_proj(hidden_states) * self.scaling
        key = self.k_proj(hidden_states)
        value = self.v_proj(hidden_states)
        num_tokens = hidden_states.size(0)
        max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
        attn_output = self.attn(
            query.reshape(1, num_tokens, -1),
            key.reshape(1, num_tokens, -1),
            value.reshape(1, num_tokens, -1),
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        return self.out_proj(attn_output.reshape(num_tokens, -1))


class Qwen2AudioEncoderLayer(nn.Module):
    def __init__(self, config: Qwen2AudioConfig) -> None:
        super().__init__()
        embed_dim = config.d_model
        self.self_attn = Qwen2AudioAttention(config)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.activation_fn = ACT2FN[config.activation_function]
        self.fc1 = nn.Linear(embed_dim, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(
        self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = residual + self.self_attn(hidden_states, cu_seqlens)

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.activation_fn(self.fc1(hidden_states))
        hidden_states = residual + self.fc2(hidden_states)

        if hidden_states.dtype == torch.float16:
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(
                hidden_states, min=-clamp_value, max=clamp_value
            )
        return hidden_states


class Qwen2AudioEncoder(nn.Module):
    """Qwen2-Audio audio tower that runs the batch as one packed sequence.

    The checkpoint layout matches `transformers`' `Qwen2AudioEncoder`; only the
    forward differs: valid frames are packed into a single sequence and
    attention is bounded per item by `cu_seqlens`, so padded frames are never
    computed past the longest valid clip.
    """

    def __init__(self, config: Qwen2AudioConfig) -> None:
        super().__init__()
        self.embed_dim = config.d_model
        self.max_source_positions = config.max_source_positions
        self.conv1 = nn.Conv1d(
            config.num_mel_bins, self.embed_dim, kernel_size=3, padding=1
        )
        self.conv2 = nn.Conv1d(
            self.embed_dim, self.embed_dim, kernel_size=3, stride=2, padding=1
        )
        self.embed_positions = nn.Embedding(self.max_source_positions, self.embed_dim)
        self.layers = nn.ModuleList(
            Qwen2AudioEncoderLayer(config) for _ in range(config.encoder_layers)
        )
        self.avg_pooler = nn.AvgPool1d(2, stride=2)
        self.layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self, input_features: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        lengths = torch.as_tensor(
            lengths, dtype=torch.long, device=input_features.device
        )
        input_features = input_features.to(self.conv1.weight.dtype)
        with gpu_sync_allowed():
            length_list = lengths.tolist()
        if not length_list or max(length_list) <= 0:
            return input_features.new_empty((0, self.embed_dim))

        # Pack the valid mel frames with zero gaps so the convolutions run once
        # over exactly the audio the batch contains. The gaps recreate the
        # per-item zero padding the reference conv sees; zeroing the first conv
        # output on them makes the strided conv exact at every boundary.
        frames, frame_mask, keep, token_lengths = pack_conv_frames(
            input_features,
            length_list,
            stride=self.conv2.stride[0],
            halo=1,
        )
        hidden_states = F.gelu(self.conv1(frames.unsqueeze(0)))
        hidden_states = hidden_states * frame_mask
        hidden_states = F.gelu(self.conv2(hidden_states))[0].transpose(0, 1)
        packed = hidden_states.index_select(0, keep)

        feat_lengths = torch.tensor(
            token_lengths, dtype=torch.long, device=input_features.device
        )
        time_extent = max(token_lengths)
        if time_extent > self.max_source_positions:
            raise ValueError(
                f"Qwen2-Audio expects at most {self.max_source_positions * 2} "
                f"mel frames, got {max(length_list) * 2}"
            )
        cu_seqlens = lengths_to_cu_seqlens(feat_lengths, input_features.device)
        position_ids = packed_position_ids(
            feat_lengths, time_extent, input_features.device
        )
        packed = packed + self.embed_positions(position_ids)
        for layer in self.layers:
            packed = layer(packed, cu_seqlens)

        # Pool each item over its own valid tokens; padding never reaches them.
        hidden_states = unpack_hidden_states(packed, feat_lengths, time_extent)
        output_lengths = feat_lengths // 2
        hidden_states = self.avg_pooler(hidden_states.transpose(1, 2)).transpose(1, 2)
        valid = (
            torch.arange(hidden_states.size(1), device=hidden_states.device).unsqueeze(
                0
            )
            < output_lengths.unsqueeze(1)
        )
        return self.layer_norm(hidden_states[valid])


class Qwen2AudioMultiModalProjector(nn.Module):
    def __init__(self, audio_hidden_size: int, text_hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(audio_hidden_size, text_hidden_size, bias=True)

    def forward(self, audio_features):
        hidden_states = self.linear(audio_features)
        return hidden_states


# From Qwen2AudioEncoder._get_feat_extract_output_lengths
def _get_feat_extract_output_lengths(input_lengths: torch.Tensor):
    feat_lengths = (input_lengths - 1) // 2 + 1
    output_lengths = (feat_lengths - 2) // 2 + 1
    return feat_lengths, output_lengths


def _qwen2audio_field_config(hf_inputs: Mapping[str, torch.Tensor]):
    return dict(
        audio_embeds=MultiModalFieldConfig.batched("audio"),
        audio_num_tokens=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        input_features=MultiModalFieldConfig.batched("audio"),
        feature_attention_mask=MultiModalFieldConfig.batched("audio"),
    )


class Qwen2AudioMultiModalDataParser(MultiModalDataParser):
    embedding_fields = {
        "audio": {"audio_embeds": "values", "audio_num_tokens": "metadata"},
    }

    def _parse_audio_data(
        self,
        data: dict[str, torch.Tensor] | ModalityData[AudioItem],
    ) -> ModalityDataItems[Any, Any] | None:
        if isinstance(data, dict) and "audio_num_tokens" not in data:
            return DictEmbeddingItems(
                data,
                modality="audio",
                required_fields={"audio_embeds"},
                fields_factory=_qwen2audio_field_config,
            )

        return super()._parse_audio_data(data)


class Qwen2AudioProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config(Qwen2AudioConfig)

    def get_hf_processor(self, **kwargs: object) -> Qwen2AudioProcessor:
        return self.ctx.get_hf_processor(Qwen2AudioProcessor, **kwargs)

    def get_feature_extractor(self, **kwargs: object) -> WhisperFeatureExtractor:
        hf_processor = self.get_hf_processor(**kwargs)
        feature_extractor = hf_processor.feature_extractor  # type: ignore
        assert isinstance(feature_extractor, WhisperFeatureExtractor)
        return feature_extractor

    def get_data_parser(self):
        feature_extractor = self.get_feature_extractor()

        return Qwen2AudioMultiModalDataParser(
            target_sr=feature_extractor.sampling_rate,
            target_channels=self.get_target_channels(),
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def get_target_channels(self) -> int:
        """Return target audio channels for Qwen2 Audio models (mono)."""
        return 1

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": None}

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int] | None = None,
    ) -> Mapping[str, int]:
        mm_counts = mm_counts or {}
        if mm_counts.get("audio", 0) <= 0:
            return {}

        feature_extractor = self.get_feature_extractor()
        chunk_length = min(feature_extractor.chunk_length, 30)
        audio_len = int(chunk_length * feature_extractor.sampling_rate)
        hop_length = feature_extractor.hop_length
        max_mel_seq_len = audio_len // hop_length

        input_lengths = torch.tensor([max_mel_seq_len], dtype=torch.long)
        _, output_lengths = _get_feat_extract_output_lengths(input_lengths)

        return {"audio": int(output_lengths.item())}


class Qwen2AudioDummyInputsBuilder(BaseDummyInputsBuilder[Qwen2AudioProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_audios = mm_counts.get("audio", 0)

        hf_processor = self.info.get_hf_processor()
        audio_token = hf_processor.audio_token
        audio_bos_token = hf_processor.audio_bos_token
        audio_eos_token = hf_processor.audio_eos_token

        return (audio_bos_token + audio_token + audio_eos_token) * num_audios

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        feature_extractor = self.info.get_feature_extractor()

        sampling_rate = feature_extractor.sampling_rate
        audio_len = feature_extractor.chunk_length * sampling_rate

        return {
            "audio": self._get_dummy_audios(
                length=audio_len,
                num_audios=mm_counts.get("audio", 0),
                overrides=mm_options.get("audio"),
            )
        }


class Qwen2AudioMultiModalProcessor(BaseMultiModalProcessor[Qwen2AudioProcessingInfo]):
    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def _get_hf_mm_inputs(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> HFMultiModalInputs:
        hf_inputs = super()._get_hf_mm_inputs(mm_items, hf_kwargs)

        feature_extractor = self.info.get_feature_extractor(**hf_kwargs)
        return hf_inputs._replace(
            hf_kwargs=dict(
                hf_inputs.hf_kwargs,
                sampling_rate=feature_extractor.sampling_rate,
                truncation=True,
            )
        )

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return _qwen2audio_field_config(hf_inputs)

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        audio_token_id = processor.audio_token_id

        out_mm_data = out_mm_kwargs.get_data()
        feature_attention_mask = out_mm_data.get("feature_attention_mask")
        if feature_attention_mask is None:
            audio_output_lengths = []
        else:
            assert isinstance(feature_attention_mask, torch.Tensor)
            _, audio_output_lens = _get_feat_extract_output_lengths(
                feature_attention_mask.sum(-1)
            )

            audio_output_lengths = audio_output_lens.tolist()

        def get_replacement_qwen2_audio(item_idx: int):
            if "audio_num_tokens" in out_mm_data:
                audio_num_tokens = out_mm_data["audio_num_tokens"]
                assert isinstance(audio_num_tokens, torch.Tensor)
                num_features = int(audio_num_tokens[item_idx])
            elif audio_output_lengths:
                num_features = audio_output_lengths[item_idx]
            else:
                audio_embeds = out_mm_data["audio_embeds"][item_idx]
                assert isinstance(audio_embeds, torch.Tensor)
                assert len(audio_embeds.shape) == 2, "audio_embeds must be a 2D tensor"
                num_features = audio_embeds.shape[0]

            if num_features == 0:
                audios = mm_items.get_items("audio", AudioProcessorItems)
                audio_len = audios.get_audio_length(item_idx)

                raise ValueError(
                    f"The audio (len={audio_len}) is too short "
                    "to be represented inside the model"
                )

            return [audio_token_id] * num_features

        return [
            PromptReplacement(
                modality="audio",
                target=[audio_token_id],
                replacement=get_replacement_qwen2_audio,
            )
        ]


@MULTIMODAL_REGISTRY.register_processor(
    Qwen2AudioMultiModalProcessor,
    info=Qwen2AudioProcessingInfo,
    dummy_inputs=Qwen2AudioDummyInputsBuilder,
)
class Qwen2AudioForConditionalGeneration(nn.Module, SupportsMultiModal, SupportsPP):
    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return f"Audio {i}: <|audio_bos|><|AUDIO|><|audio_eos|>"

        raise ValueError("Only audio modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        self.config = config
        self.multimodal_config = multimodal_config
        self.quant_config = quant_config

        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_tower = Qwen2AudioEncoder(config.audio_config)
            self.multi_modal_projector = Qwen2AudioMultiModalProjector(
                config.audio_config.d_model, config.text_config.hidden_size
            )

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["Qwen2ForCausalLM"],
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def _parse_and_validate_audio_input(
        self, **kwargs: object
    ) -> Qwen2AudioInputs | None:
        input_features = kwargs.pop("input_features", None)
        audio_embeds = kwargs.pop("audio_embeds", None)
        feature_attention_mask = kwargs.pop("feature_attention_mask", None)

        if input_features is None and audio_embeds is None:
            return None

        if audio_embeds is not None:
            return Qwen2AudioEmbeddingInputs(
                type="audio_embeds", audio_embeds=audio_embeds
            )

        if input_features is not None:
            return Qwen2AudioFeatureInputs(
                type="audio_features",
                input_features=input_features,
                feature_attention_mask=feature_attention_mask,
            )

        raise AssertionError("This line should be unreachable.")

    def _process_audio_input(
        self, audio_input: Qwen2AudioInputs
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if audio_input["type"] == "audio_embeds":
            audio_embeds = audio_input["audio_embeds"]
            return tuple(audio_embeds)

        input_features = audio_input["input_features"]
        feature_attention_mask = audio_input.get("feature_attention_mask")
        if feature_attention_mask is None:
            lengths = torch.full(
                (input_features.shape[0],),
                input_features.shape[-1],
                dtype=torch.long,
                device=input_features.device,
            )
        else:
            lengths = feature_attention_mask.sum(-1)
        # The tower returns one embedding per valid output token, in batch order.
        audio_features = self.multi_modal_projector(
            self.audio_tower(input_features, lengths)
        )
        _, output_lengths = _get_feat_extract_output_lengths(lengths)
        with gpu_sync_allowed():
            return torch.split(audio_features, output_lengths.tolist())

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        audio_input = self._parse_and_validate_audio_input(**kwargs)
        if audio_input is None:
            return []
        masked_audio_features = self._process_audio_input(audio_input)
        return masked_audio_features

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
        return loader.load_weights(weights)
