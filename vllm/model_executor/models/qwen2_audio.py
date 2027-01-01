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

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from operator import index
from typing import Annotated, Any, Literal, TypeAlias

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BatchFeature
from transformers.models.qwen2_audio import (
    Qwen2AudioConfig,
    Qwen2AudioEncoderConfig,
    Qwen2AudioProcessor,
)
from transformers.models.whisper import WhisperFeatureExtractor

from vllm import envs
from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.exceptions import VLLMValidationError
from vllm.inputs import ModalityData, MultiModalDataDict, MultiModalInput
from vllm.model_executor.layers.activation import get_act_fn
from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import BaseMultiModalProcessorCache
from vllm.multimodal.inputs import (
    AudioItem,
    HfAudioItem,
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
    ProcessorInputs,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
    TimingContext,
)
from vllm.multimodal.processing.context import is_profiling_media
from vllm.multimodal.processing.processor import HFMultiModalInputs
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import round_up
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)

from .interfaces import (
    MultiModalEmbeddings,
    SupportsEncoderCudaGraph,
    SupportsMultiModal,
    SupportsPP,
)
from .utils import (
    AutoWeightsLoader,
    StageMissingLayer,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
    scatter_output_slices,
)
from .vision import (
    get_fp8_padded_hidden_size,
    get_vit_attn_backend,
    is_vit_use_data_parallel,
    run_dp_sharded_vision_items,
)
from .whisper import _create_fake_bias_for_k_proj

_AUDIO_CUDAGRAPH_BACKENDS = {
    AttentionBackendEnum.FLASH_ATTN,
    AttentionBackendEnum.TRITON_ATTN,
}
# At 25 output tokens per second, 64 tokens cover about 2.56 s of audio.
_MIN_AUDIO_CUDAGRAPH_BUDGET = 64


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
# The transformer runs over exactly the valid tokens of the batch: valid frames
# are packed into one sequence and attention is bounded per item by
# `cu_seqlens`. These helpers are local to this model; extract them when
# another audio encoder needs the same path.


def packed_position_ids(
    lengths: Sequence[int],
    device: torch.device,
) -> torch.Tensor:
    """Position of every valid token, restarted at 0 for each item."""
    non_empty = [np.arange(n, dtype=np.int64) for n in lengths if n > 0]
    if not non_empty:
        return torch.empty(0, dtype=torch.long, device=device)
    return async_tensor_h2d(np.concatenate(non_empty), dtype=torch.long, device=device)


def pool_packed_hidden_states(
    packed: torch.Tensor,
    lengths: Sequence[int],
) -> torch.Tensor:
    """Stride-2 average pool each packed item, dropping any trailing odd token."""
    total_even = sum((n // 2) * 2 for n in lengths)
    if total_even == 0:
        return packed.new_empty((0, packed.size(-1)))
    if total_even == packed.size(0):
        even_packed = packed
    else:
        indices: list[np.ndarray] = []
        offset = 0
        for n in lengths:
            even_n = (n // 2) * 2
            if even_n > 0:
                indices.append(np.arange(offset, offset + even_n, dtype=np.int64))
            offset += n
        idx = async_tensor_h2d(
            np.concatenate(indices), dtype=torch.long, device=packed.device
        )
        even_packed = packed.index_select(0, idx)
    return even_packed.reshape(-1, 2, packed.size(-1)).mean(dim=1)


# === Audio Encoder === #


class Qwen2AudioAttention(nn.Module):
    """Self-attention over packed tokens with fused QKV and MMEncoderAttention."""

    def __init__(
        self,
        config: Qwen2AudioEncoderConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        embed_dim = config.d_model
        num_heads = config.encoder_attention_heads
        self.head_dim = embed_dim // num_heads
        if self.head_dim * num_heads != embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads "
                f"(got embed_dim={embed_dim}, num_heads={num_heads})"
            )
        use_data_parallel = is_vit_use_data_parallel(num_heads)
        tp_size = 1 if use_data_parallel else get_tensor_model_parallel_world_size()
        self.num_local_heads = num_heads // tp_size

        self.qkv_proj = QKVParallelLinear(
            hidden_size=embed_dim,
            head_size=self.head_dim,
            total_num_heads=num_heads,
            total_num_kv_heads=num_heads,
            bias=True,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "qkv_proj"),
            return_bias=False,
            disable_tp=use_data_parallel,
        )
        self.out_proj = RowParallelLinear(
            input_size=embed_dim,
            output_size=embed_dim,
            bias=True,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "out_proj"),
            return_bias=False,
            disable_tp=use_data_parallel,
        )
        self.attn = MMEncoderAttention(
            num_heads=self.num_local_heads,
            head_size=self.head_dim,
            scale=self.head_dim**-0.5,
            prefix=maybe_prefix(prefix, "attn"),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor | None = None,
        sequence_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.size(0)
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(1, num_tokens, self.num_local_heads, self.head_dim)
        k = k.view(1, num_tokens, self.num_local_heads, self.head_dim)
        v = v.view(1, num_tokens, self.num_local_heads, self.head_dim)
        attn_output = self.attn(
            query=q,
            key=k,
            value=v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        return self.out_proj(attn_output.reshape(num_tokens, -1))


class Qwen2AudioEncoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen2AudioEncoderConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        embed_dim = config.d_model
        use_data_parallel = is_vit_use_data_parallel(config.encoder_attention_heads)
        self.self_attn = Qwen2AudioAttention(
            config,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "self_attn"),
        )
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.activation_fn = get_act_fn(config.activation_function)
        self.fc1 = ColumnParallelLinear(
            embed_dim,
            config.encoder_ffn_dim,
            bias=True,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "fc1"),
            return_bias=False,
            disable_tp=use_data_parallel,
        )
        self.fc2 = RowParallelLinear(
            config.encoder_ffn_dim,
            embed_dim,
            bias=True,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "fc2"),
            return_bias=False,
            disable_tp=use_data_parallel,
        )
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor | None = None,
        sequence_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = residual + self.self_attn(
            hidden_states,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )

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

    Loads HuggingFace `Qwen2AudioEncoder` checkpoints into fused QKV and
    parallel linear layers while running valid frames as a single packed
    varlen sequence bounded per item by `cu_seqlens`.
    """

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".self_attn.q_proj.": (".self_attn.qkv_proj.", "q"),
            ".self_attn.k_proj.": (".self_attn.qkv_proj.", "k"),
            ".self_attn.v_proj.": (".self_attn.qkv_proj.", "v"),
        },
        weights_transforms=[
            lambda weights: _create_fake_bias_for_k_proj(weights, ".k_proj.weight"),
            lambda weights: _create_fake_bias_for_k_proj(
                weights, ".k_proj.weight_packed"
            ),
        ],
    )

    def __init__(
        self,
        config: Qwen2AudioEncoderConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.embed_dim = config.d_model
        self.max_source_positions = config.max_source_positions
        self.use_data_parallel = is_vit_use_data_parallel(
            config.encoder_attention_heads
        )
        self.tp_size = (
            1 if self.use_data_parallel else get_tensor_model_parallel_world_size()
        )
        head_dim = self.embed_dim // config.encoder_attention_heads
        self.fp8_padded_hidden_size = get_fp8_padded_hidden_size(
            config.encoder_attention_heads, head_dim
        )

        self.conv1 = nn.Conv1d(
            config.num_mel_bins, self.embed_dim, kernel_size=3, padding=1
        )
        self.conv2 = nn.Conv1d(
            self.embed_dim, self.embed_dim, kernel_size=3, stride=2, padding=1
        )
        self.embed_positions = nn.Embedding(self.max_source_positions, self.embed_dim)
        self.layers = nn.ModuleList(
            Qwen2AudioEncoderLayer(
                config,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, f"layers.{i}"),
            )
            for i in range(config.encoder_layers)
        )
        self.layer_norm = nn.LayerNorm(self.embed_dim)
        self.attn_backend = get_vit_attn_backend(
            head_size=head_dim,
            dtype=torch.get_default_dtype(),
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.conv1.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.conv1.weight.device

    def embed_audio_features(
        self,
        input_features: torch.Tensor,
        lengths: Sequence[int] | torch.Tensor,
    ) -> tuple[torch.Tensor, list[int]]:
        """Run conv frontend, pack valid frames, and add positional embeddings."""
        input_features = input_features.to(self.dtype)
        raw_lengths = lengths.tolist() if isinstance(lengths, torch.Tensor) else lengths
        length_list = [int(length) for length in raw_lengths]
        if not length_list or max(length_list) <= 0:
            return input_features.new_empty((0, self.embed_dim)), []

        # The conv runs on the batch's longest valid crop. Keep two extra frames:
        # conv2's last valid output uses conv1 one index past the last valid mel
        # frame, and conv1 there reads one more mel frame. The transformer (and
        # the pooling below) run over the packed valid tokens instead.
        max_length = max(length_list)
        hidden_states = F.gelu(self.conv1(input_features[:, :, : max_length + 2]))
        hidden_states = F.gelu(self.conv2(hidden_states)).permute(0, 2, 1)
        time_extent = hidden_states.size(1)
        if time_extent > self.max_source_positions:
            raise ValueError(
                f"Qwen2-Audio expects at most {self.max_source_positions * 2} "
                f"mel frames, got {max_length}"
            )
        device = input_features.device
        token_lengths = [
            (length - 1) // 2 + 1 if length > 0 else 0 for length in length_list
        ]
        flat_hidden = hidden_states.reshape(-1, self.embed_dim)
        if all(n == time_extent for n in token_lengths):
            packed = flat_hidden
        else:
            keep_np = np.concatenate(
                [
                    np.arange(i * time_extent, i * time_extent + n, dtype=np.int64)
                    for i, n in enumerate(token_lengths)
                    if n > 0
                ]
            )
            keep = async_tensor_h2d(keep_np, dtype=torch.long, device=device)
            packed = flat_hidden.index_select(0, keep)

        position_ids = packed_position_ids(token_lengths, device)
        packed = packed + self.embed_positions(position_ids)
        return packed, token_lengths

    def prepare_encoder_metadata(
        self,
        token_lengths: Sequence[int],
        *,
        max_num_seqs: int | None = None,
        max_seqlen_override: int | None = None,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Compute packed varlen attention metadata from per-clip token lengths.

        Shared by the eager forward path, CUDA graph capture, and CUDA graph
        replay.
        """
        if device is None:
            device = self.device

        non_empty_lens = [int(n) for n in token_lengths if n > 0]
        if max_num_seqs is not None and len(non_empty_lens) < max_num_seqs:
            non_empty_lens.extend([0] * (max_num_seqs - len(non_empty_lens)))

        cu_seqlens_np = np.zeros(len(non_empty_lens) + 1, dtype=np.int32)
        if non_empty_lens:
            np.cumsum(non_empty_lens, out=cu_seqlens_np[1:])

        if max_seqlen_override is not None:
            max_seqlen_val = max_seqlen_override
        else:
            max_seqlen_val = MMEncoderAttention.compute_max_seqlen(
                self.attn_backend, cu_seqlens_np
            )
        max_seqlen = torch.tensor(max_seqlen_val, dtype=torch.int32, device="cpu")

        if self.attn_backend in _AUDIO_CUDAGRAPH_BACKENDS:
            cu_seqlens = async_tensor_h2d(
                cu_seqlens_np, dtype=torch.int32, device=device
            )
            return {"cu_seqlens": cu_seqlens, "max_seqlen": max_seqlen}

        cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(
            self.attn_backend,
            cu_seqlens_np,
            self.embed_dim,
            self.tp_size,
            device,
            fp8_padded_hidden_size=self.fp8_padded_hidden_size,
        )
        sequence_lengths = MMEncoderAttention.maybe_compute_seq_lens(
            self.attn_backend, cu_seqlens_np, device
        )
        return {
            "cu_seqlens": cu_seqlens,
            "max_seqlen": max_seqlen,
            "sequence_lengths": sequence_lengths,
        }

    def forward_transformer(
        self,
        hidden_states: torch.Tensor,
        encoder_metadata: Mapping[str, torch.Tensor | None],
    ) -> torch.Tensor:
        """Run the transformer layers on packed tokens (CUDA-graph-capturable)."""
        cu_seqlens = encoder_metadata["cu_seqlens"]
        assert cu_seqlens is not None
        max_seqlen = encoder_metadata.get("max_seqlen")
        sequence_lengths = encoder_metadata.get("sequence_lengths")
        if (
            sequence_lengths is None
            and self.attn_backend == AttentionBackendEnum.TRITON_ATTN
            and hidden_states.is_cuda
            and current_platform.is_cuda()
        ):
            sequence_lengths = cu_seqlens[1:] - cu_seqlens[:-1]

        for layer in self.layers:
            hidden_states = layer(
                hidden_states, cu_seqlens, max_seqlen, sequence_lengths
            )
        return hidden_states

    def forward(
        self, input_features: torch.Tensor, lengths: Sequence[int] | torch.Tensor
    ) -> torch.Tensor:
        packed, token_lengths = self.embed_audio_features(input_features, lengths)
        if not token_lengths:
            return packed
        metadata = self.prepare_encoder_metadata(token_lengths, device=packed.device)
        packed = self.forward_transformer(packed, metadata)
        return self.layer_norm(pool_packed_hidden_states(packed, token_lengths))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


class Qwen2AudioMultiModalProjector(nn.Module):
    def __init__(
        self,
        audio_hidden_size: int,
        text_hidden_size: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.linear = ReplicatedLinear(
            audio_hidden_size,
            text_hidden_size,
            bias=True,
            quant_config=quant_config,
            return_bias=False,
            prefix=maybe_prefix(prefix, "linear"),
        )

    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        return self.linear(audio_features)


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
        feature_attention_mask=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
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
        feature_extractor = hf_processor.feature_extractor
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


def audio_int_option(
    options: Mapping[str, Any], key: str, default: int, *, minimum: int = 0
) -> int:
    value = options.get(key)
    if value is None:
        return default
    try:
        result = index(value)
    except TypeError as exc:
        raise VLLMValidationError(
            f"{key} must be an integer.", parameter="mm_processor_kwargs"
        ) from exc
    if result < minimum:
        raise VLLMValidationError(
            f"{key} must be at least {minimum}.", parameter="mm_processor_kwargs"
        )
    return result


def audio_padding(
    options: Mapping[str, object], default_length: int
) -> tuple[int, int]:
    length = audio_int_option(options, "max_length", default_length)
    multiple = audio_int_option(options, "pad_to_multiple_of", 1, minimum=1)
    return round_up(length or default_length, multiple), multiple


@dataclass(slots=True, kw_only=True)
class _AudioPromptUpdate(PromptUpdateDetails):
    # Prompt updates are retained even by metadata-only sender caches.
    num_samples: int


def audio_prompt_update(
    mm_items: MultiModalDataItems, item_idx: int, tokens: list[int]
) -> PromptUpdateDetails:
    items = mm_items.get("audio")
    if isinstance(items, AudioProcessorItems):
        return _AudioPromptUpdate(
            full=tokens, num_samples=items.get_audio_length(item_idx)
        )
    return PromptUpdateDetails(full=tokens)


def audio_lengths(
    audios: Sequence[HfAudioItem | None],
    cache: BaseMultiModalProcessorCache | None = None,
    hashes: Sequence[str] = (),
) -> list[int]:
    lengths: list[int] = []
    missing: list[str] = []
    for i, audio in enumerate(audios):
        if cache is not None and hashes:
            updates = cache.get_cached_prompt_updates(hashes[i])
            if updates and isinstance(update := updates[0].content, _AudioPromptUpdate):
                lengths.append(update.num_samples)
                continue
        if audio is None:
            missing.append(str(i))
        else:
            lengths.append(len(audio))
    if missing:
        indices = ", ".join(missing)
        raise ValueError(
            f"Cache miss for audio at index {indices} but data is not provided."
        )
    return lengths


def prepare_audio_budget_inputs(
    info: BaseProcessingInfo, inputs: ProcessorInputs, timing_ctx: TimingContext
) -> tuple[ProcessorInputs, list[int]]:
    """Count the full prompt before the cache removes hits from the HF batch."""
    cache = inputs.cache
    items = inputs.mm_data_items.get("audio")
    if cache is None or not isinstance(items, AudioProcessorItems):
        return inputs, []

    uuids = (inputs.mm_uuid_items or {}).get("audio", ())
    hashes = inputs.mm_hashes_override
    if not hashes and any(u is not None for u in uuids):
        with timing_ctx.record("get_mm_hashes"):
            hashes = inputs.get_mm_hashes(
                info.model_id, info.ctx.get_mm_config().mm_hasher_algorithm
            )
        inputs = replace(inputs, mm_hashes_override=hashes)
    return inputs, audio_lengths(
        items.get_all(), cache, hashes["audio"] if hashes else ()
    )


class Qwen2AudioMultiModalProcessor(BaseMultiModalProcessor[Qwen2AudioProcessingInfo]):
    def apply(
        self, inputs: ProcessorInputs, timing_ctx: TimingContext
    ) -> MultiModalInput:
        inputs, lengths = prepare_audio_budget_inputs(self.info, inputs, timing_ctx)
        if lengths:
            self._validate_audio_preprocessing_budget(
                lengths,
                dict(inputs.hf_processor_mm_kwargs, truncation=True),
            )
        return super().apply(inputs, timing_ctx)

    def _validate_audio_preprocessing_budget(
        self, lengths: list[int], hf_kwargs: Mapping[str, object]
    ) -> None:
        limit = envs.VLLM_MAX_MEDIA_PREPROCESSING_BYTES
        if limit <= 0 or is_profiling_media():
            return

        processor = self.info.get_hf_processor(**hf_kwargs)
        extractor = processor.feature_extractor
        options = self.info.ctx.get_hf_processor_kwargs(
            processor, hf_kwargs, scope="audio_kwargs"
        )
        # Qwen2-Audio always pads the batch to max_length.
        padded_samples, _ = audio_padding(options, extractor.n_samples)
        if not options.get("truncation", True):
            padded_samples = max(padded_samples, max(lengths, default=0))
        frames = padded_samples // extractor.hop_length
        bins = extractor.n_fft // 2 + 1
        fixed_bytes = (extractor.n_fft + bins * extractor.feature_size) * 4
        feature_bytes = frames * extractor.feature_size * 4
        spectrum_bytes = (frames + 1) * bins * 16
        # The HF extractor computes the spectrogram for the full batch.
        estimated_bytes = (
            fixed_bytes
            + sum(lengths) * 4
            + len(lengths) * (padded_samples * 8 + spectrum_bytes + 3 * feature_bytes)
        )
        if estimated_bytes > limit:
            raise VLLMValidationError(
                "Qwen2-Audio preprocessing exceeds "
                f"VLLM_MAX_MEDIA_PREPROCESSING_BYTES={limit}.",
                parameter="audio",
            )

    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        audios = hf_data.get("audio")
        if audios:
            assert isinstance(audios, list)
            self._validate_audio_preprocessing_budget(audio_lengths(audios), hf_kwargs)

        return super()._call_hf_processor(hf_data, hf_kwargs)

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

            return audio_prompt_update(
                mm_items, item_idx, [audio_token_id] * num_features
            )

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
class Qwen2AudioForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsPP,
    SupportsEncoderCudaGraph,
):
    supports_encoder_tp_data = True

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return f"Audio {i}: <|audio_bos|><|AUDIO|><|audio_eos|>"

        raise ValueError("Only audio modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.multimodal_config = vllm_config.model_config.get_multimodal_config()
        self.quant_config = quant_config

        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_tower = Qwen2AudioEncoder(
                config.audio_config,
                prefix=maybe_prefix(prefix, "audio_tower"),
            )
            self.multi_modal_projector = Qwen2AudioMultiModalProjector(
                config.audio_config.d_model,
                config.text_config.hidden_size,
                prefix=maybe_prefix(prefix, "multi_modal_projector"),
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
                device="cpu",
            )
        else:
            lengths = feature_attention_mask.sum(-1)
        _, output_lengths = _get_feat_extract_output_lengths(lengths)
        sizes = output_lengths.tolist()
        if (
            get_tensor_model_parallel_world_size() > 1
            and self.multimodal_config.mm_encoder_tp_mode == "data"
        ):

            def encode(indices: list[int]) -> tuple[torch.Tensor, ...]:
                features = torch.stack([input_features[i] for i in indices])
                hidden = self.audio_tower(features, lengths[indices])
                return self.multi_modal_projector(hidden).split(
                    [sizes[i] for i in indices]
                )

            return run_dp_sharded_vision_items(
                encode,
                list(range(len(sizes))),
                sizes,
                self.config.text_config.hidden_size,
                self.audio_tower.dtype,
            )

        # The tower returns one embedding per valid output token, in batch order.
        audio_features = self.multi_modal_projector(
            self.audio_tower(input_features, lengths)
        )
        return torch.split(audio_features, sizes)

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

    # === Encoder CUDA Graph Support === #

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        supported = (
            not isinstance(self.audio_tower, StageMissingLayer)
            and not isinstance(self.multi_modal_projector, StageMissingLayer)
            and self.audio_tower.attn_backend in _AUDIO_CUDAGRAPH_BACKENDS
        )
        return EncoderCudaGraphConfig(
            modalities=["audio"] if supported else [],
            buffer_keys=["hidden_states", "cu_seqlens", "max_seqlen"],
            out_hidden_size=self.config.text_config.hidden_size,
            eager_fallback_fast_path=True,
        )

    def get_encoder_cudagraph_budget_range(
        self,
        vllm_config: VllmConfig,
    ) -> tuple[int, int]:
        max_budget = min(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.model_config.max_model_len,
        )
        min_budget = min(_MIN_AUDIO_CUDAGRAPH_BUDGET, max_budget)
        return min_budget, max(min_budget, max_budget)

    @staticmethod
    def _get_audio_feature_lengths(mm_kwargs: dict[str, Any]) -> torch.Tensor:
        # feature_attention_mask has keep_on_cpu=True, so this stays on host.
        feature_attention_mask = mm_kwargs.get("feature_attention_mask")
        if feature_attention_mask is not None:
            if isinstance(feature_attention_mask, (list, tuple)):
                return torch.tensor(
                    [int(m.sum().item()) for m in feature_attention_mask],
                    dtype=torch.long,
                )
            return feature_attention_mask.sum(-1).to(dtype=torch.long)
        input_features = mm_kwargs["input_features"]
        if isinstance(input_features, (list, tuple)):
            return torch.tensor(
                [f.shape[-1] for f in input_features],
                dtype=torch.long,
            )
        return torch.full(
            (input_features.shape[0],),
            input_features.shape[-1],
            dtype=torch.long,
        )

    def get_encoder_cudagraph_item_specs(
        self,
        mm_kwargs: dict[str, Any],
    ) -> list[EncoderItemSpec]:
        feature_lens = self._get_audio_feature_lengths(mm_kwargs)
        _, output_lens = _get_feat_extract_output_lengths(feature_lens)
        return [
            EncoderItemSpec(input_size=in_len, output_tokens=out_len)
            for in_len, out_len in zip(feature_lens.tolist(), output_lens.tolist())
        ]

    def select_encoder_cudagraph_items(
        self,
        mm_kwargs: dict[str, Any],
        indices: list[int],
    ) -> dict[str, Any]:
        input_features = mm_kwargs["input_features"]
        if isinstance(input_features, torch.Tensor):
            selected_features: Any = input_features[indices]
        else:
            selected_features = [input_features[i] for i in indices]

        selected: dict[str, Any] = {"input_features": selected_features}
        feature_attention_mask = mm_kwargs.get("feature_attention_mask")
        if isinstance(feature_attention_mask, torch.Tensor):
            selected["feature_attention_mask"] = feature_attention_mask[indices]
        elif feature_attention_mask is not None:
            selected["feature_attention_mask"] = [
                feature_attention_mask[i] for i in indices
            ]
        return selected

    def _embed_audio_for_cudagraph(
        self,
        mm_kwargs: dict[str, Any],
    ) -> tuple[torch.Tensor, list[int]]:
        audio_input = self._parse_and_validate_audio_input(**mm_kwargs)
        assert audio_input is not None and audio_input["type"] == "audio_features"
        input_features = audio_input["input_features"]
        if isinstance(input_features, list):
            input_features = torch.stack(input_features)
        lengths = self._get_audio_feature_lengths(mm_kwargs)
        return self.audio_tower.embed_audio_features(input_features, lengths)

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
        audio_tower = self.audio_tower
        # Each valid clip has output_tokens >= 1 and pre-pool transformer
        # tokens = 2 * output_tokens + (0 or 1), so a batch of at most
        # min(max_batch_size, token_budget) clips within token_budget has at
        # most 2 * token_budget + max_items transformer tokens.
        max_items = min(max_batch_size, token_budget)
        max_transformer_tokens = 2 * token_budget + max_items
        max_clip_tokens = min(max_transformer_tokens, audio_tower.max_source_positions)
        num_full_clips, rem = divmod(max_transformer_tokens, max_clip_tokens)
        dummy_lens = [max_clip_tokens] * num_full_clips
        if rem:
            dummy_lens.append(rem)
        max_num_seqs = max(max_items, len(dummy_lens))

        metadata = audio_tower.prepare_encoder_metadata(
            dummy_lens,
            max_num_seqs=max_num_seqs,
            max_seqlen_override=max_clip_tokens,
            device=device,
        )
        hidden_states = torch.zeros(
            max_transformer_tokens,
            audio_tower.embed_dim,
            device=device,
            dtype=audio_tower.dtype,
        )
        values: dict[str, torch.Tensor] = {"hidden_states": hidden_states}
        for key, tensor in metadata.items():
            if tensor is not None:
                values[key] = tensor
        return EncoderCudaGraphCaptureInputs(values=values)

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        hidden_states, token_lengths = self._embed_audio_for_cudagraph(mm_kwargs)
        metadata = self.audio_tower.prepare_encoder_metadata(
            token_lengths,
            max_seqlen_override=self.audio_tower.max_source_positions,
            device=hidden_states.device,
        )
        return EncoderCudaGraphReplayBuffers(
            values={"hidden_states": hidden_states, **metadata}
        )

    def encoder_cudagraph_forward(
        self,
        values: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        return self.audio_tower.forward_transformer(values["hidden_states"], values)

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        hidden_states, token_lengths = self._embed_audio_for_cudagraph(mm_kwargs)
        if not token_lengths:
            return hidden_states
        metadata = self.audio_tower.prepare_encoder_metadata(
            token_lengths, device=hidden_states.device
        )
        return self.audio_tower.forward_transformer(hidden_states, metadata)

    def postprocess_encoder_output(
        self,
        outputs: dict[str, torch.Tensor],
        indices: list[int],
        per_item_out_tokens: list[int],
        dest: dict[int, torch.Tensor] | list[torch.Tensor | None],
        clone: bool = False,
        batch_mm_kwargs: dict[str, Any] | None = None,
    ) -> None:
        assert batch_mm_kwargs is not None
        lengths = self._get_audio_feature_lengths(batch_mm_kwargs)
        token_lengths = [
            (length - 1) // 2 + 1 if length > 0 else 0 for length in lengths.tolist()
        ]
        total_transformer_tokens = sum(token_lengths)
        packed = outputs["default"][:total_transformer_tokens]
        pooled = self.audio_tower.layer_norm(
            pool_packed_hidden_states(packed, token_lengths)
        )
        projected = self.multi_modal_projector(pooled)
        scatter_output_slices(projected, indices, per_item_out_tokens, dest, clone)
