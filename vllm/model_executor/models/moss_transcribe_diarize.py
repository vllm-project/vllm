# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Inference-only MOSS-Transcribe-Diarize ASR model.

The checkpoint layout is:

* `model.whisper_encoder.*`: Whisper-medium encoder weights.
* `model.vq_adaptor.*`: 4x time-merge projector.
* `model.language_model.*`: Qwen3-0.6B decoder weights.
"""

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Annotated, Any, Literal, TypeAlias

import regex as re
import torch
from torch import nn
from transformers import BatchFeature

from vllm.config import ModelConfig, SpeechToTextConfig, VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.inputs import ModalityData, MultiModalDataDict, PromptType, TextPrompt
from vllm.model_executor.models.interfaces import (
    DiarizedTranscriptionSegment,
    MultiModalEmbeddings,
    StreamingDiarizedTranscriptParser,
    SupportsMultiModal,
    SupportsPP,
    SupportsTranscription,
    _require_is_multimodal,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    init_vllm_registered_model,
    maybe_prefix,
    parse_diarized_speaker,
    parse_diarized_timestamp,
)
from vllm.model_executor.models.whisper import (
    WhisperEncoder,
    _create_fake_bias_for_k_proj,
)
from vllm.model_executor.models.whisper_utils import ISO639_1_SUPPORTED_LANGS
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    AudioItem,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import (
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
    PromptUpdateDetails,
    cached_encode,
)
from vllm.multimodal.processing.processor import HFMultiModalInputs, ProcessorInputs
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.processor import cached_processor_from_config
from vllm.utils.tensor_schema import TensorSchema, TensorShape

WHISPER_ENCODER_STRIDE = 2
MAX_AUDIO_DURATION_S = 90 * 60

AUDIO_PLACEHOLDER = "<|audio_start|><|audio_pad|><|audio_end|>"

DEFAULT_MOSS_TRANSCRIBE_DIARIZE_PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号"
    "（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
    "并在段末标注结束时间戳，以清晰标明该段语音范围。"
)
# Appended to the prompt to bias decoding, per the model card's hotword recipe.
MOSS_HOTWORDS_HINT = "热词提示："

_MOSS_DIARIZED_TOKEN_RE = re.compile(
    r"\[(?:(?P<timestamp>[0-9.]{1,32})|(?P<speaker>S[0-9]{1,15}))\]"
)
_MOSS_DIARIZED_WHITESPACE_RE = re.compile(r"\s*")
_MOSS_DIARIZED_END_RE = re.compile(r"\[(?P<end>[0-9.]{1,32})\]\s*\Z")


class MossStreamingDiarizedParser(StreamingDiarizedTranscriptParser):
    """Parses `[start][Sxx]text[end]` output, sending each segment once the
    next segment's header has arrived."""

    def __init__(
        self, model_cls: type[SupportsTranscription], model_config: ModelConfig
    ) -> None:
        super().__init__(model_cls, model_config)
        self._tail = ""
        self._header: tuple[float, str] | None = None
        self._body: list[str] = []
        self._timestamp: str | None = None
        self._candidate: list[str] = []
        self._emitted_segment = False

    def _flush_candidate(self) -> None:
        self._body.extend(self._candidate)
        self._candidate.clear()
        self._timestamp = None

    def _append_text(self, text: str) -> None:
        if not text:
            return
        if self._timestamp is not None and _MOSS_DIARIZED_WHITESPACE_RE.fullmatch(text):
            # Whitespace belongs to the body if the candidate header is rejected.
            if self._header is not None:
                self._candidate.append(text)
        else:
            self._flush_candidate()
            if self._header is not None:
                self._body.append(text)

    def _finish_segment(self) -> DiarizedTranscriptionSegment | None:
        if self._header is None:
            return None
        start, speaker = self._header
        body = "".join(self._body)
        self._body.clear()
        end_match = _MOSS_DIARIZED_END_RE.search(body)
        end = parse_diarized_timestamp(end_match["end"]) if end_match else None
        if end_match is None or end is None or end < start:
            raise ValueError("Model output did not contain a valid diarized transcript")
        if segment_text := body[: end_match.start()].strip():
            self._emitted_segment = True
            return DiarizedTranscriptionSegment(
                start=start, end=end, speaker=speaker, text=segment_text
            )
        return None

    def process_delta(
        self, text_delta: str, finished: bool
    ) -> Iterator[DiarizedTranscriptionSegment]:
        text = self._tail + text_delta
        self._tail = ""
        pos = 0
        for match in _MOSS_DIARIZED_TOKEN_RE.finditer(text, partial=True):
            self._append_text(text[pos : match.start()])
            pos = match.end()
            if match.partial:
                # Only an incomplete marker is rescanned, at most 33 characters.
                self._tail = match[0]
                break
            if match["timestamp"] is not None:
                self._flush_candidate()
                self._timestamp = match["timestamp"]
                if self._header is not None:
                    self._candidate.append(match[0])
            elif self._timestamp is not None:
                start = parse_diarized_timestamp(self._timestamp)
                speaker = parse_diarized_speaker(match["speaker"])
                if start is not None and speaker is not None:
                    self._candidate.clear()
                    self._timestamp = None
                    segment = self._finish_segment()
                    self._header = (start, speaker)
                    if segment is not None:
                        yield segment
                else:
                    self._flush_candidate()
                    self._append_text(match[0])
            else:
                self._append_text(match[0])
        self._append_text(text[pos:])

        if finished:
            self._flush_candidate()
            self._append_text(self._tail)
            self._tail = ""
            segment = self._finish_segment()
            self._header = None
            if segment is not None:
                yield segment
            if not self._emitted_segment:
                raise ValueError(
                    "Model output did not contain a valid diarized transcript"
                )


class MossTranscribeDiarizeAudioInputs(TensorSchema):
    """Dimensions:
    - c: Audio chunks
    - m: Mel bins
    - f: Mel frames
    - n: Number of audio items
    """

    type: Literal["audio_features"] = "audio_features"

    input_features: Annotated[
        torch.Tensor | None,
        TensorShape("c", "m", "f"),
    ]
    audio_feature_lengths: Annotated[
        torch.Tensor | None,
        TensorShape("c"),
    ]
    audio_chunk_counts: Annotated[
        torch.Tensor | None,
        TensorShape("n"),
    ]


class MossTranscribeDiarizeEmbeddingInputs(TensorSchema):
    """Dimensions:
    - n: Number of audio items
    - t: Number of audio tokens
    - h: Hidden size
    """

    type: Literal["audio_embeds"] = "audio_embeds"

    audio_embeds: Annotated[
        list[torch.Tensor],
        TensorShape("n", "t", "h", dynamic_dims={"t"}),
    ]


MossTranscribeDiarizeInputs: TypeAlias = (
    MossTranscribeDiarizeAudioInputs | MossTranscribeDiarizeEmbeddingInputs
)


def _compute_total_audio_tokens(
    num_samples: int,
    feature_extractor: Any,
    audio_merge_size: int,
) -> int:
    if num_samples <= 0:
        return 0

    n_samples = int(feature_extractor.n_samples)
    stride = (
        int(feature_extractor.hop_length)
        * WHISPER_ENCODER_STRIDE
        * int(audio_merge_size)
    )
    total = 0
    for start in range(0, num_samples, n_samples):
        chunk_samples = min(n_samples, num_samples - start)
        total += (chunk_samples - 1) // stride + 1
    return total


def _get_max_audio_samples(feature_extractor: Any) -> int:
    return int(MAX_AUDIO_DURATION_S * feature_extractor.sampling_rate)


def _as_audio_embedding_list(audio_embeds: object) -> list[torch.Tensor]:
    if isinstance(audio_embeds, torch.Tensor):
        if audio_embeds.ndim == 2:
            return [audio_embeds]
        if audio_embeds.ndim == 3:
            return list(audio_embeds.unbind(dim=0))
        raise ValueError(
            f"`audio_embeds` must be a 2D or 3D tensor, got {audio_embeds.ndim}D."
        )

    if isinstance(audio_embeds, (list, tuple)) and all(
        isinstance(audio_embed, torch.Tensor) for audio_embed in audio_embeds
    ):
        return list(audio_embeds)

    raise TypeError(
        "`audio_embeds` must be a torch.Tensor or a list of torch.Tensor "
        f"objects, got {type(audio_embeds)!r}."
    )


def _get_required_token_id(tokenizer: Any, token: str) -> int:
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None or (isinstance(token_id, int) and token_id < 0):
        raise ValueError(f"Tokenizer is missing required token {token!r}.")
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    if (
        unk_token_id is not None
        and token_id == unk_token_id
        and token != getattr(tokenizer, "unk_token", None)
    ):
        raise ValueError(f"Tokenizer is missing required token {token!r}.")
    return int(token_id)


def _get_audios_from_mm_data(mm_data: Mapping[str, object]) -> list[Any]:
    mm_data_dict = dict(mm_data)
    audio_data = mm_data_dict.pop("audios", mm_data_dict.pop("audio", []))
    if isinstance(audio_data, list):
        audios = audio_data
    elif isinstance(audio_data, tuple) and not (
        len(audio_data) == 2 and isinstance(audio_data[1], (int, float))
    ):
        audios = list(audio_data)
    elif audio_data is None:
        audios = []
    else:
        audios = [audio_data]

    audio_arrays: list[Any] = []
    for audio in audios:
        if isinstance(audio, (tuple, list)) and len(audio) == 2:
            audio = audio[0]
        audio_arrays.append(audio)
    return audio_arrays


def _add_vllm_audio_metadata(
    processed: BatchFeature,
    num_audios: int,
) -> BatchFeature:
    audio_feature_lengths = processed["audio_feature_lengths"]
    if not isinstance(audio_feature_lengths, torch.Tensor):
        audio_feature_lengths = torch.tensor(audio_feature_lengths, dtype=torch.long)
    audio_feature_lengths = audio_feature_lengths.to(dtype=torch.long)

    audio_chunk_mapping = processed.get("audio_chunk_mapping")
    if audio_chunk_mapping is None:
        if num_audios == 1:
            audio_chunk_mapping = torch.zeros_like(audio_feature_lengths)
        elif audio_feature_lengths.numel() == num_audios:
            audio_chunk_mapping = torch.arange(num_audios, dtype=torch.long)
        else:
            raise ValueError(
                "The MOSS processor did not return `audio_chunk_mapping`, and "
                "the chunk-to-audio mapping cannot be inferred."
            )
    elif not isinstance(audio_chunk_mapping, torch.Tensor):
        audio_chunk_mapping = torch.tensor(audio_chunk_mapping, dtype=torch.long)
    audio_chunk_mapping = audio_chunk_mapping.to(dtype=torch.long)
    if audio_chunk_mapping.numel() != audio_feature_lengths.numel():
        raise ValueError(
            "`audio_chunk_mapping` must contain one item per audio chunk: got "
            f"{audio_chunk_mapping.numel()} mappings for "
            f"{audio_feature_lengths.numel()} chunks."
        )
    if audio_chunk_mapping.numel() > 0 and (
        audio_chunk_mapping.min().item() < 0
        or audio_chunk_mapping.max().item() >= num_audios
    ):
        raise ValueError("`audio_chunk_mapping` contains an out-of-range audio index.")

    audio_chunk_counts = torch.bincount(
        audio_chunk_mapping.cpu(),
        minlength=num_audios,
    ).to(dtype=torch.long)
    audio_token_lengths = torch.zeros(
        num_audios,
        dtype=torch.long,
        device=audio_feature_lengths.device,
    )
    audio_token_lengths.scatter_add_(
        0,
        audio_chunk_mapping.to(device=audio_feature_lengths.device),
        audio_feature_lengths,
    )

    processed["audio_feature_lengths"] = audio_feature_lengths
    processed["audio_chunk_counts"] = audio_chunk_counts
    processed["audio_token_lengths"] = audio_token_lengths
    return processed


class MossTranscribeDiarizeWhisperEncoder(WhisperEncoder):
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={".fc1.": ".mlp.fc1.", ".fc2.": ".mlp.fc2."},
        orig_to_new_stacked={
            ".self_attn.q_proj": (".self_attn.qkv_proj", "q"),
            ".self_attn.k_proj": (".self_attn.qkv_proj", "k"),
            ".self_attn.v_proj": (".self_attn.qkv_proj", "v"),
        },
    )

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config.with_hf_config(
                vllm_config.model_config.hf_config.audio_config
            ),
            prefix=prefix,
        )
        self.audio_merge_size = int(vllm_config.model_config.hf_config.audio_merge_size)
        self.max_encoder_batch: int | None = None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = _create_fake_bias_for_k_proj(weights, ".k_proj.weight")
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def forward(
        self,
        input_features: torch.Tensor,
        audio_feature_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert audio_feature_lengths is not None
        if input_features.numel() == 0:
            return input_features.new_empty((1, 0, self.conv1.out_channels))
        device = self.conv1.weight.device
        dtype = self.conv1.weight.dtype
        input_features = input_features.to(device=device, dtype=dtype)
        batch_size = self.max_encoder_batch or input_features.shape[0]
        encoded_parts: list[torch.Tensor] = []

        for start in range(0, input_features.shape[0], batch_size):
            encoded_parts.append(
                super().forward([input_features[start : start + batch_size]])
            )

        hidden = torch.cat(encoded_parts, dim=0)
        chunks = [
            hidden[idx : idx + 1, : token_len * self.audio_merge_size]
            for idx, token_len in enumerate(audio_feature_lengths.tolist())
        ]
        return torch.cat(chunks, dim=1)


class MossTranscribeDiarizeVQAdaptor(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
            nn.LayerNorm(hidden_size, eps=eps, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def _mtd_field_config(
    hf_inputs: Mapping[str, torch.Tensor],
) -> Mapping[str, MultiModalFieldConfig]:
    fields: dict[str, MultiModalFieldConfig] = {}
    if "audio_embeds" in hf_inputs:
        fields["audio_embeds"] = MultiModalFieldConfig.batched("audio")
    if "audio_chunk_counts" in hf_inputs:
        audio_chunk_counts = hf_inputs["audio_chunk_counts"]
        fields.update(
            input_features=MultiModalFieldConfig.flat_from_sizes(
                "audio",
                audio_chunk_counts,
            ),
            audio_feature_lengths=MultiModalFieldConfig.flat_from_sizes(
                "audio",
                audio_chunk_counts,
                keep_on_cpu=True,
            ),
            audio_chunk_counts=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
            audio_token_lengths=MultiModalFieldConfig.batched(
                "audio", keep_on_cpu=True
            ),
        )
    return fields


class MossTranscribeDiarizeMultiModalDataParser(MultiModalDataParser):
    def _parse_audio_data(
        self,
        data: dict[str, torch.Tensor] | ModalityData[AudioItem],
    ) -> ModalityDataItems[Any, Any] | None:
        if isinstance(data, dict):
            return DictEmbeddingItems(
                data,
                modality="audio",
                required_fields={"audio_embeds"},
                fields_factory=_mtd_field_config,
            )

        return super()._parse_audio_data(data)


class MossTranscribeDiarizeProcessingInfo(BaseProcessingInfo):
    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": 1}

    def get_hf_processor(self, **kwargs: object) -> Any:
        return self.ctx.get_hf_processor(**kwargs)

    def get_feature_extractor(self, **kwargs: object) -> Any:
        return self.get_hf_processor(**kwargs).feature_extractor

    def get_data_parser(self) -> MultiModalDataParser:
        feature_extractor = self.get_feature_extractor()
        return MossTranscribeDiarizeMultiModalDataParser(
            target_sr=feature_extractor.sampling_rate,
            target_channels=1,
            expected_hidden_size=self._get_expected_hidden_size(),
        )

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> Mapping[str, int]:
        if mm_counts.get("audio", 0) <= 0:
            return {}

        feature_extractor = self.get_feature_extractor()
        max_audio_samples = _get_max_audio_samples(feature_extractor)
        max_audio_tokens = _compute_total_audio_tokens(
            max_audio_samples,
            feature_extractor,
            self.get_hf_processor().audio_merge_size,
        )
        return {"audio": min(seq_len, max_audio_tokens)}


class MossTranscribeDiarizeDummyInputsBuilder(
    BaseDummyInputsBuilder[MossTranscribeDiarizeProcessingInfo]
):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return AUDIO_PLACEHOLDER * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        num_audios = mm_counts.get("audio", 0)
        if num_audios == 0:
            return {}

        feature_extractor = self.info.get_feature_extractor()
        return {
            "audio": self._get_dummy_audios(
                length=_get_max_audio_samples(feature_extractor),
                num_audios=num_audios,
                overrides=mm_options.get("audio"),
            )
        }


class MossTranscribeDiarizeMultiModalProcessor(
    BaseMultiModalProcessor[MossTranscribeDiarizeProcessingInfo]
):
    def get_dummy_inputs(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> ProcessorInputs:
        builder = self.dummy_inputs
        tokenizer = self.info.get_tokenizer()

        dummy_mm_data = builder.get_dummy_mm_data(seq_len, mm_counts, mm_options)
        dummy_mm_items = self.info.parse_mm_data(dummy_mm_data, validate=False)

        num_audios = mm_counts.get("audio", 0)
        if num_audios > 0:
            prompt = cached_encode(
                tokenizer,
                AUDIO_PLACEHOLDER * num_audios,
                add_special_tokens=False,
            )
        else:
            prompt = cached_encode(
                tokenizer,
                "\n",
                add_special_tokens=False,
            )

        return ProcessorInputs(prompt=prompt, mm_data_items=dummy_mm_items)

    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def _get_hf_mm_inputs(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> HFMultiModalInputs:
        hf_inputs = super()._get_hf_mm_inputs(mm_items, hf_kwargs)
        if hf_inputs.hf_data:
            hf_inputs.hf_data["audio"] = _get_audios_from_mm_data(hf_inputs.hf_data)

        return hf_inputs

    def _postprocess_hf_mm_data(
        self,
        mm_data: Mapping[str, object],
        hf_processor_mm_kwargs: Mapping[str, object],
        processed_data: BatchFeature,
    ) -> BatchFeature:
        audios = _get_audios_from_mm_data(mm_data)
        if audios:
            processed_data = _add_vllm_audio_metadata(processed_data, len(audios))

        return processed_data

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return _mtd_field_config(hf_inputs)

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        out_mm_data = out_mm_kwargs.get_data()
        audio_token_lengths_tensor = out_mm_data.get("audio_token_lengths")
        if audio_token_lengths_tensor is None:
            audio_embeds = out_mm_data.get("audio_embeds")
            if audio_embeds is None:
                audio_token_lengths: list[int] = []
            else:
                audio_token_lengths = [
                    int(audio_embed.shape[0])
                    for audio_embed in _as_audio_embedding_list(audio_embeds)
                ]
        else:
            if not isinstance(audio_token_lengths_tensor, torch.Tensor):
                raise TypeError(
                    "`audio_token_lengths` must be a torch.Tensor, got "
                    f"{type(audio_token_lengths_tensor)!r}."
                )
            audio_token_lengths = [
                int(length) for length in audio_token_lengths_tensor.tolist()
            ]
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        tokenizer = self.info.get_tokenizer()
        audio_start_id = _get_required_token_id(tokenizer, processor.audio_start_token)
        audio_token_id = int(processor.audio_token_id)
        audio_end_id = _get_required_token_id(tokenizer, processor.audio_end_token)

        def get_num_tokens(item_idx: int) -> int:
            if item_idx >= len(audio_token_lengths):
                raise ValueError(
                    "Cannot determine the number of audio tokens for audio item "
                    f"{item_idx}."
                )
            num_tokens = audio_token_lengths[item_idx]
            if num_tokens <= 0:
                raise ValueError("Audio input is too short to produce any tokens.")
            return num_tokens

        def get_replacement(item_idx: int) -> PromptUpdateDetails:
            num_tokens = get_num_tokens(item_idx)
            audio_tokens = processor._audio_span_ids(num_tokens)
            return PromptUpdateDetails.select_token_id(
                [audio_start_id] + audio_tokens + [audio_end_id],
                embed_token_id=audio_token_id,
            )

        return [
            PromptReplacement(
                modality="audio",
                target=cached_encode(
                    tokenizer, AUDIO_PLACEHOLDER, add_special_tokens=False
                ),
                replacement=get_replacement,
            ),
        ]


@MULTIMODAL_REGISTRY.register_processor(
    MossTranscribeDiarizeMultiModalProcessor,
    info=MossTranscribeDiarizeProcessingInfo,
    dummy_inputs=MossTranscribeDiarizeDummyInputsBuilder,
)
class MossTranscribeDiarizeForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsPP,
    SupportsTranscription,
):
    supports_transcription = True
    supports_transcription_only = True
    supports_segment_timestamp = False
    supports_diarized_transcription = True
    supported_languages = ISO639_1_SUPPORTED_LANGS
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "language_model.layers.": "language_model.model.layers.",
            "language_model.embed_tokens.": "language_model.model.embed_tokens.",
            "language_model.norm.": "language_model.model.norm.",
            "model.language_model.model.": "language_model.model.",
            "model.language_model.lm_head.": "language_model.lm_head.",
            "model.language_model.": "language_model.model.",
            "model.whisper_encoder.": "whisper_encoder.",
            "model.vq_adaptor.": "vq_adaptor.",
            "model.": None,
        },
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        return AUDIO_PLACEHOLDER if modality.startswith("audio") else None

    @classmethod
    def get_speech_to_text_config(
        cls,
        model_config: ModelConfig,
        task_type: str,
    ) -> SpeechToTextConfig:
        processor = cached_processor_from_config(model_config)
        return SpeechToTextConfig(
            max_audio_clip_s=None,
            sample_rate=processor.feature_extractor.sampling_rate,
            min_energy_split_window_size=None,
        )

    @classmethod
    def get_num_audio_tokens(
        cls,
        audio_duration_s: float,
        stt_config: SpeechToTextConfig,
        model_config: ModelConfig,
    ) -> int | None:
        processor = cached_processor_from_config(model_config)
        num_samples = math.ceil(audio_duration_s * stt_config.sample_rate)
        return _compute_total_audio_tokens(
            num_samples,
            processor.feature_extractor,
            processor.audio_merge_size,
        )

    @classmethod
    def get_generation_prompt(cls, stt_params: SpeechToTextParams) -> PromptType:
        if stt_params.task_type != "transcribe":
            raise ValueError(
                f'MOSS-Transcribe-Diarize only supports "transcribe", '
                f"got {stt_params.task_type}"
            )
        stt_config = stt_params.stt_config
        question = stt_params.request_prompt or DEFAULT_MOSS_TRANSCRIBE_DIARIZE_PROMPT
        question = question.strip() or DEFAULT_MOSS_TRANSCRIBE_DIARIZE_PROMPT
        if hotwords := (stt_params.hotwords or "").strip():
            question += f"{MOSS_HOTWORDS_HINT}{hotwords}"
        prompt = (
            "<|im_start|>system\n"
            "You are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{AUDIO_PLACEHOLDER}\n"
            f"{question}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        return TextPrompt(
            prompt=prompt,
            multi_modal_data={"audio": (stt_params.audio, stt_config.sample_rate)},
        )

    @classmethod
    def post_process_output(cls, text: str, model_config: ModelConfig) -> str:
        return text.strip()

    @classmethod
    def parse_diarized_transcript(
        cls, text: str, model_config: ModelConfig
    ) -> list[DiarizedTranscriptionSegment]:
        """Parse MOSS's canonical `[start][Sxx]text[end]` transcript."""
        try:
            parser = MossStreamingDiarizedParser(cls, model_config)
            return list(parser.process_delta(text, finished=True))
        except ValueError:
            return []

    @classmethod
    def get_streaming_diarized_parser_cls(cls) -> type[MossStreamingDiarizedParser]:
        return MossStreamingDiarizedParser

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.config = vllm_config.model_config.hf_config
        self.dtype = vllm_config.model_config.dtype

        with self._mark_tower_model(vllm_config, "audio"):
            self.whisper_encoder = MossTranscribeDiarizeWhisperEncoder(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "whisper_encoder"),
            )
            self.vq_adaptor = MossTranscribeDiarizeVQAdaptor(
                input_dim=int(self.config.adaptor_input_dim),
                hidden_size=int(self.config.text_config.hidden_size),
                eps=float(self.config.text_config.rms_norm_eps),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=self.config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["Qwen3ForCausalLM"],
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def _time_merge(self, features: torch.Tensor) -> torch.Tensor:
        batch, seq_len, dim = features.shape
        merge_size = int(self.config.audio_merge_size)
        seq_len_trim = (seq_len // merge_size) * merge_size
        return features[:, :seq_len_trim, :].reshape(
            batch,
            seq_len_trim // merge_size,
            dim * merge_size,
        )

    def _parse_and_validate_audio_input(
        self,
        **kwargs: object,
    ) -> MossTranscribeDiarizeInputs | None:
        input_features = kwargs.pop("input_features", None)
        audio_embeds = kwargs.pop("audio_embeds", None)
        audio_feature_lengths = kwargs.pop("audio_feature_lengths", None)
        audio_chunk_counts = kwargs.pop("audio_chunk_counts", None)
        if input_features is None and audio_embeds is None:
            return None
        if audio_embeds is not None:
            return MossTranscribeDiarizeEmbeddingInputs(
                type="audio_embeds",
                audio_embeds=_as_audio_embedding_list(audio_embeds),
            )
        return MossTranscribeDiarizeAudioInputs(
            type="audio_features",
            input_features=input_features,
            audio_feature_lengths=audio_feature_lengths,
            audio_chunk_counts=audio_chunk_counts,
        )

    def _process_audio_input(
        self, audio_input: MossTranscribeDiarizeInputs
    ) -> list[torch.Tensor]:
        if audio_input["type"] == "audio_embeds":
            return list(audio_input["audio_embeds"])

        input_features = audio_input["input_features"]
        audio_feature_lengths = audio_input["audio_feature_lengths"]
        audio_chunk_counts = audio_input["audio_chunk_counts"]
        if input_features is None or audio_feature_lengths is None:
            raise ValueError(
                "MOSS-Transcribe-Diarize audio inputs require both "
                "`input_features` and `audio_feature_lengths`."
            )
        if audio_feature_lengths.numel() != input_features.shape[0]:
            raise ValueError(
                "`audio_feature_lengths` must contain one length per "
                "`input_features` chunk: got "
                f"{audio_feature_lengths.numel()} lengths for "
                f"{input_features.shape[0]} chunks."
            )
        if audio_chunk_counts is None:
            audio_chunk_counts = audio_feature_lengths.new_tensor(
                [input_features.shape[0]],
                dtype=torch.long,
            )
        else:
            audio_chunk_counts = audio_chunk_counts.to(dtype=torch.long)
        if audio_chunk_counts.numel() == 0:
            raise ValueError("`audio_chunk_counts` must contain at least one item.")
        if torch.any(audio_chunk_counts <= 0):
            raise ValueError("`audio_chunk_counts` must contain positive counts.")
        num_audio_chunks = int(audio_chunk_counts.sum().item())
        if num_audio_chunks != input_features.shape[0]:
            raise ValueError(
                "`audio_chunk_counts` must sum to the number of input feature chunks: "
                f"got {num_audio_chunks} chunks for "
                f"{input_features.shape[0]} input chunks."
            )

        features = self.whisper_encoder(input_features, audio_feature_lengths)
        merged = self._time_merge(features.to(dtype=self.dtype))
        projected = self.vq_adaptor(merged).squeeze(0)

        audio_chunk_offsets = torch.cumsum(audio_chunk_counts, dim=0)
        audio_chunk_offsets = torch.cat(
            [audio_chunk_offsets.new_zeros(1), audio_chunk_offsets]
        )
        tokens_per_item = [
            int(audio_feature_lengths[start:end].sum().item())
            for start, end in zip(
                audio_chunk_offsets[:-1].tolist(),
                audio_chunk_offsets[1:].tolist(),
            )
        ]
        if any(num_tokens <= 0 for num_tokens in tokens_per_item):
            raise ValueError("Audio input is too short to produce any tokens.")
        return list(projected.split(tokens_per_item, dim=0))

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        audio_input = self._parse_and_validate_audio_input(**kwargs)
        if audio_input is None:
            return []
        return self._process_audio_input(audio_input)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self.language_model.embed_input_ids(input_ids)
        if not multimodal_embeddings:
            return inputs_embeds
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=_require_is_multimodal(is_multimodal),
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
        return self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(
            weights,
            mapper=self.hf_to_vllm_mapper,
        )
