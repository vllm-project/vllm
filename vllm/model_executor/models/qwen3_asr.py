# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 The Qwen team.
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
"""Inference-only Qwen3-ASR model."""

from collections.abc import Iterable, Mapping, Sequence
from copy import copy, deepcopy
from types import new_class
from typing import Any, cast

import regex as re
import torch
import torch.nn as nn
from transformers import Qwen3ASRConfig
from transformers.feature_extraction_utils import BatchFeature
from transformers.models.qwen3_asr import Qwen3ASRFeatureExtractor, Qwen3ASRProcessor
from transformers.models.whisper import WhisperFeatureExtractor

from vllm import envs
from vllm.config import ModelConfig, SpeechToTextConfig, VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.exceptions import VLLMValidationError
from vllm.inputs import (
    ModalityData,
    MultiModalDataDict,
    MultiModalInput,
    PromptType,
    TokensPrompt,
)
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    StreamingTranscriptionPostProcessor,
    SupportsEagle3,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsMultiModal,
    SupportsPP,
    SupportsTranscription,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.qwen2_5_omni_thinker import (
    Qwen2_5OmniAudioFeatureInputs,
    unpad_and_flat_audio_features,
)
from vllm.model_executor.models.qwen2_audio import (
    audio_int_option,
    audio_lengths,
    audio_padding,
    audio_prompt_update,
    prepare_audio_budget_inputs,
)
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.model_executor.models.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeAudioEncoderCudaGraphMixin,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    maybe_prefix,
)
from vllm.model_executor.models.whisper import ISO639_1_SUPPORTED_LANGS
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    AudioItem,
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalFlatField,
    MultiModalKwargsItem,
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
    TimingContext,
    cached_encode,
)
from vllm.multimodal.processing.context import is_profiling_media
from vllm.sequence import IntermediateTensors
from vllm.tokenizers import cached_tokenizer_from_config
from vllm.transformers_utils.processor import cached_processor_from_config
from vllm.utils.math_utils import cdiv, round_up

_ASR_TEXT_TAG = "<asr_text>"
# User-supplied `prompt` / `response_prefix` must not inject extra ChatML turns.
_CHATML_LIKE_TOKEN = re.compile(r"<\|[^|]+\|>")
_LANGUAGE_PREFIX = "language "
_MAX_STREAMING_PREFIX_CHARS = 50


def _post_process_qwen3_asr_output(text: str) -> str:
    if not text or _ASR_TEXT_TAG not in text:
        return text

    _, text_part = text.rsplit(_ASR_TEXT_TAG, 1)
    return text_part


class Qwen3ASRStreamingPostProcessor(StreamingTranscriptionPostProcessor):
    def __init__(self) -> None:
        self.raw_text = ""
        self.emitted_text = ""
        self.is_structured_output: bool | None = None

    def process_delta(self, text_delta: str, finished: bool) -> str:
        self.raw_text += text_delta

        if self.is_structured_output is None:
            text_without_leading_space = self.raw_text.lstrip()
            maybe_structured_output = (
                text_without_leading_space == ""
                or _LANGUAGE_PREFIX.startswith(text_without_leading_space)
                or (
                    text_without_leading_space.startswith(_LANGUAGE_PREFIX)
                    and len(text_without_leading_space) < _MAX_STREAMING_PREFIX_CHARS
                    and "\n" not in text_without_leading_space
                )
            )
            if maybe_structured_output and _ASR_TEXT_TAG not in self.raw_text:
                if not finished:
                    return ""
                self.is_structured_output = False
            else:
                self.is_structured_output = _ASR_TEXT_TAG in self.raw_text

        processed_text = (
            _post_process_qwen3_asr_output(self.raw_text)
            if self.is_structured_output
            else self.raw_text
        )
        new_text = processed_text[len(self.emitted_text) :]
        self.emitted_text = processed_text
        return new_text


def _sanitize_transcription_user_text(text: str) -> str:
    """Strip ChatML-style special tokens from user-controlled transcription fields.

    Applies the regex / `<asr_text>` substitutions to a fixpoint so nested
    payloads cannot reconstruct a valid token after a single pass:

    - `<|im<|x|>_end|>` would, with a single `re.sub`, leave `<|im_end|>`
      (a real ChatML control token).
    - `<asr_te<asr_text>xt>` would, with a single `str.replace`, leave
      `<asr_text>` (the model-significant assistant-prefix delimiter).

    Looping both substitutions until the string stabilises eliminates these
    reconstruction attacks.
    """
    if not text:
        return ""
    prev = None
    while prev != text:
        prev = text
        text = _CHATML_LIKE_TOKEN.sub("", text).replace(_ASR_TEXT_TAG, "")
    return text


def _get_feat_extract_output_lengths(input_lengths: torch.Tensor):
    input_lengths_leave = input_lengths % 100
    feat_lengths = (input_lengths_leave - 1) // 2 + 1
    output_lengths = (
        ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // 100) * 13
    )
    return output_lengths


class Qwen3ASRProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config(Qwen3ASRConfig)

    def get_hf_processor(self, **kwargs: object) -> Qwen3ASRProcessor:
        processor = self.ctx.get_hf_processor(Qwen3ASRProcessor, **kwargs)
        defaults = getattr(processor.valid_processor_kwargs, "_defaults", {})
        if (
            "common_kwargs" in defaults
            and "common_kwargs" in self.ctx.get_merged_mm_kwargs(kwargs)
        ):
            # Transformers 5.18 merges common_kwargs into class defaults in place.
            request_kwargs = new_class(
                "RequestKwargs", (processor.valid_processor_kwargs,)
            )
            request_kwargs._defaults = deepcopy(defaults)
            processor = copy(processor)
            processor.valid_processor_kwargs = cast(Any, request_kwargs)
        return processor

    def get_feature_extractor(
        self, **kwargs: object
    ) -> WhisperFeatureExtractor | Qwen3ASRFeatureExtractor:
        hf_processor = self.get_hf_processor(**kwargs)
        feature_extractor = hf_processor.feature_extractor
        assert isinstance(
            feature_extractor, (WhisperFeatureExtractor, Qwen3ASRFeatureExtractor)
        )
        return feature_extractor

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": None}

    def get_data_parser(self) -> MultiModalDataParser:
        feature_extractor = self.get_feature_extractor()
        return Qwen3ASRMultiModalDataParser(
            target_sr=feature_extractor.sampling_rate,
            expected_hidden_size=self._get_expected_hidden_size(),
        )


class Qwen3ASRDummyInputsBuilder(BaseDummyInputsBuilder[Qwen3ASRProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_audios = mm_counts.get("audio", 0)

        hf_processor = self.info.get_hf_processor()
        audio_token = hf_processor.audio_token

        return audio_token * num_audios

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        feature_extractor = self.info.get_feature_extractor()

        target_audio_length = (
            min(
                feature_extractor.chunk_length,
                30,
            )
            * feature_extractor.sampling_rate
        )

        return {
            "audio": self._get_dummy_audios(
                length=target_audio_length,
                num_audios=mm_counts.get("audio", 0),
                overrides=mm_options.get("audio"),
            ),
        }


def _qwen3asr_field_config(hf_inputs: Mapping[str, torch.Tensor]):
    audio_feature_lengths = hf_inputs.get("audio_feature_lengths", torch.empty((0,)))
    return dict(
        input_audio_features=MultiModalFieldConfig.flat_from_sizes(
            "audio", audio_feature_lengths, dim=1
        ),
        feature_attention_mask=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        audio_feature_lengths=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
    )


class Qwen3ASRMultiModalDataParser(MultiModalDataParser):
    def _parse_audio_data(
        self,
        data: dict[str, torch.Tensor] | ModalityData[AudioItem],
    ) -> ModalityDataItems[Any, Any] | None:
        if isinstance(data, dict):
            return DictEmbeddingItems(
                data,
                modality="audio",
                required_fields={"input_audio_features", "audio_feature_lengths"},
                fields_factory=_qwen3asr_field_config,
            )

        return super()._parse_audio_data(data)


class Qwen3ASRMultiModalProcessor(
    BaseMultiModalProcessor[Qwen3ASRProcessingInfo],
):
    def apply(
        self, inputs: ProcessorInputs, timing_ctx: TimingContext
    ) -> MultiModalInput:
        inputs, lengths = prepare_audio_budget_inputs(self.info, inputs, timing_ctx)
        if lengths:
            self._validate_audio_preprocessing_budget(
                lengths,
                {"truncation": False, **inputs.hf_processor_mm_kwargs},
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
        padding = options.get("padding")
        max_length, pad_multiple = audio_padding(options, extractor.n_samples)
        n_window = 0
        if isinstance(extractor, Qwen3ASRFeatureExtractor):
            n_window = audio_int_option(options, "n_window", extractor.n_window)

        bins = extractor.n_fft // 2 + 1
        fixed_bytes = (extractor.n_fft + bins * extractor.feature_size) * 4
        retained_bytes = sum(lengths) * 4
        postprocess_bytes = 0
        extraction_peak = 0
        for samples in lengths:
            # Each clip is its own batch for longest padding.
            valid_samples = max(samples, getattr(extractor, "min_length", 0))
            if options.get("truncation"):
                valid_samples = min(valid_samples, max_length)
            padded_samples = valid_samples
            if padding == "max_length":
                padded_samples = max(valid_samples, max_length)
            elif padding in (True, "longest"):
                padded_samples = round_up(valid_samples, pad_multiple)
            frames = padded_samples // extractor.hop_length
            valid_frames = min(frames, cdiv(valid_samples, extractor.hop_length))
            mel_frames = frames
            if n_window > 0:
                mel_frames = round_up(frames, 2 * n_window)
            mel_bytes = frames * extractor.feature_size * 4
            feature_bytes = mel_frames * extractor.feature_size * 4
            spectrum_values = (frames + 1) * bins
            # Scaling holds the complex STFT, power and four unpadded Mel tensors.
            scratch_bytes = max(
                spectrum_values * 20,  # Complex magnitude and its temporary copy
                spectrum_values * 12 + 4 * mel_bytes,
                mel_bytes + feature_bytes + mel_frames * 4,
            )
            extraction_peak = max(
                extraction_peak, retained_bytes + padded_samples * 8 + scratch_bytes
            )
            # Downsampled masks retain the int32 sample buffer unless padded.
            mask_samples = padded_samples if mel_frames == frames else mel_frames
            retained_bytes += mask_samples * 4 + feature_bytes
            # Masked copies and the concatenated output exclude padding.
            postprocess_bytes += 2 * valid_frames * extractor.feature_size * 4

        if (
            fixed_bytes + max(extraction_peak, retained_bytes + postprocess_bytes)
            > limit
        ):
            raise VLLMValidationError(
                "Qwen3-ASR audio preprocessing exceeds "
                f"VLLM_MAX_MEDIA_PREPROCESSING_BYTES={limit}.",
                parameter="audio",
            )

    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        audios = hf_data.get("audio")
        if not audios:
            return BatchFeature()
        assert isinstance(audios, list)
        self._validate_audio_preprocessing_budget(audio_lengths(audios), hf_kwargs)

        if len(audios) == 1:
            return super()._call_hf_processor(hf_data, hf_kwargs)

        # HF requires one text per audio, and batch padding changes clip features.
        # Keep clips independent so partial cache hits cannot change their inputs.
        text = self._get_hf_mm_text({"audio": 1})
        outputs: dict[str, list[torch.Tensor]] = {
            "input_features": [],
            "input_features_mask": [],
        }
        for audio in audios:
            processed = super()._call_hf_processor(
                dict(hf_data, text=text, audio=audio), hf_kwargs
            )
            for key, values in outputs.items():
                values.append(processed[key][0])

        return BatchFeature(outputs)

    def _postprocess_hf_mm_data(
        self,
        mm_data: Mapping[str, object],
        hf_processor_mm_kwargs: Mapping[str, object],
        processed_data: BatchFeature,
    ) -> BatchFeature:
        if "input_features" not in processed_data:
            return processed_data

        features = processed_data.pop("input_features")
        masks = processed_data.pop("input_features_mask")
        processed_data["input_audio_features"] = torch.cat(
            [feature[:, mask.bool()] for feature, mask in zip(features, masks)], dim=1
        )
        processed_data["feature_attention_mask"] = masks
        processed_data["audio_feature_lengths"] = torch.stack(
            [mask.sum() for mask in masks]
        )
        return processed_data

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return _qwen3asr_field_config(hf_inputs)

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
        if modality != "audio":
            return

        if metadata_only and allow_metadata_only and "input_audio_features" not in item:
            return

        features_elem = item.get("input_audio_features")
        lengths_elem = item.get("audio_feature_lengths")
        if features_elem is None or lengths_elem is None:
            raise ValueError(
                "Audio features require input_audio_features and audio_feature_lengths"
            )

        if (
            not isinstance(lengths_elem.field, MultiModalBatchedField)
            or not isinstance(lengths := lengths_elem.data, torch.Tensor)
            or lengths.shape != ()
            or lengths.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "audio_feature_lengths must be a batched scalar integer tensor"
            )

        feature_length = int(lengths.item())
        if feature_length <= 0:
            raise ValueError("audio_feature_lengths must be positive")

        expected_embeds = int(
            _get_feat_extract_output_lengths(
                torch.tensor(feature_length, dtype=torch.int64)
            ).item()
        )
        if placeholder_length != expected_embeds:
            raise ValueError(
                "audio_feature_lengths does not match the audio placeholder length"
            )

        if (
            not isinstance(features := features_elem.data, torch.Tensor)
            or features.ndim != 2
            or not torch.is_floating_point(features)
        ):
            raise ValueError("input_audio_features must be a 2D floating-point tensor")

        expected_mel_bins = self.info.get_hf_config().audio_config.num_mel_bins
        if features.shape[0] != expected_mel_bins:
            raise ValueError(
                f"input_audio_features must have {expected_mel_bins} mel bins"
            )

        if isinstance(features_elem.field, MultiModalFlatField):
            if features_elem.field.dim != 1:
                raise ValueError("Flat input_audio_features must use dim=1")
            if features.shape[1] != feature_length:
                raise ValueError(
                    "input_audio_features length must match audio_feature_lengths"
                )
        elif isinstance(features_elem.field, MultiModalBatchedField):
            if features.shape[1] < feature_length:
                raise ValueError(
                    "input_audio_features padded length must cover "
                    "audio_feature_lengths"
                )
        else:
            raise ValueError(
                "input_audio_features must use a flat (dim=1) or batched field"
            )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        tokenizer = self.info.get_tokenizer()
        vocab = tokenizer.get_vocab()

        audio_token = processor.audio_token
        audio_token_id = vocab[audio_token]

        out_mm_data = out_mm_kwargs.get_data()
        audio_feature_lengths = out_mm_data.get("audio_feature_lengths")
        feature_attention_mask = out_mm_data.get("feature_attention_mask")
        if audio_feature_lengths is None and feature_attention_mask is None:
            audio_output_lengths = []
        elif audio_feature_lengths is not None:
            audio_output_lens = _get_feat_extract_output_lengths(audio_feature_lengths)
            audio_output_lengths = audio_output_lens.tolist()
        elif feature_attention_mask is not None:
            assert isinstance(feature_attention_mask, torch.Tensor)
            audio_output_lens = _get_feat_extract_output_lengths(
                feature_attention_mask.sum(-1)
            )
            audio_output_lengths = audio_output_lens.tolist()

        def get_replacement_qwen2_audio(item_idx: int):
            num_features = audio_output_lengths[item_idx]
            if num_features == 0:
                audios = mm_items.get_items("audio", AudioProcessorItems)
                audio = audios.get(item_idx)
                assert audio is not None
                raise ValueError(
                    f"The audio {audio} (len={len(audio)}) is too short "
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
            ),
        ]


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3ASRMultiModalProcessor,
    info=Qwen3ASRProcessingInfo,
    dummy_inputs=Qwen3ASRDummyInputsBuilder,
)
class Qwen3ASRForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsPP,
    SupportsMRoPE,
    SupportsTranscription,
    SupportsLoRA,
    SupportsEagle3,
    Qwen3OmniMoeAudioEncoderCudaGraphMixin,
):
    # LoRA support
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

    supported_languages = ISO639_1_SUPPORTED_LANGS
    supports_tower_connector_lora = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "thinker.lm_head.": "language_model.lm_head.",
            "thinker.model.": "language_model.model.",
            "thinker.": "",
            # HF format mapper
            "model.audio_tower.": "audio_tower.",
            "model.language_model.": "language_model.model.",
            "model.multi_modal_projector.linear_1.": "audio_tower.proj1.",
            "model.multi_modal_projector.linear_2.": "audio_tower.proj2.",
            "talker.": None,
            "code2wav.": None,
        }
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return "<|audio_start|><|audio_pad|><|audio_end|>"

        raise ValueError("Only audio modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.vllm_config = vllm_config  # needed for torch compile forward context
        config: Qwen3ASRConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        self.config = config
        self.multimodal_config = multimodal_config
        self.quant_config = quant_config

        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_tower = Qwen3OmniMoeAudioEncoder(
                config.audio_config,
                prefix=maybe_prefix(prefix, "audio_tower"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3ForCausalLM(
                vllm_config=vllm_config.with_hf_config(
                    config.text_config, architectures=["Qwen3ForCausalLM"]
                ),
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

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

    def _parse_and_validate_multimodal_inputs(self, **kwargs: object) -> dict:
        mm_input_by_modality = {}

        # Preserve the order of modalities if there are multiple of them
        # from the order of kwargs.
        for input_key in kwargs:
            if (
                input_key in ("input_audio_features")
                and "audio" not in mm_input_by_modality
            ):
                mm_input_by_modality["audio"] = self._parse_and_validate_audio_input(
                    **kwargs
                )
        return mm_input_by_modality

    def _process_audio_input(
        self,
        audio_input: Qwen2_5OmniAudioFeatureInputs,
    ) -> torch.Tensor:
        input_features = audio_input["input_features"]
        # keep_on_cpu, so the lengths below are host values.
        audio_feature_lengths = audio_input["audio_feature_lengths"]
        audio_output_lengths = _get_feat_extract_output_lengths(audio_feature_lengths)

        audio_features = self.audio_tower(
            input_features.to(self.audio_tower.dtype),
            feature_lens=audio_feature_lengths,
            aftercnn_lens=audio_output_lengths,
        )
        return audio_features.split(audio_output_lengths.tolist())

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings | None:
        mm_input_by_modality = self._parse_and_validate_multimodal_inputs(**kwargs)
        if not mm_input_by_modality:
            return []

        # The result multimodal_embeddings is tuple of tensors, with each
        # tensor correspoending to a multimodal data item (image or video).
        multimodal_embeddings: tuple[torch.Tensor, ...] = ()

        # NOTE: It is important to iterate over the keys in this dictionary
        # to preserve the order of the modalities.
        for modality in mm_input_by_modality:
            multimodal_input = mm_input_by_modality[modality]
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
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )

        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

        return inputs_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None

        hidden_states = self.language_model.model(
            input_ids,
            positions,
            intermediate_tensors,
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
        loaded_weights = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

        return loaded_weights

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        seq_len = len(input_tokens)

        if not mm_features:
            # No audio features, just return linear positions
            llm_positions = (
                torch.arange(seq_len, dtype=torch.long).view(1, -1).expand(3, -1)
            )
            return llm_positions.clone(), 0

        llm_pos_ids_list: list[torch.Tensor] = []
        st = 0

        for mm_feature in sorted(mm_features, key=lambda f: f.mm_position.offset):
            offset = mm_feature.mm_position.offset

            # The placeholder already contains one token per audio embedding.
            # Use its length so M-RoPE can be reconstructed even when a covered
            # prefix no longer carries the audio processor tensors.
            audio_len = mm_feature.mm_position.length

            # Text segment before audio (includes audio_start token)
            text_len = offset - st
            st_idx = llm_pos_ids_list[-1].max() + 1 if llm_pos_ids_list else 0
            text_positions = (
                torch.arange(text_len, dtype=torch.long).view(1, -1).expand(3, -1)
                + st_idx
            )
            llm_pos_ids_list.append(text_positions)
            st_idx = st_idx + text_len

            # Audio token segment
            audio_positions = (
                torch.arange(audio_len, dtype=torch.long).view(1, -1).expand(3, -1)
                + st_idx
            )
            llm_pos_ids_list.append(audio_positions)

            st = offset + audio_len

        # Handle remaining text (includes audio_end and any trailing text)
        if st < seq_len:
            st_idx = llm_pos_ids_list[-1].max() + 1 if llm_pos_ids_list else 0
            text_len = seq_len - st
            final_text_positions = (
                torch.arange(text_len, dtype=torch.long).view(1, -1).expand(3, -1)
                + st_idx
            )
            llm_pos_ids_list.append(final_text_positions)

        llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
        if llm_positions.shape[1] != seq_len:
            raise RuntimeError("Position ids length mismatch with input ids length")

        mrope_position_delta = (llm_positions.max() + 1 - seq_len).item()
        return llm_positions, mrope_position_delta

    def get_mm_mapping(self) -> MultiModelKeys:
        """Get the module prefix in multimodal models."""
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            tower_model=["audio_tower."],
        )

    def get_mm_lora_token_counts(
        self,
        *,
        modality: str,
        mm_kwargs: MultiModalKwargsItem | None,
        num_mm_embeds: int,
    ) -> tuple[int, int | None]:
        del modality, mm_kwargs
        # For Qwen3-ASR, the audio tower produces one embedding per audio
        # placeholder token inserted into the prompt (no additional
        # merge/downsample step like vision towers). Therefore, the encoder
        # token budget is identity.
        return num_mm_embeds, None

    @classmethod
    def get_speech_to_text_config(
        cls, model_config: ModelConfig, task_type: str
    ) -> SpeechToTextConfig:
        processor = cached_processor_from_config(model_config)
        feature_extractor: WhisperFeatureExtractor = processor.feature_extractor
        return SpeechToTextConfig(
            max_audio_clip_s=feature_extractor.chunk_length,
            sample_rate=feature_extractor.sampling_rate,
        )

    @classmethod
    def get_generation_prompt(cls, stt_params: SpeechToTextParams) -> PromptType:
        """Get the generation prompt to be used for transcription requests.

        Matches the official Qwen3-ASR SDK prompt format. The `system` turn
        is only emitted when the caller supplied a `prompt`, mirroring the
        SDK's `_build_messages` (which omits the system role when context is
        empty) and preserving the prior no-prompt behavior:

          [system: {context}]                         # only when prompt given
          user: {audio}
          assistant: [language {Lang}<asr_text>]      # when language is forced
        """
        audio = stt_params.audio
        model_config = stt_params.model_config
        language = stt_params.language
        task_type = stt_params.task_type
        request_prompt = stt_params.request_prompt
        to_language = stt_params.to_language

        tokenizer = cached_tokenizer_from_config(model_config)
        audio_placeholder = cls.get_placeholder_str("audio", 0)

        if task_type not in ("transcribe", "translate"):
            raise ValueError(
                f"Unsupported task_type '{task_type}'. "
                "Supported task types are 'transcribe' and 'translate'."
            )

        context = _sanitize_transcription_user_text(request_prompt)
        system_turn = f"<|im_start|>system\n{context}<|im_end|>\n" if context else ""

        prompt = (
            f"{system_turn}"
            f"<|im_start|>user\n{audio_placeholder}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        lang_code = to_language if task_type == "translate" else language
        if lang_code is not None:
            full_lang_name = cls.supported_languages.get(lang_code, lang_code)
            prompt += f"language {full_lang_name}{_ASR_TEXT_TAG}"

        prompt_token_ids = cached_encode(tokenizer, prompt)

        return TokensPrompt(
            prompt_token_ids=prompt_token_ids,
            multi_modal_data={"audio": audio},
        )

    @classmethod
    def post_process_output(cls, text: str, model_config: ModelConfig) -> str:
        """Post-process Qwen3-ASR raw output to extract clean transcription.

        The model outputs in format: "language {lang}<asr_text>{transcription}"
        This method strips the language prefix and asr_text tags.
        """
        return _post_process_qwen3_asr_output(text)

    @classmethod
    def get_streaming_post_processor_cls(
        cls,
    ) -> type[StreamingTranscriptionPostProcessor]:
        return Qwen3ASRStreamingPostProcessor
