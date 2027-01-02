# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Jais-ASR model: Qwen3-Omni audio encoder + K2-Horizon decoder."""

import math
from collections.abc import Iterable, Mapping, Sequence

import regex as re
import torch
from torch import nn
from transformers import PreTrainedConfig
from transformers.activations import ACT2FN
from transformers.feature_extraction_utils import BatchFeature

from vllm.config import ModelConfig, SpeechToTextConfig, VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.inputs import MultiModalDataDict, PromptType, TokensPrompt
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems, MultiModalDataParser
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

from .interfaces import (
    MultiModalEmbeddings,
    StreamingTranscriptionPostProcessor,
    SupportsMultiModal,
    SupportsPP,
    SupportsTranscription,
)
from .qwen3_asr import _get_feat_extract_output_lengths
from .qwen3_omni_moe_thinker import Qwen3OmniMoeAudioEncoder
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)

_AUDIO_TOKEN = "<|ifm|audio|>"
_SAMPLE_RATE = 16_000
# Transcripts are sensitive to the resampler; this matches the HF processor.
_RESAMPLE_METHOD = "soxr"
# The model drops words on longer segments.
_MAX_CLIP_S = 30

# Output starts with a language/dialect tag (`[en]`, `[EG]`) or `[IFM-NoTranscript]`.
_TAG = re.compile(r"\s*\[([^\]\n]{0,64})\]\s*")
_PARTIAL_TAG = re.compile(r"\s*(\[[^\]\n]{0,64})?")
_NO_TRANSCRIPT_PREFIX = "IFM"
# User-supplied `prompt` must not inject control tokens such as `<|ifm|im_end|>`.
_CONTROL_TOKEN = re.compile(r"<[^<>\s]*>")


def _strip_tag(text: str) -> str:
    if (tag := _TAG.match(text)) is None:
        return text.lstrip()
    return "" if tag[1].startswith(_NO_TRANSCRIPT_PREFIX) else text[tag.end() :]


def _strip_control_tokens(text: str) -> str:
    # Repeat, since removing a nested token can form a new one.
    while (stripped := _CONTROL_TOKEN.sub("", text)) != text:
        text = stripped
    return text


class JaisASRStreamingPostProcessor(StreamingTranscriptionPostProcessor):
    def __init__(self) -> None:
        self.raw_text = ""
        self.num_emitted = 0

    def process_delta(self, text_delta: str, finished: bool) -> str:
        self.raw_text += text_delta
        if not finished and _PARTIAL_TAG.fullmatch(self.raw_text):
            return ""

        text = _strip_tag(self.raw_text)
        new_text = text[self.num_emitted :]
        self.num_emitted = len(text)
        return new_text


class JaisASRProcessingInfo(BaseProcessingInfo):
    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": None}

    def get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(
            target_sr=_SAMPLE_RATE,
            target_channels=1,
            audio_resample_method=_RESAMPLE_METHOD,
        )


class JaisASRDummyInputsBuilder(BaseDummyInputsBuilder[JaisASRProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return _AUDIO_TOKEN * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        return {
            "audio": self._get_dummy_audios(
                length=_MAX_CLIP_S * _SAMPLE_RATE,
                num_audios=mm_counts.get("audio", 0),
                overrides=mm_options.get("audio"),
            )
        }


class JaisASRMultiModalProcessor(BaseMultiModalProcessor[JaisASRProcessingInfo]):
    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def _postprocess_hf_mm_data(
        self,
        mm_data: Mapping[str, object],
        hf_processor_mm_kwargs: Mapping[str, object],
        processed_data: BatchFeature,
    ) -> BatchFeature:
        if "input_features" in processed_data:
            # Drop the padding, which depends on the other clips in the request.
            mask = processed_data.pop("feature_attention_mask")
            features = processed_data["input_features"].transpose(1, 2)
            processed_data["input_features"] = features[mask.bool()].T
            processed_data["audio_feature_lengths"] = mask.sum(-1)
        return processed_data

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        lengths = hf_inputs.get("audio_feature_lengths", torch.empty((0,)))
        return {
            "input_features": MultiModalFieldConfig.flat_from_sizes(
                "audio", lengths, dim=1
            ),
            "audio_feature_lengths": MultiModalFieldConfig.batched(
                "audio", keep_on_cpu=True
            ),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        config = self.info.get_hf_config()
        audio_token_id = config.audio_token_id

        def get_replacement(item_idx: int) -> PromptUpdateDetails:
            feature_length = out_mm_kwargs["audio"][item_idx].get_data()[
                "audio_feature_lengths"
            ]
            num_tokens = int(_get_feat_extract_output_lengths(feature_length))
            return PromptUpdateDetails.select_token_id(
                [
                    config.audio_start_token_id,
                    *[audio_token_id] * num_tokens,
                    config.audio_end_token_id,
                ],
                embed_token_id=audio_token_id,
            )

        return [
            PromptReplacement(
                modality="audio",
                target=[audio_token_id],
                replacement=get_replacement,
            )
        ]


class JaisASRProjector(nn.Module):
    def __init__(self, config: PreTrainedConfig) -> None:
        super().__init__()
        input_size = config.audio_config.output_dim
        hidden_size = config.text_config.hidden_size
        self.norm = nn.LayerNorm(input_size)
        self.linear_1 = nn.Linear(input_size, hidden_size)
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(self.norm(audio_features))))


@MULTIMODAL_REGISTRY.register_processor(
    JaisASRMultiModalProcessor,
    info=JaisASRProcessingInfo,
    dummy_inputs=JaisASRDummyInputsBuilder,
)
class JaisASRForConditionalGeneration(
    nn.Module, SupportsMultiModal, SupportsPP, SupportsTranscription
):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    supported_languages = {
        "ar": "Arabic",
        "en": "English",
        "es": "Spanish",
        "fr": "French",
        "it": "Italian",
    }

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.audio_tower.": "audio_tower.",
            "model.embed_audio.": "embed_audio.",
            "model.language_model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
        }
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return _AUDIO_TOKEN

        raise ValueError("Only audio modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config

        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_tower = Qwen3OmniMoeAudioEncoder(
                config.audio_config, prefix=maybe_prefix(prefix, "audio_tower")
            )
            self.embed_audio = JaisASRProjector(config)

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                architectures=["K2HorizonForCausalLM"],
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        input_features = kwargs.get("input_features")
        if input_features is None:
            return []
        feature_lengths = kwargs["audio_feature_lengths"]
        assert isinstance(input_features, torch.Tensor)
        assert isinstance(feature_lengths, torch.Tensor)

        output_lengths = _get_feat_extract_output_lengths(feature_lengths)
        audio_features = self.audio_tower(
            input_features.to(self.audio_tower.dtype),
            feature_lens=feature_lengths,
            aftercnn_lens=output_lengths,
        )
        return self.embed_audio(audio_features).split(output_lengths.tolist())

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    @classmethod
    def get_speech_to_text_config(
        cls, model_config: ModelConfig, task_type: str
    ) -> SpeechToTextConfig:
        return SpeechToTextConfig(
            max_audio_clip_s=_MAX_CLIP_S,
            sample_rate=_SAMPLE_RATE,
            audio_resample_method=_RESAMPLE_METHOD,
        )

    @classmethod
    def get_num_audio_tokens(
        cls,
        audio_duration_s: float,
        stt_config: SpeechToTextConfig,
        model_config: ModelConfig,
    ) -> int | None:
        # The encoder emits 13 tokens per second of audio.
        return math.ceil(audio_duration_s * 13)

    @classmethod
    def get_generation_prompt(cls, stt_params: SpeechToTextParams) -> PromptType:
        """Render the chat template, forcing the language tag when it is unambiguous.

        `ar` covers 20 dialect tags, so the model still picks the tag itself.
        """
        if stt_params.task_type != "transcribe":
            raise ValueError("Jais-ASR only supports the 'transcribe' task.")

        system = _strip_control_tokens(stt_params.request_prompt)
        language = stt_params.language
        force_tag = language in cls.supported_languages and language != "ar"
        prompt = (
            "<|ifm|begin_of_text|>"
            + (f"<|ifm|im_start|>system\n{system}<|ifm|im_end|>" if system else "")
            + f"<|ifm|im_start|>user\n{_AUDIO_TOKEN}<|ifm|im_end|>"
            + "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>"
            + (f"[{language}]" if force_tag else "")
        )
        tokenizer = cached_tokenizer_from_config(stt_params.model_config)
        return TokensPrompt(
            prompt_token_ids=cached_encode(tokenizer, prompt, add_special_tokens=False),
            multi_modal_data={"audio": stt_params.audio},
        )

    @classmethod
    def post_process_output(cls, text: str, model_config: ModelConfig) -> str:
        return _strip_tag(text)

    @classmethod
    def get_streaming_post_processor_cls(
        cls,
    ) -> type[StreamingTranscriptionPostProcessor]:
        return JaisASRStreamingPostProcessor
