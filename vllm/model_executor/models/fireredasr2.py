# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Annotated, Any, cast

import torch
import torch.nn.functional as F
from torch import nn
from transformers import (
    BatchFeature,
    Qwen2Config,
)

from vllm.config import ModelConfig, SpeechToTextConfig, VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.inputs import MultiModalDataDict, PromptType
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import _ACTIVATION_REGISTRY
from vllm.model_executor.layers.linear import (
    ReplicatedLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.whisper_utils import (
    ISO639_1_SUPPORTED_LANGS,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.multimodal.processing.processor import HFMultiModalInputs
from vllm.transformers_utils.processor import cached_processor_from_config
from vllm.transformers_utils.processors.fireredasr2 import (
    FireRedASR2FeatureExtractor,
)
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.v1.worker.encoder_cudagraph_defs import (
    ENCODER_CUDAGRAPH_AXIS_KEYS_KWARG,
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphPathConfig,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)

from .conformer_encoder import ConformerEncoder
from .interfaces import (
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsEncoderCudaGraph,
    SupportsMultiModal,
    SupportsTranscription,
    _require_is_multimodal,
)
from .qwen3 import Qwen3ForCausalLM
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    init_vllm_registered_model,
    maybe_prefix,
)

logger = init_logger(__name__)


class FireRedASR2AudioInputs(TensorSchema):
    """Dimensions:
    - b: Batch size
    - t: Time frames (varies per audio)
    - nmb: Number of mel bins
    """

    input_features: Annotated[
        list[torch.Tensor] | None,
        TensorShape("b", "t", "nmb", dynamic_dims={"t"}),
    ]
    speech_lengths: Annotated[
        list[torch.Tensor] | None,
        TensorShape("b"),
    ]
    fake_token_lengths: Annotated[
        list[torch.Tensor] | None,
        TensorShape("b"),
    ]


class FireRedASR2Adapter(nn.Module):
    def __init__(self, encoder_dim: int, llm_dim: int, downsample_rate: int = 2):
        super().__init__()
        self.ds = downsample_rate
        self.linear1 = ReplicatedLinear(
            input_size=encoder_dim * downsample_rate,
            output_size=llm_dim,
            bias=True,
        )
        self.relu = _ACTIVATION_REGISTRY["relu"]
        self.linear2 = ReplicatedLinear(
            input_size=llm_dim,
            output_size=llm_dim,
            bias=True,
        )

    def forward(self, x, x_lens):
        batch_size, seq_len, feat_dim = x.size()
        num_frames_to_discard = seq_len % self.ds
        if num_frames_to_discard > 0:
            x = x[:, :-num_frames_to_discard, :]
        seq_len = x.size(1)

        x = x.contiguous()
        x = x.view(batch_size, seq_len // self.ds, feat_dim * self.ds)

        x, _ = self.linear1(x)
        x = self.relu(x)
        x, _ = self.linear2(x)

        new_x_lens = torch.clamp(x_lens, max=seq_len) // self.ds
        return x, new_x_lens


class FireRedASR2Encoder(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
    ):
        super().__init__()
        self.audio_encoder = ConformerEncoder(
            **vllm_config.model_config.hf_config.audio_encoder_conf
        )


class FireRedASR2Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.encoder = FireRedASR2Encoder(
            vllm_config=vllm_config,
        )
        encoder_dim = self.encoder.audio_encoder.odim
        llm_dim = vllm_config.model_config.hf_config.hidden_size
        self.encoder_projector = FireRedASR2Adapter(
            encoder_dim,
            llm_dim,
            vllm_config.model_config.hf_config.encoder_downsample_rate,
        )

        self.decoder = init_vllm_registered_model(
            vllm_config,
            prefix=maybe_prefix(prefix, "decoder"),
            architectures=["Qwen2ForCausalLM"],
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        decoder_outputs = self.decoder(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
        )
        return decoder_outputs

    def get_encoder_outputs(
        self,
        speech: torch.Tensor | list[torch.Tensor] | None,
        speech_lengths: torch.Tensor | list[torch.Tensor] | None,
    ) -> torch.Tensor | None:
        encoder_outs, enc_lengths, enc_mask = self.encoder.audio_encoder(
            speech, speech_lengths
        )
        speech_features, speech_lens = self.encoder_projector(encoder_outs, enc_lengths)
        return speech_features


class FireRedASR2ProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> Qwen2Config:
        return self.ctx.get_hf_config(Qwen2Config)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": 1}

    def get_feature_extractor(self, **kwargs: object) -> FireRedASR2FeatureExtractor:
        hf_processor = self.get_hf_processor(**kwargs)
        feature_extractor = hf_processor.feature_extractor
        assert isinstance(feature_extractor, FireRedASR2FeatureExtractor)
        return feature_extractor

    def get_data_parser(self) -> MultiModalDataParser:
        feature_extractor = self.get_feature_extractor()
        return MultiModalDataParser(
            target_sr=feature_extractor.sampling_rate,
            target_channels=self.get_target_channels(),
        )

    def get_target_channels(self) -> int:
        return 1


class FireRedASR2DummyInputsBuilder(BaseDummyInputsBuilder[FireRedASR2ProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_audios = mm_counts.get("audio", 0)

        return "<|AUDIO|>" * num_audios

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        feature_extractor = self.info.get_feature_extractor()

        sampling_rate = feature_extractor.sampling_rate
        audio_len = feature_extractor.chunk_length * sampling_rate

        ret = {
            "audio": self._get_dummy_audios(
                length=audio_len,
                num_audios=mm_counts.get("audio", 0),
                overrides=mm_options.get("audio"),
            )
        }
        return ret


class FireRedASR2MultiModalProcessor(
    BaseMultiModalProcessor[FireRedASR2ProcessingInfo]
):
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
            )
        )

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return dict(
            input_features=MultiModalFieldConfig.batched("audio"),
            speech_lengths=MultiModalFieldConfig.batched("audio"),
            fake_token_lengths=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        tokenizer = self.info.get_tokenizer()
        vocab = tokenizer.get_vocab()

        audio_token = getattr(processor, "audio_token", "<|AUDIO|>")

        audio_token_id = vocab[audio_token]

        out_mm_data = out_mm_kwargs.get_data()

        fake_token_lengths = out_mm_data.get("fake_token_lengths")

        if fake_token_lengths is None:
            audio_output_lengths = []
        else:
            assert isinstance(fake_token_lengths, torch.Tensor)

            audio_output_lengths = fake_token_lengths.tolist()

        def get_replacement_fireredasr2_audio(item_idx: int):
            num_features = audio_output_lengths[item_idx]

            audio_tokens = [audio_token_id] * int(num_features)

            return PromptUpdateDetails.select_token_id(
                audio_tokens,
                embed_token_id=audio_token_id,
            )

        return [
            PromptReplacement(
                modality="audio",
                target=[audio_token_id],
                replacement=get_replacement_fireredasr2_audio,
            )
        ]


# Frame buckets (10 ms fbank frames) for encoder CUDA graphs, up to 10.24 s.
# Batches with longer audio run eagerly: the encoder is launch bound on short
# audio, while graph memory grows with the square of the frame count.
_ENCODER_CUDAGRAPH_FRAME_BUCKETS = (128, 256, 384, 512, 640, 768, 896, 1024)
# Largest captured batch unless encoder_cudagraph_max_vision_items_per_batch
# is set.
_ENCODER_CUDAGRAPH_DEFAULT_MAX_ITEMS = 8


def _copy_into_zeroed_prefix(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Zero a capture buffer and copy `src` into its leading corner.

    Replay batches are smaller than the captured batch and frame buckets in
    both dimensions, so a copy along dim 0 only is not enough.
    """
    dst.zero_()
    dst[tuple(slice(0, n) for n in src.shape)].copy_(src)


def _cudagraph_axes(
    max_items: int, max_frames: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(batch size buckets, frame buckets), largest first so that smaller
    captures reuse the graph pool."""
    batch = {1 << i for i in range(max_items.bit_length()) if 1 << i < max_items}
    frames = {b for b in _ENCODER_CUDAGRAPH_FRAME_BUCKETS if b < max_frames}
    frames.add(min(max_frames, _ENCODER_CUDAGRAPH_FRAME_BUCKETS[-1]))
    return (
        tuple(sorted(batch | {max_items}, reverse=True)),
        tuple(sorted(frames, reverse=True)),
    )


def _cudagraph_axis_keys(
    axes: tuple[tuple[int, ...], ...], num_items: int, num_frames: int
) -> tuple[int | None, ...]:
    """The smallest bucket per axis that holds the batch. None when no bucket
    does: no graph matches and the batch runs eagerly."""
    return tuple(
        min((b for b in axis if b >= n), default=None)
        for axis, n in zip(axes, (num_items, num_frames))
    )


def _subsampled_frames(num_frames: int, context: int) -> int:
    # Conv2dSubsampling (two 3x3 convs, stride 2) on the input padded by
    # context - 1 frames.
    t = num_frames + context - 1
    return ((t - 3) // 2 + 1 - 3) // 2 + 1


class FireRedASR2EncoderCudaGraphMixin(SupportsEncoderCudaGraph):
    """Encoder CUDA graph support for the FireRedASR2 audio tower.

    Features are padded to the longest audio in the batch, so one graph is
    captured per (batch size bucket, frame bucket) and a batch replays the
    smallest graph that holds it. The conv subsampling frontend runs eagerly
    while the replay buffers are prepared. The graph covers the Conformer
    blocks and the adapter, which launch many small kernels.
    """

    model: "FireRedASR2Model"
    config: Any
    _parse_and_validate_audio_input: Any
    _encoder_cudagraph_max_frames: int
    _encoder_cudagraph_max_items: int

    def _audio_encoder(self) -> ConformerEncoder:
        return self.model.encoder.audio_encoder

    def _subsampled_frames(self, num_frames: int) -> int:
        context = self._audio_encoder().input_preprocessor.context
        return _subsampled_frames(num_frames, context)

    def _encoder_cudagraph_axes(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return _cudagraph_axes(
            self._encoder_cudagraph_max_items, self._encoder_cudagraph_max_frames
        )

    def _max_tokens_per_item(self) -> int:
        frames = self._subsampled_frames(self._encoder_cudagraph_axes()[1][0])
        return max(1, frames // self.model.encoder_projector.ds)

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        max_budget = self._max_tokens_per_item() * self._encoder_cudagraph_max_items
        return EncoderCudaGraphConfig(
            modalities=["audio"],
            buffer_keys=["hidden_states", "mask"],
            out_hidden_size=self.config.hidden_size,
            padding_logics={
                "hidden_states": _copy_into_zeroed_prefix,
                "mask": _copy_into_zeroed_prefix,
            },
            # The capture axes size each graph, so one token budget is enough.
            paths={"default": EncoderCudaGraphPathConfig(min_token_budget=max_budget)},
            capture_axes=self._encoder_cudagraph_axes(),
        )

    def get_input_modality(self, mm_kwargs: dict[str, Any]) -> str:
        return "audio"

    def get_max_frames_per_video(self) -> int:
        return 1

    def get_encoder_cudagraph_budget_range(
        self,
        vllm_config: VllmConfig,
    ) -> tuple[int, int]:
        # min / max = the largest captured batch size.
        per_item = self._max_tokens_per_item()
        return per_item, per_item * self._encoder_cudagraph_max_items

    @staticmethod
    def _audio_items(value: Any) -> list[torch.Tensor]:
        if isinstance(value, torch.Tensor):
            return list(value.unbind(0))
        return list(value)

    def get_encoder_cudagraph_item_specs(
        self,
        mm_kwargs: dict[str, Any],
    ) -> list[EncoderItemSpec]:
        # Frame counts come from tensor shapes and token counts from the
        # keep_on_cpu field, so this needs no device sync.
        features = self._audio_items(mm_kwargs["input_features"])
        token_lens = self._audio_items(mm_kwargs["fake_token_lengths"])
        return [
            EncoderItemSpec(input_size=f.shape[0], output_tokens=int(n))
            for f, n in zip(features, token_lens)
        ]

    def select_encoder_cudagraph_items(
        self,
        mm_kwargs: dict[str, Any],
        indices: list[int],
    ) -> dict[str, Any]:
        features = self._audio_items(mm_kwargs["input_features"])
        selected: dict[str, Any] = {"input_features": [features[i] for i in indices]}
        for key in ("speech_lengths", "fake_token_lengths"):
            # Stack per-item views: indexing with a Python list would copy
            # the index list to the device.
            items = self._audio_items(mm_kwargs[key])
            picked = [items[i] for i in indices]
            selected[key] = torch.stack(picked) if picked else picked
        num_frames = max((f.shape[0] for f in selected["input_features"]), default=0)
        selected[ENCODER_CUDAGRAPH_AXIS_KEYS_KWARG] = _cudagraph_axis_keys(
            self._encoder_cudagraph_axes(), len(indices), num_frames
        )
        return selected

    def _batch_audio_features(
        self, mm_kwargs: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        audio_input = self._parse_and_validate_audio_input(**mm_kwargs)
        speech = audio_input["input_features"]
        if isinstance(speech, list):
            # Audios of different lengths are not stacked by the batched field.
            speech = nn.utils.rnn.pad_sequence(speech, batch_first=True)
        speech_lengths = audio_input["speech_lengths"]
        if isinstance(speech_lengths, list):
            speech_lengths = torch.stack(speech_lengths)
        return speech, speech_lengths.to(torch.int32)

    def _encoder_frontend(
        self, mm_kwargs: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Conv subsampling, as in ConformerEncoder.forward."""
        encoder = self._audio_encoder()
        speech, speech_lengths = self._batch_audio_features(mm_kwargs)
        speech = F.pad(
            speech, (0, 0, 0, encoder.input_preprocessor.context - 1), "constant", 0.0
        )
        mask = encoder.padding_position_is_0(speech, speech_lengths)
        hidden_states, _, mask = encoder.input_preprocessor(speech, mask)
        return hidden_states, mask

    def _encoder_blocks(
        self, hidden_states: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Conformer blocks and adapter, as in ConformerEncoder.forward."""
        encoder = self._audio_encoder()
        pos_emb = encoder.positional_encoding(hidden_states)
        for layer in encoder.layer_stack:
            hidden_states = layer(
                hidden_states, pos_emb, slf_attn_mask=mask, pad_mask=mask
            )
        lengths = mask[:, -1, :].sum(dim=-1)
        output, _ = self.model.encoder_projector(hidden_states, lengths)
        return output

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
        assert axis_keys is not None and len(axis_keys) == 2
        num_items, num_frames = cast(tuple[int, int], axis_keys)
        frames = self._subsampled_frames(num_frames)
        hidden_states = torch.zeros(
            num_items, frames, self._audio_encoder().odim, device=device, dtype=dtype
        )
        mask = torch.ones(num_items, 1, frames, device=device, dtype=torch.uint8)
        return EncoderCudaGraphCaptureInputs(
            values={"hidden_states": hidden_states, "mask": mask}
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        hidden_states, mask = self._encoder_frontend(mm_kwargs)
        return EncoderCudaGraphReplayBuffers(
            values={"hidden_states": hidden_states, "mask": mask}
        )

    def encoder_cudagraph_forward(
        self,
        values: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        return self._encoder_blocks(values["hidden_states"], values["mask"])

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        return self._encoder_blocks(*self._encoder_frontend(mm_kwargs))

    def postprocess_encoder_output(
        self,
        outputs: dict[str, torch.Tensor],
        indices: list[int],
        per_item_out_tokens: list[int],
        dest: dict[int, torch.Tensor] | list[torch.Tensor | None],
        clone: bool = False,
        batch_mm_kwargs: dict[str, Any] | None = None,
    ) -> None:
        # The output is [batch, frames, hidden] with one padded row per item,
        # not the flat layout scatter_output_slices expects.
        output = outputs["default"]
        for row, idx in enumerate(indices):
            item = output[row, : per_item_out_tokens[idx]]
            dest[idx] = item.clone() if clone else item


@MULTIMODAL_REGISTRY.register_processor(
    FireRedASR2MultiModalProcessor,
    info=FireRedASR2ProcessingInfo,
    dummy_inputs=FireRedASR2DummyInputsBuilder,
)
class FireRedASR2ForConditionalGeneration(
    nn.Module,
    SupportsTranscription,
    SupportsMultiModal,
    SupportsEagle3,
    FireRedASR2EncoderCudaGraphMixin,
):
    packed_modules_mapping = {
        "self_attn.qkv_proj": [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
        ],
        "encoder_attn.kv_proj": ["encoder_attn.k_proj", "encoder_attn.v_proj"],
    }

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={
            "llm.": "model.decoder.",
            "encoder.": "model.encoder.audio_encoder.",
            "encoder_projector.": "model.encoder_projector.",
            "net.0": "pre_layer_norm",
            "net.1": "linear_expand",
            "net.4": "linear_project",
        },
        orig_to_new_prefix={
            "model.encoder.audio_encoder.positional_encoding.pe": None,
        },
    )

    supports_transcription_only = True
    supports_segment_timestamp = True
    supported_languages = ISO639_1_SUPPORTED_LANGS

    @classmethod
    def validate_language(cls, language: str | None) -> str | None:
        if language is None:
            # TODO language should be optional and can be guessed.
            # For now we default to en. See
            # https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/generation_whisper.py#L1520
            logger.warning(
                "Defaulting to language='en'. If you wish to transcribe "
                "audio in a different language, pass the `language` field "
                "in the TranscriptionRequest."
            )
            language = "en"
        return super().validate_language(language)

    @classmethod
    def get_generation_prompt(
        cls,
        stt_params: SpeechToTextParams,
    ) -> PromptType:
        if stt_params.task_type != "transcribe":
            raise ValueError(
                f'FireRedASR2 only supports "transcribe", got {stt_params.task_type}'
            )
        audio = stt_params.audio
        stt_config = stt_params.stt_config
        language = stt_params.language

        if language is None:
            raise ValueError(
                "Language must be specified when creating the fireredasr2 prompt"
            )

        prompt_str = "<|im_start|>user\n<|AUDIO|>请转写音频为文字<|im_end|>\n<|im_start|>assistant\n"  # noqa: E501
        prompt = {
            "prompt": prompt_str,
            "multi_modal_data": {
                "audio": (audio, stt_config.sample_rate),
            },
        }
        return cast(PromptType, prompt)

    @classmethod
    def get_speech_to_text_config(
        cls, model_config: ModelConfig, task_type: str
    ) -> SpeechToTextConfig:
        processor = cached_processor_from_config(model_config)

        return SpeechToTextConfig(
            max_audio_clip_s=processor.feature_extractor.chunk_length,
            sample_rate=processor.feature_extractor.sampling_rate,
        )

    @classmethod
    def get_num_audio_tokens(
        cls,
        audio_duration_s: float,
        stt_config: SpeechToTextConfig,
        model_config: ModelConfig,
    ) -> int | None:
        processor = cached_processor_from_config(model_config)
        hop_length = processor.feature_extractor.hop_length
        assert hop_length is not None
        return math.ceil(audio_duration_s * stt_config.sample_rate / hop_length)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.dtype = vllm_config.model_config.dtype
        compilation_config = vllm_config.compilation_config
        self._encoder_cudagraph_max_items = (
            compilation_config.encoder_cudagraph_max_vision_items_per_batch
            or _ENCODER_CUDAGRAPH_DEFAULT_MAX_ITEMS
        )
        self._encoder_cudagraph_max_frames = 0
        if compilation_config.cudagraph_mm_encoder:
            processor = cached_processor_from_config(vllm_config.model_config)
            self._encoder_cudagraph_max_frames = processor.feature_extractor.max_length

        with self._mark_composite_model(
            vllm_config,
            language_targets=Qwen3ForCausalLM,
            tower_targets={"audio": (FireRedASR2Encoder, FireRedASR2Adapter)},
        ):
            self.model = FireRedASR2Model(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "model"),
            )

        logit_scale = getattr(config, "logit_scale", 1.0)
        self.logits_processor = LogitsProcessor(config.vocab_size, scale=logit_scale)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        decoder_outputs = self.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
        )
        return decoder_outputs

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        speech, speech_lengths = self._batch_audio_features(kwargs)
        enc_output = self.model.get_encoder_outputs(
            speech=speech, speech_lengths=speech_lengths
        )

        return enc_output

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self.model.decoder.embed_input_ids(input_ids)

        ret = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=_require_is_multimodal(is_multimodal),
        )
        return ret

    def _parse_and_validate_audio_input(
        self, **kwargs: object
    ) -> FireRedASR2AudioInputs:
        input_features = kwargs.pop("input_features", None)
        speech_lengths = kwargs.pop("speech_lengths", None)
        fake_token_lengths = kwargs.pop("fake_token_lengths", None)

        return FireRedASR2AudioInputs(
            input_features=input_features,
            speech_lengths=speech_lengths,
            fake_token_lengths=fake_token_lengths,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.logits_processor(self.model.decoder.lm_head, hidden_states)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)

        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
