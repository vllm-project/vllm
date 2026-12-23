# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# --------------------------------------------------------
# Adapted from
# https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/internvl.py
# under Apache-2.0 License
#     LICENSE is in root directory.
# --------------------------------------------------------

import math
import warnings
from collections.abc import Hashable, Iterable, Mapping, Sequence
from functools import cached_property
from io import BytesIO
from typing import Annotated, Any, Literal, TypeAlias, TypedDict, cast

import torch
import torch.nn as nn
from transformers import BatchFeature, PreTrainedConfig

from vllm import envs
from vllm.config import VllmConfig
from vllm.config.multimodal import (
    MultiModalDummyOptions,
    VideoDummyOptions,
)
from vllm.inputs import MultiModalDataDict, MultiModalInput
from vllm.logger import init_logger
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.model_executor.layers.activation import ReLUSquaredActivation
from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsEncoderCudaGraph,
    SupportsLoRA,
    SupportsMultiModal,
    SupportsMultiModalPruning,
    SupportsReplaySSM,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.parakeet import ParakeetExtractor, ProjectedParakeet
from vllm.model_executor.models.radio import (
    MaskMetadata,
    RadioModel,
    calc_seq_lens,
    radio_config_from_args,
)
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    StageMissingLayer,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)
from vllm.models.nemotron_h import NemotronHForCausalLM
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    AudioItem,
    BatchedTensorInputs,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
    VideoItem,
)
from vllm.multimodal.media.audio import load_audio_pyav
from vllm.multimodal.parse import (
    AudioProcessorItems,
    ImageEmbeddingItems,
    ImageProcessorItems,
    ImageSize,
    MultiModalDataItems,
    MultiModalDataParser,
    VideoProcessorItems,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    ProcessorInputs,
    TimingContext,
)
from vllm.multimodal.processing.processor import (
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    HFMultiModalInputs,
    PromptReplacement,
    PromptUpdate,
    cached_encode,
)
from vllm.multimodal.video_prune.evs import (
    compute_retained_tokens_count,
    compute_retention_mask,
)
from vllm.renderers import TokenizeParams
from vllm.sequence import IntermediateTensors
from vllm.tokenizers import cached_tokenizer_from_config
from vllm.transformers_utils.processors.internvl import get_internvl_target_ratios
from vllm.transformers_utils.processors.nano_nemotron_vl import (
    AUDIO_CONTEXT,
    IMG_CONTEXT,
    IMG_END,
    IMG_START,
    BaseNanoNemotronVLProcessor,
    DynamicResolutionImageTiler,
    NanoNemotronVLProcessor,
    cvcuda_bicubic_resize,
    get_video_target_size_and_feature_size,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.utils.torch_utils import async_tensor_h2d, set_default_torch_dtype
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphPathConfig,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)

from .utils import _merge_multimodal_embeddings

logger = init_logger(__name__)

MAX_AUDIO_LEN_S = 10 * 60  # 10 minutes


class NanoNemotronVLAudioFeatureInputs(TensorSchema):
    """Dimensions:
    - c: Number of audio clips (possibly flattened across audio items)
    - b: Number of original audio items
    - t: Audio feature length
    - f: Feature size (mel bins)
    """

    type: Literal["audio_features"] = "audio_features"
    input_audio_features: Annotated[torch.Tensor, TensorShape("c", "t", "f")]
    feature_attention_mask: Annotated[torch.Tensor, TensorShape("c", "t")]
    audio_num_clips: list[int] | torch.Tensor


class NanoNemotronVLImagePixelInputs(TensorSchema):
    """Dimensions:
    - bn: Batch size * number of images
    - bnp: Batch size * number of images * (1 + num_patches)
    - c: Number of channels (3)
    - h: Height of each image patch
    - w: Width of each image patch
    """

    type: Literal["pixel_values"] = "pixel_values"
    pixel_values_flat: Annotated[torch.Tensor, TensorShape("bnp", 3, "h", "w")]
    num_patches: Annotated[torch.Tensor, TensorShape("bn")]


class NanoNemotronVLImagePixelInputsDynamic(TensorSchema):
    """Dynamic-resolution image inputs.

    pixel_values_flat: `[1, total_patches, 3 * patch_size**2]`.
    imgs_sizes: per-image (height, width) in pixels.
    num_tokens_per_image: per-image number of embedding tokens (post downsample).
    """

    type: Literal["pixel_values_dynamic"] = "pixel_values_dynamic"
    pixel_values_flat: Annotated[torch.Tensor, TensorShape("bn", "np", "pp")]
    imgs_sizes: list[tuple[int, int]]
    num_tokens_per_image: list[int]


class NanoNemotronVLImageEmbeddingInputs(TensorSchema):
    """Dimensions:
    - n: Number of images
    - f: Total image feature size
    - h: Hidden size (must match the hidden size of language model backbone)
    """

    type: Literal["image_embeds"]
    data: Annotated[torch.Tensor | list[torch.Tensor], TensorShape("n", "f", "h")]


NanoNemotronVLImageInputs: TypeAlias = (
    NanoNemotronVLImagePixelInputs
    | NanoNemotronVLImagePixelInputsDynamic
    | NanoNemotronVLImageEmbeddingInputs
)


class NanoNemotronVLVideoPixelInputs(TensorSchema):
    """Dimensions:
    - bvf: Batch size * number of videos * num_frames
    - bn: Batch size * number of videos
    - f: Number of frames
    - c: Number of channels (3)
    - h: Height of each video frame
    - w: Width of each video frame
    """

    type: Literal["pixel_values_videos"]
    pixel_values_flat: Annotated[torch.Tensor, TensorShape("bvf", 3, "h", "w")]
    num_patches: Annotated[torch.Tensor, TensorShape("bn")]
    frames_indices: Annotated[torch.Tensor, TensorShape("bvf")]
    frame_duration_ms: Annotated[torch.Tensor, TensorShape("bn")]


class NanoNemotronVLVideoEmbeddingInputs(TensorSchema):
    """Dimensions:
    - n: Number of videos
    - f: Total video feature size
    - h: Hidden size (must match the hidden size of language model backbone)
    """

    type: Literal["video_embeds"]
    data: Annotated[torch.Tensor | list[torch.Tensor], TensorShape("n", "f", "h")]


NanoNemotronVLVideoInputs: TypeAlias = (
    NanoNemotronVLVideoPixelInputs | NanoNemotronVLVideoEmbeddingInputs
)


class NanoNemotronVLMultiModalInputs(TypedDict, total=False):
    images: NanoNemotronVLImageInputs | None
    videos: NanoNemotronVLVideoInputs | None
    audios: NanoNemotronVLAudioFeatureInputs | None


class NanoNemotronVLProcessingInfo(BaseProcessingInfo):
    def get_hf_processor(self, **kwargs: object) -> NanoNemotronVLProcessor:
        # Not accepted by NanoNemotronVLProcessor.__init__
        kwargs.pop("truncation", None)

        return self.ctx.init_processor(
            NanoNemotronVLProcessor,
            config=self.get_hf_config(),
            tokenizer=self.get_tokenizer(),
            video_token=self.get_video_token(),
            video_pruning_rate=self.get_video_pruning_rate(),
            max_model_len=self.ctx.model_config.max_model_len,
            **kwargs,
        )

    @cached_property
    def is_dynamic_tiler(self) -> bool:
        return BaseNanoNemotronVLProcessor.use_dynamic_resolution(self.get_hf_config())

    @property
    def supports_video(self):
        return True

    @property
    def supports_audio(self) -> bool:
        return self.sound_config is not None

    def get_video_token(self) -> str | None:
        return IMG_CONTEXT

    def get_video_pruning_rate(self) -> float | None:
        return self.ctx.get_mm_config().video_pruning_rate

    @property
    def sound_config(self) -> PreTrainedConfig | None:
        return getattr(self.get_hf_config(), "sound_config", None)

    def get_default_tok_params(self) -> TokenizeParams:
        return super().get_default_tok_params().with_kwargs(add_special_tokens=False)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        image_limit = {"image": None}
        video_limit = {"video": None} if self.supports_video else {}
        audio_limit = {"audio": None} if self.supports_audio else {}
        return {**image_limit, **video_limit, **audio_limit}

    def get_data_parser(self):
        target_sr = None
        target_channels = None
        if self.sound_config:
            target_sr = self.sound_config.sampling_rate
            target_channels = 1

        return MultiModalDataParser(
            video_needs_metadata=True,
            target_sr=target_sr,
            target_channels=target_channels,
            expected_hidden_size=self._get_expected_hidden_size(),
        )

    def get_image_size_with_most_features(self, max_num_tiles: int) -> ImageSize:
        processor = self.get_hf_processor()

        base_size = processor.image_size
        target_ratios = get_internvl_target_ratios(1, max_num_tiles)

        largest_feature_size, largest_feature_pinpoint = 0, None
        for wr, hr in target_ratios:
            width, height = base_size * wr, base_size * hr

            feat_size = processor.get_num_image_tokens(
                image_width=width, image_height=height, max_num_tiles=max_num_tiles
            )
            if feat_size > largest_feature_size:
                largest_feature_size = feat_size
                largest_feature_pinpoint = ImageSize(width=width, height=height)

        if largest_feature_size == 0 or largest_feature_pinpoint is None:
            raise ValueError("Cannot have a largest feature size of 0!")

        return largest_feature_pinpoint

    def get_max_image_tokens(self) -> int:
        processor = self.get_hf_processor()
        # Use default max_num_tiles for max tokens calculation
        max_num_tiles = processor.max_num_tiles
        target_width, target_height = self.get_image_size_with_most_features(
            max_num_tiles
        )

        return processor.get_num_image_tokens(
            image_width=target_width,
            image_height=target_height,
            max_num_tiles=max_num_tiles,
        )

    def get_dummy_image_size_and_max_tokens(
        self, mm_counts: Mapping[str, int]
    ) -> tuple[tuple[int, int], int]:
        processor = self.get_hf_processor()
        num_images = mm_counts.get("image", 0)

        if tiler := processor.dynamic_tiler:
            budget = tiler.max_num_tokens_available(text_prompt_length=num_images)
            target_width, target_height = (
                tiler.width_and_height_for_max_num_tokens_available(budget)
            )
            return (
                (target_width, target_height),
                tiler._get_num_embeddings(target_width, target_height),
            )

        max_num_tiles = processor.max_num_tiles
        target_width, target_height = self.get_image_size_with_most_features(
            max_num_tiles
        )
        return (
            (target_width, target_height),
            processor.get_num_image_tokens(
                image_width=target_width,
                image_height=target_height,
                max_num_tiles=max_num_tiles,
            ),
        )

    def get_num_frames_with_most_features(
        self,
        seq_len: int,
        num_videos: int,
    ) -> int:
        processor = self.get_hf_processor()  # we get the CustomProcessor here
        T = processor.video_temporal_patch_size
        tokens_per_tubelet = processor.num_video_token
        max_total_tubelets = seq_len // tokens_per_tubelet
        max_tubelets_per_video = max_total_tubelets // max(num_videos, 1)
        max_frames_per_video = max_tubelets_per_video * T
        return max(max_frames_per_video, 1)

    def get_mm_max_tokens_per_item(
        self, seq_len: int, mm_counts: Mapping[str, int]
    ) -> Mapping[str, int]:
        mm_max_tokens: dict[str, int] = {}

        if mm_counts.get("image", 0) > 0:
            _, mm_max_tokens["image"] = self.get_dummy_image_size_and_max_tokens(
                mm_counts
            )

        if mm_counts.get("video", 0) > 0:
            assert self.supports_video
            mm_max_tokens["video"] = seq_len

        if mm_counts.get("audio", 0) > 0:
            assert self.supports_audio
            mm_max_tokens["audio"] = seq_len

        return mm_max_tokens


class NanoNemotronVLMultiModalProcessor(
    BaseMultiModalProcessor[NanoNemotronVLProcessingInfo]
):
    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def _get_hf_mm_inputs(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> HFMultiModalInputs:
        hf_inputs = super()._get_hf_mm_inputs(mm_items, hf_kwargs)

        # NanoNemotronVLProcessor expects "audios" instead of "audio"
        hf_data = hf_inputs.hf_data
        if "audio" in hf_data:
            hf_data["audios"] = hf_data.pop("audio")

        return hf_inputs

    def _get_image_fields_config(self, hf_inputs: BatchFeature):
        image_num_patches = hf_inputs.get("image_num_patches", torch.empty(0))
        pixel_values_flat = MultiModalFieldConfig.flat_from_sizes(
            "image", image_num_patches
        )

        return dict(
            pixel_values_flat=pixel_values_flat,
            # device_resize: the model uploads and resizes these itself.
            pixel_values_raw=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
            image_num_patches=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
            image_embeds=MultiModalFieldConfig.batched("image"),
            num_tokens_per_image=MultiModalFieldConfig.batched(
                "image", keep_on_cpu=True
            ),
            imgs_sizes=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
        )

    def _get_video_fields_config(self, hf_inputs: BatchFeature):
        return dict(
            pixel_values_flat_video=MultiModalFieldConfig.batched("video"),
            pixel_values_raw_video=MultiModalFieldConfig.batched(
                "video", keep_on_cpu=True
            ),
            video_frame_sizes=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
            video_num_patches=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
            frames_indices=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
            frame_duration_ms=MultiModalFieldConfig.batched("video", keep_on_cpu=True),
        )

    def _get_audio_fields_config(self, hf_inputs: BatchFeature):
        audio_num_clips = torch.as_tensor(
            hf_inputs.get("audio_num_clips", torch.empty(0))
        )

        return dict(
            input_audio_features=MultiModalFieldConfig.flat_from_sizes(
                "audio", audio_num_clips
            ),
            feature_attention_mask=MultiModalFieldConfig.flat_from_sizes(
                "audio", audio_num_clips
            ),
            audio_num_clips=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        )

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        fields = self._get_image_fields_config(hf_inputs)
        if self.info.supports_video:
            fields |= self._get_video_fields_config(hf_inputs)
        if self.info.supports_audio:
            fields |= self._get_audio_fields_config(hf_inputs)

        return fields

    def _get_prompt_repl_image(
        self,
        mm_items: MultiModalDataItems,
        hf_processor: NanoNemotronVLProcessor,
        out_mm_data: BatchedTensorInputs,
    ):
        tokenizer = self.info.get_tokenizer()
        vocab = tokenizer.get_vocab()

        if "image_num_patches" in out_mm_data:
            image_num_patches = out_mm_data["image_num_patches"]
            assert isinstance(image_num_patches, torch.Tensor)
            image_num_patches = image_num_patches.tolist()
        elif "image_embeds" in out_mm_data:
            # to compute num_patches (similar to Qwen2-VL)
            image_num_patches = [None] * len(out_mm_data["image_embeds"])
        else:
            image_num_patches = []

        def get_image_replacement(item_idx: int):
            images = mm_items.get_items(
                "image", (ImageEmbeddingItems, ImageProcessorItems)
            )

            if isinstance(images, ImageEmbeddingItems):
                feature_size = images.get_feature_size(item_idx)
            elif self.info.is_dynamic_tiler:
                num_tokens_per_image = out_mm_data["num_tokens_per_image"]
                assert isinstance(num_tokens_per_image, list)
                feature_size = num_tokens_per_image[item_idx]
            else:
                assert isinstance(images, ImageProcessorItems)
                image_size = images.get_image_size(item_idx)
                max_num_tiles = hf_processor.max_num_tiles
                feature_size = hf_processor.get_num_image_tokens(
                    image_width=image_size.width,
                    image_height=image_size.height,
                    max_num_tiles=max_num_tiles,
                )

            num_patches = None
            local_image_num_patches = image_num_patches
            if isinstance(local_image_num_patches, torch.Tensor):
                local_image_num_patches = local_image_num_patches.tolist()
            if isinstance(local_image_num_patches, (list, tuple)) and item_idx < len(
                local_image_num_patches
            ):
                num_patches = int(local_image_num_patches[item_idx])

            return hf_processor.get_image_repl(feature_size, num_patches)

        return PromptReplacement(
            modality="image",
            target=[vocab["<image>"]],
            replacement=get_image_replacement,
        )

    def _get_prompt_repl_video(
        self,
        mm_items: MultiModalDataItems,
        hf_processor: NanoNemotronVLProcessor,
        out_mm_data: BatchedTensorInputs,
    ):
        tokenizer = self.info.get_tokenizer()

        if "video_num_patches" in out_mm_data:
            video_num_patches = out_mm_data["video_num_patches"]
            assert isinstance(video_num_patches, torch.Tensor)
            video_num_patches = video_num_patches.tolist()
        else:
            video_num_patches = []

        def get_video_replacement(item_idx: int):
            video, metadata = mm_items["video"][item_idx]
            patch_size = hf_processor.config.patch_size
            downsample_ratio = hf_processor.config.downsample_ratio
            target_patches = hf_processor.video_target_num_patches

            if target_patches is not None and video is not None and video.shape[0] > 0:
                orig_h, orig_w = video.shape[1], video.shape[2]
                _, _, feature_size = get_video_target_size_and_feature_size(
                    orig_w=orig_w,
                    orig_h=orig_h,
                    target_patches=target_patches,
                    maintain_aspect_ratio=hf_processor.video_maintain_aspect_ratio,
                    patch_size=patch_size,
                    downsample_ratio=downsample_ratio,
                )
            else:
                feature_size = hf_processor.num_image_token
            num_patches = video_num_patches[item_idx]
            if num_patches is not None:
                assert isinstance(num_patches, int)

            T = hf_processor.video_temporal_patch_size
            num_tubelets: int | None
            if T > 1 and num_patches is not None:
                num_tubelets = math.ceil(num_patches / T)
            else:
                num_tubelets = num_patches
            assert num_tubelets is not None

            video_pruning_rate = self.info.ctx.get_mm_config().video_pruning_rate
            if video_pruning_rate is not None and video_pruning_rate > 0.0:
                # Start of EVS-specific code
                num_tokens = compute_retained_tokens_count(
                    tokens_per_frame=feature_size,
                    num_frames=num_tubelets,
                    q=video_pruning_rate,
                )
                # Here we just need placeholders that won't actually be replaced -
                # we just need to make sure the total number of tokens is correct
                # assign all tokens to the first frame
                tokens_per_frame = [num_tokens] + [0] * (num_tubelets - 1)

                # End of EVS-specific code
            else:
                tokens_per_frame = [feature_size] * num_tubelets

            frame_duration_ms = int(1000 / metadata["fps"])
            return hf_processor.get_video_repl(
                tokens_per_frame=tokens_per_frame,
                frames_indices=metadata["frames_indices"],
                frame_duration_ms=frame_duration_ms,
                tokenizer=hf_processor.tokenizer,
                img_start_token_ids=hf_processor._img_start_token_ids,
                img_end_token_ids=hf_processor._img_end_token_ids,
                img_context_token_ids=hf_processor._img_context_token_ids,
                video_temporal_patch_size=T,
                select_token_ids=(
                    video_pruning_rate is None or video_pruning_rate <= 0.0
                ),
            )

        return PromptReplacement(
            modality="video",
            target=cached_encode(tokenizer, "<video>", add_special_tokens=False),
            replacement=get_video_replacement,
        )

    def _get_prompt_repl_audio(
        self,
        mm_items: MultiModalDataItems,
        hf_processor: NanoNemotronVLProcessor,
        out_mm_data: BatchedTensorInputs,
    ):
        tokenizer = self.info.get_tokenizer()

        def get_audio_replacement(item_idx: int):
            audios = mm_items.get_items("audio", AudioProcessorItems)
            return hf_processor.get_audio_repl(audios.get(item_idx))

        return PromptReplacement(
            modality="audio",
            target=cached_encode(tokenizer, AUDIO_CONTEXT, add_special_tokens=False),
            replacement=get_audio_replacement,
        )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        hf_processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        out_mm_data = out_mm_kwargs.get_data()

        prompt_repls = [
            self._get_prompt_repl_image(mm_items, hf_processor, out_mm_data),
        ]
        if self.info.supports_video:
            prompt_repls.append(
                self._get_prompt_repl_video(mm_items, hf_processor, out_mm_data)
            )
        if self.info.supports_audio:
            prompt_repls.append(
                self._get_prompt_repl_audio(mm_items, hf_processor, out_mm_data)
            )

        return prompt_repls

    def _extract_audio_from_videos(
        self,
        mm_items: MultiModalDataItems,
    ) -> tuple[MultiModalDataItems, list[AudioItem], list[bool]]:
        """Extract audio tracks from video bytes in *mm_items*.

        Videos whose bytes are missing or that contain no audio stream are
        silently skipped.  The returned *has_audio* mask is aligned with
        the video list so callers know which `<video>` tokens need an
        accompanying audio context.

        Returns:
            A 3-tuple of (augmented mm_items, extracted audio items,
            per-video boolean mask indicating which videos have audio).

        """
        videos = mm_items.get_items("video", VideoProcessorItems)
        assert isinstance(videos.metadata, list)

        metadata_list = videos.metadata

        audio_items: list[AudioItem] = []
        has_audio: list[bool] = []
        for idx, metadata in enumerate(metadata_list):
            assert metadata is not None
            video_bytes = metadata.get("original_video_bytes")
            if video_bytes is None or len(video_bytes) == 0:
                raise ValueError(
                    "Cannot extract audio from video: original_video_bytes is "
                    "missing or empty. When using use_audio_in_video=True, "
                    "video must be loaded with keep_video_bytes=True (e.g. via "
                    "the chat API with a model that sets use_audio_in_video)."
                )
            try:
                audio_items.append(
                    load_audio_pyav(
                        BytesIO(video_bytes),
                        max_duration_s=envs.VLLM_MAX_AUDIO_DECODE_DURATION_S,
                    )
                )
                has_audio.append(True)
            except Exception:
                logger.debug(
                    "Video %d: no audio stream found, skipping audio extraction.",
                    idx,
                    exc_info=True,
                )
                has_audio.append(False)

        # Create a new VideoProcessorItems with metadata that does not contain
        # the large video bytes, to avoid modifying the input `mm_items`.
        new_metadata_list = metadata_list.copy()
        for idx, metadata in enumerate(metadata_list):
            assert metadata is not None
            new_metadata_list[idx] = {
                key: value
                for key, value in metadata.items()
                if key != "original_video_bytes"
            }
        new_videos = VideoProcessorItems(data=videos.data, metadata=new_metadata_list)

        audio_parsed = MultiModalDataItems()
        if audio_items:
            audio_parsed = self.data_parser.parse_mm_data({"audio": audio_items})

        # Create a new MultiModalDataItems with the new video and audio items.
        new_mm_items_dict = {**mm_items, **audio_parsed, "video": new_videos}
        new_mm_items = MultiModalDataItems(new_mm_items_dict)

        return new_mm_items, audio_items, has_audio

    def apply(
        self,
        inputs: ProcessorInputs,
        timing_ctx: TimingContext,
    ) -> MultiModalInput:
        mm_config = self.info.ctx.model_config.get_multimodal_config()
        merged_kwargs = mm_config.merge_mm_processor_kwargs(
            inputs.hf_processor_mm_kwargs
        )
        use_audio_in_video = bool(merged_kwargs.get("use_audio_in_video", False))

        inputs.hf_processor_mm_kwargs = {
            k: v
            for k, v in inputs.hf_processor_mm_kwargs.items()
            if k != "use_audio_in_video"
        }

        if not (use_audio_in_video and "video" in inputs.mm_data_items):
            return super().apply(inputs, timing_ctx)

        mm_items = inputs.mm_data_items
        if "audio" in mm_items:
            # Audio was pre-populated by upstream (e.g., OpenAI chat endpoint).
            # Reuse existing audio items; validate 1:1 correspondence.
            videos = mm_items.get_items("video", VideoProcessorItems)
            audios = mm_items.get_items("audio", AudioProcessorItems)
            if len(audios) != len(videos):
                raise ValueError(
                    "use_audio_in_video requires equal number of audio and "
                    f"video items, got num_audios={len(audios)}, "
                    f"num_videos={len(videos)}"
                )
            audio_items = audios.get_all()
            has_audio = [True] * len(videos)
            logger.info(
                "Using %d pre-populated audio item(s) from upstream.",
                len(audio_items),
            )
        else:
            # Extract audio from video bytes (library usage path).
            mm_items, audio_items, has_audio = self._extract_audio_from_videos(mm_items)
            inputs.mm_data_items = mm_items
            logger.info(
                "Extracted audio from video bytes: %d audio(s), has_audio=%s.",
                len(audio_items),
                has_audio,
            )

        if not audio_items:
            return super().apply(inputs, timing_ctx)

        tokenizer = self.info.get_tokenizer()
        prompt = tokenizer.decode(inputs.prompt, skip_special_tokens=False)

        # Inject AUDIO_CONTEXT only after <video> tokens whose video
        # actually contained an audio stream (preserving video-audio pairing).
        tag = "<video>"
        head, *rest = prompt.split(tag)
        rebuilt = [head]
        for append_audio, part in zip(has_audio, rest, strict=True):
            rebuilt.append(tag)
            if append_audio:
                rebuilt.append(AUDIO_CONTEXT)
            rebuilt.append(part)
        prompt = "".join(rebuilt)

        inputs.prompt = tokenizer.encode(prompt, add_special_tokens=False)

        # Bypass the cached path: the HF processor must receive the
        # prompt (with injected <so_embedding>) and the audio data
        # together so it can perform audio-token replacement natively.
        mm_res = self._apply_hf_processor(inputs, timing_ctx)

        with timing_ctx.record("apply_prompt_updates"):
            prompt_ids, mm_placeholders = self._maybe_apply_prompt_updates(
                mm_items=mm_items,
                mm_res=mm_res,
            )

        mm_placeholder_ranges = {
            modality: [item.to_range() for item in placeholders]
            for modality, placeholders in mm_placeholders.items()
        }

        return MultiModalInput(
            type="multimodal",
            prompt_token_ids=prompt_ids,
            mm_kwargs=mm_res.kwargs,
            mm_hashes=mm_res.hashes,
            mm_placeholders=mm_placeholder_ranges,
        )


class NanoNemotronVLDummyInputsBuilder(
    BaseDummyInputsBuilder[NanoNemotronVLProcessingInfo]
):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_images = mm_counts.get("image", 0)
        num_videos = mm_counts.get("video", 0)
        num_audios = mm_counts.get("audio", 0)

        return (
            "<image>" * num_images + "<video>" * num_videos + AUDIO_CONTEXT * num_audios
        )

    def _get_dummy_videos(
        self,
        *,
        width: int,
        height: int,
        num_frames: int,
        num_videos: int,
        overrides: VideoDummyOptions | None = None,
    ) -> list[VideoItem]:
        videos = super()._get_dummy_videos(
            width=width,
            height=height,
            num_frames=num_frames,
            num_videos=num_videos,
            overrides=overrides,
        )
        videos = [v.copy() for v in videos]

        video_items: list[VideoItem] = []
        for video in videos:
            video_num_frames = video.shape[0]
            video_metadata = {
                "fps": 2,
                "duration": video_num_frames / 2.0,
                "total_num_frames": video_num_frames,
                "frames_indices": list(range(video_num_frames)),
                "video_backend": "opencv_dynamic",
                "do_sample_frames": False,
            }
            video_items.append((video, video_metadata))

        return video_items

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        (target_width, target_height), _ = (
            self.info.get_dummy_image_size_and_max_tokens(mm_counts)
        )
        processor = self.info.get_hf_processor()

        dummy_image = {
            "image": self._get_dummy_images(
                width=target_width,
                height=target_height,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            )
        }

        if self.info.supports_video:
            config = self.info.get_hf_config()
            image_size: int = config.force_image_size

            # When video_target_num_patches is set the per-frame pixel
            # resolution can exceed image_size.  Use the actual target
            # dimensions so that profiling sees the correct upper bound.
            if processor.video_target_num_patches is not None:
                target_w, target_h, _ = get_video_target_size_and_feature_size(
                    orig_w=image_size,
                    orig_h=image_size,
                    target_patches=processor.video_target_num_patches,
                    maintain_aspect_ratio=processor.video_maintain_aspect_ratio,
                    patch_size=config.patch_size,
                    downsample_ratio=config.downsample_ratio,
                )
                video_width, video_height = target_w, target_h
            else:
                video_width, video_height = image_size, image_size
            if processor.device_resize:
                # The model resizes the decoded frames itself. Profile frames
                # larger than the target (same aspect ratio and token count) so
                # the memory profile includes that resize: its upload buffers
                # and CV-CUDA's scratch buffer, reserved on first use. The
                # dummy image is already larger than its target.
                video_width, video_height = 2 * video_width, 2 * video_height

            target_num_frames = self.info.get_num_frames_with_most_features(
                seq_len, mm_counts.get("video", 0)
            )
            mm_config = self.info.ctx.get_mm_config()
            if num_frames := mm_config.media_io_kwargs.get("video", {}).get(
                "num_frames"
            ):
                assert num_frames > 0
                target_num_frames = num_frames
            num_videos = mm_counts.get("video", 0)
            video_overrides = mm_options.get("video")
            dummy_video = {
                "video": self._get_dummy_videos(
                    width=video_width,
                    height=video_height,
                    num_frames=target_num_frames,
                    num_videos=num_videos,
                    overrides=video_overrides,
                )
            }
        else:
            dummy_video = {}

        if sound_config := self.info.sound_config:
            num_audios = mm_counts.get("audio", 0)
            audio_overrides = mm_options.get("audio") if mm_options else None
            tokens_per_audio = max(1, seq_len // max(num_audios, 1))
            max_audio_num_samples = MAX_AUDIO_LEN_S * sound_config.sampling_rate
            calculated_max_audio_num_samples = ParakeetExtractor.audio_length(
                sound_config, tokens_per_audio
            )
            audio_len = min(max_audio_num_samples, calculated_max_audio_num_samples)
            dummy_audio = {
                "audio": self._get_dummy_audios(
                    length=audio_len,
                    num_audios=num_audios,
                    overrides=audio_overrides,
                )
            }
        else:
            dummy_audio = {}

        return {**dummy_image, **dummy_video, **dummy_audio}


def _has_vision_final_layernorm(config: PreTrainedConfig) -> bool:
    """Whether the vision projector starts with a LayerNorm, as in the HF model:
    the config enables it, and checkpoints trained with MTP always have it."""
    return bool(getattr(config, "vision_final_layernorm", False)) or (
        (getattr(config.text_config, "num_nextn_predict_layers", 0) or 0) > 0
    )


@MULTIMODAL_REGISTRY.register_processor(
    NanoNemotronVLMultiModalProcessor,
    info=NanoNemotronVLProcessingInfo,
    dummy_inputs=NanoNemotronVLDummyInputsBuilder,
)
class NemotronH_Nano_VL_V2(
    nn.Module,
    HasInnerState,
    IsHybrid,
    SupportsEagle3,
    SupportsMultiModal,
    SupportsMultiModalPruning,
    SupportsLoRA,
    SupportsReplaySSM,
    SupportsEncoderCudaGraph,
):
    supports_mm_device_do_normalize = True

    # LoRA covers the language model only
    is_non_gated_moe = NemotronHForCausalLM.is_non_gated_moe
    packed_modules_mapping = NemotronHForCausalLM.packed_modules_mapping
    embedding_modules = NemotronHForCausalLM.embedding_modules
    lora_skip_prefixes = NemotronHForCausalLM.lora_skip_prefixes

    # Maps checkpoint layer names in quantization configs onto module paths;
    # `load_weights` maps the weights.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={".attn.": ".attention."},
        orig_to_new_prefix={
            "language_model.backbone": "language_model.model",
            "vision_model.radio_model.model.blocks.": "vision_model.encoder.layer.",
            # Nano 12B v2 VL exports list these excludes under `model.layers.`.
            "model.layers.vision_model": "vision_model",
            "model.layers.mlp1": "mlp1",
        },
        orig_to_new_suffix={".attn": ".attention"},
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return "<image>"
        if modality.startswith("video"):
            return "<video>"
        if modality.startswith("audio"):
            return AUDIO_CONTEXT
        return None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        model_config = vllm_config.model_config
        config = model_config.hf_config
        multimodal_config = model_config.multimodal_config
        assert multimodal_config is not None
        image_size = config.force_image_size
        patch_size = config.patch_size
        self.patch_size = patch_size
        self.template = config.template
        self.num_image_token = int(
            (image_size // patch_size) ** 2 * (config.downsample_ratio**2)
        )
        self.downsample_ratio = config.downsample_ratio
        self.ps_version = config.ps_version
        self.image_tag_type = config.image_tag_type
        self.video_pruning_rate = multimodal_config.video_pruning_rate

        vision_config = getattr(config, "vision_config", config)
        self.video_temporal_patch_size: int = getattr(
            vision_config, "video_temporal_patch_size", 1
        )

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )
        llm_dtype = self.language_model.config.dtype
        assert isinstance(llm_dtype, torch.dtype)
        self.llm_dtype = llm_dtype
        with self._mark_tower_model(vllm_config, {"image", "video", "audio"}):
            self.input_norm: FusedMMInputNorm | None = (
                FusedMMInputNorm(
                    image_mean=config.norm_mean,
                    image_std=config.norm_std,
                    rescale_factor=1.0 / 255.0,
                )
                if multimodal_config.mm_device_do_normalize
                else None
            )
            # Construct the vision projection.
            vit_hidden_size = getattr(config, "vision_hidden_size", None)
            if vit_hidden_size is None:
                vit_hidden_size = config.vit_hidden_size
            vision_projection_hidden_size = config.projector_hidden_size
            llm_hidden_size = config.text_config.hidden_size

            quant_config = vllm_config.quant_config
            # Build in the model dtype: a cast afterwards would also cast
            # quantized weights and their scales.
            with set_default_torch_dtype(llm_dtype):
                self.vision_model = self.get_vit_model_from_radio_config(
                    config, quant_config, prefix=maybe_prefix(prefix, "vision_model")
                )
                self.vision_final_layernorm = (
                    nn.LayerNorm(
                        vit_hidden_size,
                        eps=getattr(vision_config, "layer_norm_eps", 1e-6),
                    )
                    if _has_vision_final_layernorm(config)
                    else None
                )

                mlp1_input_size = (
                    vit_hidden_size * int(round(1 / self.downsample_ratio)) ** 2
                )
                self.mlp1 = nn.Sequential(
                    RMSNorm(hidden_size=mlp1_input_size, eps=1e-5),
                    ReplicatedLinear(
                        mlp1_input_size,
                        vision_projection_hidden_size,
                        bias=False,
                        quant_config=quant_config,
                        prefix=maybe_prefix(prefix, "mlp1.1"),
                        return_bias=False,
                    ),
                    ReLUSquaredActivation(),
                    ReplicatedLinear(
                        vision_projection_hidden_size,
                        llm_hidden_size,
                        bias=False,
                        quant_config=quant_config,
                        prefix=maybe_prefix(prefix, "mlp1.3"),
                        return_bias=False,
                    ),
                )
            self.sound_encoder: ProjectedParakeet | None = None
            if getattr(config, "sound_config", None) is not None:
                logger.info_once(
                    "Found sound config, initializing sound encoder for Nemotron AVLM",
                    scope="global",
                )
                self.sound_encoder = ProjectedParakeet(
                    config.sound_config,
                    dtype=llm_dtype,
                    llm_hidden_size=llm_hidden_size,
                    max_model_len=model_config.max_model_len,
                )

        self.config = config
        self.model_config = vllm_config.model_config

        # Pre-tokenize special tokens for video processing
        # to avoid repeated tokenization
        tokenizer = cached_tokenizer_from_config(model_config)
        self._img_start_token_ids = tokenizer.encode(
            IMG_START, add_special_tokens=False
        )
        self._img_end_token_ids = tokenizer.encode(IMG_END, add_special_tokens=False)
        self._img_context_token_ids = tokenizer.encode(
            IMG_CONTEXT, add_special_tokens=False
        )
        self.dynamic_resolution = BaseNanoNemotronVLProcessor.use_dynamic_resolution(
            config
        )
        if self.dynamic_resolution:
            logger.info_once(
                "Dynamic resolution is enabled for NanoNemotronVLProcessor",
                scope="global",
            )

    def pixel_shuffle(self, x, scale_factor=0.5):
        n, h, w, c = x.size()
        r = int(1 / scale_factor)
        new_h = h // r
        new_w = w // r
        new_c = c * r * r

        x = x.view(n, new_h, r, new_w, r, c)
        if self.ps_version == "v1":
            warnings.warn(
                "In ps_version 'v1', the height and width have not "
                "been swapped back, which results in a transposed image.",
                stacklevel=2,
            )
            x = x.permute(0, 3, 1, 2, 4, 5).reshape(n, new_w, new_h, new_c)
        else:
            x = x.permute(0, 1, 3, 2, 4, 5).reshape(n, new_h, new_w, new_c)
        return x

    def pixel_shuffle_dynamic_res(
        self, x: torch.Tensor, *, imgs_sizes: list[tuple[int, int]]
    ) -> torch.Tensor:
        patch_dim = self.patch_size
        seq_lens = calc_seq_lens(imgs_sizes, patch_dim)
        splits = torch.split(x, seq_lens, dim=-2)
        out = []
        for i, sv in enumerate(splits):
            h = imgs_sizes[i][0] // patch_dim
            w = imgs_sizes[i][1] // patch_dim
            sv = sv.reshape(sv.shape[0], h, w, -1)
            sv = self.pixel_shuffle(sv, scale_factor=self.downsample_ratio)
            sv = sv.flatten(1, 2)
            out.append(sv)

        x = torch.cat(out, dim=-2)

        return x

    def _normalize_pixel_values(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.input_norm is None:
            return pixel_values
        shape = pixel_values.shape
        if pixel_values.ndim == 4:
            flattened = pixel_values.reshape(shape[0], -1)
        else:
            assert pixel_values.ndim == 3
            flattened = pixel_values.reshape(-1, shape[-1])
        normalized = self.input_norm(flattened, self.llm_dtype)
        return normalized.reshape(shape)

    def _resize_raw_pixels(
        self, frames: torch.Tensor, size: Sequence[int]
    ) -> torch.Tensor:
        """Resize decoded uint8 NHWC frames sent with `device_resize`."""
        assert self.input_norm is not None, "device_resize requires input_norm"
        h, w = (int(x) for x in size)
        return cvcuda_bicubic_resize(frames, (h, w), self.input_norm.weight.device)

    def extract_feature_dynamic(
        self, pixel_values: torch.Tensor, imgs_sizes: list[tuple[int, int]]
    ):
        """Dynamic resolution extract_feature for images."""
        pixel_values = self._normalize_pixel_values(pixel_values)
        _, vit_embeds = self.vision_model(pixel_values, imgs_sizes=imgs_sizes)
        vit_embeds = vit_embeds.to(dtype=torch.bfloat16)
        if self.vision_final_layernorm is not None:
            vit_embeds = self.vision_final_layernorm(vit_embeds)
        vit_embeds = self.pixel_shuffle_dynamic_res(vit_embeds, imgs_sizes=imgs_sizes)
        vit_embeds = self.mlp1(vit_embeds)
        return vit_embeds

    def extract_feature(
        self,
        pixel_values: torch.Tensor,
        num_frames: int | None = None,
    ) -> torch.Tensor:
        # Process images in a micro-batch of at most 128 frames per call
        #   This is done on purpose to ensure peak GPU ram usage of huge batch
        #   (namely for really long videos with EVS ON) won't cause any problems
        #   as we don't support chunked prefill for video media
        # When num_frames is provided and temporal_patch_size > 1, consecutive
        #   frames are grouped into tubelets — the batch size must be a multiple
        #   of T so chunk boundaries don't split a tubelet.
        N, _C, H, W = pixel_values.shape

        T = self.video_temporal_patch_size if num_frames is not None else 1
        micro_batch_size = 128 - (128 % T)
        patch_size = self.patch_size
        H_patches = H // patch_size
        W_patches = W // patch_size

        vit_embeds_list = []
        for i in range(0, N, micro_batch_size):
            chunk = pixel_values[i : i + micro_batch_size]
            chunk = self._normalize_pixel_values(chunk)
            if num_frames is not None and T > 1:
                _, vit_embeds = self.vision_model(chunk, num_frames=chunk.shape[0])
            else:
                _, vit_embeds = self.vision_model(chunk)
            vit_embeds = vit_embeds.to(dtype=torch.bfloat16)
            if self.vision_final_layernorm is not None:
                vit_embeds = self.vision_final_layernorm(vit_embeds)
            vit_embeds = vit_embeds.reshape(
                vit_embeds.shape[0], H_patches, W_patches, -1
            )
            vit_embeds = self.pixel_shuffle(
                vit_embeds, scale_factor=self.downsample_ratio
            )
            vit_embeds = vit_embeds.reshape(
                vit_embeds.shape[0], -1, vit_embeds.shape[-1]
            )
            vit_embeds = self.mlp1(vit_embeds)
            vit_embeds_list.append(vit_embeds)

        vit_embeds = torch.cat(vit_embeds_list, dim=0)
        return vit_embeds

    def _parse_and_validate_image_input(
        self, **kwargs: object
    ) -> NanoNemotronVLImageInputs | None:
        image_embeds = kwargs.pop("image_embeds", None)
        if image_embeds is not None:
            return NanoNemotronVLImageEmbeddingInputs(
                type="image_embeds",
                data=image_embeds,
            )

        pixel_values_flat = kwargs.pop("pixel_values_flat", None)
        if (pixel_values_raw := kwargs.pop("pixel_values_raw", None)) is not None:
            imgs_sizes = kwargs["imgs_sizes"]
            assert isinstance(pixel_values_raw, (list, torch.Tensor))
            assert isinstance(imgs_sizes, list)
            pixel_values_flat = [
                self._resize_raw_pixels(image[None], size)[0]
                for image, size in zip(pixel_values_raw, imgs_sizes, strict=True)
            ]
        if pixel_values_flat is None:
            return None

        if self.dynamic_resolution:
            assert isinstance(pixel_values_flat, (list, torch.Tensor))
            if isinstance(pixel_values_flat, torch.Tensor):
                # CPU and Rust processors already return one tensor of patches.
                pixel_values_flat = pixel_values_flat.unsqueeze(0)
            else:
                # device_resize still supplies resized whole images.
                pixel_values_flat = DynamicResolutionImageTiler.stack(
                    pixel_values_flat, self.patch_size
                )
            imgs_sizes = kwargs.pop("imgs_sizes")
            num_tokens_per_image = kwargs.pop("num_tokens_per_image")
            assert isinstance(imgs_sizes, list)
            assert isinstance(num_tokens_per_image, list)
            return NanoNemotronVLImagePixelInputsDynamic(
                pixel_values_flat=pixel_values_flat,
                imgs_sizes=imgs_sizes,
                num_tokens_per_image=num_tokens_per_image,
            )
        else:
            assert isinstance(pixel_values_flat, torch.Tensor)
            image_num_patches = kwargs.pop("image_num_patches")
            assert isinstance(image_num_patches, torch.Tensor)
            return NanoNemotronVLImagePixelInputs(
                pixel_values_flat=pixel_values_flat,
                num_patches=image_num_patches,
            )

    def _process_image_input_dynamic(
        self, image_input: NanoNemotronVLImagePixelInputsDynamic
    ) -> tuple[torch.Tensor, ...]:
        image_embeds = self.extract_feature_dynamic(
            image_input.pixel_values_flat, image_input.imgs_sizes
        )
        num_tokens_per_image = image_input.num_tokens_per_image

        if len(num_tokens_per_image) == 1:
            return (image_embeds.view(-1, self.config.text_config.hidden_size),)

        image_embeds = image_embeds.view(-1, self.config.text_config.hidden_size)
        return image_embeds.split(num_tokens_per_image)

    def _process_image_input(
        self,
        image_input: NanoNemotronVLImagePixelInputs | NanoNemotronVLVideoPixelInputs,
    ) -> tuple[torch.Tensor, ...]:
        image_embeds = self.extract_feature(image_input["pixel_values_flat"])
        num_patches = image_input["num_patches"]

        # Only one image in the current batch
        if len(num_patches) == 1:
            return (image_embeds.view(-1, self.config.text_config.hidden_size),)

        # NOTE: Image embeddings are split into separate tensors for each image
        # by the size of each embedding.
        feature_size = image_embeds.shape[1]
        image_embeds = image_embeds.view(-1, self.config.text_config.hidden_size)
        image_feature_sizes = [
            num_patches * feature_size for num_patches in num_patches
        ]
        return image_embeds.split(image_feature_sizes)

    def _process_video_input(
        self, video_input: NanoNemotronVLVideoPixelInputs
    ) -> tuple[torch.Tensor, ...]:
        """Process video input, merging indicator-token embeddings only for EVS."""
        T = self.video_temporal_patch_size

        if T > 1:
            video_embeddings = self._extract_video_embeddings_temporal(video_input)
        else:
            video_embeddings = self._process_image_input(video_input)

        video_pruning_rate = self.video_pruning_rate
        if video_pruning_rate is None or video_pruning_rate <= 0.0:
            return video_embeddings
        assert video_pruning_rate is not None

        final_video_embeddings: tuple[torch.Tensor, ...] = ()

        downsample_ratio = self.config.downsample_ratio
        patch_size = self.config.patch_size
        pixel_values = video_input["pixel_values_flat"]
        frame_h, frame_w = pixel_values.shape[-2], pixel_values.shape[-1]
        rows = int(frame_h * downsample_ratio // patch_size)
        cols = int(frame_w * downsample_ratio // patch_size)
        video_num_frames = video_input["num_patches"].tolist()
        video_frames_indices = video_input["frames_indices"].split(video_num_frames)
        # Calculate video feature dimensions (number of frames and
        # their feature size (AKA tokens per frame))
        # TODO: Maybe this can be optimized to avoid the loop?
        for i, single_video_embeddings in enumerate(video_embeddings):
            num_frames = video_num_frames[i]
            frames_indices = video_frames_indices[i].tolist()
            frame_duration_ms = video_input["frame_duration_ms"][i].item()
            num_tubelets = math.ceil(num_frames / T) if T > 1 else num_frames
            assert single_video_embeddings.shape[0] % num_tubelets == 0

            retention_mask = compute_retention_mask(
                single_video_embeddings,
                video_size_thw=(num_tubelets, rows, cols),
                spatial_merge_size=1,
                q=video_pruning_rate,
            )

            # apply retention mask
            single_video_embeddings = single_video_embeddings[retention_mask]

            # calculate the actual number of retained tokens per frame
            retention_mask_thw = retention_mask.reshape(num_tubelets, rows, cols)
            num_tokens_per_frame = retention_mask_thw.sum(dim=(1, 2)).long().tolist()

            final_video_embeddings += (
                self._create_final_video_embeddings(
                    single_video_embeddings,
                    num_tokens_per_frame,
                    frames_indices,
                    frame_duration_ms,
                    video_temporal_patch_size=T,
                ),
            )

        return final_video_embeddings

    def _extract_video_embeddings_temporal(
        self, video_input: NanoNemotronVLVideoPixelInputs
    ) -> tuple[torch.Tensor, ...]:
        """Extract per-video embeddings with temporal compression.

        Each video is processed separately through extract_feature with
        num_frames, which uses the fixed-resolution temporal path in RADIO
        (no attention mask, flash attention).
        """
        pixel_values = video_input["pixel_values_flat"]
        num_frames_per_video = video_input["num_patches"].tolist()
        hidden_size = self.config.text_config.hidden_size

        results: list[torch.Tensor] = []
        frame_offset = 0
        for nf in num_frames_per_video:
            video_frames = pixel_values[frame_offset : frame_offset + nf]
            frame_offset += nf

            vit_embeds = self.extract_feature(video_frames, num_frames=nf)
            results.append(vit_embeds.view(-1, hidden_size))

        return tuple(results)

    def _process_audio_input(
        self, audio_input: NanoNemotronVLAudioFeatureInputs
    ) -> tuple[torch.Tensor, ...]:
        assert self.sound_encoder is not None
        input_audio_features = audio_input.input_audio_features
        feature_attention_mask = audio_input.feature_attention_mask
        audio_num_clips = audio_input.audio_num_clips
        target_device = next(self.sound_encoder.parameters()).device

        input_audio_features = input_audio_features.to(
            dtype=self.llm_dtype, device=target_device
        )
        feature_attention_mask = feature_attention_mask.to(device=target_device)
        sound_embeds = self.sound_encoder(input_audio_features, feature_attention_mask)

        valid_input_lens = feature_attention_mask.sum(dim=1)
        valid_output_lens = self.sound_encoder.encoder._get_subsampling_output_length(
            valid_input_lens
        ).tolist()
        grouped_embeds = []
        clip_offset = 0
        for num_clips in audio_num_clips:
            embeds = []
            for clip_idx in range(clip_offset, clip_offset + num_clips):
                valid_len = valid_output_lens[clip_idx]
                embeds.append(sound_embeds[clip_idx, :valid_len])
            grouped_embeds.append(torch.cat(embeds, dim=0))
            clip_offset += num_clips

        return tuple(grouped_embeds)

    def _create_final_video_embeddings(
        self,
        video_embeddings: torch.Tensor,
        num_tokens_per_frame: list[int],
        frames_indices: list[int],
        frame_duration_ms: int,
        video_temporal_patch_size: int = 1,
    ) -> torch.Tensor:
        """Create final embeddings that combine video embeddings with
        text embeddings of indicator tokens.

        These final embeddings contain:
        - Actual video embeddings in positions corresponding to video content
        - Text embeddings for indicator tokens (<img>, </img>, and
          frame separation text) in their respective positions

        These embeddings will replace the placeholder embeddings to create
        input_embeds for the LLM.
        """
        tokenizer = cached_tokenizer_from_config(self.model_config)

        # Generate video replacement token IDs using get_video_repl
        # This tokenizes each frame separator independently, then uses pre-tokenized
        # special tokens to ensure consistent tokenization regardless of
        # num_tokens_per_frame values.
        video_repl = NanoNemotronVLProcessor.get_video_repl(
            tokens_per_frame=num_tokens_per_frame,
            frames_indices=frames_indices,
            frame_duration_ms=frame_duration_ms,
            tokenizer=tokenizer,
            img_start_token_ids=self._img_start_token_ids,
            img_end_token_ids=self._img_end_token_ids,
            img_context_token_ids=self._img_context_token_ids,
            video_temporal_patch_size=video_temporal_patch_size,
        )
        device = video_embeddings.device

        # video_repl.full is a list of token IDs
        repl_token_ids = torch.tensor(video_repl.full, device=device)

        # Get embedding token IDs for image context (use pre-tokenized version)
        embed_token_ids = torch.tensor(self._img_context_token_ids, device=device)

        # Create mask for video embedding positions
        is_video_embed = torch.isin(repl_token_ids, embed_token_ids)

        # Create final video embeddings, merging text embeddings for indicator
        # tokens with video embeddings

        # LoRA support -
        # These replacement tokens are produced inside the encoder, so they are
        # absent from the request-token batch that the LoRA adapter index
        # mapping is built from, and there can be more
        # of them than max_num_batched_tokens.
        # Embed them with the base weights -
        # the LoRA delta is undefined for tokens with no mapping entry.
        language_model = cast(NemotronHForCausalLM, self.get_language_model())
        embed_tokens = language_model.model.embed_tokens
        if isinstance(embed_tokens, BaseLayerWithLoRA):
            embed_tokens = embed_tokens.base_layer
        text_embeddings = embed_tokens(repl_token_ids)

        final_video_embeddings = _merge_multimodal_embeddings(
            inputs_embeds=text_embeddings,
            multimodal_embeddings=video_embeddings,
            is_multimodal=is_video_embed,
        )

        return final_video_embeddings

    def _parse_and_validate_video_input(
        self, **kwargs: object
    ) -> NanoNemotronVLVideoInputs | None:
        pixel_values_flat_video = kwargs.pop("pixel_values_flat_video", None)
        pixel_values_raw_video = kwargs.pop("pixel_values_raw_video", None)
        video_frame_sizes = kwargs.pop("video_frame_sizes", None)
        video_num_patches = kwargs.pop("video_num_patches", None)
        video_embeds = kwargs.pop("video_embeds", None)
        frames_indices = kwargs.pop("frames_indices", None)
        frame_duration_ms = kwargs.pop("frame_duration_ms", None)

        if pixel_values_raw_video is not None:
            assert isinstance(pixel_values_raw_video, (list, torch.Tensor))
            assert isinstance(video_frame_sizes, torch.Tensor)
            pixel_values_flat_video = [
                self._resize_raw_pixels(frames, size)
                for frames, size in zip(
                    pixel_values_raw_video, video_frame_sizes, strict=True
                )
            ]

        if pixel_values_flat_video is None and video_embeds is None:
            return None

        if video_embeds is not None:
            assert isinstance(video_embeds, (torch.Tensor, list))
            return NanoNemotronVLVideoEmbeddingInputs(
                type="video_embeds",
                data=video_embeds,
            )

        if pixel_values_flat_video is not None:
            if isinstance(frames_indices, torch.Tensor):
                frames_indices = frames_indices.flatten()
            else:
                assert isinstance(frames_indices, (list, tuple))
                frames_indices = torch.cat([f.flatten() for f in frames_indices], dim=0)

            if isinstance(frame_duration_ms, torch.Tensor):
                frame_duration_ms = frame_duration_ms.flatten()
            else:
                assert isinstance(frame_duration_ms, (list, tuple))
                frame_duration_ms = torch.cat(
                    [f.flatten() for f in frame_duration_ms], dim=0
                )

            if (
                isinstance(pixel_values_flat_video, torch.Tensor)
                and pixel_values_flat_video.ndim == 5
            ):
                # batched._reduce_data stacked same-shape videos into
                # [num_videos, nf, 3, H, W]: join them without a copy.
                pixel_values_flat_video = pixel_values_flat_video.flatten(0, 1)

            if not isinstance(pixel_values_flat_video, torch.Tensor):
                assert isinstance(pixel_values_flat_video, (list, tuple))
                pixel_values_flat_video = (
                    pixel_values_flat_video[0]
                    if len(pixel_values_flat_video) == 1
                    else torch.cat(pixel_values_flat_video, dim=0)
                )

            assert isinstance(video_num_patches, torch.Tensor)
            expected_h = pixel_values_flat_video.shape[-2]
            expected_w = pixel_values_flat_video.shape[-1]
            num_frames = video_num_patches[0].item()
            resolve_bindings = {"h": expected_h, "w": expected_w, "f": num_frames}

            return NanoNemotronVLVideoPixelInputs(
                type="pixel_values_videos",
                pixel_values_flat=pixel_values_flat_video,
                num_patches=video_num_patches,
                frames_indices=frames_indices,
                frame_duration_ms=frame_duration_ms,
                resolve_bindings=resolve_bindings,
            )

        raise AssertionError("This line should be unreachable.")

    def _parse_and_validate_multimodal_inputs(
        self, **kwargs: object
    ) -> NanoNemotronVLMultiModalInputs:
        modalities: NanoNemotronVLMultiModalInputs = {}
        # Preserve the order of modalities if there are multiple of them
        # from the order of kwargs.
        for input_key in kwargs:
            if (
                input_key in ("pixel_values_flat", "pixel_values_raw", "image_embeds")
                and "images" not in modalities
            ):
                modalities["images"] = self._parse_and_validate_image_input(**kwargs)
            if (
                input_key
                in ("pixel_values_flat_video", "pixel_values_raw_video", "video_embeds")
                and "videos" not in modalities
            ):
                modalities["videos"] = self._parse_and_validate_video_input(**kwargs)
            if (
                input_key
                in (
                    "input_audio_features",
                    "feature_attention_mask",
                    "audio_num_clips",
                )
                and "audios" not in modalities
            ):
                input_audio_features = kwargs.get("input_audio_features")
                feature_attention_mask = kwargs.get("feature_attention_mask")
                audio_num_clips = kwargs.get("audio_num_clips")
                assert isinstance(input_audio_features, torch.Tensor)
                assert isinstance(feature_attention_mask, torch.Tensor)
                assert isinstance(audio_num_clips, (list, torch.Tensor))
                modalities["audios"] = NanoNemotronVLAudioFeatureInputs(
                    input_audio_features=input_audio_features,
                    feature_attention_mask=feature_attention_mask,
                    audio_num_clips=audio_num_clips,
                    validate=False,
                )

        return modalities

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        sizes = kwargs.get("video_frame_sizes")
        if isinstance(sizes, torch.Tensor) and len(sizes.unique(dim=0)) > 1:
            # Videos of different frame sizes cannot share one frame tensor:
            # embed them one at a time (all fields are per video).
            return [
                embedding
                for i in range(len(sizes))
                for embedding in self.embed_multimodal(
                    **{k: cast(Sequence, v)[i : i + 1] for k, v in kwargs.items()}
                )
            ]

        # Validate the multimodal input keyword arguments
        modalities = self._parse_and_validate_multimodal_inputs(**kwargs)
        if modalities is None:
            return []

        # # The result multimodal_embeddings is tuple of tensors, with each
        # tensor corresponding to a multimodal data item (image or video).
        multimodal_embeddings: tuple[torch.Tensor, ...] = ()

        # NOTE: It is important to iterate over the keys in this dictionary
        # to preserve the order of the modalities.
        for modality in modalities:
            if modality == "images":
                image_input = modalities["images"]
                assert image_input is not None
                if isinstance(image_input, NanoNemotronVLImageEmbeddingInputs):
                    image_embeddings = image_input["data"]
                elif isinstance(image_input, NanoNemotronVLImagePixelInputsDynamic):
                    image_embeddings = self._process_image_input_dynamic(image_input)
                else:
                    image_embeddings = self._process_image_input(image_input)
                multimodal_embeddings += tuple(image_embeddings)
            if modality == "videos":
                video_input = modalities["videos"]
                assert video_input is not None
                if video_input["type"] == "video_embeds":
                    video_embeddings = video_input["data"]
                else:
                    assert isinstance(video_input, NanoNemotronVLVideoPixelInputs)
                    video_embeddings = self._process_video_input(video_input)
                multimodal_embeddings += tuple(video_embeddings)
            if modality == "audios":
                audio_input = modalities["audios"]
                assert audio_input is not None
                audio_embeddings = self._process_audio_input(audio_input)
                multimodal_embeddings += tuple(audio_embeddings)

        return multimodal_embeddings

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

        hidden_states = self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

        return hidden_states

    def get_mm_mapping(self) -> MultiModelKeys:
        """Get the module prefix in multimodal models"""
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector=["mlp1", "sound_encoder.projection", "vision_final_layernorm"],
            tower_model=["vision_model", "sound_encoder.encoder"],
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        mm_config = self.model_config.multimodal_config
        assert mm_config is not None
        load_multimodal_weights = not all(
            mm_config.get_limit_per_prompt(modality) == 0
            for modality in ("image", "video", "audio")
        )
        adapter_dict = dict(self.mlp1.named_parameters())
        vision_norm_params = (
            dict(self.vision_final_layernorm.named_parameters())
            if load_multimodal_weights and self.vision_final_layernorm is not None
            else {}
        )

        def is_llm(name: str) -> bool:
            return name.startswith("language_model")

        def is_adapter_weights(weight: tuple[str, torch.Tensor]):
            return weight[0].startswith("mlp1")

        def is_vision_weights(name: str) -> bool:
            # The whole RADIO tower lives under ``vision_model.``: legacy
            # remote-code checkpoints nest it as ``vision_model.radio_model.*``,
            # native Transformers checkpoints as ``vision_model.embeddings.*`` /
            # ``vision_model.encoder.*``. RadioModel.load_weights handles both.
            return name.startswith("vision_model.")

        def is_sound_weights(name: str) -> bool:
            return name.startswith("sound")

        vision_norm_prefix = "vision_projector.vision_final_layernorm."

        def is_vision_norm_weights(name: str) -> bool:
            return name.startswith(vision_norm_prefix)

        # LLM weights (the bulk of the model) are streamed lazily through a
        # generator so each tensor is copied into its parameter before the
        # iterator advances, avoiding stale-reference corruption with
        # reusable-buffer streamers. The smaller mm components (mlp1, vision,
        # sound) are detach+cloned on append so they are independent of any
        # reusable buffer the streamer may use, then loaded after the LLM.
        adapter_weights: list[tuple[str, torch.Tensor]] = []
        vision_weights: list[tuple[str, torch.Tensor]] = []
        sound_weights: list[tuple[str, torch.Tensor]] = []

        def llm_weights_gen():
            for name, w in weights:
                if is_llm(name):
                    # Strip 'language_model.' prefix for LLM weights
                    yield ".".join(name.split(".")[1:]), w
                elif is_adapter_weights((name, w)):
                    if not load_multimodal_weights:
                        continue
                    trimmed_name = ".".join(name.split(".")[1:])
                    adapter_weights.append((trimmed_name, w.detach().clone()))
                elif is_vision_weights(name):
                    if not load_multimodal_weights:
                        continue
                    # Strip the ``vision_model.`` prefix; the remainder is the
                    # RADIO key (legacy ``radio_model.*`` or native
                    # ``embeddings.*``/``encoder.*``).
                    hf_key = name[len("vision_model.") :]
                    vision_weights.append((hf_key, w.detach().clone()))
                elif is_sound_weights(name):
                    if not load_multimodal_weights:
                        continue
                    assert self.sound_encoder is not None
                    sound_weights.append((name, w.detach().clone()))
                elif is_vision_norm_weights(name):
                    if not load_multimodal_weights:
                        continue
                    param_name = name.removeprefix(vision_norm_prefix)
                    assert param_name in vision_norm_params, (
                        f"Unexpected vision LayerNorm weight: {name}"
                    )
                    with torch.no_grad():
                        default_weight_loader(vision_norm_params[param_name], w)

        # Fully drain the generator so every mm tensor is buffered, even if
        # the LLM loader stops iterating early.
        llm_weights_iter = llm_weights_gen()
        self.language_model.load_weights(llm_weights_iter)
        for _ in llm_weights_iter:
            pass

        if load_multimodal_weights:
            for trimmed_name, w in adapter_weights:
                # Load vision-language adapter weights directly
                param = adapter_dict[trimmed_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                with torch.no_grad():
                    weight_loader(param, w)
            self.vision_model.load_weights(vision_weights)
            if self.sound_encoder is not None and len(sound_weights) > 0:
                self.sound_encoder.load_weights(sound_weights)

    def get_vit_model_from_radio_config(
        self,
        hf_config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        hf_config_vision = hf_config.vision_config
        preferred_resolution = getattr(hf_config_vision, "preferred_resolution", None)
        image_size = preferred_resolution[0] if preferred_resolution else 224
        patch_size = getattr(hf_config_vision, "patch_size", 16)

        # video_temporal_patch_size and separate_video_embedder are
        # top-level vision_config attributes, not inside args.
        video_temporal_patch_size = (
            getattr(hf_config_vision, "video_temporal_patch_size", None) or 1
        )
        if video_temporal_patch_size > 1 and not getattr(
            hf_config_vision, "separate_video_embedder", True
        ):
            raise NotImplementedError(
                "Only separate_video_embedder=True is supported for"
                " temporal compression (video_temporal_patch_size > 1)"
            )

        radio_config = radio_config_from_args(
            hf_config_vision.args,
            image_size=image_size,
            patch_size=patch_size,
            norm_mean=hf_config.norm_mean,
            norm_std=hf_config.norm_std,
            video_temporal_patch_size=video_temporal_patch_size,
        )

        return RadioModel(config=radio_config, quant_config=quant_config, prefix=prefix)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: "VllmConfig"):
        text_config = vllm_config.model_config.hf_config.text_config
        temp_vllm_config = vllm_config.with_hf_config(text_config)
        return NemotronHForCausalLM.get_mamba_state_shape_from_config(temp_vllm_config)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: "VllmConfig"):
        text_config = vllm_config.model_config.hf_config.text_config
        temp_vllm_config = vllm_config.with_hf_config(text_config)
        return NemotronHForCausalLM.get_mamba_state_dtype_from_config(temp_vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        return NemotronHForCausalLM.get_mamba_state_copy_func()

    # -- SupportsEncoderCudaGraph protocol methods --

    @property
    def _supports_video_encoder_cudagraph(self) -> bool:
        """Whether video shares the fixed-tile image CUDA graph path.

        Disabled for dynamic-resolution checkpoints, temporal tubelet
        compression (T > 1), EVS token pruning, and aspect-preserving or
        custom-sized video frames whose resolution can differ from
        ``force_image_size``.
        """
        if self.dynamic_resolution:
            return False
        if self.video_temporal_patch_size != 1:
            return False
        if self.video_pruning_rate is not None and self.video_pruning_rate > 0.0:
            return False
        vision_config = getattr(self.config, "vision_config", self.config)
        return (
            getattr(vision_config, "video_target_num_patches", None) is None
            and getattr(vision_config, "video_target_img_size", None) is None
        )

    @property
    def _encoder_input_dtype(self) -> torch.dtype | None:
        return self.input_norm.input_dtype if self.input_norm is not None else None

    @property
    def _downsample_factor(self) -> int:
        return int(round(1 / self.downsample_ratio))

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        out_hidden_size = int(self.config.text_config.hidden_size)
        disabled_cfg = EncoderCudaGraphConfig(
            modalities=[],
            buffer_keys=[],
            out_hidden_size=out_hidden_size,
        )
        missing_types = (StageMissingLayer, PPMissingLayer)
        captured_modules: list[nn.Module] = [self.vision_model, self.mlp1]
        if self.vision_final_layernorm is not None:
            captured_modules.append(self.vision_final_layernorm)
        if self.input_norm is not None:
            captured_modules.append(self.input_norm)
        if any(isinstance(m, missing_types) for m in captured_modules):
            return disabled_cfg

        # Non-UVA CPU offloading stages temporary H2D copies per call; dynamic
        # FP8 attention scales mutate Python state and reduce across padded
        # tokens.
        weights_on_accelerator = all(
            p.device.type != "cpu"
            for module in captured_modules
            for p in module.parameters()
        )
        encoder_layers = self.vision_model.encoder.layer
        has_dynamic_fp8 = any(
            bool(getattr(layer.attention.attn, "_fp8_dynamic_scale", False))
            for layer in encoder_layers
        )
        attn_backend = (
            encoder_layers[0].attention.attn.attn_backend
            if len(encoder_layers) > 0
            else None
        )
        # Dynamic-resolution attention uses packed varlen cu_seqlens, where
        # TORCH_SDPA splits sequences via host .tolist() (not capturable).
        # RadioAttention also does not pass FlashInfer sequence_lengths.
        capturable_backends = {
            AttentionBackendEnum.FLASH_ATTN,
            AttentionBackendEnum.ROCM_AITER_FA,
            AttentionBackendEnum.TRITON_ATTN,
        }
        if not self.dynamic_resolution:
            capturable_backends.add(AttentionBackendEnum.TORCH_SDPA)
        attn_backend_safe = attn_backend is None or attn_backend in capturable_backends
        if not (weights_on_accelerator and not has_dynamic_fp8 and attn_backend_safe):
            return disabled_cfg

        if self.dynamic_resolution:
            return EncoderCudaGraphConfig(
                modalities=["image"],
                buffer_keys=[
                    "pixel_values_flat",
                    "pos_embeds",
                    "input_gather_idx",
                    "output_gather_idx",
                    "cu_seqlens",
                    "max_seqlen",
                ],
                out_hidden_size=out_hidden_size,
                eager_fallback_fast_path=True,
            )

        modalities = (
            ["image", "video"] if self._supports_video_encoder_cudagraph else ["image"]
        )
        return EncoderCudaGraphConfig(
            modalities=modalities,
            buffer_keys=["pixel_values_flat"],
            out_hidden_size=out_hidden_size,
            paths={
                "default": EncoderCudaGraphPathConfig(
                    min_token_budget=self.num_image_token,
                )
            },
            eager_fallback_fast_path=True,
        )

    def get_input_modality(self, mm_kwargs: dict[str, Any]) -> str:
        if (
            "pixel_values_flat_video" in mm_kwargs
            or "pixel_values_raw_video" in mm_kwargs
        ):
            return "video"
        return "image"

    def get_max_frames_per_video(self) -> int:
        return 1 if self._supports_video_encoder_cudagraph else 0

    def get_encoder_cudagraph_budget_range(
        self,
        vllm_config: VllmConfig,
    ) -> tuple[int, int]:
        max_budget = min(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.model_config.max_model_len,
        )
        if self.dynamic_resolution:
            r = self._downsample_factor
            vision_args = self.config.vision_config.args
            min_patches = int(vision_args["min_num_patches"])
            max_patches = int(vision_args.get("max_num_patches") or 0)
            if max_patches > 0:
                min_patches = min(min_patches, max_patches)
            min_tokens = max(1, min_patches // (r * r))
            return (min(min_tokens, max_budget), max_budget)

        min_budget = self.num_image_token
        return (min_budget, max(min_budget, max_budget))

    def _get_num_patches_list(self, mm_kwargs: dict[str, Any]) -> list[int]:
        """Return per-item tile/patch counts as a plain list of ints."""
        patches_key = (
            "video_num_patches"
            if self.get_input_modality(mm_kwargs) == "video"
            else "image_num_patches"
        )
        patches = mm_kwargs[patches_key]
        if isinstance(patches, torch.Tensor):
            return [int(n) for n in patches.tolist()]
        return [int(n) for n in patches]

    def get_encoder_cudagraph_item_specs(
        self,
        mm_kwargs: dict[str, Any],
    ) -> list[EncoderItemSpec]:
        patches_list = self._get_num_patches_list(mm_kwargs)
        if self.dynamic_resolution:
            raw_tokens = mm_kwargs["num_tokens_per_image"]
            tokens_list = (
                [int(t) for t in raw_tokens.tolist()]
                if isinstance(raw_tokens, torch.Tensor)
                else [int(t) for t in raw_tokens]
            )
            return [
                EncoderItemSpec(input_size=n_patches, output_tokens=n_tokens)
                for n_patches, n_tokens in zip(patches_list, tokens_list, strict=True)
            ]

        return [
            EncoderItemSpec(
                input_size=n,
                output_tokens=n * self.num_image_token,
            )
            for n in patches_list
        ]

    @staticmethod
    def _select_seq(val: Any, indices: list[int]) -> Any:
        if not indices:
            return val[:0] if isinstance(val, torch.Tensor) else []
        if isinstance(val, torch.Tensor):
            return val[indices]
        return [val[i] for i in indices]

    @staticmethod
    def _slice_flat_by_counts(
        tensor: torch.Tensor,
        counts: list[int],
        indices: list[int],
    ) -> torch.Tensor:
        cum_counts = [0]
        for count in counts:
            cum_counts.append(cum_counts[-1] + count)
        parts = [tensor[cum_counts[i] : cum_counts[i + 1]] for i in indices]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def select_encoder_cudagraph_items(
        self,
        mm_kwargs: dict[str, Any],
        indices: list[int],
    ) -> dict[str, Any]:
        modality = self.get_input_modality(mm_kwargs)
        patches_list = self._get_num_patches_list(mm_kwargs)

        if self.dynamic_resolution:
            pv_key = (
                "pixel_values_raw"
                if "pixel_values_raw" in mm_kwargs
                else "pixel_values_flat"
            )
            meta_keys: tuple[str, ...] = (
                "image_num_patches",
                "imgs_sizes",
                "num_tokens_per_image",
            )
            per_item_pv = pv_key == "pixel_values_raw"
        elif modality == "video":
            pv_key = (
                "pixel_values_raw_video"
                if "pixel_values_raw_video" in mm_kwargs
                else "pixel_values_flat_video"
            )
            meta_keys = (
                ("video_num_patches", "video_frame_sizes")
                if "video_frame_sizes" in mm_kwargs
                else ("video_num_patches",)
            )
            pv_val = mm_kwargs[pv_key]
            per_item_pv = isinstance(pv_val, (list, tuple)) or pv_val.ndim == 5
        else:
            pv_key = "pixel_values_flat"
            meta_keys = ("image_num_patches",)
            per_item_pv = False

        pixel_values = mm_kwargs[pv_key]
        if indices == list(range(len(patches_list))):
            return {pv_key: pixel_values, **{k: mm_kwargs[k] for k in meta_keys}}

        if not indices:
            selected_pv: Any = (
                [] if isinstance(pixel_values, (list, tuple)) else pixel_values[:0]
            )
        elif per_item_pv:
            # Keep per-item views in a list to avoid fancy-indexing copies on
            # 5D GPU video tensors.
            selected_pv = [pixel_values[i] for i in indices]
        else:
            selected_pv = self._slice_flat_by_counts(
                pixel_values, patches_list, indices
            )

        return {
            pv_key: selected_pv,
            **{k: self._select_seq(mm_kwargs[k], indices) for k in meta_keys},
        }

    def _flatten_static_pixel_values(self, mm_kwargs: dict[str, Any]) -> torch.Tensor:
        if "pixel_values_raw_video" in mm_kwargs:
            raw_videos = mm_kwargs["pixel_values_raw_video"]
            frame_sizes = mm_kwargs["video_frame_sizes"]
            resized = [
                self._resize_raw_pixels(frames, size)
                for frames, size in zip(raw_videos, frame_sizes, strict=True)
            ]
            return resized[0] if len(resized) == 1 else torch.cat(resized, dim=0)

        if "pixel_values_flat_video" in mm_kwargs:
            pv = mm_kwargs["pixel_values_flat_video"]
            if isinstance(pv, torch.Tensor):
                return pv.flatten(0, 1) if pv.ndim == 5 else pv
            return pv[0] if len(pv) == 1 else torch.cat(pv, dim=0)

        return mm_kwargs["pixel_values_flat"]

    def _prepare_dynamic_pixel_values(self, mm_kwargs: dict[str, Any]) -> torch.Tensor:
        if "pixel_values_raw" in mm_kwargs:
            resized = [
                self._resize_raw_pixels(image[None], size)[0]
                for image, size in zip(
                    mm_kwargs["pixel_values_raw"],
                    mm_kwargs["imgs_sizes"],
                    strict=True,
                )
            ]
            return DynamicResolutionImageTiler.stack(resized, self.patch_size)[0]
        return mm_kwargs["pixel_values_flat"]

    def _build_dynamic_gather_metadata(
        self,
        imgs_sizes: list[tuple[int, int]],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build GPU gather indices and cu_seqlens for dynamic-resolution replay.

        ``input_gather_idx`` assembles per-image ``[cls_register_token, patches]``
        from ``cat([cls_register_token, patches_all], dim=0)``.
        ``output_gather_idx`` strips ``cls_register_token`` and reorders each
        image's spatial patches into ``pixel_shuffle`` order in one gather.
        """
        patch_size = self.patch_size
        r = self._downsample_factor
        num_skip = self.vision_model.embeddings.num_skip
        ps_v1 = self.ps_version == "v1"

        input_parts: list[torch.Tensor] = []
        output_parts: list[torch.Tensor] = []
        cu_seqlens_list = [0]
        cls_indices = (
            torch.arange(num_skip, dtype=torch.int64) if num_skip > 0 else None
        )

        patch_offset = 0
        enc_offset = 0
        for h_px, w_px in imgs_sizes:
            h = h_px // patch_size
            w = w_px // patch_size
            n_patches = h * w

            if cls_indices is not None:
                input_parts.append(cls_indices)
            input_parts.append(
                torch.arange(
                    num_skip + patch_offset,
                    num_skip + patch_offset + n_patches,
                    dtype=torch.int64,
                )
            )

            base = enc_offset + num_skip
            grid = torch.arange(base, base + n_patches, dtype=torch.int64).view(
                h // r, r, w // r, r
            )
            perm = (2, 0, 1, 3) if ps_v1 else (0, 2, 1, 3)
            output_parts.append(grid.permute(*perm).reshape(-1))

            patch_offset += n_patches
            enc_offset += num_skip + n_patches
            cu_seqlens_list.append(enc_offset)

        input_gather_idx = async_tensor_h2d(
            torch.cat(input_parts, dim=0), device=device, dtype=torch.int64
        )
        output_gather_idx = async_tensor_h2d(
            torch.cat(output_parts, dim=0), device=device, dtype=torch.int64
        )
        cu_seqlens = async_tensor_h2d(cu_seqlens_list, device=device, dtype=torch.int32)
        return input_gather_idx, output_gather_idx, cu_seqlens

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
        del max_frames_per_batch, path, axis_keys
        input_dtype = self._encoder_input_dtype or dtype
        if self.dynamic_resolution:
            r = self._downsample_factor
            total_patches = token_budget * r * r
            emb = self.vision_model.embeddings
            num_skip = emb.num_skip
            max_seq_total = total_patches + max_batch_size * num_skip
            single_img_seq = total_patches + num_skip
            patch_dim = 3 * self.patch_size * self.patch_size

            pixel_values_flat = torch.zeros(
                (total_patches, patch_dim), device=device, dtype=input_dtype
            )
            pos_embeds = torch.zeros(
                (total_patches, emb.embed_dim),
                device=device,
                dtype=emb.position_embedding.dtype,
            )
            input_gather_idx = torch.zeros(
                max_seq_total, device=device, dtype=torch.int64
            )
            input_gather_idx[:single_img_seq] = torch.arange(
                single_img_seq, device=device, dtype=torch.int64
            )
            output_gather_idx = torch.arange(
                num_skip, num_skip + total_patches, device=device, dtype=torch.int64
            )
            cu_seqlens = torch.full(
                (max_batch_size + 1,),
                single_img_seq,
                device=device,
                dtype=torch.int32,
            )
            cu_seqlens[0] = 0
            # Keep max_seqlen on CPU so vit_attn_wrappers reads it without GPU sync.
            max_seqlen = torch.tensor(single_img_seq, dtype=torch.int32)
            return EncoderCudaGraphCaptureInputs(
                values={
                    "pixel_values_flat": pixel_values_flat,
                    "pos_embeds": pos_embeds,
                    "input_gather_idx": input_gather_idx,
                    "output_gather_idx": output_gather_idx,
                    "cu_seqlens": cu_seqlens,
                    "max_seqlen": max_seqlen,
                }
            )

        total_tiles = max(1, cdiv(token_budget, self.num_image_token))
        image_size = self.config.force_image_size
        dummy_pixel_values = torch.zeros(
            (total_tiles, 3, image_size, image_size),
            device=device,
            dtype=input_dtype,
        )
        return EncoderCudaGraphCaptureInputs(
            values={"pixel_values_flat": dummy_pixel_values}
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        del max_batch_size, max_frames_per_batch, path
        if self.dynamic_resolution:
            pixel_values_flat = self._prepare_dynamic_pixel_values(mm_kwargs)
            imgs_sizes = mm_kwargs["imgs_sizes"]
            emb = self.vision_model.embeddings
            pos_embeds = (
                emb._get_pos_enc(1, input_size=imgs_sizes[0]).squeeze(0)
                if len(imgs_sizes) == 1
                else torch.cat(
                    [emb._get_pos_enc(1, input_size=size) for size in imgs_sizes],
                    dim=1,
                ).squeeze(0)
            )
            input_gather_idx, output_gather_idx, cu_seqlens = (
                self._build_dynamic_gather_metadata(
                    imgs_sizes, device=pixel_values_flat.device
                )
            )
            return EncoderCudaGraphReplayBuffers(
                values={
                    "pixel_values_flat": pixel_values_flat,
                    "pos_embeds": pos_embeds,
                    "input_gather_idx": input_gather_idx,
                    "output_gather_idx": output_gather_idx,
                    "cu_seqlens": cu_seqlens,
                    "max_seqlen": None,
                }
            )

        return EncoderCudaGraphReplayBuffers(
            values={"pixel_values_flat": self._flatten_static_pixel_values(mm_kwargs)}
        )

    def _forward_dynamic_cudagraph(
        self,
        pixel_values_flat: torch.Tensor,
        pos_embeds: torch.Tensor,
        input_gather_idx: torch.Tensor,
        output_gather_idx: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
    ) -> torch.Tensor:
        emb = self.vision_model.embeddings
        pixel_values = self._normalize_pixel_values(pixel_values_flat.unsqueeze(0))
        patches = emb.patch_projection(pixel_values).squeeze(0) + pos_embeds
        if emb.num_skip > 0:
            tokens_pool = torch.cat([emb.cls_register_token, patches], dim=0)
        else:
            tokens_pool = patches
        hidden_states = emb.patch_normalizer(
            tokens_pool.index_select(0, input_gather_idx).unsqueeze(0)
        )
        encoder_outputs = self.vision_model.encoder(
            hidden_states,
            mask_meta=MaskMetadata(cu_seqlens=cu_seqlens, max_seqlen=max_seqlen),
        )
        vit_embeds = encoder_outputs.squeeze(0).index_select(0, output_gather_idx)
        vit_embeds = vit_embeds.to(dtype=torch.bfloat16)
        if self.vision_final_layernorm is not None:
            vit_embeds = self.vision_final_layernorm(vit_embeds)
        r = self._downsample_factor
        vit_embeds = vit_embeds.reshape(-1, vit_embeds.shape[-1] * r * r)
        return self.mlp1(vit_embeds)

    def encoder_cudagraph_forward(
        self,
        values: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        del path
        if self.dynamic_resolution:
            return self._forward_dynamic_cudagraph(
                pixel_values_flat=values["pixel_values_flat"],
                pos_embeds=values["pos_embeds"],
                input_gather_idx=values["input_gather_idx"],
                output_gather_idx=values["output_gather_idx"],
                cu_seqlens=values["cu_seqlens"],
                max_seqlen=values["max_seqlen"],
            )
        out = self.extract_feature(values["pixel_values_flat"])
        return out.view(-1, self.config.text_config.hidden_size)

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        del path
        if self.dynamic_resolution:
            pixel_values_flat = self._prepare_dynamic_pixel_values(mm_kwargs)
            out = self.extract_feature_dynamic(
                pixel_values_flat.unsqueeze(0), mm_kwargs["imgs_sizes"]
            )
            return out.view(-1, self.config.text_config.hidden_size)
        out = self.extract_feature(self._flatten_static_pixel_values(mm_kwargs))
        return out.view(-1, self.config.text_config.hidden_size)
