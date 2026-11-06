# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gemma 4 multimodal model (image + audio + video support).

Adds vision tower, audio tower, and multimodal embedders on top of the
text-only Gemma4ForCausalLM.  The vision tower is native (see
gemma4_vision.py) and encodes all images of a batch as one packed sequence;
the audio tower is loaded via AutoModel.from_config.

Video support:  Gemma4 does **not** have a native video tower.  Videos are
decomposed into timestamped image frames (up to 32 frames at 70 soft tokens
each) and fed through the same vision tower as regular images.  The
processor inserts `mm:ss` timestamps between frames so the model can
reason about temporal order.
"""

import dataclasses
import itertools
import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, cast

import numpy as np
import torch
from PIL import Image as PILImage
from torch import nn
from transformers import AutoModel, BatchFeature
from transformers.models.gemma4 import (
    Gemma4Config,
    Gemma4Processor,
    Gemma4VisionConfig,
)
from transformers.models.gemma4.configuration_gemma4 import (
    Gemma4AudioConfig,
    Gemma4TextConfig,
)
from transformers.models.gemma4.image_processing_gemma4 import (
    get_aspect_ratio_preserving_size,
)

from vllm.config import VllmConfig
from vllm.config.model import get_served_model_name
from vllm.config.multimodal import MultiModalDummyOptions, VideoDummyOptions
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.inputs import MultiModalDataDict
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models.gemma3n_mm import batch_audio_features
from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM
from vllm.model_executor.models.gemma4_vision import (
    Gemma4VisionModel,
    Gemma4VisionRMSNorm,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.transformers.utils import recursive_replace_linear
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItem,
    MultiModalKwargsItems,
    VideoItem,
)
from vllm.multimodal.parse import (
    AudioProcessorItems,
    ImageProcessorItems,
    MultiModalDataItems,
    MultiModalDataParser,
)
from vllm.multimodal.processing import BaseDummyInputsBuilder
from vllm.multimodal.processing.context import (
    estimate_video_pixel_element_size,
    get_video_frame_dimensions,
    validate_video_preprocessing_budget,
)
from vllm.multimodal.processing.processor import (
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.sequence import IntermediateTensors
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.utils.torch_utils import async_tensor_h2d

from .interfaces import (
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsEncoderCudaGraph,
    SupportsLoRA,
    SupportsMultiModal,
    SupportsPP,
    SupportsQuant,
)
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
    scatter_output_slices,
)
from .vision import (
    get_load_balance_assignment,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization import QuantizationConfig
    from vllm.v1.worker.encoder_cudagraph_defs import (
        EncoderCudaGraphCaptureInputs,
        EncoderCudaGraphConfig,
        EncoderCudaGraphReplayBuffers,
        EncoderItemSpec,
    )

logger = init_logger(__name__)


def _get_tower_quant_config(
    tower_config: Any,
    quant_config: "QuantizationConfig | None",
) -> "QuantizationConfig | None":
    # BNB/torchao/compressed-tensors handle arbitrary sizes; other methods
    # (Marlin, FP8, …) require dimensions divisible by 64.
    # TODO(mgoin): remove this by fixing kernel padding.
    if quant_config and quant_config.get_name() in [
        "bitsandbytes",
        "torchao",
        "compressed-tensors",
    ]:
        return quant_config
    # The audio config has no intermediate_size; treat it as always divisible.
    intermediate_size = getattr(tower_config, "intermediate_size", None)
    quantizable = tower_config.hidden_size % 64 == 0 and (
        intermediate_size is None or intermediate_size % 64 == 0
    )
    return quant_config if quantizable else None


# Video constants — match transformers Gemma4VideoProcessor defaults.
_SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)
_VIDEO_MAX_SOFT_TOKENS = 70  # soft tokens per video frame (vs 280 for images)
_VIDEO_MAX_FRAMES = 32  # max sampled frames per video
# The processor fills max_soft_tokens up to rounding: an image or frame has
# at least half of them, so at least this many with the smallest setting.
_MIN_SOFT_TOKENS = _SUPPORTED_SOFT_TOKENS[0] // 2
# Soft tokens per eager vision tower call; bounds the tower's peak activations.
_MAX_SOFT_TOKENS_PER_CALL = 4 * _SUPPORTED_SOFT_TOKENS[-1]


def _tower_lora_enabled(vllm_config: VllmConfig) -> bool:
    lora_config = vllm_config.lora_config
    return lora_config is not None and lora_config.enable_tower_connector_lora


def _video_patch_bytes(
    video: Any,
    frame_count: int,
    processor: Any,
    kwargs: Mapping[str, Any],
) -> int:
    height, width, channels = get_video_frame_dimensions(video)
    patch_size = kwargs.get("patch_size", processor.patch_size)
    pooling_kernel_size = kwargs.get(
        "pooling_kernel_size", processor.pooling_kernel_size
    )
    max_soft_tokens = kwargs.get("max_soft_tokens", processor.max_soft_tokens)
    if min(patch_size, pooling_kernel_size, max_soft_tokens) <= 0:
        raise ValueError(
            "Video patch, pooling, and soft token limits must be positive."
        )

    patch_count = max_soft_tokens * pooling_kernel_size**2
    if not kwargs.get("do_resize", processor.do_resize):
        patch_count = max(patch_count, (height // patch_size) * (width // patch_size))

    return (
        frame_count
        * patch_count
        * patch_size**2
        * channels
        * estimate_video_pixel_element_size(video, processor, kwargs)
    )


def _get_max_soft_tokens(
    merged_kwargs: Mapping[str, object],
) -> tuple[object | None, bool]:
    """Return configured image max_soft_tokens and whether it is top-level."""
    val = merged_kwargs.get("max_soft_tokens")
    if val is not None:
        return val, True

    images_kwargs = merged_kwargs.get("images_kwargs")
    if isinstance(images_kwargs, Mapping):
        return images_kwargs.get("max_soft_tokens"), False

    return None, False


def _get_do_resize(merged_kwargs: Mapping[str, object], default: bool) -> bool:
    do_resize = merged_kwargs.get("do_resize", default)
    images_kwargs = merged_kwargs.get("images_kwargs")
    if isinstance(images_kwargs, Mapping):
        do_resize = images_kwargs.get("do_resize", do_resize)
    return bool(do_resize)


def _num_valid_patches(
    pixel_position_ids: torch.Tensor | Sequence[torch.Tensor],
) -> list[int]:
    """Patches of each image, without the padding the processor appends
    (position -1)."""
    return [int((pp[:, 0] >= 0).sum()) for pp in pixel_position_ids]


# ---------------------------------------------------------------------------
# Input schema
# ---------------------------------------------------------------------------


class Gemma4ImagePixelInputs(TensorSchema):
    """Pre-patchified image inputs from the Gemma4 image processor.

    Dimensions:
        - bn: Batch size * number of images
        - np: Number of patches (max_patches = max_soft_tokens * pooling_kernel_size²)
        - pp: Patch pixels (patch_size² * 3)

    The Gemma4 image processor outputs pixel_values as
    (batch, max_patches, patch_pixels) — already patchified with
    zero-padding for patches beyond the real image content.
    pixel_position_ids provides (x, y) coordinates per patch,
    with (-1, -1) for padding patches.
    """

    type: Literal["pixel_values"] = "pixel_values"
    pixel_values: Annotated[
        torch.Tensor | list[torch.Tensor],
        TensorShape("bn", "np", "pp", dynamic_dims={"np"}),
    ]
    pixel_position_ids: Annotated[
        torch.Tensor | list[torch.Tensor],
        TensorShape("bn", "np", 2, dynamic_dims={"np"}),
    ]


class Gemma4AudioInputs(TensorSchema):
    """Dimensions:
    - bn: Batch size * number of audios
    - s: Sequence length (MEL spectrogram frames)
    - f: Number of features (MEL bins)
    """

    type: Literal["audio"] = "audio"
    input_features_padded: Annotated[
        torch.Tensor, TensorShape("bn", "s", "f", dynamic_dims={"s"})
    ]
    input_features_mask: Annotated[
        torch.Tensor, TensorShape("bn", "s", dynamic_dims={"s"})
    ]


Gemma4ImageInputs = Gemma4ImagePixelInputs


class Gemma4VideoInputs(TensorSchema):
    """Video frame inputs — same tensor format as image inputs.

    Gemma4 has no separate video tower; video frames are processed
    through the vision tower at lower resolution (max_soft_tokens=70).
    """

    type: Literal["pixel_values_videos"] = "pixel_values_videos"
    pixel_values_videos: Annotated[
        torch.Tensor,
        TensorShape("bn", "np", "pp"),
    ]
    pixel_position_ids_videos: Annotated[
        torch.Tensor,
        TensorShape("bn", "np", 2),
    ]
    video_frame_counts: Annotated[torch.Tensor, TensorShape("nv")]


# ---------------------------------------------------------------------------
# Processing info
# ---------------------------------------------------------------------------


class Gemma4ProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config(Gemma4Config)

    def get_default_tok_params(self):
        """Gemma4's chat template already embeds a literal `<bos>` token in
        the rendered text.  If `add_special_tokens=True` (the base-class
        default), the tokenizer prepends *another* BOS, producing a
        `[2, 2, ...]` double-BOS sequence that the model was not trained on.

        Setting `add_special_tokens=False` here prevents the duplicate and
        ensures both `llm.generate()` and the chat/completions API behave
        correctly for IT models. For PT models (without chat template), we
        keep the default (True) to ensure BOS is added for raw prompts.
        """
        tokenizer = self.ctx.get_tokenizer()
        has_chat_template = getattr(tokenizer, "chat_template", None) is not None

        params = super().get_default_tok_params()
        if has_chat_template:
            params = params.with_kwargs(add_special_tokens=False)
        return params

    def get_hf_processor(self, **kwargs: object) -> Gemma4Processor:
        return self.ctx.get_hf_processor(
            Gemma4Processor,
            **kwargs,
        )

    def has_audio(self) -> bool:
        return self.get_hf_config().audio_config is not None

    def validate_num_items(self, modality: str, num_items: int) -> None:
        if modality == "audio" and num_items > 0 and not self.has_audio():
            model_config = self.ctx.model_config
            model = get_served_model_name(
                model_config.model, model_config.served_model_name
            )
            raise ValueError(
                f"Audio input was provided but the model "
                f"'{model}' does not have an audio tower. "
                f"Audio inference is only supported for Gemma4 "
                f"models that include an audio_config "
                f"(i.e., models that include an audio_config)."
            )
        super().validate_num_items(modality, num_items)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        limits: dict[str, int | None] = {"image": None}
        if self.has_audio():
            limits["audio"] = None
        limits["video"] = None
        return limits

    def get_mm_max_tokens_per_item(
        self, seq_len: int, mm_counts: Mapping[str, int]
    ) -> Mapping[str, int] | None:
        # Upper bound: the pooler outputs max_soft_tokens slots per image.
        # After padding is stripped the actual count is ≤ this value, but
        # vLLM needs the max for memory planning.
        tokens: dict[str, int] = {"image": self.get_max_image_soft_tokens()}
        if self.has_audio():
            # Audio max tokens from the processor's audio_seq_length.
            processor = self.get_hf_processor()
            tokens["audio"] = processor.audio_seq_length
        # Video: each frame ≤ 70 soft tokens + boi + eoi + ~6 ts tokens.
        num_frames = _VIDEO_MAX_FRAMES
        mm_config = self.ctx.model_config.get_multimodal_config()
        video_opts = mm_config.limit_per_prompt.get("video")
        if video_opts is not None and video_opts.num_frames is not None:
            num_frames = min(num_frames, video_opts.num_frames)
        tokens["video"] = num_frames * (_VIDEO_MAX_SOFT_TOKENS + 2 + 6)
        return tokens

    def get_default_image_soft_tokens(self) -> int:
        return self.get_hf_config().vision_config.default_output_length

    def get_max_image_soft_tokens(self) -> int:
        merged_kwargs = self.ctx.get_merged_mm_kwargs({})
        val, _ = _get_max_soft_tokens(merged_kwargs)
        if isinstance(val, int) and val in _SUPPORTED_SOFT_TOKENS:
            return val
        return self.get_default_image_soft_tokens()

    def get_dummy_size_for_soft_tokens(
        self,
        max_soft_tokens: int,
        do_resize: bool,
        max_width: int | None,
        max_height: int | None,
    ) -> tuple[int, int]:
        vision_cfg = self.get_hf_config().vision_config
        unit = vision_cfg.patch_size * vision_cfg.pooling_kernel_size
        if not do_resize:
            max_cols = max(max_width // unit, 1) if max_width else max_soft_tokens
            max_rows = max(max_height // unit, 1) if max_height else max_soft_tokens
            cols, rows = max(
                (
                    (min(max_cols, max_soft_tokens // r), r)
                    for r in range(1, min(max_rows, max_soft_tokens) + 1)
                ),
                key=lambda grid: (grid[0] * grid[1], min(grid)),
            )
            width, height = cols * unit, rows * unit
            return min(width, max_width or width), min(height, max_height or height)

        width_limit = max_width or max_soft_tokens * unit
        height_limit = max_height or max_soft_tokens * unit
        grids = sorted(
            (
                (max_soft_tokens // r, r)
                for r in range(1, max_soft_tokens + 1)
                if max_soft_tokens % r == 0
            ),
            key=lambda grid: (abs(grid[0] - grid[1]), -grid[0]),
        )
        exact = (
            (c * s, r * s)
            for c, r in grids
            for s in range(unit, 0, -1)
            if unit % s == 0 and c * s <= width_limit and r * s <= height_limit
        )
        if size := next(exact, None):
            return size
        return max(
            itertools.product(range(1, width_limit + 1), range(1, height_limit + 1)),
            key=lambda size: (
                self._compute_num_soft_tokens(*size, max_soft_tokens),
                size[0] * size[1],
            ),
        )

    def get_data_parser(self) -> MultiModalDataParser:
        kwargs: dict[str, Any] = {"video_needs_metadata": True}
        if self.has_audio():
            processor = self.get_hf_processor()
            kwargs["target_sr"] = processor.feature_extractor.sampling_rate
        return MultiModalDataParser(**kwargs)

    def _compute_num_soft_tokens(
        self,
        image_width: int,
        image_height: int,
        max_soft_tokens: int | None = None,
        do_resize: bool = True,
        *,
        is_video_frame: bool = False,
    ) -> int:
        """Compute the number of soft tokens the vision tower produces
        for an image of the given dimensions, after padding is stripped.

        Args:
            image_width: Width of the image in pixels.
            image_height: Height of the image in pixels.
            max_soft_tokens: Override for the vision config's
                `default_output_length`.  When *None*, the value from
                the model config is used.
            do_resize: Whether the image processor resizes the image.
            is_video_frame: Whether to describe the budget as fixed per frame.

        """
        vision_cfg = self.get_hf_config().vision_config
        patch_size = vision_cfg.patch_size
        pooling_kernel_size = vision_cfg.pooling_kernel_size

        if max_soft_tokens is None:
            max_soft_tokens = vision_cfg.default_output_length

        unit = patch_size * pooling_kernel_size
        if do_resize:
            image_height, image_width = get_aspect_ratio_preserving_size(
                height=image_height,
                width=image_width,
                patch_size=patch_size,
                max_patches=max_soft_tokens * pooling_kernel_size**2,
                pooling_kernel_size=pooling_kernel_size,
            )
        elif image_width % unit or image_height % unit:
            raise ValueError(
                f"Unresized dimensions {image_width}x{image_height} must both "
                f"be divisible by {unit}."
            )
        num_soft_tokens = (image_height // unit) * (image_width // unit)
        if not do_resize and num_soft_tokens > max_soft_tokens:
            budget = (
                f"fixed video frame limit: {max_soft_tokens}"
                if is_video_frame
                else f"max_soft_tokens={max_soft_tokens}"
            )
            raise ValueError(
                f"Unresized input requires {num_soft_tokens} soft tokens ({budget})."
            )
        return num_soft_tokens

    def get_image_repl(
        self,
        *,
        image_width: int,
        image_height: int,
        processor: Gemma4Processor | None,
        max_soft_tokens: int | None = None,
        do_resize: bool = True,
    ) -> PromptUpdateDetails:
        """Return the dynamic image token sequence for this image.

        Computes the exact number of soft tokens the vision tower will
        produce after stripping padding.

        Args:
            image_width: Width of the image in pixels.
            image_height: Height of the image in pixels.
            processor: The Gemma4 processor, when already constructed.
            max_soft_tokens: Override for the default token budget.
                When *None*, falls back to the model config value.
            do_resize: Whether the image processor resizes the image.

        """
        if processor is None:
            processor = self.get_hf_processor()

        num_soft = self._compute_num_soft_tokens(
            image_width,
            image_height,
            max_soft_tokens=max_soft_tokens,
            do_resize=do_resize,
        )
        config = self.get_hf_config()
        token_ids = (
            [config.boi_token_id]
            + [processor.image_token_id] * num_soft
            + [config.eoi_token_id]
        )
        return PromptUpdateDetails.select_token_id(token_ids, processor.image_token_id)

    @staticmethod
    def _compute_audio_num_tokens(
        num_samples: int, sampling_rate: int, audio_seq_length: int
    ) -> int:
        """Replicate the audio encoder's sequence-length arithmetic.

        Mirrors: mel framing (_unfold in Gemma4AudioFeatureExtractor)
        followed by two Conv2d subsampling layers (kernel=3, stride=2,
        semicausal padding top=1, bottom=1), capped at audio_seq_length.
        """
        frame_length = int(round(sampling_rate * 20.0 / 1000.0))
        hop_length = int(round(sampling_rate * 10.0 / 1000.0))
        frame_size_for_unfold = frame_length + 1
        pad_left = frame_length // 2
        padded_samples = num_samples + pad_left
        num_mel_frames = (padded_samples - frame_size_for_unfold) // hop_length + 1
        if num_mel_frames <= 0:
            return 0
        t = num_mel_frames
        for _ in range(2):
            t = (t + 2 - 3) // 2 + 1
        return min(t, audio_seq_length)

    def get_audio_repl(
        self,
        *,
        audio_len: int,
        processor: Gemma4Processor | None,
    ) -> PromptUpdateDetails:
        """Return the dynamic audio token sequence for this audio.

        Computes the number of soft tokens from the audio waveform
        length by replicating the audio encoder's sequence-length
        arithmetic (mel framing + two Conv2d subsampling layers).
        """
        if processor is None:
            processor = self.get_hf_processor()

        sampling_rate = processor.feature_extractor.sampling_rate
        num_tokens = self._compute_audio_num_tokens(
            audio_len, sampling_rate, processor.audio_seq_length
        )
        config = self.get_hf_config()
        token_ids = (
            [config.boa_token_id]
            + [processor.audio_token_id] * num_tokens
            + [getattr(config, "eoa_token_id", config.eoa_token_index)]
        )
        assert processor.audio_token_id is not None
        return PromptUpdateDetails.select_token_id(token_ids, processor.audio_token_id)

    def get_video_repl(
        self,
        *,
        timestamps: list[float],
        num_soft_tokens_per_frame: list[int],
        processor: Gemma4Processor,
    ) -> PromptUpdateDetails:
        """Build the full token replacement for one video.

        Produces the same interleaved sequence as the HF Gemma4Processor:
            mm:ss <boi><|video|>*N<eoi> mm:ss <boi><|video|>*N<eoi> ...
        """
        tokenizer = self.ctx.get_tokenizer()
        config = self.get_hf_config()

        boi_token_id = config.boi_token_id
        eoi_token_id = config.eoi_token_id
        video_token_id = processor.video_token_id

        all_token_ids: list[int] = []
        for i, (ts, n_tokens) in enumerate(zip(timestamps, num_soft_tokens_per_frame)):
            # mm:ss timestamp — matches transformers: int-truncated,
            # zero-padded.
            minutes = int(ts // 60)
            seconds = int(ts % 60)
            ts_str = f"{minutes:02d}:{seconds:02d}"

            prefix = f" {ts_str} " if i > 0 else f"{ts_str} "
            ts_token_ids = tokenizer.encode(prefix, add_special_tokens=False)
            all_token_ids.extend(ts_token_ids)

            all_token_ids.append(boi_token_id)
            all_token_ids.extend([video_token_id] * n_tokens)
            all_token_ids.append(eoi_token_id)

        return PromptUpdateDetails.select_token_id(all_token_ids, video_token_id)


# ---------------------------------------------------------------------------
# Dummy inputs builder
# ---------------------------------------------------------------------------


def _dummy_audio_num_samples(processor: Any) -> int:
    sampling_rate = processor.feature_extractor.sampling_rate
    max_duration_s = processor.audio_seq_length * processor.audio_ms_per_token / 1000.0
    return int(max_duration_s * sampling_rate)


class Gemma4DummyInputsBuilder(BaseDummyInputsBuilder[Gemma4ProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_images = mm_counts.get("image", 0)
        num_audios = mm_counts.get("audio", 0)
        num_videos = mm_counts.get("video", 0)
        processor = self.info.get_hf_processor()
        # Use image_token (<|image|>) with tab prefix — this is what the
        # Gemma4 chat template inserts per image (\t<|image|>).
        # _get_prompt_updates targets image_token and expands it to the
        # full_image_sequence.
        text = ("\t" + processor.image_token) * num_images
        if num_audios > 0 and processor.audio_token:
            text += processor.audio_token * num_audios
        if num_videos > 0:
            text += processor.video_token * num_videos
        return text

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions | None = None,
    ) -> MultiModalDataDict:
        num_audios = mm_counts.get("audio", 0)
        num_videos = mm_counts.get("video", 0)
        processor = self.info.get_hf_processor()
        image_overrides = mm_options.get("image") if mm_options else None
        img_width, img_height = self.info.get_dummy_size_for_soft_tokens(
            self.info.get_max_image_soft_tokens(),
            _get_do_resize(
                self.info.ctx.get_merged_mm_kwargs({}),
                processor.image_processor.do_resize,
            ),
            image_overrides.width if image_overrides else None,
            image_overrides.height if image_overrides else None,
        )

        data: dict[str, Any] = {
            "image": self._get_dummy_images(
                width=img_width,
                height=img_height,
                num_images=mm_counts.get("image", 0),
            ),
        }

        if num_audios > 0:
            audio_len = _dummy_audio_num_samples(processor)
            data["audio"] = self._get_dummy_audios(
                length=audio_len,
                num_audios=num_audios,
                overrides=mm_options.get("audio") if mm_options else None,
            )

        if num_videos > 0:
            video_overrides = mm_options.get("video") if mm_options else None
            video_mm_kwargs = {
                "images_kwargs": {},
                "max_soft_tokens": _VIDEO_MAX_SOFT_TOKENS,
            }
            frame_width, frame_height = self.info.get_dummy_size_for_soft_tokens(
                _VIDEO_MAX_SOFT_TOKENS,
                _get_do_resize(
                    self.info.ctx.get_merged_mm_kwargs(video_mm_kwargs),
                    self.info.get_hf_processor(
                        **video_mm_kwargs
                    ).image_processor.do_resize,
                ),
                video_overrides.width if video_overrides else None,
                video_overrides.height if video_overrides else None,
            )
            data["video"] = self._get_dummy_videos(
                width=frame_width,
                height=frame_height,
                num_frames=_VIDEO_MAX_FRAMES,
                num_videos=num_videos,
                overrides=video_overrides,
            )

        return data

    def _get_dummy_videos(  # type: ignore[override]
        self,
        *,
        width: int,
        height: int,
        num_frames: int,
        num_videos: int,
        overrides: VideoDummyOptions | None = None,
    ) -> list[VideoItem]:
        num_frames = max(num_frames, 2)
        videos = super()._get_dummy_videos(
            width=width,
            height=height,
            num_frames=num_frames,
            num_videos=num_videos,
            overrides=dataclasses.replace(overrides, width=None, height=None)
            if overrides
            else None,
        )
        videos = [v.copy() for v in videos]

        video_items: list[VideoItem] = []
        for video in videos:
            video_num_frames = video.shape[0]
            video_metadata = {
                "fps": 2.0,
                "duration": video_num_frames / 2.0,
                "total_num_frames": video_num_frames,
                "frames_indices": list(range(video_num_frames)),
                "video_backend": "opencv",
                "do_sample_frames": False,
            }
            video_items.append((video, video_metadata))

        return video_items


# ---------------------------------------------------------------------------
# Multimodal processor
# ---------------------------------------------------------------------------


class Gemma4MultiModalProcessor(BaseMultiModalProcessor[Gemma4ProcessingInfo]):
    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        hf_data, hf_kwargs, passthrough_data = self._get_hf_mm_inputs(
            mm_items, hf_kwargs
        )

        if not hf_data:
            return self._finalize_hf_mm_data(hf_data, hf_kwargs, passthrough_data)

        prompt_text = hf_data.pop("text")
        assert isinstance(prompt_text, str)

        merged_kwargs = self.info.ctx.get_merged_mm_kwargs(hf_kwargs)
        val, is_top_level_max_soft_tokens = _get_max_soft_tokens(merged_kwargs)

        if val is not None and val not in _SUPPORTED_SOFT_TOKENS:
            raise ValueError(
                f"Unsupported max_soft_tokens value: {val}. "
                f"Valid values are {_SUPPORTED_SOFT_TOKENS}."
            )

        if "images" in hf_data:
            image_processor = self.info.get_hf_processor(**hf_kwargs).image_processor
            if not _get_do_resize(merged_kwargs, image_processor.do_resize):
                images = mm_items.get_items("image", ImageProcessorItems)
                for item_idx in range(images.get_count()):
                    if images.get(item_idx) is None:
                        continue
                    image_size = images.get_image_size(item_idx)
                    self.info._compute_num_soft_tokens(
                        image_size.width,
                        image_size.height,
                        max_soft_tokens=val if isinstance(val, int) else None,
                        do_resize=False,
                    )

        # ---- VIDEO HANDLING ----
        # Gemma4 decomposes video into timestamped image frames.
        # Each frame is processed with max_soft_tokens=70 through the
        # same vision tower, matching transformers processing_gemma4.py.
        video_outputs: dict[str, Any] = {}
        if videos := hf_data.pop("videos", []):
            assert isinstance(videos, list)
            # Video frames go through the image processor with a video token cap.
            video_mm_kwargs = dict(
                hf_kwargs, images_kwargs={}, max_soft_tokens=_VIDEO_MAX_SOFT_TOKENS
            )
            frame_processor = self.info.get_hf_processor(**video_mm_kwargs)
            image_kwargs = self.info.ctx.get_hf_processor_kwargs(
                frame_processor, video_mm_kwargs, scope="images_kwargs"
            )

            video_do_resize = _get_do_resize(
                self.info.ctx.get_merged_mm_kwargs(video_mm_kwargs),
                frame_processor.image_processor.do_resize,
            )

            all_video_pixel_values: list[torch.Tensor] = []
            all_video_position_ids: list[torch.Tensor] = []
            video_tensor_bytes = 0
            video_num_soft_tokens_per_video: list[list[int]] = []
            video_timestamps_per_video: list[list[float]] = []
            video_frame_counts: list[int] = []

            for item in videos:
                video_array, metadata = item

                estimated_bytes = _video_patch_bytes(
                    video_array,
                    len(video_array),
                    frame_processor.image_processor,
                    image_kwargs,
                )
                validate_video_preprocessing_budget(
                    video_tensor_bytes + 2 * estimated_bytes
                )

                # Convert frames to PIL images
                if isinstance(video_array, np.ndarray):
                    frames = [
                        PILImage.fromarray(video_array[i])
                        for i in range(video_array.shape[0])
                    ]
                else:
                    frames = list(video_array)

                # Compute timestamps from metadata (same as transformers)
                fps = metadata.get("fps") or 24
                frame_indices = metadata.get("frames_indices", list(range(len(frames))))
                timestamps = [idx / fps for idx in frame_indices]

                dummy_prompt = ("\t" + frame_processor.image_token) * len(frames)

                # Compute soft tokens per frame
                num_soft_per_frame = []
                for img in frames:
                    w, h = img.size
                    n = self.info._compute_num_soft_tokens(
                        w,
                        h,
                        max_soft_tokens=_VIDEO_MAX_SOFT_TOKENS,
                        do_resize=video_do_resize,
                        is_video_frame=True,
                    )
                    num_soft_per_frame.append(n)

                frame_outputs = self.info.ctx.call_hf_processor(
                    frame_processor,
                    dict(text=dummy_prompt, **{"images": frames}),
                    video_mm_kwargs,
                )

                # Remap HF key name
                if "image_position_ids" in frame_outputs:
                    frame_outputs["pixel_position_ids"] = frame_outputs.pop(
                        "image_position_ids"
                    )

                video_pixels = frame_outputs["pixel_values"]
                video_tensor_bytes += (
                    video_pixels.untyped_storage().nbytes() + video_pixels.nbytes
                )
                validate_video_preprocessing_budget(video_tensor_bytes)
                all_video_pixel_values.append(video_pixels)
                all_video_position_ids.append(frame_outputs["pixel_position_ids"])

                video_num_soft_tokens_per_video.append(num_soft_per_frame)
                video_timestamps_per_video.append(timestamps)
                video_frame_counts.append(len(frames))

            # Videos were processed above, so drop their placeholders from the text.
            mm_counts = {**mm_items.get_all_counts(), "video": 0}
            prompt_text = self._get_hf_mm_text(mm_counts)

            video_outputs = {
                "pixel_values_videos": torch.cat(all_video_pixel_values, dim=0),
                "pixel_position_ids_videos": torch.cat(all_video_position_ids, dim=0),
                "video_frame_counts": torch.tensor(video_frame_counts),
                "video_num_soft_tokens": video_num_soft_tokens_per_video,
                "video_timestamps": video_timestamps_per_video,
            }

        # Warn if any audio waveform exceeds the model's max duration.
        if "audio" in hf_data:
            processor = self.info.get_hf_processor()
            sr = processor.feature_extractor.sampling_rate
            max_tokens = processor.audio_seq_length
            ms_per_tok = processor.audio_ms_per_token
            max_duration_s = max_tokens * ms_per_tok / 1000.0
            audios: Any = hf_data["audio"]
            if not isinstance(audios, (list, tuple)):
                audios = [audios]
            for waveform in audios:
                duration_s = len(waveform) / sr
                if duration_s > max_duration_s:
                    logger.warning(
                        "Audio duration exceeds max: %f > %f seconds",
                        duration_s,
                        max_duration_s,
                    )
        # vLLM's call_hf_processor (context.py) re-merges
        # mm_processor_kwargs from the model config on every call via:
        #   config_kwargs | incoming_kwargs  (right side wins)
        #
        # If we strip max_soft_tokens from incoming, the re-merge puts
        # back the config's global default (e.g. 280), ignoring any
        # per-prompt override.  Instead, we keep it in the kwargs with
        # the validated per-prompt value so it wins during the merge.
        #
        # NOTE: This requires a corresponding type annotation on the
        # HF side (Gemma4ProcessorKwargs.images_kwargs) so that
        # _merge_kwargs routes max_soft_tokens into images_kwargs.
        patched_mm_kwargs = dict(hf_kwargs)
        if val is not None and is_top_level_max_soft_tokens:
            patched_mm_kwargs["max_soft_tokens"] = val

        if hf_data:
            processed_data = self.info.ctx.call_hf_processor(
                self.info.get_hf_processor(**patched_mm_kwargs),
                dict(text=prompt_text, **hf_data),
                patched_mm_kwargs,
            )
        else:
            processed_data = BatchFeature()

        # HF uses 'image_position_ids'; vLLM uses 'pixel_position_ids'.
        # Remap here to keep a single translation point.
        if "image_position_ids" in processed_data:
            processed_data["pixel_position_ids"] = processed_data.pop(
                "image_position_ids"
            )

        if "input_features" in processed_data:
            # Unpad per-item so each item's cache entry is
            # self-contained. The batched() field config in
            # _get_mm_fields_config stacks equal-length items and leaves
            # the rest as a list; _process_audio_input re-pads that list
            # to the batch's max length.
            masks = processed_data["input_features_mask"]
            unpadded_features = [
                f[mask]
                for f, mask in zip(
                    processed_data["input_features"],
                    masks,
                )
            ]
            unpadded_masks = [mask[mask] for mask in masks]
            processed_data["input_features"] = unpadded_features
            processed_data["input_features_padded"] = unpadded_features
            processed_data["input_features_mask"] = unpadded_masks

        processed_data.update(video_outputs)
        return self._finalize_hf_mm_data(
            hf_data, hf_kwargs, passthrough_data, processed_data
        )

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        fields = dict(
            pixel_values=MultiModalFieldConfig.batched("image"),
            # Kept on the host: they size the packed sequences.
            pixel_position_ids=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
            input_features_padded=MultiModalFieldConfig.batched("audio"),
            input_features_mask=MultiModalFieldConfig.batched("audio"),
        )

        # Video fields: frames stored flat, split per video by
        # video_frame_counts.
        video_frame_counts = hf_inputs.get("video_frame_counts")
        if video_frame_counts is not None:
            vfc = video_frame_counts
            if not isinstance(vfc, torch.Tensor):
                vfc = torch.tensor(vfc)
            fields.update(
                pixel_values_videos=(
                    MultiModalFieldConfig.flat_from_sizes("video", vfc)
                ),
                pixel_position_ids_videos=(
                    MultiModalFieldConfig.flat_from_sizes(
                        "video", vfc, keep_on_cpu=True
                    )
                ),
                video_frame_counts=MultiModalFieldConfig.batched(
                    "video", keep_on_cpu=True
                ),
                video_num_soft_tokens=MultiModalFieldConfig.batched(
                    "video", keep_on_cpu=True
                ),
                video_timestamps=MultiModalFieldConfig.batched(
                    "video", keep_on_cpu=True
                ),
            )

        return fields

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        hf_processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)

        prompt_updates = []

        if "image" in mm_items:
            # Target image_token (<|image|>) — the single placeholder the
            # Gemma4 chat template inserts once per image in the prompt.
            # vLLM tokenizes the prompt without token expansion, so only
            # one image_token exists per image in the token stream.
            # The replacement expands it to the full image sequence
            # (boi + N×image_token + eoi, where N = max_soft_tokens).
            image_token_id = hf_processor.image_token_id

            def get_replacement_image(item_idx: int):
                images = mm_items.get_items("image", ImageProcessorItems)
                image_size = images.get_image_size(item_idx)
                # Resolve the effective max_soft_tokens by merging
                # per-prompt kwargs with the config-level defaults,
                # consistent with how _apply_hf_processor_main resolves it.
                # Without this merge, a missing per-prompt override
                # would fall back to vision_cfg.default_output_length
                # instead of the config's mm_processor_kwargs default.
                merged_kwargs = self.info.ctx.get_merged_mm_kwargs(
                    hf_processor_mm_kwargs,
                )
                val, _ = _get_max_soft_tokens(merged_kwargs)
                max_soft_tokens = (
                    val
                    if isinstance(val, int) and val in _SUPPORTED_SOFT_TOKENS
                    else None
                )
                do_resize = _get_do_resize(
                    merged_kwargs, hf_processor.image_processor.do_resize
                )
                return self.info.get_image_repl(
                    image_width=image_size.width,
                    image_height=image_size.height,
                    processor=hf_processor,
                    max_soft_tokens=max_soft_tokens,
                    do_resize=do_resize,
                )

            prompt_updates.append(
                PromptReplacement(
                    modality="image",
                    target=[image_token_id],
                    replacement=get_replacement_image,
                )
            )

        if "video" in mm_items:
            video_token_id = hf_processor.video_token_id

            def get_replacement_video(item_idx: int):
                out_item = out_mm_kwargs["video"][item_idx]
                timestamps_data = out_item["video_timestamps"].data
                if isinstance(timestamps_data, torch.Tensor):
                    timestamps_data = timestamps_data.tolist()
                if not isinstance(timestamps_data, list):
                    raise TypeError("video timestamps must be a list")
                timestamps: list[float] = []
                for timestamp in timestamps_data:
                    if not isinstance(timestamp, (int, float)):
                        raise TypeError("each video timestamp must be numeric")
                    timestamps.append(float(timestamp))

                num_soft_data = out_item["video_num_soft_tokens"].data
                if isinstance(num_soft_data, torch.Tensor):
                    num_soft_data = num_soft_data.tolist()
                if not isinstance(num_soft_data, list):
                    raise TypeError("video soft-token counts must be a list")
                num_soft: list[int] = []
                for count in num_soft_data:
                    if not isinstance(count, int):
                        raise TypeError(
                            "each video soft-token count must be an integer"
                        )
                    num_soft.append(count)
                return self.info.get_video_repl(
                    timestamps=timestamps,
                    num_soft_tokens_per_frame=num_soft,
                    processor=hf_processor,
                )

            prompt_updates.append(
                PromptReplacement(
                    modality="video",
                    target=[video_token_id],
                    replacement=get_replacement_video,
                )
            )

        if "audio" in mm_items:
            audio_token_id = hf_processor.audio_token_id

            def get_replacement_audio(item_idx: int):
                audios = mm_items.get_items("audio", AudioProcessorItems)
                audio_len = audios.get_audio_length(item_idx)
                return self.info.get_audio_repl(
                    audio_len=audio_len,
                    processor=hf_processor,
                )

            assert audio_token_id is not None
            prompt_updates.append(
                PromptReplacement(
                    modality="audio",
                    target=[audio_token_id],
                    replacement=get_replacement_audio,
                )
            )

        return prompt_updates

    # NOTE: Gemma3/Gemma3n override _apply_token_matches and
    # _find_mm_placeholders to merge adjacent newline tokens that arise
    # when full_image_sequence contains "\n\n" wrappers.  Gemma4's
    # full_image_sequence has NO newlines (just BOI + 280×image_token +
    # EOI), so the base class implementations work correctly as-is.


# ---------------------------------------------------------------------------
# Multimodal embedder
# ---------------------------------------------------------------------------


class Gemma4MultimodalEmbedder(nn.Module):
    """Projects vision/audio soft tokens into LM embedding space.

    Architecture:
        inputs_embeds → embedding_projection → embedding_post_projection_norm

    Unlike Gemma3n which has separate hard/soft embedding paths with
    per-path normalization and a learned embedding table, Gemma4 uses a
    simplified 2-layer design: a linear projection followed by RMSNorm
    (without learnable scale).  The checkpoint confirms this — only
    `embedding_projection.weight` exists; there is no embedding table
    or pre-projection norm weights.
    """

    def __init__(
        self,
        multimodal_config: Gemma4VisionConfig | Gemma4AudioConfig,
        text_config: Gemma4TextConfig,
        *,
        quant_config: "QuantizationConfig | None" = None,
        prefix: str = "",
    ):
        super().__init__()

        self.eps = multimodal_config.rms_norm_eps
        self.text_hidden_size = text_config.hidden_size

        # Audio tower uses output_proj_dims (1536) rather than hidden_size
        # (1024); vision uses hidden_size (768) directly.
        embedding_dim = (
            getattr(multimodal_config, "output_proj_dims", None)
            or multimodal_config.hidden_size
        )

        self.embedding_pre_projection_norm = RMSNorm(
            embedding_dim,
            eps=self.eps,
            has_weight=False,
        )

        self.embedding_projection = ReplicatedLinear(
            embedding_dim,
            self.text_hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "embedding_projection"),
        )

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Project soft tokens from a multimodal tower into LM space."""
        embs_normed = self.embedding_pre_projection_norm(inputs_embeds)
        embs_proj, _ = self.embedding_projection(embs_normed)
        return embs_proj


def _optimize_hf_multimodal_tower(tower: nn.Module) -> None:
    """Swap an HF tower's RMSNorm modules for the fused vllm_c one."""
    for module in tower.modules():
        for child_name, child in list(module.named_children()):
            if child.__class__.__name__ != "Gemma4RMSNorm":
                continue
            child_any: Any = child
            with_scale = bool(child_any.with_scale)
            hidden_size = int(
                child_any.weight.shape[0]
                if with_scale
                else getattr(module, "head_dim", getattr(module, "hidden_size", 1))
            )
            new_norm = Gemma4VisionRMSNorm(
                hidden_size,
                eps=float(
                    getattr(
                        child_any,
                        "variance_epsilon",
                        getattr(child_any, "eps", 1e-6),
                    )
                ),
                has_weight=with_scale,
                dtype=child_any.weight.dtype if with_scale else None,
            )
            if with_scale:
                new_norm.weight = child_any.weight
            setattr(module, child_name, new_norm)


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------


@MULTIMODAL_REGISTRY.register_processor(
    Gemma4MultiModalProcessor,
    info=Gemma4ProcessingInfo,
    dummy_inputs=Gemma4DummyInputsBuilder,
)
class Gemma4ForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsQuant,
    SupportsPP,
    SupportsLoRA,
    SupportsEagle3,
    SupportsEncoderCudaGraph,
):
    supports_encoder_tp_data = True
    is_3d_moe_weight: ClassVar[bool] = True
    # Gemma4 clamps mm_prefix bidirectional ranges to the sliding window
    # in-kernel (HF's (causal OR blockwise) AND sliding_window). The model
    # runner reads this to keep image bidirectional ranges that exceed the
    # window instead of dropping them (which would make image attention
    # causal-only for images larger than the sliding window).
    mm_prefix_clamp_sliding_window: bool = True
    supports_tower_connector_lora = True
    supports_mm_device_do_normalize = True

    packed_modules_mapping: dict[str, list[str]] = {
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

    # Maps checkpoint prefixes to vLLM module paths.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            # vision tower
            "model.vision_tower": "vision_tower",
            "model.embed_vision": "embed_vision",
            # audio tower
            "model.audio_tower.": "audio_tower.",
            "model.embed_audio.": "embed_audio.",
            # backbone
            "model.language_model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
            "model": "language_model.model",
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        self.config = config
        self.quant_config = quant_config
        self.multimodal_config = multimodal_config
        self.model_dtype: torch.dtype = cast(
            torch.dtype, vllm_config.model_config.dtype
        )
        self.vllm_config = vllm_config
        self.use_data_parallel = bool(
            multimodal_config is not None
            and getattr(multimodal_config, "mm_encoder_tp_mode", None) == "data"
        )
        self._tower_lora = _tower_lora_enabled(vllm_config)

        # Apply the dimension check independently because the vision and audio
        # towers do not necessarily have the same hidden and intermediate sizes.
        vision_tower_quant = _get_tower_quant_config(config.vision_config, quant_config)

        # ---- Vision tower (shared by image and video) ----
        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.vision_tower = Gemma4VisionModel(
                config.vision_config,
                quant_config=vision_tower_quant,
                prefix=maybe_prefix(prefix, "vision_tower"),
            )
            self.vision_input_norm = build_mm_input_norm(vllm_config.model_config)
            self.embed_vision = Gemma4MultimodalEmbedder(
                config.vision_config,
                config.text_config,
                quant_config=vision_tower_quant,
                prefix=maybe_prefix(prefix, "embed_vision"),
            )

        # ---- Audio tower (variants with audio_config) ----
        self.embed_audio: Gemma4MultimodalEmbedder | None
        if config.audio_config is not None:
            audio_tower_quant = _get_tower_quant_config(
                config.audio_config, quant_config
            )
            with self._mark_tower_model(vllm_config, "audio"):
                self.audio_tower = AutoModel.from_config(config=config.audio_config)
                # AutoModel.from_config does NOT call post_init(),
                # which is needed to initialize buffers that are absent
                # from the checkpoint (e.g. inv_timescales for relative
                # position embeddings, softcap, gradient_clipping).
                self.audio_tower.post_init()
                self.embed_audio = Gemma4MultimodalEmbedder(
                    config.audio_config,
                    config.text_config,
                    quant_config=audio_tower_quant,
                    prefix=maybe_prefix(prefix, "embed_audio"),
                )
                recursive_replace_linear(
                    self.audio_tower,
                    audio_tower_quant,
                    prefix=maybe_prefix(prefix, "audio_tower"),
                )
                _optimize_hf_multimodal_tower(self.audio_tower)
        else:
            self.audio_tower = None
            self.embed_audio = None

        # ---- Language model (vLLM optimised) ----
        with self._mark_language_model(vllm_config):
            self.language_model = cast(
                Gemma4ForCausalLM,
                init_vllm_registered_model(
                    vllm_config=vllm_config,
                    hf_config=config.text_config,
                    prefix=maybe_prefix(prefix, "language_model"),
                    architectures=["Gemma4ForCausalLM"],
                ),
            )

            # Pre-allocate PLE buffer for CUDA graph compatibility.
            # Some variants have hidden_size_per_layer_input=None (no PLE).
            ple_dim = config.text_config.hidden_size_per_layer_input
            self.per_layer_embeddings: torch.Tensor | None
            if ple_dim is not None and ple_dim > 0:
                embed = self.language_model.model.embed_tokens
                self.per_layer_embeddings = torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.num_hidden_layers,
                    ple_dim,
                    device=next(embed.parameters()).device,
                    dtype=self.model_dtype,
                )
            else:
                self.per_layer_embeddings = None

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

        # --- Precompute full-attention layer indices for bidi clearing ---
        self._full_attn_layer_idxs: frozenset[int] = frozenset()
        self._cached_full_attn_layer_names: dict[tuple[str, ...], list[str]] = {}
        text_config = config.text_config
        if getattr(text_config, "use_bidirectional_attention", None) == "vision":
            layer_types = getattr(text_config, "layer_types", None)
            if layer_types:
                self._full_attn_layer_idxs = frozenset(
                    i for i, lt in enumerate(layer_types) if lt != "sliding_attention"
                )

        # --- MixtureOfExperts delegation to language_model ---
        self.moe_layers = self.language_model.moe_layers
        self.num_moe_layers = self.language_model.num_moe_layers
        self.num_logical_experts = self.language_model.num_logical_experts
        self.num_physical_experts = self.language_model.num_physical_experts
        self.num_local_physical_experts = self.language_model.num_local_physical_experts
        self.num_routed_experts = self.language_model.num_routed_experts
        self.num_expert_groups = self.language_model.num_expert_groups
        self.num_shared_experts = self.language_model.num_shared_experts
        self.num_redundant_experts = self.language_model.num_redundant_experts

        gen_cfg = vllm_config.model_config.try_get_generation_config()
        self._suppress_token_ids = gen_cfg.get("suppress_tokens") if gen_cfg else None

    # ------------------------------------------------------------------ #
    # Input parsing
    # ------------------------------------------------------------------ #

    def _parse_and_validate_image_input(
        self, **kwargs: object
    ) -> Gemma4ImageInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        pixel_position_ids = kwargs.pop("pixel_position_ids", None)
        image_embeds = kwargs.pop("image_embeds", None)
        assert image_embeds is None, "Gemma4 does not support image_embeds."
        if pixel_values is None:
            return None
        return Gemma4ImagePixelInputs(
            pixel_values=pixel_values,
            pixel_position_ids=pixel_position_ids,
        )

    def _parse_and_validate_audio_input(
        self, **kwargs: object
    ) -> Gemma4AudioInputs | None:
        input_features_padded = kwargs.pop("input_features_padded", None)
        if input_features_padded is None:
            return None
        input_features_mask = kwargs.pop("input_features_mask", None)
        if input_features_mask is None:
            return None
        return Gemma4AudioInputs(
            input_features_padded=input_features_padded,
            input_features_mask=input_features_mask,
        )

    def _parse_and_validate_video_input(
        self, **kwargs: object
    ) -> Gemma4VideoInputs | None:
        pixel_values_videos = kwargs.pop("pixel_values_videos", None)
        pixel_position_ids_videos = kwargs.pop("pixel_position_ids_videos", None)
        video_frame_counts = kwargs.pop("video_frame_counts", None)
        if pixel_values_videos is None:
            return None
        return Gemma4VideoInputs(
            pixel_values_videos=pixel_values_videos,
            pixel_position_ids_videos=pixel_position_ids_videos,
            video_frame_counts=video_frame_counts,
        )

    def _parse_and_validate_multimodal_inputs(
        self, **kwargs: object
    ) -> dict[str, Gemma4ImageInputs | Gemma4AudioInputs | Gemma4VideoInputs | None]:
        mm_input_by_modality: dict[
            str, Gemma4ImageInputs | Gemma4AudioInputs | Gemma4VideoInputs | None
        ] = {}
        for input_key in list(kwargs):
            if (
                input_key in ("pixel_values", "image_embeds")
                and "image" not in mm_input_by_modality
            ):
                mm_input_by_modality["image"] = self._parse_and_validate_image_input(
                    **kwargs
                )
            if (
                input_key == "pixel_values_videos"
                and "video" not in mm_input_by_modality
            ):
                mm_input_by_modality["video"] = self._parse_and_validate_video_input(
                    **kwargs
                )
            if (
                input_key == "input_features_padded"
                and "audio" not in mm_input_by_modality
            ):
                mm_input_by_modality["audio"] = self._parse_and_validate_audio_input(
                    **kwargs
                )
        return mm_input_by_modality

    def _normalize_pixel_values(
        self, pixel_values: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        # With mm_device_do_normalize the processor skips the rescale, so
        # pixel_values hold raw uint8 patches. Patches are channel-last, so
        # normalize per pixel.
        num_channels = getattr(self.config.vision_config, "num_channels", 3)
        return self.vision_input_norm(
            pixel_values.reshape(-1, num_channels), dtype
        ).view(pixel_values.shape)

    # ------------------------------------------------------------------ #
    # Data-parallel ViT execution
    # ------------------------------------------------------------------ #

    def _dp_execute_and_gather(
        self,
        mm_kwargs: dict[str, Any],
        process_fn: Callable[[dict[str, Any]], list[torch.Tensor]],
    ) -> list[torch.Tensor]:
        item_specs = self.get_encoder_cudagraph_item_specs(mm_kwargs)
        total_items = len(item_specs)
        if total_items == 0:
            return []

        per_item_input_sizes = [spec.input_size for spec in item_specs]

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()

        (image_rank_assignment, images_per_rank, _) = get_load_balance_assignment(
            per_item_input_sizes, tp_size
        )

        cum_images_per_rank = [0, *itertools.accumulate(images_per_rank)]
        local_indices = image_rank_assignment[
            cum_images_per_rank[tp_rank] : cum_images_per_rank[tp_rank + 1]
        ]

        if len(local_indices) == 0:
            local_outputs = []
        else:
            local_mm_kwargs = self.select_encoder_cudagraph_items(
                mm_kwargs, local_indices
            )
            local_outputs = process_fn(local_mm_kwargs)

        device = next(self.parameters()).device
        local_len_tensor = torch.zeros(total_items, dtype=torch.int64, device=device)
        for idx, output in zip(local_indices, local_outputs):
            local_len_tensor[idx] = output.shape[0]
        actual_item_lens = tensor_model_parallel_all_reduce(local_len_tensor).tolist()

        hidden_size = self.config.text_config.hidden_size
        max_output_tokens_per_rank = max(
            sum(
                actual_item_lens[i]
                for i in image_rank_assignment[
                    cum_images_per_rank[r] : cum_images_per_rank[r + 1]
                ]
            )
            for r in range(tp_size)
        )

        if max_output_tokens_per_rank == 0:
            return [
                torch.empty(
                    (0, hidden_size),
                    device=device,
                    dtype=self.model_dtype,
                )
                for _ in range(total_items)
            ]

        if len(local_outputs) > 0:
            local_concat = torch.cat(local_outputs, dim=0)
        else:
            local_concat = torch.empty(
                (0, hidden_size),
                device=device,
                dtype=self.model_dtype,
            )

        current_len = local_concat.shape[0]
        if current_len < max_output_tokens_per_rank:
            padding = torch.empty(
                (max_output_tokens_per_rank - current_len, hidden_size),
                dtype=self.model_dtype,
                device=device,
            )
            local_padded = torch.cat([local_concat, padding], dim=0)
        else:
            local_padded = local_concat

        gathered = tensor_model_parallel_all_gather(local_padded, dim=0)

        rank_outputs: list[torch.Tensor] = []
        current_idx = 0
        for rank in range(tp_size):
            start = rank * max_output_tokens_per_rank
            rank_count = images_per_rank[rank]
            rank_indices = image_rank_assignment[current_idx : current_idx + rank_count]
            rank_tokens = sum(actual_item_lens[i] for i in rank_indices)
            current_idx += rank_count
            rank_outputs.append(gathered[start : start + rank_tokens])

        result: list[torch.Tensor | None] = [None] * total_items
        current_idx = 0
        for rank in range(tp_size):
            count = images_per_rank[rank]
            if count > 0:
                rank_items = image_rank_assignment[current_idx : current_idx + count]
                scatter_output_slices(
                    rank_outputs[rank],
                    rank_items,
                    actual_item_lens,
                    result,
                )
                current_idx += count

        return [res for res in result if res is not None]

    # ------------------------------------------------------------------ #
    # Image and video processing
    # ------------------------------------------------------------------ #

    def _get_max_soft_tokens(self) -> int:
        max_soft_tokens = int(self.config.vision_config.default_output_length)
        mm_processor_kwargs = getattr(
            getattr(self, "multimodal_config", None),
            "mm_processor_kwargs",
            None,
        )
        if isinstance(mm_processor_kwargs, Mapping):
            value, _ = _get_max_soft_tokens(mm_processor_kwargs)
            if isinstance(value, int) and value in _SUPPORTED_SOFT_TOKENS:
                max_soft_tokens = value
        return max_soft_tokens

    def _embed_vision(
        self,
        pixel_values: torch.Tensor,
        encoder_metadata: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        pixel_values = self._normalize_pixel_values(
            pixel_values, self.vision_tower.dtype
        )
        return self.embed_vision(self.vision_tower(pixel_values, encoder_metadata))

    def _pack_vision(
        self,
        pixel_values: torch.Tensor | Sequence[torch.Tensor],
        pixel_position_ids: torch.Tensor | Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], list[int]]:
        """Pack images or video frames into one sequence.

        Returns the packed pixel values, the tower's metadata and the number
        of soft tokens of each image or frame.
        """
        num_patches = _num_valid_patches(pixel_position_ids)
        metadata = self.vision_tower.prepare_encoder_metadata(
            [pp[:n].numpy() for pp, n in zip(pixel_position_ids, num_patches)]
        )
        # In the CUDA graph buffers' dtype.
        pixel_values = torch.cat(
            [pv[:n] for pv, n in zip(pixel_values, num_patches)]
        ).to(self.vision_input_norm.input_dtype or self.vision_tower.dtype)
        pooling_k2 = self.config.vision_config.pooling_kernel_size**2
        return pixel_values, metadata, [n // pooling_k2 for n in num_patches]

    def _encode_vision(
        self,
        pixel_values: torch.Tensor | Sequence[torch.Tensor],
        pixel_position_ids: torch.Tensor | Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, list[int]]:
        """Encode images or video frames in packed calls of at most
        `_MAX_SOFT_TOKENS_PER_CALL` soft tokens.

        Returns the soft tokens of all items and the number of each.
        """
        pooling_k2 = self.config.vision_config.pooling_kernel_size**2
        num_tokens = [n // pooling_k2 for n in _num_valid_patches(pixel_position_ids)]
        if not num_tokens:  # no images or video frames
            hidden_size = self.config.text_config.hidden_size
            empty = torch.empty(
                (0, hidden_size),
                dtype=self.model_dtype,
                device=self.vision_tower.device,
            )
            return empty, []
        # Tower LoRA maps adapters over the whole encoder batch: one call.
        max_tokens = sum(num_tokens) if self._tower_lora else _MAX_SOFT_TOKENS_PER_CALL
        bounds = [0]
        total = 0
        for i, n in enumerate(num_tokens):
            if total and total + n > max_tokens:
                bounds.append(i)
                total = 0
            total += n
        bounds.append(len(num_tokens))
        embeds = []
        for start, end in zip(bounds[:-1], bounds[1:]):
            packed, metadata, _ = self._pack_vision(
                pixel_values[start:end], pixel_position_ids[start:end]
            )
            embeds.append(self._embed_vision(packed, metadata))
        return torch.cat(embeds), num_tokens

    def _process_image_input(
        self,
        image_input: Gemma4ImageInputs,
    ) -> list[torch.Tensor]:
        if self.use_data_parallel:
            raw_kwargs = {
                "pixel_values": image_input["pixel_values"],
                "pixel_position_ids": image_input["pixel_position_ids"],
            }
            return self._dp_execute_and_gather(
                raw_kwargs,
                lambda local_kwargs: (
                    []
                    if len(local_kwargs.get("pixel_values", [])) == 0
                    else self._process_image_input_local(
                        Gemma4ImagePixelInputs(**local_kwargs)
                    )
                ),
            )
        return self._process_image_input_local(image_input)

    def _process_image_input_local(
        self,
        image_input: Gemma4ImageInputs,
    ) -> list[torch.Tensor]:
        embeds, num_tokens = self._encode_vision(
            image_input["pixel_values"], image_input["pixel_position_ids"]
        )
        return list(embeds.split(num_tokens))

    def _process_video_input(
        self,
        video_input: Gemma4VideoInputs,
    ) -> list[torch.Tensor]:
        if self.use_data_parallel:
            raw_kwargs = {
                "pixel_values_videos": video_input["pixel_values_videos"],
                "pixel_position_ids_videos": video_input["pixel_position_ids_videos"],
                "video_frame_counts": video_input["video_frame_counts"],
            }
            return self._dp_execute_and_gather(
                raw_kwargs,
                lambda local_kwargs: (
                    []
                    if len(local_kwargs.get("pixel_values_videos", [])) == 0
                    else self._process_video_input_local(
                        Gemma4VideoInputs(**local_kwargs)
                    )
                ),
            )
        return self._process_video_input_local(video_input)

    def _process_video_input_local(
        self,
        video_input: Gemma4VideoInputs,
    ) -> list[torch.Tensor]:
        """Returns one tensor per video with the soft tokens of its frames."""
        embeds, num_tokens = self._encode_vision(
            video_input["pixel_values_videos"],
            video_input["pixel_position_ids_videos"],
        )
        frame_counts = video_input["video_frame_counts"]
        if isinstance(frame_counts, torch.Tensor):
            frame_counts = frame_counts.tolist()
        cum_frames = np.cumsum([0, *frame_counts])
        return list(
            embeds.split(
                [
                    sum(num_tokens[start:end])
                    for start, end in zip(cum_frames[:-1], cum_frames[1:])
                ]
            )
        )

    # ------------------------------------------------------------------ #
    # Audio processing
    # ------------------------------------------------------------------ #

    def _process_audio_input(
        self,
        audio_input: Gemma4AudioInputs,
    ) -> list[torch.Tensor]:
        input_features, input_features_mask = batch_audio_features(
            audio_input["input_features_padded"],
            audio_input["input_features_mask"],
        )

        assert self.audio_tower is not None
        assert self.embed_audio is not None
        # Run audio tower — mask convention: True=valid, False=padding.
        audio_outputs = self.audio_tower(input_features, input_features_mask)
        if isinstance(audio_outputs, tuple):
            audio_encodings, audio_mask = audio_outputs
        else:
            audio_encodings = audio_outputs.last_hidden_state
            audio_mask = audio_outputs.attention_mask

        # Project into LM embedding space.
        audio_features = self.embed_audio(inputs_embeds=audio_encodings)

        # Strip padding per-batch element: only keep valid (non-padding)
        # tokens.
        # Boolean-mask indexing needs the selected count on the host.
        per_audio = []
        with gpu_sync_allowed():
            for enc, mask in zip(audio_features, audio_mask, strict=True):
                per_audio.append(enc[mask])  # [num_real, hidden_size]

        return per_audio

    # ------------------------------------------------------------------ #
    # MultiModalEmbeddings interface
    # ------------------------------------------------------------------ #

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        mm_input_by_modality = self._parse_and_validate_multimodal_inputs(**kwargs)
        multimodal_embeddings: list[torch.Tensor] = []

        for modality, multimodal_input in mm_input_by_modality.items():
            if multimodal_input is None:
                continue
            if modality == "image":
                assert isinstance(multimodal_input, Gemma4ImageInputs)
                multimodal_embeddings.extend(
                    self._process_image_input(multimodal_input)
                )
            elif modality == "video":
                assert isinstance(multimodal_input, Gemma4VideoInputs)
                multimodal_embeddings.extend(
                    self._process_video_input(multimodal_input)
                )
            elif modality == "audio":
                assert isinstance(multimodal_input, Gemma4AudioInputs)
                multimodal_embeddings.extend(
                    self._process_audio_input(multimodal_input)
                )

        return multimodal_embeddings

    # ------------------------------------------------------------------ #
    # EncoderCudaGraph protocol methods
    # ------------------------------------------------------------------ #

    def get_encoder_cudagraph_config(self) -> "EncoderCudaGraphConfig":
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphConfig

        return EncoderCudaGraphConfig(
            modalities=["image", "video"],
            buffer_keys=[
                "pixel_values",
                "pixel_position_ids",
                "pool_gather_idx",
                "cu_seqlens",
                "max_seqlen",
                "sequence_lengths",
            ],
            out_hidden_size=self.config.text_config.hidden_size,
            max_frames_per_video=_VIDEO_MAX_FRAMES,
            padding_logics=MMEncoderAttention.get_cu_seqlens_padding_logics(
                self.vision_tower.attn_backend, "cu_seqlens"
            ),
            # Graphs fix max_seqlen: a batch with a longer image (per-request
            # max_soft_tokens can exceed the configured one) has no graph and
            # runs eager.
            capture_axes=((self._encoder_cudagraph_max_seq_tokens(),),),
        )

    def _encoder_cudagraph_max_seq_tokens(self) -> int:
        """Soft tokens of the largest image or frame a graph replays."""
        return max(self._get_max_soft_tokens(), _VIDEO_MAX_SOFT_TOKENS)

    def get_encoder_cudagraph_budget_range(
        self,
        vllm_config: VllmConfig,
    ) -> tuple[int, int]:
        min_budget = _SUPPORTED_SOFT_TOKENS[0]
        max_budget = min(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.model_config.max_model_len,
        )
        return (min_budget, max_budget)

    def get_input_modality(self, mm_kwargs: dict[str, Any]) -> str:
        if "pixel_values" in mm_kwargs:
            return "image"
        elif "pixel_values_videos" in mm_kwargs:
            return "video"
        raise ValueError("Unsupported modality in mm_kwargs")

    def get_max_frames_per_video(self) -> int:
        return _VIDEO_MAX_FRAMES

    def _get_vision_rows(
        self, mm_kwargs: dict[str, Any]
    ) -> tuple[
        torch.Tensor | Sequence[torch.Tensor], torch.Tensor | Sequence[torch.Tensor]
    ]:
        """Pixel values and positions of each image or video frame."""
        if self.get_input_modality(mm_kwargs) == "image":
            return mm_kwargs["pixel_values"], mm_kwargs["pixel_position_ids"]
        return (
            mm_kwargs["pixel_values_videos"],
            mm_kwargs["pixel_position_ids_videos"],
        )

    @staticmethod
    def _get_video_frame_counts(mm_kwargs: dict[str, Any]) -> list[int]:
        frame_counts = mm_kwargs["video_frame_counts"]
        if isinstance(frame_counts, torch.Tensor):
            return frame_counts.tolist()
        return list(frame_counts)

    def get_encoder_cudagraph_item_specs(
        self,
        mm_kwargs: dict[str, Any],
    ) -> list["EncoderItemSpec"]:
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

        pooling_k2 = self.config.vision_config.pooling_kernel_size**2
        num_tokens = [
            n // pooling_k2
            for n in _num_valid_patches(self._get_vision_rows(mm_kwargs)[1])
        ]
        # Sequences (images or frames) of each item.
        if self.get_input_modality(mm_kwargs) == "video":
            cum_frames = np.cumsum([0, *self._get_video_frame_counts(mm_kwargs)])
            items = [num_tokens[a:b] for a, b in zip(cum_frames[:-1], cum_frames[1:])]
        else:
            items = [[n] for n in num_tokens]
        return [
            EncoderItemSpec(input_size=sum(seqs) * pooling_k2, output_tokens=sum(seqs))
            for seqs in items
        ]

    def select_encoder_cudagraph_items(
        self,
        mm_kwargs: dict[str, Any],
        indices: list[int],
    ) -> dict[str, Any]:
        from vllm.v1.worker.encoder_cudagraph_defs import (
            ENCODER_CUDAGRAPH_AXIS_KEYS_KWARG,
        )

        selected: dict[str, Any]
        if self.get_input_modality(mm_kwargs) == "image":
            selected = {
                "pixel_values": [mm_kwargs["pixel_values"][i] for i in indices],
                "pixel_position_ids": [
                    mm_kwargs["pixel_position_ids"][i] for i in indices
                ],
            }
        else:
            frame_counts = self._get_video_frame_counts(mm_kwargs)
            cum_frames = np.cumsum([0, *frame_counts])
            frames = [
                frame
                for i in indices
                for frame in range(cum_frames[i], cum_frames[i + 1])
            ]
            selected = {
                "pixel_values_videos": mm_kwargs["pixel_values_videos"][frames],
                "pixel_position_ids_videos": mm_kwargs["pixel_position_ids_videos"][
                    frames
                ],
                "video_frame_counts": [frame_counts[i] for i in indices],
            }
        pooling_k2 = self.config.vision_config.pooling_kernel_size**2
        longest = max(_num_valid_patches(self._get_vision_rows(selected)[1]), default=0)
        selected[ENCODER_CUDAGRAPH_AXIS_KEYS_KWARG] = (
            max(self._encoder_cudagraph_max_seq_tokens(), longest // pooling_k2),
        )
        return selected

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ) -> "EncoderCudaGraphCaptureInputs":
        from vllm.v1.worker.encoder_cudagraph_defs import (
            EncoderCudaGraphCaptureInputs,
        )

        dtype = self.vision_input_norm.input_dtype or dtype
        vision_config = self.config.vision_config
        k = vision_config.pooling_kernel_size
        assert axis_keys is not None
        (max_seq_tokens,) = axis_keys
        assert isinstance(max_seq_tokens, int)
        max_seq_tokens = min(token_budget, max_seq_tokens)
        # The values do not matter for capture, only the shapes: images of
        # at most max_seq_tokens, each k patches wide.
        seq_tokens = [max_seq_tokens] * (token_budget // max_seq_tokens)
        if token_budget % max_seq_tokens:
            seq_tokens.append(token_budget % max_seq_tokens)
        positions = [
            np.stack((np.arange(n * k * k) % k, np.arange(n * k * k) // k), -1)
            for n in seq_tokens
        ]
        # Sequence slots: one per image or frame in the batch, each of at
        # least _MIN_SOFT_TOKENS (the manager does not bound a batch's frames;
        # one with more sequences does not fit the buffers and runs eager).
        # Empty slots still launch attention work.
        metadata = self.vision_tower.prepare_encoder_metadata(
            positions,
            max_num_seqs=max(token_budget // _MIN_SOFT_TOKENS, len(seq_tokens)),
            max_seqlen_override=max_seq_tokens * k * k,
            device=device,
        )
        pixel_values = torch.zeros(
            (token_budget * k * k, 3 * vision_config.patch_size**2),
            dtype=dtype,
            device=device,
        )
        return EncoderCudaGraphCaptureInputs(
            values=metadata | {"pixel_values": pixel_values}
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> "EncoderCudaGraphReplayBuffers":
        from vllm.v1.worker.encoder_cudagraph_defs import (
            EncoderCudaGraphReplayBuffers,
        )

        pixel_values, metadata, _ = self._pack_vision(*self._get_vision_rows(mm_kwargs))
        values: dict[str, torch.Tensor | None] = {
            **metadata,
            "pixel_values": pixel_values,
        }
        return EncoderCudaGraphReplayBuffers(values=values)

    def encoder_cudagraph_forward(
        self,
        values: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        pixel_values = values.pop("pixel_values")
        return self._embed_vision(pixel_values, values)

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        return self._encode_vision(*self._get_vision_rows(mm_kwargs))[0]

    def _per_layer_embeddings_on(self, device: torch.device) -> torch.Tensor:
        assert self.per_layer_embeddings is not None
        # A plain attribute, not a buffer, so the IPC weight cache never shares
        # this per-step scratch; reallocate if the model was moved after init.
        if self.per_layer_embeddings.device != device:
            self.per_layer_embeddings = torch.zeros_like(
                self.per_layer_embeddings, device=device
            )
        return self.per_layer_embeddings

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Cache per-layer embeddings (PLE) for the language model's
        # forward pass.  During profiling embed_input_ids is not called,
        # so the pre-allocated zeros are used instead.
        if self.per_layer_embeddings is not None:
            # Mask multimodal tokens (image/audio) to 0 for PLE
            # computation (using token_type_ids == 0 as text_mask).
            # Replicate this: map image token positions to token 0.
            if is_multimodal is not None:
                ple_input_ids = torch.where(
                    is_multimodal.to(input_ids.device, non_blocking=True),
                    torch.zeros_like(input_ids),
                    input_ids,
                )
            else:
                ple_input_ids = input_ids

            per_layer_inputs = self.language_model.model.get_per_layer_inputs(
                ple_input_ids
            )
            if per_layer_inputs is not None:
                per_layer_inputs = per_layer_inputs.reshape(
                    -1,
                    self.config.text_config.num_hidden_layers,
                    self.config.text_config.hidden_size_per_layer_input,
                )
                self._per_layer_embeddings_on(per_layer_inputs.device)[
                    : per_layer_inputs.shape[0]
                ].copy_(per_layer_inputs)

        if multimodal_embeddings is None or is_multimodal is None:
            return super().embed_input_ids(input_ids)

        return super().embed_input_ids(
            input_ids,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None

        # Select the pre-cached PLEs for this batch (None when PLE
        # is disabled for variants without PLE).
        per_layer_inputs = (
            self._per_layer_embeddings_on(inputs_embeds.device)[
                : inputs_embeds.shape[0]
            ]
            if self.per_layer_embeddings is not None and inputs_embeds is not None
            else None
        )

        # Gemma4 bidi: clear mm_prefix_range for full_attention layers.
        # Must run here (outside @support_torch_compile boundary) because
        # _run_decoder_layers is inside a compiled graph where Python
        # side effects are eliminated.
        self._clear_mm_prefix_for_full_attn_layers()

        hidden_states = self.language_model.model(
            input_ids,
            positions,
            per_layer_inputs=per_layer_inputs,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.language_model.compute_logits(hidden_states)
        if logits is not None and self._suppress_token_ids:
            # Cache a per-device index tensor for the (static) suppressed-token
            # set and use `index_fill_`, so neither the Python-list indices nor
            # the scalar fill value take a host roundtrip per call.
            cache = getattr(self, "_suppress_token_ids_cache", None)
            if cache is None:
                cache = {}
                self._suppress_token_ids_cache = cache
            suppress_idx = cache.get(logits.device)
            if suppress_idx is None:
                suppress_idx = async_tensor_h2d(
                    self._suppress_token_ids, dtype=torch.long, device=logits.device
                )
                cache[logits.device] = suppress_idx
            logits.index_fill_(1, suppress_idx, -float("inf"))
        return logits

    # ------------------------------------------------------------------ #
    # Bidirectional attention helpers
    # ------------------------------------------------------------------ #

    def _clear_mm_prefix_for_full_attn_layers(self) -> None:
        """Clear mm_prefix_range for non-sliding layers.

        Gemma4 with use_bidirectional_attention='vision' applies
        bidirectional attention only to sliding_attention layers.
        Full attention layers use plain causal masking.

        Uses _full_attn_layer_idxs (precomputed in __init__) for O(1)
        lookup instead of per-call regex parsing.
        """
        if not self._full_attn_layer_idxs:
            return

        from vllm.forward_context import get_forward_context

        attn_metadata = get_forward_context().attn_metadata
        if attn_metadata is None:
            return

        def _process(metadata_dict: dict) -> None:
            keys_tuple = tuple(metadata_dict.keys())
            cache = getattr(self, "_cached_full_attn_layer_names", None)
            if cache is None:
                cache = {}
                self._cached_full_attn_layer_names = cache
            matching_keys = cache.get(keys_tuple)
            if matching_keys is None:
                matching_keys = []
                for layer_name in keys_tuple:
                    if ".layers." in layer_name:
                        try:
                            layer_idx = int(
                                layer_name.split(".layers.")[1].split(".")[0]
                            )
                            if layer_idx in self._full_attn_layer_idxs:
                                matching_keys.append(layer_name)
                        except (ValueError, IndexError):
                            pass
                if len(cache) >= 8:
                    cache.clear()
                cache[keys_tuple] = matching_keys

            for key in matching_keys:
                metadata = metadata_dict.get(key)
                if metadata is not None:
                    if hasattr(metadata, "mm_prefix_range"):
                        metadata.mm_prefix_range = None
                    if hasattr(metadata, "mm_prefix_range_tensor"):
                        metadata.mm_prefix_range_tensor = None
                    if hasattr(metadata, "mm_prefix_query_range_tensor"):
                        metadata.mm_prefix_query_range_tensor = None

        if isinstance(attn_metadata, list):
            for ub_metadata in attn_metadata:
                _process(ub_metadata)
        elif isinstance(attn_metadata, dict):
            _process(attn_metadata)

    # ------------------------------------------------------------------ #
    # Weight loading
    # ------------------------------------------------------------------ #

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Some checkpoints have vestigial embed_vision.embedding and
        # embed_audio.embedding weights from the Gemma3n architecture
        # that are not used by Gemma4's MultimodalEmbedder (which only
        # has embedding_projection + embedding_post_projection_norm).
        ignore_prefixes = [
            "embed_vision.embedding.",
            "embed_audio.embedding.",
        ]
        # Models without audio tower should skip audio weights entirely.
        if self.audio_tower is None:
            ignore_prefixes.extend(
                [
                    "audio_tower.",
                    "embed_audio.",
                ]
            )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_prefixes=ignore_prefixes,
        )
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    # ------------------------------------------------------------------ #
    # LoRA / multimodal mapping
    # ------------------------------------------------------------------ #

    def get_mm_mapping(self) -> MultiModelKeys:
        """Get the module prefix mapping for multimodal models."""
        connectors = ["embed_vision"]
        tower_models = ["vision_tower"]
        if self.audio_tower is not None:
            connectors.append("embed_audio")
            tower_models.append("audio_tower")

        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector=connectors,
            tower_model=tower_models,
        )

    def get_mm_lora_token_counts(
        self,
        *,
        modality: str,
        mm_kwargs: MultiModalKwargsItem | None,
        num_mm_embeds: int,
    ) -> tuple[int, int | None]:
        tower_tokens: int | None = None
        connector_tokens: int | None = None
        if modality in ("image", "video"):
            # The tower encodes exactly the k x k patches of each soft token.
            pooling_k2 = self.config.vision_config.pooling_kernel_size**2
            tower_tokens = num_mm_embeds * pooling_k2
            connector_tokens = num_mm_embeds
        elif modality == "audio":
            tower_tokens = num_mm_embeds
            connector_tokens = num_mm_embeds

            if mm_kwargs is not None:
                field = mm_kwargs.get("input_features_padded")
                if field is not None:
                    data = field.data
                    if isinstance(data, torch.Tensor) and data.ndim >= 2:
                        batch_size = math.prod(data.shape[:-2])
                        audio_tokens = batch_size * math.ceil(data.shape[-2] / 4)
                        tower_tokens = audio_tokens
                        connector_tokens = audio_tokens

        else:
            raise ValueError(f"Unsupported modality: {modality}")

        assert tower_tokens is not None
        return tower_tokens, connector_tokens

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        # Must match the tokens targeted in `_get_prompt_updates`.
        if modality == "image":
            return "<|image|>"
        if modality == "audio":
            return "<|audio|>"
        if modality == "video":
            return "<|video|>"
        raise ValueError(f"Unsupported modality: {modality}")
