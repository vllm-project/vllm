# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Mapping
from typing import Any

import torch.nn as nn
from transformers import BatchFeature, Glm5NextProcessor
from transformers.video_utils import VideoMetadata

from vllm.config import VllmConfig
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.models.glm4_1v import (
    Glm4vDummyInputsBuilder,
    Glm4vForConditionalGeneration,
    Glm4vMultiModalProcessor,
)
from vllm.model_executor.models.interfaces import MixtureOfExperts, SupportsEagle3
from vllm.model_executor.models.utils import (
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)
from vllm.models.glm5next.common.multimodal import (
    Glm5NextProcessingInfo,
    Glm5NextVisionTransformer,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.parse import MultiModalDataItems


class GlmLoopProcessingInfo(Glm5NextProcessingInfo):
    def get_hf_processor(self, **kwargs: object):
        return self.ctx.get_hf_processor(Glm5NextProcessor, **kwargs)

    def _get_processor_class_name(self) -> str:
        return "Glm5NextProcessor"

    def get_num_frames_with_most_features(
        self,
        seq_len: int,
        num_videos: int,
    ) -> int:
        if num_videos == 0:
            return 0
        return super().get_num_frames_with_most_features(seq_len, num_videos)

    def _get_video_second_idx_glm46v(
        self, metadata: dict[str, Any], total_frames: int
    ) -> list[int]:
        """Compute per-temporal-patch timestamps matching `Glm5NextVideoProcessor`."""
        video_processor = self.get_video_processor()
        temporal_patch_size = int(
            getattr(video_processor, "temporal_patch_size", 1) or 1
        )
        raw_fps = metadata.get("fps")
        do_sample_frames = metadata.get("do_sample_frames", True)

        if not do_sample_frames:
            frame_indices = [int(idx) for idx in metadata["frames_indices"]]
            video_fps = float(24.0 if raw_fps is None else raw_fps)
        else:
            video_fps = None if raw_fps is None else float(raw_fps)
            frame_indices = [
                int(idx)
                for idx in video_processor.sample_frames(
                    VideoMetadata(
                        total_num_frames=int(
                            metadata.get("total_num_frames", total_frames)
                        ),
                        fps=video_fps,
                        duration=metadata.get("duration"),
                    )
                )
            ]
            assert video_fps is not None

        num_frames = len(frame_indices)
        if num_frames <= 0:
            raise ValueError(
                "The GLM-5.4 frame sampler selected no frames for this "
                f"video (fps={video_fps}, duration={metadata.get('duration')!r}, "
                f"total_num_frames={metadata.get('total_num_frames')!r}). "
                "Clips shorter than one frame sampling interval cannot be "
                "processed."
            )

        num_padded_frames = num_frames + (-num_frames % temporal_patch_size)
        grid_t = max(num_padded_frames // temporal_patch_size, 1)
        last = num_frames - 1
        return [
            int(frame_indices[min(i * temporal_patch_size, last)] / video_fps)
            for i in range(grid_t)
        ]


class GlmLoopMultiModalProcessor(Glm4vMultiModalProcessor):
    """Python multimodal processor for GLM-5.4 using `Glm5NextProcessor`."""

    def _translate_pixel_budget_kwargs(
        self, processor: Glm5NextProcessor, kwargs: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Translate `min_pixels`/`max_pixels` overrides into token bounds."""
        translated = dict(kwargs)
        flat_min_pixels = translated.pop("min_pixels", None)
        flat_max_pixels = translated.pop("max_pixels", None)

        for scope_key, sub_proc in (
            ("images_kwargs", processor.image_processor),
            ("videos_kwargs", processor.video_processor),
        ):
            raw_scope = translated.get(scope_key)
            scope = dict(raw_scope) if isinstance(raw_scope, Mapping) else {}
            had_scoped_pixels = "min_pixels" in scope or "max_pixels" in scope
            scoped_min = scope.pop("min_pixels", None)
            scoped_max = scope.pop("max_pixels", None)
            min_pixels = scoped_min if scoped_min is not None else flat_min_pixels
            max_pixels = scoped_max if scoped_max is not None else flat_max_pixels
            if min_pixels is not None or max_pixels is not None:
                pixels_per_token = self.info._pixels_per_token(sub_proc)
                if min_pixels is not None:
                    scope["min_image_tokens"] = max(
                        int(min_pixels) // pixels_per_token, 1
                    )
                if max_pixels is not None:
                    scope["max_image_tokens"] = max(
                        int(max_pixels) // pixels_per_token, 1
                    )
                translated[scope_key] = scope
            elif had_scoped_pixels:
                translated[scope_key] = scope

        return translated

    @staticmethod
    def _strip_pixel_budget_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
        stripped = dict(kwargs)
        stripped.pop("min_pixels", None)
        stripped.pop("max_pixels", None)
        for scope_key in ("images_kwargs", "videos_kwargs"):
            raw_scope = stripped.get(scope_key)
            if isinstance(raw_scope, Mapping) and (
                "min_pixels" in raw_scope or "max_pixels" in raw_scope
            ):
                scope = dict(raw_scope)
                scope.pop("min_pixels", None)
                scope.pop("max_pixels", None)
                stripped[scope_key] = scope
        return stripped

    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        hf_data, hf_kwargs, passthrough_data = self._get_hf_mm_inputs(
            mm_items, hf_kwargs
        )
        if not hf_data:
            return self._with_video_timestamps(
                self._finalize_hf_mm_data(hf_data, hf_kwargs, passthrough_data),
                mm_items,
            )

        prompt_text = hf_data.pop("text")
        assert isinstance(prompt_text, str)

        prepared_data, prepared_kwargs = self._get_direct_path_inputs(
            hf_data, hf_kwargs
        )
        processor = self.info.get_hf_processor(**prepared_kwargs)
        # Resolve pixel-budget overrides before `call_hf_processor` strips flat
        # keys that also appear inside a single modality scope.
        mm_config = self.info.ctx.model_config.get_multimodal_config()
        translated_kwargs = self._translate_pixel_budget_kwargs(
            processor, mm_config.merge_mm_processor_kwargs(prepared_kwargs)
        )

        def call_processor(**kwargs: Any) -> BatchFeature:
            return processor(**self._strip_pixel_budget_kwargs(kwargs))

        processed_data = self.info.ctx.call_hf_processor(
            call_processor,
            dict(text=prompt_text, **prepared_data),
            translated_kwargs,
        )
        sampled_metadata = (
            processed_data.get("video_metadata")
            if hasattr(processed_data, "get")
            else None
        )
        metadata_overrides = self._sampled_frame_metadata_overrides(
            mm_items, sampled_metadata
        )
        return self._with_video_timestamps(
            self._finalize_hf_mm_data(
                hf_data, hf_kwargs, passthrough_data, processed_data
            ),
            mm_items,
            metadata_overrides=metadata_overrides,
        )


@MULTIMODAL_REGISTRY.register_processor(
    GlmLoopMultiModalProcessor,
    info=GlmLoopProcessingInfo,
    dummy_inputs=Glm4vDummyInputsBuilder,
)
class GlmLoopForConditionalGeneration(
    Glm4vForConditionalGeneration, MixtureOfExperts, SupportsEagle3
):
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.visual.": "visual.",
            "model.language_model.": "language_model.model.",
            "model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
            "loop_region_gate_": "language_model.loop_region_gate_",
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        self.config = vllm_config.model_config.hf_config
        self.model_config = vllm_config.model_config
        self.multimodal_config = self.model_config.multimodal_config
        assert self.multimodal_config is not None
        self.use_data_parallel = self.multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = (
            self.multimodal_config.is_multimodal_pruning_enabled()
        )
        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Glm5NextVisionTransformer(
                self.config.text_config,
                self.config.vision_config,
                norm_eps=self.config.vision_config.rms_norm_eps,
                quant_config=None,
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
                use_swiglu_clamp=False,
            )
        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=self.config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["GlmLoopForCausalLM"],
            )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        for name in (
            "moe_mlp_layers",
            "moe_layers",
            "num_moe_layers",
            "num_expert_groups",
            "num_logical_experts",
            "num_physical_experts",
            "num_local_physical_experts",
            "num_routed_experts",
            "num_shared_experts",
            "num_redundant_experts",
        ):
            setattr(self, name, getattr(self.language_model, name))

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        # The decoder is not an EagleModelMixin; its causal LM sets the layers.
        self.language_model.set_aux_hidden_state_layers(layers)

    def get_encoder_cudagraph_config(self):
        config = super().get_encoder_cudagraph_config()
        config.buffer_keys.remove("pos_embeds")
        return config
