# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared vision-language wrapper for DeepSeek-V4.1.

All image positions carry the same token ID. The processor's `types` tensor
selects patch embeddings and delimiters within each span. The text model
receives both the merged embeddings and the raw IDs for MoE routing.
"""

from collections.abc import Iterable
from typing import Annotated, ClassVar

import torch
from torch import nn

from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsEncoderCudaGraph,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    maybe_prefix,
)
from vllm.model_executor.models.vision import is_vit_use_data_parallel
from vllm.models.deepseek_v4.common.vision import (
    DeepseekV4Aligner,
    DeepseekV4ViT,
    encode_images,
    run_dp_sharded_vision_tower,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.utils.tensor_schema import TensorSchema, TensorShape

from ..decoder_replay_layers import DecoderReplayLayers
from .mm_preprocess import (
    IMAGE_PLACEHOLDER,
    DeepseekV4VLDummyInputsBuilder,
    DeepseekV4VLMultiModalProcessor,
    DeepseekV4VLProcessingInfo,
    num_image_tokens,
)
from .vl_cudagraph import DeepseekV4VLEncoderCudaGraphMixin


class DeepseekV4VLImagePixelInputs(TensorSchema):
    """ViT patch inputs for one batched set of images.

    Dimensions:
        - np: Total ViT patches across images (sum of n_vit_h * n_vit_w)
        - c: Number of image channels (3)
        - p: ViT patch size
        - ni: Number of images
        - ns: Total image-span positions (sum of n_llm_h * (n_llm_w + 1) + 2)
    """

    patches: Annotated[
        torch.Tensor, TensorShape("np", 3, "p", "p", dynamic_dims={"np"})
    ]
    # [n_vit_h, n_vit_w] per image
    vit_grid: Annotated[torch.Tensor, TensorShape("ni", 2)]
    # [n_llm_h, n_llm_w] per image
    llm_grid: Annotated[torch.Tensor, TensorShape("ni", 2)]
    types: Annotated[torch.Tensor, TensorShape("ns", dynamic_dims={"ns"})]


VL_PREFIX_MAPPING: dict[str, str | None] = {
    "layers.": "language_model.model.layers.",
    "embed.": "language_model.model.embed.",
    "norm.": "language_model.model.norm.",
    "hc_head": "language_model.model.hc_head",
    "mtp.": "language_model.model.mtp.",
}


def _make_deepseek_v4_vl_weights_mapper(text_mapper: WeightsMapper) -> WeightsMapper:
    """Keep the backend's scale rules without dropping vision weights."""
    return WeightsMapper(
        orig_to_new_prefix=dict(VL_PREFIX_MAPPING),
        orig_to_new_regex=text_mapper.orig_to_new_regex,
        orig_to_new_suffix={
            **text_mapper.orig_to_new_suffix,
            "head.weight": "language_model.lm_head.weight",
        },
        orig_to_new_substr={
            ".shared_experts.w2": ".shared_experts.down_proj",
            "mtp.": None,
        },
    )


@MULTIMODAL_REGISTRY.register_processor(
    DeepseekV4VLMultiModalProcessor,
    info=DeepseekV4VLProcessingInfo,
    dummy_inputs=DeepseekV4VLDummyInputsBuilder,
)
class DeepseekV41VLBase(
    nn.Module,
    DeepseekV4VLEncoderCudaGraphMixin,
    SupportsMultiModal,
    SupportsEncoderCudaGraph,
    SupportsPP,
    SupportsEagle3,
):
    """Shared multimodal model with a platform-specific text backbone."""

    language_model_cls: ClassVar[type[nn.Module]]
    supports_encoder_tp_data = True
    supports_mm_device_do_normalize = True
    requires_raw_input_tokens = True

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return IMAGE_PLACEHOLDER
        raise ValueError(f"Unsupported modality: {modality!r}")

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__()
        model_config = vllm_config.model_config
        config = model_config.hf_config
        self.config = config
        self.multimodal_config = model_config.multimodal_config
        assert self.multimodal_config is not None

        # The tower is always built; _mark_tower_model stubs it out
        # (StageMissingLayer, weights skipped) when the image limit is 0.
        with self._mark_tower_model(vllm_config, {"image"}):
            self.use_data_parallel = is_vit_use_data_parallel(config.vision_n_heads)
            self.vision = DeepseekV4ViT(config)
            self.aligner = DeepseekV4Aligner(config)
            self.image_start = nn.Parameter(
                torch.empty(config.hidden_size, dtype=torch.float32)
            )
            self.image_end = nn.Parameter(
                torch.empty(config.hidden_size, dtype=torch.float32)
            )
            self.image_newline = nn.Parameter(
                torch.empty(config.hidden_size, dtype=torch.float32)
            )
            self.vision.to(dtype=model_config.dtype)
            self.aligner.to(dtype=model_config.dtype)
            if self.multimodal_config.mm_device_do_normalize:
                self.vision.enable_mm_device_normalize()

        with self._mark_language_model(vllm_config):
            self.language_model = self.language_model_cls(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        # Applying the text mapper a second time would rename
        # "lm_head.weight" to "lm_lm_head.weight".
        self.hf_to_vllm_mapper = _make_deepseek_v4_vl_weights_mapper(
            self.language_model.hf_to_vllm_mapper
        )
        self.language_model.hf_to_vllm_mapper = WeightsMapper()
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.language_model.make_empty_intermediate_tensors
        )

    def _parse_and_validate_image_input(
        self, **kwargs: object
    ) -> DeepseekV4VLImagePixelInputs | None:
        patches = kwargs.pop("patches", None)
        if patches is None:
            return None
        return DeepseekV4VLImagePixelInputs(
            patches=patches,
            vit_grid=kwargs.pop("vit_grid"),
            llm_grid=kwargs.pop("llm_grid"),
            types=kwargs.pop("types"),
            resolve_bindings={"p": self.config.vision_patch_size},
        )

    def _process_image_input(
        self,
        image_input: DeepseekV4VLImagePixelInputs,
    ) -> tuple[torch.Tensor, ...]:
        patches = image_input.patches
        vit_grid = image_input.vit_grid.tolist()

        image_embeds_list: list[torch.Tensor]
        if self.use_data_parallel and get_tensor_model_parallel_world_size() > 1:
            # Data-parallel ViT: shard images across TP ranks and all-gather
            # the per-image embeddings (weights are replicated on every rank).
            image_embeds_list = run_dp_sharded_vision_tower(
                self.vision, self.aligner, patches, vit_grid
            )
        else:
            image_embeds_list = encode_images(
                self.vision, self.aligner, patches, vit_grid
            )

        embeds: list[torch.Tensor] = []
        span_offset = 0
        for image_embeds, (n_llm_h, n_llm_w) in zip(
            image_embeds_list, image_input.llm_grid.tolist(), strict=True
        ):
            span_len = num_image_tokens(n_llm_h, n_llm_w)
            embeds.append(
                self._build_image_span(
                    image_embeds,
                    image_input.types[span_offset : span_offset + span_len],
                )
            )
            span_offset += span_len
        return tuple(embeds)

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        image_embeds = kwargs.get("image_embeds")
        if image_embeds is not None:
            llm_grid = kwargs["llm_grid"]
            assert isinstance(image_embeds, torch.Tensor)
            assert isinstance(llm_grid, torch.Tensor)
            sizes = [num_image_tokens(h, w) for h, w in llm_grid.tolist()]
            return image_embeds.split(sizes)
        image_input = self._parse_and_validate_image_input(**kwargs)
        if image_input is None:
            return []
        return self._process_image_input(image_input)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm.model_executor.models.utils import _merge_multimodal_embeddings

        inputs_embeds = self.language_model.embed_input_ids(input_ids)

        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds

        assert is_multimodal is not None
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    @property
    def token_lookback_depth(self) -> int:
        return self.language_model.token_lookback_depth

    @property
    def decoder_replay_layers(self) -> DecoderReplayLayers | None:
        return self.language_model.decoder_replay_layers

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        return self.language_model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids=lookback_token_ids,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.compute_logits_local(hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.language_model.get_expert_mapping()

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        """Pre-hc_head residual stream buffer for the MTP/DSpark draft model."""
        return self.language_model.get_mtp_target_hidden_states()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(self.hf_to_vllm_mapper.apply(weights))
