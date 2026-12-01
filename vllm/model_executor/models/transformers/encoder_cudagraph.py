# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Encoder CUDA graphs for Transformers modeling backend models whose images are
encoded as fixed-size tiles that each become the same number of tokens."""

from collections.abc import Hashable
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, cast

import torch
from PIL import Image

from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import SupportsEncoderCudaGraph
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFlatField, MultiModalKwargsItem
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphPathConfig,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)

if TYPE_CHECKING:
    from transformers import PreTrainedConfig

    from vllm.config import ModelConfig, VllmConfig

    from .multimodal import MultiModalProcessingInfo

logger = init_logger(__name__)

NUM_TILES_KEY = "num_image_patches"


@dataclass(frozen=True)
class TileLayout:
    dims: dict[str, int]
    """The dim each image field stacks its tiles along."""
    templates: dict[str, torch.Tensor]
    """One tile of each image field, with tiles moved to dim 0."""
    tokens_per_tile: int


class EncoderCudaGraphMixin(SupportsEncoderCudaGraph):
    """Captures `get_image_features` for models whose image fields all hold one row
    per tile, and whose tiles each become `tokens_per_tile` tokens. Other layouts run
    eagerly, with a warning. The fields are those of a dummy image,
    so one only some images have (e.g. a `pixel_attention_mask` that isn't all ones)
    is ignored by the graphs.

    `get_image_features` must not synchronise with the GPU or produce shapes that
    depend on the data, at least while a CUDA stream is capturing."""

    model_config: "ModelConfig"
    config: "PreTrainedConfig"
    text_config: "PreTrainedConfig"
    deepstack_num_levels: int

    if TYPE_CHECKING:

        def _get_features(
            self, modality: str, pixel_values: torch.Tensor, **kwargs
        ) -> Any: ...

        def _process_image_input(self, **kwargs) -> list[torch.Tensor] | None: ...

    @cached_property
    def _maybe_tile_layout(self) -> TileLayout | None:
        processor = MULTIMODAL_REGISTRY.create_processor(self.model_config)
        info = cast("MultiModalProcessingInfo", processor.info)
        size = info.get_image_size_with_most_features()
        items: list[MultiModalKwargsItem] = []
        tokens: list[int] = []
        # A second aspect ratio, so that the tile count differs between the images.
        # One image per prompt, which is all the prompt limit is sure to allow.
        for width in (size.width, max(size.width // 3, 1)):
            result = processor(
                processor.dummy_inputs.get_dummy_text({"image": 1}),
                mm_items=info.parse_mm_data(
                    {"image": Image.new("RGB", (width, size.height))}
                ),
                hf_processor_mm_kwargs={},
            )
            (item,) = result["mm_kwargs"]["image"]
            assert item is not None
            items.append(item)
            tokens.append(result["mm_placeholders"]["image"][0].get_num_embeds())
        tiles = [int(cast(torch.Tensor, item[NUM_TILES_KEY].data)) for item in items]

        model_type = self.config.model_type
        tokens_per_tile = tokens[0] // tiles[0]
        if tokens != [n * tokens_per_tile for n in tiles]:
            logger.warning(
                "Encoder CUDA graphs are disabled because %s images do not have a "
                "constant number of tokens per tile (%s tokens from %s tiles).",
                model_type,
                tokens,
                tiles,
            )
            return None
        dims = {}
        for key, elem in items[0].items():
            if key == NUM_TILES_KEY:
                continue
            if not isinstance(elem.field, MultiModalFlatField):
                logger.warning(
                    "Encoder CUDA graphs are disabled because %s images have a "
                    "`%s` that is not split into tiles.",
                    model_type,
                    key,
                )
                return None
            dims[key] = elem.field.dim
        templates = {
            key: cast(torch.Tensor, items[0][key].data).movedim(dim, 0)[:1]
            for key, dim in dims.items()
        }
        return TileLayout(dims, templates, tokens_per_tile)

    @property
    def _tile_layout(self) -> TileLayout:
        assert (layout := self._maybe_tile_layout) is not None
        return layout

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        hidden_size = self.text_config.hidden_size * (1 + self.deepstack_num_levels)
        if (layout := self._maybe_tile_layout) is None:
            return EncoderCudaGraphConfig(
                modalities=[], buffer_keys=[], out_hidden_size=hidden_size
            )
        # Budget in whole tiles, so that batches fit without padding
        tiles = EncoderCudaGraphPathConfig(min_token_budget=layout.tokens_per_tile)
        return EncoderCudaGraphConfig(
            modalities=["image"],
            buffer_keys=list(layout.dims),
            out_hidden_size=hidden_size,
            paths={"default": tiles},
        )

    def get_encoder_cudagraph_budget_range(
        self, vllm_config: "VllmConfig"
    ) -> tuple[int, int]:
        max_budget = min(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.model_config.max_model_len,
        )
        layout = self._maybe_tile_layout
        return (layout.tokens_per_tile if layout else max_budget), max_budget

    def get_encoder_cudagraph_item_specs(
        self, mm_kwargs: dict[str, Any]
    ) -> list[EncoderItemSpec]:
        tokens_per_tile = self._tile_layout.tokens_per_tile
        return [
            EncoderItemSpec(input_size=n, output_tokens=n * tokens_per_tile)
            for n in mm_kwargs[NUM_TILES_KEY].tolist()
        ]

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        num_tiles = mm_kwargs[NUM_TILES_KEY]
        starts = [0, *num_tiles.cumsum(0).tolist()]
        spans = [(starts[i], starts[i + 1] - starts[i]) for i in indices] or [(0, 0)]
        selected = {NUM_TILES_KEY: num_tiles[indices]}
        for key, dim in self._tile_layout.dims.items():
            value = mm_kwargs[key]
            selected[key] = torch.cat([value.narrow(dim, *s) for s in spans], dim=dim)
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
    ) -> EncoderCudaGraphCaptureInputs:
        layout = self._tile_layout
        num_tiles = max(-(-token_budget // layout.tokens_per_tile), 1)
        values = {}
        for key, template in layout.templates.items():
            if template.is_floating_point():
                template = template.to(dtype)
            values[key] = template.to(device).repeat_interleave(num_tiles, dim=0)
        return EncoderCudaGraphCaptureInputs(values=values)

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        return EncoderCudaGraphReplayBuffers(
            values={
                key: mm_kwargs[key].movedim(dim, 0)
                for key, dim in self._tile_layout.dims.items()
            }
        )

    def encoder_cudagraph_forward(
        self,
        values: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        kwargs = {
            key: values[key].movedim(0, dim)
            for key, dim in self._tile_layout.dims.items()
        }
        pixel_values = kwargs.pop("pixel_values", None)
        if pixel_values is None:
            pixel_values = kwargs.pop("image_patches")
        features = self._get_features("image", pixel_values, **kwargs)
        if not isinstance(features, torch.Tensor):
            features = torch.cat([f.reshape(-1, f.shape[-1]) for f in features])
        return features.reshape(-1, features.shape[-1])

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        return torch.cat(self._process_image_input(**mm_kwargs))
