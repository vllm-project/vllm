# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2025 The Qwen Team and HuggingFace Inc.
from collections.abc import Iterable
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.pooler.tokwise import pooler_for_token_embed
from vllm.multimodal import MULTIMODAL_REGISTRY

from .interfaces import SupportsLateInteraction
from .interfaces_base import default_pooling_type
from .qwen3_5 import Qwen3_5ForConditionalGeneration, Qwen3_5ProcessingInfo
from .qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
)
from .utils import AutoWeightsLoader, WeightsMapper


class OmniEVIEVisionEncoder(nn.Module):
    """Qwen3.5 vision tower with reference-precision interpolation and attention."""

    def __init__(self, visual: Qwen3_VisionTransformer):
        super().__init__()
        self.patch_embed = visual.patch_embed
        self.patch_embed.proj.enable_linear = False
        self.input_norm = visual.input_norm
        self.pos_embed = visual.pos_embed
        self.blocks = visual.blocks
        self.merger = visual.merger
        self.spatial_merge_size = visual.spatial_merge_size
        self.num_grid_per_side = visual.num_grid_per_side
        self.out_hidden_size = visual.out_hidden_size

        rotary = visual.rotary_pos_emb
        spatial_dim = rotary.head_size // 2
        inv_freq = 1.0 / (
            rotary.base
            ** (
                torch.arange(0, spatial_dim, 2, dtype=torch.float32, device=self.device)
                / spatial_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_embed.proj.weight.device

    def _positions(
        self, t: int, h: int, w: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        merge = self.spatial_merge_size
        rows, cols = torch.meshgrid(
            torch.arange(h, device=self.device),
            torch.arange(w, device=self.device),
            indexing="ij",
        )
        positions = torch.stack([rows, cols], dim=-1)
        positions = (
            positions.reshape(h // merge, merge, w // merge, merge, 2)
            .transpose(1, 2)
            .reshape(-1, 2)
            .repeat(t, 1)
        )

        # Keep interpolation weights and the weighted sum in FP32.
        coordinates = positions.float() * (self.num_grid_per_side - 1)
        divisors = positions.new_empty(2)
        divisors[0].fill_(max(h - 1, 1))
        divisors[1].fill_(max(w - 1, 1))
        coordinates = coordinates / divisors
        floor = coordinates.floor()
        offsets = torch.arange(2, device=self.device)
        taps = (floor.long()[..., None] + offsets).clamp(0, self.num_grid_per_side - 1)
        distance = (coordinates[..., None] - floor[..., None] - offsets).abs()
        weights = (1 - distance).clamp(min=0)
        indices = (
            taps[:, 0, :, None] * self.num_grid_per_side + taps[:, 1, None, :]
        ).flatten(1)
        weights = (weights[:, 0, :, None] * weights[:, 1, None, :]).flatten(1)
        pos_embeds = (self.pos_embed(indices) * weights[..., None]).sum(1)

        frequencies = (positions.float()[..., None] * self.inv_freq).flatten(1)
        cos = frequencies.cos().repeat(1, 2)
        sin = frequencies.sin().repeat(1, 2)
        return pos_embeds.to(self.dtype), cos, sin

    @staticmethod
    def _rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        first, second = x.chunk(2, dim=-1)
        rotated = torch.cat([-second, first], dim=-1)
        return (x * cos[:, None] + rotated * sin[:, None]).to(dtype)

    def _encode(self, pixels: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
        hidden = self.patch_embed(self.input_norm(pixels, self.dtype))
        pos_embeds, cos, sin = self._positions(t, h, w)
        hidden = hidden + pos_embeds
        lengths = [h * w] * t
        for block in self.blocks:
            attn = block.attn
            qkv, _ = attn.qkv(block.norm1(hidden))
            q, k, v = (
                qkv.reshape(len(hidden), 3, attn.num_attention_heads_per_partition, -1)
                .permute(1, 0, 2, 3)
                .unbind(0)
            )
            q, k = self._rotary(q, cos, sin), self._rotary(k, cos, sin)
            chunks = [
                value.transpose(0, 1).unsqueeze(0).split(lengths, dim=2)
                for value in (q, k, v)
            ]
            outputs = [
                F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=attn.hidden_size_per_attention_head**-0.5,
                )
                .transpose(1, 2)
                .contiguous()
                for query, key, value in zip(*chunks)
            ]
            output, _ = attn.proj(torch.cat(outputs, dim=1).reshape(len(hidden), -1))
            hidden = hidden + output
            hidden = hidden + block.mlp(block.norm2(hidden))
        return self.merger(hidden)

    def forward(
        self, pixels: torch.Tensor, grid_thw: torch.Tensor | list[list[int]]
    ) -> torch.Tensor:
        if isinstance(grid_thw, torch.Tensor):
            assert grid_thw.device.type == "cpu"
            grid_thw = grid_thw.tolist()
        sizes = [t * h * w for t, h, w in grid_thw]
        return torch.cat(
            [
                self._encode(chunk, t, h, w)
                for chunk, (t, h, w) in zip(pixels.split(sizes), grid_thw)
            ]
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=Qwen3_VisionTransformer.hf_to_vllm_mapper
        )


@default_pooling_type(seq_pooling_type="CLS", tok_pooling_type="ALL")
@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_5ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class OmniEVIEBackbone(Qwen3_5ForConditionalGeneration, SupportsLateInteraction):
    """OmniEVIE's uncompressed multi-vector encoder."""

    is_pooling_model = True

    # The checkpoint also ships query_gate.safetensors for retrieval clients.
    allow_patterns_overrides = ["model.safetensors", "model-*.safetensors"]

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "language_model.": "language_model.model.",
            "custom_text_proj.": "pooler.head.projector.",
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)

        model_config = vllm_config.model_config
        pooler_config = model_config.pooler_config
        assert pooler_config is not None
        self.pooler = pooler_for_token_embed(
            pooler_config,
            projector=nn.Linear(
                model_config.get_hidden_size(),
                model_config.embedding_size,
                dtype=model_config.head_dtype,
            ),
        )

    @contextmanager
    def _mark_tower_model(self, vllm_config, modalities, **kwargs):
        with super()._mark_tower_model(vllm_config, modalities, **kwargs):
            yield
            if isinstance(self.visual, Qwen3_VisionTransformer):
                self.visual = OmniEVIEVisionEncoder(self.visual)

    def get_encoder_cudagraph_config(self):
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphConfig

        # SDPA segments and per-item shapes are determined by CPU grid metadata.
        return EncoderCudaGraphConfig(
            modalities=[], buffer_keys=[], out_hidden_size=self.visual_dim
        )
