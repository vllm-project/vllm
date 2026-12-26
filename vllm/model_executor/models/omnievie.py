# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2025 The Qwen Team and HuggingFace Inc.
from collections.abc import Callable, Sequence
from itertools import accumulate

import torch
from torch import nn
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.pooler.tokwise import pooler_for_token_embed
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.tokenizers.registry import cached_tokenizer_from_config

from .interfaces import SupportsLateInteraction
from .interfaces_base import default_pooling_type
from .qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5ProcessingInfo,
)
from .qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
)
from .utils import WeightsMapper, maybe_prefix


class OmniEVIEApplyRotaryEmb(nn.Module):
    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        return ApplyRotaryEmb.forward_static(x, cos, sin, enable_fp32_compute=True)


class OmniEVIEVisionEncoder(Qwen3_VisionTransformer):
    """Qwen3.5 vision tower with reference-precision interpolation and attention."""

    def __init__(
        self,
        vision_config: Qwen3VLVisionConfig,
        norm_eps: float = 1e-6,
        quant_config: QuantizationConfig | None = None,
        input_norm: nn.Module | None = None,
        prefix: str = "",
    ) -> None:
        vllm_config = get_current_vllm_config()
        if vllm_config.compilation_config.cudagraph_mm_encoder:
            raise ValueError("OmniEVIE does not support cudagraph_mm_encoder.")
        super().__init__(vision_config, norm_eps, quant_config, input_norm, prefix)
        self.patch_embed.proj.enable_linear = False
        # The ROCm GELU fallback protects compiled paths. This encoder runs eagerly.
        use_rocm_tanh_gelu = (
            current_platform.is_rocm()
            and vision_config.hidden_act == "gelu_pytorch_tanh"
        )
        for block in self.blocks:
            block.attn.apply_rotary_emb = OmniEVIEApplyRotaryEmb()
            if use_rocm_tanh_gelu:
                block.mlp.act_fn = nn.GELU(approximate="tanh")

        rotary = self.rotary_pos_emb
        spatial_dim = rotary.head_size // 2
        inv_freq = 1.0 / (
            rotary.base
            ** (
                torch.arange(0, spatial_dim, 2, dtype=torch.float32, device=self.device)
                / spatial_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _position_ids(self, h: int, w: int) -> torch.Tensor:
        merge = self.spatial_merge_size
        rows, cols = torch.meshgrid(
            torch.arange(h, device=self.device),
            torch.arange(w, device=self.device),
            indexing="ij",
        )
        positions = torch.stack([rows, cols], dim=-1)
        return (
            positions.reshape(h // merge, merge, w // merge, merge, 2)
            .transpose(1, 2)
            .reshape(-1, 2)
        )

    def _interpolate(self, h: int, w: int) -> torch.Tensor:
        positions = self._position_ids(h, w)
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
        return pos_embeds.to(self.dtype)

    @staticmethod
    def _expand_frames(
        grid_thw: Sequence[Sequence[int]],
        spatial: Callable[[int, int], torch.Tensor],
    ) -> torch.Tensor:
        # All temporal patches of a video share the same spatial grid.
        frames = []
        for t, h, w in grid_thw:
            frames.extend([spatial(h, w)] * t)
        return frames[0] if len(frames) == 1 else torch.cat(frames)

    def fast_pos_embed_interpolate(
        self, grid_thw: Sequence[Sequence[int]]
    ) -> torch.Tensor:
        return self._expand_frames(grid_thw, self._interpolate)

    def _rotary_cos_sin(self, h: int, w: int) -> torch.Tensor:
        positions = self._position_ids(h, w).float()
        frequencies = (positions[..., None] * self.inv_freq).flatten(1)
        return torch.stack((frequencies.cos(), frequencies.sin()), dim=1)

    def rot_pos_emb(self, grid_thw: Sequence[Sequence[int]]):
        return self._expand_frames(grid_thw, self._rotary_cos_sin).unbind(1)

    def prepare_encoder_metadata(
        self,
        grid_thw_list: Sequence[Sequence[int]],
        *,
        max_batch_size: int | None = None,
        max_frames_per_batch: int | None = None,
        max_seqlen_override: int | None = None,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor | None]:
        if any(
            value is not None
            for value in (
                max_batch_size,
                max_frames_per_batch,
                max_seqlen_override,
                device,
            )
        ):
            raise ValueError("OmniEVIE does not support encoder CUDA graph metadata.")
        lengths = [h * w for t, h, w in grid_thw_list for _ in range(t)]
        cu_seqlens = None
        if len(lengths) > 1:
            # SDPA reads segment lengths on CPU, without synchronizing the GPU.
            cu_seqlens = torch.tensor(
                [0, *accumulate(lengths)], dtype=torch.int32, device="cpu"
            )
        cos, sin = self.rot_pos_emb(grid_thw_list)
        return {
            "pos_embeds": self.fast_pos_embed_interpolate(grid_thw_list),
            "rotary_pos_emb_cos": cos,
            "rotary_pos_emb_sin": sin,
            "cu_seqlens": cu_seqlens,
            "max_seqlen": None,
            "sequence_lengths": None,
        }

    def forward(
        self,
        x: torch.Tensor,
        grid_thw: torch.Tensor | list[list[int]],
        *,
        encoder_metadata: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if encoder_metadata is not None:
            raise ValueError("OmniEVIE expects per-item grid metadata.")
        if isinstance(grid_thw, torch.Tensor):
            assert grid_thw.device.type == "cpu"
            grid_thw = grid_thw.tolist()
        sizes = [t * h * w for t, h, w in grid_thw]
        return torch.cat(
            [
                super(OmniEVIEVisionEncoder, self).forward(chunk, [grid])
                for chunk, grid in zip(x.split(sizes), grid_thw)
            ]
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
        nn.Module.__init__(self)
        model_config = vllm_config.model_config
        config = model_config.hf_config
        multimodal_config = model_config.get_multimodal_config()
        self.config = config
        self.model_config = model_config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self._init_video_pruning(multimodal_config)
        self._tokenizer = cached_tokenizer_from_config(model_config)
        self.use_deepstack = hasattr(config.vision_config, "deepstack_visual_indexes")
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level
        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = OmniEVIEVisionEncoder(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=vllm_config.quant_config,
                input_norm=build_mm_input_norm(model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )
        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5ForCausalLM(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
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

    def get_encoder_cudagraph_config(self):
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphConfig

        # SDPA segments and per-item shapes are determined by CPU grid metadata.
        return EncoderCudaGraphConfig(
            modalities=[], buffer_keys=[], out_hidden_size=self.visual_dim
        )
