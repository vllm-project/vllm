# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
from transformers import (
    Cosmos3EdgeConfig,
    Cosmos3EdgeImageProcessor,
    Cosmos3EdgeTextConfig,
    Cosmos3EdgeVideoProcessor,
    NemotronHConfig,
    ProcessorMixin,
)
from transformers.models.cosmos3_edge.image_processing_cosmos3_edge import (
    smart_resize,
)

from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.model_executor.layers.fusion.mm_input_norm import (
    IdentityInputNorm,
    build_mm_input_norm,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.models.nemotron_h.common.model import (
    NemotronHAttention,
    NemotronHMLPDecoderLayer,
    NemotronHModel,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.multimodal.parse import ImageSize
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphReplayBuffers,
)

from .encoder_cudagraph_utils import Qwen2VLEncoderCudaGraphMixin
from .interfaces import (
    MultiModalEmbeddings,
    SupportsMRoPE,
    SupportsMultiModal,
    SupportsPP,
)
from .lfm2_siglip2 import Siglip2VisionTransformer
from .qwen2_5_vl import (
    Qwen2_5_VLImageEmbeddingInputs,
    Qwen2_5_VLImageInputs,
    Qwen2_5_VLImagePixelInputs,
    Qwen2_5_VLVideoEmbeddingInputs,
    Qwen2_5_VLVideoInputs,
    Qwen2_5_VLVideoPixelInputs,
)
from .qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    maybe_prefix,
)
from .vision import (
    is_vit_use_data_parallel,
    run_dp_sharded_mrope_vision_model,
)


class Cosmos3EdgeVisionEncoder(Siglip2VisionTransformer):
    """Adapts Cosmos (T, H, W) metadata to vLLM packed SigLIP2."""

    @property
    def dtype(self) -> torch.dtype:
        return self.embeddings.patch_embedding.weight.dtype

    def encode(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        # SigLIP2 attends to each frame independently, so expand every THW
        # entry into T separate HW attention sequences.
        grid_thw_cpu = grid_thw.to(device="cpu")
        spatial_shapes = torch.repeat_interleave(
            grid_thw_cpu[:, 1:],
            grid_thw_cpu[:, 0],
            dim=0,
        )
        lengths_cpu = spatial_shapes.prod(dim=-1).to(torch.int32)
        lengths = async_tensor_h2d(lengths_cpu, pixel_values.device)

        cu_seqlens = torch.zeros(
            lengths.numel() + 1,
            dtype=torch.int32,
            device=pixel_values.device,
        )
        cu_seqlens[1:] = lengths.cumsum(dim=0)

        max_seqlen = lengths_cpu.max().reshape(1)

        return super().forward(
            pixel_values_packed=pixel_values,
            spatial_shapes=spatial_shapes,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )[0]


def _merge_windows_to_raster(
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    merge_size: int,
) -> torch.Tensor:
    """Reorder the processor's merge-window-major patches to raster order."""
    chunks = []
    for chunk, (t, h, w) in zip(
        pixel_values.split(grid_thw.prod(-1).tolist()), grid_thw.tolist()
    ):
        chunk = chunk.view(
            t, h // merge_size, w // merge_size, merge_size, merge_size, -1
        )
        chunks.append(chunk.permute(0, 1, 3, 2, 4, 5).reshape(t * h * w, -1))
    return torch.cat(chunks)


def patch_merging_by_param(
    image_embeds: torch.Tensor,
    grid_thw: torch.Tensor,
    merge_size: int = 2,
) -> torch.Tensor:
    """Merge each spatial `merge_size` block into the channel dimension."""
    merged_embeds: list[torch.Tensor] = []
    current_idx = 0
    hidden_size = image_embeds.shape[-1]

    for grid in grid_thw:
        t, h, w = grid.tolist()
        if h % merge_size != 0 or w % merge_size != 0:
            raise ValueError(
                "Grid height and width must be divisible by merge_size: "
                f"got grid={(t, h, w)} and merge_size={merge_size}."
            )

        num_patches = t * h * w
        media_embeds = image_embeds[current_idx : current_idx + num_patches]
        if media_embeds.shape[0] != num_patches:
            raise ValueError(
                "image_embeds contains fewer patches than grid_thw describes."
            )
        current_idx += num_patches

        media_embeds = media_embeds.view(t, h, w, hidden_size)
        media_embeds = media_embeds.view(
            t,
            h // merge_size,
            merge_size,
            w // merge_size,
            merge_size,
            hidden_size,
        )
        media_embeds = media_embeds.permute(0, 1, 3, 2, 4, 5).contiguous()
        merged_embeds.append(
            media_embeds.view(-1, merge_size * merge_size * hidden_size)
        )

    if current_idx != image_embeds.shape[0]:
        raise ValueError(
            "image_embeds contains more patches than grid_thw describes: "
            f"got {image_embeds.shape[0]}, expected {current_idx}."
        )
    if not merged_embeds:
        return image_embeds.new_empty((0, merge_size * merge_size * hidden_size))
    return torch.cat(merged_embeds, dim=0)


class Cosmos3EdgePatchMerger(nn.Module):
    """Projector: LayerNorm -> Linear -> GELU -> Linear.

    input_hidden_size * spatial_merge_size² -> merger_intermediate_size
    -> out_hidden_size
    """

    def __init__(
        self,
        input_hidden_size: int,
        out_hidden_size: int,
        merger_intermediate_size: int,
        spatial_merge_size: int = 2,
        use_postshuffle_norm: bool = False,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        use_data_parallel = is_vit_use_data_parallel()
        self.spatial_merge_size = spatial_merge_size
        self.hidden_size = input_hidden_size * (spatial_merge_size**2)
        self.input_hidden_size = input_hidden_size
        self.out_hidden_size = out_hidden_size
        self.use_postshuffle_norm = use_postshuffle_norm

        norm_dim = self.hidden_size if use_postshuffle_norm else input_hidden_size
        self.norm = nn.LayerNorm(norm_dim, eps=1e-6)

        self.linear_fc1 = ColumnParallelLinear(
            self.hidden_size,
            merger_intermediate_size,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.linear_fc1",
            disable_tp=use_data_parallel,
        )
        self.act_fn = nn.GELU()
        self.linear_fc2 = RowParallelLinear(
            merger_intermediate_size,
            out_hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.linear_fc2",
            disable_tp=use_data_parallel,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_postshuffle_norm:
            x = self.norm(x.view(-1, self.hidden_size))
        else:
            x = self.norm(x).view(-1, self.hidden_size)

        x, _ = self.linear_fc1(x)
        x = self.act_fn(x)
        x, _ = self.linear_fc2(x)
        return x


@functools.lru_cache(maxsize=128)
def _get_frame_gather_idx(h: int, w: int, merge_size: int) -> torch.Tensor:
    if h % merge_size != 0 or w % merge_size != 0:
        raise ValueError(
            "Grid height and width must be divisible by merge_size: "
            f"got grid={(h, w)} and merge_size={merge_size}."
        )
    sub = torch.arange(merge_size, dtype=torch.int64)
    dh_grid, dw_grid = torch.meshgrid(sub, sub, indexing="ij")
    rows = torch.arange(h // merge_size, dtype=torch.int64)
    cols = torch.arange(w // merge_size, dtype=torch.int64)
    rr, cc = torch.meshgrid(rows, cols, indexing="ij")
    return (
        (rr.reshape(-1, 1) * merge_size + dh_grid.reshape(-1)) * w
        + (cc.reshape(-1, 1) * merge_size + dw_grid.reshape(-1))
    ).reshape(-1)


class Cosmos3EdgeVisionModel(nn.Module):
    """Complete Cosmos vision tower returning language-model embeddings."""

    def __init__(
        self,
        config: Cosmos3EdgeConfig,
        quant_config=None,
        input_norm: nn.Module | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        vision_config = config.vision_config
        self.spatial_merge_size = vision_config.spatial_merge_size
        self.num_channels = vision_config.num_channels
        self.hidden_size = vision_config.hidden_size
        self.out_hidden_size = config.text_config.hidden_size
        self.input_norm = input_norm if input_norm is not None else IdentityInputNorm()
        self.tp_size = (
            1 if is_vit_use_data_parallel() else get_tensor_model_parallel_world_size()
        )

        self.encoder = Cosmos3EdgeVisionEncoder(
            vision_config,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "encoder"),
        )
        self.projector = Cosmos3EdgePatchMerger(
            input_hidden_size=vision_config.hidden_size,
            out_hidden_size=self.out_hidden_size,
            merger_intermediate_size=config.projector_hidden_size,
            spatial_merge_size=self.spatial_merge_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "projector"),
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.encoder.dtype

    @property
    def device(self) -> torch.device:
        return self.encoder.embeddings.patch_embedding.weight.device

    @property
    def attn_backend(self) -> AttentionBackendEnum:
        return self.encoder.encoder.layers[0].self_attn.attn.attn_backend

    def prepare_encoder_metadata(
        self,
        grid_thw_list: Sequence[Sequence[int]],
        *,
        max_batch_size: int | None = None,
        max_frames_per_batch: int | None = None,
        max_seqlen_override: int | None = None,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor | None]:
        target_device = self.device if device is None else device
        grid_thw_cpu = torch.tensor(grid_thw_list, dtype=torch.int64, device="cpu")
        spatial_shapes = torch.repeat_interleave(
            grid_thw_cpu[:, 1:],
            grid_thw_cpu[:, 0],
            dim=0,
        )
        lengths_list = (spatial_shapes[:, 0] * spatial_shapes[:, 1]).tolist()
        pos_embeds = self.encoder.embeddings.get_packed_pos_embeds(
            spatial_shapes,
            lengths_list=lengths_list,
            device=target_device,
        )

        cu_seqlens_np = np.concatenate(
            [
                np.zeros(1, dtype=np.int32),
                np.asarray(lengths_list, dtype=np.int32).cumsum(dtype=np.int32),
            ]
        )
        if max_batch_size is not None or max_frames_per_batch is not None:
            pad_to = max(max_batch_size or 0, max_frames_per_batch or 0)
            num_seqs = len(cu_seqlens_np) - 1
            if num_seqs < pad_to:
                cu_seqlens_np = np.concatenate(
                    [
                        cu_seqlens_np,
                        np.full(
                            pad_to - num_seqs,
                            cu_seqlens_np[-1],
                            dtype=np.int32,
                        ),
                    ]
                )

        sequence_lengths = MMEncoderAttention.maybe_compute_seq_lens(
            self.attn_backend, cu_seqlens_np, target_device
        )
        if max_seqlen_override is not None:
            max_seqlen_val = MMEncoderAttention.compute_max_seqlen(
                self.attn_backend,
                np.array([0, max_seqlen_override], dtype=np.int32),
            )
        else:
            max_seqlen_val = MMEncoderAttention.compute_max_seqlen(
                self.attn_backend, cu_seqlens_np
            )
        max_seqlen = torch.tensor(max_seqlen_val, dtype=torch.int32)
        cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(
            self.attn_backend,
            cu_seqlens_np,
            hidden_size=self.hidden_size,
            tp_size=self.tp_size,
            device=target_device,
        )

        merge_size = self.spatial_merge_size
        if len(grid_thw_list) == 1 and grid_thw_list[0][0] == 1:
            _, h, w = grid_thw_list[0]
            gather_idx_cpu = _get_frame_gather_idx(int(h), int(w), merge_size)
        else:
            gather_parts: list[torch.Tensor] = []
            offset = 0
            for t, h, w in grid_thw_list:
                frame_idx = _get_frame_gather_idx(int(h), int(w), merge_size)
                if t == 1:
                    gather_parts.append(
                        frame_idx if offset == 0 else frame_idx + offset
                    )
                else:
                    frame_offsets = (
                        torch.arange(t, dtype=torch.int64) * (h * w) + offset
                    )
                    gather_parts.append(
                        (frame_offsets[:, None] + frame_idx[None, :]).reshape(-1)
                    )
                offset += t * h * w
            gather_idx_cpu = (
                torch.cat(gather_parts)
                if gather_parts
                else torch.empty(0, dtype=torch.int64)
            )
        gather_idx = async_tensor_h2d(gather_idx_cpu, device=target_device)

        return {
            "pos_embeds": pos_embeds,
            "cu_seqlens": cu_seqlens,
            "max_seqlen": max_seqlen,
            "sequence_lengths": sequence_lengths,
            "gather_idx": gather_idx,
        }

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor | list[list[int]] | None = None,
        encoder_metadata: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        # Patches are channel-last, so normalize per pixel. The norm is
        # elementwise, so it also applies to the raster-ordered graph inputs.
        pixel_values = self.input_norm(
            pixel_values.reshape(-1, self.num_channels), self.dtype
        ).view(pixel_values.shape)
        if encoder_metadata is not None:
            image_embeds = self.encoder(
                pixel_values_packed=pixel_values,
                spatial_shapes=None,
                cu_seqlens=encoder_metadata["cu_seqlens"],
                max_seqlen=encoder_metadata["max_seqlen"],
                pos_embeds=encoder_metadata["pos_embeds"],
                sequence_lengths=encoder_metadata.get("sequence_lengths"),
            )[0]
            image_embeds = image_embeds[encoder_metadata["gather_idx"]].view(
                -1,
                self.spatial_merge_size**2,
                self.projector.input_hidden_size,
            )
            return self.projector(image_embeds)

        assert grid_thw is not None
        grid_thw = torch.as_tensor(grid_thw, dtype=torch.int64, device="cpu")
        pixel_values = _merge_windows_to_raster(
            pixel_values, grid_thw, self.spatial_merge_size
        )
        image_embeds = self.encoder.encode(pixel_values, grid_thw)
        image_embeds = patch_merging_by_param(
            image_embeds,
            grid_thw,
            merge_size=self.spatial_merge_size,
        )
        image_embeds = image_embeds.view(
            -1,
            self.spatial_merge_size**2,
            self.projector.input_hidden_size,
        )
        return self.projector(image_embeds)


class Cosmos3EdgeProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config(Cosmos3EdgeConfig)

    def get_hf_processor(self, **kwargs: object) -> ProcessorMixin:
        return self.ctx.get_hf_processor(**kwargs)

    def _get_vision_info(
        self,
        *,
        image_width: int,
        image_height: int,
        num_frames: int = 2,
        do_resize: bool = True,
        image_processor: Cosmos3EdgeImageProcessor | Cosmos3EdgeVideoProcessor,
        mm_kwargs: Mapping[str, object],
        modality: Literal["image", "video"] | None = None,
    ) -> tuple[ImageSize, int]:
        # Images and videos share one resize rule with no temporal patching
        if modality is None:
            is_video = isinstance(image_processor, Cosmos3EdgeVideoProcessor)
            modality = "video" if is_video else "image"
        vision_config = self.get_hf_config().vision_config
        patch_size = vision_config.patch_size
        merge_size = vision_config.spatial_merge_size

        merged_mm_kwargs = self._merge_and_resolve_mm_processor_kwargs(mm_kwargs)
        scope = "videos_kwargs" if modality == "video" else "images_kwargs"
        size = self._get_vision_size(
            merged_mm_kwargs.get(scope, {}),
            default_size=image_processor.size,
        )

        if do_resize:
            image_height, image_width = smart_resize(
                num_frames=num_frames,
                height=image_height,
                width=image_width,
                temporal_factor=1,
                factor=patch_size * merge_size,
                min_pixels=size["shortest_edge"],
                max_pixels=size["longest_edge"],
            )

        grid_h = image_height // patch_size
        grid_w = image_width // patch_size
        num_vision_tokens = max(num_frames, 1) * grid_h * grid_w // merge_size**2
        return ImageSize(width=image_width, height=image_height), num_vision_tokens


class Cosmos3EdgeMultiModalProcessor(Qwen3VLMultiModalProcessor):
    # The HF processor replaced the chat template's outer
    # `<|vision_start|>`/`<|vision_end|>` before Transformers 5.25 too.
    # TODO: remove once Transformers 5.25 is the minimum supported version.
    _expands_only_video_token = False


class Cosmos3EdgeDummyInputsBuilder(Qwen3VLDummyInputsBuilder):
    pass


class Cosmos3EdgeAttention(NemotronHAttention):
    """Nemotron-H attention with interleaved multimodal RoPE."""

    def __init__(
        self,
        config: NemotronHConfig,
        layer_idx: int,
        model_config=None,
        cache_config=None,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            config,
            layer_idx,
            model_config,
            cache_config,
            quant_config,
            prefix,
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
        )

    def forward_with_positions(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class Cosmos3EdgeAttentionDecoderLayer(nn.Module):
    """Pre-norm attention layer for the Cosmos3 Edge dense text model."""

    def __init__(
        self,
        config: NemotronHConfig,
        layer_idx: int,
        model_config=None,
        cache_config=None,
        quant_config=None,
        parallel_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        get_layer_config = getattr(config, "get_nemotron_h_config_for_layer", None)
        layer_config = get_layer_config(layer_idx) if get_layer_config else config
        self.mixer = Cosmos3EdgeAttention(
            layer_config,
            layer_idx,
            model_config,
            cache_config,
            quant_config,
            prefix=f"{prefix}.mixer",
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, residual = self.norm(hidden_states, residual)
        hidden_states = self.mixer.forward_with_positions(positions, hidden_states)
        return hidden_states, residual


class Cosmos3EdgeTextModel(NemotronHModel):
    """Nemotron-H backbone with Cosmos-owned checkpoint name mapping."""

    # The enclosing Cosmos model maps and packs checkpoint weights. Disabling
    # Nemotron-H's checkpoint-specific hook prevents those names from being
    # remapped a second time when AutoWeightsLoader descends into this module.
    load_weights = None  # type: ignore[assignment]


def _to_nemotron_h_config(text_config: Cosmos3EdgeTextConfig) -> NemotronHConfig:
    """Express the dense text model as Nemotron-H attention and MLP layers."""
    config_dict = text_config.to_dict()
    for key in ("model_type", "num_hidden_layers", "transformers_version"):
        config_dict.pop(key, None)
    rope_parameters = config_dict.pop("rope_parameters")
    config = NemotronHConfig(
        layers_block_type=["full_attention", "mlp"] * text_config.num_hidden_layers,
        mlp_hidden_act=config_dict.pop("hidden_act"),
        layer_norm_epsilon=config_dict.pop("rms_norm_eps"),
        **config_dict,
    )
    # Set after init because Nemotron-H's RoPE validation rejects mRoPE keys
    config.rope_parameters = {**rope_parameters, "mrope_interleaved": True}
    return config


class Cosmos3EdgeForCausalLM(nn.Module):
    """Minimal CausalLM wrapper for the Cosmos3 Edge dense text model."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        text_config = _to_nemotron_h_config(vllm_config.model_config.hf_config)
        vllm_config = vllm_config.with_hf_config(
            text_config, architectures=["NemotronHForCausalLM"]
        )

        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self.config = text_config
        pattern = text_config.hybrid_override_pattern
        unsupported = set(pattern) - {"*", "-"}
        if unsupported:
            raise ValueError(
                "Cosmos3 Edge only supports attention (`*`) and MLP (`-`) "
                f"layers, but found: {sorted(unsupported)}"
            )
        if len(pattern) != text_config.num_hidden_layers:
            raise ValueError(
                "hybrid_override_pattern must contain one entry per layer: "
                f"expected {text_config.num_hidden_layers}, "
                f"got {len(pattern)}"
            )

        self.model = Cosmos3EdgeTextModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
            decoder_layer_types={
                "*": Cosmos3EdgeAttentionDecoderLayer,
                "-": NemotronHMLPDecoderLayer,
            },
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                text_config.vocab_size,
                text_config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(text_config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        return self.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)


def _cosmos3_edge_diffusers_prefix_map() -> dict[str, str]:
    """Map Diffusers blocks to interleaved Nemotron-H layers.

    The checkpoint stores attention and MLP in one `layers.N` block, while
    the Nemotron-H model represents them as separate decoder layers. Therefore,
    checkpoint block `N` maps its attention to layer `2N` and its MLP to
    layer `2N + 1`.
    """
    mappings = {
        "embed_tokens.": "language_model.model.embed_tokens.",
        "norm.": "language_model.model.norm_f.",
    }
    for physical_idx in range(28):
        attention_idx = 2 * physical_idx
        mlp_idx = attention_idx + 1
        source_prefix = f"layers.{physical_idx}"
        attention_prefix = f"language_model.model.layers.{attention_idx}"
        mlp_prefix = f"language_model.model.layers.{mlp_idx}"
        mappings.update(
            {
                f"{source_prefix}.input_layernorm.": f"{attention_prefix}.norm.",
                **{
                    f"{source_prefix}.self_attn.{proj}_proj.": (
                        f"{attention_prefix}.mixer.{proj}_proj."
                    )
                    for proj in ("q", "k", "v", "o")
                },
                f"{source_prefix}.post_attention_layernorm.": (f"{mlp_prefix}.norm."),
                f"{source_prefix}.mlp.": f"{mlp_prefix}.mixer.",
            }
        )
    return mappings


@MULTIMODAL_REGISTRY.register_processor(
    Cosmos3EdgeMultiModalProcessor,
    info=Cosmos3EdgeProcessingInfo,
    dummy_inputs=Cosmos3EdgeDummyInputsBuilder,
)
class Cosmos3EdgeForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsPP,
    SupportsMRoPE,
    Qwen2VLEncoderCudaGraphMixin,
):
    """Cosmos3 Edge model with a SigLIP2 vision encoder.

    Architecture:
        - self.visual: SigLIP2 encoder + patch merger + projector
        - self.language_model: Cosmos3EdgeForCausalLM (pure attention + RoPE)
    """

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".q_proj.": (".qkv_proj.", "q"),
            ".k_proj.": (".qkv_proj.", "k"),
            ".v_proj.": (".qkv_proj.", "v"),
        },
        orig_to_new_prefix={
            **_cosmos3_edge_diffusers_prefix_map(),
            "proj_in.": None,
            "proj_out.": None,
            "time_embedder.": None,
            "action_proj_in.": None,
            "action_proj_out.": None,
            "audio_modality_embed": None,
            "action_modality_embed": None,
            "model.visual.": "visual.encoder.",
            "model.projector.": "visual.projector.",
            "lm_head.": "language_model.lm_head.",
            "model.language_model.": "language_model.model.",
        },
        orig_to_new_substr={
            "_moe_gen": None,
            "k_norm_und_for_gen": None,
            ".add_q_proj.": None,
            ".add_k_proj.": None,
            ".add_v_proj.": None,
            ".to_add_out.": None,
            ".norm_added_q.": None,
            ".norm_added_k.": None,
            ".self_attn.to_q.": ".self_attn.q_proj.",
            ".self_attn.to_k.": ".self_attn.k_proj.",
            ".self_attn.to_v.": ".self_attn.v_proj.",
            ".self_attn.to_out.": ".self_attn.o_proj.",
            "language_model.embeddings": "language_model.embed_tokens",
            # ModelOpt-native dialect (diffusers/transformers read these; vLLM reads
            # weight_scale/input_scale instead), drop so AutoWeightsLoader passes
            ".input_quantizer.": None,
            ".weight_quantizer.": None,
            ".output_quantizer.": None,
        },
    )

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    }

    # Cosmos3 Edge unified Diffusers checkpoints store reasoner weights across
    # transformer/ and vision_encoder/. Match both while excluding VAE weights.
    allow_patterns_overrides = ["[tv]*er/*.safetensors"]

    supports_encoder_tp_data = True
    supports_mm_device_do_normalize = True

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return "<|vision_start|><|image_pad|><|vision_end|>"
        if modality.startswith("video"):
            return "<|vision_start|><|video_pad|><|vision_end|>"
        raise ValueError(f"Unsupported modality: {modality}")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        super().__init__()

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        assert multimodal_config is not None

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Cosmos3EdgeVisionModel(
                config,
                quant_config=quant_config,
                input_norm=build_mm_input_norm(vllm_config.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = Cosmos3EdgeForCausalLM(
                vllm_config=vllm_config.with_hf_config(config.text_config),
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        attn_backend = self.visual.attn_backend
        # TORCH_SDPA syncs cu_seqlens on host during forward.
        modalities = (
            []
            if attn_backend == AttentionBackendEnum.TORCH_SDPA
            else ["image", "video"]
        )
        max_frames = self.get_max_frames_per_video() if "video" in modalities else 1
        padding_logics = MMEncoderAttention.get_cu_seqlens_padding_logics(
            attn_backend, "cu_seqlens"
        )
        return EncoderCudaGraphConfig(
            modalities=modalities,
            buffer_keys=[
                "pixel_values",
                "pos_embeds",
                "cu_seqlens",
                "max_seqlen",
                "sequence_lengths",
                "gather_idx",
            ],
            padding_logics=padding_logics,
            out_hidden_size=self.visual.out_hidden_size,
            max_frames_per_video=max_frames,
        )

    def get_max_frames_per_video(self) -> int:
        if self.multimodal_config.get_limit_per_prompt("video") == 0:
            return 0
        info = MULTIMODAL_REGISTRY.get_processing_info(self.model_config)
        assert isinstance(info, Cosmos3EdgeProcessingInfo)
        return info.get_num_frames_with_most_features(
            seq_len=self.model_config.max_model_len,
            num_videos=self.multimodal_config.get_limit_per_prompt("video"),
        )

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
        m = self.visual.spatial_merge_size
        per_item_output = (token_budget + max_batch_size - 1) // max_batch_size
        frames_per_item = max_frames_per_batch // max_batch_size
        if frames_per_item > 1:
            tokens_per_frame = (
                per_item_output + frames_per_item - 1
            ) // frames_per_item
            grid_config = [
                [frames_per_item, m, tokens_per_frame * m]
                for _ in range(max_batch_size)
            ]
        else:
            grid_config = [[1, m, per_item_output * m] for _ in range(max_batch_size)]

        patch_dim = self.visual.encoder.embeddings.patch_embedding.input_size
        # Overwritten on replay; uint8 when normalization is fused on-device.
        dummy_pixel_values = torch.zeros(
            sum(t * h * w for t, h, w in grid_config),
            patch_dim,
            device=device,
            dtype=self.visual.input_norm.input_dtype or dtype,
        )
        metadata = self.visual.prepare_encoder_metadata(
            grid_config,
            max_batch_size=max_batch_size,
            max_frames_per_batch=max_frames_per_batch,
            max_seqlen_override=token_budget * m**2,
            device=device,
        )
        values = {
            k: v
            for k, v in (metadata | {"pixel_values": dummy_pixel_values}).items()
            if v is not None
        }
        return EncoderCudaGraphCaptureInputs(values=values)

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        grid_thw_list = self._get_grid_thw_by_modality(mm_kwargs)
        grid_thw_cpu = torch.tensor(grid_thw_list, dtype=torch.int64, device="cpu")
        pixel_values = self._get_pixel_values_by_modality(mm_kwargs)
        if pixel_values.device != self.visual.device:
            pixel_values = pixel_values.to(self.visual.device, non_blocking=True)
        pixel_values_raster = _merge_windows_to_raster(
            pixel_values, grid_thw_cpu, self.visual.spatial_merge_size
        )
        metadata = self.visual.prepare_encoder_metadata(
            grid_thw_list,
            device=self.visual.device,
        )
        metadata.pop("max_seqlen", None)
        values: dict[str, torch.Tensor | None] = metadata | {
            "pixel_values": pixel_values_raster,
        }
        return EncoderCudaGraphReplayBuffers(values=values)

    def _get_image_features(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Run the complete vision tower and split by media item."""
        image_embeds = self.visual(pixel_values, grid_thw=grid_thw)
        sizes = (grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        return image_embeds.split(sizes)

    def _parse_and_validate_image_input(
        self, **kwargs: object
    ) -> Qwen2_5_VLImageInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        image_embeds = kwargs.pop("image_embeds", None)
        image_grid_thw = kwargs.pop("image_grid_thw", None)

        if pixel_values is None and image_embeds is None:
            return None

        if pixel_values is not None:
            return Qwen2_5_VLImagePixelInputs(
                type="pixel_values",
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )

        if image_embeds is not None:
            return Qwen2_5_VLImageEmbeddingInputs(
                type="image_embeds",
                image_embeds=image_embeds,
                image_grid_thw=image_grid_thw,
            )

        raise AssertionError

    def _parse_and_validate_video_input(
        self, **kwargs: object
    ) -> Qwen2_5_VLVideoInputs | None:
        pixel_values_videos = kwargs.pop("pixel_values_videos", None)
        video_embeds = kwargs.pop("video_embeds", None)
        video_grid_thw = kwargs.pop("video_grid_thw", None)
        second_per_grid_ts = kwargs.pop("second_per_grid_ts", None)

        if pixel_values_videos is None and video_embeds is None:
            return None

        if pixel_values_videos is not None:
            return Qwen2_5_VLVideoPixelInputs(
                type="pixel_values_videos",
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
            )

        if video_embeds is not None:
            return Qwen2_5_VLVideoEmbeddingInputs(
                type="video_embeds",
                video_embeds=video_embeds,
                video_grid_thw=video_grid_thw,
            )

        raise AssertionError

    def _process_image_input(
        self, image_input: Qwen2_5_VLImageInputs
    ) -> tuple[torch.Tensor, ...]:
        grid_thw = image_input["image_grid_thw"]
        assert grid_thw.ndim == 2

        if image_input["type"] == "image_embeds":
            image_embeds = image_input["image_embeds"].type(self.visual.dtype)
            merge_size = self.visual.spatial_merge_size
            sizes = (grid_thw.prod(-1) // merge_size // merge_size).tolist()
            return image_embeds.split(sizes)

        pixel_values = image_input["pixel_values"]
        if self.use_data_parallel:
            return run_dp_sharded_mrope_vision_model(
                self.visual, pixel_values, grid_thw.tolist(), rope_type="rope_3d"
            )
        return self._get_image_features(pixel_values, grid_thw)

    def _process_video_input(
        self, video_input: Qwen2_5_VLVideoInputs
    ) -> tuple[torch.Tensor, ...]:
        grid_thw = video_input["video_grid_thw"]
        assert grid_thw.ndim == 2

        if video_input["type"] == "video_embeds":
            video_embeds = video_input["video_embeds"].type(self.visual.dtype)
            merge_size = self.visual.spatial_merge_size
            sizes = (grid_thw.prod(-1) // merge_size // merge_size).tolist()
            return video_embeds.split(sizes)

        pixel_values_videos = video_input["pixel_values_videos"]
        if self.use_data_parallel:
            return run_dp_sharded_mrope_vision_model(
                self.visual, pixel_values_videos, grid_thw.tolist(), rope_type="rope_3d"
            )
        return self._get_image_features(pixel_values_videos, grid_thw)

    def _parse_and_validate_multimodal_inputs(self, **kwargs: object) -> dict:
        modalities: dict = {}
        image_input = self._parse_and_validate_image_input(**kwargs)
        if image_input is not None:
            modalities["image"] = image_input
        video_input = self._parse_and_validate_video_input(**kwargs)
        if video_input is not None:
            modalities["video"] = video_input
        return modalities

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings | None:
        mm_input_by_modality = self._parse_and_validate_multimodal_inputs(**kwargs)
        if not mm_input_by_modality:
            return None

        multimodal_embeddings: tuple[torch.Tensor, ...] = ()

        for modality in mm_input_by_modality:
            multimodal_input = mm_input_by_modality[modality]
            if modality == "image":
                image_embeddings = self._process_image_input(multimodal_input)
                multimodal_embeddings += tuple(image_embeddings)
            if modality == "video":
                video_embeddings = self._process_video_input(multimodal_input)
                multimodal_embeddings += tuple(video_embeddings)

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

        return self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="visual.projector",
            tower_model="visual.",
        )

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        return Qwen3VLForConditionalGeneration._get_mrope_input_positions(
            input_tokens=input_tokens,
            mm_features=mm_features,
            config=self.config,
        )
