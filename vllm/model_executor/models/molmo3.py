# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from collections.abc import Iterable, Mapping, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BatchFeature
from transformers.video_utils import VideoMetadata

from vllm import envs
from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.exceptions import VLLMValidationError
from vllm.inputs import MultiModalDataDict, MultiModalHashes
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.mm_input_norm import (
    IdentityInputNorm,
    build_mm_input_norm,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import BaseMultiModalProcessorCache
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItems,
    MultiModalKwargsOptionalItems,
)
from vllm.multimodal.parse import (
    ImageProcessorItems,
    ImageSize,
    MultiModalDataItems,
    MultiModalDataParser,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    ProcessorInputs,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.multimodal.processing.context import is_profiling_media
from vllm.multimodal.processing.processor import (
    MultiModalIsCached,
    MultiModalPromptUpdates,
)
from vllm.multimodal.video import (
    VIDEO_LOADER_REGISTRY,
    VideoBackend,
    VideoSourceMetadata,
    VideoTargetMetadata,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.molmo3 import Molmo3AdapterConfig, Molmo3Config
from vllm.transformers_utils.processors.molmo3 import Molmo3Processor, _sample_times
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.utils.torch_utils import async_tensor_h2d

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState
elif current_platform.uses_standalone_cpu_model_runner():
    from vllm.v1.worker.cpu.model_states.default import DefaultModelState
else:
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from .interfaces import (
    MultiModalEmbeddings,
    SupportsLoRA,
    SupportsMultiModal,
    SupportsPP,
    SupportsQuant,
)
from .molmo2 import (
    IMAGE_PROMPT,
    VIDEO_PROMPT,
    ImageProjectorMLP,
    Molmo2VisionTransformer,
    VitConfig,
    exif_transpose,
    get_candidate_tilings,
    get_patches_grid_size,
    select_tiling,
)
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import NewRequestData

# Unused pointing/segmentation grounding head weights in Molmo3 checkpoints.
_GROUNDING_WEIGHT_PREFIXES = (
    "model.x_norm.",
    "model.subpatch_hidden.",
    "model.subpatch_conv.",
    "model.mask_affinity.",
    "model.patch_k.",
    "model.patch_q.",
    "model.subpatch_loc_k.",
    "model.subpatch_q.",
    "model.loc_q.",
    "model.mask_q.",
    "model.build_subpatch_embeddings.",
    "model.build_location_embeddings.",
)


class Molmo3ImageInputs(TensorSchema):
    pixel_values: Annotated[torch.Tensor, TensorShape("nc", "np", "cps")]
    token_pooling: Annotated[torch.Tensor, TensorShape("npp", "pp")]
    patch_pos_ids: Annotated[torch.Tensor, TensorShape("nc", "np", 3)]
    image_grids: Annotated[torch.Tensor, TensorShape("ni", 4)]
    num_crops: Annotated[torch.Tensor, TensorShape("ni")]


class Molmo3VideoInputs(TensorSchema):
    pixel_values_videos: Annotated[torch.Tensor, TensorShape("nc", "np", "cps")]
    token_pooling: Annotated[torch.Tensor, TensorShape("npp", "pp")]
    patch_pos_ids: Annotated[torch.Tensor, TensorShape("nc", "np", 3)]
    num_pooled_patches: Annotated[torch.Tensor, TensorShape("nv")]
    num_crops: Annotated[torch.Tensor, TensorShape("nv")]


class Molmo3PoolingAttention(nn.Module):
    def __init__(
        self,
        input_dim: int,
        config: Molmo3AdapterConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        n_q, n_kv = config.num_attention_heads, config.num_key_value_heads
        hd = config.head_dim
        assert config.hidden_size == n_q * hd and n_q % tp == 0
        assert (n_kv % tp if n_kv >= tp else tp % n_kv) == 0
        self.tp_size, self.head_dim, self.scale = tp, hd, hd**-0.5
        self.num_heads, self.num_kv_heads = n_q // tp, max(1, n_kv // tp)
        self.kv_size = self.num_kv_heads * hd
        self.q_proj = ColumnParallelLinear(
            input_dim,
            n_q * hd,
            bias=config.attention_bias,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_proj",
        )
        self.merged_kv = MergedColumnParallelLinear(
            input_dim,
            [n_kv * hd] * 2,
            bias=config.attention_bias,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.merged_kv",
        )

    def forward(
        self,
        inputs_q: torch.Tensor,
        inputs_kv: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xq = self.q_proj(inputs_q)
        xk, xv = self.merged_kv(inputs_kv).split(self.kv_size, dim=-1)
        bsz, q_len, _ = xq.shape
        q = xq.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = xk.view(bsz, -1, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = xv.view(bsz, -1, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # SDPA needed: pooling cross-attends q_len=1 to kv_len=pool_size with mask.
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            scale=self.scale,
            enable_gqa=self.num_heads > self.num_kv_heads,
        )
        out = out.transpose(1, 2).reshape(bsz, q_len, -1)
        return (
            tensor_model_parallel_all_gather(out, dim=-1) if self.tp_size > 1 else out
        )


class Molmo3VisionBackbone(nn.Module, SupportsQuant):
    packed_modules_mapping = {
        "merged_qkv": ["wq", "wk", "wv"],
        "merged_kv": ["k_proj", "v_proj"],
        "merged_linear": ["gate_proj", "up_proj"],
    }

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            "wq": ("merged_qkv", "q"),
            "wk": ("merged_qkv", "k"),
            "wv": ("merged_qkv", "v"),
            "k_proj": ("merged_kv", 0),
            "v_proj": ("merged_kv", 1),
            "gate_proj": ("merged_linear", 0),
            "up_proj": ("merged_linear", 1),
        },
        orig_to_new_substr={
            "positional_embeddings.bias": "positional_embeddings",
            "subpatch_pos_embed.proj.": "subpatch_pos_embed.",
        },
    )

    def __init__(
        self,
        vit_config: VitConfig,
        adapter_config: Molmo3AdapterConfig,
        patch_pos_embed_size: int = 512,
        quant_config: QuantizationConfig | None = None,
        input_norm: nn.Module | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.adapter_config = adapter_config
        self.input_norm = input_norm if input_norm is not None else IdentityInputNorm()
        self.sinusoid_dim = patch_pos_embed_size
        self.vit_layers = [
            layer if layer >= 0 else layer + vit_config.num_hidden_layers
            for layer in adapter_config.vision_feature_layer
        ]
        vit_config.num_hidden_layers = min(
            vit_config.num_hidden_layers, max(self.vit_layers) + 1
        )
        self.image_vit = Molmo2VisionTransformer(
            vit_config, quant_config, prefix=f"{prefix}.image_vit"
        )
        pool_dim = vit_config.hidden_size * len(self.vit_layers)
        self.subpatch_pos_embed = ReplicatedLinear(
            patch_pos_embed_size * 3,
            pool_dim,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.subpatch_pos_embed",
        )
        self.positional_embeddings = nn.Parameter(
            torch.zeros(adapter_config.num_pooling_positions, pool_dim)
        )
        self.image_pooling_2d = Molmo3PoolingAttention(
            pool_dim,
            adapter_config,
            quant_config=quant_config,
            prefix=f"{prefix}.image_pooling_2d",
        )
        self.image_projector = ImageProjectorMLP(
            adapter_config.hidden_size,
            adapter_config.intermediate_size,
            adapter_config.text_hidden_size,
            adapter_config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.image_projector",
        )

    def forward(
        self,
        images: torch.Tensor,
        token_pooling: torch.Tensor,
        patch_pos_ids: torch.Tensor,
    ) -> torch.Tensor:
        ref = self.image_vit.patch_embedding.weight
        # Patches are channel-last RGB, so normalize per pixel.
        images = images.to(device=ref.device)
        images = self.input_norm(images.reshape(-1, 3), ref.dtype).view(images.shape)
        hidden_states = self.image_vit(images)
        feats = torch.cat([hidden_states[i] for i in self.vit_layers], dim=-1)
        if n_pre := self.image_vit.num_prefix_tokens:
            feats = feats[:, n_pre:]
        feats = feats.reshape(-1, feats.shape[-1])

        pos = patch_pos_ids.to(device=ref.device).reshape(-1, 3).clamp_min(0).float()
        half = torch.arange(
            0, self.sinusoid_dim, 2, device=ref.device, dtype=torch.float32
        )
        angles = pos[..., None] * torch.exp(
            half * (-math.log(10000.0) / self.sinusoid_dim)
        )
        sin_emb = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-3)
        feats = feats + self.subpatch_pos_embed(sin_emb.to(feats.dtype))[0]

        pool_size = token_pooling.shape[-1]
        tp = token_pooling.to(device=ref.device)
        valid = tp >= 0
        to_pool = feats.index_select(0, tp.clamp_min(0).reshape(-1)).reshape(
            -1, pool_size, feats.shape[-1]
        )
        # Bias added after masking so it enters the mean of padded slots.
        to_pool = to_pool * valid.unsqueeze(-1).to(
            to_pool.dtype
        ) + self.positional_embeddings[None, :pool_size].to(to_pool.dtype)
        denom = valid.sum(-1, dtype=torch.float32).clamp_min(1)
        query = to_pool.sum(-2, keepdim=True) / denom[:, None, None].to(to_pool.dtype)
        pooled = self.image_pooling_2d(
            query,
            to_pool,
            attn_mask=valid[:, None, None, :]
            if self.adapter_config.pooling_attention_mask
            else None,
        )
        projected = self.image_projector(pooled).reshape(
            -1, self.adapter_config.text_hidden_size
        )
        return projected[valid.any(-1)]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )


@VIDEO_LOADER_REGISTRY.register("molmo3", video_processor="Molmo3VideoProcessor")
class Molmo3VideoBackend(VideoBackend):
    _sampling_suffix = "_molmo3"

    @classmethod
    def compute_frames_index_to_sample(
        cls,
        source: VideoSourceMetadata,
        target: VideoTargetMetadata,
        **kwargs: Any,
    ) -> list[int]:
        if source.total_frames_num <= 0:
            return []
        fps = source.original_fps
        max_frames = target.num_frames if target.num_frames > 0 else 128
        max_fps = kwargs.get("max_fps") or (target.fps if target.fps > 0 else 2.0)
        duration = source.duration or source.total_frames_num / fps
        times = _sample_times(duration, max_frames, max_fps)
        return np.minimum(
            np.round(times * fps).astype(int), source.total_frames_num - 1
        ).tolist()


def _build_image_tokens(grid: Sequence[int], hf_config: Molmo3Config) -> list[int]:
    low_h, low_w, high_h, high_w = grid
    return (
        [hf_config.low_res_image_start_token_id]
        + [hf_config.image_low_res_id] * (low_h * low_w)
        + [hf_config.image_end_token_id, hf_config.image_start_token_id]
        + ([hf_config.image_patch_id] * high_w + [hf_config.image_col_id]) * high_h
        + [hf_config.image_end_token_id]
    )


class Molmo3ProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> Molmo3Config:
        return self.ctx.get_hf_config(Molmo3Config)

    def get_hf_processor(self, **kwargs: object) -> Molmo3Processor:
        return self.ctx.get_hf_processor(Molmo3Processor, **kwargs)

    def get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(
            video_needs_metadata=True,
            expected_hidden_size=self._get_expected_hidden_size(),
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None, "video": 1}

    def get_image_size_with_most_features(self) -> ImageSize:
        ip = self.get_hf_processor().image_processor
        margin = ip.patch_size * sum(ip.overlap_margins)
        win = ip.size["height"] - margin

        def n_toks(s: ImageSize) -> int:
            lh, lw, hh, hw = ip.get_image_grid_and_crops(s.height, s.width)[0]
            return 4 + lh * lw + hh * (hw + 1)

        return max(
            (
                ImageSize(wr * win + margin, hr * win + margin)
                for hr, wr in get_candidate_tilings(ip.max_crops)
            ),
            key=n_toks,
        )

    def get_num_frames_with_most_features(self, seq_len: int, num_videos: int) -> int:
        vp = self.get_hf_processor().video_processor
        nr, nc = get_patches_grid_size(
            image_h=vp.size["height"],
            image_w=vp.size["width"],
            patch_size=vp.patch_size,
            pool_h=vp.pooling_size[0],
            pool_w=vp.pooling_size[1],
        )
        # Upper bound of 6 tokens for per-frame timestamp text (e.g. `12345.6 `).
        max_total = max(seq_len // (2 + nr * nc + 6), 1)
        return max(min(max_total // max(num_videos, 1), vp.num_frames), 1)


class Molmo3DummyInputsBuilder(BaseDummyInputsBuilder[Molmo3ProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        n_img = mm_counts.get("image", 0)
        imgs = (
            IMAGE_PROMPT
            if n_img == 1
            else "".join(f"Image {i + 1}{IMAGE_PROMPT}" for i in range(n_img))
        )
        return imgs + VIDEO_PROMPT * mm_counts.get("video", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        n_img, n_vid = mm_counts.get("image", 0), mm_counts.get("video", 0)
        imgs, vids = [], []
        if n_img > 0:
            sz = self.info.get_image_size_with_most_features()
            imgs = self._get_dummy_images(
                width=sz.width,
                height=sz.height,
                num_images=n_img,
                overrides=mm_options.get("image"),
            )
        if n_vid > 0:
            vsz = self.info.get_hf_processor().video_processor.size
            w, h = vsz["width"], vsz["height"]
            nf = self.info.get_num_frames_with_most_features(seq_len, n_vid)
            if (ov := mm_options.get("video")) and ov.num_frames:
                if ov.num_frames > nf or ov.num_frames < 2:
                    logger.warning(
                        "video.num_frames override (%d) out of range [2, %d], clamping",
                        ov.num_frames,
                        nf,
                    )
                nf = max(min(nf, ov.num_frames), 2)
            vids = [
                (
                    v.copy(),
                    {
                        "fps": 2.0,
                        "duration": v.shape[0] / 2.0,
                        "total_num_frames": v.shape[0],
                        "frames_indices": list(range(v.shape[0])),
                        "video_backend": "opencv",
                        "do_sample_frames": False,
                        "height": h,
                        "width": w,
                    },
                )
                for v in self._get_dummy_videos(
                    width=w, height=h, num_frames=nf, num_videos=n_vid
                )
            ]
        return {"image": imgs, "video": vids}


class Molmo3MultiModalProcessor(BaseMultiModalProcessor[Molmo3ProcessingInfo]):
    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def _get_mm_hashes(self, inputs: ProcessorInputs) -> MultiModalHashes:
        # Key images after the first by index so multi-image `t` offsets stay distinct.
        mm_hashes = super()._get_mm_hashes(inputs)
        if (images := mm_hashes.get("image")) and len(images) > 1:
            return {
                **mm_hashes,
                "image": [h if i == 0 else f"{h}@{i}" for i, h in enumerate(images)],
            }
        return mm_hashes

    def _merge_mm_kwargs(
        self,
        cache: BaseMultiModalProcessorCache,
        mm_hashes: MultiModalHashes,
        mm_is_cached: MultiModalIsCached,
        mm_missing_kwargs: MultiModalKwargsItems,
        mm_missing_prompt_updates: MultiModalPromptUpdates,
    ) -> tuple[MultiModalKwargsOptionalItems, MultiModalPromptUpdates]:
        if "image" in mm_is_cached and "image" in mm_missing_kwargs:
            missing_idxs = [i for i, hit in enumerate(mm_is_cached["image"]) if not hit]
            for local_i, (item, orig_i) in enumerate(
                zip(mm_missing_kwargs["image"], missing_idxs)
            ):
                if delta_t := 2 * (orig_i - local_i):
                    pos = item["image_patch_pos_ids"].data
                    assert isinstance(pos, torch.Tensor)
                    pos[:, :, 0] += delta_t
        return super()._merge_mm_kwargs(
            cache, mm_hashes, mm_is_cached, mm_missing_kwargs, mm_missing_prompt_updates
        )

    def _check_image_preprocessing_budget(
        self,
        images: Sequence[Any],
        hf_processor: Molmo3Processor,
        hf_kwargs: Mapping[str, object],
    ) -> None:
        limit = envs.VLLM_MAX_MEDIA_PREPROCESSING_BYTES
        if limit <= 0 or is_profiling_media():
            return
        ip = hf_processor.image_processor
        resolved = self.info.ctx.get_merged_mm_kwargs(hf_kwargs)
        img_kw = resolved.get("images_kwargs", {})
        if not isinstance(img_kw, Mapping):
            raise ValueError("images_kwargs must be a mapping.")

        def opt(k: str) -> Any:
            return img_kw.get(k) or resolved.get(k) or getattr(ip, k)

        crop_h, crop_w = opt("size")["height"], opt("size")["width"]
        margin = opt("patch_size") * sum(opt("overlap_margins"))
        win, max_crops, items = (
            crop_h - margin,
            opt("max_crops"),
            ImageProcessorItems(images),
        )
        out_px = (
            sum(
                1
                + math.prod(
                    select_tiling(
                        height=h - margin,
                        width=w - margin,
                        patch_size=win,
                        max_num_patches=max_crops,
                    )
                )
                for w, h in (items.get_image_size(i) for i in range(len(images)))
            )
            * crop_h
            * crop_w
        )
        if 2 * out_px * 3 * max(4, torch.get_default_dtype().itemsize) > limit:
            raise VLLMValidationError(
                "Image preprocessing exceeds "
                f"VLLM_MAX_MEDIA_PREPROCESSING_BYTES={limit}.",
                parameter="image",
            )

    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        hf_data, hf_kwargs, passthrough = self._get_hf_mm_inputs(mm_items, hf_kwargs)
        if not hf_data:
            return self._finalize_hf_mm_data(hf_data, hf_kwargs, passthrough)

        hf_data.pop("text", None)
        hf_processor = self.info.get_hf_processor(**hf_kwargs)
        out: dict[str, Any] = {}

        if images := hf_data.pop("images", None):
            assert isinstance(images, Sequence)
            self._check_image_preprocessing_budget(images, hf_processor, hf_kwargs)
            images = exif_transpose(images)
            assert isinstance(images, Sequence)
            io = self.info.ctx.call_hf_processor(
                hf_processor,
                dict(text=IMAGE_PROMPT * len(images), images=list(images)),
                hf_kwargs,
            )
            out.update(
                pixel_values=io["pixel_values"],
                image_token_pooling=io["image_token_pooling"].long(),
                image_patch_pos_ids=io["image_position_ids"].long(),
                image_num_crops=io["image_num_crops"].long(),
                image_grids=io["image_grids"].long(),
            )

        if videos := hf_data.pop("videos", None):
            assert isinstance(videos, Sequence)
            v_rows, ts_list = [], []
            for video_array, metadata in videos:
                vkw = self.info.ctx.get_merged_mm_kwargs(hf_kwargs)
                vkw.setdefault(
                    "do_sample_frames", metadata.get("do_sample_frames", False)
                )
                vkw["return_metadata"] = True
                if isinstance(vk := vkw.get("videos_kwargs"), Mapping):
                    vkw["videos_kwargs"] = {**vk, "return_metadata": True}
                vmeta = VideoMetadata(
                    **{k: v for k, v in metadata.items() if k != "do_sample_frames"}
                )
                vo = self.info.ctx.call_hf_processor(
                    hf_processor,
                    dict(videos=[video_array], video_metadata=[vmeta]),
                    vkw,
                )
                pooling = vo["image_token_pooling"].long()
                n_crops = vo["image_num_crops"].long()
                om = vo["video_metadata"][0]
                ts = (
                    [idx / om.fps for idx in om.frames_indices]
                    if om.frames_indices is not None and om.fps
                    else [float(i) for i in range(int(n_crops[0]))]
                )
                ts_list.append(torch.tensor(ts, dtype=torch.float32))
                v_rows.append(
                    (
                        vo["pixel_values"],
                        pooling,
                        vo["image_position_ids"].long(),
                        n_crops,
                        torch.tensor([len(pooling)]),
                    )
                )
            v_keys = (
                "pixel_values_videos",
                "video_token_pooling",
                "video_patch_pos_ids",
                "video_num_crops",
                "video_num_pooled_patches",
            )
            out.update(
                {k: torch.cat(vs) for k, vs in zip(v_keys, zip(*v_rows))},
                video_timestamps=ts_list,
            )

        return self._finalize_hf_mm_data(
            hf_data, hf_kwargs, passthrough, BatchFeature(out)
        )

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        img_crops = hf_inputs.get("image_num_crops", torch.empty(0))
        img_grids = hf_inputs.get("image_grids", torch.empty((0, 4), dtype=torch.long))
        img_pooled = img_grids[:, :2].prod(1) + img_grids[:, 2:].prod(1)
        vid_crops = hf_inputs.get("video_num_crops", torch.empty(0))
        vid_pooled = hf_inputs.get("video_num_pooled_patches", torch.empty(0))
        flat = MultiModalFieldConfig.flat_from_sizes
        batched = MultiModalFieldConfig.batched
        return dict(
            pixel_values=flat("image", img_crops),
            image_token_pooling=flat("image", img_pooled),
            image_patch_pos_ids=flat("image", img_crops),
            image_num_crops=batched("image", keep_on_cpu=True),
            image_grids=batched("image", keep_on_cpu=True),
            pixel_values_videos=flat("video", vid_crops),
            video_token_pooling=flat("video", vid_pooled),
            video_patch_pos_ids=flat("video", vid_crops),
            video_num_crops=batched("video", keep_on_cpu=True),
            video_num_pooled_patches=batched("video", keep_on_cpu=True),
            video_timestamps=batched("video", keep_on_cpu=True),
        )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        cfg = self.info.get_hf_config()
        # Transformers lets each run of these tokens attend to itself bidirectionally.
        emb_ids = cfg.vision_token_ids
        tok = self.info.get_tokenizer()
        vocab = tok.get_vocab()

        def replace_image(idx: int) -> PromptUpdateDetails:
            grid = out_mm_kwargs["image"][idx]["image_grids"].data
            assert isinstance(grid, torch.Tensor)
            return PromptUpdateDetails.select_token_ids(
                _build_image_tokens(grid.tolist(), cfg), emb_ids
            )

        def replace_video(idx: int) -> PromptUpdateDetails:
            item = out_mm_kwargs["video"][idx]
            ts = item["video_timestamps"].data
            n_pooled = item["video_num_pooled_patches"].data
            assert isinstance(ts, torch.Tensor) and isinstance(n_pooled, torch.Tensor)
            frame_ids = [cfg.image_patch_id] * (int(n_pooled) // len(ts))
            token_ids = [cfg.frame_start_token_id]
            for i, t in enumerate(ts.tolist()):
                token_ids += (
                    tok.encode(f"{' ' * bool(i)}{t:.1f} ", add_special_tokens=False)
                    + frame_ids
                )
            token_ids.append(cfg.frame_end_token_id)
            return PromptUpdateDetails.select_token_ids(token_ids, emb_ids)

        return [
            PromptReplacement("image", [vocab[IMAGE_PROMPT]], replace_image),
            PromptReplacement("video", [vocab[VIDEO_PROMPT]], replace_video),
        ]


def _merge_wte_embeddings(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    # Concatenate Molmo3's base and added token embeddings into wte.weight.
    base = new = None
    for name, weight in weights:
        if name == "model.transformer.wte.embedding":
            base = weight
        elif name == "model.transformer.wte.new_embedding":
            new = weight
        else:
            yield name, weight
    if base is not None or new is not None:
        if base is None or new is None:
            raise ValueError("Missing 'wte.embedding' or 'wte.new_embedding'.")
        yield "model.transformer.wte.weight", torch.cat([base, new], 0)


def _split_ff_proj(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    # Split Molmo3's [up, gate] ff_proj for Qwen3's [gate, up] gate_up_proj.
    for name, weight in weights:
        if ".ff_proj." in name:
            up, gate = weight.chunk(2, dim=0)
            yield name.replace(".ff_proj.", ".ff_up."), up
            yield name.replace(".ff_proj.", ".ff_gate."), gate
        else:
            yield name, weight


class Molmo3ModelState(DefaultModelState):
    """Per-request bidirectional spans covering Molmo3's vision layout tokens."""

    @cached_property
    def _vision_token_ids(self) -> frozenset[int]:
        return frozenset(self.model_config.hf_config.vision_token_ids)

    def get_mm_prefix_ranges(
        self, new_req_data: "NewRequestData"
    ) -> list[tuple[int, int]]:
        if not new_req_data.mm_features:
            return []
        prompt_ids = new_req_data.prompt_token_ids
        sliding_window = (
            None
            if self.mm_prefix_clamp_sliding_window
            else self.model_config.get_sliding_window()
        )
        ranges: list[tuple[int, int]] = []
        for mm_feature in new_req_data.mm_features:
            pos = mm_feature.mm_position
            if mm_feature.modality == "image":
                spans = [(pos.offset, pos.offset + pos.length - 1)]
            elif mm_feature.modality == "video":
                if prompt_ids is None:
                    spans = pos.extract_embeds_range()
                else:
                    spans = []
                    run_start: int | None = None
                    end_offset = pos.offset + pos.length
                    for idx in range(pos.offset, end_offset):
                        if prompt_ids[idx] in self._vision_token_ids:
                            if run_start is None:
                                run_start = idx
                        elif run_start is not None:
                            spans.append((run_start, idx - 1))
                            run_start = None
                    if run_start is not None:
                        spans.append((run_start, end_offset - 1))
            else:
                continue
            for start, end in spans:
                if start >= end:
                    continue
                if sliding_window is not None and (end - start + 1) > sliding_window:
                    continue
                ranges.append((start, end))
        return ranges


@MULTIMODAL_REGISTRY.register_processor(
    Molmo3MultiModalProcessor,
    info=Molmo3ProcessingInfo,
    dummy_inputs=Molmo3DummyInputsBuilder,
)
class Molmo3ForConditionalGeneration(
    nn.Module, SupportsMultiModal, SupportsPP, SupportsLoRA, SupportsQuant
):
    supports_mm_device_do_normalize = True

    hf_to_vllm_mapper = WeightsMapper(
        weights_transforms=[_merge_wte_embeddings, _split_ff_proj],
        orig_to_new_prefix={
            "model.vit.": "vision_backbone.image_vit.",
            "model.connector.": "vision_backbone.",
            "model.subpatch_pos_embed.": "vision_backbone.subpatch_pos_embed.",
            "model.transformer.blocks.": "language_model.model.layers.",
            "model.transformer.ln_f.": "language_model.model.norm.",
            "model.transformer.wte.": "language_model.model.embed_tokens.",
            "lm_head.": "language_model.lm_head.",
            **dict.fromkeys(_GROUNDING_WEIGHT_PREFIXES, None),
        },
        orig_to_new_substr={
            "image_pooling_2d.wq": "image_pooling_2d.q_proj",
            "image_pooling_2d.wk": "image_pooling_2d.k_proj",
            "image_pooling_2d.wv": "image_pooling_2d.v_proj",
            "image_projector.w1": "image_projector.gate_proj",
            "image_projector.w3": "image_projector.up_proj",
            "image_projector.w2": "image_projector.down_proj",
            ".att_proj.": ".self_attn.qkv_proj.",
            ".attn_out.": ".self_attn.o_proj.",
            ".q_norm.": ".self_attn.q_norm.",
            ".k_norm.": ".self_attn.k_norm.",
            ".ff_up.": ".mlp.up_proj.",
            ".ff_gate.": ".mlp.gate_proj.",
            ".ff_out.": ".mlp.down_proj.",
            ".attn_norm.": ".input_layernorm.",
            ".ff_norm.": ".post_attention_layernorm.",
        },
    )

    packed_modules_mapping = {
        "qkv_proj": ["qkv_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        **Molmo3VisionBackbone.packed_modules_mapping,
    }

    @staticmethod
    def get_model_state_cls() -> type[Molmo3ModelState]:
        return Molmo3ModelState

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return IMAGE_PROMPT
        if modality.startswith("video"):
            return VIDEO_PROMPT
        raise ValueError("Only image or video modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Molmo3Config = vllm_config.model_config.hf_config
        self.config = config
        self.multimodal_config = vllm_config.model_config.multimodal_config

        vc = config.vision_config
        vit_config = VitConfig(
            hidden_size=vc.hidden_size,
            intermediate_size=vc.intermediate_size,
            num_hidden_layers=vc.num_hidden_layers,
            num_attention_heads=vc.num_attention_heads,
            num_key_value_heads=vc.num_key_value_heads,
            head_dim=vc.head_dim,
            hidden_act=vc.hidden_act,
            layer_norm_eps=vc.layer_norm_eps,
            image_default_input_size=(vc.image_size[0], vc.image_size[1]),
            image_patch_size=vc.patch_size,
            image_num_pos=vc.num_position_embeddings,
        )
        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.vision_backbone = Molmo3VisionBackbone(
                vit_config,
                config.adapter_config,
                config.patch_position_embedding_size,
                quant_config=vllm_config.quant_config,
                input_norm=build_mm_input_norm(vllm_config.model_config),
                prefix=maybe_prefix(prefix, "vision_backbone"),
            )
        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["Qwen3ForCausalLM"],
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

        # `--mm-encoder-only` leaves the language model unloaded, but
        # `embed_multimodal` embeds the vision layout tokens.
        self.marker_embed_tokens = None
        if vllm_config.model_config.get_multimodal_config().mm_encoder_only:
            self.marker_embed_tokens = VocabParallelEmbedding(
                config.text_config.vocab_size,
                config.text_config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "language_model.model.embed_tokens"),
            )
            mapper = self.hf_to_vllm_mapper
            assert mapper is not None
            self.hf_to_vllm_mapper = mapper | WeightsMapper(
                orig_to_new_prefix={"model.transformer.wte.": "marker_embed_tokens."}
            )

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings | None:
        embeds: list[torch.Tensor] = []
        for key in kwargs:
            if key == "pixel_values" and (pv := kwargs.get(key)) is not None:
                inp: Any = Molmo3ImageInputs(
                    pixel_values=pv,
                    token_pooling=kwargs.get("image_token_pooling"),
                    patch_pos_ids=kwargs.get("image_patch_pos_ids"),
                    image_grids=kwargs.get("image_grids"),
                    num_crops=kwargs.get("image_num_crops"),
                )
                g = inp["image_grids"]
                n_pooled, pv_t = (
                    g[:, :2].prod(1) + g[:, 2:].prod(1),
                    inp["pixel_values"],
                )
                item_tokens = [_build_image_tokens(x, self.config) for x in g.tolist()]
            elif key == "pixel_values_videos" and (pv := kwargs.get(key)) is not None:
                inp = Molmo3VideoInputs(
                    pixel_values_videos=pv,
                    token_pooling=kwargs.get("video_token_pooling"),
                    patch_pos_ids=kwargs.get("video_patch_pos_ids"),
                    num_pooled_patches=kwargs.get("video_num_pooled_patches"),
                    num_crops=kwargs.get("video_num_crops"),
                )
                n_pooled, pv_t = inp["num_pooled_patches"], inp["pixel_values_videos"]
                # Timestamps between frames are text, not vision tokens.
                item_tokens = [
                    [self.config.frame_start_token_id]
                    + [self.config.image_patch_id] * n
                    + [self.config.frame_end_token_id]
                    for n in n_pooled.tolist()
                ]
            else:
                continue
            n_patches = inp["num_crops"] * pv_t.shape[1]
            offsets = (n_patches.cumsum(0) - n_patches).repeat_interleave(n_pooled)
            tp = inp["token_pooling"]
            tp = torch.where(tp >= 0, tp + offsets[:, None].to(tp.device), tp)
            feats = self.vision_backbone(pv_t, tp, inp["patch_pos_ids"])
            for item_feats, token_ids in zip(
                feats.split(n_pooled.tolist(), dim=0), item_tokens
            ):
                embeds.append(self._embed_vision_tokens(token_ids, item_feats))
        return tuple(embeds) if embeds else None

    def _embed_vision_tokens(
        self, token_ids: list[int], features: torch.Tensor
    ) -> torch.Tensor:
        """Embed an item's vision tokens, replacing its patch tokens with features."""
        feature_ids = (self.config.image_patch_id, self.config.image_low_res_id)
        feature_pos = [i for i, t in enumerate(token_ids) if t in feature_ids]
        device = features.device
        embed_tokens = (
            self.marker_embed_tokens
            if self.marker_embed_tokens is not None
            else self.language_model.embed_input_ids
        )
        embeds = embed_tokens(async_tensor_h2d(token_ids, device, torch.long))
        return embeds.index_copy_(
            0,
            async_tensor_h2d(feature_pos, device, torch.long),
            features.to(embeds.dtype),
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        input_ids = torch.where(
            input_ids == self.config.image_low_res_id,
            self.config.image_patch_id,
            input_ids,
        )
        return super().embed_input_ids(
            input_ids,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.LongTensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds=inputs_embeds
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="vision_backbone.image_projector",
            tower_model="vision_backbone",
        )
