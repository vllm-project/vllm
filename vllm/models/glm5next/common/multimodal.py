# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash vision tower and encoder profiling inputs."""

import math
from collections.abc import Mapping
from functools import partial
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange

from vllm import _custom_ops as ops
from vllm import envs
from vllm.config import SchedulerConfig
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    parallel_state,
)
from vllm.distributed import utils as dist_utils
from vllm.inputs import MultiModalInput, mm_input
from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp
from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.model_executor.layers.conv import Conv2dLayer, Conv3dLayer
from vllm.model_executor.layers.fusion.mm_input_norm import IdentityInputNorm
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.glm4_1v import (
    Glm4vProcessingInfo,
)
from vllm.model_executor.models.qwen2_vl import _create_qwen2vl_field_factory
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
)
from vllm.model_executor.models.vision import (
    get_vit_attn_backend,
    is_vit_use_data_parallel,
)
from vllm.multimodal.cache import BaseMultiModalProcessorCache
from vllm.multimodal.inputs import MultiModalKwargsItems, PlaceholderRange
from vllm.multimodal.parse import ImageSize
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    ProcessorInputs,
    TimingContext,
)
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .modelopt_dequant import BF16TargetDequantizer


class Glm5NextVisionPatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 1,
        in_channels: int = 3,
        hidden_size: int = 1536,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.hidden_size = hidden_size

        kernel_size = (temporal_patch_size, patch_size, patch_size)
        self.proj = Conv3dLayer(
            in_channels,
            hidden_size,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L, C = x.shape
        x = x.view(L, -1, self.temporal_patch_size, self.patch_size, self.patch_size)
        x = self.proj(x).view(L, self.hidden_size)
        return x


class Glm5NextVisionMLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        swiglu_limit: float | None,
        bias: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        use_data_parallel = is_vit_use_data_parallel()
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=in_features,
            output_sizes=[hidden_features] * 2,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
            disable_tp=use_data_parallel,
        )
        self.down_proj = RowParallelLinear(
            hidden_features,
            in_features,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
            disable_tp=use_data_parallel,
        )
        self.act_fn = (
            SiluAndMul()
            if swiglu_limit is None
            else SiluAndMulWithClamp(swiglu_limit=swiglu_limit)
        )

    def forward(self, x: torch.Tensor):
        x, _ = self.gate_up_proj(x)
        x = self.act_fn(x)
        x, _ = self.down_proj(x)
        return x


class Glm5NextVisionAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        projection_size: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        use_data_parallel = is_vit_use_data_parallel()
        self.tp_size = (
            1 if use_data_parallel else get_tensor_model_parallel_world_size()
        )
        self.tp_rank = (
            0 if use_data_parallel else parallel_state.get_tensor_model_parallel_rank()
        )
        self.hidden_size_per_attention_head = dist_utils.divide(
            projection_size, num_heads
        )
        self.num_attention_heads_per_partition = dist_utils.divide(
            num_heads, self.tp_size
        )

        self.head_dim = embed_dim // num_heads

        # q/k norm eps hard-coded 1e-5 — distinct from block/post norm eps.
        self.q_norm = RMSNorm(self.head_dim, eps=1e-5, enforce_enable=True)
        self.k_norm = RMSNorm(self.head_dim, eps=1e-5, enforce_enable=True)

        self.qkv = QKVParallelLinear(
            hidden_size=embed_dim,
            head_size=self.hidden_size_per_attention_head,
            total_num_heads=num_heads,
            total_num_kv_heads=num_heads,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj" if quant_config else f"{prefix}.qkv",
            disable_tp=use_data_parallel,
        )
        self.proj = RowParallelLinear(
            input_size=projection_size,
            output_size=embed_dim,
            quant_config=quant_config,
            prefix=f"{prefix}.proj",
            bias=True,
            disable_tp=use_data_parallel,
        )

        self.attn = MMEncoderAttention(
            num_heads=self.num_attention_heads_per_partition,
            head_size=self.hidden_size_per_attention_head,
            scale=self.hidden_size_per_attention_head**-0.5,
            prefix=f"{prefix}.attn",
        )

    def split_qkv(self, qkv: torch.Tensor) -> tuple[torch.Tensor, ...]:
        seq_len, bs, _ = qkv.shape
        q, k, v = qkv.chunk(3, dim=2)
        new_shape = (
            seq_len,
            bs,
            self.num_attention_heads_per_partition,
            self.hidden_size_per_attention_head,
        )
        q, k, v = (x.view(*new_shape) for x in (q, k, v))
        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb_cos_sin: torch.Tensor,
        rotary_positions: torch.Tensor,
        max_seqlen: torch.Tensor | None = None,
        sequence_lengths: torch.Tensor | None = None,  # Only used for FlashInfer
    ) -> torch.Tensor:
        x, _ = self.qkv(x)
        num_heads = self.num_attention_heads_per_partition
        # q/k RMSNorm and RoPE in place in qkv, in fp32 with one rounding.
        ops.fused_qk_norm_rope(
            x.view(-1, x.shape[-1]),
            num_heads,
            num_heads,
            num_heads,
            self.head_dim,
            self.q_norm.variance_epsilon,
            self.q_norm.weight,
            self.k_norm.weight,
            rotary_pos_emb_cos_sin,
            is_neox=True,
            position_ids=rotary_positions,
        )
        q, k, v = (rearrange(t, "s b ... -> b s ...") for t in self.split_qkv(x))
        if self.attn.attn_backend == AttentionBackendEnum.FLASHINFER:
            # FlashInfer's cu_seqlens expect contiguous q/k and v as a view into qkv.
            q, k = q.contiguous(), k.contiguous()

        context_layer = self.attn(
            query=q,
            key=k,
            value=v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        context_layer = rearrange(context_layer, "b s h d -> s b (h d)").contiguous()

        output, _ = self.proj(context_layer)
        return output


class Glm5NextVisionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_hidden_dim: int,
        swiglu_limit: float | None,
        norm_layer: partial[nn.Module] | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.attn = Glm5NextVisionAttention(
            embed_dim=dim,
            num_heads=num_heads,
            projection_size=dim,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
        self.mlp = Glm5NextVisionMLP(
            dim,
            mlp_hidden_dim,
            swiglu_limit=swiglu_limit,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb_cos_sin: torch.Tensor,
        rotary_positions: torch.Tensor,
        max_seqlen: int | None = None,
        sequence_lengths: torch.Tensor | None = None,  # Only used for FlashInfer
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = x
            x = self.norm1(x)
        else:
            x, residual = self.norm1(x, residual)
        x = self.attn(
            x,
            cu_seqlens=cu_seqlens,
            rotary_pos_emb_cos_sin=rotary_pos_emb_cos_sin,
            rotary_positions=rotary_positions,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        x, residual = self.norm2(x, residual)
        return self.mlp(x), residual


class Glm5NextPatchMerger(nn.Module):
    def __init__(
        self,
        d_model: int,
        context_dim: int,
        swiglu_limit: float | None,
        quant_config: QuantizationConfig | None = None,
        bias: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        use_data_parallel = is_vit_use_data_parallel()
        self.hidden_size = d_model
        self.proj = ColumnParallelLinear(
            self.hidden_size,
            self.hidden_size,
            bias=bias,
            gather_output=True,
            quant_config=quant_config,
            prefix=f"{prefix}.proj",
            disable_tp=use_data_parallel,
        )
        self.post_projection_norm = nn.LayerNorm(self.hidden_size)
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=self.hidden_size,
            output_sizes=[context_dim] * 2,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
            disable_tp=use_data_parallel,
        )
        self.down_proj = RowParallelLinear(
            context_dim,
            self.hidden_size,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
            disable_tp=use_data_parallel,
        )
        self.act_fn = (
            SiluAndMul()
            if swiglu_limit is None
            else SiluAndMulWithClamp(swiglu_limit=swiglu_limit)
        )
        self.extra_activation_func = nn.GELU()

    def forward(self, x: torch.Tensor):
        x, _ = self.proj(x)
        x = self.extra_activation_func(self.post_projection_norm(x))
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class Glm5NextVisionTransformer(nn.Module):
    # Stacked-weight remap for the GLM-OCR/GLM-4V vision checkpoint layout.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".attn.q.": (".attn.qkv.", "q"),
            ".attn.k.": (".attn.qkv.", "k"),
            ".attn.v.": (".attn.qkv.", "v"),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        }
    )

    def __init__(
        self,
        text_config,  # noqa: ANN001
        vision_config,
        norm_eps: float = 1e-6,
        quant_config: QuantizationConfig | None = None,
        input_norm: nn.Module | None = None,
        prefix: str = "",
        dequantize_quantized_weights: bool = False,
        *,
        use_swiglu_clamp: bool = True,
    ) -> None:
        super().__init__()
        # The tower is built in BF16; a ModelOpt mixed-precision checkpoint
        # quantizes it (MXFP8 attention, W4A16_NVFP4 MLP and merger), so those
        # weights are dequantized to BF16 on load.
        self.modelopt_dequantizer = (
            BF16TargetDequantizer() if dequantize_quantized_weights else None
        )
        use_data_parallel = is_vit_use_data_parallel()
        self.tp_size = (
            1 if use_data_parallel else get_tensor_model_parallel_world_size()
        )

        patch_size = vision_config.patch_size
        temporal_patch_size = vision_config.temporal_patch_size
        in_channels = vision_config.in_channels
        depth = vision_config.depth
        self.hidden_size = vision_config.hidden_size
        self.num_heads = vision_config.num_heads

        self.patch_size = vision_config.patch_size
        self.spatial_merge_size = vision_config.spatial_merge_size
        self.out_hidden_size = vision_config.out_hidden_size

        swiglu_limit = None
        if use_swiglu_clamp:
            swiglu_limit = vision_config.swiglu_limit
            if swiglu_limit is None:
                swiglu_limit = text_config.swiglu_limit
            assert swiglu_limit is not None, (
                "GLM-5.3-Flash vision requires swiglu_limit "
                "(vision_config or text_config)"
            )

        # Single construction pass — no abs-pos embeddings / post-conv norm (OCR delta).
        self.patch_embed = Glm5NextVisionPatchEmbed(
            patch_size=patch_size,
            temporal_patch_size=temporal_patch_size,
            in_channels=in_channels,
            hidden_size=self.hidden_size,
        )
        self.input_norm = input_norm if input_norm is not None else IdentityInputNorm()

        norm_layer = partial(RMSNorm, eps=norm_eps, enforce_enable=True)
        head_dim = self.hidden_size // self.num_heads
        self.rotary_pos_emb = get_rope(
            head_size=head_dim,
            max_position=text_config.max_position_embeddings,
            is_neox_style=True,
            rope_parameters={"partial_rotary_factor": 0.5},
        )
        self.blocks = nn.ModuleList(
            [
                Glm5NextVisionBlock(
                    dim=self.hidden_size,
                    num_heads=self.num_heads,
                    mlp_hidden_dim=vision_config.intermediate_size,
                    swiglu_limit=swiglu_limit,
                    norm_layer=norm_layer,
                    quant_config=quant_config,
                    prefix=f"{prefix}.blocks.{layer_idx}",
                )
                for layer_idx in range(depth)
            ]
        )
        # GLM-5.3-Flash merger bottleneck width.
        self.merger = Glm5NextPatchMerger(
            d_model=vision_config.out_hidden_size,
            context_dim=vision_config.projection_intermediate_size,
            swiglu_limit=swiglu_limit,
            quant_config=quant_config,
            bias=False,
            prefix=f"{prefix}.merger",
        )

        self.downsample = Conv2dLayer(
            in_channels=vision_config.hidden_size,
            out_channels=vision_config.out_hidden_size,
            kernel_size=vision_config.spatial_merge_size,
            stride=vision_config.spatial_merge_size,
        )
        self.post_layernorm = RMSNorm(
            vision_config.hidden_size,
            eps=vision_config.rms_norm_eps,
            enforce_enable=True,
        )

        self.attn_backend = get_vit_attn_backend(
            head_size=head_dim,
            dtype=torch.get_default_dtype(),
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_embed.proj.weight.device

    def rot_pos_emb(
        self, grid_thw: list[list[int]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos_ids = []
        for t, h, w in grid_thw:
            hpos_ids = torch.arange(h).unsqueeze(1).expand(-1, w)
            wpos_ids = torch.arange(w).unsqueeze(0).expand(h, -1)
            hpos_ids = (
                hpos_ids.reshape(
                    h // self.spatial_merge_size,
                    self.spatial_merge_size,
                    w // self.spatial_merge_size,
                    self.spatial_merge_size,
                )
                .permute(0, 2, 1, 3)
                .flatten()
            )
            wpos_ids = (
                wpos_ids.reshape(
                    h // self.spatial_merge_size,
                    self.spatial_merge_size,
                    w // self.spatial_merge_size,
                    self.spatial_merge_size,
                )
                .permute(0, 2, 1, 3)
                .flatten()
            )
            pos_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
        pos_ids = torch.cat(pos_ids, dim=0)
        max_grid_size = max(max(h, w) for _, h, w in grid_thw)

        cos, sin = self.rotary_pos_emb.get_cos_sin(max_grid_size)

        pos_ids = async_tensor_h2d(pos_ids, device=cos.device)
        cos_combined = cos[pos_ids].flatten(1)
        sin_combined = sin[pos_ids].flatten(1)
        return cos_combined, sin_combined, pos_ids

    def prepare_encoder_metadata(
        self,
        grid_thw_list: list[list[int]],
        *,
        max_batch_size: int | None = None,
        max_frames_per_batch: int | None = None,
        max_seqlen_override: int | None = None,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Compute encoder metadata for eager and CUDA graph execution."""
        if device is None:
            device = self.device

        metadata: dict[str, torch.Tensor | None] = {}

        rotary_cos, rotary_sin, _ = self.rot_pos_emb(grid_thw_list)
        metadata["rotary_pos_emb_cos"] = rotary_cos
        metadata["rotary_pos_emb_sin"] = rotary_sin

        grid_thw_np = np.array(grid_thw_list, dtype=np.int32)
        patches_per_frame = grid_thw_np[:, 1] * grid_thw_np[:, 2]
        cu_seqlens = np.repeat(patches_per_frame, grid_thw_np[:, 0]).cumsum(
            dtype=np.int32
        )
        cu_seqlens = np.concatenate([np.zeros(1, dtype=np.int32), cu_seqlens])

        pad_to = (
            max_frames_per_batch if max_frames_per_batch is not None else max_batch_size
        )
        if pad_to is not None:
            num_seqs = len(cu_seqlens) - 1
            if num_seqs < pad_to:
                cu_seqlens = np.concatenate(
                    [
                        cu_seqlens,
                        np.full(
                            pad_to - num_seqs,
                            cu_seqlens[-1],
                            dtype=np.int32,
                        ),
                    ]
                )

        metadata["sequence_lengths"] = MMEncoderAttention.maybe_compute_seq_lens(
            self.attn_backend, cu_seqlens, device
        )

        if max_seqlen_override is not None:
            max_seqlen_val = max_seqlen_override
        else:
            max_seqlen_val = MMEncoderAttention.compute_max_seqlen(
                self.attn_backend, cu_seqlens
            )
        metadata["max_seqlen"] = torch.tensor(max_seqlen_val, dtype=torch.int32)

        metadata["cu_seqlens"] = MMEncoderAttention.maybe_recompute_cu_seqlens(
            self.attn_backend,
            cu_seqlens,
            self.hidden_size,
            self.tp_size,
            device,
        )

        return metadata

    def forward(
        self,
        x: torch.Tensor,
        grid_thw: torch.Tensor | list[list[int]],
        *,
        encoder_metadata: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        # The attention of every block runs inside one temporal group of an
        # item (``cu_seqlens`` has one entry a frame), so a long video needs no
        # single forward over all its patches. When the input has more than
        # ``VLLM_GLM5_VISION_MAX_PATCHES_PER_FORWARD`` patch rows, the groups run
        # in slices, in their order, and the outputs are concatenated.
        max_patches = envs.VLLM_GLM5_VISION_MAX_PATCHES_PER_FORWARD
        if max_patches > 0 and x.shape[0] > max_patches:
            return self._forward_in_slices(x, grid_thw, max_patches)
        return self._forward_frames(x, grid_thw, encoder_metadata=encoder_metadata)

    def _forward_in_slices(
        self,
        x: torch.Tensor,
        grid_thw: torch.Tensor | list[list[int]],
        max_patches: int,
    ) -> torch.Tensor:
        """Run the groups of an item in slices of at most ``max_patches`` rows.

        The unit is one temporal group of an item: the ``t`` temporal groups of
        an item (t, h, w) are ``t`` sequences of h x w patch rows in the
        attention (``cu_seqlens``), and the merger joins the patches of one
        frame. So an item is cut between its temporal groups and never inside
        one. A temporal group alone over the limit runs in one forward.
        """
        if isinstance(grid_thw, torch.Tensor):
            grid_thw = grid_thw.tolist()
        # One row of x holds one spatial position of temporal_patch_size frames
        # (see Glm5NextVisionPatchEmbed), so a temporal group of an item (t, h, w)
        # has h x w rows.
        units: list[tuple[int, int, int]] = []
        for t, h, w in grid_thw:
            per_group = h * w
            groups = max(1, max_patches // per_group)
            while t > 0:
                take = min(t, groups)
                units.append((take, h, w))
                t -= take
        outputs: list[torch.Tensor] = []
        at = 0
        start = 0
        while start < len(units):
            rows, stop = 0, start
            while stop < len(units) and (
                rows == 0
                or rows + units[stop][0] * units[stop][1] * units[stop][2]
                <= max_patches
            ):
                rows += units[stop][0] * units[stop][1] * units[stop][2]
                stop += 1
            outputs.append(self._forward_frames(x[at : at + rows], units[start:stop]))
            at += rows
            start = stop
        return torch.cat(outputs, dim=0)

    def _forward_frames(
        self,
        x: torch.Tensor,
        grid_thw: torch.Tensor | list[list[int]],
        *,
        encoder_metadata: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        # patchify
        x = self.input_norm(x.to(device=self.device), self.dtype)
        x = self.patch_embed(x)

        if encoder_metadata is None:
            if not isinstance(grid_thw, list):
                grid_thw = grid_thw.tolist()
            encoder_metadata = self.prepare_encoder_metadata(grid_thw)
        rotary_pos_emb_cos_sin = torch.cat(
            [
                encoder_metadata["rotary_pos_emb_cos"],
                encoder_metadata["rotary_pos_emb_sin"],
            ],
            dim=-1,
        )
        rotary_positions = torch.arange(x.shape[0], device=x.device)

        # transformers
        x = x.unsqueeze(1)
        residual = None
        for blk in self.blocks:
            x, residual = blk(
                x,
                residual,
                cu_seqlens=encoder_metadata["cu_seqlens"],
                rotary_pos_emb_cos_sin=rotary_pos_emb_cos_sin,
                rotary_positions=rotary_positions,
                max_seqlen=encoder_metadata["max_seqlen"],
                sequence_lengths=encoder_metadata["sequence_lengths"],
            )

        # adapter
        x, _ = self.post_layernorm(x, residual)
        x = x.view(-1, self.spatial_merge_size, self.spatial_merge_size, x.shape[-1])
        x = x.permute(0, 3, 1, 2)
        x = self.downsample(x).view(-1, self.out_hidden_size)
        x = self.merger(x)
        return x

    def load_weights(self, weights) -> set[str]:
        if self.modelopt_dequantizer is not None:
            weights = self.modelopt_dequantizer(weights, lambda _module: True)
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def process_weights_after_loading(self) -> None:
        if self.modelopt_dequantizer is not None:
            self.modelopt_dequantizer.finish()


class Glm5NextProcessingInfo(Glm4vProcessingInfo):
    """Token-budget geometry for the multimodal checkpoint.

    This checkpoint's `processor_config.json` ships the token-budget style
    (`min_image_tokens` / `max_image_tokens`) with no `size` key, so the
    inherited Glm4v `size.longest_edge` path does not apply.
    """

    @staticmethod
    def _alignment_factor(proc) -> int:
        """Spatial factor canvases align to, as `smart_resize` takes it."""
        return proc.patch_size * proc.merge_size * proc.patch_expand_factor

    @classmethod
    def _pixels_per_token(cls, proc) -> int:
        """Pixels one vision token covers, matching `smart_resize`'s own
        `temporal_factor * factor ** 2`."""
        return proc.temporal_patch_size * cls._alignment_factor(proc) ** 2

    def _processor_pixel_budget(
        self, proc, mm_kwargs: Mapping[str, Any]
    ) -> tuple[int, int]:
        """(min_pixels, max_pixels) from the processor's token bounds."""
        min_tokens = mm_kwargs.get("min_image_tokens", proc.min_image_tokens)
        max_tokens = mm_kwargs.get("max_image_tokens", proc.max_image_tokens)
        if min_tokens is None or max_tokens is None:
            raise ValueError(
                "min_image_tokens and max_image_tokens must be provided by "
                "processor_config.json (or per-call kwargs)."
            )
        pixels_per_token = self._pixels_per_token(proc)
        return int(min_tokens) * pixels_per_token, int(max_tokens) * pixels_per_token

    def _get_image_max_pixels(self) -> int:
        processor = self.get_hf_processor()
        mm_kwargs: dict[str, Any] = (
            self.ctx.model_config.get_multimodal_config().mm_processor_kwargs or {}
        )
        mm_kwargs = mm_kwargs | mm_kwargs.get("images_kwargs", {})
        if (override := mm_kwargs.get("max_pixels")) is not None:
            return int(override)
        return self._processor_pixel_budget(processor.image_processor, mm_kwargs)[1]

    def _get_video_max_pixels(self) -> int:
        processor = self.get_hf_processor()
        mm_kwargs: dict[str, Any] = (
            self.ctx.model_config.get_multimodal_config().mm_processor_kwargs or {}
        )
        mm_kwargs = mm_kwargs | mm_kwargs.get("videos_kwargs", {})
        if (override := mm_kwargs.get("max_pixels")) is not None:
            return int(override)
        return self._processor_pixel_budget(processor.video_processor, mm_kwargs)[1]

    def _get_max_video_vision_tokens(self, max_pixels: int, max_frames: int) -> int:
        processor = self.get_hf_processor().image_processor
        max_tokens = max_pixels // self._pixels_per_token(processor)
        temporal_factor = processor.temporal_patch_size
        expand_factor = processor.patch_expand_factor**2
        # Resize rounds temporal groups to nearest even; patchify rounds up.
        return expand_factor * max(
            ((num_frames + temporal_factor - 1) // temporal_factor)
            * (max_tokens // max(round(num_frames / temporal_factor), 1))
            for num_frames in range(1, max_frames + 1)
        )

    def _get_max_video_frames(self, max_tokens: int) -> int:
        image_processor = self.get_hf_processor().image_processor
        temporal_factor = image_processor.temporal_patch_size
        factor = self._alignment_factor(image_processor)
        max_pixels = self._get_video_max_pixels()
        # Each temporal group needs at least one aligned spatial patch.
        max_frames = max_pixels // factor**2
        max_frames = min(
            max_frames,
            max_tokens * temporal_factor // image_processor.patch_expand_factor**2,
        )
        width, height = self.get_image_size_with_most_features()
        best_frames, best_tokens = temporal_factor, 0
        for num_frames in range(temporal_factor, max_frames + 1, temporal_factor):
            _, num_tokens = self._get_vision_info(
                image_width=width,
                image_height=height,
                num_frames=num_frames,
                max_image_pixels=max_pixels,
            )
            if best_tokens < num_tokens <= max_tokens:
                best_frames, best_tokens = num_frames, num_tokens
                if best_tokens == max_tokens:
                    break
        return best_frames

    def get_image_size_with_most_features(self) -> ImageSize:
        # The inherited square probe strands budget whenever the token
        # ceiling is not a perfect square: with max_image_tokens=8000 the
        # square refits to 2492x2492 (89x89 = 7921 tokens) while a
        # 2240x2800 canvas reaches 80x100 = 8000, so the encoder cache came
        # up short of the processor's own maximum and refused valid images
        # (#59539). Factor the ceiling exactly instead of probing a square.
        vision_config = self.get_hf_config().vision_config
        factor = (
            vision_config.patch_size
            * vision_config.spatial_merge_size
            * self.get_hf_processor().image_processor.patch_expand_factor
        )
        pixels_per_token = vision_config.temporal_patch_size * factor * factor
        max_tokens = max(1, self._get_image_max_pixels() // pixels_per_token)
        short_side = math.isqrt(max_tokens)
        while max_tokens % short_side:
            short_side -= 1
        return ImageSize(
            width=(max_tokens // short_side) * factor,
            height=short_side * factor,
        )

    def _get_vision_info(
        self,
        *,
        image_width: int,
        image_height: int,
        num_frames: int = 16,
        do_resize: bool = True,
        max_image_pixels: int = 28 * 28 * 2 * 30000,
    ) -> tuple[ImageSize, int]:
        """GLM-5.3-Flash canvas geometry for token budgeting and dummy inputs.

        The inherited Glm4v path resolves the pixel budget from
        `size.longest_edge` and resizes with GLM-4V's `smart_resize`. This
        checkpoint ships token bounds instead, and the alignment factor carries
        `patch_expand_factor` — resolve both from the processor so profiling
        matches runtime geometry.
        """
        from transformers.models.glm5_next.image_processing_glm5_next import (
            smart_resize,
        )

        vision_config = self.get_hf_config().vision_config
        patch_size = vision_config.patch_size
        merge_size = vision_config.spatial_merge_size
        temporal_patch_size = vision_config.temporal_patch_size

        image_processor = self.get_hf_processor().image_processor
        factor = self._alignment_factor(image_processor)
        temporal_factor = image_processor.temporal_patch_size
        # `smart_resize` denominates its bounds in vision tokens.
        max_image_tokens = max(
            max_image_pixels // self._pixels_per_token(image_processor), 1
        )

        if do_resize:
            t = num_frames if num_frames > temporal_factor else temporal_factor
            resized_height, resized_width = smart_resize(
                num_frames=t,
                height=image_height,
                width=image_width,
                temporal_factor=temporal_factor,
                factor=factor,
                min_pixels=1,
                max_pixels=max_image_tokens,
            )
            preprocessed_size = ImageSize(width=resized_width, height=resized_height)
        else:
            preprocessed_size = ImageSize(width=image_width, height=image_height)

        padded_num_frames = num_frames + (-num_frames % temporal_patch_size)
        grid_t = max(padded_num_frames // temporal_patch_size, 1)
        grid_h = preprocessed_size.height // patch_size
        grid_w = preprocessed_size.width // patch_size

        num_patches = grid_t * grid_h * grid_w
        num_vision_tokens = num_patches // (merge_size**2)

        return preprocessed_size, num_vision_tokens


_RUST_FRONTEND_REQUIRED = (
    "GLM-5.3-Flash multimodal preprocessing requires the Rust frontend. "
    "Serve with VLLM_USE_RUST_FRONTEND=1 vllm serve zai-org/GLM-5.3-Flash "
    "or vllm-rs serve zai-org/GLM-5.3-Flash. "
    "For Python text-only inference, set limit_mm_per_prompt="
    "{'image': 0, 'video': 0}."
)


class Glm5NextProfilingInputsBuilder(BaseDummyInputsBuilder[Glm5NextProcessingInfo]):
    def get_dummy_text(self, mm_counts):
        return ""

    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options):
        raise ValueError(_RUST_FRONTEND_REQUIRED)


class Glm5NextProfilingProcessor(BaseMultiModalProcessor[Glm5NextProcessingInfo]):
    """Generate synthetic encoder inputs; Rust owns media preprocessing."""

    requires_rust_frontend = True

    def __init__(
        self,
        info: Glm5NextProcessingInfo,
        dummy_inputs: BaseDummyInputsBuilder[Glm5NextProcessingInfo],
    ) -> None:
        if not envs.VLLM_USE_RUST_FRONTEND:
            raise ValueError(_RUST_FRONTEND_REQUIRED)
        super().__init__(info, dummy_inputs)

    def apply(
        self, inputs: ProcessorInputs, timing_ctx: TimingContext
    ) -> MultiModalInput:
        raise ValueError(_RUST_FRONTEND_REQUIRED)

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        return _create_qwen2vl_field_factory(
            self.info.get_hf_config().vision_config.spatial_merge_size
        )(hf_inputs)

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        raise ValueError(_RUST_FRONTEND_REQUIRED)

    def get_dummy_mm_inputs(
        self,
        mm_counts: Mapping[str, int],
        *,
        cache: BaseMultiModalProcessorCache | None = None,
        scheduler_config: SchedulerConfig | None = None,
        seq_len: int | None = None,
    ) -> MultiModalInput:
        info = self.info
        vision_config = info.get_hf_config().vision_config
        if seq_len is None:
            seq_len = info.get_dummy_seq_len(info.ctx.model_config.max_model_len)
        if scheduler_config is not None and scheduler_config.enable_chunked_prefill:
            seq_len = min(seq_len, scheduler_config.max_num_batched_tokens)

        width, height = info.get_image_size_with_most_features()
        patch_size = vision_config.patch_size
        temporal_patch_size = vision_config.temporal_patch_size
        patch_dim = vision_config.in_channels * temporal_patch_size * patch_size**2
        data = {}
        placeholders = {}
        hashes = {}
        prompt_ids: list[int] = []
        for modality, count in mm_counts.items():
            if count == 0:
                continue
            if modality == "image":
                num_frames = 1
                max_pixels = info._get_image_max_pixels()
                pixel_key = "pixel_values"
            elif modality == "video":
                num_frames = info.get_num_frames_with_most_features(seq_len, count)
                max_pixels = info._get_video_max_pixels()
                pixel_key = "pixel_values_videos"
            else:
                raise ValueError(f"Unsupported modality: {modality}")

            size, num_tokens = info._get_vision_info(
                image_width=width,
                image_height=height,
                num_frames=num_frames,
                max_image_pixels=max_pixels,
            )
            grid = (
                max(1, math.ceil(num_frames / temporal_patch_size)),
                size.height // patch_size,
                size.width // patch_size,
            )
            data[f"{modality}_grid_thw"] = torch.tensor(
                [grid] * count, dtype=torch.long, device="cpu"
            )
            data[pixel_key] = torch.zeros(
                (math.prod(grid) * count, patch_dim), dtype=torch.float32, device="cpu"
            )
            placeholders[modality] = [
                PlaceholderRange(
                    offset=len(prompt_ids) + i * num_tokens, length=num_tokens
                )
                for i in range(count)
            ]
            hashes[modality] = [
                f"glm5next-profiling-{modality}-{i}" for i in range(count)
            ]
            prompt_ids.extend(
                [info.get_hf_config().image_token_id] * num_tokens * count
            )

        prompt_ids.extend([0] * max(0, seq_len - len(prompt_ids)))
        return mm_input(
            prompt_token_ids=prompt_ids,
            mm_kwargs=MultiModalKwargsItems.from_hf_inputs(
                data, self._get_mm_fields_config(data, {})
            ),
            mm_hashes=hashes,
            mm_placeholders=placeholders,
        )
