# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kanana-2-v-decide, a multimodal decision model built on Kanana-2-v-3b,
served as an embedding model (last token, normalized). Its vision attention
has a per-head sigmoid output gate.
Structured decisions read it with KananaVDecideStrategy."""

from functools import cached_property
from typing import TYPE_CHECKING

import einops
import torch
import torch.nn as nn
from transformers.models.qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen3_vl import Qwen3VLProcessor
from transformers.models.qwen3_vl.video_processing_qwen3_vl import (
    Qwen3VLVideoProcessor,
)

from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.linear import QKVParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.utils import get_runtime_scratch_device
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .adapters import as_embedding_model
from .qwen2_5_vl import Qwen2_5_VisionAttention
from .qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3LLMForCausalLM,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from .utils import WeightsMapper, maybe_prefix
from .vision import is_vit_use_data_parallel


class KananaVDecideVisionAttention(Qwen2_5_VisionAttention):
    """Vision attention whose output is multiplied by sigmoid(gate). The
    checkpoint's qkv packs [query | gate] per head, then key and value."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            embed_dim=embed_dim,
            num_heads=num_heads,
            projection_size=embed_dim,
            quant_config=quant_config,
            prefix=prefix,
        )
        # Twice the query heads: each head's query, then its gate.
        self.qkv = QKVParallelLinear(
            hidden_size=embed_dim,
            head_size=self.hidden_size_per_attention_head,
            total_num_heads=2 * num_heads,
            total_num_kv_heads=num_heads,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv",
            disable_tp=is_vit_use_data_parallel(),
        )

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb_cos: torch.Tensor,
        rotary_pos_emb_sin: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        x, _ = self.qkv(x)
        heads = self.num_attention_heads_per_partition
        size = heads * self.hidden_size_per_attention_head
        query_gate, k, v = x.split([2 * size, size, size], dim=-1)
        q, gate = einops.rearrange(
            query_gate, "s b (h two d) -> two b s h d", two=2, h=heads
        ).unbind(0)
        k = einops.rearrange(k, "s b (h d) -> b s h d", h=heads)
        v = einops.rearrange(v, "s b (h d) -> b s h d", h=heads)
        if rotary_pos_emb_cos is not None and rotary_pos_emb_sin is not None:
            qk = self.apply_rotary_emb(
                torch.cat([q, k]).contiguous(), rotary_pos_emb_cos, rotary_pos_emb_sin
            )
            q, k = qk.chunk(2)
        context = self.attn(
            query=q,
            key=k,
            value=v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        context = context * torch.sigmoid(gate)
        context = einops.rearrange(context, "b s h d -> s b (h d)").contiguous()
        output, _ = self.proj(context)
        return output


class KananaVDecideVisionTransformer(Qwen3_VisionTransformer):
    """The vision tower, with the gated attention in every block."""

    def __init__(
        self,
        vision_config,
        norm_eps: float = 1e-6,
        quant_config: QuantizationConfig | None = None,
        input_norm: nn.Module | None = None,
        prefix: str = "",
    ) -> None:
        if not vision_config.gated_attention:
            raise ValueError("Kanana-2-v-decide checkpoints use gated vision attention")
        super().__init__(
            vision_config,
            norm_eps=norm_eps,
            quant_config=quant_config,
            input_norm=input_norm,
            prefix=prefix,
        )
        for i, block in enumerate(self.blocks):
            block.attn = KananaVDecideVisionAttention(
                embed_dim=self.hidden_size,
                num_heads=self.num_heads,
                quant_config=quant_config,
                prefix=f"{prefix}.blocks.{i}.attn",
            )


class KananaVDecideProcessingInfo(Qwen3VLProcessingInfo):
    """The checkpoint names no processor class, so the processor is built
    from its preprocessor config."""

    @cached_property
    def _image_options(self) -> dict[str, object]:
        model_config = self.ctx.model_config
        options = (
            get_hf_file_to_dict(
                "preprocessor_config.json",
                model_config.model,
                revision=model_config.revision,
            )
            or {}
        )
        keys = (
            "min_pixels",
            "max_pixels",
            "patch_size",
            "merge_size",
            "temporal_patch_size",
            "image_mean",
            "image_std",
        )
        return {k: options[k] for k in keys if k in options}

    @cached_property
    def _processor(self) -> Qwen3VLProcessor:
        tokenizer = self.get_tokenizer()
        return self.ctx.init_processor(
            Qwen3VLProcessor,
            image_processor=Qwen2VLImageProcessor(**self._image_options),
            video_processor=Qwen3VLVideoProcessor(),
            tokenizer=tokenizer,
            chat_template=getattr(tokenizer, "chat_template", None),
        )

    def get_hf_processor(self, **kwargs: object) -> Qwen3VLProcessor:
        # The processor ignores constructor kwargs; call kwargs apply per call.
        return self._processor

    def get_supported_mm_limits(self):
        return {"image": None}

    def get_supported_mm_processor_kwargs(self) -> dict[str, set[str]]:
        # Skip the parent's override: it adds video kwargs, and this model takes
        # no video.
        return super(Qwen3VLProcessingInfo, self).get_supported_mm_processor_kwargs()


class _KananaVDecideBackbone(Qwen3VLForConditionalGeneration):
    """The backbone, with the gated vision tower."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        super(Qwen3VLForConditionalGeneration, self).__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.get_multimodal_config()

        self.config = config
        self.model_config = vllm_config.model_config
        self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self._init_video_pruning(multimodal_config)

        with self._mark_tower_model(vllm_config, "image"):
            self.visual = KananaVDecideVisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )
        if (
            isinstance(self.visual, KananaVDecideVisionTransformer)
            and self.visual.attn_backend == AttentionBackendEnum.FLASHINFER
        ):
            # FlashInfer reads q, k and v as views of a three-part qkv; the
            # gated qkv has four parts.
            raise ValueError(
                "Kanana-2-v-decide does not support the FLASHINFER vision attention"
            )

        self.use_deepstack = (
            hasattr(config.vision_config, "deepstack_visual_indexes")
            and get_pp_group().is_first_rank
            and multimodal_config.accepts_any_modality("image")
        )
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.use_deepstack:
            self.deepstack_input_embeds = [
                torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.hidden_size,
                    device=get_runtime_scratch_device(),
                )
                for _ in range(self.deepstack_num_level)
            ]
            self.deepstack_input_embeds_num_tokens = 0

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3LLMForCausalLM(
                vllm_config=vllm_config.with_hf_config(
                    config.text_config,
                    architectures=["Qwen3ForCausalLM"],
                ),
                prefix=maybe_prefix(prefix, "language_model"),
            )
        self._init_marker_embed_tokens(vllm_config, prefix)

        if not get_pp_group().is_first_rank and hasattr(
            config.vision_config, "deepstack_visual_indexes"
        ):
            assert self.language_model.model.start_layer >= len(
                config.vision_config.deepstack_visual_indexes
            ), (
                "start_layer should be greater than or equal to "
                "len(deepstack_visual_indexes)"
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )


if TYPE_CHECKING:
    _KananaVDecideBase = _KananaVDecideBackbone
else:
    # An embedding model even when the runner is left to auto.
    _KananaVDecideBase = as_embedding_model(_KananaVDecideBackbone)


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=KananaVDecideProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class KananaVDecideModel(_KananaVDecideBase):
    # The checkpoint's training-time similarity temperature is unused: the
    # config's decision_temperature scales the cosines.
    hf_to_vllm_mapper = Qwen3VLForConditionalGeneration.hf_to_vllm_mapper | (
        WeightsMapper(orig_to_new_prefix={"similarity.": None})
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = self.config
        if config.embedding_dimension != config.text_config.hidden_size:
            raise ValueError(
                "embedding_dimension must equal the text hidden size, "
                f"got {config.embedding_dimension}"
            )
