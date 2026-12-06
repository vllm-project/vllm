# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeBERTa v1/v2 Transformers adapters for packed, bidirectional encoding."""

from functools import partial
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers.models.deberta_v2.modeling_deberta_v2 import (
    ConvLayer,
    make_log_bucket_position,
)

from vllm.config import VllmConfig
from vllm.model_executor.models.transformers import TransformersEmbeddingModel
from vllm.model_executor.models.transformers.packed_encoder import (
    PACKED_SEQUENCES,
    PackedEncoderMixin,
    PackedSequences,
)


class _RelativePositions(NamedTuple):
    indices: Tensor
    rows: slice


def _packed_self_attention(
    self,
    hidden_states: Tensor,
    attention_mask: PackedSequences,
    output_attentions=False,
    *,
    v1: bool,
    relative_pos: _RelativePositions | None,
    rel_embeddings,
    query_states=None,
) -> tuple[Tensor, None]:
    """HF self-attention with SDPA applied within each packed request."""
    heads = (self.num_attention_heads, -1)
    if v1:  # v1 interleaves Q/K/V within each head.
        q, k, v = self.in_proj(hidden_states).unflatten(-1, heads).chunk(3, -1)
        q = q + self.q_bias.view(heads)
        v = v + self.v_bias.view(heads)
    else:
        q = self.query_proj(hidden_states).unflatten(-1, heads)
        k = self.key_proj(hidden_states).unflatten(-1, heads)
        v = self.value_proj(hidden_states).unflatten(-1, heads)

    pos_key = pos_query = None
    if relative_pos is not None:
        rows = rel_embeddings[relative_pos.rows]
        if "c2p" in self.pos_att_type:
            if v1:
                proj = self.pos_proj
            else:
                proj = self.key_proj if self.share_att_key else self.pos_key_proj
            pos_key = proj(rows).unflatten(-1, heads).transpose(0, 1)
        if "p2c" in self.pos_att_type:
            if v1:
                proj = self.pos_q_proj
            else:
                proj = self.query_proj if self.share_att_key else self.pos_query_proj
            pos_query = proj(rows).unflatten(-1, heads).transpose(0, 1) * self.scaling

    talking_head = v1 and self.talking_head

    def attend(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        scores = q @ k.mT if talking_head else None
        if relative_pos is not None:
            width = q.shape[-2]
            indices = relative_pos.indices[:width, :width].expand(*q.shape[:-1], width)
            if pos_key is not None:
                term = (q @ pos_key.mT).gather(-1, indices)
                scores = term if scores is None else term.add_(scores)
            if pos_query is not None:
                term = (pos_query @ k.mT).gather(-2, indices)
                scores = term if scores is None else term.add_(scores)

        if talking_head and scores is not None:
            logits = self.head_logits_proj(scores.movedim(1, -1).contiguous())
            probs = logits.movedim(-1, 1).softmax(-1)
            probs = self.head_weights_proj(probs.movedim(1, -1).contiguous())
            context = probs.movedim(-1, 1) @ v
        else:
            context = F.scaled_dot_product_attention(
                q, k, v, attn_mask=scores, scale=1.0
            )
        return context.transpose(1, 2)

    context = attention_mask.map(attend, q * self.scaling, k, v)
    return context.flatten(-2), None


class _PackedDebertaEncoderMixin:
    """Hooks called by the Hugging Face v1 and v2 encoder forwards."""

    relative_indices: Tensor | None
    relative_rows: list[slice]

    def get_attention_mask(  # unref: ignore[unused-method]
        self, attention_mask: Tensor
    ) -> PackedSequences:
        return PACKED_SEQUENCES.get()

    def get_rel_pos(  # unref: ignore[unused-method]
        self, hidden_states: Tensor, query_states=None, relative_pos=None
    ) -> _RelativePositions | None:
        if (indices := self.relative_indices) is None:
            return None
        width = PACKED_SEQUENCES.get().max_length
        center = indices.numel() // 2
        rows = self.relative_rows[width - 1]
        offsets = indices[center + 1 - width : center + width] - rows.start
        # bucket(query - key); shorter prompts use the top-left square.
        return _RelativePositions(offsets.unfold(0, width, 1).flip([-1]), rows)


class _PackedDebertaV2ConvLayer(ConvLayer):
    def forward(self, *inputs: Tensor) -> Tensor:
        return PACKED_SEQUENCES.get().map(super().forward, *inputs)


class DebertaEncoderMixin(PackedEncoderMixin):
    def _adapt_for_packed_sequences(self) -> None:
        encoder = self.model.encoder
        v1 = self.text_config.model_type == "deberta"
        for layer in encoder.layer:
            attn = layer.attention.self
            terms = attn.pos_att_type
            if v1:
                num_terms = len(terms)
                # HF v1 creates these standalone parameters explicitly in float32.
                for bias in (attn.q_bias, attn.v_bias):
                    bias.data = bias.data.to(dtype=self.model_config.dtype)
            else:
                num_terms = ("c2p" in terms) + ("p2c" in terms)
            attn.scaling = (attn.attention_head_size * (1 + num_terms)) ** -0.5
            attn.forward = partial(_packed_self_attention, attn, v1=v1)

        indices = None
        if encoder.relative_attention and {"c2p", "p2c"}.intersection(
            self.text_config.pos_att_type or ()
        ):
            # HF buckets by absolute distance, then restores the sign.
            with torch.device("cpu"):
                distance = torch.arange(self.model_config.max_model_len)
                span = encoder.max_relative_positions
                if not v1 and encoder.position_buckets > 0:
                    buckets = encoder.position_buckets
                    distance = make_log_bucket_position(distance, buckets, span).long()
                    span = buckets
                radii = distance.abs().cummax(0).values.clamp_max_(span).tolist()
                offsets = torch.cat((-distance[1:].flip([0]), distance))
                indices = (offsets + span).clamp_(0, 2 * span - 1)
            encoder.relative_rows = [
                slice(span - r, min(span + r + 1, 2 * span)) for r in radii
            ]
            indices = indices.to(self.device_config.device)
        encoder.register_buffer("relative_indices", indices, persistent=False)
        cls = type(encoder)
        encoder.__class__ = type(
            f"Packed{cls.__name__}", (_PackedDebertaEncoderMixin, cls), {}
        )
        if not v1 and encoder.conv is not None:
            encoder.conv.__class__ = _PackedDebertaV2ConvLayer


class DebertaModel(DebertaEncoderMixin, TransformersEmbeddingModel):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # Exclude sibling .bin files (e.g. a tokenizer or pretraining generator).
        pt = ["pytorch_model.bin", "pytorch_model-[0-9]*.bin", "*.pt"]
        load_format = vllm_config.load_config.load_format
        if load_format in ("auto", "hf"):
            self.allow_patterns_overrides = [
                "model.safetensors",
                "model-*.safetensors",
                "*.safetensors",
                *pt,
            ]
        elif load_format == "npcache":
            self.allow_patterns_overrides = pt
        self.ignore_unexpected_prefixes.extend(("lm_predictions.", "mask_predictions."))
        self.ignore_unexpected_suffixes.append("embeddings.word_embeddings._weight")
