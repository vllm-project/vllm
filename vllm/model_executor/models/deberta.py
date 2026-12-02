# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeBERTa v1/v2 Transformers adapters for packed, bidirectional encoding."""

from collections.abc import Callable
from functools import partial
from types import MethodType
from typing import NamedTuple

import torch
from torch import Tensor, nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from vllm.config import VllmConfig
from vllm.config.utils import getattr_iter
from vllm.model_executor.models.transformers import TransformersEmbeddingModel
from vllm.model_executor.models.transformers.packed_encoder import (
    PACKED_SEQUENCES,
    PackedEncoderMixin,
    PackedSequences,
)

VLLM_DEBERTA_ATTN_IMPL = "vllm_deberta"


class _RelativePositions(NamedTuple):
    indices: Tensor
    rows: slice


def _relative_position_indices(encoder, max_length: int) -> Tensor:
    # One lookup per signed offset, not a max_length square table. HF's log
    # bucket function uses CPU scalars, so never invoke it on device in forward.
    with torch.device("cpu"):
        offsets = torch.arange(1 - max_length, max_length)
        span = encoder.max_relative_positions
        if (buckets := getattr(encoder, "position_buckets", -1)) > 0:
            from transformers.models.deberta_v2.modeling_deberta_v2 import (
                make_log_bucket_position,
            )

            offsets = make_log_bucket_position(offsets, buckets, span).long()
            span = buckets
        return (offsets + span).clamp_(0, 2 * span - 1)


def packed_deberta_attention_forward(
    module: "DeBERTaAttention",
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: PackedSequences,
    *,
    relative_pos: _RelativePositions | None = None,
    rel_embeddings: Tensor | None = None,
) -> tuple[Tensor, None]:
    """Attend within each request; never materialize a packed-token square mask."""
    attn = module.self
    if relative_pos is not None:
        assert rel_embeddings is not None
        rel_embeddings = attn.pos_dropout(rel_embeddings[relative_pos.rows])

    def project(term: str, *names: str) -> Tensor | None:
        if rel_embeddings is None or term not in attn.pos_att_type:
            return None
        return module.split_heads(getattr_iter(attn, names)(rel_embeddings))

    # v1, v2 with dedicated projections, or v2 sharing its token projections.
    pos_key = project("c2p", "pos_proj", "pos_key_proj", "key_proj")
    pos_query = project("p2c", "pos_q_proj", "pos_query_proj", "query_proj")
    if pos_query is not None:
        pos_query = pos_query * module.scaling

    def mix_heads(x: Tensor, name: str) -> Tensor:
        if (proj := getattr(attn, name, None)) is not None:
            x = proj(x.movedim(1, -1).contiguous()).movedim(-1, 1)
        return x

    def attend(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        scores = q @ k.mT
        if pos_key is not None or pos_query is not None:
            assert relative_pos is not None
            width = q.shape[-2]
            indices = relative_pos.indices[:width, :width].expand_as(scores)
            if pos_key is not None:
                scores.add_((q @ pos_key.mT).gather(-1, indices))
            if pos_query is not None:
                scores.add_((pos_query @ k.mT).gather(-2, indices))
        scores = mix_heads(scores, "head_logits_proj")
        probs = mix_heads(attn.dropout(scores.softmax(-1)), "head_weights_proj")
        return (probs @ v).transpose(1, 2)

    packed = (x.transpose(1, 2) for x in (query * module.scaling, key, value))
    return attention_mask.map(attend, *packed), None


ALL_ATTENTION_FUNCTIONS.register(
    VLLM_DEBERTA_ATTN_IMPL, packed_deberta_attention_forward
)


class DeBERTaAttention(nn.Module):
    """Keep the HF projection weights and dispatch attention on packed Q/K/V."""

    def __init__(self, attention: nn.Module):
        super().__init__()
        # Preserve the HF attention.self.* and attention.output.* checkpoint paths.
        self.self = attention.self
        self.output = attention.output
        self.config = attention.config
        terms = self.self.pos_att_type
        num_terms = (
            len(terms)
            if hasattr(self.self, "in_proj")
            else sum(term in terms for term in ("c2p", "p2c"))
        )
        self.scaling = (self.self.attention_head_size * (1 + num_terms)) ** -0.5

    def split_heads(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.self.num_attention_heads, -1)).transpose(-3, -2)

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: PackedSequences,
        output_attentions: bool = False,
        query_states: Tensor | None = None,
        **kwargs,
    ) -> tuple[Tensor, None]:
        assert query_states is None and not output_attentions
        attn = self.self
        heads = attn.num_attention_heads
        if hasattr(attn, "in_proj"):  # v1 packs Q/K/V within each head.
            q, k, v = self.split_heads(attn.in_proj(hidden_states)).chunk(3, dim=-1)
            q = q + attn.q_bias.view(heads, 1, -1)
            v = v + attn.v_bias.view(heads, 1, -1)
        else:
            q = self.split_heads(attn.query_proj(hidden_states))
            k = self.split_heads(attn.key_proj(hidden_states))
            v = self.split_heads(attn.value_proj(hidden_states))

        attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        context, _ = attention_interface(self, q, k, v, attention_mask, **kwargs)
        return self.output(context.flatten(-2), hidden_states), None


def _packed_attention_mask(attention_mask: Tensor) -> PackedSequences:
    return PACKED_SEQUENCES.get()


def _packed_relative_pos(encoder, hidden_states, query_states=None, relative_pos=None):
    if encoder.relative_indices is None:
        return None
    width = PACKED_SEQUENCES.get().max_length
    center = encoder.relative_indices.numel() // 2
    rows = encoder.relative_rows[width - 1]
    offsets = encoder.relative_indices[center + 1 - width : center + width] - rows.start
    # bucket(query - key); shorter prompts use the top-left square.
    return _RelativePositions(offsets.unfold(0, width, 1).flip([-1]), rows)


def _packed_conv_forward(
    forward: Callable[..., Tensor],
    hidden_states: Tensor,
    residual_states: Tensor,
    input_mask: Tensor,
) -> Tensor:
    # HF's ConvLayer subtracts the mask from one, which bool does not support.
    return PACKED_SEQUENCES.get().map(
        forward, hidden_states, residual_states, input_mask.to(torch.uint8)
    )


class DebertaEncoderMixin(PackedEncoderMixin):
    def _adapt_for_packed_sequences(self) -> None:
        encoder = self.model.encoder
        for layer in encoder.layer:
            layer.attention = DeBERTaAttention(layer.attention)

        indices = None
        if encoder.relative_attention and {"c2p", "p2c"}.intersection(
            self.text_config.pos_att_type or ()
        ):
            max_length = self.model_config.max_model_len
            indices = _relative_position_indices(encoder, max_length)
            center = max_length - 1
            # Cumulative bounds also cover custom bucket sizes and clipping.
            right, left = indices[center:], indices[: center + 1].flip([0])
            lo = torch.minimum(left, right).cummin(0).values.tolist()
            hi = torch.maximum(left, right).cummax(0).values.tolist()
            encoder.relative_rows = [
                slice(a, b + 1) for a, b in zip(lo, hi, strict=True)
            ]
            indices = indices.to(self.device_config.device)
        encoder.register_buffer("relative_indices", indices, persistent=False)
        encoder.get_rel_pos = MethodType(_packed_relative_pos, encoder)
        encoder.get_attention_mask = _packed_attention_mask
        if (conv := getattr(encoder, "conv", None)) is not None:
            conv.forward = partial(_packed_conv_forward, conv.forward)


class DebertaEmbeddingModel(DebertaEncoderMixin, TransformersEmbeddingModel):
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
