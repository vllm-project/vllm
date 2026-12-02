# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transformers attention interface for packed DeBERTa-v1/v2 self-attention."""

from collections.abc import Callable
from itertools import groupby

import torch
from torch import Tensor, nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from vllm.config.utils import getattr_iter

VLLM_DEBERTA_ATTN_IMPL = "vllm_deberta"


class PackedSequences:
    """Apply attention or convolution to adjacent equal-length prompts in order."""

    def __init__(self, lengths: list[int]):
        self.shapes = [(len(list(group)), n) for n, group in groupby(lengths)]
        self.num_tokens = sum(lengths)

    def map(self, op: Callable[..., Tensor], *packed: Tensor) -> Tensor:
        outputs = []
        start = 0
        for batch, length in self.shapes:
            end = start + batch * length
            rows = (x[0, start:end].unflatten(0, (batch, length)) for x in packed)
            outputs.append(op(*rows).flatten(0, 1))
            start = end
        return (outputs[0] if len(outputs) == 1 else torch.cat(outputs))[None]


def relative_position_indices(encoder, max_length: int, device) -> Tensor | None:
    if not encoder.relative_attention:
        return None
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
        indices = (offsets + span).clamp_(0, 2 * span - 1)
    return indices.to(device)


def packed_deberta_attention_forward(
    module: "DeBERTaAttention",
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: PackedSequences,
    *,
    relative_pos: Tensor | None = None,
    rel_embeddings: Tensor | None = None,
) -> tuple[Tensor, None]:
    """Attend within each request; never materialize a packed-token square mask."""
    attn = module.self
    if rel_embeddings is not None:
        rel_embeddings = attn.pos_dropout(rel_embeddings)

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
        kt = k.transpose(-1, -2)
        scores = q @ kt
        if pos_key is not None or pos_query is not None:
            assert relative_pos is not None
            width = q.shape[-2]
            center = relative_pos.numel() // 2
            offsets = relative_pos[center + 1 - width : center + width]
            # [query, key] -> bucket(query - key) in the learned position table.
            indices = offsets.unfold(0, width, 1).flip([-1]).expand_as(scores)
            if pos_key is not None:
                c2p = q @ pos_key.transpose(-1, -2)
                scores = scores + c2p.gather(-1, indices)
            if pos_query is not None:
                p2c = pos_query @ kt
                scores = scores + p2c.gather(-2, indices)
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
