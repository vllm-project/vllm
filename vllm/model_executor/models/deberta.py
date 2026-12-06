# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeBERTa v1/v2 Transformers adapters for packed, bidirectional encoding."""

from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers.models.deberta_v2.modeling_deberta_v2 import ConvLayer

from vllm.config import VllmConfig
from vllm.model_executor.models.transformers import TransformersEmbeddingModel
from vllm.model_executor.models.transformers.packed_encoder import (
    PACKED_SEQUENCES,
    PackedEncoderMixin,
)


def _grouped_hf(forward, hidden_states, attention_mask, *args, relative_pos, **kwargs):
    def attend(group):
        n = group.shape[1]
        pos = relative_pos[:n, :n] if relative_pos is not None else None
        return forward(group, attention_mask, *args, relative_pos=pos, **kwargs)[0]

    return PACKED_SEQUENCES.get().map(attend, hidden_states), None


def _packed_sdpa(
    self, v1, hidden_states, attention_mask, *args, relative_pos, rel_embeddings, **kw
):
    """c2p+p2c: project tokens and positions once per layer."""
    indices, rows = relative_pos
    heads = (self.num_attention_heads, -1)
    if v1:
        q, k, v = self.in_proj(hidden_states).unflatten(-1, heads).chunk(3, -1)
        q = q + self.q_bias.view(heads)
        v = v + self.v_bias.view(heads)
        key, query = self.pos_proj, self.pos_q_proj
    else:
        key, query = self.key_proj, self.query_proj
        q = query(hidden_states).unflatten(-1, heads)
        k = key(hidden_states).unflatten(-1, heads)
        v = self.value_proj(hidden_states).unflatten(-1, heads)
    pos = rel_embeddings[rows]
    pk = key(pos).unflatten(-1, heads).transpose(0, 1)
    pq = query(pos).unflatten(-1, heads).transpose(0, 1) * self.scaling

    def attend(q, k, v):
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        n = q.shape[-2]
        idx = indices[:n, :n].expand(*q.shape[:-1], n)
        bias = (q @ pk.mT).gather(-1, idx)
        bias.add_((pq @ k.mT).gather(-2, idx))
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, scale=1.0
        ).transpose(1, 2)

    return PACKED_SEQUENCES.get().map(attend, q * self.scaling, k, v).flatten(-2), None


class _PackedDebertaV2ConvLayer(ConvLayer):
    def forward(self, *inputs: Tensor) -> Tensor:
        return PACKED_SEQUENCES.get().map(super().forward, *inputs)


class DebertaEncoderMixin(PackedEncoderMixin):
    def _adapt_for_packed_sequences(self) -> None:
        encoder = self.model.encoder
        v1 = self.text_config.model_type == "deberta"
        attn = encoder.layer[0].attention.self
        direct = (
            encoder.relative_attention
            and sorted(attn.pos_att_type or ()) == ["c2p", "p2c"]
            and (not attn.talking_head if v1 else attn.share_att_key)
        )
        if encoder.relative_attention:
            # HF buckets query-key, so one column covers all absolute distances.
            with torch.device("cpu"):
                dummy = torch.empty(1, self.model_config.max_model_len, 0)
                dist = encoder.get_rel_pos(dummy[:, :1], query_states=dummy).flatten()
                offsets = torch.cat((-dist[1:].flip([0]), dist))
                if direct:
                    span = encoder.max_relative_positions if v1 else attn.pos_ebd_size
                    radii = dist.abs().cummax(0).values.clamp_max_(span).tolist()
                    offsets = (offsets + span).clamp_(0, 2 * span - 1)
            encoder.register_buffer(
                "relative_offsets",
                offsets.to(self.device_config.device),
                persistent=False,
            )

        def get_rel_pos(hidden_states, query_states=None, relative_pos=None):
            if not encoder.relative_attention:
                return None
            n = PACKED_SEQUENCES.get().max_length
            center = encoder.relative_offsets.numel() // 2
            offsets = encoder.relative_offsets[center + 1 - n : center + n]
            if direct:
                r = radii[n - 1]
                rows = slice(span - r, min(span + r + 1, 2 * span))
                return (offsets - rows.start).unfold(0, n, 1).flip([-1]), rows
            return offsets.unfold(0, n, 1).flip([-1])

        encoder.get_rel_pos = get_rel_pos
        encoder.get_attention_mask = lambda mask: mask[:, :1].bool()
        for layer in encoder.layer:
            attn = layer.attention.self
            if v1:
                for bias in (attn.q_bias, attn.v_bias):
                    bias.data = bias.data.to(dtype=self.model_config.dtype)
                if attn.talking_head:
                    for proj in (attn.head_logits_proj, attn.head_weights_proj):
                        proj.register_forward_pre_hook(lambda _, xs: xs[0].contiguous())
            if direct:
                attn.scaling = (3 * attn.attention_head_size) ** -0.5
                attn.forward = partial(_packed_sdpa, attn, v1)
            else:
                attn.forward = partial(_grouped_hf, attn.forward)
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
