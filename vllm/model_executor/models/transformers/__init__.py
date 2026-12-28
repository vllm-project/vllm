# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2024 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Wrapper around `transformers` models."""

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.models.transformers.causal import CausalMixin
from vllm.model_executor.models.transformers.fusers.attention import (
    VLLM_ATTN_ATTR,
    VLLM_ATTN_IMPL,
    VLLM_MM_ENCODER_ATTN_IMPL,
)
from vllm.model_executor.models.transformers.legacy import LegacyMixin
from vllm.model_executor.models.transformers.moe import MoEMixin
from vllm.model_executor.models.transformers.mtp import MTPMixin
from vllm.model_executor.models.transformers.multimodal import (
    MultiModalDummyInputsBuilder,
    MultiModalMixin,
    MultiModalProcessingInfo,
    MultiModalProcessor,
)
from vllm.model_executor.models.transformers.pooling import (
    EmbeddingMixin,
    SequenceClassificationMixin,
)
from vllm.model_executor.models.transformers.transcription import (
    TranscriptionMixin,
)
from vllm.models.deepseek_v4.attention import CompressedAttention
from vllm.multimodal import MULTIMODAL_REGISTRY

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention import Attention


def check_sinks(
    module: "torch.nn.Module",
    self_attn: "Attention | MLAAttention | CompressedAttention",
    s_aux: "torch.Tensor | None",
):
    """Fail loudly if the model applies a sink the attention layer will not.

    Only the attention impl can fold a sink into the softmax denominator, so a sink
    that never reached `Attention` is dropped and every softmax is subtly wrong.
    """
    if s_aux is None or getattr(self_attn, "has_sink", False):
        return
    raise ValueError(
        f"{type(module).__name__} applies attention sinks, but they were not passed "
        f"to {type(self_attn).__name__}, so the output would be wrong. Either the "
        "Transformers modeling backend could not find the parameter holding them, or "
        "vLLM does not support sinks for this kind of attention. Please open an issue "
        "at https://github.com/vllm-project/vllm/issues/new"
    )


def vllm_attention_forward(
    # Transformers args
    module: "torch.nn.Module",
    query: "torch.Tensor",
    key: "torch.Tensor",
    value: "torch.Tensor",
    attention_mask: "torch.Tensor",
    **kwargs,
):
    self_attn = getattr(module, VLLM_ATTN_ATTR)
    if isinstance(self_attn, MLAAttention):
        return vllm_mla_attention_forward(
            module, query, key, value, attention_mask, **kwargs
        )
    if isinstance(self_attn, CompressedAttention):
        return vllm_compressed_attention_forward(
            module, query, key, value, attention_mask, **kwargs
        )
    check_sinks(module, self_attn, kwargs.get("s_aux"))
    num_tokens, head_dim_qk = query.shape[-2:]
    head_dim_v = value.shape[-1]
    query, key, value = (x.transpose(1, 2) for x in (query, key, value))
    query, key, value = (x.reshape(num_tokens, -1) for x in (query, key, value))
    # Pad `value` up to the query/key head size when it is smaller (expanded
    # MLA). A larger last dim just means `value` isn't split per head, e.g.
    # packed grouped/multi-query projections, and needs no padding.
    pad_value = head_dim_v < head_dim_qk
    if pad_value:
        value = F.pad(value.view(-1, head_dim_v), (0, head_dim_qk - head_dim_v))
        value = value.reshape(num_tokens, -1)
    attn_output = self_attn.forward(query, key, value)
    # [batch=1, num_tokens, heads, head_dim], as the eager interface returns. The
    # query has another number of heads if `q_proj` has its own TP size.
    attn_output = attn_output.view(1, num_tokens, -1, head_dim_qk)
    if pad_value:
        attn_output = attn_output[..., :head_dim_v].contiguous()
    return attn_output, None


def vllm_mla_attention_forward(
    # Transformers args
    module: "torch.nn.Module",
    query: "torch.Tensor",
    kv_c_normed: "torch.Tensor",
    k_pe: "torch.Tensor",
    attention_mask: "torch.Tensor",
    **kwargs,
):
    self_attn = getattr(module, VLLM_ATTN_ATTR)
    check_sinks(module, self_attn, kwargs.get("s_aux"))
    # [batch=1, heads, num_tokens, qk_head_dim] -> [num_tokens, heads, qk_head_dim]
    query = query.transpose(1, 2).flatten(0, 1)
    num_tokens, num_heads = query.shape[:2]
    # [batch=1, num_tokens, kv_lora_rank] -> [num_tokens, kv_lora_rank]
    kv_c_normed = kv_c_normed.reshape(-1, kv_c_normed.shape[-1])
    # [batch=1, heads=1, num_tokens, qk_rope] -> [num_tokens, 1, qk_rope]
    k_pe = k_pe.reshape(-1, 1, k_pe.shape[-1])
    attn_output = self_attn.forward(
        query,
        kv_c_normed,
        k_pe,
        output_shape=(num_tokens, num_heads * self_attn.v_head_dim),
    )
    # [batch=1, num_tokens, heads, v_head_dim], as the eager interface returns
    return attn_output.view(1, num_tokens, num_heads, self_attn.v_head_dim), None


def vllm_compressed_attention_forward(
    # Transformers args
    module: "torch.nn.Module",
    query: "torch.Tensor",
    key: "torch.Tensor",
    value: "torch.Tensor",
    attention_mask: "torch.Tensor",
    **kwargs,
):
    self_attn = getattr(module, VLLM_ATTN_ATTR)
    check_sinks(module, self_attn, kwargs.get("s_aux"))
    if query.shape[1] != self_attn.n_local_heads:
        raise ValueError(
            f"{type(module).__name__} passes {query.shape[1]} query heads, but each "
            f"tensor parallel rank has {self_attn.n_local_heads}. The tensor parallel "
            "plan of the model needs to shard them."
        )
    if key is not value:
        raise ValueError(
            f"{type(module).__name__} has compressed KV states, for which vLLM caches "
            "one tensor as key and value, but it passes two."
        )
    # [batch=1, heads, num_tokens, head_dim] -> [num_tokens, heads, head_dim]
    query = query.transpose(1, 2).flatten(0, 1)
    # [batch=1, heads=1, num_tokens, head_dim] -> [num_tokens, head_dim]
    kv = key.reshape(-1, key.shape[-1])
    return self_attn.attend(query, kv)[None], None


def vllm_mm_encoder_attention_forward(
    # Transformers args
    module: "torch.nn.Module",
    query: "torch.Tensor",
    key: "torch.Tensor",
    value: "torch.Tensor",
    attention_mask: "torch.Tensor",
    cu_seq_lens_q: "torch.Tensor",
    max_length_q: int,
    **kwargs,
):
    """Variable-length attention for encoders that batch images by `cu_seqlens`."""
    query, key, value = (x.transpose(1, 2) for x in (query, key, value))
    attn_output = getattr(module, VLLM_ATTN_ATTR)(
        query,
        key,
        value,
        cu_seqlens=cu_seq_lens_q,
        max_seqlen=torch.tensor(max_length_q, dtype=torch.int32),
    )
    return attn_output, None


ALL_ATTENTION_FUNCTIONS.register(VLLM_ATTN_IMPL, vllm_attention_forward)
ALL_ATTENTION_FUNCTIONS.register(
    VLLM_MM_ENCODER_ATTN_IMPL, vllm_mm_encoder_attention_forward
)


# Text only models
class TransformersForCausalLM(CausalMixin): ...


class TransformersMoEForCausalLM(MoEMixin, CausalMixin): ...


# Multi-token prediction draft models
class TransformersForMTP(MTPMixin): ...


class TransformersMoEForMTP(MoEMixin, MTPMixin): ...


# Multimodal models
@MULTIMODAL_REGISTRY.register_processor(
    MultiModalProcessor,
    info=MultiModalProcessingInfo,
    dummy_inputs=MultiModalDummyInputsBuilder,
)
class TransformersMultiModalForCausalLM(MultiModalMixin, CausalMixin): ...


@MULTIMODAL_REGISTRY.register_processor(
    MultiModalProcessor,
    info=MultiModalProcessingInfo,
    dummy_inputs=MultiModalDummyInputsBuilder,
)
class TransformersMultiModalForTranscription(
    TranscriptionMixin, MultiModalMixin, CausalMixin
): ...


@MULTIMODAL_REGISTRY.register_processor(
    MultiModalProcessor,
    info=MultiModalProcessingInfo,
    dummy_inputs=MultiModalDummyInputsBuilder,
)
class TransformersMultiModalMoEForCausalLM(MoEMixin, MultiModalMixin, CausalMixin): ...


# Embedding models
class TransformersEmbeddingModel(EmbeddingMixin, LegacyMixin): ...


class TransformersMoEEmbeddingModel(EmbeddingMixin, MoEMixin): ...


@MULTIMODAL_REGISTRY.register_processor(
    MultiModalProcessor,
    info=MultiModalProcessingInfo,
    dummy_inputs=MultiModalDummyInputsBuilder,
)
class TransformersMultiModalEmbeddingModel(EmbeddingMixin, MultiModalMixin): ...


# Sequence classification models
class TransformersForSequenceClassification(
    SequenceClassificationMixin, LegacyMixin
): ...


class TransformersMoEForSequenceClassification(
    SequenceClassificationMixin, MoEMixin
): ...


@MULTIMODAL_REGISTRY.register_processor(
    MultiModalProcessor,
    info=MultiModalProcessingInfo,
    dummy_inputs=MultiModalDummyInputsBuilder,
)
class TransformersMultiModalForSequenceClassification(
    SequenceClassificationMixin, MultiModalMixin
): ...


def __getattr__(name: str):
    """Handle imports of non-existent classes with a helpful error message."""
    if name not in globals():
        raise AttributeError(
            "The Transformers modeling backend does not currently have a class to "
            f"handle the requested model type: {name}. Please open an issue at "
            "https://github.com/vllm-project/vllm/issues/new"
        )
    return globals()[name]
