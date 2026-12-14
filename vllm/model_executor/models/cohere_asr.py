# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import Any, ClassVar, cast

import numpy as np
import regex as re
import torch
import torch.nn.functional as F
from torch import nn
from transformers import BatchFeature, PreTrainedConfig

from vllm import _custom_ops as ops
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, ModelConfig, SpeechToTextConfig, VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.inputs import MultiModalDataDict, PromptType, TokensPrompt
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul, get_act_fn
from vllm.model_executor.layers.attention import (
    Attention,
    CrossAttention,
)
from vllm.model_executor.layers.attention.mm_encoder_attention import (
    MMEncoderAttention,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import (
    AudioProcessorItems,
    MultiModalDataItems,
    MultiModalDataParser,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseProcessingInfo,
    EncDecMultiModalProcessor,
    ProcessorInputs,
    PromptReplacement,
    PromptUpdate,
    TimingContext,
)
from vllm.multimodal.processing.processor import (
    HFMultiModalInputs,
    MultiModalProcessingResult,
)
from vllm.renderers import TokenizeParams
from vllm.tokenizers import cached_tokenizer_from_config
from vllm.transformers_utils.processors.cohere_asr import (
    INF_VAL,
    CohereASRFeatureExtractor,
    CohereASRProcessor,
    FilterbankFeatures,
)
from vllm.utils.collection_utils import is_list_of
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import (
    AttentionType,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.encoder_cudagraph_defs import (
    ENCODER_CUDAGRAPH_AXIS_KEYS_KWARG,
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphPathConfig,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)

from .interfaces import (
    MultiModalEmbeddings,
    SupportsEncoderCudaGraph,
    SupportsMultiModal,
    SupportsTranscription,
)
from .utils import AutoWeightsLoader, WeightsMapper, make_layers, maybe_prefix

logger = init_logger(__name__)

# From https://platform.openai.com/docs/guides/speech-to-text/supported-languages

ISO639_1_SUPPORTED_LANGS = {
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "it": "Italian",
    "nl": "Dutch",
    "pl": "Polish",
    "el": "Greek",
    "ar": "Arabic",
    "ko": "Korean",
    "ja": "Japanese",
    "vi": "Vietnamese",
    "zh": "Chinese",
}


def _resolve_prompt_slot(name: str, slot: Mapping[str, Any], value: str | None) -> str:
    """Value of one `prompt_slots` entry: the request's value, else the
    slot's `default`, else its `auto` value (e.g. the language token used
    for automatic language detection)."""
    if value is None:
        value = slot["default"]
    if value is None:
        if "auto" not in slot:
            raise ValueError(f"A value for {name} is required.")
        return slot["auto"]
    if value not in slot["values"]:
        raise ValueError(
            f"Unsupported {name}: {value!r}. Must be one of {list(slot['values'])}."
        )
    return value


def _finite_features(features: torch.Tensor) -> torch.Tensor:
    """Zero any non-finite log-mel feature. The version-2 encoder runs varlen
    attention over the clips of a batch packed together, and its tiles span
    clip boundaries: a key of another clip gets probability 0, but 0 * NaN is
    NaN, so one non-finite clip would corrupt its neighbours. Huge float
    samples overflow the spectrogram even when the audio is finite."""
    return torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def get_asr_arch_version(hf_config: PreTrainedConfig) -> int:
    """2 for Cohere ASR v2 checkpoints, which use the Transformers config
    (`model_type: cohere_asr_v2`), else 1."""
    return 2 if getattr(hf_config, "model_type", None) == "cohere_asr_v2" else 1


def _encoder_config(hf_config: PreTrainedConfig) -> Mapping[str, Any]:
    """The encoder section of the config: `encoder_config` in version 2,
    `encoder` in version 1."""
    if get_asr_arch_version(hf_config) == 2:
        return hf_config.encoder_config
    return hf_config.encoder


def _window_stride_s(hf_config: PreTrainedConfig) -> float:
    """Seconds between feature frames."""
    if get_asr_arch_version(hf_config) == 2:
        feature_extractor = hf_config.feature_extractor
        return feature_extractor["hop_length"] / feature_extractor["sampling_rate"]
    return hf_config.preprocessor["window_stride"]


_SUBSAMPLING_ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "silu": nn.SiLU,
    "relu": lambda: nn.ReLU(True),
}


class CohereASRAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        bias: bool = True,
        attn_type: AttentionType = AttentionType.DECODER,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.embed_dim = embed_dim
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        if self.total_num_heads >= tp_size:
            # Number of heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_heads % tp_size == 0
        else:
            # Number of heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_heads == 0
        self.num_kv_heads = max(1, self.total_num_heads // tp_size)
        self.head_dim = self.embed_dim // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.attn_type = attn_type

        if (self.head_dim * num_heads) != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: "
                f"{self.embed_dim} and `num_heads`: {num_heads})."
            )
        self.scaling = self.head_dim**-0.5

        self._init_qkv(embed_dim, bias, quant_config, prefix=prefix)

        self.out_projection = RowParallelLinear(
            input_size=embed_dim,
            output_size=embed_dim,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.out_projection",
        )
        if attn_type == AttentionType.ENCODER:
            raise NotImplementedError(
                "CohereASRAttention does not support Encoder Self-Attention yet."
            )

        elif self.attn_type == AttentionType.ENCODER_DECODER:
            self.attn = CrossAttention(
                self.num_heads,
                self.head_dim,
                self.scaling,
                num_kv_heads=self.num_kv_heads,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.attn",
                attn_type=self.attn_type,
            )
        else:  # AttentionType.DECODER (regular decoder self-attention)
            self.attn = Attention(
                self.num_heads,
                self.head_dim,
                self.scaling,
                num_kv_heads=self.num_kv_heads,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.attn",
                attn_type=self.attn_type,
            )

    def _init_qkv(
        self,
        embed_dim: int,
        bias: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        self.qkv_proj = QKVParallelLinear(
            hidden_size=embed_dim,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_heads,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        attn_output = self.attn(q, k, v)

        output, _ = self.out_projection(attn_output)

        return output


class CohereASRCrossAttention(CohereASRAttention):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        bias: bool = True,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__(
            embed_dim=embed_dim,
            num_heads=num_heads,
            bias=bias,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
            attn_type=AttentionType.ENCODER_DECODER,
        )

    def _init_qkv(
        self,
        embed_dim: int,
        bias: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        self.q_proj = ColumnParallelLinear(
            input_size=embed_dim,
            output_size=embed_dim,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.q_proj",
        )
        self.kv_proj = QKVParallelLinear(
            hidden_size=embed_dim,
            head_size=self.head_dim,
            total_num_heads=0,
            total_num_kv_heads=self.total_num_heads,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_proj",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q, _ = self.q_proj(hidden_states)

        # Encoder hidden states are only computed once during prefill phase.
        # Afterwards, the keys and values should be available in the kv-cache.
        if encoder_hidden_states is not None:
            kv, _ = self.kv_proj(encoder_hidden_states)
            k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
        else:
            k = v = None

        attn_output = self.attn(q, k, v)

        output, _ = self.out_projection(attn_output)

        return output


# ----- Decoder START -----
class CohereASRMLP(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        ffn_dim: int,
        act_fn: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()

        self.activation_fn = get_act_fn(act_fn)
        self.dense_in = ColumnParallelLinear(
            input_size=embed_dim,
            output_size=ffn_dim,
            quant_config=quant_config,
            prefix=f"{prefix}.fc1",
        )
        self.dense_out = RowParallelLinear(
            input_size=ffn_dim,
            output_size=embed_dim,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states, _ = self.dense_in(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states, _ = self.dense_out(hidden_states)
        return hidden_states


class FixedPositionalEncoding(nn.Module):
    """Fixed positional encoding (embedding layer) from sine and cosine functions
    of different frequencies according to https://arxiv.org/abs/1706.03762

    Args:
        hidden_size: size of the embeddings in the model, also known as d_model
        max_sequence_length: maximum allowed length of the input sequence

    """

    def __init__(self, hidden_size: int, max_sequence_length: int = 512) -> None:
        super().__init__()

        self._hidden_size = hidden_size
        self._max_sequence_length = max_sequence_length
        self._build_pos_enc(
            hidden_size=self._hidden_size, max_sequence_length=self._max_sequence_length
        )

    def _build_pos_enc(self, hidden_size: int, max_sequence_length: int) -> None:
        """Builds/replaces pre-computed positional encoding."""
        pos_enc = torch.zeros(max_sequence_length, hidden_size)
        position = torch.arange(0.0, max_sequence_length).unsqueeze(1)
        coef = -math.log(10000.0) / hidden_size
        div_term = torch.exp(coef * torch.arange(0.0, hidden_size, 2))
        pos_enc[:, 0::2] = torch.sin(position * div_term)
        pos_enc[:, 1::2] = torch.cos(position * div_term)
        pos_enc.div_(math.sqrt(hidden_size))
        self.register_buffer("pos_enc", pos_enc)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        embeddings = torch.embedding(self.pos_enc, position_ids)
        return embeddings


class CohereASRDecoderLayer(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config.transf_decoder["config_dict"]
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.hidden_dim = config.get("hidden_size")
        self.ffn_dim = config.get("inner_size")
        self.act_fn = config.get("hidden_act")
        self.num_heads = config.get("num_attention_heads")

        # self_attn
        self.layer_norm_1 = nn.LayerNorm(self.hidden_dim)
        self.first_sub_layer = CohereASRAttention(
            embed_dim=self.hidden_dim,
            num_heads=self.num_heads,
            attn_type=AttentionType.DECODER,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.first_sub_layer",
        )

        # cross attn to attend to encoder
        self.layer_norm_2 = nn.LayerNorm(self.hidden_dim)
        self.second_sub_layer = CohereASRCrossAttention(
            embed_dim=self.hidden_dim,
            num_heads=self.num_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.second_sub_layer",
        )

        self.layer_norm_3 = nn.LayerNorm(self.hidden_dim)
        self.third_sub_layer = CohereASRMLP(
            embed_dim=self.hidden_dim,
            ffn_dim=self.ffn_dim,
            act_fn=self.act_fn,
            quant_config=quant_config,
            prefix=f"{prefix}.third_sub_layer",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.layer_norm_1(hidden_states)
        hidden_states = self.first_sub_layer(hidden_states=hidden_states)

        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.layer_norm_2(hidden_states)
        hidden_states = self.second_sub_layer(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
        )

        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.layer_norm_3(hidden_states)
        hidden_states = self.third_sub_layer(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class TransformerEmbedding(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        max_target_positions: int,
        padding_idx: int,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_size, padding_idx)
        self.position_embedding = FixedPositionalEncoding(
            hidden_size=hidden_size,
            max_sequence_length=max_target_positions,
        )
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        inputs_embeds = self.token_embedding(input_ids)
        positions = self.position_embedding(positions)
        embeddings = inputs_embeds + positions
        embeddings = self.layer_norm(embeddings)
        return embeddings


@support_torch_compile(dynamic_arg_dims={"input_ids": 0, "positions": -1})
class CohereASRDecoder(nn.Module):
    bridge_bias: ClassVar[bool] = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.padding_idx = 2
        config_dict = config.transf_decoder["config_dict"]
        self.max_target_positions = config_dict.get("max_sequence_length")
        self.hidden_size = config_dict.get("hidden_size")
        self.num_decoder_layers = config_dict.get("num_layers")
        self.vocab_size = config.head["num_classes"]

        self.embedding = TransformerEmbedding(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            max_target_positions=self.max_target_positions,
            padding_idx=self.padding_idx,
        )

        self.start_layer, self.end_layer, self.layers = make_layers(
            self.num_decoder_layers,
            lambda prefix: CohereASRDecoderLayer(
                vllm_config=vllm_config, prefix=f"{prefix}.layers"
            ),
            prefix=f"{prefix}.layers",
        )
        self.final_layer_norm = (
            nn.LayerNorm(self.hidden_size)
            if config.transf_decoder.get("pre_ln_final_layer_norm", True)
            else nn.Identity()
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden_states = self.get_input_embeddings(input_ids, positions)
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
            )

        hidden_states = self.final_layer_norm(hidden_states)
        return hidden_states

    def get_input_embeddings(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        return self.embedding(input_ids, positions)


def _per_head_rms_norm(x: torch.Tensor, norm: RMSNorm, head_dim: int) -> torch.Tensor:
    x_by_head = x.view(*x.shape[:-1], x.shape[-1] // head_dim, head_dim)
    return norm(x_by_head).view(x.shape)


class CohereASRRotarySelfAttention(nn.Module):
    """Causal GQA self-attention with per-head QK RMSNorm before NeoX RoPE."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float,
        max_position: int,
        qk_norm_epsilon: float | None,
        bias: bool,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        if num_heads % tp_size != 0:
            raise ValueError(f"num_heads={num_heads} must divide by TP={tp_size}.")
        if num_kv_heads >= tp_size:
            assert num_kv_heads % tp_size == 0
        else:
            assert tp_size % num_kv_heads == 0
        self.head_dim = head_dim
        self.num_heads = num_heads // tp_size
        self.num_kv_heads = max(1, num_kv_heads // tp_size)
        self.q_size = self.num_heads * head_dim
        self.kv_size = self.num_kv_heads * head_dim

        self.qkv_proj = QKVParallelLinear(
            hidden_size=hidden_size,
            head_size=head_dim,
            total_num_heads=num_heads,
            total_num_kv_heads=num_kv_heads,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            input_size=num_heads * head_dim,
            output_size=hidden_size,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm: RMSNorm | None = None
        self.k_norm: RMSNorm | None = None
        if qk_norm_epsilon is not None:
            self.q_norm = RMSNorm(head_dim, eps=qk_norm_epsilon)
            self.k_norm = RMSNorm(head_dim, eps=qk_norm_epsilon)
        self.rotary_emb = get_rope(
            head_dim,
            max_position=max_position,
            is_neox_style=True,
            rope_parameters={"rope_type": "default", "rope_theta": rope_theta},
        )
        self.attn = Attention(
            self.num_heads,
            head_dim,
            head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            attn_type=AttentionType.DECODER,
        )

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.q_norm is not None and self.k_norm is not None:
            q = _per_head_rms_norm(q, self.q_norm, self.head_dim)
            k = _per_head_rms_norm(k, self.k_norm, self.head_dim)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class CohereASRQKNormCrossAttention(nn.Module):
    """Cross-attention with per-head QK RMSNorm and no positional encoding."""

    def __init__(
        self,
        *,
        hidden_size: int,
        encoder_hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        qk_norm_epsilon: float | None,
        bias: bool,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        if num_heads % tp_size != 0 or num_kv_heads % tp_size != 0:
            raise ValueError(
                f"Cross-attention heads ({num_heads}, {num_kv_heads}) must "
                f"divide by TP={tp_size}."
            )
        self.head_dim = head_dim
        self.num_heads = num_heads // tp_size
        self.num_kv_heads = num_kv_heads // tp_size
        self.kv_size = self.num_kv_heads * head_dim

        self.q_proj = ColumnParallelLinear(
            input_size=hidden_size,
            output_size=num_heads * head_dim,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.q_proj",
        )
        self.kv_proj = QKVParallelLinear(
            hidden_size=encoder_hidden_size,
            head_size=head_dim,
            total_num_heads=0,
            total_num_kv_heads=num_kv_heads,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_proj",
        )
        self.o_proj = RowParallelLinear(
            input_size=num_heads * head_dim,
            output_size=hidden_size,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm: RMSNorm | None = None
        self.k_norm: RMSNorm | None = None
        if qk_norm_epsilon is not None:
            self.q_norm = RMSNorm(head_dim, eps=qk_norm_epsilon)
            self.k_norm = RMSNorm(head_dim, eps=qk_norm_epsilon)
        self.attn = CrossAttention(
            self.num_heads,
            head_dim,
            head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            attn_type=AttentionType.ENCODER_DECODER,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
    ) -> torch.Tensor:
        q, _ = self.q_proj(hidden_states)
        if self.q_norm is not None:
            q = _per_head_rms_norm(q, self.q_norm, self.head_dim)

        # Encoder hidden states are only passed on the prefill step; afterwards
        # the cross-attention keys and values come from the KV cache.
        if encoder_hidden_states is not None:
            kv, _ = self.kv_proj(encoder_hidden_states)
            k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
            if self.k_norm is not None:
                k = _per_head_rms_norm(k, self.k_norm, self.head_dim)
        else:
            k = v = None

        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class CohereASRSwiGLUMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        bias: bool,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[ffn_hidden_size] * 2,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            input_size=ffn_hidden_size,
            output_size=hidden_size,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(hidden_states)
        hidden_states, _ = self.down_proj(self.act_fn(gate_up))
        return hidden_states


class CohereASRRotaryDecoderLayer(nn.Module):
    """Pre-RMSNorm self-attention, cross-attention and SwiGLU block.

    Both attentions apply QK-norm with the decoder norm epsilon. Cross-attention
    has as many key/value heads as query heads, with the self-attention head
    count, head size and bias setting.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        hidden_size = config.hidden_size
        norm_eps = config.rms_norm_eps
        num_heads = config.num_attention_heads
        head_dim = config.head_dim
        attention_bias = config.attention_bias

        self.self_norm = RMSNorm(hidden_size, eps=norm_eps)
        self.self_attention = CohereASRRotarySelfAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=head_dim,
            rope_theta=config.rope_parameters["rope_theta"],
            max_position=config.max_position_embeddings,
            qk_norm_epsilon=norm_eps,
            bias=attention_bias,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attention",
        )
        self.cross_norm = RMSNorm(hidden_size, eps=norm_eps)
        self.cross_attention = CohereASRQKNormCrossAttention(
            hidden_size=hidden_size,
            # The encoder output is bridged to the decoder width before
            # cross-attention (CohereASRModel.encoder_decoder_proj).
            encoder_hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            qk_norm_epsilon=norm_eps,
            bias=attention_bias,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.cross_attention",
        )
        self.ffn_norm = RMSNorm(hidden_size, eps=norm_eps)
        self.ffn = CohereASRSwiGLUMLP(
            hidden_size=hidden_size,
            ffn_hidden_size=config.intermediate_size,
            bias=config.mlp_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.ffn",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attention(
            positions, self.self_norm(hidden_states)
        )
        hidden_states = hidden_states + self.cross_attention(
            self.cross_norm(hidden_states), encoder_hidden_states
        )
        return hidden_states + self.ffn(self.ffn_norm(hidden_states))


class CohereASRTokenEmbedding(nn.Module):
    """Token-only embedding (no positional table); scale 1.0."""

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.token_embedding = VocabParallelEmbedding(vocab_size, hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.token_embedding(input_ids)


@support_torch_compile(dynamic_arg_dims={"input_ids": 0, "positions": -1})
class CohereASRRotaryDecoder(nn.Module):
    """Version-2 AED decoder: token-only embedding, rotary GQA self-attention,
    QK-norm cross-attention, SwiGLU, and a final RMSNorm."""

    # The encoder bridge has no bias.
    bridge_bias: ClassVar[bool] = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        self.vocab_size = vllm_config.model_config.get_vocab_size()
        self.tie_word_embeddings = config.tie_word_embeddings

        self.embedding = CohereASRTokenEmbedding(self.vocab_size, self.hidden_size)
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: CohereASRRotaryDecoderLayer(
                vllm_config=vllm_config, prefix=prefix
            ),
            prefix=f"{prefix}.layers",
        )
        self.final_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden_states = self.get_input_embeddings(input_ids, positions)
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                positions,
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
            )
        return self.final_norm(hidden_states)

    def get_input_embeddings(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        return self.embedding(input_ids)


# ----- Decoder END -----


# ----- Encoder START -----
class MaskedConvSequential(nn.Sequential):
    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        lengths_cpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.unsqueeze(1)  # (batch, 1, time, features)
        if lengths_cpu is not None:
            return self._forward_host_lengths(x, lengths, lengths_cpu)
        current_lengths = lengths.clone().float()
        mask = self._create_mask(x, current_lengths.long())

        # Process through each layer with mask propagation
        for layer in self:
            # Apply current mask before layer
            x = self.apply_channel_mask(x, mask)

            # Apply layer
            x = layer(x)

            # Update lengths for stride operations with proper padding
            if hasattr(layer, "stride") and layer.stride != (1, 1):
                if hasattr(layer, "_left_padding"):
                    padding = (
                        layer._left_padding,
                        layer._right_padding,
                    )  # CausalConv2D
                else:
                    padding = layer.padding
                current_lengths = self.calculate_conv_output_size(
                    current_lengths, layer.kernel_size[0], layer.stride[0], padding
                )
                mask = self._create_mask(x, current_lengths.long())

        # Final masking
        x = self.apply_channel_mask(x, mask)
        return x, current_lengths.long()

    def _forward_host_lengths(
        self, x: torch.Tensor, lengths: torch.Tensor, lengths_cpu: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`forward` with host-side lengths: the same output, cheaper.

        The layers run channels-last, where the padded frames of a clip are
        one contiguous block, zeroed in place instead of multiplied by a mask.
        Only layers that mix frames (time kernel > 1) need zeros at the
        padding; activations and 1x1 convolutions leave the valid frames as
        they are, so they are not masked before. The output is masked once.
        """
        x = x.contiguous(memory_format=torch.channels_last)
        current_lengths = lengths_cpu.clone().float()
        for layer in self:
            if isinstance(layer, nn.Conv2d):
                if layer.kernel_size[0] > 1:
                    self._zero_padding(x, current_lengths)
                x = self._conv_channels_last(layer, x)
            else:
                x = layer(x)
            if hasattr(layer, "stride") and layer.stride != (1, 1):
                if hasattr(layer, "_left_padding"):
                    padding = (layer._left_padding, layer._right_padding)
                else:
                    padding = layer.padding
                current_lengths = self.calculate_conv_output_size(
                    current_lengths, layer.kernel_size[0], layer.stride[0], padding
                )
        self._zero_padding(x, current_lengths)
        return x, self.output_lengths(lengths)

    @staticmethod
    def _conv_channels_last(layer: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        """`layer(x)` for channels-last `x`. The 1x1 and single-input-channel
        convolutions run as GEMMs with the bias in the GEMM epilogue, writing
        the channels-last output directly; the others run as is."""
        plain = layer.groups == 1 and layer.padding_mode == "zeros"
        if plain and layer.kernel_size == (1, 1) and layer.stride == (1, 1):
            # (batch, time, freq, C_in) is the channels-last memory of x.
            y = F.linear(x.permute(0, 2, 3, 1), layer.weight.flatten(1), layer.bias)
            return y.permute(0, 3, 1, 2)
        if plain and layer.in_channels == 1 and isinstance(layer.padding, tuple):
            batch, _, time, freq = x.shape
            (kt, kf), (st, sf) = layer.kernel_size, layer.stride
            (pt, pf), (dt, df) = layer.padding, layer.dilation
            out_t = (time + 2 * pt - dt * (kt - 1) - 1) // st + 1
            out_f = (freq + 2 * pf - df * (kf - 1) - 1) // sf + 1
            # With one input channel, channels-last is the contiguous layout.
            cols = F.unfold(
                x.contiguous(),
                layer.kernel_size,
                layer.dilation,
                layer.padding,
                layer.stride,
            )
            # 2-D, so the bias goes into the GEMM epilogue; K padded with zeros
            # to a multiple of 8 for an aligned GEMM kernel.
            weight = layer.weight.flatten(1)
            pad = -weight.shape[1] % 8
            cols = F.pad(cols.transpose(1, 2), (0, pad))
            cols = cols.view(batch * out_t * out_f, -1)
            y = F.linear(cols, F.pad(weight, (0, pad)), layer.bias)
            return y.view(batch, out_t, out_f, -1).permute(0, 3, 1, 2)
        return layer(x)

    @staticmethod
    def _zero_padding(x: torch.Tensor, lengths_cpu: torch.Tensor) -> None:
        """Zero the frames of `x` (batch, C, time, F) past each clip's
        host-side length."""
        time = x.shape[2]
        for i, length in enumerate(lengths_cpu.long().tolist()):
            if length < time:
                x[i, :, max(length, 0) :].zero_()

    def output_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        """The lengths `forward` returns, computed the same way without the
        input; used on host-side lengths."""
        current_lengths = lengths.clone().float()
        for layer in self:
            if hasattr(layer, "stride") and layer.stride != (1, 1):
                if hasattr(layer, "_left_padding"):
                    padding = (layer._left_padding, layer._right_padding)
                else:
                    padding = layer.padding
                current_lengths = self.calculate_conv_output_size(
                    current_lengths, layer.kernel_size[0], layer.stride[0], padding
                )
        return current_lengths.long()

    def _create_mask(self, tensor: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Create broadcastable mask from per-sample lengths.

        Returns a (B, 1, T, 1) mask that broadcasts over channels and
        features without materializing a full (B, C, T, F) tensor.
        """
        batch_size, channels, time, features = tensor.shape
        time_mask = torch.arange(time, device=tensor.device).expand(
            batch_size, time
        ) < lengths.unsqueeze(1)
        return time_mask.to(tensor.dtype).unsqueeze(1).unsqueeze(-1)

    def apply_channel_mask(
        self, tensor: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Apply mask in-place via broadcasting.

        tensor: (B, C, T, F),  mask: (B, 1, T, 1)
        """
        tensor.mul_(mask)
        return tensor

    def calculate_conv_output_size(
        self,
        input_size: torch.Tensor,
        kernel_size: int,
        stride: int,
        padding: tuple[int, int],
    ):
        """Calculate exact output size after convolution."""
        return (input_size + padding[0] + padding[1] - kernel_size) // stride + 1


class ConvSubsampling(nn.Module):
    def __init__(
        self,
        subsampling: str,
        subsampling_factor: int,
        feat_in: int,
        feat_out: int,
        conv_channels: int,
        subsampling_conv_chunking_factor: int = 1,
        activation: nn.Module | None = None,
        is_causal: bool = False,
    ) -> None:
        super().__init__()
        if activation is None:
            activation = nn.ReLU()

        if subsampling_factor % 2 != 0:
            raise ValueError("Sampling factor should be a multiply of 2!")
        self._sampling_num = int(math.log(subsampling_factor, 2))

        if (
            subsampling_conv_chunking_factor != -1
            and subsampling_conv_chunking_factor != 1
            and subsampling_conv_chunking_factor % 2 != 0
        ):
            raise ValueError(
                "subsampling_conv_chunking_factor should be -1, 1, or a power of 2"
            )

        in_channels = 1
        layers = []

        assert subsampling == "dw_striding"
        self._stride = 2
        self._kernel_size = 3
        self._ceil_mode = False

        assert not is_causal

        self._left_padding = (self._kernel_size - 1) // 2
        self._right_padding = (self._kernel_size - 1) // 2

        # Layer 1
        # [1, T, num_melspec] -> [conv_channels, T//2, num_melspec//2]
        layers.append(
            torch.nn.Conv2d(
                in_channels=in_channels,
                out_channels=conv_channels,
                kernel_size=self._kernel_size,
                stride=self._stride,
                padding=self._left_padding,
            )
        )
        in_channels = conv_channels
        layers.append(activation)

        for _ in range(self._sampling_num - 1):
            # [conv_channels, T//2^i, num_melspec//2^i] ->
            # [conv_channels, T//2^(i+1), num_melspec//2^(i+1)]
            # depthwise conv
            layers.append(
                torch.nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    kernel_size=self._kernel_size,
                    stride=self._stride,
                    padding=self._left_padding,
                    groups=in_channels,
                )
            )

            # [conv_channels, T//2^(i+1), num_melspec//2^(i+1)]
            # -> [conv_channels, T//2^(i+1), num_melspec//2^(i+1)]
            # pointwise conv
            layers.append(
                torch.nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=conv_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    groups=1,
                )
            )
            layers.append(activation)
            in_channels = conv_channels

        in_length = torch.tensor(feat_in, dtype=torch.float)
        out_length = self.calc_length(
            lengths=in_length,
            all_paddings=self._left_padding + self._right_padding,
            kernel_size=self._kernel_size,
            stride=self._stride,
            ceil_mode=self._ceil_mode,
            repeat_num=self._sampling_num,
        )

        # reshape:
        # [conv_channels, T//sub_factor, num_melspec//sub_factor]
        # -> [T//sub_factor, conv_channels * (num_melspec//sub_factor)]
        # mlp:
        # [T//sub_factor, conv_channels * (num_melspec//sub_factor)]
        # -> [T//sub_factor, feat_out]
        self.out = torch.nn.Linear(conv_channels * int(out_length), feat_out)
        self.conv2d_subsampling = True
        self.conv = MaskedConvSequential(*layers)

    def calc_length(
        self,
        lengths: torch.Tensor,
        all_paddings: int,
        kernel_size: int,
        stride: int,
        ceil_mode: bool,
        repeat_num: int = 1,
    ) -> torch.Tensor:
        """Calculates the output length of a Tensor passed
        through a convolution or max pooling layer"""
        add_pad: float = all_paddings - kernel_size
        one: float = 1.0
        for _ in range(repeat_num):
            lengths = torch.div(lengths.to(dtype=torch.float) + add_pad, stride) + one
            lengths = torch.ceil(lengths) if ceil_mode else torch.floor(lengths)
        return lengths.to(dtype=torch.int)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        lengths_cpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`lengths_cpu`: `lengths` on the host, if known (faster)."""
        x, lengths = self.conv(x, lengths, lengths_cpu)

        if self.conv2d_subsampling:
            b, c, t, f = x.size()
            x = self.out(x.transpose(1, 2).reshape(b, t, -1))
        # Transpose to Channel Last mode
        else:
            x = x.transpose(1, 2)

        return x, lengths

    def output_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        return self.conv.output_lengths(lengths)


class PositionalEncoding(torch.nn.Module):
    """Fixed sinusoidal positional encoding.

    Args:
        d_model (int): embedding dim
        xscale (bool): whether to scale the input by sqrt(d_model)

    """

    def __init__(self, d_model: int, xscale: float | None = None) -> None:
        super().__init__()
        self.d_model = d_model
        self.xscale = xscale

    def create_pe(self, positions: torch.Tensor, dtype: torch.dtype) -> None:
        pos_length = positions.size(0)
        pe = torch.zeros(pos_length, self.d_model, device=positions.device)
        div_term = torch.exp(
            torch.arange(
                0, self.d_model, 2, dtype=torch.float32, device=positions.device
            )
            * -(math.log(10000.0) / self.d_model)
        )
        pe[:, 0::2] = torch.sin(positions * div_term)
        pe[:, 1::2] = torch.cos(positions * div_term)
        pe = pe.unsqueeze(0).to(dtype)
        if hasattr(self, "pe"):
            self.pe = pe
        else:
            self.register_buffer("pe", pe, persistent=False)

    def forward(
        self, x: torch.Tensor, cache_len: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Adds positional encoding.

        Args:
            x (torch.Tensor): Input. Its shape is (batch, time, feature_size)
            cache_len (int): the size of the cache which is used to shift positions
        Returns:
            x+pos_emb (torch.Tensor): Its shape is (batch, time, feature_size)
            pos_emb (torch.Tensor): Its shape is (1, time, feature_size)

        """
        input_len = x.size(1) + cache_len
        if self.xscale:
            x = x * self.xscale
        pos_emb = self.pe[:, :input_len]
        x = x + pos_emb
        return x, pos_emb


class RelPositionalEncoding(PositionalEncoding):
    """Relative positional encoding for TransformerXL's layers
    See : Appendix B in https://arxiv.org/abs/1901.02860
    Args:
        d_model (int): embedding dim
        xscale (bool): whether to scale the input by sqrt(d_model)
    """

    def extend_pe(self, length: int, device: torch.device, dtype: torch.dtype) -> None:
        """Reset and extend the positional encodings if needed."""
        needed_size = 2 * length - 1
        if hasattr(self, "pe") and self.pe.size(1) >= needed_size:
            return
        positions = torch.arange(
            length - 1, -length, -1, dtype=torch.float32, device=device
        ).unsqueeze(1)
        self.create_pe(positions=positions, dtype=dtype)

    def forward(
        self, x: torch.Tensor, cache_len: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute positional encoding.

        Args:
            x (torch.Tensor): Input. Its shape is (batch, time, feature_size)
            cache_len (int): the size of the cache which is used to shift positions
        Returns:
            x (torch.Tensor): Its shape is (batch, time, feature_size)
            pos_emb (torch.Tensor): Its shape is (1, time, feature_size)

        """
        if self.xscale:
            x = x * self.xscale

        input_len = x.size(1) + cache_len
        center_pos = self.pe.size(1) // 2 + 1
        start_pos = center_pos - input_len
        end_pos = center_pos + input_len - 1
        pos_emb = self.pe[:, start_pos:end_pos]

        return x, pos_emb


class Swish(nn.SiLU):
    """Swish activation function introduced in 'https://arxiv.org/abs/1710.05941'
    Mathematically identical to SiLU. See note in nn.SiLU for references.
    """


class ConformerFeedForward(nn.Module):
    """feed-forward module of Conformer model.
    use_bias (bool): Apply bias to all Linear and Conv1d
        layers to improve activation flow and stabilize
        training of huge models.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        activation: nn.Module | None = None,
        use_bias: bool = True,
    ) -> None:
        super().__init__()
        if activation is None:
            activation = Swish()
        self.linear1 = nn.Linear(d_model, d_ff, bias=use_bias)
        self.activation = activation
        self.linear2 = nn.Linear(d_ff, d_model, bias=use_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.activation(x)
        x = self.linear2(x)
        return x


class CausalConv1D(nn.Conv1d):
    """A causal version of nn.Conv1d where each step would
    have limited access to locations on its right or left.
    All arguments are the same as nn.Conv1d except padding.

    If padding is set None, then paddings are set
    automatically to make it a causal convolution where
    each location would not see any steps on its right.

    If padding is set as a list (size of 2), then
    padding[0] would be used as left padding and
    padding[1] as right padding. It would make it possible
    to control the number of steps to be accessible on the
    right and left. This mode is not supported when
    stride > 1. padding[0]+padding[1] should be equal to
    (kernel_size - 1).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: str | int | list[int] | None = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        device=None,
        dtype=None,
    ) -> None:
        self._left_padding: int
        self._right_padding: int
        if padding is None:
            self._left_padding = kernel_size - 1
            self._right_padding = stride - 1
        else:
            if stride != 1 and padding != kernel_size - 1:
                raise ValueError("No striding allowed for non-symmetric convolutions!")
            if isinstance(padding, int):
                self._left_padding = padding
                self._right_padding = padding
            elif (
                isinstance(padding, list)
                and len(padding) == 2
                and padding[0] + padding[1] == kernel_size - 1
            ):
                self._left_padding = padding[0]
                self._right_padding = padding[1]
            else:
                raise ValueError(f"Invalid padding param: {padding}!")

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, pad=(self._left_padding, self._right_padding))
        return super().forward(x)


class ConformerConvolution(nn.Module):
    """The convolution module for the Conformer model.

    Args:
        d_model (int): hidden dimension
        kernel_size (int): kernel size for depthwise convolution
        pointwise_activation (str): name of the activation
            function to be used for the pointwise conv.
            Note that Conformer uses a special key `glu_`
            which is treated as the original default from
            the paper.
        use_bias (bool): Use bias in all Linear and Conv1d
            layers to improve activation flow and stabilize
            training of huge models. Defaults to True

    """

    def __init__(
        self,
        d_model: int,
        kernel_size: int,
        norm_type: str = "batch_norm",
        conv_context_size: int | list[int] | None = None,
        pointwise_activation: str = "glu_",
        use_bias: bool = True,
    ) -> None:
        super().__init__()
        assert (kernel_size - 1) % 2 == 0

        if conv_context_size is None:
            conv_context_size = (kernel_size - 1) // 2

        assert pointwise_activation == "glu_"
        dw_conv_input_dim = d_model

        self.pointwise_conv1 = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model * 2,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=use_bias,
        )

        self.depthwise_conv = CausalConv1D(
            in_channels=dw_conv_input_dim,
            out_channels=dw_conv_input_dim,
            kernel_size=kernel_size,
            stride=1,
            padding=conv_context_size,
            groups=dw_conv_input_dim,
            bias=use_bias,
        )

        assert norm_type == "batch_norm"
        self.batch_norm = nn.BatchNorm1d(dw_conv_input_dim)

        self.activation = Swish()
        self.pointwise_conv2 = nn.Conv1d(
            in_channels=dw_conv_input_dim,
            out_channels=d_model,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=use_bias,
        )

    def forward(
        self, x: torch.Tensor, pad_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.pointwise_conv1(x)

        x = nn.functional.glu(x, dim=1)

        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

        x = self.depthwise_conv(x)

        x = self.batch_norm(x)

        x = self.activation(x)
        x = self.pointwise_conv2(x)
        x = x.transpose(1, 2)
        return x

    def forward_packed(self, x: torch.Tensor, frames: "PackedFrames") -> torch.Tensor:
        """`x`: (n_valid, d_model) packed frames. Only the depthwise conv runs
        on the padded layout, with zeros at the padding."""
        x = F.linear(
            x, self.pointwise_conv1.weight.squeeze(-1), self.pointwise_conv1.bias
        )
        x = nn.functional.glu(x, dim=-1)
        conv = self.depthwise_conv
        # (batch, left + time + right, d) is (batch, d, 1, width) channels-last,
        # so the convolution reads and writes the packed-friendly layout as is.
        x = frames.unpack_padded(x, conv._left_padding, conv._right_padding)
        x = F.conv2d(
            x.transpose(1, 2).unsqueeze(2),
            conv.weight.unsqueeze(2),
            conv.bias,
            groups=conv.groups,
        )
        x = frames.pack(x.squeeze(2).transpose(1, 2))
        x = self.activation(self.batch_norm(x))
        return F.linear(
            x, self.pointwise_conv2.weight.squeeze(-1), self.pointwise_conv2.bias
        )


class CohereASRMultiHeadAttention(nn.Module):
    """Multi-Head Attention layer of Transformer.

    Args:
        n_head (int): number of heads
        n_feat (int): size of the features
        use_bias (bool): whether to remove bias in linear and conv layers

    """

    def __init__(
        self,
        n_head: int,
        n_feat: int,
        use_bias: bool = True,
    ) -> None:
        """Construct an MultiHeadedAttention object."""
        super().__init__()

        assert n_feat % n_head == 0
        self.d_k = n_feat // n_head
        self.s_d_k = math.sqrt(self.d_k)
        self.h = n_head
        self.linear_q = nn.Linear(n_feat, n_feat, bias=use_bias)
        self.linear_k = nn.Linear(n_feat, n_feat, bias=use_bias)
        self.linear_v = nn.Linear(n_feat, n_feat, bias=use_bias)
        self.linear_out = nn.Linear(n_feat, n_feat, bias=use_bias)

    def forward_qkv(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Transforms query, key and value.

        Args:
            query (torch.Tensor): (batch, time1, size)
            key (torch.Tensor): (batch, time2, size)
            value (torch.Tensor): (batch, time2, size)
        returns:
            q (torch.Tensor): (batch, head, time1, size)
            k (torch.Tensor): (batch, head, time2, size)
            v (torch.Tensor): (batch, head, time2, size)

        """
        n_batch = query.size(0)
        q = self.linear_q(query).view(n_batch, -1, self.h, self.d_k)
        k = self.linear_k(key).view(n_batch, -1, self.h, self.d_k)
        v = self.linear_v(value).view(n_batch, -1, self.h, self.d_k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        return q, k, v

    def forward_attention(
        self,
        value: torch.Tensor,
        scores: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute attention context vector.

        Args:
            value (torch.Tensor): (batch, time2, size)
            scores(torch.Tensor): (batch, time1, time2)
            mask(torch.Tensor): (batch, time1, time2)
        returns:
            value (torch.Tensor): transformed `value`
                (batch, time2, d_model) weighted by the
                attention scores

        """
        n_batch = value.size(0)
        if mask is not None:
            mask = mask.unsqueeze(1)  # (batch, 1, time1, time2)
            scores = scores.masked_fill(mask, -INF_VAL)
            attn = torch.softmax(scores, dim=-1).masked_fill(
                mask, 0.0
            )  # (batch, head, time1, time2)
        else:
            attn = torch.softmax(scores, dim=-1)  # (batch, head, time1, time2)

        x = torch.matmul(attn, value)  # (batch, head, time1, d_k)
        x = x.transpose(1, 2).reshape(
            n_batch, -1, self.h * self.d_k
        )  # (batch, time1, d_model)

        return self.linear_out(x)  # (batch, time1, d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None,
        pos_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute 'Scaled Dot Product Attention'.

        Args:
            query (torch.Tensor): (batch, time1, size)
            key (torch.Tensor): (batch, time2, size)
            value(torch.Tensor): (batch, time2, size)
            mask (torch.Tensor): (batch, time1, time2)
            pos_emb (torch.Tensor): optional relative position embeddings

        Returns:
            output (torch.Tensor): transformed `value`
                (batch, time1, d_model) weighted by the
                query dot key attention

        """
        q, k, v = self.forward_qkv(query, key, value)

        scores = torch.matmul(q, k.transpose(-2, -1)) / self.s_d_k
        return self.forward_attention(v, scores, mask)


class RelPositionMultiHeadAttention(CohereASRMultiHeadAttention):
    """Multi-Head Attention layer of Transformer-XL with
    support of relative positional encoding.
    Paper: https://arxiv.org/abs/1901.02860
    Args:
        n_head (int): number of heads
        n_feat (int): size of the features
        use_bias (bool): whether to apply bias in linear
            and conv layers of MultiHeadAttention
    """

    def __init__(
        self,
        n_head: int,
        n_feat: int,
        pos_bias_u: nn.Parameter | torch.Tensor | None,
        pos_bias_v: nn.Parameter | torch.Tensor | None,
        use_bias: bool = True,
    ) -> None:
        """Construct an RelPositionMultiHeadedAttention object."""
        super().__init__(
            n_head=n_head,
            n_feat=n_feat,
            use_bias=use_bias,
        )
        # linear transformation for positional encoding
        self.linear_pos = nn.Linear(n_feat, n_feat, bias=False)
        # these two learnable biases are used in matrix c and matrix d
        # as described in https://arxiv.org/abs/1901.02860 Section 3.3
        if pos_bias_u is None or pos_bias_v is None:
            self.pos_bias_u = nn.Parameter(
                torch.zeros(self.h, self.d_k), requires_grad=False
            )
            self.pos_bias_v = nn.Parameter(
                torch.zeros(self.h, self.d_k), requires_grad=False
            )
        else:
            self.pos_bias_u = pos_bias_u
            self.pos_bias_v = pos_bias_v

    def rel_shift(self, x: torch.Tensor) -> torch.Tensor:
        """Compute relative positional encoding.

        Args:
            x (torch.Tensor): (batch, nheads, time, 2*time-1)

        """
        b, h, qlen, pos_len = x.size()  # (b, h, t1, t2)
        # need to add a column of zeros on the left side of
        # last dimension to perform the relative shifting
        x = torch.nn.functional.pad(x, pad=(1, 0))  # (b, h, t1, t2+1)
        x = x.view(b, h, -1, qlen)  # (b, h, t2+1, t1)
        # need to drop the first row
        x = x[:, :, 1:].view(b, h, qlen, pos_len)  # (b, h, t1, t2)
        return x

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None,
        pos_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute 'Scaled Dot Product Attention' with rel. positional encoding.

        Args:
            query (torch.Tensor): (batch, time1, size)
            key (torch.Tensor): (batch, time2, size)
            value(torch.Tensor): (batch, time2, size)
            mask (torch.Tensor): (batch, time1, time2)
            pos_emb (torch.Tensor): (batch, time1, size)

        Returns:
            output (torch.Tensor): transformed `value`
                (batch, time1, d_model) weighted by the
                query dot key attention

        """
        q, k, v = self.forward_qkv(query, key, value)
        q = q.transpose(1, 2)  # (batch, time1, head, d_k)

        assert pos_emb is not None
        n_batch_pos = pos_emb.size(0)
        p = self.linear_pos(pos_emb).view(n_batch_pos, -1, self.h, self.d_k)
        p = p.transpose(1, 2)  # (batch, head, time1, d_k)

        # (batch, head, time1, d_k)
        q_with_bias_u = (q + self.pos_bias_u).transpose(1, 2)
        # (batch, head, time1, d_k)
        q_with_bias_v = (q + self.pos_bias_v).transpose(1, 2)

        # compute attention score
        # first compute matrix a and matrix c
        # as described in https://arxiv.org/abs/1901.02860 Section 3.3
        # (batch, head, time1, time2)

        # compute matrix b and matrix d
        # (batch, head, time1, time2)
        matrix_bd = torch.matmul(q_with_bias_v, p.transpose(-2, -1))
        matrix_bd = self.rel_shift(matrix_bd)

        # drops extra elements in matrix_bd to match the key sequence length
        matrix_bd = matrix_bd[:, :, :, : k.size(-2)]
        batch, heads, query_len, key_len = matrix_bd.shape
        scale = 1.0 / self.s_d_k
        scores = torch.baddbmm(
            matrix_bd.flatten(0, 1),
            q_with_bias_u.flatten(0, 1),
            k.transpose(-2, -1).flatten(0, 1),
            beta=scale,
            alpha=scale,
        ).view(batch, heads, query_len, key_len)

        return self.forward_attention(v, scores, mask)


class ConformerLayer(torch.nn.Module):
    """A single block of the Conformer encoder.

    Args:
        d_model (int): input dimension of
            MultiheadAttentionMechanism and
            PositionwiseFeedForward
        d_ff (int): hidden dimension of
            PositionwiseFeedForward
        self_attention_model (str): type of the attention
            layer and positional encoding
        n_heads (int): number of heads for multi-head
            attention
        conv_kernel_size (int): kernel size for depthwise
            convolution in convolution module
        use_bias (bool): Apply bias to all Linear and
            Conv1d layers from each ConformerLayer to
            improve activation flow and stabilize training
            of huge models. Defaults to True.

    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        self_attention_model: str = "rel_pos",
        n_heads: int = 4,
        conv_kernel_size: int = 31,
        conv_norm_type: str = "batch_norm",
        conv_context_size: int | list[int] | None = None,
        pos_bias_u: nn.Parameter | torch.Tensor | None = None,
        pos_bias_v: nn.Parameter | torch.Tensor | None = None,
        att_context_size: list[int] | None = None,
        use_bias: bool = True,
    ) -> None:
        super().__init__()
        if att_context_size is None:
            att_context_size = [-1, -1]

        self.self_attention_model = self_attention_model
        self.fc_factor = 0.5

        # first feed forward module
        self.norm_feed_forward1 = nn.LayerNorm(d_model)
        self.feed_forward1 = ConformerFeedForward(
            d_model=d_model, d_ff=d_ff, use_bias=use_bias
        )

        # convolution module
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = ConformerConvolution(
            d_model=d_model,
            kernel_size=conv_kernel_size,
            norm_type=conv_norm_type,
            conv_context_size=conv_context_size,
            use_bias=use_bias,
        )

        # multi-headed self-attention module
        self.norm_self_att = nn.LayerNorm(d_model)

        assert self_attention_model == "rel_pos"

        self.self_attn = RelPositionMultiHeadAttention(
            n_head=n_heads,
            n_feat=d_model,
            pos_bias_u=pos_bias_u,
            pos_bias_v=pos_bias_v,
            use_bias=use_bias,
        )

        # second feed forward module
        self.norm_feed_forward2 = nn.LayerNorm(d_model)
        self.feed_forward2 = ConformerFeedForward(
            d_model=d_model, d_ff=d_ff, use_bias=use_bias
        )

        self.norm_out = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        att_mask: torch.Tensor | None = None,
        pos_emb: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Args:
            x (torch.Tensor): input signals (B, T, d_model)
            att_mask (torch.Tensor): attention masks(B, T, T)
            pos_emb (torch.Tensor): (L, 1, d_model)
            pad_mask (torch.tensor): padding mask
        Returns:
            x (torch.Tensor): (B, T, d_model)

        """
        residual = x
        x = self.norm_feed_forward1(x)
        x = self.feed_forward1(x)
        residual = residual + x * self.fc_factor

        x = self.norm_self_att(residual)
        if self.self_attention_model == "rel_pos":
            x = self.self_attn(
                query=x,
                key=x,
                value=x,
                mask=att_mask,
                pos_emb=pos_emb,
            )
        elif self.self_attention_model == "rel_pos_local_attn":
            x = self.self_attn(
                query=x,
                key=x,
                value=x,
                pad_mask=pad_mask,
                pos_emb=pos_emb,
            )
        elif self.self_attention_model == "abs_pos":
            x = self.self_attn(query=x, key=x, value=x, mask=att_mask)
        else:
            x = None

        residual = residual + x

        x = self.norm_conv(residual)
        x = self.conv(x, pad_mask=pad_mask)
        residual = residual + x

        x = self.norm_feed_forward2(residual)
        x = self.feed_forward2(x)
        residual = residual + x * self.fc_factor

        x = self.norm_out(residual)

        return x


class SwiGLUFeedForward(nn.Module):
    """`down(SiLU(gate(x)) * up(x))` feed-forward block. The gate and up
    projections are one GEMM (`gate_up_proj`, loaded from `gate_proj` and
    `up_proj`), followed by the fused `SiluAndMul`."""

    def __init__(self, d_model: int, hidden_size: int, use_bias: bool) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            d_model,
            [hidden_size] * 2,
            bias=use_bias,
            return_bias=False,
            disable_tp=True,
        )
        # The encoder runs eagerly, so use the fused kernel.
        self.act_fn = SiluAndMul(enforce_enable=True)
        self.down_proj = nn.Linear(hidden_size, d_model, bias=use_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


def _valid_frame_index(
    lengths: torch.Tensor, starts: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """Host-side flat index of the valid frames of `rows`, in row order;
    row `r` starts at `starts[r]`."""
    row_lengths = lengths[rows].long().numpy()
    row_offsets = np.cumsum(row_lengths) - row_lengths
    # numpy, not torch: torch.repeat_interleave on CPU wakes every OpenMP
    # thread, and they spin after each call.
    index = np.arange(row_lengths.sum()) + np.repeat(
        starts[rows].long().numpy() - row_offsets, row_lengths
    )
    return torch.from_numpy(index)


class PackedFrames:
    """The valid frames of a right-padded `(batch, time, ...)` batch, packed
    as `(n_valid, ...)` in utterance order.

    The version-2 layers run on the packed frames, so padding costs no compute;
    only the depthwise convolution unpacks, with zeros at the padding.
    `lengths` are on the host, so building the index does not wait for the
    device.
    """

    def __init__(
        self, lengths: torch.Tensor, max_length: int, device: torch.device
    ) -> None:
        self.lengths = lengths
        self.batch = lengths.numel()
        self.time = max_length
        index = _valid_frame_index(
            lengths, torch.arange(self.batch) * max_length, torch.arange(self.batch)
        )
        self.index = async_tensor_h2d(index, device=device)
        self.positions = self.index % max_length
        self.cu_seqlens = async_tensor_h2d(
            F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0)), device=device
        )
        self.max_seqlen = lengths.max().to(torch.int32)
        # Built once per encoder call and shared by every layer.
        self._rope: dict[tuple, torch.Tensor] = {}
        self._padded_index: dict[tuple[int, int], torch.Tensor] = {}

    def rope_cos_sin_cache(
        self, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """The `(time, head_dim)` cos/sin cache of the rotary embedding
        kernel (cos in the first half, sin in the second) for positions
        `0 .. time - 1`; `positions` index it."""
        key = (head_dim, theta, device, dtype)
        if key not in self._rope:
            # Frequencies and the trigonometry are evaluated in fp32, then cast
            # to the activation dtype.
            inv_freq = 1.0 / (
                theta
                ** (
                    torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
                    / head_dim
                )
            )
            positions = torch.arange(self.time, device=device, dtype=torch.float32)
            freqs = torch.outer(positions, inv_freq)
            self._rope[key] = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype)
        return self._rope[key]

    def unpack_padded(self, x: torch.Tensor, left: int, right: int) -> torch.Tensor:
        """`x` (n_valid, d) as `(batch, left + time + right, d)`, zero at the
        padding and at the `left`/`right` margins."""
        width = left + self.time + right
        if (left, right) not in self._padded_index:
            row = torch.div(self.index, self.time, rounding_mode="floor")
            self._padded_index[(left, right)] = self.index + row * (left + right) + left
        out = x.new_zeros(self.batch * width, x.shape[-1])
        out.index_copy_(0, self._padded_index[(left, right)], x)
        return out.view(self.batch, width, x.shape[-1])

    def pack(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(self.batch * self.time, *x.shape[2:]).index_select(
            0, self.index
        )

    def unpack(self, x: torch.Tensor) -> torch.Tensor:
        out = x.new_zeros(self.batch * self.time, *x.shape[1:])
        out.index_copy_(0, self.index, x)
        return out.view(self.batch, self.time, *x.shape[1:])


class GridFrames(PackedFrames):
    """`PackedFrames` with device-side lengths, for CUDA graphs: the layers
    run on all `batch * time` frames, each row attending as two sequences
    (the clip, then its padding), and the padding is zeroed before the
    depthwise convolution. The valid frames match `PackedFrames`."""

    def __init__(self, lengths: torch.Tensor, max_length: int) -> None:
        self.lengths = lengths
        self.batch = lengths.numel()
        self.time = max_length
        steps = torch.arange(max_length, device=lengths.device)
        self.padding = (steps >= lengths.unsqueeze(1)).unsqueeze(-1)
        self.positions = steps.repeat(self.batch)
        starts = torch.arange(self.batch, device=lengths.device) * max_length
        bounds = torch.stack((starts, starts + lengths), 1).flatten()
        self.cu_seqlens = F.pad(bounds, (0, 1), value=self.batch * max_length).to(
            torch.int32
        )
        self.max_seqlen = torch.tensor(max_length, dtype=torch.int32)
        self._rope = {}

    def unpack_padded(self, x: torch.Tensor, left: int, right: int) -> torch.Tensor:
        x = x.view(self.batch, self.time, -1).masked_fill(self.padding, 0.0)
        return F.pad(x, (0, 0, left, right))

    def pack(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(self.batch * self.time, *x.shape[2:])

    def unpack(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(self.batch, self.time, *x.shape[1:])


_ROPE_MHA_BACKENDS = (
    AttentionBackendEnum.FLASH_ATTN,
    AttentionBackendEnum.ROCM_AITER_FA,
    AttentionBackendEnum.TRITON_ATTN,
    AttentionBackendEnum.TORCH_SDPA,
)


class RoPEMultiHeadAttention(nn.Module):
    """Full bidirectional encoder self-attention with split-half RoPE.

    Q/K are RMS-normalized per head before the rotation. Positions start at 0
    on the first post-subsampling frame. Attention runs varlen over the packed
    valid frames (see `PackedFrames`) with the `MMEncoderAttention` backend.
    """

    def __init__(
        self,
        n_head: int,
        n_feat: int,
        rope_theta: float,
        qkv_bias: bool,
        output_bias: bool,
        qk_norm_epsilon: float | None,
    ) -> None:
        super().__init__()
        if n_feat % n_head != 0:
            raise ValueError(f"n_feat={n_feat} must be divisible by n_head={n_head}.")
        self.h = n_head
        self.d_k = n_feat // n_head
        if self.d_k % 2 != 0:
            raise ValueError(f"RoPE requires an even head dim, got {self.d_k}.")
        # Loaded from ``linear_q``, ``linear_k`` and ``linear_v``.
        self.qkv_proj = QKVParallelLinear(
            n_feat,
            self.d_k,
            n_head,
            bias=qkv_bias,
            return_bias=False,
            disable_tp=True,
        )
        self.linear_out = nn.Linear(n_feat, n_feat, bias=output_bias)
        self.q_norm: nn.RMSNorm | None = None
        self.k_norm: nn.RMSNorm | None = None
        if qk_norm_epsilon is not None:
            self.q_norm = nn.RMSNorm(self.d_k, eps=qk_norm_epsilon)
            self.k_norm = nn.RMSNorm(self.d_k, eps=qk_norm_epsilon)
        self.rope_theta = float(rope_theta)
        self.attn = MMEncoderAttention(
            num_heads=self.h, head_size=self.d_k, scale=self.d_k**-0.5
        )
        if self.attn.attn_backend not in _ROPE_MHA_BACKENDS:
            raise ValueError(
                f"CohereASR encoder attention does not support the "
                f"{self.attn.attn_backend} multimodal encoder backend; use one "
                f"of {[b.name for b in _ROPE_MHA_BACKENDS]}."
            )

    def forward(self, x: torch.Tensor, frames: PackedFrames) -> torch.Tensor:
        """`x`: (n_valid, n_feat) packed frames."""
        n_valid = x.shape[0]
        shape = (n_valid, self.h, self.d_k)
        q, k, v = self.qkv_proj(x).view(n_valid, 3, self.h, self.d_k).unbind(1)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        else:
            q, k = q.contiguous(), k.contiguous()
        # Split-half (NeoX) rotation of q and k, in place.
        ops.rotary_embedding(
            frames.positions,
            q,
            k,
            self.d_k,
            frames.rope_cos_sin_cache(self.d_k, self.rope_theta, x.device, q.dtype),
            True,
        )

        out = self.attn(
            q.view(1, *shape),
            k.view(1, *shape),
            v.view(1, *shape),
            cu_seqlens=frames.cu_seqlens,
            max_seqlen=frames.max_seqlen,
        )
        return self.linear_out(out.reshape(n_valid, self.h * self.d_k))


class MacaronConformerLayer(nn.Module):
    """Offline Macaron Conformer layer of the version-2 encoder.

    RMSNorm pre-norms, two half-scaled SwiGLU branches, RoPE self-attention and
    the standard Conformer convolution module with BatchNorm. There is no
    per-layer output norm, so the layer output is the raw residual stream.
    """

    def __init__(
        self, encoder_config: Mapping[str, Any], conv_context_size: list[int]
    ) -> None:
        super().__init__()
        d_model = encoder_config["hidden_size"]
        ffn_hidden_size = encoder_config["intermediate_size"]
        ffn_bias = encoder_config["mlp_bias"]
        norm_eps = encoder_config["rms_norm_eps"]

        self.fc_factor = encoder_config["feed_forward_residual_scale"]

        self.norm_feed_forward1 = nn.RMSNorm(d_model, eps=norm_eps)
        self.feed_forward1 = SwiGLUFeedForward(
            d_model, ffn_hidden_size, use_bias=ffn_bias
        )

        self.norm_self_att = nn.RMSNorm(d_model, eps=norm_eps)
        self.self_attn = RoPEMultiHeadAttention(
            n_head=encoder_config["num_attention_heads"],
            n_feat=d_model,
            rope_theta=encoder_config["rope_parameters"]["rope_theta"],
            qkv_bias=encoder_config["attention_bias"],
            output_bias=encoder_config["attention_output_bias"],
            qk_norm_epsilon=norm_eps if encoder_config["qk_norm"] else None,
        )

        self.norm_conv = nn.RMSNorm(d_model, eps=norm_eps)
        self.conv = ConformerConvolution(
            d_model=d_model,
            kernel_size=encoder_config["conv_kernel_size"],
            norm_type="batch_norm",
            conv_context_size=conv_context_size,
            use_bias=encoder_config["convolution_bias"],
        )

        self.norm_feed_forward2 = nn.RMSNorm(d_model, eps=norm_eps)
        self.feed_forward2 = SwiGLUFeedForward(
            d_model, ffn_hidden_size, use_bias=ffn_bias
        )

    def forward(self, x: torch.Tensor, frames: PackedFrames) -> torch.Tensor:
        """`x`: (n_valid, d_model) packed frames."""
        residual = x
        x = self.feed_forward1(self.norm_feed_forward1(x))
        residual = residual + x * self.fc_factor

        x = self.self_attn(self.norm_self_att(residual), frames)
        residual = residual + x

        x = self.conv.forward_packed(self.norm_conv(residual), frames)
        residual = residual + x

        x = self.feed_forward2(self.norm_feed_forward2(residual))
        return residual + x * self.fc_factor


class ConformerEncoder(nn.Module):
    """The encoder for ASR model of Conformer.
    Based on this paper:
    'Conformer: Convolution-augmented Transformer for
    Speech Recognition' by Anmol Gulati et al.
    https://arxiv.org/abs/2005.08100
    """

    def __init__(self, *, vllm_config: VllmConfig):
        super().__init__()

        self.hf_config = vllm_config.model_config.hf_config
        self.arch_version = get_asr_arch_version(self.hf_config)

        if self.arch_version == 2:
            encoder_cfg = self.hf_config.encoder_config
            feat_in = encoder_cfg["num_mel_bins"]
            n_layers = encoder_cfg["num_hidden_layers"]
            d_model = encoder_cfg["hidden_size"]
            conv_kernel_size = encoder_cfg["conv_kernel_size"]
            subsampling_activation = encoder_cfg["subsampling_act"]
            # The version-2 architecture fixes the rest: depthwise-striding
            # subsampling, RoPE self-attention over the full context, a
            # symmetric convolution context, no input scaling and no output
            # projection.
            subsampling = "dw_striding"
            self_attention_model = "rope"
            feat_out = -1
            causal_downsampling = False
            att_context_size = None
            att_context_probs = None
            att_context_style = "regular"
            conv_context_size = None
            xscaling = False
        else:
            encoder_cfg = self.hf_config.encoder
            feat_in = encoder_cfg["feat_in"]
            n_layers = encoder_cfg["n_layers"]
            d_model = encoder_cfg["d_model"]
            n_heads = encoder_cfg["n_heads"]
            feat_out = encoder_cfg["feat_out"]
            causal_downsampling = encoder_cfg["causal_downsampling"]
            subsampling = encoder_cfg["subsampling"]
            self_attention_model = encoder_cfg["self_attention_model"]
            att_context_size = encoder_cfg["att_context_size"]
            att_context_probs = encoder_cfg.get("att_context_probs", None)
            att_context_style = encoder_cfg.get("att_context_style", "regular")
            xscaling = encoder_cfg["xscaling"]
            self.pos_emb_max_len = encoder_cfg["pos_emb_max_len"]
            ff_expansion_factor = encoder_cfg["ff_expansion_factor"]
            untie_biases = encoder_cfg["untie_biases"]
            conv_kernel_size = encoder_cfg["conv_kernel_size"]
            conv_norm_type = encoder_cfg["conv_norm_type"]
            conv_context_size = encoder_cfg["conv_context_size"]
            use_bias = encoder_cfg.get("use_bias", True)
            d_ff = d_model * ff_expansion_factor
            subsampling_activation = "relu"
        subsampling_factor = encoder_cfg["subsampling_factor"]
        subsampling_conv_channels = encoder_cfg["subsampling_conv_channels"]
        subsampling_conv_chunking_factor = encoder_cfg.get(
            "subsampling_conv_chunking_factor", 1
        )

        self.d_model = d_model
        self._feat_in = feat_in
        self.att_context_style = att_context_style
        self.subsampling_factor = subsampling_factor

        self.self_attention_model = self_attention_model

        # Setting up the att_context_size
        (
            _,
            self.att_context_size,
            _,
            self.conv_context_size,
        ) = self._calc_context_sizes(
            att_context_style=att_context_style,
            att_context_size=att_context_size,
            att_context_probs=att_context_probs,
            conv_context_size=conv_context_size,
            conv_kernel_size=conv_kernel_size,
        )

        self.xscale: float | None
        if xscaling:
            self.xscale = math.sqrt(d_model)
        else:
            self.xscale = None

        # Subsampling
        if subsampling_conv_channels == -1:
            subsampling_conv_channels = d_model
        assert subsampling and subsampling_factor > 1 and subsampling == "dw_striding"

        self.pre_encode = ConvSubsampling(
            subsampling=subsampling,
            subsampling_factor=subsampling_factor,
            feat_in=feat_in,
            feat_out=d_model,
            conv_channels=subsampling_conv_channels,
            subsampling_conv_chunking_factor=subsampling_conv_chunking_factor,
            activation=_SUBSAMPLING_ACTIVATIONS[subsampling_activation](),
            is_causal=causal_downsampling,
        )

        self._feat_out = d_model

        if self.arch_version == 2:
            # RoPE is applied inside attention, so there is no positional
            # encoding module; one RMSNorm follows the last layer.
            self.pos_enc: RelPositionalEncoding | None = None
            self.layers = nn.ModuleList(
                MacaronConformerLayer(encoder_cfg, self.conv_context_size)
                for _ in range(n_layers)
            )
            self.final_norm: nn.Module | None = nn.RMSNorm(
                d_model, eps=encoder_cfg["rms_norm_eps"]
            )
        else:
            self._init_v1_layers(
                d_model=d_model,
                d_ff=d_ff,
                n_layers=n_layers,
                n_heads=n_heads,
                self_attention_model=self_attention_model,
                untie_biases=untie_biases,
                conv_kernel_size=conv_kernel_size,
                conv_norm_type=conv_norm_type,
                use_bias=use_bias,
            )
            self.final_norm = None
            self.set_max_audio_length(self.pos_emb_max_len)

        if feat_out > 0 and feat_out != self._feat_out:
            self.out_proj = nn.Linear(self._feat_out, feat_out)
            self._feat_out = feat_out
        else:
            self.out_proj = None
            self._feat_out = d_model
        # Most padded post-subsampling frames (clips x longest clip) one
        # subsampling pass may hold; see _pre_encode_bounded. The scheduler
        # budgets real frames only, so without this a batch of short clips
        # padded to one long clip can need several times the memory profiled.
        # The memory profile runs as many of the longest clips as the encoder
        # budget holds, which is this cap.
        if self.arch_version == 2:
            feature_extractor = self.hf_config.feature_extractor
            sample_rate = feature_extractor["sampling_rate"]
            hop_length = feature_extractor["hop_length"]
            max_audio_clip_s = feature_extractor["max_audio_clip_s"]
        else:
            preprocessor = self.hf_config.preprocessor
            sample_rate = preprocessor["sample_rate"]
            hop_length = int(preprocessor["window_stride"] * sample_rate)
            max_audio_clip_s = self.hf_config.max_audio_clip_s
        max_clip_frames = math.ceil(
            int(max_audio_clip_s * sample_rate) // hop_length / subsampling_factor
        )
        budget = vllm_config.scheduler_config.max_num_encoder_input_tokens
        self.encoder_frame_cap = max(1, budget // max_clip_frames) * max_clip_frames

    def _init_v1_layers(
        self,
        *,
        d_model: int,
        d_ff: int,
        n_layers: int,
        n_heads: int,
        self_attention_model: str,
        untie_biases: bool,
        conv_kernel_size: int,
        conv_norm_type: str,
        use_bias: bool,
    ) -> None:
        # Biases for relative positional encoding
        if not untie_biases and self_attention_model == "rel_pos":
            d_head = d_model // n_heads
            # Register as buffers instead of parameters since they're not trainable
            # and need to respect dtype during weight loading
            self.register_buffer(
                "pos_bias_u", torch.zeros(n_heads, d_head), persistent=True
            )
            self.register_buffer(
                "pos_bias_v", torch.zeros(n_heads, d_head), persistent=True
            )
            pos_bias_u = self.pos_bias_u
            pos_bias_v = self.pos_bias_v
        else:
            pos_bias_u = None
            pos_bias_v = None

        # Positional encodings
        assert self_attention_model == "rel_pos"
        self.pos_enc = RelPositionalEncoding(
            d_model=d_model,
            xscale=self.xscale,
        )

        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            layer = ConformerLayer(
                d_model=d_model,
                d_ff=d_ff,
                self_attention_model=self_attention_model,
                n_heads=n_heads,
                conv_kernel_size=conv_kernel_size,
                conv_norm_type=conv_norm_type,
                conv_context_size=self.conv_context_size,
                pos_bias_u=pos_bias_u,
                pos_bias_v=pos_bias_v,
                att_context_size=self.att_context_size,
                use_bias=use_bias,
            )
            self.layers.append(layer)

    def set_max_audio_length(self, max_audio_length: int) -> None:
        """Sets maximum input length.
        Pre-calculates internal seq_range mask.

        Args:
            max_audio_length (int): New maximum sequence length.

        """
        if self.pos_enc is None:
            return
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        self.pos_enc.extend_pe(max_audio_length, device, dtype)

    def forward(
        self,
        audio_signal: torch.Tensor,
        length: torch.Tensor,
        length_cpu: torch.Tensor | None = None,
        packed_output: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if audio_signal.shape[-2] != self._feat_in:
            raise ValueError(
                f"audio_signal should have shape "
                f"(batch, {self._feat_in}, n_frame) but "
                f"got last dimension "
                f"{audio_signal.shape[-2]}."
            )

        return self.forward_internal(
            audio_signal,
            length,
            length_cpu=length_cpu,
            packed_output=packed_output,
        )

    def _pre_encode_bounded(
        self,
        x: torch.Tensor,
        length: torch.Tensor,
        length_cpu: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`pre_encode` on `x` (batch, time, feat), split into sub-batches of
        at most `encoder_frame_cap` padded output frames: its activations are
        the encoder's peak memory and grow with clips x longest clip. Clips go
        longest first and each sub-batch is trimmed to its longest clip. The mask
        applied before every convolution makes a clip's output independent of
        the other clips and of trailing padding, and padded output frames get
        the output bias, as in a single pass."""
        batch, time = x.shape[0], x.shape[1]
        out_time = int(self.pre_encode.output_lengths(torch.tensor([time]))[0])
        cap = self.encoder_frame_cap
        if batch <= 1 or batch * out_time <= cap:
            return self.pre_encode(x=x, lengths=length, lengths_cpu=length_cpu)
        if length_cpu is None:
            length_cpu = length.cpu()
        out_lengths = self.pre_encode.output_lengths(length_cpu).tolist()
        chunks: list[list[int]] = [[]]
        for i in sorted(range(batch), key=lambda i: -out_lengths[i]):
            if chunks[-1] and (len(chunks[-1]) + 1) * out_lengths[chunks[-1][0]] > cap:
                chunks.append([])
            chunks[-1].append(i)

        proj = self.pre_encode.out
        out = torch.empty(
            batch, out_time, proj.out_features, device=x.device, dtype=proj.weight.dtype
        )
        if proj.bias is None:
            out.zero_()
        else:
            out.copy_(proj.bias.expand_as(out))
        for chunk in chunks:
            rows = async_tensor_h2d(chunk, device=x.device, dtype=torch.long)
            chunk_x = x[:, : int(length_cpu[chunk[0]])].index_select(0, rows)
            chunk_out, _ = self.pre_encode(
                x=chunk_x,
                lengths=length.index_select(0, rows),
                lengths_cpu=length_cpu[chunk],
            )
            out[:, : chunk_out.shape[1]].index_copy_(0, rows, chunk_out)
        return out, self.pre_encode.output_lengths(length)

    def forward_internal(
        self,
        audio_signal: torch.Tensor,
        length: torch.Tensor | None = None,
        length_cpu: torch.Tensor | None = None,
        packed_output: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`length_cpu` is `length` on the host. With it, nothing here waits
        for the device; without it, the version-2 layers run on the padded
        frames (see `GridFrames`). `packed_output` (version 2 only) returns
        the valid frames as `(n_valid, d)` and their host-side lengths instead
        of the padded `(batch, d, time)` output and device-side lengths."""
        if packed_output and (self.arch_version != 2 or length_cpu is None):
            raise ValueError(
                "packed_output requires the version-2 encoder and length_cpu."
            )
        if length is None:
            length = audio_signal.new_full(
                (audio_signal.size(0),),
                audio_signal.size(-1),
                dtype=torch.int64,
                device=audio_signal.device,
            )

        cur_att_context_size = self.att_context_size
        audio_signal = torch.transpose(audio_signal, 1, 2)

        audio_signal, length = self._pre_encode_bounded(
            audio_signal, length, length_cpu
        )
        length = length.to(torch.int64)

        max_audio_length = audio_signal.size(1)

        padding_length = length

        if self.pos_enc is None:
            if self.xscale:
                audio_signal = audio_signal * self.xscale
            pos_emb = None
        else:
            audio_signal, pos_emb = self.pos_enc(x=audio_signal, cache_len=0)

        frames = None
        layer_kwargs: dict[str, Any]
        if self.arch_version == 2:
            if length_cpu is None:
                frames = GridFrames(length, max_audio_length)
            else:
                frames = PackedFrames(
                    self.pre_encode.output_lengths(length_cpu),
                    max_audio_length,
                    audio_signal.device,
                )
            audio_signal = frames.pack(audio_signal)
            layer_kwargs = {"frames": frames}
        else:
            pad_mask, att_mask = self._create_masks(
                att_context_size=cur_att_context_size,
                padding_length=padding_length,
                max_audio_length=max_audio_length,
                offset=None,
                device=audio_signal.device,
            )
            layer_kwargs = {
                "att_mask": att_mask,
                "pos_emb": pos_emb,
                "pad_mask": pad_mask,
            }

        for layer in self.layers:
            audio_signal = layer(x=audio_signal, **layer_kwargs)

        if self.final_norm is not None:
            audio_signal = self.final_norm(audio_signal)
        if frames is not None and not packed_output:
            audio_signal = frames.unpack(audio_signal)

        if self.out_proj is not None:
            audio_signal = self.out_proj(audio_signal)

        if packed_output:
            assert frames is not None
            return audio_signal, frames.lengths

        audio_signal = torch.transpose(audio_signal, 1, 2)
        length = length.to(dtype=torch.int64)

        return audio_signal, length

    def _create_masks(
        self,
        att_context_size: list[int],
        padding_length: torch.Tensor,
        max_audio_length: int,
        offset: torch.Tensor | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.self_attention_model != "rel_pos_local_attn":
            att_mask = torch.ones(
                1, max_audio_length, max_audio_length, dtype=torch.bool, device=device
            )

            if self.att_context_style == "regular":
                if att_context_size[0] >= 0:
                    att_mask = att_mask.triu(diagonal=-att_context_size[0])
                if att_context_size[1] >= 0:
                    att_mask = att_mask.tril(diagonal=att_context_size[1])
            elif self.att_context_style == "chunked_limited":
                # When right context is unlimited, just the
                # left side of masking needs to get updated
                if att_context_size[1] == -1:
                    if att_context_size[0] >= 0:
                        att_mask = att_mask.triu(diagonal=-att_context_size[0])
                else:
                    chunk_size = att_context_size[1] + 1
                    # left_chunks_num specifies the number
                    # of chunks to be visible by each chunk
                    # on the left side
                    if att_context_size[0] >= 0:
                        left_chunks_num = att_context_size[0] // chunk_size
                    else:
                        left_chunks_num = 10000

                    chunk_idx = torch.arange(
                        0, max_audio_length, dtype=torch.int, device=att_mask.device
                    )
                    chunk_idx = torch.div(chunk_idx, chunk_size, rounding_mode="trunc")
                    diff_chunks = chunk_idx.unsqueeze(1) - chunk_idx.unsqueeze(0)
                    chunked_limited_mask = torch.logical_and(
                        torch.le(diff_chunks, left_chunks_num), torch.ge(diff_chunks, 0)
                    )
                    att_mask = torch.logical_and(
                        att_mask, chunked_limited_mask.unsqueeze(0)
                    )
        else:
            att_mask = None

        # pad_mask is the masking to be used to ignore paddings
        pad_mask = torch.arange(0, max_audio_length, device=device).expand(
            padding_length.size(0), -1
        ) < padding_length.unsqueeze(-1)

        if offset is not None:
            pad_mask_off = torch.arange(0, max_audio_length, device=device).expand(
                padding_length.size(0), -1
            ) >= offset.unsqueeze(-1)
            pad_mask = pad_mask_off.logical_and(pad_mask)

        if att_mask is not None:
            # pad_mask_for_att_mask is the mask which helps to ignore paddings
            pad_mask_for_att_mask = pad_mask.unsqueeze(1).repeat(
                [1, max_audio_length, 1]
            )
            pad_mask_for_att_mask = torch.logical_and(
                pad_mask_for_att_mask, pad_mask_for_att_mask.transpose(1, 2)
            )
            # att_mask is the masking to be used by MHA
            # layers to ignore tokens not supposed to be
            # visible
            att_mask = att_mask[:, :max_audio_length, :max_audio_length]
            # paddings should also get ignored, so
            # pad_mask_for_att_mask is used to ignore their
            # corresponding scores
            att_mask = torch.logical_and(
                pad_mask_for_att_mask, att_mask.to(pad_mask_for_att_mask.device)
            )
            att_mask = ~att_mask

        pad_mask = ~pad_mask
        return pad_mask, att_mask

    def _calc_context_sizes(
        self,
        att_context_size: list[int] | list[list[int]] | None,
        att_context_probs: list[float] | None,
        att_context_style: str,
        conv_context_size: list[int] | str | None,
        conv_kernel_size: int,
    ) -> tuple[list[list[int]], list[int], list[float], list[int]]:
        # convert att_context_size to a standard list of lists
        if att_context_size:
            if is_list_of(att_context_size, int, check="all"):
                att_context_size_all = [att_context_size]
            elif is_list_of(att_context_size, list, check="all"):
                att_context_size_all = att_context_size
            else:
                raise ValueError("att_context_size cannot mix nested and flat values")
            for i, att_cs in enumerate(att_context_size_all):
                if att_context_style == "chunked_limited":
                    if att_cs[0] > 0 and att_cs[0] % (att_cs[1] + 1) > 0:
                        raise ValueError(
                            f"att_context_size[{i}][0] % "
                            f"(att_context_size[{i}][1]"
                            f" + 1) should be zero!"
                        )
                    if att_cs[1] < 0 and len(att_context_size_all) <= 1:
                        raise ValueError(
                            f"Right context "
                            f"(att_context_size[{i}][1])"
                            f" can not be unlimited for"
                            f" chunked_limited style!"
                        )
        else:
            att_context_size_all = [[-1, -1]]

        if att_context_probs:
            if len(att_context_probs) != len(att_context_size_all):
                raise ValueError(
                    "The size of the att_context_probs "
                    "should be the same as att_context_size."
                )
            att_context_probs = list(att_context_probs)
            if sum(att_context_probs) != 1:
                raise ValueError(
                    "The sum of numbers in "
                    "att_context_probs should be equal "
                    "to one to be a distribution."
                )
        else:
            att_context_probs = [1.0 / len(att_context_size_all)] * len(
                att_context_size_all
            )

        if conv_context_size is not None:
            if not isinstance(conv_context_size, list) and not isinstance(
                conv_context_size, str
            ):
                raise ValueError(
                    "Invalid conv_context_size! It should "
                    "be the string 'causal' or a list of "
                    "two integers."
                )
            if conv_context_size == "causal":
                conv_context_size = [conv_kernel_size - 1, 0]
            else:
                assert isinstance(conv_context_size, list)
                total = conv_context_size[0] + conv_context_size[1] + 1
                if total != conv_kernel_size:
                    raise ValueError(
                        f"Invalid conv_context_size: {self.conv_context_size}!"
                    )
        else:
            conv_context_size = [
                (conv_kernel_size - 1) // 2,
                (conv_kernel_size - 1) // 2,
            ]
        return (
            att_context_size_all,
            att_context_size_all[0],
            att_context_probs,
            conv_context_size,
        )


# ----- Encoder END -----


# This subclass is specific to vLLM in order for
# `_mark_composite_model` to target this module
class CohereASRProjector(nn.Linear):
    pass


_DECODER_CLASSES: dict[int, type[CohereASRDecoder | CohereASRRotaryDecoder]] = {
    1: CohereASRDecoder,
    2: CohereASRRotaryDecoder,
}


class CohereASRModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.encoder = ConformerEncoder(vllm_config=vllm_config)
        self.decoder = _DECODER_CLASSES[self.encoder.arch_version](
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "decoder"),
        )

        if self.encoder.d_model != self.decoder.hidden_size:
            self.encoder_decoder_proj = CohereASRProjector(
                self.encoder.d_model,
                self.decoder.hidden_size,
                bias=self.decoder.bridge_bias,
            )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        encoder_outputs: list[torch.Tensor],
    ) -> torch.Tensor:
        enc_states = torch.cat(encoder_outputs, dim=0) if len(encoder_outputs) else None
        decoder_outputs = self.decoder(
            input_ids=input_ids,
            positions=positions,
            encoder_hidden_states=enc_states,
        )

        return decoder_outputs

    def get_encoder_outputs(
        self,
        input_features: torch.Tensor | list[torch.Tensor] | None,
        seq_lens: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if input_features is None:
            return None

        if isinstance(input_features, torch.Tensor):
            assert seq_lens is not None
            # Host-side lengths keep the encoder free of device-to-host syncs;
            # device-side ones are copied back (a sync) for callers that only
            # have those.
            if seq_lens.device.type == "cpu":
                seq_lens_cpu = seq_lens
                seq_lens = async_tensor_h2d(seq_lens, device=input_features.device)
            else:
                seq_lens_cpu = seq_lens.cpu()
            if self.encoder.arch_version == 2:
                out, encoder_output_length = self.encoder(
                    input_features,
                    length=seq_lens,
                    length_cpu=seq_lens_cpu,
                    packed_output=True,
                )  # n_valid x D
                if hasattr(self, "encoder_decoder_proj"):
                    out = self.encoder_decoder_proj(out)
                return list(out.split(encoder_output_length.tolist()))

            out, _ = self.encoder(
                input_features, length=seq_lens, length_cpu=seq_lens_cpu
            )  # B x D x T
            out = out.permute(0, 2, 1)

            if hasattr(self, "encoder_decoder_proj"):
                out = self.encoder_decoder_proj(out)

            # Convert padded tensor to packed
            output_lengths = self.encoder.pre_encode.output_lengths(seq_lens_cpu)
            return [
                feat[:feat_len, :]
                for feat, feat_len in zip(out, output_lengths.tolist())
            ]
        else:
            raise NotImplementedError("List input_features not supported")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".first_sub_layer.qkv_proj", ".first_sub_layer.query_net", "q"),
            (".first_sub_layer.qkv_proj", ".first_sub_layer.key_net", "k"),
            (".first_sub_layer.qkv_proj", ".first_sub_layer.value_net", "v"),
            (".second_sub_layer.kv_proj", ".second_sub_layer.key_net", "k"),
            (".second_sub_layer.kv_proj", ".second_sub_layer.value_net", "v"),
            # Version-2 decoder.
            (".self_attention.qkv_proj", ".self_attention.q_proj", "q"),
            (".self_attention.qkv_proj", ".self_attention.k_proj", "k"),
            (".self_attention.qkv_proj", ".self_attention.v_proj", "v"),
            (".cross_attention.kv_proj", ".cross_attention.k_proj", "k"),
            (".cross_attention.kv_proj", ".cross_attention.v_proj", "v"),
            (".ffn.gate_up_proj", ".ffn.gate_proj", 0),
            (".ffn.gate_up_proj", ".ffn.up_proj", 1),
        ]
        encoder = getattr(self, "encoder", None)
        if getattr(encoder, "arch_version", None) == 2:
            # Version-2 encoder layers fuse these projections.
            stacked_params_mapping += [
                (".self_attn.qkv_proj", ".self_attn.linear_q", "q"),
                (".self_attn.qkv_proj", ".self_attn.linear_k", "k"),
                (".self_attn.qkv_proj", ".self_attn.linear_v", "v"),
                (".feed_forward1.gate_up_proj", ".feed_forward1.gate_proj", 0),
                (".feed_forward1.gate_up_proj", ".feed_forward1.up_proj", 1),
                (".feed_forward2.gate_up_proj", ".feed_forward2.gate_proj", 0),
                (".feed_forward2.gate_up_proj", ".feed_forward2.up_proj", 1),
            ]
        params_dict = dict(self.named_parameters())
        buffers_dict = dict(self.named_buffers())
        params_dict.update(buffers_dict)

        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                # if name.endswith(".bias") and name not in params_dict:
                #     continue

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue

                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)

                weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class CohereASRProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> PreTrainedConfig:
        return self.ctx.get_hf_config()

    def get_default_tok_params(self) -> TokenizeParams:
        # Special tokens should be provided by the user based on the
        # task and language of their request. Also needed to avoid
        # appending an EOS token to the prompt which disrupts generation.
        return super().get_default_tok_params().with_kwargs(add_special_tokens=False)

    def get_hf_processor(self, **kwargs: object) -> CohereASRProcessor:
        if not hasattr(self, "_cached_hf_processor"):
            hf_config = self.get_hf_config()
            if get_asr_arch_version(hf_config) == 2:
                feature_extractor = self._v2_feature_extractor(
                    hf_config.feature_extractor
                )
            else:
                feature_extractor = self._v1_feature_extractor(hf_config)

            tokenizer = self.ctx.tokenizer
            self._cached_hf_processor = CohereASRProcessor(
                feature_extractor=feature_extractor,
                tokenizer=tokenizer,
            )
        return self._cached_hf_processor

    @staticmethod
    def _v2_feature_extractor(config: Mapping[str, Any]) -> CohereASRFeatureExtractor:
        return CohereASRFeatureExtractor(
            feature_size=config["feature_size"],
            sampling_rate=config["sampling_rate"],
            padding_value=config["padding_value"],
            max_duration=config["max_audio_clip_s"],
            n_window_size=config["win_length"],
            n_window_stride=config["hop_length"],
            n_fft=config["n_fft"],
            preemph=config["preemphasis"],
            dither=config["dither"],
            # The version-2 feature extractor doesn't pad the frame count.
            pad_to=0,
        )

    @staticmethod
    def _v1_feature_extractor(hf_config: PreTrainedConfig) -> CohereASRFeatureExtractor:
        preproc = hf_config.preprocessor

        sample_rate = preproc.get("sample_rate", 16000)
        window_size = preproc.get("window_size", 0.02)
        window_stride = preproc.get("window_stride", 0.01)

        return CohereASRFeatureExtractor(
            feature_size=preproc.get("features", 64),
            sampling_rate=sample_rate,
            padding_value=preproc.get("pad_value", 0.0),
            max_duration=hf_config.max_audio_clip_s,
            n_window_size=int(window_size * sample_rate),
            n_window_stride=int(window_stride * sample_rate),
            window=preproc.get("window", "hann"),
            normalize=preproc.get("normalize", "per_feature"),
            n_fft=preproc.get("n_fft", None),
            preemph=preproc.get("preemph", 0.97),
            lowfreq=preproc.get("lowfreq", 0),
            highfreq=preproc.get("highfreq", None),
            log=preproc.get("log", True),
            log_zero_guard_type=preproc.get("log_zero_guard_type", "add"),
            log_zero_guard_value=preproc.get("log_zero_guard_value", 2**-24),
            dither=preproc.get("dither", 1e-05),
            pad_to=preproc.get("pad_to", 16),
            frame_splicing=preproc.get("frame_splicing", 1),
            exact_pad=preproc.get("exact_pad", False),
            mag_power=preproc.get("mag_power", 2.0),
            mel_norm=preproc.get("mel_norm", "slaney"),
            stft_exact_pad=preproc.get("stft_exact_pad", False),
            stft_conv=preproc.get("stft_conv", False),
            device="cpu",
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": 1}

    def get_data_parser(self) -> MultiModalDataParser:
        feature_extractor = self.get_feature_extractor()
        return MultiModalDataParser(target_sr=feature_extractor.sampling_rate)

    def get_feature_extractor(self, **kwargs: object) -> CohereASRFeatureExtractor:
        hf_processor = self.get_hf_processor(**kwargs)
        feature_extractor = hf_processor.feature_extractor
        assert isinstance(feature_extractor, CohereASRFeatureExtractor)
        return feature_extractor

    def get_num_audio_tokens(self, num_samples: int) -> int:
        num_tokens = self.get_feature_extractor().get_seq_len(num_samples)
        subsampling_factor = _encoder_config(self.get_hf_config())["subsampling_factor"]
        num_tokens = math.ceil(num_tokens / subsampling_factor)
        return num_tokens


class CohereASRDummyInputsBuilder(BaseDummyInputsBuilder[CohereASRProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_audios = mm_counts.get("audio", 0)

        return "<|startoftranscript|>" * num_audios

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
        mm_processor_kwargs=None,
    ) -> MultiModalDataDict:
        feature_extractor = self.info.get_feature_extractor()

        sampling_rate = feature_extractor.sampling_rate
        audio_len = feature_extractor.max_duration * sampling_rate
        num_audios = mm_counts.get("audio", 0)

        return {
            "audio": self._get_dummy_audios(length=audio_len, num_audios=num_audios)
        }


class CohereASRMultiModalProcessor(EncDecMultiModalProcessor[CohereASRProcessingInfo]):
    skip_decoder_start_token: bool = True

    def create_encoder_prompt(
        self,
        prompt: list[int],
        mm_items: MultiModalDataItems,
    ) -> list[int]:
        return [0]

    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def _get_hf_mm_inputs(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> HFMultiModalInputs:
        hf_inputs = super()._get_hf_mm_inputs(mm_items, hf_kwargs)

        feature_extractor = self.info.get_feature_extractor(**hf_kwargs)
        return hf_inputs._replace(
            hf_kwargs=dict(
                hf_inputs.hf_kwargs,
                sampling_rate=feature_extractor.sampling_rate,
            )
        )

    def _cached_apply_hf_processor(
        self,
        inputs: ProcessorInputs,
        timing_ctx: TimingContext,
    ) -> MultiModalProcessingResult:
        # Dithering injects noise into the extracted features, so the
        # feature extractor is not a pure function of its input. Since the
        # processing cache assumes that processor outputs are invariant
        # across calls, bypass the cache when dithering is active.
        hf_config = self.info.get_hf_config()
        if get_asr_arch_version(hf_config) == 2:
            dither = hf_config.feature_extractor["dither"]
        else:
            dither = hf_config.preprocessor.get("dither", 1e-05)
        if dither > 0:
            return self._apply_hf_processor(inputs, timing_ctx)

        return super()._cached_apply_hf_processor(inputs, timing_ctx)

    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        # The log-mel runs in the model, on the GPU (CohereAsrForConditionalGeneration
        # ._compute_log_mel); the HF processor only tokenizes the text. The
        # resampled waveform is added after the HF processor's outputs are cast
        # to the model dtype, so it stays float32.
        hf_data = dict(hf_data)
        audios = cast(Sequence[Any], hf_data.pop("audio", None) or [])
        if "text" in hf_data:
            processed = super()._call_hf_processor(hf_data, hf_kwargs)
        else:
            processed = BatchFeature()
        waveforms = [
            torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
            for audio in audios
        ]
        processed["audio_pcm"] = waveforms
        processed["audio_num_samples"] = torch.tensor(
            [w.shape[-1] for w in waveforms], dtype=torch.long
        )
        return processed

    def _get_mm_fields_config(
        self,
        hf_inputs,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return dict(
            audio_pcm=MultiModalFieldConfig.batched("audio"),
            # Host-side sample counts give the frame counts without waiting for
            # the device.
            audio_num_samples=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        def get_audio_replacement_cohere_asr(item_idx: int):
            audios = mm_items.get_items("audio", AudioProcessorItems)
            audio_len = audios.get_audio_length(item_idx)
            num_tokens = self.info.get_num_audio_tokens(num_samples=audio_len)
            return [0] * num_tokens

        return [
            PromptReplacement(
                modality="audio",
                target=[0],
                replacement=get_audio_replacement_cohere_asr,
            )
        ]


@MULTIMODAL_REGISTRY.register_processor(
    CohereASRMultiModalProcessor,
    info=CohereASRProcessingInfo,
    dummy_inputs=CohereASRDummyInputsBuilder,
)
class CohereAsrForConditionalGeneration(
    nn.Module, SupportsTranscription, SupportsMultiModal, SupportsEncoderCudaGraph
):
    _encoder_graph_time_buckets = (64, 128, 192, 256, 320, 384, 448, 512)
    packed_modules_mapping = {
        "self_attn.qkv_proj": [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
        ],
        "encoder_attn.kv_proj": ["encoder_attn.k_proj", "encoder_attn.v_proj"],
        "self_attention.qkv_proj": [
            "self_attention.q_proj",
            "self_attention.k_proj",
            "self_attention.v_proj",
        ],
        "cross_attention.kv_proj": ["cross_attention.k_proj", "cross_attention.v_proj"],
        "ffn.gate_up_proj": ["ffn.gate_proj", "ffn.up_proj"],
    }

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={
            ".fc1.": ".mlp.fc1.",
            ".fc2.": ".mlp.fc2.",
            "model.conv.batch_norm.num_batches_tracked": None,
        },
        orig_to_new_prefix={
            "model.preprocessor.featurizer.fb": None,
            "model.preprocessor.featurizer.window": None,
        },
    )

    supports_transcription_only = True
    supported_languages = ISO639_1_SUPPORTED_LANGS
    no_space_languages = {"ja", "zh"}
    _default_prompt_token_ids_cache: ClassVar[
        dict[tuple[str | None, str | None, tuple[str, ...]], tuple[int, ...]]
    ] = {}

    @classmethod
    def validate_language(cls, language: str | None) -> str | None:
        # No language means automatic detection; checkpoints whose prompt
        # template has no "auto" entry reject it when the prompt is built.
        if language is None or language == "auto":
            return "auto"
        return super().validate_language(language)

    @classmethod
    def validate_transcript_mode(
        cls, transcript_mode: str | None, model_config: ModelConfig
    ) -> str | None:
        prompt_slots = getattr(model_config.hf_config, "prompt_slots", None)
        if not prompt_slots or "transcript_mode" not in prompt_slots:
            return super().validate_transcript_mode(transcript_mode, model_config)
        return _resolve_prompt_slot(
            "transcript_mode", prompt_slots["transcript_mode"], transcript_mode
        )

    @classmethod
    def get_generation_prompt(cls, stt_params: SpeechToTextParams) -> PromptType:
        if stt_params.task_type != "transcribe":
            raise ValueError(
                f'Cohere ASR only supports "transcribe", got {stt_params.task_type}'
            )
        audio = stt_params.audio
        stt_config = stt_params.stt_config
        language = stt_params.language
        model_config = stt_params.model_config

        if language is None:
            raise ValueError(
                "Language must be specified when creating the CohereASR prompt"
            )

        # A clip shorter than one feature frame has no encoder frames, so no
        # audio placeholder; pad it with silence to one frame.
        min_samples = math.ceil(
            _window_stride_s(model_config.hf_config) * stt_config.sample_rate
        )
        if audio.shape[-1] < min_samples:
            pad = [(0, 0)] * (audio.ndim - 1) + [(0, min_samples - audio.shape[-1])]
            audio = np.pad(audio, pad)

        tokenizer = cached_tokenizer_from_config(model_config)

        # prompt_text is None because CoherASR uses fast implementation of
        # sentencepiece tokenizer which needs "▁" as the first token
        # (which is different from "_") and encode("▁ABC") ignores the first token
        # so the prompt_text is unreliable. However, prompt_token_ids can be used
        # to get prompt_text but it wont have the first token "▁".
        prompt_token_ids = cls._get_default_prompt_token_ids(
            tokenizer,
            model_config,
            language,
            cls.validate_transcript_mode(stt_params.transcript_mode, model_config),
        )

        return TokensPrompt(
            prompt_token_ids=prompt_token_ids,
            multi_modal_data={"audio": (audio, stt_config.sample_rate)},
        )

    @classmethod
    def _get_default_prompt_tokens(
        cls,
        hf_config: PreTrainedConfig,
        language: str,
        transcript_mode: str | None = None,
    ) -> tuple[str, ...]:
        # Use token-level control tags so fast tokenizers do not have to parse
        # the raw string form of the decoder prefix.
        prompt_slots = getattr(hf_config, "prompt_slots", None)
        if prompt_slots is not None:
            # One template whose {slot} fields are filled from prompt_slots.
            requested = {
                "language": None if language == "auto" else language,
                "transcript_mode": transcript_mode,
            }
            values = {
                name: _resolve_prompt_slot(name, slot, requested.get(name))
                for name, slot in prompt_slots.items()
            }
            return tuple(token.format(**values) for token in hf_config.prompt_template)

        prompt_template = getattr(hf_config, "prompt_template", None)
        if language == "auto":
            # Automatic language detection: the decoder prompt leaves the
            # language open (e.g. "<|unklang|>") and the model infers it.
            if prompt_template is not None:
                if (template := prompt_template.get("auto")) is None:
                    raise ValueError(
                        "This CohereASR checkpoint does not support automatic "
                        "language detection; pass `language`."
                    )
                return tuple(
                    token.format(language=language, is_punctuated="pnc")
                    for token in template
                )
            logger.warning_once(
                "Defaulting to language='en'. This CohereASR checkpoint has no "
                "automatic language detection; pass the `language` field in "
                "the TranscriptionRequest to transcribe other languages."
            )
            language = "en"
        if (template := (prompt_template or {}).get("language_known")) is not None:
            return tuple(
                token.format(language=language, is_punctuated="pnc")
                for token in template
            )
        if getattr(hf_config, "prompt_defaults", None) is None:
            return (
                "▁",
                "<|startofcontext|>",
                "<|startoftranscript|>",
                "<|pnc|>",
                f"<|{language}|>",
            )
        return (
            "▁",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|emo:undefined|>",
            f"<|{language}|>",
            f"<|{language}|>",
            "<|pnc|>",
            "<|noitn|>",
            "<|notimestamp|>",
            "<|nodiarize|>",
        )

    @classmethod
    def _get_default_prompt_token_ids(
        cls,
        tokenizer: Any,
        model_config: ModelConfig,
        language: str,
        transcript_mode: str | None = None,
    ) -> list[int]:
        prompt_tokens = cls._get_default_prompt_tokens(
            model_config.hf_config, language, transcript_mode
        )
        cache_key = (
            getattr(model_config, "tokenizer", None),
            getattr(model_config, "tokenizer_revision", None),
            prompt_tokens,
        )
        prompt_token_ids = cls._default_prompt_token_ids_cache.get(cache_key)
        if prompt_token_ids is None:
            token_ids = tokenizer.convert_tokens_to_ids(prompt_tokens)
            if not isinstance(token_ids, list):
                token_ids = [token_ids]
            unk_token_id = getattr(tokenizer, "unk_token_id", None)
            if unk_token_id is not None and any(
                token_id == unk_token_id for token_id in token_ids
            ):
                raise ValueError(
                    "Failed to resolve the CohereASR decoder control tokens "
                    "with the configured tokenizer."
                )
            prompt_token_ids = tuple(int(token_id) for token_id in token_ids)
            cls._default_prompt_token_ids_cache[cache_key] = prompt_token_ids

        return list(prompt_token_ids)

    @classmethod
    def post_process_output(cls, text: str, model_config: ModelConfig) -> str:
        # The first generated piece carries a word boundary, i.e. a leading space.
        return text.strip()

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        # Required as part of SupportsMultiModal interface.
        if modality.startswith("audio"):
            return None

        raise ValueError("Only audio modality is supported")

    @classmethod
    def get_speech_to_text_config(
        cls, model_config: ModelConfig, task_type: str
    ) -> SpeechToTextConfig:
        hf_config = model_config.hf_config
        if get_asr_arch_version(hf_config) == 2:
            feature_extractor = hf_config.feature_extractor
            sampling_rate = feature_extractor["sampling_rate"]
            max_audio_clip_s = feature_extractor["max_audio_clip_s"]
            overlap_chunk_second = feature_extractor["overlap_chunk_second"]
        else:
            sampling_rate = hf_config.sample_rate
            max_audio_clip_s = hf_config.max_audio_clip_s
            overlap_chunk_second = hf_config.overlap_chunk_second
        assert sampling_rate == 16000

        return SpeechToTextConfig(
            max_audio_clip_s=max_audio_clip_s,
            overlap_chunk_second=overlap_chunk_second,
            sample_rate=sampling_rate,
        )

    @classmethod
    def get_num_audio_tokens(
        cls,
        audio_duration_s: float,
        stt_config: SpeechToTextConfig,
        model_config: ModelConfig,
    ) -> int | None:
        hf_config = model_config.hf_config
        sample_rate = stt_config.sample_rate
        hop_length = round(_window_stride_s(hf_config) * sample_rate)
        # Floor-divide to match get_seq_len.
        num_frames = int(audio_duration_s * sample_rate) // hop_length
        subsampling_factor = _encoder_config(hf_config)["subsampling_factor"]
        return math.ceil(num_frames / subsampling_factor)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.dtype = vllm_config.model_config.dtype
        self._encoder_graph_config = vllm_config.compilation_config
        self._encoder_graph_has_lora = vllm_config.lora_config is not None

        with self._mark_composite_model(
            vllm_config,
            language_targets=(CohereASRDecoder, CohereASRRotaryDecoder),
            tower_targets={"audio": (ConformerEncoder, CohereASRProjector)},
        ):
            self.model = CohereASRModel(vllm_config=vllm_config, prefix=prefix)

        decoder = self.model.decoder
        if isinstance(decoder, CohereASRRotaryDecoder):
            self.proj_out = ParallelLMHead(
                decoder.vocab_size,
                decoder.hidden_size,
                quant_config=quant_config,
                bias=False,
            )
            if decoder.tie_word_embeddings:
                self.proj_out = self.proj_out.tie_weights(
                    decoder.embedding.token_embedding
                )
            self.logits_processor = LogitsProcessor(decoder.vocab_size)
        else:
            head_config = config.head

            self.proj_out = ParallelLMHead(
                head_config["num_classes"],
                head_config["hidden_size"],
                quant_config=quant_config,
                bias=True,
            )  # NOTE: bias is True

            logit_scale = getattr(head_config, "logit_scale", 1.0)
            self.logits_processor = LogitsProcessor(
                head_config["num_classes"], scale=logit_scale
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        encoder_outputs: list[torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if encoder_outputs is None:
            encoder_outputs = []
        decoder_outputs = self.model(
            input_ids=input_ids,
            positions=positions,
            encoder_outputs=encoder_outputs,
        )

        return decoder_outputs

    def get_language_model(self) -> torch.nn.Module:
        # Required as part of SupportsMultiModal interface.
        return self.model.decoder

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        # Required as part of SupportsMultiModal interface.
        audio_input, seq_lens = self._parse_and_validate_audio_input(**kwargs)

        if hasattr(audio_input, "input_features"):
            out = self.model.get_encoder_outputs(
                audio_input["input_features"], seq_lens
            )
        else:
            out = self.model.get_encoder_outputs(audio_input, seq_lens)

        return out

    def _log_mel_module(self, device: torch.device) -> FilterbankFeatures:
        """The log-mel front end on `device`, built from the same settings as
        the processor's feature extractor. It is kept out of the module tree,
        so the model's dtype cast doesn't touch it (it computes in float32)
        and weight loading doesn't see it."""
        module = self.__dict__.get("_log_mel")
        if module is None or module.fb.device != device:
            if get_asr_arch_version(self.config) == 2:
                extractor = CohereASRProcessingInfo._v2_feature_extractor(
                    self.config.feature_extractor
                )
            else:
                extractor = CohereASRProcessingInfo._v1_feature_extractor(self.config)
            module = extractor.filterbank.to(device)
            # Dither noise must be drawn on the device.
            module.generator = torch.Generator(device=device)
            module.generator.manual_seed(0)
            self.__dict__["_log_mel"] = module
        return module

    def _compute_log_mel(
        self,
        audio_pcm: torch.Tensor | list[torch.Tensor],
        num_samples: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Log-mel features of a batch of float32 waveforms, in one padded call
        on the GPU. Returns the features in the model dtype and the frame counts
        on the host (computed from the host sample counts, so no sync)."""
        num_samples_cpu = num_samples.reshape(-1).to("cpu", torch.long)
        waveforms = (
            list(audio_pcm) if isinstance(audio_pcm, torch.Tensor) else audio_pcm
        )
        device = self.proj_out.weight.device
        module = self._log_mel_module(device)
        audio = torch.zeros(
            len(waveforms),
            int(num_samples_cpu.max()),
            dtype=torch.float32,
            device=device,
        )
        for row, waveform in enumerate(waveforms):
            num = int(num_samples_cpu[row])
            audio[row, :num] = waveform.reshape(-1)[:num].to(
                device=device, dtype=torch.float32
            )
        lengths = async_tensor_h2d(num_samples_cpu, device=device, dtype=torch.long)
        # Run the processor's @torch.compile'd forward eagerly: batch size and
        # length change every step, so compiling would recompile repeatedly,
        # and it measured no faster.
        forward = FilterbankFeatures.forward._torchdynamo_orig_callable
        with torch.no_grad():
            features, _ = forward(module, audio, lengths)
        features = _finite_features(features).to(self.dtype)
        return features, module.get_seq_len(num_samples_cpu)

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        encoder = self.model.encoder
        if self._encoder_graph_has_lora or encoder.att_context_size != [-1, -1]:
            raise ValueError(
                "Cohere encoder graphs require an encoder with full context and no LoRA"
            )
        budgets = self._encoder_graph_config.encoder_cudagraph_token_budgets
        max_budget = max(budgets) if budgets else self._encoder_graph_max_tokens
        return EncoderCudaGraphConfig(
            modalities=["audio"],
            buffer_keys=["input_features", "length"],
            out_hidden_size=self.model.decoder.hidden_size,
            padding_logics={"input_features": self._copy_encoder_graph_features},
            paths={"default": EncoderCudaGraphPathConfig(min_token_budget=max_budget)},
            capture_axes=(
                self._encoder_graph_batch_buckets,
                self._encoder_graph_time_buckets,
            ),
        )

    @property
    def _encoder_graph_batch_buckets(self) -> tuple[int, ...]:
        # A replay must not split the subsampling pass (see
        # ConformerEncoder._pre_encode_bounded), which reads lengths on the host,
        # and the graph budget must fit the token budget cap.
        config = self._encoder_graph_config
        frame_cap = self.model.encoder.encoder_frame_cap
        if config.encoder_cudagraph_max_token_budget and not (
            config.encoder_cudagraph_token_budgets
        ):
            frame_cap = min(frame_cap, config.encoder_cudagraph_max_token_budget)
        max_items = min(
            config.encoder_cudagraph_max_vision_items_per_batch or 8,
            max(1, frame_cap // 512),
        )
        buckets = [1]
        while buckets[-1] < max_items:
            buckets.append(min(buckets[-1] * 2, max_items))
        return tuple(buckets)

    @property
    def _encoder_graph_max_tokens(self) -> int:
        return 512 * self._encoder_graph_batch_buckets[-1]

    @staticmethod
    def _copy_encoder_graph_features(dst: torch.Tensor, src: torch.Tensor) -> None:
        # The log-mel front end pads past the last valid frame.
        frames = min(src.shape[-1], dst.shape[-1])
        dst.zero_()
        dst[: src.shape[0], :, :frames].copy_(src[..., :frames])

    def get_input_modality(self, mm_kwargs: dict[str, Any]) -> str:
        return "audio"

    def get_max_frames_per_video(self) -> int:
        return 1

    def get_encoder_cudagraph_budget_range(
        self, vllm_config: VllmConfig
    ) -> tuple[int, int]:
        return 512, self._encoder_graph_max_tokens

    def _encoder_graph_frames(self, mm_kwargs: dict[str, Any]) -> torch.Tensor:
        """Host-side log-mel frame counts of the batch's clips."""
        num_samples = mm_kwargs["audio_num_samples"].reshape(-1).to("cpu", torch.long)
        return self._log_mel_module(self.proj_out.weight.device).get_seq_len(
            num_samples
        )

    def get_encoder_cudagraph_item_specs(
        self, mm_kwargs: dict[str, Any]
    ) -> list[EncoderItemSpec]:
        factor = self.model.encoder.subsampling_factor
        return [
            EncoderItemSpec(
                input_size=frames,
                output_tokens=math.ceil(frames / factor),
                batch_key="cohere_audio",
            )
            for frames in self._encoder_graph_frames(mm_kwargs).tolist()
        ]

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        audio_pcm = mm_kwargs["audio_pcm"]
        selected_pcm: torch.Tensor | list[torch.Tensor]
        if isinstance(audio_pcm, torch.Tensor):
            selected_pcm = audio_pcm.index_select(
                0, async_tensor_h2d(indices, device=audio_pcm.device, dtype=torch.long)
            )
        else:
            selected_pcm = [audio_pcm[i] for i in indices]
        num_samples = mm_kwargs["audio_num_samples"].reshape(-1)[indices]
        selected = {"audio_pcm": selected_pcm, "audio_num_samples": num_samples}
        frames = int(self._encoder_graph_frames(selected).max())
        batch = next(
            (b for b in self._encoder_graph_batch_buckets if b >= len(indices)),
            len(indices),
        )
        time = math.ceil(frames / self.model.encoder.subsampling_factor)
        time = next((t for t in self._encoder_graph_time_buckets if t >= time), time)
        selected[ENCODER_CUDAGRAPH_AXIS_KEYS_KWARG] = (batch, time)
        return selected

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
        assert axis_keys is not None and len(axis_keys) == 2
        batch, time = axis_keys
        assert isinstance(batch, int) and isinstance(time, int)
        frames = time * self.model.encoder.subsampling_factor
        return EncoderCudaGraphCaptureInputs(
            values={
                "input_features": torch.zeros(
                    batch,
                    self.model.encoder._feat_in,
                    frames,
                    device=device,
                    dtype=dtype,
                ),
                "length": torch.full((batch,), frames, device=device, dtype=torch.long),
            }
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        features, frames = self._parse_and_validate_audio_input(**mm_kwargs)
        length = async_tensor_h2d(frames, device=features.device, dtype=torch.long)
        return EncoderCudaGraphReplayBuffers(
            values={"input_features": features, "length": length}
        )

    def encoder_cudagraph_forward(
        self, values: dict[str, torch.Tensor], path: str = "default"
    ) -> torch.Tensor:
        return self._project_encoder_output(
            self.model.encoder(values["input_features"], length=values["length"])[0]
        )

    def encoder_eager_forward(
        self, mm_kwargs: dict[str, Any], path: str = "default"
    ) -> torch.Tensor:
        features, frames = self._parse_and_validate_audio_input(**mm_kwargs)
        length = async_tensor_h2d(frames, device=features.device, dtype=torch.long)
        out, _ = self.model.encoder(features, length=length, length_cpu=frames)
        return self._project_encoder_output(out)

    def _project_encoder_output(self, out: torch.Tensor) -> torch.Tensor:
        out = out.transpose(1, 2)
        if hasattr(self.model, "encoder_decoder_proj"):
            out = self.model.encoder_decoder_proj(out)
        return out

    def postprocess_encoder_output(
        self,
        outputs: dict[str, torch.Tensor],
        indices: list[int],
        per_item_out_tokens: list[int],
        dest: dict[int, torch.Tensor] | list[torch.Tensor | None],
        clone: bool = False,
        batch_mm_kwargs: dict[str, Any] | None = None,
    ) -> None:
        for row, index in enumerate(indices):
            output = outputs["default"][row, : per_item_out_tokens[index]]
            dest[index] = output.clone() if clone else output

    def _parse_and_validate_audio_input(
        self, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        audio_pcm = kwargs.pop("audio_pcm", None)
        if audio_pcm is not None:
            num_samples = kwargs.pop("audio_num_samples", None)
            if not isinstance(num_samples, torch.Tensor):
                raise ValueError("Audio sample counts must be a tensor.")
            return self._compute_log_mel(audio_pcm, num_samples)

        input_features = kwargs.pop("input_features", None)
        length = kwargs.pop("length", None)

        if input_features is None:
            raise ValueError("Audio features are required for CohereASR model.")

        if not isinstance(input_features, (torch.Tensor, list)):
            raise ValueError(
                f"Incorrect type of audio features. Got type: {type(input_features)}"
            )

        if not isinstance(length, torch.Tensor):
            raise ValueError("Audio feature lengths must be a tensor.")

        if isinstance(input_features, torch.Tensor):
            seq_lens = length.reshape(-1)
        else:
            if not is_list_of(input_features, torch.Tensor, check="all"):
                raise ValueError("All audio features must be tensors.")
            input_features = [
                feature.to(self.dtype).squeeze(0).transpose(1, 0)
                for feature in input_features
            ]
            seq_lens = length.reshape(-1)
            input_features = torch.nn.utils.rnn.pad_sequence(
                input_features, batch_first=True, padding_value=0.0
            )
            input_features = input_features.transpose(1, 2)

        return _finite_features(input_features), seq_lens

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.logits_processor(self.proj_out, hidden_states, self.proj_out.bias)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def transform(inputs):
            name, loaded_weight = inputs

            if name.startswith("transf_decoder._decoder.encoder_bridge."):
                name = name.replace(
                    "transf_decoder._decoder.encoder_bridge", "encoder_decoder_proj"
                )
            if name.startswith("transf_decoder._decoder"):
                name = name.replace("transf_decoder._decoder", "decoder")
            if name.startswith("transf_decoder._embedding"):
                name = name.replace("transf_decoder._embedding", "decoder.embedding")
            if "second_sub_layer.query_net" in name:
                name = name.replace(
                    "second_sub_layer.query_net", "second_sub_layer.q_proj"
                )

            if name in ["log_softmax.mlp.layer0.weight", "log_softmax.mlp.layer0.bias"]:
                name = name.replace("log_softmax.mlp.layer0", "proj_out")
            else:
                name = "model." + name

            return name, loaded_weight

        loader = AutoWeightsLoader(self)
        # Auxiliary heads, if the checkpoint has them, are not used: the CTC
        # heads and the word-boundary head of newer exports (aux_ctc.*).
        weights = (weight for weight in weights if not weight[0].startswith("aux_ctc."))
        return loader.load_weights(
            map(transform, weights), mapper=self.hf_to_vllm_mapper
        )


class HybridAsrForConditionalGeneration(CohereAsrForConditionalGeneration):
    """Load Sirocco's Transformers-layout weights into Cohere ASR modules."""

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_regex={
            re.compile(
                r"^(model\.decoder\.layers\.\d+\.)self_attn\."
            ): r"\1first_sub_layer.",
        },
        orig_to_new_substr={
            ".conv.norm.": ".conv.batch_norm.",
            ".self_attn.q_proj.": ".self_attn.linear_q.",
            ".self_attn.k_proj.": ".self_attn.linear_k.",
            ".self_attn.v_proj.": ".self_attn.linear_v.",
            ".self_attn.o_proj.": ".self_attn.linear_out.",
            ".self_attn.relative_k_proj.": ".self_attn.linear_pos.",
            ".self_attn.bias_u": ".self_attn.pos_bias_u",
            ".self_attn.bias_v": ".self_attn.pos_bias_v",
            ".pos_emb.weight": ".embedding.position_embedding.pos_enc",
            ".input_layernorm.": ".layer_norm_1.",
            ".post_attention_layernorm.": ".layer_norm_2.",
            ".final_layernorm.": ".layer_norm_3.",
            ".encoder_attn.": ".second_sub_layer.",
            ".first_sub_layer.q_proj.": ".first_sub_layer.query_net.",
            ".k_proj.": ".key_net.",
            ".v_proj.": ".value_net.",
            ".o_proj.": ".out_projection.",
            ".mlp.fc1.": ".third_sub_layer.dense_in.",
            ".mlp.fc2.": ".third_sub_layer.dense_out.",
            ".fc1.": ".mlp.fc1.",
            ".fc2.": ".mlp.fc2.",
        },
        orig_to_new_prefix={
            "ctc_head.": None,
            "model.encoder.subsampling.layers.": "model.encoder.pre_encode.conv.",
            "model.encoder.subsampling.linear.": "model.encoder.pre_encode.out.",
            "model.decoder.embed_tokens.": "model.decoder.embedding.token_embedding.",
            "model.decoder.embedding_layernorm.": "model.decoder.embedding.layer_norm.",
            "model.decoder.norm.": "model.decoder.final_layer_norm.",
            "model.decoder.proj.": "model.encoder_decoder_proj.",
        },
        orig_to_new_suffix={".num_batches_tracked": None},
    )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        vocab_size = self.config.head["num_classes"]
        vocab_weights = {
            "model.decoder.embed_tokens.weight",
            "proj_out.weight",
            "proj_out.bias",
        }
        weights = (
            (name, weight[:vocab_size] if name in vocab_weights else weight)
            for name, weight in weights
        )
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
