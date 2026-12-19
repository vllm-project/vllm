# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal, TypeAlias

import torch
import torch.nn as nn
from transformers import BatchFeature
from transformers.models.glmasr import GlmAsrConfig, GlmAsrProcessor
from transformers.models.whisper import WhisperFeatureExtractor

from vllm.config import ModelConfig, SpeechToTextConfig, VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size
from vllm.inputs import ModalityData, MultiModalDataDict, PromptType, TokensPrompt
from vllm.model_executor.layers.activation import get_act_fn
from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.model_executor.models.interfaces import SupportsEncoderCudaGraph
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import (
    DictEmbeddingItems,
    ModalityDataItems,
    MultiModalDataItems,
    MultiModalDataParser,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.multimodal.processing.processor import HFMultiModalInputs
from vllm.sequence import IntermediateTensors
from vllm.tokenizers import cached_tokenizer_from_config
from vllm.transformers_utils.processor import cached_processor_from_config
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)

from .glmasr_utils import (
    DEFAULT_CONV_PARAMS,
    DEFAULT_MAX_AUDIO_LEN_S,
    DEFAULT_MERGE_FACTOR,
    _normalize_chunk_counts,
)
from .interfaces import (
    MultiModalEmbeddings,
    SupportsLoRA,
    SupportsMultiModal,
    SupportsPP,
    SupportsTranscription,
)
from .utils import (
    AutoWeightsLoader,
    StageMissingLayer,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)
from .whisper import ISO639_1_SUPPORTED_LANGS, _create_fake_bias_for_k_proj


class GlmAsrEncoderRotaryEmbedding(nn.Module):
    """Rotary Position Embedding for GLM-ASR encoder.

    Computes rotary position embeddings on-demand for efficiency.
    Only caches inv_freq as a buffer; cos/sin are computed during forward
    to avoid wasted computation during initialization and ensure correct
    device placement.
    """

    def __init__(self, config) -> None:
        super().__init__()

        # Compute inverse frequencies following transformers implementation
        head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )

        # Handle rope_parameters if present (for compatibility with transformers config)
        if hasattr(config, "rope_parameters") and config.rope_parameters:
            base = config.rope_parameters.get("rope_theta", 10000.0)
            partial_rotary_factor = config.rope_parameters.get(
                "partial_rotary_factor", 1.0
            )
            dim = int(head_dim * partial_rotary_factor)
            self.attention_scaling = config.rope_parameters.get(
                "attention_scaling", 1.0
            )
        else:
            base = getattr(config, "rope_theta", 10000.0)
            dim = head_dim
            self.attention_scaling = 1.0

        self.dim = dim
        self.head_dim = head_dim

        # Only cache inv_freq; cos/sin computed on-demand in correct device
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int) -> torch.Tensor:
        """Compute rotary position frequencies for given sequence length.

        Args:
            seq_len: The sequence length to compute embeddings for.

        Returns:
            Frequency tensor with shape [seq_len, dim/2]. Use .cos() and
            .sin() to get the rotary embedding components.

        """
        # Compute on the same device as inv_freq (automatically correct after .to())
        seq = torch.arange(
            seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype
        )
        freqs = torch.outer(seq, self.inv_freq)
        return freqs * self.attention_scaling


class GlmAsrEncoderAttention(nn.Module):
    """Optimized Multi-headed Grouped Query Attention for GLM-ASR encoder.

    Uses vLLM's QKVParallelLinear for fused projections, ApplyRotaryEmb for
    rotary position embeddings, and MMEncoderAttention for hardware-optimized
    attention computation with automatic backend selection.
    """

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = getattr(
            config, "num_key_value_heads", config.num_attention_heads
        )
        self.head_dim = self.hidden_size // self.num_heads

        self.tp_size = get_tensor_model_parallel_world_size()
        self.num_heads_per_rank = self.num_heads // self.tp_size
        self.num_kv_heads_per_rank = max(1, self.num_kv_heads // self.tp_size)

        # Use QKVParallelLinear for fused QKV projection
        # Note: GLM-ASR uses bias on Q and V, but not K
        # For simplicity with QKVParallelLinear, we use bias=True for all
        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.num_heads,
            self.num_kv_heads,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )

        self.o_proj = RowParallelLinear(
            self.hidden_size,
            self.hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # Use vLLM's ApplyRotaryEmb CustomOp
        # enforce_enable=True ensures the op is always enabled (important for ViT)
        rope_params = getattr(config, "rope_parameters", None)
        if rope_params:
            partial_rotary_factor = rope_params.get("partial_rotary_factor", 0.5)
        else:
            partial_rotary_factor = getattr(config, "partial_rotary_factor", 0.5)
        self.rotary_dim = int(self.head_dim * partial_rotary_factor)
        self.apply_rotary_emb = ApplyRotaryEmb(enforce_enable=True)

        # Use vLLM's MMEncoderAttention for hardware-optimized attention
        # Automatically selects Flash Attention, SDPA, or Pallas based on device
        self.attn = MMEncoderAttention(
            num_heads=self.num_heads_per_rank,
            head_size=self.head_dim,
            scale=self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads_per_rank,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb_cos: torch.Tensor,
        rotary_pos_emb_sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
    ) -> torch.Tensor:
        """Args:
            hidden_states: [num_tokens, hidden_size]
            rotary_pos_emb_cos: [num_tokens, rotary_dim/2] - cosine of rotary embeddings
            rotary_pos_emb_sin: [num_tokens, rotary_dim/2] - sine of rotary embeddings
            cu_seqlens: cumulative sequence lengths per audio chunk
            max_seqlen: maximum chunk sequence length (CPU int32 scalar)

        Returns:
            [num_tokens, hidden_size]

        """
        num_tokens = hidden_states.size(0)

        # QKV projection - fused for efficiency
        qkv, _ = self.qkv_proj(hidden_states)

        # Split into q, k, v
        q_size = self.num_heads_per_rank * self.head_dim
        kv_size = self.num_kv_heads_per_rank * self.head_dim
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)

        # Reshape to [1, num_tokens, num_heads, head_dim] for ApplyRotaryEmb
        q = q.view(1, num_tokens, self.num_heads_per_rank, self.head_dim)
        k = k.view(1, num_tokens, self.num_kv_heads_per_rank, self.head_dim)
        v = v.view(1, num_tokens, self.num_kv_heads_per_rank, self.head_dim)

        # Apply rotary position embeddings using vLLM's ApplyRotaryEmb
        # ApplyRotaryEmb expects x: [batch, seq, heads, head_dim]
        # cos/sin: [seq_len, rotary_dim/2]
        q[..., : self.rotary_dim] = self.apply_rotary_emb(
            q[..., : self.rotary_dim], rotary_pos_emb_cos, rotary_pos_emb_sin
        )
        k[..., : self.rotary_dim] = self.apply_rotary_emb(
            k[..., : self.rotary_dim], rotary_pos_emb_cos, rotary_pos_emb_sin
        )

        # MMEncoderAttention expects [batch, seq, num_heads, head_dim]
        # It handles GQA internally via repeat_interleave
        attn_output = self.attn(
            query=q,
            key=k,
            value=v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )

        # Reshape back to [num_tokens, hidden_size]
        attn_output = attn_output.reshape(num_tokens, -1)

        # Output projection
        output, _ = self.o_proj(attn_output)
        return output


class GlmAsrEncoderMLP(nn.Module):
    """Optimized MLP for GLM-ASR encoder.
    Uses vLLM's parallel linear layers for better performance.
    """

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        self.fc1 = ColumnParallelLinear(
            self.hidden_size,
            self.intermediate_size,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.fc1",
        )

        self.act_fn = get_act_fn(config.hidden_act)

        self.fc2 = RowParallelLinear(
            self.intermediate_size,
            self.hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states, _ = self.fc1(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states, _ = self.fc2(hidden_states)
        return hidden_states


class GlmAsrEncoderLayer(nn.Module):
    """Optimized Transformer encoder layer for GLM-ASR.
    Combines attention and MLP with residual connections and layer norms.
    """

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = GlmAsrEncoderAttention(
            config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )

        self.mlp = GlmAsrEncoderMLP(
            config,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

        layer_norm_eps = getattr(config, "layer_norm_eps", 1e-5)
        self.input_layernorm = nn.LayerNorm(self.hidden_size, eps=layer_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(
            self.hidden_size, eps=layer_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb_cos: torch.Tensor,
        rotary_pos_emb_sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
    ) -> torch.Tensor:
        """Args:
            hidden_states: [num_tokens, hidden_size]
            rotary_pos_emb_cos: [num_tokens, rotary_dim/2] - cosine of rotary embeddings
            rotary_pos_emb_sin: [num_tokens, rotary_dim/2] - sine of rotary embeddings
            cu_seqlens: cumulative sequence lengths per audio chunk
            max_seqlen: maximum chunk sequence length (CPU int32 scalar)

        Returns:
            [num_tokens, hidden_size]

        """
        # Self-attention with residual
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            rotary_pos_emb_cos=rotary_pos_emb_cos,
            rotary_pos_emb_sin=rotary_pos_emb_sin,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        hidden_states = residual + hidden_states

        # MLP with residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class GlmAsrEncoder(nn.Module):
    """Optimized GLM-ASR Audio Encoder with vLLM native implementation.

    This encoder processes audio features through convolutional layers
    followed by transformer layers with rotary position embeddings.
    Optimized for performance with:
    - QKVParallelLinear for fused attention projections
    - Tensor parallelism support via ColumnParallelLinear/RowParallelLinear
    - Quantization support
    - Flash Attention (SDPA)
    """

    # Mapping for weight loading: transformers uses separate q/k/v, we use fused qkv
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    }

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
        }
    )

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config

        # Convolutional feature extraction layers
        self.conv1 = nn.Conv1d(
            config.num_mel_bins,
            config.hidden_size,
            kernel_size=3,
            padding=1,
        )
        self.conv2 = nn.Conv1d(
            config.hidden_size,
            config.hidden_size,
            kernel_size=3,
            stride=2,
            padding=1,
        )

        # Transformer encoder layers
        self.layers = nn.ModuleList(
            [
                GlmAsrEncoderLayer(
                    config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{layer_idx}",
                )
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        # Final layer norm
        layer_norm_eps = getattr(config, "layer_norm_eps", 1e-5)
        self.norm = nn.LayerNorm(config.hidden_size, eps=layer_norm_eps)

        # Rotary position embeddings
        self.rotary_emb = GlmAsrEncoderRotaryEmbedding(config)

    def _get_feat_extract_output_lengths(
        self, input_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the output length after convolutions.

        Args:
            input_lengths: Input sequence lengths [batch_size]

        Returns:
            Tuple of (output after conv1, output after conv2)

        """
        # Conv1: kernel=3, stride=1, padding=1
        output_lengths_conv1 = (input_lengths + 2 * 1 - 3) // 1 + 1

        # Conv2: kernel=3, stride=2, padding=1
        output_lengths_conv2 = (output_lengths_conv1 + 2 * 1 - 3) // 2 + 1

        return output_lengths_conv1, output_lengths_conv2

    @property
    def dtype(self) -> torch.dtype:
        return self.conv1.weight.dtype

    @property
    def attn_backend(self) -> AttentionBackendEnum | None:
        if not self.layers:
            return None
        return self.layers[0].self_attn.attn.attn_backend

    def _embed_conv_and_pack_3d(
        self,
        input_features: torch.Tensor,
        input_lengths_cpu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        """Run the conv stem on a 3D batch and pack valid tokens + RoPE."""
        _, output_lengths = self._get_feat_extract_output_lengths(input_lengths_cpu)
        lengths = [max(int(length), 0) for length in output_lengths.tolist()]
        if not lengths or max(lengths) <= 0:
            hidden = input_features.new_empty((0, self.config.hidden_size))
            rotary = input_features.new_empty((0, self.rotary_emb.dim // 2))
            return hidden, rotary, rotary, lengths

        # Crop to the batch's longest valid frame plus 2 extra frames so conv1
        # (k=3, s=1, p=1) and conv2 (k=3, s=2, p=1) match uncropped valid tokens.
        max_input_len = int(input_lengths_cpu.max().item())
        hidden_states = torch.nn.functional.gelu(
            self.conv1(input_features[:, :, : max_input_len + 2])
        )
        hidden_states = torch.nn.functional.gelu(self.conv2(hidden_states))
        hidden_states = hidden_states.transpose(1, 2)

        time_extent = hidden_states.size(1)
        device = hidden_states.device
        valid: torch.Tensor | None = None
        if hidden_states.size(0) == 1:
            packed = hidden_states[0, : lengths[0]]
        elif all(length == time_extent for length in lengths):
            packed = hidden_states.reshape(-1, hidden_states.size(-1))
        else:
            valid = torch.arange(time_extent, device="cpu") < output_lengths.unsqueeze(
                1
            )
            keep = async_tensor_h2d(valid.flatten().nonzero().squeeze(1), device=device)
            packed = hidden_states.reshape(-1, hidden_states.size(-1)).index_select(
                0, keep
            )

        non_empty = [length for length in lengths if length > 0]
        rotary = self.rotary_emb(max(non_empty))
        rotary_cos = rotary.cos().to(dtype=packed.dtype)
        rotary_sin = rotary.sin().to(dtype=packed.dtype)
        if len(non_empty) > 1:
            frame_ids = torch.arange(time_extent, device="cpu")
            positions_cpu = (
                frame_ids.expand_as(valid)[valid]
                if valid is not None
                else frame_ids.repeat(len(non_empty))
            )
            positions = async_tensor_h2d(positions_cpu, device=device)
            rotary_cos = rotary_cos[positions]
            rotary_sin = rotary_sin[positions]
        return packed, rotary_cos, rotary_sin, lengths

    def embed_conv_and_pack(
        self,
        input_features: torch.Tensor | list[torch.Tensor],
        input_lengths_cpu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        """Run the conv stem eagerly and pack valid tokens and rotary tables."""
        if isinstance(input_features, torch.Tensor):
            return self._embed_conv_and_pack_3d(input_features, input_lengths_cpu)

        packed_parts: list[torch.Tensor] = []
        cos_parts: list[torch.Tensor] = []
        sin_parts: list[torch.Tensor] = []
        lengths: list[int] = []
        offset = 0
        for features in input_features:
            if features.ndim == 2:
                features = features.unsqueeze(0)
            chunk_count = int(features.shape[0])
            chunk_lengths = input_lengths_cpu[offset : offset + chunk_count]
            offset += chunk_count
            packed, cos, sin, chunk_token_lengths = self._embed_conv_and_pack_3d(
                features, chunk_lengths
            )
            lengths.extend(chunk_token_lengths)
            if packed.size(0) > 0:
                packed_parts.append(packed)
                cos_parts.append(cos)
                sin_parts.append(sin)

        if not packed_parts:
            ref = self.conv1.weight
            empty_hidden = ref.new_empty((0, self.config.hidden_size))
            empty_rotary = ref.new_empty((0, self.rotary_emb.dim // 2))
            return empty_hidden, empty_rotary, empty_rotary, lengths

        return (
            torch.cat(packed_parts, dim=0),
            torch.cat(cos_parts, dim=0),
            torch.cat(sin_parts, dim=0),
            lengths,
        )

    def forward_transformer(
        self,
        packed: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
    ) -> torch.Tensor:
        """Run transformer layers + final LayerNorm on packed tokens."""
        for encoder_layer in self.layers:
            packed = encoder_layer(
                packed,
                rotary_cos,
                rotary_sin,
                cu_seqlens,
                max_seqlen,
            )
        return self.norm(packed)

    def forward(
        self,
        input_features: torch.Tensor | list[torch.Tensor],
        input_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, list[int]]:
        """Encode padded chunks as one packed sequence of valid conv tokens."""
        input_lengths_cpu = (
            input_lengths.cpu() if input_lengths.device.type != "cpu" else input_lengths
        )
        packed, rotary_cos, rotary_sin, lengths = self.embed_conv_and_pack(
            input_features, input_lengths_cpu
        )
        if packed.size(0) == 0:
            return packed, lengths

        non_empty = [length for length in lengths if length > 0]
        cu_seqlens = async_tensor_h2d(
            torch.tensor([0, *non_empty], dtype=torch.int32, device="cpu").cumsum(
                0, dtype=torch.int32
            ),
            device=packed.device,
        )
        max_seqlen = torch.tensor(max(non_empty), dtype=torch.int32, device="cpu")
        return (
            self.forward_transformer(
                packed,
                rotary_cos,
                rotary_sin,
                cu_seqlens,
                max_seqlen,
            ),
            lengths,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = _create_fake_bias_for_k_proj(weights, ".k_proj.weight")
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


_GLM_AUDIO_CUDAGRAPH_BACKENDS = {
    AttentionBackendEnum.FLASH_ATTN,
    AttentionBackendEnum.TRITON_ATTN,
}
_GLM_CHUNK_LENGTHS_KEY = "_glm_chunk_lengths"
_GLM_CHUNK_COUNTS_KEY = "_glm_chunk_counts"


class GlmAsrEncoderCudaGraphMixin(SupportsEncoderCudaGraph):
    """Encoder CUDA graph support for the GLM-ASR audio tower.

    The graph covers the transformer layers and the final norm; the conv
    stem, packing and RoPE stay eager while replay buffers are prepared.
    Item specs count merged (post-4:1) tokens per audio, so the manager's
    budgets stay in LLM placeholder units. Capture buffers are sized for the
    raw encoder tokens (4x the merged count plus one partial group per chunk)
    and the per-chunk merge/projector runs in postprocess.
    """

    audio_tower: "GlmAsrEncoder"
    config: Any
    multi_modal_projector: nn.Module

    @staticmethod
    def _extract_input_lengths(
        input_features: torch.Tensor | list[torch.Tensor],
        feature_attention_mask: torch.Tensor | list[torch.Tensor] | None,
    ) -> torch.Tensor:
        """Compute per-chunk valid mel lengths on host without padding features."""
        if feature_attention_mask is not None:
            if isinstance(feature_attention_mask, list):
                if not feature_attention_mask:
                    return torch.empty((0,), dtype=torch.long)
                return torch.cat(
                    [
                        mask.sum(dim=-1, dtype=torch.long).reshape(-1).cpu()
                        for mask in feature_attention_mask
                    ]
                )
            lengths = feature_attention_mask.sum(-1, dtype=torch.long)
            return lengths.cpu() if lengths.device.type != "cpu" else lengths

        if isinstance(input_features, list):
            flat_lengths: list[int] = []
            for features in input_features:
                if features.ndim == 2:
                    flat_lengths.append(int(features.shape[-1]))
                else:
                    flat_lengths.extend(
                        [int(features.shape[-1])] * int(features.shape[0])
                    )
            return torch.tensor(flat_lengths, dtype=torch.long)

        return torch.full(
            (int(input_features.shape[0]),),
            int(input_features.shape[-1]),
            dtype=torch.long,
        )

    @staticmethod
    def _normalize_audio_features(
        input_features: torch.Tensor | list[torch.Tensor],
        dtype: torch.dtype,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Batch equal-width chunks into 3D; keep ragged widths unpadded."""
        if isinstance(input_features, torch.Tensor):
            return input_features.to(dtype=dtype)
        if not input_features:
            return []

        chunks_3d = [f.unsqueeze(0) if f.ndim == 2 else f for f in input_features]
        first_width = int(chunks_3d[0].shape[-1])
        if all(int(chunk.shape[-1]) == first_width for chunk in chunks_3d):
            return torch.cat(chunks_3d, dim=0).to(dtype=dtype)
        return [chunk.to(dtype=dtype) for chunk in chunks_3d]

    @classmethod
    def _chunk_lengths(cls, mm_kwargs: dict[str, Any]) -> torch.Tensor:
        lengths = mm_kwargs.get(_GLM_CHUNK_LENGTHS_KEY)
        if lengths is not None:
            return torch.as_tensor(lengths, dtype=torch.long).reshape(-1)
        return cls._extract_input_lengths(
            mm_kwargs["input_features"], mm_kwargs.get("feature_attention_mask")
        )

    @classmethod
    def _chunk_counts(cls, mm_kwargs: dict[str, Any]) -> list[int]:
        num_chunks = int(cls._chunk_lengths(mm_kwargs).numel())
        return _normalize_chunk_counts(
            mm_kwargs.get(_GLM_CHUNK_COUNTS_KEY, mm_kwargs.get("chunk_counts")),
            num_chunks=num_chunks,
        )

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        out_hidden_size = int(self.config.audio_config.hidden_size)
        if isinstance(self.audio_tower, StageMissingLayer) or isinstance(
            self.multi_modal_projector, StageMissingLayer
        ):
            return EncoderCudaGraphConfig(
                modalities=[], buffer_keys=[], out_hidden_size=out_hidden_size
            )

        weights_on_accelerator = all(
            parameter.device.type != "cpu"
            for module in (self.audio_tower, self.multi_modal_projector)
            for parameter in module.parameters()
        )
        has_dynamic_fp8 = any(
            bool(getattr(layer.self_attn.attn, "_fp8_dynamic_scale", False))
            for layer in self.audio_tower.layers
        )
        supported = (
            weights_on_accelerator
            and not has_dynamic_fp8
            and self.audio_tower.attn_backend in _GLM_AUDIO_CUDAGRAPH_BACKENDS
        )
        return EncoderCudaGraphConfig(
            modalities=["audio"] if supported else [],
            buffer_keys=[
                "hidden_states",
                "cu_seqlens",
                "max_seqlen",
                "rotary_cos",
                "rotary_sin",
            ],
            out_hidden_size=out_hidden_size,
            eager_fallback_fast_path=True,
        )

    def get_input_modality(self, mm_kwargs: dict[str, Any]) -> str:
        return "audio"

    def get_max_frames_per_video(self) -> int:
        return 1

    def get_encoder_cudagraph_budget_range(
        self, vllm_config: VllmConfig
    ) -> tuple[int, int]:
        return 16, min(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.model_config.max_model_len,
        )

    def get_encoder_cudagraph_item_specs(
        self, mm_kwargs: dict[str, Any]
    ) -> list[EncoderItemSpec]:
        lengths = self._chunk_lengths(mm_kwargs).tolist()
        counts = self._chunk_counts(mm_kwargs)
        merge_ratio = (
            self.config.audio_config.intermediate_size
            // self.config.audio_config.hidden_size
        )
        specs: list[EncoderItemSpec] = []
        offset = 0
        for count in counts:
            merged = 0
            total_length = 0
            for length in lengths[offset : offset + count]:
                raw = (int(length) - 1) // 2 + 1 if length > 0 else 0
                merged += raw // merge_ratio
                total_length += int(length)
            specs.append(EncoderItemSpec(input_size=total_length, output_tokens=merged))
            offset += count
        return specs

    def select_encoder_cudagraph_items(
        self,
        mm_kwargs: dict[str, Any],
        indices: list[int],
    ) -> dict[str, Any]:
        features = mm_kwargs["input_features"]
        mask = mm_kwargs.get("feature_attention_mask")
        lengths = self._chunk_lengths(mm_kwargs)
        counts = self._chunk_counts(mm_kwargs)
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)

        if not indices:
            selected: dict[str, Any] = {
                "input_features": ([] if isinstance(features, list) else features[:0]),
                _GLM_CHUNK_LENGTHS_KEY: lengths[:0],
                _GLM_CHUNK_COUNTS_KEY: [],
            }
            if mask is not None:
                selected["feature_attention_mask"] = (
                    [] if isinstance(mask, list) else mask[:0]
                )
            return selected

        rows = [
            row
            for index in indices
            for row in range(offsets[index], offsets[index + 1])
        ]

        def _slice_per_audio(
            field: torch.Tensor | list[torch.Tensor],
        ) -> torch.Tensor | list[torch.Tensor]:
            if isinstance(field, list):
                if len(field) == offsets[-1]:
                    return [
                        chunk
                        for index in indices
                        for chunk in field[offsets[index] : offsets[index + 1]]
                    ]
                if len(field) == len(counts) and all(
                    int(field[index].shape[0]) == counts[index]
                    for index in range(len(counts))
                ):
                    return [field[index] for index in indices]
                field = torch.cat(
                    [
                        chunk.unsqueeze(0) if chunk.ndim == 2 else chunk
                        for chunk in field
                    ],
                    dim=0,
                )
            return torch.cat(
                [field[offsets[index] : offsets[index + 1]] for index in indices],
                dim=0,
            )

        selected: dict[str, Any] = {
            "input_features": _slice_per_audio(features),
            _GLM_CHUNK_LENGTHS_KEY: lengths[rows],
            _GLM_CHUNK_COUNTS_KEY: [counts[index] for index in indices],
        }
        if mask is not None:
            selected["feature_attention_mask"] = _slice_per_audio(mask)
        return selected

    def _encode_raw(
        self, mm_kwargs: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features = mm_kwargs["input_features"]
        input_lengths = self._chunk_lengths(mm_kwargs)
        features = self._normalize_audio_features(features, self.audio_tower.dtype)
        packed, cos, sin, lengths = self.audio_tower.embed_conv_and_pack(
            features, input_lengths
        )
        if packed.size(0) == 0:
            empty = torch.empty(0, dtype=torch.int32, device=packed.device)
            return packed, cos, sin, empty, empty

        non_empty = [length for length in lengths if length > 0]
        cu_seqlens = async_tensor_h2d(
            torch.tensor([0, *non_empty], dtype=torch.int32, device="cpu").cumsum(
                0, dtype=torch.int32
            ),
            device=packed.device,
        )
        max_seqlen = torch.tensor(max(non_empty), dtype=torch.int32)
        return packed, cos, sin, cu_seqlens, max_seqlen

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Any, ...] | None = None,
    ) -> EncoderCudaGraphCaptureInputs:
        del max_frames_per_batch, path, axis_keys
        hidden_size = self.config.audio_config.hidden_size
        merge_ratio = self.config.audio_config.intermediate_size // hidden_size
        # token_budget counts merged tokens; allow one partial group per chunk
        # and up to four chunks per audio.
        max_chunks = max(1, max_batch_size) * merge_ratio
        raw_capacity = token_budget * merge_ratio + merge_ratio * max_chunks
        rotary_half = self.audio_tower.rotary_emb(1).size(-1)
        hidden_states = torch.zeros(
            raw_capacity, hidden_size, device=device, dtype=dtype
        )
        rotary_cos = torch.zeros(raw_capacity, rotary_half, device=device, dtype=dtype)
        rotary_sin = torch.zeros_like(rotary_cos)
        cu_len = max_chunks + 2
        segment = min(raw_capacity, 2048)
        boundaries = list(range(0, raw_capacity, segment)) + [raw_capacity]
        if len(boundaries) > cu_len:
            boundaries = [0, raw_capacity]
            segment = raw_capacity
        cu_np = torch.full((cu_len,), raw_capacity, dtype=torch.int32)
        cu_np[: len(boundaries)] = torch.tensor(boundaries, dtype=torch.int32)
        cu_np[0] = 0
        return EncoderCudaGraphCaptureInputs(
            values={
                "hidden_states": hidden_states,
                "rotary_cos": rotary_cos,
                "rotary_sin": rotary_sin,
                "cu_seqlens": cu_np.to(device),
                "max_seqlen": torch.tensor(segment, dtype=torch.int32),
            }
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        del max_batch_size, max_frames_per_batch, path
        packed, cos, sin, cu_seqlens, max_seqlen = self._encode_raw(mm_kwargs)
        return EncoderCudaGraphReplayBuffers(
            values={
                "hidden_states": packed,
                "rotary_cos": cos,
                "rotary_sin": sin,
                "cu_seqlens": cu_seqlens,
                "max_seqlen": max_seqlen,
            }
        )

    def encoder_cudagraph_forward(
        self, values: dict[str, torch.Tensor], path: str = "default"
    ) -> torch.Tensor:
        del path
        return self.audio_tower.forward_transformer(
            values["hidden_states"],
            values["rotary_cos"],
            values["rotary_sin"],
            values["cu_seqlens"],
            values["max_seqlen"],
        )

    def encoder_eager_forward(
        self, mm_kwargs: dict[str, Any], path: str = "default"
    ) -> torch.Tensor:
        del path
        packed, cos, sin, cu_seqlens, max_seqlen = self._encode_raw(mm_kwargs)
        values = {
            "hidden_states": packed,
            "rotary_cos": cos,
            "rotary_sin": sin,
            "cu_seqlens": cu_seqlens,
            "max_seqlen": max_seqlen,
        }
        return self.encoder_cudagraph_forward(values)

    def postprocess_encoder_output(
        self,
        outputs: dict[str, torch.Tensor],
        indices: list[int],
        per_item_out_tokens: list[int],
        dest: dict[int, torch.Tensor] | list[torch.Tensor | None],
        clone: bool = False,
        batch_mm_kwargs: dict[str, Any] | None = None,
    ) -> None:
        del clone
        raw = outputs["default"]
        if batch_mm_kwargs is None:
            return
        lengths = self._chunk_lengths(batch_mm_kwargs).tolist()
        counts = batch_mm_kwargs.get(_GLM_CHUNK_COUNTS_KEY)
        if counts is None:
            counts = self._chunk_counts(batch_mm_kwargs)
        counts = [int(count) for count in counts]
        merge_ratio = (
            self.config.audio_config.intermediate_size
            // self.config.audio_config.hidden_size
        )
        intermediate_size = self.config.audio_config.intermediate_size
        offset = 0
        chunk_offset = 0
        for position, index in enumerate(indices):
            parts: list[torch.Tensor] = []
            for _ in range(counts[position]):
                length = int(lengths[chunk_offset])
                raw_count = (length - 1) // 2 + 1 if length > 0 else 0
                merged = raw_count // merge_ratio
                take = merged * merge_ratio
                segment = raw[offset : offset + raw_count][:take]
                offset += raw_count
                chunk_offset += 1
                if merged > 0:
                    parts.append(
                        self.multi_modal_projector(
                            segment.reshape(-1, intermediate_size)
                        )
                    )
            dest[index] = (
                torch.cat(parts, dim=0)
                if parts
                else raw.new_empty((0, self.config.text_config.hidden_size))
            )


class GlmAsrFeatureInputs(TensorSchema):
    """Dimensions:
    - num_chunks: Number of audio chunks (flattened)
    - nmb: Number of mel bins
    - num_audios: Number of original audio files
    """

    type: Literal["audio_features"]
    input_features: Annotated[
        torch.Tensor | list[torch.Tensor],
        TensorShape("num_chunks", "nmb", "chunk_length", dynamic_dims={"chunk_length"}),
    ]
    feature_attention_mask: Annotated[
        torch.Tensor | list[torch.Tensor],
        TensorShape("num_chunks", "chunk_length", dynamic_dims={"chunk_length"}),
    ]
    chunk_counts: Annotated[
        torch.Tensor | list[torch.Tensor],
        TensorShape("num_audios"),
    ]


class GlmAsrEmbeddingInputs(TensorSchema):
    """Dimensions:
    - bn: Batch size
    - naf: Number of audio features
    - hs: Hidden size (must match the hidden size of language model
      backbone)
    """

    type: Literal["audio_embeds"] = "audio_embeds"
    audio_embeds: Annotated[
        list[torch.Tensor],
        TensorShape("bn", "naf", "hs", dynamic_dims={"naf"}),
    ]


GlmAsrInputs: TypeAlias = GlmAsrFeatureInputs | GlmAsrEmbeddingInputs


class GlmAsrMultiModalProjector(nn.Module):
    """Projects audio encoder outputs to language model hidden space.

    This projector uses a two-layer MLP to map audio features from the
    encoder's intermediate size to the language model's hidden size.
    Uses vLLM's parallel linear layers for tensor parallelism support.

    Architecture:
        - Linear layer: intermediate_size -> hidden_size * 2
        - Activation function (e.g., GELU)
        - Linear layer: hidden_size * 2 -> hidden_size
    """

    def __init__(
        self,
        config: GlmAsrConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.linear_1 = ColumnParallelLinear(
            input_size=config.audio_config.intermediate_size,
            output_size=config.text_config.hidden_size * 2,
            quant_config=quant_config,
            prefix=f"{prefix}.linear_1",
        )
        self.act = get_act_fn(config.projector_hidden_act)
        self.linear_2 = RowParallelLinear(
            input_size=config.text_config.hidden_size * 2,
            output_size=config.text_config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.linear_2",
        )

    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        hidden_states, _ = self.linear_1(audio_features)
        hidden_states = self.act(hidden_states)
        hidden_states, _ = self.linear_2(hidden_states)
        return hidden_states


def _glmasr_field_config(
    hf_inputs: Mapping[str, torch.Tensor],
) -> dict[str, MultiModalFieldConfig]:
    """Configure multimodal field batching strategy for GLM-ASR.

    Determines how to batch audio inputs based on whether chunking is used.
    When chunk_counts is present, features are flattened across chunks;
    otherwise, they are batched normally.

    Args:
        hf_inputs: Dictionary of preprocessed inputs from HuggingFace processor.

    Returns:
        Dictionary mapping field names to MultiModalFieldConfig objects \
            that specify batching behavior.

    """
    chunk_counts = hf_inputs.get("chunk_counts")
    if chunk_counts is not None:
        return dict(
            audio_embeds=MultiModalFieldConfig.batched("audio"),
            input_features=MultiModalFieldConfig.flat_from_sizes(
                "audio", chunk_counts, dim=0
            ),
            feature_attention_mask=MultiModalFieldConfig.flat_from_sizes(
                "audio", chunk_counts, dim=0, keep_on_cpu=True
            ),
            chunk_counts=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        )
    return dict(
        audio_embeds=MultiModalFieldConfig.batched("audio"),
        input_features=MultiModalFieldConfig.batched("audio"),
        feature_attention_mask=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        chunk_counts=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
    )


class GlmAsrMultiModalDataParser(MultiModalDataParser):
    """Custom parser for GLM-ASR multimodal data.

    Extends the base parser to handle GLM-ASR specific audio data formats,
    including both pre-computed audio embeddings and raw audio features.
    """

    def _parse_audio_data(
        self,
        data: dict[str, torch.Tensor] | ModalityData[Any],
    ) -> ModalityDataItems[Any, Any] | None:
        if isinstance(data, dict):
            return DictEmbeddingItems(
                data,
                modality="audio",
                required_fields={"audio_embeds"},
                fields_factory=_glmasr_field_config,
            )
        return super()._parse_audio_data(data)


class GlmAsrProcessingInfo(BaseProcessingInfo):
    """Processing information provider for GLM-ASR model.

    Provides access to model configuration, processor, and feature extractor
    needed for audio preprocessing and multimodal integration.
    """

    def get_hf_config(self) -> GlmAsrConfig:
        return self.ctx.get_hf_config(GlmAsrConfig)

    def get_hf_processor(self, **kwargs: object) -> GlmAsrProcessor:
        return self.ctx.get_hf_processor(GlmAsrProcessor, **kwargs)

    def get_feature_extractor(self, **kwargs: object) -> WhisperFeatureExtractor:
        return self.get_hf_processor(**kwargs).feature_extractor

    def get_data_parser(self):
        feature_extractor = self.get_feature_extractor()

        return GlmAsrMultiModalDataParser(
            target_sr=feature_extractor.sampling_rate,
            expected_hidden_size=self._get_expected_hidden_size(),
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": None}


class GlmAsrDummyInputsBuilder(BaseDummyInputsBuilder[GlmAsrProcessingInfo]):
    """Builder for dummy inputs used in profiling and testing.

    Generates dummy text prompts and audio data that match the expected
    format for GLM-ASR model inputs. Used for memory profiling and
    performance benchmarking.
    """

    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        num_audios = mm_counts.get("audio", 0)
        hf_processor = self.info.get_hf_processor()
        return hf_processor.audio_token * num_audios

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        feature_extractor = self.info.get_feature_extractor()
        sampling_rate = feature_extractor.sampling_rate

        max_audio_len = getattr(
            self.info.get_hf_processor(), "max_audio_len", DEFAULT_MAX_AUDIO_LEN_S
        )
        audio_len = int(max_audio_len * sampling_rate)

        return {
            "audio": self._get_dummy_audios(
                length=audio_len,
                num_audios=mm_counts.get("audio", 0),
                overrides=mm_options.get("audio"),
            )
        }


class GlmAsrMultiModalProcessor(BaseMultiModalProcessor["GlmAsrProcessingInfo"]):
    """GLM-ASR processor that inherits directly from BaseMultiModalProcessor
    for better performance and cleaner implementation.
    """

    def _calculate_chunk_counts(
        self,
        audio_list: list[Any],
        feature_extractor: WhisperFeatureExtractor,
        processor: GlmAsrProcessor,
    ) -> list[int]:
        sampling_rate = feature_extractor.sampling_rate
        chunk_length = feature_extractor.chunk_length
        max_audio_len = getattr(processor, "max_audio_len", DEFAULT_MAX_AUDIO_LEN_S)
        window_size = int(sampling_rate * chunk_length)
        max_windows = int(max_audio_len // chunk_length)

        chunk_counts = []
        for audio in audio_list:
            n_samples = len(audio) if isinstance(audio, list) else audio.shape[0]
            n_chunks = max(1, (n_samples + window_size - 1) // window_size)
            chunk_counts.append(min(n_chunks, max_windows))
        return chunk_counts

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

    def _postprocess_hf_mm_data(
        self,
        mm_data: Mapping[str, object],
        hf_processor_mm_kwargs: Mapping[str, object],
        processed_data: BatchFeature,
    ) -> BatchFeature:
        # Handle different key names from different transformers versions
        if "input_features_mask" in processed_data:
            processed_data["feature_attention_mask"] = processed_data.pop(
                "input_features_mask"
            )
        elif "input_features" in processed_data:
            # If no mask is provided, create one from input_features
            input_features = processed_data["input_features"]
            if isinstance(input_features, torch.Tensor):
                # Create a mask of all ones matching the sequence length
                mask = torch.ones(
                    input_features.shape[0],
                    input_features.shape[-1],
                    dtype=torch.long,
                )
                processed_data["feature_attention_mask"] = mask

        audio = mm_data.get("audio")
        if audio is None:
            audio_list: list[Any] = []
        elif isinstance(audio, list):
            audio_list = audio
        else:
            audio_list = [audio]
        if audio_list:
            processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)

            # Override chunk counts calculation with GLM-ASR specific logic
            chunk_counts = self._calculate_chunk_counts(
                audio_list, processor.feature_extractor, processor
            )
            processed_data["chunk_counts"] = torch.tensor(
                chunk_counts, dtype=torch.long
            )

        return processed_data

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return _glmasr_field_config(hf_inputs)

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        tokenizer = self.info.get_tokenizer()
        vocab = tokenizer.get_vocab()
        config = self.info.get_hf_config()

        audio_token = getattr(processor, "audio_token", "<|pad|>")
        audio_token_id = vocab.get(audio_token)
        if audio_token_id is None:
            audio_token_id = processor.audio_token_id

        merge_factor = getattr(config, "merge_factor", DEFAULT_MERGE_FACTOR)
        conv_params = getattr(config, "conv_params", DEFAULT_CONV_PARAMS)
        out_mm_data = out_mm_kwargs.get_data()
        feature_attention_mask = out_mm_data.get("feature_attention_mask")
        chunk_counts = out_mm_data.get("chunk_counts")

        # Pre-compute audio output lengths if feature_attention_mask is available
        audio_output_lengths: list[int] = []
        if feature_attention_mask is not None:
            # Compute output lengths for all audio items
            from .glmasr_utils import (
                _as_list_chunk_counts,
                _get_audio_output_lengths_from_mask,
            )

            if chunk_counts is not None:
                start_idx = 0
                for count in _as_list_chunk_counts(chunk_counts):
                    end_idx = start_idx + count
                    mask = feature_attention_mask[start_idx:end_idx]
                    if isinstance(mask, list):
                        mask = torch.stack(mask)

                    lengths = _get_audio_output_lengths_from_mask(
                        mask, merge_factor, conv_params
                    )
                    audio_output_lengths.append(int(lengths.sum().item()))
                    start_idx = end_idx
            else:
                # Single chunk per audio
                for idx in range(len(feature_attention_mask)):
                    mask = feature_attention_mask[idx : idx + 1]
                    if isinstance(mask, list):
                        mask = torch.tensor(mask).unsqueeze(0)
                    lengths = _get_audio_output_lengths_from_mask(
                        mask, merge_factor, conv_params
                    )
                    audio_output_lengths.append(int(lengths.sum().item()))

        def get_replacement_glmasr(item_idx: int):
            # Use pre-computed lengths if available, otherwise fall back to audio_embeds
            if audio_output_lengths:
                num_features = audio_output_lengths[item_idx]
            else:
                audio_embeds = out_mm_data.get("audio_embeds")
                if audio_embeds is not None:
                    embed = audio_embeds[item_idx]
                    assert isinstance(embed, torch.Tensor)
                    num_features = embed.shape[0]
                else:
                    raise ValueError(
                        "Either feature_attention_mask or audio_embeds must be provided"
                    )

            if num_features == 0:
                raise ValueError("Audio is too short")

            audio_tokens = [audio_token_id] * int(num_features)
            return PromptUpdateDetails.select_token_id(
                audio_tokens,
                embed_token_id=audio_token_id,
            )

        return [
            PromptReplacement(
                modality="audio",
                target=[audio_token_id],
                replacement=get_replacement_glmasr,
            )
        ]


@MULTIMODAL_REGISTRY.register_processor(
    GlmAsrMultiModalProcessor,
    info=GlmAsrProcessingInfo,
    dummy_inputs=GlmAsrDummyInputsBuilder,
)
class GlmAsrForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsPP,
    SupportsLoRA,
    SupportsTranscription,
    GlmAsrEncoderCudaGraphMixin,
):
    supported_languages = ISO639_1_SUPPORTED_LANGS

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"audio_tower.embed_positions": None}
    )

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        self.config = config
        self.multimodal_config = multimodal_config
        self.quant_config = quant_config

        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_tower = GlmAsrEncoder(
                config.audio_config,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "audio_tower"),
            )
            self.multi_modal_projector = GlmAsrMultiModalProjector(
                config,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "multi_modal_projector"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["LlamaForCausalLM"],
            )

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return "<|begin_of_audio|><|pad|><|end_of_audio|>"

        raise ValueError("Only audio modality is supported")

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model.",
            connector="multi_modal_projector.",
            tower_model="audio_tower.",
        )

    def _parse_and_validate_audio_input(self, **kwargs: object) -> GlmAsrInputs | None:
        audio_embeds = kwargs.pop("audio_embeds", None)
        if audio_embeds is not None:
            return GlmAsrEmbeddingInputs(type="audio_embeds", audio_embeds=audio_embeds)

        input_features = kwargs.pop("input_features", None)
        if input_features is None:
            return None

        return GlmAsrFeatureInputs(
            type="audio_features",
            input_features=input_features,
            feature_attention_mask=kwargs.pop("feature_attention_mask", None),
            chunk_counts=kwargs.pop("chunk_counts", None),
        )

    def _process_audio_input(
        self, audio_input: GlmAsrInputs
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if audio_input["type"] == "audio_embeds":
            return tuple(audio_input["audio_embeds"])

        input_features = audio_input["input_features"]
        feature_attention_mask = audio_input["feature_attention_mask"]
        input_lengths = self._extract_input_lengths(
            input_features, feature_attention_mask
        )
        num_chunks = int(input_lengths.numel())
        chunk_counts = _normalize_chunk_counts(
            audio_input.get("chunk_counts"), num_chunks=num_chunks
        )

        input_features = self._normalize_audio_features(
            input_features, self.audio_tower.dtype
        )
        packed, token_lengths = self.audio_tower(input_features, input_lengths)

        # GLM-ASR merges consecutive frames: 4 frames with hidden_size=1280
        # -> 1 frame with intermediate_size=5120
        hidden_size = self.config.audio_config.hidden_size
        intermediate_size = self.config.audio_config.intermediate_size
        merge_ratio = intermediate_size // hidden_size

        merged_counts = [length // merge_ratio for length in token_lengths]
        total_merged = sum(merged_counts)
        if total_merged == 0:
            empty = packed.new_empty((0, self.config.text_config.hidden_size))
            return tuple(empty for _ in chunk_counts)

        if total_merged * merge_ratio == packed.size(0):
            even_packed = packed
        elif len(token_lengths) == 1:
            even_packed = packed[: total_merged * merge_ratio]
        else:
            keep_chunks: list[torch.Tensor] = []
            offset = 0
            for length, merged in zip(token_lengths, merged_counts):
                if merged > 0:
                    keep_chunks.append(
                        torch.arange(
                            offset,
                            offset + merged * merge_ratio,
                            dtype=torch.long,
                            device="cpu",
                        )
                    )
                offset += length
            idx = async_tensor_h2d(torch.cat(keep_chunks), device=packed.device)
            even_packed = packed.index_select(0, idx)

        audio_features = self.multi_modal_projector(
            even_packed.reshape(-1, intermediate_size)
        )

        audio_token_counts: list[int] = []
        chunk_idx = 0
        for count in chunk_counts:
            audio_token_counts.append(sum(merged_counts[chunk_idx : chunk_idx + count]))
            chunk_idx += count
        return torch.split(audio_features, audio_token_counts)

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        audio_input = self._parse_and_validate_audio_input(**kwargs)
        if audio_input is None:
            return []

        masked_audio_features = self._process_audio_input(audio_input)

        return masked_audio_features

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

        hidden_states = self.language_model.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    @classmethod
    def _get_audio_token(cls, model_config: ModelConfig) -> str:
        """Get the audio token from processor.

        Similar to get_placeholder_str but returns single token.
        """
        processor = cached_processor_from_config(model_config)
        return getattr(processor, "audio_token", "<|pad|>")

    @classmethod
    def get_speech_to_text_config(
        cls, model_config: ModelConfig, task_type: str
    ) -> SpeechToTextConfig:
        processor = cached_processor_from_config(model_config)
        feature_extractor = processor.feature_extractor
        max_audio_clip_s = getattr(processor, "max_audio_len", DEFAULT_MAX_AUDIO_LEN_S)
        return SpeechToTextConfig(
            max_audio_clip_s=max_audio_clip_s,
            sample_rate=feature_extractor.sampling_rate,
        )

    @classmethod
    def get_generation_prompt(cls, stt_params: SpeechToTextParams) -> PromptType:
        """Get the generation prompt to be used for transcription requests."""
        if stt_params.task_type != "transcribe":
            raise ValueError(
                f'GLM-ASR only supports "transcribe", got {stt_params.task_type}'
            )
        audio = stt_params.audio
        model_config = stt_params.model_config
        tokenizer = cached_tokenizer_from_config(model_config)
        audio_token = cls._get_audio_token(model_config)

        user_content = (
            f"{audio_token}can you transcribe the speech into a written format?"
        )
        messages = [{"role": "user", "content": user_content}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        prompt_token_ids = tokenizer.encode(prompt)

        return TokensPrompt(
            prompt_token_ids=prompt_token_ids,
            multi_modal_data={"audio": audio},
        )
