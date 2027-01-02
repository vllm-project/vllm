# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Flint model on Intel XPU (BF16 safetensors checkpoints).

Flint is a Qwen3-MoE-style decoder with learned attention sinks, hybrid
sliding-window/full attention (full layers use no RoPE), dense SwiGLU MLPs on
`mlp_only_layers`, sigmoid top-k routing with renormalized weights, and an
ungated shared expert.

The XPU model is built from vLLM's shared layers (parallel linears,
`FusedMoEFactory` -> `XPUExperts`, the shared `Attention` with sinks and a
per-layer sliding window -> FLASH_ATTN) and the XPU copies of Flint's Triton
kernels in `xpu/ops` (RMSNorm, fused add-RMSNorm, SiLU-and-mul, and the fused
q/k-norm + RoPE + KV-cache write). The forward mirrors the stock-layer path of
`flint/model.py`: the fused kernel writes the KV cache, then
`unified_attention_with_output` runs the backend on it. Nothing is imported
from `flint/model.py` or `flint/ops/`.
"""

import glob
import os
from collections.abc import Iterable

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import (
    unified_attention_with_output,
)
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.repo_utils import any_pattern_in_repo_files

from ..configs import FlintConfig
from .ops.norm import RMSNorm, silu_and_mul
from .ops.qk_norm_rope import qk_norm_rope_cache

# The fused cache write stores K/V unchanged, so the cache must be bf16.
_KV_CACHE_DTYPES = ("auto", "bfloat16")


def _is_gguf_checkpoint(model: str, revision: str | None) -> bool:
    """Whether `model` (a .gguf file, a local directory or a hub repo) is a
    GGUF checkpoint; lists files only, never downloads."""
    if os.path.isfile(model):
        return model.endswith(".gguf")
    if os.path.isdir(model):
        return bool(glob.glob(os.path.join(model, "*.gguf")))
    return any_pattern_in_repo_files(model, ["*.gguf"], revision=revision)


def _check_supported(vllm_config: VllmConfig) -> None:
    """Fail loudly on configurations the XPU Flint model does not serve."""
    model_config = vllm_config.model_config
    if model_config.dtype != torch.bfloat16:
        raise ValueError(
            f"Flint on XPU supports only --dtype bfloat16, got {model_config.dtype}."
        )
    if vllm_config.quant_config is not None:
        raise NotImplementedError(
            "Flint on XPU supports only the BF16 checkpoint; quantization "
            f"{vllm_config.quant_config.get_name()!r} is not supported."
        )
    if _is_gguf_checkpoint(model_config.model, model_config.revision):
        raise NotImplementedError(
            "Flint NVFP4 GGUF checkpoints are not supported on XPU yet; "
            "use the BF16 checkpoint RecursiveSI/flint."
        )
    cache_config = vllm_config.cache_config
    if cache_config.cache_dtype not in _KV_CACHE_DTYPES:
        raise ValueError(
            "Flint on XPU supports only a bfloat16 KV cache "
            f"(--kv-cache-dtype auto|bfloat16), got {cache_config.cache_dtype!r}."
        )
    if envs.VLLM_BATCH_INVARIANT:
        raise NotImplementedError(
            "Flint on XPU does not support VLLM_BATCH_INVARIANT=1: it needs the "
            "FLASH_ATTN backend, which is not batch-invariant on XPU."
        )


class FlintMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x, _ = self.down_proj(silu_and_mul(gate_up))
        return x


class FlintSparseMoeBlock(nn.Module):
    def __init__(self, config: FlintConfig, prefix: str = "") -> None:
        super().__init__()
        self.gate = GateLinear(
            config.hidden_size,
            config.num_experts,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )
        self.shared_expert = FlintMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.shared_expert_intermediate_size,
            reduce_results=False,
            prefix=f"{prefix}.shared_expert",
        )
        self.experts = FusedMoEFactory(
            shared_experts=self.shared_expert,
            gate=self.gate,
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            scoring_func=config.router_score_function,
            quant_config=None,
            prefix=f"{prefix}.experts",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.experts(hidden_states=hidden_states, router_logits=hidden_states)


class FlintAttention(nn.Module):
    def __init__(
        self,
        config: FlintConfig,
        layer_idx: int,
        cache_config: CacheConfig | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        self.head_dim = config.head_dim
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=config.attention_bias,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.rotary_emb = None
        if layer_idx not in config.no_rope_layer_indices:
            # Only its cos|sin table is used, by the fused kernel. Kept in fp32
            # like the reference implementation; get_rope memoizes, so all
            # layers share one table.
            self.rotary_emb = get_rope(
                self.head_dim,
                max_position=config.max_position_embeddings,
                rope_parameters=config.rope_parameters,
                dtype=torch.float32,
            )
            assert self.rotary_emb.is_neox_style
            assert self.rotary_emb.rotary_dim == self.head_dim
        is_sliding = config.layer_types[layer_idx] == "sliding_attention"
        # XPU FLASH_ATTN reads the sinks in the activation dtype; an fp32 sink
        # tensor would be read as bf16 pairs (wrong sink per head). The
        # checkpoint stores them in bf16, so this is exact.
        self.softmax_offset = make_attention_sink(self.num_heads, torch.bfloat16)
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            per_layer_sliding_window=config.sliding_window if is_sliding else None,
            prefix=f"{prefix}.attn",
            sinks=self.softmax_offset,
        )
        # The fused kernel writes the KV cache itself, in the FLASH_ATTN
        # layout, and then calls the attention backend directly.
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

        if not isinstance(self.attn.impl, FlashAttentionImpl):
            raise NotImplementedError(
                "Flint on XPU requires the FLASH_ATTN attention backend, got "
                f"{type(self.attn.impl).__name__}."
            )

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        k_cache, v_cache, layer_slots = self._cache_views()
        q = qk_norm_rope_cache(
            qkv,
            positions,
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm.variance_epsilon,
            None if self.rotary_emb is None else self.rotary_emb.cos_sin_cache,
            k_cache,
            v_cache,
            layer_slots,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
        )
        num_tokens = qkv.shape[0]
        attn_output = torch.empty_like(q)
        _, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        unified_attention_with_output(
            q.view(num_tokens, self.num_heads, self.head_dim),
            k.view(num_tokens, self.num_kv_heads, self.head_dim),
            v.view(num_tokens, self.num_kv_heads, self.head_dim),
            attn_output.view(num_tokens, self.num_heads, self.head_dim),
            self.attn.layer_name,
        )
        output, _ = self.o_proj(attn_output)
        return output

    def _cache_views(
        self,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """(k_cache, v_cache, slot_mapping) for the fused cache write, with the
        caches as [blocks, block_size, kv_heads, head_dim] views; all None while
        the KV cache is unallocated (memory profiling)."""
        kv_cache = self.attn.kv_cache
        if kv_cache.numel() == 0:
            return None, None, None
        # As in FlashAttentionImpl.do_kv_cache_update:
        # (B, H, N, 2D) -> (B, N, H, D)
        k_cache, v_cache = kv_cache.transpose(1, 2).split(self.head_dim, dim=-1)
        slot_mapping = get_forward_context().slot_mapping
        assert isinstance(slot_mapping, dict)
        return k_cache, v_cache, slot_mapping.get(self.attn.layer_name)


class FlintDecoderLayer(nn.Module):
    def __init__(
        self,
        config: FlintConfig,
        cache_config: CacheConfig | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        layer_idx = extract_layer_index(prefix)
        self.self_attn = FlintAttention(
            config, layer_idx, cache_config, prefix=f"{prefix}.self_attn"
        )
        self.mlp: FlintMLP | FlintSparseMoeBlock
        if layer_idx in config.mlp_only_layers:
            self.mlp = FlintMLP(
                config.hidden_size, config.intermediate_size, prefix=f"{prefix}.mlp"
            )
        else:
            self.mlp = FlintSparseMoeBlock(config, prefix=f"{prefix}.mlp")
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class FlintModel(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: FlintConfig = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: FlintDecoderLayer(config, cache_config, prefix=prefix),
            prefix=f"{prefix}.layers",
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        else:
            hidden_states = (
                inputs_embeds
                if inputs_embeds is not None
                else self.embed_input_ids(input_ids)
            )
            residual = None
        for layer in self.layers[self.start_layer : self.end_layer]:
            hidden_states, residual = layer(positions, hidden_states, residual)
        if self.end_layer != len(self.layers):
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


# Same interfaces as the CUDA class: vLLM caches model info per registered
# architecture, not per platform.
class FlintForCausalLM(nn.Module, SupportsPP):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".mlp.gate_proj": (".mlp.gate_up_proj", 0),
            ".mlp.up_proj": (".mlp.gate_up_proj", 1),
            ".shared_expert.gate_proj": (".shared_expert.gate_up_proj", 0),
            ".shared_expert.up_proj": (".shared_expert.gate_up_proj", 1),
        }
    )
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        _check_supported(vllm_config)
        config: FlintConfig = vllm_config.model_config.hf_config
        self.config = config
        self.model = FlintModel(vllm_config, prefix=maybe_prefix(prefix, "model"))
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


__all__ = ["FlintForCausalLM"]
