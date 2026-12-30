# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""Inference-only Nemotron Shortcut language model for HuggingFace weights."""

from collections.abc import Iterable
from itertools import islice
from typing import cast

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.config.parallel import ParallelConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.distributed.utils import divide
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.reload import weight_update_active
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    IsHybrid,
    MambaStateShapes,
    SupportsEagle3,
    SupportsPP,
    SupportsReplaySSM,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from . import resid_fast as _resid_fast
from . import resid_quant as _resid_quant
from .gdp import (
    NemotronShortcutGDPMixer,
    gdp_replay_state_dtype,
    gdp_replay_state_shape,
    gdp_state_dtype,
    gdp_state_shape,
)
from .gdp_replay import GdpReplayTrackers, validate_gdp_replay
from .mlp import NemotronShortcutMLP
from .moe import NemotronShortcutMoE
from .sdsa import (
    SdsaAttention,
    SdsaBuffers,
    allocate_sdsa_buffers,
    get_sdsa_config,
)
from .sdsa.sdsa_cache import (
    SDSA_LAYER_TYPES,
    packed_sdsa_block_size,
)

logger = init_logger(__name__)


class NemotronShortcutAttention(nn.Module):
    def __init__(
        self,
        config: PreTrainedConfig,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        # NoPE: position information only enters the model through the GDP mixers.
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.forward_projected(*self.project(hidden_states))

    def project(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor]:
        """The input projection, which precedes the attention op."""
        qkv, _ = self.qkv_proj(hidden_states)
        return (qkv,)

    def forward_projected(self, qkv: torch.Tensor) -> torch.Tensor:
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        output, _ = self.o_proj(self.attn(q, k, v))
        return output


class NemotronShortcutSparseAttention(nn.Module):
    def __init__(
        self,
        config: PreTrainedConfig,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
        sdsa_buffers: SdsaBuffers,
    ) -> None:
        super().__init__()
        assert config.num_key_value_heads == 1, "SDSA attends over one KV head"
        assert cache_config is not None
        self.num_heads = divide(
            config.num_attention_heads, get_tensor_model_parallel_world_size()
        )
        self.head_dim = config.head_dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads,
            total_num_kv_heads=1,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        # A 128-dim query and key head: the indexer's key formats hold 128 values.
        if config.index_head_dim != 128:
            raise ValueError(
                f"SDSA serves index_head_dim 128, got {config.index_head_dim}"
            )
        self.indexer = nn.ModuleDict(
            {
                name: ReplicatedLinear(
                    config.hidden_size,
                    config.index_head_dim,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.indexer.{name}",
                )
                for name in ("q_proj", "k_proj")
            }
        )
        self.attn = SdsaAttention(
            num_heads=self.num_heads,
            sdsa_config=get_sdsa_config(
                config, cache_config.cache_dtype, self.indexer["k_proj"]
            ),
            buffers=sdsa_buffers,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
        # Looked up per call: LoRA replaces the indexer's modules after init.
        self.attn.indexer_projections = lambda: (
            self.indexer["q_proj"],
            self.indexer["k_proj"],
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.forward_projected(*self.project(hidden_states))

    def project(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The input projections, which precede the indexer and attention ops."""
        qkv, _ = self.qkv_proj(hidden_states)
        if self.attn.prefill_topk_indices is not None:
            return qkv, hidden_states
        indexer_q, _ = self.indexer["q_proj"](hidden_states)
        indexer_k, _ = self.indexer["k_proj"](hidden_states)
        return qkv, indexer_q, indexer_k

    def forward_projected(
        self,
        qkv: torch.Tensor,
        indexer_q: torch.Tensor,
        indexer_k: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q, k, v = qkv.split(
            [self.num_heads * self.head_dim, self.head_dim, self.head_dim], dim=-1
        )
        if self.attn.prefill_topk_indices is not None:
            attention_output = self.attn(None, None, q, k, v, hidden_states=indexer_q)
        else:
            assert indexer_k is not None
            attention_output = self.attn(indexer_q, indexer_k, q, k, v)
        output, _ = self.o_proj(attention_output)
        return output


class NemotronShortcutWideResidualRead(nn.Module):
    """Mixes the residual streams down to one backbone-width activation."""

    def __init__(self, config: PreTrainedConfig) -> None:
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.logit = nn.Parameter(torch.empty(self.num_streams))
        # sigmoid(logit), set once the weights are loaded.
        self.register_buffer(
            "factors",
            torch.empty(self.num_streams, dtype=torch.float32),
            persistent=False,
        )

    def process_weights_after_loading(self) -> None:
        with torch.no_grad():
            self.factors.copy_(torch.sigmoid(self.logit.float()))

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        streams = streams.unflatten(-1, (self.num_streams, -1))
        return torch.matmul(self.factors.to(streams.dtype), streams)


class NemotronShortcutWideResidualConnection(nn.Module):
    """Per-branch read and write ports into the residual streams."""

    def __init__(self, config: PreTrainedConfig) -> None:
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.retention_max_forget = config.wide_residual_retention_max_forget
        self.read_logit = nn.Parameter(torch.empty(self.num_streams))
        self.write_logit = nn.Parameter(torch.empty(self.num_streams))
        if config.wide_residual_learned_retention:
            self.retention_logit = nn.Parameter(torch.empty(self.num_streams))
        else:
            self.register_parameter("retention_logit", None)
        # The ports' factors, set once the weights are loaded: sigmoid(r_k),
        # 2 sigmoid(w_k) and gamma_k = 1 - max_forget * sigmoid(-g_k).
        factors = torch.empty(self.num_streams, dtype=torch.float32)
        self.register_buffer("read_factors", factors.clone(), persistent=False)
        self.register_buffer("write_factors", factors.clone(), persistent=False)
        self.register_buffer(
            "retention_factors",
            None if self.retention_logit is None else factors,
            persistent=False,
        )

    def process_weights_after_loading(self) -> None:
        with torch.no_grad():
            self.read_factors.copy_(torch.sigmoid(self.read_logit.float()))
            self.write_factors.copy_(2.0 * torch.sigmoid(self.write_logit.float()))
            if self.retention_logit is not None:
                self.retention_factors.copy_(
                    1.0
                    - self.retention_max_forget
                    * torch.sigmoid(-self.retention_logit.float())
                )

    def read(self, streams: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        streams = streams.unflatten(-1, (self.num_streams, -1))
        factors = self.read_factors.to(streams.dtype)
        return norm(torch.matmul(factors, streams).to(norm.weight.dtype))

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        """`Y_k = gamma_k X_k + 2 sigmoid(w_k) U` for every stream `k`."""
        streams = streams.unflatten(-1, (self.num_streams, -1))
        update = update.to(streams.dtype).unsqueeze(-2)
        write = self.write_factors.to(streams.dtype).unsqueeze(-1)
        if self.retention_factors is not None:
            retention = self.retention_factors.to(streams.dtype).unsqueeze(-1)
            streams = streams * retention
        return torch.addcmul(streams, update, write).flatten(-2)


class NemotronShortcutPlainResidualRead(nn.Module):
    """Wide-residual read for a block that carries one hidden state.

    The MTP head runs a shortcut-MoE block outside the residual streams, so the
    checkpoint has no read logits and the read is the identity.
    """

    def __init__(self, config: PreTrainedConfig | None = None) -> None:
        super().__init__()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states


class NemotronShortcutPlainResidualConnection(nn.Module):
    """Ordinary pre-norm residual behind the wide-residual port interface."""

    def __init__(self, config: PreTrainedConfig | None = None) -> None:
        super().__init__()

    def read(self, hidden_states: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        return norm(hidden_states.to(norm.weight.dtype))

    def write(self, hidden_states: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        return hidden_states + update.to(hidden_states.dtype)


class NemotronShortcutGDPLayer(nn.Module):
    def __init__(
        self,
        config: PreTrainedConfig,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
        gdp_replay_trackers: GdpReplayTrackers | None = None,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer = NemotronShortcutGDPMixer(
            config,
            model_config,
            cache_config,
            quant_config,
            prefix=f"{prefix}.mixer",
            gdp_replay_trackers=gdp_replay_trackers,
        )
        self.residual_connection = NemotronShortcutWideResidualConnection(config)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        branch_input = self.residual_connection.read(streams, self.input_layernorm)
        return self.residual_connection.write(streams, self.mixer(branch_input))


class NemotronShortcutMLPLayer(nn.Module):
    def __init__(
        self,
        config: PreTrainedConfig,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = NemotronShortcutMLP(
            config,
            config.hidden_size,
            config.intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.residual_connection = NemotronShortcutWideResidualConnection(config)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        branch_input = self.residual_connection.read(streams, self.input_layernorm)
        return self.residual_connection.write(streams, self.mlp(branch_input))


class NemotronShortcutAttentionLayer(nn.Module):
    @staticmethod
    def attention(
        config: PreTrainedConfig,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
        sdsa_buffers: SdsaBuffers | None,
    ) -> nn.Module:
        """SDSA if the model has SDSA's buffers, which it allocates when its
        config has index_topk; full attention if not."""
        if sdsa_buffers is None:
            return NemotronShortcutAttention(config, cache_config, quant_config, prefix)
        return NemotronShortcutSparseAttention(
            config, cache_config, quant_config, prefix, sdsa_buffers
        )

    def __init__(
        self,
        config,
        layer_idx,
        model_config,
        cache_config,
        quant_config,
        *_,
        prefix="",
        sdsa_buffers=None,
    ):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = self.attention(
            config, cache_config, quant_config, f"{prefix}.self_attn", sdsa_buffers
        )
        self.residual_connection = NemotronShortcutWideResidualConnection(config)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        x = self.residual_connection.read(streams, self.input_layernorm)
        return self.residual_connection.write(streams, self.self_attn(x))


class ShortcutMoELayer(nn.Module):
    """Mixer and MoE branches sharing one block.

    The routed branch reads the block input before the mixer writes back, so
    routing never observes the mixer output; the shared branch reads after.
    Subclasses own the mixer and split it at its attention or GDP op:
    `mixer_projections` runs the input projections and `mix` the rest.
    """

    def __init__(
        self,
        config: PreTrainedConfig,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
        wide_residual: bool = True,
    ) -> None:
        super().__init__()
        # The MTP head reuses this block outside the residual streams, where the
        # ports degenerate to identity reads and ordinary residual adds.
        read_cls = (
            NemotronShortcutWideResidualRead
            if wide_residual
            else NemotronShortcutPlainResidualRead
        )
        conn_cls = (
            NemotronShortcutWideResidualConnection
            if wide_residual
            else NemotronShortcutPlainResidualConnection
        )
        self.shortcut_read = read_cls(config)
        self.shortcut_input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer_residual_connection = conn_cls(config)
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = NemotronShortcutMoE(
            config,
            quant_config=quant_config,
            parallel_config=parallel_config,
            prefix=f"{prefix}.moe",
        )
        self.shortcut_post_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.moe_shortcut_post_norm
            else None
        )
        self.moe_residual_connection = conn_cls(config)

    def mixer_projections(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        raise NotImplementedError

    def mix(self, *projections: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        norm = self.shortcut_input_layernorm
        routed_input = norm(self.shortcut_read(streams).to(norm.weight.dtype))

        dispatch = self.moe.begin_staged(routed_input)
        mixer_input = self.mixer_residual_connection.read(streams, self.input_layernorm)
        projections = self.mixer_projections(mixer_input)
        # The attention or GDP op ends a piecewise CUDA graph piece, which must
        # not end with the dispatch still in flight.
        dispatch = self.moe.receive_staged(dispatch, projections)
        mixer_output = self.mix(*projections)
        streams = self.mixer_residual_connection.write(streams, mixer_output)

        shared_input = self.moe_residual_connection.read(
            streams, self.pre_moe_layernorm
        )
        # The routed experts only need ordering after the mixer. The mixer output
        # gives it, while the written streams (fp32, num_streams * hidden wide)
        # would make inductor materialize a copy of them for the opaque op.
        combine = self.moe.run_staged_experts(dispatch, mixer_output)
        moe_output = self.moe.finish_staged(combine, shared_input)
        if self.shortcut_post_norm is not None:
            moe_output = self.shortcut_post_norm(moe_output)
        return self.moe_residual_connection.write(streams, moe_output)


def _supports_expert_overlap(
    parallel: ParallelConfig | None, *, draft_mask: bool = False
) -> bool:
    if parallel is None or not parallel.enable_expert_parallel:
        return False
    dp = parallel.data_parallel_size
    # The larger GB200 runs tested overlap with draft masking disabled.
    sm100_dp = (2,) if draft_mask else (2, 4, 8)
    return (
        parallel.tensor_parallel_size == parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and not (parallel.use_ubatching or parallel.enable_eplb)
        and (
            (dp in sm100_dp and current_platform.is_device_capability(100))
            or (dp == 4 and current_platform.is_device_capability(103))
        )
    )


class ShortcutMoEAttentionLayer(ShortcutMoELayer):
    def __init__(
        self,
        config: PreTrainedConfig,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
        wide_residual: bool = True,
        sdsa_buffers: SdsaBuffers | None = None,
    ) -> None:
        super().__init__(
            config,
            layer_idx,
            model_config,
            cache_config,
            quant_config,
            parallel_config,
            prefix=prefix,
            wide_residual=wide_residual,
        )
        self.self_attn = NemotronShortcutAttentionLayer.attention(
            config, cache_config, quant_config, f"{prefix}.self_attn", sdsa_buffers
        )
        # Converted SDSA can fault in KV compaction when experts run beside it.
        self.moe.runner.early_experts = (
            _supports_expert_overlap(parallel_config)
            and isinstance(self.self_attn, NemotronShortcutSparseAttention)
            and getattr(self.self_attn.attn.core.impl, "nvfp4_native", False)
        )

    def mixer_projections(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        return self.self_attn.project(hidden_states)

    def mix(self, *projections: torch.Tensor) -> torch.Tensor:
        return self.self_attn.forward_projected(*projections)


class NemotronShortcutMoEAttentionLayer(nn.Module):
    """Attention then MoE on a plain residual.

    The MTP block under `moe_shortcut_disable_mtp`: the routed and shared
    experts both read the post-attention state.
    """

    def __init__(
        self,
        config: PreTrainedConfig,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
        sdsa_buffers: SdsaBuffers | None = None,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = NemotronShortcutAttentionLayer.attention(
            config, cache_config, quant_config, f"{prefix}.self_attn", sdsa_buffers
        )
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = NemotronShortcutMoE(
            config,
            quant_config=quant_config,
            parallel_config=parallel_config,
            prefix=f"{prefix}.moe",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states)
        )
        moe_input = self.pre_moe_layernorm(hidden_states)
        return hidden_states + self.moe(moe_input, moe_input)


class ShortcutMoEGDPLayer(ShortcutMoELayer):
    def __init__(
        self,
        config: PreTrainedConfig,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
        gdp_replay_trackers: GdpReplayTrackers | None = None,
    ) -> None:
        super().__init__(
            config,
            layer_idx,
            model_config,
            cache_config,
            quant_config,
            parallel_config,
            prefix=prefix,
        )
        self.mixer = NemotronShortcutGDPMixer(
            config,
            model_config,
            cache_config,
            quant_config,
            prefix=f"{prefix}.mixer",
            gdp_replay_trackers=gdp_replay_trackers,
        )
        self.moe.runner.early_experts = _supports_expert_overlap(parallel_config)

    def mixer_projections(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        return self.mixer.project(hidden_states)

    def mix(self, *projections: torch.Tensor) -> torch.Tensor:
        return self.mixer.forward_projected(*projections)


def check_sdsa_indexer_loaded(model: nn.Module, loaded: set[str]) -> None:
    """Refuse to serve SDSA layers whose indexer the checkpoint did not provide."""
    if weight_update_active() or getattr(model, "_sdsa_indexer_validated", False):
        return
    has_sparse = any(
        isinstance(m, NemotronShortcutSparseAttention) for m in model.modules()
    )
    if has_sparse and not any(".indexer." in name for name in loaded):
        raise ValueError(
            "The checkpoint's config has index_topk, but the checkpoint has no "
            "SDSA indexer weights. Without index_topk the model runs full "
            'attention: --hf-overrides \'{"text_config": {"index_topk": null}}\'.'
        )

    if has_sparse:
        model._sdsa_indexer_validated = True


def skip_indexer_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Skip the SDSA indexer's weights, for a model that runs full attention.
    If the checkpoint has them, warn that the config has no `index_topk`."""
    warned = False
    for name, weight in weights:
        if ".indexer." not in name:
            yield name, weight
        elif not warned:
            warned = True
            logger.warning_once(
                "The checkpoint has SDSA indexer weights, but its config has no "
                "index_topk: running full attention and ignoring the indexer. "
                "To run SDSA, set index_topk: "
                '--hf-overrides \'{"text_config": {"index_topk": 2048}}\'.',
                scope="global",
            )


def load_nemotron_shortcut_weights(
    model: nn.Module,
    weights: Iterable[tuple[str, torch.Tensor]],
    mapper: WeightsMapper,
    check_indexer: bool = True,
) -> set[str]:
    """Load weights, skipping the SDSA indexer when the model runs dense, and
    check that SDSA layers got their indexer (unless the caller checks the
    whole load itself)."""
    if not any(isinstance(m, NemotronShortcutSparseAttention) for m in model.modules()):
        weights = skip_indexer_weights(weights)
    loaded = AutoWeightsLoader(model).load_weights(weights, mapper=mapper)
    if check_indexer:
        check_sdsa_indexer_loaded(model, loaded)
    return loaded


def check_supported(vllm_config: VllmConfig) -> None:
    """Refuse deployments the GDP mixers cannot serve."""
    reasons = []
    if vllm_config.cache_config.use_replayssm:
        validate_gdp_replay(vllm_config)
    elif vllm_config.cache_config.mamba_ssm_cache_dtype == "float16":
        reasons.append(
            "FP16 GDP cache storage requires replay decode. Enable --use-replayssm "
            "or use --mamba-ssm-cache-dtype float32 with native decode"
        )
    if vllm_config.attention_config.hisparse_config is not None:
        reasons.append("HiSparse is not supported yet")
    if vllm_config.parallel_config.pipeline_parallel_size > 1:
        # `packed_sdsa_block_size` sizes the block for the whole model's row;
        # a stage's row holds only its own layers.
        reasons.append("Pipeline parallelism is not supported yet")
    if (
        vllm_config.cache_config.kv_cache_dtype_skip_layers
        and vllm_config.model_config.hf_text_config.index_topk is not None
    ):
        reasons.append("SDSA does not support --kv-cache-dtype-skip-layers")
    if reasons:
        raise ValueError(
            "Nemotron Shortcut cannot run this configuration: " + "; ".join(reasons)
        )


GDP_LAYERS = {
    "linear_attention": NemotronShortcutGDPLayer,
    "shortcut_moe_gdp": ShortcutMoEGDPLayer,
}

ALL_LAYER_TYPES = {
    **GDP_LAYERS,
    "mlp": NemotronShortcutMLPLayer,
    "full_attention": NemotronShortcutAttentionLayer,
    "shortcut_moe_attn": ShortcutMoEAttentionLayer,
}


@support_torch_compile
class NemotronShortcutTextModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        check_supported(vllm_config)
        config: PreTrainedConfig = vllm_config.model_config.hf_text_config
        self.config = config

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
        )

        # The selection buffers that every SDSA layer of the model shares.
        self.sdsa_buffers = None
        if config.index_topk is not None:
            self.sdsa_buffers = allocate_sdsa_buffers(vllm_config, config.index_topk)

        # Under --use-replayssm every GDP layer shares one set of replay trackers.
        self.gdp_replay_trackers = (
            GdpReplayTrackers() if vllm_config.cache_config.use_replayssm else None
        )

        def get_layer(prefix: str):
            layer_idx = extract_layer_index(prefix)
            layer_type = config.layer_types[layer_idx]
            args = (
                config,
                layer_idx,
                vllm_config.model_config,
                vllm_config.cache_config,
                vllm_config.quant_config,
                vllm_config.parallel_config,
            )
            if layer_type in SDSA_LAYER_TYPES:
                return ALL_LAYER_TYPES[layer_type](
                    *args, prefix=prefix, sdsa_buffers=self.sdsa_buffers
                )
            if layer_type in GDP_LAYERS:
                return GDP_LAYERS[layer_type](
                    *args, prefix=prefix, gdp_replay_trackers=self.gdp_replay_trackers
                )
            return ALL_LAYER_TYPES[layer_type](*args, prefix=prefix)

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        # The first GDP layer on this rank plans each replay step for all of
        # them, at the start of the forward.
        self.gdp_replay_planner = next(
            (
                layer.mixer.prefix
                for layer in islice(self.layers, self.start_layer, self.end_layer)
                if isinstance(getattr(layer, "mixer", None), NemotronShortcutGDPMixer)
                and layer.mixer.use_gdp_replayssm
            ),
            None,
        )
        self.residual_readout = NemotronShortcutWideResidualRead(config)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self._make_empty_streams = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size * config.wide_residual_num_streams
        )
        # Fused wide-residual boundary kernels (resid_fast.py) where the model
        # and the config allow them, and on top of them the residual / norm /
        # quant folds (resid_quant.py); both bit-identical to the compiled
        # blocks. The choice depends on the config alone, so it is part of the
        # compile-cache key.
        self.resid_fast = False
        self.resid_quant = False
        why_not = _resid_fast.model_supported(self, vllm_config)
        if why_not is not None:
            logger.info_once("fused residual off: %s", why_not, scope="global")
            return
        _resid_fast.register_ops()
        self.resid_fast = True
        logger.info_once(
            "fused residual: fused wide-residual kernels enabled (small-T kernel "
            "for T <= %d, with PDL for T <= %d)",
            _resid_fast.SMALLT_MAX,
            min(_resid_fast.SMALLT_PDL_MAX, _resid_fast.SMALLT_MAX),
            scope="global",
        )
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        if max_tokens > _resid_fast.SMALLT_MAX:
            # The fold kernels are small-T kernels.
            logger.info_once(
                "residual / quant folds off: max_num_batched_tokens %d > %d",
                max_tokens,
                _resid_fast.SMALLT_MAX,
                scope="global",
            )
            return
        _resid_quant.prepare(self, vllm_config)
        self.resid_quant = True
        logger.info_once("residual / quant folds enabled", scope="global")

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        # The streams cross PP stages in the dtype they are kept in.
        if self.config.residual_in_fp32:
            dtype = torch.float32
        return self._make_empty_streams(batch_size, dtype, device)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        aux_hidden_states: list[torch.Tensor] = []
        if get_pp_group().is_first_rank:
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
            if 0 in self.aux_hidden_state_layers:
                aux_hidden_states.append(inputs_embeds)
            # Every block reads and writes the replicated full-width stream.
            streams = inputs_embeds.repeat(1, self.config.wide_residual_num_streams)
            if self.config.residual_in_fp32:
                streams = streams.float()
        else:
            assert intermediate_tensors is not None
            streams = intermediate_tensors["hidden_states"]

        if self.gdp_replay_planner is not None:
            # The step's GDP replay bookkeeping, ahead of every in_proj, so
            # each layer's in_proj GEMM is its replay op's PDL predecessor.
            torch.ops.vllm.nemotron_shortcut_gdp_plan(streams, self.gdp_replay_planner)
        if self.resid_quant:
            hidden_states = _resid_quant.forward_backbone(
                self, streams, aux_hidden_states
            )
        elif self.resid_fast:
            hidden_states = _resid_fast.forward_backbone(
                self, streams, aux_hidden_states
            )
        else:
            layers = islice(self.layers, self.start_layer, self.end_layer)
            for i, layer in enumerate(layers, start=self.start_layer):
                streams = layer(streams)
                if i + 1 in self.aux_hidden_state_layers:
                    aux_hidden_states.append(self._read_aux_hidden(streams))

            if not get_pp_group().is_last_rank:
                return IntermediateTensors({"hidden_states": streams})

            hidden_states = self.residual_readout(streams).to(self.norm.weight.dtype)
            hidden_states = self.norm(hidden_states)

        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def _read_aux_hidden(self, streams: torch.Tensor) -> torch.Tensor:
        streams = streams.unflatten(-1, (self.config.wide_residual_num_streams, -1))
        return streams.mean(dim=-2).to(self.norm.weight.dtype)


class NemotronShortcutForCausalLM(
    nn.Module, SupportsPP, IsHybrid, SupportsEagle3, SupportsReplaySSM
):
    # Under --use-replayssm the GDP layers decode with GDP replay, which keeps
    # its own cursors and rings.
    manages_replayssm = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.mtp.": None,  # consumed by NemotronShortcutMTP
            "model.language_model.": "model.",
            "model.vision_tower.": None,
            "model.multi_modal_projector.": None,
            "model.video_patch_conv.": None,
        },
        orig_to_new_stacked={
            ".self_attn.q_proj": (".self_attn.qkv_proj", "q"),
            ".self_attn.k_proj": (".self_attn.qkv_proj", "k"),
            ".self_attn.v_proj": (".self_attn.qkv_proj", "v"),
        },
    )
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    # A parent's AutoWeightsLoader calls load_weights once per contiguous run of
    # this model's weights, so a parent that nests it clears this and checks
    # the SDSA indexer once, after the whole load.
    check_sdsa_indexer_on_load = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.model = NemotronShortcutTextModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        return self.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        calculator = (
            gdp_replay_state_dtype
            if vllm_config.cache_config.use_replayssm
            else gdp_state_dtype
        )
        return calculator(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> MambaStateShapes:
        config = vllm_config.model_config.hf_text_config
        calculator = (
            gdp_replay_state_shape
            if vllm_config.cache_config.use_replayssm
            else gdp_state_shape
        )
        shapes = calculator(
            vllm_config.parallel_config.tensor_parallel_size,
            config.gdp_num_groups,
            config.gdp_num_heads,
            config.gdp_key_head_dim,
            config.gdp_head_dim,
            config.gdp_conv_kernel,
            config.gdp_num_householder,
            vllm_config.num_speculative_tokens,
        )
        # The shared alias only describes conventional Mamba state shapes.
        return cast(MambaStateShapes, shapes)

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_packed_hybrid_block_size(
        cls,
        vllm_config: VllmConfig,
        attn_page_size_1_token: int,
        mamba_page_size: int,
        alignment: int,
    ) -> int | None:
        # Block-outer rows of SDSA pages hold several GDP states each.
        return packed_sdsa_block_size(
            vllm_config, attn_page_size_1_token, mamba_page_size, alignment
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return load_nemotron_shortcut_weights(
            self,
            weights,
            self.hf_to_vllm_mapper,
            check_indexer=self.check_sdsa_indexer_on_load,
        )
