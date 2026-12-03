# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Text inference for fixed-count SenseNova Loop checkpoints with optional mHC."""

from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.sensenova_awq_embedding import lookup
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFunc
from vllm.model_executor.layers.sensenova_loop_mhc import MHCRouter
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
)
from vllm.sequence import IntermediateTensors

from .interfaces import HasInnerState, IsHybrid, SupportsMRoPE
from .qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5ForCausalLMBase,
    Qwen3_5Model,
    Qwen3_5RMSNorm,
)
from .utils import AutoWeightsLoader, maybe_prefix


class SenseNovaLoopDecoderLayer(Qwen3_5DecoderLayer):
    def __init__(self, vllm_config: VllmConfig, layer_type: str, prefix: str) -> None:
        super().__init__(vllm_config, layer_type, prefix)
        config = vllm_config.model_config.hf_text_config
        self.physical_index = config.loop_physical_indices[self.layer_idx]
        self.mhc = config.mhc
        self.mhc_active = self.mhc is not None and (
            self.mhc["start"] <= self.physical_index < self.mhc["end"]
        )
        if self.mhc_active:
            self.mhc_attn = MHCRouter(config.hidden_size, self.mhc)
            self.mhc_ffn = MHCRouter(config.hidden_size, self.mhc)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.mhc_active:
            return super().forward(hidden_states, residual, positions, **kwargs)
        if residual is not None:
            hidden_states = hidden_states + residual
        streams = self.mhc["streams"]
        if self.physical_index == self.mhc["start"]:
            hidden_states = hidden_states.unsqueeze(-2).expand(-1, streams, -1)
        else:
            hidden_states = hidden_states.unflatten(-1, (streams, -1))
        branch, post, mix = self.mhc_attn(hidden_states)
        branch = self.input_layernorm(branch.contiguous())
        if self.layer_type == "linear_attention":
            branch = self.linear_attn(hidden_states=branch)
        else:
            branch = self.self_attn(hidden_states=branch, positions=positions)
        hidden_states = MHCRouter.merge(hidden_states, branch, post, mix)
        branch, post, mix = self.mhc_ffn(hidden_states)
        branch = self.mlp(self.post_attention_layernorm(branch.contiguous()))
        hidden_states = MHCRouter.merge(hidden_states, branch, post, mix)
        if self.physical_index == self.mhc["end"] - 1:
            hidden_states = hidden_states.mean(-2)
        else:
            hidden_states = hidden_states.flatten(-2)
        return hidden_states, None



class PackedEmbedding(nn.Module):
    def __init__(self, vocab, dim, group_size):
        super().__init__()
        self.group_size = group_size
        for name, shape, dtype in (
            ("qweight", (vocab, dim // 8), torch.int32),
            ("qzeros", (vocab, dim // group_size // 8), torch.int32),
            ("scales", (vocab, dim // group_size), torch.float16),
        ):
            self.register_parameter(name, nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False))

    def forward(self, ids):
        return lookup(ids, self.qweight, self.qzeros, self.scales, group_size=self.group_size)


def share_stateless_weights(source, dest):
    # Never replace the attention/cache owners or either registered prefix.
    for name in ("mlp", "input_layernorm", "post_attention_layernorm", "mhc_attn", "mhc_ffn"):
        if hasattr(source, name):
            setattr(dest, name, getattr(source, name))
    if source.layer_type == "full_attention":
        a, b = source.self_attn, dest.self_attn
        for name in ("qkv_proj", "o_proj", "q_norm", "k_norm", "rotary_emb"):
            setattr(b, name, getattr(a, name))
        # FlashAttention mutates its quantization scales in place on load;
        # a fill_ on a meta buffer never materializes storage. Keep private
        # copies without replacing the attention object or sharing its KV.
        for name in ("_q_scale", "_k_scale", "_v_scale", "_prob_scale"):
            setattr(b.attn, name, getattr(a.attn, name).clone())
    else:
        a, b = source.linear_attn, dest.linear_attn
        for name in ("conv1d", "in_proj_qkvz", "in_proj_ba", "norm", "out_proj", "A_log", "dt_bias"):
            setattr(b, name, getattr(a, name))


class SenseNovaLoopModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.config = vllm_config.model_config.hf_text_config
        self.quant_config = vllm_config.quant_config
        self.vocab_size = self.config.vocab_size
        self.embed_tokens = PackedEmbedding(self.vocab_size, self.config.hidden_size, 128)
        self.layers = nn.ModuleList()
        first = {}
        for i, (physical, kind) in enumerate(zip(self.config.loop_physical_indices, self.config.layer_types, strict=True)):
            layer_prefix = f"{prefix}.layers.{i}"
            if physical in first:
                # Keep execution-layer metadata but do not allocate duplicate weights.
                with torch.device("meta"):
                    layer = SenseNovaLoopDecoderLayer(vllm_config, kind, layer_prefix)
                share_stateless_weights(first[physical], layer)
            else:
                layer = first[physical] = SenseNovaLoopDecoderLayer(vllm_config, kind, layer_prefix)
            self.layers.append(layer)
        unbound = [n for n, t in (*self.named_parameters(), *self.named_buffers()) if t.is_meta]
        if unbound:
            raise RuntimeError(f"Unbound model tensors on meta device: {unbound}")
        self.norm = Qwen3_5RMSNorm(
            self.config.hidden_size, eps=self.config.rms_norm_eps
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = (
            self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        )
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(hidden_states, residual, positions)
        if residual is None:
            return self.norm(hidden_states)
        return self.norm(hidden_states, residual)[0]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=Qwen3_5Model.hf_to_vllm_mapper
        )


class SenseNovaLoopForConditionalGeneration(
    nn.Module, HasInnerState, IsHybrid, SupportsMRoPE
):
    packed_modules_mapping = Qwen3_5ForCausalLMBase.packed_modules_mapping

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return Qwen3_5ForCausalLMBase.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return Qwen3_5ForCausalLMBase.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return Qwen3_5ForCausalLMBase.get_mamba_state_copy_func()

    get_mrope_input_positions = Qwen3_5ForCausalLMBase.get_mrope_input_positions

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.config = self.model_config.hf_text_config
        if (
            vllm_config.parallel_config.pipeline_parallel_size != 1
            or vllm_config.parallel_config.tensor_parallel_size != 1
            or vllm_config.quant_config is None
            or self.config.tie_word_embeddings
            or vllm_config.speculative_config is not None
            or vllm_config.lora_config is not None
            or getattr(self.config, "layer_scale", False)
        ):
            raise ValueError(
                "Experimental SenseNova AWQ requires quantized single-GPU text inference "
                "without pipeline parallelism, LoRA, speculation or layer_scale"
            )
        self.quant_config = vllm_config.quant_config
        self.scheduler_config = vllm_config.scheduler_config
        self.model = SenseNovaLoopModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
            quant_config=self.quant_config,
        )
        if self.config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(self.config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        destinations: dict[int, int] = {}
        for execution, physical in enumerate(self.config.loop_physical_indices):
            destinations.setdefault(physical, execution)

        def expanded_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for name, weight in weights:
                name = name.replace("model.language_model.", "model.", 1)
                if name == "model.loop_gate.logits":
                    continue
                if name.startswith(("model.visual.", "visual.", "mtp.")):
                    continue
                if name.startswith("model.layers."):
                    _, _, index, suffix = name.split(".", 3)
                    execution = destinations[int(index)]
                    yield f"model.layers.{execution}.{suffix}", weight
                else:
                    yield name, weight

        loaded = AutoWeightsLoader(self).load_weights(expanded_weights())
        missing = set(dict(self.named_parameters())) - loaded
        if missing:
            raise ValueError(f"Uninitialized SenseNova AWQ parameters: {sorted(missing)}")
        return loaded
