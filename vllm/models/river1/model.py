# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""River-1 causal LM.

Every sublayer reads its input from several residual streams and writes its
output back through a hyper-connection. Short convolutions over the attention
keys (or MLA latent) and both sublayer outputs keep their last inputs, and
Engram its last tokens, in a per-layer `PagedConvState`.
"""

from collections.abc import Iterable

import regex as re
import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import SupportsQuant
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    maybe_prefix,
)
from vllm.models.inkling.nvidia.sconv_swa_attn import PagedConvState
from vllm.transformers_utils.configs.river1 import River1Config
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

from .attention import River1Attention, River1RotaryEmbedding
from .engram import TOKEN_STREAM_WIDTH, River1Engram, River1NgramHash
from .hyper_connection import River1HyperConnection, River1StreamReadout
from .layers import River1GatedNorm, River1ShortConv
from .moe import River1MoE, River1SharedExpert, River1SharedExperts

ATTN_STREAM, MLP_STREAM, TOKEN_STREAM = 1, 2, 3


class River1DecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_idx: int,
        rotary_emb: River1RotaryEmbedding,
        engram_spec: dict | None,
        prefix: str,
    ) -> None:
        super().__init__()
        config: River1Config = vllm_config.model_config.hf_config
        hidden_size, kernel_size = config.hidden_size, config.short_conv_kernel
        if config.layer_types[layer_idx] == "full_attention":
            kv_width = config.global_mla_latent_dim
        else:
            tp_size = get_tensor_model_parallel_world_size()
            kv_width = config.local_kv_heads * config.head_dim // tp_size
        stream_widths = [kv_width, hidden_size, hidden_size]

        self.engram = None
        if layer_idx in config.engram_layers:
            assert engram_spec is not None
            stream_widths.append(TOKEN_STREAM_WIDTH)
            num_rows = config.engram_config["table_rows"][str(layer_idx)]
            self.engram = River1Engram(
                vllm_config, engram_spec, num_rows, f"{prefix}.engram"
            )
        self.conv_state = PagedConvState(
            num_kv_heads=1,
            stream_widths=stream_widths,
            kernel_size=kernel_size,
            prefix=f"{prefix}.conv_state",
            sparse_history=True,
        )
        self.attn_mhc = River1HyperConnection(config)
        self.attn = River1Attention(
            vllm_config, layer_idx, self.conv_state, rotary_emb, f"{prefix}.attn"
        )
        self.sconv_attn = River1ShortConv(
            hidden_size, kernel_size, self.conv_state, ATTN_STREAM
        )
        self.mlp_mhc = River1HyperConnection(config)
        self.shared = River1SharedExperts(
            River1SharedExpert(config, vllm_config.quant_config, f"{prefix}.shared.{i}")
            for i in range(config.num_shared_experts)
        )
        self.mlp = River1MoE(vllm_config, layer_idx, self.shared, f"{prefix}.mlp")
        self.sconv_mlp = River1ShortConv(
            hidden_size, kernel_size, self.conv_state, MLP_STREAM
        )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        engram_rows: torch.Tensor | None,
    ) -> torch.Tensor:
        """`x`: `[T, streams, hidden]` residual streams."""
        if self.engram is not None:
            assert engram_rows is not None
            x = self.engram(x, engram_rows)
        h, post, comb = self.attn_mhc.pre(x)
        h = self.sconv_attn(self.attn(h, positions), positions)
        x = self.attn_mhc.post(h, x, post, comb)
        h, post, comb = self.mlp_mhc.pre(x)
        h = self.sconv_mlp(self.mlp(h), positions)
        return self.mlp_mhc.post(h, x, post, comb)


class River1Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        model_config = vllm_config.model_config
        quant_config = vllm_config.quant_config
        config: River1Config = model_config.hf_config
        self.config = config
        # Layers pass their own window; global ones must not inherit a default.
        vllm_config.cache_config.sliding_window = None

        engram_spec = None
        if config.engram_layers:
            engram_spec = get_hf_file_to_dict(
                config.engram_file, model_config.model, model_config.revision
            )
            if engram_spec is None:
                raise ValueError(
                    f"River-1 Engram layers need {config.engram_file!r} from "
                    f"{model_config.model!r}"
                )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )
        self.embed_norm = River1GatedNorm(config, quant_config, f"{prefix}.embed_norm")
        rotary_emb = River1RotaryEmbedding(config, model_config.max_model_len)
        self.layers = nn.ModuleList(
            River1DecoderLayer(
                vllm_config, i, rotary_emb, engram_spec, f"{prefix}.layers.{i}"
            )
            for i in range(config.num_hidden_layers)
        )
        self.ngram_hash = None
        if engram_spec is not None:
            first_layer = self.layers[config.engram_layers[0]]
            self.ngram_hash = River1NgramHash(
                engram_spec, first_layer.conv_state, TOKEN_STREAM
            )
            self.engram_order = [layer["layer"] for layer in engram_spec["layers"]]
        self.readout = River1StreamReadout(config)
        self.norm = River1GatedNorm(config, quant_config, f"{prefix}.norm")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        engram_rows: dict[int, torch.Tensor] = {}
        if self.ngram_hash is not None:
            if input_ids is None:
                raise ValueError("River-1 Engram hashes token ids, not embeddings")
            rows = self.ngram_hash(input_ids, positions)
            engram_rows = dict(zip(self.engram_order, rows))
            for layer_idx, layer_rows in engram_rows.items():
                self.layers[layer_idx].engram.prefetch(layer_rows)
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        x = self.embed_norm(inputs_embeds)
        x = x[:, None].expand(-1, self.config.mhc_streams, -1).contiguous()
        for layer_idx, layer in enumerate(self.layers):
            x = layer(x, positions, engram_rows.get(layer_idx))
        return self.norm(self.readout(x))


_EXPERT_PROJS = {"w_gate": "gate_proj", "w_up": "up_proj", "w_down": "down_proj"}
_LINEAR_WEIGHT = re.compile(r"(^|\.)(w_\w+|attn_gate|router|wkv|output_proj)$")


def _to_linear_layout(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Split the stacked experts, and transpose the `[in, out]` linear weights."""
    for name, weight in weights:
        mlp, is_expert, proj = name.partition(".expert_mlp.")
        if is_expert:
            for expert, expert_weight in enumerate(weight.unbind()):
                expert_name = f"{mlp}.experts.{expert}.{_EXPERT_PROJS[proj]}"
                yield f"{expert_name}.weight", expert_weight.t()
        elif _LINEAR_WEIGHT.search(name):
            yield f"{name}.weight", weight.t()
        else:
            yield name, weight


class River1ForCausalLM(nn.Module, SupportsQuant):
    hf_to_vllm_mapper = WeightsMapper(
        weights_transforms=[_to_linear_layout],
        orig_to_new_regex={
            re.compile(r"\.(attn|mlp)\.mhc\."): r".\1_mhc.",
            re.compile(r"\.(attn|mlp)\.(norm|gated_norm)\."): r".\1.input_norm.\2.",
        },
        orig_to_new_prefix={
            "token_embed": "model.embed_tokens.weight",
            "output_proj.": "lm_head.",
            "embed.": "model.embed_norm.",
            "final.mhc.": "model.readout.",
            "final.": "model.norm.",
            "layers.": "model.layers.",
        },
        orig_to_new_suffix={".engram.table": ".engram.table.weight"},
        orig_to_new_stacked={
            **{f".weight.{lag}": (".weight", lag) for lag in range(4)},
            **{
                f".shared.{i}.{name}.": (f".shared.{i}.gate_up.", shard)
                for i in range(2)
                for shard, name in enumerate(("w_gate", "w_up"))
            },
        },
    )
    packed_modules_mapping = {"gate_up": ["w_gate", "w_up"]}

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: River1Config = vllm_config.model_config.hf_config
        self.config = config
        self.model = River1Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
