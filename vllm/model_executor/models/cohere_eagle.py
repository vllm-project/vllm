# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from typing import cast

import torch
import torch.nn as nn
from transformers import CohereConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.commandr import (
    CohereDecoderLayer,
    CohereForCausalLM,
    LayerNorm,
    RMSNorm,
    select_norm_impl,
)

from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    get_draft_quant_config,
    maybe_prefix,
    process_eagle_weight,
)


class CohereEagleDecoderLayer(CohereDecoderLayer):
    """Eagle draft variant of CohereDecoderLayer."""

    def __init__(
        self,
        config: CohereConfig,
        cache_config=None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            config,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )


@support_torch_compile
class CohereEagleModel(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        start_layer_id: int = 0,
    ) -> None:
        super().__init__()
        assert vllm_config.speculative_config is not None
        self.config = vllm_config.speculative_config.draft_model_config.hf_config
        self.quant_config = get_draft_quant_config(vllm_config)

        # Cohere2-targeted EAGLE drafts inherit the target's sliding-window
        # attention pattern. ``CohereAttention`` resolves per-layer behavior
        # via ``config.layer_types[layer_idx]`` and the eagle layers use
        # absolute indices (target_layer_num + i), so prepend the target's
        # ``layer_types`` to the draft's so the lookup succeeds.
        target_text_config = vllm_config.model_config.hf_text_config
        if hasattr(target_text_config, "layer_types") and hasattr(
            self.config, "layer_types"
        ):
            self.config.layer_types = list(target_text_config.layer_types) + list(
                self.config.layer_types
            )

        self.vocab_size = self.config.vocab_size
        self.embed_tokens = VocabParallelEmbedding(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        self.layers = nn.ModuleList(
            [
                CohereEagleDecoderLayer(
                    self.config,
                    cache_config=vllm_config.cache_config,
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, f"layers.{i + start_layer_id}"),
                )
                for i in range(self.config.num_hidden_layers)
            ]
        )

        # Cohere EAGLE checkpoints include a bias term on the input fusion
        # projection (unlike LLaMA EAGLE which uses bias=False).
        self.fc = ReplicatedLinear(
            input_size=self.config.hidden_size * 2,
            output_size=self.config.hidden_size,
            bias=True,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "fc"),
            return_bias=False,
        )

        # Cohere EAGLE applies the configured final norm to the draft hidden
        # states before they are consumed by the logits processor.
        norm_cls, norm_eps = select_norm_impl(self.config)
        self.norm = cast(
            LayerNorm | RMSNorm,
            norm_cls(
                param_shape=(self.config.hidden_size),
                eps=norm_eps,
            ),
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_embeds = self.embed_tokens(input_ids)
        hidden_states = self.fc(torch.cat((input_embeds, hidden_states), dim=-1))
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states, hidden_states


class EagleCohereForCausalLM(CohereForCausalLM):
    # Flags checked by the speculative proposer to decide whether to share
    # embed_tokens / lm_head with the target model. Cohere EAGLE checkpoints
    # use tied embeddings so these weights are absent from the draft file.
    has_own_embed_tokens = False
    has_own_lm_head = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        assert vllm_config.speculative_config is not None
        self.config = vllm_config.speculative_config.draft_model_config.hf_config
        skip_prefixes: dict[str, str | None] = {"lm_head": None}
        if self.config.tie_word_embeddings:
            skip_prefixes["model.embed_tokens."] = None
        self.hf_to_vllm_mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_prefix=skip_prefixes
        )
        target_layer_num = vllm_config.model_config.get_total_num_hidden_layers()
        self.model = CohereEagleModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
            start_layer_id=target_layer_num,
        )

        logit_scale = getattr(self.config, "logit_scale", 1.0)
        self.logits_processor = LogitsProcessor(
            self.config.vocab_size, scale=logit_scale
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is not None:
            raise NotImplementedError(
                f"{type(self).__name__} does not support multimodal inputs yet."
            )
        return self.model(input_ids, positions, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        def _track_and_forward(inputs):
            name, weight = inputs
            process_eagle_weight(self, name)
            return name, weight

        loader = AutoWeightsLoader(self)

        loaded_weight_names = loader.load_weights(
            map(_track_and_forward, weights), mapper=self.hf_to_vllm_mapper
        )

        # Embed tokens are tied with the target model and therefore not
        # present in the EAGLE checkpoint; mark them as loaded explicitly to
        # avoid a spurious "weight not found" warning from the default
        # weight loader.
        loaded_weight_names.add("model.embed_tokens.weight")
        return loaded_weight_names
