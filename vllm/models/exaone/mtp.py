# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EXAONE MTP drafters.

Each projects `[norm(embedding), norm(target hidden)]` with `fc` and runs one
decoder layer of the target's kind.
"""

from collections.abc import Iterable, Iterator
from typing import ClassVar

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
    _require_is_multimodal,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    _merge_multimodal_embeddings,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors

from .base import ExaoneDecoderLayer, ExaoneForCausalLMBase, apply_final_norm
from .config import get_num_mtp_layers
from .exaone4 import Exaone4DecoderLayer
from .exaone_moe import ExaoneMoeDecoderLayer


class ExaoneMultiTokenPredictor(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        decoder_layer_cls: type[ExaoneDecoderLayer],
        prefix: str = "",
    ) -> None:
        super().__init__()
        hf_config = vllm_config.model_config.hf_config
        config = hf_config.get_text_config()
        quant_config = vllm_config.quant_config

        num_mtp_layers = get_num_mtp_layers(hf_config)
        if not num_mtp_layers:
            raise ValueError(
                "This EXAONE checkpoint has no MTP layers "
                "(`num_nextn_predict_layers` is 0 or missing)."
            )
        self.num_mtp_layers = num_mtp_layers
        self.pre_norm = decoder_layer_cls.pre_norm

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
        )
        self.fc = ColumnParallelLinear(
            config.hidden_size * 2,
            config.hidden_size,
            gather_output=True,
            bias=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc",
        )
        self.layers = nn.ModuleList(
            decoder_layer_cls(
                config,
                cache_config=vllm_config.cache_config,
                quant_config=quant_config,
                is_mtp=True,
                prefix=f"{prefix}.layers.{idx}",
            )
            for idx in range(self.num_mtp_layers)
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_embedding = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        hidden_states = self.fc(torch.cat([inputs_embeds, hidden_states], dim=-1))

        layer = self.layers[spec_step_idx % self.num_mtp_layers]
        hidden_states, residual = layer(
            positions=positions, hidden_states=hidden_states, residual=None
        )
        return apply_final_norm(self.norm, hidden_states, residual, self.pre_norm)


class ExaoneMTPBase(nn.Module):
    decoder_layer_cls: ClassVar[type[ExaoneDecoderLayer]]
    # Where the target checkpoint keeps the text model whose embedding the
    # drafter shares.
    target_text_prefix: ClassVar[str] = "model."

    hf_to_vllm_mapper = ExaoneForCausalLMBase.hf_to_vllm_mapper

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        hf_config = vllm_config.model_config.hf_config
        config = hf_config.get_text_config()
        self.config = hf_config

        self.model = ExaoneMultiTokenPredictor(
            vllm_config=vllm_config,
            decoder_layer_cls=self.decoder_layer_cls,
            prefix=maybe_prefix(prefix, "mtp"),
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if getattr(hf_config, "tie_word_embeddings", False):
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
        **kwargs: object,
    ) -> torch.Tensor:
        return self.model(
            input_ids, positions, hidden_states, inputs_embeds, spec_step_idx
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    @classmethod
    def _select_mtp_weights(
        cls,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Keep the drafter's `mtp.*` tensors plus the target's embedding and
        `lm_head`; skip every other target tensor."""
        embed_prefix = f"{cls.target_text_prefix}embed_tokens."
        for name, weight in weights:
            if name.startswith("mtp."):
                yield "model." + name.removeprefix("mtp."), weight
            elif name.startswith(embed_prefix):
                yield "model.embed_tokens." + name.removeprefix(embed_prefix), weight
            elif name.startswith("lm_head."):
                yield name, weight

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(
            self._select_mtp_weights(weights), mapper=self.hf_to_vllm_mapper
        )


@support_torch_compile
class ExaoneMoeMTP(ExaoneMTPBase):
    decoder_layer_cls = ExaoneMoeDecoderLayer


@support_torch_compile
class Exaone4_5_MTP(ExaoneMTPBase, SupportsMultiModal):
    """Takes the target's merged multimodal embeddings; has no processor."""

    decoder_layer_cls = Exaone4DecoderLayer
    target_text_prefix = "model.language_model."

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids, self.model.embed_input_ids, is_multimodal=is_multimodal
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds

        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=_require_is_multimodal(is_multimodal),
        )
