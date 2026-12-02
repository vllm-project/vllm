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
"""Transformers modeling backend mixins for pooling models."""

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoModelForSequenceClassification

from vllm.config.utils import getattr_iter
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.model_executor.models.deberta import (
    VLLM_DEBERTA_ATTN_IMPL,
    DeBERTaAttention,
    PackedSequences,
    relative_position_indices,
)
from vllm.model_executor.models.interfaces import SupportsCrossEncoding
from vllm.model_executor.models.interfaces_base import VllmModelForPooling, attn_type
from vllm.platforms import current_platform

from .base import Base

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class ClassifierWithReshape(nn.Module):
    """Token extraction has already been applied in `pooler.pooling`.

    Add dim to match expected input shape of `classifier.forward`, and remove it
    again if the classifier is applied at every position (e.g. LayoutLMv3's).
    """

    def forward(self, *args, **kwargs):
        if len(args) > 0:
            args = (args[0].unsqueeze(1), *args[1:])
        output = super().forward(*args, **kwargs)
        return output.squeeze(1) if output.dim() == 3 else output


@attn_type("encoder_only")
class DebertaEncoderMixin(Base):
    """Run HF DeBERTa layers with vLLM attention on packed full prompts."""

    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = ""):
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError(
                "DeBERTa encoders require tensor and pipeline parallel size 1"
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if not current_platform.uses_standalone_cpu_model_runner():
            self.get_model_state_cls = self._model_state_cls

    @staticmethod
    def _model_state_cls():
        from vllm.v1.worker.gpu.model_states.default import DefaultModelState

        class DebertaModelState(DefaultModelState):
            def prepare_inputs(self, input_batch, req_states) -> dict[str, Tensor]:
                lengths = torch.from_numpy(input_batch.num_scheduled_tokens)
                return {"sequence_lengths_cpu": lengths}

        return DebertaModelState

    def _patch_config(self) -> None:
        self._from_config_kwargs["config"]._attn_implementation = VLLM_DEBERTA_ATTN_IMPL
        self.config.dtype = torch.get_default_dtype()

    def _decorate_for_torch_compile(self) -> None:
        return  # Execution groups depend on scheduled prompt lengths.

    def _create_attention_instances(self, prefix: str = "") -> None:
        encoder = self.model.encoder
        indices = relative_position_indices(
            encoder, self.model_config.max_model_len, self.device_config.device
        )
        self.register_buffer("relative_indices", indices, persistent=False)
        for layer in encoder.layer:
            layer.attention = DeBERTaAttention(layer.attention)

    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        intermediate_tensors=None,
        inputs_embeds: Tensor | None = None,
        *,
        sequence_lengths_cpu: Tensor | None = None,
        **kwargs,
    ) -> Tensor:
        tokens = inputs_embeds if inputs_embeds is not None else input_ids
        assert tokens is not None
        if sequence_lengths_cpu is None:  # Standalone CPU runner.
            assert positions.is_cpu
            starts = (positions.flatten() == 0).nonzero().flatten()
            sequence_lengths_cpu = starts.diff(append=starts.new_tensor([len(tokens)]))
        assert sequence_lengths_cpu.is_cpu
        sequences = PackedSequences(sequence_lengths_cpu.tolist())
        total = sequences.num_tokens
        key = "inputs_embeds" if inputs_embeds is not None else "input_ids"
        embeddings = self.model.embeddings(
            **{key: tokens[None, :total]}, position_ids=positions[None, :total]
        )
        encoder = self.model.encoder
        rel_embeddings = encoder.get_rel_embedding()
        hidden = embeddings
        for i, layer in enumerate(encoder.layer):
            # HF's layer passes the mask argument through to DeBERTaAttention.
            hidden = layer(
                hidden,
                sequences,
                relative_pos=self.relative_indices,
                rel_embeddings=rel_embeddings,
            )[0]
            if i == 0 and (conv := getattr(encoder, "conv", None)) is not None:
                mask = positions.new_ones((1, total), dtype=torch.uint8)
                hidden = sequences.map(conv, embeddings, hidden, mask)
        padding = len(tokens) - total
        return F.pad(hidden[0], (0, 0, 0, padding)) if padding else hidden[0]


class EmbeddingMixin(VllmModelForPooling, Base):
    default_seq_pooling_type = "CLS"

    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = ""):
        # Skip VllmModelForPooling.__init__ and call the next class in MRO
        super(VllmModelForPooling, self).__init__(
            vllm_config=vllm_config, prefix=prefix
        )

        pooler_config = vllm_config.model_config.pooler_config
        assert pooler_config is not None

        self.pooler = DispatchPooler.for_embedding(pooler_config)
        # Some base model checkpoints also ship a task head (gte-multilingual-base)
        self.ignore_unexpected_prefixes.append("classifier.")


class SequenceClassificationMixin(SupportsCrossEncoding, VllmModelForPooling, Base):
    default_seq_pooling_type = "CLS"

    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = ""):
        # Skip VllmModelForPooling.__init__ and call the next class in MRO
        super(VllmModelForPooling, self).__init__(
            vllm_config=vllm_config, prefix=prefix
        )

        pooler_config = vllm_config.model_config.pooler_config
        assert pooler_config is not None

        # Certain information about the model and classifier can only be
        # inferred from the `ForSequenceClassification` class. Therefore, we
        # instantiate it on the "meta" device to avoid allocating GPU memory.
        with torch.device("meta"):
            seq_cls_model = AutoModelForSequenceClassification.from_config(
                self.config,
                dtype=self.model_config.dtype,
                trust_remote_code=self.model_config.trust_remote_code,
            )

        # When used for sequence classification, some models have their
        # pooling layers removed. Make sure this is reflected in vLLM.
        for module in seq_cls_model.modules():
            if hasattr(module, "pooler") and module.pooler is None:
                self.model.pooler = None
                break

        # Unlike `lm_head`, `classifier` is not always `nn.Linear`.
        self.classifier = getattr_iter(seq_cls_model, ["classifier", "score"], None)
        if self.classifier is None:
            raise ValueError(
                "Could not find `classifier` or `score` layer in the "
                "`AutoModelForSequenceClassification` instance."
            )
        self.init_parameters(self.classifier, dtype=self.model_config.head_dtype)

        # `nn.Linear` heads need no reshape. For other heads, order
        # `ClassifierWithReshape` ahead of the classifier's own class so that
        # its `super().forward(...)` reaches the original implementation.
        if not isinstance(self.classifier, nn.Linear):
            self.classifier.__class__ = type(
                "ClassifierWithReshape",
                (ClassifierWithReshape, type(self.classifier)),
                {},
            )

        self.pooler = DispatchPooler.for_seq_cls(
            pooler_config,
            classifier=self.classifier,
        )
