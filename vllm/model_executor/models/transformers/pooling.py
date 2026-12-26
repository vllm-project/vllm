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

from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING

import regex as re
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification
from transformers.conversion_mapping import (
    WeightRenaming,
    get_checkpoint_conversion_mapping,
)
from transformers.models.auto.processing_auto import PROCESSOR_MAPPING

from vllm.config.utils import getattr_iter
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.model_executor.layers.pooler.tokwise import pooler_for_token_embed
from vllm.model_executor.models.interfaces import (
    SupportsCrossEncoding,
    SupportsLateInteraction,
)
from vllm.model_executor.models.interfaces_base import VllmModelForPooling
from vllm.model_executor.models.transformers.utils import (
    init_on_device_without_buffers,
)
from vllm.model_executor.models.utils import WeightsMapper
from vllm.transformers_utils.dynamic_module import get_transformers_model_class

from .base import Base
from .causal import _OpaqueBaseModel, stub_base_model
from .multimodal import MultiModalProcessingInfo, MultiModalProcessor

if TYPE_CHECKING:
    from transformers import PreTrainedConfig, ProcessorMixin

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


def _wrapped_config(config: "PreTrainedConfig") -> "PreTrainedConfig":
    """The config of the model that a `ForRetrieval` config wraps."""
    if len(config.sub_configs) != 1:
        raise ValueError(
            f"Expected {type(config).__name__} to wrap the config of one model, "
            f"but found {list(config.sub_configs)}."
        )
    (wrapped_config_name,) = config.sub_configs
    return getattr(config, wrapped_config_name)


class RetrievalProcessingInfo(MultiModalProcessingInfo):
    """`ForRetrieval` processors write the prompt themselves and take either text
    or images, never both, so the processor of the VLM they wrap is used instead."""

    def get_hf_config(self) -> "PreTrainedConfig":
        config = self.ctx.get_hf_config()
        # `RetrievalMixin` has already unwrapped it
        if self.ctx.model_config.is_submodel_config:
            return config
        return _wrapped_config(config)

    def get_hf_processor(self, **kwargs: object) -> "ProcessorMixin":
        processor_cls = PROCESSOR_MAPPING[type(self.get_hf_config())]
        return self.ctx.get_hf_processor(processor_cls, **kwargs)


_PLACEHOLDERS = defaultdict[str, set[str]](set)
"""The placeholder text of each modality, for every `RetrievalProcessor` created in
this process. `RetrievalMixin.get_placeholder_str` cannot tell which model it is
called for, so it reads them from here."""


class RetrievalProcessor(MultiModalProcessor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for modality in self.info._get_supported_modalities():
            if placeholder := self.info._get_placeholder_text(modality):
                _PLACEHOLDERS[modality].add(placeholder)


class RetrievalMixin(SupportsLateInteraction, VllmModelForPooling, Base):
    """Late interaction models that wrap a VLM, such as ColQwen2. `self.model` is
    that VLM and `self.head` is the `ForRetrieval` model with the VLM stubbed out,
    which turns each hidden state into an embedding."""

    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = ""):
        model_config = vllm_config.model_config
        config = model_config.hf_config
        pooler_config = model_config.pooler_config
        assert pooler_config is not None

        # `AutoModel` has no mapping for the `ForRetrieval` class
        architectures = config.architectures or []
        for architecture in architectures:
            if model_cls := get_transformers_model_class(architecture, model_config):
                break
        else:
            raise ValueError(f"No Transformers class for {architectures}")

        # Keep the architecture so that the processor can still be resolved
        vlm_vllm_config = vllm_config.with_hf_config(
            _wrapped_config(config), architectures=config.architectures
        )
        # Skip VllmModelForPooling.__init__ and call the next class in MRO
        super(VllmModelForPooling, self).__init__(
            vllm_config=vlm_vllm_config, prefix=prefix
        )

        with init_on_device_without_buffers("meta"), stub_base_model(self.model):
            head = model_cls._from_config(config, dtype=model_config.dtype).eval()
        if not any(isinstance(module, _OpaqueBaseModel) for module in head.modules()):
            raise ValueError(
                f"{model_cls.__name__} does not build {type(self.model).__name__}, "
                "so its head cannot be run on the output of that model."
            )
        self.head = head
        # Fails here for heads which need more of the VLM than its output
        self._embed(torch.empty(1, self.text_config.hidden_size, device="meta"))
        self.init_parameters(head, dtype=self.model_config.head_dtype)

        # The VLM's own renamings expect names without the prefix it is saved under
        renamings = get_checkpoint_conversion_mapping(config.model_type) or []
        if not all(isinstance(renaming, WeightRenaming) for renaming in renamings):
            raise ValueError(
                f"Transformers modeling backend only supports renamings for "
                f"{model_cls.__name__}, but found {renamings}."
            )
        renamings.append(WeightRenaming(rf"^{model_cls.base_model_prefix}\.", ""))
        head_names = {name.partition(".")[0] for name, _ in head.named_parameters()}
        head_pattern = re.compile(rf"^({'|'.join(map(re.escape, head_names))})(?=\.|$)")
        mapper = WeightsMapper(orig_to_new_regex={head_pattern: r"head.\1"})
        mapper |= self.hf_to_vllm_mapper
        renamings.extend(mapper.orig_to_new_renaming)
        self.hf_to_vllm_mapper = replace(mapper, orig_to_new_renaming=renamings)

        self.pooler = DispatchPooler(
            {"token_embed": pooler_for_token_embed(pooler_config, self._embed)}
        )

    def _embed(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.head(inputs_embeds=hidden_states[None]).embeddings[0]

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        placeholders = _PLACEHOLDERS.get(modality, set())
        if len(placeholders) > 1:
            raise ValueError(
                f"Cannot tell which {modality} placeholder to use out of "
                f"{sorted(placeholders)}, because more than one model on the "
                "Transformers modeling backend was loaded in this process."
            )
        return next(iter(placeholders), None)
