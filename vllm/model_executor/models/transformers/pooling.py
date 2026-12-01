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
from vllm.transformers_utils.dynamic_module import get_transformers_model_class

from .base import Base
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


class RetrievalProcessingInfo(MultiModalProcessingInfo):
    """`ForRetrieval` processors write the prompt themselves and take either text
    or images, never both, so the processor of the VLM they wrap is used instead."""

    def get_hf_config(self) -> "PreTrainedConfig":
        config = self.ctx.get_hf_config()
        # `RetrievalMixin` has already unwrapped it
        if self.ctx.model_config.is_submodel_config:
            return config
        (vlm_config_name,) = config.sub_configs
        return getattr(config, vlm_config_name)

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
    """Late interaction models that project every hidden state of the VLM they wrap,
    such as ColQwen2. `self.model` is that VLM."""

    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = ""):
        model_config = vllm_config.model_config
        config = model_config.hf_config
        pooler_config = model_config.pooler_config
        assert pooler_config is not None

        # The VLM, the prefix it is saved under and the projection of its hidden
        # states can only be inferred from the `ForRetrieval` class, which
        # `AutoModel` has no mapping for.
        architectures = config.architectures or []
        for architecture in architectures:
            if model_cls := get_transformers_model_class(architecture, model_config):
                break
        else:
            raise ValueError(f"No Transformers class for {architectures}")
        with torch.device("meta"):
            retrieval_model = model_cls._from_config(config, dtype=model_config.dtype)
        vlm_prefix = retrieval_model.base_model_prefix
        heads = dict(retrieval_model.named_children())
        vlm = heads.pop(vlm_prefix, None)
        if vlm is None or len(heads) != 1:
            raise ValueError(
                f"Expected {type(retrieval_model).__name__} to hold a base model "
                f"and one projection, but found {vlm_prefix=} and {list(heads)}."
            )
        ((projector_name, projector),) = heads.items()

        # Keep the architecture so that the processor can still be resolved
        vlm_vllm_config = vllm_config.with_hf_config(
            vlm.config, architectures=config.architectures
        )
        # Skip VllmModelForPooling.__init__ and call the next class in MRO
        super(VllmModelForPooling, self).__init__(
            vllm_config=vlm_vllm_config, prefix=prefix
        )

        # Under its own name, which is the one it is saved under
        self.add_module(projector_name, projector)
        self.init_parameters(projector, dtype=self.model_config.head_dtype)

        # The VLM's own renamings expect names without the prefix it is saved under
        renamings = get_checkpoint_conversion_mapping(config.model_type) or []
        if not all(isinstance(renaming, WeightRenaming) for renaming in renamings):
            raise ValueError(
                f"Transformers modeling backend only supports renamings for "
                f"{type(retrieval_model).__name__}, but found {renamings}."
            )
        renamings.append(WeightRenaming(rf"^{vlm_prefix}\.", ""))
        mapper = self.hf_to_vllm_mapper
        renamings.extend(mapper.orig_to_new_renaming)
        self.hf_to_vllm_mapper = replace(mapper, orig_to_new_renaming=renamings)

        self.pooler = DispatchPooler(
            {"token_embed": pooler_for_token_embed(pooler_config, projector=projector)}
        )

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
