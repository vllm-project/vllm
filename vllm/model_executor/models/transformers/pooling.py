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
from transformers import AutoModelForSequenceClassification
from transformers.activations import ACT2FN

from vllm.config.utils import getattr_iter
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.model_executor.layers.pooler.tokwise import pooler_for_token_classify
from vllm.model_executor.models.interfaces import SupportsCrossEncoding
from vllm.model_executor.models.interfaces_base import VllmModelForPooling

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


class TokenClassificationMixin(VllmModelForPooling, Base):
    default_seq_pooling_type = "CLS"
    default_tok_pooling_type = "STEP"

    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = ""):
        super(VllmModelForPooling, self).__init__(
            vllm_config=vllm_config, prefix=prefix
        )
        config = self.model_config.hf_config
        # The checkpoint has a token MLP but no HF task class to supply it.
        width = config.classifier_hidden_size
        with torch.device("meta"):
            self.classifier = nn.Sequential(
                nn.Linear(self.text_config.hidden_size, width),
                ACT2FN[config.classifier_activation],
                nn.Linear(width, config.num_labels),
            )
        self.init_parameters(self.classifier, dtype=self.model_config.head_dtype)
        self.ignore_unexpected_prefixes.extend(config.unused_head_prefixes)
        pooler_config = self.model_config.pooler_config
        assert pooler_config is not None
        self.pooler = pooler_for_token_classify(
            pooler_config, classifier=self.classifier.__call__
        )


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
