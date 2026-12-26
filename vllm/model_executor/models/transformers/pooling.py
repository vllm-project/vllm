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

import regex as re
import torch
import torch.nn as nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    PreTrainedModel,
)

from vllm.config.pooler import TOK_POOLING_TYPES
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.model_executor.layers.pooler.tokwise import pooler_for_token_classify
from vllm.model_executor.models.interfaces import SupportsCrossEncoding
from vllm.model_executor.models.interfaces_base import VllmModelForPooling
from vllm.model_executor.models.utils import WeightsMapper

from .base import Base
from .causal import _OpaqueBaseModel
from .fx_utils import forward_parameters
from .packed_encoder import PACKED_ENCODER_TYPES
from .utils import get_default_seq_pooling_type

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.config.pooler import SequencePoolingType, TokenPoolingType


def configure_pooling(
    model_config: "ModelConfig", default_tok: "TokenPoolingType"
) -> tuple["SequencePoolingType", "TokenPoolingType"]:
    if model_config.hf_text_config.model_type in PACKED_ENCODER_TYPES:
        # Grouping depends on full prompt boundaries, not just the token count.
        model_config.enforce_eager = True
        tok = getattr(model_config.hf_config, "default_tok_pooling_type", None)
        return "CLS", tok if tok in TOK_POOLING_TYPES else default_tok
    return get_default_seq_pooling_type(model_config), default_tok


class ClassificationHead(nn.Module):
    """Run the HF task forward on hidden states in place of its base model."""

    def __init__(self, task: PreTrainedModel, pooled: bool):
        super().__init__()
        self.task = task
        self.pooled = pooled
        self.takes_mask = "attention_mask" in forward_parameters(type(task))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        kwargs = {}
        if self.takes_mask:
            kwargs["attention_mask"] = states.new_ones(
                states.shape[:2], dtype=torch.long
            )
        return self.task(inputs_embeds=states, return_dict=True, **kwargs).logits

    def classify(self, states: torch.Tensor) -> torch.Tensor:
        # vLLM has already pooled sequences or selected the tokens to classify.
        return self(states[:, None]) if self.pooled else self(states[None])[0]

    @torch.no_grad()
    def probe(self, hidden_size: int, pooling: "SequencePoolingType | None") -> None:
        """Check pooling and request isolation without materializing the encoder."""
        rng = torch.Generator().manual_seed(0)

        def random(shape):
            return torch.randn(shape, device="cpu", dtype=torch.float32, generator=rng)

        params = {name: random(p.shape) * 0.02 for name, p in self.named_parameters()}
        states = random((1, 5, hidden_size))

        def run(x: torch.Tensor) -> torch.Tensor:
            try:
                with torch.device("cpu"):
                    return torch.func.functional_call(self, params, (x,))
            except Exception as e:
                raise ValueError(
                    f"Cannot run {type(self.task).__name__} on hidden states: {e}"
                ) from e

        if self.pooled:
            if pooling == "MEAN":
                pooled = states.mean(1, keepdim=True)
            else:
                pooled = states[:, -1:] if pooling == "LAST" else states[:, :1]
            actual = run(pooled)
            if pooling is None:  # Explicit user override.
                return
            reason = f"does not match {pooling} pooling"
        else:
            actual = torch.cat([run(states[:, :2]), run(states[:, 2:])], dim=1)
            reason = "mixes tokens from different requests"
        expected = run(states)
        if actual.shape != expected.shape or not torch.allclose(
            actual, expected, rtol=1e-4, atol=1e-5
        ):
            raise ValueError(f"{type(self.task).__name__} {reason}")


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


class ClassificationMixin(VllmModelForPooling, Base):
    default_seq_pooling_type = "CLS"
    pooled: bool

    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = ""):
        super(VllmModelForPooling, self).__init__(
            vllm_config=vllm_config, prefix=prefix
        )
        pooler_config = self.model_config.pooler_config
        assert pooler_config is not None
        head = ClassificationHead(self._head, self.pooled)
        del self._head
        sources = getattr(self.model_config, "_pooler_config_sources", {})
        pooling = pooler_config.seq_pooling_type
        if sources.get("seq_pooling_type") == "user":
            pooling = None
        head.probe(self.text_config.hidden_size, pooling)
        self.init_parameters(head, dtype=self.model_config.head_dtype)
        make_pooler = (
            DispatchPooler.for_seq_cls if self.pooled else pooler_for_token_classify
        )
        self.pooler = make_pooler(pooler_config, classifier=head.classify)

        # LegacyMixin drops score.bias, but some task heads use it.
        if "score.bias" in dict(head.task.named_parameters()):
            self.hf_to_vllm_mapper |= WeightsMapper(
                orig_to_new_substr={"score.bias": "score.bias"}
            )

    def _create_model(self) -> PreTrainedModel:
        auto_cls = (
            AutoModelForSequenceClassification
            if self.pooled
            else AutoModelForTokenClassification
        )
        task = auto_cls.from_config(**self._from_config_kwargs)
        base = task.base_model
        if base is task:
            raise ValueError(f"Cannot separate the encoder from {type(task).__name__}")
        # The task's post_init merges its own and the encoder's ignored keys.
        base._keys_to_ignore_on_load_unexpected = (
            task._keys_to_ignore_on_load_unexpected
        )
        setattr(task, task.base_model_prefix, _OpaqueBaseModel(base))
        self._head = task.eval()
        return base

    def _create_hf_to_vllm_mapper(self) -> None:
        super()._create_hf_to_vllm_mapper()
        prefix = self._head.base_model_prefix
        if prefix != self.model.base_model_prefix:
            outer = WeightsMapper(
                orig_to_new_regex={re.compile(rf"^{re.escape(prefix)}\."): "model."}
            )
            self.hf_to_vllm_mapper = outer | self.hf_to_vllm_mapper

        # Keep checkpoint names unless a task module conflicts with a vLLM attribute.
        for name, child in self._head.named_children():
            if next(child.parameters(), None) is None:
                continue
            if name == "pooler" or hasattr(self, name):
                self.hf_to_vllm_mapper |= WeightsMapper(
                    orig_to_new_prefix={f"{name}.": f"hf_{name}."}
                )
                name = f"hf_{name}"
            self.add_module(name, child)


class TokenClassificationMixin(ClassificationMixin):
    pooled = False


class SequenceClassificationMixin(ClassificationMixin, SupportsCrossEncoding):
    pooled = True
