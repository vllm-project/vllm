# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MOBIUS (vllm-sr/mobius-1): a Muse Glimmer backbone with an answer-code readout.

The checkpoint is the text backbone of `MuseGlimmerForConditionalGeneration`
plus `readout.safetensors`, one row per answer code, and `decision_config.json`.
The readout scores the codes at the last prompt token and is served as the
`score` head of a classification model. The full attention layers read the
state and the question as PrefixLM blocks: the System One strategy sends each
prompt's state length as `prefix_lm_len`.
"""

from typing import TYPE_CHECKING

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.models.muse_glimmer import MuseGlimmerForCausalLM
from vllm.models.muse_glimmer.common.kernels import scale_and_soft_cap

from .adapters import as_seq_cls_model
from .interfaces_base import default_pooling_type
from .prefix_lm_utils import PrefixLMMixin
from .utils import WeightsMapper

READOUT_WEIGHTS = "readout.safetensors"


class MobiusModelState(PrefixLMMixin): ...


if TYPE_CHECKING:
    _MobiusForSequenceClassificationBase = MuseGlimmerForCausalLM
else:
    _MobiusForSequenceClassificationBase = as_seq_cls_model(MuseGlimmerForCausalLM)


@default_pooling_type(seq_pooling_type="LAST")
class MobiusForSequenceClassification(_MobiusForSequenceClassificationBase):
    hf_to_vllm_mapper = MuseGlimmerForCausalLM.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_prefix={"score.readout": "score.weight"}
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        model_config = vllm_config.model_config
        self.secondary_weights = [
            DefaultModelLoader.Source(
                model_or_path=model_config.model,
                revision=model_config.revision,
                prefix="score.",
                allow_patterns_overrides=[READOUT_WEIGHTS],
            )
        ]
        pooler_config = model_config.pooler_config
        assert pooler_config is not None
        self.pooler = DispatchPooler.for_seq_cls(
            pooler_config, classifier=self._readout
        )

    def _readout(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The base model's output scale and soft cap act on the code logits.
        return scale_and_soft_cap(
            self.score(hidden_states),
            self.output_multiplier,
            self.final_logit_softcapping,
        )

    @staticmethod
    def get_model_state_cls() -> type[MobiusModelState]:
        return MobiusModelState
