# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""StartLux-Decision: a Qwen3.5 backbone read out over the letters A-Z.

The checkpoint carries an ordinary Qwen3.5 language model plus a full
vocabulary ``lm_head``. A decision reads only the 26 letter rows of that head
at the last prompt token, so the label space is declared through
``classifier_from_token`` with ``method: no_post_processing``: vLLM keeps just
those rows in the classification head and releases the rest, which avoids
holding a vocabulary-sized matrix that no request ever touches.

Candidate restriction and the per-question temperature belong to the caller;
this model returns the raw letter logits.
"""

from typing import TYPE_CHECKING

from vllm.config import VllmConfig
from vllm.multimodal import MULTIMODAL_REGISTRY

from .adapters import as_seq_cls_model
from .interfaces_base import default_pooling_type
from .qwen3_5 import Qwen3_5ForConditionalGeneration, Qwen3_5ProcessingInfo
from .qwen3_vl import Qwen3VLDummyInputsBuilder, Qwen3VLMultiModalProcessor

ANSWERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


if TYPE_CHECKING:
    _StartLuxDecisionBase = Qwen3_5ForConditionalGeneration
else:
    _StartLuxDecisionBase = as_seq_cls_model(Qwen3_5ForConditionalGeneration)


@default_pooling_type(seq_pooling_type="LAST")
@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_5ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class StartLuxDecisionForSequenceClassification(_StartLuxDecisionBase):
    """Dense Qwen3.5 StartLux checkpoints."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        if vllm_config.parallel_config.pipeline_parallel_size != 1:
            raise ValueError("StartLux decision pooling requires PP=1")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        encoded = [
            self._tokenizer.encode(symbol, add_special_tokens=False)
            for symbol in ANSWERS
        ]
        if any(len(ids) != 1 for ids in encoded):
            raise ValueError("StartLux answer letters must be single tokens")
