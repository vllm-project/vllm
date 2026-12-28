# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from types import SimpleNamespace

import numpy as np
import pytest
from transformers import MuseGlimmerConfig

from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.models.mobius import MobiusModelState
from vllm.pooling_params import PoolingParams
from vllm.v1.core.sched.prefix_lm_scheduler import PREFIX_LM_LEN
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

pytestmark = pytest.mark.cpu_test

DECISION = {
    "format_id": "d4-code-readout-v1",
    "mode": "prefix_bidir",
    "codes": ["A", "B", "C"],
    "engine": {"cap": 65536},
}


def test_detected_as_a_text_classifier_read_in_one_step(tmp_path):
    """The engine config of a checkpoint with only its config files."""
    MuseGlimmerConfig(
        architectures=["MuseGlimmerForConditionalGeneration"],
        text_config={"max_position_embeddings": 1048576},
        vision_config={},
    ).save_pretrained(tmp_path)
    (tmp_path / "decision_config.json").write_text(json.dumps(DECISION))
    config = EngineArgs(
        model=str(tmp_path), skip_tokenizer_init=True
    ).create_engine_config()

    model_config = config.model_config
    assert model_config.architecture == "MobiusForSequenceClassification"
    assert model_config.hf_config.num_labels == 3
    assert model_config.hf_config.vision_config is None
    assert model_config.max_model_len == 65536
    assert not config.scheduler_config.enable_chunked_prefill
    assert not config.cache_config.enable_prefix_caching


def test_model_state_reads_the_state_length_of_a_pooling_request(monkeypatch):
    monkeypatch.setattr(DefaultModelState, "add_request", lambda *args: None)
    state = object.__new__(MobiusModelState)
    state.blocks = {}
    for req_id, state_len in (("a", 4), ("causal", None), ("no question", 10)):
        extra_kwargs = None if state_len is None else {PREFIX_LM_LEN: state_len}
        state.add_request(
            0,
            SimpleNamespace(
                req_id=req_id,
                sampling_params=None,
                pooling_params=PoolingParams(extra_kwargs=extra_kwargs),
                prompt_token_ids=list(range(10)),
                mm_features=(),
            ),
        )
    batch = SimpleNamespace(
        req_ids=["causal", "a", "no question"],
        num_computed_prefill_tokens_np=np.zeros(3, dtype=int),
        num_scheduled_tokens=np.full(3, 10),
        is_prefilling_np=np.ones(3, dtype=bool),
        has_prefill=True,
    )
    assert state._block_ranges(batch) == {1: [(0, 3), (4, 9)], 2: [(0, 9)]}
