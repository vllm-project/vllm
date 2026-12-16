# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine config of Gemma 4 checkpoints with a Strands Decider decision_config.json."""

import json

import pytest

from tests.models.test_gemma4_slot import tiny_gemma4_config
from vllm.engine.arg_utils import EngineArgs

pytestmark = pytest.mark.cpu_test

DECISION = {
    "interface": "strands-decider",
    "format_version": 1,
    "codes": ["A", "B", "C"],
    "temperature": 1.5,
    "final_logit_softcapping": 30.0,
    "max_length_validated": 4096,
}


def engine_config(tmp_path, decision=DECISION, **engine_args):
    tiny_gemma4_config(False, overrides=None).save_pretrained(tmp_path)
    if decision is not None:
        (tmp_path / "decision_config.json").write_text(json.dumps(decision))
    return EngineArgs(
        model=str(tmp_path), skip_tokenizer_init=True, **engine_args
    ).create_engine_config()


def test_the_checkpoint_gets_the_strands_decider_class(tmp_path):
    model_config = engine_config(tmp_path).model_config
    assert model_config.architectures == ["StrandsDeciderForSequenceClassification"]
    assert model_config.max_model_len == 4096
    assert model_config.hf_config.get_text_config().use_sliding_window is False
    assert model_config.hf_config.id2label == {0: "A", 1: "B", 2: "C"}
    assert model_config.multimodal_config.language_model_only
    assert model_config.pooler_config.use_activation is False


def test_an_explicit_max_model_len_is_kept(tmp_path):
    config = engine_config(tmp_path, max_model_len=8192)
    assert config.model_config.max_model_len == 8192


def test_a_gemma4_checkpoint_without_decision_config_keeps_its_class(tmp_path):
    config = engine_config(tmp_path, decision=None)
    assert config.model_config.architectures == ["Gemma4ForConditionalGeneration"]


@pytest.mark.parametrize(
    "change",
    [{"interface": "other"}, {"format_version": 2}],
    ids=lambda c: next(iter(c)),
)
def test_an_unknown_decision_config_is_refused(tmp_path, change):
    with pytest.raises(ValueError, match=next(iter(change))):
        engine_config(tmp_path, {**DECISION, **change})
