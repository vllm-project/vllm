# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import numpy as np
import pytest

from tests.v1.core.utils import new_kv_cache_group, new_kv_cache_spec, new_mamba_spec
from vllm.config import VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.models.lfm3_vl_d1 import Lfm3VlD1ModelState
from vllm.model_executor.models.qwen3_5_slot import Qwen3_5SlotDecisionModelState
from vllm.sampling_params import SamplingParams
from vllm.transformers_utils.configs.lfm3_vl import Lfm3VlConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.core.sched.prefix_lm_scheduler import PREFIX_LM_LEN, PREFIX_LM_SET
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

pytestmark = pytest.mark.cpu_test

D1_FIELDS = {"d1_attention": "set", "d1_set_size": 16, "d1_codes": 2}


def make_vllm_config(tmp_path, d1_fields=D1_FIELDS, **engine_args) -> VllmConfig:
    """The engine config of a d1 checkpoint with only a config.json."""
    Lfm3VlConfig(architectures=["D1Model"], **d1_fields).save_pretrained(tmp_path)
    return EngineArgs(
        model=str(tmp_path), skip_tokenizer_init=True, **engine_args
    ).create_engine_config()


def test_d1_checkpoint_resolves_to_lfm3_vl_d1(tmp_path):
    config = make_vllm_config(tmp_path)
    assert config.model_config.architecture == "Lfm3VlForD1Decision"


@pytest.mark.parametrize(
    "d1_fields",
    [
        {"d1_attention": "causal"},
        {"d1_attention": "state"},
        {},
    ],
)
def test_refuses_a_d1_attention_it_cannot_serve(tmp_path, d1_fields):
    """Serving a bidirectionally trained checkpoint causally gives wrong answers."""
    with pytest.raises(ValueError, match="unsupported d1_attention"):
        make_vllm_config(tmp_path, d1_fields=d1_fields)


@pytest.mark.parametrize("attention", ["prompt", "set"])
def test_prefills_each_prompt_in_one_step_without_prefix_caching(tmp_path, attention):
    config = make_vllm_config(
        tmp_path, d1_fields={"d1_attention": attention}, enable_chunked_prefill=True
    )
    assert config.attention_config.backend == AttentionBackendEnum.TRITON_ATTN
    assert not config.scheduler_config.enable_chunked_prefill
    assert config.scheduler_config.scheduler_cls == (
        "vllm.v1.core.sched.prefix_lm_scheduler.PrefixLMMediaScheduler"
    )
    assert not config.cache_config.enable_prefix_caching


@pytest.mark.parametrize(
    "engine_args,match",
    [
        ({"attention_backend": "FLASH_ATTN"}, "TRITON_ATTN"),
        (
            {"speculative_config": {"method": "ngram", "num_speculative_tokens": 2}},
            "speculative decoding",
        ),
    ],
)
def test_rejects_unsupported_features(tmp_path, engine_args, match):
    with pytest.raises(ValueError, match=match):
        make_vllm_config(tmp_path, **engine_args)


def make_model_state(monkeypatch, state_cls):
    monkeypatch.setattr(MambaHybridModelState, "add_request", lambda *args: None)
    state = object.__new__(state_cls)
    state.blocks = {}
    state.set_states = {}

    def add(req_id, prefix_len, mm_features=(), question_set=None):
        extra_args = {PREFIX_LM_LEN: prefix_len}
        if question_set is not None:
            extra_args[PREFIX_LM_SET] = question_set
        state.add_request(
            0,
            SimpleNamespace(
                req_id=req_id,
                sampling_params=SamplingParams(extra_args=extra_args),
                prompt_token_ids=list(range(10)),
                mm_features=mm_features,
            ),
        )

    return state, add


def prefilling(req_ids, scheduled):
    """A batch of 10-token prompts, none of them computed yet."""
    return SimpleNamespace(
        req_ids=req_ids,
        num_computed_prefill_tokens_np=np.zeros(len(req_ids), dtype=int),
        num_scheduled_tokens=np.array(scheduled),
        is_prefilling_np=np.ones(len(req_ids), dtype=bool),
        has_prefill=True,
    )


def test_a_whole_prompt_prefix_is_one_range(monkeypatch):
    state, add = make_model_state(monkeypatch, Lfm3VlD1ModelState)
    add("q", 10)
    assert state._block_ranges(prefilling(["q"], [10])) == {0: [(0, 9)]}


def test_a_request_with_images_gets_its_range(monkeypatch):
    """Reading an image prompt causally would give wrong answers."""
    state, add = make_model_state(monkeypatch, Lfm3VlD1ModelState)
    add("image", 10, mm_features=[object()])
    assert state._block_ranges(prefilling(["image"], [10])) == {0: [(0, 9)]}


def test_qwen_slot_requests_with_images_stay_causal(monkeypatch):
    state, add = make_model_state(monkeypatch, Qwen3_5SlotDecisionModelState)
    add("image", 10, mm_features=[object()])
    assert state._block_ranges(prefilling(["image"], [10])) is None


def test_an_image_prompt_split_across_steps_is_refused(monkeypatch):
    state, add = make_model_state(monkeypatch, Lfm3VlD1ModelState)
    add("image", 10, mm_features=[object()])
    with pytest.raises(RuntimeError, match="inside one of its blocks"):
        state._block_ranges(prefilling(["image"], [6]))


@pytest.mark.parametrize(
    "group,ranged",
    [
        (new_kv_cache_group(["full"], new_kv_cache_spec()), True),
        (
            new_kv_cache_group(
                ["sliding"],
                new_kv_cache_spec(),
                SlidingWindowManager.config(sliding_window=256),
            ),
            False,
        ),
        (new_kv_cache_group(["conv"], new_mamba_spec()), False),
    ],
)
def test_only_full_attention_reads_both_ways(monkeypatch, group, ranged):
    """d1 trains its sliding-window and conv layers causally."""
    monkeypatch.setattr(
        MambaHybridModelState, "initialize_kv_cache", lambda *args: None
    )
    state = object.__new__(Lfm3VlD1ModelState)
    state.initialize_kv_cache(KVCacheConfig(1, [], [group]), None)
    assert state.full_groups == [ranged]


PACK = {"state_len": 3, "questions": [[3, 5], [6, 9]]}


def test_a_packed_prompt_reads_its_questions_as_a_set(monkeypatch):
    state, add = make_model_state(monkeypatch, Lfm3VlD1ModelState)
    add("pack", 10, question_set=PACK)
    add("lone", 10)
    batch = prefilling(["pack", "lone"], [10, 10])
    assert state._block_ranges(batch) == {0: [(3, 5), (6, 9)], 1: [(0, 9)]}
    assert state._set_state_lens(batch) == {0: 3}


@pytest.mark.parametrize(
    "question_set",
    [
        {"state_len": 3, "questions": [[4, 5], [6, 9]]},
        {"state_len": 3, "questions": [[3, 6], [6, 9]]},
        {"state_len": 3, "questions": [[3, 5], [6, 8]]},
        {"state_len": 3, "questions": [[3, 3], [4, 9]]},
        {"state_len": 0, "questions": [[0, 9]]},
        {"state_len": 3},
        [3, [3, 9]],
    ],
)
def test_a_malformed_pack_reads_as_one_question(monkeypatch, question_set):
    state, add = make_model_state(monkeypatch, Lfm3VlD1ModelState)
    add("pack", 10, question_set=question_set)
    batch = prefilling(["pack"], [10])
    assert state._block_ranges(batch) == {0: [(0, 9)]}
    assert state._set_state_lens(batch) is None


def test_a_packed_prompt_split_across_steps_is_refused(monkeypatch):
    state, add = make_model_state(monkeypatch, Lfm3VlD1ModelState)
    add("pack", 10, question_set=PACK)
    with pytest.raises(RuntimeError, match="inside one of its blocks"):
        state._block_ranges(prefilling(["pack"], [4]))


def test_packed_reads_can_score_every_choice_label(tmp_path):
    """A 26-option choice scores 52 label tokens at its slot's row."""
    config = make_vllm_config(tmp_path)
    assert config.model_config.max_logprobs >= 52


def test_a_model_without_question_sets_ignores_a_pack(monkeypatch):
    state, add = make_model_state(monkeypatch, Qwen3_5SlotDecisionModelState)
    add("pack", 10, question_set=PACK)
    batch = prefilling(["pack"], [10])
    assert state._block_ranges(batch) == {0: [(0, 9)]}
    assert state._set_state_lens(batch) is None
