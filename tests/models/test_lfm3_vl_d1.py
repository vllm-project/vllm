# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.config import VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.transformers_utils.configs.lfm3_vl import Lfm3VlConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum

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
        "vllm.v1.core.sched.prefix_lm_scheduler.PrefixLMScheduler"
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
