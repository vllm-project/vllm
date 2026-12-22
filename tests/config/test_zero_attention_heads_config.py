# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from transformers import GPT2Config

from vllm.transformers_utils.configs.bailing_moe_v3_vl import BailingMoeV3TextConfig
from vllm.transformers_utils.configs.colultravbert import UltraBertConfig
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.transformers_utils.configs.minicpm5_moe import MiniCPM5MoEConfig


@pytest.mark.parametrize(
    ("config_cls", "kwargs"),
    [
        (KimiLinearConfig, {}),
        (UltraBertConfig, {}),
        (BailingMoeV3TextConfig, {"head_dim": None}),
        (MiniCPM5MoEConfig, {"head_dim": None}),
    ],
)
def test_zero_num_attention_heads_raises_value_error(config_cls, kwargs):
    with pytest.raises(ValueError, match="num_attention_heads must be positive"):
        config_cls(num_attention_heads=0, **kwargs)


@pytest.mark.parametrize(
    ("config_cls", "kwargs", "expected_head_dim"),
    [
        (KimiLinearConfig, {}, 4096 // 32),
        (UltraBertConfig, {}, 768 // 6),
        (BailingMoeV3TextConfig, {"head_dim": None}, 2048 // 16),
        (MiniCPM5MoEConfig, {"head_dim": None}, 2048 // 32),
    ],
)
def test_positive_num_attention_heads_derives_head_dim(
    config_cls, kwargs, expected_head_dim
):
    config = config_cls(**kwargs)
    assert config.head_dim == expected_head_dim


def test_gpt2_attention_rejects_zero_attention_heads(dist_init):
    from vllm.model_executor.models.gpt2 import GPT2Attention

    config = GPT2Config(n_embd=64, n_head=0)
    with pytest.raises(ValueError, match="num_attention_heads must be positive"):
        GPT2Attention(config)


def test_llm_rejects_zero_attention_heads_before_loading_weights(tmp_path):
    from vllm import LLM

    (tmp_path / "config.json").write_text(
        '{"model_type": "kimi_linear", "num_attention_heads": 0}'
    )
    with pytest.raises(ValueError, match="num_attention_heads must be positive"):
        LLM(model=str(tmp_path), skip_tokenizer_init=True, enforce_eager=True)
