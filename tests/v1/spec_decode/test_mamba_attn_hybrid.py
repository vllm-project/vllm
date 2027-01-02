# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.worker.gpu.spec_decode.mamba_attn_hybrid.speculator import (
    _target_attention_name,
)


@pytest.mark.parametrize(
    "prefix", ["model", "language_model.model", "model.language_model"]
)
def test_target_attention_name(prefix: str):
    name = f"{prefix}.layers.1.self_attn.attn"
    others = {f"{prefix}.layers.11.self_attn.attn", f"{prefix}.layers.1.linear_attn"}
    assert _target_attention_name(others | {name}, 1) == name
    with pytest.raises(ValueError, match="index 1"):
        _target_attention_name(others, 1)
    with pytest.raises(ValueError, match="index 1"):
        _target_attention_name({name, "other.layers.1.self_attn.attn"}, 1)
