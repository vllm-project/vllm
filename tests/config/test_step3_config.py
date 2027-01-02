# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.transformers_utils.configs.step3_vl import (
    Step3TextConfig,
    Step3VLConfig,
)


@pytest.mark.parametrize("config_cls", [Step3TextConfig, Step3VLConfig])
def test_step3_config_tie_word_embeddings_default_false(
    config_cls: type[Step3TextConfig] | type[Step3VLConfig],
) -> None:
    """Default `tie_word_embeddings` to `False` when omitted under Transformers v5."""
    config = config_cls()
    assert config.tie_word_embeddings is False
    if isinstance(config, Step3VLConfig):
        assert config.text_config.tie_word_embeddings is False


@pytest.mark.parametrize("config_cls", [Step3TextConfig, Step3VLConfig])
def test_step3_config_tie_word_embeddings_explicit_true(
    config_cls: type[Step3TextConfig] | type[Step3VLConfig],
) -> None:
    """Preserve explicit `tie_word_embeddings=True` on Step3 configs."""
    config = config_cls(tie_word_embeddings=True)
    assert config.tie_word_embeddings is True
