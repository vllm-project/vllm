# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import logging

from vllm.compilation.decorators import should_torch_compile_mm_encoder
from vllm.config import CompilationConfig, VllmConfig


def test_compile_mm_encoder_deprecated(caplog):
    default_config = VllmConfig()
    assert not default_config.compilation_config.compile_mm_encoder
    assert not should_torch_compile_mm_encoder(default_config)

    with caplog.at_level(logging.WARNING):
        cfg = VllmConfig(compilation_config=CompilationConfig(compile_mm_encoder=True))
    assert "`compile_mm_encoder` is deprecated" in caplog.text
    assert not should_torch_compile_mm_encoder(cfg)
    assert (
        cfg.compilation_config.compile_factors()
        == default_config.compilation_config.compile_factors()
    )
