# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixtures shared by the structured-output backend tests."""

import pytest
from transformers import AutoTokenizer

from vllm.config import StructuredOutputsConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.structured_output.backend_selection import (
    compile_structured_output,
    create_structured_output_backend,
)

TOKENIZER = "openai-community/gpt2"


@pytest.fixture(scope="session")
def tokenizer():
    return AutoTokenizer.from_pretrained(TOKENIZER)


@pytest.fixture(scope="session")
def compile_request(tokenizer):
    """Compile a request the way the engine does, caching each backend once."""
    backends = {}

    def backend_factory(backend_name):
        if backend_name not in backends:
            backends[backend_name] = create_structured_output_backend(
                backend_name,
                VllmConfig(
                    structured_outputs_config=StructuredOutputsConfig(
                        backend=backend_name
                    )
                ),
                tokenizer,
                tokenizer.vocab_size,
            )
        return backends[backend_name]

    def compile_(structured_outputs, backend="auto"):
        return compile_structured_output(
            SamplingParams(structured_outputs=structured_outputs),
            backend,
            tokenizer,
            backend_factory,
        )

    return compile_
