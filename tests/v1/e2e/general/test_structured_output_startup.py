# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams


@pytest.mark.parametrize("backend", ["xgrammar", "auto"])
def test_xgrammar_backend_startup(vllm_runner, monkeypatch, backend):
    """Explicit XGrammar is ready before the first request, and auto is lazy."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    with vllm_runner(
        "Qwen/Qwen3-0.6B",
        dtype="half",
        max_model_len=128,
        enforce_eager=True,
        structured_outputs_config={"backend": backend},
    ) as runner:
        core = runner.llm.llm_engine.engine_core.engine_core
        backends = core.structured_output_manager.backends
        assert set(backends) == ({"xgrammar"} if backend == "xgrammar" else set())
        initial_backend = backends.get("xgrammar")

        params = SamplingParams(
            temperature=0,
            max_tokens=1,
            structured_outputs=StructuredOutputsParams(choice=["blue"]),
        )
        outputs = runner.llm.generate(
            ["The color of fresh grass is"], params, use_tqdm=False
        )
        assert outputs[0].outputs[0].text == "blue"
        assert set(backends) == {"xgrammar"}
        if initial_backend is not None:
            assert backends["xgrammar"] is initial_backend
