# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

import vllm.envs as envs
from vllm import SamplingParams
from vllm.platforms import current_platform

test_model = "openai-community/gpt2"

prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]
# Create a sampling params object.
sampling_params = SamplingParams(temperature=0.8, top_p=0.95, seed=0)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="fastsafetensors requires NVIDIA/AMD GPUs",
)
@pytest.mark.parametrize("transfer", [None, "buffered"])
def test_model_loader_download_files(
    vllm_runner, monkeypatch, caplog_vllm, disable_log_dedup, transfer
):
    """Exercise mode selection through LLM with real weights."""
    # In-process, so that the loader's log line reaches caplog_vllm.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    envs.disable_envs_cache()
    extra_config = {} if transfer is None else {"fastsafetensors_transfer": transfer}
    with vllm_runner(
        test_model,
        load_format="fastsafetensors",
        model_loader_extra_config=extra_config,
    ) as llm:
        deserialized_outputs = llm.generate(prompts, sampling_params)
        assert deserialized_outputs
    lines = [
        record.getMessage()
        for record in caplog_vllm.records
        if record.getMessage().startswith("fastsafetensors used ")
    ]
    one_gpu = current_platform.device_count() == 1
    selected = "gds" if transfer is None and one_gpu else "buffered"
    assert lines, "the load logged no fastsafetensors transfer line"
    assert f"(requested {transfer or 'auto'}, selected {selected}; " in lines[0]
