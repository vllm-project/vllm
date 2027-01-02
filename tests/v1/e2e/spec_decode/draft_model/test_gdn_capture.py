# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm import LLM, SamplingParams

from ..utils import get_spec_decode_metric_value


def _standalone_qwen35(config):
    # Keep this capture test independent of the MTP rewrite in #74661.
    if config.model_type == "qwen3_5_mtp":
        config.model_type = "qwen3_5"
        config.architectures = ["Qwen3_5ForConditionalGeneration"]
    return config


def test_standalone_gdn_draft_cudagraph():
    """K=3 expands four draft queries to 20 tokens vs 16 for verification."""
    model = "Qwen/Qwen3.5-0.8B"
    llm = LLM(
        model=model,
        hf_overrides=_standalone_qwen35,
        language_model_only=True,
        enable_prefix_caching=False,
        max_model_len=1024,
        max_num_seqs=4,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=0.77,
        disable_log_stats=False,
        speculative_config={
            "method": "draft_model",
            "model": model,
            "num_speculative_tokens": 3,
        },
    )
    spec = llm.llm_engine.vllm_config.speculative_config
    assert spec.draft_model_config.hf_config.architectures == [
        "Qwen3_5ForConditionalGeneration"
    ]
    params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)
    for batch in (4, 1):
        outputs = llm.generate(["What is gravity?"] * batch, params)
        assert len(outputs) == batch
        assert all(len(x.outputs[0].token_ids) == 32 for x in outputs)
    drafted = get_spec_decode_metric_value(
        llm.get_metrics(), "vllm:spec_decode_num_draft_tokens"
    )
    assert drafted > 0
