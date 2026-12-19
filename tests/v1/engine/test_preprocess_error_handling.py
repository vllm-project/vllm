# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch.cuda

from vllm import LLM, SamplingParams
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
    ExampleConnector,
)
from vllm.exceptions import VLLMValidationError
from vllm.platforms import current_platform
from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequest, FinishReason
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.core_client import SyncMPClient
from vllm.v1.request import Request

MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"


def test_preprocess_error_handling(monkeypatch: pytest.MonkeyPatch):
    """Test that preprocessing errors are handled gracefully."""
    if current_platform.is_xpu():
        pytest.skip(
            "Skipped on XPU: this test only works with 'fork', but XPU uses 'spawn'."
        )

    assert not torch.cuda.is_initialized(), (
        "fork needs to be used for the engine "
        "core process and this isn't possible if cuda is already initialized"
    )

    # Store original method to call for non-failing requests
    original_preprocess = EngineCore.preprocess_add_request

    # Monkeypatch to make preprocess_add_request raise an exception
    # only for requests with "FAIL" in the first token
    def conditional_failing_preprocess(self, request: EngineCoreRequest):
        # Fail if the first token id is 333
        if request.prompt_token_ids is not None and request.prompt_token_ids[0] == 333:
            raise ValueError("Simulated preprocessing error!")
        return original_preprocess(self, request)

    monkeypatch.setattr(
        EngineCore, "preprocess_add_request", conditional_failing_preprocess
    )
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")

    llm = LLM(model=MODEL_NAME)

    # Create a failing request by crafting a request with an invalid token
    # We need to use a direct approach since LLM.generate tokenizes for us
    from vllm.inputs import TokensPrompt

    # This should raise an exception due to the preprocessing failure
    # Special token id to trigger the failure
    failing_prompt = TokensPrompt(prompt_token_ids=[333])
    outputs = llm.generate(failing_prompt, SamplingParams(max_tokens=10))
    assert len(outputs) == 1
    assert len(outputs[0].outputs[0].token_ids) == 0
    assert outputs[0].finished
    assert outputs[0].outputs[0].finish_reason == "error"

    # Verify the engine is still functional with a normal request
    outputs = llm.generate("Hello, my name is", SamplingParams(max_tokens=10))
    assert len(outputs) == 1
    assert len(outputs[0].outputs[0].token_ids) > 0
    assert outputs[0].outputs[0].finish_reason in ("stop", "length")


class RejectCleanupConnector(ExampleConnector):
    def validate_request(self, request: Request) -> None:
        if request.abort_immediately:
            raise VLLMValidationError("Test connector cannot clean up the request.")


def test_paused_request_preserves_retryable_response(
    vllm_runner, monkeypatch, tmp_path
):
    """Cleanup validation failure preserves the paused response and engine."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    with vllm_runner(
        MODEL_NAME,
        enforce_eager=True,
        kv_transfer_config={
            "kv_connector": "RejectCleanupConnector",
            "kv_role": "kv_both",
            "kv_connector_module_path": __name__,
            "kv_connector_extra_config": {"shared_storage_path": str(tmp_path)},
        },
    ) as model:
        client = model.get_llm().llm_engine.engine_core
        assert isinstance(client, SyncMPClient)
        client.call_utility("pause_generation", "abort", False)
        request = EngineCoreRequest(
            request_id="paused-request",
            external_req_id="paused-request",
            prompt_token_ids=[1],
            mm_features=None,
            sampling_params=SamplingParams(
                max_tokens=1, extra_args={"kv_transfer_params": {"test": True}}
            ),
            pooling_params=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )
        for _ in range(2):
            client.add_request(request)
            outputs = client.outputs_queue.get(timeout=30)
            assert isinstance(outputs, EngineCoreOutputs)
            [output] = outputs.outputs
            assert output.request_id == request.request_id
            assert output.finish_reason == FinishReason.ERROR
            assert output.error is not None
            assert output.error.code == "engine_paused"
            assert output.error.retryable

        client.call_utility("resume_scheduler")
        [result] = model.get_llm().generate("Hello", SamplingParams(max_tokens=1))
        assert result.finished
        assert len(result.outputs[0].token_ids) == 1
