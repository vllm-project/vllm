# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest
import torch
from transformers import Qwen2VLConfig

from vllm import LLM, SamplingParams
from vllm.config import (
    KVTransferConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.kv_transfer.kv_connector.utils import MROPE_POSITION_DELTA_KEY
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
    ExampleConnector,
)
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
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


@pytest.fixture
def mrope_model(tmp_path: Path) -> str:
    Qwen2VLConfig(
        architectures=["Qwen2VLForConditionalGeneration"],
        text_config={
            "hidden_size": 128,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "num_hidden_layers": 1,
            "intermediate_size": 128,
            "vocab_size": 256,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "max_position_embeddings": 32,
            "rope_parameters": {"rope_type": "default", "mrope_section": [16, 24, 24]},
        },
    ).save_pretrained(tmp_path)
    return str(tmp_path)


def _sampling_params(delta: int | float) -> SamplingParams:
    return SamplingParams(
        max_tokens=2,
        temperature=0,
        detokenize=False,
        ignore_eos=True,
        extra_args={"kv_transfer_params": {MROPE_POSITION_DELTA_KEY: delta}},
    )


def test_transferred_mrope_delta_fits_staging_range(mrope_model: str):
    from vllm.distributed.kv_transfer.kv_connector.utils import (
        validate_transferred_mrope_position_delta,
    )

    config = VllmConfig(
        model_config=ModelConfig(model=mrope_model, skip_tokenizer_init=True),
        kv_transfer_config=KVTransferConfig(
            kv_connector="ExampleConnector", kv_role="kv_consumer"
        ),
    )

    def request(delta: int):
        return Request(
            request_id="test",
            prompt_token_ids=[1, 2, 3, 4],
            sampling_params=_sampling_params(delta),
            pooling_params=None,
        )

    last_delta = torch.iinfo(torch.int32).max - 5
    with pytest.raises(VLLMValidationError, match=MROPE_POSITION_DELTA_KEY):
        validate_transferred_mrope_position_delta(config, request(last_delta + 1))
    validate_transferred_mrope_position_delta(config, request(last_delta))


def test_mrope_position_limit_uses_loaded_target_and_draft_tables():
    from vllm.distributed.kv_transfer.kv_connector.utils import get_mrope_position_limit

    def rope(positions_factor: int):
        return MRotaryEmbedding(
            head_size=6,
            rotary_dim=6,
            max_position_embeddings=8,
            base=10_000,
            is_neox_style=True,
            dtype=torch.float32,
            mrope_section=[1, 1, 1],
            positions_factor=positions_factor,
        )

    with set_current_vllm_config(VllmConfig()):
        assert get_mrope_position_limit(rope(4), rope(2)) == 16


def test_transferred_mrope_delta_fits_loaded_table(vllm_runner, mrope_model: str):
    with vllm_runner(
        mrope_model,
        load_format="dummy",
        max_model_len=32,
        max_num_seqs=1,
        skip_tokenizer_init=True,
        language_model_only=True,
        enforce_eager=True,
        kv_cache_memory_bytes=8 * 1024**2,
        kv_transfer_config=KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={"shared_storage_path": mrope_model},
        ),
    ) as runner:
        # With 4 * 32 positions, four prompt and two output tokens allow delta 122.
        for delta, reason in [
            (123, "error"),
            (122.0, "length"),
            (-5, "error"),
            (-4, "length"),
            (0, "length"),
        ]:
            (output,) = runner.llm.generate(
                {"prompt_token_ids": [1, 2, 3, 4]},
                _sampling_params(delta),
                use_tqdm=False,
            )
            assert output.outputs[0].finish_reason == reason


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
