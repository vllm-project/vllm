# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
import queue
import threading
from pathlib import Path
from unittest.mock import MagicMock

import msgspec
import numpy as np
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
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
from vllm.platforms import current_platform
from vllm.v1.engine import EngineCoreRequest, EngineCoreRequestType
from vllm.v1.engine.core import (
    EngineCore,
    EngineCoreProc,
    _decode_add_request,
)
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"


def test_decode_error_does_not_stop_input_processing(
    caplog: pytest.LogCaptureFixture,
):
    """The ADD decoder remains usable after dropping a malformed frame."""
    malformed_request = msgspec.msgpack.encode(
        ["bad", [1.5], None, None, None, 0.0, None, None, None]
    )
    valid_request = MsgpackEncoder().encode(
        [
            "good",
            np.array([1], dtype=np.int64),
            None,
            None,
            None,
            0.0,
            None,
            None,
            None,
        ]
    )[0]
    decoder = MsgpackDecoder(EngineCoreRequest)

    with caplog.at_level(logging.ERROR, logger="vllm.v1.engine.core"):
        assert _decode_add_request(decoder, [malformed_request]) is None

    request = _decode_add_request(decoder, [valid_request])
    assert request is not None
    assert request.request_id == "good"
    assert request.prompt_token_ids == [1]
    assert "Failed to deserialize ADD request" in caplog.text


def test_decode_error_returns_request_scoped_error():
    """A malformed ADD request returns an error when its routing metadata survives."""
    malformed_request = msgspec.msgpack.encode(
        ["bad", [1.5], None, None, None, 0.0, None, None, None, None, None, 3]
    )
    engine_core = EngineCoreProc.__new__(EngineCoreProc)
    engine_core.output_queue = queue.Queue()

    engine_core._handle_add_decode_error([malformed_request])

    client_index, outputs = engine_core.output_queue.get_nowait()
    output = outputs.outputs[0]
    assert client_index == 3
    assert output.request_id == "bad"
    assert str(output.finish_reason) == "error"
    assert output.error is not None
    assert output.error.code == "validation_error"


def test_decode_error_without_recoverable_metadata_is_dropped(
    caplog: pytest.LogCaptureFixture,
):
    """Malformed or empty ADD payloads do not raise while reporting the drop."""
    engine_core = EngineCoreProc.__new__(EngineCoreProc)
    engine_core.output_queue = queue.Queue()

    with caplog.at_level(logging.ERROR, logger="vllm.v1.engine.core"):
        engine_core._handle_add_decode_error([])
        engine_core._handle_add_decode_error([msgspec.msgpack.encode([123])])

    assert engine_core.output_queue.empty()
    assert "Cannot recover ADD request metadata" in caplog.text
    assert "Failed to recover ADD request metadata" in caplog.text


def test_input_socket_thread_failure_is_reported():
    """An unexpected input-thread failure must reach the engine busy loop."""
    engine_core = EngineCoreProc.__new__(EngineCoreProc)
    engine_core.input_queue = queue.Queue()
    engine_core.process_input_sockets = MagicMock(
        side_effect=RuntimeError("socket failure")
    )

    engine_core._run_input_socket_thread([], None, b"engine", threading.Event())

    request_type, request = engine_core.input_queue.get_nowait()
    assert request_type == EngineCoreRequestType.INPUT_THREAD_FAILED
    assert request is None

    with pytest.raises(RuntimeError, match="Input socket thread failed"):
        EngineCoreProc._handle_client_request(
            engine_core, EngineCoreRequestType.INPUT_THREAD_FAILED, None
        )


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
