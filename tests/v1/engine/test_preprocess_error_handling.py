# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
import queue
import threading
from unittest.mock import MagicMock

import msgspec
import numpy as np
import pytest
import torch.cuda

from vllm import LLM, SamplingParams
from vllm.platforms import current_platform
from vllm.v1.engine import EngineCoreRequest, EngineCoreRequestType
from vllm.v1.engine.core import (
    EngineCore,
    EngineCoreProc,
    _decode_add_request,
)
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
