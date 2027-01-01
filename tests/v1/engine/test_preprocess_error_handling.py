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
import zmq
from transformers import Qwen2VLConfig

from vllm import LLM, SamplingParams
from vllm.config import (
    KVTransferConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.kv_transfer.kv_connector.utils import MROPE_POSITION_DELTA_KEY
from vllm.exceptions import GenerationError, VLLMValidationError
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
from vllm.outputs import RequestError
from vllm.platforms import current_platform
from vllm.v1.engine import (
    EngineCoreOutputs,
    EngineCoreRequest,
    EngineCoreRequestType,
    FinishReason,
)
from vllm.v1.engine.core import (
    EngineCore,
    EngineCoreProc,
    _decode_add_request,
    _recover_add_request_metadata,
)
from vllm.v1.engine.core_client import SyncMPClient
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"


def test_decode_error_does_not_stop_input_processing(
    caplog: pytest.LogCaptureFixture,
):
    """The ADD decoder remains usable after rejecting an invalid priority."""
    malformed_request = make_decode_error_request()
    valid_request = msgspec.structs.replace(
        malformed_request, request_id="good", priority=0
    )
    encoder = MsgpackEncoder()
    decoder = MsgpackDecoder(EngineCoreRequest)

    with caplog.at_level(logging.ERROR, logger="vllm.v1.engine.core"):
        error = _decode_add_request(decoder, encoder.encode(malformed_request))
    assert isinstance(error, RequestError)
    assert error.code == "validation_error"
    assert "Expected `int`, got `float`" in error.message
    assert isinstance(error.to_exception(), VLLMValidationError)

    request = _decode_add_request(decoder, encoder.encode(valid_request))
    assert isinstance(request, EngineCoreRequest)
    assert request.request_id == "good"
    np.testing.assert_array_equal(request.prompt_token_ids, [1])
    assert "Failed to deserialize ADD request" in caplog.text


@pytest.mark.parametrize(
    "failure", [queue.Empty(), RuntimeError("Private tensor transport details")]
)
def test_add_tensor_ipc_failure_is_internal_error(failure, caplog):
    def receive_tensor(dtype, shape, metadata):
        raise failure

    request = msgspec.structs.replace(make_decode_error_request(), priority=0)
    payload = msgspec.msgpack.decode(MsgpackEncoder().encode(request)[0])
    payload[EngineCoreRequest.__struct_fields__.index("prompt_embeds")] = [
        "float32",
        [1],
        {},
    ]
    decoder = MsgpackDecoder(EngineCoreRequest, oob_tensor_provider=receive_tensor)
    with caplog.at_level(logging.ERROR, logger="vllm.v1.engine.core"):
        error = _decode_add_request(decoder, [msgspec.msgpack.encode(payload)])
    assert error == RequestError(
        code="internal_error", message="Failed to deserialize ADD request."
    )
    assert isinstance(error.to_exception(), GenerationError)
    assert any(r.exc_info and r.exc_info[1] is failure for r in caplog.records)


def make_decode_error_request(client_index=0):
    return EngineCoreRequest(
        request_id="bad",
        prompt_token_ids=np.array([1], dtype=np.int32),
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        client_index=client_index,
        priority=0.5,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("client_index", [-2, -1, 2, 999, True, 0.5, "0", None])
def test_decode_error_rejects_invalid_client_index(client_index):
    """Recovered metadata must not index another socket or the coordinator."""
    frames = MsgpackEncoder().encode(make_decode_error_request(client_index))
    assert _recover_add_request_metadata(frames, num_clients=2) is None


@pytest.mark.parametrize("client_index", [0, 1])
def test_decode_error_recovers_client_routing(client_index):
    frames = MsgpackEncoder().encode(make_decode_error_request(client_index))
    with pytest.raises(msgspec.ValidationError, match="float"):
        MsgpackDecoder(EngineCoreRequest).decode(frames)
    assert _recover_add_request_metadata(
        [zmq.Frame(frame) for frame in frames], num_clients=2
    ) == ("bad", client_index)


@pytest.mark.parametrize("frames", [[], [b"\xc1"], [b"\x90"], [b"\x91\x01"]])
def test_decode_error_without_metadata_is_dropped(frames):
    assert _recover_add_request_metadata(frames, num_clients=1) is None


def test_decode_error_recovers_omitted_client_index():
    frames = MsgpackEncoder().encode(make_decode_error_request())
    payload = msgspec.msgpack.decode(frames[0])
    payload = payload[: EngineCoreRequest.__struct_fields__.index("client_index")]
    assert _recover_add_request_metadata(
        [msgspec.msgpack.encode(payload)], num_clients=1
    ) == ("bad", 0)


@pytest.mark.timeout(180)
def test_decode_error_socket_recovery(vllm_runner, monkeypatch):
    """Bad wire messages return errors or are dropped; later inference succeeds."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    with vllm_runner(MODEL_NAME, enforce_eager=True) as runner:
        llm = runner.get_llm()
        client = llm.llm_engine.engine_core
        assert isinstance(client, SyncMPClient)
        encoder = MsgpackEncoder()
        malformed_frames = [[], [b"\xc1"], [msgspec.msgpack.encode([123])]]
        malformed_frames.extend(
            encoder.encode(make_decode_error_request(index)) for index in (-2, -1, 999)
        )
        for frames in malformed_frames:
            client.input_socket.send_multipart(
                [client.core_engine, EngineCoreRequestType.ADD.value, *frames]
            )

        client.add_request(make_decode_error_request())
        outputs = client.outputs_queue.get(timeout=10)
        assert isinstance(outputs, EngineCoreOutputs)
        assert outputs.finished_requests == {"bad"}
        assert len(outputs.outputs) == 1
        output = outputs.outputs[0]
        assert output.request_id == "bad"
        assert output.finish_reason == FinishReason.ERROR
        assert output.error is not None
        assert output.error.code == "validation_error"
        assert "Expected `int`, got `float`" in output.error.message

        params = SamplingParams(temperature=0, max_tokens=2)
        rejected = llm.generate("Hello", params, priority=[0.5], use_tqdm=False)
        assert rejected[0].finished
        assert rejected[0].outputs[0].finish_reason == "error"
        good = llm.generate("Hello", params, use_tqdm=False)
        assert good[0].finished
        assert good[0].outputs[0].token_ids
        assert good[0].outputs[0].finish_reason in ("stop", "length")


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
