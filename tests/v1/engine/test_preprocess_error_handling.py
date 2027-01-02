# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest
import torch
from transformers import Qwen2VLConfig

from vllm import LLM, RequestOutput, SamplingParams, envs
from vllm.config import (
    KVTransferConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.kv_transfer.kv_connector.utils import MROPE_POSITION_DELTA_KEY
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.platforms import current_platform
from vllm.sampling_params import RequestOutputKind
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.core_client import InprocClient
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


def _malformed_request(n: int) -> EngineCoreRequest:
    """The placeholder range would fail validation on any vLLM frontend: its
    `is_embed` mask is empty, but its `length` is 2."""
    empty_mask = torch.zeros(0, dtype=torch.bool)
    feature = MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier="item",
        mm_position=PlaceholderRange(offset=0, length=2, is_embed=empty_mask),
    )
    return EngineCoreRequest(
        request_id="malformed",
        prompt_token_ids=[1, 2, 3],
        mm_features=[feature],
        sampling_params=SamplingParams(max_tokens=4, n=n),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def test_malformed_placeholder_range_fails_only_its_request(
    monkeypatch: pytest.MonkeyPatch,
):
    """The engine must end a malformed request with an error and keep serving,
    instead of failing in the scheduler."""
    # The engine core process runs the validation under test.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    llm = LLM(model=MODEL_NAME)

    request = _malformed_request(n=1)
    engine = llm.llm_engine
    engine.add_request(request.request_id, request, request.params)
    finish_reasons: list[str | None] = []
    while engine.has_unfinished_requests():
        for output in engine.step():
            assert isinstance(output, RequestOutput)
            if output.finished:
                finish_reasons.append(output.outputs[0].finish_reason)
    assert finish_reasons == ["error"]

    greedy = SamplingParams(temperature=0.0, max_tokens=10)
    outputs = llm.generate("Hello, my name is", greedy)
    assert outputs[0].outputs[0].finish_reason in ("stop", "length")


class TwoRequestScheduler(AsyncScheduler):
    """Rejects a request while two others are unfinished."""

    def add_request(self, request: Request) -> None:
        if self.get_num_unfinished_requests() == 2:
            raise VLLMValidationError("The scheduler is full")
        super().add_request(request)


def test_in_process_rejection_leaves_no_unfinished_request(
    vllm_runner, monkeypatch: pytest.MonkeyPatch
):
    """The in-process engine core raises a rejection to the caller. The rejected
    request must not stay registered, or later generations never finish."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    with vllm_runner(
        MODEL_NAME, enforce_eager=True, scheduler_cls=TwoRequestScheduler
    ) as runner:
        engine = runner.llm.llm_engine
        client = engine.engine_core
        assert isinstance(client, InprocClient)
        greedy = SamplingParams(temperature=0.0, max_tokens=10)

        def check_engine_is_idle_and_serves():
            assert engine.get_num_unfinished_requests() == 0
            assert not engine.output_processor.parent_requests
            assert not client.engine_core.scheduler.has_unfinished_requests()
            (output,) = runner.llm.generate("Hello, my name is", greedy)
            assert output.outputs[0].finish_reason in ("stop", "length")
            assert not engine.has_unfinished_requests()

        for n in (1, 2):
            request = _malformed_request(n)
            with pytest.raises(VLLMValidationError, match="placeholder range"):
                engine.add_request(request.request_id, request, request.params)
            check_engine_is_idle_and_serves()

        # The scheduler accepts two children and rejects the third.
        with pytest.raises(VLLMValidationError, match="scheduler is full"):
            engine.add_request("partial", "Hello", SamplingParams(n=3, seed=0))
        check_engine_is_idle_and_serves()

        # The rejected parent has the ID of a running request's first child.
        envs.disable_envs_cache()
        monkeypatch.setenv("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION", "1")
        params = SamplingParams(
            n=2,
            seed=0,
            max_tokens=4,
            ignore_eos=True,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        engine.add_request("x", "Hello, my name is", params)
        request = _malformed_request(n=2)
        request.request_id = "0_x"
        with pytest.raises(VLLMValidationError, match="placeholder range"):
            engine.add_request(request.request_id, request, request.params)
        assert client.engine_core.scheduler.get_num_unfinished_requests() == 2
        outputs = []
        while engine.has_unfinished_requests():
            outputs += engine.step()
        (output,) = outputs
        assert output.request_id == "x"
        assert [o.finish_reason for o in output.outputs] == ["length", "length"]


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
