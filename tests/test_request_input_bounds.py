# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounds and alignment checks for request-controlled inputs.

Covers prompt-mask alignment, stop-string caps, bad-words dedup/tokenization
limits, stop-token-id dedup, beam-width/sequence caps, and the DeepSeek
history-scan bound.
"""

import os
import subprocess
import sys
from collections.abc import Callable
from typing import Protocol
from unittest.mock import Mock

import pytest
import torch
from pydantic import ValidationError

import vllm.envs as envs
from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.entrypoints.generate.beam_search.utils import get_beam_search_score
from vllm.entrypoints.openai.chat_completion.protocol import (
    BatchChatCompletionRequest,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.exceptions import VLLMValidationError
from vllm.inputs.engine import embeds_input, mm_input
from vllm.multimodal.inputs import MultiModalKwargsItem, PlaceholderRange
from vllm.sampling_params import BeamSearchParams
from vllm.tokenizers import (
    deepseek_v4_encoding,
    deepseek_v32_encoding,
    deepseek_v41_encoding,
)
from vllm.v1.engine.input_processor import InputProcessor

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


@pytest.fixture
def prompt_embeds_processor():
    model_config = Mock(
        max_model_len=16,
        max_logprobs=20,
        logits_processors=None,
        is_diffusion=False,
        return_sampling_mask=False,
        supports_multimodal_inputs=False,
    )
    model_config.get_vocab_size.return_value = 32
    model_config.try_get_generation_config.return_value = {}
    config = Mock(
        model_config=model_config,
        speculative_config=None,
        structured_outputs_config=None,
    )
    renderer = Mock(tokenizer=None)
    renderer.get_eos_token_id.return_value = None
    return InputProcessor(config, renderer, mm_registry=Mock())


@pytest.mark.parametrize("mask_len", [0, 1, 2, 4])
def test_prompt_embeds_mask_length_rejected_before_engine_submission(
    prompt_embeds_processor, mask_len
):
    """Reject short, long, and broadcastable masks before they reach a worker."""
    prompt = embeds_input(
        torch.zeros(3, 4),
        prompt_token_ids=[1, 2, 3],
        is_token_ids=[False] * mask_len,
    )

    with pytest.raises(VLLMValidationError, match="prompt_is_token_ids") as exc_info:
        prompt_embeds_processor.process_inputs(
            "invalid", prompt, SamplingParams(max_tokens=1), ("generate",)
        )

    assert exc_info.value.parameter == "prompt_is_token_ids"


@pytest.mark.parametrize(
    ("token_ids", "mask"),
    [(None, None), ([1, 2, 3], None), ([1, 2, 3], [True, False, True])],
    ids=["pure-embeds", "token-ids-without-mask", "mixed"],
)
def test_prompt_embeds_valid_inputs_preserved(prompt_embeds_processor, token_ids, mask):
    embeds = torch.zeros(3, 4)
    prompt = embeds_input(embeds, prompt_token_ids=token_ids, is_token_ids=mask)

    request = prompt_embeds_processor.process_inputs(
        "valid", prompt, SamplingParams(max_tokens=1), ("generate",)
    )

    assert request.prompt_embeds is embeds
    assert request.prompt_token_ids == token_ids
    assert request.prompt_is_token_ids == mask


@pytest.mark.parametrize(
    "enable_chunked_prefill,mm_hashes,rejected",
    [
        (False, ["a", "b", "c"], True),
        # A repeated item is encoded once.
        (False, ["a", "b", "a"], False),
        (True, ["a", "b", "c"], False),
    ],
    ids=["no-chunked-prefill", "repeated-item", "chunked-prefill"],
)
def test_mm_items_must_fit_encoder_cache_together_without_chunked_prefill(
    enable_chunked_prefill, mm_hashes, rejected
):
    """Without chunked prefill, a prompt whose items don't fit the encoder cache
    together could never be scheduled, so it is rejected at admission."""
    config = EngineArgs(
        model="llava-hf/llava-1.5-7b-hf",
        max_model_len=2048,
        enable_chunked_prefill=enable_chunked_prefill,
        encoder_cache_size=1200,
    ).create_engine_config()
    processor = InputProcessor(config)
    # Three 576-token images: each fits the cache, but not all three together.
    prompt = mm_input(
        prompt_token_ids=[0] * 1800,
        mm_kwargs={},
        mm_hashes={"image": mm_hashes},
        mm_placeholders={
            "image": [PlaceholderRange(offset=o, length=576) for o in (0, 600, 1200)]
        },
    )
    if rejected:
        with pytest.raises(VLLMValidationError, match="must fit together"):
            processor._validate_model_input(prompt, prompt_type="decoder")
    else:
        processor._validate_model_input(prompt, prompt_type="decoder")


def test_rejected_mm_request_invalidates_sender_cache(monkeypatch):
    """Rendering records a request's multimodal items as sent to the engine, so
    a request rejected after rendering must have them sent again next time."""
    config = EngineArgs(
        model="llava-hf/llava-1.5-7b-hf",
        max_model_len=2048,
        enable_chunked_prefill=False,
        encoder_cache_size=1200,
    ).create_engine_config()
    processor = InputProcessor(config)
    invalidated: list[str] = []
    monkeypatch.setattr(
        processor.renderer, "queue_mm_cache_invalidations", invalidated.extend
    )
    prompt = mm_input(
        prompt_token_ids=[0] * 1800,
        mm_kwargs={"image": [MultiModalKwargsItem.dummy() for _ in range(3)]},
        mm_hashes={"image": ["a", "b", "c"]},
        mm_placeholders={
            "image": [PlaceholderRange(offset=o, length=576) for o in (0, 600, 1200)]
        },
    )
    with pytest.raises(VLLMValidationError):
        processor.process_inputs("rejected", prompt, SamplingParams(), ("generate",))
    assert invalidated == ["a", "b", "c"]


@pytest.mark.parametrize(
    "case_id,params,kwargs",
    [
        ("unsupported_task", SamplingParams(), {"supported_tasks": ("embed",)}),
        (
            "thinking_budget_without_reasoner",
            SamplingParams(thinking_token_budget=10),
            {},
        ),
        ("dp_rank_out_of_range", SamplingParams(), {"data_parallel_rank": 1}),
        (
            "min_tokens_exceeds_remaining",
            SamplingParams(max_tokens=None, min_tokens=300),
            {},
        ),
        (
            "routed_experts_out_of_bounds",
            SamplingParams(routed_experts_prompt_start=9999),
            {},
        ),
        ("prompt_logprob_start_oob", SamplingParams(prompt_logprob_start=1800), {}),
    ],
)
def test_rejected_mm_request_invalidates_sender_cache_all_validations(
    monkeypatch, case_id, params, kwargs
):
    """Only the miss needs to be resent after a validation failure."""
    config = EngineArgs(
        model="llava-hf/llava-1.5-7b-hf",
        max_model_len=2048,
    ).create_engine_config()
    processor = InputProcessor(config)
    invalidated: list[str] = []
    monkeypatch.setattr(
        processor.renderer, "queue_mm_cache_invalidations", invalidated.extend
    )
    prompt = mm_input(
        prompt_token_ids=[0] * 1800,
        mm_kwargs={"image": [None, MultiModalKwargsItem.dummy()]},
        mm_hashes={"image": ["img-1", "img-2"]},
        mm_placeholders={
            "image": [
                PlaceholderRange(offset=0, length=576),
                PlaceholderRange(offset=600, length=576),
            ]
        },
    )
    call_kwargs = {"supported_tasks": ("generate",), **kwargs}
    with pytest.raises(VLLMValidationError):
        processor.process_inputs(f"rejected-{case_id}", prompt, params, **call_kwargs)
    assert invalidated == ["img-2"]


def test_async_llm_rejected_mm_request_invalidates_sender_cache():
    """Pre-submission rejections in AsyncLLM.add_request (fast-prefill
    prompt_logprobs check or admission control) must invalidate sender MM
    cache entries for rendered multimodal inputs."""
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    from vllm.exceptions import QueueOverflowError
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.async_llm import AsyncLLM

    engine = object.__new__(AsyncLLM)
    engine.output_handler = None
    engine.observability_config = MagicMock(otlp_traces_endpoint=None)
    engine.vllm_config = MagicMock()
    engine.vllm_config.cache_config.kv_sharing_fast_prefill = True
    engine.model_config = MagicMock()
    engine.renderer = MagicMock()
    invalidated: list[str] = []
    engine.renderer.queue_mm_cache_invalidations.side_effect = invalidated.extend
    engine.input_processor = MagicMock()
    engine.output_processor = MagicMock()
    engine.output_processor.has_request.return_value = False
    engine.engine_core = MagicMock()
    engine.engine_core.resources.engine_dead = False
    engine._dp_lora_manager = MagicMock(ensure_loaded=AsyncMock())
    engine.get_supported_tasks = AsyncMock(return_value=("generate",))
    engine._run_output_handler = MagicMock()
    engine.log_requests = False

    prompt = mm_input(
        prompt_token_ids=[1, 2, 3],
        mm_kwargs={"image": [MultiModalKwargsItem.dummy()]},
        mm_hashes={"image": ["hash-fast-prefill"]},
        mm_placeholders={"image": [PlaceholderRange(offset=0, length=2)]},
    )

    with pytest.raises(VLLMValidationError, match="kv-sharing-fast-prefill"):
        asyncio.run(
            engine.add_request(
                "r-fast-prefill", prompt, SamplingParams(prompt_logprobs=1)
            )
        )
    assert invalidated == ["hash-fast-prefill"]

    engine.vllm_config.cache_config.kv_sharing_fast_prefill = False
    engine.check_admission = MagicMock(side_effect=QueueOverflowError())

    for n, mm_hash in ((1, "hash-admit-1"), (2, "hash-admit-2")):
        invalidated.clear()
        req = EngineCoreRequest(
            request_id=f"r-admit-{n}",
            external_req_id=f"r-admit-{n}",
            prompt_token_ids=[1, 2, 3],
            mm_features=[
                MultiModalFeatureSpec(
                    data=None,
                    modality="image",
                    identifier="cached",
                    mm_position=PlaceholderRange(offset=0, length=1),
                ),
                MultiModalFeatureSpec(
                    data=MultiModalKwargsItem.dummy(),
                    modality="image",
                    identifier=mm_hash,
                    mm_position=PlaceholderRange(offset=1, length=2),
                    mm_hash=mm_hash,
                ),
            ],
            sampling_params=SamplingParams(n=n),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )
        engine.input_processor.process_inputs.return_value = req
        with pytest.raises(QueueOverflowError):
            asyncio.run(engine.add_request(f"r-admit-{n}", prompt, SamplingParams(n=n)))
        assert invalidated == [mm_hash]


@pytest.mark.parametrize("offset", [-1, 0, 2, 3, 4, 2**127])
def test_routed_experts_offset_validated_before_engine_submission(offset):
    """Reject invalid offsets even when routed-expert output is disabled."""
    processor = Mock(spec=InputProcessor)
    processor.tokenizer = None
    processor.generation_config_fields = {}
    processor.renderer = Mock()
    processor.renderer.get_eos_token_id.return_value = None
    processor.vllm_config = Mock()
    params = SamplingParams(routed_experts_prompt_start=offset)
    prompt = {"type": "token", "prompt_token_ids": [1, 2, 3]}

    if not 0 <= offset <= 3:
        with pytest.raises(VLLMValidationError, match="routed_experts_prompt_start"):
            InputProcessor.process_inputs(
                processor, "invalid", prompt, params, ("generate",)
            )
        params.routed_experts_prompt_start = 0

    request = InputProcessor.process_inputs(
        processor, "valid", prompt, params, ("generate",)
    )
    assert request.sampling_params is not None
    assert (
        request.sampling_params.routed_experts_prompt_start
        == params.routed_experts_prompt_start
    )


def _process_inputs_with_max_model_len(
    params: SamplingParams, max_model_len: int = 2048
):
    processor = Mock(spec=InputProcessor)
    processor.tokenizer = None
    processor.generation_config_fields = {}
    processor.renderer = Mock()
    processor.renderer.get_eos_token_id.return_value = None
    processor.vllm_config = Mock()
    processor.model_config = Mock()
    processor.model_config.max_model_len = max_model_len
    prompt = {"type": "token", "prompt_token_ids": [1, 2, 3]}
    return InputProcessor.process_inputs(
        processor, "req", prompt, params, ("generate",)
    )


def test_unset_max_tokens_rejects_oversized_min_tokens():
    """Reject min_tokens that only becomes invalid after max_tokens is filled."""
    params = SamplingParams(max_tokens=None, min_tokens=2147483648)
    with pytest.raises(
        VLLMValidationError,
        match="min_tokens must be less than or equal to max_tokens",
    ):
        _process_inputs_with_max_model_len(params)


def test_unset_max_tokens_accepts_min_tokens_within_filled_max():
    params = SamplingParams(max_tokens=None, min_tokens=10)
    request = _process_inputs_with_max_model_len(params)
    assert request.sampling_params.max_tokens == 2045
    assert request.sampling_params.min_tokens == 10


# --- Stop strings: public requests cap the number of stop strings ---------


class _StopRequest(Protocol):
    stop: str | list[str] | None


def _completion_request(stop: list[str]) -> _StopRequest:
    return CompletionRequest(model="test-model", prompt="hello", stop=stop)


def _chat_request(stop: list[str]) -> _StopRequest:
    return ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        stop=stop,
    )


def _batch_chat_request(stop: list[str]) -> _StopRequest:
    return BatchChatCompletionRequest(
        model="test-model",
        messages=[[{"role": "user", "content": "hello"}]],
        stop=stop,
    )


def _responses_request(stop: list[str]) -> _StopRequest:
    return ResponsesRequest(model="test-model", input="hello", stop=stop)


REQUEST_BUILDERS: list[Callable[[list[str]], _StopRequest]] = [
    _completion_request,
    _chat_request,
    _batch_chat_request,
    _responses_request,
]


@pytest.mark.parametrize("build_request", REQUEST_BUILDERS)
def test_public_requests_accept_four_stop_strings(
    build_request: Callable[[list[str]], _StopRequest],
):
    stop = ["one", "two", "three", "four"]

    request = build_request(stop)

    assert request.stop == stop


@pytest.mark.parametrize("build_request", REQUEST_BUILDERS)
def test_public_requests_reject_more_than_four_stop_strings(
    build_request: Callable[[list[str]], _StopRequest],
):
    with pytest.raises(ValidationError, match="at most 4"):
        build_request(["one", "two", "three", "four", "five"])


def test_stop_string_limit_can_be_overridden():
    env = os.environ.copy()
    env["VLLM_MAX_STOP_STRINGS"] = "1"
    code = """
from pydantic import ValidationError
from vllm.entrypoints.openai.completion.protocol import CompletionRequest

try:
    CompletionRequest(
        model="test-model",
        prompt="hello",
        stop=["one", "two"],
    )
except ValidationError as error:
    assert "at most 1" in str(error)
else:
    raise AssertionError("configured stop-string limit was not enforced")
"""

    subprocess.run([sys.executable, "-c", code], check=True, env=env)


# --- Stop token ids: duplicates are deduplicated in order ------------------


def test_duplicate_stop_token_ids_are_deduplicated_in_order():
    params = SamplingParams(stop_token_ids=[42, 7, 42, 9, 7])

    assert params.stop_token_ids == [42, 7, 9]
    assert params.all_stop_token_ids == {7, 9, 42}


# --- Bad words: dedup, and the tokenization pass is bounded ----------------


class MockTokenizer:
    max_token_id = 1024

    def __init__(self):
        self.calls = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        self.calls += 1
        return [2] if text.startswith(" ") else [1]


def test_duplicate_bad_words_are_deduplicated_in_order():
    params = SamplingParams(bad_words=["bad", "worse", "bad", "worst"])

    assert params.bad_words == ["bad", "worse", "worst"]


def test_bad_word_tokenization_stops_at_worker_limit():
    params = SamplingParams(bad_words=[f"word-{i}" for i in range(65)])
    tokenizer = MockTokenizer()

    with pytest.raises(VLLMValidationError, match="Too many bad words"):
        params.update_from_tokenizer(tokenizer)

    assert tokenizer.calls == 129


def test_bad_word_tokenization_limit_can_be_overridden(monkeypatch):
    monkeypatch.setenv("VLLM_MAX_NUM_BAD_WORDS", "2")
    params = SamplingParams(bad_words=["bad", "worse"])
    tokenizer = MockTokenizer()

    with pytest.raises(VLLMValidationError, match="The max number is 2"):
        params.update_from_tokenizer(tokenizer)

    assert tokenizer.calls == 3


class EmptyBaseEncodingTokenizer:
    max_token_id = 1024

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [216] if text.startswith(" ") else []


def test_bad_word_rejects_empty_base_tokenization():
    params = SamplingParams(bad_words=["\x16"])

    with pytest.raises(
        VLLMValidationError,
        match="must tokenize to at least one token",
    ) as exc_info:
        params.update_from_tokenizer(EmptyBaseEncodingTokenizer())

    assert exc_info.value.parameter == "bad_words"


class EmptyPrefixedEncodingTokenizer:
    max_token_id = 1024

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [] if text.startswith(" ") else [321]


def test_bad_word_skips_empty_optional_prefixed_tokenization():
    params = SamplingParams(bad_words=["word"])

    params.update_from_tokenizer(EmptyPrefixedEncodingTokenizer())

    assert params.bad_words_token_ids == [[321]]


# --- Beam search: beam width / n honor the sequence cap --------------------


def _set_max_n(monkeypatch: pytest.MonkeyPatch, value: int) -> None:
    monkeypatch.setenv("VLLM_MAX_N_SEQUENCES", str(value))
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()


def test_direct_beam_width_rejects_values_over_sequence_cap(
    monkeypatch: pytest.MonkeyPatch,
):
    _set_max_n(monkeypatch, 4)

    with pytest.raises(VLLMValidationError, match="beam_width must be at most 4"):
        BeamSearchParams(beam_width=5, max_tokens=1)


@pytest.mark.parametrize("length_penalty", [-1e4, 1e4])
def test_beam_score_saturates_on_extreme_length_penalty(length_penalty: float):
    # 12 ** -1e4 underflows to 0.0 and 12 ** 1e4 overflows. Either used to raise
    # while sorting the beams, which turned the request into a 500.
    scores = [
        get_beam_search_score(12, logprob, length_penalty) for logprob in (-3.0, 0.0)
    ]
    assert scores == sorted(scores)


@pytest.mark.parametrize("length_penalty", [float("inf"), float("nan")])
def test_beam_search_params_rejects_non_finite_length_penalty(length_penalty: float):
    with pytest.raises(VLLMValidationError, match="length_penalty must be finite"):
        BeamSearchParams(beam_width=2, max_tokens=1, length_penalty=length_penalty)


def test_chat_beam_conversion_rejects_n_before_stream_state_allocation(
    monkeypatch: pytest.MonkeyPatch,
):
    _set_max_n(monkeypatch, 4)
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "test"}],
        n=5,
        stream=True,
        use_beam_search=True,
        max_tokens=1,
    )

    with pytest.raises(VLLMValidationError, match="beam_width must be at most 4"):
        request.to_beam_search_params(max_tokens=1, default_sampling_params={})


def test_chat_beam_conversion_accepts_n_at_sequence_cap(
    monkeypatch: pytest.MonkeyPatch,
):
    _set_max_n(monkeypatch, 4)
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "test"}],
        n=4,
        stream=True,
        use_beam_search=True,
        max_tokens=1,
    )

    params = request.to_beam_search_params(max_tokens=1, default_sampling_params={})

    assert params.beam_width == 4


@pytest.mark.parametrize("request_cls", [ChatCompletionRequest, CompletionRequest])
@pytest.mark.parametrize("conversion", ["to_sampling_params", "to_beam_search_params"])
@pytest.mark.parametrize("requested", [None, False, True])
@pytest.mark.parametrize("default", [None, False, True])
def test_skip_special_tokens_resolves_before_decoding(
    request_cls, conversion, requested, default
):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import TokenizersBackend

    inputs = (
        {"messages": [{"role": "user", "content": "hello"}]}
        if request_cls is ChatCompletionRequest
        else {"prompt": "hello"}
    )
    request = request_cls(model="test", skip_special_tokens=requested, **inputs)
    defaults = {} if default is None else {"skip_special_tokens": default}
    params = getattr(request, conversion)(
        max_tokens=1, default_sampling_params=defaults
    )
    expected = (
        requested
        if requested is not None
        else defaults.get("skip_special_tokens", True)
    )
    assert params.skip_special_tokens is expected
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1})),
        unk_token="[UNK]",
        eos_token="[EOS]",
    )
    assert tokenizer.decode([1], skip_special_tokens=params.skip_special_tokens) == (
        "" if expected else "[EOS]"
    )


# --- DeepSeek encoders: the last-user scan runs once per conversation ------


ENCODING_MODULES = [deepseek_v32_encoding, deepseek_v4_encoding]


@pytest.mark.parametrize(
    "encoding_module",
    ENCODING_MODULES,
    ids=["deepseek_v32", "deepseek_v4"],
)
def test_encode_messages_scans_last_user_once_per_conversation(
    monkeypatch: pytest.MonkeyPatch,
    encoding_module,
):
    calls = 0
    original_find_last_user_index = encoding_module.find_last_user_index

    def counted_find_last_user_index(messages):
        nonlocal calls
        calls += 1
        return original_find_last_user_index(messages)

    monkeypatch.setattr(
        encoding_module,
        "find_last_user_index",
        counted_find_last_user_index,
    )

    messages = [{"role": "user", "content": "Hello"}]
    messages.extend({"role": "assistant", "content": "Hi"} for _ in range(8))

    encoding_module.encode_messages(messages, thinking_mode="chat")

    assert calls == 1


@pytest.mark.parametrize(
    "encoding_module",
    ENCODING_MODULES,
    ids=["deepseek_v32", "deepseek_v4"],
)
def test_encode_messages_preserves_small_chat_prompt(encoding_module):
    prompt = encoding_module.encode_messages(
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "assistant", "content": "Again"},
        ],
        thinking_mode="chat",
    )

    assert prompt == (
        "<｜begin▁of▁sentence｜><｜User｜>Hello<｜Assistant｜></think>"
        "Hi<｜end▁of▁sentence｜>Again<｜end▁of▁sentence｜>"
    )


@pytest.mark.parametrize(
    "encoding_module",
    [*ENCODING_MODULES, deepseek_v41_encoding],
    ids=["deepseek_v32", "deepseek_v4", "deepseek_v41"],
)
def test_encode_messages_unknown_role_raises_value_error(encoding_module):
    # An invalid role (e.g. uppercase "SYSTEM") is a client error and must be
    # raised as ValueError so the OpenAI serving layer maps it to HTTP 400
    # instead of NotImplementedError, which would map to HTTP 501.
    with pytest.raises(ValueError, match="Invalid role: SYSTEM"):
        encoding_module.encode_messages(
            [{"role": "SYSTEM", "content": "Hello"}],
            thinking_mode="chat",
        )


# --- GHSA-cg76-73hw-qg4m: stop_token_ids count cap and set lookup ---------


def test_stop_token_ids_count_cap_rejects_oversized_list():
    with pytest.raises(VLLMValidationError, match="Too many stop_token_ids"):
        SamplingParams(stop_token_ids=list(range(200)))


def test_stop_token_ids_pydantic_cap_on_completion_request():
    with pytest.raises(ValidationError, match="at most 128"):
        CompletionRequest(
            model="test-model",
            prompt="hello",
            stop_token_ids=list(range(200)),
        )


def test_stop_token_ids_pydantic_cap_on_chat_request():
    with pytest.raises(ValidationError, match="at most 128"):
        ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hello"}],
            stop_token_ids=list(range(200)),
        )


def test_stop_token_ids_set_property():
    params = SamplingParams(stop_token_ids=[10, 20, 30])
    assert params.stop_token_ids_set == frozenset({10, 20, 30})


# --- GHSA-v782-f4x3-chvf: stop strings dedup and cap at SamplingParams ----


def test_stop_strings_deduped_at_sampling_params():
    params = SamplingParams(stop=["a", "b", "a", "c"])
    assert params.stop == ["a", "b", "c"]


def test_stop_strings_cap_at_sampling_params():
    with pytest.raises(VLLMValidationError, match="Too many stop strings"):
        SamplingParams(stop=[f"stop{i}" for i in range(10)])


# --- GHSA-4r96-ccfx-mq85: DeepSeek V3.2 tool-message linear scan ---------


def test_deepseek_v32_tool_messages_linear_scan():
    k = 64
    msgs = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": f"f{i}", "arguments": "{}"},
                }
                for i in range(k)
            ],
        },
    ]
    msgs.extend({"role": "tool", "content": "result"} for _ in range(k))

    reads = 0
    orig_getitem = list.__getitem__

    class CountingList(list):
        def __getitem__(self, i):
            nonlocal reads
            reads += 1
            return orig_getitem(self, i)

    counting_msgs = CountingList(msgs)

    deepseek_v32_encoding.encode_messages(counting_msgs, thinking_mode="chat")

    # O(n) should be well under k^2/2 = 2048
    assert reads < k * 10, (
        f"Expected linear reads but got {reads} "
        f"(k={k}, quadratic would be ~{k * k // 2})"
    )


# --- GHSA-9862-57p7-p868: bad_words Pydantic cap and total-token limit ----


def test_bad_words_pydantic_cap_on_completion_request():
    with pytest.raises(ValidationError, match="at most 128"):
        CompletionRequest(
            model="test-model",
            prompt="hello",
            bad_words=[f"bad{i}" for i in range(200)],
        )


def test_bad_words_pydantic_cap_on_chat_request():
    with pytest.raises(ValidationError, match="at most 128"):
        ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hello"}],
            bad_words=[f"bad{i}" for i in range(200)],
        )


def test_bad_words_count_cap_at_sampling_params():
    with pytest.raises(VLLMValidationError, match="Too many bad_words"):
        SamplingParams(bad_words=[f"bad{i}" for i in range(200)])


class MultiTokenMockTokenizer:
    max_token_id = 1024

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(10))


def test_bad_words_total_token_limit_enforced_in_frontend():
    params = SamplingParams(bad_words=[f"word{i}" for i in range(120)])
    tokenizer = MultiTokenMockTokenizer()

    with pytest.raises(VLLMValidationError, match="Too many total bad word tokens"):
        params.update_from_tokenizer(tokenizer)
