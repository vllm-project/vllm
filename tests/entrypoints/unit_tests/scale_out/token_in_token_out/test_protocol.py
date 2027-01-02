# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the token_in_token_out request/response protocol.

These tests intentionally avoid spinning up a server — they exercise the
pydantic validators on `GenerateRequest` directly so they run fast and
fail loudly if the validator semantics ever drift.
"""

import json

import pytest
import torch
from pydantic import TypeAdapter, ValidationError

from vllm.entrypoints.scale_out.token_in_token_out.mm_serde import (
    encode_mm_kwargs_item,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
    DerenderChatRequest,
    DerenderChatStreamRequest,
    DerenderCompletionRequest,
    DerenderCompletionStreamRequest,
    GenerateDerenderResponse,
    GenerateDerenderStreamResponse,
    GenerateRequest,
    GenerateResponse,
    GenerateStreamResponse,
    GenerateTextResponse,
    GenerateTextStreamResponse,
    GenerateTokensChoice,
    GenerateTokensResponse,
    GenerateTokensStreamResponse,
    MultiModalFeatures,
    ParseContext,
    PlaceholderRangeInfo,
    RenderedGenerateRequest,
)
from vllm.exceptions import VLLMValidationError
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    MultiModalSharedField,
)
from vllm.sampling_params import SamplingParams


def _base_payload() -> dict:
    return {"token_ids": [1, 2, 3], "sampling_params": {}}


def test_omitted_max_tokens_is_not_provided():
    """Body without `max_tokens` must surface as 'not provided' so the
    server can apply its own default instead of the dataclass 16."""
    req = GenerateRequest.model_validate(_base_payload())
    # SamplingParams' dataclass default leaks through the parsed instance —
    # this is exactly the bug the server-side defaulting works around.
    assert req.sampling_params.max_tokens == 16
    assert not req.is_sampling_param_provided("max_tokens")


def test_explicit_max_tokens_is_provided():
    """Even when the client picks the same value as the dataclass default,
    it must register as explicitly set so the server won't override it."""
    payload = _base_payload()
    payload["sampling_params"] = {"max_tokens": 16}
    req = GenerateRequest.model_validate(payload)
    assert req.sampling_params.max_tokens == 16
    assert req.is_sampling_param_provided("max_tokens")

    payload["sampling_params"] = {"max_tokens": 256}
    req = GenerateRequest.model_validate(payload)
    assert req.sampling_params.max_tokens == 256
    assert req.is_sampling_param_provided("max_tokens")


def test_other_fields_tracked_independently():
    payload = _base_payload()
    payload["sampling_params"] = {"temperature": 0.0}
    req = GenerateRequest.model_validate(payload)
    assert not req.is_sampling_param_provided("max_tokens")
    assert req.is_sampling_param_provided("temperature")


def test_json_roundtrip_preserves_provided_keys():
    payload = _base_payload()
    payload["sampling_params"] = {"temperature": 0.5}
    req = GenerateRequest.model_validate_json(json.dumps(payload))
    assert not req.is_sampling_param_provided("max_tokens")
    assert req.is_sampling_param_provided("temperature")


def test_internal_instance_construction_treats_all_as_provided():
    """When internal callers build `GenerateRequest` from a pre-resolved
    `SamplingParams` instance, every field is considered explicitly set
    so server-side defaulting can't clobber values resolved upstream."""
    sp = SamplingParams(max_tokens=500, temperature=0.0)
    req = GenerateRequest(token_ids=[1, 2, 3], sampling_params=sp)
    assert req.is_sampling_param_provided("max_tokens")
    assert req.is_sampling_param_provided("temperature")
    # And keys we never touched should also count as provided in this path.
    assert req.is_sampling_param_provided("top_p")


def test_dump_roundtrip_keeps_default_max_tokens_provided():
    """`/render` returns `model_dump()` of a request built from a resolved
    `SamplingParams`. `max_tokens=16` equals the dataclass default, which
    `omit_defaults` leaves out; it must still reach generate as provided."""
    sp = SamplingParams(max_tokens=16)
    req = GenerateRequest(token_ids=[1, 2, 3], sampling_params=sp)
    dumped = req.model_dump()
    assert dumped["sampling_params"]["max_tokens"] == 16
    parsed = GenerateRequest.model_validate(json.loads(json.dumps(dumped)))
    assert parsed.sampling_params.max_tokens == 16
    assert parsed.is_sampling_param_provided("max_tokens")

    # A body that omitted ``max_tokens`` still omits it after a round trip.
    req = GenerateRequest.model_validate(_base_payload())
    assert "max_tokens" not in req.model_dump()["sampling_params"]


def test_multimodal_features_reject_mismatched_parallel_fields():
    with pytest.raises(ValueError, match="same length"):
        MultiModalFeatures(
            mm_hashes={"image": ["a", "b"]},
            mm_placeholders={"image": [PlaceholderRangeInfo(offset=0, length=1)]},
            kwargs_data={"image": ["encoded"]},
        )


def test_cache_only_features_reject_empty_mm_hash():
    with pytest.raises(ValidationError, match=r"mm_hashes\.image\.1"):
        MultiModalFeatures(
            mm_hashes={"image": ["a", ""]},
            mm_placeholders={
                "image": [PlaceholderRangeInfo(offset=i, length=1) for i in range(2)]
            },
        )


def _features(placeholders: dict[str, list[tuple[int, int, list[bool] | None]]]):
    return MultiModalFeatures(
        mm_hashes={
            modality: [f"{modality}-{i}" for i in range(len(ranges))]
            for modality, ranges in placeholders.items()
        },
        mm_placeholders={
            modality: [
                PlaceholderRangeInfo(offset=offset, length=length, is_embed=is_embed)
                for offset, length, is_embed in ranges
            ]
            for modality, ranges in placeholders.items()
        },
    )


def test_multimodal_features_accept_a_span_shared_across_modalities():
    """Qwen2.5-Omni and Qwen3-Omni place a video and its audio track on one
    span with `use_audio_in_video`, each embedding its own positions."""
    _features(
        {
            "image": [(0, 2, None)],
            "video": [(2, 4, [True, False, True, False])],
            "audio": [(2, 4, [False, True, False, True])],
        }
    )


@pytest.mark.parametrize(
    "placeholders",
    [
        pytest.param({"image": [(1, 2, None), (2, 2, None)]}, id="partial"),
        pytest.param({"video": [(0, 4, None)], "audio": [(1, 2, None)]}, id="nested"),
        pytest.param(
            {
                "video": [(0, 4, [True, False, True, False])],
                "audio": [(0, 2, [False, True])],
            },
            id="same-offset",
        ),
        pytest.param(
            {"video": [(0, 2, [True, False]), (0, 2, [False, True])]},
            id="same-modality",
        ),
        pytest.param(
            {"video": [(0, 2, [True, False])], "audio": [(0, 2, [True, True])]},
            id="intersecting-masks",
        ),
        pytest.param(
            {"video": [(0, 2, None)], "audio": [(0, 2, [False, True])]},
            id="absent-mask",
        ),
    ],
)
def test_multimodal_features_reject_overlapping_placeholders(placeholders):
    with pytest.raises(ValueError, match="non-overlapping"):
        _features(placeholders)


def _s3_ref(**overrides) -> dict:
    return {
        "uri": "s3://tensor-bucket/tenant/request/image-0",
        "format": "safetensors-v1",
        "nbytes": 1024,
        "digest": "a" * 64,
        **overrides,
    }


def test_tensor_reference_with_metadata_does_not_require_ec():
    request = GenerateRequest.model_validate(
        {
            **_base_payload(),
            "features": {
                "mm_hashes": {"image": ["a"]},
                "mm_placeholders": {"image": [{"offset": 0, "length": 1}]},
                "kwargs_refs": {"image": [_s3_ref()]},
                "mm_metadata": {"image": ["encoded-metadata"]},
            },
        }
    )

    assert request.features is not None
    assert request.features.kwargs_refs is not None
    (reference,) = request.features.kwargs_refs["image"]
    assert reference is not None
    assert reference.uri == "s3://tensor-bucket/tenant/request/image-0"


@pytest.mark.parametrize(
    ("modality", "transfer", "full_tensor", "rendered", "remote_tokens", "error"),
    [
        ("prompt_embeds", "ec", False, False, None, "prompt_embeds require kwargs"),
        ("prompt_embeds", "ec+kv", False, False, None, None),
        ("prompt_embeds", "ec+kv", False, False, 1, "outside transferred KV"),
        ("prompt_embeds", "kv", False, False, None, None),
        ("prompt_embeds", "ec", True, False, None, None),
        ("image", "ec", False, False, None, None),
        ("prompt_embeds", "ec", False, True, None, None),
    ],
)
def test_prompt_embedding_metadata_requires_kv_or_tensor_payload(
    modality, transfer, full_tensor, rendered, remote_tokens, error
):
    item = MultiModalKwargsItem({})
    if modality == "image":
        item["image_grid_thw"] = MultiModalFieldElem(
            torch.tensor([1, 2, 2]), MultiModalBatchedField(keep_on_cpu=True)
        )
    features = _features({modality: [(0, 2, None)]}).model_dump()
    features["mm_metadata"] = {modality: [encode_mm_kwargs_item(item)]}
    if full_tensor:
        item["embedding"] = MultiModalFieldElem(
            torch.ones(2, 4), MultiModalSharedField(batch_size=1)
        )
        features["kwargs_data"] = {modality: [encode_mm_kwargs_item(item)]}
    payload = {**_base_payload(), "features": features}
    if "ec" in transfer:
        payload["ec_transfer_params"] = {"do_remote": True}
    if "kv" in transfer:
        kv_params = {"do_remote_prefill": True}
        if remote_tokens is not None:
            kv_params["remote_num_tokens"] = remote_tokens
        payload["kv_transfer_params"] = kv_params
    request_cls = RenderedGenerateRequest if rendered else GenerateRequest
    if error:
        with pytest.raises(ValidationError, match=error):
            request_cls.model_validate(payload)
    else:
        request = request_cls.model_validate(payload)
        assert request.features is not None
        assert request.features.metadata_only_indices() == (
            {} if full_tensor else {modality: {0}}
        )
        assert request.ec_transfer_params == payload.get("ec_transfer_params")
        assert request.kv_transfer_params == payload.get("kv_transfer_params")


@pytest.mark.parametrize(
    ("is_embed", "remote_tokens", "sampling", "error"),
    [
        ([True, False], None, {}, None),
        (None, None, {}, "cannot end on a media embedding token"),
        ([True, True], None, {}, "cannot end on a media embedding token"),
        (
            [True, False],
            None,
            {"prompt_logprobs": 0},
            "requires reading transferred KV",
        ),
        (
            [True, False],
            None,
            {"prompt_logprob_token_ids": [[1]], "skip_reading_prefix_cache": False},
            "requires reading transferred KV",
        ),
        (
            [True, False],
            None,
            {"skip_reading_prefix_cache": True},
            "requires reading transferred KV",
        ),
        (None, 1, {}, "outside transferred KV coverage"),
        ([True, False], 2, {}, None),
        ([False, True], 2, {}, "outside transferred KV coverage"),
        (None, 3, {}, None),
    ],
)
def test_kv_only_metadata_requires_coverage(is_embed, remote_tokens, sampling, error):
    token_ids = [1, 2, 3]
    kv_params: dict[str, bool | int] = {"do_remote_prefill": True}
    if remote_tokens is not None:
        token_ids.append(4)  # Text follows the media in partial-KV cases.
        kv_params["remote_num_tokens"] = remote_tokens
    payload = {
        "token_ids": token_ids,
        "features": {
            "mm_hashes": {"image": ["image-0"]},
            "mm_placeholders": {
                "image": [{"offset": 1, "length": 2, "is_embed": is_embed}],
            },
            "mm_metadata": {"image": ["encoded-metadata"]},
        },
        "sampling_params": sampling,
        "kv_transfer_params": kv_params,
    }
    if error is not None:
        with pytest.raises(ValidationError, match=error):
            GenerateRequest.model_validate(payload)
    else:
        assert GenerateRequest.model_validate(payload).token_ids == token_ids


@pytest.mark.parametrize(
    ("features", "match"),
    [
        ({"kwargs_refs": {"video": [_s3_ref()]}}, "same modalities"),
        ({"kwargs_refs": {"image": [_s3_ref(), None]}}, "same length"),
        (
            {"kwargs_refs": {"image": [_s3_ref()]}, "kwargs_data": {"image": ["x"]}},
            "both kwargs_data and kwargs_refs",
        ),
        ({"kwargs_refs": {"image": [_s3_ref(backend="s3")]}}, "backend"),
        ({"kwargs_refs": {"image": [_s3_ref(format="pickle")]}}, "format"),
        ({"kwargs_refs": {"image": [_s3_ref(nbytes=0)]}}, "nbytes"),
        ({"kwargs_refs": {"image": [_s3_ref(digest="abc")]}}, "digest"),
        ({"kwargs_refs": {"image": [_s3_ref(endpoint="http://x")]}}, "endpoint"),
    ],
)
def test_multimodal_features_reject_invalid_tensor_references(features, match):
    with pytest.raises(ValidationError, match=match):
        MultiModalFeatures.model_validate(
            {
                "mm_hashes": {"image": ["a"]},
                "mm_placeholders": {"image": [{"offset": 0, "length": 1}]},
                **features,
            }
        )


def test_generate_request_rejects_placeholder_outside_prompt():
    with pytest.raises(ValueError, match="within the token_ids sequence"):
        GenerateRequest(
            token_ids=[1, 2, 3],
            sampling_params=SamplingParams(),
            features=MultiModalFeatures(
                mm_hashes={"image": ["a"]},
                mm_placeholders={"image": [PlaceholderRangeInfo(offset=2, length=2)]},
                kwargs_data={"image": ["encoded"]},
            ),
        )


def test_reasoning_parser_kwargs_rejects_unknown_keys():
    """The engine splats these into its reasoning parser's constructor, so a
    client must not be able to pass arbitrary keyword arguments."""
    payload = {**_base_payload(), "reasoning_parser_kwargs": {"tokenizer": None}}
    with pytest.raises(ValidationError, match="tokenizer"):
        GenerateRequest.model_validate(payload)


def test_rust_render_sampling_params_without_nulls_validate():
    """Rust render omits unset sampling fields; Python generate rejects nulls."""
    sampling_params = {"max_tokens": 64, "watermarking": True}
    request = GenerateRequest.model_validate(
        {"token_ids": [1, 2, 3], "sampling_params": sampling_params}
    )
    assert request.sampling_params.max_tokens == 64

    with pytest.raises(ValidationError, match="temperature"):
        GenerateRequest.model_validate(
            {
                "token_ids": [1, 2, 3],
                "sampling_params": {**sampling_params, "temperature": None},
            }
        )


def test_output_mode_defaults_to_tokens():
    assert GenerateRequest.model_validate(_base_payload()).output_mode == "tokens"


def test_output_mode_text_is_accepted():
    payload = {**_base_payload(), "output_mode": "text"}
    assert GenerateRequest.model_validate(payload).output_mode == "text"


def test_output_mode_derender_is_accepted_with_parse_context():
    payload = {
        **_base_payload(),
        "output_mode": "derender",
        "parse_context": {"include_reasoning": False, "history_tool_call_cnt": 2},
    }
    request = GenerateRequest.model_validate(payload)
    assert request.output_mode == "derender"
    assert request.parse_context is not None
    assert request.parse_context.include_reasoning is False
    assert request.parse_context.history_tool_call_cnt == 2


def test_parse_context_is_accepted_at_other_levels():
    """/render always sets it, so a prefill leg must accept it unchanged."""
    payload = {**_base_payload(), "parse_context": {}}
    assert GenerateRequest.model_validate(payload).output_mode == "tokens"


def test_parse_context_unknown_fields_rejected_only_in_derender_mode():
    """An unknown field from a newer /render must fail derender which would
    parse without it but not the levels that never read the context."""
    payload = {**_base_payload(), "parse_context": {"tool_choise": "auto"}}
    assert GenerateRequest.model_validate(payload).output_mode == "tokens"
    with pytest.raises(ValidationError, match="tool_choise"):
        GenerateRequest.model_validate({**payload, "output_mode": "derender"})


def test_parse_context_rejects_non_json_template_kwargs():
    """Render internal state must not become part of the wire shape."""
    with pytest.raises(ValidationError, match="chat_template_kwargs"):
        ParseContext(chat_template_kwargs={"_position_to_source": {(0, 0): "x"}})


@pytest.mark.parametrize("tools", [None, []])
def test_parse_context_to_chat_request_accepts_converter_tool_fields(tools):
    """The Anthropic converter emits these and coupled /v1/messages serves them."""
    chat_request = ParseContext(tools=tools, tool_choice="auto").to_chat_request()
    assert chat_request.tools == tools
    assert chat_request.tool_choice == "auto"


def test_parse_context_to_chat_request_rejects_unknown_named_tool():
    parse_context = ParseContext.model_validate(
        {"tool_choice": {"type": "function", "function": {"name": "nope"}}}
    )
    with pytest.raises(VLLMValidationError, match="tool_choice"):
        parse_context.to_chat_request()


def test_derender_mode_rejects_detokenize_false():
    payload = {
        "token_ids": [1, 2, 3],
        "sampling_params": {"detokenize": False},
        "output_mode": "derender",
    }
    with pytest.raises(ValidationError, match="detokenize"):
        GenerateRequest.model_validate(payload)


@pytest.mark.parametrize("output_mode", ["bogus", None])
def test_output_mode_rejects_unsupported_levels(output_mode):
    """Levels the server does not implement fail instead of falling back to
    tokens which would answer 200 with the wrong response shape."""
    payload = {**_base_payload(), "output_mode": output_mode}
    with pytest.raises(ValidationError, match="output_mode"):
        GenerateRequest.model_validate(payload)


def test_text_mode_rejects_detokenize_false():
    payload = {
        "token_ids": [1, 2, 3],
        "sampling_params": {"detokenize": False},
        "output_mode": "text",
    }
    with pytest.raises(ValidationError, match="detokenize"):
        GenerateRequest.model_validate(payload)


def test_tokens_mode_allows_detokenize_false():
    payload = {
        "token_ids": [1, 2, 3],
        "sampling_params": {"detokenize": False},
        "output_mode": "tokens",
    }
    assert GenerateRequest.model_validate(payload).output_mode == "tokens"


def test_response_without_output_mode_parses_as_tokens():
    """Existing clients and older servers never send output_mode."""
    parsed = TypeAdapter[GenerateResponse](GenerateResponse).validate_python(
        {"choices": [{"index": 0, "token_ids": [1]}]}
    )
    assert isinstance(parsed, GenerateTokensResponse)
    assert parsed.output_mode == "tokens"


def test_stream_chunk_without_output_mode_parses_as_tokens():
    parsed = TypeAdapter[GenerateStreamResponse](
        GenerateStreamResponse
    ).validate_python({"choices": [{"index": 0, "token_ids": [1]}]})
    assert isinstance(parsed, GenerateTokensStreamResponse)


def test_text_response_and_chunk_dispatch_on_output_mode():
    response = TypeAdapter[GenerateResponse](GenerateResponse).validate_python(
        {"output_mode": "text", "choices": [{"index": 0, "text": "hi"}]}
    )
    chunk = TypeAdapter[GenerateStreamResponse](GenerateStreamResponse).validate_python(
        {"output_mode": "text", "choices": [{"index": 0, "text": "hi"}]}
    )
    assert isinstance(response, GenerateTextResponse)
    assert isinstance(chunk, GenerateTextStreamResponse)


def test_derender_chunk_dispatches_and_derender_stream_request_rejects_it():
    chunk = {
        "output_mode": "derender",
        "choices": [{"index": 0, "delta": {"content": "hi"}}],
    }
    parsed = TypeAdapter[GenerateStreamResponse](
        GenerateStreamResponse
    ).validate_python(chunk)
    assert isinstance(parsed, GenerateDerenderStreamResponse)
    with pytest.raises(ValidationError, match="output_mode"):
        DerenderChatStreamRequest.model_validate(
            {"stream": True, "generate_chunk": chunk}
        )


def test_text_response_requires_text_on_every_choice():
    with pytest.raises(ValidationError, match="text"):
        TypeAdapter(GenerateResponse).validate_python(
            {"output_mode": "text", "choices": [{"index": 0}]}
        )


def test_derender_response_dispatches_on_output_mode():
    parsed = TypeAdapter[GenerateResponse](GenerateResponse).validate_python(
        {
            "output_mode": "derender",
            "choices": [
                {
                    "index": 0,
                    "token_ids": [1],
                    "message": {"role": "assistant", "content": "hi"},
                }
            ],
        }
    )
    assert isinstance(parsed, GenerateDerenderResponse)
    assert parsed.choices[0].message.content == "hi"


@pytest.mark.parametrize("output_mode", [None, 5])
def test_response_rejects_unknown_output_mode(output_mode):
    with pytest.raises(ValidationError):
        TypeAdapter(GenerateResponse).validate_python(
            {"output_mode": output_mode, "choices": []}
        )


def test_derender_requests_accept_responses_without_output_mode():
    DerenderChatRequest.model_validate(
        {"generate_response": {"choices": [{"index": 0, "token_ids": [1]}]}}
    )
    DerenderChatStreamRequest.model_validate(
        {
            "stream": True,
            "generate_chunk": {"choices": [{"index": 0, "token_ids": [1]}]},
        }
    )


def test_derender_chat_request_rejects_derender_responses():
    derendered = {
        "output_mode": "derender",
        "choices": [
            {
                "index": 0,
                "token_ids": [1],
                "message": {"role": "assistant", "content": "hi"},
            }
        ],
    }
    with pytest.raises(ValidationError, match="output_mode"):
        DerenderChatRequest.model_validate({"generate_response": derendered})


def test_derender_requests_reject_text_responses():
    """Text responses are already detokenized with stop strings applied, so
    re-decoding their token_ids would silently undo the truncation."""
    text = {"output_mode": "text", "choices": [{"index": 0, "text": "hi"}]}
    with pytest.raises(ValidationError, match="output_mode"):
        DerenderChatRequest.model_validate({"generate_response": text})
    with pytest.raises(ValidationError, match="output_mode"):
        DerenderCompletionRequest.model_validate({"generate_responses": [text]})
    with pytest.raises(ValidationError, match="output_mode"):
        DerenderChatStreamRequest.model_validate(
            {"stream": True, "generate_chunk": text}
        )
    with pytest.raises(ValidationError, match="output_mode"):
        DerenderCompletionStreamRequest.model_validate(
            {"stream": True, "generate_chunk": text}
        )


def test_tokens_response_echoes_output_mode_without_text():
    dumped = GenerateTokensResponse(
        choices=[GenerateTokensChoice(index=0, token_ids=[1])]
    ).model_dump()
    assert dumped["output_mode"] == "tokens"
    assert "text" not in dumped["choices"][0]
