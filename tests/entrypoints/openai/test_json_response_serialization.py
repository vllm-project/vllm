# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for non-blocking prompt_logprobs clamping, validation bypass, and
byte-identical JSON serialization on OpenAI `/v1/completions` and
`/v1/chat/completions` endpoints."""

import asyncio
import copy
import json
import math
import warnings
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.generate.base.serving import (
    clamp_prompt_logprobs,
    clamp_prompt_logprobs_async,
)
from vllm.entrypoints.openai.chat_completion import api_router as chat_router
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
)
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.openai.completion import api_router as completion_router
from vllm.entrypoints.openai.completion.protocol import (
    CompletionLogProbs,
    CompletionRequest,
    CompletionResponse,
    CompletionResponseChoice,
)
from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
from vllm.entrypoints.serve.engine.protocol import OpenAIBaseModel, UsageInfo
from vllm.entrypoints.serve.utils import api_utils
from vllm.logprobs import FlatLogprobs, Logprob
from vllm.outputs import CompletionOutput, RequestOutput

_Plp = list[dict[int, Logprob] | None]


class _CitedChatMessage(ChatMessage):
    citations: list[str] | None = None


class _TrailingPlpModel(OpenAIBaseModel):
    id: str = "t1"
    prompt_logprobs: list[dict[int, Logprob] | None] | None = None


def _set_limits(mp: pytest.MonkeyPatch, min_entries: int, chunk_entries: int) -> None:
    mp.setattr(api_utils, "_CHUNKED_PROMPT_LOGPROBS_MIN_ENTRIES", min_entries)
    mp.setattr(api_utils, "_CHUNKED_PROMPT_LOGPROBS_CHUNK_ENTRIES", chunk_entries)


def _plp(
    rows: int, w: int = 4, *, nones: int = 1, base: int = 0, clamp: bool = True
) -> _Plp:
    out: _Plp = [None] * nones + [
        {
            base + j: Logprob(
                float("-inf") if (r == 0 and j == w - 1) else -0.1 * j,
                j + 1,
                f'tok_{j}_"世界"\n' if j == 0 else f"t{j}",
            )
            for j in range(w)
        }
        for r in range(rows)
    ]
    if clamp:
        clamp_prompt_logprobs(out)
    return out


def _cmpl(plp: _Plp | None, choices=None, **extra) -> CompletionResponse:
    c = choices or [CompletionResponseChoice(index=0, text="ok", prompt_logprobs=plp)]
    return CompletionResponse(
        id="c1", created=1, model="m", choices=c, usage=UsageInfo(), **extra
    )


def _chat(plp: _Plp | None, choices=None, **extra) -> ChatCompletionResponse:
    c = choices or [
        ChatCompletionResponseChoice(
            index=0, message=ChatMessage(role="assistant", content="ok")
        )
    ]
    return ChatCompletionResponse(
        id="c1",
        created=1,
        model="m",
        choices=c,
        prompt_logprobs=plp,
        usage=UsageInfo(),
        **extra,
    )


async def _assert_serialized(
    model, *, chunked: bool, expected: bytes | None = None
) -> list[bytes]:
    resp = await api_utils.create_model_json_response(model)
    assert hasattr(resp, "body_iterator") is chunked
    parts = (
        [
            c if isinstance(c, bytes) else c.encode("utf-8")
            async for c in resp.body_iterator
        ]
        if hasattr(resp, "body_iterator")
        else [bytes(resp.body)]
    )
    if chunked:
        assert all(
            isinstance(p, bytes) and len(p) > 1 and p not in (b"[", b",", b"]")
            for p in parts
        )
    body = b"".join(parts)
    assert int(resp.headers["content-length"]) == len(body)
    assert body == (expected or JSONResponse(model.model_dump()).body)
    return parts


@pytest.mark.asyncio
@pytest.mark.parametrize("num_rows", [2, 12])
async def test_openai_routers_json_parity_headers_and_load_tracking(
    monkeypatch: pytest.MonkeyPatch, num_rows: int
):
    """Small and chunked router responses match JSONResponse byte-for-byte,
    preserve headers/load tracking, emit zero warnings, and keep extras."""
    _set_limits(monkeypatch, 24, 12)
    plp = _plp(num_rows)
    cmpl_resp = _cmpl(
        plp,
        [
            CompletionResponseChoice(index=0, text="hello 世界", prompt_logprobs=plp),
            CompletionResponseChoice(index=1, text="world", prompt_logprobs=plp),
        ],
        prompt_logprobs=42,
    )
    chat_resp = _chat(
        plp,
        [
            ChatCompletionResponseChoice(
                index=0,
                message=_CitedChatMessage(
                    role="assistant", content="hi 🚀", citations=["d1"]
                ),
            ),
            ChatCompletionResponseChoice(
                index=1, message=ChatMessage(role="assistant")
            ),
        ],
        extra_custom_field="kept",
    )

    stub = SimpleNamespace(
        create_completion=lambda req, raw: asyncio.sleep(0, result=cmpl_resp),
        create_chat_completion=lambda req, raw: asyncio.sleep(0, result=chat_resp),
    )
    app = FastAPI()
    app.state.enable_server_load_tracking = True
    app.state.server_load_metrics = 0
    app.state.openai_serving_completion = stub
    app.state.openai_serving_chat = stub
    app.state.openai_serving_chat_batch = None
    completion_router.attach_router(app)
    chat_router.attach_router(app)

    hdrs = {"endpoint-load-metrics-format": "TEXT"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            r_cmpl = await client.post(
                "/v1/completions", json={"model": "m", "prompt": "hi"}, headers=hdrs
            )
            r_chat = await client.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                headers=hdrs,
            )

    assert [w for w in caught if "Pydantic" in str(w.message)] == []
    assert app.state.server_load_metrics == 0
    for http_resp, model in ((r_cmpl, cmpl_resp), (r_chat, chat_resp)):
        expected = JSONResponse(content=model.model_dump()).body
        assert http_resp.status_code == 200
        assert http_resp.headers["content-type"] == "application/json"
        assert int(http_resp.headers["content-length"]) == len(expected)
        assert "endpoint-load-metrics" in http_resp.headers
        assert http_resp.content == expected
    assert json.loads(r_cmpl.content)["prompt_logprobs"] == 42
    assert json.loads(r_chat.content)["extra_custom_field"] == "kept"


@pytest.mark.asyncio
async def test_clamp_prompt_logprobs_async_parity_and_wide_row_yielding():
    """clamp_prompt_logprobs_async matches sync clamping across empty, narrow,
    and wide rows while yielding cooperatively within a single wide row."""
    assert await clamp_prompt_logprobs_async(None) is None
    assert await clamp_prompt_logprobs_async([]) == []

    # Wide row with -inf at start, middle, and end plus +inf and NaN.
    wide: dict[int, Logprob] = {
        i: Logprob(
            float("-inf")
            if i in (0, 25, 49)
            else (
                float("inf")
                if i == 10
                else (float("nan") if i == 20 else -0.25 * (i % 7))
            ),
            i + 1,
            f"t{i}",
        )
        for i in range(50)
    }
    narrow: _Plp = [None, {}, {1: Logprob(float("-inf"), 1, "a")}, wide, None]
    expected = copy.deepcopy(narrow)
    clamp_prompt_logprobs(expected)

    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    ticker = asyncio.create_task(tick())
    await asyncio.sleep(0)
    try:
        before = ticks
        result = await clamp_prompt_logprobs_async(narrow, chunk_entries=8)
        assert ticks - before >= 6
    finally:
        ticker.cancel()

    assert result is narrow
    assert result[2] is not None and result[2][1].logprob == -9999.0
    assert result[3] is not None
    for idx in (0, 25, 49):
        assert result[3][idx].logprob == -9999.0
    assert result[3][10].logprob == float("inf")
    assert math.isnan(result[3][20].logprob)
    assert expected[3] is not None
    for k, lp in result[3].items():
        ref = expected[3][k]
        assert (math.isnan(lp.logprob) and math.isnan(ref.logprob)) or (
            lp.logprob == ref.logprob
        )
        assert lp.rank == ref.rank and lp.decoded_token == ref.decoded_token


@pytest.mark.asyncio
async def test_completion_and_chat_serving_assign_after_parity_and_flat_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    """Assign-after prompt_logprobs preserves Pydantic parity (fields_set,
    dump, exclude_unset, extra, 0 warnings), shares lists across n>1 choices,
    clamps asynchronously, and falls back to Pydantic validation on FlatLogprobs."""
    _set_limits(monkeypatch, 24, 16)
    cmpl_serving = object.__new__(OpenAIServingCompletion)
    cmpl_serving.enable_prompt_tokens_details = False
    cmpl_serving.enable_per_request_metrics = False
    cmpl_serving.system_fingerprint = None

    chunk_dumps: list[int] = []
    real_adapter = api_utils._PROMPT_LOGPROBS_ADAPTER

    def _spy(value, *args, **kwargs):
        if len(value) > 1:
            chunk_dumps.append(len(value))
        return real_adapter.dump_json(value, *args, **kwargs)

    monkeypatch.setattr(
        api_utils, "_PROMPT_LOGPROBS_ADAPTER", SimpleNamespace(dump_json=_spy)
    )

    def _to_resp(
        plps: list,
        n: int,
        width: int | None,
        *,
        clamp_plp: bool = True,
    ) -> CompletionResponse:
        batch = [
            RequestOutput(
                f"r-{p}",
                f"p-{p}",
                list(range(max(len(plp), 1))),
                plp,
                [
                    CompletionOutput(
                        c, f"p{p}c{c}", [c], None, None, finish_reason="stop"
                    )
                    for c in range(n)
                ],
                True,
            )
            for p, plp in enumerate(plps)
        ]
        req = CompletionRequest(
            model="m",
            prompt=["a"] * len(batch) if len(batch) > 1 else "a",
            n=n,
            prompt_logprobs=width - 1 if width is not None else None,
        )
        return cmpl_serving.request_output_to_completion_response(
            batch,
            req,
            "c1",
            1,
            "m",
            None,
            RequestResponseMetadata(request_id="c1"),
            should_clamp_prompt_logprobs=clamp_plp,
        )

    for num_prompts, n in ((1, 2), (2, 2)):
        plps = [_plp(11, 4, base=p * 100, clamp=False) for p in range(num_prompts)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resp = _to_resp(plps, n, 4)
        assert [w for w in caught if "Pydantic" in str(w.message)] == []
        for p in range(num_prompts):
            c0, c1 = resp.choices[p * n], resp.choices[p * n + 1]
            assert c0.prompt_logprobs is plps[p]
            assert c0.prompt_logprobs is c1.prompt_logprobs
            assert "prompt_logprobs" in c0.model_fields_set
            assert "prompt_logprobs" in c1.model_fields_set
            ref_choice = CompletionResponseChoice(
                index=c0.index,
                text=c0.text,
                logprobs=c0.logprobs,
                finish_reason=c0.finish_reason,
                stop_reason=c0.stop_reason,
                prompt_logprobs=plps[p],
                prompt_token_ids=c0.prompt_token_ids,
                token_ids=c0.token_ids,
                routed_experts=c0.routed_experts,
                weight_versions=c0.weight_versions,
            )
            assert c0.model_fields_set == ref_choice.model_fields_set
            assert c0.model_dump() == ref_choice.model_dump()
            assert c0.model_dump(exclude_unset=True) == ref_choice.model_dump(
                exclude_unset=True
            )
            assert c0.model_dump_json() == ref_choice.model_dump_json()
        if num_prompts > 1:
            p0, p1 = resp.choices[0].prompt_logprobs, resp.choices[n].prompt_logprobs
            assert p0 is not p1 and p0 != p1
        chunk_dumps.clear()
        await _assert_serialized(resp, chunked=True)
        assert chunk_dumps == [4, 4, 4] * num_prompts

    # should_clamp_prompt_logprobs=False skips re-clamping (used after async clamp).
    unclamped = _plp(2, 2, clamp=False)
    resp_unclamped = _to_resp([unclamped], n=1, width=2, clamp_plp=False)
    assert resp_unclamped.choices[0].prompt_logprobs is unclamped
    assert unclamped[1] is not None and unclamped[1][1].logprob == float("-inf")

    # Empty list stays shared.
    empty_resp = _to_resp([[]], n=2, width=None)
    assert empty_resp.choices[0].prompt_logprobs == []
    assert (
        empty_resp.choices[0].prompt_logprobs is empty_resp.choices[1].prompt_logprobs
    )

    # FlatLogprobs fallback: validated once by Pydantic and shared across n=2.
    flat = FlatLogprobs()
    flat.append(None)
    flat.append({1: Logprob(-0.5, 1, "a"), 2: Logprob(-1.0, 2, "b")})
    flat_resp = _to_resp([flat], n=2, width=2)
    assert isinstance(flat_resp.choices[0].prompt_logprobs, list)
    assert flat_resp.choices[0].prompt_logprobs is flat_resp.choices[1].prompt_logprobs

    # ChatCompletion serving: async clamp + assign-after list + FlatLogprobs fallback.
    chat_serving = object.__new__(OpenAIServingChat)
    chat_serving._include_reasoning_tokens_details = False
    chat_serving.enable_prompt_tokens_details = False
    chat_serving.enable_per_request_metrics = False
    chat_serving.enable_log_outputs = False
    chat_serving.request_logger = None
    chat_serving.system_fingerprint = None
    chat_serving.enable_auto_tools = False
    chat_serving.parser_cls = None
    chat_serving.response_role = "assistant"

    chat_plp = _plp(4, 3, clamp=False)

    async def _gen(plp_val):
        yield RequestOutput(
            "chat-1",
            "hi",
            [1, 2, 3, 4, 5],
            plp_val,
            [CompletionOutput(0, "hello", [10], None, None, finish_reason="stop")],
            True,
        )

    chat_req = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], prompt_logprobs=2
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        chat_resp = await chat_serving.chat_completion_full_generator(
            chat_req,
            _gen(chat_plp),
            "chat-1",
            "m",
            [],
            None,  # type: ignore[arg-type]
            RequestResponseMetadata(request_id="chat-1"),
        )
    assert [w for w in caught if "Pydantic" in str(w.message)] == []
    assert isinstance(chat_resp, ChatCompletionResponse)
    assert chat_resp.prompt_logprobs is chat_plp
    assert chat_plp[1] is not None and chat_plp[1][2].logprob == -9999.0
    assert "prompt_logprobs" in chat_resp.model_fields_set
    ref_chat = ChatCompletionResponse(
        id=chat_resp.id,
        created=chat_resp.created,
        model=chat_resp.model,
        choices=chat_resp.choices,
        usage=chat_resp.usage,
        system_fingerprint=chat_resp.system_fingerprint,
        prompt_logprobs=chat_plp,
        prompt_token_ids=chat_resp.prompt_token_ids,
        prompt_text=chat_resp.prompt_text,
        kv_transfer_params=chat_resp.kv_transfer_params,
        ec_transfer_params=chat_resp.ec_transfer_params,
        metrics=chat_resp.metrics,
    )
    assert chat_resp.model_fields_set == ref_chat.model_fields_set
    assert chat_resp.model_dump() == ref_chat.model_dump()
    assert chat_resp.model_dump(exclude_unset=True) == ref_chat.model_dump(
        exclude_unset=True
    )
    assert chat_resp.model_dump_json() == ref_chat.model_dump_json()

    chat_flat_resp = await chat_serving.chat_completion_full_generator(
        chat_req,
        _gen(flat),
        "chat-2",
        "m",
        [],
        None,  # type: ignore[arg-type]
        RequestResponseMetadata(request_id="chat-2"),
    )
    assert isinstance(chat_flat_resp, ChatCompletionResponse)
    assert isinstance(chat_flat_resp.prompt_logprobs, list)


@pytest.mark.asyncio
async def test_aggregate_n_gt_1_threshold_triggers_chunking_and_dedup(
    monkeypatch: pytest.MonkeyPatch,
):
    """When n>1 choices are each below MIN_ENTRIES but their aggregate sum
    reaches MIN_ENTRIES, chunked serialization and id(plp) dedup activate."""
    _set_limits(monkeypatch, min_entries=24, chunk_entries=16)
    plp = _plp(1, 4, nones=1)  # 2 rows * 4 = 8 entries per choice (< 24)
    choices = []
    for i in range(4):  # aggregate = 32 >= 24
        c = CompletionResponseChoice(index=i, text=f"c{i}", prompt_logprobs=None)
        c.prompt_logprobs = plp
        choices.append(c)
    model = _cmpl(plp, choices=choices)

    dump_calls = 0
    real_adapter = api_utils._PROMPT_LOGPROBS_ADAPTER

    def _spy(value, *args, **kwargs):
        nonlocal dump_calls
        dump_calls += 1
        return real_adapter.dump_json(value, *args, **kwargs)

    monkeypatch.setattr(
        api_utils, "_PROMPT_LOGPROBS_ADAPTER", SimpleNamespace(dump_json=_spy)
    )
    await _assert_serialized(model, chunked=True)
    assert dump_calls == 1


@pytest.mark.asyncio
async def test_wide_row_sub_chunking_parity_yielding_and_zero_tiny_frames(
    monkeypatch: pytest.MonkeyPatch,
):
    """Wide rows (width > chunk_entries, e.g. prompt_logprobs=-1) sub-chunk
    dict slices with byte-identical parity, event-loop yields, and no 1-byte
    ASGI frames across None/{}/narrow/wide mixtures."""
    _set_limits(monkeypatch, min_entries=20, chunk_entries=8)
    wide_row = {
        j: Logprob(-0.05 * j, j + 1, f'w_{j}_"中文"' if j % 7 == 0 else f"w{j}")
        for j in range(30)
    }
    narrow_row = {j: Logprob(-0.1 * j, j + 1, f"n{j}") for j in range(3)}

    cases: list[_Plp] = [
        [None, wide_row],
        [None, wide_row, wide_row, None],
        [{}, wide_row, {}],
        [narrow_row, wide_row],
        [wide_row],
    ]
    for plp in cases:
        for model in (_chat(plp), _cmpl(plp), _TrailingPlpModel(prompt_logprobs=plp)):
            parts = await _assert_serialized(
                model, chunked=True, expected=model.model_dump_json().encode("utf-8")
            )
            assert len(parts) >= 4

    # Verify cooperative yielding within a single wide row.
    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    single_wide = _chat(
        [None, {j: Logprob(-0.01 * j, j + 1, f"t{j}") for j in range(60)}]
    )
    ticker = asyncio.create_task(tick())
    await asyncio.sleep(0)
    try:
        before = ticks
        await _assert_serialized(
            single_wide,
            chunked=True,
            expected=single_wide.model_dump_json().encode("utf-8"),
        )
        assert ticks - before >= 6
    finally:
        ticker.cancel()


@pytest.mark.asyncio
async def test_chunked_serialization_edge_cases_nan_inf_and_trailing_absorption(
    monkeypatch: pytest.MonkeyPatch,
):
    """Covers None/[]/all-None/empty-dict prompt_logprobs, 1-chunk & multi-chunk
    boundaries, trailing short suffix absorption, and NaN/+inf/-inf parity in
    both prompt_logprobs and shell fields."""
    _set_limits(monkeypatch, 20, 12)
    empty_plps: tuple[_Plp | None, ...] = (None, [])
    for plp in empty_plps:
        model = _cmpl(plp)
        await _assert_serialized(
            model, chunked=False, expected=model.model_dump_json().encode("utf-8")
        )

    empty_dict_plp: _Plp = [{}, *_plp(6, 4, nones=0), None]
    for model in (
        _cmpl(_plp(8, 4, nones=5)),
        _chat(empty_dict_plp),
        _chat([None] * 25),
        _TrailingPlpModel(prompt_logprobs=_plp(8, 4)),
    ):
        await _assert_serialized(model, chunked=True)

    _set_limits(monkeypatch, 10, 40)
    await _assert_serialized(_chat(_plp(4, 4)), chunked=True)  # 1-chunk large payload

    # NaN / +inf / -inf inside prompt_logprobs AND inside shell typed/extra fields.
    _set_limits(monkeypatch, 20, 8)
    for rows, chunked in ((2, False), (8, True)):
        nan_plp = _plp(rows, 4)
        assert nan_plp[1] is not None
        nan_plp[1][0] = Logprob(float("nan"), 1, "nan")
        nan_plp[1][1] = Logprob(float("inf"), 2, "inf")
        nan_plp[1][2] = Logprob(float("-inf"), 3, "ninf")
        shell_lp = CompletionLogProbs(
            text_offset=[0],
            token_logprobs=[float("nan")],
            tokens=["x"],
            top_logprobs=[{"x": float("inf")}],
        )
        cmpl_nan = _cmpl(
            nan_plp,
            choices=[
                CompletionResponseChoice(
                    index=0, text="ok", logprobs=shell_lp, prompt_logprobs=nan_plp
                )
            ],
            extra_nan=float("nan"),
        )
        chat_nan = _chat(nan_plp, extra_inf=float("-inf"))
        for model in (cmpl_nan, chat_nan):
            await _assert_serialized(
                model, chunked=chunked, expected=model.model_dump_json().encode("utf-8")
            )


@pytest.mark.asyncio
async def test_render_lock_serializes_concurrent_renders_and_releases_before_stream(
    monkeypatch: pytest.MonkeyPatch,
):
    """Concurrent large renders serialize cleanly under the per-loop render
    lock without blocking small requests, and release the lock before
    StreamingResponse body streaming begins."""
    _set_limits(monkeypatch, min_entries=16, chunk_entries=8)
    model_a = _chat(_plp(10, 4))
    model_b = _chat(_plp(10, 4, base=100))
    small_model = _chat(_plp(1, 2))

    active = 0
    max_active = 0
    orig_chunked = api_utils._serialize_prompt_logprobs_chunked

    async def _tracked_chunked(plp, width):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        try:
            return await orig_chunked(plp, width)
        finally:
            active -= 1

    monkeypatch.setattr(
        api_utils, "_serialize_prompt_logprobs_chunked", _tracked_chunked
    )

    # First render returns StreamingResponse without consuming body_iterator yet:
    # lock must already be released so a second render proceeds immediately.
    resp_unconsumed = await api_utils.create_model_json_response(model_a)
    assert not api_utils._get_render_lock().locked()

    # Concurrent renders serialize one at a time, while a small request runs freely.
    r1, r2, r_small = await asyncio.gather(
        api_utils.create_model_json_response(model_a),
        api_utils.create_model_json_response(model_b),
        api_utils.create_model_json_response(small_model),
    )
    assert max_active == 1
    assert not hasattr(r_small, "body_iterator")
    for resp, m in ((resp_unconsumed, model_a), (r1, model_a), (r2, model_b)):
        body = b"".join([c async for c in resp.body_iterator])
        assert int(resp.headers["content-length"]) == len(body)
        assert body == m.model_dump_json().encode("utf-8")


@pytest.mark.asyncio
async def test_send_parts_pops_progressively_and_yields_cooperatively():
    """_send_parts frees sent slices progressively, and end-to-end clamp +
    chunked serialization yields cooperatively across the event loop."""
    backing = [b"chunk-0", b"chunk-1", b"chunk-2"]
    it = api_utils._send_parts(backing)
    out = []
    out.append(await anext(it))
    assert len(backing) == 2
    out.append(await anext(it))
    assert len(backing) == 1
    out.append(await anext(it))
    assert backing == []
    assert out == [b"chunk-0", b"chunk-1", b"chunk-2"]

    # Realistic 2048x21 (~43K entries) end-to-end clamp + build + serialize check
    # at default chunk limits (2,048 entries/chunk -> ~20 yields per phase).
    plp = _plp(2047, 21, clamp=False)
    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            await asyncio.sleep(0)
            ticks += 1

    ticker = asyncio.create_task(tick())
    await asyncio.sleep(0)
    try:
        before_clamp = ticks
        await clamp_prompt_logprobs_async(plp)
        clamp_ticks = ticks - before_clamp

        model = _chat(None)
        model.prompt_logprobs = plp
        before_serialize = ticks
        resp = await api_utils.create_model_json_response(model)
        serialize_ticks = ticks - before_serialize

        assert hasattr(resp, "body_iterator")
        body = b"".join([c async for c in resp.body_iterator])
        assert int(resp.headers["content-length"]) == len(body)
    finally:
        ticker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await ticker

    assert clamp_ticks >= 15
    assert serialize_ticks >= 15
    assert body == model.model_dump_json().encode("utf-8")


@pytest.mark.asyncio
async def test_completion_create_uses_async_clamp_without_sync_reclamp(
    monkeypatch: pytest.MonkeyPatch,
):
    """OpenAIServingCompletion._create_completion clamps prompt_logprobs via
    clamp_prompt_logprobs_async and passes should_clamp_prompt_logprobs=False."""
    import vllm.entrypoints.openai.completion.serving as cmpl_serving_mod

    serving = object.__new__(OpenAIServingCompletion)
    serving.enable_prompt_tokens_details = False
    serving.enable_per_request_metrics = False
    serving.enable_log_outputs = False
    serving.request_logger = None
    serving.system_fingerprint = None
    serving.default_sampling_params = {}
    serving.override_max_tokens = None
    serving.model_config = SimpleNamespace(max_model_len=128, is_encoder_decoder=False)
    serving.models = SimpleNamespace(model_name=lambda _lora: "m")
    serving.renderer = SimpleNamespace(tokenizer=None)

    plp = _plp(4, 3, clamp=False)

    async def _fake_generate(*args, **kwargs):
        yield RequestOutput(
            "r-0",
            "hi",
            [1, 2, 3, 4, 5],
            plp,
            [
                CompletionOutput(0, "a", [10], None, None, finish_reason="stop"),
                CompletionOutput(1, "b", [11], None, None, finish_reason="stop"),
            ],
            True,
        )

    async def _fake_render(_req):
        return [{"type": "token", "prompt_token_ids": [1, 2, 3, 4, 5]}]

    serving.engine_client = SimpleNamespace(generate=_fake_generate)
    monkeypatch.setattr(serving, "render_completion_request", _fake_render)
    monkeypatch.setattr(serving, "_maybe_get_adapters", lambda _req: None)
    monkeypatch.setattr(serving, "_log_inputs", lambda *args, **kw: None)
    monkeypatch.setattr(serving, "_get_session_id", lambda *args, **kw: None)
    monkeypatch.setattr(serving, "_get_data_parallel_rank", lambda *args, **kw: None)

    async_clamp_calls = 0
    real_async_clamp = cmpl_serving_mod.clamp_prompt_logprobs_async

    async def _spy_async_clamp(val, *args, **kwargs):
        nonlocal async_clamp_calls
        async_clamp_calls += 1
        return await real_async_clamp(val, *args, **kwargs)

    def _forbid_sync_clamp(_val):
        raise AssertionError("sync clamp_prompt_logprobs must not run in async path")

    monkeypatch.setattr(
        cmpl_serving_mod, "clamp_prompt_logprobs_async", _spy_async_clamp
    )
    monkeypatch.setattr(cmpl_serving_mod, "clamp_prompt_logprobs", _forbid_sync_clamp)

    req = CompletionRequest(
        model="m", prompt="hi", n=2, max_tokens=2, prompt_logprobs=2
    )
    resp = await serving._create_completion(req, raw_request=None)
    assert isinstance(resp, CompletionResponse)
    assert async_clamp_calls == 1
    assert resp.choices[0].prompt_logprobs is plp
    assert resp.choices[1].prompt_logprobs is plp
    assert plp[1] is not None and plp[1][2].logprob == -9999.0
