# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Non-streaming tokens-mode generate responses rendered from sample logprobs
kept as FlatLogprobs engine rows: the same JSON (values and key order) as the
per-entry pydantic path, which every other case still uses."""

import asyncio
import io
import json
from collections.abc import AsyncGenerator
from unittest.mock import MagicMock

import numpy as np
import pybase64 as base64
import pytest
import regex as re
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from tests.entrypoints.scale_out.token_in_token_out.test_generate_stream import (
    MODEL_NAME,
    _build_serving_tokens,
    _make_request_output,
    _mock_engine,
    _stream,
)
from tests.v1.engine.utils import make_logprobs_processor, update_sample_logprobs
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.scale_out.token_in_token_out import logprobs_render
from vllm.entrypoints.scale_out.token_in_token_out import serving as serving_mod
from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
    GenerateRequest,
    GenerateResponseBase,
    RenderedGenerateResponse,
)
from vllm.exceptions import GenerationError
from vllm.logprobs import Logprob, create_sample_logprobs
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import SamplingParams
from vllm.utils.serial_utils import numpy2base64
from vllm.v1.engine.logprobs import LogprobsProcessor
from vllm.v1.outputs import LogprobsLists


@pytest.fixture(autouse=True)
def _fixed_created_time(monkeypatch):
    """Compared bodies are built at different times; `created` must match."""
    monkeypatch.setattr(serving_mod.time, "time", lambda: 1700000000.0)


def _rows(n, slots, seed=0, vocab=50_000):
    """Engine-like rows: distinct candidates; on even rows the sampled token
    (slot 0) is also one of the top-k; one -inf value. Ranks are int64."""
    rng = np.random.default_rng(seed)
    ids = np.stack([rng.choice(vocab, slots, replace=False) for _ in range(n)])
    if slots > 1:
        for i in range(0, n, 2):
            ids[i, 0] = ids[i, 1 + i % (slots - 1)]
    lps = (-rng.random((n, slots)) * 20).astype(np.float32)
    lps[0, -1] = -np.inf
    return ids.astype(np.int32), lps, rng.integers(0, 100, n)


def _stored(k, *steps, flat):
    """The rows of `steps` as the LogprobsProcessor stores them."""
    processor = LogprobsProcessor(
        tokenizer=None,
        logprobs=create_sample_logprobs(flat),
        prompt_logprobs=None,
        cumulative_logprob=0.0,
        num_logprobs=k,
        num_prompt_logprobs=None,
    )
    for step in steps:
        processor._update_sample_logprobs(LogprobsLists(*step))
    return processor.logprobs


def _final(outputs, finish_reason="length"):
    return RequestOutput(
        request_id="r",
        prompt=None,
        prompt_token_ids=[1, 2, 3],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(i, "", tokens, None, logprobs, finish_reason=finish_reason)
            for i, (tokens, logprobs) in enumerate(outputs)
        ],
        finished=finish_reason is not None,
    )


def _body(serving, k, outputs, finish_reason="length", sampling=None):
    """The response body as the router sends it, and whether it was
    rendered from the rows."""
    request = GenerateRequest(
        token_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=10, **(sampling or {"logprobs": k})),
        model=MODEL_NAME,
    )

    async def results():
        yield _final(outputs, finish_reason)

    response = asyncio.run(
        serving.serve_tokens_full_generator(
            request,
            results(),
            "r",
            MODEL_NAME,
            RequestResponseMetadata(request_id="r"),
        )
    )
    if isinstance(response, RenderedGenerateResponse):
        return b"".join(response.parts), True
    assert isinstance(response, GenerateResponseBase)
    return JSONResponse(content=response.model_dump()).body, False


class _OrderedObject(dict):
    """A JSON object whose equality also compares key order."""

    def __eq__(self, other):
        if not isinstance(other, dict):
            return NotImplemented
        return list(self.items()) == list(other.items())


def _parsed(body):
    """`body` parsed with key order kept: float notation may differ between
    the paths, values and structure may not."""
    return json.loads(body, object_pairs_hook=_OrderedObject)


def _outcome(serving, k, choices, finish_reason="length"):
    """Parsed bodies of the list and the flat storage of `choices`, or the
    error each raises."""
    results = []
    for flat in (False, True):
        outputs = [(tokens, _stored(k, *steps, flat=flat)) for tokens, steps in choices]
        try:
            results.append(_parsed(_body(serving, k, outputs, finish_reason)[0]))
        except ValueError as e:
            results.append(f"{type(e).__name__}: {e}")
    return results


@pytest.mark.parametrize("k", [0, 1, 3, 8])
@pytest.mark.parametrize("n", [1, 37, 1500])  # 1500: across render blocks
def test_rendered_json_equals_the_per_entry_path(monkeypatch, k, n):
    monkeypatch.setattr(logprobs_render, "RENDER_BLOCK_ENTRIES", 1000)
    serving = _build_serving_tokens(_mock_engine())
    rows = _rows(n, k + 1, seed=k * 7 + n)
    token_ids = rows[0][:, 0].tolist()
    legacy, _ = _body(serving, k, [(token_ids, _stored(k, rows, flat=False))])
    fast, rendered = _body(serving, k, [(token_ids, _stored(k, rows, flat=True))])
    assert rendered and _parsed(fast) == _parsed(legacy)


def _cases():
    """(name, k, choices as (token_ids, steps)) of special and irregular rows."""
    cases = []
    for k in (0, 1, 3):
        for label, value, slot in [
            ("nan sampled", np.nan, 0),
            ("nan top", np.nan, -1),
            ("+inf sampled", np.inf, 0),
            ("-0.0", -0.0, 0),
            ("1e-5", -1e-5, 0),
            ("denormal", -1e-45, -1),
            ("-9999.5", -9999.5, 0),
        ]:
            rows = _rows(5, k + 1, seed=k)
            rows[1][2, slot] = value
            cases.append((f"k={k} {label}", k, [(rows[0][:, 0].tolist(), [rows])]))
        wide = _rows(20, k + 5, seed=10 + k)  # truncated to k + 1 slots
        wide[0][3, 0] = wide[0][3, k + 3]  # sampled id only beyond k
        cases.append((f"k={k} wider", k, [(wide[0][:, 0].tolist(), [wide])]))
        a, b = _rows(7, k + 1, seed=20 + k), _rows(9, k + 1, seed=30 + k)
        both = np.concatenate([a[0], b[0]])[:, 0].tolist()
        cases.append((f"k={k} n=2", k, [(both, [a, b]), (a[0][:, 0].tolist(), [a])]))
        mismatch = _rows(4, k + 1, seed=40 + k)
        tokens = mismatch[0][:, 0].tolist()
        tokens[1] = 49_999 if tokens[1] != 49_999 else 49_998
        cases.append((f"k={k} sampled id not in slot 0", k, [(tokens, [mismatch])]))
        extra = _rows(4, k + 1, seed=50 + k)
        cases.append((f"k={k} more rows", k, [(extra[0][:3, 0].tolist(), [extra])]))
        big = _rows(5, k + 1, seed=60 + k, vocab=300_000)
        big[0][:, 0] = [262_143, 262_144, 299_999, 0, 5]  # beyond the lead table
        cases.append((f"k={k} large ids", k, [(big[0][:, 0].tolist(), [big])]))
        narrow = [_rows(3, k + 1, seed=65 + k), _rows(2, max(k, 1), seed=66 + k)]
        cases.append(
            (
                f"k={k} irregular width",
                k,
                [([i for r in narrow for i in r[0][:, 0].tolist()], narrow)],
            )
        )
    dup = _rows(4, 4, seed=70)
    dup[0][1, 2] = dup[0][1, 1]  # repeated top-k id
    cases.append(("repeated top-k", 3, [(dup[0][:, 0].tolist(), [dup])]))
    zero = _rows(4, 4, seed=75)
    zero[2][:] = 0  # rank 0 is sent as null
    cases.append(("rank 0", 3, [(zero[0][:, 0].tolist(), [zero])]))
    return cases


@pytest.mark.parametrize("name,k,choices", _cases(), ids=[c[0] for c in _cases()])
def test_special_and_irregular_rows_match_the_per_entry_path(name, k, choices):
    """The same JSON, or the same error, as the list storage."""
    serving = _build_serving_tokens(_mock_engine())
    legacy, fast = _outcome(serving, k, choices)
    assert fast == legacy


@pytest.mark.parametrize(
    "k,row,expected_top",
    [
        # Sampled id 7 (engine rank 4) also at slot 1: its entry takes
        # slot 1's value and rank, and slot 1 is not listed again.
        (3, [7, 7, 8, 9], [(7, -1.0, 1), (8, -2.0, 2), (9, -3.0, 3)]),
        # Also at slot k (the last slot).
        (3, [7, 8, 9, 7], [(7, -3.0, 3), (8, -1.0, 1), (9, -2.0, 2)]),
        # Outside the top-k: listed first with the engine rank, then all k.
        (
            3,
            [7, 8, 9, 10],
            [(7, -0.5, 4), (8, -1.0, 1), (9, -2.0, 2), (10, -3.0, 3)],
        ),
        (1, [7, 8], [(7, -0.5, 4), (8, -1.0, 1)]),
        (1, [7, 7], [(7, -1.0, 1)]),
        # k=0: the sampled entry only.
        (0, [7], [(7, -0.5, 4)]),
    ],
)
def test_sampled_entry_and_top_logprobs_follow_dict_semantics(k, row, expected_top):
    """The per-entry path builds a dict from the row: the sampled entry is
    the dict's first key with its last occurrence's value and rank, and
    top_logprobs are all its items. Both paths agree, including rank, on these
    hand-checked rows."""
    serving = _build_serving_tokens(_mock_engine())
    ids = np.array([row], dtype=np.int32)
    lps = np.array([[-0.5, -1.0, -2.0, -3.0][: len(row)]], dtype=np.float32)
    ranks = np.array([4])
    legacy, fast = _outcome(serving, k, [([row[0]], [(ids, lps, ranks)])])
    assert fast == legacy
    entry = fast["choices"][0]["logprobs"]["content"][0]
    sampled = expected_top[0]
    assert (entry["token_id"], entry["logprob"], entry["rank"]) == sampled
    assert [
        (e["token_id"], e["logprob"], e["rank"]) for e in entry["top_logprobs"]
    ] == expected_top


def test_aborted_choice_without_tokens():
    serving = _build_serving_tokens(_mock_engine())
    legacy, fast = _outcome(serving, 3, [([], [])], finish_reason="abort")
    assert fast == legacy


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream,output_mode,logprobs,prompt_logprobs,expected",
    [
        (False, "tokens", 3, None, True),
        (False, "tokens", 0, None, True),
        (False, "tokens", 3, 2, False),
        (True, "tokens", 3, None, False),
        (False, "text", 3, None, False),
        (False, "tokens", -1, None, False),
        (False, "tokens", None, None, False),
    ],
)
async def test_flat_storage_selection(
    stream, output_mode, logprobs, prompt_logprobs, expected
):
    """Only non-streaming tokens-mode requests with top-k sample logprobs and
    no prompt logprobs, which the response returns as lists."""
    engine = _mock_engine()
    seen = []

    async def generate(engine_input, params, *args, **kwargs):
        seen.append((params._flat_logprobs, not params._detokenize_logprobs))
        yield _make_request_output(
            "r",
            [10],
            finish_reason="stop",
            finished=True,
            logprobs=None if logprobs is None else [{10: Logprob(-0.5)}],
            text="x",
        )

    engine.generate = MagicMock(side_effect=generate)
    serving = _build_serving_tokens(engine)
    request = GenerateRequest(
        token_ids=[1, 2, 3],
        sampling_params=SamplingParams(
            max_tokens=1, logprobs=logprobs, prompt_logprobs=prompt_logprobs
        ),
        model=MODEL_NAME,
        stream=stream,
        output_mode=output_mode,
    )
    out = await serving.serve_tokens(request)
    if stream:
        assert isinstance(out, AsyncGenerator)
        [chunk async for chunk in out]
    assert seen == [(expected, expected)]


def test_clients_cannot_set_private_logprobs_flags():
    """Private flags and the in-process-only `flat_logprobs` alias are ignored,
    so the latter neither rejects text mode nor selects arrays."""
    request = GenerateRequest.model_validate(
        {
            "token_ids": [1],
            "output_mode": "text",
            "sampling_params": {
                "_detokenize_logprobs": False,
                "_flat_logprobs": True,
                "flat_logprobs": True,
            },
        }
    )
    assert request.sampling_params._detokenize_logprobs is True
    assert request.sampling_params._flat_logprobs is False
    assert request.sampling_params.logprobs_format == "objects"


def _full_request(n=40):
    return GenerateRequest(
        token_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=n, logprobs=3),
        model=MODEL_NAME,
    )


async def _serve_full(serving, rows):
    """serve_tokens_full_generator for one choice of `rows` (k=3)."""

    async def results():
        yield _final([(rows[0][:, 0].tolist(), _stored(3, rows, flat=True))])

    return await serving.serve_tokens_full_generator(
        _full_request(len(rows[2])), results(), "r", MODEL_NAME, MagicMock()
    )


@pytest.mark.asyncio
async def test_large_render_yields_to_the_event_loop(monkeypatch):
    """40 rows x 4 slots in blocks of 4 rows: other tasks run between the 10
    blocks, and the bytes match a single-block render."""
    serving = _build_serving_tokens(_mock_engine())
    rows = _rows(40, 4)
    whole = await _serve_full(serving, rows)
    monkeypatch.setattr(logprobs_render, "RENDER_BLOCK_ENTRIES", 16)

    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    ticker = asyncio.create_task(tick())
    await asyncio.sleep(0)
    before = ticks
    blocked = await _serve_full(serving, rows)
    ticker.cancel()
    assert ticks - before >= 9
    assert b"".join(blocked.parts) == b"".join(whole.parts)


@pytest.mark.asyncio
async def test_large_renders_run_one_at_a_time(monkeypatch):
    """Multi-block renders on one server do not interleave (interleaving only
    holds more partial output at once); a single-block render does not wait."""
    serving = _build_serving_tokens(_mock_engine())
    monkeypatch.setattr(logprobs_render, "RENDER_BLOCK_ENTRIES", 16)
    render = logprobs_render._render_tokens_logprobs
    events = []

    async def traced(sampled_token_ids, engine_rows):
        events.append(("start", len(sampled_token_ids)))
        parts = await render(sampled_token_ids, engine_rows)
        events.append(("end", len(sampled_token_ids)))
        return parts

    monkeypatch.setattr(logprobs_render, "_render_tokens_logprobs", traced)
    await asyncio.gather(
        _serve_full(serving, _rows(40, 4)),
        _serve_full(serving, _rows(41, 4)),
        _serve_full(serving, _rows(3, 4)),
    )
    assert events == [
        ("start", 40),
        ("start", 3),
        ("end", 3),
        ("end", 40),
        ("start", 41),
        ("end", 41),
    ]


def _arrays_block(ids, lps):
    """The exact `logprobs` JSON of engine rows for `logprobs_format="arrays"`."""
    return (
        f'"logprobs":{{"content":null,"arrays":{{"sampled":"{numpy2base64(lps[:, 0])}",'
        f'"token_ids":"{numpy2base64(ids[:, 1:])}",'
        f'"logprobs":"{numpy2base64(lps[:, 1:])}"}}}}'
    )


def _arrays_processor(sampling):
    return make_logprobs_processor(SamplingParams(max_tokens=10, **sampling))


def _decoded(arrays):
    return {key: np.load(io.BytesIO(base64.b64decode(v))) for key, v in arrays.items()}


@pytest.mark.parametrize(
    "k,by_ids,num_tokens",
    [(2, False, 5), (2, True, 5), (0, False, 5), (-1, False, 5), (2, False, 0)],
)
def test_arrays_logprobs_body(k, by_ids, num_tokens):
    """Per choice, `{"content":null,"arrays":...}` with the base64 `.npy` of
    the raw sampled column and the k alternatives (top-k, or
    `logprob_token_ids` in request order); NaN, -inf and duplicates kept."""
    serving = _build_serving_tokens(_mock_engine())
    requested = [903, 901]
    sampling = {"logprob_token_ids": requested} if by_ids else {"logprobs": k}
    sampling["logprobs_format"] = "arrays"
    width = 6 if k == -1 else k + 1
    outputs, rows = [], []
    for n in (num_tokens, 3):  # n=2 choices
        ids, lps, ranks = (a[:n] for a in _rows(max(n, 1), width, seed=n))
        if by_ids:
            ids[:, 1:] = requested
        if n:
            lps[n // 2, -1] = np.nan
        # The input processor resolves -1 to the vocab size.
        processor = _arrays_processor({**sampling, "logprobs": width - 1})
        update_sample_logprobs(processor, ids, lps, ranks)
        outputs.append((ids[:, 0].tolist(), processor.output_logprobs()))
        rows.append((ids, lps))

    body, rendered = _body(serving, k, outputs, sampling=sampling)

    assert not rendered
    for choice, (ids, lps) in zip(json.loads(body)["choices"], rows, strict=True):
        decoded = _decoded(choice["logprobs"]["arrays"])
        np.testing.assert_array_equal(decoded["sampled"], lps[:, 0])
        np.testing.assert_array_equal(decoded["token_ids"], ids[:, 1:])
        np.testing.assert_array_equal(decoded["logprobs"], lps[:, 1:])


def test_arrays_logprobs_match_rust_goldens():
    """The same bytes as the Rust frontend's goldens."""
    ids = np.array([[7, 3, 9]], np.int32)
    lps = np.array([[-0.5, -1.0, -2.0]], np.float32)
    processor = _arrays_processor({"logprobs": 2, "logprobs_format": "arrays"})
    update_sample_logprobs(processor, ids, lps, np.array([1]))
    body, _ = _body(
        _build_serving_tokens(_mock_engine()),
        2,
        [([7], processor.output_logprobs())],
        sampling={"logprobs": 2, "logprobs_format": "arrays"},
    )
    arrays = {
        "sampled": (
            "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwg"
            "J3NoYXBlJzogKDEsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAg"
            "ICAgICAgICAgICAgICAgICAgICAgICAgIAoAAAC/"
        ),
        "token_ids": (
            "k05VTVBZAQB2AHsnZGVzY3InOiAnPGk0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwg"
            "J3NoYXBlJzogKDEsIDIpLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAg"
            "ICAgICAgICAgICAgICAgICAgICAgICAgIAoDAAAACQAAAA=="
        ),
        "logprobs": (
            "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwg"
            "J3NoYXBlJzogKDEsIDIpLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAg"
            "ICAgICAgICAgICAgICAgICAgICAgICAgIAoAAIC/AAAAwA=="
        ),
    }
    packed = json.dumps(arrays, separators=(",", ":"))
    expected = f'"logprobs":{{"content":null,"arrays":{packed}}}'
    assert expected in body.decode()


def test_arrays_logprobs_rows_narrower_than_k_fail(caplog_vllm):
    """Engine rows narrower than `k + 1` give no arrays, with one error logged
    per request, and fail the request (500)."""
    sampling = {"logprobs": 3, "logprobs_format": "arrays"}
    processor = _arrays_processor(sampling)
    ids, lps, ranks = _rows(4, 3)
    update_sample_logprobs(processor, ids, lps, ranks)
    assert [processor.output_logprobs(), processor.output_logprobs()] == [None] * 2
    assert caplog_vllm.text.count("logprob rows do not fit") == 1
    with pytest.raises(GenerationError):
        _body(
            _build_serving_tokens(_mock_engine()),
            3,
            [(ids[:, 0].tolist(), None)],
            sampling=sampling,
        )


@pytest.mark.asyncio
async def test_arrays_logprobs_stream():
    """Each chunk carries just its new positions, so the chunks concatenate
    to the whole; a terminal chunk without tokens carries empty arrays."""
    sampling = {"logprobs": 2, "logprobs_format": "arrays"}
    processor = _arrays_processor(sampling)
    steps = [_rows(2, 3, seed=1), _rows(1, 3, seed=2)]
    engine = _mock_engine()

    async def generate(*args, **kwargs):
        for ids, lps, ranks in steps:
            update_sample_logprobs(processor, ids, lps, ranks)
            delta = processor.output_logprobs(len(ids))
            yield _final([(ids[:, 0].tolist(), delta)], finish_reason=None)
        yield _final([([], processor.output_logprobs(0))], finish_reason="abort")

    engine.generate = MagicMock(side_effect=generate)
    request = GenerateRequest(
        token_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=10, **sampling),
        model=MODEL_NAME,
        stream=True,
    )
    response = await _build_serving_tokens(engine).serve_tokens(request)
    chunks = [chunk async for chunk in _stream(response)]

    empty = (np.empty((0, 3), np.int32), np.empty((0, 3), np.float32))
    expected = [(ids, lps) for ids, lps, _ in steps] + [empty]
    for chunk, rows in zip(chunks, expected, strict=False):
        assert _arrays_block(*rows) in chunk
    decoded = [
        _decoded(json.loads(chunk[6:])["choices"][0]["logprobs"]["arrays"])
        for chunk in chunks[:3]
    ]
    assert decoded[-1]["sampled"].shape == (0,)
    assert decoded[-1]["token_ids"].shape == (0, 2)
    ids = np.concatenate([step[0] for step in steps])
    lps = np.concatenate([step[1] for step in steps])
    for key, value in [
        ("sampled", lps[:, 0]),
        ("token_ids", ids[:, 1:]),
        ("logprobs", lps[:, 1:]),
    ]:
        np.testing.assert_array_equal(np.concatenate([d[key] for d in decoded]), value)


@pytest.mark.parametrize(
    "fields,sampling,message",
    [
        # Checked in this order: the first of several problems is reported.
        ({"output_mode": "text"}, {}, "requires output_mode='tokens'"),
        (
            {},
            {"prompt_logprobs": 1},
            "requires sampling_params.logprobs or logprob_token_ids",
        ),
        ({}, {"logprobs": 2, "prompt_logprobs": 1}, "is not supported with "),
    ],
)
def test_arrays_logprobs_invalid_requests(fields, sampling, message):
    body = {
        "token_ids": [1],
        "sampling_params": {"max_tokens": 1, "logprobs_format": "arrays", **sampling},
        **fields,
    }
    with pytest.raises(ValidationError, match=re.escape(message)):
        GenerateRequest.model_validate(body)
