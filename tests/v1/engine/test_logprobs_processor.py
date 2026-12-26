# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for LogprobsProcessor.

These tests exercise the truncation invariant that the MRV2 sampler relies
on: when the sampler returns a row wider than a request's own
`num_logprobs + 1` (because another request in the batch needed a wider
row), the trailing positions are populated with sentinel values
(`token_id=0`, `logprob=-inf`). LogprobsProcessor must read only the first
`num_logprobs + 1` entries so those sentinels never reach the user.
"""

import asyncio
import gc
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch

import vllm.v1.engine.logprobs as logprobs_module
from vllm.logprobs import (
    FlatLogprobs,
    create_prompt_logprobs,
    create_sample_logprobs,
)
from vllm.outputs import RequestOutput
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.logprobs import LogprobsProcessor
from vllm.v1.engine.output_processor import (
    OutputProcessor,
    RequestOutputCollector,
    StreamingInputOutputCollector,
)
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.outputs import LogprobsLists, LogprobsTensors


def _make_processor(
    num_logprobs: int, flat_logprobs: bool = False
) -> LogprobsProcessor:
    return LogprobsProcessor(
        tokenizer=None,
        logprobs=create_sample_logprobs(flat_logprobs=flat_logprobs),
        prompt_logprobs=None,
        cumulative_logprob=0.0,
        num_logprobs=num_logprobs,
        num_prompt_logprobs=None,
    )


def test_drops_trailing_sentinel_columns():
    """A request that asked for 3 custom token logprobs but ended up in a
    batch padded to width 5 must not surface the trailing -inf entries."""
    processor = _make_processor(num_logprobs=3)

    sampled = 42
    # Layout: [sampled, custom_1, custom_2, custom_3, SENTINEL, SENTINEL]
    # Use float32-exact values so cumulative_logprob compares cleanly.
    token_ids = np.array([[sampled, 100, 200, 300, 0, 0]], dtype=np.int32)
    logprobs = np.array([[-0.5, -1.0, -2.0, -3.0, -np.inf, -np.inf]], dtype=np.float32)
    ranks = np.array([1], dtype=np.int32)

    processor._update_sample_logprobs(LogprobsLists(token_ids, logprobs, ranks))

    assert processor.logprobs is not None
    assert len(processor.logprobs) == 1
    pos = processor.logprobs[0]
    # Exactly sampled + 3 requested tokens; trailing sentinels dropped.
    assert set(pos.keys()) == {sampled, 100, 200, 300}
    assert 0 not in pos
    assert all(np.isfinite(lp.logprob) for lp in pos.values())
    # cumulative_logprob comes from the sampled token's logprob only.
    assert processor.cumulative_logprob == -0.5


def test_accepts_exactly_sized_row():
    """When the row is exactly num_logprobs+1, no truncation needed."""
    processor = _make_processor(num_logprobs=2)

    token_ids = np.array([[7, 11, 13]], dtype=np.int32)
    logprobs = np.array([[-0.5, -1.5, -2.5]], dtype=np.float32)
    ranks = np.array([1], dtype=np.int32)

    processor._update_sample_logprobs(LogprobsLists(token_ids, logprobs, ranks))

    assert processor.logprobs is not None
    pos = processor.logprobs[0]
    assert set(pos.keys()) == {7, 11, 13}


def test_prompt_token_id_logprobs_are_popped_once():
    """DELTA outputs carry fixed-ID prompt scores exactly once."""
    processor = _make_processor(num_logprobs=1)
    assert processor.pop_prompt_token_id_logprobs() is None

    processor.update_from_output(
        EngineCoreOutput(
            request_id="req-0",
            new_token_ids=[],
            prompt_token_id_logprobs=torch.tensor(
                [[-0.5, -1.5], [-2.5, -3.5]], dtype=torch.float32
            ),
        )
    )

    scores = processor.pop_prompt_token_id_logprobs()
    assert scores is not None
    assert scores.tolist() == [[-0.5, -1.5], [-2.5, -3.5]]
    assert processor.pop_prompt_token_id_logprobs() is None


def _engine_steps(seed: int, width: int, num_steps: int) -> list[LogprobsLists]:
    """Engine steps of 1-3 rows, some repeating the sampled id in the top-k."""
    rng = np.random.default_rng(seed)
    steps = []
    for _ in range(num_steps):
        rows = int(rng.integers(1, 4))
        token_ids = rng.integers(0, 1000, (rows, width)).astype(np.int32)
        dup = (rng.random(rows) < 0.3) & (width > 1)
        token_ids[dup, -1] = token_ids[dup, 0]
        logprobs = -rng.random((rows, width)).astype(np.float32) * 10
        ranks = rng.integers(0, 50, rows).astype(np.int64)
        steps.append(LogprobsLists(token_ids, logprobs, ranks))
    return steps


@pytest.mark.parametrize("num_logprobs,width", [(0, 1), (3, 4), (3, 6), (-1, 5)])
def test_flat_rows_match_list_logprobs(num_logprobs, width):
    """FlatLogprobs keeps the engine rows but reads like the list path:
    same positions (first-occurrence keys, last-occurrence values, ranks),
    same cumulative logprob."""
    expected = _make_processor(num_logprobs)
    actual = _make_processor(num_logprobs, flat_logprobs=True)
    steps = _engine_steps(0, width, 40)
    for step in steps:
        expected._update_sample_logprobs(step)
        actual._update_sample_logprobs(step)

    assert isinstance(actual.logprobs, FlatLogprobs)
    assert list(actual.logprobs) == expected.logprobs
    assert [actual.logprobs[i] for i in range(len(expected.logprobs))] == (
        expected.logprobs
    )
    assert list(actual.logprobs[-3:]) == expected.logprobs[-3:]
    assert actual.cumulative_logprob == expected.cumulative_logprob

    rows = actual.logprobs.rows()
    assert rows is not None
    token_ids, logprobs, ranks = rows
    slots = width if num_logprobs == -1 else num_logprobs + 1
    assert token_ids.dtype == np.dtype("<i4") and logprobs.dtype == np.dtype("<f4")
    assert token_ids.flags.c_contiguous and logprobs.flags.c_contiguous
    np.testing.assert_array_equal(
        token_ids, np.concatenate([s.logprob_token_ids[:, :slots] for s in steps])
    )
    np.testing.assert_array_equal(
        logprobs, np.concatenate([s.logprobs[:, :slots] for s in steps])
    )
    np.testing.assert_array_equal(
        ranks, np.concatenate([s.sampled_token_ranks for s in steps])
    )


def test_flat_irregular_rows_have_no_engine_rows():
    """A row narrower than the stored ones (a co-batched request replaced the
    batch's logprob tensors) still reads like the list path, but rows() is
    None."""
    expected = _make_processor(3)
    actual = _make_processor(3, flat_logprobs=True)
    steps = _engine_steps(1, 4, 3) + _engine_steps(2, 2, 2) + _engine_steps(3, 4, 2)
    for step in steps:
        expected._update_sample_logprobs(step)
        actual._update_sample_logprobs(step)

    assert isinstance(actual.logprobs, FlatLogprobs)
    assert list(actual.logprobs) == expected.logprobs
    assert actual.logprobs.rows() is None


def test_sample_logprobs_skip_detokenize():
    """_detokenize_logprobs=False keeps no decoded tokens, even with a
    tokenizer (which would fail here if used)."""
    params = SamplingParams(logprobs=2, flat_logprobs=True)
    params._detokenize_logprobs = False
    processor = LogprobsProcessor.from_new_request(
        tokenizer=object(), request=SimpleNamespace(sampling_params=params)
    )
    for step in _engine_steps(4, 3, 3):
        processor._update_sample_logprobs(step)
    assert isinstance(processor.logprobs, FlatLogprobs)
    assert set(processor.logprobs.decoded_tokens) == {None}


@pytest.mark.parametrize("flat_logprobs", [False, True])
def test_prompt_logprob_start_pads_unscored_positions(flat_logprobs):
    """Positions up to prompt_logprob_start are None, so the rows the worker
    returns from the start onward stay aligned with prompt positions."""
    params = SamplingParams(
        prompt_logprobs=0, prompt_logprob_start=2, flat_logprobs=flat_logprobs
    )
    processor = LogprobsProcessor.from_new_request(
        None, SimpleNamespace(sampling_params=params)
    )
    processor._update_prompt_logprobs(
        LogprobsTensors(
            logprob_token_ids=torch.tensor([[7], [8]]),
            logprobs=torch.tensor([[-0.5], [-1.5]]),
            selected_token_ranks=torch.tensor([1, 1]),
        )
    )

    prompt_logprobs = processor.pop_prompt_logprobs()
    assert prompt_logprobs is not None
    assert len(prompt_logprobs) == 5
    assert not any(prompt_logprobs[i] for i in range(3))
    assert prompt_logprobs[3] is not None
    assert prompt_logprobs[4] is not None
    assert prompt_logprobs[3][7].logprob == -0.5
    assert prompt_logprobs[4][8].logprob == -1.5


class _ByteFallbackTokenizer:
    """Ids 11 then 12 are the two bytes of "é", each alone U+FFFD; any other
    id is one letter."""

    def decode(self, ids):
        text, i = [], 0
        while i < len(ids):
            if ids[i : i + 2] == [11, 12]:
                text.append("é")
                i += 2
            else:
                text.append("\ufffd" if ids[i] in (11, 12) else chr(97 + ids[i] % 26))
                i += 1
        return "".join(text)


@pytest.mark.parametrize("prompt", [False, True])
@pytest.mark.parametrize("flat_logprobs", [False, True])
@pytest.mark.parametrize("splits", [(6,), (1, 1, 1, 1, 1, 1), (2, 4), (3, 3)])
def test_byte_fallback_context_spans_rows_and_batches(prompt, flat_logprobs, splits):
    """A byte-fallback token is corrected from the tokens before it, whether
    they came in the same batch of rows or an earlier one; the top-k
    candidates use the same context."""
    sampled = [10, 11, 13, 11, 12, 13]
    token_ids = np.array([[t, 20, 12] for t in sampled], dtype=np.int32)
    logprobs = -np.arange(18, dtype=np.float32).reshape(6, 3)
    ranks = np.arange(1, 7)
    processor = LogprobsProcessor(
        tokenizer=_ByteFallbackTokenizer(),
        logprobs=None if prompt else create_sample_logprobs(flat_logprobs),
        prompt_logprobs=create_prompt_logprobs(flat_logprobs) if prompt else None,
        cumulative_logprob=None if prompt else 0.0,
        num_logprobs=None if prompt else 2,
        num_prompt_logprobs=2 if prompt else None,
    )
    start = 0
    for size in splits:
        rows = slice(start, start + size)
        if prompt:
            processor._update_prompt_logprobs(
                LogprobsTensors(
                    torch.from_numpy(token_ids[rows]),
                    torch.from_numpy(logprobs[rows]),
                    torch.from_numpy(ranks[rows]),
                )
            )
        else:
            processor._update_sample_logprobs(
                LogprobsLists(token_ids[rows], logprobs[rows], ranks[rows])
            )
        start += size

    if prompt:
        assert processor.prompt_logprobs is not None
        stored = processor.prompt_logprobs[1:]
    else:
        assert processor.logprobs is not None
        stored = processor.logprobs
    decoded = [
        [lp.decoded_token for lp in position.values()]
        for position in stored
        if position is not None
    ]
    # 12 completes "é" only right after a sampled 11 (a row's own sampled
    # token is not its context); row 4 samples 12, also a candidate.
    assert decoded == [
        ["k", "u", ""],
        ["", "u", ""],
        ["n", "u", "é"],
        ["", "u", ""],
        ["é", "u"],
        ["n", "u", ""],
    ]


class _CountingByteFallbackTokenizer(_ByteFallbackTokenizer):
    is_fast = False

    def __init__(self) -> None:
        self.decode_calls = 0

    def __len__(self) -> int:
        return 100

    def get_added_vocab(self) -> dict[str, int]:
        return {}

    def convert_ids_to_tokens(self, ids: list[int], skip_special_tokens: bool = False):
        return [super(_CountingByteFallbackTokenizer, self).decode([i]) for i in ids]

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return "".join(tokens)

    def decode(self, ids):
        self.decode_calls += 1
        return super().decode(ids)


def _prompt_tensors(
    rows: int, width: int = 5, *, seed: int = 0, byte_fallback: bool = True
) -> tuple[list[int], LogprobsTensors]:
    rng = np.random.default_rng(seed)
    vocab = [1, 2, 3, 4, 5, 10, 13, 14, 15, 20] if byte_fallback else list(range(1, 9))
    tids = rng.choice(np.array(vocab, dtype=np.int32), size=(rows, width))
    if byte_fallback:
        for b in (2, 5, 9):
            if b + 1 < rows:
                tids[b, 0], tids[b + 1, 0] = 11, 12
                if width > 2:
                    tids[b + 1, 2] = 12
    lps = -rng.random((rows, width)).astype(np.float32) * 5
    ranks = rng.integers(1, 50, size=rows, dtype=np.int64)
    return [1] + tids[:, 0].tolist(), LogprobsTensors(
        torch.from_numpy(tids), torch.from_numpy(lps), torch.from_numpy(ranks)
    )


def _core_out(
    rid: str,
    tok: int | list[int],
    tensors: LogprobsTensors | None = None,
    finish: FinishReason | None = None,
    scores: torch.Tensor | None = None,
) -> EngineCoreOutput:
    return EngineCoreOutput(
        request_id=rid,
        new_token_ids=[tok] if isinstance(tok, int) else tok,
        new_prompt_logprobs_tensors=tensors,
        prompt_token_id_logprobs=scores,
        finish_reason=finish,
    )


def _core_req(
    rid: str, prompt_ids: list[int], sp: SamplingParams, *, resumable: bool = False
) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id=rid,
        external_req_id=rid,
        prompt_token_ids=list(prompt_ids),
        mm_features=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        sampling_params=sp,
        pooling_params=None,
        resumable=resumable,
    )


def _patch_thresholds(
    monkeypatch: pytest.MonkeyPatch, min_elems: int = 20, chunk_elems: int = 10
) -> None:
    monkeypatch.setattr(
        logprobs_module, "DEFER_PROMPT_LOGPROBS_MIN_ELEMENTS", min_elems
    )
    monkeypatch.setattr(logprobs_module, "PROMPT_LOGPROBS_CHUNK_ELEMENTS", chunk_elems)


def _make_prompt_lp(
    tok: _ByteFallbackTokenizer | None, num_prompt_logprobs: int = 4, flat: bool = False
) -> LogprobsProcessor:
    return LogprobsProcessor(
        tok, None, create_prompt_logprobs(flat), None, None, num_prompt_logprobs
    )


def _make_single(rid: str, prompt_ids: list[int], sp: SamplingParams):
    tok = _CountingByteFallbackTokenizer()
    proc = OutputProcessor(tok, collect_stats=False)
    q = RequestOutputCollector(sp.output_kind, rid)
    proc.add_request(_core_req(rid, prompt_ids, sp), None, queue=q)
    return tok, proc, q


def _make_parent(prompt_ids: list[int], sp: SamplingParams):
    tok = _CountingByteFallbackTokenizer()
    proc = OutputProcessor(tok, collect_stats=False)
    q = RequestOutputCollector(sp.output_kind, "parent-0")
    parent = ParentRequest(_core_req("parent-0", prompt_ids, sp))
    cids: list[str] = []
    for idx in range(sp.n):
        cid, csp = parent.get_child_info(idx)
        cids.append(cid)
        proc.add_request(_core_req(cid, prompt_ids, csp), None, parent, idx, q)
    return tok, proc, q, parent, cids


@pytest.mark.parametrize("flat_logprobs", [False, True])
@pytest.mark.parametrize("with_byte_fallback", [False, True])
def test_decode_rows_deduplicates_token_ids(
    monkeypatch: pytest.MonkeyPatch, flat_logprobs: bool, with_byte_fallback: bool
):
    """Large batches deduplicate repeated token IDs with identical results."""
    monkeypatch.setattr(logprobs_module, "DEDUP_TOKEN_IDS_MIN_ELEMENTS", 16)
    _, tensors = _prompt_tensors(20, 5, seed=7, byte_fallback=with_byte_fallback)
    tids, lps, ranks, *_ = tensors
    ref_tok, tok = _CountingByteFallbackTokenizer(), _CountingByteFallbackTokenizer()
    ref_p = _make_prompt_lp(ref_tok, flat=flat_logprobs)
    proc = _make_prompt_lp(tok, flat=flat_logprobs)
    for r in range(tids.shape[0]):
        ref_p._update_prompt_logprobs(
            LogprobsTensors(tids[r : r + 1], lps[r : r + 1], ranks[r : r + 1])
        )
    proc._update_prompt_logprobs(tensors)
    assert proc.prompt_logprobs == ref_p.prompt_logprobs
    num_unique = len(torch.unique(tids))
    assert tok.decode_calls == ref_tok.decode_calls - (tids.numel() - num_unique)
    if not with_byte_fallback:
        assert tok.decode_calls == num_unique


def test_decode_rows_replacement_in_chunk0_still_skips_clean_chunk1():
    """A U+FFFD token cached in chunk 0 must not disable scan skip on chunk 1."""

    class _NoEndswith(str):
        def endswith(self, *args, **kwargs):
            raise AssertionError("U+FFFD scan should be skipped for clean chunk")

    proc = _make_prompt_lp(_ByteFallbackTokenizer(), num_prompt_logprobs=2)
    assert proc.prompt_logprobs is not None
    cache: dict[int, str] = {}
    rep_ids: set[int] = set()
    c0 = np.array([[11, 1, 2], [12, 1, 2]], dtype=np.int32)
    assert proc._decode_rows(c0, proc.prompt_logprobs, cache, rep_ids) == [
        "",
        "b",
        "c",
        "é",
        "b",
        "c",
    ]
    assert rep_ids == {11, 12}
    cache[1], cache[2] = _NoEndswith(cache[1]), _NoEndswith(cache[2])
    c1 = np.array([[1, 2, 1], [2, 1, 2]], dtype=np.int32)
    assert proc._decode_rows(c1, proc.prompt_logprobs, cache, rep_ids) == [
        "b",
        "c",
        "b",
        "c",
        "b",
        "c",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output_kind",
    [
        RequestOutputKind.FINAL_ONLY,
        RequestOutputKind.DELTA,
        RequestOutputKind.CUMULATIVE,
    ],
)
@pytest.mark.parametrize("flat_logprobs", [False, True])
@pytest.mark.parametrize("prompt_logprob_start", [0, 2])
async def test_deferred_prompt_logprobs_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
    output_kind: RequestOutputKind,
    flat_logprobs: bool,
    prompt_logprob_start: int,
):
    """Deferred prompt_logprobs stays off OutputProcessor, materializes via
    RequestOutputCollector.get(), and matches eager mode identically."""
    _patch_thresholds(monkeypatch)
    prompt_ids, plp_tensors = _prompt_tensors(12, seed=11)
    prompt_ids = [1] * prompt_logprob_start + prompt_ids
    sp = SamplingParams(
        max_tokens=2,
        prompt_logprobs=4,
        prompt_logprob_start=prompt_logprob_start,
        flat_logprobs=flat_logprobs,
        output_kind=output_kind,
    )
    steps = [
        _core_out("r0", 5, plp_tensors),
        _core_out("r0", 6, finish=FinishReason.LENGTH),
    ]
    eager_proc = OutputProcessor(_CountingByteFallbackTokenizer(), collect_stats=False)
    eager_proc.add_request(_core_req("r0", prompt_ids, sp), None)
    eager_outs = [
        o
        for s in steps
        for o in eager_proc.process_outputs([s]).request_outputs
        if isinstance(o, RequestOutput)
    ]

    tok, proc, q = _make_single("r0", prompt_ids, sp)
    proc.process_outputs([steps[0]])
    assert tok.decode_calls == 0
    async_outs: list[RequestOutput] = []
    if output_kind != RequestOutputKind.FINAL_ONLY:
        # get_nowait() returns None while async materialization is pending.
        assert q.get_nowait() is None
        out0 = await q.get()
        assert isinstance(out0, RequestOutput)
        async_outs.append(out0)
    proc.process_outputs([steps[1]])
    if output_kind == RequestOutputKind.FINAL_ONLY:
        assert q.get_nowait() is None
    out1 = await q.get()
    assert isinstance(out1, RequestOutput)
    async_outs.append(out1)

    assert [(o.prompt_logprobs, o.finished) for o in async_outs] == [
        (o.prompt_logprobs, o.finished) for o in eager_outs
    ]
    if not flat_logprobs:
        # Deferred Logprob/dict objects are GC-untracked; outer list stays tracked.
        plp = async_outs[0].prompt_logprobs
        assert isinstance(plp, list) and gc.is_tracked(plp)
        first_pos = next(p for p in plp if p is not None)
        assert not gc.is_tracked(first_pos)
        assert not gc.is_tracked(next(iter(first_pos.values())))


@pytest.mark.asyncio
async def test_deferred_prompt_logprobs_yields_and_cancels_in_async_llm(
    monkeypatch: pytest.MonkeyPatch,
):
    """AsyncLLM.generate() and direct collector.get() yield across chunks,
    and cancelling mid-materialization stops early and aborts."""
    _patch_thresholds(monkeypatch)
    num_rows = 16  # 80 elements -> 8 chunks of 2 rows
    prompt_ids, tensors = _prompt_tensors(num_rows, seed=61)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=4)
    ref_lp = _make_prompt_lp(_CountingByteFallbackTokenizer())
    ref_lp._update_prompt_logprobs(tensors)

    def make_engine(rid: str):
        _, proc, q = _make_single(rid, prompt_ids, sp)
        lp = proc.request_states[rid].logprobs_processor
        assert lp is not None and lp.prompt_logprobs is not None
        proc.process_outputs([_core_out(rid, 5, tensors, FinishReason.LENGTH)])
        engine = AsyncLLM.__new__(AsyncLLM)
        engine.log_requests = False
        engine.add_request = AsyncMock(return_value=q)  # type: ignore[method-assign]
        engine.abort = AsyncMock()  # type: ignore[method-assign]
        return engine, q, lp.prompt_logprobs

    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    # Direct add_request() + collector.get() works without AsyncLLM.generate().
    _, q_direct, _ = make_engine("d-0")
    assert q_direct.get_nowait() is None
    direct_out = await q_direct.get()
    assert isinstance(direct_out, RequestOutput)
    assert direct_out.prompt_logprobs == ref_lp.prompt_logprobs

    engine, _, _ = make_engine("g-0")
    ticker = asyncio.create_task(tick())
    await asyncio.sleep(0)
    before = ticks
    try:
        outs = [o async for o in engine.generate("p", sp, "g-0")]
    finally:
        ticker.cancel()
    assert ticks - before >= 6
    assert len(outs) == 1
    assert outs[0].prompt_logprobs == ref_lp.prompt_logprobs

    engine2, _, plp_ref = make_engine("c-0")
    task = asyncio.create_task(anext(engine2.generate("p", sp, "c-0")))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert 1 < len(plp_ref) < 1 + num_rows
    engine2.abort.assert_awaited_once_with("c-0", internal=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output_kind", [RequestOutputKind.FINAL_ONLY, RequestOutputKind.CUMULATIVE]
)
async def test_deferred_prompt_logprobs_parallel_sampling_shared(
    monkeypatch: pytest.MonkeyPatch, output_kind: RequestOutputKind
):
    """Non-DELTA n=2 shares one prompt_logprobs processor across siblings:
    preserves multi-chunk updates and prompt_token_id_logprobs, skips sibling
    duplicates, and never re-decodes on later steps."""
    _patch_thresholds(monkeypatch)
    prompt_ids, t1 = _prompt_tensors(6, seed=21)
    _, t2 = _prompt_tensors(6, seed=22)
    scores = torch.tensor([[-0.5, -1.5]], dtype=torch.float32)
    sp = SamplingParams(n=2, max_tokens=3, prompt_logprobs=4, output_kind=output_kind)
    tok, proc, q, _, cids = _make_parent(prompt_ids, sp)

    proc.process_outputs([_core_out(cid, 5 + i, t1) for i, cid in enumerate(cids)])
    assert tok.decode_calls == 0
    if output_kind == RequestOutputKind.CUMULATIVE:
        out = await q.get()
        assert isinstance(out, RequestOutput) and len(out.prompt_logprobs or []) == 7

    proc.process_outputs(
        [
            _core_out(cids[0], 7, t2, FinishReason.LENGTH, scores),
            _core_out(cids[1], 8, t2),
        ]
    )
    calls_after_prefill = 0
    if output_kind == RequestOutputKind.CUMULATIVE:
        out = await q.get()
        assert isinstance(out, RequestOutput) and len(out.prompt_logprobs or []) == 13
        calls_after_prefill = tok.decode_calls
    proc.process_outputs([_core_out(cids[1], 9, finish=FinishReason.LENGTH)])
    final = await q.get()
    assert isinstance(final, RequestOutput)
    assert final.finished
    assert len(final.prompt_logprobs or []) == 13
    assert final.prompt_token_id_logprobs is not None
    assert final.prompt_token_id_logprobs.tolist() == scores.tolist()
    if output_kind == RequestOutputKind.CUMULATIVE:
        assert tok.decode_calls == calls_after_prefill


@pytest.mark.asyncio
@pytest.mark.parametrize("mismatched_chunks", [False, True])
async def test_parallel_sampling_owner_abort_failover(
    monkeypatch: pytest.MonkeyPatch, mismatched_chunks: bool
):
    """If the child that delivered chunk 1 aborts/errors mid-prefill, surviving
    siblings seamlessly supply remaining rows and prompt_token_id_logprobs,
    even when chunk boundaries differ."""
    _patch_thresholds(monkeypatch)
    prompt_ids, full = _prompt_tensors(12, seed=31)
    t1 = LogprobsTensors(
        full.logprob_token_ids[:5], full.logprobs[:5], full.selected_token_ranks[:5]
    )
    t2 = LogprobsTensors(
        full.logprob_token_ids[5:], full.logprobs[5:], full.selected_token_ranks[5:]
    )
    scores = torch.tensor([[-0.25, -0.75]], dtype=torch.float32)

    ref_lp = _make_prompt_lp(_CountingByteFallbackTokenizer())
    ref_lp._update_prompt_logprobs(full)

    sp = SamplingParams(
        n=2, max_tokens=2, prompt_logprobs=4, output_kind=RequestOutputKind.CUMULATIVE
    )
    _, proc, q, _, cids = _make_parent(prompt_ids, sp)

    if mismatched_chunks:
        # Child 0 sends first 5 rows and aborts before child 1 sends anything;
        # child 1 then delivers all 12 rows in one chunk -> sliced [5:].
        proc.process_outputs([_core_out(cids[0], 5, t1, FinishReason.ABORT)])
        out_a = await q.get()
        assert (
            isinstance(out_a, RequestOutput) and len(out_a.prompt_logprobs or []) == 6
        )
        proc.process_outputs([_core_out(cids[1], 6, full, FinishReason.LENGTH, scores)])
    else:
        # Both send chunk 1 (5 rows), child 0 aborts, child 1 sends chunk 2 (7 rows).
        proc.process_outputs(
            [
                _core_out(cids[0], 5, t1, FinishReason.ABORT),
                _core_out(cids[1], 6, t1),
            ]
        )
        out_a = await q.get()
        assert (
            isinstance(out_a, RequestOutput) and len(out_a.prompt_logprobs or []) == 6
        )
        proc.process_outputs([_core_out(cids[1], 7, t2, FinishReason.LENGTH, scores)])

    final = await q.get()
    assert isinstance(final, RequestOutput) and final.finished
    assert final.prompt_logprobs == ref_lp.prompt_logprobs
    assert final.prompt_token_id_logprobs is not None
    assert final.prompt_token_id_logprobs.tolist() == scores.tolist()


@pytest.mark.asyncio
async def test_parallel_sampling_packed_logprobs_and_stop_trim(
    monkeypatch: pytest.MonkeyPatch,
):
    """Parallel sampling (`n > 1`) with shared prompt_logprobs slices
    packed_logprobs per sibling and trims surplus sample logprobs on
    stop-string match (#67506)."""
    _patch_thresholds(monkeypatch)
    prompt_ids, plp_tensors = _prompt_tensors(10, seed=47)
    sp = SamplingParams(
        n=2,
        max_tokens=4,
        logprobs=2,
        prompt_logprobs=4,
        stop=["cd"],  # token 2="c", token 3="d" -> stop string after 2nd token
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    _, proc, q, _, cids = _make_parent(prompt_ids, sp)

    # Child 0 gets 3 speculative tokens [2 ("c"), 3 ("d"), 4 ("e")] where "cd"
    # triggers stop trimming (only 2 tokens kept); child 1 gets 1 token [5 ("f")].
    packed = LogprobsLists(
        logprob_token_ids=np.array(
            [
                [2, 10, 13],
                [3, 10, 13],
                [4, 10, 13],
                [5, 10, 13],
            ],
            dtype=np.int32,
        ),
        logprobs=np.array(
            [
                [-0.1, -1.0, -2.0],
                [-0.2, -1.1, -2.1],
                [-0.3, -1.2, -2.2],
                [-0.4, -1.3, -2.3],
            ],
            dtype=np.float32,
        ),
        sampled_token_ranks=np.array([1, 1, 1, 1], dtype=np.int32),
        cu_num_generated_tokens=[0, 3],
    )
    processed = proc.process_outputs(
        [
            _core_out(cids[0], [2, 3, 4], plp_tensors),
            _core_out(cids[1], [5], plp_tensors, FinishReason.LENGTH),
        ],
        packed_logprobs=packed,
    )
    assert processed.reqs_to_abort == [cids[0]]

    final = await q.get()
    assert isinstance(final, RequestOutput) and final.finished
    assert len(final.prompt_logprobs or []) == 11
    c0, c1 = final.outputs[0], final.outputs[1]
    assert c0.finish_reason == "stop" and c0.stop_reason == "cd"
    # Trimmed to kept tokens: 3rd speculative token's logprob row was dropped.
    assert c0.logprobs is not None and len(c0.logprobs) == len(c0.token_ids)
    assert c1.logprobs is not None and len(c1.logprobs) == 1
    assert 5 in c1.logprobs[0]


@pytest.mark.asyncio
async def test_deferred_prompt_logprobs_parallel_sampling_delta_and_coalescing(
    monkeypatch: pytest.MonkeyPatch,
):
    """DELTA n=2 keeps per-child prompt_logprobs across staggered prefills and
    matches eager behavior when two DELTA outputs coalesce before get()."""
    _patch_thresholds(monkeypatch)
    prompt_ids, tensors = _prompt_tensors(10, seed=25)
    sp = SamplingParams(
        n=2, max_tokens=1, prompt_logprobs=4, output_kind=RequestOutputKind.DELTA
    )
    _, proc, q, _, cids = _make_parent(prompt_ids, sp)
    proc.process_outputs([_core_out(cids[0], 5, tensors, FinishReason.LENGTH)])
    out0 = await q.get()
    proc.process_outputs([_core_out(cids[1], 6, tensors, FinishReason.LENGTH)])
    out1 = await q.get()
    assert isinstance(out0, RequestOutput) and isinstance(out1, RequestOutput)
    assert out0.prompt_logprobs == out1.prompt_logprobs
    assert len(out0.prompt_logprobs or []) == 11

    # Coalescing two DELTA outputs before get(): matches eager RequestOutput.add
    # (keeps first output's prompt_logprobs and skips redundant decode of second).
    tok_c, proc_c, q_c, _, cids_c = _make_parent(prompt_ids, sp)
    proc_c.process_outputs(
        [
            _core_out(cids_c[0], 5, tensors, FinishReason.LENGTH),
            _core_out(cids_c[1], 6, tensors, FinishReason.LENGTH),
        ]
    )
    assert tok_c.decode_calls == 0
    merged = await q_c.get()
    assert isinstance(merged, RequestOutput) and merged.finished
    assert len(merged.outputs) == 2
    assert merged.prompt_logprobs == out0.prompt_logprobs


@pytest.mark.asyncio
async def test_deferred_prompt_logprobs_abort_preserves_eager_parity(
    monkeypatch: pytest.MonkeyPatch,
):
    """Programmatic abort retains already-computed prompt_logprobs identically to
    eager mode across FINAL_ONLY, CUMULATIVE, and DELTA n=2 partial-sibling abort."""
    _patch_thresholds(monkeypatch)
    prompt_ids, tensors = _prompt_tensors(10, seed=51)
    ref_lp = _make_prompt_lp(_CountingByteFallbackTokenizer())
    ref_lp._update_prompt_logprobs(tensors)

    for kind in (RequestOutputKind.FINAL_ONLY, RequestOutputKind.CUMULATIVE):
        sp = SamplingParams(max_tokens=2, prompt_logprobs=4, output_kind=kind)
        _, proc, q = _make_single("a0", prompt_ids, sp)
        proc.process_outputs([_core_out("a0", 5, tensors)])
        proc.abort_requests(["a0"], internal=True)
        out = await q.get()
        assert isinstance(out, RequestOutput) and out.finished
        assert out.prompt_logprobs == ref_lp.prompt_logprobs

    # DELTA n=2 partial-sibling abort (P1 #2 regression): child 0 finishes and
    # drains; child 1 delivers prefill then aborts before consumer drains q.
    sp_delta = SamplingParams(
        n=2, max_tokens=2, prompt_logprobs=4, output_kind=RequestOutputKind.DELTA
    )
    _, proc_d, q_d, _, cids_d = _make_parent(prompt_ids, sp_delta)
    proc_d.process_outputs([_core_out(cids_d[0], 5, tensors, FinishReason.LENGTH)])
    first = await q_d.get()
    assert isinstance(first, RequestOutput)
    assert first.prompt_logprobs == ref_lp.prompt_logprobs

    proc_d.process_outputs([_core_out(cids_d[1], 6, tensors)])
    proc_d.abort_requests([cids_d[1]], internal=True)
    second = await q_d.get()
    assert isinstance(second, RequestOutput) and second.finished
    assert second.prompt_logprobs == ref_lp.prompt_logprobs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output_kind", [RequestOutputKind.DELTA, RequestOutputKind.CUMULATIVE]
)
async def test_deferred_prompt_logprobs_streaming_input_backlog_and_cancel(
    monkeypatch: pytest.MonkeyPatch, output_kind: RequestOutputKind
):
    """StreamingInputOutputCollector preserves turn FIFO, promotes backlog
    atomically before async materialization, and cleans up on exception."""
    _patch_thresholds(monkeypatch)
    pids1, t1 = _prompt_tensors(10, seed=41)
    pids2, t2 = _prompt_tensors(2, seed=42)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=4, output_kind=output_kind)
    tok = _CountingByteFallbackTokenizer()
    proc = OutputProcessor(tok, collect_stats=False)
    q = StreamingInputOutputCollector(output_kind, "s")
    for idx, (pids, res) in enumerate(((pids1, True), (pids2, True), ([0], False))):
        proc.add_request(
            _core_req("s", pids, sp, resumable=res), None, queue=q if idx == 0 else None
        )
    proc.process_outputs([_core_out("s", 5, t1, FinishReason.STOP)])
    assert tok.decode_calls == 0
    proc.process_outputs([_core_out("s", 6, t2, FinishReason.STOP)])
    if output_kind == RequestOutputKind.CUMULATIVE:
        assert tok.decode_calls == 0
    # get_nowait() must return None without popping/overwriting self.output!
    assert q.get_nowait() is None
    assert len(q._backlog) == 1

    out1 = await q.get()
    assert isinstance(out1, RequestOutput) and out1.prompt_logprobs is not None
    assert len(out1.prompt_logprobs) == 11
    turn1 = list(out1.prompt_logprobs)
    out2 = await q.get()
    assert isinstance(out2, RequestOutput)
    assert out2.finished and out2.prompt_logprobs is not None
    if output_kind == RequestOutputKind.DELTA:
        assert len(out2.prompt_logprobs) == 2 and out2.prompt_logprobs[0] is not None
    else:
        assert len(out2.prompt_logprobs) == 13 and out2.prompt_logprobs[:11] == turn1

    # Cancelling turn 1 mid-materialization leaves turn 2 promoted (not stranded),
    # and putting an Exception clears remaining backlog work.
    tok2 = _CountingByteFallbackTokenizer()
    proc2 = OutputProcessor(tok2, collect_stats=False)
    q2 = StreamingInputOutputCollector(RequestOutputKind.DELTA, "s2")
    for idx, (pids, res) in enumerate(((pids1, True), (pids1, True), ([0], False))):
        proc2.add_request(
            _core_req("s2", pids, sp, resumable=res),
            None,
            queue=q2 if idx == 0 else None,
        )
    proc2.process_outputs([_core_out("s2", 5, t1, FinishReason.STOP)])
    proc2.process_outputs([_core_out("s2", 6, t1, FinishReason.STOP)])
    assert len(q2._backlog) == 1
    task = asyncio.create_task(q2.get())
    await asyncio.sleep(0)
    # Turn 2 was already promoted atomically to q2.output before turn 1 yielded.
    assert q2.output is not None and len(q2._backlog) == 0
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    q2.put(RuntimeError("boom"))
    assert q2._pending_work is None and not q2._backlog and not q2._backlog_work
    with pytest.raises(RuntimeError, match="boom"):
        await q2.get()


@pytest.mark.asyncio
@pytest.mark.parametrize("flat_logprobs", [False, True])
@pytest.mark.parametrize("num_prompt_logprobs", [-1, 19])
async def test_deferred_prompt_logprobs_wide_subrow_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
    flat_logprobs: bool,
    num_prompt_logprobs: int,
):
    """When width > PROMPT_LOGPROBS_CHUNK_ELEMENTS (e.g. prompt_logprobs=-1),
    sub-row chunking yields across column slices and matches eager output
    (including key order, ranks, duplicate sampled IDs, and U+FFFD context)."""
    _patch_thresholds(monkeypatch, min_elems=16, chunk_elems=6)
    rows, width = 5, 20
    rng = np.random.default_rng(73)
    tids = rng.integers(1, 30, size=(rows, width), dtype=np.int32)
    # Byte-fallback pairs across rows, with 12 appearing in both first and later
    # column slices, plus duplicate sampled token in a later column slice.
    tids[0, 0], tids[1, 0], tids[1, 14] = 11, 12, 12
    tids[2, 0], tids[3, 0], tids[3, 15] = 11, 13, 12
    tids[4, 17] = tids[4, 0]
    lps = -rng.random((rows, width)).astype(np.float32) * 5
    ranks = np.array([1, 2, 3, 18, 17], dtype=np.int64)
    tensors = LogprobsTensors(
        torch.from_numpy(tids), torch.from_numpy(lps), torch.from_numpy(ranks)
    )
    prompt_ids = [1] + tids[:, 0].tolist()
    sp = SamplingParams(
        max_tokens=1,
        prompt_logprobs=num_prompt_logprobs,
        flat_logprobs=flat_logprobs,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )

    ref_lp = _make_prompt_lp(
        _CountingByteFallbackTokenizer(),
        num_prompt_logprobs=num_prompt_logprobs,
        flat=flat_logprobs,
    )
    ref_lp._update_prompt_logprobs(tensors)

    _, proc, q = _make_single("w0", prompt_ids, sp)
    proc.process_outputs([_core_out("w0", 5, tensors, FinishReason.LENGTH)])
    assert q.get_nowait() is None

    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    ticker = asyncio.create_task(tick())
    await asyncio.sleep(0)
    before = ticks
    try:
        out = await q.get()
    finally:
        ticker.cancel()

    assert isinstance(out, RequestOutput)
    # 5 rows * ceil(20 / 6) = 20 column slices -> >= 15 event-loop yields.
    assert ticks - before >= 15
    assert out.prompt_logprobs == ref_lp.prompt_logprobs
    if not flat_logprobs:
        assert isinstance(out.prompt_logprobs, list)
        assert isinstance(ref_lp.prompt_logprobs, list)
        for actual_pos, ref_pos in zip(out.prompt_logprobs, ref_lp.prompt_logprobs):
            if ref_pos is not None:
                assert actual_pos is not None
                assert list(actual_pos.keys()) == list(ref_pos.keys())


@pytest.mark.asyncio
async def test_deferred_prompt_logprobs_yields_cooperatively_at_default_chunk_size():
    """Cooperative chunking yields across the event loop on large
    prompt_logprobs using the default deferral and chunk thresholds."""
    rows, width = 4_096, 21  # ~86K entries -> well above 16,384 threshold
    rng = np.random.default_rng(99)
    tids = rng.integers(1, 2000, size=(rows, width), dtype=np.int32)
    lps = -rng.random((rows, width)).astype(np.float32) * 5
    ranks = np.ones(rows, dtype=np.int32)
    tensors = LogprobsTensors(
        torch.from_numpy(tids), torch.from_numpy(lps), torch.from_numpy(ranks)
    )
    sp = SamplingParams(
        max_tokens=1, prompt_logprobs=20, output_kind=RequestOutputKind.FINAL_ONLY
    )
    _, proc, q = _make_single("perf-0", [1] + tids[:, 0].tolist(), sp)
    proc.process_outputs([_core_out("perf-0", 5, tensors, FinishReason.LENGTH)])

    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            await asyncio.sleep(0)
            ticks += 1

    ticker = asyncio.create_task(tick())
    await asyncio.sleep(0)
    try:
        before = ticks
        out = await q.get()
        elapsed_ticks = ticks - before
    finally:
        ticker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await ticker

    assert isinstance(out, RequestOutput)
    assert out.prompt_logprobs is not None and len(out.prompt_logprobs) == rows + 1
    # 4096 rows / (2048 // 21 = 97 rows per chunk) = 43 chunks -> 42 yields.
    assert elapsed_ticks >= 40
