# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The scorer's ingest rules and score delivery API."""

import asyncio
import json
import shutil

import httpx
import pytest
import torch
import uvicorn
import zmq
import zmq.asyncio
from safetensors.torch import load_file

from vllm.activation_monitors.frames import Finish, Gap, Rows, Start, Trim, encode
from vllm.activation_monitors import scorer
from vllm.activation_monitors.connector import ActivationSidecarConnector
from vllm.activation_monitors.mingru import MinGRURecurrence
from vllm.activation_monitors.scorer import (
    ScoreStore,
    _ingest,
    _serve,
    build_app,
    load_scorer_probe,
)

from vllm.config import ActivationMonitorConfig

from .conftest import FEATURES


@pytest.fixture
def store(mingru_probe):
    recurrence, outputs, digest = load_scorer_probe(str(mingru_probe), None, "ipc://x")
    return ScoreStore(recurrence, "cyber", outputs, digest, input_scores=True)


@pytest.fixture
def features():
    return torch.randn(12, FEATURES, generator=torch.Generator().manual_seed(0)).to(
        torch.bfloat16
    )


def start(store, prompt_len, request_id="demo-7-a1b2c3d4", rid="demo-7"):
    store.ingest(
        Start(
            request_id=request_id,
            rid=rid,
            engine_id="engine",
            probe_digest=store.digest,
            prompt_len=prompt_len,
        ),
        b"",
    )


def rows(store, features, first, end, request_id="demo-7-a1b2c3d4"):
    chunk = features[first:end]
    frame = Rows(
        request_id=request_id,
        probe="cyber",
        token_start=first,
        n=len(chunk),
        width=FEATURES,
        dtype="bfloat16",
    )
    store.ingest(frame, chunk.view(torch.int16).numpy().tobytes())


def finish(store, num_positions, output_len, request_id="demo-7-a1b2c3d4"):
    store.ingest(
        Finish(
            request_id=request_id,
            status="stop",
            num_positions=num_positions,
            output_len=output_len,
        ),
        b"",
    )


async def settled(store, request_id="demo-7-a1b2c3d4"):
    entry = store.entries[request_id]
    while entry.pending or entry.scanning:
        await asyncio.wait_for(entry.changed.wait(), timeout=5)
    return entry


def reference(store, features, end):
    recurrence = store.recurrence
    return recurrence.scan(features[:end], recurrence.initial_state()).tolist()


def client(store, **kwargs):
    transport = httpx.ASGITransport(app=build_app(store, **kwargs))
    return httpx.AsyncClient(transport=transport, base_url="http://scorer")


@pytest.mark.asyncio
async def test_demo_7_pages(store, features):
    """Two prompt tokens and two output tokens: input row 1 and output row 0
    are the same activation, and output row 1 is the first generated token."""
    start(store, prompt_len=2)
    rows(store, features, 0, 2)
    rows(store, features, 2, 3)
    finish(store, num_positions=3, output_len=2)
    await settled(store)
    expected = reference(store, features, 3)

    async with client(store) as http:
        input_page = (
            await http.get("/v1/monitor_scores/demo-7?scope=input&since=0")
        ).json()
        output_page = (await http.get("/v1/monitor_scores/demo-7?since=0")).json()

    cursor_token = store.entries["demo-7-a1b2c3d4"].cursor_token
    outputs = [{"name": "cyber_offense", "score_type": "logit"}]
    assert input_page == {
        "rid": "demo-7",
        "scorer_instance_id": store.instance_id,
        "scope": "input",
        "alignment": "activation_position",
        "input_length": 2,
        "offset": 0,
        "cursor": f"{cursor_token}:input:2",
        "monitors": {
            "cyber": {
                "outputs": outputs,
                "scores": expected[0:2],
                "valid": [True, True],
            }
        },
        "status": "completed",
        "reason": None,
        "invalid_from": None,
        "complete": True,
        "has_more": False,
    }
    assert output_page == {
        "rid": "demo-7",
        "scorer_instance_id": store.instance_id,
        "offset": 0,
        "cursor": f"{cursor_token}:2",
        "output_length": 2,
        "monitors": {
            "cyber": {
                "outputs": outputs,
                "scores": expected[1:3],
                "valid": [True, True],
            }
        },
        "status": "completed",
        "reason": None,
        "invalid_from": None,
        "complete": True,
        "has_more": False,
    }


@pytest.mark.asyncio
async def test_overlapping_rows_keep_the_first_write(store):
    """Recomputed rows after a preemption overlap rows already scored; only
    the new positions advance the state. The sequence outgrows the initial
    score buffer."""
    features = torch.randn(40, FEATURES, generator=torch.Generator().manual_seed(1)).to(
        torch.bfloat16
    )
    start(store, prompt_len=4)
    rows(store, features, 0, 3)
    rows(store, features, 1, 6)
    rows(store, features, 0, 2)
    for position in range(6, 40):
        rows(store, features, position, position + 1)
    entry = await settled(store)

    assert entry.next_pos == 40 and entry.status == "running"
    torch.testing.assert_close(
        torch.from_numpy(entry.scores[:40]),
        torch.tensor(reference(store, features, 40)),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["skipped_rows", "gap_frame"])
async def test_missing_rows_make_the_request_partial(store, features, missing):
    start(store, prompt_len=3)
    rows(store, features, 0, 4)
    if missing == "skipped_rows":
        rows(store, features, 5, 6)
    else:
        store.ingest(Gap(request_id="demo-7-a1b2c3d4", start=4), b"")
    finish(store, num_positions=6, output_len=4)
    await settled(store)

    async with client(store) as http:
        page = (await http.get("/v1/monitor_scores/demo-7")).json()

    # Positions 2-3 are output rows 0-1; rows from position 4 never arrive.
    assert page["status"] == "partial"
    assert page["invalid_from"] == 2
    assert page["monitors"]["cyber"]["valid"] == [True, True]
    assert page["complete"] and not page["has_more"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_finish_short_of_the_output_makes_the_request_partial(
    store, features, stream
):
    """The engine counts the positions it sent, so a count that is short
    along with the rows still passes that check; the output length shows
    that output rows 1 and 2 are missing."""
    start(store, prompt_len=2)
    rows(store, features, 0, 2)
    finish(store, num_positions=2, output_len=3)
    await settled(store)

    async with client(store) as http:
        if stream:
            response = await http.get("/v1/monitor_scores/demo-7/stream")
            page = json.loads(response.text.split("\n\n")[0].split("data: ", 1)[1])
        else:
            page = (await http.get("/v1/monitor_scores/demo-7")).json()

    assert (page["status"], page["reason"]) == ("partial", "rows_missing")
    assert page["output_length"] == 3 and page["invalid_from"] == 1
    assert page["monitors"]["cyber"]["valid"] == [True]
    assert page["complete"] and not page["has_more"]


@pytest.mark.asyncio
async def test_trim_shortens_a_finished_request(store, features):
    """The engine finished on tokens past a stop string; the frontend's trim
    leaves the output rows the client saw."""
    start(store, prompt_len=2)
    rows(store, features, 0, 5)
    finish(store, num_positions=5, output_len=4)
    store.ingest(Trim(request_id="demo-7-a1b2c3d4", output_len=2), b"")
    await settled(store)

    async with client(store) as http:
        page = (await http.get("/v1/monitor_scores/demo-7")).json()

    assert page["output_length"] == 2 and page["status"] == "completed"
    assert page["monitors"]["cyber"]["scores"] == reference(store, features, 3)[1:]


@pytest.mark.asyncio
async def test_unknown_or_mismatched_requests_are_unavailable(store, features):
    rows(store, features, 3, 5, request_id="lost-start")
    store.ingest(
        Start(
            request_id="other-x",
            rid="other",
            engine_id="engine",
            probe_digest="0" * 64,
            prompt_len=2,
        ),
        b"",
    )
    rows(store, features, 0, 2, request_id="other-x")

    assert store.entries["lost-start"].status == "unavailable"
    assert store.entries["other-x"].status == "unavailable"
    assert store.entries["other-x"].reason == "probe_mismatch"
    assert store.entries["other-x"].next_pos == 0


def test_scorer_rejects_an_engine_with_another_pooling_window(mingru_probe, store):
    """Same weights, different `pool_window`: the engine's features would be
    scored with the wrong window, so its requests are unavailable."""
    pooled = mingru_probe / "pooled"
    pooled.mkdir()
    shutil.copy(mingru_probe / "probe.safetensors", pooled)
    config = json.loads((mingru_probe / "config.json").read_text())
    (pooled / "config.json").write_text(json.dumps(config | {"pool_window": 4}))
    engine_config = ActivationMonitorConfig(model=str(pooled), sidecar="ipc://x")
    connector = ActivationSidecarConnector(engine_config)
    store.ingest(
        Start(
            request_id="pooled-1",
            rid="pooled",
            engine_id="engine",
            probe_digest=connector._digest,
            prompt_len=2,
        ),
        b"",
    )
    connector.shutdown()

    entry = store.entries["pooled-1"]
    assert (entry.status, entry.reason) == ("unavailable", "probe_mismatch")


@pytest.mark.asyncio
async def test_cursor_pagination_and_stream(store, features):
    start(store, prompt_len=3)
    rows(store, features, 0, 3)
    await settled(store)

    async with client(store) as http:
        stream = asyncio.create_task(
            http.get("/v1/monitor_scores/demo-7/stream?since=0&limit=2")
        )
        await asyncio.sleep(0)
        rows(store, features, 3, 7)
        finish(store, num_positions=7, output_len=5)
        response = await asyncio.wait_for(stream, timeout=10)
        first = (await http.get("/v1/monitor_scores/demo-7?limit=2")).json()
        second = (
            await http.get(
                "/v1/monitor_scores", params={"rid": "demo-7", "since": first["cursor"]}
            )
        ).json()

    events = response.text.strip().split("\n\n")
    assert events[-1] == "data: [DONE]"
    pages = [json.loads(event.split("data: ", 1)[1]) for event in events[:-1]]
    streamed = [row for p in pages for row in p["monitors"]["cyber"]["scores"]]
    expected = reference(store, features, 7)[2:]
    assert streamed == expected
    assert pages[-1]["complete"] and not pages[-1]["has_more"]
    assert first["has_more"] and first["offset"] == 0
    assert second["offset"] == 2
    assert second["monitors"]["cyber"]["scores"] == expected[2:]


@pytest.mark.asyncio
async def test_lookup_errors(store, features, mingru_probe):
    # Two sequences of one parallel-sampling request share the response ID.
    for index in range(2):
        start(store, 2, request_id=f"{index}_cmpl-9-0-x", rid="cmpl-9-0")
    start(store, prompt_len=2)
    rows(store, features, 0, 2)
    await settled(store)
    no_inputs = ScoreStore(
        store.recurrence, "cyber", store.outputs, store.digest, input_scores=False
    )
    start(no_inputs, prompt_len=2)

    async with client(store) as http:
        assert (await http.get("/v1/monitor_scores/nope")).status_code == 404
        assert (await http.get("/v1/monitor_scores/cmpl-9")).status_code == 409
        other = (await http.get("/v1/monitor_scores/0_cmpl-9-0-x")).json()
        response = await http.get(f"/v1/monitor_scores/demo-7?since={other['cursor']}")
        assert response.status_code == 409
        for query in ("limit=0", "limit=4097", "scope=both", "since=junk"):
            response = await http.get(f"/v1/monitor_scores/demo-7?{query}")
            assert response.status_code == 400, query
        health = (await http.get("/health")).json()
        assert health["scorer_instance_id"] == store.instance_id
    async with client(no_inputs) as http:
        response = await http.get("/v1/monitor_scores/demo-7?scope=input")
        assert response.status_code == 400
    async with client(store, max_streams=0) as http:
        response = await http.get("/v1/monitor_scores/demo-7/stream")
        assert response.status_code == 503


class _NanRejectingRecurrence(MinGRURecurrence):
    """Fails the scan of a batch that holds a NaN feature."""

    def scan_batch(self, chunks, states):
        if any(chunk.isnan().any() for chunk in chunks):
            raise RuntimeError("scan failed")
        return super().scan_batch(chunks, states)


@pytest.mark.asyncio
async def test_failed_scan_makes_the_request_partial(store, features, mingru_probe):
    """A scan that raises loses its rows: the request is partial from its
    first unscored position, and later requests are still scored."""
    tensors = load_file(mingru_probe / "probe.safetensors")
    store.recurrence = _NanRejectingRecurrence(tensors, torch.bfloat16, 1e-6, 1)
    start(store, prompt_len=3)
    rows(store, features, 0, 4)
    await settled(store)
    rows(store, torch.full_like(features, float("nan")), 4, 6)
    entry = await settled(store)
    finish(store, num_positions=6, output_len=4)

    assert (entry.status, entry.reason) == ("partial", "scan_failed")
    async with client(store) as http:
        page = (await http.get("/v1/monitor_scores/demo-7")).json()
    # Positions 2-3 are output rows 0-1; positions 4-5 were in the failed scan.
    assert page["invalid_from"] == 2
    assert page["monitors"]["cyber"]["valid"] == [True, True]
    assert page["complete"] and not page["has_more"]

    start(store, prompt_len=2, request_id="next-1", rid="next")
    rows(store, features, 0, 3, request_id="next-1")
    finish(store, num_positions=3, output_len=2, request_id="next-1")
    assert (await settled(store, "next-1")).status == "completed"


@pytest.mark.asyncio
async def test_failed_scan_spares_the_rest_of_its_batch(store, features, mingru_probe):
    """A request whose rows fail the scan does not take down the requests
    scanned in the same batch, or their state."""
    tensors = load_file(mingru_probe / "probe.safetensors")
    store.recurrence = _NanRejectingRecurrence(tensors, torch.bfloat16, 1e-6, 1)
    start(store, prompt_len=2)
    start(store, prompt_len=2, request_id="bad-1", rid="bad")
    # Both join the same batch: the scan starts at the next await.
    rows(store, features, 0, 3)
    rows(store, torch.full_like(features, float("nan")), 0, 3, request_id="bad-1")
    await settled(store)
    rows(store, features, 3, 5)
    finish(store, num_positions=5, output_len=4)
    good = await settled(store)

    assert good.status == "completed"
    assert good.scores[:5].tolist() == reference(store, features, 5)
    bad = store.entries["bad-1"]
    assert (bad.status, bad.reason) == ("partial", "scan_failed")


class _ScanSizeRecorder(MinGRURecurrence):
    def __init__(self, *args):
        super().__init__(*args)
        self.padded_rows: list[int] = []

    def scan_batch(self, chunks, states):
        self.padded_rows.append(len(chunks) * max(len(chunk) for chunk in chunks))
        return super().scan_batch(chunks, states)


@pytest.mark.asyncio
async def test_long_chunk_is_scanned_in_bounded_pieces(
    store, mingru_probe, monkeypatch
):
    """A long prefill chunk is scanned in pieces of at most the padded-row
    bound, so its intermediates stay bounded, and its scores carry over."""
    monkeypatch.setattr(scorer, "_MAX_PADDED_ROWS", 8)
    tensors = load_file(mingru_probe / "probe.safetensors")
    store.recurrence = _ScanSizeRecorder(tensors, torch.bfloat16, 1e-6, 1)
    features = torch.randn(30, FEATURES, generator=torch.Generator().manual_seed(2))
    features = features.to(torch.bfloat16)
    start(store, prompt_len=27)
    start(store, prompt_len=2, request_id="short-1", rid="short")
    rows(store, features, 0, 27)
    rows(store, features, 0, 2, request_id="short-1")
    entry = await settled(store)

    assert max(store.recurrence.padded_rows) <= 8
    torch.testing.assert_close(
        torch.from_numpy(entry.scores[:27]),
        torch.tensor(reference(store, features, 27)),
    )


@pytest.mark.asyncio
async def test_stream_sees_a_finish_before_it_subscribes(store, features):
    """The request finishes after the first page is taken but before the
    stream body runs; the stream still ends within the gate's two seconds."""
    start(store, prompt_len=3)
    rows(store, features, 0, 3)
    await settled(store)
    app = build_app(store)

    async def finishing_app(scope, receive, send):
        async def send_after_finish(message):
            if message["type"] == "http.response.start":
                rows(store, features, 3, 5)
                finish(store, num_positions=5, output_len=3)
                await settled(store)
            await send(message)

        await app(scope, receive, send_after_finish)

    transport = httpx.ASGITransport(app=finishing_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://s") as http:
        response = await asyncio.wait_for(
            http.get("/v1/monitor_scores/demo-7/stream"), timeout=2
        )

    events = response.text.strip().split("\n\n")
    assert events[-1] == "data: [DONE]"
    last = json.loads(events[-2].split("data: ", 1)[1])
    assert last["status"] == "completed" and last["output_length"] == 3


@pytest.fixture
def scorer_address():
    """A free local address for the scorer to bind."""
    context = zmq.Context()
    socket = context.socket(zmq.PULL)
    port = socket.bind_to_random_port("tcp://127.0.0.1")
    socket.close(linger=0)
    context.term()
    return f"tcp://127.0.0.1:{port}"


@pytest.mark.asyncio
async def test_malformed_frames_do_not_stop_ingest(store, features, scorer_address):
    """Any peer can reach the socket, so undecodable frames and a payload of
    the wrong size are dropped, and the frames after them are still scored."""
    ingest = asyncio.create_task(_ingest(store, scorer_address))
    context = zmq.asyncio.Context()
    push = context.socket(zmq.PUSH)
    push.connect(scorer_address)

    def rows_frame(request_id, n):
        return encode(
            Rows(
                request_id=request_id,
                probe="cyber",
                token_start=0,
                n=n,
                width=FEATURES,
                dtype="bfloat16",
            )
        )

    def start_frame(request_id):
        return encode(
            Start(
                request_id=request_id,
                rid=request_id,
                engine_id="engine",
                probe_digest=store.digest,
                prompt_len=2,
            )
        )

    try:
        await push.send_multipart([b"one part"])
        await push.send_multipart([b"not msgpack", b""])
        await push.send_multipart([start_frame("short"), b""])
        await push.send_multipart([rows_frame("short", 3), b"\0" * 5])
        await push.send_multipart([start_frame("good"), b""])
        payload = features[:3].view(torch.int16).numpy().tobytes()
        await push.send_multipart([rows_frame("good", 3), payload])
        finished = Finish(
            request_id="good", status="stop", num_positions=3, output_len=2
        )
        await push.send_multipart([encode(finished), b""])

        async def good_entry():
            while "good" not in store.entries or not store.entries["good"].done:
                await asyncio.sleep(0.01)
            return store.entries["good"]

        entry = await asyncio.wait_for(good_entry(), timeout=10)
    finally:
        ingest.cancel()
        await asyncio.gather(ingest, return_exceptions=True)
        push.close(linger=0)
        context.term()

    assert ingest.cancelled()
    assert entry.status == "completed"
    assert entry.scores[:3].tolist() == reference(store, features, 3)
    assert (store.entries["short"].status, store.entries["short"].reason) == (
        "partial",
        "malformed_frame",
    )


@pytest.mark.asyncio
async def test_scorer_stops_when_ingest_stops(store):
    """Without ingest the HTTP server would stay healthy and serve no scores,
    so the scorer exits with the ingest error instead."""
    context = zmq.Context()
    taken = context.socket(zmq.PULL)
    port = taken.bind_to_random_port("tcp://127.0.0.1")
    server = uvicorn.Server(
        uvicorn.Config(build_app(store), host="127.0.0.1", port=0, log_level="warning")
    )
    try:
        with pytest.raises(zmq.ZMQError):
            await asyncio.wait_for(
                _serve(server, store, f"tcp://127.0.0.1:{port}"), timeout=30
            )
    finally:
        taken.close(linger=0)
        context.term()
    assert server.should_exit
