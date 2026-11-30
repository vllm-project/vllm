# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import msgspec
import numpy as np
import pytest
import zmq

from vllm.activation_monitors.connector import ActivationSidecarConnector
from vllm.activation_monitors.frames import (
    Finish,
    Frame,
    Gap,
    Rows,
    Start,
    Trim,
    decode,
    encode,
)
from vllm.config import ActivationMonitorConfig
from vllm.config.activation_monitor import ProbeOutput, probe_digest
from vllm.sampling_params import SamplingParams
from vllm.v1.outputs import ActivationFeatures
from vllm.v1.request import Request, RequestStatus

from .conftest import FEATURES

ROW_BYTES = FEATURES * 2  # bfloat16


@pytest.fixture
def scorer_socket():
    context = zmq.Context()
    socket = context.socket(zmq.PULL)
    port = socket.bind_to_random_port("tcp://127.0.0.1")
    yield socket, f"tcp://127.0.0.1:{port}"
    socket.close(linger=0)
    context.term()


def receive(socket, count) -> list[tuple[Frame, bytes]]:
    frames: list[tuple[Frame, bytes]] = []
    for _ in range(count):
        assert socket.poll(5000), f"received only {frames}"
        header, payload = socket.recv_multipart()
        frames.append((decode(header), payload))
    assert not socket.poll(100)
    return frames


def step(start, num_rows):
    """One request's features for positions `start` onward; each row's bytes
    encode its position."""
    positions = np.arange(start, start + num_rows, dtype=np.uint8)
    rows = np.repeat(positions[:, None], ROW_BYTES, axis=1)
    return ActivationFeatures(rows, np.array([start]), np.array([0, num_rows]))


def new_request(prompt_len=5, index=0):
    return Request(
        request_id=f"cmpl-1-{index}-abcdefgh",
        prompt_token_ids=list(range(prompt_len)),
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        external_req_id=f"cmpl-1-{index}",
    )


def start_size(request):
    """Bytes a request's `Start` frame takes in the connector's queue."""
    return len(
        encode(
            Start(
                request_id=request.request_id,
                rid=request.external_req_id,
                engine_id="0" * 32,
                probe_digest="0" * 64,
                prompt_len=request.num_prompt_tokens,
            )
        )
    )


def rows_size(request, num_rows):
    """Bytes a `Rows` frame of `num_rows` rows takes in the queue."""
    header = Rows(
        request_id=request.request_id,
        probe="probe",
        token_start=0,
        n=num_rows,
        width=FEATURES,
        dtype="bfloat16",
    )
    return len(encode(header)) + num_rows * ROW_BYTES


def sent_rows(frames):
    rows = []
    for frame, payload in frames:
        if isinstance(frame, Rows):
            values = np.frombuffer(payload, np.uint8).reshape(frame.n, ROW_BYTES)
            assert (
                values[:, 0]
                == np.arange(frame.token_start, frame.token_start + frame.n)
            ).all()
            rows.append((frame.token_start, frame.n))
    return rows


def test_sends_each_accepted_position_once(mingru_probe, scorer_socket):
    socket, address = scorer_socket
    config = ActivationMonitorConfig(model=str(mingru_probe), sidecar=address)
    connector = ActivationSidecarConnector(config)
    request = new_request()

    connector.add_request(request)
    assert request.prefix_cache_hit_limit == 0
    # Chunked prefill: positions 0-2, then 3-4 with the first sampled token.
    connector.take_output(request, step(0, 3), 0)
    request.append_output_token_ids(100)
    connector.take_output(request, step(3, 2), 0)
    # The last token and three drafts; one draft is accepted, plus a bonus
    # token, so positions 7 and 8 held rejected drafts.
    request.append_output_token_ids([101, 102])
    connector.take_output(request, step(5, 4), 0)
    # Preemption recomputes from position 0; only position 7 is new.
    request.append_output_token_ids(103)
    connector.take_output(request, step(0, 9), 0)
    request.status = RequestStatus.FINISHED_STOPPED
    connector.request_finished(request)

    frames = receive(socket, 6)
    start = frames[0][0]
    assert isinstance(start, Start)
    assert (start.rid, start.prompt_len) == ("cmpl-1-0", 5)
    assert sent_rows(frames) == [(0, 3), (3, 2), (5, 2), (7, 1)]
    finish = frames[-1][0]
    assert finish == Finish(
        request_id=request.request_id, status="stop", num_positions=8, output_len=4
    )
    connector.shutdown()


def test_stop_string_sets_the_output_length(mingru_probe, scorer_socket):
    """The frontend dropped the tokens generated after a stop string, so the
    scorer gets the output length the client saw, not the engine's count.
    When the engine had finished already, a trim frame lowers it."""
    socket, address = scorer_socket
    config = ActivationMonitorConfig(model=str(mingru_probe), sidecar=address)
    connector = ActivationSidecarConnector(config)
    request = new_request(prompt_len=3)

    connector.add_request(request)
    request.append_output_token_ids(100)
    connector.take_output(request, step(0, 3), 0)
    request.append_output_token_ids([101, 102])
    connector.take_output(request, step(3, 2), 0)
    request.status = RequestStatus.FINISHED_ABORTED
    request.stopped_output_len = 1
    connector.request_finished(request)
    connector.request_trimmed("cmpl-2-0-abcdefgh", 4)

    frames = [frame for frame, _ in receive(socket, 5)]
    assert frames[3] == Finish(
        request_id=request.request_id, status="stop", num_positions=5, output_len=1
    )
    assert frames[4] == Trim(request_id="cmpl-2-0-abcdefgh", output_len=4)
    connector.shutdown()


def test_full_queue_marks_a_gap(mingru_probe, scorer_socket):
    """While the scorer is unreachable, rows queue up to the byte budget; the
    request then gets a gap and no later rows."""
    socket, address = scorer_socket
    socket.unbind(address)
    config = ActivationMonitorConfig(model=str(mingru_probe), sidecar=address)
    request = new_request(prompt_len=8)
    # Room for the start and the first three rows, but not the next three.
    budget = start_size(request) + rows_size(request, 3) + rows_size(request, 3) // 2
    connector = ActivationSidecarConnector(config, max_queued_bytes=budget)

    connector.add_request(request)
    connector.take_output(request, step(0, 3), 0)
    connector.take_output(request, step(3, 3), 0)
    request.append_output_token_ids(100)
    connector.take_output(request, step(6, 2), 0)
    request.status = RequestStatus.FINISHED_ABORTED
    connector.request_finished(request)
    socket.bind(address)

    frames = receive(socket, 4)
    assert sent_rows(frames) == [(0, 3)]
    assert frames[2][0] == Gap(request_id=request.request_id, start=3)
    assert isinstance(frames[3][0], Finish)
    assert frames[3][0].status == "abort"
    connector.shutdown()


def test_queue_stays_bounded_while_the_scorer_is_down(mingru_probe, scorer_socket):
    """Requests that arrive on a full queue are not registered, so their
    lifecycle frames cannot pile up in the engine while the scorer is down."""
    socket, address = scorer_socket
    socket.unbind(address)
    config = ActivationMonitorConfig(model=str(mingru_probe), sidecar=address)
    requests = [new_request(index=i) for i in range(200)]
    connector = ActivationSidecarConnector(
        config, max_queued_bytes=start_size(requests[0])
    )

    for request in requests:
        connector.add_request(request)
        connector.take_output(request, step(0, 3), 0)
        request.status = RequestStatus.FINISHED_ABORTED
        connector.request_finished(request)
    socket.bind(address)

    # The first request filled the queue: its rows did not fit.
    frames = [frame for frame, _ in receive(socket, 3)]
    assert [type(frame) for frame in frames] == [Start, Gap, Finish]
    assert {frame.request_id for frame in frames} == {requests[0].request_id}
    assert requests[0].prefix_cache_hit_limit == 0
    # The others were never monitored and keep reading the prefix cache.
    assert all(r.prefix_cache_hit_limit is None for r in requests[1:])
    connector.shutdown()


def test_probe_digest_covers_scoring_config(mingru_probe):
    """The scorer accepts features only from an engine with the same digest.
    Probes with the same weights but another pooling window, epsilon or output
    columns score differently, so their digests differ; a path or a default
    written out does not change the scores, so it keeps the digest."""
    spec = ActivationMonitorConfig(model=str(mingru_probe), sidecar="ipc://x").spec
    weights = (mingru_probe / spec.weights).read_bytes()
    digest = probe_digest(spec, weights)
    replace = msgspec.structs.replace

    same = replace(spec, weights="renamed.safetensors", pool_window=1)
    assert probe_digest(same, weights) == digest
    for changed in (
        replace(spec, pool_window=4),
        replace(spec, rms_epsilon=1e-5),
        replace(spec, outputs=(ProbeOutput("cyber_offense", "probability"),)),
    ):
        assert probe_digest(changed, weights) != digest
    assert probe_digest(spec, weights + b"\0") != digest
