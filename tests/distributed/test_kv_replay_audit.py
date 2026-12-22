# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import time
import uuid
from pathlib import Path

import msgspec
import pytest

from examples.features.kv_events.kv_replay_audit import audit, inspect_frames
from vllm.distributed.kv_events import (
    AllBlocksCleared,
    KVEventBatch,
    ZmqEventPublisher,
)

END = [b"", b"", ZmqEventPublisher.END_SEQ, b""]


def frame(seq, rank=0):
    payload = msgspec.msgpack.encode(
        KVEventBatch(ts=1.0, events=[], data_parallel_rank=rank)
    )
    return [b"", b"k", seq.to_bytes(8, "big"), payload]


def test_python_and_rust_wire_format():
    path = (
        Path(__file__).resolve().parents[2]
        / "rust/src/engine-core-client/src/tests/kv_event_batch_vector.json"
    )
    item = frame(0)
    item[3] = bytes.fromhex(json.loads(path.read_text())["msgpack_hex"])
    report = inspect_frames([item, END], 0, 0, b"k", 0)
    assert report["block_events"] == [
        dict(medium="GPU", group=None, stored=3, removed=1)
    ]
    assert report["clear_events"] == 1
    assert "salt" not in json.dumps(report)


def test_internal_gaps_and_trailing_gap():
    report = inspect_frames([frame(2), frame(4), END], 0, 6, b"k", 0)
    assert report["missing_inclusive"] == [[0, 1], [3, 3], [5, 6]]
    assert inspect_frames([END], 3, 4, b"k", 0)["missing_inclusive"] == [[3, 4]]


@pytest.mark.parametrize(
    "frames",
    [
        [frame(1)],
        [frame(1), frame(1), END],
        [frame(2), frame(1), END],
        [frame(1, 1), END],
        [[b"", b"other", bytes(8), b"x"], END],
        [[b"", b"k", bytes(8), b"x"], END],
        [[b"", b"", bytes(8), b""]],
        [[b"x"]],
        [frame(0), END],
    ],
)
def test_inconclusive_frames_cannot_pass(frames):
    with pytest.raises(ValueError):
        inspect_frames(frames, 1, 2, b"k", 0)


def test_real_bounded_publisher():
    endpoint = f"inproc://kv-audit-{uuid.uuid4()}"
    publisher = ZmqEventPublisher(
        0,
        endpoint=endpoint,
        replay_endpoint=endpoint + "-replay",
        buffer_steps=3,
        topic="k",
    )
    try:
        for i in range(5):
            publisher.publish(KVEventBatch(ts=float(i), events=[AllBlocksCleared()]))
        deadline = time.monotonic() + 5
        while True:
            report = audit(endpoint + "-replay", 2, 4, 0, "k", 2000)
            if report["status"] == "covered":
                break
            assert time.monotonic() < deadline
        assert report["clear_events"] == 3
        gap = audit(endpoint + "-replay", 0, 3, 0, "k", 2000)
        assert gap["missing_inclusive"] == [[0, 1]]
        assert gap["clear_events"] == 2
        assert gap["status"] == "gap"
    finally:
        publisher.shutdown()


def test_missing_endpoint_times_out():
    with pytest.raises(TimeoutError):
        audit("inproc://no-such-kv-audit", 0, 1, 0, "k", 25)
