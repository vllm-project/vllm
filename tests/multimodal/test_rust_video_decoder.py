# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The private worker protocol runs without CUDA or an installed engine."""

import io
import json
import runpy
from pathlib import Path

import pytest

worker = runpy.run_path(
    str(Path(__file__).parents[2] / "rust/src/chat/src/multimodal/gpu_video_worker.py")
)
pytestmark = pytest.mark.cpu_test


def test_decoder_protocol_recovers_from_unknown_timing_without_restart():
    def decode(data, request):
        header = worker["frame_header"](
            [1, 1, 1, 3],
            {
                "fps": 0 if data == b"bad" else 1,
                "duration": 1,
                "frames_indices": [0],
                "total_num_frames": 1,
            },
        )
        return header, memoryview(b"RGB")

    request = json.dumps({"encoded_bytes": 3}).encode() + b"\n"
    reader = io.BytesIO(request + b"bad" + request + b"yes")
    wire = io.BytesIO()
    worker["serve"](reader, wire, decode)
    wire.seek(0)
    assert "unknown frame rate" in json.loads(wire.readline())["error"]
    assert json.loads(wire.readline())["shape"] == [1, 1, 1, 3]
    assert wire.read() == b"RGB"


@pytest.mark.parametrize("payload", [b"x" * 16385 + b"\n", b'{"encoded_bytes":4}\nabc'])
def test_decoder_protocol_rejects_oversized_or_truncated_frames(payload):
    with pytest.raises((EOFError, ValueError)):
        worker["serve"](io.BytesIO(payload), io.BytesIO(), None)


def test_worker_releases_rgb_before_waiting_for_the_next_request():
    import array
    import weakref

    references: list[weakref.ReferenceType[object]] = []

    class Reader(io.BytesIO):
        def readline(self, *args):
            if self.tell():
                assert references[0]() is None
            return super().readline(*args)

    def decode(data, request):
        pixels = array.array("B", b"RGB")
        references.append(weakref.ref(pixels))
        return {"shape": [1, 1, 1, 3]}, memoryview(pixels)

    worker["serve"](Reader(b'{"encoded_bytes":1}\nx'), io.BytesIO(), decode)
