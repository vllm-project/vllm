# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The private worker protocol runs without CUDA or an installed engine."""

import io
import runpy
from pathlib import Path

import pytest

worker = runpy.run_path(
    str(Path(__file__).parents[2] / "rust/src/chat/src/multimodal/gpu_video_worker.py")
)
pytestmark = pytest.mark.cpu_test


def test_video_header_rejects_unknown_timing():
    metadata = {"fps": 1, "duration": 1, "frames_indices": [0], "total_num_frames": 1}
    for field in ("fps", "duration"):
        with pytest.raises(ValueError, match="unknown frame rate or duration"):
            worker["frame_header"]([1, 1, 1, 3], {**metadata, field: 0})


def test_decoder_protocol_rejects_a_truncated_body():
    with pytest.raises(EOFError):
        worker["serve"](io.BytesIO(b'{"encoded_bytes":4}\nabc'), io.BytesIO(), None)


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
