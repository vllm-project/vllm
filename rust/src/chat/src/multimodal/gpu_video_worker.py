# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Private host-RGB bridge for the Rust frontend's NVDEC decoder."""

import json
import math
import os
import sys

_HEADER_LIMIT = 16384


def read_header(reader):
    line = reader.readline(_HEADER_LIMIT + 1)
    if not line:
        return None
    if len(line) > _HEADER_LIMIT or not line.endswith(b"\n"):
        raise ValueError("Invalid decoder protocol header")
    return json.loads(line)


def reply(wire, value):
    wire.write(json.dumps(value, allow_nan=False).encode() + b"\n")
    wire.flush()


def serve(reader, wire, decode):
    """Exchange private framed requests; input errors leave framing intact."""
    while (request := read_header(reader)) is not None:
        size = request["encoded_bytes"]
        data = reader.read(size)
        if len(data) != size:
            raise EOFError("Truncated encoded video")
        try:
            metadata, pixels = decode(data, request)
        except ValueError as exc:
            reply(wire, {"error": str(exc)})
            del data
            continue
        reply(wire, metadata)
        wire.write(pixels)
        wire.flush()
        del metadata, pixels, data


def decode_video(data, request):
    import numpy as np

    from vllm.multimodal.video import NemotronVLVideoBackend
    from vllm.multimodal.video_decoders import (
        SampledFramesCharge,
        charging_sampled_frames,
    )

    limit = request["max_decoded_bytes"]

    def charge(nbytes):
        if sampled.charged_bytes + nbytes > limit:
            raise ValueError("Video exceeds remaining decoded-video budget")

    sampled = SampledFramesCharge(charge)
    with charging_sampled_frames(sampled):
        frames, metadata = NemotronVLVideoBackend.load_bytes(
            data,
            num_frames=request["num_frames"],
            fps=request["fps"],
            backend="pynvvideocodec",
        )
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[3] != 3:
        raise ValueError("Decoder did not return NHWC uint8 RGB frames")
    charge(max(0, frames.nbytes - sampled.charged_bytes))
    if frames.shape[0] == 0:
        raise ValueError("Video has no decodable frames")
    frames = np.ascontiguousarray(frames)
    return frame_header(frames.shape, metadata), memoryview(frames).cast("B")


def frame_header(shape, metadata):
    if not all(
        math.isfinite(metadata[key]) and metadata[key] > 0
        for key in ("fps", "duration")
    ):
        raise ValueError("Video has unknown frame rate or duration")
    return {
        "shape": list(shape),
        "frame_indices": metadata["frames_indices"],
        "source_fps": metadata["fps"],
        "duration": metadata["duration"],
        "total_frames": metadata["total_num_frames"],
    }


def main():
    # Native libraries may print or spawn helpers. Neither standard descriptor
    # exposes the private protocol to library code or descendants.
    wire = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    reader = os.fdopen(os.dup(sys.stdin.fileno()), "rb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with open(os.devnull, "rb") as null:
        os.dup2(null.fileno(), sys.stdin.fileno())

    import PyNvVideoCodec  # noqa: F401
    import torch

    from vllm.multimodal.gpu_ipc_memory import maybe_init_mm_gpu_ipc_pool

    budget = float(sys.argv[1])
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("GPU decoding requires a positive memory budget")
    torch.cuda.init()
    pool = maybe_init_mm_gpu_ipc_pool(budget)
    if pool is None:
        raise RuntimeError("GPU memory admission pool was not initialized")
    reply(
        wire,
        {
            "ready": True,
            "budget_bytes": pool.total_bytes,
        },
    )
    serve(reader, wire, decode_video)


if __name__ == "__main__":
    main()
