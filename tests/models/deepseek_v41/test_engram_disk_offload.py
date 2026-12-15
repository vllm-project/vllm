# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram disk offload: rows are read on demand from the checkpoint files."""

import json
import struct

import numpy as np
import pytest

from vllm.models.deepseek_v41.common.engram import _DiskEngramRows

ROWS, ROW_BYTES, SCALE_DIM = 5000, 128, 8
BASE = "layers.1.engram.embed"


def _write_shard(path, tensors):
    header, offset, blobs = {}, 0, []
    for name, (dtype, arr) in tensors.items():
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"".join(blobs))


@pytest.fixture
def checkpoint(tmp_path):
    rng = np.random.default_rng(0)
    weight = rng.integers(0, 256, (ROWS, ROW_BYTES), dtype=np.uint8)
    scale = rng.integers(0, 256, (ROWS, SCALE_DIM), dtype=np.uint8)
    neighbour = rng.integers(0, 256, (7, 5), dtype=np.uint8)
    names = ("x.other", f"{BASE}.weight", f"{BASE}.scale")
    _write_shard(
        tmp_path / "a.safetensors",
        {
            names[0]: ("U8", neighbour),
            names[1]: ("U8", weight),
            names[2]: ("F8_E8M0", scale),
        },
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(names, "a.safetensors")})
    )
    return str(tmp_path), weight, scale


@pytest.mark.parametrize("count", [0, 1, 37, 255, 256, 257, 3000])
def test_gather_matches_checkpoint(checkpoint, count):
    model_dir, weight, scale = checkpoint
    reader = _DiskEngramRows(model_dir, BASE, ROWS, ROW_BYTES, SCALE_DIM)
    rng = np.random.default_rng(count)
    rows = np.sort(rng.choice(ROWS, count, replace=False)).astype(np.int64)
    # Larger outputs than `count`, as the staging buffers are.
    out_w = np.zeros((count + 5, ROW_BYTES), np.uint8)
    out_s = np.zeros((count + 5, SCALE_DIM), np.uint8)
    reader.gather(rows, out_w, out_s)
    assert (out_w[:count] == weight[rows]).all()
    assert (out_s[:count] == scale[rows]).all()
    assert not out_w[count:].any() and not out_s[count:].any()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"row_bytes": 64},
        {"min_rows": ROWS + 1},
        {"base": "layers.2.engram.embed"},
    ],
)
def test_rejects_mismatched_checkpoint(checkpoint, kwargs):
    model_dir = checkpoint[0]
    args = {
        "base": BASE,
        "min_rows": ROWS,
        "row_bytes": ROW_BYTES,
        "scale_dim": SCALE_DIM,
    } | kwargs
    with pytest.raises(ValueError, match="Engram disk offload"):
        _DiskEngramRows(
            model_dir,
            args["base"],
            args["min_rows"],
            args["row_bytes"],
            args["scale_dim"],
        )
