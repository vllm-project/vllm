# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from contextlib import closing

import numpy as np
import pytest
from safetensors.numpy import load, save

from tests.distributed.aux_output_connector.utils import DictObjectStore
from vllm.distributed.aux_output_connector._codec import (
    AuxObjectCorrupted,
    _fast_safetensors_load,
    _load,
    _serialize_object,
    _serialize_object_to_slice,
)
from vllm.distributed.aux_output_connector.object_store import (
    AuxObjectWriter,
    read_aux_spans,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]
_OPT_IN = {"indexer_topk_compression": "delta_bitpack"}


def _roundtrip(indices, **kwargs):
    fields = {"indexer_topk": indices}
    raw = _serialize_object(fields, {}, **kwargs)
    packed = _serialize_object(fields, _OPT_IN, **kwargs)
    decoded, meta = _load("test", packed)
    np.testing.assert_array_equal(decoded["indexer_topk"], indices, strict=True)
    assert len(packed) <= len(raw)
    return raw, packed, meta


@pytest.mark.parametrize("layers", [1, 64])
@pytest.mark.parametrize("topk", [16, 64, 256, 2048])
def test_roundtrip_preserves_rank_order_duplicates_and_padding(layers, topk):
    rng = np.random.default_rng(42)
    indices = rng.integers(0, 2**21, (layers, 5, topk), dtype=np.int32)
    indices[:, 0] = -1
    indices[:, 1, -5:] = -1
    indices[:, 2, 3] = indices[:, 2, 0]
    indices[:, 3, ::3] = -1
    indices[:, 4, :2] = [0, 2**21]
    _roundtrip(indices[..., ::-1])


def test_empty_tokens_and_unprofitable_layers_remain_raw():
    for indices in (
        np.empty((64, 0, 2048), dtype=np.int32),
        np.full((1, 3, 64), 2**31 - 1, dtype=np.int32),
        np.full((1, 1, 16), -1, dtype=np.int32),
    ):
        raw, packed, _ = _roundtrip(indices)
        assert raw == packed


def test_identical_disjoint_and_shifted_layers():
    base = np.tile(np.arange(512, dtype=np.int32) * 64, (4, 1))
    shifted = base.copy()
    shifted[:, :-1] = base[:, 1:]
    shifted[:, -1] = -1
    disjoint = base + 1
    indices = np.stack((base, base, shifted, disjoint, disjoint[:, ::-1]))
    raw, packed, meta = _roundtrip(indices)
    assert load(raw)["indexer_topk"].dtype == np.int32
    assert load(packed)["indexer_topk"].dtype == np.uint8
    layout = json.loads(meta["indexer_topk_codec"])
    assert layout["encoding"] == "indexer_topk_delta_bitpack"
    assert layout["codec_version"] == 1
    assert layout["shape"] == list(indices.shape)
    assert layout["dtype"] == "int32"
    assert layout["modes"] == ["gap", "copy", "set", "gap", "plain"]
    assert layout["bit_widths"] == [7, 0, 0, 7, 15]


def _overlapping_indices(overlap):
    rng = np.random.default_rng(45221)
    context, k = 128 * 1024, 2048
    keep = round(k * overlap)
    indices = np.empty((64, 4, k), dtype=np.int32)
    for row in indices[0]:
        row[:] = rng.choice(context, k, replace=False)
    indices[0].sort()
    for prev, layer in zip(indices[:-1], indices[1:], strict=True):
        for old, row in zip(prev, layer, strict=True):
            candidates = rng.choice(context, 2 * k, replace=False)
            fresh = candidates[~np.isin(candidates, old)]
            row[:keep] = rng.choice(old, keep, replace=False)
            row[keep:] = fresh[: k - keep]
        layer.sort()
    return indices


@pytest.mark.parametrize(("overlap", "minimum"), [(0.60, 3), (0.75, 4), (0.85, 5)])
def test_overlap_compression_ratio(overlap, minimum):
    indices = _overlapping_indices(overlap)
    raw, packed, meta = _roundtrip(indices, checksum_algo="crc32")
    assert len(raw) >= minimum * len(packed)
    assert "set" in json.loads(meta["indexer_topk_codec"])["modes"]


@pytest.mark.parametrize("algo", ["crc32", "xxh3_64"])
def test_checksum_covers_packed_payload_and_metadata(algo):
    if algo == "xxh3_64":
        pytest.importorskip("xxhash")
    indices = np.full((4, 9, 256), -1, np.int32)
    indices[0, 0, 0] = 2**31 - 1
    raw, packed, meta = _roundtrip(indices, checksum_algo=algo)
    assert algo in meta and "indexer_topk_codec" in meta
    for data in (raw, packed):
        with pytest.raises(AuxObjectCorrupted, match="does not match its checksum"):
            _load("bad", data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(AuxObjectCorrupted, match="does not match its checksum"):
        _load("bad", packed.replace(b"delta_bitpack", b"delta_bitpAck"))


def test_legacy_raw_and_mixed_field_slab():
    indices = np.arange(3 * 5 * 257, dtype=np.int32).reshape(3, 5, 257)
    fields = {"scores": np.arange(5, dtype=np.float32), "indexer_topk": indices}
    for data in (save(fields), _serialize_object(fields, {})):
        decoded, meta = _load("legacy", data)
        assert "indexer_topk_codec" not in meta
        np.testing.assert_array_equal(decoded["indexer_topk"], indices, strict=True)
        assert not decoded["indexer_topk"].flags.writeable

    data = _serialize_object(fields, _OPT_IN)
    slab = np.empty(len(data), dtype=np.uint8)
    assert _serialize_object_to_slice(fields, _OPT_IN, slab[:-1]) is None
    assert _serialize_object_to_slice(fields, _OPT_IN, slab) == len(data)
    assert slab.tobytes() == data
    decoded, meta = _load("slab", memoryview(slab))
    assert "indexer_topk_codec" in meta
    for name in fields:
        np.testing.assert_array_equal(decoded[name], fields[name], strict=True)


def test_writer_preserves_token_major_spans():
    store = DictObjectStore()
    indices = np.arange(7 * 257, dtype=np.int32).reshape(7, 1, 257) * 64
    indices = np.broadcast_to(indices, (7, 12, 257)).copy()
    indices[:, 1::2, 0] += 1
    tokens = np.arange(7, dtype=np.int32)
    fields = {"indexer_topk": indices, "token_ids": tokens}
    meta = {**_OPT_IN, "indexer_topk_layer_axis": "1", "start": "20"}
    with closing(AuxObjectWriter(store, timeout_s=5)) as writer:
        writer.put([("key", fields, meta)])
        writer.flush(timeout_s=5)
    wire, header = _fast_safetensors_load(store.objects["key"])
    assert wire["indexer_topk"].dtype == np.uint8
    assert json.loads(header["indexer_topk_codec"])["layer_axis"] == 1
    rows, tids, positions = read_aux_spans(store, [("key", 21, 26)], "indexer_topk")
    np.testing.assert_array_equal(rows, indices[1:6], strict=True)
    np.testing.assert_array_equal(tids, tokens[1:6])
    np.testing.assert_array_equal(positions, np.arange(21, 26))


@pytest.mark.parametrize(
    "invalid",
    [
        {"codec_version": 2},
        {"bit_widths": [33]},
        {"shape": [1, 2**40, 16]},
        {"modes": ["set"]},
        {"dtype": "int64"},
    ],
)
def test_malformed_layout_fails_closed_without_software_checksum(invalid):
    indices = np.arange(2048, dtype=np.int32).reshape(1, 8, 256)
    _, packed, _ = _roundtrip(indices, checksum_algo="none")
    fields, meta = _fast_safetensors_load(packed)
    layout = json.loads(meta["indexer_topk_codec"])
    meta["indexer_topk_codec"] = json.dumps({**layout, **invalid})
    with pytest.raises(AuxObjectCorrupted):
        _load("bad", save(fields, metadata=meta))


@pytest.mark.parametrize("cut", [-1, 1])
def test_rejects_inconsistent_packed_length_without_checksum(cut):
    indices = np.arange(5000, dtype=np.int32).reshape(2, 5, 500)
    _, packed, _ = _roundtrip(indices, checksum_algo="none")
    fields, meta = _fast_safetensors_load(packed)
    data = fields["indexer_topk"]
    fields["indexer_topk"] = data[:-1] if cut < 0 else np.append(data, np.uint8(0))
    with pytest.raises(AuxObjectCorrupted):
        _load("bad", save(fields, metadata=meta))
