# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools

import pytest
import torch

from vllm.distributed.aux_output_connector.routed_experts_codec import (
    EliasFanoFormat,
    decode_reference,
    encode_reference,
)


def _ids(num_tokens, num_layers, topk, num_experts, seed, missing=0.1, dupes=False):
    gen = torch.Generator().manual_seed(seed)
    if dupes:
        ids = torch.randint(
            0, num_experts, (num_tokens, num_layers, topk), generator=gen
        )
    else:
        ids = torch.rand(num_tokens, num_layers, num_experts, generator=gen)
        ids = ids.argsort(-1)[..., :topk]
    ids[torch.rand(num_tokens, num_layers, generator=gen) < missing] = -1
    return ids


def _expected(ids, num_experts):
    valid = ((ids >= 0) & (ids < num_experts)).all(-1, keepdim=True)
    return torch.where(valid, ids.sort(-1).values, torch.full_like(ids, -1)).long()


def test_512_experts_top10_layout():
    fmt = EliasFanoFormat.create(512, 10)
    assert (fmt.low_bits, fmt.high_bits, fmt.row_bits, fmt.row_bytes) == (5, 26, 76, 10)
    assert fmt.record_bytes(36) == 360
    empty = encode_reference(torch.zeros(0, 36, 10, dtype=torch.long), fmt)
    assert empty.shape == (0, 360)
    assert decode_reference(empty, fmt, 36).shape == (0, 36, 10)


@pytest.mark.parametrize(
    "num_experts,topk,num_layers",
    [
        (512, 10, 36),
        (516, 10, 3),
        (64, 8, 4),
        (8, 8, 3),
        (9, 8, 2),
        (2, 1, 5),
        (1, 1, 1),
        (256, 22, 7),
        (65536, 3, 2),
        (300, 16, 2),
        (128, 1, 3),
        (512, 22, 4),
        (1000, 20, 2),
        (256, 64, 2),
    ],
)
def test_roundtrip(num_experts, topk, num_layers):
    fmt = EliasFanoFormat.create(num_experts, topk)
    ids = _ids(129, num_layers, topk, num_experts, seed=num_experts + topk)
    records = encode_reference(ids, fmt)
    assert records.dtype == torch.uint8
    assert records.shape == (129, fmt.record_bytes(num_layers))
    assert torch.equal(
        decode_reference(records, fmt, num_layers), _expected(ids, num_experts)
    )


def test_duplicates_roundtrip_as_multiset():
    fmt = EliasFanoFormat.create(40, 6)
    ids = _ids(100, 3, 6, 40, seed=1, dupes=True)
    assert torch.equal(
        decode_reference(encode_reference(ids, fmt), fmt, 3), _expected(ids, 40)
    )


def test_every_combination_of_a_small_set():
    fmt = EliasFanoFormat.create(7, 3)
    rows = torch.tensor(list(itertools.combinations(range(7), 3)))
    decoded = decode_reference(encode_reference(rows[:, None].flip(-1), fmt), fmt, 1)
    assert torch.equal(decoded[:, 0], rows)


@pytest.mark.parametrize("row", [[-1, -1, -1], [-1, 3, 4], [0, 512, 1], [-2, 1, 2]])
def test_invalid_rows_encode_as_missing(row):
    fmt = EliasFanoFormat.create(512, 3)
    records = encode_reference(torch.tensor([[row, [1, 2, 3]]]), fmt)
    assert not records[0, : fmt.row_bytes].any()
    assert torch.equal(
        decode_reference(records, fmt, 2), torch.tensor([[[-1, -1, -1], [1, 2, 3]]])
    )


@pytest.mark.parametrize("byte,mask", [(0, 0x01), (9, 0x80), (3, 0xFF)])
def test_decode_rejects_malformed_records(byte, mask):
    fmt = EliasFanoFormat.create(512, 10)
    records = encode_reference(_ids(20, 36, 10, 512, seed=3, missing=0.0), fmt)
    records[5, byte] ^= mask
    with pytest.raises(ValueError):
        decode_reference(records, fmt, 36)


def test_rejects_rows_over_256_bits():
    assert EliasFanoFormat.create(256, 64).row_bits == 256
    with pytest.raises(ValueError):
        EliasFanoFormat.create(1024, 40)
