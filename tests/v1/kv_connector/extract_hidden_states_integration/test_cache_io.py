# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tensor tests for the hidden-state KV cache read/write paths."""

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (  # noqa: E501
    extract_from_kv_cache,
)
from vllm.model_executor.models.extract_hidden_states import basic_cache

NUM_BLOCKS = 9
NUM_HEADS = 6
BLOCK_SIZE = 16
HEAD_SIZE = 32


def _slots() -> torch.Tensor:
    # Unique slots: each token owns one cache slot. Repeated slots (only
    # possible for padding, which targets the unused null block) have no
    # defined winner in either indexing form.
    torch.manual_seed(0)
    return torch.randperm(NUM_BLOCKS * BLOCK_SIZE)[:37]


def _reference_gather(kv_cache: torch.Tensor, slot_mapping: torch.Tensor):
    block_size = kv_cache.shape[2]
    return kv_cache[slot_mapping // block_size, :, slot_mapping % block_size]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_extract_from_kv_cache_matches_nested_indexing(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    kv_cache = torch.randn(NUM_BLOCKS, NUM_HEADS, BLOCK_SIZE, HEAD_SIZE, dtype=dtype)
    slot_mapping = _slots()

    got = extract_from_kv_cache(kv_cache, slot_mapping, len(slot_mapping))

    torch.testing.assert_close(
        got, _reference_gather(kv_cache, slot_mapping), rtol=0, atol=0
    )


def test_extract_from_kv_cache_truncates_to_num_tokens() -> None:
    kv_cache = torch.randn(NUM_BLOCKS, NUM_HEADS, BLOCK_SIZE, HEAD_SIZE)
    slot_mapping = _slots()

    got = extract_from_kv_cache(kv_cache, slot_mapping, 30)

    expected = _reference_gather(kv_cache, slot_mapping)[:30]
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_extract_from_kv_cache_non_contiguous_fallback() -> None:
    padded = torch.randn(NUM_BLOCKS, NUM_HEADS, BLOCK_SIZE, HEAD_SIZE * 2)
    kv_cache = padded[..., :HEAD_SIZE]
    assert not kv_cache.is_contiguous()
    slot_mapping = _slots()

    got = extract_from_kv_cache(kv_cache, slot_mapping, len(slot_mapping))

    torch.testing.assert_close(
        got, _reference_gather(kv_cache, slot_mapping), rtol=0, atol=0
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_basic_cache_matches_nested_indexing(dtype: torch.dtype) -> None:
    torch.manual_seed(1)
    to_cache = torch.randn(37, NUM_HEADS, HEAD_SIZE, dtype=dtype)
    kv_cache = torch.zeros(NUM_BLOCKS, NUM_HEADS, BLOCK_SIZE, HEAD_SIZE, dtype=dtype)
    slot_mapping = _slots()

    basic_cache(to_cache, kv_cache, slot_mapping)

    reference = torch.zeros_like(kv_cache)
    block_size = kv_cache.shape[2]
    reference[slot_mapping // block_size, :, slot_mapping % block_size] = to_cache
    torch.testing.assert_close(kv_cache, reference, rtol=0, atol=0)


def test_basic_cache_padding_slots_use_null_block() -> None:
    to_cache = torch.randn(3, NUM_HEADS, HEAD_SIZE)
    kv_cache = torch.zeros(NUM_BLOCKS, NUM_HEADS, BLOCK_SIZE, HEAD_SIZE)
    slot_mapping = torch.tensor([-1, 5, 7])

    basic_cache(to_cache, kv_cache, slot_mapping)

    reference = torch.zeros_like(kv_cache)
    block_size = kv_cache.shape[2]
    nulled = slot_mapping.clamp_min(0)
    reference[nulled // block_size, :, nulled % block_size] = to_cache
    torch.testing.assert_close(kv_cache, reference, rtol=0, atol=0)


def test_basic_cache_non_contiguous_fallback() -> None:
    padded = torch.zeros(NUM_BLOCKS, NUM_HEADS, BLOCK_SIZE, HEAD_SIZE * 2)
    kv_cache = padded[..., :HEAD_SIZE]
    assert not kv_cache.is_contiguous()
    to_cache = torch.randn(37, NUM_HEADS, HEAD_SIZE)
    slot_mapping = _slots()

    basic_cache(to_cache, kv_cache, slot_mapping)

    reference = torch.zeros_like(kv_cache)
    block_size = kv_cache.shape[2]
    reference[slot_mapping // block_size, :, slot_mapping % block_size] = to_cache
    torch.testing.assert_close(kv_cache, reference, rtol=0, atol=0)
