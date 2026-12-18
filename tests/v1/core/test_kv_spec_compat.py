# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV-spec compatibility helpers (Track B prerequisite series).

These pin the contract of the compatibility helpers that let branches written
against the pre-flush KV-spec generation be ported onto the publication base
without changing Mamba alignment/checkpoint behavior. They are helper-level
tests: they do not establish hybrid/GDN recovery on a model.
"""

import pytest

from vllm.v1.kv_cache_interface import (
    get_mamba_prefill_checkpoint_position,
    get_reusable_prefix_length,
    is_mamba_prefill_checkpoint_valid,
)

pytestmark = pytest.mark.cpu_test


def _retired_checkpoint_position(
    num_tokens: int,
    hash_block_size: int,
    drop_eagle_block: bool,
    num_hash_lookahead_tokens: int,
) -> int:
    """The retired upstream formula, kept here as the migration oracle."""
    proof_limit = (
        num_tokens
        if drop_eagle_block
        else num_tokens - max(1, num_hash_lookahead_tokens)
    )
    checkpoint_position = proof_limit // hash_block_size * hash_block_size
    if drop_eagle_block:
        checkpoint_position -= hash_block_size
    return max(checkpoint_position, 0)


@pytest.mark.parametrize(
    ("num_tokens", "hash_block_size", "lookahead", "drop_eagle_block"),
    [
        (0, 8, 0, False),
        (1, 8, 0, False),
        (3, 8, 16, False),  # lookahead above the prompt
        (100, 8, 0, False),
        (100, 8, 8, False),
        (127, 16, 3, False),
        (128, 16, 0, False),  # exactly one hash block
        (128, 16, 0, True),
        (129, 16, 0, True),
        (1600, 128, 3, True),
        (4096, 16, 15, False),
        (32768, 1600, 64, True),
    ],
)
def test_compat_helper_matches_the_retired_formula(
    num_tokens: int,
    hash_block_size: int,
    lookahead: int,
    drop_eagle_block: bool,
):
    position = get_mamba_prefill_checkpoint_position(
        num_tokens, hash_block_size, drop_eagle_block, lookahead
    )
    assert position == _retired_checkpoint_position(
        num_tokens, hash_block_size, drop_eagle_block, lookahead
    )
    # The position is a real Mamba checkpoint boundary: non-negative, on the
    # hash-block grid, never past the prompt.
    assert 0 <= position <= num_tokens
    assert position % hash_block_size == 0


def test_compat_helper_forms_are_the_base_primitive():
    """Without the retired EAGLE drop the helper is the base lookahead form;
    with it, the retired drop is one hash block of lookahead on the base."""
    for num_tokens in (0, 1, 100, 128, 129, 1600, 4096):
        for hash_block_size in (1, 8, 16, 128, 1600):
            for lookahead in (0, 1, 3, 64, 1600):
                assert get_mamba_prefill_checkpoint_position(
                    num_tokens, hash_block_size, False, lookahead
                ) == get_reusable_prefix_length(
                    num_tokens, lookahead, alignment_tokens=hash_block_size
                )
                assert get_mamba_prefill_checkpoint_position(
                    num_tokens, hash_block_size, True, lookahead
                ) == get_reusable_prefix_length(
                    num_tokens, hash_block_size, alignment_tokens=hash_block_size
                )


@pytest.mark.parametrize(
    ("lookahead", "expected_checkpoint", "expected_valid"),
    [
        # Mirrors tests/v1/core/test_mamba_align_chunk_split.py: a checkpoint on
        # the hash grid at 96 is a valid 16-token-aligned checkpoint in
        # (0, 100); the unaligned 88 is rejected by the validity gate.
        (0, 96, True),
        (8, 88, False),
    ],
)
def test_compat_checkpoint_feeds_the_mamba_validity_gate(
    lookahead: int, expected_checkpoint: int, expected_valid: bool
):
    checkpoint_position = get_mamba_prefill_checkpoint_position(
        100, 8, False, lookahead
    )
    assert checkpoint_position == expected_checkpoint
    assert (
        is_mamba_prefill_checkpoint_valid(
            query_start=0,
            query_end=100,
            checkpoint_position=checkpoint_position,
            hash_block_size=8,
            mamba_block_size=64,
            checkpoint_alignment=16,
        )
        is expected_valid
    )
