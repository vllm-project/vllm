# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Octave prefill sizes `starts` from the served request count.

query_start_loc is preallocated for graph slots, so on a padded step it is
longer than the number of requests being served. Deriving the count from it
left `starts` longer than `requests + 1`, and the kernel rejects that by
printing the length it wanted, which on a padded step matches no model
dimension. These tests drive the real `_prefill` with the kernel mocked.
"""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm.v1.attention.backends import rocm_octave_attn as octave


def _prefill(
    num_slots: int, num_real: int, num_decodes: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the real `_prefill` and return the starts and lengths it passed."""
    seen: dict[str, torch.Tensor] = {}
    op = lambda out, q, k, v, c, t, starts, lengths, *a: seen.update(
        starts=starts, lengths=lengths
    )
    md = SimpleNamespace(
        query_start_loc=torch.arange(num_slots + 1, dtype=torch.int32),
        seq_lens=torch.full((num_real,), 4, dtype=torch.int32),
        block_table=torch.zeros((num_slots, 1), dtype=torch.int32),
        num_decodes=num_decodes,
        num_decode_tokens=num_decodes,
        num_actual_tokens=4,
        max_query_len=4,
    )
    backend = object.__new__(octave.RocmOctaveAttentionImpl)
    backend.fmt = SimpleNamespace(compact=False, kernel_code=0)
    backend.scale = 1.0
    z = lambda *shape, dt: torch.zeros(shape, dtype=dt)
    with (
        mock.patch.object(
            octave.RocmOctaveAttentionImpl,
            "_signs",
            lambda self, device: (torch.zeros(4, dtype=torch.int32),) * 2,
        ),
        mock.patch.object(
            octave.torch,
            "ops",
            SimpleNamespace(
                _C=SimpleNamespace(octave_prefill=op, octave_rotate=lambda *a: None)
            ),
        ),
    ):
        backend._prefill(
            z(4, 2, 16, dt=torch.float32),
            z(4, 2, 16, dt=torch.float16),
            z(4, 2, 16, dt=torch.float16),
            z(4, 2, 16, dt=torch.float16),
            z(1, 2, 4, 128, dt=torch.uint8),
            md,
        )
    return seen["starts"], seen["lengths"]


@pytest.mark.parametrize(
    "num_slots,num_real,num_decodes",
    [
        (88, 2, 0),  # heavily padded graph step
        (2, 2, 0),  # no padding
        (88, 88, 0),  # full graph step
        (88, 2, 1),  # padded, with the decode boundary skipped
    ],
)
def test_starts_is_lengths_plus_one(num_slots, num_real, num_decodes):
    starts, lengths = _prefill(num_slots, num_real, num_decodes)
    assert lengths.numel() == num_real - num_decodes
    assert starts.numel() == lengths.numel() + 1
