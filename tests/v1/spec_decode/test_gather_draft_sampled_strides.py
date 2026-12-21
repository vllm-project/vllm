# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stride handling for the tensor arguments of gather_draft_sampled."""

import os

import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled

_GATHER_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
requires_triton = pytest.mark.skipif(
    not (torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"),
    reason="requires CUDA or TRITON_INTERPRET=1",
)


def _strided_view(values: torch.Tensor, sentinel: int) -> torch.Tensor:
    """Return a stride-2 view with the same logical values as `values`."""
    backing = torch.full(
        (values.numel() * 2,),
        sentinel,
        dtype=values.dtype,
        device=values.device,
    )
    view = backing[::2]
    view.copy_(values)
    assert view.stride(0) == 2
    assert torch.equal(view, values)
    return view


@requires_triton
@pytest.mark.parametrize(
    "strided_arg",
    [
        "input_ids",
        "positions",
        "logits_indices",
        "expanded_idx_mapping",
        "expanded_local_pos",
        "prefill_len",
        "num_drafts",
    ],
)
def test_gather_draft_sampled_strided_arguments_match_contiguous(strided_arg):
    """A stride-2 view must behave like the contiguous tensor with the same
    logical values for every tensor argument of gather_draft_sampled."""
    device = _GATHER_DEVICE
    num_logits = 8
    args = {
        "input_ids": torch.arange(
            100, 100 + num_logits, dtype=torch.int32, device=device
        ),
        "positions": torch.arange(
            50, 50 + num_logits, dtype=torch.int64, device=device
        ),
        "logits_indices": torch.arange(
            num_logits, dtype=torch.int64, device=device
        ),
        "expanded_idx_mapping": torch.zeros(
            num_logits, dtype=torch.int64, device=device
        ),
        "expanded_local_pos": torch.zeros(
            num_logits, dtype=torch.int32, device=device
        ),
        "prefill_len": torch.full(
            (1,), 100, dtype=torch.int32, device=device
        ),
    }
    if strided_arg == "expanded_idx_mapping":
        # Row 0 requests state 0 (prefill_len=100, placeholder gate open for
        # local_pos > 0); the stride-2 backing cells hold state 1 instead.
        args["expanded_local_pos"] = torch.tensor(
            [0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.int32, device=device
        )
        args["prefill_len"] = torch.tensor(
            [100, 0], dtype=torch.int32, device=device
        )
    elif strided_arg == "prefill_len":
        # Every row requests state 1 (prefill_len=100); the contiguous backing
        # cell for index 0 differs, while the stride-2 read hits it at offset 1.
        args["expanded_idx_mapping"] = torch.ones(
            num_logits, dtype=torch.int64, device=device
        )
        args["expanded_local_pos"] = torch.tensor(
            [0, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int32, device=device
        )
        args["prefill_len"] = torch.tensor(
            [0, 100], dtype=torch.int32, device=device
        )
    elif strided_arg == "num_drafts":
        args["expanded_idx_mapping"] = torch.ones(
            num_logits, dtype=torch.int64, device=device
        )
        args["expanded_local_pos"] = torch.tensor(
            [0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.int32, device=device
        )
        args["prefill_len"] = torch.zeros(2, dtype=torch.int32, device=device)
        args["num_drafts"] = torch.full(
            (2,), 100, dtype=torch.int32, device=device
        )

    expected_tokens, expected_pos = gather_draft_sampled(**args)

    sentinels = {
        "input_ids": 999,
        "positions": 999,
        "logits_indices": 7,
        "expanded_idx_mapping": 1,
        "expanded_local_pos": 1,
        "prefill_len": 0,
        "num_drafts": 0,
    }
    strided = dict(args)
    strided[strided_arg] = _strided_view(args[strided_arg], sentinels[strided_arg])

    actual_tokens, actual_pos = gather_draft_sampled(**strided)

    assert actual_tokens.tolist() == expected_tokens.tolist()
    assert actual_pos.tolist() == expected_pos.tolist()
