# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_filter_and_convert_dcp_index,
)

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Triton kernel needs a GPU"
)


@pytest.mark.parametrize(
    "block_size,interleave,dcp",
    [(1, 4, 8), (2, 4, 4), (4, 4, 8), (16, 4, 8), (4, 1, 8), (1, 1, 8)],
)
def test_dcp_index_owner_and_local_slot(block_size, interleave, dcp):
    """Kernel block sizes smaller than the interleave (sparse MLA's flat
    1-token blocks) must map each token to its owner rank's dense slot."""
    torch.manual_seed(0)
    reqs, topk, max_len, tokens = 3, 256, 5000, 7
    stride = block_size + (3 if block_size > 1 else 0)
    num_blocks = -(-(-(-max_len // (interleave * dcp)) * interleave) // block_size)
    table = (
        torch.randperm(reqs * num_blocks * 2, device="cuda")[: reqs * num_blocks]
        .view(reqs, num_blocks)
        .int()
    )
    req = torch.randint(0, reqs, (tokens,), device="cuda", dtype=torch.int32)
    tok = torch.randint(0, max_len, (tokens, topk), device="cuda", dtype=torch.int32)
    tok[:, :5] = -1
    t = tok.long()
    local = t // (interleave * dcp) * interleave + t % interleave
    page = (local // block_size).clamp(0, num_blocks - 1)
    slot = table.long()[req.long()[:, None], page] * stride + local % block_size
    for rank in range(dcp):
        out = triton_filter_and_convert_dcp_index(
            req,
            table,
            tok,
            dcp,
            rank,
            interleave,
            BLOCK_SIZE=block_size,
            BLOCK_STRIDE_ROWS=stride,
            NUM_TOPK_TOKENS=topk,
            compact_valid_to_front=False,
        )
        owned = (t >= 0) & (t // interleave % dcp == rank)
        torch.testing.assert_close(out.long(), torch.where(owned, slot, -1))
