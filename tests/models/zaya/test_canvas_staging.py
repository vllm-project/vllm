# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA's one-launch decode canvas staging against the torch ops of
`_stage_canvas` and `_pack_canvas` it replaces: every output bit-identical."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")

MASK, MAX_REQS, COLS = 262143, 256, 4096


def _torch_ops(input_ids, positions, qsl, state, block_table, draft_bt, rows):
    """The decode-only torch path: `_stage_canvas`, then `_pack_canvas`."""
    num_reqs, num_tokens = block_table.shape[0], input_ids.shape[0]
    device = input_ids.device
    starts = qsl[: num_reqs + 1]
    anchors = positions[starts[:num_reqs].clamp(0, num_tokens - 1)]
    draft_bt[:num_reqs] = block_table
    row = torch.arange(num_tokens, device=device, dtype=starts.dtype)
    request = torch.searchsorted(starts[1:], row, right=True)
    packed_starts = starts + rows * torch.arange(num_reqs + 1, device=device)
    canvas_start = packed_starts[:-1]
    canvas_rows = canvas_start[:, None] + torch.arange(rows, device=device)
    canvases_before = (request + 1).clamp(max=num_reqs)
    packed = torch.cat([row + rows * canvases_before, canvas_rows.flatten()])
    sources = torch.empty_like(packed)
    sources[packed] = torch.arange(packed.shape[0], device=device)
    ids = torch.cat([input_ids, input_ids.new_full((num_reqs * rows,), MASK)])
    canvas_pos = anchors[:, None] + torch.arange(1, rows + 1, device=device)
    pos = torch.cat([positions, canvas_pos.flatten()])
    return (
        ids,
        pos,
        anchors,
        (anchors + 1).to(torch.int32),
        state.clone(),
        packed,
        sources,
        canvas_start,
        packed_starts.to(torch.int32),
    )


# (requests, scheduled rows per request, padding rows, canvas rows)
@pytest.mark.parametrize(
    "num_reqs,per_req,pad,rows",
    [(1, 16, 0, 16), (3, 16, 5, 16), (32, 16, 0, 16), (100, 9, 16, 8), (8, 4, 3, 5)],
)
@torch.inference_mode()
def test_stage_canvas_decode_bitwise(num_reqs, per_req, pad, rows):
    from vllm.models.zaya.nvidia.canvas import _stage_canvas_decode

    device = "cuda"
    g = torch.Generator(device=device).manual_seed(num_reqs)
    lens = torch.randint(1, per_req + 1, (num_reqs,), generator=g, device=device)
    qsl = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
    qsl[1:] = lens.cumsum(0)
    num_tokens = int(qsl[-1]) + pad
    input_ids = torch.randint(
        0, MASK, (num_tokens,), generator=g, device=device, dtype=torch.int32
    )
    positions = torch.randint(0, 1 << 16, (num_tokens,), generator=g, device=device)
    state = torch.randint(
        0, 1024, (num_reqs, 2), generator=g, device=device, dtype=torch.int32
    )
    block_table = torch.randint(
        0, 1 << 20, (num_reqs, COLS), generator=g, device=device, dtype=torch.int32
    )
    max_tokens = num_tokens + MAX_REQS * rows

    def buffers():
        def new(n, dtype):
            return torch.full((n,), -7, dtype=dtype, device=device)

        return (
            new(max_tokens, torch.int32),
            new(max_tokens, torch.int64),
            new(MAX_REQS, torch.int64),
            new(MAX_REQS, torch.int32),
            new(MAX_REQS, torch.int32),
            new(max_tokens, torch.int64),
            new(max_tokens, torch.int64),
            new(MAX_REQS, torch.int64),
            new(MAX_REQS + 1, torch.int32),
        )

    draft_bt = torch.zeros(MAX_REQS, COLS, dtype=torch.int32, device=device)
    ref_draft_bt = draft_bt.clone()
    out = _stage_canvas_decode(
        input_ids,
        positions,
        qsl,
        state[:, 0],
        block_table,
        draft_bt,
        buffers(),
        rows,
        MASK,
    )
    ref = _torch_ops(
        input_ids, positions, qsl, state[:, 0], block_table, ref_draft_bt, rows
    )
    torch.accelerator.synchronize()
    for got, want in zip(out, ref):
        assert got.dtype == want.dtype
        assert torch.equal(got, want)
    assert torch.equal(draft_bt, ref_draft_bt)
