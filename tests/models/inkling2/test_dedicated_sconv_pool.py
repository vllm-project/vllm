# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Inkling2's dedicated BF16 ShortConv ring pool."""

import pytest
import torch

from vllm.models.inkling.nvidia.ops.sconv import (
    sconv_commit_tail,
    sconv_dedicated_metadata,
)
from vllm.models.inkling2.nvidia.ops.sconv import short_conv


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("stream_offset,stream_width", [(0, 128), (256, 288)])
def test_dedicated_sconv_ring_pool_full_chunked_decode_parity(
    stream_offset: int, stream_width: int
) -> None:
    """Full prefill, chunked prefill, and token-by-token decode must match
    bit-for-bit on the dedicated [max_reqs + 1, H, W, D_raw] BF16 ring pool."""
    device = torch.device("cuda")
    torch.manual_seed(42)

    num_heads = 8
    d_raw = 832
    ring_n = 4
    dim = num_heads * stream_width
    max_reqs = 8

    # Two requests of lengths that exercise ring wrap-around & odd chunk boundaries.
    lens = [19, 13]
    total_tokens = sum(lens)
    x_full = torch.randn(total_tokens, dim, dtype=torch.bfloat16, device=device)
    w = torch.randn(dim, ring_n, dtype=torch.bfloat16, device=device) * 0.25

    def _run_step(
        x_step: torch.Tensor,
        positions: torch.Tensor,
        qsl: torch.Tensor,
        idx_map: torch.Tensor,
        cache: torch.Tensor,
        inline_write: bool,
        pad_to: int = 0,
    ) -> torch.Tensor:
        num_reqs = int(idx_map.numel())
        num_actual = int(x_step.shape[0])
        num_padded = max(num_actual, pad_to)
        if num_padded > num_actual:
            x_in = torch.zeros(
                num_padded, dim, dtype=torch.bfloat16, device=device
            )
            x_in[:num_actual] = x_step
            pos_in = torch.zeros(num_padded, dtype=torch.int64, device=device)
            pos_in[:num_actual] = positions
        else:
            x_in = x_step
            pos_in = positions

        bt = torch.zeros((num_reqs, 1), dtype=torch.int32, device=device)
        sm = torch.full((num_padded,), -1, dtype=torch.int64, device=device)
        si = torch.zeros(num_padded, dtype=torch.int32, device=device)
        qs = torch.zeros(num_padded, dtype=torch.int32, device=device)

        sconv_dedicated_metadata(
            qsl,
            idx_map,
            pos_in,
            bt.view(-1),
            sm,
            si,
            qs,
            num_reqs,
            num_actual,
            num_padded,
            block_size=ring_n,
            inline_write=inline_write,
        )
        out = short_conv(
            x_in,
            w,
            cache,
            pos_in,
            bt,
            si,
            sm,
            qs,
            stream_offset,
            stream_width,
        )
        if not inline_write:
            sconv_commit_tail(
                x_in,
                pos_in,
                qsl,
                idx_map,
                cache,
                num_reqs,
                stream_offset,
                stream_width,
            )
        return out[:num_actual]

    # 1. Full prefill in one shot
    cache_full = torch.zeros(
        (max_reqs + 1, num_heads, ring_n, d_raw),
        dtype=torch.bfloat16,
        device=device,
    )
    qsl_full = torch.tensor([0, lens[0], total_tokens], dtype=torch.int32, device=device)
    idx_full = torch.tensor([2, 5], dtype=torch.int32, device=device)
    pos_full = torch.cat(
        [torch.arange(l, dtype=torch.int64, device=device) for l in lens]
    )
    out_full = _run_step(
        x_full, pos_full, qsl_full, idx_full, cache_full, inline_write=False
    )

    # 2. Chunked prefill (mixed chunk sizes: 5, 2, 1, 7, rest) + CUDA graph padding
    cache_chunk = torch.zeros_like(cache_full)
    req_slices = [x_full[: lens[0]], x_full[lens[0] :]]
    req_pos = [0, 0]
    chunk_outs: list[list[torch.Tensor]] = [[], []]
    for step_chunks in [(5, 3), (2, 4), (1, 1), (7, 5), (4, 0)]:
        xs, poss, qsls, idxs, active_r = [], [], [0], [], []
        for r_i, c_len in enumerate(step_chunks):
            if c_len <= 0 or req_pos[r_i] >= lens[r_i]:
                continue
            p0 = req_pos[r_i]
            p1 = min(p0 + c_len, lens[r_i])
            xs.append(req_slices[r_i][p0:p1])
            poss.append(torch.arange(p0, p1, dtype=torch.int64, device=device))
            qsls.append(qsls[-1] + (p1 - p0))
            idxs.append(int(idx_full[r_i]))
            active_r.append((r_i, p1 - p0))
            req_pos[r_i] = p1
        if not xs:
            continue
        max_q = max(n for _, n in active_r)
        out_c = _run_step(
            torch.cat(xs, dim=0),
            torch.cat(poss, dim=0),
            torch.tensor(qsls, dtype=torch.int32, device=device),
            torch.tensor(idxs, dtype=torch.int32, device=device),
            cache_chunk,
            inline_write=(max_q == 1),
            pad_to=qsls[-1] + 4,
        )
        off = 0
        for r_i, n in active_r:
            chunk_outs[r_i].append(out_c[off : off + n])
            off += n
    out_chunk = torch.cat([torch.cat(c, dim=0) for c in chunk_outs], dim=0)

    # 3. Token-by-token pure decode (exercises IS_DECODE=True fast path)
    cache_dec = torch.zeros_like(cache_full)
    dec_outs: list[list[torch.Tensor]] = [[], []]
    for t in range(max(lens)):
        xs, poss, idxs, active_r = [], [], [], []
        for r_i in range(2):
            if t < lens[r_i]:
                xs.append(req_slices[r_i][t : t + 1])
                poss.append(torch.tensor([t], dtype=torch.int64, device=device))
                idxs.append(int(idx_full[r_i]))
                active_r.append(r_i)
        qsl_d = torch.arange(len(active_r) + 1, dtype=torch.int32, device=device)
        out_d = _run_step(
            torch.cat(xs, dim=0),
            torch.cat(poss, dim=0),
            qsl_d,
            torch.tensor(idxs, dtype=torch.int32, device=device),
            cache_dec,
            inline_write=True,
            pad_to=len(active_r) + 2,
        )
        for j, r_i in enumerate(active_r):
            dec_outs[r_i].append(out_d[j : j + 1])
    out_dec = torch.cat([torch.cat(d, dim=0) for d in dec_outs], dim=0)

    assert torch.equal(out_full, out_chunk)
    assert torch.equal(out_full, out_dec)
    # Final active ring slots (for the last W-1=3 positions) must also match.
    for r_i, l in enumerate(lens):
        slot = int(idx_full[r_i]) + 1
        for p in range(max(0, l - 3), l):
            ring = p & (ring_n - 1)
            sl = slice(stream_offset, stream_offset + stream_width)
            assert torch.equal(
                cache_full[slot, :, ring, sl], cache_chunk[slot, :, ring, sl]
            )
            assert torch.equal(
                cache_full[slot, :, ring, sl], cache_dec[slot, :, ring, sl]
            )
