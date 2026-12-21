# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.models.inkling.nvidia.ops.sconv import fused_sconv


def _strided_1d(t: torch.Tensor, stride: int) -> torch.Tensor:
    big = torch.zeros(t.shape[0] * stride, dtype=t.dtype, device=t.device)
    big[::stride] = t
    view = big[::stride]
    assert not view.is_contiguous()
    return view


def _short_1d(t: torch.Tensor, length: int) -> torch.Tensor:
    big = torch.zeros(t.shape[0] * 2, dtype=t.dtype, device=t.device)
    big[: t.shape[0]] = t
    view = big[:length]
    assert view.is_contiguous() and view.shape[0] == length < t.shape[0]
    return view


def _inputs(device):
    torch.manual_seed(0)
    T, H, ws, W, N, D, MB, R, NB = 64, 8, 4, 8, 16, 8, 8, 8, 64
    x = torch.rand(T, H * ws, dtype=torch.float16, device=device) * 0.5 + 0.5
    weight = torch.rand(H * ws, W, dtype=torch.float16, device=device) * 0.5 + 0.5
    cache = torch.rand(NB, H, N, D, dtype=torch.float16, device=device) * 0.5 + 0.5
    positions = torch.arange(T, dtype=torch.int64, device=device)
    seq_idx = torch.zeros(T, dtype=torch.int32, device=device)
    seq_idx[32:] = 1
    slot_mapping = torch.arange(T, dtype=torch.int64, device=device)
    query_start = torch.zeros(T, dtype=torch.int32, device=device)
    query_start[32:] = 32
    block_table = (
        torch.arange(R, dtype=torch.int32, device=device)[:, None] * MB
        + torch.arange(MB, dtype=torch.int32, device=device)[None, :]
    ) % NB
    return (
        x,
        weight,
        cache,
        positions,
        block_table,
        seq_idx,
        slot_mapping,
        query_start,
    )


@pytest.mark.parametrize(
    "which", ["positions", "seq_idx", "slot_mapping", "query_start", "block_table"]
)
def test_fused_sconv_rejects_strided_views(which):
    device = "cuda"
    x, weight, cache, positions, block_table, seq_idx, slot_mapping, query_start = (
        _inputs(device)
    )
    args = dict(
        p=positions, si=seq_idx, sm=slot_mapping, qs=query_start, bt=block_table
    )
    key = {
        "positions": "p",
        "seq_idx": "si",
        "slot_mapping": "sm",
        "query_start": "qs",
        "block_table": "bt",
    }[which]
    if which == "block_table":
        big = torch.zeros(
            block_table.shape[0],
            block_table.shape[1] * 2,
            dtype=block_table.dtype,
            device=device,
        )
        big[:, ::2] = block_table
        args[key] = big[:, ::2]
    else:
        args[key] = _strided_1d(args[key], 4)
    assert not args[key].is_contiguous()
    with pytest.raises(AssertionError, match="contiguous"):
        fused_sconv(
            x,
            weight,
            cache,
            args["p"],
            args["bt"],
            args["si"],
            args["sm"],
            args["qs"],
            off_s=4,
            ws=4,
            block_size=16,
        )


@pytest.mark.parametrize(
    "which", ["positions", "seq_idx", "slot_mapping", "query_start"]
)
def test_fused_sconv_rejects_short_metadata(which):
    device = "cuda"
    x, weight, cache, positions, block_table, seq_idx, slot_mapping, query_start = (
        _inputs(device)
    )
    args = dict(p=positions, si=seq_idx, sm=slot_mapping, qs=query_start)
    key = {
        "positions": "p",
        "seq_idx": "si",
        "slot_mapping": "sm",
        "query_start": "qs",
    }[which]
    args[key] = _short_1d(args[key], args[key].shape[0] // 2)
    with pytest.raises(ValueError, match="at least T="):
        fused_sconv(
            x,
            weight,
            cache,
            args["p"],
            block_table,
            args["si"],
            args["sm"],
            args["qs"],
            off_s=4,
            ws=4,
            block_size=16,
        )
