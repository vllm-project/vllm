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


def _strided_cols(t: torch.Tensor, stride: int) -> torch.Tensor:
    big = torch.zeros(
        t.shape[0], t.shape[1] * stride, dtype=t.dtype, device=t.device
    )
    big[:, ::stride] = t
    view = big[:, ::stride]
    assert not view.is_contiguous()
    return view


@pytest.mark.parametrize(
    "which", ["positions", "seq_idx", "slot_mapping", "query_start", "block_table"]
)
def test_fused_sconv_strided_index_tensors(which):
    torch.manual_seed(0)
    T, H, ws, W, N, D, MB, R, NB = 64, 8, 4, 8, 16, 8, 8, 8, 64
    device = "cuda"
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
    kw = dict(off_s=4, ws=ws, block_size=N)

    def run(p=positions, si=seq_idx, sm=slot_mapping, qs=query_start, bt=block_table):
        c = cache.clone()
        out = fused_sconv(x, weight, c, p, bt, si, sm, qs, **kw)
        return out, c

    control, control_cache = run()
    args = dict(p=positions, si=seq_idx, sm=slot_mapping, qs=query_start, bt=block_table)
    key = {
        "positions": "p",
        "seq_idx": "si",
        "slot_mapping": "sm",
        "query_start": "qs",
        "block_table": "bt",
    }[which]
    args[key] = (
        _strided_cols(args[key], 2)
        if which == "block_table"
        else _strided_1d(args[key], 4)
    )

    out, written_cache = run(**args)
    torch.testing.assert_close(out, control, atol=0, rtol=0)
    torch.testing.assert_close(written_cache, control_cache, atol=0, rtol=0)
