# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU parity, NaN-safety, determinism, and CUDA-graph tests for the SM89+
NVFP4 G<=2 QSA kernel."""

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton import (
    _has_qsa_nvfp4_g2_op,
    maybe_qsa_nvfp4_g2,
    qsa_nvfp4_g2,
    qsa_nvfp4_triton,
    reserve_qsa_nvfp4_g2_workspace,
)
from vllm.platforms import current_platform
from vllm.v1.worker.workspace import current_workspace_manager

_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _dequant_nvfp4_rows(packed: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=packed.device)
    data = packed[..., :128]
    scales = packed[..., 128:].view(torch.float8_e4m3fn).to(torch.float32)
    vals = torch.stack(
        (lut[(data & 0x0F).to(torch.long)], lut[(data >> 4).to(torch.long)]), dim=-1
    ).reshape(*packed.shape[:-1], 16, 16)
    return (vals * scales.unsqueeze(-1)).reshape(*packed.shape[:-1], 256)


def _ref_qsa_nvfp4_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Pure-PyTorch FP32 reference for NVFP4 QSA attention (all GPUs)."""
    rows, num_qo_heads, head_dim = q.shape
    page_size, num_kv_heads = k.shape[1], k.shape[2]
    group_size = num_qo_heads // num_kv_heads
    scale = head_dim**-0.5
    out = torch.zeros_like(q)

    for r in range(rows):
        req = int(token_to_req[r].item())
        if req < 0 or req >= table.shape[0]:
            continue
        pos = int(positions[r].item())
        seq_len = max(pos + 1, 0)
        vis = seq_len // 4
        seen: set[int] = set()
        blks: list[int] = []
        for c in range(min(vis, block_ids.shape[1])):
            b = int(block_ids[r, c].item())
            if 0 <= b < vis and b not in seen:
                seen.add(b)
                blks.append(b)
        if seq_len % 4 > 0 and vis not in seen:
            blks.append(vis)
        toks = [b * 4 + s for b in blks for s in range(4) if b * 4 + s <= pos]
        if not toks:
            continue
        tok_t = torch.tensor(toks, dtype=torch.long, device=q.device)
        phys = table[req, tok_t // page_size].to(torch.long)
        offs = tok_t % page_size
        kf = _dequant_nvfp4_rows(k[phys, offs]).repeat_interleave(group_size, dim=1)
        vf = _dequant_nvfp4_rows(v[phys, offs]).repeat_interleave(group_size, dim=1)
        scores = torch.einsum("hd,thd->ht", q[r].to(torch.float32), kf) * scale
        attn = (
            torch.einsum("ht,thd->hd", torch.softmax(scores, dim=-1), vf)
            .to(q.dtype)
            .to(torch.float32)
        )
        out[r] = (attn * torch.sigmoid(gate[r].to(torch.float32))).to(q.dtype)
    return out


def _make_inputs(rows: int, disjoint: bool, dense_prefix: bool, device: torch.device):
    torch.manual_seed(0)
    num_blocks, page_size, num_kv_heads = 256, 16, 2
    num_qo_heads, head_dim = 16, 256
    block_topk = 512 if disjoint else 64

    q = (
        torch.randn((rows, num_qo_heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.25
    )
    gate = torch.randn_like(q)
    kv_data = (num_blocks, page_size, num_kv_heads, 128)
    kv_sf = (num_blocks, page_size, num_kv_heads, 16)
    k = torch.cat(
        [
            torch.randint(0, 256, kv_data, dtype=torch.uint8, device=device),
            torch.randint(0x20, 0x51, kv_sf, dtype=torch.uint8, device=device),
        ],
        dim=-1,
    )
    v = torch.cat(
        [
            torch.randint(0, 256, kv_data, dtype=torch.uint8, device=device),
            torch.randint(0x20, 0x51, kv_sf, dtype=torch.uint8, device=device),
        ],
        dim=-1,
    )

    num_reqs = max(3, rows // 2)
    table = (
        torch.arange(num_blocks, dtype=torch.int32, device=device)
        .view(1, num_blocks)
        .repeat(num_reqs, 1)
    )
    if dense_prefix:
        token_to_req = torch.tensor(
            [0, 0, 0, 0, 0, 0, -1, 0], dtype=torch.int32, device=device
        )
        positions = torch.tensor(
            [-1, 0, 1, 2, 3, 4, 100, 7], dtype=torch.int64, device=device
        )
    elif rows == 5:
        token_to_req = torch.tensor([0, 0, 1, 2, 2], dtype=torch.int32, device=device)
        positions = torch.tensor(
            [4094, 4095, 2050, 4093, 4095], dtype=torch.int64, device=device
        )
    else:
        token_to_req = (
            torch.arange(rows, dtype=torch.int32, device=device) // 2
        ) % num_reqs
        positions = torch.full((rows,), 4095, dtype=torch.int64, device=device)

    block_ids = torch.zeros((rows, block_topk), dtype=torch.int32, device=device)
    if disjoint:
        block_ids[0] = torch.arange(0, 512, dtype=torch.int32, device=device)
        block_ids[1] = torch.arange(512, 1024, dtype=torch.int32, device=device)
        block_ids[2:] = torch.arange(0, 512, dtype=torch.int32, device=device)
    else:
        block_ids[:] = torch.arange(0, block_topk, dtype=torch.int32, device=device)
    return q, k, v, block_ids, table, token_to_req, positions, gate


def _make_overlapping_inputs(rows: int, device: torch.device):
    """Paired tokens share 80% of their 512 selected blocks, as in real prefill.

    The second token's own blocks are scattered over all candidate slots, so its
    misses span every warp and every 128-candidate iteration of the union.
    """
    q, k, v, _, table, token_to_req, positions, gate = _make_inputs(
        rows, True, False, device
    )
    gen = torch.Generator().manual_seed(1)
    vis = 4096 // 4
    block_ids = torch.empty((rows, 512), dtype=torch.int32)
    for p in range(0, rows, 2):
        perm = torch.randperm(vis, generator=gen)
        first, extra = perm[:512], perm[512:614]
        second = torch.cat((first[: 512 - extra.numel()], extra))
        block_ids[p] = first[torch.randperm(512, generator=gen)]
        block_ids[p + 1] = second[torch.randperm(512, generator=gen)]
    return q, k, v, block_ids.to(device), table, token_to_req, positions, gate


_SKIP = pytest.mark.skipif(
    not _has_qsa_nvfp4_g2_op(),
    reason="Requires SM89+ GPU with qwen4_exp_qsa_nvfp4_g2 compiled",
)


@_SKIP
@pytest.mark.parametrize(
    ("rows", "disjoint", "dense_prefix"),
    [(5, False, False), (5, True, False), (8, False, True), (600, False, False)],
)
def test_qsa_nvfp4_g2_parity(
    monkeypatch, rows: int, disjoint: bool, dense_prefix: bool
):
    device = torch.device("cuda")
    q, k, v, block_ids, table, token_to_req, positions, gate = _make_inputs(
        rows, disjoint, dense_prefix, device
    )

    # Poison PyTorch caching allocator with NaNs to verify split-K early-return safety.
    poison = torch.full(
        (16, rows, 16, 256), float("nan"), dtype=torch.float32, device=device
    )
    del poison

    out_g2 = torch.empty_like(q)
    qsa_nvfp4_g2(q, k, v, block_ids, table, token_to_req, positions, out_g2, gate)
    assert torch.isfinite(out_g2).all()

    sample = list(range(rows)) if rows <= 16 else [*range(8), *range(rows - 8, rows)]
    ref_pt = _ref_qsa_nvfp4_attention(
        q[sample],
        k,
        v,
        block_ids[sample],
        table,
        token_to_req[sample],
        positions[sample],
        gate[sample],
    )
    torch.testing.assert_close(out_g2[sample], ref_pt, atol=5e-2, rtol=5e-2)

    if current_platform.has_device_capability(110):
        ref_tri = torch.empty_like(q)
        qsa_nvfp4_triton(
            q, k, v, block_ids, table, token_to_req, positions, 4, ref_tri, gate
        )
        torch.testing.assert_close(out_g2, ref_tri, atol=5e-2, rtol=5e-2)

    monkeypatch.setenv("VLLM_QWEN4_EXP_QSA_NVFP4_G2", "0")
    out_disp = torch.empty_like(q)
    assert not maybe_qsa_nvfp4_g2(
        q, k, v, block_ids, table, token_to_req, positions, 4, out_disp, gate
    )
    monkeypatch.setenv("VLLM_QWEN4_EXP_QSA_NVFP4_G2", "1")
    used = maybe_qsa_nvfp4_g2(
        q, k, v, block_ids, table, token_to_req, positions, 4, out_disp, gate
    )
    assert used is (rows >= 64)
    if used:
        torch.testing.assert_close(out_disp, out_g2, atol=0.0, rtol=0.0)


@_SKIP
@pytest.mark.parametrize("rows", [72, 600])
def test_qsa_nvfp4_g2_partial_overlap_deterministic(rows: int):
    """Pairs selecting different blocks match the reference, bitwise every run."""
    device = torch.device("cuda")
    q, k, v, block_ids, table, token_to_req, positions, gate = _make_overlapping_inputs(
        rows, device
    )
    first = torch.empty_like(q)
    qsa_nvfp4_g2(q, k, v, block_ids, table, token_to_req, positions, first, gate)

    sample = [*range(4), *range(rows - 4, rows)]
    ref_pt = _ref_qsa_nvfp4_attention(
        q[sample],
        k,
        v,
        block_ids[sample],
        table,
        token_to_req[sample],
        positions[sample],
        gate[sample],
    )
    torch.testing.assert_close(first[sample], ref_pt, atol=5e-2, rtol=5e-2)

    for _ in range(10):
        out = torch.empty_like(q)
        qsa_nvfp4_g2(q, k, v, block_ids, table, token_to_req, positions, out, gate)
        assert torch.equal(out.view(torch.int16), first.view(torch.int16))


@_SKIP
def test_qsa_nvfp4_g2_cudagraph():
    """Verify CG capture succeeds for split-K even after only splits==1 eager warmup."""
    device = torch.device("cuda")
    # First eager call runs splits==1 (rows=600) to exercise _ensure_g2_merge_warmed.
    q0, k0, v0, bids0, tab0, t2r0, pos0, g0 = _make_inputs(600, False, False, device)
    qsa_nvfp4_g2(q0, k0, v0, bids0, tab0, t2r0, pos0, torch.empty_like(q0), g0)
    torch.accelerator.synchronize()

    # Now capture a non-mod-16 split-K batch (rows=72) WITHOUT running it eagerly first.
    q, k, v, block_ids, table, token_to_req, positions, gate = _make_inputs(
        72, False, False, device
    )
    graph_out = torch.zeros_like(q)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        qsa_nvfp4_g2(
            q, k, v, block_ids, table, token_to_req, positions, graph_out, gate
        )
    graph_out.zero_()
    g.replay()
    torch.accelerator.synchronize()

    eager_out = torch.empty_like(q)
    qsa_nvfp4_g2(q, k, v, block_ids, table, token_to_req, positions, eager_out, gate)
    torch.accelerator.synchronize()
    torch.testing.assert_close(graph_out, eager_out, atol=0.0, rtol=0.0)


@_SKIP
def test_qsa_nvfp4_g2_reserved_workspace(monkeypatch, workspace_init):
    """Once reserved for `max_rows` and locked, the workspace fits every batch
    of up to `max_rows` rows, eager and under CUDA graph capture."""
    monkeypatch.setenv("VLLM_QWEN4_EXP_QSA_NVFP4_G2", "1")
    device = torch.device("cuda")
    max_rows = 640
    q, k, v, block_ids, table, token_to_req, positions, gate = _make_overlapping_inputs(
        max_rows, device
    )
    reserve_qsa_nvfp4_g2_workspace(
        max_rows, num_qo_heads=q.shape[1], num_kv_heads=k.shape[2], head_dim=256
    )
    # A locked workspace raises instead of growing. Small batches take the
    # most split-K partials, large ones the most union slots.
    current_workspace_manager().lock()
    out = torch.empty_like(q)
    for rows in range(1, max_rows + 1):
        qsa_nvfp4_g2(
            q[:rows],
            k,
            v,
            block_ids[:rows],
            table,
            token_to_req[:rows],
            positions[:rows],
            out[:rows],
            gate[:rows],
        )
    ref_pt = _ref_qsa_nvfp4_attention(
        q[-2:],
        k,
        v,
        block_ids[-2:],
        table,
        token_to_req[-2:],
        positions[-2:],
        gate[-2:],
    )
    torch.testing.assert_close(out[-2:], ref_pt, atol=5e-2, rtol=5e-2)

    # Split-K at 72 rows: workspace views keep their addresses under capture.
    rows = 72
    args = (q[:rows], k, v, block_ids[:rows], table, token_to_req[:rows])
    eager_out = torch.empty_like(q[:rows])
    qsa_nvfp4_g2(*args, positions[:rows], eager_out, gate[:rows])
    graph_out = torch.zeros_like(eager_out)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        qsa_nvfp4_g2(*args, positions[:rows], graph_out, gate[:rows])
    graph_out.zero_()
    g.replay()
    torch.accelerator.synchronize()
    assert torch.equal(graph_out.view(torch.int16), eager_out.view(torch.int16))
