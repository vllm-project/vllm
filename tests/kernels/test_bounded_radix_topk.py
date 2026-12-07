# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused tests for bounded radix persistent_topk on low-SMEM (<128 KiB) GPUs."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

_WORKSPACE_BYTES = 1024 * 1024


def _assert_exact_topk_set(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    indices: torch.Tensor,
    top_k: int,
    max_seq_len: int,
) -> None:
    cols = min(logits.shape[1], max_seq_len)
    for row in range(logits.shape[0]):
        vis = max(0, min(int(lengths[row].item()), cols))
        got = indices[row].cpu().tolist()
        if vis <= top_k:
            assert got == list(range(vis)) + [-1] * (top_k - vis)
            continue
        assert len(set(got)) == top_k, f"row {row}: duplicate indices in output"
        assert all(0 <= i < vis for i in got), f"row {row}: out-of-range index"
        row_vals = logits[row, :vis].float()
        ref_vals = torch.topk(row_vals, top_k).values
        got_vals = (
            row_vals[torch.tensor(got, device=logits.device)]
            .sort(descending=True)
            .values
        )
        torch.testing.assert_close(got_vals, ref_vals, atol=0.0, rtol=0.0)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="persistent_topk CUDA test requires CUDA"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("top_k", [512, 1024, 2048])
@pytest.mark.parametrize(
    ("num_rows", "vis_len", "stride"),
    [
        (1, 139392, 139392),  # Single-row long context (single-wave multi-CTA)
        (2, 65536, 65536),  # Small-batch 64K context (single-wave multi-CTA)
        (3, 5000, 139392),  # Static CUDA-graph QSA decode width >> visible_blocks
        (16, 65536, 65536),  # Medium batch long context (bounded radix)
        (32, 4097, 8192),  # Unaligned visible length + padding
        (128, 6000, 8192),  # Prefill batch (>32 rows)
        (4, 120, 4096),  # vis < top_k -> padded with -1
        (4, 512, 4096),  # vis == 512 boundary
    ],
)
@torch.inference_mode()
def test_persistent_topk_bounded_shapes(
    dtype: torch.dtype,
    top_k: int,
    num_rows: int,
    vis_len: int,
    stride: int,
) -> None:
    set_random_seed(42)
    logits = torch.full((num_rows, stride), float("inf"), dtype=dtype, device="cuda")
    logits[:, :vis_len] = torch.randn((num_rows, vis_len), dtype=dtype, device="cuda")
    lengths = torch.full((num_rows,), vis_len, dtype=torch.int32, device="cuda")
    indices = torch.full((num_rows, top_k), -2, dtype=torch.int32, device="cuda")
    workspace = torch.empty((_WORKSPACE_BYTES,), dtype=torch.uint8, device="cuda")

    torch.ops._C.persistent_topk(logits, lengths, indices, workspace, top_k, stride)
    torch.accelerator.synchronize()
    _assert_exact_topk_set(logits, lengths, indices, top_k, stride)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="persistent_topk CUDA test requires CUDA"
)
@pytest.mark.parametrize("top_k", [512, 2048])
@torch.inference_mode()
def test_persistent_topk_adversarial_edge_cases(top_k: int) -> None:
    """Verify >4096 ties, <=0 lengths, unaligned views, and CUDA graphs."""
    set_random_seed(7)
    # 1) Adversarial >4096 ties in the threshold bin (triggers exact_topk_rescan)
    vis = 8000
    logits = torch.full((4, 8192), 1.0, dtype=torch.float32, device="cuda")
    logits[:, :50] = 5.0  # 50 strict winners + 7950 equal ties
    logits[:, vis:] = float("inf")  # Poison past visible length
    lengths = torch.tensor([vis, 0, -5, vis], dtype=torch.int32, device="cuda")
    indices = torch.full((4, top_k), -2, dtype=torch.int32, device="cuda")
    workspace = torch.empty((_WORKSPACE_BYTES,), dtype=torch.uint8, device="cuda")

    torch.ops._C.persistent_topk(logits, lengths, indices, workspace, top_k, 8192)
    torch.accelerator.synchronize()
    _assert_exact_topk_set(logits, lengths, indices, top_k, 8192)

    # 2) Non-contiguous view (stride % 4 != 0, base % 16 != 0 -> VecSize=1)
    wide = torch.randn((8, 6003), dtype=torch.float32, device="cuda")
    sliced = wide[:, 1:6002]
    s_len = torch.full((8,), 5000, dtype=torch.int32, device="cuda")
    s_out = torch.empty((8, top_k), dtype=torch.int32, device="cuda")
    torch.ops._C.persistent_topk(sliced, s_len, s_out, workspace, top_k, 6001)
    torch.accelerator.synchronize()
    _assert_exact_topk_set(sliced, s_len, s_out, top_k, 6001)

    # 3) CUDA graph capture and replay
    g_out = torch.empty_like(indices)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops._C.persistent_topk(logits, lengths, g_out, workspace, top_k, 8192)
    g.replay()
    torch.accelerator.synchronize()
    _assert_exact_topk_set(logits, lengths, g_out, top_k, 8192)
