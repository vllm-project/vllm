# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NUMA-placed expert tensors. All but the layout test need a GH200-class GPU
whose memory the driver exposes as a NUMA node."""

import pytest
import torch

from vllm.model_executor.offloader import numa_memory
from vllm.triton_utils import tl, triton

pytestmark = pytest.mark.skip_global_cleanup


@pytest.mark.parametrize(
    ("make", "slab"),  # slab in bytes (float32)
    [
        (lambda: torch.empty(4, 3, 5), 60),
        (lambda: torch.empty(4, 5, 3).transpose(1, 2), 60),  # dense, permuted
        (lambda: torch.empty(4, 3, 6)[..., :5], None),  # gaps inside a slab
        (lambda: torch.empty(3, 4, 5).transpose(0, 1), None),  # experts not dim 0
        (lambda: torch.empty(8, 3, 5)[::2], None),  # gaps between slabs
        (lambda: torch.empty(20), None),
    ],
)
def test_expert_slab(make, slab):
    """Only dense expert slabs along dim 0 can be placed per expert."""
    t = make()
    assert numa_memory.expert_slab(t) == slab


def _nodes():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    try:
        return numa_memory.device_numa_nodes(0)
    except RuntimeError as e:
        pytest.skip(str(e))


@triton.jit
def _copy_kernel(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst + offs, tl.load(src + offs, mask=offs < n), mask=offs < n)


# A slab that is not a page multiple puts expert boundaries inside pages; a
# CPU source is copied by the CPU (no GPU staging memory).
@pytest.mark.parametrize("src_device", ["cuda", "cpu"])
@pytest.mark.parametrize("shape", [(12, 256, 512), (12, 3, 1000)])
def test_place_experts_reads_and_residency(shape, src_device):
    nodes = _nodes()
    on_gpu = [i % 3 != 1 for i in range(shape[0])]
    src = torch.randn(shape, device=src_device).to(torch.bfloat16).transpose(1, 2)

    placed = numa_memory.place_experts(src, on_gpu, nodes)

    assert placed.data_ptr() != src.data_ptr()
    assert placed.shape == src.shape and placed.stride() == src.stride()
    assert numa_memory.is_placed(placed, on_gpu, nodes)
    assert not numa_memory.is_placed(placed, [False] * len(on_gpu), nodes)
    assert numa_memory.place_experts(placed, on_gpu, nodes) is placed
    out = torch.empty_like(placed)
    for _ in range(10):  # repeated GPU reads must not move pages
        n = placed.numel()
        _copy_kernel[(triton.cdiv(n, 1024),)](placed, out, n, BLOCK=1024)
        assert torch.equal(out.cpu(), src.cpu()) and torch.equal(
            placed.cpu(), src.cpu()
        )
        report = numa_memory.residency()
        assert report.ok, report


def test_release_waits_for_queued_kernels():
    nodes = _nodes()
    live = numa_memory.live_bytes()
    for _ in range(4):
        t = numa_memory.place_experts(
            torch.zeros(8, 1 << 20, device="cuda"), [True, False] * 4, nodes
        )
        t.add_(1)
        del t
    assert numa_memory.live_bytes() == live
