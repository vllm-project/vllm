# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run from the checkout with python -m benchmarks.kernels.benchmark_engram_host."""

import argparse
import mmap
import statistics
import time

import torch

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.models.deepseek_v41.common.engram import ParallelEngramEmbedding
from vllm.v1.simple_kv_offload.host_buffer import HUGEPAGE_SIZES


def thp_coverage(maps, ptr, size):
    # smaps accounts for the whole VMA, which can include other allocations.
    mapped = -(-size // mmap.PAGESIZE) * mmap.PAGESIZE
    in_mapping = False
    for line in maps:
        key = line.split()[0]
        if not key.endswith(":"):
            start, end = (int(x, 16) for x in key.split("-"))
            in_mapping = start == ptr and end == ptr + mapped
        elif in_mapping and key == "AnonHugePages:":
            huge = int(line.split()[1]) * 1024
            return f"pmd_thp_bytes={huge} pmd_thp_coverage={huge / mapped:.2%}"
    return "pmd_thp_coverage=unknown"


@override_parallel_groups(SingleRankGroup())
def measure(backend, rows_per_head, tokens):
    heads, dim = 24, 64
    rows = rows_per_head * heads
    page = HUGEPAGE_SIZES.get(backend)
    torch.manual_seed(0)
    columns = torch.arange(heads, device="cuda", dtype=torch.int32)
    ids = (
        torch.randint(
            rows_per_head, (32, tokens, heads), device="cuda", dtype=torch.int32
        )
        + columns * rows_per_head
    )
    out = torch.empty(tokens, heads, dim, dtype=torch.bfloat16, device="cuda")
    torch.accelerator.synchronize()
    before = torch.cuda.memory.host_memory_stats()["active_bytes.current"]
    start = time.perf_counter()
    layer = ParallelEngramEmbedding(
        rows,
        dim,
        (rows_per_head,) * heads,
        cpu_offload=True,
        use_thp=backend == "thp",
        hugetlb_page_size=backend if page else None,
    )
    init_ms = (time.perf_counter() - start) * 1000
    weight, scales = layer.weight, layer.weight_scale_inv
    logical = weight.nbytes + scales.nbytes
    storage = weight.untyped_storage()
    packed = storage.data_ptr() == scales.untyped_storage().data_ptr()
    if not packed:
        if backend == "thp":
            raise RuntimeError(
                "THP allocation or registration fell back to ordinary pinned memory. "
                "Check the Engram allocation warnings."
            )
        if page:
            raise RuntimeError(f"{backend} HugeTLB requires packed host storage")
        allocation = "pinned"
        allocated = (
            torch.cuda.memory.host_memory_stats()["active_bytes.current"] - before
        )
    else:
        allocation = f"hugetlb-{backend}" if page else "registered"
        allocated = storage.nbytes()
        if page:
            assert allocated == -(-logical // page) * page
    weight.fill_(1)
    scales.fill_(127)
    scales[1::2].fill_(128)
    if backend == "thp":
        layer.collapse_huge_pages()
    if packed and not page:
        with open("/proc/self/smaps") as maps:
            allocation += " " + thp_coverage(maps, storage.data_ptr(), allocated)

    batches = ids.unbind()
    layer.lookup(batches[0], out)
    expected = (1 + batches[0] % 2).to(out.dtype)
    torch.testing.assert_close(out, expected[..., None].expand_as(out), rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for batch in batches:
            layer.lookup(batch, out)
    for _ in range(10):
        graph.replay()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(51)]
    events[0].record()
    for event in events[1:]:
        graph.replay()
        event.record()
    torch.accelerator.synchronize()
    samples = [
        a.elapsed_time(b) * 1000 / len(batches) for a, b in zip(events, events[1:])
    ]
    us = statistics.median(samples)
    rate = tokens * heads / us
    print(
        f"requested={backend} allocation={allocation} "
        f"init={init_ms:.2f} ms logical={logical} allocated={allocated} "
        f"median={us:.2f} us p90={statistics.quantiles(samples, n=10)[8]:.2f} us "
        f"{rate:.2f} Mrows/s {rate * logical / rows / 1000:.2f} payload GB/s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choices = ["pinned", "thp", *HUGEPAGE_SIZES]
    parser.add_argument("--backend", choices=choices, nargs="+", default=choices)
    parser.add_argument("--rows-per-head", type=int, default=16384)
    parser.add_argument("--tokens", type=int, default=256)
    args = parser.parse_args()
    print(torch.cuda.get_device_name(), torch.__version__, args)
    for backend in args.backend:
        measure(backend, args.rows_per_head, args.tokens)
