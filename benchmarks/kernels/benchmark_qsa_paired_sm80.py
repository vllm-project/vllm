# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare SM80 QSA prefill at fixed fractions of shared four-token blocks.

Run with python benchmarks/kernels/benchmark_qsa_paired_sm80.py on SM80.
CUDA events measure graph replay. Eager wall time includes validation and sync.
Each sample starts after writing a 128 MiB buffer to evict cached inputs.
"""

import platform
import statistics
import time

import torch

from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention as attention


def measure(run, flush):
    ref = run(False)
    torch.testing.assert_close(run(True), ref, atol=0.003, rtol=0.02)
    graphs = []
    for paired in (False, True):
        for _ in range(3):
            run(paired)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = run(paired)
        graph.replay()
        torch.testing.assert_close(out, ref, atol=0.003, rtol=0.02)
        graphs.append(graph)

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    stream = torch.cuda.current_stream()
    samples = [[], [], [], []]
    for i in range(30):
        for idx in (i % 2, 1 - i % 2):
            flush.zero_()
            start.record()
            graphs[idx].replay()
            end.record()
            end.synchronize()
            samples[idx].append(start.elapsed_time(end) * 1000)
            flush.zero_()
            stream.synchronize()
            t = time.perf_counter_ns()
            run(bool(idx))
            stream.synchronize()
            samples[2 + idx].append((time.perf_counter_ns() - t) / 1000)
    return [statistics.median(x) for x in samples]


def benchmark(rows, shared, flush):
    length = 8192
    torch.manual_seed(42)
    dtype = torch.bfloat16
    q = torch.randn(rows, 16, 256, device="cuda", dtype=dtype)
    # A random permutation per pair keeps the intersection exact and
    # leaves every complete block visible to both rows.
    pool = torch.rand(rows // 2, (length - rows) // 4, device="cuda").argsort(1)
    left = pool[:, :512]
    right = pool[:, 512 - shared : 1024 - shared]
    blocks = torch.stack((left, right), dim=1).reshape(rows, 512).int()
    positions = torch.arange(length - rows, length, device="cuda")
    k, v = torch.randn(2, length // 16, 16, 2, 256, device="cuda", dtype=dtype)
    table = torch.randperm(length // 16, device="cuda", dtype=torch.int32)[None, :]
    req = torch.zeros(rows, device="cuda", dtype=torch.int32)
    gate = torch.randn_like(q)

    def run(paired):
        return attention(
            q,
            k,
            v,
            blocks,
            table,
            req,
            True,
            output_gate=gate,
            positions=positions,
            compress_ratio=4,
            paired_sm80=paired,
        )

    base, opt, eager_base, eager_opt = measure(run, flush)
    print(
        f"{rows},{shared / 512:.2f},{base:.2f},{opt:.2f},{base / opt:.3f},"
        f"{eager_base:.2f},{eager_opt:.2f},{eager_base / eager_opt:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), torch.__version__, platform.python_version())
    print(
        "rows,overlap,base_us,paired_us,graph_speedup,eager_base_us,eager_paired_us,eager_speedup"
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        buffer = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)
        for n in (128, 1024):
            for overlap in range(0, 513, 128):
                benchmark(n, overlap, buffer)
