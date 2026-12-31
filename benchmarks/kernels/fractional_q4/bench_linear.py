# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure fractional Q4 load time, first call, and hot graph replay on ROCm."""

import argparse
import json
import statistics
import time

import torch

from vllm.model_executor.kernels.linear.fractional_q4.amd.config import select_schedule
from vllm.model_executor.kernels.linear.fractional_q4.amd.types import Layout
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import get_quantization_config


def measure(args):
    config = get_quantization_config("fractional_q4").from_config(
        {"activation_bits": args.bits}
    )
    with torch.device("cuda"):
        layer = ReplicatedLinear(
            args.k,
            args.n,
            bias=False,
            disable_tp=True,
            params_dtype=torch.bfloat16,
            quant_config=config,
            return_bias=False,
        )
        layer.weight_packed.random_(0, 256)
        layer.weight_scale.uniform_(0.001, 0.02)
        layer.weight_offset.uniform_(-10, -5)
    torch.accelerator.synchronize()
    start = time.perf_counter()
    method = layer.quant_method
    method.process_weights_after_loading(layer)
    torch.accelerator.synchronize()
    pack_ms = (time.perf_counter() - start) * 1000
    binding = method.binding
    if binding.layout is Layout.CHECKPOINT:
        raise RuntimeError("No FlyDSL schedule available")
    for m in args.rows:
        x = torch.randn(m, args.k, device="cuda", dtype=torch.bfloat16)
        torch.accelerator.synchronize()
        torch.accelerator.reset_peak_memory_stats()
        start = time.perf_counter()
        result = layer(x)
        torch.accelerator.synchronize()
        first_ms = (time.perf_counter() - start) * 1000
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = layer(x)
        graph.replay()
        torch.testing.assert_close(out, result, atol=0, rtol=0)
        samples = []
        for _ in range(args.samples):
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(args.repeats):
                graph.replay()
            b.record()
            b.synchronize()
            samples.append(1000 * a.elapsed_time(b) / args.repeats)
        print(
            json.dumps(
                dict(
                    arch=binding.arch,
                    m=m,
                    n=args.n,
                    k=args.k,
                    bits=args.bits,
                    schedule=repr(
                        select_schedule(
                            binding.arch,
                            m,
                            args.n,
                            args.k,
                            args.bits,
                            num_cu=binding.num_cu,
                            operation=binding.operation,
                            layout=binding.layout,
                            tp_size=binding.tp_size,
                            dtype=x.dtype,
                            alignment=16,
                        )
                    ),
                    pack_ms=pack_ms,
                    first_ms=first_ms,
                    peak_bytes=torch.accelerator.max_memory_allocated(),
                    median_us=statistics.median(samples),
                    samples_us=samples,
                )
            ),
            flush=True,
        )
        del graph, out, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows", nargs="+", type=int, default=[1, 16, 32, 64, 128, 512]
    )
    parser.add_argument("--n", type=int, default=6656)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--bits", type=int, choices=(8, 16), default=8)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=80)
    torch.manual_seed(42)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        measure(parser.parse_args())
