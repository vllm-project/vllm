# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare dense NVFP4 backends with paired HIP graph replays on gfx1151."""

import argparse
import json
import platform
import random
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from safetensors import safe_open

from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear import init_nvfp4_linear_kernel
from vllm.model_executor.kernels.linear.nvfp4.rdna3_flydsl import (
    Rdna3FlydslNvFp4LinearKernel,
)
from vllm.utils.math_utils import cdiv


def _inputs(args, generator):
    if args.checkpoint:
        with safe_open(args.checkpoint, framework="pt") as ckpt:
            for prefix in args.prefix:
                yield (
                    ckpt.get_tensor(f"{prefix}.weight_packed").cuda(),
                    ckpt.get_tensor(f"{prefix}.weight_scale").cuda(),
                    ckpt.get_tensor(f"{prefix}.weight_global_scale")
                    .cuda()
                    .reciprocal(),
                    None
                    if args.w4a16
                    else ckpt.get_tensor(f"{prefix}.input_global_scale").cuda(),
                )
        return

    n, k = args.nk
    buffers = min(64, cdiv(128 * 2**20, n * (k // 2 + k // 16)))
    for _ in range(buffers):
        yield (
            torch.randint(
                256, (n, k // 2), device="cuda", dtype=torch.uint8, generator=generator
            ),
            torch.rand((n, k // 16), device="cuda", generator=generator).to(
                torch.float8_e4m3fn
            ),
            torch.full((), 1 / 16, device="cuda"),
            torch.full((), 32.0, device="cuda"),
        )


def _prepare(args, backend, inputs):
    key = "nvfp4_w4a16" if args.w4a16 else "nvfp4_w4a4"
    config = VllmConfig(
        kernel_config=KernelConfig(linear_backend_per_quant={key: backend})
    )
    with set_current_vllm_config(config):
        kernel = init_nvfp4_linear_kernel(use_a16=args.w4a16)
    layers = []
    for weight, scale, multiplier, activation_scale in inputs:
        layer = torch.nn.Module()
        layer.weight = weight
        layer.weight_scale = scale
        layer.weight_global_scale = multiplier
        layer.input_global_scale_inv = activation_scale
        kernel.process_weights_after_loading(layer)
        layers.append(layer)
    return kernel, layers


def _capture(kernel, layers, activations):
    for layer, x in zip(layers, activations, strict=True):
        kernel.apply_weights(layer, x)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [
            kernel.apply_weights(layer, x)
            for layer, x in zip(layers, activations, strict=True)
        ]
    graph.replay()
    torch.accelerator.synchronize()
    return graph, outputs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nk", nargs=2, type=int, default=[5120, 17408])
    parser.add_argument("--m", nargs="+", type=int, default=[1, 16, 128, 512])
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--prefix", action="append", default=[])
    parser.add_argument("--w4a16", action="store_true")
    parser.add_argument("--batches", type=int, default=11)
    parser.add_argument("--replays", type=int, default=10)
    parser.add_argument("--seed", type=int, default=113)
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.prefix):
        parser.error("--checkpoint and --prefix must be supplied together")
    supported, reason = Rdna3FlydslNvFp4LinearKernel.is_supported()
    if not supported:
        parser.error(reason)

    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    inputs = list(_inputs(args, generator))
    n, half_k = inputs[0][0].shape
    k = 2 * half_k
    if any(weight.shape != (n, half_k) for weight, _, _, _ in inputs):
        parser.error("all checkpoint projections must have the same shape")
    backends = {name: _prepare(args, name, inputs) for name in ("emulation", "flydsl")}
    print(
        json.dumps(
            dict(
                python=platform.python_version(),
                torch=torch.__version__,
                flydsl=version("flydsl"),
                device=torch.cuda.get_device_name(),
                buffers=len(inputs),
                seed=args.seed,
            )
        )
    )
    order_generator = random.Random(args.seed)
    for m in args.m:
        activation = (
            torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=generator)
            / 8
        )
        activations = [activation.clone() for _ in inputs]
        graphs = {
            name: _capture(kernel, layers, activations)
            for name, (kernel, layers) in backends.items()
        }
        for actual, expected in zip(
            graphs["flydsl"][1], graphs["emulation"][1], strict=True
        ):
            torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.017)

        samples = {name: [] for name in graphs}
        for _ in range(args.batches):
            order = list(graphs)
            order_generator.shuffle(order)
            for name in order:
                graph, _ = graphs[name]
                start = perf_counter_ns()
                for _ in range(args.replays):
                    graph.replay()
                torch.accelerator.synchronize()
                us = (perf_counter_ns() - start) / 1e3 / (args.replays * len(inputs))
                samples[name].append(us)
        times = {name: median(values) for name, values in samples.items()}
        print(
            json.dumps(
                dict(
                    mnk=[m, n, k],
                    median_us=times,
                    samples_us=samples,
                    speedup=times["emulation"] / times["flydsl"],
                    flydsl_tflops=2 * m * n * k / times["flydsl"] / 1e6,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
