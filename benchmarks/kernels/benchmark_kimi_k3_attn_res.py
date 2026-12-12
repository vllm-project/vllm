# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
r"""Benchmark vLLM Kimi-K3 AttnRes kernels.

On NVIDIA Blackwell this compares the Triton kernel with the native CUDA op.
On ROCm it times the AMD op (`vllm.models.kimi_k3.amd.ops.attn_res`) and
checks every benchmarked point against an fp32 reference. Run it once on
`main` and once on the PR branch to compare. `--cuda-graph` replays one
captured launch, as the server does; the L2 cache is flushed before every
timed launch in both modes.

The benchmark uses a zero delta so repeated in-place launches remain stable.

Example:
```console
.venv/bin/python benchmarks/kernels/benchmark_kimi_k3_attn_res.py \
  --output /tmp/attn_res.json
```

"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from vllm.platforms import current_platform
from vllm.triton_utils import triton

HIDDEN_SIZE = 7168
MAX_BLOCKS = 8
EPS = 1e-5


@dataclass(slots=True)
class Inputs:
    prefix: torch.Tensor
    delta: torch.Tensor
    blocks: torch.Tensor
    norm_weight: torch.Tensor
    qk_weight: torch.Tensor
    output_norm_weight: torch.Tensor


@dataclass(slots=True)
class Result:
    num_tokens: int
    num_blocks: int
    backend: str
    median_us: float
    p20_us: float
    p80_us: float
    max_abs_err: float | None = None
    output_sha256: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--num-tokens",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
    )
    parser.add_argument("--num-blocks", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--write-block", action="store_true")
    parser.add_argument("--no-output-norm", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--warmup-ms", type=int, default=50)
    parser.add_argument("--repeat-ms", type=int, default=200)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def make_inputs(num_tokens: int) -> Inputs:
    torch.manual_seed(num_tokens)
    prefix = torch.randn(num_tokens, HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    # One spare row so --write-block can write block num_blocks == MAX_BLOCKS.
    blocks = torch.randn(
        num_tokens,
        MAX_BLOCKS + 1,
        HIDDEN_SIZE,
        device="cuda",
        dtype=torch.bfloat16,
    )
    norm_weight = 1 + 0.1 * torch.randn(
        HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16
    )
    qk_weight = (
        torch.randn(HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16) / HIDDEN_SIZE**0.5
    )
    output_norm_weight = 1 + 0.1 * torch.randn(
        HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16
    )
    return Inputs(
        prefix=prefix,
        delta=torch.zeros_like(prefix),
        blocks=blocks,
        norm_weight=norm_weight,
        qk_weight=qk_weight,
        output_norm_weight=output_norm_weight,
    )


def launch_triton(inputs: Inputs, output: torch.Tensor, num_blocks: int) -> None:
    from vllm.models.kimi_k3.nvidia.ops.attn_res import _attn_res_kernel

    num_tokens = inputs.prefix.shape[0]
    if num_tokens >= 256 or num_blocks <= 1:
        block_l, num_warps = 1, 4
    else:
        block_l, num_warps = 4, 8
    _attn_res_kernel[(num_tokens,)](
        inputs.prefix,
        inputs.delta,
        inputs.blocks,
        inputs.norm_weight,
        inputs.qk_weight,
        inputs.output_norm_weight,
        output,
        inputs.prefix.stride(0),
        inputs.delta.stride(0),
        inputs.blocks.stride(0),
        inputs.blocks.stride(1),
        output.stride(0),
        num_blocks,
        HIDDEN_SIZE,
        -1,
        EPS,
        EPS,
        HAS_DELTA=True,
        WRITE_BLOCK=False,
        APPLY_OUTPUT_NORM=True,
        BLOCK_L=block_l,
        BLOCK_D=triton.next_power_of_2(HIDDEN_SIZE),
        num_warps=num_warps,
        num_stages=2,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )


def launch_cuda(inputs: Inputs, output: torch.Tensor, num_blocks: int) -> None:
    torch.ops._C.kimi_k3_attn_res(
        inputs.prefix,
        inputs.delta,
        inputs.blocks,
        inputs.norm_weight,
        inputs.qk_weight,
        inputs.output_norm_weight,
        output,
        num_blocks,
        -1,
        EPS,
        EPS,
    )


def launch_rocm(
    inputs: Inputs,
    num_blocks: int,
    write_block: bool,
    output_norm: bool,
) -> torch.Tensor:
    from vllm.models.kimi_k3.amd.ops.attn_res import attn_res

    return attn_res(
        inputs.prefix,
        inputs.delta,
        inputs.blocks,
        inputs.norm_weight,
        inputs.qk_weight,
        inputs.output_norm_weight if output_norm else None,
        num_blocks,
        num_blocks if write_block else -1,
        EPS,
        EPS if output_norm else 0.0,
    )


def reference(inputs: Inputs, num_blocks: int, output_norm: bool) -> torch.Tensor:
    prefix = (inputs.prefix + inputs.delta).float()
    values = torch.cat(
        (inputs.blocks[:, :num_blocks].float(), prefix.unsqueeze(1)), dim=1
    )
    keys = F.rms_norm(values, (HIDDEN_SIZE,), inputs.norm_weight.float(), EPS)
    probs = (keys @ inputs.qk_weight.float()).softmax(dim=-1)
    output = torch.matmul(probs.unsqueeze(1), values).squeeze(1)
    if output_norm:
        output = F.rms_norm(
            output, (HIDDEN_SIZE,), inputs.output_norm_weight.float(), EPS
        )
    return output


def benchmark(
    function: Callable[[], object], warmup_ms: int, repeat_ms: int, cuda_graph: bool
) -> tuple[float, float, float]:
    if cuda_graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            function()
            function()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            function()
        function = graph.replay
    median_ms, p20_ms, p80_ms = triton.testing.do_bench(
        function,
        warmup=warmup_ms,
        rep=repeat_ms,
        quantiles=[0.5, 0.2, 0.8],
    )
    return median_ms * 1000, p20_ms * 1000, p80_ms * 1000


def run_nvidia(args: argparse.Namespace) -> list[Result]:
    import vllm._custom_ops  # noqa: F401 - loads torch.ops._C

    if torch.cuda.get_device_capability()[0] != 10:
        raise SystemExit("The vLLM CUDA AttnRes kernel requires the SM100 family")
    if not hasattr(torch.ops._C, "kimi_k3_attn_res"):
        raise SystemExit("This vLLM build does not contain kimi_k3_attn_res")
    check_inputs = make_inputs(5)
    for num_blocks in args.num_blocks:
        outputs = [torch.empty_like(check_inputs.prefix) for _ in range(2)]
        launch_triton(check_inputs, outputs[0], num_blocks)
        launch_cuda(check_inputs, outputs[1], num_blocks)
        torch.accelerator.synchronize()
        torch.testing.assert_close(outputs[1], outputs[0], atol=8e-2, rtol=3e-2)
    print("correctness: all selected block counts passed", flush=True)

    results: list[Result] = []
    for num_blocks in args.num_blocks:
        for num_tokens in args.num_tokens:
            inputs = make_inputs(num_tokens)
            output = torch.empty_like(inputs.prefix)
            candidates = {
                "vllm_triton": partial(launch_triton, inputs, output, num_blocks),
                "vllm_cuda": partial(launch_cuda, inputs, output, num_blocks),
            }
            row: dict[str, float] = {}
            for backend, candidate in candidates.items():
                median_us, p20_us, p80_us = benchmark(
                    candidate, args.warmup_ms, args.repeat_ms, args.cuda_graph
                )
                results.append(
                    Result(num_tokens, num_blocks, backend, median_us, p20_us, p80_us)
                )
                row[backend] = median_us
            print(
                f"blocks={num_blocks} tokens={num_tokens:5d}  "
                f"triton={row['vllm_triton']:9.2f} us  "
                f"cuda={row['vllm_cuda']:9.2f} us",
                flush=True,
            )
    return results


def run_rocm(args: argparse.Namespace) -> list[Result]:
    output_norm = not args.no_output_norm
    results: list[Result] = []
    for num_blocks in args.num_blocks:
        for num_tokens in args.num_tokens:
            inputs = make_inputs(num_tokens)
            expected = reference(inputs, num_blocks, output_norm)
            actual = launch_rocm(inputs, num_blocks, args.write_block, output_norm)
            torch.accelerator.synchronize()
            torch.testing.assert_close(actual.float(), expected, atol=8e-2, rtol=3e-2)
            max_abs_err = (actual.float() - expected).abs().max().item()
            digest = hashlib.sha256(actual.view(torch.int16).cpu().numpy()).hexdigest()
            del expected
            median_us, p20_us, p80_us = benchmark(
                partial(launch_rocm, inputs, num_blocks, args.write_block, output_norm),
                args.warmup_ms,
                args.repeat_ms,
                args.cuda_graph,
            )
            results.append(
                Result(
                    num_tokens,
                    num_blocks,
                    "vllm_rocm",
                    median_us,
                    p20_us,
                    p80_us,
                    max_abs_err,
                    digest,
                )
            )
            print(
                f"blocks={num_blocks} tokens={num_tokens:5d}  "
                f"rocm={median_us:9.2f} us [{p20_us:.2f}, {p80_us:.2f}]  "
                f"max_abs_err={max_abs_err:.3g}",
                flush=True,
            )
    return results


def main() -> None:
    args = parse_args()
    if any(not 0 <= blocks <= MAX_BLOCKS for blocks in args.num_blocks):
        raise SystemExit(f"--num-blocks values must be in [0, {MAX_BLOCKS}]")
    torch.manual_seed(0)
    results = run_rocm(args) if current_platform.is_rocm() else run_nvidia(args)

    if args.output is not None:
        metadata = {
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "hip": torch.version.hip,
            "cuda_graph": args.cuda_graph,
            "write_block": args.write_block,
            "output_norm": not args.no_output_norm,
            "warmup_ms": args.warmup_ms,
            "repeat_ms": args.repeat_ms,
        }
        if current_platform.is_rocm():
            props = torch.cuda.get_device_properties(0)
            metadata["arch"] = props.gcnArchName
        args.output.write_text(
            json.dumps(
                {"metadata": metadata, "results": [asdict(item) for item in results]},
                indent=2,
            )
            + "\n"
        )
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
