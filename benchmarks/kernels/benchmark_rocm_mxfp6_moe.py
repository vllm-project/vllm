# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the gfx950 native MXFP6 W6A16 MoE experts against the bf16
`TritonExperts` and the OCP MX emulation experts they replace.

Layers are cycled through copies larger than the last-level cache, and each
measurement replays a CUDA graph, so the numbers are cold-weight times.

Usage:
    python benchmarks/kernels/benchmark_rocm_mxfp6_moe.py
    python benchmarks/kernels/benchmark_rocm_mxfp6_moe.py --m 1 8 32 --no-emulation
"""

import argparse

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    ocp_mx_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
    OCP_MXQuantizationEmulationTritonExperts,
)
from vllm.model_executor.layers.fused_moe.experts.rocm_mxfp6_moe import (
    RocmMxfp6Experts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.quantization.utils.mxfp6_utils import dequant_mxfp6
from vllm.v1.worker.workspace import init_workspace_manager

# (experts, top-k, hidden, intermediate) of Qwen3-30B-A3B, Qwen3-235B-A22B (TP4)
# and Mixtral-8x7B.
SHAPES = [(128, 8, 2048, 768), (128, 8, 4096, 384), (8, 2, 4096, 14336)]
ROTATE_BYTES = 1 << 30


def bench(fn, n_copies: int, iters: int = 20) -> float:
    """Mean microseconds per call of fn(i) over copies i, from a CUDA graph."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())  # inputs, routing
    with torch.cuda.stream(stream):
        for i in range(n_copies):
            fn(i)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for i in range(n_copies):
                fn(i)
    torch.accelerator.synchronize()
    graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.accelerator.synchronize()
    return start.elapsed_time(end) * 1e3 / (iters * n_copies)


def _mxfp6(e: int, n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    w = torch.randint(0, 256, (e, n, k * 3 // 4), dtype=torch.uint8, device="cuda")
    s = torch.randint(118, 126, (e, n, k // 32), dtype=torch.uint8, device="cuda")
    return w, s


def _kernel(experts_cls, moe_config, quant_config) -> mk.FusedMoEKernel:
    return mk.FusedMoEKernel(
        MoEPrepareAndFinalizeNoDPEPModular(), experts_cls(moe_config, quant_config)
    )


def bench_shape(args: argparse.Namespace, E: int, topk: int, H: int, inter: int):
    weight_dtype = f"mxfp6_{args.fmt}"
    n_copies = max(2, ROTATE_BYTES // (E * 3 * H * inter * 2))
    moe_config = FusedMoEConfig(
        num_experts=E,
        experts_per_token=topk,
        hidden_dim=H,
        intermediate_size=inter,
        num_local_experts=E,
        num_logical_experts=E,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=max(args.m),
    )
    # Per copy: (native kernel, its w13, w2), (emulation...), (bf16...).
    runs: dict[str, list[tuple]] = {"native": [], "emulation": [], "bf16": []}
    bf16_kernel = _kernel(TritonExperts, moe_config, FUSED_MOE_UNQUANTIZED_CONFIG)
    for _ in range(n_copies):
        (w13, s13), (w2, s2) = _mxfp6(E, 2 * inter, H), _mxfp6(E, H, inter)
        runs["bf16"].append(
            (bf16_kernel, *(
                dequant_mxfp6(w, s, torch.bfloat16, f"fp6_{args.fmt}")
                for w, s in ((w13, s13), (w2, s2))
            ))
        )  # fmt: skip
        layer = torch.nn.Module()
        params = {"w13_weight": w13, "w2_weight": w2}
        params |= {"w13_weight_scale": s13, "w2_weight_scale": s2}
        for name, t in params.items():
            p = torch.nn.Parameter(t.clone(), requires_grad=False)
            layer.register_parameter(name, p)
        quant_config = ocp_mx_moe_quant_config(None, s13, s2, weight_dtype=weight_dtype)
        native = _kernel(RocmMxfp6Experts, moe_config, quant_config)
        native.fused_experts.process_weights_after_loading(layer)
        runs["native"].append((native, layer.w13_weight, layer.w2_weight))
        if args.emulation:
            quant_config = ocp_mx_moe_quant_config(
                None, s13, s2, weight_dtype=weight_dtype
            )
            emu = _kernel(
                OCP_MXQuantizationEmulationTritonExperts, moe_config, quant_config
            )
            runs["emulation"].append((emu, w13, w2))

    for M in args.m:
        x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda")
        score = torch.softmax(torch.randn(M, E, device="cuda"), dim=-1)
        topk_weights, topk_ids = torch.topk(score, topk)
        topk_ids = topk_ids.to(torch.int32)
        t = {}
        for name, copies in runs.items():
            if copies:

                def run(i, copies=copies, x=x, tw=topk_weights, ti=topk_ids):
                    kernel, w1, w2 = copies[i]
                    return kernel.apply(
                        hidden_states=x, w1=w1, w2=w2, topk_weights=tw,
                        topk_ids=ti, activation=MoEActivation.SILU,
                        global_num_experts=E, expert_map=None,
                        apply_router_weight_on_input=False,
                    )  # fmt: skip

                t[name] = bench(run, n_copies)
        line = (
            f"E={E:3d} topk={topk} H={H:5d} I={inter:5d} M={M:5d}  "
            f"bf16 {t['bf16']:8.1f} us  mxfp6 {t['native']:8.1f} us "
            f"({t['bf16'] / t['native']:4.2f}x)"
        )
        if "emulation" in t:
            line += f"  emulation {t['emulation']:8.1f} us"
        print(line, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--m", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64, 128, 256, 1024, 4096]
    )
    parser.add_argument("--fmt", choices=["e2m3", "e3m2"], default="e2m3")
    parser.add_argument(
        "--no-emulation", dest="emulation", action="store_false",
        help="skip the (slow) emulation experts",
    )  # fmt: skip
    args = parser.parse_args()
    init_workspace_manager(torch.device("cuda"))
    with set_current_vllm_config(VllmConfig()):
        for shape in SHAPES:
            bench_shape(args, *shape)
            torch.accelerator.empty_cache()
