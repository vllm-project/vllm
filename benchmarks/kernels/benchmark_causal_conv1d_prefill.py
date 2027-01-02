# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""causal_conv1d_fn prefill: BLOCK_M=8 vs the SM103 large-tile selection.

`base` runs with metadata holding only the BLOCK_M=8 schedule, which forces
BLOCK_M=8; `tuned` runs with the full metadata, so it takes BLOCK_M=32 where the
SM103 gate passes (`gate` column). Prompts alternate fresh and continued
(initial conv state), each owning a scattered slot of a bf16 conv-state pool.
Kernel times are do_bench medians; `meta8 us` / `meta us` are the host cost of
building the per-step metadata with only the BLOCK_M=8 entry / all entries for
this device.
"""

import argparse
import time
from types import SimpleNamespace

import torch

import vllm.v1.attention.backends.utils as backend_utils
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
from vllm.triton_utils import triton

WIDTH = 4
DEFAULT_DIMS = [7680, 12800, 3200]
DEFAULT_BATCHES = [
    "1x4096",
    "1x8192",
    "1x32768",
    "8x4096",
    "32x1024",
    "64x512",
    "256x128",
    "512x32",
    "1000x20",
    "2000x9",
    "1x16384+128x64",
]


def parse_batch(spec: str) -> list[int]:
    lens: list[int] = []
    for term in spec.split("+"):
        count, length = (int(v) for v in term.split("x"))
        lens += [length] * count
    return lens


def make_inputs(dim: int, lens: list[int], seed: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    num_tokens = sum(lens)
    x = torch.randn(num_tokens, dim, generator=gen, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(dim, WIDTH, generator=gen, device="cuda") * 0.5
    pool = torch.randn(
        len(lens) + 1,
        WIDTH - 1,
        dim,
        generator=gen,
        device="cuda",
        dtype=torch.bfloat16,
    )
    qsl_cpu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()]).int()
    slots = torch.randperm(len(lens), generator=torch.Generator().manual_seed(seed))
    return SimpleNamespace(
        x=x.transpose(0, 1),
        weight=weight,
        pool=pool,
        query_start_loc=qsl_cpu.cuda(),
        query_start_loc_cpu=qsl_cpu,
        cache_indices=(slots + 1).int().cuda(),
        has_initial_state=torch.arange(len(lens), device="cuda") % 2 == 1,
    )


def build_metadata(c, block_ms: tuple[int, ...]) -> SimpleNamespace:
    nums_dict, batch_ptr, offset_ptr = backend_utils.compute_causal_conv1d_metadata(
        c.query_start_loc_cpu, device=c.x.device
    )
    nums_dict = {bm: v for bm, v in nums_dict.items() if bm in block_ms}
    return SimpleNamespace(
        nums_dict=nums_dict, batch_ptr=batch_ptr, token_chunk_offset_ptr=offset_ptr
    )


def run(c, pool: torch.Tensor, metadata) -> torch.Tensor:
    return causal_conv1d_fn(
        c.x,
        c.weight,
        None,
        conv_states=pool.transpose(-1, -2),
        query_start_loc=c.query_start_loc,
        cache_indices=c.cache_indices,
        has_initial_state=c.has_initial_state,
        activation="silu",
        metadata=metadata,
    )


def metadata_host_us(c, block_ms: tuple[int, ...], iters: int = 50) -> float:
    orig = backend_utils.causal_conv1d_block_ms
    backend_utils.causal_conv1d_block_ms = lambda: block_ms
    try:
        torch.accelerator.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            backend_utils.compute_causal_conv1d_metadata(
                c.query_start_loc_cpu, device=c.x.device
            )
        elapsed = time.perf_counter() - start
        torch.accelerator.synchronize()
    finally:
        backend_utils.causal_conv1d_block_ms = orig
    return elapsed / iters * 1e6


def bench_case(dim: int, spec: str, args: argparse.Namespace) -> None:
    c = make_inputs(dim, parse_batch(spec))
    all_block_ms = backend_utils.causal_conv1d_block_ms()
    base_meta = build_metadata(c, (8,))
    tuned_meta = build_metadata(c, all_block_ms)
    num_tokens = c.x.shape[1]
    gate = (
        32 in all_block_ms
        and triton.cdiv(num_tokens, 32) * triton.cdiv(dim, 256) >= 6144
    )

    base_pool, tuned_pool = c.pool.clone(), c.pool.clone()
    base_out = run(c, base_pool, base_meta)
    tuned_out = run(c, tuned_pool, tuned_meta)
    exact = torch.equal(base_out, tuned_out) and torch.equal(base_pool, tuned_pool)

    pool = c.pool.clone()
    base_ms, tuned_ms = (
        triton.testing.do_bench(
            lambda m=m: run(c, pool, m),
            warmup=args.warmup_ms,
            rep=args.rep_ms,
            return_mode="median",
        )
        for m in (base_meta, tuned_meta)
    )
    meta_base = metadata_host_us(c, (8,))
    meta_all = metadata_host_us(c, all_block_ms)
    print(
        f"{dim:>6} {spec:>16} {num_tokens:>7} {str(gate):>5} {str(exact):>5} "
        f"{base_ms * 1e3:>9.2f} {tuned_ms * 1e3:>9.2f} {base_ms / tuned_ms:>6.2f}x "
        f"{meta_base:>8.1f} {meta_all:>7.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", type=int, nargs="+", default=DEFAULT_DIMS)
    parser.add_argument("--batches", nargs="+", default=DEFAULT_BATCHES)
    parser.add_argument("--warmup-ms", type=int, default=25)
    parser.add_argument("--rep-ms", type=int, default=200)
    args = parser.parse_args()

    block_ms = backend_utils.causal_conv1d_block_ms()
    print(f"{torch.cuda.get_device_name()}, BLOCK_M values {block_ms}")
    print(
        f"{'dim':>6} {'batch':>16} {'tokens':>7} {'gate':>5} {'exact':>5} "
        f"{'base us':>9} {'tuned us':>9} {'speedup':>7} {'meta8 us':>8} {'meta us':>7}"
    )
    with torch.inference_mode():
        for dim in args.dims:
            for spec in args.batches:
                bench_case(dim, spec, args)


if __name__ == "__main__":
    main()
