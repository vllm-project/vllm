# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure dense ROCm MixedKV consumers without loading a model."""

import argparse
import csv
from functools import partial
from itertools import product
from time import perf_counter

import torch

from vllm.model_executor.layers.quantization.turboquant.centroids import (
    get_centroids,
)
from vllm.v1.attention.backends.turboquant_attn import _build_hadamard
from vllm.v1.attention.ops.rocm_mixed_kv.attention import (
    fused_attention,
    restored_attention,
    write_native,
)
from vllm.v1.attention.ops.rocm_mixed_kv.restore import (
    flash_restored_attention,
    plan_restoration,
)
from vllm.v1.attention.ops.triton_turboquant_store import triton_turboquant_store

CASES = (
    (1024, 1, 1),
    (4096, 1, 1),
    (32768, 1, 1),
    (32768, 1, 2),
    (32768, 1, 4),
    (16384, 1, 8),
    (32768, 2, 1),
    (32768, 8, 4),
    (32768, 16, 1),
    (32768, 128, 4),
    (32768, 512, 1),
)


def measure(func, repeats):
    for _ in range(2):
        func()
    torch.accelerator.synchronize()
    torch.accelerator.reset_peak_memory_stats()
    allocated = torch.accelerator.memory_allocated()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    wall_start = perf_counter()
    start.record()
    for _ in range(repeats):
        func()
    end.record()
    end.synchronize()
    wall_us = (perf_counter() - wall_start) * 1e6 / repeats
    return (
        start.elapsed_time(end) * 1e3 / repeats,
        wall_us,
        (torch.accelerator.max_memory_allocated() - allocated),
    )


def operations(head_dim, context, q_len, batch, fraction, tile, splits, block_kv):
    page_size = 16
    num_kv_heads = 8 if head_dim == 128 else 4
    num_heads = num_kv_heads * 4
    num_pages = context // page_size
    device = "cuda"
    cache = torch.empty(
        (batch * num_pages, page_size, num_kv_heads, head_dim + 6),
        dtype=torch.uint8,
        device=device,
    )
    shape = (batch * context, num_kv_heads, head_dim)
    key = torch.randn(shape, dtype=torch.bfloat16, device=device)
    value = torch.randn_like(key)
    query = torch.randn(
        (batch * q_len, num_heads, head_dim), dtype=key.dtype, device=device
    )
    slots = torch.arange(batch * context, dtype=torch.int64, device=device)
    table = torch.randperm(batch * num_pages, dtype=torch.int32, device=device)
    table = table.reshape(batch, num_pages)
    selected = int(num_pages * fraction)
    native_map = torch.full((batch * num_pages,), -1, dtype=torch.int32, device=device)
    native_kv = None
    if selected:
        native_map[table[:, -selected:]] = torch.arange(
            batch * selected, device=device, dtype=torch.int32
        ).reshape(batch, selected)
        native_shape = (batch * selected, page_size, num_kv_heads, head_dim)
        native_kv = (key.new_empty(native_shape), key.new_empty(native_shape))
        native_write = partial(write_native, key, value, native_kv, slots, native_map)
        native_write()
    else:
        native_map = None

    seq_lens = torch.full((batch,), context, device=device, dtype=torch.int32)
    query_starts = torch.arange(batch + 1, device=device, dtype=torch.int32) * q_len
    rotation = _build_hadamard(head_dim, device)
    centroids = get_centroids(head_dim, 4).to(device)
    midpoints = (centroids[1:] + centroids[:-1]) / 2
    triton_turboquant_store(
        key, value, cache, slots, rotation, midpoints, 4, head_dim // 2 + 2, 4
    )
    step_slots = (
        table[:, -1:].to(torch.int64) * page_size
        + torch.arange(min(page_size, q_len), device=device)
    ).flatten()
    step_key = key[: step_slots.numel()]
    step_value = value[: step_slots.numel()]
    packed_write = partial(
        triton_turboquant_store,
        step_key,
        step_value,
        cache,
        step_slots,
        rotation,
        midpoints,
        4,
        head_dim // 2 + 2,
        4,
    )

    args = (
        query,
        cache,
        native_kv,
        native_map,
        table,
        query_starts,
        seq_lens,
        rotation,
        centroids,
        head_dim**-0.5,
    )
    yield "fused", partial(fused_attention, *args, num_splits=splits, block_kv=block_kv)
    yield (
        "restore",
        partial(
            restored_attention,
            *args,
            max_seq_len=context,
            max_query_len=q_len,
            tile_tokens=tile,
        ),
    )

    def flash_restore():
        tiles = plan_restoration(
            list(range(0, (batch + 1) * q_len, q_len)),
            [context] * batch,
            tile,
            torch.device(device),
        )
        return flash_restored_attention(*args[:5], args[6], *args[8:], tiles, tile)

    yield "flash_restore", flash_restore
    yield "packed_write", packed_write
    yield "inline_packed_write", partial(packed_write, inline_hadamard=True)
    if native_kv is not None:
        yield (
            "native_write",
            partial(
                write_native, step_key, step_value, native_kv, step_slots, native_map
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--head-dims", nargs="+", type=int, default=[128])
    parser.add_argument("--native-fractions", nargs="+", type=float, default=[0.0625])
    parser.add_argument("--cases", nargs="+", type=int, default=list(range(len(CASES))))
    parser.add_argument("--tile-tokens", type=int, default=1024)
    parser.add_argument("--splits", nargs="+", type=int, default=[32])
    parser.add_argument("--block-kv", nargs="+", type=int, default=[4])
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["fused", "restore", "packed_write", "native_write"],
    )
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    torch.manual_seed(42)
    arch = torch.cuda.get_device_properties(0).gcnArchName
    with open(args.output, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "arch",
                "head_dim",
                "context",
                "query_len",
                "batch_size",
                "native_fraction",
                "tile_tokens",
                "splits",
                "block_kv",
                "stage",
                "gpu_us",
                "wall_us",
                "peak_temporary_bytes",
            ]
        )
        for dim, item, fraction, splits, block_kv in product(
            args.head_dims,
            args.cases,
            args.native_fractions,
            args.splits,
            args.block_kv,
        ):
            context, q_len, batch = CASES[item]
            for stage, run in operations(
                dim, context, q_len, batch, fraction, args.tile_tokens, splits, block_kv
            ):
                if stage not in args.stages:
                    continue
                writer.writerow(
                    [
                        arch,
                        dim,
                        context,
                        q_len,
                        batch,
                        fraction,
                        args.tile_tokens,
                        splits,
                        block_kv,
                        stage,
                        *measure(run, args.repeats),
                    ]
                )
                stream.flush()


if __name__ == "__main__":
    main()
