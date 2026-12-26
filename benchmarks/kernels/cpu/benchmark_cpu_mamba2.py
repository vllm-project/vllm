# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the Mamba2 CPU ops on the call paths MambaMixer2 uses.

Inputs mirror the mixer: x/B/C/dt are strided views of one in_proj output,
the conv state uses the SD layout, and the SSM state is indexed by slot.
"""

import time

import numpy as np
import torch

from vllm.config.mamba import MambaConfig
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.mamba.ops.ssd_combined import (
    mamba_chunk_scan_combined_varlen,
)
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import CPUSSUBackend
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.mamba2_attn import compute_varlen_chunk_metadata


class Mamba2Shapes:
    def __init__(self, args):
        self.nheads = args.num_heads
        self.headdim = args.head_dim
        self.ngroups = args.n_groups
        self.dstate = args.state_size
        self.width = args.conv_kernel
        self.chunk_size = args.chunk_size
        self.intermediate = self.nheads * self.headdim
        self.conv_dim = self.intermediate + 2 * self.ngroups * self.dstate
        # in_proj output: [gate | x B C | dt]
        self.proj_dim = self.intermediate + self.conv_dim + self.nheads


def make_layer(s: Mamba2Shapes, num_slots: int, ssm_dtype: torch.dtype):
    dtype = torch.bfloat16
    layer = {
        "conv_weight": torch.randn(s.conv_dim, s.width, dtype=dtype) * 0.5,
        "conv_bias": torch.randn(s.conv_dim, dtype=dtype) * 0.1,
        "A": -torch.rand(s.nheads, dtype=torch.float32) * 4 - 0.5,
        "D": torch.randn(s.nheads, dtype=dtype),
        "dt_bias": torch.randn(s.nheads, dtype=dtype) * 0.5,
        # SD layout: memory (slots, width-1, dim), viewed as (slots, dim, width-1)
        "conv_state": torch.randn(
            num_slots, s.width - 1, s.conv_dim, dtype=dtype
        ).transpose(-1, -2),
        "ssm_state": torch.randn(
            num_slots, s.nheads, s.headdim, s.dstate, dtype=ssm_dtype
        )
        * 0.1,
    }
    return layer


def split_proj(s: Mamba2Shapes, proj: torch.Tensor):
    xbc = proj[:, s.intermediate : s.intermediate + s.conv_dim]
    dt = proj[:, s.intermediate + s.conv_dim :]
    return xbc, dt


def time_fn(fn, warmup: int, iters: int, trials: int) -> float:
    """Geomean over trials of per-trial median latency, in ms."""
    medians = []
    for _ in range(trials):
        for _ in range(warmup):
            fn()
        times = []
        for _ in range(iters):
            start = time.perf_counter_ns()
            fn()
            times.append((time.perf_counter_ns() - start) / 1e6)
        medians.append(np.median(times))
    return float(np.exp(np.mean(np.log(medians))))


def bench_prefill(s, args, seq_len: int, num_seqs: int, ssm_dtype):
    total = seq_len * num_seqs
    layer = make_layer(s, num_seqs + 1, ssm_dtype)
    proj = torch.randn(total, s.proj_dim, dtype=torch.bfloat16)
    xbc, dt = split_proj(s, proj)
    query_start_loc = torch.arange(0, total + 1, seq_len, dtype=torch.int32)
    cache_indices = torch.arange(1, num_seqs + 1, dtype=torch.int32)
    has_initial_state = torch.zeros(num_seqs, dtype=torch.bool)

    def conv():
        return causal_conv1d_fn(
            xbc.transpose(0, 1),
            layer["conv_weight"],
            layer["conv_bias"],
            activation="silu",
            conv_states=layer["conv_state"],
            has_initial_state=has_initial_state,
            cache_indices=cache_indices,
            metadata=None,
            query_start_loc=query_start_loc,
        )

    conv_out = conv().transpose(0, 1)
    x = conv_out[:, : s.intermediate]
    B = conv_out[:, s.intermediate : s.intermediate + s.ngroups * s.dstate]
    C = conv_out[:, s.intermediate + s.ngroups * s.dstate :]

    cu_chunk, last_chunk, seq_idx = compute_varlen_chunk_metadata(
        query_start_loc, s.chunk_size
    )
    out = torch.empty(total, s.nheads, s.headdim, dtype=torch.bfloat16)

    def scan():
        mamba_chunk_scan_combined_varlen(
            x.view(total, s.nheads, s.headdim),
            dt,
            layer["A"],
            B.view(total, s.ngroups, s.dstate),
            C.view(total, s.ngroups, s.dstate),
            s.chunk_size,
            D=layer["D"],
            z=None,
            dt_bias=layer["dt_bias"],
            seq_idx=seq_idx,
            cu_seqlens=query_start_loc,
            cu_chunk_seqlens=cu_chunk,
            last_chunk_indices=last_chunk,
            initial_states=None,
            return_intermediate_states=False,
            dt_softplus=True,
            dt_limit=(0.0, float("inf")),
            out=out,
            state_dtype=layer["ssm_state"].dtype,
            final_states_out=layer["ssm_state"],
            final_state_indices=cache_indices,
        )

    w, it, tr = args.warmup, args.iters, args.trials
    return time_fn(conv, w, it, tr), time_fn(scan, w, it, tr)


def bench_decode(s, args, batch: int, ssm_dtype):
    layer = make_layer(s, batch + 1, ssm_dtype)
    proj = torch.randn(batch, s.proj_dim, dtype=torch.bfloat16)
    xbc, dt = split_proj(s, proj)
    state_indices = torch.arange(1, batch + 1, dtype=torch.int32)

    def conv():
        return causal_conv1d_update(
            xbc,
            layer["conv_state"],
            layer["conv_weight"],
            layer["conv_bias"],
            "silu",
            conv_state_indices=state_indices,
        )

    conv_out = conv()
    x = conv_out[:, : s.intermediate].view(batch, s.nheads, s.headdim)
    B = conv_out[:, s.intermediate : s.intermediate + s.ngroups * s.dstate]
    C = conv_out[:, s.intermediate + s.ngroups * s.dstate :]
    A_d = layer["A"][:, None, None].expand(-1, s.headdim, s.dstate)
    dt_d = dt[:, :, None].expand(-1, -1, s.headdim)
    dt_bias = layer["dt_bias"][:, None].expand(-1, s.headdim)
    D_d = layer["D"][:, None].expand(-1, s.headdim)
    out = torch.empty(batch, s.nheads, s.headdim, dtype=torch.bfloat16)
    ssu_backend = CPUSSUBackend(MambaConfig())

    def ssu():
        ssu_backend(
            layer["ssm_state"],
            x,
            dt_d,
            A_d,
            B.view(batch, s.ngroups, s.dstate),
            C.view(batch, s.ngroups, s.dstate),
            D_d,
            dt_bias,
            dt_softplus=True,
            state_batch_indices=state_indices,
            out=out,
        )

    w, it, tr = args.warmup, args.iters, args.trials
    return time_fn(conv, w, it, tr), time_fn(ssu, w, it, tr)


@torch.inference_mode()
def main(args):
    set_random_seed(args.seed)
    s = Mamba2Shapes(args)
    ssm_dtype = getattr(torch, args.ssm_dtype)
    print(
        f"threads={torch.get_num_threads()} heads={s.nheads}x{s.headdim} "
        f"groups={s.ngroups} state={s.dstate} conv_dim={s.conv_dim} "
        f"ssm_state={args.ssm_dtype}"
    )
    print(f"{'case':<24}{'conv (ms)':>12}{'ssm (ms)':>12}")
    for num_seqs in args.prefill_num_seqs:
        for seq_len in args.prefill_seq_lens:
            conv_ms, scan_ms = bench_prefill(s, args, seq_len, num_seqs, ssm_dtype)
            case = f"prefill {num_seqs}x{seq_len}"
            print(f"{case:<24}{conv_ms:>12.3f}{scan_ms:>12.3f}")
    for batch in args.decode_batch_sizes:
        conv_ms, ssu_ms = bench_decode(s, args, batch, ssm_dtype)
        case = f"decode bs={batch}"
        print(f"{case:<24}{conv_ms:>12.3f}{ssu_ms:>12.3f}")


if __name__ == "__main__":
    parser = FlexibleArgumentParser(description="Benchmark Mamba2 CPU ops.")
    parser.add_argument("--num-heads", type=int, default=64)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--n-groups", type=int, default=8)
    parser.add_argument("--state-size", type=int, default=128)
    parser.add_argument("--conv-kernel", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument(
        "--ssm-dtype", choices=["float32", "bfloat16"], default="float32"
    )
    parser.add_argument(
        "--prefill-seq-lens", type=int, nargs="+", default=[512, 2048, 8192]
    )
    parser.add_argument("--prefill-num-seqs", type=int, nargs="+", default=[1, 8])
    parser.add_argument(
        "--decode-batch-sizes", type=int, nargs="+", default=[1, 16, 64]
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args())
