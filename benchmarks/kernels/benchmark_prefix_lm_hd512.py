# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Non-causal PrefixLM segments at head_dim 512: prefix_lm_hd512_attention vs
Triton unified attention with mm_prefix_range (the path it replaces on SM80).

python benchmarks/kernels/benchmark_prefix_lm_hd512.py [--shapes 14848x14848,64x15000]

A shape QxK is one request whose last Q tokens form one PrefixLM block over K
keys (Q == K: a prefix block; Q < K: a question block after a cached prefix).
Layout follows the full-attention layers of Gemma 4 26B-A4B: 16 query heads,
2 KV heads, head_dim 512.
"""

import argparse

import torch

from vllm.triton_utils import triton
from vllm.v1.attention.backends.utils import compute_mm_prefix_range_tensor
from vllm.v1.attention.ops.prefix_lm_hd512 import prefix_lm_hd512_attention
from vllm.v1.attention.ops.triton_unified_attention import unified_attention

H, HKV, D, BS = 16, 2, 512, 16


def bench(sq: int, sk: int) -> None:
    nb = triton.cdiv(sk, BS)
    key_cache = torch.randn(nb, BS, HKV, D, dtype=torch.bfloat16, device="cuda")
    value_cache = torch.randn_like(key_cache)
    block_table = torch.randperm(nb, device="cuda").to(torch.int32)[None]
    q = torch.randn(sq, H, D, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(q)
    ranges = {0: [(0, sk - 1)] if sq == sk else [(0, sk - sq - 1), (sk - sq, sk - 1)]}
    mm = compute_mm_prefix_range_tensor(ranges, 1, q.device)
    cu_q = torch.tensor([0, sq], dtype=torch.int32, device="cuda")
    seq_k = torch.tensor([sk], dtype=torch.int32, device="cuda")

    def unified():
        unified_attention(
            q=q, k=key_cache, v=value_cache, out=out, cu_seqlens_q=cu_q,
            max_seqlen_q=sq, seqused_k=seq_k, max_seqlen_k=sk,
            softmax_scale=D**-0.5, causal=True, window_size=(-1, -1),
            block_table=block_table, softcap=0, q_descale=None,
            k_descale=None, v_descale=None, mm_prefix_range=mm,
        )  # fmt: skip

    def two_pass():
        prefix_lm_hd512_attention(
            q.transpose(0, 1), key_cache, value_cache, block_table[0], sk,
            out.transpose(0, 1), D**-0.5,
        )  # fmt: skip

    flops = 4 * sq * sk * D * H
    t_u = triton.testing.do_bench(unified)
    t_p = triton.testing.do_bench(two_pass)
    print(
        f"{sq:>6}x{sk:<6} unified {t_u:8.3f} ms ({flops / t_u / 1e9:5.1f} TFLOP/s)"
        f"  prefix_lm_hd512 {t_p:8.3f} ms ({flops / t_p / 1e9:5.1f} TFLOP/s)"
        f"  {t_u / t_p:4.2f}x"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--shapes",
        default="14848x14848,4096x4096,1024x15000,256x15000,64x15000,40x15000",
    )
    args = ap.parse_args()
    torch.manual_seed(0)
    print(torch.cuda.get_device_name())
    for spec in args.shapes.split(","):
        sq, sk = (int(x) for x in spec.split("x"))
        bench(sq, sk)


if __name__ == "__main__":
    main()
