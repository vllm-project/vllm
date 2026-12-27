# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""octave3_mla under decode context parallelism: each rank attends its share
of a token's top-k packed rows and returns an LSE; merging the per-rank
(output, LSE) pairs must equal attention over all the selected rows."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="octave3_mla kernels are ROCm-only"
)

LATENT, ROPE, HEADS, BLOCK, NBLK, TOPK = 512, 64, 16, 64, 8, 96
HEAD = LATENT + ROPE


def _merge(outs, lses):
    lse = torch.stack(lses)
    w = torch.exp(lse - lse.max(0).values)
    return (torch.stack(outs).float() * w[..., None]).sum(0) / w.sum(0)[..., None]


@pytest.mark.parametrize("kernel", ["prefill_ragged", "decode_split_k"])
def test_octave3_rank_shards_merge_to_full_attention(kernel):
    from vllm.v1.attention.ops.octave_mla import row_bytes
    from vllm.v1.attention.ops.octave_mla.read import expand_octave3_rows
    from vllm.v1.attention.ops.octave_mla.store import store_octave3_mla
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        _rocm_sparse_attn_prefill_ragged_triton,
        rocm_sparse_attn_decode_bf16,
    )

    torch.manual_seed(0)
    dev = "cuda"
    num_slots = NBLK * BLOCK
    cache = torch.zeros(NBLK, BLOCK, row_bytes(HEAD), dtype=torch.uint8, device=dev)
    slots = torch.arange(num_slots, device=dev)
    kv_c = torch.randn(num_slots, LATENT, device=dev, dtype=torch.bfloat16)
    k_pe = torch.randn(num_slots, ROPE, device=dev, dtype=torch.bfloat16)
    store_octave3_mla(kv_c, slots, cache, k_pe)
    flat = cache.view(num_slots, -1)
    rows = expand_octave3_rows(flat, slots, HEAD).float()

    num_tokens = 3
    q = torch.randn(num_tokens, HEADS, HEAD, device=dev, dtype=torch.bfloat16)
    scale = HEAD**-0.5
    sel = torch.stack([torch.randperm(num_slots, device=dev)[:TOPK] for _ in range(3)])

    ref = torch.softmax(q.float() @ rows[sel].transpose(1, 2) * scale, -1)
    ref = ref @ rows[sel][..., :LATENT]

    outs, lses = [], []
    # Two "ranks", each owning an uneven share of every token's selection.
    for shard in (sel[:, :37], sel[:, 37:]):
        idx = shard.reshape(-1).to(torch.int32)
        indptr = torch.arange(num_tokens + 1, device=dev, dtype=torch.int32)
        indptr *= shard.shape[1]
        out = torch.empty(num_tokens, HEADS, LATENT, device=dev, dtype=torch.bfloat16)
        lse = torch.empty(num_tokens, HEADS, device=dev, dtype=torch.float32)
        if kernel == "prefill_ragged":
            _rocm_sparse_attn_prefill_ragged_triton(
                q=q,
                kv=flat,
                indices=idx,
                indptr=indptr,
                scale=scale,
                attn_sink=None,
                nope_head_dim=LATENT,
                rope_head_dim=ROPE,
                out=out,
                packed_kv=2,
                lse=lse,
            )
        else:
            rocm_sparse_attn_decode_bf16(
                q=q,
                kv=flat.unsqueeze(1),
                scale=scale,
                head_dim=HEAD,
                nope_head_dim=LATENT,
                rope_head_dim=ROPE,
                attn_sink=None,
                output=out,
                ragged_indices=idx,
                ragged_indptr=indptr,
                num_splits=4,
                kv_cache_dtype="octave3_mla",
                lse=lse,
            )
        outs.append(out)
        lses.append(lse)

    merged = _merge(outs, lses)
    err = ((merged - ref).abs().max() / ref.abs().max()).item()
    assert err < 2e-2, f"max rel err {err:.3e}"
