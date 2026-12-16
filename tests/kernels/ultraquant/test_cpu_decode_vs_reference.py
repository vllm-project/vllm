# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The AVX-512 UltraQuant decode kernel against `reference_ultraquant_attention`,
over a cache the CPU store wrote. With fp32 K/V the only gap left is the
vectorised `fast_exp`; one case covers the store's bf16 K rotation."""

from __future__ import annotations

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

from vllm import _cpu_ops as ops
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.ops.ultraquant.format import DEFAULT_CONSTANT_C, slot_size
from vllm.v1.attention.ops.ultraquant.reference import (
    hadamard_matrix,
    reference_ultraquant_attention,
)

pytestmark = pytest.mark.skipif(
    not torch.cpu._is_avx512_bf16_supported(), reason="requires AVX-512-BF16"
)

# The softmax's vectorised exp is an approximation; this is its whole budget.
_FAST_EXP_TOL = 5e-3


def _build_paged_cache(key, value, block_size):
    """Store [B, N, Hk, D] K/V into a fresh CPU paged cache."""
    batch, seq_len, num_kv_heads, head_dim = key.shape
    blocks_per_seq = (seq_len + block_size - 1) // block_size
    kv_cache = torch.zeros(
        batch * blocks_per_seq,
        num_kv_heads,
        block_size,
        slot_size(head_dim),
        dtype=torch.uint8,
    )
    block_table = torch.arange(batch * blocks_per_seq, dtype=torch.int32).view(
        batch, blocks_per_seq
    )
    slot_mapping = torch.arange(
        batch * blocks_per_seq * block_size, dtype=torch.int64
    ).view(batch, -1)[:, :seq_len]
    ops.ultraquant_store(
        key.reshape(-1, num_kv_heads, head_dim),
        value.reshape(-1, num_kv_heads, head_dim),
        kv_cache,
        slot_mapping.reshape(-1),
        hadamard_matrix(head_dim, key.device, torch.float32),
        DEFAULT_CONSTANT_C,
    )
    return kv_cache, block_table


def _decode(query, kv_cache, block_table, seq_lens, scale, sinks=None):
    out = torch.empty(query.shape, dtype=torch.float32)
    ops.ultraquant_decode_attention(
        query, kv_cache, block_table, seq_lens, out, scale, sinks
    )
    return out


def _rel_err(actual, expected):
    a, b = actual.float().reshape(-1), expected.float().reshape(-1)
    return ((a - b).norm() / b.norm()).item()


def _check_against_reference(
    *,
    lens: list[int],
    num_kv_heads: int,
    query_group_size: int,
    head_dim: int,
    kv_dtype: torch.dtype = torch.float32,
    with_sinks: bool = False,
    tol: float = _FAST_EXP_TOL,
) -> None:
    """Decode a batch of `lens` and check each row against a reference run on
    its own length, so a row ending mid-block cannot read the unwritten tail."""
    batch = len(lens)
    num_q_heads = num_kv_heads * query_group_size
    scale = head_dim**-0.5

    query = torch.randn(batch, num_q_heads, head_dim, dtype=torch.bfloat16)
    key = torch.randn(batch, max(lens), num_kv_heads, head_dim, dtype=kv_dtype)
    value = torch.randn_like(key)
    sinks = torch.randn(num_q_heads, dtype=torch.float32) if with_sinks else None

    kv_cache, block_table = _build_paged_cache(key, value, block_size=32)
    actual = _decode(
        query,
        kv_cache,
        block_table,
        torch.tensor(lens, dtype=torch.int32),
        scale,
        sinks,
    )

    for b, n in enumerate(lens):
        expected = reference_ultraquant_attention(
            query=query[b : b + 1],
            key=key[b : b + 1, :n],
            value=value[b : b + 1, :n],
            scale=scale,
            sinks=sinks,
        )
        assert _rel_err(actual[b : b + 1], expected) < tol, f"seq {b} (len {n})"


@pytest.mark.parametrize("num_kv_heads,query_group_size", [(1, 1), (8, 3), (2, 8)])
@pytest.mark.parametrize("seq_len", [1, 31, 128, 999])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_decode_matches_reference(num_kv_heads, query_group_size, seq_len, head_dim):
    set_random_seed(0xDEC0DE)
    _check_against_reference(
        lens=[seq_len] * 2,
        num_kv_heads=num_kv_heads,
        query_group_size=query_group_size,
        head_dim=head_dim,
    )


@pytest.mark.parametrize("lens", [[1, 33, 100], [32, 64, 96], [1, 1, 999]])
def test_decode_handles_ragged_seq_lens(lens):
    """Sequences that stop mid-block must not read the block's unwritten tail."""
    set_random_seed(0xAA)
    _check_against_reference(
        lens=lens, num_kv_heads=2, query_group_size=3, head_dim=128
    )


def test_decode_applies_sinks():
    set_random_seed(0x5151)
    _check_against_reference(
        lens=[64, 64],
        num_kv_heads=2,
        query_group_size=2,
        head_dim=128,
        with_sinks=True,
    )


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_decode_in_backend_precision(head_dim):
    """End to end on the precision the backend ships: the store rotates K in
    bf16, on top of the FP4 cache itself."""
    set_random_seed(0xB16)
    _check_against_reference(
        lens=[512, 512],
        num_kv_heads=2,
        query_group_size=3,
        head_dim=head_dim,
        kv_dtype=torch.bfloat16,
        tol=5e-2,
    )


@pytest.mark.parametrize("lens", [[4000], [4000, 700], [3000, 0]])
def test_decode_kv_split_matches_unsplit(lens):
    """With fewer (seq, KV head) items than threads each context is split
    across threads; merging the chunks must reproduce the single pass."""
    set_random_seed(0x5B17)
    prev = torch.get_num_threads()
    torch.set_num_threads(16)
    try:
        num_kv_heads, group, head_dim = 2, 3, 128
        num_q_heads = num_kv_heads * group
        query = torch.randn(len(lens), num_q_heads, head_dim).bfloat16()
        key = torch.randn(len(lens), max(lens), num_kv_heads, head_dim)
        kv_cache, block_table = _build_paged_cache(key, torch.randn_like(key), 32)
        seq_lens = torch.tensor(lens, dtype=torch.int32)
        sinks = torch.randn(num_q_heads)
        outs = []
        for split in (False, True):
            out = torch.empty(query.shape, dtype=torch.float32)
            ops.ultraquant_decode_attention(
                query, kv_cache, block_table, seq_lens, out, 0.1, sinks, split
            )
            outs.append(out)
    finally:
        torch.set_num_threads(prev)
    torch.testing.assert_close(outs[1], outs[0], atol=1e-5, rtol=1e-4)
    if 0 in lens:
        assert not outs[1][lens.index(0)].any()


def test_decode_reads_strided_query_and_writes_bf16():
    """The backend hands over a view into the fused QKV projection and its
    own bf16 output; neither may change the result beyond bf16 rounding."""
    set_random_seed(0x57)
    num_kv_heads, group, head_dim, seq_len = 2, 3, 128, 200
    num_q_heads = num_kv_heads * group
    qkv = torch.randn(2, num_q_heads + 2 * num_kv_heads, head_dim).bfloat16()
    query = qkv[:, :num_q_heads]
    key = torch.randn(2, seq_len, num_kv_heads, head_dim)
    kv_cache, block_table = _build_paged_cache(key, torch.randn_like(key), 32)
    lens = torch.full((2,), seq_len, dtype=torch.int32)

    want = _decode(query.contiguous(), kv_cache, block_table, lens, 0.1)
    got = torch.empty(query.shape, dtype=torch.bfloat16)
    ops.ultraquant_decode_attention(query, kv_cache, block_table, lens, got, 0.1, None)
    torch.testing.assert_close(got.float(), want, atol=0, rtol=2**-8)
