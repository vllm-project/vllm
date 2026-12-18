# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

DTYPES = [torch.bfloat16, torch.float32]
# The kernel rotates in fp32 and rounds once, forward_native rounds after each
# bf16 op; same bf16 tolerance as the rotary_embedding IR op.
TOLERANCES = {torch.bfloat16: dict(atol=3e-2, rtol=2e-2), torch.float32: {}}
HEAD_SIZES = [64, 128]
NUM_HEADS = [(16, 8), (4, 1)]
NUM_TOKENS = [83]
SEEDS = [0]


def _flat(num_tokens: int, num_heads: int, head_size: int, dtype: torch.dtype):
    # [num_tokens, num_heads * head_size]
    return torch.randn(num_tokens, num_heads * head_size, dtype=dtype)


def _per_head(num_tokens: int, num_heads: int, head_size: int, dtype: torch.dtype):
    # [num_tokens, num_heads, head_size], e.g. after a per-head q/k norm
    return torch.randn(num_tokens, num_heads, head_size, dtype=dtype)


def _sliced(num_tokens: int, num_heads: int, head_size: int, dtype: torch.dtype):
    # [num_tokens, num_heads, head_size] view of a wider buffer
    x = torch.randn(num_tokens, num_heads, head_size + 64, dtype=dtype)
    return x[..., :head_size]


def _mla_key(num_tokens: int, num_heads: int, head_size: int, dtype: torch.dtype):
    # [num_tokens, 1, head_size] view of the rope part of the latent cache, as
    # in MLA; its head stride differs from the query's
    x = torch.randn(num_tokens, 512 + head_size, dtype=dtype)
    return x.split([512, head_size], dim=-1)[1].unsqueeze(1)


@pytest.mark.parametrize(
    "query_fn,key_fn",
    [
        (_flat, _flat),
        (_per_head, _per_head),
        (_sliced, _sliced),
        (_sliced, _mla_key),
    ],
)
@pytest.mark.parametrize("is_neox_style", [True, False])
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@torch.inference_mode()
def test_cpu_rotary_embedding(
    default_vllm_config,
    query_fn,
    key_fn,
    is_neox_style: bool,
    head_size: int,
    num_heads: tuple[int, int],
    num_tokens: int,
    dtype: torch.dtype,
    seed: int,
) -> None:
    set_random_seed(seed)
    num_q_heads, num_kv_heads = num_heads
    rope = get_rope(
        head_size,
        max_position=4096,
        is_neox_style=is_neox_style,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6},
        dtype=dtype,
    )
    positions = torch.randint(0, 4096, (num_tokens,))
    query = query_fn(num_tokens, num_q_heads, head_size, dtype)
    key = key_fn(num_tokens, num_kv_heads, head_size, dtype)

    ref_query, ref_key = rope.forward_native(positions, query.clone(), key.clone())
    # forward_cpu rotates query and key in place.
    out_query, out_key = rope.forward_cpu(positions, query, key)

    torch.testing.assert_close(out_query, ref_query, **TOLERANCES[dtype])
    torch.testing.assert_close(out_key, ref_key, **TOLERANCES[dtype])


@torch.inference_mode()
def test_cpu_rotary_embedding_rejects_token_mismatch(default_vllm_config) -> None:
    # A token count that does not match positions must raise instead of
    # indexing past the end of query.
    head_size = 64
    rope = get_rope(
        head_size,
        max_position=4096,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6},
        dtype=torch.float32,
    )
    positions = torch.arange(8)
    query = torch.randn(1, 8, 4 * head_size)
    key = torch.randn(1, 8, 4 * head_size)
    with pytest.raises(RuntimeError, match="same number of tokens"):
        rope.forward_cpu(positions, query, key)


def _noncollapsible_batch_view(x: torch.Tensor) -> torch.Tensor:
    # Same logical values, but stride(0) != seq_len * stride(1).
    return x.transpose(0, 1).contiguous().transpose(0, 1)


@pytest.mark.parametrize("is_neox_style", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("strided", ["q", "k", "qk"])
@pytest.mark.parametrize("flat", [False, True])
@torch.inference_mode()
def test_cpu_rotary_embedding_noncollapsible_batch_stride(
    default_vllm_config,
    is_neox_style: bool,
    dtype: torch.dtype,
    strided: str,
    flat: bool,
) -> None:
    """Rotate a non-collapsible batch-stride view using both strides.

    A [seq_len, batch_size, ...] storage transposed to [batch_size, seq_len, ...]
    has stride(0) != seq_len * stride(1), so the token row must be computed as
    batch_idx * stride(0) + seq_idx * stride(1).
    """
    batch_size, seq_len = 2, 3
    num_heads, num_kv_heads = 2, 1
    head_size, rotary_dim = 64, 32
    set_random_seed(0)
    rope = get_rope(
        head_size,
        max_position=8,
        is_neox_style=is_neox_style,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000,
            "partial_rotary_factor": rotary_dim / head_size,
        },
        dtype=dtype,
    )
    positions = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int64)

    if flat:
        q_shape = (batch_size, seq_len, num_heads * head_size)
        k_shape = (batch_size, seq_len, num_kv_heads * head_size)
    else:
        q_shape = (batch_size, seq_len, num_heads, head_size)
        k_shape = (batch_size, seq_len, num_kv_heads, head_size)
    q_contig = torch.randn(q_shape, dtype=dtype)
    k_contig = torch.randn(k_shape, dtype=dtype)

    ref_q, ref_k = rope.forward_static(
        positions,
        q_contig.clone(),
        k_contig.clone(),
        head_size,
        rotary_dim,
        rope.cos_sin_cache,
        is_neox_style,
    )

    q = (
        _noncollapsible_batch_view(q_contig)
        if strided in ("q", "qk")
        else q_contig.clone()
    )
    k = (
        _noncollapsible_batch_view(k_contig)
        if strided in ("k", "qk")
        else k_contig.clone()
    )
    if strided in ("q", "qk"):
        assert q.stride(0) != seq_len * q.stride(1)
    if strided in ("k", "qk"):
        assert k.stride(0) != seq_len * k.stride(1)

    out_q, out_k = rope.forward_cpu(positions, q, k)
    torch.testing.assert_close(out_q, ref_q, **TOLERANCES[dtype])
    torch.testing.assert_close(out_k, ref_k, **TOLERANCES[dtype])
