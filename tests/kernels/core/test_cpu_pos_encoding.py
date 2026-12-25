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
