# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the UltraQuant prefill of a long chunk after a cached prefix."""

import pytest
import torch

from tests.config_utils import create_test_vllm_config
from vllm.config import set_current_vllm_config
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends import ultraquant_attn
from vllm.v1.attention.backends.turboquant_attn import TurboQuantMetadata
from vllm.v1.attention.backends.ultraquant_attn import UltraQuantAttentionImpl
from vllm.v1.attention.ops.ultraquant.format import slot_size
from vllm.v1.attention.ops.ultraquant.reference import (
    hadamard_matrix,
    ultraquant_encode_decode,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA/HIP device"
)

NUM_HEADS = 4
HEAD_SIZE = 128
BLOCK_SIZE = 32
CACHED_LEN = 96
SEQ_LEN = 256


def _reference_attention(query, key, value, scale):
    """Attention in fp32: the prefix is lossy, the current chunk is exact."""
    hadamard = hadamard_matrix(HEAD_SIZE, query.device)
    q = query.float() @ hadamard
    k = key.float() @ hadamard
    v = value.float()
    k[:CACHED_LEN] = ultraquant_encode_decode(key[:CACHED_LEN])
    v[:CACHED_LEN] = ultraquant_encode_decode(value[:CACHED_LEN], rotate=False)

    # Neighbouring query heads share a KV head.
    num_kv_heads = key.shape[1]
    kv_head = torch.arange(NUM_HEADS) // (NUM_HEADS // num_kv_heads)
    k, v = k[:, kv_head], v[:, kv_head]

    out = torch.empty_like(q)
    for i in range(SEQ_LEN - CACHED_LEN):
        end = CACHED_LEN + i + 1
        scores = torch.einsum("hd,khd->hk", q[i], k[:end]) * scale
        out[i] = torch.einsum("hk,khd->hd", scores.softmax(-1), v[:end])
    return out


@pytest.mark.parametrize("use_flash_attn", [False, True])
@pytest.mark.parametrize("num_kv_heads", [4, 2, 1])
def test_long_chunk_matches_reference(
    monkeypatch, workspace_init, num_kv_heads, use_flash_attn
):
    if use_flash_attn and not ultraquant_attn._HAS_FLASH_ATTN:
        pytest.skip("flash_attn is not installed")
    # Cover the SDPA fallback on machines that have flash_attn too.
    monkeypatch.setattr(ultraquant_attn, "_HAS_FLASH_ATTN", use_flash_attn)
    set_random_seed(0)
    device = torch.device("cuda")
    scale = HEAD_SIZE**-0.5
    chunk_len = SEQ_LEN - CACHED_LEN
    num_blocks = SEQ_LEN // BLOCK_SIZE

    with set_current_vllm_config(create_test_vllm_config()):
        impl = UltraQuantAttentionImpl(
            num_heads=NUM_HEADS,
            head_size=HEAD_SIZE,
            scale=scale,
            num_kv_heads=num_kv_heads,
            kv_cache_dtype="ultraquant_4bit",
        )

    key = torch.randn(
        SEQ_LEN, num_kv_heads, HEAD_SIZE, dtype=torch.float16, device=device
    )
    value = torch.randn_like(key)
    query = torch.randn(
        chunk_len, NUM_HEADS, HEAD_SIZE, dtype=torch.float16, device=device
    )
    kv_cache = torch.zeros(
        num_blocks,
        BLOCK_SIZE,
        num_kv_heads,
        slot_size(HEAD_SIZE),
        dtype=torch.uint8,
        device=device,
    ).transpose(1, 2)
    slots = torch.arange(SEQ_LEN, dtype=torch.int64, device=device)

    layer = torch.nn.Module()
    impl.do_kv_cache_update(layer, key, value, kv_cache, slots)
    actual = impl.forward(
        layer,
        query,
        key[CACHED_LEN:],
        value[CACHED_LEN:],
        kv_cache,
        TurboQuantMetadata(
            seq_lens=torch.tensor([SEQ_LEN], dtype=torch.int32, device=device),
            slot_mapping=slots[CACHED_LEN:],
            block_table=torch.arange(
                num_blocks, dtype=torch.int32, device=device
            ).unsqueeze(0),
            query_start_loc=torch.tensor(
                [0, chunk_len], dtype=torch.int32, device=device
            ),
            num_actual_tokens=chunk_len,
            max_query_len=chunk_len,
            max_seq_len=SEQ_LEN,
            is_prefill=True,
        ),
    )

    expected = _reference_attention(query, key, value, scale)
    torch.testing.assert_close(
        actual.view_as(expected).float(), expected, atol=5e-3, rtol=0
    )
