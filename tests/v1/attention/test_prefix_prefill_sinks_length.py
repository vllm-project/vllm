# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side sinks length validation for the paged prefill/decode wrappers."""

import pytest
import torch

from vllm.v1.attention.ops import chunked_prefill_paged_decode as chunked_decode
from vllm.v1.attention.ops import prefix_prefill

NUM_HEADS = 8
NUM_KV_HEADS = 2
HEAD_SIZE = 64
BLOCK_SIZE = 16
NUM_BLOCKS = 4
SINKS_ERROR = "Sinks must be num_query_heads size"


class _RecordingLauncher:
    """Capture kernel launches instead of running a device kernel."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, args, kwargs))

        return launch


@pytest.fixture
def kernels(monkeypatch):
    fwd = _RecordingLauncher()
    paged = _RecordingLauncher()
    monkeypatch.setattr(prefix_prefill, "_fwd_kernel", fwd)
    monkeypatch.setattr(chunked_decode, "kernel_paged_attention_2d", paged)
    return fwd, paged


def _kv_caches():
    x = 16 // torch.float16.itemsize
    key_cache = torch.randn(
        NUM_BLOCKS, NUM_KV_HEADS, HEAD_SIZE // x, BLOCK_SIZE, x, dtype=torch.float16
    )
    value_cache = torch.randn(
        NUM_BLOCKS, NUM_KV_HEADS, HEAD_SIZE, BLOCK_SIZE, dtype=torch.float16
    )
    return key_cache, value_cache


def _context_attention_fwd(sinks):
    key_cache, value_cache = _kv_caches()
    q = torch.randn(2, NUM_HEADS, HEAD_SIZE, dtype=torch.float16)
    k = torch.randn(2, NUM_KV_HEADS, HEAD_SIZE, dtype=torch.float16)
    v = torch.randn(2, NUM_KV_HEADS, HEAD_SIZE, dtype=torch.float16)
    scale = torch.tensor(1.0, dtype=torch.float32)
    return prefix_prefill.context_attention_fwd(
        q=q,
        k=k,
        v=v,
        o=torch.zeros_like(q),
        kv_cache_dtype="auto",
        k_cache=key_cache,
        v_cache=value_cache,
        b_loc=torch.tensor([[0, 1]], dtype=torch.int32),
        b_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        b_seq_len=torch.tensor([2], dtype=torch.int32),
        max_seq_len=2,
        max_input_len=2,
        k_scale=scale,
        v_scale=scale,
        sinks=sinks,
    )


def _chunked_prefill_paged_decode(sinks, max_query_len):
    key_cache, value_cache = _kv_caches()
    query = torch.randn(max_query_len, NUM_HEADS, HEAD_SIZE, dtype=torch.float16)
    key = torch.randn(max_query_len, NUM_KV_HEADS, HEAD_SIZE, dtype=torch.float16)
    value = torch.randn_like(key)
    scale = torch.tensor(1.0, dtype=torch.float32)
    return chunked_decode.chunked_prefill_paged_decode(
        query=query,
        key=key,
        value=value,
        output=torch.zeros_like(query),
        kv_cache_dtype="auto",
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, max_query_len], dtype=torch.int32),
        seq_lens=torch.tensor([2], dtype=torch.int32),
        max_seq_len=2,
        max_query_len=max_query_len,
        k_scale=scale,
        v_scale=scale,
        sinks=sinks,
    )


def test_context_attention_fwd_launches_with_matching_sinks(kernels):
    fwd, _ = kernels
    sinks = torch.randn(NUM_HEADS, dtype=torch.float32)
    _context_attention_fwd(sinks)
    assert len(fwd.launches) == 1
    _, args, _ = fwd.launches[0]
    assert args[5] is sinks


@pytest.mark.parametrize("num_sinks", [NUM_HEADS - 4, NUM_HEADS + 4])
def test_context_attention_fwd_rejects_sinks_length_mismatch(kernels, num_sinks):
    fwd, _ = kernels
    with pytest.raises(AssertionError, match=SINKS_ERROR):
        _context_attention_fwd(torch.randn(num_sinks, dtype=torch.float32))
    assert not fwd.launches


def test_chunked_prefill_paged_decode_launches_with_matching_sinks(kernels):
    fwd, paged = kernels
    sinks = torch.randn(NUM_HEADS, dtype=torch.float32)
    _chunked_prefill_paged_decode(sinks, max_query_len=1)
    assert not fwd.launches
    assert len(paged.launches) == 1
    _, _, kwargs = paged.launches[0]
    assert kwargs["sink_ptr"] is sinks


@pytest.mark.parametrize("num_sinks", [NUM_HEADS - 4, NUM_HEADS + 4])
@pytest.mark.parametrize("max_query_len", [1, 2])
def test_chunked_prefill_paged_decode_rejects_sinks_length_mismatch(
    kernels, num_sinks, max_query_len
):
    fwd, paged = kernels
    sinks = torch.randn(num_sinks, dtype=torch.float32)
    with pytest.raises(AssertionError, match=SINKS_ERROR):
        _chunked_prefill_paged_decode(sinks, max_query_len=max_query_len)
    assert not fwd.launches
    assert not paged.launches
