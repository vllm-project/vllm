# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Regression tests: the rotary_embedding ops must not SIGFPE on an empty batch.

`csrc/pos_encoding_kernels.cu` computed `query.numel() / num_tokens` (and the
key equivalent) on the host in both `rotary_embedding` and
`rotary_embedding_out`.  A 0-token batch is `0 / 0`, an unguarded host integer
division by zero, so the op killed the worker process with SIGFPE (signal 8)
before any kernel launch.

Sibling ops (RMSNorm, SiluAndMul, ...) accept 0-token CUDA tensors and return
empty outputs; these ops must too.  These tests call the raw
`torch.ops._C.*` so they exercise the kernels rather than the torch.compile-
aware wrappers.
"""

import pytest
import torch

from vllm.utils.torch_utils import set_random_seed

HEAD_SIZE = 8
HIDDEN = 32  # num_heads * head_size, num_heads = 4
DTYPE = torch.float16


def _cos_sin_cache(device: str) -> torch.Tensor:
    # [max_position, rot_dim]; rot_dim == head_size keeps it valid.
    return torch.randn(128, HEAD_SIZE, dtype=DTYPE, device=device)


def _empty(num_tokens_rows, num_tokens_cols):
    return torch.empty(num_tokens_rows, num_tokens_cols, dtype=DTYPE, device="cuda")


@pytest.mark.parametrize("is_neox", [True, False])
def test_rotary_embedding_empty_batch(is_neox: bool) -> None:
    # positions [num_tokens == 0]; query/key [0, HIDDEN].
    positions = torch.empty(0, dtype=torch.int64, device="cuda")
    query = _empty(0, HIDDEN)
    key = _empty(0, HIDDEN)
    set_random_seed(0)
    torch.ops._C.rotary_embedding(
        positions, query, key, HEAD_SIZE, _cos_sin_cache(query.device), is_neox
    )
    torch.cuda.synchronize()
    assert query.shape == (0, HIDDEN)
    assert key.shape == (0, HIDDEN)


@pytest.mark.parametrize("is_neox", [True, False])
def test_rotary_embedding_empty_batch_query_only(is_neox: bool) -> None:
    # key = None still divides query.numel() by num_tokens == 0.
    positions = torch.empty(0, dtype=torch.int64, device="cuda")
    query = _empty(0, HIDDEN)
    set_random_seed(0)
    torch.ops._C.rotary_embedding(
        positions, query, None, HEAD_SIZE, _cos_sin_cache(query.device), is_neox
    )
    torch.cuda.synchronize()
    assert query.shape == (0, HIDDEN)


def test_rotary_embedding_empty_sequence() -> None:
    # 2-D positions [batch=1, seq=0] -> num_tokens == 0 as well.
    positions = torch.empty(1, 0, dtype=torch.int64, device="cuda")
    query = torch.empty(1, 0, HIDDEN, dtype=DTYPE, device="cuda")
    key = torch.empty(1, 0, HIDDEN, dtype=DTYPE, device="cuda")
    set_random_seed(0)
    torch.ops._C.rotary_embedding(
        positions, query, key, HEAD_SIZE, _cos_sin_cache(query.device), True
    )
    torch.cuda.synchronize()
    assert query.shape == (1, 0, HIDDEN)


@pytest.mark.parametrize("is_neox", [True, False])
def test_rotary_embedding_out_empty_batch(is_neox: bool) -> None:
    # Out-of-place sibling: same host division by num_tokens == 0.
    positions = torch.empty(0, dtype=torch.int64, device="cuda")
    query = _empty(0, HIDDEN)
    key = _empty(0, HIDDEN)
    query_out = _empty(0, HIDDEN)
    key_out = _empty(0, HIDDEN)
    set_random_seed(0)
    torch.ops._C.rotary_embedding_out(
        positions, query, key, query_out, key_out, HEAD_SIZE,
        _cos_sin_cache(query.device), is_neox,
    )
    torch.cuda.synchronize()
    assert query_out.shape == (0, HIDDEN)
    assert key_out.shape == (0, HIDDEN)


@pytest.mark.parametrize("is_neox", [True, False])
def test_rotary_embedding_out_empty_batch_query_only(is_neox: bool) -> None:
    positions = torch.empty(0, dtype=torch.int64, device="cuda")
    query = _empty(0, HIDDEN)
    query_out = _empty(0, HIDDEN)
    set_random_seed(0)
    torch.ops._C.rotary_embedding_out(
        positions, query, None, query_out, None, HEAD_SIZE,
        _cos_sin_cache(query.device), is_neox,
    )
    torch.cuda.synchronize()
    assert query_out.shape == (0, HIDDEN)
