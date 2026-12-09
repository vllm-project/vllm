# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The vocab-parallel argmax of `LogitsProcessor.get_top_tokens` against
`torch.argmax` over the full vocabulary."""

from unittest import mock

import pytest
import torch

import vllm.model_executor.layers.logits_processor as logits_processor
from vllm.model_executor.layers.local_argmax import BLOCK, pack_top, select_top
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

_EMBEDDING = "vllm.model_executor.layers.vocab_parallel_embedding"

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton kernels need a GPU"
)


def _sharded_argmax(logits: torch.Tensor, tp_size: int) -> torch.Tensor:
    """`select_top` over shard pairs laid out as the dim-0 all-gather leaves them."""
    shard = -(-logits.shape[1] // tp_size)
    pairs = [
        pack_top(logits[:, r * shard : (r + 1) * shard], r * shard)
        for r in range(tp_size)
    ]
    return select_top(torch.cat(pairs), tp_size)


def _cases(rows: int, cols: int, dtype: torch.dtype):
    x = torch.randn(rows, cols, device="cuda").to(dtype)
    yield x
    yield torch.randint(-3, 4, (rows, cols), device="cuda").to(dtype)
    yield torch.full_like(x, float("-inf"))
    x = x.clone()
    x[:, 3] = 1e4
    x[:, [cols // 2, cols - 1]] = float("nan")
    yield x


@requires_gpu
@pytest.mark.parametrize("tp_size", [1, 2, 3, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cols", [17, 2 * BLOCK + 5])
def test_kernels_match_torch_argmax(tp_size, dtype, cols):
    for rows in (0, 1, 33):
        for logits in _cases(rows, cols, dtype):
            assert torch.equal(_sharded_argmax(logits, tp_size), logits.argmax(-1))


@requires_gpu
def test_pack_top_breaks_ties_at_lowest_index():
    # Equal maxima in different BLOCK-wide tiles: the earliest must win.
    logits = torch.full((3, 2 * BLOCK), -5.0, device="cuda")
    for row, cols in enumerate(
        [(7, BLOCK + 7), (BLOCK - 1, BLOCK), (0, 2 * BLOCK - 1)]
    ):
        logits[row, list(cols)] = 9.0
    assert torch.equal(pack_top(logits, 0)[:, 1].long(), logits.argmax(-1))


@requires_gpu
def test_pack_top_reads_strided_logits():
    wide = torch.randn(5, 2 * BLOCK + 2, device="cuda", dtype=torch.bfloat16)
    strided = wide[:, ::2]
    assert torch.equal(pack_top(strided, 0), pack_top(strided.contiguous(), 0))


@pytest.mark.parametrize(
    ("device", "tp_size"),
    [("cpu", 1), ("cpu", 2), pytest.param("cuda", 1, marks=requires_gpu)],
)
def test_get_top_tokens_runs_torch_off_gpu_or_at_tp1(
    default_vllm_config, monkeypatch, device, tp_size
):
    """Only TP > 1 on a GPU reaches the Triton kernels."""

    def no_kernels(*args):
        raise AssertionError("pack_top must not run")

    monkeypatch.setattr(logits_processor, "pack_top", no_kernels)
    monkeypatch.setattr(
        logits_processor,
        "tensor_model_parallel_all_gather",
        lambda t, dim=-1: torch.cat([t] * tp_size, dim),
    )
    with (
        mock.patch(f"{_EMBEDDING}.get_tensor_model_parallel_rank", return_value=0),
        mock.patch(
            f"{_EMBEDDING}.get_tensor_model_parallel_world_size", return_value=1
        ),
        torch.device(device),
    ):
        head = ParallelLMHead(1000, 16)
        hidden_states = torch.randn(8, 16)
    head.weight.data.normal_()
    head.quant_method.process_weights_after_loading(head)
    processor = logits_processor.LogitsProcessor(990)
    expected = processor(head, hidden_states).argmax(-1)
    head.tp_size = tp_size
    assert torch.equal(processor.get_top_tokens(head, hidden_states), expected)
