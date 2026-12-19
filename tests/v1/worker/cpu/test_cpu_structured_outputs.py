# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch

from vllm.platforms import CpuArchEnum, current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.worker.cpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.cpu.structured_outputs import CPUStructuredOutputsWorker

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu()
    or HAS_TRITON
    or current_platform.get_cpu_architecture() == CpuArchEnum.X86,
    reason="requires a non-x86 CPU platform without Triton",
)


def _worker(vocab_size: int) -> CPUStructuredOutputsWorker:
    return CPUStructuredOutputsWorker(
        max_num_logits=8,
        vocab_size=vocab_size,
        device=torch.device("cpu"),
        mask_stride=1,
    )


def _input_batch(req_ids: list[str]) -> InputBatch:
    buffers = InputBuffers(
        max_num_reqs=len(req_ids),
        max_num_tokens=len(req_ids),
        device=torch.device("cpu"),
    )
    batch = InputBatch.make_dummy(len(req_ids), len(req_ids), buffers)
    batch.req_ids = req_ids
    return batch


def test_cpu_grammar_mask_applies_to_mapped_rows_only() -> None:
    input_batch = _input_batch(["plain", "grammar"])
    grammar_bitmask = np.array([[(1 << 1) | (1 << 4)]], dtype=np.int32)
    logits = torch.zeros((2, 10))

    _worker(10).apply_grammar_bitmask(logits, input_batch, ["grammar"], grammar_bitmask)

    assert torch.isfinite(logits[0]).all()
    assert torch.isfinite(logits[1]).nonzero().flatten().tolist() == [1, 4]


def test_cpu_grammar_mask_handles_word_boundaries_and_sign_bit() -> None:
    input_batch = _input_batch(["grammar"])
    packed = np.array([[(1 << 0) | (1 << 31), 1 << 0, 1 << 5]], dtype=np.uint32).view(
        np.int32
    )
    logits = torch.zeros((1, 70))

    _worker(70).apply_grammar_bitmask(logits, input_batch, ["grammar"], packed)

    assert torch.isfinite(logits[0]).nonzero().flatten().tolist() == [0, 31, 32, 69]


@pytest.mark.parametrize("vocab_size", [64, 100])
def test_cpu_grammar_mask_matches_bitwise_reference(vocab_size: int) -> None:
    """Random masks with mask_stride=2: "c" uses both rows, "b" has one logit so
    its second mask row is skipped, and "a" has no grammar."""
    input_batch = _input_batch(["a", "b", "c"])
    input_batch.cu_num_logits = torch.tensor([0, 2, 3, 5], dtype=torch.int32)
    worker = CPUStructuredOutputsWorker(8, vocab_size, torch.device("cpu"), 2)
    gen = torch.Generator().manual_seed(0)
    words = (vocab_size + 31) // 32
    bitmask = torch.randint(-(2**31), 2**31, (4, words), generator=gen).int()
    logits = torch.randn(5, vocab_size, generator=gen)

    expected = logits.clone()
    token_ids = torch.arange(vocab_size)
    for logit_row, mask_row in ((3, 0), (4, 1), (2, 2)):
        bits = (bitmask[mask_row, token_ids // 32] >> (token_ids % 32)) & 1
        expected[logit_row, bits == 0] = -torch.inf

    worker.apply_grammar_bitmask(logits, input_batch, ["c", "b"], bitmask.numpy())
    assert torch.equal(logits, expected)
