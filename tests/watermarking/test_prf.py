# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.watermarking.prfs import PhiloxPRF


def test_philox_compatibility_vector():
    contexts = torch.tensor([[1, 2, 3, 4], [4, 5, 6, 7]])
    token_ids = torch.tensor([7, 8])
    words = torch.tensor([[425429266, 2706218805], [2494036831, 3424185538]])
    expected = (((words >> 8).double() + 1) / (2**24 + 1)).float()

    prf = PhiloxPRF(42)

    assert torch.equal(prf.uniform(contexts, token_ids), expected)
    assert torch.equal(prf.words(contexts, token_ids), words)


def test_prf_pairs_contexts_with_target_tokens():
    contexts = torch.tensor([[1, 2, 3, 4], [4, 5, 6, 7]])
    token_ids = torch.tensor([[7], [8]])

    assert PhiloxPRF(42).uniform(contexts, token_ids).shape == (2, 1)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires a CUDA-like accelerator"
)
@pytest.mark.parametrize("key", [42, 15726070495360670683])
@pytest.mark.parametrize("context_width", [1, 4, 16])
def test_philox_accelerator_matches_cpu(key: int, context_width: int):
    contexts = torch.arange(2 * context_width, dtype=torch.int64).reshape(
        2, context_width
    )
    token_ids = torch.arange(1024, dtype=torch.int64)
    prf = PhiloxPRF(key)

    expected = prf.uniform(contexts, token_ids)
    device_contexts, device_token_ids = contexts.cuda(), token_ids.cuda()
    actual = prf.uniform(device_contexts, device_token_ids).cpu()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(
        prf.words(device_contexts, device_token_ids).cpu(),
        prf.words(contexts, token_ids),
    )
