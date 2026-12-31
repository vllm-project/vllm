# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        "CUDA required for Model Runner V2 penalties tests",
        allow_module_level=True,
    )

from vllm.v1.worker.gpu.sample.penalties import bincount

DEVICE = torch.device(current_platform.device_type)
VOCAB_SIZE = 128


def test_bincount_skips_out_of_vocab_prompt_tokens():
    """Multimodal placeholder ids past the vocab must not mark tokens as seen
    for the request in the next slot."""
    prompt = [5, VOCAB_SIZE, VOCAB_SIZE + 3]
    all_token_ids = torch.tensor(
        [prompt, [0] * len(prompt)], dtype=torch.int32, device=DEVICE
    )
    lens = torch.tensor([len(prompt), 0], dtype=torch.int32, device=DEVICE)
    prompt_bin_mask = torch.zeros(
        (2, VOCAB_SIZE // 32), dtype=torch.int32, device=DEVICE
    )
    output_bin_counts = torch.zeros((2, VOCAB_SIZE), dtype=torch.int32, device=DEVICE)

    bincount(
        torch.tensor([0], dtype=torch.int32, device=DEVICE),
        all_token_ids,
        lens,
        lens,
        prompt_bin_mask,
        output_bin_counts,
        max_prefill_len=len(prompt),
    )

    expected = torch.zeros_like(prompt_bin_mask)
    expected[0, 0] = 1 << 5
    torch.testing.assert_close(prompt_bin_mask, expected, rtol=0, atol=0)
    assert not output_bin_counts.any()
