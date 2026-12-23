# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A bfloat16 DFlash draft keeps bfloat16 next to a float16 target.

Only config files are fetched from the repos below.
"""

import pytest
import torch

from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig

TARGET = "Qwen/Qwen3-4B"
DFLASH_DRAFT = "z-lab/Qwen3-4B-DFlash-b16"  # bfloat16 checkpoint
XPRESS_DRAFT = "UIUC-SSAIL/Qwen3-4B-XPress-b16"  # bfloat16, opts out


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("target_dtype", "draft", "expected"),
    [
        ("float16", DFLASH_DRAFT, torch.bfloat16),
        ("bfloat16", DFLASH_DRAFT, torch.bfloat16),
        # XPress is configured through DFlashSpeculatorConfig under
        # method="dflash" but declares its own config, which opts out.
        ("float16", XPRESS_DRAFT, torch.float16),
    ],
)
def test_draft_dtype(target_dtype: str, draft: str, expected: torch.dtype):
    spec = SpeculativeConfig(
        target_model_config=ModelConfig(TARGET, dtype=target_dtype),
        target_parallel_config=ParallelConfig(),
        model=draft,
        method="dflash",
        num_speculative_tokens=4,
    )
    assert spec.draft_model_config.dtype == expected
