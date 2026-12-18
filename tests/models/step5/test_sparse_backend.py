# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVIDIA Step5 DSA backend selection without a physical GPU."""

import pytest
import torch

from vllm.models.step5.nvidia.sparse_attention import Step5DSAAttentionBackend
from vllm.platforms.interface import DeviceCapability


@pytest.mark.parametrize(
    "capability, supported",
    [((8, 0), True), ((8, 6), False), ((8, 9), False), ((9, 0), True)],
)
def test_native_dsa_capability(capability, supported):
    assert (
        Step5DSAAttentionBackend.supports_compute_capability(
            DeviceCapability(*capability)
        )
        == supported
    )


@pytest.mark.parametrize(
    "capability, dtype, cache, supported",
    [
        ((8, 0), torch.bfloat16, "auto", True),
        ((8, 0), torch.bfloat16, "bfloat16", True),
        ((8, 0), torch.float16, "auto", False),
        ((8, 0), torch.bfloat16, "fp8", False),
        ((8, 0), torch.bfloat16, "fp8_e4m3", False),
        ((9, 0), torch.bfloat16, "fp8", True),
    ],
)
def test_native_dsa_cache(capability, dtype, cache, supported):
    reason = Step5DSAAttentionBackend.supports_combination(
        head_size=192,
        dtype=dtype,
        kv_cache_dtype=cache,
        block_size=16,
        use_mla=False,
        has_sink=False,
        use_sparse=True,
        use_mm_prefix=False,
        device_capability=DeviceCapability(*capability),
    )
    if supported:
        assert reason is None
    else:
        assert reason is not None and "BF16" in reason
