# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused small-batch LoRA op must match the shrink + expand path it
replaces, and leave rows without an adapter untouched."""

import pytest
import torch

from vllm.lora.ops.triton_ops import (
    LoRAKernelMeta,
    lora_expand,
    lora_fused_small,
    lora_fused_small_supported,
    lora_shrink,
)
from vllm.platforms import current_platform

DEVICE = f"{current_platform.device_type}:0"
MAX_LORAS = 3
RANK = 16
SCALE = 0.5


def _make(num_tokens, hidden, slices, dtype, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(num_tokens, hidden, dtype=dtype, device=DEVICE)
    lora_a = [
        torch.randn(MAX_LORAS, 1, RANK, hidden, dtype=dtype, device=DEVICE) * 0.05
        for _ in slices
    ]
    lora_b = [
        torch.randn(MAX_LORAS, 1, n, RANK, dtype=dtype, device=DEVICE) * 0.05
        for n in slices
    ]
    y = torch.randn(num_tokens, sum(slices), dtype=dtype, device=DEVICE)
    # Mix of rows without an adapter (-1) and rows of every slot.
    mapping = torch.arange(num_tokens, dtype=torch.int32, device=DEVICE)
    mapping = mapping % (MAX_LORAS + 1) - 1
    return x, lora_a, lora_b, y, mapping


def _shrink_expand(y, x, lora_a, lora_b, mapping, add_inputs):
    meta = LoRAKernelMeta.make(MAX_LORAS, x.size(0), DEVICE)
    meta.prepare_tensors(mapping)
    args = meta.meta_args(x.size(0), specialize_active_lora=False)
    buffer = torch.empty(
        len(lora_a), x.size(0), RANK, dtype=torch.float32, device=DEVICE
    )
    lora_shrink(x, lora_a, buffer, *args, SCALE)
    lora_expand(buffer, lora_b, y, *args, offset_start=0, add_inputs=add_inputs)


@pytest.mark.parametrize("num_tokens", [1, 5, 16, 17, 64])
@pytest.mark.parametrize("hidden,slices", [(256, (384,)), (512, (256, 64, 64))])
@pytest.mark.parametrize("add_inputs", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_small_matches_shrink_expand(
    num_tokens, hidden, slices, add_inputs, dtype
):
    x, lora_a, lora_b, y, mapping = _make(num_tokens, hidden, slices, dtype)
    assert lora_fused_small_supported(y, x, tuple(lora_a), tuple(lora_b), slices)

    ref = y.clone()
    _shrink_expand(ref, x, lora_a, lora_b, mapping, add_inputs)
    out = y.clone()
    no_lora = torch.tensor([False])
    lora_fused_small(out, x, lora_a, lora_b, mapping, no_lora, SCALE, add_inputs)

    no_adapter = mapping < 0
    assert torch.equal(out[no_adapter], y[no_adapter])
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


def test_fused_small_supported_limits():
    x, lora_a, lora_b, y, _ = _make(65, 256, (128,), torch.bfloat16)
    a, b = tuple(lora_a), tuple(lora_b)
    assert not lora_fused_small_supported(y, x, a, b, (128,))
    assert lora_fused_small_supported(y[:64], x[:64], a, b, (128,))
    # More than three slices, or a slice size that differs from lora_b.
    assert not lora_fused_small_supported(y[:8], x[:8], a * 4, b * 4, (128,) * 4)
    assert not lora_fused_small_supported(y[:8], x[:8], a, b, (96,))
