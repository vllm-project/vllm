# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DeepSeek-V4.1 amd_kernels direct-reload pointer invariance."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from vllm.models.deepseek_v41.amd.akr_routes import refill_handle


class _FakePrepared:
    def __init__(self, weight: torch.Tensor, scale: torch.Tensor) -> None:
        self.weight = weight
        self.weight_scale = scale


@dataclass(slots=True)
class _FakeSlottedWeights:
    w13: torch.Tensor
    w2: torch.Tensor


def test_refill_handle_preserves_data_ptrs_and_updates_values() -> None:
    holder = SimpleNamespace(h=None)
    w_shared = torch.ones(4, 8, dtype=torch.float8_e4m3fn)
    s1 = torch.full((4, 2), 127, dtype=torch.uint8)
    h1 = _FakePrepared(w_shared, s1)
    assert refill_handle(holder, "h", h1) is h1

    w_ptr = holder.h.weight.data_ptr()
    s_ptr = holder.h.weight_scale.data_ptr()

    # Reload with same shared weight ptr and freshly allocated scale tensor.
    s2 = torch.full((4, 2), 130, dtype=torch.uint8)
    h2 = _FakePrepared(w_shared, s2)
    out = refill_handle(holder, "h", h2)
    assert out is h1
    assert holder.h.weight.data_ptr() == w_ptr
    assert holder.h.weight_scale.data_ptr() == s_ptr
    assert torch.equal(holder.h.weight_scale, s2)


def test_refill_handle_supports_slotted_dataclass_and_shape_mismatch() -> None:
    holder = SimpleNamespace(weights=None)
    w1 = _FakeSlottedWeights(torch.zeros(2, 4), torch.ones(2, 4))
    refill_handle(holder, "weights", w1)
    p13, p2 = w1.w13.data_ptr(), w1.w2.data_ptr()

    w2 = _FakeSlottedWeights(torch.full((2, 4), 5.0), torch.full((2, 4), 7.0))
    refill_handle(holder, "weights", w2)
    assert holder.weights is w1
    assert holder.weights.w13.data_ptr() == p13
    assert holder.weights.w2.data_ptr() == p2
    assert torch.equal(holder.weights.w13, w2.w13)
    assert torch.equal(holder.weights.w2, w2.w2)

    # Mismatched shape cleanly replaces handle without partial mutation.
    w3 = _FakeSlottedWeights(torch.full((3, 4), 9.0), torch.full((2, 4), 11.0))
    refill_handle(holder, "weights", w3)
    assert holder.weights is w3
    assert torch.equal(w1.w2, w2.w2)
