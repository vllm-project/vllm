# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for ZayaCCA.process_weights_after_loading() reload safety.

These tests run on CPU with mock tensors and do NOT require a GPU.

Regression for two bugs fixed together:
  I1 – grouped_weight / delayed_init were reassigned out-of-place, breaking
       any CUDA graph that had captured the old storage address.
  I2 – _weight_args was never cleared, so after a reload _weights() returned
       the pre-reload tuple even in eager mode.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch


# ---------------------------------------------------------------------------
# Minimal stub that replaces the real ZayaCCA.__init__ for these unit tests.
# We only need the attributes that process_weights_after_loading() reads.
# ---------------------------------------------------------------------------

def _make_stub(num_q_heads: int, num_kv_heads: int, head_dim: int) -> MagicMock:
    """Return a MagicMock that quacks like a ZayaCCA instance."""
    stub = MagicMock()
    stub.num_q_heads = num_q_heads
    stub.num_kv_heads = num_kv_heads
    stub.head_dim = head_dim
    stub._weight_args = None

    heads = num_q_heads + num_kv_heads
    taps = 4  # arbitrary kernel tap count

    # conv_qk_grouped.weight has shape [heads, head_dim, taps, 2]
    stub.conv_qk_grouped.weight = torch.randn(
        heads * head_dim, 1, taps, 2, dtype=torch.float32
    )
    # conv_qk_depthwise.weight flattens to [-1, 2]
    stub.conv_qk_depthwise.weight = torch.randn(
        heads * head_dim * 2, dtype=torch.float32
    )
    delayed_dim = num_kv_heads * head_dim // 2
    # proj with a bias so the first branch of delayed_init is taken
    stub.proj.bias = torch.randn(delayed_dim * 3, dtype=torch.float32)
    stub.proj.weight.new_zeros = torch.zeros  # fallback if bias is None

    return stub


def _call_process(stub: MagicMock) -> None:
    """Call the real process_weights_after_loading on the stub."""
    from vllm.models.zaya.nvidia.cca import ZayaCCA

    ZayaCCA.process_weights_after_loading(stub)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_weight_args_cleared_on_reload() -> None:
    """I2: _weight_args must be reset to None so _weights() rebuilds it."""
    stub = _make_stub(num_q_heads=4, num_kv_heads=2, head_dim=8)

    # Simulate a pre-existing (stale) cache from a previous load.
    sentinel = object()
    stub._weight_args = sentinel  # type: ignore[assignment]

    _call_process(stub)

    assert stub._weight_args is None, (
        "process_weights_after_loading() must clear _weight_args so that the "
        "next call to _weights() rebuilds the tuple with fresh tensors."
    )


def test_grouped_weight_refilled_in_place_on_second_call() -> None:
    """I1: grouped_weight must be updated in-place to preserve CUDA graph addrs."""
    stub = _make_stub(num_q_heads=4, num_kv_heads=2, head_dim=8)

    _call_process(stub)
    assert isinstance(stub.grouped_weight, torch.Tensor)
    addr_first = stub.grouped_weight.data_ptr()

    # Simulate a weight reload — conv weights change but shape stays the same.
    heads = stub.num_q_heads + stub.num_kv_heads
    taps = 4
    stub.conv_qk_grouped.weight = torch.randn(
        heads * stub.head_dim, 1, taps, 2, dtype=torch.float32
    )

    _call_process(stub)
    addr_second = stub.grouped_weight.data_ptr()

    assert addr_first == addr_second, (
        "grouped_weight must be refilled in-place so that any CUDA graph "
        "capturing its address keeps working after a weight reload."
    )


def test_delayed_init_refilled_in_place_on_second_call() -> None:
    """I1 (delayed_init variant): same in-place guarantee for delayed_init."""
    stub = _make_stub(num_q_heads=4, num_kv_heads=2, head_dim=8)

    _call_process(stub)
    assert isinstance(stub.delayed_init, torch.Tensor)
    addr_first = stub.delayed_init.data_ptr()

    # Change the bias so a new value would be computed.
    delayed_dim = stub.num_kv_heads * stub.head_dim // 2
    stub.proj.bias = torch.randn(delayed_dim * 3, dtype=torch.float32)

    _call_process(stub)
    addr_second = stub.delayed_init.data_ptr()

    assert addr_first == addr_second, (
        "delayed_init must be refilled in-place so that any CUDA graph "
        "capturing its address keeps working after a weight reload."
    )
