# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
import weakref

import pytest
import torch

import vllm.utils.torch_utils as torch_utils
from vllm.lora.ops.triton_ops.lora_expand_fp8_op import _get_expand_lora_scale_ptr
from vllm.lora.ops.triton_ops.lora_shrink_fp8_op import _get_shrink_lora_scale_ptr
from vllm.lora.ops.triton_ops.utils import _get_lora_a_ptr, _get_lora_b_ptr

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _no_pinning(monkeypatch):
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)


def _views(buffers, *shape):
    return [b.view(*shape) for b in buffers]


@pytest.mark.parametrize(
    "lookup, result",
    [
        (lambda w: _get_lora_a_ptr(w, CPU), slice(1, 4)),
        (lambda w: _get_lora_b_ptr(w, 0, CPU), slice(2, 5)),
        (lambda w: _get_shrink_lora_scale_ptr(w, CPU), slice(1, 4)),
    ],
)
def test_reused_address_with_new_shape(lookup, result):
    buffers = [torch.zeros(4096), torch.zeros(4096)]
    lookup(_views(buffers, 4, 64, 16))
    new = lookup(_views(buffers, 4, 32, 32))
    assert new[result] == (1024, 32, 1)


def test_lora_b_offset_start():
    weights = _views([torch.zeros(4096), torch.zeros(4096)], 4, 64, 16)
    assert _get_lora_b_ptr(weights, 0, CPU)[0].tolist() == [0, 64]
    assert _get_lora_b_ptr(weights, 128, CPU)[0].tolist() == [128, 192]


@pytest.mark.parametrize(
    "lookup",
    [
        lambda w: _get_lora_a_ptr(w, CPU),
        lambda w: _get_lora_b_ptr(w, 0, CPU),
        lambda w: _get_shrink_lora_scale_ptr(w, CPU),
        lambda w: _get_expand_lora_scale_ptr(w, CPU),
    ],
)
def test_single_slice_weight_is_not_retained(lookup):
    weight = torch.zeros(4, 64, 16)
    ref = weakref.ref(weight)
    lookup([weight])
    del weight
    gc.collect()
    assert ref() is None
