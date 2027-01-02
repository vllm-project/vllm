# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The in-place w13 half swap gives the bytes of the out-of-place one."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import (
    FlashInferExperts,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    swap_w13_to_w31,
    swap_w13_to_w31_,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic


@pytest.mark.parametrize(
    "shape,dtype,max_chunk_bytes",
    [
        ((7, 8, 6), torch.uint8, 1),  # one expert per chunk
        ((5, 3, 4, 2), torch.uint8, 10),  # leading dims fold into experts
        ((192, 16, 8), torch.uint8, 64 << 20),  # all experts in one chunk
        ((3, 6, 4), torch.bfloat16, 9),
    ],
)
def test_swap_w13_to_w31_in_place(shape, dtype, max_chunk_bytes):
    x = torch.randint(0, 255, shape, generator=torch.Generator().manual_seed(0)).to(
        dtype
    )
    expected = swap_w13_to_w31(x.clone())
    ptr = x.data_ptr()

    out = swap_w13_to_w31_(x, max_chunk_bytes=max_chunk_bytes)

    assert out.data_ptr() == ptr
    assert torch.equal(out, expected)


@pytest.mark.parametrize(
    "x",
    [
        torch.arange(5 * 4 * 3 * 2, dtype=torch.uint8).reshape(5, 4, 3, 2),
        torch.arange(2 * 4 * 3, dtype=torch.uint8).reshape(2, 4, 3).transpose(0, 2),
    ],
    ids=["odd-half-dim", "non-contiguous"],
)
def test_swap_w13_to_w31_in_place_falls_back(x):
    assert torch.equal(swap_w13_to_w31_(x.clone()), swap_w13_to_w31(x.clone()))


@pytest.mark.parametrize("shape", [(0, 8, 6), (3, 8, 0)], ids=["no-experts", "empty-k"])
def test_swap_w13_to_w31_in_place_empty(shape):
    x = torch.empty(shape, dtype=torch.uint8)
    assert swap_w13_to_w31_(x) is x


def test_cutlass_mxfp4_prepare_swaps_w13_in_place(monkeypatch):
    """The CUTLASS MXFP4 prepare keeps the layer's w13 storage, so the swap
    needs no second copy of the layer's w13."""
    flashinfer = pytest.importorskip("flashinfer")
    # block_scale_interleave needs CUDA and does not touch w13; identity runs on CPU.
    monkeypatch.setattr(flashinfer, "block_scale_interleave", lambda x: x)
    gen = torch.Generator().manual_seed(0)
    w13 = torch.randint(0, 255, (4, 16, 8), generator=gen, dtype=torch.uint8)
    w13_scale = torch.randint(0, 255, (4, 16, 1), generator=gen, dtype=torch.uint8)
    w2 = torch.zeros(4, 8, 8, dtype=torch.uint8)
    w2_scale = torch.zeros(4, 8, 1, dtype=torch.uint8)
    expected = swap_w13_to_w31(w13.clone())
    expected_scale = swap_w13_to_w31(w13_scale.clone())
    ptr = w13.data_ptr()

    out_w13, _, out_w13_scale, *_ = FlashInferExperts.prepare_mxfp4_weights(
        None, w13, w2, w13_scale, w2_scale, None, None, kMxfp8Dynamic
    )

    assert out_w13.data_ptr() == ptr
    assert torch.equal(out_w13, expected)
    assert torch.equal(out_w13_scale, expected_scale)
