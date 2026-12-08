# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""peer_weights `slab`: small GPU storages share one 4 KiB-aligned allocation."""

from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.model_loader.peer_weights_loader as pwl
from vllm.preload.weight_seed.utils import SLAB_ALIGN, SLAB_MAX_BYTES, _view_of


def test_views_of_a_slice_start_at_the_slice():
    slab = torch.arange(3 * SLAB_ALIGN, dtype=torch.uint8)
    buffer = slab[SLAB_ALIGN : SLAB_ALIGN + 64]
    view = {"dtype": "float32", "offset": 2, "shape": [4], "stride": [1]}
    got = _view_of(buffer, view, "w")
    want = buffer.view(torch.float32)[2:6]
    assert got.data_ptr() == want.data_ptr()
    assert torch.equal(got, want)
    whole = torch.zeros(64, dtype=torch.uint8)
    assert _view_of(whole, view, "w").data_ptr() == whole.data_ptr() + 8


def test_a_misaligned_slice_is_refused():
    buffer = torch.zeros(64, dtype=torch.uint8)[2:]
    with pytest.raises(RuntimeError, match="not aligned"):
        _view_of(
            buffer, {"dtype": "float32", "offset": 0, "shape": [1], "stride": [1]}, "w"
        )


def test_an_out_of_bounds_view_is_refused():
    buffer = torch.zeros(16, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="overruns"):
        _view_of(
            buffer, {"dtype": "float32", "offset": 2, "shape": [4], "stride": [1]}, "w"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("slab", [True, False])
def test_small_gpu_storages_share_one_allocation(slab, monkeypatch):
    monkeypatch.setattr(pwl, "host_buffer", lambda n: torch.empty(n, dtype=torch.uint8))
    manifest = {
        "storages": [
            {"device": "cuda", "nbytes": 1000},
            {"device": "cuda", "nbytes": 5000},
            {"device": "cuda", "nbytes": SLAB_MAX_BYTES},
            {"device": "cpu", "nbytes": 10},
            {"device": "cuda", "nbytes": 300},
        ]
    }
    loader = SimpleNamespace(slab=slab)
    buffers = pwl.PeerWeightsModelLoader._allocate(loader, manifest, {}, {})
    assert [b.numel() for b in buffers] == [1000, 5000, SLAB_MAX_BYTES, 10, 300]
    small = [buffers[i] for i in (0, 1, 4)]
    bases = {b.untyped_storage().data_ptr() for b in small}
    if slab:
        assert len(bases) == 1
        assert all(b.storage_offset() % SLAB_ALIGN == 0 for b in small)
        ends = sorted(
            (b.storage_offset(), b.storage_offset() + b.numel()) for b in small
        )
        assert all(a[1] <= b[0] for a, b in zip(ends, ends[1:]))
    else:
        assert len(bases) == 3
    assert buffers[2].untyped_storage().data_ptr() not in bases
