# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step-input staging of the V2 model runner: `DirectH2D` (stock per-array
copies), `PrefetchedH2D` (opt-in batched side-stream copy) and the block tables
of a step whose prep a model state took over (`defers_step_prep`)."""

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.buffer_utils import DirectH2D, PrefetchedH2D


@pytest.mark.cpu_test
def test_direct_h2d_matches_stock_copies():
    h2d = DirectH2D(torch.device("cpu"))
    h2d.begin_step()
    idx = h2d.stage(np.array([3, 1, 2]), torch.int64)
    assert idx.dtype == torch.int64 and idx.tolist() == [3, 1, 2]
    out = torch.zeros(4, dtype=torch.int32)
    ret = h2d.stage(np.array([0, 3, 6, 9], dtype=np.int32), torch.int32, out=out)
    assert ret is out and out.tolist() == [0, 3, 6, 9]
    h2d.flush()


@pytest.mark.cpu_test
def test_deferred_block_tables_track_dirty_rows():
    bt = object.__new__(BlockTables)
    bt.has_sliding_window_groups = False
    bt.input_block_tables = [torch.zeros(8, 4, dtype=torch.int32)]
    # A larger earlier batch left rows [0, 6) dirty; the fused prep writes and
    # pads only [0, 4): rows 4 and 5 stay dirty for the next stock gather.
    bt._num_dirty_rows = 6
    tables = bt.deferred_block_tables(num_reqs=3, num_reqs_padded=4)
    assert tables[0].shape == (4, 4)
    assert bt._num_dirty_rows == 6
    # Rows past the padding were clean: only the real rows remain dirty.
    bt._num_dirty_rows = 2
    bt.deferred_block_tables(num_reqs=3, num_reqs_padded=4)
    assert bt._num_dirty_rows == 3

    bt.has_sliding_window_groups = True
    with pytest.raises(AssertionError):
        bt.deferred_block_tables(num_reqs=3, num_reqs_padded=4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prefetched_h2d_rotates_and_copies():
    device = torch.device("cuda")
    h2d = PrefetchedH2D(1024, device, depth=3)
    out = torch.zeros(5, dtype=torch.int32, device=device)
    results = []
    for step in range(7):  # more steps than staging slots
        h2d.begin_step()
        idx = h2d.stage(np.arange(step, step + 3), torch.int64)
        cu = h2d.stage(np.arange(4, dtype=np.int32) * step, torch.int32)
        ret = h2d.stage(np.full(5, step, dtype=np.int32), torch.int32, out=out)
        assert ret is out
        h2d.flush()
        # Readers on the main stream within the step.
        results.append((idx.clone(), cu.clone(), out.clone()))
        assert idx.dtype == torch.int64 and cu.dtype == torch.int32
        assert idx.data_ptr() % 16 == 0 and cu.data_ptr() % 16 == 0
    torch.accelerator.synchronize()
    for step, (idx, cu, o) in enumerate(results):
        assert idx.tolist() == list(range(step, step + 3))
        assert cu.tolist() == [0, step, 2 * step, 3 * step]
        assert o.tolist() == [step] * 5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prefetched_h2d_rejects_overflow():
    h2d = PrefetchedH2D(32, torch.device("cuda"))
    h2d.begin_step()
    h2d.stage(np.zeros(4, dtype=np.int32), torch.int32)
    with pytest.raises(AssertionError):
        h2d.stage(np.zeros(8, dtype=np.int64), torch.int64)
