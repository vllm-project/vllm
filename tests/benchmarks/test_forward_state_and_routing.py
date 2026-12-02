# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`vllm bench forward` helper: state snapshots that fall back to host
memory."""

import pytest
import torch

from vllm.benchmarks.forward.kv_init import restore_state, snapshot_state

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    ("free_bytes", "where"), [(None, "device"), (1 << 30, "device"), (8, "host")]
)
def test_snapshot_restores_the_same_bytes(free_bytes, where):
    views = [torch.arange(12, dtype=torch.float32), torch.ones(3, 4)]
    originals = [v.clone() for v in views]
    snapshots, placed = snapshot_state(views, free_bytes=free_bytes)
    assert placed == where
    for v in views:
        v.fill_(-1)
    restore_state(snapshots)
    for v, original in zip(views, originals):
        torch.testing.assert_close(v, original)
