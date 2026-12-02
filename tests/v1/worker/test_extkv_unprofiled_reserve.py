# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Extensible KV sizing reserve for eager per-step workspaces (CPU only): the
registry, and the sparse indexer's decode-logits peak that Kimi K3's DSA
indexer registers."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers import sparse_attn_indexer as sai
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.worker import extensible_kv_cache as ekv

GIB = 1 << 30


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.setattr(ekv, "_UNPROFILED_WORKSPACES", {})
    # Rows are not chunked by a decode-logits budget in these tests.
    monkeypatch.setattr(
        sai.current_platform, "is_device_capability_family", lambda family: False
    )


def test_registry_keeps_the_largest_workspace():
    assert ekv.unprofiled_workspace_bytes() == 0
    ekv.register_unprofiled_workspace("a", 3 * GIB)
    ekv.register_unprofiled_workspace("a", 1 * GIB)  # a smaller layer: max kept
    ekv.register_unprofiled_workspace("b", 2 * GIB)
    # Layers run one at a time: only the largest workspace is live at once.
    assert ekv.unprofiled_workspace_bytes() == 3 * GIB


@pytest.mark.parametrize(
    "seqs,k,mbt,rows", [(144, 4, 720, 720), (90, 4, 8192, 450), (64, 0, 32, 32)]
)
def test_max_decode_rows(seqs, k, mbt, rows):
    spec = SimpleNamespace(num_speculative_tokens=k) if k else None
    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=seqs, max_num_batched_tokens=mbt),
        speculative_config=spec,
    )
    assert sai.max_decode_rows(cfg) == rows


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("backend", ["auto", "deep_select"])
@pytest.mark.parametrize("dcp,interleave", [(1, 1), (4, 64)])
def test_decode_logits_reserve_bytes(dtype, backend, dcp, interleave):
    rows, max_len = 720, 1 << 20
    width = max_len if dcp == 1 else cdiv(max_len, dcp * interleave) * interleave
    stride = round_up(width, sai.math.lcm(256, 1024 // dtype.itemsize))
    copy = 4 if dtype != torch.float32 and backend != "deep_select" else 0
    got = sai.decode_logits_reserve_bytes(
        rows, max_len, dtype, backend, 2048, False, dcp, interleave
    )
    assert got == rows * stride * (dtype.itemsize + copy)


def test_register_decode_logits_workspace():
    """Kimi K3's DSA indexer records the decode logits peak at the most decode
    rows; the sizing then keeps it free."""
    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=90, max_num_batched_tokens=720),
        speculative_config=SimpleNamespace(num_speculative_tokens=7),
    )
    got = sai.register_decode_logits_workspace(
        cfg, 1 << 20, torch.bfloat16, "auto", 2048, False, 4, 1
    )
    width = cdiv(1 << 20, 4)
    assert got == 720 * round_up(width, 512) * 6
    assert ekv.unprofiled_workspace_bytes() == got
