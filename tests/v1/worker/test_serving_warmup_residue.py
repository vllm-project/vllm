# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serving-shape warmup residue sets (CPU only): every Triton class of the
spec-decode row count a serving step can reach is compiled at warmup."""

from types import SimpleNamespace

import pytest

from vllm.v1.worker.gpu import warmup


def _classes(rows: int, query_len: int) -> tuple[bool, bool, bool]:
    return rows == 1, rows % 16 == 0, rows * query_len % 16 == 0


@pytest.mark.parametrize(
    "num_decodes,query_len,max_seqs,mbt",
    [(90, 8, 90, 720), (60, 8, 120, 960), (45, 4, 64, 8192), (1, 8, 4, 64)],
)
def test_residue_counts_cover_every_reachable_class(
    monkeypatch, num_decodes, query_len, max_seqs, mbt
):
    monkeypatch.setattr(warmup, "_serving_decode_cap", lambda runner: None)
    monkeypatch.setattr(
        warmup,
        "_serving_step_shapes",
        lambda runner, variant, cap: (num_decodes, 1024, 512, 4096, 64),
    )
    runner = SimpleNamespace(
        decode_query_len=query_len,
        max_num_reqs=max_seqs,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=mbt),
    )
    counts = warmup._serving_residue_decode_counts(runner)
    assert all(1 <= c < num_decodes for c in counts)
    assert len(set(counts)) == len(counts)
    covered = {_classes(r, query_len) for r in [num_decodes, *counts]}
    max_rows = min(max_seqs, mbt // query_len)
    reachable = {_classes(r, query_len) for r in range(1, max_rows + 1)}
    within = {_classes(r, query_len) for r in range(1, num_decodes + 1)}
    # Every class reachable within variant 0's batch is compiled; no count
    # repeats a class already covered.
    assert reachable & within <= covered
    assert len(covered) == 1 + len(counts)
