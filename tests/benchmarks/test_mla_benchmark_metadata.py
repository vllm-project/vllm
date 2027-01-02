# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import Counter
from pathlib import Path

import pytest
import torch

from vllm.v1.attention.backends.utils import split_decodes_and_prefills


@pytest.mark.parametrize(
    ("spec", "threshold", "uniform", "expected"),
    [
        ("1q1k_8q1s1k", 512, False, (8, 1, 8, 1024)),
        ("1q1k_8q1s1k", 128, True, (8, 1, 8, 1024)),
        ("8q1s1k_1q1k", 128, True, (8, 1, 8, 1024)),
        ("q16_q4s64_q1s128_q1s32", 4, False, (3, 1, 6, 16)),
        ("q16_q4s64_q1s128_q1s32", 4, True, (2, 2, 2, 20)),
        ("q16_q4s64_q1s128_q1s32", -1, False, (0, 4, 0, 22)),
        ("2q1s64", 1, False, (2, 0, 2, 0)),
        ("q16_q32", 1, False, (0, 2, 0, 48)),
    ],
)
def test_mla_benchmark_batch_split(monkeypatch, spec, threshold, uniform, expected):
    bench_dir = Path(__file__).resolve().parents[2] / "benchmarks/attention_benchmarks"
    monkeypatch.syspath_prepend(str(bench_dir))
    from batch_spec import parse_batch_spec
    from mla_runner import _build_common_attention_metadata

    requests = parse_batch_spec(spec)
    block_size = 16
    metadata, num_blocks = _build_common_attention_metadata(
        requests, block_size, torch.device("cpu")
    )
    assert split_decodes_and_prefills(metadata, threshold, uniform) == expected

    q_lens = metadata.query_start_loc_cpu.diff().tolist()
    kv_lens = metadata.seq_lens.tolist()
    assert Counter(zip(q_lens, kv_lens)) == Counter(r.as_tuple() for r in requests)
    assert num_blocks == sum(
        (r.kv_len + block_size - 1) // block_size for r in requests
    )

    # Every query token still maps to its own request's physical KV position.
    slots = []
    for row, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        positions = torch.arange(kv_len - q_len, kv_len)
        blocks = metadata.block_table_tensor[row, positions // block_size]
        slots.append(blocks * block_size + positions % block_size)
    assert torch.equal(metadata.slot_mapping, torch.cat(slots))
