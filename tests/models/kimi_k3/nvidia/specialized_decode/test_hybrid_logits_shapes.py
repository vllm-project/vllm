# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep the extended logits mailbox local to hybrid EP32/48/64 k5 and k7."""

from types import SimpleNamespace

import pytest
import torch

import vllm.config
from vllm.models.kimi_k3.nvidia.specialized_decode.logits_shapes import (
    compact_seats,
    hybrid_context_rows,
    small_seats,
    standalone_arnorm_rows,
    standalone_logits_rows,
    wide_logits_batches,
    wide_logits_rows,
)


@pytest.fixture
def hybrid(monkeypatch):
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            tensor_parallel_size=8,
            decode_context_parallel_size=8,
            pipeline_parallel_size=1,
            data_parallel_size=6,
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
        scheduler_config=SimpleNamespace(max_num_seqs=16),
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    return cfg


@pytest.mark.parametrize("dp", [6, 8])
@pytest.mark.parametrize("limit", [12, 13, 14, 15, 16, 32])
def test_hybrid_logit_rows(hybrid, dp, limit):
    hybrid.parallel_config.data_parallel_size = dp
    hybrid.scheduler_config.max_num_seqs = limit
    batches = wide_logits_batches(8, "cuda", 20480)
    assert tuple(6 * b for b in batches) == tuple(
        n for n in (78, 84, 90, 96) if n <= 6 * limit
    )
    assert tuple(5 * b for b in batches) == tuple(
        n for n in (65, 70, 75, 80) if n <= 5 * limit
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("enable_expert_parallel", False),
        ("tensor_parallel_size", 4),
        ("decode_context_parallel_size", 1),
        ("pipeline_parallel_size", 2),
        ("data_parallel_size", 4),
        ("data_parallel_size", 9),
    ],
)
def test_other_topologies(hybrid, field, value):
    setattr(hybrid.parallel_config, field, value)
    assert not wide_logits_batches(8, "cuda", 20480)


def test_other_shapes(hybrid, monkeypatch):
    assert not wide_logits_batches(4, "cuda", 20480)
    assert not wide_logits_batches(8, "cuda", 8192)
    hybrid.speculative_config.num_speculative_tokens = 7
    assert not wide_logits_batches(8, "cuda", 20480)
    hybrid.speculative_config.num_speculative_tokens = 5
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    assert not wide_logits_batches(8, "cuda", 20480)


@pytest.mark.parametrize("dp", [4, 6, 8])
@pytest.mark.parametrize("k", [4, 5, 6, 7, 8])
@pytest.mark.parametrize(
    "cap", [8, 9, 10, 12, 13, 15, 16, 17, 24, 32, 33, 40, 48, 64, 65]
)
def test_extra_logit_rows(hybrid, dp, k, cap):
    hybrid.parallel_config.data_parallel_size = dp
    hybrid.speculative_config.num_speculative_tokens = k
    hybrid.scheduler_config.max_num_seqs = cap
    for draft in (False, True):
        batches: tuple[int, ...] = ()
        if k == 5 and dp != 4:
            batches = (13, 14, 15, 16)
        elif k == 5 and cap in (24, 32, 40, 48, 64):
            batches = tuple(range(13, 65))
        elif k == 7 and (dp == 6 or cap in compact_seats(dp, k)):
            batches = tuple(range(10, 33 if dp == 4 else 17))
        rows = wide_logits_rows(8, "cuda", 20480, draft=draft)
        assert rows == tuple(b * (k if draft else k + 1) for b in batches if b <= cap)


@pytest.mark.parametrize("k,small", [(5, (8, 12, 16)), (7, (8, 12))])
def test_small_seats(hybrid, monkeypatch, k, small):
    hybrid.parallel_config.data_parallel_size = 4
    hybrid.speculative_config.num_speculative_tokens = k
    before = {dp: compact_seats(dp, k) for dp in (4, 8)}
    monkeypatch.setenv("VLLM_K31_HYB_SMALL_SEATS", "1")
    assert compact_seats(4, k) == small + before[4]
    assert compact_seats(8, k) == before[8]
    for cap in small:
        hybrid.scheduler_config.max_num_seqs = cap
        first = 13 if k == 5 else 10
        batches = wide_logits_batches(8, "cuda", 20480, k=k)
        assert batches == tuple(range(first, cap + 1))
    for dp in (6, 8):
        hybrid.parallel_config.data_parallel_size = dp
        assert small_seats(k) == ()


@pytest.mark.parametrize("dp", [4, 6, 8])
@pytest.mark.parametrize("k", [5, 6, 7])
@pytest.mark.parametrize(
    "cap", [9, 10, 11, 12, 13, 14, 15, 16, 20, 24, 32, 40, 48, 50, 64]
)
def test_hybrid_context_rows(hybrid, dp, k, cap):
    hybrid.parallel_config.data_parallel_size = dp
    hybrid.speculative_config.num_speculative_tokens = k
    hybrid.scheduler_config.max_num_seqs = cap
    expected: tuple[int, ...] = ()
    if k == 5 and dp == 6:
        expected = (84, 90, 96)
    elif k == 5 and dp == 4 and cap in (24, 32, 40, 48, 64):
        expected = tuple(range(84, 385, 6))
    elif k == 7 and (dp == 6 or dp == 4 and cap in (16, 24, 32)):
        expected = tuple(range(88, 257 if dp == 4 else 129, 8))
    assert hybrid_context_rows(8, "cuda", 20480) == tuple(
        n for n in expected if n <= (k + 1) * cap
    )
    assert not hybrid_context_rows(4, "cuda", 20480)
    assert not hybrid_context_rows(8, "cuda", None)


def test_context_fallback(hybrid, monkeypatch):
    hybrid.parallel_config.decode_context_parallel_size = 1
    assert not hybrid_context_rows(8, "cuda", 20480)
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    assert not hybrid_context_rows(8, "cuda", 20480)


@pytest.mark.parametrize("k", [5, 7])
def test_hybrid_arnorm_rows(hybrid, monkeypatch, k):
    from vllm.models.kimi_k3.nvidia.specialized_decode.logits_shapes import (
        hybrid_arnorm_rows,
    )

    hybrid.speculative_config.num_speculative_tokens = k
    for cap in range(1, 18):
        hybrid.scheduler_config.max_num_seqs = cap
        assert hybrid_arnorm_rows(8, "cuda", 20480) == tuple(
            k * b for b in range(2, cap + 1) if k * b <= 64
        )
    assert not hybrid_arnorm_rows(8, "cuda", 10240)
    assert not hybrid_arnorm_rows(4, "cuda", 20480)
    hybrid.parallel_config.data_parallel_size = 8
    assert not hybrid_arnorm_rows(8, "cuda", 20480)
    hybrid.parallel_config.data_parallel_size = 6
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    assert not hybrid_arnorm_rows(8, "cuda", 20480)


@pytest.mark.parametrize("k", [5, 7])
def test_standalone_arnorm_rows(hybrid, monkeypatch, k):
    pc = hybrid.parallel_config
    pc.enable_expert_parallel = False
    pc.data_parallel_size = 1
    hybrid.speculative_config.num_speculative_tokens = k
    assert not standalone_arnorm_rows(8, "cuda", 20480)
    hybrid.speculative_config.target_parallel_config = SimpleNamespace(**vars(pc))
    pc = hybrid.speculative_config.target_parallel_config
    for cap in range(1, 49):
        hybrid.scheduler_config.max_num_seqs = cap
        assert standalone_arnorm_rows(8, "cuda", 20480) == tuple(
            k * b for b in range(2, cap + 1) if k * b <= 64
        )
        assert not hybrid_context_rows(8, "cuda", 20480)
        assert not wide_logits_rows(8, "cuda", 20480, draft=False)
    for field, other in (
        ("enable_expert_parallel", True),
        ("data_parallel_size", 6),
        ("pipeline_parallel_size", 2),
        ("tensor_parallel_size", 4),
        ("decode_context_parallel_size", 1),
    ):
        with monkeypatch.context() as m:
            m.setattr(pc, field, other)
            assert not standalone_arnorm_rows(8, "cuda", 20480)
    assert not standalone_arnorm_rows(4, "cuda", 20480)
    assert not standalone_arnorm_rows(8, "cuda", 10240)
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
        assert not standalone_arnorm_rows(8, "cuda", 20480)
    hybrid.speculative_config.num_speculative_tokens = 4
    assert not standalone_arnorm_rows(8, "cuda", 20480)
    hybrid.speculative_config = None
    assert not standalone_arnorm_rows(8, "cuda", 20480)
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    assert not standalone_arnorm_rows(8, "cuda", 20480)


@pytest.mark.parametrize(
    "k, widths", [(5, (48, 54, 60, 66, 72)), (7, (48, 56, 64, 72))]
)
def test_standalone_logits_rows(hybrid, monkeypatch, k, widths):
    spec = hybrid.speculative_config
    spec.num_speculative_tokens = k
    spec.target_parallel_config = hybrid.parallel_config
    assert not standalone_logits_rows(8, "cuda", 20480)
    hybrid.parallel_config.enable_expert_parallel = False
    hybrid.parallel_config.data_parallel_size = 1
    for cap in range(1, 49):
        hybrid.scheduler_config.max_num_seqs = cap
        assert standalone_logits_rows(8, "cuda", 20480) == tuple(
            n for n in widths if n <= (k + 1) * cap
        )
    assert not standalone_logits_rows(8, "cuda", 10240)
    assert not standalone_logits_rows(4, "cuda", 20480)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    assert not standalone_logits_rows(8, "cuda", 20480)
