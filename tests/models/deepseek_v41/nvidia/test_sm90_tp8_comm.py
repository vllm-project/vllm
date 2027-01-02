# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SM90 TP8 NVLink multicast mHC fusion and Engram column gather."""

import types

import pytest
import torch

from vllm.models.deepseek_v41.common.engram import Engram
from vllm.models.deepseek_v41.nvidia.ops import mhc


@pytest.mark.parametrize(
    ("value", "tp", "multicast", "sleep_mode", "expected"),
    [
        (90, 8, 1, False, True),
        (90, 8, 1, True, True),
        (90, 8, 0, False, False),
        (90, 4, 1, False, False),
        (103, 4, 1, False, True),
        (103, 4, 1, True, True),
    ],
)
def test_sm90_mhc_overlap_and_all_reduce_gating(
    monkeypatch, value, tp, multicast, sleep_mode, expected
):
    monkeypatch.setattr(
        mhc,
        "current_platform",
        types.SimpleNamespace(
            is_device_capability=lambda c: c == value,
            is_device_capability_family=lambda f: f == value // 10 * 10,
        ),
    )
    monkeypatch.setattr(mhc, "is_deep_gemm_supported", lambda: True)
    comm = types.SimpleNamespace(
        ca_comm=types.SimpleNamespace(mnnvl_lamport_ag_multicast_ptr=multicast)
    )
    monkeypatch.setattr(
        mhc, "get_tp_group", lambda: types.SimpleNamespace(device_communicator=comm)
    )
    config = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(
            tensor_parallel_size=tp,
            enable_expert_parallel=False,
            use_ubatching=False,
        ),
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(hidden_size=5120, hc_mult=4),
            enable_sleep_mode=sleep_mode,
        ),
    )
    assert mhc.supports_mhc_all_reduce(config) is expected
    assert mhc.supports_mhc_overlap(config) is expected


def test_engram_set_column_gather_routes_heads_and_wkv():
    engram = object.__new__(Engram)
    engram.embed_tokens = types.SimpleNamespace(
        tp_size=8, dp_size=1, n_hash_cols=6, part_n_hash_cols=1
    )
    engram.use_sequence_parallel = False
    engram._batch = None
    engram._prefetch_done = None
    engram.staged_rows = torch.randn(4, 1, 16, dtype=torch.bfloat16)

    calls: list[tuple[int, int]] = []

    def fake_gather(x: torch.Tensor) -> torch.Tensor:
        calls.append(tuple(x.shape))
        return x.repeat(1, 8)

    class _FakeWkv:
        gather_output = True

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, :32]

    engram.wkv = _FakeWkv()
    engram.set_column_gather(fake_gather)
    assert engram.wkv.gather_output is False

    heads = engram.embed(torch.zeros(4, 6, dtype=torch.int64))
    assert heads.shape == (4, 6, 16)
    assert calls == [(4, 16)]

    # Simulate the wkv + column gather path in Engram.forward
    kv = engram._gather_columns(engram.wkv(heads.flatten(-2)))
    assert kv.shape == (4, 256)
    assert calls == [(4, 16), (4, 32)]
