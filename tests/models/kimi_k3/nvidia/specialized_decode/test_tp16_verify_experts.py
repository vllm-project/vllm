# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP16 q8 schedule binding. No model weights or GPU allocations required."""

from types import SimpleNamespace as NS

import pytest
import torch


@pytest.fixture
def setup(monkeypatch):
    pytest.importorskip("cutlass.cute")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import (
        sparse_dcp_tp16,
        verify_merge,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe import front
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import decode

    monkeypatch.setattr(front, "STEP_CAP", 64)
    monkeypatch.setattr(sparse_dcp_tp16, "prepare_pair", lambda *args: None)
    log = NS(ordered=True, veto=False, fail=None, votes=[])
    monkeypatch.setattr(verify_merge, "prepare_verify_merge", lambda _: log.ordered)
    rt = object.__new__(decode.SpecializedDecode)
    rt.dep, rt.hybrid, rt.attention = False, None, {}
    rt.tp, rt.dcp, rt.q = 16, 16, 8
    rt.cache_config = NS(num_gpu_blocks=123)
    rt.device = torch.device("cpu")
    rt.group = object()
    rt.layers = [NS(layer_idx=i, mlp=NS(moe_renormalize=True)) for i in range(93)]
    rt.feed_forward = {0: object()}
    rt.feed_forward.update(
        {i: object.__new__(decode.PreparedMoE) for i in range(1, 93)}
    )

    def prepare(self, rows, renorm, *, pair_index):
        assert renorm
        if rows == log.fail:
            raise RuntimeError("simulated compile failure")
        return (rows, pair_index)

    def vote(ready, op, group):
        assert op == torch.distributed.ReduceOp.MIN and group is rt.group
        log.votes.append(ready.item())
        if log.veto:
            ready.zero_()

    monkeypatch.setattr(decode.PreparedMoE, "claimed_verify", prepare)
    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    rt.verify16 = rt._verify_providers(16)
    return rt, log, front


def test_mixed_width_rebind(setup):
    rt, log, _ = setup
    rt.prepare_kv()
    assert log.votes == [1]
    assert set(rt.verify_mlps) == {16, 24, 32}
    for rows, providers in rt.verify_mlps.items():
        assert providers[0] is rt.feed_forward[0]
        assert all(providers[i] == (rows, rows == 16) for i in range(1, 93))
    assert rt.verify16[1] == (16, False)
    rt.cache_config.num_gpu_blocks = None
    rt.prepare_kv()
    assert not rt.kv_prepared
    assert rt.verify_mlps == {16: rt.verify16}
    rt.cache_config.num_gpu_blocks = 125
    log.ordered = False
    rt.prepare_kv()
    assert log.votes == [1] and rt.kv_prepared
    assert rt.verify_mlps == {16: rt.verify16}


@pytest.mark.parametrize("wide", [True, False])
def test_four_requests_of_six_rows(setup, monkeypatch, wide):
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import decode

    rt, log, _ = setup
    rt.q, rt.verify16 = 6, rt.feed_forward
    monkeypatch.setattr(
        decode, "envs", NS(VLLM_KIMI_K3_TP16_WIDE_VERIFY=wide), raising=True
    )
    rt.prepare_kv()
    assert log.votes == [1] * wide
    assert set(rt.verify_mlps) == ({24} if wide else {16})


@pytest.mark.parametrize("reason", ["missing", "peer", "jit", "cap", "disabled"])
def test_original_on_incomplete_bind(setup, reason):
    rt, log, front = setup
    if reason == "missing":
        rt.feed_forward[72] = None
    elif reason == "peer":
        log.veto = True
    elif reason == "jit":
        log.fail = 32
    elif reason == "cap":
        front.STEP_CAP = 112
    else:
        rt.verify16 = rt.feed_forward
    rt.prepare_kv()
    assert log.votes == [int(reason == "peer")]
    assert rt.kv_prepared and rt.verify_mlps == {16: rt.verify16}


@pytest.mark.parametrize("wide", ["0", "1"])
def test_six_row_requests_keep_the_24_row_entries(monkeypatch, wide):
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common import policy

    monkeypatch.setenv("K31_S30K", "6")
    monkeypatch.setenv("VLLM_KIMI_K3_TP16_WIDE_VERIFY", wide)
    monkeypatch.setattr(policy, "REMAP_ROWS", policy._remap_rows())
    assert policy.batch_table("13-24:4,25-32:3")[24] == (4 if wide == "1" else 3)
