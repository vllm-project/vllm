# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace as NS

import torch


def test_post_peer_veto(monkeypatch):
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import hybrid

    q = 8
    layers = [
        NS(
            layer_idx=i,
            use_attn_res=True,
            is_block_write_layer=i % 12 == 0,
            prev_valid_blocks=(i + 11) // 12,
        )
        for i in range(93)
    ]
    rows = (56, 72, 128)
    fused = {*range(3, 92, 4), 92}
    modules = set(range(1, 93))
    rt = NS(
        layers=layers,
        device="cpu",
        q=q,
        group=object(),
        attention={
            i: NS(
                fused=True if i in fused else None,
                fused_rows=(rows[0],),
                wide=rows,
            )
            for i in modules
        },
    )
    peer = torch.tensor(hybrid._post_plan(rt, modules, rows))
    pos = rows[0] // q - 1
    assert ((peer[pos] > 0) & (peer[pos] <= 8)).sum() == 61
    assert (peer[rows[1] // q - 1] > 0).sum() == 85

    def vote(flags, op, group):
        assert op == torch.distributed.ReduceOp.MIN
        assert group is rt.group
        flags.copy_(torch.minimum(flags, torch.stack((peer, -peer))))

    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    assert hybrid._post_consensus(rt, modules, rows) == rows
    peer[pos, 3] -= 8
    assert hybrid._post_consensus(rt, modules, rows) == rows[1:]
    peer.zero_()
    assert hybrid._post_consensus(rt, modules, rows) == ()

    peer = torch.tensor(hybrid._post_plan(rt, modules, rows))
    assert hybrid._post_consensus(rt, modules, ()) == ()
    peer[pos, 1] += 1
    assert hybrid._post_consensus(rt, modules, rows) == rows[1:]


def test_post_rows():
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import hybrid

    rows = hybrid._TP8_POST_ROWS
    assert rows and tuple(sorted(set(rows))) == rows
    assert set(rows) <= set(range(72, 129, 8))
    assert set(rows) <= set(hybrid._POST_QUANT_FIRST)
    assert set(rows) <= set(hybrid._POST_QUANT_LAST)
