# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate cooperative sampler argument views without CUDA or a TP group."""

from types import SimpleNamespace as NS

import torch


def check_banks(steps_cls):
    v = torch.zeros(2, 5)
    spec = NS(
        input_buffers=NS(input_ids=v),
        _anchor_idx=v,
        draft_tokens=v,
        temperature=v,
        seeds=v,
    )
    # Exercise all source/destination pairs, including non-zero rank offsets.
    for rank in range(8):
        sharded = NS(
            comm=NS(tp=8, rank=rank, group=None),
            device="cpu",
            vs=20480,
            voff=rank * 20480,
            vocab=163840,
        )

        def args(steps, b):
            return steps._args(spec, b, v, v, v, v, v, v)[17:21]

        steps = steps_cls(sharded, 5, small=True)
        steps.ok = True
        assert steps.count.shape == (4, 8)
        for b in range(1, 6):
            local = torch.empty((5 * b, 1), dtype=torch.bfloat16)
            assert steps.serves(b, 5, local) == (b <= 4)
        for bad_width in (0, 5):
            try:
                args(steps, bad_width)
            except AssertionError:
                pass
            else:
                raise AssertionError("Unexpected small sampler width accepted")
        for width in (2, 3, 4):
            prev = args(steps, width - 1)
            curr = args(steps, width)
            for a, b, stride in zip(prev, curr, (12800, 8, 320, 8)):
                assert a.is_contiguous() and b.is_contiguous()
                assert a.dtype == b.dtype == torch.int64
                assert a.data_ptr() % 16 == b.data_ptr() % 16 == 0
                assert b.data_ptr() - a.data_ptr() == 8 * stride
                assert a.numel() == b.numel() <= stride
            assert torch.equal(curr[-1], prev[-1] + 2560)
        w1, c1, m1, p1 = args(steps, 1)
        w2, c2, m2, _ = args(steps, 2)
        assert p1.tolist() == [4096 * (i + 1) for i in range(8)]
        assert (w1.numel(), c1.numel(), m1.numel()) == (12800, 5, 320)
        for x in [w1, m1]:
            x.fill_(17)
        assert not w2.any() and not m2.any()
        # At call 16382, the old shared-counter scheme sees call 0's tag
        # and parity again. The B2-only counter is on its second invocation.
        period = 2 * 8191
        c2.add_(320)
        c1.add_(320 * (period - 1))
        assert (args(steps, 2)[1] == 320).all()
        assert (args(steps, 1)[1] == 320 * (period - 1)).all()
        assert not steps.count[:, 5:].any()
        # The non-small case must retain the original ABI.
        large = steps_cls(sharded, 5)
        for b in range(1, 5):
            w, c, m, p = args(large, b)
            assert w is large.words and c is large.count
            assert m is large.box and p is large.peers
            assert all(x.ndim == 1 for x in [w, c, m, p])


def test_markov_banks(monkeypatch):
    import torch.distributed._symmetric_memory as symm_mem

    from vllm.models.kimi_k3.nvidia.specialized_decode import symm
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.markov import (
        ShardedMarkovSteps,
    )

    monkeypatch.delenv("K31_MK1_VT", raising=False)
    monkeypatch.setattr(symm_mem, "empty", torch.empty)
    monkeypatch.setattr(
        symm,
        "peer_rendezvous",
        lambda *args: NS(buffer_ptrs=[4096 * (i + 1) for i in range(8)]),
    )
    check_banks(ShardedMarkovSteps)
