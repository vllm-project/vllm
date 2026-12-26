# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 peer verification eligibility for compact TP8 decode batches."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from vllm.v1.worker.gpu.spec_decode.k31_peer import adapter

MODES = ("standard", "block", "synthetic")


def runner_and_batch(n, k=7):
    cap = 16 if n <= 16 else 32 if n <= 32 else 64
    slots = np.arange(cap - 1, cap - 1 - n, -1)
    temperature = NS(np=np.ones(cap))
    sampler = NS(
        needs_logits_processing=np.zeros(cap, dtype=bool),
        may_mask_logits=np.zeros(cap, dtype=bool),
        sampling_states=NS(temperature=temperature, draft_temperature=temperature),
        use_fp64_gumbel=False,
        return_sampling_mask=False,
        compute_nans=False,
        trace_replay_state=None,
        get_logprobs_dims=lambda indices: None,
    )
    rejection = NS(
        num_speculative_steps=k,
        watermark_key=None,
        enable_adaptive_verification=False,
        fly_window_size=0,
        use_block_verification=True,
        synthetic_conditional_rates=None,
    )
    runner = NS(
        sampler=sampler,
        rejection_sampler=rejection,
        masked_token_ids=None,
        batch_sharder=None,
        pcp_manager=None,
        use_pp=False,
        dp_size=6,
        dcp_size=8,
        vocab_size=163840,
        _drs=None,
    )
    batch = NS(
        num_reqs=n,
        num_draft_tokens=k * n,
        logits_indices=np.arange(n * (k + 1)),
        cu_num_logits_np=np.arange(n + 1) * (k + 1),
        idx_mapping=slots,
        idx_mapping_np=slots,
    )
    return runner, batch


@pytest.mark.parametrize(
    "n,k,dp",
    [(n, 7, dp) for n in (*range(1, 18), 24, 31, 32) for dp in (4, 6, 8)]
    + [(n, 5, 4) for n in (1, 8, 16, 32, 40, 48, 63, 64)],
)
@pytest.mark.parametrize("mode", MODES)
def test_peer_eligibility(n, k, dp, mode):
    runner, batch = runner_and_batch(n, k)
    runner.dp_size = dp
    runner.rejection_sampler.use_block_verification = mode == "block"
    if mode == "synthetic":
        runner.rejection_sampler.synthetic_conditional_rates = np.ones(k)
    assert adapter._mode(runner.rejection_sampler) == mode
    assert adapter.compatible(runner)
    assert adapter.allowed(runner, batch, None)
    assert not adapter.allowed(runner, batch, object())
    slot = batch.idx_mapping_np[-1]
    s = runner.sampler
    for a in (s.may_mask_logits, s.needs_logits_processing):
        a[slot] = True
        assert not adapter.allowed(runner, batch, None)
        a[slot] = False
    for temp in (0.0, 0.8):
        s.sampling_states.temperature.np[slot] = temp
        assert not adapter.allowed(runner, batch, None)
    s.sampling_states.temperature.np[slot] = 1.0
    assert adapter.allowed(runner, batch, None)
    batch.cu_num_logits_np[1] -= 1
    assert not adapter.allowed(runner, batch, None)
    batch.cu_num_logits_np[1] += 1
    batch.num_draft_tokens -= 1
    assert not adapter.allowed(runner, batch, None)


def test_peer_rejects_unsupported_modes():
    runner, batch = runner_and_batch(12)
    for obj, name, value in [
        (runner, "masked_token_ids", object()),
        (runner.sampler, "compute_nans", True),
        (runner.sampler, "trace_replay_state", object()),
        (runner.sampler, "use_fp64_gumbel", True),
        (runner.sampler, "return_sampling_mask", True),
        (runner.rejection_sampler, "watermark_key", 17),
        (runner.rejection_sampler, "enable_adaptive_verification", True),
        (runner.rejection_sampler, "fly_window_size", 1),
        (runner.rejection_sampler, "synthetic_conditional_rates", np.ones(7)),
    ]:
        old = getattr(obj, name)
        setattr(obj, name, value)
        assert not adapter.compatible(runner)
        assert not adapter.allowed(runner, batch, None)
        setattr(obj, name, old)
    assert adapter.compatible(runner)
    runner.sampler.get_logprobs_dims = lambda indices: (1, 1)
    assert not adapter.allowed(runner, batch, None)


@pytest.mark.parametrize("mode", MODES)
def test_replay_refreshes_sampling_metadata(mode):
    import torch

    from vllm.v1.worker.gpu.spec_decode.k31_peer.replay import VerifyGraph

    # Simulate graph writes on CPU. A later replay must not change any result
    # still in use by asynchronous request state updates.
    graph = VerifyGraph.__new__(VerifyGraph)
    graph.mode = mode
    graph.head = torch.zeros(16, 2, dtype=torch.bfloat16)
    graph.ids = torch.zeros(16, dtype=torch.int32)
    graph.pos = torch.zeros(16, dtype=torch.int64)
    graph.idx = torch.zeros(2, dtype=torch.int64)
    graph.seed = torch.zeros(16, dtype=torch.int64)
    graph.rates = torch.ones(7)
    graph.outputs = (
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(2, dtype=torch.int32),
    )

    def replay():
        graph.outputs[0].copy_(graph.seed[graph.idx])
        graph.outputs[1].copy_(graph.ids[:2])

    graph.graph = NS(replay=replay)
    slots = torch.tensor([15, 3])
    seeds = torch.arange(16) + 100
    ids = torch.arange(16, dtype=torch.int32)
    pos = torch.arange(16)
    head = torch.ones_like(graph.head)
    rates = torch.full((7,), 0.5) if mode == "synthetic" else None
    first = graph.run(head, ids, pos, slots, seeds, rates)
    slots[:] = torch.tensor([2, 5])
    seeds.add_(20)
    ids.add_(1)
    pos.add_(5)
    head.zero_()
    if rates is not None:
        rates.fill_(0.125)
    second = graph.run(head, ids, pos, slots, seeds, rates)
    assert first[0].tolist() == [115, 103]
    assert first[1].tolist() == [0, 1]
    assert second[0].tolist() == [122, 125]
    assert second[1].tolist() == [1, 2]
    assert torch.equal(graph.head, head) and torch.equal(graph.pos, pos)
    assert rates is None or torch.equal(graph.rates, rates)
    with pytest.raises(ValueError, match="Mismatched verification mode"):
        other = torch.ones(7) if rates is None else None
        graph.run(head, ids, pos, slots, seeds, other)
    with pytest.raises(ValueError, match="Wrong staged metadata"):
        graph.run(head, ids, pos, slots[:1], seeds, rates)


@pytest.mark.parametrize(
    "n,cap,k",
    [(n, c, 7) for n in (8, 11, 12, 13, 14, 15, 16) for c in range(n, 17)]
    + [(8, 17, 7), (9, 16, 7), (10, 16, 7), (11, 17, 7), (12, 17, 7)]
    + [(n, 24, 7) for n in (8, 17, 23, 24)]
    + [(n, 32, 7) for n in (8, 9, 16, 17, 24, 31, 32)]
    + [(n, 24, 5) for n in (8, 17, 23, 24)]
    + [(n, c, 5) for c in (32, 40, 48, 64) for n in (8, 9, 31, c - 1, c)],
)
@pytest.mark.parametrize("mode", MODES)
def test_k31_staged_verifier_inputs(n, cap, k, mode):
    import torch

    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("requires CUDA")
    from vllm.v1.worker.gpu.spec_decode.k31_peer.replay import VerifyGraph

    class Reader:
        device = torch.device("cuda", torch.cuda.current_device())
        full = range(cap)
        max_reqs = 16 if cap < 18 else 32 if cap <= 32 else 64
        head = torch.zeros(8 * max_reqs, 20480, dtype=torch.bfloat16, device="cuda")
        pool = torch.cuda.graph_pool_handle()

        @staticmethod
        def verify(head, ids, cu, pos, idx, reqs, steps, temp, seed, *, block, rates):
            return seed[idx], ids + pos.int()

    Reader.k = k
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        graph = VerifyGraph(Reader(), n, cap, stream, mode)
        assert (graph._stage is not None) == (cap != 17)
        # Move input allocations between replays. A strided seed must fall back.
        seeds = torch.arange(4 * cap, device="cuda")
        for fresh in (
            seeds[:cap],
            seeds[1 : 1 + cap],
            seeds[::4],
            seeds[2 * cap : 3 * cap],
        ):
            head = torch.randn_like(graph.head)
            idx = torch.randperm(cap, device="cuda")[:n]
            r = (k + 1) * n
            pos = torch.arange(r, device="cuda") + 100
            ids = torch.randint(0, 163840, (r,), dtype=torch.int32, device="cuda")
            rates = torch.rand_like(graph.rates) if mode == "synthetic" else None
            a, b = graph.run(head, ids, pos, idx, fresh, rates)
            assert torch.equal(a, fresh[idx])
            assert torch.equal(b, ids + pos.int())
            assert torch.equal(graph.head, head)
            assert torch.equal(graph.seed, fresh)
            assert rates is None or torch.equal(graph.rates, rates)


@pytest.mark.parametrize("cap", [*range(1, 19), 32, 4096])
def test_peer_graph_widths(cap):
    widths = (8, 11, 12, 13, 14, 15, 16) if cap <= 16 else (12, 13, 14, 15, 16)
    expected = tuple(n for n in widths if n <= cap)
    assert adapter._graph_widths(cap, 7, range(1, 129)) == expected
    assert adapter._graph_widths(cap, 7, range(1, 73)) == (
        (8,) if 8 <= cap <= 16 else ()
    )


@pytest.mark.parametrize("n", [8, 11])
@pytest.mark.parametrize("dp", [4, 6, 8])
def test_peer_padding_uses_live_width(n, dp):
    r, b = runner_and_batch(n)
    r.dp_size = dp
    b.num_reqs_after_padding = 12 if dp == 6 else 16
    assert adapter.allowed(r, b, None)
    b.logits_indices = np.arange(b.num_reqs_after_padding * 8)
    assert not adapter.allowed(r, b, None)
    b.logits_indices = np.arange(n * 8)
    b.idx_mapping = np.arange(b.num_reqs_after_padding)
    assert not adapter.allowed(r, b, None)


@pytest.mark.parametrize("dp,k", [(4, 6), (8, 5), (8, 6), (7, 7), (9, 7)])
def test_peer_rejects_unsupported_wide_configs(dp, k):
    r, b = runner_and_batch(8)
    r.dp_size = dp
    r.rejection_sampler.num_speculative_steps = k
    b.num_draft_tokens = 8 * k
    b.logits_indices = np.arange(8 * (k + 1))
    b.cu_num_logits_np = np.arange(9) * (k + 1)
    assert not adapter.allowed(r, b, None)
