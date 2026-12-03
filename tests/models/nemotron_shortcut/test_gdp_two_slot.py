# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The two-slot GDP verify (gdp_frv.py) against the per-token CUDA verify it
replaces, bit for bit over chained draft windows; the block-boundary copies of
its states (gdp_frv_align.py) against per-row replays; and the hook the core's
two-slot speculative state calls."""

import random

import pytest
import torch

from vllm.models.nemotron_shortcut.nvidia import gdp_frv, gdp_recur
from vllm.models.nemotron_shortcut.nvidia import gdp_frv_align as align
from vllm.models.nemotron_shortcut.nvidia.gdp import two_slot_verify_supported
from vllm.platforms import current_platform

T, NH, DK, DV = 6, 3, 128, 64  # a five-token draft window

cuda_only = pytest.mark.skipif(
    not current_platform.is_cuda() or not gdp_recur.supported(NH, DK, DV),
    reason="needs CUDA and NVRTC (cuda-python)",
)


def test_two_slot_needs_the_core_state_and_the_recurrence():
    expected = align.TwoSlotStateCopy is not None
    assert two_slot_verify_supported(5, True) is expected
    assert two_slot_verify_supported(1, True) is expected
    assert not two_slot_verify_supported(0, True)
    assert not two_slot_verify_supported(5, False)
    # The records of a window must fit in one state slot of a head.
    assert gdp_frv.frv_supported(15) and not gdp_frv.frv_supported(16)
    assert not gdp_frv.frv_supported(1)


@pytest.mark.skipif(
    align.TwoSlotStateCopy is None, reason="needs the core's two-slot state"
)
def test_align_replay_is_the_core_copy_hook():
    assert issubclass(align.FrvAlignReplay, align.TwoSlotStateCopy)


def test_align_decisions():
    """The host reference of the copy kernel's per-row decisions, in batch
    order through an idx_mapping with an unused row; 16-token blocks."""
    idx = [1, -1, 0, 2, 3]
    # Pre-copy (src column, running column, records): req 1 is a fresh
    # request, req 2 stays in its block.
    src, run, nbias = [2, -1, 3, 4], [3, 0, 3, 6], [4, 1, 2, 0]
    rows = align.decisions(align.MODE_PRECOPY, 5, idx, src, run, nbias, None, None, 16)
    assert rows == [(0, 2, 3, 4), (3, 4, 6, 0)]
    # Postprocess (accepted, running column, computed tokens): req 1 ends on
    # the block end with all accepted (the snapshot replayed in place), req 0
    # crossed it with one accepted draft before it, req 2 reached none, req 3
    # ends on it with three drafts to replay.
    acc, run, computed = [3, 6, 2, 4], [2, 1, 2, 3], [33, 32, 45, 64]
    rows = align.decisions(
        align.MODE_POSTPROCESS, 5, idx, None, run, None, acc, computed, 16
    )
    assert rows == [(1, 1, 1, 5), (0, 2, 1, 1), (3, 3, 3, 3)]


def _column(t: torch.Tensor, j: int) -> torch.Tensor:
    # A unit-stride copy even for one row (the kernels check the stride).
    return t[:, j].clone(memory_format=torch.contiguous_format)


def _window_inputs(gen, batch, heads, lens, device):
    """BF16 window inputs [B, T, ...]; the padding of short windows is zero."""
    pad = torch.arange(T) >= lens[:, None]

    def make(*shape, scale=1.0):
        x = torch.randn(batch, T, *shape, generator=gen) * scale
        x[pad] = 0
        return x.to(device=device, dtype=torch.bfloat16)

    q, k, v = make(heads, DK), make(NH, heads, DK), make(NH, heads, DV, scale=3)
    a, b = make(heads, scale=4), make(NH, heads, scale=3)
    return q, k, v, a, b, pad.to(device)


class _Chain:
    """Pools and index tables for B requests: the per-token verify's T state
    slots per request, the two-slot verify's 2 (+1 scratch)."""

    def __init__(self, gen, batch, heads, device):
        self.batch = batch
        init = torch.randn(batch, heads, DV, DK, generator=gen).to(device)
        init[0::3] *= 1e-39  # denormal states
        init[1::3] *= 1e4
        self.per_token = torch.zeros(batch * T + 1, heads, DV, DK, device=device)
        self.two_slot = torch.zeros(batch * 3 + 1, heads, DV, DK, device=device)
        arange = torch.arange(batch * T, device=device, dtype=torch.int32)
        self.slots = (arange + 1).view(batch, T)
        self.cols = (arange[: batch * 3] + 1).view(batch, 3)
        self.per_token[self.slots[:, 0].long()] = init
        self.two_slot[self.cols[:, 0].long()] = init
        self.num_accepted = torch.ones(batch, dtype=torch.int32, device=device)
        self.A_log = torch.randn(heads, generator=gen).to(device) * 0.5
        self.dt_bias = torch.randn(heads, generator=gen).to(device) * 0.5

    def per_token_step(self, q, k, v, a, b, pad, out):
        read = self.slots.gather(1, (self.num_accepted.long() - 1)[:, None])
        gdp_recur.gdp_recur_mtp_cuda(
            q,
            k,
            v,
            self.per_token,
            read.squeeze(1).contiguous(),
            self.A_log,
            a,
            self.dt_bias,
            b,
            output=out,
            ssm_state_indices=self.slots.masked_fill(pad, -1).contiguous(),
        )

    def two_slot_step(self, q, k, v, a, b, out):
        snap, rec = _column(self.cols, 0), _column(self.cols, 1)
        npend = (self.num_accepted - 1).clamp(0, T - 1)
        gdp_frv.gdp_frv_verify(
            q,
            k,
            v,
            self.two_slot,
            snap,
            rec,
            npend,
            snap,
            self.A_log,
            a,
            self.dt_bias,
            b,
            output=out,
        )

    def accepted(self, num_accepted, dst):
        """The two-slot accepted state, replayed into the column `dst`, and
        the per-token verify's snapshot at the accepted position."""
        snap, rec = _column(self.cols, 0), _column(self.cols, 1)
        gdp_frv.gdp_frv_replay(
            self.two_slot, snap, rec, num_accepted - 1, _column(self.cols, dst), T
        )
        at = self.slots.gather(1, (num_accepted.long() - 1)[:, None]).squeeze(1)
        return self.two_slot[self.cols[:, dst].long()], self.per_token[at.long()]


def _plan(gen, batch, steps):
    """Per step: each request's window length (some short) and how many of
    its tokens are accepted."""
    plan = []
    for _ in range(steps):
        lens = torch.full((batch,), T)
        short = torch.rand(batch, generator=gen) < 0.2
        lens[short] = torch.randint(1, T, (int(short.sum()),), generator=gen)
        accepted = torch.minimum(torch.randint(1, T + 1, (batch,), generator=gen), lens)
        plan.append((lens, accepted.to(torch.int32)))
    return plan


@cuda_only
@pytest.mark.parametrize("batch", [1, 7, 64])
@pytest.mark.parametrize("heads", [2, 10])
def test_two_slot_verify_matches_per_token_verify(batch, heads):
    """Outputs, the snapshot after the first token and the replayed accepted
    state equal the per-token verify's, bit for bit, over chained steps with
    short windows; a replay in place into the record block does too."""
    device = torch.device(current_platform.device_type)
    gen = torch.Generator().manual_seed(batch * 100 + heads)
    chain = _Chain(gen, batch, heads, device)
    for step, (lens, accepted) in enumerate(_plan(gen, batch, 24)):
        q, k, v, a, b, pad = _window_inputs(gen, batch, heads, lens, device)
        out = torch.zeros(batch, T, heads, DV, device=device, dtype=torch.bfloat16)
        two_slot_out = torch.zeros_like(out)
        chain.per_token_step(q, k, v, a, b, pad, out)
        chain.two_slot_step(q, k, v, a, b, two_slot_out)
        assert torch.equal(two_slot_out, out), step
        snapshot = chain.two_slot[chain.cols[:, 0].long()]
        assert torch.equal(snapshot, chain.per_token[chain.slots[:, 0].long()])
        accepted = accepted.to(device)
        replayed, expected = chain.accepted(accepted, dst=2)
        assert torch.equal(replayed, expected), step
        if step % 5 == 4:
            # In place on the record block, as a block-boundary copy does.
            saved = chain.two_slot.clone()
            replayed, expected = chain.accepted(accepted, dst=1)
            assert torch.equal(replayed, expected), step
            chain.two_slot.copy_(saved)
        chain.num_accepted = accepted


@cuda_only
def test_two_slot_verify_sees_its_records():
    """A changed record changes the next step's outputs: the comparison above
    is sensitive to the replay."""
    device = torch.device(current_platform.device_type)
    gen = torch.Generator().manual_seed(7)
    batch, heads = 4, 2
    chain = _Chain(gen, batch, heads, device)
    lens = torch.full((batch,), T)
    for accepted in (torch.full((batch,), T), torch.full((batch,), 3)):
        q, k, v, a, b, pad = _window_inputs(gen, batch, heads, lens, device)
        out = torch.zeros(batch, T, heads, DV, device=device, dtype=torch.bfloat16)
        chain.per_token_step(q, k, v, a, b, pad, out)
        chain.two_slot_step(q, k, v, a, b, torch.zeros_like(out))
        chain.num_accepted = accepted.to(device=device, dtype=torch.int32)
    # One bit of the first draft token's first coefficient of row 7.
    record = chain.two_slot[int(chain.cols[0, 1])][0].view(-1).view(torch.int32)
    record[NH * DK * (T - 1) + 7] ^= 1 << 20
    q, k, v, a, b, pad = _window_inputs(gen, batch, heads, lens, device)
    out = torch.zeros(batch, T, heads, DV, device=device, dtype=torch.bfloat16)
    two_slot_out = torch.zeros_like(out)
    chain.per_token_step(q, k, v, a, b, pad, out)
    chain.two_slot_step(q, k, v, a, b, two_slot_out)
    assert not torch.equal(two_slot_out[0], out[0])
    assert torch.equal(two_slot_out[1:], out[1:])


@cuda_only
def test_two_slot_verify_graph_replay_is_bitwise():
    device = torch.device(current_platform.device_type)
    batch, heads = 8, 4
    gen = torch.Generator().manual_seed(3)
    lens = torch.full((batch,), T)
    q, k, v, a, b, _ = _window_inputs(gen, batch, heads, lens, device)
    chain = _Chain(gen, batch, heads, device)
    chain.num_accepted = torch.randint(
        1, T + 1, (batch,), generator=gen, dtype=torch.int32
    ).to(device)
    original = chain.two_slot.clone()
    eager = torch.zeros(batch, T, heads, DV, device=device, dtype=torch.bfloat16)
    chain.two_slot_step(q, k, v, a, b, eager)
    eager_pool = chain.two_slot.clone()
    chain.two_slot.copy_(original)
    replayed = torch.zeros_like(eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        chain.two_slot_step(q, k, v, a, b, replayed)
    chain.two_slot.copy_(original)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(replayed, eager) and torch.equal(chain.two_slot, eager_pool)


@cuda_only
@pytest.mark.parametrize("mode", [align.MODE_PRECOPY, align.MODE_POSTPROCESS])
@pytest.mark.parametrize("graph", [False, True])
def test_align_replay_matches_row_replays(mode, graph):
    """The block-boundary copies of every layer in one launch equal per-row
    replays (gdp_frv_replay) of the rows the host reference picks: in place
    on the record block or the snapshot, with a null record block, through an
    idx_mapping with unused rows."""
    device = torch.device(current_platform.device_type)
    layers, groups, blocks, heads, rows, cols, block_size = 3, 2, 48, 4, 40, 10, 16
    rnd = random.Random(int(mode) * 2 + int(graph))
    torch.manual_seed(332)
    page = heads * DV * DK + 64  # padded pages, as the KV cache's

    def pools():
        out = []
        for _ in range(layers):
            raw = torch.randn(blocks, page, device=device)
            out.append(raw.as_strided((blocks, heads, DV, DK), (page, DV * DK, DK, 1)))
        return out

    def clone(states):
        out = pools()
        for dst, src in zip(out, states):
            dst.copy_(src)
        return out

    tables = []
    for _ in range(groups):
        ids = list(range(1, blocks))
        rnd.shuffle(ids)
        tables.append(
            torch.tensor(
                [
                    [ids[(r * (cols + 2) + c) % len(ids)] for c in range(cols + 2)]
                    for r in range(rows)
                ],
                dtype=torch.int32,
                device=device,
            )
        )
    for table in tables:
        table[7, 4] = 0  # a null record block: a plain copy
    layer_groups = [i % groups for i in range(layers)]
    order = list(range(rows))
    rnd.shuffle(order)
    idx = order[: rows - 4] + [-1] * 4
    rnd.shuffle(idx)
    if mode == align.MODE_PRECOPY:
        src, run, nbias = [], [], []
        for _ in range(rows):
            col = rnd.randrange(0, cols - 3)
            kind = rnd.random()
            if kind < 0.4:  # into the record block
                src.append(col), run.append(col + 1), nbias.append(rnd.randint(0, 5))  # type: ignore[func-returns-value]
            elif kind < 0.6:
                src.append(col), run.append(col + 2), nbias.append(rnd.randint(0, 5))  # type: ignore[func-returns-value]
            elif kind < 0.7:  # a fresh request
                src.append(-1), run.append(col), nbias.append(3)  # type: ignore[func-returns-value]
            else:  # no block change
                src.append(col), run.append(col), nbias.append(rnd.randint(0, 5))  # type: ignore[func-returns-value]
        src[7], run[7], nbias[7] = 3, 5, 4
        picked = align.decisions(mode, rows, idx, src, run, nbias, None, None, 16)
        args = [src, run, nbias]
    else:
        acc, run, computed = [], [], []
        for _ in range(rows):
            col = rnd.randrange(2, cols - 3)
            kind = rnd.random()
            if kind < 0.3:  # the window crossed a block end
                n = rnd.randint(2, T)
                acc.append(n), run.append(col)  # type: ignore[func-returns-value]
                computed.append(col * block_size + rnd.randint(0, n - 2))
            elif kind < 0.45:  # all accepted, ending on the block end
                acc.append(T), run.append(col - 1), computed.append(col * block_size)  # type: ignore[func-returns-value]
            else:
                acc.append(rnd.randint(1, T)), run.append(col)  # type: ignore[func-returns-value]
                computed.append(col * block_size + rnd.randint(T, block_size - 1))
        picked = align.decisions(
            mode, rows, idx, None, run, None, acc, computed, block_size
        )
        args = [acc, run, computed]
    assert any(n > 0 for *_, n in picked)
    base = pools()
    expected = clone(base)
    one = lambda x: torch.tensor([x], dtype=torch.int32, device=device)  # noqa: E731
    for req, sc, dc, n in picked:
        for layer in range(layers):
            table = tables[layer_groups[layer]]
            rec = int(table[req, sc + 1]) if n > 0 else -1
            gdp_frv.gdp_frv_replay(
                expected[layer],
                one(int(table[req, sc])),
                one(rec if rec > 0 else -1),
                one(min(n, T - 1)),
                one(int(table[req, dc])),
                T,
            )
    actual = clone(base)
    replay = align.FrvAlignReplay.from_block_tables(
        actual, layer_groups, tables, block_size, T
    )
    tensors = [torch.tensor(x, dtype=torch.int32, device=device) for x in args]
    idx_mapping = torch.tensor(idx, dtype=torch.int64, device=device)

    def call():
        if mode == align.MODE_PRECOPY:
            replay.precopy(rows, tensors[1], tensors[0], tensors[2], idx_mapping)
        else:
            replay.postprocess(rows, tensors[0], tensors[1], tensors[2], idx_mapping)

    if graph:
        cuda_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cuda_graph):
            call()
        for dst, src in zip(actual, base):
            dst.copy_(src)
        cuda_graph.replay()
    else:
        call()
    torch.accelerator.synchronize()
    for got, want in zip(actual, expected):
        assert torch.equal(got.view(torch.int32), want.view(torch.int32))
