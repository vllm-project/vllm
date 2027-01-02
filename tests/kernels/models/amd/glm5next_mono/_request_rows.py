# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A request of an MTP verify step (`ROWS` rows) gives the same bytes alone in the
launch of one request and at every request position of a wider launch, whatever
the other requests are: its outputs and everything it writes. One check a launch
kind, each ending with its control (a replaced row must differ)."""

import functools
import itertools

import torch

from . import _dsa
from ._ffn import (
    POLL_TIMEOUT_US,
    _ffn_input,
    _Layer,
    _on_gfx942,
    _routed,
    add_ffn_half,
)
from ._kda import _Kda
from .reference import Numerics

ROWS = 6
OUTPUTS = ("x", "residual", "post", "comb")
# gfx942's verify steps, which are whole requests: the second request's rows end
# on both sides of 2048 tokens, the later ones at 512 pools and a tail
VERIFY_LENS = (4100, 2050, 1500, 7000, 2049, 64, 3333)
# the pool select's paths, by the pools in the bin of the 512th score
SELECT_PATHS = ("two passes", "three passes", "full radix")
# histories of more pools than the select keeps as candidates, three of them of
# more than a scoring round takes; the model length their launch is built for
SELECT_LENS = (300000, 280001, 266002, 240003)
SELECT_MAX_LEN = 300032
# two served requests of long contexts: every row selects its pools among more of
# them than the select keeps as candidates, in one scoring round, from random
# scores; the launch is `SELECT_MAX_LEN`'s, a model length far above the histories
LONG_LENS = (70000, 46001, 52002, 61003)
# the kinds of request a step can hold together: one of two scoring rounds, one of
# a single round, and two whose rows attend to every token and select nothing; the
# launch is `SELECT_MAX_LEN`'s
ORDER_LENS = (300000, 131072, 1500, 64)
# histories whose second scoring round covers the tiles that a one-request launch's
# select workgroups exchange and ends before the ones they take; the model length
# of two rounds
SECOND_LENS = (393_216, 491_520, 442_368, 409_600)
SECOND_MAX_LEN = 524288


def _rows(device, g, n: int, tp: int = 1, rank: int = 0) -> list[torch.Tensor]:
    """Random layer inputs of `n` rows: the attention input (of `tp` partials every
    rank draws, this rank's), the residual streams, post and comb."""
    from vllm.models.glm5next.amd.specialized_decode.mono.config import HC_MULT, HIDDEN

    parts = torch.randn(tp, n, HIDDEN, generator=g, device=device).bfloat16()
    res = torch.randn(n, HC_MULT, HIDDEN, generator=g, device=device).bfloat16()
    post = torch.rand(n, HC_MULT, 1, generator=g, device=device) * 2
    comb = torch.softmax(
        torch.randn(n, HC_MULT, HC_MULT, generator=g, device=device), -1
    )
    return [parts[rank].contiguous(), res, post, comb]


def _place(other: list[torch.Tensor], q: int, mine: list[torch.Tensor]):
    """The rows `other` with `mine` as the request at position `q`."""
    step = [t.clone() for t in other]
    for t, m in zip(step, mine):
        t[q * ROWS : (q + 1) * ROWS] = m
    return step


def _runtime(n: int, rank: int, tp: int, **kind):
    from vllm.distributed import get_tp_group
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import FlashFfnRuntime

    group = get_tp_group().cpu_group
    return FlashFfnRuntime(
        n, rank, tp, group, 2048 // tp, 1, POLL_TIMEOUT_US, False, tpr=ROWS, **kind
    )


def _barrier() -> None:
    import torch.distributed as dist

    from vllm.distributed import get_tp_group

    dist.barrier(get_tp_group().cpu_group)


def _launch(rt, call, first: bool) -> list[torch.Tensor]:
    """One launch, a new step unless it is the runtime's first: its outputs."""
    _barrier()
    if not first:
        rt.advance_step()
    outs = [t.clone() for t in call()]
    torch.accelerator.synchronize()
    assert not rt.words.any(), f"expired waits {rt.words.tolist()}"
    return outs


def _close(rt) -> None:
    _barrier()
    rt.close()


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Equal in bytes: -0.0 is not 0.0, a NaN is its own bits."""
    as_bytes = [t.contiguous().view(torch.uint8) for t in (a, b)]
    return a.shape == b.shape and torch.equal(*as_bytes)


def _differ(names, got, want, where: str) -> list[str]:
    """The entries of `names` whose bytes differ, each with `where`."""
    return [f"{n} {where}" for n, a, b in zip(names, got, want) if not _same(a, b)]


def _requests(outs: list[torch.Tensor], places: list[int]) -> list[list]:
    """Per request position of `places`, its rows of each of `outs`."""
    return [[t[q * ROWS : (q + 1) * ROWS] for t in outs] for q in places]


def _positions(what: str, names, rt, run, alone, mine, other) -> None:
    """`run(ins, places, first)` launches `rt`'s step and gives what `names` lists
    of the requests at `places`: the request `mine` among the rows `other` at
    every position, then every request of the step a copy of it, against `alone`;
    then the control, its second row replaced."""
    R, bad = rt.width // ROWS, []
    for q in range(R):
        (got,) = run(_place(other, q, mine), [q], q == 0)
        bad += _differ(names, got, alone, f"at position {q}")
    copies = [t.repeat(R, *[1] * (t.dim() - 1)) for t in mine]
    for q, got in enumerate(run(copies, list(range(R)), False)):
        bad += _differ(names, got, alone, f"of copy {q}")
    changed = [t.clone() for t in mine]
    for t, o in zip(changed, other):
        t[1] = o[0]
    (got,) = run(_place(other, 0, changed), [0], False)
    _close(rt)
    assert not bad, (
        f"{what}: the request in {rt.width} rows differs from the request alone: {bad}"
    )
    assert not _same(got[0][1], alone[0][1]), "control: a replaced row matches"
    assert all(_same(a[0], b[0]) for a, b in zip(got[:4], alone)), (
        "control: a replaced row changed the row before it"
    )


def _check_ffn(rank: int, tp: int, device, width: int) -> None:
    """The FFN half: the request among other rows at every position, then every
    request of the step a copy of it (all rows on the same experts)."""
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import FlashFfnOp

    lay = _Layer(rank, tp, device)
    weights = lay.weights()
    mine = _rows(device, lay.g, ROWS, tp, rank)
    other = _rows(device, lay.g, width, tp, rank)

    def run(rt, op, ins, places, first):
        return _requests(_launch(rt, lambda: op.launch(*ins), first), places)

    rt = _runtime(ROWS, rank, tp)
    (alone,) = run(rt, FlashFfnOp(rt, weights, 0), mine, [0], True)
    _close(rt)
    rt = _runtime(width, rank, tp)
    run = functools.partial(run, rt, FlashFfnOp(rt, weights, 0))
    _positions("FFN half", OUTPUTS, rt, run, alone, mine, other)


# 18-row steps whose rows are copies of rows 0 ("a") and 1 ("b") of a 6-row launch:
# ten rows on the same experts, eleven with other rows between them, all eighteen
SHARED = ("a" * 10 + "b" * 8, "abaabaabaabaababab", "a" * 18)


def _check_shared(rank: int, tp: int, device, kda: bool) -> None:
    """The FFN half of steps whose rows are copies of two rows (`SHARED`): every
    copy gives its row's bytes of the 6-row launch, however many rows of the step
    pick its experts. The wide MoE reads an expert once for ten of the rows that
    pick it and once more for every ten after them; the kernel's own routing says
    how many rows share an expert. `kda`: in the KDA launch, its o_proj zero, so
    that the copies reach the FFN half as copies."""
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
        FlashFfnOp,
        FlashKdaState,
    )

    lay, n = _Layer(rank, tp, device), len(SHARED[0])
    weights, kind, attn = lay.weights(), {}, ()
    if kda:
        k = _Kda(rank, tp, device, ROWS, n + 1)
        k.w_o.zero_()
        kind, attn = {"kda": True, "conv_dim_first": True}, (k.weights(),)
    # the KDA launch takes the layer input, the FFN-only one this rank's partial
    six = _rows(device, lay.g, ROWS) if kda else _rows(device, lay.g, ROWS, tp, rank)

    def launch(rt, op, ins, first):
        more = ()
        if kda:
            # row r takes state slot r + 1; every request accepts its tokens
            rows = rt.width
            idx = torch.arange(1, rows + 1, dtype=torch.int32, device=device)
            acc = torch.full((rows // ROWS,), ROWS, dtype=torch.int32, device=device)
            state = FlashKdaState(k.conv0.clone(), k.rec0.clone())
            more = (state, torch.cat([idx, acc]))
        return _launch(rt, lambda: op.launch(*ins, *more), first)

    rt = _runtime(ROWS, rank, tp, **kind)
    alone = launch(rt, FlashFfnOp(rt, weights, 0, *attn), six, True)
    _close(rt)
    rt = _runtime(n, rank, tp, **kind)
    op, bad = FlashFfnOp(rt, weights, 0, *attn), []
    for i, places in enumerate(SHARED):
        at = [ord(c) - ord("a") for c in places]
        outs = launch(rt, op, [t[at].contiguous() for t in six], i == 0)
        picked = torch.bincount(_routed(rt, n).flatten().long())
        shared = set(picked[picked > 0].tolist())
        rows_a = places.count("a")
        assert rows_a in shared and shared <= {rows_a, n - rows_a, n}, (
            f"{places}: experts are picked by {sorted(shared)} rows"
        )
        bad += [
            f"{name} of row {r} of {places}"
            for name, got, want in zip(OUTPUTS, outs, alone)
            for r in range(n)
            if not _same(got[r], want[at[r]])
        ]
    _close(rt)
    assert not bad, f"a copy differs from its row in the 6-row launch: {bad}"
    assert not _same(alone[0][0], alone[0][1]), "control: the two rows give one output"


def _check_apart(rank: int, tp: int, device, kind: str, width: int, bounds) -> None:
    """The FFN half of a step of `width` rows (18 or 24) whose rows pick experts
    of their own (`_Layer.route_apart`), in the FFN-only, the KDA or the
    sparse-attention launch (`kind`). By the kernel's own routing the wide MoE's
    up/gate stage then has more tasks than its workgroups take in one pass over
    the rows' two K halves. The step is within `bounds` of fp64 and gives each
    request the bytes of its 6-row launch, which stages its rows once."""
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
        FlashFfnOp,
        FlashKdaState,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.layout import (
        BLOCKS,
        UG_TILE,
        WAVES,
    )

    lay, n, kw, attn = _Layer(rank, tp, device), width, {}, {}
    if kind == "kda":
        kda = _Kda(rank, tp, device, ROWS, n + 1)
        kw, attn = {"kda": True, "conv_dim_first": True}, {"kda": kda.weights()}
    if kind == "dsa":
        fp8 = _dsa.FORMATS["bf16"]
        cache = _dsa._Caches(n, device, seed=10, tpr=ROWS, lens=VERIFY_LENS, pad=False)
        kw = {"dsa": True, "max_pools": _dsa.MAX_LEN // 4, "dsa_fp8": fp8}
        attn = {"dsa": _dsa._Dsa(rank, tp, device, fp8).weights()}
    # the FFN-only launch takes this rank's partial, the others the layer input
    ins = _rows(device, lay.g, n, *((tp, rank) if kind == "ffn" else ()))
    ids = list(range(n // ROWS))

    def launch(rt, op, order, first):
        """One launch of the requests `order` (ids by position): its outputs."""
        at = torch.cat([torch.arange(i * ROWS, (i + 1) * ROWS) for i in order])
        step, more = [t[at.to(device)].contiguous() for t in ins], {}
        if kind == "kda":
            # slot 0 is vLLM's null block: request i's rows take the state slots
            # 6 i + 1 .. 6 i + 6, and every request accepts its tokens
            idx = torch.cat([at + 1, torch.full((len(order),), ROWS)])
            state = FlashKdaState(kda.conv0.clone(), kda.rec0.clone())
            more = {"state": state, "state_idx": idx.int().to(device)}
        if kind == "dsa":
            _, rows, bt, ibt = _dsa_step(cache, ins, order)
            more = {"rows": rows, "block_table": bt, "idx_block_table": ibt}
            more["caches"] = cache.clone().caches()
        return _launch(rt, lambda: op.launch(*step, **more), first)

    # the step's own FFN inputs set the router: they do not depend on it
    rt = _runtime(n, rank, tp, **kw)
    launch(rt, FlashFfnOp(rt, lay.weights(), 0, **attn), ids, True)
    lay.route_apart(_ffn_input(rt, n))
    weights = lay.weights()
    outs = launch(rt, FlashFfnOp(rt, weights, 0, **attn), ids, False)
    # a record is an expert with up to ten of the rows that pick it. The up/gate
    # stage's tasks are the tiles of the records and of the shared expert's units
    # of 16 rows; a workgroup takes its equal share of them, two a wave in a pass
    picked = torch.bincount(_routed(rt, n).flatten().long())
    records = int(((picked + 9) // 10).sum())
    tasks = (-(-n // 16) + records) * (2048 // tp // UG_TILE) // BLOCKS
    title = f"FFN half of the {kind} launch, {n} rows: {records} records, "
    num = Numerics(title + f"{tasks} tasks or more a workgroup", bounds, rank)
    add_ffn_half(num, n, lay, *outs[1:], outs[0], rt, n)
    _close(rt)
    assert tasks > 2 * WAVES, f"{records} records: a workgroup takes one pass"

    rt = _runtime(ROWS, rank, tp, **kw)
    op = FlashFfnOp(rt, weights, 0, **attn)
    alone = [launch(rt, op, [i], i == 0) for i in ids]
    _close(rt)
    bad = [
        name
        for i, got in enumerate(_requests(outs, ids))
        for name in _differ(OUTPUTS, got, alone[i], f"of request {i}")
    ]
    assert not bad, (
        f"{num.title}: its requests differ from the requests alone: {bad}; against "
        f"fp64: {num.failures()}"
    )
    num.check()
    assert not _same(alone[0][0], alone[1][0]), "control: two requests give one output"


def _check_kda(rank: int, tp: int, device, width: int) -> None:
    """The whole KDA layer: outputs and the request's six state slots (conv and
    recurrent), the request among others at every position and as every request."""
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
        FlashFfnOp,
        FlashKdaState,
    )

    lay, kda = _Layer(rank, tp, device), _Kda(rank, tp, device, ROWS)
    weights, R, g = lay.weights(), width // ROWS, lay.g
    mine, other = _rows(device, g, ROWS), _rows(device, g, width)
    cshape, rshape = kda.conv0.shape[1:], kda.rec0.shape[1:]
    # slot 0 is vLLM's null block, row r of a step takes slot r + 1; the request
    # brings its own six slots and accepted count (acc[0])
    conv0 = torch.randn(width + 1, *cshape, generator=g, device=device).bfloat16()
    rec0 = torch.randn(width + 1, *rshape, generator=g, device=device) * 0.05
    conv = torch.randn(ROWS, *cshape, generator=g, device=device).bfloat16()
    rec = torch.randn(ROWS, *rshape, generator=g, device=device) * 0.05
    acc = torch.randint(
        1, ROWS + 1, (1 + R,), generator=g, device=device, dtype=torch.int32
    )
    names = (*OUTPUTS, "conv state", "recurrent state")

    def run(rt, op, ins, places, first):
        n = rt.width
        state = FlashKdaState(conv0[: n + 1].clone(), rec0[: n + 1].clone())
        accs = acc[1 : 1 + n // ROWS].clone()
        for q in places:
            state.conv_state[q * ROWS + 1 : (q + 1) * ROWS + 1] = conv
            state.rec_state[q * ROWS + 1 : (q + 1) * ROWS + 1] = rec
            accs[q] = acc[0]
        idx = torch.arange(1, n + 1, dtype=torch.int32, device=device)
        kidx = torch.cat([idx, accs])
        outs = _launch(rt, lambda: op.launch(*ins, state, kidx), first)
        outs += [state.conv_state[1:].clone(), state.rec_state[1:].clone()]
        return _requests(outs, places)

    def launcher(n):
        rt = _runtime(n, rank, tp, kda=True, conv_dim_first=True)
        return rt, FlashFfnOp(rt, weights, 0, kda.weights())

    rt, op = launcher(ROWS)
    (alone,) = run(rt, op, mine, [0], True)
    _close(rt)
    rt, op = launcher(width)
    run = functools.partial(run, rt, op)
    _positions("KDA layer", names, rt, run, alone, mine, other)


def _dsa_step(cache, ins: list[torch.Tensor], order: list[int]):
    """The inputs, row table and block tables (MLA cache; index cache, a row a
    token as vLLM's indexer flattens a verify step) of a step holding the requests
    `order` (ids of `cache`, by position); `ins` is in request-id order."""
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import (
        ROW_BT,
        ROW_IBT,
    )

    device = cache.rows.device
    at = torch.cat([torch.arange(i * ROWS, (i + 1) * ROWS) for i in order]).to(device)
    rows = cache.rows[at].clone()
    ibt = cache.ibt[rows[:, ROW_IBT].long()].contiguous()
    row = torch.arange(len(at), dtype=torch.int32, device=device)
    rows[:, ROW_BT], rows[:, ROW_IBT] = row // ROWS, row
    bt = cache.bt[torch.tensor(order, device=device)].contiguous()
    return [t[at].contiguous() for t in ins], rows, bt, ibt


def _select_path(scores: torch.Tensor) -> str:
    """The path of the launch's pool select for a row with these pool scores (the
    launch's own): by the pools that share the top 12, then 24, bits of the 512th
    largest key."""
    from vllm.models.glm5next.amd.specialized_decode.mono.config import TOPK_POOLS
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.verify_layout import (
        SELECT_CAP,
    )

    bits = scores.contiguous().view(torch.int32).long()
    # the select's radix key: unsigned, in the scores' order
    key = torch.where(bits >= 0, bits + 2**31, ~bits)
    edge = key.topk(TOPK_POOLS).values[-1]
    for shift, path in zip((20, 8), SELECT_PATHS):
        if int((key >> shift == edge >> shift).sum()) <= SELECT_CAP:
            return path
    return SELECT_PATHS[2]


def _cluster(cache, q: int, spread: float) -> None:
    """Request `q`'s pools of the index cache all get its first pool's key, and
    scales `spread` apart from end to end in a shuffled order: a row's scores are
    one value times the scales, so they share a 12-bit bin (`spread` 0: tie)."""
    from vllm.models.glm5next.amd.specialized_decode.mono.config import INDEX_DIM

    ipb, blocks = cache.ipb, cache.ib[q].long()
    flat = cache.idx.view(len(cache.idx), -1)
    at = _dsa._icache_perm(ipb, flat.device)
    flat[blocks[:, None], at] = flat[blocks[0], at[:INDEX_DIM]].repeat(ipb)
    n = len(blocks) * ipb
    order = torch.randperm(n, generator=torch.Generator().manual_seed(q))
    scales = (2.0**-7 * (1 + spread * order / n)).float().view(-1, ipb)
    flat[blocks, ipb * INDEX_DIM :] = scales.to(flat.device).view(torch.uint8)


def _check_dsa(
    rank: int,
    tp: int,
    device,
    width: int,
    select: bool = False,
    long_lens: bool = False,
    orders: bool = False,
    second: bool = False,
) -> None:
    """The whole sparse-attention layer, every request of the step: alone, then
    at every position with the others rotating around it, from the same caches.
    Its cache writes, the pool scores of a row past the indexer's 2048 tokens and
    who it selects, and its outputs; no launch writes a block of a request that
    is not in its step.
    `select`: histories of more pools than one scoring round, and an index cache
    that takes the pool select past its candidates, to its second histogram and
    its full radix, where random scores do not; it must reach both.
    `long_lens`: histories of tens of thousands of tokens with random scores, as
    two served requests of long contexts have: every row selects, in one round.
    `orders`: the step's requests are every ordered choice among four
    (`ORDER_LENS`) instead of a rotation: a request that selects nothing beside
    one that does, two that select nothing, two scoring rounds beside one.
    `second`: histories whose second scoring round reaches the tiles that the
    select workgroups of a one-request launch exchange (`SECOND_LENS`): alone,
    other workgroups score those tiles than in the step."""
    from vllm.models.glm5next.amd.specialized_decode.mono.config import (
        KPOOL,
        TOPK_TOKENS,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import (
        POOLS_PER_TASK,
        stage_tasks,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import FlashFfnOp
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.verify_layout import (
        SELECT_CAP,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.layout import BLOCKS

    fp8, R = _dsa.FORMATS["bf16" if _on_gfx942() else "mixed"], width // ROWS
    # the requests a step's are taken from: its own, or the four of `orders`
    N = len(ORDER_LENS) if orders else R
    lay, dsa = _Layer(rank, tp, device), _dsa._Dsa(rank, tp, device, fp8)
    weights = lay.weights()
    ins = _rows(device, lay.g, N * ROWS)
    lens, max_len = VERIFY_LENS, _dsa.MAX_LEN
    if select:
        lens, max_len = SELECT_LENS, SELECT_MAX_LEN
    if long_lens:
        lens, max_len = LONG_LENS, SELECT_MAX_LEN
    if orders:
        lens, max_len = ORDER_LENS, SELECT_MAX_LEN
    if second:
        lens, max_len = SECOND_LENS, SECOND_MAX_LEN
    # one request more than the steps take: no launch may write its blocks
    kw = dict(tpr=ROWS, max_len=max_len, lens=lens, pad=False)
    cache = _dsa._Caches((N + 1) * ROWS, device, seed=10 + width, **kw)
    assert all(n > ROWS for n in cache.lens[:N]), cache.lens
    if long_lens:
        # the complete pools of a request's first row and of its last: more than
        # the select keeps as candidates, and within one scoring round
        pools = [t // KPOOL for n in cache.lens for t in (n - ROWS + 1, n)]
        assert min(pools) > SELECT_CAP, cache.lens
        assert max(pools) <= POOLS_PER_TASK * BLOCKS, cache.lens
    if second:
        # the tiles a one-request launch's select workgroups give away (`lo` on)
        # and take (`hi` on): the second round fills the first, not the others
        plan = stage_tasks(ROWS, 2048 // tp, tp, dsa=True, tpr=ROWS, wide=True)
        at, starts = 0, {}
        for name, count in plan:
            starts[name], at = at % BLOCKS, at + count
        lo, hi = (starts["iselect"] - starts["uk"]) % BLOCKS, BLOCKS - 2 * ROWS
        pools = [t // KPOOL for n in cache.lens[:N] for t in (n - ROWS + 1, n)]
        assert min(pools) >= (BLOCKS + lo + ROWS) * POOLS_PER_TASK, (lo, cache.lens)
        assert max(pools) <= (BLOCKS + hi) * POOLS_PER_TASK, (hi, cache.lens)
    if select:
        assert max(cache.lens) // KPOOL > POOLS_PER_TASK * BLOCKS, cache.lens
        # by turns: scores in one bin, tied scores, the random cache
        for q in range(0, R, 3):
            _cluster(cache, q, 2**-8)
        for q in range(1, R, 3):
            _cluster(cache, q, 0.0)
    steps = [[(p - q) % R for p in range(R)] for q in range(R)]
    if orders:
        steps = [list(order) for order in itertools.permutations(range(N), R)]
        # a request's kind: 0 selects nothing, else the scoring rounds of its
        # pools; the steps hold every pair of kinds the four requests have
        kind = [
            0 if n <= TOPK_TOKENS else 1 + (n // KPOOL > POOLS_PER_TASK * BLOCKS)
            for n in cache.lens[:N]
        ]
        met = {
            tuple(sorted((kind[a], kind[b])))
            for order in steps
            for a, b in itertools.combinations(order, 2)
        }
        assert {(0, 0), (0, 1), (0, 2), (1, 2)} <= met, (cache.lens, sorted(met))
    # the index cache's blocks may have ids of their own (`_Caches.ib`)
    iblocks = getattr(cache, "ib", cache.bt)
    names = ("MLA cache", "index cache", "kpool tail", "pool scores", "selection")
    names += ("residual", "post", "comb", "x")
    bad = []

    def launcher(n):
        rt = _runtime(n, rank, tp, dsa=True, max_pools=max_len // 4, dsa_fp8=fp8)
        return rt, FlashFfnOp(rt, weights, 0, dsa=dsa.weights())

    def kept(now, was, mine) -> bool:
        """Whether the blocks of no request of the step are as they were (block 0
        is vLLM's null block)."""
        rest = torch.ones(len(now), dtype=torch.bool, device=device)
        rest[0] = False
        rest[mine.long().flatten()] = False
        return _same(now[rest], was[rest])

    def run(rt, op, order, first, replace=False):
        """One launch of the requests `order` (ids by position) on fresh caches:
        request id -> (what `names` lists of it, its select's paths)."""
        step, rows, bt, ibt = _dsa_step(cache, ins, order)
        if replace:
            for t in step:
                t[1] = t[ROWS]
        c, S = cache.clone(), rt.width
        tables = dict(rows=rows, block_table=bt, idx_block_table=ibt)
        call = functools.partial(op.launch, *step, caches=c.caches(), **tables)
        y, r2, p2, c2 = _launch(rt, call, first)
        sel = rt.scratch[rt.sc["tok_sel"] :].view(torch.int32)[: S * TOPK_TOKENS]
        sel = sel.view(S, TOPK_TOKENS)
        scores = rt.scratch[rt.sc["iscores"] :].view(torch.float32)
        scores = scores[: 2 * S * rt.max_pools : 2].reshape(S, rt.max_pools)
        ids = torch.tensor(order, device=device)
        if not (
            kept(c.kv, cache.kv, cache.bt[ids])
            and kept(c.idx, cache.idx, iblocks[ids])
            and kept(c.tail, cache.tail, ids + 1)
        ):
            bad.append(f"the launch of the requests {order} writes other blocks")
        got = {}
        for p, i in enumerate(order):
            lo = p * ROWS
            mine = slice(lo, lo + ROWS)
            # a row of at most 2048 tokens attends to every one: no selection
            long = [r for r in range(lo, lo + ROWS) if rows[r, 0] >= TOPK_TOKENS]
            # a long row's scores: one a complete pool of its history
            pools = [scores[r, : (int(rows[r, 0]) + 1) // KPOOL] for r in long]
            scored = scores.new_zeros(len(long), rt.max_pools)
            for k, row in enumerate(pools):
                scored[k, : len(row)] = row
            out = [c.kv[cache.bt[i].long()], c.idx[iblocks[i].long()], c.tail[i + 1]]
            out += [scored, sel[long].sort(-1).values]
            out += [t[mine] for t in (r2, p2, c2, y)]
            got[i] = (out, {_select_path(s) for s in pools})
        return got

    rt, op = launcher(ROWS)
    alone = {i: run(rt, op, [i], i == 0)[i] for i in range(N)}
    _close(rt)
    paths = sorted(set().union(*(a[1] for a in alone.values())))

    rt, op = launcher(width)
    wide: set[str] = set()
    for k, order in enumerate(steps):
        got = run(rt, op, order, k == 0)
        for i in sorted(order):
            wide |= got[i][1]
            where = f"of request {i} at position {order.index(i)}"
            if orders:
                where += f" of the step {order}"
            bad += _differ(names, got[i][0], alone[i][0], where)
    print(
        f"sparse layer, {width} rows: pool select alone {paths}, in the step "
        f"{sorted(wide)}"
    )
    x, x_alone = run(rt, op, list(range(R)), False, True)[0][0][-1], alone[0][0][-1]
    _close(rt)
    assert not bad, (
        f"sparse-attention layer, {width} rows against the requests alone: {bad}"
    )
    assert not select or set(SELECT_PATHS[1:]) <= set(paths) & wide, (
        f"the pool select took {paths} alone and {sorted(wide)} in the step only"
    )
    assert not _same(x[1], x_alone[1]), "control: a replaced row matches"
    assert _same(x[0], x_alone[0]), "control: a replaced row changed the row before"


# the kernel layers of a decode step in the service's order: a sparse-attention
# layer and three KDA layers, ten times, then a sparse-attention layer
CHAIN = "d" + "kkkd" * 10
# verify steps of three requests in turn, each the requests by position: every
# succession of the three widths, every request at every position of a step
SUCCESSION = [
    tuple(map(int, s))
    for s in ["0", "1", "01", "20", "120", "012", "2", "201", "10", "2"]
]
# the pools a served sparse runtime scores at most: a model length of 1M tokens
SERVED_POOLS = 262144


def _check_succession(rank: int, tp: int, device) -> None:
    """Whole verify steps of one, two and three requests in turn (`SUCCESSION`), as
    a service issues them while requests end and begin: the runtimes of the three
    widths built as `runtime/layers.py` builds them (a sparse layer's first, its
    rank flags for all of them) and alive together, on one set of sparse caches
    and KDA states. A request's step takes new inputs and moves on by its
    accepted tokens, so it reads what its step before wrote, whatever that
    step's width. Every launch of every step gives the request the bytes of the
    same step issued one request at a time, and both runs leave the same caches
    and states."""
    from vllm.distributed import get_tp_group
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.layout import (
        ROW_BT,
        ROW_IBT,
    )
    from vllm.models.glm5next.amd.specialized_decode.mono.ffn.op import (
        FlashFfnOp,
        FlashFfnRuntime,
        FlashKdaState,
    )

    fp8, group = _dsa.FORMATS["bf16"], get_tp_group().cpu_group
    lay, kda = _Layer(rank, tp, device), _Kda(rank, tp, device, ROWS)
    dsa, g = _dsa._Dsa(rank, tp, device, fp8), lay.g
    R = max(map(len, SUCCESSION))
    nk, nd, S = CHAIN.count("k"), CHAIN.count("d"), R * ROWS
    weights, built, first = lay.weights(), {}, None
    for w in range(ROWS, S + ROWS, ROWS):
        served = (w, rank, tp, group, 2048 // tp)
        flags = {} if first is None else {"flag_addr": first.flag_addr}
        rd = FlashFfnRuntime(
            *served, nd, POLL_TIMEOUT_US, True, tpr=ROWS, dsa=True,
            max_pools=SERVED_POOLS, dsa_fp8=fp8, **flags,
        )  # fmt: skip
        first = rd if first is None else first
        rk = FlashFfnRuntime(
            *served, nk, POLL_TIMEOUT_US, True, tpr=ROWS, kda=True,
            conv_dim_first=False, flag_addr=first.flag_addr,
        )  # fmt: skip
        chain, k, d = [], 0, 0
        for kind in CHAIN:
            if kind == "k":
                chain.append(FlashFfnOp(rk, weights, k, kda.weights()))
                k += 1
            else:
                chain.append(FlashFfnOp(rd, weights, d, dsa=dsa.weights()))
                d += 1
        built[w] = (rd, rk, chain)
    # a KDA layer's slot 0 is vLLM's null block, request i's rows take the slots
    # 6 i + 1 .. 6 i + 6 at whatever position of a step it is
    cshape, rshape = tuple(kda.conv0.shape[1:])[::-1], kda.rec0.shape[1:]
    conv0 = torch.randn(nk, S + 1, *cshape, generator=g, device=device).bfloat16()
    rec0 = torch.randn(nk, S + 1, *rshape, generator=g, device=device) * 0.05

    def start() -> tuple:
        """Caches and states as both runs begin with them."""
        caches = [_dsa._Caches(S + ROWS, device, seed=22, tpr=ROWS) for _ in range(nd)]
        conv, rec = conv0.clone(), rec0.clone()
        states = [FlashKdaState(conv[j], rec[j]) for j in range(nk)]
        return caches, [c.caches() for c in caches], states, conv, rec

    alone, mixed = start(), start()
    done, plan = [0] * R, []
    for order in SUCCESSION:
        plan.append((order, tuple(done[i] for i in order)))
        for i in order:
            done[i] += 1
    # a request's inputs of each of its steps and the accepted count each step is
    # given (the step before's: it moves the request on by as many tokens)
    X = [[_rows(device, g, ROWS) for _ in range(done[i])] for i in range(R)]
    acc = torch.randint(1, ROWS + 1, (R, max(done)), generator=g, device=device)
    acc, lens = acc.tolist(), alone[0][0].lens[:R]

    def tables(i: int, k: int) -> tuple:
        """Request `i`'s rows of the row table and of the index block table at its
        step `k`, as a helper cache of that length has them."""
        at = list(lens)
        at[i] += sum(acc[i][1 : k + 1])
        c = _dsa._Caches(S + ROWS, device, seed=22, tpr=ROWS, lens=tuple(at))
        own = c.rows[i * ROWS : (i + 1) * ROWS]
        return own.clone(), c.ibt[own[:, ROW_IBT].long()]

    req = [[tables(i, k) for k in range(done[i])] for i in range(R)]

    def issue(run: tuple, order: tuple, ks: tuple) -> list:
        """A step of the requests `order`, each at its step of `ks`, on the caches
        and states `run`: per request, every launch's outputs."""
        _, caches, states, _, _ = run
        rd, rk, chain = built[ROWS * len(order)]
        at = list(zip(order, ks))
        ins = [torch.cat([X[i][k][c] for i, k in at]).contiguous() for c in range(4)]
        rows = torch.cat([req[i][k][0] for i, k in at])
        row = torch.arange(len(rows), dtype=torch.int32, device=device)
        rows[:, ROW_BT], rows[:, ROW_IBT] = row // ROWS, row
        more = dict(
            rows=rows,
            block_table=alone[0][0].bt[list(order)].contiguous(),
            idx_block_table=torch.cat([req[i][k][1] for i, k in at]).contiguous(),
        )
        slots = [torch.arange(i * ROWS + 1, (i + 1) * ROWS + 1) for i in order]
        accs = torch.tensor([acc[i][k] for i, k in at])
        kidx = torch.cat([*slots, accs]).int().to(device)
        _barrier()
        outs, k, d = [], 0, 0
        for op, kind in zip(chain, CHAIN):
            if kind == "k":
                ins = op.launch(*ins, state=states[k], state_idx=kidx)
                k += 1
            else:
                ins = op.launch(*ins, caches=caches[d], **more)
                d += 1
            outs.append([t.clone() for t in ins])
        rd.advance_step()
        rk.advance_step()
        torch.accelerator.synchronize()
        assert not (rd.words.any() or rk.words.any()), f"expired waits in {order}"
        return [
            [[t[p * ROWS : (p + 1) * ROWS] for t in out] for out in outs]
            for p in range(len(order))
        ]

    want = {
        (i, k): issue(alone, (i,), (k,))[0]
        for order, ks in plan
        for i, k in zip(order, ks)
    }
    bad = []
    for order, ks in plan:
        for i, k, got in zip(order, ks, issue(mixed, order, ks)):
            bad += [
                f"request {i} step {k} launch {n}"
                for n, (a, b) in enumerate(zip(got, want[i, k]))
                if not all(_same(x, y) for x, y in zip(a, b))
            ]
    left = [
        name
        for name in ("kv", "idx", "tail")
        for a, b in zip(mixed[0], alone[0])
        if not _same(getattr(a, name), getattr(b, name))
    ]
    left += [n for n, j in (("conv", 3), ("rec", 4)) if not _same(mixed[j], alone[j])]
    _barrier()
    for rd, rk, _ in reversed(list(built.values())):
        rk.close()
        rd.close()
    assert not _same(want[0, 0][0][0], want[0, 1][0][0]), "two steps give one output"
    assert not bad and not left, (
        f"steps in succession differ from the steps alone: {bad[:8]}; the caches "
        f"and states they left: {left}"
    )


CHECKS = {
    "ffn": _check_ffn,
    "kda": _check_kda,
    "dsa": _check_dsa,
    "dsa-select": functools.partial(_check_dsa, select=True),
    "dsa-long": functools.partial(_check_dsa, long_lens=True),
    "dsa-orders": functools.partial(_check_dsa, orders=True),
    "dsa-second": functools.partial(_check_dsa, second=True),
}
