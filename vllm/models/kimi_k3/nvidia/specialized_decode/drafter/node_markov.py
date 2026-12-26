# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark's Markov steps over the data-parallel ranks of one host (K31_DRF_NODE_MARKOV).

At DEP the draft lm_head runs on vocabulary shards (runtime/lmhead_tp4.py): member m
computes logits [m * V / P, (m + 1) * V / P) of every member's rows. The replicated
path returns those logits to each row's owner, which then runs the Markov steps over
the whole vocabulary. Here every member runs the steps on its own shard for all the
rows of the host:

  1. `_publish_rows_kernel`, `_gather_rows_kernel`: the members exchange each
     request's sampling inputs (anchor token, temperature, seed, positions, cache
     row) and list the requests to sample. Padding rows are left out: no one reads
     their drafts.
  2. per draft step, `_node_step_kernel`: the shard's final logits, stored straight
     into the owner's draft logits cache (peer mapped), and each request's best
     Gumbel key per program; then `_node_vote_kernel`: the best key of the shard to
     every member, and the best over the members as the step's token.

Exactness: the logits, the noise and the keys are `markov._markov_step_kernel`'s
expressions; the token is the first of the largest keys, as there.

Ordering: a mailbox word holds the sentinel -1 until its writer's store. Readers
re-arm the words they consumed, and every mailbox is used once per draft step, so a
word is written again only after the next target forward, which all members pass. An
owner's cache rows are complete once it has read every member's vote of the last
step: a vote follows the step's stores (kernel order, then a system-scope fence).
"""

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import spec_step_seed
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

from .markov import _DRAFT_NOISE_SALT, _TOKEN_BITS, _add_rn, _gumbel_key, _store_sys_b64

logger = init_logger(__name__)

KMAX = 7  # draft steps a mailbox row has room for
WORDS = 16  # int64 words of a mailbox row: 7 positions, then _PREV.._CROW
_PREV = tl.constexpr(8)
_TEMP = tl.constexpr(9)
_SEED_LO = tl.constexpr(10)
_SEED_HI = tl.constexpr(11)
_CROW = tl.constexpr(12)
RB = 32  # requests a step program multiplies at once
VT = 32  # vocabulary entries per tile


@triton.jit
def _fence_sys():
    tl.inline_asm_elementwise(
        "fence.acq_rel.sys; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _publish_rows_kernel(
    peers_ptr,  # [P] int64: every member's mailbox
    row_base,  # this member's first mailbox row
    input_ids_ptr,
    anchor_idx_ptr,
    idx_map_ptr,
    pos_ptr,
    temp_ptr,
    seeds_ptr,
    row_map_ptr,
    K: tl.constexpr,
    P: tl.constexpr,
):
    # Program r: request r's row. A word is never -1 (the sentinel): the seed goes as
    # two unsigned halves, and a padding row has cache row -2.
    r = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, 16)
    req = tl.load(idx_map_ptr + r * K).to(tl.int64)
    crow = draft_logits_row(req, row_map_ptr)
    crow = tl.where(crow >= 0, crow, -2)
    temp = tl.load(temp_ptr + req, mask=req >= 0, other=0.0).to(tl.float32)
    seed = tl.load(seeds_ptr + req, mask=req >= 0, other=0).to(tl.int64)
    prev = tl.load(input_ids_ptr + tl.load(anchor_idx_ptr + r)).to(tl.int64)
    w = tl.load(pos_ptr + r * K + i, mask=i < K, other=0).to(tl.int64)
    w = tl.where(i == _PREV, prev, w)
    w = tl.where(i == _TEMP, temp.to(tl.uint32, bitcast=True).to(tl.int64), w)
    w = tl.where(i == _SEED_LO, seed & 0xFFFFFFFF, w)
    w = tl.where(i == _SEED_HI, (seed >> 32) & 0xFFFFFFFF, w)
    w = tl.where(i == _CROW, crow, w)
    ok = (i >= 0).to(tl.int32)
    for p in tl.static_range(P):
        addr = tl.load(peers_ptr + p) + ((row_base + r) * 16 + i) * 8
        _store_sys_b64(addr, w, ok)


@triton.jit
def _gather_rows_kernel(
    box_ptr,  # [P * S, WORDS] int64
    delta_ptr,  # [P] int64: every member's cache address - this member's
    n_ptr,  # [1] int32: requests listed
    src_ptr,  # [cap] int32: node row of listed request q
    prev_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,  # [cap, KMAX]
    dst_ptr,  # [cap] int64: byte offset of the owner's cache row from this cache
    num_rows,
    S,
    row_bytes,
    ROWS: tl.constexpr,
):
    j = tl.arange(0, ROWS)
    i = tl.arange(0, 16)
    ok = (j < num_rows)[:, None]
    src = box_ptr + j[:, None] * 16 + i[None, :]
    w = tl.load(src, mask=ok, other=0, volatile=True)
    while tl.max(tl.max((w == -1).to(tl.int32), axis=1), axis=0) != 0:
        w = tl.load(src, mask=ok, other=0, volatile=True)
    tl.store(src, -1, mask=ok)
    # Word c of every row, by a masked sum over the row.
    crow = tl.sum(tl.where((i == _CROW)[None, :], w, 0), axis=1)
    live = (j < num_rows) & (crow >= 0)
    at = tl.cumsum(live.to(tl.int32), axis=0) - 1
    tl.store(n_ptr, tl.sum(live.to(tl.int32), axis=0))
    tl.store(src_ptr + at, j, mask=live)
    prev = tl.sum(tl.where((i == _PREV)[None, :], w, 0), axis=1)
    tl.store(prev_ptr + at, prev, mask=live)
    temp = tl.sum(tl.where((i == _TEMP)[None, :], w, 0), axis=1).to(tl.uint32)
    tl.store(temp_ptr + at, temp.to(tl.float32, bitcast=True), mask=live)
    lo = tl.sum(tl.where((i == _SEED_LO)[None, :], w, 0), axis=1)
    hi = tl.sum(tl.where((i == _SEED_HI)[None, :], w, 0), axis=1)
    tl.store(seed_ptr + at, lo | (hi << 32), mask=live)
    tl.store(
        pos_ptr + at[:, None] * 7 + i[None, :],
        w,
        mask=live[:, None] & (i < 7)[None, :],
    )
    delta = tl.load(delta_ptr + j // S, mask=live, other=0)
    tl.store(dst_ptr + at, delta + crow * row_bytes, mask=live)


@triton.jit
def _order_word(key, tok):
    # The integer maximum is the largest key and, among equal keys, the lowest token.
    # Always positive (never the sentinel).
    b = (key + 0.0).to(tl.int32, bitcast=True)
    b = tl.where(b < 0, b ^ 0x7FFFFFFF, b).to(tl.int64) + 0x80000000
    return (b << _TOKEN_BITS) | (((1 << _TOKEN_BITS) - 1) - tok).to(tl.int64)


@triton.jit
def _node_step_kernel(
    n_ptr,
    src_ptr,
    prev_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    dst_ptr,
    w1_ptr,  # markov_w1 [V1, RANK]
    w2_ptr,  # this member's markov_w2 rows [V / P, RANK]
    base_ptr,  # shard logits of (node row j, step) at (j * K + STEP) * NT * VT + v
    cache_ptr,  # this member's draft logits cache
    word_ptr,  # [cap, NP] int64: a program's best word per request
    voff,
    NT: tl.constexpr,  # tiles of the shard
    NP: tl.constexpr,
    STEP: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    RANK: tl.constexpr,
    VT: tl.constexpr,
    RB: tl.constexpr,
    SALT: tl.constexpr,
    STAGES: tl.constexpr,
):
    # Program pid serves request block pid % nb and an even share of its tiles.
    pid = tl.program_id(0)
    n = tl.load(n_ptr)
    nb = (n + RB - 1) // RB
    if nb == 0:
        return
    blk = pid % nb
    part = pid // nb
    parts = (NP - blk + nb - 1) // nb
    q = blk * RB + tl.arange(0, RB)
    ok = q < n
    k = tl.arange(0, RANK)
    prev = tl.load(prev_ptr + q, mask=ok, other=0)
    emb = tl.load(
        w1_ptr + prev[:, None] * RANK + k[None, :], mask=ok[:, None], other=0.0
    )
    src = tl.load(src_ptr + q, mask=ok, other=0).to(tl.int64)
    temp = tl.load(temp_ptr + q, mask=ok, other=0.0)
    seed = spec_step_seed(tl.load(seed_ptr + q, mask=ok, other=0), STEP)
    pos = tl.load(pos_ptr + q * 7 + STEP, mask=ok, other=1) - 1 + SALT
    dst = tl.load(dst_ptr + q, mask=ok, other=0) // 2
    base_row = base_ptr + (src * K + STEP) * NT * VT
    out_row = cache_ptr + dst + STEP * V + voff

    best_val = tl.full([RB, VT], float("-inf"), tl.float32)
    best_idx = tl.zeros([RB, VT], tl.int32)
    t0 = part * NT // parts
    t1 = (part + 1) * NT // parts
    for t in tl.range(t0, t1, num_stages=STAGES):
        v = t * VT + tl.arange(0, VT)
        w = tl.load(
            w2_ptr + v[:, None].to(tl.int64) * RANK + k[None, :],
            eviction_policy="evict_last",
        )
        acc = tl.dot(emb, tl.trans(w))
        base = tl.load(
            base_row[:, None] + v[None, :],
            mask=ok[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )
        dt = base.dtype
        logits = _add_rn(base.to(tl.float32), acc.to(dt).to(tl.float32)).to(dt)
        tl.store(out_row[:, None] + v[None, :], logits, mask=ok[:, None])
        x = _gumbel_key(
            logits.to(tl.float32),
            temp[:, None],
            seed[:, None],
            pos[:, None],
            (v + voff)[None, :],
            False,
        )
        take = x > best_val
        best_val = tl.where(take, x, best_val)
        best_idx = tl.where(take, v[None, :], best_idx)
    word = tl.max(_order_word(best_val, best_idx + voff), axis=1)
    tl.store(word_ptr + q * NP + part, word, mask=ok)


@triton.jit
def _node_vote_kernel(
    n_ptr,
    src_ptr,
    word_ptr,
    box_ptr,  # this member's vote mailbox of the step [cap, P] int64
    peers_ptr,  # [P] int64: every member's mailbox of the step
    prev_ptr,
    tokens_ptr,
    tokens_stride,
    member,
    S,
    NP: tl.constexpr,
    NP_POW2: tl.constexpr,
    STEP: tl.constexpr,
    P: tl.constexpr,
    RB: tl.constexpr,
):
    q = tl.program_id(0)
    n = tl.load(n_ptr)
    if q >= n:
        return
    nb = (n + RB - 1) // RB
    parts = (NP - q // RB + nb - 1) // nb
    j = tl.arange(0, NP_POW2)
    word = tl.max(tl.load(word_ptr + q * NP + j, mask=j < parts, other=0), axis=0)
    # The step's cache stores come before the vote at system scope.
    _fence_sys()
    lane = tl.arange(0, P)
    addr = tl.load(peers_ptr + lane) + (q * P + member) * 8
    _store_sys_b64(addr, tl.full([P], 0, tl.int64) + word, (lane >= 0).to(tl.int32))
    got = tl.load(box_ptr + q * P + lane, volatile=True)
    while tl.min(got, axis=0) == -1:
        got = tl.load(box_ptr + q * P + lane, volatile=True)
    _fence_sys()
    tl.store(box_ptr + q * P + lane, -1)
    low = (1 << _TOKEN_BITS) - 1
    tok = low - (tl.max(got, axis=0) & low)
    tl.store(prev_ptr + q, tok)
    row = tl.load(src_ptr + q)
    if row // S == member:
        tl.store(tokens_ptr + (row % S).to(tl.int64) * tokens_stride + STEP, tok)


class NodeMarkov:
    """The mailboxes and scratch of one host's Markov steps (collective: every member
    builds it in the same order). `cache`: the draft logits cache [N, K, V] BF16,
    moved here into memory its peers map (`self.values`)."""

    def __init__(self, group, device, members, member, cap, cache, w1, w2, programs=3):
        import torch.distributed._symmetric_memory as symm_mem

        from ..symm import peer_rendezvous

        slots, k, v = cache.shape
        assert k <= KMAX and v % (members * VT) == 0 and v < 1 << 18, cache.shape
        assert cache.dtype == w1.dtype == w2.dtype == torch.bfloat16
        self.p, self.member, self.cap, self.k, self.v = members, member, cap, k, v
        self.rank, self.vs = w1.shape[1], v // members
        rows = members * cap
        self.rows_pow2 = triton.next_power_of_2(rows)
        i64 = dict(dtype=torch.int64, device=device)

        def shared(shape, dtype):
            t = symm_mem.empty(shape, dtype=dtype, device=device)
            return t, [int(b) for b in peer_rendezvous(t, group).buffer_ptrs]

        self.values, ptrs = shared((slots, k, v), torch.bfloat16)
        self.values.copy_(cache)
        self.delta = torch.tensor([b - ptrs[member] for b in ptrs], **i64)
        self.box, ptrs = shared((rows, WORDS), torch.int64)
        self.box_peers = torch.tensor(ptrs, **i64)
        self.votes, ptrs = shared((k, rows, members), torch.int64)
        step = rows * members * 8
        self.vote_peers = torch.tensor(
            [[b + s * step for b in ptrs] for s in range(k)], **i64
        )
        self.box.fill_(-1)
        self.votes.fill_(-1)
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.programs = programs * sms
        self.n = torch.zeros(1, dtype=torch.int32, device=device)
        self.src = torch.zeros(rows, dtype=torch.int32, device=device)
        self.temp = torch.zeros(rows, dtype=torch.float32, device=device)
        self.prev, self.seed, self.dst = (torch.zeros(rows, **i64) for _ in range(3))
        self.pos = torch.zeros(rows, KMAX, **i64)
        self.words = torch.zeros(rows, self.programs, **i64)
        self.stream = torch.cuda.Stream(device)
        torch.accelerator.synchronize(device)
        torch.distributed.barrier(group=group)

    def exchange(self, spec, num_reqs):
        """List the host's requests: every member at the same `num_reqs`."""
        k = self.k
        _publish_rows_kernel[(num_reqs,)](
            self.box_peers,
            self.member * num_reqs,
            spec.input_buffers.input_ids,
            spec._anchor_idx,
            spec.sample_idx_mapping,
            spec.sample_pos,
            spec.temperature,
            spec.seeds,
            spec.draft_logits.row_mapping,
            K=k,
            P=self.p,
            num_warps=1,
        )
        _gather_rows_kernel[(1,)](
            self.box,
            self.delta,
            self.n,
            self.src,
            self.prev,
            self.temp,
            self.seed,
            self.pos,
            self.dst,
            self.p * num_reqs,
            num_reqs,
            k * self.v * 2,
            ROWS=self.rows_pow2,
            num_warps=8,
        )

    def run(self, spec, num_reqs, shard, w1, w2, *, rb=RB, vt=VT, warps=8, stages=2):
        """`shard` [P * num_reqs * K, V / P]: this member's logits of every member's
        rows. Writes `spec.draft_tokens[:num_reqs]` and the draft logits cache."""
        first = self.member * self.vs
        tokens = spec.draft_tokens
        for step in range(self.k):
            _node_step_kernel[(self.programs,)](
                self.n,
                self.src,
                self.prev,
                self.temp,
                self.seed,
                self.pos,
                self.dst,
                w1,
                w2[first : first + self.vs],
                shard,
                self.values,
                self.words,
                first,
                NT=self.vs // vt,
                NP=self.programs,
                STEP=step,
                K=self.k,
                V=self.v,
                RANK=self.rank,
                VT=vt,
                RB=rb,
                SALT=_DRAFT_NOISE_SALT,
                STAGES=stages,
                num_warps=warps,
            )
            _node_vote_kernel[(self.p * num_reqs,)](
                self.n,
                self.src,
                self.words,
                self.votes[step],
                self.vote_peers[step],
                self.prev,
                tokens,
                tokens.stride(0),
                self.member,
                num_reqs,
                NP=self.programs,
                NP_POW2=triton.next_power_of_2(self.programs),
                STEP=step,
                P=self.p,
                RB=rb,
                num_warps=1,
            )


_NODE: dict = {}


def sample(spec, num_reqs, head_hidden, w1, w2) -> bool:
    """`markov.sample_sequential` in a FULL drafter graph whose lm_head runs on the
    host's vocabulary shards. False, having done nothing, elsewhere."""
    from ..runtime import lmhead_tp4

    head, cache = lmhead_tp4.active(), spec.draft_logits
    k = spec.num_speculative_steps
    if (
        head is None
        or spec.use_fp64_gumbel
        or cache.row_mapping is not None
        or cache.values.dtype != torch.bfloat16
        or cache.values.shape[1:] != (k, head.n)
        or w2.shape[0] != head.n
        or k > KMAX
    ):
        return False
    capturing = torch.cuda.is_current_stream_capturing()
    node = _NODE.get("node")
    if node is None and not capturing:
        # The warmup draft before the first capture: every rank is here.
        node = _NODE["node"] = NodeMarkov(
            head.group,
            head.device,
            head.p,
            head.member,
            head.cap // k,
            cache.values,
            w1,
            w2,
        )
        cache.values = node.values
        logger.info(
            "K31_DRF_NODE_MARKOV: Markov steps on the %d vocabulary shards of the "
            "host, up to %d requests a rank",
            node.p,
            node.cap,
        )
    if (
        node is None
        or cache.values is not node.values
        or not capturing
        or num_reqs > node.cap
    ):
        return False
    # The exchange runs beside the lm_head: the steps are its only reader.
    main = torch.cuda.current_stream(head.device)
    node.stream.wait_stream(main)
    with torch.cuda.stream(node.stream):
        node.exchange(spec, num_reqs)
    shard = lmhead_tp4.draft(
        head_hidden[spec.sample_indices[: num_reqs * k]], scatter=False
    )
    if shard is None:
        raise RuntimeError("K31_DRF_NODE_MARKOV: the lm_head left its node path")
    main.wait_stream(node.stream)
    node.run(spec, num_reqs, shard, w1, w2)
    return True
