# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The target lm_head exchange (`LMHEAD`) past its 256 receive rows and the fused Markov
chain (`MARKOV`) past its 48 requests (CPU only, the kernels faked): a call of more
rows / requests runs as kernel calls of at most 256 rows / 48 requests, the calls
depend only on the row / request count (what a captured size records), the result
matches one call over everything, and the stock path still runs where it did (above
the largest decode step, the draft's single-buffer exchange, a call the entry
rejects). The kernels themselves are checked in tests/kernels/models/amd/.

Run: python -m pytest tests/models/kimi_k3/akr/test_akr_c480_chunk.py
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd import akr_lmhead, akr_nonlayer, akr_sampling

K_HID, N_SHARD, WORLD = 32, 16, 8  # hidden, vocab shard, TP ranks (vocab 128)
VOCAB = N_SHARD * WORLD


def _config(mns: int, k: int | None):
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=mns),
        speculative_config=None
        if k is None
        else SimpleNamespace(num_speculative_tokens=k),
    )


# ------------------------------------------------------------------ lm_head
class _Comm:
    """`logits_exchange_comm` faked on one process: the exchange of `x[idx] @ w_full.T`
    into receive buffer `buf` (every rank would receive the same rows)."""

    def __init__(self, w_full: torch.Tensor, max_rows: int, buffers: int):
        self.w_full, self.max_rows, self.buffers = w_full, max_rows, buffers
        self.recv_buf = torch.full((buffers, max_rows, VOCAB), float("nan"))
        self.recv_buf = self.recv_buf.to(torch.bfloat16)
        self.calls: list[tuple[int, int]] = []  # rows, buffer

    def warmup(self):
        pass

    def gemm_exchange(self, x, w, row_indices, counts, buf):
        rows = row_indices.numel()
        assert 1 <= rows <= self.max_rows and 0 <= buf < self.buffers
        assert x.is_contiguous() and counts is None
        self.calls.append((rows, buf))
        y = (x[row_indices].float() @ self.w_full.float().t()).to(torch.bfloat16)
        self.recv_buf[buf, :rows].copy_(y)
        return self

    def recv(self, rows, buf):
        return self.recv_buf[buf, :rows]


class _ExchangeLib:
    def __init__(self, w_full: torch.Tensor):
        self.w_full = w_full
        self.comms: list[_Comm] = []
        self.reject = None  # (rows, buf) -> reason, for a call the entry rejects

    def logits_exchange_comm_unsupported_reason(self, rank, group, device, **kw):
        return None

    def logits_exchange_comm(
        self, rank, group, device, *, n_shard, k, max_rows, buffers
    ):
        assert (n_shard, k) == (N_SHARD, K_HID)
        comm = _Comm(self.w_full, max_rows, buffers)
        self.comms.append(comm)
        return comm

    def logits_gemm_exchange_unsupported_reason(self, comm, x, w, idx, counts, buf):
        rows = idx.numel()
        if not 1 <= rows <= comm.max_rows:
            return f"{rows} rows (the communicator takes 1..{comm.max_rows})"
        if not x.is_contiguous() or x.dtype != torch.bfloat16:
            return "x must be contiguous bf16"
        if self.reject is not None:
            return self.reject(rows, buf)
        return None


@pytest.fixture
def lmhead(monkeypatch):
    g = torch.Generator().manual_seed(11)
    w_full = (torch.randn(VOCAB, K_HID, generator=g) * 0.1).to(torch.bfloat16)
    lib = _ExchangeLib(w_full)
    monkeypatch.setattr(akr_lmhead, "_lib", lambda: lib)
    monkeypatch.setattr(akr_lmhead, "_state", {})
    monkeypatch.setattr(akr_lmhead, "head_supported", lambda *a: True)
    monkeypatch.setattr(akr_nonlayer, "switch", lambda name: name == "LMHEAD")
    monkeypatch.setattr(
        akr_nonlayer,
        "tp_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=WORLD, cpu_group=None),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *a, **k: None)
    lm_head = SimpleNamespace(
        weight=w_full[:N_SHARD].contiguous(), org_vocab_size=VOCAB
    )
    return lib, lm_head, w_full


def _ref(x, w_full):
    return (x.float() @ w_full.float().t()).to(torch.bfloat16)


def _x(rows: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(100 + rows + seed)
    return torch.randn(rows, K_HID, generator=g).to(torch.bfloat16)


def test_lmhead_setup_rows(lmhead):
    """At mns 128 / nst 4 the target's buffers stay 256 rows and its calls take up to
    640 rows; the draft's one buffer keeps it at 256. mns 48 / nst 3: 192, no
    chunking."""
    lib, lm_head, _ = lmhead
    cfg = _config(128, 4)
    assert akr_lmhead.setup("target", lm_head, None, cfg)
    assert akr_lmhead.setup("draft", lm_head, None, cfg)
    t, d = akr_lmhead._state["target"], akr_lmhead._state["draft"]
    assert (t.max_rows, t.chunk_rows) == (256, 640)
    assert (d.max_rows, d.chunk_rows) == (256, 256)
    assert [c.max_rows for c in lib.comms] == [256, 256]
    assert [c.buffers for c in lib.comms] == [2, 1]
    akr_lmhead._state.clear()
    assert akr_lmhead.setup("target", lm_head, None, _config(48, 3))
    t = akr_lmhead._state["target"]
    assert (t.max_rows, t.chunk_rows) == (192, 192)
    akr_lmhead._state.clear()
    assert akr_lmhead.setup("target", lm_head, None, _config(128, None))
    t = akr_lmhead._state["target"]
    assert (t.max_rows, t.chunk_rows) == (128, 128)


@pytest.mark.parametrize("rows", (1, 255, 256, 257, 384, 512, 640))
def test_lmhead_target_chunks(lmhead, rows):
    """Exchanges of at most 256 rows on alternating buffers, each copied into its rows
    of one output; the result is every row's logits. Up to 256 rows: one exchange,
    the receive buffer's view, as before."""
    lib, lm_head, w_full = lmhead
    assert akr_lmhead.setup("target", lm_head, None, _config(128, 4))
    comm = lib.comms[0]
    comm.calls.clear()
    ex = akr_lmhead._state["target"]
    for start_buf in (0, 1):
        ex.buf = start_buf
        comm.calls.clear()
        x = _x(rows, start_buf)
        out = akr_lmhead.logits("target", lm_head, x)
        chunks = akr_nonlayer.row_chunks(rows, 256)
        assert [c[0] for c in comm.calls] == [e - s for s, e in chunks]
        assert [c[1] for c in comm.calls] == [
            start_buf ^ (i & 1) for i in range(len(chunks))
        ]
        assert ex.buf == start_buf ^ (len(chunks) & 1)
        assert out is not None and out.shape == (rows, VOCAB)
        assert torch.equal(out, _ref(x, w_full))
        in_buf = (
            comm.recv_buf.data_ptr()
            <= out.data_ptr()
            < (comm.recv_buf.data_ptr() + comm.recv_buf.numel() * 2)
        )
        assert in_buf == (rows <= 256)
        # the calls are fixed by the row count (what a captured size records)
        first = [c[0] for c in comm.calls]
        comm.calls.clear()
        akr_lmhead.logits("target", lm_head, _x(rows, 7))
        assert [c[0] for c in comm.calls] == first


def test_lmhead_chunked_output_outlives_next_calls(lmhead):
    """A chunked result is its own tensor: two more exchanges (which reuse both
    receive buffers) leave it unchanged."""
    lib, lm_head, w_full = lmhead
    assert akr_lmhead.setup("target", lm_head, None, _config(128, 4))
    x = _x(400)
    out = akr_lmhead.logits("target", lm_head, x)
    akr_lmhead.logits("target", lm_head, _x(200, 1))
    akr_lmhead.logits("target", lm_head, _x(300, 2))
    assert torch.equal(out, _ref(x, w_full))


def test_lmhead_fallbacks(lmhead):
    """Stock (None, no exchange run) above the largest decode step, for zero rows, a
    non-contiguous input, the draft above its 256 rows, and when the entry rejects any
    one of the calls."""
    lib, lm_head, _ = lmhead
    cfg = _config(128, 4)
    assert akr_lmhead.setup("target", lm_head, None, cfg)
    assert akr_lmhead.setup("draft", lm_head, None, cfg)
    tcomm, dcomm = lib.comms
    tcomm.calls.clear()
    dcomm.calls.clear()
    assert akr_lmhead.logits("target", lm_head, _x(641)) is None
    assert akr_lmhead.logits("target", lm_head, _x(0)) is None
    wide = torch.randn(400, 2 * K_HID).to(torch.bfloat16)[:, :K_HID]
    assert akr_lmhead.logits("target", lm_head, wide) is None
    assert tcomm.calls == []
    assert akr_lmhead.logits("draft", lm_head, _x(257)) is None
    assert dcomm.calls == []
    assert akr_lmhead.logits("draft", lm_head, _x(256)) is not None
    assert dcomm.calls == [(256, 0)]
    # the entry rejects the last call (128 rows) of 640: nothing runs
    lib.reject = lambda rows, buf: "a call the entry rejects" if rows == 128 else None
    buf = akr_lmhead._state["target"].buf
    assert akr_lmhead.logits("target", lm_head, _x(640)) is None
    assert tcomm.calls == [] and akr_lmhead._state["target"].buf == buf
    assert akr_lmhead.logits("target", lm_head, _x(512)) is not None
    assert [c[0] for c in tcomm.calls] == [256, 256]


def test_lmhead_prefill_sizes_without_spec(lmhead):
    """No speculative decoding, mns 240: the old capacity check, unchanged (the
    8-rank `lmhead_capacity240` case)."""
    lib, lm_head, _ = lmhead
    assert akr_lmhead.setup("target", lm_head, None, _config(240, None))
    for rows in (241, 288, 320, 1024):
        assert akr_lmhead.logits("target", lm_head, _x(rows)) is None
    assert lib.comms[0].calls == [(8, 0), (32, 0), (240, 0)]  # warm-up only
    assert akr_lmhead.logits("target", lm_head, _x(240)) is not None


# ------------------------------------------------------------------ Markov chain
V, RANK, K = 64, 8, 4
MAX_ROWS = 48


def _draw(logits: torch.Tensor, temp: float, seed: int, pos: int, col: int) -> int:
    """A request's draw: keyed by its seed and position only (as the kernel's)."""
    if temp == 0.0:
        return int(logits.float().argmax())
    g = torch.Generator().manual_seed((seed * 1000003 + pos * 31 + col) % 2**61)
    u = torch.rand(logits.shape[0], generator=g).clamp_(1e-9, 1 - 1e-9)
    return int((logits.float() / temp - torch.log(-torch.log(u))).argmax())


class _Fused:
    """`markov_gumbel_fused` faked to its contract (host.py of the package): request r
    of the call reads base[r], input_ids[anchor_idx[r]], idx_mapping[r] and
    sample_pos[r], writes draft_tokens[r] and the cache row of its state slot."""

    def __init__(self, limit: int = MAX_ROWS):
        self.limit = limit
        self.calls: list[dict] = []

    def __call__(
        self,
        base,
        w1,
        w2,
        input_ids,
        anchor_idx,
        draft_tokens,
        idx_mapping,
        sample_pos,
        temperature,
        seeds,
        cache,
        scratch,
        row_mapping=None,
    ):
        n, k, _ = base.shape
        assert 1 <= n <= self.limit and k == K
        assert anchor_idx.shape[0] >= n and draft_tokens.shape[0] >= n
        assert idx_mapping.shape == sample_pos.shape == (n, k)
        assert idx_mapping.stride(1) == sample_pos.stride(1) == 1
        assert draft_tokens.stride(1) == 1 and base.stride(1) == V
        self.calls.append(
            dict(
                n=n,
                ptrs=(
                    anchor_idx.data_ptr(),
                    draft_tokens.data_ptr(),
                    idx_mapping.data_ptr(),
                    sample_pos.data_ptr(),
                    scratch.data_ptr(),
                ),
                base=base.data_ptr(),
            )
        )
        for r in range(n):
            prev = int(input_ids[anchor_idx[r]])
            slot = int(idx_mapping[r, 0])
            for s in range(k):
                if int(idx_mapping[r, s]) < 0:
                    continue
                bias = (w1[prev].float() @ w2.float().t()).to(torch.bfloat16)
                logits = (base[r, s].float() + bias.float()).to(torch.bfloat16)
                row = slot if row_mapping is None else int(row_mapping[slot])
                if row >= 0:
                    cache[row, s] = logits
                tok = _draw(
                    logits,
                    float(temperature[slot]),
                    int(seeds[slot]),
                    int(sample_pos[r, s]) - 1,
                    s,
                )
                draft_tokens[r, s] = tok
                prev = tok


def _spec(max_reqs: int, seed: int = 0, row_mapped: bool = False):
    g = torch.Generator().manual_seed(seed)
    bf16 = torch.bfloat16
    w1 = (torch.randn(V, RANK, generator=g) * 0.5).to(bf16)
    w2 = (torch.randn(V, RANK, generator=g) * 0.5).to(bf16)
    base = (torch.randn(max_reqs * K, V, generator=g) * 2).to(bf16)
    head = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=w1), markov_w2=SimpleNamespace(weight=w2)
    )
    model = SimpleNamespace(model=SimpleNamespace(markov_head=head))
    model.compute_draft_logits = lambda hidden: base[: hidden.shape[0]].clone()
    model.markov_embed = lambda ids: w1[ids]
    model.markov_bias = lambda e: (e.float() @ w2.float().t()).to(bf16)
    slots = torch.randperm(max_reqs, generator=g)
    s = SimpleNamespace(
        model=model,
        base=base,
        num_speculative_steps=K,
        max_num_reqs=max_reqs,
        input_buffers=SimpleNamespace(
            input_ids=torch.randint(0, V, (max_reqs * K,), generator=g).to(torch.int32)
        ),
        _anchor_idx=torch.arange(max_reqs, dtype=torch.int64) * K,
        draft_tokens=torch.zeros(max_reqs, K, dtype=torch.int64),
        sample_indices=torch.arange(max_reqs * K, dtype=torch.int64),
        sample_idx_mapping=slots.repeat_interleave(K).to(torch.int64),
        sample_pos=(
            torch.randint(5, 100000, (max_reqs,), generator=g)[:, None]
            + 1
            + torch.arange(K)[None, :]
        ).flatten(),
        temperature=torch.rand(max_reqs, generator=g) + 0.3,
        seeds=torch.randint(0, 2**40, (max_reqs,), generator=g),
        draft_logits=SimpleNamespace(
            values=torch.zeros(max_reqs, K, V, dtype=bf16),
            row_mapping=(
                torch.where(
                    torch.arange(max_reqs) % 3 == 1,
                    -1,
                    torch.randperm(max_reqs, generator=g),
                ).to(torch.int32)
                if row_mapped
                else None
            ),
        ),
    )
    s.temperature[0] = 0.0  # a greedy request

    def sample_logits(logits, idx_map, sample_pos, step):  # the stock loop's draws
        return torch.tensor(
            [
                _draw(
                    logits[r],
                    float(s.temperature[int(idx_map[r])]),
                    int(s.seeds[int(idx_map[r])]),
                    int(sample_pos[r]) - 1,
                    step,
                )
                for r in range(logits.shape[0])
            ],
            dtype=torch.int64,
        )

    s._sample_logits = sample_logits
    return s


def _arm(s, fused: _Fused, reason=None, max_rows: int = MAX_ROWS):
    s._akr_markov = (
        fused,
        reason or (lambda *a: None),
        torch.zeros(16, dtype=torch.int32),
        max_rows,
        s.max_num_reqs,
    )


def _run(s, num_reqs: int):
    s.draft_tokens.zero_()
    s.draft_logits.values.zero_()
    hidden = torch.zeros(s.max_num_reqs * K, 4)
    assert akr_sampling.markov_sequential(s, num_reqs, hidden)
    return s.draft_tokens.clone(), s.draft_logits.values.clone()


@pytest.mark.parametrize("row_mapped", (False, True))
@pytest.mark.parametrize("num_reqs", (1, 47, 48, 49, 96, 100, 128))
def test_markov_chunks_match_one_launch(num_reqs, row_mapped):
    """Launches of at most 48 requests, each over its requests' rows of every
    per-request input, all on the one scratch; tokens and cache equal one launch over
    every request (and the stock loop's draws)."""
    s = _spec(128, seed=num_reqs, row_mapped=row_mapped)
    fused = _Fused()
    _arm(s, fused)
    got_tok, got_cache = _run(s, num_reqs)
    chunks = akr_nonlayer.row_chunks(num_reqs, MAX_ROWS)
    assert [c["n"] for c in fused.calls] == [e - st for st, e in chunks]
    i64 = 8
    for c, (st, _) in zip(fused.calls, chunks):
        assert c["ptrs"] == (
            s._anchor_idx.data_ptr() + st * i64,
            s.draft_tokens.data_ptr() + st * K * i64,
            s.sample_idx_mapping.data_ptr() + st * K * i64,
            s.sample_pos.data_ptr() + st * K * i64,
            s._akr_markov[2].data_ptr(),
        )
    assert len({c["base"] for c in fused.calls}) == len(chunks)
    # one launch over every request (the kernel without its 48-request cap)
    one = _Fused(limit=10**6)
    _arm(s, one, max_rows=10**6)
    ref_tok, ref_cache = _run(s, num_reqs)
    assert len(one.calls) == 1
    assert torch.equal(got_tok, ref_tok) and torch.equal(got_cache, ref_cache)
    assert bool((got_tok[num_reqs:] == 0).all())
    # the stock loop draws the same tokens from the same logits
    s._akr_markov = None
    s.draft_tokens.zero_()
    akr_sampling._stock_tail(
        s,
        num_reqs,
        None,
        s.model.compute_draft_logits(torch.zeros(num_reqs * K, 4)),
    )
    assert torch.equal(s.draft_tokens, got_tok)


def test_markov_launches_fixed_per_size():
    """The launches and their buffers depend only on the request count: what a
    captured draft graph of that size records and replays."""
    s = _spec(128, seed=5)
    fused = _Fused()
    _arm(s, fused)
    plans = {}
    for num_reqs in (128, 64, 128, 64, 49):
        fused.calls.clear()
        _run(s, num_reqs)
        plan = [(c["n"], c["ptrs"]) for c in fused.calls]
        assert plans.setdefault(num_reqs, plan) == plan
    assert [n for n, _ in plans[128]] == [48, 48, 32]
    assert [n for n, _ in plans[64]] == [48, 16]
    assert [n for n, _ in plans[49]] == [48, 1]


def test_markov_fallbacks():
    """Stock where it should be: above `max_num_reqs` (nothing run, False), and the
    stock loop on the computed base logits when the entry rejects any one launch
    (no launch run)."""
    s = _spec(64, seed=9)
    fused = _Fused()
    _arm(s, fused)
    hidden = torch.zeros(65 * K, 4)
    assert akr_sampling.markov_sequential(s, 65, hidden) is False
    assert akr_sampling.markov_sequential(s, 0, hidden) is False
    assert fused.calls == []
    # reject the second launch (16 requests of 64): the stock loop runs for all 64
    _arm(s, fused, reason=lambda base, *a: "rejected" if base.shape[0] == 16 else None)
    tok, _ = _run(s, 64)
    assert fused.calls == []
    one = _Fused(limit=10**6)
    _arm(s, one, max_rows=10**6)
    ref_tok, _ = _run(s, 64)
    assert torch.equal(tok, ref_tok)
    # a base the kernel cannot read (not contiguous): the stock loop
    s.model.compute_draft_logits = lambda hidden: torch.cat(
        [s.base[: hidden.shape[0]]] * 2, 1
    )[:, :V]
    _arm(s, fused)
    _run(s, 50)
    assert fused.calls == []


def test_markov_setup_records_max_reqs(monkeypatch):
    """`setup_speculator` keeps the speculator's `max_num_reqs` as the chunked limit
    and still checks the entry at its largest single launch."""
    import sys
    import types

    s = _spec(128, seed=1)
    s.device = torch.device("cpu")
    s.vocab_size = V
    s._draft_topk = None
    s.use_confidence_head = False
    s.acceptance_estimator = None
    s.draft_watermarker = None
    s.use_fp64_gumbel = False
    s._d2t_scatter_index = None
    seen = []
    mod = types.ModuleType("amd_kernels.sampling.markov_gumbel_common")
    mod.available = lambda: True
    mod.markov_max_rows = lambda w1: MAX_ROWS
    mod.markov_scratch_dwords = lambda w1, n: 64
    mod.markov_gumbel_fused = _Fused()
    mod.markov_gumbel_fused_unsupported_reason = lambda base, *a: seen.append(
        base.shape[0]
    )
    pkg = types.ModuleType("amd_kernels.sampling")
    pkg.markov_gumbel_common = mod
    monkeypatch.setitem(sys.modules, "amd_kernels", types.ModuleType("amd_kernels"))
    monkeypatch.setitem(sys.modules, "amd_kernels.sampling", pkg)
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(akr_nonlayer, "switch", lambda name: name == "MARKOV")
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *a, **k: None)
    akr_sampling.setup_speculator(s)
    assert s._akr_markov is not None
    assert s._akr_markov[3:] == (MAX_ROWS, 128)
    assert seen == [MAX_ROWS]
