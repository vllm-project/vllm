# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Muse Spark DSpark draft head as one persistent launch (`--monokernel`, 1-2 requests).

The vocabulary-sharded draft head of `fused_markov_sampling.MuseSparkFusedMarkov` runs
per draft step as: the draft lm_head on this rank's vocabulary columns, then for each
of the `n_spec` Markov steps the bias GEMM on the rank's `markov_w2` columns, the round
kernel (bias add, output transform, cache store, Gumbel-max) and a 16-byte all-gather of
the ranks' winners. Here all of it is one launch: program p owns vocabulary columns
[p BV, p BV + BV) of the shard and

  * computes its columns of the base logits in place (bf16 MFMAs over K, bf16 logits as
    the GEMM's output), and before the first step
    everything that does not depend on the chain (Gumbel noise of every step, positions,
    seeds, temperatures, cache rows),
  * per step: the previous token's `markov_w1` row, the bias of its columns
    (one bf16 MFMA for both requests), the transform, the cache store and its Gumbel-max
    key; the rank's winner meets in a relaxed atomic max + ticket (as the round kernel),
    and the ticket's last program puts one 64-bit word (score | 14-bit tag | 18-bit
    complement of the token id) into every rank's mailbox with one vector system-scope
    atomic; every program polls its own mailbox with system-scope atomic loads and takes
    the maximum word: the token of the step, on every rank.

The draws are the round kernel's (vLLM's `murmur3_uniform32` Gumbel noise keyed by the
global token id, max score then lowest id), so the tokens are the loop's on equal logits.
Tags are epoch-based (the epoch word bumped by the last ticket of a launch), so CUDA graph
replays need no reset. A poll gives up after POLL_LIMIT iterations and sets health words,
which `poll_health` checks.
"""

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice
from vllm.v1.worker.gpu.sample.gumbel import (
    _DRAFT_NOISE_SALT,
    _log1p_neg_stable,
    murmur3_uniform32,
    spec_step_seed,
)
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

logger = init_logger(__name__)

POLL_LIMIT = tl.constexpr(1 << 22)
BV = 128  # vocabulary columns a program; every program must be resident
HKCH = 256  # lm_head K chunk: the hidden size is a multiple of it
NUM_WARPS = 8
WORLD = 8


@triton.jit
def _row_prep(pos_ptr, idx_map_ptr, temp_ptr, seeds_ptr, keys, ii, NSPEC: tl.constexpr):
    """A request's chain-independent values: Gumbel noise [8, BV] of every step (the round
    kernel's draw at the step's seed / position), temperature and cache row a step."""
    im = ii < NSPEC
    pos = tl.load(pos_ptr + ii, mask=im, other=1) - 1
    req = tl.load(idx_map_ptr + ii, mask=im, other=-1).to(tl.int64)
    valid = req >= 0
    temp = tl.load(temp_ptr + req, mask=valid & im, other=0.0).to(tl.float32)
    seed = tl.load(seeds_ptr + req, mask=valid & im, other=0)
    seed = spec_step_seed(seed, ii)
    crow = draft_logits_row(req, None)
    u = murmur3_uniform32(
        seed[:, None], (pos + _DRAFT_NOISE_SALT)[:, None], keys[None, :]
    )
    noise = -tl.log(-_log1p_neg_stable(u))
    return noise, temp, crow


@triton.jit
def _pick(mat, ii, i):
    return tl.sum(tl.where((ii == i)[:, None], mat, 0.0), axis=0)


@triton.jit
def _pick1(vec, ii, i):
    return tl.sum(tl.where(ii == i, vec, 0), axis=0)


@triton.jit
def _head_base(hid_ptr, hid_stride, sidx_ptr, wh_ptr, wh_stride, v, vmask,
               R: tl.constexpr, NSPEC: tl.constexpr, K: tl.constexpr, KCH: tl.constexpr):  # fmt: skip
    """The draft lm_head on the program's columns: request r's sample rows in MFMA operand
    columns 8 r .., one bf16 MFMA [BV, KCH] x [KCH, 16] per K chunk, the logits rounded to
    bf16 as the GEMM's output. [8, BV] fp32 a request."""
    jj = tl.arange(0, 16)
    rq = jj // 8
    ri = jj % 8
    jm = (ri < NSPEC) & (rq < R)
    rows = tl.load(sidx_ptr + rq * NSPEC + ri, mask=jm, other=0).to(tl.int64)
    acc = tl.zeros([v.shape[0], 16], dtype=tl.float32)
    for kc in tl.range(0, K, KCH):
        kk = kc + tl.arange(0, KCH)
        w = tl.load(
            wh_ptr + v[:, None] * wh_stride + kk[None, :],
            mask=vmask[:, None],
            other=0.0,
        )
        h = tl.load(
            hid_ptr + rows[None, :] * hid_stride + kk[:, None],
            mask=jm[None, :],
            other=0.0,
        )
        acc = tl.dot(w, h.to(tl.bfloat16), acc)
    lg = acc.to(tl.bfloat16).to(tl.float32)
    lg = tl.where(jm[None, :], lg, 0.0)
    b0, b1 = tl.split(
        tl.permute(tl.reshape(tl.trans(lg), (2, 8, v.shape[0])), (1, 2, 0))
    )
    return b0, b1


@triton.jit
def _exchange(keys, rr, rmask, i, epoch, slot_ptr, count_ptr, epoch_ptr, mbox_ptr, peers_ptr,
              health_ptr, rank, vocab_full, G, NSPEC: tl.constexpr, R: tl.constexpr,
              W: tl.constexpr):  # fmt: skip
    """The step's token of each row: the maximum key over every program of every rank."""
    # Never 0 (a word nobody wrote), never the previous launch's tag of the slot.
    tag14 = (1 + (epoch * NSPEC + i) % 0x3FFF).to(tl.uint64)
    sl = slot_ptr + (i * 2 + rr) * 16
    old = tl.atomic_max(sl, keys, mask=rmask, sem="relaxed")
    inc = ((tl.min(tl.where(rmask, old, 0), axis=0) != 1) & (epoch >= 0)).to(tl.int32)
    ticket = tl.atomic_add(count_ptr + i * 32, inc, sem="relaxed")
    jj = tl.arange(0, W)
    if ticket == G - 1:
        win = tl.atomic_and(sl, tl.zeros_like(keys), mask=rmask, sem="relaxed")
        tl.atomic_xchg(count_ptr + i * 32, 0, sem="relaxed")
        tid = 0xFFFFFFFF - (win & 0xFFFFFFFF)
        word = ((win >> 32) << 32) | (tag14 << 18) | (0x3FFFF - tid)
        # Both rows' slots every launch (a row past R: the tag only), so no slot
        # keeps a word from an earlier launch.
        word = tl.where(rmask, word, tag14 << 18)
        pj = tl.load(peers_ptr + jj).to(tl.pointer_type(tl.uint64))
        dst = pj[None, :] + ((i * 2 + rr[:, None]) * W + rank)
        wv = word[:, None] + tl.zeros([2, W], dtype=tl.uint64)
        tl.atomic_xchg(dst, wv, sem="relaxed", scope="sys")
        if i == NSPEC - 1:
            tl.store(epoch_ptr, (epoch + 1) % 0x3FFF)
    mb = mbox_ptr + (i * 2 + rr[:, None]) * W + jj[None, :]
    mm = rmask[:, None] & (jj[None, :] >= 0)
    zw = tl.zeros([2, W], dtype=tl.uint64)
    got = tl.atomic_add(mb, zw, mask=mm, sem="relaxed", scope="sys")
    n = 0
    while (tl.sum(tl.sum(((((got >> 18) & 0x3FFF) == tag14) | ~mm).to(tl.int32), axis=1),
                  axis=0) < 2 * W) & (n < POLL_LIMIT):  # fmt: skip
        got = tl.atomic_add(mb, zw, mask=mm, sem="relaxed", scope="sys")
        n += 1
    if n >= POLL_LIMIT:
        tl.atomic_xchg(health_ptr, 1, sem="relaxed")
        tl.atomic_xchg(health_ptr + 1, i, sem="relaxed")
    best = tl.max(tl.where(mm, got, 0), axis=1)
    t = (0x3FFFF - (best & 0x3FFFF)).to(tl.int64)
    return tl.minimum(tl.maximum(t, 0), vocab_full - 1)


@triton.jit
def _draft_head_kernel(
    hid_ptr, hid_stride, sidx_ptr, wh_ptr, wh_stride, w2_ptr, w2_stride,
    w1_ptr, w1_stride, prev_ptr, idx_map_ptr, idx_stride, pos_ptr, pos_stride, temp_ptr,
    seeds_ptr, cache_ptr, cache_s0, cache_s1, tokens_ptr, tokens_stride, slot_ptr, count_ptr,
    epoch_ptr, mbox_ptr, peers_ptr, health_ptr, rank, mult, inv_cap, cap, vocab, vocab_start,
    vocab_full, R: tl.constexpr, NSPEC: tl.constexpr, W: tl.constexpr,
    RANK: tl.constexpr, BV: tl.constexpr, HK: tl.constexpr, HKCH: tl.constexpr,
    HAS_CAP: tl.constexpr, HAS_CACHE: tl.constexpr,
):  # fmt: skip
    p = tl.program_id(0)
    G = tl.num_programs(0)
    epoch = tl.load(epoch_ptr, volatile=True)
    v = p * BV + tl.arange(0, BV)
    vmask = v < vocab
    keys = vocab_start + v
    kk = tl.arange(0, RANK)
    ii = tl.arange(0, 8)
    rr = tl.arange(0, 2)
    rmask = rr < R
    cols = tl.arange(0, 16)
    w = tl.load(
        w2_ptr + v[:, None] * w2_stride + kk[None, :], mask=vmask[:, None], other=0.0
    )
    n0, t0, c0 = _row_prep(pos_ptr, idx_map_ptr, temp_ptr, seeds_ptr, keys, ii, NSPEC)
    n1, t1, c1 = n0, t0, c0
    if R > 1:
        n1, t1, c1 = _row_prep(pos_ptr + pos_stride, idx_map_ptr + idx_stride, temp_ptr,
                               seeds_ptr, keys, ii, NSPEC)  # fmt: skip
    b0, b1 = _head_base(hid_ptr, hid_stride, sidx_ptr, wh_ptr, wh_stride, v, vmask, R, NSPEC,
                        HK, HKCH)  # fmt: skip
    tok0 = tl.load(prev_ptr + 0).to(tl.int64)
    tok1 = tok0
    if R > 1:
        tok1 = tl.load(prev_ptr + 1).to(tl.int64)
    for i in tl.static_range(NSPEC):
        e0 = tl.load(w1_ptr + tok0 * w1_stride + kk).to(tl.float32)
        e1 = tl.load(w1_ptr + tok1 * w1_stride + kk).to(tl.float32)
        # bf16 markov_w1 row x bf16 markov_w2 rows (the stock unquantized bias GEMM)
        qm = tl.where(
            cols[None, :] == 0,
            e0[:, None],
            tl.where(cols[None, :] == 1, e1[:, None], 0.0),
        )
        acc16 = tl.dot(w, qm.to(tl.bfloat16))
        # rows as columns of one [BV, 2] pass
        acc = tl.join(tl.sum(tl.where(cols[None, :] == 0, acc16, 0.0), axis=1),
                      tl.sum(tl.where(cols[None, :] == 1, acc16, 0.0), axis=1))  # fmt: skip
        bias = acc.to(tl.bfloat16)
        base = tl.join(_pick(b0, ii, i), _pick(b1, ii, i))
        x = (base + bias.to(tl.float32)).to(tl.bfloat16)
        x = x.to(tl.float32) * mult
        if HAS_CAP:
            x = cap * libdevice.tanh(x * inv_cap)
        vm2 = vmask[:, None] & rmask[None, :]
        if HAS_CACHE:
            temp = tl.where(rr == 0, _pick1(t0, ii, i), _pick1(t1, ii, i))
            crow = tl.where(rr == 0, _pick1(c0, ii, i), _pick1(c1, ii, i))
            x = x.to(cache_ptr.dtype.element_ty)
            tl.store(cache_ptr + crow[None, :] * cache_s0 + i * cache_s1 + keys[:, None], x,
                     mask=vm2 & (crow[None, :] >= 0))  # fmt: skip
        else:
            # Greedy drafts: the round kernel's argmax, nothing cached.
            temp = tl.zeros([2], dtype=tl.float32)
        lf = x.to(tl.float32)
        lf = tl.where(vm2 & (lf == lf), lf, float("-inf"))
        nz = tl.join(_pick(n0, ii, i), _pick(n1, ii, i))
        tp = temp[None, :] != 0.0
        lf = tl.where(
            tp,
            tl.where(vm2, lf / tl.where(tp, temp[None, :], 1.0) + nz, float("-inf")),
            lf,
        )
        value, idx = tl.max(lf, axis=0, return_indices=True)
        token = (vocab_start + p * BV + idx).to(tl.int64)
        bits = (value + 0.0).to(tl.uint32, bitcast=True)
        ordered = tl.where((bits >> 31) != 0, ~bits, bits | 0x80000000)
        low = (0xFFFFFFFF - token.to(tl.uint32)).to(tl.uint64)
        kv = (ordered.to(tl.uint64) << 32) | low
        t = _exchange(kv, rr, rmask, i, epoch, slot_ptr, count_ptr, epoch_ptr, mbox_ptr,
                      peers_ptr, health_ptr, rank, vocab_full, G, NSPEC, R, W)  # fmt: skip
        tok0 = tl.sum(tl.where(rr == 0, t, 0), axis=0)
        tok1 = tl.sum(tl.where(rr == 1, t, 0), axis=0)
        if p == 0:
            tl.store(tokens_ptr + rr * tokens_stride + i, t, mask=rmask)


def _rows(w: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """A bf16 weight as row-major [n, k] (a view), stored [n, k] or as a [k, n] view."""
    t = w if tuple(w.shape) == (n, k) else w.t()
    if tuple(t.shape) != (n, k) or t.stride(1) != 1:
        raise ValueError(f"bf16 rows {tuple(w.shape)} {tuple(w.stride())}")
    return t


class _Ptr:
    """A raw device address passed to Triton as a uint64 pointer."""

    def __init__(self, addr: int) -> None:
        self.addr = addr
        self.dtype = torch.uint64

    def data_ptr(self) -> int:
        return self.addr


class MuseSparkFusedDraftHead:
    """The DSpark draft head of `--monokernel` steps of 1-2 requests as one launch.

    Wraps the vocabulary-sharded `MuseSparkFusedMarkov` (`loop`). `prepare`, after
    loading, checks the deployment and maps the mailboxes (collective over the TP
    group); the first call (the memory-profiling run) sets the loop up, then checks
    that it runs sharded. Steps of 1-2 requests then take this launch in place of
    the lm_head GEMM and the Markov steps; every other step takes the loop."""

    def __init__(self, model: torch.nn.Module, loop: Any) -> None:
        self.model = model
        self.loop = loop
        self._state: str | None = None  # None: not set up; "on" or the reason it is off
        self._static: str = "not prepared"
        self.peers: Any = None
        self.health: torch.Tensor | None = None
        self._steps = 0
        self._health_event: torch.cuda.Event | None = None

    def _static_reason(self, world_size: int) -> str | None:
        """Why the deployment cannot take the launch (the same on every rank)."""
        model = self.model
        config = model.vllm_config
        if not config.kernel_config.monokernel:
            return "not --monokernel"
        from ..mono.decoder import health_checks_polled

        # A launch that timed out waiting for a peer is reported by the target
        # monokernel's per-step health poll.
        if not health_checks_polled():
            return "no target monokernel"
        # With one step, a peer's next launch could overwrite a mailbox word
        # that a slow program still polls for; each later step orders them.
        if not 2 <= config.speculative_config.num_speculative_tokens <= 8:
            return "fewer than 2 or more than 8 draft steps"
        # The launch computes plain bf16 lm_head logits.
        lp = getattr(model, "logits_processor", None)
        if lp is not None and (
            lp.scale != 1.0
            or lp.soft_cap is not None
            or lp.head_dtype not in (None, torch.bfloat16)
        ):
            return "a scaled, capped or fp32 lm_head"
        if world_size != WORLD:
            return f"tensor parallel {world_size}"
        # The mailbox word holds an 18-bit token id.
        vocab = model.model.markov_head.markov_w2.org_vocab_size
        if vocab > 1 << 18:
            return f"vocabulary of {vocab} tokens (more than 2^18)"
        hidden = model.config.hidden_size
        rank_dim = model.model.markov_head.markov_w1.weight.shape[1]
        if hidden % HKCH != 0 or rank_dim < 16:
            return f"hidden size {hidden} / Markov rank {rank_dim}"
        dtypes = {
            model.lm_head.weight.dtype,
            model.model.markov_head.markov_w2.weight.dtype,
        }
        if dtypes != {torch.bfloat16}:
            return f"head / Markov rows: dtypes {sorted(map(str, dtypes))}, not bf16"
        # The programs wait on each other: all of them must be resident, one a CU.
        width = model.lm_head.weight.shape[0]
        cus = torch.cuda.get_device_properties(
            model.lm_head.weight.device
        ).multi_processor_count
        if triton.cdiv(width, BV) > cus:
            return f"{triton.cdiv(width, BV)} programs on {cus} CUs"
        return None

    def prepare(self) -> None:
        """Check the deployment and map the mailboxes; collective over the TP group
        (every rank calls it after loading)."""
        import torch.distributed as dist

        from vllm.distributed import get_tp_group

        from ..mono.decoder import register_health_check
        from ..mono.peer import PeerBuffer

        if self.peers is not None:
            self.peers.close()
            self.peers = None
        group = get_tp_group()
        reason = self._static_reason(group.world_size)
        verdict = torch.tensor([0 if reason else 1], dtype=torch.int32)
        dist.all_reduce(verdict, op=dist.ReduceOp.MIN, group=group.cpu_group)
        if int(verdict.item()) == 0:
            self._static = reason or "a peer rank declined"
            return
        device = self.model.lm_head.weight.device
        n = self.model.vllm_config.speculative_config.num_speculative_tokens
        self.rank = group.rank_in_group
        self.peers = PeerBuffer(n * 2 * WORLD * 8 + 256, group.cpu_group)
        self.peer_ptrs = torch.tensor(
            self.peers.pointers, dtype=torch.int64, device=device
        )
        self.mbox = _Ptr(self.peers.pointers[self.rank])
        self.slot = torch.zeros(n * 2 * 16, dtype=torch.uint64, device=device)
        self.count = torch.zeros(n * 32, dtype=torch.int32, device=device)
        self.epoch = torch.zeros(4, dtype=torch.int32, device=device)
        self.health = torch.zeros(8, dtype=torch.int32, device=device)
        self._health_host = torch.zeros(8, dtype=torch.int32).pin_memory()
        register_health_check(id(self), self.poll_health)
        self._static = "on"

    def _setup(self, spec) -> str:
        """The checks that need the speculator and the set-up loop (no collective:
        their outcome is the same on every rank)."""
        if self._static != "on":
            return self._static
        loop, model = self.loop, self.model
        if loop._reason is not None or loop._shard is None:
            return "the Markov loop does not run vocabulary-sharded"
        start, end, width = loop._shard
        hidden = model.config.hidden_size
        rank_dim = model.model.markov_head.markov_w1.weight.shape[1]
        w2l = loop._w2_local
        n2 = [d for d in w2l.weight.shape if d != rank_dim]
        try:
            if len(n2) != 1:
                raise ValueError("markov_w2 slice shape")
            # bf16 head and Markov rows, read in place
            self.wh = _rows(model.lm_head.weight, width, hidden)
            self.w2 = _rows(w2l.weight, n2[0], rank_dim)
        except (ValueError, AttributeError) as e:
            return f"head / Markov rows: {e}"
        self.vocab, self.vocab_start = end - start, start
        self.vocab_full = model.model.markov_head.markov_w2.org_vocab_size
        soft_cap = getattr(model, "output_soft_cap_temp", None)
        self.cap = float(soft_cap) if soft_cap is not None else 1.0
        self.has_cap = soft_cap is not None
        self.mult = float(getattr(model, "output_multiplier", 1.0))
        self.inv_cap = float(
            torch.tensor(1.0, dtype=torch.float32)
            / torch.tensor(self.cap, dtype=torch.float32)
        )
        return "on"

    def sample(self, spec, num_reqs: int, head_hidden: torch.Tensor) -> bool:
        if self._state is None:
            done = self.loop.sample(spec, num_reqs, head_hidden)
            self._state = self._setup(spec)
            logger.info(
                "Muse Spark DSpark fused draft head (lm_head + %d Markov steps, one "
                "launch at 1-2 requests): %s",
                spec.num_speculative_steps,
                self._state,
            )
            return done
        if self._state != "on" or num_reqs not in (1, 2):
            return self.loop.sample(spec, num_reqs, head_hidden)
        n = spec.num_speculative_steps
        num_sample = num_reqs * n
        idx_map = spec.sample_idx_mapping[:num_sample].view(num_reqs, n)
        pos = spec.sample_pos[:num_sample].view(num_reqs, n)
        tokens = spec.draft_tokens[:num_reqs]
        prev = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]]
        sidx = spec.sample_indices[:num_sample]
        has_cache = spec.draft_logits is not None
        # Unused without a cache (HAS_CACHE=False): any tensor.
        cache = spec.draft_logits.values if has_cache else head_hidden
        w1 = self.model.model.markov_head.markov_w1.weight
        grid = (triton.cdiv(self.vocab, BV),)
        _draft_head_kernel[grid](
            head_hidden, head_hidden.stride(0), sidx, self.wh, self.wh.stride(0),
            self.w2, self.w2.stride(0), w1, w1.stride(0), prev, idx_map,
            idx_map.stride(0), pos, pos.stride(0), spec.temperature, spec.seeds, cache,
            cache.stride(0), cache.stride(1), tokens, tokens.stride(0), self.slot,
            self.count, self.epoch, self.mbox, self.peer_ptrs, self.health, self.rank,
            self.mult, self.inv_cap, self.cap, self.vocab, self.vocab_start,
            self.vocab_full, R=num_reqs, NSPEC=n, W=WORLD, RANK=w1.shape[1], BV=BV,
            HK=head_hidden.shape[1], HKCH=HKCH, HAS_CAP=self.has_cap, HAS_CACHE=has_cache,
            num_warps=NUM_WARPS,
        )  # fmt: skip
        return True

    def poll_health(self, wait: bool = False) -> None:
        """Raise if a launch timed out waiting for a peer rank (an asynchronous copy every
        64 calls, checked one interval later; `wait`, the decoder's first-poll flag, is not
        used)."""
        if self.health is None or torch.cuda.is_current_stream_capturing():
            return
        self._steps += 1
        if self._health_event is not None and self._health_event.query():
            self._health_event = None
            if int(self._health_host[0]) != 0:
                raise RuntimeError(
                    "Muse Spark DSpark fused draft head: a launch timed out waiting for "
                    f"a peer rank (step {int(self._health_host[1])})"
                )
        if self._health_event is None and self._steps % 64 == 0:
            self._health_host.copy_(self.health, non_blocking=True)
            self._health_event = torch.cuda.Event()
            self._health_event.record()
