# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The tail of the mono LM head in two launches.

Without this module the fused head (`head.py`) runs, after the LM head GEMM,
six launches: `local_pick`, a copy of its words into the all-gather's buffer,
the all-gather, `verify`, the runner's draft counts and `post_update`. Here:

* `_pick_push_kernel` (one program per row and column split, `row_splits`)
  reduces its columns to ONE 8-byte word and stores it straight into every TP
  rank's mailbox (a write-through store to a peer);
* `_final_kernel` (one program per request) polls its mailbox for the words of
  its rows, reduces them across ranks and splits, verifies the drafts as
  `_verify_kernel`, and also does the draft counts and the runner's
  `post_update` for its request (the model runner skips its own).

The word (greedy rows and plain temperature rows; top-p rows take the stock
path)::

    bits 49..63  tag of the launch (1..0x7fff, host counter; consumed words
                 are cleared, so a row left inactive for a full tag period
                 cannot match a later launch's tag)
    bits 17..48  order key of the candidate's fp32 value (larger value = larger
                 key; -0 counted as +0): the logit for a greedy row, the Gumbel
                 score `logit / T + noise` (vLLM's noise) for a temperature row
    bits 0..16   0x1ffff - token id

so the larger word is the better candidate and ties go to the LOWER token id:
the same rule as `torch.argmax` / vLLM's greedy argmax and as `local_pick` +
`verify` (lowest id of the largest logit; NaN counted as -inf). Max over
(split, rank) of the words equals the max over the vocabulary because a max
decomposes over shards.

All programs of both kernels run once per launch on every rank in the same
order; a rank cannot write the next launch's words before every peer read this
launch's, because the next forward needs a collective with every rank. The poll
is bounded: a launch that never gets its words sets `error` and returns token
0 for that row, so the GPU cannot hang forever or emit an out-of-range id.

The mailbox protocol is the one of `draft_head.py`.
"""

from typing import cast

import torch
import torch.distributed as dist

from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS
from vllm.models.deepseek_v41.amd.mono.common.waits import (
    WAIT_ERR_LM_HEAD_POLL,
    wait_error_name,
)
from vllm.models.deepseek_v41.amd.mono.draft_head import MAX_PEERS, push_to_peers
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _log1p_neg_stable,
    murmur3_uniform32,
    spec_step_seed,
    tl_rand32,
)

# Peers across PCIe (128 CTAs): the stores to them, not the scan of the shard,
# set the time of a launch, so its programs read more columns each.
_FEW_STORES = BLOCKS < 256
ROWCAP = 192 if _FEW_STORES else 48  # logits rows at most (head.MAX_ROWS)
BLOCK = 4096 if _FEW_STORES else 1024  # columns a program reads at a time
_PROGRAMS = 128  # of a launch to aim for, where the stores are few
_MAX_POLLS = 1 << 22
_NEG_INF = tl.constexpr(float("-inf"))
_TAG_MASK = 0x7FFF


def row_splits(rows: int, local_cols: int) -> tuple[int, int]:
    """(splits of a row, columns of a split) for a launch of `rows` rows: one
    block, or (`_FEW_STORES`) a power of two of them, more for more rows."""
    blocks = triton.cdiv(local_cols, BLOCK)
    if not _FEW_STORES:
        return blocks, BLOCK
    per = triton.cdiv(blocks, max(1, _PROGRAMS // rows))
    per = min(triton.next_power_of_2(per), blocks)
    return triton.cdiv(blocks, per), per * BLOCK


def warm_rows(local_cols: int, least: int) -> list[int]:
    """Row counts from `least` that cover every split count of `row_splits`."""
    seen: dict[int, int] = {}
    for rows in range(least, max(least, ROWCAP) + 1):
        seen.setdefault(row_splits(rows, local_cols)[0], rows)
    return [r for r in seen.values() if r <= ROWCAP]


def supported(tp: int) -> bool:
    return 2 <= tp <= MAX_PEERS


@triton.jit
def _poll_load(at):
    """One read of polled mailbox words that a peer GPU may write at any time.
    A `.cv`/`.cg` load (volatile or not) can keep returning the value of the
    first read; a system-scope atomic read does not."""
    return tl.atomic_add(at, tl.zeros(at.shape, tl.int64), sem="relaxed", scope="sys")


@triton.jit
def _f32_key(x):
    """Order-preserving 32-bit key of an fp32 (-0 counted as +0), as int64."""
    bits = x.to(tl.int32, bitcast=True)
    bits = tl.where(bits == -2147483648, 0, bits)
    u = bits ^ ((bits >> 31) | -2147483648)
    return u.to(tl.int64) & 0xFFFFFFFF


@triton.jit(do_not_specialize=["vocab_start", "n_valid", "tag", "rank"])
def _pick_push_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    temperature_ptr,
    seed_ptr,
    logits_indices_ptr,
    positions_ptr,
    stop_ids_ptr,
    stop_stride,
    num_stop_ptr,
    min_lens_ptr,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,  # fmt: skip
    vocab_start,
    n_valid,
    tag,
    rank,
    SPLITS: tl.constexpr,
    SPLIT_COLS: tl.constexpr,
    BLOCK: tl.constexpr,
    SAMPLE: tl.constexpr,
    STOP_N: tl.constexpr,
    TP: tl.constexpr,
    ROWS_CAP: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    req_state = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    temp = tl.load(temperature_ptr + req_state).to(tl.float32)
    seed = tl.load(seed_ptr + req_state)
    pos = tl.load(positions_ptr + tl.load(logits_indices_ptr + row))
    row_ptr = logits_ptr + row.to(tl.int64) * logits_stride
    col0 = split * SPLIT_COLS
    if STOP_N > 0:
        num_stop = tl.load(num_stop_ptr + req_state)
        min_len = tl.load(min_lens_ptr + req_state)
        on = (num_stop > 0) & (pos + 1 < min_len)
        sidx = tl.arange(0, STOP_N)
        sids = tl.load(
            stop_ids_ptr + req_state * stop_stride + sidx,
            mask=(sidx < num_stop) & on,
            other=-1,
        )

    best_l = tl.full((), _NEG_INF, tl.float32)
    best_i = tl.full((), 0, tl.int32) + vocab_start + col0
    rr = tl.arange(0, 1)
    cand_s = tl.full((1,), _NEG_INF, tl.float32)
    cand_i = tl.zeros((1,), tl.int32) + vocab_start + col0

    for start in range(col0, tl.minimum(col0 + SPLIT_COLS, n_valid), BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = (offs < n_valid) & (offs < col0 + SPLIT_COLS)
        lg = tl.load(row_ptr + offs, mask=mask, other=_NEG_INF).to(tl.float32)
        lg = tl.where(lg != lg, _NEG_INF, lg)
        if STOP_N > 0:
            hit = tl.sum(
                ((vocab_start + offs)[:, None] == sids[None, :]).to(tl.int32), axis=1
            )
            lg = tl.where(hit > 0, _NEG_INF, lg)
        # Greedy candidate: strict > keeps the earlier (lower) id on ties.
        bmax = tl.max(lg, axis=0)
        bidx = tl.argmax(lg, axis=0)
        upd = bmax > best_l
        best_l = tl.where(upd, bmax, best_l)
        best_i = tl.where(upd, vocab_start + start + bidx, best_i)
        if SAMPLE:
            gid = vocab_start + offs
            z = tl.where(temp != 1.0, lg / temp, lg)
            seeds = spec_step_seed(seed, rr)
            u = murmur3_uniform32(seeds[:, None], pos, gid[None, :])
            noise = -tl.log(-_log1p_neg_stable(u))
            score = z[None, :] + noise
            score = tl.where(mask[None, :], score, _NEG_INF)
            smax = tl.max(score, axis=1)
            sidx2 = tl.argmax(score, axis=1)
            sup = smax > cand_s
            cand_s = tl.where(sup, smax, cand_s)
            cand_i = tl.where(sup, vocab_start + start + sidx2, cand_i)

    val = best_l
    idv = best_i
    if SAMPLE:
        hot = temp != 0.0
        val = tl.where(hot, tl.sum(cand_s, axis=0), best_l)
        idv = tl.where(hot, tl.sum(cand_i, axis=0), best_i)
    packed = (
        (tag.to(tl.int64) << 49)
        | (_f32_key(val) << 17)
        | (0x1FFFF - (idv & 0x1FFFF)).to(tl.int64)
    )
    one = tl.arange(0, 1)
    slot = ((rank * ROWS_CAP + row) * SPLITS + split).to(tl.int64) + one
    push_to_peers(
        p0, p1, p2, p3, p4, p5, p6, p7, TP, slot,
        tl.zeros((1,), tl.int64) + packed, one >= 0,
    )  # fmt: skip


@triton.jit(do_not_specialize=["tag", "num_bonus"])
def _final_kernel(
    mail_ptr,
    err_ptr,
    tag,
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    num_rejected_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    expanded_local_pos_ptr,
    logits_indices_ptr,
    input_ids_ptr,
    positions_ptr,
    seq_lens_ptr,
    prefill_len_ptr,
    seed_ptr,
    rates_ptr,
    num_computed_ptr,
    last_sampled_ptr,
    bin_counts_ptr,
    bin_stride,
    query_start_loc_ptr,
    all_token_ids_ptr,
    all_stride,
    total_len_ptr,
    draft_tokens_ptr,
    draft_stride,
    drafted_ptr,
    verified_ptr,
    num_bonus,
    S: tl.constexpr,
    TPS: tl.constexpr,
    TP: tl.constexpr,
    QP: tl.constexpr,
    ROWS_CAP: tl.constexpr,
    SYNTHETIC: tl.constexpr,
    POST: tl.constexpr,
    BINS: tl.constexpr,
    COUNTS: tl.constexpr,
    NUM_DRAFT: tl.constexpr,
    DBLOCK: tl.constexpr,
    MAX_POLLS: tl.constexpr,
    ERR_CODE: tl.constexpr,
):
    req = tl.program_id(0)
    req_state = tl.load(idx_mapping_ptr + req).to(tl.int64)
    start = tl.load(cu_num_logits_ptr + req)
    end = tl.load(cu_num_logits_ptr + req + 1)
    n = end - start
    seq_len = tl.load(seq_lens_ptr + req)
    prefill_len = tl.load(prefill_len_ptr + req_state)
    seed = tl.load(seed_ptr + req_state)

    q = tl.arange(0, QP)
    qm = q < n
    chunked = seq_len < prefill_len

    # ---- operands of the verify loop that do not depend on the picks: loaded
    # (and the synthetic draws made) BEFORE the poll, overlapping the peers' wait
    cur = start + tl.where(qm, q, 0)
    hn = q < n - 1  # row q has a next row (its draft)
    nrow = start + q + 1
    nxt = tl.load(logits_indices_ptr + nrow, mask=hn, other=0)
    draft_q = tl.load(input_ids_ptr + nxt, mask=hn, other=0).to(tl.int64)
    npos = tl.load(positions_ptr + nxt, mask=hn, other=0)
    nlocal = tl.load(expanded_local_pos_ptr + nrow, mask=hn, other=0)
    placeholder = (nlocal > 0) & (npos - nlocal < prefill_len)
    if SYNTHETIC:
        pos_q = tl.load(
            positions_ptr + tl.load(logits_indices_ptr + cur, mask=qm, other=0),
            mask=qm,
            other=0,
        )
        u = tl_rand32(seed, pos_q, includes_zero=False)
        rate = tl.load(rates_ptr + q, mask=hn, other=0.0)
        ok_q = (u < rate) & ~placeholder
    else:
        ok_q = ~placeholder

    # ---- the picks of all rows of the request, from the mailbox
    rowv = cur  # unmasked polled loads (a masked load may lose `volatile`)
    j = tl.arange(0, TPS)[None, :]
    jm = j < TP * S
    jc = tl.where(jm, j, 0)
    mk = qm[:, None] & jm
    at = mail_ptr + ((jc // S) * ROWS_CAP + rowv[:, None]) * S + (jc % S)
    tag64 = tag.to(tl.int64)
    fill = tag64 << 49
    # first read: a plain bypassing load (may be stale: then the poll below sees
    # the missing words); a word with the current tag is complete and valid
    got = tl.where(mk, tl.load(at, cache_modifier=".cv"), fill)
    pending = tl.sum((((got >> 49) & 0x7FFF) != tag64).to(tl.int32))
    polls = 0
    while (pending > 0) & (polls < MAX_POLLS):
        got = tl.where(mk, _poll_load(at), fill)
        pending = tl.sum((((got >> 49) & 0x7FFF) != tag64).to(tl.int32))
        polls += 1
    if pending > 0:
        tl.store(err_ptr, ERR_CODE)
    # Clear the consumed words so a row that is inactive for a full tag period
    # cannot leave an old word with the next period's tag in the mailbox.
    tl.store(at, 0, mask=mk)
    # A row whose words never arrived must not use stale or zero payloads as a
    # token id: return token 0 for that row so verify/POST stay in range. Token 0
    # is a real token: only the caller's assert on the error word keeps it from
    # being served.
    bad_row = (~qm) | (
        tl.sum((((got >> 49) & 0x7FFF) != tag64).to(tl.int32), axis=1) > 0
    )
    win = tl.max(got & ((1 << 49) - 1), axis=1)
    pick = tl.where(bad_row, 0, 0x1FFFF - (win & 0x1FFFF))

    # ---- verify the drafts (as _verify_kernel), and post_update's work
    if POST:
        total_len = tl.load(total_len_ptr + req_state)
    accepted = tl.zeros((), tl.int32)
    verifying = tl.full((), 1, tl.int32)
    last_tok = tl.zeros((), tl.int64)
    for i in range(0, n):
        if verifying != 0:
            out = tl.sum(tl.where(q == i, pick, 0), axis=0).to(tl.int64)
            if i < n - 1:
                draft = tl.sum(tl.where(q == i, draft_q, 0), axis=0)
                ok = tl.sum(tl.where(q == i, ok_q.to(tl.int32), 0), axis=0) != 0
                if SYNTHETIC:  # noqa: SIM108
                    acc = ok
                else:
                    acc = (draft == out) & ok
                out = tl.where(acc, draft, out)
                accepted += acc.to(tl.int32)
                verifying = acc.to(tl.int32)
            tl.store(sampled_ptr + req * sampled_stride + i, out)
            if POST:  # noqa: SIM102
                if (req_state >= 0) & (~chunked):
                    tl.store(
                        all_token_ids_ptr + req_state * all_stride + total_len + i, out
                    )
                    if BINS:
                        token_ptr = bin_counts_ptr + req_state * bin_stride + out
                        count = tl.load(token_ptr)
                        tl.store(token_ptr, count + 1)
                    last_tok = out
    num_sampled = tl.where(chunked, 0, accepted + 1)
    num_rejected = tl.where(chunked, 0, n - (accepted + 1))
    tl.store(num_sampled_ptr + req, num_sampled)
    tl.store(num_rejected_ptr + req, num_rejected)

    if COUNTS:
        cols = tl.arange(0, DBLOCK)
        toks = tl.load(
            draft_tokens_ptr + req_state * draft_stride + cols,
            mask=cols < NUM_DRAFT,
            other=-1,
        )
        drafted = tl.sum((toks != -1).to(tl.int64), axis=0)
        in_forward = n.to(tl.int64) - num_bonus
        tl.store(drafted_ptr + req, drafted)
        tl.store(verified_ptr + req, tl.minimum(in_forward, drafted))

    if POST:  # noqa: SIM102
        if req_state >= 0:
            if num_sampled > 0:
                tl.store(last_sampled_ptr + req_state, last_tok)
                tl.store(total_len_ptr + req_state, total_len + num_sampled)
            qs = tl.load(query_start_loc_ptr + req)
            qe = tl.load(query_start_loc_ptr + req + 1)
            delta = (qe - qs) - num_rejected
            if delta != 0:
                num_computed = tl.load(num_computed_ptr + req_state)
                tl.store(num_computed_ptr + req_state, num_computed + delta)


class MergedHead:
    """Mailbox + launch counter of the merged head tail. One per process,
    built at the same point on every TP rank (collective handshake)."""

    def __init__(self, group, rank: int, tp: int, device, local_cols: int) -> None:
        from vllm.models.deepseek_v41.amd.mono.common.peer_memory import (
            PeerBuffer,
            tp_agree,
        )

        assert supported(tp), tp
        self.tp, self.rank, self.device = tp, rank, device
        self.group = group
        self._warm: set = set()
        self.local_cols = local_cols
        words = tp * ROWCAP * triton.cdiv(local_cols, BLOCK)
        self.peer = PeerBuffer(words * 8, group, rank, tp, device)
        self.mail = cast(torch.Tensor, self.peer.bytes).view(torch.int64)
        self.addresses = (self.peer.addresses.tolist() + [0] * MAX_PEERS)[:MAX_PEERS]
        self.mail.zero_()
        self.error = torch.zeros(1, dtype=torch.int32, device=device)
        self.tag = 0
        torch.accelerator.synchronize()
        tp_agree(True, group)

    def _launch(self, kernel, grid, args, kwargs, compile_only: bool = False) -> None:
        """Launch `kernel`. The first launch of each specialization compiles it
        on every rank, then the ranks meet on the CPU group, so JIT time skew
        between ranks never eats the bounded poll of a peer."""
        key = (kernel, tuple(sorted(kwargs.items())))
        warmup = getattr(kernel, "warmup", None)  # not in the Triton interpreter
        if key not in self._warm and warmup is not None:
            self._warm.add(key)
            warmup(*args, grid=grid, **kwargs)
            if self.group is not None:
                dist.barrier(group=self.group)
        if not compile_only:
            if kernel is _final_kernel:
                self.error.zero_()
            kernel[grid](*args, **kwargs)
            if kernel is _final_kernel:
                self.check_error()

    def check_error(self) -> None:
        """Report a timed-out mailbox poll asynchronously; no host wait."""
        torch._assert_async(
            self.error[0] == 0,
            "DSv4.1 mono fused LM head: "
            f"{wait_error_name(WAIT_ERR_LM_HEAD_POLL)} timed out "
            f"(error code {WAIT_ERR_LM_HEAD_POLL})",
        )

    def next_tag(self) -> int:
        self.tag = self.tag % _TAG_MASK + 1
        return self.tag

    def pick_push(
        self, logits, expanded_idx_mapping, temperature, seeds, logits_indices,
        positions, vocab_start, n_valid, sample, stop, tag, compile_only=False,
    ) -> None:  # fmt: skip
        from vllm.models.deepseek_v41.amd.mono.lm_head import kernels as K

        rows = logits.shape[0]
        assert rows <= ROWCAP and logits.shape[1] == self.local_cols
        splits, cols = row_splits(rows, self.local_cols)
        self._launch(
            _pick_push_kernel,
            (rows, splits),
            (
                logits,
                logits.stride(0),
                expanded_idx_mapping,
                temperature,
                seeds,
                logits_indices,
                positions,
                *(stop or K._NO_STOP).args(logits.device),
                *self.addresses,
                vocab_start,
                n_valid,
                tag,
                self.rank,
            ),
            dict(
                SPLITS=splits,
                SPLIT_COLS=cols,
                BLOCK=BLOCK,
                SAMPLE=sample,
                STOP_N=(stop or K._NO_STOP).width,
                TP=self.tp,
                ROWS_CAP=ROWCAP,
                num_warps=8 if _FEW_STORES else 4,
            ),
            compile_only,
        )

    def final(
        self, tag, rows, sampled, num_sampled, num_rejected, cu_num_logits, idx_mapping,
        expanded_local_pos, logits_indices, input_ids, positions, seq_lens,
        prefill_len, seeds, rates, post, counts, compile_only=False,
    ) -> None:  # fmt: skip
        """rows: the logits rows of the `pick_push` with this tag.
        post: None or (num_computed, last_sampled, bin_counts|None,
        query_start_loc, all_token_ids, total_len); counts: None or (draft_tokens,
        drafted, verified, num_bonus)."""
        num_reqs = idx_mapping.shape[0]
        splits, _ = row_splits(rows, self.local_cols)
        dummy = seeds
        if post is not None:
            nc, ls, bins, qsl, ati, tl_ = post
        else:
            nc = ls = bins = qsl = ati = tl_ = None
        if counts is not None:
            dt, drafted, verified, nb = counts
        else:
            dt = drafted = verified = None
            nb = 0
        num_draft = dt.shape[1] if dt is not None else 1
        self._launch(
            _final_kernel,
            (num_reqs,),
            (
                self.mail,
                self.error,
                tag,
                sampled,
                sampled.stride(0),
                num_sampled,
                num_rejected,
                cu_num_logits,
                idx_mapping,
                expanded_local_pos,
                logits_indices,
                input_ids,
                positions,
                seq_lens,
                prefill_len,
                seeds,
                rates if rates is not None else dummy,
                nc if nc is not None else dummy,
                ls if ls is not None else dummy,
                bins if bins is not None else dummy,
                bins.stride(0) if bins is not None else 0,
                qsl if qsl is not None else dummy,
                ati if ati is not None else dummy,
                ati.stride(0) if ati is not None else 0,
                tl_ if tl_ is not None else dummy,
                dt if dt is not None else dummy,
                dt.stride(0) if dt is not None else 0,
                drafted if drafted is not None else dummy,
                verified if verified is not None else dummy,
                nb,
            ),
            dict(
                S=splits,
                TPS=triton.next_power_of_2(self.tp * splits),
                TP=self.tp,
                QP=triton.next_power_of_2(sampled.shape[1]),
                ROWS_CAP=ROWCAP,
                SYNTHETIC=rates is not None,
                POST=post is not None,
                BINS=bins is not None,
                COUNTS=counts is not None,
                NUM_DRAFT=num_draft,
                DBLOCK=triton.next_power_of_2(num_draft),
                MAX_POLLS=_MAX_POLLS,
                ERR_CODE=WAIT_ERR_LM_HEAD_POLL,
                num_warps=1,
            ),
            compile_only,
        )

    def close(self) -> None:
        self.peer.close()
