"""Sparse MTP draft head with a static vocabulary and low-rank dynamic selection.

Each vocabulary slice contributes its highest-scoring token under a rank-r
approximation of the BF16 head. The drafter scores those tokens and the static
vocabulary with the checkpoint weights and FP32 accumulation. The target
verifies the selected token. See vLLM PR #59740 for the vocabulary design.

Q38_SPH_FACTORS selects the calibrated projection and static vocabulary.
Without this file the scorer derives its basis from the head weights and
selects candidates from the dynamic slices alone.
"""

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _sph_dynamic_kernel(
    z_ptr,
    h_ptr,
    u_ptr,
    w_ptr,
    best_val_ptr,
    best_tok_ptr,
    M,
    vocab,
    stride_z,
    stride_h,
    stride_u,
    stride_w,
    stride_best,
    R: tl.constexpr,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    SUB: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    mm = tl.arange(0, M_PAD)
    live_m = mm < M
    r = tl.arange(0, R)
    zt = tl.load(
        z_ptr + mm[None, :] * stride_z + r[:, None], mask=live_m[None, :], other=0.0
    )  # [R, M_PAD]
    best_v = tl.full((M_PAD,), -float("inf"), dtype=tl.float32)
    best_i = tl.zeros((M_PAD,), dtype=tl.int32)
    for s0 in range(0, CHUNK, SUB):
        rows = pid * CHUNK + s0 + tl.arange(0, SUB)
        live = rows < vocab
        u = tl.load(
            u_ptr + rows[:, None].to(tl.int64) * stride_u + r[None, :],
            mask=live[:, None],
            other=0.0,
        )
        s = tl.dot(u, zt)  # [SUB, M_PAD]
        s = tl.where(live[:, None], s, -float("inf"))
        v = tl.max(s, axis=0)
        i = tl.argmax(s, axis=0) + pid * CHUNK + s0
        take = v > best_v
        best_i = tl.where(take, i, best_i)
        best_v = tl.where(take, v, best_v)
    # exact BF16 logit of each row's best approximate token
    acc = tl.zeros((M_PAD,), dtype=tl.float32)
    for d0 in range(0, D, BLOCK_D):
        dd = d0 + tl.arange(0, BLOCK_D)
        wr = tl.load(
            w_ptr + best_i[:, None].to(tl.int64) * stride_w + dd[None, :],
            mask=live_m[:, None],
            other=0.0,
        )
        hr = tl.load(
            h_ptr + mm[:, None] * stride_h + dd[None, :],
            mask=live_m[:, None],
            other=0.0,
        )
        acc += tl.sum(wr.to(tl.float32) * hr.to(tl.float32), axis=1)
    tl.store(best_val_ptr + mm * stride_best + pid, acc, mask=live_m)
    tl.store(best_tok_ptr + mm * stride_best + pid, best_i, mask=live_m)


@triton.jit
def _sph_static_kernel(
    h_ptr,
    ws_ptr,
    ids_ptr,
    best_val_ptr,
    best_tok_ptr,
    M,
    num_static,
    col0,
    stride_h,
    stride_ws,
    stride_best,
    D: tl.constexpr,
    SB: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_D: tl.constexpr,
    all_ptr=None,
    stride_all=0,
    STORE_ALL: tl.constexpr = False,  # q38 r19 lever 2b: every static token's logit
):
    pid = tl.program_id(0)
    mm = tl.arange(0, M_PAD)
    live_m = mm < M
    rows = pid * SB + tl.arange(0, SB)
    live = rows < num_static
    acc = tl.zeros((SB, M_PAD), dtype=tl.float32)
    for d0 in range(0, D, BLOCK_D):
        dd = d0 + tl.arange(0, BLOCK_D)
        ws = tl.load(
            ws_ptr + rows[:, None].to(tl.int64) * stride_ws + dd[None, :],
            mask=live[:, None],
            other=0.0,
        )
        ht = tl.load(
            h_ptr + mm[None, :] * stride_h + dd[:, None],
            mask=live_m[None, :],
            other=0.0,
        )  # [BLOCK_D, M_PAD]
        acc = tl.dot(ws, ht, acc=acc)
    acc = tl.where(live[:, None], acc, -float("inf"))
    if STORE_ALL:
        tl.store(
            all_ptr + mm[None, :] * stride_all + rows[:, None],
            acc,
            mask=live[:, None] & live_m[None, :],
        )
    v = tl.max(acc, axis=0)
    i = tl.argmax(acc, axis=0) + pid * SB
    tok = tl.load(ids_ptr + i, mask=live_m, other=0)
    tl.store(best_val_ptr + mm * stride_best + col0 + pid, v, mask=live_m)
    tl.store(best_tok_ptr + mm * stride_best + col0 + pid, tok, mask=live_m)


class SparseDraftHead:
    """Static token list + rank-r scorer with exact BF16 rerank over a (vocab, hidden)
    BF16 lm_head weight.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        rank: int = 64,
        chunk: int = 512,
        cand: int = 1,
        block_d: int = 256,
        max_rows: int = 256,
        factors: str | None = None,
    ):
        assert weight.dtype == torch.bfloat16 and weight.dim() == 2
        assert cand == 1, "one candidate per slice (round-18 v2)"
        self.w = weight  # the checkpoint's BF16 head (shared, not copied)
        self.vocab, self.hidden = weight.shape
        self.chunk, self.cand, self.block_d, self.max_rows = (
            chunk,
            cand,
            block_d,
            max_rows,
        )
        factors = factors or os.environ.get("Q38_SPH_FACTORS", "")
        dev = weight.device
        with torch.no_grad():
            if factors:
                f = torch.load(factors, map_location="cpu")
                p = f["P"].to(dev).float()
                self.v = f["V"].to(dev).to(torch.bfloat16).contiguous()
                ids = f["static"].to(dev).to(torch.int32).contiguous()
                self.meta = f.get("meta", {})
            else:
                gram = torch.zeros(
                    self.hidden, self.hidden, dtype=torch.float32, device=dev
                )
                for i in range(0, self.vocab, 32768):
                    blk = weight[i : i + 32768].float()
                    gram += blk.t() @ blk
                _, evecs = torch.linalg.eigh(gram)
                p = evecs[:, -rank:].flip(1).contiguous()
                self.v = p.to(torch.bfloat16)
                ids = torch.zeros(0, dtype=torch.int32, device=dev)
                self.meta = dict(rank=rank, static=0, weight_only=True)
            self.rank = p.shape[1]
            self.energy = float(
                self.meta.get("weighted_energy", float("nan"))
            )  # P52's load-time log line
            self.u = torch.empty(
                self.vocab, self.rank, dtype=torch.bfloat16, device=dev
            )
            for i in range(0, self.vocab, 32768):
                self.u[i : i + 32768] = (weight[i : i + 32768].float() @ p).to(
                    torch.bfloat16
                )
            self.ids = ids
            self.ws = weight[ids.long()].contiguous() if ids.numel() else None
        self.sub = 128 if self.rank <= 128 else 64
        self.sb = 64
        self.ndyn = triton.cdiv(self.vocab, chunk)
        self.nstat = triton.cdiv(ids.numel(), self.sb) if ids.numel() else 0
        cols = self.ndyn + self.nstat
        self.best_val = torch.empty(max_rows, cols, dtype=torch.float32, device=dev)
        self.best_tok = torch.empty(max_rows, cols, dtype=torch.int32, device=dev)
        self.mbytes = (
            self.u.numel() * 2
            + (self.ws.numel() * 2 if self.ws is not None else 0)
            + self.ndyn * self.hidden * 2
        ) / 1e6
        # q38 r19 lever 2b (top_k_logprobs): static-token map, every static token's
        # logit, int64 ids
        self.is_static = torch.zeros(self.vocab, dtype=torch.bool, device=dev)
        self.is_static[ids.long()] = True
        self.all_static = torch.empty(
            max_rows, max(1, ids.numel()), dtype=torch.float32, device=dev
        )
        self.ids64 = ids.long()

    def top_tokens(self, hidden: torch.Tensor) -> torch.Tensor:
        M = hidden.shape[0]
        if M > 64:  # large batches: 64-row groups
            return torch.cat(
                [self.top_tokens(hidden[i : i + 64]) for i in range(0, M, 64)]
            )
        m_pad = max(16, triton.next_power_of_2(M))
        h = hidden.to(torch.bfloat16).contiguous()
        z = (h @ self.v).contiguous()  # [M, r]
        bv, bt = self.best_val[:M], self.best_tok[:M]
        _sph_dynamic_kernel[(self.ndyn,)](
            z,
            h,
            self.u,
            self.w,
            bv,
            bt,
            M,
            self.vocab,
            z.stride(0),
            h.stride(0),
            self.u.stride(0),
            self.w.stride(0),
            bv.stride(0),
            R=self.rank,
            D=self.hidden,
            CHUNK=self.chunk,
            SUB=self.sub,
            M_PAD=m_pad,
            BLOCK_D=self.block_d,
            num_warps=4,
        )
        if self.nstat:
            _sph_static_kernel[(self.nstat,)](
                h,
                self.ws,
                self.ids,
                bv,
                bt,
                M,
                self.ids.numel(),
                self.ndyn,
                h.stride(0),
                self.ws.stride(0),
                bv.stride(0),
                D=self.hidden,
                SB=self.sb,
                M_PAD=m_pad,
                BLOCK_D=128,
                num_warps=4,
            )
        sel = bv.argmax(dim=1, keepdim=True)
        return bt.gather(1, sel).squeeze(1).to(torch.int64)

    def top_k_logprobs(
        self, hidden: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """q38 r19 lever 2b (dynamic draft trees): the k best tokens with approximate
        log-probabilities. Candidates: every static token (exact BF16 logits) and
        each slice's best approximate token (its exact logit; slices' bests that are
        static tokens are dropped, so no token appears twice). Log-probability =
        logit - logsumexp over the candidates, i.e. the softmax restricted to them
        (it misses the tail mass outside the candidates, so it is a slight
        over-estimate; the drafter only ranks candidate nodes with it). [M, k] int64
        tokens, fp32 log-probs.
        """
        M = hidden.shape[0]
        if M > 64:
            parts = [
                self.top_k_logprobs(hidden[i : i + 64], k) for i in range(0, M, 64)
            ]
            return torch.cat([t for t, _ in parts]), torch.cat([lp for _, lp in parts])
        m_pad = max(16, triton.next_power_of_2(M))
        h = hidden.to(torch.bfloat16).contiguous()
        z = (h @ self.v).contiguous()
        bv, bt = self.best_val[:M], self.best_tok[:M]
        _sph_dynamic_kernel[(self.ndyn,)](
            z,
            h,
            self.u,
            self.w,
            bv,
            bt,
            M,
            self.vocab,
            z.stride(0),
            h.stride(0),
            self.u.stride(0),
            self.w.stride(0),
            bv.stride(0),
            R=self.rank,
            D=self.hidden,
            CHUNK=self.chunk,
            SUB=self.sub,
            M_PAD=m_pad,
            BLOCK_D=self.block_d,
            num_warps=4,
        )
        dyn_t = bt[:, : self.ndyn].long()
        dyn_v = bv[:, : self.ndyn].masked_fill(self.is_static[dyn_t], -float("inf"))
        if self.nstat:
            sa = self.all_static[:M]
            _sph_static_kernel[(self.nstat,)](
                h,
                self.ws,
                self.ids,
                bv,
                bt,
                M,
                self.ids.numel(),
                self.ndyn,
                h.stride(0),
                self.ws.stride(0),
                bv.stride(0),
                D=self.hidden,
                SB=self.sb,
                M_PAD=m_pad,
                BLOCK_D=128,
                all_ptr=sa,
                stride_all=sa.stride(0),
                STORE_ALL=True,
                num_warps=4,
            )
            cand_v = torch.cat([dyn_v, sa], dim=1)
            cand_t = torch.cat([dyn_t, self.ids64.expand(M, -1)], dim=1)
        else:
            cand_v, cand_t = dyn_v, dyn_t
        top = cand_v.topk(k, dim=1)
        return cand_t.gather(1, top.indices), top.values - torch.logsumexp(
            cand_v, dim=1, keepdim=True
        )
