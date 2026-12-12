# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501, SIM300
"""RowPipe (topk_v2 ready queue -> sparse_mla_ts claimer, PDL): multi-GPU exactness.

RowPipe port: the publication lives in the static LR walk (k31dcpx_rp copy,
212 < T <= resident CTAs, K31_TOPK_LR on, as served at C768 B27-B53); the wide variant never
publishes. With K31_RP_TK=2 ticket launches (T > resident, C768 B54-B56) publish
from the one-body ticket kernel (k31dcpx_rpt copy); K31_RP_TK=0 checks them inert.

    torchrun --nproc-per-node 4 tests/models/kimi_k3/nvidia/specialized_decode/test_k31_rowpipe.py

Per case (DCP = world, interleave 1): the top-k ids / counts and the sparse MLA latent and
LSE of RowPipe mode 1 (ticketed, completion order) and mode 2 (fixed row map) must equal
the serial chain (mode 0, stock kernel launch) bitwise on every row, eager and in CUDA
graph replays; the RowPipe words must be clean after every call (no flag left set, no
spin timeout). Also: one DCP rank late before the top-k (each rank in turn), a kernel
between the top-k and the MLA (no PDL adjacency), DP-pad / short / select-all rows,
consecutive launches of different row counts, and rows past one resident top-k wave.
"""

import os
import sys

import torch
import torch.distributed as dist

K = 2048
RP_WORDS = 8 + 2 * 1024
TK = int(
    os.environ.get("K31_RP_TK", "0")
)  # ticket-walk mode under test (2 = publishes)


def make_case(T, ctx, seed, rank, W, dev, short=False):
    g = torch.Generator(device=dev).manual_seed(seed)  # same on every rank
    B = -(
        -T // 8
    )  # a partial last request when T is not a multiple of 8 (rows past T dropped)
    ctxs = torch.randint(max(1, ctx // 4), ctx + 1, (B,), generator=g, device=dev)
    if short:
        ctxs[: B // 4] = torch.randint(1, K + 1, (B // 4,), generator=g, device=dev)
        ctxs[B // 4] = 0  # a DP-pad request (rows of length 0)
    G = (
        (ctxs[:, None] - 7 + torch.arange(8, device=dev)[None, :])
        .clamp(min=0)
        .reshape(-1)
    )
    G = G[:T].to(torch.int32)
    L = ((G + W - 1 - rank) // W).to(torch.int32)
    Lmax = int((int(G.max()) + W - 1) // W)
    width = (Lmax + 63) // 64 * 64 + 64
    gr = torch.Generator(device=dev).manual_seed(seed * 7 + 1 + rank)
    logits = torch.randn(T, width, generator=gr, device=dev).to(torch.bfloat16)
    bs = 64
    nblk = -(-width // bs)
    bt = torch.arange(B * nblk, dtype=torch.int32, device=dev).view(B, nblk)
    req = (torch.arange(T, device=dev, dtype=torch.int32) // 8).contiguous()
    nkv = B * nblk * bs
    gq = torch.Generator(device=dev).manual_seed(seed + 11 + rank)
    q = torch.zeros(T, 128, 576, dtype=torch.bfloat16, device=dev)
    q[:, :96] = torch.randn(T, 96, 576, generator=gq, device=dev) * 0.5
    kv = (torch.randn(nkv, 576, generator=gq, device=dev) * 0.5).to(torch.float8_e4m3fn)
    return dict(
        T=T,
        G=G,
        L=L,
        logits=logits,
        bt=bt,
        bs=bs,
        req=req,
        q=q.to(torch.float8_e4m3fn),
        kv=kv,
    )


def main():
    dist.init_process_group("nccl")
    rank, W = dist.get_rank(), dist.get_world_size()
    lr = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(lr)
    dev = torch.device("cuda", lr)
    from vllm.models.kimi_k3.nvidia.dsa_kernels.dcp_exchange.ops import DcpExchange
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.sparse_mla_ts import (
        sparse_mla_decode_ts,
    )

    ex = DcpExchange(
        dist.group.WORLD,
        dev,
        cap=1024,
        cap1=1024,
        one_round_window=256,
        heads=96,
        o_dims=(),
        topk=K,
        interleave=1,
    )
    ex.set_spin_timeout(20.0)
    ext = ex.ext
    ext.set_topk_lr(
        1
    )  # the served HT static walk (K31_TOPK_LR=1)
    words = torch.zeros(RP_WORDS, dtype=torch.int32, device=dev)
    failures = []

    def run(c, mode, between=None, late=None, graph=0, tk=None):
        T = c["T"]
        tkm = (TK if mode else 0) if tk is None else tk
        ext.set_topk_rowpipe_tk(tkm)
        pub = T in PUB and (T <= 2 * sms or tkm == 2)
        out = torch.full((T, K), -7, dtype=torch.int32, device=dev)
        cnt = torch.full((T,), -7, dtype=torch.int32, device=dev)
        lat = torch.zeros(T, 128, 512, dtype=torch.bfloat16, device=dev)
        lse = torch.zeros(T, 128, dtype=torch.float32, device=dev)
        ext.set_topk_rowpipe(mode)

        def call():
            if late is not None and rank == late[0]:
                torch.cuda._sleep(late[1])
            ex.topk_v2(
                c["logits"],
                c["L"],
                c["G"],
                out,
                cnt,
                block_table=c["bt"],
                block_size=c["bs"],
                block_stride=c["bs"],
                req_of_row=c["req"],
            )
            w = int(ext.topk_v2_rp_ptr(T)) if mode else 0
            if mode:
                assert bool(w) == pub, (
                    f"RowPipe live {bool(w)} at T {T} tk {tkm} (publishing {pub})"
                )
            if between is not None:
                torch.cuda._sleep(between)
            sparse_mla_decode_ts(
                c["q"].view(torch.uint8),
                c["kv"].view(torch.uint8),
                out,
                cnt,
                lat,
                lse,
                0.0417,
                1.0,
                knobs=((0,) * 14 + (mode,)) if w else (),
                rp_words=w,
            )

        if graph:
            call()  # eager first (allocates the words; pairs top-k and MLA)
            gph = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                call()
                with torch.cuda.graph(gph, stream=s):
                    call()
            torch.cuda.synchronize()
            for _ in range(graph):
                gph.replay()
            del gph
        else:
            call()
        torch.cuda.synchronize()
        ext.set_topk_rowpipe(0)
        ext.set_topk_rowpipe_tk(0)
        ex.check()
        ext.topk_v2_rp_read(words)
        torch.cuda.synchronize()
        w = words.cpu()
        bad_words = int((w[:5] != 0).sum()) + int((w[8 + 1024 :] != 0).sum())
        return out, cnt, lat[:, :96].clone(), lse[:, :96].clone(), bad_words

    def compare(tag, a, b):
        m = torch.tensor(
            [
                int(((a[0] != b[0]).any(1) | (a[1] != b[1])).sum()),
                int(
                    (a[2].view(torch.int16) != b[2].view(torch.int16))
                    .flatten(1)
                    .any(1)
                    .sum()
                ),
                int(
                    (a[3].view(torch.int32) != b[3].view(torch.int32))
                    .flatten(1)
                    .any(1)
                    .sum()
                ),
                a[4],
            ],
            device=dev,
        )
        dist.all_reduce(m)
        ok = int(m.sum()) == 0
        if not ok:
            failures.append(
                f"{tag}: topk/latent/lse rows differ {m[:3].tolist()}, dirty words {int(m[3])}"
            )
        if rank == 0:
            print(("ok   " if ok else "FAIL ") + tag, flush=True)

    # warm the RowPipe words (first eager launch with the mode on)
    ext.set_topk_rowpipe(1)
    ext.topk_v2_rp_reset()
    ext.set_topk_rowpipe(0)
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    PUB = set(
        range(sms + 1, 2 * sms + 1)
    )  # static walk: wide grid < T <= 2 CTAs/SM resident
    if (
        TK == 2
    ):  # the ticket walk publishes too (T > resident, up to the words' 1024 rows)
        PUB |= set(range(2 * sms + 1, 1025))
    cases = [
        (216, 300_000, False),
        (352, 400_000, True),
        (384, 600_000, False),
        (400, 780_000, False),
        (416, 200_000, True),
        (424, 500_000, False),
        (432, 400_000, False),
        (440, 700_000, True),
        (448, 780_000, False),
    ]
    for i, (T, ctx, short) in enumerate(cases):
        c = make_case(T, ctx, 100 + i, rank, W, dev, short)
        base = run(c, 0)
        for mode in (1, 2):
            compare(
                f"T{T} ctx{ctx}{' short' if short else ''} mode {mode} eager",
                run(c, mode),
                base,
            )
            compare(f"T{T} mode {mode} graph x8", run(c, mode, graph=8), base)
        # a kernel between the top-k and the MLA (the MLA's PDL predecessor is not the top-k)
        compare(f"T{T} mode 1 sleep between", run(c, 1, between=2_000_000), base)
        if T in (384, 424, 440):
            for r in range(W):
                compare(
                    f"T{T} mode 1 rank {r} late", run(c, 1, late=(r, 3_000_000)), base
                )
                compare(
                    f"T{T} mode 1 rank {r} late graph x4",
                    run(c, 1, late=(r, 1_000_000), graph=4),
                    base,
                )
        del c
    # RowPipe all-R sweep (K31_RP_ALLR=1): every published row count step 8 plus non-multiples and both ends of the
    # publishing range, eager and graph, against the serial chain (mode 0 = the development branch's LR kernel + stock MLA launch)
    if os.environ.get("K31_RP_ALLR") == "1":
        allr = sorted(
            set(range(sms + 8 - sms % 8, 2 * sms + 1, 8))
            | {sms + 1, sms + 5, 351, 353, 2 * sms - 1, 2 * sms}
        )
        for i, T in enumerate(allr):
            c = make_case(
                T, 160_000 + 40_000 * (i % 5), 500 + T, rank, W, dev, short=(i % 3 == 0)
            )
            base = run(c, 0)
            compare(f"allR T{T} mode 1 eager", run(c, 1), base)
            compare(f"allR T{T} mode 1 graph x2", run(c, 1, graph=2), base)
            del c
    # RowPipe ticket all-R (K31_RP_ALLR=1, K31_RP_TK=2): every ticket row count the C768 dispatch can produce
    # (B54-B64 = 432-512 rows step 8) plus non-multiples / both ends; the one-body kernel without publication
    # (tk 1, control) and with it (tk 2), eager and graph, against the development branch's ticket kernel (mode 0, tk 0)
    if os.environ.get("K31_RP_ALLR") == "1" and TK == 2:
        allt = sorted(
            set(range(2 * sms + 8 - (2 * sms) % 8, 513, 8))
            | {2 * sms + 1, 2 * sms + 5, 433, 447, 449}
        )
        for i, T in enumerate(allt):
            c = make_case(
                T, 160_000 + 40_000 * (i % 5), 700 + T, rank, W, dev, short=(i % 3 == 0)
            )
            base = run(c, 0)
            compare(f"allT T{T} tk 1 eager", run(c, 1, tk=1), base)
            compare(f"allT T{T} tk 2 eager", run(c, 1), base)
            compare(f"allT T{T} tk 2 graph x2", run(c, 1, graph=2), base)
            del c
    # consecutive launches of different row counts (head / tail re-armed per launch)
    cs = [
        make_case(T, 250_000, 300 + T, rank, W, dev)
        for T in (352, 424, 448, 384, 432, 440)
    ]
    bases = [run(c, 0) for c in cs]
    for rep in range(3):
        for c, b in zip(cs, bases):
            compare(f"alternating T{c['T']} rep {rep}", run(c, 1), b)
    dist.barrier()
    if rank == 0:
        print(
            "ALL PASS"
            if not failures
            else f"{len(failures)} FAILURES:\n" + "\n".join(failures),
            flush=True,
        )
    dist.destroy_process_group()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
