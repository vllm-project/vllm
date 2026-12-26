# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph capture of the TP8 verifier only, with fresh metadata on replay."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _stage_verify_inputs(
    head,
    ids,
    pos,
    idx,
    seed,
    rates,
    out_head,
    out_ids,
    out_pos,
    out_idx,
    out_seed,
    out_rates,
    CAPACITY: tl.constexpr,
    REQS: tl.constexpr,
    STEPS: tl.constexpr,
):
    # CTA zero stages metadata, including the rotating UVA seed buffer.
    # Each request contributes STEPS rows of 20480 elements, five head CTAs each.
    pid = tl.program_id(0)
    if pid == 0:
        n = (tl.num_programs(0) - 1) // (5 * STEPS)
        rows = STEPS * n
        s = tl.arange(0, REQS)
        v = tl.load(seed + s, mask=s < CAPACITY, other=0)
        r = tl.arange(0, 8 * REQS)
        tl.store(out_ids + r, tl.load(ids + r, mask=r < rows, other=0), mask=r < rows)
        tl.store(out_pos + r, tl.load(pos + r, mask=r < rows, other=0), mask=r < rows)
        tl.store(out_idx + s, tl.load(idx + s, mask=s < n, other=0), mask=s < n)
        if rates is not None:
            k = tl.arange(0, 8)
            m = k < STEPS - 1
            tl.store(out_rates + k, tl.load(rates + k, mask=m, other=0), mask=m)
        tl.store(out_seed + s, v, mask=s < CAPACITY)
    else:
        col = (pid - 1) * 4096 + tl.arange(0, 4096)
        tl.store(out_head + col, tl.load(head + col))


class VerifyGraph:
    """One uniform width, one TP8 cache, serial invocation on runner stream."""

    _stage = None

    def __init__(self, verifier, n, capacity, stream, mode):
        k = verifier.k
        assert 1 <= n <= verifier.max_reqs and n <= capacity <= len(verifier.full)
        r = n * (k + 1)
        dev = verifier.device
        self.mode = mode
        self.verifier = verifier
        self.n = n
        with torch.cuda.stream(stream):
            idx = torch.arange(n, dtype=torch.int64, device=dev)
            self.head = verifier.head[:r]
            self.ids = torch.zeros(r, dtype=torch.int32, device=dev)
            self.pos = torch.arange(r, dtype=torch.int64, device=dev)
            self.idx = idx
            self.seed = torch.zeros(capacity, dtype=torch.int64, device=dev)
            self.rates = torch.ones(k, dtype=torch.float32, device=dev)
            self.cu = torch.arange(n + 1, dtype=torch.int32, device=dev) * (k + 1)
            self.steps = torch.arange(k + 1, dtype=torch.int32, device=dev).repeat(n)
            self.temp = torch.ones(capacity, dtype=torch.float32, device=dev)

            def invoke():
                reqs = idx[:, None].expand(n, k + 1).contiguous().view(-1)
                return verifier.verify(
                    self.head,
                    self.ids,
                    self.cu,
                    self.pos,
                    idx,
                    reqs,
                    self.steps,
                    self.temp,
                    self.seed,
                    block=mode == "block",
                    rates=self.rates if mode == "synthetic" else None,
                )

            for _ in range(3):
                invoke()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, pool=verifier.pool, stream=stream):
                self.outputs = invoke()

            if n >= 8 and capacity <= verifier.max_reqs:
                # Match the direct Triton launch in engram_pool/rdma.py. Compile
                # after capture, with the graph buffers as aligned type examples.
                dst = (self.head, self.ids, self.pos, self.idx, self.seed, self.rates)
                self._capacity = (int(capacity), verifier.max_reqs, k + 1)
                self._grid = 1 + 5 * r
                self._dst = dst
                compiled = _stage_verify_inputs.warmup(
                    *dst[:5],
                    self.rates if mode == "synthetic" else None,
                    *dst,
                    *self._capacity,
                    grid=(self._grid,),
                    num_warps=4,
                )
                compiled._init_handles()
                self._stage = compiled

    def run(self, head, ids, pos, idx, seed, rates):
        if (self.mode == "synthetic") != (rates is not None):
            raise ValueError("Mismatched verification mode")
        pairs = (
            (self.head, head),
            (self.ids, ids),
            (self.pos, pos),
            (self.idx, idx),
            (self.seed, seed),
            (self.rates, rates),
        )
        stage = self._stage
        for dst, src in pairs:
            if src is None and dst is self.rates:
                continue
            if dst.shape != src.shape or dst.device != src.device:
                raise ValueError("Wrong staged metadata shape or device")
            if stage is not None:
                if src.dtype != dst.dtype or not src.is_contiguous() or src.is_neg():
                    stage = None
                    continue
                if src.data_ptr() % 16:
                    stage = None
        device = self.head.device.index
        if (
            stage is not None
            and device == torch.cuda.current_device()
            and not torch.cuda.is_current_stream_capturing()
        ):
            # Never retain a source pointer or stream. In particular the seed
            # is a different CUDA view of pinned host storage on each replay.
            stage.run(
                self._grid,
                1,
                1,
                torch._C._cuda_getCurrentRawStream(device),
                stage.function,
                stage.packed_metadata,
                None,
                None,
                None,
                head,
                ids,
                pos,
                idx,
                seed,
                rates,
                *self._dst,
                *self._capacity,
            )
        else:
            for dst, src in pairs:
                if src is not None:
                    dst.copy_(src, non_blocking=True)
        self.graph.replay()
        # Request state updates can consume previous outputs asynchronously.
        return tuple(t.clone() for t in self.outputs)
