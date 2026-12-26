# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _write_owner(src, slots, local, peer, K: tl.constexpr, RANK: tl.constexpr):
    # All addresses below are in two-BF16 words. The rank pair jointly owns
    # 40960 vocab columns. Preserve exact 8192-wide verifier reductions.
    tile = tl.program_id(0)
    row = tl.program_id(1)
    slot = tl.load(slots + row).to(tl.int64)
    if slot >= 0:
        col = tile * 256 + tl.arange(0, 256)
        value = tl.load(src + row * 10240 + col)
        value = tl.where(value == -2147483648, 0, value)
        dst = (slot * K + row % K) * 81920 + RANK * 10240 + col
        if RANK % 2:
            if tile < 8:
                tl.store(peer + dst, value)
            else:
                tl.store(local + dst, value)
        else:
            tl.store(local + dst, value)


class Owners:
    """Replicated backing tensor. Only owner columns are authoritative until restore."""

    def __init__(self, writer, widths):
        self.capturing = False
        self.widths = frozenset(widths)
        self.full = writer.values
        self.rank = writer.rank
        self.k = writer.k
        self.graph_tokens = frozenset(n * self.k for n in widths)
        self.sync, self.mc = writer.sync, writer.mc
        cache = self.full
        cap, k, v = cache.shape
        assert 1 <= cap <= 16 and k == 7 and v == 163840 and self.mc
        self.remote = self.sync.get_buffer(
            self.rank ^ 1, tuple(cache.shape), torch.bfloat16
        )
        self.sync.barrier(channel=0)
        self.base = self.rank // 2 * 40960 + (self.rank % 2) * 24576
        self.width = 16384 if self.rank % 2 else 24576
        self.staging = torch.empty(
            (cap, k, self.width // 2), dtype=torch.int32, device=cache.device
        )
        self.dirty = False
        from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.publication import (
            compile_restore,
        )

        self._restore = compile_restore(self.rank, 1, self.full.device)

    def publish(self, x, slots):
        assert (
            x.is_contiguous()
            and x.shape == (slots.numel(), 20480)
            and x.dtype == torch.bfloat16
        )
        assert (
            slots.is_contiguous()
            and slots.ndim == 2
            and slots.shape[1] == self.k
            and slots.dtype == torch.int64
        )
        self.sync.barrier(channel=0)
        _write_owner[(40, len(x))](
            x.view(torch.int32),
            slots,
            self.full.view(torch.int32),
            self.remote.view(torch.int32),
            K=self.k,
            RANK=self.rank,
        )
        self.sync.barrier(channel=0)

    def after_replay(self):
        # Host hook for every potentially sharded draft graph invocation.
        # Python inside publish() runs at capture time only.
        self.dirty = True

    def restore_fast(self, ctas):
        if self.dirty:
            assert ctas == 1
            op = self._restore
            # Stage to disjoint storage before multicast to avoid any reads
            # through the unicast alias while the multicast alias is written.
            src = self.full[:, :, self.base : self.base + self.width].view(torch.int32)
            self.staging.copy_(src)
            self.sync.barrier(channel=0)
            op(self.staging.view(-1, self.width // 2), self.mc)
            self.sync.barrier(channel=0)
            self.dirty = False
