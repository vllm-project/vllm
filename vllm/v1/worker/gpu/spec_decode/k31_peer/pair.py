# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Each consumer must finish on this stream before the next call."""

import torch.distributed._symmetric_memory as symm

from vllm.models.kimi_k3.nvidia.specialized_decode.symm import peer_rendezvous

from .verifier_cuda import SHARD, TP8Verifier, tl, torch, triton


@triton.jit
def _pair(x, own, partner, ODD: tl.constexpr):
    # Each CTA copies 512 consecutive BF16 logits. No reduction or arithmetic.
    pid = tl.program_id(0)
    row = pid // 40
    tile = pid % 40
    col = tile * 256 + tl.arange(0, 256)
    word = tl.load(x + row * 10240 + col)
    word = tl.where(word == -2147483648, 0, word)
    if ODD:
        if tile < 8:
            tl.store(partner + row * 12288 + 10240 + col, word)
        else:
            tl.store(own + row * 8192 + col - 2048, word)
    else:
        tl.store(own + row * 12288 + col, word)


class PeerVerifier(TP8Verifier):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        shape = (self.max_rows * 12288,)
        self.storage = symm.empty(shape, dtype=torch.int32, device=self.device)
        self.sync = peer_rendezvous(self.storage, self.group)
        self.remote = self.sync.get_buffer(self.rank ^ 1, shape, torch.int32)
        self.init_packets()

    def localize(self, shard):
        if (
            shard.ndim != 2
            or shard.shape[1] != SHARD
            or not 1 <= len(shard) <= self.max_rows
            or shard.device != self.device
            or not shard.is_contiguous()
            or shard.dtype != torch.bfloat16
        ):
            raise ValueError(f"Expected [1..{self.max_rows},20480] contiguous BF16")
        self.sync.barrier(channel=0)
        _pair[(len(shard) * 40,)](
            shard.view(torch.int32), self.storage, self.remote, ODD=bool(self.rank % 2)
        )
        self.sync.barrier(channel=0)
        return (
            self.storage[: len(shard) * self.width // 2]
            .view(torch.bfloat16)
            .view(len(shard), self.width)
        )
