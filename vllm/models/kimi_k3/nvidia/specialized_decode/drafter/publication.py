# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct TP8 Markov publication to a replicated, symmetric logits cache."""

from functools import cache

import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
from cutlass import Int32, Int64
from cutlass.cute.runtime import make_fake_stream

from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.comm import (
    _compile_options,
    at,
    clean,
    fake,
    launch,
    load_words,
    multicast_words,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.logits_shapes import compact_seats
from vllm.models.kimi_k3.nvidia.specialized_decode.symm import multicast_rendezvous


class Publish:
    """Publish each TP rank's disjoint BF16 vocabulary shard into all dense caches.

    A row is one draft token. Each 20,480-element shard spans 10,240 packed
    words. The slot index is shared across TP ranks, with negative padding.
    """

    def __init__(self, k, ctas):
        self.k = k
        self.ctas = ctas

    @cute.jit
    def __call__(self, x, slots, mc, rank, stream):
        launch(
            self.kernel, (x, slots, mc, rank, stream), (self.ctas, x.shape[0], 1), 256
        )

    @cute.kernel
    def kernel(self, args):
        x, slots, mc, rank = args
        tid, _, _ = cute.arch.thread_idx()
        cta, row, _ = cute.arch.block_idx()
        slot = slots[row]
        cute.arch.griddepcontrol_wait()
        if slot >= 0:
            base = (Int64(slot) * self.k + Int64(row % self.k)) * 81920 + Int64(
                rank
            ) * 10240
            for frag in range(cta * 256 + tid, 2560, self.ctas * 256):
                words = load_words(at(x, row, frag * 4), count=4, mutable=True)
                multicast_words(
                    mc + (base + Int64(frag * 4)) * 4, tuple(clean(w) for w in words)
                )
        cute.arch.griddepcontrol_launch_dependents()


@cache
def compile_pub(k, ctas, device):
    rows = cute.sym_int32()
    args = (
        fake((rows, 10240), None, torch.int32),
        fake((rows,), None, torch.int64),
        Int64(0),
        Int32(0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
    )
    with torch.accelerator.device_index(device.index):
        return cute.compile(Publish(k, ctas), *args, options=_compile_options(device))


class Publisher:
    widths = (8, 11, 12, 13, 14, 15, 16)

    def __init__(self, group, dev, k, capacity):
        assert k in (5, 7) and dist.get_world_size(group) == 8
        self.k, self.device, self.rank = k, dev, dist.get_rank(group)
        # k5 keeps the original gather/scatter fallback unless `prepare` widens it.
        if k == 5:
            self.widths = ()
        self.values = symm.empty(
            (capacity, k, 163840), dtype=torch.bfloat16, device=dev
        )
        self.sync, self.mc = multicast_rendezvous(
            self.values, group, "TP8 Markov cache"
        )
        if not self.mc:
            return
        self.values.zero_()
        self.sync.barrier(channel=0)

    def publish(self, x, slots, ctas):
        assert (
            x.shape == (slots.numel(), 20480)
            and x.is_contiguous()
            and x.dtype == torch.bfloat16
        )
        assert (
            slots.ndim == 2
            and slots.shape[1] == self.k
            and slots.dtype == torch.int64
            and slots.is_contiguous()
        )
        if (
            getattr(self, "owner", None) is not None
            and self.owner.capturing
            and slots.shape[0] in self.owner.widths
            and torch.cuda.is_current_stream_capturing()
        ):
            self.owner.publish(x, slots)
            return
        kernel = compile_pub(self.k, ctas, self.device)
        self.sync.barrier(channel=0)
        kernel(x.view(torch.int32), slots.view(-1), self.mc, self.rank)
        self.sync.barrier(channel=0)


def prepare(spec, target_model, model):
    """Set up one dense cache before graph capture. All TP ranks agree on multicast."""
    from vllm.models.kimi_k3.nvidia.model import kimi_k3_mega_moe_load_flags

    spec._markov_publisher = None
    k = spec.num_speculative_steps
    cache = spec.draft_logits
    pc = getattr(spec.vllm_config.speculative_config, "target_parallel_config", None)
    comm = getattr(model, "_drafter_comm", None)
    if (
        not Publisher.widths
        or pc is None
        or pc.tensor_parallel_size != 8
        or pc.decode_context_parallel_size != 8
        or pc.data_parallel_size not in (4, 6, 8)
        or pc.pipeline_parallel_size != 1
        or not pc.enable_expert_parallel
        or comm is None
        or comm.tp != 8
        or cache is None
        or cache.row_mapping is not None
        or k not in (5, 7)
    ):
        return
    old = cache.values
    dp, cap = pc.data_parallel_size, old.shape[0]
    if dp in (4, 8) and cap not in compact_seats(dp, k):
        return
    if (
        old.shape[1:] != (k, 163840)
        or not old.is_contiguous()
        or old.dtype != torch.bfloat16
        or torch.cuda.get_device_capability(old.device) != (10, 3)
        or not kimi_k3_mega_moe_load_flags(target_model)[0]
    ):
        return
    writer = Publisher(comm.group, old.device, k, len(old))
    if dp in (4, 8) and (cap != 16 or k == 5):
        writer.widths = tuple(range(8, cap + 1))
    if writer.mc:
        writer.values.copy_(old)
        cache.values = writer.values
        spec._markov_publisher = writer


class Restore:
    def __init__(self, rank, ctas):
        self.width = 8192 if rank % 2 else 12288
        self.base = rank // 2 * 20480 + (rank % 2) * 12288
        self.ctas = ctas

    @cute.jit
    def __call__(self, src, mc, stream):
        launch(self.kernel, (src, mc, stream), (self.ctas, src.shape[0], 1), 256)

    @cute.kernel
    def kernel(self, args):
        src, mc = args
        tid, _, _ = cute.arch.thread_idx()
        cta, row, _ = cute.arch.block_idx()
        base = Int64(row) * 81920 + Int64(self.base)
        cute.arch.griddepcontrol_wait()
        for frag in range(cta * 256 + tid, self.width // 4, self.ctas * 256):
            words = load_words(at(src, row, frag * 4), count=4, mutable=True)
            multicast_words(mc + (base + Int64(frag * 4)) * 4, tuple(w for w in words))
        cute.arch.griddepcontrol_launch_dependents()


@cache
def compile_restore(rank, ctas, device):
    op = Restore(rank, ctas)
    args = (
        fake((cute.sym_int32(), op.width), None, torch.int32),
        Int64(0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
    )
    with torch.accelerator.device_index(device.index):
        return cute.compile(op, *args, options=_compile_options(device))
