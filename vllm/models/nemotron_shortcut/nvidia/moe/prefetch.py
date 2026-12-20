# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage packed expert rows from pinned host memory."""

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit
def _copy_rows(
    dst,
    src,
    needed,
    present,
    num_chunks: tl.constexpr,
    chunks_per_expert: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for chunk in tl.range(tl.program_id(0), num_chunks, tl.num_programs(0)):
        expert = chunk // chunks_per_expert
        copy = tl.load(needed + expert)
        if present is not None:
            copy = copy & ~tl.load(present + expert)
        if copy:
            # Packed expert matrices can exceed the signed int32 offset range.
            base = tl.cast(chunk, tl.int64) * CHUNK
            for i in range(0, CHUNK, BLOCK):
                off = base + i + tl.arange(0, BLOCK)
                tl.store(dst + off, tl.load(src + off, cache_modifier=".cg"))


_CHUNK = 65536


def _copy(
    dst: torch.Tensor,
    src: torch.Tensor,
    needed: torch.Tensor,
    present: torch.Tensor | None = None,
) -> None:
    chunks = dst.numel() // _CHUNK
    # Limit the speculative load on the copy stream to leave SMs for the
    # intervening blocks. The repair is on the critical path of the experts.
    blocks = min(chunks, 64) if present is None else chunks
    _copy_rows[(blocks,)](
        dst, src, needed, present, chunks, chunks // needed.numel(), _CHUNK, 4096
    )


class SparseExpertPrefetch:
    """Predict per layer and track the last writer of each shared slot row."""

    def __init__(
        self,
        num_experts: int,
        device: torch.device,
        layer: int,
        owners: dict[int, torch.Tensor],
    ) -> None:
        self.layer = layer
        self.owners = owners
        self.predicted = torch.zeros(num_experts, dtype=torch.bool, device=device)
        self.previous = torch.zeros_like(self.predicted)
        self.views: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def stage(self, name: str, slot: torch.Tensor, host: torch.Tensor) -> None:
        """Stage predictions on the copy stream after the last reader finishes."""
        if name not in self.views:
            if not (
                host.dtype == torch.uint8
                and host.ndim == 3
                and host.shape[0] == self.predicted.numel()
                and host.is_contiguous()
                and host[0].numel() > 0
                and host[0].numel() % _CHUNK == 0
                and host.is_pinned()
            ):
                if id(slot) in self.owners:
                    self.owners[id(slot)].fill_(-1)
                slot.copy_(host, non_blocking=True)
                return
            view = current_platform.get_accelerator_view_from_cpu_tensor(host)
            # The static pool hands every user of this weight slot the same
            # Tensor. Each row retains its last writer until overwritten.
            if id(slot) not in self.owners:
                self.owners[id(slot)] = torch.full_like(
                    self.predicted, -1, dtype=torch.int32
                )
            self.views[name] = slot, view, self.owners[id(slot)]
            logger.info_once(
                "Selective prefetch of packed expert rows enabled",
                scope="global",
            )
        dst, view, owner = self.views[name]
        _copy(dst, view, self.predicted & (owner != self.layer))
        owner.masked_fill_(self.predicted, self.layer)

    def ensure(self, ids: torch.Tensor) -> None:
        """Repair misses after the layer has waited for its slot and routed."""
        if not self.views:
            return
        # Padding (-1) maps to element zero. Duplicate routes need one copy.
        hits = self.predicted.new_zeros(self.predicted.numel() + 1)
        hits.scatter_(0, ids.reshape(-1).long() + 1, True)
        active = hits[1:]
        for slot, view, owner in self.views.values():
            # The copy stream already tagged every predicted row that it
            # loaded. Also reuse older rows untouched by intervening layers.
            _copy(slot, view, active, owner == self.layer)
            owner.masked_fill_(active, self.layer)
        # Prefetch experts active in both of the last two invocations. A
        # single long prefill should not force a full refill for decode.
        self.predicted.copy_(active & self.previous)
        self.previous.copy_(active)
