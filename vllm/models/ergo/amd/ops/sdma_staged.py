# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The collectives of the staged token-sharded MoE (TP4 + EP4, no fused EP)
on the SDMA copy engines (amd_kernels `collectives.sdma_push_ranks4`): the
all-gather of the rows and their routes, and the reduce-scatters of the routed
output and of the TP-sharded shared expert's partial, move their bytes without
a kernel, so this GPU's compute runs beside them.

Bytes are copied unchanged. A reduce-scatter sums the four 16-bit partials in
FP32 in rank order and rounds once, as AITER's custom reduce-scatter
(`sp_reduce_scatter_fp32`) does.
"""

import torch

import vllm.envs as envs
from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

WORLD = 4
# rows per rank a region holds; a step above it stays on the kernel collectives
MAX_ROWS_PER_RANK = envs.VLLM_ROCM_ERGO_STAGED_SDMA_MAX_ROWS
# 0: the kernel collectives (AITER / RCCL); 1: SDMA, the step's rows at once;
# 2 (default): SDMA in two parts, the second part's experts beside the first
# part's reduce-scatters.
MODE = envs.VLLM_ROCM_ERGO_STAGED_SDMA
# The first part's share of the rows: the second experts call reads every
# local expert's weights again (~0.25 ms at 64 experts per rank).
SPLIT = envs.VLLM_ROCM_ERGO_STAGED_SDMA_SPLIT

# regions: per part, the gathered rows and the two partials (routed, shared)
GATHER, ROUTED, SHARED = 0, 1, 2
PER_PART = 3


def enabled() -> bool:
    """Four TP ranks with amd_kernels' SDMA pushes, not switched off."""
    if MODE <= 0 or get_tp_group().world_size != WORLD:
        return False
    try:
        import amd_kernels.collectives.sdma_push_ranks4  # noqa: F401
    except ImportError:
        return False
    return True


@triton.jit
def _sum4_kernel(a, b, c, d, out, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    acc = tl.load(a + offs, mask=mask).to(tl.float32)
    acc = acc + tl.load(b + offs, mask=mask).to(tl.float32)
    acc = acc + tl.load(c + offs, mask=mask).to(tl.float32)
    acc = acc + tl.load(d + offs, mask=mask).to(tl.float32)
    tl.store(out + offs, acc.to(out.dtype.element_ty), mask=mask)


# Rows per rank from which the SDMA path is faster than the kernel collectives,
# and from which two parts are faster than one: below, the host time of the
# extra launches is the step's floor.
MIN_ROWS_PER_RANK = 448
MIN_ROWS_TWO_PARTS = 1024


def fits(n: int) -> bool:
    """Whether a step of `n` rows per rank takes the SDMA path."""
    return MIN_ROWS_PER_RANK <= n <= MAX_ROWS_PER_RANK


def parts(n: int) -> tuple[tuple[int, int], ...]:
    """The row ranges in which a step of `n` rows per rank runs."""
    h = int(n * SPLIT) // 8 * 8
    if MODE >= 2 and n >= MIN_ROWS_TWO_PARTS and 8 <= h <= n - 8:
        return ((0, h), (h, n))
    return ((0, n),)


def sum4(parts: list[torch.Tensor], out: torch.Tensor) -> torch.Tensor:
    """`out = round(((p0 + p1) + p2) + p3)` with the adds in FP32."""
    n = out.numel()
    block = 1024
    _sum4_kernel[((n + block - 1) // block,)](
        parts[0], parts[1], parts[2], parts[3], out, n, BLOCK=block
    )
    return out


class SdmaStagedMoe:
    """One per process (the layers run one after another)."""

    _instance: "SdmaStagedMoe | None" = None
    _failed = False

    @classmethod
    def get(cls, row_bytes: int, hidden: int) -> "SdmaStagedMoe | None":
        """Collective: every rank reaches its first token-sharded MoE layer in
        the same step."""
        if cls._instance is None and not cls._failed:
            try:
                cls._instance = cls(row_bytes, hidden)
            except Exception:
                cls._failed = True
                logger.exception("SDMA staged MoE: transport not built")
                raise
        return cls._instance

    def __init__(self, row_bytes: int, hidden: int):
        from amd_kernels.collectives.sdma_push_ranks4 import SdmaPush

        group = get_tp_group()
        assert group.world_size == WORLD
        self.rank = group.rank_in_group
        self.peers = [p for p in range(WORLD) if p != self.rank]
        self.row_bytes, self.hidden = row_bytes, hidden
        device = torch.device("cuda", torch.accelerator.current_device_index())
        gather = WORLD * MAX_ROWS_PER_RANK * row_bytes
        partials = WORLD * MAX_ROWS_PER_RANK * hidden * 2
        sizes = [gather, partials, partials] * 2
        self.push = SdmaPush(self.rank, group.cpu_group, device, sizes)
        # sources the engines may still read: this layer's, and the layer's
        # before it until the peers have waited for every push of that layer
        self.held: list[torch.Tensor] = []
        self.held_prev: list[torch.Tensor] = []  # unref: ignore[unused-attribute]
        z = torch.zeros(64, hidden, dtype=torch.bfloat16, device=device)
        sum4([z, z, z, z], torch.empty_like(z))
        logger.info(
            "SDMA staged MoE: rank %d, %d rows per rank, %d MB of regions",
            self.rank,
            MAX_ROWS_PER_RANK,
            sum(sizes) >> 20,
        )

    def begin_layer(self) -> None:
        """Host, before a layer's first push: drops the sources of the layer
        before the previous one. Every peer waited for all pushes of that
        layer before it pushed for the previous layer, and this rank's stream
        is already behind its wait for those pushes."""
        self.held_prev = self.held
        self.held = []

    def gather_push(self, region: int, packed: torch.Tensor) -> int:
        """This rank's rows `[n, row_bytes]` (uint8, contiguous) to the peers'
        region; the own rows are copied into this rank's region."""
        nb = packed.numel()
        seq = self.push.push(
            region, [(p, packed.data_ptr(), self.rank * nb, nb) for p in self.peers]
        )
        self.held.append(packed)
        n = packed.shape[0]
        full = self.push.region(region)[: WORLD * nb].view(WORLD * n, self.row_bytes)
        full[self.rank * n : (self.rank + 1) * n].copy_(packed)
        return seq

    def gathered(self, region: int, seq: int, n: int) -> torch.Tensor:
        """After the wait: the rows of all ranks `[4 n, row_bytes]`, in place."""
        self.push.wait(region, seq)
        nb = n * self.row_bytes
        return self.push.region(region)[: WORLD * nb].view(WORLD * n, self.row_bytes)

    def partials_push(self, region: int, part: torch.Tensor) -> int:
        """Rows `[4 n, hidden]` (16-bit, contiguous): block p to peer p."""
        eb = part.numel() // WORLD * part.element_size()
        seq = self.push.push(
            region,
            [(p, part.data_ptr() + p * eb, self.rank * eb, eb) for p in self.peers],
        )
        self.held.append(part)
        return seq

    def partials_sum(
        self, region: int, seq: int, part: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        """After the wait: this rank's rows of the sum over the ranks."""
        self.push.wait(region, seq)
        n = part.shape[0] // WORLD
        eb = n * self.hidden * part.element_size()
        theirs = (
            self.push.region(region)[: WORLD * eb]
            .view(part.dtype)
            .view(WORLD, n, self.hidden)
        )
        mine = part[self.rank * n : (self.rank + 1) * n]
        parts = [mine if q == self.rank else theirs[q] for q in range(WORLD)]
        return sum4(parts, out)
