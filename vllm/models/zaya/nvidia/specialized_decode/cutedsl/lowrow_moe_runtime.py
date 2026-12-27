# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host side of `lowrow_moe.LowRowExpertsKernel` over a FusedMoE layer's FP8 weights.

The kernel reads the layer's E4M3 `w13_weight` / `w2_weight` in place through
TMA tensor maps; no expert copy is made. Their 128 x 128 block scales must be powers
of two (DeepGEMM's UE8M0 requantization on Blackwell): each becomes the E8M0 byte of
its K32 blocks in the 512 B pages the block-scaled MMA reads (6.3 MB per layer)."""

import functools

import cuda.bindings.driver as cuda
import cutlass as c
import torch
from cutlass.cute.runtime import make_fake_stream

from vllm.logger import init_logger
from vllm.models.common.ops.moe_tail_fusion.primitives import (
    make_fake_dynamic_compact_tensor,
    to_cute,
    to_cute_dynamic,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
    check_residency,
    fake,
    stream,
    tensor_maps,
)

from .lowrow_moe import (
    EXPERTS,
    HIDDEN,
    KCHUNKS,
    MAILBOX_BYTES,
    MAX_ROWS,
    W2_PAGE_BYTES,
    W13_PAGE_BYTES,
    LowRowExpertsKernel,
)

logger = init_logger(__name__)


def _signature():
    dynamic = make_fake_dynamic_compact_tensor
    return (
        dynamic(c.Uint8, alignment=16, divisibility=HIDDEN),
        dynamic(c.Float32, alignment=4, divisibility=KCHUNKS),
        dynamic(c.Float32, alignment=4, divisibility=2),
        fake((256,), (1,), c.Uint8, 64),
        fake((W13_PAGE_BYTES,), (1,), c.Uint8),
        fake((W2_PAGE_BYTES,), (1,), c.Uint8),
        fake((MAILBOX_BYTES,), (1,), c.Uint8),
        dynamic(c.BFloat16, alignment=16, divisibility=HIDDEN),
        c.Int32(1),
    )


@functools.cache
def compile_lowrow(grid, device=None):
    """One compile serves every row count up to MAX_ROWS. `device` None compiles
    without a device (CPU tests)."""
    import cutlass.cute as cute

    kernel = LowRowExpertsKernel(grid)
    args = (*_signature(), make_fake_stream())
    if device is None:
        return cute.compile(kernel, *args)
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args)


@functools.cache
def mailbox(device):
    """Shared by every layer on `device` (calls are ordered on one stream): all
    FP32 -0.0, the sentinel of K3's `common.mailbox`, as the kernel leaves it."""
    words = torch.full(
        (MAILBOX_BYTES // 4,), -(2**31), dtype=torch.int32, device=device
    )
    return words.view(torch.uint8)


def exponents(scale, rows, columns):
    """E8M0 exponent bytes [E, rows, columns / 128] of FP8 block scales, or None if
    they are not powers of two. Accepts FP32 [E, rows / 128, columns / 128] block
    scales, UE8M0 bytes of the same shape, or DeepGEMM's per-row packed int32
    [E, rows, columns / 512]."""
    blocks = columns // 128
    if scale.dtype == torch.float32:
        if not bool(((torch.frexp(scale)[0] == 0.5) & (scale > 0)).all()):
            return None
        e = ((scale.contiguous().view(torch.int32) >> 23) & 255).to(torch.uint8)
    elif scale.dtype == torch.int32 and scale.shape[-1] * 4 == blocks:
        e = scale.contiguous().view(torch.uint8).view(*scale.shape[:-1], blocks)
    elif scale.dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8)):
        e = scale.contiguous().view(torch.uint8)
    else:
        return None
    if e.shape[1] * 128 == rows:
        e = e.repeat_interleave(128, dim=1)
    if tuple(e.shape) != (EXPERTS, rows, blocks):
        return None
    return e


def scale_pages(e):
    """Exponent bytes [E, rows, K / 128] as the 512 B pages the block-scaled MMA
    reads, [E, rows / 128, K / 128, 512]: the byte of K32 block b of row m sits at
    (m % 32) * 16 + (m // 32) * 4 + b."""
    experts, rows, blocks = e.shape
    pages = e.view(
        experts, rows // 128, 4, 32, blocks
    )  # [E, strip, m // 32, m % 32, K128]
    pages = pages.permute(0, 1, 4, 3, 2).unsqueeze(-1).expand(-1, -1, -1, -1, -1, 4)
    return pages.reshape(experts, rows // 128, blocks, 512).contiguous()


class LowRowExperts:
    """One layer's experts. `w13` [16, 4096, 2048] (gate rows, then up rows) and
    `w2` [16, 2048, 2048] E4M3, their scales as `exponents` takes them."""

    def __init__(self, w13, w13_scale, w2, w2_scale):
        self.device = w13.device
        e13 = exponents(w13_scale, 2 * HIDDEN, HIDDEN)
        e2 = exponents(w2_scale, HIDDEN, HIDDEN)
        assert e13 is not None and e2 is not None
        properties = torch.cuda.get_device_properties(self.device)
        self.grid = min(160, properties.multi_processor_count)
        self.pages = (scale_pages(e13).reshape(-1), scale_pages(e2).reshape(-1))
        self.weights = (w13, w2)  # the mapped tensors (the layer owns them)
        uint8 = cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8
        swizzle = cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B
        l2 = cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B
        # [K128 chunk][row][128 B]: box (128 B, 128 rows, 1 chunk) at {0, row, chunk}.
        self.maps = tensor_maps(
            [
                (w.data_ptr(), uint8, (128, EXPERTS * rows, KCHUNKS), (HIDDEN, 128))
                + ((128, 128, 1), swizzle, l2)
                for w, rows in ((w13, 2 * HIDDEN), (w2, HIDDEN))
            ],
            self.device,
        )
        self.views = (
            to_cute(self.maps, 64),
            *(to_cute(p, 16) for p in self.pages),
            to_cute(mailbox(self.device), 16),
        )
        index = self.device.index
        self.code = compile_lowrow(self.grid, index)
        threads = LowRowExpertsKernel.threads
        check_residency(self.code, index, self.grid, threads, "ZAYA low-row experts")

    @classmethod
    def supports(cls, w13, w13_scale, w2, w2_scale) -> bool:
        fp8 = torch.float8_e4m3fn
        shapes = (EXPERTS, 2 * HIDDEN, HIDDEN), (EXPERTS, HIDDEN, HIDDEN)
        return (
            w13.dtype == fp8
            and w2.dtype == fp8
            and (tuple(w13.shape), tuple(w2.shape)) == shapes
            and w13.is_contiguous()
            and w2.is_contiguous()
            and exponents(w13_scale, 2 * HIDDEN, HIDDEN) is not None
            and exponents(w2_scale, HIDDEN, HIDDEN) is not None
        )

    def __call__(self, x, x_scale, routing):
        """`x` E4M3 [T, 2048] with FP32 power-of-two scales [T, 16] (the
        post-attention norm's FP8 rows), `routing` the router's column-major
        [T, 2] tensor (weights, then int32 ids); T <= MAX_ROWS. BF16 [T, 2048]."""
        rows = x.shape[0]
        assert 0 < rows <= MAX_ROWS
        out = torch.empty(rows, HIDDEN, device=x.device, dtype=torch.bfloat16)
        maps, w13_pages, w2_pages, box = self.views
        self.code(
            to_cute_dynamic(x.view(torch.uint8).view(-1), 16, divisibility=HIDDEN),
            to_cute_dynamic(x_scale.view(-1), 4, divisibility=KCHUNKS),
            to_cute_dynamic(routing.T.reshape(-1), 4, divisibility=2),
            maps, w13_pages, w2_pages, box,
            to_cute_dynamic(out.view(-1), 16, divisibility=HIDDEN),
            c.Int32(rows),
            stream(self.device),
        )  # fmt: skip
        return out

    @staticmethod
    def accepts(x, x_scale, routing) -> bool:
        """Inputs in the layout `__call__` reads (else: the stock path)."""
        rows = x.shape[0]
        return (
            0 < rows <= MAX_ROWS
            and x.dtype == torch.float8_e4m3fn
            and x.is_contiguous()
            and x_scale.dtype == torch.float32
            and tuple(x_scale.shape) == (rows, KCHUNKS)
            and x_scale.is_contiguous()
            and routing.dtype == torch.float32
            and tuple(routing.shape) == (rows, 2)
            and routing.T.is_contiguous()
        )
