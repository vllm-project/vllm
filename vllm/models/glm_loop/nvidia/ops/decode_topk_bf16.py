# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 indexer decode top-k straight from the BF16 paged MQA logits.

With the decode option `glm_loop_decode_topk` (on by default), the indexer's
decode top-k (k = 2048 over the full context: 1-32 rows a rank, 8K-128K logits
a row) of
up to 8 rows runs `decode_topk_dispatch`: one launch in `cooperative_topk`'s
shape (a cluster of 16 CTAs of 1024 threads a row up to 4 rows, else 8, and
its dynamic shared memory) whose CTAs pick, per row on the device, between
this module's top-k (`topk_row`, on 512 of the threads) for rows whose length
is in the measured winning region (`DISPATCH_REGIONS`) and
`cooperative_topk`'s own body (`cooperative_topk_body` from vLLM's csrc) for
the others. The choice reads only the row's length, which the host does not
know in a CUDA graph (captures take the model length as the batch's longest
sequence, and a graph replays at any length): so it is graph-safe, the same
on every rank, and needs no sync. More than 8 rows keep `cooperative_topk`,
which this top-k does not beat there.

The top-k itself compares values through the order-preserving 16-bit key of
their BF16 bits, so ties are exact, and finds the row's k-th largest key
from two 8-bit radix histograms:

- rows of at most `short_n` logits (`SHORT_N`, 0 by default: one CTA was
  not faster at 8K) on one CTA, the other CTAs of the row's cluster exiting
  at once: two shared-memory histograms, a CTA scan for the output slots, no
  cluster barrier.
- longer rows on a cluster of 16 CTAs (8 above 4 rows), a contiguous chunk
  each in registers; each histogram's counts added into CTA 0's over
  distributed shared memory, one cluster barrier a level, every CTA reading
  the totals back and selecting the same digit; each CTA writes its own
  selected indices after one 64-bit cluster atomic reserves its slots.

Histogram atomics spread over 8 copies (lane l counts into copy l % 8), as
indexer logits crowd a few bins. There is no sampling, so no data-dependent
slow path: tied or near-constant rows cost what any row of their length
costs (`cooperative_topk` slows down 2-3x on those at 128K).

Output, as the stock top-k kernels: a row of `n <= k` logits gets `0 .. n-1`
then -1; a longer row exactly k distinct indices in `[0, n)`: every index
whose logit exceeds the k-th largest, then as many equal to it as fill k.
The order within a row is unspecified, as `cooperative_topk`'s (atomic
slots) is; the consumers (sparse-MLA index remap, the sparse attention)
read the selection as a set.
"""

import functools
import os

import torch

from vllm.logger import init_logger

from .cuda_extension import load_cuda_extension

logger = init_logger(__name__)

TOP_KS = (512, 1024, 2048)
# Rows of at most this many logits run on one CTA (0: every row on its
# cluster; one CTA was not faster at 8K on a GB300).
SHORT_N = 0
# Up to this many rows take a (non-portable) cluster of 16 CTAs, more take 8.
WIDE_ROWS = 4
# More rows go to cooperative_topk (the clusters no longer fit one wave).
MAX_ROWS = 32


# cooperative_topk's device code, which the dispatch kernel embeds.
_COOPERATIVE_HEADER = os.path.join("attention", "dsa", "topk", "cooperative_topk.cuh")


def _csrc_dir() -> str | None:
    """The csrc dir of vLLM (source and editable installs), or GLM_LOOP_VLLM_CSRC."""
    import vllm

    candidates = [
        os.environ.get("GLM_LOOP_VLLM_CSRC", ""),
        os.path.join(os.path.dirname(os.path.dirname(vllm.__file__)), "csrc"),
    ]
    for path in candidates:
        if path and os.path.isfile(os.path.join(path, _COOPERATIVE_HEADER)):
            return path
    return None


@functools.cache
def _ext():
    source = os.path.join(os.path.dirname(__file__), "decode_topk_bf16.cu")
    csrc = _csrc_dir()
    if csrc is None:
        logger.warning(
            "GLM Loop decode top-k: vLLM csrc not found (set GLM_LOOP_VLLM_CSRC); "
            "the per-row dispatch is off and the indexer keeps cooperative_topk"
        )
        return load_cuda_extension("glm_loop_decode_topk_bf16", source)
    return load_cuda_extension(
        "glm_loop_decode_topk_bf16_dispatch",
        source,
        include_dirs=(csrc, os.path.join(csrc, os.path.dirname(_COOPERATIVE_HEADER))),
        defines=("GLM_DTK_DISPATCH",),
    )


def precompile() -> None:
    """Build and load the kernels before any CUDA graph capture."""
    _ext()


def _config(rows: int) -> tuple[int, int]:
    return (16, 512) if rows <= WIDE_ROWS else (8, 512)


def supports(
    logits: torch.Tensor, row_ends: torch.Tensor, out: torch.Tensor, k: int
) -> bool:
    rows = logits.shape[0] if logits.dim() == 2 else 0
    if not (
        logits.dtype == torch.bfloat16
        and logits.dim() == 2
        and logits.stride(1) == 1
        and logits.stride(0) % 8 == 0
        and logits.data_ptr() % 16 == 0
        and 1 <= rows <= MAX_ROWS
        and k in TOP_KS
        and row_ends.dtype == torch.int32
        and row_ends.is_contiguous()
        and row_ends.numel() == rows
        and out.dtype == torch.int32
        and out.stride(1) == 1
        and out.shape[0] >= rows
        and out.shape[1] >= k
    ):
        return False
    cluster, threads = _config(rows)
    per = -(-logits.shape[1] // cluster)
    return per <= 8 * threads * 8


def decode_topk_bf16(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    out: torch.Tensor,
    k: int,
    short_n: int = SHORT_N,
    config: tuple[int, int] | None = None,
) -> bool:
    """Write the top-`k` column indices of each BF16 `logits` row among its
    first `row_ends[row]` into `out` (module docstring). Returns False,
    writing nothing, for inputs it does not take."""
    if not supports(logits, row_ends, out, k):
        return False
    cluster, threads = config or _config(logits.shape[0])
    _ext().topk(logits, row_ends, out, k, cluster, threads, short_n)
    return True


# The per-row dispatch: rows of [lo, hi) logits take `topk_row`, the others
# cooperative_topk's body, by row count.
# max rows -> (lo, hi): the logits a row must have for the BF16 top-k.
# Measured on a GB300 with realistic-shaped indexer logits, k = 2048, CUDA
# graphs, cold L2: with clusters of 16 (up to 4 rows) it ties cooperative_topk
# at 12K and wins by 0.5-2.3 us from 14K to 128K; with clusters of 8 (5-8 rows)
# it wins by 0.5-1.5 us from 14K to 48K, ties at 64K and loses above. More rows
# keep cooperative_topk.
DISPATCH_REGIONS: dict[int, tuple[int, int]] = {
    4: (13312, 1 << 30),
    8: (13312, 57344),
}


def dispatch_region(rows: int) -> tuple[int, int] | None:
    for max_rows in sorted(DISPATCH_REGIONS):
        if rows <= max_rows:
            lo, hi = DISPATCH_REGIONS[max_rows]
            return (lo, hi) if lo < hi else None
    return None


def decode_topk_dispatch(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    out: torch.Tensor,
    k: int,
    region: tuple[int, int] | None = None,
) -> bool:
    """cooperative_topk, with the rows of a length in the measured winning
    region on this module's kernel, per row on the device, in one launch.
    Returns False, writing nothing, where it does not take the call (then
    cooperative_topk runs as before)."""
    rows = logits.shape[0] if logits.dim() == 2 else 0
    region = region or dispatch_region(rows)
    if (
        region is None
        or k != 2048
        or not supports(logits, row_ends, out, k)
        or out.stride(0) != 2048
        or not hasattr(_ext(), "dispatch")
    ):
        return False
    from vllm.model_executor.layers.indexer_topk import RADIX_TOPK_WORKSPACE_SIZE
    from vllm.v1.worker.workspace import current_workspace_manager

    (workspace,) = current_workspace_manager().get_simultaneous(
        ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
    )
    _ext().dispatch(logits, row_ends, out, workspace, region[0], region[1])
    return True
