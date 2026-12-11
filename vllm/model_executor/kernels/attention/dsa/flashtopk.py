# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashTopK adapter behind `fused_mqa_topk_prefill`
(`VLLM_FUSED_MQA_TOPK_BACKEND=flashtopk`, see `fused_mqa_topk.py`): exact,
deterministic top-k of the FP8 MQA indexer's prefill scores with adaptive key
pruning.

Uses the external `flashtopk` package from PyPI
(https://github.com/Tencent-Hunyuan/FlashTopK, Apache-2.0).

Each call instantiates a transient `flashtopk.Selector` (CuTe DSL and Triton
kernels are compiled once and cached inside `flashtopk`), so all workspace buffers
come from PyTorch's caching allocator and are released on return with zero
persistent KV-cache cost. Per-slice row counts are sized to keep each slice's
peak `flashtopk.workspace_bytes(...)` within `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`
and rows are split evenly across slices so no trailing short slice drops below
the adaptive pruning row floor. `reserve_flashtopk` touches peak transient
scratch during the profiling run, and `FLASHTOPK_WARMUP` compiles and loads the
kernels during `kernel_warmup`.
"""

import functools
import math
from dataclasses import dataclass

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.platforms import current_platform

logger = init_logger(__name__)

# FlashTopK prunes keys adaptively from this many keys and rows.
FLASHTOPK_MIN_KEYS = 1 << 17
_MIN_SLICE_ROWS = 512
_MAX_SLICE_ROWS = 8192
_PRUNE_TILE_ROWS = 16


@functools.cache
def import_flashtopk():
    """Import the external `flashtopk` package on first use; raises an actionable
    ImportError if `flashtopk` or its runtime dependencies are missing."""
    try:
        import flashtopk
    except ImportError as e:
        raise ImportError(
            "VLLM_FUSED_MQA_TOPK_BACKEND=flashtopk requires the `flashtopk` "
            "package (listed in requirements/cuda.txt)."
        ) from e
    return flashtopk


def flashtopk_supported() -> bool:
    """FlashTopK runs on SM90 and SM100-family GPUs."""
    return any(current_platform.is_device_capability_family(f) for f in (90, 100))


@functools.cache
def flashtopk_available() -> bool:
    """True when `VLLM_FUSED_MQA_TOPK_BACKEND=flashtopk` and this GPU supports it;
    raises if `flashtopk` or its runtime dependencies are missing."""
    if envs.VLLM_FUSED_MQA_TOPK_BACKEND != "flashtopk" or not (
        current_platform.is_cuda() and flashtopk_supported()
    ):
        return False
    import_flashtopk()
    return True


def _device_index(device: torch.device) -> int:
    return (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )


def flashtopk_prunes(index: int, rows: int, keys: int) -> bool:
    """Whether a call of `rows` rows and `keys` keys on `cuda:index` has enough key
    length and query rows for FlashTopK's adaptive pruning to activate."""
    return import_flashtopk().will_prune(rows, keys, device=index)


@functools.lru_cache(maxsize=128)
def _max_slice_rows(index: int, keys: int, topk: int, budget_mb: int) -> int:
    """Largest slice row count on `cuda:index` whose full peak `workspace_bytes()`
    fits `budget_mb` MiB, rounded down to a whole 16-row pruning wave (`16 * sms`)
    when at least one wave fits (else 16-row aligned, at least `_MIN_SLICE_ROWS`)."""
    ftk = import_flashtopk()
    budget = max(budget_mb, 1) * 1024 * 1024

    def fits(r: int) -> bool:
        return (
            ftk.workspace_bytes(
                r, keys, topk=topk, chunk_size=r, return_scores=False, device=index
            )
            <= budget
        )

    lo, hi = _MIN_SLICE_ROWS, _MAX_SLICE_ROWS
    if not fits(lo):
        return lo
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    sms = torch.cuda.get_device_properties(index).multi_processor_count
    wave = _PRUNE_TILE_ROWS * sms
    if lo >= wave:
        return (lo // wave) * wave
    return max(_MIN_SLICE_ROWS, (lo // _PRUNE_TILE_ROWS) * _PRUNE_TILE_ROWS)


def _slice_chunk_size(index: int, rows: int, keys: int, topk: int) -> int:
    """Even slice row count for `rows` rows within `_max_slice_rows`, keeping every
    slice balanced so a trailing slice cannot fall below `_MIN_SLICE_ROWS`."""
    max_chunk = _max_slice_rows(
        index, keys, topk, envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB
    )
    if rows <= max_chunk:
        return rows
    n_slices = math.ceil(rows / max_chunk)
    return math.ceil(rows / n_slices)


def flashtopk_chunk(
    max_seqlen_k: int,
    keys: int,
    rows: int,
    device: torch.device | None = None,
) -> bool:
    """Whether a prefill chunk takes FlashTopK: its longest row sees at least
    `FLASHTOPK_MIN_KEYS` keys, its gathered keys fit the fused path, and its rows give
    key pruning enough CTAs to beat scanning and dense logits."""
    from vllm.model_executor.kernels.attention.dsa.fused_mqa_topk import (
        FUSED_MQA_TOPK_MAX_KEYS,
    )

    if (
        not flashtopk_available()
        or max_seqlen_k < FLASHTOPK_MIN_KEYS
        or keys > FUSED_MQA_TOPK_MAX_KEYS
    ):
        return False
    index = (
        torch.accelerator.current_device_index()
        if device is None
        else _device_index(device)
    )
    return flashtopk_prunes(index, rows, keys)


def flashtopk_takes(
    device: torch.device,
    rows: int,
    keys: int,
    max_seqlen_k: int | None = None,
) -> bool:
    """Whether `fused_mqa_topk_prefill` dispatches to FlashTopK: when `flashtopk_chunk`
    accepts the call, or always when no native op is available (SM90)."""
    from vllm.model_executor.kernels.attention.dsa.fused_mqa_topk import (
        fused_mqa_topk_available,
    )

    if not flashtopk_available():
        return False
    if not fused_mqa_topk_available():
        return True
    longest = keys if max_seqlen_k is None else max_seqlen_k
    return flashtopk_chunk(longest, keys, rows, device)


def flashtopk_scratch_bytes(index: int, rows: int, keys: int, topk: int) -> int:
    """Peak transient bytes of one FlashTopK call for up to `rows` rows and `keys`
    keys (Selector workspace plus adaptive-pruning plan, survivor mask, and SM90 Q
    operand)."""
    ftk = import_flashtopk()
    max_chunk = _max_slice_rows(
        index, keys, topk, envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB
    )
    slice_rows = min(rows, max_chunk)
    return ftk.workspace_bytes(
        slice_rows,
        keys,
        topk=topk,
        chunk_size=slice_rows,
        return_scores=False,
        device=index,
    )


def flashtopk_mqa_topk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Run `fused_mqa_topk_prefill` on external FlashTopK with transient per-call
    workspace (zero persistent KV-cache cost), converting indices in place to vLLM's
    `key - start` convention with `-1` padding."""
    if not output.is_contiguous():
        raise ValueError("fused_mqa_topk_prefill: output must be contiguous")
    if q.shape[0] == 0:
        return
    if k.shape[0] == 0:
        output.fill_(-1)
        return
    ftk = import_flashtopk()
    index, topk = _device_index(q.device), output.shape[1]
    chunk_size = _slice_chunk_size(index, q.shape[0], k.shape[0], topk)
    selector = ftk.Selector(
        topk=topk,
        dtype=q.dtype,
        device=q.device,
        chunk_size=chunk_size,
        return_scores=False,
    )
    selector.run(q, k, weights, starts, ends, scales, out=output)
    output.sub_(starts[:, None]).clamp_(min=-1)


_RESERVED: dict[tuple[int, int], tuple[int, int]] = {}


def reserve_flashtopk(device: torch.device, rows: int, keys: int, topk: int) -> None:
    """Profiling run: accounts for FlashTopK's peak transient per-call workspace
    (freed again so it overlaps dense logits and model activations) and records calls
    for warmup."""
    from vllm.model_executor.kernels.attention.dsa.fused_mqa_topk import (
        FUSED_MQA_TOPK_MAX_KEYS,
        FUSED_MQA_TOPK_MAX_ROWS,
    )

    rows = min(rows, FUSED_MQA_TOPK_MAX_ROWS)
    keys = min(keys, FUSED_MQA_TOPK_MAX_KEYS)
    if not flashtopk_chunk(keys, keys, rows, device):
        return
    index = _device_index(device)
    nbytes = flashtopk_scratch_bytes(index, rows, keys, topk)
    _ = torch.empty(nbytes, dtype=torch.uint8, device=device)
    key = (index, topk)
    reserved_rows, reserved_keys = _RESERVED.get(key, (0, 0))
    _RESERVED[key] = (max(reserved_rows, rows), max(reserved_keys, keys))


_WARMUP_KEYS = (
    FLASHTOPK_MIN_KEYS,
    FLASHTOPK_MIN_KEYS + 1,
    FLASHTOPK_MIN_KEYS + 13,
    2 * FLASHTOPK_MIN_KEYS,
)


class FlashTopkWarmup(VllmJitKernel["FlashTopkWarmup.CompileKey"]):
    """`kernel_warmup` for FlashTopK: compiles CuTe variants and every reachable
    integer specialization of the Triton pruning planner before serving."""

    @dataclass(frozen=True)
    class CompileKey:
        device_index: int
        topk: int

    def get_warmup_keys(self) -> list["FlashTopkWarmup.CompileKey"]:
        return [self.CompileKey(*r) for r in sorted(_RESERVED)]

    def compile(self, compile_key: "FlashTopkWarmup.CompileKey") -> None:
        if compile_key in self._compiled_cache:
            return
        from vllm.model_executor.kernels.attention.dsa.fused_mqa_topk import (
            FUSED_MQA_TOPK_HEAD_DIM as head_dim,
        )
        from vllm.model_executor.kernels.attention.dsa.fused_mqa_topk import (
            FUSED_MQA_TOPK_HEADS as heads,
        )

        ftk = import_flashtopk()
        index, topk = compile_key.device_index, compile_key.topk
        fp8 = current_platform.fp8_dtype()
        device = torch.device("cuda", index)
        ftk.Selector(topk=topk, dtype=fp8, device=device).plan(0, 0, warmup=True)

        reserved_rows, reserved_keys = _RESERVED[(index, topk)]
        max_chunk = _max_slice_rows(
            index, reserved_keys, topk, envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB
        )
        warmup_rows = (max_chunk, max_chunk - 1, 1000, 1)
        rows = sorted({min(r, reserved_rows) for r in warmup_rows})
        keys = sorted({min(n, reserved_keys) for n in _WARMUP_KEYS})
        gen = torch.Generator(device=device).manual_seed(0)
        with torch.inference_mode():
            q = torch.randn(rows[-1], heads, head_dim, device=device, generator=gen).to(
                fp8
            )
            k = torch.randn(keys[-1], head_dim, device=device, generator=gen).to(fp8)
            scales = torch.ones(keys[-1], device=device)
            weights = torch.randn(rows[-1], heads, device=device, generator=gen) / heads
            starts = torch.zeros(rows[-1], dtype=torch.int32, device=device)
            output = torch.empty(rows[-1], topk, dtype=torch.int32, device=device)
            for r in rows:
                for n in keys:
                    ends = torch.full((r,), n, dtype=torch.int32, device=device)
                    flashtopk_mqa_topk_prefill(
                        q[:r],
                        k[:n],
                        scales[:n],
                        weights[:r],
                        starts[:r],
                        ends,
                        output[:r],
                    )
            del q, k, scales, weights, starts, output
            torch.accelerator.synchronize()
        torch.accelerator.empty_cache()
        logger.info(
            "Warmed up the FlashTopK fused MQA+top-k prefill backend (top-k %d) "
            "on cuda:%d: %d calls.",
            topk,
            index,
            len(rows) * len(keys),
        )
        self._compiled_cache[compile_key] = True


FLASHTOPK_WARMUP = FlashTopkWarmup()
