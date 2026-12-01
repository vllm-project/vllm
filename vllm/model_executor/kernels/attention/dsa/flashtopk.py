# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashTopK adapter behind `fused_mqa_topk_prefill`
(`VLLM_FUSED_MQA_TOPK_BACKEND=flashtopk`, see `fused_mqa_topk.py`): exact,
deterministic top-k of the FP8 MQA indexer's prefill scores with adaptive key
pruning.

Uses the external `flashtopk` package (https://github.com/Tencent-Hunyuan/FlashTopK,
Apache-2.0) pinned at commit `a5c9a277262876f236a3c133dc1f738835c2fa62` (installed
via `pip install --no-deps` from GitHub until a PyPI wheel is published).

Each call instantiates a transient `flashtopk.Selector` (CuTe DSL and Triton
kernels are compiled once and cached inside `flashtopk`), so all workspace buffers
come from PyTorch's caching allocator and are released on return with zero
persistent KV-cache cost. `reserve_flashtopk` touches the peak transient workspace
during the profiling run so it overlaps dense logits and model activations, and
`FLASHTOPK_WARMUP` compiles and loads the kernels of reserved calls during
`kernel_warmup`.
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

# Pinned upstream FlashTopK revision until PyPI wheels are published.
FLASHTOPK_GIT_COMMIT = "a5c9a277262876f236a3c133dc1f738835c2fa62"
FLASHTOPK_INSTALL_SPEC = (
    "flashtopk @ "
    f"git+https://github.com/Tencent-Hunyuan/FlashTopK.git@{FLASHTOPK_GIT_COMMIT}"
)

# FlashTopK prunes keys adaptively from this many keys and rows
# (flashtopk.plan.ADAPTIVE_MIN_KEYS / ADAPTIVE_MIN_ROWS).
FLASHTOPK_MIN_KEYS = 1 << 17
FLASHTOPK_MIN_ROWS = 512
_MAX_SLICE_ROWS = 8192


@functools.cache
def import_flashtopk():
    """Import the external `flashtopk` package on first use; raises an actionable
    ImportError if `flashtopk` or its runtime dependencies are missing."""
    try:
        import flashtopk
        import flashtopk.kernels.launch  # noqa: F401
        import flashtopk.plan  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "VLLM_FUSED_MQA_TOPK_BACKEND=flashtopk requires the external "
            "`flashtopk` package (along with nvidia-cutlass-dsl and "
            "apache-tvm-ffi from requirements/cuda.txt). Install the pinned "
            "revision with:\n"
            f'  pip install --no-deps "{FLASHTOPK_INSTALL_SPEC}"'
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


@functools.cache
def _chunk_size(index: int) -> int:
    """Rows per slice on `cuda:index`: two full waves of 16-row pruning tiles (four
    waves of 8-row scan/refine tiles), keeping 100% wave efficiency while bounding peak
    per-call transient workspace below the dense prefill logits budget."""
    sms = torch.cuda.get_device_properties(index).multi_processor_count
    return min(_MAX_SLICE_ROWS, max(1024, 32 * sms))


def flashtopk_prunes(index: int, rows: int, keys: int) -> bool:
    """Whether a call of `rows` rows and `keys` keys on `cuda:index` has enough key
    length and query rows for FlashTopK's adaptive pruning to activate."""
    ftk_plan = import_flashtopk().plan
    min_keys = getattr(ftk_plan, "ADAPTIVE_MIN_KEYS", FLASHTOPK_MIN_KEYS)
    min_rows = getattr(ftk_plan, "ADAPTIVE_MIN_ROWS", FLASHTOPK_MIN_ROWS)
    if keys < min_keys or rows < min_rows:
        return False
    return ftk_plan.adaptive_threshold(index, False, keys) > 0.0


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


@functools.lru_cache(maxsize=64)
def flashtopk_scratch_bytes(index: int, rows: int, keys: int, topk: int) -> int:
    """Peak transient bytes of one FlashTopK call for up to `rows` rows and `keys`
    keys (Selector workspace plus adaptive-pruning plan and mask buffers)."""
    ftk = import_flashtopk()
    chunk = _chunk_size(index)
    slice_rows = min(rows, chunk)
    ws = ftk.workspace_bytes(
        slice_rows, keys, topk=topk, chunk_size=chunk, return_scores=False
    )
    plan_bytes = 0
    if flashtopk_prunes(index, slice_rows, keys):
        mask_tiles = 2 * math.ceil(slice_rows / 16)
        mask_blocks = math.ceil(keys / 128)
        plan_bytes = mask_tiles * mask_blocks * 16 + slice_rows * 26 * 128 + keys * 4
    return ws + plan_bytes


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
    selector = ftk.Selector(
        topk=topk,
        dtype=q.dtype,
        device=q.device,
        chunk_size=_chunk_size(index),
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
        FUSED_MQA_TOPK_HEAD_DIM,
        FUSED_MQA_TOPK_HEADS,
        FUSED_MQA_TOPK_MAX_KEYS,
        FUSED_MQA_TOPK_MAX_ROWS,
    )

    rows = min(rows, FUSED_MQA_TOPK_MAX_ROWS)
    keys = min(keys, FUSED_MQA_TOPK_MAX_KEYS)
    if not flashtopk_chunk(keys, keys, rows, device):
        return
    index = _device_index(device)
    nbytes = flashtopk_scratch_bytes(index, rows, keys, topk)
    if torch.cuda.get_device_capability(index)[0] == 9:
        slice_rows = math.ceil(min(rows, _chunk_size(index)) / 8) * 8
        nbytes += slice_rows * FUSED_MQA_TOPK_HEADS * FUSED_MQA_TOPK_HEAD_DIM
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
        arch_major = torch.cuda.get_device_capability(index)[0]
        fp8 = current_platform.fp8_dtype()
        words_per_head = head_dim * torch.empty((), dtype=fp8).element_size() // 4
        ftk.kernels.launch.warmup(arch_major, False, topk, words_per_head)

        reserved_rows, reserved_keys = _RESERVED[(index, topk)]
        chunk_size = _chunk_size(index)
        warmup_rows = (chunk_size, chunk_size - 1, 1000, 1)
        rows = sorted({min(r, reserved_rows) for r in warmup_rows})
        keys = sorted({min(n, reserved_keys) for n in _WARMUP_KEYS})
        device = torch.device("cuda", index)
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
