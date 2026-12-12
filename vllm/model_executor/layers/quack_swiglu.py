# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused gate_up GEMM + SiLU-and-mul on QuACK's gated GEMM.

`quack_gemm_swiglu(x, w)` computes `silu(x @ w[:I].T) * (x @ w[I:].T)` for
an unquantized gate_up weight `w` of shape `(2 * I, K)` laid out as
`[gate; up]`, which is what `MergedColumnParallelLinear` stores.

Contract:
- Numerics: QuACK applies SiLU to the FP32 accumulator and rounds once to the
  output dtype. The unfused path rounds the GEMM output to BF16 before SiLU, so
  the two are not bit-identical. The fused result is closer to an FP32
  reference.
- Small M: QuACK's gated GEMM has no split-K, so it cannot match vLLM's
  decode GEMMs (below ~16 rows on SM100, ~128 on SM90). The compile pass only
  uses this op on compile ranges whose smallest batch is
  `PassConfig.quack_swiglu_min_tokens` or more.
- No runtime autotuning: configs come from a fixed M-bucket table per gate_up
  weight shape (a generic table for other shapes), so a new row count never
  triggers benchmarking. QuACK compiles one kernel per config (M is symbolic):
  at most eight compiles per table, all before CUDA graph capture.
- CUDA-graph capturable: no host sync. Besides the output, the dynamic
  scheduler allocates a one-element semaphore, which is capture-safe.
"""

import functools

import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

_MIN_QUACK_VERSION = "0.6.5"


@functools.cache
def quack_swiglu_available() -> bool:
    if not current_platform.is_cuda():
        return False
    # Measured on SM90 (H100), SM100 (B200) and SM103 (B300).
    if not (
        current_platform.is_device_capability(90)
        or current_platform.is_device_capability_family(100)
    ):
        return False
    import importlib.metadata

    from packaging.version import InvalidVersion, Version

    # Do not import quack here: importing it initializes CUDA.
    try:
        version = importlib.metadata.version("quack-kernels")
    except importlib.metadata.PackageNotFoundError:
        return False
    # gemm_act(config=...) and concat_layout are needed.
    try:
        return Version(version) >= Version(_MIN_QUACK_VERSION)
    except InvalidVersion:
        return False


def default_min_tokens(tp_size: int = 1) -> int:
    """Default for `PassConfig.quack_swiglu_min_tokens`. On SM90 the fused
    GEMM wins from about 96-128 rows (warm-L2, multi-layer measurement) and
    loses 1-5% below that. With tensor parallelism each rank's gate_up shard
    is narrower, and decode at TP2 only stops losing from 512 tokens."""
    if current_platform.is_device_capability(90):
        return 128 if tp_size == 1 else 512
    return 16


def resolved_min_tokens(vllm_config) -> int:
    """`PassConfig.quack_swiglu_min_tokens`, or the device default when unset.
    The compile-range split and the pass both read it here, so they agree."""
    value = vllm_config.compilation_config.pass_config.quack_swiglu_min_tokens
    if value is not None:
        return value
    return default_min_tokens(vllm_config.parallel_config.tensor_parallel_size)


# SM90 configs per gate_up weight shape (2 * I, K), measured on H100 SXM:
# rows of (max_M, tile_m, tile_n, cluster_m, cluster_n, pingpong); the last row
# covers all larger M. The key is the per-rank weight shard, so TP2 has its own
# entries. Unknown shapes use the generic table.
_SM90_TABLES: dict[tuple[int, int] | None, tuple[tuple[int, ...], ...]] = {
    # Qwen3-8B (I = 12288, K = 4096)
    (24576, 4096): (
        (128, 128, 192, 1, 2, True),
        (256, 128, 192, 2, 1, True),
        (384, 192, 128, 2, 1, True),
        (1 << 31, 256, 192, 1, 2, False),
    ),
    # Qwen3-32B (I = 25600, K = 5120)
    (51200, 5120): (
        (128, 128, 224, 1, 2, False),
        (256, 128, 160, 2, 1, True),
        (384, 128, 256, 1, 2, False),
        (1 << 31, 256, 160, 1, 2, False),
    ),
    # Qwen3-8B at TP2 (per-rank shard I = 6144)
    (12288, 4096): (
        (128, 128, 192, 1, 2, True),
        (512, 128, 192, 2, 1, True),
        (1 << 31, 256, 192, 1, 2, False),
    ),
    # Qwen3-32B at TP2 (per-rank shard I = 12800)
    (25600, 5120): (
        (384, 128, 224, 1, 2, False),
        (1024, 128, 160, 2, 1, True),
        (1 << 31, 256, 160, 1, 2, False),
    ),
    None: (
        (256, 128, 224, 1, 2, False),
        (384, 192, 128, 2, 1, True),
        (1024, 256, 128, 2, 1, False),
        (1 << 31, 256, 192, 1, 2, False),
    ),
}


def _sm90_row(M: int, w_shape: tuple[int, int] | None) -> tuple[int, ...]:
    rows = _SM90_TABLES.get(w_shape, _SM90_TABLES[None])
    return next(r for r in rows if r[0] >= M)


@functools.cache
def _sm90_config(row: tuple[int, ...]):
    # Cached per table row for the same reason as _config below.
    from quack.gemm_config import GemmConfig

    _, tile_m, tile_n, cluster_m, cluster_n, pingpong = row
    return GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        pingpong=bool(pingpong),
        is_dynamic_persistent=False,
        cluster_m=cluster_m,
        cluster_n=cluster_n,
        device_capacity=9,
    )


# SM100 (B200) configs per gate_up weight shape (2 * I, K), measured on B200
# against cuBLAS + SiLU-and-mul (8 weight copies, CUDA graph, candidates
# interleaved in each timing round): rows of
# (max_M, tile_m, tile_n, cluster_m, cluster_n, dynamic_persistent); the last
# row covers all larger M. Rows above M = 1024 (prefill) use the dynamic
# scheduler: in serving, the static one was 2-3 % slower on Qwen3-8B prefill
# although the microbenchmark showed it on par. TP shards have their own
# entries. Other shapes, and SM103, use the generic buckets below.
_SM100_TABLES: dict[tuple[int, int], tuple[tuple[int, ...], ...]] = {
    # Llama-3.1-8B (I = 14336, K = 4096)
    (28672, 4096): (
        (128, 128, 224, 2, 2, False),
        (256, 256, 224, 2, 2, False),
        (384, 128, 192, 2, 1, True),
        (512, 128, 224, 2, 1, True),
        (1024, 128, 192, 2, 1, True),
        (1 << 31, 256, 256, 2, 1, True),
    ),
    # Llama-3.1-8B at TP2
    (14336, 4096): (
        (128, 128, 224, 2, 1, False),
        (256, 256, 224, 2, 1, True),
        (512, 128, 224, 2, 2, False),
        (1024, 128, 224, 2, 1, True),
        (2048, 256, 224, 2, 1, True),
        (1 << 31, 256, 256, 2, 1, True),
    ),
    # Llama-3.x-70B (I = 28672, K = 8192)
    (57344, 8192): (
        (64, 128, 224, 2, 1, True),
        (128, 128, 224, 2, 1, False),
        (256, 256, 224, 2, 1, True),
        (384, 128, 256, 2, 1, True),
        (512, 256, 224, 2, 1, False),
        (1 << 31, 256, 256, 2, 1, True),
    ),
    # Llama-3.x-70B at TP2
    (28672, 8192): (
        (128, 128, 224, 2, 1, False),
        (256, 256, 224, 2, 1, True),
        (384, 128, 224, 2, 1, True),
        (512, 256, 224, 2, 1, True),
        (1024, 256, 224, 2, 1, False),
        (1 << 31, 256, 256, 2, 1, True),
    ),
    # Llama-3.x-70B at TP4
    (14336, 8192): (
        (128, 128, 224, 2, 1, False),
        (384, 128, 224, 2, 2, False),
        (512, 256, 224, 2, 2, False),
        (1024, 128, 224, 2, 1, True),
        (2048, 256, 224, 2, 1, True),
        (1 << 31, 256, 256, 2, 1, True),
    ),
    # Llama-3.x-70B at TP8
    (7168, 8192): (
        (128, 128, 128, 2, 1, False),
        (256, 128, 224, 2, 1, True),
        (384, 128, 192, 2, 2, False),
        (512, 256, 224, 2, 2, True),
        (1024, 256, 224, 2, 1, True),
        (2048, 128, 224, 2, 1, True),
        (1 << 31, 256, 224, 2, 1, True),
    ),
    # Mistral-Small-24B (I = 32768, K = 5120)
    (65536, 5120): (
        (128, 128, 192, 2, 1, False),
        (256, 256, 128, 2, 1, False),
        (384, 128, 256, 2, 1, True),
        (512, 256, 256, 2, 1, False),
        (1024, 256, 128, 2, 1, False),
        (1 << 31, 256, 256, 2, 1, True),
    ),
    # Qwen2.5-7B (I = 18944, K = 3584)
    (37888, 3584): (
        (64, 128, 192, 2, 1, True),
        (128, 128, 192, 2, 1, False),
        (256, 128, 256, 2, 1, True),
        (384, 128, 256, 2, 1, False),
        (1 << 31, 256, 256, 2, 1, True),
    ),
    # Qwen3-8B (I = 12288, K = 4096)
    (24576, 4096): (
        (128, 128, 192, 2, 1, False),
        (256, 256, 192, 2, 1, False),
        (512, 128, 192, 2, 1, True),
        (1024, 128, 256, 2, 1, True),
        (1 << 31, 256, 256, 2, 1, True),
    ),
    # Qwen3-8B at TP2
    (12288, 4096): (
        (128, 128, 192, 2, 1, False),
        (256, 256, 192, 2, 1, False),
        (384, 128, 256, 2, 1, True),
        (512, 128, 256, 2, 2, False),
        (2048, 128, 192, 2, 1, True),
        (1 << 31, 256, 256, 2, 1, True),
    ),
    # Qwen3-8B at TP4
    (6144, 4096): (
        (128, 128, 96, 2, 1, False),
        (256, 128, 192, 2, 1, False),
        (384, 128, 256, 2, 1, True),
        (512, 128, 192, 2, 2, True),
        (1024, 128, 256, 2, 1, False),
        (2048, 128, 192, 2, 1, True),
        (1 << 31, 256, 192, 2, 1, True),
    ),
    # Qwen3-32B (I = 25600, K = 5120)
    (51200, 5120): (
        (128, 128, 192, 2, 1, False),
        (256, 256, 192, 2, 1, False),
        (384, 128, 160, 2, 1, False),
        (1 << 31, 256, 256, 2, 1, True),
    ),
    # Qwen3-32B at TP2
    (25600, 5120): (
        (256, 128, 192, 2, 1, False),
        (384, 128, 160, 2, 1, True),
        (1 << 31, 256, 256, 2, 1, True),
    ),
    # Qwen3-32B at TP4
    (12800, 5120): (
        (128, 128, 192, 2, 1, False),
        (256, 256, 192, 2, 1, False),
        (384, 128, 192, 2, 1, True),
        (512, 128, 256, 2, 1, True),
        (1024, 128, 192, 2, 1, True),
        (2048, 256, 256, 2, 1, True),
        (1 << 31, 256, 192, 2, 1, True),
    ),
    # Qwen3-32B at TP8
    (6400, 5120): (
        (128, 128, 128, 2, 1, False),
        (256, 128, 192, 2, 1, False),
        (384, 128, 160, 2, 2, False),
        (512, 256, 192, 2, 1, False),
        (1024, 256, 128, 2, 1, False),
        (1 << 31, 256, 256, 2, 1, True),
    ),
}


@functools.cache
def _sm100_config(row: tuple[int, ...]):
    # Cached per table row for the same reason as _config below.
    from quack.gemm_config import GemmConfig

    _, tile_m, tile_n, cluster_m, cluster_n, dynamic = row
    return GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        pingpong=False,
        is_dynamic_persistent=bool(dynamic),
        cluster_m=cluster_m,
        cluster_n=cluster_n,
        device_capacity=10,
    )


def _bucket(M: int) -> tuple[int, int, bool]:
    if M <= 128:
        return 128, 192, False
    if M <= 256:
        return 256, 192, False
    if M <= 384:
        return 128, 256, True
    return 256, 256, True


@functools.cache
def _config(tile_m: int, tile_n: int, dynamic: bool):
    # Cached so every call in a bucket passes the same GemmConfig object:
    # QuACK keys its launch cache for a pinned config on id(config), so a
    # rebuilt config could reuse a freed config's id and its plan.
    from quack.gemm_config import GemmConfig

    capability = current_platform.get_device_capability()
    assert capability is not None
    return GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        pingpong=False,
        is_dynamic_persistent=dynamic,
        cluster_m=2,
        cluster_n=1,
        device_capacity=capability.major,
    )


def _bucket_config(M: int, w: torch.Tensor | None = None):
    shape = (w.shape[0], w.shape[1]) if w is not None else None
    if current_platform.is_device_capability(90):
        return _sm90_config(_sm90_row(M, shape))
    if current_platform.is_device_capability(100) and shape in _SM100_TABLES:
        rows = _SM100_TABLES[shape]
        return _sm100_config(next(r for r in rows if r[0] >= M))
    return _config(*_bucket(M))


def _shape_ok(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.dtype in (torch.bfloat16, torch.float16)
        and w.dtype == x.dtype
        and x.dim() == 2
        and x.is_contiguous()
        and w.is_contiguous()
        # TMA needs 16-byte aligned base addresses.
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and x.shape[1] % 16 == 0
        and w.shape[0] % 32 == 0
    )


def _quack_gemm_swiglu_impl(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    M = x.shape[0]
    out = torch.empty((M, w.shape[0] // 2), dtype=x.dtype, device=x.device)
    if M == 0:
        return out
    # Also checked here, not only when the pass is built: a graph loaded from
    # the compile cache can reach this op after QuACK has been removed.
    if not (quack_swiglu_available() and _shape_ok(x, w)):
        torch.ops._C.silu_and_mul(out, torch.nn.functional.linear(x, w))
        return out
    from quack.gemm_interface import gemm_act

    cfg = _bucket_config(M, w)
    # Explicit config: no autotuning. gemm_act only accepts an explicit config
    # in eager mode, which is how this custom op's body runs.
    gemm_act(
        x,
        w.t(),
        activation="swiglu",
        postact_out=out,
        store_preact=False,
        concat_layout=("B",),
        dynamic_scheduler=cfg.is_dynamic_persistent,
        tuned=False,
        config=cfg,
    )
    return out


def _quack_gemm_swiglu_fake(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.shape[0], w.shape[0] // 2), dtype=x.dtype, device=x.device)


direct_register_custom_op(
    op_name="quack_gemm_swiglu",
    op_func=_quack_gemm_swiglu_impl,
    fake_impl=_quack_gemm_swiglu_fake,
)
