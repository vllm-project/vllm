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
  decode GEMMs. The compile pass only uses this op on compile ranges whose
  smallest batch is `PassConfig.quack_swiglu_min_tokens` or more.
- No runtime autotuning: configs come from a fixed M-bucket table, so a new
  row count never triggers benchmarking. QuACK compiles one kernel per config
  (M is symbolic), so at most four compiles happen, all before CUDA graph
  capture.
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
    # Measured on SM100 (B200) and SM103 (B300) only.
    if not current_platform.is_device_capability_family(100):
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


def _bucket_config(M: int):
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

    cfg = _bucket_config(M)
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
