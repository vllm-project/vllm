# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Env-gated SM90a target BF16 decode GEMM fast path (`ERGO_SM90_TARGET_GEMM`).

Accelerates Ergo's 190-250+ per-step unquantized BF16 projections at low decode
batch sizes using pure SM90a `CpAsyncWarpSplitKKernel` (`cp.async` with L2
`evict_first` + `ldmatrix.x4` + `mma.sync.m16n8k16` + PDL, zero cluster
barriers) — or optionally `Unpooler` for `M <= 16`:
  - `attention.wo` ([8192, 1024], 64 layers) -> 256 CTAs (output=32)
  - `attention.wqkv` ([1280/2560, 8192], 64 layers, when QKV_FRONT is off) ->
    80/160 CTAs (output=16)
  - `shared_expert.up_proj` ([1024/2048, 8192], 63 layers) -> 64/128 CTAs (output=16)
  - `shared_expert.down_proj` ([8192, 512/1024], 63 layers) -> 256 CTAs (output=32)
  - `feed_forward.up` / `feed_forward.down` (layer 0 dense MLP)

On H200 SM90a, `WarpSplitK` outperforms `Unpooler` (which uses 4 waves without
`cp.async` weight staging). Use `ERGO_SM90_TARGET_GEMM=warp` on H200 SM90a.

Env modes:
  ERGO_SM90_TARGET_GEMM=0        disabled (default)
  ERGO_SM90_TARGET_GEMM=warp     pure WarpSplitK for MIN_M..MAX_M (1..64), no Unpooler
  ERGO_SM90_TARGET_GEMM=1        legacy: Unpooler (M<=16) + WarpSplitK (17..MAX_M)
  ERGO_SM90_TARGET_GEMM=unpooler legacy: Unpooler only for M<=16

Additional knobs:
  ERGO_SM90_TARGET_GEMM_MIN_M    minimum M for WarpSplitK (default 1)
  ERGO_SM90_TARGET_GEMM_MAX_M    max M for WarpSplitK (64 in warp mode, 32 else)
  ERGO_SM90_TARGET_GEMM_WQKV     include attention.wqkv in warp mode (default 1)

Queries stay 100% BF16; weights are read in-place with zero extra HBM memory.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

logger = init_logger(__name__)

_SUPPORTED_MODES = ("1", "unpooler", "warp", "hybrid")


def sm90_target_gemm_mode() -> str:
    mode = os.environ.get("ERGO_SM90_TARGET_GEMM", "0").strip().lower()
    return mode if mode in _SUPPORTED_MODES else "0"


def _warp_m_bounds(mode: str) -> tuple[int, int]:
    default_max = 64 if mode == "warp" else 32
    try:
        min_m = max(1, int(os.environ.get("ERGO_SM90_TARGET_GEMM_MIN_M", "1")))
    except ValueError:
        min_m = 1
    try:
        max_m = max(
            min_m,
            min(
                128,
                int(os.environ.get("ERGO_SM90_TARGET_GEMM_MAX_M", str(default_max))),
            ),
        )
    except ValueError:
        max_m = default_max
    return min_m, max_m


def _pick_unpooler_shape(n: int, k: int):
    from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.policy import (
        OPROJ,
        UnpoolerShape,
    )

    if n == 8192 and k == 1024:
        return OPROJ
    if n == 8192 and k == 512:
        return OPROJ._replace(kw=128)
    if n in (1024, 2048) and k == 8192:
        return UnpoolerShape(2, 512, 1, OPROJ.token_tile)
    if n == 8192 and k == 2048:
        return OPROJ._replace(kw=256)
    return None


def _sm90_warp_tactic(m: int, n: int, k: int, sms: int):
    """H200 SM90a WarpSplitK tactic: use output=16 for narrow N<=2560 to double
    SM occupancy on shared_up/wqkv (64-160 CTAs), output=32 for wide N=8192
    (256 CTAs = 2 full waves on 132 SMs), and deepest resident cp.async ring."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.warp_splitk import (
        _CTA_RESERVED_SMEM,
        _SM_SMEM_BYTES,
        WarpSplitKTactic,
        _smem_bytes,
        check_tactic,
    )

    if n <= 2560:
        output = 16
    elif n % 32 == 0 and n // 32 <= 2 * sms:
        output = 32
    else:
        output = 16
    token = 8 if m <= 8 else 16 if m <= 16 else 32
    k_tile = 256 if k % 256 == 0 and k // 256 != 2 else 128
    ctas = (n // output) * -(-m // token)
    resident = max(1, -(-ctas // sms))
    best = None
    for stages in range(2, min(16, k // k_tile) + 1):
        t = WarpSplitKTactic(output, token, k_tile, stages, 2)
        if resident * (_smem_bytes(t) + _CTA_RESERVED_SMEM) <= _SM_SMEM_BYTES:
            best = t
    if best is None:
        best = WarpSplitKTactic(output, token, k_tile, 2, 2)
    check_tactic(best, n, k)
    return best


class _DynamicWarpSplitKRunner:
    """Thin wrapper around `compile_warp_splitk` supporting M=1..128 (bypassing
    PreparedWarpSplitK's M<=32 cap; CpAsyncWarpSplitKKernel natively tiles Y by
    ceil_div(M, token_tile) with full row bounds checking)."""

    def __init__(self, weight: torch.Tensor, tactics: dict[int, object]) -> None:
        import cuda.bindings.driver as cuda_drv

        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm import (  # noqa: E501
            warp_splitk as _wsk,
        )

        self._cuda = cuda_drv
        self._view = _wsk._view
        n, k = int(weight.shape[0]), int(weight.shape[1])
        index = weight.device.index
        # Deduplicate compilation across M values sharing the same tactic (usually 3).
        unique_codes = {
            t: _wsk.compile_warp_splitk(index, n, k, t) for t in set(tactics.values())
        }
        self.codes = {m: unique_codes[t] for m, t in tactics.items()}
        self.weight_view = _wsk._view(weight)

    def run(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        code = self.codes[int(x.shape[0])]
        stream = self._cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        bias = self._view(out[0])
        code(
            self.weight_view,
            self._view(x, dynamic_m=True),
            bias,
            self._view(out, dynamic_m=True),
            stream,
        )
        return out


class _Sm90TargetLinearMethod(UnquantizedLinearMethod):
    """UnquantizedLinearMethod subclass using WarpSplitK (and optional Unpooler)."""

    def __init__(self, inner: UnquantizedLinearMethod, mode: str, role: str) -> None:
        self.inner = inner
        self.mode = mode
        self.role = role
        self._min_m, self._max_m = _warp_m_bounds(mode)
        self._weight_ref: torch.Tensor | None = None
        self._unpooler: Any = None
        self._warp_engine: _DynamicWarpSplitKRunner | None = None
        self._warp_rows: range = range(0)

    def __getattr__(self, name: str):
        return getattr(self.__dict__["inner"], name)

    def _precompile(self, weight: torch.Tensor) -> None:
        """Compile engines once during eager profile_run (before graph capture)."""
        if self._weight_ref is weight or torch.cuda.is_current_stream_capturing():
            return
        if (
            not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or weight.dim() != 2
            or not weight.is_contiguous()
        ):
            return
        self._weight_ref = weight
        self._unpooler = None
        self._warp_engine = None
        self._warp_rows = range(0)
        n, k = int(weight.shape[0]), int(weight.shape[1])

        # 1. Legacy Unpooler only when explicitly NOT in pure `warp` mode.
        if self.mode != "warp":
            shape = _pick_unpooler_shape(n, k)
            if shape is not None:
                try:
                    from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.gemm.unpooler import (  # noqa: E501
                        Unpooler,
                    )

                    if Unpooler.unsupported(weight, shape) is None:
                        self._unpooler = Unpooler(
                            weight, None, shape=shape, rows=(1, 9)
                        )
                        logger.info_once(
                            "ERGO_SM90_TARGET_GEMM Unpooler LIVE for %s [%d, %d] "
                            "(shape=%s)",
                            self.role,
                            n,
                            k,
                            repr(shape[:3]),
                        )
                except Exception as exc:
                    logger.warning_once(
                        "ERGO_SM90_TARGET_GEMM Unpooler fallback for %s [%d, %d]: %s",
                        self.role,
                        n,
                        k,
                        repr(exc),
                    )

        # 2. Pure SM90a CpAsyncWarpSplitKKernel across all warp_eligible roles.
        if self.mode != "unpooler" and weight.data_ptr() % 32 == 0:
            lo = self._min_m if self.mode == "warp" else max(17, self._min_m)
            hi = self._max_m
            if lo <= hi:
                rows = range(lo, hi + 1)
                try:
                    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm import (  # noqa: E501
                        decode as _k3_decode,
                    )

                    if _k3_decode.warp_eligible(n, k):
                        sms = torch.cuda.get_device_properties(
                            weight.device
                        ).multi_processor_count
                        tactics = {cm: _sm90_warp_tactic(cm, n, k, sms) for cm in rows}
                        self._warp_engine = _DynamicWarpSplitKRunner(weight, tactics)
                        self._warp_rows = rows
                        sample_t = tactics[lo]
                        logger.info_once(
                            "ERGO_SM90_TARGET_GEMM WarpSplitK LIVE for %s [%d, %d] "
                            "(M=%d..%d, sample=%s)",
                            self.role,
                            n,
                            k,
                            lo,
                            hi,
                            repr(sample_t),
                        )
                except Exception as exc:
                    logger.warning_once(
                        "ERGO_SM90_TARGET_GEMM WarpSplitK fallback for %s [%d, %d]: %s",
                        self.role,
                        n,
                        k,
                        repr(exc),
                    )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = layer.weight
        if not isinstance(weight, torch.Tensor):
            return self.inner.apply(layer, x, bias)
        # Pre-compile during eager profile_run (even when m > max_m) so weights are at
        # final data_ptr() and all engines are ready before CUDA graph capture.
        if (
            self._weight_ref is not weight
            and not torch.cuda.is_current_stream_capturing()
        ):
            self._precompile(weight)

        if (
            bias is not None
            or x.dim() != 2
            or x.dtype != torch.bfloat16
            or not x.is_cuda
        ):
            return self.inner.apply(layer, x, bias)
        m = int(x.shape[0])
        if (
            m <= 0
            or m > self._max_m
            or self._weight_ref is None
            or self._weight_ref is not weight
        ):
            return self.inner.apply(layer, x, bias)

        direct_out = getattr(layer, "_sm90_direct_out", None)

        if self.mode != "warp" and m <= 16 and self._unpooler is not None:
            xc = x if x.is_contiguous() else x.contiguous()
            if xc.data_ptr() % 16 == 0:
                if (
                    direct_out is not None
                    and direct_out.shape == (m, self._unpooler.n)
                    and direct_out.dtype == x.dtype
                    and direct_out.device == x.device
                    and direct_out.is_contiguous()
                    and direct_out.data_ptr() % 16 == 0
                ):
                    out = direct_out
                else:
                    out = torch.empty(
                        (m, self._unpooler.n), dtype=x.dtype, device=x.device
                    )
                if out.data_ptr() % 16 == 0:
                    return self._unpooler.run(xc, out)

        if m in self._warp_rows and self._warp_engine is not None:
            xc = x if x.is_contiguous() else x.contiguous()
            if xc.data_ptr() % 32 == 0:
                n_out = int(weight.shape[0])
                if (
                    direct_out is not None
                    and direct_out.shape == (m, n_out)
                    and direct_out.dtype == x.dtype
                    and direct_out.device == x.device
                    and direct_out.is_contiguous()
                    and direct_out.data_ptr() % 32 == 0
                ):
                    out = direct_out
                else:
                    out = torch.empty((m, n_out), dtype=x.dtype, device=x.device)
                if out.data_ptr() % 32 == 0:
                    return self._warp_engine.run(xc, out)

        return self.inner.apply(layer, x, bias)


def install_sm90_target_gemm(model: torch.nn.Module) -> int:
    """Wrap eligible Ergo target BF16 linears (wo, shared up/down, dense, wqkv)."""
    mode = sm90_target_gemm_mode()
    if mode == "0":
        return 0
    include_wqkv = mode == "warp" and os.environ.get(
        "ERGO_SM90_TARGET_GEMM_WQKV", "1"
    ).strip() not in ("0", "false", "False")
    installed = 0
    for name, sub in model.named_modules():
        if not isinstance(sub, LinearBase):
            continue
        if not (
            name.endswith(".wo")
            or (include_wqkv and name.endswith(".wqkv"))
            or name.endswith(".shared_expert.up_proj")
            or name.endswith(".shared_expert.down_proj")
            or name.endswith(".feed_forward.up")
            or name.endswith(".feed_forward.down")
        ):
            continue
        method = getattr(sub, "quant_method", None)
        if type(method) is not UnquantizedLinearMethod:
            continue
        role = name.split(".")[-1]
        sub.quant_method = _Sm90TargetLinearMethod(method, mode, role)
        installed += 1
    if installed:
        min_m, max_m = _warp_m_bounds(mode)
        logger.info_once(
            "ERGO_SM90_TARGET_GEMM=%s installed on %d Ergo target BF16 linears "
            "(M=%d..%d, wqkv=%s)",
            mode,
            installed,
            min_m,
            max_m,
            include_wqkv,
        )
    return installed
