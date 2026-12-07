# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Dense fc1 GEMM with the clamped relu2 and down_proj's NVFP4 input quant in its epilogue.

Without it the dense MLP / shared expert runs fc1 as FlashInfer's CuTe-DSL persistent SM100 NVFP4 GEMM
(`mm_fp4(backend="cute-dsl")`, BF16 out), then `resid_quant.relu2_quant` re-reads that BF16 output.
Here one kernel does both: FlashInfer's kernel with the same mainloop, tile scheduler and tactic
(nvidia/kernels/nemotron_shortcut_fc1_relu2q_sm100.py, a generated port), whose epilogue computes the
GEMM's `bf16(alpha * acc)` and then relu2_quant's FP32 chain (x 0.0625, libdevice tanh as Triton
compiles it, x 16, NaN-propagating max with 0, square, BF16) and its NVFP4 recipe op for op, and stores
the FP4 bytes and the 128x4-swizzled scale factors (zero on the padding rows). Same output bytes.

Per call it uses the tactic the plain call uses (FlashInfer's untuned SM100 choice for the shape). Calls
whose tactic is split-K or swap_ab (another accumulation order / layout), a kernel that fails to compile,
or shapes outside the kernel's rules run the two kernels instead.

Applied only to the FlashInfer build the port was generated from (sha256 of the dense kernel and of its
common module); otherwise one warning per process and the two kernels run.

Warm-up: a kernel compiles in about a second or more, which would stall a serving step. The MLP records the
served M range at construction (1 .. the larger of max_num_batched_tokens and the largest CUDA-graph capture
size); the first call per (N, K, device), i.e. vLLM's profile run, then plans every M of that range and
compiles every kernel the plans use. One line per M range and one `precompiled <M_max> plans` line per
shape; a plan or compile after the warm-up (an M outside the range) is logged as a warning.
"""

import hashlib
import importlib
import inspect
import logging
import time
from typing import cast

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_KERNEL_MODULE = (
    "vllm.models.nemotron_shortcut.nvidia.kernels.nemotron_shortcut_fc1_relu2q_sm100"
)
_FI_KERNEL_MODULE = "flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100"
_FI_COMMON_MODULE = "flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100_common"
# sha256 of dense_blockscaled_gemm_sm100_common.py (the port's base class) in the FlashInfer build of the port
COMMON_FILE_SHA256 = "fe37095a053c5c49d4c14ce29fc8adef894507a40c51e8efcabbeb4e4f2dd82c"

_installed: bool | None = None
_reason = ""
_PLANS: dict = {}  # (m, n, k, device index) -> compiled kernel, or None (fallback)
_COMPILED: dict = {}  # (tactic, l2 policy, device index) -> compiled kernel, or None (failed)
_MISSING = object()
_WARM_M_MAX = 0  # plan + compile M in [1, _WARM_M_MAX] at the first call per shape; 0: compile on first use
_WARM_SRC = ""
_WARMED: set = set()  # (n, k, device index) shapes already warmed
_IN_WARM = False


def note_config() -> None:
    """Record the served M range from the vLLM config being constructed (called by the MLP's __init__)."""
    global _WARM_M_MAX, _WARM_SRC
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    if cfg is None:
        logger.warning(
            "fused fc1 + relu2 + quant: no vLLM config at construction: no warm-up, kernels compile on first use"
        )
        return
    mnbt = int(getattr(cfg.scheduler_config, "max_num_batched_tokens", 0) or 0)
    cc = cfg.compilation_config
    caps = [int(getattr(cc, "max_cudagraph_capture_size", 0) or 0)]
    for name in ("cudagraph_capture_sizes", "decoder_replay_cudagraph_capture_sizes"):
        caps += [int(c) for c in (getattr(cc, name, None) or ())]
    m_max = max(mnbt, *caps)
    if m_max > _WARM_M_MAX:
        _WARM_M_MAX = m_max
        _WARM_SRC = f"max_num_batched_tokens {mnbt}, largest capture size {max(caps)}"


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def install() -> bool:
    """Check the FlashInfer build once per process and log one line (idempotent)."""
    global _installed, _reason
    if _installed is not None:
        return _installed
    try:
        K = importlib.import_module(_KERNEL_MODULE)
        F = importlib.import_module(_FI_KERNEL_MODULE)
        C = importlib.import_module(_FI_COMMON_MODULE)
        # A module without a source file (None) fails in open() and is
        # reported below as not importable.
        got_k = _sha256(cast(str, inspect.getsourcefile(F)))
        got_c = _sha256(cast(str, inspect.getsourcefile(C)))
        from flashinfer.gemm import gemm_base, gemm_mm_fp4_cute_dsl  # noqa: F401

        for name in (
            "_select_sm100_mm_fp4_splitk_tactic",
            "_select_sm100_mm_fp4_cute_dsl_tactic",
            "get_device_sm_count",
            "_SM100_SPLITK_KERNEL_TYPE",
        ):
            getattr(gemm_base, name)
        gemm_mm_fp4_cute_dsl.mm_fp4_l2_policy  # noqa: B018
        K.NemotronShortcutFc1Relu2QGemmKernel  # noqa: B018
    except Exception as e:  # noqa: BLE001
        _installed, _reason = (
            False,
            f"FlashInfer / kernel module not importable ({e!r})",
        )
    else:
        if got_k != K.NEMOTRON_SHORTCUT_C1_SOURCE_SHA256:
            _installed, _reason = (
                False,
                (
                    f"FlashInfer dense kernel sha256 {got_k[:16]} != {K.NEMOTRON_SHORTCUT_C1_SOURCE_SHA256[:16]} (port base)"
                ),
            )
        elif got_c != COMMON_FILE_SHA256:
            _installed, _reason = (
                False,
                (
                    f"FlashInfer dense common sha256 {got_c[:16]} != {COMMON_FILE_SHA256[:16]}"
                ),
            )
        else:
            _installed, _reason = (
                True,
                f"dense kernel {got_k[:16]}, common {got_c[:16]}",
            )
    if _installed:
        logger.info(
            "fused fc1 + relu2 + quant: installed (fc1 GEMM + relu2 + NVFP4 epilogue; FlashInfer %s)",
            _reason,
        )
    else:
        logger.warning(
            "fused fc1 + relu2 + quant: not installed: %s; the GEMM + relu2_quant run",
            _reason,
        )
    return _installed


def usable(up_proj, down_proj) -> bool:
    """up_proj is a bias-free ModelOpt NVFP4 linear on FlashInfer's CuTe-DSL kernel with the default format
    hooks, and down_proj takes a pre-quantized NVFP4 input (checked by the caller: relu2_quant_ok)."""
    try:
        from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
            FlashInferCuteDslNvFp4LinearKernel,
        )
        from vllm.model_executor.layers.quantization.modelopt import FormatScheme
    except Exception:  # noqa: BLE001
        return False
    qm = getattr(up_proj, "quant_method", None)
    kernel = getattr(qm, "kernel", None)
    fmt = getattr(qm, "fmt", None)
    return (
        type(kernel) is FlashInferCuteDslNvFp4LinearKernel
        and fmt is not None
        and type(fmt).apply is FormatScheme.apply
        and getattr(up_proj, "bias", None) is None
        and down_proj is not None
        and install()
    )


def _round128(t):
    return (t + 127) // 128 * 128


def _tactic(m: int, n: int, k: int, device: torch.device):
    """(tactic, why): the tactic the plain mm_fp4(backend="cute-dsl") call runs for this (M, N, K)."""
    from flashinfer.gemm import gemm_base as gb

    sm_count = gb.get_device_sm_count(device)
    minor = torch.cuda.get_device_capability(device)[1]
    sk = gb._select_sm100_mm_fp4_splitk_tactic(m, n, k, sm_count, True, minor)
    if sk:
        return sk, "untuned split-K selector"
    return gb._select_sm100_mm_fp4_cute_dsl_tactic(m, n, k, sm_count, 16), "untuned"


def _compile(tactic, l2: str | None, dev: int):
    key = (tactic, l2, dev)
    if key in _COMPILED:
        return _COMPILED[key]
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr
    from flashinfer.cute_dsl.utils import get_max_active_clusters

    K = importlib.import_module(_KERNEL_MODULE)
    mma_tiler_mn, cluster_shape_mn, _, use_prefetch, _, slot = tactic
    t0 = time.perf_counter()
    try:
        gemm = K.NemotronShortcutFc1Relu2QGemmKernel(
            16,
            mma_tiler_mn,
            cluster_shape_mn,
            use_prefetch,
            True,
            None,
            mma_inst_tile_k=slot or 4,
            a_l2_evict_first=l2 == "a_ef",
            b_l2_evict_first=l2 == "b_ef",
            a_l2_evict_last=l2 == "ab_el",
            b_l2_evict_last=l2 == "ab_el",
        )
        mac = get_max_active_clusters(cluster_shape_mn[0] * cluster_shape_mn[1])
        sym_m, sym_k, sym_n, sym_nh, sym_s = (cute.sym_int() for _ in range(5))
        fake = cute.runtime.make_fake_compact_tensor
        a_fake = fake(
            cutlass.Uint8, (sym_m, sym_k), stride_order=(1, 0), assumed_align=32
        )
        b_fake = fake(
            cutlass.Uint8, (sym_n, sym_k), stride_order=(1, 0), assumed_align=32
        )
        q_fake = fake(
            cutlass.Uint8, (sym_m, sym_nh), stride_order=(1, 0), assumed_align=16
        )
        a_sf_ptr = make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, 16)
        b_sf_ptr = make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, 16)
        alpha_fake = fake(cutlass.Float32, (1,), assumed_align=4)
        sfo_fake = fake(cutlass.Uint8, (sym_s,), assumed_align=16)
        gs_fake = fake(cutlass.Float32, (1,), assumed_align=4)
        stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        compiled = cute.compile(
            gemm.nemotron_shortcut_wrapper,
            a_fake,
            b_fake,
            q_fake,
            1,
            1,
            1,
            1,
            a_sf_ptr,
            b_sf_ptr,
            alpha_fake,
            sfo_fake,
            gs_fake,
            mac,
            stream_fake,
            options="--opt-level 2 --enable-tvm-ffi",
        )
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "fused fc1 + relu2 + quant: compile failed for tactic %s (l2 %s): %r; these calls stay unfused",
            tactic,
            l2,
            e,
        )
        compiled = None
    _COMPILED[key] = compiled
    if not _IN_WARM:
        logger.log(
            logging.WARNING if _WARM_M_MAX else logging.INFO,
            "fused fc1 + relu2 + quant: lazy compile of tactic %s (l2 %s) on device %s in %.2f s%s",
            tactic,
            l2,
            dev,
            time.perf_counter() - t0,
            " (outside the warm-up)" if _WARM_M_MAX else "",
        )
    return compiled


def _plan_one(m: int, n: int, k: int, device: torch.device):
    """(compiled kernel or None, tactic, l2 policy, why) for one shape; compiles on a cache miss."""
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import mm_fp4_l2_policy

    tac, why = _tactic(m, n, k, device)
    compiled, l2 = None, None
    if not (isinstance(tac, tuple) and len(tac) == 6):
        why = f"{why}: unexpected tactic"
    elif tac[4] != "sm100":  # split-K ("sm100sk") or another kernel family
        why = f"{why}: kernel {tac[4]} (fallback)"
    elif tac[2]:
        why = f"{why}: swap_ab (fallback)"
    elif tac[0][0] not in (128, 256) or n % 64 or k % 64:
        why = f"{why}: tile / shape outside the fused rules (fallback)"
    else:
        l2 = mm_fp4_l2_policy(m, tac[0], False, "sm100")
        compiled = _compile(tac, l2, device.index)
        if compiled is None:
            why = f"{why}: compile failed (fallback)"
    return compiled, tac, l2, why


def _warm(n: int, k: int, device: torch.device) -> None:
    """Plan every M in [1, _WARM_M_MAX] for this (N, K, device) and compile every kernel the plans use."""
    global _IN_WARM
    dev = device.index
    _WARMED.add((n, k, dev))
    t0 = time.perf_counter()
    had = set(_COMPILED)
    runs: list = []  # [m_lo, m_hi (exclusive), tactic, l2, fused, why]
    _IN_WARM = True
    try:
        for m in range(1, _WARM_M_MAX + 1):
            compiled, tac, l2, why = _plan_one(m, n, k, device)
            _PLANS[(m, n, k, dev)] = compiled
            state = (tac, l2, compiled is not None, why)
            if runs and tuple(runs[-1][2:]) == state:
                runs[-1][1] = m + 1
            else:
                runs.append([m, m + 1, *state])
    finally:
        _IN_WARM = False
    for lo, hi, tac, l2, fused, why in runs:
        logger.info(
            "fused fc1 + relu2 + quant: M %d..%d N %d K %d tactic %s l2 %s -> %s (%s)",
            lo,
            hi - 1,
            n,
            k,
            tac,
            l2,
            "fused" if fused else "unfused",
            why,
        )
    new = [key for key in _COMPILED if key not in had]
    n_fused = sum(hi - lo for lo, hi, _, _, fused, _ in runs if fused)
    logger.info(
        "fused fc1 + relu2 + quant: precompiled %d plans for N %d K %d on device %s (M 1..%d: %s): %d fused, %d unfused, "
        "%d M ranges, %d kernels in use, %d compiled now (%d failed) in %.1f s",
        _WARM_M_MAX,
        n,
        k,
        dev,
        _WARM_M_MAX,
        _WARM_SRC,
        n_fused,
        _WARM_M_MAX - n_fused,
        len(runs),
        len({(r[2], r[3]) for r in runs if r[4]}),
        len(new),
        sum(_COMPILED[key] is None for key in new),
        time.perf_counter() - t0,
    )


def plan(m: int, n: int, k: int, device: torch.device):
    """The compiled fused kernel for this shape, or None (the two kernels)."""
    key = (m, n, k, device.index)
    compiled = _PLANS.get(key, _MISSING)
    if compiled is not _MISSING:
        return compiled
    warmed = (n, k, device.index) in _WARMED
    if _WARM_M_MAX and not warmed:
        _warm(n, k, device)
        compiled = _PLANS.get(key, _MISSING)
        if compiled is not _MISSING:
            return compiled
        warmed = True
    compiled, tac, l2, why = _plan_one(m, n, k, device)
    _PLANS[key] = compiled
    logger.log(
        logging.WARNING if warmed else logging.INFO,
        "fused fc1 + relu2 + quant: M %d N %d K %d tactic %s l2 %s -> %s (%s)%s",
        m,
        n,
        k,
        tac,
        l2,
        "fused" if compiled is not None else "unfused",
        why,
        f"; outside the precompiled M range 1..{_WARM_M_MAX}" if warmed else "",
    )
    return compiled


def fc1_relu2q(
    a: torch.Tensor,
    w: torch.Tensor,
    a_sf: torch.Tensor,
    w_sf: torch.Tensor,
    alpha: torch.Tensor,
    gs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """relu2_quant(mm_fp4(a, w^T)) in one kernel: a [M, K/2] u8 (NVFP4 activation, 128x4 scales
    a_sf), w [N, K/2] u8 (weight, scales w_sf, as the NVFP4 linear holds them), alpha (1,), gs = down_proj's
    input_global_scale_inv. Returns (q [M, N/2] u8, sf [round128(M), N/16] u8) as relu2_quant does."""
    m, n, k = a.shape[0], w.shape[0], a.shape[1] * 2
    ok = m > 0 and alpha.numel() == 1 and gs.numel() == 1 and gs.dtype == torch.float32
    compiled = plan(m, n, k, a.device) if ok else None
    if compiled is None:
        from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

        from .resid_quant import relu2_quant

        out = flashinfer_scaled_fp4_mm(
            a, w, a_sf, w_sf, alpha, torch.bfloat16, backend="cute-dsl"
        )
        return relu2_quant(out, gs)
    q = a.new_empty((m, n // 2), dtype=torch.uint8)
    sf = a.new_empty((_round128(m), n // 16), dtype=torch.uint8)
    compiled(
        a,
        w,
        q,
        (m + 127) // 128,
        (n + 127) // 128,
        (k // 16 + 3) // 4,
        a_sf.data_ptr(),
        w_sf.data_ptr(),
        alpha.reshape(1),
        sf.view(-1),
        gs.reshape(1),
    )
    return q, sf


def _fc1_relu2q_fake(a, w, a_sf, w_sf, alpha, gs):
    m, n = a.shape[0], w.shape[0]
    return (
        a.new_empty((m, n // 2), dtype=torch.uint8),
        a.new_empty((_round128(m), n // 16), dtype=torch.uint8),
    )


_OP_REGISTERED = False


def register_op() -> None:
    global _OP_REGISTERED
    if _OP_REGISTERED:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="nemotron_shortcut_c1_fc1_relu2q",
        op_func=fc1_relu2q,
        mutates_args=[],
        fake_impl=_fc1_relu2q_fake,
    )
    _OP_REGISTERED = True
