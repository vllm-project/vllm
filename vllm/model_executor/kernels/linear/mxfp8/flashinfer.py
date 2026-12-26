# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
import os

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    mxfp8_e4m3_quantize,
    swizzle_mxfp8_scale,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils import flashinfer as vllm_flashinfer
from vllm.utils.flashinfer import has_flashinfer, has_flashinfer_cutedsl
from vllm.utils.math_utils import round_up

from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig

logger = init_logger(__name__)


def _check_mm_mxfp8_shape(weight_shape: tuple[int, int]) -> tuple[bool, str | None]:
    N, K = weight_shape
    if K < 128:
        return False, f"mm_mxfp8 requires K >= 128, got K={K}."
    if K % MXFP8_BLOCK_SIZE != 0:
        return (
            False,
            f"mm_mxfp8 requires K to be divisible by {MXFP8_BLOCK_SIZE}, got K={K}.",
        )
    if N < 128:
        return False, f"mm_mxfp8 requires N >= 128, got N={N}."
    return True, None


def _pad_n(
    weight: torch.Tensor, weight_scale: torch.Tensor, multiple: int, kernel: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad N, the rows of `weight` [N, K] and of its unswizzled scale
    [N, K / 32], to a multiple of `multiple`. The padded rows compute zeros,
    which the kernel slices off its output."""
    n = weight.shape[0]
    padded_n = round_up(n, multiple)
    if padded_n == n:
        return weight, weight_scale
    logger.info_once(
        "Padding N from %d to %d for the %s MXFP8 linear kernel.", n, padded_n, kernel
    )
    padded_weight = weight.new_zeros((padded_n, weight.shape[1]))
    padded_weight[:n] = weight
    padded_scale = weight_scale.new_zeros((padded_n, weight_scale.shape[1]))
    padded_scale[:n] = weight_scale
    return padded_weight, padded_scale


class FlashInferCutlassMxfp8LinearKernel(Mxfp8LinearKernel):
    """MXFP8 W8A8 GEMM via FlashInfer CUTLASS (SM100+)."""

    backend = "flashinfer_cutlass"

    supports_pre_processed_weights = True

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not (
            current_platform.is_cuda() and current_platform.has_device_capability(100)
        ):
            return False, "requires >=sm_100 (Blackwell)"
        if not has_flashinfer():
            return False, "requires FlashInfer"
        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        can_implement, reason = _check_mm_mxfp8_shape(c.weight_shape)
        if not can_implement:
            return False, reason
        N, _ = c.weight_shape
        if current_platform.is_device_capability_family(120) and N % 32 != 0:
            return (
                False,
                f"mm_mxfp8 on SM12x requires N to be divisible by 32, got N={N}.",
            )
        return True, None

    def input_quant_key(self) -> QuantKey:
        # Activations use FlashInfer's F8_128x4 swizzled scale layout.
        return kMxfp8Dynamic

    # The CUTLASS MXFP8 GEMM requires N (output features) to be a multiple of 32.
    _N_ALIGNMENT = 32

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data  # [N, K]
        N, K = weight.shape

        scale_k = K // MXFP8_BLOCK_SIZE
        weight_scale_2d = layer.weight_scale.data[:N, :scale_k].contiguous()
        weight, weight_scale_2d = _pad_n(
            weight, weight_scale_2d, self._N_ALIGNMENT, "FlashInfer CUTLASS"
        )
        weight_scale_swizzled = swizzle_mxfp8_scale(
            weight_scale_2d, M=weight.shape[0], K=K
        )

        replace_parameter(layer, "weight", weight.contiguous())
        replace_parameter(layer, "weight_scale", weight_scale_swizzled.contiguous())

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = layer.weight  # [N padded to a multiple of 32, K]
        weight_scale = layer.weight_scale
        padded_n, K = weight.shape
        N = layer.output_size_per_partition

        qa = as_quantized_activation(x, self.input_quant_key())
        if qa is not None:
            input_mxfp8, input_scale = qa.data, qa.scale
            out_dtype, input_shape = qa.orig_dtype, qa.orig_shape
        else:
            assert isinstance(x, torch.Tensor)
            out_dtype, input_shape = layer.params_dtype, x.shape
            input_mxfp8, input_scale = mxfp8_e4m3_quantize(
                x.view(-1, K), is_sf_swizzled_layout=True
            )

        if not weight.is_contiguous():
            weight = weight.contiguous()

        output = vllm_flashinfer.mm_mxfp8(
            input_mxfp8,
            weight.t(),
            input_scale,
            weight_scale,
            out_dtype=out_dtype,
            backend="cutlass",
        )
        if padded_n != N:
            output = output[:, :N].contiguous()

        if bias is not None:
            output = output + bias

        output_shape = (*input_shape[:-1], N)
        return output.view(output_shape)


class FlashInferCutedslMxfp8LinearKernel(Mxfp8LinearKernel):
    """MXFP8 W8A8 GEMM via FlashInfer CuTe-DSL (SM100/SM103)."""

    backend = "flashinfer_cutedsl"

    supports_pre_processed_weights = True

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
        ):
            return False, "requires sm_100/sm_103 (Blackwell)"
        if not has_flashinfer_cutedsl():
            return False, "requires FlashInfer CuTe-DSL module"
        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        return _check_mm_mxfp8_shape(c.weight_shape)

    def input_quant_key(self) -> QuantKey:
        # Activations use FlashInfer's F8_128x4 swizzled scale layout.
        return kMxfp8Dynamic

    # The CuTe-DSL MXFP8 GEMM stores its bf16/fp16 output with TMA, which needs
    # 16-byte aligned rows, so N must be a multiple of 8.
    _N_ALIGNMENT = 8

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data  # [N, K]
        N, K = weight.shape

        scale_k = K // MXFP8_BLOCK_SIZE
        weight_scale_2d = layer.weight_scale.data[:N, :scale_k].contiguous()
        weight, weight_scale_2d = _pad_n(
            weight, weight_scale_2d, self._N_ALIGNMENT, "FlashInfer CuTe-DSL"
        )
        weight_scale_swizzled = swizzle_mxfp8_scale(
            weight_scale_2d, M=weight.shape[0], K=K
        )

        # Store weight column-major [K, N] as mm_mxfp8 expects for operand B.
        replace_parameter(layer, "weight", weight.contiguous().t())
        replace_parameter(layer, "weight_scale", weight_scale_swizzled.contiguous())
        # The fixed prefill tactics (_K31_TACTICS_PF) stand in for autotuning:
        # off where FlashInfer autotuning picks the tactics.
        vllm_config = get_current_vllm_config_or_none()
        layer.k31_prefill_tactics = not (
            vllm_config is not None
            and vllm_config.kernel_config.enable_flashinfer_autotune
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = layer.weight  # [K, N padded to a multiple of 8], column-major
        weight_scale = layer.weight_scale
        K, padded_n = weight.shape
        N = layer.output_size_per_partition

        qa = as_quantized_activation(x, self.input_quant_key())
        if qa is not None:
            input_mxfp8, input_scale = qa.data, qa.scale
            out_dtype, input_shape = qa.orig_dtype, qa.orig_shape
        else:
            assert isinstance(x, torch.Tensor)
            out_dtype, input_shape = layer.params_dtype, x.shape
            x2 = x.view(-1, K)
            fast = _k31_fast_quant(x2)  # opt-in: K31_MXFP8_FASTQ=1
            if fast is not None:
                input_mxfp8, input_scale = fast
            else:
                input_mxfp8, input_scale = mxfp8_e4m3_quantize(
                    x2, is_sf_swizzled_layout=True
                )

        output = None
        if getattr(layer, "dep_decode", False):
            # Kimi K3 DEP decode linears: the split-K / cuBLASLt engine of k7.MX_TABLE
            # where it has one (VLLM_KIMI_K3_DEP_SPLITK_GEMMS)
            from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm import k7

            output = k7.mx_linear(
                input_mxfp8, weight, input_scale, weight_scale, out_dtype
            )
        if (
            output is None
            and _K31_PF_K3
            and _k31_k3.enabled(input_mxfp8.shape[0], N, K, out_dtype)
        ):
            # opt-in K31_PF_K3=1 (PF-CUTE): prefill rows on the
            # mixed-cluster / M-group-raster CuTe GEMM (bitwise)
            output = _k31_k3.mm(
                input_mxfp8, weight, input_scale, weight_scale, out_dtype
            )
        if output is None:
            output = _k31_tactic_mm(
                input_mxfp8,
                weight,
                input_scale,
                weight_scale,
                out_dtype,
                dep=getattr(layer, "dep_decode", False),
            )
        if output is None:
            backend = _k31_prefill_backend(
                input_mxfp8, weight, input_scale, weight_scale, out_dtype, N, K
            )
            if backend == "cute-dsl" and getattr(layer, "k31_prefill_tactics", False):
                output = _k31_prefill_tactic_mm(
                    input_mxfp8, weight, input_scale, weight_scale, out_dtype
                )
            if output is None:
                output = vllm_flashinfer.mm_mxfp8(
                    input_mxfp8,
                    weight,
                    input_scale,
                    weight_scale,
                    out_dtype=out_dtype,
                    backend=backend,
                )
        if padded_n != N:
            output = output[:, :N].contiguous()

        if bias is not None:
            output = output + bias

        output_shape = (*input_shape[:-1], N)
        return output.view(output_shape)


# K31_MXFP8_TACTICS (default on in the Kimi K3 hybrid decode,
# VLLM_KIMI_K3_HYBRID_EP_MOE, else off): fixed cute-dsl tactics for the Kimi K3.1
# NVFP4 checkpoint's MXFP8 linears at decode rows, picked by timing every valid
# tactic with cold weights (the untuned default and the autotuner, which profiles one
# hot weight, pick slower ones there). Output equals the default tactic's bit for bit
# at the timed rows. {(N, K): [(max rows, tactic), ...]}, applied for
# 33 <= rows <= 80.
# K31_MXFP8_FASTQ (default as K31_MXFP8_TACTICS): decode-row activation quantization
# by k31_mxfp8q (the CuTe-DSL quantizer's arithmetic, laid out over the real rows);
# checked bitwise against mxfp8_e4m3_quantize on the first eager call per width, which
# falls back to the stock quantizer on any difference.
# [Kimi K3] Opt-in (K31_PF_K3=1, rows >= K31_PF_K3_MIN, default 6656):
# PF-CUTE's CuTe GEMM for the TP1 prefill shapes KDA in_proj and shared gate_up
# (k31_k3.py: mixed (4,2)/(2,1) clusters + M-group raster; bitwise to cute-dsl/cuDNN).
_K31_PF_K3 = __import__("os").environ.get("K31_PF_K3") == "1"
if _K31_PF_K3:
    from . import k31_k3 as _k31_k3
_K31_HYB_DEFAULT = (
    "1" if __import__("vllm.envs").envs.VLLM_KIMI_K3_HYBRID_EP_MOE else "0"
)
_K31_FASTQ = __import__("os").environ.get("K31_MXFP8_FASTQ", _K31_HYB_DEFAULT) == "1"
_K31_FASTQ_OK: dict = {}


def _k31_fast_quant(x2):
    if not _K31_FASTQ or x2.dtype != torch.bfloat16 or not x2.is_contiguous():
        return None
    rows, width = x2.shape
    if width % 128 or not 0 < rows <= 256 or x2.data_ptr() % 16:
        return None
    from vllm.model_executor.layers.fused_moe import k31_mxfp8q

    ok = _K31_FASTQ_OK.get(width)
    if ok is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        q0, s0 = mxfp8_e4m3_quantize(x2, is_sf_swizzled_layout=True)
        q1, s1 = k31_mxfp8q.mxfp8_quant(x2)
        ok = torch.equal(q0.view(torch.uint8), q1.view(torch.uint8)) and torch.equal(
            s0.view(torch.uint8), s1.view(torch.uint8)
        )
        _K31_FASTQ_OK[width] = ok
        from vllm.logger import init_logger

        init_logger(__name__).info("K31_MXFP8_FASTQ: K=%d rows=%d %s", width, rows,
                    "bitwise equal, on" if ok else "differs, off")  # fmt: skip
        return q0, s0
    return k31_mxfp8q.mxfp8_quant(x2) if ok else None


_K31_TACTICS = {
    (7168, 12288): [(80, ((256, 64), (2, 2), True, True, 1))],  # KDA o_proj
    (49376, 7168): [
        (64, ((256, 64), (4, 1), True, False, 1)),  # KDA in_proj
        (80, ((256, 128), (2, 1), True, False, 1)),
    ],
    (12288, 7168): [
        (64, ((256, 64), (2, 1), True, False, 1)),  # shared gate_up
        (80, ((256, 128), (2, 1), True, False, 1)),
    ],
    (7168, 6144): [(80, ((128, 64), (1, 4), False, True, 1))],  # shared down
}
# Opt-in (K31_MXFP8_TACTICS_HYB=1): fixed tactics for the hybrid decode's TP8 MXFP8
# shards at group rows, picked from a cold-weight sweep of every valid tactic on GB300
# (output bitwise equal to the default tactic at every swept row).
# {(N, K): [(min rows, max rows, tactic), ...]}; rows outside every range keep the
# default.
_K31_TACTICS_HYB = {
    # TP8 shared gate_up slice
    (1536, 7168): [(33, 288, ((256, 64), (2, 1), True, False, 1))],
    # KDA in_proj TP8 (6144 + f_a 128 + beta 12, padded by the model to 6288).
    (6288, 7168): [
        (18, 32, ((128, 16), (1, 1), True, False, 1)),
        (33, 126, ((128, 64), (1, 4), False, True, 1)),
        (127, 192, ((256, 64), (2, 1), True, False, 1)),
        (193, 252, ((256, 128), (2, 4), False, True, 1)),
        (253, 288, ((256, 192), (4, 1), False, True, 1)),
    ],
    (7168, 1536): [
        (33, 60, ((128, 64), (1, 1), True, False, 1)),  # KDA o_proj TP8
        (61, 84, ((128, 64), (2, 1), True, False, 1)),
        (85, 126, ((128, 64), (1, 1), False, False, 1)),
        (127, 252, ((256, 128), (2, 1), False, False, 1)),
        (253, 288, ((256, 64), (4, 1), True, False, 1)),
    ],
    # TP8 shared down slice
    (7168, 768): [
        (33, 95, ((128, 64), (1, 1), True, False, 1)),
        (96, 120, ((128, 64), (1, 1), False, False, 1)),
        (241, 288, ((128, 64), (1, 1), True, False, 1)),
    ],
}
# The DEP (TP1) decode step's shared expert above the 80-row cap of _K31_TACTICS (DEP
# decode rows B x (1 + draft tokens) up to 288), for the linears the DEP decode build
# tags (`layer.dep_decode`): fixed cute-dsl tactics from a cold-weight sweep of every
# valid tactic on GB300 at 78-288 rows, each output bitwise equal to the default
# tactic's. us default -> tactic:
#   gate_up 12288x7168: 96-120 rows 18.8-19.0 -> 17.9; 144-240 rows 27.8-28.5 ->
#     19.5-19.9; 288 rows 27.9 -> 26.7
#   down 7168x6144: 96-120 rows 13.1-13.3 -> 10.3-10.4; 144-240 rows 13.1-13.2 ->
#     11.4-11.6; 288 rows 21.9 -> 14.4
# {(N, K): [(min rows, max rows, tactic), ...]}; rows outside every range keep the
# default.
_K31_TACTICS_DEP = {
    (12288, 7168): [
        (81, 128, ((256, 128), (2, 1), True, False, 1)),  # shared gate_up
        (129, 240, ((256, 192), (2, 1), False, False, 1)),
        (241, 288, ((128, 256), (1, 1), False, False, 1)),
    ],
    (7168, 6144): [
        (81, 128, ((128, 64), (1, 4), False, True, 1)),  # shared down
        (129, 240, ((256, 128), (2, 4), False, True, 1)),
        (241, 288, ((256, 192), (2, 1), True, False, 1)),
    ],
}
_k31_cache: dict = {}


def _k31_tactic_mm(a, b, a_descale, b_descale, out_dtype, dep=False):
    import os

    if os.environ.get("K31_MXFP8_TACTICS", _K31_HYB_DEFAULT) != "1":
        return None
    m = a.shape[0]
    K, N = b.shape
    plan = _K31_TACTICS.get((N, K))
    if plan is None or not 33 <= m <= 80:
        hyb = (
            _K31_TACTICS_HYB.get((N, K))
            if os.environ.get("K31_MXFP8_TACTICS_HYB", _K31_HYB_DEFAULT) == "1"
            else None
        )
        tactic = next((t for lo, hi, t in hyb if lo <= m <= hi), None) if hyb else None
        # At exactly 128 rows both TP8 KDA projections still fit one M tile.
        if hyb and m == 128 and out_dtype == torch.bfloat16:
            if (N, K) == (6288, 7168):
                tactic = ((128, 64), (1, 4), False, True, 1)
            elif (N, K) == (7168, 1536):
                tactic = ((128, 64), (1, 1), False, False, 1)
        if tactic is None and dep:
            plan_dep = _K31_TACTICS_DEP.get((N, K))
            tactic = (
                next((t for lo, hi, t in plan_dep if lo <= m <= hi), None)
                if plan_dep
                else None
            )
        if tactic is None:
            return None
    else:
        tactic = next((t for max_m, t in plan if m <= max_m), None)
    from flashinfer.gemm import gemm_base as gb

    out = torch.empty((m, N), device=a.device, dtype=out_dtype)
    ws = gb._get_stream_cache_buf(
        "mm_mxfp8_workspace", gb.DEFAULT_WORKSPACE_SIZE, a.device
    )
    inputs = [a, b, a_descale, b_descale, out_dtype, out, ws]
    key = (N, K, m, out_dtype)
    runner = _k31_cache.get(key, 0)
    if runner == 0:
        runner = _k31_tactic_runner(inputs, tactic)
        _k31_cache[key] = runner
        from vllm.logger import init_logger

        init_logger(__name__).info(
            "K31_MXFP8_TACTICS: N=%d K=%d rows=%d tactic=%s %s",
            N,
            K,
            m,
            tactic,
            "used" if runner is not None else "not valid, default kept",
        )
    if runner is None:
        return None
    runner(inputs=inputs, tactic=tactic)
    return out


def _k31_tactic_runner(inputs, tactic):
    """The CuTe-DSL MXFP8 GEMM runner for which `tactic` is valid on `inputs`
    ([a, b, a_descale, b_descale, out_dtype, out, workspace]), or None."""
    from flashinfer.gemm import gemm_base as gb
    from flashinfer.utils import get_compute_capability

    major, minor = get_compute_capability(inputs[0].device)
    for r in gb._cute_dsl_mxfp8_runners(major, minor, True, inputs[4], inputs):
        try:
            if tactic in list(r.get_valid_tactics(inputs, None)):
                return r
        except Exception:  # noqa: BLE001
            continue
    return None


# Kimi K3 TP8 prefill MXFP8 linears on the CuTe-DSL backend without FlashInfer
# autotuning (the P/D prefill engines): a fixed tactic per row range, picked from a
# sweep of every valid tactic on B300 at prefill row counts, each output bitwise
# equal to the default tactic's (no tactic splits K: tile and cluster shapes leave
# each output's reduction order unchanged). Rows are the step's
# tokens for the KDA in_proj (input gathered across the sequence-parallel ranks) and
# the rank's own tokens for the sequence-parallel shared expert.
# us per call (synthetic data, one synchronized call at a time), default -> tactic:
#   KDA in_proj 6288x7168: 512 rows 92 -> 28, 2048 141 -> 70, 7168 332 -> 230,
#     10752 504 -> 324, 16384 873 -> 490
#   shared gate_up 12288x7168: 128 rows 84 -> 26, 896 132 -> 68, 2048 210 -> 136
#   shared down 7168x6144: 128 rows 79 -> 19, 896 101 -> 40, 2048 137 -> 71
# A tactic compiles once (about 0.5 s) for every shape and row count, so the first
# call of each shape compiles all its tactics (_k31_prefill_warm).
# {(N, K): [(min rows, max rows, tactic), ...]}; rows outside every range keep the
# default.
_PF_A = ((256, 192), (2, 1), False, False, 1)
_PF_B = ((256, 192), (4, 1), False, False, 1)
_PF_C = ((256, 256), (2, 1), True, False, 1)
_PF_D = ((256, 192), (2, 1), True, False, 1)
_PF_E = ((256, 256), (2, 1), False, False, 1)
_PF_F = ((256, 128), (2, 1), True, False, 1)
_K31_TACTICS_PF = {
    # KDA in_proj TP8 (6144 + f_a 128 + beta 12, padded to 6288)
    (6288, 7168): [
        (512, 767, _PF_A),
        (768, 4735, _PF_B),
        (4736, 6655, _PF_A),
        (6656, 9471, _PF_C),
        (9472, 11519, _PF_D),
        (11520, 14335, _PF_C),
        (14336, 16384, _PF_D),
    ],
    (12288, 7168): [  # shared gate_up
        (128, 191, _PF_F),
        (192, 319, _PF_A),
        (320, 447, ((128, 256), (1, 2), False, False, 1)),
        (448, 591, _PF_B),
        (592, 783, _PF_E),
        (784, 1183, ((256, 256), (4, 1), False, False, 1)),
        (1184, 1791, _PF_E),
        (1792, 2048, _PF_A),
    ],
    (7168, 6144): [  # shared down
        (128, 191, ((128, 64), (1, 1), False, False, 1)),
        (192, 319, ((256, 128), (2, 1), False, False, 1)),
        (320, 447, ((128, 192), (1, 1), False, False, 1)),
        (448, 591, ((128, 256), (4, 1), False, True, 1)),
        (592, 783, ((256, 192), (2, 4), False, False, 1)),
        (784, 959, _PF_F),
        (960, 1183, ((256, 256), (4, 4), False, False, 1)),
        (1184, 1439, ((256, 192), (4, 1), True, False, 1)),
        (1440, 1791, _PF_F),
        (1792, 2048, ((256, 128), (2, 2), False, False, 1)),
    ],
}
_k31_pf_cache: dict = {}
_k31_pf_warm: set = set()  # (N, K) whose table tactics are compiled


def _k31_prefill_warm(plan, inputs):
    """Compile every tactic of a shape's table on its first eager call (the
    profile run), on these rows or else the first 128, so that no serving step
    waits for a compile."""
    a, b, a_descale, b_descale, out_dtype, out, ws = inputs
    sf_tile = a_descale.numel() // -(-a.shape[0] // 128)
    tactics = dict.fromkeys(t for _, _, t in plan)
    compiled = 0
    for tactic in tactics:
        for rows in dict.fromkeys((a.shape[0], min(a.shape[0], 128))):
            sub = [a[:rows], b, a_descale[: -(-rows // 128) * sf_tile], b_descale]
            sub += [out_dtype, out[:rows], ws]
            runner = _k31_tactic_runner(sub, tactic)
            if runner is not None:
                runner(inputs=sub, tactic=tactic)
                compiled += 1
                break
    K, N = b.shape
    logger.info(
        "Kimi K3 prefill MXFP8 tactics: N=%d K=%d, %d of %d tactics compiled",
        N,
        K,
        compiled,
        len(tactics),
    )


def _k31_prefill_tactic_mm(a, b, a_descale, b_descale, out_dtype):
    m = a.shape[0]
    K, N = b.shape
    plan = _K31_TACTICS_PF.get((N, K))
    tactic = next((t for lo, hi, t in plan if lo <= m <= hi), None) if plan else None
    if tactic is None:
        return None
    from flashinfer.gemm import gemm_base as gb

    out = torch.empty((m, N), device=a.device, dtype=out_dtype)
    ws = gb._get_stream_cache_buf(
        "mm_mxfp8_workspace", gb.DEFAULT_WORKSPACE_SIZE, a.device
    )
    inputs = [a, b, a_descale, b_descale, out_dtype, out, ws]
    if (N, K) not in _k31_pf_warm and not torch.cuda.is_current_stream_capturing():
        _k31_pf_warm.add((N, K))
        _k31_prefill_warm(plan, inputs)
    key = (N, K, m, out_dtype)
    runner = _k31_pf_cache.get(key, 0)
    if runner == 0:
        runner = _k31_pf_cache[key] = _k31_tactic_runner(inputs, tactic)
    if runner is None:
        return None
    runner(inputs=inputs, tactic=tactic)
    return out


# Kimi K3 P/D prefill engines (VLLM_PD_ROLE=prefill; K31_MXFP8_PREFILL_BACKEND=auto
# or cute-dsl overrides): the TP1 prefill shapes of the Kimi K3 MXFP8 linears (KDA
# in_proj, KDA o_proj / shared expert down, shared expert gate_up) from 512 rows run
# on FlashInfer's cuDNN or CUTLASS mm_mxfp8 backends (same operands, FP32
# accumulation). Eager calls take cuDNN for the larger GEMMs (KDA in_proj from 2048
# rows, any shape from 8192 rows), where its host-side plan cost is hidden, else
# CUTLASS. cuDNN cannot build a plan under stream capture: the first eager call of a
# shape builds the plans of every row bucket up to its rows, and a captured call
# takes cuDNN only where that plan exists, else cute-dsl.
_K31_PF_NK = frozenset({(49376, 7168), (7168, 12288), (12288, 7168), (7168, 6144)})
_K31_PF_MIN_ROWS = 512
_K31_CUDNN_PLANS: set = set()  # (N, K, row bucket) with a built plan
_K31_CUDNN_SEEN: set = set()  # (N, K, rows) of the eager calls that built them


@functools.cache
def _k31_prefill_auto() -> bool:
    default = "auto" if envs.VLLM_PD_ROLE == "prefill" else "cute-dsl"
    return os.environ.get("K31_MXFP8_PREFILL_BACKEND", default) == "auto"


def _k31_cudnn_bucket(m: int):
    # FlashInfer's cuDNN plan cache key for m rows; None (no cuDNN under capture)
    # if this FlashInfer has no such helper.
    try:
        from flashinfer.gemm.gemm_base import (
            _MM_MXFP8_TUNING_CONFIG,
            _effective_cache_m,
        )

        return _effective_cache_m(_MM_MXFP8_TUNING_CONFIG, m)
    except Exception:  # noqa: BLE001
        return None


def _k31_build_cudnn_plans(a, b, a_descale, b_descale, out_dtype, n: int, k: int):
    rows = a.shape[0]
    if (n, k, rows) in _K31_CUDNN_SEEN:
        return
    _K31_CUDNN_SEEN.add((n, k, rows))
    # Swizzled scales are contiguous per 128-row tile.
    sf_tile = a_descale.numel() // -(-rows // 128)
    for m in range(_K31_PF_MIN_ROWS, rows + 1, 128):
        bucket = _k31_cudnn_bucket(m)
        if bucket is None or (n, k, bucket) in _K31_CUDNN_PLANS:
            continue
        try:
            vllm_flashinfer.mm_mxfp8(
                a[:m],
                b,
                a_descale[: m // 128 * sf_tile],
                b_descale,
                out_dtype=out_dtype,
                backend="cudnn",
            )
        except Exception as e:  # noqa: BLE001
            logger.warning_once(
                "cuDNN MXFP8 plan N=%d K=%d M=%d failed: %s", n, k, m, repr(e)[:200]
            )
            return
        _K31_CUDNN_PLANS.add((n, k, bucket))


def _k31_prefill_backend(a, b, a_descale, b_descale, out_dtype, n: int, k: int):
    rows = a.shape[0]
    if rows < _K31_PF_MIN_ROWS or (n, k) not in _K31_PF_NK or not _k31_prefill_auto():
        return "cute-dsl"
    if torch.cuda.is_current_stream_capturing():
        cudnn = (n, k, _k31_cudnn_bucket(rows)) in _K31_CUDNN_PLANS
        return "cudnn" if cudnn else "cute-dsl"
    _k31_build_cudnn_plans(a, b, a_descale, b_descale, out_dtype, n, k)
    return "cudnn" if rows >= 8192 or (n == 49376 and rows >= 2048) else "cutlass"


class FlashInferTrtllmMxfp8LinearKernel(Mxfp8LinearKernel):
    """MXFP8 W8A8 GEMM via FlashInfer's TensorRT-LLM wrapper."""

    backend = "flashinfer_trtllm"

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
        ):
            return False, "requires SM100-family GPU"
        if not has_flashinfer():
            return False, "requires FlashInfer"
        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from flashinfer import shuffle_matrix_a, shuffle_matrix_sf_a

        if hasattr(layer, "_mxfp8_trtllm_output_size") and layer.weight_scale.ndim == 1:
            return

        weight = layer.weight.data  # [N, K]
        N, K = weight.shape
        if K % 256 != 0:
            raise ValueError(
                f"FlashInfer TRTLLM MXFP8 requires K to be divisible by 256, got K={K}."
            )

        scale_k = K // MXFP8_BLOCK_SIZE
        weight_scale = layer.weight_scale.data[:N, :scale_k].contiguous()
        weight, weight_scale = _pad_n(weight, weight_scale, 128, "FlashInfer TRT-LLM")
        padded_n = weight.shape[0]

        replace_parameter(
            layer,
            "weight",
            shuffle_matrix_a(weight.contiguous(), 128).reshape(padded_n, K),
        )
        replace_parameter(
            layer,
            "weight_scale",
            shuffle_matrix_sf_a(
                weight_scale,
                128,
                num_elts_per_sf=MXFP8_BLOCK_SIZE,
            ).reshape(-1),
        )
        layer._mxfp8_trtllm_output_size = N

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert x.dtype == torch.bfloat16, (
            f"FlashInfer TRTLLM MXFP8 requires bfloat16 activations, got {x.dtype}."
        )

        weight = layer.weight  # shuffled [padded N, K]
        weight_scale = layer.weight_scale
        _, K = weight.shape
        output_size = layer._mxfp8_trtllm_output_size
        input_shape = x.shape
        input_2d = x.view(-1, K)

        input_mxfp8, input_scale = vllm_flashinfer.flashinfer_mxfp8_quantize_8x4(
            input_2d
        )
        output = vllm_flashinfer.mm_mxfp8(
            input_mxfp8,
            weight.t(),
            input_scale,
            weight_scale,
            out_dtype=x.dtype,
            backend="trtllm",
            use_8x4_sf_layout=True,
        )
        if output.shape[-1] != output_size:
            output = output[:, :output_size].contiguous()

        if bias is not None:
            output = output + bias

        output_shape = (*input_shape[:-1], output_size)
        return output.view(output_shape)
