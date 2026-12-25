# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1's `amd_kernels` routes (`kernel_config.amd_kernels`).

Each route replaces one stock kernel, or a chain of them, with an `amd_kernels`
op entry; `docs/features/amd_kernels.md` lists what each one replaces. Every
call site names its route and entry and runs the stock code where the route is
off or the entry's blocker declines the call (logged once). The entries hold
the row counts where each kernel beats the stock path; on top of that a route
serves only decode-sized steps, up to `MAX_ROWS` rows (the captured CUDA graph
sizes it was measured at). `amd_kernels` imports are lazy.
"""

import dataclasses
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes, covered
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation

logger = init_logger(__name__)

ROUTES = AmdKernelsRoutes(
    "deepseek_v41",
    (
        "rope_insert",
        "norm_dual",
        "compressor",
        "kv_score",
        "dense_gemm",
        "wq_b",
        "indexer",
        "sparse_mla",
        "wo_a",
        "wo_b",
        "router",
        "draft_router",
        "shared_expert",
        "fused_ep8",
        "mhc_seam",
        "mhc_tail",
        "mhc_wo_b",
        "mhc_ffn",
        "lm_head",
        "main_proj",
        "markov",
    ),
    needs={
        # the fused wo_b epilogue reads wo_a's MXFP8 output and replaces the
        # FFN seam
        "mhc_wo_b": ("mhc_seam", "wo_a"),
        # the fused shared-expert down epilogue replaces the next attention seam
        "mhc_ffn": ("mhc_seam", "shared_expert"),
        # wq_b reads the MXFP8 rows `norm_dual` writes
        "wq_b": ("norm_dual",),
        # wo_b runs on wo_a's bf16 output
        "wo_b": ("wo_a",),
    },
    serving_transient_gib=20.0,
)

# Rows of the largest step a route serves: the routes were measured on the
# captured decode sizes; prefill-sized steps keep the stock kernels.
MAX_ROWS = 1024
# The mHC seam variant that also emits the mean of the new streams (the DSpark
# auxiliary hidden state) replaces two launches and wins at any row count.
MHC_SEAM_AUX_MAX_ROWS = 4096
# The indexer handles rows up to 2^20 compressed entries; rows longer than
# 262144 take its long path, which loses to AITER below 128 decode rows on the
# dense (non-candidate) layers.
INDEXER_MAX_ENTRIES = 1 << 20
INDEXER_SHORT_ENTRIES = 262144
INDEXER_LONG_MIN_ROWS = 128


def decode_rows(m: int) -> bool:
    return 1 <= m <= MAX_ROWS


def prepared(route: str, handle: Any) -> Any:
    """A `prepare_<op>` result: the handle, or None after logging the reason
    the entry gave for not serving this weight."""
    if isinstance(handle, str):
        logger.info_once("amd_kernels %s: stock path (%s)", route, handle)
        return None
    return handle


def _tensor_fields(obj: Any) -> dict[str, torch.Tensor]:
    if dataclasses.is_dataclass(obj):
        return {
            f.name: v
            for f in dataclasses.fields(obj)
            if isinstance(v := getattr(obj, f.name, None), torch.Tensor)
        }
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if isinstance(v, torch.Tensor)}
    return {}


def refill_handle(owner: object, attr: str, new_handle: Any) -> Any:
    """Bind or refill a Prepared handle in place so CUDA graphs keep addresses."""
    old = getattr(owner, attr, None)
    if old is None or new_handle is None or type(old) is not type(new_handle):
        setattr(owner, attr, new_handle)
        return new_handle
    old_tensors = _tensor_fields(old)
    new_tensors = _tensor_fields(new_handle)
    if old_tensors.keys() != new_tensors.keys():
        setattr(owner, attr, new_handle)
        return new_handle
    for name, old_t in old_tensors.items():
        new_t = new_tensors[name]
        if (old_t.shape, old_t.stride(), old_t.dtype, old_t.device) != (
            new_t.shape,
            new_t.stride(),
            new_t.dtype,
            new_t.device,
        ):
            setattr(owner, attr, new_handle)
            return new_handle
    for name, old_t in old_tensors.items():
        new_t = new_tensors[name]
        if old_t.data_ptr() != new_t.data_ptr():
            if old_t.element_size() == 1 and old_t.is_contiguous():
                old_t.view(torch.uint8).copy_(new_t.view(torch.uint8))
            else:
                old_t.copy_(new_t)
    return old


def stock_mxfp8(linear) -> tuple[torch.Tensor, torch.Tensor, Any] | None:
    """(weight, E8M0 scales, AITER-preshuffled weight or None) of a stock ROCm
    MXFP8 linear, as the `prepare_*` entries take them; None otherwise."""
    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterFlyDSLMxfp8LinearKernel,
    )
    from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input

    kernel = getattr(getattr(linear, "quant_method", None), "kernel", None)
    w = getattr(linear, "weight", None)
    scale = getattr(linear, "weight_scale", None)
    if (
        not takes_rocm_mxfp8_input(linear)
        or w is None
        or scale is None
        or w.dtype != torch.float8_e4m3fn
        or w.dim() != 2
    ):
        return None
    # the FlyDSL kernel keeps only its preshuffled weight
    shuffled = (
        w.data
        if isinstance(kernel, AiterFlyDSLMxfp8LinearKernel)
        else getattr(linear, "weight_preshuffled", None)
    )
    return w.data, scale.data.view(torch.uint8), shuffled


def mxfp8_linear(linear, max_num_tokens: int = MAX_ROWS) -> Any:
    """`amd_kernels.gemm.prepare_mxfp8_linear` on a stock MXFP8 linear (its
    preshuffled weight is used as is, no copy): the handle, the entry's reason,
    or None for a linear that is not MXFP8."""
    from amd_kernels.gemm import prepare_mxfp8_linear

    stock = stock_mxfp8(linear)
    if stock is None:
        return None
    w, scale, shuffled = stock
    return prepare_mxfp8_linear(
        w, scale, weight_preshuffled=shuffled, max_num_tokens=max_num_tokens
    )


def linear_call(gemm, x) -> torch.Tensor | None:
    """An `mxfp8_linear` handle on bf16 `x` or on MXFP8 codes, where it serves."""
    if isinstance(x, QuantizedActivation):
        if len(x.orig_shape) != 2 or not decode_rows(x.data.shape[0]):
            return None
        if not covered(gemm.op, gemm.blocker(x.data, x.scale)):
            return None
        return gemm(x.data, x.scale)
    if x.dim() != 2 or x.dtype != torch.bfloat16 or not decode_rows(x.shape[0]):
        return None
    return gemm(x) if covered(gemm.op, gemm.blocker(x)) else None


def indexer_bound(max_model_len: int, compress_ratio: int, override: int = 0) -> int:
    """Longest row of an indexer layer in compressed entries."""
    return override or -(-max_model_len // max(compress_ratio, 1))


def indexer_rows_ok(bound: int, rows: int, candidate_consumer: bool) -> bool:
    """Candidate consumers always run the kernel; dense layers with a long bound
    only from `INDEXER_LONG_MIN_ROWS` decode rows."""
    return (
        candidate_consumer
        or bound <= INDEXER_SHORT_ENTRIES
        or rows >= INDEXER_LONG_MIN_ROWS
    )


def quant_activation(codes, scale, orig_dtype) -> QuantizedActivation:
    """MXFP8 codes and row-major E8M0 scales as the activation stock linears take."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    return QuantizedActivation(codes, scale, orig_dtype, codes.shape, kMxfp8Dynamic)
