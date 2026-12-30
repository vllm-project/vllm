# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused TP all-reduce + wide-residual write/read + RMSNorm + MXFP8 custom op.

Provides `torch.ops.vllm.mistral5_fused_allreduce_wide_write_read_rms_norm`
plus lazy workspace initialization and warmup for Hopper and Blackwell MNNVL GPUs.
Whenever an invocation is ineligible at run time (large prefill `M > max_tokens`,
missing MNNVL multicast, or pre-Hopper GPU), it falls back to
`get_tp_group().all_reduce(update)` followed by the existing Triton
`mistral5_fused_wide_write_read_rms_norm` kernel.
"""

import importlib.util
import logging
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.distributed import get_tp_group
from vllm.distributed.device_communicators.nvlink_fabric import (
    SymmetricMemoryTopology,
    get_symmetric_memory_topology,
)
from vllm.distributed.parallel_state import (
    get_dcp_world_size_and_rank,
    model_parallel_is_initialized,
)
from vllm.models.mistral.mistral5.nvidia.wide_residual import (
    _fused_wide_write_read_rms_norm,
    _fused_wide_write_read_rms_norm_fake,
    _Outputs,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from vllm.models.mistral.mistral5.nvidia import (
        _all_reduce_wide_residual_cutedsl as _cutedsl,
    )

    AllReduceWideResidual = _cutedsl.AllReduceWideResidual

logger = logging.getLogger(__name__)

_VEC_BF16 = 8
_WARP_SIZE = 32
_MAX_THREADS_PER_BLOCK = 1024


def _align_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def pick_geometry(hidden_size: int, num_tokens: int) -> tuple[bool, int, int]:
    """Return `(reduced_input, cluster_size, threads)` tuned per SM family.

    Blackwell (SM100+, 4xGB300):
    - `M <= 32`: one-shot LL with largest feasible cluster (8x96 for H=5632).
    - `32 < M <= 64`: two-shot BT with mid cluster (4x192 for H=5632).
    - `M > 64`: two-shot BT with 1 CTA/token where possible (1x704 for H=5632).

    Hopper (SM90, 4xH200 NVLink 4.0):
    - `M <= 8`: one-shot LL (8x96 for H=5632).
    - `8 < M <= 16`: two-shot BT (4x192 for H=5632).
    - `16 < M <= 32`: two-shot BT (2x352 for H=5632).
    - `M > 32`: two-shot BT with 1 CTA/token where possible (1x704 for H=5632).
    """
    if hidden_size <= 0 or hidden_size % _VEC_BF16 != 0:
        raise ValueError(
            f"hidden_size={hidden_size} must be positive and divisible by {_VEC_BF16}"
        )
    fragments = hidden_size // _VEC_BF16
    cluster_sizes: tuple[int, ...]
    is_hopper = (
        current_platform.is_cuda()
        and current_platform.has_device_capability(90)
        and not current_platform.has_device_capability(100)
    )
    if is_hopper:
        if num_tokens <= 8:
            reduced_input, cluster_sizes, min_threads = False, (8, 4, 2, 1), 64
        elif num_tokens <= 16:
            reduced_input, cluster_sizes, min_threads = True, (4, 2, 1), 64
        elif num_tokens <= 32:
            reduced_input, cluster_sizes, min_threads = True, (2, 1), 64
        else:
            reduced_input, cluster_sizes, min_threads = True, (1, 2, 4, 8), 32
    else:
        if num_tokens <= 32:
            reduced_input, cluster_sizes, min_threads = False, (8, 4, 2, 1), 64
        elif num_tokens <= 64:
            reduced_input, cluster_sizes, min_threads = True, (4, 2, 1), 64
        else:
            reduced_input, cluster_sizes, min_threads = True, (1, 2, 4, 8), 32
    for cs in cluster_sizes:
        threads = _align_up((fragments + cs - 1) // cs, _WARP_SIZE)
        if min_threads <= threads <= _MAX_THREADS_PER_BLOCK:
            return (reduced_input, cs, threads)
    raise ValueError(
        f"Unsupported hidden_size={hidden_size} for fused AR+wide-residual "
        f"(fragments={fragments} cannot fit in <=8 CTAs x 1024 threads)"
    )


def geometries_for_hidden(hidden_size: int) -> tuple[tuple[bool, int, int], ...]:
    """Distinct `(reduced_input, cluster_size, threads)` regimes for `hidden_size`."""
    seen: list[tuple[bool, int, int]] = []
    for sample_m in (1, 16, 32, 64, 128):
        geom = pick_geometry(hidden_size, sample_m)
        if geom not in seen:
            seen.append(geom)
    return tuple(seen)


# Canonical Mistral 5 wide-residual variant flag tuples:
# (has_extra_update, store_normed1, quantize1, read2, store_normed2, quantize2)
_MISTRAL5_BF16_VARIANTS: tuple[tuple[bool, bool, bool, bool, bool, bool], ...] = (
    (False, True, False, False, False, False),
    (True, True, False, False, False, False),
    (True, True, False, True, True, False),
    (False, True, False, True, True, False),
)
_MISTRAL5_MXFP8_VARIANTS: tuple[tuple[bool, bool, bool, bool, bool, bool], ...] = (
    (False, False, True, False, False, False),
    (False, True, True, False, False, False),
    (True, True, True, False, False, False),
    (False, False, True, True, True, False),
    (False, True, True, True, True, False),
    (False, True, True, True, True, True),
    (True, True, True, True, True, False),
    (True, True, True, True, True, True),
)

# Steps with more tokens run the all-reduce and the wide residual separately.
MAX_FUSED_TOKENS = 1024

# Keyed by (id(device_group), hidden_size, num_streams); None caches init failure.
_WORKSPACE_CACHE: dict[tuple[int, int, int], "AllReduceWideResidual | None"] = {}
_CAPTURED_FALLBACK_WARNED: set[tuple[bool, bool, bool, bool, bool, bool]] = set()


def _cutedsl_deps_available() -> bool:
    return all(
        importlib.util.find_spec(module) is not None
        for module in (
            "cutlass.cute",
            "flashinfer.comm.mnnvl_cutedsl.cute_dsl_primitives",
            "vllm.models.common.ops.moe_tail_fusion.primitives",
            "vllm.models.deepseek_v41.nvidia.ops.cute_dsl.all_reduce_mhc",
        )
    )


def is_fused_allreduce_wide_residual_enabled(
    hidden_size: int,
    *,
    tp_size: int | None = None,
    dcp_size: int = 1,
) -> bool:
    """Whether the fused CuTe DSL all-reduce + wide-residual path should be wired.

    It is on for TP2 to TP8 without DCP or with DCP equal to TP.
    """
    if tp_size is not None:
        if tp_size <= 1 or tp_size > 8:
            return False
        if dcp_size not in (1, tp_size):
            return False
    if envs.VLLM_BATCH_INVARIANT or not current_platform.is_cuda():
        return False
    if hidden_size <= 256 or hidden_size > 65536 or hidden_size % _VEC_BF16 != 0:
        return False
    if not torch.cuda.is_available():
        return False
    if not current_platform.has_device_capability(90):
        return False
    return _cutedsl_deps_available()


def _get_or_create_workspace(
    hidden_size: int, num_streams: int
) -> "AllReduceWideResidual | None":
    if not model_parallel_is_initialized():
        return None
    tp_group = get_tp_group()
    if tp_group.world_size <= 1 or tp_group.world_size > 8:
        return None
    device_group = tp_group.device_group
    key = (id(device_group), hidden_size, num_streams)
    if key in _WORKSPACE_CACHE:
        return _WORKSPACE_CACHE[key]
    if not is_fused_allreduce_wide_residual_enabled(
        hidden_size,
        tp_size=tp_group.world_size,
        dcp_size=get_dcp_world_size_and_rank()[0],
    ):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    # A cross-node symmetric-memory rendezvous is only safe on a shared NVLink
    # fabric; other multi-node groups keep the unfused all-reduce.
    if (
        get_symmetric_memory_topology(tp_group.cpu_group)
        is SymmetricMemoryTopology.UNSUPPORTED
    ):
        logger.warning(
            "TP ranks share no symmetric-memory fabric; falling back to "
            "unfused all-reduce + Triton wide-residual."
        )
        _WORKSPACE_CACHE[key] = None
        return None

    from vllm.models.mistral.mistral5.nvidia import (
        _all_reduce_wide_residual_cutedsl as _cutedsl,
    )

    AllReduceWideResidual = _cutedsl.AllReduceWideResidual
    MnnvlUnavailableError = _cutedsl.MnnvlUnavailableError

    try:
        op = AllReduceWideResidual(
            hidden_size=hidden_size,
            num_streams=num_streams,
            max_num_tokens=MAX_FUSED_TOKENS,
            group=device_group,
            device=torch.device("cuda", torch.accelerator.current_device_index()),
            enable_pdl=current_platform.is_arch_support_pdl(),
        )
    except MnnvlUnavailableError:
        logger.warning(
            "NVLink multicast/peer mapping unavailable for fused all-reduce + "
            "wide-residual; falling back to unfused all-reduce + Triton.",
            exc_info=True,
        )
        _WORKSPACE_CACHE[key] = None
        return None
    _WORKSPACE_CACHE[key] = op
    return op


def warmup_fused_allreduce_wide_residual(
    *,
    hidden_size: int,
    num_streams: int,
    stream_dtype: torch.dtype,
    has_mxfp8: bool = True,
) -> bool:
    """Eagerly allocate the symmetric-memory workspace and compile CuTe DSL
    variants before vLLM starts CUDA graph capture."""
    op = _get_or_create_workspace(hidden_size, num_streams)
    if op is None:
        return False
    supports_mxfp8 = current_platform.has_device_capability(100)
    combos = (
        _MISTRAL5_BF16_VARIANTS + _MISTRAL5_MXFP8_VARIANTS
        if has_mxfp8 and supports_mxfp8 and hidden_size % 128 == 0
        else _MISTRAL5_BF16_VARIANTS
    )
    op.warmup_variants(combos, bf16_streams=stream_dtype == torch.bfloat16)
    logger.info(
        "Initialized fused CuTe DSL all-reduce + wide-residual workspace "
        "(tp=%d, hidden=%d, streams=%d, max_tokens=%d, variants=%d).",
        op.tp,
        op.hidden_size,
        op.num_streams,
        op.capacity,
        len(op._consumers),
    )
    return True


def _fused_allreduce_wide_write_read_rms_norm(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    quantize: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
) -> _Outputs:
    """Fuse `tp_all_reduce(update)` into wide-residual write+read+RMSNorm.

    Falls back to an explicit TP all-reduce + Triton wide-residual kernel when
    ineligible (e.g., `M > max_fused_tokens`, non-BF16 update, or unavailable MNNVL
    symmetric memory).
    """
    assert update is not None, "fused all-reduce wide-residual requires an update"
    assert write_logit is not None and retention_logit is not None, (
        "fused all-reduce wide-residual requires write_logit and retention_logit"
    )
    num_tokens, width = streams.shape
    hidden_size = weight.shape[0]
    num_streams = width // hidden_size

    if num_tokens == 0:
        return _fused_wide_write_read_rms_norm_fake(
            streams,
            update,
            extra_update,
            write_logit,
            retention_logit,
            max_forget,
            read_logit,
            weight,
            eps,
            store_normed,
            quantize,
            read_logit2,
            weight2,
            eps2,
            store_normed2,
            quantize2,
        )

    op = (
        _get_or_create_workspace(hidden_size, num_streams)
        if (
            streams.dtype in (torch.float32, torch.bfloat16)
            and update.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and (weight2 is None or weight2.dtype == torch.bfloat16)
            and (extra_update is None or extra_update.dtype == torch.bfloat16)
            and streams.is_contiguous()
            and update.is_contiguous()
            and (extra_update is None or extra_update.is_contiguous())
            and width == num_streams * hidden_size
            and (
                not (quantize or quantize2)
                or current_platform.has_device_capability(100)
            )
        )
        else None
    )

    if op is not None and num_tokens <= op.capacity:
        from vllm.models.mistral.mistral5.nvidia import (
            _all_reduce_wide_residual_cutedsl as _cutedsl,
        )

        WideResidualVariant = _cutedsl.WideResidualVariant

        read2 = read_logit2 is not None
        reduced_input, cs, th = pick_geometry(hidden_size, num_tokens)
        variant = WideResidualVariant(
            bf16_streams=streams.dtype == torch.bfloat16,
            has_extra_update=extra_update is not None,
            store_normed1=store_normed,
            quantize1=quantize,
            read2=read2,
            store_normed2=read2 and store_normed2,
            quantize2=read2 and quantize2,
            reduced_input=reduced_input,
            cluster_size=cs,
            threads=th,
        )
        # Never invoke CuTe DSL JIT compilation inside CUDA graph capture.
        if not torch.cuda.is_current_stream_capturing() or op.has_variant(variant):
            outputs = _fused_wide_write_read_rms_norm_fake(
                streams,
                update,
                extra_update,
                write_logit,
                retention_logit,
                max_forget,
                read_logit,
                weight,
                eps,
                store_normed,
                quantize,
                read_logit2,
                weight2,
                eps2,
                store_normed2,
                quantize2,
            )
            new_streams, out1, q1, scales1, out2, q2, scales2 = outputs
            op.run_into(
                partial=update,
                streams=streams,
                extra_update=extra_update,
                write_logit=write_logit,
                retention_logit=retention_logit,
                max_forget=max_forget,
                read_logit1=read_logit,
                gamma1=weight,
                eps1=eps,
                read_logit2=read_logit2,
                gamma2=weight2,
                eps2=eps2,
                variant=variant,
                outputs=(
                    new_streams,
                    out1 if store_normed else None,
                    q1 if quantize else None,
                    scales1 if quantize else None,
                    out2 if (read2 and store_normed2) else None,
                    q2 if (read2 and quantize2) else None,
                    scales2 if (read2 and quantize2) else None,
                ),
            )
            return outputs

        flags_key = (
            variant.has_extra_update,
            variant.store_normed1,
            variant.quantize1,
            variant.read2,
            variant.store_normed2,
            variant.quantize2,
        )
        if flags_key not in _CAPTURED_FALLBACK_WARNED:
            _CAPTURED_FALLBACK_WARNED.add(flags_key)
            logger.warning(
                "Unwarmed CuTe DSL wide-residual variant %s seen during CUDA "
                "graph capture; falling back to unfused all-reduce + Triton.",
                variant,
            )

    reduced = (
        get_tp_group().all_reduce(update)
        if model_parallel_is_initialized() and get_tp_group().world_size > 1
        else update
    )
    return _fused_wide_write_read_rms_norm(
        streams,
        reduced,
        extra_update,
        write_logit,
        retention_logit,
        max_forget,
        read_logit,
        weight,
        eps,
        store_normed,
        quantize,
        read_logit2,
        weight2,
        eps2,
        store_normed2,
        quantize2,
    )


direct_register_custom_op(
    op_name="mistral5_fused_allreduce_wide_write_read_rms_norm",
    op_func=_fused_allreduce_wide_write_read_rms_norm,
    fake_impl=_fused_wide_write_read_rms_norm_fake,
)
