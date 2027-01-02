# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional optimized Qwen4Exp XPU operator dispatch."""

import math
from collections.abc import Callable
from functools import cache

import torch

from vllm.logger import init_logger
from vllm.utils.import_utils import mayiuse_deepklox
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_DEEPKLOX_AVAILABLE = mayiuse_deepklox()
if _DEEPKLOX_AVAILABLE:
    from deepklox import grouped_gemma_rmsnorm as _dk_grouped_gemma_rmsnorm
    from deepklox import hc_combine as _dk_hc_combine
    from deepklox import hc_combine_norm as _dk_hc_combine_norm
    from deepklox import hc_gate_mix as _dk_hc_gate_mix
    from deepklox import hc_silu as _dk_hc_silu
    from deepklox import ple_gate as _dk_ple_gate
    from deepklox import qsa_mqa_paged as _dk_qsa_mqa_paged
    from deepklox import qsa_mqa_paged_fp8 as _dk_qsa_mqa_paged_fp8
    from deepklox import (
        qsa_sparse_paged_attention as _dk_qsa_sparse_paged_attention,
    )
    from deepklox import (
        qsa_sparse_paged_attention_blocks as _dk_qsa_sparse_paged_attention_blocks,
    )
else:
    _dk_grouped_gemma_rmsnorm = None  # type: ignore[assignment]
    _dk_hc_combine = None  # type: ignore[assignment]
    _dk_hc_combine_norm = None  # type: ignore[assignment]
    _dk_hc_gate_mix = None  # type: ignore[assignment]
    _dk_hc_silu = None  # type: ignore[assignment]
    _dk_ple_gate = None  # type: ignore[assignment]
    _dk_qsa_mqa_paged = None  # type: ignore[assignment]
    _dk_qsa_mqa_paged_fp8 = None  # type: ignore[assignment]
    _dk_qsa_sparse_paged_attention = None  # type: ignore[assignment]
    _dk_qsa_sparse_paged_attention_blocks = None  # type: ignore[assignment]

# Query heads per KV head that DeepKloX's QSA sparse attention is built for, in
# ascending order (DISPATCH_QSA_HEAD_GROUP_NUM in deepklox csrc/utils.h).
_DEEPKLOX_QSA_HEAD_GROUPS = (3, 4, 6, 8, 12)

# The decode kernel gives one work-group per row (and splits very long rows
# across work-groups), so it only saturates the device for narrow batches; the
# prefill kernel switches to radix sort once the row count is large.
_QSA_TOPK_DECODE_MAX_ROWS = 256


@cache
def _xpu_topk_per_row_ops() -> tuple[Callable, Callable] | None:
    """Resolve the `_C` top_k_per_row decode/prefill ops, or `None` when
    `vllm_xpu_kernels` is missing or was built without them."""
    try:
        import vllm_xpu_kernels._C  # noqa: F401
    except ImportError:
        return None
    decode = getattr(torch.ops._C, "top_k_per_row_decode", None)
    prefill = getattr(torch.ops._C, "top_k_per_row_prefill", None)
    if decode is None or prefill is None:
        return None
    return decode, prefill


def _supports_deepklox(
    *tensors: torch.Tensor | None,
) -> bool:
    required = [tensor for tensor in tensors if tensor is not None]
    return (
        _DEEPKLOX_AVAILABLE
        and bool(required)
        and all(
            tensor.device.type == "xpu"
            and tensor.dtype == torch.bfloat16
            and tensor.is_contiguous()
            for tensor in required
        )
    )


def _supports_deepklox_qsa(
    *tensors: torch.Tensor,
) -> bool:
    if not tensors or not _DEEPKLOX_AVAILABLE:
        return False
    device = tensors[0].device
    return device.type == "xpu" and all(tensor.device == device for tensor in tensors)


def _log_deepklox_dispatch() -> None:
    logger.info_once("Using DeepKloX Qwen4Exp compute kernels.")


def _log_xpu_kernels_dispatch() -> None:
    logger.info_once("Using vLLM XPU Qwen4Exp memory kernels.")


def _reject_qsa_contract(
    op_name: str,
    reason: str,
    raise_on_error: bool,
) -> None:
    if raise_on_error:
        raise RuntimeError(f"{op_name} rejected its input contract: {reason}")
    return None


def _deepklox_grouped_gemma_rmsnorm(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    num_groups: int,
) -> torch.Tensor:
    assert _dk_grouped_gemma_rmsnorm is not None
    return _dk_grouped_gemma_rmsnorm(inputs, weight, epsilon, num_groups)


def _deepklox_hc_silu(inputs: torch.Tensor, hc_count: int) -> torch.Tensor:
    assert _dk_hc_silu is not None
    return _dk_hc_silu(inputs, hc_count)


def _deepklox_hc_gate_mix(
    inputs: torch.Tensor,
    gate: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    assert _dk_hc_gate_mix is not None
    return _dk_hc_gate_mix(inputs, gate, hc_count)


def _deepklox_hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    assert _dk_hc_combine is not None
    return _dk_hc_combine(residual, block_output, injection, hc_count)


def _deepklox_hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    weight: torch.Tensor,
    epsilon: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert _dk_hc_combine_norm is not None
    return _dk_hc_combine_norm(
        residual,
        block_output,
        injection,
        weight,
        epsilon,
        hc_count,
    )


def _deepklox_ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key: torch.Tensor,
    norm_query: torch.Tensor,
    norm_conv: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert _dk_ple_gate is not None
    return _dk_ple_gate(
        key,
        value,
        hidden,
        norm_key,
        norm_query,
        norm_conv,
        epsilon,
    )


def _same_shape_fake(inputs: torch.Tensor, *args: object) -> torch.Tensor:
    del args
    return torch.empty_like(inputs)


def _hc_combine_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    del block_output, injection, hc_count
    return torch.empty_like(residual)


def _hc_gate_mix_fake(
    inputs: torch.Tensor,
    gate: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    del gate
    return inputs.new_empty((inputs.shape[0], inputs.shape[1] // hc_count))


def _hc_combine_norm_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    weight: torch.Tensor,
    epsilon: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del block_output, injection, weight, epsilon, hc_count
    return torch.empty_like(residual), torch.empty_like(residual)


def _ple_gate_fake(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key: torch.Tensor,
    norm_query: torch.Tensor,
    norm_conv: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    del key, value, norm_key, norm_query, norm_conv, epsilon
    return torch.empty_like(hidden), torch.empty_like(hidden)


if _DEEPKLOX_AVAILABLE:
    direct_register_custom_op(
        op_name="qwen4_exp_grouped_gemma_rmsnorm",
        op_func=_deepklox_grouped_gemma_rmsnorm,
        fake_impl=_same_shape_fake,
    )
    direct_register_custom_op(
        op_name="qwen4_exp_hc_silu",
        op_func=_deepklox_hc_silu,
        fake_impl=_same_shape_fake,
    )
    direct_register_custom_op(
        op_name="qwen4_exp_hc_gate_mix",
        op_func=_deepklox_hc_gate_mix,
        fake_impl=_hc_gate_mix_fake,
    )
    direct_register_custom_op(
        op_name="qwen4_exp_hc_combine",
        op_func=_deepklox_hc_combine,
        fake_impl=_hc_combine_fake,
    )
    direct_register_custom_op(
        op_name="qwen4_exp_hc_combine_norm",
        op_func=_deepklox_hc_combine_norm,
        fake_impl=_hc_combine_norm_fake,
    )
    direct_register_custom_op(
        op_name="qwen4_exp_ple_gate",
        op_func=_deepklox_ple_gate,
        fake_impl=_ple_gate_fake,
    )


def grouped_gemma_rmsnorm(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    num_groups: int,
) -> torch.Tensor | None:
    if (
        not _supports_deepklox(inputs, weight)
        or inputs.ndim != 2
        or num_groups <= 0
        or inputs.shape[1] % num_groups != 0
        or weight.numel() not in (inputs.shape[1] // num_groups, inputs.shape[1])
    ):
        return None
    _log_deepklox_dispatch()
    return torch.ops.vllm.qwen4_exp_grouped_gemma_rmsnorm(
        inputs,
        weight,
        epsilon,
        num_groups,
    )


def hc_silu(inputs: torch.Tensor, hc_count: int) -> torch.Tensor | None:
    if not _supports_deepklox(inputs) or hc_count <= 0:
        return None
    _log_deepklox_dispatch()
    return torch.ops.vllm.qwen4_exp_hc_silu(inputs, hc_count)


def hc_gate_mix(
    inputs: torch.Tensor,
    gate: torch.Tensor,
    hc_count: int,
) -> torch.Tensor | None:
    if (
        not _supports_deepklox(inputs, gate)
        or inputs.ndim != 2
        or gate.shape != inputs.shape
        or hc_count <= 0
        or inputs.shape[1] % hc_count != 0
    ):
        return None
    _log_deepklox_dispatch()
    return torch.ops.vllm.qwen4_exp_hc_gate_mix(inputs, gate, hc_count)


def hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor | None:
    if (
        not _supports_deepklox(residual, block_output, injection)
        or residual.ndim != 2
        or block_output.ndim != 2
        or hc_count <= 0
        or residual.shape[1] % hc_count != 0
    ):
        return None
    hidden_size = residual.shape[1] // hc_count
    if block_output.shape != (residual.shape[0], hidden_size) or (
        injection is not None and injection.shape != (residual.shape[0], hc_count)
    ):
        return None
    _log_deepklox_dispatch()
    return torch.ops.vllm.qwen4_exp_hc_combine(
        residual,
        block_output,
        injection,
        hc_count,
    )


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor | None,
    weight: torch.Tensor,
    epsilon: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not _supports_deepklox(
        residual,
        block_output,
        injection,
        weight,
    ) or (
        residual.ndim != 2
        or block_output.ndim != 2
        or hc_count <= 0
        or residual.shape[1] % hc_count != 0
    ):
        return None
    hidden_size = residual.shape[1] // hc_count
    if (
        block_output.shape != (residual.shape[0], hidden_size)
        or weight.numel() not in (hidden_size, residual.shape[1])
        or (injection is not None and injection.shape != (residual.shape[0], hc_count))
    ):
        return None
    _log_deepklox_dispatch()
    return torch.ops.vllm.qwen4_exp_hc_combine_norm(
        residual,
        block_output,
        injection,
        weight,
        epsilon,
        hc_count,
    )


def has_qsa_mqa_paged() -> bool:
    """Whether DeepKloX paged MQA indexer kernels are available."""
    return _DEEPKLOX_AVAILABLE


def qsa_mqa_paged(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_request: torch.Tensor,
    visible_blocks: torch.Tensor,
    num_columns: int | None = None,
    score_scale: float | None = None,
    *,
    query_start_loc: torch.Tensor | None = None,
    max_query_len: int | None = None,
    raise_on_error: bool = False,
) -> torch.Tensor | None:
    """Score compressed QSA keys through the DeepKloX paged MQA kernel."""
    use_fp8 = key_cache.dtype == torch.float8_e4m3fn
    tensors = (
        query,
        key_cache,
        page_table,
        token_to_request,
        visible_blocks,
    )
    if use_fp8 and query_start_loc is not None:
        tensors = (*tensors, query_start_loc)
    columns = (
        page_table.shape[1] * key_cache.shape[1]
        if num_columns is None and page_table.ndim == 2 and key_cache.ndim == 4
        else num_columns
    )
    error: str | None = None
    if not _supports_deepklox_qsa(*tensors):
        error = "DeepKloX or common XPU device support is unavailable"
    elif query.ndim != 3:
        error = f"query must be rank 3, got shape {tuple(query.shape)}"
    elif query.dtype not in (
        (torch.bfloat16, torch.float8_e4m3fn) if use_fp8 else (torch.bfloat16,)
    ):
        error = f"query dtype must be bfloat16/fp8, got {query.dtype}"
    elif query.stride(2) != 1:
        error = f"query head dimension must be contiguous, got stride {query.stride()}"
    elif query.shape[1] <= 0 or query.shape[2] not in (64, 128, 256):
        error = f"unsupported query head shape {tuple(query.shape[1:])}"
    elif use_fp8 and (query.shape[1] != 4 or query.shape[2] != 128):
        error = f"qsa_mqa_paged_fp8 requires [rows, 4, 128], got {tuple(query.shape)}"
    elif use_fp8 and (query_start_loc is None or max_query_len is None):
        error = "qsa_mqa_paged_fp8 requires query_start_loc and max_query_len"
    elif key_cache.ndim != 4:
        error = f"key_cache must be rank 4, got shape {tuple(key_cache.shape)}"
    elif (
        key_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        or key_cache.shape[2] != 1
        or key_cache.shape[3] != query.shape[2]
        or key_cache.stride(3) != 1
    ):
        error = (
            "key_cache must be contiguous BF16/FP8 [blocks, states, 1, head_dim], "
            f"got shape={tuple(key_cache.shape)}, dtype={key_cache.dtype}, "
            f"stride={key_cache.stride()}"
        )
    elif (
        page_table.ndim != 2
        or page_table.dtype != torch.int32
        or page_table.stride(1) != 1
    ):
        error = (
            "page_table must be contiguous int32 rank 2, "
            f"got shape={tuple(page_table.shape)}, dtype={page_table.dtype}, "
            f"stride={page_table.stride()}"
        )
    elif (
        token_to_request.shape != (query.shape[0],)
        or token_to_request.dtype != torch.int32
        or token_to_request.stride(0) != 1
    ):
        error = (
            "token_to_request must be contiguous int32 [query_rows], "
            f"got shape={tuple(token_to_request.shape)}, "
            f"dtype={token_to_request.dtype}"
        )
    elif (
        visible_blocks.shape != (query.shape[0],)
        or visible_blocks.dtype != torch.int32
        or visible_blocks.stride(0) != 1
    ):
        error = (
            "visible_blocks must be contiguous int32 [query_rows], "
            f"got shape={tuple(visible_blocks.shape)}, "
            f"dtype={visible_blocks.dtype}"
        )
    elif columns is None or columns < 0:
        error = f"num_columns must be nonnegative, got {columns}"
    elif score_scale is not None and score_scale <= 0:
        error = f"score_scale must be positive, got {score_scale}"
    elif query.shape[0] > 0 and (
        not all(key_cache.shape[:2]) or not all(page_table.shape)
    ):
        error = "nonempty queries require nonempty cache and page-table storage"
    if error is not None:
        _reject_qsa_contract("qsa_mqa_paged", error, raise_on_error)
        return None
    _log_deepklox_dispatch()
    if use_fp8:
        assert _dk_qsa_mqa_paged_fp8 is not None
        query_fp8 = (
            query
            if query.dtype == torch.float8_e4m3fn and query.is_contiguous()
            else query.to(torch.float8_e4m3fn).contiguous()
        )
        assert query_start_loc is not None and max_query_len is not None
        return _dk_qsa_mqa_paged_fp8(
            query_fp8,
            key_cache,
            page_table,
            query_start_loc,
            visible_blocks,
            int(max_query_len),
            columns,
            score_scale,
        )
    assert _dk_qsa_mqa_paged is not None
    return _dk_qsa_mqa_paged(
        query,
        key_cache,
        page_table,
        token_to_request,
        visible_blocks,
        columns,
        score_scale,
    )


def qsa_topk_blocks(
    scores: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_indices: torch.Tensor,
    *,
    raise_on_error: bool = False,
) -> torch.Tensor | None:
    """Select the highest-scoring compressed blocks per row.

    Rows shorter than the requested top-k are padded with `-1` by the kernel.
    """
    ops = _xpu_topk_per_row_ops()
    rows = scores.shape[0] if scores.ndim == 2 else -1
    block_topk = block_indices.shape[1] if block_indices.ndim == 2 else -1
    error: str | None = None
    if ops is None:
        error = "vllm_xpu_kernels top_k_per_row ops are unavailable"
    elif scores.device.type != "xpu" or any(
        tensor.device != scores.device for tensor in (visible_blocks, block_indices)
    ):
        error = "scores, visible_blocks and block_indices must share one XPU device"
    elif scores.ndim != 2 or scores.dtype != torch.float32:
        error = (
            "scores must be float32 rank 2, "
            f"got shape={tuple(scores.shape)}, dtype={scores.dtype}"
        )
    elif (
        visible_blocks.shape != (rows,)
        or visible_blocks.dtype != torch.int32
        or visible_blocks.stride(0) != 1
    ):
        error = (
            "visible_blocks must be contiguous int32 [rows], "
            f"got shape={tuple(visible_blocks.shape)}, "
            f"dtype={visible_blocks.dtype}"
        )
    elif (
        block_indices.ndim != 2
        or block_indices.shape[0] != rows
        or block_topk <= 0
        or block_indices.dtype != torch.int32
        or not block_indices.is_contiguous()
    ):
        error = (
            "block_indices must be contiguous int32 [rows, block_topk], "
            f"got shape={tuple(block_indices.shape)}, "
            f"dtype={block_indices.dtype}"
        )
    if error is not None:
        _reject_qsa_contract("qsa_topk_blocks", error, raise_on_error)
        return None
    assert ops is not None
    decode, prefill = ops
    _log_xpu_kernels_dispatch()
    if rows <= _QSA_TOPK_DECODE_MAX_ROWS:
        decode(
            scores,
            1,
            visible_blocks,
            block_indices,
            rows,
            scores.stride(0),
            scores.stride(1),
            block_topk,
        )
    else:
        prefill(
            scores,
            torch.zeros_like(visible_blocks),
            visible_blocks,
            block_indices,
            rows,
            scores.stride(0),
            scores.stride(1),
            block_topk,
        )
    return block_indices


def _rows_aligned16(tensor: torch.Tensor) -> bool:
    return tensor.data_ptr() % 16 == 0 and all(
        size <= 1 or stride * tensor.element_size() % 16 == 0
        for size, stride in zip(tensor.shape[:-1], tensor.stride()[:-1])
    )


def _sparse_attention_contract_error(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_request: torch.Tensor,
    out: torch.Tensor,
    sm_scale: float | None,
    output_gate: torch.Tensor | None,
    k_scale: float | None,
    v_scale: float | None,
    metadata: tuple[torch.Tensor, ...] = (),
) -> str | None:
    """Why DeepKloX sparse attention cannot run on these inputs, if it cannot."""
    tensors = (
        query,
        key_cache,
        value_cache,
        logical_indices,
        block_table,
        token_to_request,
        out,
        *metadata,
    ) + (() if output_gate is None else (output_gate,))
    error = None
    if not _supports_deepklox_qsa(*tensors):
        error = "DeepKloX or common XPU device support is unavailable"
    elif output_gate is not None and (
        output_gate.shape != query.shape
        or output_gate.dtype != torch.bfloat16
        or output_gate.stride(-1) != 1
        or not _rows_aligned16(output_gate)
    ):
        error = (
            "output_gate must match the query shape as BF16 with 16-byte "
            f"aligned rows, got shape={tuple(output_gate.shape)}, "
            f"dtype={output_gate.dtype}, stride={output_gate.stride()}"
        )
    elif query.ndim != 3:
        error = f"query must be rank 3, got shape {tuple(query.shape)}"
    elif query.dtype != torch.bfloat16 or query.shape[2] != 256 or query.stride(2) != 1:
        error = (
            "query must be contiguous BF16 [rows, heads, 256], "
            f"got shape={tuple(query.shape)}, dtype={query.dtype}, "
            f"stride={query.stride()}"
        )
    elif key_cache.ndim != 4:
        error = f"key_cache must be rank 4, got shape {tuple(key_cache.shape)}"
    elif (
        value_cache.shape != key_cache.shape
        or value_cache.stride() != key_cache.stride()
        or key_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        or value_cache.dtype != key_cache.dtype
        or key_cache.shape[3] != query.shape[2]
        or key_cache.shape[2] <= 0
        or query.shape[1] % key_cache.shape[2] != 0
        or key_cache.stride(3) != 1
        or value_cache.stride(3) != 1
    ):
        error = (
            "K/V caches must be matching contiguous BF16 or FP8 (e4m3) GQA pages, "
            f"got K shape={tuple(key_cache.shape)}, K stride={key_cache.stride()}, "
            f"K dtype={key_cache.dtype}, V shape={tuple(value_cache.shape)}, "
            f"V stride={value_cache.stride()}, V dtype={value_cache.dtype}"
        )
    elif (key_cache.dtype == torch.float8_e4m3fn) != (
        k_scale is not None and v_scale is not None
    ) or any(
        scale is not None and not (math.isfinite(scale) and scale > 0)
        for scale in (k_scale, v_scale)
    ):
        error = (
            "FP8 K/V caches need positive k_scale and v_scale (BF16 caches "
            f"take neither), got {key_cache.dtype} with {k_scale}, {v_scale}"
        )
    elif (
        logical_indices.ndim != 2
        or logical_indices.shape[0] != query.shape[0]
        or logical_indices.shape[1] <= 0
        or logical_indices.dtype != torch.int32
        or logical_indices.stride(1) != 1
    ):
        error = (
            "logical_indices must be contiguous int32 [query_rows, selected], "
            f"got shape={tuple(logical_indices.shape)}, "
            f"dtype={logical_indices.dtype}"
        )
    elif (
        block_table.ndim != 2
        or block_table.dtype != torch.int32
        or block_table.stride(1) != 1
    ):
        error = (
            "block_table must be contiguous int32 rank 2, "
            f"got shape={tuple(block_table.shape)}, dtype={block_table.dtype}"
        )
    elif (
        token_to_request.shape != (query.shape[0],)
        or token_to_request.dtype != torch.int32
        or token_to_request.stride(0) != 1
    ):
        error = (
            "token_to_request must be contiguous int32 [query_rows], "
            f"got shape={tuple(token_to_request.shape)}, "
            f"dtype={token_to_request.dtype}"
        )
    elif out.shape != query.shape or out.dtype != torch.bfloat16 or out.stride(2) != 1:
        error = (
            "out must match query shape with contiguous BF16 head dimension, "
            f"got shape={tuple(out.shape)}, dtype={out.dtype}, "
            f"stride={out.stride()}"
        )
    elif sm_scale is not None and sm_scale <= 0:
        error = f"sm_scale must be positive, got {sm_scale}"
    elif query.shape[0] > 0 and (
        not all(key_cache.shape[:3]) or not all(block_table.shape)
    ):
        error = "nonempty queries require nonempty cache and block-table storage"
    return error


def _sparse_attention_kwargs(
    k_scale: float | None,
    v_scale: float | None,
    output_gate: torch.Tensor | None,
) -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if k_scale is not None:
        kwargs.update(k_scale=k_scale, v_scale=v_scale)
    if output_gate is not None:
        kwargs.update(output_gate=output_gate, round_before_gate=True)
    return kwargs


def _qsa_padded_head_group(query: torch.Tensor, key_cache: torch.Tensor) -> int | None:
    """The built head group to zero-pad the query heads to, or None to launch
    as is (a built group, or none fits: DeepKloX then rejects it)."""
    if query.ndim != 3 or key_cache.ndim != 4 or key_cache.shape[2] <= 0:
        return None
    num_heads, num_kv_heads = query.shape[1], key_cache.shape[2]
    group = num_heads // num_kv_heads
    if num_heads % num_kv_heads or group in _DEEPKLOX_QSA_HEAD_GROUPS:
        return None
    padded_group = next((g for g in _DEEPKLOX_QSA_HEAD_GROUPS if g > group), None)
    if padded_group is not None:
        logger.info_once(
            "QSA sparse attention pads %d query heads per KV head to DeepKloX's "
            "%d-head group",
            group,
            padded_group,
        )
    return padded_group


def _pad_query_heads(
    tensor: torch.Tensor, num_kv_heads: int, padded_group: int
) -> torch.Tensor:
    """[rows, kv * group, dim] -> [rows, kv * padded_group, dim], zero heads
    after each KV head's own: a kernel owns one contiguous range of
    padded_group query heads per KV head, and heads never mix."""
    rows, num_heads, dim = tensor.shape
    padded = tensor.new_zeros(rows, num_kv_heads, padded_group, dim)
    padded[:, :, : num_heads // num_kv_heads] = tensor.unflatten(1, (num_kv_heads, -1))
    return padded.flatten(1, 2)


def _unpad_query_heads(
    padded: torch.Tensor, out: torch.Tensor, num_kv_heads: int
) -> torch.Tensor:
    group = out.shape[1] // num_kv_heads
    out.unflatten(1, (num_kv_heads, group)).copy_(
        padded.unflatten(1, (num_kv_heads, -1))[:, :, :group]
    )
    return out


def qsa_sparse_paged_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_request: torch.Tensor,
    out: torch.Tensor,
    *,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    output_gate: torch.Tensor | None = None,
    raise_on_error: bool = False,
) -> torch.Tensor | None:
    """Run DeepKloX sparse GQA over selected logical cache positions."""
    padded_group = _qsa_padded_head_group(query, key_cache)
    if padded_group is not None:
        num_kv_heads = key_cache.shape[2]
        padded_out = qsa_sparse_paged_attention(
            _pad_query_heads(query, num_kv_heads, padded_group),
            key_cache,
            value_cache,
            logical_indices,
            block_table,
            token_to_request,
            query.new_empty(
                query.shape[0], num_kv_heads * padded_group, query.shape[2]
            ),
            sm_scale=sm_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=None
            if output_gate is None
            else _pad_query_heads(output_gate, num_kv_heads, padded_group),
            raise_on_error=raise_on_error,
        )
        if padded_out is None:
            return None
        return _unpad_query_heads(padded_out, out, num_kv_heads)
    error = _sparse_attention_contract_error(
        query,
        key_cache,
        value_cache,
        logical_indices,
        block_table,
        token_to_request,
        out,
        sm_scale,
        output_gate,
        k_scale,
        v_scale,
    )
    if error is not None:
        _reject_qsa_contract(
            "qsa_sparse_paged_attention",
            error,
            raise_on_error,
        )
        return None
    assert _dk_qsa_sparse_paged_attention is not None
    _log_deepklox_dispatch()
    return _dk_qsa_sparse_paged_attention(
        query,
        key_cache,
        value_cache,
        logical_indices,
        block_table,
        token_to_request,
        out,
        sm_scale=sm_scale,
        **_sparse_attention_kwargs(k_scale, v_scale, output_gate),
    )


def qsa_sparse_paged_attention_blocks(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    selected_blocks: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    slot_mapping: torch.Tensor,
    compress_ratio: int,
    block_table: torch.Tensor,
    token_to_request: torch.Tensor,
    out: torch.Tensor,
    *,
    sm_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    output_gate: torch.Tensor | None = None,
    raise_on_error: bool = False,
) -> torch.Tensor | None:
    """`qsa_sparse_paged_attention` over the indexer's top-k blocks."""
    rows = query.shape[0] if query.ndim == 3 else -1
    padded_group = _qsa_padded_head_group(query, key_cache)
    if padded_group is not None:
        num_kv_heads = key_cache.shape[2]
        padded_out = qsa_sparse_paged_attention_blocks(
            _pad_query_heads(query, num_kv_heads, padded_group),
            key_cache,
            value_cache,
            selected_blocks,
            query_positions,
            sequence_lengths,
            slot_mapping,
            compress_ratio,
            block_table,
            token_to_request,
            query.new_empty(rows, num_kv_heads * padded_group, query.shape[2]),
            sm_scale=sm_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=None
            if output_gate is None
            else _pad_query_heads(output_gate, num_kv_heads, padded_group),
            raise_on_error=raise_on_error,
        )
        if padded_out is None:
            return None
        return _unpad_query_heads(padded_out, out, num_kv_heads)
    metadata = (query_positions, sequence_lengths, slot_mapping)
    error = _sparse_attention_contract_error(
        query,
        key_cache,
        value_cache,
        selected_blocks,
        block_table,
        token_to_request,
        out,
        sm_scale,
        output_gate,
        k_scale,
        v_scale,
        metadata,
    )
    if error is None and not (
        query_positions.shape == (rows,)
        and query_positions.dtype == torch.int64
        and query_positions.stride(0) == 1
        and sequence_lengths.ndim == 1
        and sequence_lengths.dtype == torch.int32
        and sequence_lengths.stride(0) == 1
        and slot_mapping.ndim == 1
        and slot_mapping.shape[0] >= rows
        and slot_mapping.dtype == torch.int64
        and slot_mapping.stride(0) == 1
    ):
        error = (
            "block expansion needs contiguous int64 [rows] positions, int32 "
            "sequence lengths and an int64 slot mapping covering the rows"
        )
    elif error is None and (
        compress_ratio <= 0 or compress_ratio & (compress_ratio - 1)
    ):
        error = f"compress_ratio must be a power of two, got {compress_ratio}"
    if error is not None:
        _reject_qsa_contract("qsa_sparse_paged_attention_blocks", error, raise_on_error)
        return None
    assert _dk_qsa_sparse_paged_attention_blocks is not None
    _log_deepklox_dispatch()
    return _dk_qsa_sparse_paged_attention_blocks(
        query,
        key_cache,
        value_cache,
        selected_blocks,
        query_positions,
        sequence_lengths,
        slot_mapping,
        compress_ratio,
        block_table,
        token_to_request,
        out,
        sm_scale=sm_scale,
        **_sparse_attention_kwargs(k_scale, v_scale, output_gate),
    )


def _ple_gate_contract_error(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key: torch.Tensor,
    norm_query: torch.Tensor,
    norm_conv: torch.Tensor,
) -> str | None:
    """Why the fused PLE gate cannot run on these inputs, or None if it can."""
    error: str | None = None
    if not _supports_deepklox(key, value, hidden, norm_key, norm_query, norm_conv):
        error = (
            "DeepKloX ple_gate is unavailable or inputs are not contiguous "
            "bfloat16 XPU tensors"
        )
    elif key.ndim != 2 or value.ndim != 2 or hidden.ndim != 2:
        error = "key, value and hidden must be rank 2"
    elif value.shape[1] <= 0 or hidden.shape[1] % value.shape[1] != 0:
        error = f"hidden width {hidden.shape[1]} is not a multiple of value width"
    elif key.shape[0] != hidden.shape[0] or value.shape[0] != hidden.shape[0]:
        error = "key, value and hidden row counts differ"
    elif key.shape[1] != hidden.shape[1]:
        error = f"key width {key.shape[1]} != hidden width {hidden.shape[1]}"
    elif any(
        norm.numel() != hidden.shape[1] for norm in (norm_key, norm_query, norm_conv)
    ):
        error = "norm weights must have hidden-width elements"
    return error


def ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key: torch.Tensor,
    norm_query: torch.Tensor,
    norm_conv: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused PLE gate, or None when the kernel contract is not met."""
    if _ple_gate_contract_error(key, value, hidden, norm_key, norm_query, norm_conv):
        return None
    _log_deepklox_dispatch()
    return torch.ops.vllm.qwen4_exp_ple_gate(
        key,
        value,
        hidden,
        norm_key,
        norm_query,
        norm_conv,
        epsilon,
    )


__all__ = [
    "grouped_gemma_rmsnorm",
    "has_qsa_mqa_paged",
    "hc_combine",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_silu",
    "ple_gate",
    "qsa_mqa_paged",
    "qsa_sparse_paged_attention",
    "qsa_sparse_paged_attention_blocks",
    "qsa_topk_blocks",
]
