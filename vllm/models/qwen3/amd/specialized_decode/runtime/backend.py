# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native op wrapper for the Qwen3 ROCm dense backend."""

from __future__ import annotations

import functools
from collections.abc import Sequence

import torch

from vllm.platforms.rocm import _get_gcn_arch


@functools.cache
def arch() -> str:
    return _get_gcn_arch().split(":")[0]


def _ops():
    return getattr(torch.ops, "_rocm_C", None)


def available() -> bool:
    ops = _ops()
    return bool(
        ops is not None
        and hasattr(ops, "qwen3_dense_create")
        and hasattr(ops, "qwen3_dense_bind")
        and hasattr(ops, "qwen3_dense_launch")
        and hasattr(ops, "qwen3_dense_status")
        and hasattr(ops, "qwen3_dense_max_ctx")
        and hasattr(ops, "qwen3_dense_shape")
        and hasattr(ops, "qwen3_dense_free")
    )


def _require_ops():
    ops = _ops()
    if not available() or ops is None:
        raise ValueError(
            "Qwen3 RDNA dense specialized decode ops are unavailable in "
            "torch.ops._rocm_C; rebuild the ROCm extension"
        )
    return ops


def shape() -> dict[str, int]:
    values = list(_require_ops().qwen3_dense_shape())
    keys = (
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "qk_norm",
    )
    return dict(zip(keys, values, strict=True))


def create(
    *,
    layers: Sequence,
    embed: torch.Tensor,
    out_norm: torch.Tensor,
    rope_cache: torch.Tensor,
    max_pos: int,
) -> int:
    ops = _require_ops()
    matrix_ptrs = torch.tensor(
        [
            [
                layer.q.data_ptr(),
                layer.k.data_ptr(),
                layer.v.data_ptr(),
                layer.o.data_ptr(),
                layer.gate.data_ptr(),
                layer.up.data_ptr(),
                layer.down.data_ptr(),
            ]
            for layer in layers
        ],
        dtype=torch.int64,
    )
    row_stride_vecs = torch.tensor(
        [
            [
                layer.q.stride(0) // 8,
                layer.k.stride(0) // 8,
                layer.v.stride(0) // 8,
                layer.o.stride(0) // 8,
                layer.gate.stride(0) // 8,
                layer.up.stride(0) // 8,
                layer.down.stride(0) // 8,
            ]
            for layer in layers
        ],
        dtype=torch.int64,
    )
    norm_ptrs = torch.tensor(
        [
            [
                layer.attn_norm.data_ptr(),
                layer.ffn_norm.data_ptr(),
                layer.q_norm.data_ptr(),
                layer.k_norm.data_ptr(),
            ]
            for layer in layers
        ],
        dtype=torch.int64,
    )
    return int(
        ops.qwen3_dense_create(
            matrix_ptrs,
            row_stride_vecs,
            norm_ptrs,
            embed,
            out_norm,
            rope_cache,
            max_pos,
        )
    )


def bind(
    handle: int,
    key_ptrs: Sequence[int],
    value_ptrs: Sequence[int],
    block_size: int,
    num_blocks: int,
) -> int:
    ops = _require_ops()
    key_ptrs_tensor = torch.tensor(list(key_ptrs), dtype=torch.int64)
    value_ptrs_tensor = torch.tensor(list(value_ptrs), dtype=torch.int64)
    return int(
        ops.qwen3_dense_bind(
            handle,
            key_ptrs_tensor,
            value_ptrs_tensor,
            block_size,
            num_blocks,
        )
    )


def launch(
    handle: int,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    seq_lens: torch.Tensor,
    out_hidden: torch.Tensor,
    is_padding: torch.Tensor | None = None,
) -> int:
    ops = _require_ops()
    return int(
        ops.qwen3_dense_launch(
            handle,
            input_ids,
            positions,
            block_table,
            slot_mapping,
            seq_lens,
            out_hidden,
            is_padding,
        )
    )


def status(handle: int) -> int:
    return int(_require_ops().qwen3_dense_status(handle))


def max_ctx() -> int:
    return int(_require_ops().qwen3_dense_max_ctx())


def free(handle: int | None) -> None:
    if handle is None:
        return
    _require_ops().qwen3_dense_free(handle)


def kv_planes(
    kv: torch.Tensor,
    kv_heads: int,
    head_dim: int,
) -> tuple[int, int, int] | None:
    if not isinstance(kv, torch.Tensor) or kv.dtype != torch.bfloat16:
        return None
    row = kv_heads * head_dim
    if (
        kv.dim() == 5
        and kv.shape[0] == 2
        and tuple(kv.shape[3:])
        == (
            kv_heads,
            head_dim,
        )
    ):
        kv_dim, blk_dim, block_size = 0, 1, kv.shape[2]
        inner_ok = (
            kv.stride(4) == 1 and kv.stride(3) == head_dim and kv.stride(2) == row
        )
    elif kv.dim() == 4 and kv.shape[1] == 2 and kv.shape[3] == row:
        kv_dim, blk_dim, block_size = 1, 0, kv.shape[2]
        inner_ok = kv.stride(3) == 1 and kv.stride(2) == row
    else:
        return None
    if not inner_ok or kv.stride(blk_dim) != block_size * row:
        return None
    element_size = kv.element_size()
    return (
        kv.data_ptr(),
        kv.data_ptr() + kv.stride(kv_dim) * element_size,
        block_size,
    )
