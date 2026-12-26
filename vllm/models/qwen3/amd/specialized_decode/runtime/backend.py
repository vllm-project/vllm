# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native op wrapper for the Qwen3 ROCm dense backend."""

from __future__ import annotations

import functools
from collections.abc import Sequence

import torch


@functools.cache
def arch() -> str:
    from vllm.platforms.rocm import _get_gcn_arch

    return _get_gcn_arch().split(":")[0]


def _ops():
    return getattr(torch.ops, "_rocm_C", None)


def available() -> bool:
    ops = _ops()
    return bool(
        ops is not None
        and hasattr(ops, "qwen3_dense_create_v2")
        and hasattr(ops, "qwen3_dense_bind_v2")
        and hasattr(ops, "qwen3_dense_launch")
        and hasattr(ops, "qwen3_dense_status")
        and hasattr(ops, "qwen3_dense_max_ctx")
        and hasattr(ops, "qwen3_dense_shape")
        and hasattr(ops, "qwen3_dense_pack_vocab")
        and hasattr(ops, "qwen3_dense_project_vocab")
        and hasattr(ops, "qwen3_dense_free")
    )


@functools.cache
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
    int8_weights: bool,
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
        ops.qwen3_dense_create_v2(
            matrix_ptrs,
            row_stride_vecs,
            norm_ptrs,
            embed,
            out_norm,
            rope_cache,
            max_pos,
            int8_weights,
        )
    )


def bind(
    handle: int,
    key_ptrs: Sequence[int],
    value_ptrs: Sequence[int],
    block_size: int,
    num_blocks: int,
    rdna_kv: bool,
) -> int:
    ops = _require_ops()
    key_ptrs_tensor = torch.tensor(list(key_ptrs), dtype=torch.int64)
    value_ptrs_tensor = torch.tensor(list(value_ptrs), dtype=torch.int64)
    return int(
        ops.qwen3_dense_bind_v2(
            handle,
            key_ptrs_tensor,
            value_ptrs_tensor,
            block_size,
            num_blocks,
            rdna_kv,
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


class PackedVocabulary:
    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight
        # The native format stores four 512-value tiles per 2048-value row.
        tiles = weight.shape[0] * 4
        self.packed = torch.empty(tiles * 768, dtype=torch.uint8, device=weight.device)
        self.flags = torch.empty(tiles, dtype=torch.uint8, device=weight.device)
        mismatch = torch.zeros((), dtype=torch.int32, device=weight.device)
        _require_ops().qwen3_dense_pack_vocab(weight, self.packed, self.flags, mismatch)
        if mismatch.item():
            raise RuntimeError("Qwen3 packed vocabulary verification failed")

    def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = hidden_states.new_empty((1, self.weight.shape[0]))
        _require_ops().qwen3_dense_project_vocab(
            self.weight, self.packed, self.flags, hidden_states, logits
        )
        return logits


def max_ctx() -> int:
    return int(_require_ops().qwen3_dense_max_ctx())


def free(handle: int | None) -> None:
    if handle is None:
        return
    _require_ops().qwen3_dense_free(handle)
