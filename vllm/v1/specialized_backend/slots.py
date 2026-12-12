# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Registration slots: named points where a selected specialized backend installs
an implementation that generic code calls instead of importing the backend.

A slot holds at most one implementation. An empty slot (the default) means the
caller runs its stock path, so with no backend selected nothing changes. Generic
classes expose their slots as `register_*` classmethods (for example
`FlashInferMLASparseBackend.register_prefill_impl`), and look them up with
`slot.get()`.

The implementation's contract is the slot's: it is called with the caller's
arguments and returns None when it does not cover them (the caller then runs its
stock path), so a backend can register once and decide per shape.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

_LOCK = threading.Lock()
_SLOTS: dict[str, HookSlot] = {}


class HookSlot:
    """One named registration point."""

    __slots__ = ("name", "doc", "_impl", "_owner")

    def __init__(self, name: str, doc: str = "") -> None:
        self.name = name
        self.doc = doc
        self._impl: Callable[..., Any] | None = None
        self._owner: str | None = None

    def register(
        self, impl: Callable[..., Any], *, owner: str, replace: bool = False
    ) -> None:
        """Install `impl` for `owner` (a backend name). A second owner raises
        unless `replace` (two backends must not silently fight over one slot)."""
        with _LOCK:
            if self._impl is not None and not replace and self._owner != owner:
                raise RuntimeError(
                    f"slot {self.name!r} already holds an implementation of "
                    f"{self._owner!r}; {owner!r} cannot register another"
                )
            self._impl, self._owner = impl, owner

    def clear(self) -> None:
        with _LOCK:
            self._impl, self._owner = None, None

    def get(self) -> Callable[..., Any] | None:
        """The registered implementation, or None (run the stock path)."""
        return self._impl

    @property
    def owner(self) -> str | None:
        return self._owner

    def __repr__(self) -> str:
        return f"HookSlot({self.name!r}, owner={self._owner!r})"


def slot(name: str, doc: str = "") -> HookSlot:
    """The process-wide slot named `name` (created on first use)."""
    with _LOCK:
        existing = _SLOTS.get(name)
        if existing is None:
            existing = _SLOTS[name] = HookSlot(name, doc)
        return existing


def registered_slots() -> dict[str, str | None]:
    """`{slot name: owner}` of every slot holding an implementation."""
    with _LOCK:
        return {n: s.owner for n, s in _SLOTS.items() if s.get() is not None}


def all_slots() -> dict[str, HookSlot]:
    with _LOCK:
        return dict(_SLOTS)


# The registration points of the attention, MLA and indexer code. Declared here so
# they exist (empty) before any backend module is imported.
FLASHINFER_MLA_SPARSE_PREFILL = slot(
    "flashinfer_mla_sparse.prefill",
    "Sparse-MLA prefill attention of FlashInferMLASparseBackend (a per-layer "
    "binder: `impl(layer_impl, vllm_config)` returns the layer's binding or None).",
)
FLASHINFER_MLA_SPARSE_PREFILL_KV_INSERT = slot(
    "flashinfer_mla_sparse.prefill_kv_insert",
    "KV-cache insert of FlashInferMLASparseBackend prefill chunks.",
)
MLA_FUSED_UK_QUERY = slot(
    "mla_attention.fused_uk_query",
    "Fused W_UK + RoPE (+ quantize) query projection of MLAAttention.",
)
SPARSE_INDEXER_PREFILL_STEP = slot(
    "sparse_attn_indexer.prefill_step",
    "Prefill indexer step (scores + top-k) of SparseAttnIndexer.",
)
SPARSE_INDEXER_DCP_TOPK_EXCHANGE = slot(
    "sparse_attn_indexer.dcp_topk_exchange",
    "DCP top-k candidate exchange of SparseAttnIndexer.",
)
