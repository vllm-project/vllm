# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Declarative & introspected sparse Top-K producer -> consumer topology (`PR-2`)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, cast

import torch

from vllm.config import get_layers_from_vllm_config
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

from .certification import (
    extract_decoder_unit_key,
    is_layer_sparse_partial_certified,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from .config import LayerwiseOffloadConfig


class TopKIndexSemantics(StrEnum):
    TOKEN_ROW = "token_row"
    COMPRESSED_STATE_ROW = "compressed_state_row"
    BLOCK_KV_HEAD = "block_kv_head"


class SparseBusKind(StrEnum):
    SPARSE_LATE = "sparse_late"
    SPARSE_EARLY = "sparse_early"


@dataclass(frozen=True, slots=True)
class SparseConsumerBinding:
    """Binding between one Top-K producer layer and one KV consumer target layer."""

    producer_layer: str
    consumer_layer: str
    producer_unit_idx: int
    consumer_unit_idx: int
    delta_units: int
    bus_kind: SparseBusKind
    semantics: TopKIndexSemantics
    sparse_block_size: int | None = None
    num_kv_heads: int = 1


@dataclass(frozen=True, slots=True)
class SparseTopology:
    """Bidirectional lookup table for Table-2 sparse producer/consumer bindings."""

    by_producer: dict[str, tuple[SparseConsumerBinding, ...]]
    by_consumer: dict[str, SparseConsumerBinding]

    @property
    def is_empty(self) -> bool:
        return not self.by_consumer


def _is_indexer_name(name: str) -> bool:
    return ".indexer" in name or name.endswith(".k_cache")


def _get_topk_buf(mod: Any) -> torch.Tensor | None:
    for cand in (
        getattr(mod, "topk_indices_buffer", None),
        getattr(getattr(mod, "impl", None), "topk_indices_buffer", None),
        getattr(getattr(mod, "indexer", None), "topk_indices_buffer", None),
    ):
        if isinstance(cand, torch.Tensor) and cand.numel() > 0:
            return cand
    return None


def _resolve_semantics(
    config: LayerwiseOffloadConfig, consumer_mod: Any | None, consumer_layer: str = ""
) -> TopKIndexSemantics:
    intrinsic: TopKIndexSemantics | None = None
    if consumer_mod is not None:
        if (
            sem_attr := getattr(consumer_mod, "_layerwise_topk_semantics_", None)
        ) is not None:
            intrinsic = TopKIndexSemantics(sem_attr)
        elif (
            (
                (impl := getattr(consumer_mod, "impl", None)) is not None
                and type(impl).__name__
                in {
                    "FlashMLASparseImpl",
                    "FlashAttnMLASparseImpl",
                    "FlashAttnMLASparseFA4Impl",
                    "FlashInferMLASparseImpl",
                    "FlashInferMLASparseSM90Impl",
                    "FlashInferMLASparseSM120Impl",
                }
            )
            or (
                (idx := getattr(consumer_mod, "indexer", None)) is not None
                and type(idx).__name__ in {"Indexer", "DeepseekV32Indexer"}
                and type(idx).__module__
                in {
                    "vllm.model_executor.models.deepseek_v2",
                    "vllm.models.deepseek_v32.attention",
                }
            )
            or isinstance(consumer_mod, MLAAttention)
        ):
            intrinsic = TopKIndexSemantics.TOKEN_ROW

    if config.sparse_index_semantics is not None:
        req = TopKIndexSemantics(config.sparse_index_semantics)
        if intrinsic is not None and req != intrinsic:
            raise ValueError(
                f"sparse_index_semantics={req.value!r} conflicts with "
                f"{consumer_layer or 'consumer'} ({intrinsic.value!r})."
            )
        return req
    return intrinsic or TopKIndexSemantics.TOKEN_ROW


def build_sparse_topology(
    vllm_config: VllmConfig,
    kv_caches: Mapping[str, torch.Tensor],
    config: LayerwiseOffloadConfig,
    shared_consumer_to_target: Mapping[str, str],
    attn_layers: Mapping[str, Any] | None = None,
) -> SparseTopology:
    """Build Table-2 Producer (`Indexer`) -> Consumer (`Main KV`) bindings."""
    if not config.enable_sparse_load:
        return SparseTopology(by_producer={}, by_consumer={})
    if attn_layers is None:
        attn_layers = get_layers_from_vllm_config(
            vllm_config, cast(type[Any], AttentionLayerBase)
        )

    producer_units: dict[str, int] = {}
    producers_by_buf_ptr: dict[int, list[tuple[int, str]]] = {}
    buf_ptr_by_producer: dict[str, int] = {}

    def _reg_prod(name: str, buf: torch.Tensor | None = None) -> None:
        u_idx, _ = extract_decoder_unit_key(name, 0)
        producer_units.setdefault(name, u_idx)
        if buf is not None:
            ptr = buf.data_ptr()
            buf_ptr_by_producer.setdefault(name, ptr)
            producers_by_buf_ptr.setdefault(ptr, []).append((u_idx, name))

    for lname in kv_caches:
        if _is_indexer_name(lname):
            _reg_prod(lname)
    for lname_mod, mod in attn_layers.items():
        if _is_indexer_name(lname_mod) and (p_buf := _get_topk_buf(mod)) is not None:
            _reg_prod(lname_mod, p_buf)
        indexer = getattr(mod, "indexer", None)
        p_name = getattr(getattr(indexer, "k_cache", None), "prefix", None)
        if isinstance(p_name, str) and p_name:
            p_buf = _get_topk_buf(mod)
            _reg_prod(p_name, p_buf if p_buf is not None else _get_topk_buf(indexer))
    for lst in producers_by_buf_ptr.values():
        lst.sort(key=lambda item: (item[0], item[1]))

    def _make_binding(
        prod: str,
        target_c: str,
        p_unit: int,
        eff_c_unit: int,
        c_mod: Any | None,
        raw_c: str,
    ) -> SparseConsumerBinding:
        delta = eff_c_unit - p_unit
        return SparseConsumerBinding(
            producer_layer=prod,
            consumer_layer=target_c,
            producer_unit_idx=p_unit,
            consumer_unit_idx=eff_c_unit,
            delta_units=delta,
            bus_kind=(
                SparseBusKind.SPARSE_LATE if delta == 0 else SparseBusKind.SPARSE_EARLY
            ),
            semantics=_resolve_semantics(config, c_mod, raw_c),
            sparse_block_size=config.sparse_block_size,
            num_kv_heads=int(getattr(c_mod, "num_kv_heads", 1) or 1) if c_mod else 1,
        )

    consumers_by_target: dict[str, list[str]] = {}
    for c_alias, t_name in shared_consumer_to_target.items():
        consumers_by_target.setdefault(t_name, []).append(c_alias)

    reader_bindings: dict[str, tuple[SparseConsumerBinding, int | None]] = {}
    max_delta = config.sparse_lookahead_delta

    for raw_c, raw_p in config.sparse_producer_map.items():
        target_c = shared_consumer_to_target.get(raw_c, raw_c)
        if target_c not in kv_caches or _is_indexer_name(target_c):
            continue
        p_unit = producer_units.get(raw_p, extract_decoder_unit_key(raw_p, 0)[0])
        reader_unit = extract_decoder_unit_key(raw_c, 0)[0]
        eff_c_unit = min(reader_unit, extract_decoder_unit_key(target_c, 0)[0])
        if reader_unit < p_unit or eff_c_unit < p_unit:
            raise ValueError(
                f"Sparse consumer {raw_c!r} (unit {reader_unit}) precedes "
                f"producer {raw_p!r} (unit {p_unit})."
            )
        c_mod = attn_layers.get(raw_c) or attn_layers.get(target_c)
        own_p = getattr(
            getattr(getattr(c_mod, "indexer", None), "k_cache", None), "prefix", None
        )
        if isinstance(own_p, str) and own_p and own_p != raw_p:
            raise ValueError(
                f"sparse_producer_map[{raw_c!r}] = {raw_p!r} conflicts with {own_p!r}."
            )
        c_buf = _get_topk_buf(c_mod) if c_mod is not None else None
        buf_ptr = c_buf.data_ptr() if c_buf is not None else None
        if c_buf is not None:
            writers = producers_by_buf_ptr.get(c_buf.data_ptr(), ())
            if writers:
                prec = [(pu, pn) for pu, pn in writers if pu <= reader_unit]
                if not prec or prec[-1][1] != raw_p:
                    raise ValueError(
                        f"sparse_producer_map[{raw_c!r}] = {raw_p!r} conflicts with "
                        "shared Top-K buffer writer."
                    )
            elif raw_p in buf_ptr_by_producer or producers_by_buf_ptr:
                raise ValueError(
                    f"sparse_producer_map[{raw_c!r}] = {raw_p!r} uses disjoint Top-K "
                    "buffer."
                )
        reader_bindings[raw_c] = (
            _make_binding(raw_p, target_c, p_unit, eff_c_unit, c_mod, raw_c),
            buf_ptr,
        )

    if attn_layers:
        for lname, mod in attn_layers.items():
            target_c = shared_consumer_to_target.get(lname, lname)
            if (
                lname in reader_bindings
                or target_c not in kv_caches
                or _is_indexer_name(target_c)
                or not getattr(mod, "use_sparse", False)
            ):
                continue
            reader_unit = extract_decoder_unit_key(lname, 0)[0]
            eff_c_unit = min(reader_unit, extract_decoder_unit_key(target_c, 0)[0])
            direct_p = getattr(
                getattr(getattr(mod, "indexer", None), "k_cache", None), "prefix", None
            )
            buf = _get_topk_buf(mod)
            buf_ptr = buf.data_ptr() if buf is not None else None
            chosen_p: str | None = None
            chosen_p_unit = eff_c_unit
            if isinstance(direct_p, str) and direct_p:
                chosen_p = direct_p
                chosen_p_unit = producer_units.get(
                    direct_p, extract_decoder_unit_key(direct_p, reader_unit)[0]
                )
            elif buf is not None:
                cands = [
                    (pu, pn)
                    for pu, pn in producers_by_buf_ptr.get(buf.data_ptr(), ())
                    if pu <= reader_unit
                ]
                if cands:
                    chosen_p_unit, chosen_p = cands[-1]
            if chosen_p is None or eff_c_unit < chosen_p_unit:
                continue
            if max_delta is not None and (eff_c_unit - chosen_p_unit) > max_delta:
                continue
            reader_bindings[lname] = (
                _make_binding(
                    chosen_p, target_c, chosen_p_unit, eff_c_unit, mod, lname
                ),
                buf_ptr,
            )
    elif producer_units:
        ordered_p = sorted((pu, pn) for pn, pu in producer_units.items())
        for lname in sorted({*kv_caches.keys(), *shared_consumer_to_target.keys()}):
            target_c = shared_consumer_to_target.get(lname, lname)
            if (
                lname in reader_bindings
                or _is_indexer_name(target_c)
                or target_c not in kv_caches
            ):
                continue
            eff_c_unit = min(
                extract_decoder_unit_key(lname, 0)[0],
                extract_decoder_unit_key(target_c, 0)[0],
            )
            prec = [(pu, pn) for pu, pn in ordered_p if pu <= eff_c_unit]
            if not prec:
                continue
            p_unit, p_name = prec[-1]
            if max_delta is not None and (eff_c_unit - p_unit) > max_delta:
                continue
            reader_bindings[lname] = (
                _make_binding(p_name, target_c, p_unit, eff_c_unit, None, lname),
                None,
            )

    by_consumer: dict[str, SparseConsumerBinding] = {}
    for target_c in sorted(
        {
            shared_consumer_to_target.get(lname, lname)
            for lname in reader_bindings
            if shared_consumer_to_target.get(lname, lname) in kv_caches
        }
    ):
        aliases = consumers_by_target.get(target_c, ())
        if not aliases:
            if target_c in reader_bindings:
                by_consumer[target_c] = reader_bindings[target_c][0]
            continue
        group_readers = (target_c, *aliases)
        if any(r not in reader_bindings for r in group_readers):
            continue
        if attn_layers and any(
            r not in attn_layers
            or not is_layer_sparse_partial_certified(r, attn_layers[r])[0]
            for r in group_readers
        ):
            continue
        p_b, p_ptr = reader_bindings[target_c]
        if all(
            (ab := reader_bindings[ar][0]).producer_layer == p_b.producer_layer
            and ab.semantics == p_b.semantics
            and ab.sparse_block_size == p_b.sparse_block_size
            and ab.num_kv_heads == p_b.num_kv_heads
            and (
                not attn_layers
                or (p_ptr is not None and reader_bindings[ar][1] == p_ptr)
            )
            for ar in aliases
        ):
            by_consumer[target_c] = p_b

    grouped: dict[str, list[SparseConsumerBinding]] = {}
    for b in by_consumer.values():
        grouped.setdefault(b.producer_layer, []).append(b)
    by_producer = {
        p: tuple(sorted(bs, key=lambda x: (x.consumer_unit_idx, x.consumer_layer)))
        for p, bs in grouped.items()
    }
    return SparseTopology(by_producer=by_producer, by_consumer=by_consumer)
