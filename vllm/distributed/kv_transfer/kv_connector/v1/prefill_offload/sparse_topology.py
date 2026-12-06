# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-agnostic sparse indexer -> consumer attention topology analyzer (`PR-2`).

Unifies all 5 P0 sparse prefill architectures:
1. `DeepSeek-V3.2`: `TOKEN_ROW`, same-layer indexer (`lookahead_delta = 0`,
`SPARSE_LATE`),
   with `first_k_dense_replace` dense layers classified as `FULL_EARLY`.
2. `GLM-5.2` / `GLM-5.3-Flash`: `TOKEN_ROW`, shared indexer (`index_topk_freq = 4`):
   leader layer uses `SPARSE_LATE` (`delta = 0`), while `skip_topk` followers
   use `SPARSE_EARLY` (`delta = 1 .. freq-1`) bound to the leader's indexer
   (falling back to `FULL_EARLY` if PP splits a follower onto a stage without
   its leader).
3. `Kimi-K3.1`: `3 KDA + 1 DSA` hybrid — KDA linear (`MambaSpec`) layers stay in HBM
   and DSA layers use `SPARSE_LATE` (`TOKEN_ROW`, `delta = 0`).
4. `DeepSeek-V4`: SWA caches use `FULL_EARLY` window tail; C4 `MAIN` caches
   (`tokens_per_state = 4`) use `SPARSE_LATE` (`COMPRESSED_STATE_ROW`, `delta = 0`).
5. `MiniMax-M3 / MiniMax-M4`: multi-KV-head `BLOCK_KV_HEAD` with `init_blocks` +
   `local_blocks`; `delta = 0` (`SPARSE_LATE`) on M3 and `delta = 2` (`SPARSE_EARLY`
   with 3-buffer `TopKMultiBufferPool`, first `delta` layers `FULL_EARLY`) on M4.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from .base_gate import extract_decoder_unit_key
from .ddr_pool import LayerLayoutSpec, OffloadGroupRole, OffloadGroupSpec

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from .config import PrefillOffloadConfig


def extract_decoder_layer_index(layer_name: str, fallback: int = -1) -> int:
    _, idx = extract_decoder_unit_key(layer_name, fallback)
    return idx


class SparseGranularity(StrEnum):
    """Selection unit of a model's sparse indexer Top-K indices."""

    TOKEN_ROW = "token_row"
    COMPRESSED_STATE_ROW = "compressed_state_row"
    BLOCK_KV_HEAD = "block_kv_head"


class SparseBusKind(StrEnum):
    """H2D scheduling bus for a transferable `MAIN` attention layer."""

    FULL_EARLY = "full_early"
    SPARSE_LATE = "sparse_late"
    SPARSE_EARLY = "sparse_early"


@dataclass(frozen=True, slots=True)
class LayerSparseBinding:
    """Resolved sparse H2D routing binding for one `MAIN` attention layer."""

    consumer_layer: str
    decoder_layer_idx: int
    bus_kind: SparseBusKind
    granularity: SparseGranularity
    producer_indexer_layer: str | None
    lookahead_delta: int
    sparse_block_size: int
    init_blocks: int
    local_blocks: int
    indexer_tokens_per_state: int


@dataclass(frozen=True, slots=True)
class SparseTopology:
    """Worker-local sparse producer -> consumer graph."""

    bindings_by_consumer: dict[str, LayerSparseBinding] = field(default_factory=dict)
    consumers_by_producer: dict[str, tuple[LayerSparseBinding, ...]] = field(
        default_factory=dict
    )
    max_lookahead_delta: int = 0

    def get_binding(self, consumer_layer: str) -> LayerSparseBinding | None:
        return self.bindings_by_consumer.get(consumer_layer)

    def get_consumers_for_indexer(
        self, indexer_layer: str
    ) -> tuple[LayerSparseBinding, ...]:
        return self.consumers_by_producer.get(indexer_layer, ())

    @property
    def has_sparse_layers(self) -> bool:
        return any(
            b.bus_kind != SparseBusKind.FULL_EARLY
            for b in self.bindings_by_consumer.values()
        )


def _resolve_hf_text_config(vllm_config: VllmConfig) -> Any:
    model_cfg = getattr(vllm_config, "model_config", None)
    if model_cfg is None:
        return None
    hf_text = getattr(model_cfg, "hf_text_config", None)
    if hf_text is not None:
        return hf_text
    hf_cfg = getattr(model_cfg, "hf_config", None)
    if hf_cfg is not None:
        return getattr(hf_cfg, "text_config", hf_cfg)
    return None


def _compute_skip_topk_set(hf_cfg: Any) -> set[int]:
    if hf_cfg is None:
        return set()
    # MiniMax-M3/M4 ATOM cross-layer index sharing (`use_index_cache=True`,
    # `index_topk_freq > 1`, `index_skip_topk_offset` defaults to `0`) must precede
    # `compute_skip_topk_layers` (which defaults `index_skip_topk_offset=2` for GLM).
    if getattr(hf_cfg, "use_index_cache", False):
        freq = int(getattr(hf_cfg, "index_topk_freq", 1) or 1)
        if freq > 1:
            offset = int(getattr(hf_cfg, "index_skip_topk_offset", 0) or 0)
            layer_types = getattr(hf_cfg, "layer_types", None)
            num_layers = int(getattr(hf_cfg, "num_hidden_layers", 0) or 0)
            if isinstance(layer_types, Sequence) and not isinstance(
                layer_types, (str, bytes)
            ):
                sparse_ids = [
                    i for i, t in enumerate(layer_types) if "sparse" in str(t)
                ]
            else:
                sparse_ids = list(range(num_layers))
            return {
                lid
                for ordinal, lid in enumerate(sparse_ids)
                if max(ordinal - offset, 0) % freq != 0
            }
    try:
        from vllm.model_executor.models.utils import compute_skip_topk_layers

        if hasattr(hf_cfg, "index_topk") and getattr(hf_cfg, "num_hidden_layers", None):
            return set(compute_skip_topk_layers(hf_cfg))
    except Exception:
        pass
    return set()


def _infer_lookahead_delta(hf_cfg: Any, config: PrefillOffloadConfig) -> int:
    if config.sparse_lookahead_delta is not None:
        return config.sparse_lookahead_delta
    if hf_cfg is None:
        return 0
    for attr in (
        "index_lookahead_layers",
        "sparse_lookahead_delta",
        "indexer_lookahead_delta",
        "lookahead_layers",
    ):
        val = getattr(hf_cfg, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return val
    return 0


def _infer_minimax_block_params(
    hf_cfg: Any, config: PrefillOffloadConfig, default_block_size: int
) -> tuple[int, int, int, bool]:
    """Return `(sparse_block_size, init_blocks, local_blocks, is_block_kv_head_cfg)`."""
    step5_sc = getattr(hf_cfg, "sparse_config", None) if hf_cfg is not None else None
    step5_rbs = None
    if step5_sc is not None:
        step5_rbs = (
            step5_sc.get("region_block_size")
            if isinstance(step5_sc, dict)
            else getattr(step5_sc, "region_block_size", None)
        )
    is_block_cfg = hf_cfg is not None and (
        getattr(hf_cfg, "index_topk_blocks", None) is not None
        or getattr(hf_cfg, "index_block_size", None) is not None
        or (isinstance(step5_rbs, int) and step5_rbs > 0)
    )
    raw_bs = config.sparse_block_size
    if raw_bs is None and hf_cfg is not None:
        raw_bs = getattr(hf_cfg, "index_block_size", None)
        if raw_bs is None and isinstance(step5_rbs, int) and step5_rbs > 0:
            raw_bs = step5_rbs
    sparse_bs = (
        int(raw_bs) if isinstance(raw_bs, int) and raw_bs > 0 else default_block_size
    )

    raw_init = config.sparse_init_blocks
    if raw_init is None and hf_cfg is not None:
        raw_init = getattr(
            hf_cfg, "index_init_blocks", getattr(hf_cfg, "init_blocks", 0)
        )
    init_blks = int(raw_init) if isinstance(raw_init, int) and raw_init >= 0 else 0

    raw_local = config.sparse_local_blocks
    if raw_local is None and hf_cfg is not None:
        raw_local = getattr(
            hf_cfg, "index_local_blocks", getattr(hf_cfg, "local_blocks", 0)
        )
    local_blks = int(raw_local) if isinstance(raw_local, int) and raw_local >= 0 else 0

    forced_block_mode = (
        config.sparse_init_blocks is not None
        or config.sparse_local_blocks is not None
        or config.sparse_block_size is not None
    )
    return sparse_bs, init_blks, local_blks, (is_block_cfg or forced_block_mode)


def _has_sparse_layer_tag(tag: str) -> bool:
    return any(k in tag for k in ("sparse", "dsa", "indexed"))


def _is_explicitly_dense_consumer(hf_cfg: Any, dec_idx: int) -> bool:
    """Return True when `hf_cfg` explicitly marks `dec_idx` as non-sparse attention."""
    if hf_cfg is None or dec_idx < 0:
        return False
    fk = getattr(hf_cfg, "first_k_dense_replace", None)
    if isinstance(fk, int) and not isinstance(fk, bool) and dec_idx < fk:
        return True
    layer_types = getattr(hf_cfg, "layer_types", None)
    if (
        isinstance(layer_types, Sequence)
        and not isinstance(layer_types, (str, bytes))
        and dec_idx < len(layer_types)
    ):
        lt = str(layer_types[dec_idx]).lower()
        if "sliding" in lt or "linear" in lt or "mamba" in lt:
            return True
        if not _has_sparse_layer_tag(lt) and any(
            _has_sparse_layer_tag(str(t).lower()) for t in layer_types
        ):
            return True
    return False


def build_sparse_topology(
    vllm_config: VllmConfig,
    offload_groups: Sequence[OffloadGroupSpec],
    registered_layers: Iterable[str],
    config: PrefillOffloadConfig,
    *,
    shared_kv_target_layers: Iterable[str] = (),
) -> SparseTopology:
    """Construct worker-local `SparseTopology` from registered layers and model
    config.
    """
    reg_set = set(registered_layers)
    kv_share_targets = set(shared_kv_target_layers)
    if not config.enable_sparse_load or not reg_set:
        return SparseTopology(
            bindings_by_consumer={},
            consumers_by_producer={},
            max_lookahead_delta=0,
        )

    hf_cfg = _resolve_hf_text_config(vllm_config)
    skip_topk_layers = _compute_skip_topk_set(hf_cfg)
    lookahead_delta = _infer_lookahead_delta(hf_cfg, config)

    main_by_dec_idx: dict[int, list[LayerLayoutSpec]] = {}
    indexer_by_dec_idx: dict[int, LayerLayoutSpec] = {}

    for group in offload_groups:
        for lname, spec in group.layers.items():
            if lname not in reg_set:
                continue
            dec_idx = extract_decoder_layer_index(lname)
            if spec.role == OffloadGroupRole.INDEXER and not spec.is_circular:
                if dec_idx >= 0 and not lname.endswith(".tail_cache"):
                    existing_idx = indexer_by_dec_idx.get(dec_idx)
                    if existing_idx is None or lname.endswith(
                        (
                            "k_cache",
                            "index_cache",
                            "indexer_cache",
                            "sparse_summary_cache",
                        )
                    ):
                        indexer_by_dec_idx[dec_idx] = spec
            elif spec.role == OffloadGroupRole.MAIN:
                main_by_dec_idx.setdefault(dec_idx, []).append(spec)

    ordered_main_dec_indices = sorted(k for k in main_by_dec_idx if k >= 0)
    bindings_by_consumer: dict[str, LayerSparseBinding] = {}
    producers_map: dict[str, list[LayerSparseBinding]] = {}
    max_delta = 0

    # Track most recent local indexer leader on this rank for GLM-5.2 shared groups.
    active_shared_leader_dec_idx: int | None = None
    active_shared_leader_spec: LayerLayoutSpec | None = None

    # Map sequential decoder positions across `MAIN` layers for cross-layer
    # lookahead (e.g. MiniMax-M4 `delta = 2`), supporting both models where all
    # decoder layers instantiate an indexer and models that omit unused tail
    # indexers on the final `delta` layers or prepend dense prefix layers.
    main_pos_by_dec = {d_idx: pos for pos, d_idx in enumerate(ordered_main_dec_indices)}

    for dec_idx in sorted(main_by_dec_idx.keys()):
        for main_spec in main_by_dec_idx[dec_idx]:
            sparse_bs, init_blks, local_blks, is_block_cfg = (
                _infer_minimax_block_params(hf_cfg, config, main_spec.block_size)
            )
            local_idx_spec = indexer_by_dec_idx.get(dec_idx)

            producer_spec: LayerLayoutSpec | None = None
            bus_kind = SparseBusKind.FULL_EARLY
            eff_delta = 0

            if main_spec.layer_name in kv_share_targets:
                # A KV-sharing target `T` (reused by downstream consumer `C -> T`
                # with independent queries) MUST load 100% dense KV on early bus
                # so `C` never reads uninitialized sparse holes in `T`'s room!
                if local_idx_spec is not None and lookahead_delta == 0:
                    active_shared_leader_dec_idx = dec_idx
                    active_shared_leader_spec = local_idx_spec
            elif _is_explicitly_dense_consumer(hf_cfg, dec_idx):
                # Explicitly dense attention layer (`first_k_dense_replace` or
                # non-sparse `layer_types[dec_idx]`) MUST load 100% dense KV on
                # `FULL_EARLY`, even if it hosts a lookahead producer indexer!
                active_shared_leader_dec_idx = None
                active_shared_leader_spec = None
            elif lookahead_delta > 0 and dec_idx in main_pos_by_dec:
                # Cross-layer lookahead (e.g. MiniMax-M4 `delta = 2`):
                # consumer at `pos` consumes Top-K produced at `pos - lookahead_delta`.
                pos = main_pos_by_dec[dec_idx]
                if pos >= lookahead_delta:
                    prod_dec = ordered_main_dec_indices[pos - lookahead_delta]
                    producer_spec = indexer_by_dec_idx.get(prod_dec)
                    if producer_spec is not None:
                        bus_kind = SparseBusKind.SPARSE_EARLY
                        eff_delta = max(1, dec_idx - prod_dec)
                # Note: `pos < lookahead_delta` (or dense producer) has no local
                # producer on this rank -> FULL_EARLY.
            elif local_idx_spec is not None and not (
                bool(getattr(hf_cfg, "use_index_cache", False))
                and dec_idx in skip_topk_layers
            ):
                # Same-layer indexer (`delta = 0` late bus, and potential GLM-5.2 /
                # ATOM leader).
                producer_spec = local_idx_spec
                bus_kind = SparseBusKind.SPARSE_LATE
                eff_delta = 0
                active_shared_leader_dec_idx = dec_idx
                active_shared_leader_spec = local_idx_spec
            elif (
                dec_idx >= 0
                and (
                    dec_idx in skip_topk_layers
                    or (
                        active_shared_leader_spec is not None
                        and indexer_by_dec_idx
                        and getattr(hf_cfg, "index_topk_freq", 1) > 1
                    )
                )
                and active_shared_leader_spec is not None
                and active_shared_leader_dec_idx is not None
            ):
                # Shared-indexer follower layer (e.g. GLM-5.2 `delta = 1..3` early bus).
                producer_spec = active_shared_leader_spec
                bus_kind = SparseBusKind.SPARSE_EARLY
                eff_delta = max(1, dec_idx - active_shared_leader_dec_idx)
            else:
                # Dense layer (e.g. `first_k_dense_replace` or PP boundary orphan) ->
                # FULL_EARLY.
                active_shared_leader_dec_idx = None
                active_shared_leader_spec = None

            # Determine granularity for this `MAIN` layer using either its assigned
            # producer indexer or its same-layer indexer.
            idx_ref = producer_spec or local_idx_spec
            is_step5_summary = idx_ref is not None and idx_ref.layer_name.endswith(
                "sparse_summary_cache"
            )
            if idx_ref is not None and (
                main_spec.num_heads > 1
                or is_block_cfg
                or idx_ref.layer_name.endswith("index_cache")
                or is_step5_summary
            ):
                granularity = SparseGranularity.BLOCK_KV_HEAD
            elif main_spec.tokens_per_state > 1:
                granularity = SparseGranularity.COMPRESSED_STATE_ROW
            else:
                granularity = SparseGranularity.TOKEN_ROW

            idx_tps = (
                producer_spec.tokens_per_state
                if producer_spec is not None
                else main_spec.tokens_per_state
            )
            if (
                is_step5_summary
                and config.sparse_block_size is None
                and not is_block_cfg
            ):
                eff_sparse_bs = idx_ref.tokens_per_state  # type: ignore[union-attr]
            else:
                eff_sparse_bs = (
                    sparse_bs
                    if granularity == SparseGranularity.BLOCK_KV_HEAD
                    else main_spec.tokens_per_state
                )
            binding = LayerSparseBinding(
                consumer_layer=main_spec.layer_name,
                decoder_layer_idx=dec_idx,
                bus_kind=bus_kind,
                granularity=granularity,
                producer_indexer_layer=(
                    producer_spec.layer_name if producer_spec is not None else None
                ),
                lookahead_delta=eff_delta,
                sparse_block_size=eff_sparse_bs,
                init_blocks=init_blks
                if granularity == SparseGranularity.BLOCK_KV_HEAD
                else 0,
                local_blocks=local_blks
                if granularity == SparseGranularity.BLOCK_KV_HEAD
                else 0,
                indexer_tokens_per_state=idx_tps,
            )
            bindings_by_consumer[main_spec.layer_name] = binding
            if producer_spec is not None and bus_kind != SparseBusKind.FULL_EARLY:
                producers_map.setdefault(producer_spec.layer_name, []).append(binding)
                max_delta = max(max_delta, eff_delta)

    consumers_by_producer = {
        prod: tuple(
            sorted(b_list, key=lambda b: (b.lookahead_delta, b.decoder_layer_idx))
        )
        for prod, b_list in producers_map.items()
    }
    return SparseTopology(
        bindings_by_consumer=bindings_by_consumer,
        consumers_by_producer=consumers_by_producer,
        max_lookahead_delta=max_delta,
    )
