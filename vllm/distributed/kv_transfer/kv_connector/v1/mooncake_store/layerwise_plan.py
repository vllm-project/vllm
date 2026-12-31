# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve registered Store segments to actual forward dependencies."""

import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, Literal

from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
)
from vllm.forward_context import get_forward_context, is_forward_context_available

Route = Literal[
    "native", "shared", "sparse", "indexed", "checkpoint", "tail", "auxiliary"
]


def execution_mode(config: CompilationConfig) -> str:
    mode = config.cudagraph_mode
    if config.mode == CompilationMode.NONE:
        if mode == CUDAGraphMode.NONE:
            return "eager"
        if mode == CUDAGraphMode.PIECEWISE and is_breakable_cudagraph_enabled(config):
            return "breakable"
    return "native"


def check_outer_attention(architecture: str, tp_size: int) -> None:
    # Flint's outer decode kernel can bypass the registered Attention callback.
    from vllm.platforms import current_platform

    if (
        architecture == "FlintForCausalLM"
        and tp_size == 1
        and current_platform.is_device_capability_family(100)
    ):
        raise ValueError("Flint SM100 TP1 can bypass layerwise KV callbacks")


def check_step_mode(active: bool) -> None:
    if not is_forward_context_available():
        if active:
            raise RuntimeError("Active transfer without a graph-safe forward context")
    elif get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL:
        raise RuntimeError("Layerwise transfers cannot run in FULL CUDA Graphs")


@dataclass(frozen=True)
class Binding:
    name: str
    ordinal: int
    index_cache: str | None = None
    state: bool = False
    replay: bool = False
    route: Route = "native"
    auxiliary: tuple[str, ...] = ()


@dataclass(frozen=True)
class TransferPlan:
    points: tuple[str, ...]
    owners: dict[str, str]
    states: tuple[str, ...]
    replay: frozenset[str]
    routes: tuple[tuple[str, Route], ...] = ()

    @property
    def tail(self) -> str | None:
        if self.routes and self.routes[-1][1] == "tail":
            return self.routes[-1][0]
        return None

    @cached_property
    def read_order(self) -> tuple[str, ...]:
        # The fused recurrent-state copy consumes all checkpoints before layer 0.
        if not self.states:
            return self.points
        states = set(self.states)
        return self.states + tuple(p for p in self.points if p not in states)

    @classmethod
    def build(cls, names: set[str], bindings: Sequence[Binding]) -> "TransferPlan":
        ordered = sorted(bindings, key=lambda b: b.ordinal)
        if not ordered or len({b.ordinal for b in ordered}) != len(ordered):
            raise ValueError("Missing or ambiguous decoder execution order")
        # These pinned checkpoints share one pre-copy deadline and one final
        # producer fence. Group their ranges without changing any Store offsets.
        tail = [b for b in ordered if b.route == "tail"]
        if tail:
            if any(
                not b.state or b.replay or b.index_cache or b.auxiliary for b in tail
            ):
                raise ValueError("Only final checkpoint snapshots can use tail PUT")
            ordered = [b for b in ordered if b.route != "tail"]
            ordered.append(replace(tail[0], auxiliary=tuple(b.name for b in tail[1:])))
        owners: dict[str, str] = {}
        for b in ordered:
            for key in (b.name, b.index_cache, *b.auxiliary):
                if key is None:
                    continue
                if key in owners:
                    raise ValueError(f"Ambiguous KV owner for {key}")
                owners[key] = b.name
        if owners.keys() != names:
            raise ValueError(f"Unbound KV components: {names ^ owners.keys()}")
        return cls(
            tuple(b.name for b in ordered),
            owners,
            tuple(b.name for b in ordered if b.state),
            frozenset(b.name for b in ordered if b.replay),
            tuple((b.name, b.route) for b in ordered if b.route != "native"),
        )


def _sparse_route(layer: Any, index: Any) -> Route:
    # A subclass can bypass both the stock indexer and its transfer callback.
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    if _builtin(layer, "models.deepseek_v32.attention.DeepseekV32Attention"):
        if index is not None and not _builtin(
            index, "models.deepseek_v32.attention.DeepseekV32Indexer"
        ):
            raise ValueError("Unverified sparse indexer access order")
        return "sparse"
    if type(layer) is MLAAttention:
        if _builtin(index, "models.kimi_k3.nvidia.dsa.KimiK3DSAIndexer"):
            if (
                not index.use_pcp
                and _builtin(
                    index.k_cache, "models.kimi_k3.common.dsa_cache.KimiK3IndexerCache"
                )
                and index.k_cache.prefix
                == layer.layer_name.removesuffix(".attn") + ".dsa_indexer.k_cache"
            ):
                return "indexed"
            raise ValueError("Unverified Kimi DSA index ownership")
        from vllm.models.glm5next.common.attention import Indexer
        from vllm.models.glm5next.nvidia import sparse_indexer

        Kpool = sparse_indexer.SparseAttnIndexerKpool
        op = getattr(index, "indexer_op", None)
        if type(index) is Indexer and type(op) is Kpool:
            return "indexed"
    raise ValueError("Unverified sparse indexer access order")


def _builtin(obj: Any, path: str) -> bool:
    # Match the actual class object. Do not import optional kernels for other
    # models just to classify an already registered layer.
    module, _, symbol = path.rpartition(".")
    return type(obj) is getattr(sys.modules.get("vllm." + module), symbol, None)


_GDN = "model_executor.layers.mamba.gdn."
_SNAPSHOT_TYPES = (
    _GDN + "qwen_gdn_linear_attn.QwenGatedDeltaNetAttention",
    _GDN + "olmo_gdn_linear_attn.OlmoHybridGatedDeltaNetAttention",
    _GDN + "kimi_gdn_linear_attn.KimiGatedDeltaNetAttention",
    "model_executor.layers.mamba.mamba_mixer2.MambaMixer2",
    "models.kimi_k3.nvidia.kda.KimiK3DeltaAttention",
)
_KIMI_MLA = "models.kimi_k3.nvidia.mla.MultiHeadLatentAttention"
_MINIMAX = "models.minimax_m3.nvidia.model.MiniMaxM3SparseAttention"


def _checkpoint_route(name: str, layer: Any) -> Route:
    if getattr(layer, "prefix", None) == name:
        if _builtin(layer, "models.glm5next.common.kda.Glm5NextLinearAttention"):
            return "checkpoint"
        if any(_builtin(layer, path) for path in _SNAPSHOT_TYPES):
            return "tail"
    raise ValueError(f"Checkpoint requires a verified state: {name}")


def from_context(
    names: set[str],
    context: Mapping[str, Any],
    ordinal: Callable[[str], int],
    host_callbacks: bool,
    *,
    state_names: frozenset[str] = frozenset(),
) -> TransferPlan:
    from torch import nn

    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.v1.attention.backend import AttentionType

    def registered(cache: Any) -> str:
        prefix = getattr(cache, "prefix", None)
        if not prefix or context.get(prefix) is not cache:
            raise ValueError(f"Unregistered index cache: {prefix}")
        return prefix

    sources = {k for k, v in context.items() if getattr(v, "is_kv_source", False)}
    if (sources | state_names) - names:
        raise ValueError("Missing shared source or hybrid state")
    source_ids = {ordinal(key) for key in sources}
    last = max(source_ids, default=None)
    bindings: list[Binding] = []
    for name in names:
        layer = context.get(name)
        if layer is None:
            raise ValueError(f"Missing Store component: {name}")
        cls = type(layer)
        if name in state_names:
            route = _checkpoint_route(name, layer)
            bindings.append(Binding(name, ordinal(name), state=True, route=route))
            continue
        route = "native"
        auxiliary: tuple[str, ...] = ()
        index = getattr(layer, "indexer", None)
        if name in sources:
            from vllm.models.deepseek_v41.attention import DeepseekV4Attention as Source

            if (
                not isinstance(layer, Source)
                or getattr(layer, "prefix", None) != name
                or cls.forward is not Source.forward
                or cls.forward_kv is not Source.forward_kv
                or cls._prepare_and_attn is not Source._prepare_and_attn
                or cls._sparse_indexer_and_attn is not Source._sparse_indexer_and_attn
                or not isinstance(getattr(layer, "compressor", None), nn.Module)
                or set(getattr(layer, "kv_source_layers", ())) != source_ids
                or (index is not None and not getattr(index, "owns_k", False))
            ):
                raise ValueError(f"Shared KV source or dependency mismatch: {name}")
            route = "shared"
        elif isinstance(layer, (Attention, MLAAttention)):
            if getattr(layer, "layer_name", name) != name:
                raise ValueError(f"Attention registered under a different name: {name}")
            if getattr(layer, "kv_sharing_target_layer_name", None) is not None:
                raise ValueError("A read-only alias cannot own a separate Store region")
            mla = isinstance(layer, MLAAttention)
            base = MLAAttention if mla else Attention
            if mla and getattr(layer, "use_direct_call", False):
                raise ValueError("Direct MLA has no transfer callback")
            if mla and (getattr(layer, "use_sparse", False) or index is not None):
                route = _sparse_route(layer, index)
            elif index is not None or cls.forward is not base.forward:
                raise ValueError("Unverified custom attention forward")
            impl = getattr(layer, "impl", None)
            key = name + ".sparse_summary_cache"
            if key in context or hasattr(impl, "summary_cache"):
                from vllm.models.step5.common.csa_tail_ring import Step5CSATailRing
                from vllm.models.step5.common.sparse_summary_cache import (
                    Step5SparseSummaryCacheLayer,
                )

                child = context.get(key)
                ring = context.get(name + ".csa_tail_ring")
                if (
                    cls is not Attention
                    or index is not None
                    or not _builtin(
                        impl,
                        "models.step5.nvidia.sparse_attention.Step5DSAAttentionImpl",
                    )
                    or type(child) is not Step5SparseSummaryCacheLayer
                    or child.layer_name != key
                    or child._target_impl is not impl
                    or type(ring) is not Step5CSATailRing
                    or ring.layer_name != name + ".csa_tail_ring"
                    or ring.main_layer_name != name
                    or ring is not impl.csa_ring
                ):
                    raise ValueError(f"Unbound summary cache: {key}")
                auxiliary, route = (key,), "auxiliary"
        elif _builtin(layer, _MINIMAX):
            from vllm.models.minimax_m3.common.indexer import (
                MiniMaxM3Indexer,
                MiniMaxM3IndexerCache,
            )

            if (
                getattr(layer, "layer_name", None) != name
                or type(index) is not MiniMaxM3Indexer
                or type(index.index_cache) is not MiniMaxM3IndexerCache
                or registered(index.index_cache) != name + ".index_cache"
            ):
                raise ValueError(f"Unbound MiniMax index: {name}")
            auxiliary, index, route = (index.index_cache.prefix,), None, "auxiliary"
        elif _builtin(layer, _KIMI_MLA):
            if getattr(layer, "layer_name", None) != name or index is not None:
                raise ValueError(f"Unverified custom MLA: {name}")
            route = "auxiliary"
        else:
            continue  # Auxiliary caches are bound only through their producer.
        if getattr(layer, "hisparse_cache", None) is not None:
            raise ValueError("HiSparse requires separate transfer hooks")
        prefix = (
            registered(getattr(index, "k_cache", None)) if index is not None else None
        )
        if prefix is not None and not _builtin(
            index, "models.kimi_k3.nvidia.dsa.KimiK3DSAIndexer"
        ):
            # Registered pointers alone cannot detect two swapped owners.
            op = getattr(index, "indexer_op", None)
            if getattr(op, "k_cache", None) is not index.k_cache:
                raise ValueError(f"Unverified sparse indexer cache: {name}")
            parent = name if route == "shared" else name.removesuffix(".attn")
            if prefix != parent + ".indexer.k_cache":
                raise ValueError(f"Index cache belongs to another source: {name}")
        position = ordinal(name)
        replay = route == "shared" and position == last
        bindings.append(
            Binding(
                name, position, prefix, replay=replay, route=route, auxiliary=auxiliary
            )
        )

    plan = TransferPlan.build(names, bindings)
    if plan.routes and not host_callbacks:
        raise ValueError("Non-native transfers require eager or breakable execution")

    def check_owner(name: str, owner: str | None) -> None:
        if (
            owner is None
            or owner not in plan.points
            or owner in plan.states
            or ordinal(owner) >= ordinal(name)
        ):
            raise ValueError(f"No preceding KV owner for {name}")

    for key, layer in context.items():
        if key not in names and (
            _builtin(layer, _KIMI_MLA) or _builtin(layer, _MINIMAX)
        ):
            raise ValueError(f"Missing custom KV source: {key}")
        if isinstance(layer, MambaBase) and key not in state_names:
            raise ValueError("Hybrid state missing from Store projection")
        if isinstance(layer, (Attention, MLAAttention)) and key not in names:
            if type(layer) is Attention and getattr(layer, "attn_type", None) in (
                AttentionType.ENCODER,
                AttentionType.ENCODER_ONLY,
            ):
                continue  # Attention.get_kv_cache_config returns None.
            if getattr(layer, "writes_shared_kv_cache", False):
                raise ValueError("Unverified shared KV writer")
            check_owner(key, getattr(layer, "kv_sharing_target_layer_name", None))
        if key in sources or not hasattr(layer, "is_kv_source"):
            continue
        owner = getattr(layer, "compressed_cache_prefix", None)
        if owner is not None:
            check_owner(key, owner)
        index = getattr(layer, "indexer", None)
        if index is not None:
            target = plan.owners.get(registered(getattr(index, "k_cache", None)))
            if not target or target != owner or getattr(index, "owns_k", False):
                raise ValueError("Borrowed indexer has no registered owner")
    return plan


@dataclass(frozen=True)
class Capability(KVConnectorHandshakeMetadata):
    signature: tuple[tuple[str, str], ...]
    order: tuple[str, ...] = ()
    routes: tuple[tuple[str, str], ...] = ()
    deferred: tuple[str, ...] = ()
    execution: str = "native"
    get: bool = False
    put: bool = False


def agree(
    reports: Mapping[tuple[int, int], KVConnectorHandshakeMetadata],
    workers: int,
) -> None:
    if workers < 1 or set(reports) != {(0, rank) for rank in range(workers)}:
        raise RuntimeError("Incomplete layerwise worker handshake")
    first = reports[(0, 0)]
    if not isinstance(first, Capability) or not first.signature:
        raise ValueError("Missing layerwise KV plan")
    if any(report != first for report in reports.values()):
        raise ValueError("Inconsistent layerwise TP plan")
