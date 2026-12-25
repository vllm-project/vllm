# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Python orchestration for the self-contained Rust KV cache engine."""

from __future__ import annotations

from array import array
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, overload

from vllm import envs
from vllm.distributed.kv_events import (
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_coordinator import (
    _validate_prefix_cache_retention_interval,
)
from vllm.v1.core.kv_cache_manager import BlockHashInfo, KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    KVCacheBlockCopy,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
    partial_hash_hits_enabled,
)
from vllm.v1.core.rust_kv_cache_proxy import (
    _BlockIdSequence,
    _BlockPoolFacade,
    _CoordinatorFacade,
    _LiveGroupBlockSequence,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    CircularBufferManager,
    CrossAttentionManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    RSWAManager,
    SingleTypeKVCacheManager,
    SinkFullAttentionManager,
    SlidingWindowManager,
    SparseSlidingWindowManager,
    get_kv_cache_kind,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    get_reusable_prefix_length,
    prefix_lookup_groups,
)
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm._rust_kv_cache import KVCacheManagerCore as _NativeKVCacheManagerCore
    from vllm._rust_kv_cache import ManagerConfig as _NativeManagerConfig
    from vllm._rust_kv_cache import NativeBlockView as _NativeBlockView

    _RUST_IMPORT_ERROR: ImportError | None = None
else:
    _RUST_IMPORT_ERROR = None
    try:
        from vllm._rust_kv_cache import (
            KVCacheManagerCore as _NativeKVCacheManagerCore,
        )
        from vllm._rust_kv_cache import ManagerConfig as _NativeManagerConfig
        from vllm._rust_kv_cache import NativeBlockView as _NativeBlockView
    except ImportError as exc:  # pragma: no cover - optional Rust extension build.
        _RUST_IMPORT_ERROR = exc
        _NativeKVCacheManagerCore = None
        _NativeManagerConfig = None
        _NativeBlockView = None

logger = init_logger(__name__)

_METRIC_ALLOCATED = 0
_METRIC_ACCESSED = 1
_METRIC_EVICTED = 2

_FINISHED_NORMAL_STATUSES = (
    RequestStatus.FINISHED_STOPPED,
    RequestStatus.FINISHED_LENGTH_CAPPED,
    RequestStatus.FINISHED_REPETITION,
)

_WATERMARK_STATUSES = (
    RequestStatus.WAITING,
    RequestStatus.PREEMPTED,
)

_SUPPORTED_MANAGER_CLASSES: tuple[type[SingleTypeKVCacheManager], ...] = (
    FullAttentionManager,
    SinkFullAttentionManager,
    RSWAManager,
    SlidingWindowManager,
    DFlashSlidingWindowManager,
    SparseSlidingWindowManager,
    CircularBufferManager,
    ChunkedLocalAttentionManager,
    CrossAttentionManager,
    MambaManager,
)


def _to_block_hash_info(
    block_id: int,
    primary: tuple[int, bytes] | None,
    secondaries: Sequence[tuple[int, bytes]],
    num_tokens: int,
) -> BlockHashInfo:
    return BlockHashInfo(
        block_id=block_id,
        block_hash=(
            make_block_hash_with_group_id(BlockHash(primary[1]), primary[0])
            if primary is not None
            else None
        ),
        secondary_hashes=tuple(
            make_block_hash_with_group_id(BlockHash(raw), gid)
            for gid, raw in secondaries
        ),
        num_tokens=num_tokens if num_tokens > 0 else None,
    )


def _select_groups(
    groups: tuple[Any, ...],
    group_ids: Sequence[int] | None,
    allow_none: bool,
) -> tuple[Any, ...] | None:
    if group_ids is None:
        selected = groups
    else:
        seen: set[int] = set()
        picked: list[Any] = []
        for gid in group_ids:
            g = groups[gid]
            if gid in seen:
                g = array("i", g) if isinstance(g, array) else list(g)
            else:
                seen.add(gid)
            picked.append(g)
        selected = tuple(picked)
    if allow_none:
        for group in selected:
            if len(group):
                return selected
        return None
    return selected


def _unpack_to_arrays(raw: bytes, lens: Sequence[int]) -> tuple[array[int], ...]:
    if len(lens) == 1:
        arr: array[int] = array("i")
        if raw:
            arr.frombytes(raw)
        return (arr,)
    mv = memoryview(raw)
    groups: list[array[int]] = []
    offset = 0
    for length in lens:
        end = offset + length * 4
        arr = array("i")
        if end > offset:
            arr.frombytes(mv[offset:end])
        groups.append(arr)
        offset = end
    return tuple(groups)


class KVCacheBlockIds(KVCacheBlocks):
    """KV cache allocation result backed directly by block ID sequences.

    Avoids materializing Python `KVCacheBlock` objects (and, on the packed
    admission path, Python `list[int]`). Every `get_block_ids()` call returns
    fresh independent containers matching `KVCacheBlocks` mutation semantics.
    """

    def __init__(
        self,
        block_ids: tuple[Sequence[int], ...],
        block_lookup: Sequence[KVCacheBlock] | None = None,
    ) -> None:
        self._num_groups = len(block_ids)
        self._groups: tuple[Sequence[int], ...] = tuple(
            array("i", group)
            if isinstance(group, array) and group.typecode == "i"
            else tuple(group)
            for group in block_ids
        )
        self._is_empty = all(len(group) == 0 for group in block_ids)
        self._blocks_view: tuple[Sequence[KVCacheBlock], ...] | None = None
        self._block_lookup = block_lookup

    @classmethod
    def _from_nonempty_lists(
        cls,
        groups: tuple[list[int], ...],
        block_lookup: Sequence[KVCacheBlock] | None = None,
    ) -> KVCacheBlockIds:
        inst = cls.__new__(cls)
        inst._num_groups = len(groups)
        inst._groups = groups
        inst._is_empty = False
        inst._blocks_view = None
        inst._block_lookup = block_lookup
        return inst

    def _native_core(self) -> _NativeKVCacheManagerCore | None:
        return getattr(self._block_lookup, "_core", None)

    @property
    def blocks(self) -> tuple[Sequence[KVCacheBlock], ...]:
        if self._blocks_view is None:
            lookup = getattr(self, "_block_lookup", None)
            self._blocks_view = tuple(
                _BlockIdSequence(group, lookup) for group in self._groups
            )
        return self._blocks_view

    @blocks.setter
    def blocks(self, value: tuple[Sequence[KVCacheBlock], ...]) -> None:
        self._blocks_view = value

    def __add__(self, other: KVCacheBlocks) -> KVCacheBlocks:
        if isinstance(other, KVCacheBlockIds):
            lookup = self._block_lookup
            if lookup is None:
                lookup = other._block_lookup
            elif other._block_lookup is not None and lookup is not other._block_lookup:
                return super().__add__(other)
            return KVCacheBlockIds(
                tuple(
                    first + second
                    for first, second in zip(
                        self.get_block_ids(), other.get_block_ids(), strict=True
                    )
                ),
                block_lookup=lookup,
            )
        return super().__add__(other)

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[False] = False,
        *,
        group_ids: Sequence[int] | None = None,
        packed: Literal[False] = False,
    ) -> tuple[list[int], ...]: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[True] = True,
        *,
        group_ids: Sequence[int] | None = None,
        packed: Literal[False] = False,
    ) -> tuple[list[int], ...] | None: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[False] = False,
        *,
        group_ids: Sequence[int] | None = None,
        packed: Literal[True],
    ) -> tuple[array[int], ...]: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[True] = True,
        *,
        group_ids: Sequence[int] | None = None,
        packed: Literal[True],
    ) -> tuple[array[int], ...] | None: ...

    def get_block_ids(
        self,
        allow_none: bool = False,
        *,
        group_ids: Sequence[int] | None = None,
        packed: bool = False,
    ) -> tuple[list[int], ...] | tuple[array[int], ...] | None:
        if allow_none and self._is_empty:
            return None
        selected = _select_groups(self._groups, group_ids, allow_none)
        if selected is None:
            return None
        if packed:
            return tuple(array("i", group) for group in selected)
        return tuple(list(group) for group in selected)

    def get_unhashed_block_ids(self) -> list[int]:
        assert self._num_groups == 1, "Only one group is supported"
        if self._is_empty:
            return []
        return super().get_unhashed_block_ids()

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        if self._is_empty:
            return [[] for _ in range(self._num_groups)]
        return super().get_unhashed_block_ids_all_groups()

    def get_num_hashed_blocks_per_group(self) -> tuple[int, ...]:
        if self._is_empty:
            return (0,) * self._num_groups
        return super().get_num_hashed_blocks_per_group()

    def new_empty(self) -> KVCacheBlocks:
        return KVCacheBlockIds(
            tuple(() for _ in range(self._num_groups)),
            block_lookup=self._block_lookup,
        )


class _NativeKVCacheBlocks(KVCacheBlockIds):
    """Lazy view over a Rust NativeBlockView avoiding eager list/array copies."""

    def __init__(
        self,
        view: _NativeBlockView,
        block_lookup: Sequence[KVCacheBlock] | None = None,
    ) -> None:
        self._view = view
        self._num_groups = view.num_groups()
        self._blocks_view: tuple[Sequence[KVCacheBlock], ...] | None = None
        self._block_lookup = block_lookup

    @property
    def blocks(self) -> tuple[Sequence[KVCacheBlock], ...]:
        if self._blocks_view is None:
            raw, lens = self._view.to_packed_bytes()
            groups = _unpack_to_arrays(raw, lens)
            self._blocks_view = tuple(
                _BlockIdSequence(group, self._block_lookup) for group in groups
            )
        return self._blocks_view

    @blocks.setter
    def blocks(self, value: tuple[Sequence[KVCacheBlock], ...]) -> None:
        self._blocks_view = value

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[False] = False,
        *,
        group_ids: Sequence[int] | None = None,
        packed: Literal[False] = False,
    ) -> tuple[list[int], ...]: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[True] = True,
        *,
        group_ids: Sequence[int] | None = None,
        packed: Literal[False] = False,
    ) -> tuple[list[int], ...] | None: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[False] = False,
        *,
        group_ids: Sequence[int] | None = None,
        packed: Literal[True],
    ) -> tuple[array[int], ...]: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[True] = True,
        *,
        group_ids: Sequence[int] | None = None,
        packed: Literal[True],
    ) -> tuple[array[int], ...] | None: ...

    def get_block_ids(
        self,
        allow_none: bool = False,
        *,
        group_ids: Sequence[int] | None = None,
        packed: bool = False,
    ) -> tuple[list[int], ...] | tuple[array[int], ...] | None:
        if allow_none and self._view.is_empty():
            return None
        if packed:
            raw, lens = self._view.to_packed_bytes()
            groups: tuple[Any, ...] = _unpack_to_arrays(raw, lens)
        else:
            groups = tuple(self._view.to_lists())
        return _select_groups(groups, group_ids, allow_none)

    def get_unhashed_block_ids(self) -> list[int]:
        assert self._view.num_groups() == 1, "Only one group is supported"
        if (core := self._native_core()) is not None:
            return core.filter_unhashed_view(self._view, True)[0]
        return super().get_unhashed_block_ids()

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        if (core := self._native_core()) is not None:
            return core.filter_unhashed_view(self._view, False)
        return super().get_unhashed_block_ids_all_groups()

    def get_num_hashed_blocks_per_group(self) -> tuple[int, ...]:
        if (core := self._native_core()) is not None:
            return tuple(core.count_hashed_view(self._view))
        return super().get_num_hashed_blocks_per_group()

    def new_empty(self) -> KVCacheBlocks:
        return KVCacheBlockIds(
            tuple(() for _ in range(self._view.num_groups())),
            block_lookup=self._block_lookup,
        )


class _LiveRequestKVCacheBlocks(KVCacheBlockIds):
    """Live view over a request's block tables bound to its admission generation."""

    def __init__(
        self,
        core: _NativeKVCacheManagerCore,
        request_id: str,
        generation: int,
        num_groups: int,
        block_lookup: Sequence[KVCacheBlock],
    ) -> None:
        self._core = core
        self._request_id = request_id
        self._generation = generation
        self._num_groups = num_groups
        self._block_lookup = block_lookup
        self._blocks_view: tuple[Sequence[KVCacheBlock], ...] | None = tuple(
            _LiveGroupBlockSequence(core, request_id, generation, gid, block_lookup)
            for gid in range(num_groups)
        )

    @property
    def blocks(self) -> tuple[Sequence[KVCacheBlock], ...]:
        assert self._blocks_view is not None
        return self._blocks_view

    @blocks.setter
    def blocks(self, value: tuple[Sequence[KVCacheBlock], ...]) -> None:
        self._blocks_view = value

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[False] = False,
        *,
        group_ids: Sequence[int] | None = None,
        packed: Literal[False] = False,
    ) -> tuple[list[int], ...]: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[True] = True,
        *,
        group_ids: Sequence[int] | None = None,
        packed: Literal[False] = False,
    ) -> tuple[list[int], ...] | None: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[False] = False,
        *,
        group_ids: Sequence[int] | None = None,
        packed: Literal[True],
    ) -> tuple[array[int], ...]: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[True] = True,
        *,
        group_ids: Sequence[int] | None = None,
        packed: Literal[True],
    ) -> tuple[array[int], ...] | None: ...

    def get_block_ids(
        self,
        allow_none: bool = False,
        *,
        group_ids: Sequence[int] | None = None,
        packed: bool = False,
    ) -> tuple[list[int], ...] | tuple[array[int], ...] | None:
        if packed:
            raw, lens = self._core.export_request_blocks(
                self._request_id, self._generation
            )
            if allow_none and not raw:
                return None
            return _select_groups(_unpack_to_arrays(raw, lens), group_ids, allow_none)
        groups = tuple(self._core.get_block_ids(self._request_id, self._generation))
        return _select_groups(groups, group_ids, allow_none)

    def get_unhashed_block_ids(self) -> list[int]:
        assert self._num_groups == 1, "Only one group is supported"
        return self._core.request_unhashed_block_ids(
            self._request_id, True, self._generation
        )[0]

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        return self._core.request_unhashed_block_ids(
            self._request_id, False, self._generation
        )

    def get_num_hashed_blocks_per_group(self) -> tuple[int, ...]:
        return tuple(
            self._core.request_hashed_block_counts(self._request_id, self._generation)
        )

    def new_empty(self) -> KVCacheBlocks:
        return KVCacheBlockIds(
            tuple(() for _ in range(self._num_groups)),
            block_lookup=self._block_lookup,
        )


class KVCacheManagerProtocol(Protocol):
    """Top-level `KVCacheManager` contract shared by Python and Rust backends."""

    @property
    def usage(self) -> float: ...
    @property
    def hash_block_size(self) -> int: ...
    @property
    def enable_partial_hash_hits(self) -> bool: ...
    @property
    def group_block_sizes(self) -> tuple[int, ...]: ...
    def get_num_free_blocks(self) -> int: ...
    def get_request_remaining_blocks(
        self, request: Request, num_extra_tokens: int = 0
    ) -> int: ...
    def num_recyclable_hit_blocks(self, new_computed_blocks: KVCacheBlocks) -> int: ...
    def get_cached_block_id(
        self, block_hash: BlockHash, group_id: int
    ) -> int | None: ...
    def is_block_unmaterialized(self, block_id: int) -> bool: ...
    def has_cached_block(self, block_hash: BlockHash, group_id: int) -> bool: ...
    def get_block_hash_info(self, block_id: int) -> BlockHashInfo: ...
    def iter_free_block_hashes(self, max_blocks: int) -> Iterator[BlockHashInfo]: ...
    def make_prefix_cache_stats(self) -> PrefixCacheStats | None: ...
    def prefix_cache_lookup_enabled(self, request: Request) -> bool: ...
    def get_num_cached_tokens(self, request: Request) -> int: ...
    def get_num_cached_tokens_per_group(self, request: Request) -> tuple[int, ...]: ...
    def extend_cached_prefix(self, request: Request, num_tokens: int) -> int: ...
    def record_prefix_cache_stats(self, request: Request, num_hits: int) -> None: ...
    def get_computed_blocks(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int]: ...
    def get_computed_blocks_for_connector(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int, bool]: ...
    def truncate_computed_blocks(
        self, blocks: KVCacheBlocks, num_computed_tokens: int
    ) -> KVCacheBlocks: ...
    def defers_hit(self, new_computed_blocks: KVCacheBlocks) -> bool: ...
    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids: tuple[int, ...] = (),
        num_decode_step_tokens: int = 0,
    ) -> KVCacheBlocks | None: ...
    def cache_retained_blocks(self, request: Request) -> None: ...
    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None: ...
    def free(self, request: Request) -> None: ...
    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]: ...
    def free_blocks(self, blocks: Iterable[KVCacheBlock]) -> None: ...
    def touch_block_ids(self, block_ids: Iterable[int]) -> None: ...
    def free_block_ids(self, block_ids: Iterable[int]) -> None: ...
    def deprioritize_block_ids(self, block_ids: Iterable[int]) -> None: ...
    def get_blocks(self, request_id: str) -> KVCacheBlocks: ...
    def get_block_ids(self, request_id: str) -> tuple[list[int], ...]: ...
    def get_block_ids_for_computed_tokens(
        self, request_id: str, num_computed_tokens: int
    ) -> tuple[list[int], ...]: ...
    def get_block_ids_from_token(
        self, request_id: str, start_token: int
    ) -> tuple[list[int], ...]: ...
    def get_block_ids_from_first_of(
        self, request_id: str, block_ids: Sequence[Collection[int]]
    ) -> tuple[list[int], ...] | None: ...
    def estimate_cached_tokens(self, request: Request) -> int: ...
    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None: ...
    def evict_blocks(self, block_ids: set[int]) -> None: ...
    def evict_blocks_by_group(self, block_ids: Sequence[set[int]]) -> None: ...
    def evict_uncomputed_blocks(
        self, request_id: str, num_computed_tokens: int
    ) -> None: ...
    def reset_prefix_cache(self) -> bool: ...
    def take_events(self) -> list[KVCacheEvent]: ...
    def take_new_block_ids(self) -> list[int]: ...
    def record_blocks_for_zeroing(self, request_id: str, start_token: int) -> None: ...
    def take_kv_cache_block_copies(
        self,
    ) -> tuple[list[KVCacheBlockCopy], list[KVCacheBlock]]: ...
    def get_state_checkpoint_tokens(self, num_tokens: int) -> int: ...
    def take_mamba_prefill_checkpoints(
        self,
    ) -> tuple[dict[int, dict[str, tuple[int, int]]], list[KVCacheBlock]]: ...
    def take_boundary_state_offloads(self) -> dict[str, list[tuple[int, int, int]]]: ...
    def finalize_partial_tail_offloads(
        self, request: Request
    ) -> list[tuple[int, int, int]]: ...
    def new_step_starts(self) -> None: ...


class RustKVCacheManager:
    """Unified native KV cache manager for all standard vLLM model layouts."""

    @staticmethod
    def unsupported_reason(kv_cache_config: KVCacheConfig) -> str | None:
        """Return why `kv_cache_config` cannot use the Rust backend, or None."""
        if _RUST_IMPORT_ERROR is not None:
            return "vllm._rust_kv_cache extension is unavailable"
        reasons = sorted(
            {
                (
                    f"{g.manager_cls.__name__}(host-resident)"
                    if g.host_resident
                    else g.manager_cls.__name__
                )
                for g in kv_cache_config.kv_cache_groups
                if g.host_resident or g.manager_cls not in _SUPPORTED_MANAGER_CLASSES
            }
        )
        return ", ".join(reasons) if reasons else None

    @classmethod
    def is_supported(cls, kv_cache_config: KVCacheConfig) -> bool:
        """Whether this config is supported natively without Python fallback."""
        return cls.unsupported_reason(kv_cache_config) is None

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        scheduler_block_size: int,
        hash_block_size: int,
        max_in_flight_tokens: int | None = None,
        enable_caching: bool = True,
        num_hash_lookahead_tokens: int = 0,
        collect_stats: bool = False,
        enable_kv_cache_events: bool = False,
        dcp_world_size: int = 1,
        metrics_collector: KVCacheMetricsCollector | None = None,
        watermark: float = 0.0,
        enable_mamba_shared_prefix_checkpoint: bool = False,
    ) -> None:
        if _RUST_IMPORT_ERROR is not None:
            raise ImportError(
                "VLLM_USE_RUST_KV_CACHE_MANAGER requires the vllm._rust_kv_cache "
                "extension. Build it with `./tools/build_rust.sh`."
            ) from _RUST_IMPORT_ERROR
        if max_in_flight_tokens is None:
            max_in_flight_tokens = max_model_len

        groups = kv_cache_config.kv_cache_groups
        (
            group_configs,
            lookup_group_ids,
            effective_block_sizes,
            group_dcp_world_sizes,
            enable_partial_hash_hits,
            mamba_shared_prefix_checkpoint,
        ) = self._compile_native_layout(
            kv_cache_config=kv_cache_config,
            max_model_len=max_model_len,
            max_in_flight_tokens=max_in_flight_tokens,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            enable_caching=enable_caching,
            dcp_world_size=dcp_world_size,
            enable_mamba_shared_prefix_checkpoint=(
                enable_mamba_shared_prefix_checkpoint
            ),
        )

        self.kv_cache_config = kv_cache_config
        self.max_model_len = max_model_len
        self.block_size = scheduler_block_size
        self._hash_block_size = hash_block_size
        self._enable_partial_hash_hits = enable_partial_hash_hits
        self.group_block_sizes: tuple[int, ...] = tuple(effective_block_sizes)
        self._num_groups = len(groups)
        self.num_kv_cache_groups = self._num_groups
        self._group_clips_computed = tuple(
            all(isinstance(spec, AttentionSpec) for spec in g.kv_cache_specs.values())
            and not issubclass(g.manager_cls, CrossAttentionManager)
            for g in groups
        )
        self.enable_caching = enable_caching
        self.enable_kv_cache_events = enable_kv_cache_events
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self.collect_stats = collect_stats
        self.metrics_collector = metrics_collector
        self.prefix_cache_stats = PrefixCacheStats() if collect_stats else None
        self.mamba_shared_prefix_checkpoint = mamba_shared_prefix_checkpoint
        self.kv_cache_event_metadata = tuple(
            (
                get_kv_cache_kind(
                    group.manager_config, group.kv_cache_specs.values()
                ).value,
                getattr(group.manager_config.params, "sliding_window", None),
            )
            for group in groups
        )

        cache_hit_alignment_tokens = (
            effective_block_sizes[0]
            if self._num_groups == 1
            else (hash_block_size if enable_partial_hash_hits else scheduler_block_size)
        )
        self._has_prefix_cached_mamba = any(
            isinstance(g.manager_config.params, MambaManager.Params)
            and g.manager_config.params.enable_prefix_caching
            for g in groups
        )
        self.state_checkpoint_alignment = (
            cache_hit_alignment_tokens if self._has_prefix_cached_mamba else None
        )

        if watermark < 0:
            raise ValueError("watermark must be non-negative")
        self.watermark_blocks = int(watermark * kv_cache_config.num_blocks)
        self._has_post_hooks = metrics_collector is not None or enable_kv_cache_events

        self.empty_kv_cache_blocks = KVCacheBlockIds(
            tuple(() for _ in range(self._num_groups))
        )
        self._core = _NativeKVCacheManagerCore(
            kv_cache_config.num_blocks,
            max_model_len,
            scheduler_block_size,
            hash_block_size,
            num_hash_lookahead_tokens,
            enable_caching,
            enable_partial_hash_hits,
            kv_cache_config.needs_kv_cache_zeroing,
            metrics_collector is not None,
            enable_kv_cache_events,
            kv_cache_config.prefix_cache_retention_interval,
            group_configs,
            lookup_group_ids,
        )
        self.block_pool = _BlockPoolFacade(
            self,
            num_gpu_blocks=kv_cache_config.num_blocks,
            hash_block_size=hash_block_size,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            enable_caching=enable_caching,
            enable_kv_cache_events=enable_kv_cache_events,
            metrics_collector=metrics_collector,
        )
        self.empty_kv_cache_blocks._block_lookup = self.block_pool.blocks
        self.coordinator = _CoordinatorFacade(
            self,
            groups,
            effective_block_sizes,
            group_dcp_world_sizes,
            cache_hit_alignment_tokens,
            enable_partial_hash_hits,
            kv_cache_config.prefix_cache_retention_interval,
        )
        logger.info_once("Using Rust KV cache manager.")

    @classmethod
    def _compile_native_layout(
        cls,
        *,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        scheduler_block_size: int,
        hash_block_size: int,
        enable_caching: bool,
        dcp_world_size: int,
        enable_mamba_shared_prefix_checkpoint: bool,
    ) -> tuple[
        list[_NativeManagerConfig],
        list[int | None],
        list[int],
        list[int],
        bool,
        bool,
    ]:
        groups = kv_cache_config.kv_cache_groups
        if (reason := cls.unsupported_reason(kv_cache_config)) is not None:
            raise ValueError(f"Unsupported KV cache layout for Rust engine: {reason}.")
        assert scheduler_block_size % hash_block_size == 0 and all(
            scheduler_block_size % g.block_size == 0 for g in groups
        ), (
            "scheduler_block_size must be a multiple of hash_block_size and "
            "each group's block size."
        )
        _validate_prefix_cache_retention_interval(
            kv_cache_config.prefix_cache_retention_interval,
            scheduler_block_size,
            kv_cache_config,
        )
        if enable_caching and len(groups) > 1 and dcp_world_size > 1:
            for g in groups:
                assert issubclass(g.manager_cls, FullAttentionManager) or (
                    not g.dcp_sharded
                ), (
                    "DCP with hybrid KV cache layouts only supports "
                    "full-attention, Mamba, and replicated draft groups, got: "
                    f"{g.manager_cls.__name__}."
                )

        enable_partial_hash_hits = (
            enable_caching
            and len(groups) > 1
            and partial_hash_hits_enabled(
                groups,
                hash_block_size,
                dcp_world_size,
                [g.manager_cls for g in groups],
            )
        )
        mamba_shared_prefix_checkpoint = (
            enable_mamba_shared_prefix_checkpoint and enable_partial_hash_hits
        )

        manager_configs: list[_NativeManagerConfig] = []
        effective_block_sizes: list[int] = []
        group_dcp_world_sizes: list[int] = []

        for group in groups:
            group_dcp = dcp_world_size if group.dcp_sharded else 1
            eff_bs = group.block_size * group_dcp
            group_dcp_world_sizes.append(group_dcp)
            effective_block_sizes.append(eff_bs)

            mgr_cls = group.manager_cls
            params = group.manager_config.params
            cap = (
                mgr_cls.max_admission_blocks(
                    group.manager_config,
                    group.block_size,
                    max_in_flight_tokens=max_in_flight_tokens,
                    max_model_len=max_model_len,
                )
                or 0
            )

            if mgr_cls is MambaManager:
                assert isinstance(params, MambaManager.Params)
                assert params.enable_prefix_caching or not enable_caching, (
                    "Mamba prefix caching requires a group built with prefix caching"
                )
                cfg = _NativeManagerConfig.mamba(
                    eff_bs,
                    enable_prefix_caching=params.enable_prefix_caching,
                    num_speculative_blocks=params.num_speculative_blocks,
                    num_prefill_checkpoint_blocks=params.num_prefill_checkpoint_blocks,
                    prefill_checkpoint_alignment=params.prefill_checkpoint_alignment,
                    shared_prefix_checkpoint=mamba_shared_prefix_checkpoint,
                    max_admission_blocks=cap,
                )
            elif mgr_cls is CircularBufferManager:
                cfg = _NativeManagerConfig.circular_buffer(eff_bs)
            elif mgr_cls is CrossAttentionManager:
                cfg = _NativeManagerConfig.cross_attention(
                    eff_bs, max_admission_blocks=cap
                )
            elif mgr_cls is DFlashSlidingWindowManager:
                assert isinstance(params, DFlashSlidingWindowManager.Params)
                cfg = _NativeManagerConfig.dflash_sliding_window(
                    eff_bs,
                    params.sliding_window,
                    extra_retained_tokens=params.extra_retained_tokens,
                    tail_tokens=params.tail_tokens,
                    prefix_cacheable=group.prefix_cacheable,
                    same_step_hits=params.same_step_hits,
                    max_admission_blocks=cap,
                )
            elif mgr_cls is SparseSlidingWindowManager:
                assert isinstance(params, SparseSlidingWindowManager.Params)
                cfg = _NativeManagerConfig.sparse_sliding_window(
                    eff_bs,
                    params.sliding_window,
                    extra_retained_tokens=params.extra_retained_tokens,
                    tail_tokens=params.tail_tokens,
                    prefix_cacheable=group.prefix_cacheable,
                    same_step_hits=params.same_step_hits,
                    max_admission_blocks=cap,
                )
            elif mgr_cls is SlidingWindowManager:
                assert isinstance(params, SlidingWindowManager.Params)
                cfg = _NativeManagerConfig.sliding_window(
                    eff_bs,
                    params.sliding_window,
                    extra_retained_tokens=params.extra_retained_tokens,
                    prefix_cacheable=group.prefix_cacheable,
                    same_step_hits=params.same_step_hits,
                    max_admission_blocks=cap,
                )
            elif mgr_cls is ChunkedLocalAttentionManager:
                assert isinstance(params, ChunkedLocalAttentionManager.Params)
                cfg = _NativeManagerConfig.chunked_local(
                    eff_bs, params.attention_chunk_size, max_admission_blocks=cap
                )
            elif mgr_cls is RSWAManager:
                assert isinstance(params, RSWAManager.Params)
                cfg = _NativeManagerConfig.rswa(
                    eff_bs, params.rswa_window, max_admission_blocks=cap
                )
            elif mgr_cls is SinkFullAttentionManager:
                assert isinstance(params, SinkFullAttentionManager.Params)
                assert params.sink_len > 0 and params.sink_len % eff_bs == 0
                cfg = _NativeManagerConfig.full_attention(
                    eff_bs, max_admission_blocks=cap
                )
            elif mgr_cls is FullAttentionManager:
                cfg = _NativeManagerConfig.full_attention(
                    eff_bs, max_admission_blocks=cap
                )
            else:
                raise ValueError(
                    f"Unsupported KV cache manager class for Rust engine: "
                    f"{mgr_cls.__name__}."
                )
            manager_configs.append(cfg)

        if enable_caching and len(groups) == 1:
            assert hash_block_size == effective_block_sizes[0], (
                "Single-group prefix caching assumes hash_block_size == block_size"
            )

        lookup_group_ids: list[int | None] = [None] * len(groups)
        for part_id, lookup_group in enumerate(prefix_lookup_groups(groups)):
            if issubclass(lookup_group.manager_cls, CrossAttentionManager) or (
                isinstance(lookup_group.manager_config.params, MambaManager.Params)
                and not lookup_group.manager_config.params.enable_prefix_caching
            ):
                continue
            for gid in lookup_group.group_ids:
                lookup_group_ids[gid] = part_id

        return (
            manager_configs,
            lookup_group_ids,
            effective_block_sizes,
            group_dcp_world_sizes,
            enable_partial_hash_hits,
            mamba_shared_prefix_checkpoint,
        )

    # ------------------------------------------------------------------
    # Metrics / reuse-watcher synchronization (zero cost when off)
    # ------------------------------------------------------------------

    def _flush_metrics(self) -> None:
        collector = self.metrics_collector
        if collector is None:
            return
        blocks = self.block_pool.blocks
        for op_kind, block_id in self._core.take_metrics_ops():
            blk = blocks[block_id]
            if op_kind == _METRIC_ALLOCATED:
                collector.on_block_allocated(blk)
            elif op_kind == _METRIC_ACCESSED:
                collector.on_block_accessed(blk)
            elif op_kind == _METRIC_EVICTED:
                collector.on_block_evicted(blk)

    def _flush_events(self, request: Request | None = None) -> None:
        raw_events = self._core.take_raw_events()
        if not raw_events:
            return
        pool = self.block_pool
        queue = pool.kv_event_queue
        for ev in raw_events:
            if ev[0] == 0:
                _, group_id, block_size, num_cached, num_full, stored_indices = ev
                assert request is not None
                pool._append_full_stored_event(
                    request, group_id, block_size, num_cached, num_full, stored_indices
                )
            elif ev[0] == 1:
                _, group_id, num_tokens = ev
                assert request is not None
                pool._append_partial_stored_event(request, group_id, num_tokens)
            elif ev[0] == 2:
                _, group_id, raw_hash = ev
                queue.append(
                    BlockRemoved(
                        block_hashes=[maybe_convert_block_hash(BlockHash(raw_hash))],
                        medium=pool.medium,
                        group_idx=group_id,
                    )
                )
            elif ev[0] == 3:
                queue.append(AllBlocksCleared())
            else:
                raise RuntimeError(f"Unknown raw KV cache event tag: {ev[0]!r}")

    def _flush_post_hooks(self, request: Request | None = None) -> None:
        if not self._has_post_hooks:
            return
        if self.enable_kv_cache_events:
            self._flush_events(request)
        if self.metrics_collector is not None:
            self._flush_metrics()
        if self.block_pool._reuse_watchers:
            self.block_pool._notify_triggered_reuse()

    def _free_args(
        self, request: Request
    ) -> tuple[str, Sequence[BlockHash] | None, int, int, int, bool]:
        processed = max(0, request.num_computed_tokens - request.num_in_flight_tokens)
        pass_hashes = self.enable_caching and self._has_prefix_cached_mamba
        return (
            request.request_id,
            request.block_hashes if pass_hashes else None,
            processed,
            request.num_prompt_tokens,
            request.shared_prefix_boundary,
            request.status in _FINISHED_NORMAL_STATUSES,
        )

    # ------------------------------------------------------------------
    # Public KVCacheManager API
    # ------------------------------------------------------------------

    @property
    def reclaim_blocks(self) -> None:
        return None

    @reclaim_blocks.setter
    def reclaim_blocks(self, callback: Callable[[str, int, int], bool] | None) -> None:
        if callback is not None:
            raise NotImplementedError("RustKVCacheManager does not reclaim blocks")

    @property
    def usage(self) -> float:
        return self._core.usage

    def get_num_free_blocks(self) -> int:
        return self._core.num_free_blocks

    @property
    def hash_block_size(self) -> int:
        return self._hash_block_size

    @property
    def enable_partial_hash_hits(self) -> bool:
        return self._enable_partial_hash_hits

    def get_request_remaining_blocks(
        self, request: Request, num_extra_tokens: int = 0
    ) -> int:
        full_num_tokens = min(request.num_tokens, self.max_model_len)
        return self._core.get_num_blocks_to_allocate(
            request.request_id,
            min(full_num_tokens + num_extra_tokens, self.max_model_len),
            full_num_tokens,
            0,
            request.num_computed_tokens,
            request.num_computed_tokens,
            None,
            max(request.num_prompt_tokens, request.num_tokens - 1),
            request.num_prompt_tokens,
            True,
        )

    def num_recyclable_hit_blocks(self, new_computed_blocks: KVCacheBlocks) -> int:
        if new_computed_blocks is self.empty_kv_cache_blocks:
            return 0
        computed: _NativeBlockView | Sequence[Sequence[int]] = (
            new_computed_blocks._view
            if isinstance(new_computed_blocks, _NativeKVCacheBlocks)
            else new_computed_blocks.get_block_ids()
        )
        return self._core.num_recyclable_hit_blocks(computed)

    def get_cached_block_id(self, block_hash: BlockHash, group_id: int) -> int | None:
        return self._core.get_cached_block_id(block_hash, group_id)

    def is_block_unmaterialized(self, block_id: int) -> bool:
        return self._core.is_block_unmaterialized(block_id)

    def has_cached_block(self, block_hash: BlockHash, group_id: int) -> bool:
        return self.get_cached_block_id(block_hash, group_id) is not None

    def get_block_hash_info(self, block_id: int) -> BlockHashInfo:
        primary, secondaries, num_tokens = self._core.get_block_hash_info(block_id)
        return _to_block_hash_info(block_id, primary, secondaries, num_tokens)

    def iter_free_block_hashes(self, max_blocks: int) -> Iterator[BlockHashInfo]:
        if max_blocks <= 0:
            return
        cursor: int | None = None
        for _ in range(max_blocks):
            entry = self._core.next_free_block_hash_info(cursor)
            if entry is None:
                return
            bid, primary, secondaries, num_tokens = entry
            cursor = bid
            yield _to_block_hash_info(bid, primary, secondaries, num_tokens)

    def prefix_cache_lookup_enabled(self, request: Request) -> bool:
        return self.enable_caching and request.prefix_cache_hit_limit != 0

    def get_num_cached_tokens(self, request: Request) -> int:
        if not self.prefix_cache_lookup_enabled(request) or not request.block_hashes:
            return 0
        max_len = max(0, request.num_tokens - 1)
        return self._core.probe_prefix(request.block_hashes, max_len) if max_len else 0

    def get_num_cached_tokens_per_group(self, request: Request) -> tuple[int, ...]:
        if not self.prefix_cache_lookup_enabled(request) or not request.block_hashes:
            return (0,) * self._num_groups
        max_len = max(0, request.num_tokens - 1)
        if not max_len:
            return (0,) * self._num_groups
        if self._num_groups > 1:
            _, per_group_hits = self._core.match_prefix_per_group(
                request.block_hashes, max_len
            )
            return tuple(per_group_hits)
        return (self._core.probe_prefix(request.block_hashes, max_len),)

    def extend_cached_prefix(self, request: Request, num_tokens: int) -> int:
        if not self.enable_caching or request.prefix_cache_hit_limit == 0:
            return num_tokens
        block_hashes = request.block_hashes
        max_tokens = request.num_tokens - 1
        if not block_hashes or num_tokens + self._hash_block_size > max_tokens:
            return num_tokens
        return self._core.extend_cached_prefix(block_hashes, num_tokens, max_tokens)

    def _wrap_view(self, view: _NativeBlockView) -> KVCacheBlocks:
        return (
            self.empty_kv_cache_blocks
            if view.is_empty()
            else _NativeKVCacheBlocks(view, self.block_pool.blocks)
        )

    def get_computed_blocks(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int]:
        if not self.prefix_cache_lookup_enabled(request):
            return self.empty_kv_cache_blocks, 0, 0
        max_len = request.get_max_cache_hit_length(max_cache_hit_length)
        if max_len <= 0:
            return self.empty_kv_cache_blocks, 0, 0
        view, num_computed_tokens, num_uncached = self._core.match_prefix(
            request.block_hashes, max_len, request.num_tokens
        )
        if (
            num_computed_tokens > 0
            and self.enable_kv_cache_events
            and getattr(request, "kv_cache_report_mode", "incremental") == "full"
        ):
            for group_idx, group_ids in enumerate(view.to_lists()):
                if group_ids:
                    self.block_pool.emit_cached_block_events(
                        request,
                        len(group_ids),
                        self.group_block_sizes[group_idx],
                        group_idx,
                    )
        shared_prefix_boundary = (
            num_computed_tokens + num_uncached if num_uncached else 0
        )
        return self._wrap_view(view), num_computed_tokens, shared_prefix_boundary

    def get_computed_blocks_for_connector(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int, bool]:
        fa_group_id = self._core.full_attention_group_id
        if not (
            self.kv_cache_config.has_mamba_layers
            and self.enable_caching
            and self._num_groups > 1
            and fa_group_id is not None
        ):
            return *self.get_computed_blocks(request, max_cache_hit_length), False

        if not self.prefix_cache_lookup_enabled(request):
            return self.empty_kv_cache_blocks, 0, 0, False

        max_len = request.get_max_cache_hit_length(max_cache_hit_length)
        if max_len <= 0:
            return self.empty_kv_cache_blocks, 0, 0, False

        view, per_group_hits = self._core.match_prefix_per_group(
            request.block_hashes, max_len, request.num_tokens
        )
        fa_hit = per_group_hits[fa_group_id]
        if any(hit > fa_hit for hit in per_group_hits) or any(
            hit < fa_hit
            for hit, group in zip(
                per_group_hits, self.kv_cache_config.kv_cache_groups, strict=True
            )
            if group.prefix_cacheable
            and not issubclass(group.manager_cls, MambaManager)
        ):
            return *self.get_computed_blocks(request, max_cache_hit_length), False

        return self._wrap_view(view), fa_hit, 0, min(per_group_hits) < fa_hit

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids: tuple[int, ...] = (),
        num_decode_step_tokens: int = 0,
    ) -> KVCacheBlocks | None:
        computed: _NativeBlockView | Sequence[Sequence[int]] | None
        if (
            new_computed_blocks is None
            or new_computed_blocks is self.empty_kv_cache_blocks
        ):
            computed = None
        elif isinstance(new_computed_blocks, _NativeKVCacheBlocks):
            computed = new_computed_blocks._view
        else:
            computed = new_computed_blocks.get_block_ids()
        watermark_blocks = (
            self.watermark_blocks
            if (
                self.watermark_blocks
                and has_scheduled_reqs
                and request.status in _WATERMARK_STATUSES
            )
            else 0
        )
        result = self._core.allocate_slots(
            request,
            num_new_tokens,
            num_new_computed_tokens,
            computed,
            num_lookahead_tokens,
            num_external_computed_tokens,
            delay_cache_blocks,
            num_encoder_tokens,
            full_sequence_must_fit,
            reserved_blocks,
            watermark_blocks,
            skip_zeroing_group_ids or None,
            num_decode_step_tokens,
        )
        if self._has_post_hooks:
            self._flush_post_hooks(request)
        if result is None:
            return None
        if not result:
            return self.empty_kv_cache_blocks
        if isinstance(result, tuple):
            return KVCacheBlockIds._from_nonempty_lists(result, self.block_pool.blocks)
        return _NativeKVCacheBlocks(result, self.block_pool.blocks)

    def cache_retained_blocks(self, request: Request) -> None:
        if not self.enable_caching:
            return
        processed = max(0, request.num_computed_tokens - request.num_in_flight_tokens)
        self._core.cache_retained_blocks(
            request.request_id,
            request.block_hashes if self._has_prefix_cached_mamba else None,
            processed,
            request.num_prompt_tokens,
        )
        if self._has_post_hooks:
            self._flush_post_hooks(request)

    def free(self, request: Request) -> None:
        self._core.free(*self._free_args(request))
        if self._has_post_hooks:
            self._flush_post_hooks(request)

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        block_ids = self._core.pop_blocks_for_free(*self._free_args(request))
        if self._has_post_hooks:
            self._flush_post_hooks(request)
        blocks = self.block_pool.blocks
        return [blocks[bid] for bid in block_ids]

    def free_blocks(self, blocks: Iterable[KVCacheBlock]) -> None:
        block_ids = [block.block_id for block in blocks if not block.is_null]
        if block_ids:
            self._core.free_block_ids(block_ids)

    def touch_block_ids(self, block_ids: Iterable[int]) -> None:
        ids = [bid for bid in block_ids if bid != 0]
        if ids:
            self._core.touch_block_ids(ids)
            if self._has_post_hooks:
                self._flush_post_hooks()

    def free_block_ids(self, block_ids: Iterable[int]) -> None:
        ids = [bid for bid in block_ids if bid != 0]
        if ids:
            self._core.free_block_ids(ids)

    def deprioritize_block_ids(self, block_ids: Iterable[int]) -> None:
        ids = [bid for bid in block_ids if bid != 0]
        if ids:
            self._core.deprioritize_block_ids(ids, True)

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        self._core.remove_skipped_blocks(
            request_id, processed_computed_tokens, num_prompt_tokens
        )

    def get_blocks(self, request_id: str) -> KVCacheBlocks:
        gen = self._core.request_generation(request_id)
        if gen is None:
            return self.empty_kv_cache_blocks
        return _LiveRequestKVCacheBlocks(
            self._core, request_id, gen, self._num_groups, self.block_pool.blocks
        )

    def get_block_ids(self, request_id: str) -> tuple[list[int], ...]:
        return tuple(self._core.get_block_ids(request_id))

    def get_block_ids_for_computed_tokens(
        self, request_id: str, num_computed_tokens: int
    ) -> tuple[list[int], ...]:
        return tuple(
            group[: cdiv(num_computed_tokens, block_size)] if clip else group
            for group, block_size, clip in zip(
                self._core.get_block_ids(request_id),
                self.group_block_sizes,
                self._group_clips_computed,
                strict=True,
            )
        )

    def get_block_ids_from_token(
        self, request_id: str, start_token: int
    ) -> tuple[list[int], ...]:
        return tuple(self._core.get_block_ids_from_token(request_id, start_token))

    def get_block_ids_from_first_of(
        self, request_id: str, block_ids: Sequence[Collection[int]]
    ) -> tuple[list[int], ...] | None:
        result = self._core.get_block_ids_from_first_of(
            request_id, [list(group) for group in block_ids]
        )
        return tuple(result) if result is not None else None

    def evict_blocks_by_group(self, block_ids: Sequence[set[int]]) -> None:
        for _, ids in zip(range(self._num_groups), block_ids):
            if ids:
                self._core.evict_blocks(list(ids))
        if self._has_post_hooks:
            self._flush_post_hooks()

    def estimate_cached_tokens(self, request: Request) -> int:
        return self._core.estimate_cached_tokens(request.request_id)

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        if self.enable_caching and num_computed_tokens > 0:
            self._core.cache_blocks(
                request.request_id,
                request.block_hashes,
                num_computed_tokens,
                request.num_prompt_tokens,
                request.shared_prefix_boundary,
                request.num_computed_tokens,
            )
            if self._has_post_hooks:
                self._flush_post_hooks(request)

    def evict_blocks(self, block_ids: set[int]) -> None:
        self._core.evict_blocks(list(block_ids))
        if self._has_post_hooks:
            self._flush_post_hooks()

    def evict_uncomputed_blocks(
        self, request_id: str, num_computed_tokens: int
    ) -> None:
        self._core.evict_uncomputed_blocks(request_id, num_computed_tokens)
        if self._has_post_hooks:
            self._flush_post_hooks()

    def reset_prefix_cache(self) -> bool:
        reset = self._core.reset_prefix_cache()
        if reset:
            if self.metrics_collector is not None:
                self.metrics_collector.reset()
            if self.prefix_cache_stats is not None:
                self.prefix_cache_stats.reset = True
            if self._has_post_hooks:
                self._flush_post_hooks()
        return reset

    def record_prefix_cache_stats(self, request: Request, num_hits: int) -> None:
        if not self.collect_stats or not self.prefix_cache_lookup_enabled(request):
            return
        assert self.prefix_cache_stats is not None
        self.prefix_cache_stats.record(
            num_tokens=request.num_tokens,
            num_hits=num_hits,
            preempted=request.num_preemptions > 0,
        )

    def make_prefix_cache_stats(self) -> PrefixCacheStats | None:
        if not self.collect_stats:
            return None
        stats = self.prefix_cache_stats
        self.prefix_cache_stats = PrefixCacheStats()
        return stats

    def truncate_computed_blocks(
        self, blocks: KVCacheBlocks, num_computed_tokens: int
    ) -> KVCacheBlocks:
        if isinstance(blocks, _NativeKVCacheBlocks):
            return self._wrap_view(
                self._core.truncate_view(blocks._view, num_computed_tokens)
            )

        groups = blocks.get_block_ids()
        result: list[list[int]] = []
        for group, block_size, kv_group in zip(
            groups,
            self.group_block_sizes,
            self.kv_cache_config.kv_cache_groups,
            strict=True,
        ):
            if not kv_group.prefix_cacheable:
                if group:
                    raise AssertionError(
                        "non-cacheable group must have no computed blocks"
                    )
                result.append([])
                continue
            if num_computed_tokens % block_size:
                raise ValueError("num_computed_tokens must be block aligned")
            num_blocks = num_computed_tokens // block_size
            if issubclass(kv_group.manager_cls, MambaManager):
                num_blocks = min(num_blocks, len(group))
            else:
                assert num_blocks <= len(group)
            result.append(group[:num_blocks])
        if not any(result):
            return self.empty_kv_cache_blocks
        return KVCacheBlockIds(tuple(result), self.block_pool.blocks)

    def take_events(self) -> list[KVCacheEvent]:
        events = self.block_pool.take_events()
        for event in events:
            if not isinstance(event, BlockStored):
                continue
            if event.group_idx is None:
                continue
            if event.group_idx < 0 or event.group_idx >= len(
                self.kv_cache_event_metadata
            ):
                logger.warning(
                    "Group index `%s` not in KV cache metadata", event.group_idx
                )
                continue
            kind, sliding_window = self.kv_cache_event_metadata[event.group_idx]
            event.kv_cache_spec_kind = kind
            event.kv_cache_spec_sliding_window = sliding_window
        return events

    def take_new_block_ids(self) -> list[int]:
        return self._core.take_new_block_ids()

    def take_kv_cache_block_copies(
        self,
    ) -> tuple[list[KVCacheBlockCopy], list[KVCacheBlock]]:
        pending = self._core.take_pending_cow_copies()
        if not pending:
            return [], []
        blocks = self.block_pool.blocks
        copies = [
            KVCacheBlockCopy(src_block_id=src_id, dst_block_id=dst_id)
            for src_id, dst_id in pending
        ]
        retained = [
            blocks[bid] for src_id, dst_id in pending for bid in (src_id, dst_id)
        ]
        return copies, retained

    def take_mamba_prefill_checkpoints(
        self,
    ) -> tuple[dict[int, dict[str, tuple[int, int]]], list[KVCacheBlock]]:
        pending = self._core.take_pending_prefill_checkpoints()
        if not pending:
            return {}, []
        blocks = self.block_pool.blocks
        checkpoints: dict[int, dict[str, tuple[int, int]]] = {}
        retained: list[KVCacheBlock] = []
        for group_id, entries in pending:
            checkpoints[group_id] = {
                req_id: (offset, bid) for req_id, offset, bid in entries
            }
            retained.extend(blocks[bid] for _, _, bid in entries)
        return checkpoints, retained

    def take_boundary_state_offloads(self) -> dict[str, list[tuple[int, int, int]]]:
        offloads: dict[str, list[tuple[int, int, int]]] = {}
        for (
            req_id,
            group_id,
            bid,
            boundary_tokens,
        ) in self._core.take_pending_boundary_state_offloads():
            offloads.setdefault(req_id, []).append((group_id, bid, boundary_tokens))
        return offloads

    def finalize_partial_tail_offloads(
        self, request: Request
    ) -> list[tuple[int, int, int]]:
        return self._core.finalize_partial_tail_offloads(
            request.request_id,
            request.num_computed_tokens,
            request.num_in_flight_tokens,
        )

    def get_state_checkpoint_tokens(self, num_tokens: int) -> int:
        if self.state_checkpoint_alignment is None:
            return 0
        return get_reusable_prefix_length(
            num_tokens,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            alignment_tokens=self.state_checkpoint_alignment,
        )

    def record_blocks_for_zeroing(self, request_id: str, start_token: int) -> None:
        self._core.record_blocks_for_zeroing(request_id, start_token)

    def new_step_starts(self) -> None:
        self._core.new_step_starts()

    def defers_hit(self, new_computed_blocks: KVCacheBlocks) -> bool:
        if new_computed_blocks is self.empty_kv_cache_blocks:
            return False
        computed: _NativeBlockView | Sequence[Sequence[int]] = (
            new_computed_blocks._view
            if isinstance(new_computed_blocks, _NativeKVCacheBlocks)
            else new_computed_blocks.get_block_ids()
        )
        return self._core.defers_hit(computed)


def create_rust_kv_cache_manager(
    **kwargs: Any,
) -> RustKVCacheManager | KVCacheManager:
    """Construct the unified native KV cache manager, falling back cleanly to
    Python `KVCacheManager` when the Rust extension or layout is unsupported."""
    kv_cache_config: KVCacheConfig = kwargs["kv_cache_config"]
    if (reason := RustKVCacheManager.unsupported_reason(kv_cache_config)) is not None:
        logger.warning_once(
            "VLLM_USE_RUST_KV_CACHE_MANAGER=auto falling back to Python "
            "KVCacheManager (%s).",
            reason,
        )
        return KVCacheManager(**kwargs)
    return RustKVCacheManager(**kwargs)


def create_kv_cache_manager(**kwargs: Any) -> KVCacheManager:
    """Select the Python or Rust KV cache manager from
    `VLLM_USE_RUST_KV_CACHE_MANAGER`."""
    mode = envs.VLLM_USE_RUST_KV_CACHE_MANAGER
    manager: KVCacheManagerProtocol
    if mode is False:
        manager = KVCacheManager(**kwargs)
    elif mode is True:
        manager = RustKVCacheManager(**kwargs)
    else:
        manager = create_rust_kv_cache_manager(**kwargs)
    return cast(KVCacheManager, manager)
