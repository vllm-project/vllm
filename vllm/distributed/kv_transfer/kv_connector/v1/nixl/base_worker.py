# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Base worker-side logic for the NIXL connector."""

import contextlib
import itertools
import logging
import math
import os
import queue
import threading
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import msgspec
import numpy as np
import regex as re
import torch
import zmq

from vllm.config import get_layers_from_vllm_config
from vllm.distributed.kv_transfer.kv_connector.utils import (
    BlockIds,
    EngineId,
    EngineTransferInfo,
    TransferTopology,
    check_compressed_kernel_split,
    get_current_attn_backends,
    get_current_attn_backends_and_specs,
    kv_postprocess_blksize_and_layout_on_receive,
    kv_postprocess_blksize_on_receive,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    CopyBlocksOp,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    k31_harden,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    k31_reg_chunk as _k31_reg,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    k31_hdcp_check as _k31_hdcp,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    reg_selftest as _k31_reg_selftest,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.dcp_gather import (
    DcpGather,
    DcpGatherConfig,
    GatherRemoteGeometry,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    GET_META_MSG,
    HB_NOTIF_PREFIX,
    NixlAgentMetadata,
    NixlConnectorMetadata,
    NixlHandshakePayload,
    ReqId,
    ReqMeta,
    TransferHandle,
    compute_nixl_compatibility_hash,
    get_nixl_compatibility_factors,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.page_zeroer import (
    PageZeroer,
    unwritten_blocks,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.stats import (
    NixlKVConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    TPMapping,
    _is_attention_spec,
    _is_ssm_spec,
    compute_tp_mapping,
    head_sharded_source_ranks,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    _NIXL_SUPPORTED_DEVICE,
    get_dcp_replicated_group_ids,
    get_representative_spec_type,
    kv_lease_extension,
    zmq_ctx,
)
from vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils import (
    MambaConvSplitInfo,
    derive_mamba_conv_split,
)
from vllm.distributed.nixl_utils import (
    NixlWrapper,
    check_nixl_version,
    nixl_agent_config,
    nixl_thread_sync_t,
    nixlRemoteDisconnectError,
)
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.platforms import current_platform
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import make_zmq_path
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
)
from vllm.v1.hisparse.runtime import get_hisparse_host_leader_rank
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    KVCacheSpec,
    KVCacheViews,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.worker.utils import select_common_block_size

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.dcp_pair_exchange import (
        DcpStagedExchanger,
        PairRegion,
    )
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

_SHARED_REGION_GROUP_ID = -1

# Re-handshake delay bounds for a pull peer whose local metadata keeps getting
# invalidated, eg due to a persistent RDMA fault.
_INVALID_PEER_MIN_BACKOFF_S = 1.0
_INVALID_PEER_MAX_BACKOFF_S = 60.0
_MAX_HYBRID_BLOCK_SPLIT = 128
# Failed requests from a pull peer, with no completed read in between, before
# it is released and re-handshaked. A failed connection fails every later read,
# so the next read reaches the threshold, while an isolated error keeps the peer.
_PEER_FAILED_REQS_BEFORE_RELEASE = 2
# Local release above (default on, VLLM_NIXL_RELEASE_FAILED_PEER=0 off), beside
# the lost-connection release; confirmed missing metadata still releases the
# peer either way.
_RELEASE_FAILED_PEERS = os.environ.get("VLLM_NIXL_RELEASE_FAILED_PEER", "1") == "1"


def _is_remote_disconnect(error: BaseException | None) -> bool:
    """Whether NIXL failed a transfer because the remote's connection was lost."""
    return nixlRemoteDisconnectError is not None and isinstance(
        error, nixlRemoteDisconnectError
    )


class NixlPeerConfigMismatch(RuntimeError):
    """A peer whose configuration needs a different KV mapping, e.g. another
    DCP interleave. Fatal: the handshake records it and the worker's main thread
    re-raises it, instead of failing requests into a silent recompute."""


def _is_pow2_ratio(ratio: int) -> bool:
    """Whether a D/P DCP ratio is a power of two of at least 2 (the ratios
    the staged DCP pair exchange serves)."""
    return ratio >= 2 and ratio & (ratio - 1) == 0


def _describe_interleave(interleave: int | None) -> str:
    return "not advertised (older peer)" if interleave is None else str(interleave)


@dataclass(slots=True)
class SubBlockPeer:
    """A prefiller whose per-rank block is `sub_blocks` times the local one
    (see `_sub_block_remote_meta`)."""

    sub_blocks: int
    # The per-rank block size it advertised.
    block_size: int


def _region_sort_key(layer_name: str) -> tuple[tuple[int, int | str], ...]:
    """Sort transfer regions in model-layer order, then by cache name."""
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in re.split(r"(\d+)", layer_name)
    )


def _share_storage_and_block_stride(caches: list[torch.Tensor]) -> bool:
    """Return whether all views share storage and a block stride."""
    block_strides = {cache.stride(0) * cache.element_size() for cache in caches}
    storage_ptrs = {cache.untyped_storage().data_ptr() for cache in caches}
    return len(block_strides) == len(storage_ptrs) == 1


def _splits_kernel_rows(
    layer_name: str, cache: torch.Tensor, num_blocks: int, physical_page_size: int
) -> bool:
    """Return whether each kernel row of a `[B, H, N, C]` view holds several
    NIXL pages.

    The runner picks a kernel block size per KV cache group, while NIXL picks
    one for all groups, so a group can keep rows larger than NIXL's pages. A
    token-major row (a single head slot, or tokens outside heads as in LBNHC)
    is byte-identical to consecutive NIXL pages, so the pages tile it densely.
    Other rows would need a per-group block size, which NIXL does not support.

    A token-major row may also end in padding, when its group shares a larger
    page size (e.g. a drafter next to an MLA target). Its pages then cut
    through tokens, so they only match a peer with the same row layout.
    """
    if cache.ndim != 4 or cache.shape[0] >= num_blocks:
        return False
    split, rem = divmod(num_blocks, cache.shape[0])
    token_stride = cache.stride(2) * cache.element_size()
    if (
        rem
        or cache.shape[2] % split
        or (cache.shape[1] > 1 and cache.stride(1) > cache.stride(2))
        or cache.stride(0) * cache.element_size() != split * physical_page_size
        or token_stride * cache.shape[2] > split * physical_page_size
    ):
        raise NotImplementedError(
            f"Layer {layer_name} uses kernel blocks of {cache.shape[2]} tokens, "
            f"which NIXL cannot split into its {num_blocks} transfer blocks "
            f"(cache_shape={tuple(cache.shape)}, "
            f"cache_stride={tuple(cache.stride())}, "
            f"physical_page_size={physical_page_size}). Lower --block-size so "
            "every attention backend uses the same kernel block size, or set "
            "VLLM_KV_CACHE_LAYOUT=LBNHC."
        )
    return True


# Max slack (s) kept before a remote lease deadline when heartbeating or reading:
# absorbs clock-offset estimation error and notification/read latency.
_KV_BLOCKS_EXPIRY_SAFETY_MARGIN = 5.0


@dataclass(slots=True)
class _RegionPairs:
    """How a peer's KV regions transfer with the local ones.

    Pairs come from the layers both sides hold (`region_members`): pair `k`
    moves the peer's region `remote[k]` and local region `local[k]` at
    cache group `group[k]`'s blocks. A region shared by several cache groups
    pairs once per group it holds a layer of, so which layers share a region
    may differ between the two sides. `remote` indexes `remote_regions`,
    the peer's regions that pair (in its order), which are the ones its
    descriptor list holds.
    """

    remote: list[int]
    local: list[int]
    group: list[int]
    remote_regions: list[int]
    # A local region paired with each of ``remote_regions``; they all have the
    # same block length.
    partner: list[int]
    # Whether every paired layer is in the same cache group on both sides.
    groups_match: bool = True
    # Hybrid SSM models: the peer's regions holding SSM state, in the order its
    # SSM descriptors are built, and its PLE region (set by _pair_ssm_regions).
    remote_ssm_regions: list[int] | None = None
    remote_ple_region: int | None = None


@dataclass(slots=True)
class _RemoteStage:
    """The KV regions of one PP stage of a remote engine (of the whole engine
    when it runs PP=1), paired with this worker's regions."""

    pp_rank: int
    pairs: _RegionPairs
    # The local layers that transfers with the stage cover.
    layers: list[str]
    # Number of blocks and cache group of each of the stage's paired regions.
    region_num_blocks: list[int]
    region_group_ids: list[int]
    # Remote TP rank -> prepped descriptor list of that rank's paired regions.
    xfer_side_handles: dict[int, int] = field(default_factory=dict)


class DeferredBlockRelease:
    """Report requests only after the GPU work queued when they were handed in
    has completed: an event recorded on the current stream, polled with
    Event.query() so nothing blocks.

    With a host-pinned KV cache, a receive that queues post-processing kernels
    (block-size or heterogeneous-attention conversion) is reported done only once
    they finish: the report can free an aborted request's blocks, and a zero-copy
    pull could otherwise land in them while the kernels still run. Blocks of
    finished requests need no guard here: the scheduler frees them only after the
    output of their last step (see KVConnectorBase_V1.has_unordered_loads)."""

    def __init__(self) -> None:
        self._pending: list[tuple[ReqId, torch.cuda.Event]] = []

    def on_step(self, finished: Collection[ReqId]) -> None:
        if not finished:
            return
        event = torch.cuda.Event()
        event.record()
        self._pending.extend((req_id, event) for req_id in finished)

    def ready(self) -> set[ReqId]:
        done = {req_id for req_id, event in self._pending if event.query()}
        if done:
            self._pending = [p for p in self._pending if p[0] not in done]
        return done


class NixlBaseConnectorWorker:
    """Base implementation of Worker side methods shared by pull and push."""

    # Created in __init__ with a host-pinned KV cache (see DeferredBlockRelease).
    deferred_recv_report: DeferredBlockRelease | None = None

    # Transfer mode included in the NIXL compatibility hash so that a push
    # (WRITE) connector and a pull (READ) connector never handshake together.
    # Overridden by NixlPushConnectorWorker.
    _TRANSFER_MODE: str = "pull"

    # Default UCX `num_threads` (kv_connector_extra_config can override it).
    _DEFAULT_NUM_THREADS: int = 4

    # Push additionally supports MLA HMA and packed PP; attention-only HMA
    # pull uses the shared layer pairing without these paths.
    _supports_pp_hma = False

    # Non-DCP prefill -> token-interleaved DCP decode, when `dcp_gather` is set.
    _dcp_gather: DcpGather | None = None

    # Unwritten-page zeroing (see page_zeroer). register_kv_caches lists the
    # device attention groups it covers (pull mode only); the zeroer is built on
    # first use, so pulls that write every page they were given build nothing.
    _page_zero_groups: tuple[int, ...] = ()
    _page_zeroer: PageZeroer | None = None
    # Group -> attention blocks the pulls posted this step leave unwritten, and
    # the requests whose zeroing was queued this step (set in __init__).
    _unwritten_batch: dict[int, list[int]] | None = None
    _fresh_zeroed_reqs: set[ReqId] | None = None

    # Per-rank Mamba state page geometry advertised to peers (see
    # NixlAgentMetadata.mamba_state_geometry); None without Mamba.
    _mamba_state_geometry: tuple[int, list[list[int]], list[str]] | None = None

    # Transfer groups holding only head-sharded draft regions (a non-MLA draft
    # under an MLA target), and those that DCP does not shard: the drafter
    # runs at DCP 1, so every DCP rank holds every token of its heads. Under
    # DCP their blocks pair by position from the end, read from the ranks
    # owning the heads. Set by register_kv_caches.
    _head_sharded_draft_groups: frozenset[int] = frozenset()
    _dcp_replicated_draft_groups: frozenset[int] = frozenset()
    # Per region, whether DCP shards its token positions (advertised).
    _region_dcp_sharded: list[bool] | None = None

    # DCP pair exchange (kv_connector_extra_config `dcp_pair_exchange`, see
    # `_is_dcp_pair_peer` and dcp_pair_exchange.py), set in __init__, and the
    # first peer mismatch a handshake found (see _raise_peer_config_mismatch).
    _dcp_pair_exchange: Any = False
    _dcp_pair_transport: str = "nccl"
    _dcp_pair_automatic: bool = False
    _dcp_pair_chunk_units: int = 4
    _peer_config_mismatch: NixlPeerConfigMismatch | None = None
    # Pair mode: the exchanger register_kv_caches builds and the transfer group
    # it rewrites, the last metadata whose exchanges ran, and the event recorded
    # after each step's exchanges with that step's metadata (see
    # finalize_loaded_kv).
    _pair_exchanger: "DcpStagedExchanger | None" = None
    # K31 hetero-DCP debug checks (k31_hdcp_check.py; env-gated, off by default).
    _k31_hdcp_flat: "torch.Tensor | None" = None
    _k31_hdcp_timer: "_k31_hdcp.ExchangeTimer | None" = None
    _k31_hdcp_recv: "dict[str, tuple] | None" = None
    _pair_group: int | None = None
    # Side-stream exchanges (transport "peer_copy"): the next step's forward
    # waits for them on the device.
    _pair_side: "torch.cuda.Stream | None" = None
    _pair_side_events: tuple[torch.cuda.Event, ...] = ()
    _pair_consumed: NixlConnectorMetadata | None = None
    # (metadata, event, blocks the exchange rewrites) per exchanging step.
    _pair_events: tuple[
        tuple[NixlConnectorMetadata, torch.cuda.Event, frozenset[int]], ...
    ] = ()
    # Pair mode, peers whose per-rank block is a multiple of the local one:
    # their attention blocks are read as sub-blocks (_sub_block_remote_meta).
    _sub_block_peers: Mapping[EngineId, SubBlockPeer] = MappingProxyType({})

    def _compute_desc_ids(
        self,
        block_ids: BlockIds,
        dst_num_blocks: int,
        block_size_ratio: float | None,
        physical_blocks_per_logical: int,
        pairs: tuple[Sequence[int], Sequence[int]],
        region_num_blocks: list[int] | None = None,
        ssm_regions: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Compute NIXL descriptor IDs for given block IDs.

        `pairs` is `(regions, keys)`: region `regions[k]` is read at
        `block_ids[keys[k]]`, a cache group's blocks (a region's, for
        region-mapped transfers).

        `ssm_regions` lists this side's SSM regions in the order its SSM
        descriptors are built; it defaults to the local ones.
        """
        num_ssm_regions = 0
        if self._has_mamba:
            assert self._conv_decomp is not None
            # NIXL regions per SSM layer = 3 conv sub-projections + 1 SSM
            # temporal.
            ssm_regions_per_layer = len(self._conv_decomp.local_conv_offsets) + 1
            # Count only the regions that actually hold SSM state; must match
            # the descriptors emitted by _build_mamba_local.
            num_ssm_regions = (
                len(self._ssm_region_indices or self.block_len_per_layer)
                * ssm_regions_per_layer
            )

        num_blocks = dst_num_blocks
        if block_size_ratio is not None:
            num_blocks = int(num_blocks * block_size_ratio)
        if region_num_blocks is None:
            region_num_blocks = [num_blocks] * (
                self.num_regions or len(self.block_len_per_layer)
            )
        elif block_size_ratio is not None:
            region_num_blocks = [
                int(count * block_size_ratio) for count in region_num_blocks
            ]
        region_offsets = np.cumsum([0, *region_num_blocks[:-1]])
        num_fa_descs = sum(region_num_blocks)

        # All-attention fast path.
        if num_ssm_regions == 0:
            regions, keys = pairs
            offsets = region_offsets[np.asarray(regions, dtype=np.int64)]
            keys_array = np.asarray(keys, dtype=np.int64)
            desc_ids = []
            for key in np.unique(keys_array).tolist():
                blocks = np.asarray(block_ids[key], dtype=np.int64)
                if blocks.size:
                    key_offsets = offsets[keys_array == key]
                    desc_ids.append((key_offsets[:, None] + blocks[None, :]).ravel())
            if not desc_ids:
                return np.array([], dtype=np.int64)
            return np.concatenate(desc_ids)

        # Compute desc ids per group using the right stride: FA descs have
        # num_blocks entries per region (kernel granularity, expanded by
        # block_size_ratio for heterogeneous block sizes), SSM descs have
        # logical_blocks entries per region (no kernel splitting, and never
        # ratio-expanded since state blocks are indivisible).
        logical_blocks = dst_num_blocks // physical_blocks_per_logical
        if ssm_regions is None:
            ssm_regions = self._ssm_region_indices or range(
                len(self.block_len_per_layer)
            )
        ssm_slot = {region: slot for slot, region in enumerate(ssm_regions)}
        # NOTE (NickLucche) SSM and Attention block regions can be exchanged
        # arbitrarily by manager. Therefore, descs are laid out as:
        #   [descs_fa (all regions) | descs_ssm (all SSM regions) | desc_ple].
        # num_fa_descs offset must be computed per-engine since P and D can
        # have different num_blocks (and thus different FA desc counts).
        num_ssm_descs = len(ssm_regions) * ssm_regions_per_layer
        pair_regions = np.asarray(pairs[0], dtype=np.int64)
        pair_keys = np.asarray(pairs[1], dtype=np.int64)
        sub_descs = np.arange(ssm_regions_per_layer, dtype=np.int64)
        all_descs: list[np.ndarray] = []
        for i, group in enumerate(block_ids):
            blocks = np.asarray(group, dtype=np.int64)
            group_regions = pair_regions[pair_keys == i]
            if not blocks.size or not group_regions.size:
                continue
            spec_type = self._group_spec_types[i]
            if _is_attention_spec(spec_type):
                desc_ids = region_offsets[group_regions][:, None] + blocks[None, :]
            elif _is_ssm_spec(spec_type):
                if i == self._ple_group_index:
                    ssm_desc_ids = np.array([num_ssm_descs], dtype=np.int64)
                else:
                    # Each SSM region owns ssm_regions_per_layer consecutive
                    # descs, in ssm_regions order.
                    slots = np.array([ssm_slot[r] for r in group_regions.tolist()])
                    ssm_desc_ids = (
                        slots[:, None] * ssm_regions_per_layer + sub_descs
                    ).ravel()
                desc_ids = (
                    ssm_desc_ids[:, None] * logical_blocks
                    + blocks[None, :]
                    + num_fa_descs
                )
            else:
                raise ValueError(
                    f"Unknown spec type {self._group_spec_types[i]} at index {i}"
                )
            all_descs.append(desc_ids.ravel())

        if not all_descs:
            return np.array([], dtype=np.int32)
        # NIXL takes int32 ids without a conversion copy.
        return np.concatenate(all_descs).astype(np.int32)

    def _build_local_splits_from_plan(
        self,
        plan: TPMapping,
        src_blocks_data: np.ndarray,
        num_fa_descs: int,
        block_size_ratio: int = 1,
        draft_plan: TPMapping | None = None,
    ) -> Iterator[np.ndarray]:
        """Build split handle data for P_TP > D_TP scenario.

        num_fa_descs is the boundary between FA and SSM descriptors.
        Split counts are derived from source_ranks_per_group lengths.
        FA uses rank_to_attention_slot for the slot offset;
        SSM uses the rank's positional index.
        Each Nx5 strided desc covers one region, so slicing it slices every block.
        Under an MLA target the only split FA regions are a head-sharded draft's,
        which `draft_plan` maps. With heterogeneous block sizes they arrive as
        [sub-block, head, token] and are permuted on receive.
        """
        fa_idx = next(
            i for i, t in enumerate(self._group_spec_types) if _is_attention_spec(t)
        )
        split_plan = draft_plan or plan
        fa_num_splits = len(split_plan.source_ranks_per_group[fa_idx])

        starts = self._strided_desc_starts(src_blocks_data)
        num_descs = int(src_blocks_data[:, 4].sum())
        has_ssm_descs = num_fa_descs < num_descs
        ssm_idx = next(
            (i for i, t in enumerate(self._group_spec_types) if _is_ssm_spec(t)),
            None,
        )
        ssm_num_splits = (
            len(plan.source_ranks_per_group[ssm_idx])
            if has_ssm_descs and ssm_idx is not None
            else 0
        )
        sharded_desc_end = num_descs - (
            self._logical_num_blocks if self._ple_region_index is not None else 0
        )
        assert num_fa_descs <= sharded_desc_end

        # REPLICATE (MLA) descs are read whole on every rank; SPLIT (full-attn)
        # descs take this rank's head slice. SSM descs before the PLE pages are
        # sharded by the rank's positional index; PLE pages are copied whole.
        is_fa = starts < num_fa_descs
        fa_replicated = self._fa_desc_replicated(
            starts[is_fa], num_fa_descs, block_size_ratio
        )
        assert (
            block_size_ratio == 1
            or fa_num_splits == 1
            or fa_replicated.all()
            or draft_plan is not None
        ), (
            "Head-sharded attention reads with P_TP > D_TP and heterogeneous "
            "block sizes are not supported"
        )
        fa_split = is_fa.copy()
        fa_split[is_fa] = ~fa_replicated
        ssm_split = ~is_fa & (starts < sharded_desc_end)

        for p_idx, p_rank in enumerate(plan.all_source_ranks):
            fa_slot = split_plan.rank_to_attention_slot.get(p_rank, 0)
            handle = src_blocks_data.copy()
            handle[fa_split, 1] //= fa_num_splits
            handle[fa_split, 0] += fa_slot * handle[fa_split, 1]
            if ssm_num_splits:
                handle[ssm_split, 1] //= ssm_num_splits
                handle[ssm_split, 0] += p_idx * handle[ssm_split, 1]
            yield handle

    def _needs_split_local_xfer_handles(self, tp_ratio: int, plan: TPMapping) -> bool:
        """Whether reads need per-source slices of the local KV region.

        Pure MLA attention is replicated across TP ranks and writes the whole
        local region. Multiple physical remote workers may still participate
        because DCP assigns them disjoint blocks, but that does not require
        splitting the local region. Hybrid MLA+SSM is different: its mapping
        contains multiple source ranks for the sharded SSM state.
        """
        return tp_ratio < 0 and (not self.use_mla or len(plan.all_source_ranks) > 1)

    def _fa_desc_replicated(
        self,
        desc_starts: np.ndarray,
        num_fa_descs: int,
        block_size_ratio: int = 1,
    ) -> np.ndarray:
        """Replicate flag per FA strided desc, given each one's flat block index.

        _build_fa_local emits regions in order, with
        `region_num_blocks[i] * block_size_ratio` blocks per region. A strided
        desc never spans regions, so the region owning its first block decides.
        """
        assert self.transfer_topo is not None
        n_regions = len(self.block_len_per_layer)
        if n_regions == 0 or self.num_regions == 0:
            return np.zeros(len(desc_starts), dtype=bool)
        region_indices = range(n_regions)
        region_ends = np.cumsum(
            [self.region_num_blocks[i] * block_size_ratio for i in region_indices]
        )
        assert region_ends[-1] == num_fa_descs, (
            f"FA region blocks {region_ends[-1]} != num_fa_descs {num_fa_descs}"
        )
        replicated = np.array([self._is_region_replicated(i) for i in region_indices])
        return replicated[np.searchsorted(region_ends, desc_starts, side="right")]

    def _is_region_replicated(self, region_idx: int) -> bool:
        """Whether region `region_idx` is transferred REPLICATE vs SPLIT.

        REPLICATE (MLA): identical on every rank, whole block read from one
        rank at offset 0, key-only. SPLIT (full-attn): head-sharded across TP.
        Defaults to SPLIT when the per-region map is unset (e.g. tests that set
        block_len_per_layer without register_kv_caches).
        """
        return region_idx < len(self._region_is_mla) and self._region_is_mla[region_idx]

    def _resolve_head_sharded_draft_kv_heads(self) -> int | None:
        """Total KV heads of a non-MLA draft under an MLA target, else None.

        Such a draft's KV is head-sharded while the target's is replicated. A
        hybrid (MLA + Mamba) target reads its SSM state per TP rank anyway, so
        its draft's heads are gathered the same way."""
        if not self.use_mla or self._is_csa_linear:
            return None
        spec_config = self.vllm_config.speculative_config
        draft_config = spec_config.draft_model_config if spec_config else None
        if draft_config is None or draft_config.use_mla:
            return None
        return draft_config.get_total_num_kv_heads()

    def _is_draft_layer_name(self, name: str) -> bool:
        """Whether `name` is a layer of the speculative draft model."""
        if name.startswith("draft_model."):
            return True
        spec_config = self.vllm_config.speculative_config
        assert spec_config is not None and spec_config.draft_model_config is not None
        target_layers = self.model_config.get_total_num_hidden_layers()
        draft_layers = spec_config.draft_model_config.get_total_num_hidden_layers()
        # DFlash numbers draft layers after the target instead of prefixing them.
        match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
        return match is not None and (
            target_layers <= int(match.group(1)) < target_layers + draft_layers
        )

    def _is_dcp_replicated_draft_layer(self, name: str, spec: KVCacheSpec) -> bool:
        """Whether layer `name` belongs to a head-sharded draft that DCP does
        not shard: a non-MLA drafter running at DCP 1 under an MLA target."""
        return (
            self._head_sharded_draft_kv_heads is not None
            and isinstance(spec, AttentionSpec)
            and not isinstance(spec, MLAAttentionSpec)
            and not spec.dcp_sharded
            and self._is_draft_layer_name(name)
        )

    def _get_head_sharded_draft_regions(self) -> set[int]:
        heads = self._head_sharded_draft_kv_heads
        if heads is None:
            return set()
        regions = set[int]()
        for i, name in enumerate(self.region_names):
            if self._is_region_replicated(i) or not self._is_draft_layer_name(name):
                continue
            spec = self._layer_specs[name]
            assert isinstance(spec, AttentionSpec) and spec.num_kv_heads <= heads, (
                f"Draft region {name!r} is inconsistent with {heads} total KV heads"
            )
            regions.add(i)
        return regions

    def _compat_backend_name(self) -> str:
        """Attention backend name folded into the compatibility hash.

        Only backends of attention KV caches count: every PP stage holds some,
        while other caches (Mamba/SSM states, indexer keys) may sit on some
        layers only, so a stage may start on, or hold none of, their layers.
        """
        other_layers = [
            name
            for group in self.kv_cache_config.kv_cache_groups
            for name, spec in group.kv_cache_specs.items()
            if not isinstance(spec, AttentionSpec)
            or spec.cache_role is SparseCacheRole.INDEXER
        ]
        layer_type = cast(type[Any], AttentionLayerBase)
        other_backends = {
            layer.get_attn_backend()
            for layer in get_layers_from_vllm_config(
                self.vllm_config, layer_type, other_layers
            ).values()
        }
        backends = [
            b for b in self.attn_backends if b not in other_backends
        ] or self.attn_backends
        if self._has_packed_cache and self._has_mamba and self.use_mla:
            # PP stages of a hybrid hold different layer slices: a stage may
            # start on an MLA or a KDA layer, and only the last holds the
            # drafter. Hash the target model's backends as a set, without
            # drafter and indexer backends, so every stage and a PP=1 peer agree.
            spec_config = self.vllm_config.speculative_config
            has_draft = (
                spec_config is not None and spec_config.draft_model_config is not None
            )
            indexer_layers = {
                name
                for group in self.kv_cache_config.kv_cache_groups
                for name, spec in group.kv_cache_specs.items()
                if isinstance(spec, AttentionSpec)
                and spec.cache_role is SparseCacheRole.INDEXER
            }
            target_layers = [
                name
                for group in self.kv_cache_config.kv_cache_groups
                for name in group.kv_cache_specs
                if name not in indexer_layers
                and not (has_draft and self._is_draft_layer_name(name))
            ]
            return ",".join(
                sorted(
                    {
                        layer.get_attn_backend().get_name()
                        for layer in get_layers_from_vllm_config(
                            self.vllm_config, layer_type, target_layers
                        ).values()
                    }
                )
            )
        if self._supports_pp_hma and self._has_packed_cache:
            # PP can reorder the same backends across stages of a packed model.
            return ",".join(sorted({backend.get_name() for backend in backends}))
        return backends[0].get_name()

    def _set_region_layers(self, region_layers: list[list[str]]) -> None:
        self.region_members: list[list[str]] = region_layers
        regions_by_layer: dict[str, list[int]] = defaultdict(list)
        for region, layer_names in enumerate(region_layers):
            for layer_name in layer_names:
                regions_by_layer[layer_name].append(region)
        self._regions_by_layer: dict[str, list[int]] = dict(regions_by_layer)

    @staticmethod
    def _expand_remote_packed_rows(nixl_agent_meta: NixlAgentMetadata) -> None:
        """View each of the remote's packed rows as one region per layer.

        A block-outermost peer may register one region whose block is a full
        row holding every layer's page, while this worker registers one region
        per layer (a PP push stage, or a HiSparse decoder on LB*). Using the
        advertised `packed_member_layouts`, each row is rewritten in place as
        one virtual region per layer, so that layers pair one to one:

            remote row b:  [ L0 page | L1 page | ... ]   base=B, stride=S
                             ^off0     ^off1

            remote metadata, before:  [(B, S, S)]               # (base, len, stride)
            remote metadata, after:   [(B + off0, page0, S),    # L0
                                       (B + off1, page1, S)]    # L1

        Remote regions outside the rows (e.g. a separate indexer) pass through.
        """
        layouts = nixl_agent_meta.packed_member_layouts
        regions: list[tuple[int, int, int, list[str]]] = []
        packed_rows: set[int] = set()
        for region, layer_names in enumerate(nixl_agent_meta.region_members):
            packed = [name for name in layer_names if name in layouts]
            if not packed:
                block_len = nixl_agent_meta.block_lens[region]
                regions.append((region, 0, block_len, layer_names))
                continue
            assert len(packed) == len(layer_names), (
                f"Remote packed row {region} holds layers without a layout"
            )
            packed_rows.add(region)
            for name in packed:
                offset, page_size = layouts[name]
                assert (
                    0
                    <= offset
                    < offset + page_size
                    <= nixl_agent_meta.block_lens[region]
                ), f"Remote packed layer {name!r} escapes its block"
                regions.append((region, offset, page_size, [name]))
        nixl_agent_meta.kv_caches_base_addr = [
            nixl_agent_meta.kv_caches_base_addr[region] + offset
            for region, offset, _, _ in regions
        ]
        nixl_agent_meta.block_lens = [page_size for _, _, page_size, _ in regions]
        nixl_agent_meta.block_strides = [
            nixl_agent_meta.block_strides[region] for region, _, _, _ in regions
        ]
        for attr in (
            "region_num_blocks",
            "region_group_ids",
            "region_mem_types",
            "region_dcp_sharded",
        ):
            values = getattr(nixl_agent_meta, attr)
            if values is not None:
                setattr(
                    nixl_agent_meta, attr, [values[region] for region, *_ in regions]
                )
        if nixl_agent_meta.region_names is not None:
            # A row's virtual regions take their layer's name.
            names = nixl_agent_meta.region_names
            nixl_agent_meta.region_names = [
                layer_names[0] if region in packed_rows else names[region]
                for region, _, _, layer_names in regions
            ]
        nixl_agent_meta.region_members = [layer_names for *_, layer_names in regions]
        nixl_agent_meta.packed_member_layouts = {}

    def _pair_regions(
        self, nixl_agent_meta: NixlAgentMetadata, remote_pp_stage: bool = False
    ) -> _RegionPairs:
        """Pair a peer's regions with the local ones through the layers both
        hold.

        A layer's regions pair in order on both sides (two when K and V
        register apart). The peer must hold every local layer, unless it is
        a `remote_pp_stage`; layers only the peer holds are skipped on a PP
        stage, which holds a slice of them. A peer's packed rows are first
        rewritten as one region per layer when this worker registers its
        layers apart.
        """
        engine_id = nixl_agent_meta.engine_id
        num_regions = len(nixl_agent_meta.kv_caches_base_addr)
        if any(
            values is not None and len(values) != num_regions
            for values in (
                nixl_agent_meta.block_lens,
                nixl_agent_meta.block_strides,
                nixl_agent_meta.region_num_blocks,
                nixl_agent_meta.region_group_ids,
                nixl_agent_meta.region_names,
                nixl_agent_meta.region_mem_types,
                nixl_agent_meta.region_dcp_sharded,
            )
        ):
            raise RuntimeError(
                f"Engine {engine_id} advertised KV region metadata of different "
                "lengths."
            )
        if len(nixl_agent_meta.region_members) != num_regions:
            raise RuntimeError(
                f"Engine {engine_id} did not advertise the layers of its KV regions."
            )
        if nixl_agent_meta.packed_member_layouts and not self._packed_member_layouts:
            self._expand_remote_packed_rows(nixl_agent_meta)
        remote_members = nixl_agent_meta.region_members
        remote_groups = nixl_agent_meta.region_group_ids
        remote_layer_groups = nixl_agent_meta.layer_group_ids
        group_by_layer = self.kv_cache_config.transfer_group_index_by_layer
        remote_regions_by_layer: dict[str, list[int]] = defaultdict(list)
        for region, layer_names in enumerate(remote_members):
            for layer_name in layer_names:
                remote_regions_by_layer[layer_name].append(region)

        triples: dict[tuple[int, int, int], None] = {}
        layers: set[str] = set()
        groups_match = True
        for layer_name, remote_regions in remote_regions_by_layer.items():
            local_regions = self._regions_by_layer.get(layer_name)
            if local_regions is None:
                if self.pp_size > 1:
                    # This PP stage holds a slice of the peer's layers.
                    continue
                raise RuntimeError(
                    f"Engine {engine_id} holds KV layer {layer_name!r}, which "
                    "has no counterpart here."
                )
            if len(local_regions) != len(remote_regions):
                raise NotImplementedError(
                    f"KV layer {layer_name!r} spans {len(remote_regions)} NIXL "
                    f"regions on engine {engine_id} and {len(local_regions)} here."
                )
            group = group_by_layer[layer_name]
            layers.add(layer_name)
            # Block ids are listed per group, so the group numbers must match;
            # a region shared by several groups (-1) cannot show that.
            if remote_layer_groups and remote_layer_groups.get(layer_name) != group:
                groups_match = False
            for remote, local in zip(remote_regions, local_regions):
                remote_group = remote_groups[remote] if remote_groups else group
                if remote_group not in (group, _SHARED_REGION_GROUP_ID):
                    groups_match = False
                triples[(remote, local, group)] = None
        missing = self._regions_by_layer.keys() - layers
        if missing and not remote_pp_stage:
            raise RuntimeError(
                f"Engine {engine_id} does not hold the KV layers "
                f"{sorted(missing, key=_region_sort_key)}."
            )

        paired_regions = sorted({remote for remote, _, _ in triples})
        position = {region: i for i, region in enumerate(paired_regions)}
        partner = [-1] * len(paired_regions)
        for remote, local, _ in triples:
            first = partner[position[remote]]
            if first < 0:
                partner[position[remote]] = local
            elif self.block_len_per_layer[first] != self.block_len_per_layer[
                local
            ] or self._is_region_replicated(first) != self._is_region_replicated(local):
                raise NotImplementedError(
                    f"KV region {remote} of engine {engine_id} pairs with local "
                    "regions of different block lengths."
                )
        pairs = _RegionPairs(
            remote=[position[remote] for remote, _, _ in triples],
            local=[local for _, local, _ in triples],
            group=[group for _, _, group in triples],
            remote_regions=paired_regions,
            partner=partner,
            groups_match=groups_match,
        )
        if self._has_mamba:
            self._pair_ssm_regions(pairs, engine_id)
        return pairs

    def _pair_ssm_regions(self, pairs: _RegionPairs, engine_id: EngineId) -> None:
        """Find the peer's SSM and PLE regions through the pairs.

        SSM descriptors are built per region holding SSM state. The peer's SSM
        regions are listed in the order of the local SSM regions they pair
        with, so identical layouts keep identical descriptor lists.
        """
        if not pairs.groups_match:
            # Region-mapped reads, the only fallback, support pure MLA alone.
            raise NotImplementedError(
                f"Engine {engine_id} puts Mamba/SSM hybrid KV layers in other "
                "cache groups than this worker; use the same KV cache plan on P "
                "and D (with packed KV caches at different TP sizes, set the same "
                "--packed-kv-state-groups on both)."
            )
        local_ssm = self._ssm_region_indices or range(len(self.block_len_per_layer))
        ssm_slot = {region: slot for slot, region in enumerate(local_ssm)}
        ssm_pairs: list[tuple[int, int]] = []
        ple_regions: set[int] = set()
        for remote, local, group in zip(pairs.remote, pairs.local, pairs.group):
            if group == self._ple_group_index:
                ple_regions.add(remote)
            elif _is_ssm_spec(self._group_spec_types[group]):
                ssm_pairs.append((ssm_slot[local], remote))
        if len(ple_regions) > 1:
            raise NotImplementedError(
                f"Engine {engine_id} holds its PLE state in several KV regions."
            )
        pairs.remote_ssm_regions = list(
            dict.fromkeys(remote for _, remote in sorted(ssm_pairs))
        )
        pairs.remote_ple_region = next(iter(ple_regions), None)

    @staticmethod
    def _select_remote_regions(
        nixl_agent_meta: NixlAgentMetadata, remote_regions: Sequence[int]
    ) -> None:
        """Keep the remote regions `remote_regions`, in that order."""
        for attr in (
            "kv_caches_base_addr",
            "block_lens",
            "block_strides",
            "region_num_blocks",
            "region_group_ids",
            "region_names",
            "region_mem_types",
            "region_members",
            "region_dcp_sharded",
        ):
            values = getattr(nixl_agent_meta, attr)
            if values:
                setattr(nixl_agent_meta, attr, [values[i] for i in remote_regions])

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        nixl_wrapper_cls = NixlWrapper
        if nixl_wrapper_cls is None:
            logger.error("NIXL is not available")
            raise RuntimeError("NIXL is not available")
        # Descriptor lists are prepared in NIXL's strided (Nx5) form.
        check_nixl_version("1.5.0")
        logger.info("Initializing NIXL wrapper")
        logger.info("Initializing NIXL worker %s", engine_id)

        # Config.
        self.vllm_config = vllm_config

        if vllm_config.kv_transfer_config is None:
            raise ValueError("kv_transfer_config must be set for NixlConnector")
        self.kv_transfer_config = vllm_config.kv_transfer_config

        self.nixl_backends = vllm_config.kv_transfer_config.get_from_extra_config(
            "backends", ["UCX"]
        )
        kv_lease_duration: int = vllm_config.kv_transfer_config.get_from_extra_config(
            "kv_lease_duration", 30
        )
        # NOTE (NickLucche): For now we use a hardcoded value for a simpler interface.
        self._lease_extension = kv_lease_extension(kv_lease_duration)
        # At most the heartbeat interval so heartbeats can keep a short lease
        # alive (assumes both sides share kv_lease_duration, like the interval).
        self._lease_safety_margin = min(
            _KV_BLOCKS_EXPIRY_SAFETY_MARGIN, kv_lease_duration / 6
        )

        self._bidirectional_kv_xfer_enabled: bool = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "bidirectional_kv_xfer", False
            )
        )

        self.kv_cache_config = kv_cache_config
        # The whole model's groups, so a group with no layer on this stage still
        # has a spec type.
        global_transfer_groups = [
            kv_cache_config.global_kv_cache_groups[group_id]
            for group_id in kv_cache_config.transfer_group_ids
        ]
        transfer_block_sizes = [
            group.block_size
            for group in global_transfer_groups
            if get_representative_spec_type(group) is not MambaSpec
            and not issubclass(group.manager_cls, CircularBufferManager)
        ]
        self.block_size = (
            math.lcm(*transfer_block_sizes)
            if transfer_block_sizes
            else cast(int, vllm_config.cache_config.block_size)
        )
        self._layer_specs: dict[str, KVCacheSpec] = {
            name: spec
            for group in kv_cache_config.transfer_groups
            for name, spec in group.kv_cache_specs.items()
        }
        # From the groups, not this worker's layers: a PP stage may hold no
        # layer of a group (a draft's, before the last stage), yet requests
        # still carry that group's blocks.
        self._is_hma_required = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and any(
                not issubclass(g.manager_cls, FullAttentionManager)
                for g in kv_cache_config.transfer_groups
            )
        )
        # A failed load also reports the request's blocks only when the
        # scheduler can map them back to requests: one KV cache group, counting
        # groups outside the transfer (e.g. HiSparse). Otherwise the scheduler
        # raises on invalid_block_ids, so failures go through failed_recving.
        # TODO: Drop this once _handle_invalid_blocks supports several groups.
        self._report_invalid_block_ids = (
            not self._is_hma_required and len(kv_cache_config.kv_cache_groups) == 1
        )

        # ---- Model state (derived from model config) ----
        mamba_ssm_size = (0, 0)
        # Conv state sub-projection decomposition (None when no Mamba).
        # The transfer requires DS (dim, state_len) conv layout so that
        # conv sub-projections are contiguous in memory.
        self._conv_decomp: MambaConvSplitInfo | None = None
        self._has_mamba = any(
            isinstance(spec, MambaSpec) for spec in self._layer_specs.values()
        )
        self._is_csa_linear = any(
            issubclass(group.manager_cls, CircularBufferManager)
            for group in kv_cache_config.kv_cache_groups
        )
        self._ple_group_index: int | None = None
        if self._is_csa_linear:
            ple_groups = [
                (index, group)
                for index, group in enumerate(kv_cache_config.kv_cache_groups)
                if group.layer_names
                and all(
                    isinstance(spec, MambaSpec) and spec.tp_replicated
                    for spec in group.kv_cache_specs.values()
                )
            ]
            if len(ple_groups) > 1 or any(
                len(group.layer_names) != 1 for _, group in ple_groups
            ):
                raise ValueError(
                    "CSA-linear NIXL requires at most one PLE cache owner."
                )
            self._ple_group_index = ple_groups[0][0] if ple_groups else None

        if self._has_mamba:
            assert self._is_hma_required
            from vllm.model_executor.layers.mamba.mamba_utils import (
                is_conv_state_dim_first,
            )

            assert is_conv_state_dim_first(), (
                "3-read Mamba conv transfer requires DS conv state layout. "
                "Set VLLM_SSM_CONV_STATE_LAYOUT=DS"
            )
            mamba_spec = next(
                spec
                for spec in self._layer_specs.values()
                if isinstance(spec, MambaSpec)
                and (not self._is_csa_linear or not spec.tp_replicated)
            )
            self._conv_decomp = derive_mamba_conv_split(mamba_spec)
            mamba_ssm_size = self._conv_decomp.ssm_sizes
            self._mamba_state_geometry = (
                vllm_config.parallel_config.tensor_parallel_size,
                [list(shape) for shape in mamba_spec.shapes],
                [str(dtype) for dtype in mamba_spec.dtypes],
            )
        self._mamba_ssm_size = mamba_ssm_size

        # Agent.
        non_ucx_backends = [b for b in self.nixl_backends if b != "UCX"]
        # Configure NIXL num_threads to avoid UAR exhaustion on Mellanox NICs.
        # Each UCX thread allocates UARs (doorbell pages) via DevX, and
        # excessive NIXL UAR usage can exhaust NIC UAR space. This can cause
        # components like NVSHMEM (used by DeepEP kernels) to fail during RDMA
        # initialization with "mlx5dv_devx_alloc_uar" errors.
        # Ref: https://network.nvidia.com/files/doc-2020/ethernet-adapters-programming-manual.pdf#page=63
        num_threads = vllm_config.kv_transfer_config.get_from_extra_config(
            "num_threads", self._DEFAULT_NUM_THREADS
        )
        if nixl_agent_config is None:
            config = None
        else:
            # Enable telemetry by default for NIXL 0.7.1 and above.
            config = (
                nixl_agent_config(backends=self.nixl_backends, capture_telemetry=True)
                if len(non_ucx_backends) > 0
                else nixl_agent_config(num_threads=num_threads, capture_telemetry=True)
            )

        # Extra UCX backend init params, e.g. {"ucx_error_handling_mode": "none"}.
        params = self.kv_transfer_config.get_from_extra_config("ucx_backend_params", {})
        ucx_backend_params = {k: str(v) for k, v in params.items()}
        sleep_mode = vllm_config.model_config.enable_sleep_mode and config is not None
        # With UCX params, create every backend here, in the configured order.
        explicit_backends = (config is not None and not sleep_mode) and (
            bool(ucx_backend_params) and "UCX" in self.nixl_backends
        )
        if sleep_mode or explicit_backends:
            config = nixl_agent_config(backends=[], capture_telemetry=True)
        if config is not None and nixl_thread_sync_t is not None:
            # Handshake threads load remote agents while others post, and NIXL
            # only locks the agent given a sync mode. RW keeps posting concurrent.
            config.sync_mode = nixl_thread_sync_t.NIXL_THREAD_SYNC_RW
        if current_platform.is_cuda():
            # Opt-in (VLLM_K31_NIXL_RAIL_PIN=1): UCX on this GPU's affine rail only,
            # so a one-rail fabric fault cannot disconnect every endpoint.
            from vllm.distributed.kv_transfer.kv_connector.v1.nixl.rail_pin import (
                maybe_pin_rail,
            )

            maybe_pin_rail(torch.cuda.current_device())
        # Backends to create on each agent, with their params.
        self._nixl_backend_params: list[tuple[str, dict[str, str]]] = []
        if sleep_mode:
            # Keep slept pages unpinned, for this agent only; UCX_* env vars win.
            self._nixl_backend_params.append(
                (
                    "UCX",
                    {
                        "num_threads": str(num_threads),
                        "engine_config": "RCACHE_ENABLE=n,TLS=^cuda_ipc",
                        **ucx_backend_params,
                    },
                )
            )
        elif explicit_backends:
            for backend in self.nixl_backends:
                nixl_params: dict[str, str] = {}
                if backend == "UCX":
                    if not non_ucx_backends:
                        nixl_params["num_threads"] = str(num_threads)
                    nixl_params.update(ucx_backend_params)
                self._nixl_backend_params.append((backend, nixl_params))
        self._nixl_wrapper_cls = nixl_wrapper_cls
        self._nixl_agent_config = config
        # UCX caches routes for the life of the process, so an engine that
        # prepares at startup creates its agent at checkpoint restore.
        self._has_agent = not vllm_config.model_config.checkpoint_prepare_on_startup
        if self._has_agent:
            self.nixl_wrapper = self._create_nixl_wrapper()
        # Map of engine_id -> {(pp_rank, tp_rank): agent_name, ...}.
        # non-PP remote uses pp_rank 0, i.e. (0, tp_rank).
        self._remote_agents: dict[EngineId, dict[tuple[int, int], str]] = defaultdict(
            dict
        )
        # Failed reads need a local metadata probe; invalid peers wait for drain.
        self._failed_remote_engines: set[EngineId] = set()
        # Failed reads that NIXL reported as a lost connection. Their metadata
        # can still be loaded, so they are invalidated without the probe.
        self._disconnected_remote_engines: set[EngineId] = set()
        # Engine -> requests whose reads from it failed since its last completed
        # read. Enough of them invalidate the peer even with metadata loaded.
        self._failed_reqs_by_engine: dict[EngineId, set[ReqId]] = defaultdict(set)
        self._invalid_remote_engines: set[EngineId] = set()
        # Invalid engine -> (backoff, earliest release time). Kept across release
        # so that repeat invalidations back off.
        self._invalid_engine_backoff: dict[EngineId, tuple[float, float]] = {}
        # Map of engine_id -> clock offset.
        self._engine_clock_offset: dict[EngineId, float] = {}
        # (remote engine, remote req id) -> lease deadline renewed by our heartbeats.
        self._remote_leases: dict[tuple[EngineId, str], float] = {}

        # Metadata.
        self.engine_id: EngineId = engine_id
        self.tp_rank = get_tensor_model_parallel_rank()
        self.world_size = get_tensor_model_parallel_world_size()
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0

        # TP1 PCP+DCP owns distinct KV shards; replicated PCP uses rank zero.
        self.pcp_dcp_sharded = self.pcp_size > 1 and self.dcp_size > 1
        self.transfer_tp_size = (
            self.pcp_size if self.pcp_dcp_sharded else self.world_size
        )
        self.transfer_tp_rank = self.pcp_rank if self.pcp_dcp_sharded else self.tp_rank

        # MLA is either fully replicated or fully sharded across transfer ranks.
        self.dcp_rank = self.transfer_tp_rank % self.dcp_size

        self.num_blocks = kv_cache_config.num_blocks
        self.enable_permute_local_kv = False
        self.enable_heterogeneous_attn_post_process = False

        # KV Caches and nixl tracking data.
        self.device_type = current_platform.device_type
        self.kv_buffer_device: str = vllm_config.kv_transfer_config.kv_buffer_device
        if self.device_type not in _NIXL_SUPPORTED_DEVICE:
            raise RuntimeError(f"{self.device_type} is not supported.")
        elif self.kv_buffer_device not in _NIXL_SUPPORTED_DEVICE[self.device_type]:
            raise RuntimeError(
                f"{self.device_type} with {self.kv_buffer_device} kv_buffer "
                "is not supported."
            )
        self.device_kv_caches: dict[str, torch.Tensor] = {}
        # Group -> attention blocks a pull leaves unwritten (see page_zeroer),
        # gathered over one start_load_kv, and the requests queued this step.
        self._unwritten_batch = {}
        self._fresh_zeroed_reqs = set()

        # cpu kv buffer for xfer
        # used when device memory can not be registered under nixl
        self.host_xfer_buffers: dict[str, torch.Tensor] = {}
        if self.device_type == "cpu":
            self.use_host_buffer = False
        else:
            self.use_host_buffer = self.kv_buffer_device == "cpu"

        # reserve different cores for start_load_kv() from model_forward()
        if self.device_type == "cpu":
            numa_core_list = current_platform.discover_numa_topology()
            # setup one last core in each numa for kv transfer.
            rsv_cores_for_kv = [
                max(each_numa_core_list) for each_numa_core_list in numa_core_list
            ]

            if rsv_cores_for_kv:
                if not hasattr(os, "sched_setaffinity"):
                    raise NotImplementedError(
                        "os.sched_setaffinity is not available on this platform"
                    )
                os.sched_setaffinity(0, rsv_cores_for_kv)

        # support for oot platform which can't register nixl memory
        # type based on kv_buffer_device
        nixl_memory_type = current_platform.get_nixl_memory_type()
        if nixl_memory_type is None:
            if self.kv_buffer_device in ["cuda", "xpu"]:
                nixl_memory_type = "VRAM"
            elif self.kv_buffer_device == "cpu":
                nixl_memory_type = "DRAM"
        if nixl_memory_type is None:
            raise RuntimeError(
                f"{self.device_type} with {self.kv_buffer_device} kv_buffer "
                "is not supported."
            )
        if (
            vllm_config.cache_config.kv_cache_host_pinned
            and self.kv_buffer_device == "cuda"
        ):
            # CUDA tensors backed by host-pinned memory: register them as DRAM
            # so UCX takes the plain ibv_reg_mr path, no GDR and no staging.
            nixl_memory_type = "DRAM"
        self.nixl_memory_type = nixl_memory_type
        # Receives that queue post-processing kernels are reported once those
        # finish: the report can free an aborted request's blocks.
        self.deferred_recv_report = (
            DeferredBlockRelease()
            if vllm_config.cache_config.kv_cache_host_pinned
            and self.kv_buffer_device == "cuda"
            else None
        )

        # Note: host xfer buffer ops when use_host_buffer is True
        self.copy_blocks: CopyBlocksOp | None = None

        # Map of engine_id -> kv_caches_base_addr. For TP case, each local
        self.device_id: int = 0
        # Current rank may pull from multiple remote TP workers.
        # EngineId, dict[int, list[int]] -> engine_id, tp_rank, base_addr_for_layer
        self.kv_caches_base_addr = defaultdict[EngineId, dict[int, list[int]]](dict)

        # Number of NIXL regions. Currently one region per cache
        # (so 1 per layer for MLA, otherwise 2 per layer)
        self.num_regions = 0
        # K31 (VLLM_K31_NIXL_REG_CHUNK_GB): starts of this agent's VRAM KV
        # registration pieces (None: whole storages); peers' cuts by engine id
        # (from their agent metadata). Strided descs are split at them.
        self._k31_reg_cuts: list[int] | None = None
        self._k31_remote_cuts: dict[str, list[int] | None] = {}
        self.region_mem_types: list[str] = []
        self.region_group_ids: list[int] = []
        self.region_names: list[str] = []
        self.region_num_blocks: list[int] = []
        self._mixed_mem_types = False
        # True on TP ranks that share a HiSparse host pool with their node's
        # host leader and leave its NIXL registration and DRAM reads to it.
        self._skip_dram_xfer = False
        self._desc_is_dram_by_block_size: dict[int, np.ndarray] = {}
        self._desc_pos_by_block_size: dict[int, np.ndarray] = {}
        self._dram_src_handles_by_block_size: dict[int, int | None] = {}

        # PP>1: this worker holds a contiguous layer slice. Push transfers it
        # into the PP=1 remote's regions that hold its layers, or into the
        # remote stage of the same rank when both sides run the same PP size;
        # a PP=1 puller reads each stage's regions into the local ones holding
        # its layers.
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.pp_rank = get_pp_group().rank_in_group if self.pp_size > 1 else 0
        # A PP stage of an MLA + Mamba/KDA hybrid may serve pulls as a pure
        # producer: such a model registers every layer page as its own strided
        # region (no whole packed rows), so a PP=1 puller pairs each stage's
        # layers by name, as push does (see _pair_mode_pp_peer on the decoder).
        self._pull_pp_producer = (
            self.pp_size > 1
            and self._TRANSFER_MODE == "pull"
            and self.kv_transfer_config.is_kv_producer
            and not self.kv_transfer_config.is_kv_consumer
            and self._has_mamba
            and vllm_config.model_config.use_mla
            and not self._is_csa_linear
        )
        if self.pp_size > 1:
            if (
                not self._pull_pp_producer
                and self._is_hma_required
                and not self._supports_pp_hma
                and (vllm_config.model_config.use_mla or self._is_csa_linear)
            ):
                raise NotImplementedError(
                    "NixlConnector (pull) supports pipeline_parallel_size > 1 with "
                    "hybrid KV cache layouts (HMA) only for attention KV without "
                    "MLA or CSA-linear caches; use NixlPushConnector for those."
                )
            if (
                self._has_mamba
                and self._TRANSFER_MODE != "push"
                and not self._pull_pp_producer
            ):
                raise NotImplementedError(
                    "NixlConnector (pull) does not support pipeline_parallel_size "
                    "> 1 with Mamba/SSM hybrid KV cache layouts; use "
                    "NixlPushConnector for those."
                )
            # A stage of SSM layers alone has no kernel blocks, so its block
            # geometry cannot match a decoder that also holds attention.
            if self._has_mamba and all(
                isinstance(spec, MambaSpec) for spec in self._layer_specs.values()
            ):
                raise NotImplementedError(
                    "NixlPushConnector requires every pipeline stage of a "
                    "Mamba/SSM hybrid to hold an attention layer."
                )
        # Keep heartbeat handshakes to a PP-sharded producer notif-only.
        self._hb_handshake_notif_only = False

        # nixl_prepped_dlist_handle.
        self.src_xfer_handles_by_block_size: dict[int, int] = {}
        # Local descriptor arrays per remote block size (block_size_ratio>1),
        # kept for building per-tp-ratio splits at the same granularity.
        self.src_blocks_data_by_block_size: dict[int, np.ndarray] = {}
        # Populated dynamically during handshake based on remote configuration.
        # Per-source split handles, keyed by (tp_ratio, remote_block_size).
        self.src_xfer_handles_by_tp_ratio: dict[tuple[int, int], list[int]] = {}
        self._dram_src_handles_by_tp_ratio: dict[tuple[int, int], list[int | None]] = {}
        # Map of engine_id -> num_blocks. All ranks in the same deployment will
        # have the same number of blocks.
        self.dst_num_blocks: dict[EngineId, int] = {}
        # engine_id -> pp_rank -> how that stage's regions pair with ours and its
        # dst handles. A PP=1 remote is a single stage 0.
        self._remote_stages: dict[EngineId, dict[int, _RemoteStage]] = {}
        self._registered_descs: list[Any] = []
        # Memory type -> (address, length, device, "") ranges to register.
        self._registration_ranges: dict[str, list[tuple[int, int, int, str]]] = {}
        # K31_NIXL_REG_SELFTEST: (whole-storage, served-piece) VRAM ranges.
        self._k31_selftest_ranges: tuple[list[Any], list[Any]] | None = None
        self._kv_unregistered = False

        # In progress transfers.
        # [req_id -> list[handle]]
        self._recving_metadata: dict[ReqId, ReqMeta] = {}
        self._recving_transfers = defaultdict[ReqId, list[TransferHandle]](list)
        # Track the expiration time of requests that are waiting to be sent.
        self._reqs_to_send: dict[ReqId, float] = {}
        # Replicated-KV PCP ranks > 0 never transfer; requests they are asked
        # to send are reported finished immediately (see get_finished).
        self._replicated_pcp_done_sending: set[ReqId] = set()
        # Requests whose send lease expired, reaped once per step in
        # start_load_kv() and reported by the next get_transfer_results().
        self._expired_send_reqs: set[ReqId] = set()
        # Set of requests that have been part of a batch, regardless of status.
        self._reqs_to_process: set[ReqId] = set()

        # Invalid blocks from failed NIXL operations (thread-safe queue of block ids)
        self._invalid_block_ids: queue.Queue[set[int]] = queue.Queue()
        # requests that skipped transfer (handshake or transfer failures)
        # Uses Queue for thread-safe cross-thread coordination with the
        # background handshake thread, matching the _ready_requests pattern.
        self._failed_recv_reqs: queue.Queue[ReqId] = queue.Queue()
        self._recv_failures: set[ReqId] = set()
        # [KV-harden] begin: bounded wait for remote KV (k31_harden.py).
        push = self._TRANSFER_MODE == "push"
        self._k31h_wd = k31_harden.RecvWatchdog(
            timeout_s=k31_harden.recv_wait_timeout_s(push),
            quarantine_s=k31_harden.push_quarantine_s(kv_lease_duration)
            if push
            else 0.0,
        )
        self._k31h_stats = k31_harden.StatsLogger()
        # [KV-harden] end
        self._pending_recv_notifs: dict[ReqId, list[tuple[str, bytes]]] = {}

        gather_config = DcpGatherConfig.from_kv_transfer_config(
            vllm_config.kv_transfer_config
        )
        # Unset: on where nothing else pairs, a hybrid (Mamba) DCP decode that
        # pulls (other hybrid transfers need matching DCP sizes).
        # A DCP pair-exchange decoder (dcp_pair_exchange.py) pairs non-DCP
        # hybrid prefills itself: the gather stays off unless forced on.
        pair_mode = (
            self.kv_transfer_config.get_from_extra_config("dcp_pair_exchange", False)
            is True
            and not self.kv_transfer_config.is_kv_producer
        )
        gather_enabled = (
            gather_config.enabled
            if gather_config.enabled is not None
            else self._has_mamba
            and self.dcp_size > 1
            and self._TRANSFER_MODE == "pull"
            and not pair_mode
        )
        if gather_enabled:
            self._dcp_gather = DcpGather(self, gather_config)

        # Handshake metadata of this worker for NIXL transfers.
        self.xfer_handshake_metadata: NixlHandshakePayload | None = None
        # Background thread for initializing new NIXL handshakes.
        self._handshake_initiation_executor = ThreadPoolExecutor(
            # NIXL is not guaranteed to be thread-safe, limit 1 worker.
            max_workers=1,
            thread_name_prefix="vllm-nixl-handshake-initiator",
        )
        self._ready_requests = queue.Queue[tuple[ReqId, ReqMeta]]()
        self._handshake_futures: dict[
            EngineId, Future[tuple[dict[tuple[int, int], str], float]]
        ] = {}
        # Registration generation of each remote engine's loaded agent.
        self._remote_registration_generations: dict[EngineId, int] = {}
        # Protects _handshake_futures and _remote_agents.
        self._handshake_lock = threading.RLock()

        # TTL-based eviction of stale remote engine state.
        self._engine_last_active: dict[EngineId, float] = {}
        self._engine_ttl: float = vllm_config.kv_transfer_config.get_from_extra_config(
            "engine_ttl", 3600.0
        )
        # Map of pull peer (host, port) -> engine_id currently serving it.
        self._engine_by_address: dict[tuple[str, int], EngineId] = {}

        self.model_config = vllm_config.model_config

        self.use_mla = self.model_config.use_mla

        # Get the attention backend from the first layer
        # NOTE (NickLucche) models with multiple backends are not supported yet
        self.attn_backends = get_current_attn_backends(vllm_config)
        self.backend_name = self.attn_backends[0].get_name()

        self.kv_cache_layout = (
            vllm_config.cache_config.get_resolved_kv_cache_layout().name
        )
        self.host_buffer_kv_cache_layout = self.kv_cache_layout
        logger.info(
            "Detected attention backend(s) %s",
            [backend.get_name() for backend in self.attn_backends],
        )
        logger.info("Detected kv cache layout %s", self.kv_cache_layout)

        # lazy initialized in register_kv_caches
        self.compat_hash: str | None = None
        self.transfer_topo: TransferTopology | None = None

        # With heterogeneous TP (or DCP), P must wait for all assigned D
        # workers to finish reading before safely freeing the blocks.
        self.consumer_notification_counts_by_req = defaultdict[ReqId, int](int)
        self.expected_consumer_notifications_by_req: dict[ReqId, int] = {}
        self.xfer_stats = NixlKVConnectorStats()

        self._physical_blocks_per_logical_kv_block = 1
        self._sync_block_size_with_kernel()

        self._group_spec_types = tuple(
            get_representative_spec_type(g) for g in global_transfer_groups
        )
        # MLA drafts running at DCP=1 under a DCP target: a DCP peer holds
        # them in full on every rank.
        self._dcp_replicated_groups = get_dcp_replicated_group_ids(
            global_transfer_groups
        )
        # Per-region MLA flag, 1:1 with block_len_per_layer. True -> REPLICATE
        # (MLA), False -> SPLIT (head-sharded full-attn). Mixed only for models
        # combining both (e.g. GQA main + MLA Eagle-3 draft).
        self._region_is_mla = list[bool]()
        self._head_sharded_draft_regions = set[int]()
        self._ssm_region_indices = list[int]()
        # Per transfer group, the regions holding its layers (None: all). Tracked
        # explicitly because aliased layers share a region keyed by address, so
        # e.g. a scratch page lands in the region of the page it overlays.
        self._group_region_indices = list[list[int] | None]()
        self._ple_region_index: int | None = None
        # Whether NIXL pages cut through tokens of padded kernel rows.
        # TODO: remove once the drafter has its own KV cache pool (#64611).
        self._splits_padded_kernel_rows = False
        # Page length of the PLE short-conv state; its region may be shared with
        # pages of a different (smaller) size, so it cannot use the region's.
        self._ple_block_len: int | None = None

        # Enable different block lengths for different layers *only* when MLA is used.
        # This is not used for SSM layers, which use the counterpart `mamba_ssm_size`.
        self.block_len_per_layer = list[int]()

        # Per-region block stride in bytes. Taken from the registered tensor's
        # stride(0) so it stays correct under layouts that interleave layers
        # within a block (BLHNC/BHLNC), where stride > block_len.
        self.block_stride_per_layer = list[int]()

        # Block-outermost layouts (BLHNC/BHLNC) pack every layer's page into one
        # block row of a shared allocation.
        self._has_packed_cache = KVCacheLayout[self.kv_cache_layout].is_block_outermost
        if (
            self._TRANSFER_MODE == "pull"
            and self.pp_size > 1
            and self._has_packed_cache
            and not self._pull_pp_producer
        ):
            raise NotImplementedError(
                "NixlConnector (pull) does not support PP with packed KV cache layout "
                f"{self.kv_cache_layout}. Use a supported non-packed layout; "
                "NixlPushConnector has separate packed PP restrictions."
            )
        # The layers of each region, which pair regions with a peer's.
        self.region_members = []
        self._regions_by_layer = {}
        self._packed_member_layouts: dict[str, tuple[int, int]] = {}
        # Per-engine TP mappings. Generated during handshake.
        self.tp_mappings: dict[EngineId, TPMapping] = {}
        # GQA draft under an MLA target: its SPLIT regions use a draft TP mapping.
        self._head_sharded_draft_kv_heads = self._resolve_head_sharded_draft_kv_heads()
        self.draft_tp_mappings: dict[EngineId, TPMapping] = {}

        self.enforce_compat_hash = self.kv_transfer_config.get_from_extra_config(
            "enforce_handshake_compat", True
        )
        self._init_dcp_pair_exchange()

    def _init_dcp_pair_exchange(self) -> None:
        """Decoder opt-in (kv_connector_extra_config): pull at DCP interleave 1
        from peers with this DCP size over a power of two, partner ranks
        rewriting each pull's blocks after the reads (dcp_pair_exchange.py).

        - `dcp_pair_exchange` (JSON bool, default false). Kept raw so that a
          truthy non-boolean fails the startup checks.
        - `dcp_pair_exchange_transport`: when omitted, try a cross-host
          gather on qualified DCP8 layouts, otherwise NCCL. Explicit "nccl"
          always uses NCCL. This setting only changes how partners swap
          rows, see `DCP_PAIR_EXCHANGE_TRANSPORTS`.
        - `dcp_pair_exchange_chunk_units` (default 4): units per swap round.
        """
        get = self.kv_transfer_config.get_from_extra_config
        self._dcp_pair_exchange = get("dcp_pair_exchange", False)
        self._sub_block_peers = {}
        # Head-sharded DCP-1 draft from a sub-block peer (port of VR 8f397367b8's
        # draft-head reads): per local draft head one local and, per remote
        # rank, one remote dlist; per-region desc offsets of both sides; the
        # peer's advertised per-region page lengths (before the sub-block view).
        self._draft_head_dst_handles: dict[EngineId, dict[int, list[int]]] = {}
        self._draft_head_src_handles: list[int] = []
        self._draft_head_region_offsets: list[int] = []
        self._draft_head_dst_region_offsets: dict[EngineId, list[int]] = {}
        # Keyed by (engine, PP stage): each stage advertises its own pages.
        self._remote_sub_block_pages: dict[tuple[EngineId, int], list[int]] = {}
        # Sub-block factor per (engine, stage), and the stage holding a
        # sub-block peer's head-sharded draft.
        self._stage_sub_blocks: dict[EngineId, dict[int, int]] = {}
        self._draft_head_stage: dict[EngineId, int] = {}
        if self._dcp_pair_exchange and self.kv_transfer_config.is_kv_producer:
            # Its scheduler ignores the flag too, so it emits no pair units.
            logger.warning(
                "NIXL dcp_pair_exchange is a decoder (kv_consumer) option: this "
                "%s instance ignores it and builds no pair exchanger.",
                self.kv_transfer_config.kv_role,
            )
            self._dcp_pair_exchange = False
        if not self._dcp_pair_exchange:
            return
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            dcp_pair_exchange,
        )

        missing = object()
        transport = get("dcp_pair_exchange_transport", missing)
        self._dcp_pair_automatic = transport is missing
        self._dcp_pair_transport = dcp_pair_exchange.resolve_transport(
            dcp_pair_exchange.DEFAULT_DCP_PAIR_EXCHANGE_TRANSPORT
            if self._dcp_pair_automatic
            else transport
        )
        chunk_units = get("dcp_pair_exchange_chunk_units", 4)
        if type(chunk_units) is not int or chunk_units < 1:
            raise ValueError(
                "NIXL dcp_pair_exchange_chunk_units must be a positive integer, "
                f"got {chunk_units!r}."
            )
        self._dcp_pair_chunk_units = chunk_units
        self._validate_dcp_pair_exchange_config()

    def _validate_dcp_pair_exchange_config(self) -> None:
        """Startup checks for the decoder side of the DCP pair exchange."""
        interleave = self.vllm_config.parallel_config.cp_kv_cache_interleave_size
        problems = []
        if self._dcp_pair_exchange is not True:
            problems.append(
                f"the flag must be a JSON boolean, got {self._dcp_pair_exchange!r}"
            )
        if interleave != 1:
            problems.append(
                f"cp_kv_cache_interleave_size is {interleave}; pass "
                "--cp-kv-cache-interleave-size 1 explicitly"
            )
        if (self.dcp_size, self.pcp_size, self.pp_size) != (self.world_size, 1, 1):
            problems.append(
                f"DCP must equal TP with PCP 1 and PP 1 (TP {self.world_size}, "
                f"DCP {self.dcp_size}, PCP {self.pcp_size}, PP {self.pp_size})"
            )
        if self._TRANSFER_MODE != "pull":
            problems.append("NixlPullConnector is required")
        if self.use_host_buffer or self.vllm_config.model_config.enable_sleep_mode:
            problems.append("host transfer buffers and sleep mode are unsupported")
        if self._physical_blocks_per_logical_kv_block != 1:
            problems.append(
                "the kernel block must equal the KV cache block ("
                f"{self._physical_blocks_per_logical_kv_block} kernel blocks per "
                "block)"
            )
        config = self.kv_cache_config
        if config.transfer_group_ids != tuple(range(len(config.kv_cache_groups))):
            problems.append("every KV cache group must be a transfer group")
        # A head-sharded draft at DCP 1 holds every token on every rank: it is
        # pulled whole from the rank owning its heads, not pair-exchanged.
        replicated = [
            name
            for name, spec in self._layer_specs.items()
            if isinstance(spec, AttentionSpec)
            and not spec.dcp_sharded
            and not self._is_dcp_replicated_draft_layer(name, spec)
        ]
        if replicated:
            problems.append(
                "every attention layer but a head-sharded draft's must be "
                f"DCP-sharded ({len(replicated)} are not, e.g. {replicated[0]})"
            )
        if problems:
            raise ValueError("NIXL dcp_pair_exchange: " + "; ".join(problems) + ".")

    def _validate_remote_parallel_config(
        self, agent_metadata: NixlAgentMetadata
    ) -> None:
        local_pcp_size = self.pcp_size
        local_dcp_size = self.dcp_size
        remote_pcp_size = agent_metadata.pcp_size
        remote_dcp_size = agent_metadata.dcp_size
        if remote_pcp_size > 1 and remote_dcp_size not in (1, remote_pcp_size):
            raise NotImplementedError(
                "Remote NixlConnector PCP+DCP does not span the full PCP group. "
                f"Remote PCP/DCP={remote_pcp_size}/{remote_dcp_size}."
            )
        if (local_pcp_size > 1 and local_dcp_size == 1 and remote_dcp_size > 1) or (
            remote_pcp_size > 1 and remote_dcp_size == 1 and local_dcp_size > 1
        ):
            raise NotImplementedError(
                "Replicated PCP cannot be paired with a DCP-sharded NIXL peer. "
                f"Local PCP/DCP={local_pcp_size}/{local_dcp_size}; "
                f"remote PCP/DCP={remote_pcp_size}/{remote_dcp_size}."
            )
        # A pair-mode decoder: two DCP-sharded sides lay tokens out by the same
        # interleave or not at all; a side with DCP 1 never resolves its
        # interleave, nor depends on it. Peers with different DCP sizes are
        # checked further in _hetero_dcp_interleave_problem.
        if (
            self._dcp_pair_exchange is not True
            or local_dcp_size == 1
            or remote_dcp_size == 1
        ):
            return
        local_interleave = self.vllm_config.parallel_config.cp_kv_cache_interleave_size
        remote_interleave = agent_metadata.cp_kv_cache_interleave_size
        if remote_interleave != local_interleave:
            raise NixlPeerConfigMismatch(
                "NIXL DCP peers must use the same cp_kv_cache_interleave_size, "
                "as it determines how tokens are laid out in transferred blocks. "
                f"Local: DCP {local_dcp_size}, interleave {local_interleave}; "
                f"remote engine {agent_metadata.engine_id}: DCP {remote_dcp_size}, "
                f"interleave {_describe_interleave(remote_interleave)}. Set the "
                "same --cp-kv-cache-interleave-size on both instances."
            )

    def _sync_block_size_with_kernel(self) -> None:
        backends, specs, layer_names = get_current_attn_backends_and_specs(
            self.vllm_config, self.kv_cache_config, self.attn_backends
        )
        kernel_block_size = select_common_block_size(
            self.block_size, backends, specs, layer_names
        )
        check_compressed_kernel_split(
            self.vllm_config, self.kv_cache_config, kernel_block_size
        )
        # Number of blocks not accounting for kernel block mismatches
        self._logical_num_blocks = self.num_blocks
        if self.block_size != kernel_block_size:
            logger.info_once(
                "User-specified logical block size (%s) does not match"
                " physical kernel block size (%s). Using the latter.",
                self.block_size,
                kernel_block_size,
            )
            assert self.block_size > kernel_block_size
            self._physical_blocks_per_logical_kv_block = (
                self.block_size // kernel_block_size
            )
            self.block_size = kernel_block_size
            self.num_blocks *= self._physical_blocks_per_logical_kv_block

    def _validate_csa_linear_tp_layout(self, remote_tp_size: int) -> None:
        """Reject P/D pairs whose main-KV pages have different head layouts.

        A rank at TP < total KV heads holds several heads per page, while a
        rank at TP >= total KV heads holds exactly one (replicated beyond
        that). CSA-linear pages are shared tensors that transfer as whole
        block units, so endpoints on opposite sides of that boundary lay
        them out differently and cannot exchange them.
        """
        assert self.transfer_topo is not None
        total_kv_heads = self.transfer_topo.total_num_kv_heads
        if (self.world_size < total_kv_heads) != (remote_tp_size < total_kv_heads):
            raise ValueError(
                "CSA-linear NIXL requires both endpoints on the same side of "
                f"the KV-head sharding boundary ({total_kv_heads} KV heads): "
                f"got local TP {self.world_size}, remote TP {remote_tp_size}."
            )

    def _nixl_handshake(
        self,
        host: str,
        port: int,
        remote_tp_size: int,
        expected_engine_id: str,
        remote_dcp_size: int = 1,
        remote_pp_size: int = 1,
        notif_agents_only: bool = False,
    ) -> tuple[dict[tuple[int, int], str], float]:
        """Do a NIXL handshake with a remote instance."""
        if self._is_csa_linear:
            self._validate_csa_linear_tp_layout(remote_tp_size)

        # the first time we connect to a remote agent.
        # be careful, the handshake happens in a background thread.
        # it does not have an active cuda context until any cuda runtime
        # call is made. when UCX fails to find a valid cuda context, it will
        # disable any cuda ipc communication, essentially disabling any NVLink
        # communication.
        # when we are using device buffers, we need to set the device
        # explicitly to make sure the handshake background thread has a valid
        # cuda context.
        if not self.use_host_buffer:
            current_platform.set_device(self.device_id)

        # When target instance TP > local TP, we need to perform multiple
        # handshakes. Do it in a single background job for simplicity.
        # Regardless, only handshake with the remote TP rank(s) that current
        # local rank will read from. Note that With homogeneous TP,
        # this happens to be the same single rank_i.
        assert self.transfer_topo is not None
        p_remote_ranks = self.transfer_topo.handshake_target_ranks(
            remote_tp_size, remote_dcp_size
        )
        remote_pp_ranks, remote_pp_size = self._remote_pp_stages(remote_pp_size)
        if self._head_sharded_draft_groups:
            # A head-sharded draft reads from its heads' owners, whatever the
            # target's (DCP) sources.
            assert self._head_sharded_draft_kv_heads is not None
            p_remote_ranks = sorted(
                set(p_remote_ranks)
                | set(
                    head_sharded_source_ranks(
                        self.transfer_topo,
                        remote_tp_size,
                        self._head_sharded_draft_kv_heads,
                    )
                )
            )
        remote_rank_to_agent_name: dict[tuple[int, int], str] = {}
        path = make_zmq_path("tcp", host, port)
        # Clock offset to the peer, estimated from the handshake round-trip.
        # Keep the lowest-RTT sample: hop cost is ~uniform across ranks, so a
        # higher RTT is just noise that skews the midpoint estimate.
        best_rtt = float("inf")
        best_offset: float | None = None

        with zmq_ctx(zmq.REQ, path) as sock:
            for remote_pp_rank, remote_rank in itertools.product(
                remote_pp_ranks, p_remote_ranks
            ):
                logger.debug(
                    "Querying metadata on path: %s at remote pp rank %s, tp rank %s",
                    path,
                    remote_pp_rank,
                    remote_rank,
                )

                # Send query for the request.
                msg = msgspec.msgpack.encode(
                    (GET_META_MSG, remote_pp_rank, remote_rank)
                )
                # Set receive timeout to 5 seconds to avoid hanging on dead server
                sock.setsockopt(zmq.RCVTIMEO, 5000)  # milliseconds
                start_time = time.perf_counter()
                sock.send(msg)
                reply_parts = sock.recv_multipart()
                recv_time = time.perf_counter()
                assert len(reply_parts) == 2
                handshake_bytes = reply_parts[0]

                remote_perf = msgspec.msgpack.decode(reply_parts[1])
                rtt = recv_time - start_time
                if rtt < best_rtt:
                    best_rtt = rtt
                    best_offset = remote_perf - (start_time + recv_time) / 2

                # Decode handshake payload to get compatibility hash
                handshake_decoder = msgspec.msgpack.Decoder(NixlHandshakePayload)
                try:
                    handshake_payload = handshake_decoder.decode(handshake_bytes)
                except (msgspec.DecodeError, msgspec.ValidationError) as e:
                    raise RuntimeError(
                        f"Failed to decode NixlHandshakePayload. This likely indicates "
                        f"an incompatibility between connector version. Error: {e}"
                    ) from e

                got_metadata_time = time.perf_counter()
                logger.debug(
                    "NIXL handshake: get metadata took: %s",
                    got_metadata_time - start_time,
                )

                # Check compatibility hash BEFORE decoding agent metadata
                assert self.compat_hash is not None
                if (
                    self.enforce_compat_hash
                    and handshake_payload.compatibility_hash != self.compat_hash
                ):
                    local_factors = get_nixl_compatibility_factors(
                        self.vllm_config,
                        self._compat_backend_name(),
                        transfer_mode=self._TRANSFER_MODE,
                    )
                    raise RuntimeError(
                        f"NIXL compatibility hash mismatch. "
                        f"Local: {self.compat_hash}, "
                        f"Remote: {handshake_payload.compatibility_hash}. "
                        f"Local factors: {local_factors}. "
                        f"Compare with the remote factors logged at DEBUG. "
                        f"Disable this check using "
                        f'--kv-transfer-config \'{{"kv_connector_extra_config": '
                        f'{{"enforce_handshake_compat": false}}}}\''
                    )

                logger.info(
                    "NIXL compatibility check passed (hash: %s)",
                    handshake_payload.compatibility_hash,
                )

                # Decode agent metadata
                metadata_decoder = msgspec.msgpack.Decoder(NixlAgentMetadata)
                try:
                    metadata = metadata_decoder.decode(
                        handshake_payload.agent_metadata_bytes
                    )
                except (msgspec.DecodeError, msgspec.ValidationError) as e:
                    # This should not happen if hash matched
                    raise RuntimeError(
                        f"Failed to decode NixlAgentMetadata. Error: {e}"
                    ) from e

                self._validate_remote_parallel_config(metadata)

                # Ensure engine id matches.
                if metadata.engine_id != expected_engine_id:
                    raise RuntimeError(
                        f"Remote NIXL agent engine ID mismatch. "
                        f"Expected {expected_engine_id},"
                        f"received {metadata.engine_id}."
                    )

                # Register Remote agent.
                if notif_agents_only:
                    remote_agent_name = self._add_notif_only_remote_agent(
                        metadata, remote_tp_size, metadata.dcp_size
                    )
                else:
                    remote_agent_name = self.add_remote_agent(
                        metadata,
                        remote_rank,
                        remote_tp_size,
                        metadata.dcp_size,
                        remote_pp_rank=remote_pp_rank,
                        remote_pp_size=remote_pp_size,
                    )
                setup_agent_time = time.perf_counter()
                logger.debug(
                    "NIXL handshake: add agent took: %s (notif_agents_only=%s)",
                    setup_agent_time - got_metadata_time,
                    notif_agents_only,
                )
                remote_ranks = (remote_pp_rank, remote_rank)
                remote_rank_to_agent_name[remote_ranks] = remote_agent_name

        assert best_offset is not None
        return remote_rank_to_agent_name, best_offset

    def _remote_pp_stages(self, remote_pp_size: int) -> tuple[Sequence[int], int]:
        """The remote PP ranks to handshake with, and the PP size they act as.

        Equal PP sizes pair stage to stage: the remote stage of this rank holds
        the same layers and acts as a PP=1 peer.
        """
        if remote_pp_size == self.pp_size > 1:
            return [self.pp_rank], 1
        return range(remote_pp_size), remote_pp_size

    def _add_notif_only_remote_agent(
        self, metadata: NixlAgentMetadata, remote_tp_size: int, remote_dcp_size: int = 1
    ) -> str:
        """Load a remote agent for notifs only on the push-mode decode side.

        Skips descriptor setup but records engine info for block accounting.
        """
        assert self.transfer_topo is not None
        self.transfer_topo.register_remote_engine(
            metadata.engine_id,
            EngineTransferInfo(
                remote_tp_size=remote_tp_size,
                remote_block_size=metadata.block_size,
                remote_block_len=metadata.block_lens[0],
                remote_physical_blocks_per_logical=(
                    metadata.physical_blocks_per_logical_kv_block
                ),
                remote_dcp_size=remote_dcp_size,
            ),
        )
        return self.nixl_wrapper.add_remote_agent(metadata.agent_metadata)

    def initialize_host_xfer_buffer(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """Initialize transfer buffer in CPU mem for accelerators
        NOT directly supported by NIXL (e.g., tpu)
        """
        xfer_buffers: dict[str, torch.Tensor] = {}
        try:
            for layer_name, kv_cache in kv_caches.items():
                kv_shape = kv_cache.shape
                kv_dtype = kv_cache.dtype
                permute_shape = False
                inv_order = (0, 2, 1, 3)
                if not self.use_mla:
                    assert kv_cache.ndim == 4

                    if self.kv_cache_layout == "LBNHC":
                        if self.kv_transfer_config.enable_permute_local_kv:
                            logger.info_once(
                                "'enable_permute_local_kv' flag is enabled while "
                                "device KV Layout is LBNHC. Init host buffer with"
                                " LBHNC to better support Decode/Prefill TP_ratio > 1."
                            )
                            # Since LBNHC will not support Decode/Prefill TP_ratio > 1,
                            # we can leverage host_buffer for permute.
                            self.host_buffer_kv_cache_layout = "LBHNC"
                        else:
                            # Packed KV layout is logical (B, H, N, 2*D). Allocate
                            # (B, N, H, 2*D) and view it as logical (B, H, N, 2*D)
                            # so raw NIXL transfers see NHD physical strides.
                            kv_shape = tuple(kv_shape[i] for i in inv_order)
                            permute_shape = True

                xfer_buffers[layer_name] = torch.empty(
                    kv_shape, dtype=kv_dtype, device="cpu"
                )
                if permute_shape:
                    xfer_buffers[layer_name] = xfer_buffers[layer_name].permute(
                        inv_order
                    )
        except MemoryError as e:
            logger.error("NIXLConnectorWorker gets %s.", e)
            raise

        self.host_xfer_buffers = xfer_buffers

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp):
        """Assign copy (d2h, h2d) operations when host buffer is used."""
        # Set a no-op if the host buffer is not cpu.
        if self.kv_buffer_device != "cpu":
            return
        # Set a no-op if self.device_type is 'cpu'.
        if self.device_type == "cpu":
            return
        assert self.use_host_buffer
        self.copy_blocks = copy_operation

    def _log_failure(
        self,
        failure_type: str,
        req_id: str | None,
        msg: str = "",
        error: BaseException | None = None,
        meta: ReqMeta | None = None,
        **extra_context,
    ):
        """Log transfer failure with structured context for easier debugging."""
        context: dict[str, Any] = {
            "failure_type": failure_type,
            "request_id": req_id,
            "engine_id": self.engine_id,
        }
        if meta is None and req_id is not None:
            # Try to get metadata from in progress transfers when not provided
            meta = self._recving_metadata.get(req_id)

        if meta and meta.remote:
            context.update(
                {
                    "remote_engine_id": meta.remote.engine_id,
                    "remote_request_id": meta.remote.request_id,
                    "remote_host": meta.remote.host,
                    "remote_port": meta.remote.port,
                    "num_local_blocks": sum(
                        len(group) for group in meta.local_block_ids
                    ),
                    "num_remote_blocks": sum(
                        len(group) for group in meta.remote.block_ids
                    ),
                    "local_block_ids_sample": meta.local_block_ids[0][:10]
                    if meta.local_block_ids
                    else [],
                }
            )

        context.update(extra_context)
        if msg:
            failure_type = f"{failure_type}. {msg}"

        logger.error(
            "NIXL transfer failure: %s | Context: %s",
            failure_type,
            context,
            exc_info=error is not None,
            stacklevel=2,
        )

    def _ensure_handshake(
        self,
        engine_id: EngineId,
        host: str,
        port: int,
        tp_size: int,
        dcp_size: int = 1,
        pp_size: int = 1,
        notif_agents_only: bool = False,
        registration_generation: int = 0,
    ) -> Future[tuple[dict[tuple[int, int], str], float]] | None:
        """Ensure a handshake is in-flight (or already done) for *engine_id*.

        Returns the `Future` if a handshake is pending (or was just
        started), or `None` if the handshake already completed
        successfully.  Callers can attach per-request callbacks to the
        returned future.
        Failures to handshake are logged and the request is marked as failed.
        """
        self._evict_stale_engines()
        with self._handshake_lock:
            if engine_id in self._remote_agents:
                return None
            fut = self._handshake_futures.get(engine_id)
            if fut is not None:
                return fut
            # The metadata fetched from here on is at least this new, so the
            # first read of this generation need not release the agent and
            # handshake again. NIXL >= 1.6 force-closes a released connection
            # without telling the peer, which breaks the next one.
            if registration_generation > self._remote_registration_generations.get(
                engine_id, 0
            ):
                self._remote_registration_generations[engine_id] = (
                    registration_generation
                )
            fut = self._handshake_initiation_executor.submit(
                self._nixl_handshake,
                host,
                port,
                tp_size,
                engine_id,
                dcp_size,
                pp_size,
                notif_agents_only,
            )
            self._handshake_futures[engine_id] = fut

            def done_callback(
                f: Future[tuple[dict[tuple[int, int], str], float]],
                eid=engine_id,
            ):
                with self._handshake_lock:
                    del self._handshake_futures[eid]
                    try:
                        remote_agents, clock_offset = f.result()
                        self._remote_agents[eid] = remote_agents
                        self._engine_clock_offset[eid] = clock_offset
                        # Exported lease deadlines are rebased with this offset.
                        logger.info(
                            "NIXL clock offset to engine %s: %.3fs (remote minus local "
                            "CLOCK_MONOTONIC; differs by host uptime, so large values "
                            "are expected across hosts)",
                            eid,
                            clock_offset,
                        )
                        self._engine_last_active[eid] = time.perf_counter()
                        self._track_remote_engine_replacement(eid, host, port)
                    except Exception as e:
                        if (
                            isinstance(e, NixlPeerConfigMismatch)
                            and self._peer_config_mismatch is None
                        ):
                            # Raised on the main thread by the next
                            # get_transfer_results / start_load_kv.
                            self._peer_config_mismatch = e
                        self._log_failure(
                            failure_type="handshake_setup_failed",
                            req_id=None,
                            error=e,
                            remote_engine_id=eid,
                        )
                        # Count once per handshake, regardless of waiting requests.
                        self.xfer_stats.record_failed_handshake()

            fut.add_done_callback(done_callback)
            return fut

    def _background_nixl_handshake(
        self, req_id: str, remote_engine_id: EngineId, meta: ReqMeta
    ):
        # Do NIXL handshake in background and add to _ready_requests when done.
        assert meta.remote is not None
        fut = self._ensure_handshake(
            remote_engine_id,
            meta.remote.host,
            meta.remote.port,
            meta.tp_size,
            meta.dcp_size,
            meta.pp_size,
        )
        if fut is None:
            # Already handshaked — only happens if caller does not pre-check.
            self._ready_requests.put((req_id, meta))
            return

        # Check handshake success before proceeding with request.
        def request_ready(f: Future[Any], entry=(req_id, meta)):
            try:
                f.result()
                self._ready_requests.put(entry)
            except NixlPeerConfigMismatch:
                # _ensure_handshake's callback records it (possibly after this
                # one runs); the main thread raises it instead of recomputing.
                pass
            except Exception as e:
                self._log_failure(
                    failure_type="handshake_failed",
                    req_id=req_id,
                    error=e,
                    meta=meta,
                )
                self._failed_recv_reqs.put(req_id)

        fut.add_done_callback(request_ready)

    def register_kv_caches(self, kv_caches: KVCacheViews):
        """Register the KV Cache data in nixl."""
        # A PP push stage's packed rows hold other layers than the consumer's,
        # so it registers each layer's page as a region of its own.
        split_packed_rows = (
            self._has_packed_cache
            and self._supports_pp_hma
            and self.pp_size > 1
            and not self._has_mamba
        )
        self.transfer_topo = TransferTopology(
            tp_rank=self.transfer_tp_rank,
            tp_size=self.transfer_tp_size,
            block_size=self.block_size,
            engine_id=self.engine_id,
            is_mla=self.use_mla,
            total_num_kv_heads=1
            if self.use_mla
            else self.model_config.get_total_num_kv_heads(),
            attn_backends=self.attn_backends,
            dcp_size=self.dcp_size,
            # SSM States come in tuples (ssm, conv)
            tensor_shape=next(iter(kv_caches.values())).shape
            if not self._has_mamba
            else None,
            is_mamba=self._has_mamba,
        )
        self.compat_hash = compute_nixl_compatibility_hash(
            self.vllm_config,
            self._compat_backend_name(),
            transfer_mode=self._TRANSFER_MODE,
        )

        if self._is_csa_linear and self.use_host_buffer:
            raise NotImplementedError(
                "NIXL host staging does not preserve CSA-linear shared tensors."
            )
        if self.use_host_buffer and any(
            getattr(group, "blocks_per_pool_block", 1) > 1
            for group in self.kv_cache_config.transfer_groups
        ):
            # Host staging copies every block ID through every layer, so block
            # IDs must be unique across groups, which slot IDs are not.
            raise NotImplementedError(
                "NIXL host staging does not support KV cache groups packed as "
                "slots of the pool blocks (--enable-kv-slot-packing)."
            )

        if self.use_host_buffer:
            self.initialize_host_xfer_buffer(kv_caches=kv_caches)
            assert len(self.host_xfer_buffers) == len(kv_caches), (
                f"host_buffer: {len(self.host_xfer_buffers)}, "
                f"kv_caches: {len(kv_caches)}"
            )
            xfer_buffers = self.host_xfer_buffers
        else:
            xfer_buffers = kv_caches
            assert not self.host_xfer_buffers, (
                "host_xfer_buffer should not be initialized when "
                f"kv_buffer_device is {self.kv_buffer_device}"
            )

        logger.info(
            "Registering KV_Caches. use_mla: %s, kv_buffer_device: %s, "
            "use_host_buffer: %s",
            self.use_mla,
            self.kv_buffer_device,
            self.use_host_buffer,
        )

        registration_ranges: dict[tuple[int, str], tuple[int, int, int]] = {}
        region_mem_types: list[str] = []
        region_dcp_sharded: list[bool] = []
        seen_base_addresses: list[int] = []
        seen_region_keys: list[tuple[int, int, int]] = []
        # Per region, the blocks of its group one pool block holds.
        region_blocks_per_pool_block: list[int] = []
        self._ssm_region_indices = []
        region_groups: list[set[int]] = []
        self._ple_block_len = None
        self._splits_padded_kernel_rows = False
        self._ple_region_index = None

        # A shared packed row may transfer whole only if every page in it is
        # replicated across TP ranks: MLA without SSM state. Head-sharded
        # attention or SSM state (e.g. Qwen3.8-Flash-Next) must stay split.
        replicated_shared_storage = (
            _share_storage_and_block_stride(list(xfer_buffers.values()))
            and self.use_mla
            and not self._has_mamba
        )
        if split_packed_rows and any(
            not isinstance(spec, MLAAttentionSpec)
            for spec in self._layer_specs.values()
        ):
            raise NotImplementedError("PP push with packed KV caches requires MLA")

        region_layers: list[list[str]] = []
        packed_member_layouts: dict[str, tuple[int, int]] = {}

        # K and V are packed into the content dim, so each attention layer is a
        # single NIXL region whose block transfers as one unit. Mamba layers instead
        # register separate conv/ssm sub-regions (see `_build_mamba_local`).
        # P and D may allocate equivalent transferable layers in different
        # cache-group orders. Keep their region lists aligned without putting
        # layers.10 before layers.2, which would break PP region slicing.
        layer_names = (
            xfer_buffers
            if self._is_csa_linear
            else sorted(
                xfer_buffers,
                key=_region_sort_key,
            )
        )
        for layer_name in layer_names:
            cache = xfer_buffers[layer_name]
            # NOTE (NickLucche) Hybrid SSM mamba/FA physical page_size may differ when
            # kernel requires a specific block size. This leads to SSM and FA layers
            # having different num_blocks.
            # `_physical_blocks_per_logical_kv_block` ratio is used to adjust for this.
            layer_spec = self._layer_specs.get(layer_name)
            if layer_spec is None:
                logger.debug(
                    "Skipping layer %s as no KVCache spec is present. "
                    "This is likely because the layer is sharing its KV cache",
                    layer_name,
                )
                continue
            group_index = self.kv_cache_config.transfer_group_index_by_layer[layer_name]
            # `layer_spec.page_size_bytes` only accounts for logical page_size, that is
            # the page_size assuming constant `self._logical_num_blocks`.
            physical_page_size = (
                layer_spec.page_size_bytes
                if isinstance(layer_spec, MambaSpec)
                else layer_spec.page_size_bytes
                // self._physical_blocks_per_logical_kv_block
            )
            group = self.kv_cache_config.transfer_groups[group_index]
            if group.host_resident:
                logical_num_blocks = self.kv_cache_config.hisparse_host_num_blocks
                assert logical_num_blocks is not None
            else:
                # A group packed as slots of the pool blocks has as many blocks
                # as slots, its block IDs being slot IDs (KVCacheConfig
                # .num_blocks_of). Other groups: one block per pool block.
                logical_num_blocks = (
                    self.kv_cache_config.num_blocks * getattr(group, "blocks_per_pool_block", 1)
                )
            group_id = group_index
            num_blocks = (
                logical_num_blocks
                if isinstance(layer_spec, MambaSpec)
                else logical_num_blocks * self._physical_blocks_per_logical_kv_block
            )
            is_mla_region = isinstance(layer_spec, MLAAttentionSpec)
            logger.debug(
                "Registering layer %s with cache shape: %s", layer_name, cache.shape
            )
            storage = cache.untyped_storage()
            storage_addr = storage.data_ptr()
            is_host_resident = group.host_resident
            if cache.device.type == "cpu":
                mem_type = "DRAM"
                region_device_id = 0
            else:
                mem_type = self.nixl_memory_type
                region_device_id = max(cache.get_device(), 0)
                self.device_id = region_device_id
            if is_host_resident:
                registration_base = cache.data_ptr()
                registration_len = cache.nbytes
            else:
                registration_base = storage_addr
                registration_len = storage.nbytes()
            storage_key = (registration_base, mem_type)
            if storage_key not in registration_ranges:
                registration_ranges[storage_key] = (
                    registration_base,
                    registration_base + registration_len,
                    region_device_id,
                )

            if isinstance(layer_spec, MambaSpec):
                physical_ratio = self._physical_blocks_per_logical_kv_block
                block_len = physical_page_size // physical_ratio
                block_stride = physical_page_size
                if (self._is_csa_linear or self._has_packed_cache) and cache.ndim != 1:
                    # CSA-linear and block-outermost layouts pack several pages
                    # in each block row, so state views advance by the row.
                    block_stride = cache.stride(0) * cache.element_size()
                assert block_stride % physical_ratio == 0
                region_specs = [
                    (cache.data_ptr(), block_len, block_stride // physical_ratio)
                ]
            else:
                if cache.ndim == 1:
                    # Flat byte view: HMA tensors shared between layer types carry
                    # no block dimension, so stride(0) is 1 byte. Blocks abut, so
                    # the stride is the page size.
                    block_stride = physical_page_size
                else:
                    block_stride = cache.stride(0) * cache.element_size()
                # A connector that registers the backing as one memory region
                # may need its length rounded up to a page boundary. Such a tail
                # is shorter than one block, so it cannot make the storage
                # segmented.
                storage_is_block_major = (
                    0 <= registration_len - num_blocks * block_stride < block_stride
                )
                # A view with a contiguous page can own a strided region even
                # when sibling layers share the same backing allocation.
                page_contiguous = (
                    cache.ndim > 1
                    and cache[0].is_contiguous()
                    and cache[0].nbytes == physical_page_size
                )
                # Block-outermost MLA: one block row holds every layer's page.
                packed_mla = (
                    self._has_packed_cache
                    and not self._has_mamba
                    and replicated_shared_storage
                    and storage_is_block_major
                    and is_mla_region
                )
                if not self._has_packed_cache and _splits_kernel_rows(
                    layer_name, cache, num_blocks, physical_page_size
                ):
                    # NIXL pages tile a larger, token-major kernel row densely.
                    row_payload = cache.stride(2) * cache.shape[2]
                    self._splits_padded_kernel_rows |= row_payload != cache.stride(0)
                    region_specs = [
                        (cache.data_ptr(), physical_page_size, physical_page_size)
                    ]
                elif packed_mla and split_packed_rows:
                    # PP>1 prefill stage: register only this layer's page of each row.
                    region_specs = [
                        (cache.data_ptr(), physical_page_size, block_stride)
                    ]
                elif packed_mla and (self.pp_size == 1 or not page_contiguous):
                    # Register whole rows so a block is a single descriptor. Also,
                    # advertise where this layer's page sits so a remote with
                    # LB* can still address it (HiSparse).
                    storage_block_len = block_stride
                    region_specs = [
                        (registration_base, storage_block_len, storage_block_len)
                    ]
                    offset = cache.data_ptr() - storage_addr
                    assert offset >= 0 and offset + physical_page_size <= block_stride
                    packed_member_layouts[layer_name] = (offset, physical_page_size)
                elif storage_is_block_major and (
                    not page_contiguous
                    and (
                        (replicated_shared_storage and is_mla_region)
                        or not self._is_csa_linear
                    )
                ):
                    # TODO(Lucas): handle TP slicing for head-sharded shared
                    # storage; for now restrict to MLA (DSv4) where kv is replicated.
                    # The complete storage row is one block stride. Dividing the
                    # registered length instead would fold the padding tail in.
                    storage_block_len = block_stride
                    region_specs = [
                        (registration_base, storage_block_len, storage_block_len)
                    ]
                elif storage_is_block_major:
                    region_specs = [
                        (cache.data_ptr(), physical_page_size, block_stride)
                    ]
                else:
                    segment_bytes = num_blocks * block_stride
                    # Include every dimension so head-major views retain one
                    # region per head. Round up to the last block to preserve
                    # padding past its payload (e.g. DSA latent + indexer rows).
                    view_bytes = cache.nbytes
                    if cache.ndim > 1:
                        view_span = (
                            sum(
                                (size - 1) * stride
                                for size, stride in zip(cache.shape, cache.stride())
                            )
                            + 1
                        ) * cache.element_size()
                        view_bytes = cdiv(view_span, block_stride) * block_stride
                    if view_bytes % segment_bytes != 0:
                        raise AssertionError(
                            "KV cache view cannot be partitioned into NIXL regions: "
                            f"layer={layer_name}, cache_nbytes={cache.nbytes}, "
                            f"num_blocks={num_blocks}, block_stride={block_stride}, "
                            f"physical_page_size={physical_page_size}, "
                            f"cache_shape={tuple(cache.shape)}, "
                            f"cache_stride={tuple(cache.stride())}"
                        )
                    num_segments = view_bytes // segment_bytes
                    region_block_len = (
                        block_stride if num_segments > 1 else physical_page_size
                    )
                    region_specs = [
                        (
                            cache.data_ptr() + segment_idx * segment_bytes,
                            region_block_len,
                            block_stride,
                        )
                        for segment_idx in range(num_segments)
                    ]

            is_dcp_sharded = (
                isinstance(layer_spec, AttentionSpec) and layer_spec.dcp_sharded
            )
            for base_addr, block_len, block_stride in region_specs:
                # Overlaid groups can page the same bytes with different page
                # sizes (DSv4.1 SWA, indexer and compressor caches), so views at
                # one address share a region only if their block_len matches.
                # Slots packed into the pool blocks start where other groups'
                # pages do, but never share their regions.
                # A packed PP producer keeps one region per layer.
                region_key = (base_addr, block_len, getattr(group, "blocks_per_pool_block", 1))
                if region_key in seen_region_keys and not split_packed_rows:
                    region_index = seen_region_keys.index(region_key)
                    assert region_mem_types[region_index] == mem_type
                    self._region_is_mla[region_index] |= is_mla_region
                    region_dcp_sharded[region_index] |= is_dcp_sharded
                    if is_mla_region:
                        self.block_len_per_layer[region_index] = block_len
                        self.block_stride_per_layer[region_index] = block_stride
                        self.region_num_blocks[region_index] = num_blocks
                    if self.region_group_ids[region_index] != group_id:
                        self.region_group_ids[region_index] = _SHARED_REGION_GROUP_ID
                    region_groups[region_index].add(group_id)
                else:
                    region_index = len(seen_base_addresses)
                    seen_base_addresses.append(base_addr)
                    seen_region_keys.append(region_key)
                    self.block_len_per_layer.append(block_len)
                    self.block_stride_per_layer.append(block_stride)
                    self.region_group_ids.append(group_id)
                    region_groups.append({group_id})
                    self.region_names.append(layer_name)
                    self.region_num_blocks.append(num_blocks)
                    region_blocks_per_pool_block.append(getattr(group, "blocks_per_pool_block", 1))
                    self._region_is_mla.append(is_mla_region)
                    region_dcp_sharded.append(is_dcp_sharded)
                    region_mem_types.append(mem_type)

                if region_index == len(region_layers):
                    region_layers.append([layer_name])
                else:
                    region_layers[region_index].append(layer_name)

                if isinstance(layer_spec, MambaSpec):
                    if layer_spec.tp_replicated:
                        assert self._is_csa_linear
                        assert self._ple_region_index in (None, region_index)
                        self._ple_region_index = region_index
                        self._ple_block_len = block_len
                    elif region_index not in self._ssm_region_indices:
                        self._ssm_region_indices.append(region_index)

            # When there's a mismatch between kbs<>bs, we rely on HMA to ensure
            # caches are either [NB, PS] or [NB*r, PS/r] where r is bs/kbs.
            if (
                self._physical_blocks_per_logical_kv_block == 1
                and cache.shape[0] < num_blocks
            ):
                raise AssertionError(
                    "KV cache tensor has too few "
                    f"blocks; layer={layer_name}, "
                    f"expected_num_blocks={num_blocks}, "
                    f"cache_shape={tuple(cache.shape)}, "
                    f"cache_stride={tuple(cache.stride())}, "
                    f"layer_spec={type(layer_spec).__name__}, "
                    f"backend={self.backend_name}, "
                    "all_backends="
                    f"{[backend.get_name() for backend in self.attn_backends]}, "
                    f"kv_cache_layout={self.kv_cache_layout}"
                )

        logger.debug(
            "Different block lengths collected: %s", set(self.block_len_per_layer)
        )
        assert (
            len(self.block_len_per_layer)
            == len(seen_base_addresses)
            == len(self._region_is_mla)
            == len(self.block_stride_per_layer)
            == len(self.region_group_ids)
            == len(self.region_names)
            == len(self.region_num_blocks)
            == len(region_dcp_sharded)
            == len(region_blocks_per_pool_block)
        )
        self._region_dcp_sharded = region_dcp_sharded
        # Descriptor ids must be region-ordered, matching the remote side.
        self._group_region_indices = [
            [r for r, groups in enumerate(region_groups) if group_id in groups] or None
            for group_id in range(len(self.kv_cache_config.transfer_groups))
        ]
        self._head_sharded_draft_regions = self._get_head_sharded_draft_regions()
        self._head_sharded_draft_groups = frozenset(
            g
            for g, regions in enumerate(self._group_region_indices)
            if regions and set(regions) <= self._head_sharded_draft_regions
        )
        transfer_groups = self.kv_cache_config.transfer_groups
        self._dcp_replicated_draft_groups = frozenset(
            g
            for g in self._head_sharded_draft_groups
            if all(
                self._is_dcp_replicated_draft_layer(name, self._layer_specs[name])
                for name in transfer_groups[g].layer_names
                if name in self._layer_specs
            )
        )

        self.kv_caches_base_addr[self.engine_id][self.tp_rank] = seen_base_addresses
        self.num_regions = len(seen_base_addresses)
        self.region_mem_types = region_mem_types
        self._mixed_mem_types = len(set(region_mem_types)) > 1
        if self._has_mamba:
            # Slot-packed regions hold one block per slot.
            self.region_num_blocks = [
                self.num_blocks * slots for slots in region_blocks_per_pool_block
            ]

        self._set_region_layers(region_layers)
        self._packed_member_layouts = packed_member_layouts
        if self._pull_pp_producer and packed_member_layouts:
            # A PP=1 puller pairs a stage's layers page by page; whole rows
            # would pair a stage's row with a decoder row of other layers.
            raise NotImplementedError(
                "NixlConnector (pull) PP producer registered whole packed KV "
                f"rows ({len(packed_member_layouts)} layers); per-stage pulls need "
                "one region per layer page."
            )

        # Total local FA descriptors (boundary between FA and mamba descs).
        self.num_descs = sum(self.region_num_blocks)

        self._skip_dram_xfer = self._leaves_dram_xfer_to_host_leader()
        if self._mixed_mem_types:
            assert self.use_mla and not self._has_mamba, (
                "Mixed-device KV registration is only supported for MLA "
                "models without Mamba layers."
            )
            if self._dcp_pair_exchange:
                raise ValueError(
                    "NIXL dcp_pair_exchange does not support mixed-memory KV caches."
                )
        self._registration_ranges = {}
        for mem_type in sorted(set(region_mem_types)):
            if mem_type == "DRAM" and self._skip_dram_xfer:
                continue
            ranges_for_mem_type = [
                (start, end - start, device_id, "")
                for (_, cache_mem_type), (
                    start,
                    end,
                    device_id,
                ) in registration_ranges.items()
                if cache_mem_type == mem_type
            ]
            whole_ranges = list(ranges_for_mem_type)
            if _k31_reg.REG_CHUNK and mem_type != "DRAM":
                # K31: register each storage as regions of at most REG_CHUNK
                # bytes, cut only between transfer pages (k31_reg_chunk.py). A
                # Mamba page spans a whole logical block.
                ratio = self._physical_blocks_per_logical_kv_block
                strides = self.block_stride_per_layer
                ranges_for_mem_type = _k31_reg.chunk_registration(
                    ranges_for_mem_type,
                    seen_base_addresses,
                    [
                        length + (ratio - 1) * stride
                        for length, stride in zip(self.block_len_per_layer, strides)
                    ],
                    [stride * ratio for stride in strides],
                    [count // ratio for count in self.region_num_blocks],
                )
                self._k31_reg_cuts = _k31_reg.merge_cuts(
                    self._k31_reg_cuts, ranges_for_mem_type
                )
            if mem_type == "VRAM":
                _k31_reg.check_registration(ranges_for_mem_type, "KV")
                if _k31_reg_selftest.enabled():
                    self._k31_selftest_ranges = (whole_ranges, ranges_for_mem_type)
            self._registration_ranges[mem_type] = ranges_for_mem_type

        self.device_kv_caches = kv_caches
        if self._TRANSFER_MODE == "pull":
            self._page_zero_groups = self._page_zeroable_groups()
        self.dst_num_blocks[self.engine_id] = self.num_blocks

        if self._has_mamba:
            logger.info(
                "Hybrid SSM registration: num_blocks=%s, "
                "logical_num_blocks=%s, ratio=%s, num_regions=%s, "
                "num_descs=%s, mamba_ssm_size=%s, block_len_per_layer=%s",
                self.num_blocks,
                self._logical_num_blocks,
                self._physical_blocks_per_logical_kv_block,
                self.num_regions,
                self.num_descs,
                self._mamba_ssm_size,
                set(self.block_len_per_layer),
            )

        if self._has_agent:
            self._register_with_nixl()

    def _register_with_nixl(self) -> None:
        """Register the KV regions with the agent and build the handshake payload."""
        for mem_type, ranges in self._registration_ranges.items():
            if mem_type == "VRAM" and self._k31_selftest_ranges is not None:
                # K31_NIXL_REG_SELFTEST (opt-in): RDMA-loopback probes of
                # whole-storage and served-piece registrations.
                _k31_reg_selftest.run(*self._k31_selftest_ranges, self.tp_rank)
            descs = self.nixl_wrapper.get_reg_descs(ranges, mem_type)
            self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
            self._registered_descs.append(descs)

        # Register local/src descr for NIXL xfer.
        self.src_xfer_handles_by_block_size[self.block_size], self.src_blocks_data = (
            self.register_local_xfer_handler(self.block_size)
        )

        # After KV Caches registered, listen for new connections.
        agent_metadata = NixlAgentMetadata(
            engine_id=self.engine_id,
            agent_metadata=self.nixl_wrapper.get_agent_metadata(),
            device_id=self.device_id,
            kv_caches_base_addr=self.kv_caches_base_addr[self.engine_id][self.tp_rank],
            num_blocks=self.num_blocks,
            block_lens=self.block_len_per_layer,
            block_strides=self.block_stride_per_layer,
            kv_cache_layout=self.kv_cache_layout
            if not self.use_host_buffer
            else self.host_buffer_kv_cache_layout,
            block_size=self.block_size,
            ssm_sizes=self._mamba_ssm_size,
            ple_block_len=self._ple_block_len,
            attn_backend_name=self.backend_name,
            physical_blocks_per_logical_kv_block=(
                self._physical_blocks_per_logical_kv_block
            ),
            region_num_blocks=self.region_num_blocks,
            region_group_ids=self.region_group_ids,
            region_names=self.region_names,
            region_mem_types=self.region_mem_types,
            k31_reg_cuts=self._k31_reg_cuts,
            dcp_size=self.dcp_size,
            pcp_size=self.pcp_size,
            cp_kv_cache_interleave_size=int(
                self.vllm_config.parallel_config.cp_kv_cache_interleave_size
            ),
            region_members=self.region_members,
            layer_group_ids={
                name: self.kv_cache_config.transfer_group_index_by_layer[name]
                for names in self.region_members
                for name in names
            },
            packed_member_layouts=self._packed_member_layouts,
            mamba_state_geometry=self._mamba_state_geometry,
            region_dcp_sharded=self._region_dcp_sharded,
        )
        # Wrap metadata in payload with hash for defensive decoding
        assert self.compat_hash is not None
        encoder = msgspec.msgpack.Encoder()
        self.xfer_handshake_metadata = NixlHandshakePayload(
            compatibility_hash=self.compat_hash,
            agent_metadata_bytes=encoder.encode(agent_metadata),
        )
        if self._dcp_gather is not None:
            self._dcp_gather.setup_local()
        if self._dcp_pair_exchange:
            self._build_dcp_pair_exchanger(self.device_kv_caches)

    def _slot_region_indices(self) -> set[int]:
        """Regions of groups packed as slots of the pool blocks
        (`KVCacheGroup.blocks_per_pool_block` > 1): they hold one block per
        slot, so more blocks than the pool."""
        return {i for i, n in enumerate(self.region_num_blocks) if n != self.num_blocks}

    def _build_dcp_pair_exchanger(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """Check pair mode's geometry on the registered caches, then build the
        exchanger, run its warm-up round trip with the partner rank and switch
        it to the configured transport."""
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            dcp_pair_exchange,
        )

        if self._pair_exchanger is not None and self._pair_exchanger.fabric is not None:
            raise RuntimeError("Cannot replace a DCP FABRIC binding")
        group, regions = self._dcp_pair_regions(kv_caches)
        index_kernel_rows, index_value_bytes = self._dcp_pair_index_format(regions)
        device = kv_caches[regions[0].layer_name].device
        # One stage per partner stride: P DCP = half this DCP size takes one
        # stage, P DCP = DCP / R (R a power of two) log2(R) stages.
        exchanger = dcp_pair_exchange.build_dcp_staged_exchanger(
            regions,
            index_kernel_rows=index_kernel_rows,
            index_value_bytes=index_value_bytes,
            dcp_rank=self.dcp_rank,
            dcp_size=self.dcp_size,
            block_size=regions[0].spec.block_size,
            interleave=self.vllm_config.parallel_config.cp_kv_cache_interleave_size,
            device=device,
            chunk_units=self._dcp_pair_chunk_units,
        )
        table = exchanger.table
        arrays = Counter((array.kind.value, array.width) for array in table.arrays)
        logger.info(
            "NIXL DCP pair exchange, DCP rank %d: transfer group %d exchanges %d "
            "layer pages; row table: %d-row blocks %d B apart, arrays %s, %d B "
            "per unit half, %d units per swap round, transport %s.",
            self.dcp_rank,
            group,
            len(regions),
            table.block_size,
            table.block_stride,
            ", ".join(f"{n} x {kind} {width} B" for (kind, width), n in arrays.items()),
            table.half_bytes,
            self._dcp_pair_chunk_units,
            "automatic" if self._dcp_pair_automatic else self._dcp_pair_transport,
        )
        if self._dcp_replicated_draft_groups:
            logger.info(
                "NIXL draft at DCP 1 (%d KV heads), DCP rank %d: transfer groups "
                "%s are pulled whole from the rank owning this rank's heads, not "
                "pair-exchanged.",
                self._head_sharded_draft_kv_heads,
                self.dcp_rank,
                sorted(self._dcp_replicated_draft_groups),
            )
        # On every rank: checks the partner and logs the buffers and memory.
        exchanger.warm_up()
        try:
            dcp_cpu_group = get_dcp_group().cpu_group
        except AssertionError:
            dcp_cpu_group = None  # no DCP group (unit tests): NCCL inline
        if dcp_pair_exchange.install_transport(
            exchanger,
            self._dcp_pair_transport,
            dcp_cpu_group,
            automatic=self._dcp_pair_automatic,
        ):
            self._pair_side = torch.cuda.Stream(device=device)
        self._pair_exchanger = exchanger
        if _k31_hdcp.CKSUM_DIR or _k31_hdcp.XTIME:
            self._k31_hdcp_flat = _k31_hdcp.flat_storage(kv_caches[regions[0].layer_name])
            end = self._k31_hdcp_flat.data_ptr() + self._k31_hdcp_flat.numel()
            if not (
                self._k31_hdcp_flat.data_ptr() <= table.base_addr
                and table.base_addr + self.num_blocks * table.block_stride <= end
            ):
                logger.warning("K31 HDCP check: the pair table is not in one storage; off")
                self._k31_hdcp_flat = None
        self._pair_group = group

    def _dcp_pair_regions(
        self, kv_caches: dict[str, torch.Tensor]
    ) -> tuple[int, list["PairRegion"]]:
        """The one attention transfer group, which must be DCP-sharded, and its
        NIXL regions in region order. Each layer page must be a region of its
        own, so that the bytes a pull writes are the bytes its backend reads.
        A head-sharded draft's groups that DCP does not shard are pulled whole
        instead, so they are not exchanged."""
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            dcp_pair_exchange,
        )

        groups = self.kv_cache_config.transfer_groups
        attention = [
            g
            for g, t in enumerate(self._group_spec_types)
            if _is_attention_spec(t) and g not in self._dcp_replicated_draft_groups
        ]
        if len(attention) != 1 or not groups[attention[0]].dcp_sharded:
            raise dcp_pair_exchange.NixlPairModeError(
                "DCP pair exchange needs exactly one attention transfer group, "
                f"DCP-sharded; got groups {attention}, DCP-sharded "
                f"{[groups[g].dcp_sharded for g in attention]}"
            )
        group = attention[0]
        bases = self.kv_caches_base_addr[self.engine_id][self.tp_rank]
        region_of_page = {
            page: i
            for i, page in enumerate(
                zip(bases, self.block_len_per_layer, self.block_stride_per_layer)
            )
        }
        layer_of_region: dict[int, str] = {}
        for name in groups[group].layer_names:
            cache = kv_caches[name]
            stride = cache.stride(0) * cache.element_size()
            region = region_of_page.get(
                (cache.data_ptr(), self._layer_specs[name].page_size_bytes, stride)
            )
            # One block per kernel block: the units' block ids are NIXL's.
            if (
                region is None
                or region in layer_of_region
                or self.region_group_ids[region] != group
                or self.region_num_blocks[region] != self.num_blocks
                or self.block_stride_per_layer[region] != stride
            ):
                raise dcp_pair_exchange.NixlPairModeError(
                    f"DCP pair exchange: the pages of layer {name} are not a NIXL "
                    "region of their own with its block stride and KV cache blocks"
                )
            layer_of_region[region] = name
        unmatched = [
            self.region_names[i]
            for i, g in enumerate(self.region_group_ids)
            if g == group and i not in layer_of_region
        ]
        if unmatched:
            raise dcp_pair_exchange.NixlPairModeError(
                f"DCP pair exchange: NIXL regions of transfer group {group} hold "
                f"no single layer page (e.g. {unmatched[0]})"
            )
        return group, [
            dcp_pair_exchange.PairRegion(
                name,
                self._layer_specs[name],
                bases[i],
                self.block_len_per_layer[i],
                self.block_stride_per_layer[i],
            )
            for i, name in sorted(layer_of_region.items())
        ]

    def _dcp_pair_index_format(self, regions: list["PairRegion"]) -> tuple[int, int]:
        """Rows per kernel page of the indexer caches, from the kernel block
        views bound to their layers, and the value bytes of an indexer row (the
        rest are its scales), from its width: index_head_dim fp8 values and a
        4-byte scale, or index_head_dim / 2 MXFP4 (E2M1) bytes and a UE8M0 byte
        per 32 values. Zeros without indexer caches."""
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            dcp_pair_exchange,
        )

        layers = self.vllm_config.compilation_config.static_forward_context
        kernel_rows, widths = set(), set()
        for region in regions:
            if getattr(region.spec, "cache_role", None) != SparseCacheRole.INDEXER:
                continue
            view = getattr(layers.get(region.layer_name), "kv_cache", None)
            # Kernel pages of rows: [..., rows, row bytes].
            if (
                not isinstance(view, torch.Tensor)
                or view.dim() < 2
                or view.data_ptr() != region.base_addr
                or view.shape[-1] * view.element_size()
                != region.spec.state_content_size_bytes
            ):
                raise dcp_pair_exchange.NixlPairModeError(
                    f"DCP pair exchange: indexer layer {region.layer_name} is not "
                    "bound to a view of its registered KV cache"
                )
            kernel_rows.add(view.shape[-2])
            widths.add(region.spec.state_content_size_bytes)
        if not kernel_rows:
            return 0, 0
        text_config = self.vllm_config.model_config.hf_text_config
        head_dim = getattr(
            getattr(text_config, "dsa_config", None), "index_head_dim", None
        )
        if len(kernel_rows) != 1 or len(widths) != 1 or not isinstance(head_dim, int):
            raise dcp_pair_exchange.NixlPairModeError(
                "DCP pair exchange: the indexer caches need one kernel page size "
                f"(got {sorted(kernel_rows)} rows), one row width (got "
                f"{sorted(widths)} bytes) and dsa_config.index_head_dim (got "
                f"{head_dim!r})"
            )
        width = widths.pop()
        values = {head_dim + 4: head_dim, head_dim // 2 + head_dim // 32: head_dim // 2}
        if width not in values:
            raise dcp_pair_exchange.NixlPairModeError(
                f"DCP pair exchange: {width}-byte indexer rows are neither fp8 "
                f"({head_dim} + 4 bytes) nor MXFP4 ({head_dim // 2} + "
                f"{head_dim // 32} bytes) rows of index_head_dim {head_dim}"
            )
        return kernel_rows.pop(), values[width]

    def _ple_page_len(self) -> int:
        """Transfer length of one PLE state page.

        The PLE page shares its region with the first page of other cache
        groups (block-outer layout), whose block_len may be smaller; the
        descriptors must cover the whole PLE page or part of the conv state
        never reaches the decode side."""
        assert self._ple_region_index is not None
        assert self._ple_block_len is not None, (
            "PLE region registered without its page length"
        )
        return self._ple_block_len

    def unregister_kv_caches(self) -> None:
        if self._kv_unregistered or not self._registered_descs:
            return
        self._release_local_xfer_handles()
        # Remote engines hold local handles too; they handshake again on demand.
        for engine_id in list(self._remote_agents):
            self._cleanup_remote_engine(engine_id, log_eviction=False)
        for descs in self._registered_descs:
            self.nixl_wrapper.deregister_memory(descs)
        self._kv_unregistered = True

    def restore_kv_caches(self) -> None:
        if self.xfer_handshake_metadata is None:
            # First registration of an agent created at checkpoint restore.
            self._register_with_nixl()
            return
        if not self._kv_unregistered:
            return
        for descs in self._registered_descs:
            self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
        self.src_xfer_handles_by_block_size[self.block_size], self.src_blocks_data = (
            self.register_local_xfer_handler(self.block_size)
        )
        # Peers load the new registration from the agent metadata.
        payload = self.xfer_handshake_metadata
        assert payload is not None
        agent_metadata = msgspec.msgpack.decode(
            payload.agent_metadata_bytes, type=NixlAgentMetadata
        )
        agent_metadata.agent_metadata = self.nixl_wrapper.get_agent_metadata()
        # A checkpoint restore gives the engine a new id.
        agent_metadata.engine_id = self.engine_id
        payload.agent_metadata_bytes = msgspec.msgpack.encode(agent_metadata)
        self._kv_unregistered = False

    def _build_mamba_local(self, base_addresses: list[int]) -> np.ndarray:
        """Build desc regions (conv sub-projections + ssm) per layer for
        local mamba blocks with DS conv layout, as Nx5 uint64 strided descs.

        A Mamba block interleaves conv and SSM state, which crucially differ in
        size, so the two are indexed as separate sub-regions. Attention blocks
        instead pack K and V into the content dim and transfer as a single unit.
        Reference diagram:
                            KVCacheTensor (Shared)
                               /       \\
                              /         \\
                             /           \\
        Attention (FlashInfer) View      Mamba View
                  |                          |
                  |                          |
           +-------------------+         +-------------------+
           | KVCacheTensor     |         | KVCacheTensor      |
           |                   |         |                    |
           |<----- page ------>|         |<----- page ------->|
           |       size        |         |       size         |
           |  Key 0  |  Val 0  |         |Conv 0  |   SSM 0   |
           |  Key 1  |  Val 1  |         |Conv 1  |   SSM 1   |
           |   ...   |   ...   |         |  ...   |    ...    |
           | Key N-2 | Val N-2 |         |Conv N-2|   SSM N-2 |
           | Key N-1 | Val N-1 |         |Conv N-1|   SSM N-1 |
           +-------------------+         +--------------------+
           |1st_split-2nd_split|         |1st_split-2nd_split |

        Mamba state blocks are indivisible (not token-extent data), so the
        descriptors always use the local page geometry regardless of any
        attention block-size ratio; their desc ids are likewise never
        ratio-expanded (see _compute_desc_ids).
        """
        assert base_addresses, "Local KV cache base addresses must not be empty."
        assert self._conv_decomp is not None
        conv_offsets = self._conv_decomp.local_conv_offsets
        conv_size, ssm_size = self._mamba_ssm_size
        num_blocks = self._logical_num_blocks
        physical_per_logical = self._physical_blocks_per_logical_kv_block
        device_id = self.device_id
        strided_descs: list[tuple[int, int, int, int, int]] = []

        region_indices = self._ssm_region_indices or range(len(base_addresses))
        for i in region_indices:
            base_addr = base_addresses[i]
            block_stride = self.block_stride_per_layer[i] * physical_per_logical
            for off, sz in conv_offsets:
                strided_descs.append(
                    (base_addr + off, sz, device_id, block_stride, num_blocks)
                )
            # SSM temporal state follows the conv state.
            strided_descs.append(
                (base_addr + conv_size, ssm_size, device_id, block_stride, num_blocks)
            )

        if (region_index := self._ple_region_index) is not None:
            block_len = self._ple_page_len() * physical_per_logical
            block_stride = (
                self.block_stride_per_layer[region_index] * physical_per_logical
            )
            base_addr = base_addresses[region_index]
            strided_descs.append(
                (base_addr, block_len, device_id, block_stride, num_blocks)
            )

        return self._pack_strided_descs(strided_descs)

    def _build_mamba_remote(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        tp_ratio: int,
        transfer_info: EngineTransferInfo,
        pairs: _RegionPairs,
    ) -> np.ndarray:
        """Build remote desc regions (conv sub-projections + ssm) per layer.
        For hetero-TP, each D rank reads only its sub-projection slice from
        the P rank. The remote SSM and PLE regions come from `pairs`.
        Returns Nx5 uint64 strided descs."""
        assert nixl_agent_meta.kv_caches_base_addr, (
            "Remote KV cache base addresses must not be empty."
        )
        assert self._conv_decomp is not None
        effective_ratio = max(tp_ratio, 1)
        # Mamba conv state is always TP-sharded, even when attention KV
        # is replicated (num_kv_heads < tp_size).
        local_offset = self.tp_rank % effective_ratio
        conv_size_remote = nixl_agent_meta.ssm_sizes[0]

        conv_offsets = self._conv_decomp.remote_conv_offsets(local_offset, tp_ratio)
        if tp_ratio >= 1:
            ssm_read_size = self._mamba_ssm_size[1]
        else:
            ssm_read_size = nixl_agent_meta.ssm_sizes[1]

        remote_physical_per_logical = transfer_info.remote_physical_blocks_per_logical
        num_blocks = nixl_agent_meta.num_blocks // remote_physical_per_logical
        device_id = nixl_agent_meta.device_id

        strided_descs: list[tuple[int, int, int, int, int]] = []
        # NOTE (ZhanqiuHu): use per-layer block_lens[i], not [0], in case
        # block lengths vary across layers (e.g. MLA).
        assert pairs.remote_ssm_regions is not None, "SSM regions were not paired"
        ple_region = pairs.remote_ple_region
        for i in pairs.remote_ssm_regions:
            base_addr = nixl_agent_meta.kv_caches_base_addr[i]
            block_stride = (
                nixl_agent_meta.block_strides[i] * remote_physical_per_logical
            )
            for off, sz in conv_offsets:
                strided_descs.append(
                    (base_addr + off, sz, device_id, block_stride, num_blocks)
                )
            # SSM temporal state is also TP-sharded on the heads dimension.
            ssm_addr = base_addr + conv_size_remote + local_offset * ssm_read_size
            strided_descs.append(
                (ssm_addr, ssm_read_size, device_id, block_stride, num_blocks)
            )

        if self._ple_region_index is not None:
            assert ple_region is not None, "Remote holds no PLE region"
            local_block_len = (
                self._ple_page_len() * self._physical_blocks_per_logical_kv_block
            )
            # Same NIXL_CONNECTOR_VERSION on both sides, so the field is set.
            assert nixl_agent_meta.ple_block_len is not None
            remote_block_len = (
                nixl_agent_meta.ple_block_len * remote_physical_per_logical
            )
            if local_block_len != remote_block_len:
                raise ValueError(
                    "PLE pages require identical P/D geometry: "
                    f"local={local_block_len}, remote={remote_block_len}."
                )
            remote_block_stride = (
                nixl_agent_meta.block_strides[ple_region] * remote_physical_per_logical
            )
            addr = nixl_agent_meta.kv_caches_base_addr[ple_region]
            strided_descs.append(
                (addr, remote_block_len, device_id, remote_block_stride, num_blocks)
            )

        return self._pack_strided_descs(strided_descs)

    @staticmethod
    def _pack_strided_descs(
        strided_descs: list[tuple[int, int, int, int, int]],
    ) -> np.ndarray:
        """Pack (addr, len, dev_id, stride, count) rows into an Nx5 uint64 array.

        Each row describes `count` blocks of `len` bytes whose starts are
        `stride` bytes apart; NIXL >= 1.5 prepares this layout directly.
        """
        return np.array(strided_descs, dtype=np.uint64).reshape(-1, 5)

    @staticmethod
    def _block_strided_descs(
        base_addr: int,
        block_len: int,
        block_stride: int,
        num_blocks: int,
        block_size_ratio: int,
        device_id: int,
    ) -> np.ndarray:
        """Nx5 strided descs for `num_blocks` blocks, each split into
        `block_size_ratio` sub-blocks of `block_len` bytes.

        Evenly spaced sub-blocks collapse into one strided desc. In a padded
        block the sub-blocks abut only within the block, so each block gets
        its own.
        """
        if block_size_ratio == 1 or block_stride == block_size_ratio * block_len:
            stride = block_stride // block_size_ratio
            count = num_blocks * block_size_ratio
            return np.array(
                [[base_addr, block_len, device_id, stride, count]], dtype=np.uint64
            )
        strided_descs = np.empty((num_blocks, 5), dtype=np.uint64)
        strided_descs[:, 0] = (
            base_addr + np.arange(num_blocks, dtype=np.uint64) * block_stride
        )
        strided_descs[:, 1] = block_len
        strided_descs[:, 2] = device_id
        strided_descs[:, 3] = block_len
        strided_descs[:, 4] = block_size_ratio
        return strided_descs

    @staticmethod
    def _strided_desc_starts(strided_descs: np.ndarray) -> np.ndarray:
        """Flat block index of each strided desc's first block."""
        counts = strided_descs[:, 4]
        return np.cumsum(counts) - counts

    def _build_fa_local(
        self,
        base_addresses: list[int],
        block_size_ratio: int,
    ) -> np.ndarray:
        """Build local FA descriptors as Nx5 uint64 strided descs."""
        assert self.transfer_topo is not None
        assert base_addresses, "Local KV cache base addresses must not be empty."
        device_id = self.device_id
        parts = [
            self._block_strided_descs(
                base_addresses[i],
                self.block_len_per_layer[i] // block_size_ratio,
                self.block_stride_per_layer[i],
                self.region_num_blocks[i],
                block_size_ratio,
                device_id,
            )
            for i in range(len(base_addresses))
        ]
        return np.concatenate(parts)

    def _build_fa_remote(
        self,
        plan: TPMapping,
        nixl_agent_meta: NixlAgentMetadata,
        block_size_ratio: int,
        local_region_ids: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Build remote FA descriptors as Nx5 uint64 strided descs.

        `local_region_ids` gives a local region each remote region pairs with
        (`_RegionPairs.partner`); remote region `i` pairs with local region
        `i` without it.
        """
        assert self.transfer_topo is not None
        assert nixl_agent_meta.kv_caches_base_addr, (
            "Remote KV cache base addresses must not be empty."
        )
        fa_group_idx = next(
            i for i, t in enumerate(self._group_spec_types) if _is_attention_spec(t)
        )
        region_num_blocks = nixl_agent_meta.region_num_blocks or [
            nixl_agent_meta.num_blocks
        ] * len(nixl_agent_meta.kv_caches_base_addr)
        device_id = nixl_agent_meta.device_id
        block_strides = nixl_agent_meta.block_strides
        strided_descs: list[tuple[int, int, int, int, int]] = []
        peer = self._sub_block_peers.get(nixl_agent_meta.engine_id)
        sub_blocks = peer.sub_blocks if peer is not None else 1
        # State and slot-packed regions are never split (_sub_block_remote_meta).
        whole_regions = (
            set(self._ssm_region_indices) | self._slot_region_indices()
            if sub_blocks > 1
            else set()
        )
        for i, base_addr in enumerate(nixl_agent_meta.kv_caches_base_addr):
            local_region = local_region_ids[i] if local_region_ids else i
            if sub_blocks > 1 and local_region not in whole_regions:
                # Sub-block q of remote block b is the q-th local-block-sized
                # run of its page (flat id X b + q).
                strided_descs.extend(
                    tuple(row)
                    for row in self._block_strided_descs(
                        base_addr,
                        self.block_len_per_layer[local_region],
                        block_strides[i],
                        region_num_blocks[i] // sub_blocks,
                        sub_blocks,
                        device_id,
                    ).tolist()
                )
                continue
            replicated = self._is_region_replicated(local_region)
            # Read our whole local region size from remote..
            local_block_len = self.block_len_per_layer[local_region]
            remote_kv_block_len = local_block_len // block_size_ratio
            if block_size_ratio > 1:
                # ..using remote kv_block_len as transfer unit
                local_block_len = remote_kv_block_len

            # REPLICATE reads the whole block once at offset 0; SPLIT gathers
            # its head slice from each source rank at a per-rank offset.
            if replicated:
                num_reads, rank_offset = 1, 0
            else:
                region_plan = (
                    self.draft_tp_mappings[nixl_agent_meta.engine_id]
                    if local_region in self._head_sharded_draft_regions
                    else plan
                )
                num_reads = len(region_plan.source_ranks_per_group[fa_group_idx])
                rank_offset = region_plan.rank_offset_factor * remote_kv_block_len
            local_block_len = local_block_len // num_reads

            addr = base_addr + rank_offset
            count = region_num_blocks[i]
            strided_descs.append(
                (addr, local_block_len, device_id, block_strides[i], count)
            )
        return self._pack_strided_descs(strided_descs)

    def register_local_xfer_handler(
        self,
        block_size: int,
    ) -> tuple[int, np.ndarray]:
        """Function used for register local xfer handler with local block_size or
        Remote block_size.

        When local block_size is same as remote block_size, we use local block_size
        to register local_xfer_handler during init.

        When remote block size is less than local block size, we need to use
        register another local_xfer_handler using remote block len to ensure
        data copy correctness.
        """
        assert self.transfer_topo is not None
        block_size_ratio = self.block_size // block_size
        local_base_addresses = self.kv_caches_base_addr[self.engine_id][self.tp_rank]

        blocks_data = self._build_fa_local(local_base_addresses, block_size_ratio)
        logger.debug(
            "Created %s blocks for src engine %s and rank %s on device id %s",
            blocks_data[:, 4].sum(),
            self.engine_id,
            self.tp_rank,
            self.device_id,
        )
        if self._has_mamba:
            assert self.num_descs * block_size_ratio == blocks_data[:, 4].sum()
            # TODO (ZhanqiuHu): For homogeneous TP (tp_ratio == 1), the 3-descs split
            # is unnecessary — a single conv desc per block suffices.  Consider
            # adding a fast path that falls back to the standard 2-region
            # registration (_build_fa_local mamba=True) when no hetero-TP
            # remote has been seen.  Currently we always register 4 regions
            # because local descs are created before knowing the remote TP.
            logger.debug("Registering local Mamba descriptors (4 regions/layer)")
            mamba = self._build_mamba_local(local_base_addresses)
            blocks_data = np.concatenate([blocks_data, mamba])

        if self._mixed_mem_types:
            desc_is_dram = np.concatenate(
                [
                    np.full(
                        count * block_size_ratio,
                        mem_type == "DRAM",
                        dtype=bool,
                    )
                    for mem_type, count in zip(
                        self.region_mem_types,
                        self.region_num_blocks,
                        strict=True,
                    )
                ]
            )
            assert len(desc_is_dram) == blocks_data[:, 4].sum()
            desc_pos = np.empty(len(desc_is_dram), dtype=np.int64)
            dram_idx = np.where(desc_is_dram)[0]
            vram_idx = np.where(~desc_is_dram)[0]
            desc_pos[dram_idx] = np.arange(len(dram_idx), dtype=np.int64)
            desc_pos[vram_idx] = np.arange(len(vram_idx), dtype=np.int64)
            self._desc_is_dram_by_block_size[block_size] = desc_is_dram
            self._desc_pos_by_block_size[block_size] = desc_pos
            # DRAM descriptors are registered under CPU device 0.
            # A strided desc never spans regions, so its first block decides.
            strided_is_dram = desc_is_dram[self._strided_desc_starts(blocks_data)]
            blocks_data[strided_is_dram, 2] = 0
            if self._skip_dram_xfer:
                self._dram_src_handles_by_block_size[block_size] = None
            else:
                self._dram_src_handles_by_block_size[block_size] = (
                    self.nixl_wrapper.prep_xfer_dlist(
                        "NIXL_INIT_AGENT",
                        blocks_data[strided_is_dram],
                        mem_type="DRAM",
                    )
                )
            device_handle = self.nixl_wrapper.prep_xfer_dlist(
                "NIXL_INIT_AGENT",
                _k31_reg.split_strided(
                    blocks_data[~strided_is_dram], self._k31_reg_cuts
                ),
                mem_type=self.nixl_memory_type,
            )
            return device_handle, blocks_data

        # NIXL_INIT_AGENT to be used for preparations of local descs.
        handle = self.nixl_wrapper.prep_xfer_dlist(
            "NIXL_INIT_AGENT",
            _k31_reg.split_strided(blocks_data, self._k31_reg_cuts)
            if self.region_mem_types[0] != "DRAM"
            else blocks_data,
            mem_type=self.region_mem_types[0],
        )
        return handle, blocks_data

    def _split_remote_blocks(self, meta: NixlAgentMetadata) -> None:
        """View remote blocks as gcd-sized kernel blocks when the local block
        size is not a multiple of the remote one.

        Hybrid blocks are sized to cover the TP-sharded SSM page, so P and D
        differ with TP. Backends that accept any kernel block size keep them
        whole, and non-multiples cannot otherwise be paired.
        """
        if self.block_size % meta.block_size == 0:
            return
        unit = math.gcd(self.block_size, meta.block_size)
        split = meta.block_size // unit
        if max(split, self.block_size // unit) > _MAX_HYBRID_BLOCK_SPLIT:
            logger.warning(
                "Not pairing remote %d-token blocks with local %d-token blocks: "
                "their %d-token common unit would split each block into more "
                "than %d transfers.",
                meta.block_size,
                self.block_size,
                unit,
                _MAX_HYBRID_BLOCK_SPLIT,
            )
            return
        if (
            meta.block_strides != meta.block_lens
            or meta.ple_block_len is not None
            or any(block_len % split for block_len in meta.block_lens)
        ):
            logger.warning(
                "Not pairing remote %d-token blocks with local %d-token blocks: "
                "the remote KV layout cannot be split into %d-token units.",
                meta.block_size,
                self.block_size,
                unit,
            )
            return
        logger.info_once(
            "Transferring remote %d-token blocks as %d-token kernel blocks to "
            "pair them with local %d-token blocks.",
            meta.block_size,
            unit,
            self.block_size,
        )
        meta.block_size //= split
        meta.physical_blocks_per_logical_kv_block *= split
        meta.num_blocks *= split
        meta.block_lens = [block_len // split for block_len in meta.block_lens]
        meta.block_strides = list(meta.block_lens)
        if meta.region_num_blocks is not None:
            meta.region_num_blocks = [n * split for n in meta.region_num_blocks]

    def _draft_head_dlists(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_rank: int,
        remote_tp_size: int,
        pairs: _RegionPairs | None = None,
        remote_pp_rank: int = 0,
    ) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
        """Per local draft head `j`, the local and remote Nx5 descs of a
        sub-block peer's head-sharded draft regions; None when
        `remote_tp_rank` does not hold this rank's draft heads.

        A draft page is `[heads, tokens, bytes per token-head]`, so a local
        head's tokens of one remote sub-block are a contiguous run: remote
        block `b` of head `h` holds tokens `[q T_D, (q + 1) T_D)` at
        `(h T_P + q T_D) c`. Local block `i` of head `j` is the `j`-th
        `T_D c` run of its page. Desc `k` of region `r` sits at the region's
        offset plus the block id (remote: `X b + q`). Port of VR 8f397367b8.
        """
        engine_id = nixl_agent_meta.engine_id
        assert self.transfer_topo is not None
        total_heads = self._head_sharded_draft_kv_heads
        tp_size = self.transfer_topo.tp_size
        assert total_heads is not None
        if total_heads % tp_size or total_heads % remote_tp_size:
            raise NotImplementedError(
                "NIXL sub-block draft reads need the draft KV heads "
                f"({total_heads}) divisible by both TP sizes (local {tp_size}, "
                f"remote {remote_tp_size})"
            )
        local_heads = total_heads // tp_size
        remote_heads = total_heads // remote_tp_size
        first = self.tp_rank * local_heads - remote_tp_rank * remote_heads
        if not 0 <= first <= remote_heads - local_heads:
            return None
        peer = self._sub_block_peers[engine_id]
        sub_blocks, remote_block = peer.sub_blocks, peer.block_size
        page_lens = self._remote_sub_block_pages[(engine_id, remote_pp_rank)]
        # Remote position of each local region (identity on a PP=1 peer).
        pos = (
            {local: i for i, local in enumerate(pairs.partner)}
            if pairs is not None
            else {r: r for r in self._head_sharded_draft_regions}
        )
        local_block = self.block_size
        assert remote_block == sub_blocks * local_block
        region_num_blocks = nixl_agent_meta.region_num_blocks
        assert region_num_blocks is not None
        local_bases = self.kv_caches_base_addr[self.engine_id][self.tp_rank]
        local: list[list[np.ndarray]] = [[] for _ in range(local_heads)]
        remote: list[list[np.ndarray]] = [[] for _ in range(local_heads)]
        for r in sorted(self._head_sharded_draft_regions):
            chunk = self.block_len_per_layer[r] // local_heads
            # Bytes per token-head: P's page over its heads and tokens.
            k = pos[r]
            token_head, rest = divmod(page_lens[k], remote_heads * remote_block)
            if (
                rest
                or chunk * local_heads != self.block_len_per_layer[r]
                or chunk != local_block * token_head
            ):
                raise NotImplementedError(
                    f"NIXL sub-block draft reads: region {r} pages do not split "
                    f"by head (local page {self.block_len_per_layer[r]} for "
                    f"{local_heads} heads x {local_block} tokens, remote page "
                    f"{page_lens[k]} for {remote_heads} heads x {remote_block})"
                )
            for j in range(local_heads):
                local[j].append(
                    self._pack_strided_descs(
                        [
                            (
                                local_bases[r] + j * chunk,
                                chunk,
                                self.device_id,
                                self.block_stride_per_layer[r],
                                self.region_num_blocks[r],
                            )
                        ]
                    )
                )
                remote[j].append(
                    self._block_strided_descs(
                        nixl_agent_meta.kv_caches_base_addr[k]
                        + (first + j) * remote_block * token_head,
                        chunk,
                        nixl_agent_meta.block_strides[k],
                        region_num_blocks[k] // sub_blocks,
                        sub_blocks,
                        nixl_agent_meta.device_id,
                    )
                )
        return [np.concatenate(d) for d in local], [np.concatenate(d) for d in remote]

    def _register_draft_head_dlists(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_agent_name: str,
        remote_tp_rank: int,
        remote_tp_size: int,
        remote_mem_type: str,
        pairs: _RegionPairs | None = None,
        remote_pp_rank: int = 0,
    ) -> None:
        """Prepare the per-head draft dlists of a sub-block peer's rank (see
        `_draft_head_dlists`), and the local ones once. On a PP peer only the
        stage holding every draft region registers them."""
        dlists = self._draft_head_dlists(
            nixl_agent_meta, remote_tp_rank, remote_tp_size, pairs, remote_pp_rank
        )
        if dlists is None:
            return
        local, remote = dlists
        engine_id = nixl_agent_meta.engine_id
        regions = sorted(self._head_sharded_draft_regions)
        region_num_blocks = nixl_agent_meta.region_num_blocks
        assert region_num_blocks is not None
        if not self._draft_head_src_handles:
            self._draft_head_region_offsets = np.cumsum(
                [0] + [self.region_num_blocks[r] for r in regions[:-1]]
            ).tolist()
            self._draft_head_src_handles = [
                self.nixl_wrapper.prep_xfer_dlist(
                    "NIXL_INIT_AGENT",
                    _k31_reg.split_strided(descs, self._k31_reg_cuts),
                    mem_type=self.nixl_memory_type,
                )
                for descs in local
            ]
        pos = (
            {local: i for i, local in enumerate(pairs.partner)}
            if pairs is not None
            else {r: r for r in regions}
        )
        stage = self._draft_head_stage.setdefault(engine_id, remote_pp_rank)
        if stage != remote_pp_rank:
            raise NotImplementedError(
                f"NIXL sub-block draft reads: PP stages {stage} and "
                f"{remote_pp_rank} of engine {engine_id} both hold draft regions"
            )
        self._draft_head_dst_region_offsets[engine_id] = np.cumsum(
            [0] + [region_num_blocks[pos[r]] for r in regions[:-1]]
        ).tolist()
        self._draft_head_dst_handles.setdefault(engine_id, {})[remote_tp_rank] = [
            self.nixl_wrapper.prep_xfer_dlist(
                remote_agent_name,
                _k31_reg.split_strided(descs, self._k31_remote_cuts.get(engine_id)),
                mem_type=remote_mem_type,
            )
            for descs in remote
        ]
        logger.info_once(
            "NIXL: sub-block peer %s: head-sharded draft read per head (%d local "
            "heads, %d draft regions).",
            engine_id,
            len(local),
            len(regions),
        )

    def _sub_block_remote_meta(
        self,
        meta: NixlAgentMetadata,
        remote_dcp_size: int,
        pairs: _RegionPairs,
        remote_pp_size: int = 1,
    ) -> int:
        """View a DCP pair-mode peer's larger per-rank blocks as sub-blocks of
        the local per-rank block; returns `X` (1: unchanged).

        A packed hybrid block scales with the per-rank state page, so a TP1
        prefiller (DEP) has X = 4 times the tokens per block of a TP4/DCP4
        decoder. Every attention page is token-major, so sub-block q of remote
        block b is the contiguous q-th 1/X of each attention page: the remote
        then looks like a peer with the local per-rank block and X times the
        blocks (flat id X b + q), and the pair-mode read map and staged
        exchange apply unchanged. The scheduler expands P's block ids the same
        way (`expand_sub_block_ids`). State regions are untouched: they pair by
        state, sliced by head. So are groups packed as slots of the pool blocks
        (`_slot_region_indices`): their blocks hold the group's own token count
        on both sides, whatever the pool block.

        Raises:
            NixlPeerConfigMismatch: The peer packs other regions as slots than
                this worker (e.g. a different `--prefix-match-unit`), or is a PP
                stage whose blocks do not split into sub-blocks.
        """
        local_block = self.block_size * self._physical_blocks_per_logical_kv_block
        remote_block = meta.block_size * meta.physical_blocks_per_logical_kv_block
        if not (
            remote_block > local_block
            and remote_block % local_block == 0
            and self._TRANSFER_MODE == "pull"
            and self._dcp_pair_exchange is True
            and self.dcp_size % remote_dcp_size == 0
            and _is_pow2_ratio(self.dcp_size // remote_dcp_size)
            and self._physical_blocks_per_logical_kv_block == 1
            and meta.physical_blocks_per_logical_kv_block == 1
            and self.pcp_size == meta.pcp_size == 1
            and self.vllm_config.parallel_config.cp_kv_cache_interleave_size == 1
            and (remote_dcp_size == 1 or meta.cp_kv_cache_interleave_size == 1)
            and not self.use_host_buffer
            and not self._mixed_mem_types
            and len(meta.block_lens) == len(pairs.partner)
            and (
                # A PP stage holds a slice of the layers: its regions map to
                # the local ones through `pairs.partner`.
                (remote_pp_size > 1 and self._pair_mode_pp_peer(meta))
                # PP=1: remote region i pairs with local region i.
                or (
                    list(pairs.partner) == list(range(len(self.block_len_per_layer)))
                    and len(meta.block_lens) == len(self.block_len_per_layer)
                )
            )
        ):
            # Equal per-rank blocks pair natively (X = 1); any other mismatch
            # of a PP stage's block is a configuration error.
            if (
                remote_pp_size > 1
                and remote_block != local_block
                and self._pair_mode_pp_peer(meta)
            ):
                raise NixlPeerConfigMismatch(
                    "NIXL DCP pair mode: PP stage of engine "
                    f"{meta.engine_id} cannot be viewed as sub-blocks of the local "
                    f"block (remote block {remote_block}, local {local_block}, "
                    f"remote DCP {remote_dcp_size}, local DCP {self.dcp_size}); "
                    "use a decoder block that divides the prefill block."
                )
            return 1
        sub_blocks = remote_block // local_block
        region_num_blocks = meta.region_num_blocks or [meta.num_blocks] * len(
            meta.block_lens
        )
        # A slot-packed region advertises one block per slot, more than the
        # pool blocks (state and pool-block attention regions: equal).
        # Remote position i feeds local region partner[i] (the identity at PP=1).
        partner = list(pairs.partner)
        remote_slots = {
            partner[i] for i, n in enumerate(region_num_blocks) if n != meta.num_blocks
        }
        local_slots = self._slot_region_indices() & set(partner)
        if remote_slots != local_slots:
            differ = sorted(remote_slots ^ local_slots)
            raise NixlPeerConfigMismatch(
                "NIXL DCP pair mode: the prefiller packs KV regions "
                f"{sorted(remote_slots)} as slots of its pool blocks, this "
                f"decoder {sorted(local_slots)} (differ: "
                f"{[self.region_names[i] for i in differ]}), so their blocks "
                "cannot be paired. Use the same --prefix-match-unit and drafter "
                "on prefill and decode."
            )
        # A head-sharded draft in pool blocks is read per head
        # (_draft_head_dlists): a sub-block's heads are not contiguous in its
        # head-major page. Its sub-block descs below are never read.
        whole_local = set(self._ssm_region_indices or ()) | local_slots
        whole = {i for i, local in enumerate(partner) if local in whole_local}
        split = [i for i in range(len(meta.block_lens)) if i not in whole]
        if any(meta.block_lens[i] % sub_blocks for i in split):
            if remote_pp_size > 1:
                raise NixlPeerConfigMismatch(
                    f"NIXL DCP pair mode: a PP stage of engine {meta.engine_id} "
                    f"has attention pages not divisible into {sub_blocks} "
                    "sub-blocks."
                )
            return 1
        meta.block_size //= sub_blocks
        meta.block_lens = [
            n // sub_blocks if i not in whole else n
            for i, n in enumerate(meta.block_lens)
        ]
        meta.region_num_blocks = [
            n * sub_blocks if i not in whole else n
            for i, n in enumerate(region_num_blocks)
        ]
        logger.info_once(
            "NIXL: reading remote %d-token blocks as %d sub-blocks of the local "
            "%d-token block (DCP %d -> %d pair mode).",
            remote_block,
            sub_blocks,
            local_block,
            remote_dcp_size,
            self.dcp_size,
        )
        return sub_blocks

    def add_remote_agent(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_rank: int = 0,
        remote_tp_size: int = 1,
        remote_dcp_size: int = 1,
        remote_pp_rank: int = 0,
        remote_pp_size: int = 1,
    ) -> str:
        """Add the remote NIXL agent and prepare the descriptors for reading cache
        blocks from remote.

        A PP-sharded remote registers each stage separately: every stage holds a
        slice of the layers and is read into the local regions holding them.

        In particular, handle both homogeneous and heterogeneous TP. The former
        requires local rank_i to read from remote rank_i.
        The latter, in the case of D.world_size < P.world_size, requires that a
        local (D) TP worker reads from multiple remote (P) TP workers.
        Conversely, assuming D.world_size > P.world_size, two or more local TP
        workers will read from a single remote TP worker.

        Here's an example for the last case described above (non-MLA):

        rank_offset     p_remote_tp_rank
        (kv split no)
        --------------------------------
            0                 0      Worker0  ---- 1st half of KV ----> Worker0  [ KV Cache ]
                                                                        /
            1                 0      Worker1  ---- 2nd half of KV -----/

            0                 1      Worker2  ---- 1st half of KV ----> Worker1  [ KV Cache ]
                                                                        /
            1                 1      Worker3  ---- 2nd half of KV -----/


                                Decoder TP workers                     Prefix TP workers
                                  (world_size=4)                         (world_size=2)
                                                 tp_ratio = 4 // 2 = 2

        Considering the KV Caches, if P-Worker_i has cache size [2, num_blocksP, kv_heads, block_size, head_dim]
        then D-Worker_j has [2, num_blocksD, kv_heads//tp_ratio, block_size, head_dim]. Mind the "LBHNC" layout format.
        Assuming num_blocksD >= num_blocksP, D-Worker0 reads from P-Worker0 by preparing the kv_heads//tp_ratio
        first heads from all the slots of all the blocks. D-Worker1 will do the same, but reading the second split
        along the kv_heads dimension, and so forth until "tp_ratio" D TP workers have pulled from P-Worker0.

        Note that the above will also hold true for the homogeneous TP case, where tp_ratio evaluates to 1.

        Regarding MLA case, the cache is replicated across TP workers so the rank_offset will just always be 0
        so that the whole cache is shared by "tp_ratio" D TP workers.

        For Mamba hetero-TP, both tp_ratio > 0 (D_TP > P_TP) and
        tp_ratio < 0 (P_TP > D_TP) are supported by the 3-read transfer.
        """  # noqa: E501
        engine_id = nixl_agent_meta.engine_id
        # TODO re-evaluate refreshing for scaling/recovery
        remote_ranks = (remote_pp_rank, remote_tp_rank)
        if remote_ranks in self._remote_agents.get(engine_id, {}):
            logger.debug(
                "Remote agent with engine_id %s and rank"
                "%s already exchanged metadata, skip handshake.",
                engine_id,
                remote_ranks,
            )
            return self._remote_agents[engine_id][remote_ranks]

        assert self.transfer_topo is not None
        transfer_topo = self.transfer_topo
        if (
            self._supports_pp_hma
            and self.pp_size > 1
            and (self._is_hma_required or self._has_packed_cache)
            and remote_tp_size > transfer_topo.tp_size
            and not self.use_mla
        ):
            raise NotImplementedError(
                "Attention-HMA push does not support decode TP greater than "
                "prefill TP yet"
            )
        if remote_pp_size > 1:
            self._check_remote_pp_supported(nixl_agent_meta)
        if (
            self._packed_member_layouts
            and self._packed_member_layouts != nixl_agent_meta.packed_member_layouts
        ):
            # Whole rows transfer as one unit, so both sides must pack them alike.
            raise RuntimeError(
                "Packed KV block rows differ between P and D. Use the same "
                "VLLM_KV_CACHE_LAYOUT and block size on both sides."
            )
        pairs = self._pair_regions(nixl_agent_meta, remote_pp_stage=remote_pp_size > 1)
        if remote_pp_size > 1 and not pairs.groups_match:
            raise NotImplementedError(
                "Pulling KV from a pipeline-parallel producer requires the same "
                "KV cache groups on both sides."
            )
        # Keep the peer's regions that pair; descriptor ids index them.
        self._select_remote_regions(nixl_agent_meta, pairs.remote_regions)
        gather_geometry = None
        if self._dcp_gather is not None and self._dcp_gather.pairs_with(
            nixl_agent_meta, remote_tp_size, remote_dcp_size, remote_pp_size
        ):
            # Attention pages are read whole through the staging buffer, at
            # the prefill's page geometry (`gather_geometry`). The engine is
            # registered with the local block size: the regular path (state
            # pages) pairs prefill block j with local block j, and skips the
            # block-size checks of DCP and hybrid pulls.
            gather_geometry = GatherRemoteGeometry.of(nixl_agent_meta)
            nixl_agent_meta.block_size = self.block_size
            self._dcp_gather.add_engine(engine_id)
        if self._dcp_pair_exchange is True:
            remote_block_size = nixl_agent_meta.block_size
            remote_page_lens = list(nixl_agent_meta.block_lens)
            sub_blocks = self._sub_block_remote_meta(
                nixl_agent_meta, remote_dcp_size, pairs, remote_pp_size
            )
            # Every PP stage of an engine must view its blocks alike.
            stage_x = self._stage_sub_blocks.setdefault(engine_id, {})
            stage_x[remote_pp_rank] = sub_blocks
            if len(set(stage_x.values())) > 1:
                raise NixlPeerConfigMismatch(
                    f"NIXL DCP pair mode: the PP stages of engine {engine_id} "
                    f"view their blocks as different sub-block counts {stage_x}."
                )
            if sub_blocks > 1:
                self._remote_sub_block_pages[(engine_id, remote_pp_rank)] = (
                    remote_page_lens
                )
                peer = self._sub_block_peers.setdefault(  # type: ignore[attr-defined]
                    engine_id, SubBlockPeer(sub_blocks, remote_block_size)
                )
                if (peer.sub_blocks, peer.block_size) != (
                    sub_blocks,
                    remote_block_size,
                ):
                    raise NixlPeerConfigMismatch(
                        f"NIXL DCP pair mode: PP stage {remote_pp_rank} of engine "
                        f"{engine_id} has {sub_blocks} sub-blocks of a "
                        f"{remote_block_size}-token block, another stage "
                        f"{peer.sub_blocks} of {peer.block_size}."
                    )
        # The push WRITE path is not validated with split remote blocks.
        elif self._has_mamba and self.use_mla and self._TRANSFER_MODE == "pull":
            self._split_remote_blocks(nixl_agent_meta)
        stage = self._add_remote_stage(
            nixl_agent_meta, pairs, remote_pp_rank, remote_pp_size
        )

        ### Register remote engine in TransferTopology (idempotent).
        physical_blocks_per_logical = (
            nixl_agent_meta.physical_blocks_per_logical_kv_block
        )
        transfer_info = EngineTransferInfo(
            remote_tp_size=remote_tp_size,
            remote_block_size=nixl_agent_meta.block_size,
            remote_block_len=nixl_agent_meta.block_lens[0],
            remote_physical_blocks_per_logical=physical_blocks_per_logical,
            remote_dcp_size=remote_dcp_size,
        )
        transfer_topo.register_remote_engine(engine_id, transfer_info)
        logger.info("Transfer plan: %s", transfer_topo.describe(engine_id))

        self.tp_mappings[engine_id] = compute_tp_mapping(
            transfer_topology=transfer_topo,
            remote_tp_size=remote_tp_size,
            group_spec_types=self._group_spec_types,
            remote_dcp_size=remote_dcp_size,
            # Producers wait for every reader of a request, the draft's too.
            draft_kv_heads=(
                self._head_sharded_draft_kv_heads
                if self._head_sharded_draft_groups
                else None
            ),
        )
        if self._head_sharded_draft_regions:
            draft_plan = self.draft_tp_mappings[engine_id] = compute_tp_mapping(
                transfer_topology=transfer_topo,
                remote_tp_size=remote_tp_size,
                group_spec_types=self._group_spec_types,
                remote_dcp_size=remote_dcp_size,
                head_sharded_kv_heads=self._head_sharded_draft_kv_heads,
            )
            if self._head_sharded_draft_groups:
                # Draft groups read their head slices from the draft's source
                # ranks (its heads' owners), whatever the target's sources.
                plan = self.tp_mappings[engine_id]
                source_ranks_per_group = tuple(
                    draft_plan.source_ranks_per_group[g]
                    if g in self._head_sharded_draft_groups
                    else ranks
                    for g, ranks in enumerate(plan.source_ranks_per_group)
                )
                self.tp_mappings[engine_id] = replace(
                    plan,
                    source_ranks_per_group=source_ranks_per_group,
                    all_source_ranks=tuple(
                        sorted(set().union(*source_ranks_per_group))
                    ),
                )

        remote_agent_name = self.nixl_wrapper.add_remote_agent(
            nixl_agent_meta.agent_metadata
        )

        # Create dst descs and xfer side handles. TP workers have same #blocks
        # so we only register once per engine_id.
        # Example:
        # block_size_ratio > 1:
        # remote:               | 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|
        # local origin:|          0|          1|          8|         12|
        # local mapped:| 0| 1| 2| 3| 4| 5| 6| 7| 8| 9|10|11|12|13|14|15|
        block_size_ratio = transfer_topo.block_size_ratio(nixl_agent_meta.block_size)

        self.dst_num_blocks.setdefault(engine_id, nixl_agent_meta.num_blocks)

        # Keep track of remote agent kv caches base addresses.
        self.kv_caches_base_addr[engine_id][remote_tp_rank] = (
            nixl_agent_meta.kv_caches_base_addr
        )
        self._validate_remote_agent_handshake(
            nixl_agent_meta, remote_tp_size, remote_dcp_size, pairs.partner
        )

        # This is 1 when P and D `--tensor-parallel-size` match. Otherwise,
        # this is the ratio between the two sizes.
        tp_ratio = transfer_topo.tp_ratio(remote_tp_size)

        logger.debug(
            "Registering remote agent (%s, rank %s) memory regions with tp_ratio %s",
            engine_id,
            remote_tp_rank,
            tp_ratio,
        )

        plan = self.tp_mappings[engine_id]

        ### (Optional) Register a local handler at the remote engine's block
        ### granularity (remote/prefill blocks smaller than local).
        remote_block_size = nixl_agent_meta.block_size
        src_blocks_data = self.src_blocks_data
        if block_size_ratio > 1:
            if remote_block_size not in self.src_xfer_handles_by_block_size:
                handle, blocks_data = self.register_local_xfer_handler(
                    remote_block_size
                )
                self.src_xfer_handles_by_block_size[remote_block_size] = handle
                self.src_blocks_data_by_block_size[remote_block_size] = blocks_data
            src_blocks_data = self.src_blocks_data_by_block_size[remote_block_size]

        ### (Optional) Register local agent memory regions. MLA is not split.
        split_key = (tp_ratio, remote_block_size)
        if self._needs_split_local_xfer_handles(tp_ratio, plan) and (
            split_key not in self.src_xfer_handles_by_tp_ratio
        ):
            # Remote tp_size > local tp_size: read from multiple remote ranks.
            # Logically "split" own regions into per-source chunks. Hybrid
            # MLA+SSM also needs this path: MLA is replicated and read once,
            # while the SSM state is sharded across every remote TP rank.
            # We only do this once per remote (tp_size, block_size).
            self.src_xfer_handles_by_tp_ratio[split_key] = []
            if self._mixed_mem_types:
                self._dram_src_handles_by_tp_ratio[split_key] = []

            for handle_data in self._build_local_splits_from_plan(
                plan,
                src_blocks_data,
                self.num_descs * block_size_ratio,
                block_size_ratio,
                self.draft_tp_mappings.get(engine_id),
            ):
                if self._mixed_mem_types:
                    desc_is_dram = self._desc_is_dram_by_block_size[remote_block_size]
                    strided_is_dram = desc_is_dram[
                        self._strided_desc_starts(handle_data)
                    ]
                    if self._skip_dram_xfer:
                        dram_handle = None
                    else:
                        dram_handle = self.nixl_wrapper.prep_xfer_dlist(
                            "NIXL_INIT_AGENT",
                            handle_data[strided_is_dram],
                            mem_type="DRAM",
                        )
                    self._dram_src_handles_by_tp_ratio[split_key].append(dram_handle)
                    handle_data = handle_data[~strided_is_dram]
                handle = self.nixl_wrapper.prep_xfer_dlist(
                    "NIXL_INIT_AGENT",
                    _k31_reg.split_strided(handle_data, self._k31_reg_cuts),
                    mem_type=self.nixl_memory_type,
                )
                self.src_xfer_handles_by_tp_ratio[split_key].append(handle)

        ### Register remote agent memory regions
        # With homogeneous TP, D pulls the whole kv cache from corresponding rank. With
        # heterogeneous TP, prepare the descriptors by splitting the P KV cache along
        # kv_head dim, of D worker's kv_head size (D>P).
        # Eg. PTP1 DTP2 => P0 KV:[block0-KV_0 | block0-KV_1..].

        # Register all remote blocks, but only the corresponding kv heads.
        blocks_data = self._build_fa_remote(
            plan,
            nixl_agent_meta,
            block_size_ratio,
            pairs.partner,
        )
        logger.debug(
            "Created %s blocks for dst engine %s with remote rank %s and local rank %s",
            blocks_data[:, 4].sum(),
            engine_id,
            remote_tp_rank,
            self.tp_rank,
        )
        if self._has_mamba:
            logger.debug(
                "Registering remote Mamba blocks for engine %s rank %s",
                engine_id,
                remote_tp_rank,
            )
            mamba = self._build_mamba_remote(
                nixl_agent_meta, tp_ratio, transfer_info, pairs
            )
            blocks_data = np.concatenate([blocks_data, mamba])

        remote_mem_types = set(
            nixl_agent_meta.region_mem_types or [self.nixl_memory_type]
        )
        if len(remote_mem_types) != 1:
            raise NotImplementedError(
                "NIXL pull does not yet support a mixed-memory producer"
            )
        remote_mem_type = remote_mem_types.pop()
        self._k31_remote_cuts[engine_id] = nixl_agent_meta.k31_reg_cuts
        stage.xfer_side_handles[remote_tp_rank] = self.nixl_wrapper.prep_xfer_dlist(
            remote_agent_name,
            _k31_reg.split_strided(blocks_data, self._k31_remote_cuts[engine_id])
            if remote_mem_type != "DRAM"
            else blocks_data,
            mem_type=remote_mem_type,
        )
        held_draft = self._head_sharded_draft_regions & set(pairs.partner)
        if engine_id in self._sub_block_peers and held_draft:
            # On a PP peer only the last stage holds the drafter, whole.
            if held_draft != self._head_sharded_draft_regions:
                raise NotImplementedError(
                    f"NIXL sub-block draft reads: PP stage {remote_pp_rank} of "
                    f"engine {engine_id} holds only part of the draft regions"
                )
            self._register_draft_head_dlists(
                nixl_agent_meta,
                remote_agent_name,
                remote_tp_rank,
                remote_tp_size,
                remote_mem_type,
                pairs,
                remote_pp_rank,
            )
        if gather_geometry is not None and self._dcp_gather is not None:
            self._dcp_gather.setup_remote(
                engine_id, remote_agent_name, gather_geometry, pairs, remote_mem_type
            )

        return remote_agent_name

    def _add_remote_stage(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        pairs: _RegionPairs,
        pp_rank: int,
        pp_size: int,
    ) -> _RemoteStage:
        """Register one PP stage of a remote engine (the whole engine when
        `pp_size` is 1) once for all its TP ranks. `nixl_agent_meta` lists
        only the paired regions."""
        engine_id = nixl_agent_meta.engine_id
        num_regions = len(nixl_agent_meta.kv_caches_base_addr)
        stage = _RemoteStage(
            pp_rank=pp_rank,
            pairs=pairs,
            layers=sorted(
                {
                    name
                    for members in nixl_agent_meta.region_members
                    for name in members
                    if name in self._regions_by_layer
                }
            ),
            region_num_blocks=nixl_agent_meta.region_num_blocks
            or [nixl_agent_meta.num_blocks] * num_regions,
            region_group_ids=nixl_agent_meta.region_group_ids
            or (
                self.region_group_ids
                if len(self.region_group_ids) == num_regions
                else [0] * num_regions
            ),
        )
        stages = self._remote_stages.setdefault(engine_id, {})
        # Another TP rank of the stage may have registered it already.
        if stages.setdefault(pp_rank, stage).pairs != pairs:
            raise RuntimeError(
                f"The TP ranks of PP stage {pp_rank} of engine {engine_id} lay "
                "out their KV regions differently."
            )
        # Checked whenever every stage is known, so a retried handshake
        # checks again.
        if len(stages) == pp_size and sorted(
            name for s in stages.values() for name in s.layers
        ) != sorted(self._regions_by_layer):
            raise RuntimeError(
                f"The {pp_size} PP stages of engine {engine_id} do not hold "
                "every local KV layer exactly once."
            )
        return stages[pp_rank]

    def _single_remote_stage(self, engine_id: EngineId) -> _RemoteStage:
        """The only stage of a remote engine that runs PP=1."""
        (stage,) = self._remote_stages[engine_id].values()
        return stage

    def _pair_mode_pp_peer(self, nixl_agent_meta: NixlAgentMetadata) -> bool:
        """Whether a pipeline-parallel peer feeds this DCP pair-mode decoder:
        an MLA + Mamba/KDA hybrid, PP=1 here, pulled from a DCP1 producer whose
        stages register every layer page as its own region (no whole packed
        rows on either side). Per stage, layers pair by name (`_pair_regions`),
        state by slot (`_pair_ssm_regions`), the sub-block view maps the
        stage's regions through `pairs.partner`, and the pair exchange runs
        once after every stage's reads have landed (`finalize_loaded_kv`)."""
        return (
            self._dcp_pair_exchange is True
            and self._TRANSFER_MODE == "pull"
            and self.pp_size == 1
            and self._has_mamba
            and self.use_mla
            and not self._is_csa_linear
            and not self._mixed_mem_types
            and not self._packed_member_layouts
            and not nixl_agent_meta.packed_member_layouts
            and nixl_agent_meta.dcp_size == 1
            and nixl_agent_meta.pcp_size == 1
            and self.pcp_size == 1
        )

    def _check_remote_pp_supported(self, nixl_agent_meta: NixlAgentMetadata) -> None:
        """Refuse layouts that per-stage pulls from a pipeline-parallel producer
        do not support. Under HMA a stage may hold no layer of a cache group (a
        draft's group on the stages before the last); it then has no pair of
        that group, so its reads skip the group."""
        if self._pair_mode_pp_peer(nixl_agent_meta):
            return
        if (
            self._has_packed_cache
            or KVCacheLayout[nixl_agent_meta.kv_cache_layout].is_block_outermost
        ):
            raise NotImplementedError(
                "NixlConnector (pull) does not support PP with packed KV cache layouts "
                f"(local {self.kv_cache_layout}, "
                f"remote {nixl_agent_meta.kv_cache_layout}). "
                "Use supported non-packed layouts on both endpoints; "
                "NixlPushConnector has separate packed PP restrictions."
            )
        if (
            self.pp_size > 1
            or self._has_mamba
            or (self._is_hma_required and (self.use_mla or self._is_csa_linear))
            or self.dcp_size > 1
            or nixl_agent_meta.dcp_size > 1
            or self._mixed_mem_types
        ):
            raise NotImplementedError(
                "Pulling KV from a pipeline-parallel producer requires a PP=1 "
                "consumer without Mamba, DCP or mixed-memory KV caches, and HMA "
                "only for attention KV without MLA or CSA-linear caches."
            )

    def _validate_hybrid_hetero_dcp(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_size: int,
        remote_dcp_size: int,
    ) -> None:
        """Hybrid MLA+Mamba peers with different DCP sizes (e.g. a TP8/DCP8
        prefiller feeding a TP16/DCP16 decoder).

        MLA KV is matched block by block by global DCP position
        (`_apply_dcp_prefix_caching`), which needs both sides fully DCP-sharded
        (DCP == TP), the same per-rank logical block size, and one of the
        interleave modes of `_hetero_dcp_interleave_problem`: a block-sized
        interleave on each DCP-sharded side (block mode), or interleave 1 with
        the DCP pair exchange (pair mode). On a `dcp_pair_exchange` decoder an
        interleave or mode mismatch, or any problem in pair mode, raises
        `NixlPeerConfigMismatch`; otherwise problems only fail the handshake.
        Mamba state is not
        DCP-sharded and is read from the rank owning this rank's heads
        (`TPMapping` SSM sources).
        """
        local_block = self.block_size * self._physical_blocks_per_logical_kv_block
        remote_block = (
            nixl_agent_meta.block_size
            * nixl_agent_meta.physical_blocks_per_logical_kv_block
        )
        local_interleave = self.vllm_config.parallel_config.cp_kv_cache_interleave_size
        problems = []
        if not self.use_mla:
            problems.append("the attention layers must be MLA")
        if self.world_size < remote_tp_size:
            problems.append(
                f"local TP {self.world_size} must be >= remote TP {remote_tp_size}"
            )
        if self.dcp_size != self.world_size or remote_dcp_size != remote_tp_size:
            problems.append(
                "DCP must span TP on both sides "
                f"(local TP/DCP {self.world_size}/{self.dcp_size}, "
                f"remote {remote_tp_size}/{remote_dcp_size})"
            )
        if self.pcp_size > 1 or nixl_agent_meta.pcp_size > 1:
            problems.append("PCP is not supported")
        if local_block != remote_block:
            problems.append(
                f"per-rank block sizes differ (local {local_block}, remote "
                f"{remote_block}); set the same --block-size on both"
            )
        pair_mode = self._is_dcp_pair_peer(nixl_agent_meta, remote_dcp_size)
        interleave_problem = self._hetero_dcp_interleave_problem(
            nixl_agent_meta, remote_dcp_size
        )
        if interleave_problem is not None:
            problems.append(interleave_problem)
        if problems:
            # A pair-mode decoder stops on an interleave or mode mismatch, or
            # on any problem with a pair peer; otherwise (and in stock) the
            # handshake fails and its requests recompute or fail.
            fatal = self._dcp_pair_exchange is True and (
                pair_mode or interleave_problem is not None
            )
            error = NixlPeerConfigMismatch if fatal else RuntimeError
            raise error(
                "Hybrid MLA+Mamba NIXL transfers with different DCP sizes "
                f"(local={self.dcp_size}, remote={remote_dcp_size}): "
                + "; ".join(problems)
                + "."
            )
        logger.info_once(
            "Hybrid MLA+Mamba NIXL transfer with heterogeneous DCP: local "
            "TP/DCP %d/%d, remote %d/%d, per-rank block %d, interleave %d (%s "
            "mode).",
            self.world_size,
            self.dcp_size,
            remote_tp_size,
            remote_dcp_size,
            local_block,
            local_interleave,
            "pair" if pair_mode else "block",
        )

    def _is_dcp_pair_peer(
        self, nixl_agent_meta: NixlAgentMetadata, remote_dcp_size: int
    ) -> bool:
        """Whether this decoder pulls from the peer in DCP pair mode: interleave
        1 on both sides, the same per-rank block (after the sub-block view of a
        larger remote block, `_sub_block_remote_meta`), no PCP, local DCP = R x
        remote DCP with R a power of two (2, 4, ...), and pull mode with
        `dcp_pair_exchange` on. Partner decoder ranks then swap half-blocks
        after the reads, in log2(R) stages."""
        local_block = self.block_size * self._physical_blocks_per_logical_kv_block
        remote_block = (
            nixl_agent_meta.block_size
            * nixl_agent_meta.physical_blocks_per_logical_kv_block
        )
        local_interleave = self.vllm_config.parallel_config.cp_kv_cache_interleave_size
        return (
            self._dcp_pair_exchange is True
            and self._TRANSFER_MODE == "pull"
            and local_interleave == 1
            # A DCP-1 peer never shards by its interleave.
            and (
                remote_dcp_size == 1
                or nixl_agent_meta.cp_kv_cache_interleave_size == 1
            )
            and self.dcp_size % remote_dcp_size == 0
            and _is_pow2_ratio(self.dcp_size // remote_dcp_size)
            and local_block == remote_block
            and self.pcp_size == nixl_agent_meta.pcp_size == 1
        )

    def _hetero_dcp_interleave_problem(
        self, nixl_agent_meta: NixlAgentMetadata, remote_dcp_size: int
    ) -> str | None:
        """Why peers with different DCP sizes cannot pair their attention
        blocks, or None when one of two modes applies.

        Block mode: each DCP-sharded side's interleave equals its per-rank
        block, so a block holds one interleave chunk and blocks match by global
        position. Pair mode: see `_is_dcp_pair_peer`.
        """
        local_block = self.block_size * self._physical_blocks_per_logical_kv_block
        remote_block = (
            nixl_agent_meta.block_size
            * nixl_agent_meta.physical_blocks_per_logical_kv_block
        )
        local_interleave = self.vllm_config.parallel_config.cp_kv_cache_interleave_size
        remote_interleave = nixl_agent_meta.cp_kv_cache_interleave_size
        block_mode = (self.dcp_size == 1 or local_interleave == local_block) and (
            remote_dcp_size == 1 or remote_interleave == remote_block
        )
        if block_mode or self._is_dcp_pair_peer(nixl_agent_meta, remote_dcp_size):
            return None
        return (
            "cp_kv_cache_interleave_size must equal the per-rank block size on "
            "each DCP-sharded side, or be 1 on both sides with the same per-rank "
            "block, no PCP, local DCP = remote DCP x 2^k (k >= 1), pull mode and "
            f"dcp_pair_exchange on (local: DCP {self.dcp_size}, PCP "
            f"{self.pcp_size}, interleave {local_interleave}, block {local_block}, "
            f"{self._TRANSFER_MODE} mode, dcp_pair_exchange "
            f"{'on' if self._dcp_pair_exchange else 'off'}; remote: DCP "
            f"{remote_dcp_size}, PCP {nixl_agent_meta.pcp_size}, interleave "
            f"{_describe_interleave(remote_interleave)}, block {remote_block})"
        )

    def _head_sharded_draft_dcp_problem(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_dcp_size: int,
        tp_ratio: int,
        block_size_ratio: int,
        local_region_ids: Sequence[int] | None = None,
    ) -> str | None:
        """Why a head-sharded draft's KV cannot be pulled from a peer when
        either side runs DCP, or None.

        A drafter at DCP 1 (`_dcp_replicated_draft_groups`) holds every token
        of its heads on every rank: each rank reads its heads' slice from their
        owner by TP, its blocks paired by position from the end, whatever the
        DCP sizes. That needs the peer's draft unsharded too, local TP >= remote
        TP, pull mode and, unless TP and DCP sizes match, equal blocks. Any
        other draft KV pairs ranks 1:1, so needs equal TP and DCP sizes.
        `local_region_ids` gives the local region each (selected) remote
        region pairs with.
        """
        homogeneous = tp_ratio == 1 and self.dcp_size == remote_dcp_size
        replicated_regions = {
            region
            for g in self._dcp_replicated_draft_groups
            for region in self._group_region_indices[g] or ()
        }
        if not self._head_sharded_draft_regions <= replicated_regions:
            if homogeneous:
                return None
            return "a draft that DCP shards needs equal TP and DCP sizes"
        if self._TRANSFER_MODE != "pull" and not homogeneous:
            return "push mode pairs ranks 1:1, so needs equal TP and DCP sizes"
        remote_sharded = nixl_agent_meta.region_dcp_sharded
        if remote_sharded is None:
            if homogeneous:
                # The peer runs the same TP and DCP sizes, so lays it out alike.
                return None
            return "the peer does not advertise its DCP-sharded regions"
        partners = local_region_ids or range(len(remote_sharded))
        sharded = sorted(
            local
            for remote, local in enumerate(partners)
            if local in replicated_regions
            and (remote >= len(remote_sharded) or remote_sharded[remote])
        )
        if remote_dcp_size > 1 and sharded:
            return (
                f"DCP shards the peer's draft regions (local {sharded}), which hold "
                "every token on this rank (the drafter must run at DCP 1 on both "
                "sides)"
            )
        if tp_ratio < 0:
            return "local TP must be >= remote TP"
        if block_size_ratio != 1 and not homogeneous:
            return (
                f"the per-rank blocks differ (local {self.block_size}, remote "
                f"{nixl_agent_meta.block_size} tokens)"
            )
        return None

    def _validate_mamba_state_geometry(self, nixl_agent_meta: NixlAgentMetadata):
        """Fail the handshake when the peers' Mamba state pages differ.

        The state is sharded over TP on dim 0, so dim 0 is compared as a global
        size and every other dim must match. Conv rows count the speculative
        columns, so e.g. a prefiller with 3 speculative tokens paired with a
        decoder with 7 is rejected here instead of transferring misaligned conv
        state.
        """
        local = self._mamba_state_geometry
        remote = nixl_agent_meta.mamba_state_geometry
        if local is None:
            return
        if remote is None:
            logger.warning(
                "Remote engine %s does not advertise its Mamba state geometry; "
                "skipping the check.",
                nixl_agent_meta.engine_id,
            )
            return
        local_tp, local_shapes, local_dtypes = local
        remote_tp, remote_shapes, remote_dtypes = remote
        local_global = [[s[0] * local_tp, *s[1:]] for s in local_shapes]
        remote_global = [[s[0] * remote_tp, *s[1:]] for s in remote_shapes]
        if local_global != remote_global or list(local_dtypes) != list(remote_dtypes):
            raise RuntimeError(
                "NIXL handshake with engine "
                f"{nixl_agent_meta.engine_id} rejected: Mamba state geometry "
                f"differs (global shapes local {local_global} vs remote "
                f"{remote_global}; dtypes local {list(local_dtypes)} vs remote "
                f"{list(remote_dtypes)}). Conv rows include the speculative "
                "columns: check that both sides use the same "
                "num_speculative_tokens and mamba_ssm_cache_dtype."
            )

    def _validate_remote_agent_handshake(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_size: int,
        remote_dcp_size: int = 1,
        local_region_ids: Sequence[int] | None = None,
    ):
        """Validate the remote agent handshake metadata ensuring the
        invariants hold true.

        `local_region_ids` gives a local region each remote region pairs
        with; remote region `i` pairs with local region `i` without it.
        """
        remote_engine_id = nixl_agent_meta.engine_id

        assert self.transfer_topo is not None
        remote_info = self.transfer_topo.get_engine_info(remote_engine_id)
        assert remote_info.remote_tp_size == remote_tp_size
        assert remote_info.remote_dcp_size == remote_dcp_size
        # DCP sizes must divide one another; this is what keeps the
        # read-slicing math in pull_worker a closed form.
        assert (
            self.dcp_size % remote_dcp_size == 0 or remote_dcp_size % self.dcp_size == 0
        ), (
            f"DCP sizes must divide one another: local={self.dcp_size}, "
            f"remote={remote_dcp_size} (engine {remote_engine_id})."
        )
        # Gather pairs (dcp_gather.py) read whole prefill pages through the
        # staging buffer; their state pages pair 1:1 by logical block.
        gather = self._dcp_gather is not None and self._dcp_gather.has_engine(
            remote_engine_id
        )
        if self.dcp_size != remote_dcp_size and not gather:
            if self._has_mamba:
                self._validate_hybrid_hetero_dcp(
                    nixl_agent_meta, remote_tp_size, remote_dcp_size
                )
            elif self._dcp_pair_exchange is True and (
                problem := self._hetero_dcp_interleave_problem(
                    nixl_agent_meta, remote_dcp_size
                )
            ):
                # A pair-mode decoder: across DCP sizes blocks pair by global
                # position (_apply_dcp_prefix_caching), which needs block mode
                # or pair mode; any other interleave would scramble tokens.
                raise NixlPeerConfigMismatch(
                    "NIXL transfers with different DCP sizes (local="
                    f"{self.dcp_size}, remote={remote_dcp_size}): {problem}."
                )
        if self._has_mamba:
            self._validate_mamba_state_geometry(nixl_agent_meta)
        if self._dcp_replicated_groups and (
            self.dcp_size > 1 or (remote_dcp_size > 1 and self._TRANSFER_MODE != "pull")
        ):
            raise NotImplementedError(
                "NIXL with a DCP-replicated MLA draft cache only supports "
                "pulling from a DCP prefill into a non-DCP decode: "
                f"local DCP={self.dcp_size}, remote DCP={remote_dcp_size}, "
                f"transfer_mode={self._TRANSFER_MODE}."
            )

        tp_ratio = self.transfer_topo.tp_ratio(remote_tp_size)
        block_size_ratio = self.transfer_topo.block_size_ratio(
            nixl_agent_meta.block_size
        )
        # num_kv_heads > tp_size with P_TP > D_TP not supported for non-mamba.
        # Mamba models can have replicated FA KV with tp_ratio < 0.
        # MLA models do not need to handle kv replication.
        if not self.use_mla and not self._has_mamba:
            assert not (
                tp_ratio < 0 and self.transfer_topo.is_kv_replicated(remote_engine_id)
            )
        has_draft_regions = bool(self._head_sharded_draft_regions)
        draft_local_heads = draft_remote_heads = 1
        if has_draft_regions:
            assert self._head_sharded_draft_kv_heads is not None
            draft_local_heads = max(
                1, self._head_sharded_draft_kv_heads // self.transfer_topo.tp_size
            )
            draft_remote_heads = max(
                1, self._head_sharded_draft_kv_heads // remote_tp_size
            )
            # A hybrid target already reads its SSM state from every source
            # rank, so the draft's heads can be gathered from them too.
            if tp_ratio < 0 and not self._has_mamba:
                raise NotImplementedError(
                    "NIXL head-sharded draft KV under an MLA target requires "
                    "local TP >= remote TP (unless the target is hybrid): "
                    f"local TP={self.transfer_topo.tp_size}, "
                    f"remote TP={remote_tp_size}, "
                    f"local DCP={self.dcp_size}, remote DCP={remote_dcp_size}, "
                    f"transfer_mode={self._TRANSFER_MODE}."
                )
            if (self.dcp_size > 1 or remote_dcp_size > 1) and (
                problem := self._head_sharded_draft_dcp_problem(
                    nixl_agent_meta,
                    remote_dcp_size,
                    tp_ratio,
                    block_size_ratio,
                    local_region_ids,
                )
            ):
                # Pair mode keeps no per-request fallback (see
                # _validate_hybrid_hetero_dcp).
                error = (
                    NixlPeerConfigMismatch
                    if self._is_dcp_pair_peer(nixl_agent_meta, remote_dcp_size)
                    else NotImplementedError
                )
                raise error(
                    "NIXL head-sharded draft KV under an MLA target with DCP "
                    f"(local TP/DCP {self.transfer_topo.tp_size}/{self.dcp_size}, "
                    f"remote {remote_tp_size}/{remote_dcp_size}, "
                    f"transfer_mode={self._TRANSFER_MODE}): {problem}."
                )

        remote_physical_per_logical = (
            nixl_agent_meta.physical_blocks_per_logical_kv_block
        )
        if self._splits_padded_kernel_rows and (
            tp_ratio != 1
            or self.dcp_size != remote_dcp_size
            or block_size_ratio != 1
            or remote_physical_per_logical != self._physical_blocks_per_logical_kv_block
        ):
            # A page of a padded row is a byte range, not a token range, so it
            # names the same KV only on a peer with an identical row layout.
            raise NotImplementedError(
                "NIXL kernel rows ending in padding require matching TP, DCP and "
                "block sizes on both peers."
            )
        if (
            (self.dcp_size > 1 or remote_dcp_size > 1)
            and not gather
            and not all(
                stage.pairs.groups_match
                for stage in self._remote_stages[remote_engine_id].values()
            )
            and (
                self._physical_blocks_per_logical_kv_block != 1
                or remote_physical_per_logical != 1
            )
        ):
            raise NotImplementedError(
                "DCP region pulls require matching logical and physical block sizes"
            )
        # DCP shards tokens across ranks at the logical block size, and reads
        # pair blocks by logical position.
        if (
            (self.dcp_size > 1 or remote_dcp_size > 1)
            and not gather
            and (
                self.block_size * self._physical_blocks_per_logical_kv_block
                != nixl_agent_meta.block_size * remote_physical_per_logical
            )
        ):
            raise NotImplementedError("DCP requires matching P/D logical block sizes")
        if (
            self._has_mamba
            and remote_physical_per_logical
            != self._physical_blocks_per_logical_kv_block
            and self.vllm_config.cache_config.enable_prefix_caching
        ):
            raise RuntimeError(
                "Prefix caching with heterogeneous physical_blocks_per_logical "
                "is not supported for Mamba hybrid models. "
                f"Local: {self._physical_blocks_per_logical_kv_block}, "
                f"Remote: {remote_physical_per_logical}. "
                "Disable prefix caching with --disable-prefix-caching."
            )

        if block_size_ratio != 1:
            # Heterogeneous block sizes transfer at remote-block granularity;
            # the untransferred tail of the last local attention block is
            # zeroed in the receive post-process, and mamba state pages
            # transfer 1:1 (never sub-split).
            assert not self.use_host_buffer, (
                "Heterogeneous block sizes are not supported with host buffer"
            )
        kv_cache_layout = (
            self.kv_cache_layout
            if not self.use_host_buffer
            else self.host_buffer_kv_cache_layout
        )
        if not self.use_mla and nixl_agent_meta.kv_cache_layout != kv_cache_layout:
            if (
                self.kv_transfer_config.enable_permute_local_kv
                and nixl_agent_meta.kv_cache_layout == "LBHNC"
                and kv_cache_layout == "LBNHC"
            ):
                logger.info(
                    "Remote is LBHNC and local is LBNHC, enabled additional permute "
                    "on local device KV."
                )
                assert not self._is_hma_required, (
                    "HMA does not support block size post processing"
                )
                self.enable_permute_local_kv = True
            else:
                raise RuntimeError(
                    "Heterogeneous TP expects same kv_cache_layout (local "
                    f"{kv_cache_layout}, remote {nixl_agent_meta.kv_cache_layout}). "
                    "Or enable experimental feature to receive LBHNC into a local "
                    "LBNHC cache by setting 'enable_permute_local_kv'=True "
                    "in --kv-transfer-config."
                )
        # if remote_agent used attn is not same as local,
        # hint heterogenuous attn post process
        if (
            nixl_agent_meta.attn_backend_name != self.backend_name
            and self.backend_name in ["CPU_ATTN"]
        ):
            if self._is_hma_required:
                raise RuntimeError(
                    "heterogeneous attn post process is not supported with HMA"
                )
            logger.info(
                "[Experimental] CPU_ATTN backend is used, "
                "hint heterogeneous attn post process"
            )
            self.enable_heterogeneous_attn_post_process = True

        # Heterogeneous TP requires head-splitting, which only works with
        # block-contiguous layouts (e.g. LBHNC). MLA and replicated-KV cases
        # don't split on heads. Mamba doesn't support heterogeneous TP.
        if (
            abs(tp_ratio) != 1
            and not self.use_mla
            and not self.transfer_topo.is_kv_replicated(remote_engine_id)
            and not KVCacheLayout[kv_cache_layout].is_block_contiguous
            and not self.enable_permute_local_kv
        ):
            raise RuntimeError(
                "Heterogeneous TP head-dimension splitting requires contiguous heads. "
                "Use a block-contiguous layout (e.g. LBHNC) on the prefill side."
            )
        # The MLA exemption above does not cover a head-sharded draft, which
        # slices the prefill draft block by head.
        if (
            has_draft_regions
            and draft_remote_heads != draft_local_heads
            and (
                nixl_agent_meta.kv_cache_layout != kv_cache_layout
                or not KVCacheLayout[kv_cache_layout].is_block_contiguous
            )
        ):
            raise RuntimeError(
                "Head-sharded draft KV under an MLA target needs the same "
                "block-contiguous kv_cache_layout (e.g. LBHNC) on prefill and "
                f"decode, got local={kv_cache_layout}, "
                f"remote={nixl_agent_meta.kv_cache_layout}."
            )

        # NVFP4 pages store all heads' data before all heads' scales, so a
        # head's bytes are not a contiguous slice of the page, unless the
        # backend lays out the page by KV head.
        if (
            not self.use_mla
            and self.transfer_topo.local_physical_heads
            != max(1, self.transfer_topo.total_num_kv_heads // remote_tp_size)
            and any(
                isinstance(spec, AttentionSpec)
                and spec.kv_quant_mode.is_nvfp4
                and not spec.kv_head_major_slots
                for spec in self._layer_specs.values()
            )
        ):
            raise RuntimeError(
                "NIXL KV-head re-sharding is not supported for NVFP4 KV cache "
                f"(local TP {self.transfer_topo.tp_size}, remote TP "
                f"{remote_tp_size}). Use matching TP sizes on prefill and decode."
            )

        # Per-region block_len validation enforcing the P/D invariant.
        # REPLICATE regions (MLA, or a whole-model MLA / replicated-KV transfer)
        # only allow the number of blocks to differ; SPLIT regions scale with
        # the per-rank KV head ratio rather than the raw tp_ratio, because GQA
        # replication caps per-rank heads at 1 when tp > total_kv_heads
        # (issue #45330). Mamba uses the ssm_sizes counterpart, so skip here.
        local_regions = local_region_ids or range(len(self.block_len_per_layer))
        if gather:
            # The prefill's pages hold DCP x our tokens (checked per region by
            # DcpGather.setup_remote); state pages go by ssm_sizes as usual.
            pass
        elif self._has_mamba and self.use_mla:
            # Hybrid MLA+SSM (e.g. KimiLinear's KDA+MLA): regions are
            # kernel-granularity views of the mamba-unified page. The MLA
            # per-token page is TP-independent, so the block lengths must
            # match up to the kernel block size ratio even under
            # heterogeneous TP (remote kernel blocks may be smaller).
            # SSM geometry is validated via ssm_sizes/conv offsets instead.
            # A head-sharded draft's blocks also scale with its heads per rank.
            local_lens = [self.block_len_per_layer[r] for r in local_regions]
            assert len(local_lens) == len(nixl_agent_meta.block_lens), (
                "Hybrid MLA regions must pair one to one between P and D: "
                f"local={local_lens}, remote={nixl_agent_meta.block_lens}."
            )
            remote_lens = [
                block_len * block_size_ratio * draft_local_heads // draft_remote_heads
                if local_region in self._head_sharded_draft_regions
                else block_len * block_size_ratio
                for local_region, block_len in zip(
                    local_regions, nixl_agent_meta.block_lens
                )
            ]
            if self._has_packed_cache:
                # Block-outermost pages: an SSM region is the per-rank state,
                # which scales with 1/TP (validated through ssm_sizes and the
                # Mamba state geometry). Compare the attention regions only.
                ssm = set(self._ssm_region_indices)
                attention = [i for i, r in enumerate(local_regions) if r not in ssm]
                local_lens = [local_lens[i] for i in attention]
                remote_lens = [remote_lens[i] for i in attention]
            assert local_lens == remote_lens, (
                "Hybrid MLA kernel-granularity block lengths must match "
                f"between P and D (block_size_ratio={block_size_ratio}): "
                f"local={local_lens}, remote={nixl_agent_meta.block_lens}."
            )
        elif not self._has_mamba:
            assert len(local_regions) == len(nixl_agent_meta.block_lens), (
                "Number of KV layers must match between prefill and decode"
            )
            model_replicated = self.use_mla or self.transfer_topo.is_kv_replicated(
                remote_engine_id
            )
            total_kv_heads = self.transfer_topo.total_num_kv_heads
            for i, region_idx in enumerate(local_regions):
                local_len = self.block_len_per_layer[region_idx]
                remote_len = nixl_agent_meta.block_lens[i]
                if region_idx in self._head_sharded_draft_regions:
                    replicated = False
                    local_heads = draft_local_heads
                    remote_heads = draft_remote_heads
                else:
                    replicated = model_replicated or self._is_region_replicated(
                        region_idx
                    )
                    local_heads = self.transfer_topo.local_physical_heads
                    remote_heads = max(1, total_kv_heads // remote_tp_size)
                if replicated:
                    assert local_len // block_size_ratio == remote_len, (
                        "KV cache sizes must match between P and D when "
                        f"replicated (region {i}: local={local_len}, "
                        f"remote={remote_len}, bsr={block_size_ratio})."
                    )
                elif tp_ratio > 0:
                    assert (
                        remote_len
                        == (local_len * remote_heads // local_heads) // block_size_ratio
                    ), (
                        f"SPLIT region {i}: remote P KV block_len {remote_len} "
                        f"must equal local {local_len} * remote_heads "
                        f"{remote_heads} // local_heads {local_heads} "
                        f"// block_size_ratio {block_size_ratio}."
                    )
                else:
                    assert block_size_ratio == 1, (
                        "Different local/remote block sizes are not supported "
                        "when P TP > D TP."
                    )
                    assert remote_len == local_len * remote_heads // local_heads, (
                        f"SPLIT region {i}: remote P KV block_len {remote_len} "
                        f"must equal local {local_len} * remote_heads "
                        f"{remote_heads} // local_heads {local_heads}."
                    )

        # TP workers that handhshake with same remote have same #blocks.
        assert self.dst_num_blocks[remote_engine_id] == nixl_agent_meta.num_blocks
        assert len(nixl_agent_meta.kv_caches_base_addr) == len(local_regions)
        num_remote_regions = len(nixl_agent_meta.kv_caches_base_addr)
        if nixl_agent_meta.region_num_blocks is not None:
            assert len(nixl_agent_meta.region_num_blocks) == num_remote_regions
        assert len(nixl_agent_meta.block_strides) == num_remote_regions
        assert all(
            stride >= block_len
            for stride, block_len in zip(
                nixl_agent_meta.block_strides,
                nixl_agent_meta.block_lens,
                strict=True,
            )
        )
        if nixl_agent_meta.region_group_ids is not None:
            assert len(nixl_agent_meta.region_group_ids) == num_remote_regions
        if nixl_agent_meta.region_mem_types is not None:
            assert len(nixl_agent_meta.region_mem_types) == num_remote_regions

    def sync_recved_kv_to_device(self, req_id: str, meta: ReqMeta):
        """Copy recved kv from host buffer to device."""
        assert self.use_host_buffer
        assert self.copy_blocks is not None

        local_block_ids = meta.local_physical_block_ids
        # The h2d block copies below are intentionally synchronous.
        with gpu_sync_allowed():
            # NIXL fills each layer's host buffer only at its own group's
            # blocks, and layers of different groups share device tensors.
            for group, block_ids in zip(
                self.kv_cache_config.transfer_groups, local_block_ids
            ):
                self.copy_blocks(
                    {n: self.host_xfer_buffers[n] for n in group.layer_names},
                    {n: self.device_kv_caches[n] for n in group.layer_names},
                    block_ids,
                    block_ids,
                    "h2d",
                )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "synced recved kv of request[%s] to device kv buffer,"
                "local_block_ids: %s. ",
                req_id,
                ",".join(map(str, local_block_ids)),
            )

    def save_kv_to_host(self, metadata: NixlConnectorMetadata):
        """Copy kv from device to host buffer."""
        assert self.use_host_buffer
        assert self.copy_blocks is not None

        # The d2h block copies below are intentionally synchronous.
        with gpu_sync_allowed():
            for req_id, meta in metadata.reqs_to_save.items():
                meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                    meta.local_block_ids, self._physical_blocks_per_logical_kv_block
                )
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "save_load_kv for request[%s] to host xfer buffer."
                        "local_block_ids: %s. ",
                        req_id,
                        ",".join(map(str, meta.local_physical_block_ids)),
                    )
                # blocking
                block_ids = [
                    block_id
                    for group in meta.local_physical_block_ids
                    for block_id in group
                ]
                self.copy_blocks(
                    self.device_kv_caches,
                    self.host_xfer_buffers,
                    block_ids,
                    block_ids,
                    "d2h",
                )

    def post_process_device_kv_on_receive(
        self,
        block_size_ratio: int,
        block_ids_list: list[tuple[int, list[int], range]],
        convert: bool = True,
    ):
        """Post process device kv cache after receiving from remote.

        3 types of conversion supported (`convert`):
            * kv_cache_postprocess_layout => convert from HND to NHD
            * kv_cache_postprocess_blksize => convert from small block size
              to large block size
            * kv_cache_postprocess_blksize_and_layout => convert from small
              block size to large block size and convert from HND to NHD

        The transfer only covers `covered_sub_blocks` remote-sized
        sub-blocks of each request's local attention blocks; the rest was
        clipped when pairing local and remote blocks from the last token
        (`_pair_blocks_by_last_token`). Those blocks were
        excluded from the scheduler's alloc-time KV zeroing (which would race
        the RDMA write), so everything outside the covered range is zeroed here.
        Stale bytes would otherwise surface as garbage or NaNs once decode
        grows into the untransferred tail.
        """
        if len(self.device_kv_caches) == 0:
            return
        assert block_size_ratio >= 1, "Only nP < nD supported currently."
        assert self.transfer_topo is not None
        if not convert:
            logger.debug(
                "Post-processing device kv cache on receive by zeroing "
                "untransferred blocks."
            )
        elif self.enable_permute_local_kv and block_size_ratio > 1:
            logger.debug(
                "Post-processing device kv cache on receive by converting "
                "block_size with %sx bigger and permuting layout from HND"
                " to NHD.",
                block_size_ratio,
            )
        elif self.enable_permute_local_kv:
            logger.debug(
                "Post-processing device kv cache on receive by permuting layout"
                "from HND to NHD."
            )
        else:
            logger.debug(
                "Post-processing device kv cache on receive by converting "
                "block_size with %sx bigger.",
                block_size_ratio,
            )

        for group, block_ids, covered_sub_blocks in block_ids_list:
            attn_caches = [
                self.device_kv_caches[name]
                for name in self.kv_cache_config.transfer_groups[group].layer_names
            ]
            # Blocks the transfer didn't write: the token tail of the last
            # partially covered block, then everything beyond it, and the token
            # head of the first one, then everything before it.
            covered_blocks, sub_blocks_in_last = divmod(
                covered_sub_blocks.stop, block_size_ratio
            )
            first_stale = covered_blocks + (1 if sub_blocks_in_last else 0)
            head_blocks, sub_blocks_in_head = divmod(
                covered_sub_blocks.start, block_size_ratio
            )
            has_stale = head_blocks > 0 or first_stale < len(block_ids)
            indices = None
            if convert or has_stale:
                indices = async_tensor_h2d(block_ids, attn_caches[0].device, torch.long)

            if convert:
                for cache in attn_caches:
                    if self.enable_permute_local_kv:
                        kv_postprocess_blksize_and_layout_on_receive(
                            cache, indices, block_size_ratio
                        )
                    elif KVCacheLayout[self.kv_cache_layout].is_block_contiguous:
                        # Token-major blocks get the sub-blocks in token order.
                        kv_postprocess_blksize_on_receive(
                            cache, indices, block_size_ratio
                        )

            if sub_blocks_in_last:
                last_block_id = block_ids[covered_blocks]
                for cache in attn_caches:
                    # Attention caches are [B, H, N, C]: tokens on dim 2.
                    sub_block_tokens = cache.shape[2] // block_size_ratio
                    zero_from = sub_blocks_in_last * sub_block_tokens
                    cache[last_block_id, :, zero_from:].zero_()
            if sub_blocks_in_head:
                for cache in attn_caches:
                    sub_block_tokens = cache.shape[2] // block_size_ratio
                    zero_to = sub_blocks_in_head * sub_block_tokens
                    cache[block_ids[head_blocks], :, :zero_to].zero_()
            if has_stale:
                assert indices is not None
                stale_ids = torch.cat((indices[:head_blocks], indices[first_stale:]))
                for cache in attn_caches:
                    cache.index_fill_(0, stale_ids, 0)

    def post_process_device_kv_on_receive_heterogeneous_attn(
        self, block_ids: list[int]
    ):
        """Post process device kv cache after receiving from remote
        for heterogeneous attention.
        """
        assert self.enable_heterogeneous_attn_post_process

        indices = torch.tensor(block_ids, device=self.device_type, dtype=torch.long)

        for _, cache_or_caches in self.device_kv_caches.items():
            current_platform.pack_kv_cache(
                kv_cache=cache_or_caches,
                indices=indices,
            )

    def _leaves_dram_xfer_to_host_leader(self) -> bool:
        """Whether this rank leaves the DRAM regions' NIXL work to its node's
        HiSparse host leader.

        A HiSparse host pool shared by a node's TP ranks (one mmap per node)
        is registered with NIXL and filled by the node's host leader alone:
        every rank would otherwise register the same pages on every NIC and
        READ the same host KV into them. Private pools are unaffected.
        """
        if not (
            self._mixed_mem_types and self.kv_cache_config.hisparse_shared_host_pool
        ):
            return False
        leader = get_hisparse_host_leader_rank(self.vllm_config, self.tp_rank)
        skip = self.tp_rank != leader
        logger.info(
            "HiSparse host pool: NIXL DRAM registration and reads on host "
            "leader TP rank %d only (tp_rank=%d, skip=%s)",
            leader,
            self.tp_rank,
            skip,
        )
        return skip

    def _zero_region_blocks(self, block_ids: BlockIds) -> None:
        """Clear clipped physical pages in their owning region only."""
        if not any(block_ids):
            return
        bases = self.kv_caches_base_addr[self.engine_id][self.tp_rank]
        for region, blocks in enumerate(block_ids):
            if not blocks:
                continue
            if self._skip_dram_xfer and self.region_mem_types[region] == "DRAM":
                # The shared pool is the node's host leader's to write.
                continue
            cache = self.device_kv_caches[self.region_names[region]]
            storage = cache.untyped_storage()
            pages = torch.empty(0, dtype=torch.uint8, device=cache.device).set_(
                storage,
                bases[region] - storage.data_ptr(),
                (self.region_num_blocks[region], self.block_len_per_layer[region]),
                (self.block_stride_per_layer[region], 1),
            )
            for block in blocks:
                pages[block].zero_()

    def _page_zeroable_groups(self) -> tuple[int, ...]:
        """Transfer groups whose pages a pull may leave unwritten: the device
        attention groups (state groups transfer whole state slots)."""
        groups = []
        for g, group in enumerate(self.kv_cache_config.transfer_groups):
            if (
                not _is_attention_spec(self._group_spec_types[g])
                or group.host_resident
            ):
                continue
            if any(
                name in self.device_kv_caches
                and self.device_kv_caches[name].device.type != "cpu"
                for name in group.layer_names
            ):
                groups.append(g)
        return tuple(groups)

    def _get_page_zeroer(self) -> PageZeroer | None:
        """The segment table over the device views of the attention groups,
        built on first use."""
        if self._page_zeroer is None and self._page_zero_groups:
            caches_by_group: dict[int, list[torch.Tensor]] = {}
            flat_page_bytes: dict[int, list[int | None]] = {}
            for g in self._page_zero_groups:
                group = self.kv_cache_config.transfer_groups[g]
                names = [
                    name
                    for name in group.layer_names
                    if name in self.device_kv_caches
                    and self.device_kv_caches[name].device.type != "cpu"
                ]
                caches_by_group[g] = [self.device_kv_caches[name] for name in names]
                # Only a flat 1-D view needs it: its own layer's kernel page, as
                # registration computes it (the group's page_size_bytes sums
                # every layer of the group).
                flat_page_bytes[g] = [
                    self._layer_specs[name].page_size_bytes
                    // self._physical_blocks_per_logical_kv_block
                    if self.device_kv_caches[name].ndim == 1
                    else None
                    for name in names
                ]
            self._page_zeroer = PageZeroer(caches_by_group, flat_page_bytes)
        return self._page_zeroer

    def _queue_unwritten_zeroing(
        self,
        req_id: str,
        meta: ReqMeta,
        written: list[set[int]],
        block_size_ratio: int,
    ) -> None:
        """Queue the attention blocks the posted reads of a pull leave unwritten.

        The scheduler skipped their alloc-time zeroing, since the pull was to
        fill them. The reads never touch them, so they can be zeroed now, while
        the transfer is in flight. With a host buffer they are deferred: the
        h2d sync at completion would copy the stale host pages back. A pull
        that writes every block it was given queues nothing.
        """
        if not self._page_zero_groups:
            return
        local = meta.local_physical_block_ids
        ids = {
            g: blocks
            for g in self._page_zero_groups
            if g < len(local)
            and g < len(written)
            and (blocks := unwritten_blocks(local[g], written[g], block_size_ratio))
        }
        if not ids:
            return
        if self.use_host_buffer:
            meta.unwritten_blocks = ids
            return
        assert self._unwritten_batch is not None and self._fresh_zeroed_reqs is not None
        for g, blocks in ids.items():
            self._unwritten_batch.setdefault(g, []).extend(blocks)
        self._fresh_zeroed_reqs.add(req_id)

    def _flush_unwritten_zeroing(self) -> None:
        """Zero the queued blocks in one launch per group, off the main stream."""
        if not self._unwritten_batch:
            return
        batch, self._unwritten_batch = self._unwritten_batch, {}
        zeroer = self._get_page_zeroer()
        if zeroer is None:
            return
        logger.info_once(
            "NIXL pull: zeroing local attention blocks the pull leaves unwritten "
            "(first batch: %d kernel blocks)",
            sum(len(ids) for ids in batch.values()),
        )
        zeroer.zero_async(batch)

    def get_transfer_results(self) -> KVConnectorTransferResults:
        """Get transfers that completed on this specific worker.

        The scheduler process (via the MultiprocExecutor) will use this output
        to track which workers are done.
        """
        self._raise_peer_config_mismatch()
        assert self.transfer_topo is not None
        self._k31h_poll_recvs()  # [KV-harden]
        done_sending = self._get_new_notifs()
        done_recving, newly_failed = self._pop_done_transfers(self._recving_transfers)
        if newly_failed:
            self._recv_failures.update(newly_failed)
        if self._dcp_gather is not None:
            self._dcp_gather.advance(done_recving, newly_failed)

        done_sending.update(self._replicated_pcp_done_sending)
        self._replicated_pcp_done_sending.clear()
        done_sending.update(self._expired_send_reqs)
        self._expired_send_reqs.clear()

        # Process receive failures reported by background threads. Each
        # producer already recorded a specific metric (handshake or
        # notification), so only the failure bookkeeping runs here.
        while not self._failed_recv_reqs.empty():
            try:
                req_id = self._failed_recv_reqs.get_nowait()
            except queue.Empty:
                break
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )

        failed_recv_reqs: set[ReqId] = set()
        if self._recv_failures:
            # Keep failure bookkeeping independent of healthy request count.
            for req_id in tuple(self._recv_failures):
                if req_id not in self._recving_metadata:
                    self._recv_failures.remove(req_id)
                elif req_id not in self._recving_transfers:
                    self._recv_failures.remove(req_id)
                    failed_recv_reqs.add(req_id)
            done_recving.update(failed_recv_reqs)
        # KV read while the remote may have released the blocks must not be used.
        failed_recv_reqs |= self._get_lease_lapsed_recvs(
            done_recving - failed_recv_reqs
        )

        if len(done_sending) > 0 or len(done_recving) > 0:
            logger.debug(
                "Rank %s, get_finished: %s requests done sending "
                "and %s requests done recving (%s failed)",
                self.tp_rank,
                len(done_sending),
                len(done_recving),
                len(failed_recv_reqs),
            )

        block_ids_for_blocksize_post_process = defaultdict(list)
        block_ids_for_heterogeneous_attn_post_process = list[list[int]]()
        direct_device_recving = set[str]()
        post_processed = set[str]()
        for req_id in done_recving:
            # clean up metadata for completed requests
            meta = self._recving_metadata.pop(req_id, None)
            assert meta is not None, f"{req_id} not found in recving_metadata list"

            # Skip KV sync and post-processing for failed requests
            if req_id in failed_recv_reqs:
                # The scheduler owns the zeroing of these partly written blocks
                # (`record_blocks_for_zeroing`): zeroed from here, they may
                # already hold the KV of another request's load.
                self._pending_recv_notifs.pop(req_id, None)
                if self._report_invalid_block_ids:
                    self._invalid_block_ids.put(set(meta.local_block_ids[0]))
                logger.warning(
                    "Skipping KV post-processing for failed request %s",
                    req_id,
                )
                continue

            self._send_pending_recv_notifs(req_id)
            assert meta.remote is not None
            # A completed read shows the connection to the peer works.
            self._failed_reqs_by_engine.pop(meta.remote.engine_id, None)
            if self.use_host_buffer:
                self.sync_recved_kv_to_device(req_id, meta)
                if meta.unwritten_blocks and (zeroer := self._get_page_zeroer()):
                    # The sync above restored the stale pages.
                    zeroer.zero(meta.unwritten_blocks)

            direct_device_recving.add(req_id)

            if meta.region_blocks_to_zero is not None:
                # P/D group positions differ. Use the actual region read plan,
                # including any local allocation padding the read did not cover.
                self._zero_region_blocks(meta.region_blocks_to_zero)
                if any(meta.region_blocks_to_zero):
                    post_processed.add(req_id)
                continue

            # Post processing for heteroblocksize/layout, and for blocks the
            # transfer clipped. _pair_blocks_by_last_token records the covered
            # sub-block range per request in meta.covered_sub_blocks.
            remote_info = self.transfer_topo.get_engine_info(meta.remote.engine_id)
            block_size_ratio = self.transfer_topo.block_size_ratio(
                remote_info.remote_block_size
            )
            hetero_ppl = (
                remote_info.remote_physical_blocks_per_logical
                != self._physical_blocks_per_logical_kv_block
            )
            if block_size_ratio > 1 or self.enable_permute_local_kv or hetero_ppl:
                for g, local_group in enumerate(meta.local_physical_block_ids):
                    if not local_group or _is_ssm_spec(self._group_spec_types[g]):
                        continue
                    if (
                        block_size_ratio == 1
                        and not self.enable_permute_local_kv
                        and g in self._page_zero_groups
                    ):
                        # Only whole blocks can be stale here, and the blocks
                        # the reads left unwritten were zeroed when they were
                        # posted (_queue_unwritten_zeroing).
                        continue
                    # Range of remote-sized sub-blocks the transfer covered;
                    # everything outside it was clipped and must be zeroed.
                    covered_sub_blocks = (
                        meta.covered_sub_blocks[g]
                        if meta.covered_sub_blocks is not None
                        else range(
                            min(
                                len(local_group) * block_size_ratio,
                                len(meta.remote.block_ids[g]),
                            )
                        )
                    )
                    block_ids_for_blocksize_post_process[block_size_ratio].append(
                        (g, local_group, covered_sub_blocks)
                    )
                    post_processed.add(req_id)
            # post processing for heterogeneous attention
            if self.enable_heterogeneous_attn_post_process:
                block_ids_for_heterogeneous_attn_post_process.append(
                    meta.local_physical_block_ids[0]
                )
                post_processed.add(req_id)
        for (
            block_size_ratio,
            block_ids_list,
        ) in block_ids_for_blocksize_post_process.items():
            # MLA never needs the block-size/layout conversion, but its
            # clipped blocks still need zeroing.
            convert = not self.use_mla and (
                block_size_ratio > 1 or self.enable_permute_local_kv
            )
            drafts = [
                entry
                for entry in block_ids_list
                if entry[0] in self._head_sharded_draft_groups
            ]
            if drafts and self.use_mla:
                # A head-sharded draft's sub-blocks arrive as [sub-block, head,
                # token], under an MLA target too.
                self.post_process_device_kv_on_receive(
                    block_size_ratio, drafts, convert=block_size_ratio > 1
                )
                block_ids_list = [
                    entry
                    for entry in block_ids_list
                    if entry[0] not in self._head_sharded_draft_groups
                ]
            self.post_process_device_kv_on_receive(
                block_size_ratio, block_ids_list, convert
            )

        for block_ids in block_ids_for_heterogeneous_attn_post_process:
            self.post_process_device_kv_on_receive_heterogeneous_attn(block_ids)

        self._sync_device_after_direct_recv(direct_device_recving)

        if self._page_zeroer is not None:
            # Order the next forward after the zeroing queued in earlier steps;
            # it ran beside this step's forward, so the wait is free. Zeroing
            # queued this step is waited on only for a pull that also finished
            # this step, the one case where the next forward may read it.
            assert self._fresh_zeroed_reqs is not None
            self._page_zeroer.step_fence(
                include_fresh=not self._fresh_zeroed_reqs.isdisjoint(done_recving)
            )
            self._fresh_zeroed_reqs.clear()

        if self.deferred_recv_report is not None:
            self.deferred_recv_report.on_step(post_processed)
            done_recving = (
                done_recving - post_processed
            ) | self.deferred_recv_report.ready()

        return KVConnectorTransferResults(
            finished_sending=done_sending,
            finished_recving=done_recving,
            failed_recving=failed_recv_reqs,
        )

    def _raise_peer_config_mismatch(self) -> None:
        """Re-raise on the main thread the peer mismatch a handshake found, so
        the engine stops instead of recomputing that peer's requests."""
        if self._peer_config_mismatch is not None:
            raise self._peer_config_mismatch

    def finalize_loaded_kv(self, metadata: NixlConnectorMetadata) -> None:
        """Run this step's DCP pair exchanges, before the model runner zeroes
        new blocks, applies copy-on-write copies and runs the forward."""
        if self._pair_side_events:
            # Earlier steps' side-stream exchanges finish before this step's
            # device work (their requests may be admitted now; an aborted
            # one's freed blocks may be reused), without a host wait.
            stream = torch.cuda.current_stream()
            for event in self._pair_side_events:
                stream.wait_event(event)
            self._pair_side_events = ()
        if metadata.reqs_to_pair_exchange:
            self.run_pair_exchanges(metadata)
            self._pair_consumed = metadata

    def check_pair_exchanges_ran(self, metadata: NixlConnectorMetadata) -> None:
        """Stop before the forward if this step's DCP pair exchanges did not
        run: its blocks would be read in P's row order."""
        if metadata.reqs_to_pair_exchange and self._pair_consumed is not metadata:
            raise RuntimeError(
                "NIXL DCP pair exchange did not run before the forward: the model "
                "runner (or a connector wrapping NIXL) did not call "
                "finalize_loaded_kv for this step."
            )

    def run_pair_exchanges(self, metadata: NixlConnectorMetadata) -> None:
        """Exchange the units of every request with the partner rank, in
        metadata order as on every rank, and record an event after them."""
        exchanger = self._pair_exchanger
        if exchanger is None:
            raise RuntimeError(
                "NIXL DCP pair exchange: the scheduler emitted pair units, but "
                "this worker built no exchanger (dcp_pair_exchange is off)."
            )
        units = [u for plan in metadata.reqs_to_pair_exchange.values() for u in plan]
        # The exchanger addresses only block ids: a unit of another group, or a
        # block twice, would rewrite blocks it does not own. Every rank checks
        # the same units, so all raise before any swap round.
        groups = {u.group for u in units}
        num_blocks = len({u.block_id for u in units})
        if groups - {self._pair_group} or num_blocks != len(units):
            raise RuntimeError(
                f"NIXL DCP pair exchange: {len(units)} units of transfer groups "
                f"{sorted(groups)} on {num_blocks} distinct blocks, but the "
                "exchanger rewrites distinct blocks of transfer group "
                f"{self._pair_group}."
            )
        if not units:
            return
        side = self._pair_side
        t_start = None
        if _k31_hdcp.XTIME:
            if self._k31_hdcp_timer is None:
                self._k31_hdcp_timer = _k31_hdcp.ExchangeTimer()
            self._k31_hdcp_timer.poll(self.dcp_rank)
            t_start = self._k31_hdcp_timer.start()
        # Packs run here, after everything queued so far (the pulls' zeroing
        # and receive post-processing) and before this step's forward; with a
        # side stream, the swaps and unpacks run beside the forward
        # (DcpPairExchanger._run: no peer ever waits for an SM kernel queued
        # behind a spinning one).
        if side is None:
            exchanger.exchange(units)
        else:
            exchanger.exchange(units, side=side)
        with contextlib.nullcontext() if side is None else torch.cuda.stream(side):
            event = exchanger.record_event()
        if t_start is not None and self._k31_hdcp_timer is not None:
            self._k31_hdcp_timer.end(t_start, len(units), side is not None, side)
        if side is not None:
            self._pair_side_events += (event,)
        self._pair_events += ((metadata, event, frozenset(u.block_id for u in units)),)
        if _k31_hdcp.CKSUM_DIR and self._k31_hdcp_flat is not None:
            self._k31_hdcp_cksum_after_exchange(metadata, event)

    _k31_hdcp_ptab: "tuple | None" = None

    def _k31_hdcp_p_table(self):
        """Prefiller side of the debug gate: the row table of the DSA transfer
        group (the one holding indexer caches), as the decoder's exchanger
        builds it, and a flat view of its storage. None if not buildable."""
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
            dcp_pair_exchange,
        )

        groups = self.kv_cache_config.transfer_groups
        group = next(
            (
                g
                for g, grp in enumerate(groups)
                if any(
                    getattr(self._layer_specs.get(n), "cache_role", None)
                    == SparseCacheRole.INDEXER
                    for n in grp.layer_names
                )
            ),
            None,
        )
        if group is None:
            return None
        bases = self.kv_caches_base_addr[self.engine_id][self.tp_rank]
        region_of_page = {
            page: i
            for i, page in enumerate(
                zip(bases, self.block_len_per_layer, self.block_stride_per_layer)
            )
        }
        regions = []
        for name in groups[group].layer_names:
            cache = self.device_kv_caches[name]
            stride = cache.stride(0) * cache.element_size()
            i = region_of_page.get(
                (cache.data_ptr(), self._layer_specs[name].page_size_bytes, stride)
            )
            if i is None:
                logger.warning("K31 HDCP check (P): layer %s is no NIXL region; off", name)
                return None
            regions.append((i, name))
        pair_regions = [
            dcp_pair_exchange.PairRegion(
                name,
                self._layer_specs[name],
                bases[i],
                self.block_len_per_layer[i],
                self.block_stride_per_layer[i],
            )
            for i, name in sorted(regions)
        ]
        rows, value_bytes = self._dcp_pair_index_format(pair_regions)
        table = dcp_pair_exchange.build_pair_row_table(
            pair_regions, index_kernel_rows=rows, index_value_bytes=value_bytes
        )
        flat = _k31_hdcp.flat_storage(self.device_kv_caches[pair_regions[0].layer_name])
        return group, table, flat

    def _k31_hdcp_p_cksum(self, reqs) -> None:
        """Debug gate (VLLM_K31_HDCP_CKSUM), prefiller: hash every row of the
        finished requests' DSA pages (their KV is complete and pinned)."""
        if self._k31_hdcp_ptab is None:
            try:
                self._k31_hdcp_ptab = self._k31_hdcp_p_table() or ()
            except Exception as e:  # debug only: never break serving
                logger.warning("K31 HDCP check (P) off: %r", e)
                self._k31_hdcp_ptab = ()
        if not self._k31_hdcp_ptab:
            return
        group, table, flat = self._k31_hdcp_ptab
        n_groups = len(self.kv_cache_config.transfer_groups)
        torch.cuda.synchronize()
        bsz = table.block_size
        for req_id, (block_ids, num_tokens) in reqs.items():
            gid = (
                group
                if len(block_ids) == n_groups
                else self.kv_cache_config.transfer_group_ids[group]
            )
            blocks = [b for b in block_ids[gid]]
            sums = _k31_hdcp.table_sums(
                table, flat, blocks, lambda k, y: k * bsz + y, num_tokens,
                per_block=True,
            )
            _k31_hdcp.write(
                "P",
                dict(p_req=req_id, rank=self.tp_rank, pp_rank=self.pp_rank,
                     block_size=bsz, num_tokens=num_tokens, blocks=blocks,
                     per_block=sums),
            )

    def _k31_hdcp_cksum_after_exchange(self, metadata, event) -> None:
        """Debug gate (VLLM_K31_HDCP_CKSUM): hash this rank's rows of every
        request exchanged this step, after its exchange and before any forward."""
        event.synchronize()
        exchanger = self._pair_exchanger
        assert exchanger is not None
        table = exchanger.table
        g, r, bsz = self.dcp_size, self.dcp_rank, table.block_size
        recv = self._k31_hdcp_recv or {}
        for req_id, plan in metadata.reqs_to_pair_exchange.items():
            p_req, n, cached = recv.get(req_id, (None, None, None))
            m = int(cached[self._pair_group]) if cached else 0
            blocks = [u.block_id for u in plan if u.group == self._pair_group]
            sums = _k31_hdcp.table_sums(
                table,
                self._k31_hdcp_flat,
                blocks,
                lambda i, y: (i + m) * bsz * g + y * g + r,
                n if n is not None else (1 << 62),
            )
            _k31_hdcp.write(
                "D",
                dict(d_req=req_id, p_req=p_req, rank=r, dcp=g, block_size=bsz,
                     num_tokens=n, cached_blocks=m, blocks=blocks, sums=sums),
            )

    def _drain_pair_events(self, metadata: NixlConnectorMetadata) -> None:
        """Wait for the exchanges of earlier steps that this step's READs
        could race.

        An aborted request frees its blocks while its exchange may still be
        queued, and a later pull can READ into them. Only a READ into a block
        an unfinished exchange rewrites is a hazard (NIXL writes are not
        stream-ordered; everything else on the device is), so the host waits
        only for those exchanges: a full wait would drain the async-scheduling
        lookahead on every step after an admission. This step's exchanges
        need no wait: their requests were alive when this metadata was built,
        so its pulls do not target their blocks.
        """
        if not self._pair_events:
            return
        targets: set[int] | None = None
        pending = []
        for meta, event, blocks in self._pair_events:
            if meta is metadata:
                pending.append((meta, event, blocks))
                continue
            if event.query():
                continue
            if targets is None:
                targets = self._pair_read_targets(metadata)
            if targets.isdisjoint(blocks):
                pending.append((meta, event, blocks))
                continue
            with gpu_sync_allowed():
                event.synchronize()
        self._pair_events = tuple(pending)

    def _pair_read_targets(self, metadata: NixlConnectorMetadata) -> set[int]:
        """Blocks of the exchanged group that this step's pulls READ into."""
        group = self._pair_group
        assert group is not None
        targets: set[int] = set()
        for meta in metadata.reqs_to_recv.values():
            if group < len(meta.local_block_ids):
                targets.update(meta.local_block_ids[group])
        return targets

    def get_finished(self) -> tuple[set[str], set[str]]:
        """Compatibility wrapper for the legacy completion API."""
        results = self.get_transfer_results()
        return results.finished_sending, results.finished_recving

    # [KV-harden] begin: bounded wait for remote KV (k31_harden.py).
    def _k31h_recv_wd(self) -> k31_harden.RecvWatchdog:
        wd = getattr(self, "_k31h_wd", None)
        if wd is None:  # Workers built without __init__ (unit-test stubs).
            wd = self._k31h_wd = k31_harden.RecvWatchdog(
                quarantine_s=k31_harden.push_quarantine_s(30)
                if self._TRANSFER_MODE == "push"
                else 0.0
            )
        return wd

    def _k31h_poll_recvs(self) -> None:
        """Abandon admitted recvs that waited past VLLM_K31_KV_WAIT_TIMEOUT_S
        and report them failed once that is safe; the scheduler's
        kv_load_failure_policy then recomputes or fails them and frees their
        blocks."""
        wd = self._k31h_recv_wd()
        newly = wd.poll(self._recving_metadata)
        if newly is None:
            return
        for req_id in newly:
            self._k31h_abandon_recv(req_id)
        for req_id in wd.due():
            if req_id not in self._recving_metadata:
                wd.forget(req_id)
                continue
            reading = bool(self._recving_transfers.get(req_id))
            if not self._k31h_release_recv(req_id):
                wd.defer(req_id, 1.0)
            elif reading:
                # A posted RDMA READ may still land after its release.
                wd.defer(req_id, k31_harden.READ_DRAIN_S, quarantine=True)
            else:
                self.consumer_notification_counts_by_req.pop(req_id, None)
                wd.mark_failed(req_id)
                self._failed_recv_reqs.put(req_id)
        stats = getattr(self, "_k31h_stats", None)
        if stats is not None:
            stats.maybe_log(
                "D recv watchdog",
                abandoned=wd.n_abandoned,
                failed_fast=wd.n_failed_fast,
                failed_after_quarantine=wd.n_failed_quarantined,
                push_reg_skipped=wd.n_send_skipped,
            )

    def _k31h_needs_quarantine(self, req_id: ReqId) -> bool:
        """Whether an abandoned recv must wait out the quarantine even if this
        worker's own PUSH_REG never reached the producer (push overrides)."""
        return False

    def _k31h_abandon_recv(self, req_id: ReqId, why: str | None = None) -> float:
        wd = self._k31h_recv_wd()
        meta = self._recving_metadata.get(req_id)
        remote = meta.remote if meta is not None else None
        fail_at = wd.abandon(
            req_id,
            remote.request_id if remote else None,
            force_quarantine=self._k31h_needs_quarantine(req_id),
        )
        wait = fail_at - wd.now()
        logger.warning(
            "[KV-harden] request %s %s for its KV from engine "
            "%s; abandoning the transfer and %s.",
            req_id,
            why or f"waited over {wd.timeout_s:.0f} s",
            remote.engine_id if remote else "?",
            "failing it now"
            if wait <= 0
            else f"failing it in {wait:.0f} s, once the producer can no "
            "longer write into its blocks",
        )
        return fail_at

    def _k31h_release_recv(self, req_id: ReqId) -> bool:
        """Release this worker's in-flight reads for a request about to be
        failed. False: keep it (a read could not be stopped, or the request is
        completing right now) and retry later."""
        if req_id not in self._recving_transfers:
            return True
        handles = self._recving_transfers[req_id]
        if not handles:
            return False  # Every notif arrived; it reports done this step.
        if self._dcp_gather is not None:
            return False  # Gathered reads are tracked by DcpGather; not bounded.
        kept = [h for h in handles if not self._try_release_xfer_handle(req_id, h)]
        if kept:
            self._recving_transfers[req_id] = kept
            return False
        del self._recving_transfers[req_id]
        return True

    # [KV-harden] end

    def _sync_device_after_direct_recv(self, done_recving: set[str]) -> None:
        """Make direct NIXL writes visible before model execution."""
        requires_sync = current_platform.is_rocm() and self._has_mamba
        if self.use_host_buffer or not done_recving or not requires_sync:
            return

        torch.accelerator.synchronize()

    def _get_new_notifs(self) -> set[str]:
        """Get req_ids which got a remote xfer notification.

        Subclasses must implement this to handle mode-specific notifications.
        """
        raise NotImplementedError

    def _get_lease_lapsed_recvs(self, done_recving: set[ReqId]) -> set[ReqId]:
        """Completed receives whose remote lease may have lapsed mid-read."""
        return set()

    def _step_housekeeping(self) -> None:
        """Per-step work kept out of get_transfer_results(), which may be
        polled between steps. Called at the end of start_load_kv()."""
        # Reap expired leases, so as not to strand blocks on remote.
        self._reap_expired_send_leases(self._expired_send_reqs)
        self._cleanup_remote_engines()

    def _reap_expired_send_leases(self, done_sending: set[str]) -> None:
        """Reclaim expired send-side KV leases into `done_sending`.

        `_reqs_to_send` is not ordered by expiry: heartbeats update the
        deadline in place, and mixed TTLs share the map, so a live head
        entry can sit in front of already-expired ones. Scan every entry
        rather than stopping at the first still-live request.
        """
        if not self._reqs_to_send:
            return
        now = time.perf_counter()
        # Blocks still being sent stay leased until their transfer ends.
        expired = [
            req_id
            for req_id, expires in self._reqs_to_send.items()
            if now >= expires and not self._has_inflight_send(req_id)
        ]
        for req_id in expired:
            count = self.consumer_notification_counts_by_req.pop(req_id, 0)
            self.expected_consumer_notifications_by_req.pop(req_id, None)
            self.xfer_stats.record_kv_expired_req()
            logger.warning(
                "Releasing expired KV blocks for request %s which were "
                "retrieved by %d remote worker(s) before lease expired.",
                req_id,
                count,
            )
            self._reqs_to_process.remove(req_id)
            del self._reqs_to_send[req_id]
            done_sending.add(req_id)

    def _has_inflight_send(self, req_id: str) -> bool:
        """Whether this worker is still sending the request's KV blocks."""
        return False

    def _handle_heartbeat(self, payload: str) -> None:
        """Extend leases for requests referenced in a heartbeat.

        Args:
            payload: comma-separated P-side request IDs, e.g.
                     "req_abc,req_def".

        """
        candidate = time.perf_counter() + self._lease_extension
        for req_id in payload.split(","):
            if req_id in self._reqs_to_send:
                old = self._reqs_to_send[req_id]
                # A lease never moves backwards: a heartbeat whose now + extension
                # falls before the current deadline leaves it unchanged.
                new_expiry = max(old, candidate)
                self._reqs_to_send[req_id] = new_expiry
                logger.debug(
                    "Heartbeat for request %s: lease %s (extension %ds, "
                    "old_expiry=%.1f, new_expiry=%.1f)",
                    req_id,
                    "extended" if new_expiry > old else "unchanged",
                    self._lease_extension,
                    old,
                    new_expiry,
                )

    def _pop_done_transfers(
        self, transfers: dict[str, list[int]]
    ) -> tuple[set[str], set[str]]:
        """Poll transfers, retaining handles until they can be released.

        Args:
            transfers: Outstanding handles by request, updated in place.

        Returns:
            Requests with no outstanding handles and requests with observed
            failures. Failed requests may still have outstanding handles.

        """
        done_req_ids: set[str] = set()
        failed_req_ids: set[str] = set()
        for req_id, handles in list(transfers.items()):
            in_progress = []
            for handle in handles:
                try:
                    xfer_state = self.nixl_wrapper.check_xfer_state(handle)
                    if xfer_state == "DONE":
                        self.xfer_stats.record_transfer(
                            self._try_get_xfer_telemetry(handle)
                        )
                        self.nixl_wrapper.release_xfer_handle(handle)
                    elif xfer_state == "PROC":
                        in_progress.append(handle)
                    else:
                        self._log_failure(
                            failure_type="transfer_failed",
                            req_id=req_id,
                            xfer_state=xfer_state,
                        )
                        if not self._handle_failed_transfer(
                            req_id, handle, failed_req_ids
                        ):
                            in_progress.append(handle)
                except Exception as e:
                    self._log_failure(
                        failure_type="transfer_exception",
                        req_id=req_id,
                        error=e,
                    )
                    if not self._handle_failed_transfer(req_id, handle, error=e):
                        in_progress.append(handle)
                    elif len(handles) == 1 and self._hold_for_reread(req_id, e):
                        continue
                    failed_req_ids.add(req_id)

            if req_id not in transfers:
                continue  # Held for a re-read, which posts its own transfers.
            if not in_progress:
                done_req_ids.add(req_id)
                del transfers[req_id]
            else:
                transfers[req_id] = in_progress
        return done_req_ids, failed_req_ids

    def _try_get_xfer_telemetry(self, handle: int):
        """Return NIXL transfer telemetry, or None when it is unavailable.

        A NIXL build without telemetry raises from `get_xfer_telemetry` even
        when the agent was created with `capture_telemetry=True`. Missing
        stats must not fail a transfer that NIXL reported as DONE.
        """
        try:
            return self.nixl_wrapper.get_xfer_telemetry(handle)
        except Exception as e:
            logger.warning_once(
                "NIXL transfer telemetry is unavailable (%s); KV transfer "
                "stats will be omitted. Transfers are unaffected.",
                type(e).__name__,
            )
            return None

    def _try_release_xfer_handle(self, req_id: str, handle: int) -> bool:
        """Release a handle, returning False if the caller must retain it."""
        try:
            self.nixl_wrapper.release_xfer_handle(handle)
        except Exception as e:
            # A status error does not guarantee that the backend stopped DMA.
            self._log_failure(
                failure_type="transfer_release_failed",
                msg="Retaining handle and blocks until release succeeds",
                req_id=req_id,
                error=e,
            )
            return False
        return True

    def _handle_failed_transfer(
        self,
        req_id: str,
        handle: int | None,
        failed_req_ids: set[str] | None = None,
        record_failed_transfer: bool = True,
        error: BaseException | None = None,
    ) -> bool:
        """Record a failure and release its handle, returning False to retain it.

        Args:
            req_id: The request ID.
            handle: The transfer handle.
            failed_req_ids: Requests observed as failed; each stays listed
                until it has no outstanding handles.
            record_failed_transfer: Whether to count the failure toward the
                transport-failure metric. Callers that already recorded a more
                specific metric (eg KV expiry, reported separately from
                transport failures) pass False.
            error: The exception that failed the transfer, if any. A lost
                connection invalidates the remote engine.

        """
        if record_failed_transfer:
            self.xfer_stats.record_failed_transfer()
            if (
                self._TRANSFER_MODE == "pull"
                and (meta := self._recving_metadata.get(req_id)) is not None
                and meta.remote is not None
            ):
                self._failed_remote_engines.add(meta.remote.engine_id)
                if _is_remote_disconnect(error):
                    self._disconnected_remote_engines.add(meta.remote.engine_id)
                self._failed_reqs_by_engine[meta.remote.engine_id].add(req_id)
        if failed_req_ids is not None:
            failed_req_ids.add(req_id)
        return handle is None or self._try_release_xfer_handle(req_id, handle)

    def _hold_for_reread(self, req_id: str, error: BaseException) -> bool:
        """Hold a receive whose only read failed with `error`, to read it again
        instead of failing it. The failed handle is already released."""
        return False

    def _send_pending_recv_notifs(self, req_id: str) -> None:
        """Send notifications deferred by split DRAM/VRAM reads."""
        for agent_name, notif_id in self._pending_recv_notifs.pop(req_id, []):
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_id)
            except Exception as e:
                self._log_failure(
                    failure_type="notification_failed",
                    msg="P worker blocks will be freed after timeout. "
                    "This may indicate network issues.",
                    req_id=req_id,
                    error=e,
                    remote_agent_name=agent_name,
                )
                self.xfer_stats.record_failed_notification()

    def _on_heartbeat_send_failed(
        self, engine_id: EngineId, agent_name: str, error: BaseException
    ) -> None:
        """Hook: a heartbeat notif to one of the engine's agents failed."""
        return

    def _send_heartbeats(self, metadata: NixlConnectorMetadata) -> None:
        """Send heartbeats to remote engines, extending the lease on KV blocks."""
        # [KV-harden] begin: abandoned recvs stop renewing the remote lease.
        if metadata.heartbeat_by_engine and (
            drops := self._k31h_recv_wd().heartbeat_drops()
        ):
            metadata.heartbeat_by_engine = k31_harden.strip_heartbeats(
                metadata.heartbeat_by_engine, drops
            )
        # [KV-harden] end
        now = time.perf_counter()
        for engine_id, hb_info in metadata.heartbeat_by_engine.items():
            # Proactive handshake (this request may still be in waiting queue) so
            # the **next** heartbeat for this remote can go through.
            if (
                self._ensure_handshake(
                    engine_id,
                    hb_info.host,
                    hb_info.port,
                    hb_info.tp_size,
                    hb_info.dcp_size,
                    hb_info.pp_size,
                    self._hb_handshake_notif_only and hb_info.pp_size > 1,
                    registration_generation=hb_info.registration_generation,
                )
                is not None
            ):
                continue  # handshake is still pending

            # Refresh the TTL: a heartbeat means the router still paired this P-D,
            # so requests are still waiting on this engine
            self._engine_last_active[engine_id] = time.perf_counter()
            hb_msg = (HB_NOTIF_PREFIX + ",".join(hb_info.req_ids)).encode()
            # Snapshot under the lock: push recovery may drop a dead engine's
            # agents from another thread, and indexing the defaultdict would
            # then re-create an empty entry that looks handshaked forever.
            with self._handshake_lock:
                hb_agents = list((self._remote_agents.get(engine_id) or {}).values())
            all_sent = bool(hb_agents)
            for agent_name in hb_agents:
                try:
                    self.nixl_wrapper.send_notif(agent_name, notif_msg=hb_msg)
                except Exception as e:
                    all_sent = False
                    logger.debug(
                        "Failed to send heartbeat to engine %s",
                        engine_id,
                        exc_info=True,
                    )
                    self._on_heartbeat_send_failed(engine_id, agent_name, e)
            clock_offset = self._engine_clock_offset.get(engine_id)
            if all_sent and clock_offset is not None:
                # Only count rounds that reached every remote rank.
                for remote_req_id, (expiry, extension) in hb_info.leases.items():
                    if "," in remote_req_id:
                        # Heartbeats are comma-separated: P can't match this id.
                        continue
                    self._record_heartbeat_sent(
                        (engine_id, remote_req_id),
                        now,
                        expiry - clock_offset,
                        extension,
                    )
        if metadata.heartbeat_by_engine:
            # Expired leases no longer matter: the read is declined either way.
            self._remote_leases = {
                k: d for k, d in self._remote_leases.items() if d > now
            }

    def _record_heartbeat_sent(
        self, key: tuple[EngineId, str], now: float, deadline: float, extension: int
    ) -> None:
        """Mirror the remote's `_handle_heartbeat` for a heartbeat sent at `now`:
        a live lease (initial `deadline`, our clock) renews to `now + extension`;
        a lapsed one stays lapsed, as its deadline no longer moves."""
        lease = self._remote_leases.setdefault(key, deadline)
        if now + self._lease_safety_margin <= lease:
            self._remote_leases[key] = max(lease, now + extension)

    def get_mapped_blocks(
        self, block_ids: np.ndarray, block_size_ratio: int
    ) -> np.ndarray:
        """Calculates the new set of block IDs by mapping every element
          in the (potentially sparse) input array.
          Example: block_ids=[0, 2], block_size_ratio=2
        get_mapped_blocks    0     1     [2     3]     4     5
              # remote is |h0-b0|h1-b0||h0-b1|h1-b1||h0-b1|h1-b1||
              # local is  |h0-b0......||h1-b0......||h2-b0........
        local_block_ids         0           [1]           2
        """
        if block_ids.size == 0:
            return np.array([], dtype=np.int64)

        start_ids = block_ids * block_size_ratio
        offsets = np.arange(block_size_ratio)
        mapped_2d = start_ids[:, None] + offsets[None, :]

        return mapped_2d.flatten().astype(np.int64)

    def _map_block_ids_for_block_size_ratio(
        self,
        local_block_ids: BlockIds,
        remote_block_ids: BlockIds,
        block_size_ratio: int,
    ) -> tuple[BlockIds, BlockIds]:
        """Map attention-group block ids to remote-block granularity.

        Positional pairing, only valid when both lists start at the same
        token (push, and DCP pulls, which require equal logical block sizes).
        Other pulls pair from the last token in `_pair_blocks_by_last_token`.

        Each local attention block is split into `block_size_ratio`
        sub-blocks paired 1:1 with remote blocks. Sub-blocks beyond the
        remote list — the untransferred tail of the last local block — are
        clipped here and zeroed in the receive post-process. Mamba state
        blocks are indivisible and transfer 1:1, unexpanded.

        ex: remote (prefill) block ids with block_size 4:
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        Local (decode) block ids with block_size 16: [1, 2, 3] expand to
        [4, 5, ..., 15], then clip to the first 10 to pair 1:1 with remote.
        """
        mapped_local: list[list[int]] = []
        mapped_remote: list[list[int]] = []
        for i, remote_group in enumerate(remote_block_ids):
            local_group = local_block_ids[i] if local_block_ids else []
            if _is_ssm_spec(self._group_spec_types[i]):
                mapped_local.append(list(local_group))
                mapped_remote.append(list(remote_group))
                continue
            mapped = self.get_mapped_blocks(
                np.asarray(local_group), block_size_ratio
            ).tolist()
            if len(mapped) > len(remote_group):
                mapped = mapped[: len(remote_group)]
            mapped_local.append(mapped)
            mapped_remote.append(list(remote_group))
        if not any(mapped_local):
            # Full prefix cache hit is indicated with an empty list.
            return [], mapped_remote
        return mapped_local, mapped_remote

    def _pair_blocks_by_last_token(
        self,
        local_block_ids: BlockIds,
        remote_block_ids: BlockIds,
        num_tokens: int,
        block_size_ratio: int,
        remote_physical_per_logical: int,
    ) -> tuple[BlockIds, BlockIds, list[range]]:
        """Pair kernel blocks holding the same tokens across P/D block sizes.

        Local blocks are split into remote-sized sub-blocks. Each side
        allocates whole logical blocks up to the last of `num_tokens`, while
        a local prefix hit or sliding-window clipping can start the lists at
        different tokens. So drop each side's sub-blocks past that last token
        and pair the lists from their ends. SSM groups pass through unpaired.

        Returns the paired lists and, per group, the range of local sub-blocks
        the read covers.
        """
        local_per_logical = (
            self._physical_blocks_per_logical_kv_block * block_size_ratio
        )
        paired_local: list[list[int]] = []
        paired_remote: list[list[int]] = []
        covered: list[range] = []
        for g, (local, remote) in enumerate(
            zip(local_block_ids, remote_block_ids, strict=True)
        ):
            if _is_ssm_spec(self._group_spec_types[g]):
                paired_local.append(list(local))
                paired_remote.append(list(remote))
                covered.append(range(len(local)))
                continue
            block_size = self.kv_cache_config.transfer_groups[g].block_size
            num_sub_blocks = cdiv(num_tokens, block_size // local_per_logical)
            local = self.get_mapped_blocks(np.asarray(local), block_size_ratio).tolist()
            local_padding = -num_sub_blocks % local_per_logical
            remote_padding = -num_sub_blocks % remote_physical_per_logical
            local = local[: len(local) - local_padding]
            remote = list(remote)[: len(remote) - remote_padding]
            num_pairs = min(len(local), len(remote))
            paired_local.append(local[len(local) - num_pairs :])
            paired_remote.append(remote[len(remote) - num_pairs :])
            covered.append(range(len(local) - num_pairs, len(local)))
        return paired_local, paired_remote, covered

    def _logical_to_kernel_block_ids(self, block_ids: BlockIds, ratio: int) -> BlockIds:
        """Convert block ids to kernel physical block ids.
        This is required when the logical block size (the one set by the user)
        does not match the one required by the attn backend.
        `ratio` is the number of physical blocks per logical block.
        We always receive logical blocks from the engine, so we expand them here eg:
        logical block ids: [(SW-clipped) [1], (FA) [2, 3]], ratio=2
        physical block ids: [(SW-clipped) [2, 3], (FA) [4, 5, 6, 7]]
        """
        if ratio == 1:
            # Noop when physical and logical block sizes are the same
            return block_ids
        block_arange = np.arange(0, ratio).reshape(1, -1)
        # Mamba blocks have no logical<>physical discrepancy (block-size=1)
        physical_block_ids = []
        for i, group in enumerate(block_ids):
            if _is_ssm_spec(self._group_spec_types[i]):
                physical_block_ids.append(group)
            else:
                physical_block_ids.append(
                    (np.array(group)[:, None] * ratio + block_arange)
                    .reshape(-1)
                    .tolist()
                )
        return physical_block_ids

    def _apply_dcp_prefix_caching(
        self,
        local_ids: list[int],
        remote_ids: list[int],
        remote_rank: int,
        local_dcp_size: int,
        local_dcp_rank: int,
        remote_dcp_size: int,
        local_num_computed_blocks: int,
        num_remote_blocks: int | None = None,
    ) -> tuple[list[int], list[int]]:
        """Match local and remote block IDs by global DCP position.

        `local_ids` excludes blocks already satisfied by the local prefix
        cache, while `remote_ids` contains the full transferable remote list.
        `num_remote_blocks`, when provided, is the global block count before
        DCP partitioning and excludes allocation padding.

        Example:
            local DCP size 2, rank 0 owns *global positions*=[0, 2, 4, 6]
            cached_blocks=[0,2,4]
            to transfer: [6] (the rest is cached)

            remote DCP size 4
            remote rank 0 owns [0, 4] -> no more match, skip the read
            remote rank 2 owns [2, 6] -> match position 6 and read

        An empty result (rank 0 above) takes the notification-only path, allowing the
        remote to release its blocks without performing a transfer.

        """
        local_size, remote_size = local_dcp_size, remote_dcp_size
        if num_remote_blocks is not None:
            num_local = cdiv(num_remote_blocks - local_dcp_rank, local_size)
            local_ids = local_ids[: max(0, num_local - local_num_computed_blocks)]

        if local_size == remote_size:
            local_slice = local_ids
            remote_slice = remote_ids[local_num_computed_blocks:]
        elif local_size < remote_size:
            k = remote_size // local_size
            p = (remote_rank - local_dcp_rank) // local_size
            start_local = (p - local_num_computed_blocks) % k
            start_remote = (local_num_computed_blocks + start_local - p) // k
            local_slice = local_ids[start_local::k]
            remote_slice = remote_ids[start_remote:]
        else:
            k = local_size // remote_size
            remote_dcp_rank = remote_rank % remote_size
            c = (local_dcp_rank - remote_dcp_rank) // remote_size
            start_remote = c + local_num_computed_blocks * k
            local_slice = local_ids
            remote_slice = remote_ids[start_remote::k]

        matched_blocks = min(len(local_slice), len(remote_slice))
        if num_remote_blocks is not None and matched_blocks < len(local_slice):
            raise ValueError("Remote KV pages do not cover the requested range")
        return local_slice[:matched_blocks], remote_slice[:matched_blocks]

    def _num_unsharded_group_blocks(
        self, group: int, num_tokens: int | None
    ) -> int | None:
        """Blocks of transfer group `group`, which DCP does not shard, holding
        `num_tokens` tokens; None when the count is unknown."""
        if num_tokens is None:
            return None
        return cdiv(num_tokens, self.kv_cache_config.transfer_groups[group].block_size)

    @staticmethod
    def _pair_blocks_from_end(
        local_ids: list[int],
        remote_ids: list[int],
        num_remote_blocks: int | None = None,
    ) -> tuple[list[int], list[int]]:
        """Pair the blocks of a group DCP does not shard (a DCP-replicated
        draft's) by position: both lists end at the block of the last
        transferred token, and the local one starts after its prefix-cache hit
        (a sliding window keeps only its tail). `num_remote_blocks`, the
        blocks holding the remote's computed tokens, first drops the
        speculative lookahead blocks a prefiller may allocate past them. Local
        blocks without a remote one stay unwritten, so they are zeroed."""
        if num_remote_blocks is not None:
            remote_ids = remote_ids[:num_remote_blocks]
        num_blocks = min(len(local_ids), len(remote_ids))
        if num_blocks < len(local_ids):
            logger.warning_once(
                "NIXL pull: %d local blocks of a DCP-replicated draft group have "
                "no remote block (remote has %d); zeroing them.",
                len(local_ids) - num_blocks,
                len(remote_ids),
            )
        return (
            local_ids[len(local_ids) - num_blocks :],
            remote_ids[len(remote_ids) - num_blocks :],
        )

    @staticmethod
    def _block_ids_by_region(
        block_ids: BlockIds, region_group_ids: list[int]
    ) -> BlockIds:
        """Expand group block IDs into the corresponding region order."""
        shared_block_ids = list(itertools.chain.from_iterable(block_ids))
        block_ids_by_region = []
        for group_id in region_group_ids:
            if group_id == _SHARED_REGION_GROUP_ID:
                block_ids_by_region.append(shared_block_ids.copy())
                continue
            block_ids_by_region.append(list(block_ids[group_id]))
        return block_ids_by_region

    def _apply_prefix_caching_by_region(
        self,
        decode_block_ids: BlockIds,
        prefill_block_ids: BlockIds,
        *,
        num_computed_blocks: list[int] | None = None,
        num_remote_blocks: int | None = None,
        remote_rank: int = 0,
        remote_dcp_size: int = 1,
    ) -> tuple[BlockIds, BlockIds]:
        """Pair an uncached decode suffix with the same prefill regions."""
        assert len(decode_block_ids) == len(prefill_block_ids)
        if not any(decode_block_ids):
            empty_regions: list[list[int]] = [[] for _ in decode_block_ids]
            return empty_regions, empty_regions.copy()

        if num_computed_blocks is not None:
            assert num_remote_blocks is not None
            matched_decode, matched_prefill = [], []
            for decode_region, prefill_region, start in zip(
                decode_block_ids, prefill_block_ids, num_computed_blocks, strict=True
            ):
                local, remote = self._apply_dcp_prefix_caching(
                    decode_region,
                    prefill_region,
                    remote_rank,
                    self.dcp_size,
                    self.dcp_rank,
                    remote_dcp_size,
                    start,
                    num_remote_blocks=num_remote_blocks,
                )
                matched_decode.append(local)
                matched_prefill.append(remote)
            return matched_decode, matched_prefill

        trimmed_prefill: list[list[int]] = []
        for decode_region, prefill_region in zip(
            decode_block_ids, prefill_block_ids, strict=True
        ):
            if len(decode_region) > len(prefill_region):
                raise ValueError(
                    "Decode allocated more KV pages than the prefill worker supplied"
                )
            trimmed_prefill.append(
                list(prefill_region[-len(decode_region) :]) if decode_region else []
            )
        return decode_block_ids, trimmed_prefill

    def _apply_prefix_caching(
        self,
        decode_block_ids: BlockIds,
        prefill_block_ids: BlockIds,
        decode_physical_per_logical: int,
        prefill_physical_per_logical: int,
    ) -> tuple[BlockIds, BlockIds]:
        """Trim block ID lists so only the uncomputed suffix is transferred.

        Inputs are *kernel* (physical) block IDs, already expanded from logical IDs
        with each side's physical-per-logical ratio. Both pull and push call this after
        that expansion so the trim happens at kernel granularity.

        The prefix-cache hit is always on the decode (D) side, so `decode`
        holds only its uncomputed blocks while prefill (P) holds the full
        sequence. This is mode-independent: pull passes its own (D) blocks as
        `decode`, push passes the remote D registration as `decode`.

        For non-Mamba models: end-trim `prefill` to match `decode` count, so
        already-cached prefix blocks are skipped in the transfer.

        For Mamba hybrid: SSM groups pair state slots by position and FA
        groups end-trim to the uncomputed suffix when physical-per-logical
        matches.
        """
        # Partial prefix cache hit: just transfer uncomputed blocks.
        # Skip mamba groups — their blocks represent full state (conv+ssm),
        # not per-token data, so trimming would corrupt the transfer.
        prefill_block_ids = list(prefill_block_ids)
        if not self._has_mamba:
            for i, prefill_group in enumerate(prefill_block_ids):
                num_decode_blocks = len(decode_block_ids[i])
                assert num_decode_blocks <= len(prefill_group)
                if num_decode_blocks < len(prefill_group):
                    prefill_block_ids[i] = prefill_group[-num_decode_blocks:]
        else:
            # (NOTE: ZhanqiuHu) HeteroTP can cause different kernel block counts
            # due to logical block rounding.
            # Example: 640 prompt tokens, kernel_block_size=64
            #   prefill physical_per_logical=10, decode physical_per_logical=6
            #   prefill logical ids from kv_transfer_params = [0]
            #   decode logical ids allocated = [0, 1]
            #   prefill kernel blocks: [0..9]  (1*10=10)
            #   decode kernel blocks:  [0..11] (2*6=12)
            #   actual data blocks = ceil(640/64) = 10, trim both to 10
            # Vice versa (prefill physical_per_logical=6, decode=10):
            #   prefill logical ids = [0, 1], decode logical ids = [0]
            #   prefill kernel blocks: [0..11] (2*6=12)
            #   decode kernel blocks:  [0..9]  (1*10=10)
            #   actual data blocks = ceil(640/64) = 10, trim both to 10
            decode_block_ids = list(decode_block_ids)
            for i, prefill_group in enumerate(prefill_block_ids):
                num_decode_blocks = len(decode_block_ids[i])
                num_prefill_blocks = len(prefill_group)
                if _is_ssm_spec(self._group_spec_types[i]):
                    if num_decode_blocks == num_prefill_blocks:
                        continue
                    # Only state-bearing slots reach here, normally just one
                    # (see get_exchange_clipped_blocks). A longer prefill list
                    # carries earlier positions the decode side already has
                    # (prefix hit) -> take its tail; a longer decode list holds
                    # the position D recomputes itself, which gets no prefill
                    # state.
                    assert num_decode_blocks - num_prefill_blocks <= 1, (
                        f"Group {i}: unpairable SSM state slots, "
                        f"decode={num_decode_blocks} prefill={num_prefill_blocks}"
                    )
                    num_blocks = min(num_decode_blocks, num_prefill_blocks)
                    if num_decode_blocks < num_prefill_blocks:
                        prefill_block_ids[i] = prefill_group[-num_blocks:]
                    else:
                        decode_block_ids[i] = decode_block_ids[i][:num_blocks]
                elif (
                    decode_physical_per_logical == prefill_physical_per_logical
                    and num_decode_blocks < num_prefill_blocks
                ):
                    # Partial prefix cache hit for FA group.
                    prefill_block_ids[i] = prefill_group[-num_decode_blocks:]
                else:
                    # TODO Handle prefix caching with different block_sizes
                    # Allocation rounding legitimately leaves up to
                    # ppl - 1 trailing dead kernel blocks per side (plus one
                    # extra decode block for the recomputed final token), so
                    # the counts may differ by up to the sum of the two
                    # ratios; anything larger indicates mismatched lists.
                    max_padding = (
                        decode_physical_per_logical + prefill_physical_per_logical
                    )
                    assert abs(num_decode_blocks - num_prefill_blocks) <= max_padding, (
                        f"Group {i}: |{num_decode_blocks} - "
                        f"{num_prefill_blocks}| > {max_padding}"
                    )
                    num_blocks = min(num_decode_blocks, num_prefill_blocks)
                    decode_block_ids[i] = decode_block_ids[i][:num_blocks]
                    prefill_block_ids[i] = prefill_group[:num_blocks]
        return decode_block_ids, prefill_block_ids

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        """Get the KV transfer stats for the connector."""
        # Clear stats for next iteration
        if not self.xfer_stats.is_empty():
            return self.xfer_stats.clone_and_reset()
        return None

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return and clear the set of block IDs that failed to load.

        This is called by the scheduler to identify blocks that need
        to be retried after a NIXL transfer failure.
        """
        # Drain the queue (thread-safe, no lock needed).
        result: set[int] = set()
        while not self._invalid_block_ids.empty():
            try:
                result.update(self._invalid_block_ids.get_nowait())
            except queue.Empty:
                break
        return result

    def _evict_stale_engines(self) -> None:
        """Scan for and evict remote engines that have exceeded their TTL.

        Called from the main thread in when a new remote engine appears.
        We can only go OOM as we discover and register a new remote, therefore we make
        sure we clean up stale engine data structures before then. This invariant
        prevents us from using background threads, though memory usage is not guaranteed
        to be "optimal" until a new handshake is performed.

        Engines with active transfers, heartbeats or pending handshakes cannot
        be stale:
        - Reads stamp _engine_last_active when they are issued, and engines a
          transfer is still reading from are held back explicitly, since the
          stamp is not refreshed while the read runs.
        - Heartbeats stamp it too, so an engine stays registered while this
          instance holds requests waiting on it.
        - Pending handshakes don't have an _engine_last_active entry yet
        """
        # NOTE (NickLucche): This does NOT currently prevent OOMing if a huge number
        # of remote engines is registered all at once (adding a background cleanup
        # thread wouldnt help either).
        # If that scenario is plausible, we can follow up with an LRU eviction policy.
        if self._engine_ttl <= 0:
            return

        now = time.perf_counter()
        stale = [
            eid
            for eid, last_active in list(self._engine_last_active.items())
            if now - last_active > self._engine_ttl
        ]
        if not stale:
            return
        busy = self._engines_with_inflight_transfers()
        for eid in stale:
            if eid not in busy:
                self._cleanup_remote_engine(eid)

    def _engines_with_inflight_transfers(self) -> set[EngineId]:
        """Remote engines a transfer is still reading from.

        The timestamp is stamped when a read is issued and not refreshed while
        it runs, so a transfer that outlives the TTL leaves its engine looking
        idle. A peer that has lost its NIC holds one indefinitely.
        """
        return {
            meta.remote.engine_id
            # Snapshot: push evicts from its writer thread too.
            for req_id in list(self._recving_transfers)
            if (meta := self._recving_metadata.get(req_id)) is not None
            and meta.remote is not None
        }

    def _track_remote_engine_replacement(
        self, engine_id: EngineId, host: str, port: int
    ) -> None:
        """Record the engine currently serving a pull peer address."""
        # TODO: Also handle push mode, which handshakes in both directions.
        if self._TRANSFER_MODE != "pull":
            return
        previous = self._engine_by_address.get((host, port))
        self._engine_by_address[(host, port)] = engine_id
        if previous is None or previous == engine_id:
            return
        logger.info(
            "Remote engine at %s:%d changed from %s to %s.",
            host,
            port,
            previous,
            engine_id,
        )

    def _cleanup_remote_engines(self) -> None:
        """Release replaced or locally invalid pull peers after their reads drain."""
        # TODO: Also handle push mode, which handshakes in both directions.
        if self._TRANSFER_MODE != "pull":
            return
        # A background handshake may be loading native metadata with the GIL
        # released. Defer both probing and cleanup until it has finished.
        with self._handshake_lock:
            if self._handshake_futures:
                return
            replaced = self._remote_agents.keys() - self._engine_by_address.values()
        now = time.perf_counter()
        for engine_id in self._failed_remote_engines - self._invalid_remote_engines:
            if engine_id in self._disconnected_remote_engines:
                # Skip an engine whose agents were already removed (no NIXL state left).
                if engine_id in self._remote_agents:
                    # The metadata may still be loaded; the connection is not.
                    logger.warning(
                        "NIXL lost the connection to remote engine %s.", engine_id
                    )
                    self._mark_remote_engine_invalid(
                        engine_id, now, "NIXL reported a lost connection"
                    )
                continue
            agents = self._remote_agents.get(engine_id, {}).values()
            try:
                # No descriptors: query local existence, not peer health.
                if not all(map(self.nixl_wrapper.check_remote_metadata, agents)):
                    self._mark_remote_engine_invalid(
                        engine_id, now, "local NIXL metadata was invalidated"
                    )
            except Exception:
                logger.warning(
                    "Could not check local NIXL metadata for engine %s.",
                    engine_id,
                    exc_info=True,
                )
        self._failed_remote_engines.clear()
        self._disconnected_remote_engines.clear()
        # A failed read can leave the backend connection to the peer failed
        # while its metadata stays loaded, so only a fresh handshake recovers.
        for engine_id, req_ids in list(self._failed_reqs_by_engine.items()):
            if engine_id not in self._remote_agents:
                del self._failed_reqs_by_engine[engine_id]
            elif (
                _RELEASE_FAILED_PEERS
                and engine_id not in self._invalid_remote_engines
                and len(req_ids) >= _PEER_FAILED_REQS_BEFORE_RELEASE
            ):
                del self._failed_reqs_by_engine[engine_id]
                self._mark_remote_engine_invalid(engine_id, now, "reads keep failing")
        # Invalid peers keep rejecting new reads until their backoff has elapsed.
        invalid = {
            engine_id
            for engine_id in self._invalid_remote_engines
            if self._invalid_engine_backoff.get(engine_id, (0.0, 0.0))[1] <= now
        }
        if not replaced and not invalid:
            return
        # _recving_metadata is only accessed from this (main) thread.
        busy = {
            meta.remote.engine_id
            for meta in self._recving_metadata.values()
            if meta.remote is not None
        }
        # Replaced peers can still serve queued requests. Invalid peers reject
        # new reads, but must retain descriptors until outstanding handles end.
        invalid -= self._engines_with_inflight_transfers()
        for engine_id in (replaced - busy) | invalid:
            self._cleanup_remote_engine(engine_id, log_eviction=False)
            logger.info(
                "Released NIXL state for replaced or locally invalid remote engine %s.",
                engine_id,
            )

    def _mark_remote_engine_invalid(
        self, engine_id: EngineId, now: float, reason: str
    ) -> None:
        """Schedule release of an engine whose local NIXL metadata is gone or
        whose reads keep failing.

        The first invalidation is released as soon as reads drain. Repeats
        before the peer has stayed healthy for the max backoff double the
        delay, during which reads fail fast instead of re-handshaking.
        """
        # Forget engines that have stayed healthy long enough.
        for eid, (_, release_at) in list(self._invalid_engine_backoff.items()):
            if now - release_at > _INVALID_PEER_MAX_BACKOFF_S:
                del self._invalid_engine_backoff[eid]
        prev = self._invalid_engine_backoff.get(engine_id)
        backoff = 0.0
        if prev is not None:
            backoff = min(
                max(2 * prev[0], _INVALID_PEER_MIN_BACKOFF_S),
                _INVALID_PEER_MAX_BACKOFF_S,
            )
        self._invalid_engine_backoff[engine_id] = (backoff, now + backoff)
        self._invalid_remote_engines.add(engine_id)
        logger.warning(
            "Remote engine %s: %s; re-handshaking after reads drain%s.",
            engine_id,
            reason,
            f" and a {backoff:.0f}s backoff" if backoff else "",
        )

    def _cleanup_remote_engine(
        self, engine_id: EngineId, *, log_eviction: bool = True
    ) -> None:
        """Remove all state for a single remote engine.

        Releases NIXL resources (dlist handles, remote agents) and clears
        all per-engine data structures. Used by TTL eviction, replaced/invalid
        peer cleanup and shutdown.
        """
        assert engine_id in self._remote_agents

        # Notif-only engines (push-mode D side) have no descriptor state.
        for stage in self._remote_stages.pop(engine_id, {}).values():
            for handle in stage.xfer_side_handles.values():
                self.nixl_wrapper.release_dlist_handle(handle)
        if self._dcp_gather is not None:
            self._dcp_gather.release(engine_id)
        if self._sub_block_peers:
            self._sub_block_peers.pop(engine_id, None)  # type: ignore[attr-defined]
        for handles in self._draft_head_dst_handles.pop(engine_id, {}).values():
            for handle in handles:
                self.nixl_wrapper.release_dlist_handle(handle)
        self._draft_head_dst_region_offsets.pop(engine_id, None)
        for key in [k for k in self._remote_sub_block_pages if k[0] == engine_id]:
            self._remote_sub_block_pages.pop(key, None)
        self._stage_sub_blocks.pop(engine_id, None)
        self._draft_head_stage.pop(engine_id, None)
        # Pop under the handshake lock; NIXL teardown stays outside it.
        with self._handshake_lock:
            agents = self._remote_agents.pop(engine_id)
            for address, eid in list(self._engine_by_address.items()):
                if eid == engine_id:
                    del self._engine_by_address[address]
        for agent_name in agents.values():
            self.nixl_wrapper.remove_remote_agent(agent_name)

        self._failed_remote_engines.discard(engine_id)
        self._disconnected_remote_engines.discard(engine_id)
        self._failed_reqs_by_engine.pop(engine_id, None)
        self._invalid_remote_engines.discard(engine_id)

        self.kv_caches_base_addr.pop(engine_id, None)
        self.dst_num_blocks.pop(engine_id, None)
        self.tp_mappings.pop(engine_id, None)
        self.draft_tp_mappings.pop(engine_id, None)
        if self.transfer_topo is not None:
            self.transfer_topo.unregister_remote_engine(engine_id)

        # Drop the cached clock offset; it is re-measured on the next handshake.
        self._engine_clock_offset.pop(engine_id, None)
        # A just-completed handshake may not have recorded activity yet, so
        # tolerate a missing entry.
        last_active = self._engine_last_active.pop(engine_id, None)
        if log_eviction and last_active is not None:
            logger.info(
                "Evicted stale remote engine %s (inactive for %.1fs).",
                engine_id,
                time.perf_counter() - last_active,
            )

    def __del__(self):
        with contextlib.suppress(Exception):
            self.shutdown()

    def _release_local_xfer_handles(self) -> None:
        try:
            for handle in self.src_xfer_handles_by_block_size.values():
                self.nixl_wrapper.release_dlist_handle(handle)
            for handles in self.src_xfer_handles_by_tp_ratio.values():
                for handle in handles:
                    self.nixl_wrapper.release_dlist_handle(handle)
            for dram_handles in self._dram_src_handles_by_tp_ratio.values():
                for dram_handle in dram_handles:
                    if dram_handle is not None:
                        self.nixl_wrapper.release_dlist_handle(dram_handle)
            for dram_handle in self._dram_src_handles_by_block_size.values():
                if dram_handle is not None:
                    self.nixl_wrapper.release_dlist_handle(dram_handle)
        finally:
            self.src_xfer_handles_by_block_size.clear()
            self.src_xfer_handles_by_tp_ratio.clear()
            self._dram_src_handles_by_tp_ratio.clear()
            self._dram_src_handles_by_block_size.clear()

    def _finish_shutdown(self) -> None:
        self._recving_transfers.clear()
        try:
            self._release_local_xfer_handles()
        except Exception:
            logger.exception("NIXL dlist-handle release failed at shutdown.")
        try:
            for engine_id in list(self._remote_agents):
                self._cleanup_remote_engine(engine_id, log_eviction=False)
        except Exception:
            logger.exception("NIXL remote-engine cleanup failed at shutdown.")
        try:
            if not self._kv_unregistered:
                for desc in self._registered_descs:
                    self.nixl_wrapper.deregister_memory(desc)
        finally:
            self._registered_descs.clear()
            # Drop cache references before their owners release registered
            # host memory; handshake futures may outlive model-runner shutdown.
            self.device_kv_caches = {}
            self.host_xfer_buffers = {}

    def _create_nixl_wrapper(self) -> Any:
        # Each restored copy of the process needs a new agent name.
        wrapper = self._nixl_wrapper_cls(str(uuid.uuid4()), self._nixl_agent_config)
        # TEST ONLY (VLLM_K31_FAULT_FILE): inject REMOTE_DISCONNECTs; a no-op
        # returning the wrapper itself when the env is unset.
        from vllm.distributed.kv_transfer.kv_connector.v1 import k31_fault_inject

        if k31_fault_inject.enabled():
            wrapper = k31_fault_inject.maybe_wrap_nixl(
                wrapper, get_tensor_model_parallel_rank()
            )
        for backend, params in self._nixl_backend_params:
            wrapper.create_backend(backend, params)
        return wrapper

    def checkpoint_prepare(self) -> None:
        # Preparing is refused unless the agent is created at restore.
        if self._has_agent:
            logger.warning_once(
                "This process created its NIXL agent at a checkpoint restore, so "
                "a checkpoint of it cannot be restored. Preparing and restoring "
                "in place still works."
            )

    def checkpoint_restore(self) -> None:
        """Create a new agent under the restored engine id."""
        if self._has_agent:
            # Let pending handshakes finish, then drop the old agent's peers.
            self._handshake_initiation_executor.submit(lambda: None).result()
            self._release_local_xfer_handles()
            for peer in list(self._remote_agents):
                self._cleanup_remote_engine(peer, log_eviction=False)
        self.nixl_wrapper = self._create_nixl_wrapper()
        self._has_agent = True
        engine_id = self.kv_transfer_config.engine_id
        assert engine_id is not None
        local_state: tuple[dict[EngineId, Any], ...] = (
            self.kv_caches_base_addr,
            self.dst_num_blocks,
        )
        for state in local_state:
            state[engine_id] = state.pop(self.engine_id)
        if self.transfer_topo is not None:
            self.transfer_topo.engine_id = engine_id
        self.engine_id = engine_id

    def shutdown(self) -> None:
        """Shutdown the connector worker."""
        if not hasattr(self, "_handshake_initiation_executor"):
            # error happens during init, no need to shutdown
            return
        self._handshake_initiation_executor.shutdown(wait=False)
        for handles in self._recving_transfers.values():
            for handle in handles:
                self.nixl_wrapper.release_xfer_handle(handle)
        self._recving_transfers.clear()
        self._finish_shutdown()
