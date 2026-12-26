# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull KV from a non-DCP prefill into a token-interleaved DCP decode.

A DCP decode rank with `cp_kv_cache_interleave_size == 1` holds every
`dcp_size`-th token of a sequence, so the tokens it needs are spread over
every page of a non-DCP prefill. NIXL reads move whole pages, so each decode
rank reads the prefill's attention pages into a staging buffer and copies its
own tokens out of them ("gather"). The prefill block must cover exactly the
tokens of one decode logical block (prefill block size = decode block size x
DCP size), so prefill block `j` pairs with decode block `j`.

State pages (Mamba/KDA) are not DCP-sharded and keep the regular hetero-TP
read path; only attention regions go through the staging buffer.

On by default on a hybrid (Mamba) DCP decode that pulls, which cannot pair with a
non-DCP prefill otherwise; `kv_connector_extra_config: {"dcp_gather": true}` /
`false` forces it (options: `DcpGatherConfig`).
"""

from __future__ import annotations

import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    k31_reg_chunk as _k31_reg,
)
from vllm.distributed.kv_transfer.kv_connector.utils import EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    ReqId,
)
from vllm.distributed.parallel_state import get_dcp_group
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
        _RegionPairs,
    )

logger = init_logger(__name__)

# Tokens per tile of a tiled page (values of the tile's tokens, then their
# scales), as the Kimi-K3.1 indexer key cache lays out its pages.
_INDEXER_TILE_TOKENS = 64
_INDEXER_SCALE_BYTES = 4


def gather_page_owner(req_id: str, pos: int, dcp_size: int) -> int:
    """DCP rank that reads page `pos` of a request (same on every rank)."""
    return (zlib.crc32(req_id.encode()) + pos) % dcp_size


# Notifications between the ranks of a DCP group (owner mode):
# "DG:<positions>:<req>" pages landed, "DGF::<req>" the request failed.
GATHER_PEER_NOTIF = "DG:"
GATHER_PEER_FAIL = "DGF:"


@dataclass(frozen=True)
class DcpGatherConfig:
    """Decode-side options of the gather path, from `kv_connector_extra_config`.

    - `dcp_gather` (bool; unset: on for a hybrid (Mamba) DCP decode that
      pulls, the only way it pairs with a non-DCP prefill): pull from a non-DCP
      prefill through the gather path.
    - `dcp_gather_owner` (bool, default true): read each prefill page on one
      rank of the DCP group only. The page's owner copies every rank's tokens
      out of it: its own into its KV cache, the others into a pack buffer that
      it then writes (NIXL WRITE) straight into their KV caches, so every page
      crosses the network once per DCP group instead of once per rank.
    - `dcp_gather_scatter_stream` ("model" or "side", default "model"): where
      the scatter runs. A side-stream scatter can hold SMs that a full-GPU
      kernel of the next layers (e.g. a persistent MoE) needs, and with expert
      parallelism one rank's late start delays every rank.
    - `dcp_gather_slots` (int, default 8): staging slots, i.e. pages in flight.
    - `dcp_gather_ctas` (int, default 264 on the model stream, 132 on a side
      stream): programs of the scatter kernel.
    - `dcp_gather_peer_timeout_s` (float, default 300): in owner mode, a request
      fails if no page it still misses lands from its owners for that long.
    """

    # None: the worker decides (see `dcp_gather`).
    enabled: bool | None = None
    owner: bool = True
    scatter_on_model_stream: bool = True
    num_slots: int = 8
    num_ctas: int = 264
    peer_timeout_s: float = 300.0

    @classmethod
    def from_kv_transfer_config(
        cls, config: KVTransferConfig | None
    ) -> DcpGatherConfig:
        if config is None:
            return cls()

        def get_bool(key: str, default: bool) -> bool:
            value = config.get_from_extra_config(key, default)
            if not isinstance(value, bool):
                raise ValueError(f"kv_connector_extra_config.{key} must be a bool")
            return value

        def get_int(key: str, default: int) -> int:
            value = config.get_from_extra_config(key, default)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"kv_connector_extra_config.{key} must be a positive integer"
                )
            return value

        stream = config.get_from_extra_config("dcp_gather_scatter_stream", "model")
        if stream not in ("model", "side"):
            raise ValueError(
                "kv_connector_extra_config.dcp_gather_scatter_stream must be "
                f"'model' or 'side', got {stream!r}"
            )
        on_model_stream = stream == "model"
        timeout = config.get_from_extra_config("dcp_gather_peer_timeout_s", 300.0)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError(
                "kv_connector_extra_config.dcp_gather_peer_timeout_s must be a number"
            )
        enabled = config.get_from_extra_config("dcp_gather", None)
        if enabled is not None and not isinstance(enabled, bool):
            raise ValueError("kv_connector_extra_config.dcp_gather must be a bool")
        return cls(
            enabled=enabled,
            owner=get_bool("dcp_gather_owner", True),
            scatter_on_model_stream=on_model_stream,
            num_slots=get_int("dcp_gather_slots", 8),
            num_ctas=get_int("dcp_gather_ctas", 264 if on_model_stream else 132),
            peer_timeout_s=float(timeout),
        )


@dataclass(frozen=True)
class GatherRemoteGeometry:
    """A non-DCP prefill's page geometry, per selected region."""

    base_addrs: list[int]
    block_lens: list[int]
    block_strides: list[int]
    region_num_blocks: list[int]
    device_id: int
    kv_cache_layout: str

    @classmethod
    def of(cls, meta: NixlAgentMetadata) -> GatherRemoteGeometry:
        num_regions = len(meta.kv_caches_base_addr)
        return cls(
            base_addrs=list(meta.kv_caches_base_addr),
            block_lens=list(meta.block_lens),
            block_strides=list(meta.block_strides),
            region_num_blocks=list(
                meta.region_num_blocks or [meta.num_blocks] * num_regions
            ),
            device_id=meta.device_id,
            kv_cache_layout=meta.kv_cache_layout,
        )


@dataclass(frozen=True)
class PageLayout:
    """How a page orders the bytes of its tokens.

    `tile_tokens == 0`: token-major, `sub_bytes == (bytes_per_token,)`.
    Otherwise each tile of `tile_tokens` tokens stores sub-array 0 of all its
    tokens, then sub-array 1 of all its tokens, and so on.
    """

    sub_bytes: tuple[int, ...]
    tile_tokens: int = 0

    @property
    def bytes_per_token(self) -> int:
        return sum(self.sub_bytes)


@dataclass(frozen=True)
class GatherRegion:
    """One attention region read through the staging buffer."""

    remote_pos: int  # position in the remote's selected region list
    local_region: int
    remote_page_len: int
    remote_page_stride: int
    remote_num_blocks: int
    remote_base_addr: int
    local_page_len: int
    layout: PageLayout
    staging_offset: int  # byte offset of this region's slots in the staging


@dataclass(frozen=True)
class DirectRegion:
    """A head-sharded, non-DCP attention region (e.g. a GQA draft).

    Pages are `[heads, tokens, bytes per token-head]`. The prefill page holds
    every KV head of `sub_blocks` local blocks, so each of this rank's `heads`
    heads of local sub-block `k` is one contiguous run of `head_run` bytes,
    read directly into that head of the local block: no staging.
    """

    remote_pos: int
    local_region: int
    sub_blocks: int  # local blocks per prefill block
    heads: int  # this rank's KV heads
    head_run: int  # bytes of one head in a local block
    remote_head_addr: int  # this rank's first head in prefill block 0
    remote_head_len: int  # bytes of one head in a prefill block
    remote_page_stride: int
    remote_num_blocks: int


# Columns of a region row of the scatter kernel (int64): staging address of
# the region's slot 0, remote page bytes, address of destination block 0,
# destination block stride, the page layout in 4-byte words (`layout_words`),
# then the DCP rank whose tokens the row copies.
SCATTER_REGION_COLS = 8


def layout_words(layout: PageLayout) -> tuple[int, int, int]:
    """(sub-array 0 words, sub-array 1 words, tile tokens) of a page layout.

    The scatter kernel moves 4-byte words. A token-major page is one
    sub-array with tiles of one token.
    """
    subs = layout.sub_bytes
    if len(subs) > 2 or any(sub % 4 for sub in subs):
        raise NotImplementedError(
            f"DCP gather scatter needs at most two sub-arrays of whole 4-byte "
            f"words per token, got {layout}"
        )
    if layout.tile_tokens == 0 and len(subs) != 1:
        raise NotImplementedError(f"Token-major layout with sub-arrays: {layout}")
    return subs[0] // 4, subs[1] // 4 if len(subs) == 2 else 0, layout.tile_tokens or 1


@triton.jit
def _scatter_rank_tokens_kernel(
    regions,  # (num_regions, SCATTER_REGION_COLS) int64
    index,  # int32: `count` staging slots, then per region `count` local blocks
    count,
    num_regions,
    local_tokens,
    dcp_size,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_WORDS: tl.constexpr,
    REGION_COLS: tl.constexpr,
):
    """Copy local token `l` of each staged page from remote token `l * dcp + rank`
    (`rank` from the row: a row copies one DCP rank's tokens).

    A page is tiles of `tile` tokens; a tile holds sub-array 0 of its tokens
    (`w0` words each), then sub-array 1 (`w1` words each). Programs stride
    over (page, token block) units; a local block of -1 is no page.
    """
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    blocks = tl.cdiv(local_tokens, BLOCK_TOKENS)
    num_units = num_regions * count * blocks
    rows = tl.arange(0, BLOCK_TOKENS)
    cols = tl.arange(0, BLOCK_WORDS)
    unit = pid
    while unit < num_units:
        page = unit // blocks
        local_block = tl.load(index + count + page)
        if local_block >= 0:
            region = page // count
            slot = tl.load(index + page - region * count)
            row = regions + region * REGION_COLS
            src = (tl.load(row) + slot * tl.load(row + 1)).to(tl.pointer_type(tl.int32))
            dst = (tl.load(row + 2) + local_block * tl.load(row + 3)).to(
                tl.pointer_type(tl.int32)
            )
            w0 = tl.load(row + 4).to(tl.int32)
            w1 = tl.load(row + 5).to(tl.int32)
            tile = tl.load(row + 6).to(tl.int32)
            dcp_rank = tl.load(row + 7).to(tl.int32)
            tile_words = tile * (w0 + w1)
            local = (unit - page * blocks) * BLOCK_TOKENS + rows
            in_page = local < local_tokens
            remote = local * dcp_size + dcp_rank
            src_tile = (remote // tile) * tile_words
            src_pos = remote % tile
            dst_tile = (local // tile) * tile_words
            dst_pos = local % tile
            for start in range(0, w0, BLOCK_WORDS):
                word = start + cols
                mask = in_page[:, None] & (word < w0)[None, :]
                s = src_tile[:, None] + src_pos[:, None] * w0 + word[None, :]
                d = dst_tile[:, None] + dst_pos[:, None] * w0 + word[None, :]
                tl.store(dst + d, tl.load(src + s, mask=mask), mask=mask)
            for start in range(0, w1, BLOCK_WORDS):
                word = start + cols
                mask = in_page[:, None] & (word < w1)[None, :]
                s = src_tile[:, None] + tile * w0 + src_pos[:, None] * w1
                d = dst_tile[:, None] + tile * w0 + dst_pos[:, None] * w1
                tl.store(
                    dst + d + word[None, :],
                    tl.load(src + s + word[None, :], mask=mask),
                    mask=mask,
                )
        unit += num_programs


def scatter_rank_tokens(
    regions: torch.Tensor,
    index: torch.Tensor,
    count: int,
    local_tokens: int,
    dcp_size: int,
    num_ctas: int,
    block_tokens: int = 128,
    block_words: int = 16,
) -> None:
    """One launch for every staged page of a gather round.

    `regions`: (R, SCATTER_REGION_COLS) int64 on the device. `index`: int32
    on the device, the round's `count` staging slots, then for each region
    the `count` local blocks the slots go to (-1: none). Remote pages hold
    `local_tokens * dcp_size` tokens; pages are 4-byte aligned.
    """
    num_regions = regions.shape[0]
    units = num_regions * count * triton.cdiv(local_tokens, block_tokens)
    if units == 0:
        return
    _scatter_rank_tokens_kernel[(min(num_ctas, units),)](
        regions,
        index,
        count,
        num_regions,
        local_tokens,
        dcp_size,
        BLOCK_TOKENS=block_tokens,
        BLOCK_WORDS=block_words,
        REGION_COLS=SCATTER_REGION_COLS,
    )


def page_view(
    cache: torch.Tensor, base_addr: int, num_blocks: int, page_len: int, stride: int
) -> torch.Tensor:
    """(num_blocks, page_len) uint8 view of a region's pages."""
    storage = cache.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=cache.device).set_(
        storage,
        base_addr - storage.data_ptr(),
        (num_blocks, page_len),
        (stride, 1),
    )


@dataclass
class GatherJob:
    """Attention pages one request still has to gather from one remote."""

    req_id: str
    engine_id: str
    remote_rank: int
    # Per gather region: (local block, remote block) pairs, in read order.
    items: list[list[tuple[int, int]]]
    next_pos: int = 0
    # Slots read by the round in flight; scattered once its reads finish.
    round_slots: list[int] = field(default_factory=list)
    round_pos: int = 0
    # Completion of the last scatter launched on the gather stream.
    scatter_event: torch.cuda.Event | None = None
    # (regions, positions) local blocks of `items`, -1 past a region's end.
    local_blocks: np.ndarray | None = None
    # Owner mode: positions this rank reads (`next_pos` indexes them), the
    # positions other ranks write into this rank, the round's pack slots and
    # positions, packs waiting for their kernel (event, positions, pack
    # slots), and writes to the other ranks still in flight.
    owned: list[int] | None = None
    peer_needed: frozenset[int] = frozenset()
    round_pack: list[int] = field(default_factory=list)
    round_positions: list[int] = field(default_factory=list)
    packed: list[tuple[torch.cuda.Event, list[int], list[int]]] = field(
        default_factory=list
    )
    pushing: int = 0
    failed_sent: bool = False
    # Positions landed from their owners so far, and when the last one did.
    peer_landed: int = 0
    peer_progress_at: float = field(default_factory=time.monotonic)

    @property
    def num_positions(self) -> int:
        return max((len(i) for i in self.items), default=0)

    @property
    def done(self) -> bool:
        return not self.round_slots and self.next_pos >= self.num_positions


class StagingSlots:
    """Free list of staging slots, released once their scatter finished."""

    def __init__(self, num_slots: int):
        self.free: deque[int] = deque(range(num_slots))
        self._releasing: list[tuple[torch.cuda.Event | None, list[int]]] = []

    def reclaim(self) -> None:
        still = []
        for event, slots in self._releasing:
            if event is None or event.query():
                self.free.extend(slots)
            else:
                still.append((event, slots))
        self._releasing = still

    def take(self, count: int) -> list[int]:
        self.reclaim()
        return [self.free.popleft() for _ in range(min(count, len(self.free)))]

    def release_after(self, event: torch.cuda.Event | None, slots: list[int]) -> None:
        if slots:
            self._releasing.append((event, slots))


class DcpGather:
    """Decode-side state and steps of the gather path of one NIXL worker.

    The worker creates it when `dcp_gather` is set and, with `dcp_gather`
    unset, for a hybrid (Mamba) DCP decoder that pulls.
    """

    def __init__(self, worker: NixlBaseConnectorWorker, config: DcpGatherConfig):
        self.worker = worker
        self._gather_config = config
        # Owner mode: one rank of the DCP group reads each page and writes the
        # other ranks' tokens into their KV caches.
        self.owner = config.owner
        # DCP rank -> peer info (agent name, KV region bases/strides/lengths).
        self._gather_peers: dict[int, dict[str, Any]] = {}
        # Their agent names: only their notifications are gather notifications.
        self._peer_agents: frozenset[str] = frozenset()
        # Staging and pack buffers: reserved when the KV caches are registered
        # with `dcp_gather` set, else when the first prefill that takes the
        # gather path pairs (`setup_remote`).
        self._reserved_staging: torch.Tensor | None = None
        self._reserved_pack: torch.Tensor | None = None
        self._gather_peer_dst: dict[int, int] = {}
        self._gather_peer_offsets: np.ndarray | None = None
        self._gather_pack: torch.Tensor | None = None
        self._gather_pack_handle: int | None = None
        self._gather_pack_slots: StagingSlots | None = None
        self._gather_pack_tables: dict[EngineId, torch.Tensor] = {}
        self._gather_pack_offsets: list[int] = []
        # Request -> positions written into this rank by their owners, and
        # when the first arrived (entries of unknown requests expire).
        self._gather_peer_pages: dict[ReqId, tuple[set[int], float]] = {}
        self._gather_peer_failed: dict[ReqId, float] = {}
        # Writes to the other ranks in flight: [req, handles, pack slots].
        self._gather_push_rounds: list[list[Any]] = []
        self._gather_lock = threading.Lock()
        self._gather_engines: set[EngineId] = set()
        self.regions: dict[EngineId, list[GatherRegion]] = {}
        self._gather_remote_offsets: dict[EngineId, np.ndarray] = {}
        self._gather_dst_handles: dict[EngineId, int] = {}
        self.jobs: dict[ReqId, GatherJob] = {}
        self._gather_num_slots = self._gather_config.num_slots
        self._gather_num_ctas = self._gather_config.num_ctas
        # Side stream of the scatters (`dcp_gather_scatter_stream="side"`).
        self._gather_stream: torch.cuda.Stream | None = None
        self._gather_scatter_tables: dict[EngineId, torch.Tensor] = {}
        self._gather_staging: torch.Tensor | None = None
        self._gather_local_handle: int | None = None
        self._gather_slots: StagingSlots | None = None
        self._gather_page_lens: tuple[int, ...] | None = None
        self._gather_local_pages: dict[int, torch.Tensor] = {}
        self.local_region_groups: dict[int, list[int]] = {}
        # Head-sharded non-DCP regions, read without staging.
        self.direct: dict[EngineId, list[DirectRegion]] = {}
        self._gather_direct_dst_handles: dict[EngineId, int] = {}
        self._gather_direct_remote_offsets: dict[EngineId, np.ndarray] = {}
        self._gather_direct_local_handle: int | None = None
        self._gather_direct_local_offsets: np.ndarray | None = None

    def add_engine(self, engine_id: EngineId) -> None:
        with self._gather_lock:
            self._gather_engines.add(engine_id)

    def has_engine(self, engine_id: EngineId) -> bool:
        return engine_id in self._gather_engines

    def setup_local(self) -> None:
        """Load the DCP group's agents once the KV caches are registered.

        With `dcp_gather` set, first reserve the gather buffers, so that a lack
        of memory for them shows at startup rather than at the first pull.
        Unset, the first prefill that takes the gather path reserves them
        (`setup_remote`): a decoder whose prefills all pair through the
        regular path (e.g. DCP prefills) never holds them.
        """
        if self._gather_config.enabled:
            self._reserve_buffers()
        self.exchange_peers()

    def _staged_local_regions(self) -> list[int]:
        """Local regions whose pages a gather pull stages (DCP-sharded KV)."""
        w = self.worker
        sharded = [group.dcp_sharded for group in w.kv_cache_config.transfer_groups]
        staged = []
        for region in range(w.num_regions):
            if region in w._ssm_region_indices or region == w._ple_region_index:
                continue
            groups = [
                group
                for group, group_regions in enumerate(w._group_region_indices)
                if group_regions and region in group_regions
            ]
            if groups and all(sharded[group] for group in groups):
                staged.append(region)
        return staged

    def _reserve_buffers(self) -> None:
        """Allocate the staging buffer (and the owner mode's pack buffer).

        Each holds `dcp_gather_slots` prefill pages of every staged region,
        i.e. slots x DCP size x the local page bytes of those regions.
        """
        w = self.worker
        if w._TRANSFER_MODE != "pull" or w.dcp_size == 1:
            return
        staged = self._staged_local_regions()
        if not staged:
            return
        size = (
            self._gather_num_slots
            * w.dcp_size
            * sum(w.block_len_per_layer[region] for region in staged)
        )
        device = w.device_kv_caches[w.region_names[staged[0]]].device
        self._reserved_staging = torch.empty(size, dtype=torch.uint8, device=device)
        if self.owner:
            self._reserved_pack = torch.empty(size, dtype=torch.uint8, device=device)
        logger.info(
            "NIXL DCP gather: reserved %.2f GiB of GPU memory for %d regions",
            size * (2 if self.owner else 1) / 2**30,
            len(staged),
        )

    @staticmethod
    def _carve(buffer: torch.Tensor | None, size: int) -> torch.Tensor:
        """The first `size` bytes of a reserved buffer."""
        reserved = 0 if buffer is None else buffer.numel()
        if buffer is None or reserved < size:
            raise RuntimeError(
                f"DCP gather needs {size} bytes of buffer, {reserved} reserved"
            )
        return buffer[:size]

    def exchange_peers(self) -> None:
        """Load the agents of the other ranks of this DCP group (owner mode).

        Collective over the DCP group's CPU group: every rank registers its
        KV caches, then learns where the others' are so that it can write
        their tokens of the pages it owns straight into them.
        """
        if not self.owner or self.worker.dcp_size == 1:
            return
        group = get_dcp_group()
        info = {
            "rank": self.worker.dcp_rank,
            "agent": self.worker.nixl_wrapper.get_agent_metadata(),
            "device_id": self.worker.device_id,
            "bases": [
                int(b)
                for b in self.worker.kv_caches_base_addr[self.worker.engine_id][
                    self.worker.tp_rank
                ]
            ],
            "strides": [int(b) for b in self.worker.block_stride_per_layer],
            "lens": [int(b) for b in self.worker.block_len_per_layer],
            "num_blocks": [int(b) for b in self.worker.region_num_blocks],
            "reg_cuts": self.worker._k31_reg_cuts,
        }
        gathered: list[Any] = [None] * group.world_size
        torch.distributed.all_gather_object(gathered, info, group=group.cpu_group)
        ranks = sorted(peer["rank"] for peer in gathered)
        if ranks != list(range(self.worker.dcp_size)):
            raise RuntimeError(f"DCP gather owner mode: DCP group ranks {ranks}")
        peer_agents: set[str] = set()
        for peer in gathered:
            if peer["rank"] == self.worker.dcp_rank:
                continue
            name = self.worker.nixl_wrapper.add_remote_agent(peer["agent"])
            self._gather_peers[peer["rank"]] = dict(peer, name=name, agent=None)
            # NIXL returns the name as bytes but keys notifications by str.
            peer_agents.add(name.decode() if isinstance(name, bytes) else name)
        self._peer_agents = frozenset(peer_agents)
        logger.info(
            "NIXL DCP gather owner mode: DCP rank %d loaded %d peer agents",
            self.worker.dcp_rank,
            len(self._gather_peers),
        )

    def pairs_with(
        self,
        meta: NixlAgentMetadata,
        remote_tp_size: int,
        remote_dcp_size: int,
        remote_pp_size: int,
    ) -> bool:
        """Whether reads from this remote go through the gather staging."""
        if not (
            self.worker._TRANSFER_MODE == "pull"
            and self.worker.dcp_size > 1
            and remote_dcp_size == 1
            and remote_tp_size == 1
        ):
            return False
        parallel_config = self.worker.vllm_config.parallel_config
        reasons = []
        if remote_pp_size != 1:
            reasons.append(f"prefill PP size {remote_pp_size}")
        if parallel_config.cp_kv_cache_interleave_size != 1:
            reasons.append("cp_kv_cache_interleave_size != 1")
        if self.worker.pcp_size != 1:
            reasons.append("PCP")
        if self.worker.use_host_buffer:
            reasons.append("host buffer")
        if (
            self.worker._physical_blocks_per_logical_kv_block != 1
            or meta.physical_blocks_per_logical_kv_block != 1
        ):
            reasons.append("kernel blocks smaller than logical blocks")
        if meta.block_size != self.worker.block_size * self.worker.dcp_size:
            reasons.append(
                f"prefill block size {meta.block_size} != local "
                f"{self.worker.block_size} x DCP {self.worker.dcp_size}"
            )
        # A head-sharded draft is read directly (`DirectRegion`), which needs
        # DCP to leave it whole.
        draft = set(self.worker._head_sharded_draft_regions)
        if self.worker._dcp_replicated_groups or (
            draft and draft & set(self._staged_local_regions())
        ):
            reasons.append("DCP-replicated MLA or DCP-sharded draft KV")
        if reasons:
            raise NotImplementedError(
                "The DCP gather (dcp_gather) cannot pair engine "
                f"{meta.engine_id}: " + "; ".join(reasons)
            )
        return True

    def _gather_page_layout(self, local_region: int) -> PageLayout:
        """Byte order of the tokens in a local attention page."""
        page_len = self.worker.block_len_per_layer[local_region]
        bytes_per_token, rem = divmod(page_len, self.worker.block_size)
        if rem:
            raise NotImplementedError(
                f"Region {self.worker.region_names[local_region]} pages of {page_len} "
                f"bytes do not hold {self.worker.block_size} whole tokens"
            )
        members = self.worker.region_members[local_region]
        # DSA indexer key caches (e.g. `self_attn.dsa_indexer.k_cache`) hold,
        # per tile of tokens, the tile's values, then its scales.
        if any(name.endswith("indexer.k_cache") for name in members):
            if self.worker.block_size % _INDEXER_TILE_TOKENS:
                raise NotImplementedError(
                    f"Region {self.worker.region_names[local_region]}: block size "
                    f"{self.worker.block_size} is not a multiple of the "
                    f"{_INDEXER_TILE_TOKENS}-token indexer tile"
                )
            return PageLayout(
                sub_bytes=(
                    bytes_per_token - _INDEXER_SCALE_BYTES,
                    _INDEXER_SCALE_BYTES,
                ),
                tile_tokens=_INDEXER_TILE_TOKENS,
            )
        return PageLayout(sub_bytes=(bytes_per_token,))

    def _gather_layout_checked(self, local_region: int) -> PageLayout:
        """Page layout of a staged region, checked for the scatter kernel."""
        layout = self._gather_page_layout(local_region)
        layout_words(layout)
        if self.worker.block_stride_per_layer[local_region] % 4:
            raise NotImplementedError(
                f"Region {self.worker.region_names[local_region]}: block stride "
                f"{self.worker.block_stride_per_layer[local_region]} is not "
                "4-byte aligned"
            )
        return layout

    def setup_remote(
        self,
        engine_id: EngineId,
        remote_agent_name: str,
        geometry: GatherRemoteGeometry,
        pairs: _RegionPairs,
        remote_mem_type: str,
    ) -> None:
        """Descriptor lists of the staged attention reads for one prefill.

        DCP-sharded regions (MLA, indexer) go through the staging; a
        head-sharded non-DCP region (a GQA draft) is read directly, one head
        slice of the prefill page per local block.
        """
        ssm_positions = set(pairs.remote_ssm_regions or ())
        num_slots = self._gather_num_slots
        region_groups = {
            region: sorted(
                group
                for group, group_regions in enumerate(self.worker._group_region_indices)
                if group_regions and region in group_regions
            )
            for region in range(self.worker.num_regions)
        }
        group_dcp_sharded = [
            group.dcp_sharded for group in self.worker.kv_cache_config.transfer_groups
        ]
        tp_ratio = (
            self.worker.transfer_topo.tp_ratio(1) if self.worker.transfer_topo else 1
        )
        # The regions the reserved staging buffer was sized for.
        staged = set(self._staged_local_regions())
        regions: list[GatherRegion] = []
        direct: list[DirectRegion] = []
        staging_offset = 0
        for pos, local in enumerate(pairs.partner):
            if pos in ssm_positions or pos == pairs.remote_ple_region:
                continue
            if (
                local in self.worker._ssm_region_indices
                or local == self.worker._ple_region_index
            ):
                raise NotImplementedError(
                    f"Remote attention region {pos} pairs with local state "
                    f"region {self.worker.region_names[local]}"
                )
            remote_len = geometry.block_lens[pos]
            local_len = self.worker.block_len_per_layer[local]
            sharded = {group_dcp_sharded[g] for g in region_groups[local]}
            if sharded == {False}:
                # Heads outermost in a page: our heads are one contiguous slice.
                if self.worker.kv_cache_layout not in ("BLHNC", "LBHNC") or (
                    geometry.kv_cache_layout != self.worker.kv_cache_layout
                ):
                    raise NotImplementedError(
                        f"Region {self.worker.region_names[local]}: head-sharded "
                        "gather needs a heads-outer KV layout on both sides, "
                        f"got local={self.worker.kv_cache_layout}, "
                        f"remote={geometry.kv_cache_layout}"
                    )
                heads = {
                    self.worker._layer_specs[name].num_heads
                    for name in self.worker.region_members[local]
                }
                num_heads = min(heads, default=0)
                if (
                    len(heads) != 1
                    or local_len % num_heads
                    or remote_len != local_len * self.worker.dcp_size * tp_ratio
                ):
                    raise NotImplementedError(
                        f"Region {self.worker.region_names[local]}: prefill page of "
                        f"{remote_len} bytes is not {self.worker.dcp_size} blocks x "
                        f"{tp_ratio} head slices of {local_len}-byte local pages "
                        f"of {sorted(heads)} heads"
                    )
                head_len = remote_len // tp_ratio
                direct.append(
                    DirectRegion(
                        remote_pos=pos,
                        local_region=local,
                        sub_blocks=self.worker.dcp_size,
                        heads=num_heads,
                        head_run=local_len // num_heads,
                        remote_head_addr=geometry.base_addrs[pos]
                        + (self.worker.tp_rank % tp_ratio) * head_len,
                        remote_head_len=head_len // num_heads,
                        remote_page_stride=geometry.block_strides[pos],
                        remote_num_blocks=geometry.region_num_blocks[pos],
                    )
                )
                continue
            if local not in staged:
                raise NotImplementedError(
                    f"Region {self.worker.region_names[local]} is in no cache group "
                    "or mixes DCP-sharded and unsharded ones"
                )
            if remote_len != local_len * self.worker.dcp_size:
                raise NotImplementedError(
                    f"Region {self.worker.region_names[local]}: prefill page of "
                    f"{remote_len} bytes is not {self.worker.dcp_size} local pages "
                    f"of {local_len} bytes"
                )
            regions.append(
                GatherRegion(
                    remote_pos=pos,
                    local_region=local,
                    remote_page_len=remote_len,
                    remote_page_stride=geometry.block_strides[pos],
                    remote_num_blocks=geometry.region_num_blocks[pos],
                    remote_base_addr=geometry.base_addrs[pos],
                    local_page_len=local_len,
                    layout=self._gather_layout_checked(local),
                    staging_offset=staging_offset,
                )
            )
            staging_offset += remote_len * num_slots
        page_lens = tuple(r.remote_page_len for r in regions)

        with self._gather_lock:
            if self._gather_staging is None:
                if self._reserved_staging is None:
                    self._reserve_buffers()
                staging = self._carve(self._reserved_staging, staging_offset)
                base = staging.data_ptr()
                staging_ranges = [(base, staging_offset, self.worker.device_id, "")]
                if _k31_reg.REG_CHUNK:
                    staging_ranges = _k31_reg.chunk_registration(
                        staging_ranges,
                        [base + r.staging_offset for r in regions],
                        [r.remote_page_len for r in regions],
                        [r.remote_page_len for r in regions],
                        [num_slots for _ in regions],
                    )
                    self.worker._k31_reg_cuts = _k31_reg.merge_cuts(
                        self.worker._k31_reg_cuts, staging_ranges
                    )
                if self.worker.nixl_memory_type == "VRAM":
                    # Same alias guard as the main KV registration (matters when
                    # VLLM_K31_NIXL_REG_CHUNK_GB=0 leaves regions >= 4 GiB). R2
                    # decode runs without DCP; this path is DCP-gather only.
                    _k31_reg.check_registration(staging_ranges, "DCP gather staging")
                descs = self.worker.nixl_wrapper.get_reg_descs(
                    staging_ranges, self.worker.nixl_memory_type
                )
                self.worker.nixl_wrapper.register_memory(
                    descs, backends=self.worker.nixl_backends
                )
                self.worker._registered_descs.append(descs)
                local_rows = np.array(
                    [
                        [
                            base + r.staging_offset,
                            r.remote_page_len,
                            self.worker.device_id,
                            r.remote_page_len,
                            num_slots,
                        ]
                        for r in regions
                    ],
                    dtype=np.uint64,
                )
                self._gather_local_handle = self.worker.nixl_wrapper.prep_xfer_dlist(
                    "NIXL_INIT_AGENT",
                    _k31_reg.split_strided(local_rows, self.worker._k31_reg_cuts),
                    mem_type=self.worker.nixl_memory_type,
                )
                self._gather_staging = staging
                self._gather_slots = StagingSlots(num_slots)
                self._gather_page_lens = page_lens
                self.local_region_groups = region_groups
                if self.owner:
                    self._setup_gather_owner(regions, num_slots)
                if direct:
                    local_bases = self.worker.kv_caches_base_addr[
                        self.worker.engine_id
                    ][self.worker.tp_rank]
                    # One row per (region, head): head j of local block b.
                    direct_rows = np.array(
                        [
                            [
                                local_bases[d.local_region] + j * d.head_run,
                                d.head_run,
                                self.worker.device_id,
                                self.worker.block_stride_per_layer[d.local_region],
                                self.worker.region_num_blocks[d.local_region],
                            ]
                            for d in direct
                            for j in range(d.heads)
                        ],
                        dtype=np.uint64,
                    )
                    self._gather_direct_local_handle = (
                        self.worker.nixl_wrapper.prep_xfer_dlist(
                            "NIXL_INIT_AGENT",
                            _k31_reg.split_strided(
                                direct_rows, self.worker._k31_reg_cuts
                            ),
                            mem_type=self.worker.nixl_memory_type,
                        )
                    )
                    self._gather_direct_local_offsets = np.cumsum(
                        [0, *direct_rows[:-1, 4]], dtype=np.int64
                    )
                logger.info(
                    "NIXL DCP gather: %d attention regions staged in %d slots "
                    "of %.1f MiB (%.2f GiB), layouts %s; %d head-sharded "
                    "regions read directly, %s heads per rank",
                    len(regions),
                    num_slots,
                    sum(page_lens) / 2**20,
                    staging_offset / 2**30,
                    sorted({r.layout for r in regions}, key=str),
                    len(direct),
                    sorted({d.heads for d in direct}),
                )
            elif self._gather_page_lens != page_lens:
                raise NotImplementedError(
                    f"Prefill engine {engine_id} lays out its attention pages "
                    "unlike the first prefill paired with the gather staging"
                )
            remote_rows = np.array(
                [
                    [
                        r.remote_base_addr,
                        r.remote_page_len,
                        geometry.device_id,
                        r.remote_page_stride,
                        r.remote_num_blocks,
                    ]
                    for r in regions
                ],
                dtype=np.uint64,
            )
            self._gather_dst_handles[engine_id] = (
                self.worker.nixl_wrapper.prep_xfer_dlist(
                    remote_agent_name,
                    _k31_reg.split_strided(
                        remote_rows, self.worker._k31_remote_cuts.get(engine_id)
                    ),
                    mem_type=remote_mem_type,
                )
            )
            self._gather_remote_offsets[engine_id] = np.cumsum(
                [0, *(r.remote_num_blocks for r in regions[:-1])], dtype=np.int64
            )
            if direct:
                # Per region, head j of sub-block k of prefill block b is desc
                # offset + (j * sub_blocks + k) * num_blocks + b.
                direct_remote_rows = np.array(
                    [
                        [
                            d.remote_head_addr + j * d.remote_head_len + k * d.head_run,
                            d.head_run,
                            geometry.device_id,
                            d.remote_page_stride,
                            d.remote_num_blocks,
                        ]
                        for d in direct
                        for j in range(d.heads)
                        for k in range(d.sub_blocks)
                    ],
                    dtype=np.uint64,
                )
                self._gather_direct_dst_handles[engine_id] = (
                    self.worker.nixl_wrapper.prep_xfer_dlist(
                        remote_agent_name,
                        _k31_reg.split_strided(
                            direct_remote_rows,
                            self.worker._k31_remote_cuts.get(engine_id),
                        ),
                        mem_type=remote_mem_type,
                    )
                )
                self._gather_direct_remote_offsets[engine_id] = np.cumsum(
                    [
                        0,
                        *(
                            d.heads * d.sub_blocks * d.remote_num_blocks
                            for d in direct[:-1]
                        ),
                    ],
                    dtype=np.int64,
                )
            self.direct[engine_id] = direct
            self.regions[engine_id] = regions

    def _setup_gather_owner(self, regions: list[GatherRegion], num_slots: int) -> None:
        """Pack buffer and the other ranks' KV descriptors (owner mode).

        Pack slot `p` of region `k` holds one local page per DCP rank:
        descriptor `k * num_slots * dcp + p * dcp + rank`. Peer descriptor of
        local block `b` of region `k`: `offsets[k] + b`.
        """
        if len(self._gather_peers) != self.worker.dcp_size - 1:
            raise RuntimeError(
                "DCP gather owner mode needs the DCP group's agents "
                f"({len(self._gather_peers)} of {self.worker.dcp_size - 1} loaded)"
            )
        dcp = self.worker.dcp_size
        offsets = []
        size = 0
        for r in regions:
            offsets.append(size)
            size += num_slots * dcp * r.local_page_len
        pack = self._carve(self._reserved_pack, size)
        base = pack.data_ptr()
        pack_ranges = [(base, size, self.worker.device_id, "")]
        if _k31_reg.REG_CHUNK:
            pack_ranges = _k31_reg.chunk_registration(
                pack_ranges,
                [base + off for off in offsets],
                [r.local_page_len for r in regions],
                [r.local_page_len for r in regions],
                [num_slots * dcp for _ in regions],
            )
            self.worker._k31_reg_cuts = _k31_reg.merge_cuts(
                self.worker._k31_reg_cuts, pack_ranges
            )
        if self.worker.nixl_memory_type == "VRAM":
            _k31_reg.check_registration(pack_ranges, "DCP owner pack")
        descs = self.worker.nixl_wrapper.get_reg_descs(
            pack_ranges, self.worker.nixl_memory_type
        )
        self.worker.nixl_wrapper.register_memory(
            descs, backends=self.worker.nixl_backends
        )
        self.worker._registered_descs.append(descs)
        rows = np.array(
            [
                [
                    base + off,
                    r.local_page_len,
                    self.worker.device_id,
                    r.local_page_len,
                    num_slots * dcp,
                ]
                for r, off in zip(regions, offsets)
            ],
            dtype=np.uint64,
        )
        self._gather_pack_handle = self.worker.nixl_wrapper.prep_xfer_dlist(
            "NIXL_INIT_AGENT",
            _k31_reg.split_strided(rows, self.worker._k31_reg_cuts),
            mem_type=self.worker.nixl_memory_type,
        )
        self._gather_pack = pack
        self._gather_pack_offsets = offsets
        self._gather_pack_slots = StagingSlots(num_slots)
        for rank, peer in self._gather_peers.items():
            peer_rows = np.array(
                [
                    [
                        peer["bases"][r.local_region],
                        r.local_page_len,
                        peer["device_id"],
                        peer["strides"][r.local_region],
                        peer["num_blocks"][r.local_region],
                    ]
                    for r in regions
                ],
                dtype=np.uint64,
            )
            for r in regions:
                if (
                    peer["num_blocks"][r.local_region]
                    != self.worker.region_num_blocks[r.local_region]
                ):
                    raise RuntimeError(
                        f"DCP rank {rank} region {r.local_region} has "
                        f"{peer['num_blocks'][r.local_region]} blocks, this rank "
                        f"{self.worker.region_num_blocks[r.local_region]}"
                    )
                if peer["lens"][r.local_region] != r.local_page_len:
                    raise RuntimeError(
                        f"DCP rank {rank} region {r.local_region} page "
                        f"{peer['lens'][r.local_region]} != {r.local_page_len}"
                    )
            self._gather_peer_dst[rank] = self.worker.nixl_wrapper.prep_xfer_dlist(
                peer["name"],
                _k31_reg.split_strided(peer_rows, peer.get("reg_cuts")),
                mem_type=self.worker.nixl_memory_type,
            )
        self._gather_peer_offsets = np.cumsum(
            [0, *(self.worker.region_num_blocks[r.local_region] for r in regions[:-1])],
            dtype=np.int64,
        )
        logger.info(
            "NIXL DCP gather owner mode: pack buffer %d slots %.2f GiB, %d peers",
            num_slots,
            size / 2**30,
            len(self._gather_peer_dst),
        )

    def post_direct(
        self,
        req_id: ReqId,
        engine_id: EngineId,
        remote_rank: int,
        items: list[list[tuple[int, int, int]]],
    ) -> bool:
        """Read head-sharded regions straight into this rank's blocks.

        `items[r]`: (local block, sub-block, prefill block) of direct region r.
        """
        assert self._gather_direct_local_handle is not None
        assert self._gather_direct_local_offsets is not None
        direct = self.direct[engine_id]
        remote_offsets = self._gather_direct_remote_offsets[engine_id]
        local_ids: list[int] = []
        remote_ids: list[int] = []
        row = 0  # local desc row of (region, head 0)
        for r, (region, region_items) in enumerate(zip(direct, items)):
            for j in range(region.heads):
                local_offset = int(self._gather_direct_local_offsets[row + j])
                for local_block, sub_block, remote_block in region_items:
                    local_ids.append(local_offset + local_block)
                    remote_ids.append(
                        int(remote_offsets[r])
                        + (j * region.sub_blocks + sub_block) * region.remote_num_blocks
                        + remote_block
                    )
            row += region.heads
        handle = None
        try:
            handle = self.worker.nixl_wrapper.make_prepped_xfer(
                "READ",
                self._gather_direct_local_handle,
                np.asarray(local_ids, dtype=np.int32),
                self._gather_direct_dst_handles[engine_id],
                np.asarray(remote_ids, dtype=np.int32),
            )
            self.worker.nixl_wrapper.transfer(handle)
        except Exception as e:
            self.worker._log_failure(
                failure_type="transfer_setup_failed",
                req_id=req_id,
                msg="DCP gather direct read could not be posted",
                error=e,
                dst_engine_id=engine_id,
                remote_rank=remote_rank,
            )
            if not self.worker._handle_failed_transfer(
                req_id, handle, self.worker._recv_failures
            ):
                assert handle is not None
                self.worker._recving_transfers[req_id].append(handle)
            return False
        self.worker._recving_transfers[req_id].append(handle)
        return True

    def post_round(self, job: GatherJob) -> bool:
        """Read the next pages of a job into free staging slots."""
        assert self._gather_slots is not None
        assert self._gather_local_handle is not None
        slots = self._gather_slots.take(job.num_positions - job.next_pos)
        if not slots:
            return False
        pos = job.next_pos
        num_slots = self._gather_num_slots
        offsets = self._gather_remote_offsets[job.engine_id]
        local_ids: list[int] = []
        remote_ids: list[int] = []
        for k, items in enumerate(job.items):
            for slot, (_, remote_block) in zip(slots, items[pos : pos + len(slots)]):
                local_ids.append(k * num_slots + slot)
                remote_ids.append(int(offsets[k]) + remote_block)
        job.round_slots = slots
        job.round_pos = pos
        job.next_pos = pos + len(slots)
        handle = None
        try:
            handle = self.worker.nixl_wrapper.make_prepped_xfer(
                "READ",
                self._gather_local_handle,
                np.asarray(local_ids, dtype=np.int32),
                self._gather_dst_handles[job.engine_id],
                np.asarray(remote_ids, dtype=np.int32),
            )
            self.worker.nixl_wrapper.transfer(handle)
        except Exception as e:
            self.worker._log_failure(
                failure_type="transfer_setup_failed",
                req_id=job.req_id,
                msg="DCP gather read could not be posted",
                error=e,
                dst_engine_id=job.engine_id,
                remote_rank=job.remote_rank,
            )
            if not self.worker._handle_failed_transfer(
                job.req_id, handle, self.worker._recv_failures
            ):
                assert handle is not None
                self.worker._recving_transfers[job.req_id].append(handle)
            return False
        self.worker._recving_transfers[job.req_id].append(handle)
        return True

    def _local_attention_pages(self, local_region: int) -> torch.Tensor:
        pages = self._gather_local_pages.get(local_region)
        if pages is None:
            cache = self.worker.device_kv_caches[self.worker.region_names[local_region]]
            pages = page_view(
                cache,
                self.worker.kv_caches_base_addr[self.worker.engine_id][
                    self.worker.tp_rank
                ][local_region],
                self.worker.region_num_blocks[local_region],
                self.worker.block_len_per_layer[local_region],
                self.worker.block_stride_per_layer[local_region],
            )
            self._gather_local_pages[local_region] = pages
        return pages

    def _gather_scatter_table(self, engine_id: EngineId) -> torch.Tensor:
        """Device rows (SCATTER_REGION_COLS) of an engine's gather regions."""
        table = self._gather_scatter_tables.get(engine_id)
        if table is None:
            assert self._gather_staging is not None
            staging = self._gather_staging
            rows = []
            for region in self.regions[engine_id]:
                pages = self._local_attention_pages(region.local_region)
                rows.append(
                    (
                        staging.data_ptr() + region.staging_offset,
                        region.remote_page_len,
                        pages.data_ptr(),
                        pages.stride(0),
                        *layout_words(region.layout),
                        self.worker.dcp_rank,
                    )
                )
            table = torch.tensor(rows, dtype=torch.int64).to(staging.device)
            self._gather_scatter_tables[engine_id] = table
        return table

    def _scatter_gather_round(self, job: GatherJob) -> None:
        """Copy this rank's tokens of the round's staged pages into its KV.

        One kernel for the whole round, on the model's stream between steps
        or on a side stream (`dcp_gather_scatter_stream`). Its slots are
        freed, and the request is reported, once the kernel ran.
        """
        assert self._gather_staging is not None and self._gather_slots is not None
        device = self._gather_staging.device
        count = len(job.round_slots)
        if job.local_blocks is None:
            blocks = np.full((len(job.items), job.num_positions), -1, dtype=np.int32)
            for r, items in enumerate(job.items):
                blocks[r, : len(items)] = [local_block for local_block, _ in items]
            job.local_blocks = blocks
        index = np.concatenate(
            (
                np.asarray(job.round_slots, dtype=np.int32),
                job.local_blocks[:, job.round_pos : job.round_pos + count].ravel(),
            )
        )
        if self._gather_config.scatter_on_model_stream:
            # Queued behind this step's forward: runs alone at the step edge.
            stream = torch.cuda.current_stream(device)
        else:
            if self._gather_stream is None:
                self._gather_stream = torch.cuda.Stream(device=device)
            stream = self._gather_stream
        with torch.cuda.stream(stream):
            # Built on this stream, so the kernel runs after its upload.
            table = self._gather_scatter_table(job.engine_id)
            scatter_rank_tokens(
                table,
                torch.from_numpy(index).pin_memory().to(device, non_blocking=True),
                count,
                self.worker.block_size,
                self.worker.dcp_size,
                self._gather_num_ctas,
            )
            event = torch.cuda.Event()
            event.record(stream)
        self._gather_slots.release_after(event, job.round_slots)
        job.scatter_event = event
        job.round_slots = []

    def _advance_dcp_gather(
        self, done_recving: set[ReqId], newly_failed: set[ReqId]
    ) -> None:
        """Scatter finished rounds and post the next ones.

        A request stays out of `done_recving` until its last scatter ran.
        """
        assert self._gather_slots is not None
        for req_id, job in list(self.jobs.items()):
            failed = (
                req_id in newly_failed
                or req_id in self.worker._recv_failures
                or req_id not in self.worker._recving_metadata
            )
            if failed:
                if req_id not in self.worker._recving_transfers:
                    # No read can still write the round's slots.
                    self._gather_slots.release_after(None, job.round_slots)
                    if job.scatter_event is not None:
                        # The blocks go back to the scheduler: later model
                        # writes to them wait for the scatter.
                        torch.cuda.current_stream().wait_event(job.scatter_event)
                    del self.jobs[req_id]
                continue
            if req_id not in done_recving:
                continue
            if job.round_slots:
                self._scatter_gather_round(job)
            if job.next_pos < job.num_positions:
                done_recving.discard(req_id)
                posted = self.post_round(job)
                if not posted:
                    # Out of slots: poll again next step.
                    self.worker._recving_transfers.setdefault(req_id, [])
            elif job.scatter_event is not None and not job.scatter_event.query():
                # The last scatter is still running: report next step.
                done_recving.discard(req_id)
                self.worker._recving_transfers.setdefault(req_id, [])
            else:
                del self.jobs[req_id]

    # ------------------------------------------------------------------
    # Owner mode (`dcp_gather_owner`): each page is read by one rank
    # of the DCP group, which writes the other ranks' tokens into their KV.
    # ------------------------------------------------------------------

    def _gather_kernel_stream(self, device: torch.device) -> torch.cuda.Stream:
        if self._gather_config.scatter_on_model_stream:
            return torch.cuda.current_stream(device)
        if self._gather_stream is None:
            self._gather_stream = torch.cuda.Stream(device=device)
        return self._gather_stream

    def start_owner_job(self, job: GatherJob) -> None:
        """Split a request's pages between the ranks of the DCP group."""
        owners = [
            gather_page_owner(job.req_id, j, self.worker.dcp_size)
            for j in range(job.num_positions)
        ]
        job.owned = [j for j, o in enumerate(owners) if o == self.worker.dcp_rank]
        job.peer_needed = frozenset(
            j for j, o in enumerate(owners) if o != self.worker.dcp_rank
        )
        self.worker._recving_transfers.setdefault(job.req_id, [])
        if job.owned:
            self._post_gather_owner_round(job)

    def _post_gather_owner_round(self, job: GatherJob) -> bool:
        """Read the next owned pages into staging slots (each with a pack slot)."""
        assert self._gather_slots is not None and self._gather_pack_slots is not None
        assert self._gather_local_handle is not None and job.owned is not None
        slots = self._gather_slots.take(len(job.owned) - job.next_pos)
        pack = self._gather_pack_slots.take(len(slots))
        if len(pack) < len(slots):
            self._gather_slots.release_after(None, slots[len(pack) :])
            slots = slots[: len(pack)]
        if not slots:
            return False
        positions = job.owned[job.next_pos : job.next_pos + len(slots)]
        num_slots = self._gather_num_slots
        offsets = self._gather_remote_offsets[job.engine_id]
        local_ids: list[int] = []
        remote_ids: list[int] = []
        for k, items in enumerate(job.items):
            for slot, j in zip(slots, positions):
                if j < len(items):
                    local_ids.append(k * num_slots + slot)
                    remote_ids.append(int(offsets[k]) + items[j][1])
        job.round_slots = slots
        job.round_pack = pack
        job.round_positions = positions
        job.next_pos += len(slots)
        handle = None
        try:
            handle = self.worker.nixl_wrapper.make_prepped_xfer(
                "READ",
                self._gather_local_handle,
                np.asarray(local_ids, dtype=np.int32),
                self._gather_dst_handles[job.engine_id],
                np.asarray(remote_ids, dtype=np.int32),
            )
            self.worker.nixl_wrapper.transfer(handle)
        except Exception as e:
            self.worker._log_failure(
                failure_type="transfer_setup_failed",
                req_id=job.req_id,
                msg="DCP gather owner read could not be posted",
                error=e,
                dst_engine_id=job.engine_id,
                remote_rank=job.remote_rank,
            )
            if not self.worker._handle_failed_transfer(
                job.req_id, handle, self.worker._recv_failures
            ):
                assert handle is not None
                self.worker._recving_transfers[job.req_id].append(handle)
            return False
        self.worker._recving_transfers[job.req_id].append(handle)
        return True

    def _gather_pack_table(self, engine_id: EngineId) -> torch.Tensor:
        """Pack kernel rows: per region, one row per DCP rank (k-major).

        This rank's row writes its KV pages; another rank's row writes its
        local page into the pack buffer (block index = pack slot).
        """
        table = self._gather_pack_tables.get(engine_id)
        if table is None:
            assert self._gather_staging is not None and self._gather_pack is not None
            staging, pack, dcp = (
                self._gather_staging,
                self._gather_pack,
                self.worker.dcp_size,
            )
            rows = []
            for k, region in enumerate(self.regions[engine_id]):
                words = layout_words(region.layout)
                for rank in range(dcp):
                    if rank == self.worker.dcp_rank:
                        pages = self._local_attention_pages(region.local_region)
                        dst, stride = pages.data_ptr(), pages.stride(0)
                    else:
                        dst = (
                            pack.data_ptr()
                            + self._gather_pack_offsets[k]
                            + rank * region.local_page_len
                        )
                        stride = dcp * region.local_page_len
                    rows.append(
                        (
                            staging.data_ptr() + region.staging_offset,
                            region.remote_page_len,
                            dst,
                            stride,
                            *words,
                            rank,
                        )
                    )
            table = torch.tensor(rows, dtype=torch.int64).to(staging.device)
            self._gather_pack_tables[engine_id] = table
        return table

    def _pack_gather_round(self, job: GatherJob) -> None:
        """Copy every rank's tokens out of the round's staged pages."""
        assert self._gather_staging is not None and self._gather_slots is not None
        device = self._gather_staging.device
        blocks: list[int] = []
        for items in job.items:
            for rank in range(self.worker.dcp_size):
                for j, p in zip(job.round_positions, job.round_pack):
                    if j >= len(items):
                        blocks.append(-1)
                    elif rank == self.worker.dcp_rank:
                        blocks.append(items[j][0])
                    else:
                        blocks.append(p)
        index = np.concatenate(
            (
                np.asarray(job.round_slots, dtype=np.int32),
                np.asarray(blocks, dtype=np.int32),
            )
        )
        stream = self._gather_kernel_stream(device)
        with torch.cuda.stream(stream):
            table = self._gather_pack_table(job.engine_id)
            scatter_rank_tokens(
                table,
                torch.from_numpy(index).pin_memory().to(device, non_blocking=True),
                len(job.round_slots),
                self.worker.block_size,
                self.worker.dcp_size,
                self._gather_num_ctas,
            )
            event = torch.cuda.Event()
            event.record(stream)
        self._gather_slots.release_after(event, job.round_slots)
        job.packed.append((event, job.round_positions, job.round_pack))
        job.round_slots = []
        job.round_pack = []
        job.round_positions = []

    def _push_gather_round(
        self, job: GatherJob, positions: list[int], pack: list[int]
    ) -> None:
        """Write the other ranks' packed pages into their KV caches.

        One WRITE per peer; its notification tells the peer which positions
        landed (NIXL delivers it after the data).
        """
        assert self._gather_pack_handle is not None
        assert self._gather_peer_offsets is not None
        dcp, num_slots = self.worker.dcp_size, self._gather_num_slots
        notif = (
            f"{GATHER_PEER_NOTIF}{','.join(map(str, positions))}:{job.req_id}".encode()
        )
        posted: list[int] = []
        try:
            for rank, dst in self._gather_peer_dst.items():
                local_ids: list[int] = []
                remote_ids: list[int] = []
                for k, items in enumerate(job.items):
                    for j, p in zip(positions, pack):
                        if j < len(items):
                            local_ids.append(k * num_slots * dcp + p * dcp + rank)
                            remote_ids.append(
                                int(self._gather_peer_offsets[k]) + items[j][0]
                            )
                handle = self.worker.nixl_wrapper.make_prepped_xfer(
                    "WRITE",
                    self._gather_pack_handle,
                    np.asarray(local_ids, dtype=np.int32),
                    dst,
                    np.asarray(remote_ids, dtype=np.int32),
                    notif_msg=notif,
                )
                try:
                    self.worker.nixl_wrapper.transfer(handle)
                except Exception:
                    self.worker._try_release_xfer_handle(job.req_id, handle)
                    raise
                posted.append(handle)
        except Exception as e:
            self.worker._log_failure(
                failure_type="transfer_setup_failed",
                req_id=job.req_id,
                msg="DCP gather write to a peer could not be posted",
                error=e,
            )
            # Not the prefill's failure: fail the request, keep the engine.
            self.worker._handle_failed_transfer(
                job.req_id,
                None,
                self.worker._recv_failures,
                record_failed_transfer=False,
            )
        self._gather_push_rounds.append([job.req_id, posted, pack])
        job.pushing += 1

    def _poll_gather_pushes(self) -> None:
        """Release finished writes; a round's pack slots once all are done."""
        assert self._gather_pack_slots is not None
        still = []
        for rnd in self._gather_push_rounds:
            req_id, handles, pack = rnd
            pending = []
            for handle in handles:
                try:
                    state = self.worker.nixl_wrapper.check_xfer_state(handle)
                except Exception as e:
                    state = f"exception: {e}"
                if state == "DONE":
                    self.worker.nixl_wrapper.release_xfer_handle(handle)
                elif state == "PROC":
                    pending.append(handle)
                else:
                    self.worker._log_failure(
                        failure_type="transfer_failed",
                        req_id=req_id,
                        msg="DCP gather write to a peer failed",
                        xfer_state=state,
                    )
                    # Not the prefill's failure: fail the request only.
                    if not self.worker._handle_failed_transfer(
                        req_id,
                        handle,
                        self.worker._recv_failures,
                        record_failed_transfer=False,
                    ):
                        pending.append(handle)
            if pending:
                rnd[1] = pending
                still.append(rnd)
                continue
            self._gather_pack_slots.release_after(None, pack)
            job = self.jobs.get(req_id)
            if job is not None:
                job.pushing -= 1
        self._gather_push_rounds = still

    def _gather_fail_peers(self, job: GatherJob) -> None:
        if job.failed_sent:
            return
        job.failed_sent = True
        msg = f"{GATHER_PEER_FAIL}:{job.req_id}".encode()
        for peer in self._gather_peers.values():
            try:
                self.worker.nixl_wrapper.send_notif(peer["name"], notif_msg=msg)
            except Exception as e:
                self.worker._log_failure(
                    failure_type="notification_failed",
                    req_id=job.req_id,
                    msg="DCP gather failure not delivered to a peer",
                    error=e,
                    remote_agent_name=peer["name"],
                )

    def on_peer_notif(self, agent_name: str, msg: str) -> bool:
        """Record a peer's "pages landed" / "request failed" notification.

        Only notifications from the other ranks of this DCP group are read.
        """
        if agent_name not in self._peer_agents:
            return False
        if msg.startswith(GATHER_PEER_FAIL):
            self._gather_peer_failed[msg.split(":", 2)[2]] = time.monotonic()
            return True
        if msg.startswith(GATHER_PEER_NOTIF):
            _, positions, req_id = msg.split(":", 2)
            entry = self._gather_peer_pages.get(req_id)
            if entry is None:
                entry = self._gather_peer_pages[req_id] = (set(), time.monotonic())
            entry[0].update(int(p) for p in positions.split(","))
            return True
        return False

    def _advance_gather_owner(
        self, done_recving: set[ReqId], newly_failed: set[ReqId]
    ) -> None:
        """Pack finished reads, write packs to the peers, post next reads.

        A request is reported once its owned pages are packed and written,
        and every other position landed from its owner. Its own writes into
        the peers finish first, so no rank frees blocks a write still targets.
        """
        assert self._gather_slots is not None and self._gather_pack_slots is not None
        self._poll_gather_pushes()
        now = time.monotonic()
        for req_id, job in list(self.jobs.items()):
            got = self._gather_peer_pages.get(req_id)
            have = got[0] if got is not None else set()
            if len(have) > job.peer_landed:
                job.peer_landed = len(have)
                job.peer_progress_at = now
            if (
                req_id in self.worker._recving_metadata
                and req_id not in self.worker._recv_failures
            ):
                if req_id in self._gather_peer_failed:
                    self.worker._recv_failures.add(req_id)
                elif (
                    not job.peer_needed <= have
                    and now - job.peer_progress_at > self._gather_config.peer_timeout_s
                ):
                    logger.warning(
                        "DCP gather: request %s still misses positions %s; none "
                        "landed from their owners for %.0f s",
                        req_id,
                        sorted(job.peer_needed - have)[:8],
                        now - job.peer_progress_at,
                    )
                    self.worker._recv_failures.add(req_id)
            failed = (
                req_id in newly_failed
                or req_id in self.worker._recv_failures
                or req_id not in self.worker._recving_metadata
            )
            if failed:
                self._gather_fail_peers(job)
                for event, _, pack in job.packed:
                    self._gather_pack_slots.release_after(event, pack)
                    torch.cuda.current_stream().wait_event(event)
                job.packed = []
                if req_id in self.worker._recving_transfers or job.pushing:
                    if job.pushing:
                        # Writes into the peers' blocks are in flight: hold
                        # the request so that its blocks are not freed yet.
                        done_recving.discard(req_id)
                        self.worker._recving_transfers.setdefault(req_id, [])
                    continue
                self._gather_slots.release_after(None, job.round_slots)
                self._gather_pack_slots.release_after(None, job.round_pack)
                del self.jobs[req_id]
                self._gather_peer_pages.pop(req_id, None)
                self._gather_peer_failed.pop(req_id, None)
                continue
            read_done = req_id in done_recving
            if read_done and job.round_slots:
                self._pack_gather_round(job)
            while job.packed and job.packed[0][0].query():
                _, positions, pack = job.packed.pop(0)
                self._push_gather_round(job, positions, pack)
            assert job.owned is not None
            if read_done and not job.round_slots and job.next_pos < len(job.owned):
                self._post_gather_owner_round(job)
            complete = (
                read_done
                and not job.round_slots
                and job.next_pos >= len(job.owned)
                and not job.packed
                and job.pushing == 0
                and job.peer_needed <= have
                and req_id not in self.worker._recv_failures
            )
            if complete:
                del self.jobs[req_id]
                self._gather_peer_pages.pop(req_id, None)
            else:
                done_recving.discard(req_id)
                self.worker._recving_transfers.setdefault(req_id, [])
        # Notifications of requests this rank never ran (aborted early).
        for table in (self._gather_peer_pages, self._gather_peer_failed):
            for req_id in [
                r
                for r, v in table.items()
                if r not in self.jobs
                and r not in self.worker._recving_metadata
                and now - (v[1] if isinstance(v, tuple) else v) > 600
            ]:
                del table[req_id]

    def advance(
        self,
        done_recving: set[ReqId],
        newly_failed: set[ReqId],
    ) -> None:
        if not (self.jobs or self._gather_push_rounds):
            return
        if self.owner:
            self._advance_gather_owner(done_recving, newly_failed)
        else:
            self._advance_dcp_gather(done_recving, newly_failed)

    def release(self, engine_id: EngineId) -> None:
        with self._gather_lock:
            gather_handles = [
                self._gather_dst_handles.pop(engine_id, None),
                self._gather_direct_dst_handles.pop(engine_id, None),
            ]
            self._gather_engines.discard(engine_id)
            self.regions.pop(engine_id, None)
            self._gather_scatter_tables.pop(engine_id, None)
            self._gather_remote_offsets.pop(engine_id, None)
            self.direct.pop(engine_id, None)
            self._gather_direct_remote_offsets.pop(engine_id, None)
        for gather_handle in gather_handles:
            if gather_handle is not None:
                self.worker.nixl_wrapper.release_dlist_handle(gather_handle)
