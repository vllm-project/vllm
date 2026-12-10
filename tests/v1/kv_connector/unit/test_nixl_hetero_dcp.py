# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL pulls between prefill and decode of different DCP sizes, block sizes
and DCP interleaves.

DCP rank `r` of a side holds token `t` when `t // interleave % dcp_size == r`,
the interleave dividing the logical block (by default, under NIXL pull, it
is the logical block). The tests check the connector against owners
enumerated token by token and head by head, and pull a request byte for byte
between real workers."""

import ctypes
import dataclasses
import functools
import math
import queue
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import numpy as np
import pytest
import torch

from tests.v1.kv_connector.unit.utils import (
    create_vllm_config,
    expand_strided_descs,
    make_kv_cache_group,
)
from vllm.config import set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.utils import (
    EngineTransferInfo,
    TransferTopology,
    dcp_run_length,
    dcp_shared_ranks,
    expand_block_ids,
    transfer_block_positions,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    NixlConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
    NixlConnectorWorker,
)
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    ComponentSpec,
    KVCacheConfig,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)

pytestmark = pytest.mark.cpu_test

_ENGINE = "remote-engine"
# Recurrent state heads, sharded across TP, and KV heads of the draft, sharded
# across TP (replicated beyond 4 ranks) and held whole by every DCP rank.
_STATE_HEADS = 16
_DRAFT_HEADS = 4


def _owners(block_size: int, dcp_size: int, tokens: np.ndarray) -> np.ndarray:
    return tokens // block_size % dcp_size


def _heads(tp: int, rank: int, num_heads: int) -> set[int]:
    """The heads a TP rank holds: its share, or one head copied on
    `tp // num_heads` ranks."""
    if tp <= num_heads:
        return set(range(rank * num_heads // tp, (rank + 1) * num_heads // tp))
    return {rank * num_heads // tp}


# ======================================================================
# Ranks: who holds which tokens and heads, and who handshakes with whom
# ======================================================================

_SIZES = [(1, 1), (64, 2), (64, 3), (128, 4), (256, 8), (384, 2), (64, 16)]


@pytest.mark.parametrize("interleave,dcp_size", _SIZES)
@pytest.mark.parametrize("remote_interleave,remote_dcp_size", _SIZES)
def test_dcp_shared_ranks_match_token_owners(
    interleave, dcp_size, remote_interleave, remote_dcp_size
):
    """The DCP ranks holding a token in common, as found from every token."""
    period = math.lcm(interleave * dcp_size, remote_interleave * remote_dcp_size)
    tokens = np.arange(2 * period)
    expected = set(
        zip(
            _owners(interleave, dcp_size, tokens).tolist(),
            _owners(remote_interleave, remote_dcp_size, tokens).tolist(),
        )
    )
    assert expected == dcp_shared_ranks(
        interleave, dcp_size, remote_interleave, remote_dcp_size
    )
    if interleave == remote_interleave:
        run = dcp_run_length(interleave, dcp_size, remote_interleave, remote_dcp_size)
        assert run == math.gcd(dcp_size, remote_dcp_size)


@pytest.mark.parametrize(
    "dcp_size,interleave,block_size",
    [(1, 1, 64), (2, 64, 64), (4, 16, 64), (3, 8, 48), (16, 1, 16), (4, 64, 1024)],
)
@pytest.mark.parametrize("unit", [1, 8, 16])
@pytest.mark.parametrize("num_computed_blocks", [0, 2])
def test_transfer_block_positions_match_token_owners(
    dcp_size, interleave, block_size, unit, num_computed_blocks
):
    """A DCP rank holds its tokens in a row in its blocks, past its prefix
    cache hit; each `unit` of them that does not straddle a chunk is a run of
    the request at the position `transfer_block_positions` finds."""
    if (interleave if dcp_size > 1 else block_size) % unit:
        pytest.skip("a unit would straddle chunks")
    tokens = np.arange((num_computed_blocks + 3) * block_size * dcp_size)
    for rank in range(dcp_size):
        held = tokens[_owners(interleave, dcp_size, tokens) == rank]
        units = held[num_computed_blocks * block_size :].reshape(-1, unit)
        assert (np.diff(units, axis=1) == 1).all()
        positions = transfer_block_positions(
            len(units),
            block_size // unit,
            dcp_size=dcp_size,
            dcp_rank=rank,
            num_computed_blocks=num_computed_blocks,
            chunk_blocks=interleave // unit,
        )
        assert (positions * unit).tolist() == units[:, 0].tolist()
        if interleave == block_size:
            # A whole block to a rank, the default.
            default = transfer_block_positions(
                len(units),
                block_size // unit,
                dcp_size=dcp_size,
                dcp_rank=rank,
                num_computed_blocks=num_computed_blocks,
            )
            assert default.tolist() == positions.tolist()


# (TP, DCP) sizes up to 16, with DCP spanning TP or not.
_GRID = [
    (1, 1),
    (2, 2),
    (4, 1),
    (4, 2),
    (4, 4),
    (8, 2),
    (8, 8),
    (16, 1),
    (16, 4),
    (16, 16),
]


def _topology(tp_rank, tp, dcp, interleave, unsharded) -> TransferTopology:
    return TransferTopology(
        tp_rank=tp_rank,
        tp_size=tp,
        block_size=16,
        engine_id="local-engine",
        is_mla=True,
        is_mamba=unsharded,
        total_num_kv_heads=1,
        attn_backends=[],
        dcp_size=dcp,
        cp_interleave_size=interleave,
        has_dcp_unsharded_caches=unsharded,
    )


@pytest.mark.parametrize("local", _GRID)
@pytest.mark.parametrize("remote", _GRID)
@pytest.mark.parametrize("unsharded", [False, True])
def test_handshake_targets_match_brute_force_owners(local, remote, unsharded):
    """A rank handshakes with remote ranks that together hold every token its
    DCP rank holds and, with caches DCP holds whole, every head it holds; each
    of them holds some of it. Every remote rank hears from a rank."""
    (tp, dcp), (remote_tp, remote_dcp) = local, remote
    # Blocks that nest, that do not, and that are equal.
    for block_size, remote_block_size in [(64, 128), (384, 256), (64, 64)]:
        period = math.lcm(block_size * dcp, remote_block_size * remote_dcp)
        tokens = np.arange(2 * period)
        owners = _owners(block_size, dcp, tokens)
        remote_owners = _owners(remote_block_size, remote_dcp, tokens)
        readers: set[int] = set()
        for rank in range(tp):
            topo = _topology(rank, tp, dcp, block_size, unsharded)
            targets = topo.handshake_target_ranks(
                remote_tp, remote_dcp, remote_block_size
            )
            held = owners == rank % dcp
            target_dcp_ranks = [target % remote_dcp for target in targets]
            assert np.isin(remote_owners[held], target_dcp_ranks).all(), targets
            heads = _heads(tp, rank, _STATE_HEADS)
            for target in targets:
                shares_token = (held & (remote_owners == target % remote_dcp)).any()
                shares_head = heads & _heads(remote_tp, target, _STATE_HEADS)
                assert shares_token or (unsharded and shares_head), (rank, target)
            if unsharded:
                assert heads <= set().union(
                    *(_heads(remote_tp, target, _STATE_HEADS) for target in targets)
                )
            readers.update(targets)
        assert readers == set(range(remote_tp))


@pytest.mark.parametrize("dcp_size,remote_dcp_size", [(1, 4), (4, 1), (2, 3), (16, 8)])
@pytest.mark.parametrize(
    "ratio,per_block,remote_per_block",
    # Kernel blocks of ours `ratio` transfer blocks; logical blocks that nest,
    # that do not, and that are equal.
    [(1, 2, 1), (1, 1, 2), (1, 3, 2), (1, 2, 2), (2, 1, 2), (2, 1, 3)],
)
@pytest.mark.parametrize("num_tokens", [5, 1003])
@pytest.mark.parametrize("num_computed_blocks", [0, 1])
def test_pair_blocks_reads_each_lacked_unit_once(
    dcp_size,
    remote_dcp_size,
    ratio,
    per_block,
    remote_per_block,
    num_tokens,
    num_computed_blocks,
):
    """A DCP rank reads every transfer block it lacks up to the last token
    exactly once, from the remote rank holding it at the same position, and
    the reads from the remote ranks cover its blocks in a row."""
    unit = 16
    block_size = ratio * per_block * unit
    if num_computed_blocks * block_size * dcp_size >= num_tokens:
        pytest.skip("the prefix cache hit would cover the prompt")
    remote_ids = expand_block_ids(
        range(100, 100 + cdiv(num_tokens, remote_per_block * unit * remote_dcp_size)),
        remote_per_block,
    ).tolist()
    for rank in range(dcp_size):
        worker = object.__new__(NixlConnectorWorker)
        worker.dcp_size, worker.dcp_rank = dcp_size, rank
        worker._physical_blocks_per_group = [per_block]
        worker._remote_physical_blocks_per_group = {_ENGINE: [remote_per_block]}
        worker.transfer_topo = _topology(rank, dcp_size, dcp_size, block_size, False)
        worker.transfer_topo.block_size = ratio * unit
        worker.transfer_topo.register_remote_engine(
            _ENGINE,
            EngineTransferInfo(
                remote_tp_size=remote_dcp_size,
                remote_block_len=1,
                remote_block_size=unit,
                remote_physical_blocks_per_logical=remote_per_block,
                remote_dcp_size=remote_dcp_size,
            ),
        )
        num_blocks = cdiv(num_tokens, block_size * dcp_size) - num_computed_blocks
        local_ids = expand_block_ids(range(num_blocks), per_block).tolist()
        # Where each of our transfer blocks sits in the request, in units.
        units_per_block = per_block * ratio
        position = {
            u: (rank + (num_computed_blocks + u // units_per_block) * dcp_size)
            * units_per_block
            + u % units_per_block
            for u in expand_block_ids(local_ids, ratio).tolist()
        }
        read: Counter[int] = Counter()
        covered = 0
        for remote_rank in range(remote_dcp_size):
            remote_position = dict(
                zip(
                    remote_ids,
                    transfer_block_positions(
                        len(remote_ids),
                        remote_per_block,
                        dcp_size=remote_dcp_size,
                        dcp_rank=remote_rank,
                    ).tolist(),
                )
            )
            local, remote, _ = worker._pair_blocks(
                _ENGINE,
                remote_rank,
                0,
                local_ids,
                0,
                remote_ids,
                num_computed_blocks=num_computed_blocks,
                num_tokens=num_tokens,
            )
            assert [position[u] for u in local] == [remote_position[u] for u in remote]
            assert all(
                position[u] // remote_per_block % remote_dcp_size == remote_rank
                for u in local
            )
            read.update(position[u] for u in local)
            covered += len(local)
        lacked = sorted(p for p in position.values() if p < cdiv(num_tokens, unit))
        assert sorted(read.elements()) == lacked
        assert sorted(position.values())[:covered] == lacked


# ======================================================================
# Byte-exact pulls between real workers
# ======================================================================

# Tokens of a kernel block, unless a side says otherwise.
_KERNEL = 16
_MLA, _STATE, _DRAFT = (
    "model.layers.0.self_attn.attn",
    "model.layers.1.linear_attn",
    "model.layers.2.self_attn.attn",
)
_MLA_KIND, _STATE_KIND, _DRAFT_KIND = range(3)
# Past the bytes a prefill holds of the prompt.
_NO_LIMIT = 1 << 40
# Bytes of a token's values in an indexer page; the rest of its 8 are scales.
_INDEXER_VALUES = 6
# `(address, length)` of the memory every fake agent registered.
_REGISTERED: list[tuple[int, int]] = []


def _registered(address: int, length: int) -> bool:
    return any(
        start <= address and address + length <= start + size
        for start, size in _REGISTERED
    )


class _FakeNixl:
    """Records desc lists, reads and notifications; an agent is named by its
    metadata."""

    def __init__(self, *args, **kwargs):
        self.agent_name = "agent"
        self.dlists: dict[int, np.ndarray] = {}
        self.list_agents: dict[int, str] = {}
        self.xfers: list[tuple] = []
        self.notifs: list[tuple[str, bytes]] = []
        self._next_handle = 1

    def _handle(self) -> int:
        self._next_handle += 1
        return self._next_handle

    def get_agent_metadata(self):
        return self.agent_name.encode()

    def add_remote_agent(self, metadata):
        return bytes(metadata).decode()

    def get_reg_descs(self, caches_data, mem_type):
        return caches_data

    def get_xfer_descs(self, blocks_data, mem_type):
        return blocks_data

    def register_memory(self, descs, backends=None):
        _REGISTERED.extend((start, length) for start, length, *_ in descs)

    def prep_xfer_dlist(self, agent, descs, mem_type=None):
        handle = self._handle()
        self.dlists[handle] = expand_strided_descs(np.asarray(descs, dtype=np.uint64))
        self.list_agents[handle] = agent
        return handle

    def make_prepped_xfer(
        self, op, local_handle, local_ids, remote_handle, remote_ids, notif_msg=None
    ):
        self.xfers.append((local_handle, local_ids, remote_handle, remote_ids))
        self.notifs.append((self.list_agents[remote_handle], notif_msg))
        return self._handle()

    def send_notif(self, agent, notif_msg=None):
        self.notifs.append((agent, notif_msg))

    def transfer(self, handle):
        pass

    def check_xfer_state(self, handle):
        return "DONE"

    def get_xfer_telemetry(self, handle):
        return SimpleNamespace(
            xferDuration=1.0, postDuration=1.0, totalBytes=1, descCount=1
        )

    def get_new_notifs(self):
        return {}

    def release_xfer_handle(self, handle):
        pass

    def release_dlist_handle(self, handle):
        pass

    def deregister_memory(self, descs):
        pass

    def remove_remote_agent(self, agent):
        pass

    def run_reads(self) -> None:
        """Run every recorded read as a memory copy within registered memory."""
        for local_handle, local_ids, remote_handle, remote_ids in self.xfers:
            for local_id, remote_id in zip(local_ids, remote_ids):
                dst, dst_len, _ = map(int, self.dlists[local_handle][local_id])
                src, src_len, _ = map(int, self.dlists[remote_handle][remote_id])
                assert dst_len == src_len
                assert _registered(dst, dst_len) and _registered(src, src_len)
                ctypes.memmove(dst, src, dst_len)
        self.xfers.clear()


def _code(kind: int, index: np.ndarray, channels: int) -> torch.Tensor:
    """`[*index.shape, channels]` bytes in 1..169, never 0 or 0xAA."""
    index = np.asarray(index, dtype=np.uint64)[..., None]
    channel = np.arange(channels, dtype=np.uint64)
    mixed = (index * np.uint64(1_000_003) + channel * np.uint64(7_919)) * np.uint64(
        2_654_435_761
    ) + np.uint64(kind * 15_485_863)
    return torch.from_numpy(
        ((mixed >> np.uint64(15)) % np.uint64(169) + np.uint64(1)).astype(np.uint8)
    )


def _token_bytes(kind, index, tokens, channels, num_tokens, limit) -> torch.Tensor:
    """The bytes of each index at its token: its code in the prompt, other
    nonzero bytes past it (what a block holds past the prompt), and zero
    from `limit`."""
    tokens = torch.from_numpy(np.asarray(tokens, dtype=np.int64))[..., None]
    codes = torch.where(
        tokens < num_tokens,
        _code(kind, index, channels),
        _code(kind + 4, index, channels),
    )
    return codes * (tokens < limit)


@dataclass
class _Side:
    """The ranks of one engine and the blocks of one request they hold."""

    tp: int
    dcp: int
    block_size: int
    engine_id: str
    num_tokens: int
    # Logical block ids, the same on every rank.
    mla_ids: list[int]
    state_ids: list[int]
    # Draft block ids: slot ids when the draft is packed as slots.
    draft_ids: list[int]
    # Draft blocks packed `slots` to a pool block, of `_KERNEL` tokens each
    # (`KVCacheGroup.blocks_per_pool_block`, --enable-kv-slot-packing); 0:
    # the draft has blocks of `block_size` tokens, like the target.
    slots: int = 0
    # Tokens a DCP rank holds in a row.
    interleave: int = 1
    # Tokens of the kernel blocks (the draft's, unless packed as slots).
    kernel: int = _KERNEL
    # Tokens of an indexer page laid out as its values, then their scales;
    # 0: token-major MLA pages.
    indexer_page: int = 0
    workers: dict[int, NixlConnectorWorker] = field(default_factory=dict)
    caches: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)
    # The memory of each rank's slot-packed draft cache, slot padding included.
    draft_memory: dict[int, torch.Tensor] = field(default_factory=dict)

    @property
    def per_block(self) -> int:
        """Kernel blocks of a block."""
        return self.block_size // self.kernel

    @property
    def layout(self) -> tuple[int, ...]:
        return self.dcp, self.interleave, self.block_size, self.kernel

    @property
    def draft_block_size(self) -> int:
        return _KERNEL if self.slots else self.block_size

    def kernel_ids(self, ids: list[int]) -> torch.Tensor:
        return torch.from_numpy(expand_block_ids(ids, self.per_block))

    def draft_rows(self, ids: list[int]) -> torch.Tensor:
        """The kernel-page rows of draft blocks: a slot is one."""
        if self.slots:
            return torch.tensor(ids, dtype=torch.long)
        return self.kernel_ids(ids)

    def mla_pages(self, rank: int, num: int, limit: int) -> torch.Tensor:
        """The kernel pages of a rank's first `num` MLA blocks: `interleave`
        tokens to a DCP rank in turn."""
        held = np.arange(num * self.block_size)
        chunk = self.interleave
        tokens = held // chunk * chunk * self.dcp + rank % self.dcp * chunk
        tokens = (tokens + held % chunk).reshape(-1, self.kernel)
        codes = _token_bytes(_MLA_KIND, tokens, tokens, 8, self.num_tokens, limit)
        if page := self.indexer_page:
            # Per page: `_INDEXER_VALUES` bytes of each token, then the rest,
            # its scales.
            codes = codes.reshape(-1, page, 8)
            codes = torch.cat(
                [
                    codes[..., :_INDEXER_VALUES].flatten(1),
                    codes[..., _INDEXER_VALUES:].flatten(1),
                ],
                dim=1,
            )
        return codes.reshape(len(tokens), self.kernel * 8)

    def state_page(self, rank: int) -> torch.Tensor:
        heads = sorted(_heads(self.tp, rank, _STATE_HEADS))
        return _code(_STATE_KIND, np.array(heads), 3).view(1, -1)

    def draft_pages(self, rank: int, num: int, limit: int) -> torch.Tensor:
        """The kernel pages of the first `num` draft blocks, `[heads, tokens,
        K|V]` each, which every DCP rank holds."""
        heads = np.array(sorted(_heads(self.tp, rank, _DRAFT_HEADS)))
        row = _KERNEL if self.slots else self.kernel
        tokens = np.arange(num * self.draft_block_size).reshape(-1, 1, row)
        index = tokens * _DRAFT_HEADS + heads[:, None]
        tokens = np.broadcast_to(tokens, index.shape).copy()
        codes = _token_bytes(_DRAFT_KIND, index, tokens, 4, self.num_tokens, limit)
        return codes.reshape(len(index), len(heads) * row * 4)


def _specs(
    tp: int, dcp: int, block_size: int, draft_block_size: int
) -> dict[str, object]:
    state_heads = _STATE_HEADS // tp
    state = ComponentSpec(
        block_size=block_size, num_heads=state_heads, state_content_bytes=3
    )
    return {
        _MLA: MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.uint8,
            max_tp_shards=1,
        ),
        _STATE: MambaSpec(
            block_size=block_size,
            shapes=((state_heads * 3,),),
            dtypes=(torch.uint8,),
            component_specs=(("0", state),),
        ),
        # The draft runs at DCP 1: a DCP target holds it whole.
        _DRAFT: AttentionSpec(
            block_size=draft_block_size,
            num_kv_heads=max(1, _DRAFT_HEADS // tp),
            head_size=2,
            head_size_v=2,
            dtype=torch.uint8,
            max_tp_shards=_DRAFT_HEADS,
            dcp_sharded=dcp == 1,
        ),
    }


def _worker(side: _Side, rank: int, num_blocks: int) -> NixlConnectorWorker:
    """A real worker of the side's rank over fresh caches, kernel blocks of
    the side's, every byte 0xAA."""
    vllm_config = create_vllm_config(
        block_size=side.block_size, max_model_len=4096, kv_role="kv_both"
    )
    vllm_config.cache_config.kv_cache_layout = "LBHNC"
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_buffer_device = "cuda"
    parallel_config = vllm_config.parallel_config
    object.__setattr__(parallel_config, "decode_context_parallel_size", side.dcp)
    object.__setattr__(parallel_config, "cp_kv_cache_interleave_size", side.interleave)
    specs = _specs(side.tp, side.dcp, side.block_size, side.draft_block_size)
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                [name],
                spec,
                blocks_per_pool_block=(side.slots or 1) if name == _DRAFT else 1,
            )
            for name, spec in specs.items()
        ],
    )
    kv_cache_config.kv_cache_layout = "LBHNC"
    caches = {}
    for name, spec in specs.items():
        if isinstance(spec, MambaSpec):
            shape = (num_blocks, 1, 1, spec.page_size_bytes)
        elif name == _DRAFT and side.slots:
            # A block per slot, `slots` to a pool block, each a slot stride
            # apart: past its page lies padding no transfer may touch.
            heads = spec.num_kv_heads
            page = spec.page_size_bytes
            memory = torch.full(
                (num_blocks * side.slots, page + 8), 0xAA, dtype=torch.uint8
            )
            side.draft_memory[rank] = memory
            caches[name] = memory[:, :page].unflatten(
                1, (heads, _KERNEL, page // (heads * _KERNEL))
            )
            continue
        else:
            heads = spec.num_kv_heads
            width = spec.page_size_bytes // (heads * side.block_size)
            shape = (num_blocks * side.per_block, heads, side.kernel, width)
        caches[name] = torch.full(shape, 0xAA, dtype=torch.uint8)
    backend = MagicMock()
    backend.get_name.return_value = "FLASHMLA"
    backend.full_cls_name.return_value = "fake.FLASHMLA"
    platform = MagicMock()
    platform.device_type = "cuda"
    platform.get_nixl_memory_type.return_value = "VRAM"
    with (
        patch.object(bw, "NixlWrapper", _FakeNixl),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=rank),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=side.tp),
        patch.object(bw, "get_current_attn_backends", return_value=[backend]),
        patch.object(bw, "select_common_block_size", lambda *_: side.kernel),
        patch.object(bw, "current_platform", platform),
        set_current_vllm_config(vllm_config),
    ):
        worker = NixlConnectorWorker(vllm_config, side.engine_id, kv_cache_config)
        worker.use_mla = True
        worker.nixl_wrapper.agent_name = f"{side.engine_id}:{rank}"
        worker.register_kv_caches(caches)
    side.caches[rank] = caches
    return worker


def _side(
    role: str,
    num_tokens: int,
    tp: int,
    dcp: int,
    block_size: int,
    interleave: int = 0,
    kernel: int = _KERNEL,
    slots: int = 0,
    indexer_page: int = 0,
) -> _Side:
    """The workers of an engine, with the request's blocks listed in an order
    of its own: its MLA blocks, its state block (and one spare), its draft
    blocks (the slots of pool blocks of its own, when packed). The interleave
    defaults to the one NIXL resolves under DCP, the logical block."""
    interleave = interleave or (block_size if dcp > 1 else 1)
    num_mla = cdiv(num_tokens, block_size * dcp)
    num_draft = cdiv(num_tokens, _KERNEL if slots else block_size)
    num_draft_blocks = cdiv(num_draft, slots) if slots else num_draft
    num_blocks = num_mla + num_draft_blocks + 2
    engine_id = (
        f"{role}-tp{tp}-dcp{dcp}-b{block_size}-i{interleave}-k{kernel}-n{num_tokens}"
        f"-x{indexer_page}"
    )
    if slots:
        engine_id += f"-s{slots}"
    rng = np.random.default_rng(zlib.crc32(engine_id.encode()))
    ids = rng.permutation(num_blocks).tolist()
    draft_ids = ids[num_mla + 2 :]
    if slots:
        draft_ids = expand_block_ids(draft_ids, slots).tolist()[:num_draft]
    side = _Side(
        tp,
        dcp,
        block_size,
        engine_id,
        num_tokens,
        mla_ids=ids[:num_mla],
        state_ids=ids[num_mla : num_mla + 2],
        draft_ids=draft_ids,
        slots=slots,
        interleave=interleave,
        kernel=kernel,
        indexer_page=indexer_page,
    )
    for rank in range(tp):
        side.workers[rank] = _worker(side, rank, num_blocks)
    return side


@functools.cache
def _prefill(
    num_tokens: int, *layout: int, slots: int = 0, indexer_page: int = 0
) -> _Side:
    """A prefill of a `_side` layout holding the request, other nonzero bytes
    past the prompt. Pulls only read it, so tests share it."""
    side = _side("P", num_tokens, *layout, slots=slots, indexer_page=indexer_page)
    for rank, caches in side.caches.items():
        pages = side.mla_pages(rank, len(side.mla_ids), _NO_LIMIT)
        caches[_MLA].view(-1, pages.shape[1])[side.kernel_ids(side.mla_ids)] = pages
        page = side.state_page(rank)
        caches[_STATE].view(-1, page.shape[1])[side.state_ids[:1]] = page
        pages = side.draft_pages(rank, len(side.draft_ids), _NO_LIMIT)
        _draft_rows(side, rank)[side.draft_rows(side.draft_ids)] = pages
    return side


def _draft_rows(side: _Side, rank: int) -> torch.Tensor:
    """A rank's draft cache as rows of a kernel page (a slot when packed)."""
    cache = side.caches[rank][_DRAFT]
    if side.slots:
        return cache.flatten(1)
    return cache.view(-1, cache[0].numel())


def _metadata(side: _Side, rank: int) -> NixlAgentMetadata:
    """A rank's handshake metadata, as a peer decodes it."""
    payload = side.workers[rank].xfer_handshake_metadata
    assert payload is not None
    return msgspec.msgpack.decode(payload.agent_metadata_bytes, type=NixlAgentMetadata)


def _pull(prefill: _Side, decode: _Side, hit: int) -> dict[str, list[bytes]]:
    """Every decode rank handshakes as `_nixl_handshake` does and pulls the
    request, its prefix cache holding the first `hit` MLA blocks of each DCP
    rank, and lists a second state block for the token it recomputes when it
    has a hit. Returns the notifications each prefill rank gets."""
    # What the prefill's pull scheduler advertises.
    parallel_config = prefill.workers[0].vllm_config.parallel_config
    interleave = parallel_config.cp_kv_cache_interleave_size
    limit, draft_limit = _limits(prefill, decode)
    # The draft blocks the prefix cache hit covers.
    draft_hit = hit * decode.dcp * decode.block_size // decode.draft_block_size
    notifs: dict[str, list[bytes]] = defaultdict(list)
    for rank, worker in decode.workers.items():
        caches = decode.caches[rank]
        # The blocks in the prefix cache.
        pages = decode.mla_pages(rank, hit, limit)
        ids = decode.kernel_ids(decode.mla_ids[:hit])
        caches[_MLA].view(-1, pages.shape[1])[ids] = pages
        pages = decode.draft_pages(rank, draft_hit, draft_limit)
        ids = decode.draft_rows(decode.draft_ids[:draft_hit])
        _draft_rows(decode, rank)[ids] = pages

        assert worker.transfer_topo is not None
        targets = worker.transfer_topo.handshake_target_ranks(
            prefill.tp, prefill.dcp, interleave
        )
        worker._remote_agents[prefill.engine_id] = {
            (0, target): worker.add_remote_agent(
                _metadata(prefill, target),
                target,
                prefill.tp,
                prefill.dcp,
                remote_cp_interleave_size=interleave,
            )
            for target in targets
        }
        info = worker.transfer_topo.get_engine_info(prefill.engine_id)
        assert info.dcp_unit_splits == _unit_splits(prefill, decode)
        sources = worker.source_ranks[prefill.engine_id]
        assert set().union(*sources) <= set(targets)
        # Every DCP rank holds the draft whole: read our heads by TP alone.
        heads = _heads(decode.tp, rank, _DRAFT_HEADS)
        source_heads = [_heads(prefill.tp, t, _DRAFT_HEADS) for t in sources[2]]
        assert all(heads & held for held in source_heads)
        assert heads <= set().union(*source_heads)

        request = f"{prefill.engine_id}->{decode.engine_id}:{hit}"
        metadata = NixlConnectorMetadata()
        metadata.add_new_req_to_recv(
            request_id=request,
            local_block_ids=(
                decode.mla_ids[hit:],
                decode.state_ids[: 1 + bool(hit)],
                decode.draft_ids[draft_hit:],
            ),
            kv_transfer_params={
                "remote_block_ids": [
                    prefill.mla_ids,
                    prefill.state_ids[:1],
                    prefill.draft_ids,
                ],
                "remote_engine_id": prefill.engine_id,
                "remote_request_id": request,
                "remote_host": "remote-host",
                "remote_port": 1234,
                "tp_size": prefill.tp,
                "dcp_size": prefill.dcp,
                "cp_interleave_size": interleave,
                "remote_num_tokens": decode.num_tokens,
            },
            local_num_computed_blocks=(hit, 0, draft_hit),
            awaiting_kvs=True,
        )
        req = metadata.reqs_to_recv[request]
        req.local_physical_block_ids = worker._logical_to_kernel_block_ids(
            req.local_block_ids, worker._physical_blocks_per_group
        )
        worker._recving_metadata[request] = req
        worker._read_blocks_for_req(request, req)
        nixl = worker.nixl_wrapper
        nixl.run_reads()
        results = worker.get_transfer_results()
        assert results.finished_recving == {request}
        assert not results.failed_recving
        for agent, msg in nixl.notifs:
            notifs[agent].append(msg)
        nixl.notifs.clear()
    return notifs


def _unit_splits(prefill: _Side, decode: _Side) -> tuple[int, ...]:
    """What the decode cuts a prefill transfer block of each cache group
    into: under DCP, when the two lay out a request differently, an MLA block
    into runs in one DCP chunk on both sides, and none when the chunks are
    multiples of it."""
    if max(prefill.dcp, decode.dcp) == 1 or prefill.layout == decode.layout:
        return ()
    block = math.gcd(prefill.kernel, decode.kernel)
    chunks = [side.interleave for side in (prefill, decode) if side.dcp > 1]
    return block // math.gcd(block, *chunks), 1, 1


def _limits(prefill: _Side, decode: _Side) -> tuple[int, int]:
    """The tokens up to which the decode's MLA and draft pages hold the
    prefill's, zeros past them: the end of the transfer block of the last
    token (the common unit of both sides' kernel blocks, cut into runs in
    one DCP chunk on both sides, or a draft slot); all of what the prefill
    holds when both lay out the request alike."""
    if prefill.layout == decode.layout:
        return _NO_LIMIT, _NO_LIMIT
    block = math.gcd(prefill.kernel, decode.kernel)
    chunks = [side.interleave for side in (prefill, decode) if side.dcp > 1]
    return (
        round_up(decode.num_tokens, math.gcd(block, *chunks)),
        round_up(decode.num_tokens, _KERNEL if decode.slots else block),
    )


def _check_decode(prefill: _Side, decode: _Side) -> None:
    """Every page of the request holds what the prefill holds of it up to the
    transfer block of the last token, and zeros past it (`_limits`). The
    spare state block and every other byte (slot padding included) are
    untouched."""
    mla_limit, draft_limit = _limits(prefill, decode)
    for rank, caches in decode.caches.items():
        num_mla, num_draft = len(decode.mla_ids), len(decode.draft_ids)
        expected = [
            (_MLA, decode.mla_ids, decode.mla_pages(rank, num_mla, mla_limit)),
            (_STATE, decode.state_ids[:1], decode.state_page(rank)),
            (
                _DRAFT,
                decode.draft_ids,
                decode.draft_pages(rank, num_draft, draft_limit),
            ),
        ]
        for name, ids, pages in expected:
            if name == _DRAFT:
                rows = _draft_rows(decode, rank)
                kernel_ids = decode.draft_rows(ids)
            else:
                per_block = 1 if name == _STATE else decode.per_block
                rows = caches[name].view(-1, pages.shape[1])
                kernel_ids = torch.from_numpy(expand_block_ids(ids, per_block))
            got = rows[kernel_ids]
            assert torch.equal(got, pages), (
                f"{name} on decode rank {rank}: "
                f"{int((got != pages).sum())} of {pages.numel()} bytes differ"
            )
            rows[kernel_ids] = 0xAA
        for name, cache in caches.items():
            assert bool((cache == 0xAA).all()), (
                f"{name} on decode rank {rank} changed outside the request"
            )
        if rank in decode.draft_memory:
            assert bool((decode.draft_memory[rank] == 0xAA).all()), (
                f"the slot padding of decode rank {rank} changed"
            )


def _check_notifs(prefill: _Side, notifs: dict[str, list[bytes]]):
    """Each prefill rank hears from as many decode ranks as it counts on."""
    for rank in range(prefill.tp):
        messages = notifs[f"{prefill.engine_id}:{rank}"]
        counts = {int(msg.decode().rsplit(":", 1)[1]) for msg in messages}
        assert counts == {len(messages)}, (rank, counts, len(messages))


def _block_size(tp: int) -> int:
    """Hybrid blocks hold a recurrent state page, which shrinks as TP grows."""
    return _KERNEL * 16 // tp


# (TP, DCP, logical block size, interleave[, kernel block size]) of the
# prefill, then of the decode; interleave 0: the logical block.
_SHAPES = [
    *(
        ((p_tp, p_dcp, _block_size(p_tp), 0), (d_tp, d_dcp, _block_size(d_tp), 0))
        for (p_tp, p_dcp), (d_tp, d_dcp) in [
            ((8, 8), (16, 16)),
            ((16, 16), (8, 8)),
            ((1, 1), (4, 4)),
            ((4, 4), (1, 1)),
        ]
    ),
    # Blocks that do not nest: 48 tokens against 32.
    ((2, 2, 48, 0), (4, 4, 32, 0)),
    # No DCP, only the block sizes differ.
    ((2, 1, _block_size(2), 0), (4, 1, _block_size(4), 0)),
    # Interleaves smaller than the block, of a kernel block (16 tokens) or of
    # half of one.
    ((8, 8, 128, 16), (16, 16, 128, 16)),
    ((1, 1, 256, 0), (4, 4, 64, 8)),
    ((4, 4, 64, 8), (1, 1, 256, 0)),
    # Different interleaves, and a token to a rank in turn.
    ((2, 2, 64, 8), (4, 4, 64, 16)),
    ((2, 2, 16, 1), (4, 4, 16, 8)),
    ((2, 2, 16, 1), (4, 4, 16, 1)),
    # Interleaves below the block, with a decode prefix hit of a block.
    ((4, 4, 32, 8), (8, 8, 32, 8)),
    # Kernel blocks that differ as well, cut into half-block units.
    ((4, 4, 32, 8, 16), (8, 8, 32, 8, 32)),
    # The same layout on both sides, paired block to block.
    ((4, 4, 64, 8), (4, 4, 64, 8)),
    # Kimi K3.1 in small: kernel blocks as large as the logical blocks, the
    # prefill's 4x the decode's, and decode chunks of 1/64 of its block.
    ((1, 1, 4096, 0, 4096), (4, 4, 1024, 16, 1024)),
]


@pytest.mark.parametrize("hit", [0, 1])
@pytest.mark.parametrize("num_tokens", [10, 1003])
@pytest.mark.parametrize("shape", _SHAPES, ids=str)
def test_hetero_dcp_pull_is_byte_exact(shape, num_tokens, hit):
    """Decode ranks pull a request from prefill ranks of another DCP size,
    block size or interleave, and run the reads as memory copies: every byte
    lands where the decode rank holds it, and each prefill rank hears from
    exactly the decode ranks it counts on."""
    prefill_layout, decode_layout = shape
    _, d_dcp, d_block, *_ = decode_layout
    if hit * d_block * d_dcp >= num_tokens:
        pytest.skip("the prefix cache hit would cover the prompt")
    prefill = _prefill(num_tokens, *prefill_layout)
    decode = _side("D", num_tokens, *decode_layout)
    notifs = _pull(prefill, decode, hit)
    _check_decode(prefill, decode)
    _check_notifs(prefill, notifs)


# Kimi K3.1 shapes, (TP, DCP, logical block size) of the prefill, then of the
# decode: T1 (P TP8 DCP8 -> D TP16 DCP16) and T2 (P TP1 -> D TP4 DCP4).
_SLOT_SHAPES = {
    "T1": ((8, 8, _block_size(8)), (16, 16, _block_size(16))),
    "T2": ((1, 1, _block_size(1)), (4, 4, _block_size(4))),
}


@pytest.mark.parametrize("hit", [0, 1])
@pytest.mark.parametrize("num_tokens", [10, 1003])
# Kernel blocks of `_KERNEL` tokens, or as large as the logical blocks, which
# then differ: the remote's split into units of both (`_split_remote_blocks`).
@pytest.mark.parametrize("logical_kernel", [False, True], ids=["k16", "klogical"])
@pytest.mark.parametrize("shape", list(_SLOT_SHAPES), ids=str)
def test_slot_packed_draft_pull_is_byte_exact(shape, logical_kernel, num_tokens, hit):
    """A draft packed as slots of the pool blocks (--enable-kv-slot-packing),
    a different number to a pool block on each side, is read slot by slot:
    its block ids are slot ids, its blocks hold `_KERNEL` tokens on both
    sides whatever the target's block sizes, and nothing past a slot's page
    is touched."""
    (p_tp, p_dcp, p_block), (d_tp, d_dcp, d_block) = _SLOT_SHAPES[shape]
    if hit * d_block * d_dcp >= num_tokens:
        pytest.skip("the prefix cache hit would cover the prompt")
    p_kernel, d_kernel = (p_block, d_block) if logical_kernel else (_KERNEL, _KERNEL)
    prefill = _prefill(num_tokens, p_tp, p_dcp, p_block, 0, p_kernel, slots=3)
    decode = _side("D", num_tokens, d_tp, d_dcp, d_block, 0, d_kernel, slots=5)
    notifs = _pull(prefill, decode, hit)
    _check_decode(prefill, decode)
    _check_notifs(prefill, notifs)


@pytest.mark.parametrize("packed_side", ["prefill", "decode"])
def test_slot_packing_must_match(packed_side):
    """A draft packed as slots on one side only is refused at handshake."""
    prefill = _prefill(100, 2, 2, 32, slots=3 if packed_side == "prefill" else 0)
    decode = _side("D-slots", 100, 4, 4, 32, slots=3 if packed_side == "decode" else 0)
    with pytest.raises(ValueError, match="packed as slots of the pool blocks"):
        decode.workers[0].add_remote_agent(
            _metadata(prefill, 0), 0, 2, 2, remote_cp_interleave_size=32
        )


def test_interleave_that_splits_blocks_is_refused():
    """A remote whose DCP chunks straddle its blocks cannot be paired."""
    prefill = _prefill(100, 2, 2, 32)
    decode = _side("D-straddled", 100, 4, 4, 32)
    with pytest.raises(NotImplementedError, match="remote cp_kv_cache_interleave"):
        decode.workers[0].add_remote_agent(
            _metadata(prefill, 0), 0, 2, 2, remote_cp_interleave_size=24
        )


@pytest.mark.parametrize(
    "layout,token_major,match",
    [
        # Blocks whose tokens are not one after another.
        ((32, 8), lambda *_: False, "one after another"),
        # A token to a rank in turn cuts 256-token kernel blocks into 256.
        ((256, 1, 256), bw.token_major, "more than 128"),
    ],
)
def test_dcp_units_that_cannot_move_are_refused(layout, token_major, match):
    """Pairing by DCP chunks smaller than the transfer block cuts it into
    units, each one run of bytes, a bounded number to a block."""
    prefill = _prefill(100, 2, 2, *layout)
    decode = _side("D-units", 100, 4, 4, *layout)
    with (
        patch.object(bw, "token_major", token_major),
        pytest.raises(NotImplementedError, match=match),
    ):
        decode.workers[0].add_remote_agent(
            _metadata(prefill, 0), 0, 2, 2, remote_cp_interleave_size=layout[1]
        )


def test_handshake_takes_the_prefill_interleave():
    """The decode picks its handshake targets with the interleave the
    prefill advertises."""
    metadata = NixlConnectorMetadata()
    metadata.add_new_req_to_recv(
        request_id="request",
        local_block_ids=([1],),
        kv_transfer_params={
            "remote_block_ids": ([2],),
            "remote_engine_id": "prefill",
            "remote_request_id": "prefill-request",
            "remote_host": "localhost",
            "remote_port": 1234,
            "tp_size": 2,
            "dcp_size": 2,
            "cp_interleave_size": 64,
        },
    )
    worker = object.__new__(NixlConnectorWorker)
    worker._ready_requests = queue.Queue()
    with patch.object(worker, "_ensure_handshake", return_value=None) as handshake:
        worker._background_nixl_handshake(
            "request", "prefill", metadata.reqs_to_recv["request"]
        )
    assert handshake.call_args.kwargs["cp_interleave_size"] == 64


# ======================================================================
# Indexer caches: units of whole kernel pages
# ======================================================================


def _indexer_backend(sizes: list) -> tuple[MagicMock, object]:
    """A backend whose kernel pages are `sizes`, and a patch making every
    layer looked up an attention layer of it."""
    backend = MagicMock()
    backend.get_supported_kernel_block_sizes.return_value = sizes
    layer = MagicMock()
    layer.get_attn_backend.return_value = backend

    def layers(vllm_config, layer_type, layer_names=None):
        return {name: layer for name in layer_names or ()}

    return backend, patch.object(bw, "get_layers_from_vllm_config", layers)


def _as_indexer(side: _Side) -> None:
    """The side's MLA layer becomes an indexer cache of the same bytes."""
    for worker in side.workers.values():
        spec = worker._layer_specs[_MLA]
        worker._layer_specs[_MLA] = dataclasses.replace(
            spec, cache_role=SparseCacheRole.INDEXER
        )


# 128-token kernel blocks, one to a logical block: DCP chunks of `interleave`
# tokens cut them into `interleave`-token units.
_INDEXER_BLOCK = 128


def _indexer_pull_setup(interleave: int, indexer_page: int = 0):
    layout = (_INDEXER_BLOCK, interleave, _INDEXER_BLOCK)
    prefill = _prefill(300, 2, 2, *layout, indexer_page=indexer_page)
    decode = _side("D-indexer", 300, 4, 4, *layout, indexer_page=indexer_page)
    _as_indexer(decode)
    return prefill, decode


@pytest.mark.parametrize(
    "interleave,sizes",
    [
        # A unit of one 64-token page.
        (64, [64]),
        # A unit of two 32-token pages.
        (64, [32]),
    ],
)
def test_indexer_units_of_whole_pages_are_allowed(interleave, sizes):
    """An indexer page holds its values, then their scales: a unit of whole
    pages is still one run of bytes, so its blocks are cut into units."""
    prefill, decode = _indexer_pull_setup(interleave)
    backend, layers = _indexer_backend(sizes)
    worker = decode.workers[0]
    with layers:
        worker.add_remote_agent(
            _metadata(prefill, 0), 0, 2, 2, remote_cp_interleave_size=interleave
        )
    assert backend.get_supported_kernel_block_sizes.called
    splits = worker.transfer_topo.get_engine_info(prefill.engine_id).dcp_unit_splits
    assert splits == (_INDEXER_BLOCK // interleave, 1, 1)


@pytest.mark.parametrize(
    "interleave,sizes",
    [
        # A 32-token unit is half a 64-token page: its values without scales.
        (32, [64]),
        # A 64-token unit is half a 128-token page.
        (64, [128]),
        # No page of a known size.
        (64, [MultipleOf(16)]),
    ],
)
def test_indexer_units_of_part_pages_are_refused(interleave, sizes):
    """Units that are not whole indexer pages, or of pages of unknown size,
    would split a page's values from their scales."""
    prefill, decode = _indexer_pull_setup(interleave)
    _, layers = _indexer_backend(sizes)
    with layers, pytest.raises(NotImplementedError, match="whole pages"):
        decode.workers[0].add_remote_agent(
            _metadata(prefill, 0), 0, 2, 2, remote_cp_interleave_size=interleave
        )


def test_indexer_units_of_whole_pages_are_byte_exact():
    """Both sides hold the indexer in 64-token pages, each of its 64 tokens'
    values, then their scales; pulled in 64-token units, a page at a time,
    every page lands whole where the decode rank holds it."""
    page = 64
    prefill, decode = _indexer_pull_setup(page, indexer_page=page)
    _, layers = _indexer_backend([page])
    with layers:
        notifs = _pull(prefill, decode, 0)
    _check_decode(prefill, decode)
    _check_notifs(prefill, notifs)
