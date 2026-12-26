# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hybrid MLA + Mamba (GDN/KDA) NIXL pulls between peers with different DCP sizes,
e.g. a TP8/DCP8 prefiller feeding a TP16/DCP16 decoder.

MLA KV is DCP-sharded in interleave-sized chunks and matched by global position;
the Mamba state is TP-sharded by heads and never DCP-sharded, so a decoder rank can
read its MLA blocks and its Mamba state from different prefiller ranks. The
handshake accepts block-sized interleaves on each DCP-sharded side.
A head-sharded draft at DCP 1 is read from its heads' owners and paired from the
end. No GPU or NIXL required.
"""

from __future__ import annotations

from types import SimpleNamespace

import msgspec
import numpy as np
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    compute_tp_mapping,
    head_sharded_source_ranks,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
    NixlConnectorWorker,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec, MLAAttentionSpec

# Kimi K3's hybrid layout: one MLA group, then KDA (Mamba) groups.
HYBRID_GROUPS = (MLAAttentionSpec, MambaSpec, MambaSpec, MambaSpec)
# With the release DSpark draft: its sliding-window GQA group (16 KV heads).
DRAFT_GROUPS = (*HYBRID_GROUPS, AttentionSpec)
DRAFT_GROUP, DRAFT_KV_HEADS = len(HYBRID_GROUPS), 16


def _topology(
    tp_rank: int, tp_size: int, dcp_size: int, is_mamba: bool = True
) -> TransferTopology:
    topo = object.__new__(TransferTopology)
    topo.tp_rank = tp_rank
    topo.tp_size = tp_size
    topo.is_mla = True
    topo.is_mamba = is_mamba
    topo.total_num_kv_heads = 1
    topo.dcp_size = dcp_size
    return topo


def _mapping(tp_rank, tp_size, dcp_size, remote_tp_size, remote_dcp_size):
    return compute_tp_mapping(
        transfer_topology=_topology(tp_rank, tp_size, dcp_size),
        remote_tp_size=remote_tp_size,
        group_spec_types=HYBRID_GROUPS,
        remote_dcp_size=remote_dcp_size,
    )


@pytest.mark.parametrize("tp_rank", range(16))
def test_hetero_dcp_attention_and_ssm_sources(tp_rank):
    """D TP16/DCP16 <- P TP8/DCP8: MLA from the rank owning the same DCP chunks
    (r % 8), Mamba state from the rank owning the same heads (r // 2)."""
    m = _mapping(tp_rank, 16, 16, 8, 8)
    attn, ssm = (tp_rank % 8,), (tp_rank // 2,)
    assert m.source_ranks_per_group == (attn, ssm, ssm, ssm)
    assert m.all_source_ranks == tuple(sorted(set(attn) | set(ssm)))
    topo = _topology(tp_rank, 16, 16)
    assert topo.handshake_target_ranks(8, 8) == list(m.all_source_ranks)


def test_hetero_dcp_consumer_counts():
    """Each prefiller rank waits for exactly the decoder ranks reading from it
    (attention or Mamba): ranks 0 and 7 have 3 readers, the others 4."""
    mappings = [_mapping(r, 16, 16, 8, 8) for r in range(16)]
    for remote_rank in range(8):
        readers = [m for m in mappings if remote_rank in m.all_source_ranks]
        assert len(readers) == (3 if remote_rank in (0, 7) else 4)
        for m in readers:
            assert m.consumers_for(remote_rank) == len(readers)


@pytest.mark.parametrize("tp_size,dcp_size", [(8, 8), (16, 16)])
def test_homogeneous_hybrid_dcp_unchanged(tp_size, dcp_size):
    """Equal DCP sizes: Mamba and MLA sources coincide, a single consumer count."""
    for r in range(tp_size):
        m = _mapping(r, tp_size, dcp_size, tp_size, dcp_size)
        assert m.source_ranks_per_group == ((r,),) * 4
        assert m.consumers_by_rank is None
        assert m.consumers_for(r) == 1


def test_hetero_tp_hybrid_without_dcp_unchanged():
    """No DCP (D TP4 <- P TP2): Mamba follows the head owner, as before."""
    for r in range(4):
        m = _mapping(r, 4, 1, 2, 1)
        assert m.source_ranks_per_group == ((r // 2,),) * 4
        assert m.consumers_by_rank is None


def _draft_mappings(
    tp_rank, tp_size, remote_tp_size, groups=DRAFT_GROUPS, is_mamba=True
):
    """A decoder rank's target mapping (counting the draft's readers) and its
    draft mapping, as add_remote_agent builds them; DCP = TP on both sides."""
    topo = _topology(tp_rank, tp_size, tp_size, is_mamba=is_mamba)
    target = compute_tp_mapping(
        topo, remote_tp_size, groups, remote_tp_size, draft_kv_heads=DRAFT_KV_HEADS
    )
    draft = compute_tp_mapping(
        topo,
        remote_tp_size,
        groups,
        remote_tp_size,
        head_sharded_kv_heads=DRAFT_KV_HEADS,
    )
    return topo, target, draft


@pytest.mark.parametrize("tp_rank", range(16))
def test_release_draft_reads_its_heads_owner_tp8_to_tp16(tp_rank):
    """The release draft at DCP 1 on D TP16/DCP16 <- P TP8/DCP8 (C1 ... C160):
    D rank r holds draft head r, which P rank r // 2 holds as its local head
    r % 2, whatever the DCP sizes; the target keeps its MLA (r % 8) and KDA
    (r // 2) sources, which the handshake already covers."""
    topo, target, draft = _draft_mappings(tp_rank, 16, 8)
    assert draft.source_ranks_per_group[DRAFT_GROUP] == (tp_rank // 2,)
    assert draft.rank_offset_factor == tp_rank % 2
    assert head_sharded_source_ranks(topo, 8, DRAFT_KV_HEADS) == [tp_rank // 2]
    attn, ssm = (tp_rank % 8,), (tp_rank // 2,)
    assert target.source_ranks_per_group[: len(HYBRID_GROUPS)] == (attn, *[ssm] * 3)
    assert set(topo.handshake_target_ranks(8, 8)) == {tp_rank % 8, tp_rank // 2}


def test_release_draft_consumer_counts_tp8_to_tp16():
    """Counting the draft's readers changes nothing for the hybrid target (the
    KDA state comes from the same rank): P ranks 0 and 7 wait for 3 decoder
    ranks, the others for 4."""
    plans = [_draft_mappings(r, 16, 8)[1] for r in range(16)]
    for p in range(8):
        readers = [r for r in range(16) if p in {r % 8, r // 2}]
        assert len(readers) == (3 if p in (0, 7) else 4)
        assert {plans[r].consumers_for(p) for r in readers} == {len(readers)}


def test_draft_readers_counted_without_kda_state():
    """A pure MLA target pulls the draft from other ranks than its MLA KV: P
    rank p is read by decoder ranks p and p + 8 (MLA) and 2p, 2p + 1 (draft),
    so it must wait for all of them, not for the DCP ratio of 2."""
    groups = (MLAAttentionSpec, AttentionSpec)
    plans = [_draft_mappings(r, 16, 8, groups, is_mamba=False)[1] for r in range(16)]
    for p in range(8):
        readers = {p, p + 8, 2 * p, 2 * p + 1}
        assert {plans[r].consumers_for(p) for r in readers} == {len(readers)}
    topo = _topology(0, 16, 16, is_mamba=False)
    assert compute_tp_mapping(topo, 8, groups, 8).consumers_for(0) == 2


@pytest.mark.parametrize("tp_rank", range(4))
def test_release_draft_tp4dcp4_reads_same_rank(tp_rank):
    """C512's DP ranks run TP4/DCP4 on both sides: each rank reads its 4 draft
    heads whole from the same rank, which waits for that one reader."""
    _, target, draft = _draft_mappings(tp_rank, 4, 4)
    assert draft.source_ranks_per_group[DRAFT_GROUP] == (tp_rank,)
    assert draft.rank_offset_factor == 0
    assert target.all_source_ranks == (tp_rank,)
    assert target.consumers_for(tp_rank) == 1


def _owner_chunks(rank: int, dcp_size: int, num_chunks: int) -> list[int]:
    """Global chunk index held by each per-rank block (interleave == block)."""
    return list(range(rank, num_chunks, dcp_size))


@pytest.mark.parametrize("num_chunks", [1, 7, 8, 9, 16, 17, 37, 64])
@pytest.mark.parametrize("local_num_computed_blocks", [0, 1, 2])
def test_hetero_dcp_blocks_match_global_chunks(num_chunks, local_num_computed_blocks):
    """With interleave == per-rank block on both sides, every matched
    (decoder block, prefiller block) pair holds the same global token chunk."""
    worker = object.__new__(NixlConnectorWorker)
    for d_rank in range(16):
        d_chunks = _owner_chunks(d_rank, 16, num_chunks)
        if len(d_chunks) <= local_num_computed_blocks:
            continue
        p_rank = _mapping(d_rank, 16, 16, 8, 8).source_ranks_per_group[0][0]
        p_chunks = _owner_chunks(p_rank, 8, num_chunks)
        local_ids = [1000 + j for j in range(len(d_chunks))]
        remote_ids = [2000 + i for i in range(len(p_chunks))]
        local, remote = worker._apply_dcp_prefix_caching(
            local_ids[local_num_computed_blocks:],
            remote_ids,
            remote_rank=p_rank,
            local_dcp_size=16,
            local_dcp_rank=d_rank,
            remote_dcp_size=8,
            local_num_computed_blocks=local_num_computed_blocks,
        )
        assert len(local) == len(d_chunks) - local_num_computed_blocks
        for lid, rid in zip(local, remote, strict=True):
            assert d_chunks[lid - 1000] == p_chunks[rid - 2000]


@pytest.fixture
def ds_conv_layout(monkeypatch):
    from vllm.model_executor.layers.mamba import mamba_utils

    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")
    mamba_utils.get_conv_state_layout.cache_clear()
    yield
    mamba_utils.get_conv_state_layout.cache_clear()


def _kda_spec(tp: int, heads: int = 96, head_dim: int = 128, num_spec: int = 7):
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

    conv_rows = 3 + num_spec
    return MambaSpec(
        block_size=896,
        shapes=(
            (3 * heads * head_dim // tp, conv_rows),
            (heads // tp, head_dim, head_dim),
        ),
        dtypes=(torch.bfloat16, torch.bfloat16),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )


@pytest.mark.parametrize(
    "p_tp,d_tp,d_rank",
    [(8, 16, r) for r in range(16)] + [(1, 4, r) for r in range(4)],
)
def test_kda_state_slices_hetero_tp(ds_conv_layout, p_tp, d_tp, d_rank):
    """The decoder rank's conv sub-projections ([Q|K|V], DS layout) and recurrent
    heads, read as byte ranges from the prefiller rank owning its heads, equal
    the state the decoder rank itself would hold (Kimi K3: 96 heads x 128, conv
    width 4, 7 speculative columns). TP8 -> TP16, and DEP16 (TP1) -> D3-32
    (TP4)."""
    from vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils import (
        derive_mamba_conv_split,
    )
    from vllm.model_executor.layers.mamba.mamba_utils import (
        create_conv_temporal_state_spec,
    )

    heads, hd, rows = 96, 128, 10
    tp_ratio = d_tp // p_tp
    p_rank, j = d_rank // tp_ratio, d_rank % tp_ratio

    def conv_ids(tp, rank):  # (proj, global channel, column) ids, DS layout
        n = heads * hd // tp
        ch = np.arange(rank * n, (rank + 1) * n)
        return np.concatenate(
            [
                ((t * heads * hd + ch)[:, None] * rows + np.arange(rows))
                for t in range(3)
            ]
        ).reshape(-1)

    def ssm_ids(tp, rank):
        n = heads // tp
        return np.arange(rank * n * hd * hd, (rank + 1) * n * hd * hd)

    def conv_split(tp):
        spec = create_conv_temporal_state_spec(
            _kda_spec(tp), dict.fromkeys("qkv", heads * hd // tp), dim_first=True
        )
        return derive_mamba_conv_split(spec)

    d_split, p_split = conv_split(d_tp), conv_split(p_tp)
    assert d_split.local_proj_dims == (heads * hd // d_tp,) * 3
    assert p_split.local_proj_dims == (heads * hd // p_tp,) * 3

    # One P page: conv state, then the recurrent state (element = 2 bytes).
    p_page = np.concatenate([conv_ids(p_tp, p_rank), ssm_ids(p_tp, p_rank)])
    got = [
        p_page[off // 2 : (off + size) // 2]
        for off, size in d_split.remote_conv_offsets(j, tp_ratio=tp_ratio)
    ]
    conv_size_remote, ssm_read = p_split.ssm_sizes[0], d_split.ssm_sizes[1]
    start = (conv_size_remote + j * ssm_read) // 2
    got.append(p_page[start : start + ssm_read // 2])
    assert np.array_equal(np.concatenate(got[:-1]), conv_ids(d_tp, d_rank))
    assert np.array_equal(got[-1], ssm_ids(d_tp, d_rank))


def _worker_stub(block=1024, phys=1, interleave=1024, tp=16, dcp=16, mode="pull"):
    """Decoder worker (TP16/DCP16 by default) for the handshake validators."""
    w = object.__new__(NixlConnectorWorker)
    w.block_size = block // phys
    w._physical_blocks_per_logical_kv_block = phys
    w.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=interleave)
    )
    w.use_mla = True
    w.world_size, w.dcp_size, w.pcp_size = tp, dcp, 1
    w._TRANSFER_MODE = mode
    return w


def _meta(block=1024, phys=1, interleave=1024, dcp=8, pcp=1):
    """Prefiller handshake metadata (DCP8 by default); TP equals DCP."""
    return SimpleNamespace(
        engine_id="P",
        block_size=block // phys,
        physical_blocks_per_logical_kv_block=phys,
        cp_kv_cache_interleave_size=interleave,
        dcp_size=dcp,
        pcp_size=pcp,
    )


def _validate_hybrid(worker_kwargs, meta_kwargs):
    meta = _meta(**meta_kwargs)
    _worker_stub(**worker_kwargs)._validate_hybrid_hetero_dcp(
        meta, meta.dcp_size, meta.dcp_size
    )


def test_validate_hybrid_hetero_dcp_accepts_block_interleave():
    """Block-sized interleaves on both sides: blocks match by global position."""
    _validate_hybrid({}, {})


@pytest.mark.parametrize(
    "worker_kwargs,meta_kwargs",
    [
        ({"interleave": 1}, {"interleave": 1}),
        ({}, {"interleave": 1}),
        ({}, {"interleave": None}),
        ({"interleave": 16}, {"interleave": 16}),
    ],
    ids=["both-interleave-1", "peer-interleave-1", "peer-unknown", "neither"],
)
def test_validate_hybrid_hetero_dcp_rejects_interleave(worker_kwargs, meta_kwargs):
    """Without a block-sized interleave a block holds several chunks, so blocks
    cannot be paired by position (pairing at interleave 1 needs the DCP pair
    exchange, a separate opt-in)."""
    with pytest.raises(RuntimeError, match="cp_kv_cache_interleave_size"):
        _validate_hybrid(worker_kwargs, meta_kwargs)


@pytest.mark.parametrize(
    "worker_kwargs,meta_kwargs,match",
    [
        ({"block": 512, "phys": 8, "interleave": 512}, {}, "block sizes differ"),
        ({"dcp": 8}, {}, "DCP must span TP"),
        ({"tp": 8, "dcp": 8}, {"dcp": 16}, "must be >="),
        ({}, {"pcp": 2}, "PCP is not supported"),
    ],
)
def test_validate_hybrid_hetero_dcp_rejects(worker_kwargs, meta_kwargs, match):
    with pytest.raises(RuntimeError, match=match):
        _validate_hybrid(worker_kwargs, meta_kwargs)


def test_validate_hybrid_hetero_dcp_rejects_non_mla():
    w = _worker_stub()
    w.use_mla = False
    with pytest.raises(RuntimeError, match="must be MLA"):
        w._validate_hybrid_hetero_dcp(_meta(), 8, 8)


_DRAFT_REGION, _DRAFT_TRANSFER_GROUP = 5, 4
_TARGET_REGIONS_SHARDED = [True, True, False, False, False]


def _draft_decoder(replicated: bool = True, tp: int = 16, **worker_kwargs):
    """A K3.1 decoder rank (TP16/DCP16 by default) with the release draft."""
    w = _worker_stub(tp=tp, dcp=tp, **worker_kwargs)
    w._has_mamba, w._mamba_state_geometry = True, None
    w._head_sharded_draft_kv_heads = DRAFT_KV_HEADS
    w._head_sharded_draft_regions = {_DRAFT_REGION}
    w._group_region_indices = [[0, 1], [2], [3], [4], [_DRAFT_REGION]]
    w._dcp_replicated_draft_groups = frozenset(
        {_DRAFT_TRANSFER_GROUP} if replicated else ()
    )
    return w


def _draft_peer(draft_sharded: bool | None = False, **meta_kwargs):
    """A prefiller (TP8/DCP8 by default) advertising whether DCP shards its
    draft region (None: unknown)."""
    meta = _meta(**meta_kwargs)
    meta.mamba_state_geometry = None
    meta.region_dcp_sharded = (
        None if draft_sharded is None else [*_TARGET_REGIONS_SHARDED, draft_sharded]
    )
    return meta


@pytest.mark.parametrize(
    "worker_kwargs,meta_kwargs,tp_ratio",
    [
        ({}, {}, 2),
        ({"tp": 4}, {"dcp": 4}, 1),
        ({"tp": 4}, {"dcp": 4, "draft_sharded": None}, 1),
    ],
    ids=["tp8dcp8-to-tp16dcp16", "tp4dcp4-both", "tp4dcp4-both-unknown-peer"],
)
def test_release_draft_handshake_accepted(worker_kwargs, meta_kwargs, tp_ratio):
    """P TP8/DCP8 -> D TP16/DCP16, and TP4/DCP4 on both sides, where a peer
    that does not advertise its DCP sharding lays the draft out alike."""
    w = _draft_decoder(**worker_kwargs)
    meta = _draft_peer(**meta_kwargs)
    assert w._head_sharded_draft_dcp_problem(meta, meta.dcp_size, tp_ratio, 1) is None


@pytest.mark.parametrize(
    "decoder_kwargs,meta_kwargs,args,match",
    [
        ({}, {"draft_sharded": True}, (2, 1), "DCP shards the peer's draft"),
        ({}, {"draft_sharded": None}, (2, 1), "does not advertise"),
        ({"replicated": False}, {}, (2, 1), "a draft that DCP shards needs equal"),
        ({"mode": "push"}, {}, (2, 1), "push mode pairs ranks 1:1"),
        ({}, {}, (2, 2), "per-rank blocks differ"),
        ({}, {}, (-2, 1), "local TP must be >= remote TP"),
    ],
)
def test_release_draft_problems(decoder_kwargs, meta_kwargs, args, match):
    """A draft whose pages do not hold every token on both sides, or that
    pairs ranks other than by heads, cannot be pulled under DCP."""
    w = _draft_decoder(**decoder_kwargs)
    problem = w._head_sharded_draft_dcp_problem(_draft_peer(**meta_kwargs), 8, *args)
    assert problem is not None and match in problem


# P's draft list as request_finished sends it: null blocks (0) before its
# window, then its blocks up to a speculative lookahead block past its 1100
# tokens (block size 64: positions 13-17, lookahead 18).
_P_DRAFT_BLOCKS = [0] * 13 + [113, 114, 115, 116, 117, 118]


@pytest.mark.parametrize(
    "local,remote,num_remote_blocks,expected",
    [
        ([16, 17], _P_DRAFT_BLOCKS, 18, ([16, 17], [116, 117])),
        ([4, 5, 6, 7], _P_DRAFT_BLOCKS, 18, ([4, 5, 6, 7], [114, 115, 116, 117])),
        ([44, 45, 46], [143, 144, 145, 146], 47, ([44, 45, 46], [144, 145, 146])),
        ([1, 2, 3], [10, 11], None, ([2, 3], [10, 11])),
        ([], [10, 11], 2, ([], [])),
    ],
    ids=["hit-in-window", "no-hit", "window-clipped", "local-longer", "full-hit"],
)
def test_pair_blocks_from_end(local, remote, num_remote_blocks, expected):
    """A DCP-replicated draft's blocks pair by position from the end of both
    lists, after dropping the prefiller's blocks past its tokens."""
    got = NixlConnectorWorker._pair_blocks_from_end(local, remote, num_remote_blocks)
    assert got == expected


def _geometry(tp: int, num_spec: int = 7, dtype: torch.dtype = torch.bfloat16):
    spec = _kda_spec(tp, num_spec=num_spec)
    return tp, [list(s) for s in spec.shapes], [str(dtype)] * len(spec.dtypes)


def _geometry_check(local, remote):
    w = object.__new__(NixlConnectorWorker)
    w._mamba_state_geometry = local
    meta = SimpleNamespace(engine_id="remote", mamba_state_geometry=remote)
    w._validate_mamba_state_geometry(meta)


@pytest.mark.parametrize(
    "local,remote",
    [
        (_geometry(8), _geometry(16)),
        (_geometry(16), _geometry(8)),
        (_geometry(16, num_spec=3), _geometry(16, num_spec=3)),
        (_geometry(8), None),
        (None, _geometry(16)),
    ],
)
def test_mamba_state_geometry_accepts(local, remote):
    """Same per-head state and conv rows across TP sizes, or a peer (or local
    side) without Mamba geometry, passes."""
    _geometry_check(local, remote)


@pytest.mark.parametrize(
    "local,remote",
    [
        (_geometry(8, num_spec=3), _geometry(16, num_spec=7)),
        (_geometry(16, num_spec=7), _geometry(8, num_spec=3)),
        (_geometry(8, num_spec=7), _geometry(16, num_spec=3)),
        (_geometry(16, num_spec=3), _geometry(8, num_spec=7)),
        (_geometry(8), _geometry(16, dtype=torch.float32)),
    ],
)
def test_mamba_state_geometry_rejects(local, remote):
    """A DL3 prefiller with a DL7 decoder (either side, either TP direction)
    differs in conv rows, and a state dtype mismatch differs in bytes: both
    would transfer misaligned state, so the handshake must fail."""
    with pytest.raises(RuntimeError, match="Mamba state geometry differs"):
        _geometry_check(local, remote)


_AGENT_FIELDS = dict(
    engine_id="e",
    agent_metadata=b"",
    kv_caches_base_addr=[0],
    device_id=0,
    num_blocks=1,
    block_lens=[1],
    block_strides=[1],
    kv_cache_layout="HND",
    block_size=16,
    ssm_sizes=(0, 0),
    attn_backend_name="x",
    physical_blocks_per_logical_kv_block=1,
)


def test_agent_metadata_carries_mamba_geometry():
    """The geometry survives the msgpack handshake encoding; a peer built
    before the field existed decodes as None (check skipped)."""
    geometry = _geometry(8)
    sent = NixlAgentMetadata(**_AGENT_FIELDS, mamba_state_geometry=geometry)
    got = msgspec.msgpack.decode(msgspec.msgpack.encode(sent), type=NixlAgentMetadata)
    assert tuple(got.mamba_state_geometry) == tuple(geometry)
    old = msgspec.msgpack.decode(
        msgspec.msgpack.encode(NixlAgentMetadata(**_AGENT_FIELDS)),
        type=NixlAgentMetadata,
    )
    assert old.mamba_state_geometry is None


def test_agent_metadata_carries_interleave():
    """The interleave survives the handshake encoding; a peer built before the
    field existed decodes as None, which the DCP checks treat as unknown."""
    sent = NixlAgentMetadata(**_AGENT_FIELDS, cp_kv_cache_interleave_size=1)
    got = msgspec.msgpack.decode(msgspec.msgpack.encode(sent), type=NixlAgentMetadata)
    assert got.cp_kv_cache_interleave_size == 1
    older = msgspec.msgpack.decode(
        msgspec.msgpack.encode(_AGENT_FIELDS), type=NixlAgentMetadata
    )
    assert older.cp_kv_cache_interleave_size is None


def test_agent_metadata_carries_region_dcp_sharding():
    """Which regions DCP shards survives the handshake encoding; a peer built
    before the field existed decodes as None (unknown)."""
    sent = NixlAgentMetadata(**_AGENT_FIELDS, region_dcp_sharded=[False])
    got = msgspec.msgpack.decode(msgspec.msgpack.encode(sent), type=NixlAgentMetadata)
    assert got.region_dcp_sharded == [False]
    older = msgspec.msgpack.decode(
        msgspec.msgpack.encode(_AGENT_FIELDS), type=NixlAgentMetadata
    )
    assert older.region_dcp_sharded is None


@pytest.mark.parametrize("has_mamba", [False, True])
def test_gqa_draft_is_head_sharded_under_hybrid_target(has_mamba):
    """A GQA draft under an MLA target is head-sharded whether or not the
    target also holds Mamba/KDA state (Kimi K3.1 + DSpark)."""
    draft = SimpleNamespace(use_mla=False, get_total_num_kv_heads=lambda: 16)
    worker = SimpleNamespace(
        use_mla=True,
        _has_mamba=has_mamba,
        _is_csa_linear=False,
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(draft_model_config=draft)
        ),
    )
    resolve = NixlConnectorWorker._resolve_head_sharded_draft_kv_heads
    assert resolve(worker) == DRAFT_KV_HEADS
