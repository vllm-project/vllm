# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pulls from a pipeline-parallel (PP) prefill of an MLA + KDA (Mamba) hybrid
into a PP=1 DCP pair-mode decoder.

Covers the decoder allow-list (`_pair_mode_pp_peer` via
`_check_remote_pp_supported`), the partner-aware sub-block view of a stage
(`_sub_block_remote_meta`), the per-stage sub-block consistency in
`add_remote_agent`, the partner-indexed draft head dlists and their
single-stage registration, the order-free compatibility hash of packed
hybrids, the notify-only zero-descriptor read and the producer-side init.

Workers are built with `object.__new__` and only the attributes each path
reads (as in test_nixl_pair_exchange_worker.py); NIXL is a MagicMock."""

from __future__ import annotations

import itertools
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
)
from vllm.config import ModelConfig, set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as bw
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlPeerConfigMismatch,
    SubBlockPeer,
    _RegionPairs,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    create_conv_temporal_state_spec,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)

from .utils import as_single_stage, create_vllm_config

pytestmark = pytest.mark.cpu_test

# ----------------------------------------------------------------------------
# A TP4/DCP4 pair-mode decoder (PP1) of an MLA + KDA hybrid, 1024-token blocks
# ----------------------------------------------------------------------------

LOCAL_BLOCK, REMOTE_BLOCK, X = 1024, 4096, 4
# Bytes per token-head of the GQA draft; 16 draft KV heads in total.
C, DRAFT_HEADS = 4, 16
# Local regions: name, page bytes per local block, kind.
REGIONS = [
    ("mla.0", 576 * LOCAL_BLOCK, "attn"),
    ("idx.0", 132 * LOCAL_BLOCK, "attn"),
    ("kda.0", 4096, "ssm"),
    ("mla.1", 576 * LOCAL_BLOCK, "attn"),
    ("idx.1", 132 * LOCAL_BLOCK, "attn"),
    ("kda.1", 4096, "ssm"),
    ("slot.0", 256, "slot"),
    ("draft.0", (DRAFT_HEADS // 4) * LOCAL_BLOCK * C, "draft"),
    ("draft.1", (DRAFT_HEADS // 4) * LOCAL_BLOCK * C, "draft"),
]
SSM = [i for i, r in enumerate(REGIONS) if r[2] == "ssm"]
DRAFT = {i for i, r in enumerate(REGIONS) if r[2] == "draft"}
LOCAL_NUM_BLOCKS = 10


def _decoder(**overrides) -> NixlPullConnectorWorker:
    w = object.__new__(NixlPullConnectorWorker)
    w._dcp_pair_exchange = True
    w._TRANSFER_MODE = "pull"
    w.pp_size = 1
    w._has_mamba = True
    w.use_mla = True
    w._is_csa_linear = False
    w._mixed_mem_types = False
    w._packed_member_layouts = {}
    w.pcp_size = 1
    w.dcp_size = 4
    w.world_size = 4
    w.tp_rank = 1
    w._has_packed_cache = False
    w.kv_cache_layout = "LBHNC"
    w._is_hma_required = True
    w.block_size = LOCAL_BLOCK
    w._physical_blocks_per_logical_kv_block = 1
    w.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=1)
    )
    w.use_host_buffer = False
    w.block_len_per_layer = [r[1] for r in REGIONS]
    w.block_stride_per_layer = [r[1] for r in REGIONS]
    w.num_blocks = LOCAL_NUM_BLOCKS
    w.region_num_blocks = [
        LOCAL_NUM_BLOCKS * 8 if r[2] == "slot" else LOCAL_NUM_BLOCKS
        for r in REGIONS
    ]
    w.region_names = [r[0] for r in REGIONS]
    w._ssm_region_indices = list(SSM)
    w._head_sharded_draft_regions = set(DRAFT)
    w._head_sharded_draft_kv_heads = DRAFT_HEADS
    w._head_sharded_draft_groups = set()
    w._stage_sub_blocks = {}
    w._remote_sub_block_pages = {}
    w._sub_block_peers = {}
    w._draft_head_stage = {}
    w._draft_head_src_handles = []
    w._draft_head_region_offsets = []
    w._draft_head_dst_region_offsets = {}
    w._draft_head_dst_handles = {}
    w._k31_reg_cuts = None
    w._k31_remote_cuts = {}
    w.nixl_memory_type = "VRAM"
    w.engine_id = "D"
    w.device_id = 0
    w.kv_caches_base_addr = defaultdict(dict)
    w.kv_caches_base_addr["D"][w.tp_rank] = [
        (i + 1) * 10_000_000 for i in range(len(REGIONS))
    ]
    w.transfer_topo = SimpleNamespace(tp_size=4)
    handles = itertools.count(100)
    w.nixl_wrapper = MagicMock()
    w.nixl_wrapper.prep_xfer_dlist.side_effect = lambda *a, **k: next(handles)
    for key, value in overrides.items():
        setattr(w, key, value)
    return w


def _remote_page(local_index: int, remote_block: int = REMOTE_BLOCK) -> int:
    """P's page for the layer held by local region `local_index` (TP1)."""
    name, page, kind = REGIONS[local_index]
    if kind == "ssm":
        return page * 4  # TP1 holds every head of the state
    if kind == "slot":
        return page
    if kind == "draft":
        return DRAFT_HEADS * remote_block * C
    return page // LOCAL_BLOCK * remote_block


def _stage(
    partner,
    *,
    block=REMOTE_BLOCK,
    num_blocks=6,
    dcp=1,
    packed=None,
    engine_id="P",
    page_overrides=None,
):
    """Metadata of a PP stage (TP1, DCP1) holding the layers of local regions
    `partner` (remote position i -> local region partner[i]), and its pairs."""
    block_lens = [_remote_page(r, block) for r in partner]
    for pos, page in (page_overrides or {}).items():
        block_lens[pos] = page
    meta = SimpleNamespace(
        engine_id=engine_id,
        agent_metadata=b"agent",
        block_size=block,
        physical_blocks_per_logical_kv_block=1,
        cp_kv_cache_interleave_size=None,
        dcp_size=dcp,
        pcp_size=1,
        num_blocks=num_blocks,
        block_lens=block_lens,
        block_strides=list(block_lens),
        region_num_blocks=[
            num_blocks * 8 if REGIONS[r][2] == "slot" else num_blocks for r in partner
        ],
        kv_caches_base_addr=[(i + 1) * 1_000_000 for i in range(len(partner))],
        device_id=3,
        kv_cache_layout="LBHNC",
        packed_member_layouts=dict(packed or {}),
        region_mem_types=None,
        k31_reg_cuts=None,
    )
    n = len(partner)
    pairs = _RegionPairs(
        remote=list(range(n)),
        local=list(partner),
        group=[0] * n,
        remote_regions=list(range(n)),
        partner=list(partner),
        remote_ssm_regions=[i for i, r in enumerate(partner) if r in SSM],
    )
    return meta, pairs


# ----------------------------------------------------------------------------
# 1. _check_remote_pp_supported
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["LBHNC", "BLHNC"])
def test_pair_mode_hybrid_decoder_accepts_a_pp_stage(layout):
    """A PP1 pair-mode MLA + KDA decoder (DCP 4, pull) pulls from a PP4 TP1
    DCP1 stage, whatever the (per-layer) layouts."""
    w = _decoder(
        kv_cache_layout=layout, _has_packed_cache=layout == "BLHNC"
    )
    meta, _ = _stage([3, 4, 5])
    meta.kv_cache_layout = layout
    assert w._pair_mode_pp_peer(meta)
    w._check_remote_pp_supported(meta)


@pytest.mark.parametrize(
    "worker_kwargs,meta_kwargs",
    [
        ({"_dcp_pair_exchange": False}, {}),
        ({"_dcp_pair_exchange": 1}, {}),  # truthy, not True
        ({}, {"dcp": 2}),
        ({"_packed_member_layouts": {"mla.0": (0, 64)}}, {}),
        ({}, {"packed": {"mla.1": (0, 64)}}),
        ({"_mixed_mem_types": True}, {}),
        ({"pp_size": 2}, {}),
        ({"_has_mamba": False}, {}),
        ({"_is_csa_linear": True}, {}),
        ({"_TRANSFER_MODE": "push"}, {}),
    ],
    ids=[
        "non-pair-dcp",
        "truthy-opt-in",
        "remote-dcp",
        "local-packed-rows",
        "remote-packed-rows",
        "mixed-mem",
        "local-pp",
        "no-mamba",
        "csa",
        "push",
    ],
)
def test_pp_stage_still_refused_outside_pair_mode(worker_kwargs, meta_kwargs):
    w = _decoder(**worker_kwargs)
    meta, _ = _stage([3, 4, 5], **meta_kwargs)
    assert not w._pair_mode_pp_peer(meta)
    with pytest.raises(NotImplementedError):
        w._check_remote_pp_supported(meta)


# ----------------------------------------------------------------------------
# 2. _sub_block_remote_meta on a stage (partner != identity)
# ----------------------------------------------------------------------------


def test_stage_with_equal_block_pairs_natively():
    """A PP stage whose block equals the local per-rank block (X = 1) pairs
    without a sub-block view: no mismatch is raised and the meta is unchanged."""
    w = _decoder()
    meta, pairs = _stage([3, 4, 5, 6], block=LOCAL_BLOCK)
    pages = list(meta.block_lens)
    assert w._sub_block_remote_meta(meta, 1, pairs, remote_pp_size=4) == 1
    assert meta.block_size == LOCAL_BLOCK
    assert meta.block_lens == pages


def test_stage_subset_reads_as_sub_blocks_through_partner():
    """Stage regions -> local [3, 4, 5, 6]: X = 4; split only the attention
    positions; the state (local 5) and slot (local 6) positions stay whole."""
    w = _decoder()
    partner = [3, 4, 5, 6]
    meta, pairs = _stage(partner)
    pages = list(meta.block_lens)
    assert w._sub_block_remote_meta(meta, 1, pairs, remote_pp_size=4) == X
    assert meta.block_size == LOCAL_BLOCK
    assert meta.block_lens == [
        pages[0] // X,
        pages[1] // X,
        pages[2],
        pages[3],
    ]
    assert meta.region_num_blocks == [6 * X, 6 * X, 6, 6 * 8]
    # Attention pages now equal the local ones.
    assert meta.block_lens[:2] == [w.block_len_per_layer[3], w.block_len_per_layer[4]]


def test_stage_whole_positions_follow_partner_not_position():
    """Local SSM regions are {2, 5}; on a stage holding local [5, 0, 1] the
    whole position is 0 (not 2, which is local idx.0 here)."""
    w = _decoder()
    meta, pairs = _stage([5, 0, 1])
    pages = list(meta.block_lens)
    assert w._sub_block_remote_meta(meta, 1, pairs, remote_pp_size=4) == X
    assert meta.block_lens == [pages[0], pages[1] // X, pages[2] // X]
    assert meta.region_num_blocks == [6, 6 * X, 6 * X]


def test_stage_without_the_local_slot_region_is_not_a_slot_mismatch():
    w = _decoder()
    meta, pairs = _stage([0, 1, 2])
    assert w._sub_block_remote_meta(meta, 1, pairs, remote_pp_size=4) == X


def test_stage_slot_mismatch_is_detected_through_partner():
    w = _decoder()
    meta, pairs = _stage([3, 4, 5, 6])
    meta.region_num_blocks[3] = meta.num_blocks  # P keeps slot.0 in pool blocks
    with pytest.raises(NixlPeerConfigMismatch, match="slots of its pool blocks"):
        w._sub_block_remote_meta(meta, 1, pairs, remote_pp_size=4)
    # P packs an attention layer as slots that D keeps in pool blocks.
    meta, pairs = _stage([3, 4, 5, 6])
    meta.region_num_blocks[0] = meta.num_blocks * 8
    with pytest.raises(NixlPeerConfigMismatch, match=r"mla\.1"):
        w._sub_block_remote_meta(meta, 1, pairs, remote_pp_size=4)


def test_stage_with_indivisible_split_page_is_a_hard_mismatch():
    w = _decoder()
    meta, pairs = _stage([3, 4, 5], page_overrides={1: 132 * REMOTE_BLOCK + 2})
    with pytest.raises(NixlPeerConfigMismatch, match="not divisible"):
        w._sub_block_remote_meta(meta, 1, pairs, remote_pp_size=4)


def test_stage_with_indivisible_whole_page_is_fine():
    """Only split positions must divide by X; a state page need not."""
    w = _decoder()
    meta, pairs = _stage([3, 4, 5], page_overrides={2: 4096 * 4 + 2})
    assert w._sub_block_remote_meta(meta, 1, pairs, remote_pp_size=4) == X
    assert meta.block_lens[2] == 4096 * 4 + 2


def test_stage_whose_block_is_not_a_multiple_is_a_hard_mismatch():
    w = _decoder()
    meta, pairs = _stage([3, 4, 5], block=LOCAL_BLOCK * 3 // 2)
    with pytest.raises(NixlPeerConfigMismatch, match="cannot be viewed"):
        w._sub_block_remote_meta(meta, 1, pairs, remote_pp_size=4)


def test_pp_stage_outside_pair_mode_peer_returns_one():
    """A PP stage that is not a pair-mode PP peer (here: it advertises whole
    packed rows) keeps the PP1 rule: non-identity partner -> X = 1."""
    w = _decoder()
    meta, pairs = _stage([3, 4, 5], packed={"mla.1": (0, 64)})
    assert w._sub_block_remote_meta(meta, 1, pairs, remote_pp_size=4) == 1
    assert meta.block_size == REMOTE_BLOCK


def test_pp1_identity_unchanged():
    w = _decoder()
    partner = list(range(len(REGIONS)))
    meta, pairs = _stage(partner)
    assert w._sub_block_remote_meta(meta, 1, pairs) == X
    assert meta.block_size == LOCAL_BLOCK
    whole = set(SSM) | {6}
    assert meta.region_num_blocks == [
        (48 if i == 6 else 6) if i in whole else 6 * X for i in partner
    ]


def test_pp1_identity_with_indivisible_page_returns_one():
    w = _decoder()
    partner = list(range(len(REGIONS)))
    meta, pairs = _stage(partner, page_overrides={0: 576 * REMOTE_BLOCK + 2})
    assert w._sub_block_remote_meta(meta, 1, pairs) == 1
    assert meta.block_size == REMOTE_BLOCK


def test_pp1_non_identity_partner_returns_one():
    w = _decoder()
    meta, pairs = _stage([3, 4, 5])
    pages = list(meta.block_lens)
    assert w._sub_block_remote_meta(meta, 1, pairs, remote_pp_size=1) == 1
    assert meta.block_size == REMOTE_BLOCK and meta.block_lens == pages


# ----------------------------------------------------------------------------
# 3./4. add_remote_agent: per-stage X and draft registration
# ----------------------------------------------------------------------------


def _agent_decoder(monkeypatch):
    """A decoder whose add_remote_agent runs for real up to NIXL; the region
    pairing, descriptor builders and draft registration are stubbed."""
    w = _decoder()
    w._remote_agents = {}
    w._supports_pp_hma = False
    w._dcp_gather = None
    w.transfer_topo = MagicMock(tp_size=4)
    w.transfer_topo.block_size_ratio.return_value = 1
    w.transfer_topo.tp_ratio.return_value = 4
    w.tp_mappings = {}
    w.draft_tp_mappings = {}
    w._group_spec_types = ()
    w.dst_num_blocks = {}
    w.src_blocks_data = None
    w.src_xfer_handles_by_tp_ratio = {}
    w.nixl_wrapper.add_remote_agent.return_value = "remote-agent"
    w._pair_regions = lambda meta, remote_pp_stage=False: meta._pairs
    w._select_remote_regions = MagicMock()
    w._add_remote_stage = MagicMock(
        side_effect=lambda meta, pairs, rank, size: SimpleNamespace(
            pp_rank=rank, xfer_side_handles={}
        )
    )
    w._validate_remote_agent_handshake = MagicMock()
    w._needs_split_local_xfer_handles = MagicMock(return_value=False)
    w._build_fa_remote = MagicMock(return_value=np.zeros((0, 5), dtype=np.uint64))
    w._build_mamba_remote = MagicMock(
        return_value=np.zeros((0, 5), dtype=np.uint64)
    )
    w._register_draft_head_dlists = MagicMock()
    monkeypatch.setattr(bw, "compute_tp_mapping", MagicMock())
    return w


def _add_stage(w, partner, pp_rank, pp_size=4, **kwargs):
    meta, pairs = _stage(partner, **kwargs)
    meta._pairs = pairs
    pages = list(meta.block_lens)
    w.add_remote_agent(
        meta,
        remote_tp_rank=0,
        remote_tp_size=1,
        remote_dcp_size=1,
        remote_pp_rank=pp_rank,
        remote_pp_size=pp_size,
    )
    return meta, pairs, pages


STAGES = [[0, 1, 2], [3, 4, 5], [6], [7, 8]]


def test_every_stage_records_its_pages_and_one_sub_block_peer(monkeypatch):
    w = _agent_decoder(monkeypatch)
    pages = {}
    for rank, partner in enumerate(STAGES):
        _, _, pages[rank] = _add_stage(w, partner, rank)
    assert w._stage_sub_blocks == {"P": {0: X, 1: X, 2: X, 3: X}}
    assert w._sub_block_peers == {"P": SubBlockPeer(X, REMOTE_BLOCK)}
    # Keyed by (engine, stage), holding each stage's advertised (unscaled) pages.
    assert w._remote_sub_block_pages == {("P", r): pages[r] for r in range(4)}
    # Only the stage holding every draft region registers draft dlists.
    assert w._register_draft_head_dlists.call_count == 1
    args = w._register_draft_head_dlists.call_args.args
    assert args[-1] == 3 and list(args[-2].partner) == [7, 8]


def test_stages_viewing_blocks_differently_are_a_mismatch(monkeypatch):
    w = _agent_decoder(monkeypatch)
    _add_stage(w, [0, 1, 2], 0)
    with pytest.raises(NixlPeerConfigMismatch, match="different sub-block counts"):
        _add_stage(w, [3, 4, 5], 1, block=2 * LOCAL_BLOCK)


def test_stage_with_part_of_the_draft_is_refused(monkeypatch):
    w = _agent_decoder(monkeypatch)
    _add_stage(w, [0, 1, 2], 0)
    with pytest.raises(NotImplementedError, match="only part of the draft"):
        _add_stage(w, [3, 4, 5, 7], 1)
    w._register_draft_head_dlists.assert_not_called()


# ----------------------------------------------------------------------------
# 4. Draft head dlists, partner-indexed
# ----------------------------------------------------------------------------


DRAFT_STAGE = [3, 4, 7, 8]  # local draft.0 / draft.1 at remote positions 2 / 3


def _draft_peer(w, partner=DRAFT_STAGE, pp_rank=3, region_num_blocks=None):
    meta, pairs = _stage(partner)
    w._remote_sub_block_pages[("P", pp_rank)] = list(meta.block_lens)
    w._sub_block_peers["P"] = SubBlockPeer(X, REMOTE_BLOCK)
    # As left by _sub_block_remote_meta: split positions scaled by X.
    meta.region_num_blocks = region_num_blocks or [
        n * X for n in [6, 6, 10, 12][: len(partner)]
    ]
    return meta, pairs


def test_draft_head_dlists_index_remote_lists_through_partner():
    w = _decoder()
    meta, pairs = _draft_peer(w)
    local, remote = w._draft_head_dlists(meta, 0, 1, pairs, 3)
    local_heads, remote_heads = DRAFT_HEADS // 4, DRAFT_HEADS
    first = w.tp_rank * local_heads  # remote TP1 holds every head
    chunk = LOCAL_BLOCK * C
    assert len(local) == len(remote) == local_heads
    for j in range(local_heads):
        rows = remote[j]
        # Region draft.0 at remote position 2 (10 blocks), draft.1 at 3 (12).
        assert len(rows) == 10 + 12
        for start, pos in ((0, 2), (10, 3)):
            base = meta.kv_caches_base_addr[pos] + (first + j) * REMOTE_BLOCK * C
            assert rows[start].tolist() == [base, chunk, 3, chunk, X]
            assert rows[start + 1][0] == base + meta.block_strides[pos]
        assert meta.block_strides[2] == remote_heads * REMOTE_BLOCK * C
        local_bases = w.kv_caches_base_addr["D"][w.tp_rank]
        assert local[j].tolist() == [
            [local_bases[r] + j * chunk, chunk, 0, w.block_stride_per_layer[r], 10]
            for r in (7, 8)
        ]


def test_draft_head_dlists_pp1_identity_unchanged():
    w = _decoder()
    partner = list(range(len(REGIONS)))
    meta, _ = _stage(partner)
    w._remote_sub_block_pages[("P", 0)] = list(meta.block_lens)
    w._sub_block_peers["P"] = SubBlockPeer(X, REMOTE_BLOCK)
    meta.region_num_blocks = [6 * X] * len(partner)
    _, remote = w._draft_head_dlists(meta, 0, 1)
    base = meta.kv_caches_base_addr[7] + w.tp_rank * 4 * REMOTE_BLOCK * C
    assert remote[0][0][0] == base


def test_draft_head_dlists_skip_a_rank_without_this_ranks_heads():
    w = _decoder()
    meta, pairs = _draft_peer(w)
    # Remote TP2 rank 1 holds heads 8..15; local rank 1 needs 4..7.
    assert w._draft_head_dlists(meta, 1, 2, pairs, 3) is None


def test_only_one_stage_registers_draft_head_dlists():
    w = _decoder()
    meta, pairs = _draft_peer(w)
    w._register_draft_head_dlists(meta, "agent-p3", 0, 1, "VRAM", pairs, 3)
    assert w._draft_head_stage == {"P": 3}
    # Offsets come from the paired remote positions (10 and 12 blocks).
    assert w._draft_head_dst_region_offsets["P"] == [0, 10 * X]
    assert set(w._draft_head_dst_handles["P"]) == {0}
    assert len(w._draft_head_dst_handles["P"][0]) == DRAFT_HEADS // 4
    other, other_pairs = _draft_peer(w, partner=[7, 8], pp_rank=2)
    with pytest.raises(NotImplementedError, match="both hold draft regions"):
        w._register_draft_head_dlists(other, "agent-p2", 0, 1, "VRAM", other_pairs, 2)


def test_rank_without_draft_heads_registers_nothing():
    w = _decoder()
    meta, pairs = _draft_peer(w)
    w._register_draft_head_dlists(meta, "agent-p3", 1, 2, "VRAM", pairs, 3)
    assert w._draft_head_stage == {} and w._draft_head_dst_handles == {}


# ----------------------------------------------------------------------------
# 5. Compatibility hash of packed MLA + KDA hybrids
# ----------------------------------------------------------------------------

_KINDS = ["kda", "mla", "mla", "kda", "kda", "mla"]  # target layers 0..5
_DRAFT_LAYER = "model.layers.6.self_attn"  # DFlash-style numbering


def _backend(name):
    backend = MagicMock()
    backend.get_name.return_value = name
    return backend


_BACKENDS = {
    "mla": _backend("FLASHMLA_SPARSE"),
    "kda": _backend("KDA"),
    "idx": _backend("INDEXER"),
    "draft": _backend("FLASH_ATTN"),
}


def _compat_worker(layers, draft=False):
    """A worker holding target layers `layers` (and the draft's)."""
    mla = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=576, dtype=torch.uint8
    )
    idx = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    kda = MambaSpec(
        block_size=64,
        shapes=((8, 3), (1, 4, 4)),
        dtypes=(torch.float16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    gqa = AttentionSpec(
        block_size=64, num_kv_heads=1, head_size=64, dtype=torch.float16
    )
    specs: dict[str, tuple] = {}
    for i in layers:
        if _KINDS[i] == "mla":
            specs[f"model.layers.{i}.self_attn"] = (mla, "mla")
            specs[f"model.layers.{i}.indexer"] = (idx, "idx")
        else:
            specs[f"model.layers.{i}.self_attn"] = (kda, "kda")
    if draft:
        specs[_DRAFT_LAYER] = (gqa, "draft")
    groups = defaultdict(dict)
    for name, (spec, kind) in specs.items():
        groups[kind if kind != "idx" else "mla"][name] = spec
    w = object.__new__(NixlPullConnectorWorker)
    w.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_specs=g) for g in groups.values()]
    )
    # In model order: the first backend is the first layer's.
    w.attn_backends = list(
        dict.fromkeys(_BACKENDS[kind] for _, kind in specs.values())
    )
    w._has_packed_cache = True
    w._has_mamba = True
    w.use_mla = True
    w._supports_pp_hma = False
    w.model_config = SimpleNamespace(get_total_num_hidden_layers=lambda: 6)
    w.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(get_total_num_hidden_layers=lambda: 1)
        )
    )
    layers_by_name = {
        name: SimpleNamespace(get_attn_backend=lambda k=kind: _BACKENDS[k])
        for name, (_, kind) in specs.items()
    }
    return w, layers_by_name


def _compat_name(w, layers_by_name):
    def get_layers(vllm_config, layer_type, names):
        return {n: layers_by_name[n] for n in names if n in layers_by_name}

    with patch.object(bw, "get_layers_from_vllm_config", get_layers):
        return w._compat_backend_name()


def test_compat_backend_name_equal_across_pp_stages_and_pp1():
    names = {
        "pp1-decoder": _compat_name(*_compat_worker(range(6), draft=True)),
        "stage0-starts-on-kda": _compat_name(*_compat_worker([0, 1])),
        "stage1-starts-on-mla": _compat_name(*_compat_worker([2, 3])),
        "stage2-with-drafter": _compat_name(*_compat_worker([4, 5], draft=True)),
    }
    assert set(names.values()) == {"FLASHMLA_SPARSE,KDA"}, names


def test_compat_backend_name_still_sees_a_different_target_backend():
    w, layers = _compat_worker([0, 1])
    layers["model.layers.1.self_attn"] = SimpleNamespace(
        get_attn_backend=lambda: _backend("OTHER_MLA")
    )
    assert _compat_name(w, layers) == "KDA,OTHER_MLA"


# ----------------------------------------------------------------------------
# 6. pull_worker._read_blocks: zero-descriptor reads
# ----------------------------------------------------------------------------


def _reader(desc_ids: np.ndarray):
    w = object.__new__(NixlPullConnectorWorker)
    w.transfer_topo = MagicMock()
    w.transfer_topo.get_engine_info.return_value = SimpleNamespace(
        remote_block_size=LOCAL_BLOCK,
        remote_physical_blocks_per_logical=1,
        remote_dcp_size=1,
    )
    w.transfer_topo.block_size_ratio.return_value = 1
    w._has_mamba = True
    w._mixed_mem_types = False
    w.dcp_size = 4
    w.engine_id = "D"
    w.dst_num_blocks = {"P": 6, "D": 10}
    w._physical_blocks_per_logical_kv_block = 1
    w.region_num_blocks = [10]
    w.kv_cache_config = SimpleNamespace(transfer_groups=[object()])
    w._compute_desc_ids = MagicMock(return_value=desc_ids)
    w.nixl_wrapper = MagicMock()
    w.nixl_wrapper.make_prepped_xfer.return_value = 77
    w._pending_recv_notifs = {}
    w._recving_transfers = defaultdict(list)
    w.xfer_stats = MagicMock()
    w._log_failure = MagicMock()
    return w


def _read(w, *, defer_notif, awaiting_kvs=True):
    return w._read_blocks(
        read_spec=SimpleNamespace(
            remote_rank=0,
            local_block_ids=[[3]],
            remote_block_ids=[[7]],
            block_ids_by_region=None,
        ),
        dst_engine_id="P",
        request_id="req",
        remote_request_id="preq",
        local_xfer_side_handle=1,
        local_dram_handle=None,
        remote_xfer_side_handle=2,
        expected_consumers=2,
        awaiting_kvs=awaiting_kvs,
        region_pairs=_RegionPairs(
            remote=[0], local=[0], group=[0], remote_regions=[0], partner=[0]
        ),
        remote_region_num_blocks=[6],
        remote_agent="agent-p1",
        defer_notif=defer_notif,
    )


_EMPTY = np.array([], dtype=np.int64)


def test_zero_descriptor_read_defers_its_notification():
    w = _reader(_EMPTY)
    assert _read(w, defer_notif=True)
    w.nixl_wrapper.make_prepped_xfer.assert_not_called()
    w.nixl_wrapper.transfer.assert_not_called()
    w.nixl_wrapper.send_notif.assert_not_called()
    assert w._pending_recv_notifs == {"req": [("agent-p1", b"preq:2")]}
    assert w._recving_transfers["req"] == []


@pytest.mark.parametrize("awaiting_kvs", [True, False])
def test_zero_descriptor_read_only_notifies(awaiting_kvs):
    w = _reader(_EMPTY)
    assert _read(w, defer_notif=False, awaiting_kvs=awaiting_kvs)
    w.nixl_wrapper.make_prepped_xfer.assert_not_called()
    w.nixl_wrapper.send_notif.assert_called_once_with(
        "agent-p1", notif_msg=b"preq:2"
    )
    assert w._pending_recv_notifs == {}
    assert ("req" in w._recving_transfers) is awaiting_kvs


def test_zero_descriptor_notification_failure_is_recorded():
    w = _reader(_EMPTY)
    w.nixl_wrapper.send_notif.side_effect = RuntimeError("down")
    assert _read(w, defer_notif=False)
    w.xfer_stats.record_failed_notification.assert_called_once()
    assert w._recving_transfers["req"] == []


def test_non_empty_read_still_posts_a_read():
    w = _reader(np.array([0, 1], dtype=np.int64))
    assert _read(w, defer_notif=False)
    w.nixl_wrapper.make_prepped_xfer.assert_called_once()
    w.nixl_wrapper.send_notif.assert_not_called()
    assert w._recving_transfers["req"] == [77]


# ----------------------------------------------------------------------------
# 7. Producer init
# ----------------------------------------------------------------------------


def _construct_hybrid(kv_role, *, use_mla=True, pp_size=2, layout="BLHNC"):
    block = 16
    mla = MLAAttentionSpec(
        block_size=block, num_kv_heads=1, head_size=6, dtype=torch.float16
    )
    page = mla.page_size_bytes
    kda = MambaSpec(
        block_size=block,
        shapes=((8, 3), (1, 4, 4)),
        dtypes=(torch.float16, torch.float32),
        page_size_padded=page,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    kda = create_conv_temporal_state_spec(
        kda, {"q": 2, "k": 2, "v": 4}, dim_first=True
    )
    num_blocks = 8
    names = {"mla": ["mla.0", "mla.1"], "kda": ["kda.0", "kda.1"]}
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=2 * num_blocks * page,
                layers=n,
                layer_stride=page,
                block_stride=2 * page,
            )
            for n in names.values()
        ],
        kv_cache_groups=[
            make_kv_cache_group(names["mla"], mla),
            make_kv_cache_group(names["kda"], kda),
        ],
    )
    vllm_config = create_vllm_config(block_size=block, kv_role=kv_role)
    vllm_config.cache_config.enable_prefix_caching = False
    # Mamba needs the hybrid KV cache manager (its groups are not full attention).
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    vllm_config.cache_config.kv_cache_layout = layout
    vllm_config.parallel_config.pipeline_parallel_size = pp_size
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_buffer_device = "cuda"
    backend = MagicMock()
    backend.get_supported_kernel_block_sizes.return_value = [block]
    backend.get_name.return_value = "FLASHMLA"
    backend.full_cls_name.return_value = "fake.FLASHMLA"
    platform = MagicMock(device_type="cuda")
    platform.get_nixl_memory_type.return_value = "VRAM"
    platform.is_cuda.return_value = False  # no rail pinning on a CPU host
    with (
        patch.object(bw, "NixlWrapper", MagicMock()),
        patch.object(bw, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(bw, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(bw, "get_current_attn_backends", return_value=[backend]),
        patch.object(bw, "current_platform", platform),
        patch.object(
            bw, "get_pp_group", return_value=SimpleNamespace(rank_in_group=1)
        ),
        patch.object(
            ModelConfig, "use_mla", new_callable=PropertyMock, return_value=use_mla
        ),
        patch(
            "vllm.model_executor.layers.mamba.mamba_utils.get_conv_state_layout",
            return_value="DS",
        ),
        patch("threading.Thread"),
        set_current_vllm_config(vllm_config),
    ):
        return NixlPullConnectorWorker(
            vllm_config, "prefill", as_single_stage(config)
        )


@pytest.mark.parametrize("layout", ["BLHNC", "LBHNC"])
def test_pull_pp_producer_of_an_mla_kda_hybrid_constructs(layout):
    worker = _construct_hybrid("kv_producer", layout=layout)
    assert worker._pull_pp_producer
    assert worker.pp_size == 2 and worker.pp_rank == 1
    assert worker._packed_member_layouts == {}


def test_pull_pp_consumer_of_an_mla_kda_hybrid_still_raises():
    with pytest.raises(NotImplementedError):
        _construct_hybrid("kv_consumer")


def test_pull_pp_producer_without_mla_still_raises():
    with pytest.raises(NotImplementedError):
        _construct_hybrid("kv_producer", use_mla=False)
