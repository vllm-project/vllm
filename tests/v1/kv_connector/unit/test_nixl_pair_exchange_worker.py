# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP pair mode, worker side: the startup opt-in and its checks, the handshake
guards (pair mode vs block mode, peer mismatches raised on the main thread),
the per-step exchange hook and its read guard, the sub-block view of a
prefiller with larger per-rank blocks, and the transport selection.

Workers are built with `object.__new__` and only the attributes each path
reads; the exchanger is a recording fake (the exchange itself is covered by
test_nixl_dcp_pair_exchange*.py)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import dcp_pair_exchange
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlPeerConfigMismatch,
    SubBlockPeer,
    _RegionPairs,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
    NixlPullConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.dcp_pair_exchange import (
    PairUnit,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
    RemoteMeta,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
    NixlConnectorWorker,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec

pytestmark = pytest.mark.cpu_test


# ----------------------------------------------------------------------------
# Stubs
# ----------------------------------------------------------------------------


class _Event:
    def __init__(self, log: list, name: str, done: bool = False):
        self.log, self.name, self.done = log, name, done

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        self.log.append(("sync", self.name))
        self.done = True


class _Exchanger:
    """Records the units of each exchange and hands out events."""

    def __init__(self, log: list):
        self.log = log
        self.calls: list[list[PairUnit]] = []

    def exchange(self, units, side=None) -> None:
        assert side is None
        self.calls.append(list(units))

    def record_event(self) -> _Event:
        return _Event(self.log, f"x{len(self.calls)}")


def _exchanging_worker(group: int = 0) -> tuple[NixlConnectorWorker, list]:
    log: list = []
    w = object.__new__(NixlConnectorWorker)
    w._pair_exchanger = _Exchanger(log)  # type: ignore[assignment]
    w._pair_group = group
    return w, log


def _metadata(plans: dict[str, list[PairUnit]], recv: dict | None = None):
    meta = NixlConnectorMetadata()
    meta.reqs_to_pair_exchange = plans
    for req_id, block_ids in (recv or {}).items():
        meta.reqs_to_recv[req_id] = ReqMeta(
            local_block_ids=block_ids,
            local_physical_block_ids=block_ids,
            local_num_computed_blocks=tuple(0 for _ in block_ids),
            tp_size=8,
            awaiting_kvs=True,
        )
    return meta


def _handshake_worker(
    *,
    opt_in=True,
    interleave=1,
    block=1024,
    tp=16,
    dcp=16,
    mode="pull",
) -> NixlConnectorWorker:
    """A TP16/DCP16 decoder for the handshake validators."""
    w = object.__new__(NixlConnectorWorker)
    w._dcp_pair_exchange = opt_in
    w.block_size = block
    w._physical_blocks_per_logical_kv_block = 1
    w.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=interleave)
    )
    w.use_mla = True
    w.world_size, w.dcp_size, w.pcp_size = tp, dcp, 1
    w._TRANSFER_MODE = mode
    return w


def _peer(*, block=1024, interleave=1, dcp=8, pcp=1, engine_id="P"):
    return SimpleNamespace(
        engine_id=engine_id,
        block_size=block,
        physical_blocks_per_logical_kv_block=1,
        cp_kv_cache_interleave_size=interleave,
        dcp_size=dcp,
        pcp_size=pcp,
    )


# ----------------------------------------------------------------------------
# Per-step hook
# ----------------------------------------------------------------------------


def test_finalize_runs_every_exchange_in_metadata_order():
    """The step's units are exchanged once, in metadata order (the same on
    every rank), and the bind check then passes."""
    w, _ = _exchanging_worker()
    plans = {
        "a": [PairUnit(0, 4, True), PairUnit(0, 5, False)],
        "b": [PairUnit(0, 9, True)],
    }
    meta = _metadata(plans)
    w.finalize_loaded_kv(meta)
    assert w._pair_exchanger.calls == [  # type: ignore[union-attr]
        plans["a"] + plans["b"]
    ]
    w.check_pair_exchanges_ran(meta)
    (recorded,) = w._pair_events
    assert recorded[0] is meta and recorded[2] == frozenset({4, 5, 9})


def test_bind_stops_a_forward_whose_exchanges_did_not_run():
    w, _ = _exchanging_worker()
    meta = _metadata({"a": [PairUnit(0, 1, True)]})
    with pytest.raises(RuntimeError, match="finalize_loaded_kv"):
        w.check_pair_exchanges_ran(meta)
    # A step without units needs no exchange.
    w.check_pair_exchanges_ran(_metadata({}))


@pytest.mark.parametrize(
    "units",
    [
        [PairUnit(1, 3, True)],
        [PairUnit(0, 3, True), PairUnit(0, 3, False)],
    ],
    ids=["other-group", "repeated-block"],
)
def test_units_outside_the_exchanged_group_are_refused(units):
    w, _ = _exchanging_worker(group=0)
    with pytest.raises(RuntimeError, match="distinct blocks of transfer group 0"):
        w.run_pair_exchanges(_metadata({"a": units}))
    assert w._pair_exchanger.calls == []  # type: ignore[union-attr]


def test_units_without_an_exchanger_are_refused():
    w = object.__new__(NixlConnectorWorker)
    with pytest.raises(RuntimeError, match="built no exchanger"):
        w.run_pair_exchanges(_metadata({"a": [PairUnit(0, 1, True)]}))


def test_finalize_without_units_is_a_no_op():
    """Stock workers (no exchanger) and steps without units do nothing."""
    w = object.__new__(NixlConnectorWorker)
    meta = _metadata({})
    w.finalize_loaded_kv(meta)
    w.check_pair_exchanges_ran(meta)
    assert w._pair_events == ()


def test_reads_wait_only_for_exchanges_of_their_target_blocks():
    """Before a READ the host waits only for unfinished exchanges that rewrite
    a block the step's pulls target; others stay pending, finished ones drop,
    and this step's own exchanges never wait."""
    w, log = _exchanging_worker()
    earlier = _metadata({})
    current = _metadata({}, recv={"r": [[7, 8]]})
    hit = _Event(log, "hit")
    miss = _Event(log, "miss")
    done = _Event(log, "done", done=True)
    own = _Event(log, "own")
    w._pair_events = (
        (earlier, hit, frozenset({8})),
        (earlier, miss, frozenset({1})),
        (earlier, done, frozenset({7})),
        (current, own, frozenset({7})),
    )
    w._drain_pair_events(current)
    assert log == [("sync", "hit")]
    assert [e for _, e, _ in w._pair_events] == [miss, own]


# ----------------------------------------------------------------------------
# Connector wiring
# ----------------------------------------------------------------------------


def test_multi_connector_routes_finalize_to_each_child():
    children = [MagicMock(), MagicMock()]
    multi = object.__new__(MultiConnector)
    multi._connectors = children
    metas = (object(), object())
    multi.finalize_loaded_kv(MultiKVConnectorMetadata(metadata=metas))
    for child, meta in zip(children, metas):
        child.finalize_loaded_kv.assert_called_once_with(meta)


def test_pull_connector_forwards_finalize_and_checks_at_bind():
    connector = object.__new__(NixlPullConnector)
    connector.connector_worker = MagicMock()
    meta = NixlConnectorMetadata()
    connector.finalize_loaded_kv(meta)
    connector.connector_worker.finalize_loaded_kv.assert_called_once_with(meta)
    connector.bind_connector_metadata(meta)
    connector.connector_worker.check_pair_exchanges_ran.assert_called_once_with(
        meta
    )


# ----------------------------------------------------------------------------
# Handshake guards
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("remote_dcp", [8, 4, 1])
def test_pair_peer_at_power_of_two_ratios(remote_dcp):
    """Interleave 1, equal per-rank blocks and D DCP = P DCP x 2^k (k >= 1)
    pair in pull mode with the opt-in; a DCP-1 prefiller has no interleave."""
    w = _handshake_worker()
    peer = _peer(dcp=remote_dcp, interleave=None if remote_dcp == 1 else 1)
    assert w._is_dcp_pair_peer(peer, remote_dcp)
    assert w._hetero_dcp_interleave_problem(peer, remote_dcp) is None


@pytest.mark.parametrize(
    "worker_kwargs,peer_kwargs,remote_dcp",
    [
        ({"opt_in": False}, {}, 8),
        ({"opt_in": 1}, {}, 8),  # truthy, not a JSON boolean
        ({"mode": "push"}, {}, 8),
        ({}, {"interleave": 1024}, 8),
        ({}, {"block": 2048}, 8),
        ({}, {"pcp": 2}, 8),
        ({"dcp": 12, "tp": 12}, {}, 4),  # ratio 3
    ],
    ids=["off", "truthy", "push", "peer-block-interleave", "block", "pcp", "ratio"],
)
def test_no_pair_mode_outside_its_conditions(worker_kwargs, peer_kwargs, remote_dcp):
    w = _handshake_worker(**worker_kwargs)
    peer = _peer(dcp=remote_dcp, **peer_kwargs)
    assert not w._is_dcp_pair_peer(peer, remote_dcp)


def test_interleave_mismatch_on_a_pair_mode_decoder_is_fatal():
    """A pair-mode decoder raises the fatal mismatch for a peer in neither
    mode, never a per-request recompute; without the opt-in the handshake
    fails as in stock."""
    peer = _peer(interleave=1024)
    with pytest.raises(NixlPeerConfigMismatch, match="dcp_pair_exchange on"):
        _handshake_worker()._validate_hybrid_hetero_dcp(peer, 8, 8)
    with pytest.raises(RuntimeError, match="dcp_pair_exchange off") as error:
        _handshake_worker(opt_in=False)._validate_hybrid_hetero_dcp(_peer(), 8, 8)
    assert not isinstance(error.value, NixlPeerConfigMismatch)


def test_pair_mode_problems_are_fatal():
    """In pair mode any other problem (here P TP above D TP) is fatal too."""
    w = _handshake_worker(tp=16, dcp=16)
    peer = _peer()
    with pytest.raises(NixlPeerConfigMismatch, match="local TP 16 must be >="):
        w._validate_hybrid_hetero_dcp(peer, 32, 8)


def test_pair_mode_handshake_is_accepted():
    _handshake_worker()._validate_hybrid_hetero_dcp(_peer(), 8, 8)


@pytest.mark.parametrize(
    "remote_interleave,ok",
    [(1, True), (16, False), (None, False)],
    ids=["equal", "different", "unadvertised"],
)
def test_dcp_peers_need_the_same_interleave(remote_interleave, ok):
    """On a pair-mode decoder two DCP-sharded sides must use the same
    interleave; the mismatch is fatal (raised on the main thread by the next
    step)."""
    w = _handshake_worker(interleave=1)
    meta = _peer(dcp=16, interleave=remote_interleave)
    if ok:
        w._validate_remote_parallel_config(meta)
    else:
        with pytest.raises(NixlPeerConfigMismatch, match="same cp_kv_cache"):
            w._validate_remote_parallel_config(meta)
    # Stock (no opt-in) keeps its handshake as is.
    _handshake_worker(opt_in=False)._validate_remote_parallel_config(meta)


def test_recorded_mismatch_is_raised_on_the_main_thread():
    w = object.__new__(NixlConnectorWorker)
    w._raise_peer_config_mismatch()
    w._peer_config_mismatch = NixlPeerConfigMismatch("skew")
    with pytest.raises(NixlPeerConfigMismatch, match="skew"):
        w._raise_peer_config_mismatch()


# ----------------------------------------------------------------------------
# Startup
# ----------------------------------------------------------------------------


def _startup_worker(extra: dict, *, producer=False, interleave=1, dcp=16, tp=16):
    w = object.__new__(NixlConnectorWorker)
    w.kv_transfer_config = SimpleNamespace(
        get_from_extra_config=lambda key, default: extra.get(key, default),
        is_kv_producer=producer,
        kv_role="kv_producer" if producer else "kv_consumer",
    )
    w.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=interleave),
        model_config=SimpleNamespace(enable_sleep_mode=False),
    )
    w.dcp_size, w.pcp_size, w.pp_size, w.world_size = dcp, 1, 1, tp
    w._TRANSFER_MODE = "pull"
    w.use_host_buffer = False
    w._physical_blocks_per_logical_kv_block = 1
    w.kv_cache_config = SimpleNamespace(
        transfer_group_ids=(0,), kv_cache_groups=[object()]
    )
    w._head_sharded_draft_kv_heads = None
    w._layer_specs = {
        "mla": MLAAttentionSpec(
            block_size=64, num_kv_heads=1, head_size=576, dtype=torch.uint8
        )
    }
    return w


def test_startup_reads_the_opt_in_and_transport():
    w = _startup_worker(
        {
            "dcp_pair_exchange": True,
            "dcp_pair_exchange_transport": "triton_pack",
            "dcp_pair_exchange_chunk_units": 8,
        }
    )
    w._init_dcp_pair_exchange()
    assert w._dcp_pair_exchange is True
    assert w._dcp_pair_transport == "nccl"
    assert w._dcp_pair_chunk_units == 8
    assert w._sub_block_peers == {}


def test_startup_defaults_are_stock():
    w = _startup_worker({})
    w._init_dcp_pair_exchange()
    assert not w._dcp_pair_exchange
    assert w._pair_exchanger is None and w._pair_side is None


def test_producer_ignores_the_opt_in():
    w = _startup_worker({"dcp_pair_exchange": True}, producer=True)
    w._init_dcp_pair_exchange()
    assert w._dcp_pair_exchange is False


@pytest.mark.parametrize(
    "extra,kwargs,match",
    [
        ({"dcp_pair_exchange": "true"}, {}, "JSON boolean"),
        ({"dcp_pair_exchange": True}, {"interleave": 64}, "interleave_size is 64"),
        ({"dcp_pair_exchange": True}, {"dcp": 8}, "DCP must equal TP"),
        (
            {"dcp_pair_exchange": True, "dcp_pair_exchange_transport": "nvlink"},
            {},
            "must be one of",
        ),
        (
            {"dcp_pair_exchange": True, "dcp_pair_exchange_chunk_units": 0},
            {},
            "positive integer",
        ),
    ],
    ids=["truthy", "interleave", "dcp", "transport", "chunk"],
)
def test_startup_refuses_bad_settings(extra, kwargs, match):
    w = _startup_worker(extra, **kwargs)
    with pytest.raises(ValueError, match=match):
        w._init_dcp_pair_exchange()


def test_startup_refuses_unsharded_attention():
    w = _startup_worker({"dcp_pair_exchange": True})
    w._layer_specs["gqa"] = AttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.half,
        dcp_sharded=False,
    )
    with pytest.raises(ValueError, match="must be DCP-sharded"):
        w._init_dcp_pair_exchange()


def test_transport_names():
    assert dcp_pair_exchange.resolve_transport("triton_pack") == "nccl"
    for name in ("nccl", "peer_copy", "sm_swap", "sm_gather"):
        assert dcp_pair_exchange.resolve_transport(name) == name
    with pytest.raises(ValueError):
        dcp_pair_exchange.resolve_transport(True)
    # Without a DCP group nothing is switched and nothing runs on a side stream.
    for name in ("nccl", "peer_copy", "sm_swap", "sm_gather"):
        assert not dcp_pair_exchange.install_transport(object(), name, None)


@pytest.mark.parametrize(
    "transport, gather_ok, expected",
    [
        ("sm_gather", True, ["gather"]),
        # The gather cannot build: the staged SM swaps, not NCCL (as on D).
        ("sm_gather", False, ["gather", "swap"]),
        ("sm_swap", True, ["swap"]),
        ("peer_copy", True, ["peer_copy"]),
        ("nccl", True, []),
    ],
)
def test_transport_fallbacks(monkeypatch, transport, gather_ok, expected):
    calls: list[str] = []
    exchanger, group = object(), object()

    def builder(name, result):
        def build(ex, grp):
            assert ex is exchanger and grp is group
            calls.append(name)
            return result

        return build

    monkeypatch.setattr(
        dcp_pair_exchange,
        "build_sm_peer_gather",
        builder("gather", object() if gather_ok else None),
    )
    monkeypatch.setattr(
        dcp_pair_exchange, "build_sm_peer_swap", builder("swap", object())
    )
    monkeypatch.setattr(
        dcp_pair_exchange, "build_peer_copy_swap", builder("peer_copy", object())
    )
    side = dcp_pair_exchange.install_transport(exchanger, transport, group)
    assert calls == expected
    # Only peer_copy runs its exchanges on a side stream.
    assert side == (transport == "peer_copy")


# ----------------------------------------------------------------------------
# Sub-block peers
# ----------------------------------------------------------------------------


def _sub_block_worker(slots=(), drafts=()) -> NixlConnectorWorker:
    """A TP4/DCP4 decoder with 1024-token blocks: region 0 MLA, 1 indexer,
    2 a state region, plus slot-packed regions `slots`."""
    w = _handshake_worker(tp=4, dcp=4)
    w.block_len_per_layer = [576 * 1024, 132 * 1024, 4096] + [256] * len(slots)
    w.num_blocks = 10
    w.region_num_blocks = [10, 10, 10] + [10 * 8] * len(slots)
    w.region_names = ["mla", "idx", "kda"] + [f"slot{i}" for i in slots]
    w._ssm_region_indices = [2]
    w._head_sharded_draft_regions = set(drafts)
    w.use_host_buffer = False
    w._mixed_mem_types = False
    return w


def _sub_block_meta(w, *, block=4096, slots=0):
    n = len(w.block_len_per_layer)
    scale = block // w.block_size
    return SimpleNamespace(
        engine_id="P",
        block_size=block,
        physical_blocks_per_logical_kv_block=1,
        cp_kv_cache_interleave_size=None,
        pcp_size=1,
        num_blocks=6,
        block_lens=[576 * block, 132 * block, 16384] + [256] * slots,
        region_num_blocks=[6, 6, 6] + [6 * 8] * slots,
    ), _RegionPairs(
        remote=list(range(n)),
        local=list(range(n)),
        group=[0] * n,
        remote_regions=list(range(n)),
        partner=list(range(n)),
    ), scale


def test_larger_remote_blocks_read_as_local_sub_blocks():
    """A DEP (DCP 1) prefiller whose per-rank block is 4x the decoder's is
    viewed as 4 local-sized sub-blocks per block; the state region stays
    whole; pair mode then sees equal blocks."""
    w = _sub_block_worker()
    meta, pairs, scale = _sub_block_meta(w)
    assert w._sub_block_remote_meta(meta, 1, pairs) == scale == 4
    assert meta.block_size == 1024
    assert meta.block_lens == [576 * 1024, 132 * 1024, 16384]
    assert meta.region_num_blocks == [24, 24, 6]
    assert w._is_dcp_pair_peer(meta, 1)


def test_sub_blocks_only_in_pair_mode():
    w = _sub_block_worker()
    w._dcp_pair_exchange = False
    meta, pairs, _ = _sub_block_meta(w)
    assert w._sub_block_remote_meta(meta, 1, pairs) == 1
    assert meta.block_size == 4096


def test_sub_block_peer_with_other_slot_regions_is_a_mismatch():
    w = _sub_block_worker(slots=(3,))
    meta, pairs, _ = _sub_block_meta(w, slots=1)
    meta.region_num_blocks[3] = 6  # the peer keeps that group in pool blocks
    with pytest.raises(NixlPeerConfigMismatch, match="slots of its pool blocks"):
        w._sub_block_remote_meta(meta, 1, pairs)


def test_sub_block_peer_keeps_slot_regions_whole():
    w = _sub_block_worker(slots=(3,))
    meta, pairs, _ = _sub_block_meta(w, slots=1)
    assert w._sub_block_remote_meta(meta, 1, pairs) == 4
    assert meta.block_lens[3] == 256 and meta.region_num_blocks[3] == 48


def test_sub_block_peer_with_a_pool_block_draft_is_viewed_as_sub_blocks():
    """Its descs are built per head (`_draft_head_dlists`)."""
    w = _sub_block_worker(drafts=(1,))
    meta, pairs, _ = _sub_block_meta(w)
    assert w._sub_block_remote_meta(meta, 1, pairs) == 4
    assert meta.region_num_blocks == [24, 24, 6]


def test_sub_block_skew_fails_only_requests_with_blocks():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
        NixlPullConnectorWorker,
    )

    def meta(sub_blocks, local):
        return SimpleNamespace(
            remote=RemoteMeta(
                block_ids=[[1]],
                host="h",
                port=1,
                engine_id="P",
                request_id="r",
                sub_blocks=sub_blocks,
            ),
            local_block_ids=local,
        )

    skew = NixlPullConnectorWorker._sub_block_skew
    assert skew(meta(1, [[3]]), 4)
    assert not skew(meta(4, [[3]]), 4)
    # Aborted before scheduling: notify-only, never expanded.
    assert not skew(meta(1, [[]]), 4)
    assert isinstance(SubBlockPeer(4, 4096).sub_blocks, int)


@pytest.mark.parametrize("transport", [None, "nccl", "triton_pack", "peer_copy"])
def test_only_omitted_transport_permits_automatic_gather(transport):
    extra = {"dcp_pair_exchange": True}
    if transport is not None:
        extra["dcp_pair_exchange_transport"] = transport
    worker = _startup_worker(extra)
    worker._init_dcp_pair_exchange()
    assert worker._dcp_pair_automatic is (transport is None)
