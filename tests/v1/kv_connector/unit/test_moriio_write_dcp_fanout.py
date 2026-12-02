# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoRIIO WRITE from a TP8 + DCP8 prefill into a TP8 + DCP1 decode.

The decode states its DCP layout in the remote_blocks notify; the prefill
decides how to write from it. With the prefill interleave equal to the block
size, prefill DCP rank r keeps in its block j the tokens of decode block
8 * j + r. The DCP-sharded group (DSA MLA + indexer) is written either to the
peer decode rank only, which then broadcasts it over its TP group (default),
or to every decode rank (VLLM_MORIIO_WRITE_DCP_FANOUT_DIRECT=1). The draft
window and the KDA states stay TP rank to TP rank. Pairs the prefill cannot
write fail the request through the WRITE cancel path.
"""

import threading
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock

import msgpack
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1 import ssm_conv_transfer_utils
from vllm.distributed.kv_transfer.kv_connector.v1.moriio import (
    moriio_connector,
    moriio_engine,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    ROLE,
    MoRIIOError,
    MoRIIOMode,
    RemoteAllocInfo,
    WriteTask,
    get_role,
    resolve_moriio_dcp_fanout,
    set_role,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    MoRIIOWrapper,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_layout import (
    kda_conv_ssm,
    pair_write_dcp_fanout_blocks,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_tp_mapping import (
    compute_dcp_direct_write_tp_mapping,
    compute_write_tp_mapping,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput

from .test_moriio_read_dcp_fanout import (
    DCP,
    DECODE_TABLE,
    LAYERS,
    PRODUCER_TABLE,
    TP,
    _build_rank,
    _connect_tp_group,
    _global_dsa,
    _layer_spec,
    _metadata,
    _slot_mapping_owner,
)
from .test_moriio_read_local_hit import BLOCK, _Blocks, _kv_cache_config
from .utils import make_moriio_writer

pytestmark = pytest.mark.cpu_test

NOTIFY_PORT = 31000
DSA, DRAFT = 3, 4
GROUP = {"kda0": 0, "kda1": 1, "kda2": 2, "mla": DSA, "indexer": DSA, "draft": DRAFT}
BROADCAST_GROUPS = [False, False, False, True, False]


@pytest.fixture(autouse=True)
def _restore_role():
    role = get_role()
    yield
    set_role(role)


@pytest.fixture(autouse=True)
def _conv_dim_first(monkeypatch):
    monkeypatch.setattr(
        ssm_conv_transfer_utils, "is_conv_state_dim_first", lambda: True
    )


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


# ---------------------------------------------------------------------------
# Layout: which decode block each prefill DCP rank writes.
# ---------------------------------------------------------------------------


def _tables(prompt: int) -> tuple[list[int], list[int]]:
    """A prefill rank's DSA table (prompt - 1 computed tokens, 8-block virtual
    blocks) and the decode's DSA notify table (prompt tokens, DCP1)."""
    local = list(range(100, 100 + _cdiv(prompt - 1, BLOCK * DCP)))
    remote = list(range(1000, 1000 + _cdiv(prompt, BLOCK)))
    return local, remote


# prompt tokens: within one block, one prefill block, the computed prefix
# ending exactly at an 8-block boundary (prompt - 1 == 8 * B), longer prompts.
PROMPTS = [2, BLOCK + 1, BLOCK * DCP, BLOCK * DCP + 1, BLOCK * DCP + 2, 70, 2 * 32 + 1]


def _skips(prompt: int) -> list[int]:
    last = _cdiv(prompt, BLOCK) - 1
    return sorted({s for s in (0, 7, 8, 9, last) if s <= last})


@pytest.mark.parametrize(
    ("prompt", "skip"), [(p, s) for p in PROMPTS for s in _skips(p)]
)
def test_pairing_matches_the_slot_mapping(prompt, skip):
    computed = prompt - 1
    local, remote = _tables(prompt)
    pairs: dict[int, tuple[int, int]] = {}
    for rank in range(DCP):
        for p_block, d_block in zip(
            *pair_write_dcp_fanout_blocks(local, remote, DCP, rank, skip)
        ):
            j, k = p_block - 100, d_block - 1000
            assert k == DCP * j + rank and skip <= k < len(remote)
            assert k not in pairs, "two prefill ranks write one decode block"
            pairs[k] = (rank, j)
    # Every computed token past the local hit lands where the prefill keeps it.
    for t in range(skip * BLOCK, computed):
        v, owner, slot = _slot_mapping_owner(t, BLOCK, DCP, BLOCK)
        assert pairs[t // BLOCK] == (owner, v) and slot == t % BLOCK, t
    # Nothing below the hit, at most the decode's tail block past the prefix.
    assert min(pairs, default=skip) >= skip
    assert max(pairs, default=0) <= len(remote) - 1


@pytest.mark.parametrize("rank", [0, 7])
@pytest.mark.parametrize("skip", [0, 2])
def test_dcp1_pairing_is_positional(rank, skip):
    local, remote = [10, 11, 12], [20, 21, 22, 23]
    assert pair_write_dcp_fanout_blocks(local, remote, 1, 0, skip) == (
        local[skip:],
        remote[skip:3],
    )
    with pytest.raises(ValueError):
        pair_write_dcp_fanout_blocks(local, remote, 1, rank or 1, skip)


def test_short_prompt_leaves_ranks_without_blocks():
    # One computed block: rank 0 has it, rank 1 the decode's tail block.
    local, remote = _tables(BLOCK + 1)
    assert pair_write_dcp_fanout_blocks(local, remote, DCP, 0) == ([100], [1000])
    assert pair_write_dcp_fanout_blocks(local, remote, DCP, 1) == ([100], [1001])
    for rank in range(2, DCP):
        assert pair_write_dcp_fanout_blocks(local, remote, DCP, rank) == ([], [])
    # A local hit can leave a rank with nothing to write.
    local, remote = _tables(70)
    assert pair_write_dcp_fanout_blocks(local, remote, DCP, 0, 17) == ([], [])


def test_pairing_rejects_bad_arguments():
    for dcp, rank, skip in [(0, 0, 0), (8, 8, 0), (8, -1, 0), (8, 0, -1)]:
        with pytest.raises(ValueError):
            pair_write_dcp_fanout_blocks([1], [2], dcp, rank, skip)


# ---------------------------------------------------------------------------
# Admission, shared with READ.
# ---------------------------------------------------------------------------

_ACCEPT = dict(
    mode="WRITE",
    producer_tp_size=8,
    producer_dcp_size=8,
    producer_interleave=BLOCK,
    consumer_tp_size=8,
    consumer_dcp_size=1,
    consumer_interleave=1,
    dcp_block_sizes=[BLOCK, BLOCK],
    supports_fanout=True,
)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, 8),
        ({"producer_dcp_size": 1, "producer_interleave": 1}, 1),
        ({"consumer_dcp_size": 8, "consumer_interleave": BLOCK}, 1),
        # Different TP sizes at equal DCP keep the TP mapping.
        ({"producer_dcp_size": 1, "consumer_tp_size": 4}, 1),
    ],
)
def test_write_pair_accepted(changes, expected):
    assert resolve_moriio_dcp_fanout(**{**_ACCEPT, **changes}) == expected


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"producer_interleave": 1}, "interleave to equal the block size"),
        ({"dcp_block_sizes": []}, "interleave to equal the block size"),
        ({"consumer_dcp_size": 2}, "unsupported DCP pair"),
        ({"producer_dcp_size": 1, "consumer_dcp_size": 8}, "unsupported DCP pair"),
        ({"producer_dcp_size": 4}, "spanning its TP group"),
        ({"consumer_tp_size": 4}, "equal TP sizes"),
        ({"supports_fanout": False}, "only implemented for hybrid"),
        (
            {"consumer_dcp_size": 8, "consumer_interleave": 1},
            "WRITE: DCP interleave differs",
        ),
    ],
)
def test_write_pair_refused(changes, match):
    with pytest.raises(MoRIIOError, match=match):
        resolve_moriio_dcp_fanout(**{**_ACCEPT, **changes})


# ---------------------------------------------------------------------------
# Decode scheduler: the notify, the broadcast plan.
# ---------------------------------------------------------------------------


def _vllm_config(*, producer: bool, dcp: int, interleave: int = 1, extra=None):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={
                "host_ip": "127.0.0.1",
                "handshake_port": 6001,
                "notify_port": 6002,
                **(extra or {}),
            },
            kv_role="kv_producer" if producer else "kv_consumer",
        ),
        speculative_config=None,
        cache_config=SimpleNamespace(block_size=BLOCK, mamba_cache_mode="align"),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        num_lookahead_tokens=0,
        num_speculative_tokens=0,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=TP,
            decode_context_parallel_size=dcp,
            cp_kv_cache_interleave_size=interleave,
            data_parallel_rank=0,
            data_parallel_size_local=1,
            data_parallel_size=1,
        ),
    )


def _decode_scheduler(prefill_dcp: int | None = DCP, dcp: int = 1):
    extra = {} if prefill_dcp is None else {"write_prefill_dcp_size": prefill_dcp}
    return moriio_connector.MoRIIOConnectorScheduler(
        _vllm_config(producer=False, dcp=dcp, extra=extra),
        "decode",
        _kv_cache_config(),
    )


class _Socket:
    def __init__(self):
        self.sent: list[dict] = []

    def send(self, data: bytes) -> None:
        self.sent.append(msgpack.loads(data))


def _notify(prompt: int, local_hit: int, prefill_dcp: int | None = DCP):
    """Run the decode scheduler up to the notify; return it and the notify."""
    scheduler = _decode_scheduler(prefill_dcp)
    socket = _Socket()
    for tp in range(TP):
        scheduler.paths[f"tcp://127.0.0.1:{NOTIFY_PORT + tp}"] = socket
    request = SimpleNamespace(
        request_id="req",
        num_prompt_tokens=prompt,
        kv_transfer_params={
            "do_remote_prefill": True,
            "transfer_id": "tx",
            "remote_host": "127.0.0.1",
            "remote_notify_port": NOTIFY_PORT,
            "tp_size": TP,
        },
    )
    matched, is_async = scheduler.get_num_new_matched_tokens(request, local_hit)
    assert (matched, is_async) == (prompt - local_hit - 1, True)
    scheduler.update_state_after_alloc(request, _Blocks(DECODE_TABLE), matched)
    # Every prefill rank gets the same allocation.
    assert len(socket.sent) == TP and all(m == socket.sent[0] for m in socket.sent)
    return scheduler, socket.sent[0]


@pytest.mark.parametrize("prefill_dcp", [DCP, None])
def test_decode_notify_states_its_layout(prefill_dcp):
    _, notify = _notify(70, 32, prefill_dcp)
    assert notify["dcp"] == [1, 1]
    # D runs DCP1: the skip count is in blocks of BLOCK tokens.
    assert notify["skip_blocks"] == [0, 0, 0, 32 // BLOCK, 0]
    if prefill_dcp is None:
        assert "dcp_broadcast" not in notify
    else:
        assert notify["dcp_broadcast"] == [DCP, BROADCAST_GROUPS]


def test_skip_kill_switch(monkeypatch):
    monkeypatch.setenv("VLLM_MORIIO_WRITE_SKIP_LOCAL_HIT", "0")
    scheduler, notify = _notify(70, 32)
    assert "skip_blocks" not in notify
    # Nothing is skipped, so every DSA block is broadcast.
    ((group, blocks, sources),) = scheduler._pending_write_broadcasts["req"]
    assert blocks == DECODE_TABLE[DSA][: _cdiv(70, BLOCK)]
    assert sources == [k % DCP for k in range(len(blocks))]


def _finish_step(scheduler, failed=()) -> SchedulerOutput:
    """The WRITE is done on every rank; the next step's scheduler output."""
    scheduler.update_connector_output(
        KVConnectorOutput(finished_recving={"req"}, failed_recving=set(failed))
    )
    output = SchedulerOutput.make_empty()
    output.kv_connector_metadata = scheduler.build_connector_meta(output)
    return output


def _finish(scheduler, failed=()):
    return _finish_step(scheduler, failed).kv_connector_metadata


@pytest.mark.parametrize(("prompt", "local_hit"), [(70, 0), (70, 32), (70, 68)])
def test_broadcast_plan_covers_the_blocks_after_the_hit(prompt, local_hit):
    scheduler, notify = _notify(prompt, local_hit)
    skip = local_hit // BLOCK
    end = _cdiv(prompt, BLOCK)
    assert notify["block_notify_list"][DSA] == DECODE_TABLE[DSA][:end]
    # Nothing to broadcast before the WRITE is done.
    output = SchedulerOutput.make_empty()
    meta = scheduler.build_connector_meta(output)
    assert meta.reqs_to_broadcast == {} and not output.has_sync_kv_loads
    output = _finish_step(scheduler)
    meta = output.kv_connector_metadata
    # The model runner must start the load (the broadcast) before the
    # forward, not after it as for other async loads.
    assert output.has_sync_kv_loads
    assert meta.reqs_to_broadcast == {
        "req": [
            (
                DSA,
                DECODE_TABLE[DSA][skip:end],
                [k % DCP for k in range(skip, end)],
            )
        ]
    }
    # Once.
    meta = scheduler.build_connector_meta(SchedulerOutput.make_empty())
    assert meta.reqs_to_broadcast == {}


def test_failed_or_aborted_write_is_not_broadcast():
    scheduler, _ = _notify(70, 0)
    assert _finish(scheduler, failed={"req"}).reqs_to_broadcast == {}
    scheduler, _ = _notify(70, 0)
    request = SimpleNamespace(
        request_id="req",
        kv_transfer_params={"transfer_id": "tx"},
        status=None,
    )
    scheduler.request_finished(request, [])
    assert _finish(scheduler).reqs_to_broadcast == {}


def test_decode_without_broadcast_plans_nothing():
    scheduler, _ = _notify(70, 0, prefill_dcp=None)
    assert _finish(scheduler).reqs_to_broadcast == {}


@pytest.mark.parametrize(
    ("prefill_dcp", "dcp", "match"),
    [(DCP, DCP, "needs a DCP1 decode"), (4, 1, "must span its TP group")],
)
def test_broadcast_config_is_checked(prefill_dcp, dcp, match):
    with pytest.raises(ValueError, match=match):
        _decode_scheduler(prefill_dcp, dcp=dcp)


def test_broadcast_config_is_ignored_on_a_prefill():
    scheduler = moriio_connector.MoRIIOConnectorScheduler(
        _vllm_config(
            producer=True,
            dcp=DCP,
            interleave=BLOCK,
            extra={"write_prefill_dcp_size": 8},
        ),
        "prefill",
        _kv_cache_config(),
    )
    assert scheduler._write_prefill_dcp == 1


# ---------------------------------------------------------------------------
# Prefill: parsing the notify.
# ---------------------------------------------------------------------------


def _parse(**fields) -> RemoteAllocInfo:
    set_role(ROLE.PRODUCER)
    wrapper = MoRIIOWrapper()
    data = {
        "type": "remote_blocks",
        "req_id": "req",
        "transfer_id": "tx",
        "block_notify_list": [[5], [6], [7], [1, 2], [3]],
        "decode_rank": 0,
        **fields,
    }
    wrapper._handle_message(msgpack.dumps(data))
    return wrapper.done_remote_allocate_req_dict["tx"]


def test_notify_layout_is_parsed():
    info = _parse(dcp=[1, 1], dcp_broadcast=[8, BROADCAST_GROUPS])
    assert info.consumer_dcp == (1, 1)
    assert info.consumer_broadcast == (8, BROADCAST_GROUPS)
    assert info.dcp_fanout is None
    # An old decode sends neither key.
    info = _parse()
    assert info.consumer_dcp is None and info.consumer_broadcast is None


@pytest.mark.parametrize(
    ("fields", "dcp", "broadcast"),
    [
        ({"dcp": [1]}, (0, 0), None),
        ({"dcp": [0, 1]}, (0, 0), None),
        ({"dcp": "8"}, (0, 0), None),
        ({"dcp": [1, 1], "dcp_broadcast": [8, [True]]}, (1, 1), (0, [])),
        ({"dcp": [1, 1], "dcp_broadcast": [0, BROADCAST_GROUPS]}, (1, 1), (0, [])),
    ],
)
def test_bad_notify_layout_is_marked_for_refusal(fields, dcp, broadcast):
    info = _parse(**fields)
    assert (info.consumer_dcp, info.consumer_broadcast) == (dcp, broadcast)


# ---------------------------------------------------------------------------
# Prefill: the decision and the per-layer plan.
# ---------------------------------------------------------------------------


def _decision_worker(dcp=DCP, interleave=BLOCK, grouped=True, replicated=True):
    specs = {name: _layer_spec(name) for name in LAYERS}
    return SimpleNamespace(
        dcp_size=dcp,
        dcp_interleave=interleave,
        world_size=TP,
        tp_rank=0,
        layer_to_spec=specs,
        layer_to_group=dict(GROUP),
        _grouped_hybrid_read=grouped,
        dcp_sharded_transfer_groups=lambda: {DSA} if dcp > 1 else set(),
        _is_replicated_attention_layer=lambda name: replicated,
    )


def _handshake(dcp=1, interleave=1):
    return SimpleNamespace(dcp_size=dcp, cp_kv_cache_interleave_size=interleave)


def _info(prompt=70, dcp=(1, 1), broadcast=(DCP, BROADCAST_GROUPS), dsa=None):
    end = _cdiv(prompt, BLOCK) if dsa is None else dsa
    return RemoteAllocInfo(
        block_ids=[[5], [6], [7], list(range(200, 200 + end)), [9]],
        consumer_dcp=dcp,
        consumer_broadcast=broadcast,
    )


def _task(prompt=70, tp_mapping=None):
    return WriteTask(
        request_id="req",
        transfer_id="tx",
        dst_engine_id="decode",
        local_block_ids=[
            [1],
            [2],
            [3],
            PRODUCER_TABLE[DSA][: _cdiv(prompt - 1, BLOCK * DCP)],
            [8],
        ],
        remote_block_ids_hint=None,
        layer_name="mla",
        event=SimpleNamespace(synchronize=lambda: None),
        remote_notify_port=NOTIFY_PORT,
        remote_ip="decode",
        remote_tp_size=TP,
        tp_mapping=tp_mapping,
    )


def _decide(worker=None, info=None, handshake=None, task=None) -> int:
    writer = make_moriio_writer(worker or _decision_worker())
    info = info or _info()
    writer._check_consumer_dcp(task or _task(), info, handshake or _handshake())
    return info.dcp_fanout


_DIRECT = compute_dcp_direct_write_tp_mapping(0, TP, 1, True)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, DCP),
        # Direct writes need no broadcast; a decode that also broadcasts is
        # harmless.
        ({"info": _info(broadcast=None), "task": _task(tp_mapping=_DIRECT)}, DCP),
        ({"task": _task(tp_mapping=_DIRECT)}, DCP),
        # An old decode (no layout in the notify): TP rank to TP rank.
        ({"info": _info(dcp=None, broadcast=None)}, 1),
        (
            {
                "info": _info(dcp=None, broadcast=None),
                "handshake": _handshake(DCP, BLOCK),
            },
            1,
        ),
        # Equal layouts: TP rank to TP rank.
        (
            {
                "info": _info(dcp=(DCP, BLOCK), broadcast=None),
                "handshake": _handshake(DCP, BLOCK),
            },
            1,
        ),
        (
            {
                "worker": _decision_worker(dcp=1, interleave=1),
                "info": _info(broadcast=None),
            },
            1,
        ),
    ],
)
def test_prefill_decides_from_the_notify(kwargs, expected):
    assert _decide(**kwargs) == expected


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"info": _info(broadcast=None)}, "write_prefill_dcp_size"),
        (
            {"info": _info(broadcast=(DCP, [False, False, False, True, True]))},
            "broadcasts groups",
        ),
        ({"info": _info(broadcast=(4, BROADCAST_GROUPS))}, "broadcasts groups"),
        ({"info": _info(broadcast=(0, []))}, "broadcasts groups"),
        (
            {"worker": _decision_worker(dcp=1, interleave=1)},
            "expects a DCP8 prefill",
        ),
        ({"handshake": _handshake(DCP, 1)}, "its handshake"),
        ({"info": _info(dcp=(0, 0))}, "its handshake"),
        (
            {"info": _info(dcp=None, broadcast=None), "handshake": _handshake(DCP, 1)},
            "notify has no DCP layout",
        ),
        (
            {
                "worker": _decision_worker(dcp=1, interleave=1),
                "info": _info(dcp=None, broadcast=None),
                "handshake": _handshake(DCP, BLOCK),
            },
            "notify has no DCP layout",
        ),
        (
            {
                "info": _info(dcp=(DCP, 1), broadcast=None),
                "handshake": _handshake(DCP, 1),
            },
            "interleave differs",
        ),
        ({"worker": _decision_worker(interleave=1)}, "equal the block size"),
        ({"worker": _decision_worker(grouped=False)}, "only implemented for hybrid"),
        ({"worker": _decision_worker(replicated=False)}, "replicated over TP"),
        ({"info": _info(dsa=26)}, "span mismatch"),
        ({"info": _info(dsa=16)}, "span mismatch"),
    ],
)
def test_prefill_refuses_what_it_cannot_write(kwargs, match):
    with pytest.raises(MoRIIOError, match=match):
        _decide(**kwargs)


def test_handshake_is_checked_on_every_target_after_the_decision():
    writer = make_moriio_writer(_decision_worker())
    info = _info()
    writer._check_consumer_dcp(_task(), info, _handshake())
    with pytest.raises(MoRIIOError, match="its handshake"):
        writer._check_consumer_dcp(_task(), info, _handshake(DCP, BLOCK))


def _plan_worker(tp_rank: int):
    return SimpleNamespace(
        _has_mamba=True,
        kv_caches={"mla": torch.empty((8, 1, 4, 3)), "draft": torch.empty((8, 1, 4))},
        layer_to_group={"mla": DSA, "draft": DRAFT},
        tp_rank=tp_rank,
        dcp_sharded_transfer_groups=lambda: {DSA},
        _region_session_indices=lambda _: [0],
        _check_peer_block_size=lambda layer_name, remote_moriio_meta: None,
        _compute_block_transfer_offsets=Mock(return_value=([1], [2], [3])),
    )


@pytest.mark.parametrize(
    ("tp_rank", "skip", "local", "remote"),
    [
        (0, None, [10, 11], [20, 28]),
        (1, None, [10, 11], [21, 29]),
        (3, None, [10], [23]),
        # The skip count is in decode blocks and checked against the decode
        # table: 9 is past this rank's two blocks but still applies.
        (1, 9, [11], [29]),
        (0, 9, [], []),
        # A skip count the decode table cannot hold: write everything.
        (1, 11, [10, 11], [21, 29]),
    ],
)
def test_prefill_plan_pairs_the_sharded_group(tp_rank, skip, local, remote):
    worker = _plan_worker(tp_rank)
    writer = make_moriio_writer(worker)
    task = _task()
    task.local_block_ids = [[1], [2], [3], [10, 11], [30, 31]]
    d_blocks = list(range(20, 31))
    info = RemoteAllocInfo(
        block_ids=[[5], [6], [7], d_blocks, [40, 41, 42]],
        skip_blocks=None if skip is None else [0, 0, 0, skip, 0],
        dcp_fanout=DCP,
    )
    meta = SimpleNamespace(num_blocks=64)
    writer._prepare_transfer_plan(task, info, meta)
    worker._compute_block_transfer_offsets.assert_called_once_with(
        "mla", local, remote, meta, remote_engine_id=task.dst_engine_id
    )
    # The draft group stays TP rank to TP rank.
    task.layer_name = "draft"
    writer._prepare_transfer_plan(task, info, meta)
    assert worker._compute_block_transfer_offsets.call_args.args[1:3] == (
        [30, 31],
        [40, 41],
    )


# ---------------------------------------------------------------------------
# Write targets for the direct mode.
# ---------------------------------------------------------------------------


def test_direct_mapping_writes_every_decode_rank():
    for rank in range(TP):
        mapping = compute_dcp_direct_write_tp_mapping(rank, TP, 1, True)
        assert mapping.dcp_direct
        assert mapping.target_tp_ranks == tuple(range(TP))
        assert [t.dcp_only for t in mapping.targets] == [d != rank for d in range(TP)]
        # Each decode rank waits for all eight prefill ranks.
        assert {t.num_writers for t in mapping.targets} == {TP}
        assert all(mapping.copies_whole_block(t) for t in mapping.targets)
    assert not compute_write_tp_mapping(0, TP, TP, 1, True, True).dcp_direct


def _mapping_worker(monkeypatch, direct: bool, dcp: int):
    monkeypatch.setenv("VLLM_MORIIO_WRITE_DCP_FANOUT_DIRECT", "1" if direct else "0")
    worker = moriio_connector.MoRIIOConnectorWorker.__new__(
        moriio_connector.MoRIIOConnectorWorker
    )
    worker.tp_rank = 2
    worker.world_size = TP
    worker.dcp_size = dcp
    worker.use_mla = True
    worker._has_mamba = True
    worker.model_config = SimpleNamespace(get_total_num_kv_heads=lambda: 1)
    return worker


@pytest.mark.parametrize(
    ("direct", "dcp", "remote_tp", "num_targets"),
    [(True, DCP, TP, TP), (False, DCP, TP, 1), (True, 1, TP, 1), (True, DCP, 4, 1)],
)
def test_direct_mapping_only_for_a_dcp_prefill_of_equal_tp(
    monkeypatch, direct, dcp, remote_tp, num_targets
):
    worker = _mapping_worker(monkeypatch, direct, dcp)
    mapping = worker._write_tp_mapping(remote_tp)
    assert len(mapping.targets) == num_targets
    assert mapping.dcp_direct == (num_targets == TP)


# ---------------------------------------------------------------------------
# Eight prefill ranks write eight decode ranks, byte-exact.
# ---------------------------------------------------------------------------


class _Session:
    def __init__(self, src: torch.Tensor, dst: torch.Tensor, tp_rank: int):
        self.src, self.dst, self.tp_rank = src, dst, tp_rank


def _prefill_tables(prompt: int) -> list[list[int]]:
    """The prefill's table per transfer group (prompt - 1 tokens, DCP8)."""
    scheduler = moriio_connector.MoRIIOConnectorScheduler(
        _vllm_config(producer=True, dcp=DCP, interleave=BLOCK),
        "prefill",
        _kv_cache_config(),
    )
    return scheduler._clamp_to_prompt_blocks(
        SimpleNamespace(num_prompt_tokens=prompt - 1), PRODUCER_TABLE
    )


def _connect_writer(producer, consumers, decode_wrappers, posted):
    """Route a prefill rank's sessions and notifications to the decode ranks."""
    worker = producer.worker
    worker.dcp_size = DCP
    worker.dcp_interleave = BLOCK
    # WRITE addresses the state slots by transfer group.
    worker._mamba_payload_index_by_layer = {"kda0": 0, "kda1": 1, "kda2": 2}

    def get_built_session(engine_id: str):
        if engine_id == "decode_dp0":
            tp_rank = producer.tp_rank
        else:
            tp_rank = int(engine_id.rsplit("_tp", 1)[1])
        remote = consumers[tp_rank]
        sessions = [
            _Session(src, dst, tp_rank)
            for src, dst in zip(producer.regions, remote.regions, strict=True)
        ]
        return sessions, _metadata(remote, 1, 1)

    def write_remote_data(sizes, local_offsets, remote_offsets, session):
        posted.append((producer.tp_rank, session.tp_rank, sum(sizes)))
        for size, local, remote in zip(sizes, local_offsets, remote_offsets):
            session.dst[remote : remote + size] = session.src[local : local + size]
        return "status"

    def send_notify(transfer_id, ip, port, message_type=None, message_fields=None):
        decode_wrappers[port - NOTIFY_PORT]._handle_structured_message(
            {"type": message_type, "transfer_id": transfer_id, **(message_fields or {})}
        )

    worker._get_built_session = get_built_session
    worker.moriio_wrapper = SimpleNamespace(
        done_remote_allocate_req_dict={},
        lock=threading.Lock(),
        done_req_ids=[],
        write_remote_data=write_remote_data,
        send_notify=send_notify,
        waiting_for_transfer_complete=lambda statuses: None,
        _mark_transfer_terminal_locked=lambda transfer_id: None,
        _is_transfer_terminal_locked=lambda transfer_id: False,
    )


class _Run(SimpleNamespace):
    pass


def _run_write(
    prompt, local_hit, monkeypatch, direct, prefill_dcp=DCP, edit_notify=None
):
    """Decode notify -> eight prefill writers -> eight decode wrappers."""
    monkeypatch.setenv("VLLM_MORIIO_WRITE_DCP_FANOUT_DIRECT", "1" if direct else "0")
    dsa = _global_dsa(prompt - 1)
    producers = [_build_rank(p, True, dsa) for p in range(TP)]
    consumers = [_build_rank(d, False, dsa) for d in range(TP)]
    for consumer in consumers:
        # The decode's own prefix hit, which nothing may overwrite.
        for name in ("mla", "indexer"):
            for block in DECODE_TABLE[DSA][: local_hit // BLOCK]:
                consumer.caches[name][block].fill_(0xEE)
    scheduler, notify = _notify(prompt, local_hit, prefill_dcp)
    if edit_notify is not None:
        edit_notify(notify)
    role = {"value": ROLE.PRODUCER}
    monkeypatch.setattr(moriio_engine, "get_role", lambda: role["value"])
    decode_wrappers = [MoRIIOWrapper() for _ in range(TP)]
    posted: list = []
    writers = []
    for producer in producers:
        _connect_writer(producer, consumers, decode_wrappers, posted)
        role["value"] = ROLE.PRODUCER
        parser = MoRIIOWrapper()
        parser._handle_message(msgpack.dumps(notify))
        info = parser.done_remote_allocate_req_dict["tx"]
        producer.worker.moriio_wrapper.done_remote_allocate_req_dict["tx"] = info
        role["value"] = ROLE.CONSUMER
        writer = make_moriio_writer(producer.worker)
        mapping = producer.worker._write_tp_mapping(TP)
        assert mapping.dcp_direct == direct
        for layer in LAYERS:
            if writer._is_cancel_requested("tx"):
                # The writer thread drops the transfer's other layers.
                break
            writer._execute_write_task(
                WriteTask(
                    request_id="req",
                    transfer_id="tx",
                    dst_engine_id="decode",
                    local_block_ids=_prefill_tables(prompt),
                    remote_block_ids_hint=None,
                    layer_name=layer,
                    event=SimpleNamespace(synchronize=lambda: None),
                    remote_notify_port=NOTIFY_PORT,
                    remote_ip="decode",
                    remote_tp_size=TP,
                    tp_mapping=mapping,
                )
            )
        info.writes_expected = len(LAYERS)
        writers.append((writer, info))
    return _Run(
        scheduler=scheduler,
        notify=notify,
        producers=producers,
        consumers=consumers,
        decode_wrappers=decode_wrappers,
        posted=posted,
        writers=writers,
        dsa=dsa,
    )


@pytest.mark.parametrize(
    ("direct", "prefill_dcp"),
    [(False, DCP), (True, None), (True, DCP)],
    ids=["broadcast", "direct", "direct+broadcast"],
)
@pytest.mark.parametrize(
    ("prompt", "local_hit"),
    [(2, 0), (BLOCK + 1, 0), (BLOCK * DCP + 1, 0), (70, 0), (70, 32), (70, 68)],
)
def test_eight_prefill_ranks_land_every_decode_byte(
    prompt, local_hit, monkeypatch, direct, prefill_dcp
):
    computed = prompt - 1
    skip = local_hit // BLOCK
    end = _cdiv(prompt, BLOCK)
    run = _run_write(prompt, local_hit, monkeypatch, direct, prefill_dcp)
    for i, (writer, info) in enumerate(run.writers):
        assert info.dcp_fanout == DCP
        writer._finalize_if_complete("tx", info)
        # Every prefill rank frees its blocks, whether it wrote any or not.
        acks = run.producers[i].worker.moriio_wrapper.done_req_ids
        assert [ack.transfer_id for ack in acks] == ["tx"]
        for d, wrapper in enumerate(run.decode_wrappers):
            done = wrapper.pop_finished_write_req_ids()
            if direct:
                # Each decode rank completes after the last of eight writers.
                assert done == ({"tx"} if i == TP - 1 else set()), (i, d)
            else:
                assert done == ({"tx"} if d == i else set()), (i, d)

    # DSA blocks past the hit, by prefill rank: (rank, decode block index).
    owned = {k % DCP for k in range(skip, end)}
    dsa_writes = defaultdict(set)
    for p, d, _ in run.posted:
        dsa_writes[p].add(d)
    for p in range(TP):
        if direct and p in owned:
            # Direct: the DSA layers go to every decode rank.
            assert dsa_writes[p] == set(range(TP)), p
        else:
            # Peer: RDMA stays between TP rank p and TP rank p.
            assert dsa_writes[p] == {p}, p

    meta = _finish(run.scheduler)
    broadcasts = _connect_tp_group(run.consumers)
    for consumer in run.consumers:
        consumer.worker._broadcast_write_fanout(meta.reqs_to_broadcast)
    if prefill_dcp is None:
        assert meta.reqs_to_broadcast == {} and broadcasts == []
    else:
        # Entered by all eight ranks, from the rank that received each block.
        assert broadcasts and len(broadcasts) % TP == 0
        assert {src for _, src, _ in broadcasts} == owned

    p_tables = _prefill_tables(prompt)
    d_draft = run.notify["block_notify_list"][DRAFT]
    assert len(d_draft) == len(p_tables[DRAFT])
    for consumer in run.consumers:
        r = consumer.tp_rank
        for name, tokens in run.dsa.items():
            cache = consumer.caches[name]
            for t in range(skip * BLOCK, computed):
                block = DECODE_TABLE[DSA][t // BLOCK]
                assert torch.equal(cache[block, 0, t % BLOCK], tokens[t]), (r, name, t)
            for block in DECODE_TABLE[DSA][:skip]:
                assert (cache[block] == 0xEE).all(), "a locally hit block changed"
        # Draft window and KDA states: from the peer prefill rank only.
        for d_block, p_block in zip(d_draft, p_tables[DRAFT]):
            assert torch.equal(
                consumer.caches["draft"][d_block],
                run.producers[r].caches["draft"][p_block],
            )
        for i, name in enumerate(("kda0", "kda1", "kda2")):
            spec = _layer_spec(name)
            for got, want in zip(
                kda_conv_ssm(consumer.caches[name], spec),
                kda_conv_ssm(run.producers[r].caches[name], spec),
            ):
                assert torch.equal(got[DECODE_TABLE[i][0]], want[PRODUCER_TABLE[i][0]])


def _no_broadcast(notify):
    del notify["dcp_broadcast"]


def _wrong_groups(notify):
    notify["dcp_broadcast"] = [DCP, [True] * 5]


@pytest.mark.parametrize(
    ("direct", "edit"), [(False, _no_broadcast), (True, _wrong_groups)]
)
def test_refused_write_fails_every_decode_rank_without_writing(
    monkeypatch, direct, edit
):
    errors: list[str] = []
    monkeypatch.setattr(
        moriio_engine.logger, "error", lambda fmt, *a: errors.append(fmt % a)
    )
    run = _run_write(70, 0, monkeypatch, direct, edit_notify=edit)
    assert run.posted == []
    assert len(errors) == TP and all("failing request req" in e for e in errors)
    for i, (writer, _) in enumerate(run.writers):
        cancel = writer._write_task_q.get_nowait()
        assert writer._write_task_q.empty()
        writer._execute_cancel(cancel)
        acks = run.producers[i].worker.moriio_wrapper.done_req_ids
        assert [ack.transfer_id for ack in acks] == ["tx"]
        for d, wrapper in enumerate(run.decode_wrappers):
            failed = wrapper.pop_failed_write_req_ids()
            if direct:
                # Every prefill rank reports to every decode rank.
                assert failed == ({"tx"} if i == TP - 1 else set()), (i, d)
            else:
                assert failed == ({"tx"} if d == i else set()), (i, d)
            assert wrapper.pop_finished_write_req_ids() == set()
    # Nothing to broadcast for a failed WRITE.
    assert _finish(run.scheduler, failed={"req"}).reqs_to_broadcast == {}


def test_write_bytes_log(monkeypatch):
    monkeypatch.setenv("VLLM_MORIIO_LOG_WRITE_BYTES", "1")
    logged: list[str] = []
    monkeypatch.setattr(
        moriio_engine.logger, "info", lambda fmt, *a: logged.append(fmt % a)
    )
    run = _run_write(70, 32, monkeypatch, direct=False)
    for writer, info in run.writers:
        writer._finalize_if_complete("tx", info)
    # Rank 0 only.
    (line,) = [entry for entry in logged if entry.startswith("MoRIIO WRITE req=")]
    rank0 = sum(n for p, _, n in run.posted if p == 0)
    assert f"tp0 dcp_fanout=8 skip_blocks=[0, 0, 0, 8, 0] write_bytes={rank0} " in line
    assert "g3 x2:" in line and "g4 x1:" in line


@pytest.mark.parametrize(
    ("direct", "prompt", "local_hit"),
    [(False, 70, 0), (False, 70, 32), (False, BLOCK + 1, 0), (True, 70, 0)],
)
def test_broadcast_lands_before_the_first_forward(
    monkeypatch, direct, prompt, local_hit
):
    """Through the model runner's connector hook, not a direct call.

    The runner starts async loads (WRITE) only after it launched the forward.
    Without has_sync_kv_loads the broadcast came after the request's first
    forward: decode ranks 1..7 attended blocks they had not received, and that
    forward also advanced the KDA state, so the output stayed wrong (GPU:
    GSM8K 0.0, DSpark acceptance 0.0).
    """
    from vllm.v1.worker import kv_connector_model_runner_mixin as mixin

    computed = prompt - 1
    skip = local_hit // BLOCK
    run = _run_write(prompt, local_hit, monkeypatch, direct)
    for writer, info in run.writers:
        writer._finalize_if_complete("tx", info)
    output = _finish_step(run.scheduler)
    _connect_tp_group(run.consumers)
    monkeypatch.setattr(mixin, "get_forward_context", lambda: None)
    order: list[tuple[int, str]] = []
    for consumer in run.consumers:
        worker = consumer.worker
        worker.is_producer = False
        worker.mode = MoRIIOMode.WRITE
        connector = moriio_connector.MoRIIOConnector.__new__(
            moriio_connector.MoRIIOConnector
        )

        def start_load_kv(forward_context, connector=connector, worker=worker, **kw):
            order.append((worker.tp_rank, "load"))
            worker.start_load_kv(connector._connector_metadata)

        connector.start_load_kv = start_load_kv
        connector.wait_for_save = lambda: None
        connector.get_transfer_results = lambda ids: SimpleNamespace(
            finished_sending=None, finished_recving=None, failed_recving=set()
        )
        connector.get_block_ids_with_load_errors = set
        connector.get_kv_connector_stats = lambda: None
        connector.get_kv_connector_kv_cache_events = lambda: None
        connector.build_connector_worker_meta = lambda: None
        monkeypatch.setattr(mixin, "get_kv_transfer_group", lambda c=connector: c)
        with mixin.KVConnectorModelRunnerMixin._get_kv_connector_output(output):
            # The forward: every DSA token past the hit is already here.
            order.append((consumer.tp_rank, "forward"))
            for name, tokens in run.dsa.items():
                cache = consumer.caches[name]
                for t in range(skip * BLOCK, computed):
                    block = DECODE_TABLE[DSA][t // BLOCK]
                    assert torch.equal(cache[block, 0, t % BLOCK], tokens[t]), (
                        consumer.tp_rank,
                        name,
                        t,
                    )
    assert order == [(r, step) for r in range(TP) for step in ("load", "forward")]
